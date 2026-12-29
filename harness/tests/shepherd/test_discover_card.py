"""The card check against a stand-in engine: real processes over HTTP and no card. The dispatcher is a stand-in too, but
for the comparison of numbers, which runs AKLR's own dispatcher, contract and reference with a kernel in Python."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import weakref
from pathlib import Path

import pytest

pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[3]
CARD = REPO / "harness/automations/shepherd/scripts/discover/card"

ENGINE = {
    "sglang/__init__.py": "",
    "sglang/srt/__init__.py": "",
    "sglang/srt/plugins/__init__.py": "",
    "sglang/srt/plugins/hook_registry.py": """
class HookRegistry:
    hooks = []

    @classmethod
    def register(cls, hook):
        cls.hooks.append(hook)

    @classmethod
    def apply_hooks(cls):
        for hook in cls.hooks:
            hook()
""",
    "sglang/srt/model.py": """
import os
import random

import importlib.util

import torch

# an engine that schedules ahead runs a step more or less between two requests: here, with the patch and not without
ahead = os.environ.get("STAND_IN_AHEAD") and importlib.util.find_spec("aklr.plugins.routes.decode_q1")
before = []


class Model:
    def mlp(self, x):
        noise = random.random() if os.environ.get("STAND_IN_NOISE") else 0.0
        return x * 2 + float(os.environ.get("STAND_IN_OFFSET", "1")) + noise

    def head(self, x):
        return x - 1

    def unused(self, x):
        return x


def answer(served, prompt):
    codes = prompt if isinstance(prompt, list) else map(ord, prompt)
    x = torch.tensor([float(len(prompt)), float(sum(codes) % 97)])
    if ahead and before:
        served.head(served.mlp(before[-1]))
    before.append(x)
    said = served.head(served.mlp(x)).tolist()
    # an engine whose answers differ from one run to the next while its functions do not
    return [v + random.random() for v in said] if os.environ.get("STAND_IN_JITTER") else said
""",
    "sglang/launch_server.py": """
import argparse
import ctypes
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from sglang.srt import model
from sglang.srt.plugins.hook_registry import HookRegistry

import aklr.plugins.routes

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int)
parser.add_argument("--served-model-name")
parser.add_argument("--cuda-graph-backend-decode", default="full")
parser.add_argument("--cuda-graph-backend-prefill", default="full")
parser.add_argument("--tp", type=int, default=1)
parser.add_argument("--rank", type=int, default=0)
args = parser.parse_args()
aklr.plugins.routes.register()
HookRegistry.apply_hooks()
served = model.Model()
if args.tp > 1:
    if args.rank == 0:
        for rank in range(1, args.tp):
            command = [sys.executable, "-m", "sglang.launch_server", *sys.argv[1:], "--rank", str(rank)]
            subprocess.Popen(command)
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{os.getcwd()}/store", rank=args.rank, world_size=args.tp
    )


def retitle():
    # what naming a process does (setproctitle, which SGLang's processes call): the memory it was started with is
    # written over, so /proc/<pid>/environ no longer says what it was started with
    fields = open("/proc/self/stat").read().rsplit(")", 1)[1].split()
    ctypes.memset(int(fields[47]), 0, int(fields[48]) - int(fields[47]))


retitle()

patched = importlib.util.find_spec("aklr.plugins.routes.decode_q1")
if os.environ.get("STAND_IN_UNRECORDED"):  # the probe's record of this process's environment is lost
    out = json.load(open(os.environ["PS_CARD_PROBE"]))["out"]
    os.remove(os.path.join(out, f"env-{os.getpid()}.json"))
if patched and os.environ.get("STAND_IN_SAYS"):
    print(os.environ["STAND_IN_SAYS"], flush=True)
late = [1] if os.environ.get("STAND_IN_LATE") else []
served_requests = [0]


def loud(*_):
    # an engine that is told to stop logs what it gives up on
    print("Traceback (most recent call last):", flush=True)
    os._exit(0)


if patched and os.environ.get("STAND_IN_STOPS_LOUD"):
    signal.signal(signal.SIGTERM, loud)


def idle():
    # an engine that goes on calling the model with no request to serve
    while True:
        model.answer(served, "idle")
        time.sleep(0.05)


if os.environ.get("STAND_IN_BUSY"):
    threading.Thread(target=idle, daemon=True).start()


def told(prompt=""):
    # the prompt of rank 0, on every rank
    data = torch.tensor(list(json.dumps(prompt).encode()), dtype=torch.uint8)
    size = torch.tensor([data.numel()])
    torch.distributed.broadcast(size, 0)
    if args.rank:
        data = torch.empty(int(size), dtype=torch.uint8)
    torch.distributed.broadcast(data, 0)
    return json.loads(bytes(data.tolist()))


def trail(prompt):
    # a step that runs on after the answer has left, as an engine that schedules ahead does
    if os.environ.get("STAND_IN_TRAIL"):
        if os.environ.get("STAND_IN_SKEW") and args.rank == 1:
            time.sleep(0.3)
        model.answer(served, prompt)


if args.rank:
    while True:
        prompt = told()
        model.answer(served, prompt)
        trail(prompt)


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({})

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        said = json.loads(self.rfile.read(size) or "{}")
        if self.path != "/v1/completions":
            refused = self.path == "/flush_cache" and os.environ.get("STAND_IN_UNFLUSHED")
            return self.reply({}, 400 if refused else 200)
        if late:  # the first request alone
            late.pop()
            time.sleep(4)
        if args.tp > 1:
            told(said["prompt"])
        self.reply({"choices": [{"text": " ".join(map(str, model.answer(served, said["prompt"])))}]})
        trail(said["prompt"])
        served_requests[0] += 1
        if served_requests[0] == int(os.environ.get("STAND_IN_DIES_AFTER", "0")):
            os._exit(3)

    def log_message(self, *args):
        pass


HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
""",
}

DISPATCHER = """
import os
from enum import Enum


class FallbackReason(str, Enum):
    DISABLED = "disabled"
    NO_WORKLOAD = "no_workload"


class Contract:
    mutable_inputs = ()
    outputs = ()

    def __init__(self, contract_id):
        self.contract_id = contract_id


class KernelDispatcher:
    def __init__(self, contract_id):
        self.contract = Contract(contract_id)

    def dispatch(self, call):
        if self.contract.contract_id in os.environ.get("AKLR_DISABLE", "").split(","):
            return FallbackReason.DISABLED
        if os.environ.get("STAND_IN_KERNEL"):
            return call["x"] * 2 + 1
        return FallbackReason.NO_WORKLOAD

    def fallback_reason(self, call):
        return None

    def serving(self, call):
        return None
"""

ROUTES = """
import importlib
import pkgutil


def register():
    for found in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{found.name}").register()
"""

# a plugin route on one function of the engine's model; ``answered`` is what it does with the dispatcher's answer
ROUTE = """
from sglang.srt import model
from sglang.srt.plugins.hook_registry import HookRegistry

from aklr.core.runtime.dispatch._dispatcher import FallbackReason, KernelDispatcher

dispatcher = KernelDispatcher("gemm@1.0")


def register():
    def hook():
        native = model.Model.{function}

        def route(self, x):
            result = dispatcher.dispatch({{"x": x}})
{answered}

        model.Model.{function} = route

    HookRegistry.register(hook)
"""

HANDS_BACK = """\
            if isinstance(result, FallbackReason):
                return native(self, x)
            return result"""


def route(function="mlp", answered=HANDS_BACK):
    return ROUTE.format(function=function, answered=answered)


def write(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def git(tree, *words):
    env = os.environ | {
        f"GIT_{who}_{what}": "t@t" for who in ("AUTHOR", "COMMITTER") for what in ("NAME", "EMAIL")
    }
    done = subprocess.run(
        ["git", "-C", str(tree), *words], capture_output=True, text=True, check=True, env=env
    )
    return done.stdout


def stand_in_aiter(commit):
    """An installed AITER of ``commit``, as the job finds it in the image."""
    home = "amd_aiter-0.dist-info"
    return {
        "aiter/__init__.py": "",
        f"{home}/METADATA": "Metadata-Version: 2.1\nName: amd-aiter\nVersion: 0\n",
        f"{home}/direct_url.json": json.dumps(
            {"url": "file:///a", "vcs_info": {"vcs": "git", "commit_id": commit}}
        ),
    }


@pytest.fixture
def world(tmp_path):
    """The image's packages and a checkout of a small AKLR with the real benchmarks that link a version."""
    image, tree = tmp_path / "image", tmp_path / "tree"
    write(image, ENGINE | stand_in_aiter(SAMPLE_AITER["commit"]))
    write(
        tree,
        {
            "aklr/__init__.py": "",
            "aklr/core/__init__.py": "",
            "aklr/core/runtime/__init__.py": "",
            "aklr/core/runtime/dispatch/__init__.py": "",
            "aklr/core/runtime/dispatch/_dispatcher.py": DISPATCHER,
            "aklr/plugins/__init__.py": "",
            "aklr/plugins/routes/__init__.py": ROUTES,
            "pyproject.toml": '[project]\nname = "aklr"\ndependencies = []\n[project.entry-points]\n',
        },
    )
    shutil.copytree(REPO / "benchmarks", tree / "benchmarks", ignore=shutil.ignore_patterns("__pycache__"))
    git(tree, "init", "-q")
    git(tree, "add", "-A")
    git(tree, "commit", "-qm", "base")
    return tmp_path


# the AITER of the sample, of the check without a card and of the stand-in image
SAMPLE_AITER = {"commit": "1" * 40, "version": "0", "from": "manifest"}
CHECKED = {"verdict": "taken", "numbers": {"status": "match"}, "aiter": SAMPLE_AITER}


def server_of(env=None, words=()):
    """The sample's server, as a handed-over question names it."""
    return {
        "command": [
            "python",
            "-m",
            "sglang.launch_server",
            "--port",
            "${E2E_PORT}",
            "--served-model-name",
            "m",
        ]
        + ["--cuda-graph-backend-prefill", "breakable", *words],
        "env": env or {},
    }


def chain_of(
    world,
    patch_file,
    function="mlp",
    env=None,
    holds=(),
    checked=CHECKED,
    tests=0,
    words=(),
    unheld=(),
    native=("aten::mm",),
    more=None,
):
    """What patch/chain.py leaves of one question whose patch adds ``patch_file`` as a route."""
    tree, chain = world / "tree", world / "chain"
    write(tree, {"aklr/plugins/routes/decode_q1.py": patch_file})
    git(tree, "add", "-N", "aklr/plugins/routes/decode_q1.py")
    patch = git(tree, "diff")
    git(tree, "reset", "-q")
    (tree / "aklr/plugins/routes/decode_q1.py").unlink()
    case = {
        "native": {"ops": list(native), "launches_without_an_operator": 0},
        "call_site": {"file": "sglang/srt/model.py", "function": f"Model.{function}"},
        "takeover": {"contract": "gemm@1.0"},
        "server": server_of(env, words),
        "aiter": SAMPLE_AITER,
    } | (more or {})
    said = {"exit": tests, "doubles_unheld": list(unheld), "wired": True}
    row = {"id": "decode-q1", "level": "wired_native", "tests": said}
    write(
        chain,
        {
            "summary.json": json.dumps({"base": git(tree, "rev-parse", "HEAD").strip(), "rows": [row]}),
            "handoff/decode/index.json": json.dumps([{"id": "decode-q1", "holds": list(holds)}]),
            "handoff/decode/decode-q1/case.json": json.dumps(case),
            "write/decode-q1/plugin.patch": patch,
            "write/decode-q1/verify.json": json.dumps(checked),
        },
    )
    return chain, chain / "write/decode-q1/plugin.patch"


def run(script, *words, env=None):
    return subprocess.run(
        [sys.executable, str(CARD / script), *map(str, words)],
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
    )


def planned(world, chain=None, patch=None, measured=None, reviewed=True, settle=0.2, server=None, words=()):
    """plan.py on a chain's patch, on the schema files ``measured`` (measured()) or on both."""
    given = ([patch] if patch else []) + ([measured[1]] if measured else [])
    listed = world / "reviewed.txt"
    listed.write_text(
        "".join(hashlib.sha256(p.read_bytes()).hexdigest() + "\n" for p in given) if reviewed else ""
    )
    out = world / "plan"
    options = ["--settle", settle, "--tree", world / "tree", "--reviewed", listed, "--out", out]
    # every call of the stand-in's is one of a layer: its first two are compared, unless a test says otherwise
    options += ["--concurrency", 4, "--every", 1, "--compared", 2]
    options += ["--collective", "torch.distributed.all_reduce", *words]
    if chain:
        options += ["--chain", chain]
    if measured:
        (world / "case.json").write_text(json.dumps({"server": server or server_of(), "aiter": SAMPLE_AITER}))
        options += ["--schemas", measured[0], "--server", world / "case.json"]
        options += ["--site", "gemm@1.0=sglang.srt.model.Model.moe"]
    return run("plan.py", *options), out


def checked(world, plan, arms=("P", "N", "F"), paths=(), name="decode-q1"):
    """Serve the arms, compare what arm S saved, and judge them."""
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(world / "image"), *map(str, paths)])}
    runs = world / "runs"
    for arm in arms:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        served = run(
            "serve.py",
            *("--plan", plan, "--group", 0, "--arm", arm, "--tree", world / "tree", "--weights", world),
            *("--out", runs / f"g0-{arm}", "--port", port),
            env=env,
        )
        assert (runs / f"g0-{arm}" / "facts.json").is_file(), served.stdout + served.stderr
    if "S" in arms:
        compared = run("shadow.py", "--plan", plan, "--run", runs / "g0-S", "--device", "cpu", env=env)
        assert compared.returncode == 0, compared.stdout + compared.stderr
    done = run("judge.py", "--plan", plan, "--runs", runs)
    assert done.returncode == 0, done.stderr
    said = json.loads((runs / "judge.json").read_text())[name]
    return said["outcome"], "; ".join(said["why"]), runs


def outcome_of(world, patch_file, **sample):
    done, plan = planned(world, *chain_of(world, patch_file, **sample))
    assert done.returncode == 0, done.stdout + done.stderr
    return checked(world, plan)


def test_a_route_that_hands_back_is_wired_and_changes_nothing(world):
    outcome, why, runs = outcome_of(world, route())
    assert outcome == "wired_native", why
    assert "no_workload" in why and "bit for bit" in why
    facts = {arm: json.loads((runs / f"g0-{arm}/facts.json").read_text()) for arm in ("P", "N", "F")}
    assert facts["P"]["command"][-2:] == ["--cuda-graph-backend-prefill", "breakable"]
    for arm in ("N", "F"):
        assert facts[arm]["command"][-4:] == [
            "--cuda-graph-backend-decode",
            "disabled",
            "--cuda-graph-backend-prefill",
            "disabled",
        ]
    assert len(facts["N"]["passes"]) == 2 and len(facts["P"]["load"]) == 4
    assert not (runs / "g0-N/tree").exists()


def test_calls_are_matched_by_what_they_were_given_not_by_their_place(world):
    outcome, why, _ = outcome_of(world, route(), env={"STAND_IN_AHEAD": "1"})
    assert outcome == "wired_native" and "bit for bit" in why, why


def test_a_route_a_kernel_serves_waits_for_the_comparison_of_numbers(world):
    outcome, why, _ = outcome_of(world, route(), env={"STAND_IN_KERNEL": "1"})
    assert outcome == "wired_numbers_unchecked", why


@pytest.mark.parametrize(
    ("patch_file", "expected", "said"),
    [
        # hands back, but not what the engine's own would have
        (
            route(answered=HANDS_BACK.replace("native(self, x)", "native(self, x) + 1")),
            "failed",
            "other than the engine's own function did on the same inputs",
        ),
        # takes another function: the sampled one is called and asks AKLR nothing
        (route(function="head"), "failed", "not routed"),
        (route(answered="            raise ValueError('a route that fails')"), "failed", "requests failed"),
        ("raise ImportError('a plugin that does not load')\n", "failed", "did not run"),
    ],
    ids=["another answer", "another function", "raises", "does not load"],
)
def test_a_wrong_route_does_not_pass(world, patch_file, expected, said):
    outcome, why, _ = outcome_of(world, patch_file)
    assert outcome == expected and said in why, why


def test_a_function_no_request_reaches_is_not_passed(world):
    outcome, why, _ = outcome_of(world, route(function="unused"), function="unused")
    assert outcome == "undecided" and "not reached" in why, why


def test_an_engine_that_is_not_the_same_twice_is_not_judged_by_bits(world):
    outcome, why, _ = outcome_of(world, route(), env={"STAND_IN_NOISE": "1"})
    assert outcome == "undecided" and "differs from itself" in why, why


@pytest.mark.parametrize(
    ("sample", "reviewed", "said"),
    [
        ({}, False, "no reviewer passed this patch"),
        ({"holds": ["constants"]}, True, "a number that was not read"),
        (
            {"checked": {"verdict": "undecided", "numbers": {"status": "unchecked"}}},
            True,
            "nothing was decided",
        ),
        ({"checked": {"verdict": "taken", "aiter": SAMPLE_AITER}}, True, "numbers were not found to match"),
        ({"tests": 1}, True, "its tests did not pass"),
        ({"unheld": ["tests/test_decode_q1.py"]}, True, "nothing held to the op's contract"),
    ],
    ids=["unreviewed", "constants", "not taken", "numbers not compared", "tests failed", "unheld doubles"],
)
def test_what_is_refused_a_card(world, sample, reviewed, said):
    done, plan = planned(world, *chain_of(world, route(), **sample), reviewed=reviewed)
    assert done.returncode == 3 and said in done.stdout, done.stdout + done.stderr
    assert json.loads((plan / "plan.json").read_text())["groups"] == []


# The comparison of numbers. The engine multiplies two matrices itself and is one unit in the last place off in the
# first column; the routes ask AKLR's gemm, whose kernels here are Python. ``score`` returns the op's output, as the
# function a patch takes does; ``moe`` does more after the op and sums it over the ranks, as a mixture of experts does.
REAL_MODEL = """
import os
import random
import time

import torch


def nudged(matrix, ulps):
    moved = matrix.clone()
    moved.view(torch.int16)[:, 0] += ulps
    return moved


def drawn(rows, columns, seed):
    return torch.randn(rows, columns, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


class Model:
    def forward(self, a, b):
        if os.environ.get("STAND_IN_SKIPS") and torch.distributed.is_initialized() and torch.distributed.get_rank() == 1:
            time.sleep(600)  # the second rank went another way: the others wait for it in the collective
        if torch.distributed.is_initialized():
            summed, group = a.float(), self.half() if os.environ.get("STAND_IN_HALVES") else None
            torch.distributed.all_reduce(summed, group=group)
            a = (summed / torch.distributed.get_world_size(group)).to(a.dtype)
        if os.environ.get("STAND_IN_IN_PLACE"):
            fill = torch.ones if os.environ.get("STAND_IN_ADDS") else torch.empty
            result = fill(len(a), len(b), dtype=a.dtype)
            self.fill(result, a, b)
        else:
            result = self.score(a, b)
        return result * 2 if os.environ.get("STAND_IN_AFTER") else result

    dirt = 0  # what a run may leave behind that is no argument of the call

    def score(self, a, b):
        return nudged(a @ b.mT, 1 + Model.dirt)

    def fill(self, out, a, b):
        if os.environ.get("STAND_IN_ADDS"):
            out.add_(nudged(a @ b.mT, 1))
        else:
            out.copy_(nudged(a @ b.mT, 1))

    halves = None

    def half(self):
        # this rank's group of the two that the ranks of STAND_IN_HALVES are in; every rank makes both
        ranks = torch.distributed.get_world_size() // 2
        if Model.halves is None:
            Model.halves = [torch.distributed.new_group(list(range(k, k + ranks))) for k in (0, ranks)]
        return Model.halves[torch.distributed.get_rank() // ranks]

    def moe(self, a, b):
        return self.summed(nudged(a @ b.mT, 1))

    def summed(self, out):
        total = out.float() * 2
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(total)
        return total.to(out.dtype)


def answer(served, prompt):
    if isinstance(prompt, list):
        number, rows = sum(prompt) % 1000, len(prompt)
    else:
        number = int(prompt.split()[1].rstrip("."))
        rows = 4 + number % 5
    a = drawn(rows, 128, number)
    a[0, 0] = number
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    b, weights = drawn(16, 128, 99 + rank), drawn(4200, 128, 99 + rank)
    b.noted = weights.noted = True  # as an engine notes on a tensor the layout it is in
    total = served.forward(a, b).float().sum(1)
    for _ in range(3):  # more calls of one shape than are compared
        total += served.moe(a, weights).float().sum(1)
    said = total.tolist()
    return [v + random.random() for v in said] if os.environ.get("STAND_IN_JITTER") else said
"""

# what the engine runs for the op, as the contract's Baseline replays it
AITER = {
    "aiter/__init__.py": "",
    "aiter/tuned_gemm.py": """
import torch


def gemm_a16w16(a, b, bias=None, otype=None):
    assert getattr(b, "noted", False), "the weights lost what the engine noted on them"
    out = a @ b.mT
    out.view(torch.int16)[:, 0] += 1
    return out
""",
}

# the patch: a route on ``score`` with a kernel of its own at 4 to 8 rows
REAL_ROUTE = """
import os
import sys

import torch
from sglang.srt import model
from sglang.srt.plugins.hook_registry import HookRegistry

from aklr.core.runtime.builder.runnable import Runnable, RunnableMetadata
from aklr.core.runtime.dispatch import DispatchTable, FallbackReason, KernelDispatcher
from tests.op_case import OpCase

GRAPHS_OFF = "disabled" in sys.argv


def kernel(*, a, b, out, **_):
    result = a @ b.mT
{kernel}
    out.copy_(result)


case = OpCase.of("gemm@1.0")
rows = [case.point.model_copy(update={"axes": {**case.point.axes, "m": m}}) for m in range(4, 9)]
metadata = RunnableMetadata(build_type="flydsl", contract_id="gemm@1.0", schema_name="stand_in", content_hash="0" * 64)
workloads = [case.contract.workload_for(point, {}) for point in rows]
served = [(case.schema(), Runnable(kernel, metadata), workloads)]
table = DispatchTable.from_schemas(case.contract, torch.device("cpu"), served, min_speedup=0)
table.warmed_keys.update(table.runnables)
dispatcher = KernelDispatcher(case.contract)
dispatcher.set_table(table)
if "gemm@1.0" in os.environ.get("AKLR_DISABLE", ""):
    dispatcher.close(FallbackReason.DISABLED)


def register():
    def hook():
        native = model.Model.score

        def route(self, a, b):
            if {asks}:
                call = dict(a=a, b=b, trans_b=True, bias=None, out_dtype=a.dtype, out=None)
                result = dispatcher.dispatch(call)
                if not isinstance(result, FallbackReason):
                    return result
            return native(self, a, b)

        model.Model.score = route

    HookRegistry.register(hook)
"""

# in the base tree, as a committed route: it serves what the schema files beside it hold, and nothing without them
MOE_ROUTE = """
import os
from pathlib import Path

import torch
from sglang.srt import model
from sglang.srt.plugins.hook_registry import HookRegistry

from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.builder.runnable import Runnable, RunnableMetadata
from aklr.core.runtime.dispatch import DispatchTable, FallbackReason, KernelDispatcher

registry = ContractRegistry.default()
contract = registry.get("gemm@1.0")


def committed():
    for path in sorted((Path(__file__).parent / "impls").glob("*/*/*.json")):
        schema = registry.parse_schema(path.read_bytes(), str(path))
        scope = {}
        exec(schema.kernel.sources[0].content, scope)
        metadata = RunnableMetadata(
            build_type="flydsl",
            contract_id=schema.contract_id,
            schema_name=schema.name,
            content_hash=schema.kernel.content_hash,
        )
        yield schema, Runnable(scope["run"], metadata), schema.workloads


table = DispatchTable.from_schemas(contract, torch.device("cpu"), list(committed()), min_speedup=0)
table.warmed_keys.update(table.runnables)
dispatcher = KernelDispatcher(contract)
dispatcher.set_table(table)
if "gemm@1.0" in os.environ.get("AKLR_DISABLE", ""):
    dispatcher.close(FallbackReason.DISABLED)


def register():
    def hook():
        native = model.Model.moe

        def route(self, a, b):
            call = dict(a=a, b=b, trans_b=True, bias=None, out_dtype=a.dtype, out=None)
            result = dispatcher.dispatch(call)
            if isinstance(result, FallbackReason):
                return native(self, a, b)
            # a route that forgets what the engine does after the op
            return result if os.environ.get("STAND_IN_NO_SUM") else self.summed(result)

        model.Model.moe = route

    HookRegistry.register(hook)
"""

EIGHT = {"env": {"STAND_IN_TRAIL": "1", "STAND_IN_SKEW": "1"}, "words": ["--tp", "8"]}
SITE = "sglang.srt.model.Model.moe"
SCHEMA = "schema:gemm@1.0"


def real_route(kernel="pass", asks="True"):
    return REAL_ROUTE.replace("{kernel}", textwrap.indent(kernel, "    ")).replace("{asks}", asks)


# the same patch on ``fill``, which hands nothing back: ``spoils`` is what it does wrong while AKLR hands back
FILL_ROUTE = """
def register():
    def hook():
        native = model.Model.fill

        def route(self, out, a, b):
            adds = os.environ.get("STAND_IN_ADDS")
            call = dict(a=a, b=b, trans_b=True, bias=None, out_dtype=a.dtype, out=None if adds else out)
            result = dispatcher.dispatch(call)
            if isinstance(result, FallbackReason):
                native(self, out, a, b)
                {spoils}
            elif adds:
                out.add_(result)

        model.Model.fill = route

    HookRegistry.register(hook)
"""


def fill_route(kernel="pass", spoils="pass"):
    head = real_route(kernel)[: real_route(kernel).index("def register():")]
    return head + FILL_ROUTE.lstrip().replace("{spoils}", spoils)


@pytest.mark.parametrize("env", [{}, {"STAND_IN_ADDS": "1"}], ids=["written", "added to"])
def test_a_function_that_hands_nothing_back_is_judged_by_what_it_writes(real_world, env):
    given = {"STAND_IN_IN_PLACE": "1", **env}
    outcome, why, runs = compared(real_world, fill_route(), function="fill", env=given)
    # where it adds to its buffer, both runs have to start from the same one, and it does more than the op
    assert outcome == "wired_served", why
    said = shadow_of(runs)
    assert said["glue_calls"] == said["compared"] > 0 and not said["stray"]
    assert said["rulers"] == (["baseline"] if env else ["engine"])


@pytest.mark.parametrize(
    ("patch_file", "said"),
    [
        (fill_route("result.view(torch.int16)[:, 0] += 2"), "in every request"),
        # with the contracts off it writes something else than the engine does
        (fill_route(spoils="out.view(torch.int16)[:, 0] += 1"), "the engine's own function did"),
    ],
    ids=["less exact", "not as unpatched"],
)
def test_what_a_function_writes_is_held_to_the_engine(real_world, patch_file, said):
    outcome, why, _ = compared(real_world, patch_file, function="fill", env={"STAND_IN_IN_PLACE": "1"})
    assert outcome == "failed" and said in why, why


def test_a_kernel_that_writes_what_it_was_given_is_not_passed(real_world):
    # it changes its weights before it computes: what it computes is right for what is there then
    outcome, why, runs = compared(real_world, real_route("b[0] *= 4\nresult = a @ b.mT"))
    assert outcome == "failed" and "leaves alone without AKLR" in why and why.count(": b") >= 1, why
    assert shadow_of(runs)["stray"]


def test_the_digest_of_a_call_that_returns_nothing_is_of_what_it_wrote(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CARD / "probe"))
    monkeypatch.syspath_prepend(str(CARD.parents[1]))
    import card_probe
    import torch
    from discover.card import judge

    def add_into(out, x):
        out.copy_(x + 1)

    def recorded(server, out, x):
        """What the probe of one server writes down of this call."""
        (tmp_path / server).mkdir()
        (tmp_path / server / "window").write_text("s1.0")
        config = {"out": str(tmp_path / server), "window": str(tmp_path / server / "window")}
        recorder = card_probe.Recorder(config | {"digests": True, "limit": 4, "shadow": None})
        recorder.recording("site", add_into)(out, x)
        return json.loads((tmp_path / server / f"calls-{os.getpid()}.jsonl").read_text())

    x = torch.arange(4.0)
    one = recorded("one", torch.zeros(4), x)
    # what was in a buffer that is only written into says nothing of the call
    same = recorded("same", torch.full((4,), 9.0), x)
    other = recorded("other", torch.zeros(4), x * 2)
    assert (one["in"], one["out"]) == (same["in"], same["out"])
    # an argument that was not written is part of what the call was given, and only the written one of what it did
    assert other["in"] != one["in"] and other["out"] != one["out"]
    assert one["out_shapes"] == [[4]] and one["out"] == card_probe.digest([x + 1])[0]
    # calls of two servers with inputs of one shape and other contents are not held against each other
    calls = [{(line["rank"], line["in"]): [line["out"]]} for line in (one, other, same)]
    assert judge.compare(calls[0], calls[1]) == (0, 0) and judge.compare(calls[0], calls[2]) == (1, 0)


def test_a_buffer_one_run_leaves_unfilled_is_compared(monkeypatch):
    monkeypatch.syspath_prepend(str(CARD / "probe"))
    import card_probe
    import torch

    def add(x, out):
        return out

    x, out = torch.arange(8.0), torch.zeros(8)
    given = card_probe.Arguments(add, (x, out), {})
    # the run with AKLR hands back a tensor of its own and leaves the caller's buffer; the engine's fills it
    returned = card_probe.memory_of(add, x + 1)
    first = given.changed()
    given.put_back(first)
    out.copy_(x + 1)
    (theirs, native), stray = given.left_behind(first, returned, card_probe.memory_of(add, out), set())
    assert [t.tolist() for t in theirs] == [[0.0] * 8] and [t.tolist() for t in native] == [(x + 1).tolist()]
    assert not stray


def test_a_compared_call_holds_on_to_none_of_the_engines_tensors(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CARD / "probe"))
    import card_probe
    import torch

    shadow = {"dir": str(tmp_path / "dumps"), "contracts": {"site": ["gemm@1.0"]}}
    recorder = card_probe.Recorder({"out": str(tmp_path), "shadow": shadow})
    results, alive = [], []

    def add(x):
        alive.extend(result() is not None for result in results)
        result = x + 1
        results.append(weakref.ref(result))
        return result

    line = {"target": "site", "window": "s1.0", "n": 0, "rank": 0, "asked": []}
    given, digested = torch.zeros(8), torch.zeros(8)
    gone = [weakref.ref(given), weakref.ref(digested)]
    gc.disable()  # what only a gc run would free takes device memory until one comes
    try:
        recorder.shadowed(line, add, (given,), {})
        card_probe.digest([digested], [])
        del given, digested
        assert alive == [False] * 3  # no run's result is left when the next one starts
        assert [tensor() for tensor in (*gone, *results)] == [None] * 5
    finally:
        gc.enable()


def test_a_call_too_large_to_keep_is_not_saved_and_the_question_stays_open(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CARD / "probe"))
    monkeypatch.syspath_prepend(str(CARD.parents[1]))
    import card_probe
    import torch
    from discover.card import judge

    monkeypatch.setattr(card_probe, "PUT_BACK_BYTES", 8)
    shadow = {"dir": str(tmp_path / "dumps"), "contracts": {"site": ["gemm@1.0"]}}
    recorder = card_probe.Recorder({"out": str(tmp_path), "shadow": shadow})

    def add(buffer):
        if recorder.capture is not None:  # as the watched dispatcher notes a call it served
            recorder.capture.append({"args": {}, "writes": []})
        buffer += 1

    buffer = torch.zeros(8)
    line = {"target": "site", "window": "s1.0", "n": 0, "rank": 0, "asked": []}
    recorder.shadowed(line, add, (buffer,), {})
    written = json.loads((tmp_path / f"calls-{os.getpid()}.jsonl").read_text())
    assert "too large to keep" in written["unsaved"] and not (tmp_path / "dumps").exists(), written

    class Served:
        path, calls = tmp_path, {"site": [written]}

        def fault(self):
            return None

        def raised(self, target):
            return None

        def texts(self, number):
            return []

    question = {"target": "site"}
    outcome, why = judge.shadowed({"glue": 0.1}, Served(), Served(), "q", question)
    assert outcome == "undecided" and "shadow.py did not run" in why and "too large to keep" in why, why


def test_what_a_server_saves_stops_at_a_limit_and_every_shape_keeps_one_call(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CARD / "probe"))
    import card_probe
    import torch

    # a call keeps two tensors of 400,000 bytes: what the kernel filled and AKLR returned are one, the engine's another
    monkeypatch.setattr(card_probe, "KEPT_BYTES", 3_500_000)
    monkeypatch.setattr(card_probe, "FIRST_BYTES", 1_200_000)

    def saved(recorder, shape):
        line = {"target": "site", "window": "s1.0", "n": 0, "rank": 0}
        given = {"contract": "gemm@1.0", "kernel": "k", "match": [shape, torch.float32], "args": {}}
        given["filled"] = [torch.zeros(100_000)]
        recorder.save(line, given, [torch.zeros(100_000)], [torch.ones(100_000)], [])
        return line

    def recorder(ranks):
        shadow = {"dir": str(tmp_path / f"dumps{len(ranks)}"), "ranks": ranks}
        return card_probe.Recorder({"out": str(tmp_path), "shadow": shadow})

    one = recorder([0])
    lines = [saved(one, shape) for shape in ("a", "a", "a", "b", "c", "d")]
    assert ["saved" in line for line in lines] == [True, True, False, True, True, False], lines
    assert lines[2]["capped"] and "unsaved" not in lines[2], lines[2]  # its shape has calls saved
    assert "no call of its shape" in lines[5]["unsaved"] and "capped" not in lines[5], lines[5]
    files = sorted((tmp_path / "dumps1").glob("*.pt"))
    assert len(files) == 4 and sum(f.stat().st_size for f in files) == one.kept <= 3_500_000
    dump = torch.load(files[0], weights_only=True)
    assert dump["filled"][0].data_ptr() == dump["aklr"][0].data_ptr() != dump["native"][0].data_ptr()
    assert files[0].stat().st_size < 900_000 and torch.equal(dump["native"][0], torch.ones(100_000))

    # two ranks that save: each has half
    two = recorder([0, 1])
    lines = [saved(two, "a"), saved(two, "a")]
    assert ["saved" in line for line in lines] == [True, False], lines


def test_calls_left_out_for_the_disk_are_counted_in_the_verdict(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CARD.parents[1]))
    from discover.card import judge

    entry = {"stray": [], "compared": 2, "why_not": {}, "others": 0, "past_bound": [], "unbounded": []}
    entry |= {
        "glue_calls": 2,
        "glue": 0.0,
        "rulers": ["engine"],
        "total": {"aklr": {}, "native": {}},
        "requests": {},
    }
    (tmp_path / "shadow.json").write_text(json.dumps({"q": entry}))
    lines = [{"saved": "1.pt"}, {"saved": "2.pt"}, {"capped": True}, {"capped": True}]

    class Served:
        path, calls = tmp_path, {"site": lines}

        def fault(self):
            return None

        def raised(self, target):
            return None

        def texts(self, number):
            return []

    def verdict():
        return judge.shadowed({"glue": 0.1}, Served(), Served(), "q", {"target": "site"})

    outcome, why = verdict()
    assert outcome == "wired_served" and "2 more calls of shapes compared here were left out" in why, why
    lines.append({"unsaved": "no call of its shape could be kept: a server's saved calls stop at 60 GiB"})
    outcome, why = verdict()
    assert outcome == "undecided" and "no call of its shape" in why, why


def recorder_of(tmp_path, ranks=(0,)):
    import card_probe

    shadow = {"dir": str(tmp_path / "dumps"), "ranks": list(ranks)}
    return card_probe.Recorder({"out": str(tmp_path), "shadow": shadow})


def saved_call(recorder, window, shape="a", where=(1,), **args):
    line = {"target": "site", "window": window, "n": 0, "rank": 0}
    given = {"contract": "gemm@1.0", "kernel": "k", "match": [shape], "args": dict(args), "filled": []}
    recorder.save(line, given | {"where": where}, [], [], [])
    return line


def test_a_pool_saved_again_costs_the_pieces_that_changed_and_reads_back_whole(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CARD / "probe"))
    monkeypatch.syspath_prepend(str(CARD.parents[1]))
    import card_probe
    import torch
    from discover.card import shadow

    monkeypatch.setattr(card_probe, "PIECE_BYTES", 1 << 20)
    recorder = recorder_of(tmp_path)
    pool = (torch.arange(4 << 20) % 251).to(torch.uint8).view(torch.float8_e4m3fn).reshape(4096, 1024)
    first = saved_call(recorder, "s1.0", pool=pool.clone())
    pool.view(torch.uint8)[3000, 7] += 1  # one row written since
    second = saved_call(recorder, "s1.1", pool=pool.clone())
    blobs = tmp_path / "dumps/blobs"
    assert len(list(blobs.glob("*.bin"))) == 5, "four pieces, and the one that changed once more"
    assert recorder.kept < 6 << 20, recorder.kept
    for line, expected in ((first, None), (second, pool)):
        saved = torch.load(tmp_path / "dumps" / line["saved"], weights_only=True)["args"]["pool"]
        got = shadow.assembled(blobs, saved)
        assert got.dtype == torch.float8_e4m3fn and got.shape == (4096, 1024)
        if expected is not None:
            assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))


def test_the_disk_is_shared_out_over_the_requests_and_the_load_segment_keeps_room(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CARD / "probe"))
    import card_probe
    import torch

    monkeypatch.setattr(card_probe, "PIECE_BYTES", 1 << 20)
    monkeypatch.setattr(card_probe, "CHEAP_BYTES", 1 << 20)
    # pools of 4 MiB, each of its own content: the requests before the load may take half of 24 MiB
    monkeypatch.setattr(card_probe, "KEPT_BYTES", 24 << 20)
    monkeypatch.setattr(card_probe, "FIRST_BYTES", 4 << 20)
    pools = [torch.full((4 << 20,), n, dtype=torch.uint8) for n in range(9)]
    for n, pool in enumerate(pools):
        pool[:: 1 << 20] = torch.arange(4, dtype=torch.uint8) + 100  # no two pieces alike

    recorder = recorder_of(tmp_path)
    lines = [saved_call(recorder, f"s1.{n}", pool=pools[n], where=(n,)) for n in range(4)]
    assert ["saved" in line for line in lines] == [True, True, False, False], lines
    assert all(line.get("capped") for line in lines[2:]) and not any("unsaved" in line for line in lines)
    # a request's second call of a shape is saved only where it costs little: a pool saved before, unchanged
    assert "saved" in saved_call(recorder, "s1.0", pool=pools[0], where=(0,))
    assert saved_call(recorder, "s1.0", pool=pools[4], where=(0,)).get("capped")
    # one whose large arguments are where no saved call's were is not even looked at
    assert saved_call(recorder, "s1.0", pool=pools[0], where=(7,)).get("capped")
    # the load segment has what the others left alone, and a shape none of which is saved still gets one
    assert "saved" in saved_call(recorder, "s1.load", pool=pools[5], where=(5,))
    assert "saved" in saved_call(recorder, "s1.load", shape="b", pool=pools[6], where=(6,))


def test_no_more_calls_are_saved_than_can_be_compared_in_time(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CARD / "probe"))
    import card_probe

    monkeypatch.setattr(card_probe, "MOST_SAVED", 4)
    monkeypatch.setattr(card_probe, "SERIAL_SAVED", 2)
    recorder = recorder_of(tmp_path)
    serial = [saved_call(recorder, f"s1.{n}") for n in range(4)]
    assert ["saved" in line for line in serial] == [True, True, False, False], serial
    load = [saved_call(recorder, "s1.load") for _ in range(3)]
    assert ["saved" in line for line in load] == [True, True, False], load


def compared_verdict(tmp_path, monkeypatch, lines, requests, own=None):
    monkeypatch.syspath_prepend(str(CARD.parents[1]))
    from discover.card import judge

    entry = {"stray": [], "compared": len(requests), "why_not": {}, "others": 0, "past_bound": []}
    entry |= {"unbounded": [], "glue_calls": 1, "glue": 0.0, "rulers": ["engine"]}
    entry |= {"total": {"aklr": {}, "native": {}}, "requests": {}}
    entry["calls"] = [{"request": request, "lead": lead} for request, lead in requests]
    entry |= {"own": own} if own else {}
    (tmp_path / "shadow.json").write_text(json.dumps({"q": entry}))

    class Served:
        path, calls = tmp_path, {"site": lines}

        def fault(self):
            return None

        def raised(self, target):
            return None

        def texts(self, number):
            return []

    return judge.shadowed({"glue": 0.1}, Served(), Served(), "q", {"target": "site"})


def test_small_batches_alone_are_not_a_pass_where_the_load_segment_was_taken(tmp_path, monkeypatch):
    lines = [{"window": "s1.0", "served": 1, "saved": "1.pt"}, {"window": "s1.load", "served": 1}]
    outcome, why = compared_verdict(tmp_path, monkeypatch, lines, [("0", 1), ("1", 5)])
    assert outcome == "undecided" and "only small batches were checked" in why, why
    outcome, why = compared_verdict(tmp_path, monkeypatch, lines, [("0", 1), ("load", 160)])
    assert outcome == "wired_served" and "calls of requests 0, load at leading sizes 1 to 160" in why, why
    # a load segment AKLR took no call of leaves nothing to compare there
    lines[1]["served"] = 0
    outcome, why = compared_verdict(tmp_path, monkeypatch, lines, [("0", 1)])
    assert outcome == "wired_served", why
    # of schema files, a call of the load segment counts where one of their kernels took it
    lines[1] |= {"served": 1, "served_by": [["committed", "(1,)"]]}
    own = [["new", "(1,)"]]
    outcome, why = compared_verdict(tmp_path, monkeypatch, lines, [("0", 1)], own=own)
    assert outcome == "wired_served", why
    lines[1]["served_by"] = [["new", "(1,)"]]
    outcome, why = compared_verdict(tmp_path, monkeypatch, lines, [("0", 1)], own=own)
    assert outcome == "undecided" and "only small batches were checked" in why, why


def test_a_read_only_input_the_kernel_wrote_into_fails_the_question(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CARD / "probe"))
    import card_probe
    import torch

    recorder = recorder_of(tmp_path)
    recorder.config["shadow"] |= {"hand_back": [], "contracts": {"site": ["gemm@1.0"]}}
    monkeypatch.setattr(card_probe, "snapshot", lambda dispatcher, call, before: {"args": {}})

    class Contract:
        contract_id, outputs, mutable_inputs = "gemm@1.0", ("output",), ("state",)

    class Dispatcher:
        contract = Contract()

    def kernel(dispatcher, call):
        call["pool"][3] += 1  # read only, by the contract
        call["state"][0] += 1  # the contract has the kernel write it
        return call["output"]

    recorder.watched = recorder.watching("dispatch", kernel)

    def site(pool, state):
        if recorder.capture is not None:  # the run with AKLR
            call = {"pool": pool, "state": state, "output": torch.zeros(2)}
            recorder.watched(Dispatcher(), call)

    line = {"target": "site", "window": "s1.0", "n": 0, "rank": 0, "asked": []}
    recorder.shadowed(line, site, (torch.zeros(8), torch.zeros(8)), {})
    written = json.loads((tmp_path / f"calls-{os.getpid()}.jsonl").read_text())
    assert written["wrote_input"] == ["pool"], written
    outcome, why = compared_verdict(tmp_path, monkeypatch, [written], [("0", 1)])
    assert outcome == "failed" and "writes into an input" in why and "pool" in why, why


def schema_file(change="pass", rows=(4, 5, 6, 7, 8)):
    """(its path in the tree, its text): a gemm schema file with measurements, its kernel Python that does ``change``."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tests.op_case import OpCase

    case = OpCase.of("gemm@1.0")
    source = "import torch\n\n\ndef run(*, a, b, out, **_):\n    result = a @ b.mT\n"
    source += f"{textwrap.indent(change, '    ')}\n    out.copy_(result)\n"
    points = [case.point.model_copy(update={"axes": {**case.point.axes, "m": m, "n": 4200}}) for m in rows]
    measured = {"accuracy": "passed", "speedup": 2.0, "microseconds": 1.0}
    workloads = [case.contract.workload_for(p, {}).model_copy(update=measured) for p in points]
    kernel = case.schema(source).kernel.model_dump(mode="json")
    schema = case.contract.narrow(points[0], workloads=workloads, kernel=kernel)
    return f"aklr/plugins/routes/impls/flydsl/{schema.name}/stand_in.json", schema.schema_text()


def measured(world, change="pass", rows=(4, 5, 6, 7, 8), suggested=True, shown="same"):
    """What supplement/measure.py leaves: (its directory, the schema file it suggests)."""
    path, text = schema_file(change, rows)
    directory = world / "supplement"
    result = {"contract": "gemm@1.0", "schema": path, "suggested": suggested}
    result["native_check"] = [{"said": {"status": shown}}]
    result["rows"] = [{"m": m} for m in rows]
    write(directory, {f"accepted/{path}": text, "results.json": json.dumps([result])})
    return directory, directory / "accepted" / path


@pytest.fixture(scope="module")
def real_tree(tmp_path_factory):
    """A checkout holding this repository's own AKLR and benchmarks, with a package for the routes a patch adds and
    one committed route that has no kernel yet."""
    tree = tmp_path_factory.mktemp("real") / "tree"
    # without the committed kernels, which nothing here runs and which are most of its bytes
    for name in ("aklr", "benchmarks"):
        shutil.copytree(REPO / name, tree / name, ignore=shutil.ignore_patterns("__pycache__", "impls"))
    shutil.copyfile(REPO / "pyproject.toml", tree / "pyproject.toml")
    write(tree, {"aklr/plugins/routes/__init__.py": ROUTES, "aklr/plugins/routes/moe_q.py": MOE_ROUTE})
    git(tree, "init", "-q")
    git(tree, "add", "-A")
    git(tree, "commit", "-qm", "base")
    return tree


@pytest.fixture
def real_world(tmp_path, real_tree):
    write(
        tmp_path / "image",
        ENGINE | stand_in_aiter(SAMPLE_AITER["commit"]) | AITER | {"sglang/srt/model.py": REAL_MODEL},
    )
    (tmp_path / "tree").symlink_to(real_tree)
    return tmp_path


def below_native(total):
    """The kernel adds in float32 and rounds to bfloat16, so it may be a last place off the reference on a few elements;
    the engine's stand-in is one off on every row."""
    aklr, native = total["aklr"], total["native"]
    return (
        aklr["max_abs"]["out"] <= native["max_abs"]["out"]
        and aklr["mean_abs"]["out"] < native["mean_abs"]["out"]
    )


def compared(world, patch_file, arms=("P", "N", "F", "S"), function="score", settle=0.2, **sample):
    done, plan = planned(world, *chain_of(world, patch_file, function=function, **sample), settle=settle)
    assert done.returncode == 0, done.stdout + done.stderr
    return checked(world, plan, arms=arms, paths=[REPO])


def shadow_of(runs, name="decode-q1", group=0):
    return json.loads((runs / f"g{group}-S/shadow.json").read_text())[name]


def test_a_kernel_no_less_exact_than_the_engine_is_wired_and_served(real_world):
    outcome, why, runs = compared(real_world, real_route())
    assert outcome == "wired_served" and "9 calls compared:" in why, why
    said = shadow_of(runs)
    assert said["rulers"] == ["engine"]
    assert below_native(said["total"])
    assert sorted(said["requests"]) == ["0", "1", "2", "3", "4", "load"]
    # every compared call is also kept by itself, both sides of it
    assert len(said["calls"]) == said["compared"] == 9
    assert {one["request"] for one in said["calls"]} == set(said["requests"])
    for one in said["calls"]:
        assert set(one["errors"]) == {"aklr", "native"} and one["errors"]["aklr"]["max_abs"]["out"] >= 0, one
    # the engine goes on with its own result, so the server answers as it does without AKLR
    facts = {arm: json.loads((runs / f"g0-{arm}/facts.json").read_text()) for arm in ("N", "S")}
    assert facts["S"]["passes"][0] == facts["N"]["passes"][0]


@pytest.mark.parametrize(
    ("patch_file", "expected", "said"),
    [
        (real_route("result.view(torch.int16)[:, 0] += 2"), "failed", "in every request"),
        # worse than the engine for half of the requests and better for the rest
        (real_route("result.view(torch.int16)[:, 0] += 2 * (int(a[0, 0]) % 2)"), "undecided", "not in every"),
        (real_route("result *= 1.5"), "failed", "past the contract's error bound"),
        # as sampled it works; where the calls are compared it raises
        (real_route("if GRAPHS_OFF:\n    raise RuntimeError('a kernel that fails')"), "failed", "raised"),
        # as sampled the route asks AKLR; where the calls are compared it never does
        (real_route(asks="not GRAPHS_OFF"), "undecided", "no served call was compared"),
    ],
    ids=["less exact", "noise", "past the bound", "raises", "never served"],
)
def test_a_kernel_that_does_not_hold_up_is_not_passed(real_world, patch_file, expected, said):
    outcome, why, _ = compared(real_world, patch_file)
    assert outcome == expected and said in why, why


def job(world, plan, *options, paths=()):
    """job.py on the stand-in machine: (exit code, judge.json, the runs)."""
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(world / "image"), *map(str, paths)])}
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    runs = world / "runs"
    words = ["--plan", plan, "--tree", world / "tree", "--weights", world, "--out", runs, "--port", port]
    done = run("job.py", *words, "--device", "cpu", *options, env=env)
    assert (runs / "judge.json").is_file(), done.stdout + done.stderr
    return done.returncode, json.loads((runs / "judge.json").read_text()), runs


def arms(runs):
    return sorted(path.name for path in runs.glob("g*-*"))


def test_eight_ranks_run_the_compared_calls_in_step(real_world):
    # a patch alone: the sampled function holds a collective, the engine runs a step on after each answer and one rank
    # is slow to it
    given = chain_of(real_world, real_route(), function="forward", **EIGHT)
    done, plan = planned(real_world, *given, settle=1.5)
    assert done.returncode == 0, done.stdout + done.stderr
    code, said, runs = job(real_world, plan, paths=[REPO])
    why = "; ".join(said["decode-q1"]["why"])
    assert (code, said["decode-q1"]["outcome"]) == (0, "wired_served") and "calls compared:" in why, why
    for arm in ("P", "N", "F", "S"):
        assert len(list((runs / f"g0-{arm}/calls").glob("calls-*.jsonl"))) == 8
    files = (runs / "g0-S/calls").glob("calls-*.jsonl")
    lines = [json.loads(text) for file in files for text in file.read_text().splitlines()]
    twice = [
        sorted((x["window"], x["n"]) for x in lines if x.get("rank") == r and "served" in x) for r in range(8)
    ]
    assert all(one == twice[0] for one in twice), twice
    # each serial request's two calls, its answer's and the step run on after it, are compared whatever the requests
    # before it called; how many of the requests sent at once run a step on is a matter of timing
    windows = [window for window, _ in twice[0]]
    assert all(windows.count(f"s1.{n}") == 2 for n in range(5)) and windows.count("s1.load") >= 4, windows
    # both ranks' counts are in the outcome, and they are the same
    counts = list(said["decode-q1"]["ranks"]["P"].values())
    assert len(counts) == 8 and all(one == counts[0] for one in counts) and counts[0]["sampled"], counts
    # every rank ran them twice and one saved them
    assert {line["rank"] for line in lines if "saved" in line} == {0}


def test_schema_files_alone_on_eight_ranks_are_judged_at_the_op(real_world):
    # no code changes: the committed route serves once the files are there, and sums over the ranks after the op
    server = server_of(EIGHT["env"], EIGHT["words"])
    done, plan = planned(real_world, measured=measured(real_world), server=server, settle=1.5)
    assert done.returncode == 0, done.stdout + done.stderr
    code, said, runs = job(real_world, plan, paths=[REPO])
    why = "; ".join(said[SCHEMA]["why"])
    assert (code, said[SCHEMA]["outcome"]) == (0, "wired_served"), why
    assert "against the contract's Baseline" in why and "no code is changed" in why, why
    assert arms(runs) == ["g0-N", "g0-P", "g0-S"]
    entry = shadow_of(runs, SCHEMA)
    assert entry["rulers"] == ["baseline"] and entry["compared"] >= 5 and not entry["why_not"]
    assert below_native(entry["total"])
    assert entry["glue"] < 0.1 and entry["glue_calls"] == entry["compared"]
    assert list((runs / "g0-S/dumps/blobs").glob("*.bin")), "large weights are saved once, by their content"
    # calls past the compared ones were handed back too: the server answered as without AKLR
    facts = {arm: json.loads((runs / f"g0-{arm}/facts.json").read_text()) for arm in ("N", "S")}
    assert facts["S"]["passes"][0] == facts["N"]["passes"][0]


def both(world, patch_file, **schema):
    """The plan of a patch on ``score`` and schema files for ``moe``, on eight ranks."""
    given = chain_of(world, patch_file, function="score", **EIGHT)
    server = server_of(EIGHT["env"], EIGHT["words"])
    done, plan = planned(world, *given, measured=measured(world, **schema), server=server, settle=1.5)
    assert done.returncode == 0, done.stdout + done.stderr
    return plan


def test_a_patch_and_schema_files_share_a_server_when_both_hold_up(real_world):
    plan = both(real_world, real_route())
    groups = json.loads((plan / "plan.json").read_text())["groups"]
    assert [g["questions"] for g in groups] == [["decode-q1", SCHEMA], ["decode-q1"], [SCHEMA]]
    assert [len(g["patches"]) for g in groups] == [1, 1, 0]
    code, said, runs = job(real_world, plan, paths=[REPO])
    assert code == 0, said
    assert {q["outcome"] for q in said.values()} == {"wired_served"} == {q["together"] for q in said.values()}
    # nothing was served apart
    assert arms(runs) == ["g0-F", "g0-N", "g0-P", "g0-S"]


@pytest.mark.parametrize(
    ("patch_file", "schema", "outcomes"),
    [
        ("raise ImportError('a plugin that does not load')\n", {}, ("failed", "wired_served")),
        (real_route(), {"change": "result.view(torch.int16)[:, 0] += 2"}, ("wired_served", "failed")),
    ],
    ids=["the patch breaks", "the schema files are less exact"],
)
def test_what_one_change_breaks_is_not_held_against_the_other(real_world, patch_file, schema, outcomes):
    code, said, runs = job(real_world, both(real_world, patch_file, **schema), paths=[REPO])
    assert code == 1, said
    assert (said["decode-q1"]["outcome"], said[SCHEMA]["outcome"]) == outcomes, said
    assert all("together with" in "; ".join(q["why"]) for q in said.values()), said
    assert {name.split("-")[0] for name in arms(runs)} == {"g0", "g1", "g2"}


@pytest.mark.parametrize(
    ("schema", "env", "expected", "said"),
    [
        ({"change": "result.view(torch.int16)[:, 0] += 2"}, {}, "failed", "in every request"),
        ({"change": "result *= 1.5"}, {}, "failed", "past the contract's error bound"),
        ({}, {"STAND_IN_NO_SUM": "1"}, "failed", "not what it returns without AKLR"),
        ({"change": "raise RuntimeError('a kernel that fails')"}, {}, "failed", "did not run"),
    ],
    ids=["less exact", "past the bound", "a route that drops a step", "a kernel that fails"],
)
def test_schema_files_that_do_not_hold_up_are_not_passed(real_world, schema, env, expected, said):
    done, plan = planned(real_world, measured=measured(real_world, **schema), server=server_of(env))
    assert done.returncode == 0, done.stdout + done.stderr
    code, found, _ = job(real_world, plan, paths=[REPO])
    why = "; ".join(found[SCHEMA]["why"])
    assert (code, found[SCHEMA]["outcome"]) == (1, expected) and said in why, why


def test_only_the_calls_the_new_schema_files_serve_are_judged(tmp_path, real_tree):
    # the tree already serves 4 to 8 rows, less exactly than the engine; the new file is for 40 rows
    write(
        tmp_path / "image",
        ENGINE | stand_in_aiter(SAMPLE_AITER["commit"]) | AITER | {"sglang/srt/model.py": REAL_MODEL},
    )
    shutil.copytree(real_tree, tmp_path / "tree", ignore=shutil.ignore_patterns("__pycache__"))
    path, text = schema_file("result.view(torch.int16)[:, 0] += 2")
    write(tmp_path / "tree", {path.replace("stand_in", "committed"): text})
    git(tmp_path / "tree", "add", "-A")
    git(tmp_path / "tree", "commit", "-qm", "kernels for 4 to 8 rows")
    done, plan = planned(tmp_path, measured=measured(tmp_path, rows=(40,)))
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads((plan / "plan.json").read_text())["sizes"] == [40]
    code, found, runs = job(tmp_path, plan, paths=[REPO])
    assert (code, found[SCHEMA]["outcome"]) == (0, "wired_served"), found
    entry = shadow_of(runs, SCHEMA)
    assert entry["compared"] == 2 and entry["others"] >= 5, entry


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ("suggested no", "suggested no schema file"),
        ("unreviewed", "no reviewer passed"),
        ("no site", "no function was named"),
        ("Baseline not the engine's", "nothing shows that the Baseline"),
        ("another kernel in the tree's file", "more than the measurements"),
        ("outside the plugins", "is not a schema file of a plugin"),
    ],
)
def test_what_schema_files_are_refused_a_card(tmp_path, real_tree, change, said):
    shutil.copytree(real_tree, tmp_path / "tree", ignore=shutil.ignore_patterns("__pycache__"))
    shown = "differs" if change == "Baseline not the engine's" else "same"
    directory, file = measured(tmp_path, suggested=change != "suggested no", shown=shown)
    path = str(file.relative_to(directory / "accepted"))
    if change == "another kernel in the tree's file":
        write(tmp_path / "tree", {path: schema_file("result *= 1.5")[1]})
        git(tmp_path / "tree", "add", "-A")
        git(tmp_path / "tree", "commit", "-qm", "a kernel")
    if change == "outside the plugins":
        results = json.loads((directory / "results.json").read_text())
        results[0]["schema"] = "aklr/core/impls/x.json"
        (directory / "results.json").write_text(json.dumps(results))
    listed = tmp_path / "reviewed.txt"
    listed.write_text("" if change == "unreviewed" else hashlib.sha256(file.read_bytes()).hexdigest() + "\n")
    words = [
        "--tree",
        tmp_path / "tree",
        "--reviewed",
        listed,
        "--out",
        tmp_path / "plan",
        "--schemas",
        directory,
    ]
    if change != "no site":
        words += ["--site", f"gemm@1.0={SITE}"]
    done = run("plan.py", *words)
    assert done.returncode == 3 and said in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize(
    ("patch_file", "options", "code", "outcome", "served"),
    [
        (route(), (), 0, "wired_native", ["g0-F", "g0-N", "g0-P"]),
        (
            route(answered=HANDS_BACK.replace("native(self, x)", "native(self, x) + 1")),
            (),
            1,
            "failed",
            ["g0-F", "g0-N", "g0-P"],
        ),
        # nothing that did not run counts as passed
        (route(), ("--deadline", "0"), 1, "undecided", []),
    ],
    ids=["passes", "does not", "out of time"],
)
def test_the_job_runs_the_arms_and_ends_by_the_verdict(world, patch_file, options, code, outcome, served):
    done, plan = planned(world, *chain_of(world, patch_file))
    assert done.returncode == 0, done.stdout + done.stderr
    ended, said, runs = job(world, plan, *options)
    assert (ended, said["decode-q1"]["outcome"]) == (code, outcome), said
    # no arm S where no kernel served a call
    assert arms(runs) == served


@pytest.mark.parametrize(
    ("patch_file", "code", "arms_run"),
    [
        # nothing is served: S runs all the same, and there is nothing to compare
        (route(), 4, ["g0-F", "g0-N", "g0-P", "g0-S"]),
        # a server of the plan does not run the patch: the trial breaks off, and nothing of it passes either
        ("raise ImportError('a plugin that does not load')\n", 5, ["g0-F", "g0-N", "g0-P"]),
    ],
    ids=["runs to its end", "breaks off"],
)
def test_a_trial_of_the_tool_never_passes(world, patch_file, code, arms_run):
    done, plan = planned(world, *chain_of(world, patch_file), words=["--trial"])
    assert done.returncode == 0, done.stdout + done.stderr
    ended, said, runs = job(world, plan)
    why = "; ".join(said["decode-q1"]["why"])
    assert (ended, arms(runs)) == (code, arms_run), why
    assert said["decode-q1"]["outcome"] == "trial_only" == said["decode-q1"]["together"], said
    assert "accepts nothing" in why, why
    spent = {one["step"]: one for one in json.loads((runs / "timing.json").read_text())}
    assert {"aiter", "g0-P", "g0-N", "g0-F", "judge"} <= set(spent), spent
    assert all(one["seconds"] >= 0 for one in spent.values())
    facts = json.loads((runs / "g0-N/facts.json").read_text())
    assert facts["requests_s"] >= 0 and facts["stop_s"] >= 0
    if code == 4:
        assert "no served call was compared" in why and {"g0-S", "g0-S shadow"} <= set(spent), why


def test_a_trial_with_a_served_kernel_is_no_pass_either(real_world):
    done, plan = planned(real_world, *chain_of(real_world, real_route(), function="score"), words=["--trial"])
    assert done.returncode == 0, done.stdout + done.stderr
    ended, said, _ = job(real_world, plan, paths=[REPO])
    why = "; ".join(said["decode-q1"]["why"])
    assert (ended, said["decode-q1"]["outcome"]) == (4, "trial_only"), why
    assert "calls compared:" in why, why  # what was found is said


def test_the_server_gets_the_image_environment_of_the_plan(world):
    image = world / "config.json"
    paths = f"PYTHONPATH={world / 'image'}"
    image.write_text(
        json.dumps({"config": {"Env": [paths, "STAND_IN_NOISE=1", f"PATH={os.environ['PATH']}"]}})
    )
    done, plan = planned(world, *chain_of(world, route()), words=["--image-env", image])
    assert done.returncode == 0, done.stdout + done.stderr
    # the noise is the image's to set, and the job's own PYTHONPATH is not what finds the engine
    outcome, why, _ = checked(world, plan)
    assert outcome == "undecided" and "differs from itself" in why, why


def card_serve():
    spec = importlib.util.spec_from_file_location("card_serve", CARD / "serve.py")
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)
    return serve


def test_the_server_gets_what_the_install_wrote_down(tmp_path, monkeypatch):
    serve = card_serve()
    (tmp_path / "image_env.json").write_text(json.dumps({"HOME": "/image"}))
    for name in serve.INSTALLED:
        monkeypatch.setenv(name, f"as installed: {name}")
    monkeypatch.setenv("NOT_THE_INSTALLS", "1")
    env = serve.server_env(tmp_path, {"server": {}})
    assert {name: env[name] for name in serve.INSTALLED} == {
        name: f"as installed: {name}" for name in serve.INSTALLED
    }
    assert env["HOME"] == "/image" and "NOT_THE_INSTALLS" not in env
    # the names are the ones the install script writes down, no more and no fewer
    written = re.search(
        r"for name in (FLYDSL[A-Z_\s\\]+); do", (REPO / "scripts/install_aklr.sh").read_text()
    )
    assert set(written[1].replace("\\", " ").split()) == set(serve.INSTALLED)


@pytest.mark.parametrize("arm", ["P", "N", "S"])
def test_the_ranks_are_waited_for_before_a_server_is_left_to_be_stopped(tmp_path, monkeypatch, arm):
    serve = card_serve()
    done = []
    monkeypatch.setattr(serve, "post", lambda *a, **k: None)
    monkeypatch.setattr(serve, "ask", lambda port, model, prompt, *a: done.append(prompt) or {"status": 200})
    monkeypatch.setattr(serve, "settle", lambda args, plan, facts: done.append("waited"))
    plan = {"server": {"command": []}, "passes": 1, "request_s": 1}
    said = {"serial": ["one"], "load": ["two", "three"], "concurrency": 2, "max_tokens": 1}
    serve.drive(argparse.Namespace(arm=arm, out=tmp_path), plan, said, 0, {})
    assert done[-1] == "waited", done
    assert "two" in done, done  # every arm takes the load segment


def test_a_server_is_held_to_what_the_sample_was_launched_with(tmp_path, monkeypatch):
    serve = card_serve()
    sampled = {"HF_HUB_OFFLINE": "1", "AKLR_AITER_PLUGIN": "1", "AKLR_DISABLE": "0", "PYTHONPATH": "/sampled"}
    plan = {"server": {"env": {"HF_HUB_OFFLINE": "1"}}, "sampled_env": sampled}
    monkeypatch.setenv("SET_ON_THE_MACHINE", "1")
    monkeypatch.setenv("PYTHONPATH", "/job")
    env = serve.server_env(tmp_path, plan)
    assert (
        env["AKLR_AITER_PLUGIN"] == "1" and env["SET_ON_THE_MACHINE"] == "1" and env["PYTHONPATH"] == "/job"
    )
    group = {"contracts": ["a@1", "b@1"]}
    off = {"AKLR_DISABLE": "a@1,b@1"}
    assert serve.unlike_sample(plan, group, "P", env) == []
    assert serve.unlike_sample(plan, group, "N", env | off) == []
    assert serve.unlike_sample(plan, group, "N", env) == ["AKLR_DISABLE"]
    assert serve.unlike_sample(plan, group, "S", env | off) == ["AKLR_DISABLE"]
    without = {name: value for name, value in env.items() if name != "AKLR_AITER_PLUGIN"}
    assert serve.unlike_sample(plan, group, "S", without) == ["AKLR_AITER_PLUGIN"]
    assert serve.unlike_sample(plan, group, "P", env | {"AKLR_AITER_PLUGIN": "capture"}) == [
        "AKLR_AITER_PLUGIN"
    ]
    assert serve.unlike_sample(plan, group, "P", env | {"AKLR_ANOTHER": "1"}) == ["AKLR_ANOTHER"]
    # what the card and the install set is not the sample's to say
    assert (
        serve.unlike_sample(plan, group, "P", env | {"AKLR_TRACE": "op", "AKLR_KERNEL_CACHE_DIR": "/c"}) == []
    )
    assert serve.unlike_sample(plan | {"sampled_env": None}, group, "P", {}) == []


def test_what_only_this_run_put_in_its_environment_is_not_the_servers(tmp_path, monkeypatch):
    serve = card_serve()
    plan, group = {"server": {}, "sampled_env": {"HF_HUB_OFFLINE": "1"}}, {"contracts": []}
    scripts = str(CARD.parents[1])
    monkeypatch.setenv("AKLR_EXECUTION_FILE", "/job/execution.json")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([scripts, "/image"]))
    env = serve.server_env(tmp_path, plan)
    got = (env.get("AKLR_EXECUTION_FILE"), env.get("PYTHONPATH"))  # only these show where it fails
    assert got == (None, "/image")
    assert serve.unlike_sample(plan, group, "P", env) == []
    monkeypatch.setenv("PYTHONPATH", scripts)
    left = serve.server_env(tmp_path, plan).get("PYTHONPATH")
    assert left is None
    # where the sample's server had it, a server gets the sample's
    had = plan | {"sampled_env": {"AKLR_EXECUTION_FILE": "/sampled"}}
    theirs = serve.server_env(tmp_path, had).get("AKLR_EXECUTION_FILE")
    assert theirs == "/sampled"
    # any other switch the sample's server did not have still stops the server
    monkeypatch.setenv("AKLR_ANOTHER", "1")
    differs = serve.unlike_sample(plan, group, "P", serve.server_env(tmp_path, plan))
    assert differs == ["AKLR_ANOTHER"]


def test_the_network_the_ranks_meet_on_is_the_machines_and_not_the_samples(tmp_path, monkeypatch):
    serve = card_serve()
    plan = {"server": {}, "sampled_env": {"GLOO_SOCKET_IFNAME": "eth0"}}
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)
    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    assert serve.server_env(tmp_path, plan)["GLOO_SOCKET_IFNAME"] == "eth0"
    for name in serve.NETWORK:
        monkeypatch.setenv(name, "lo")
    env = serve.server_env(tmp_path, plan)
    assert {env[name] for name in serve.NETWORK} == {"lo"}
    assert serve.unlike_sample(plan, {"contracts": []}, "P", env) == []
    # where the image's environment is given too, which carries none of this process's
    (tmp_path / "image_env.json").write_text("{}")
    assert serve.server_env(tmp_path, {"server": {}})["NCCL_SOCKET_IFNAME"] == "lo"


def test_the_environment_is_what_each_process_recorded_and_a_missing_record_does_not_stand(tmp_path):
    serve = card_serve()
    plan = {"sampled_env": {"HF_HUB_OFFLINE": "1"}}
    server = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:

        def checked_env():
            return serve.env_check(plan, {"contracts": []}, "P", server, tmp_path)

        assert checked_env() == ([], ["a process of the server left no record of its environment"])
        (tmp_path / f"env-{server.pid}.json").write_text(json.dumps({"HF_HUB_OFFLINE": "1"}))
        assert checked_env() == ([], [])
        (tmp_path / f"env-{server.pid}.json").write_text(json.dumps({"HF_HUB_OFFLINE": "0"}))
        assert checked_env() == (["HF_HUB_OFFLINE"], [])
    finally:
        server.kill()
        server.wait()
    assert checked_env() == ([], ["no process of the server could be read"])


def test_a_record_that_fails_leaves_the_calls_watched(tmp_path):
    probe = CARD / "probe"
    config = tmp_path / "probe.json"
    config.write_text(json.dumps({"out": str(tmp_path), "env": 5}))  # no list of names: the record fails
    env = os.environ | {"PYTHONPATH": str(probe), "PS_CARD_PROBE": str(config)}
    done = subprocess.run(
        [sys.executable, "-c", "pass"], env=env, capture_output=True, text=True, timeout=600
    )
    assert "card probe left no environment" in done.stderr and "not started" not in done.stderr, done.stderr
    assert list(tmp_path.glob("stacks-*.txt")) and not list(tmp_path.glob("env-*.json"))


def test_a_collective_that_raises_is_not_one_a_rank_is_inside(tmp_path):
    spec = importlib.util.spec_from_file_location("card_probe_raises", CARD / "probe" / "card_probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    counted = probe.Recorder({"out": str(tmp_path)}).counting("a.gather", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        counted()
    state = json.loads((tmp_path / f"comm-{os.getpid()}.json").read_text())
    assert state["last"]["state"] == "raised"
    assert card_serve().incomplete([state]) is None


def test_graphs_are_off_however_the_sample_turned_them_on(tmp_path):
    serve = card_serve()
    given = ["python", "-m", "x", "--cuda-graph-config", '{"decode":{"backend":"full"}}', "--tp", "1"]
    given += ["--cuda-graph-config={}", "--cuda-graph-backend-decode=full"]
    off = ["--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill", "disabled"]
    assert serve.command_of(given, "N", "/w", 1, "py") == ["py", "-m", "x", "--tp", "1", *off]
    assert serve.command_of(given, "P", "/w", 1, "py") == ["py", *given[1:]]


def test_a_server_that_leaves_no_record_is_driven_and_nothing_of_it_passes(world, monkeypatch):
    monkeypatch.setenv("STAND_IN_UNRECORDED", "1")
    words = ["--capture-manifest", manifest_of(world, LAUNCHED), "--request-seconds", 90]
    done, plan = planned(world, *chain_of(world, route()), words=words)
    assert done.returncode == 0, done.stdout + done.stderr
    code, said, runs = job(world, plan)
    one = said["decode-q1"]
    why = "; ".join(one["why"])
    assert (code, one["outcome"], one["seen"]) == (1, "undecided", "wired_native"), why
    assert "not checked in arm P: a process of the server left no record" in why, why
    facts = json.loads((runs / "g0-P/facts.json").read_text())
    assert facts["env_differs"] == [] and facts["fault"] is None and facts["load"], facts
    assert arms(runs) == ["g0-F", "g0-N", "g0-P"]


def test_no_server_of_its_own_is_started_for_what_could_not_be_checked(real_world, monkeypatch):
    monkeypatch.setenv("STAND_IN_UNRECORDED", "1")
    given = chain_of(real_world, real_route(), function="score")
    words = ["--capture-manifest", manifest_of(real_world, LAUNCHED)]
    done, plan = planned(real_world, *given, measured=measured(real_world), words=words)
    assert done.returncode == 0, done.stdout + done.stderr
    assert len(json.loads((plan / "plan.json").read_text())["groups"]) == 3
    code, said, runs = job(real_world, plan, paths=[REPO])
    assert code == 1, said
    assert {q["outcome"] for q in said.values()} == {"undecided"}, said
    assert {q["seen"] for q in said.values()} == {"wired_served"}, said
    assert {name.split("-")[0] for name in arms(runs)} == {"g0"}


@pytest.mark.parametrize("trial", [True, False], ids=["a trial", "no trial"])
def test_a_trial_goes_on_past_what_the_engine_does_not_let_be_seen(world, trial):
    env = {"STAND_IN_UNFLUSHED": "1", "STAND_IN_BUSY": "1", "STAND_IN_LATE": "1"}
    words = ["--first-seconds", 2, "--request-seconds", 90] + (["--trial"] if trial else [])
    done, plan = planned(world, *chain_of(world, route(), env=env), words=words)
    assert done.returncode == 0, done.stdout + done.stderr
    code, said, runs = job(world, plan)
    why = "; ".join(said["decode-q1"]["why"])
    facts = json.loads((runs / "g0-N/facts.json").read_text())
    if not trial:
        assert (code, said["decode-q1"]["outcome"]) == (1, "undecided"), why
        assert facts["fault"] == "a request did not return within 2 s" and "unchecked" not in facts, facts
        return
    assert (code, said["decode-q1"]["outcome"]) == (4, "trial_only"), why
    assert "seen" not in said["decode-q1"], said  # nothing that reads as a pass
    assert facts["fault"] is None and len(facts["passes"]) == 2, facts
    for unseen in (
        "a first request did not return",
        "was not seen to be done",
        "was not flushed before pass 2",
    ):
        assert "not checked in arm N: " in why and unseen in why, why


def test_outside_a_trial_a_cache_that_is_not_flushed_is_a_fault(world):
    done, plan = planned(world, *chain_of(world, route(), env={"STAND_IN_UNFLUSHED": "1"}))
    assert done.returncode == 0, done.stdout + done.stderr
    _, _, runs = checked(world, plan, arms=("N",))
    fault = json.loads((runs / "g0-N/facts.json").read_text())["fault"]
    assert "could not be driven: HTTPError" in fault, fault


@pytest.mark.parametrize(
    ("says", "outcome", "said"),
    [
        ("Scheduler hit an exception: Traceback (most recent call last):", "failed", "logs tracebacks"),
        (
            "card probe not started: OSError: no",
            "undecided",
            "not checked in arm P: a process of the server: card",
        ),
    ],
    ids=["a traceback behind the engine's words", "a probe that did not start"],
)
def test_what_the_patched_server_logs_is_read(world, says, outcome, said):
    done, plan = planned(world, *chain_of(world, route(), env={"STAND_IN_SAYS": says}))
    assert done.returncode == 0, done.stdout + done.stderr
    ended, why, _ = checked(world, plan)
    assert ended == outcome and said in why, why


def test_a_dispatcher_that_could_not_be_watched_decides_nothing(world):
    done, plan = planned(world, *chain_of(world, route()))
    assert done.returncode == 0, done.stdout + done.stderr
    outcome, why, runs = checked(world, plan)
    assert outcome == "wired_native", why
    for arm in ("P", "F"):
        for file in (runs / f"g0-{arm}/calls").glob("calls-*.jsonl"):
            lines = [json.loads(text) for text in file.read_text().splitlines()]
            for line in lines:
                if "wrapped" in line:
                    line["missing"] = {"aklr.core.runtime.dispatch._dispatcher": "ImportError: no"}
                else:
                    line["asked"] = []
            file.write_text("".join(json.dumps(line) + "\n" for line in lines))
        done = run("judge.py", "--plan", plan, "--runs", runs)
        one = json.loads((runs / "judge.json").read_text())["decode-q1"]
        # asked for nothing by what was watched: not a route that never asked
        assert done.returncode == 0 and one["outcome"] == "undecided", one
        assert "dispatcher could not be watched" in "; ".join(one["why"]), one


def test_a_commit_the_installed_aiter_does_not_name_is_not_checked(world):
    (world / "image/amd_aiter-0.dist-info/direct_url.json").unlink()
    done, plan = planned(world, *chain_of(world, route()))
    assert done.returncode == 0, done.stdout + done.stderr
    code, said, runs = job(world, plan)
    one = said["decode-q1"]
    why = "; ".join(one["why"])
    assert (code, one["outcome"], one["seen"]) == (1, "undecided", "wired_native"), why
    assert "not checked: the installed AITER is of no known commit" in why, why
    assert json.loads((runs / "aiter.json").read_text())["unchecked"]
    assert arms(runs) == ["g0-F", "g0-N", "g0-P"]


def manifest_of(world, env):
    file = world / "manifest.json"
    file.write_text(json.dumps({"launch": {"profile": {"env": env}}}))
    return file


LAUNCHED = {
    "AKLR_SGLANG_PLUGIN": "1",
    "AKLR_AITER_PLUGIN": "1",
    "AKLR_DISABLE": "0",
    "PYTHONPATH": "/sampled",
}


@pytest.mark.parametrize("plugin", ["1", "0"], ids=["as launched", "not as launched"])
def test_a_server_that_is_not_the_samples_gets_no_request_and_none_follows(world, plugin):
    words = ["--capture-manifest", manifest_of(world, LAUNCHED | {"AKLR_SGLANG_PLUGIN": plugin})]
    words += ["--ready-seconds", 120, "--request-seconds", 90]
    done, plan = planned(world, *chain_of(world, route()), words=words)
    assert done.returncode == 0, done.stdout + done.stderr
    held = json.loads((plan / "plan.json").read_text())
    assert (held["ready_timeout_s"], held["request_s"], held["sampled_env"]["AKLR_AITER_PLUGIN"]) == (
        120,
        90,
        "1",
    )
    code, said, runs = job(world, plan)
    why = "; ".join(said["decode-q1"]["why"])
    served = json.loads((runs / "g0-P/facts.json").read_text())
    if plugin == "1":
        assert (code, served["env_differs"], said["decode-q1"]["outcome"]) == (0, [], "wired_native"), why
        assert arms(runs) == ["g0-F", "g0-N", "g0-P"]
    else:
        assert (code, served["env_differs"], arms(runs)) == (1, ["AKLR_SGLANG_PLUGIN"], ["g0-P"]), why
        assert served["ready"] and "passes" not in served and "not the sample's" in why, why


@pytest.mark.parametrize(
    ("held", "said"),
    [
        ({"launch": {"profile": {"env": {"AKLR_DISABLE": "0"}}}}, "is of another server"),
        ({"launch": {"profile": {"env": {"AKLR_DISABLE": "0", "STAND_IN_AFTER": "2"}}}}, "STAND_IN_AFTER"),
        ({"launch": {}}, "does not say what the sample's server was launched with"),
        ({"launch": {"profile": {"env": {}}}}, "does not say what the sample's server was launched with"),
    ],
    ids=["lacks a setting", "says another", "says nothing", "says nothing at all"],
)
def test_a_record_of_another_launch_makes_no_plan(world, held, said):
    file = world / "manifest.json"
    file.write_text(json.dumps(held))
    given = chain_of(world, route(), env={"STAND_IN_AFTER": "1"})
    done, _ = planned(world, *given, words=["--capture-manifest", file])
    assert done.returncode != 0 and said in done.stderr, done.stdout + done.stderr


def test_a_function_that_does_more_than_the_op_is_judged_against_the_baseline(real_world):
    outcome, why, runs = compared(real_world, real_route(), function="forward", env={"STAND_IN_AFTER": "1"})
    assert outcome == "wired_served" and "against the contract's Baseline" in why, why
    assert shadow_of(runs)["rulers"] == ["baseline"]


def test_a_baseline_that_is_not_what_the_sample_ran_does_not_stand_for_the_engine(real_world):
    sample = {"env": {"STAND_IN_AFTER": "1"}, "native": ["aten::convolution"]}
    outcome, why, _ = compared(real_world, real_route(), function="forward", **sample)
    assert outcome == "undecided" and "not shown to be the engine's" in why, why


def test_without_a_baseline_that_runs_a_longer_function_is_not_judged(real_world):
    shutil.rmtree(real_world / "image/aiter")
    outcome, why, _ = compared(real_world, real_route(), function="forward", env={"STAND_IN_AFTER": "1"})
    assert outcome == "undecided" and "aiter" in why, why


def test_without_the_comparison_a_served_kernel_stays_unchecked(real_world):
    outcome, why, _ = compared(real_world, real_route(), arms=("P", "N", "F"))
    assert outcome == "wired_numbers_unchecked", why


def test_what_a_function_returned_is_held_to_itself_whatever_its_type():
    sys.path[:0] = [str(REPO), str(CARD.parents[1])]
    import torch
    from discover.card.shadow import apart

    ids = torch.arange(20)
    assert apart([ids], [ids]) == (0.0, 1)
    # indices a route forgot to shift are far apart; one swapped pair of near-equal scores is not
    assert apart([ids + 1], [ids]) == (1.0, 1)
    assert apart([ids.index_select(0, torch.tensor([1, 0, *range(2, 20)]))], [ids])[0] == 0.1
    values = torch.ones(8, dtype=torch.bfloat16)
    assert apart([values * 2], [values]) == (1.0, 1)
    assert apart([values], [values[:4]])[0] > 1 and apart([], []) == (0.0, 0)


def test_compared_calls_reach_past_the_first_layers():
    import importlib.util

    import torch

    spec = importlib.util.spec_from_file_location("card_probe_alone", CARD / "probe" / "card_probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    recorder = probe.Recorder({"shadow": {"every": 7, "calls": 3, "total": 3}})

    def compared(request, name, rows, calls):
        return [n for n in range(calls) if recorder.chosen(request, name, (torch.zeros(rows, 2),), {})]

    # one request, function and set of shapes: the first call, then each seventh, and no more than asked
    assert compared("0", "moe", 16, 40) == [0, 7, 14]
    # other shapes are counted apart, and no more than "total" calls are compared beyond the first ones
    assert compared("0", "moe", 1, 40) == [0, 7]
    # the judging is by request: every one has its first call of each shape, however many were compared before
    assert compared("1", "moe", 16, 40) == [0]
    assert compared("load", "score", 16, 40) == [0]
    # a second pass of a request goes on counting where the first ended
    assert compared("1", "moe", 16, 1) == []
    # an engine's own group says which ranks it holds; a process that has joined nothing is among none

    class Coordinator:
        ranks = [3, 1]

    assert probe.members((Coordinator(), torch.zeros(1)), {}) == [1, 3]
    assert probe.members((torch.zeros(1),), {}) == []


def review(world, patch_file, **changed):
    """A reviewer's record of the patch, and the words that give it to plan.py."""
    said = {
        "patch_sha256": hashlib.sha256(patch_file.read_bytes()).hexdigest(),
        "reviewer": "a-reviewer",
        "conclusion": "isolated_run_ok",
        "cause": "check_environment",
        "why": "it changes a route and its test, and calls nothing outside them",
    }
    record = world / "review.json"
    record.write_text(json.dumps({k: v for k, v in (said | changed).items() if v is not None}))
    return ("--review-record", record)


NOTHING_DECIDED = {
    "verdict": "undecided",
    "why": "the check cannot import the engine here",
    "cause_code": "missing_module",
    "aiter": SAMPLE_AITER,
}
# undecided for a reason of the patch, or with none given in the check's own codes
OF_THE_PATCH = NOTHING_DECIDED | {"cause_code": "test_failed"}
WITHOUT_A_CODE = {k: v for k, v in NOTHING_DECIDED.items() if k != "cause_code"}


@pytest.mark.parametrize(
    ("record", "sample", "said"),
    [
        (None, {}, "no review record is of this patch"),
        ({"patch_sha256": "0" * 64}, {}, "no review record is of this patch"),
        ({"conclusion": "do_not_verify"}, {}, "says do_not_verify"),
        ({"conclusion": "safe_to_trial"}, {}, "says safe_to_trial"),
        ({"cause": "patch"}, {}, "puts it down to patch"),
        ({"cause": None}, {}, "puts it down to nothing"),
        ({}, {"checked": OF_THE_PATCH}, "the check gives test_failed"),
        ({}, {"checked": WITHOUT_A_CODE}, "the check gives no cause code"),
        # the record cannot name the cause for the check
        ({"cause_code": "no_reference"}, {"checked": WITHOUT_A_CODE}, "the check gives no cause code"),
        ({"reviewer": None}, {}, "is not a review record"),
        ({}, {"checked": {"verdict": "not_taken", "aiter": SAMPLE_AITER}}, "not found taken: not_taken"),
        ({}, {"checked": NOTHING_DECIDED | {"numbers": {"status": "differ"}}}, "not found taken"),
        ({}, {"holds": ["constants"]}, "a number that was not read"),
        ({}, {"tests": 1}, "its tests did not pass"),
    ],
    ids=[
        "no record",
        "another patch",
        "says no",
        "for a trial alone",
        "the record names the patch",
        "the record names nothing",
        "the patch's fault",
        "no cause code",
        "a cause in the record alone",
        "no reviewer",
        "not taken",
        "numbers differ",
        "constants",
        "tests",
    ],
)
def test_a_review_record_stands_for_an_undecided_check_and_nothing_else(world, record, sample, said):
    chain, patch = chain_of(world, route(), **{"checked": NOTHING_DECIDED} | sample)
    done, _ = planned(world, chain, patch, words=() if record is None else review(world, patch, **record))
    assert done.returncode != 0 and said in done.stdout + done.stderr, done.stdout + done.stderr


OF_A_TRIAL = {"conclusion": "safe_to_trial"}


@pytest.mark.parametrize(
    ("record", "sample", "said"),
    [
        (OF_A_TRIAL, {}, None),
        (OF_A_TRIAL, {"checked": WITHOUT_A_CODE}, None),
        ({}, {}, None),
        ({}, {"checked": OF_THE_PATCH}, "the check gives test_failed"),
        # a person who read it needs no code of the check's
        ({"conclusion": "verify_on_card"}, {"checked": WITHOUT_A_CODE}, None),
        (OF_A_TRIAL | {"patch_sha256": "0" * 64}, {}, "no review record is of this patch"),
        (OF_A_TRIAL, {"checked": NOTHING_DECIDED | {"numbers": {"status": "differ"}}}, "not found taken"),
        (OF_A_TRIAL, {"tests": 1}, "its tests did not pass"),
        ({"conclusion": "do_not_run"}, {}, "says do_not_run"),
    ],
    ids=[
        "safe to trial",
        "trial with no code",
        "may run",
        "may run, the patch's fault",
        "a person's",
        "another patch",
        "numbers differ",
        "tests",
        "says no",
    ],
)
def test_what_a_trial_takes_of_a_review_record(world, record, sample, said):
    chain, patch = chain_of(world, route(), **{"checked": NOTHING_DECIDED} | sample)
    done, plan = planned(world, chain, patch, words=["--trial", *review(world, patch, **record)])
    if said is not None:
        assert done.returncode != 0 and said in done.stdout + done.stderr, done.stdout + done.stderr
        return
    assert done.returncode == 0, done.stdout + done.stderr
    carried = json.loads((plan / "plan.json").read_text())["questions"]["decode-q1"]["review"]
    assert carried["conclusion"] == record.get("conclusion", "isolated_run_ok")


def test_a_machine_that_has_the_scripts_alone_runs_the_job(world, monkeypatch):
    # a machine gets the scripts directory and no checkout around it
    done, plan = planned(world, *chain_of(world, route()), words=["--trial"])
    assert done.returncode == 0, done.stdout + done.stderr
    with tempfile.TemporaryDirectory(dir="/tmp") as alone:
        shutil.copytree(
            CARD.parents[1], Path(alone) / "scripts", ignore=shutil.ignore_patterns("__pycache__")
        )
        monkeypatch.setattr(sys.modules[__name__], "CARD", Path(alone) / "scripts/discover/card")
        ended, said, _ = job(world, plan)
    assert (ended, said["decode-q1"]["outcome"]) == (4, "trial_only"), said["decode-q1"]["why"]


def test_a_trial_on_a_record_of_its_own_says_so_and_passes_nothing(world):
    chain, patch = chain_of(world, route(), checked=NOTHING_DECIDED)
    done, plan = planned(world, chain, patch, words=["--trial", *review(world, patch, **OF_A_TRIAL)])
    assert done.returncode == 0, done.stdout + done.stderr
    ended, said, _ = job(world, plan)
    why = said["decode-q1"]["why"]
    assert (ended, said["decode-q1"]["outcome"]) == (4, "trial_only"), why
    assert (
        why[1] == "undecided without a card: on a card for this trial alone, by the review of a-reviewer"
    ), why


def test_a_reviewed_patch_goes_on_a_card_and_the_outcome_says_by_whose_review(world):
    chain, patch = chain_of(world, route(), checked=NOTHING_DECIDED)
    done, plan = planned(world, chain, patch, words=review(world, patch))
    assert done.returncode == 0 and "on a card by a review record" in done.stdout, done.stdout + done.stderr
    record = json.loads((plan / "plan.json").read_text())["questions"]["decode-q1"]["review"]
    assert record["reviewer"] == "a-reviewer" and record["check_said"] == NOTHING_DECIDED["why"]
    _, why, runs = checked(world, plan)
    assert json.loads((runs / "judge.json").read_text())["decode-q1"]["review"] == record
    assert why.startswith("undecided without a card: on a card by the review of a-reviewer"), why


SCHEMA_FILE = "aklr/plugins/demo/impls/triton/gemm/a.json"
COMPARE_SCRIPT = "harness/automations/shepherd/scripts/discover/supplement/compare.py"
ANOTHER_AITER = {"commit": "2" * 40}


def table(aklr=0.5, native=1.0):
    """Errors of both kernels on the one output, as a comparison holds them."""
    return {
        metric: {"native": {"out": native}, "aklr": {"out": aklr}}
        for metric in ("max_abs", "mean_abs", "relative_l2", "rmse")
    }


def held_case(status="unchecked"):
    """What the handover says of a question held on a small constant."""
    native = {"1e-06": ["sglang/srt/model.py:1"]} if status == "differ" else {}
    return {
        "takeover": {"contract": "gemm@1.0", "params": {"a": "x"}},
        "args": [{"name": "x", "shape": [4, 8], "dtype": "bfloat16"}],
        "constants": {"status": status, "native": native, "reference": {"1e-10": ["aklr/plugins/ref.py:1"]}},
    }


def measured_on_a_card(world, point=None, **changed):
    """A schema file in the tree and a comparison of its kernel with the engine's own, as the driver writes one."""
    tree = world / "tree"
    schema = {
        "contract_id": "gemm@1.0",
        "outputs": {"out": {}},
        "kernel": {"sources": [{"path": "k.py", "content": "x = 1\n"}]},
    }
    write(tree, {SCHEMA_FILE: json.dumps(schema), "aklr/plugins/ref.py": "FLOOR = 1e-10\n"})
    git(tree, "add", "-A")
    git(tree, "commit", "-qm", "a schema")
    held = {
        "axes": {"n": 4},
        "inputs": {"a": {"shape": [4, 8], "dtype": "bfloat16"}},
        "baseline_check": {"cardless": {"status": "unchecked"}, "card": {"status": "same_by_kernels"}},
        "seeds": [0, 1, 2],
        "errors": table(),
        "errors_floorfree": table(),
        "floor_rows": [{"tier": 1e-12, "errors": table(), "errors_floorfree": table()}],
    }
    script = (REPO / COMPARE_SCRIPT).read_bytes()
    said = {
        "kind": "native_compare",
        "version": "1",
        "contract": "gemm@1.0",
        "schema": SCHEMA_FILE,
        "schema_sha256": hashlib.sha256((tree / SCHEMA_FILE).read_bytes()).hexdigest(),
        "kernel_sources_sha256": {f"{SCHEMA_FILE}#k.py": hashlib.sha256(b"x = 1\n").hexdigest()},
        "aiter": SAMPLE_AITER,
        "compare": {"script": COMPARE_SCRIPT, "sha256": hashlib.sha256(script).hexdigest()},
        "card": {"before": {"passed": True}, "after": {"passed": True}},
        "sample_points_without_kernel": [],
        "verdict": "not_less_exact",
        "points": [held | (point or {})],
    } | changed
    file = world / "compare.json"
    file.write_text(json.dumps(said))
    return ("--compare", file)


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        (
            {"point": {"inputs": {"a": {"shape": [8, 8], "dtype": "bfloat16"}}}},
            "no point has the shapes and types",
        ),
        ({"aiter": ANOTHER_AITER}, "it ran AITER 222"),
        ({"point": {"errors": table(aklr=2.0)}}, "is 2, over the engine's 1"),
        ({"point": {"errors_floorfree": table(aklr=2.0)}}, "no floor: max_abs of out is 2"),
        (
            {"point": {"floor_rows": [{"tier": 1e-12, "errors": table(aklr=2.0)}]}},
            "tier 1e-12: max_abs of out is 2",
        ),
        ({"point": {"floor_rows": []}}, "rows of very small values"),
        ({"point": {"errors": {"max_abs": table()["max_abs"]}}}, "lacks mean_abs"),
        (
            {"kernel_sources_sha256": {f"{SCHEMA_FILE}#k.py": "0" * 64}},
            "sources are not the ones it measured",
        ),
        ({"schema_sha256": "0" * 64}, "its schema file is not the one"),
        ({"compare": {"script": COMPARE_SCRIPT, "sha256": "0" * 64}}, "is not the script that compared"),
        (
            {"point": {"baseline_check": {"card": {"status": "not_established"}}}},
            "not shown to be what the sample ran",
        ),
        ({"card": {"before": {"passed": True}, "after": {"passed": False}}}, "after it did not pass"),
        ({"sample_points_without_kernel": [{"n": 16}]}, "shapes it had no kernel at"),
        ({"verdict": "less_exact"}, "its own verdict is less_exact"),
        ({"contract": "other@1.0"}, "names a contract no question takes"),
        ({"stand_in": "not a measurement"}, "was made with stand-ins"),
    ],
    ids=[
        "shape not covered",
        "another AITER",
        "over the engine",
        "over it without a floor",
        "over it on small rows",
        "no small rows",
        "a metric missing",
        "kernel changed",
        "schema changed",
        "script changed",
        "engine's own not shown",
        "card failed after",
        "a shape without a kernel",
        "its own verdict",
        "another contract",
        "made with stand-ins",
    ],
)
def test_a_measurement_that_does_not_show_it_releases_no_hold(world, changed, said):
    words = measured_on_a_card(world, **changed)
    chain, patch = chain_of(world, route(), holds=["constants"], more=held_case())
    done, _ = planned(world, chain, patch, words=words)
    assert done.returncode != 0 and said in done.stdout + done.stderr, done.stdout + done.stderr


def reading(world, verdict="agree", reviewer="another-reader", conclusion="confirmed", source="EPS = 1e-6\n"):
    """A person's reading of both sources, a second person's word on it and the sources it was read from."""
    native = world / "native"
    write(native, {"sglang/srt/model.py": "EPS = 1e-6\n"})
    aklr = (world / "tree/aklr/plugins/ref.py").read_bytes()
    record = {
        "contract": "gemm@1.0",
        "native": {"package": "sglang", "file": "sglang/srt/model.py", "function": "mlp"},
        "sources": {
            "sglang": {"sglang/srt/model.py": hashlib.sha256(b"EPS = 1e-6\n").hexdigest()},
            "aklr": {"aklr/plugins/ref.py": hashlib.sha256(aklr).hexdigest()},
        },
        "constants": ["1e-06", "1e-10"],
        "verdict": verdict,
        "basis": ["sglang/srt/model.py:1 is a default the call overrides"],
        "by": "a-reader",
    } | ({"difference": "by a factor"} if verdict == "differ" else {})
    write(native, {"sglang/srt/model.py": source})
    records, word = world / "record.json", world / "record_review.json"
    records.write_text(json.dumps({"schema": "aklr-verified-constants/1", "records": [record]}))
    digest = hashlib.sha256(records.read_bytes()).hexdigest()
    word.write_text(json.dumps({"record_sha256": digest, "reviewer": reviewer, "conclusion": conclusion}))
    return ("--constants-record", records, "--constants-review", word, "--source", f"sglang={native}")


@pytest.mark.parametrize(
    ("given", "said"),
    [
        (None, "do not hold the same numbers"),
        ({"verdict": "differ"}, "says they differ: by a factor"),
        ({"conclusion": "rejected"}, "says rejected"),
        ({"reviewer": "a-reader"}, "not confirmed by a second reader"),
        ({"source": "EPS = 1e-5\n"}, "is not the file that was read"),
    ],
    ids=[
        "no reading",
        "read to differ",
        "second reader against",
        "read and confirmed by one",
        "source changed",
    ],
)
def test_numbers_that_differ_are_not_released_by_measurement_alone(world, given, said):
    words = measured_on_a_card(world)
    words += () if given is None else reading(world, **given)
    chain, patch = chain_of(world, route(), holds=["constants"], more=held_case("differ"))
    done, _ = planned(world, chain, patch, words=words)
    assert done.returncode != 0 and said in done.stdout + done.stderr, done.stdout + done.stderr


def test_a_confirmed_reading_and_a_measurement_release_numbers_that_differ(world):
    words = measured_on_a_card(world, point={"floor_rows": []})
    words += reading(world)
    chain, patch = chain_of(world, route(), holds=["constants"], more=held_case("differ"))
    done, plan = planned(world, chain, patch, words=words)
    assert done.returncode == 0, done.stdout + done.stderr
    released = json.loads((plan / "plan.json").read_text())["questions"]["decode-q1"]["released"]
    assert released == [
        "a reading of both sources agrees (record.json, confirmed by another-reader)",
        "the hold on a number is released by measurement: compare.json",
    ]


def test_the_schema_file_held_is_the_one_a_server_copies(world):
    words = measured_on_a_card(world)
    chain, patch = chain_of(world, route(), holds=["constants"], more=held_case())
    with open(world / "tree" / SCHEMA_FILE, "a") as file:
        file.write("\n")  # not committed, and serve.py copies the file as it stands
    done, _ = planned(world, chain, patch, words=words)
    assert done.returncode != 0 and "its schema file is not the one" in done.stdout + done.stderr, done.stdout


def test_a_patch_that_changes_the_measured_schema_file_releases_nothing(world):
    words = measured_on_a_card(world)
    with open(world / "tree" / SCHEMA_FILE, "a") as file:
        file.write("\n")  # so that the patch carries it
    chain, patch = chain_of(world, route(), holds=["constants"], more=held_case())
    git(world / "tree", "checkout", "-q", "--", SCHEMA_FILE)
    done, plan = planned(world, chain, patch, words=words)
    said = f"a patch changes {SCHEMA_FILE}, the schema file its measurement is of"
    assert done.returncode != 0 and said in done.stdout + done.stderr, done.stdout + done.stderr
    # no server is left to run for it: nothing of the refused patch goes to a card
    assert not list(plan.glob("patches/*")) and not json.loads((plan / "plan.json").read_text())["groups"]


def test_a_hold_released_by_measurement_is_said_in_the_outcome(world):
    words = measured_on_a_card(world)
    chain, patch = chain_of(world, route(), holds=["constants"], more=held_case())
    done, plan = planned(world, chain, patch, words=words)
    said = "the hold on a number is released by measurement: compare.json"
    assert done.returncode == 0 and said in done.stdout, done.stdout + done.stderr
    _, verdicts, _ = job(world, plan)
    assert verdicts["decode-q1"]["why"][0] == said == verdicts["decode-q1"]["released"][0]


def test_a_held_question_without_a_measurement_gets_no_card(world):
    measured_on_a_card(world)
    chain, patch = chain_of(world, route(), holds=["constants"], more=held_case())
    done, _ = planned(world, chain, patch)
    assert done.returncode != 0 and "nothing measured the kernel" in done.stdout, done.stdout + done.stderr


def test_a_check_on_another_aiter_decided_nothing(world):
    checked = CHECKED | {"aiter": ANOTHER_AITER}
    chain, patch = chain_of(world, route(), checked=checked)
    done, _ = planned(world, chain, patch)
    assert done.returncode != 0 and "ran AITER 222" in done.stdout, done.stdout + done.stderr
    shutil.rmtree(world / "plan")
    done, plan = planned(world, chain, patch, words=review(world, patch))
    assert done.returncode == 0 and "on a card by a review record" in done.stdout, done.stdout + done.stderr
    assert json.loads((plan / "plan.json").read_text())["aiter"] == SAMPLE_AITER["commit"]


def test_a_sample_that_does_not_say_its_aiter_gets_no_card(world):
    chain, patch = chain_of(world, route(), more={"aiter": None})
    done, _ = planned(world, chain, patch, words=review(world, patch))
    assert done.returncode != 0 and "does not say which AITER" in done.stdout, done.stdout + done.stderr


def test_nothing_is_served_where_another_aiter_is_installed(world):
    sample = {"commit": "3" * 40}
    given = chain_of(world, route(), checked=CHECKED | {"aiter": sample}, more={"aiter": sample})
    done, plan = planned(world, *given)
    assert done.returncode == 0, done.stdout + done.stderr
    env = os.environ | {"PYTHONPATH": str(world / "image")}
    runs = world / "runs"
    words = ["--plan", plan, "--tree", world / "tree", "--weights", world, "--out", runs, "--device", "cpu"]
    done = run("job.py", *words, env=env)
    assert done.returncode == 2 and "nothing is served" in done.stdout, done.stdout + done.stderr
    assert (
        not arms(runs) and json.loads((runs / "aiter.json").read_text())["commit"] == SAMPLE_AITER["commit"]
    )


@pytest.mark.parametrize("how", ["checkout", "direct_url", "version", "unsaid"])
def test_the_commit_of_the_installed_aiter(tmp_path, how):
    home = "amd_aiter-0.dist-info"
    files = {"aiter/__init__.py": ""}
    if how == "direct_url":
        files = stand_in_aiter("4" * 40)
    elif how != "checkout":
        version = "0.1.dev1+g5555555555" if how == "version" else "0.1.30"
        files[f"{home}/METADATA"] = f"Metadata-Version: 2.1\nName: amd-aiter\nVersion: {version}\n"
    write(tmp_path / "installed", files)
    if how == "checkout":
        for words in (("init", "-q"), ("add", "-A"), ("commit", "-qm", "it")):
            git(tmp_path / "installed", *words)
        expected = git(tmp_path / "installed", "rev-parse", "HEAD").strip()
    else:
        expected = {"direct_url": "4" * 40, "version": "5555555555", "unsaid": None}[how]
    done = run("installed.py", env=os.environ | {"PYTHONPATH": str(tmp_path / "installed")})
    assert json.loads(done.stdout)["commit"] == expected, done.stdout + done.stderr


def test_ranks_that_do_not_do_the_same_are_told_apart_though_the_server_answers(real_world):
    patch_file = real_route(asks="torch.distributed.get_rank() != 1")
    given = chain_of(real_world, patch_file, function="score", **EIGHT)
    done, plan = planned(real_world, *given)
    assert done.returncode == 0, done.stdout + done.stderr
    code, said, _ = job(real_world, plan, paths=[REPO])
    why = "; ".join(said["decode-q1"]["why"])
    assert code == 1 and said["decode-q1"]["outcome"] == "undecided", why
    assert "arm P: served differs between the ranks" in why, why
    served = {rank: counts["served"] for rank, counts in said["decode-q1"]["ranks"]["P"].items()}
    assert "1" not in served or not served["1"], served


# each rank of STAND_IN_HALVES sums within its own four, so what differs between the fours is between groups
HALVES = {"env": EIGHT["env"] | {"STAND_IN_HALVES": "1"}, "words": EIGHT["words"]}
# rank 1 does not ask AKLR the first time, and does from then on
ONCE = (
    'torch.distributed.get_rank() != 1 or (torch.__dict__.setdefault("_asked", []).append(1) '
    'or len(torch.__dict__["_asked"]) > 1)'
)


@pytest.mark.parametrize(
    ("asks", "outcome"),
    [("torch.distributed.get_rank() < 4", "wired_served"), (ONCE, "undecided")],
    ids=["differs between groups", "one call less within a group"],
)
def test_ranks_are_held_equal_within_the_groups_the_server_talks_in(real_world, asks, outcome):
    given = chain_of(real_world, real_route(asks=asks), function="forward", **HALVES)
    done, plan = planned(real_world, *given, settle=1.5)
    assert done.returncode == 0, done.stdout + done.stderr
    code, said, _ = job(real_world, plan, paths=[REPO])
    why = "; ".join(said["decode-q1"]["why"])
    assert said["decode-q1"]["outcome"] == outcome and code == (outcome != "wired_served"), why
    counted = said["decode-q1"]["ranks"]["P"]
    assert {name.rpartition("@")[2] for name in counted["0"]["sampled"]} == {"0,1,2,3"}, counted
    assert {name.rpartition("@")[2] for name in counted["4"]["sampled"]} == {"4,5,6,7"}, counted
    if outcome == "wired_served":
        groups = said["decode-q1"]["between_groups"]["P"]["served"]
        assert groups["0,1,2,3"] and not groups["4,5,6,7"], groups
    else:
        assert "arm P: served differs between the ranks [0, 1, 2, 3] of a group" in why, why
        served = [sum(counted[str(rank)]["served"].values()) for rank in range(4)]
        assert served[1] == served[0] - 1 and served[0] == served[2] == served[3], served


WORLD, LOW, HIGH = "gather@0,1,2,3,4,5,6,7", "gather@0,1,2,3", "gather@4,5,6,7"


def ranks_said(out, changed):
    """comm-<pid>.json of eight ranks of one server: all in one group and in two of four, as probe/card_probe.py
    writes them, with ``changed`` {rank: {table: counts}} in place of what every rank of its four counted."""
    (out / "calls").mkdir(parents=True)
    states = []
    for rank in range(8):
        half = LOW if rank < 4 else HIGH
        state = {
            "pid": 100 + rank,
            "rank": rank,
            "served": {"gemm@1.0": 3},
            "handed_back": {},
            "sampled": {half: 2, WORLD: 1},
            "collectives": {half: 4, WORLD: 2, f"gather@{rank}": 1},  # a group of one says nothing
            "last": {"name": half, "state": "returned"},
        } | changed.get(rank, {})
        (out / "calls" / f"comm-{state['pid']}.json").write_text(json.dumps(state))
        states.append(state)
    return states


@pytest.mark.parametrize(
    ("changed", "differs", "stuck"),
    [
        ({}, None, None),
        ({rank: {"served": {"gemm@1.0": 9}} for rank in range(4, 8)}, None, None),
        (
            {
                rank: {"sampled": {HIGH: 7, WORLD: 1}, "collectives": {HIGH: 9, WORLD: 2}}
                for rank in range(4, 8)
            },
            None,
            None,
        ),
        ({6: {"served": {"gemm@1.0": 2}}}, "served differs between the ranks [4, 5, 6, 7]", None),
        ({2: {"handed_back": {"gemm@1.0": 1}}}, "handed back differs between the ranks [0, 1, 2, 3]", None),
        (
            {6: {"sampled": {HIGH: 2}, "collectives": {HIGH: 4}}},
            "sampled differs between the ranks [0, 1, 2, 3, 4, 5, 6, 7] of a group: gather",
            "entered gather a different number of times",
        ),
    ],
    ids=[
        "alike",
        "served between",
        "entered between",
        "served within",
        "handed back within",
        "one short of all",
    ],
)
def test_what_one_group_does_is_not_held_against_another(tmp_path, changed, differs, stuck):
    sys.path[:0] = [str(REPO), str(CARD.parents[1])]
    from discover.card import judge, serve

    states = ranks_said(tmp_path / "g0-P", changed)
    plan = {"server": {"command": ["serve", "--tp", "8", "--dcp-size", "4"]}}
    why = judge.apart(plan, tmp_path / "g0-P", {"gemm@1.0"})
    assert why is None if differs is None else differs in why, why
    why = serve.incomplete(states)
    assert why is None if stuck is None else stuck in why, why


@pytest.mark.parametrize("moves", ["collectives", "calls"])
def test_the_label_waits_until_no_rank_is_still_running(tmp_path, moves):
    sys.path[:0] = [str(REPO), str(CARD.parents[1])]
    import threading

    from discover.card import serve

    def said(rank, count, state):
        file = tmp_path / f"comm-{rank}.json"
        held = {"pid": rank, "rank": rank, "collectives": {"gather@0,1": 1}, "calls": {"m.f": 1}}
        held[moves] = {key: count for key in held[moves]}
        held["last"] = {"state": state}
        staged = file.with_suffix(".new")
        staged.write_text(json.dumps(held))
        staged.replace(file)

    said(0, 1, "returned")
    said(1, 1, "entered")
    assert not serve.settled(tmp_path, 0.1, 0.5)  # a rank is inside a collective

    def runs_on():
        # a step still running after the answer: the counts move for a while, with no rank seen inside
        for count in range(2, 8):
            said(0, count, "returned")
            said(1, count, "returned")
            time.sleep(0.1)

    said(1, 1, "returned")
    step = threading.Thread(target=runs_on)
    started = time.monotonic()
    step.start()
    assert serve.settled(tmp_path, 0.3, 10)
    assert time.monotonic() - started >= 0.8  # the steps' 0.5 s and more, then 0.3 s of quiet
    step.join()


@pytest.mark.parametrize("behind", ["collectives", "calls"])
def test_the_label_waits_for_a_rank_that_is_slow_to_what_the_others_have_done(tmp_path, behind):
    # nothing moves and no rank is inside a collective: rank 1 is merely late to the next call of its group
    sys.path[:0] = [str(REPO), str(CARD.parents[1])]
    import threading

    from discover.card import serve

    def said(rank, **done):
        held = {"pid": rank, "rank": rank, "collectives": {"gather@0,1": 2}, "calls": {"m.f": 2}}
        if done:
            held[behind] = {key: done["count"] for key in held[behind]}
        file = tmp_path / f"comm-{rank}.json"
        staged = file.with_suffix(".new")
        staged.write_text(json.dumps(held | {"last": {"state": "returned"}}))
        staged.replace(file)

    said(0)
    said(1, count=1)
    late = threading.Timer(1.0, said, args=(1,))
    started = time.monotonic()
    late.start()
    apart = []
    assert serve.settled(tmp_path, 0.1, 10, apart) and not apart
    assert time.monotonic() - started >= 1.0
    late.join()
    # ranks that stay apart do not do the same: waited for once, and then only until they are quiet
    said(1, count=1)
    started = time.monotonic()
    assert serve.settled(tmp_path, 0.1, 10, apart) and apart == [True]
    assert time.monotonic() - started >= serve.PATIENCE * 0.1
    started = time.monotonic()
    assert serve.settled(tmp_path, 0.1, 10, apart)
    assert time.monotonic() - started < serve.PATIENCE * 0.1


def test_a_rank_that_skips_a_collective_is_caught_and_the_job_stops(real_world):
    env = EIGHT["env"] | {"STAND_IN_SKIPS": "1"}
    given = chain_of(real_world, real_route(), function="forward", env=env, words=EIGHT["words"])
    done, plan = planned(real_world, *given, words=["--first-seconds", 20])
    assert done.returncode == 0, done.stdout + done.stderr
    started = time.monotonic()
    code, said, runs = job(real_world, plan, paths=[REPO])
    why = "; ".join(said["decode-q1"]["why"])
    assert (code, said["decode-q1"]["outcome"]) == (1, "comm_incomplete"), why
    assert "did not return within 20 s" in why and "collective" in why, why
    assert arms(runs) == ["g0-P"] and time.monotonic() - started < 300
    stacks = [file.read_text() for file in (runs / "g0-P/calls").glob("stacks-*.txt")]
    # seven processes are in the collective the eighth never joined
    assert len(stacks) >= 8 and sum("in all_reduce" in one for one in stacks) == 7
    assert "ranks [0, 2, 3, 4, 5, 6, 7] are inside a collective" in why, why
    comm = json.loads((runs / "g0-P/facts.json").read_text())["comm"]
    assert len(comm["asked"]) >= 8 and {one["state"] for one in comm["last"].values()} == {"entered"}


def test_a_layout_is_undone_whichever_it_is():
    sys.path[:0] = [str(REPO), str(CARD.parents[1])]
    import torch
    from discover.card.shadow import decode

    from aklr.core.contract.semantics import _layouts as layouts

    cases = [
        (layouts.RowMajor(), (4, 128), torch.bfloat16),
        (layouts.ColumnMajor(), (6, 10), torch.bfloat16),
        (layouts.Preshuffle(tile=(16, 16)), (32, 64), torch.uint8),
        (layouts.Preshuffle(tile=(16, 64)), (32, 256), torch.uint8),
        (layouts.Preshuffle(tile=(16, 16)), (2, 32, 64), torch.bfloat16),
        (layouts.E8M0Scales(block_size=32, pad_to=(32, 8), shuffled=True), (40, 12), torch.uint8),
        (layouts.GateUpInterleavedWeight(gate_up=False), (32, 128), torch.uint8),
        (layouts.GateUpInterleavedWeight(gate_up=True), (64, 128), torch.uint8),
        (layouts.GateUpInterleavedScales(gate_up=False), (2, 32, 12), torch.uint8),
        (layouts.GateUpInterleavedScales(gate_up=True), (2, 64, 12), torch.uint8),
        (layouts.Deepseekv4KvPages(), (3, 8, 1, 10), torch.bfloat16),
        (layouts.KvSplitPages(), (3, 8, 2, 4), torch.bfloat16),
        (layouts.StridedRows(), (5, 3, 4), torch.bfloat16),
    ]
    named = {type(layout) for layout, _, _ in cases} | {layouts.RowMajor}
    assert named == set(layouts.Layout.__subclasses__()), "a new layout has to be tried here"
    for layout, shape, dtype in cases:
        plain = (
            torch.randn(shape).to(dtype)
            if dtype.is_floating_point
            else torch.randint(0, 256, shape, dtype=dtype)
        )
        back = decode(layout, layout.encode(plain.clone()), shape)
        assert torch.equal(back.view(torch.uint8), plain.view(torch.uint8)), (layout.kind, shape)


# an engine whose answers differ from one run to the next while the functions in it do not
JITTER = {"STAND_IN_JITTER": "1"}

# a change that is clean while AKLR hands back: the engine's two passes answering differently says nothing against it


def lines_of(runs, arm, target):
    found = []
    for file in (runs / f"g0-{arm}/calls").glob("calls-*.jsonl"):
        found += [json.loads(text) for text in file.read_text().splitlines()]
    return [line for line in found if line.get("target") == target]


def test_an_engine_whose_answers_differ_is_judged_by_the_same_inputs_in_one_server(world):
    outcome, why, runs = outcome_of(world, route(), env=JITTER)
    assert outcome == "wired_native", why
    assert "texts cannot be compared" in why and "on the same inputs" in why, why
    facts = {arm: json.loads((runs / f"g0-{arm}/facts.json").read_text()) for arm in ("N", "F")}
    assert facts["N"]["passes"][0] != facts["N"]["passes"][1]
    for arm in ("N", "F"):
        lines = lines_of(runs, arm, "sglang.srt.model.Model.mlp")
        compared = [line for line in lines if "alike" in line]
        assert all(line["alike"] and line["same"] for line in compared), compared
        # requests of the first pass and of the load segment, not the second pass
        requests = {line["window"] for line in compared}
        assert {"s1.0", "s1.4", "load"} <= requests and not any(w.startswith("s2.") for w in requests)


ONE_BIT = """\
            if isinstance(result, FallbackReason):
                out = native(self, x)
                out.view(torch.int32)[0] ^= 1
                return out
            return result"""


@pytest.mark.parametrize("env", [{}, JITTER], ids=["steady engine", "answers differ"])
def test_one_bit_changed_with_the_contracts_off_does_not_pass(world, env):
    outcome, why, _ = outcome_of(world, "import torch\n" + route(answered=ONE_BIT), env=env)
    assert outcome == "failed" and "on the same inputs" in why, why


@pytest.mark.parametrize(
    ("loads", "said"),
    [
        # the engine's own function answers otherwise once the change is loaded, run for run
        ('os.environ["STAND_IN_NOISE"] = "1"', "differs from itself"),
        # and here it answers one way, another than without the change: only the unpatched server shows it
        ('os.environ["STAND_IN_OFFSET"] = "2"', "never did for the same inputs"),
    ],
    ids=["no longer repeats", "altered as the change loads"],
)
def test_what_a_change_alters_as_it_loads_does_not_pass(world, loads, said):
    outcome, why, _ = outcome_of(world, f"import os\n{loads}\n" + route(), env=JITTER)
    assert outcome == "failed" and said in why, why


STOPS_LOUD = {"STAND_IN_STOPS_LOUD": "1"}


def test_what_a_server_logs_once_it_is_told_to_stop_is_not_held_against_the_change(world):
    outcome, why, runs = outcome_of(world, route(), env=STOPS_LOUD)
    assert outcome == "wired_native", why
    facts = json.loads((runs / "g0-P/facts.json").read_text())
    logged = (runs / "g0-P/server.log").read_bytes()
    assert facts["tracebacks"] == 0 and b"Traceback" in logged[facts["stop_at_byte"] :], facts
    assert b"Traceback" not in logged[: facts["stop_at_byte"]]


def test_a_kernel_on_an_engine_whose_answers_differ_is_compared_in_one_server(real_world):
    outcome, why, runs = compared(real_world, real_route(), env=JITTER)
    assert outcome == "wired_served" and "texts cannot be compared" in why, why
    assert "bit for bit the same after AKLR's run" in why, why
    lines = lines_of(runs, "S", "sglang.srt.model.Model.score")
    checked = [line for line in lines if "alike" in line]
    assert checked and all(line["alike"] for line in checked), lines
    assert any(line["window"] == "s1.load" for line in checked)


@pytest.mark.parametrize("env", [{}, JITTER], ids=["steady engine", "answers differ"])
def test_a_run_with_aklr_that_leaves_something_behind_does_not_pass(real_world, env):
    # what no argument of the call holds, and the engine's own function reads
    outcome, why, _ = compared(real_world, real_route("model.Model.dirt += 1\nresult = a @ b.mT"), env=env)
    assert outcome == "failed" and "leaves something behind" in why, why


def test_a_server_that_ends_by_itself_before_it_is_stopped_is_a_fault(world):
    # after its last request: two first ones, five one by one and four at once
    done, plan = planned(world, *chain_of(world, route(), env={"STAND_IN_DIES_AFTER": "11"}))
    assert done.returncode == 0, done.stdout + done.stderr
    _, _, runs = checked(world, plan, arms=("P",))
    facts = json.loads((runs / "g0-P/facts.json").read_text())
    assert facts["fault"] == "the server ended with 3 under the requests", facts["fault"]


def test_a_patched_server_that_fails_with_the_contracts_off_fails_on_any_engine(world):
    # it raises where the graphs are off alone, on an engine whose function is not the same twice
    raising = 'if "disabled" in sys.argv:\n                raise ValueError("off")\n' + HANDS_BACK
    outcome, why, _ = outcome_of(
        world, "import sys\n" + route(answered="            " + raising), env={"STAND_IN_NOISE": "1"}
    )
    assert outcome == "failed" and "with the contracts off did not run" in why, why
