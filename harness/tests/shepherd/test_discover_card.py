"""The card check against a stand-in engine: real processes over HTTP and no card. The dispatcher is a stand-in too, but
for the comparison of numbers, which runs AKLR's own dispatcher, contract and reference with a kernel in Python."""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import textwrap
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
        return x * 2 + 1 + noise

    def head(self, x):
        return x - 1

    def unused(self, x):
        return x


def answer(served, prompt):
    x = torch.tensor([float(len(prompt)), float(sum(map(ord, prompt)) % 97)])
    if ahead and before:
        served.head(served.mlp(before[-1]))
    before.append(x)
    return served.head(served.mlp(x)).tolist()
""",
    "sglang/launch_server.py": """
import argparse
import json
import os
import subprocess
import sys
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


def told(prompt=""):
    # the prompt of rank 0, on every rank
    data = torch.tensor(list(prompt.encode()), dtype=torch.uint8)
    size = torch.tensor([data.numel()])
    torch.distributed.broadcast(size, 0)
    if args.rank:
        data = torch.empty(int(size), dtype=torch.uint8)
    torch.distributed.broadcast(data, 0)
    return bytes(data.tolist()).decode()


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
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({})

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        said = json.loads(self.rfile.read(size) or "{}")
        if self.path != "/v1/completions":
            return self.reply({})
        if args.tp > 1:
            told(said["prompt"])
        self.reply({"choices": [{"text": " ".join(map(str, model.answer(served, said["prompt"])))}]})
        trail(said["prompt"])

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


@pytest.fixture
def world(tmp_path):
    """The image's packages and a checkout of a small AKLR with the real benchmarks that link a version."""
    image, tree = tmp_path / "image", tmp_path / "tree"
    write(image, ENGINE)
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


CHECKED = {"verdict": "taken", "numbers": {"status": "match"}}


def chain_of(world, patch_file, function="mlp", env=None, holds=(), checked=CHECKED, tests=0, words=()):
    """What patch/chain.py leaves of one question whose patch adds ``patch_file`` as a route."""
    tree, chain = world / "tree", world / "chain"
    write(tree, {"aklr/plugins/routes/decode_q1.py": patch_file})
    git(tree, "add", "-N", "aklr/plugins/routes/decode_q1.py")
    patch = git(tree, "diff")
    git(tree, "reset", "-q")
    (tree / "aklr/plugins/routes/decode_q1.py").unlink()
    server = {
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
    case = {
        "call_site": {"file": "sglang/srt/model.py", "function": f"Model.{function}"},
        "takeover": {"contract": "gemm@1.0"},
        "server": server,
    }
    row = {"id": "decode-q1", "level": "wired_native", "tests": {"exit": tests}}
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
        timeout=300,
        env=env,
    )


def planned(world, chain, patch, reviewed=True, settle=0.2):
    listed = world / "reviewed.txt"
    listed.write_text(hashlib.sha256(patch.read_bytes()).hexdigest() + "\n" if reviewed else "")
    out = world / "plan"
    done = run(
        "plan.py",
        "--settle",
        settle,
        "--chain",
        chain,
        "--tree",
        world / "tree",
        "--reviewed",
        listed,
        "--out",
        out,
        "--concurrency",
        4,
    )
    return done, out


def checked(world, plan, arms=("P", "N", "F"), paths=()):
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
        compared = run("shadow.py", "--run", runs / "g0-S", "--device", "cpu")
        assert compared.returncode == 0, compared.stdout + compared.stderr
    done = run("judge.py", "--plan", plan, "--runs", runs)
    assert done.returncode == 0, done.stderr
    said = json.loads((runs / "judge.json").read_text())["decode-q1"]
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
            "never did for the same inputs",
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
        ({"checked": {"verdict": "undecided", "numbers": {"status": "unchecked"}}}, True, "not found taken"),
        ({"checked": {"verdict": "taken"}}, True, "numbers were not found to match"),
        ({"tests": 1}, True, "its tests did not pass"),
    ],
    ids=["unreviewed", "constants", "not taken", "numbers not compared", "tests failed"],
)
def test_what_is_refused_a_card(world, sample, reviewed, said):
    done, plan = planned(world, *chain_of(world, route(), **sample), reviewed=reviewed)
    assert done.returncode == 3 and said in done.stdout, done.stdout + done.stderr
    assert json.loads((plan / "plan.json").read_text())["groups"] == []


# The comparison of numbers. The engine multiplies two matrices itself and is one unit in the last place off in the
# first column; the route asks AKLR's gemm, whose kernel here is Python.
REAL_MODEL = """
import os

import torch


def nudged(matrix, ulps):
    moved = matrix.clone()
    moved.view(torch.int16)[:, 0] += ulps
    return moved


def drawn(rows, columns, seed):
    return torch.randn(rows, columns, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


class Model:
    def forward(self, a, b):
        if torch.distributed.is_initialized():
            summed = a.float()
            torch.distributed.all_reduce(summed)
            a = (summed / torch.distributed.get_world_size()).to(a.dtype)
        result = self.score(a, b)
        return result * 2 if os.environ.get("STAND_IN_AFTER") else result

    def score(self, a, b):
        return nudged(a @ b.mT, 1)


def answer(served, prompt):
    number = int(prompt.split()[1].rstrip("."))
    a = drawn(4, 128, number)
    a[0, 0] = number
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    return served.forward(a, drawn(16, 128, 99 + rank)).float().sum(1).tolist()
"""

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
schema = case.schema()
metadata = RunnableMetadata(build_type="flydsl", contract_id="gemm@1.0", schema_name="stand_in", content_hash="0" * 64)
table = DispatchTable.from_schemas(
    case.contract, torch.device("cpu"), [(schema, Runnable(kernel, metadata), schema.workloads)], min_speedup=0
)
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


def real_route(kernel="pass", asks="True"):
    return REAL_ROUTE.replace("{kernel}", textwrap.indent(kernel, "    ")).replace("{asks}", asks)


@pytest.fixture(scope="module")
def real_tree(tmp_path_factory):
    """A checkout holding this repository's own AKLR and benchmarks, with a package for the routes a patch adds."""
    tree = tmp_path_factory.mktemp("real") / "tree"
    # without the committed kernels, which nothing here runs and which are most of its bytes
    for name in ("aklr", "benchmarks"):
        shutil.copytree(REPO / name, tree / name, ignore=shutil.ignore_patterns("__pycache__", "impls"))
    shutil.copyfile(REPO / "pyproject.toml", tree / "pyproject.toml")
    write(tree, {"aklr/plugins/routes/__init__.py": ROUTES})
    git(tree, "init", "-q")
    git(tree, "add", "-A")
    git(tree, "commit", "-qm", "base")
    return tree


@pytest.fixture
def real_world(tmp_path, real_tree):
    write(tmp_path / "image", ENGINE | {"sglang/srt/model.py": REAL_MODEL})
    (tmp_path / "tree").symlink_to(real_tree)
    return tmp_path


def compared(world, patch_file, arms=("P", "N", "F", "S"), function="score", settle=0.2, **sample):
    done, plan = planned(world, *chain_of(world, patch_file, function=function, **sample), settle=settle)
    assert done.returncode == 0, done.stdout + done.stderr
    return checked(world, plan, arms=arms, paths=[REPO])


def test_a_kernel_no_less_exact_than_the_native_op_is_wired_and_served(real_world):
    outcome, why, runs = compared(real_world, real_route())
    assert outcome == "wired_served" and "5 calls compared" in why, why
    said = json.loads((runs / "g0-S/shadow.json").read_text())["sglang.srt.model.Model.score"]
    assert said["total"]["aklr"]["max_abs"]["out"] == 0 < said["total"]["native"]["max_abs"]["out"]
    assert sorted(said["requests"]) == ["0", "1", "2", "3", "4"]
    # the engine goes on with its own result, so the server answers as it does without AKLR
    facts = {arm: json.loads((runs / f"g0-{arm}/facts.json").read_text()) for arm in ("N", "S")}
    assert facts["S"]["passes"][0] == facts["N"]["passes"][0]


@pytest.mark.parametrize(
    ("patch_file", "expected", "said"),
    [
        (real_route("result.view(torch.int16)[:, 0] += 2"), "failed", "in every request"),
        # worse than the native op in two of the five requests and better in three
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
    """job.py on the stand-in machine: (exit code, verdict, why, the runs)."""
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(world / "image"), *map(str, paths)])}
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    runs = world / "runs"
    words = ["--plan", plan, "--tree", world / "tree", "--weights", world, "--out", runs, "--port", port]
    done = run("job.py", *words, "--device", "cpu", *options, env=env)
    assert (runs / "judge.json").is_file(), done.stdout + done.stderr
    said = json.loads((runs / "judge.json").read_text())["decode-q1"]
    return done.returncode, said["outcome"], "; ".join(said["why"]), runs


def test_eight_ranks_run_the_compared_calls_in_step(real_world):
    # the sampled function holds a collective, the engine runs a step on after each answer and one rank is slow to it
    sample = {"env": {"STAND_IN_TRAIL": "1", "STAND_IN_SKEW": "1"}, "words": ["--tp", "8"]}
    done, plan = planned(
        real_world, *chain_of(real_world, real_route(), function="forward", **sample), settle=1.5
    )
    assert done.returncode == 0, done.stdout + done.stderr
    code, outcome, why, runs = job(real_world, plan, paths=[REPO])
    assert (code, outcome) == (0, "wired_served") and "10 calls compared" in why, why
    for arm in ("P", "N", "F", "S"):
        assert len(list((runs / f"g0-{arm}/calls").glob("calls-*.jsonl"))) == 8
    files = (runs / "g0-S/calls").glob("calls-*.jsonl")
    lines = [json.loads(text) for file in files for text in file.read_text().splitlines()]
    twice = [
        sorted((x["window"], x["n"]) for x in lines if x.get("rank") == r and "served" in x) for r in range(8)
    ]
    assert all(one == twice[0] for one in twice) and len(twice[0]) == 10
    # every rank ran them twice and one saved them
    assert {line["rank"] for line in lines if "saved" in line} == {0}


@pytest.mark.parametrize(
    ("patch_file", "options", "code", "outcome", "arms"),
    [
        (route(), (), 0, "wired_native", ["F", "N", "P"]),
        (
            route(answered=HANDS_BACK.replace("native(self, x)", "native(self, x) + 1")),
            (),
            1,
            "failed",
            ["F", "N", "P"],
        ),
        # nothing that did not run counts as passed
        (route(), ("--deadline", "0"), 1, "undecided", []),
    ],
    ids=["passes", "does not", "out of time"],
)
def test_the_job_runs_the_arms_and_ends_by_the_verdict(world, patch_file, options, code, outcome, arms):
    done, plan = planned(world, *chain_of(world, patch_file))
    assert done.returncode == 0, done.stdout + done.stderr
    ended, said, why, runs = job(world, plan, *options)
    assert (ended, said) == (code, outcome), why
    # no arm S where no kernel served a call
    assert sorted(path.name.split("-")[1] for path in runs.glob("g0-*")) == arms


def test_the_server_gets_the_image_environment_of_the_plan(world):
    image = world / "config.json"
    paths = f"PYTHONPATH={world / 'image'}"
    image.write_text(
        json.dumps({"config": {"Env": [paths, "STAND_IN_NOISE=1", f"PATH={os.environ['PATH']}"]}})
    )
    chain, patch = chain_of(world, route())
    listed = world / "reviewed.txt"
    listed.write_text(hashlib.sha256(patch.read_bytes()).hexdigest() + "\n")
    words = ["--chain", chain, "--tree", world / "tree", "--reviewed", listed, "--out", world / "plan"]
    assert run("plan.py", *words, "--settle", 0.2, "--concurrency", 4, "--image-env", image).returncode == 0
    # the noise is the image's to set, and the job's own PYTHONPATH is not what finds the engine
    outcome, why, _ = checked(world, world / "plan")
    assert outcome == "undecided" and "differs from itself" in why, why


def test_what_the_function_adds_after_the_op_is_not_compared_with_it(real_world):
    outcome, why, _ = compared(real_world, real_route(), function="forward", env={"STAND_IN_AFTER": "1"})
    assert outcome == "undecided" and "something else than the op's outputs" in why, why


def test_without_the_comparison_a_served_kernel_stays_unchecked(real_world):
    outcome, why, _ = compared(real_world, real_route(), arms=("P", "N", "F"))
    assert outcome == "wired_numbers_unchecked", why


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
