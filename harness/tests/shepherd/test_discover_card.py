"""The card check against a stand-in engine and dispatcher: real processes over HTTP, no card and no AKLR kernel."""

import json
import os
import shutil
import socket
import subprocess
import sys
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

import torch


class Model:
    def mlp(self, x):
        noise = random.random() if os.environ.get("STAND_IN_NOISE") else 0.0
        return x * 2 + 1 + noise

    def head(self, x):
        return x - 1

    def unused(self, x):
        return x
""",
    "sglang/launch_server.py": """
import argparse
import importlib.util
import json
import os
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
args = parser.parse_args()
aklr.plugins.routes.register()
HookRegistry.apply_hooks()
served = model.Model()
# an engine that schedules ahead runs a step more or less between two requests: here, with the patch and not without
ahead = os.environ.get("STAND_IN_AHEAD") and importlib.util.find_spec("aklr.plugins.routes.decode_q1")
before = []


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
        x = torch.tensor([float(len(said["prompt"])), float(sum(map(ord, said["prompt"])) % 97)])
        if ahead and before:
            served.head(served.mlp(before[-1]))
        before.append(x)
        y = served.head(served.mlp(x))
        self.reply({"choices": [{"text": " ".join(map(str, y.tolist()))}]})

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


def chain_of(world, patch_file, function="mlp", env=None, holds=(), checked=CHECKED, tests=0):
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
        + ["--cuda-graph-backend-prefill", "breakable"],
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


def planned(world, chain, patch, reviewed=True):
    import hashlib

    listed = world / "reviewed.txt"
    listed.write_text(hashlib.sha256(patch.read_bytes()).hexdigest() + "\n" if reviewed else "")
    out = world / "plan"
    done = run(
        "plan.py",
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


def checked(world, plan):
    """Serve the three arms and judge them."""
    env = os.environ | {"PYTHONPATH": str(world / "image")}
    runs = world / "runs"
    for arm in ("P", "N", "F"):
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
