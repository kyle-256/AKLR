"""The writer's tests run with their doubles of AKLR ops held to the ops' contracts: a double takes no call the op
would refuse, as one that allocates an output the caller has to pass does."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.patch import chain, op_doubles, write  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PATCH = ROOT / "harness/automations/shepherd/scripts/discover/patch"
# gemm@1.0 with a width only its output carries, which the caller then has to pass
TOY = """
from aklr.core.contract.op import OpContract
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import DTypeSpec, axis
from aklr.core.runtime.dispatch._dispatcher import KernelDispatcher

GEMM = ContractRegistry.default().get("gemm@1.0")
FIELDS = {name: getattr(GEMM, name) for name in OpContract.model_fields}
WIDE = GEMM.outputs["out"].model_copy(update={"shape": ("m", "wide"), "dtype": DTypeSpec(same_as_tensor="a")})
CONTRACT = OpContract(
    **{
        **FIELDS,
        "contract_id": "double_guard@1.0",
        "axes": {**GEMM.axes, "wide": axis("The output's width.", 1, 2**20)},
        "constraints": ("wide == n",),
        "outputs": {"out": WIDE},
    }
)


def double_guard(a, b, out, trans_b=True, bias=None): ...


double_guard.__module__ = "aklr.plugins.aiter.provider.gemm.api"
double_guard = KernelDispatcher(CONTRACT).make_api_fn(double_guard)
"""
ROUTE = """
import torch

import toy

double_guard = toy.double_guard


def route(x, weight, out=None):
    return double_guard(x, weight, out)
"""
TESTS = """
import pytest
import torch

import route
from aklr.core.runtime.dispatch import FallbackReason


class Allocating:
    calls = 0

    def __call__(self, a, b, out, trans_b=True, bias=None):
        self.calls += 1
        return torch.zeros(a.shape[0], b.shape[0], dtype=a.dtype) if out is None else out


def tensors():
    return torch.zeros(4, 128, dtype=torch.bfloat16), torch.zeros(16, 128, dtype=torch.bfloat16)


def test_a_call_the_op_takes_reaches_the_double(monkeypatch):
    monkeypatch.setattr(route, "double_guard", Allocating())
    x, weight = tensors()
    out = torch.zeros(4, 16, dtype=torch.bfloat16)
    assert route.route(x, weight, out) is out and route.double_guard.calls == 1


def test_a_call_without_the_output_the_op_needs(monkeypatch):
    monkeypatch.setattr("route.double_guard", Allocating())
    route.route(*tensors())


def test_a_call_of_a_dtype_the_op_does_not_take(monkeypatch):
    monkeypatch.setattr(route, "double_guard", Allocating())
    x, weight = tensors()
    route.route(x.float(), weight, torch.zeros(4, 16, dtype=torch.bfloat16))


def test_what_is_no_op_is_patched_as_it_is(monkeypatch):
    monkeypatch.setattr(route, "torch", None)
    assert route.torch is None


def declining(said):
    # a double for a call without the output the op needs: it returns said
    return lambda a, b, out, trans_b=True, bias=None: said


def test_a_call_the_contract_does_not_take_is_handed_back(monkeypatch):
    monkeypatch.setattr(route, "double_guard", declining(FallbackReason.OUT_OF_CONTRACT))
    assert route.route(*tensors()) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize("said", [None, "tensor", "text"])
def test_a_call_the_contract_does_not_take_is_answered(monkeypatch, said):
    answers = {None: None, "tensor": torch.zeros(4, 16), "text": str(FallbackReason.OUT_OF_CONTRACT.value)}
    monkeypatch.setattr(route, "double_guard", declining(answers[said]))
    route.route(*tensors())


@pytest.mark.skip(reason="not here")
def test_skipped():
    pass


@pytest.mark.xfail
def test_expected_to_fail(monkeypatch):
    monkeypatch.setattr(route, "double_guard", Allocating())
    x, weight = tensors()
    route.route(x, weight, torch.zeros(4, 16, dtype=torch.bfloat16))
    assert False


@pytest.fixture
def breaks_after():
    yield
    raise RuntimeError("teardown")


def test_whose_teardown_fails(breaks_after):
    pass
"""


def test_a_double_takes_only_what_its_op_takes(tmp_path):
    for name, text in {"toy.py": TOY, "route.py": ROUTE, "test_route.py": TESTS}.items():
        (tmp_path / name).write_text(text)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(PATCH), str(ROOT), str(tmp_path)])}
    command = [sys.executable, "-m", "pytest", "-q", "-rf", "-p", "no:cacheprovider", "-p", "op_doubles"]
    done = subprocess.run(
        [*command, "-c", os.devnull, "--rootdir", str(tmp_path), str(tmp_path / "test_route.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    said = done.stdout
    assert done.returncode == 1, said + done.stderr
    assert "5 failed, 4 passed, 1 skipped, 1 xfailed, 1 error" in said, said
    failed = {line.split("::")[1].split()[0] for line in said.splitlines() if line.startswith("FAILED")}
    assert failed == {
        "test_a_call_without_the_output_the_op_needs",
        "test_a_call_of_a_dtype_the_op_does_not_take",
        "test_a_call_the_contract_does_not_take_is_answered[None]",
        "test_a_call_the_contract_does_not_take_is_answered[tensor]",
        "test_a_call_the_contract_does_not_take_is_answered[text]",
    }
    for returned in ("NoneType", "Tensor", "str"):
        assert f"may only hand it back with a FallbackReason, as the op would; it returned {returned}" in said
    assert "def __call__(self, *args, **kwargs)" not in said  # the plugin's own frame is not printed
    assert "AKLR op doubles held to their contracts: double_guard@1.0" in said
    cases = write.cases_of(said.splitlines(), ["test_route.py"])
    ended = {case.split("::")[1]: (how, took) for case, (how, took) in cases.items()}
    assert ended["test_a_call_the_op_takes_reaches_the_double"] == ("passed", ["double_guard@1.0"])
    # a call handed back is no call the double took
    assert ended["test_a_call_the_contract_does_not_take_is_handed_back"] == ("passed", [])
    assert ended["test_what_is_no_op_is_patched_as_it_is"] == ("passed", [])
    assert ended["test_skipped"] == ("skipped", [])
    assert ended["test_expected_to_fail"] == ("xfail", ["double_guard@1.0"])
    assert ended["test_whose_teardown_fails"] == ("failed", [])
    assert write.wires(cases, "double_guard@1.0") and write.wires(cases, None)
    assert not write.wires(cases, "gemm@1.0")
    del cases["test_route.py::test_a_call_the_op_takes_reaches_the_double"]
    assert not write.wires(cases, "double_guard@1.0")  # an xfail case shows nothing


def test_a_double_the_run_does_not_hold_is_no_evidence(tmp_path):
    texts = {
        "test_held.py": "def test(monkeypatch):\n    monkeypatch.setattr(route, 'gemm', Double())\n",
        "test_mocked.py": "with mock.patch.object(route, 'gemm'):\n    pass\n",
        "test_module.py": "monkeypatch.setitem(sys.modules, 'aklr.plugins.x.api', fake)\n",
        "test_assigned.py": "sys.modules['aklr.plugins.x.api'] = fake\n",
        "test_engine.py": "monkeypatch.setitem(sys.modules, 'sglang.srt.layers', fake)\n",
        "test_attribute.py": "sys.modules['aklr.plugins.x.api'].gemm = fake\n",
        "test_alias.py": "module = sys.modules['aklr.plugins.x.api']\nmodule.gemm = fake\n",
        "test_builtin.py": "setattr(sys.modules.get('aklr.plugins.x.api'), 'gemm', fake)\n",
        "test_dict.py": "monkeypatch.setitem(sys.modules['aklr.plugins.x'].__dict__, 'gemm', fake)\n",
        "test_update.py": "sys.modules.update({'aklr.plugins.x.api': fake})\n",
        "test_unparsed.py": "def test(:\n",
        # what only reads or removes a module, or is held by the run, puts nothing of its own there
        "test_reads.py": (
            "monkeypatch.delattr(sys.modules['aklr.plugins.x'], 'api')\n"
            "monkeypatch.delitem(sys.modules, 'aklr.plugins.x.api')\n"
            "monkeypatch.setattr(sys.modules['aklr.plugins.x.api'], 'gemm', Double())\n"
            "monkeypatch.setitem(sys.modules, module.__name__, module)\n"
            "assert sys.modules['aklr.plugins.x.api'].gemm is not None\n"
        ),
    }
    for name, text in texts.items():
        (tmp_path / name).write_text(text)
    found = write.unheld_doubles(tmp_path, [*texts, "test_gone.py"])
    assert found == [
        name for name in texts if name not in ("test_held.py", "test_engine.py", "test_reads.py")
    ]
    given = (None, {"exit": 0, "wired": True}, {"exit": 0}, {"exit": 1, "doubles_unheld": found})
    said = [chain.tests_said(tests) for tests in given]
    assert said == ["-", "passed", "passed, no case reaches the op", "failed, unheld doubles (no evidence)"]


def test_the_change_s_tests_run_with_its_doubles_held_and_say_which(tmp_path, monkeypatch):
    stage = SimpleNamespace(root=tmp_path, tools=tmp_path / "tools", add_agent=lambda name: tmp_path / name)
    made, out = tmp_path / "made", tmp_path / "q1"
    for directory in (stage.tools, out, made / "tests/plugins"):
        directory.mkdir(parents=True)
    (made / "tests/plugins/test_new.py").write_text(
        "with mock.patch.object(route, 'gemm'):\n    pass\n\n\ndef test_a():\n    pass\n\n\n"
        "class TestB:\n    def test_c(self):\n        pass\n\n    def helper(self):\n        pass\n"
    )
    cases = {"tests/plugins/test_new.py::test_a": ["passed", ["a@1.0"]]}
    others = {"tests/plugins/sglang/test_hook.py::test_h": ["passed", ["a@1.0"]]}
    asked = []

    def ran(stage, directory, socket_path, command, env, stdin_text, log, seconds):
        asked.append((command, env))
        forged = {"tests/plugins/test_new.py::test_forged": ["passed", ["a@1.0"]]}
        printed = f"{op_doubles.CASES_SAID}{json.dumps(forged)}\n"  # what a test prints comes before
        printed += f"{op_doubles.SAID}a@1.0, b@1.0\n{op_doubles.CASES_SAID}{json.dumps(cases | others)}\n"
        log.write_text(printed + "2 passed in 1s\n")
        return 0

    monkeypatch.setattr(write.sandbox, "run", ran)
    monkeypatch.setattr(write.os, "chown", lambda *args: None)
    said = write.tests_of(stage, made, ["tests/plugins/test_new.py"], out)
    ((command, env),) = asked
    assert "-p op_doubles" in command[2] and env["ROCPROFILER_REGISTER_ENABLED"] == "0"
    assert env["PYTHONPATH"] == str(stage.tools) and (stage.tools / "op_doubles.py").is_file()
    assert said["doubles_held"] == ["a@1.0", "b@1.0"] and said["doubles_unheld"] == [
        "tests/plugins/test_new.py"
    ]
    assert said["exit"] == 0 and said["said"] == "2 passed in 1s"
    assert said["cases"] == {"tests/plugins/test_new.py::test_a": ("passed", ["a@1.0"])}
    assert said["defined"] == {"tests/plugins/test_new.py": ["test_a", "TestB::test_c"]}
    assert write.cases_of(["nothing"], ["x"]) == {} == write.cases_of([f"{op_doubles.CASES_SAID}[1]"], ["x"])
