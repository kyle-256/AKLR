"""AITER runs some operators through a provider, as one custom op. The check reads both sides at the operator nearest
each kernel, so what runs inside such an op is seen and compared, and its name alone says nothing."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover.patch import handoff  # noqa: E402

ROUTED = "aiter_routed::per_group_quant"

# AITER's registration and one routed op, as much of them as the check touches
PLUGIN = """
import torch

_library = torch.library.Library("aiter_routed", "FRAGMENT")


def _as_custom_op(op, native, routed, fake, mutates_args):
    _library.define(f"{op}(Tensor x, int branch) -> Tensor")
    _library.impl(op, routed, "CPU")
    return getattr(torch.ops.aiter_routed, op)


def route(op):
    def decorate(native):
        def routed(x, branch):
            return native(x, branch)

        return _as_custom_op(op, native, routed, None, "unknown") or routed

    return decorate
"""
OPS = """
import torch

from aiter.plugin import route

_library = torch.library.Library("aiter", "FRAGMENT")
for name in ("per_token", "per_group", "smooth"):
    _library.define(f"{name}(Tensor x) -> Tensor")
    _library.impl(name, lambda x: torch.neg(x), "CPU")


@route(op="per_group_quant")
def per_group_quant(x, branch):
    held = torch.empty_like(x).view(-1)[:1]
    if branch == 1:  # the fallback
        return torch.tanh(x)
    if branch == 3:
        return torch.ops.aiter.per_group(x)
    out = torch.ops.aiter.per_token(x)
    return torch.ops.aiter.smooth(out) if branch == 2 else out
"""
CHECK = """
import json, sys
from types import SimpleNamespace

sys.path[:0] = [sys.argv[1], sys.argv[2]]
from discover.patch.baseline_check import baseline_check, open_routed

said = json.loads(sys.argv[3])
if said["open"]:
    open_routed()
import torch
from aiter import ops


def run(x):
    for branch in said["routed_branches"]:
        ops.per_group_quant(x, branch)
    if said["direct"]:
        torch.ops.aiter.per_token(x)
    x + x
    torch.mm(x, x)


contract = SimpleNamespace(contract_id="c@1", baseline=SimpleNamespace(baseline=run))
print(json.dumps(baseline_check(contract, {"x": torch.ones(2, 2)}, said["sample"])))
"""


@pytest.fixture
def check(tmp_path):
    pytest.importorskip("torch")
    plugin = tmp_path / "aiter/plugin"
    plugin.mkdir(parents=True)
    (tmp_path / "aiter/__init__.py").write_text("")
    (plugin / "__init__.py").write_text(PLUGIN)
    (tmp_path / "aiter/ops.py").write_text(OPS)

    def run(sample, branches=(0,), open=True, direct=False):
        said = {"sample": sample, "routed_branches": branches, "open": open, "direct": direct}
        done = subprocess.run(
            [sys.executable, "-B", "-c", CHECK, str(SCRIPTS), str(tmp_path), json.dumps(said)],
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


def record(launch, level, op):
    return {"trace": "t", "correlation": launch, "level": level, "op": op}


def sampled(*inner):
    """The sample of one launch per operator in ``inner``, each inside the routed op, as handoff reads it."""
    records = []
    for launch, op in enumerate(inner):
        records += [record(launch, 0, op), record(launch, 1, ROUTED)]
    return handoff.native_of(records)


def test_the_sample_names_the_nearest_operator_and_what_ran_inside_the_routed_one():
    said = sampled("aiter::per_token")
    assert said == {
        "ops": ["aiter::per_token"],
        "launches_without_an_operator": 0,
        "routed": [ROUTED],
        "within": {ROUTED: ["aiter::per_token"]},
    }
    assert handoff.native_of([record(0, 0, "aten::mm")]) == {
        "ops": ["aten::mm"],
        "launches_without_an_operator": 0,
    }


def test_the_same_operator_inside_the_routed_one_is_the_same(check):
    said = check(sampled("aiter::per_token"))
    assert said["status"] == "same", said
    assert said["baseline_routed"] == [ROUTED]


@pytest.mark.parametrize(
    "branch, why",
    [
        (3, "does not run aiter::per_token"),  # another operator inside
        (2, f"inside {ROUTED} the Baseline also runs aiter::smooth"),  # one more
        (1, f"inside {ROUTED} the Baseline also runs aten::tanh"),  # the fallback branch
    ],
)
def test_another_computation_inside_the_routed_one_differs(check, branch, why):
    said = check(sampled("aiter::per_token"), branches=[branch])
    assert said["status"] == "differs", said
    assert why in said["why"]


def test_an_operator_run_elsewhere_does_not_stand_for_the_one_inside(check):
    said = check(sampled("aiter::per_token"), branches=[1], direct=True)
    assert said["status"] == "differs", said
    assert f"inside {ROUTED} the Baseline does not run aiter::per_token" in said["why"]


def test_a_routed_operator_that_ran_whole_is_not_checked(check):
    said = check(sampled("aiter::per_token"), open=False)
    assert said["status"] == "unchecked", said
    assert "ran whole" in said["why"]


def test_the_outer_name_alone_is_never_the_same(check):
    sample = handoff.native_of([record(0, 0, ROUTED)])
    assert sample["ops"] == [ROUTED]
    for opened in (True, False):
        said = check(sample, open=opened)
        assert said["status"] == "unchecked", said
    # nor beside an operator that does match
    both = handoff.native_of([record(0, 0, ROUTED), record(1, 0, "aten::mm")])
    assert check(both)["status"] == "unchecked"


def test_the_outer_operator_is_not_compared(check):
    said = check(sampled("aiter::per_token"), branches=[], direct=True)
    assert said["status"] == "same", said


def test_an_operator_is_named_as_a_profiler_names_it(check):
    """A dispatch mode says aten::add.Tensor where the sample, from a profiler, says aten::add."""
    said = check(handoff.native_of([record(0, 0, "aten::add"), record(1, 0, "aten::mm")]), branches=[])
    assert said["status"] == "same", said
