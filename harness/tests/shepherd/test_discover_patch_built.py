"""A built call is held to what the profiler recorded: each operand as the operator got it, also where that is the
transpose of the argument the handoff keeps."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.patch import built_call, calls, handoff  # noqa: E402

ENGINE_SOURCE = """
import torch


def forward(x, weight):
    return torch.mm(x, weight.T)
"""
BUILD = """
def build(torch, device):
    x = torch.empty((4, 16), dtype=torch.bfloat16, device=device)
    weight = torch.empty(({rows}, 16), dtype=torch.bfloat16, device=device)
    return [((x, weight), {{}})]
"""
STACK = [{"rel": "toyengine/layers.py", "function": "forward"}]


def recorded():
    """What the handoff keeps of ``x @ weight.T``: the profiler saw [16, 64], the argument is [64, 16]."""
    operands = [
        {"position": 0, "shape": [4, 16], "dtype": "bfloat16", "stride": [16, 1]},
        {"position": 1, "shape": [16, 64], "dtype": "bfloat16", "stride": [1, 16]},
    ]
    records = [{"op": "aten::mm", "args": operands}]
    arguments = ({"shape": [4, 16], "dtype": "bfloat16"}, {"shape": [64, 16], "dtype": "bfloat16"})
    return [handoff.seen_in(records, argument) for argument in arguments]


def test_a_turned_operand_is_kept_as_the_argument_and_told_as_the_operator_got_it():
    x, weight = recorded()
    assert (weight["transposed"], weight["shape"], weight["stride"]) == (True, [64, 16], [16, 1])
    assert built_call.as_received(x) is x
    site = {"file": "toyengine/layers.py", "function": "forward", "line": 5}
    case = {"call_site": site, "args": [{"name": "x", "seen": x}, {"name": "weight", "seen": weight}]}
    told = calls.asked(case)["recorded"]
    assert [(t["shape"], t["stride"]) for t in told] == [([4, 16], [16, 1]), ([16, 64], [1, 16])]


@pytest.mark.parametrize(("rows", "stands"), [(64, True), (32, False)])
def test_a_build_of_a_turned_operand_stands_only_with_the_recorded_shapes(
    tmp_path, monkeypatch, rows, stands
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    package = tmp_path / "toyengine"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "layers.py").write_text(ENGINE_SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(built_call, "ENGINE", ("toyengine/",))
    for name in ("toyengine", "toyengine.layers"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    from toyengine import layers

    seen = built_call.Seen(__file__, engine=("toyengine",))
    with FakeTensorMode(allow_non_fake_inputs=True):
        problem = built_call.check(
            torch,
            BUILD.format(rows=rows),
            layers.forward,
            layers,
            recorded(),
            ["aten::mm"],
            STACK,
            {"file": "toyengine/layers.py", "function": "forward"},
            seen,
            torch.device("cpu"),
        )
    assert (problem is None) == stands, problem
    if not stands:
        assert problem["why_not"] == "the run does not reproduce the record"


def test_every_storage_of_a_fake_tensor_has_an_address_of_its_own(monkeypatch):
    """torch reports 0 for all of them, and then an output buffer overlaps every input."""
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    monkeypatch.setattr(FakeTensor, "data_ptr", FakeTensor.data_ptr)
    monkeypatch.setattr(torch.UntypedStorage, "data_ptr", torch.UntypedStorage.data_ptr)
    built_call.address_fake_tensors(torch)
    real = torch.zeros(4)
    with FakeTensorMode(allow_non_fake_inputs=True):
        x, out = torch.empty(4, 8, dtype=torch.float32), torch.empty(4, 8, dtype=torch.float32)
        rows, flat = x[2:], x.view(32)

        def shares(a, b):
            return a.data_ptr() < b.data_ptr() + b.nbytes and b.data_ptr() < a.data_ptr() + a.nbytes

        assert not shares(x, out) and not shares(x.clone(), x)
        assert shares(x, rows) and shares(rows, flat)
        assert rows.data_ptr() - x.data_ptr() == 2 * 8 * 4 and flat.data_ptr() == x.data_ptr()
        assert x.data_ptr() % 4096 == 0
        assert rows.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
        assert out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    # a real tensor keeps the address it has
    assert real.data_ptr() == real.untyped_storage().data_ptr() != 0
