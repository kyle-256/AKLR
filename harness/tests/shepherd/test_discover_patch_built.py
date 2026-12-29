"""A built call is held to what the profiler recorded: each operand as the operator got it, also where that is the
transpose of the argument the handoff keeps."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.patch import baseline_check, built_call, calls, handoff  # noqa: E402

# what a card's profiler shows of an out-of-place and of an in-place masked_fill, innermost first
CHAIN = ["aten::copy_", "aten::clone", "aten::masked_fill"]
INPLACE = ["aten::masked_fill_", "aten::masked_fill"]
FILL_ENGINE = """
from outside import fill


def forward(x):
    y = x + 1
    return y.masked_fill(y > 0, -1)


def helped(x):
    return fill(x + 1)


def other(x):
    return x + 1
"""
OUTSIDE = """
def fill(y):
    return y.masked_fill(y > 0, -1)
"""
FILL_BUILD = """
def build(torch, device):
    x = torch.empty((4, 16), dtype=torch.bfloat16, device=device)
    x.masked_fill(x > 0, 0)  # what build() itself runs stands for nothing
    return [((x,), {})]
"""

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


@pytest.mark.parametrize(
    ("chains", "ran", "missing"),
    [
        ([CHAIN, INPLACE], {"aten::masked_fill"}, []),
        ([CHAIN, INPLACE], {"aten::copy_", "aten::masked_fill_"}, []),
        ([CHAIN, INPLACE], {"aten::add"}, ["aten::copy_", "aten::masked_fill_"]),
        ([CHAIN, INPLACE], {"aten::clone"}, ["aten::masked_fill_"]),
        # one of the copies was the engine's own call: nothing around it stands for that one
        ([CHAIN, INPLACE, ["aten::copy_"]], {"aten::masked_fill"}, ["aten::copy_"]),
        ([], {"aten::masked_fill"}, ["aten::copy_", "aten::masked_fill_"]),
    ],
)
def test_a_composite_stands_for_what_a_card_ran_inside_it(chains, ran, missing):
    assert built_call.not_run(["aten::copy_", "aten::masked_fill_"], chains, ran) == missing


@pytest.mark.parametrize(("function", "stands"), [("forward", True), ("helped", False), ("other", False)])
def test_only_the_engine_s_own_composite_counts_for_a_built_call(tmp_path, monkeypatch, function, stands):
    from torch._subclasses.fake_tensor import FakeTensorMode

    package = tmp_path / "toyengine"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "fills.py").write_text(FILL_ENGINE)
    (tmp_path / "outside.py").write_text(OUTSIDE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(built_call, "ENGINE", ("toyengine/",))
    for name in ("toyengine", "toyengine.fills", "outside"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    from toyengine import fills

    seen = built_call.Seen(__file__, engine=("toyengine",))
    record = {"op": "aten::add", "position": 0, "shape": [4, 16], "dtype": "bfloat16", "stride": [16, 1]}
    with FakeTensorMode(allow_non_fake_inputs=True):
        problem = built_call.check(
            torch,
            FILL_BUILD,
            getattr(fills, function),
            fills,
            [record],
            ["aten::add", "aten::copy_", "aten::masked_fill_"],
            [{"rel": "toyengine/fills.py", "function": function}],
            {"file": "toyengine/fills.py", "function": function},
            seen,
            torch.device("cpu"),
            [["aten::add"], CHAIN, INPLACE],
        )
    assert (problem is None) == stands, problem
    if not stands:
        assert problem["missing"] == [
            "operator aten::copy_ never ran (nor, around it, aten::clone, aten::masked_fill)",
            "operator aten::masked_fill_ never ran (nor, around it, aten::masked_fill)",
        ]


def launch(correlation, *ops):
    """The records of one launch, its operators innermost first."""
    return [{"trace": "t", "correlation": correlation, "level": i, "op": op} for i, op in enumerate(ops)]


def test_the_handoff_names_what_was_around_each_operator():
    stacks = [
        {"ops": CHAIN},
        {"ops": INPLACE},
        {"ops": ["aten::copy_"]},
        {"ops": ["aten::mm", "sglang::step"]},
    ]
    records = [*launch(0, "aten::copy_"), *launch(1, "aten::masked_fill_"), *launch(3, "aten::mm")]
    found = handoff.native_of(records, stacks)
    assert found["ops"] == ["aten::copy_", "aten::masked_fill_", "aten::mm"]
    assert found["chains"] == [["aten::copy_"], CHAIN, INPLACE, ["aten::mm"]]
    # without the stacks, from the levels the records of one launch hold
    assert handoff.native_of([*launch(0, *CHAIN), *launch(1, *INPLACE)])["chains"] == [CHAIN, INPLACE]
    # where nothing was around anything there is nothing to say
    assert "chains" not in handoff.native_of(records, [{"ops": ["aten::copy_"]}])


def test_an_argument_is_looked_up_where_a_check_can_see_it():
    tensor = {"shape": [4, 16], "dtype": "bfloat16", "stride": [16, 1]}
    inner = {"op": "aten::copy_", "args": [{"position": 1, **tensor}]}
    outer = {"op": "aten::clone", "args": [{"position": 0, **tensor}]}
    argument = {"shape": [4, 16], "dtype": "bfloat16"}
    native = {"chains": [CHAIN]}
    assert handoff.seen_in(handoff.witnesses_of([inner, outer], native), argument)["op"] == "aten::clone"
    # still found where only the inner one was recorded with it
    assert handoff.seen_in(handoff.witnesses_of([inner], native), argument)["op"] == "aten::copy_"


@pytest.mark.parametrize(
    ("chains", "around"),
    [
        ([CHAIN, INPLACE], {"aten::copy_": CHAIN[1:], "aten::masked_fill_": INPLACE[1:]}),
        ([CHAIN, ["aten::copy_"]], None),
        ([], None),
    ],
)
def test_the_builder_is_told_which_composites_stand_for_an_operator(chains, around):
    site = {"file": "toyengine/fills.py", "function": "forward", "line": 1}
    native = {"ops": ["aten::copy_", "aten::masked_fill_"], "chains": chains}
    assert calls.asked({"call_site": site, "args": [], "native": native}).get("around") == around


@pytest.mark.parametrize(("composite", "status"), [(True, "same"), (False, "differs")])
def test_a_baseline_that_runs_the_composite_runs_what_the_card_ran_inside(composite, status):
    def run(x):
        return x.masked_fill(x > 0, -1) if composite else x + 1

    contract = SimpleNamespace(contract_id="toy@1.0", baseline=SimpleNamespace(baseline=run))
    records = [*launch(0, "aten::gt"), *launch(1, *CHAIN)]
    said = baseline_check.baseline_check(contract, {"x": torch.ones(2, 2)}, handoff.native_of(records))
    assert said["status"] == status, said
    if not composite:
        assert said["why"] == "the Baseline does not run aten::copy_, aten::gt"
