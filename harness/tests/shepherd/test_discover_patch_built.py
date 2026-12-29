"""A built call is held to what the profiler recorded: each operand as the operator got it, also where that is the
transpose of the argument the handoff keeps."""

import argparse
import json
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


THEIRS = """
class Thing:
    def __init__(self):
        self.theirs = 1
"""
BACKEND_ENGINE = """
import torch
from theirs import Thing


class Base:
    def __init__(self, runner=None):
        self.runner = runner


class Backend(Base):
    needs: bool = False

    def __init__(self, runner=None):
        super().__init__(runner)
        self.table, self.topk = None, 4
        self.needs = True
        self.shared = None
        if runner:
            self.only_with_a_runner = 1
        if runner:
            self.either = 1
            self.on_one_side = 1
        else:
            self.either = 2
        if runner is False:
            raise ValueError(runner)
        else:
            self.not_refused = 1
        try:
            self.tried = int(runner)
        except TypeError:
            self.tried = 0

        def later():
            return 1

        if runner == 0:
            return
        self.after_a_return = 1

    def method(self):
        self.outside_the_constructor = 1


class Alone(Base):
    def __init__(self):
        self.own = 1


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("table", None)
        self.scale = 1


class Wrapped(Thing):
    def __init__(self):
        super().__init__()
        self.mine = 1


class Kept:
    @property
    def width(self):
        return self._width

    @width.setter
    def width(self, value):
        self._width = value

    def __init__(self):
        self.width = 1
"""
SET_ALWAYS = {"table", "topk", "needs", "shared", "either", "not_refused", "tried", "runner"}


@pytest.fixture
def backend(tmp_path, monkeypatch):
    package = tmp_path / "toyengine"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "backend.py").write_text(BACKEND_ENGINE)
    (tmp_path / "theirs.py").write_text(THEIRS)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(built_call, "ENGINE", ("toyengine/",))
    for name in ("toyengine", "toyengine.backend", "theirs"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    from toyengine import backend

    return backend


def test_what_a_constructor_sets_on_every_way_through_it(backend):
    found = built_call.constructed(backend.Backend)
    assert set(found) == SET_ALWAYS
    line = 1 + BACKEND_ENGINE.splitlines().index("        self.shared = None")
    assert found["shared"] == f"toyengine/backend.py:{line}"
    # a constructor that calls no other leaves what the other sets
    assert set(built_call.constructed(backend.Alone)) == {"own"}
    assert set(built_call.constructed(backend.Layer)) == {"table", "scale"}
    # what a class of no engine's sets is not the engine's to ask for
    assert set(built_call.constructed(backend.Wrapped)) == {"mine"}


def test_a_built_object_of_the_engine_s_is_held_to_its_constructor(backend):
    made = object.__new__(backend.Backend)
    made.table, made.topk = None, 4
    layer = object.__new__(backend.Layer)
    torch.nn.Module.__init__(layer)
    layer.register_buffer("table", torch.zeros(1))
    kept = object.__new__(backend.Kept)
    other = SimpleNamespace(held=[{"layer": layer}], kept=kept)
    found = built_call.lacking([((made, other), {"again": made})])
    # the default on the class is not the value the constructor gives, and an object is looked at once
    assert {(f["on"], f["attribute"], f["direct"]) for f in found} == {
        *(("args[0]", name, True) for name in SET_ALWAYS - {"table", "topk"}),
        ("args[1].held[0]['layer']", "scale", False),
    }
    assert {f["class"] for f in found} == {"toyengine.backend.Backend", "toyengine.backend.Layer"}
    # an argument is an argument, also where an earlier one holds it
    (again,) = built_call.lacking([((other, layer), {})])
    assert (again["on"], again["direct"]) == ("args[1]", True)
    (named,) = built_call.lacking([((), {"layer": layer})])
    assert (named["on"], named["direct"]) == ("kwargs['layer']", True)


def test_only_reading_what_the_build_lacks_is_told_apart(backend):
    made = object.__new__(backend.Backend)
    found = built_call.lacking([((made,), {})])

    def read(name):
        try:
            getattr(made, name)
        except AttributeError as e:
            return built_call.read_of_lacking(e, found)

    assert read("shared").startswith(
        "toyengine.backend.Backend.shared, which its __init__ sets at toyengine/"
    )
    # what the engine's object does not have either is whoever reads it
    assert read("nothing_of_the_engines") is None and read("on_one_side") is None
    said = AttributeError("'Backend' object has no attribute 'shared'")
    assert built_call.read_of_lacking(said, found) == read("shared")
    assert (
        built_call.read_of_lacking(AttributeError("'Other' object has no attribute 'shared'"), found) is None
    )
    assert built_call.read_of_lacking(KeyError("shared"), found) is None


STAND_INS = """
class Batch:
    declared: int = 0

    def __init__(self):
        self.ids = None


class Unrelated:
    elsewhere: int = 0

    def __init__(self):
        self.of_its_own = 1


def attach(batch):
    batch.attached = 1


def forward(x, batch: "Batch", other):
    return x
"""


@pytest.mark.parametrize(
    ("argument", "field", "said"),
    [
        (1, "ids", "which Batch has"),
        (1, "declared", "which Batch has"),
        (1, "attached", "which the engine has at toyengine/batch.py:"),
        # what only another class has of its own is not the batch's: a route that reads it there is wrong
        (1, "of_its_own", None),
        (1, "elsewhere", None),
        (1, "invented", None),
        # an argument the signature declares nothing for may be any class of the engine's
        (2, "of_its_own", "which the engine has at toyengine/batch.py:"),
        (2, "elsewhere", "which the engine has at toyengine/batch.py:"),
        (2, "invented", None),
    ],
)
def test_a_field_a_stand_in_lacks_is_the_patch_s_only_where_the_engine_has_none(
    tmp_path, monkeypatch, argument, field, said
):
    package = tmp_path / "toyengine"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "batch.py").write_text(STAND_INS)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(built_call, "ENGINE", ("toyengine/", "not_installed/"))
    for name in ("toyengine", "toyengine.batch"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    from toyengine import batch

    args = (1, SimpleNamespace(), SimpleNamespace())

    def read(value):
        try:
            getattr(value, field)
        except AttributeError as e:
            e.built_calls = [(args, {})]
            return built_call.read_of_stand_in(e, batch.forward)

    found = read(args[argument])
    assert found is None if said is None else f"{field} of the stand-in at args[{argument}], {said}" in found
    # the same where the argument is passed by its name
    if argument == 1 and said:

        def by_name():
            try:
                getattr(args[1], field)
            except AttributeError as e:
                e.built_calls = [((args[0],), {"batch": args[1]})]
                return built_call.read_of_stand_in(e, batch.forward)

        assert f"{field} of the stand-in at kwargs['batch'], {said}" in by_name()
    # a namespace the code under check made itself is none of the build's
    assert read(SimpleNamespace()) is None
    assert built_call.read_of_stand_in(KeyError(field), batch.forward) is None


def left(*names, direct=True):
    said = {"on": "args[0]", "class": "e.Backend", "set_at": "e.py:3", "direct": direct}
    return [said | {"attribute": n} for n in names]


@pytest.mark.parametrize(
    ("checks", "kept", "lacking"),
    [
        ([(True, left("a")), (True, [])], 2, None),
        ([(True, left("a", "b")), (True, left("a")), (True, left("a", "b"))], 2, left("a")),
        # one that stands is not given up for later ones that do not
        ([(True, left("a")), (False, left("a")), (False, [])], 1, left("a")),
        ([(False, []), (False, []), (False, [])], None, None),
        # what an argument holds lacks sends nothing back: it is recorded
        ([(True, left("deep", direct=False))], 1, left("deep", direct=False)),
        (
            [(True, left("a") + left("deep", direct=False)), (True, left("deep", direct=False))],
            2,
            left("deep", direct=False),
        ),
    ],
    ids=["completed", "never completed", "broken by completing", "never stands", "only held", "both"],
)
def test_a_build_that_lacks_what_a_constructor_sets_goes_back_to_its_builder(
    tmp_path, monkeypatch, checks, kept, lacking
):
    given, todo, stage = [], list(checks), SimpleNamespace(root=tmp_path, work=tmp_path)
    stage.add_tool = stage.add_input = lambda *a: None
    stage.remove = lambda: None

    def run_agents(stage_, prompts, *args, **options):
        given.append({n: dict(files) for n, files in options["given"].items()})
        record = {"answer": b"", "exit": 0, "seconds": 1, "models": [], "outside": []}
        return {n: dict(record) for n in prompts}

    def check(*args, **options):
        built, left_out = todo.pop(0)
        why = "built" if built else "the built call does not stand: x"
        return {"why": why, "built": built, "build": None, "lacking": left_out, "log": ["of the check"]}

    monkeypatch.setattr(calls.sandbox, "Stage", lambda: stage)
    monkeypatch.setattr(calls.agents, "startup_fault", lambda *a: None)
    monkeypatch.setattr(calls.agents, "run_agents", run_agents)
    monkeypatch.setattr(calls.agents, "left_by", lambda directory, name: directory.name.encode())
    monkeypatch.setattr(calls.verify, "check", check)
    monkeypatch.setattr(calls.write, "taking", lambda repo: {})
    budget = SimpleNamespace(keep=lambda path: None, report=dict)
    monkeypatch.setattr(calls.endpoint, "credentials", lambda environment: ("u", "k", False))
    monkeypatch.setattr(calls.endpoint.Budget, "of", lambda: budget)
    server = argparse.Namespace(shutdown=lambda: None)
    monkeypatch.setattr(calls.endpoint, "start_endpoint", lambda *a: server)
    monkeypatch.setattr(calls, "asked", lambda case: {})
    (tmp_path / "targets/q").mkdir(parents=True)
    (tmp_path / "targets/q/case.json").write_text("{}")
    words = ["--repo", "r", "--base", "b", "--engine-source", "e", "--image", "i", "--only", "q"]
    calls.main([*words, "--targets", str(tmp_path / "targets"), "--out", str(tmp_path / "out")])
    (row,) = json.loads((tmp_path / "out/builds.json").read_text())["rows"]
    assert row["built"] is (kept is not None) and row.get("lacking") == lacking
    built = tmp_path / "out/q/build.py"
    assert (built.read_text() if built.is_file() else None) == (kept and f"q-try{kept}")
    assert len(given) == len(checks) and not todo
    if checks[0][0] and len(checks) > 1:
        told = json.loads(given[1]["q-try2"]["problem.json"])
        # what an argument lacks and where it is set, and nothing that the check printed
        needed = [{"on": "args[0]", "class": "e.Backend", "set_at": "e.py:3", "attribute": "a"}]
        assert told["why"] == calls.UNFINISHED and "log" not in told
        assert [one for one in told["lacking"] if one["attribute"] == "a"] == needed
        assert all(one["attribute"] != "deep" for one in told["lacking"])
