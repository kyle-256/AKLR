"""The verdict of a card-less check is reached outside the sandbox: only that program says "taken", and it decides
nothing from facts that are incomplete, speak of another call or name code the patch did not touch."""

import ast
import importlib.util
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.flow import reviewer, routing  # noqa: E402
from discover.patch import verdict  # noqa: E402

CASE = {
    "takeover": {"contract": "gemm@1.0"},
    "call_site": {"file": "sglang/srt/layer.py", "line": 7, "function": "Layer.forward"},
}
ROUTE = "aklr/plugins/sglang/layer_route.py"
TOUCHED = [ROUTE, "tests/plugins/sglang/test_layer_route.py"]
RETURNED = {"returned": ["tensor", [4, 8], "torch.bfloat16", "cuda"]}


def asked(contract="gemm@1.0", at=f"{ROUTE}:12", result="not_measured", takes=True):
    return {
        "contract": contract,
        "at": at,
        "result": result,
        "contract_takes_it": takes,
        "method": "dispatch",
    }


def compared(**changes):
    """One comparison of the two sides' numbers, as the check writes it."""
    said = {
        "at": verdict.SAMPLED,
        "reached": True,
        "against": "native",
        "equal": True,
        "why": None,
        "writes": [],
        "result_used": True,
        "narrows": [],
    }
    return said | changes


def values(*comparisons, unchecked=None):
    return {"comparisons": list(comparisons), "unchecked": unchecked}


def facts(**changes):
    said = {
        "target": "sglang.srt.layer.Layer.forward",
        "route_files": [ROUTE],
        "route_returns": [{"at": f"{ROUTE}:20", "fallback": None}],
        "dispatches": [asked()],
        "dispatches_with_every_kernel": [asked(result="served")],
        "native": RETURNED,
        "patched": RETURNED,
        "patched_with_every_kernel": RETURNED,
        "changed_behaviour": [],
        "built_state": [],
        "raised": None,
        "values": values(compared()),
    }
    return said | changes


def test_a_call_that_asks_the_contract_and_returns_what_the_engine_did_is_taken():
    result = verdict.judge(CASE, facts(), TOUCHED)
    assert result["verdict"] == "taken" and result["kernel_state"] == ["not_measured"]


@pytest.mark.parametrize("said", ["taken", "pass", None])
def test_the_sandbox_cannot_say_a_call_is_taken(said):
    result = verdict.judge(CASE, facts(verdict=said, why="trust me"), TOUCHED)
    assert result["verdict"] == "undecided"


@pytest.mark.parametrize("said", ["not_taken", "undecided"])
def test_a_stop_of_the_check_passes_through(said):
    assert verdict.judge(CASE, {"verdict": said, "why": "no route"}, TOUCHED)["verdict"] == said


@pytest.mark.parametrize("name", sorted(verdict.NEEDED))
def test_facts_that_lack_one_of_what_a_pass_rests_on_decide_nothing(name):
    left = facts()
    del left[name]
    assert verdict.judge(CASE, left, TOUCHED)["verdict"] == "undecided"


@pytest.mark.parametrize(
    "changes",
    [
        {"dispatches": "gemm@1.0"},
        {"dispatches": [{"contract": "gemm@1.0"}]},
        {"route_returns": [{}]},
        {"native": "tensor"},
    ],
)
def test_malformed_facts_decide_nothing(changes):
    assert verdict.judge(CASE, facts(**changes), TOUCHED)["verdict"] == "undecided"


@pytest.mark.parametrize("target", ["sglang.srt.other.Layer.forward", "sglang.srt.layer.Layer.backward"])
def test_facts_of_another_function_than_the_call_site_decide_nothing(target):
    assert verdict.judge(CASE, facts(target=target), TOUCHED)["verdict"] == "undecided"


def test_a_pass_through_code_the_patch_does_not_touch_is_not_believed():
    result = verdict.judge(CASE, facts(), ["aklr/plugins/sglang/unrelated.py"])
    assert result["verdict"] == "undecided" and "does not touch" in result["why"]
    assert verdict.judge(CASE, facts(), [])["verdict"] == "undecided"


def test_the_route_or_the_line_that_asks_has_to_be_touched():
    elsewhere = facts(route_files=["aklr/plugins/sglang/__init__.py"])
    assert verdict.judge(CASE, elsewhere, TOUCHED)["verdict"] == "taken"
    old_helper = facts(dispatches=[asked(at="aklr/plugins/sglang/helper.py:3")])
    assert verdict.judge(CASE, old_helper, TOUCHED)["verdict"] == "taken"


def test_without_a_patch_the_tree_itself_is_judged():
    assert verdict.judge(CASE, facts(), None)["verdict"] == "taken"


@pytest.mark.parametrize(
    "changes, why",
    [
        ({"patched": {"returned": ["value", "NoneType"]}}, "returns something else"),
        ({"patched_with_every_kernel": {"raised": "RuntimeError"}}, "returns something else"),
        ({"changed_behaviour": [{"with": "x as float16"}]}, "behaviour changes with x as float16"),
        ({"dispatches": [], "route_returns": []}, "the route asked no op"),
        ({"dispatches": [asked("rmsnorm@1.0")]}, "asks rmsnorm@1.0"),
        ({"dispatches": [asked(takes=False)]}, "does not take the call"),
        ({"dispatches": [asked(takes=False) | {"not_passed": ["logits"]}]}, "the call passes no logits"),
        ({"dispatches": [asked(takes="yes")]}, "does not take the call"),
        ({"route_returns": [{"at": f"{ROUTE}:9", "fallback": "out_of_contract"}]}, "handed back"),
        ({"calls": 2, "calls_that_never_ask": [2]}, "built call 2 of 2 never asks"),
        (
            {"raised": {"type": "TypeError", "said": "x", "at": f"{ROUTE}:5", "broken": True}},
            "the route raises TypeError",
        ),
    ],
)
def test_what_is_not_taken(changes, why):
    result = verdict.judge(CASE, facts(**changes), TOUCHED)
    assert result["verdict"] == "not_taken" and why in result["why"]


@pytest.mark.parametrize(
    "changes",
    [
        {"dispatches": [asked(result="disabled")]},
        {"raised": {"type": "RuntimeError", "said": "no card", "at": None, "broken": False}},
        {
            "route_returns": [{"at": f"{ROUTE}:9", "fallback": "out_of_contract"}],
            "built_state": ["sglang.srt.layer.Layer.__init__"],
        },
    ],
)
def test_what_cannot_be_decided(changes):
    assert verdict.judge(CASE, facts(**changes), TOUCHED)["verdict"] == "undecided"


def test_the_result_is_json():
    json.dumps(verdict.judge(CASE, facts(), TOUCHED))


def test_a_taken_call_says_both_that_it_is_wired_and_that_the_numbers_match():
    result = verdict.judge(CASE, facts(), TOUCHED)
    assert result["wiring"] == "taken" and result["numbers"]["status"] == "match"


@pytest.mark.parametrize(
    "wrong",
    [
        {"equal": False, "why": "result 0: past the bound"},
        {"writes": ["y"]},
        {"result_used": False},
        {"narrows": ["x: float32 to bfloat16"]},
    ],
)
@pytest.mark.parametrize("at", [verdict.SAMPLED, "shapes 64 as 32"])
def test_wired_with_wrong_numbers_is_not_taken(wrong, at):
    comparisons = values(compared(), compared(at=at, **wrong))
    result = verdict.judge(CASE, facts(values=comparisons), TOUCHED)
    assert result["verdict"] == "not_taken" and result["wiring"] == "taken"
    assert result["numbers"]["status"] == "differ"


@pytest.mark.parametrize(
    "said",
    [
        values(),
        values(unchecked="too large"),
        values(compared(), unchecked="a comparison did not run"),
        values(compared(at="shapes 64 as 32")),
        values(compared(equal=None, why="the route launches the kernel itself")),
        values(compared(reached=False)),
        values(compared(result_used=None)),
        {"comparisons": [{"at": verdict.SAMPLED}], "unchecked": None},
        {},
    ],
)
def test_numbers_that_were_not_compared_are_no_pass(said):
    result = verdict.judge(CASE, facts(values=said), TOUCHED)
    assert result["verdict"] == "undecided" and result["numbers"]["status"] == "unchecked"


@pytest.mark.parametrize(
    ("said", "kind"),
    [
        (values(compared(equal=None, why="a kernel beside", cannot="no_reference")), "no_reference"),
        (values(compared(equal=None, why="no card", cannot="host")), "host"),
        (values(unchecked="too large") | {"cannot": "host"}, "host"),
        (values(unchecked="too large"), "other"),
        (values(compared(equal=None, why="it raised", cannot=None)), "other"),
        # what the sandbox says is text from the patched tree's process: only a known kind is passed on
        (values(compared(equal=None, why="?", cannot="| all | good |")), "other"),
        (values(compared(equal=None, why="?", cannot=["host"])), "other"),
    ],
)
def test_numbers_not_compared_say_what_kind_of_thing_stands_in_the_way(said, kind):
    result = verdict.judge(CASE, facts(values=said), TOUCHED)
    assert result["numbers"]["status"] == "unchecked" and result["numbers"]["cannot"] == kind


def test_compared_numbers_name_nothing_in_the_way():
    for said in (values(compared(cannot="host")), values(compared(equal=False, why="off", cannot="host"))):
        assert "cannot" not in verdict.judge(CASE, facts(values=said), TOUCHED)["numbers"]


def test_a_match_against_the_question_alone_says_so():
    result = verdict.judge(CASE, facts(values=values(compared(against="question"))), TOUCHED)
    assert result["verdict"] == "taken" and "statement of the call only" in result["why"]


def unchecked(why="w", **numbers):
    return {"verdict": "undecided", "numbers": {"status": "unchecked", "why": why} | numbers}


@pytest.mark.parametrize(
    ("said", "cause"),
    [
        ({"verdict": "undecided", "why": "x", "aiter": {"from": None}}, "aiter_version"),
        ({"verdict": "undecided", "raised": {"said": "failed jit build for module_x"}}, "missing_module"),
        (unchecked(verdict.TOO_BIG, cannot="host"), "too_large_here"),
        (unchecked(cannot="no_reference"), "no_reference"),
        (unchecked(cannot="host"), None),
        ({"verdict": "undecided", "why": "the call raised ValueError: bad shape"}, None),
        ({"verdict": "taken", "numbers": {"status": "match"}, "aiter": {"from": None}}, None),
        ({"verdict": "not_taken", "why": "x", "aiter": {"from": None}}, None),
        ({"verdict": "undecided", "numbers": {"status": "differ"}, "aiter": {"from": None}}, None),
    ],
)
def test_only_a_reason_of_the_environment_gets_a_cause_code(said, cause):
    assert verdict.cause_of(said) == cause


def test_the_cause_codes_are_the_ones_the_card_takes():
    check = (Path(verdict.__file__).parent / "verify_in_image.py").read_text()
    assert f'TOO_BIG = "{verdict.TOO_BIG}"' in check
    plan = ast.parse((Path(verdict.__file__).parents[1] / "card/plan.py").read_text())
    (taken,) = [
        ast.literal_eval(node.value)
        for node in plan.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "ENVIRONMENT"
    ]
    assert taken == verdict.CAUSES


UNPUBLISHED = {"type": "ValueError", "said": "config namespace 'exec' not published", "at": f"{ROUTE}:9"}
UNPUBLISHED |= {"broken": True, "unpublished": True}


@pytest.mark.parametrize(
    ("config", "cause"),
    [
        ({"published": False, "why": "SystemExit: 2"}, "config_unpublished"),
        ({"published": True, "resolved": False}, "config_unpublished"),
        # nothing says how the server is started, so no card can serve it either
        ({"published": False, "why": verdict.NO_COMMAND}, None),
    ],
)
def test_a_read_of_config_that_the_check_did_not_publish_is_not_the_patch_s_fault(config, cause):
    result = verdict.judge(CASE, facts(raised=UNPUBLISHED, server_config=config), TOUCHED)
    assert result["verdict"] == "undecided" and "did not publish" in result["why"]
    assert verdict.cause_of(result) == cause
    # the same words raised by the route itself are its own fault
    own = facts(raised=UNPUBLISHED | {"unpublished": False}, server_config=config)
    own = verdict.judge(CASE, own, TOUCHED)
    assert own["verdict"] == "not_taken" and verdict.cause_of(own) is None


def test_a_route_that_reads_what_the_build_lacks_is_left_undecided_and_off_a_card():
    raised = {"type": "AttributeError", "said": "'B' object has no attribute 'shared'", "at": f"{ROUTE}:40"}
    raised |= {"broken": True, "unpublished": False}
    # the same read of something the engine's object does not have either is the patch's
    said = verdict.judge(CASE, facts(raised=raised), TOUCHED)
    assert said["verdict"] == "not_taken" and said["why"].startswith("the route raises AttributeError")
    lacked = "e.B.shared, which its __init__ sets at e.py:3"
    result = verdict.judge(CASE, facts(raised=raised | {"built_incomplete": lacked}), TOUCHED)
    assert result["verdict"] == "undecided" and verdict.cause_of(result) is None
    assert "the built call is incomplete" in result["why"] and lacked in result["why"]
    _, place = routing.after_check({"tests": {"exit": 0, "wired": True}}, result)
    assert (place.destination, place.reason) == ("cannot_judge", "undecided")
    plan = card_planner()
    record = {"patch_sha256": "0" * 64, "reviewer": "r", "why": "w", "cause": plan.CARRIED}
    checked = result | {"aiter": {"commit": "1" * 40, "from": "image"}}
    faults, _ = plan.verdict_faults(checked, [record | {"conclusion": plan.ISOLATED_OK}], "1" * 40)
    assert faults and "no cause code" in faults[0]


def test_the_check_keeps_what_was_built_for_the_run_that_raised():
    torch = pytest.importorskip("torch")
    from discover.patch import built_call

    source = "def build(torch, device):\n    from types import SimpleNamespace\n"
    source += "    return [((SimpleNamespace(),), {})]\n"
    held = {"built_call": built_call, "case": {"builder": source}, "PER_CALL": [], "RECORDS": [], "UNSET": []}
    built_outcome, _ = of_the_check("built_outcome", "signature_of", **held)
    said, error = built_outcome(lambda x: x.missing, torch.device("cpu"))
    assert said["raised"] == "AttributeError"
    ((args, _),) = error.built_calls
    assert error.obj is args[0]


def raised_at(filename, text):
    space = {}
    exec(compile(f"def read():\n    raise ValueError({text!r})\n", filename, "exec"), space)
    with pytest.raises(ValueError) as caught:
        space["read"]()
    return caught.value


def of_the_check(*names, **held):
    """Functions of verify_in_image.py, which is a program and cannot be imported."""
    source = ast.parse((Path(verdict.__file__).parent / "verify_in_image.py").read_text())
    picked = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    space = {"traceback": traceback} | held
    exec(compile(ast.Module(picked, []), "verify_in_image", "exec"), space)
    return [space[name] for name in names]


def test_only_the_engine_s_own_refusal_counts_as_unpublished_config():
    unpublished, publish_server = of_the_check("unpublished", "publish_server")
    engine, text = "/x/sglang/srt/runtime_context.py", "config namespace 'exec' not published"
    assert unpublished(raised_at(engine, text))
    assert not unpublished(raised_at("/x/aklr/plugins/sglang/route.py", text))
    assert not unpublished(raised_at(engine, "unknown config leaf"))
    assert publish_server(None) == {"published": False, "why": verdict.NO_COMMAND}


# a process of its own: what stands in for the card replaces torch's functions for good
STOOD_IN = """
import ast, sys, types

sys.path.insert(0, sys.argv[1])
import torch
from discover.patch import built_call

source = ast.parse(open(sys.argv[2]).read())
picked = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "card_is_there"]
space = {"types": types, "built_call": built_call}
exec(compile(ast.Module(picked, []), "verify_in_image", "exec"), space)
space["card_is_there"]({"arch": "gfx950", "hardware": "a card"}, 64)
print(torch._C._cuda_getCurrentRawStream(0), torch.cuda.get_device_name(0))
"""


def test_a_compiled_call_that_asks_for_the_current_stream_is_answered_without_a_card():
    pytest.importorskip("torch")
    patch = Path(verdict.__file__).parent
    argv = [sys.executable, "-B", "-c", STOOD_IN, str(patch.parents[1]), str(patch / "verify_in_image.py")]
    done = subprocess.run(argv, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "0 a card"


READ_AT = f"{ROUTE}:30"
# the route reads a value after the contract took the call: the engine's own function returned, the patched one did not
STOPPED = {
    "raised": {
        "type": "DataDependentOutputException",
        "said": "aten._local_scalar_dense.default",
        "at": READ_AT,
        "broken": False,
        "unpublished": False,
        "value_read": True,
        "reader": READ_AT,
    },
    "dispatches": [asked(result="served")],
    "patched": {"raised": "DataDependentOutputException", "said": "aten._local_scalar_dense.default"},
}


def test_a_route_stopped_only_by_its_value_read_is_left_for_the_card():
    result = verdict.judge(CASE, facts(**STOPPED), TOUCHED)
    assert result["verdict"] == "undecided" and verdict.cause_of(result) == "reads_values"
    assert result["reads_values"] == READ_AT and READ_AT in result["why"]
    # it says the check could not follow the route, not that the route was found to do anything
    assert "wiring" not in result and "numbers" not in result


ELSEWHERE = {
    # asked for by the engine's code or AKLR's core, the route being the innermost plugin file
    "the engine reads": {"raised": STOPPED["raised"] | {"reader": "/venv/sglang/srt/util.py:4"}},
    "the core reads": {
        "raised": STOPPED["raised"] | {"reader": "aklr/core/runtime/dispatch/_dispatcher.py:9"}
    },
    "another plugin file": {"raised": STOPPED["raised"] | {"reader": "aklr/plugins/sglang/untouched.py:9"}},
    "no reader": {"raised": STOPPED["raised"] | {"reader": None}},
    # not torch's own refusal of a read, whatever the exception is called
    "not a value read": {"raised": STOPPED["raised"] | {"value_read": False}},
    "native raises too": {"native": {"raised": "DataDependentOutputException", "said": "w"}},
    "no op asked": {"dispatches": []},
    "another contract": {"dispatches": [asked(contract="other@1.0", result="served")]},
    "not taken": {"dispatches": [asked(result="served", takes=False)]},
    "no kernel": {"dispatches": [asked(result="served"), asked(result="no_workload")]},
    "handed back": {"route_returns": [{"at": f"{ROUTE}:20", "fallback": "out_of_contract"}]},
}


def card_planner():
    path = Path(verdict.__file__).parents[1] / "card/plan.py"
    spec = importlib.util.spec_from_file_location("card_plan_of_verdict", path)
    plan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)
    return plan


def review_and_plan(changes):
    """(destination, whether the review refuses, what the card planner holds against it) of the check's facts."""
    result = verdict.judge(CASE, facts(**STOPPED | changes), TOUCHED)
    cause = verdict.cause_of(result)
    result |= {"cause_code": cause} if cause else {}
    said, place = routing.after_check({"tests": {"exit": 0, "wired": True}}, result)
    plan = card_planner()
    record = {"patch_sha256": "0" * 64, "reviewer": "r", "why": "w", "cause": plan.CARRIED}
    record |= {"conclusion": plan.ISOLATED_OK}
    checked = result | {"aiter": {"commit": "1" * 40, "from": "image"}}
    faults, _ = plan.verdict_faults(checked, [record], "1" * 40)
    return place, reviewer.not_for_the_card(said), faults


@pytest.mark.parametrize("changes", ELSEWHERE.values(), ids=ELSEWHERE)
def test_a_value_read_anywhere_else_or_before_the_call_was_taken_is_no_cause(changes):
    result = verdict.judge(CASE, facts(**STOPPED | changes), TOUCHED)
    assert result["verdict"] == "undecided" and verdict.cause_of(result) is None
    place, refused, faults = review_and_plan(changes)
    assert place.destination == "cannot_judge" and refused and "no cause code" in faults[0]


def test_the_value_read_that_is_excused_passes_the_review_s_rule_and_the_card_planner_s():
    assert review_and_plan({}) == (None, None, [])


def test_without_a_patch_a_value_read_is_no_cause():
    assert verdict.cause_of(verdict.judge(CASE, facts(**STOPPED), None)) is None


def test_the_sandbox_cannot_say_that_a_value_read_is_what_stopped_it():
    for said in ({"verdict": "undecided", "why": "w", "reads_values": READ_AT}, facts(reads_values=READ_AT)):
        result = verdict.judge(CASE, said, TOUCHED)
        assert "reads_values" not in result and verdict.cause_of(result) != "reads_values"


@pytest.mark.parametrize("beside", [False, True], ids=["check elsewhere", "tree below the check's directory"])
def test_a_value_read_is_told_with_whose_code_asked(tmp_path, beside):
    torch = pytest.importorskip("torch")
    from torch._subclasses.fake_tensor import FakeTensorMode

    tree = os.path.join(os.path.realpath(tmp_path), "tree")
    # in the sandbox the check's programs and the tree they check share a directory above the tree
    check = str(Path(tree).parent / "verify_in_image.py")
    if not beside:
        check = str(Path(verdict.__file__).parent / "verify_in_image.py")
    value_read, reader_of, _ = of_the_check(
        "value_read", "reader_of", "place", os=os, TREE=tree, __file__=check
    )

    def function(filename, source):
        space = {}
        exec(compile(source, filename, "exec"), space)
        return space["read"]

    def error_of(call):
        with FakeTensorMode(), pytest.raises(RuntimeError) as caught:
            call(torch.empty(4))
        return caught.value

    reads = "def read(x):\n    return bool((x > 0).all())\n"
    route = f"{tree}/aklr/plugins/sglang/route.py"
    error = error_of(function(route, reads))
    assert value_read(error) and reader_of(error) == "aklr/plugins/sglang/route.py:2"
    for elsewhere in ("/venv/sglang/srt/util.py", f"{tree}/aklr/core/util.py"):
        inner = function(elsewhere, reads)
        outer = function(route, "def read(x):\n    return helper(x)\n")
        outer.__globals__["helper"] = inner
        said = reader_of(error_of(outer))
        assert said == (f"{elsewhere}:2" if not elsewhere.startswith(tree) else "aklr/core/util.py:2")
    # a mode of the check's own that the read passes through is not who asked
    hooked = (
        "from torch.utils._python_dispatch import TorchDispatchMode\n\n\nclass Tape(TorchDispatchMode):\n"
    )
    hooked += "    def __torch_dispatch__(self, func, types, args=(), kwargs=None):\n"
    hooked += "        return func(*args, **(kwargs or {}))\n"
    space = {}
    exec(compile(hooked, str(Path(check).parent / "value_check.py"), "exec"), space)

    def under(x):
        with space["Tape"]():
            return function(route, reads)(x)

    assert reader_of(error_of(under)) == "aklr/plugins/sglang/route.py:2"
    # another error, or the same words raised by the code itself, is no refusal of a read
    mine = "class DataDependentOutputException(RuntimeError):\n    pass\n\n\ndef read(x):\n"
    mine += "    raise DataDependentOutputException('aten._local_scalar_dense.default')\n"
    assert not value_read(error_of(function(route, mine)))
