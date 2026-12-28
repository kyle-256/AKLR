"""For every fact the checker looks at, an answer that states it wrongly must come back undecided. No torch here: what binds a call is in discover/campaign/check/test_binding.py."""

import ast
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/discover/campaign/check")
)

import check  # noqa: E402
import constants  # noqa: E402
import constants_cpp  # noqa: E402
import constants_triton  # noqa: E402
import merge  # noqa: E402
from discover_check_world import (  # noqa: E402
    AITER_SOURCE,
    ARGS,
    AROUND,
    AS_WORDS,
    ASKING,
    BUILT_IN,
    CALLER,
    CALLS,
    CONTRACT,
    COPY,
    DECLINED,
    DECLINES,
    DIRECT,
    DISPATCH_FRAME,
    FILL,
    FUSED,
    FUSED_STEP,
    HANGS,
    LINE,
    MISSING,
    MODEL,
    MODEL_FRAME,
    NAME,
    NEW,
    NO_GRAD,
    NORMAL,
    OBJECT,
    OPENING,
    PASSES,
    PLUGGED,
    PROVIDER,
    ROUTE,
    ROUTE_AT,
    ROUTE_FILE,
    ROUTE_FRAME,
    ROWS,
    SERVE,
    SETS_ONCE,
    SHELL,
    SITE,
    TAKEN,
    TENSOR,
    TOLD,
    TRACER,
    TREE,
    UNASKED,
    WEIGHT,
    WHY_NOT,
    WIRED,
    World,
    asking_another,
    attached,
    base,
    binding,
    call_of,
    carried,
    changed,
    codec_contract,
    condition,
    derived,
    direct_world,
    ended,
    frame,
    gated,
    holding,
    judged,
    judged_by,
    kept,
    line_of,
    listed,
    made_up_contracts,  # noqa: F401  (a fixture that applies itself)
    main_of,
    matrices,
    moved,
    mover,
    neighbour,
    nested,
    parted,
    plugged,
    points,
    ready,
    record,
    refused,
    registering,
    repacked,
    reshaped,
    restack,
    routed,
    split,
    strided,
    taking,
    traced,
    wired,
    with_shell,
    written,
)

# what every answer must carry


def test_an_answer_that_holds_is_left_as_it_was(tmp_path):
    got = World(tmp_path).one(TAKEN)
    assert got == TAKEN


@pytest.mark.parametrize(
    "answer, reason",
    [
        (changed(TAKEN, verdict="surely"), "unknown verdict"),
        (changed(TAKEN, why=""), "required fields are missing: why"),
        (changed(TAKEN, kernels=[]), "required fields are missing: kernels"),
        (changed(TAKEN, evidence=[]), "required fields are missing: evidence"),
        (changed(TAKEN, covers=["h09"]), "the evidence pack does not have"),
        (changed(TAKEN, covers=["h01", "h01"]), "duplicates"),
        (changed(TAKEN, share=0.3), "differs from the sum in the evidence pack"),
        (
            changed(TAKEN, evidence=[{"file": "nowhere.json", "at": 1, "says": "x"}]),
            "cited in evidence does not exist",
        ),
        (changed(TAKEN, call_site__line=2), "not on the sampled call stacks of what it covers"),
        (
            changed(TAKEN, call_site__function="Model.reduce"),
            "line 3 of call_site is not inside function Model.reduce",
        ),
        (changed(TAKEN, call_site__file="sgl/none.py"), "no such file"),
        (changed(TAKEN, call_site__line=900), "has no line 900"),
        (changed(TAKEN, call_site="sgl/model.py:3"), "call_site"),
    ],
)
def test_a_wrong_common_field_turns_the_item_back(tmp_path, answer, reason):
    refused(World(tmp_path).one(answer), reason)


def test_what_was_claimed_stays_readable(tmp_path):
    got = World(tmp_path).one(changed(TAKEN, share=0.3))
    assert got["claimed_verdict"] == "taken_over" and got["kernels"] == ["ours_a8w4"] and got["share"] == 0.3


@pytest.mark.parametrize("line", [2, 3], ids=["its def line", "inside its body"])
def test_a_frame_within_its_function_does_not_condemn_the_source(tmp_path, line):
    kept(World(tmp_path, source_check=listed(line)).one(TAKEN), "taken_over")


@pytest.mark.parametrize(
    "line, function",
    [(6, "forward"), (1, "forward"), (3, "no_such")],
    ids=["below it", "above it", "no such function"],
)
def test_nothing_that_rests_on_a_source_with_a_frame_outside_its_function_holds(tmp_path, line, function):
    refused(
        World(tmp_path, source_check=listed(line, function)).one(TAKEN),
        "did not pass the check of sampled frame lines",
    )


def test_a_decorator_line_is_the_functions_start(tmp_path):
    model = MODEL.replace("    def reduce", "    @torch.no_grad()\n    def reduce")
    w = World(tmp_path, model=model, source_check=listed(5, "reduce"))
    assert w.opened().frame_tiers["sglang"] == {1: 2, 2: 1, 3: 0}


def test_a_lambda_or_comprehension_frame_is_not_counted(tmp_path):
    kept(World(tmp_path, source_check=listed(3, "<listcomp>")).one(TAKEN), "taken_over")


def test_a_list_of_mismatches_that_cannot_be_read_is_left_to_the_packs_word(tmp_path):
    said = {"frames": 9, "usable": False, "mismatched": ["sgl/model.py:6"]}
    refused(World(tmp_path, source_check=said).one(TAKEN), "did not pass the check of sampled frame lines")


def test_a_source_no_frame_was_looked_at_is_not_trusted(tmp_path):
    w = World(tmp_path)
    pack = w.opened()
    assert pack.sources_fit("aiter", {}) is False and pack.sources_fit("aklr", {}) is True


def test_akl_frames_that_do_not_fit_the_tree_make_the_tree_unusable(tmp_path):
    w = World(tmp_path)
    route = tmp_path / "tree/aklr/plugins/sglang/route.py"
    route.write_text(
        "\n" * 20 + route.read_text()
    )  # another version of the file: the sampled line is not in `route`
    refused(w.one(DECLINED), "the sources of aklr did not pass")


def test_every_item_is_covered_once(tmp_path):
    w = World(tmp_path)
    again = changed(TAKEN, id="A2")
    result = w.run(TAKEN, again)
    assert result["answered_twice"] == ["h01"] and result["not_answered"] == ["h02", "h03", "h04"]
    for one in result["items"]:
        refused(one, "is also in another entry")


# taken over


@pytest.mark.parametrize(
    "answer, reason",
    [
        (changed(TAKEN, kernels=["another_kernel"]), "no covered item launched this kernel"),
        (changed(TAKEN, covers=["h02"], share=0.1, kernels=["native_mm"]), "is not AKLR's"),
    ],
)
def test_taken_over_needs_an_aklr_kernel_that_was_launched(tmp_path, answer, reason):
    refused(World(tmp_path).one(answer), reason)


# declined


def test_a_declined_route_that_holds(tmp_path):
    kept(World(tmp_path).one(DECLINED), "declined")


@pytest.mark.parametrize(
    "answer, reason",
    [
        (changed(DECLINED, covers=["h02"], share=0.1), "the hook of this route is not"),
        (changed(DECLINED, covers=["h01"], share=0.2), "that is AKLR's kernel"),
        (
            changed(DECLINED, takeover__route__function="other", takeover__route__line=13),
            "the hook of this route is not",
        ),
        (changed(DECLINED, takeover__route=None), "takeover.route names no file"),
        (changed(DECLINED, args=[ARGS[0] | {"shape": [50, 7168]}]), "no sampled argument is a tensor"),
        (changed(DECLINED, args=[ARGS[0] | {"dtype": "float32"}]), "no sampled argument is a tensor"),
        (changed(DECLINED, declines__line=7), "is not the condition text given"),
        (
            changed(DECLINED, declines__source="if x.shape[0] % LIMIT == 0:"),
            "is not the condition text given",
        ),
        (changed(DECLINED, declines__declines_when=True), "does not make the route give up"),
        (
            changed(DECLINED, declines__values={"x.shape[0]": 50, "LIMIT": 8}),
            "by the arguments or the source it should be 48",
        ),
        (
            changed(DECLINED, declines__values={"x.shape[0]": 48, "LIMIT": 5}),
            "by the arguments or the source it should be 8",
        ),
        (changed(DECLINED, declines__values={"x.shape[0]": 48}), "has no value that can be checked"),
        (
            changed(DECLINED, declines__values={"x.shape[0]": 48, "LIMIT": 8, "weight.shape[5]": 1}),
            "has no such dimension",
        ),
        (
            changed(
                DECLINED,
                declines__line=8,
                declines__source="if config.fast and x.shape[1] > 0:",
                declines__values={"config.fast": True},
            ),
            "its value cannot be derived",
        ),
    ],
)
def test_a_declined_claim_with_a_wrong_part_is_turned_back(tmp_path, answer, reason):
    refused(World(tmp_path).one(answer), reason)


def test_a_condition_of_dtype_and_dims_is_evaluated_as_written(tmp_path):
    said = DECLINES | {
        "line": 7,
        "source": "if x.dtype != torch.bfloat16 or x.ndim != 2:",
        "values": {"x.dtype": "bfloat16", "x.ndim": 2},
    }
    w = World(tmp_path)
    kept(w.one(changed(DECLINED, declines=said | {"declines_when": False})), "declined")
    refused(
        w.one(changed(DECLINED, declines=said | {"declines_when": True})), "does not make the route give up"
    )


@pytest.mark.parametrize(
    "frames",
    [[MODEL_FRAME, SERVE, AROUND], [CALLER, MODEL_FRAME, SERVE]],
    ids=["launched by the target", "launched deeper inside the target"],
)
def test_a_handed_back_route_is_told_by_the_function_under_the_wrapper(tmp_path, frames):
    w = World(tmp_path)
    restack(w, "h04", frames, routes=routed("sgl.model.Model.forward"))
    kept(w.one(DECLINED), "declined")


@pytest.mark.parametrize(
    "routes",
    [
        routed("sgl.model.Model.reduce"),
        routed("sgl.other.Model.forward"),
        routed("sgl.model.Model.forward", function="other"),
        routed("sgl.model.Model.forward", file="aklr/plugins/sglang/hook.py"),
        [],
    ],
    ids=["hooks another function", "another module", "another route", "another file", "not listed"],
)
def test_a_wrapper_over_something_else_is_not_this_route(tmp_path, routes):
    w = World(tmp_path)
    restack(w, "h04", [MODEL_FRAME, SERVE, AROUND], routes=routes)
    refused(w.one(DECLINED), "the hook of this route is not")


def test_only_the_frame_right_under_the_wrapper_is_the_hooked_function(tmp_path):
    w = World(tmp_path)
    restack(w, "h04", [CALLER, MODEL_FRAME, SERVE], routes=routed("sgl.model.Model.reduce"))
    refused(w.one(DECLINED), "the hook of this route is not")


def test_every_covered_item_needs_the_route(tmp_path):
    w = World(tmp_path)
    refused(
        w.one(changed(DECLINED, covers=["h04", "h02"], share=0.4)),
        "the hook of this route is not on the sampled call stacks of h02",
    )


def test_every_covered_item_passes_the_call_site(tmp_path):
    w = World(tmp_path)
    fused = base("fused_elsewhere", ["h02", "h03"], 0.15, call_site=SITE, args=ARGS, fused=ROUTE_AT)
    refused(w.one(fused), "h03 does not pass")


# AKLR's own launches go through its dispatcher


def test_taken_over_needs_the_dispatcher_on_every_launch_stack(tmp_path):
    w = World(tmp_path)
    hooked = changed(TAKEN, covers=["h04"], share=0.3, kernels=["handed_back_mm"])
    path = w.pack / "items/h04.json"
    said = json.loads(path.read_text())
    path.write_text(
        json.dumps(said | {"origin": {"kind": "aiter"}})
    )  # even under a name that could be AKLR's
    refused(w.one(hooked), "did not go through the AKLR dispatcher")
    mixed = json.loads((w.pack / "items/h01.json").read_text())
    mixed["stacks"].append(said["stacks"][0])
    (w.pack / "items/h01.json").write_text(json.dumps(mixed))
    refused(w.one(TAKEN), "1/2 launch stacks")


def test_a_launch_through_the_dispatcher_without_a_plugin_frame_is_taken_over(tmp_path):
    """AITER's selector calls the dispatcher with no route of a plugin on the stack."""
    w = binding(tmp_path)
    path = w.pack / "items/h02.json"
    said = json.loads(path.read_text())
    said["stacks"] = [{"frames": [DISPATCH_FRAME, MODEL_FRAME]}]
    path.write_text(json.dumps(said | {"origin": {"kind": "aklr_schema"}}))
    refused(w.one(MISSING), "went through the AKLR dispatcher")


def test_a_tree_without_aklrs_registry_binds_nothing(tmp_path):
    refused(World(tmp_path).one(MISSING), "no contract registry")


def test_an_item_without_a_stack_proves_no_takeover(tmp_path):
    w = World(tmp_path)
    path = w.pack / "items/h01.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"stacks": []}))
    refused(w.one(changed(TAKEN, call_site=SITE)), "has no launch with a stack")


def test_the_frames_the_pack_lists_apart_are_judged_too(tmp_path):
    outside = {"sglang": [{"rel": "sgl/model.py", "line": 6, "function": "forward"}]}
    refused(World(tmp_path, sampled=outside).one(TAKEN), "did not pass the check of sampled frame lines")


@pytest.mark.parametrize(
    "frames",
    [
        [MODEL_FRAME, SERVE, AROUND],
        [MODEL_FRAME, ROUTE_FRAME, SERVE],
        [CALLER, SERVE, MODEL_FRAME],
        [CALLER, ROUTE_FRAME, MODEL_FRAME],
    ],
    ids=["the call site is hooked", "a route runs it", "hooked inside it", "a route frame inside it"],
)
def test_a_hook_at_or_inside_the_call_site_is_not_a_missing_route(tmp_path, frames):
    w = binding(tmp_path)
    restack(w, "h02", frames)
    refused(w.one(MISSING), "already hangs on call_site or inside it")


def test_the_outermost_pass_of_the_call_site_counts(tmp_path):
    """A function that calls itself: a hook between its two frames is inside the call site."""
    w = binding(tmp_path)
    restack(w, "h02", [MODEL_FRAME, CALLER, SERVE, MODEL_FRAME])
    refused(w.one(MISSING), "already hangs on call_site or inside it")


def test_the_innermost_function_of_the_name_holds_the_line(tmp_path):
    w = World(tmp_path, model="def f():\n    def f():\n        return 1\n\n    return f\n")
    pack = w.opened()
    assert pack.holder({"file": "sgl/model.py", "line": 3, "function": "f"}) == (2, 3)
    assert pack.holder({"file": "sgl/model.py", "line": 5, "function": "f"}) == (1, 5)


def test_the_generic_wrapper_is_not_a_route(tmp_path):
    w = World(tmp_path)
    restack(w, "h04", [MODEL_FRAME, SERVE])
    serve = {"file": "aklr/plugins/sglang/hook.py", "line": 2, "function": "serve"}
    refused(w.one(changed(DECLINED, takeover__route=serve)), "the hook of this route is not")


def test_the_condition_that_declines_is_aklrs(tmp_path):
    w = World(tmp_path)
    refused(
        w.one(changed(DECLINED, declines__file="sgl/model.py", declines__line=3)),
        "not a condition of the AKLR tree",
    )


def test_a_new_contract_is_not_for_what_aklr_runs(tmp_path):
    w = World(tmp_path)
    refused(w.one(changed(NEW, covers=["h01"], share=0.2)), "that is AKLR's kernel")


@pytest.mark.parametrize(
    "at, reason",
    [
        ({"fused__line": 400}, "has no line 400"),
        ({"fused__file": "sgl/model.py", "fused__line": 2}, "does not point into the AKLR tree"),
        ({"fused__route": None}, "which route launches"),
        ({"fused__route__line": 13}, "is not in function route"),
        ({"fused__route__target": "sgl.model.Model.reduce"}, "is not where this route is registered"),
        ({"fused__conditions": []}, "what the route lets through on"),
        ({"fused__conditions": [PASSES | {"passes_when": True}]}, "does not hold or cannot be checked"),
        (
            {"fused__conditions": [PASSES | {"values": {"x.shape[0]": 50, "LIMIT": 8}}]},
            "by the arguments or the source it should be 48",
        ),
        ({"fused__conditions": [PASSES | {"passes_when": "yes"}]}, "has no passes_when"),
    ],
)
def test_a_fused_kernel_the_call_is_not_shown_to_reach_is_turned_back(tmp_path, at, reason):
    kept(registering(tmp_path / "ok").one(FUSED), "fused_elsewhere")
    refused(registering(tmp_path / "bad").one(changed(FUSED, **at)), reason)


def test_a_fused_kernel_on_a_function_the_call_does_not_pass_is_turned_back(tmp_path):
    w = registering(tmp_path, "sgl.model.Model.reduce")
    refused(
        w.one(changed(FUSED, fused__route__target="sgl.model.Model.reduce")),
        "do not pass the function the route of this fused kernel",
    )


def test_a_contract_that_takes_the_call_is_answered_before_a_new_one_is_asked_for(tmp_path):
    kept(World(tmp_path / "none").one(NEW), "new_contract")
    w = taking(tmp_path / "two", "a@1.0", "b@1.0")
    refused(w.one(NEW), "a@1.0 (h02), b@1.0 (h02)")
    refused(w.one(NEW | {"rejected_contracts": {"a@1.0": WHY_NOT}}), "do not count: b@1.0")
    kept(w.one(NEW | {"rejected_contracts": {"a@1.0": WHY_NOT, "b@1.0": WHY_NOT}}), "new_contract")


@pytest.mark.parametrize(
    "why, reason",
    [
        (WHY_NOT | {"why": ""}, "has no why"),
        ({"why": "no"}, "names no file"),
        (WHY_NOT | {"line": 400}, "has no line 400"),
        (WHY_NOT | {"file": "sgl/model.py"}, "does not point into the AKLR tree"),
        ("it is not", "has no why"),
    ],
)
def test_why_a_contract_does_not_count_needs_a_line_of_the_tree(tmp_path, why, reason):
    refused(taking(tmp_path, "a@1.0").one(NEW | {"rejected_contracts": {"a@1.0": why}}), reason)


@pytest.mark.parametrize(
    "kernel, ops, reason",
    [
        (FILL, ["aten::zero_", "aten::fill_"], None),
        (COPY, ["aten::copy_", "aten::clone", "launcher_shapes::run"], None),
        (COPY, ["aten::reshape", "aten::copy_"], None),
        (COPY, ["aten::reshape", "aten::mul"], "do more than move data: aten::mul"),
        ("native_mm", ["aten::copy_"], "no copy or fill"),
        (COPY, ["aten::copy_", "aten::add"], "do more than move data: aten::add"),
        (COPY, ["launcher_shapes::run"], "has no sampled aten operator"),
        (
            "at::native::CatArrayBatchedCopyAlignedK16PerFanout<int>",
            ["aten::cat", "aten::new_zeros"],
            None,
        ),
        ("__amd_rocclr_copyBuffer", [], None),
        ("__amd_rocclr_fillBufferAligned", ["aten::zero_"], None),
        ("__amd_rocclr_copyBuffer", ["aten::matmul"], "do more than move data: aten::matmul"),
        ("my__amd_rocclr_copyBuffer", ["aten::zero_"], "no copy or fill"),
    ],
)
def test_only_a_copy_or_a_fill_is_no_calculation(tmp_path, kernel, ops, reason):
    got = moved(tmp_path, kernel, *ops)
    refused(got, reason) if reason else kept(got, "copy_only")


@pytest.mark.parametrize(
    "moves, dtypes, reason",
    [
        (LINE, ["c10::BFloat16", "c10::BFloat16", "long int"], None),
        (None, ["c10::BFloat16", "c10::BFloat16"], "no copy or fill"),
        (LINE, ["c10::BFloat16", "unsigned char"], None),  # an index or a mask beside it
        (LINE, ["c10::BFloat16", "float"], "more than one format"),
        (LINE, ["long int"], "reads and writes were not sampled"),
        (LINE | {"source": "return x"}, ["float", "float"], "is not the text of that line"),
        (LINE | {"says": " "}, ["float", "float"], "give moves"),
        (
            LINE | {"file": "aklr/plugins/sglang/route.py"},
            ["float", "float"],
            "does not quote the framework's own source",
        ),
    ],
)
def test_an_engines_own_kernel_that_only_carries_is_shown_by_its_source(tmp_path, moves, dtypes, reason):
    got = carried(tmp_path, moves, *dtypes)
    refused(got, reason) if reason else kept(got, "copy_only")


@pytest.mark.parametrize(
    "to, of, moves, reason",
    [
        ("c10::BFloat16", "float", None, "values may change"),
        ("c10::BFloat16", "float", LINE, "to bfloat16: not moving"),
        ("float", "c10::BFloat16", None, None),
        ("long int", "int", None, None),
        ("float", "long int", None, "values may change"),
        ("float", "long int", LINE, None),  # small numbers, by the line that makes them
        ("int", "float", LINE, None),
    ],
)
def test_a_copy_that_may_change_a_value_is_a_calculation(tmp_path, to, of, moves, reason):
    got = carried(tmp_path, moves, to, of, kernel=COPY)
    refused(got, reason) if reason else kept(got, "copy_only")


@pytest.mark.parametrize(
    "said, lacking",
    [
        ({"cost": " "}, ["cost"]),
        ({"risk": None}, ["risk"]),
        ({"numerics": None}, ["numerics"]),
        ({"not_served_because": None}, ["not_served_because"]),
        ({"not_served_because": {"says": "x", "file": "sgl/model.py"}}, ["not_served_because"]),
        (
            {"verdict": "declined", "not_served_because": None},
            None,
        ),  # its reason is the condition that declines
    ],
)
def test_a_question_without_its_cost_risk_or_reason_is_not_handed_out(said, lacking):
    got = check.dispatched_as({"verdict": "route_missing", "plugin_rule": "ok"} | TOLD | said)["dispatch"]
    assert got.get("lacking") == lacking and got["to"] == ("hold" if lacking else "suggest")


@pytest.mark.parametrize(
    "said, holds",
    [
        ({"plugin_rule": "ok"}, []),
        ({"plugin_rule": "replaces_aiter"}, ["replaces_aiter"]),
        ({"plugin_rule": "wraps_one"}, ["replaces_aiter"]),
        ({"plugin_rule": "unclear"}, ["rule_unread"]),
        ({}, ["rule_unread"]),
        ({"plugin_rule": "ok", "numeric_difference": "1e-10 for 1e-30"}, ["numeric_difference"]),
        ({"plugin_rule": "ok", "params_do_not_bind": "no"}, ["does_not_bind"]),
        ({"plugin_rule": "ok", "dispatch": {"to": "hold", "why": "unsure of the order"}}, ["doubted"]),
        ({"plugin_rule": "unclear", "dispatch": {"to": "suggest", "why": "fine"}}, ["rule_unread"]),
    ],
)
def test_an_answer_may_add_a_hold_and_never_lift_one(said, holds):
    got = check.dispatched_as({"verdict": "route_missing"} | TOLD | said)
    assert got["dispatch"]["holds"] == holds and got["dispatch"]["to"] == ("hold" if holds else "suggest")
    assert got["verdict"] == "route_missing"  # a hold says nothing about whether AKLR can take the call


def test_waiting_needs_every_ranks_own_time(tmp_path):
    w = World(tmp_path)
    waiting = base("waiting", ["h03"], 0.05, waiting={"per_rank_us": {"0": 10.0, "1": 20.0}})
    kept(w.one(waiting), "waiting")
    refused(w.one(changed(waiting, waiting__per_rank_us={"0": 10.0, "1": 40.0})), "evidence pack has 20.00")
    refused(
        w.one(changed(waiting, waiting__per_rank_us={"0": 10.0})),
        "card numbers differ from the evidence pack",
    )
    refused(w.one(changed(waiting, covers=["h02"], share=0.1)), "of one card only")


def test_undecided_says_what_is_missing(tmp_path):
    w = World(tmp_path)
    kept(w.one(base("undecided", ["h02"], 0.1, missing="the route's log")), "undecided")
    refused(w.one(base("undecided", ["h02"], 0.1)), "required fields are missing: missing")


def test_a_turned_back_item_is_not_takeable(tmp_path):
    result = binding(tmp_path).run(changed(MISSING, share=0.5))
    assert result["takeable"] == []


# fields of the wrong kind


@pytest.mark.parametrize(
    "answer, reason",
    [
        (changed(DECLINED, args="x, weight"), "args is empty"),
        (changed(DECLINED, args=[{"shape": [48, 7168], "dtype": "bfloat16"}]), "no name or no shape"),
        (changed(DECLINED, declines__source=""), "source is empty"),
        (changed(DECLINED, declines__declines_when="false"), "must be true or false"),
        (changed(TAKEN, kernels="ours_a8w4"), "kernels is empty"),
        (changed(TAKEN, evidence="index.json"), "evidence is empty"),
    ],
)
def test_a_field_of_the_wrong_kind_is_turned_back(tmp_path, answer, reason):
    refused(World(tmp_path).one(answer), reason)


def test_a_condition_that_no_argument_enters_proves_nothing(tmp_path):
    w = World(tmp_path)
    route = tmp_path / "tree/aklr/plugins/sglang/route.py"
    route.write_text(ROUTE + "\nif 1 == 2:\n    pass\n")
    said = DECLINES | {"line": ROUTE.count("\n") + 2, "source": "if 1 == 2:", "values": {}}
    refused(w.one(changed(DECLINED, declines=said)), "values is empty")


def test_a_name_with_two_values_in_the_file_has_none(tmp_path):
    w = World(tmp_path)
    route = tmp_path / "tree/aklr/plugins/sglang/route.py"
    route.write_text(ROUTE + "\nLIMIT = 9\n")
    refused(w.one(DECLINED), "no single literal value")


def test_a_condition_is_never_run_and_stays_small():
    parsed = check.ast.parse("2 ** n", mode="eval").body
    assert check.value_of(parsed, {"n": 5}) == 32
    with pytest.raises(check.Unverified, match="exponent is too large"):
        check.value_of(parsed, {"n": 10**9})
    with pytest.raises(check.Unverified, match="has no value that can be checked"):
        check.value_of(check.ast.parse("__import__('os').system('true')", mode="eval").body, {})


def test_a_parameter_line_with_a_trailing_comma_is_read_as_its_value(tmp_path):
    w = gated(tmp_path)
    said = {"values": {"emit": False}, "declines_when": True}
    kept(w.one(condition("if not (x.ndim == 2 and emit):", **said)), "declined")
    wrong = said | {"values": {"emit": True}}
    refused(w.one(condition("if not (x.ndim == 2 and emit):", **wrong)), "it should be False")


@pytest.mark.parametrize(
    "source, when",
    [("emit=False,", False), ("dense_ok=not emit,", True)],
    ids=["a parameter line", "a keyword argument line"],
)
def test_a_line_of_one_name_and_value_is_a_condition(tmp_path, source, when):
    w = gated(tmp_path)
    kept(w.one(condition(source, values={"emit": False}, declines_when=when)), "declined")
    refused(
        w.one(condition(source, values={"emit": False}, declines_when=not when)),
        "does not make the route give up",
    )


@pytest.mark.parametrize(
    "source, values, shown",
    [
        ("and x.ndim == 2:", {}, "Compare"),
        ("or not emit", {"emit": False}, "UnaryOp"),
        ("x.ndim == 2,", {}, "Compare"),
        ("emit: bool = False,", {}, "Constant"),
    ],
)
def test_a_continuation_or_trailing_comma_is_still_one_expression(source, values, shown):
    assert type(check.condition_of(source, values)).__name__ == shown


def test_a_row_of_values_is_no_condition():
    with pytest.raises(check.Unverified, match="not a condition"):
        check.condition_of("x.ndim, emit", {})


def test_a_part_that_decides_a_chain_is_enough_wherever_it_stands():
    node = check.ast.parse("a and b and c", mode="eval").body
    assert check.value_of(node, {"c": False}) is False
    with pytest.raises(check.Unverified):
        check.value_of(node, {"c": True})
    other = check.ast.parse("a or b", mode="eval").body
    assert check.value_of(other, {"b": True}) is True


def test_the_nearest_scope_names_the_literal():
    text = "N = 1\n\ndef f(x, k=2):\n    g(k=2)\n    return k\n\ndef h(k=3):\n    return N\n"
    said = [check.ast.literal_eval(v) for v in check.literals(text, "k", 5)]
    assert said == [2, 2] and [v.value for v in check.literals(text, "N", 8)] == [1]


def test_a_local_variable_is_worked_out_from_the_args(tmp_path):
    w = gated(tmp_path)
    kept(w.one(derived()), "declined")
    kept(w.one(derived(expr="x.size(0)")), "declined")
    refused(w.one(derived(when=True)), "does not make the route give up")
    refused(w.one(derived(expr="weight.shape[0] // 8", when=True)), "it is 48")


@pytest.mark.parametrize(
    "answer, reason",
    [
        (derived(at="half = n"), "does not assign n"),
        (derived(expr="x.shape[0] + 1"), "can only come from"),
        (derived(expr="y.shape[0]"), "not in args"),
        (derived(expr="x.shape[4]"), "a dimension the argument does not have"),
        (derived(expr="len(x)"), "can only come from"),
        (derived(values={"n": 50}), "derived gives 48"),
        (derived(expr="48"), None),
    ],
    ids=[
        "no such assignment",
        "a sum",
        "not an arg",
        "no such dim",
        "a call",
        "a value beside it",
        "a constant",
    ],
)
def test_a_derived_value_that_does_not_hold_is_turned_back(tmp_path, answer, reason):
    w = gated(tmp_path)
    if reason is None:
        kept(w.one(answer), "declined")  # an integer is a value of its own
    else:
        refused(w.one(answer), reason)


@pytest.mark.parametrize(
    "line, name, value",
    [
        ("b, s, heads, d = q.shape", "heads", 512),
        ("rows, width = x.shape[:2]", "width", 9),
        ("wide = int(q.size(1)) * 2", "wide", 128),
        ("chunks = q.numel() // 64", "chunks", 240 * 512 * 3),
        ("first, second = q.size(0), q.shape[1]", "second", 64),
    ],
)
def test_the_right_hand_side_is_read_from_the_source(line, name, value):
    assert written(line, name) == value


def test_a_right_hand_side_may_use_what_was_assigned_before():
    assert written("out = b * wide", "out", {"b": 3, "wide": 5}) == 15
    assert written("total = b * s", "total") == 240 * 64
    assert written("total = total // 2", "total") == 240 * 32
    with pytest.raises(check.Unverified, match="no readable assignment"):
        written("lost = gone * 2", "lost")
    with pytest.raises(check.Unverified):
        written("odd = len(x)", "odd")


def test_a_right_hand_side_that_cannot_be_followed_is_noted_not_turned_back(tmp_path):
    w = gated(tmp_path)
    got = w.one(derived(at="n = counted(x)"))
    kept(got, "declined")
    assert "cannot be computed from the arguments" in got["derived_unchecked"][0]
    assert "derived_unchecked" not in w.one(derived())


@pytest.mark.parametrize(
    "answer, reason",
    [
        (derived(expr="x.dtype * 2"), "does not evaluate to an integer"),
        (derived(expr="x.shape[0] // 0"), "does not evaluate to an integer"),
        (derived(expr="x.size()"), "only knows size"),
        (derived(expr="x.dim(1)"), "only knows size"),
        (condition("if not 17 <= n <= 64:", derived=["n"], declines_when=False), "must be written as"),
        (
            condition("if not 17 <= n <= 64:", derived={"n": "x.shape[0]"}, declines_when=False),
            "needs expr and line",
        ),
        (
            condition("if not 17 <= n <= 64:", derived={"n": {"expr": "1"}}, declines_when=False),
            "needs expr and line",
        ),
    ],
    ids=[
        "a dtype times",
        "divided by zero",
        "size of nothing",
        "dim of one",
        "a list",
        "a bare string",
        "no line",
    ],
)
def test_a_derived_entry_of_another_form_is_turned_back(tmp_path, answer, reason):
    refused(gated(tmp_path).one(answer), reason)


@pytest.mark.parametrize(
    "line, name, reason",
    [
        ("u, v = counted(x)", "u", "not a shape"),
        ("c, d = other.shape", "c", "not that of a tensor in args"),
        ("e, f = q.shape", "e", "differs from the number of dimensions"),
    ],
    ids=["a call unpacked", "another tensor", "another rank"],
)
def test_an_unpacking_that_cannot_be_read_says_why(line, name, reason):
    with pytest.raises(check.Unverified, match=reason):
        written(line, name)


def test_a_name_is_read_from_the_assignment_above_the_cited_one(tmp_path):
    said = {
        name: {"expr": "x.shape[0]", "line": line_of(at)}
        for name, at in (("n", "n = x.shape[0]"), ("k", "k = m * 1"))
    }
    got = gated(tmp_path).one(condition("if not 17 <= n <= 64:", derived=said, declines_when=False))
    kept(got, "declined")
    assert "derived_unchecked" not in got


@pytest.mark.parametrize(
    "at, more",
    [
        (AS_WORDS, {"dtype": "int32"}),
        (AS_WORDS, {"dtype": "torch.int32"}),
        ("d = x.to(device).view(dtype=torch.int32).flatten(0, 1)", {"dtype": "int32"}),
        ("f = x.view(torch.uint8).view(torch.int32).flatten(0, 1)", {"dtype": "int32"}),
        ("g = x.view(torch.int32).flatten(0, 1), other.view(torch.uint8)", {"dtype": "int32"}),
        ("i = x.view(torch.int32).flatten(0, 1) + other.float()", {"dtype": "int32"}),
    ],
    ids=[
        "stated",
        "with torch.",
        "a device move",
        "the last view counts",
        "one of two",
        "another tensor converts",
    ],
)
def test_a_view_of_the_same_bytes_is_taken_by_its_bytes(tmp_path, at, more):
    assert reshaped(tmp_path, at, **more) == ([48, 3584], "int32", None)


def test_the_dtype_is_read_from_the_line_and_noted(tmp_path):
    view, new, note = reshaped(tmp_path, AS_WORDS)
    assert (view, new) == ([48, 3584], "int32") and "int32" in note
    # the arg already named as int32, as a sample of the kernel's own arguments shows it
    assert reshaped(tmp_path / "after", AS_WORDS, shape=(2, 24, 3584), was="int32")[:2] == (
        [48, 3584],
        "int32",
    )


def test_a_view_alone_gives_only_the_shape_of_its_bytes(tmp_path):
    at = "e = x.view(torch.int32)"
    assert reshaped(tmp_path, at, view=(2, 24, 3584), dtype="int32") == ([2, 24, 3584], "int32", None)
    with pytest.raises(check.Unverified, match="only changes the dtype"):
        reshaped(tmp_path / "other", at, dtype="int32")
    with pytest.raises(check.Unverified, match="is a view that changes the dtype"):
        reshaped(tmp_path / "unsaid", at, view=(2, 24, 3584))


@pytest.mark.parametrize(
    "at, more, reason",
    [
        (AS_WORDS, {"dtype": "int32", "view": (48, 7168)}, "differ in total bytes"),
        (AS_WORDS, {"view": (48, 7168)}, "differ in total bytes"),
        (AS_WORDS, {"dtype": "uint8", "view": (48, 14336)}, "no bitwise view as uint8"),
        ("return x.view(-1, x.shape[-1])", {"dtype": "int32"}, "no bitwise view as int32"),
        ("c = x.to(torch.int32).flatten(0, 1)", {"dtype": "int32"}, "no bitwise view as int32"),
        ("b = x.float().view(torch.int32).flatten(0, 1)", {"dtype": "int32"}, "numeric conversion"),
        ("h = x.view(torch.int32).to(torch.float32).flatten(0, 1)", {}, "numeric conversion"),
        (
            "g = x.view(torch.int32).flatten(0, 1), other.view(torch.uint8)",
            {},
            "is a view that changes the dtype",
        ),
        (AS_WORDS, {"dtype": "int32", "was": "float4"}, "width of an element"),
        (
            "j = x.view(torch.int32).to(dtype=torch.float32).flatten(0, 1)",
            {"dtype": "int32"},
            "numeric conversion",
        ),
    ],
    ids=[
        "bytes differ",
        "bytes differ, dtype unsaid",
        "another dtype",
        "no dtype view there",
        "a conversion, not a view",
        "converted first",
        "converted after",
        "two dtypes unsaid",
        "unknown width",
        "converted by keyword",
    ],
)
def test_a_view_of_other_bytes_is_turned_back(tmp_path, at, more, reason):
    with pytest.raises(check.Unverified, match=reason):
        reshaped(tmp_path, at, **more)


def test_ready_stays_when_a_point_is_measured_and_passing(tmp_path, monkeypatch):
    points(monkeypatch, "no_workload", "usable")
    got = binding(tmp_path).one(ready())
    assert got["after_wiring"] == "ready" and "after_wiring_note" not in got


def test_a_declined_route_without_params_is_not_shown_ready(tmp_path):
    got = World(tmp_path).one(changed(DECLINED, after_wiring="ready"))
    kept(got, "declined")
    assert got["after_wiring"] == "needs_points" and "params" in got["after_wiring_note"]


def test_measured_schemas_stand_in_for_the_committed_ones(tmp_path):
    kept_as, measured = tmp_path / "aklr/ops", tmp_path / "measured/schemas/aklr/ops"
    kept_as.mkdir(parents=True)
    measured.mkdir(parents=True)
    for name in ("both", "committed"):
        (kept_as / f"{name}.json").write_text("committed")
    for name in ("both", "gone"):  # a measurement of a schema that is no longer there adds none
        (measured / f"{name}.json").write_text("measured")
    served = check.as_served(tmp_path)
    assert {p.name: p.read_text() for p in (served / "aklr/ops").iterdir()} == {
        "both.json": "measured",
        "committed.json": "committed",
    }
    assert (kept_as / "both.json").read_text() == "committed"


def test_a_tree_without_measurements_is_served_as_it_is(tmp_path):
    (tmp_path / "aklr").mkdir()
    assert check.as_served(tmp_path) == tmp_path.resolve()


def test_a_value_the_sample_does_not_show_counts_only_when_it_changes_the_key():
    held = codec_contract(lambda call: call.get("codec") or "int6")
    open_, others = check.variants(held, {}, "int6", {})
    assert open_ == {"codec": "int6"} and others == [({"codec": "int6"}, "int6"), ({"codec": "bf16"}, "bf16")]
    assert check.variants(held, {"codec": "bf16"}, "bf16", {"codec": "bf16"}) == ({}, [({}, "bf16")])
    assert check.variants(codec_contract(lambda call: "same"), {}, "same", {})[0] == {}

    def refuses(call):
        if call.get("codec"):
            raise ValueError("not this one")
        return "same"

    assert check.variants(codec_contract(refuses), {}, "same", {})[0] == {}


def test_ready_holds_when_every_value_the_sample_does_not_show_is_usable(tmp_path, monkeypatch):
    got = wired(tmp_path, monkeypatch, [("int6", "usable"), ("bf16", "usable")])
    assert got["after_wiring"] == "ready"


def test_ready_does_not_pick_the_usable_value(tmp_path, monkeypatch):
    got = wired(tmp_path, monkeypatch, [("int6", "usable"), ("bf16", "not_measured")])
    assert got["after_wiring"] == "needs_points"
    assert "codec (default int6)" in got["after_wiring_note"] and "codec=bf16" in got["after_wiring_note"]


@pytest.mark.parametrize(
    "said, ready",
    [
        ({"value": 8, "file": "aklr/plugins/sglang/route.py", "at": "LIMIT = 8"}, True),
        ({"value": 9, "file": "aklr/plugins/sglang/route.py", "at": "LIMIT = 8"}, False),
        ({"value": "8", "file": "aklr/plugins/sglang/route.py", "at": "LIMIT = 8"}, False),
        ({"value": 8, "file": "aklr/plugins/sglang/route.py", "at": None}, False),
        ({"value": 8, "file": "no/such.py", "at": "LIMIT = 8"}, False),
    ],
    ids=["the line passes it", "another value", "a string, not the number", "no line", "no such file"],
)
def test_a_value_is_settled_only_by_the_line_that_writes_it(tmp_path, monkeypatch, said, ready):
    at = said["at"]
    if at:
        [number] = [n for n, t in enumerate(ROUTE.splitlines(), 1) if t.strip() == at]
        said = said | {"at": number}
    got = wired(tmp_path, monkeypatch, [("int6", "usable"), ("bf16", "not_measured")], codec=said)
    assert got["after_wiring"] == ("ready" if ready else "needs_points"), got.get("after_wiring_note")


@pytest.mark.parametrize(
    "at", ["External id 7", "correlation 5", "correlation: 5, 6", "ts 3; External id 7", 7]
)
def test_args_are_read_off_the_event_of_the_covered_items_own_launch(tmp_path, at):
    kept(traced(tmp_path, at), "new_contract")


@pytest.mark.parametrize(
    "at, kernels, reason",
    [
        ("External id 8", ("native_mm",), "not launches of the covered items"),
        ("correlation 90", ("native_mm",), "not launches of the covered items"),
        ("External id 7", ("another_kernel",), "not launches of the covered items"),
        ("External id 7", ("native_mm", "another_kernel"), "not launches of the covered items"),
        ("External id 7", (), "not launches of the covered items"),
        ("External id 99", ("native_mm",), "no sampled argument is a tensor"),
        ("row 7", ("native_mm",), "no sampled argument is a tensor"),
    ],
    ids=[
        "another kernel's event",
        "by its launch",
        "not this item",
        "a span over two",
        "no launch",
        "no event",
        "row",
    ],
)
def test_an_event_of_another_launch_proves_no_shape(tmp_path, at, kernels, reason):
    refused(traced(tmp_path, at, kernels), reason)


@pytest.mark.parametrize("at", ["External id 1", "External id 2", "correlation 5=1", "correlation 5=2"])
def test_the_op_around_an_own_launch_and_its_mark_both_prove_shapes(tmp_path, at):
    kept(nested(tmp_path, at), "new_contract")


@pytest.mark.parametrize(
    "at",
    [
        "External id 3",
        "External id 4",
        "External id 5",
        "External id 6",
        "External id 7",
        "External id 8",
        "correlation 6=2",
        "correlation 5=4",
    ],
    ids=[
        "another's op",
        "another's mark",
        "a mark whose next launch is another kernel's",
        "an outer op that is not the innermost",
        "not a mark",
        "a mark of another name before the own launch",
        "another's correlation",
        "another's mark by an own correlation",
    ],
)
def test_the_same_shape_elsewhere_does_not_stand_in(tmp_path, at):
    refused(nested(tmp_path, at), "no sampled argument is a tensor")


def one_call(
    tmp_path, calls=(("sgl/model.py", 2, "forward", 0, 100),), launched=10, router=None, evidence="7"
):
    """A launch of the item's kernel at ``launched``, and a router's op with its own launch of another kernel, under the
    sampled Python calls ``calls``. ``router``: (dims, whether it launches) of each op of the router's name."""
    w = World(tmp_path)
    lane = {"pid": 1, "tid": 1}
    events = [
        {"cat": "python_function", "name": f"/srv/{file}({line}): {name}", "ts": ts, "dur": dur}
        for file, line, name, ts, dur in calls
    ]
    events.append({"cat": "cuda_runtime", "ts": launched, "args": {"correlation": 5}})
    events.append({"cat": "kernel", "name": "native_mm", "args": {"correlation": 5}})
    for n, (dims, launches) in enumerate(router or [([9, 9], True)]):
        ts = 20 + 20 * n
        args = {"External id": str(7 + n), "Input Dims": [dims], "Input type": ["c10::BFloat16"]}
        events.append({"cat": "cpu_op", "name": "routed::topk", "ts": ts, "dur": 10, "args": args})
        if launches:
            events.append({"cat": "cuda_runtime", "ts": ts + 5, "args": {"correlation": 20 + n}})
            events.append({"cat": "kernel", "name": "topk", "args": {"correlation": 20 + n}})
    for event in events:
        event |= lane
    (w.pack / "t.json").write_text(json.dumps({"traceEvents": events}))
    index = json.loads((w.pack / "index.json").read_text())
    index["inputs"]["traces"] = [{"path": str(w.pack / "t.json")}]
    (w.pack / "index.json").write_text(json.dumps(index))
    fused = base("new_contract", ["h02"], 0.1, call_site=SITE, missing="searched")
    args = [{"name": "x", "shape": [9, 9], "dtype": "bfloat16"}]
    said = [{"file": "t.json", "at": f"External id {evidence}", "says": "the router's op"}]
    return w.one(fused | {"args": args, "evidence": said})


def test_an_op_of_the_same_call_as_a_covered_launch_proves_its_shapes(tmp_path):
    item = one_call(tmp_path)
    kept(item, "new_contract")
    assert any("routed::topk is read as launched in one call of" in note for note in item["view_notes"])


def test_launches_of_one_name_that_agree_in_the_call_are_read(tmp_path):
    kept(one_call(tmp_path, router=[([9, 9], True), ([9, 9], True)]), "new_contract")


@pytest.mark.parametrize(
    "made",
    [
        # another call of the same function: the covered launch is in the first, the op in the second
        {"calls": (("sgl/model.py", 2, "forward", 0, 15), ("sgl/model.py", 2, "forward", 16, 80))},
        # the function running around the two is another one
        {"calls": (("sgl/model.py", 10, "forward", 0, 100),)},
        {"calls": (("sgl/model.py", 5, "reduce", 0, 100),)},
        {"calls": (("other/model.py", 2, "forward", 0, 100),)},
        # the covered launch is outside the call
        {"calls": (("sgl/model.py", 2, "forward", 15, 80),)},
        {"calls": ()},
        # an op that launches nothing is not read so
        {"router": [([9, 9], False)]},
    ],
    ids=[
        "another call",
        "another function of the name",
        "another function",
        "another file",
        "no covered launch",
        "no sampled calls",
        "no launch",
    ],
)
def test_an_op_outside_the_call_of_a_covered_launch_proves_nothing(tmp_path, made):
    refused(one_call(tmp_path, **made), "no sampled argument is a tensor")


def test_two_launches_of_a_name_that_disagree_in_the_call_prove_nothing(tmp_path):
    item = one_call(tmp_path, router=[([9, 9], True), ([5, 9], True)])
    refused(item, "input 0 of routed::topk is [5, 9] bfloat16 and [9, 9] bfloat16 in one call of")
    assert any(note.endswith("not taken") for note in item["view_notes"])


def test_a_trace_the_pack_does_not_list_is_not_read(tmp_path):
    refused(traced(tmp_path, "External id 7", name="index.json"), "no sampled argument is a tensor")


def test_the_command_writes_the_checked_file(tmp_path, capsys):
    w = World(tmp_path)
    (tmp_path / "answers.json").write_text(
        json.dumps({"items": [TAKEN, changed(TAKEN, id="A2", covers=["h02"])]})
    )
    out = tmp_path / "checked.json"
    assert (
        check.main(
            [
                "--pack",
                str(w.pack),
                "--tree",
                str(w.tree),
                "--answers",
                str(tmp_path / "answers.json"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    result = json.loads(out.read_text())
    assert [i["verdict"] for i in result["items"]] == ["taken_over", "undecided"]
    assert result["not_answered"] == ["h03", "h04"] and len(result["answers_sha256"]) == 64
    shown = capsys.readouterr().out
    assert "sent back A2" in shown and "takeable entries: 0" in shown


def test_the_packs_own_points_are_read_by_the_value_that_is_passed(tmp_path, monkeypatch):
    asked = [
        {"not_in_sample": {"codec": {"value": value}}, "point": {"status": status}}
        for value, status in (("8", "usable"), ("9", "not_measured"))
    ]
    every = [("int6", "usable"), ("bf16", "usable")]
    got = wired(tmp_path / "open", monkeypatch, every, asked=asked)
    assert got["after_wiring"] == "needs_points" and "codec=9" in got["after_wiring_note"]
    [line] = [n for n, t in enumerate(ROUTE.splitlines(), 1) if t.strip() == "LIMIT = 8"]
    said = {"value": 8, "file": "aklr/plugins/sglang/route.py", "at": line}
    got = wired(tmp_path / "said", monkeypatch, every, asked=asked, codec=said)
    assert got["after_wiring"] == "ready", got.get("after_wiring_note")
    # the settled value's points alone count: a usable point of another value does not stand in
    other = [
        {"not_in_sample": {"codec": {"value": value}}, "point": {"status": status}}
        for value, status in (("8", "not_measured"), ("9", "usable"))
    ]
    got = wired(tmp_path / "other", monkeypatch, every, asked=other, codec=said)
    assert got["after_wiring"] == "needs_points", got


def test_only_a_transposed_view_has_a_matrix_behind_it(tmp_path):
    pack, answer = matrices(tmp_path, b="weight", trans_b=True)
    check.args_as_sampled(pack, answer)  # the weight, behind the sampled weight.T
    turned = {"name": "a.T", "shape": [5120, 48], "dtype": "bfloat16"}  # ``a`` was sampled row-major
    with pytest.raises(check.Unverified, match="no sampled argument is a tensor"):
        check.args_as_sampled(pack, answer | {"args": [*answer["args"], turned]})


@pytest.mark.parametrize(
    "function, at, rule",
    [
        ("only", "return thing(x)", "wraps_one"),
        ("Layer.forward", "return thing(x)", "wraps_one"),
        ("more", "return thing(x) + x.sum()", "ok"),
        ("twice", "return other(thing(x))", "ok"),
    ],
)
def test_the_rule_is_read_from_the_function_a_route_would_sit_on(tmp_path, function, at, rule):
    got, basis = plugged(tmp_path, function, at)
    assert got == rule and f"sgl.model.{function}" in basis, basis


@pytest.mark.parametrize(
    "target, rule",
    [
        (["aiter.ops.thing"], "replaces_aiter"),
        ("aiter.ops.thing", "replaces_aiter"),
        (["sgl.model.more"], "ok"),
        (["sgl.model.more", "sgl.model.only"], "wraps_one"),
        (["sglang.gone.nothing"], "unclear"),
    ],
)
def test_the_claimed_route_is_judged_on_the_target_the_pack_lists(tmp_path, target, rule):
    w = World(tmp_path, model=PLUGGED)
    path = w.pack / "items/h02.json"
    routes = [{"file": ROUTE_AT["file"], "function": "route", "target": target}]
    path.write_text(json.dumps(json.loads(path.read_text()) | {"routes": routes}))
    answer = changed(DECLINED, covers=["h02"])
    got = check.ruled(w.opened(), answer)
    assert got["plugin_rule"] == rule and got["plugin_rule_basis"], got


def test_a_call_site_that_cannot_be_read_is_not_shown_to_keep_the_rule(tmp_path):
    w = World(tmp_path)
    answer = changed(MISSING, call_site__file="no/such.py")
    assert check.ruled(w.opened(), answer)["plugin_rule"] == "unclear"


def test_the_sampled_stride_is_carried_through_the_view():
    strides, note = strided(None)
    assert strides == [149760, 584, 584, 1] and "with the sampled stride" in note


@pytest.mark.parametrize(
    "stated", [[149760, 584, 584, 1], [149760, 584, 7, 1]], ids=["as derived", "dim of one"]
)
def test_a_stride_the_sample_gives_is_taken(stated):
    assert strided(stated) == ([149760, 584, 584, 1], None)


@pytest.mark.parametrize(
    "stated, more, reason",
    [
        ([149504, 584, 584, 1], {}, "does not match the sample"),  # as if the pages were not apart
        ([149760, 1168, 584, 1], {}, "spans more than the original tensor"),
        ([299520, 584, 584, 1], {}, "spans more than the original tensor"),
        ([149760, 584, 1], {}, "as many"),
        ([149760, 584, 584, 1], {"records": []}, "cannot be checked"),
        ([584, 1], {"view": (215040, 584)}, "does not match the sample.*cannot become this view"),
    ],
)
def test_a_stride_out_of_thin_air_is_turned_back(stated, more, reason):
    with pytest.raises(check.Unverified, match=reason):
        strided(stated, **more)


def test_a_view_that_needs_a_copy_is_asked_contiguous_and_said_so():
    strides, note = strided(None, view=(215040, 584))
    assert strides is None and "a copy would be needed" in note


def test_a_contiguous_tensor_says_nothing():
    assert strided(None, records=[[149504, 584, 1]]) == ([149504, 584, 584, 1], None)
    assert strided(None, records=[]) == (None, None)


@pytest.mark.parametrize(
    "stride, new, got",
    [
        ([149760, 584, 1], "bfloat16", ([840, 256, 292], [74880, 292, 1])),
        ([149760, 584, 1], "uint8", ([840, 256, 584], [149760, 584, 1])),
        ([149761, 584, 1], "bfloat16", None),  # a page that starts at an odd byte
        ([149760, 584, 2], "bfloat16", None),
    ],
)
def test_a_dtype_view_counts_the_strides_in_the_new_elements(stride, new, got):
    assert check.read_as([840, 256, 584], stride, "uint8", new) == got


@pytest.mark.parametrize(
    "said, reason",
    [
        ({"index": 1, "shape": [7, 7]}, None),
        ({"index": 2, "shape": [7, 7]}, "have no index 2"),
        ({"index": 1, "shape": [48, 5120]}, "has shape \\[7, 7\\]"),
        ({"index": 0, "shape": [48, 5120]}, None),
    ],
    ids=["a member", "no such index", "another shape", "the first member"],
)
def test_a_tensor_of_a_list_is_named_by_its_index(tmp_path, said, reason):
    pack, answer = matrices(tmp_path, b="weight", trans_b=True)
    sampled = pack.items["h02"]["native_args"][0]["args"]
    sampled.append(
        {"shape": [[48, 5120], [7, 7]], "dtype": ["BFloat16", "BFloat16"], "stride": [[5120, 1], [7, 1]]}
    )
    sampled += [{"shape": [None], "dtype": None}, {"shape": [[], None], "dtype": "short int", "stride": None}]
    answer = answer | {"args": [*answer["args"], {"name": "one", "dtype": "bfloat16"} | said]}
    if reason is None:
        check.args_as_sampled(pack, answer)
    else:
        with pytest.raises(check.Unverified, match=reason):
            check.args_as_sampled(pack, answer)


def test_a_wired_route_that_lacks_a_kernel_holds(tmp_path, monkeypatch):
    kept(attached(tmp_path, monkeypatch).one(WIRED), "points_missing")


@pytest.mark.parametrize(
    "answer, route, reason",
    [
        (changed(WIRED, takeover__route=None), HANGS, "takeover.route names no file"),
        (
            WIRED,
            HANGS | {"target": ["sgl.model.Model.reduce"]},
            "does not hang on the function of call_site",
        ),  # a hook around the call
        (WIRED, None, "does not hang on the function of call_site"),
    ],
)
def test_a_hook_around_the_call_does_not_make_it_wired(tmp_path, monkeypatch, answer, route, reason):
    refused(attached(tmp_path, monkeypatch, route=route).one(answer), reason)


def test_only_an_op_a_provider_of_ours_serves_is_hooked_under_aiters_own_wrapper():
    stack = {
        "frames": [MODEL_FRAME, OPENING, frame("aiter/plugin/__init__.py", 2, "routed", "aiter"), CALLER]
    }
    assert check.hooked(stack) == []
    assert check.hooked(stack, ["sgl.model.Model.reduce"]) == []
    assert check.hooked(stack, ["sgl.model.Model.forward"]) == [(0, MODEL_FRAME)]


def test_every_recorded_call_of_what_an_answer_covers_is_bound(monkeypatch):
    whole = split(monkeypatch, {"h1": [call_of(10, (48, 7168))], "h2": [call_of(5, (8, 7168))]})
    assert whole == [NORMAL]
    kept_, left = split(monkeypatch, {"h1": [call_of(10, (48, 7168))], "h2": [call_of(5, (48, 7168), None)]})
    assert (kept_["covers"], kept_["share"], kept_["verdict"]) == (["h1"], 0.2, "route_missing")
    assert (left["covers"], left["share"], left["verdict"]) == (["h2"], 0.1, "undecided")
    assert (
        "takes none of the calls of h2" in left["rejected_because"][0]
        and left["claimed_verdict"] == "route_missing"
    )


def test_an_item_whose_calls_are_taken_in_part_counts_for_that_part(monkeypatch):
    calls = [call_of(30, (48, 7168)), call_of(10, (4096, 7168)), call_of(99, (4096, 7168), op="aten::add")]
    (one,) = split(monkeypatch, {"h1": calls, "h2": [call_of(5, (48, 7168))]})
    rows = 30 * (48 + 4096) / (30 * (48 + 4096) + 10 * (4096 + 4096))
    assert one["taken"] == {"h1": round(min(0.75, rows), 4)} and one["covers"] == ["h1", "h2"]


@pytest.mark.parametrize(
    "params",
    [{"a": {"arg": "x", "view": "x.view(-1, 7168)"}, "b": "w"}, {"a": "x", "b": "w", "rows": 48}],
    ids=["a view", "a size written out"],
)
def test_a_way_of_passing_that_is_written_for_one_size_is_not_asked_of_another(monkeypatch, params):
    asked = NORMAL | {"takeover": {"contract": CONTRACT, "params": params}}
    items = {"h1": [call_of(10, (48, 7168)), call_of(7, (4096, 7168))], "h2": [call_of(5, (48, 7168))]}
    (one,) = split(monkeypatch, items, asked)
    assert "7 other calls" in one["calls_not_asked"] or "22 other calls" in one["calls_not_asked"]
    assert one["covers"] == ["h1", "h2"] and "taken" not in one


def test_a_number_written_out_matters_only_where_that_size_changes(monkeypatch):
    params = {"a": "x", "b": "w", "hidden": 7168}
    items = {"h1": [call_of(10, (48, 7168)), call_of(90, (4096, 7168))], "h2": [call_of(5, (48, 7168))]}
    (one,) = split(monkeypatch, items, NORMAL | {"takeover": {"contract": CONTRACT, "params": params}})
    assert one["taken"]["h1"] <= 0.1 and "calls_not_asked" not in one
    items["h1"][1] = call_of(90, (48, 4096))
    (one,) = split(monkeypatch, items, NORMAL | {"takeover": {"contract": CONTRACT, "params": params}})
    assert "90 other calls" in one["calls_not_asked"]


def test_calls_that_were_not_bound_are_said(monkeypatch):
    """Recorded under another operator's name, with no record of all the tensors, or with two tensors alike."""
    elsewhere = [call_of(10, (48, 7168)), call_of(640, (4096, 7168), op="aiter::gemm")]
    (one,) = split(monkeypatch, {"h1": elsewhere, "h2": [call_of(5, (48, 7168))]})
    assert "623 other calls" in one["calls_not_asked"] and one["covers"] == ["h1", "h2"]
    (one,) = split(
        monkeypatch, {"h1": [call_of(10, (48, 7168))], "h2": [call_of(5, (48, 7168), op="aten::add")]}
    )
    assert "no call of h2 was checked with these arguments" in one["calls_not_asked"]
    twins = NORMAL | {"args": [NORMAL["args"][0], {"name": "w", "shape": [48, 7168], "dtype": "bfloat16"}]}
    alike = [call_of(10, (48, 7168), (48, 7168)), call_of(7, (4096, 7168), (48, 7168))]
    (one,) = split(monkeypatch, {"h1": alike, "h2": [call_of(5, (48, 7168), (48, 7168))]}, twins)
    assert "7 other calls" in one["calls_not_asked"] and one["covers"] == ["h1", "h2"]


def test_a_copy_inside_a_question_for_a_new_contract_keeps_a_verdict_of_its_own():
    product = {"kernels": [{"name": "attention_kernel"}], "native_args": [{"op": "aten::mm", "args": []}]}
    main, apart = parted(product, mover())
    assert (main["verdict"], main["covers"], main["share"]) == ("new_contract", ["h1"], 0.2)
    assert main["could_absorb"] == ["h2"] and apart["claimed_verdict"] == "new_contract"
    assert (apart["verdict"], apart["covers"], apart["share"]) == ("copy_only", ["h2"], 0.1)
    main, apart = parted(
        product, mover(dtypes=("float", "c10::BFloat16"))
    )  # bf16 into fp32 keeps every value
    assert apart["covers"] == ["h2"]
    (only,) = parted(mover(), mover())
    assert (only["id"], only["verdict"], only["covers"]) == ("Q", "copy_only", ["h1", "h2"])
    assert "missing" not in only and only["why"] != FUSED_STEP["why"]


@pytest.mark.parametrize(
    "name, taken_out",
    [
        ("at::native::(anon)::CatArrayBatchedCopy<at::native::(anon)::OpaqueType<2u>, 128, 64>", True),
        ("__amd_rocclr_copyBuffer", True),
        ("at::native::(anon)::CatArrayBatchedCopy<float, 128, 64>", False),
    ],
)
def test_a_kernel_that_copies_bytes_has_no_format_to_change(name, taken_out):
    product = {"kernels": [{"name": "attention_kernel"}], "native_args": [{"op": "aten::mm", "args": []}]}
    got = parted(product, mover("aten::cat") | {"kernels": [{"name": name}]})
    assert [one["verdict"] for one in got] == ["new_contract"] + ["copy_only"] * taken_out


@pytest.mark.parametrize(
    "second",
    [
        mover("aten::copy_", "aten::mul"),
        mover(dtypes=("c10::BFloat16", "float")),
        mover(dtypes=("int", "float")),
        mover(dtypes=("c10::BFloat16",)),
        mover("aten::to"),
    ],
    ids=["it computes too", "rounds", "to an integer", "one side unknown", "no copy recorded"],
)
def test_what_may_change_the_values_stays_in_the_question(second):
    product = {"kernels": [{"name": "attention_kernel"}], "native_args": [{"op": "aten::mm", "args": []}]}
    assert parted(product, second) == [FUSED_STEP]


def test_a_contract_that_could_not_be_asked_refuses_nothing(monkeypatch):
    items = {"h1": [call_of(10, (48, 7168))], "h2": [call_of(5, (8, 7168))]}
    split(monkeypatch, items)

    def broken(*_, **__):
        raise check.Unverified("no registry")

    monkeypatch.setattr(check, "bound", broken)
    pack = SimpleNamespace(
        items={i: {"native_args": c} for i, c in items.items()}, shares={"h1": 0.2, "h2": 0.1}
    )
    (one,) = check.only_what_is_taken(pack, dict(NORMAL))
    assert one["covers"] == ["h1", "h2"] and one["verdict"] == "route_missing"


def test_what_is_taken_in_part_lowers_what_the_question_reaches(monkeypatch):
    monkeypatch.setattr(merge.check, "reached", lambda pack, m: {i: 0.5 for i in m["covers"]})
    assert merge.reached(None, [NORMAL | {"taken": {"h1": 0.6}}]) == {"h1": 0.3, "h2": 0.5}


def test_an_attribute_the_route_read_is_taken_from_the_record(tmp_path):
    kept(judged(tmp_path, record()), "declined")


@pytest.mark.parametrize(
    "routes, why",
    [
        ([record(False)], "written as {'config.fast': True}, recorded as {'config.fast': False}"),
        ([], "none of the calls in which this place asked this route"),
        (
            [record(caller="sgl/model.py:6 Model.reduce")],
            "none of the calls in which this place asked this route",
        ),
        (
            [record(args=[{"name": "x", "shape": [8, 7168], "dtype": "bfloat16"}])],
            "has none of the calls",
        ),
        ([record(args=[])], "has none of the calls"),
        ([record(calls={"window": 0, "capture": 0, "all": 52})], "has none of the calls"),
        ([record(), record(False)], "had 40 calls in which this condition"),
        ([record(reads=[])], "this condition never read it"),
        ([record({"enum": "Act.SILU"})], "not substituted into a condition yet"),
        (
            [record(returned=[{"kind": "served", "calls": CALLS}])],
            "took the call at this place and did not hand it back",
        ),
        (
            [record(returned=[{"kind": "answered", "calls": CALLS}])],
            "took the call at this place and did not hand it back",
        ),
    ],
)
def test_a_record_that_does_not_settle_the_condition(tmp_path, routes, why):
    refused(judged(tmp_path, *routes), why)


def test_groups_that_differ_are_each_put_into_the_condition(tmp_path):
    """The same call with other attributes is a group of its own: declined is only what every group's values decline."""
    kept(judged(tmp_path, record(True), record(1)), "declined")
    (tmp_path / "again").mkdir()
    mixed = record(True)
    values = mixed["groups"][0]["reads"][0]["values"]
    mixed["groups"][0]["reads"][0]["values"] = [*values, {"value": False, "calls": CALLS}]
    refused(judged(tmp_path / "again", mixed), "its value differs between the calls")


def test_a_value_that_was_not_taken_down_stays_open(tmp_path):
    said = record()
    said["groups"][0]["reads"][0] |= {
        "values": [],
        "missing": "property, not read by the route",
    }
    refused(judged(tmp_path, said), "its value was not recorded (property, not read by the route)")
    (tmp_path / "again").mkdir()
    refused(
        judged(tmp_path / "again", record(), recorded=False), "no record of the attributes the route read"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"caller": "sgl/model.py:12 Outer.forward"},  # its code name is `forward` too
        {"caller": "sgl/model.py Model.forward"},
        {"args": [WEIGHT, {"name": "hidden", "shape": [1024, 7168], "dtype": "bfloat16"}]},
        {"args": [{"name": "x", "shape": [48, 7168], "dtype": "float8_e4m3fn"}]},
    ],
    ids=["a namesake's call", "no line", "only the weight is the same", "another dtype"],
)
def test_the_values_of_another_call_do_not_settle_this_one(tmp_path, changes):
    refused(judged(tmp_path, record(**changes)), "none of the calls in which this place asked this route")


def test_calls_over_the_records_limit_leave_the_condition_open(tmp_path):
    refused(judged(tmp_path, record() | {"truncated": CALLS}), "past the group limit")
    (tmp_path / "again").mkdir()
    before = {"window": 0, "capture": 0, "all": 500}
    kept(judged(tmp_path / "again", record() | {"truncated": before}), "declined")


def test_a_served_call_is_not_declined_by_a_condition_on_its_shape_alone(tmp_path):
    """The group read nothing on the cited line: the route it asked is the one the answer names."""
    served = record(reads=[], returned=[{"kind": "served", "calls": CALLS}])
    refused(judged(tmp_path, served, answer=DECLINED), "took the call at this place and did not hand it back")
    (tmp_path / "again").mkdir()
    kept(judged(tmp_path / "again", record(reads=[]), answer=DECLINED), "declined")


def test_another_call_of_the_same_route_does_not_disturb(tmp_path):
    other = record(False, args=[{"name": "x", "shape": [8, 7168], "dtype": "bfloat16"}])
    kept(judged(tmp_path, record(), other), "declined")


def test_the_line_the_route_returned_from_settles_a_condition_without_its_values(tmp_path):
    kept(judged(tmp_path, ended(f"{ROUTE_FILE}:9")), "declined")


@pytest.mark.parametrize(
    "routes, why",
    [
        ([ended(f"{ROUTE_FILE}:6")], "returned at line 6 and never reached this condition"),
        ([ended(f"{ROUTE_FILE}:9", f"{ROUTE_FILE}:6")], "returned at line 6"),
        ([ended(f"{ROUTE_FILE}:10")], "never read it"),
        ([ended(f"{ROUTE_FILE}:9"), ended(f"{ROUTE_FILE}:10")], "never read it"),
        ([ended(f"{ROUTE_FILE}:10", kind="served")], "never read it"),
        ([ended("aklr/plugins/sglang/hook.py:3")], "never read it"),
        ([ended(None)], "never read it"),
    ],
    ids=["before it", "some calls", "past it", "another group", "served", "another file", "no line"],
)
def test_a_return_elsewhere_does_not_settle_it(tmp_path, routes, why):
    refused(judged(tmp_path, *routes), why)


def test_the_branch_that_ran_has_to_be_the_one_the_answer_names(tmp_path):
    """The answer has line 5 decline when it is false, and the calls returned from the branch where it is true."""
    refused(judged(tmp_path, ended(f"{ROUTE_FILE}:6"), answer=DECLINED), "the opposite of the branch written")
    (tmp_path / "again").mkdir()
    kept(judged(tmp_path / "again", ended(f"{ROUTE_FILE}:9"), answer=DECLINED), "declined")


@pytest.mark.parametrize(
    "returned",
    [
        [{"kind": "answered", "calls": CALLS}],
        [{"kind": "value", "reason": "NoneType", "calls": CALLS}],
        [{"kind": "fallback", "reason": "OUT_OF_CONTRACT", "calls": CALLS, "at": f"{ROUTE_FILE}:6"}],
    ],
    ids=["answered", "a selector's value", "an earlier return in the same file"],
)
def test_another_route_asked_at_the_same_place_says_nothing_of_the_line(tmp_path, returned):
    kept(judged(tmp_path, record(), neighbour(returned=returned)), "declined")
    (tmp_path / "again").mkdir()
    kept(judged(tmp_path / "again", ended(f"{ROUTE_FILE}:9"), neighbour(returned=returned)), "declined")


@pytest.mark.parametrize(
    "returned",
    [
        [{"kind": "fallback", "reason": "OUT_OF_CONTRACT", "calls": CALLS}],
        [{"kind": "fallback", "reason": "OUT_OF_CONTRACT", "calls": CALLS, "at": f"{ROUTE_FILE}:9"}],
    ],
    ids=["no line", "a return beside the condition"],
)
def test_the_neighbour_alone_is_not_the_route_of_the_condition(tmp_path, returned):
    refused(
        judged(tmp_path, neighbour(returned=returned)),
        "none of the calls in which this place asked this route",
    )


def test_another_route_that_answered_does_not_overturn_the_named_one(tmp_path):
    """Both read the condition (a helper's); only the named route's answer counts against its own decline."""
    answered = record(returned=[{"kind": "answered", "calls": CALLS}]) | {"function": "other", "line": 13}
    kept(judged(tmp_path, record(), answered), "declined")


def test_a_route_that_read_the_line_elsewhere_counts(tmp_path):
    """The line may lie in a helper: every route that read it there is asked, with all of its groups."""
    helped = record(False) | {"function": "other", "line": 13}
    refused(judged(tmp_path, record(), helped), "had 40 calls in which this condition")


@pytest.mark.parametrize("recorded", [OBJECT, TENSOR, {"enum": "Act.SILU"}, {"redacted": "path"}])
def test_of_an_object_only_whether_it_is_none_is_known(recorded):
    assert judged_by("if kept is None:", recorded) is False
    assert judged_by("if kept is not None:", recorded) is True
    assert judged_by("if flag_off and kept is None:", recorded) is False


@pytest.mark.parametrize(
    "source",
    [
        "if kept:",
        "if not kept:",
        "if kept == 1:",
        "if kept is other:",
        "if kept.shape[0] > 0:",
        "if kept.rows is None:",
        "if len(kept) == 2:",
        "if kept in (1, 2):",
    ],
)
def test_nothing_else_of_an_object_is_known(source):
    with pytest.raises(check.Unverified):
        judged_by(source, TENSOR)


def test_a_recorded_dtype_is_compared_by_its_name():
    held = {"dtype": "bfloat16"}
    assert judged_by("if kept != torch.bfloat16:", held) is False
    assert judged_by("if kept in (torch.float16, torch.bfloat16):", held) is True
    assert judged_by("if kept is None:", held) is False


def test_none_is_still_none_and_a_difference_still_leaves_it_open():
    assert judged_by("if kept is None:", None) is True
    group = record(OBJECT)["groups"][0]
    group["reads"][0] |= {"source": "kept"}
    group["reads"][0]["values"] += [{"value": None, "calls": CALLS}]
    with pytest.raises(check.Unverified, match="its value differs between the calls"):
        check.recorded_value(group, {f"{ROUTE_FILE}:8"}, "kept")


def test_calls_of_a_captured_graph_count_as_sampled(tmp_path):
    kept(
        judged(tmp_path, record(calls={"window": 0, "capture": 2, "all": 2})),
        "declined",
    )


def test_the_evidence_names_the_same_packages():
    """The pack's programs lie beside the campaign, or not at all where only the pack travels."""
    source = check.HERE.parents[1] / "evidence" / "capture.py"
    if not source.is_file():
        pytest.skip("the evidence programs are not here")
    said = re.search(r"^PACKAGES = (\(.*\))$", source.read_text(), re.M)
    assert said and sorted(ast.literal_eval(said[1])) == sorted(check.packages.PACKAGES)


def test_a_call_site_in_vllm_is_checked_like_one_in_sglang(tmp_path):
    """The checker reads which trees there are from the pack. One it does not know would refuse every answer in it."""
    w = World(tmp_path)
    for path in w.pack.rglob("*.json"):
        path.write_text(path.read_text().replace('"sglang"', '"vllm"'))
    assert w.opened().usable == {"vllm": True, "aklr": True}
    kept(w.one(TAKEN), "taken_over")
    frames = {"vllm": [frame("sgl/model.py", 1, "reduce", "vllm")]}
    (w.pack / "source_frames.json").write_text(json.dumps(frames))
    refused(w.one(TAKEN), "did not pass the check of sampled frame lines")


@pytest.mark.parametrize(
    "function, usable, op",
    [
        ("opened", True, "gemm_a16w16"),
        ("closed", True, None),
        ("no_such", True, None),
        ("opened", False, None),
    ],
)
def test_an_aiter_that_opens_the_function_is_answered_not_replaced(tmp_path, function, usable, op):
    (tmp_path / "aiter").mkdir()
    (tmp_path / "aiter/gemm.py").write_text(AITER_SOURCE)
    pack = SimpleNamespace(roots={"aiter": tmp_path}, usable={"aiter": usable})
    assert check.opened_by_aiter(pack, f"aiter.gemm.{function}") == op


@pytest.mark.parametrize(
    "was, now",
    [("aiter.plugin", "aiter.other"), ("import route as", "import status as")],
    ids=["module", "name"],
)
def test_an_aiter_without_the_interface_opens_nothing(tmp_path, was, now):
    (tmp_path / "aiter").mkdir()
    (tmp_path / "aiter/gemm.py").write_text(AITER_SOURCE.replace(was, now))
    pack = SimpleNamespace(roots={"aiter": tmp_path}, usable={"aiter": True})
    assert check.opened_by_aiter(pack, "aiter.gemm.opened") is None


@pytest.mark.parametrize(
    "module, line, op",
    [
        ("aiter.ops.norm", "from ..plugin import route as _route", "gemm_a16w16"),
        ("aiter.ops.norm", "from aiter.plugin import route as _route", "gemm_a16w16"),
        ("aiter.norm", "from .plugin import route as _route", "gemm_a16w16"),
        (
            "aiter.ops.triton.norm",
            "from ...plugin import route as _route",
            "gemm_a16w16",
        ),
        (
            "aiter.ops.norm",
            "from .plugin import route as _route",
            None,
        ),  # aiter.ops.plugin: another module
        ("aiter.ops.triton.norm", "from ..plugin import route as _route", None),
        (
            "aiter.norm",
            "from ..plugin import route as _route",
            None,
        ),  # above the package
        ("aiter.ops.norm", "from .. import plugin as _route", None),
    ],
)
def test_the_interface_is_known_by_the_module_a_relative_import_names(tmp_path, module, line, op):
    path = tmp_path / (module.replace(".", "/") + ".py")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(AITER_SOURCE.replace("from aiter.plugin import route as _route", line))
    pack = SimpleNamespace(roots={"aiter": tmp_path}, usable={"aiter": True})
    assert check.opened_by_aiter(pack, f"{module}.opened") == op


@pytest.mark.parametrize("on, holds", [(True, True), (False, False), (None, False)])
def test_a_provider_that_was_off_lacks_and_declines_nothing(tmp_path, monkeypatch, on, holds):
    w = attached(tmp_path, monkeypatch, MODEL_FRAME, OPENING, CALLER, route=PROVIDER | {"enabled": on})
    for answer in (WIRED, DECLINED):
        got = w.one(answer)
        kept(got, answer["verdict"]) if holds else refused(got, "was off in the sample")


@pytest.mark.parametrize(
    "entry, needs",
    [
        (None, ["register a selector", "AKLR_AITER_PLUGIN=1"]),
        ({"enabled": False}, ["AKLR_AITER_PLUGIN=1"]),
        ({"enabled": True}, []),
    ],
)
def test_the_way_through_the_interface_says_what_it_needs(tmp_path, entry, needs):
    (tmp_path / "aiter").mkdir()
    (tmp_path / "aiter/gemm.py").write_text(AITER_SOURCE)
    made = {
        "kind": "provider",
        "target": ["aiter.gemm.opened"],
        "file": "s.py",
        "line": 1,
        "function": "_select",
    }
    routes = [made | entry] if entry else []
    pack = SimpleNamespace(
        roots={"aiter": tmp_path}, usable={"aiter": True}, items={"h1": {"routes": routes}}
    )
    pack.resolve = lambda cited: ("aiter", tmp_path / cited)
    answer = {"covers": ["h1"], "call_site": {"file": "aiter/gemm.py", "line": 6, "function": "opened"}}
    way = check.through_interface(pack, answer)
    assert way["op"] == "gemm_a16w16" and len(way["needs"]) == len(needs)
    assert all(wanted in said for wanted, said in zip(needs, way["needs"]))
    assert (way["selector"] is None) == (entry is None)
    closed = answer | {"call_site": answer["call_site"] | {"function": "closed"}}
    assert check.through_interface(pack, closed) is None


INNER = frame("aiter/kernels.py", 1, "compile_mm", "aiter")
OPENED = frame("aiter/gemm.py", 6, "opened", "aiter")
CLOSED = frame("aiter/gemm.py", 11, "closed", "aiter")
METHOD = frame("aiter/gemm.py", 16, "opened", "aiter")  # Tuned.opened, which AITER does not open


def on_aiter(tmp_path, *stacks, plugin=True):
    """h04 launched through these AITER frames, with that AITER's sources in the pack."""
    w = World(tmp_path)
    restack(w, "h04", *([*frames, MODEL_FRAME] for frames in stacks))
    root = tmp_path / "at"
    (root / "aiter").mkdir(parents=True)
    source = AITER_SOURCE if plugin else AITER_SOURCE.replace("aiter.plugin", "aiter.other")
    method = "\n\nclass Tuned:\n    def opened(self, a, b):\n        return a @ b\n"
    (root / "aiter/gemm.py").write_text(source + method)
    (root / "aiter/kernels.py").write_text("def compile_mm(a, b):\n    return a @ b\n")
    if plugin:
        (root / "aiter/plugin.py").write_text("")
    index = json.loads((w.pack / "index.json").read_text())
    index["inputs"]["sources"]["aiter"] = {"root": str(root)}
    index["source_check"]["aiter"] = {"frames": 2, "mismatched": [], "usable": True}
    (w.pack / "index.json").write_text(json.dumps(index))
    return w.opened()


def attaching_at(at):
    site = {"file": at["rel"], "line": at["line"], "function": at["function"]}
    return changed(MISSING, covers=["h04"], share=0.3, call_site=site)


@pytest.mark.parametrize(
    "stacks, plugin, at, rule, says",
    [
        ([[INNER, OPENED]], True, OPENED, "ok", "opens a plugin interface for it (op=gemm_a16w16)"),
        (
            [[INNER, OPENED]],
            True,
            INNER,
            "replaces_aiter",
            "through it also passes aiter.gemm.opened further out, for which this AITER",
        ),
        (
            [[INNER, OPENED], [INNER, CLOSED, OPENED]],
            True,
            INNER,
            "replaces_aiter",
            "through it also passes aiter.gemm.opened further out",
        ),
        (
            [[INNER, OPENED], [INNER, CLOSED]],
            True,
            INNER,
            "replaces_aiter",
            "opens no plugin interface for it",
        ),
        (
            [[INNER, CLOSED]],
            True,
            INNER,
            "replaces_aiter",
            "the framework's call goes through aiter.gemm.closed",
        ),
        ([[INNER, OPENED]], False, OPENED, "replaces_aiter", "says nothing of another version"),
        (
            [[INNER, OPENED]],
            False,
            INNER,
            "replaces_aiter",
            "the framework's call goes through aiter.gemm.opened",
        ),
        ([[INNER, METHOD]], True, INNER, "replaces_aiter", "opens no plugin interface for it"),
        (
            [[INNER, OPENED], [INNER, METHOD]],
            True,
            INNER,
            "replaces_aiter",
            "opens no plugin interface for it",
        ),
        (
            [[INNER, METHOD, OPENED]],
            True,
            INNER,
            "replaces_aiter",
            "also passes aiter.gemm.opened further out",
        ),
        ([[INNER, METHOD]], True, METHOD, "replaces_aiter", "opens no plugin interface for it"),
    ],
    ids=[
        "opened",
        "inside it",
        "on every stack",
        "on one stack only",
        "closed",
        "no interface",
        "none, inside",
        "a method of its name",
        "a method on one stack",
        "a method inside it",
        "at the method",
    ],
)
def test_what_an_aiter_function_that_is_not_opened_says_to_look_at(tmp_path, stacks, plugin, at, rule, says):
    got = check.plugin_rule(on_aiter(tmp_path, *stacks, plugin=plugin), attaching_at(at))
    assert got[0] == rule and says in got[1]


INSIDE = """from .plugin import route as _route
from .deep import further


@_route(op="opened", version=2, supersedes={1: "x"})
def _routed(a, b):
    return a @ b


def opened(a, b):
    made = _routed(a, b)
    return made


def closed(a, b):
    return further(a, b)


def opened_near(a, b):
    return opened(a, b)


def opened_far(a, b):
    return opened_near(a, b)


def fused(a, b):
    return _routed(a, b)


def opened_first(a, b):
    a = _routed(a, b)
    return further(a, b)
"""


def stack_aiter(tmp_path, source=INSIDE):
    """Another version of that AITER, at the commit the tree's stack.json names."""
    root = tmp_path / "stack"
    (root / "aiter").mkdir(parents=True)
    (root / "aiter/gemm.py").write_text(source)
    (root / "aiter/deep.py").write_text("def further(a, b):\n    return a @ b\n")
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    for argv in (["init", "-q"], ["add", "-A"], [*identity, "commit", "-q", "-m", "a"]):
        subprocess.run(["git", "-C", root, *argv], check=True, env=os.environ | {"HOME": str(tmp_path)})
    return root


def with_selector(tmp_path, version):
    tree = tmp_path / "aklr_tree"
    (tree / "aklr/plugins/aiter/provider/gemm").mkdir(parents=True)
    if version:
        text = f'@selector("opened", version={version})\ndef _select(args, kwargs):\n    return None\n'
        (tree / "aklr/plugins/aiter/provider/gemm/selector.py").write_text(text)
    return tree


@pytest.mark.parametrize(
    "at, version, rule, says",
    [
        (
            OPENED,
            2,
            "other_version",
            "AKLR has a selector for it (aklr/plugins/aiter/provider/gemm/selector.py:2)",
        ),
        (OPENED, 2, "other_version", "in aiter.gemm._routed, whose result it returns (op=opened, version 2)"),
        (
            OPENED,
            1,
            "other_version",
            "AKLR's selector is for version 1: one for this version is to be written",
        ),
        (OPENED, 0, "other_version", "AKLR has no selector for it yet"),
        (INNER, 2, "other_version", "does not open aiter.gemm.opened, stack.json's does"),
        (CLOSED, 2, "replaces_aiter", "says nothing of another version"),
    ],
    ids=[
        "ours",
        "inside",
        "ours of another version",
        "none of ours",
        "from an inner function",
        "closed there too",
    ],
)
def test_what_only_the_sampled_aiter_keeps_closed_waits_for_a_sample_on_the_stack_s(
    tmp_path, at, version, rule, says
):
    pack = on_aiter(tmp_path, [INNER, OPENED if at is INNER else at], plugin=False)
    pack.stack_aiter, pack.tree = stack_aiter(tmp_path), with_selector(tmp_path, version)
    got = check.plugin_rule(pack, attaching_at(at))
    assert got[0] == rule and says in got[1]
    held = check.dispatched_as(attaching_at(at) | {"plugin_rule": rule} | TOLD)["dispatch"]
    assert held == {"to": "hold", "holds": [rule], "said": None}


def test_the_stack_s_aiter_changes_nothing_where_the_sampled_one_opens_the_function(tmp_path):
    pack = on_aiter(tmp_path, [INNER, OPENED])
    pack.stack_aiter = stack_aiter(tmp_path)
    assert check.plugin_rule(pack, attaching_at(OPENED))[0] == "ok"
    inner = check.plugin_rule(pack, attaching_at(INNER))
    assert inner[0] == "replaces_aiter" and "that is the call site" in inner[1]


def test_the_way_in_is_followed_through_two_calls_and_no_more(tmp_path):
    root = stack_aiter(tmp_path)
    found = {"op": "opened", "version": 2, "target": "aiter.gemm._routed"}
    assert check.way_in(root, "aiter.gemm.opened_near") == found
    assert check.way_in(root, "aiter.gemm.opened_far") is None
    assert check.way_in(root, "aiter.none.at_all") is None


@pytest.mark.parametrize(
    "name, same, says",
    [
        ("opened", True, "stack.json's does in aiter.gemm._routed, whose result it returns"),
        ("fused", False, "opens op=opened in aiter.gemm._routed, which aiter.gemm.fused calls there"),
        ("opened_first", False, "that it is the same work is not shown"),
        ("closed", False, "does not open it either"),
    ],
)
def test_a_function_that_uses_an_opened_one_for_a_step_is_not_opened(tmp_path, name, same, says):
    """`fused` hands on the result of an op that is not named for it, `opened_first` returns something else."""
    pack = SimpleNamespace(
        stack_aiter=stack_aiter(tmp_path), stack_unread=None, tree=with_selector(tmp_path, 2)
    )
    got = check.on_the_stack(pack, [f"aiter.gemm.{name}"])
    assert got[0] is same and says in got[1]


SHADOWED = """from .plugin import route as _route
from .deep import further


@_route(op="opened", version=2)
def _routed(a, b):
    return a @ b


@_route(op="replaced", version=2)
def replaced(a, b):
    return a @ b


def replaced(a, b):
    return a + b


def unrelated(a, b):
    from .deep import further as _routed

    return _routed(a, b)


def opened(a, b):
    from .deep import further as _routed

    return _routed(a, b)


def opened_by(a, b, _routed):
    return _routed(a, b)


def opened_other(a, b):
    return _routed(a, b)
"""


@pytest.mark.parametrize(
    "name, found", [("replaced", False), ("opened", False), ("opened_by", False), ("opened_other", True)]
)
def test_a_name_is_what_the_function_sees_by_it(tmp_path, name, found):
    """The last definition of a name counts, an import inside one function is not another's, and what is imported or
    passed there hides the module's own."""
    root = stack_aiter(tmp_path, SHADOWED)
    assert bool(check.way_in(root, f"aiter.gemm.{name}", returned=False)) is found


def unreadable(root, tree):
    """The commit lists the file and its object is gone, as in a partial clone."""
    oid = subprocess.run(
        ["git", "-C", root, "rev-parse", "HEAD:aiter/gemm.py"], check=True, capture_output=True
    )
    name = oid.stdout.decode().strip()
    (root / ".git/objects" / name[:2] / name[2:]).unlink()


def unparsable(root, tree):
    recommit(root, "def opened(:\n")


def a_link(root, tree):
    (root / "aiter/gemm.py").unlink()
    (root / "aiter/gemm.py").symlink_to("../elsewhere/gemm.py")
    recommit(root)


def recommit(root, text=None):
    if text is not None:
        (root / "aiter/gemm.py").write_text(text)
    git_at(root, "add", "-A")
    git_at(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "b")


@pytest.mark.parametrize("verdict", ["route_missing", "declined", "points_missing"])
@pytest.mark.parametrize("wrong", [None, unreadable, unparsable, a_link])
def test_an_aiter_that_cannot_be_read_hands_nothing_out(tmp_path, wrong, verdict):
    """What the question is without that AITER, it stays: also where a route hangs there already, for which a rule that
    is only unclear is passed."""
    pack = on_aiter(tmp_path, [INNER, OPENED], plugin=False)
    pack.tree = with_selector(tmp_path, 2)
    root = stack_aiter(tmp_path)
    if wrong:
        wrong(root, pack.tree)
    pack.stack_aiter = check.Commit(root, check.commit_of(root))
    answer = attaching_at(OPENED) | {"verdict": verdict, "route_there": True} | TOLD
    got = check.dispatched_as(check.ruled(pack, answer))
    held = ["replaces_aiter" if wrong else "other_version"]
    assert (got["dispatch"]["to"], got["dispatch"]["holds"]) == ("hold", held), got["plugin_rule_basis"]
    assert not wrong or "could not be read for it" in got["plugin_rule_basis"]


def test_a_rule_that_cannot_be_read_of_an_aiter_function_is_not_passed(tmp_path, monkeypatch):
    pack = on_aiter(tmp_path, [INNER, OPENED])
    monkeypatch.setattr(check, "plugin_rule", lambda *_: 1 / 0)
    for at, rule in ((OPENED, "replaces_aiter"), (MODEL_FRAME, "unclear")):
        assert check.ruled(pack, attaching_at(at))["plugin_rule"] == rule


def test_a_question_says_that_the_stack_s_aiter_was_given_and_not_read(tmp_path):
    pack = on_aiter(tmp_path, [INNER, OPENED], plugin=False)
    pack.stack_unread = "--stack-aiter was changed after its commit: aiter/x.py"
    rule, basis = check.plugin_rule(pack, attaching_at(OPENED))
    assert rule == "replaces_aiter" and "aiter/x.py: it was not read" in basis


def told(tmp_path, root, wanted=None):
    """The tree whose stack.json names a commit of that AITER."""
    tree = tmp_path / "named"
    tree.mkdir(exist_ok=True)
    (tree / "stack.json").write_text(json.dumps({"aiter": wanted or check.commit_of(root)}))
    return tree


NEWER = INSIDE.replace("version=2", "version=3")


def git_at(root, *argv):
    subprocess.run(["git", "-C", root, *argv], check=True, capture_output=True)


def ignoring(root, pattern):
    with (root / ".git/info/exclude").open("a") as held:
        held.write(f"\n{pattern}\n")


def quiet(root):
    git_at(root, "config", "--local", "status.showUntrackedFiles", "no")
    (root / "aiter/extra.py").write_text(INSIDE)


def ignored(root):
    ignoring(root, "aiter/extra.py")
    (root / "aiter/extra.py").write_text(INSIDE)


def ignored_directory(root):
    ignoring(root, "aiter/more/")
    (root / "aiter/more").mkdir()
    (root / "aiter/more/extra.py").write_text(INSIDE)


def staged(root):
    (root / "aiter/gemm.py").write_text(NEWER)
    git_at(root, "add", "-A")


CHANGES = {
    "edited": lambda root: (root / "aiter/gemm.py").write_text(NEWER),
    "deleted": lambda root: (root / "aiter/gemm.py").unlink(),
    "staged": staged,
    "a new file": lambda root: (root / "aiter/extra.py").write_text(INSIDE),
    "a new file git is told not to show": quiet,
    "an ignored file": ignored,
    "a file in an ignored directory": ignored_directory,
    "no checkout": lambda root: shutil.rmtree(root / ".git"),
}


@pytest.mark.parametrize("change", CHANGES)
def test_a_checkout_that_is_not_the_commit_does_not_speak_for_the_stack(tmp_path, change):
    root = stack_aiter(tmp_path)
    tree = told(tmp_path, root)
    CHANGES[change](root)
    read, why = check.stack_aiter_of(tree, root)
    assert read is None and why.startswith("--stack-aiter")


def test_only_the_checkout_of_the_named_commit_does(tmp_path):
    root = stack_aiter(tmp_path)
    assert check.stack_aiter_of(told(tmp_path, root, "0" * 40), root)[0] is None
    assert check.stack_aiter_of(told(tmp_path, root), root / "aiter")[0] is None
    assert check.stack_aiter_of(tmp_path / "no_stack_json", root)[0] is None
    read, why = check.stack_aiter_of(told(tmp_path, root), root)
    assert why is None and check.way_in(read, "aiter.gemm.opened")["version"] == 2
    older = told(tmp_path, root)  # it stays named while the checkout moves on
    (root / "aiter/gemm.py").write_text(NEWER)
    git_at(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-a", "-m", "b")
    assert check.stack_aiter_of(older, root)[0] is None


def cached(root):
    ignoring(root, "__pycache__/\n_version.py\nbuild/\n*.so")
    for path in ("aiter/__pycache__/gemm.pyc", "aiter/_version.py", "aiter/build/made.py", "aiter/ops.so"):
        (root / path).parent.mkdir(exist_ok=True)
        (root / path).write_text(INSIDE)


def touched(root):
    """Copied, or written again as it was: another time, the same text."""
    path = root / "aiter/gemm.py"
    path.write_text(path.read_text())
    os.utime(path, (1, 1))


def overlooked(root):
    """An edit that git is told not to look for."""
    git_at(root, "update-index", "--assume-unchanged", "aiter/gemm.py")
    (root / "aiter/gemm.py").write_text(NEWER)


def replaced(root):
    """Another commit that git would show in the place of this one."""
    old = check.commit_of(root)
    (root / "aiter/gemm.py").write_text(NEWER)
    git_at(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-a", "-m", "b")
    new = check.commit_of(root)
    git_at(root, "reset", "-q", "--hard", old)
    git_at(root, "replace", old, new)


@pytest.mark.parametrize("change", [cached, touched, overlooked, replaced])
def test_what_is_read_is_what_the_commit_holds(tmp_path, monkeypatch, change):
    """Whatever the working directory has: build output is let be, and nothing of it is read."""
    root = stack_aiter(tmp_path)
    tree = told(tmp_path, root)
    change(root)
    other = tmp_path / "other"
    other.mkdir()
    subprocess.run(["git", "init", "-q", other], check=True)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))  # a hook's environment names another repository
    read, why = check.stack_aiter_of(tree, root)
    assert why is None
    assert check.way_in(read, "aiter.gemm.opened")["version"] == 2
    assert (
        check.way_in(read, "aiter._version.opened") is None
        and check.way_in(read, "aiter.build.made.opened") is None
    )


def test_the_way_through_the_interface_is_not_a_method_s_of_the_same_name(tmp_path):
    pack = on_aiter(tmp_path, [INNER, METHOD, OPENED])
    assert check.through_interface(pack, attaching_at(METHOD)) is None
    assert check.through_interface(pack, attaching_at(OPENED))["op"] == "gemm_a16w16"


@pytest.mark.parametrize(
    "change, elsewhere",
    [
        ("attach a route here", False),
        ("the right way is that AITER puts @route on gemm; or attach a route on forward", True),
        ("add `@_route(op=...)` first", True),
        ("change aiter/ops/gemm.py", True),
        ("call aiter.ops.gemm with the new flag", True),
        ("hang @router_of(x) on it", False),
        ("keep the aiter call, in my.aiter.wrapper and x/aiter/y.py", False),
    ],
)
def test_where_a_takeover_attaches_is_read_from_the_sources(tmp_path, change, elsewhere):
    pack = World(tmp_path).opened()
    answer = changed(MISSING, covers=["h04"], share=0.3, takeover__change=change) | {"plugin_rule": "ok"}
    got = check.attached_at(pack, answer)
    assert (got["how"], got["at"], got["in"]) == (
        "a route",
        "sgl.model.Model.forward",
        "aklr/plugins/sglang/",
    )
    assert got.get("elsewhere", False) is elsewhere
    assert check.attached_at(pack, answer | {"plugin_rule": "replaces_aiter"}) is None


def test_the_route_that_is_there_and_the_selector_are_named_as_such(tmp_path):
    pack = World(tmp_path).opened()
    there = changed(MISSING, verdict="declined", covers=["h04"], takeover__route=ROUTE_AT) | {
        "plugin_rule": "ok"
    }
    got = check.attached_at(pack, there)
    assert got["how"] == "the route that is there" and got["in"] == f"{ROUTE_AT['file']}:{ROUTE_AT['line']}"
    way = {"interface": {"target": "aiter.gemm.opened", "op": "gemm", "selector": None, "needs": []}}
    got = check.attached_at(pack, there | way)
    assert got == {"how": "a selector", "at": "aiter.gemm.opened", "in": "aklr/plugins/aiter/provider/"}


def test_a_route_that_hangs_there_is_not_asked_about_the_rule():
    for verdict in ("declined", "points_missing"):
        for rule in ("unclear", "wraps_one", None):
            got = check.dispatched_as({"verdict": verdict, "plugin_rule": rule} | TOLD)["dispatch"]
            assert got["to"] == "suggest", (verdict, rule)
        got = check.dispatched_as({"verdict": verdict, "plugin_rule": "replaces_aiter"} | TOLD)["dispatch"]
        assert got["holds"] == ["replaces_aiter"], verdict


def test_a_route_that_asks_for_another_contract_declined_nothing(tmp_path, monkeypatch):
    w = asking_another(tmp_path, monkeypatch)
    refused(w.one(DECLINED), f"does not ask contract {NAME}")
    refused(w.one(WIRED), f"does not ask contract {NAME}")
    kept(w.one(UNASKED), "route_missing")  # for this contract no route is there


def test_a_route_that_asks_for_the_contract_is_no_missing_one(tmp_path, monkeypatch):
    refused(attached(tmp_path, monkeypatch).one(UNASKED), "declined or handed back, not a missing route")


def test_a_hook_the_pack_does_not_know_is_taken_to_ask(tmp_path, monkeypatch):
    w = asking_another(tmp_path, monkeypatch)
    restack(w, "h04", [MODEL_FRAME, SERVE, AROUND], routes=[])
    refused(w.one(UNASKED), "declined or handed back, not a missing route")


def test_a_new_ask_where_a_route_hangs_is_not_asked_about_the_rule(tmp_path, monkeypatch):
    got = asking_another(tmp_path, monkeypatch).one(UNASKED | TOLD | {"route_there": False})
    assert got["route_there"] is True and "rule_unread" not in got["dispatch"]["holds"]
    alone = binding(tmp_path / "b").one(MISSING | TOLD | {"route_there": True})
    assert alone["route_there"] is False  # the pack says it, not the answer


def test_only_what_is_aklrs_makes_a_route_ask(tmp_path):
    path = tmp_path / "r.py"
    path.write_text(ASKING)
    said = check.asked_in_code(path)
    assert {"rms", "own", "reduce", "choose", "gather", "close"} <= said
    assert not said & {"gemm", "softmax", "attn", "bmm", "rmsnorm", "helper", "mail", "torch", "x"}


@pytest.mark.parametrize("said", ["short int", "short", "c10::short", "torch.int16"])
def test_every_spelling_of_int16_is_one_dtype(said):
    assert check.dtype_of(said) == "int16"


@pytest.mark.parametrize(
    "between", [[TRACER], [NO_GRAD], [BUILT_IN, TRACER, NO_GRAD]], ids=["tracer", "torch", "all"]
)
def test_a_hook_is_seen_through_what_stands_between(tmp_path, monkeypatch, between):
    stack = [MODEL_FRAME, *between, SERVE, AROUND]
    assert check.hooked({"frames": stack}) == [(0, MODEL_FRAME)]
    assert check.hooked({"frames": [*between, SERVE, AROUND]}) == []  # nothing of the framework's under it
    refused(
        attached(tmp_path / "a", monkeypatch, *stack).one(UNASKED),
        "declined or handed back, not a missing route",
    )
    kept(attached(tmp_path / "b", monkeypatch, *stack).one(WIRED), "points_missing")


def test_a_helper_a_route_calls_is_not_the_function_it_hangs_on():
    """A route that took the call's place runs the framework's helpers itself: no hook sits on those."""
    route = frame("aklr/plugins/sglang/route.py", 9, "route", "aklr")
    stack = {"frames": [MODEL_FRAME, route, SERVE, AROUND, CALLER]}
    reduces, forwards = ["sgl.model.Model.reduce"], ["sgl.model.Model.forward"]
    assert check.hooked(stack, reduces, [HANGS | {"target": reduces}]) == []
    assert check.hooked(stack, forwards, [HANGS]) == [(0, MODEL_FRAME)]  # an around route calls its own
    assert check.hooked(stack, reduces) == [(0, MODEL_FRAME)]  # by a route the pack does not know
    assert check.hooked({"frames": [MODEL_FRAME, SERVE, AROUND, CALLER]}, [], [HANGS]) == [(0, MODEL_FRAME)]


def test_vllms_hook_shell_is_a_wrapper_and_no_dispatcher(tmp_path):
    native = {"frames": [MODEL_FRAME, SHELL, CALLER]}
    assert not check.dispatched(native) and check.hooked(native) == [(0, MODEL_FRAME)]
    served = {"frames": [DISPATCH_FRAME, ROUTE_FRAME, SHELL, CALLER]}
    assert check.dispatched(served)
    w = with_shell(tmp_path)
    restack(w, "h04", [ROUTE_FRAME, SHELL, MODEL_FRAME])
    kept(w.one(DECLINED), "declined")  # handed back under the shell: the native kernel, not AKLR's
    refused(w.one(changed(TAKEN, covers=["h04"], share=0.3, kernels=["handed_back_mm"])), "is not AKLR's")


def test_a_call_that_was_handed_back_under_the_shell_is_not_taken_over(tmp_path):
    w = with_shell(tmp_path)
    restack(w, "h01", [ROUTE_FRAME, MODEL_FRAME, SHELL])
    refused(w.one(TAKEN), "did not go through the AKLR dispatcher")


def test_a_hold_its_author_wrote_survives_being_settled_twice():
    raw = (
        {"verdict": "route_missing", "plugin_rule": "ok"}
        | TOLD
        | {"dispatch": {"to": "hold", "why": "no gain"}}
    )
    once = check.dispatched_as(raw)
    twice = check.dispatched_as(once)
    assert once["dispatch"] == twice["dispatch"] == {"to": "hold", "holds": ["doubted"], "said": "no gain"}
    free = check.dispatched_as(check.dispatched_as({"verdict": "route_missing", "plugin_rule": "ok"} | TOLD))
    assert free["dispatch"]["to"] == "suggest"


@pytest.mark.parametrize(
    "weights, share",
    [
        ([{"launches": 8}, {"launches": 3}], 0.7273),
        (
            [{"launches": 1, "us_per_step": 9.0}, {"launches": 9, "us_per_step": 1.0}],
            0.9,
        ),  # time outweighs a count
        (
            [{"launches": 1, "us_per_step": 9.0}, {"launches": 3}],
            0.25,
        ),  # and is used only where every stack has it
        ([{}, {}], 0.5),
    ],
)
def test_a_change_reaches_only_the_launches_that_pass_it(tmp_path, weights, share):
    w = World(tmp_path)
    path = w.pack / "items/h02.json"
    said = json.loads(path.read_text())
    said["stacks"] = [{"frames": [f]} | more for f, more in zip((MODEL_FRAME, CALLER), weights)]
    path.write_text(json.dumps(said))
    assert check.reached(w.opened(), MISSING) == {"h02": share}


@pytest.mark.parametrize(
    "name, how, reason",
    [
        ("c.rows", ROWS, None),
        ("c.rows", ROWS | {"expr": "x.shape[1]"}, "comes to 7168; by sgl/rows.py:5 it is 48"),
        ("c.rows", ROWS | {"line": 4}, "does not assign attribute rows"),
        ("c.rows", {"expr": "x.shape[0]", "line": 5}, "needs file"),
        ("c.rows", ROWS | {"file": "sgl/none.py"}, "no such file"),
        ("c.twice", ROWS | {"line": 6}, "may assign attribute twice in more than one place"),
        ("c.unseen", ROWS | {"line": 7}, "cannot be computed from the arguments"),
    ],
)
def test_an_attribute_is_read_from_the_line_that_sets_it(tmp_path, name, how, reason):
    w, answer = holding(tmp_path)
    got = w.one(answer(**{name: how}))
    if reason:
        refused(got, reason)
    else:
        kept(got, "declined")
        assert any(
            "not checked that the object in the condition" in note for note in got["derived_unchecked"]
        )


@pytest.mark.parametrize(
    "text, line, reason",
    [
        (SETS_ONCE, 4, None),
        (SETS_ONCE + "        self.rows += 4096\n", 4, "more than one place"),
        (
            SETS_ONCE + "\n    def grow(self, y):\n        self.rows, self.other = y.shape[0], 1\n",
            4,
            "more than one place",
        ),
        (
            SETS_ONCE + "\n    def grow(self, y):\n        setattr(self, 'rows', y.shape[1])\n",
            4,
            "more than one place",
        ),
        (
            SETS_ONCE + "\n    def grow(self, k, y):\n        setattr(self, k, y.shape[1])\n",
            4,
            "more than one place",
        ),
        (SETS_ONCE + "\n    def grow(self, y):\n        setattr(self, 'other', y.shape[1])\n", 4, None),
        (
            SETS_ONCE + "\n    def grow(self, y):\n        for self.rows in y:\n            pass\n",
            4,
            "more than one place",
        ),
        (
            "class Rows:\n    rows = 0\n\n    def __init__(self, x, on):\n        self.rows = x.shape[0]\n",
            5,
            "more than one place",
        ),
        (
            "class Rows:\n    rows: int = 0\n\n    def set(self, x):\n        self.rows = x.shape[0]\n",
            5,
            "more than one place",
        ),
        (
            "class Rows:\n    def __init__(self, x, on):\n        m = x.shape[1]\n        if on:\n"
            "            m = x.shape[0]\n        self.rows = m\n",
            6,
            "gets a value more than once",
        ),
        (
            "class Rows:\n    def __init__(self, x):\n        x = x.T\n        self.rows = x.shape[0]\n",
            4,
            "is assigned again",
        ),
        (
            "class Rows:\n    def __init__(self, x):\n        self.rows = self.cols = x.shape[0]\n",
            3,
            "does not assign attribute",
        ),
        (  # a local of a tensor's name is not that tensor
            "class Rows:\n    def __init__(self, weight):\n        x = weight\n        self.rows = x.shape[0]\n",
            4,
            "is assigned again",
        ),
        (
            SETS_ONCE + "\n    def grow(self, k):\n        setattr(self, k, 'auto')\n",
            4,
            "more than one place",
        ),
        (
            SETS_ONCE + "\n    def grow(self, k):\n        object.__setattr__(self, 'rows', k)\n",
            4,
            "more than one place",
        ),
        (
            SETS_ONCE + "\n    def grow(self, k):\n        self.__dict__['rows'] = k\n",
            4,
            "more than one place",
        ),
        (SETS_ONCE + "\n    def grow(self, k):\n        vars(self).update(k)\n", 4, "more than one place"),
        (SETS_ONCE + "\n    def grow(self, k):\n        setattr(self, 'auto', k)\n", 4, None),
    ],
)
def test_only_the_one_plain_setting_of_an_attribute_is_believed(tmp_path, text, line, reason):
    w, answer = holding(tmp_path)
    (tmp_path / "sg/sgl/rows.py").write_text(text)
    got = w.one(answer(**{"c.rows": ROWS | {"line": line}}))
    refused(got, reason) if reason else kept(got, "declined")


@pytest.mark.parametrize("named", [True, False])
def test_an_attribute_of_an_object_the_call_has_nothing_to_do_with_is_not_its_own(tmp_path, named):
    w, answer = holding(tmp_path)
    (tmp_path / "sg/sgl/other.py").write_text(SETS_ONCE.replace("Rows", "Tokenizer"))
    if named:  # the call site's own file names the class: it is one of its objects
        model = tmp_path / "sg/sgl/model.py"
        model.write_text(model.read_text() + "\nfrom sgl.other import Tokenizer\n")
    got = w.one(answer(**{"c.rows": ROWS | {"file": "sgl/other.py", "line": 4}}))
    kept(got, "declined") if named else refused(got, "has nothing to do with this call")


# what each side computes in, stated and shown


@pytest.mark.parametrize(
    "at, lacking, holds",
    [
        ({}, False, []),
        ({"numerics__same": False}, False, ["numeric_difference"]),
        ({"numerics__same": "yes"}, True, ["numeric_difference", "incomplete"]),
        ({"numerics__same": "false"}, True, ["numeric_difference", "incomplete"]),
        (
            {"numerics__same": False, "numerics__native__line": 900},
            True,
            ["numeric_difference", "incomplete"],
        ),
        ({"numerics": "the two differ"}, True, ["numeric_difference", "incomplete"]),
        ({"numerics__native": None}, True, ["incomplete"]),
        ({"numerics__native__says": " "}, True, ["incomplete"]),
        ({"numerics__native__line": 900}, True, ["incomplete"]),
        ({"numerics__aklr__file": "sgl/model.py", "numerics__aklr__line": 3}, True, ["incomplete"]),
        ({"numerics__native__file": "aklr/plugins/sglang/route.py"}, True, ["incomplete"]),
    ],
)
def test_both_sides_say_what_they_compute_in_with_a_line_of_their_own(
    tmp_path, monkeypatch, at, lacking, holds
):
    monkeypatch.setattr(
        check, "unbound", lambda pack, answer: None
    )  # the made-up tree has no contracts to bind
    got = attached(tmp_path, monkeypatch).one(changed(WIRED | copy.deepcopy(TOLD), **at))
    kept(got, "points_missing")  # it says nothing of whether AKLR can take the call
    assert got["dispatch"]["holds"] == holds and (got["dispatch"].get("lacking") == ["numerics"]) is lacking
    if "numeric_difference" in holds:  # what each side was said to do stays, where it was said
        assert ("sums in fp32" in got["numeric_difference"]) is ("numerics" not in at)


def test_a_kernel_aklr_launches_itself_has_its_own_verdict(tmp_path):
    kept(direct_world(tmp_path).one(DIRECT), "aklr_direct")


@pytest.mark.parametrize(
    "verdict", ["taken_over", "declined", "route_missing", "points_missing", "new_contract"]
)
def test_a_kernel_aklr_launches_itself_is_neither_taken_over_nor_open_work(tmp_path, verdict):
    more = {"taken_over": {"kernels": ["ours_a8w4"]}, "declined": {"declines": DECLINES}}
    answer = base(verdict, ["h01"], 0.2, call_site=SITE, args=ARGS, takeover={"contract": "c"}, missing="x")
    answer |= more.get(verdict, {})
    refused(direct_world(tmp_path).one(answer), "only aklr_direct")


def test_only_what_the_pack_says_aklr_launched_itself_takes_that_verdict(tmp_path):
    answer = changed(DIRECT, covers=["h02"], share=0.1, kernels=["native_mm"])
    refused(direct_world(tmp_path).one(answer), "not a direct launch by AKLR")


def test_the_list_for_people_names_what_aklr_emits_with_no_contract_whatever_was_answered(tmp_path):
    world = direct_world(tmp_path)
    undecided = base("undecided", ["h01"], 0.2, missing="x")
    shown = merge.for_people(merge.join(world.opened(), [undecided]), "kernel time")
    listed = shown.split("## AKLR kernels with no contract (1 items", 1)[1].split("##", 1)[0]
    assert "h01" in listed and "mono.py:3 forward" in listed


def test_without_a_tree_the_checker_stops_and_says_so(tmp_path):
    ran, out = main_of(tmp_path, World(tmp_path))
    assert ran.returncode != 0 and "--tree is required" in ran.stderr and not out.exists()


def test_a_tree_path_the_pack_records_is_never_imported(tmp_path):
    world = binding(tmp_path)
    marker, planted = tmp_path / "imported", tmp_path / "planted"
    (planted / "aklr/core/contract").mkdir(parents=True)
    for package in ("aklr", "aklr/core", "aklr/core/contract"):
        (planted / package / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    (planted / "aklr/core/contract/registry.py").write_text("")
    repacked(world, lambda index: index["inputs"].update(tree={"path": str(planted)}))
    ran, out = main_of(tmp_path, world, "--tree", str(TREE))
    assert ran.returncode == 0, ran.stderr
    assert not marker.exists() and out.is_file()


@pytest.mark.parametrize("name", ["../h01", "a/b", "a\\b", "..", "", 7])
def test_a_name_of_the_pack_that_could_leave_its_folder_stops_the_checker(tmp_path, name):
    world = World(tmp_path)
    repacked(world, lambda index: index["items"][0].update(id=name))
    with pytest.raises(SystemExit, match="cannot be part of a path"):
        world.opened()


def test_a_tree_at_another_commit_than_the_pack_records_is_reported(tmp_path):
    world = World(tmp_path)
    repacked(world, lambda index: index["inputs"]["tree"].update(commit="0" * 40))
    ran, out = main_of(tmp_path, world, "--tree", str(world.tree))
    assert ran.returncode == 0, ran.stderr
    assert "warning: " in ran.stderr and "0" * 40 in ran.stderr
    assert json.loads(out.read_text())["aklr_commits"] == {"pack": "0" * 40, "tree": None}


def test_the_commit_of_a_checkout_is_compared_with_the_one_recorded():
    have = check.commit_of(TREE)
    if have is None:
        pytest.skip("AKLR_TREE is not the top of a git checkout")
    for said, warned in ((have, False), (have[:12], False), ("f" * 40, True), (None, True)):
        pack = SimpleNamespace(commits={"pack": said, "tree": have})
        assert bool(check.commit_warning(pack)) is warned, said


@pytest.mark.parametrize("missing", [["weight"], []])
def test_a_list_with_a_needed_tensor_left_out_is_incomplete_not_unbound(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(check, "unbound", lambda pack, answer: "not taken")
    monkeypatch.setattr(check, "not_written", lambda pack, answer: missing)
    got = World(tmp_path).one(changed(DECLINED, takeover__params={"x": "x"}) | TOLD)
    held = got["dispatch"]["holds"]
    if missing:
        assert got["params_incomplete"] == {"missing": missing, "said": "not taken"}
        assert "params_do_not_bind" not in got and "params_incomplete" in held and "does_not_bind" not in held
    else:
        assert got["params_do_not_bind"] == "not taken"
        assert "params_incomplete" not in got and "does_not_bind" in held and "params_incomplete" not in held


# the small constants of the two sides

KERNELS = """import torch
from pack.floors import floor

TINY = 1e-30


def quantize(x):
    return helper(x) / x.abs().amax().clamp(min=TINY)


def helper(x):
    return floor(x)


def unused(x):
    return x + 1e-9


class Layer:
    def forward(self, x):
        return self.scale(x)

    def scale(self, x):
        return x * (1 + torch.finfo(x.dtype).tiny)
"""


def sides(tmp_path, reference, floors="def floor(x):\n    return x + 0.5\n"):
    root = tmp_path / "roots"
    (root / "pack").mkdir(parents=True)
    (root / "pack/kernels.py").write_text(KERNELS)
    (root / "pack/floors.py").write_text(floors)
    (root / "pack/reference.py").write_text(reference)
    return root


def reference_with(value):
    return f"class Reference:\n    def reference(self, x):\n        return x.clamp(min={value})\n"


def line_in(text, part):
    return next(n for n, line in enumerate(text.split("\n"), 1) if part in line)


@pytest.mark.parametrize(
    "value, status, native_only, contract_only",
    [
        ("1e-10", "differ", ["1e-30"], ["1e-10"]),
        ("1e-30", "same", [], []),
        ("0.5", "unread", ["1e-30"], []),
    ],
)
def test_a_floor_that_the_other_side_has_not_is_found(tmp_path, value, status, native_only, contract_only):
    root = sides(tmp_path, reference_with(value))
    got = constants.compare(
        [root], "pack.kernels", line_in(KERNELS, "return helper(x)"), [("pack.reference", "Reference")]
    )
    assert (got["status"], got["native_only"], got["contract_only"]) == (status, native_only, contract_only)


def test_constants_are_followed_through_calls_methods_and_base_references(tmp_path):
    floors = "EPS = 1e-12\n\n\ndef floor(x):\n    return x + EPS\n"
    base_of = "class Base:\n    def floor(self):\n        return 1e-12\n\n\nclass Reference:\n    pass\n"
    root = sides(tmp_path, base_of, floors)
    references = [("pack.reference", "Reference"), ("pack.reference", "Base")]
    got = constants.compare([root], "pack.kernels", line_in(KERNELS, "return helper(x)"), references)
    assert sorted(got["native"]) == ["1e-12", "1e-30"] and got["native_only"] == ["1e-30"]
    method = constants.compare([root], "pack.kernels", line_in(KERNELS, "return self.scale(x)"), references)
    assert sorted(method["native"]) == ["finfo.tiny"]


def test_neither_side_having_a_constant_is_none_and_what_is_not_called_is_not_counted(tmp_path):
    root = sides(tmp_path, "class Reference:\n    def reference(self, x):\n        return x\n")
    got = constants.compare(
        [root], "pack.kernels", line_in(KERNELS, "return floor(x)"), [("pack.reference", "Reference")]
    )
    assert got["status"] == "none"


@pytest.mark.parametrize(
    "module, part, references",
    [
        ("pack.kernels", "import torch", [("pack.reference", "Reference")]),
        ("pack.absent", "return helper(x)", [("pack.reference", "Reference")]),
        ("pack.kernels", "return helper(x)", [("pack.reference", "Other")]),
        ("pack.kernels", "return helper(x)", []),
    ],
)
def test_a_side_that_cannot_be_read_is_unchecked(tmp_path, module, part, references):
    root = sides(tmp_path, reference_with("1e-10"))
    got = constants.compare([root], module, line_in(KERNELS, part), references)
    assert got["status"] == "unchecked" and got["why"]


def test_the_checker_records_the_constants_of_the_call_site_and_of_the_contract(tmp_path, monkeypatch):
    floored = "def mm(x, weight):\n    return x.clamp(min=1e-30) @ weight.T\n\n\n" + MODEL.replace(
        "return mm(x, weight)", "return mm(x.clamp(min=1e-30), weight)"
    )
    w = World(tmp_path, model=floored)
    (w.tree / "aklr/plugins/sglang/reference.py").write_text(reference_with("1e-10"))
    answer = MISSING | {"call_site": SITE | {"line": line_in(floored, "return mm(x.clamp")}}
    got = check.constants_of(w.opened(), answer)
    assert (got["status"], got["native_only"], got["contract_only"]) == ("differ", ["1e-30"], ["1e-10"])


def test_a_tree_without_a_registry_leaves_the_constants_unchecked(tmp_path, monkeypatch):
    w = World(tmp_path)
    monkeypatch.undo()
    got = check.constants_of(w.opened(), MISSING)
    assert got["status"] == "unchecked" and "registry" in got["why"]


@pytest.mark.parametrize(
    "said, held",
    [
        ({"constants": {"status": "none"}}, False),
        ({"constants": {"status": "same"}}, False),
        ({"constants": {"status": "differ"}}, True),
        ({"constants": {"status": "unread"}}, True),
        ({"constants": {"status": "unchecked"}}, True),
        ({"constants": None}, True),
    ],
)
def test_constants_that_differ_or_were_not_read_hold_a_question(said, held):
    got = check.dispatched_as({"verdict": "route_missing", "plugin_rule": "ok"} | TOLD | said)
    assert got["dispatch"]["holds"] == (["constants"] if held else [])
    assert got["verdict"] == "route_missing"


def test_a_floor_of_the_contract_alone_was_not_read_on_the_other_side(tmp_path):
    root = sides(tmp_path, reference_with("1e-10"))
    got = constants.compare(
        [root], "pack.kernels", line_in(KERNELS, "return floor(x)"), [("pack.reference", "Reference")]
    )
    assert (got["status"], got["native_only"], got["contract_only"]) == ("unread", [], ["1e-10"])


def test_every_listed_entry_of_a_run_carries_its_constants(tmp_path):
    told = {k: v for k, v in TOLD.items() if k != "constants"}
    got = World(tmp_path).one(DECLINED | told)
    # the sampled kernel has no source that is read, so none is only none seen; what AKLR launched is not native code
    assert got["verdict"] == "declined" and got["constants"]["status"] == "none_seen"
    assert got["constants"]["unread_kernels"] == {"handed_back_mm": "sources not given"}
    assert "constants" not in got["dispatch"]["holds"]


def test_a_definition_is_read_however_deep_it_lies_and_whatever_way_reaches_it_first(tmp_path):
    chain = "".join(f"def f{n}(x):\n    return f{n + 1}(x)\n\n\n" for n in range(8))
    text = "def native(x):\n    return f6(x) + f0(x)\n\n\n" + chain + "def f8(x):\n    return x + 1e-12\n"
    root = sides(tmp_path, reference_with("0.5"))
    (root / "pack/chain.py").write_text(text)
    got = constants.compare([root], "pack.chain", 2, [("pack.reference", "Reference")])
    assert sorted(got["native"]) == ["1e-12"]


BRANCHES = """import torch


def project(x, w, mode):
    if mode == "packed":
        return packed(x, w)
    if mode is not None:
        if mode == "fp8":
            return quantized(x, w)
    return torch.matmul(x, w)


def quantized(x, w):
    return torch.matmul(x.clamp(min=1e-6), w)


def packed(x, w):
    return w.apply(x.clamp(min=1e-7))


def either(x, w, small):
    if small:
        y = torch.mm(x, w)
    else:
        y = plain(x.clamp(min=1e-9), w)
    return y


def plain(x, w):
    return x @ w


def looped(x, w):
    for one in x:
        if one.any():
            y = torch.mm(one, w)
        else:
            y = plain(one.clamp(min=1e-9), w)
    return y


def tried(x, w):
    try:
        if x.any():
            return plain(x.clamp(min=1e-9), w)
    except RuntimeError:
        pass
    return torch.mm(x, w)


def carries_on(x, w):
    if x.any():
        x = x.clamp(min=1e-9)
    return torch.mm(x, w)


def early(x, w):
    if x.ndim == 2:
        return fused(x, w)
    return plain(x.clamp(min=1e-9), w)


def fused(x, w):
    return torch.mm(x, w)


def guarded(x, w):
    try:
        if x.ndim == 2:
            return fused(x, w)
    except RuntimeError:
        pass
    return plain(x.clamp(min=1e-9), w)
"""


@pytest.mark.parametrize(
    "function, called, read, skipped",
    [
        ("project", ["matmul"], [], 2),
        ("project", [], ["1e-06", "1e-07"], 0),
        ("project", ["nowhere"], ["1e-06", "1e-07"], 0),
        ("project", ["matmul", "nowhere"], ["1e-06", "1e-07"], 0),
        ("project", ["matmul", "packed"], ["1e-06", "1e-07"], 0),
        ("either", ["mm"], [], 1),
        ("looped", ["mm"], ["1e-09"], 0),
        ("tried", ["mm"], ["1e-09"], 0),
        ("carries_on", ["mm"], ["1e-09"], 0),
        ("early", ["fused"], [], 1),
        ("guarded", ["fused"], ["1e-09"], 0),
    ],
)
def test_only_a_branch_that_the_sampled_calls_cannot_have_taken_is_left_out(
    tmp_path, function, called, read, skipped
):
    root = sides(tmp_path, "class Reference:\n    def reference(self, x):\n        return x\n")
    (root / "pack/branches.py").write_text(BRANCHES)
    got = constants.compare(
        [root],
        "pack.branches",
        line_in(BRANCHES, f"def {function}("),
        [("pack.reference", "Reference")],
        called,
    )
    assert (sorted(got["native"]), len(got["not_run"])) == (read, skipped)


@pytest.mark.parametrize(
    "stacks, called",
    [
        ([(1, "<built-in method matmul of type object at 0x7f>")], {"matmul"}),
        ([(1, "_fp8_matmul"), (1, "Module.forward"), (None, "unrelated")], {"_fp8_matmul", "forward"}),
        ([(1, "matmul"), (0, "below the function")], set()),
    ],
)
def test_what_the_function_called_is_read_off_the_stacks_through_it(monkeypatch, stacks, called):
    frames = [{"at": at, "frames": [{"function": name}, {"function": "native"}]} for at, name in stacks]
    pack = type("Pack", (), {"items": {"h1": {"stacks": frames}}})()
    monkeypatch.setattr(check, "through", lambda pack, site, stack: stack["at"])
    assert check.called_from(pack, {"covers": ["h1"], "call_site": {}}) == called


@pytest.mark.parametrize(
    "said, says",
    [
        ({"status": "none"}, "does not show that the two sides agree"),
        ({"status": "same"}, "does not show that the two sides agree"),
        ({"status": "none", "not_run": ["m.py:3-4"]}, "a route has to hand such calls back"),
    ],
)
def test_that_no_constant_differs_is_not_said_as_agreement(said, says):
    assert says in merge.constants_line({"constants": said})


def one_side(tmp_path, native, value="1e-10", **more):
    """The comparison of ``native``'s first function with a reference that floors at ``value``."""
    root = sides(tmp_path, reference_with(value))
    (root / "pack/native.py").write_text(native)
    line = line_in(native, "def native(")
    return constants.compare([root], "pack.native", line, [("pack.reference", "Reference")], **more)


@pytest.mark.parametrize(
    "call, parameters, used, unused",
    [
        ("norm(x, floor=e)", "x, floor=1e-6", False, True),
        ("norm(x, e)", "x, floor=1e-6", False, True),
        ("norm(x)", "x, floor=1e-6", True, False),
        ("norm(x, **e)", "x, floor=1e-6", True, False),
        ("norm(x, e)", "x, *, floor=1e-6", True, False),
        ("norm(x, floor=e) + norm(x)", "x, floor=1e-6", True, False),
    ],
)
def test_a_default_that_every_call_replaces_is_not_compared(tmp_path, call, parameters, used, unused):
    native = (
        f"def native(x, e):\n    return {call}\n\n\ndef norm({parameters}):\n    return x.clamp(min=floor)\n"
    )
    got = one_side(tmp_path, native)
    assert (("1e-06" in got["native"]), ("1e-06" in got["not_used"]["native"])) == (used, unused)
    # one side's floor that the other cannot be using differs; a floor that may not be used does not say so
    assert got["status"] == ("unread" if unused or "**" in call else "differ")


def test_a_default_of_the_function_at_the_call_site_may_be_replaced_by_its_caller(tmp_path):
    got = one_side(tmp_path, "def native(x, floor=1e-6):\n    return x.clamp(min=floor)\n")
    assert got["status"] == "unread" and got["maybe"]["native"] == ["1e-06"]


@pytest.mark.parametrize(
    "body, value, status",
    [
        ("x.clamp(min=1e-6)", "1e-10", "differ"),
        ("torch.clamp(x, 1e-6)", "1e-10", "differ"),
        ("torch.maximum(x, 1e-6)", "1e-10", "differ"),
        # an epsilon added under a root is no floor: each is compared with its own kind
        ("x * (x + 1e-6).rsqrt()", "1e-10", "unread"),
        ("x * (x + 1e-10).rsqrt()", "1e-10", "unread"),
        # where the source does not say what a constant is for, the same value on the other side is it
        ("keep(x, 1e-10)", "1e-10", "same"),
        ("keep(x, 1e-6)", "1e-10", "unread"),
    ],
)
def test_only_constants_of_one_purpose_differ(tmp_path, body, value, status):
    got = one_side(tmp_path, f"import torch\n\n\ndef native(x, keep):\n    return {body}\n", value)
    assert got["status"] == status


GATED = """def native(self, x):
    if self.wide:
        return helper(x)
    if not self.layer.kind > 1:
        x = x.clamp(min=1e-7)
    return x.clamp(min=1e-10)


def helper(x, floor=1e-12):
    return x.clamp(min=floor)


def renews(self, x):
    self.wide = x.any()
    if self.wide:
        return helper(x)
    return x.clamp(min=1e-10)
"""


@pytest.mark.parametrize(
    "recorded, status, read",
    [
        ({}, "unread", ["1e-07", "1e-10", "1e-12"]),
        ({"self.wide": [False]}, "unread", ["1e-07", "1e-10"]),
        ({"self.wide": [False, True]}, "unread", ["1e-07", "1e-10", "1e-12"]),
        ({"self.wide": [True]}, "differ", ["1e-07", "1e-10", "1e-12"]),
        ({"self.wide": [False], "self.layer.kind": [4, 2]}, "same", ["1e-10"]),
        ({"self.wide": [False], "self.layer.kind": [0]}, "differ", ["1e-07", "1e-10"]),
    ],
)
def test_a_branch_that_the_recorded_attributes_close_is_not_read(tmp_path, recorded, status, read):
    got = one_side(tmp_path, GATED, recorded=recorded)
    assert (got["status"], sorted(got["native"])) == (status, read)
    assert set(got["not_used"]["native"]) == {"1e-07", "1e-10", "1e-12"} - set(read)


def test_what_the_function_assigns_itself_is_not_taken_from_the_record(tmp_path):
    root = sides(tmp_path, reference_with("1e-10"))
    (root / "pack/native.py").write_text(GATED)
    line = line_in(GATED, "def renews(")
    references = [("pack.reference", "Reference")]
    got = constants.compare([root], "pack.native", line, references, recorded={"self.wide": [False]})
    assert sorted(got["native"]) == ["1e-10", "1e-12"] and not got["not_run"]


def test_the_values_read_by_a_route_stand_for_the_attributes_of_the_function(tmp_path):
    w = World(tmp_path)
    route = (
        "def route(attn, x):\n    return attn.wide or attn.kind or x.wide\n\n\ndef other(attn):\n    pass\n"
    )
    (w.tree / "aklr/plugins/sglang/routes.py").write_text(route)
    pack = w.opened()

    def read(expression, *values, **more):
        said = [{"value": v} for v in values]
        return {"kind": "attribute", "expr": expression, "values": said, "missing": None} | more

    reads = [
        read("attn.wide", False),
        read("attn.kind", 4),
        read("x.wide", True),
        read("attn.dtype", {"dtype": "bfloat16"}),
        read("attn.gone", False, missing={"all": 1}),
    ]
    held = {"kind": "route", "file": "aklr/plugins/sglang/routes.py", "line": 1, "truncated": {"all": 0}}
    held |= {"target": ["sgl.model.Layer.forward"], "groups": [{"reads": reads}]}
    pack.recorded = {"routes": [held]}
    code = ast.parse("class Layer:\n    def forward(self, x):\n        return x\n")
    function, owner = constants.function_holding(code, 3)
    assert check.recorded_of(pack, "sgl.model", function, owner) == {"self.wide": [False], "self.kind": [4]}
    assert check.recorded_of(pack, "sgl.other", function, owner) == {}


def aiter_repository(tmp_path, kernel, more=()):
    """A repository of an AITER with one compiled kernel, its commit, and the Python files that came with a sample."""
    repository = tmp_path / "aiter_repo"
    (repository / "aiter").mkdir(parents=True)
    (repository / "csrc").mkdir()
    (repository / "aiter/ops.py").write_text("def ops():\n    return 1\n")
    (repository / "csrc/floor.h").write_text(
        "namespace a {\ninline constexpr float kAmaxFloor = 1e-10f;\n}\n"
    )
    (repository / "csrc/quant.cu").write_text(kernel)
    for name, data in dict(more).items():
        (repository / name).parent.mkdir(parents=True, exist_ok=True)
        (repository / name).write_bytes(data)
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"}
    for name in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        env[name] = "a"
    for name in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        env[name] = "a@b"

    def git(*arguments):
        return subprocess.run(
            ["git", "-C", str(repository), *arguments], env=env, check=True, capture_output=True
        )

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "one")
    commit = git("rev-parse", "HEAD").stdout.decode().strip()
    held = tmp_path / "sampled"
    (held / "aiter").mkdir(parents=True)
    (held / "aiter/ops.py").write_text("def ops():\n    return 1\n")
    (held / "aiter/_version.py").write_text("version = 'generated'\n")
    return repository, commit, held


KERNEL = """// the floor of 1e-30f in a comment is none
template <typename T>
__global__ void quant(T* out, const float* in, float eps)
{
    float amax = a::kAmaxFloor;
    for(int i = 0; i < 4; ++i)
        amax = max(amax, in[i]);
    if constexpr(sizeof(T) == 1)
    {
        amax = max(amax, 1e-7f);
    }
    out[0] = rsqrtf(amax + eps);
}

void launch(float* out, const float* in)
{
    quant<float>(out, in, 1e-5f);
}
"""
SYMBOL = "_ZN1a5quantIfEEvPT_PKff"


def test_the_constants_of_a_sampled_kernel_are_read_from_the_sampled_commit(tmp_path):
    repository, commit, held = aiter_repository(tmp_path, KERNEL)

    def git(*arguments):
        return check.git_in(repository, *arguments)

    got, read = constants_cpp.read([SYMBOL, "_ZN2ck9elsewhereEv"], held, git, commit)
    assert [(o["value"], o["purpose"], o["use"]) for o in got] == [
        ("1e-07", "floor", "maybe"),
        ("1e-10", "floor", "used"),
    ]
    assert read["read"] == {"quant": ["csrc/quant.cu:4"]} and read["not_found"] == ["elsewhere"]
    # the floor that only the contract has in Python is the sampled kernel's
    floorless = "def native(x, quant):\n    return quant(x)\n"
    assert one_side(tmp_path, floorless)["status"] == "unread"
    assert one_side(tmp_path / "with", floorless, compiled=got)["status"] == "unread"
    assert one_side(tmp_path / "only", floorless, compiled=got[1:])["status"] == "same"
    # a working copy that was changed is not what is read
    (repository / "csrc/quant.cu").write_text(KERNEL.replace("kAmaxFloor", "1e-4f"))
    assert constants_cpp.read([SYMBOL], held, git, commit)[0] == got


# a fused step that the template's arguments build in or leave out
TEMPLATED = """template <typename T, bool FUSE=true, bool PLAIN=false, int ROWS=1>
__global__ void fused(T* out, const float* in)
{
    if constexpr(FUSE)
    {
        out[0] = max(in[0], 1e-10f);
    }
    else
    {
        out[0] = max(in[0], 1e-8f);
    }
    if constexpr(!PLAIN)
    {
        out[1] = max(in[1], 1e-7f);
        if(in[2] > 0)
            out[2] = max(in[2], 1e-6f);
    }
}
"""


@pytest.mark.parametrize(
    "symbols, uses",
    [
        (
            ["void a::fused<float, false, false, 1>(float*, float const*)"],
            ["unused", "used", "used", "maybe"],
        ),
        (
            ["void a::fused<float, true, true, 1>(float*, float const*)"],
            ["used", "unused", "unused", "unused"],
        ),
        # sampled with either argument: what it decides may be either
        (
            [
                "void a::fused<float, true, false, 1>(float*, float const*)",
                "void a::fused<float, false, false, 1>(float*, float const*)",
            ],
            ["maybe", "maybe", "used", "maybe"],
        ),
        (["_Z5fusedIfEvPfPKf"], ["maybe", "maybe", "maybe", "maybe"]),  # the symbol shows no arguments
    ],
)
def test_what_the_template_arguments_leave_out_is_not_counted(tmp_path, symbols, uses):
    repository, commit, held = aiter_repository(tmp_path, TEMPLATED)
    got = constants_cpp.read(symbols, held, lambda *a: check.git_in(repository, *a), commit)[0]
    by_value = {o["value"]: o["use"] for o in got}
    assert [by_value[v] for v in ("1e-10", "1e-08", "1e-07", "1e-06")] == uses


def test_compiled_code_is_read_only_at_the_commit_that_was_sampled(tmp_path):
    repository, commit, held = aiter_repository(tmp_path, KERNEL)

    def git(*arguments):
        return check.git_in(repository, *arguments)

    assert "cannot be read" in constants_cpp.read([SYMBOL], held, git, "0" * 40)[1]["why"]
    assert "no AITER source came" in constants_cpp.read([SYMBOL], tmp_path / "none", git, commit)[1]["why"]
    assert "no AITER source came" in constants_cpp.read([SYMBOL], None, git, commit)[1]["why"]
    (held / "aiter/ops.py").write_text("def ops():\n    return 2\n")
    got, read = constants_cpp.read([SYMBOL], held, git, commit)
    assert not got and "is not commit" in read["why"] and "aiter/ops.py" in read["why"]


@pytest.mark.parametrize(
    "symbol, name",
    [
        (SYMBOL, "quant"),
        ("_Z6quantsPf", "quants"),
        ("void a::quant<float, 16>(float*, float const*)", "quant"),
        ("_up", "_up"),
        ("aten::copy_", "copy_"),
    ],
)
def test_the_function_of_a_kernel_is_read_off_its_symbol(symbol, name):
    assert constants_cpp.function_of(symbol) == name


def test_the_entries_of_one_takeover_have_their_constants_read_over_all_they_cover(monkeypatch):
    asked = []

    def constants_of(pack, answer):
        asked.append(answer["covers"])
        return {"status": "same"}

    monkeypatch.setattr(merge.check, "constants_of", constants_of)

    def entry(name, covers, contract="c@1.0"):
        said = {"id": name, "covers": covers, "call_site": SITE, "takeover": {"contract": contract}}
        told = TOLD | {"constants": {"status": "unread"}, "verdict": "route_missing", "plugin_rule": "ok"}
        return check.dispatched_as(told | said)

    entries = [entry("a", ["h2"]), entry("b", ["h1"]), entry("c", ["h3"], "d@1.0")]
    merge.read_together(None, entries)
    assert asked == [["h1", "h2"]]
    assert [e["constants"]["status"] for e in entries] == ["same", "same", "unread"]
    assert ["constants" in e["dispatch"]["holds"] for e in entries] == [False, False, True]


# a kernel with a floor in what it calls, an epsilon by default and a constant of its module; one that calls what it is
# handed; and the function that launches
TRITON = """import triton
import triton.language as tl

EPS = 1e-12


@triton.jit
def _floor(x):
    return tl.maximum(x, 1e-10)


@triton.jit(launch_metadata=None)
def _scale_kernel(X, FUSE: tl.constexpr, eps: tl.constexpr = 1e-6):
    x = _floor(tl.load(X)) + EPS
    tl.store(X, x.to(tl.float32) / tl.sqrt(x + eps))


@triton.jit
def _fused_kernel(X, activation):
    tl.store(X, activation(tl.load(X)))


def host(x):
    return _scale_kernel[(1,)](x, True)
"""


def test_a_triton_kernel_is_read_from_the_sampled_sources(tmp_path):
    (tmp_path / "eng").mkdir()
    (tmp_path / "eng/kernels.py").write_text(TRITON)
    sampled = ["_scale_kernel_FUSE_1_cache_modifier_CG", "_fused_kernel", "host", "Cijk_Ailk"]
    got, said = constants_triton.read(sampled, constants_triton.index([tmp_path]))
    assert sorted((o["value"], o["purpose"]) for o in got) == [
        ("1e-06", "epsilon"),
        ("1e-10", "floor"),
        ("1e-12", "epsilon"),
    ]
    assert list(said["read"]) == ["_scale_kernel"] and said["rest"] == ["host", "Cijk_Ailk"]
    # what it is handed to call is not read, so neither is the kernel
    assert said["unread"] == {"_fused_kernel": "source not read"}


# kernels that Triton names by what their ``repr`` was built with, or by an argument of the launch
NAMED = """import triton
from eng.naming import make_repr

_reduce_repr = make_repr("_reduce_base", ["SIZE"], name_key="NAME")


@triton.jit(repr=_reduce_repr)
def _reduce(x, SIZE: tl.constexpr, NAME: tl.constexpr = "_reduce_base"):
    return x / (x + 1e-10)


@triton.jit
def _taken(x):
    return x + 1e-7


def launch(x):
    _reduce[(1,)](x, SIZE=8, NAME="_other_reduce")
"""
ELSEWHERE = """from eng.kernels import _reduce


def launch(x):
    _reduce[(1,)](x, SIZE=8, NAME="_taken")
"""


def test_a_triton_kernel_is_found_by_the_names_it_is_compiled_under(tmp_path):
    (tmp_path / "eng").mkdir()
    (tmp_path / "eng/naming.py").write_text("def make_repr(base, keys, name_key=None):\n    return base\n")
    (tmp_path / "eng/kernels.py").write_text(NAMED)
    indexed = constants_triton.index([tmp_path])
    for symbol in ("_reduce_base_SIZE_8", "_other_reduce_SIZE_8", "_reduce"):
        got, said = constants_triton.read([symbol], indexed)
        assert [o["value"] for o in got] == ["1e-10"] and not said["unread"] and not said["rest"]
    assert constants_triton.read(["_launched_by_nothing_SIZE_8"], indexed)[1]["rest"]
    # a name that a launch gives away from another module, and that is a kernel's own as well: both are read
    (tmp_path / "eng/launches.py").write_text(ELSEWHERE)
    got, said = constants_triton.read(["_taken"], constants_triton.index([tmp_path]))
    assert sorted((o["value"], o["use"]) for o in got) == [("1e-07", "maybe"), ("1e-10", "maybe")]
    assert len(said["read"]["_taken"]) == 2


# a kernel whose ``repr`` writes its constants into the symbol, one of which switches off a call of what it is handed
SWITCHED = """import triton
from eng.naming import make_repr

_gated_repr = make_repr("_gated", ["SIZE", "use_act"])


@triton.jit(repr=_gated_repr)
def _gate(x, act, SIZE: tl.constexpr, use_act: tl.constexpr):
    if use_act:
        x = act(x)
    return x


@triton.jit(repr=_gated_repr)
def _rebound(x, act, SIZE: tl.constexpr, use_act: tl.constexpr):
    use_act = SIZE > 4
    if use_act:
        x = act(x)
    return x
"""


@pytest.mark.parametrize(
    "symbol, read",
    [
        ("_gated_SIZE_8_use_act_0", False),  # two kernels are compiled under it, and one rebinds the flag
        ("_gated_SIZE_8_use_act_1", False),
        ("_gated", False),  # the symbol does not say
        ("_gated_use_act_0_SIZE_8", False),  # not in the order that the ``repr`` writes
    ],
)
def test_a_flag_in_the_symbol_is_taken_only_where_the_symbol_says_it(tmp_path, symbol, read):
    (tmp_path / "eng").mkdir()
    (tmp_path / "eng/kernels.py").write_text(SWITCHED)
    _, said = constants_triton.read([symbol], constants_triton.index([tmp_path]))
    assert (symbol not in said["unread"]) is read and not said["rest"]


def test_what_a_false_flag_switches_off_is_not_a_call_that_has_to_be_followed(tmp_path):
    (tmp_path / "eng").mkdir()
    (tmp_path / "eng/kernels.py").write_text(
        SWITCHED.partition("\n\n@triton.jit(repr=_gated_repr)\ndef _rebound")[0]
    )
    indexed = constants_triton.index([tmp_path])
    for symbol, read in (
        ("_gated_SIZE_8_use_act_0", True),
        ("_gated_SIZE_8_use_act_1", False),
        ("_gated", False),
    ):
        _, said = constants_triton.read([symbol], indexed)
        assert (symbol not in said["unread"]) is read and not said["rest"]


def test_only_a_kernel_that_is_shown_to_have_no_source_is_binary_only(tmp_path):
    more = {"hsa/gemm/packed.co": b"\x7fELF\x00packed_gemm_4x4\x00"}
    repository, commit, _ = aiter_repository(tmp_path, KERNEL, more)

    def git(*arguments):
        return check.git_in(repository, *arguments)

    assert constants_cpp.why_unread("Cijk_Ailk_Bljk") == "binary only"
    assert constants_cpp.why_unread("packed_gemm_4x4") == "sources not given"
    assert constants_cpp.why_unread("packed_gemm_4x4", git, commit) == "binary only"
    assert constants_cpp.why_unread("quant", git, commit) == "source not read"
    assert constants_cpp.why_unread("void a::other<float>()", git, commit) == "source not read"


@pytest.mark.parametrize(
    "floor, value, read, unread",
    [
        ("1e-10", "1e-10", "same", "unread"),
        (None, "0.5", "none", "none_seen"),
        ("1e-12", "1e-10", "differ", "differ"),
        (None, "1e-10", "unread", "unread"),
    ],
)
def test_sides_are_not_said_to_agree_over_a_kernel_that_was_not_read(tmp_path, floor, value, read, unread):
    body = f"x.clamp(min={floor})" if floor else "x"
    native = f"def native(x):\n    return {body}\n"
    assert one_side(tmp_path / "read", native, value)["status"] == read
    kernels = {"k": "source not read"}
    got = one_side(tmp_path / "unread", native, value, unread_kernels=kernels)
    assert got["status"] == unread and got["unread_kernels"] == kernels


def test_the_kernels_that_were_not_read_are_said_with_why():
    kernels = {"b_kernel": "source not read", "a_kernel": "source not read", "Cijk_x": "binary only"}
    none = merge.constants_line({"constants": {"status": "none_seen", "unread_kernels": kernels}})
    assert "none seen on either side" in none
    assert "binary only: Cijk_x; source not read: a_kernel, b_kernel" in none
    row = {"purpose": "floor", "native_only": [], "contract_only": []}
    said = {"status": "unread", "unread": [row], "unread_kernels": kernels}
    assert "kernel bodies not read (binary only: Cijk_x" in merge.constants_line({"constants": said})
