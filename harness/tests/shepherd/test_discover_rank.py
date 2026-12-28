"""What must never be handed out, what comes first, and that nothing an agent wrote can act on GitHub."""

import hashlib
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

RANK = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/discover/campaign/rank"
sys.path.insert(0, str(RANK))
import contract_facts  # noqa: E402
import overview  # noqa: E402
import rank  # noqa: E402

SITE = {"file": "sglang/srt/m.py", "line": 7, "function": "M.forward"}


def question(name, covers, share=0.01, ready="ready", review=True, **more):
    one = {
        "id": f"g1:{name}",
        "verdict": "route_missing",
        "covers": covers,
        "call_site": SITE,
        "args": [{"name": "x", "shape": [240, 5120], "dtype": "bfloat16"}],
        "takeover": {"contract": "gemm@1.0", "params": {"a": "x"}, "change": "attach a route"},
        "after_wiring": ready,
        "why": "it is a gemm",
        "cost": "one route",
        "risk": "none known",
        "not_served_because": {"says": "no route hangs here", "file": "sglang/srt/m.py", "line": 7},
        "plugin_rule": "ok",
        "plugin_rule_basis": "it calls no aiter",
    } | more.pop("one", {})
    out = {"id": name, "verdict": "route_missing", "covers": covers, "share": share, "after_wiring": ready}
    out |= {"dispatch": {"to": "suggest", "holds": [], "said": []}, "originals": [one]}
    return out | {"review": {"stands": review, "reason": "read the source", "by": "r1"}} | more


ARGS = [{"name": "x", "shape": [240, 5120], "dtype": "bfloat16"}]


def comparison(native=0.02, aklr=0.02, **more):
    """Both kernels' errors for the call of ``question``, the kernel of AKLR no less exact."""
    sides = {k: v if isinstance(v, dict) else {"out": v} for k, v in (("native", native), ("aklr", aklr))}
    said = {
        "contract": "gemm@1.0",
        "params": {"a": "x"},
        "args": ARGS,
        "inputs": "seed 0",
        "reference": "fp32",
    }
    return said | {"source": "errors.json", "errors": {"max_abs": sides, "mean_abs": sides}} | more


SHOWN = {f"g1:Q{n}": comparison() for n in range(60)}


@pytest.fixture
def world(tmp_path):
    # the lists are looked at apart from the accuracy: a kernel that exists was compared unless a test says otherwise
    contracts = {"gemm@1.0": {"outputs": ["out"], "optional": [], "written_in_place": [], "bounds": []}}
    pack = tmp_path / "pack"
    (pack / "items").mkdir(parents=True)
    frames = [
        {
            "rel": "aiter/ops/gemm.py",
            "file": "/x/aiter/ops/gemm.py",
            "line": 3,
            "function": "mm",
            "package": "aiter",
        },
        {"rel": SITE["file"], "file": "/x/m.py", "line": 7, "function": "M.forward", "package": "sglang"},
        {"rel": "torch/nn/module.py", "file": "/t", "line": 1, "function": "call", "package": "torch"},
        {"rel": "sglang/srt/run.py", "file": "/x/run.py", "line": 9, "function": "step", "package": "sglang"},
    ]
    # of a 1000 us step with a 4 us floor: 4 x 5 us gains 0.4 %, 1 x 40 us gains 3.6 %, 5 us alone 0.1 %, 4 us none
    times = {"h1": (20.0, 5.0), "h2": (40.0, 40.0), "h3": (4.0, 4.0), "h4": (4.9, 4.9), "h5": (6.0, 6.0)}
    for i in times:
        (pack / "items" / f"{i}.json").write_text(json.dumps({"id": i, "stacks": [{"frames": frames}]}))
    items = {i: {"us_per_step": a, "one_launch_us_median": b} for i, (a, b) in times.items()}
    (pack / "time.json").write_text(
        json.dumps({"step_us_median": 1000.0, "launch_floor_us": 4.0, "items": items})
    )

    def run(*questions, about=None, compared=SHOWN, extra=(), **more):
        merged = tmp_path / "merged.json"
        merged.write_text(json.dumps({"questions": list(questions), "conflicts": [], "near": []} | more))
        out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
        said = tmp_path / "about.json"
        said.write_text(json.dumps(about or {}))
        command = ["--pack", str(pack), "--merged", str(merged), "--out", str(out), "--about", str(said)]
        for name, held in (("contracts", contracts), ("compared", compared)):
            if held is not None:
                (tmp_path / f"{name}.json").write_text(json.dumps(held))
                command += [f"--{name}", str(tmp_path / f"{name}.json")]
        assert rank.main([*command, *extra]) == 0
        return json.loads((out / "ranked.json").read_text()), (out / "report.md").read_text()

    run.pack, run.contracts = pack, contracts
    return run


def ids(got, which):
    return [q["id"] for q in got[which]]


def test_the_bound_leaves_out_the_launch_floor(world):
    got, _ = world(question("Q1", ["h1"]), question("Q2", ["h2"], ready="needs_points"))
    assert got["reuse"][0]["gain_bound_of_step"] == pytest.approx(0.02 * (1 - 4 / 5))
    assert got["kernel"][0]["gain_bound_of_step"] == pytest.approx(0.04 * (1 - 4 / 40))


def test_what_cannot_gain_a_thousandth_of_the_step_is_low_and_items_of_one_question_add_up(world):
    got, _ = world(question("Q3", ["h3"]), question("Q4", ["h4"]), question("Q5", ["h5", "h4"]))
    assert ids(got, "low") == ["Q4", "Q3"] and ids(got, "reuse") == ["Q5"]


@pytest.mark.parametrize(
    "more, hold",
    [
        ({"review": None}, "not_confirmed"),
        ({"review": False}, "not_confirmed"),
        ({"dispatch": {"to": "hold", "holds": ["replaces_aiter"], "said": []}}, "replaces_aiter"),
        ({"dispatch": {"to": "hold", "holds": ["numeric_difference"], "said": []}}, "numeric_difference"),
        ({"dispatch": None}, "rule_unread"),
    ],
)
def test_nothing_disputed_or_unconfirmed_is_suggested(world, more, hold):
    got, text = world(question("Q2", ["h2"], **more))
    assert got["suggested"] == 0 and ids(got, "hold") == ["Q2"] and hold in got["hold"][0]["holds"]
    assert "has nothing to hand out" in text and "Why it is on hold" in text


def test_a_question_without_a_review_at_all_is_held(world):
    bare = question("Q2", ["h2"])
    del bare["review"]
    got, _ = world(bare)
    assert ids(got, "hold") == ["Q2"]


def test_a_hold_this_does_not_know_still_holds_and_is_named(world):
    """The checker may learn a reason before the ranking does."""
    held = {"to": "hold", "holds": ["params_incomplete", "new <reason>"], "said": []}
    got, text = world(question("Q2", ["h2"], dispatch=held))
    assert ids(got, "hold") == ["Q2"] and "what every argument of the contract is; new &lt;reason>" in text


def test_a_hold_outranks_a_low_gain(world):
    got, _ = world(question("Q3", ["h3"], review=False))
    assert ids(got, "hold") == ["Q3"] and not got["low"]


def test_the_most_valuable_comes_first(world):
    got, text = world(
        question("Q1", ["h1"]), question("Q9", ["h2"]), question("Q5", ["h5", "h4"], ready="needs_points")
    )
    assert ids(got, "reuse") == ["Q9", "Q1"] and [q["priority"] for q in got["reuse"]] == ["P1", "P2"]
    assert text.index("P1 · Q9") < text.index("P2 · Q1") < text.index("P3 · Q5")


def test_a_question_carries_all_it_is_judged_by(world):
    _, text = world(question("Q2", ["h2"]), about={"Load": "a/b/c"})
    for said in (
        "Upper bound of the gain",
        "It takes",
        "Call site",
        "Arguments",
        "How AKLR takes it",
        "Why it is not served now",
        "Cost",
        "Risk",
        "How to verify",
    ):
        assert f"**{said}" in text or said in text, said
    stack = text.split("```")[1].split("\n")[1:-1]
    assert stack == ["sglang/srt/run.py:9 step", "sglang/srt/m.py:7 M.forward", "aiter/ops/gemm.py:3 mm"]
    assert "Load: a/b/c" in text


def test_a_declined_route_shows_the_condition(world):
    one = {
        "verdict": "declined",
        "declines": {"file": "aklr/r.py", "line": 5, "source": "if n > 48:", "values": {"n": 240}},
    }
    _, text = world(question("Q2", ["h2"], one=one) | {"verdict": "declined"})
    assert "`aklr/r.py:5`: the condition `if n > 48:` does not let it through (n = 240)" in text


def test_no_text_of_an_agent_mentions_or_marks_up(world):
    bad = "ping @someone <script>x</script> ![i](http://x)\n# head"
    _, text = world(question("Q2", ["h2"], one={"why": bad, "cost": bad, "risk": bad}))
    assert "@someone" not in text and "<script" not in text and "![" not in text and "\n# head" not in text


def test_the_other_verdicts_are_only_counted(world):
    other = {"id": "Q7", "verdict": "taken_over", "covers": ["h2"], "share": 0.5, "originals": [{}]}
    lost = {"id": "Q8", "verdict": "undecided", "covers": ["h1"], "share": 0.1}
    lost["originals"] = [{"rejected_because": ["no such line"]}]
    got, text = world(other, lost)
    assert (
        got["suggested"] == 0 and "| already served by AKLR | 1 | 50.0% |" in text and "no such line" in text
    )


def test_a_long_report_loses_whole_stacks_not_halves(world):
    many = [question(f"Q{n}", ["h2"], one={"why": "w" * 900}) for n in range(60)]
    _, text = world(*many)
    assert (
        len(text) <= 65536
        and text.count("<details>") == text.count("</details>")
        and "report_full.md" in text
    )


@pytest.mark.parametrize("key", ["step_us_median", "launch_floor_us"])
def test_a_missing_time_stops_it(world, key):
    path = world.pack / "time.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {key: None}))
    with pytest.raises(SystemExit, match=key):
        world(question("Q2", ["h2"]))


def test_shares_are_of_the_baseline_step_where_the_pack_has_one(world):
    path = world.pack / "time.json"
    said = json.loads(path.read_text()) | {"step_from": "baseline", "step_us_baseline": 500.0}
    path.write_text(json.dumps(said))
    ranked = rank.Times(said)
    assert (ranked.step_us, ranked.step_from) == (500.0, "baseline")
    share = ranked.bound(["h2"])[0]
    assert share == pytest.approx(rank.Times(said | {"step_from": "window"}).bound(["h2"])[0] * 2)
    path.write_text(json.dumps(said | {"step_us_baseline": None}))
    with pytest.raises(SystemExit, match="step_us_baseline"):
        world(question("Q2", ["h2"]))


def test_an_item_without_a_time_stops_it(world):
    path = world.pack / "time.json"
    said = json.loads(path.read_text())
    del said["items"]["h2"]["us_per_step"]
    path.write_text(json.dumps(said))
    with pytest.raises(SystemExit, match="h2"):
        world(question("Q2", ["h2"]))


def test_the_list_is_written_once(world, tmp_path):
    world(question("Q2", ["h2"]))
    with pytest.raises(SystemExit, match="written once"):
        rank.main(
            [
                "--pack",
                str(world.pack),
                "--merged",
                str(tmp_path / "merged.json"),
                "--out",
                str(tmp_path / "out0"),
            ]
        )


def test_a_kernel_missing_behind_a_route_that_is_there_is_listed_as_work(world):
    got, text = world(question("Q2", ["h2"], ready=None) | {"verdict": "points_missing"})
    assert ids(got, "kernel") == ["Q2"] and got["suggested"] == 1 and "not given" not in text


def left(needs, status, verdict="route_missing", **row):
    """A question whose entry the check found short of a point."""
    point = {"contract": "gemm@1.0", "axes": {"m": 64, "k": 6144}, "dtypes": {"a": "bfloat16"}}
    point |= {"attrs": {}, "layout": "default", "status": status} | row
    one = {"needs": needs, "points": [point], "points_note": f"as given: no usable point (['{status}'])"}
    one |= {"verdict": verdict, "covers": ["h2"]}
    asked = question("Q2", ["h2"], ready="needs_points", one=one)
    return asked | {"verdict": verdict, "needs": needs}


@pytest.mark.parametrize(
    "needs, status, note",
    [
        (["kernel"], "no_workload", "write a kernel or compile the point"),
        (["measurement"], "not_measured", "measure the kernel"),
        (["faster_kernel"], "not_qualified", "needs a faster kernel, not a measurement"),
    ],
)
@pytest.mark.parametrize("verdict", ["route_missing", "points_missing"])
def test_the_work_left_is_said_by_what_the_schemas_have(world, needs, status, note, verdict):
    measured = (
        {"speedup": 0.905, "threshold": 1.05, "kernels": ["gemm_k"]} if status == "not_qualified" else {}
    )
    got, text = world(left(needs, status, verdict, **measured))
    [listed] = got["kernel"]
    assert listed["needs"] == needs and note in listed["marks"]
    assert "What is left to do" in text and "Once wired" not in text and f"status `{status}`" in text
    assert "axes `" in text and "a kernel, a point or a measurement is missing" not in text
    slow = "measured 0.91 times the native kernel's speed, below the 1.05 it has to reach"
    assert (slow in text) is (status == "not_qualified") is (slow in listed["marks"])
    assert ("the route is there already" in text) is (verdict == "points_missing")


@pytest.mark.parametrize(
    "needs, status, hold",
    [(["accuracy"], "inaccurate", "accuracy_failed"), (["unread"], "schema_unreadable", "points_unread")],
)
def test_a_failed_or_unread_point_hands_nothing_out(world, needs, status, hold):
    got, text = world(left(needs, status))
    assert ids(got, "hold") == ["Q2"] and got["suggested"] == 0
    assert hold in got["hold"][0]["holds"] and status in text


def test_the_native_kernels_a_new_one_is_held_against_are_named(world):
    path = world.pack / "items" / "h2.json"
    item = json.loads(path.read_text()) | {"kernels": [{"name": "native::gemm_kernel"}]}
    path.write_text(json.dumps(item))
    times = world.pack / "time.json"
    said = json.loads(times.read_text())
    said["items"]["h2"]["launches_per_step"] = 3.0
    times.write_text(json.dumps(said))
    _, text = world(left(["kernel"], "no_workload"))
    assert "Native kernels to hold it against (h2): `native::gemm_kernel`" in text
    assert "40 us a step, 40.0 us a launch, 3 launches a step" in text


def test_work_of_two_kinds_is_both_said(world):
    both = left(["kernel"], "no_workload")
    other = left(["faster_kernel"], "not_qualified", speedup=0.9, threshold=1.05)["originals"]
    got, text = world(both | {"originals": both["originals"] + other, "needs": ["faster_kernel", "kernel"]})
    [listed] = got["kernel"]
    assert listed["needs"] == ["faster_kernel", "kernel"]
    assert "write a kernel or compile the point" in listed["marks"]
    assert "needs a faster kernel, not a measurement" in listed["marks"]


@pytest.mark.parametrize(
    "needs, status, kind",
    [
        (["kernel"], "no_workload", "kernel to write"),
        (["measurement"], "not_measured", "measurement needed"),
        (["faster_kernel"], "not_qualified", "faster kernel needed"),
        (["warming"], "not_warmed", "warm-up needed"),
    ],
)
def test_the_tables_call_the_work_by_what_is_left(world, needs, status, kind):
    measured = {"speedup": 0.9, "threshold": 1.05} if status == "not_qualified" else {}
    got, text = world(left(needs, status, **measured))
    assert f"| Q2 | {kind} |" in text and f"(interface reuse 0, {kind} 1)" in text
    assert ("### Kernel needed:" in text) is (needs == ["kernel"])
    assert ("### Not served yet:" in text) is (needs != ["kernel"])
    assert "| kernel needed |" not in text and ", kernel needed " not in text


def test_a_question_that_says_no_more_is_still_called_kernel_needed(world):
    got, text = world(question("Q2", ["h2"], ready="needs_points"))
    assert "| Q2 | kernel needed |" in text and "(interface reuse 0, kernel needed 1)" in text
    assert "### Kernel needed:" in text


@pytest.mark.parametrize("beside, noted", [(None, False), (0.0, False), (3.9, False), (20.0, True)])
def test_time_beside_the_main_stream_is_told(world, beside, noted):
    path = world.pack / "time.json"
    said = json.loads(path.read_text())
    said["items"]["h2"]["off_critical_path"] = beside
    path.write_text(json.dumps(said))
    got, text = world(question("Q2", ["h2"]))
    assert ("beside the main stream" in text) is noted and got["reuse"][0][
        "gain_bound_of_step"
    ] == pytest.approx(0.036)


BEFORE = {
    "id": "Q9",
    "verdict": "points_missing",
    "covers": ["h2"],
    "why": "first said",
    "review": {"stands": False},
}
BEFORE["review"]["reason"] = "first doubted"


def test_a_question_that_changed_and_is_still_disputed_keeps_both_rounds(world):
    asked = question("Q2", ["h2"], review=False, one={"why": "then said"}) | {"earlier": [BEFORE]}
    got, text = world(asked)
    assert ids(got, "hold") == ["Q2"] and {"changed", "not_confirmed"} <= set(got["hold"][0]["holds"])
    assert all(
        said in text for said in ("first said", "first doubted", "then said", "the two rounds disagree")
    )


@pytest.mark.parametrize("became", ["new_contract", "undecided", "waiting"])
def test_it_does_not_leave_the_list_by_becoming_no_question(world, became):
    one = {"id": "g1:A", "verdict": became, "covers": ["h2"], "why": "then said"}
    other = {"id": "Q2", "verdict": became, "covers": ["h2"], "share": 0.5, "originals": [one]}
    got, text = world(other | {"earlier": [BEFORE]})
    assert (
        ids(got, "hold") == ["Q2"] and got["suggested"] == 0 and "first said" in text and "then said" in text
    )
    assert f"| {rank.OTHERS[became]} |" not in text  # counted once
    assert not world(other)[0]["hold"]


def test_only_what_the_change_reaches_counts(world):
    whole = question("Q1", ["h2"])
    got, _ = world(whole | {"reached": {"h2": 0.5}})
    assert got["reuse"][0]["gain_bound_of_step"] == pytest.approx(0.018)
    got, text = world(question("Q5", ["h5", "h4"]) | {"reached": {"h5": 0.1, "h4": 0.1}})
    assert ids(got, "low") == ["Q5"] and "Out of reach" in text and "10% of h5" in text
    assert "Out of reach" not in world(whole | {"reached": {"h2": 1.0}})[1]


def test_the_two_sides_precision_is_shown(world):
    sides = {k: {"says": f"{k} sums in fp32", "file": f"{k}.py", "line": 7} for k in ("native", "aklr")}
    _, text = world(question("Q2", ["h2"], one={"numerics": sides | {"same": True}}))
    assert "**Number formats**: the same" in text and "`aklr.py:7`" in text and "native sums in fp32" in text


SAME = {"native": {"says": "sums in fp32"}, "aklr": {"says": "sums in fp32"}, "same": True}
DIFFERS = {"dispatch": {"to": "hold", "holds": ["numeric_difference"], "said": []}}


@pytest.mark.parametrize(
    "bounds", [[], ["out: SQNR >= 45 dB"]], ids=["bounds of zero", "bounds that allow an error"]
)
@pytest.mark.parametrize("numerics", [{}, {"numerics": SAME}], ids=["said nothing", "said to be the same"])
def test_a_kernel_that_exists_is_compared_with_the_native_one_before_it_is_handed_out(
    world, bounds, numerics
):
    """Neither the contract's bounds nor the word of an answer shows that it is as exact as the native kernel."""
    world.contracts["gemm@1.0"]["bounds"] = bounds
    asked = question("Q2", ["h2"], one=numerics)
    got, text = world(asked, compared=None)
    assert ids(got, "check") == ["Q2"] and (got["suggested"], got["to_compare"]) == (0, 1)
    assert "nobody measured both kernels' errors" in text and "has nothing to hand out" in text
    assert "| P1 | Q2 | compare first |" in text and "only then wire the route" in text
    got, text = world(asked)
    assert ids(got, "reuse") == ["Q2"] and (got["suggested"], got["to_compare"]) == (1, 0)
    assert "Not compared yet" not in text


SAME_ERROR = {"native": {"out": 0.02}, "aklr": {"out": 0.02}}
WORSE = {"native": {"out": 0.02}, "aklr": {"out": 0.0201}}


@pytest.mark.parametrize("metric", ["max_abs", "mean_abs", "mismatches"])
def test_a_kernel_that_is_less_exact_in_any_metric_is_held(world, metric):
    errors = {"max_abs": SAME_ERROR, "mean_abs": SAME_ERROR} | {metric: WORSE}
    got, text = world(question("Q2", ["h2"]), compared={"g1:Q2": comparison(errors=errors)})
    assert ids(got, "hold") == ["Q2"]
    assert got["hold"][0]["holds"]["less_exact"] == f"{metric} of out 0.0201 over 0.02"
    assert f"less exact than the native one ({metric} of out 0.0201 over 0.02)" in text


OTHER_ROWS = [ARGS[0] | {"shape": [48, 5120]}]


@pytest.mark.parametrize(
    "more, says",
    [
        ({"contract": "bmm@1.0"}, "another contract"),
        ({"args": OTHER_ROWS}, "other arguments"),
        ({"args": [ARGS[0] | {"dtype": "float32"}]}, "other arguments"),
        ({"params": {"a": "x", "largest": False}}, "other params"),
        ({"params": None}, "other params"),
        ({"errors": {"mean_abs": SAME_ERROR}}, "needs max_abs and one of"),
        ({"errors": {"max_abs": SAME_ERROR, "mismatches": SAME_ERROR}}, "needs max_abs and one of"),
        (
            {"errors": {"max_abs": SAME_ERROR, "rmse": SAME_ERROR, "sqnr_db": SAME_ERROR}},
            "sqnr_db is no metric",
        ),
        ({"errors": {"max_abs": SAME_ERROR, "rmse": 0}}, "rmse of each of out"),
        ({"inputs": " "}, "does not give its inputs"),
        ({"inputs": [""]}, "does not give its inputs"),
        ({"reference": None}, "does not give its reference"),
        ({"source": ""}, "does not give its source"),
        ({"aklr": {}}, "max_abs of each of out"),
        ({"native": {"out": None}}, "max_abs of each of out"),
        ({"aklr": {"out": float("nan")}}, "max_abs of each of out"),
        ({"aklr": {"out": -1}}, "max_abs of each of out"),
        ({"aklr": {"out": True}}, "max_abs of each of out"),
        ({"absent": ["out"]}, "leaves out out"),
    ],
)
def test_a_comparison_that_shows_nothing_of_this_call_leaves_it_to_compare(world, more, says):
    got, _ = world(question("Q2", ["h2"]), compared={"g1:Q2": comparison(**more)})
    assert ids(got, "check") == ["Q2"] and says in got["check"][0]["not_compared"]


def test_what_a_kernel_writes_in_place_is_compared_like_an_output(world):
    world.contracts["gemm@1.0"] |= {
        "outputs": ["out", "tail"],
        "optional": ["tail"],
        "written_in_place": ["cache"],
    }
    both = {"out": 0.0, "cache": 0.0}
    got, _ = world(question("Q2", ["h2"]), compared={"g1:Q2": comparison(native=both, aklr=both)})
    assert "each of cache, out, tail" in got["check"][0]["not_compared"]
    got, _ = world(
        question("Q2", ["h2"]), compared={"g1:Q2": comparison(native=both, aklr=both, absent=["tail"])}
    )
    assert ids(got, "reuse") == ["Q2"]
    got, _ = world(
        question("Q2", ["h2"]),
        compared={"g1:Q2": comparison(native=both, aklr=both | {"cache": 1.0}, absent=["tail"])},
    )
    assert ids(got, "hold") == ["Q2"]


def test_every_part_of_a_question_is_compared(world):
    asked = question("Q2", ["h2"])
    asked["originals"].append(asked["originals"][0] | {"id": "g2:A"})
    assert ids(world(asked)[0], "check") == ["Q2"]
    assert ids(world(asked, compared=SHOWN | {"g2:A": comparison()})[0], "reuse") == ["Q2"]


def test_a_kernel_that_exists_is_not_handed_out_beside_one_that_is_missing(world):
    """Merged into one question, which then needs points, the part that exists would have skipped its comparison."""
    asked = question("Q2", ["h2"], ready="needs_points")
    asked["originals"].append(asked["originals"][0] | {"id": "g2:A", "after_wiring": "ready"})
    got, text = world(asked, compared=None)
    assert ids(got, "check") == ["Q2"] and got["suggested"] == 0 and "Not compared yet" in text
    assert ids(world(asked, compared={"g2:A": comparison()})[0], "kernel") == ["Q2"]
    assert ids(world(asked, compared={"g2:A": comparison(aklr=1.0)})[0], "hold") == ["Q2"]
    assert ids(world(asked | DIFFERS, compared={"g2:A": comparison()})[0], "hold") == ["Q2"]


@pytest.mark.parametrize("name", ["items/h2.json", "time.json"])
def test_a_link_out_of_the_pack_is_not_read(world, tmp_path, name):
    outside = tmp_path / "outside.json"
    (world.pack / name).rename(outside)
    (world.pack / name).symlink_to(outside)
    with pytest.raises(SystemExit, match="is not inside the pack"):
        world(question("Q2", ["h2"]))


def test_a_contract_nobody_looked_up_leaves_its_kernel_to_compare(world):
    del world.contracts["gemm@1.0"]
    got, text = world(question("Q2", ["h2"]))
    assert "give --tree or --contracts" in got["check"][0]["not_compared"]
    assert "every output and every input written in place" in text


@pytest.mark.parametrize(
    "more", [{"one": {"numerics": SAME}}, DIFFERS], ids=["said to be the same", "said to differ"]
)
def test_a_new_kernel_carries_the_condition_whatever_the_answer_says(world, more):
    """One contract and one kind of call were held in one run and handed out in the next, by the word of the answer."""
    world.contracts["gemm@1.0"]["bounds"] = ["out: SQNR >= 45 dB"]
    got, text = world(question("Q2", ["h2"], ready="needs_points", **more), compared=None)
    assert ids(got, "kernel") == ["Q2"] and got["suggested"] == 1
    said = got["kernel"][0]["accuracy_condition"]
    assert "not above the native kernel's" in said and "SQNR >= 45 dB, are not enough" in said
    assert "**Accuracy condition**" in text


def test_a_difference_the_answer_names_holds_a_kernel_that_exists(world):
    """The compared inputs may not hold the extreme values it is about."""
    got, _ = world(question("Q2", ["h2"], **DIFFERS))
    assert list(got["hold"][0]["holds"]) == ["numeric_difference"]


def test_the_other_holds_come_before_the_comparison(world):
    got, _ = world(question("Q2", ["h2"], review=False), compared=None)
    assert ids(got, "hold") == ["Q2"] and list(got["hold"][0]["holds"]) == ["not_confirmed"]


def test_the_tree_a_pack_names_is_never_run(world, tmp_path):
    """A pack may come from anywhere, and importing a tree runs its Python."""
    ran = tmp_path / "ran"
    planted(tmp_path / "tree", f"open({str(ran)!r}, 'w').close()\n")
    (world.pack / "index.json").write_text(json.dumps({"inputs": {"tree": {"path": str(tmp_path / "tree")}}}))
    world(question("Q2", ["h2"]))
    command = ["--pack", str(world.pack), "--merged", str(tmp_path / "merged.json")]
    assert rank.main([*command, "--out", str(tmp_path / "bare")]) == 0
    assert not ran.exists()
    assert rank.main([*command, "--out", str(tmp_path / "told"), "--tree", str(tmp_path / "tree")]) == 0
    assert ran.exists()


@pytest.mark.parametrize("name", ["../h2", "a/b", "/etc/x", ".h2", ""])
def test_an_item_s_name_is_no_path(world, name):
    path = world.pack / "time.json"
    said = json.loads(path.read_text())
    said["items"][name] = said["items"]["h2"]
    path.write_text(json.dumps(said))
    with pytest.raises(SystemExit, match="is no item of a pack"):
        world(question("Q2", [name]))


def test_no_text_in_the_arguments_acts_on_github(world):
    bad = "@someone <b>"
    _, text = world(question("Q2", ["h2"], one={"args": [{"name": "x", "shape": [bad], "dtype": bad}]}))
    assert "@someone" not in text and "<b>" not in text


DOUBT = {"kind": "gain", "said": "little to gain @someone", "review": "only the size of it"}
DOUBT |= {"review_kind": "gain"}


def test_a_reservation_that_was_settled_goes_along_with_the_question(world):
    settled = {"to": "suggest", "holds": [], "said": [DOUBT["said"]], "settle_first": [DOUBT]}
    got, text = world(question("Q2", ["h2"], ready="needs_points", dispatch=settled))
    assert ids(got, "kernel") == ["Q2"] and got["kernel"][0]["settle_first"] == [DOUBT]
    assert (
        "**Settle first** (a reservation of the analysis, about the gain)" in text and "@someone" not in text
    )


def test_a_reservation_that_was_not_holds_the_question(world):
    kept = {"to": "hold", "holds": ["doubted"], "said": ["the input is always zero"], "kinds": ["unneeded"]}
    got, text = world(question("Q2", ["h2"], ready="needs_points", dispatch=kept))
    assert ids(got, "hold") == ["Q2"] and "the input is always zero" in text


def test_what_waits_for_a_sample_on_another_aiter_is_counted_apart(world):
    def held(name, *holds):
        return question(name, ["h2"], dispatch={"to": "hold", "holds": list(holds), "said": []})

    got, text = world(
        held("Q1", "other_version"), held("Q2", "other_version", "incomplete"), held("Q3", "incomplete")
    )
    assert ids(got, "hold") == ["Q1", "Q2", "Q3"] and got["suggested"] == 0
    assert "**1 of those on hold wait for nothing but another sample** (Q1)" in text
    assert "wait for nothing but" not in world(held("Q3", "incomplete"))[1]


@pytest.mark.parametrize("elsewhere", [False, True])
def test_the_report_says_where_a_takeover_attaches(world, elsewhere):
    at = {"how": "a route", "at": "m.M.apply", "in": "aklr/plugins/sglang/"} | (
        {"elsewhere": True} if elsewhere else {}
    )
    _, text = world(question("Q2", ["h2"], one={"attach": at}))
    assert (
        "**Where it attaches** (read from the sources): a route on `m.M.apply`, in `aklr/plugins/sglang/`"
        in text
    )
    assert ("What is said above of a change in AITER is not part of this work" in text) is elsewhere
    assert "Where it attaches" not in world(question("Q2", ["h2"]))[1]


def test_what_a_takeover_makes_unnecessary_counts_toward_its_bound(world):
    """h3 launches at the floor: alone there is nothing to gain. The same call also stands for h2's launches."""
    alone = question("Q3", ["h3"], ready="needs_points")
    assert ids(world(alone)[0], "low") == ["Q3"]
    got, text = world(alone | {"removes": {"h2": 1.0}})
    (one,) = got["kernel"]
    assert one["gain_bound_of_step"] == one["gain_bound_of_removed"] == pytest.approx(0.036)
    assert one["share_of_step"] == pytest.approx(0.004) and "do not add the bounds up" in text
    got, _ = world(alone | {"removes": {"h2": 0.5}})
    assert got["kernel"][0]["gain_bound_of_step"] == pytest.approx(0.018)


def test_a_launch_that_two_questions_count_is_in_the_sum_once(world):
    got, text = world(
        question("Q2", ["h2"], ready="needs_points"),
        question("Q3", ["h3"], ready="needs_points") | {"removes": {"h2": 1.0}},
    )
    assert got["suggested"] == 2 and "together at most 3.60% of the step" in text


def test_the_tables_say_what_to_settle_first_and_what_overlaps(world, tmp_path):
    """Whoever reads the table alone has to see it: the words are the program's own, never an agent's."""
    first = [DOUBT | {"kind": kind, "review_kind": kind} for kind in ("speed", "gain", "gain")]
    settled = {"to": "suggest", "holds": [], "said": [], "settle_first": first}
    got, text = world(
        question("Q2", ["h2"], ready="needs_points", dispatch=settled),
        question("Q3", ["h3"], ready="needs_points") | {"removes": {"h2": 1.0}},
        question("Q1", ["h1"], ready="needs_points"),
    )
    marks = {q["id"]: q["marks"] for q in got["kernel"]}
    assert marks == {
        "Q2": ["settle first: gain, speed", "overlaps Q3: do not add up"],
        "Q3": ["overlaps Q2: do not add up"],
        "Q1": [],
    }
    assert (
        "| 3.60% | settle first: gain, speed; overlaps Q3: do not add up |" in text
        and "| 0.40% | — |" in text
    )
    table = overview.overview({"decode": got})
    assert table.count("overlaps Q") == 2 and "settle first: gain, speed" in table


@pytest.mark.parametrize("author, reviewer", list(itertools.product(rank.SETTLE, repeat=2)))
def test_the_note_says_what_the_author_and_what_the_reviewer_read(world, author, reviewer):
    first = [DOUBT | {"kind": author, "review_kind": reviewer}]
    settled = {"to": "suggest", "holds": [], "said": [], "settle_first": first}
    got, text = world(question("Q2", ["h2"], ready="needs_points", dispatch=settled))
    (mark,) = got["kernel"][0]["marks"]
    assert set(mark.removeprefix("settle first: ").split(", ")) == {
        k.replace("_", " ") for k in (author, reviewer)
    }
    assert (f"to the review, about the {reviewer.replace('_', ' ')}" in text) == (author != reviewer)


def counting(name, covers, reached=None, removes=None, launches=None):
    out = question(name, covers, ready="needs_points", reached=reached or {})
    return out | {"removes": removes or {}, "launches": {"h2": launches} if launches else {}}


HALVES = {"0": 0.25, "1": 0.25}


@pytest.mark.parametrize(
    "theirs, least, most, mark",
    [
        ({"0": 0.25, "1": 0.25}, 0.018, 0.018, "overlaps"),
        ({"1": 0.25, "2": 0.25}, 0.027, 0.027, "overlaps"),
        ({"2": 0.25, "3": 0.25}, 0.036, 0.036, None),
        (None, 0.018, 0.036, "may overlap"),  # which half it is, nothing says
    ],
    ids=["the same", "one of them", "none", "not told"],
)
def test_the_sum_counts_the_launches_that_any_question_reaches(world, theirs, least, most, mark):
    """h2 takes 4% of the step, a tenth of it at the floor. Each of the two reaches half of its launches."""
    got, text = world(
        counting("Q2", ["h2"], reached={"h2": 0.5}, launches=HALVES),
        counting("Q3", ["h3"], removes={"h2": 0.5}, launches=theirs),
    )
    assert [q["gain_bound_of_step"] for q in got["kernel"]] == [pytest.approx(0.018)] * 2
    marks = {q["id"]: q["marks"] for q in got["kernel"]}
    assert marks == (
        {"Q2": [f"{mark} Q3: do not add up"], "Q3": [f"{mark} Q2: do not add up"]}
        if mark
        else {"Q2": [], "Q3": []}
    )
    assert f"together at most {most:.2%} of the step" in text
    assert (f"(from {least:.2%}, if all" in text) == (least != most)


@pytest.mark.parametrize(
    "counted, least, most",
    [
        ([(0.3, {"0": 0.3})], 0.3, 0.3),
        ([(1.0, None), (0.5, HALVES)], 1.0, 1.0),
        ([(0.5, None), (0.5, None), (0.5, None)], 0.5, 1.0),
        ([(0.25, HALVES), (0.25, HALVES)], 0.25, 0.5),  # the contract takes half of the calls of each stack
        ([(0.25, HALVES), (0.5, HALVES)], 0.5, 0.5),
        ([(0.3333, {"0": 1 / 3}), (0.3333, {"0": 1 / 3})], 1 / 3, 1 / 3),
        ([(0.5, HALVES), (0.5, {"1": 0.25, "2": 0.25}), (0.25, {"3": 0.25})], 1.0, 1.0),
        ([(0.5, HALVES), (0.25, None)], 0.5, 0.75),
    ],
)
def test_the_union_of_what_several_questions_count(counted, least, most):
    for held in (counted, counted[::-1]):
        assert rank.union_of(held) == (pytest.approx(least), pytest.approx(most))


def test_what_may_go_as_well_is_named_and_not_counted(world):
    got, text = world(question("Q3", ["h3"], ready="needs_points") | {"removes_open": {"h2": 0.5}})
    (one,) = got["low"]
    assert one["gain_bound_of_step"] == 0 and one["gain_bound_of_open"] == pytest.approx(0.018)
    assert "**To check, not counted**: it may make 50% of h2 unnecessary as well, at most 1.80%" in text


def test_what_the_review_corrects_is_in_the_report(world):
    seen = {"stands": True, "reason": "read it", "by": "r1", "suggests": "the bound is 2^-8, <b>not</b> 2^-9"}
    _, text = world(question("Q2", ["h2"], review=True) | {"review": seen})
    assert "**The review adds**: the bound is 2^-8, &lt;b>not" in text


# One table over the phases: they share one order only when both say what they are of a request.


def asked(name, priority, step, request):
    site = {"file": "m.py", "line": 1, "function": f"f{name}"}
    out = {"id": name, "priority": priority, "gain_bound_of_step": step, "gain_bound_of_request": request}
    return out | {"call_site": site, "contract": "gemm@1.0"}


def phase(reuse=(), kernel=(), check=()):
    said = {"reuse": list(reuse), "kernel": list(kernel), "check": list(check), "hold": [], "low": []}
    return said | {"suggested": len(reuse) + len(kernel), "about": {"Load": "a/b"}}


def order(text):
    return [
        line.split("|")[3].strip() for line in text.splitlines() if line.startswith("| ") and "`f" in line
    ]


def test_across_phases_the_request_decides():
    decode = phase([asked("D1", "P1", 0.01, 0.009), asked("D2", "P2", 0.002, 0.0018)])
    prefill = phase([asked("P1", "P1", 0.2, 0.02)], [asked("P2", "P2", 0.05, 0.005)])
    assert order(overview.overview({"decode": decode, "prefill": prefill})) == ["P1", "D1", "P2", "D2"]


def test_without_it_the_phases_stay_apart():
    decode = phase([asked("D1", "P1", 0.01, None)])
    prefill = phase([asked("P1", "P1", 0.2, 0.02)])
    text = overview.overview({"decode": decode, "prefill": prefill})
    assert order(text) == ["D1", "P1"] and "are not compared" in text


def test_nothing_to_hand_out_is_said():
    assert "Nothing to hand out" in overview.overview({"decode": phase()})


@pytest.mark.parametrize("given", [["decode"], ["decode=a", "decode=b"]])
def test_each_phase_is_named_once(tmp_path, given):
    with pytest.raises(SystemExit):
        overview.main(["--out", str(tmp_path / "o.md"), *given])


def test_it_reads_what_rank_wrote(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps(phase([asked("D1", "P1", 0.01, None)])))
    assert overview.main(["--out", str(tmp_path / "o.md"), f"decode={tmp_path}/r.json"]) == 0
    assert "`fD1`" in (tmp_path / "o.md").read_text() and "Load: a/b" in (tmp_path / "o.md").read_text()


def told(name, verdict, function="Block.forward"):
    return {"id": name, "verdict": verdict, "file": "m.py", "function": function}


@pytest.mark.parametrize(
    "decode, prefill, named",
    [
        (["route_missing"], ["new_contract"], True),
        (["new_contract"], ["points_missing"], True),
        (["new_contract"], ["new_contract"], False),
        (["route_missing"], ["declined"], False),
        (["route_missing"], ["copy_only"], False),
        (
            ["route_missing", "new_contract"],
            ["route_missing", "new_contract"],
            False,
        ),  # two calls of one function
    ],
)
def test_phases_that_say_different_things_of_one_place_are_named(decode, prefill, named):
    phases = {
        name: phase() | {"said_of": [told(f"Q{n}", v) for n, v in enumerate(verdicts)]}
        for name, verdicts in (("decode", decode), ("prefill", prefill))
    }
    assert ("The phases say different things of one place" in overview.overview(phases)) is named
    phases["prefill"]["said_of"] = [
        one | {"function": "Other.forward"} for one in phases["prefill"]["said_of"]
    ]
    assert "different things" not in overview.overview(phases)


# The example beside the programs, and what is read of a tree.

EXAMPLE = RANK / "example"


def test_the_example_gives_the_reports_that_are_kept_with_it(tmp_path):
    """The commands of the README, so what it shows is what the programs write."""
    for name in ("decode", "prefill"):
        command = ["--pack", str(EXAMPLE / name / "pack"), "--merged", str(EXAMPLE / name / "merged.json")]
        command += ["--contracts", str(EXAMPLE / "contracts.json"), "--about", str(EXAMPLE / "about.json")]
        if (EXAMPLE / name / "compared.json").is_file():
            command += ["--compared", str(EXAMPLE / name / "compared.json")]
        assert rank.main([*command, "--out", str(tmp_path / name)]) == 0
        assert (tmp_path / name / "report.md").read_text() == (EXAMPLE / f"expected/{name}.md").read_text()
    phases = [f"{name}={tmp_path / name / 'ranked.json'}" for name in ("decode", "prefill")]
    assert overview.main(["--out", str(tmp_path / "overview.md"), *phases]) == 0
    assert (tmp_path / "overview.md").read_text() == (EXAMPLE / "expected/overview.md").read_text()


TREE = """
from types import SimpleNamespace as N

near = N(kind="tolerance", absolute_tolerance=0, relative_tolerance=0.01)
exact = N(kind="tolerance", absolute_tolerance=0, relative_tolerance=0)
sqnr = N(kind="sqnr", min_sqnr_db=45)


class ContractRegistry:
    @classmethod
    def default(cls):
        return cls()

    def contracts(self):
        out = {"out": N(error_bounds=[(None, sqnr), (None, sqnr)]), "tail": N(present_when="has_tail")}
        cache = {"x": N(mutable=False), "cache": N(mutable=True, error_bounds=[(None, near)]), "eps": N()}
        yield N(contract_id="near@1.0", outputs=out, inputs=cache)
        yield N(contract_id="exact@1.0", outputs={"ids": N(error_bounds=[(None, exact)])}, inputs={})
"""


def planted(tree, first=""):
    package = tree / "aklr/core/contract"
    package.mkdir(parents=True)
    for directory in (tree / "aklr", tree / "aklr/core", package):
        (directory / "__init__.py").touch()
    (package / "registry.py").write_text(first + TREE)
    # a tree whose Python this program imports has to be a clean checkout (discover/trusted_tree.py)
    git = ["git", "-C", str(tree), "-c", "user.name=test", "-c", "user.email=test@invalid"]
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "tree"]):
        subprocess.run(git + command, check=True, capture_output=True)
    return tree


def loaded():
    return {name: module for name, module in sys.modules.items() if name.partition(".")[0] == "aklr"}


def test_the_contracts_are_read_in_a_process_of_their_own(tmp_path):
    before = loaded()
    assert rank.facts_of(planted(tmp_path / "tree")) == {
        "near@1.0": {
            "outputs": ["out", "tail"],
            "optional": ["tail"],
            "written_in_place": ["cache"],
            "bounds": ["out: SQNR >= 45 dB", "cache: error <= 0 + 0.01 * |reference|"],
        },
        "exact@1.0": {"outputs": ["ids"], "optional": [], "written_in_place": [], "bounds": []},
    }
    assert loaded() == before


def test_a_tree_with_a_change_in_it_is_not_read(tmp_path):
    tree = planted(tmp_path / "tree")
    (tree / "aklr/core/added.py").write_text("")
    with pytest.raises(SystemExit, match="cannot be read"):
        rank.facts_of(tree)


def test_a_directory_that_is_no_tree_stops_it(tmp_path, capsys):
    with pytest.raises(SystemExit):
        contract_facts.main(["--tree", str(tmp_path)])
    assert "is no AKLR tree" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="cannot be read"):
        rank.facts_of(tmp_path)


APART = {"status": "differ", "native_only": ["1e-30"], "contract_only": ["1e-10"]}


def held_for_constants(constants=APART, ready="ready"):
    dispatch = {"to": "hold", "holds": ["constants"], "said": []}
    return question("Q1", ["h2"], ready=ready, one={"constants": constants}, dispatch=dispatch)


def test_constants_that_differ_send_a_question_to_be_compared_first(world):
    got = world(held_for_constants(), compared={})[0]
    assert ids(got, "check") == ["Q1"] and not ids(got, "reuse") and not ids(got, "hold")


@pytest.mark.parametrize(
    "reaches, listed", [(None, "check"), (["1e-10"], "check"), (["1e-10", "1e-30"], "reuse")]
)
def test_only_a_comparison_that_reaches_the_values_settles_them(world, reaches, listed):
    said = comparison() | ({"reaches": reaches} if reaches else {})
    got = world(held_for_constants(), compared={"g1:Q1": said})[0]
    assert ids(got, listed) == ["Q1"]


def test_constants_that_were_not_read_are_settled_by_a_comparison_alone(world):
    one = held_for_constants({"status": "unchecked", "why": "no reference"})
    assert ids(world(one, compared={})[0], "check") == ["Q1"]
    assert ids(world(one, compared={"g1:Q1": comparison()})[0], "reuse") == ["Q1"]


def test_a_missing_kernel_is_not_handed_out_while_the_constants_differ(world):
    got = world(held_for_constants(ready="needs_points"), compared={})[0]
    assert ids(got, "check") == ["Q1"] and not ids(got, "kernel")


# the two sides were read to have the same floor, and a sampled kernel was not read
UNSEEN = {
    "status": "unread",
    "native": {"1e-10": ["a.py:1"]},
    "reference": {"1e-10": ["r.py:2"]},
    "native_only": [],
    "contract_only": [],
    "unread": [],
    "unread_kernels": {"a_kernel": "source not read"},
}


@pytest.mark.parametrize("reaches, listed", [(None, "check"), (["1e-30"], "check"), (["1e-10"], "reuse")])
def test_over_a_kernel_that_was_not_read_a_comparison_reaches_what_was_read(world, reaches, listed):
    said = comparison() | ({"reaches": reaches} if reaches else {})
    got, text = world(held_for_constants(UNSEEN), compared={"g1:Q1": said})[:2]
    assert ids(got, listed) == ["Q1"]
    assert "Kernel bodies not read" in text and "source not read: a_kernel" in text
    (row,) = got[listed]
    assert "inputs that reach 1e-10" in row["accuracy_condition"]
    assert "rows near zero and all zero" in row["accuracy_condition"]


@pytest.mark.parametrize("why, asked", [("source not read", True), ("binary only", False)])
def test_no_constant_seen_over_a_kernel_that_was_not_read_holds_nothing(world, why, asked):
    seen = {"status": "none_seen", "unread_kernels": {"a_kernel": why}}
    got, text = world(question("Q1", ["h2"], one={"constants": seen}))[:2]
    assert ids(got, "reuse") == ["Q1"]
    assert "none seen on either side" in text and f"{why}: a_kernel" in text
    (row,) = got["reuse"]
    assert ("rows near zero and all zero" in row["accuracy_condition"]) is asked


def test_a_worse_kernel_is_held_whatever_it_reaches(world):
    said = comparison(native=0.01, aklr=0.02, reaches=["1e-10", "1e-30"])
    got = world(held_for_constants(), compared={"g1:Q1": said})[0]
    assert ids(got, "hold") == ["Q1"]


def test_a_missing_kernel_is_not_handed_out_while_the_constants_are_not_read(world):
    one = held_for_constants({"status": "unchecked", "why": "no reference"}, ready="needs_points")
    got = world(one, compared={})[0]
    assert ids(got, "check") == ["Q1"] and not ids(got, "kernel")


def test_the_report_does_not_ask_to_compare_a_kernel_that_is_not_there(world):
    one = held_for_constants(ready="needs_points")
    one["originals"][0]["needs"] = ["kernel"]
    text = world(one, compared={})[1]
    assert "No kernel at this point can be compared yet" in text and "Constants differ" in text
    one["originals"].append(one["originals"][0] | {"id": "g2:A", "after_wiring": "ready", "needs": []})
    assert "No kernel at this point can be compared yet" not in world(one, compared={})[1]


# what a person read in both sources

READ_FILES = {
    "sglang": {"sglang/srt/m.py": "FLOOR = 1e-30\n"},
    "aklr": {"aklr/reference.py": "FLOOR = 1e-10\n"},
}


def record(**more):
    sources = {
        package: {file: hashlib.sha256(text.encode()).hexdigest() for file, text in files.items()}
        for package, files in READ_FILES.items()
    }
    return {
        "contract": "gemm@1.0",
        "native": {"package": "sglang", "file": SITE["file"], "function": "forward"},
        "sources": sources,
        "constants": ["1e-30", "1e-10"],
        "verdict": "agree",
        "basis": ["m.py:1 the floor is never reached"],
        "by": "a reader",
    } | more


@pytest.fixture
def read(world, tmp_path):
    """The world, with the sources on disk; ``read(*records)`` gives the arguments that pass records to rank."""
    tree = tmp_path / "tree"
    roots = {"sglang": tmp_path / "sglang", "aiter": tmp_path / "aiter", "aklr": tree}
    for package, files in READ_FILES.items():
        for file, text in files.items():
            (roots[package] / file).parent.mkdir(parents=True, exist_ok=True)
            (roots[package] / file).write_text(text)
    sources = {name: {"root": str(roots[name])} for name in ("sglang", "aiter")}
    (world.pack / "index.json").write_text(json.dumps({"inputs": {"sources": sources}}))

    def given(*records, schema="aklr-verified-constants/1"):
        said = tmp_path / "records.json"
        said.write_text(json.dumps({"schema": schema, "records": list(records)}))
        return ["--tree", str(tree), "--verified", str(said)]

    given.roots = roots
    return given


def test_a_record_that_the_two_sides_agree_settles_the_constants(world, read):
    got, report = world(held_for_constants(), extra=read(record()))
    assert ids(got, "reuse") == ["Q1"] and "**Read by hand**" in report and "a reader" in report
    got, _ = world(held_for_constants(), compared={}, extra=read(record()))
    assert ids(got, "check") == ["Q1"]  # the errors of the two kernels are still not known


@pytest.mark.parametrize("constants", [APART, {"status": "none"}])
def test_a_record_that_they_differ_holds_the_question_and_says_how(world, read, constants):
    said = record(verdict="differ", difference="11873 of 32640 scale bytes, below 5.1e-11")
    got, report = world(held_for_constants(constants), extra=read(said))
    assert ids(got, "hold") == ["Q1"] and got["hold"][0]["holds"]["other_arithmetic"] == said["difference"]
    assert "11873 of 32640" in report


def test_of_two_records_that_apply_the_one_that_says_they_differ_is_taken(world, read):
    apart = record(verdict="differ", difference="a floor")
    got = world(held_for_constants(), extra=read(record(), apart))[0]
    assert ids(got, "hold") == ["Q1"]


PASSED = {"package": "aiter", "file": "aiter/ops/gemm.py", "function": "mm"}


@pytest.mark.parametrize(
    "more, why",
    [
        ({"through": [PASSED | {"function": "other"}]}, "does not pass other"),
        ({"not_through": [PASSED]}, "passes mm"),
        ({"params": {"a": "quantized"}}, "the params a are not as they were read"),
        ({"constants": ["1e-30"]}, "the program reads 1e-10"),
    ],
)
def test_a_record_applies_only_while_all_of_it_holds(world, read, more, why):
    read_by_program = APART | {"native": {"1e-30": ["m.py:1"]}, "reference": {"1e-10": ["r.py:1"]}}
    got, report = world(held_for_constants(read_by_program), extra=read(record(**more)))
    assert ids(got, "check") == ["Q1"] and "**A record does not apply**: " in report and why in report


@pytest.mark.parametrize("package, file", [("sglang", "sglang/srt/m.py"), ("aklr", "aklr/reference.py")])
def test_a_source_that_changed_on_either_side_voids_the_record(world, read, package, file):
    arguments = read(record())
    (read.roots[package] / file).write_text("FLOOR = 1e-20\n")
    got, report = world(held_for_constants(), extra=arguments)
    assert ids(got, "check") == ["Q1"] and "is not the file that was read" in report


@pytest.mark.parametrize(
    "more",
    [
        {"contract": "other@1.0"},
        {"native": {"package": "sglang", "file": SITE["file"], "function": "backward"}},
    ],
)
def test_a_record_of_another_contract_or_function_says_nothing(world, read, more):
    got, report = world(held_for_constants(), extra=read(record(**more)))
    assert ids(got, "check") == ["Q1"] and "record does not apply" not in report


def test_nothing_an_answer_carries_is_taken_as_a_reading(world, read):
    one = held_for_constants()
    one["originals"][0]["source_reading"] = {"record": record()}
    assert ids(world(one, compared={})[0], "check") == ["Q1"]
    assert ids(world(one, compared={}, extra=read())[0], "check") == ["Q1"]


@pytest.mark.parametrize(
    "more, fault",
    [
        ({"by": " "}, "contract or by is empty"),
        ({"verdict": "close"}, "verdict is none of"),
        ({"verdict": "differ"}, "says in difference what"),
        ({"basis": []}, "basis is empty"),
        ({"sources": {"sglang": {SITE["file"]: "0"}}}, "files of both sides"),
        ({"sources": {"sglang": {"other.py": "0"}, "aklr": {"a.py": "0"}}}, "not among its sources"),
        ({"note": "x"}, "it has note"),
    ],
)
def test_a_record_that_cannot_be_read_stops_the_ranking(world, read, more, fault):
    with pytest.raises(SystemExit, match=fault):
        world(held_for_constants(), extra=read(record(**more)))


def test_a_file_of_another_schema_stops_it_and_records_need_the_tree(world, read):
    with pytest.raises(SystemExit, match="is not aklr-verified-constants/1"):
        world(held_for_constants(), extra=read(schema="other"))
    with pytest.raises(SystemExit, match="needs --tree"):
        world(held_for_constants(), extra=read()[2:])


# 240 x 5120 and 40000 x 6400 bfloat16: 514.5 MB, of which the 256 MiB cache cannot hold 246.0 MB, 30.75 us at 8 TB/s
BIG = [{"name": "w", "shape": [40000, 6400], "dtype": "bfloat16"}]
READ_US = (240 * 5120 * 2 + 40000 * 6400 * 2 - (256 << 20)) / 8e6


def dense(name, covers, weight=BIG, contract="gemm@1.0", **more):
    takeover = {"contract": contract, "params": {"a": "x", "b": "w"}, "change": "attach a route"}
    return question(name, covers, one={"args": ARGS + weight, "takeover": takeover}, **more)


def on_card(pack, card="mi355x"):
    workload = f"a-model/{card}/sglang/a-load"
    (pack / "index.json").write_text(json.dumps({"load_info": {"workload": workload}}))


def only(got):
    (one,) = [q for name in (*rank.LISTS,) for q in got[name]]
    return one


def test_a_matrix_product_takes_no_shorter_than_it_reads_what_the_cache_cannot_hold(world):
    on_card(world.pack)
    got, text = world(dense("Q2", ["h2"]))
    one = only(got)
    assert got["card"] == "mi355x" and one["read_floor"]["us_per_launch"] == pytest.approx(READ_US, abs=1e-3)
    assert one["gain_bound_of_step"] == pytest.approx(0.04 * (1 - READ_US / 40), abs=1e-5)
    assert one["gain_bound_by_launch_floor_of_step"] == pytest.approx(0.04 * (1 - 4 / 40))
    assert "**Read floor**: 30.8 us a launch" in text and "would be 3.60% of the step" in text
    # read whole, nothing from the cache: the 514.5 MB take 64.3 us, longer than the launch, which keeps its floor
    assert one["gain_bound_if_read_whole_of_step"] == pytest.approx(0.04 * (1 - 4 / 40))


@pytest.mark.parametrize("smaller_first", [True, False])
def test_of_the_calls_a_question_holds_the_smallest_read_is_the_floor(world, smaller_first):
    on_card(world.pack)
    less = [{"name": "w", "shape": [32000, 6400], "dtype": "bfloat16"}]
    asked = dense("Q2", ["h2"], weight=less if smaller_first else BIG)
    other = dense("Q2", ["h2"], weight=BIG if smaller_first else less)["originals"][0]
    asked["originals"].append(other | {"id": "g2:Q2"})
    got, _ = world(asked, compared=SHOWN | {"g2:Q2": comparison()})
    one = only(got)
    least = (240 * 5120 * 2 + 32000 * 6400 * 2 - (256 << 20)) / 8e6
    assert one["read_floor"]["us_per_launch"] == pytest.approx(least, abs=1e-3)
    assert one["gain_bound_of_step"] == pytest.approx(0.04 * (1 - least / 40), abs=1e-5)


@pytest.mark.parametrize("smaller_first", [True, False])
def test_of_the_questions_that_count_an_item_the_smallest_read_is_the_floor(world, smaller_first):
    on_card(world.pack)
    less = [{"name": "w", "shape": [32000, 6400], "dtype": "bfloat16"}]
    weights = (less, BIG) if smaller_first else (BIG, less)
    asked = [dense(f"Q{n}", ["h2"], weight=weight) for n, weight in enumerate(weights, 1)]
    # the sum is over what is handed out, so each comparison has to be the one of its own call
    params = {"a": "x", "b": "w"}
    compared = {f"g1:Q{n}": comparison(params=params, args=ARGS + w) for n, w in enumerate(weights, 1)}
    got, text = world(*asked, compared=compared)
    least = (240 * 5120 * 2 + 32000 * 6400 * 2 - (256 << 20)) / 8e6
    assert len(got["reuse"]) == 2
    assert f"together at most {0.04 * (1 - least / 40):.2%} of the step" in text


def test_a_launch_shorter_than_the_read_keeps_the_launch_floor(world):
    on_card(world.pack)
    got, _ = world(dense("Q1", ["h1"]))
    assert only(got)["gain_bound_of_step"] == pytest.approx(0.02 * (1 - 4 / 5))


@pytest.mark.parametrize(
    "card, weight, said",
    [
        ("mi355x", [{"name": "w", "shape": [64, 5120], "dtype": "bfloat16"}], "fit in the last-level cache"),
        ("another", BIG, "names no card"),
        (None, BIG, "names no card"),
        (
            "mi355x",
            [{"name": "w", "shape": [40000, 6400], "dtype": "a-dtype"}],
            "of its operand w is not read",
        ),
        ("mi355x", [{"name": "w", "shape": None, "dtype": "bfloat16"}], "of its operand w is not read"),
    ],
)
def test_where_the_read_floor_is_not_known_nothing_is_taken_off(world, card, weight, said):
    if card:
        on_card(world.pack, card)
    got, text = world(dense("Q2", ["h2"], weight=weight))
    assert only(got)["gain_bound_of_step"] == pytest.approx(0.04 * (1 - 4 / 40))
    assert said in text


def test_a_call_that_is_not_a_matrix_product_has_no_read_floor(world):
    on_card(world.pack)
    got, text = world(dense("Q2", ["h2"], contract="rmsnorm@1.0"))
    assert only(got)["read_floor"] is None and "Read floor" not in text
    assert only(got)["gain_bound_of_step"] == pytest.approx(0.04 * (1 - 4 / 40))


def test_the_sum_over_the_questions_takes_the_read_floor_too(world):
    on_card(world.pack)
    _, plain = world(question("Q2", ["h2"]))
    own = comparison(params={"a": "x", "b": "w"}, args=ARGS + BIG)
    _, read = world(dense("Q2", ["h2"]), compared={"g1:Q2": own})
    assert "together at most 3.60% of the step" in plain
    assert f"together at most {0.04 * (1 - READ_US / 40):.2%} of the step" in read


def test_the_figure_of_operands_read_whole_stands_beside_the_bound_and_orders_nothing(world):
    on_card(world.pack)
    # 248 MB fit in the cache: the bound keeps the launch floor, and read whole they take 31.3 us
    held = [{"name": "w", "shape": [19360, 6400], "dtype": "bfloat16"}]
    got, text = world(dense("Q2", ["h2"], weight=held))
    one = only(got)
    whole = 0.04 * (1 - (240 * 5120 * 2 + 19360 * 6400 * 2) / 8e6 / 40)
    assert one["gain_bound_of_step"] == pytest.approx(0.04 * (1 - 4 / 40))
    assert one["gain_bound_if_read_whole_of_step"] == pytest.approx(whole, abs=1e-5)
    assert f"| {0.04 * 0.9:.2%} | {whole:.2%}; the bound takes 256 MiB of cache off |" in text
    assert "that one is not a bound" in text


def test_no_column_where_no_question_has_a_second_figure(world):
    on_card(world.pack)
    got, text = world(question("Q2", ["h2"]))
    assert only(got)["gain_bound_if_read_whole_of_step"] is None
    assert "If read whole" not in text and "| At most of the step | Note |" in text


def committed(tmp_path, files):
    """A repository that holds ``files``, and the commit they are in."""
    repository = tmp_path / "repository"
    for file, text in files.items():
        (repository / file).parent.mkdir(parents=True, exist_ok=True)
        (repository / file).write_text(text)
    who = {f"GIT_{role}_{key}": "t" for role in ("AUTHOR", "COMMITTER") for key in ("NAME", "EMAIL")}
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "sampled"]):
        subprocess.run(["git", "-C", str(repository), *command], check=True, env=os.environ | who)
    head = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], check=True, capture_output=True
    )
    return repository, head.stdout.decode().strip()


AITER = {
    "aiter/ops/quant.py": "def quant(x):\n    return x\n",
    "csrc/quant.cu": "float n = max(m, 1e-10f);\n",
}


def of_the_kernel(**more):
    """A record that rests on a file of compiled code, which does not come with a sample."""
    said = record(**more)
    said["sources"]["aiter"] = {"csrc/quant.cu": hashlib.sha256(AITER["csrc/quant.cu"].encode()).hexdigest()}
    return said


def sampled(read, text=AITER["aiter/ops/quant.py"]):
    held = read.roots["aiter"] / "aiter/ops/quant.py"
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_text(text)


def test_compiled_code_that_a_record_rests_on_is_read_from_the_sampled_commit(world, read, tmp_path):
    repository, commit = committed(tmp_path, AITER)
    sampled(read)
    named = ["--aiter-repo", str(repository), "--aiter-commit", commit]
    got, report = world(held_for_constants(), extra=read(of_the_kernel()) + named)
    assert ids(got, "reuse") == ["Q1"] and "**Read by hand**" in report
    # nothing that lies in the repository's working directory is read for the commit
    (repository / "csrc/quant.cu").write_text("changed\n")
    assert ids(world(held_for_constants(), extra=read(of_the_kernel()) + named)[0], "reuse") == ["Q1"]


def test_without_the_repository_a_file_of_compiled_code_cannot_be_read(world, read):
    sampled(read)
    got, report = world(held_for_constants(), extra=read(of_the_kernel()))
    assert ids(got, "check") == ["Q1"] and "csrc/quant.cu cannot be read in the sources of aiter" in report


@pytest.mark.parametrize(
    "text, commit, why",
    [
        ("def quant(x):\n    return -x\n", None, "the sampled AITER is not commit"),
        (None, None, "no AITER source came with the sample"),
        (AITER["aiter/ops/quant.py"], "0" * 40, "cannot be read"),
    ],
)
def test_a_commit_that_is_not_the_sampled_aiter_is_not_read(world, read, tmp_path, text, commit, why):
    repository, head = committed(tmp_path, AITER)
    if text:
        sampled(read, text)
    named = ["--aiter-repo", str(repository), "--aiter-commit", commit or head]
    got, report = world(held_for_constants(), extra=read(of_the_kernel()) + named)
    assert ids(got, "check") == ["Q1"] and why in report, report


def test_a_file_that_the_commit_holds_otherwise_voids_the_record(world, read, tmp_path):
    repository, commit = committed(tmp_path, AITER | {"csrc/quant.cu": "float n = max(m, 1e-8f);\n"})
    sampled(read)
    named = ["--aiter-repo", str(repository), "--aiter-commit", commit]
    got, report = world(held_for_constants(), extra=read(of_the_kernel()) + named)
    assert ids(got, "check") == ["Q1"] and "csrc/quant.cu is not the file that was read" in report


@pytest.mark.parametrize("named", [["--aiter-repo", "."], ["--aiter-commit", "0" * 40]])
def test_the_repository_and_the_commit_go_together(world, read, named):
    with pytest.raises(SystemExit, match="go together"):
        world(held_for_constants(), extra=read(record()) + named)


ROWS = {
    "status": "differ",
    "native_only": ["1e-05", "1e-30"],
    "contract_only": ["1e-10"],
    "differ": [{"purpose": "floor", "native": ["1e-30"], "contract": ["1e-10"]}],
    "unread": [{"purpose": "epsilon", "native_only": ["1e-05"], "contract_only": []}],
}


@pytest.mark.parametrize(
    "constants, line, asked",
    [
        (
            ROWS,
            "**Constants differ**: floor: native has 1e-30, the contract has 1e-10",
            "the two sides differ in",
        ),
        (
            ROWS | {"status": "unread"},
            "**Constants not read on both sides**: epsilon: only native has 1e-05",
            "one side was not read to have",
        ),
        (
            APART,
            "**Constants differ**: only native has 1e-30, only the contract has 1e-10",
            "the two sides differ in",
        ),
    ],
)
def test_the_report_says_which_values_the_checker_sets_apart(world, constants, line, asked):
    got, report = world(held_for_constants(constants), compared={})
    assert ids(got, "check") == ["Q1"] and line in report, report
    assert asked in got["check"][0]["not_compared"]
    short = comparison(reaches=["1e-30", "1e-10"])
    more = constants != APART  # the value that only the other purpose has is to be reached as well
    assert ids(world(held_for_constants(constants), compared={"g1:Q1": short})[0], "check") == (
        ["Q1"] if more else []
    )


@pytest.mark.parametrize(
    "compiled, says",
    [
        ({}, "Compiled code was not read"),
        ({"compiled": {"why": "no source"}}, "Compiled code was not read"),
        (
            {"compiled": {"commit": "0", "read": {"f": ["k.cu:1"]}}},
            "the sampled kernels' own bodies were read",
        ),
    ],
)
def test_the_report_says_whether_compiled_code_was_read(world, compiled, says):
    report = world(held_for_constants({"status": "same"} | compiled), compared={})[1]
    assert says in report, report
