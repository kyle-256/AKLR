"""Stages ⑤ to ⑦ of the flow: every question has somewhere to go, a change is written and checked behind the guard list
and the sandbox's boundary, a chain that ended is not run again, and only the environment's reasons take a change that
was not decided further. No model, no card and no sandbox: the gate and the chain are stood in for."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.flow import report, routing, state  # noqa: E402
from discover.flow.interface import FAILED, JUDGED, PASSED, Stop  # noqa: E402
from discover.flow.stages import patch, triage, verify  # noqa: E402

ROUTED = {"handed_over": True, "id": "decode-q1"}


def ranked(section="reuse", verdict="route_missing", **more):
    return {"id": "Q1", "phase": "decode", "section": section, "verdict": verdict} | more


def short(*statuses, needs="kernel"):
    """A ranked question whose entry lacks points of these statuses."""
    return ranked("kernel", needs=[needs], originals=[{"points": [{"status": one} for one in statuses]}])


@pytest.mark.parametrize(
    ("given", "kind", "destination"),
    [
        ({"row": ranked(), "handed": ROUTED}, "route", ""),
        ({"row": ranked("check"), "handed": ROUTED}, "route", ""),
        ({"row": ranked("check"), "handed": ROUTED, "held": "constants"}, "measure", "to_measure"),
        ({"row": short("no_schema"), "handed": ROUTED}, "kernel", "kernel_target"),
        ({"row": short("no_point_same_precision", "no_schema"), "handed": ROUTED}, "kernel", "kernel_target"),
        ({"row": short("not_qualified", needs="faster_kernel"), "handed": ROUTED}, "kernel", "kernel_target"),
        # a shape that is not listed, one part of which may be served: the route is written and the check says
        ({"row": short("no_workload"), "handed": ROUTED}, "route", ""),
        ({"row": short("no_workload", "no_schema"), "handed": ROUTED}, "route", ""),
        ({"row": ranked("kernel", needs=["kernel"]), "handed": ROUTED}, "route", ""),
        ({"row": ranked("kernel", needs=["measurement"]), "handed": ROUTED}, "route", ""),
        ({"row": ranked("hold", holds={"replaces_aiter": None})}, "person", "waits_for_person"),
        ({"row": ranked("low"), "handed": ROUTED}, "later", "not_tried"),
        ({"row": ranked("kernel", "points_missing"), "tiers": ["measure"]}, "measure", "to_measure"),
        # one question stands for several points: those that can be measured go on
        ({"row": ranked("kernel", "points_missing"), "tiers": ["try", "write"]}, "measure", "to_measure"),
        (
            {"row": ranked("kernel", "points_missing"), "tiers": ["measure", "faster"]},
            "measure",
            "to_measure",
        ),
        (
            {"row": ranked("kernel", "points_missing"), "tiers": ["write", "unkeyed"]},
            "kernel",
            "kernel_target",
        ),
        ({"row": ranked("reuse", "points_missing"), "tiers": ["served"]}, "later", "not_tried"),
        ({"row": ranked("kernel", "points_missing"), "tiers": ["unkeyed"]}, "unclear", "cannot_judge"),
        ({"row": ranked(), "handed": {"outlet": "precedent"}}, "person", "waits_for_person"),
        ({"row": ranked(), "handed": {"outlet": "aiter_provider"}}, "kernel", "kernel_target"),
        ({"row": ranked(), "handed": {"why": "no takeover"}}, "unclear", "cannot_judge"),
        ({"row": ranked()}, "unclear", "cannot_judge"),
        ({"row": ranked("said", "undecided")}, "unclear", "cannot_judge"),
        ({"row": ranked("said", "new_contract")}, "kernel", "kernel_target"),
        ({"row": ranked("said", "copy_only")}, "later", "not_tried"),
    ],
)
def test_every_question_has_somewhere_to_go(given, kind, destination):
    place = routing.place(given["row"], given.get("handed"), given.get("tiers", ()), given.get("held"))
    assert (place.kind, place.destination) == (kind, destination)
    assert place.reason and place.why


DIFFERS = ["one side rounds once more; an empty row gives 0 there\nand nan here"]


def on_hold(*holds, **more):
    return ranked("hold", holds=dict.fromkeys(holds), **more)


def test_a_question_held_on_a_difference_of_numbers_alone_goes_on_where_the_case_leaves_it_to_the_card():
    def placed(row, differs=DIFFERS, handed=ROUTED):
        return routing.place(row, handed, differs=differs)

    assert placed(on_hold("numeric_difference")).kind == "route"
    assert placed(on_hold("numeric_difference"), differs=[]).kind == "person"
    assert placed(on_hold("numeric_difference", needs=["faster_kernel"])).kind == "kernel"
    assert placed(on_hold("numeric_difference"), handed={"why": "no takeover"}).destination == "cannot_judge"
    assert placed(on_hold()).kind == "person"


@pytest.mark.parametrize(
    "other",
    [
        "constants",
        "other_arithmetic",
        "less_exact",
        "accuracy_failed",
        "points_unread",
        "rule_unread",
        "replaces_aiter",
        "other_version",
        "does_not_bind",
        "params_incomplete",
        "incomplete",
        "doubted",
        "not_confirmed",
        "changed",
    ],
)
def test_one_more_hold_of_any_kind_keeps_the_question_from_going_on(other):
    for holds in ((other,), ("numeric_difference", other)):
        place = routing.place(on_hold(*holds), ROUTED, differs=DIFFERS)
        assert (place.kind, place.destination) == ("person", "waits_for_person"), holds


@pytest.mark.parametrize("holds", [("numeric_difference",), ("numeric_difference", "less_exact")])
def test_the_stated_difference_goes_with_the_candidate(tmp_path, holds):
    case = case_of(tmp_path / "targets/decode-q1") / "case.json"
    case.write_text(json.dumps(json.loads(case.read_text()) | {"numeric_difference": DIFFERS}))
    handed = {("decode", "Q1"): ROUTED}
    outcome = triage.judged(None, tmp_path, "decode-Q1", on_hold(*holds), handed, {})
    if len(holds) == 1:
        assert outcome.status == PASSED and outcome.facts["numeric_difference"] == DIFFERS
    else:
        assert (outcome.status, outcome.destination) == (JUDGED, "waits_for_person")
        assert "numeric_difference" not in outcome.facts


def test_the_report_says_what_of_a_stated_difference_nobody_has_checked():
    held = {"destination": "kept", "history": [{"reason": ""}], "stage": "compare", "status": PASSED}
    said = {"ended": "complete", "used": {"machine_starts": 1, "card_hours": 0}, "stages": []}
    said |= {"earlier_programs": [], "interventions": []}
    said["candidates"] = {"decode-Q1": held | {"numeric_difference": DIFFERS}}
    line = next(one for one in report.markdown(said).splitlines() if one.startswith("decode-Q1: "))
    assert "an empty row gives 0 there and nan here." in line  # on one line, whatever the analysis wrote
    assert "count as not checked" in line and "before this is merged" in line
    said["candidates"] = {"decode-Q1": held}
    assert "not checked" not in report.markdown(said)


def checked(verdict="taken", status="match", states=("served",), **more):
    said = {"verdict": verdict, "why": "w", "numbers": {"status": status}, "kernel_state": list(states)}
    return said | ({"wiring": "taken"} if status == "unchecked" and states else {}) | more


PASSING = {"tests": {"exit": 0, "wired": True}}


@pytest.mark.parametrize(
    ("row", "result", "facts", "destination"),
    [
        (PASSING, checked(), ("taken", "match", ""), None),
        (PASSING, checked("undecided", "unchecked", cause_code="no_reference"),
         ("taken", "unchecked", "no_reference"), None),
        (PASSING, checked("undecided", "unchecked"), ("taken", "unchecked", ""), "cannot_judge"),
        (PASSING, checked(states=["not_measured"]), ("taken", "match", ""), "to_measure"),
        (PASSING, checked(states=["served", "no_schema"]), ("taken", "match", ""), "kernel_target"),
        (PASSING, checked("not_taken", "differ", ()), ("not_taken", "differ", ""), "cannot_judge"),
        (PASSING, {"verdict": "not_taken", "why": "w"}, ("not_taken", "unchecked", ""), "cannot_judge"),
        (PASSING, {"verdict": "undecided", "why": "w"}, ("undecided", "unchecked", ""), "cannot_judge"),
        (PASSING, {"verdict": "undecided", "why": "w", "cause_code": "aiter_version"},
         ("undecided", "unchecked", "aiter_version"), None),
        ({"tests": {"exit": 1}}, checked(), ("taken", "match", ""), "cannot_judge"),
        ({}, checked(), ("taken", "match", ""), "cannot_judge"),
        ({"tests": {"exit": 0, "doubles_unheld": True}}, checked(), ("taken", "match", ""), "cannot_judge"),
        ({"tests": {"exit": 0}}, checked(), ("taken", "match", ""), "cannot_judge"),
    ],
)  # fmt: skip
def test_what_the_check_said_decides_where_a_change_goes(row, result, facts, destination):
    said, place = routing.after_check(row, result)
    assert (said["wiring"], said["numbers"], said["cause"]) == facts
    assert (place and place.destination) == destination


def test_the_reason_keeps_what_became_of_the_builder():
    result = {"verdict": "undecided", "why": "the sample gives no value for parameter 'self' of f"}
    row = PASSING | {"why": f"{result['why']}; no builder made them: 3 tries, the last: it does not stand"}
    assert routing.after_check(row, result)[1].why == row["why"]
    # a row that says something else is not put in the record's place
    assert routing.after_check(PASSING | {"why": "not asked for"}, result)[1].why == result["why"]


def test_a_return_to_the_writer_is_in_the_stage_and_the_report():
    hit = {"file": "tests/plugins/sglang/t.py", "lines": [2, 9], "rule": "calls vars"}
    said = patch.sent_back({"hits": [hit], "tests": None})
    assert said == "tests/plugins/sglang/t.py:2/9 calls vars"
    lost = patch.sent_back({"hits": [hit], "left": "the writer left no change"})
    assert lost == f"{said} (no other change came of it: the writer left no change)"
    held = {"destination": "cannot_judge", "history": [], "stage": "card", "status": "judged"}
    record = {"ended": "complete", "used": {"machine_starts": 0, "card_hours": 0}, "stages": []}
    record |= {"earlier_programs": [], "interventions": []}
    record["candidates"] = {"a": held | {"writer_returns": [said, lost]}}
    text = report.markdown(record)
    assert f"the change went back to its writer 2 time(s): {said}; then {lost}." in text


def test_a_change_let_on_for_its_value_read_says_so_wherever_it_is_named():
    where = "aklr/plugins/sglang/route.py:9"
    result = {"verdict": "undecided", "why": "w", "cause_code": "reads_values", "reads_values": where}
    facts, place = routing.after_check(PASSING, result)
    assert place is None and facts["value_read"] == where
    assert (facts["wiring"], facts["numbers"], facts["cause"]) == ("undecided", "unchecked", "reads_values")
    # without the cause nothing of it goes on, and nothing is said of a read
    facts, place = routing.after_check(PASSING, {"verdict": "undecided", "why": "w"})
    assert place.destination == "cannot_judge" and "value_read" not in facts
    said = {"ended": "complete", "used": {"machine_starts": 0, "card_hours": 0}, "stages": []}
    held = {"destination": "cannot_judge", "history": [], "stage": "card", "status": "judged"}
    said |= {"earlier_programs": [], "interventions": [], "candidates": {"a": held | {"value_read": where}}}
    text = report.markdown(said)
    assert f"a: {routing.reads_a_value(where)}" in text and "once more" in text
    said["candidates"]["a"] = held
    assert "reads a tensor" not in report.markdown(said)


def case_of(directory, function="f"):
    directory.mkdir(parents=True)
    case = {"call_site": {"file": "a.py", "function": function}, "takeover": {"contract": "gemm@1.0"}}
    (directory / "case.json").write_text(json.dumps(case))
    (directory / "target.json").write_text(json.dumps({"id": directory.name}))
    return directory


def test_a_route_goes_on_with_its_case_and_a_kernel_to_write_with_its_target(tmp_path):
    case_of(tmp_path / "targets/decode-q1")
    handed, context = {("decode", "Q1"): ROUTED}, None  # read only of a candidate that is to be measured
    outcome = triage.judged(context, tmp_path, "decode-Q1", ranked(), handed, {})
    assert outcome.status == PASSED
    assert outcome.outputs == {"triage": "decode-Q1.json", "case": "targets/decode-q1"}
    assert outcome.facts == {"class": "route", "handoff": "decode-q1"}
    outcome = triage.judged(context, tmp_path, "decode-Q1", short("no_schema"), handed, {})
    assert (outcome.status, outcome.destination) == (JUDGED, "kernel_target")
    assert json.loads((tmp_path / outcome.outputs["target"]).read_text()) == {"id": "decode-q1"}


# a gate and a chain: the guard list takes the files unless "refuse" stands beside it; a chain writes what chain.py
# leaves for the questions it is given, and counts itself
GATE = """
import json, pathlib, sys
here = pathlib.Path(__file__).parent
_, _, script, *args = sys.argv
if script == "verify.py":
    sys.exit(3 if (here / "refuse").exists() else 0)
spec = json.loads((here / "spec.json").read_text())
out = pathlib.Path(args[args.index("--out") + 1])
ids = args[args.index("--only") + 1 :]
with open(here / "chains", "a") as said:
    said.write(" ".join(ids) + "\\n")
if spec.get("fails"):
    sys.exit(1)
rows = []
for i in ids:
    one = spec["rows"].get(i, {})
    side = i.split("-")[0]
    (out / "handoff" / side / i).mkdir(parents=True)
    (out / "handoff" / side / i / "case.json").write_text("{}")
    (out / "write" / i).mkdir(parents=True)
    name = one.get("file", "aklr/plugins/" + i + ".py")
    patch = f"diff --git a/{name} b/{name}\\nnew file mode 100644\\n--- /dev/null\\n+++ b/{name}\\n@@ -0,0 +1 @@\\n+x = 1\\n"
    (out / "write" / i / "plugin.patch").write_text(patch)
    (out / "write" / i / "verify.json").write_text(json.dumps(one.get("verify", {})))
    rows.append({"id": i, "level": "served", "outcome": "wired_and_served", "tests": {"exit": 0, "wired": True}} | one.get("row", {}))
for side in {i.split("-")[0] for i in ids}:
    index = [{"id": i, "holds": []} for i in ids if i.split("-")[0] == side]
    (out / "handoff" / side / "index.json").write_text(json.dumps(index))
(out / "summary.json").write_text(json.dumps({"base": "b", "rows": rows}))
(out / "write" / "rows.json").write_text(json.dumps({"model_use": {"refused": spec.get("refused", 0)}}))
"""
BOUNDARY = """
import json, pathlib, sys
out = sys.argv[sys.argv.index("--out") + 1]
passed = not pathlib.Path(__file__).with_name("broken").exists()
pathlib.Path(out).write_text(json.dumps({"passed": passed, "faults": [] if passed else ["network"]}))
sys.exit(0 if passed else 1)
"""


class Run:
    """What ⑥ and ⑦ read of the engine's context."""

    rehearsal = False
    redo = ()

    def __init__(self, root, monkeypatch, functions, rows=None, **spec):
        self.root = root
        fake = root / "fake"
        fake.mkdir()
        (fake / "gate.py").write_text(GATE)
        (fake / "boundary.py").write_text(BOUNDARY)
        (fake / "spec.json").write_text(json.dumps({"rows": rows or {}} | spec))
        monkeypatch.setattr(patch, "FLOW", fake)
        self.fake = fake
        tree = root / "tree"
        tree.mkdir()
        subprocess.run(["git", "-C", str(tree), "init", "-q"], check=True)
        (root / "image/rootfs").mkdir(parents=True)
        (root / "image/config.json").write_text("{}")
        check = {"gate": ["{python}", str(fake / "gate.py")], "image": str(root / "image")}
        self.runner = {"tree": str(tree), "check": check}
        self.fixed = {"tree": "c" * 40}
        (root / "entry.json").write_text(json.dumps({"capture": str(root / "capture")}))
        self.ids = {f"decode-Q{n}": f"decode-q{n}" for n in range(1, len(functions) + 1)}
        self.cases = {
            hid: case_of(root / "cases" / hid, function)
            for hid, function in zip(self.ids.values(), functions, strict=True)
        }
        self.outputs = {}

    def output(self, stage, name, item=None):
        if stage == "discover":
            return self.root / "discover/candidates.json"
        if stage == "sample":
            return self.root / "entry.json"
        if stage == "triage":
            return self.cases[self.ids[item]]
        directory, outcome = self.outputs[item]
        return directory / outcome.outputs[name]

    def facts(self, stage, item):
        return {"handoff": self.ids[item]}

    def model_budget(self, directory):
        path = Path(directory) / "budget.json"
        state.write_json(path, {"requests": 10, "weights": {"cache_read": 0.1}})
        return path

    def log(self, message):
        pass

    def chains(self):
        said = self.fake / "chains"
        return said.read_text().splitlines() if said.exists() else []

    def patch(self, attempt):
        out = self.root / f"records/06-patch/attempt-{attempt}"
        out.mkdir(parents=True)
        outcomes = patch.Patch().run(self, out, list(self.ids))
        self.outputs = {item: (out, outcome) for item, outcome in outcomes.items()}
        return out, outcomes


def test_one_change_is_one_chain_and_a_chain_that_ended_is_not_run_again(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, ["f", "f", "g"])
    out, outcomes = run.patch(1)
    assert sorted(run.chains()) == ["decode-q1 decode-q2", "decode-q3"]
    assert [o.status for o in outcomes.values()] == [PASSED] * 3
    one = outcomes["decode-Q1"]
    chain = out / one.outputs["chain"]
    assert [r["id"] for r in json.loads((chain / "summary.json").read_text())["rows"]] == ["decode-q1"]
    assert [r["id"] for r in json.loads((chain / "handoff/decode/index.json").read_text())] == ["decode-q1"]
    assert (out / one.outputs["patch"]).read_bytes() == (chain / "write/decode-q1/plugin.patch").read_bytes()
    assert not (chain / "write/decode-q2").exists()
    _, again = run.patch(2)
    assert len(run.chains()) == 2 and [o.status for o in again.values()] == [PASSED] * 3
    # another case for one change: that chain alone is run again
    (run.cases["decode-q3"] / "target.json").write_text("{}")
    run.patch(3)
    assert run.chains()[2:] == ["decode-q3"]


def test_the_returns_a_chain_records_are_facts_of_its_candidate(tmp_path, monkeypatch):
    back = {"hits": [{"file": "tests/plugins/sglang/t.py", "lines": [4], "rule": "calls vars"}]}
    run = Run(tmp_path, monkeypatch, ["f"], rows={"decode-q1": {"row": {"returns": [back]}}})
    _, outcomes = run.patch(1)
    assert outcomes["decode-Q1"].facts["writer_returns"] == ["tests/plugins/sglang/t.py:4 calls vars"]


def test_a_chain_that_did_not_end_is_run_again_and_judges_nothing(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, ["f"], fails=True)
    _, outcomes = run.patch(1)
    assert (outcomes["decode-Q1"].status, outcomes["decode-Q1"].reason) == (FAILED, "chain_failed")
    run.patch(2)
    assert len(run.chains()) == 2


def test_a_redo_runs_the_chain_again_and_later_attempts_take_the_new_one(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, ["f", "g"])
    run.patch(9)
    spec = run.fake / "spec.json"
    spec.write_text(json.dumps({"rows": {"decode-q2": {"file": "aklr/plugins/anew.py"}}}))
    run.redo = {"patch:decode-Q2"}
    run.patch(10)
    assert run.chains()[2:] == ["decode-q2"]
    run.redo = ()
    out, outcomes = run.patch(11)
    assert len(run.chains()) == 3
    assert "anew.py" in (out / outcomes["decode-Q2"].outputs["patch"]).read_text()
    run.redo = {"patch"}
    run.patch(12)
    assert sorted(run.chains()[3:]) == ["decode-q1", "decode-q2"]


def test_a_redo_that_did_not_end_does_not_fall_back_to_the_chain_before_it(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, ["f"])
    run.patch(1)
    spec = run.fake / "spec.json"
    spec.write_text(json.dumps({"rows": {}, "fails": True}))
    run.redo = {"patch"}
    run.patch(2)
    run.redo = ()
    spec.write_text(json.dumps({"rows": {}}))
    _, outcomes = run.patch(3)
    assert len(run.chains()) == 3 and outcomes["decode-Q1"].status == PASSED


@pytest.mark.parametrize(
    ("said", "status", "reason", "destination"),
    [
        ({"row": {"outcome": "nothing_written"}}, JUDGED, "nothing_written", "cannot_judge"),
        ({"row": {"outcome": "no_tree"}}, FAILED, "writer_not_run", ""),
        ({"row": {"widened": [{"n": 4}]}}, JUDGED, "widened", "waits_for_person"),
        ({"row": {"level": "not_handed_over"}}, FAILED, "no_row", ""),
        ({"file": "aklr/core/x.py"}, JUDGED, "out_of_scope", "cannot_judge"),
    ],
)
def test_a_question_the_chain_left_without_a_change_goes_no_further(
    tmp_path, monkeypatch, said, status, reason, destination
):
    run = Run(tmp_path, monkeypatch, ["f"], rows={"decode-q1": said})
    _, outcomes = run.patch(1)
    outcome = outcomes["decode-Q1"]
    assert (outcome.status, outcome.reason, outcome.destination) == (status, reason, destination)


@pytest.mark.parametrize(("marker", "reason"), [("refuse", "guard_changed"), ("broken", "boundary_failed")])
def test_no_chain_is_started_past_the_guard_list_or_a_broken_boundary(tmp_path, monkeypatch, marker, reason):
    run = Run(tmp_path, monkeypatch, ["f"])
    (run.fake / marker).touch()
    with pytest.raises(Stop) as stopped:
        run.patch(1)
    assert stopped.value.reason == reason and not run.chains()


def test_a_runner_that_does_not_say_how_to_check_starts_nothing(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, ["f"])
    del run.runner["check"]["gate"]
    with pytest.raises(Stop) as stopped:
        run.patch(1)
    assert stopped.value.reason == "check_not_configured" and not run.chains()


@pytest.mark.parametrize(
    ("change", "faults"),
    [
        ({}, []),
        ({"gate": []}, ['it needs "gate", a command as a list of words']),
        ({"gate": "python gate.py"}, ['it needs "gate", a command as a list of words']),
        ({"image": None}, ['it needs "image", a directory']),
        ({"image": "{tmp}/nothing"}, ['"image" has no rootfs', '"image" has no config.json']),
        ({"image": "{tmp}"}, []),  # a directory that holds unpacked images
        ({"aiter_repo": "{tmp}/absent"}, ['"aiter_repo" is not a directory']),
        ({"target_python": 3}, ['"target_python" is not a command']),
        ({"parallel": 0}, ['"parallel" is not a number of chains, 1 or more']),
        ({"parallel": True}, ['"parallel" is not a number of chains, 1 or more']),
    ],
)
def test_what_a_runner_s_check_lacks_is_said_without_running_anything(tmp_path, change, faults):
    (tmp_path / "image/rootfs").mkdir(parents=True)
    (tmp_path / "image/config.json").write_text("{}")
    check = {"gate": ["gate"], "image": str(tmp_path / "image")}
    check |= {k: v.replace("{tmp}", str(tmp_path)) if isinstance(v, str) else v for k, v in change.items()}
    assert patch.check_faults({"check": check}) == faults


def test_a_runner_without_a_check_lacks_both_of_what_it_needs():
    assert patch.check_faults({}) == ['it needs "gate", a command, and "image", a directory']


def test_the_check_of_each_change_is_judged_and_its_chain_goes_with_it(tmp_path, monkeypatch):
    wired = {"verdict": "taken", "numbers": {"status": "match"}, "kernel_state": ["served"]}
    blind = {"verdict": "undecided", "why": "w", "cause_code": "missing_module"}
    wrong = {"verdict": "not_taken", "why": "the numbers differ", "numbers": {"status": "differ"}}
    rows = {f"decode-q{n}": {"verify": said} for n, said in enumerate((wired, blind, wrong), 1)}
    run = Run(tmp_path, monkeypatch, ["f", "g", "h"], rows=rows)
    run.patch(1)
    out = tmp_path / "records/07-verify/attempt-1"
    out.mkdir(parents=True)
    outcomes = verify.Verify().run(run, out, list(run.ids))
    assert [o.status for o in outcomes.values()] == [PASSED, PASSED, JUDGED]
    assert outcomes["decode-Q2"].facts == {
        "wiring": "undecided",
        "numbers": "unchecked",
        "cause": "missing_module",
    }
    assert (outcomes["decode-Q3"].reason, outcomes["decode-Q3"].destination) == (
        "wrong_numbers",
        "cannot_judge",
    )
    assert json.loads((out / "decode-Q1.json").read_text()) == wired
    assert (out / outcomes["decode-Q1"].outputs["chain"] / "write/decode-q1/plugin.patch").is_file()


def test_a_change_is_not_judged_without_a_boundary_that_held(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, ["f"])
    out, outcomes = run.patch(1)
    (out / outcomes["decode-Q1"].outputs["boundary"]).write_text('{"passed": false, "faults": ["network"]}')
    with pytest.raises(Stop, match="network"):
        verify.Verify().run(run, tmp_path, ["decode-Q1"])


def test_a_kept_chain_that_was_changed_since_is_run_again(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, ["f"])
    out, _ = run.patch(1)
    [done] = out.glob("groups/*/done.json")
    (done.parent / "chain/write/decode-q1/verify.json").write_text('{"verdict": "taken"}')
    run.patch(2)
    assert len(run.chains()) == 2


@pytest.mark.parametrize("row", [{"outcome": "nothing_written"}, {"verdict": "undecided"}])
def test_a_chain_the_model_limit_cut_short_judges_nothing_and_is_run_again(tmp_path, monkeypatch, row):
    run = Run(tmp_path, monkeypatch, ["f"], rows={"decode-q1": {"row": row}}, refused=2)
    _, outcomes = run.patch(1)
    assert (outcomes["decode-Q1"].status, outcomes["decode-Q1"].reason) == (FAILED, "limit_model_use")
    run.patch(2)
    assert len(run.chains()) == 2
