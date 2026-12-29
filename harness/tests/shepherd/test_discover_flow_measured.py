"""⑧ to ⑩ of a candidate that is to be measured: what the card's machine brings back is taken only where it is the
frozen schema file with new numbers in the compared rows, and what was measured in B is what is kept. The machine is the
stand-in of discover.fake_machine; nothing here needs a card or imports AKLR."""

import contextlib
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover.flow import engine, report, state  # noqa: E402
from discover.flow.interface import FAILED, JUDGED, PASSED, Done, ItemStage, Outcome, Stage  # noqa: E402
from discover.flow.stages.card import Card  # noqa: E402
from discover.flow.stages.compare import Compare, judge  # noqa: E402
from discover.flow.stages.decide import Decide  # noqa: E402

ITEM = "decode-q1"
NAME = "aklr/plugins/a_plugin/kernels/abc/h.json"
SITES = {"a_contract@1.0": "a_module.Class.method"}
IMAGE = "registry/image@sha256:" + "a" * 64
GOAL = {"metric": "total_token_throughput", "points": [4], "repeats": 2}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def text_of(said):
    return json.dumps(said, indent=2) + "\n"


# two sizes, the first of them the one the sample lacks a measurement for
FROZEN = {"contract_id": "a_contract@1.0", "workloads": [{"axes": {"n": 16}}, {"axes": {"n": 32}}]}
NUMBERS = {"accuracy": "passed", "speedup": 1.2, "microseconds": 3.0}

MACHINE = """
import json, sys
from pathlib import Path

said = json.loads(Path(sys.argv[1]).read_text())
job, out = Path(sys.argv[2]), Path(sys.argv[3])
sent = json.loads(job.read_text())
assert all((job.parent / path).exists() for path in sent["candidates"]["decode-q1"].values())


def write(name, text):
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(text)


write("isolation_check.json", json.dumps({"passed": True, "stand_in": True}))
for name, text in said["files"].items():
    write(name, text)
for name, target in said.get("links", {}).items():
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).symlink_to(target)
"""


class Run:
    """What the card stage reads of the stages before it, and a machine that writes what it is told to."""

    def __init__(self, tmp_path, compared=({"n": 16},)):
        self.at = tmp_path
        plan = tmp_path / "plan"
        held = plan / "schemas" / NAME
        held.parent.mkdir(parents=True)
        held.write_text(text_of(FROZEN))
        entry = {
            "schema": NAME,
            "sha256": sha(text_of(FROZEN)),
            "rows": list(compared),
            "contract": "a_contract",
        }
        (plan / "plan.json").write_text(json.dumps({"entries": [entry]}))
        (plan / "server.json").write_text("{}")
        kept = tmp_path / "sample"
        (kept / "capture").mkdir(parents=True)
        (kept / "capture/manifest.json").write_text("{}")
        (kept / "plan.json").write_text("{}")
        (tmp_path / "entry.json").write_text(json.dumps({"sha256": str(kept / "sample.sha256")}))
        (tmp_path / "triage.json").write_text("{}")
        (tmp_path / "candidates.json").write_text(json.dumps({ITEM: {"section": "kernel"}}))
        (tmp_path / "machine.py").write_text(MACHINE)
        self.outputs = {
            ("discover", "candidates"): tmp_path / "candidates.json",
            ("sample", "entry"): tmp_path / "entry.json",
            ("patch", "measure_plan"): plan,
            ("triage", "triage"): tmp_path / "triage.json",
        }
        self.tables = {
            "triage": {ITEM: {"outputs": {"triage": {}}, "facts": {}}},
            "patch": {ITEM: {"outputs": {"measure_plan": {}}, "facts": {"sites": SITES}}},
            "verify": {ITEM: {"outputs": {}, "facts": {}}},
            "review": {ITEM: {"outputs": {}, "facts": {}}},
        }

    def context(self, out):
        program = [sys.executable, str(self.at / "machine.py"), str(self.at / "says.json"), "{job}", "{out}"]
        runner = {"programs": {"card": program}, "provider": "fake", "limits_s": {}, "tree": str(self.at)}
        runner |= {"provider_settings": {"state": str(self.at / "fake")}, "poll_s": 0.05}
        runner["check"] = {"image_ref": IMAGE}
        return SimpleNamespace(
            runner=runner,
            config={"goal": GOAL, "workload": "a/workload", "concurrency": 4, "gpus": 1},
            rehearsal=True,
            facts=lambda stage, *_: {"gpus": 1} if stage == "preflight" else {},
            items=lambda name: self.tables.get(name, {}),
            record=lambda _: ({"candidates": [ITEM]}, None),
            output=lambda stage, name, item=None: self.outputs.get(
                (stage, name), out / "machine/measured" / ITEM
            ),
            machine=lambda *_: contextlib.nullcontext(),
            queue_s=lambda configured: configured,
            admission=lambda: None,  # a run with no authorization
            log=print,
        )

    def card(self, files, links=None):
        """⑧ with a machine that writes ``files``; (the job it was given, the outcome)."""
        (self.at / "says.json").write_text(json.dumps({"files": files, "links": links or {}}))
        out = self.at / "out"
        out.mkdir()
        outcome = Card().run(self.context(out), out, [ITEM])[ITEM]
        return json.loads((out / "job/job.json").read_text()), outcome


def test_the_machine_is_told_which_kernels_ended_an_earlier_measurement(tmp_path):
    prepared = Run(tmp_path)
    ended = {"from": NAME, "schema": NAME, "crash": "signal 6"}
    earlier = tmp_path / "attempt-0"
    (earlier / f"machine/measured/{ITEM}").mkdir(parents=True)
    (earlier / f"machine/measured/{ITEM}/results.json").write_text(json.dumps([ended]))
    (earlier / f"job/inputs/{ITEM}/measure_plan").mkdir(parents=True)
    (earlier / f"job/inputs/{ITEM}/measure_plan/plan.json").write_text(json.dumps({"entries": [ended]}))
    job, _ = prepared.card({})
    told = tmp_path / "out/job" / job["candidates"][ITEM]["measure_plan"] / "faulted.json"
    assert json.loads(told.read_text()) == [[NAME, NAME.rsplit("/", 2)[-2]]]


def test_the_machine_is_told_the_workload_s_image_where_the_runner_names_none(tmp_path):
    prepared = Run(tmp_path)
    (tmp_path / "says.json").write_text(json.dumps({"files": {}, "links": {}}))
    out = tmp_path / "out"
    out.mkdir()
    context = prepared.context(out)
    held = {"check_image_ref": IMAGE, "check_aiter": "1" * 40}
    context.runner["check"], context.places = {}, {"preflight": None}
    context.record = lambda name: ({"candidates": [ITEM], "facts": held}, None)
    Card().run(context, out, [ITEM])
    assert json.loads((out / "job/job.json").read_text())["image_ref"] == IMAGE


def measured_file(rows=((0, NUMBERS),), **top):
    said = json.loads(json.dumps(FROZEN)) | top
    for index, numbers in rows:
        said["workloads"][index] |= numbers
    return text_of(said)


def brought(accepted=None, failed="", says=None, result=None, record=None):
    """The files of a machine that measured the plan's one schema file: ``accepted`` its new text, or None with
    ``failed`` saying why there is none; ``says``, ``result`` and ``record`` what differs from an honest record."""
    one = {"contract": "a_contract", "schema": NAME, "rows": [{"n": 16}], "suggested": accepted is not None}
    one |= {"failed": failed, "why": "the numbers" if failed else ""}
    held = {"stand_in": True}
    files = {}
    if accepted is not None:
        named = {"file": NAME, "tree": NAME, "sha256": sha(accepted), "rows": [{"n": 16}]}
        one["accepted"] = named | (says or {})
        files[f"measured/{ITEM}/accepted/{NAME}"] = accepted
        held |= {
            "schemas": {NAME: sha(accepted)},
            "hit": {"served": True},
            "precision": {"above_native": False},
        }
        held["vram"] = {"fits": True}
        files[f"compare/{ITEM}.json"] = "{}"
    files[f"measured/{ITEM}/results.json"] = json.dumps([one | (result or {})])
    files[f"card/{ITEM}.json"] = json.dumps(held | (record or {}))
    return files


def test_an_accepted_file_goes_on_and_the_machine_is_told_what_to_measure(tmp_path):
    job, outcome = Run(tmp_path).card(brought(measured_file()))
    assert job["image_ref"] == IMAGE and job["sites"] == {ITEM: SITES}
    assert job["candidates"][ITEM]["measure_plan"] == f"inputs/{ITEM}/measure_plan"
    sent = tmp_path / "out/job/inputs" / ITEM / "measure_plan"
    assert sorted(p.relative_to(sent).as_posix() for p in sent.rglob("*.json")) == [
        "plan.json",
        f"schemas/{NAME}",
        "server.json",
    ]
    assert outcome.status == PASSED, outcome
    assert outcome.facts["schemas"] == {NAME: sha(measured_file())}
    assert outcome.facts["rules"] == {"hit": True, "precision": True, "vram": True}
    assert outcome.outputs["measured"] == f"machine/measured/{ITEM}"


@pytest.mark.parametrize(
    "files, said",
    [
        (brought(measured_file(rows=((0, NUMBERS), (1, NUMBERS)))), "were not compared"),
        (brought(measured_file(rows=((0, NUMBERS | {"accuracy": "failed"}),))), "not passed"),
        (brought(measured_file(contract_id="another@1.0")), "more than the numbers measured"),
        (brought(measured_file(), says={"sha256": "0" * 64}), "not the one the result names"),
        (brought(measured_file(), says={"tree": "aklr/core/other.json"}), "not named as the frozen one"),
        (brought(measured_file(), says={"file": "../" + NAME}), "not named as the frozen one"),
        (brought(measured_file(), says={"rows": None}), "does not say which of the compared rows"),
        (brought(measured_file(), says={"rows": [{"n": 32}]}), "does not say which of the compared rows"),
        (brought(measured_file(), record={"schemas": {NAME: "0" * 64}}), "exactly the accepted files"),
        (brought(measured_file(), result={"schema": "aklr/plugins/other.json"}), "not of the plan's"),
    ],
)
def test_a_returned_file_that_is_more_than_the_compared_numbers_is_not_taken(tmp_path, files, said):
    _, outcome = Run(tmp_path).card(files)
    assert (outcome.status, outcome.reason) == (FAILED, "measurement_record"), outcome
    assert said in outcome.error


@pytest.mark.parametrize(
    "rows, said",
    [(((0, NUMBERS),), ""), (((0, NUMBERS), (1, NUMBERS)), "a row it is not accepted for changes")],
)
def test_a_row_another_kernel_won_stays_as_it_was_frozen(tmp_path, rows, said):
    run = Run(tmp_path, compared=({"n": 16}, {"n": 32}))
    _, outcome = run.card(brought(measured_file(rows=rows)))
    if not said:
        assert outcome.status == PASSED, outcome
    else:
        assert (outcome.status, outcome.reason) == (FAILED, "measurement_record") and said in outcome.error


def test_an_accepted_file_that_is_a_link_is_not_read(tmp_path):
    (tmp_path / "elsewhere.json").write_text(measured_file())
    files = brought(measured_file())
    del files[f"measured/{ITEM}/accepted/{NAME}"]
    links = {f"measured/{ITEM}/accepted/{NAME}": str(tmp_path / "elsewhere.json")}
    _, outcome = Run(tmp_path).card(files, links)
    assert (outcome.status, outcome.reason) == (FAILED, "measurement_record") and "link" in outcome.error


@pytest.mark.parametrize(
    "failed, status, reason, destination",
    [
        ("error", JUDGED, "precision", "rolled_back"),
        ("speed", JUDGED, "kernel_not_faster", "rolled_back"),
        ("baseline", JUDGED, "baseline_not_same", "cannot_judge"),
        ("did_not_run", FAILED, "measure_did_not_run", ""),
        ("", FAILED, "measurement_record", ""),
    ],
)
def test_why_nothing_was_accepted_says_where_the_candidate_goes(
    tmp_path, failed, status, reason, destination
):
    _, outcome = Run(tmp_path).card(brought(failed=failed))
    assert (outcome.status, outcome.reason, outcome.destination) == (status, reason, destination), outcome
    assert outcome.facts["measure"][0]["failed"] == failed


def two_files(tmp_path, *results, accepted=None, first_row=None):
    """⑧ of a plan of two schema files where the machine says ``results`` of them; the first ``accepted`` or not."""
    run = Run(tmp_path)
    plan = run.outputs["patch", "measure_plan"]
    other = "aklr/plugins/aiter/provider/other.json"
    entries = json.loads((plan / "plan.json").read_text())["entries"]
    (plan / "plan.json").write_text(json.dumps({"entries": [*entries, entries[0] | {"schema": other}]}))
    (plan / "schemas" / other).parent.mkdir(parents=True, exist_ok=True)
    (plan / "schemas" / other).write_text((plan / "schemas" / NAME).read_text())
    files = brought(accepted, failed="" if accepted else "speed")
    first = json.loads(files[f"measured/{ITEM}/results.json"])[0]
    said = [
        first | (first_row or {}),
        *(first | {"schema": other, "suggested": False, "accepted": None} | one for one in results),
    ]
    files[f"measured/{ITEM}/results.json"] = json.dumps(
        [{name: value for name, value in one.items() if value is not None} for one in said]
    )
    return run.card(files)[1]


@pytest.mark.parametrize("accepted", [None, measured_file()])
@pytest.mark.parametrize("results", [(), ({"failed": "not_measured", "why": "no time"},)])
def test_a_plan_that_was_not_measured_whole_is_not_judged(tmp_path, results, accepted):
    outcome = two_files(tmp_path, *results, accepted=accepted)
    assert (outcome.status, outcome.reason) == (FAILED, "measure_incomplete"), outcome
    assert "1 of 2 schema files were not measured" in outcome.error


def test_a_kernel_that_did_not_run_was_measured(tmp_path):
    outcome = two_files(tmp_path, {"failed": "did_not_run", "why": "it raised"}, accepted=measured_file())
    assert outcome.status == PASSED, outcome


@pytest.mark.parametrize("served", [True, False])
@pytest.mark.parametrize("outcome_of", ["undecided", "wired_numbers_unchecked"])
def test_a_card_check_that_compared_nothing_judges_nothing(tmp_path, outcome_of, served):
    """What the machine records of such a question, that the numbers are not known to be good, is no finding."""
    verdict = {"outcome": outcome_of, "why": ["arm P: the server is not the sample's"], "served_calls": 0}
    said = {
        "hit": {"served": served, "evidence": {"a_question": verdict}},
        "precision": {"above_native": True},
    }
    said |= {"vram": {"fits": None}}
    _, outcome = Run(tmp_path).card(brought(measured_file(), record=said))
    assert (outcome.status, outcome.reason) == (FAILED, "card_undecided"), outcome
    assert "the server is not the sample's" in outcome.error


def test_a_card_check_that_compared_and_found_worse_numbers_says_precision(tmp_path):
    verdict = {"outcome": "failed", "why": ["less exact than the engine in every request"], "served_calls": 3}
    said = {"hit": {"served": True, "evidence": {"a_question": verdict}}, "precision": {"above_native": True}}
    said |= {"vram": {"fits": None}}
    _, outcome = Run(tmp_path).card(brought(measured_file(), record=said))
    assert (outcome.status, outcome.reason, outcome.destination) == (JUDGED, "precision", "rolled_back")


def test_the_machine_is_told_how_long_the_sample_s_server_took(tmp_path):
    run = Run(tmp_path)
    spans = [("11:35:18", "11:52:03"), ("11:52:03", "12:08:37")]
    repetitions = [
        {"started_at": f"2026-01-01T{begun}Z", "finished_at": f"2026-01-01T{ended}Z"}
        for begun, ended in spans
    ]
    (tmp_path / "sample/baseline_results.json").write_text(json.dumps({"repetitions": repetitions}))
    job, _ = run.card(brought(measured_file()))
    assert job["server_s"] == 1005


def test_a_sample_that_does_not_say_how_long_its_server_took_says_nothing_of_it(tmp_path):
    job, _ = Run(tmp_path).card(brought(measured_file()))
    assert "server_s" not in job


def test_a_machine_that_brought_back_no_results_measured_nothing(tmp_path):
    files = brought(measured_file())
    del files[f"measured/{ITEM}/results.json"]
    _, outcome = Run(tmp_path).card(files)
    assert (outcome.status, outcome.reason) == (FAILED, "no_measurement")


def results(patches=(), schemas=None):
    def point(rate):
        raw = {"total_token_throughput": rate, "p90_ttft_ms": 500.0, "p90_tpot_ms": 20.0}
        return {"conc": 4, "raw": raw, "error": None}

    repetitions = [
        {"version": v, "error": None, "points": [point(rate)]}
        for v, rate in (("A", 100.0), ("B", 120.0), ("B", 121.0), ("A", 101.0))
    ]
    candidate = {"patches": list(patches)} | ({} if schemas is None else {"schemas": schemas})
    return {"outcome": "measured", "candidate": candidate, "repetitions": repetitions}


@pytest.mark.parametrize(
    "held, patches, schemas, status",
    [
        (results(schemas={NAME: "1"}), [], {NAME: "1"}, PASSED),
        (results(["p"], {NAME: "1"}), ["p"], {NAME: "1"}, PASSED),
        (results(schemas={NAME: "2"}), [], {NAME: "1"}, FAILED),
        (results(), [], {NAME: "1"}, FAILED),
        (results(schemas={NAME: "1"}), ["p"], {NAME: "1"}, FAILED),
        (results(["p"], {NAME: "1"}), ["p"], None, FAILED),
        (results(), [], None, FAILED),
    ],
)
def test_b_has_to_differ_from_a_by_exactly_the_patches_and_files(held, patches, schemas, status):
    said = judge(held, GOAL, patches, False, schemas)
    assert said[0] == status, said


def decided(tmp_path, gains):
    """⑩ of kept candidates, each ``name: (its schema files, its gain)``: (the decisions, kept.json's list)."""
    tree = tmp_path / "tree"
    tree.mkdir()
    git = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    for command in (["init", "-q"], ["commit", "-qm", "base", "--allow-empty"]):
        subprocess.run([*git, *command], check=True)
    passed = {"status": PASSED, "reason": "", "destination": "", "outputs": {}}
    rules = {"rules": {"hit": True, "precision": True, "vram": True}, "machine_gone": True}
    tables = {
        "card": {item: passed | {"facts": rules | {"schemas": files}} for item, (files, _) in gains.items()},
        "compare": {
            item: passed | {"facts": {"4": {"gain": gain, "noise": 0.01}}}
            for item, (_, gain) in gains.items()
        },
    }
    for name in ("triage", "patch", "verify", "review"):
        tables[name] = {item: passed | {"facts": {}} for item in gains}
    context = SimpleNamespace(
        items=lambda name: tables[name],
        record=lambda _: ({"candidates": list(gains)}, None),
        output=lambda stage, name, item: tmp_path / "run/08-card/attempt-1/machine" / name / item,
        out=tmp_path / "run",
        runner={"tree": str(tree)},
        config={"goal": GOAL},
        fixed={"tree": "abc"},
        rehearsal=True,
    )
    out = tmp_path / "decide"
    out.mkdir()
    Decide().run(context, out)
    said = json.loads((out / "decision.json").read_text())
    return said, json.loads((out / "kept.json").read_text())["kept"]


def test_a_measured_candidate_is_kept_as_the_files_it_was_measured_with(tmp_path):
    _, kept = decided(tmp_path, {ITEM: ({NAME: "1"}, 0.2)})
    accepted = f"08-card/attempt-1/machine/measured/{ITEM}/accepted"
    assert kept == [{"candidate": ITEM, "schemas": {NAME: "1"}, "accepted": accepted}]


@pytest.mark.parametrize(
    "other, reason",
    [("2", "same_schema_file_with_other_content"), ("1", "no_comparison")],
)
def test_two_kept_that_give_one_file_two_contents_are_not_taken_for_measured_together(
    tmp_path, other, reason
):
    said, kept = decided(tmp_path, {"a": ({NAME: "1"}, 0.3), "b": ({NAME: other}, 0.2)})
    assert [one["candidate"] for one in kept] == ["a"]
    assert (said["b"]["destination"], said["b"]["reason"]) == ("rolled_back", reason)


def test_the_report_names_the_frozen_schema_files_and_the_measured_ones(tmp_path):
    entry = {"status": PASSED, "reason": "", "step": "", "error": "", "destination": "", "attempt": 2}
    outputs = {"patch": {"measure_plan": {"path": f"measure/{ITEM}/plan"}}}
    outputs["card"] = {"measured": {"path": f"machine/measured/{ITEM}"}}
    stages = [SimpleNamespace(name=name, label="-") for name in ("patch", "card", "decide")]
    record = {
        "status": PASSED,
        "attempt": 1,
        "seconds": 0,
        "level": "",
        "reason": "",
        "step": "",
        "error": "",
    }
    record |= {"label": "-", "programs": "p"}
    decided = {"candidates": {ITEM: {"destination": "kept", "reason": "", "rules": {"hit": "yes"}}}}

    def latest(index, stage):
        said = record | {"stage": stage.name}
        if stage.name == "decide":
            said["facts"] = decided
        else:
            facts = (
                {"to_write": [{"contract": "a_contract", "axes": {"n": 64}}]} if stage.name == "patch" else {}
            )
            said |= {"table": True, "items": {ITEM: entry | {"outputs": outputs[stage.name], "facts": facts}}}
        return said, tmp_path / f"run/0{index}-{stage.name}/attempt-1"

    used = {"machine_starts": 1, "card_hours": 0.1}
    run = {"used": used, "log": [{"programs": "p"}]}
    records = SimpleNamespace(run=lambda: run, latest=latest, out=tmp_path / "run", attempts=lambda *_: [1])
    said = report.collect(records, stages, 0, len(stages))
    held = said["candidates"][ITEM]
    assert held["schema_files_frozen"] == f"00-patch/attempt-2/measure/{ITEM}/plan"
    assert held["schema_files_measured"] == f"01-card/attempt-2/machine/measured/{ITEM}"
    written = report.markdown(said)
    assert f"{ITEM}, points that still need a kernel: a_contract [64]." in written
    assert f"- schema files frozen: {held['schema_files_frozen']}" in written
    assert f"- schema files measured: {held['schema_files_measured']}" in written


class Whole(Stage):
    """A stage before the card that only leaves what ⑧ and the later ones read of it."""

    def __init__(self, name, done):
        self.name, self.label, self.done = name, name, done

    def run(self, context, out):
        return self.done(out)


class Each(ItemStage):
    def __init__(self, name, outcome):
        self.name, self.label, self.outcome = name, name, outcome

    def run(self, context, out, items):
        return {item: self.outcome(out) for item in items}


def test_the_next_round_s_change_holds_the_schema_file_of_a_kept_measurement(tmp_path, monkeypatch):
    """One run of the engine with ⑧, ⑨, ⑩ and what comes after them as they are, over a measured candidate."""
    prepared = Run(tmp_path)
    accepted = measured_file()
    files = brought(accepted)
    files[f"compare/{ITEM}.json"] = json.dumps(results(schemas={NAME: sha(accepted)}))
    (tmp_path / "says.json").write_text(json.dumps({"files": files}))
    tree = tmp_path / "tree"
    (tree / NAME).parent.mkdir(parents=True)
    (tree / NAME).write_text(text_of(FROZEN))
    git = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"]):
        subprocess.run([*git, *command], check=True)
    commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout
    monkeypatch.setenv("DISCOVER_BASE_COMMIT", commit.strip())

    def left(name, text, **more):
        def done(out):
            (out / name).write_text(text)
            return Done({Path(name).stem: name}, **more)

        return done

    def passed(name, said, **more):
        def outcome(out):
            (out / name).write_text(said)
            return Outcome(PASSED, outputs={Path(name).stem: name}, **more)

        return outcome

    def planned(out):
        shutil.copytree(prepared.outputs["patch", "measure_plan"], out / "plan")
        return Outcome(PASSED, outputs={"measure_plan": "plan"}, facts={"sites": SITES})

    row = {"section": "kernel", "phase": "decode", "contract": "a_contract"}
    row["call_site"] = {"file": "a.py", "function": "f"}
    listed = {ITEM: row}
    stages = [
        Whole("preflight", lambda out: Done(facts={"gpus": 1})),
        Whole(
            "sample",
            left("entry.json", prepared.outputs["sample", "entry"].read_text(), facts={"sample": "s"}),
        ),
        Whole("discover", left("candidates.json", json.dumps(listed), items=[ITEM])),
        Each("triage", passed("triage.json", "{}")),
        Each("patch", planned),
        Each("verify", lambda out: Outcome(PASSED)),
        Each("review", lambda out: Outcome(PASSED)),
        Card(),
        Compare(),
        Decide(),
    ]
    runner = prepared.context(tmp_path).runner | {"rehearsal": True, "tree": str(tree)}
    runner["limits_s"] = {"start": 30, "card": 600}
    state.write_json(tmp_path / "runner.json", runner)
    limits = {"machine_starts": 1, "card_hours": 1, "candidates": 4, "rounds": 2}
    limits["model"] = dict.fromkeys(("requests", "input_tokens", "output_tokens", "weighted_input_tokens"), 9)
    config = {"goal": GOAL, "workload": "a/workload", "concurrency": 4, "limits": limits, "again": False}
    fixed = {"config": "c", "runner": "r", "tree": commit.strip()}
    out = tmp_path / "run"
    context = engine.Context(
        state.Records(out), config, runner, tmp_path / "runner.json", "samples.json", fixed
    )
    ended = engine.run(stages, context, fixed)
    assert ended == engine.COMPLETE, (out / "report.md").read_text()
    assert [held["candidate"] for held in json.loads((out / "next/next.json").read_text())["measured"]] == [
        ITEM
    ]
    change = (out / "next/next.diff").read_text()
    assert f"+++ b/{NAME}" in change and '"speedup": 1.2' in change


@pytest.mark.parametrize(
    "crashed, other, reason",
    [
        ({"card_sound": True}, "error", "precision"),
        ({"card_sound": True}, "speed", "kernel_not_faster"),
        ({"card_sound": True}, "did_not_run", "kernel_crashed"),  # every one of them took the process down
        ({"card_sound": False}, "error", None),
        ({"card_sound": "yes"}, "speed", None),
        ({}, "speed", None),  # a record of before: nothing says the card was sound
    ],
)
def test_a_crash_is_an_answer_only_where_the_card_was_seen_sound_after_it(tmp_path, crashed, other, reason):
    second = {"failed": other} | (crashed if other == "did_not_run" else {})
    outcome = two_files(tmp_path, second, first_row={"failed": "did_not_run"} | crashed)
    if reason is None:
        assert (outcome.status, outcome.reason) == (FAILED, "measure_did_not_run"), outcome
    else:
        assert (outcome.status, outcome.reason, outcome.destination) == (JUDGED, reason, "rolled_back"), (
            outcome
        )
