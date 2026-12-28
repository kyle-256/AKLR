"""The unified entry (discover/flow), rehearsed: the whole chain to one candidate kept and one rolled back, a fault in
each of the ten stages of the acceptance rules, going on after it, and what a resumed run refuses."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover.demo import __main__ as demo  # noqa: E402

pytestmark = pytest.mark.skipif(
    bool(demo.missing()), reason=f"the rehearsal cannot run here: {demo.missing()}"
)
KEPT, GAINLESS = "decode-Q1", "decode-Q2"
EARLY = ("preflight", "sample", "baseline", "discover")


def flow(*argv):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC", "CLAUDE"))}
    env |= {"PYTHONPATH": str(SCRIPTS), "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
    command = [sys.executable, "-B", "-m", "discover.flow", *map(str, argv)]
    return subprocess.run(command, cwd=SCRIPTS, env=env, capture_output=True, text=True, timeout=1800)


def rehearse(place, *argv, ends=0):
    ran = flow("--rehearse", "--out", place / "run", "--setup", place / "setup", *argv)
    assert ran.returncode == ends, ran.stdout[-4000:] + ran.stderr[-4000:]
    return ran


def report(place):
    return json.loads((place / "run/report.json").read_text())


def stages(place):
    return {row["stage"]: row for row in report(place)["stages"]}


def candidate(place, item):
    held = report(place)["candidates"][item]
    return held["destination"], held["history"][-1].get("reason", "")


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    place = tmp_path_factory.mktemp("flow")
    rehearse(place)
    return place


def copy_of(done, tmp_path):
    """The finished run, on the same set-up, to break and go on with."""
    shutil.copytree(done / "run", tmp_path / "run")
    (tmp_path / "setup").symlink_to(done / "setup")
    return tmp_path


def test_the_whole_chain_keeps_one_candidate_and_rolls_one_back(done):
    said = report(done)
    assert said["ended"] == "complete"
    assert [row["status"] for row in said["stages"]] == ["passed"] * 11
    assert candidate(done, KEPT) == ("kept", "")
    assert candidate(done, GAINLESS) == ("rolled_back", "no_gain")
    assert said["decisions"]["kept"] == [KEPT]
    rules = said["decisions"]["candidates"][KEPT]["rules"]
    assert set(rules.values()) == {"yes"} and len(rules) == 5
    assert {held["destination"] for held in said["candidates"].values()} >= {
        "kernel_target",
        "waits_for_person",
    }
    kept = json.loads((done / "run/10-decide/attempt-1/kept.json").read_text())["kept"]
    assert [held["candidate"] for held in kept] == [KEPT] and (done / "run" / kept[0]["patch"]).is_file()


@pytest.mark.parametrize(
    "fault, stage, expected",
    [
        ("triage:unknown", "triage", ("cannot_judge", "unknown_contract")),
        ("patch:core", "patch", ("cannot_judge", "out_of_scope")),
        ("verify:tests", "verify", ("cannot_judge", "tests_failed")),
        ("review:refuse", "review", ("waits_for_person", "not_allowed")),
        ("card:precision", "card", ("rolled_back", "precision")),
        ("card:memory", "card", ("rolled_back", "memory")),
        ("compare:noise", "card", ("rolled_back", "no_gain")),
        ("decide:restore", "card", ("waits_for_person", "")),
    ],
)
def test_a_candidate_that_fails_a_stage_stops_alone(done, tmp_path, fault, stage, expected):
    place = copy_of(done, tmp_path)
    rehearse(place, "--resume", "--redo", stage, "--break", fault)
    destination, reason = candidate(place, KEPT)
    assert destination == expected[0] and (not expected[1] or reason == expected[1])
    assert report(place)["decisions"]["kept"] == []
    assert candidate(place, "prefill-Q1")[0] == "kernel_target"  # the others went their way
    if fault == "decide:restore":
        decided = report(place)["decisions"]["candidates"][KEPT]
        assert decided["reason"] == "machine_not_seen_gone"
    attempts = {name: row["attempt"] for name, row in stages(place).items()}
    assert [attempts[name] for name in EARLY] == [1, 1, 1, 1]
    # mended, the stage is run again by name, what was before it is not
    rehearse(place, "--resume", "--redo", stage)
    assert candidate(place, KEPT) == ("kept", "")
    assert [stages(place)[name]["attempt"] for name in EARLY] == [1, 1, 1, 1]


@pytest.mark.parametrize(
    "fault, stage, reason",
    [("verify:guard", "verify", "guard_changed"), ("card:isolation", "card", "isolation")],
)
def test_a_fault_of_the_confinement_stops_the_whole_run(done, tmp_path, fault, stage, reason):
    place = copy_of(done, tmp_path)
    rehearse(place, "--resume", "--redo", stage, "--break", fault, ends=1)
    rows = stages(place)
    assert (rows[stage]["status"], rows[stage]["level"], rows[stage]["reason"]) == ("failed", "chain", reason)
    assert rows["decide"]["status"] == "not run" and "decisions" not in report(place)
    rehearse(place, "--resume")
    assert candidate(place, KEPT) == ("kept", "")


@pytest.mark.parametrize(
    "fault, stage, reason",
    [
        ("preflight:image", "preflight", "preflight"),
        ("sample:admission", "sample", "admission"),
        ("sample:machine", "sample", "machine"),
        ("baseline:noisy", "baseline", "noisy_baseline"),
    ],
)
def test_a_fault_before_the_analysis_stops_the_run_there_and_goes_on_from_there(
    tmp_path, fault, stage, reason
):
    rehearse(tmp_path, "--until", "baseline", "--break", fault, ends=1)
    rows = stages(tmp_path)
    assert (rows[stage]["status"], rows[stage]["level"], rows[stage]["reason"]) == ("failed", "chain", reason)
    before = {name: row["attempt"] for name, row in rows.items() if row["status"] == "passed"}
    # a sample whose measurements will not do is taken again; anything else goes on as it is
    again = ["--redo", "preflight", "--redo", "sample"] if fault == "baseline:noisy" else []
    rehearse(tmp_path, "--resume", "--until", "baseline", *again)
    rows = stages(tmp_path)
    assert [rows[name]["status"] for name in ("preflight", "sample", "baseline")] == ["passed"] * 3
    if not again:
        assert all(rows[name]["attempt"] == attempt for name, attempt in before.items())
    assert rows[stage]["attempt"] == 2
    if fault == "sample:machine":  # asked for once more before giving up, and each start counted
        assert report(tmp_path)["used"]["machine_starts"] == 3


def test_a_fault_of_the_analysis_stops_the_run_and_goes_on_from_there(done, tmp_path):
    place = copy_of(done, tmp_path)
    rehearse(
        place, "--resume", "--redo", "discover", "--break", "discover:analysis", "--until", "discover", ends=1
    )
    rows = stages(place)
    assert (rows["discover"]["status"], rows["discover"]["level"]) == ("failed", "chain")
    rehearse(place, "--resume", "--until", "discover")
    rows = stages(place)
    assert [rows[name]["attempt"] for name in EARLY] == [1, 1, 1, 3]
    assert rows["discover"]["status"] == "passed" and report(place)["ended"] == "paused after discover"


def test_a_limit_stops_before_a_machine_is_asked_for(tmp_path):
    from discover.flow import rehearse as setting

    config = setting.set_up(tmp_path / "setup", SCRIPTS.parents[3], {})
    said = json.loads(config.read_text())
    said["limits"]["card_hours"] = 0.001
    config.write_text(json.dumps(said))
    rehearse(tmp_path, "--until", "baseline", ends=1)
    rows = stages(tmp_path)
    assert (rows["sample"]["reason"], report(tmp_path)["used"]["machine_starts"]) == ("limit_card_hours", 0)


def test_what_a_resumed_run_refuses(done, tmp_path):
    place = copy_of(done, tmp_path)
    assert "give --resume" in rehearse(place, ends=2).stderr
    patch = next((place / "run/05-patch/attempt-1").glob(f"{KEPT}.patch"))
    held = patch.read_bytes()
    patch.write_bytes(held + b"+# added by hand\n")
    assert "changed since it was written" in rehearse(place, "--resume", ends=2).stderr
    patch.write_bytes(held)
    record = place / "run/09-compare/attempt-1/stage.json"
    said = json.loads(record.read_text())
    record.write_text(json.dumps(said | {"programs": "0" * 64}))
    assert "programs changed since these stages ran: compare" in rehearse(place, "--resume", ends=2).stderr
    rehearse(place, "--resume", "--allow-new-programs")
    assert report(place)["earlier_programs"] == ["compare"]
    assert [entry["what"] for entry in report(place)["interventions"]] == ["resume"]
    # another configuration is another run
    (tmp_path / "other").mkdir()
    shutil.copytree(done / "setup", tmp_path / "other/setup", symlinks=True)
    config = tmp_path / "other/setup/flow.json"
    config.write_text(json.dumps(json.loads(config.read_text()) | {"concurrency": 16}))
    ran = flow("--rehearse", "--out", place / "run", "--setup", tmp_path / "other/setup", "--resume")
    assert ran.returncode == 2 and "start a new run" in ran.stderr, ran.stderr[-2000:]
