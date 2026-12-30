"""The unified entry (discover/flow), rehearsed: the whole chain to one candidate kept and one rolled back, a fault in
each of the ten stages of the acceptance rules, going on after it, and what a resumed run refuses."""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover.demo import __main__ as demo  # noqa: E402
from discover.flow import engine  # noqa: E402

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
    tree = Path(json.loads((done / "setup/runner.json").read_text())["tree"])
    assert tree == (done / "setup/tree").resolve() and (tree / ".git").is_dir()  # a checkout of its own
    assert candidate(done, KEPT) == ("kept", "")
    assert candidate(done, GAINLESS) == ("rolled_back", "no_gain")
    assert said["decisions"]["kept"] == [KEPT]
    rules = said["decisions"]["candidates"][KEPT]["rules"]
    assert set(rules.values()) == {"yes"} and len(rules) == 5
    assert {held["destination"] for held in said["candidates"].values()} >= {
        "kernel_target",
        "waits_for_person",
    }
    # the machine is sent one directory, which names everything in it by relative paths
    sent = done / "run/08-card/attempt-1/job"
    job = json.loads((sent / "job.json").read_text())
    named = [
        *job["sample"].values(),
        *(path for files in job["candidates"].values() for path in files.values()),
    ]
    assert len(job["candidates"]) == 2 and all(
        path.startswith("inputs/") and (sent / path).exists() for path in named
    )
    assert str(done) not in (sent / "job.json").read_text()
    for item, files in job["candidates"].items():  # of a directory, what a card check reads and nothing else
        chain = sent / files["chain"]
        carried = sorted(path.relative_to(chain).as_posix() for path in chain.rglob("*") if path.is_file())
        assert carried == ["summary.json", f"write/{item}/plugin.patch"]
    kept = json.loads((done / "run/10-decide/attempt-1/kept.json").read_text())["kept"]
    assert [held["candidate"] for held in kept] == [KEPT] and (done / "run" / kept[0]["patch"]).is_file()


@pytest.mark.parametrize("rehearsal", [True, False])
def test_the_machine_is_sent_the_sample_s_server_log(tmp_path, rehearsal):
    from discover.flow.interface import Stop
    from discover.flow.stages.card import Card

    kept = tmp_path / "kept"
    (kept / "capture/server").mkdir(parents=True)
    (kept / "capture/manifest.json").write_text("{}")
    (kept / "plan.json").write_text("{}")
    (tmp_path / "entry.json").write_text(json.dumps({"sha256": str(kept / "sample.sha256")}))
    context = SimpleNamespace(
        output=lambda *_: tmp_path / "entry.json",
        rehearsal=rehearsal,
        config={"goal": {}, "workload": "a/workload", "concurrency": 1},
        runner={"limits_s": {"card": 3000}},
    )

    def sent(name):
        directory = Card()._collect(context, tmp_path / name, [])
        job = json.loads((directory / "job.json").read_text())
        assert job["limit_s"] == 2100  # the card's seconds, less what is not the program's
        return directory, job["sample"]

    # a stand-in's sample has no log; a real one that has none is not sent without it
    if rehearsal:
        assert "server_log" not in sent("without")[1]
    else:
        with pytest.raises(Stop) as refused:
            sent("without")
        assert refused.value.reason == "missing_input"
    (kept / "capture/server/server.log").write_text("tree core: a line of the server\n")
    directory, sample = sent("with")
    assert (directory / sample["server_log"]).read_text() == "tree core: a line of the server\n"


def test_the_card_stage_asks_for_the_number_of_cards_the_sample_was_taken_with(tmp_path, monkeypatch):
    from discover import intake, registry
    from discover.flow.interface import Stop
    from discover.flow.stages.card import Card
    from discover.flow.stages.preflight import Preflight

    kept = tmp_path / "kept"
    kept.mkdir()
    entry = {"id": "s-0", "sha256": str(kept / "SHA256SUMS")}
    monkeypatch.setattr(registry, "samples_of", lambda _: [entry])
    monkeypatch.setattr(intake, "choose", lambda *_: (entry, None))

    def facts(config):
        config = {"sample": "s-0", "workload": "w", "concurrency": 1} | config
        return Preflight().run(SimpleNamespace(config=config, samples=None, rehearsal=True), tmp_path).facts

    (kept / "plan.json").write_text('{"gpus": 1}')
    assert facts({})["gpus"] == facts({"gpus": 1})["gpus"] == 1
    with pytest.raises(Stop, match="cards_differ"):
        facts({"gpus": 8})
    for said in ("{}", '{"gpus": 0}', '{"gpus": "1"}'):
        (kept / "plan.json").write_text(said)
        with pytest.raises(Stop, match="no_card_count"):
            facts({"gpus": 1})

    asked = []

    class Asked(Exception):
        pass

    def machine(gpus, seconds, record):
        asked.append(gpus)
        raise Asked

    for go, found in enumerate(({"gpus": 1}, {})):
        context = SimpleNamespace(
            facts=lambda _, found=found: found,
            runner={"limits_s": {}, "tree": "t", "provider": "p"},
            config={},
            rehearsal=True,
            machine=machine,
            admission=lambda: None,  # a run with no authorization
        )
        with pytest.raises(Asked if found else Stop):
            Card()._on_a_machine(context, tmp_path, tmp_path / f"machine-{go}", ["run"], tmp_path)
    assert asked == [1]


def test_a_real_run_stops_at_once_where_a_later_stage_has_nothing_to_run_on(tmp_path):
    from discover.flow.interface import Stop
    from discover.flow.stages.preflight import Preflight

    (tmp_path / "image/rootfs").mkdir(parents=True)
    (tmp_path / "image/config.json").write_text("{}")
    check = {"gate": ["gate"], "image": str(tmp_path / "image")}
    for runner, reason in (
        ({"programs": {"card": ["run"]}}, "check_not_configured"),
        ({"programs": {}, "check": check}, "not_connected"),
        ({"programs": {"card": ["run"]}, "check": check, "limits_s": {"card": 900}}, "card_time_too_short"),
    ):
        with pytest.raises(Stop) as refused:  # nothing else of the context is read
            Preflight().run(SimpleNamespace(rehearsal=False, runner=runner), tmp_path)
        assert refused.value.reason == reason


def test_why_the_machine_program_stopped_is_kept(tmp_path):
    from discover.flow.stages.card import Card

    said = {"why": "the server takes another tree core than the sample's", "stand_in": False}
    (tmp_path / "stopped.json").write_text(json.dumps(said))
    outcome = Card()._judge(None, tmp_path, "decode-q1", {"gone_verified": True})
    assert (outcome.reason, outcome.error) == ("no_card_record", said["why"])
    # one the program did not come to because a card broke is not one that left no record of itself
    (tmp_path / "stopped.json").write_text(json.dumps(said | {"card_broke": True}))
    outcome = Card()._judge(None, tmp_path, "decode-q1", {"gone_verified": True})
    assert (outcome.status, outcome.reason, outcome.error) == ("failed", "card_broke", said["why"])


@pytest.mark.parametrize(
    ("broke", "judged"),
    [
        ({"why": "the card is broken", "suspect": False}, True),
        ({"why": "the card is broken", "suspect": True}, False),
        ({"why": "the card is broken"}, False),
        ("garbled", False),
    ],
    ids=["taken before it broke", "taken since it was last right", "not said", "not a record"],
)
def test_a_record_of_a_broken_card_is_not_judged(tmp_path, broke, judged):
    from discover.flow.stages.card import Card

    (tmp_path / "card").mkdir()
    record = {"card_broke": broke, "hit": {"served": False}, "precision": {"above_native": False}}
    record["vram"] = {"fits": True}
    (tmp_path / "card/c1.json").write_text(json.dumps(record))
    context = SimpleNamespace(rehearsal=False, items=lambda _: {"c1": {"outputs": {}}})
    outcome = Card()._judge(context, tmp_path, "c1", {"gone_verified": True})
    if judged:  # its own numbers decide, and say when they were taken
        assert (outcome.status, outcome.reason) == ("judged", "not_hit")
        assert outcome.facts["card_broke_later"] == "the card is broken"
    else:
        assert (outcome.status, outcome.reason) == ("failed", "card_broke")


@pytest.mark.parametrize(
    ("fits", "expected"),
    [(True, ("passed", "")), (False, ("judged", "memory")), (None, ("failed", "memory_unproven"))],
    ids=["held", "not held", "not made out"],
)
def test_memory_that_was_not_made_out_is_neither_held_nor_rolled_back(tmp_path, fits, expected):
    from discover.flow.stages.card import Card

    for name in ("card", "compare"):
        (tmp_path / name).mkdir()
    record = {"hit": {"served": True}, "precision": {"above_native": False}, "patch_sha256": "0" * 64}
    record["vram"] = {"fits": fits, "unproven": ["the cards' readings are not all there"] * (fits is None)}
    (tmp_path / "card/c1.json").write_text(json.dumps(record))
    (tmp_path / "compare/c1.json").write_text("{}")
    held = {"c1": {"outputs": {"patch": {"sha256": "0" * 64}}}}
    context = SimpleNamespace(rehearsal=False, items=lambda _: held)
    judged = Card()._judge(context, tmp_path, "c1", {"gone_verified": True})
    assert (judged.status, judged.reason) == expected
    assert judged.destination == ("rolled_back" if fits is False else "")
    assert judged.facts["rules"]["vram"] is fits
    if fits is None:
        assert judged.error == "the cards' readings are not all there"


def card_job(records, tree_commit, **memory):
    """The files of a card job that ran, as --records reads them, all made up: one candidate with a patch, and a
    server with the change that holds less beside its pool than the one without it."""
    from discover.standins.flow import compared

    name = "aklr/plugins/rehearsal_records.py"
    patch = f"diff --git a/{name} b/{name}\nnew file mode 100644\n--- /dev/null\n+++ b/{name}\n@@ -0,0 +1 @@\n+RECORDED = 1\n"
    reference = {"steady_gb": 100.0, "peak_gb": 110.0, "kv_tokens": 1_000_000, "gb_per_token": 0.00008}
    vram = reference | {"steady_gb": 94.16, "peak_gb": 105.38, "total_gb": 192.0, "out_of_memory": False}
    vram |= {"kv_left_gb": 80.0, "kv_needed_gb": 35.39, "why_not": [], "fits": None, "without": reference}
    vram |= {"unproven": ["it says its pool is 80.00 GB; the cards' readings leave 74.16 GB"]} | memory
    record = {"stand_in": True, "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(), "vram": vram}
    record |= {"hit": {"served": True}, "precision": {"above_native": False}}
    comparison = compared(48, [record["patch_sha256"]], 1.17, 2)
    comparison["versions"] = {"A": {"aklr_sha": tree_commit}}
    goal = {"metric": "total_token_throughput", "repeats": 2, "points": [48], "max_noise": 0.05}
    job = {"candidates": {"c1": {"patch": "inputs/c1/patch"}}, "goal": goal, "concurrency": 48}
    for path, said in (
        ("job/job.json", json.dumps(job)),
        ("job/inputs/c1/patch", patch),
        ("machine/isolation_check.json", json.dumps({"passed": True, "stand_in": True})),
        ("machine/card/c1.json", json.dumps(record)),
        ("machine/compare/c1.json", json.dumps(comparison)),
    ):
        (records / path).parent.mkdir(parents=True, exist_ok=True)
        (records / path).write_text(said)
    return records


@pytest.mark.parametrize("as_written", [False, True], ids=["judged again", "as written"])
def test_a_rehearsal_reads_the_records_of_a_card_job_from_the_card_on(tmp_path, as_written):
    commit = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(SCRIPTS), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    records = card_job(tmp_path / "records", commit)
    place = tmp_path / "rehearsal"
    argv = ["--records", records, *(["--as-written"] if as_written else [])]
    rehearse(place, *argv, ends=3 if as_written else 0)
    said = report(place)
    decided = said["decisions"]["candidates"][KEPT]
    text = (place / "run/report.md").read_text()
    assert list(said["candidates"]).count(KEPT) == 1 and stages(place)["card"]["status"] == "passed"
    note = "- memory: the fullest card holds, against without the change: -5.84 GB under load, -4.62 GB"
    if as_written:  # the machine wrote that it did not make it out, and nothing is made of that
        assert (decided["destination"], decided["reason"]) == ("", "memory_unproven")
        assert said["decisions"]["kept"] == [] and f"### {KEPT}: not judged" in text
        assert "- vram: not made out" in text and "- measured:" not in text
    else:
        assert decided["destination"] == "kept" and said["decisions"]["kept"] == [KEPT]
        assert f"### {KEPT}: kept" in text and "- vram: yes" in text and note in text
        assert "- measured: c48 total_token_throughput: gain +17.00%, spread 0.40%" in text


def test_records_that_are_not_of_one_patched_candidate_are_refused(tmp_path):
    ran = flow("--rehearse", "--out", tmp_path / "run", "--records", tmp_path / "nothing")
    assert ran.returncode == 2 and "no card job of one patched candidate" in ran.stderr, ran.stderr[-600:]


@pytest.mark.parametrize("outcome", ["undecided", "wired_numbers_unchecked"])
def test_a_change_whose_numbers_the_card_did_not_compare_is_not_judged(tmp_path, outcome):
    from discover.flow.stages.card import Card

    (tmp_path / "card").mkdir()
    evidence = {"outcome": outcome, "why": ["no served call was compared"], "served_calls": 3}
    record = {"hit": {"served": True, "evidence": evidence}, "precision": {"above_native": True}}
    record |= {"vram": {"fits": True}, "patch_sha256": "0" * 64}
    (tmp_path / "card/c1.json").write_text(json.dumps(record))
    held = {"c1": {"outputs": {"patch": {"sha256": "0" * 64}}}}
    context = SimpleNamespace(rehearsal=False, items=lambda _: held)
    judged = Card()._judge(context, tmp_path, "c1", {"gone_verified": True})
    assert (judged.status, judged.reason) == ("failed", "card_undecided")
    assert "no served call was compared" in judged.error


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
    unconfirmed = fault == "decide:restore"  # to the end, and something is left to be confirmed
    rehearse(place, "--resume", "--redo", stage, "--break", fault, ends=3 if unconfirmed else 0)
    destination, reason = candidate(place, KEPT)
    assert destination == expected[0] and (not expected[1] or reason == expected[1])
    assert report(place)["decisions"]["kept"] == []
    assert candidate(place, "prefill-Q1")[0] == "kernel_target"  # the others went their way
    if unconfirmed:
        decided = report(place)["decisions"]["candidates"][KEPT]
        assert decided["reason"] == "machine_not_seen_gone"
        row = stages(place)["decide"]
        assert (row["status"], row["level"], row["reason"]) == (
            "failed",
            "unconfirmed",
            "machine_not_seen_gone",
        )
        assert "the machine was not seen to be gone" in row["error"]
        assert "Why: machine_not_seen_gone." in (place / "run/report.md").read_text()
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
    # a sample whose measurements will not do is taken again, as the stop says; anything else goes on as it is
    again = ["--redo", "sample"] if fault == "baseline:noisy" else []
    if again:
        assert "--resume --redo sample" in rows["baseline"]["error"]
    rehearse(tmp_path, "--resume", "--until", "baseline", *again)
    rows = stages(tmp_path)
    assert [rows[name]["status"] for name in ("preflight", "sample", "baseline")] == ["passed"] * 3
    if not again:
        assert all(rows[name]["attempt"] == attempt for name, attempt in before.items())
    assert rows[stage]["attempt"] == 2
    if fault == "sample:machine":  # it ran and failed: not asked for again, and each run's start counted
        assert report(tmp_path)["used"]["machine_starts"] == 2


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

    config = setting.set_up(tmp_path / "setup", None, {})
    said = json.loads(config.read_text())
    said["limits"]["card_hours"] = 0.001
    config.write_text(json.dumps(said))
    rehearse(tmp_path, "--until", "baseline", ends=1)
    rows = stages(tmp_path)
    assert (rows["sample"]["reason"], report(tmp_path)["used"]["machine_starts"]) == ("limit_card_hours", 0)


@pytest.mark.parametrize("fault", ["sample:admission", "card:precision", "compare:noise"])
def test_a_fault_that_does_not_show_makes_the_rehearsal_fail(done, tmp_path, fault):
    """Nothing is run again here, so what was asked to be broken is not: that must never read as a rehearsal passed."""
    place = copy_of(done, tmp_path)
    ran = rehearse(place, "--resume", "--break", fault, ends=4)
    assert f"asked to break {fault}" in ran.stderr


def test_every_fault_has_a_reason_its_stage_has_to_give():
    from discover.flow import rehearse as setting
    from discover.flow.stages import stages as made

    assert set(setting.FAULTS) == {stage.name for stage in made()}
    assert all(reason for faults in setting.FAULTS.values() for reason in faults.values())


def test_a_tree_is_imported_only_at_a_declared_commit(tmp_path, monkeypatch):
    from discover import trusted_tree

    git = ["git", "-C", str(tmp_path), "-c", "user.name=test", "-c", "user.email=test@invalid"]
    (tmp_path / "aklr").mkdir()
    (tmp_path / "aklr/__init__.py").write_text("")
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "base"]):
        subprocess.run(git + command, check=True, capture_output=True)
    monkeypatch.setenv(trusted_tree.DECLARED, "")
    with pytest.raises(trusted_tree.NotBase, match="no commit is declared"):
        trusted_tree.base_tree(tmp_path)
    trusted_tree.declare(tmp_path)
    assert trusted_tree.base_tree(tmp_path) == str(tmp_path.resolve())
    # a change that was committed leaves the tree clean, and is still not the tree that was declared
    (tmp_path / "aklr/added.py").write_text("")
    for command in (["add", "-A"], ["commit", "-q", "-m", "more"]):
        subprocess.run(git + command, check=True, capture_output=True)
    trusted_tree.declare(tmp_path)  # what is declared stays
    with pytest.raises(trusted_tree.NotBase, match="was started on"):
        trusted_tree.base_tree(tmp_path)


def test_a_tree_that_is_not_at_the_pinned_commit_is_not_run(done, tmp_path):
    shutil.copytree(done / "setup", tmp_path / "setup", symlinks=True)
    config = tmp_path / "setup/flow.json"
    config.write_text(json.dumps(json.loads(config.read_text()) | {"base_commit": "0" * 40}))
    ran = flow("--rehearse", "--out", tmp_path / "run", "--setup", tmp_path / "setup")
    assert ran.returncode == 2 and "not at base_commit" in ran.stderr, ran.stderr[-2000:]


def test_the_analysis_also_runs_on_the_programs_own_tree(tmp_path):
    """Every other rehearsal here runs on a checkout of its own, as a run on a runner does. One may also be given the
    repository the programs are in."""
    rehearse(tmp_path, "--tree", SCRIPTS.parents[3], "--until", "discover")
    assert stages(tmp_path)["discover"]["status"] == "passed"


def limited(tmp_path, **limits):
    """A set-up of its own with other limits. A set-up names itself to its stand-ins, so a copy of one would go on
    reading the fault that the tests of the one it was copied from left there."""
    from discover.flow import rehearse as rehearsal

    config = rehearsal.set_up(tmp_path / "setup", None, {})
    said = json.loads(config.read_text())
    said["limits"] |= limits
    config.write_text(json.dumps(said))
    return tmp_path


def test_no_more_candidates_than_the_limit_are_taken_up(tmp_path):
    place = limited(tmp_path, candidates=1)
    rehearse(place)
    assert candidate(place, KEPT) == ("kept", "")
    assert candidate(place, GAINLESS) == ("not_tried", "over_candidate_limit")
    # what is held back is asked anew at every start: with the first one out, the second takes its place, and back
    rehearse(place, "--resume", "--redo", "triage", "--break", "triage:unknown")
    assert candidate(place, KEPT) == ("cannot_judge", "unknown_contract")
    assert candidate(place, GAINLESS) == ("rolled_back", "no_gain")
    rehearse(place, "--resume", "--redo", "triage")
    assert candidate(place, KEPT) == ("kept", "")
    assert candidate(place, GAINLESS) == ("not_tried", "over_candidate_limit")


def test_the_model_s_limit_stops_before_anyone_asks(done, tmp_path):
    held = json.loads((done / "setup/flow.json").read_text())["limits"]["model"]
    place = limited(tmp_path, model=held | {"output_tokens": 0})
    rehearse(place, "--until", "discover", ends=1)
    rows = stages(place)
    assert (rows["discover"]["reason"], rows["discover"]["level"]) == ("limit_model_use", "chain")
    assert "output_tokens" in rows["discover"]["error"]


def test_what_a_stage_asked_of_the_model_is_counted_once(done):
    """A candidate's chain directory holds the ledger of what writing it asked for. ⑧ sends the directory on, and
    after it the run's count is still what the stages' own ledgers say."""
    from discover import endpoint

    run = done / "run"
    ledgers = {path.relative_to(run): endpoint.spent_by(path) for path in run.rglob("model_use.jsonl")}
    assert not [path for path in ledgers if path.parts[0] == "08-card"]
    written = [said for path, said in ledgers.items() if path.parts[0] == "06-verify"]
    assert len(written) == 2
    counted = json.loads((run / "report.json").read_text())["used"]["model"]["requests"]
    assert counted == sum(said.get("requests", 0) for said in ledgers.values()) >= len(written)


def test_only_the_listed_files_of_a_directory_are_sent(tmp_path):
    from discover.flow.interface import Stop
    from discover.flow.stages import card

    chain = tmp_path / "chain"
    (chain / "write/q").mkdir(parents=True)
    for name in ("summary.json", "write/q/plugin.patch", "write/q/agent.log", "write/q/model_use.jsonl"):
        (chain / name).write_text("{}")
    card.bring(chain, tmp_path / "sent", card.CHAIN)
    sent = sorted(p.relative_to(tmp_path / "sent").as_posix() for p in (tmp_path / "sent").rglob("*.*"))
    assert sent == ["summary.json", "write/q/plugin.patch"]
    (chain / "write/linked").symlink_to(chain / "write/q")  # the pattern follows it: it is refused
    with pytest.raises(Stop, match="link_in_inputs"):
        card.bring(chain, tmp_path / "again", card.CHAIN)
    (chain / "write/linked").unlink()
    (chain / "summary.json").unlink()
    with pytest.raises(Stop, match="missing_input"):
        card.bring(chain, tmp_path / "again", card.CHAIN)


def test_the_registration_of_a_registered_model_goes_with_its_sample(tmp_path):
    from types import SimpleNamespace

    from discover.flow.interface import Stop
    from discover.flow.stages import card

    kept, entry, runners = tmp_path / "sample", tmp_path / "entry.json", tmp_path / "runners"
    (kept / "capture").mkdir(parents=True)
    (kept / "capture/manifest.json").write_text(json.dumps({"registered": {"sha256": "0"}}))
    (kept / "plan.json").write_text("{}")
    entry.write_text(json.dumps({"sha256": str(kept / "SHA256SUMS")}))
    (runners / "recipes").mkdir(parents=True)
    (runners / "recipes/serving.json").write_text('{"gpus": 8}')
    registration = runners / "models.yaml"

    def names(recipe):
        registration.write_text(f"models:\n  m:\n    recipes:\n      t/f: {{file: {recipe}}}\n")

    names("recipes/serving.json")
    config = {"goal": {}, "workload": "w", "concurrency": 1}
    context = SimpleNamespace(
        output=lambda *a: entry,
        items=lambda stage: {},
        config=config,
        runner={"limits_s": {}},
        rehearsal=True,
    )
    with pytest.raises(Stop, match="missing_input"):
        card.Card()._collect(context, tmp_path / "without", [])
    context.runner["registered"] = str(registration)
    sent = card.Card()._collect(context, tmp_path / "job", [])
    named = sent / json.loads((sent / "job.json").read_text())["sample"]["registered"]
    assert named.read_text() == registration.read_text()
    assert (named.parent / "recipes/serving.json").read_text() == '{"gpus": 8}'
    for outside in (str(runners / "recipes/serving.json"), "../sample/plan.json"):
        names(outside)
        with pytest.raises(Stop, match="bad_registration"):
            card.Card()._collect(context, tmp_path / f"job-{len(outside)}", [])


def test_what_was_asked_of_the_model_is_read_from_the_ledgers(tmp_path):
    from discover.flow import engine, state

    limits = {"requests": 10, "input_tokens": 100, "output_tokens": 50, "weighted_input_tokens": 80}
    config = {"limits": {"model": limits}}
    records = state.Records(tmp_path / "run")
    context = engine.Context(records, config, {"rehearsal": False}, "r", "s", {})
    for name, lines in (
        ("a", ['{"requests": 1}', '{"requests": 4, "output_tokens": 20}', '{"requ']),
        ("b/c", ['{"requests": 5, "output_tokens": -9, "input_tokens": "7"}']),
    ):
        (records.out / name).mkdir(parents=True)
        (records.out / name / engine.LEDGER).write_text("\n".join(lines))
    assert context.model_used() == {
        "requests": 9,
        "input_tokens": 0,
        "output_tokens": 20,
        "weighted_input_tokens": 0,
    }
    left = json.loads(context.model_budget(tmp_path).read_text())
    assert (left["requests"], left["output_tokens"], set(left["weights"]) >= {"input_tokens"}) == (
        1,
        30,
        True,
    )
    (records.out / "a" / engine.LEDGER).write_text('{"requests": 5}')
    with pytest.raises(engine.Stop, match="limit_model_use"):
        context.model_budget(tmp_path)


@pytest.mark.parametrize(
    "limits, said",
    [
        ({"rounds": 0}, "limits.rounds"),
        ({"candidates": 0}, "limits.candidates"),
        ({"model": {"requests": 1}}, "limits.model"),
    ],
)
def test_a_limit_that_cannot_be_held_is_refused(tmp_path, limits, said):
    place = limited(tmp_path, **limits)
    ran = flow("--rehearse", "--out", place / "run", "--setup", place / "setup")
    assert ran.returncode == 2 and said in ran.stderr, ran.stderr[-2000:]


def test_what_a_resumed_run_refuses(done, tmp_path):
    place = copy_of(done, tmp_path)
    assert "give --resume" in rehearse(place, ends=2).stderr
    patch = next((place / "run/05-patch/attempt-1").glob(f"{KEPT}.patch"))
    held = patch.read_bytes()
    patch.write_bytes(held + b"+# added by hand\n")
    assert "changed since it was written" in rehearse(place, "--resume", ends=2).stderr
    patch.write_bytes(held)
    for name in ("05-patch", "09-compare"):
        record = place / f"run/{name}/attempt-1/stage.json"
        record.write_text(json.dumps(json.loads(record.read_text()) | {"programs": "0" * 64}))
    refused = rehearse(place, "--resume", ends=2).stderr
    assert "programs changed since these stages ran: patch, compare" in refused
    rehearse(place, "--resume", "--allow-new-programs")
    # what costs a model or a machine is kept and said to be of earlier programs; what costs neither is done again
    assert report(place)["earlier_programs"] == ["patch"]
    assert [(place / f"run/{name}/attempt-2").exists() for name in ("05-patch", "09-compare")] == [
        False,
        True,
    ]
    written = (place / "run/report.md").read_text()
    again = f"- ⑨ compare of {KEPT}, {GAINLESS}: {engine.OUTGROWN}"
    assert f"Done again without being asked for:\n\n{again}\n" in written
    assert [entry["what"] for entry in report(place)["interventions"]] == ["resume"]
    # another configuration is another run
    (tmp_path / "other").mkdir()
    shutil.copytree(done / "setup", tmp_path / "other/setup", symlinks=True)
    config = tmp_path / "other/setup/flow.json"
    config.write_text(json.dumps(json.loads(config.read_text()) | {"concurrency": 16}))
    ran = flow("--rehearse", "--out", place / "run", "--setup", tmp_path / "other/setup", "--resume")
    assert ran.returncode == 2 and "start a new run" in ran.stderr, ran.stderr[-2000:]


def following(place, run, out, *argv):
    """The round after ``run``, by the configuration it left."""
    return flow(
        "--config", place / run / "next/flow.json", "--out", place / out, "--after", place / run, *argv
    )


def told(place, run):
    return json.loads((place / run / "report.json").read_text())


def left_open(place, run):
    """``{(round, candidate): (destination, {output: the file's text})}`` of what the run's next/ still holds."""
    directory = place / run / "next"
    decided = json.loads((directory / "next.json").read_text())["decided"]
    return {
        (entry["round"], entry["candidate"]): (
            entry["destination"],
            {name: (directory / held["path"]).read_text() for name, held in entry.get("files", {}).items()},
        )
        for entry in decided
        if entry["destination"] not in ("kept", "rolled_back")
    }


def test_a_stated_difference_is_said_to_be_unchecked_in_everything_that_is_kept(done, tmp_path):
    """What ⑤ lets on past a difference of numbers: the rehearsal's own triage stands in for ⑤, so its record is given
    what the real one leaves, and every later stage is made again from it."""
    place = copy_of(done, tmp_path)
    [record] = (place / "run").glob("*-triage/attempt-1/stage.json")
    said = json.loads(record.read_text())
    said["items"][KEPT]["facts"]["numeric_difference"] = ["one side rounds once more"]
    record.write_text(json.dumps(said))
    rehearse(place, "--resume")
    assert candidate(place, KEPT)[0] == "kept"
    *_, kept = sorted((place / "run").glob("*-decide/attempt-*/kept.json"))
    for held in json.loads(kept.read_text())["kept"]:
        assert "one side rounds once more" in held["before_merge"]
        assert "before this is merged" in held["before_merge"]
    *_, review = sorted((place / "run").glob(f"*-review/attempt-*/{KEPT}.json"))
    assert "one side rounds once more" in json.loads(review.read_text())["left_for_a_person"]
    *_, shown = sorted((place / "run").glob(f"*-review/attempt-*/{KEPT}.diff"))
    assert "rounds once more" not in shown.read_text()  # the agent that allows the code is not shown it
    assert f"{KEPT}: AKLR and the engine are said to differ" in (place / "run/report.md").read_text()
    left = json.loads((place / "run/next/next.json").read_text())
    assert "before this is merged" in left["patches"][0]["before_merge"]
    message = subprocess.run(
        ["git", "-C", str(place / "run/next/repo.git"), "log", "-1", "--format=%B", left["commit"]],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"- {KEPT}: AKLR and the engine are said to differ" in message.stdout


def test_the_next_round_waits_for_a_person_who_names_what_was_kept(tmp_path):
    rehearse(tmp_path)  # a run of its own: going on from it writes in it
    run, config = tmp_path / "run", tmp_path / "run/next/flow.json"
    left = json.loads((run / "next/next.json").read_text())
    assert left["kind"] == "merge" and [held["candidate"] for held in left["patches"]] == [KEPT]
    # what was kept is one commit to read, and none of it is a file anything could import
    assert "rehearsal_decode_q1" in (run / "next/next.diff").read_text()
    assert not list((run / "next").rglob("rehearsal_*"))
    approval = run / "next/approval.json"
    ran = following(tmp_path, "run", "run-2")
    assert ran.returncode == 2 and "waits for a person" in ran.stderr and left["commit"] in ran.stderr
    asked = {"commit": left["commit"], "patches": [held["sha256"] for held in left["patches"]]}
    for wrong in (asked | {"patches": ["0" * 64], "by": "a", "why": "b"}, asked | {"by": "a", "why": ""}):
        approval.write_text(json.dumps(wrong))
        ran = following(tmp_path, "run", "run-2")
        assert ran.returncode == 2 and "is wrong or lacks" in ran.stderr
    approval.write_text(json.dumps(asked | {"by": "a person", "why": "read the diff"}))
    said = json.loads(config.read_text())
    config.write_text(json.dumps(said | {"limits": said["limits"] | {"rounds": 1}}))
    ran = following(tmp_path, "run", "run-2")
    assert ran.returncode == 2 and "limits.rounds is 1 and this would be round 2" in ran.stderr
    config.write_text(json.dumps(said))
    assert not (tmp_path / "run-2").exists()

    ran = following(tmp_path, "run", "run-2")
    assert ran.returncode in (0, 3), ran.stdout[-3000:] + ran.stderr[-3000:]
    second = told(tmp_path, "run-2")
    assert second["round"] == 2 and second["after"]["previous"] == str(run)
    first = told(tmp_path, "run")["used"]
    assert second["carried"]["machine_starts"] == first["machine_starts"]
    assert second["used"]["machine_starts"] > first["machine_starts"]  # a new sample, on the approved tree
    assert second["used"]["card_hours"] >= first["card_hours"]
    head = subprocess.run(
        ["git", "-C", str(run / "next/approved"), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    assert head.stdout.strip() == left["commit"]
    # the one that was rolled back is tried again, because what it was judged on is other now
    assert [held["candidate"] for held in second["retried"]] == [GAINLESS]
    assert second["retried"][0]["changed"] == ["sample", "AKLR commit"]
    ran = following(tmp_path, "run", "run-again")
    assert ran.returncode == 2 and "one run has one next round" in ran.stderr
    ran = following(tmp_path, "run", "run/inside")
    assert ran.returncode == 2 and "a directory of its own" in ran.stderr
    ran = flow("--config", config, "--out", tmp_path / "run-2", "--resume")
    assert ran.returncode == 2 and "give --after again" in ran.stderr, ran.stderr[-2000:]
    planted = run / "next/approved/benchmarks/json.py"  # which a program ① runs would import first
    planted.write_text("")
    ran = following(tmp_path, "run", "run-2", "--resume")
    assert ran.returncode == 2 and str(planted) in ran.stderr, ran.stderr[-2000:]
    planted.unlink()
    ran = following(tmp_path, "run", "run-2", "--resume")
    assert ran.returncode in (0, 3), ran.stdout[-3000:] + ran.stderr[-3000:]


def test_the_benchmarks_of_a_tree_are_held_to_the_commit_a_person_chose(tmp_path):
    from discover.flow import rounds

    tree = tmp_path / "tree"
    git = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    script, plugin = tree / "benchmarks/workload/check.py", tree / "aklr/plugins/a.py"
    for path in (script, plugin):
        path.parent.mkdir(parents=True)
        path.write_text("chosen\n")

    def commit(*first):
        for command in (*first, ["add", "-A"], ["commit", "-q", "-m", "c"]):
            subprocess.run([*git, *command], check=True, capture_output=True)

    commit(["init", "-q"])
    chosen = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    plugin.write_text("kept\n")
    commit()
    rounds.as_reviewed(tree, chosen)  # what was kept lies elsewhere

    def refused(path):
        with pytest.raises(rounds.Refused, match=re.escape(f"{path} is not what commit")):
            rounds.as_reviewed(tree, chosen)

    script.write_text("other\n")
    refused(script)
    script.unlink()
    refused(script)
    (tmp_path / "same").write_text("chosen\n")
    script.symlink_to(tmp_path / "same")  # the same bytes, from somewhere that can change
    refused(script)
    script.unlink()
    script.write_text("chosen\n")
    rounds.as_reviewed(tree, chosen)
    for added in ("benchmarks/json.py", "benchmarks/workload/__pycache__/check.pyc"):
        (tree / added).parent.mkdir(exist_ok=True)
        (tree / added).write_text("")
        refused(tree / added)
        (tree / added).unlink()
    (tree / "benchmarks/more").symlink_to(tmp_path)
    refused(tree / "benchmarks/more")
    (tree / "benchmarks/more").unlink()
    script.write_text("committed\n")  # not only what lies uncommitted
    commit()
    refused(script)


def test_what_is_left_over_the_limit_is_gone_on_with_on_the_same_sample(tmp_path):
    from discover.flow import rehearse as rehearsal

    config = rehearsal.set_up(tmp_path / "setup", Path(__file__).resolve().parents[3], {})
    said = json.loads(config.read_text())
    config.write_text(json.dumps(said | {"limits": said["limits"] | {"candidates": 1}}))
    rehearse(tmp_path, "--break", "compare:noise")  # nothing gains, so nothing is kept
    assert candidate(tmp_path, KEPT) == ("rolled_back", "no_gain")
    assert candidate(tmp_path, GAINLESS) == ("not_tried", "over_candidate_limit")
    left = json.loads((tmp_path / "run/next/next.json").read_text())
    assert left["kind"] == "continue" and left["not_tried"]
    open_ = left_open(tmp_path, "run")
    # what was not walked goes somewhere, and what says where goes with it
    assert open_ and all("stand-in" in files["triage"] for _, files in open_.values())
    assert "## Left to do, all rounds" in (tmp_path / "run/report.md").read_text()

    ran = following(tmp_path, "run", "run-2")  # nobody is asked: the tree is the same
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
    second = told(tmp_path, "run-2")
    held = second["candidates"]
    assert held[KEPT]["destination"] == "rolled_back"
    assert held[KEPT]["history"][-1]["reason"] == "decided_in_round_1"
    assert held[GAINLESS]["history"][-1]["reason"] == "no_gain"
    facts = json.loads((tmp_path / "run-2/03-discover/attempt-1/stage.json").read_text())["facts"]
    assert facts["from_round"] == 1 and "retried" not in second
    assert not list((tmp_path / "run-2/03-discover").rglob("job.json"))  # nothing was analysed again
    assert second["next"]["kind"] == "none" and "nothing is left untried" in second["next"]["why"]
    # nothing of round 1 is lost: the last run's own directory holds the files, not a path into the run before
    assert open_.items() <= left_open(tmp_path, "run-2").items()
    assert second["open"] and {entry["round"] for entry in second["open"]} == {1}

    kept = tmp_path / "run/next/next.json"
    kept.write_text(kept.read_text().replace('"continue"', '"merge"'))
    ran = following(tmp_path, "run", "run-2", "--resume")
    assert ran.returncode == 2 and "is not what that run wrote" in ran.stderr


def test_a_question_the_ranking_does_not_list_is_a_candidate_too(tmp_path):
    from discover.flow.stages.analyse import candidates_of

    sites = [{"id": "Q1", "verdict": "route_missing", "file": "a.py", "function": "f"}]
    sites += [
        {"id": "Q6", "verdict": "copy_only", "file": name, "function": "g"} for name in ("b.py", "c.py")
    ]
    (tmp_path / "decode/rank").mkdir(parents=True)
    ranked = {"kernel": [{"id": "Q1", "contract": "c@1"}], "said_of": sites}
    (tmp_path / "decode/rank/ranked.json").write_text(json.dumps(ranked))
    found = candidates_of(tmp_path)
    assert {item: row["section"] for item, row in found.items()} == {
        "decode-Q1": "kernel",
        "decode-Q6": "said",
    }
    assert [site["file"] for site in found["decode-Q6"]["call_sites"]] == ["b.py", "c.py"]


def test_the_kept_tree_of_a_real_run_is_not_gone_on_from(tmp_path):
    from discover.flow import rounds, state

    said = {"kind": "merge", "round": 1, "why": "", "target": {}, "commit": "c"}
    for earlier, this in ((False, False), (False, True), (True, False)):
        previous = tmp_path / f"run-{earlier}-{this}"
        (previous / "next").mkdir(parents=True)
        state.write_json(previous / "next/next.json", said | {"rehearsal": earlier})
        state.write_json(previous / "flow.json", {"next": state.digest(previous / "next/next.json")})
        with pytest.raises(rounds.Refused, match="has to run shut in"):
            rounds.follow(previous, {"limits": {"rounds": 2}}, tmp_path / "out", False, {"rehearsal": this})
        assert not (previous / "next/taken.json").exists()


def test_the_card_takes_candidates_as_they_are_ranked_and_one_it_did_not_start_is_not_judged(tmp_path):
    from discover.flow.stages.analyse import ranked
    from discover.flow.stages.card import Card

    found = {"decode-Q1": "low", "decode-Q2": "kernel", "prefill-Q1": "reuse", "prefill-Q2": "kernel"}
    listed = tmp_path / "candidates.json"
    listed.write_text(json.dumps({item: {"section": section} for item, section in found.items()}))
    context = SimpleNamespace(
        output=lambda *_: listed, record=lambda _: ({"candidates": list(found)}, None), rehearsal=False
    )
    wanted = ["prefill-Q1", "decode-Q2", "prefill-Q2", "decode-Q1"]
    assert ranked(context, dict.fromkeys(found)) == wanted
    (tmp_path / "card").mkdir()
    record = {"not_run": "no time is left for the whole of it", "stand_in": False}
    (tmp_path / "card/decode-Q1.json").write_text(json.dumps(record))
    outcome = Card()._judge(context, tmp_path, "decode-Q1", {"gone_verified": True})
    assert (outcome.status, outcome.reason, outcome.error) == ("failed", "no_time", record["not_run"])


def test_candidates_of_both_phases_are_ranked_by_what_they_could_save_of_a_request(tmp_path):
    from discover.flow import report
    from discover.flow.stages.analyse import ranked, unbounded

    listed_as = (  # as the listing has them: decode first
        ("decode-Q2", "kernel", 0.4),
        ("decode-Q1", "kernel", 0.012),
        ("decode-Q6", "kernel", 0.0008),
        ("decode-Q5", "low", 0.0006),
        ("prefill-Q1", "kernel", 0.22),
        ("prefill-Q4", "kernel", 0.004),
        ("prefill-Q7", "reuse", None),
        ("prefill-Q9", "hold", 0.5),
    )
    found = {item: {"section": s, "gain_bound_of_request": bound} for item, s, bound in listed_as}
    listed = tmp_path / "candidates.json"
    listed.write_text(json.dumps(found))
    context = SimpleNamespace(output=lambda *_: listed, record=lambda _: ({"candidates": list(found)}, None))
    assert ranked(context, found) == [
        "decode-Q2",
        "prefill-Q1",
        "decode-Q1",
        "prefill-Q4",
        "decode-Q6",
        "prefill-Q7",  # handed out, but how much it could save is not known
        "prefill-Q9",  # not handed out, however much it could save
        "decode-Q5",
    ]
    assert unbounded(found) == ["prefill-Q7"]
    said = {"ended": "complete", "used": {"machine_starts": 0, "card_hours": 0}, "stages": []}
    said |= {"earlier_programs": [], "candidates": {}, "interventions": [], "unbounded": unbounded(found)}
    assert "is not known of prefill-Q7" in report.markdown(said)


def test_a_side_that_was_not_analysed_is_the_first_thing_a_report_says(tmp_path):
    from discover.flow import report

    record = dict.fromkeys(("attempt", "seconds", "level", "reason", "step", "error"), "")
    record |= {"stage": "discover", "label": "4", "status": "passed", "programs": "p"}
    record["facts"] = {"not_analysed": ["prefill"]}
    records = SimpleNamespace(out=tmp_path, latest=lambda *_: (record, tmp_path))
    records.run = lambda: {"used": {"machine_starts": 0, "card_hours": 0}, "log": [{"programs": "p"}]}
    said = report.collect(records, [SimpleNamespace(name="discover", label="4")], 0, 1)
    assert said["not_analysed"] == ["prefill"]
    first = report.markdown(said).splitlines()[2]
    assert first.startswith("**Not analysed: prefill.**") and "no opportunity" in first


def test_the_analysis_says_which_side_it_did_not_analyse_and_a_following_round_still_does(
    tmp_path, monkeypatch
):
    from discover.flow.stages import analyse

    def analysed(argv):
        out = Path(argv[argv.index("--out") + 1])
        (out / "run/decode/rank").mkdir(parents=True)
        (out / "run/decode/rank/ranked.json").write_text("{}")
        (out / "run/run_record.json").write_text(json.dumps({"not_analysed": {"prefill": "spent"}}))
        (out / "job.json").write_text(json.dumps({"ok": True}))
        return 0

    monkeypatch.setattr(analyse.job, "main", analysed)
    entry = tmp_path / "entry.json"
    entry.write_text(json.dumps({"id": "a-sample"}))
    context = SimpleNamespace(after=None, rehearsal=False, config={"workload": "w", "concurrency": 1})
    context.output = lambda *_: entry
    context.model_budget = lambda out: out / "budget.json"
    (tmp_path / "out").mkdir()
    done = analyse.Analyse().run(context, tmp_path / "out")
    assert done.facts["not_analysed"] == ["prefill"]

    listed = {"path": str(tmp_path / "out/candidates.json"), "not_analysed": ["prefill"]}
    listed["sha256"] = analyse.state.digest_bytes((tmp_path / "out/candidates.json").read_bytes())
    context.after = {"kind": "continue", "candidates": listed, "round": 2}
    (tmp_path / "next").mkdir()
    assert analyse.Analyse().run(context, tmp_path / "next").facts["not_analysed"] == ["prefill"]


@pytest.mark.parametrize("cut", [[], ["prefill"]])
def test_a_run_with_nothing_left_says_what_it_never_analysed(tmp_path, monkeypatch, cut):
    from discover.flow import rounds

    (tmp_path / "kept.json").write_text(json.dumps({"kept": []}))
    saved, facts = [], {"decide": {"candidates": {}}, "discover": {"not_analysed": cut}}
    records = SimpleNamespace(run=lambda: {"used": {}}, save_run=saved.append)
    context = SimpleNamespace(out=tmp_path, records=records, rehearsal=False, after=None)
    context.record = lambda stage: ({"facts": facts[stage]}, tmp_path)
    context.output = lambda stage, name: tmp_path / "kept.json"
    context.facts = lambda stage: {"sample": "a-sample"}
    context.fixed, context.runner_file = {"tree": "c1"}, tmp_path / "kept.json"
    context.config = {"workload": "w", "concurrency": 1, "goal": "g", "limits": {}}
    monkeypatch.setattr(rounds, "_decided", lambda *_: ([], []))
    rounds.write(context, True)
    why = json.loads((tmp_path / "next/next.json").read_text())["why"]
    assert why.startswith("nothing was kept and nothing is left untried")
    assert why.endswith("; not analysed: prefill") if cut else "analysed" not in why


def test_a_candidate_that_could_save_next_to_nothing_takes_no_place_among_the_candidates(tmp_path):
    from discover.flow.stages import analyse
    from discover.flow.stages.patch import Patch

    # read, not imported: rank.py imports what is beside it and runs as a script
    ranking = (Path(analyse.__file__).parents[2] / "campaign/rank/rank.py").read_text()
    assert f"\nLOW = {analyse.FLOOR_OF_REQUEST}\n" in ranking
    bounds = {
        "decode-Q2": 0.4,
        "decode-Q6": 0.0008,
        "prefill-Q1": 0.22,
        "prefill-Q4": 0.001,
        "prefill-Q5": None,
    }
    found = {item: {"section": "kernel"} for item in bounds}
    for item, bound in bounds.items():
        found[item] |= {} if bound is None else {"gain_bound_of_request": bound}
    listed = tmp_path / "candidates.json"
    listed.write_text(json.dumps(found))
    context = SimpleNamespace(output=lambda *_: listed, record=lambda _: ({"candidates": list(found)}, None))
    context.config = {"limits": {"candidates": 3}}
    held = {item: outcome.reason for item, outcome in Patch().hold(context, list(found)).items()}
    assert held == {"decode-Q6": "low_gain", "prefill-Q5": "over_candidate_limit"}
    assert "0.080% of a request" in Patch().hold(context, ["decode-Q6"])["decode-Q6"].error


def test_what_an_earlier_attempt_measured_stays_named_when_the_candidate_is_not_taken_again(tmp_path):
    from discover.flow import report, state

    records = state.Records(tmp_path)
    stage = SimpleNamespace(name="card")
    for number, items in (
        (1, {"a": {"attempt": 1, "outputs": {"measured": {"path": "machine/measured/a"}}}}),
        (2, {}),
    ):
        directory = records.stage_directory(8, stage) / f"attempt-{number}"
        directory.mkdir(parents=True)
        state.write_json(directory / "stage.json", {"items": items})
    candidates = {"a": {"destination": "not_tried", "history": [{"reason": "low_gain"}]}}
    report.measured_earlier(records, 8, stage, candidates)
    assert candidates["a"]["schema_files_measured"] == "08-card/attempt-1/machine/measured/a"
    said = {"ended": "complete", "used": {"machine_starts": 0, "card_hours": 0}, "stages": []}
    said |= {"earlier_programs": [], "interventions": [], "candidates": candidates}
    candidates["a"] |= {"stage": "patch", "status": "judged"}
    assert "low_gain; measured on a card, not compared in service" in report.markdown(said)


def test_what_a_measurement_accepted_is_in_the_commit_of_what_was_kept(tmp_path):
    from discover.flow import rounds, state

    tree, out, name = tmp_path / "tree", tmp_path / "run", "aklr/plugins/a/measured.json"
    git = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    (tree / name).parent.mkdir(parents=True)
    (tree / name).write_text("before\n")
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "base"]):
        subprocess.run(git + command, check=True, capture_output=True)
    base = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    def kept(item, text):
        (out / item / "accepted" / name).parent.mkdir(parents=True, exist_ok=True)
        (out / item / "accepted" / name).write_text(text)
        schemas = {name: state.digest_bytes(text.encode())}
        return {"candidate": item, "schemas": schemas, "accepted": f"{item}/accepted"}

    records = SimpleNamespace(run=lambda: {"log": [{"at": "2026-12-29T00:00:00+00:00"}]})
    context = SimpleNamespace(fixed={"tree": base}, runner={"tree": str(tree)}, out=out, records=records)
    (out / "next").mkdir(parents=True)
    commit, measured = rounds._commit(context, out / "next", [kept("decode-Q2", "after\n")])
    repository = str(out / "next/repo.git")
    held = subprocess.run(
        ["git", "-C", repository, "show", f"{commit}:{name}"], capture_output=True, text=True
    )
    assert held.stdout == "after\n"
    assert [(one["path"], one["source"]) for one in measured] == [(name, f"decode-Q2/accepted/{name}")]
    with pytest.raises(rounds.Refused, match="each in its own way"):
        rounds._commit(context, out / "next", [kept("decode-Q2", "one\n"), kept("prefill-Q1", "other\n")])
    changed = kept("decode-Q2", "after\n")
    (out / "decode-Q2/accepted" / name).write_text("written after ⑩\n")
    with pytest.raises(rounds.Refused, match="not the schema file the run kept"):
        rounds._commit(context, out / "next", [changed])


def test_a_person_s_record_adds_to_what_a_stopped_run_may_spend(tmp_path):
    from discover.flow import rehearse as rehearsal

    config = rehearsal.set_up(tmp_path / "setup", Path(__file__).resolve().parents[3], {})
    said = json.loads(config.read_text())
    config.write_text(json.dumps(said | {"limits": said["limits"] | {"machine_starts": 1}}))
    rehearse(tmp_path, ends=1)  # the sample takes the one start
    assert stages(tmp_path)["card"]["reason"] == "limit_machine_starts"
    record = tmp_path / "more.json"
    record.write_text(json.dumps({"add": {"machine_starts": 1}, "by": "a person", "why": "one card run"}))
    ran = flow("--rehearse", "--out", tmp_path / "new", "--setup", tmp_path / "setup", "--add-limits", record)
    assert ran.returncode == 2 and "a run there is" in ran.stderr, ran.stderr[-2000:]
    for wrong in (
        {"add": {"candidates": 1}, "by": "a", "why": "b"},
        {"add": {"machine_starts": -1}, "by": "a", "why": "b"},
        {"add": {"machine_starts": True}, "by": "a", "why": "b"},
        {"add": {"machine_starts": 1}, "by": "a", "why": " "},
        {"add": {"machine_starts": 1}, "by": "a", "why": "b", "set": {}},
        {"add": {}, "by": "a", "why": "b"},
        {"add": {"model": {}}, "queue_s": 60, "by": "a", "why": "b"},
        {"add": {}, "queue_s": 0, "by": "a", "why": "b"},
        {"add": {}, "queue_s": 1.5, "by": "a", "why": "b"},
        {"add": {}, "queue_s": True, "by": "a", "why": "b"},
    ):
        other = tmp_path / "wrong.json"
        other.write_text(json.dumps(wrong))
        ran = rehearse(tmp_path, "--resume", "--add-limits", other, ends=2)
        assert "raises no limit" in ran.stderr, ran.stderr[-2000:]
    rehearse(tmp_path, "--resume", ends=1)  # without the record nothing is raised
    rehearse(tmp_path, "--resume", "--add-limits", record)
    last = report(tmp_path)["interventions"][-1]
    assert (last["limits_added"], last["by"], last["why"]) == (
        {"machine_starts": 1},
        "a person",
        "one card run",
    )
    ran = rehearse(tmp_path, "--resume", "--add-limits", record, ends=2)
    assert "was counted at" in ran.stderr


def test_what_was_kept_may_only_change_plugins_and_tests(tmp_path):
    from discover.flow import rounds

    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    (tmp_path / "aklr/core").mkdir(parents=True)
    (tmp_path / "aklr/core/x.py").write_text("one\n")
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "base"]):
        subprocess.run(git + command, check=True, capture_output=True)
    base = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (tmp_path / "aklr/core/x.py").write_text("two\n")
    change = tmp_path / "core.patch"
    change.write_text(subprocess.run(git + ["diff"], capture_output=True, text=True).stdout)
    with pytest.raises(rounds.Refused, match="which a kept change may not"):
        rounds._tree_of(tmp_path, base, [change], {})
    with pytest.raises(rounds.Refused, match="which a kept change may not"):
        rounds._tree_of(tmp_path, base, [], {"aklr/core/measured.json": b"{}"})
    assert rounds._tree_of(tmp_path, base, [], {"aklr/plugins/a/measured.json": b"{}"})


# the rehearsal's provider, refusing the requests whose name starts with ``refused``, as a provider of real machines
# does one it will not send; the job named ``fails`` gets its machine and fails on it
REFUSING = """
from discover.provider import MachineError
from discover.standins import flow


class Provider(flow.Provider):
    def start(self, job):
        if job["name"].startswith({refused!r}):
            raise MachineError("The request for a machine was refused.")
        if job["name"] == {fails!r}:
            self.mode = "fails"
        return super().start(job)


def provider(settings):
    return Provider(**settings)
"""


def refusing(place, refused, fails=""):
    from discover.flow import rehearse as rehearsal

    rehearsal.set_up(place / "setup", Path(__file__).resolve().parents[3], {})
    (place / "refusing.py").write_text(REFUSING.format(refused=refused, fails=fails))
    runner = place / "setup/runner.json"
    named = json.loads(runner.read_text()) | {"provider": str(place / "refusing.py")}
    runner.write_text(json.dumps(named))


@pytest.mark.parametrize("refused, stage, starts", [("", "sample", 0), ("flow-card", "card", 1)])
def test_a_request_the_provider_refuses_is_no_start_and_is_not_asked_again(tmp_path, refused, stage, starts):
    refusing(tmp_path, refused)
    rehearse(tmp_path, ends=1)
    row = stages(tmp_path)[stage]
    assert (row["status"], row["reason"]) == ("failed", "machine_not_made")
    assert "was refused" in row["error"]
    used = report(tmp_path)["used"]
    assert used["machine_starts"] == starts and (starts or used["card_hours"] == 0)
    records = list((tmp_path / "run").glob(f"*-{stage}/attempt-1/**/machine*.json"))
    assert [json.loads(path.read_text())["state"] for path in records] == ["not made"]


def test_a_job_that_ran_on_its_machine_and_failed_is_not_asked_again(tmp_path):
    refusing(tmp_path, "flow-card-2", fails="flow-card-1")
    flow("--rehearse", "--out", tmp_path / "run", "--setup", tmp_path / "setup")
    assert report(tmp_path)["used"]["machine_starts"] == 2  # the sample's and the card job's that failed
    said = [held["history"][-1] for held in report(tmp_path)["candidates"].values()]
    said = [one for one in said if one.get("reason") == "machine"]
    assert said and all("the machine failed:" in one["error"] for one in said), said
    assert [path.name for path in (tmp_path / "run").glob("*-card/attempt-1/machine-*.json")] == [
        "machine-1.json"
    ]


# a provider of which the first machine of each of the jobs named never runs it
STUCK = """
from discover.standins import flow


class Provider(flow.Provider):
    def start(self, job):
        handle = super().start(job)
        return handle | ({"stuck": True} if job["name"] in ("flow-card-1",) else {})

    def status(self, handle):
        return {"state": "starting"} if handle.get("stuck") else super().status(handle)


def provider(settings):
    return Provider(**settings)
"""


def test_one_more_machine_is_had_in_place_of_one_that_never_ran_the_job(tmp_path):
    from discover.flow import rehearse as rehearsal

    rehearsal.set_up(tmp_path / "setup", Path(__file__).resolve().parents[3], {})
    (tmp_path / "stuck.py").write_text(STUCK)
    runner = tmp_path / "setup/runner.json"
    named = json.loads(runner.read_text()) | {"provider": str(tmp_path / "stuck.py"), "poll_s": 0.2}
    named["limits_s"] = named.get("limits_s", {}) | {"start": 2}
    runner.write_text(json.dumps(named))
    rehearse(tmp_path)
    assert stages(tmp_path)["card"]["status"] == "passed"
    assert report(tmp_path)["used"]["machine_starts"] == 3
    assert candidate(tmp_path, KEPT) == ("kept", "")


def authorized(tmp_path, **limits):
    """A rehearsal's set-up run by --config on an authorization of its own: the command's words and the authorization."""
    from discover import grant
    from discover.flow import rehearse as rehearsal

    config = rehearsal.set_up(tmp_path / "setup", Path(__file__).resolve().parents[3], {})
    said = json.loads(config.read_text())
    model = {name: said["limits"]["model"][name] for name in grant.MODEL}
    said["limits"] = {"candidates": said["limits"]["candidates"], "rounds": 1}
    config.write_text(json.dumps(said))
    runner = config.parent / said["runner"]
    machine = json.loads(runner.read_text())
    machine["provider_settings"]["name_prefix"] = "ours"
    runner.write_text(json.dumps(machine))
    words = ["--config", config, "--out", tmp_path / "run"]
    ran = flow(*words, "--request-grant", tmp_path / "asked.json")
    assert ran.returncode == 0 and not (tmp_path / "run").exists(), ran.stderr[-4000:]
    asked = json.loads((tmp_path / "asked.json").read_text())
    until = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    signed = {"machine_starts": 2, "card_hours": 20, "gpus": 8, "job_s": 600, "queue_s": 60}
    signed |= {"model": model, "not_after": until} | limits
    grant.sign(asked | signed, tmp_path / "grant.json", "a person")
    return words, tmp_path / "grant.json"


def test_a_run_on_an_authorization_is_counted_in_it_and_it_holds_for_that_run_alone(tmp_path):
    from discover import grant

    words, path = authorized(tmp_path)
    ran = flow(*words, "--grant", path)
    assert ran.returncode == 0, ran.stdout[-4000:] + ran.stderr[-4000:]
    with grant.accounted(path) as account:
        assert [one["end"] for one in account["asked"]] == ["succeeded", "succeeded"]  # the sample, the card
        starts, hours = grant.used(account)
    used = report(tmp_path)["used"]
    assert (starts, round(hours, 6)) == (used["machine_starts"], round(used["card_hours"], 6)) and starts == 2
    assert account["run_id"] == json.loads((tmp_path / "run/flow.json").read_text())["id"]

    shutil.rmtree(tmp_path / "run")  # the same directory, emptied: another run, which it does not hold for
    ran = flow(*words, "--grant", path)
    assert ran.returncode == 2 and "taken by another run" in ran.stderr, ran.stderr[-4000:]
    with grant.accounted(path) as account:
        assert len(account["asked"]) == 2


def test_an_authorization_s_limit_stops_the_run_and_nothing_is_added_to_it(tmp_path):
    words, path = authorized(tmp_path, machine_starts=1)
    ran = flow(*words, "--grant", path)
    assert ran.returncode == 1, ran.stdout[-4000:] + ran.stderr[-4000:]
    row = stages(tmp_path)["card"]
    assert (row["status"], row["reason"]) == ("failed", "limit_machine_starts")
    record = tmp_path / "more.json"
    record.write_text(json.dumps({"add": {"machine_starts": 1}, "by": "a person", "why": "one more"}))
    ran = flow(*words, "--grant", path, "--resume", "--add-limits", record)
    assert ran.returncode == 2 and "added limits" in ran.stderr, ran.stderr[-4000:]

    config = Path(words[1])
    config.write_text(config.read_text() + " ")
    ran = flow(*words, "--grant", path, "--resume")
    assert ran.returncode == 2 and "not what was authorized: config" in ran.stderr, ran.stderr[-4000:]


def test_a_record_says_how_long_a_machine_was_held(tmp_path):
    from discover import provider

    path = tmp_path / "machine.json"
    assert provider.held_s(path) is None  # nothing was sent
    for said, held in (
        ({"handle": None, "state": "not made"}, None),
        ({"handle": None, "state": "asked"}, math.inf),  # interrupted while it was asked for
        ({"handle": {"id": "x"}, "state": "starting", "gone_verified": 9.0}, None),
        ({"handle": {"id": "x"}, "state": "starting", "gone_verified": None}, math.inf),
        ({"handle": {"id": "x"}, "state": "running", "running_since": 2.0, "gone_verified": 9.0}, 7.0),
        ({"handle": {"id": "x"}, "state": "running", "running_since": 2.0, "gone_verified": None}, math.inf),
    ):
        path.write_text(json.dumps(said))
        assert provider.held_s(path) == held, said


QUEUED = """
import time

from discover.standins import flow


class Provider(flow.Provider):
    def start(self, job):
        handle = super().start(job)
        return handle | ({"up": time.time() + 4} if job["name"].startswith("flow-card") else {})

    def status(self, handle):
        if time.time() < handle.get("up", 0):
            return {"state": "starting"}
        return super().status(handle)


def provider(settings):
    return Provider(**settings)
"""


def test_a_machine_that_is_waited_out_is_no_start_and_a_record_may_give_longer_to_wait(tmp_path):
    from discover.flow import rehearse as rehearsal

    rehearsal.set_up(tmp_path / "setup", Path(__file__).resolve().parents[3], {})
    (tmp_path / "queued.py").write_text(QUEUED)
    runner = tmp_path / "setup/runner.json"
    named = json.loads(runner.read_text())
    named |= {"provider": str(tmp_path / "queued.py"), "poll_s": 0.2}
    named["limits_s"] = named.get("limits_s", {}) | {"start": 1}
    runner.write_text(json.dumps(named))
    rehearse(tmp_path, ends=1)
    row = stages(tmp_path)["card"]
    assert (row["status"], row["reason"]) == ("failed", "machine_not_made")
    assert "did not come up in time" in row["error"]
    used = report(tmp_path)["used"]
    # one more was asked for in place of the first, which never ran the job: each is a start, neither took a card hour
    assert used["machine_starts"] == 3  # with the sample's
    assert len(list((tmp_path / "run").glob("*-card/attempt-1/machine-*.json"))) == 2

    record = tmp_path / "longer.json"
    record.write_text(json.dumps({"add": {}, "queue_s": 120, "by": "a person", "why": "the queue is long"}))
    rehearse(tmp_path, "--resume", "--add-limits", record)
    said = report(tmp_path)
    last = said["interventions"][-1]
    assert (last["queue_s"], last["limits_added"], last["why"]) == (120, {}, "the queue is long")
    assert said["used"]["machine_starts"] == 4
    assert said["used"]["card_hours"] >= used["card_hours"]
    assert "queue_s 120" in (tmp_path / "run/report.md").read_text()


def test_a_run_is_said_on_the_command_line_and_held_to_its_authorization(tmp_path):
    from discover import grant
    from discover.flow import rehearse as rehearsal

    config = rehearsal.set_up(tmp_path / "setup", Path(__file__).resolve().parents[3], {})
    said = json.loads(config.read_text())
    runner = tmp_path / "setup/runner.json"
    machine = json.loads(runner.read_text())
    machine["provider_settings"]["name_prefix"] = "ours"
    runner.write_text(json.dumps(machine))
    words = ["--runner", runner, "--workload", said["workload"], "--concurrency", said["concurrency"]]
    words += ["--out", tmp_path / "run"]

    ran = flow(*words)
    assert ran.returncode == 2 and "the limits are the authorization's" in ran.stderr, ran.stderr[-4000:]
    ran = flow(*words, "--request-grant", tmp_path / "asked.json")
    assert ran.returncode == 0 and not (tmp_path / "run").exists(), ran.stderr[-4000:]
    written = json.loads((tmp_path / "run.flow.json").read_text())
    assert written["sample"] == "new" and written["again"] is False and written["goal"] == {"repeats": 2}
    assert set(written["limits"]) == {"candidates", "rounds"} and written["base_commit"]

    until = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    signed = {"machine_starts": 2, "card_hours": 20, "gpus": 8, "job_s": 600, "queue_s": 60}
    signed |= {"model": {n: said["limits"]["model"][n] for n in grant.MODEL}, "not_after": until}
    asked = json.loads((tmp_path / "asked.json").read_text())
    grant.sign(asked | signed, tmp_path / "grant.json", "a person")

    ran = flow(*words, "--grant", tmp_path / "grant.json", "--new-sample")
    assert ran.returncode == 2 and "says another run than these words" in ran.stderr, ran.stderr[-4000:]
    assert not (tmp_path / "run").exists()
    ran = flow(*words, "--grant", tmp_path / "grant.json")
    assert ran.returncode == 0, ran.stdout[-4000:] + ran.stderr[-4000:]
    assert report(tmp_path)["used"]["machine_starts"] == 2


@pytest.mark.parametrize(
    "words, said",
    [
        (["--concurrency", "48"], "goes with --workload"),
        (["--new-sample", "--config", "f"], "goes with --workload"),
        (["--repeats", "0", "--config", "f"], "goes with --workload"),
        (["--aiter-stack", "image", "--config", "f"], "goes with --workload"),
        (["--workload", "w", "--config", "f"], "in place of --config"),
        (["--workload", "w", "--rehearse"], "in place of --config"),
        (["--workload", "w", "--concurrency", "1"], "takes --runner and --concurrency"),
        (["--workload", "w", "--runner", "r"], "takes --runner and --concurrency"),
    ],
)
def test_the_words_of_a_run_go_together_or_nothing_starts(tmp_path, words, said):
    ran = flow(*words, "--out", tmp_path / "run")
    assert ran.returncode == 2 and said in ran.stderr, ran.stderr[-4000:]
    assert not (tmp_path / "run").exists() and not (tmp_path / "run.flow.json").exists()


def test_the_report_says_a_candidate_out_of_time_was_not_done_and_not_that_it_failed():
    from discover.flow import report as written

    entry = {"status": "failed", "reason": "no_time", "step": "the card check", "stage": "card"}
    said = {"ended": "complete", "stages": [], "earlier_programs": [], "interventions": []}
    said["candidates"] = {
        "decode-Q9": {"destination": "", "history": [entry], "stage": "card", "status": "failed"}
    }
    lines = written.markdown(said | {"used": {"machine_starts": 0, "card_hours": 0}})
    assert "| decode-Q9 | card | not done |  | not done: not enough time |" in lines
    assert "not judged" not in lines
    entry["reason"] = "card_broke"
    lines = written.markdown(said | {"used": {"machine_starts": 0, "card_hours": 0}})
    assert "| decode-Q9 | card | not done |  | not done: the card broke |" in lines


def test_the_machine_is_held_to_what_the_provider_says_of_its_set_up(monkeypatch):
    from discover import provider
    from discover.flow.interface import Stop
    from discover.flow.stages.preflight import hold_the_machine_to

    asked = []

    class Says:
        def machine_check(self, image, limits_s=None):
            asked.append(image)
            return ["no TraceLens", "no cache"]

    runner = {"provider": "p"}
    monkeypatch.setattr(provider, "load", lambda name, settings: Says())
    with pytest.raises(Stop, match="machine_not_ready") as refused:
        hold_the_machine_to(runner, "image@sha256:0")
    assert asked == ["image@sha256:0"] and "no TraceLens; no cache" in refused.value.error
    monkeypatch.setattr(provider, "load", lambda name, settings: object())  # one that cannot say is not asked
    hold_the_machine_to(runner, "image@sha256:0")


@pytest.mark.parametrize(
    "written, over",
    [({"card": 28800}, "card"), ({"capture": 28800}, "capture"), ({"card": 18000}, None), ({}, None)],
)
def test_a_limit_the_platform_would_cut_stops_before_any_machine(monkeypatch, written, over):
    from discover import provider
    from discover.flow.interface import Stop
    from discover.flow.stages.preflight import hold_the_machine_to

    class Caps:  # a provider whose platform lets a machine live 21600 s, and which adds 600 s to a job's own limit
        def machine_check(self, image, limits_s=None):
            # both limits are there to be held, also where the runner writes neither
            return [
                f"limits_s.{name} is too long" for name in ("capture", "card") if limits_s[name] + 600 > 21600
            ]

    monkeypatch.setattr(provider, "load", lambda name, settings: Caps())
    runner = {"provider": "p", "limits_s": written}
    if over is None:
        hold_the_machine_to(runner, "image@sha256:0")
        return
    with pytest.raises(Stop, match="machine_not_ready") as refused:
        hold_the_machine_to(runner, "image@sha256:0")
    assert refused.value.error == f"limits_s.{over} is too long"


def test_the_comparison_is_repeated_as_often_as_was_said_and_once_is_too_few(tmp_path):
    from discover.flow import rehearse as rehearsal

    config = rehearsal.set_up(tmp_path / "setup", Path(__file__).resolve().parents[3], {})
    said = json.loads(config.read_text()) | {"goal": {"repeats": 4}}
    config.write_text(json.dumps(said))
    ran = flow("--config", config, "--out", tmp_path / "run")
    assert ran.returncode == 0, ran.stdout[-4000:] + ran.stderr[-4000:]
    assert candidate(tmp_path, KEPT) == ("kept", "")
    returned = next((tmp_path / "run/08-card").glob(f"attempt-1/machine/compare/{KEPT}.json"))
    assert [one["version"] for one in json.loads(returned.read_text())["repetitions"]] == list("ABBAABBA")

    config.write_text(json.dumps(said | {"goal": {"repeats": 1}}))
    ran = flow("--config", config, "--out", tmp_path / "other")
    assert ran.returncode == 2 and "goal.repeats" in ran.stderr, ran.stderr[-4000:]


def test_the_aiter_that_is_said_to_be_meant_reaches_the_request_of_the_sample(tmp_path):
    from discover.flow import engine

    config = {"workload": "w", "concurrency": 4, "again": False}
    for said, stated in (({}, None), ({"aiter_stack": "image"}, "image")):
        context = SimpleNamespace(config=config | said, redo=[])
        assert engine.Context.target(context).get("aiter_stack") == stated
