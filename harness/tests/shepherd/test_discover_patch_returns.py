"""A change goes back to its writer where the screen before the review would refuse it, where its tests do not pass or
where none of them shows the route taking the op, with what was found and nothing else, twice at most in all
(patch/write.py). The tree, its export and every patch are real; the writers, the sandbox, the test run and the check
without a card are stand-ins."""

import importlib.util
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.flow import reviewer, routing  # noqa: E402
from discover.flow.stages import patch  # noqa: E402
from discover.patch import write  # noqa: E402

PLUGIN = "aklr/plugins/sglang/x.py"
TEST = "tests/plugins/sglang/test_x_route.py"
CHANGED = "X = 2\n"
CLEAN = "def test_x():\n    assert True\n"
REFUSED = "def test_x():\n    assert vars(object)\n"
REFUSED_TOO = "def test_x(o):\n    assert o.environ\n"
UNREACHED, REVERTED = "unreached", "reverted"


def ran(exit=0, took=("c",), names=("test_x",), ended="passed"):
    """What a run of the change's tests says: the cases ``names`` of TEST, each ended so, with ``took`` taken."""
    cases = {f"{TEST}::{name}": (ended, list(took)) for name in names}
    said = {"exit": exit, "doubles_unheld": [], "cases": cases, "defined": {TEST: list(names)}}
    return said


def git(tree, *args):
    command = ["git", "-C", str(tree), "-c", "user.name=test", "-c", "user.email=test@invalid", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


class Writers:
    """``turns``: what the writers of each round leave, as {path: text}, or a word for a writer that leaves nothing."""

    def __init__(self, turns):
        self.turns, self.rounds = list(turns), []

    def __call__(self, stage, prompts, socket, logs, answer, seconds, parallel=5, given=()):
        turn, records = self.turns[len(self.rounds)], {}
        self.rounds.append(dict(prompts))
        for name in prompts:
            tree = stage.work / name / "tree"
            tree.mkdir(parents=True)
            with tarfile.open(fileobj=io.BytesIO(given[name]["tree.tar"])) as held:
                held.extractall(tree, filter="data")
            self.found = git(tree, "status", "--porcelain", "-uall").split()
            record = {"exit": 0, "models": ["m"], "seconds": 1, "outside": [], "result": {}}
            record["answer"] = json.dumps({"changed": True, "round": len(self.rounds)}).encode()
            if turn == UNREACHED:
                record |= {"exit": 1, "models": [], "answer": None}
            elif turn == REVERTED:
                git(tree, "checkout", "-q", ".")
                git(tree, "clean", "-qfd")
            else:
                for path, text in turn.items():
                    (tree / path).parent.mkdir(parents=True, exist_ok=True)
                    (tree / path).write_text(text)
            records[name] = record
        return records


@pytest.fixture
def run(tmp_path, monkeypatch):
    repo, targets = tmp_path / "repo", tmp_path / "targets"
    (repo / PLUGIN).parent.mkdir(parents=True)
    (repo / PLUGIN).write_text("X = 1\n")
    (repo / TEST).parent.mkdir(parents=True)
    (repo / TEST).with_name("test_hook.py").write_text("")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD").strip()
    (targets / "q").mkdir(parents=True)
    (targets / "index.json").write_text(json.dumps([{"id": "q", "handed_over": True}]))
    (targets / "q/target.json").write_text(json.dumps({"hotspot": {}}))
    (targets / "q/case.json").write_text(json.dumps({"call_site": "f", "takeover": {"contract": "c"}}))

    class Stage:
        def __init__(self):
            self.root, self.work = tmp_path / "stage", tmp_path / "stage/work"
            self.work.mkdir(parents=True)

        def add_tool(self, *a):
            pass

        def add_input(self, *a):
            pass

        def remove(self):
            pass

    budget = SimpleNamespace(keep=lambda path: None, report=dict)
    monkeypatch.setenv("DISCOVER_STAGE_PARENT", str(tmp_path))
    monkeypatch.setattr(write.sandbox, "Stage", Stage)
    monkeypatch.setattr(write.agents, "startup_fault", lambda *a: None)
    monkeypatch.setattr(write.endpoint, "credentials", lambda environment: ("u", "k", False))
    monkeypatch.setattr(write.endpoint.Budget, "of", lambda *a: budget)
    monkeypatch.setattr(write.endpoint, "start_endpoint", lambda *a: SimpleNamespace(shutdown=lambda: None))
    tests, asked_to_run = [], []

    def tests_of(stage, made, names, out):
        asked_to_run.append(out.name)
        said = tests.pop(0) if tests else ran()
        (out / "tests.log").write_text(
            "....\n=== FAILURES ===\nE   assert 1 == 2\n" if said["exit"] else "1 passed\n"
        )
        return said

    monkeypatch.setattr(write, "tests_of", tests_of)
    taken = {"applied": True, "verdict": "taken", "wiring": "taken", "numbers": {"status": "match"}}
    monkeypatch.setattr(write, "checked_change", lambda *a: taken | {"kernel_state": ["served"]})

    def run(*turns, results=()):
        writers = Writers(turns)
        tests[:] = results
        monkeypatch.setattr(write.agents, "run_agents", writers)
        given = ["--repo", str(repo), "--base", base, "--engine-source", str(tmp_path), "--image", "i"]
        out = tmp_path / "out"
        write.main([*given, "--targets", str(targets), "--out", str(out)])
        row = json.loads((out / "rows.json").read_text())["rows"][0]
        return writers, row, out, reviewer.before_and_after(str(repo), base, out / "q/plugin.patch")

    return run


def test_a_change_the_screen_and_the_tests_take_goes_back_to_nobody(run):
    writers, row, _, changes = run({PLUGIN: CHANGED, TEST: CLEAN})
    assert len(writers.rounds) == 1 and reviewer.screen(changes) == []
    assert "returns" not in row and "written_in" not in row and row["tests"]["wired"] is True
    assert reviewer.rules() in writers.rounds[0]["q"]
    assert "the double has to hand it back with" in writers.rounds[0]["q"]


def test_a_refused_change_goes_back_with_the_findings_alone(run):
    writers, row, out, changes = run({PLUGIN: CHANGED, TEST: REFUSED}, {TEST: CLEAN})
    first, again = writers.rounds[0]["q"], writers.rounds[1]["q.return1"]
    hits = [{"file": TEST, "lines": [2], "rule": "calls vars"}]
    assert again == first + write.returned({"hits": hits, "tests": None})
    assert f"- {TEST}, line(s) 2: calls vars\n" in again and "Its tests" not in again
    assert writers.found == ["M", PLUGIN, "??", TEST]  # the writer has its change, not committed
    [back] = row["returns"]
    assert back["hits"] == hits and back["tests"] is None and back["lost"] == [] and back["agent"]["reported"]
    assert reviewer.screen(changes) == [] and changes[PLUGIN][1] == CHANGED
    assert row["written_in"] == "q.return1" and row["agent"]["reported"]
    assert json.loads((out / row["written_in"] / "report.json").read_text())["round"] == 2


def test_tests_that_fail_go_back_with_what_they_printed(run):
    results = [ran(exit=1, ended="failed"), ran()]
    writers, row, _, _ = run({PLUGIN: CHANGED, TEST: CLEAN}, {PLUGIN: "X = 3\n"}, results=results)
    again = writers.rounds[1]["q.return1"]
    assert "Its tests, run with every AKLR op double held to the op's contract: they did not pass." in again
    assert "What they printed:\n\n=== FAILURES ===\nE   assert 1 == 2\n" in again
    assert "The screen refuses" not in again
    [back] = row["returns"]
    assert (
        back["tests"] == "they did not pass" and back["failed"] == [f"{TEST}::test_x"] and back["hits"] == []
    )
    assert row["tests"]["exit"] == 0 and row["tests"]["wired"] is True


def test_tests_that_pass_without_reaching_the_op_go_back_and_stay_refused(run):
    nothing, another = (
        ran(took=()),
        ran(took=("d",)),
    )  # no double, then a double of another op than the takeover's
    writers, row, _, _ = run(
        {PLUGIN: CHANGED, TEST: CLEAN},
        {PLUGIN: "X = 3\n"},
        {PLUGIN: "X = 4\n"},
        results=[another, nothing, another],
    )
    assert [list(round) for round in writers.rounds] == [["q"], ["q.return1"], ["q.return2"]]
    again = writers.rounds[1]["q.return1"]
    assert "in no passing case of yours did the double of c take a call of its contract" in again
    assert "What they printed" not in again
    assert len(row["returns"]) == 2 == write.RETURNS and row["tests"]["wired"] is False
    facts, place = routing.after_check(row, {"verdict": "taken", "numbers": {"status": "match"}})
    assert (place.reason, place.destination) == ("tests_failed", "cannot_judge")
    assert "taking a call of its contract" in place.why


def test_what_a_return_takes_away_of_the_tests_is_on_the_record(run):
    was = ran(exit=1, names=("test_x", "test_y"), ended="failed")
    writers, row, _, _ = run(
        {PLUGIN: CHANGED, TEST: CLEAN}, {PLUGIN: "X = 3\n"}, results=[was, ran(names=("test_x",))]
    )
    [back] = row["returns"]
    assert back["lost"] == [f"{TEST}::test_y"]
    said = patch.sent_back(back)
    assert said.startswith(f"its tests: they did not pass (failed: {TEST}::test_x, {TEST}::test_y)")
    assert said.endswith(f"; the return took away {TEST}::test_y")


def test_what_is_lost_is_named_by_file_function_and_case():
    before = {"defined": {"a.py": ["test_p"], "b.py": ["test_q", "TestC::test_r"]}}
    before["cases"] = {
        "a.py::test_p": ("passed", []),
        "b.py::test_q[1]": ("passed", []),
        "b.py::test_q[2]": ("failed", []),
        "b.py::TestC::test_r[x]": ("passed", []),
        "b.py::TestC::test_r[y]": ("skipped", []),
    }
    after = {"defined": {"b.py": ["TestC::test_r", "test_q"]}}
    after["cases"] = {"b.py::test_q[1]": ("passed", []), "b.py::TestC::test_r[x]": ("skipped", [])}
    # the file with all it held, a case that is gone, and one that no longer runs
    assert write.lost_by(before, after) == ["a.py", "b.py::TestC::test_r[x]", "b.py::test_q[2]"]
    assert write.lost_by(before, {"defined": {"a.py": ["test_p"], "b.py": []}, "cases": {}}) == [
        "b.py::test_q",
        "b.py::TestC::test_r",
        "a.py::test_p",
    ]
    assert write.lost_by(before, before) == []


def test_both_kinds_go_back_together_and_twice_at_most(run):
    results = [ran(exit=1, ended="failed"), ran(), ran(took=())]
    writers, row, _, changes = run({TEST: REFUSED}, {TEST: REFUSED_TOO}, {TEST: REFUSED}, results=results)
    assert [list(round) for round in writers.rounds] == [["q"], ["q.return1"], ["q.return2"]]
    first, second = row["returns"]
    assert [hit["rule"] for hit in first["hits"]] == ["calls vars"] and first["tests"] == "they did not pass"
    both = writers.rounds[1]["q.return1"]
    assert "The screen refuses it:" in both and "Its tests" in both
    assert [hit["rule"] for hit in second["hits"]] == ["reaches environ"] and second["tests"] is None
    assert reviewer.screen(changes) == [f"{TEST}: calls vars"] and row["written_in"] == "q.return2"
    assert row["tests"]["wired"] is False


def test_a_return_that_leaves_no_change_keeps_the_one_before(run):
    writers, row, _, changes = run({TEST: REFUSED}, UNREACHED, REVERTED)
    assert len(writers.rounds) == 3 and "written_in" not in row
    first, second = row["returns"]
    assert "reached no model" in first["left"] and second["left"] == "the writer left no change"
    assert "lost" not in first and changes[TEST][1] == REFUSED and row["outcome"] == "wired_and_served"


def test_long_output_goes_back_from_its_end(tmp_path):
    log = tmp_path / "tests.log"
    said = f"....\n{write.op_doubles.SAID}c\n=== ERRORS ===\n" + "x" * write.OUTPUT_LIMIT + "\nlast line\n"
    log.write_text(said + f"{write.op_doubles.CASES_SAID}{{}}\n")
    out = write.output_of(log)
    assert out.startswith("[") and "characters before this are left out]" in out.splitlines()[0]
    assert out.endswith("last line") and write.op_doubles.CASES_SAID not in out
    assert len(out.split("\n", 1)[1]) == write.OUTPUT_LIMIT
    log.write_text("Segmentation fault\n")  # no heading: all of it
    assert write.output_of(log) == "Segmentation fault"


def test_the_card_planner_takes_no_change_whose_tests_did_not_reach_the_op():
    plan = write.HERE.parent / "card/plan.py"
    spec = importlib.util.spec_from_file_location("card_plan", plan)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    refused = ["no record that one of its tests passed with the op's double taking a call of its contract"]
    for tests in ({"exit": 0}, {"exit": 0, "wired": False}, {"exit": 0, "wired": "yes"}):
        assert module.question_faults({"tests": tests}, {}, {}) == refused
    assert module.question_faults({"tests": {"exit": 0, "wired": True}}, {}, {}) == []


def test_why_tests_are_not_enough():
    assert write.tests_fault(ran() | {"wired": True}, "c") is None
    assert write.tests_fault(ran(exit=None) | {"wired": True}, "c") == "they did not pass"
    held = ran() | {"wired": True, "doubles_unheld": ["t.py"]}
    assert write.tests_fault(held, "c").startswith("t.py stands something in")
    assert "an AKLR op" in write.tests_fault(ran() | {"wired": False}, None)


def test_a_widening_is_told_by_the_writer_whose_change_it_is(tmp_path):
    for name, why in (("q", "first"), ("q.return1", "again")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "report.json").write_text(json.dumps({"why_it_can_open": why}))
    row = {"id": "p", "written_with": "q", "written_in": "q.return1"}
    assert write.widening(tmp_path, row, {"widened": [{"n": 2}]})["writer_says"] == "again"
    del row["written_in"]
    assert write.widening(tmp_path, row, {"widened": [{"n": 2}]})["writer_says"] == "first"
