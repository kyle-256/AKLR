"""A change that the screen before the review would refuse goes back to its writer with the findings alone, twice at
most (patch/write.py). The tree, its export and every patch are real; the writers, the sandbox and the check without a
card are stand-ins."""

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.flow import reviewer  # noqa: E402
from discover.patch import write  # noqa: E402

PLUGIN = "aklr/plugins/sglang/x.py"
TEST = "tests/plugins/sglang/test_x_route.py"
CHANGED = "X = 2\n"
CLEAN = "def test_x():\n    assert True\n"
REFUSED = "def test_x():\n    assert vars(object)\n"
REFUSED_TOO = "def test_x(o):\n    assert o.environ\n"
UNREACHED, REVERTED = "unreached", "reverted"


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
    monkeypatch.setattr(write, "tests_of", lambda *a: {"exit": 0})
    taken = {"applied": True, "verdict": "taken", "wiring": "taken", "numbers": {"status": "match"}}
    monkeypatch.setattr(write, "checked_change", lambda *a: taken | {"kernel_state": ["served"]})

    def run(*turns):
        writers = Writers(turns)
        monkeypatch.setattr(write.agents, "run_agents", writers)
        given = ["--repo", str(repo), "--base", base, "--engine-source", str(tmp_path), "--image", "i"]
        out = tmp_path / "out"
        write.main([*given, "--targets", str(targets), "--out", str(out)])
        row = json.loads((out / "rows.json").read_text())["rows"][0]
        return writers, row, out, reviewer.before_and_after(str(repo), base, out / "q/plugin.patch")

    return run


def test_a_change_the_screen_takes_goes_back_to_nobody(run):
    writers, row, _, changes = run({PLUGIN: CHANGED, TEST: CLEAN})
    assert len(writers.rounds) == 1 and reviewer.screen(changes) == []
    assert "screen_returns" not in row and "written_in" not in row
    assert reviewer.rules() in writers.rounds[0]["q"]


def test_a_refused_change_goes_back_with_the_findings_alone(run):
    writers, row, out, changes = run({PLUGIN: CHANGED, TEST: REFUSED}, {TEST: CLEAN})
    first, again = writers.rounds[0]["q"], writers.rounds[1]["q.return1"]
    found = [{"file": TEST, "lines": [2], "rule": "calls vars"}]
    assert again == first + write.returned(found) and f"- {TEST}, line(s) 2: calls vars\n" in again
    assert writers.found == ["M", PLUGIN, "??", TEST]  # the writer has its change, not committed
    [back] = row["screen_returns"]
    assert back["hits"] == found and "left" not in back and back["agent"]["reported"]
    assert reviewer.screen(changes) == [] and changes[PLUGIN][1] == CHANGED
    assert row["written_in"] == "q.return1" and row["agent"]["reported"]
    assert json.loads((out / row["written_in"] / "report.json").read_text())["round"] == 2


def test_a_change_goes_back_twice_at_most_and_the_last_stays_to_be_refused(run):
    writers, row, _, changes = run({TEST: REFUSED}, {TEST: REFUSED_TOO}, {TEST: REFUSED})
    assert [list(round) for round in writers.rounds] == [["q"], ["q.return1"], ["q.return2"]]
    assert [[hit["rule"] for hit in back["hits"]] for back in row["screen_returns"]] == [
        ["calls vars"],
        ["reaches environ"],
    ]
    assert reviewer.screen(changes) == [f"{TEST}: calls vars"] and row["written_in"] == "q.return2"
    assert write.SCREEN_RETURNS == 2


def test_a_return_that_leaves_no_change_keeps_the_one_before(run):
    writers, row, _, changes = run({TEST: REFUSED}, UNREACHED, REVERTED)
    assert len(writers.rounds) == 3 and "written_in" not in row
    first, second = row["screen_returns"]
    assert "reached no model" in first["left"] and second["left"] == "the writer left no change"
    assert changes[TEST][1] == REFUSED and row["outcome"] == "wired_and_served"


def test_a_widening_is_told_by_the_writer_whose_change_it_is(tmp_path):
    for name, why in (("q", "first"), ("q.return1", "again")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "report.json").write_text(json.dumps({"why_it_can_open": why}))
    row = {"id": "p", "written_with": "q", "written_in": "q.return1"}
    assert write.widening(tmp_path, row, {"widened": [{"n": 2}]})["writer_says"] == "again"
    del row["written_in"]
    assert write.widening(tmp_path, row, {"widened": [{"n": 2}]})["writer_says"] == "first"
