"""A request is delegated once, Shepherd is woken once for each attempt that needs it, and people control their runs."""

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from common.delegations import BOT, Delegations, Refused


class GitHub:
    """Answers from what a test put in it and keeps what was sent."""

    def __init__(self, *runs, state="open"):
        self.runs = runs
        self.state = state
        self.artifacts = {run["id"]: ["plan", "goals-open-1"] for run in runs}
        self.comments = []
        self.sent = []
        self.files = {}

    def download(self, run_id, pattern, directory):
        for name, text in self.files[run_id].items():
            path = Path(directory, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def get(self, path):
        return {"state": self.state}

    def list(self, path, key=None):
        if key == "workflow_runs":
            return [
                run
                for run in self.runs
                if ("shepherd.lock.yml" in path) == ("shepherd.lock.yml" in run["path"])
            ]
        if path.startswith("actions/runs/"):
            return [{"name": name} for name in self.artifacts[int(path.split("/")[2])]]
        if path.endswith("/reactions"):
            applied = next(c["applied"] for c in self.comments if c["id"] == int(path.split("/")[2]))
            return [{"user": {"login": BOT if applied else "ann"}, "content": "+1"}]
        return self.comments

    def send(self, method, path, body):
        self.sent.append((path, body))

    def say(self, id, body, applied=True):
        self.comments.append(
            {"id": id, "body": body, "applied": applied, "created_at": "a", "updated_at": "a"}
        )
        return self.comments[-1]


def run(
    id,
    request="comment-7",
    title=None,
    workflow="example.yml",
    status="completed",
    conclusion="success",
    by="Bot",
):
    return {
        "id": id,
        "run_attempt": 1,
        "display_title": title or f"Example #42 ({request})",
        "path": f".github/workflows/{workflow}",
        "status": status,
        "conclusion": conclusion if status == "completed" else None,
        "actor": {"type": by},
        "created_at": "2026-12-01T00:00:00Z",
        "run_started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def woken(id, attempt):
    return run(id, title=f"Shepherd #42 (comment-7) resumes {attempt}", workflow="shepherd.lock.yml")


def test_a_request_is_delegated_once_and_continues_only_its_latest_finished_run():
    delegations = Delegations(GitHub(run(10), run(11), run(20, "comment-8", status="in_progress")))
    assert delegations.admit("comment-9", 42, "", 99) == 4
    assert delegations.admit("comment-7", 42, "11", 99) == 2
    # The run that asks, and later ones, do not count.
    assert delegations.admit("comment-7", 42, "", 10) == 4
    for request, continues in [
        ("comment-7", ""),
        ("comment-7", "10"),
        ("comment-8", "20"),
        ("comment-9", "10"),
    ]:
        with pytest.raises(Refused):
            delegations.admit(request, 42, continues, 99)


def test_a_run_that_was_refused_delegated_nothing():
    github = GitHub(run(10), run(11, conclusion="failure"))
    github.artifacts[11] = ["refused-1"]
    assert Delegations(github).admit("comment-7", 42, "10", 99) == 3
    Delegations(github).wake()
    assert [body["inputs"]["resume_run"] for _, body in github.sent] == ["10"]


@pytest.mark.parametrize(
    "ended, state, wakes",
    [
        ({}, "open", True),
        ({"conclusion": "failure"}, "open", True),
        # A time limit cancels a run too. Shepherd then asks a person.
        ({"conclusion": "cancelled"}, "open", True),
        ({"status": "in_progress"}, "open", False),
        ({"by": "User"}, "open", False),
        ({}, "closed", False),
    ],
)
def test_a_run_that_left_a_goal_open_wakes_shepherd_with_the_same_request(ended, state, wakes):
    github = GitHub(run(10, **ended), state=state)
    assert Delegations(github).wake() == []
    inputs = {"issue": "42", "request": "comment-7", "resume_run": "10", "resume_attempt": "1"}
    dispatch = ("actions/workflows/shepherd.lock.yml/dispatches", {"ref": "main", "inputs": inputs})
    assert github.sent == ([dispatch] if wakes else [])


def test_no_wake_when_the_goals_are_met_or_a_person_cancelled_the_ended_run():
    github = GitHub(run(10))
    github.artifacts[10] = ["plan"]
    Delegations(github).wake()
    github.artifacts[10] = ["plan", "goals-open-1"]
    github.say(1, "/shepherd cancel 10")
    Delegations(github).wake()
    assert github.sent == []


def test_an_attempt_wakes_shepherd_once():
    github = GitHub(run(10, conclusion="failure"), woken(30, "10-1"), woken(31, "10-1"))
    Delegations(github).wake()
    assert github.sent == []
    Delegations(github).admit_wake("10", 30)
    with pytest.raises(Refused, match="already woken"):
        Delegations(github).admit_wake("10", 31)


RUNNING = {"status": "in_progress"}
STOPPED = {"conclusion": "cancelled"}


@pytest.mark.parametrize(
    "command, state, before, sent",
    [
        ("pause 10", RUNNING, None, "cancel"),
        ("cancel 10", RUNNING, None, "cancel"),
        ("resume 10", STOPPED, "pause", "rerun-failed-jobs"),
        ("retry 10", {"conclusion": "failure"}, None, "rerun-failed-jobs"),
        ("resume 10", STOPPED, "cancel", None),
        ("retry 10", STOPPED, "cancel", None),
        ("retry 10", STOPPED, "pause", None),
        ("resume 10", {"conclusion": "failure"}, None, None),
        ("retry 10", {}, None, None),
        ("retry 10", RUNNING, None, None),
        # The run ended with a goal open: a pause keeps Shepherd from continuing it, and a resume wakes it again.
        ("pause 10", {}, None, ""),
        ("resume 10", {}, "pause", "rerun"),
        ("pause 11", RUNNING, None, None),
        ("pause", RUNNING, None, None),
    ],
)
def test_a_control_applies_only_when_the_run_allows_it(command, state, before, sent):
    github = GitHub(run(10, **state))
    if before:
        github.say(1, f"/shepherd {before} 10")
    # A command that was not applied counts for nothing.
    github.say(2, "/shepherd cancel 10", applied=False)
    comment = github.say(3, f"/shepherd {command}", applied=False)
    if sent is not None:
        Delegations(github).control(comment, 42)
        applied = [f"actions/runs/10/{sent}"] if sent else []
        assert [path for path, _ in github.sent] == [*applied, "issues/comments/3/reactions"]
    else:
        with pytest.raises(Refused):
            Delegations(github).control(comment, 42)
        assert github.sent == []


def test_a_control_reaches_only_the_latest_run_of_its_own_thread():
    github = GitHub(run(10), run(11, **RUNNING))
    with pytest.raises(Refused, match="not a Worker run of this thread"):
        Delegations(github).control(github.say(1, "/shepherd cancel 11"), 43)
    with pytest.raises(Refused, match="continued by run 11"):
        Delegations(github).control(github.say(2, "/shepherd cancel 10"), 42)


def test_a_run_whose_planning_failed_is_a_delegation_that_wakes_shepherd():
    github = GitHub(run(10), run(11, conclusion="failure"), woken(30, "10-1"))
    github.artifacts[11] = []
    Delegations(github).wake()
    assert [body["inputs"]["resume_run"] for _, body in github.sent] == ["11"]


def test_a_request_stopped_while_shepherd_plans_is_not_continued():
    github = GitHub(run(10, conclusion="failure"))
    assert Delegations(github).admit("comment-7", 42, "10", 99) == 3
    github.say(1, "/shepherd cancel 10")
    with pytest.raises(Refused, match="stopped run 10"):
        Delegations(github).admit("comment-7", 42, "10", 99)
    for request, continues in [("comment-7", "10"), ("comment-9", "")]:
        with pytest.raises(Refused, match="#42 is closed"):
            Delegations(GitHub(run(10), state="closed")).admit(request, 42, continues, 99)


def test_only_a_person_continues_a_run_that_was_cancelled_without_a_command():
    github = GitHub(run(10, conclusion="cancelled"))
    delegations = Delegations(github)
    assert delegations.admit("comment-7", 42, "10", 99) == 0
    assert "time limit" in delegations.status(delegations.all[0])
    github.say(1, "/shepherd pause 10")
    assert delegations.status(delegations.all[0]) == "paused, can be resumed until 2026-12-31"


def test_a_run_resumed_after_weeks_still_wakes_shepherd():
    old = {**run(10), "created_at": "2026-01-01T00:00:00Z"}
    github = GitHub(old)
    Delegations(github).wake()
    assert len(github.sent) == 1
    github = GitHub({**old, "run_started_at": "2026-01-01T00:00:00Z"})
    Delegations(github).wake()
    assert github.sent == []


def test_a_run_that_met_its_goals_is_neither_paused_nor_rerun():
    github = GitHub(run(10))
    github.artifacts[10] = ["plan"]
    for id, action in enumerate(("pause", "retry"), 1):
        with pytest.raises(Refused):
            Delegations(github).control(github.say(id, f"/shepherd {action} 10", applied=False), 42)


def test_the_newest_checkpoint_of_each_target_survives_runs_without_results(tmp_path):
    github = GitHub(run(10), run(11), run(12, conclusion="failure"), run(13, status="in_progress"))
    github.artifacts.update({10: ["result-0", "result-1"], 11: ["result-0"], 12: ["plan"]})
    github.files = {
        10: {"result-0/checkpoints/a": "a-10", "result-1/checkpoints/b": "b-10", "result-1/b.json": "{}"},
        11: {"result-0/checkpoints/a": "a-11"},
    }
    Delegations(github).save_checkpoints("comment-7", 13, tmp_path / "checkpoints")
    assert {path.name: path.read_text() for path in (tmp_path / "checkpoints").iterdir()} == {
        "a": "a-11",
        "b": "b-10",
    }


def test_the_reason_of_a_refusal_is_shown():
    github = GitHub(run(10, conclusion="failure"))
    github.artifacts[10] = ["refused-1"]
    github.files = {10: {"refused-1/refused.txt": "#42 is closed"}}
    delegations = Delegations(github)
    assert delegations.status(delegations.all[0]) == "refused: `#42 is closed`"
