"""The comment that shows a thread's Worker runs, on a GitHub kept in memory."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from common.dashboard import BOT, MARKER, Dashboard
from common.delegations import Delegations


class GitHub:
    repository = "o/r"

    def __init__(self):
        self.comments = [{"id": 1, "user": {"login": "someone"}, "body": MARKER}]
        self.runs = []
        self.artifacts = {}

    def add_run(self, id, issue=42, attempt=1, conclusion=None, artifacts=()):
        self.artifacts[id] = [{"name": name, "expired": name.endswith("-99")} for name in artifacts]
        self.runs.append(
            {
                "id": id,
                "run_attempt": attempt,
                "display_title": f"Example #{issue} (comment-{id})",
                "status": "completed" if conclusion else "in_progress",
                "conclusion": conclusion,
                "actor": {"type": "Bot"},
                "created_at": "2026-12-01T00:00:00Z",
                "run_started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    def list(self, path, key=None):
        if key == "workflow_runs":
            return [] if "shepherd.lock.yml" in path else self.runs
        return self.artifacts[int(path.split("/")[2])] if key == "artifacts" else self.comments

    def send(self, method, path, body):
        if method == "POST":
            self.comments.append({"id": 2, "user": {"login": BOT}, **body})
        else:
            assert path == "issues/comments/2"
            self.comments[1].update(body)


def event(**facts):
    return json.dumps({"at": "2026-12-22 01:02:03", **facts}) + "\n"


@pytest.fixture
def draw(monkeypatch):
    files = {
        "progress-2-0-10": event(target="a", stage="benchmarking")
        + event(target="a", checkpoint="https://example.com/" + "x" * 100),
        "progress-2-1-1": event(target="b", stage="准备 x` | [link](https://evil)\n@someone"),
        "progress-2-3-1": "not json\n",
    }
    monkeypatch.setattr(Dashboard, "_download", lambda self, run, name: files[name])

    def draw(github):
        Dashboard(github, Delegations(github)).refresh(42)
        return github.comments[1]["body"]

    return draw


def test_the_latest_progress_of_the_current_attempt_is_shown(draw):
    github = GitHub()
    progress = [f"progress-{part}" for part in ("1-0-9", "2-0-9", "2-0-10", "2-1-1", "2-2-99", "2-3-1")]
    github.add_run(7, attempt=2, artifacts=["plan", *progress])
    body = draw(github)
    assert "attempt 2: running" in body
    assert f"| `a` | `benchmarking` | `https://example.com/{'x' * 100}` | `2026-12-22 01:02:03` |" in body
    assert "| `b` | `准备 x' / [link](https://evil) @someone` | - |" in body


def test_every_refresh_draws_all_runs_of_the_thread_in_one_comment(draw):
    github = GitHub()
    github.add_run(7, conclusion="success", artifacts=["plan", "goals-open-1"])
    github.add_run(8, conclusion="success", artifacts=["plan"])
    github.add_run(9, conclusion="cancelled")
    github.add_run(10, conclusion="failure")
    github.add_run(11, issue=43)
    assert draw(github) == draw(github)
    body = github.comments[1]["body"]
    assert len(github.comments) == 2 and "Run 11" not in body
    states = [line.split(": ")[1] for line in body.splitlines() if line.startswith("**[Run")]
    assert states == ["failed", "cancelled by a time limit or on GitHub", "every goal met", "goals open"]
