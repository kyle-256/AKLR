"""The comment that shows a thread's Worker runs, on a GitHub kept in memory."""

import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))
dashboard = importlib.import_module("common.dashboard")


class FakeGitHub:
    repository = "o/r"

    def __init__(self):
        self.comments = [{"id": 1, "user": {"login": "someone"}, "body": dashboard.MARKER}]
        self.artifacts = []
        self.jobs = []

    def list(self, path, key=None):
        if key == "jobs":
            return self.jobs.pop(0)
        return [{"name": name} for name in self.artifacts] if key == "artifacts" else self.comments

    def send(self, method, path, body):
        if method == "POST":
            self.comments.append({"id": 2, "user": {"login": dashboard.BOT}, **body})
        else:
            assert path == "issues/comments/2"
            self.comments[1].update(body)


@pytest.fixture
def github(monkeypatch):
    github = FakeGitHub()
    github.files = {}
    monkeypatch.setattr(dashboard.Dashboard, "_download", lambda self, name: github.files[name])
    return github


def event(**facts):
    return json.dumps({"at": "2026-12-22 01:02:03", **facts}) + "\n"


def test_runs_share_one_comment_and_each_redraws_its_own_section(github):
    github.artifacts = ["plan", "progress-1-0-9", "progress-2-0-9", "progress-2-0-10", "progress-2-1-1"]
    github.files = {
        "progress-2-0-10": event(target="a", stage="benchmarking") + event(target="a", checkpoint="round-3"),
        "progress-2-1-1": event(target="b", stage="x` | [link](https://evil)")
        + event(target="c", stage="ready"),
    }
    first = dashboard.Dashboard(github, "42", "7", "2")
    first.refresh("running")
    body = github.comments[1]["body"]
    assert "| a | `benchmarking` | `round-3` | 2026-12-22 01:02:03 |" in body
    assert "| c | `ready` | - |" in body and "evil" not in body

    github.artifacts = []
    dashboard.Dashboard(github, "42", "8", "1").refresh("running")
    first.refresh("every goal met")
    body = github.comments[1]["body"]
    assert len(github.comments) == 2
    assert body.index("Run 8") < body.index("Run 7")
    assert "attempt 2: every goal met" in body and "benchmarking" not in body


def test_it_follows_the_run_until_every_worker_ended(github):
    worker = {"name": "worker (0)", "status": "in_progress"}
    github.jobs = [[], [worker], [{**worker, "status": "completed"}, {"name": "finish", "status": "queued"}]]
    dashboard.Dashboard(github, "42", "7", "1").follow(interval=0)
    assert github.jobs == [] and "attempt 1: running" in github.comments[1]["body"]
