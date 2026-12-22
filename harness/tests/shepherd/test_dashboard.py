"""What people see and what later runs read of a Worker's snapshots, on a repository kept in memory."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from common.dashboard import MARKER, Dashboard
from common.run_controls import BOT, RunControls
from common.snapshots import Snapshots, collect_checkpoints, earlier_runs
from common.worker_runs import WorkerRunHistory


class Repository:
    name = "o/r"

    def __init__(self):
        self.comments = [comment(1, MARKER)]
        self.runs = []
        # The files of each artifact, by run and artifact name.
        self.artifacts = {}

    def add_run(self, id, issue=42, attempt=1, conclusion=None, artifacts=None):
        self.artifacts[id] = artifacts or {}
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
        if key == "artifacts":
            names = self.artifacts[int(path.split("/")[2])]
            return [{"name": name, "expired": files is None} for name, files in names.items()]
        if path.endswith("/reactions"):
            return [{"user": {"login": BOT}, "content": "+1"}]
        return self.comments

    def send(self, method, path, body):
        if method == "POST":
            self.comments.append(comment(2, body["body"], BOT))
        else:
            assert path == "issues/comments/2"
            self.comments[1].update(body)

    def download_artifact(self, run_id, name, directory):
        for file, text in self.artifacts[run_id][name].items():
            path = Path(directory, file)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def draw(self):
        history = WorkerRunHistory(self)
        Dashboard(self, history, RunControls(self, history), Snapshots(self)).refresh(42)
        return self.comments[1]["body"]


def comment(id, body, author="someone"):
    return {"id": id, "user": {"login": author}, "body": body, "created_at": "a", "updated_at": "a"}


def progress(target, **facts):
    return {"progress.jsonl": json.dumps({"target": target, "at": "2026-12-22 01:02:03", **facts}) + "\n"}


def test_each_group_shows_its_newest_snapshot_of_any_attempt():
    repository = Repository()
    a, b = progress("a", stage="benchmarking", checkpoint="c" * 100), progress("b", stage="tuning")
    b["progress.jsonl"] = f'not json\n["b"]\n{b["progress.jsonl"]}'
    artifacts = {
        "plan": {},
        "snapshot-0-1-final": progress("a", stage="old"),
        "snapshot-0-2-9": progress("a", stage="old"),
        "snapshot-0-2-10": a,
        # Its job was not rerun.
        "snapshot-1-1-3": progress("b", stage="old"),
        "snapshot-1-1-final": b,
        "snapshot-2-2-1": None,
        "snapshot-3-2-1": {},
    }
    repository.add_run(7, attempt=2, artifacts=artifacts)
    body = repository.draw()
    assert "attempt 2: running" in body and "old" not in body
    assert f"| `a` | `benchmarking` | `{'c' * 100}` | `2026-12-22 01:02:03` |" in body
    assert "| `b` | `tuning` | - |" in body


def test_what_a_script_wrote_cannot_mention_link_or_break_the_table():
    repository = Repository()
    files = progress("b", stage="准备 x` | [link](https://evil)\n@someone")
    repository.add_run(7, artifacts={"snapshot-0-1-1": files})
    assert "| `b` | `准备 x' / [link](https://evil) @someone` | - |" in repository.draw()


def test_every_refresh_draws_all_runs_of_the_thread_in_one_comment():
    repository = Repository()
    repository.add_run(7, conclusion="success", artifacts={"goals-open-1": {}})
    repository.add_run(8, conclusion="success")
    repository.add_run(9, conclusion="cancelled")
    repository.add_run(10, conclusion="failure", artifacts={"refused-1": {"refused.txt": "#42 is closed"}})
    repository.add_run(11, conclusion="failure")
    repository.add_run(12, issue=43)
    assert repository.draw() == repository.draw()
    body = repository.comments[1]["body"]
    assert len(repository.comments) == 2 and "Run 12" not in body
    states = [line.split(": ", 1)[1] for line in body.splitlines() if line.startswith("**[Run")]
    assert states == [
        "failed",
        "refused: `#42 is closed`",
        "cancelled by a time limit or on GitHub",
        "every goal met",
        "goals open",
    ]


@pytest.mark.parametrize("conclusion", ["cancelled", "success", "failure"])
def test_a_paused_run_is_shown_as_paused_however_it_ended(conclusion):
    repository = Repository()
    repository.add_run(7, conclusion=conclusion, artifacts={"goals-open-1": {}})
    repository.draw()
    repository.comments.append(comment(3, "/shepherd pause 7"))
    assert "attempt 1: paused, can be resumed until 2026-12-31" in repository.draw()


def test_a_new_request_finds_the_newest_checkpoints_of_its_thread(tmp_path):
    repository = Repository()
    first = {
        "snapshot-0-1-1": {"checkpoints/a": "a-7"},
        "snapshot-1-1-1": {"checkpoints/b": "b-7", "b.json": "{}"},
    }
    repository.add_run(7, conclusion="failure", artifacts=first)
    repository.add_run(8, conclusion="failure", artifacts={"snapshot-0-1-final": {"checkpoints/a": "a-8"}})
    repository.add_run(9, conclusion="failure")
    repository.add_run(10, issue=43, artifacts={"snapshot-0-1-1": {"checkpoints/a": "other"}})
    runs = earlier_runs(WorkerRunHistory(repository), "comment-11", 42, 11)
    assert [run.id for run in runs] == [7, 8, 9]
    collect_checkpoints(Snapshots(repository), runs, tmp_path / "checkpoints")
    found = {path.name: path.read_text() for path in (tmp_path / "checkpoints").iterdir()}
    assert found == {"a": "a-8", "b": "b-7"}


def test_a_request_without_an_issue_uses_only_its_own_runs():
    repository = Repository()
    repository.add_run(7, issue=0)
    repository.add_run(8, issue=0)
    assert [run.id for run in earlier_runs(WorkerRunHistory(repository), "comment-8", 0, 11)] == [8]
