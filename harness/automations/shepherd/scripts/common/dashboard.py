"""One comment per issue or pull request that shows its Worker runs.

Every refresh draws the whole comment from GitHub's runs and their snapshots, without a model, so a lost or repeated
notification does no harm.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

from common.github_repository import DownloadError, GitHubRepository
from common.markdown import as_code, table_lines
from common.run_controls import BOT, RunControls
from common.snapshots import Snapshots
from common.worker_run_history import WorkerRunHistory

MARKER = "<!-- aklr-shepherd-dashboard -->"
MAX_RUNS = 10


class Dashboard:
    def __init__(self, repository, history, controls, snapshots):
        self.repository = repository
        self.history = history
        self.controls = controls
        self.snapshots = snapshots

    def refresh(self, issue):
        runs = [run for run in self.history.runs if run.issue == issue][-MAX_RUNS:]
        sections = [self._section(run) for run in reversed(runs)]
        body = "\n\n".join([MARKER, "### Shepherd", *sections])
        comment = self._find_comment(issue)
        if comment:
            self.repository.send("PATCH", f"issues/comments/{comment['id']}", {"body": body})
        else:
            self.repository.send("POST", f"issues/{issue}/comments", {"body": body})

    def _find_comment(self, issue):
        for comment in self.repository.list(f"issues/{issue}/comments?per_page=100"):
            if comment["user"]["login"] == BOT and comment["body"].startswith(MARKER):
                return comment
        return None

    def _section(self, run):
        url = f"https://github.com/{self.repository.name}/actions/runs/{run.id}"
        lines = [f"**[Run {run.id}]({url})**, attempt {run.attempt}: {self._status(run)}"]
        rows = [
            {
                "Target": as_code(target),
                "Now": as_code(facts.get("stage")),
                "Resume from": as_code(facts.get("checkpoint")),
                "Reported (UTC)": as_code(facts.get("at")),
            }
            for target, facts in sorted(self._progress(run).items())
        ]
        if rows:
            lines += ["", *table_lines(rows)]
        return "\n".join(lines)

    def _status(self, run):
        if not run.is_finished:
            return "running"
        if self.history.was_refused(run):
            return f"refused: {as_code(self.history.refusal_reason(run))}"
        if self.history.met_goals(run):
            return "every goal met"
        last_action = self.controls.last_action(run)
        if last_action == "pause":
            return f"paused, can be resumed until {run.rerun_deadline:%Y-%m-%d}"
        if last_action == "cancel":
            return "cancelled"
        if run.conclusion == "cancelled":
            return "cancelled by a time limit or on GitHub"
        return "goals open" if run.conclusion == "success" else "failed"

    def _progress(self, run):
        """What each target last reported, by target."""
        targets = {}
        for snapshot in self.snapshots.newest(run.id):
            for event in self._read_events(run, snapshot):
                targets.setdefault(event["target"], {}).update(event)
        return targets

    def _read_events(self, run, snapshot):
        """The snapshot's progress events. A missing or damaged part hides only itself."""
        with tempfile.TemporaryDirectory() as directory:
            try:
                self.repository.download_artifact(snapshot, directory)
                lines = Path(directory, "progress.jsonl").read_text(errors="replace").splitlines()
            except (DownloadError, FileNotFoundError) as error:
                print(f"::warning::A snapshot of run {run.id} cannot be read: {error}")
                return []
        events = [parse_event(line) for line in lines]
        return [event for event in events if event]


def parse_event(line):
    """The event of a progress line, or None when any script wrote something else there."""
    try:
        event = json.loads(line)
    except ValueError:
        return None
    is_event = isinstance(event, dict) and isinstance(event.get("target"), str)
    return event if is_event else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True, type=int)
    arguments = parser.parse_args()
    repository = GitHubRepository(os.environ["GITHUB_REPOSITORY"])
    history = WorkerRunHistory(repository)
    dashboard = Dashboard(repository, history, RunControls(repository, history), Snapshots(repository))
    dashboard.refresh(arguments.issue)


if __name__ == "__main__":
    main()
