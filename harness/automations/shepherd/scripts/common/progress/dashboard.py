"""One comment per issue or pull request that shows its Worker runs.

Every refresh draws the whole comment from GitHub's runs and their snapshots, without a model, so a lost or repeated
notification does no harm.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

from common.github import GitHubError, Repository, as_code, table_lines
from common.progress.snapshots import newest_snapshots
from common.runs.command import BOT, last_applied_action
from common.runs.worker_run import WorkerRuns

MARKER = "<!-- aklr-shepherd-dashboard -->"
MAX_RUNS = 10


class Dashboard:
    def __init__(self, repository, issue):
        self.repository = repository
        self.issue = issue

    def refresh(self):
        runs = [run for run in WorkerRuns(self.repository).all if run.issue == self.issue][-MAX_RUNS:]
        sections = [self._section(run) for run in reversed(runs)]
        body = "\n\n".join([MARKER, "### Shepherd", *sections])
        comment = self._find_comment()
        if comment:
            self.repository.send("PATCH", f"issues/comments/{comment['id']}", {"body": body})
        else:
            self.repository.send("POST", f"issues/{self.issue}/comments", {"body": body})

    def _find_comment(self):
        for comment in self.repository.list(f"issues/{self.issue}/comments?per_page=100"):
            if comment["user"]["login"] == BOT and comment["body"].startswith(MARKER):
                return comment
        return None

    def _section(self, run):
        url = f"https://github.com/{self.repository.name}/actions/runs/{run.id}"
        lines = [f"**[Run {run.id}]({url})**, attempt {run.attempt}: {describe_status(run)}"]
        rows = [
            {
                "Target": as_code(target),
                "Now": as_code(facts.get("stage")),
                "Resume from": as_code(facts.get("checkpoint")),
                "Reported (UTC)": as_code(facts.get("at")),
            }
            for target, facts in sorted(read_progress(run).items())
        ]
        if rows:
            lines += ["", *table_lines(rows)]
        return "\n".join(lines)


def describe_status(run):
    if not run.is_finished:
        return "running"
    if run.was_refused:
        return f"refused: {as_code(run.refusal_reason)}"
    if run.met_goals:
        return "every goal met"
    last_action = last_applied_action(run)
    if last_action == "pause":
        return f"paused, can be resumed until {run.rerun_deadline:%Y-%m-%d}"
    if last_action == "cancel":
        return "cancelled"
    if run.conclusion == "cancelled":
        return "cancelled by a time limit or on GitHub"
    return "goals open" if run.conclusion == "success" else "failed"


def read_progress(run):
    """What each target of the run last reported, by target. A missing or damaged part hides only itself."""
    targets = {}
    for snapshot in newest_snapshots(run.artifacts):
        with tempfile.TemporaryDirectory() as directory:
            try:
                run.repository.download_artifact(snapshot, directory)
                lines = Path(directory, "progress.jsonl").read_text(errors="replace").splitlines()
            except (GitHubError, FileNotFoundError) as error:
                print(f"::warning::A snapshot of run {run.id} cannot be read: {error}")
                continue
        for event in filter(None, map(parse_event, lines)):
            targets.setdefault(event["target"], {}).update(event)
    return targets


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
    Dashboard(Repository(os.environ["GITHUB_REPOSITORY"]), arguments.issue).refresh()


if __name__ == "__main__":
    main()
