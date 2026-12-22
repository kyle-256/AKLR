"""Reads the snapshots of the results directory that progress_publisher.cjs and actions/run saved."""

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from common.github_repository import GitHubRepository
from common.worker_runs import WorkerRunHistory

# actions/run saves the `final` one when the script ended.
SNAPSHOT_NAME = re.compile(r"snapshot-(?P<group>\d+)-(?P<attempt>\d+)-(?P<version>\d+|final)")


class Snapshots:
    def __init__(self, repository):
        self.repository = repository

    def download_newest(self, run_id, directory):
        """Merge the newest snapshot of each of the run's groups into the directory."""
        for name in self.newest_names(run_id):
            self.download(run_id, name, directory)

    def newest_names(self, run_id):
        """The name of each group's newest snapshot. A group that was not rerun keeps that of an earlier attempt."""
        newest = {}
        for artifact in self.repository.list(f"actions/runs/{run_id}/artifacts?per_page=100", "artifacts"):
            name = SNAPSHOT_NAME.fullmatch(artifact["name"])
            if not name or artifact["expired"]:
                continue
            version = float("inf") if name["version"] == "final" else int(name["version"])
            candidate = (int(name["attempt"]), version, name[0])
            newest[name["group"]] = max(newest.get(name["group"], candidate), candidate)
        return [name for _, _, name in newest.values()]

    def download(self, run_id, name, directory):
        with tempfile.TemporaryDirectory() as downloaded:
            self.repository.download_artifact(run_id, name, downloaded)
            shutil.copytree(downloaded, directory, dirs_exist_ok=True)


def collect_checkpoints(snapshots, runs, directory):
    """Copy each target's newest checkpoint from the runs, given oldest first, into the directory."""
    directory.mkdir(exist_ok=True)
    for run in runs:
        with tempfile.TemporaryDirectory() as results:
            try:
                snapshots.download_newest(run.id, results)
            except subprocess.CalledProcessError as error:
                print(f"::warning::some checkpoints of run {run.id} are not used: {error.stderr}")
            checkpoints = Path(results, "checkpoints")
            if checkpoints.is_dir():
                shutil.copytree(checkpoints, directory, dirs_exist_ok=True)


def earlier_runs(history, request, issue, run_id):
    """The runs before `run_id` on the same issue, or of the same request when it has none."""
    return [
        run
        for run in history.runs
        if run.id < run_id and (run.issue == issue if issue else run.request == request)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("results", help="restore the current run's results into results/")
    checkpoints = commands.add_parser("checkpoints", help="collect those of earlier runs into checkpoints/")
    checkpoints.add_argument("--request", required=True)
    checkpoints.add_argument("--issue", default="")
    arguments = parser.parse_args()

    repository = GitHubRepository(os.environ["GITHUB_REPOSITORY"])
    snapshots = Snapshots(repository)
    run_id = int(os.environ["GITHUB_RUN_ID"])
    if arguments.command == "results":
        snapshots.download_newest(run_id, Path("results"))
    else:
        history = WorkerRunHistory(repository)
        runs = earlier_runs(history, arguments.request, int(arguments.issue or 0), run_id)
        collect_checkpoints(snapshots, runs, Path("checkpoints"))


if __name__ == "__main__":
    main()
