"""Reads the snapshots of the results directory that progress_publisher.cjs and actions/run saved."""

import argparse
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from common.github_repository import GitHubRepository
from common.worker_run_history import WorkerRunHistory

# actions/run saves the `final` one when the script ended.
SNAPSHOT_NAME = re.compile(r"snapshot-(?P<group>\d+)-(?P<attempt>\d+)-(?P<version>\d+|final)")
DOWNLOAD_ERRORS = (subprocess.CalledProcessError, OSError, zipfile.BadZipFile)


class Snapshots:
    def __init__(self, repository):
        self.repository = repository

    def newest(self, run_id):
        """The artifact of each group's newest snapshot. A group that was not rerun keeps an earlier attempt's."""
        newest = {}
        for artifact in self.repository.list_artifacts(run_id):
            name = SNAPSHOT_NAME.fullmatch(artifact["name"])
            if not name or artifact["expired"]:
                continue
            version = float("inf") if name["version"] == "final" else int(name["version"])
            age = (int(name["attempt"]), version)
            if name["group"] not in newest or age > newest[name["group"]][0]:
                newest[name["group"]] = (age, artifact)
        return [artifact for _, artifact in newest.values()]

    def restore_results(self, run_id, directory):
        """Merge the results and checkpoints of all groups into the directory."""
        for artifact in self.newest(run_id):
            self._merge(artifact, directory)

    def collect_checkpoints(self, runs, directory):
        """Copy each target's newest checkpoint from the runs, given oldest first, into the directory."""
        directory.mkdir(exist_ok=True)
        for run in runs:
            for artifact, subdirectory in self._checkpoint_sources(run):
                try:
                    self._merge(artifact, directory, subdirectory)
                except DOWNLOAD_ERRORS as error:
                    print(f"::warning::{artifact['name']} of run {run.id} is not used: {error}")

    def _checkpoint_sources(self, run):
        """The artifacts that hold the run's checkpoints, each with the directory they are in.

        That is the one actions/finish merged, or else the snapshot of every group.
        """
        merged = f"checkpoints-{run.attempt}"
        for artifact in self.repository.list_artifacts(run.id):
            if artifact["name"] == merged and not artifact["expired"]:
                return [(artifact, ".")]
        return [(artifact, "checkpoints") for artifact in self.newest(run.id)]

    def _merge(self, artifact, directory, subdirectory="."):
        with tempfile.TemporaryDirectory() as downloaded:
            self.repository.download_artifact(artifact, downloaded)
            source = Path(downloaded, subdirectory)
            if source.is_dir():
                # Every group has a progress log of the same name.
                ignored = shutil.ignore_patterns("progress.jsonl")
                shutil.copytree(source, directory, ignore=ignored, dirs_exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    results = commands.add_parser("results", help="restore the results of a run")
    results.add_argument("--run", required=True)
    results.add_argument("--directory", required=True, type=Path)
    checkpoints = commands.add_parser("checkpoints", help="collect those of earlier runs into checkpoints/")
    checkpoints.add_argument("--request", required=True)
    checkpoints.add_argument("--issue", default="")
    arguments = parser.parse_args()

    repository = GitHubRepository(os.environ["GITHUB_REPOSITORY"])
    snapshots = Snapshots(repository)
    if arguments.command == "results":
        snapshots.restore_results(arguments.run, arguments.directory)
    else:
        history = WorkerRunHistory(repository)
        run_id = int(os.environ["GITHUB_RUN_ID"])
        runs = history.runs_before(run_id, arguments.request, int(arguments.issue or 0))
        snapshots.collect_checkpoints(runs, Path("checkpoints"))


if __name__ == "__main__":
    main()
