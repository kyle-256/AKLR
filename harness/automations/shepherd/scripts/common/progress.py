"""Progress of a running Worker, one JSON line per event. Any script of the job may report:

    ProgressReporter().stage("gemm-a", "benchmarking")                    # Python
    python3 .../common/progress.py stage gemm-a benchmarking              # anything else

and continue where an earlier attempt or the run this one continues left a target:

    ProgressReporter().last_checkpoint("gemm-a")
    python3 .../common/progress.py last-checkpoint gemm-a

The lines go to the file named by SHEPHERD_PROGRESS. publish.cjs watches it, saves each change and has the dashboard
redrawn, so a script needs no credentials. Checkpoints are also kept with the results, in SHEPHERD_CHECKPOINTS, which
actions/run saves; those of earlier runs of the request are in SHEPHERD_EARLIER_CHECKPOINTS. Without the variables, as in a local run, reporting does nothing. Results are
kept by Scenario.record.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


class ProgressReporter:
    """Reports on the targets of one script. Processes of the same job may report to the same file."""

    def stage(self, target_id, name):
        """The target entered this stage, a short phrase such as `benchmarking`."""
        self._append({"target": target_id, "stage": name})

    def report(self, target_id, status):
        """The target ended with this status. Scenario.record calls it."""
        self._append({"target": target_id, "stage": status})

    def checkpoint(self, target_id, reference):
        """The target can be resumed from this artifact, branch or commit."""
        directory = os.environ.get("SHEPHERD_CHECKPOINTS")
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)
            Path(directory, target_id).write_text(reference)
        self._append({"target": target_id, "checkpoint": reference})

    def last_checkpoint(self, target_id):
        """What the target was last said to be resumable from, or None. The script checks that it can still be used."""
        for variable in ("SHEPHERD_CHECKPOINTS", "SHEPHERD_EARLIER_CHECKPOINTS"):
            directory = os.environ.get(variable)
            if directory and Path(directory, target_id).is_file():
                return Path(directory, target_id).read_text()
        return None

    def _append(self, event):
        path = os.environ.get("SHEPHERD_PROGRESS")
        if not path:
            return
        event["at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        # One short write in append mode, so that lines of concurrent processes do not mix.
        with open(path, "a") as log:
            log.write(json.dumps(event) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Report progress from a script that is not Python.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, value in (("stage", "the stage's name"), ("checkpoint", "what the target can be resumed from")):
        command = commands.add_parser(name)
        command.add_argument("target")
        command.add_argument("value", help=value)
    commands.add_parser("last-checkpoint", help="print it, or nothing").add_argument("target")
    arguments = parser.parse_args()
    reporter = ProgressReporter()
    if arguments.command == "last-checkpoint":
        print(reporter.last_checkpoint(arguments.target) or "", end="")
    else:
        getattr(reporter, arguments.command)(arguments.target, arguments.value)


if __name__ == "__main__":
    main()
