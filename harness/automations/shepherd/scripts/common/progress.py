"""Progress of a running Worker, one JSON line per event. Any script of the job may report:

    ProgressReporter().stage("gemm-a", "benchmarking")                    # Python
    python3 .../common/progress.py stage gemm-a benchmarking              # anything else

The lines go to the file named by SHEPHERD_PROGRESS. publish.cjs watches it, saves each change and has the dashboard
redrawn, so a script needs no credentials. Without the variable, as in a local run, reporting does nothing. Results are
kept by Scenario.record.
"""

import argparse
import json
import os
from datetime import datetime, timezone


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
        self._append({"target": target_id, "checkpoint": reference})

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
    parser.add_argument("event", choices=["stage", "checkpoint"])
    parser.add_argument("target")
    parser.add_argument("value", help="the stage's name, or what the target can be resumed from")
    arguments = parser.parse_args()
    getattr(ProgressReporter(), arguments.event)(arguments.target, arguments.value)


if __name__ == "__main__":
    main()
