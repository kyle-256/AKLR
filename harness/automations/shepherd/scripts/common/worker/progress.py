"""Progress of a running Worker, one JSON line per event.

The lines go to the file named by SHEPHERD_PROGRESS, which actions/run sets and turns into snapshots. Without it, as
in a local run, reporting does nothing. The file only feeds the dashboard: results are kept by ResultRecorder.
"""

import json
import os
from datetime import datetime, timezone


class ProgressReporter:
    """Reports on the targets of one script. Processes of the same job may report to the same file."""

    def stage(self, target_id, name):
        """The target entered this stage, a short phrase such as `benchmarking`."""
        self._append({"target": target_id, "stage": name})

    def report(self, target_id, status):
        """The target ended with this status. ResultRecorder calls it."""
        self._append({"target": target_id, "status": status})

    def checkpoint(self, target_id, reference):
        """The target can be resumed from this artifact, branch or commit."""
        self._append({"target": target_id, "checkpoint": reference})

    def _append(self, event):
        path = os.environ.get("SHEPHERD_PROGRESS")
        if not path:
            return
        event["at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        # One short write in append mode, so that lines of concurrent processes do not mix.
        with open(path, "a") as log:
            log.write(json.dumps(event) + "\n")
