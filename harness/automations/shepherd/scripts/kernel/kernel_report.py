"""Report a simulated kernel campaign. contract.py checks the evidence and writes the report."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import contract
import kernel_worker


def check_targets(targets):
    kernel_worker.checked_targets(targets, kernel_worker.GROUP_TARGET_KEYS | {"group"}, {})
    kernel_worker.check_devices(targets)


SCENARIO = {
    "title": "Kernel campaign report (simulation)",
    "notice": "Simulation only: a test worker stood in for each kernel job on a real GPU runner. "
    "No kernel was validated.",
    "workflow": "kernel-campaign",
    "target_inputs": ("id", "ranks", "outcome"),
    "check_targets": check_targets,
    "columns": {
        "Ranks": lambda target, result: target["ranks"],
        "Devices": lambda target, result: ",".join(map(str, target["devices"])),
    },
}

if __name__ == "__main__":
    sys.exit(contract.report_main(SCENARIO))
