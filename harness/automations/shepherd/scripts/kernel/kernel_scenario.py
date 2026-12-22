"""The kernel scenario: its targets, how they share GPU nodes, and its report. A test worker stands in for each job."""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.contract import Outcome, Target, planned, require
from common.scenario import Scenario

NODE_DEVICES = 8
TEST_OUTCOMES = (*(outcome.value for outcome in Outcome), "unmet")


@dataclass(frozen=True, kw_only=True)
class KernelTarget(Target):
    # The GPUs the target uses on one node.
    ranks: int = 1
    # How the test worker ends the target.
    outcome: str = "success"
    # The node's device indexes it is given.
    devices: list | None = planned(None)

    def check(self):
        super().check()
        require(
            type(self.ranks) is int and 1 <= self.ranks <= NODE_DEVICES,
            f"target {self.id} ranks must be an integer from 1 to {NODE_DEVICES}: {self.ranks!r}",
        )
        require(
            self.outcome in TEST_OUTCOMES,
            f"target {self.id} outcome must be one of {TEST_OUTCOMES}: {self.outcome!r}",
        )


class KernelScenario(Scenario):
    title = "Kernel campaign report (simulation)"
    workflow = "kernel-campaign"
    notice = (
        "Simulation only: a test worker stood in for each kernel job on a real GPU runner. "
        "No kernel was validated."
    )
    target_type = KernelTarget

    def arrange(self, targets):
        """Fill one node after the other, in the order of the targets."""
        arranged = []
        group = used_devices = 0
        for target in targets:
            if used_devices + target.ranks > NODE_DEVICES:
                group += 1
                used_devices = 0
            devices = list(range(used_devices, used_devices + target.ranks))
            arranged.append(replace(target, group=group, devices=devices))
            used_devices += target.ranks
        return arranged

    def columns(self, target, result):
        return {"Ranks": target.ranks, "Devices": ",".join(map(str, target.devices))}


if __name__ == "__main__":
    KernelScenario().main()
