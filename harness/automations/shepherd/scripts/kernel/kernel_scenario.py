"""The kernel scenario: its targets, how they share GPU nodes, and its report. A test worker stands in for each job."""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.worker import ContractError, Outcome, Scenario, Target, planned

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
        if type(self.ranks) is not int or not 1 <= self.ranks <= NODE_DEVICES:
            raise ContractError(
                f"target {self.id} ranks must be an integer from 1 to {NODE_DEVICES}: {self.ranks!r}"
            )
        if self.outcome not in TEST_OUTCOMES:
            raise ContractError(f"target {self.id} outcome must be one of {TEST_OUTCOMES}: {self.outcome!r}")


class KernelScenario(Scenario):
    name = "kernel"
    report_title = "Kernel campaign report (simulation)"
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

    def check(self, targets):
        super().check(targets)
        used_devices = set()
        for target in targets:
            devices = target.devices
            if (
                not isinstance(devices, list)
                or len(devices) != target.ranks
                or any(type(device) is not int or not 0 <= device < NODE_DEVICES for device in devices)
            ):
                raise ContractError(
                    f"target {target.id} devices must be {target.ranks} node device indexes: {devices!r}"
                )
            for device in devices:
                if (target.group, device) in used_devices:
                    raise ContractError(f"targets of a group must not share devices: {devices}")
                used_devices.add((target.group, device))

    def columns(self, target, result):
        return {"Ranks": target.ranks, "Devices": ",".join(map(str, target.devices))}


if __name__ == "__main__":
    sys.exit(KernelScenario().main())
