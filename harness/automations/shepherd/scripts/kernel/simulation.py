"""A test worker that exercises the orchestration: it probes the target's GPUs and ends as the target asks."""

import os
import subprocess
import sys

from common.progress.reporter import ProgressReporter
from common.scenario import Outcome, Result

PROBE = """
import sys, torch
ranks = int(sys.argv[1])
assert torch.cuda.device_count() == ranks, f"expected {ranks} GPUs, torch sees {torch.cuda.device_count()}"
for index in range(ranks):
    architecture = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]
    assert architecture == "gfx950", f"GPU {index} is {architecture}"
    assert torch.ones(64, device=f"cuda:{index}").sum().item() == 64, f"GPU {index} computes wrong sums"
"""


def simulate(target, devices):
    progress = ProgressReporter()
    progress.stage(target.id, "preparing the GPUs")
    env = {**os.environ, "HIP_VISIBLE_DEVICES": ",".join(map(str, devices))}
    subprocess.run([sys.executable, "-c", PROBE, str(target.ranks)], env=env, check=True)
    progress.stage(target.id, "GPUs ready")

    ending = target.simulate
    if ending == "interrupted" and int(os.environ["GITHUB_RUN_ATTEMPT"]) >= 2:
        ending = "success"
    details = {"devices": devices, "reason": f"simulated {ending}"}
    if ending in ("success", "unmet"):
        return Result(target=target, outcome=Outcome.SUCCESS, goal_met=ending == "success", details=details)
    return Result(target=target, outcome=Outcome(ending), details=details)
