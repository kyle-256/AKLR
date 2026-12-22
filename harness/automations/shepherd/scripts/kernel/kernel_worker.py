import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import contract
from progress import ProgressReporter

NODE_DEVICES = 8
PLAN_TARGET_KEYS = {"id", "ranks", "outcome"}
PLAN_TARGET_DEFAULTS = {"ranks": 1, "outcome": "success"}
GROUP_TARGET_KEYS = {"id", "ranks", "outcome", "devices"}
INTERRUPTED_EXIT = 75
STOPPED_EXIT = 76
UNMET_EXIT = 77
# How each exit code ends a target: its outcome and, for a success, whether it met its goal.
EXIT_RESULTS = {
    0: ("success", True),
    INTERRUPTED_EXIT: ("interrupted", None),
    STOPPED_EXIT: ("stopped", None),
    UNMET_EXIT: ("success", False),
}
PLANNED_OUTCOMES = (*contract.OUTCOMES, "unmet")
DEVICE_ARCHITECTURE = "gfx950"
TARGET_COMMAND = [sys.executable, str(Path(__file__).resolve()), "target"]


def checked_targets(targets, keys, defaults):
    checked = contract.checked_targets(targets, keys, defaults)
    for target in checked:
        ranks = target["ranks"]
        if type(ranks) is not int or not 1 <= ranks <= NODE_DEVICES:
            raise ValueError(
                f"target {target['id']} ranks must be an integer from 1 to {NODE_DEVICES}: {ranks!r}"
            )
        if target["outcome"] not in PLANNED_OUTCOMES:
            raise ValueError(
                f"target {target['id']} outcome must be one of {PLANNED_OUTCOMES}: {target['outcome']!r}"
            )
    return checked


def split_into_groups(targets):
    groups = [[]]
    used_devices = 0
    for target in targets:
        if used_devices + target["ranks"] > NODE_DEVICES:
            groups.append([])
            used_devices = 0
        devices = list(range(used_devices, used_devices + target["ranks"]))
        groups[-1].append(dict(target, devices=devices))
        used_devices += target["ranks"]
    return groups


def plan():
    targets = checked_targets(contract.load_json_env("TARGETS"), PLAN_TARGET_KEYS, PLAN_TARGET_DEFAULTS)
    groups = split_into_groups(targets)
    contract.save_plan([dict(target, group=index) for index, group in enumerate(groups) for target in group])
    matrix = {"include": [{"group": index, "targets": group} for index, group in enumerate(groups)]}
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"matrix={json.dumps(matrix, separators=(',', ':'))}\n")
    return 0


def check_devices(targets):
    used_devices = set()
    for target in targets:
        devices = target["devices"]
        if (
            not isinstance(devices, list)
            or len(devices) != target["ranks"]
            or any(type(device) is not int or not 0 <= device < NODE_DEVICES for device in devices)
        ):
            raise ValueError(
                f"target {target['id']} devices must be {target['ranks']} node device indexes: {devices!r}"
            )
        group = target.get("group", 0)
        for device in devices:
            if (group, device) in used_devices:
                raise ValueError(f"targets of a group must not share devices: {devices}")
            used_devices.add((group, device))


def run():
    targets = checked_targets(contract.load_json_env("GROUP_TARGETS"), GROUP_TARGET_KEYS, {})
    check_devices(targets)
    attempt = contract.current_attempt()
    rocr_devices = os.environ.get("ROCR_VISIBLE_DEVICES")
    if rocr_devices is not None and len(rocr_devices.split(",")) != NODE_DEVICES:
        raise ValueError(
            f"ROCR_VISIBLE_DEVICES must expose the node's {NODE_DEVICES} devices: {rocr_devices!r}"
        )
    for name in ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if name in os.environ:
            raise ValueError(f"{name} would conflict with the HIP_VISIBLE_DEVICES each target is given")
    finished = [target for target in targets if contract.finished_before(target, attempt)]
    for target in finished:
        print(
            f"{target['id']}: finished in an earlier attempt, its result stays in that attempt's artifact",
            flush=True,
        )
    targets = [target for target in targets if target not in finished]

    processes = [
        subprocess.Popen(
            [*TARGET_COMMAND, json.dumps(target)],
            env=dict(os.environ, HIP_VISIBLE_DEVICES=",".join(map(str, target["devices"]))),
        )
        for target in targets
    ]
    outcomes = []
    # Each result is saved as soon as its target ends, whatever the others still do.
    with ThreadPoolExecutor(contract.MAX_TARGETS) as pool:
        waiting = {pool.submit(process.wait): target for target, process in zip(targets, processes)}
        for ended in as_completed(waiting):
            target = waiting[ended]
            outcome, goal_met = EXIT_RESULTS.get(ended.result(), ("failure", None))
            contract.save_result(target, outcome, attempt, goal_met)
            print(f"{target['id']}: {outcome}", flush=True)
            outcomes.append(outcome)
    return 0 if set(outcomes) <= set(contract.FINISHED_OUTCOMES) else 1


def probe_devices(ranks):
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != ranks:
        raise RuntimeError(f"expected {ranks} visible GPUs, torch sees {torch.cuda.device_count()}")
    for index in range(ranks):
        architecture = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]
        if architecture != DEVICE_ARCHITECTURE:
            raise RuntimeError(f"GPU {index} is {architecture}, expected {DEVICE_ARCHITECTURE}")
        device = f"cuda:{index}"
        total = torch.ones(64, device=device).sum().item()
        torch.cuda.synchronize(device)
        if total != 64:
            raise RuntimeError(f"GPU {index} summed 64 ones to {total}")


def worker_exit_code(outcome, attempt):
    if outcome == "success" or (outcome == "interrupted" and attempt >= 2):
        return 0
    return {
        "failure": 1,
        "interrupted": INTERRUPTED_EXIT,
        "stopped": STOPPED_EXIT,
        "unmet": UNMET_EXIT,
    }[outcome]


def target(raw_target):
    [checked] = checked_targets([json.loads(raw_target)], GROUP_TARGET_KEYS, {})
    progress = ProgressReporter()
    progress.stage(checked["id"], "preparing the GPUs")
    try:
        probe_devices(checked["ranks"])
    except RuntimeError as error:
        print(f"{checked['id']}: device probe failed: {error}", flush=True)
        return 1
    progress.stage(checked["id"], "GPUs ready")
    return worker_exit_code(checked["outcome"], int(os.environ["GITHUB_RUN_ATTEMPT"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plan and run the kernel campaign's test targets.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="check the dispatch inputs, write plan.json and the group matrix")
    commands.add_parser("run", help="run a group's targets at once and write results/<id>.json")
    target_parser = commands.add_parser("target", help="probe one target's GPUs and run its test worker")
    target_parser.add_argument("target", help="the target as JSON")
    arguments = parser.parse_args(argv)
    if arguments.command == "target":
        return target(arguments.target)
    return {"plan": plan, "run": run}[arguments.command]()


if __name__ == "__main__":
    raise SystemExit(main())
