"""Prepare a Worker run in its plan job: the version it starts from, the image, and what earlier runs of its request left.

Everything the later jobs need goes to prepared/, so that they need no credentials.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.github import Repository
from common.progress.snapshots import download_results
from common.runs.worker_run import WorkerRuns
from common.scenario import PLAN_FILE, set_output
from inference.simulation import create_candidates
from inference.version import CANDIDATES, MEASURED, PREPARED, VERSION, Candidate
from inference.workload_cli import group_directory

HF_CACHE = "/mnt/hf_cache"
# The artifacts of a kernel run, by the directory that Candidate.file reads.
KERNEL_ARTIFACTS = {"kernels": "kernels", "measured": "measured-schemas"}


def request_runs(request):
    return WorkerRuns(Repository(os.environ["GITHUB_REPOSITORY"])).of_request(request).runs


def check_out_version(branch):
    """Check out the accumulated version, or main when the request has none yet. Returns its commit."""
    command = ["git", "rev-parse", "--quiet", "--verify", f"origin/{branch}"]
    commit = (
        subprocess.run(command, capture_output=True, text=True).stdout.strip() or os.environ["GITHUB_SHA"]
    )
    subprocess.run(["git", "worktree", "add", "--quiet", "--detach", VERSION, commit], check=True)
    return commit


def read_rounds(runs):
    """The records of the request's rounds. A round counts once its version was committed."""
    return [read_artifact(run, "round", "round.json") for run in runs if run.find_artifact("round")]


def read_artifact(run, name, file):
    directory = PREPARED / "artifacts" / str(run.id)
    run.repository.download_artifact(run.find_artifact(name), directory)
    return json.loads((directory / file).read_text())


def collect_candidates(runs, rounds, directory):
    """Every kernel that a run delivered and no round has decided on, with its files saved in the directory."""
    decided = [candidate for round in rounds for candidate in round["candidates"]]
    collected = []
    for run in runs:
        if not run.is_finished or not run.find_artifact("measured-schemas"):
            continue
        for kind, name in KERNEL_ARTIFACTS.items():
            if artifact := run.find_artifact(name):
                run.repository.download_artifact(artifact, directory / str(run.id) / kind)
        measured = directory / str(run.id) / "measured"
        paths = sorted(str(file.relative_to(measured)) for file in measured.rglob("*.json"))
        collected += [
            Candidate(run.id, path) for path in paths if {"run": run.id, "path": path} not in decided
        ]
    return collected


def find_beaten(schemas, others):
    """The candidates that dispatch would never choose: at every Point another kernel is at least as fast.

    `schemas` has the measured schema of each candidate, the oldest first, and `others` those of the version.
    """
    best = {}
    for owner, schema in [*((None, other) for other in others), *schemas.items()]:
        for point, speedup in read_speedups(schema).items():
            if speedup >= best.get(point, (0, None))[0]:
                best[point] = (speedup, owner)
    winners = [owner for _, owner in best.values()]
    return [candidate for candidate in schemas if candidate not in winners]


def read_speedups(schema):
    return {
        (
            schema["contract_id"],
            json.dumps([workload["axes"], workload.get("scalars")], sort_keys=True),
        ): workload["speedup"]
        for workload in schema["workloads"]
        if workload.get("speedup")
    }


def read_version_schemas(contracts):
    """The schemas of the version for the contracts, measured where it has measurements."""
    files = {path.relative_to(VERSION): path for path in VERSION.glob("aklr/plugins/**/impls/**/*.json")}
    measured = VERSION / MEASURED
    files |= {path.relative_to(measured): path for path in measured.rglob("*.json")}
    schemas = (json.loads(path.read_text()) for path in files.values())
    return [schema for schema in schemas if schema.get("contract_id") in contracts]


def prepare_round(target, runs, rounds):
    """The kernels of the next round, and those that are not worth a measurement."""
    if target.get("simulate") is not None:
        return create_candidates(target, int(os.environ["GITHUB_RUN_ID"])), []
    collected = collect_candidates(runs, rounds, CANDIDATES)
    if not rounds:
        # Only the measurements that the committed kernels lack belong to the baseline.
        return [candidate for candidate in collected if not candidate.file("kernels").is_file()], []
    collected = [candidate for candidate in collected if candidate.file("kernels").is_file()]
    schemas = {candidate: json.loads(candidate.file("measured").read_text()) for candidate in collected}
    contracts = {schema["contract_id"] for schema in schemas.values()}
    beaten = find_beaten(schemas, read_version_schemas(contracts))
    return [candidate for candidate in collected if candidate not in beaten], beaten


def read_last_diagnosis(runs):
    for run in reversed(runs):
        if run.find_artifact("round"):
            directory = PREPARED / "results" / str(run.id)
            download_results(run.repository, run.id, directory)
            file = directory / "diagnosis/hotspots.json"
            if file.is_file():
                return json.loads(file.read_text())
    return None


def prepare_benchmark(package, workload, commit):
    """Plan a benchmark of the version for the workload's model. Returns the plan of the group."""
    model, _, framework, _ = workload.split("/")
    directory = (PREPARED / package).resolve()
    options = ["--models", model, "--frameworks", framework, "--commit", commit, "--force"]
    for command in (
        ["plan", *options, "--gpu-runner", "aklr-safe", "--out", directory],
        ["inspect-images", "--plan", directory],
    ):
        subprocess.run([sys.executable, "-m", package, *command], cwd=VERSION / "benchmarks", check=True)
    return json.loads((directory / group_directory(workload) / "plan.json").read_text())


def main():
    target = json.loads(PLAN_FILE.read_text())["targets"][0]
    request = os.environ["SHEPHERD_REQUEST"]
    PREPARED.mkdir()
    commit = check_out_version(f"shepherd/inference-{request}")
    runs = request_runs(request)
    rounds = read_rounds(runs)
    state = {"round": len(rounds) + 1, "version": commit, "rounds": rounds, "candidates": [], "beaten": []}
    if target.get("mode") == "round":
        candidates, beaten = prepare_round(target, runs, rounds)
        state["candidates"], state["beaten"] = (
            [vars(kernel) for kernel in kernels] for kernels in (candidates, beaten)
        )
        state["diagnosis"] = read_last_diagnosis(runs)
    (PREPARED / "state.json").write_text(json.dumps(state, indent=2))
    set_output("version", commit)
    if target["simulate"] is not None:
        set_output("runner", "ubuntu-latest")
        # An empty container runs the job on the machine itself.
        set_output("container", "")
        return
    plan = prepare_benchmark("e2e_perf", target["workload"], commit)
    group = PREPARED / "e2e_perf" / group_directory(target["workload"])
    shutil.copy(group / "execution.json", PREPARED)
    environment = {"FRAMEWORK": plan["framework"]["id"], "AITER": plan["recipe"].get("aiter", "image")}
    (PREPARED / "install.env").write_text("".join(f"{name}={value}\n" for name, value in environment.items()))
    if target.get("mode") == "acceptance":
        prepare_benchmark("accuracy", target["workload"], commit)
    set_output("runner", "aklr-gpu-mi355x")
    set_output("container", {"image": plan["image"]["run"], "volumes": [f"{HF_CACHE}:{HF_CACHE}:ro"]})


if __name__ == "__main__":
    main()
