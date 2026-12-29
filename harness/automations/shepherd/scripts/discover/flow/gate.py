"""What the card machine would refuse of a job only once it was had: each comparison it makes that needs no card, made
here, by the same functions, before a machine is asked for.

    the workload resolves here to the one the sample was taken of                      card/machine.py
    a measurement plan was sealed by these check programs, and holds the frozen files    supplement/measure.py
    it was sealed for the tree, the image and the AITER the machine will have            supplement/measure.py
    the server it starts is the sample's, and all ran one AITER                          card/plan.py
    a candidate with a change gets the one card question of its patch                    card/plan.py

What only the machine can ask (the AITER that is installed, the environment of a started server, the Baseline on the
card) is left to it.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from discover import run

CARD = Path(__file__).resolve().parents[1] / "card"
SECONDS = 900


def _read(path):
    return json.loads(Path(path).read_text())


def _said(done):
    return (done.stderr.strip() or done.stdout.strip())[-600:]


def resolved(tree, job, job_dir):
    """The workload as the machine will resolve it, by the same script."""
    from discover.card import machine

    named = (job.get("sample") or {}).get("registered")
    words = [sys.executable, "-B", "-c", machine.RESOLVE, job["workload"], str(job["concurrency"])]
    words += [str(job_dir / named)] if named else []
    env = run.quiet_environment() | {"PYTHONPATH": str(tree / "benchmarks")}
    done = subprocess.run(
        words, cwd=tree / "benchmarks", env=env, capture_output=True, text=True, timeout=SECONDS
    )
    line = next((one for one in done.stdout.splitlines() if one.startswith("RESOLVED ")), None)
    if done.returncode or line is None:
        raise ValueError(f"the workload cannot be resolved: {_said(done)}")
    return json.loads(line.removeprefix("RESOLVED "))


def _measuring(tree, job, job_dir, workload):
    """The faults of the measurement plans of the job."""
    from discover.card import plan as card_plan
    from discover.supplement import measure

    measuring = {item: files for item, files in job["candidates"].items() if "measure_plan" in files}
    if not measuring:
        return []
    head = subprocess.run(
        ["git", "-c", f"safe.directory={tree}", "-C", str(tree), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    stack = workload["recipe"].get("aiter", "image") == "stack"
    stacked = _read(tree / "stack.json")["aiter"] if stack else None
    manifest = job_dir / job["sample"]["manifest"]
    faults, commits = [], []
    for item, files in measuring.items():
        plan_dir = job_dir / files["measure_plan"]
        sealed, server = _read(plan_dir / "plan.json"), _read(plan_dir / "server.json")
        found = measure.seal_faults(plan_dir, sealed)
        sampled = (server.get("aiter") or {}).get("commit")
        here = {"aiter": stacked or sampled, "tree": head, "image": job.get("image_ref")}
        found += measure.environment_faults(sealed.get("environment") or {}, here)
        try:
            card_plan.sampled_env(manifest, server.get("server"))
        except SystemExit as said:
            found.append(str(said))
        faults += [f"{item}: {one}" for one in found]
        commits += [sampled] if sampled else []
    try:
        if commits:
            card_plan.one_aiter(commits)
    except SystemExit as said:
        faults.append(str(said))
    return faults


def _planned(tree, job, job_dir):
    """The faults of the card plans of the candidates that carry a change: card/plan.py itself, which reads the patch and
    the tree and runs none of them."""
    from discover.card import machine

    faults = []
    for item, files in job["candidates"].items():
        if "patch" not in files:
            continue
        patch = job_dir / files["patch"]
        digest = hashlib.sha256(patch.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as place:
            out, reviewed = Path(place) / "plan", Path(place) / "reviewed.txt"
            reviewed.write_text(digest + "\n")
            record = job_dir / files["record"] if files.get("record") else None
            manifest = (job.get("sample") or {}).get("manifest")
            words = machine.plan_words(
                CARD, tree, reviewed, job_dir / files["chain"], out, job["concurrency"]
            )
            words += machine.plan_more(record, job_dir / manifest if manifest else None)
            env = run.quiet_environment()
            done = subprocess.run(words, env=env, capture_output=True, text=True, timeout=SECONDS)
            if done.returncode:
                faults.append(f"{item}: no card plan: {_said(done)}")
            elif len(carded := machine.carded(out / "plan.json", digest)) != 1:
                faults.append(f"{item}: the plan cards {len(carded)} questions of this patch")
    return faults


def faults(tree, job_dir):
    """What the machine would refuse of the job written in ``job_dir`` for the checkout ``tree``, each in a sentence; []
    where nothing that can be asked here would. What cannot be asked is a fault too."""
    from discover.card import machine

    tree, job_dir = Path(tree).resolve(), Path(job_dir).resolve()
    try:
        job = _read(job_dir / "job.json")
        workload = resolved(tree, job, job_dir)
        found = []
        if name := (job.get("sample") or {}).get("plan"):
            if other := machine.unsampled(_read(job_dir / name), workload):
                found.append(f"the workload here is not the one that was sampled: {', '.join(other)}")
        return found + _measuring(tree, job, job_dir, workload) + _planned(tree, job, job_dir)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as error:
        return [f"what the machine would be given cannot be checked: {type(error).__name__}: {error}"[:600]]
