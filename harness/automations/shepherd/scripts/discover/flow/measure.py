"""A question that only lacks a measurement: the rows of supplement/candidates.py's list that are its own, and the plan
supplement/measure.py measures them by, frozen, asked of the check without a card and sealed. No model is asked, no code
is written and nothing is measured here."""

import shutil
import sys
from pathlib import Path

from discover.flow import state
from discover.flow.interface import FAILED, JUDGED, PASSED, Outcome, Stop
from discover.patch import handoff

SUPPLEMENT = Path(__file__).resolve().parents[1] / "supplement"
TIERS = ("measure", "try")  # of candidates.py: a kernel is there, at the point or next to it
SECONDS = {"freeze": 600, "native": 3600, "seal": 600}
# what measure.py says where no entry is left to measure
NO_ENTRY = "no entry's Baseline was found to run what the sample ran"


def own_rows(listing, key, directory):
    """Write in ``directory`` the rows of ``listing``/measure.json that name the question ``key`` (phase:id) as a source,
    with the schema files the list wrote for them, and return how many there are. Nothing is written where there is
    none."""
    listed = state.read_json(listing / "measure.json")
    rows = {tier: [row for row in listed[tier] if key in row["sources"]] for tier in TIERS}
    if count := sum(map(len, rows.values())):
        for row in rows["try"]:
            if "schema" in row:
                held = directory / "schemas" / row["schema"]
                held.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(listing / "schemas" / row["schema"], held)
        state.write_json(directory / "measure.json", rows)
    return count


def site_of(call_site):
    """The function a card check watches for this call site, as card/plan.py names one."""
    return f"{call_site['file'].removesuffix('.py').replace('/', '.')}.{call_site['function']}"


def said_at_the_end(log):
    return log.read_text(errors="replace").strip()[-1500:] if log.is_file() else "no log"


def planned(context, out, item, row, check, gated, run):
    """One candidate's outcome, its sealed plan below ``out``/measure/``item``. ``row``: its ranked question. ``gated``:
    the command that starts a check program behind the guard list. ``run``: runs a command below a reaper with its
    output in a log, and returns the exit code, None past its time."""
    here = out / "measure" / item
    here.mkdir(parents=True)
    plan, tree = here / "plan", context.runner["tree"]
    program = [sys.executable, "-B", SUPPLEMENT / "measure.py"]
    points = context.output("triage", "points", item) / "measure.json"
    log = here / "freeze.log"
    if (
        run([*program, "freeze", "--list", points, "--tree", tree, "--out", plan], log, SECONDS["freeze"])
        != 0
    ):
        return Outcome(FAILED, "freeze", "freezing the measurement plan", said_at_the_end(log))
    capture = Path(state.read_json(context.output("sample", "entry"))["capture"])
    manifest = state.read_json(capture / "manifest.json")
    server = handoff.server_of(tree, manifest)
    if server is None:
        said = "neither the sample nor one recipe of the tree says how its server is started"
        return Outcome(JUDGED, "no_start_command", "planning the measurement", said, "cannot_judge")
    sources = capture / "sources/aiter"
    aiter = handoff.aiter_of(manifest, str(sources) if sources.is_dir() else None)
    state.write_json(plan / "server.json", {"server": server, "aiter": aiter})
    env = [f"{name}={value}" for name, value in server["env"].items() if "${" not in str(value)]
    native, log = here / "native.log", here / "native_check.log"
    words = ["native_check.py", "--plan", plan, "--tree", tree, "--image", check["image"], "--out", native]
    code = run(gated(check, *words, *[w for one in env for w in ("--env", one)]), log, SECONDS["native"])
    if code == 3:
        raise Stop("guard_changed", "checking the guard list", said_at_the_end(log))
    if code != 0 or not native.is_file():
        return Outcome(FAILED, "native_check", "asking the Baseline without a card", said_at_the_end(log))
    log = here / "seal.log"
    words = ["seal", "--plan", plan, "--native", native, "--tree", tree, "--image", check["image_ref"]]
    if run([*program, *words], log, SECONDS["seal"]) != 0:
        said = said_at_the_end(log)
        if NO_ENTRY in said:
            step = "asking the Baseline without a card"
            return Outcome(JUDGED, "baseline_not_same", step, said, "cannot_judge")
        return Outcome(FAILED, "seal", "sealing the measurement plan", said)
    sealed = state.read_json(plan / "plan.json")
    sites = {entry["contract"]: site_of(row["call_site"]) for entry in sealed["entries"]}
    facts = {"handoff": None, "kind": "measure", "level": "measure_plan", "sites": sites}
    facts |= {"entries": len(sealed["entries"]), "left_out": sealed["left_out"]}
    return Outcome(PASSED, outputs={"measure_plan": plan.relative_to(out).as_posix()}, facts=facts)


def plan_faults(tree, plan):
    """What is wrong with a sealed plan as a plan of numbers alone: each file is the one it was sealed with, and is the
    tree's own file, or the kernel, contract and comparison of the file it was taken from."""
    sealed = state.read_json(plan / "plan.json")
    if "check" not in sealed or not sealed.get("entries"):
        return ["the plan is not sealed, or holds no entry"]
    faults = []
    for entry in sealed["entries"]:
        name = entry["schema"]
        held, source = plan / "schemas" / name, Path(tree) / entry["from"]
        if held.is_symlink() or not held.is_file() or state.digest(held) != entry["sha256"]:
            faults.append(f"{name} is not the file the plan was sealed with")
        elif not source.is_file():
            faults.append(f"{name} was taken from {entry['from']}, which the tree does not have")
        elif entry["tier"] == "measure":
            if held.read_bytes() != source.read_bytes():
                faults.append(f"{name} is not the tree's file")
        else:
            said, taken = state.read_json(held), state.read_json(source)
            if other := [k for k in ("kernel", "contract_id", "compare") if said.get(k) != taken.get(k)]:
                faults.append(f"{name} has another {' and '.join(other)} than {entry['from']}")
    return faults
