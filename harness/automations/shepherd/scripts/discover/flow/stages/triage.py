"""⑤ Each candidate to one of: a route to write, only a measurement lacking, a kernel to write, an AITER interface to
open, a precedent for a person, or cannot be told (flow/routing.py). Only a route goes on; the others are judged here,
with where they go. No model is asked: the handoff (patch/handoff.py, as chain.py makes it) says which calls a route
can take, and supplement/candidates.py what the points of an already routed call lack.

A candidate that only lacks a measurement goes on too where it can be measured: the listing holds its points, it names
a call site and the runner names the image of the card's machine.

Outputs of every candidate: "triage" (triage.json: {"class", "why", "handoff": the handoff's id or None, "points"}).
Of a route also "case" (the handoff's directory: case.json and target.json), of one to be measured "points" (its rows of
the listing), and of a kernel to write that was handed over "target", the kernel campaign's plugin target. Of any with a
point that needs a kernel also "kernels" (kernels.json): what a writer of each starts from (supplement/candidates.py).
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from discover import run, sandbox
from discover.flow import checkimage, measure, rehearse, routing, state
from discover.flow.interface import JUDGED, PASSED, ItemStage, Outcome, Stop
from discover.patch import chain
from discover.trusted_tree import DECLARED

SCRIPTS = Path(__file__).resolve().parents[3]
SUPPLEMENT = SCRIPTS / "discover/supplement/candidates.py"
STEP = "triage"


def handed_over(context, out, job, capture):
    """``{(phase, question): the row of the handoff's index}``; the cases stand in ``out``/targets."""
    args = SimpleNamespace(
        pack=str(job / "pack"), capture=capture, tree=context.runner["tree"], verified=None
    )
    try:
        index = chain.hand_over(args, job / "run", out)
    except (Exception, SystemExit) as error:
        said = f"{type(error).__name__}: {error}"
        raise Stop("handoff_failed", "handing the questions over", said) from error
    return {(row["id"].rsplit("-q", 1)[0], str(row["question"])): row for row in index if row.get("question")}


def lacked(context, out, job):
    """``{(phase, question): [the points supplement/candidates.py lists of it]}``. That program imports the runner's
    tree, so it runs apart: it reads these programs, the tree and what the diagnosis said, and leaves its listing."""
    tree = context.runner["tree"]
    words = [sys.executable, "-B", str(SUPPLEMENT), "--tree", tree]
    if (most := context.runner.get("neighbours")) is not None:
        words += ["--neighbours", str(int(most))]
    # packages a .pth file or the environment adds from elsewhere, besides the interpreter's own prefix
    packages = [p for p in sys.path if p.endswith("-packages") and not p.startswith(sandbox.SYSTEM)]
    reads = [SCRIPTS, *run.checkout_places(tree), *packages]
    for phase, directory in run.phases_of(job / "pack"):
        reviewed = job / "run" / phase / "reviewed.json"
        if reviewed.is_file():
            words += ["--reviewed", f"{reviewed}={directory / 'evidence'}"]
            reads += [reviewed, directory / "evidence"]
    env = {DECLARED: context.fixed["tree"]}  # the commit the run was started on, and no other
    try:
        done = run.run_apart(lambda made: [*words, "--out", str(made)], reads, out / "supplement", 1800, env)
    except (run.Stopped, subprocess.TimeoutExpired) as error:
        said = f"{type(error).__name__}: {error}"
        raise Stop("supplement_failed", "listing the points that lack a measurement", said) from error
    if done.returncode:
        said = (done.stderr or done.stdout)[-2000:]
        raise Stop("supplement_failed", "listing the points that lack a measurement", said)
    listed = state.read_json(out / "supplement/measure.json")
    points = {}
    for tier in ("measure", "try", "others"):
        for row in listed[tier]:
            said = {name: row.get(name) for name in ("contract", "axes", "dtypes", "attrs", "layout", "why")}
            if "target" in row:
                said["target"] = row["target"]
            for source in row["sources"]:
                phase, _, question = source.partition(":")
                points.setdefault((phase, question), []).append(said | {"tier": row.get("tier", tier)})
    return points


def measurable(context, out, item, row):
    """ "" where the candidate can be measured, its rows of the listing written in ``out``; else why it cannot."""
    if not checkimage.image_ref(context):
        return "the runner's check names no image_ref and no sample gave one, so no measurement plan can be sealed"
    if not (row.get("call_site") or {}).get("function"):
        return "the question names no call site"
    key = f"{row['phase']}:{row['id']}"
    if not measure.own_rows(out / "supplement", key, out / f"{item}.points"):
        return "the listing holds no point of it that a kernel is there for"
    return ""


def judged(context, out, item, row, handed, points):
    """One candidate's outcome, with its files written in ``out``."""
    key = (row["phase"], str(row["id"]))
    passed, listed = handed.get(key), points.get(key, [])
    here = out / "targets" / passed["id"] if passed and passed.get("handed_over") else None
    case = json.loads((here / "case.json").read_text()) if here else {}
    differs = case.get("numeric_difference") or []
    tiers = {one["tier"] for one in listed}
    place = routing.place(row, passed, tiers, case.get("held"), differs)
    measuring = place.kind == routing.MEASURE and place.reason == "unmeasured"
    not_now = measurable(context, out, item, row) if measuring else ""
    lacking = [one for one in listed if one["tier"] in routing.NEEDS_WRITING]
    to_write = [{"contract": one["contract"], "axes": one["axes"]} for one in lacking]
    # a writer's starting point is a file of its own; the triage lists the points
    listed = [{name: value for name, value in one.items() if name != "target"} for one in listed]
    if not_now and to_write:
        # nothing of it can be measured now, so what is left to do is the kernel
        place, measuring = routing.Place(routing.KERNEL, "kernel_missing", routing.KERNEL_LACKS), False
    facts = {"class": place.kind, "handoff": passed["id"] if here else None}
    if to_write:
        facts["to_write"] = to_write
    if differs and place.kind != routing.PERSON:
        facts["numeric_difference"] = differs
    state.write_json(out / f"{item}.json", facts | {"why": place.why, "points": listed})
    outputs = {"triage": f"{item}.json"}
    if lacking:
        where = {name: context.config[name] for name in ("workload", "concurrency")}
        said = {"candidate": item, "call_site": row.get("call_site")} | where | {"points": lacking}
        state.write_json(out / f"{item}.kernels.json", said)
        outputs["kernels"] = f"{item}.kernels.json"
    if place.kind == routing.ROUTE:
        outputs["case"] = str(here.relative_to(out))
        return Outcome(PASSED, outputs=outputs, facts=facts)
    if (place.kind == routing.KERNEL or to_write) and here:
        shutil.copyfile(here / "target.json", out / f"{item}.target.json")
        outputs["target"] = f"{item}.target.json"
    if measuring and not not_now:
        outputs["points"] = f"{item}.points"
        return Outcome(PASSED, outputs=outputs, facts=facts)
    why = f"{place.why}; {not_now}" if not_now else place.why
    where = place.destination
    return Outcome(JUDGED, place.reason, STEP, why, where, outputs=outputs, facts=facts)


class Triage(ItemStage):
    name, label, needs = "triage", "⑤", ("sample", "discover")
    free = True

    def run(self, context, out, items):
        if context.rehearsal:
            return rehearse.triage(context, out, items)
        found = state.read_json(context.output("discover", "candidates"))
        job = context.output("discover", "candidates").parent / "job"
        entry = state.read_json(context.output("sample", "entry"))
        handed = handed_over(context, out, job, entry["capture"])
        wired = any(found[item].get("verdict") == "points_missing" for item in items)
        points = lacked(context, out, job) if wired else {}
        return {item: judged(context, out, item, found[item], handed, points) for item in items}
