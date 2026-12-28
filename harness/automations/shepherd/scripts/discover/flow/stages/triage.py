"""⑤ Each candidate to one of: a route to write, only a measurement lacking, a kernel to write, an AITER interface to
open, a precedent for a person, or cannot be told (flow/routing.py). Only a route goes on; the others are judged here,
with where they go. No model is asked: the handoff (patch/handoff.py, as chain.py makes it) says which calls a route
can take, and supplement/candidates.py what the points of an already routed call lack.

Outputs of every candidate: "triage" (triage.json: {"class", "why", "handoff": the handoff's id or None, "points"}).
Of a route also "case" (the handoff's directory: case.json and target.json), and of a kernel to write that was handed
over "target", the kernel campaign's plugin target.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from discover import run
from discover.flow import rehearse, routing, state
from discover.flow.interface import JUDGED, PASSED, ItemStage, Outcome, Stop
from discover.patch import chain

SUPPLEMENT = Path(__file__).resolve().parents[2] / "supplement/candidates.py"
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
    """``{(phase, question): [the points supplement/candidates.py lists of it]}``."""
    command = [sys.executable, "-B", str(SUPPLEMENT), "--tree", context.runner["tree"]]
    command += ["--out", str(out / "supplement")]
    for phase, directory in run.phases_of(job / "pack"):
        reviewed = job / "run" / phase / "reviewed.json"
        if reviewed.is_file():
            command += ["--reviewed", f"{reviewed}={directory / 'evidence'}"]
    done = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if done.returncode:
        said = (done.stderr or done.stdout)[-2000:]
        raise Stop("supplement_failed", "listing the points that lack a measurement", said)
    listed = state.read_json(out / "supplement/measure.json")
    points = {}
    for tier in ("measure", "try", "others"):
        for row in listed[tier]:
            said = {name: row.get(name) for name in ("contract", "axes", "dtypes", "attrs", "layout", "why")}
            for source in row["sources"]:
                phase, _, question = source.partition(":")
                points.setdefault((phase, question), []).append(said | {"tier": row.get("tier", tier)})
    return points


def judged(out, item, row, handed, points):
    """One candidate's outcome, with its files written in ``out``."""
    key = (row["phase"], str(row["id"]))
    passed, listed = handed.get(key), points.get(key, [])
    here = out / "targets" / passed["id"] if passed and passed.get("handed_over") else None
    held = json.loads((here / "case.json").read_text()).get("held") if here else None
    place = routing.place(row, passed, [one["tier"] for one in listed], held)
    facts = {"class": place.kind, "handoff": passed["id"] if here else None}
    state.write_json(out / f"{item}.json", facts | {"why": place.why, "points": listed})
    outputs = {"triage": f"{item}.json"}
    if place.kind == routing.ROUTE:
        outputs["case"] = str(here.relative_to(out))
        return Outcome(PASSED, outputs=outputs, facts=facts)
    if place.kind == routing.KERNEL and here:
        shutil.copyfile(here / "target.json", out / f"{item}.target.json")
        outputs["target"] = f"{item}.target.json"
    where = place.destination
    return Outcome(JUDGED, place.reason, STEP, place.why, where, outputs=outputs, facts=facts)


class Triage(ItemStage):
    name, label, needs = "triage", "⑤", ("sample", "discover")

    def run(self, context, out, items):
        if context.rehearsal:
            return rehearse.triage(context, out, items)
        found = state.read_json(context.output("discover", "candidates"))
        job = context.output("discover", "candidates").parent / "job"
        entry = state.read_json(context.output("sample", "entry"))
        handed = handed_over(context, out, job, entry["capture"])
        wired = any(found[item].get("verdict") == "points_missing" for item in items)
        points = lacked(context, out, job) if wired else {}
        return {item: judged(out, item, found[item], handed, points) for item in items}
