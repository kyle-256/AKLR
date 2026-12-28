"""⑦ What the check without a card said of each written change. The check ran in ⑥'s chain (patch/verify.py,
confined), started behind the guard list, with the sandbox's own boundary check on record; this stage reads its
record, names why a change that was not decided may still go on, and sends the others where they belong
(flow/routing.py). A change that was not decided goes on only where the reason is the environment's, and then only
with a record of the review stage.

Of a candidate that is to be measured there is no change: its plan is held to being a plan of numbers alone
(flow/measure.py).

Outputs of every candidate: "verdict" (the check's record) and "chain" (what the card reads of the chain, for this
candidate alone); of a kernel to write that the chain recorded the calls of, "target". Facts: {"wiring": "taken",
"undecided" or "not_taken", "numbers": str, "cause": "" or the check's code of why it could not decide}.
"""

import shutil

from discover.flow import measure, rehearse, routing, state
from discover.flow.interface import JUDGED, PASSED, ItemStage, Outcome, Stop

STEP = "judging the check without a card"


def record_of(chain, hid):
    """The check's record of the question: of the built call where there is one."""
    for name in ("verify_built.json", "verify.json"):
        if (path := chain / "write" / hid / name).is_file():
            return state.read_json(path)
    raise Stop("no_record", STEP, f"the chain of {hid} holds no record of a check")


def of_the_plan(context, out, item):
    """The outcome of a candidate that is to be measured."""
    faults = measure.plan_faults(context.runner["tree"], context.output("patch", "measure_plan", item))
    state.write_json(out / f"{item}.json", {"faults": faults})
    outputs, facts = {"verdict": f"{item}.json"}, {"kind": "measure"}
    if faults:
        said = "; ".join(faults)[:2000]
        return Outcome(
            JUDGED, "plan_not_of_numbers", STEP, said, "cannot_judge", outputs=outputs, facts=facts
        )
    return Outcome(PASSED, outputs=outputs, facts=facts)


def judged(context, out, item):
    if context.facts("patch", item).get("kind") == "measure":
        return of_the_plan(context, out, item)
    boundary = state.read_json(context.output("patch", "boundary", item))
    if boundary.get("passed") is not True:
        raise Stop("boundary_failed", STEP, "; ".join(boundary.get("faults") or ["no result"]))
    chain = context.output("patch", "chain", item)
    hid = context.facts("patch", item)["handoff"]
    row = state.read_json(chain / "summary.json")["rows"][0]
    result = record_of(chain, hid)
    facts, place = routing.after_check(row, result)
    state.write_json(out / f"{item}.json", result)
    shutil.copytree(chain, out / "chains" / item)
    outputs = {"verdict": f"{item}.json", "chain": f"chains/{item}"}
    if place is None:
        return Outcome(PASSED, outputs=outputs, facts=facts)
    report = chain / "kernel" / hid / "report.json"
    if place.kind == routing.KERNEL and report.is_file():
        shutil.copyfile(report, out / f"{item}.target.json")
        outputs["target"] = f"{item}.target.json"
    where = place.destination
    return Outcome(JUDGED, place.reason, STEP, place.why[:2000], where, outputs=outputs, facts=facts)


class Verify(ItemStage):
    name, label, needs = "verify", "⑦", ("discover",)

    def run(self, context, out, items):
        if context.rehearsal:
            return rehearse.verify(context, out, items)
        return {item: judged(context, out, item) for item in items}
