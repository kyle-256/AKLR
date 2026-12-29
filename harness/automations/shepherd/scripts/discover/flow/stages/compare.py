"""⑨ The same workload on the version as sampled (A) and with one candidate added (B), measured in turn on one machine.
A gain is what is above the spread between repetitions of either version, as `workload measure` computes it, at every
point of the goal; no other point may be slower by more than its spread."""

import json
import sys

from discover import repository
from discover.flow.interface import FAILED, JUDGED, PASSED, ItemStage, Outcome
from discover.flow.stages.card import read


def judge(results, goal, patches, rehearsal, schemas=None):
    """``(status, reason, detail, facts)`` of one comparison. B has to differ by exactly ``patches``, their digests,
    and ``schemas``, {path in the tree: digest} of the schema files put there."""
    if top := repository.found():  # else the caller has put the benchmarks of its own tree on the path
        sys.path.insert(0, str(top / "benchmarks"))
    from workload.measure import compare

    if results is None:
        return FAILED, "no_comparison", "there is no readable record", {}
    if results.get("stand_in") and not rehearsal:
        return FAILED, "stand_in", "a stand-in's record", {}
    said = results.get("candidate", {})
    same = sorted(said.get("patches", [])) == sorted(patches) and said.get("schemas", {}) == (schemas or {})
    if not same or not (patches or schemas):
        return FAILED, "other_patch", "B does not differ from A by exactly this candidate", {}
    if results.get("outcome") == "invalid":
        return JUDGED, "not_hit", str(results.get("error"))[:500], {}
    if results.get("outcome") != "measured":
        return FAILED, "not_measured", str(results.get("error"))[:500], {}
    try:
        repetitions = results["repetitions"]
        counted = {v: sum(r["version"] == v and not r["error"] for r in repetitions) for v in "AB"}
        if min(counted.values()) < goal["repeats"] or len(repetitions) != sum(counted.values()):
            return FAILED, "incomplete", f"repetitions that ran: {counted}", {}
        measured = compare(repetitions)
        facts, slower, short = {}, [], []
        for conc, metrics in measured.items():
            said = metrics[goal["metric"]]
            change = said["change"] if said["higher_is_better"] else -said["change"]
            facts[conc] = {"gain": change, "noise": said["noise"]}
            if int(conc) in goal["points"]:
                if not change > said["noise"]:
                    short.append(f"c{conc}: {change:+.2%} within a spread of {said['noise']:.2%}")
            elif change < -said["noise"]:
                slower.append(f"c{conc}: {change:+.2%}")
        if missing := [point for point in goal["points"] if str(point) not in measured]:
            return FAILED, "incomplete", f"no measurement at {missing}", facts
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        return FAILED, "record", f"{type(error).__name__}: {error}", {}
    if short:
        return JUDGED, "no_gain", "; ".join(short), facts
    if slower:
        return JUDGED, "slower_elsewhere", "; ".join(slower), facts
    return PASSED, "", "", facts


class Compare(ItemStage):
    name, label = "compare", "⑨"
    free = True

    def run(self, context, out, items):
        outcomes = {}
        for item in items:
            results = read(context.output("card", "compare", item))
            patch = context.items("patch")[item]["outputs"].get("patch")
            schemas = context.items("card")[item]["facts"].get("schemas")
            status, reason, detail, facts = judge(
                results,
                context.config["goal"],
                [patch["sha256"]] if patch else [],
                context.rehearsal,
                schemas,
            )
            destination = "rolled_back" if status == JUDGED else ""
            outcomes[item] = Outcome(
                status,
                reason,
                "comparing with and without it",
                json.dumps(detail) if detail else "",
                destination,
                facts=facts,
            )
        return outcomes
