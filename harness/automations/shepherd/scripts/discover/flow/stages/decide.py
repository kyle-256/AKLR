"""⑩ What is kept, what is rolled back and why, for every candidate, from the records alone. Nothing is applied to the
runner's tree: what is kept is written as a list of patches and schema files the next round starts on.

A candidate is kept only where all five hold: it was served by the new path, no error is above the engine's, the memory
holds the load, the workload is faster end to end by more than the spread, and that was measured in service, not on a
kernel alone. Two or more kept are also measured together; where that does not hold, or two of them give one schema file
different contents so that no tree holds both, only the best one is kept.

After a card was used, what it ran on has to be seen restored: the server stopped, the machine gone and the runner's
tree as it was. Where one of them is not seen, this stage fails as unconfirmed and says which.
"""

from discover.flow import routing, state
from discover.flow.interface import PASSED, Done, Stage
from discover.flow.stages.card import read
from discover.flow.stages.compare import judge
from discover.trusted_tree import NotBase, base_tree

ITEM_STAGES = ("triage", "patch", "verify", "review", "card", "compare")
NOT_REACHED = "not reached"


def _not_restored(facts):
    """``[(reason, what)]`` of what was not seen restored after the card job that left ``facts``."""
    missing = []
    if facts.get("server_stopped") is False:
        missing.append(("server_not_stopped", "the server was not seen to stop"))
    if not facts.get("machine_gone"):
        missing.append(("machine_not_seen_gone", "the machine was not seen to be gone"))
    return missing


def _unconfirmed(context, cards):
    """``(reason, what)`` where something is not seen restored, else None."""
    missing = [found for entry in cards.values() for found in _not_restored(entry["facts"])]
    try:
        base_tree(context.runner["tree"])
    except NotBase as changed:
        missing.append(("base_tree_changed", f"the runner's tree is not as it was: {changed}"))
    if not missing:
        return None
    what = "; ".join(dict.fromkeys(said for _, said in missing))
    return missing[0][0], f"the restore is not confirmed: {what}"


class Decide(Stage):
    name, label = "decide", "⑩"
    free = True
    needs = ("discover", *ITEM_STAGES)

    def run(self, context, out):
        tables = {name: context.items(name) for name in ITEM_STAGES}
        decisions = {}
        for item in context.record("discover")[0]["candidates"]:
            entries = [(name, tables[name][item]) for name in ITEM_STAGES if item in tables[name]]
            last_stage, last = entries[-1] if entries else ("discover", None)
            card = tables["card"].get(item, {})
            compared = tables["compare"].get(item)
            found = card.get("facts", {}).get("rules", {})
            rules = {
                name: {True: "yes", False: "no", None: "not made out"}[found[name]]
                if name in found
                else NOT_REACHED
                for name in ("hit", "precision", "vram")
            }
            faster = NOT_REACHED
            if compared and compared["status"] != "failed":
                faster = "yes" if compared["status"] == PASSED else f"no ({compared['reason']})"
            rules["faster end to end"] = faster
            rules["measured in service"] = "yes" if compared and compared["facts"] else NOT_REACHED
            decision = {"destination": "", "reason": "", "rules": rules, "stage": last_stage}
            # what was said of the memory goes with the decision, also where it held
            vram = card.get("facts", {}).get("vram", {})
            if memory := [*vram.get("why_not", ()), *vram.get("unproven", ()), *vram.get("notes", ())]:
                decision["memory"] = [" ".join(str(line).split())[:300] for line in memory]
            if compared and compared["facts"]:  # what was measured, of the metric the goal names
                metric = context.config["goal"]["metric"]
                decision["measured"] = [
                    f"c{conc} {metric}: gain {said['gain']:+.2%}, spread {said['noise']:.2%}"
                    for conc, said in sorted(compared["facts"].items(), key=lambda one: int(one[0]))
                ]
            if compared and compared["status"] == PASSED and all(value == "yes" for value in rules.values()):
                decision["destination"] = "kept"
            elif last:
                decision |= {"destination": last["destination"], "reason": last["reason"]}
            if card and decision["destination"] in ("kept", "rolled_back"):
                if missing := _not_restored(card["facts"]):
                    decision |= {"destination": "waits_for_person", "reason": missing[0][0]}
            decisions[item] = decision
        self._together(context, decisions)
        kept = []
        for item, decision in decisions.items():
            if decision["destination"] != "kept":
                continue
            held = {"candidate": item}
            if differs := tables["triage"].get(item, {}).get("facts", {}).get("numeric_difference"):
                held["before_merge"] = routing.left_open(differs)
            if "patch" in tables["patch"][item]["outputs"]:
                held["patch"] = str(context.output("patch", "patch", item).relative_to(context.out))
                held["sha256"] = tables["patch"][item]["outputs"]["patch"]["sha256"]
            if schemas := tables["card"][item]["facts"].get("schemas"):
                # as the card's machine wrote them, copied over the tree's files of the same paths
                accepted = context.output("card", "measured", item) / "accepted"
                held |= {"schemas": schemas, "accepted": str(accepted.relative_to(context.out))}
            kept.append(held)
        state.write_json(out / "decision.json", decisions)
        state.write_json(out / "kept.json", {"on": context.fixed["tree"], "kept": kept})
        return Done(
            {"decision": "decision.json", "kept": "kept.json"},
            {"candidates": decisions, "kept": [held["candidate"] for held in kept]},
            unconfirmed=_unconfirmed(context, tables["card"]),
        )

    def _together(self, context, decisions):
        kept = [item for item, decision in decisions.items() if decision["destination"] == "kept"]
        if len(kept) < 2:
            return
        made = [context.items("patch")[item]["outputs"] for item in kept]
        patches = [outputs["patch"]["sha256"] for outputs in made if "patch" in outputs]
        schemas, two_contents = {}, False
        for item in kept:
            for name, digest in (context.items("card")[item]["facts"].get("schemas") or {}).items():
                two_contents |= schemas.setdefault(name, digest) != digest
        points = [str(point) for point in context.config["goal"]["points"]]
        gains = {
            item: min(context.items("compare")[item]["facts"][p]["gain"] for p in points) for item in kept
        }
        best = max(kept, key=gains.get)
        if two_contents:
            why = "same_schema_file_with_other_content"
        else:
            results = read(context.output("card", "combined", kept[0]))
            status, reason, _, facts = judge(
                results, context.config["goal"], patches, context.rehearsal, schemas
            )
            together = min(facts[p]["gain"] for p in points) if facts and status == PASSED else None
            if together is not None and together >= gains[best] - max(facts[p]["noise"] for p in points):
                return
            why = reason or ("lost_when_combined" if results else "not_measured_together")
        for item in kept:
            if item != best:
                decisions[item] |= {"destination": "rolled_back", "reason": why}
