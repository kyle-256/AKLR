"""⑩ What is kept, what is rolled back and why, for every candidate, from the records alone. Nothing is applied to the
runner's tree: what is kept is written as a list of patches the next round starts on.

A candidate is kept only where all five hold: it was served by the new path, no error is above the engine's, the memory
holds the load, the workload is faster end to end by more than the spread, and that was measured in service, not on a
kernel alone. Two or more kept are also measured together; where that does not hold, only the best one is kept.
"""

from discover.flow import state
from discover.flow.interface import PASSED, Done, Stage
from discover.flow.stages.card import read
from discover.flow.stages.compare import judge

ITEM_STAGES = ("triage", "patch", "verify", "review", "card", "compare")
NOT_REACHED = "not reached"


class Decide(Stage):
    name, label = "decide", "⑩"
    needs = ("discover", *ITEM_STAGES)

    def run(self, context, out):
        tables = {name: context.items(name) for name in ITEM_STAGES}
        decisions = {}
        for item in context.record("discover")[0]["candidates"]:
            entries = [(name, tables[name][item]) for name in ITEM_STAGES if item in tables[name]]
            last_stage, last = entries[-1] if entries else ("discover", None)
            card = tables["card"].get(item, {})
            compared = tables["compare"].get(item)
            rules = {
                name: {True: "yes", False: "no"}.get(card.get("facts", {}).get("rules", {}).get(name))
                or NOT_REACHED
                for name in ("hit", "precision", "vram")
            }
            faster = NOT_REACHED
            if compared and compared["status"] != "failed":
                faster = "yes" if compared["status"] == PASSED else f"no ({compared['reason']})"
            rules["faster end to end"] = faster
            rules["measured in service"] = "yes" if compared and compared["facts"] else NOT_REACHED
            decision = {"destination": "", "reason": "", "rules": rules, "stage": last_stage}
            if compared and compared["status"] == PASSED and all(value == "yes" for value in rules.values()):
                decision["destination"] = "kept"
            elif last:
                decision |= {"destination": last["destination"], "reason": last["reason"]}
            if card and decision["destination"] in ("kept", "rolled_back"):
                if not card["facts"].get("machine_gone"):
                    decision |= {"destination": "waits_for_person", "reason": "machine_not_seen_gone"}
            decisions[item] = decision
        self._together(context, decisions)
        kept = []
        for item, decision in decisions.items():
            if decision["destination"] != "kept":
                continue
            held = {"candidate": item}
            if "patch" in tables["patch"][item]["outputs"]:
                held["patch"] = str(context.output("patch", "patch", item).relative_to(context.out))
                held["sha256"] = tables["patch"][item]["outputs"]["patch"]["sha256"]
            kept.append(held)
        state.write_json(out / "decision.json", decisions)
        state.write_json(out / "kept.json", {"on": context.fixed["tree"], "kept": kept})
        return Done(
            {"decision": "decision.json", "kept": "kept.json"},
            {"candidates": decisions, "kept": [held["candidate"] for held in kept]},
        )

    def _together(self, context, decisions):
        kept = [item for item, decision in decisions.items() if decision["destination"] == "kept"]
        if len(kept) < 2:
            return
        patches = [context.items("patch")[item]["outputs"]["patch"]["sha256"] for item in kept]
        results = read(context.output("card", "combined", kept[0]))
        status, reason, _, facts = judge(results, context.config["goal"], patches, context.rehearsal)
        points = [str(point) for point in context.config["goal"]["points"]]
        gains = {
            item: min(context.items("compare")[item]["facts"][p]["gain"] for p in points) for item in kept
        }
        best = max(kept, key=gains.get)
        together = min(facts[p]["gain"] for p in points) if facts and status == PASSED else None
        if together is not None and together >= gains[best] - max(facts[p]["noise"] for p in points):
            return
        for item in kept:
            if item != best:
                why = "lost_when_combined" if results else "not_measured_together"
                decisions[item] |= {"destination": "rolled_back", "reason": reason or why}
