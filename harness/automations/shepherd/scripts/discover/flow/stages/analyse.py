"""④ The evidence pack of the sample behind its completeness gate, the diagnosing and reviewing agents, the checker and
the ranking (discover.job). The candidates of the run are the ranked questions, one a phase and id."""

import json
from pathlib import Path

from discover import job
from discover.flow import rehearse, state
from discover.flow.interface import Done, Stage, Stop

# the lists of ranked.json, in the order candidates are taken up; "said": concluded by the diagnosis and in none of them
SECTIONS = ("reuse", "kernel", "check", "hold", "low", "said")


def candidates_of(run_directory):
    """``{phase-id: the ranked row, with the section of the list it stands in}``."""
    found = {}
    for path in sorted(run_directory.glob("*/rank/ranked.json")):
        ranked = json.loads(path.read_text())
        phase = path.parent.parent.name
        for section in SECTIONS:
            for row in ranked.get(section, []):
                found[f"{phase}-{row['id']}"] = row | {"phase": phase, "section": section}
        for said in ranked.get("said_of", []):  # every question has to go somewhere, listed or not
            row = {"id": said["id"], "verdict": said["verdict"], "phase": phase, "section": "said"}
            row = found.setdefault(f"{phase}-{said['id']}", row)
            if row["section"] == "said":
                row.setdefault("call_sites", []).append({name: said[name] for name in ("file", "function")})
    return found


def ranked(context, items):
    """``items`` in the order the run takes candidates up: by the section of the list they stand in, decode before
    prefill within one. The limit on candidates takes the first, and the card runs them in this order."""
    found = state.read_json(context.output("discover", "candidates"))
    order = [item for item in context.record("discover")[0]["candidates"] if item in items]
    return sorted(order, key=lambda item: SECTIONS.index(found[item]["section"]))


class Analyse(Stage):
    name, label, needs = "discover", "④", ("sample",)

    def _carried(self, context, out):
        """The list of the round before, for a round that goes on with it: the same sample, and no model asked."""
        listed = context.after["candidates"]
        data = Path(listed["path"]).read_bytes()
        if state.digest_bytes(data) != listed["sha256"]:
            raise Stop("changed_list", "reading the earlier round's candidates", listed["path"])
        found = json.loads(data)
        state.write_json(out / "candidates.json", found)
        facts = {"count": len(found), "from_round": context.after["round"] - 1}
        return Done({"candidates": "candidates.json"}, facts, items=list(found))

    def run(self, context, out):
        if context.after and context.after["kind"] == "continue":
            return self._carried(context, out)
        entry = state.read_json(context.output("sample", "entry"))
        config = context.config
        target = {name: config[name] for name in ("workload", "concurrency")} | {"sample": entry["id"]}
        state.write_json(out / "plan.json", {"targets": [target]})
        state.write_json(out / "samples.json", {"samples": [entry]})
        argv = ["--plan", str(out / "plan.json"), "--samples", str(out / "samples.json")]
        argv += ["--out", str(out / "job"), "--budget", str(context.model_budget(out))]
        if context.rehearsal:
            with rehearse.answered(context, out) as extra:
                code = job.main(argv + extra)
        else:
            code = job.main(argv)
        try:
            said = state.read_json(out / "job/job.json")
        except (OSError, ValueError) as error:
            raise Stop("no_record", "the analysis job", str(error)) from error
        if code or not said.get("ok"):
            raise Stop("analysis_failed", str(said.get("stage")), str(said.get("why"))[-2000:])
        found = candidates_of(out / "job/run")
        state.write_json(out / "candidates.json", found)
        return Done({"candidates": "candidates.json"}, {"count": len(found)}, items=list(found))
