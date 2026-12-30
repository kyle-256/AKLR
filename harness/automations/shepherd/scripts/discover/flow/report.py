"""report.md and report.json of a run, made from its records alone."""

from discover import run
from discover.flow import rounds, routing, state
from discover.flow.interface import FAILED, JUDGED, PASSED

ENDED = {0: "complete", 1: "stopped", 3: "complete, with something not confirmed"}
# a candidate the job's time never reached, or a broken card, was not tried: it is not one that failed
NOT_DONE = {"no_time": "not done: not enough time", "card_broke": "not done: the card broke"}
# (stage, output, key of a candidate) of the directories that hold its schema files
SCHEMA_FILES = (
    ("patch", "measure_plan", "schema_files_frozen"),
    ("card", "measured", "schema_files_measured"),
)


def collect(records, stages, ended, reached):
    """What the records of the first ``reached`` stages say: a record of a later stage, left by an earlier start of the
    run, stands for nothing until the run has come that far again."""
    run = records.run()
    said = {"ended": ENDED.get(ended, str(ended)), "used": run["used"], "stages": [], "candidates": {}}
    said["ran_to_the_end"] = reached == len(stages) and ended != 1
    if reached < len(stages) and ended != 1:
        said["ended"] = f"paused after {stages[reached - 1].name}"
    programs = run["log"][-1]["programs"]
    said["earlier_programs"] = []
    for index, stage in enumerate(stages):
        record, directory = records.latest(index, stage) if index < reached else (None, None)
        if record is None:
            said["stages"].append({"stage": stage.name, "label": stage.label, "status": "not run"})
            continue
        row = {name: record[name] for name in ("stage", "label", "status", "attempt", "seconds")}
        row |= {name: record[name] for name in ("level", "reason", "step", "error") if record[name]}
        row["record"] = str((directory / "stage.json").relative_to(records.out))
        if again := record.get("again"):
            row["again"] = again
        said["stages"].append(row)
        if record["programs"] != programs:
            said["earlier_programs"].append(stage.name)
        if stage.name == "discover":
            said["unbounded"] = record.get("facts", {}).get("unbounded", [])
            if cut := record.get("facts", {}).get("not_analysed"):
                said["not_analysed"] = cut
        if "table" not in record:
            continue
        for item, entry in record["items"].items():
            held = said["candidates"].setdefault(item, {"destination": "", "history": []})
            held["history"].append(
                {name: entry[name] for name in ("status", "reason", "step", "error") if entry[name]}
                | {"stage": stage.name}
            )
            held |= {"stage": stage.name, "status": entry["status"]}
            # points of one question that need a kernel, whatever became of its others
            if to_write := entry.get("facts", {}).get("to_write"):
                held["to_write"] = to_write
            if differs := entry.get("facts", {}).get("numeric_difference"):
                held["numeric_difference"] = differs
            if where := entry.get("facts", {}).get("value_read"):
                held["value_read"] = where
            if returns := entry.get("facts", {}).get("writer_returns"):
                held["writer_returns"] = returns
            # both versions of a measured schema file are kept: the one frozen before the card, and the machine's
            for of_stage, output, key in SCHEMA_FILES:
                if stage.name == of_stage and output in entry.get("outputs", {}):
                    place = (
                        directory.parent / f"attempt-{entry['attempt']}" / entry["outputs"][output]["path"]
                    )
                    held[key] = str(place.relative_to(records.out))
            if entry["destination"]:
                held["destination"] = entry["destination"]
    last, _ = records.latest(len(stages) - 1, stages[-1])
    # a decision stands for the records it was made from: not for a run that stopped since, or ended early
    if last and (last["status"] == PASSED or last["level"] == "unconfirmed") and said["ran_to_the_end"]:
        said["decisions"] = last["facts"]
        for item, decision in last["facts"].get("candidates", {}).items():
            if item in said["candidates"]:
                said["candidates"][item]["destination"] = decision["destination"]
    for index, stage in enumerate(stages[:reached]):
        if stage.name == "card":
            measured_earlier(records, index, stage, said["candidates"])
    # what a person did to the run: every start after the first, and what it was allowed
    said["interventions"] = run["log"][1:]
    said["round"] = run.get("round", 1)
    said |= {name: run[name] for name in ("carried", "after", "retried") if run.get(name)}
    following = records.out / "next/next.json"
    if following.is_file():
        after = state.read_json(following)
        said["next"] = {
            name: after[name] for name in ("kind", "why", "commit", "rehearsal") if after.get(name)
        }
        # what was kept of a real run is not gone on from yet (rounds.follow)
        if after["kind"] == "continue" or after["kind"] == "merge" and after.get("rehearsal"):
            said["next"]["command"] = rounds.command(records.out)
        said["open"] = [e for e in after.get("decided", []) if e["destination"] in rounds.OPEN]
    return said


def measured_earlier(records, index, stage, candidates):
    """A candidate that the last attempt of ⑧ no longer holds may have been measured on a card in an earlier one: what
    was measured stays named, for a later round to take up."""
    for number in reversed(records.attempts(index, stage)[:-1]):
        directory = records.stage_directory(index, stage) / f"attempt-{number}"
        for item, entry in state.read_json(directory / "stage.json").get("items", {}).items():
            held, measured = candidates.get(item), entry.get("outputs", {}).get("measured")
            if (
                measured
                and held
                and held["destination"] == "not_tried"
                and "schema_files_measured" not in held
            ):
                place = directory.parent / f"attempt-{entry['attempt']}" / measured["path"]
                held |= {
                    "schema_files_measured": str(place.relative_to(records.out)),
                    "measured_earlier": True,
                }


def markdown(said):
    lines = [f"# Run {said['ended']}", ""]
    if cut := said.get("not_analysed"):  # first, so that no list below is read as all there is
        lines += [run.NOT_ANALYSED.format(", ".join(cut)), ""]
    used = said["used"]
    lines += [f"Machines started: {used['machine_starts']}. Card hours: {used['card_hours']:.2f}.", ""]
    if model := used.get("model"):
        lines += ["Model: " + ", ".join(f"{name} {value:.0f}" for name, value in model.items()) + ".", ""]
    if carried := said.get("carried"):
        lines += [
            f"Round {said['round']}, after {said['after']['previous']}. Carried over and counted above: "
            f"{carried['machine_starts']} machines, {carried['card_hours']:.2f} card hours, and the model's use.",
            "",
        ]
        if raised := said["after"]["raised"]:
            lines += [f"Limits other than the round before had: {', '.join(raised)}.", ""]
    for again in said.get("retried", []):
        lines += [
            f"{again['candidate']} was rolled back in round {again['round']} and was tried again: "
            f"the {', the '.join(again['changed'])} changed.",
            "",
        ]
    lines += ["## Stages", "", "| Stage | Status | Attempt | Why it stopped |", "| --- | --- | --- | --- |"]
    for row in said["stages"]:
        why = f"{row['reason']} at {row['step']}" if row.get("reason") else ""
        lines.append(
            f"| {row['label']} {row['stage']} | {row['status']} | {row.get('attempt', '')} | {why} |"
        )
    if said["earlier_programs"]:
        lines += [
            "",
            "Ran with earlier programs than this report: " + ", ".join(said["earlier_programs"]) + ".",
        ]
    if done := [row for row in said["stages"] if row.get("again")]:
        lines += ["", "Done again without being asked for:", ""]
        for row in done:
            held = row["again"] if isinstance(row["again"], dict) else {"": row["again"]}
            for why in dict.fromkeys(held.values()):
                items = ", ".join(item for item in held if item and held[item] == why)
                of = f" of {items}" if items else ""
                lines.append(f"- {row['label']} {row['stage']}{of}: {why}")
    lines += ["", "## Candidates", ""]
    if unbounded := said.get("unbounded"):
        lines += [
            "What it could save of a whole request is not known of "
            f"{', '.join(unbounded)}: each is taken up after those of which it is.",
            "",
        ]
    if not said["candidates"]:
        lines.append("No candidate came as far as being judged.")
    else:
        lines += ["| Candidate | Reached | Status | Goes to | Why |", "| --- | --- | --- | --- | --- |"]
        for item, held in sorted(said["candidates"].items()):
            last = held["history"][-1] if held["history"] else {}
            decided = said.get("decisions", {}).get("candidates", {}).get(item, {})
            why = decided.get("reason") or last.get("reason", "")
            if held.get("measured_earlier"):
                why += "; measured on a card, not compared in service"
            status = {PASSED: "passed", JUDGED: "judged", FAILED: "not judged"}[held["status"]]
            if why in NOT_DONE:
                status, why = "not done", NOT_DONE[why]
            lines.append(f"| {item} | {held['stage']} | {status} | {held['destination']} | {why} |")
        for item, held in sorted(said["candidates"].items()):
            if differs := held.get("numeric_difference"):
                lines += ["", f"{item}: {routing.left_open(differs)}"]
            if where := held.get("value_read"):
                lines += ["", f"{item}: {routing.reads_a_value(where)}"]
            if returns := held.get("writer_returns"):
                sent = f"the change went back to its writer {len(returns)} time(s)"
                lines += ["", f"{item}: {sent}: {'; then '.join(returns)}."]
            if to_write := held.get("to_write"):
                points = "; ".join(f"{one['contract']} {list(one['axes'].values())}" for one in to_write)
                lines += ["", f"{item}, points that still need a kernel: {points}."]
    for item, decision in sorted(said.get("decisions", {}).get("candidates", {}).items()):
        lines += ["", f"### {item}: {decision['destination'] or 'not judged'}", ""]
        if decision["reason"]:
            lines.append(f"Why: {decision['reason']}.")
        lines += [f"- {name}: {value}" for name, value in decision["rules"].items()]
        lines += [f"- measured: {line}" for line in decision.get("measured", ())]
        lines += [f"- memory: {line}" for line in decision.get("memory", ())]
        for _, _, key in SCHEMA_FILES:
            if place := said["candidates"].get(item, {}).get(key):
                lines.append(f"- {key.replace('_', ' ')}: {place}")
    if left := said.get("open"):
        lines += ["", "## Left to do, all rounds", ""]
        lines += ["| Candidate | Round | Goes to | Why | What says so, under next/ |"]
        lines += ["| --- | --- | --- | --- | --- |"]
        for entry in sorted(left, key=lambda e: (e["destination"], e["round"], e["candidate"])):
            files = ", ".join(held["path"] for _, held in sorted(entry.get("files", {}).items()))
            row = [entry["candidate"], str(entry["round"]), entry["destination"], entry["reason"], files]
            lines.append(f"| {' | '.join(row)} |")
    if following := said.get("next"):
        lines += ["", "## Next round", ""]
        if following["kind"] == "merge":
            kept_as = f"What was kept is commit {following['commit']} (next/next.diff)."
            if following.get("rehearsal"):
                lines.append(
                    f"{kept_as} A new sample is taken on it, after a person's record of yes in next/approval.json."
                )
            else:
                lines.append(f"{kept_as} No run goes on from it yet: {rounds.WHY_NOT_ON}.")
        elif following["kind"] == "continue":
            lines.append("Candidates are left over the limit: the same sample and list are gone on with.")
        else:
            lines.append(f"None: {following['why']}.")
        if "command" in following:
            lines += ["", f"    {following['command']}"]
    if said["interventions"]:
        lines += ["", "## What a person did", ""]
        for entry in said["interventions"]:
            extra = "".join(
                f", {name} {entry[name]}"
                for name in ("redo", "allowed_new_programs", "limits_added", "queue_s", "by", "why")
                if name in entry
            )
            lines.append(f"- {entry['at']}: {entry['what']}{extra}")
    return "\n".join(lines) + "\n"


def write(records, stages, ended, reached):
    said = collect(records, stages, ended, reached)
    state.write_json(records.out / "report.json", said)
    state.provider.put(records.out / "report.md", markdown(said))
    return said
