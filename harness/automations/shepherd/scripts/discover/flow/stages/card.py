"""⑧ The candidates that passed, on one machine and in one install: the card check of each (does it hit, are its errors
no larger than the engine's, does the memory still hold the load) and then the same workload with and without it. The
runner names the machine program (programs.card). It is given a job directory, the only thing of the run that goes to
the machine besides the tree:

    job.json                     {"candidates": {candidate: {name: path}}, "sample": {"manifest": path, "plan": path},
                                  "goal", "workload", "concurrency"}, every path relative to the job directory; with a
                                  candidate that is to be measured also "image_ref" (the image the machine runs, by
                                  digest) and "sites" {candidate: {contract: "module.Class.method"}}; "order" lists
                                  the candidates as ④ ranked them, the order the machine takes them in, "limit_s"
                                  is how many seconds from its start the machine's program may take, and "server_s" how
                                  long one server took with the workload at it when the sample was taken
    inputs/<candidate>/...       "patch", "record" (of the review), "triage"; "chain" (from ⑦), "measured" and
                                  "measure_plan" (from ⑥) are directories, of which the files of SENT alone are sent
    inputs/sample/...            the sample's capture/manifest.json and plan.json, and as "server_log" the log of the
                                 server it was taken of (a rehearsal's stand-in sample has none); where the sample is
                                 of a model the runner registers, "registered": registration/registered.yaml, and
                                 below it the recipe files it names, where it names them

A provider of machines also finds "job_dir", "tree" and "gpus" in the job it starts. The program writes below its out
directory:

    isolation_check.json     {"passed": bool, "checks": {...}, "stand_in": bool}, before any server is started
    card/<candidate>.json    {"patch_sha256", "hit": {"served": bool, "evidence"}, "precision": {"above_native": bool},
                              "vram": {"fits": bool or null, "steady_gb", "peak_gb", "kv_left_gb", "kv_needed_gb",
                                       "why_not", "unproven", "notes"}, "stand_in"}
    compare/<candidate>.json a results.json of `python3 -m workload measure` with versions A (as sampled) and B (A and
                             this candidate alone), and "candidate": {"patches": [sha256], "schemas": {tree path:
                             sha256}}
    combined.json            the same with every candidate that gained on its own in B, where two or more did
    measured/<candidate>/    of a candidate with a "measure_plan", which has no patch: the results.json of
                             supplement/measure.py run and its accepted/. Where a file was accepted,
                             card/<candidate>.json is as above without "patch_sha256", with "schemas": {tree path:
                             sha256} of the accepted files, which B holds instead of the tree's
    card/<candidate>.json    {"not_run": why, "stand_in"} of one the machine did not start, having no time left for the
                             whole of it: it is not judged, and nothing else of it is written
    stopped.json             {"why", "stand_in"}, where the program stopped before its end; with "card_broke" where
                             a card of the job was found broken
    card/<candidate>.json    also "card_broke": {"why", "suspect"} where a card was found broken after it: a suspect
                             record may be of the broken card and is not judged
    records/<run>/           the small files (json, jsonl, log) of each shut-in run, whatever came of it

Nothing is taken from the machine on its word but these records; this stage and the next judge them. A candidate is
judged on what was looked at: where a schema file of its plan has no result or says "not_measured", or the card check
could not decide one of its questions or never compared its numbers, it is not judged and --resume runs it again.
"""

import hashlib
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path

from discover import provider
from discover.flow import checkimage, gate, state
from discover.flow.interface import FAILED, JUDGED, PASSED, ItemStage, Outcome, Stop
from discover.flow.stages.analyse import ranked

SECONDS = {"start": 1800, "card": 14400}
# of a results.json an earlier attempt brought back, the most that is read
RESULTS_BYTES = 4 * 1024 * 1024
# of the card's seconds, those that are not the program's: what a machine does before it starts it, and what a provider
# takes off at the end to bring the records back
AROUND_S = 900
# What a candidate's earlier stages left that the machine is sent: (stage, output, files). None: the output is one file.
# A directory is never sent whole, it also holds what agents said and were told, logs and the ledgers the run's model
# use is counted from: only what card/plan.py reads of it goes, and the first of its files has to be there.
CHAIN = ("summary.json", "handoff/*/index.json", "handoff/*/*/case.json", "write/*/plugin.patch")
CHAIN += ("write/*/verify.json", "write/*/verify_built.json")
SENT = (
    ("patch", "patch", None),
    ("patch", "measured", ("results.json", "accepted/**/*.json")),
    ("patch", "measure_plan", ("plan.json", "server.json", "schemas/**/*.json")),
    ("review", "record", None),
    ("triage", "triage", None),
    ("verify", "chain", CHAIN),
)
COLLECTING = "collecting the card job's inputs"


def bring(source, target, files=None):
    """``source``, a file of the run, or of a directory of it the ``files`` named by their patterns, copied into what
    the machine is sent. Links are refused: what one points at is not part of the run."""
    source = Path(source)
    if not source.exists() and not source.is_symlink():
        raise Stop("missing_input", COLLECTING, f"{source} is not there")
    if files is None:
        found = [(source, target)]
    else:
        if not (source / files[0]).is_file():
            raise Stop("missing_input", COLLECTING, f"{source / files[0]} is not there")
        matched = sorted({path for pattern in files for path in source.glob(pattern)})
        found = [(path, target / path.relative_to(source)) for path in matched]
    for path, place in found:
        within = [path, *path.parents[: len(path.relative_to(source).parts)]]
        if any(one.is_symlink() for one in within) or not path.is_file():
            raise Stop("link_in_inputs", COLLECTING, f"{path} is a link, below one, or no file")
        place.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, place)


def bring_registration(source, target):
    """The registration file, and the recipe files it names, which are read from beside it: below ``target``'s
    directory they stand where they stood below ``source``'s."""
    import yaml  # the benchmarks' own dependency, asked for only where a model is registered

    bring(source, target)
    try:
        said = yaml.safe_load(target.read_text())
        named = [
            Path(recipe["file"]) for model in said["models"].values() for recipe in model["recipes"].values()
        ]
    except (yaml.YAMLError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise Stop("bad_registration", COLLECTING, f"{source}: {type(error).__name__}: {error}") from error
    for name in named:
        found = source.parent / name
        if name.is_absolute() or ".." in name.parts or found.resolve() != source.parent.resolve() / name:
            said = f"{source} names the recipe {name}, which is not a file of its own directory, so it cannot be sent"
            raise Stop("bad_registration", COLLECTING, said)
        bring(found, target.parent / name)


def read(path):
    """A record the machine wrote, or None."""
    if not path.is_file() or path.is_symlink():
        return None
    try:
        said = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError):
        return None
    return said if isinstance(said, dict) else None


def stopped(machine):
    """Why the machine program stopped before its end, as far as it said; else ""."""
    said = read(machine / "stopped.json")
    return str(said.get("why", ""))[:500] if said else ""


def faulted_in(stage):
    """The kernels that ended a measurement in an earlier attempt of ⑧, whose records are below ``stage``, as
    measure.kernel_at names them, in order. One ends it where its row says it crashed, or that it was begun and no more.
    Records made before a row was written for every entry stop short of the plan: the next entry is where they ended."""
    from discover.supplement import measure

    found = set()
    for results in stage.glob("attempt-*/machine/measured/*/results.json"):
        attempt = results.parents[3]
        plan = attempt / "job/inputs" / results.parent.name / "measure_plan/plan.json"
        try:
            if results.is_symlink() or results.stat().st_size > RESULTS_BYTES:
                continue
            rows, entries = json.loads(results.read_text()), json.loads(plan.read_text())["entries"]
            ended = [row for row in rows if "crash" in row or "begun" in row]
            ended += entries[len(rows) : len(rows) + 1]
            found |= {measure.kernel_at(one) for one in ended}
        except (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError):
            continue  # what cannot be read orders nothing
    return sorted(map(list, found))


def server_seconds(baseline):
    """How long one server took with the workload driven at it, by the repetitions of the Baseline in the file
    ``baseline``: the longest of them; None where it does not say."""
    try:
        said = json.loads(Path(baseline).read_bytes())["repetitions"]
        took = [
            (
                datetime.fromisoformat(r["finished_at"]) - datetime.fromisoformat(r["started_at"])
            ).total_seconds()
            for r in said
        ]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return round(max(took)) if took and max(took) > 0 else None


# of a question of the card check: it came to no verdict, or a kernel served and its numbers were not compared
NOT_COMPARED = ("undecided", "wired_numbers_unchecked")


def not_compared(said):
    """Why the card check of the card record ``said`` compared nothing for one of its questions, else ""."""
    hit = said.get("hit")
    evidence = hit.get("evidence") if isinstance(hit, dict) else None
    if not isinstance(evidence, dict):
        return ""
    # a patch's record holds its one verdict, a measurement's one per question
    for one in [evidence] if "outcome" in evidence else evidence.values():
        if isinstance(one, dict) and one.get("outcome") in NOT_COMPARED:
            why = one.get("why")
            why = why if isinstance(why, str) else "; ".join(map(str, why or ()))
            return f"{one['outcome']}: {why}"[:500]
    return ""


# why nothing was accepted, the first of these any schema file says: the reason of the candidate
NOT_ACCEPTED = (
    ("did_not_run", "measure_did_not_run"),
    ("error", "precision"),
    ("speed", "kernel_not_faster"),
    ("crashed", "kernel_crashed"),
)


def measured(plan_dir, returned, schemas):
    """``(status, reason, detail, facts)`` of what the machine brought back of a measurement. ``plan_dir``: the plan as
    this run keeps it; ``returned``: the machine's results.json and accepted files; ``schemas``: {tree path: digest} of
    what its card record says B held. An accepted file has to be the frozen one with new numbers in the rows that were
    compared and nowhere else, each of them passed. Where no file was accepted the candidate ends here."""
    results_file = returned / "results.json"
    if (
        any(one.is_symlink() for one in (results_file, returned, returned.parent))
        or not results_file.is_file()
    ):
        return FAILED, "no_measurement", "the machine brought back no results of the measurement", {}
    try:
        entries = json.loads((plan_dir / "plan.json").read_bytes())["entries"]
        results = json.loads(results_file.read_bytes())
        by_schema = {one["schema"]: one for one in results}
        if len(by_schema) != len(results) or set(by_schema) - {one["schema"] for one in entries}:
            raise ValueError("the results are not of the plan's schema files")
        said = [
            {name: one.get(name) for name in ("contract", "rows", "suggested", "failed", "why")}
            for one in results
        ]
        accepted = {name: one["accepted"] for name, one in by_schema.items() if one.get("accepted")}
        faults = [
            fault
            for entry in entries
            if entry["schema"] in accepted
            for fault in accepted_faults(plan_dir, returned, entry, accepted[entry["schema"]])
        ]
        digests = {name: one["sha256"] for name, one in accepted.items()}
        failed = {one.get("failed") for one in results}
        # A kernel that took its process down has had its answer where the card was then seen to be sound in a new
        # process: "card_sound". With no word of that, it may be the card that failed and the candidate is not judged.
        if "did_not_run" in failed and all(
            one.get("card_sound") is True for one in results if one.get("failed") == "did_not_run"
        ):
            failed = failed - {"did_not_run"} or {"crashed"}
        whys = "; ".join(str(one.get("why", "")) for one in results)[:2000]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        return FAILED, "measurement_record", f"{type(error).__name__}: {error}", {}
    facts = {"measure": said}
    if faults:
        return FAILED, "measurement_record", "; ".join(faults)[:2000], facts
    # a kernel that raised or crashed was tried and did not run; one never reached says nothing of the candidate
    if left := len(entries) - len(results) + sum(one.get("failed") == "not_measured" for one in results):
        why = f"{left} of {len(entries)} schema files were not measured"
        return FAILED, "measure_incomplete", f"{why}; {whys}"[:2000] if whys else why, facts
    if digests:
        if schemas != digests:
            why = "the card record does not say B held exactly the accepted files"
            return FAILED, "measurement_record", why, facts
        return PASSED, "", "", facts | {"schemas": digests}
    reason = next((reason for name, reason in NOT_ACCEPTED if name in failed), None)
    if reason is None:
        if failed != {"baseline"}:
            return FAILED, "measurement_record", "a result does not say why it is not accepted", facts
        reason = "baseline_not_same"
    return (FAILED if reason == "measure_did_not_run" else JUDGED), reason, whys, facts


def accepted_faults(plan_dir, returned, entry, said):
    """What keeps one accepted file from being taken."""
    from discover.card.plan import frozen_of

    name = entry["schema"]
    # the names are the plan's own: nothing a machine wrote is taken as a path
    if said.get("file") != name or said.get("tree") != name:
        return [f"{name}: the accepted file is not named as the frozen one is"]
    path = returned / "accepted" / name
    within = [path, *path.parents[: len(path.relative_to(returned).parts)]]
    if any(one.is_symlink() for one in within) or not path.is_file():
        return [f"{name}: the accepted file is a link, below one, or not there"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != said.get("sha256"):
        return [f"{name}: the accepted file is not the one the result names"]
    if faults := frozen_of(plan_dir, name, data)[1]:
        return faults
    won = said.get("rows")
    if not won or any(axes not in entry["rows"] for axes in won):
        return [f"{name}: the result does not say which of the compared rows it is accepted for"]
    before = json.loads((plan_dir / "schemas" / name).read_bytes())["workloads"]
    for old, new in zip(before, json.loads(data)["workloads"], strict=True):
        if old["axes"] not in entry["rows"] and old != new:
            return [f"{name}: a row whose errors were not compared changes at {old['axes']}"]
        if old["axes"] in entry["rows"] and old["axes"] not in won and old != new:
            return [f"{name}: a row it is not accepted for changes at {old['axes']}"]
        if old["axes"] in won and new.get("accuracy") != "passed":
            return [f"{name}: a compared row is not passed at {old['axes']}"]
    return []


class Card(ItemStage):
    name, label, needs = "card", "⑧", ("sample",)

    def run(self, context, out, items):
        command = context.runner["programs"].get("card")
        if not command:
            raise Stop("not_connected", "card", "the runner's configuration names no card program")
        job = self._collect(context, out / "job", items)
        if late := faulted_in(out.parent):
            for plan in job.glob("inputs/*/measure_plan"):
                state.write_json(plan / "faulted.json", late)
        # before a machine is had and counted: what it would refuse that needs no card to see
        if not context.rehearsal and (refused := gate.faults(context.runner["tree"], job)):
            step = "holding the job to what the machine holds it to"
            raise Stop("machine_would_refuse", step, "; ".join(refused)[:3000])
        machine = out / "machine"
        record, said = self._on_a_machine(context, out, machine, command, job)
        if record is None:
            return {item: Outcome(FAILED, "machine", "the card job", said) for item in items}
        isolation = read(machine / "isolation_check.json")
        if not isolation or isolation.get("passed") is not True:
            said = json.dumps(isolation)[:500] if isolation else "the machine wrote no isolation check"
            said += f": {why}" if (why := stopped(machine)) else ""
            raise Stop("isolation", "the machine's isolation check", said)
        if isolation.get("stand_in") and not context.rehearsal:
            raise Stop("stand_in", "the machine's isolation check", "a stand-in's record in a real run")
        return {item: self._judge(context, machine, item, record) for item in items}

    def _collect(self, context, directory, items):
        """Make the job directory and return it."""
        kept = Path(state.read_json(context.output("sample", "entry"))["sha256"]).parent
        sample = {}
        for name, source in (("manifest", kept / "capture/manifest.json"), ("plan", kept / "plan.json")):
            sample[name] = f"inputs/sample/{name}.json"
            bring(source, directory / sample[name])
        # the machine holds its own server to the tree core this one took, which only the log says
        log = kept / "capture/server/server.log"
        if log.is_file() or not context.rehearsal:
            sample["server_log"] = "inputs/sample/server.log"
            bring(log, directory / sample["server_log"])
        if state.read_json(kept / "capture/manifest.json").get("registered"):
            # the sample holds what was taken of the registration, the machine resolves the workload from the file
            if not (registration := context.runner.get("registered")):
                said = "the sample is of a registered model, and the runner's configuration names no registration"
                raise Stop("missing_input", COLLECTING, said)
            sample["registered"] = "inputs/sample/registration/registered.yaml"
            bring_registration(Path(registration), directory / sample["registered"])
        candidates = {}
        for item in items:
            candidates[item] = {}
            for stage, name, files in SENT:
                if name in context.items(stage)[item]["outputs"]:
                    candidates[item][name] = f"inputs/{item}/{name}"
                    bring(context.output(stage, name, item), directory / candidates[item][name], files)
        said = {"candidates": candidates, "sample": sample, "goal": context.config["goal"]}
        said["order"] = ranked(context, candidates) if candidates else []
        # from its own start on, for what it has no time left for to be left out rather than cut off. ① stops a real run
        # whose seconds leave the program none; a rehearsal's then says no limit
        if (left := (SECONDS | context.runner["limits_s"])["card"] - AROUND_S) > 0:
            said["limit_s"] = left
        if took := server_seconds(kept / "baseline_results.json"):
            said["server_s"] = took
        said |= {name: context.config[name] for name in ("workload", "concurrency")}
        if measuring := [item for item, sent in candidates.items() if "measure_plan" in sent]:
            said["image_ref"] = checkimage.image_ref(context)
            said["sites"] = {item: context.items("patch")[item]["facts"]["sites"] for item in measuring}
        state.write_json(directory / "job.json", said)
        return directory

    def _on_a_machine(self, context, out, machine, command, job_dir):
        # the sample's number of cards, which ① held the configuration to; a run that has none asks for no machine
        gpus = context.facts("preflight").get("gpus")
        if not gpus:
            raise Stop("no_card_count", "asking for a machine", "① recorded no number of cards of the sample")
        limits = SECONDS | context.runner["limits_s"]
        for go in (1, 2):
            if machine.exists():
                machine.rename(out / f"machine-failed-{go - 1}")
            machine.mkdir()
            job_file = job_dir / "job.json"
            words = {"python": sys.executable, "job": str(job_file), "out": str(machine)}
            words["tree"] = context.runner["tree"]
            # where these programs are: a runner names the card program in the checkout the run is made with
            words["scripts"] = str(Path(__file__).resolve().parents[3])
            job = {
                "name": f"flow-card-{go}",
                "command": [word.format(**words) for word in command],
                "out": str(machine),
                "plan": str(job_file),
                "job_dir": str(job_dir),
                "tree": context.runner["tree"],
                "gpus": gpus,
                "run_s": math.ceil(limits["card"]),
            }
            if admission := context.admission():
                job["grant"] = admission
            record = {"provider": context.runner["provider"], "stand_in": context.rehearsal}
            settings = context.runner.get("provider_settings", {})
            asked = out / f"machine-{go}.json"
            with context.machine(gpus, job["run_s"], asked):
                try:
                    machines = provider.load(context.runner["provider"], settings)
                    poll = context.runner.get("poll_s", 5.0)
                    provider.run_on(machines, job, record, asked, context.queue_s(limits["start"]), poll)
                    return record, ""
                except provider.MachineError as error:
                    context.log(f"the card machine failed: {error} {record.get('why', '')}".rstrip())
                    if go == 1 and provider.never_ran(asked):
                        context.log("the machine never ran the job: one more is asked for")
                        continue
                    if provider.held_s(asked) is None:  # none was made, or none ran the job
                        raise Stop("machine_not_made", "asking for a machine", str(error)) from error
                    return None, f"the machine failed: {error}"  # it ran the job: this run asks for no other
        raise AssertionError("unreachable")

    def _judge(self, context, machine, item, record):
        said = read(machine / f"card/{item}.json")
        outputs = {}
        for name, path in (("card", f"card/{item}.json"), ("compare", f"compare/{item}.json")):
            if (machine / path).is_file() and not (machine / path).is_symlink():
                outputs[name] = f"machine/{path}"
        if (machine / "combined.json").is_file():
            outputs["combined"] = "machine/combined.json"
        facts = {"machine_gone": bool(record.get("gone_verified"))}
        if said and "server_stopped" in said:
            facts["server_stopped"] = said["server_stopped"] is True
        if said is None or "card" not in outputs:
            reason = (
                "card_broke" if (read(machine / "stopped.json") or {}).get("card_broke") else "no_card_record"
            )
            return Outcome(FAILED, reason, "the card check", stopped(machine), facts=facts)
        if said.get("stand_in") and not context.rehearsal:
            return Outcome(FAILED, "stand_in", "the card check", "a stand-in's record", facts=facts)
        if broke := said.get("card_broke"):
            why = str(broke.get("why"))[:500] if isinstance(broke, dict) else "the card is broken"
            if not isinstance(broke, dict) or broke.get("suspect") is not False:  # --resume runs it again
                return Outcome(FAILED, "card_broke", "the card check", why, facts=facts)
            facts["card_broke_later"] = why
        if said.get("not_run"):  # not judged: --resume runs it again
            return Outcome(FAILED, "no_time", "the card check", str(said["not_run"])[:500], facts=facts)
        if "measure_plan" in context.items("patch")[item]["outputs"]:
            plan_dir = context.output("patch", "measure_plan", item)
            status, reason, detail, found = measured(
                plan_dir, machine / "measured" / item, said.get("schemas")
            )
            facts |= found
            if status == FAILED:
                return Outcome(FAILED, reason, "reading the measurement", detail, facts=facts)
            outputs["measured"] = f"machine/measured/{item}"
            if status == JUDGED:
                destination = "cannot_judge" if reason == "baseline_not_same" else "rolled_back"
                return Outcome(
                    JUDGED,
                    reason,
                    "the measurement",
                    detail,
                    destination=destination,
                    outputs=outputs,
                    facts=facts,
                )
        patch = context.items("patch")[item]["outputs"].get("patch")
        if patch and said.get("patch_sha256") != patch["sha256"]:
            return Outcome(
                FAILED, "other_patch", "the card check", "the record is of another patch", facts=facts
            )
        if why := not_compared(said):
            return Outcome(FAILED, "card_undecided", "the card check", why, facts=facts)
        try:
            found = {
                "hit": said["hit"]["served"] is True,
                "precision": said["precision"]["above_native"] is False,
                # None: not made out, which is neither held nor failed
                "vram": None if said["vram"]["fits"] is None else said["vram"]["fits"] is True,
            }
        except (KeyError, TypeError) as error:
            return Outcome(FAILED, "card_record", "reading the card record", f"{error}", facts=facts)
        facts |= {"rules": found, "vram": said["vram"]}
        for rule, reason in (("hit", "not_hit"), ("precision", "precision"), ("vram", "memory")):
            if found[rule] is False:
                return Outcome(
                    JUDGED,
                    reason,
                    "the card check",
                    destination="rolled_back",
                    outputs=outputs,
                    facts=facts,
                )
        if "compare" not in outputs:
            return Outcome(FAILED, "no_comparison", "the workload with and without it", facts=facts)
        if found["vram"] is None:
            why = (
                "; ".join(map(str, said["vram"].get("unproven") or ()))
                or "no reading of the memory was judged"
            )
            return Outcome(
                FAILED, "memory_unproven", "the memory with and without it", why[:500], facts=facts
            )
        return Outcome(PASSED, outputs=outputs, facts=facts)
