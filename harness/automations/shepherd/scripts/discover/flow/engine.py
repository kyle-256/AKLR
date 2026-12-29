"""Runs the stages in order, keeps their records and decides what a resumed run does again.

A resumed run is held to what it was started on: the configuration, the runner's file and the commit of its tree. A
change of any of them is another run. What it may spend is raised by a record a person hands to a resume (grant), and
by nothing else; the record stays in the run's. A change of this repository's programs is not: it is how a fault of ours is
fixed. It has to be allowed by name, what earlier programs left stays unless its stage says it no longer holds, or the
stage is one that costs nothing to do again (no model is asked and no machine), and the report says which stages ran
with earlier programs and what was done again. Nothing is taken over that changed since it was written.
"""

import contextlib
import json
import subprocess
import time
import traceback
import uuid
from pathlib import Path

from discover import endpoint, grant, provider
from discover.flow import report, rounds, state
from discover.flow.interface import DESTINATIONS, FAILED, JUDGED, PASSED, Outcome, Stop

# what a record can raise: what a run spends. Each of model's counts is raised by its own number
RAISED = ("machine_starts", "card_hours", "model")
# how a run ended, for whoever called: to the end with everything confirmed; stopped by a stage; not started; to the end
# with something left unconfirmed (a candidate no stage could judge, a restore nothing shows)
COMPLETE, STOPPED, REFUSED, UNFINISHED = 0, 1, 2, 3


class Refused(Exception):
    """This run cannot be gone on with as asked. Nothing was run and no record changed."""


class Context:
    """What a stage is given to work with."""

    def __init__(self, records, config, runner, runner_file, samples, fixed, fault=None):
        self.records, self.config, self.runner = records, config, runner
        self.runner_file, self.samples = str(runner_file), str(samples)
        self.fixed, self.fault = fixed, fault or {}  # fault: what a rehearsal is to break
        self.redo = set()  # the stages (and stage:item) this start was asked to run again
        # of a run on an authorization (discover.grant): it, its file and the file of the run's configuration
        self.grant, self.grant_file, self.config_file = None, None, None
        self.after = None  # what a later round takes over from the earlier ones (rounds.follow)
        self.out = records.out
        self.places = {}  # stage name: (index, stage)
        self.log = lambda text: print(text, flush=True)

    @property
    def rehearsal(self):
        return self.runner["rehearsal"]

    def admission(self):
        """What a job for a machine carries of the run's authorization, or None where the run has none."""
        if not self.grant_file:
            return None
        return {
            "path": str(self.grant_file),
            "run_id": self.records.run()["id"],
            "config": str(self.config_file),
            "runner": self.runner_file,
            "run": str(self.out),
        }

    def target(self):
        """The request a new sample is taken for, as discover.new_sample reads it. A sample that is to be taken again
        (--redo sample) is not looked for among the kept ones."""
        said = {name: self.config[name] for name in ("workload", "concurrency")}
        said["again"] = self.config["again"] or "sample" in self.redo
        if "aiter_stack" in self.config:
            said["aiter_stack"] = self.config["aiter_stack"]
        return said | {"sample": "new", "request": "flow"}

    def record(self, name):
        index, stage = self.places[name]
        return self.records.latest(index, stage)

    def output(self, name, output, item=None):
        """The path of an output of an earlier stage, of the run or of one candidate."""
        record, directory = self.record(name)
        if record is None:
            raise Stop("missing_stage", name, f"{name} left no record")
        entry = record["items"][item] if item is not None else record
        if item is not None:
            directory = directory.parent / f"attempt-{entry['attempt']}"
        return directory / entry["outputs"][output]["path"]

    def facts(self, name, item=None):
        record, _ = self.record(name)
        return (record["items"][item] if item is not None else record)["facts"]

    def items(self, name):
        """The table of an item stage: {item: its record}."""
        record, _ = self.record(name)
        return record["items"] if record else {}

    def limits(self):
        """The configuration's limits with what was added to them for this run."""
        limits = self.config["limits"]
        run = self.records.run() if self.records.run_file.is_file() else {}  # none yet: nothing was added
        for granted in run.get("grants", []):
            add = granted["add"]
            limits = limits | {name: limits[name] + add[name] for name in add if name != "model"}
            if "model" in add:
                raised = {name: held + add["model"].get(name, 0) for name, held in limits["model"].items()}
                limits = limits | {"model": raised}
        return limits

    def queue_s(self, configured):
        """How long the run waits for a machine to run its job: what its authorization gives, else what the last record
        that says so gave, else ``configured``."""
        if self.grant:
            return self.grant["queue_s"]
        run = self.records.run() if self.records.run_file.is_file() else {}
        return next((g["queue_s"] for g in reversed(run.get("grants", [])) if "queue_s" in g), configured)

    def model_used(self):
        """What the run, and the rounds before it, have asked of the model, from the ledgers that whoever asked left
        below the run: one that was killed is counted too."""
        carried = self.after["used"].get("model", {}) if self.after else {}
        used = {name: carried.get(name, 0) for name in self.config["limits"]["model"]}
        for ledger in self.out.rglob(LEDGER):
            if ledger.is_symlink() or not ledger.is_file():
                continue
            said = endpoint.spent_by(ledger)
            for name in used:
                if type(said.get(name)) in (int, float) and said[name] > 0:
                    used[name] += said[name]
        return used

    def model_budget(self, directory):
        """Write in ``directory`` a budget.json of what the run's limit leaves, for the program of a stage that asks a
        model, and return its path. Stop where nothing is left."""
        used = self.model_used()
        left = {name: limit - used[name] for name, limit in self.limits()["model"].items()}
        if spent := sorted(name for name, value in left.items() if value <= 0):
            said = f"the run's limit is used up: {', '.join(spent)}"
            raise Stop("limit_model_use", "asking a model", said)
        path = Path(directory) / "budget.json"
        state.write_json(path, left | {"weights": state.read_json(endpoint.LIMITS)["weights"]})
        return path

    @contextlib.contextmanager
    def machine(self, gpus, seconds, record):
        """One start of a machine of ``gpus`` cards for at most ``seconds``, counted against the run's limits. The most
        it may take is counted before it starts, so a run that dies keeps it, and what it held after. ``record`` is the
        file provider.run_on writes of this machine: where it shows that none was made (a request the provider refused,
        or one never sent), nothing stays counted; one that was made and never ran the job is a start and no card hours.
        ``seconds`` is the most it may run the job; waiting for it is not counted."""
        run = self.records.run()
        limits, used = self.limits(), run["used"]
        most = gpus * seconds / 3600
        if used["machine_starts"] + 1 > limits["machine_starts"]:
            said = f"{used['machine_starts']} of {limits['machine_starts']} starts used"
            raise Stop("limit_machine_starts", "asking for a machine", said)
        if used["card_hours"] + most > limits["card_hours"]:
            said = f"{used['card_hours']:.2f} of {limits['card_hours']} card hours used, this may take {most:.2f}"
            raise Stop("limit_card_hours", "asking for a machine", said)
        used["machine_starts"] += 1
        used["card_hours"] += most
        self.records.save_run(run)
        try:
            yield
        finally:
            run = self.records.run()
            if (held := provider.held_s(record)) is not None:
                run["used"]["card_hours"] += gpus * min(held, seconds) / 3600 - most
            elif provider.never_ran(record):
                run["used"]["card_hours"] -= most
            else:
                run["used"]["machine_starts"] -= 1
                run["used"]["card_hours"] -= most
            self.records.save_run(run)


def tree_commit(tree):
    done = subprocess.run(
        ["git", "-c", f"safe.directory={tree}", "-C", str(tree), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if done.returncode:
        raise Refused(f"the runner's AKLR checkout cannot be read: {done.stderr.strip()[:200]}")
    return done.stdout.strip()


def _done_entries(record):
    """``(outputs, attempt)`` of everything in a record that a later run would take over."""
    if "table" in record:
        for entry in record["items"].values():
            if entry["status"] in (PASSED, JUDGED):
                yield entry["outputs"], entry["attempt"]
    elif record["status"] == PASSED:
        yield record["outputs"], record["attempt"]


def _refusals(records, stages, programs, allow_new_programs):
    older = []
    for index, stage in enumerate(stages):
        record, directory = records.latest(index, stage)
        if record is None:
            continue
        for outputs, attempt in _done_entries(record):
            for name, output in outputs.items():
                path = directory.parent / f"attempt-{attempt}" / output["path"]
                if state.digest(path) != output["sha256"]:
                    raise Refused(f"{stage.name}: the output {name} changed since it was written: {path}")
        if record["programs"] != programs and any(True for _ in _done_entries(record)):
            older.append(stage.name)
    if older and not allow_new_programs:
        raise Refused(
            "this repository's programs changed since these stages ran: " + ", ".join(older) + ". Give "
            "--allow-new-programs to keep what they left, or --redo to run them again."
        )


def _outputs(directory, outputs):
    held = {}
    for name, path in outputs.items():
        path = Path(path)
        relative = path.relative_to(directory) if path.is_absolute() else path
        found = state.digest(directory / relative)
        if found is None:
            raise Stop("missing_output", "keeping the outputs", f"{name}: {directory / relative}")
        held[name] = {"path": relative.as_posix(), "sha256": found}
    return held


class _Attempt:
    def __init__(self, context, index, stage, programs, inputs):
        self.records = context.records
        number, self.directory = context.records.open_attempt(index, stage)
        self.started = time.time()
        self.record = {
            "schema": state.STAGE_SCHEMA,
            "stage": stage.name,
            "label": stage.label,
            "attempt": number,
            "status": "running",
            "level": None,
            "format": stage.format,
            "programs": programs,
            "inputs": inputs,
            "outputs": {},
            "facts": {},
            "reason": "",
            "step": "",
            "error": "",
            "started": state.now(),
            "seconds": None,
        }
        self.save()

    def save(self):
        self.record["seconds"] = round(time.time() - self.started, 1)
        state.write_json(self.directory / "stage.json", self.record)

    def passed(self):
        self.record["status"] = PASSED
        self.save()

    def unconfirmed(self, reason, error, step):
        self.record |= {
            "status": FAILED,
            "level": "unconfirmed",
            "reason": reason,
            "step": step,
            "error": error,
        }
        self.save()

    def stopped(self, reason, step, error):
        self.record |= {"status": FAILED, "level": "chain", "reason": reason, "step": step, "error": error}
        self.save()


# why a stage that costs nothing to do again is done again
OUTGROWN = "the programs changed since it was made, and doing it again asks no model and no machine"
# what a program that asks a model appends what it has used to (discover.endpoint.Budget.keep)
LEDGER = "model_use.jsonl"
# all of an earlier stage's word on a candidate that a later one may read: not only the files, what it said with them
READ = ("status", "destination", "reason", "outputs", "facts")


def _inputs(context, stage, earlier_items, item=None):
    """What a stage, or a stage for one item, reads: {stage/output or stage/facts: digest}."""
    found = {}
    for name in stage.needs:
        record, _ = context.record(name)
        if "table" in record:
            found[name] = state.digest_value(
                {key: [e[n] for n in READ] for key, e in record["items"].items()}
            )
            continue
        found[f"{name}/facts"] = state.digest_value(record["facts"])
        for output, held in record["outputs"].items():
            found[f"{name}/{output}"] = held["sha256"]
        if record.get("candidates") is not None:
            found[f"{name}/candidates"] = state.digest_value(record["candidates"])
    if item is not None:
        for name in earlier_items:
            entry = context.items(name)[item]
            found[f"{name}/facts"] = state.digest_value(entry["facts"])
            for output, held in entry["outputs"].items():
                found[f"{name}/{output}"] = held["sha256"]
    return found


def _whole(context, index, stage, programs, redo):
    previous, _ = context.records.latest(index, stage)
    inputs = _inputs(context, stage, ())
    again = ""
    if (
        previous
        and previous["status"] == PASSED
        and previous["format"] == stage.format
        and previous["inputs"] == inputs
        and stage.name not in redo
    ):
        if not (stage.free and previous["programs"] != programs):
            context.log(f"{stage.label} {stage.name}: kept from attempt {previous['attempt']}")
            return previous
        again = OUTGROWN
    attempt = _Attempt(context, index, stage, programs, inputs)
    said = f": {again}" if again else ""
    context.log(f"{stage.label} {stage.name}: attempt {attempt.record['attempt']}{said}")
    if again:
        attempt.record["again"] = again
    try:
        done = stage.run(context, attempt.directory)
        attempt.record["outputs"] = _outputs(attempt.directory, done.outputs)
        attempt.record["facts"] = done.facts
        if done.items is not None:
            attempt.record["candidates"] = list(done.items)
        if done.unconfirmed:
            attempt.unconfirmed(*done.unconfirmed, stage.name)
        else:
            attempt.passed()
    except Stop as stop:
        attempt.stopped(stop.reason, stop.step, stop.error)
    except Exception:  # a fault of the stage itself: nothing of it can be trusted
        attempt.stopped("crashed", stage.name, traceback.format_exc()[-4000:])
    except BaseException as error:
        attempt.stopped("interrupted", stage.name, type(error).__name__)
        raise
    return attempt.record


def _checked(outcome, item):
    if not isinstance(outcome, Outcome) or outcome.status not in (PASSED, JUDGED, FAILED):
        return Outcome(FAILED, "no_outcome", "judging", f"the stage gave no outcome for {item}")
    if outcome.status == JUDGED and outcome.destination not in DESTINATIONS:
        said = f"judged without a place to go: {outcome.destination!r}"
        return Outcome(FAILED, "no_destination", "judging", said)
    return outcome


def _made_by(records, index, stage, entry):
    """The programs a kept entry of an item stage was made with: those of the attempt that made it."""
    attempt = records.stage_directory(index, stage) / f"attempt-{entry['attempt']}"
    return state.read_json(attempt / "stage.json")["programs"]


def _by_item(context, index, stage, programs, redo, candidates, earlier):
    previous, _ = context.records.latest(index, stage)
    table = previous["items"] if previous and previous["format"] == stage.format else {}
    carried, todo, inputs, again = {}, [], {}, {}
    held = stage.hold(context, candidates)
    if not earlier:  # what an earlier round judged does not come in again
        held |= rounds.held(context, candidates)
    for item in candidates:
        inputs[item] = _inputs(context, stage, earlier, item)
        entry = table.get(item)
        asked = stage.name in redo or f"{stage.name}:{item}" in redo
        done = entry and entry["status"] in (PASSED, JUDGED) and entry["inputs"] == inputs[item] and not asked
        if done and bool(entry.get("held")) == (item in held):
            why = stage.stale(context, item, entry)
            if not why and stage.free and _made_by(context.records, index, stage, entry) != programs:
                why = OUTGROWN
            if why:
                again[item] = why
                todo.append(item)
                continue
            carried[item] = entry
        else:
            todo.append(item)
    if previous and previous["status"] == PASSED and not todo and set(table) == set(candidates):
        context.log(f"{stage.label} {stage.name}: kept from attempt {previous['attempt']}")
        return previous
    for why in dict.fromkeys(again.values()):
        items = ", ".join(item for item in again if again[item] == why)
        context.log(f"{stage.label} {stage.name}: done again for {items}: {why}")
    attempt = _Attempt(context, index, stage, programs, {})
    attempt.record |= {"table": True, "items": dict(carried)}
    if again:
        attempt.record["again"] = again
    number = attempt.record["attempt"]
    context.log(f"{stage.label} {stage.name}: attempt {number}, {len(todo)} to do, {len(carried)} kept")
    try:
        taken = [item for item in todo if item not in held]
        outcomes = stage.run(context, attempt.directory, taken) if taken else {}
        outcomes |= {item: held[item] for item in todo if item in held}
        for item in todo:
            outcome = _checked(outcomes.get(item), item)
            attempt.record["items"][item] = {
                "status": outcome.status,
                "reason": outcome.reason,
                "step": outcome.step,
                "error": outcome.error,
                "destination": outcome.destination,
                "outputs": _outputs(attempt.directory, outcome.outputs),
                "facts": outcome.facts,
                "inputs": inputs[item],
                "attempt": number,
                "held": item in held,
            }
        attempt.passed()
    except Stop as stop:
        attempt.stopped(stop.reason, stop.step, stop.error)
    except Exception:
        attempt.stopped("crashed", stage.name, traceback.format_exc()[-4000:])
    except BaseException as error:
        attempt.stopped("interrupted", stage.name, type(error).__name__)
        raise
    return attempt.record


def _grant(path, run, model):
    """The record at ``path`` that raises limits of ``run``: {"add": {limit: how much}, "by", "why"}, and perhaps
    "queue_s", how long the run waits for a machine from now on. Refused where it says anything else, or was counted
    before."""
    how = '{"add": {"machine_starts": 1, "card_hours": 5.5}, "by": "<who>", "why": "<why>"}'
    path = Path(path)
    try:
        if path.is_symlink():
            raise ValueError("it is a link")
        data = path.read_bytes()
        said = json.loads(data)
        add = said["add"]
        if set(said) - {"queue_s"} != {"add", "by", "why"} or not all(
            str(said[name]).strip() for name in ("by", "why")
        ):
            raise ValueError("it holds add, by and why, perhaps queue_s, and nothing else")
        if "queue_s" in said and (type(said["queue_s"]) is not int or not said["queue_s"] > 0):
            raise ValueError("queue_s is a whole number of seconds above nothing")
        counts = add.get("model", {})
        if not (add or "queue_s" in said) or set(add) - set(RAISED) or set(counts) - set(model):
            raise ValueError(f"it adds to {', '.join(RAISED)}, and of model to {', '.join(model)}")
        numbers = [(name, value) for name, value in add.items() if name != "model"] + list(counts.items())
        if (add and not numbers) or any(
            type(value) not in ((int, float) if name == "card_hours" else (int,)) or not value > 0
            for name, value in numbers
        ):
            raise ValueError("it adds numbers above nothing, whole ones but for card_hours")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise Refused(f"{path} raises no limit ({type(error).__name__}: {error}); one reads {how}") from error
    digest = state.digest_bytes(data)
    if held := next((one for one in run.get("grants", []) if one["sha256"] == digest), None):
        raise Refused(f"{path} was counted at {held['at']}: resume without it, or write another")
    return said | {"sha256": digest}


def _start(context, stages, fixed, resume, allow_new_programs, redo, programs, add_limits):
    records = context.records
    if records.run_file.exists():
        if not resume:
            raise Refused(f"{records.out} holds a run already: give --resume to go on with it")
        run = records.run()
        if "after" in run["fixed"] and "after" not in fixed:
            raise Refused(f"this run is a round after {run['after']['previous']}: give --after again")
        changed = [name for name, value in fixed.items() if run["fixed"].get(name) != value]
        if changed:
            raise Refused(
                f"the {', '.join(changed)} this run was started on changed: start a new run for them"
            )
        _refusals(records, stages, programs, allow_new_programs)
    else:
        if resume:
            raise Refused(f"there is no run to resume in {records.out}")
        if records.out.exists() and any(records.out.iterdir()):
            raise Refused(f"{records.out} is not empty")
        records.out.mkdir(parents=True, exist_ok=True)
        before = context.after["used"] if context.after else {}
        run = {
            "schema": state.RUN_SCHEMA,
            "id": uuid.uuid4().hex,  # of this run alone: a directory emptied and used again is another run
            "fixed": fixed,
            "used": {name: before.get(name, 0) for name in ("machine_starts", "card_hours")},
            "log": [],
        }
        if context.after:
            run |= {"round": context.after["round"], "carried": before}
            run["after"] = {name: context.after[name] for name in ("previous", "raised", "kind")}
    said = {"at": state.now(), "what": "resume" if resume else "start", "programs": programs}
    if add_limits:
        if context.grant:
            raise Refused("this run is held to its authorization: nothing is added to it")
        if not resume:
            raise Refused("limits are added to a run there is: give --resume with the record")
        granted = _grant(add_limits, run, context.config["limits"]["model"]) | {"at": said["at"]}
        run.setdefault("grants", []).append(granted)
        said |= {"limits_added": granted["add"], "by": granted["by"], "why": granted["why"]}
        said |= {name: granted[name] for name in ("queue_s",) if name in granted}
    if redo:
        said["redo"] = sorted(redo)
    if allow_new_programs:
        said["allowed_new_programs"] = True
    run["log"].append(said)
    records.save_run(run)


def run(stages, context, fixed, resume=False, allow_new_programs=False, redo=(), until=None, add_limits=None):
    """Runs or goes on with a run, up to the stage ``until`` where one is named; returns how it ended. Raises Refused
    before anything ran."""
    context.places = {stage.name: (index, stage) for index, stage in enumerate(stages)}
    redo = context.redo = set(redo)
    if unknown := {name.split(":")[0] for name in [*redo, *filter(None, [until])]} - set(context.places):
        raise Refused(f"there is no stage {', '.join(sorted(unknown))}")
    programs = state.programs_digest()
    _start(context, stages, fixed, resume, allow_new_programs, redo, programs, add_limits)
    if context.grant:
        try:
            grant.take(context.grant_file, context.records.run()["id"])
        except grant.Refused as error:
            raise Refused(str(error)) from error
    candidates, earlier, ended = [], [], COMPLETE
    for index, stage in enumerate(stages):
        if stage.per_item:
            record = _by_item(context, index, stage, programs, redo, candidates, earlier)
        else:
            record = _whole(context, index, stage, programs, redo)
        if record["status"] != PASSED and record["level"] == "unconfirmed":
            context.log(f"{stage.label} {stage.name}: not confirmed: {record['error']}")
            ended = UNFINISHED
        elif record["status"] != PASSED:
            context.log(f"stopped at {stage.label} {stage.name}: {record['reason']} ({record['step']})")
            ended = STOPPED
            break
        if stage.per_item:
            candidates = [item for item in candidates if record["items"][item]["status"] == PASSED]
            if any(entry["status"] == FAILED for entry in record["items"].values()):
                ended = UNFINISHED
            earlier.append(stage.name)
        elif record.get("candidates") is not None:
            candidates = record["candidates"]
        if stage.name == until:
            break
    run = context.records.run()
    run["used"]["model"] = context.model_used()
    context.records.save_run(run)
    try:
        rounds.write(context, ended == COMPLETE and index + 1 == len(stages))
    except rounds.Refused as error:
        context.log(f"the next round cannot be prepared: {error}")
        ended = UNFINISHED
    report.write(context.records, stages, ended, index + 1)
    return ended
