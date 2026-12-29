"""⑥ For each candidate that goes on: the plugin change and its tests, written and checked without a card by the chain
(patch/chain.py over the run's own pack and diagnosis). A change may touch aklr/plugins/ and tests/ alone; this is held
here whoever wrote it. A candidate that only lacks a measurement gets no change: the plan it is measured by is made
instead (flow/measure.py).

The runner's "check" says how the check is run: {"gate": words of a command that starts a check program only where the
files that make its sandbox are a reviewed version, given the scripts directory, the program and its arguments;
"image": a directory with rootfs/, config.json and manifest.json of the serving image, or one that holds several, of
which the run takes the one its workload is served on (flow/checkimage.py); "aiter_repo", "target_python", "parallel":
optional, and "image_ref", another name for the image of the card's machine, as name@sha256:… (default: the
sample's)}.
Before any agent is asked, the gate has to take those files and the sandbox has to hold on this machine
(flow/boundary.py).

The questions that one change answers are one chain. A chain that ended is kept: a later attempt takes it as it was
left and asks no model again, unless --redo names this stage or one of its questions.

Outputs of a candidate that passed: "patch" (plugin.patch), "chain" (what the card reads of a chain, for this candidate
alone) and "boundary" (boundary.json). Of one that is to be measured: "measure_plan".
"""

import concurrent.futures
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from discover import sandbox
from discover.flow import checkimage, measure, rehearse, routing, state
from discover.flow.interface import FAILED, JUDGED, PASSED, ItemStage, Outcome, Stop
from discover.flow.stages.analyse import ranked, under_floor
from discover.patch import write

SCRIPTS = Path(__file__).resolve().parents[3]
FLOW = Path(__file__).resolve().parents[1]
CARD_PLAN = Path(__file__).resolve().parents[2] / "card/plan.py"
# the ways a question ends that leave no change to go on with
NO_PATCH = ("nothing_written", "does_not_apply", "condition_removed", "reason_unknown")
CHECKED = ("plugin.patch", "verify.json", "verify_built.json")
PARALLEL = 3
CHAIN_SECONDS = 6 * 3600  # of one change: its writer, its builders and every check
IMAGE_REF = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")  # as supplement/measure.py takes it


def scope_faults(tree, patch):
    """Why ``patch`` may not go on: card/plan.py's own rule for what gets a card."""
    spec = importlib.util.spec_from_file_location("card_plan", CARD_PLAN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.patch_faults(Path(tree), Path(patch))


def check_faults(runner):
    """What the runner's "check" lacks, a sentence each; [] where ⑥ has what it needs to start the check. Nothing is run:
    whether the guard list takes the sandbox's files and its boundary holds is asked when ⑥ starts."""
    check = runner.get("check")
    if not isinstance(check, dict):
        return ['it needs "gate", a command, and "image", a directory']
    faults = []
    gate, image = check.get("gate"), check.get("image")
    if not (isinstance(gate, list) and gate and all(isinstance(word, str) for word in gate)):
        faults.append('it needs "gate", a command as a list of words')
    if not isinstance(image, str):
        faults.append('it needs "image", a directory')
    else:
        held = checkimage.directories(image) or [Path(image)]  # the one unpacked image, or those it holds
        if not any((one / "rootfs").is_dir() and (one / "config.json").is_file() for one in held):
            there = {
                "rootfs": Path(image, "rootfs").is_dir(),
                "config.json": Path(image, "config.json").is_file(),
            }
            faults += [f'"image" has no {name}' for name, held in there.items() if not held]
    ref = check.get("image_ref")
    if ref and not (isinstance(ref, str) and IMAGE_REF.fullmatch(ref)):
        faults.append('"image_ref" does not name an image by its digest, as name@sha256:…')
    repo, parallel = check.get("aiter_repo"), check.get("parallel", PARALLEL)
    if repo and not (isinstance(repo, str) and Path(repo).is_dir()):
        faults.append('"aiter_repo" is not a directory')
    if check.get("target_python") and not isinstance(check["target_python"], str):
        faults.append('"target_python" is not a command')
    if type(parallel) is not int or parallel < 1:
        faults.append('"parallel" is not a number of chains, 1 or more')
    return faults


def settings(context):
    """The runner's "check", its "image" the one unpacked image that serves this run's workload (flow/checkimage.py)
    and its "image_ref" that workload's."""
    if faults := check_faults(context.runner):
        raise Stop("check_not_configured", 'reading the runner\'s "check"', "; ".join(faults))
    check = context.runner["check"]
    if held := checkimage.held_to(context):
        directory, _ = checkimage.choose(check["image"], held["image_ref"], held["aiter"])
        check = check | {"image": str(directory), "image_ref": held["image_ref"]}
    return check


def command_of(check, *words):
    """The command that starts a program of discover/patch behind the guard list."""
    gate = [sys.executable if word == "{python}" else word for word in check["gate"]]
    return [*gate, str(SCRIPTS), *words]


def hold_the_sandbox(check, out):
    """Stop unless the guard list takes the sandbox's files and its boundary holds here: ``out``/boundary.json."""
    done = subprocess.run(
        command_of(check, "verify.py", "--help"), capture_output=True, text=True, timeout=600
    )
    if done.returncode:
        said = (done.stderr or done.stdout).strip()[-1500:]
        raise Stop("guard_changed", "checking the guard list", said)
    record = out / "boundary.json"
    command = [sys.executable, "-I", "-B", str(FLOW / "boundary.py"), "--image", check["image"]]
    done = subprocess.run([*command, "--out", str(record)], capture_output=True, text=True, timeout=900)
    if done.returncode or not record.is_file() or state.read_json(record).get("passed") is not True:
        said = (done.stdout + done.stderr).strip()[-1500:]
        raise Stop("boundary_failed", "testing the sandbox's boundary", said)


def hold_the_guard_list(check):
    """Stop unless the guard list takes the files of both checks that run without a card."""
    for program in ("verify.py", "native_check.py"):
        done = subprocess.run(
            command_of(check, program, "--help"), capture_output=True, text=True, timeout=600
        )
        if done.returncode:
            said = (done.stderr or done.stdout).strip()[-1500:]
            raise Stop("guard_changed", "checking the guard list", said)


def hold_the_measurement(check):
    """Stop unless the guard list takes the files of the check a measurement plan is made with."""
    done = subprocess.run(
        command_of(check, "native_check.py", "--help"), capture_output=True, text=True, timeout=600
    )
    if done.returncode:
        said = (done.stderr or done.stdout).strip()[-1500:]
        raise Stop("guard_changed", "checking the guard list", said)


def files_of(chain):
    """{path below ``chain``: sha256} of what a later stage or the card reads of it."""
    found = [
        chain / "summary.json",
        *chain.glob("handoff/*/index.json"),
        *chain.glob("handoff/*/*/case.json"),
    ]
    found += [path for name in CHECKED for path in chain.glob(f"write/*/{name}")]
    found += chain.glob("kernel/*/target/report.json")
    return {
        path.relative_to(chain).as_posix(): state.digest(path)
        for path in sorted(found)
        if path.is_file() and not path.is_symlink()
    }


def kept(out, key):
    """The chain of the last attempt that started one for the same change, where it ran to its end and its files are as
    it left them. An older one is not taken in its place: the last one was started for a reason."""
    started = out.parent.glob(f"attempt-*/groups/{key[:16]}")
    last = max(started, key=lambda one: int(one.parents[1].name.split("-")[-1]), default=None)
    if last is None:
        return None
    try:
        said = state.read_json(last / "done.json")
    except (OSError, ValueError):
        return None
    chain = last / "chain"
    return chain if said.get("key") == key and said.get("files") == files_of(chain) else None


def refused(chain):
    """How many requests of the chain's writers and builders the run's limit on the model turned away."""
    records = (chain / name for name in ("write/rows.json", "calls/builds.json"))
    return sum(
        (state.read_json(path).get("model_use") or {}).get("refused") or 0
        for path in records
        if path.is_file()
    )


def ran(command, log, seconds):
    """The exit code of ``command`` run below a reaper, or None past ``seconds``; all of it ends with this call."""
    env = os.environ | {"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
    with open(log, "xb") as said:
        process = subprocess.Popen(
            [str(word) for word in sandbox.reaped(command)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=said,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=seconds)
        except BaseException as error:
            sandbox.end(process)
            if isinstance(error, subprocess.TimeoutExpired):
                return None
            raise


class Job:
    """What every chain of one attempt is run on."""

    def __init__(self, context, check, out):
        self.context, self.check, self.out = context, check, out
        self.job = context.output("discover", "candidates").parent / "job"
        self.capture = state.read_json(context.output("sample", "entry"))["capture"]
        self.tree = context.runner["tree"]
        image = Path(check["image"])
        self.image = {name: state.digest(image / name) for name in ("config.json", "manifest.json")
                      if (image / name).is_file()}  # fmt: skip

    def key(self, cases):
        """Of a change: everything its chain is given. ``cases``: {handoff id: the case's directory}."""
        said = {
            hid: [state.digest(case / "case.json"), state.digest(case / "target.json")]
            for hid, case in cases.items()
        }
        asked = {"cases": said, "tree": self.context.fixed["tree"], "image": self.image}
        return state.digest_value(asked | {"capture": self.capture, "aiter": self.check.get("aiter_repo")})

    def chain(self, members, cases, share, again):
        """``(the chain's directory, None)`` of one change, or ``(None, why there is none)``. ``share``: how many
        chains split what the run may still ask of the model. ``again``: the run was asked to redo it."""
        key = self.key({hid: cases[hid] for hid in members})
        if not again and (chain := kept(self.out, key)):
            self.context.log(f"⑥ patch: {members[0]} taken from an earlier attempt")
            return chain, None
        here = self.out / "groups" / key[:16]
        here.mkdir(parents=True)
        budget = self.context.model_budget(here)
        left = state.read_json(budget)
        state.write_json(budget, {k: v if k == "weights" else v // share for k, v in left.items()})
        words = ["chain.py", "--capture", self.capture, "--pack", str(self.job / "pack")]
        words += ["--run", str(self.job / "run"), "--tree", self.tree, "--image", self.check["image"]]
        words += [
            "--out",
            str(here / "chain"),
            "--budget",
            str(budget),
            "--parallel",
            "1",
            "--only",
            *members,
        ]
        for option, name in (("--aiter-repo", "aiter_repo"), ("--target-python", "target_python")):
            words += [option, self.check[name]] if self.check.get(name) else []
        log = here / "chain.log"
        code = ran(command_of(self.check, *words), log, CHAIN_SECONDS)
        if code != 0 or not (here / "chain/summary.json").is_file():
            tail = log.read_text(errors="replace").strip()[-800:]
            return None, f"chain.py ended with exit {code}: {tail}"
        if not refused(here / "chain"):  # one that was cut short is not kept: it is run again
            state.write_json(here / "done.json", {"key": key, "files": files_of(here / "chain")})
        return here / "chain", None


def alone(target, chain, hid, row):
    """Write in ``target`` what the card reads of ``chain``, for the question ``hid`` alone."""
    side = hid.split("-")[0]
    handed = target / "handoff" / side
    (handed / hid).mkdir(parents=True)
    state.write_json(
        target / "summary.json", {"base": state.read_json(chain / "summary.json")["base"], "rows": [row]}
    )
    index = state.read_json(chain / "handoff" / side / "index.json")
    state.write_json(handed / "index.json", [one for one in index if one["id"] == hid])
    files = [(chain / "handoff" / side / hid / "case.json", handed / hid / "case.json")]
    files += [(chain / "write" / hid / name, target / "write" / hid / name) for name in CHECKED]
    files.append((chain / "kernel" / hid / "target/report.json", target / "kernel" / hid / "report.json"))
    for source, copy in files:
        if source.is_file() and not source.is_symlink():
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, copy)


def sent_back(back):
    """One return of a change to its writer, in words."""
    said = [f"{hit['file']}:{'/'.join(map(str, hit['lines']))} {hit['rule']}" for hit in back.get("hits", [])]
    if why := back.get("tests"):
        failed = back.get("failed")
        said.append(f"its tests: {why}" + (f" (failed: {', '.join(failed)})" if failed else ""))
    if lost := back.get("lost"):
        said.append(f"the return took away {', '.join(lost)}")
    text = "; ".join(said)
    return f"{text} (no other change came of it: {back['left']})" if back.get("left") else text


def written(context, out, item, hid, chain):
    """One candidate's outcome from the chain of its change, with its files written in ``out``."""
    rows = {row["id"]: row for row in state.read_json(chain / "summary.json")["rows"]}
    row = rows.get(hid)
    if not row or row["level"] in ("not_handed_over", "not_asked"):
        return Outcome(FAILED, "no_row", "reading the chain", f"the chain has no row of {hid}")
    outcome, why = row.get("outcome"), str(row.get("why"))[:2000]
    facts = {"handoff": hid, "level": row["level"]}
    if returns := row.get("returns"):
        facts["writer_returns"] = [sent_back(back) for back in returns]
    if (outcome in NO_PATCH or row.get("verdict") == "undecided") and refused(chain):
        said = f"the run's limit on the model turned requests away: {why}"
        return Outcome(FAILED, "limit_model_use", "writing the change", said)
    if outcome == "no_tree":
        return Outcome(FAILED, "writer_not_run", "writing the change", why)
    if outcome in NO_PATCH:
        return Outcome(JUDGED, outcome, "writing the change", why, "cannot_judge", facts=facts)
    if row.get("widened"):
        return Outcome(JUDGED, "widened", "writing the change", why, "waits_for_person", facts=facts)
    patch = chain / "write" / hid / "plugin.patch"
    if not patch.is_file() or not patch.stat().st_size:
        return Outcome(FAILED, "no_patch_file", "reading the chain", f"the chain left no patch of {hid}")
    if faults := scope_faults(context.runner["tree"], patch):
        said, step = "; ".join(faults), "holding the patch to what it may change"
        return Outcome(JUDGED, "out_of_scope", step, said, "cannot_judge", facts=facts)
    alone(out / "chains" / item, chain, hid, row)
    shutil.copyfile(patch, out / f"{item}.patch")
    shutil.copyfile(out / "boundary.json", out / f"{item}.boundary.json")
    outputs = {"patch": f"{item}.patch", "chain": f"chains/{item}", "boundary": f"{item}.boundary.json"}
    return Outcome(PASSED, outputs=outputs, facts=facts)


class Patch(ItemStage):
    name, label, needs = "patch", "⑥", ("sample", "discover")

    def hold(self, context, items):
        """No more than limits.candidates get a change written and go on to a card: the first as analyse.ranked
        orders them. One that could save next to nothing of a request is not among them and takes no place."""
        order = ranked(context, items)
        step = "holding the run to what could show a gain"
        held = {
            item: Outcome(JUDGED, "low_gain", step, why, "not_tried")
            for item, why in under_floor(context, order).items()
        }
        limit = context.config["limits"]["candidates"]
        said = f"{limit} candidates a run, and it is not among the first of them"
        over = Outcome(JUDGED, "over_candidate_limit", "holding the run to its limit", said, "not_tried")
        return held | dict.fromkeys([item for item in order if item not in held][limit:], over)

    def stale(self, context, item, entry):
        """A measurement plan sealed before the check programs changed: the card machine would measure nothing of it, so
        it is frozen, checked and sealed again, which asks no model."""
        if context.rehearsal or "measure_plan" not in entry["outputs"]:
            return ""
        from discover.supplement import measure as sealing

        plan = context.output("patch", "measure_plan", item)
        return "; ".join(sealing.seal_faults(plan, state.read_json(plan / "plan.json")))

    def run(self, context, out, items):
        if context.rehearsal:
            return self.rehearsed(context, out, items)
        check = settings(context)
        hold_the_sandbox(check, out)
        outcomes, items = self.measured(context, check, out, items)
        if not items:
            return outcomes
        ids = {item: context.facts("triage", item)["handoff"] for item in items}
        cases = {hid: context.output("triage", "case", item) for item, hid in ids.items()}
        targets = out / "targets"
        for hid, case in cases.items():
            shutil.copytree(case, targets / hid)
        groups = write.same_change(targets, sorted(cases))
        job = Job(context, check, out)
        parallel = max(1, min(int(check.get("parallel", PARALLEL)), len(groups)))
        redone = {hid for item, hid in ids.items() if {"patch", f"patch:{item}"} & set(context.redo)}
        chains, stopped = {}, None
        with concurrent.futures.ThreadPoolExecutor(parallel) as pool:
            running = {
                first: pool.submit(job.chain, members, cases, parallel, bool(redone & set(members)))
                for first, members in groups.items()
            }
            for first, one in running.items():
                try:
                    chains[first] = one.result()
                except Stop as stop:  # the others run to their end and are kept
                    stopped = stop
        if stopped:
            raise stopped
        for item, hid in ids.items():
            chain, why = chains[next(first for first, members in groups.items() if hid in members)]
            if chain is None:
                outcomes[item] = Outcome(FAILED, "chain_failed", "running the chain", why)
                continue
            outcomes[item] = written(context, out, item, hid, chain)
        return outcomes

    def measured(self, context, check, out, items):
        """``({item: Outcome}, the items left)``: the plans of those that are to be measured."""
        planned = [i for i in items if context.facts("triage", i).get("class") == routing.MEASURE]
        if not planned:
            return {}, items
        hold_the_measurement(check)
        found = state.read_json(context.output("discover", "candidates"))
        outcomes = {
            item: measure.planned(context, out, item, found[item], check, command_of, ran) for item in planned
        }
        return outcomes, [item for item in items if item not in outcomes]

    def rehearsed(self, context, out, items):
        outcomes = rehearse.patch(context, out, items)
        for item, outcome in outcomes.items():
            if outcome.status == PASSED and "patch" in outcome.outputs:
                if faults := scope_faults(context.runner["tree"], out / outcome.outputs["patch"]):
                    outcomes[item] = Outcome(
                        JUDGED,
                        "out_of_scope",
                        "holding the patch to what it may change",
                        "; ".join(faults),
                        destination="cannot_judge",
                    )
        return outcomes
