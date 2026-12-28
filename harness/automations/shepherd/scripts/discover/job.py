"""The analysis job on a runner: take a retained sample, build the evidence pack behind the completeness gate, then run
the agents, the checker, the review and the ranking.

    python3 -m discover.job --plan plan.json --samples samples.json --out out

plan.json is {"targets": [{"workload": ..., "concurrency": ..., "sample": <id>}]}, as a request was taken in.
samples.json is kept on the runner by whoever runs it, never taken from a request:

    {"samples": [{"id": "...", "workload": "<model>/<target>/<framework>/<workload>", "concurrency": 48,
                  "capture": "<sample directory>", "sha256": "<list of sums of its files>",
                  "tree": {"path": "<AKLR tree the sample was served with>"},
                  "sglang": {"path": "..."}, "aiter": {"path": "..."}}]}

(``vllm`` in place of ``sglang`` for a vLLM sample; optionally ``phases``, ``aiter_stack``, ``compared``, ``kind`` and,
for a sample taken on another AITER than the tree's stack.json names, ``stack_aiter``: {"path": a checkout of that one}.)
A request's ``aiter_stack`` fills in for a sample that lists none and never replaces the one it lists.
The tree is read and its Python is imported, so it has to be one the runner's owner trusts: a request
names a sample, never a path.

Writes out/job.json: the stage it reached, whether it is done, and why not. The pack and the run's own records are
beside it, and they stay on the runner: out/reply.json is what the reply is written from (reply.py).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from discover import endpoint, intake, new_sample, registry, reply, repository, run, sandbox

HERE = Path(__file__).resolve().parent
PACK = HERE / "evidence/pack.py"
# the step parser the evidence program loads from outside its own directory (evidence/trace_count.py)
CAMPAIGN = HERE / "campaign"
# What packing and checking a sample import, AKLR's contracts among it.
MODULES = ("torch", "pydantic", "yaml")


class Failed(Exception):
    """Where a job stops. ``why`` stays on the runner; ``public`` is the sentence the reply may say, written for that:
    without one the reply says only where the reason is."""

    def __init__(self, stage, why, public=None):
        super().__init__(f"{stage}: {why}")
        self.stage, self.why = stage, why
        self.public = public or "The reason is in the job's log on the runner."


def said_as_is(stage, why):
    """A stop whose reason names nothing of the runner."""
    return Failed(stage, why, why)


def check_parts():
    """The evidence builder, the checker and the ranking are directories of their own: say which is missing."""
    needed = (PACK, CAMPAIGN / "agent/TASK.md", CAMPAIGN / "check/check.py", CAMPAIGN / "rank/rank.py")
    if missing := [str(p.relative_to(HERE)) for p in needed if not p.is_file()]:
        raise said_as_is("setup", f"not in this repository: {', '.join(missing)}")


def check_sample(entry):
    """Every file of the retained sample is the one its list of sums names, and the list names the files there. A sample
    taken here is also held to what was sealed beside its files: the step times and admission's record."""
    if "capture_sums_sha256" in entry:
        if "stand_in" not in entry:
            said = "the sample was kept by an earlier version of this program: it has to be taken again"
            raise said_as_is("sample", said)
        try:
            registry.verify(entry)
        except registry.Refused as error:
            raise said_as_is("sample", str(error)) from error
        if lacks := registry.shortfall(entry):
            said = f"the sample does not meet what admission has to hold now: {', '.join(lacks)}"
            raise said_as_is("sample", said)
    capture = Path(entry["capture"])
    sums = Path(entry["sha256"])
    if not (capture.is_dir() and sums.is_file()):
        raise said_as_is("sample", f"the runner does not have the sample {entry['id']}")
    try:
        run.confined(capture)
    except SystemExit as error:
        raise Failed("sample", str(error), "the sample holds a link that leads outside it") from error
    named = {}
    for line in sums.read_text().splitlines():
        digest, _, name = line.partition("  ")
        named[name.removeprefix("./")] = digest
    if not named:
        raise said_as_is("sample", "the sample's list of sums is empty")
    for name, digest in named.items():
        path = capture / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            said = "a file of the sample differs from its list of sums"
            raise Failed("sample", f"{said}: {name}", said)
    present = {str(p.relative_to(capture)) for p in capture.rglob("*") if p.is_file()} - {sums.name}
    if extra := sorted(present - set(named)):
        said = "the sample holds files its list does not name"
        raise Failed("sample", f"{said}: {', '.join(extra[:3])}", said)


def step_times(capture):
    """The server's step times, which the evidence program reads beside the capture's directory, as a list. Only a plain
    file there: what a link leads to is not the sample's to have read."""
    path = Path(capture).resolve().parent / "step_time.json"
    return [str(path)] if path.is_file() and not path.is_symlink() else []


def pack_sample(entry, out):
    """Run the completeness gate and build the pack; a refusal leaves only its check.json."""
    framework = entry.get("sglang") or entry.get("vllm")
    checkouts = [entry["tree"]["path"], framework["path"], entry["aiter"]["path"]]
    command = [sys.executable, "-B", str(PACK), entry["capture"], *checkouts]
    options = ["--campaign", str(CAMPAIGN)]
    # Only the phases the entry says were kept: the gate refuses a listed trace that is not there.
    for phase in entry.get("phases") or []:
        options += ["--phase", phase]
    if entry.get("aiter_stack") == "image":
        options += ["--aiter-stack", "image"]
    if "regression" in entry.get("kind", ""):  # a sample kept for that is not held to the admission line
        options.append("--regression")
    reads = [
        PACK.parent,
        repository.op_census(),
        CAMPAIGN,
        entry["capture"],
        *checkouts,
        *step_times(entry["capture"]),
    ]
    reads.append(
        run.TRUSTED_TREE
    )  # what these programs ask before they import the tree (evidence/tree_guard.py)
    # git is asked about the runner's checkouts alone: a directory of the sample can say it borrows any other
    sample = Path(entry["capture"]).resolve()
    for checkout in checkouts:
        if not Path(checkout).resolve().is_relative_to(sample):
            reads += sandbox.git_places(checkout)
    # one input, one pack: a resumed run depends on it
    env = {"PYTHONHASHSEED": "0"}
    done = run.run_apart(lambda made: [*command, str(made), *options], reads, out, 3600, env)
    print(done.stdout[-4000:] + done.stderr[-4000:], flush=True)
    if done.returncode == 3:
        raise said_as_is("completeness gate", "the sample did not pass the completeness gate")
    if done.returncode:
        said = f"the evidence program failed (rc {done.returncode})"
        raise Failed("evidence", f"{said}: {done.stderr[-400:]}", f"{said}; its output is in the job's log")


def analyse(about, entry, out, args):
    """run.py over the pack; raises what it recorded where it stopped."""
    if missing := [p for p in ("prefill", "decode") if entry.get("phases") and p not in entry["phases"]]:
        about["not covered"] = f"{', '.join(missing)}: this run did not read it"
    (out / "about.json").write_text(json.dumps(about, ensure_ascii=False))
    argv = ["--pack", str(out / "pack"), "--out", str(out / "run"), "--tree", entry["tree"]["path"]]
    framework = entry.get("sglang") or entry.get("vllm")
    argv += ["--capture", entry["capture"], "--framework-source", framework["path"]]
    argv += ["--aiter-source", entry["aiter"]["path"]]
    argv += ["--stack-aiter", entry["stack_aiter"]["path"]] if entry.get("stack_aiter") else []
    argv += ["--rank", str(CAMPAIGN / "rank/rank.py"), "--overview", str(CAMPAIGN / "rank/overview.py")]
    argv += ["--about", str(out / "about.json"), "--run-id", os.environ.get("GITHUB_RUN_ID", "local")]
    argv += ["--nature", args.nature]
    argv += ["--compared", entry["compared"]] if entry.get("compared") else []
    argv += ["--replay", str(args.replay)] if args.replay else []
    argv += ["--budget", str(args.budget)] if args.budget else []
    argv += [word for one in args.manual for word in ("--manual", one)]
    if run.main(argv):
        record = json.loads((out / "run/run_record.json").read_text())
        raise Failed("analysis", record.get("outcome"), record.get("stopped"))


def check_model(replay):
    """Say which variables to set where the run has no model to ask."""
    url, key, _ = endpoint.credentials(os.environ)
    if not (replay or os.environ.get("DISCOVER_MODEL_SOCKET") or (url and key)):
        raise said_as_is(
            "model access",
            "no model: set ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY (or MODEL_BASE_URL and MODEL_API_KEY), "
            "or DISCOVER_MODEL_SOCKET",
        )


def with_stack(entry, asked):
    """``(entry to pack, what to add to what the report is told)`` for a request that says the AITER ``asked``. What a
    sample lists is what it was taken on: the gate excuses an image's AITER something it refuses of the stack's, so a
    request cannot change it, and only fills in where the sample lists none."""
    listed = entry.get("aiter_stack")
    if not asked or asked == listed:
        return entry, {}
    if listed:
        said = f"the sample is listed as taken on the {listed} AITER and the request says {asked}: nothing was packed"
        raise said_as_is("sample", f"{said}. Leave aiter_stack out to analyse it as listed.")
    stated = f"{asked}, as the request states it: the sample does not record which AITER it was taken on"
    return entry | {"aiter_stack": asked}, {"AITER": stated}


def git_in(directory, *args):
    """git's answer about a checkout that is only read, in bytes, or None: asked as the checker asks it."""
    command = ["git", "--no-replace-objects", "--no-optional-locks", "-c", "core.fsmonitor=false"]
    command += ["-c", "core.hooksPath=/dev/null", "-C", str(directory), *args]
    env = {k: v for k, v in run.quiet_environment().items() if not k.startswith("GIT_")}
    done = subprocess.run(command, capture_output=True, timeout=120, env=env | {"GIT_NO_LAZY_FETCH": "1"})
    return done.stdout if done.returncode == 0 else None


# what building the package leaves in its checkout
BUILT = re.compile(r"(^|/)(__pycache__|build)/|(^|/)_version\.py$")


def stack_aiter_fault(tree, directory):
    """Why ``directory`` is not now a checkout of the AITER that ``tree``'s stack.json names, or None where it is one:
    what the checker holds it to before it reads it (campaign/check, stack_aiter_of). The answer names no place."""
    wanted = registry.stack_commit(tree)
    top = git_in(directory, "rev-parse", "--show-toplevel")
    head = git_in(directory, "rev-parse", "--verify", "HEAD")
    if (
        top is None
        or head is None
        or Path(os.fsdecode(top).rstrip("\n")).resolve() != Path(directory).resolve()
    ):
        return "the runner's checkout of it is not a git checkout of its own"
    if not wanted or os.fsdecode(head).strip() != wanted:
        return "the runner's checkout of it is at another commit than that one"
    asked = (
        ("status", "--porcelain", "-z", "--untracked-files=no", "--no-renames"),
        ("ls-files", "-o", "-z"),
    )
    said = [git_in(directory, *args, "--", "aiter") for args in asked]
    if None in said:
        return "git does not say what was changed in the runner's checkout of it"
    changed, new = ([os.fsdecode(path) for path in one.split(b"\0") if path] for one in said)
    if changed or any(path.endswith(".py") and not BUILT.search(path) for path in new):
        return "the runner's checkout of it was changed after its commit"
    if git_in(directory, "ls-tree", "-r", "-z", "--name-only", "--full-tree", wanted) is None:
        return "what its commit holds cannot be read from the runner's checkout of it"
    return None


def checkout_to_compare(entry):
    """``(entry to analyse, why its checkout is not used)``: without ``stack_aiter`` where that is not now what
    stack.json names. It is asked when the sample is analysed: a checkout changes."""
    listed = (entry.get("stack_aiter") or {}).get("path")
    fault = stack_aiter_fault(entry["tree"]["path"], listed) if listed else None
    if not fault:
        return entry, None
    return {name: value for name, value in entry.items() if name != "stack_aiter"}, fault


def said_of_stack(entry, stated, fault):
    """What the report is told of the AITER: what the sample records (registry.py), else what the request states
    (``stated``), and that nothing was compared with the one stack.json names, with why where there is a ``fault``."""
    said, served = stated.get("AITER"), entry.get("aiter_served")
    if not isinstance(served, dict):
        return note_uncompared(said, fault) if fault else stated
    image = entry.get("aiter_stack") == "image"
    which = "the image's own" if image else "the one stack.json names"
    commit = served.get("commit")
    if not commit:
        listed = served.get("listed_commit")
        commit = "not named by its package" + (f" ({listed} by the dependency check)" if listed else "")
    said = f"{which}, version {served.get('version') or 'not recorded'}, commit {commit}"
    if image and not entry.get("stack_aiter"):
        return note_uncompared(said, fault)
    return {"AITER": said}


def note_uncompared(said, fault):
    """``said`` of the AITER, and that nothing was compared with the one stack.json names."""
    note = "not compared with the one stack.json names" + (f": {fault}" if fault else "")
    return {"AITER": f"{said}; {note}" if said else note}


def places_of(entry):
    """``[(path, what it is)]`` of a sample: the reply names what lies below them by that."""
    framework = "sglang" if entry.get("sglang") else "vllm"
    found = [(entry.get("capture"), "sample"), (entry.get("sha256"), "sample's sums")]
    found += [((entry.get(k) or {}).get("path"), k) for k in ("tree", framework, "aiter", "stack_aiter")]
    found += [(entry.get("compared"), "compared")]
    return [(path, what) for path, what in found if path]


def missing_modules():
    return [name for name in MODULES if not importlib.util.find_spec(name)]


def taken(target, out, args):
    """``(entry, how it was had)`` of the new sample a request asks for."""
    # a sample that could not be analysed here is not worth a machine
    if lacking := missing_modules():
        said = (
            f"The analysis cannot run on this runner, so no sample was taken: it lacks {', '.join(lacking)}."
        )
        raise said_as_is("setup", said)
    try:
        return new_sample.take(target, args.new_samples, out, args.samples)
    except new_sample.Stop as stop:
        raise Failed(stop.stage, stop.why, stop.public) from stop


def job(plan, samples, out, args, places, marks=None):
    """``places`` is filled with those of the sample once it is known, ``marks`` with what every record of the run has to
    carry, however it ends."""
    marks = {} if marks is None else marks
    check_parts()
    check_model(args.replay)
    target = plan["targets"][0]
    sample = target.get("sample")
    # the runner's own configuration, not the request, says that new samples are taken here
    enabled = args.new_samples is not None
    if why := intake.sample_fault(samples, target["workload"], target["concurrency"], sample, enabled):
        # which samples the runner keeps is not for the issue
        unknown = f"There is no sample `{sample}` of this workload on the runner."
        raise Failed("sample", why, why if why in intake.SAID_AS_IS else unknown)
    about = {}
    rehearsing = enabled and new_sample.rehearses(args.new_samples)
    if sample == intake.NEW:
        if rehearsing:
            marks["rehearsal"] = True
        entry, about["sample source"] = taken(target, out, args)
    else:
        entry, _ = intake.choose(samples, target["workload"], target["concurrency"], sample)
        if entry.get("stand_in"):
            marks["rehearsal"] = True
            if not rehearsing:
                said = "the sample was made by stand-ins in a rehearsal, and this runner is not marked as one"
                raise said_as_is("sample", said)
    places += places_of(entry)
    check_sample(entry)
    entry, stated = with_stack(entry, target.get("aiter_stack"))
    pack_sample(entry, out / "pack")
    about |= {"load": f"{target['workload']}, concurrency {target['concurrency']}", "sample": entry["id"]}
    entry, fault = checkout_to_compare(entry)
    analyse(about | said_of_stack(entry, stated, fault), entry, out, args)
    return entry


def arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path, help="the retained samples of this runner")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--new-samples",
        type=Path,
        help="the runner's configuration for taking new samples (new_sample.py); without it such a request is turned away",
    )
    parser.add_argument("--replay", type=Path, help="recorded answers to read instead of asking a model")
    parser.add_argument(
        "--budget", type=Path, help="what the analysis may spend of the model (run.py --budget)"
    )
    parser.add_argument("--nature", default="assisted", choices=run.NATURES)
    parser.add_argument(
        "--manual", action="append", default=[], help="one thing a person did to this run, as who: what"
    )
    return parser.parse_args(argv)


def concluded(out, steps, then=None, marks=None):
    """Run ``steps()``, which returns what else to record, and write out/job.json on where it got; ``then()`` follows,
    however it ended. The exit code. ``out`` has to be new or empty: what an earlier run left there is never written
    over."""
    run.claim(out)
    said = {"stage": "setup", "ok": False, "why": ""}
    try:
        said = {"stage": "done", "ok": True, "why": "", **steps()}
    except Failed as error:
        said = {"stage": error.stage, "ok": False, "why": str(error.why), "public": error.public}
    except BaseException as error:
        public = f"The job stopped on an unexpected error ({type(error).__name__}); its log has it."
        said = {
            "stage": "job",
            "ok": False,
            "why": f"{type(error).__name__}: {error}"[:600],
            "public": public,
        }
        raise
    finally:
        said |= marks or {}
        (out / "job.json").write_text(json.dumps(said, ensure_ascii=False, indent=1))
        if then:
            then()
    print(json.dumps(said, ensure_ascii=False), flush=True)
    return 0 if said["ok"] else 1


def main(argv=None):
    args = arguments(argv)
    out = args.out.resolve()
    # the places of this run, which reply.json names by what they are
    places = [
        (HERE.parents[4], "program"),
        (args.samples.resolve(), "list of samples"),
        (Path.home(), "home"),
    ]

    def steps():
        plan = json.loads(args.plan.read_text())
        samples = json.loads(args.samples.read_text())["samples"]
        return {"sample": job(plan, samples, out, args, places, marks)["id"]}

    marks = {}
    return concluded(out, steps, lambda: reply.write(out, places), marks)


if __name__ == "__main__":
    sys.exit(main())
