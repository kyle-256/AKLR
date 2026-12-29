"""Take a new sample for a request (``sample: new``): plan it, check what the server would depend on, get a machine,
sample, hold the sample to admission and keep it. Each step writes a file below out/new/ that the next one reads:

    request.json  plan.json  preflight_request.json  preflight.json  machine.json  capture/  admission.json

A step that does not pass ends the run: no later step starts, and nothing partial is analysed. A program passes only
where it ends with 0 and its document holds everything verdicts.py lists. discover.job calls take() and analyses the
sample it returns. The runner's owner describes the runner in a file, never a request:

    {"tree": "<the AKLR checkout the server is built from>", "keep": "<directory of the kept samples>",
     "provider": "<fake, or a Python file (provider.py)>", "provider_settings": {},
     "programs": {"preflight": [...], "capture": [...], "admission": [...], "weights": [...]},
     "limits_s": {"total": 14400, "preflight": 900, "start": 1800, "capture": 10800, "admission": 900}}

Optional: ``"stack_aiter": "<a checkout of the AITER that the tree's stack.json names>"``. A sample taken on the image's
own AITER is listed with it, for the checker to tell what only that AITER keeps closed.
``"registered": "<file>"``, too: the runner's own models beyond e2e.yaml's (benchmarks/workload/README.md). The plan
holds the digest of what it takes from the file, and the sampling stops where the file gives something else by then.

``"rehearsal": true`` marks a runner that only tries the flow. The stand-ins (``fake``, discover/standins) are taken on
such a runner and nowhere else, whatever it keeps is listed as made by stand-ins and every reply about it says that it
is a rehearsal, and neither kind of runner is answered with a sample the other kind kept.

In a program's arguments {python}, {tree}, {plan}, {preflight_request}, {preflight}, {out} and {admission} stand for the
interpreter, the checkout and the files of this run. ``capture`` runs on the machine and writes {out}/capture/;
``admission`` writes {admission}, {out}/step_time.json and {out}/admission_check.json. It reads what the machine sent
back, so it runs apart (sandbox.apart): on a copy of out/new/, from which those three files alone come back, with no
network and nothing of the job's environment but PYTHONPATH (with these scripts added). The copy takes directories,
files and links (never followed), no more than COPY_BYTES a card, COPY_ENTRIES and COPY_DEPTH, within admission's time
limit; plan.json, preflight.json and preflight_request.json are written again before it, as the machine writes there. It reads the tree, these scripts, what PYTHONPATH names and
the files its command names by an absolute path; a runner that cannot make the sandbox keeps no new sample.
"preflight_request" may add to the preflight's request what
only the runner knows: inventory, sources, jit, hub, accepted_licenses. The dependency check of the tree and admission are

    preflight: ["{python}", "-B", "{tree}/benchmarks/workload/preflight.py", "check", "--request",
                "{preflight_request}", "--out", "{preflight}"]
    weights:   ["{python}", "-B", "{tree}/benchmarks/workload/preflight.py", "weights", "--request",
                "{preflight_request}"]
    admission: ["{python}", "-B", "-m", "discover.admission", "{plan}", "{out}", "{admission}", "--tree",
                "{tree}"]

and the sampling (capture.py)

    capture:   ["{python}", "-B", "-m", "discover.capture", "{plan}", "{out}", "--tree", "{tree}", "--request",
                "{preflight_request}"]

``weights`` is run on the machine, before the sampling, where the preflight could not see the weight cache; a runner
whose preflight can see it needs none.

    python3 -m discover.new_sample reap --config config.json --machine out/new/machine.json

gives back the machine of a run that was killed before it could.
"""

import argparse
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

from discover import netns, provider, registry, repository, run, sandbox, verdicts

HERE = Path(__file__).resolve().parent
LIMITS = {"total": 14400, "preflight": 900, "start": 1800, "capture": 10800, "admission": 900}
PROGRAMS = ("preflight", "capture", "admission")
# What admission writes into the directory of the run, beside its record.
OF_ADMISSION = ("step_time.json", "admission_check.json")
# The trace reader that admission's evidence check takes from beside these scripts.
# What of the run's directory is copied for admission at most: the machine that sampled wrote it.
COPY_BYTES = 8 << 30  # a card of the run
COPY_ENTRIES = 200_000
COPY_DEPTH = 64
# What the runner may add to the preflight's request: where things are on it, and the licenses its owner accepted.
OF_THE_RUNNER = ("inventory", "sources", "jit", "hub", "accepted_licenses")
RESOLVE = """
import json, sys
from e2e_perf import model_config
from utils.files import sha256_json
from workload import definition
said = definition.resolve(sys.argv[1], [int(sys.argv[2])], *sys.argv[3:])  # a third: the runner's registration
said["recipe_file"] = str(model_config.recipe_path(said))
said["registered_sha256"] = sha256_json(said["registered"]) if "registered" in said else None
said["switches"] = definition.switches(said["framework"]["id"], "enabled")
print(json.dumps(said, default=str))
"""
# The load client's checkout, taken where there is a network and left so that a later run can use it without one. It
# is sparse and holds no blobs but those of its files, so git asks the remote for an ignore or attribute file that is
# not checked out when it looks at the checkout; offline that fails, and fetch() then deletes the checkout to take it
# again. They are taken here, and the checkout is looked at with no way to a remote and its files marked as changed,
# as a copy's are.
FETCH = """
import os
import sys
from pathlib import Path
from utils.inferencex import fetch, git
into = Path(sys.argv[3]) / "inferencex"
def taken():
    fetch(sys.argv[1], sys.argv[2], into, ("/inferencex-e2e/infx/",), "inferencex-e2e/infx")
taken()
for line in git(["ls-files", "-s"], into).splitlines():
    entry, _, path = line.partition(chr(9))
    if path.rsplit("/", 1)[-1] in (".gitignore", ".gitattributes"):
        git(["cat-file", "blob", entry.split()[1]], into)
os.environ.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="none")
for file in (into / "inferencex-e2e").rglob("*"):
    if file.is_file() and not file.is_symlink():
        os.utime(file)
if left := git(["status", "--porcelain", "--untracked-files=all"], into).strip():
    sys.exit("the load client's checkout is not clean: " + left[:400])
"""
# What a step that does not pass comes to, and what its program is called.
STOPPED = {
    "preflight": ("The dependency preflight did not pass, so no machine was asked for", "not verified"),
    "admission": ("The sample did not pass admission, so it is not kept", "not passed"),
}
NOT_ENDED = {
    "preflight": ("The dependency preflight", "so no machine was asked for"),
    "admission": ("Admission", "so the sample is not kept"),
}


class Stop(Exception):
    """Where taking a sample ends. ``public`` may be said outside the runner; ``why`` stays there."""

    def __init__(self, stage, public, why=""):
        super().__init__(f"{stage}: {why or public}")
        self.stage, self.public, self.why = f"new sample: {stage}", public, why or public


def write(path, said):
    provider.put(path, json.dumps(said, indent=1))


def settings_of(path):
    def words(command):
        return isinstance(command, list) and command and all(isinstance(word, str) for word in command)

    try:
        said = json.loads(Path(path).read_text())
        said["tree"] = str(Path(said["tree"]).resolve())
        said["keep"] = str(Path(said["keep"]).resolve())
        said["limits_s"] = LIMITS | said.get("limits_s", {})
        said.setdefault("preflight_request", {})
        said.setdefault("rehearsal", False)
        missing = [name for name in PROGRAMS if not words(said["programs"].get(name))]
        wrong = [
            f"limits_s.{name}"
            for name, seconds in said["limits_s"].items()
            if type(seconds) not in (int, float) or not seconds > 0
        ]
        wrong += [
            f"preflight_request.{name}" for name in said["preflight_request"] if name not in OF_THE_RUNNER
        ]
        wrong += [] if isinstance(said["provider"], str) else ["provider"]
        wrong += [] if words(said["programs"].get("weights", ["none"])) else ["programs.weights"]
        wrong += [] if type(said["rehearsal"]) is bool else ["rehearsal"]
        if "registered" in said:  # the runner's file of models e2e.yaml does not have
            given = said["registered"]
            if isinstance(given, str) and Path(given).is_file():
                said["registered"] = str(Path(given).resolve())
            else:
                wrong.append("registered")
        if "stack_aiter" in said:
            given = said["stack_aiter"]
            if isinstance(given, str) and Path(given).is_dir():
                said["stack_aiter"] = str(Path(given).resolve())
            else:
                wrong.append("stack_aiter")
        accepted = said["preflight_request"].get("accepted_licenses", [])
        # a list of names and of records: in a string, or in anything else, "in" would take a part of a name for the whole
        listed = isinstance(accepted, list) and all(
            isinstance(one, str) or (isinstance(one, dict) and isinstance(one.get("repo"), str))
            for one in accepted
        )
        wrong += [] if listed else ["preflight_request.accepted_licenses"]
        stand_ins = ["provider"] if said["provider"] == "fake" else []
        stand_ins += [
            f"programs.{name}"
            for name, command in said["programs"].items()
            if words(command) and any("discover.standins" in word for word in command)
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise Stop(
            "setup", "The runner's configuration for new samples cannot be read.", str(error)
        ) from error
    if missing:
        raise Stop("setup", f"The runner's configuration names no program for: {', '.join(missing)}.")
    if wrong:
        public = "The runner's configuration for new samples is wrong."
        raise Stop("setup", public, f"wrong in the configuration: {', '.join(wrong)}")
    if stand_ins and not said["rehearsal"]:
        public = "The runner's configuration names a stand-in and is not marked as a rehearsal."
        raise Stop("setup", public, f"stand-ins in the configuration: {', '.join(stand_ins)}")
    return said


def provider_of(settings):
    """What names the provider of machines: "fake", or its file."""
    name = settings["provider"]
    return name if name == "fake" else str(Path(name).resolve())


def rehearses(config):
    """Whether the configuration ``config`` is marked as a rehearsal; False where it cannot be read."""
    said = verdicts.read(config)
    return isinstance(said, dict) and said.get("rehearsal") is True


def version_of(image):
    """The framework's version as the tag of the pinned image states it; the preflight holds it against what it records
    of the image."""
    matched = re.match(r"v?(\d+(?:\.\d+)+(?:\.post\d+)?)", image.split("@")[0].rsplit(":", 1)[-1])
    return matched[1] if matched else ""


def git(tree, *argv):
    return subprocess.run(["git", "-C", tree, *argv], capture_output=True, text=True, timeout=300)


def plan_of(request, settings):
    """What is to be run, from the recipe in the tree: nothing of it comes from the request but which workload."""
    tree = settings["tree"]
    commit, changes = git(tree, "rev-parse", "HEAD"), git(tree, "status", "--porcelain")
    if commit.returncode or changes.returncode:
        raise Stop("plan", "The runner's AKLR checkout cannot be read.", commit.stderr + changes.stderr)
    if changes.stdout.strip() and not settings.get("uncommitted_tree"):
        raise Stop(
            "plan", "The runner's AKLR checkout has uncommitted changes: its commit would not name it."
        )
    command = [sys.executable, "-B", "-c", RESOLVE, request["workload"], str(request["concurrency"])]
    command += [settings["registered"]] if settings.get("registered") else []
    # with -c the working directory, which is the tree's root, would be searched first: benchmarks/ alone is to be
    env = run.quiet_environment() | {"PYTHONPATH": str(Path(tree, "benchmarks")), "PYTHONSAFEPATH": "1"}
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, env=env, cwd=tree)
    if done.returncode:
        raise Stop("plan", "The tree defines no such workload at this concurrency.", done.stderr[-600:])
    said = json.loads(done.stdout.strip().splitlines()[-1])
    source, stated = said["recipe"].get("aiter", "image"), request["aiter_stack"]
    if stated not in (None, source):
        public = f"The recipe of this workload serves on the {source} AITER, not the {stated} one the request names."
        raise Stop("plan", public)
    return {
        "schema": "discover-new-sample-plan/1",
        "request": request["request"],
        "workload": request["workload"],
        "concurrency": request["concurrency"],
        "commit": commit.stdout.strip(),
        "image": said["image"]["run"],
        "framework": {"name": said["framework"]["id"], "version": version_of(said["image"]["run"])},
        # a registered model's recipe may be the runner's, outside the tree
        "recipe_file": str(
            Path(said["recipe_file"]).relative_to(tree)
            if Path(said["recipe_file"]).is_relative_to(tree)
            else said["recipe_file"]
        ),
        "recipe_sha256": said["recipe_sha256"],
        "registered": settings["registered"] if said["registered_sha256"] else None,
        "registered_sha256": said["registered_sha256"],
        "aiter_stack": source,
        "switches": said["switches"],
        "gpus": said["recipe"]["gpus"],
        "weights": said["weights"],
        "limits_s": settings["limits_s"],
        "provider": provider_of(settings),
        "stand_in": settings["rehearsal"],
    }


def command_of(settings, name, values):
    """The command the runner names for ``name``, with the files of this run in it."""
    command = settings["programs"][name]
    for key, value in values.items():
        command = [word.replace(f"{{{key}}}", str(value)) for word in command]
    return command


def run_program(settings, name, values, log, seconds):
    """Run the program the runner names for ``name``, in a process group of its own that ends with it. ``(exit code, "",
    "")``, or ``(None, what became of it, more for the log)`` where it has none."""
    command = command_of(settings, name, values)
    with Path(log).open("ab") as held:
        try:
            process = subprocess.Popen(
                command, stdout=held, stderr=held, env=run.quiet_environment(), start_new_session=True
            )
        except (OSError, ValueError) as error:
            return None, "could not be started", str(error)
        try:
            return process.wait(timeout=max(1.0, seconds)), "", ""
        except subprocess.TimeoutExpired:
            return None, "passed its time limit", ""
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)  # the group started here, and no other
                process.wait(timeout=30)


def copy_file(name, at, size, target, until):
    """The first ``size`` bytes of the file ``name`` of the directory open as ``at``, which is what it said it holds. A
    link or anything else put in its place since is refused."""
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=at)
    with os.fdopen(descriptor, "rb") as read, open(target, "xb") as made:
        if not stat.S_ISREG(os.fstat(read.fileno()).st_mode):
            raise ValueError(f"{name} of the run's directory is no file any more")
        while size and (block := read.read(min(size, 1 << 20))):
            if time.monotonic() > until:
                raise TimeoutError("the copy of the run's directory passed admission's time")
            made.write(block)
            size -= len(block)


def copy_run(work, made, cards, until):
    """Copy the run's directory for admission to read: directories, files, and links as the links they are. ValueError
    for anything else and past the limits, which go by what the files say they hold: a file of holes counts in full.
    TimeoutError past ``until``, of ``time.monotonic()``. Nothing is followed, and no depth is more than COPY_DEPTH."""

    def cannot(error):
        raise error

    entries, size = 0, 0
    made.mkdir()
    for folder, folders, names, at in os.fwalk(work, onerror=cannot, follow_symlinks=False):
        below = Path(folder).relative_to(work)
        if len(below.parts) >= COPY_DEPTH and folders:
            raise ValueError(f"the run's directory is more than {COPY_DEPTH} directories deep")
        for name in [*folders, *names]:
            if time.monotonic() > until:
                raise TimeoutError("the copy of the run's directory passed admission's time")
            entries += 1
            if entries > COPY_ENTRIES:
                raise ValueError(f"the run's directory holds more than {COPY_ENTRIES} files and directories")
            held = os.stat(name, dir_fd=at, follow_symlinks=False)
            if stat.S_ISDIR(held.st_mode):
                (made / below / name).mkdir()
            elif stat.S_ISLNK(held.st_mode):
                (made / below / name).symlink_to(os.readlink(name, dir_fd=at))
            elif stat.S_ISREG(held.st_mode):
                size += held.st_size
                if size > COPY_BYTES * cards:
                    raise ValueError(f"the run's directory holds more than {COPY_BYTES * cards} bytes")
                copy_file(name, at, held.st_size, made / below / name, until)
            else:
                raise ValueError(f"{name} of the run's directory is no file and no directory")


def run_admission(settings, values, log, seconds, cards=1):
    """run_program for admission, which parses what the machine sent back and so runs apart; see above. ``seconds``
    covers the copy it reads too; ``cards``: those of the run."""
    work = Path(values["out"])
    until = time.monotonic() + seconds
    searched = [str(Path(p).resolve()) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    named = [w for w in settings["programs"]["admission"] if os.path.isabs(w) and os.path.isfile(w)]
    tree = Path(settings["tree"]).resolve()  # the runner's own checkout, never one a sample names
    reads = [HERE.parent, repository.op_census(), tree, *sandbox.git_places(tree), *searched, *named]
    ran_at = []

    def command(made):
        ran_at.append(made)
        copy_run(work, made, cards, until)
        inside = {
            key: made / Path(value).relative_to(work) if Path(value).is_relative_to(work) else value
            for key, value in values.items()
        }
        return command_of(settings, "admission", inside)

    # these scripts last, for ``-m``: a runner that is run from their directory names them nowhere
    env = [("PYTHONPATH", os.pathsep.join([*searched, str(HERE.parent)]))]
    brought = [Path(values["admission"]).name, *OF_ADMISSION]
    try:
        left = lambda: max(1.0, until - time.monotonic())
        done = sandbox.apart(command, reads, work, left, env, only=brought)
    except subprocess.TimeoutExpired as error:
        provider.put(log, "".join(part for part in (error.output, error.stderr) if part))
        return None, "passed its time limit", ""
    except TimeoutError:
        return None, "passed its time limit", ""
    except (OSError, ValueError) as error:
        return None, "could not be run apart", f"{type(error).__name__}: {error}"
    provider.put(log, done.stdout + done.stderr)
    # What the record and the check's report name of the copy is named in the run's own directory. Not the step time:
    # the record holds its sum.
    for name in (Path(values["admission"]).name, "admission_check.json"):
        document = work / name
        if document.is_file() and not document.is_symlink():
            provider.put(document, document.read_bytes().replace(bytes(ran_at[0]), bytes(work)))
    if done.returncode == netns.NOT_STARTED:
        return None, "could not be started", done.stderr.strip()[-300:]
    return done.returncode, "", ""


def hold_to(stage, ran, fault, after=""):
    """Stop unless the program of ``stage`` ended with 0 and its document passes. ``ran`` is what run_program said,
    ``fault`` what verdicts.py said of the document, ``after`` what else to say outside the runner."""
    code, ended, more = ran
    if code == 0 and not fault:
        return
    named, detail = fault or ([], "")
    if ended:
        program, so = NOT_ENDED[stage]
        public = f"{program} {ended}, {so}."
    else:
        sentence, label = STOPPED[stage]
        public = f"{sentence}; {label}: {', '.join(named)}." if named else f"{sentence}."
    why = [f"stopped at the {stage}", f"exit code {code}", f"not met: {', '.join(named) or 'nothing listed'}"]
    why += [detail, ended, more]
    raise Stop(stage, f"{public} {after}".strip(), "; ".join(part for part in why if part))


def look_stop(failed, record, why):
    """The Stop for a look for the weights, on the machine, that did not end with 0."""
    machine = provider.said_of(record)
    if failed.get("status") == "restricted":
        said = "The licence of the model's weights was not verified or accepted, so nothing was sampled."
        return Stop("licence", f"{said} {machine}", why)
    if failed.get("status") == "missing":
        said = "The model's weights were not found on the machine, so nothing was sampled."
    else:
        said = "The model's weights did not pass the look on the machine, so nothing was sampled."
    return Stop("machine", f"{said} {machine}", why)


def sample_on_a_machine(settings, plan, work, deadline, values, look, queue_s, grant=None):
    """Step 4 and 5; ``look``: look for the weights on the machine before sampling; ``queue_s``: how long to wait for a
    machine. Returns the sentence on what became of the machine, and the seconds that were waited for it."""
    try:
        machines = provider.load(settings["provider"], settings.get("provider_settings", {}))
    except Exception as error:
        raise Stop("machine", "The runner's provider of machines cannot be loaded.", str(error)) from error
    command = command_of(settings, "capture", values)
    looked = work / "weights.json"
    if look:
        first = command_of(settings, "weights", values)
        accepted = settings["preflight_request"].get("accepted_licenses", [])
        command = [sys.executable, "-B", str(HERE / "weights_first.py"), str(looked)] + [
            json.dumps(accepted),
            json.dumps(first),
            json.dumps(command),
        ]

    def failed_look():
        said = verdicts.read(looked) if look else None
        return said if isinstance(said, dict) and said.get("exit") != 0 else None

    job = {
        "name": plan["request"],
        "command": command,
        "out": str(work),
        "plan": str(work / "plan.json"),
        "run_s": math.ceil(max(1.0, min(deadline - time.time(), plan["limits_s"]["capture"]))),
    }
    if grant:
        job["grant"] = grant
    record, path = {"provider": settings["provider"], "stand_in": plan["stand_in"]}, work / "machine.json"
    try:
        provider.run_on(machines, job, record, path, queue_s, settings.get("poll_s", 5.0))
    except provider.MachineError as error:
        if failed := failed_look():
            raise look_stop(failed, record, str(error)) from error
        raise Stop("machine", f"{error} {provider.said_of(record)}", str(error)) from error
    except (provider.Interrupted, KeyboardInterrupt) as error:
        raise Stop("machine", f"Sampling was interrupted. {provider.said_of(record)}") from error
    except Exception as error:
        public = f"The provider of machines failed. {provider.said_of(record)}"
        raise Stop("machine", public, f"{type(error).__name__}: {error}") from error
    if failed := failed_look():
        raise look_stop(failed, record, "the job ended well though the look for the weights did not")
    if look and not isinstance(verdicts.read(looked), dict):
        public = (
            f"The weights were not looked for on the machine, so nothing is kept. {provider.said_of(record)}"
        )
        raise Stop("machine", public)
    waited = record["running_since"] - record["started"]
    if not (work / "capture/manifest.json").is_file():
        public = f"Sampling ended without a sample. {provider.said_of(record)}"
        raise Stop("machine", public)
    return provider.said_of(record), waited


def prepare(target, config, out, listed):
    """All of a new sample that needs no machine: the request, the plan, a kept sample that already is what is asked
    for, and the preflight. Returns what ``take`` goes on with, its "found" the kept sample where there is one."""
    settings = settings_of(config)
    work = Path(out).resolve() / "new"
    work.mkdir()
    request = {
        "workload": target["workload"],
        "concurrency": target["concurrency"],
        "aiter_stack": target.get("aiter_stack"),
        "again": bool(target.get("again")),
        "requested_by": target.get("requested_by"),
        "request": target.get("request") or "local",
    }
    write(work / "request.json", request)
    plan = plan_of(request, settings)
    write(work / "plan.json", plan)
    passed_over = ""
    if not request["again"]:
        try:
            found, lacking = registry.find(listed, plan, settings["tree"])
        except registry.Refused as error:
            raise Stop("reuse", str(error)) from error
        if lacking:
            passed_over = f" A kept sample was not used again, as it does not meet: {', '.join(lacking)}."
            print(passed_over.strip(), flush=True)
        if found:
            # the checkout this runner has now is at that commit; where it was when the sample was taken does not matter
            found = registry.at_checkouts(found, settings["tree"], settings.get("stack_aiter"))
            kept = "kept from an earlier run of the same workload, commit, image, recipe and AITER stack"
            if plan["stand_in"]:
                kept = f"a rehearsal's, made by stand-ins and {kept}: nothing in it was measured"
            return {"plan": plan, "found": (found, kept + (f".{passed_over}" if passed_over else ""))}

    deadline = time.time() + plan["limits_s"]["total"]
    values = {
        "python": sys.executable,
        "tree": settings["tree"],
        "plan": work / "plan.json",
        "preflight_request": work / "preflight_request.json",
        "preflight": work / "preflight.json",
        "out": work,
        "admission": work / "admission.json",
    }
    asked = {
        "schema": "dependency-preflight-request/1",
        "purpose": "capture",
        "framework": plan["framework"],
        "image": plan["image"],
        "recipe": plan["recipe_file"],
        "stack": "stack.json",
        "aklr": settings["tree"],
        "aiter": plan["aiter_stack"],
        "aiter_stack": request["aiter_stack"],
        "weights": plan["weights"],
        "used": [],
        "env": plan["switches"],
        "gpus": plan["gpus"],
    }
    write(values["preflight_request"], asked | settings["preflight_request"])
    of_request = verdicts.digest(values["preflight_request"].read_bytes())
    seconds = min(plan["limits_s"]["preflight"], deadline - time.time())
    ran = run_program(settings, "preflight", values, work / "preflight.log", seconds)
    answer = verdicts.read(values["preflight"])
    accepted = settings["preflight_request"].get("accepted_licenses") or []
    fault = verdicts.preflight_fault(answer, of_request, plan, accepted)
    if isinstance(answer, dict) and answer.get("stand_in") and not plan["stand_in"]:
        fault = (["stand-in"], "the preflight says it is a stand-in")
    hold_to("preflight", ran, fault)
    # the machine writes in this directory too: what admission reads of the run's own is written again after it
    own = {
        name: (work / name).read_bytes() for name in ("plan.json", "preflight_request.json", "preflight.json")
    }
    if unfit := verdicts.interface_stop(answer, plan, request["aiter_stack"]):
        raise Stop("preflight", *unfit)
    look = answer["weights"]["status"] in verdicts.WEIGHTS_UNSEEN
    if look and "weights" not in settings["programs"]:
        public = (
            "The dependency preflight could not see the model's weights, and the runner names no program to look for "
            "them on the machine, so no machine was asked for."
        )
        raise Stop("preflight", public)
    return {
        "settings": settings,
        "work": work,
        "plan": plan,
        "values": values,
        "own": own,
        "deadline": deadline,
        "look": look,
        "weights": answer["weights"]["status"],
        "passed_over": passed_over,
        "found": None,
    }


def take(target, config, out, listed, queue_s=None, grant=None):
    """``(entry of samples.json, how the sample was had)`` for the request ``target``, or Stop. ``grant``: what the job
    for the machine carries of the run's authorization (discover.grant.admit)."""
    prepared = prepare(target, config, out, listed)
    if prepared["found"]:
        return prepared["found"]
    settings, work, plan, values = (prepared[name] for name in ("settings", "work", "plan", "values"))
    own, deadline, look, passed_over = (prepared[name] for name in ("own", "deadline", "look", "passed_over"))
    queue_s = queue_s or plan["limits_s"]["start"]
    machine, waited = sample_on_a_machine(settings, plan, work, deadline, values, look, queue_s, grant)
    deadline += waited  # limits_s.total holds what the steps take, not how long a machine was queued for

    for name, data in own.items():
        provider.put(work / name, data)
    for path in (values["admission"], work / "admission.log", *(work / name for name in OF_ADMISSION)):
        provider.remove(path)  # only admission writes these
    seconds = min(plan["limits_s"]["admission"], deadline - time.time())
    ran = run_admission(settings, values, work / "admission.log", seconds, plan["gpus"])
    if ran[0] is None:  # admission did not run to an end: nothing more of the directory is read
        hold_to("admission", ran, None, machine)
    try:
        sums, step = registry.digest_of(work / "capture"), work / "step_time.json"
        of_step = verdicts.digest(step.read_bytes()) if step.is_file() and not step.is_symlink() else None
        admitted = verdicts.read(values["admission"])
        fault = verdicts.admission_fault(admitted, sums, of_step)
        if isinstance(admitted, dict) and admitted.get("stand_in") and not plan["stand_in"]:
            fault = (["stand-in"], "admission says it is a stand-in")
        hold_to("admission", ran, fault, machine)
        entry = registry.add(
            listed, settings["keep"], work, plan, settings["tree"], settings.get("stack_aiter")
        )
    except registry.Refused as error:
        raise Stop("keeping", f"{error} {machine}") from error
    except OSError as error:
        public = f"The sample could not be kept. {machine}"
        raise Stop("keeping", public, f"{type(error).__name__}: {error}") from error
    if plan["stand_in"]:
        had = f"made by stand-ins in a rehearsal: nothing was sampled on a GPU or measured. {machine}"
    else:
        had = f"taken by this run. {machine}"
    return entry, had + passed_over


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    reap = commands.add_parser("reap", help="give back the machine of a run that was killed")
    reap.add_argument("--config", required=True, type=Path)
    reap.add_argument("--machine", required=True, type=Path, help="the run's new/machine.json")
    args = parser.parse_args(argv)
    settings = settings_of(args.config)
    record = verdicts.read(args.machine)  # never through a link: the machine wrote in that directory
    if not isinstance(record, dict):
        print("There is no record of a machine to read there.")
        return 1
    machines = provider.load(settings["provider"], settings.get("provider_settings", {}))
    provider.release(machines, record, args.machine)
    print(provider.said_of(record))
    return 0 if record.get("state") == "not made" or record.get("gone_verified") else 1


if __name__ == "__main__":
    sys.exit(main())
