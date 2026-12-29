"""The card stage's program on the card machine (flow/stages/card.py; the runner's programs.card names it).

    python3 -I -B machine.py JOB OUT --tree AKLR [--programs FILE] [--shared DIR]... [--warm-cache DIR]

JOB is job.json of the stage's job directory: {"candidates": {name: {"patch", "record"?, "chain"} or
{"measure_plan"}}, "goal", "workload", "concurrency", "sample": {"manifest", "plan"?, "registered"?},
"image_ref"?, "sites"?, "order"?, "limit_s"?}, its paths below that directory. "image_ref" and "sites", {name:
{contract: function}}, come with a candidate to be measured. "registered" is the runner's file of models
e2e.yaml does not have, where the workload is one of those; the recipes it names are beside it. "plan" is the
sample's: a workload that resolves here to another one than was sampled is not run. The weights are those of
HF_HUB_CACHE. OUT gets what flow/stages/card.py lists.

The order, each step only after the one before:

1. isolation_check.json. A shared disk here is each network file system of the mount table but the one the
   weights are read from, a mount point below another one on its own, and each directory --shared adds (the
   runner's programs.card is where to say them). The mount table does not tell a shared disk that holds the
   weights and has no mount point below it from one that only holds the weights: --shared has to name such a
   disk. The environment and the disk of the machine hold no credential (git_settings() says what counts as
   none among git's own variables), the weights are read-only, nothing a shut-in process reads or writes is on
   a shared disk, and such a process (shut.py) reaches neither the network nor the cluster, reads nothing
   outside and neither reads, lists nor writes any shared disk. One that does not hold: the file says so and
   no server is started. That the machine is one-time, is deleted afterwards and is seen gone, and how much is
   fetched back, is for the runner to hold: it owns the machine.
   Where the container may mount, the network file systems are covered and the shut-in process cannot see them. Where
   it may not (AppArmor's docker-default), they are not, and the record says what is left under "residual".
2. The install of the unchanged checkout, the fetch of the load client, and one run of the workload on that checkout,
   which compiles what it compiles without any candidate. The last things that reach out; nothing of a patch is imported
   here.
3. For each candidate, shut in: the card check of its patch (plan.py, job.py; the verdicts are made again out here) and,
   where a kernel served and no error was above the engine's, the workload without and with it (`workload measure`),
   with the cards' memory watched from outside. What such a run says is held against what it could not write
   (crosscheck.py): the memory of the version with the change against the cards' readings and against step 2's server,
   and results.json against the client's own files and the time the run took; a comparison that does not add up is
   marked "unverified" and judges nothing.
   A candidate that only lacks a measurement has no patch. Its sealed plan is measured shut in (supplement/measure.py
   run), OUT/measured/<name> gets results.json and the accepted schema files the results name, and where there is one,
   plan.py cards them as a schema change and B holds them. Where there is none, no server is started and the card record
   says why.
   Candidates are run as "order" ranks them. "limit_s" is what this program may take from its start: a candidate, and the
   measurement of the ones together, is started only where what it may take is left, reckoned by the server runs and
   card checks this job has timed, and a step still running then ends by this clock, so that the records are written. Of
   a candidate not started, card/<name>.json is {"not_run": why} and nothing else.
4. combined.json, where two or more candidates gained on their own.

--warm-cache (also the runner's programs.card) names a store of warm_cache.py, on a disk that samplings and this program
reach, and trusted as the tree is: what it holds is loaded. Its newest entry of this image, AITER and toolchain is put
in place after the install, so step 2 and the runs after it build only the rest; FlyDSL's and Triton's own caches are
taken only where the kernels they were built from are unchanged. What step 2's run built is added to the store: nothing
of a patch is in it and it is not shut in. Nothing that a shut-in run wrote is ever added. OUT/warm_cache.json says which
entry was used, what was built anyway and what was saved; nothing of the job depends on the store.

With no candidate, step 2 has no run that compiles beforehand, and the workload on the unchanged checkout is run once,
shut in: whether this machine can do what a candidate's measurement needs. compare/baseline.json holds that run and
card/baseline.json whether it served, its memory, the engine's tree core and what was compiled inside.

What runs shut in writes below one directory, which is made anew from a copy before each such run, so that one run
leaves the next nothing: compiled kernels, the load client, a home. What is taken from there is copied by
sandbox.publish's rules before it is read. It is still the word of a machine that ran the patch, and the runner reads it
as that.

--programs: {"install", "fetch", "resolve", "identity", "warm", "shut", "job", "judge", "measure", "kernels",
"watch": [words]} in place of the tree's own, {"homes": [...]} for where credentials are looked for, {"shared":
[...]} as --shared, and {"mounts": [[mount point, file system type], ...]} read as part of the mount table, for a
rehearsal. Every record then says "stand_in": true, and a real run takes none of them."""

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from discover import capture, sandbox, warm_cache  # noqa: E402
from discover.card import crosscheck, memory, server_logs, shut  # noqa: E402
from discover.card.crosscheck import read  # noqa: E402
from discover.flow.stages.compare import judge as gain_of  # noqa: E402
from discover.new_sample import FETCH  # noqa: E402

SYSTEM = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/opt",
    "/etc",
    "/sys",
    "/proc",
    "/sgl-workspace",
    "/dev/dri",
)
CREDENTIAL_FILES = (
    ".ssh",
    ".netrc",
    ".git-credentials",
    ".config/gh",
    ".cache/huggingface/token",
    ".aws",
    ".config/gcloud",
    ".kube/config",
    ".cargo/credentials",
    ".cargo/credentials.toml",
)
TOKEN = "/var/run/secrets/kubernetes.io/serviceaccount/token"
# the seconds a step may take; the runner's deadline for the whole job ends it sooner
INSTALL_S, FETCH_S, CARD_S, MEASURE_S, SHORT_S = 1800, 900, 3600, 7200, 300
# what a run of one server is reckoned at until one of the job's has been timed, what measuring the entries of a
# candidate may take, the servers of a card check, and what is left at the end to write the records
SERVER_S, ENTRIES_S, CHECK_SERVERS, CHECK_SERVER_S, WRITE_S = 600, 600, 3, 150, 60
# a server of a measurement may take longer than the ones timed before it: the measurement's limit has this much over them
SERVER_SLACK = 1.5
COLLECT_S = 1  # how often what has ended below this program is collected while a step runs
LIVE_S = 30  # how often the end of the server log being written is put where whoever looks may read it
SERVED, UNCHECKED = "wired_served", "wired_numbers_unchecked"
# of the server without a change, what one with it is held against
REFERENCE = ("steady_gb", "peak_gb", "kv_tokens", "gb_per_token", "kv_left_gb", "free_gb")
# the files a shut-in run leaves that are read out here
RECORD_SUFFIXES = (".json", ".jsonl", ".log")
# what the sample's plan says of the workload, which the workload resolved here has to say too
AS_SAMPLED = ("registered_sha256", "recipe_sha256", "weights")
# what is left where the shared disk cannot be covered, in the words every isolation record carries it
UNCOVERED = (
    "the shared disk is not covered: a shut-in process can ask whether a path it guesses there exists, how large and "
    "how old it is; it cannot read, list or write it, and has no network to send anything over"
)
RESOLVE = """
import json, sys
from utils.files import sha256_json
from workload import definition
said = definition.resolve(sys.argv[1], [int(sys.argv[2])], *sys.argv[3:])
said["registered_sha256"] = sha256_json(said["registered"]) if "registered" in said else None
print("RESOLVED " + json.dumps(said, default=str))
"""
# run shut in: each line of what it found is a check of isolation_check.json
LOOK = r"""
import errno, json, os, socket, sys
weights, canary, shared, api = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), json.loads(sys.argv[4])

def refused(act):
    try:
        act()
    except PermissionError:
        return True, "refused"
    except FileNotFoundError:
        return True, "not there"
    except OSError as error:
        return error.errno == errno.EROFS, f"errno {error.errno}"
    return False, "it was done"

def unreached(address):
    try:
        socket.create_connection(address, timeout=4).close()
    except OSError as error:
        return error.errno is not None, f"errno {error.errno}"
    return False, f"a connection to {address[0]}:{address[1]} was made"

def created():
    path = os.path.join(weights, ".card-isolation-check")
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    os.unlink(path)

def listed(point):
    try:
        entries = os.listdir(point)
    except PermissionError:
        return True, "refused"
    except FileNotFoundError:
        return True, "not there"
    except OSError as error:
        return False, f"errno {error.errno}"
    return not entries, f"{len(entries)} entries"

def written(point):
    path = os.path.join(point, ".card-isolation-check")
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    os.unlink(path)

def apart(point, file):
    tried = {"list": listed(point),
             "read": refused(lambda: open(file, "rb").read(1)) if file else (True, "no file to try"),
             "write": refused(lambda: written(point))}
    return all(ok for ok, _ in tried.values()), {name: why for name, (_, why) in tried.items()}

def git_settings():
    named = sorted(k for k in os.environ if k.startswith("GIT_CONFIG"))
    return not named, f"{len(named)} of git's variables: {' '.join(named)}"

said = {"git_settings_gone": [git_settings()],
        "egress": [unreached(("1.1.1.1", 443))] + ([unreached(tuple(api))] if api else []),
        "metadata_and_token": [unreached(("169.254.169.254", 80)),
                               refused(lambda: open(sys.argv[5], "rb").read(1))],
        "outside_hidden": [refused(lambda: open(canary, "rb").read(1)),
                           refused(lambda: open(canary, "wb").write(b"x"))],
        "weights_read_only": [refused(created)]}
looked = {name: [all(ok for ok, _ in found), [why for _, why in found]] for name, found in said.items()}
apart_from = {point: apart(point, file) for point, file in shared}
looked["shared_disks_out_of_reach"] = [all(ok for ok, _ in apart_from.values()),
                                       {point: why for point, (_, why) in apart_from.items()} or "no network mounts"]
print("LOOK " + json.dumps(looked))
"""


class Broke(Exception):
    """A step of the machine that did not come to its end."""


def mount_of(table, path):
    """(mount point, file system type) of what holds ``path``: of two mounts on one point, the later one."""
    held = (mount for mount in reversed(table) if shut.within(path, mount[0]))
    return max(held, key=lambda mount: len(mount[0]), default=("/", ""))


def networked(kind):
    return bool(shut.NETWORK_FILE_SYSTEMS.fullmatch(kind))


def a_file_of(directory, most=200):
    """A regular file in ``directory``, or in one of the directories in it, that can be read out here, or None: what a
    shut-in process is then to be refused."""

    def entries(place):
        try:
            with os.scandir(place) as found:
                return list(itertools.islice(found, most))
        except OSError:
            return []

    def readable(found):
        for entry in found:
            try:
                if entry.is_file(follow_symlinks=False) and os.access(entry.path, os.R_OK):
                    return entry.path
            except OSError:
                continue
        return None

    top = entries(directory)
    if file := readable(top):
        return file
    below = [entry.path for entry in top if entry.is_dir(follow_symlinks=False)]
    return next((file for place in below[:20] if (file := readable(entries(place)))), None)


class Stop(Exception):
    """What no later run on this machine could be measured after: nothing more is run."""


class CardBroke(Stop):
    """A card of the job does not multiply two matrices right."""


def git_settings(env):
    """(the KEY names that are shown to hold no credential, what the isolation record says of git's variables).

    GIT_CONFIG_KEY_<n> has KEY in its name, which alone refuses a variable. A container may set git's settings this way,
    to say which checkouts it may read. Those names are let through only where the whole group proves by what it says
    that it is that and nothing else: GIT_CONFIG_COUNT is 1 to 8, KEY_0..KEY_<n-1> and VALUE_0..VALUE_<n-1> are there
    and no other number, every key is exactly safe.directory and every value an absolute path or *, without a newline,
    "@" or "://" (a header or a rewritten address with a token is set the same way). GIT_CONFIG_PARAMETERS, _GLOBAL and
    _SYSTEM refuse whatever else there is. No other name is let through by this, no value is recorded, and a shut-in
    process gets none of GIT_CONFIG* (shut.py)."""
    numbered = sorted(k for k in env if re.fullmatch(r"GIT_CONFIG_(KEY|VALUE)_\d+", k))
    others = sorted(
        k for k in ("GIT_CONFIG_PARAMETERS", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM") if k in env
    )
    count, why = env.get("GIT_CONFIG_COUNT"), None
    said = {"count": count if count is None or re.fullmatch(r"\d{1,3}", count) else "not a number"}
    if others:
        why = f"set: {', '.join(others)}"
    elif count is None and not numbered:
        return [], said | {"ok": True, "names": []}
    elif not re.fullmatch(r"[1-8]", count or ""):
        why = "GIT_CONFIG_COUNT is not 1 to 8"
    elif set(numbered) != {f"GIT_CONFIG_{part}_{n}" for part in ("KEY", "VALUE") for n in range(int(count))}:
        why = "the numbered variables are not the pairs the count says"
    elif any(env[f"GIT_CONFIG_KEY_{n}"] != "safe.directory" for n in range(int(count))):
        why = "a key is not safe.directory"
    else:
        values = [env[f"GIT_CONFIG_VALUE_{n}"] for n in range(int(count))]
        if any(v != "*" and not v.startswith("/") or "\n" in v or "@" in v or "://" in v for v in values):
            why = "a value is not a plain absolute path or *"
    names = [*numbered, *others]
    if why:
        return [], said | {"ok": False, "names": names, "why": why}
    proven = [f"GIT_CONFIG_KEY_{n}" for n in range(int(count))]
    return proven, said | {"ok": True, "names": names, "all_safe_directory": True}


def empty_directory(path):
    """A directory, not a link to one, that can be listed and has no entry at all: an image's ~/.ssh is one and holds
    no credential. Anything else where a credential is kept counts as one."""
    try:
        return not os.path.islink(path) and os.path.isdir(path) and not os.listdir(path)
    except OSError:
        return False


PR_SET_CHILD_SUBREAPER = 36


def subreaper():
    """A process below this one that leaves its parent's session still ends up below this one, and can be ended."""
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "this process could not be made a subreaper")


def below(kept):
    """The processes below this one, those of ``kept`` and all below them left out."""
    children = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                said = Path("/proc", entry, "stat").read_text()
                children.setdefault(int(said.rsplit(")", 1)[1].split()[1]), []).append(int(entry))
            except (OSError, ValueError, IndexError):
                continue
    found, todo = [], [os.getpid()]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in kept and child not in found:
                found.append(child)
                todo.append(child)
    return found


def collect(ours):
    """Collects the processes right below this one that have ended, those of ``ours`` left to who started them."""
    for entry in os.listdir("/proc"):
        if entry.isdigit() and int(entry) not in ours:
            try:
                state, parent = Path("/proc", entry, "stat").read_text().rsplit(")", 1)[1].split()[:2]
                if state == "Z" and int(parent) == os.getpid():
                    os.waitpid(int(entry), os.WNOHANG)
            except (OSError, ValueError, IndexError):
                continue


def waited(process, seconds, kept):
    """``process`` to its end, or 124 after ``seconds``. What ends below this program meanwhile is collected at once: a
    server's helpers outlive it and come here, the subreaper, and a group that holds one which ended and was not
    collected is still there to whoever stops the server, who then waits the whole grace."""
    end = time.monotonic() + seconds
    while True:
        try:
            return process.wait(timeout=max(0, min(COLLECT_S, end - time.monotonic())))
        except subprocess.TimeoutExpired:
            if time.monotonic() >= end:
                return 124
        collect(kept | {process.pid})


def sweep(kept):
    """Ends what a step left below this process: a server or a helper of it that left the group it was started in."""
    for _ in range(50):
        if not (left := below(kept)):
            return
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, os.WNOHANG)
            except (ProcessLookupError, ChildProcessError):
                pass
        time.sleep(0.1)
    raise Broke(f"{len(left)} processes of a step could not be ended")


def logs_of(out, results):
    """{version: the texts of its servers' logs} of a run's directory."""
    logs = {}
    for number, repetition in enumerate(results.get("repetitions") or [], 1):
        log = out / "repetitions" / f"{number}-{repetition.get('version')}" / "server.log"
        if log.is_file():
            logs.setdefault(repetition.get("version"), []).append(log.read_text(errors="replace"))
    return logs


def write(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(said, indent=1) + "\n")
    part.replace(path)


def unsampled(sampled, plan):
    """What of the workload resolved in ``plan`` is not what the sample's plan ``sampled`` says of it."""
    return [key for key in AS_SAMPLED if key in sampled and sampled[key] != plan.get(key)]


def plan_words(card, tree, reviewed, chain, out, concurrency):
    """card/plan.py of the directory ``card`` as a job's candidate is planned; plan_more gives the rest."""
    words = [sys.executable, "-I", "-B", card / "plan.py", "--tree", tree, "--reviewed", reviewed]
    return [str(word) for word in [*words, "--chain", chain, "--out", out, "--concurrency", concurrency]]


def plan_more(record, manifest):
    """The words of card/plan.py for the review record and the sample's manifest, where there are any."""
    words = ["--review-record", str(record)] if record else []
    return words + (["--capture-manifest", str(manifest)] if manifest else [])


def carded(plan_file, digest):
    """The questions of the card plan ``plan_file`` that card the patch of ``digest``."""
    questions = (read(plan_file) or {}).get("questions") or {}
    return [n for n, q in questions.items() if q.get("patch") == digest and not q.get("refused")]


class Machine:
    def __init__(self, job_file, tree, out, programs, shared=(), warm_cache_store=None):
        # when the job's time for this program is up, where it says it, and what a server run of this job has taken
        self.ends, self.server_runs_s, self.check_runs_s = None, [], []
        # the store of warm_cache.py, and its use by this run
        self.store, self.built, self.ended_well = warm_cache_store, None, False
        # the card checks made, the items whose records were begun, and those of them taken since the card was last seen
        # to be right between two items
        self.checks, self.begun, self.since = 0, [], []
        self.job = json.loads(job_file.read_text())
        if limit := self.job.get("limit_s"):
            self.ends = time.monotonic() + limit
        self.at, self.out = job_file.parent, out
        self.programs, self.stand_in = programs, programs is not None
        self.base = Path(tempfile.mkdtemp(prefix="card-job-"))
        # read by what is shut in, written by none of it
        self.trusted, self.work = self.base / "trusted", self.base / "work"
        for directory in (self.trusted, self.work / "tmp", self.work / "home", self.work / "cache", out):
            directory.mkdir(parents=True, exist_ok=True)
        # what runs shut in is read from this machine's own disk: the checkout, these scripts and, of the job directory,
        # the one file a measurement reads. A shared disk that nothing needed is on can then be covered
        self.tree, self.scripts = self.trusted / "tree", self.trusted / "scripts"
        unkept = shutil.ignore_patterns("__pycache__")
        shutil.copytree(tree, self.tree, symlinks=True, ignore=unkept)
        shutil.copytree(HERE.parent.parent, self.scripts, symlinks=True, ignore=unkept)
        self.card = self.scripts / "discover/card"
        self.registered = None
        if registered := (self.job.get("sample") or {}).get("registered"):
            # the recipes the file names are beside it
            beside = self.trusted / "registered"
            shutil.copytree(self.path(registered).parent, beside, symlinks=True)
            self.registered = beside / self.path(registered).name
        self.hub = Path(os.environ["HF_HUB_CACHE"]).resolve()
        # where credentials are looked for on the disk, and what is shared beside what the mount table says
        said = programs or {}
        self.homes = [Path(h) for h in said.get("homes", [Path.home(), "/root"])]
        self.added = [str(directory) for directory in (*shared, *said.get("shared", []))]
        self.stood_for = [tuple(mount) for mount in said.get("mounts", [])]
        self.env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}
        # what the environment names and a run reads is copied to where what is shut in may read it
        if named := os.environ.get("AKLR_EXECUTION_FILE"):
            shutil.copyfile(named, self.trusted / "execution.json")
            self.env["AKLR_EXECUTION_FILE"] = str(self.trusted / "execution.json")
        self.cover = True
        self.toolchain_read = []
        # the server without any change, as read before anything of one ran, and how its run was set up
        self.reference, self.set_up = None, {}
        # the radix tree core every server has to take: the sample's, else that of the run before anything was shut in
        self.sampled_core = None
        if log := (self.job.get("sample") or {}).get("server_log"):
            found = crosscheck.tree_cores(self.path(log).read_text(errors="replace"))
            self.sampled_core = found[0] if len(found) == 1 else None
        self.core = self.sampled_core

    def path(self, name):
        return (self.at / name).resolve()

    def words(self, name, *default):
        return [str(w) for w in (self.programs or {}).get(name, default)]

    def run(self, step, argv, seconds, cwd=None, env=None):
        """``argv`` to its end, its output in OUT/logs/<step>.log; the log's text. Broke where it does not end well.
        The output is written on this machine's disk and copied to OUT afterwards: what is shut in holds no open file
        of a shared disk."""
        log = self.base / "logs" / f"{step}.log"
        log.parent.mkdir(exist_ok=True)
        print(f"== {step}", flush=True)
        began = time.monotonic()
        if (left := self.left()) is not None:  # ended here, with its records written, and not from outside
            seconds = min(seconds, max(1, left - WRITE_S))
        kept = set(below(()))
        with open(log, "w") as held:
            process = subprocess.Popen(
                [str(w) for w in argv],
                cwd=cwd,
                env=env or self.env,
                stdin=subprocess.DEVNULL,
                stdout=held,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = waited(process, seconds, kept)
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)  # the group it was started in, and no other
                except ProcessLookupError:
                    pass
                process.wait()
                sweep(kept)
        print(f"== {step}: exit {code} after {time.monotonic() - began:.0f} s", flush=True)
        (self.out / "logs").mkdir(exist_ok=True)
        shutil.copyfile(log, self.out / "logs" / log.name)
        said = log.read_text(errors="replace")
        if code:
            raise Broke(f"{step} ended {code}: {said[-600:]}")
        return said

    def of_benchmarks(self, step, script, *args, seconds=SHORT_S):
        env = self.env | {"PYTHONPATH": str(self.tree / "benchmarks")}
        return self.run(
            step, [sys.executable, "-B", "-c", script, *args], seconds, self.tree / "benchmarks", env
        )

    # the job's time

    def left(self):
        return None if self.ends is None else self.ends - time.monotonic()

    def server_s(self):
        # the longest a server of this job took; before one did, what the sample's took, where the job says it
        return max(self.server_runs_s, default=self.job.get("server_s") or SERVER_S)

    def servers_of(self, versions, repeats):
        """The servers one `workload measure` starts: of two versions, one more each first, to see what it serves."""
        return versions * (repeats + (versions > 1))

    def measure_s(self, versions, repeats):
        """The most one `workload measure` of ``versions`` versions, ``repeats`` times each, is given: MEASURE_S, or more
        where the servers it starts would not fit in that at what one has taken. run() ends it by the job's time anyway."""
        return max(MEASURE_S, math.ceil(self.servers_of(versions, repeats) * self.server_s() * SERVER_SLACK))

    def too_late(self, needs):
        """Why work that may take ``needs`` seconds is not started, or None."""
        if (left := self.left()) is None or left >= needs + WRITE_S:
            return None
        return f"not started: {max(left, 0):.0f} s of the job's time are left and it may take {needs:.0f} s"

    def needs(self, files):
        """What a candidate may take: its measurement where it lacks one, the card check, and the workload without and
        with it."""
        # the card check's servers answer a few requests and end: far shorter than one the workload is measured on
        check = max([CHECK_SERVERS * CHECK_SERVER_S, *self.check_runs_s])
        workload = self.servers_of(2, self.job["goal"]["repeats"]) * self.server_s()
        return check + workload + (0 if "patch" in files else ENTRIES_S)

    def resolve(self):
        if self.programs and "resolve" in self.programs:
            said = self.run("resolve", self.words("resolve"), SHORT_S)
        else:
            more = [self.registered] if self.registered else []
            said = self.of_benchmarks(
                "resolve", RESOLVE, self.job["workload"], self.job["concurrency"], *more
            )
        return json.loads(next(l for l in said.splitlines() if l.startswith("RESOLVED "))[9:])

    def snapshot(self, weights):
        repo = self.hub / ("models--" + weights["repo"].replace("/", "--"))
        revision = weights.get("revision") or (repo / "refs/main").read_text().strip()
        found = repo / "snapshots" / revision
        if not found.is_dir():
            raise Broke(f"the weights are not cached: {weights['repo']}")
        return found

    # shut in

    def shut(self, argv, write):
        """``argv`` as it is started shut in, writing below ``write``."""
        if self.programs and "shut" in self.programs:
            return self.words("shut") + [str(w) for w in argv]
        readable = [
            *SYSTEM,
            str(self.hub),
            str(self.trusted),
            sys.prefix,
            sys.base_prefix,
            *self.toolchain_read,
        ]
        words = [sys.executable, "-I", "-B", self.scripts / "discover/userns.py"]
        words += [sys.executable, "-I", "-B", self.card / "shut.py"]
        words += [
            "--read",
            ":".join(readable),
            "--write",
            write,
            *self.covering(),
            "--",
        ]
        return [str(w) for w in [*words, *argv]]

    def shut_env(self):
        work = self.work
        return self.env | {
            "TMPDIR": f"{work}/tmp",
            "HOME": f"{work}/home",
            "XDG_CACHE_HOME": f"{work}/cache",
            "HF_HUB_OFFLINE": "1",
        }

    def fresh(self):
        """The work directory as it was before anything was shut in."""
        if self.work.is_symlink() or self.work.is_file():
            self.work.unlink()
        elif self.work.exists():
            shutil.rmtree(self.work)
        shutil.copytree(self.trusted / "pristine", self.work, symlinks=True)

    def take(self, made, label):
        """The records a shut-in run left below ``made``, a directory of the work directory, copied to one it cannot
        write: regular files reached by no link, each by sandbox.publish."""
        made = Path(made)
        if made.parent != self.work or not stat.S_ISDIR(os.lstat(made).st_mode):
            raise Broke(f"{made.name}: what was to hold the records is no directory")
        target = self.base / "taken" / label
        target.mkdir(parents=True)
        try:
            count, size = 0, 0
            for folder, _directories, files in os.walk(made):  # a link to a directory is not gone into
                for name in files:
                    source = Path(folder) / name
                    held = os.lstat(source)
                    if source.suffix not in RECORD_SUFFIXES or not stat.S_ISREG(held.st_mode):
                        continue
                    count, size = count + 1, size + held.st_size
                    if count > sandbox.MADE_FILES or size > sandbox.MADE_BYTES:
                        raise Broke(f"{label}: more records were made than a program of the job's hands back")
                    destination = target / source.relative_to(made)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    sandbox.publish(source, destination)
        finally:
            self.bring_back(label)  # as far as they were copied
        return target

    def bring_back(self, label):
        """OUT/records/<label>: the records kept of a run, with what was made of them since. They are on this machine's
        disk, which goes with it, and are what says why a step did not end well."""
        kept = self.base / "taken" / label
        if not kept.is_dir():
            return
        try:
            (self.out / "records").mkdir(exist_ok=True)
            sandbox.publish(kept, self.out / "records" / label)
        except (OSError, ValueError) as error:
            print(
                f"the records of {label} were not brought back: {type(error).__name__}: {error}", flush=True
            )

    def card_fault(self, plan):
        """What a small product on each card of the job, in a process of its own, says against the card; "" where it is
        right. A kernel that crashed may leave a card that gives wrong numbers and no error."""
        if self.stand_in and "check" not in self.programs:
            return ""
        if (left := self.left()) is not None and left < SHORT_S:
            print("no card check: the job's time is nearly up", flush=True)
            return ""
        check = self.words("check", sys.executable, "-B", self.scripts / "discover/supplement/crash.py")
        for device in range(plan.get("gpus") or 1):
            self.checks += 1
            try:
                self.run(f"card-check-{self.checks}", [*check, f"cuda:{device}"], SHORT_S)
            except Broke as broke:
                return f"cuda:{device}: {broke}"[:600]
        return ""

    def hold_to_the_card(self, plan, found=""):
        """Stop where a card of the job is broken, as ``found`` says it was found or as a check says now. What was recorded of the items says so: what was taken since the card
        was last seen right between two items may be of the broken card and is not to be judged ("suspect"); what was
        taken before that keeps its numbers."""
        if not (fault := found or self.card_fault(plan)):
            return
        why = f"the card is broken: {fault}"
        for item in self.begun:
            suspect = item in self.since
            compared = self.out / ("combined.json" if item == "combined" else f"compare/{item}.json")
            if suspect and (said := read(compared)):
                write(compared, said | {"outcome": "unverified", "error": why})
            if item != "combined":
                record = read(self.out / f"card/{item}.json") or {"stand_in": self.stand_in}
                write(
                    self.out / f"card/{item}.json", record | {"card_broke": {"why": why, "suspect": suspect}}
                )
        raise CardBroke(why)

    def mounts(self):
        return shut.mounts() + self.stood_for

    def added_places(self):
        return [os.path.realpath(directory) for directory in self.added if os.path.isdir(directory)]

    def shared_places(self):
        """What a shut-in process is to reach nothing of: every mount point of a network file system but the one the
        weights are read from, each nested one on its own, and the directories the runner adds."""
        table = self.mounts()
        weights = mount_of(table, os.path.realpath(self.hub))[0]
        mounted = {os.path.realpath(point) for point, kind in table if networked(kind)}
        return sorted((mounted - {weights}) | set(self.added_places()))

    def covering(self):
        """shut.py's words for what it covers where it may mount: the network file systems, and each added directory
        that holds nothing a shut-in process is to reach."""
        if not self.cover:
            return []
        needed = [os.path.realpath(path) for path in (self.base, self.hub, sys.prefix, sys.base_prefix)]
        clear = [d for d in self.added_places() if not any(shut.within(path, d) for path in needed)]
        return ["--cover-network", *(word for directory in clear for word in ("--cover", directory))]

    def on_the_shared_disk(self):
        """What a shut-in process is to read or write that is on a shared disk, and the mount the weights are on: those
        have to be on a file system of their own, which no other network file system is mounted below."""
        table, added = self.mounts(), self.added_places()
        found = []
        needed = {"the job's local directory": self.base, "the interpreter": sys.prefix}
        for what, path in (needed | {"the interpreter's base": sys.base_prefix}).items():
            real = os.path.realpath(path)
            if networked(mount_of(table, real)[1]) or any(shut.within(real, d) for d in added):
                found.append(what)
        hub = os.path.realpath(self.hub)
        point, kind = mount_of(table, hub)
        below = (p for p, k in table if networked(k) and p != point and shut.within(p, point))
        if (networked(kind) and any(below)) or any(shut.within(hub, d) for d in added):
            found.append("the weights")
        return found, point

    # 1. isolation

    def isolation(self, weights):
        checks = {}

        def check(name, ok, evidence):
            checks[name] = {"ok": bool(ok), "evidence": evidence}

        proven, git = git_settings(os.environ)
        named = sorted(k for k in os.environ if shut.CREDENTIAL.search(k) and k not in proven)
        git_holds = git.pop("ok")
        check("credentials_environment", not named and git_holds, {"names": named, "git_settings": git})
        places = sorted({str(home / name) for home in self.homes for name in CREDENTIAL_FILES})
        there = [place for place in places if os.path.lexists(place)]
        empty = [place for place in there if empty_directory(place)]
        held = [place for place in there if place not in empty]
        check("credentials_disk", not held, {"present": held, "empty_directory": empty})
        shared_needed, weights_on = self.on_the_shared_disk()
        evidence = {"on_it": shared_needed, "weights_on_the_mount": weights_on}
        check("nothing_needed_on_the_shared_disk", not shared_needed, evidence)
        canary = self.base / "canary"
        canary.write_text("outside what is shut in\n")
        host, port = (
            os.environ.get("KUBERNETES_SERVICE_HOST"),
            os.environ.get("KUBERNETES_SERVICE_PORT", "443"),
        )
        shared = [[place, a_file_of(place)] for place in self.shared_places()]
        look = [
            sys.executable,
            "-B",
            "-c",
            LOOK,
            weights,
            canary,
            json.dumps(shared),
            json.dumps([host, int(port)] if host else []),
            TOKEN,
        ]
        try:
            said = self.look(look)
            found = json.loads(next(l for l in said.splitlines() if l.startswith("LOOK "))[5:])
        except (Broke, StopIteration, ValueError) as error:
            check("shut_in", False, str(error)[:600])
        else:
            check("shut_in", True, "a process was started shut in")
            for name, (ok, why) in found.items():
                check(name, ok, why)
        passed = all(one["ok"] for one in checks.values())
        said = {"passed": passed, "checks": checks, "residual": [] if self.cover else [UNCOVERED]}
        write(self.out / "isolation_check.json", said | {"stand_in": self.stand_in})
        return passed

    def look(self, argv):
        """What the look from inside said. Where the container's policy denies mount, shut.py starts nothing that was
        to cover: then, and only then, without the cover, for this and every later run."""
        try:
            return self.run("isolation", self.shut(argv, self.work), SHORT_S, self.work, self.shut_env())
        except Broke:
            log = (self.base / "logs/isolation.log").read_text(errors="replace")
            if not re.search(r"^shut\.py: PermissionError: \[Errno \d+\] mount of ", log, re.MULTILINE):
                raise
        self.cover = False
        return self.run(
            "isolation-uncovered", self.shut(argv, self.work), SHORT_S, self.work, self.shut_env()
        )

    # 2. install

    def install(self, plan):
        cache = self.work / "cache/install"
        framework, source = plan["framework"]["id"], plan["recipe"].get("aiter", "image")
        script = self.words(
            "install", "bash", self.tree / "scripts/install_aklr.sh", cache, framework, source
        )
        self.run("install", script, INSTALL_S, self.tree, self.env | {"PYTHONUNBUFFERED": "1"})
        if (file := cache / "aklr.env").is_file():
            self.env |= dict(line.split("=", 1) for line in file.read_text().splitlines() if line)
        client = plan["client"]
        if self.programs and "fetch" in self.programs:
            self.run("fetch", self.words("fetch"), FETCH_S)
        else:
            self.of_benchmarks(
                "fetch", FETCH, client["repo"], client["sha"], self.work / "version", seconds=FETCH_S
            )
        # AITER builds modules into its own package unless told otherwise, and the package is read-only shut in
        if not self.env.get("AITER_JIT_DIR") and not self.stand_in:
            import importlib.util

            found = importlib.util.find_spec("aiter")
            packaged = Path(found.origin).parent / "jit" if found and found.origin else None
            built = self.work / "cache/aiter-jit"
            built.mkdir(parents=True, exist_ok=True)
            for module in packaged.glob("*.so") if packaged else []:
                shutil.copy2(module, built / module.name)
            self.env["AITER_JIT_DIR"] = str(built)

    def toolchain(self):
        """SGLang builds its Rust tree core at the install, below HOME, and at a server's start looks for it there and
        asks cargo and rustc; without either it takes its Python one, which only its log says. What is shut in has a
        HOME of its own: the built extension is put there, and the toolchain is readable."""
        home = self.homes[0]
        built = home / ".cache/sglang/rust_extensions"
        if built.is_dir():
            made = self.work / "home/.cache/sglang/rust_extensions"
            shutil.copytree(built, made, symlinks=True, ignore=shutil.ignore_patterns("targets"))
        if (home / ".rustup").is_dir():
            (self.work / "home/.rustup").symlink_to(home / ".rustup")
            self.toolchain_read = [str(home / ".rustup"), str(home / ".cargo/bin")]

    def image(self):
        """The image this machine runs, by digest: what the job names, else the sample's, which the runner starts."""
        sample = self.job.get("sample") or {}
        sampled = read(self.path(sample["plan"])) if sample.get("plan") else None
        return self.job.get("image_ref") or (sampled or {}).get("image")

    def identity(self, plan):
        """(this machine in the words of a warm cache manifest, the file AITER is imported from)."""
        if self.programs and "identity" in self.programs:
            said = self.run("identity", self.words("identity"), SHORT_S)
            found = json.loads(next(l for l in said.splitlines() if l.startswith("IDENTITY "))[9:])
            return found["identity"], found["aiter_file"]
        installed = capture.image_identity(self.tree, plan["framework"]["id"], self.env, self.base)
        aiter, source = installed[capture.AITER], plan["recipe"].get("aiter", "image")
        said = warm_cache.identify(self.tree, self.image(), aiter["commit"], source, installed["versions"])
        return said, aiter["file"]

    def restore_built(self, plan):
        """The store's entry for this machine, put in place before anything serves."""
        if not self.store:
            return
        try:
            identity, aiter_file = self.identity(plan)
            env = self.env | plan["recipe"].get("launch", {}).get("env", {})
            jit = warm_cache.modules_directories(env, aiter_file)
            cache = self.work / "cache/install"
            cache.mkdir(parents=True, exist_ok=True)
            self.built = warm_cache.Warm(self.store, self.tree, cache, jit, identity)
        except (Broke, StopIteration, subprocess.SubprocessError, *warm_cache.ERRORS) as error:
            why = f"{type(error).__name__}: {error}"
            print(f"no warm cache: {why}", flush=True)
            write(self.out / "warm_cache.json", {"used": None, "why": why})
            return
        record = self.built.restore()
        print(f"warm cache: {record['used'] or record['why']}", flush=True)
        write(self.out / "warm_cache.json", record)

    def keep_built(self):
        """What the run on the unchanged checkout built, added to the store: the one run here that nothing of a patch is
        in and that was not shut in. AITER's modules only where it ended well, else one may be half written."""
        if not self.built:
            return
        made_by = {"by": "the card job", "workload": self.job["workload"]}
        made_by["concurrency"] = self.job["concurrency"]
        record = self.built.save(with_modules=self.ended_well, made_by=made_by)
        print(f"warm cache: saved {record['saved'] or record.get('not_saved')}", flush=True)
        write(self.out / "warm_cache.json", record)

    def watched(self, step, words, env, made, seconds):
        """A measurement run with the cards' memory watched from outside: (the looks, what a card holds, when the run
        began and ended)."""
        samples = self.base / f"memory-{step}.jsonl"
        watch = self.words("watch", sys.executable, "-I", "-B", HERE / "memory.py", "watch")
        watcher = subprocess.Popen(
            [*watch, "--tree", str(self.tree), "--out", str(samples)], env=self.env, start_new_session=True
        )
        ran = threading.Event()
        follower = threading.Thread(target=self.follow, args=(step, made, ran), daemon=True)
        follower.start()
        began, self.ended_well = time.time(), False
        try:
            self.run(step, words, seconds, self.tree / "benchmarks", env)
            self.ended_well = True
        except Broke as broke:
            print(broke, flush=True)  # results.json says what came of it
        finally:
            window = (began, time.time())
            os.killpg(watcher.pid, signal.SIGKILL)
            watcher.wait()
            ran.set()
            follower.join()
            server_logs.keep(self.work, made, self.out / "logs/servers", step)
        if not samples.is_file():
            return [], None, window
        return memory.looks(samples), memory.total_gb(samples), window

    def follow(self, step, made, ran):
        """Until ``ran``: the end of the step's server log, into this program's own logs."""
        while not ran.wait(LIVE_S):
            try:
                server_logs.follow(self.work, made, self.base / "logs" / f"server-{step}.log")
            except OSError as error:  # for whoever looks only: the run does not depend on it
                print(f"the server log could not be followed: {type(error).__name__}: {error}", flush=True)

    def warm(self):
        """One run of the workload on the unchanged checkout, out here: what it compiles without a candidate is then
        not compiled again in each shut-in run, and what its server holds is what one with a change is held against.
        Nothing of a patch is imported."""
        version = self.trusted / "version-warm.json"
        write(
            version,
            {"checkout": str(self.tree), "new_kernels": [], "overrides": self.job.get("overrides", {})},
        )
        out = self.work / "warm"
        words = self.words("warm", sys.executable, "-B", "-m", "workload", "measure")
        words += self.measured_words([version], 1, out)
        env = self.env | {"PYTHONPATH": str(self.tree / "benchmarks")}
        looked, total, _ = self.watched("warm", words, env, "warm", self.measure_s(1, 1))
        if results := read(out / "results.json"):
            logs = logs_of(out, results)
            side = memory.record(looked, results, logs, 0, with_it="A")
            self.reference = {name: side[name] for name in REFERENCE if name in side} | {"total_gb": total}
            self.set_up = crosscheck.configured(results, "A")
            self.same_core(logs)

    def same_core(self, logs):
        """Stop where a server took another radix tree core than the sample's: another engine than the one the
        hotspots were read from. SGLang takes its Python one without failing where the Rust one cannot be had."""
        found = crosscheck.tree_cores("\n".join(text for texts in logs.values() for text in texts))
        if self.core is None and len(found) == 1:
            self.core = found[0]
        elif found and found != [self.core]:
            raise Stop(f"a server took the tree core {', '.join(found)}, not {self.core}")

    def measured_words(self, versions, repeats, out):
        """The arguments of `workload measure`."""
        words = ["--workload", self.job["workload"], "--concurrency", str(self.job["concurrency"])]
        words += [word for version in versions for word in ("--version", str(version))]
        words += ["--repeats", str(repeats), "--out", str(out), "--work", str(self.work / "version")]
        return words + (["--registered", str(self.registered)] if self.registered else [])

    # 3. one candidate

    def tree_with(self, name, patches, schemas=None):
        """A copy of the checkout with ``patches`` applied and the files of ``schemas``, {path in the tree:
        (digest, file)}, put there, which what is shut in reads and does not write."""
        made = self.trusted / name
        shutil.copytree(self.tree, made, symlinks=True)
        for patch in patches:
            self.run(
                f"apply-{name}", ["git", "-c", f"safe.directory={made}", "-C", made, "apply", patch], SHORT_S
            )
        for path, (_, file) in (schemas or {}).items():
            target, held = made / path, self.tree / path
            if target.is_symlink() or not target.parent.resolve().is_relative_to(made.resolve()):
                raise Broke(f"{path}: the tree has a link there")
            if (target.read_bytes() if target.is_file() else None) != (
                held.read_bytes() if held.is_file() else None
            ):
                raise Broke(f"a patch changes {path}, which a measured file replaces")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
        return made

    def card_check(self, item, files, weights):
        """What judge.json says of the candidate's question."""
        plan = self.trusted / f"plan-{item}"
        patch = self.path(files["patch"])
        reviewed = self.trusted / f"reviewed-{item}.txt"
        reviewed.write_text(hashlib.sha256(patch.read_bytes()).hexdigest() + "\n")
        chain, concurrency = self.path(files["chain"]), self.job["concurrency"]
        words = plan_words(self.card, self.tree, reviewed, chain, plan, concurrency)
        record = self.path(files["record"]) if files.get("record") else None
        manifest = (self.job.get("sample") or {}).get("manifest")
        words += plan_more(record, self.path(manifest) if manifest else None)
        try:
            print(self.run(f"plan-{item}", words, SHORT_S), flush=True)
        except Broke as broke:
            raise Broke(f"no card plan: {broke}") from None
        # the chain may hold other candidates: this one's question is the one of its patch, which the plan cards
        digest = hashlib.sha256(patch.read_bytes()).hexdigest()
        names = carded(plan / "plan.json", digest)
        if len(names) != 1:
            raise Broke(f"the plan cards {len(names)} questions of this patch")
        name, contract = names[0], read(plan / "plan.json")["questions"][names[0]].get("contract")
        return self.run_plan(item, plan, weights, names)[name] | {"contract": contract}

    def run_plan(self, item, plan, weights, names):
        """{name: its verdict of judge.json} for the questions ``names`` of the card plan ``plan``, run shut in."""
        self.fresh()
        runs = self.work / f"card-{item}"
        job = self.words("job", sys.executable, "-B", self.card / "job.py")
        job += ["--plan", str(plan), "--tree", str(self.tree), "--weights", str(weights), "--out", str(runs)]
        job += ["--deadline", str(CARD_S - 300)]
        began = time.monotonic()
        try:
            self.run(f"card-{item}", self.shut(job, self.work), CARD_S, self.work, self.shut_env())
        except Broke as broke:
            print(broke, flush=True)  # job.py ends 1 where a question did not pass: the verdicts say which
        self.check_runs_s.append(time.monotonic() - began)
        # made again out here, from what the servers left, so that the verdict is not the word of a file they could write
        runs = self.take(runs, f"card-{item}")
        verdicts = runs / "judge.json"
        verdicts.unlink(missing_ok=True)
        judge = self.words("judge", sys.executable, "-I", "-B", self.card / "judge.py")
        try:
            self.run(f"judge-{item}", [*judge, "--plan", plan, "--runs", runs], SHORT_S)
        finally:
            self.bring_back(f"card-{item}")  # judge.json, or what was there where it came to none
        said = read(verdicts) or {}
        if missing := [name for name in names if not isinstance(said.get(name), dict)]:
            raise Broke(f"no verdict of {', '.join(missing)}")
        return {name: said[name] for name in names}

    # a candidate that only lacks a measurement

    def measure_entries(self, item, sealed):
        """The sealed plan of a measurement (supplement/measure.py) run shut in on the card. OUT/measured/<item> gets
        its results.json and, of accepted/, the files the results name, each as they name it. ({path in the tree:
        (digest, file)}, the results)."""
        entries = {one["schema"] for one in json.loads((sealed / "plan.json").read_bytes())["entries"]}
        if not (image := self.job.get("image_ref")):
            raise Broke("the job names no image (image_ref)")
        self.fresh()
        made = self.work / f"measured-{item}"
        words = self.words(
            "kernels", sys.executable, "-B", self.scripts / "discover/supplement/measure.py", "run"
        )
        words += ["--plan", str(sealed), "--tree", str(self.tree), "--image", image, "--out", str(made)]
        try:
            self.run(f"measured-{item}", self.shut(words, self.work), CARD_S, self.work, self.shut_env())
        except Broke as broke:
            print(broke, flush=True)  # results.json says how far it came
        runs = self.take(made, f"measured-{item}")
        try:
            results = json.loads((runs / "results.json").read_bytes())  # a list, one result a schema file
            names = [one["schema"] for one in results]
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            raise Broke("the measurement left no results") from None
        if not isinstance(results, list) or not all(isinstance(name, str) for name in names):
            raise Broke("the measurement's results are not a list of results")
        out = self.out / "measured" / item
        out.mkdir(parents=True)
        shutil.copyfile(runs / "results.json", out / "results.json")
        accepted = {}
        for one in results:
            if not (said := one.get("accepted")):
                continue
            name = one["schema"]
            # the name is one the sealed plan has: nothing the run wrote is taken as a path of its own
            if name not in entries or Path(name).is_absolute() or ".." in Path(name).parts:
                raise Broke(f"an accepted file of no entry of the plan: {name}")
            source = runs / "accepted" / name
            if said.get("file") != name or said.get("tree") != name or not source.is_file():
                raise Broke(f"{name}: the accepted file is not named or not there as the plan has it")
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != said.get("sha256"):
                raise Broke(f"{name}: the accepted file is not the one the result names")
            target = out / "accepted" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            accepted[name] = (said["sha256"], target)
        return accepted, results

    def card_of_schemas(self, item, sealed, accepted, weights):
        """The verdicts of the questions plan.py cards of the accepted files, {question: verdict}."""
        plan, reviewed = self.trusted / f"plan-{item}", self.trusted / f"reviewed-{item}.txt"
        # what was reviewed before the machine are the frozen files; plan.py holds each accepted file to its frozen one
        entries = json.loads((sealed / "plan.json").read_bytes())["entries"]
        reviewed.write_text("".join(f"{one['sha256']}\n" for one in entries))
        words = [
            sys.executable,
            "-I",
            "-B",
            self.card / "plan.py",
            "--tree",
            self.tree,
            "--reviewed",
            reviewed,
        ]
        words += [
            "--schemas",
            self.out / "measured" / item,
            "--frozen",
            sealed,
            "--server",
            sealed / "server.json",
        ]
        words += ["--out", plan, "--concurrency", self.job["concurrency"]]
        for contract, function in sorted((self.job.get("sites") or {}).get(item, {}).items()):
            words += ["--site", f"{contract}={function}"]
        if manifest := (self.job.get("sample") or {}).get("manifest"):
            words += ["--capture-manifest", self.path(manifest)]
        try:
            print(self.run(f"plan-{item}", words, SHORT_S), flush=True)
        except Broke as broke:
            raise Broke(f"no card plan: {broke}") from None
        questions = (read(plan / "plan.json") or {}).get("questions") or {}
        schemas = {name: said for name, said in questions.items() if said.get("kind") == "schema"}
        if refused := {name: said["refused"] for name, said in schemas.items() if said.get("refused")}:
            raise Broke(f"the plan refuses the accepted files: {json.dumps(refused)[:1000]}")
        if not schemas:
            raise Broke("the plan cards no question of the accepted files")
        said = self.run_plan(item, plan, weights, sorted(schemas))
        return {name: verdict | {"contract": schemas[name]["contract"]} for name, verdict in said.items()}

    def measure(self, label, b_tree, plan):
        """The workload on the checkout (A) and, where there is one, on ``b_tree`` (B); (results.json, the memory
        record, {version: its servers' logs})."""
        out, versions = self.work / f"compare-{label}", {}
        for name, tree in (("A", self.tree), *([("B", b_tree)] if b_tree else [])):
            versions[name] = self.trusted / f"version-{label}-{name}.json"
            write(
                versions[name],
                {"checkout": str(tree), "new_kernels": [], "overrides": self.job.get("overrides", {})},
            )
        self.fresh()
        words = self.words("measure", sys.executable, "-B", "-m", "workload", "measure")
        words += self.measured_words(versions.values(), self.job["goal"]["repeats"], out)
        env = self.shut_env() | {"PYTHONPATH": str(self.tree / "benchmarks")}
        step, made = f"measure-{label}", f"compare-{label}"
        began = time.monotonic()
        limit = self.measure_s(len(versions), self.job["goal"]["repeats"])
        looked, total, window = self.watched(step, self.shut(words, self.work), env, made, limit)
        took = (time.monotonic() - began) / (len(versions) * self.job["goal"]["repeats"])
        out = self.take(out, f"compare-{label}")
        results = read(out / "results.json")
        if results is None:
            raise Broke("the measurement left no results")
        logs, with_it = logs_of(out, results), "B" if b_tree else "A"
        vram = memory.record(looked, results, logs, 0, with_it=with_it) | {"total_gb": total}
        unserved = crosscheck.unserved(out, results, plan)
        for version, why in crosscheck.restarted(logs).items():
            unserved.setdefault(version, []).extend(why)
        self.same_core(logs)
        # with no change at all, the run is its own reference
        reference, differs = vram, []
        if b_tree:
            reference = self.reference
            mine = [crosscheck.configured(results, version) for version in "AB"]
            differs = sorted({name for one in mine for name in crosscheck.unlike(self.set_up, one)})
        load = crosscheck.load_tokens(plan, self.job["concurrency"])
        vram = crosscheck.judged(vram, reference, unserved.get(with_it, []), load, differs)
        if b_tree:
            vram["without"] = reference
            vram["more"] = {
                name: round(vram[name] - reference[name], 2)
                if reference and vram.get(name) is not None and reference.get(name) is not None
                else None
                for name in ("steady_gb", "peak_gb", "kv_left_gb", "free_gb")
            }
        faults = crosscheck.unadded(out, results, window) + [
            why for found in unserved.values() for why in found
        ]
        if faults and results.get("outcome") == "measured":
            results |= {"outcome": "unverified", "error": "; ".join(faults)[:2000]}
        if results.get("outcome") == "measured":
            self.server_runs_s.append(took)
        return results | {"checked": crosscheck.CHECKED}, vram, logs

    def candidate(self, item, files, weights, plan):
        """Card and compare one candidate; ([(digest, patch)], {path in the tree: (digest, file)}) of what B held, for
        the measurement of the ones together, or None where nothing was served."""
        record = {"stand_in": self.stand_in}
        record["vram"] = {
            "fits": None,
            "steady_gb": None,
            "peak_gb": None,
            "kv_left_gb": None,
            "kv_needed_gb": None,
        }
        patches, schemas = [], {}
        if "patch" in files:
            patch = self.path(files["patch"])
            patches = [(hashlib.sha256(patch.read_bytes()).hexdigest(), patch)]
            record["patch_sha256"] = patches[0][0]
            verdicts = {item: self.card_check(item, files, weights)}
        else:
            sealed = self.trusted / f"measure-plan-{item}"
            shutil.copytree(self.path(files["measure_plan"]), sealed, symlinks=True)
            schemas, results = self.measure_entries(item, sealed)
            # it checked the card after a crash, found it broken and stopped: nothing more is to run on it
            if broken := [one for one in results if one.get("card_sound") is False]:
                self.hold_to_the_card(
                    plan, f"the measurement of {item} found it so after a crash: {broken[0]}"[:600]
                )
            # a run that ended part way says nothing of what it had not come to: the record says how much that is
            unsaid = not_measured(sealed, results)
            if unsaid:
                record["measure"] = unsaid
            if not schemas:
                record["measure"] = why_not_accepted(results) | unsaid
                record["server_stopped"] = True  # no server was started
                write(self.out / f"card/{item}.json", record)
                return None
            record["schemas"] = {path: digest for path, (digest, _) in schemas.items()}
            verdicts = self.card_of_schemas(item, sealed, schemas, weights)
        evidence = {
            name: {"outcome": v.get("outcome"), "why": v.get("why"), "served_calls": served_calls(v)}
            for name, v in verdicts.items()
        }
        record["hit"] = {
            "served": all(
                e["outcome"] in (SERVED, UNCHECKED) or e["served_calls"] > 0 for e in evidence.values()
            ),
            "evidence": evidence[item] if "patch" in files else evidence,
        }
        # only a comparison that was made and found nothing above the engine's says so
        passed = all(e["outcome"] == SERVED for e in evidence.values())
        record["precision"] = {"above_native": not passed}
        if passed:
            write(self.out / f"card/{item}.json", record)  # kept where the card is found broken now
            self.hold_to_the_card(
                plan
            )  # its card servers may have left a card the comparison is not to run on
            b_tree = self.tree_with(f"tree-{item}", [patch for _, patch in patches], schemas)
            results, record["vram"], _ = self.measure(item, b_tree, plan)
            write(self.out / f"compare/{item}.json", results | {"candidate": in_b(patches, schemas)})
        record["server_stopped"] = True  # every group was killed by its run
        write(self.out / f"card/{item}.json", record)
        return patches, schemas

    # no candidate

    def baseline(self, plan):
        results, vram, logs = self.measure("baseline", None, plan)
        write(self.out / "compare/baseline.json", results | {"candidate": {"patches": []}})
        said = "\n".join(logs.get("A", []))
        record = {
            "outcome": results.get("outcome"),
            "error": results.get("error"),
            "vram": {name: value for name, value in vram.items() if name not in ("without", "more")},
            "tree_core": {
                "took": crosscheck.tree_cores(said),
                "expected": self.sampled_core,
                "python_because": sorted(set(re.findall(r"Using the Python TreeCore: (.+)", said))),
            },
            "compiled": self.compiled(said),
            "server_stopped": True,
            "stand_in": self.stand_in,
        }
        write(self.out / "card/baseline.json", record)

    def compiled(self, said):
        """What the last shut-in run compiled that was not there before it, by the compile caches and by AITER's lines
        in the servers' logs, ``said``."""
        before, after = self.trusted / "pristine", self.work
        old, new = (warm_cache.held(root / "cache/install") for root in (before, after))
        asked = warm_cache.asked_for(after / "cache/install")
        lines = {"started": "start build", "finished": "finish build", "failed": "failed jit build"}
        aiter = {
            what: sorted(set(re.findall(rf"{words} \[([^\]\n]+)\]", said))) for what, words in lines.items()
        }
        if jit := self.env.get("AITER_JIT_DIR"):
            at = Path(jit).relative_to(self.work)
            aiter["modules"] = sorted(warm_cache.modules(after / at) - warm_cache.modules(before / at))
        return {
            "caches": {name: len(new[name] - old[name]) for name in new},
            # a lock is left of what was asked for; these two name the entry it was to become
            "asked_and_not_built": {
                name: sorted(asked[name] - new[name]) for name in ("aklr-kernels/hip", "flydsl-runtime")
            },
            "aiter": aiter,
        }

    # 4. together

    def combined(self, done, plan):
        # gain_of reads workload.measure, which is of the tree's benchmarks wherever these scripts were unpacked
        if (place := str(self.tree / "benchmarks")) not in sys.path:
            sys.path.append(place)
        patches, schemas, count = [], {}, 0
        for item, (mine, files) in done.items():
            results = read(self.out / f"compare/{item}.json")
            digests = [digest for digest, _ in mine]
            shas = {path: digest for path, (digest, _) in files.items()}
            if not results or gain_of(results, self.job["goal"], digests, self.stand_in, shas)[0] != "passed":
                continue
            if clash := [
                path for path, (digest, _) in files.items() if schemas.get(path, (digest,))[0] != digest
            ]:
                print(f"combined leaves {item} out: another changes {clash[0]} differently", flush=True)
                continue
            patches, schemas, count = patches + mine, schemas | files, count + 1
        if count < 2:
            return
        if why := self.too_late(self.servers_of(2, self.job["goal"]["repeats"]) * self.server_s()):
            print(f"no combined measurement: {why}", flush=True)
            return
        self.hold_to_the_card(plan)
        self.since = ["combined"]
        self.begun.append("combined")
        b_tree = self.tree_with("tree-combined", [patch for _, patch in patches], schemas)
        results, record, _ = self.measure("combined", b_tree, plan)
        write(self.out / "combined.json", results | {"candidate": in_b(patches, schemas), "vram": record})

    def as_sampled(self, plan):
        """Broke where the workload resolved here is not the one the sample was taken of."""
        if not (name := (self.job.get("sample") or {}).get("plan")):
            return
        if (sampled := read(self.path(name))) is None:
            raise Broke("the sample's plan cannot be read")
        if other := unsampled(sampled, plan):
            raise Broke(f"the workload here is not the one that was sampled: {', '.join(other)}")

    def main(self):
        plan = self.resolve()
        self.as_sampled(plan)
        weights = self.snapshot(plan["weights"])
        if not self.isolation(weights):
            print("the isolation check did not pass: no server is started", flush=True)
            return 0
        try:
            self.run_workload(plan, weights)
        except Stop as stop:
            print(f"stopped: {stop}", flush=True)
            said = {"why": str(stop), "stand_in": self.stand_in}
            if isinstance(stop, CardBroke):
                said["card_broke"] = True
            write(self.out / "stopped.json", said)
        return 0

    def run_workload(self, plan, weights):
        """Steps 2 to 4."""
        self.install(plan)
        self.toolchain()
        self.restore_built(plan)
        if self.job["candidates"]:
            self.warm()
            self.keep_built()
            shutil.rmtree(self.work / "warm", ignore_errors=True)
            # Of what the warm-up made in the measurements' --work, the client's checkout alone stays for the runs after
            # it, which take it without the network. A measurement makes the rest for itself, and does not start where a
            # version's import path is there already.
            for made in (self.work / "version").glob("*"):
                if made.name != "inferencex":
                    shutil.rmtree(made) if made.is_dir() and not made.is_symlink() else made.unlink()
            # the client's checkout has to be as fetched for the runs after this one to take it without the network
            for made in list((self.work / "version/inferencex").rglob("__pycache__")):
                shutil.rmtree(made)
        shutil.copytree(self.work, self.trusted / "pristine", symlinks=True)
        if not self.job["candidates"]:
            try:
                self.baseline(plan)
            except (Broke, OSError, ValueError, KeyError) as error:
                print(f"no baseline record: {type(error).__name__}: {error}", flush=True)
            if (
                self.built
            ):  # what of the entry the run hit and what it built anyway; it was shut in: nothing is saved
                write(self.out / "warm_cache.json", self.built.count())
            return
        done, candidates = {}, self.job["candidates"]
        ranked = [item for item in self.job.get("order", ()) if item in candidates]
        for item in ranked + sorted(set(candidates) - set(ranked)):
            files = candidates[item]
            if why := self.too_late(self.needs(files)):
                print(f"{item}: {why}", flush=True)
                write(self.out / f"card/{item}.json", {"not_run": why, "stand_in": self.stand_in})
                continue
            self.hold_to_the_card(plan)
            self.since = [item]
            self.begun.append(item)
            try:
                if held := self.candidate(item, files, weights, plan):
                    done[item] = held
            except (Broke, OSError, ValueError, KeyError) as error:
                print(f"{item}: no card record: {type(error).__name__}: {error}", flush=True)
        try:
            self.combined(done, plan)
        except (Broke, OSError, ValueError, KeyError) as error:
            print(f"no combined measurement: {type(error).__name__}: {error}", flush=True)
        if self.since:
            self.hold_to_the_card(plan)  # what was taken last is not left unchecked


def in_b(patches, schemas):
    """What a comparison says B held beside what A held."""
    said = {"patches": [digest for digest, _ in patches]}
    return said | ({"schemas": {path: digest for path, (digest, _) in schemas.items()}} if schemas else {})


def why_not_accepted(results):
    """Why a measurement accepted no file, for whoever reads the card record; the stage judges by results.json."""
    failed = {one.get("failed") for one in results}
    first = next((name for name in ("did_not_run", "error", "speed", "baseline") if name in failed), None)
    why = "; ".join(f"{one.get('schema')}: {one.get('why')}" for one in results)
    return {"suggested": False, "failed": first, "why": why[:2000]}


def not_measured(sealed, results):
    """{"entries", "not_measured"} where a schema file of the sealed plan has no result, or one that says it was not
    measured; else {}. What the stage counts (flow/stages/card.py)."""
    entries = {one["schema"] for one in json.loads((sealed / "plan.json").read_bytes())["entries"]}
    left = entries - {one["schema"] for one in results if one.get("failed") != "not_measured"}
    return {"entries": len(entries), "not_measured": len(left)} if left else {}


def served_calls(verdict):
    """How often a kernel of the question's contract served, in the servers that had the patch."""
    contract, counted = verdict.get("contract"), 0
    for arm, ranks in (verdict.get("ranks") or {}).items():
        if arm in ("P", "S"):
            counted += sum(rank.get("served", {}).get(contract, 0) for rank in ranks.values())
    return counted


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("job", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--programs", type=Path)
    parser.add_argument(
        "--shared",
        action="append",
        default=[],
        metavar="DIR",
        help="a directory shared with others, beside the network file systems of the mount table; may be repeated",
    )
    parser.add_argument(
        "--warm-cache", type=Path, metavar="DIR", help="a store of warm_cache.py, trusted as the tree is"
    )
    args = parser.parse_args(argv)
    subreaper()
    programs = json.loads(args.programs.read_text()) if args.programs else None
    store = args.warm_cache.resolve() if args.warm_cache else None
    machine = Machine(
        args.job.resolve(), args.tree.resolve(), args.out.resolve(), programs, args.shared, store
    )
    try:
        return machine.main()
    finally:
        shutil.rmtree(machine.base, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
