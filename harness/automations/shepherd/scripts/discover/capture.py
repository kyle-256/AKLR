"""Sample a workload on the machine the provider gave: what a runner names as ``programs.capture``.

    python3 -m discover.capture <plan.json> <out> --tree <AKLR checkout> --request <preflight_request.json>
        [--tracelens <TraceLens checkout>] [--grant <file>] [--warm-cache <directory>]

It runs in the plan's image and calls the tree's own commands: the dependency preflight, scripts/install_aklr.sh, then
`python3 -m workload profile` (traces, with its probes) and `python3 -m workload measure --repeats 2` (step times, with
none). Both servers are started from one version file and one work directory, and their launches are compared. Under
<out>:

    capture_run.json  the steps, when they ran and how they ended
    logs/             what the steps printed
    capture/          the profile's sample; manifest.json also says which AITER served and how both were launched, and
                      sources.json's aiter_stack is that AITER (image or stack), which the packing is given
    baseline/         the two measurements without the profiler: results.json and repetitions/

Exit 0: capture/ and baseline/ are whole. Any other exit names the step that did not pass (EXIT), and there is no
capture/. Nothing here judges the sample: admission (discover.admission) does, and writes the step times.

AKLR_EXECUTION_FILE says what the image is (benchmarks/utils/image.py); where it is not set, it is written from the
registry, which needs skopeo. --grant is the workload owner's file of permitted overrides
(benchmarks/workload/README.md): a vLLM recipe that does not run eager cannot be profiled without it. It is never made
here.

--warm-cache is a directory that later samplings reach too: kernels and AITER modules an earlier one built are put into
the cache directory both servers are given, and what this one builds is saved there (discover.warm_cache says what may
be taken). capture_run.json and capture/manifest.json say under "warm_cache" what was restored, hit and built. Nothing of
it fails a sampling.
"""

import argparse
import ast
import contextlib
import errno
import gzip
import hashlib
import json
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
import zlib
from collections import Counter
from pathlib import Path

from discover import dispatch_records, warm_cache
from discover.new_sample import FETCH, RESOLVE

PLAN_SCHEMA = "discover-new-sample-plan/1"
SCHEMA = "discover-capture-run/1"
# the exit code that says which step did not pass
EXIT = {
    "setup": 2,
    "tracelens": 3,
    "install": 4,
    "profile": 5,
    "versions": 6,
    "baseline": 7,
    "launch": 8,
    "assemble": 9,
    "preflight": 10,
}
# The longest a step may take, within what is left of the plan's time for the whole sampling.
LIMITS_S = {
    "setup": 600,
    "preflight": 900,
    "tracelens": 300,
    "install": 1800,
    "profile": 3600,
    "baseline": 7200,
}
TRACELENS_REPO = "https://github.com/AMD-AGI/TraceLens"
TRACELENS_COMMIT = "5b44f45f4d83a9ff7650a98e26f320075a88e9b3"
SHAPE_TOOL = "TraceLens/TraceUtils/generic_shape_profiler/sitecustomize.py"
EAGER = "enforce-eager"
AITER = "amd-aiter"
REPEATS = 2  # how often the measurement runs, each time on a server of its own
UNPASSED_LIMIT = 2 << 30  # bytes a card of the run; past it a stopped run keeps its logs and results alone
# What a server log says of a server that did not run on. faulthandler's line may follow a progress bar on its own line.
FATAL = "Fatal Python error: "
# the frames of the thread it names follow the first of these that stands after it
CRASHED_THREAD = ("Segfault encountered", "Current thread ", "Stack (most recent call first)", "Thread 0x")
TRACEBACK = "Traceback (most recent call last):"
# what vLLM puts before each line of one message: the process, and the logger's own words
LOGGED = re.compile(r"^(?:\([\w-]+ pid=\d+\) ?)?(?:(?:ERROR|WARNING|INFO) \d\d-\d\d [\d:]{8} \[[^]]+\] )?")
# frames and characters kept of them, and bytes of the log's end that are read
FRAMES, LINE, TAIL = 12, 300, 8 << 20
# What a trace says of the process that wrote it: torch.distributed's rank, and the pid on its CPU operators (on the GPU
# events a pid is a card's number). Both stand before the bulk of the events.
TRACE_INFO = re.compile(r'"distributedInfo"\s*:\s*')  # its value is parsed, whatever it nests
TRACE_PID = re.compile(
    r'"cat"\s*:\s*"cpu_op",\s*"name"\s*:\s*"(?:[^"\\]|\\.)*",\s*"pid"\s*:\s*(\d+)(?=\D)'
)  # not the digits a read cut
GRAPH_OF_RANK = re.compile(
    r"_rank\d+(?=\.)"
)  # taken off a graph capture's name to tell the graphs apart, no more
# <runner>_bs_<batch size>[_<variant>..]_rank<n>.json[.gz], the trace of the capture of one SGLang graph
GRAPH_NAME = re.compile(r"(?P<runner>\w+?)_bs_(?P<size>\d+)(?:_(?P<variant>\w+?))??_rank\d+\.")
# The lines in which an SGLang server says that it captures graphs, and the runners whose capture traces are then due.
# Its prefill graphs have no trace of their capture.
GRAPHS_SAID = re.compile(
    r"\bCapture (?:(?P<what>[\w -]+?) CUDA graph|single-CG (?P<whole>draft extend)) (?P<edge>begin|end)\.(?P<rest>.*)",
    re.IGNORECASE,
)
GRAPH_RUNNERS = {
    "target decode": r"DecodeCudaGraphRunner",
    "target verify": r"DecodeCudaGraphRunner",
    "draft decode": r"(?!\w*Extend)\w*(Draft|MTP)\w*CudaGraphRunner",
    "draft verify": r"(?!\w*Extend)\w*(Draft|MTP)\w*CudaGraphRunner",
    "draft extend": r"\w*DraftExtend\w*CudaGraphRunner",
    "uno tree draft": r"Uno\w*CudaGraphRunner",
    "frozen-kv mtp draft": r"FrozenKVMTPCudaGraphRunner",
}
# The kinds whose lines list the batch sizes captured: without the list their traces cannot be held to it. A draft of
# several layers captures its extend step by step, or as one graph, and lists no batch size then.
SIZED_GRAPHS = {"target decode", "target verify", "draft decode", "draft verify", "draft extend"}
# A draft extends at the batch sizes it drafts at, whether or not the lines of its extend list them: the sizes these
# kinds list are due of it too.
SIZED_AS = {"draft extend": ("draft decode", "draft verify")}
UNTRACED_GRAPHS = {"target prefill", "draft prefill"}
# With this line the target's decode graphs are two at every batch size, their traces named for which. So are those of
# any kind of which one trace is named for either.
DUAL_GRAPHS = ("dsa dual-graph enabled: capturing dense", ("dense", "sparse"))
# the field of each engine's statement of its arguments that says how many data-parallel replicas it runs
REPLICAS = {"sglang": "dp_size", "vllm": "data_parallel_size"}
# The line in which each engine's server says its arguments, and the only ones in which the profiled server and a
# measured one may differ: the probes, and what a server takes anew at each start.
REPORTED = {
    "sglang": ("server_args=", {"admin_api_key", "enable_profile_cuda_graph", "port", "random_seed"}),
    "vllm": ("non-default args: ", {"profiler_config", "port"}),
}
# What a statement has to name whatever the command holds; of each entry any one of the names will do.
NAMED = {
    "sglang": (
        ("model_path",),
        ("tp_size",),
        ("mem_fraction_static",),
        ("chunked_prefill_size",),
        ("cuda_graph_config",),
    ),
    "vllm": (("model", "model_tag"),),
}
# The engine states another value than it was given: it has only to be said, and the same by every server.
REWRITTEN = {"sglang": {"mem_fraction_static"}, "vllm": set()}
# Under --speculative-algorithm NEXTN or EAGLE an SGLang server states EAGLE, or FROZEN_KV_MTP where a draft is given
# whose config.json is a Gemma4 assistant's (srt/arg_groups/speculative_hook.py, _resolve_speculative_algorithm_alias)
EAGLE_WORDS = ("NEXTN", "EAGLE")
FILES = (
    "config",
    "decrypted_draft_config_file",
)  # fields that name a file which changes what the others mean
GEMMA4_DRAFTS = {"Gemma4AssistantForCausalLM", "Gemma4UnifiedAssistantForCausalLM"}
CHECKED = ("amd-aiter", "flydsl", "triton", "torch")
# the parser vLLM holds a server's arguments against to state the non-default ones (entrypoints/common/startup.py)
DEFAULTS = """
import json
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
print(json.dumps(vars(make_arg_parser(FlexibleArgumentParser()).parse_args([])), default=repr))
"""
# where the installed vLLM's sources are, found without importing it
PACKAGE = """
import importlib.util, pathlib
print(pathlib.Path(importlib.util.find_spec("vllm").origin).parents[1])
"""
# SGLang's own parser, built as SGLang builds it (srt/server_args.py): for each option, the field of the statement it
# sets and what it says with no word after it
OPTIONS = """
import argparse, json
from sglang.srt.server_args import ServerArgs
parser = argparse.ArgumentParser()
ServerArgs.add_cli_args(parser)
options = {}
for action in parser._actions:
    for option in action.option_strings:
        if isinstance(action, argparse.BooleanOptionalAction):
            alone = not option.startswith("--no-")
        else:
            alone = action.const if action.nargs == 0 else True
        options[option] = [action.dest, alone]
print(json.dumps(options, default=repr))
"""
# one entry of a statement, a dict as Python writes it
ENTRY = re.compile(r"""(['"])(\w+)\1\s*:\s*(.*\S)""", re.DOTALL)
COLOR = re.compile("\x1b\\[[0-9;]*m")
FALSY = {"0", "false", "no", "off"}  # as AITER reads its switch, AITER_PLUGINS
# What the image's engine and AITER are, read the way each server process states them (process_record/), importing
# neither; and of the installation, what a reinstall changes even at the same version and commit.
IDENTITY = """
import hashlib, importlib.util, json, os, subprocess, sys
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote

# what of a checkout's untracked files is compared, by suffix, outside the directories an import fills
SOURCES = (".py", ".pyx", ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".hip", ".s", ".co", ".so", ".mlir", ".ll")
CACHES = {"__pycache__", "flydsl_cache"}


def record_digest(distribution):
    # of the distribution's RECORD, byte for byte, as preflight_images.json records an image's AITER
    for file in metadata.distribution(distribution).files or []:
        if file.name == "RECORD" and file.parts[0].endswith(".dist-info"):
            return hashlib.sha256(Path(file.locate()).read_bytes()).hexdigest()
    return None


def version_of(distribution):
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def belongs(distribution, path):
    # whether the imported file is one the distribution installed, or lies in the checkout it was installed from
    try:
        found = metadata.distribution(distribution)
    except metadata.PackageNotFoundError:
        return False
    real = os.path.realpath(path)
    if any(os.path.realpath(found.locate_file(file)) == real for file in found.files or ()):
        return True
    url = json.loads(found.read_text("direct_url.json") or "{}")
    if not (url.get("dir_info", {}).get("editable") and url.get("url", "").startswith("file://")):
        return False
    return real.startswith(os.path.realpath(unquote(url["url"][len("file://") :])) + os.sep)


def digest(file):
    data = os.fsencode(os.readlink(file)) if os.path.islink(file) else Path(file).read_bytes()
    return hashlib.sha256(data).hexdigest()


def checkout(path):
    # None outside a checkout, else how that checkout differs from its commit: the tracked files changed, with the digest
    # of their diff, and the digest of each untracked source file. What else git does not track, the caches an import
    # writes above all, is only counted
    here = os.path.dirname(os.path.realpath(path))
    if {"site-packages", "dist-packages"} & set(here.split(os.sep)):
        return None
    root = here
    while not os.path.exists(os.path.join(root, ".git")):
        if root == os.path.dirname(root):
            return None
        root = os.path.dirname(root)

    def git(*argv):
        argv = ["git", "--no-optional-locks", "-c", "safe.directory=" + root, "-C", root, *argv]
        return subprocess.run(argv, capture_output=True, check=True, timeout=120).stdout

    said = {"root": root, "tracked": [], "untracked_sources": {}}
    counted, size = 0, 0
    try:
        status = git("status", "--porcelain", "-z", "--untracked-files=all", "--no-renames")
        said["diff_sha256"] = hashlib.sha256(git("diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD")).hexdigest()
        for entry in filter(None, os.fsdecode(status).split("\\0")):
            state, name = entry[:2], entry[3:]
            file = os.path.join(root, name)
            if state != "??":
                said["tracked"].append(state + " " + name)
            elif name.endswith(SOURCES) and not CACHES & set(name.split("/")[:-1]):
                said["untracked_sources"][name] = digest(file)
            elif os.path.lexists(file):
                counted, size = counted + 1, size + os.lstat(file).st_size
    except (OSError, subprocess.SubprocessError) as why:
        return {"root": root, "unreadable": str(why)[-300:]}
    return said | {"not_compared": {"files": counted, "bytes": size}}


spec = importlib.util.spec_from_file_location("process_record", sys.argv[1])
record = importlib.util.module_from_spec(spec)
sys.modules["process_record"] = record
spec.loader.exec_module(record)
out = {"versions": {name: version_of(name) for name in sys.argv[2].split(",")}}
for module in sys.argv[3:]:
    name, found = record.LIBRARIES[module], importlib.util.find_spec(module)
    if found is None:
        continue
    path = found.origin or next(iter(found.submodule_search_locations or []), None)
    version = version_of(name)
    out[name] = {"version": version, "file": path, "commit": record.commit_of(name, version, path) if path else None}
    out[name]["record_sha256"] = record_digest(name) if version else None
    out[name]["modified_ns"] = os.stat(found.origin).st_mtime_ns if found.origin else None
    out[name]["belongs"] = bool(path) and belongs(name, path)
    out[name]["checkout"] = checkout(path) if path else None
print(json.dumps(out))
"""
IMAGE_FILE = """
import json, sys
from pathlib import Path
from utils.image import registry_inspection, verify_image
path, image = Path(sys.argv[1]), sys.argv[2]
if sys.argv[3] == "write":
    path.write_text(json.dumps(registry_inspection(image)))
verify_image(image, json.loads(path.read_text()))
"""


class Stopped(Exception):
    """A step that did not pass; no later one runs. ``server``: what its server's log says of it (server_said)."""

    def __init__(self, step, why):
        super().__init__(f"{step}: {why}")
        self.step, self.why, self.server = step, why, None


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path, said):
    part = path.with_name(f".{path.name}.part")
    part.write_text(json.dumps(said, indent=1))
    os.replace(part, path)


def end(process):
    """Stop what was started here and is still running: first as a keyboard interrupt, so that servers are stopped."""
    for how, patience in ((signal.SIGINT, 120), (signal.SIGKILL, 30)):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, how)  # the group started here, and no other
            process.wait(timeout=patience)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


def call(argv, log, env, cwd, seconds):
    """The exit code of ``argv``, its output appended to ``log``; TimeoutExpired past ``seconds``."""
    with open(log, "ab") as held:
        process = subprocess.Popen(
            argv, stdout=held, stderr=subprocess.STDOUT, env=env, cwd=cwd, start_new_session=True
        )
        try:
            return process.wait(timeout=seconds)
        finally:
            end(process)


def stamp(source, log, done):
    """Append the lines of ``source`` to ``log`` as they come, each behind the time it was read; until ``done``."""
    with open(source, "rb") as read, open(log, "ab") as write:
        part, over = b"", False
        while not over:
            over = done.wait(0.2)
            *lines, part = (part + read.read()).split(b"\n")
            if over and part:
                lines.append(part)
            at = time.time()
            second = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(at))
            stamped_at = f"{second}.{int(at % 1 * 10)}Z ".encode()
            write.writelines(stamped_at + line + b"\n" for line in lines)
            write.flush()


@contextlib.contextmanager
def stamped(log):
    """A file for a command to write to, as it would to ``log``; its lines reach ``log`` each behind its time."""
    source = log.with_name(f".{log.name}.unstamped")
    source.write_bytes(b"")
    done = threading.Event()
    writer = threading.Thread(target=stamp, args=(source, log, done), daemon=True)
    writer.start()
    try:
        yield source
    finally:
        done.set()
        writer.join()
        source.unlink()


def said_by(argv, env, cwd, seconds=600):
    done = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=cwd, timeout=seconds)
    if done.returncode:
        raise ValueError(f"{' '.join(argv[:2])} failed: {done.stderr[-600:]}")
    return done.stdout.strip()


def environment(tree):
    """This process's environment for the tree's commands. This program's own directory is taken off PYTHONPATH, so that
    nothing of it is loaded there."""
    own = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    paths = env.pop("PYTHONPATH", "").split(os.pathsep)
    if kept := [path for path in paths if path and Path(path).resolve() != own]:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    # the checkout may belong to another user than the one of this process
    git = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": str(tree)}
    return env | git | {"PYTHONDONTWRITEBYTECODE": "1"}


def with_path(env, path):
    """``env`` with ``path`` first on PYTHONPATH."""
    return env | {"PYTHONPATH": os.pathsep.join(filter(None, [str(path), env.get("PYTHONPATH")]))}


def resolve(tree, plan, env):
    """What the tree's recipe says of the planned workload, as the plan was made (new_sample.RESOLVE)."""
    argv = [sys.executable, "-B", "-c", RESOLVE, plan["workload"], str(plan["concurrency"])]
    argv += [plan["registered"]] if plan.get("registered") else []
    return json.loads(said_by(argv, with_path(env, Path(tree, "benchmarks")), tree).splitlines()[-1])


def gpu_count(env, cwd):
    argv = [sys.executable, "-B", "-c", "import torch; print(torch.cuda.device_count())"]
    return int(said_by(argv, env, cwd).splitlines()[-1])


def image_identity(tree, framework, env, cwd):
    """``{distribution: {version, file, commit, ...}}`` of the engine and AITER a server would import now, and under
    "versions" those of the packages the dependency check states. ``cwd``: a directory without packages, as this
    interpreter also imports from where it is run."""
    record = Path(tree, "benchmarks/workload/process_record/ps_process_record.py")
    argv = [sys.executable, "-B", "-c", IDENTITY, str(record), ",".join([*CHECKED, framework])]
    argv += [framework, "aiter"]
    said = json.loads(said_by(argv, env, cwd).splitlines()[-1])
    if missing := [name for name in (framework, AITER) if name not in said]:
        raise ValueError(f"the image has no {', '.join(missing)}")
    return said


def execution_file(tree, image, work, env):
    """The file AKLR_EXECUTION_FILE names, held against the planned image."""
    given = env.get("AKLR_EXECUTION_FILE")
    path = Path(given) if given else work / "execution.json"
    argv = [sys.executable, "-B", "-c", IMAGE_FILE, str(path), image, "read" if given else "write"]
    said_by(argv, with_path(env, Path(tree, "benchmarks")), tree)
    return path


def eager_overrides(framework, command, grant):
    """What the version file overrides: vLLM records no Python stacks for what a CUDA graph replays, so its profile
    takes an eager server, and the recipe or the owner's grant has to say so."""
    if framework != "vllm" or f"--{EAGER}" in command:
        return {}
    allowed = json.loads(Path(grant).read_text()).get("arguments", {}).get(EAGER, []) if grant else []
    if "on" not in allowed:
        raise ValueError(
            f"a vLLM profile takes an eager server: the recipe does not hold --{EAGER} and no --grant permits it"
        )
    return {EAGER: "on"}


def same_commit(a, b):
    """Whether ``a`` and ``b`` name one commit: a version such as 0.1.29.dev156+g581579ab5 says it abbreviated."""
    return bool(a and b) and min(len(a), len(b)) >= 7 and (a.startswith(b) or b.startswith(a))


def installation(said):
    """What an identity says of the installed distribution; its checkout is held on its own."""
    return {name: value for name, value in said.items() if name != "checkout"}


def unlike_checkout(before, after):
    """Why the checkout a package is imported from is not after the install as it was before it; None where it is, and
    where there is no checkout. What the image ships changed is its own, as the image is pinned by its digest."""
    for when, said in (("before", before), ("after", after)):
        if said and "unreadable" in said:
            return f"cannot be read {when} the install: {said['unreadable']}"
    if before is None and after is None:
        return None
    if before is None or after is None:
        return "was not there both before and after the install"
    held = ("root", "tracked", "diff_sha256", "untracked_sources")
    if all(before[name] == after[name] for name in held):
        return None
    differ = set(before["tracked"]) ^ set(after["tracked"])
    differ |= {name for name, _ in before["untracked_sources"].items() ^ after["untracked_sources"].items()}
    what = ", ".join(sorted(differ)[:8]) or f"the content of {', '.join(after['tracked'][:8])}"
    return f"changed during the install: {what}"


def not_clean(said):
    """Why a checkout does not hold what its commit does; None where it does, and where there is no checkout."""
    if said is None:
        return None
    if "unreadable" in said:
        return f"cannot be read: {said['unreadable']}"
    if changes := said["tracked"] + sorted(said["untracked_sources"]):
        return f"has local changes: {', '.join(changes[:8])}"
    return None


def aiter_of(check, planned, before, after, stack_commit):
    """``(aiter, wrong)``: which AITER serves, held three ways before a server starts. ``check``: what the dependency
    preflight says of it (``stack.aiter``); ``before`` and ``after``: what was installed before and after the install.
    The source is never assumed: the image's own AITER is one the install left as it was, its checkout too, and
    stack.json's is one the install put there, in no changed checkout."""
    source, mine, wrong = check["from"], after[AITER], []
    replaced = installation(before[AITER]) != installation(mine)
    if source != planned:
        wrong.append(f"the dependency check says AITER from {source}, the plan {planned}")
    if mine["version"] is None:
        wrong.append("the version of the installed AITER cannot be read")
    if not mine["belongs"]:
        wrong.append(
            f"the aiter imported from {mine['file']} is not of the amd-aiter distribution that is read"
        )
    held = before[AITER].get("checkout"), mine.get("checkout")
    if why := unlike_checkout(*held) if source == "image" else not_clean(held[1]):
        wrong.append(f"the checkout of AITER at {mine['file']} {why}")
    if replaced != (source == "stack"):
        wrong.append(
            f"AITER from {source}, but the install {'replaced' if replaced else 'did not replace'} the image's"
        )
    if mine["version"] is not None and mine["version"] != check["version"]:
        wrong.append(
            f"AITER version {mine['version']} is installed, the dependency check says {check['version']}"
        )
    if mine["commit"] is not None and not same_commit(mine["commit"], check["commit"]):
        wrong.append(
            f"AITER commit {mine['commit']} is installed, the dependency check says {check['commit']}"
        )
    if source == "stack" and not same_commit(mine["commit"], stack_commit):
        wrong.append(f"AITER commit {mine['commit']} is not stack.json's {stack_commit}")
    said = {"source": source, "version": mine["version"], "commit": mine["commit"], "path": mine["file"]}
    said["dependency_check"] = {name: check[name] for name in ("from", "version", "commit")}
    said["replaced_by_install"] = replaced
    said["checkout"] = {"before_install": held[0], "after_install": held[1]}
    return said, wrong


def not_as_checked(framework, source, expected, installed):
    """What of the installation is not what the dependency check expects of it (``expected`` of its document)."""
    packages = expected.get("packages") or {}
    wrong = [
        f"the dependency check expects no version of {name}"
        for name in (AITER, framework)
        if name not in packages
    ]
    for name, version in packages.items():
        if (have := installed["versions"].get(name)) != version:
            wrong.append(f"{name} {have} is installed, the dependency check expects {version}")
    if source == "image":
        # an image's AITER that names no commit (a wheel) is held to the RECORD recorded of that image
        recorded, mine = expected.get("aiter_record_sha256"), installed[AITER]
        if recorded and mine["record_sha256"] != recorded:
            wrong.append("AITER's RECORD is not the one recorded of this image")
        elif not recorded and mine["commit"] is None:
            wrong.append("the installed AITER names no commit, and no RECORD of this image is recorded")
    return wrong


def unlike_departure(out, checked):
    """``(what the check made before the machine was asked for says of AITER, what differs from it)``; ``(None, [])``
    where that check is not here, as in a run on its own, which admission judges."""
    path = out / "preflight.json"
    if not path.is_file():
        return None, []
    try:
        before = json.loads(path.read_text())["stack"]["aiter"]
        said = {name: before.get(name) for name in ("from", "version", "commit")}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None, ["the dependency check from before the machine cannot be read"]
    wrong = [
        f"AITER {name} was {value} before the machine and is {checked.get(name)} on it"
        for name, value in said.items()
        if value is None or value != checked.get(name)
    ]
    return said, wrong


def engine_of(framework, planned, installed):
    """What is wrong with the version of the installed engine; ``planned`` is what the tag of the planned image states."""
    version = installed["version"]
    if version is None:
        return f"the version of the installed {framework} cannot be read"
    if planned and version != planned and not version.startswith(f"{planned}+"):
        return f"{framework} {version} is installed, the plan says {planned}"
    return None


def same_file(a, b):
    return a is not None and b is not None and os.path.realpath(a) == os.path.realpath(b)


def judge(records, expected, framework, commit, places):
    """What the profiled server's processes say they loaded, against what was to be sampled. ``expected``: the engine and
    AITER read after the install; ``places``: where AKLR is expected to be imported from. ``(served, wrong, warned)``:
    what the model processes say of AITER's plugin interface, what stops the run, and what is only recorded."""
    wrong, warned, interfaces = [], [], []
    models = [record for record in records if record.get("model_process")]
    for record in records:
        pid, imports = record.get("pid"), record.get("imports", {})
        for name in (framework, AITER):
            if (said := imports.get(name)) is None:
                continue
            for key in ("version", "commit"):
                if expected[name][key] is not None and said[key] != expected[name][key]:
                    wrong.append(
                        f"pid {pid}: {name} {key} {said[key]}, not the {expected[name][key]} installed"
                    )
            if not same_file(said["file"], expected[name]["file"]):
                # which AITER served is what the sample is of; the engine's place is only recorded
                (wrong if name == AITER else warned).append(f"pid {pid}: {name} imported from {said['file']}")
        if said := imports.get("aklr"):
            if said["commit"] != commit:
                wrong.append(f"pid {pid}: AKLR commit {said['commit']}, not the planned {commit}")
            if not str(said["file"]).startswith(tuple(f"{place}{os.sep}" for place in places)):
                warned.append(f"pid {pid}: aklr imported from {said['file']}")
    if not models:
        wrong.append("no record of a model process")
    for record in models:
        pid, imports = record.get("pid"), record.get("imports", {})
        if missing := [name for name in (framework, AITER, "aklr") if name not in imports]:
            wrong.append(f"pid {pid}: a model process without {', '.join(missing)}")
            continue
        offered = record.get("aiter", {})
        interfaces.append(offered.get("interface"))
        if offered.get("interface") is True:
            if "aklr" not in (offered.get("enabled") or ()):
                wrong.append(f"pid {pid}: AKLR is no enabled provider of AITER's plugin interface")
            if str(record.get("env", {}).get("AITER_PLUGINS", "1")).strip().lower() in FALSY:
                wrong.append(f"pid {pid}: AITER_PLUGINS turns AITER's plugins off")
        if not record.get("plugin", {}).get("registered"):
            wrong.append(f"pid {pid}: the engine's AKLR plugin is not registered")
        if record.get("env", {}).get("AKLR_DISABLE") != "0":
            wrong.append(f"pid {pid}: AKLR_DISABLE is {record.get('env', {}).get('AKLR_DISABLE')}")
    served = {"interface": bool(interfaces) and all(said is True for said in interfaces)}
    served["model_processes"] = len(models)
    return served, wrong, warned


def ranks_of(records, count, replicas):
    """``({pid: rank} of the model processes, what is wrong)``: a sample of ``count`` cards is of ``count`` model processes
    that hold ``count`` different cards, one each, as ranks 0..count-1 of one world, by their own process records.
    ``replicas``: the data-parallel replicas the server states. Neither a number of records nor their names say this."""
    models, wrong = {}, []
    for record in (record for record in records if record.get("model_process")):
        pid = record.get("pid")
        said = {name: record.get(name) for name in ("rank", "world_size", "cards", "unread")}
        if models.setdefault(pid, said) != said:
            wrong.append(f"pid {pid}: two process records that differ")
    if replicas != 1:
        wrong.append(f"the server states {replicas} data-parallel replicas, which are not sampled")
    ranks, held = {}, {}
    for pid, said in models.items():
        rank, world, cards = said["rank"], said["world_size"], said["cards"]
        named = type(cards) is list and all(isinstance(card, str) and card for card in cards)
        if cards is not None and not named:
            wrong.append(f"pid {pid}: cards {cards} do not name each card")
            continue
        if type(pid) is not int or type(rank) is not int or type(world) is not int or not named:
            why = said["unread"] or "no such field: the tree's process record states neither"
            wrong.append(f"pid {pid}: the record does not say its rank and cards ({why})")
            continue
        if len(cards) != 1:
            wrong.append(f"pid {pid}: a model process that holds {len(cards)} cards: {cards}")
        if world * replicas != count:
            wrong.append(f"pid {pid}: a world of {world} and {replicas} replicas, on {count} cards")
        ranks[pid], held[pid] = rank, cards
    if not wrong and len({card for cards in held.values() for card in cards}) != count:
        wrong.append(f"the model processes hold, by pid, {held}: not {count} different cards")
    if not wrong and sorted(ranks.values()) != list(range(count)):
        wrong.append(f"the model processes are, by pid, ranks {ranks}: not 0..{count - 1} each once")
    return ranks, wrong


def trace_process(file):
    """``(pid, rank, world size)`` of the process that wrote a trace, as the trace says: the rank and world of its
    distributedInfo and the pid on its CPU operators, every one of them. A trace with the operators of two processes is
    of neither. The whole trace is read for that: 9 s for the 107 traces of a real one-card sample."""
    opener = gzip.open if file.name.endswith(".gz") else open
    said, value, info, pids = "", None, None, set()
    try:
        with opener(file, "rt", errors="replace") as text:
            while chunk := text.read(1 << 20):
                said = said[-4096:] + chunk  # an operator that a read cut is whole in this
                pids.update(TRACE_PID.findall(said))
                if info is not None:
                    continue
                if value is not None:
                    value += chunk
                elif found := TRACE_INFO.search(said):
                    value = said[found.end() :]
                if value is not None:
                    try:
                        info = json.JSONDecoder().raw_decode(value.lstrip())[0]
                    except ValueError:
                        if len(value) > 1 << 24:
                            raise ValueError(f"the distributedInfo of {file.name} does not end") from None
    except (EOFError, zlib.error) as error:  # gzip's, of a file cut off or overwritten
        raise ValueError(f"{file.name} does not unpack: {error}") from None
    rank, world = (info.get("rank"), info.get("world_size")) if isinstance(info, dict) else (None, None)
    if type(rank) is not int or type(world) is not int or not pids:
        raise ValueError(f"{file.name} does not say which process and rank wrote it")
    if len(pids) != 1:
        raise ValueError(
            f"{file.name} holds the CPU operators of {len(pids)} processes: {', '.join(sorted(pids))}"
        )
    return int(pids.pop()), rank, world


def unlike_ranks(profile, ranks, world):
    """What keeps the traces and route records of ``profile`` from being one each of every model process of ``ranks``
    ({pid: rank}) of a world of ``world``: each window, timed or with stacks, each captured graph, and the route
    records. A trace says its process, rank and world itself; its name and what the manifest says of it are not read for
    that. A route record's rank is held to the process's where it states one; the record of a process that is no model
    process is not read."""
    manifest = json.loads((profile / "manifest.json").read_text())
    traced = {}
    for window in manifest.get("windows") or []:  # vLLM lists its traces by window, SGLang one list by phase
        name = f"the {window['window'] if 'window' in window else window['phase']} window"
        traced.setdefault(name, []).extend(trace["file"] for trace in window.get("traces") or [])
    for trace in manifest.get("traces") or []:
        traced.setdefault(f"the {trace['phase']} window", []).append(trace["file"])
    for capture in manifest.get("graph_captures") or []:
        graph = GRAPH_OF_RANK.sub("", Path(capture["file"]).name)
        traced.setdefault(f"the graph {graph}", []).append(capture["file"])
    wrong = [] if traced else ["the profile's manifest names no window"]
    every = Counter((pid, rank, world) for pid, rank in ranks.items())
    for what, files in traced.items():
        found = Counter(trace_process(profile / file) for file in files)
        if found != every:
            missing, extra = sorted((every - found).elements()), sorted((found - every).elements())
            wrong.append(
                f"{what}: not one trace of each model process (pid, rank, world size): without {missing}, beyond them {extra}"
            )
    routes = [json.loads(path.read_text()) for path in profile.glob("route_attrs/route_attrs.*.json")]
    routes = [route for route in routes if route.get("pid") in ranks]
    pids = [route["pid"] for route in routes]
    if Counter(pids) != Counter(list(ranks)):  # Counter(ranks) would take the ranks for counts
        wrong.append(f"route records of the pids {pids}, not one of each model process {sorted(ranks)}")
    for route in routes:
        pid, rank = route.get("pid"), route.get("rank")
        if type(rank) is int and rank != ranks[pid]:
            wrong.append(f"the route record of pid {pid} says rank {rank}, its process record {ranks[pid]}")
    return wrong


def replays_graphs(said):
    """Whether an SGLang server that states the arguments ``said`` captures decode steps as graphs to replay."""
    if "True" in (said.get("disable_cuda_graph"), said.get("disable_decode_cuda_graph")):
        return False
    try:
        decode = arguments_of(arguments_of(said["cuda_graph_config"])["decode"])
        return decode["backend"].strip("'\"") != "disabled"
    except (KeyError, ValueError) as error:
        raise ValueError("the server's arguments do not say whether it captures graphs") from error


def unlike_graphs(profile, unchecked=None):
    """What keeps the graph capture traces of the SGLang profile ``profile`` from being those of the graphs its server
    captured. A server whose arguments say it replays decode steps from graphs has to have traces of their capture; each
    kind its log names has to be there, at each batch size the log lists; and both attention graphs where the log or a
    trace's name says there are two. What cannot be read is refused. That the ranks have the same ones is
    ``unlike_ranks``'s; this finds what all of them lack. A capture the profile moved aside for want of its stacks
    (``capture_stacks.refused``) is not lacked. What could not be held to a list of batch sizes, the log giving none,
    is added to ``unchecked``."""
    manifest = json.loads((profile / "manifest.json").read_text())
    log = profile / "server/server.log"
    try:
        replays = replays_graphs(said_arguments(log, REPORTED["sglang"][0]))
    except ValueError as error:
        return [str(error)]

    def parsed(files):
        found = (GRAPH_NAME.match(Path(file).name) for file in files)
        return {(name["runner"], name["variant"], int(name["size"])) for name in found if name}

    captured = parsed(one["file"] for one in manifest.get("graph_captures") or [])
    refused = parsed(one["file"] for one in (manifest.get("capture_stacks") or {}).get("refused") or [])
    begun, ended, listing, sizes, dual = set(), set(), set(), {}, False
    with open(log, errors="replace") as lines:
        for line in lines:
            dual = dual or DUAL_GRAPHS[0] in line.lower()
            if said := GRAPHS_SAID.search(line):
                what = (said["what"] or said["whole"]).lower()
                (begun if said["edge"].lower() == "begin" else ended).add(what)
                if said["whole"] is None and "step=" not in said["rest"]:
                    listing.add(what)
                if listed := re.search(r"\bbs=\[([\d, ]+)\]", said["rest"]):
                    sizes.setdefault(what, set()).update(int(size) for size in re.findall(r"\d+", listed[1]))
    wrong = []
    if replays and not captured | refused:
        wrong.append(
            "the server's arguments say it replays decode steps from graphs, and the profile holds no trace of the "
            "capture of one"
        )
    if captured and not begun | ended:
        wrong.append(
            "the server says nothing of the graphs it captured, so the traces of them cannot be held to it"
        )
    for what in sorted((begun | ended) - UNTRACED_GRAPHS):
        if what not in GRAPH_RUNNERS:
            wrong.append(f"the server says it captured the {what} graphs, which this check does not know")
            continue
        if what not in ended:
            wrong.append(f"the server began to capture the {what} graphs and does not say it ended")
        if what in SIZED_GRAPHS & listing and not sizes.get(what):
            wrong.append(f"the batch sizes of the {what} graphs cannot be read from what the server says")
        mine = {one for one in captured if re.fullmatch(GRAPH_RUNNERS[what], one[0])}
        if not mine:
            wrong.append(
                f"the server says it captured the {what} graphs, and the profile holds no trace of one"
            )
            continue
        moved = {one for one in refused if re.fullmatch(GRAPH_RUNNERS[what], one[0])}
        due = sizes.get(what, set()).union(*(sizes.get(other, set()) for other in SIZED_AS.get(what, ())))
        if unchecked is not None and not due and what not in SIZED_GRAPHS & listing:
            unchecked.append(
                f"the batch sizes of the {what} graphs are not checked: the server's log lists none"
            )
        # which of the two a trace is named for, if either, comes first in what is behind its batch size
        named = {(variant or "").split("_")[0] for _, variant, _ in mine | moved}
        two = (dual and what.startswith("target ")) or bool(named & set(DUAL_GRAPHS[1]))
        for kind in DUAL_GRAPHS[1] if two else (None,):
            held = {
                size
                for _, variant, size in mine | moved
                if kind is None or (variant or "").split("_")[0] == kind
            }
            if lacked := sorted(due - held):
                which = f"{kind} {what}" if kind else what
                wrong.append(
                    f"no trace of the {which} graphs at the batch sizes {lacked} the server says it captured"
                )
        if beyond := sorted({size for _, _, size in mine} - due if due else ()):
            wrong.append(
                f"traces of {what} graphs at the batch sizes {beyond}, which the server does not name"
            )
    return wrong


def launches(profiled, measured):
    """``(manifest.launch, what differs)`` of the two results.json: the servers have to differ in the probes alone,
    which the profile states apart from the launch."""
    a, b = (results["versions"]["A"] for results in (profiled, measured))
    differing = [f"launch.{name}" for name in ("command", "env") if a["launch"][name] != b["launch"][name]]
    differing += [name for name in ("overrides", "aklr_sha", "aklr_digest", "loaded") if a[name] != b[name]]
    said = {
        "profile": {
            **{name: a["launch"][name] for name in ("command", "env")},
            "overrides": a["overrides"],
            "probe_arguments": list(profiled["capture"]["arguments"]),
            "probe_env": profiled["capture"]["env"],
        },
        "baseline": {**{name: b["launch"][name] for name in ("command", "env")}, "overrides": b["overrides"]},
        "same_but_probes": not differing,
    }
    return said, differing


def arguments_of(text):
    """``{name: value as written}`` of the dict ``text`` starts with. The values hold reprs of objects, so nothing is
    evaluated: the entries are cut at the commas outside every bracket and string. One that is cut off, empty, names an
    argument twice or holds an entry that is none says nothing."""
    if not text.startswith("{"):
        raise ValueError("a statement of a server's arguments cannot be read")
    depth, quote, start, entries, at = 0, None, 1, [], 0
    while at < len(text):
        char = text[at]
        if quote:
            at += char == "\\"
            quote = None if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth == 0:
                entries.append(text[start:at])
                said = {}
                for entry in filter(None, (entry.strip() for entry in entries)):
                    if not (found := ENTRY.fullmatch(entry)) or found[2] in said:
                        raise ValueError("a statement of a server's arguments cannot be read")
                    said[found[2]] = found[3]
                if not said:
                    raise ValueError("a server states no arguments")
                return said
        elif char == "," and depth == 1:
            entries.append(text[start:at])
            start = at + 1
        at += 1
    raise ValueError("a server's arguments are cut off in its log")


def said_arguments(log, marker):
    """The arguments the server of ``log`` says it runs with. Every statement in the log is read: each has to be whole,
    and all the same."""
    where = f"{log.parent.name}/{log.name}"
    if not log.is_file():
        raise ValueError(f"there is no log {where}")
    said = []
    with open(log, errors="replace") as lines:
        for line in lines:
            line = COLOR.sub("", line)
            said += [arguments_of(line[found.end() :]) for found in re.finditer(re.escape(marker), line)]
    if not said:
        raise ValueError(f"{where} does not say the server's arguments")
    if any(other != said[0] for other in said[1:]):
        raise ValueError(f"{where} says the server's arguments {len(said)} times and not the same each time")
    return said[0]


def options_of(command):
    """``{option as a name: the words given with it}`` of a server's command; of a repeated one the last counts."""
    options, name = {}, None
    for word in command:
        if word.startswith("--"):
            name, equals, value = word[2:].partition("=")
            name = name.replace("-", "_")
            options[name] = [value] if equals else []
        elif name is not None:
            options[name].append(word)
    return options


def engine_defaults(framework, env, cwd):
    """The defaults of the engine's own parser: vLLM states no argument that equals one, SGLang states them all."""
    if framework != "vllm":
        return {}
    try:
        return json.loads(said_by([sys.executable, "-B", "-c", DEFAULTS], env, cwd).splitlines()[-1])
    except (ValueError, IndexError, subprocess.SubprocessError) as error:
        raise ValueError(f"the defaults of vLLM's parser cannot be read: {error}") from error


def engine_options(framework, env, cwd):
    """The options of SGLang's own parser (``OPTIONS``); None for vLLM, whose statements name them as written."""
    if framework != "sglang":
        return None
    try:
        return json.loads(said_by([sys.executable, "-B", "-c", OPTIONS], env, cwd).splitlines()[-1])
    except (ValueError, IndexError, subprocess.SubprocessError) as error:
        raise ValueError(f"the options of SGLang's parser cannot be read: {error}") from error


def source_proofs(names, written, env, cwd):
    """``({option: proof}, {option: why not})`` of the options in ``names``, which a command gives (``written``: its words
    after each) with the value vLLM's parser holds anyway, so that no server states them: whether the sources of the
    installed vLLM, read as syntax trees, show that value too. The reading is the one admission makes of the sources a
    sample keeps (discover.engine_defaults); the parser's evaluation and the sources' text are two accounts of a default,
    and one that both do not give stops the run before anything serves."""
    try:
        from discover import engine_defaults as of_sources
    except ImportError:
        return {}, dict.fromkeys(names, "discover.engine_defaults, which reads them, is not in this checkout")
    try:
        found = said_by([sys.executable, "-B", "-c", PACKAGE], env, cwd).splitlines()[-1]
    except (ValueError, IndexError, subprocess.SubprocessError) as error:
        return {}, dict.fromkeys(names, f"the installed vLLM cannot be found: {str(error)[-200:]}")
    sources, proofs, refused = of_sources.Sources(found), {}, {}
    for name in names:
        try:
            proofs[name] = of_sources.unprinted(sources, name, written[name])
        except of_sources.Unread as why:
            refused[name] = str(why)
    return proofs, refused


def fields_of(command, options):
    """``({field: (words given, what the option says alone)}, the options that cannot be placed)`` of a command, read
    as argparse reads it: an option as written, or a beginning of one that no other field's option shares; of a field
    set twice the last counts. A configuration file sets fields, or a draft's configuration, that the command does not
    show: an option that reads one is not placed."""
    fields, unplaced, words = {}, [], None
    for word in command:
        if word.startswith("--"):
            written, equals, value = word.partition("=")
            held = [options[written]] if written in options else []
            held = held or [one for option, one in options.items() if option.startswith(written)]
            if len({field for field, _ in held}) != 1 or held[0][0] in FILES:
                unplaced.append(written)
                words = None
                continue
            field, alone = held[0]
            words = [value] if equals else []
            fields.pop(field, None)
            fields[field] = (words, alone)
        elif words is not None:
            words.append(word)
    return fields, unplaced


def replicated(command, options):
    """Whether a command asks for what a several-card sample cannot hold apart: data-parallel replicas, or under SGLang
    pipeline stages, whose graph captures take each other's file names. A way of asking that is not seen here still shows
    in what the server states and in what the model processes say of their world (``ranks_of``)."""
    if options is None:  # vLLM: the options as written, and its short one
        given = options_of(command)
        short = [value for word, value in zip(command, command[1:]) if word == "-dp"]
        short += [word.partition("=")[2] for word in command if word.startswith("-dp=")]
        if any(value != "1" for value in short):
            return True
        names = (REPLICAS["vllm"],)
    else:
        given = {name: words for name, (words, _) in fields_of(command, options)[0].items()}
        names = (REPLICAS["sglang"], "pp_size")
    return any(given.get(name, ["1"]) != ["1"] for name in names)


def set_by_engine(framework, name, said):
    """Whether a rule of the engine's own, as the statement itself shows it, puts ``said[name]`` there over whatever
    was given: SGLang gives an EAGLE chain of one candidate the draft width its steps make
    (srt/arg_groups/speculative_hook.py)."""
    if framework != "sglang" or name != "speculative_num_draft_tokens":
        return False
    held = ("speculative_algorithm", "speculative_eagle_topk", "speculative_num_steps", name)
    try:
        algorithm, topk, steps, width = (ast.literal_eval(said[key]) for key in held)
        return algorithm in ("EAGLE", "EAGLE3", "STANDALONE") and topk == 1 and width == steps + 1
    except (KeyError, ValueError, SyntaxError, TypeError):
        return False


def algorithm_names(word, draft_given, architectures):
    """The names SGLang may state for the algorithm a command names; None where a draft is given and its
    architectures, which decide, could not be read."""
    word = word.upper()
    if word not in EAGLE_WORDS:
        return (word,)
    if not draft_given:
        return ("EAGLE",)
    if architectures is None:
        return None
    return ("FROZEN_KV_MTP",) if GEMMA4_DRAFTS & set(architectures) else ("EAGLE",)


def drafted(framework, command, options):
    """Whether a draft's architectures decide what the server states: SGLang, a draft given, NEXTN or EAGLE."""
    if framework != "sglang":
        return False
    given = fields_of(command, options or {})[0]
    words = [word.upper() for word in given.get("speculative_algorithm", ([], True))[0]]
    return "speculative_draft_model_path" in given and words in (["NEXTN"], ["EAGLE"])


def draft_config(path, revision, env):
    """(the config.json of a draft, the architectures it names): of a folder, or of a repository that the Hugging Face
    cache holds."""
    folder = Path(path)
    if not folder.is_dir():
        home = env.get("HF_HOME") or Path(env.get("HOME") or "~").expanduser() / ".cache/huggingface"
        held = Path(env.get("HF_HUB_CACHE") or Path(home) / "hub") / f"models--{path.replace('/', '--')}"
        ref = held / "refs" / (revision or "main")
        folder = held / "snapshots" / (ref.read_text().strip() if ref.is_file() else revision or "main")
    try:
        named = json.loads((folder / "config.json").read_bytes())["architectures"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        why = f"{type(error).__name__} under {folder}"
        raise ValueError(f"the config.json of the draft {path} cannot be read: {why}") from error
    if not isinstance(named, list) or not all(isinstance(name, str) for name in named):
        raise ValueError(f"the config.json of the draft {path} names no architectures")
    return folder / "config.json", named


def same_value(value, words, flag):
    """Whether ``value`` is what a command says with ``words`` after an option, ``flag`` where there are none."""
    if not words:
        return value is flag
    if isinstance(value, bool):
        return words[0].lower() == str(value).lower()
    if isinstance(value, (int, float)):
        try:
            return float(words[0]) == value
        except ValueError:
            return False
    return value == words[0]


def repeats_default(command, defaults):
    """The options of ``command`` that say what the engine's parser holds anyway."""
    out = []
    for option, words in options_of(command).items():
        name, flag = option, True
        if name not in defaults and name.startswith("no_") and not words:
            name, flag = name[3:], False
        if name in defaults and len(words) <= 1 and same_value(defaults[name], words, flag):
            out.append(option)
    return out


def bears_out(name, said, words, flag):
    """Whether the value ``said`` is the command's. Only a plain value can be held against it: a template, a JSON
    configuration, a placeholder the launch fills in and a list have only to be said."""
    if len(words) > 1 or "template" in name:
        return True
    if any("${" in word or word.lstrip().startswith(("{", "[")) for word in words):
        return True
    try:
        value = ast.literal_eval(said)
    except (ValueError, SyntaxError):
        return False
    if isinstance(value, list) and len(value) == 1:  # vLLM states a served model's name as a list of it
        value = value[0]
    return same_value(value, words, flag)


def against_command(framework, command, said, options=None, architectures=None, unsaid=()):
    """``(missing, other, unproven)``: what the command holds that the statement does not name, names with another
    value, or need not name. ``options``: those of SGLang's parser. ``architectures``: those of a draft the command
    gives. ``unsaid``: the options the command gives with the default of vLLM's parser, which its server leaves out."""
    missing, other, unproven = [], [], []
    for names in NAMED[framework]:
        if all(said.get(name) in (None, "None", "''") for name in names):
            missing.append(" or ".join(names))
    if framework == "sglang":
        given, unplaced = fields_of(command, options or {})
        missing += [f"{option} (no one field of the engine's parser, or a file)" for option in unplaced]
    else:
        given = {option: (words, True) for option, words in options_of(command).items()}
    for option, (words, flag) in given.items():
        name = option
        if framework == "vllm" and name not in said and name.startswith("no_") and not words:
            name, flag = name[3:], False  # --no-x states x as False
        if name not in said:
            if framework == "vllm" and option in unsaid:
                unproven.append(option)
            else:
                missing.append(name)
        elif name not in REWRITTEN[framework]:
            as_stated = [words]
            if framework == "sglang" and name == "speculative_algorithm" and len(words) == 1:
                allowed = algorithm_names(words[0], "speculative_draft_model_path" in given, architectures)
                if allowed is None:
                    missing.append("which algorithm the draft's config.json makes of it")
                    continue
                as_stated = [[one] for one in allowed]
            if any(bears_out(name, said[name], one, flag) for one in as_stated):
                continue
            if set_by_engine(framework, name, said):
                unproven.append(option)
            else:
                other.append(f"{name} {said[name][:80]}, not the command's {' '.join(words) or flag}")
    return missing, other, unproven


def measured_logs(baseline, concurrency):
    """The server logs of the measurement: exactly the runs that were asked for, each with one result of its requests."""
    runs = [f"{number}-A" for number in range(1, REPEATS + 1)]
    kept = baseline / "repetitions"
    there = sorted(path.name for path in kept.iterdir()) if kept.is_dir() else []
    if there != runs:
        raise ValueError(f"the measurement is of {', '.join(there) or 'no run'}, not of {', '.join(runs)}")
    for run in runs:
        results = sorted((kept / run).glob("*/c*/result.json"))
        if [path.parent.name for path in results] != [f"c{concurrency}"]:
            raise ValueError(
                f"run {run} has {len(results)} results, not the one of concurrency {concurrency}"
            )
        result = json.loads(results[0].read_text())
        asked, done = result.get("num_prompts"), result.get("completed")
        if type(done) is not int or done < 1 or done != asked:
            raise ValueError(f"run {run} completed {done} of {asked} requests")
    return [kept / run / "server.log" for run in runs]


def reported_arguments(framework, command, profile, baseline, concurrency, options=None, env=None, unsaid=()):
    """What the servers say of themselves, against the command they were started with and against each other; with no
    ``baseline`` yet, the profiled server against the command alone. The ``verdict`` is "same", "differing" or
    "unverifiable", and only the first passes."""
    marker, allowed = REPORTED[framework]
    unverifiable, differing, expected, unproven, draft = [], [], set(), set(), {}

    def borne_out(log):
        """What the server of ``log`` says, held against the command; None where nothing of it can be read."""
        try:
            said = said_arguments(log, marker)
        except (OSError, ValueError) as error:
            unverifiable.append(str(error))
            return None
        where = f"{log.parent.name}/{log.name}"
        architectures = None
        if drafted(framework, command, options):
            try:
                keys = ("speculative_draft_model_path", "speculative_draft_model_revision")
                of, revision = (ast.literal_eval(said.get(key, "None")) for key in keys)
                file, architectures = draft_config(str(of), revision, os.environ if env is None else env)
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
                draft.update(file=str(file), of=of, sha256=digest, architectures=architectures)
            except (OSError, ValueError, SyntaxError) as error:
                unverifiable.append(f"{where}: {error}")
        missing, other, not_said = against_command(framework, command, said, options, architectures, unsaid)
        if missing:
            unverifiable.append(f"{where} does not name {', '.join(missing)}")
        differing.extend(f"{where} says {value}" for value in other)
        unproven.update(not_said)
        return said

    logs = []
    if baseline is not None:
        try:
            logs = measured_logs(baseline, concurrency)
        except (OSError, ValueError, AttributeError) as error:
            unverifiable.append(str(error))
            logs = sorted(baseline.glob("repetitions/*/server.log"))
    profiled = borne_out(profile / "server/server.log")
    for said in [borne_out(log) for log in logs]:
        if profiled is None or said is None:
            continue
        names = {name for name in profiled.keys() | said.keys() if profiled.get(name) != said.get(name)}
        differing += [f"the server's own {name}" for name in sorted(names - allowed)]
        expected |= names & allowed
    differing = list(dict.fromkeys(differing))
    verdict = "differing" if differing else "unverifiable" if unverifiable else "same"
    return ({"draft_config": draft} if draft else {}) | {
        "verdict": verdict,
        "differing": differing,
        "differing_allowed": sorted(expected),
        "unverifiable": unverifiable,
        "unproven": sorted(unproven),
    }


def open_plain(name, at=None):
    """``name`` (from the directory open as ``at``) opened without following a link at it, or None where it is no plain
    file. What was opened is what is judged, so nothing can be put in its place in between."""
    try:
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=at)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENXIO):  # a link, a socket
            return None
        raise
    if stat.S_ISREG(os.fstat(descriptor).st_mode):
        return open(descriptor, "rb")
    os.close(descriptor)
    return None


def plain_files(top):
    """(the path below ``top``, the open file) of each plain file there. No link is followed: not ``top`` itself, not a
    directory on the way down, not the file."""
    if top.is_symlink() or not top.is_dir():
        return
    for folder, folders, names, at in os.fwalk(top, follow_symlinks=False):
        folders.sort()
        for name in sorted(names):
            if file := open_plain(name, at):
                with file:
                    yield Path(folder, name).relative_to(top), file


def save_file(file, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as made:
        shutil.copyfileobj(file, made)


def copy_files(source, target, only=None):
    """Copy the files below ``source`` (or below its entries ``only``) to the new directory ``target``. A link, or
    anything that is neither a file nor a directory, is refused, ``source`` itself included: a kept sample names nothing
    outside itself."""
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"{source.name} is not a directory of its own")
    target.mkdir()
    for top in [source / name for name in only] if only else sorted(source.iterdir()):
        for path in [top, *sorted(top.rglob("*"))] if top.is_dir() and not top.is_symlink() else [top]:
            made = target / path.relative_to(source)
            if path.is_dir() and not path.is_symlink():
                made.mkdir(exist_ok=True)
            elif not path.is_symlink() and path.is_file() and (file := open_plain(path)):
                with file:
                    save_file(file, made)
            else:
                raise ValueError(f"{path.relative_to(source)} is neither a file nor a directory")


def keep_records(run, work, records):
    """Hold the two servers' dispatch lines to one another, and leave the profiled server's call records in its output
    for the sample only if they may stand for the service: ``records`` says which, and why not."""

    def lines(top, wanted):
        for relative, file in plain_files(top):
            if relative.name == "server.log" and wanted(relative.parts):
                yield from (line.decode(errors="replace") for line in file)

    profiled = lines(work / "profile", lambda parts: parts[0] == "server")
    records |= dispatch_records.compare(
        profiled, lines(work / "baseline", lambda parts: parts[0] == "repetitions")
    )
    top = work / "profile" / dispatch_records.RECORDS
    sizes = [os.fstat(file.fileno()).st_size for _, file in plain_files(top)]  # none where top is a link
    size, left_out = sum(sizes), None
    if not sizes:
        left_out = "the profiled server wrote none"
    elif size > dispatch_records.RECORDS_LIMIT:
        left_out = f"{size} bytes, over the limit of {dispatch_records.RECORDS_LIMIT}"
    elif records["compared"] == "differs":
        left_out = "the two servers dispatch differently; kept with the run's logs alone"
        for relative, file in plain_files(top):
            save_file(file, run.logs / "call_records_not_the_services" / relative)
    if left_out:
        records["records_left_out"] = left_out
        if top.is_symlink() or not top.is_dir():
            top.unlink(missing_ok=True)
        else:
            shutil.rmtree(top)
    else:
        records["records"] = dispatch_records.RECORDS
    if records["compared"] != "same":
        why = records.get("why", "they differ")
        run.said["warnings"].append(f"the call records were not held to the timed server: {why}")


def assemble(
    work,
    out,
    framework,
    aiter,
    launch,
    commit,
    tracelens,
    warm=None,
    unchecked=(),
    registered=None,
    records=None,
):
    """Write <out>/baseline and then <out>/capture, each whole or not at all. ``registered``: (what the plan took of
    a runner's registration, its digest); the sample holds it, as whoever reads the sample does not have that file."""
    capture, baseline = out / "capture.partial", out / "baseline.partial"
    for partial in (capture, baseline):
        shutil.rmtree(partial, ignore_errors=True)
    copy_files(work / "profile", capture)
    copy_files(work / "baseline", baseline, only=("results.json", "repetitions"))
    manifest = json.loads((capture / "manifest.json").read_text())
    added = {"aiter": aiter, "launch": launch, "tracelens_commit": tracelens}
    added |= {"warm_cache": warm} if warm else {}
    added |= {"graphs_unchecked": list(unchecked)} if unchecked else {}
    added |= {"dispatch_records": records} if records else {}
    if registered:
        record, sha256 = registered
        (capture / "registered").mkdir()
        write_json(capture / "registered/record.json", record)
        write_json(capture / "registered/recipe.json", record["recipe"])
        added["registered"] = {"sha256": sha256}
    if draft := launch.get("reported_arguments", {}).get("draft_config"):
        data = Path(draft["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != draft["sha256"]:
            raise ValueError("the draft's config.json changed since it was read")
        (capture / "draft_config.json").write_bytes(data)
        draft["file"] = "draft_config.json"
    write_json(capture / "manifest.json", manifest | added)
    sources = json.loads((capture / "sources.json").read_text())
    for name in (framework, "aiter"):
        if not (capture / "sources" / name).is_dir():
            raise ValueError(f"the profile kept no {name} sources")
    # aiter_stack is what pack.sh passes on: the AITER that served, which it would else take to be the stack's
    sources |= {"aiter_stack": aiter["source"], "tree": {"commit": commit}}
    write_json(capture / "sources.json", sources)
    baseline.rename(out / "baseline")
    capture.rename(out / "capture")


def logged(path):
    """The lines at the end of a server log, without what the logger put before them."""
    path.seek(max(0, os.fstat(path.fileno()).st_size - TAIL))
    return [LOGGED.sub("", line) for line in path.read().decode(errors="replace").splitlines()]


def raised(lines, start):
    """``(frames, the exception line)`` of the traceback whose head is ``lines[start]``."""
    frames = []
    for line in lines[start + 1 :]:
        if line.lstrip().startswith('File "'):
            frames.append(line.strip()[:LINE])
        elif line and not line[0].isspace():
            return frames[-FRAMES:], line[:LINE]
    return frames[-FRAMES:], None


def crash_in(lines):
    """What a server log's ``lines`` say of a server that did not run on: "fatal", the interpreter's error, with the
    "frames" of the thread it names, innermost first; without one, the "frames" of the first traceback, innermost last,
    and what it "raised"; "error", what the last traceback raised. Empty where they say none of these."""
    said, heads = {}, [at for at, line in enumerate(lines) if TRACEBACK in line]
    fatal = next((at for at, line in enumerate(lines) if FATAL in line), None)
    if fatal is not None:
        said["fatal"] = lines[fatal].split(FATAL, 1)[1][:LINE]
        after = lines[fatal + 1 :]
        for mark in CRASHED_THREAD:
            if (at := next((at for at, line in enumerate(after) if mark in line), None)) is not None:
                frames = []
                for line in after[at + 1 :]:
                    if not line.lstrip().startswith('File "'):
                        break
                    frames.append(line.strip()[:LINE])
                said["frames"] = frames[:FRAMES]
                break
    elif heads:
        said["frames"], said["raised"] = raised(lines, heads[0])
    if heads and (error := raised(lines, heads[-1])[1]):
        said["error"] = error
    return said


def server_said(top):
    """crash_in of the server log written last below ``top``, and which log that is; None where it says nothing."""
    found = None
    for relative, file in plain_files(top):
        if relative.name == "server.log":
            written = os.fstat(file.fileno()).st_mtime
            if not found or written > found[0]:
                found = written, relative, crash_in(logged(file))
    if not found or not found[2]:
        return None
    return {"log": f"{top.name}/{found[1].as_posix()}"} | found[2]


def keep_unpassed(work, out, step, why, gpus=1, server=None):
    """What a run that stopped had sampled, under a name no reader of a sample takes: the card time is spent, and
    whether the stop was right can still be looked at. Plain files alone, no link followed; the manifest goes by another
    name, so nothing loads the directory as a sample; past ``UNPASSED_LIMIT`` a card the logs and results alone. Returns
    what of it was left alone, and why."""
    tops, left = [], []
    for name in ("profile", "baseline"):
        top = work / name
        if top.is_dir() and not top.is_symlink():
            tops.append(top)
        elif os.path.lexists(top):
            left.append(f"nothing of {name}/ was kept: it is not a directory of its own")
    sizes = [os.fstat(file.fileno()).st_size for top in tops for _, file in plain_files(top)]
    if not sizes:
        return left
    whole = sum(sizes) <= UNPASSED_LIMIT * gpus
    target = out / "unpassed"
    target.mkdir()
    said = {"step": step, "why": why, "bytes": sum(sizes), "kept": "all" if whole else "logs and results"}
    said |= {"server": server} if server else {}
    write_json(target / "stopped.json", said)  # first: a copy that fails still says of what run it is
    for top in tops:
        for relative, file in plain_files(top):
            if whole or relative.suffix == ".log" or relative.name in ("result.json", "results.json"):
                kept = target / top.name / relative
                if relative.name == "manifest.json":
                    kept = kept.with_name("stopped_manifest.json")
                save_file(file, kept)
    return left


class Run:
    """capture_run.json, the logs, and the time that is left."""

    def __init__(self, out, plan):
        self.out, self.logs, self.current = out, out / "logs", "setup"
        self.logs.mkdir(exist_ok=True)
        self.deadline = time.time() + plan["limits_s"]["capture"]
        self.said = {"schema": SCHEMA, "workload": plan["workload"], "concurrency": plan["concurrency"]}
        self.said |= {"commit": plan["commit"], "image": plan["image"], "steps": [], "warnings": []}
        self.said["failed"] = None
        self.began = None
        self.warm = None

    def save(self):
        write_json(self.out / "capture_run.json", self.said)

    def step(self, name):
        self.done(ok=True)
        self.current, self.began = name, time.time()
        self.said["steps"].append({"step": name, "started": now(), "ok": False})
        self.save()

    def done(self, ok):
        if self.began is not None:
            self.said["steps"][-1] |= {"ok": ok, "seconds": round(time.time() - self.began)}
            self.began = None
            self.save()

    def left(self):
        seconds = min(LIMITS_S.get(self.current, 3600), self.deadline - time.time())
        if seconds <= 0:
            raise Stopped(self.current, "no time is left of the plan's limit for sampling")
        return seconds

    @contextlib.contextmanager
    def part(self, name):
        """Record under the step that is running how long this part of it took."""
        began = time.time()
        try:
            yield
        finally:
            self.said["steps"][-1].setdefault("parts_s", {})[name] = round(time.time() - began, 1)
            self.save()

    def call(self, argv, env, cwd, log=None, timed=False):
        """Run ``argv``; its output goes to the step's log, with ``timed`` each line behind the time it came."""
        log = self.logs / (log or f"{self.current}.log")
        seconds = self.left()
        try:
            with stamped(log) if timed else contextlib.nullcontext(log) as output:
                code = call([str(word) for word in argv], output, env, cwd, seconds)
        except subprocess.TimeoutExpired as error:
            raise Stopped(self.current, f"passed its time limit of {error.timeout:.0f} s") from error
        if code:
            raise Stopped(self.current, f"exit code {code}, see logs/{log.name}")

    def keep_logs(self, work, name):
        """The logs of a command that failed, with its servers' and clients'. Plain files alone, no link followed."""
        for relative, file in plain_files(work / name):
            if relative.suffix == ".log":
                save_file(file, self.logs / name / relative)


def sample(run, plan, args, work):
    run.step("setup")
    tree, framework = args.tree.resolve(), plan["framework"]["name"]
    env = environment(tree)
    head = said_by(["git", "-C", str(tree), "rev-parse", "HEAD"], env, tree)
    if head != plan["commit"]:
        raise Stopped("setup", f"the tree is at {head}, not the planned {plan['commit']}")
    if said_by(["git", "-C", str(tree), "status", "--porcelain"], env, tree):
        raise Stopped("setup", "the tree has uncommitted changes")
    dispatches = {"on": args.dispatch_records}  # AKLR's own record of them, where asked for
    if args.dispatch_records and (why := dispatch_records.unfit(tree, framework)):
        dispatches = {"on": False, "why": why}
        run.said["warnings"].append(f"no dispatch records: {why}")
    run.said["dispatch_records"] = dispatches
    traced = ["--trace-dispatch"] if dispatches["on"] else []
    said = resolve(tree, plan, env)
    of_recipe = {
        "recipe_sha256": (said["recipe_sha256"], plan["recipe_sha256"]),
        "image": (said["image"]["run"], plan["image"]),
        "framework": (said["framework"]["id"], framework),
        "AITER source": (said["recipe"].get("aiter", "image"), plan["aiter_stack"]),
        "GPUs": (said["recipe"]["gpus"], plan["gpus"]),
        "registration": (said["registered_sha256"], plan.get("registered_sha256")),
    }
    if differing := [name for name, (mine, planned) in of_recipe.items() if mine != planned]:
        raise Stopped("setup", f"the tree's recipe differs from the plan in: {', '.join(differing)}")
    taken = (said["registered"], said["registered_sha256"]) if said["registered_sha256"] else None
    request = json.loads(args.request.read_text())
    asked = (request.get("purpose"), request.get("image"), Path(str(request.get("aklr"))).resolve())
    if asked != ("capture", plan["image"], tree):
        raise Stopped(
            "setup", "the preflight's request is not the one of this sample: purpose, image or tree"
        )
    if (found := gpu_count(env, tree)) != plan["gpus"]:
        raise Stopped("setup", f"{found} GPUs are visible, the plan takes {plan['gpus']}")
    overrides = eager_overrides(framework, said["recipe"]["launch"]["command"], args.grant)
    env["AKLR_EXECUTION_FILE"] = str(execution_file(tree, plan["image"], work, env))
    # read before anything serves: a vLLM server leaves out what equals its parser's default, and an SGLang server
    # states an option under the field its parser gives it
    command = said["recipe"]["launch"]["command"]
    defaults, written = engine_defaults(framework, env, work), options_of(command)
    repeated = repeats_default(command, defaults)
    proofs, refused = source_proofs(repeated, written, env, work) if repeated else ({}, {})
    if refused:
        why = f"the command gives the engine's own default for {', '.join(refused)}, which its server does not state"
        why += (
            ", and the image's vLLM sources do not show it, so admission could not hold it to the command: "
        )
        raise Stopped("setup", why + "; ".join(f"{name}: {one}" for name, one in refused.items()))
    if proofs:
        run.said["defaults_not_stated"] = [proofs[name] for name in repeated]
    options = engine_options(framework, env, work)
    if options is not None and (unplaced := fields_of(command, options)[1]):
        why = f"what the server states could not be held to these options: {', '.join(unplaced)}"
        raise Stopped("setup", f"{why}; each sets no one field of SGLang's parser, or reads a file")
    if (several := plan["gpus"] > 1) and replicated(command, options):
        why = "data-parallel replicas number their ranks alike, and their graph captures, like those of pipeline"
        why += " stages, take each other's names"
        raise Stopped("setup", f"a plan with data-parallel replicas or pipeline stages is not sampled: {why}")
    served_env = env | said["recipe"]["launch"].get("env", {})
    if drafted(framework, command, options):
        given = fields_of(command, options)[0]
        of = " ".join(given["speculative_draft_model_path"][0])
        revision = " ".join(given.get("speculative_draft_model_revision", ([], True))[0])
        if "${" not in of + revision:  # a draft the command names outright is read before anything serves
            draft_config(of, revision or None, served_env)

    run.step("preflight")
    document = work / "preflight.json"
    check = [sys.executable, "-B", tree / "benchmarks/workload/preflight.py", "check"]
    try:
        run.call([*check, "--request", args.request.resolve(), "--out", document], env, tree)
    finally:
        if document.is_file() and not document.is_symlink():
            shutil.copyfile(document, run.logs / "preflight.json")

    of_check = json.loads(document.read_text())
    checked = of_check["stack"]["aiter"]
    if checked["from"] != plan["aiter_stack"]:
        raise Stopped("preflight", f"the dependency check says AITER from {checked['from']}, not the planned")
    departure, wrong = unlike_departure(run.out, checked)
    if wrong:
        raise Stopped("preflight", "; ".join(wrong))
    run.said["departure_check"] = departure or "no dependency check from before the machine is here"

    run.step("tracelens")
    tool = args.tracelens and args.tracelens.resolve()
    if not tool:  # before the install: where it cannot be had, nothing is installed
        tool = work / "tracelens"
        run.call(["git", "clone", "-q", TRACELENS_REPO, tool], env, work)
        run.call(["git", "-C", tool, "checkout", "-q", "--detach", TRACELENS_COMMIT], env, work)
    if not (tool / SHAPE_TOOL).is_file():
        raise Stopped("tracelens", f"{tool} has no {SHAPE_TOOL}")
    git = ["git", "-c", f"safe.directory={tool}", "-C", str(tool)]
    at = said_by([*git, "rev-parse", "--show-toplevel", "HEAD"], env, work).splitlines()
    if Path(at[0]).resolve() != tool.resolve() or at[1] != TRACELENS_COMMIT:
        raise Stopped("tracelens", f"{tool} is not a checkout at {TRACELENS_COMMIT[:12]}")
    if said_by([*git, "status", "--porcelain", "--untracked-files=no"], env, work):
        raise Stopped("tracelens", f"{tool} has local changes")
    run.said["tracelens_commit"] = at[1]

    run.step("install")
    # The log's lines carry their times, and what the script does not do is timed here: what of the step was
    # download, compile or the reading of the image can then be told apart.
    with run.part("read_before"):
        before = image_identity(tree, framework, env, work)
    source, cache = plan["aiter_stack"], work / "cache"
    with run.part("script"):
        script = ["bash", tree / "scripts/install_aklr.sh", cache, framework, source]
        run.call(script, env | {"PYTHONUNBUFFERED": "1"}, tree, timed=True)  # its lines as they are printed
    env |= dict(line.split("=", 1) for line in (cache / "aklr.env").read_text().splitlines() if line)
    with run.part("read_after"):
        installed = image_identity(tree, framework, env, work)
    if any(before[framework][key] != installed[framework][key] for key in ("version", "commit")):
        raise Stopped("install", f"the install replaced the image's {framework}")
    held = before[framework].get("checkout"), installed[framework].get("checkout")
    run.said["engine_checkout"] = {"before_install": held[0], "after_install": held[1]}
    if why := unlike_checkout(*held):
        raise Stopped("install", f"the checkout of {framework} {why}")
    if why := engine_of(framework, plan["framework"]["version"], installed[framework]):
        raise Stopped("install", why)
    if not plan["framework"]["version"]:
        run.said["warnings"].append(f"the tag of the planned image states no version of {framework}")
    stack_commit = json.loads((tree / "stack.json").read_text())["aiter"] if source == "stack" else None
    aiter, wrong = aiter_of(checked, source, before, installed, stack_commit)
    wrong += not_as_checked(framework, source, of_check.get("expected") or {}, installed)
    run.said["installed"], run.said["aiter"] = installed, aiter
    if wrong:
        raise Stopped("install", "; ".join(wrong))
    # one work directory for both commands: their servers then start with the same environment
    shared, client = work / "version", said["client"]
    with run.part(
        "client"
    ):  # while the machine still downloads: no command fetches the load client after this
        fetching = [sys.executable, "-B", "-c", FETCH, client["repo"], client["sha"], shared]
        run.call(fetching, with_path(env, tree / "benchmarks"), tree / "benchmarks")
    if (
        args.warm_cache
    ):  # before anything serves, so that the profiled server and the measured ones find the same
        served_env = env | said["recipe"]["launch"].get("env", {})
        identity = warm_cache.identify(
            tree, plan["image"], aiter["commit"], aiter["source"], installed["versions"]
        )
        jit = warm_cache.modules_directories(served_env, installed[AITER]["file"])
        run.warm = warm_cache.Warm(args.warm_cache.resolve(), tree, cache, jit, identity)
        run.said["warm_cache"] = run.warm.restore()

    version = work / "version.json"
    write_json(version, {"checkout": str(tree), "new_kernels": [], "overrides": overrides})

    def workload(command, out, *more):
        argv = [sys.executable, "-B", "-m", "workload", command, "--workload", plan["workload"]]
        argv += ["--concurrency", plan["concurrency"], "--version", version, "--out", out, "--work", shared]
        argv += ["--grant", args.grant.resolve()] if args.grant else []
        argv += ["--registered", plan["registered"]] if plan.get("registered") else []
        try:
            run.call([*argv, *more], with_path(env, tree / "benchmarks"), tree / "benchmarks")
        except Stopped as stopped:
            run.keep_logs(work, out.name)
            if server := server_said(work / out.name):  # so that nobody has to look for it in the log
                stopped.server = server
                said_of = [f"fatal: {server['fatal']}" if "fatal" in server else None, server.get("error")]
                if words := "; ".join(filter(None, said_of)):
                    stopped.why += f"; {server['log']} says: {words}"
            raise
        finally:
            # the client writes its caches into its checkout, and one with anything in it is fetched again
            for made in list((shared / "inferencex").rglob("__pycache__")):
                shutil.rmtree(made)
        return json.loads((out / "results.json").read_text())

    run.step("profile")
    probes = ["--tracelens", tool, "--keep-sources", "--route-record", "--waves-before-window", "1"]
    probes += [*traced, "--call-records"] if dispatches["on"] else []
    profiled = workload("profile", work / "profile", *probes)
    # held at once: what fails here would fail again after both measurements
    command = profiled["versions"]["A"]["launch"]["command"]
    asked = (framework, command, work / "profile")
    alone = reported_arguments(*asked, None, plan["concurrency"], options, served_env, repeated)
    if alone["verdict"] != "same":
        write_json(run.logs / "launch.json", {"reported_arguments": alone, "same_but_probes": False})
        run.keep_logs(work, "profile")
        why = "; ".join(alone["differing"] + alone["unverifiable"])
        raise Stopped("profile", f"what the profiled server states does not bear out its command: {why}")

    run.step("versions")
    processes = work / "profile/processes"
    records = [json.loads(path.read_text()) for path in sorted(processes.glob("process.*.json"))]
    places = [shared / "versions/A/aklr", tree / "aklr"]
    served, wrong, warned = judge(records, installed, framework, plan["commit"], places)
    run.said["warnings"] += warned
    run.said["model_processes"] = [  # on one card a record only: nothing is asked of it
        {name: record.get(name) for name in ("pid", "rank", "world_size", "cards", "unread")}
        for record in records
        if record.get("model_process")
    ]
    if several:  # each card's model process, its traces and its route record, or the sample is not of the run
        try:
            said_of_server = said_arguments(work / "profile/server/server.log", REPORTED[framework][0])
            replicas = int(said_of_server.get(REPLICAS[framework], "1"))
            ranks, unlike = ranks_of(records, plan["gpus"], replicas)
            wrong += unlike or unlike_ranks(work / "profile", ranks, plan["gpus"] // replicas)
        except (OSError, ValueError, KeyError, TypeError) as error:
            wrong.append(f"the traces and route records cannot be held to the ranks: {error}")
    unchecked = []
    if framework == "sglang":  # before the baseline: a profile that lacks a graph is not worth its time
        try:
            wrong += unlike_graphs(work / "profile", unchecked)
        except (OSError, ValueError, KeyError, TypeError) as error:
            wrong.append(f"the graph captures cannot be held to the server's log: {error}")
        run.said["warnings"] += unchecked
    # an AITER without the plugin interface is sampled only where the request says that the image's is meant
    aiter |= served | {"stack_commit": stack_commit, "stated": request.get("aiter_stack") == "image"}
    if not wrong and not served["interface"] and not (aiter["source"] == "image" and aiter["stated"]):
        wrong = [
            "AITER has no plugin interface, and the request does not say that the image's AITER is meant"
        ]
    if wrong:
        for relative, file in plain_files(work / "profile"):
            if relative.parts[0] == processes.name:
                save_file(file, run.logs / relative)
        run.keep_logs(work, "profile")
        raise Stopped("versions", "; ".join(wrong))

    run.step("baseline")
    shutil.rmtree(shared / "versions")  # made again by the measurement, under the same names
    measured = workload("measure", work / "baseline", "--repeats", str(REPEATS), *traced)

    run.step("launch")
    launch, differing = launches(profiled, measured)
    said = reported_arguments(*asked, work / "baseline", plan["concurrency"], options, served_env, repeated)
    launch["reported_arguments"] = said
    differing += said["differing"]
    launch["same_but_probes"] = not differing and said["verdict"] == "same"
    if not launch["same_but_probes"]:
        write_json(run.logs / "launch.json", launch)
        why = [f"differ in: {', '.join(differing)}"] if differing else []
        why += [f"cannot be verified: {'; '.join(said['unverifiable'])}"] if said["unverifiable"] else []
        raise Stopped("launch", f"the profiled server and the measured ones {'; and '.join(why)}")

    run.step("assemble")
    if dispatches["on"]:
        keep_records(run, work, dispatches)
    warm = run.warm and run.warm.count()
    tracelens = run.said["tracelens_commit"]
    assemble(
        work, run.out, framework, aiter, launch, plan["commit"], tracelens, warm, unchecked, taken, dispatches
    )
    run.done(ok=True)


def save_built(run, plan, whole):
    """Save what was built for a later sampling. ``whole``: every server ended on its own; AITER's modules are saved
    only then. The run ends as it would without this."""
    if run.warm is None:
        return
    made_by = {
        "aklr_commit": plan["commit"],
        "workload": plan["workload"],
        "concurrency": plan["concurrency"],
    }
    run.warm.save(with_modules=whole, made_by=made_by)
    run.save()


def interrupted(_signal, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tree", required=True, type=Path, help="the checkout the server is built from")
    parser.add_argument("--request", required=True, type=Path, help="the preflight's request for this sample")
    parser.add_argument("--tracelens", type=Path, help=f"default: a clone at {TRACELENS_COMMIT[:12]}")
    parser.add_argument("--grant", type=Path, help="what the workload's owner allows to override")
    parser.add_argument("--warm-cache", type=Path, help="kept kernels and modules, restored and saved")
    parser.add_argument(
        "--dispatch-records",
        action="store_true",
        help="have the servers log what AKLR dispatches (AKLR_TRACE=op) and the profiled one keep its calls "
        "(AKLR_EXPORT); not turned on where a plugin reads AKLR_EXPORT",
    )
    args = parser.parse_args(argv)
    out = args.out.resolve()
    try:
        plan = json.loads(args.plan.read_text())
        if plan["schema"] != PLAN_SCHEMA:
            raise ValueError(f"not a {PLAN_SCHEMA} plan")
        out.mkdir(parents=True, exist_ok=True)
        earlier = ("capture", "baseline", "unpassed", "capture_run.json")
        if left := [name for name in earlier if (out / name).exists()]:
            raise ValueError(f"{out} holds an earlier run's {', '.join(left)}; choose a fresh directory")
        run = Run(out, plan)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"capture: {error}", file=sys.stderr)
        return EXIT["setup"]
    before = signal.signal(signal.SIGTERM, interrupted)
    server = None
    with tempfile.TemporaryDirectory(prefix="aklr-capture-", ignore_cleanup_errors=True) as work:
        try:
            sample(run, plan, args, Path(work).resolve())
            save_built(run, plan, whole=True)
            return 0
        except Stopped as stopped:
            step, why, server = stopped.step, stopped.why, stopped.server
        except KeyboardInterrupt:
            step, why = run.current, "interrupted"
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, shutil.Error) as error:
            step, why = run.current, f"{type(error).__name__}: {error}"
        finally:
            signal.signal(signal.SIGTERM, before)
        run.done(ok=False)
        run.said["failed"] = {"step": step, "why": why} | ({"server": server} if server else {})
        run.save()
        try:
            left = keep_unpassed(Path(work), out, step, why, plan.get("gpus", 1), server)
        except OSError as error:  # the stop stays the run's reason and code
            left = [f"what was sampled could not be kept: {error}"]
        if left:
            run.said["warnings"] += left
            run.save()
        save_built(run, plan, whole=False)  # what was compiled by then is as good as after a whole run
        print(f"capture stopped at {step}: {why}", file=sys.stderr)
        return EXIT[step]


if __name__ == "__main__":
    sys.exit(main())
