"""discover/card/machine.py end to end against the card check's stand-in engine (test_discover_card.py), with stand-ins
for what needs a card or a machine: the install, the confinement, the measurement of the workload and the memory watch.
The card check itself is the real plan.py, job.py and judge.py."""

import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("card_tests", HERE / "test_discover_card.py")
cards = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cards)

CARD = cards.CARD
REPO = cards.REPO
world, real_world, real_tree = cards.world, cards.real_world, cards.real_tree
spec = importlib.util.spec_from_file_location("card_machine", CARD / "machine.py")
machine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(machine)

# in place of userns.py and shut.py: what is looked at from inside is said to hold, anything else runs as it is
SHUT = """
import json, os, sys
words = sys.argv[1:]
if "-c" in words and "def unreached" in words[words.index("-c") + 1]:
    names = ("git_settings_gone", "egress", "metadata_and_token", "outside_hidden", "weights_read_only")
    bad = os.environ.get("STAND_IN_OPEN", "")
    print("LOOK " + json.dumps({name: [name != bad, ["as the stand-in says"]] for name in names}))
    sys.exit(0)
os.execv(words[0], words)
"""
# `workload measure` itself, for the run that compiles beforehand ("warm") and the measured ones: the tree's own
# session, import paths, check of what each version serves, repetitions, comparison and results.json. Stood in is what
# this host has no card, network or engine for, and nothing else. B is faster than A by what STAND_IN_GAIN says;
# STAND_IN_WRONG makes the run with a change say something untrue
MEASURE = """
import json, os, subprocess, sys, time
from pathlib import Path
words = sys.argv[1:]
warming = words[:1] == ["warm"]
words = words[warming:]
given = lambda name, argv=words: [argv[k + 1] for k, word in enumerate(argv) if word == name]
versions = [json.loads(Path(p).read_text()) for p in given("--version")]
def changes_of(version):
    plugins = Path(version["checkout"]) / "aklr/plugins"
    found = [*plugins.glob("routes/decode_q1.py"), *plugins.glob("rehearsal_*.py")]
    return [p.name for p in [*found, *plugins.glob("routes/impls/*/*/stand_in.json")]]


patched = [bool(changes_of(v)) for v in versions]
work, out = Path(given("--work")[0]), Path(given("--out")[0])
alone = len(versions) == 1
assert patched == ([False] if alone else [False, True]), patched
if warming:
    (work / "inferencex/inferencex-e2e/__pycache__").mkdir(parents=True)
    (work.parent / "cache/compiled-before").write_text("x")
else:
    # nothing an earlier shut-in run left
    assert not (work.parent / "left-by-a-run").exists(), list(work.parent.iterdir())
    (work.parent / "left-by-a-run").write_text("x")
    if alone:
        # nothing was compiled beforehand; what a first start compiles goes where the install says
        assert not (work.parent / "cache/compiled-before").exists()
        cache = work.parent / "cache/install"
        for name in ("flydsl-runtime/k/x.pkl", "flydsl-runtime/k/x.lock", "flydsl-runtime/k/y.lock",
                     "aklr-kernels/hip/k/d/built", "aklr-kernels/hip/k/d.lock"):
            (cache / name).parent.mkdir(parents=True, exist_ok=True)
            (cache / name).write_text("x")
    else:
        # what was compiled before anything was shut in is there again, and the client's checkout is as it was fetched
        assert (work.parent / "cache/compiled-before").is_file()
        assert not list((work / "inferencex").rglob("__pycache__"))
gain = float(os.environ.get("STAND_IN_GAIN", "0.1"))
# a change that gains nothing, for the flow's candidate that is to be rolled back
if not alone and all("q2" in name for name in changes_of(versions[1])):
    gain = 0.001
wrong = os.environ.get("STAND_IN_WRONG", "")

import e2e_perf.runtime as runtime
import workload.__main__ as command
import workload.changes as changes
import workload.session as session
from e2e_perf import client
from workload.version import Version

fraction = "0.5" if wrong == "set up otherwise" and not warming else "0.9"
workload = {"id": "w", "isl": 900, "osl": 100, "num_prompts_per_conc": 1, "min_num_prompts": 4, "seed": 1,
            "random_range_ratio": 1.0, "warmups_per_conc": 0, "dry_run_prompts_per_conc": 0}
plan = {"framework": {"id": "sglang"}, "image": "stand/in", "client": {"repo": "o/c", "sha": "0" * 40},
        "weights": {"repo": "org/m"}, "recipe_sha256": "0" * 64, "hardware": {}, "workloads": [workload],
        "recipe": {"gpus": 1, "served_model_name": "m",
                   "launch": {"command": ["serve", "--mem-fraction-static", fraction], "env": {}},
                   "runtime": {"ready_timeout_s": 60, "poll_s": 1, "point_timeout_s": 60}}}


# the workload, the image and the cards
def resolve(name, concurrency, *a):
    # as the real one does, it measures at the points asked for, which are the ones the change is then judged at
    workload["concurrency"] = concurrency
    return plan


command.resolve = resolve
# the tests' trees are not whole checkouts: a version is read without the look for stack.json
command.load = lambda path, label: Version(
    label, (path.parent / json.loads(path.read_text())["checkout"]).resolve(), None, [], {})
command.check_stack = lambda *a: None
runtime.execution_identity = lambda p: ({"image": p["image"]}, {})
runtime.observed_hardware = lambda: {"devices": []}
runtime.validate_hardware = lambda *a: None
runtime.server_packages = lambda f: {"sglang": "1"}
runtime.fetch = lambda repo, sha, into, *a: (into / "inferencex-e2e").mkdir(parents=True, exist_ok=True) or into
# the engine a version would be loaded into
session.loaded = lambda version, *a: {"aklr": str(version.checkout / "aklr/__init__.py"), "entry_points": {}}


def start(argv, env, host, log, cwd=None):
    linked = next(Path(p) for p in env["PYTHONPATH"].split(os.pathsep) if "/versions/" in p)
    label, checkout = linked.name, (linked / "aklr").resolve().parent
    tokens = 1100000 if wrong == "bigger pool" and label == "B" else 1000000
    said = ("server_args={}\\n"
            f"KV Cache is allocated. dtype: x, #tokens: {tokens}, K size: {tokens / 20000} GB, V size: "
            f"{tokens / 20000} GB\\n"
            f"max_total_num_tokens={tokens}, chunked_prefill_size=16384, available_gpu_mem=8.0 GB\\n"
            "Init Unified Radix Cache. Components: (x). Tree Core: RustUnifiedTreeCore\\n"
            "[pid=1] start build [module_a] under /x\\n\\x1b[32mfinish build [module_a], cost 1.0s \\x1b[0m\\n")
    base = Path(versions[0]["checkout"]).resolve()
    if env.get("AKLR_TRACE") == "all" and checkout != base and os.environ.get("STAND_IN_UNSEEN") != "1":
        for route in changes.routes_changed(*changes.between_checkouts(base, checkout)):
            for framework, target in route["targets"]:
                said += (f"[aklr plugin] pid=1 framework={framework} target={target} route={route['route']} "
                         "result=served reason=-\\n")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(said)
    process = subprocess.Popen(["sleep", "600"], start_new_session=True)
    return runtime.Server(process, f"http://{label}.stand-in")


sent = []


def run_client(argv, inferencex, log, timeout):
    said = lambda name: given(name, argv)[0]
    label = said("--base-url").split("//")[1].split(".")[0]
    asked = int(said("--num-prompts"))
    repeat = sent.count(label)
    if "dry-run" not in said("--result-dir"):
        sent.append(label)
    time.sleep(1.2)
    duration = 1.0 / (1 + repeat / 100) / (1 + gain if label == "B" else 1)
    lied = label == "B" and wrong
    returned = [100] * (asked - 1) + [7 if lied == "failed requests" else 100]
    total = 900 * asked + sum(returned)
    result = {"total_token_throughput": total / duration * (1.5 if lied == "throughput" else 1), "p90_ttft_ms": 1.0,
              "p90_tpot_ms": 1.0, "duration": duration, "input_lens": [900] * asked, "output_lens": returned,
              "num_prompts": asked, "completed": asked, "total_output_tokens": sum(returned),
              "benchmark_outcome": {"failed": 0}}
    Path(said("--result-dir"), said("--result-filename")).write_text(json.dumps(result))
    return 0


runtime.start = session.start = start
runtime.wait_ready = lambda *a, **k: None
client.run = run_client
# the tests' patches hook the engine themselves and declare no route for the command to look for
judge = changes.judge
changes.judge = lambda *a: (lambda rows, why: (rows, why if rows else None))(*judge(*a))
code = command.main(["measure", *words])
if out.is_dir():  # a run that came to nothing leaves no directory
    (out / "not-a-record").symlink_to("/etc/hostname")
sys.exit(code)
"""
# job.py, leaving something behind that the next shut-in run must not find
JOB = """
import os, sys
from pathlib import Path
words = sys.argv[1:]
(Path(words[words.index("--out") + 1]).parent / "left-by-a-run").write_text("x")
os.execv(sys.executable, [sys.executable, "-B", *words])
"""
WATCH = """
import json, sys, time
out = sys.argv[sys.argv.index("--out") + 1]
with open(out, "w") as lines:
    while True:
        said = {"t": time.time(), "used_mb": {"0": 20480}, "total_mb": {"0": 196608}}
        lines.write(json.dumps(said) + "\\n")
        lines.flush()
        time.sleep(0.1)
"""


def free_port():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


def stand_ins(at):
    """(the programs file, HF_HUB_CACHE) of a machine that needs no card."""
    for name, text in (("shut", SHUT), ("measure", MEASURE), ("watch", WATCH), ("job", JOB)):
        (at / f"stand_{name}.py").write_text(text)
    hub = at / "hub"
    repo = hub / "models--org--m"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs/main").write_text("r1\n")
    (repo / "snapshots/r1").mkdir(parents=True)
    plan = {
        "framework": {"id": "sglang"},
        "recipe": {},
        "client": {"repo": "o/c", "sha": "0" * 40},
        "weights": {"repo": "org/m"},
        "workloads": [
            {
                "id": "w",
                "isl": 900,
                "osl": 100,
                "num_prompts_per_conc": 1,
                "min_num_prompts": 4,
                "random_range_ratio": 1.0,
            }
        ],
    }
    nothing = [sys.executable, "-c", "pass"]
    python = [sys.executable, "-B"]
    programs = {
        "install": nothing,
        "fetch": nothing,
        "resolve": [sys.executable, "-c", f"print('RESOLVED ' + {json.dumps(json.dumps(plan))})"],
        "shut": [sys.executable, str(at / "stand_shut.py")],
        "job": [
            *python,
            str(at / "stand_job.py"),
            str(CARD / "job.py"),
            "--device",
            "cpu",
            "--port",
            str(free_port()),
        ],
        "warm": [*python, str(at / "stand_measure.py"), "warm"],
        "measure": [*python, str(at / "stand_measure.py")],
        "watch": [*python, str(at / "stand_watch.py")],
        "homes": [str(at / "home")],
    }
    (at / "programs.json").write_text(json.dumps(programs))
    return at / "programs.json", hub


def job_of(world, patch_file, function="score", repeats=2):
    """A job directory as the card stage makes it, with one candidate."""
    chain, patch = cards.chain_of(world, patch_file, function=function)
    at = world / "job"
    shutil.copytree(chain, at / "inputs/c1/chain")
    shutil.copyfile(patch, at / "inputs/c1/patch")
    (at / "inputs/sample").mkdir(parents=True)
    said = {"launch": {"profile": {"env": {"HF_HUB_OFFLINE": "1"}}}}
    (at / "inputs/sample/manifest.json").write_text(json.dumps(said))
    job = {
        "candidates": {"c1": {"patch": "inputs/c1/patch", "chain": "inputs/c1/chain"}},
        "goal": {"metric": "total_token_throughput", "repeats": repeats, "points": [4]},
        "workload": "w",
        "concurrency": 4,
        "sample": {"manifest": "inputs/sample/manifest.json"},
    }
    (at / "job.json").write_text(json.dumps(job))
    return at / "job.json", patch


def git_of(*pair, count="1"):
    """git's settings by variables: one pair of ``pair``."""
    return {"GIT_CONFIG_COUNT": count, "GIT_CONFIG_KEY_0": pair[0], "GIT_CONFIG_VALUE_0": pair[1]}


def command_of(world, job, out, programs):
    words = [sys.executable, "-I", "-B", CARD / "machine.py", job, out, "--tree", world / "tree"]
    return [str(word) for word in (*words, "--programs", programs)]


def runner_of(world):
    """What a runner that holds the image's inspection puts in a job's environment beside the rest."""
    (world / "execution.json").write_text("{}")
    return {"AKLR_EXECUTION_FILE": str(world / "execution.json")}


def on_the_machine(world, job, **more):
    """(exit code, what it printed, OUT)."""
    programs, hub = stand_ins(world)
    env = {name: value for name, value in os.environ.items() if not machine.shut.CREDENTIAL.search(name)}
    env |= {"HF_HUB_CACHE": str(hub), "PYTHONPATH": os.pathsep.join([str(world / "image"), str(REPO)])}
    env |= git_of("safe.directory", "*") | runner_of(world) | more
    out = world / "out"
    words = command_of(world, job, out, programs)
    done = subprocess.run(words, capture_output=True, text=True, timeout=900, env=env)
    return done.returncode, done.stdout + done.stderr, out


def test_a_served_kernel_gets_its_record_the_comparison_and_the_memory(real_world):
    job, patch = job_of(real_world, cards.real_route())
    code, said, out = on_the_machine(real_world, job)
    digest = hashlib.sha256(patch.read_bytes()).hexdigest()
    assert code == 0, said
    check = json.loads((out / "isolation_check.json").read_text())
    assert check["passed"] is True and check["stand_in"] is True, check
    record = json.loads((out / "card/c1.json").read_text())
    assert (
        record["patch_sha256"] == digest and record["stand_in"] is True and record["server_stopped"] is True
    )
    assert record["hit"]["served"] is True and record["hit"]["evidence"]["served_calls"] > 0, record
    assert record["precision"] == {"above_native": False}, record
    assert record["vram"]["fits"] is True and record["vram"]["steady_gb"] == 20.0, record
    assert record["vram"]["more"]["steady_gb"] == 0.0
    assert record["vram"]["why_not"] == [] and record["vram"]["unproven"] == [], record
    assert record["vram"]["total_gb"] == 192.0 and record["vram"]["without"]["kv_tokens"] == 1000000
    assert "the server without it" in record["vram"]["from"]["kv_left_gb"]
    compared = json.loads((out / "compare/c1.json").read_text())
    assert compared["candidate"] == {"patches": [digest]} and compared["outcome"] == "measured"
    assert not (out / "combined.json").exists()  # one candidate
    # each server's log comes back with the records: the warm-up's and both versions'
    logs = {path.name.rsplit("-", 2)[0]: path.read_text() for path in (out / "logs/servers").iterdir()}
    assert set(logs) == {"warm", "measure-c1"} and all("Tree Core" in text for text in logs.values()), logs
    assert {path.name[-5] for path in (out / "logs/servers").glob("measure-c1-*")} == {"A", "B"}
    # the next stage's own reading of it
    goal = json.loads(job.read_text())["goal"]
    assert machine.gain_of(compared, goal, [digest], True)[0] == "passed"


@pytest.mark.parametrize(
    ("wrong", "fits", "compared"),
    [
        ("set up otherwise", None, "measured"),
        ("bigger pool", True, "measured"),
        ("failed requests", False, "unverified"),
        ("throughput", True, "unverified"),
    ],
)
def test_what_the_run_with_the_change_says_of_itself_is_held_against_the_rest(
    real_world, wrong, fits, compared
):
    job, patch = job_of(real_world, cards.real_route())
    code, said, out = on_the_machine(real_world, job, STAND_IN_WRONG=wrong)
    assert code == 0, said
    record = json.loads((out / "card/c1.json").read_text())
    assert record["vram"]["fits"] is fits, record["vram"]
    # a pool that is not the one the cards' readings give is said, and not held against the change
    pool = any("it says its pool is" in line for line in record["vram"]["notes"])
    assert pool is (wrong == "bigger pool"), record["vram"]
    found = json.loads((out / "compare/c1.json").read_text())
    assert found["outcome"] == compared, found.get("error")
    digest = hashlib.sha256(patch.read_bytes()).hexdigest()
    goal = json.loads(job.read_text())["goal"]
    assert (machine.gain_of(found, goal, [digest], True)[0] == "passed") is (compared == "measured")


def test_with_no_candidate_the_unchanged_checkout_is_run_once_shut_in(world):
    job, _ = job_of(world, cards.route(), function="mlp")
    goal = {"metric": "total_token_throughput", "repeats": 1, "points": [4]}
    job.write_text(json.dumps(json.loads(job.read_text()) | {"candidates": {}, "goal": goal}))
    code, said, out = on_the_machine(world, job)
    assert code == 0, said
    assert json.loads((out / "isolation_check.json").read_text())["passed"] is True
    assert not (out / "logs/warm.log").exists()
    record = json.loads((out / "card/baseline.json").read_text())
    assert record["outcome"] == "measured" and record["error"] is None and record["server_stopped"] is True
    assert (
        record["vram"]["fits"] is True
        and record["vram"]["steady_gb"] == 20.0
        and "more" not in record["vram"]
    )
    # no sample's server log in this job: nothing was expected of the server, and the record says so
    core = {"took": ["RustUnifiedTreeCore"], "expected": None, "python_because": []}
    assert record["tree_core"] == core, record
    compiled = record["compiled"]
    assert compiled["caches"]["flydsl-runtime"] == 1 and compiled["caches"]["aklr-kernels/hip"] == 1, compiled
    assert compiled["asked_and_not_built"] == {
        "aklr-kernels/hip": [],
        "flydsl-runtime": ["flydsl-runtime/k/y.pkl"],
    }
    assert compiled["aiter"] == {"started": ["module_a"], "finished": ["module_a"], "failed": []}
    compared = json.loads((out / "compare/baseline.json").read_text())
    assert compared["candidate"] == {"patches": []}
    assert [one["version"] for one in compared["repetitions"]] == ["A"]
    assert [path.name for path in (out / "logs/servers").iterdir()] == ["measure-baseline-1-A.log"]


def test_a_route_that_hands_back_is_not_hit_and_is_not_measured(world):
    job, _ = job_of(world, cards.route(), function="mlp")
    code, said, out = on_the_machine(world, job)
    assert code == 0, said
    record = json.loads((out / "card/c1.json").read_text())
    assert record["hit"]["served"] is False and record["hit"]["evidence"]["outcome"] == "wired_native", record
    assert record["precision"] == {"above_native": True} and record["vram"]["fits"] is None
    assert not (out / "compare").exists()


@pytest.mark.parametrize(
    ("more", "check"),
    [
        ({"STAND_IN_OPEN": "egress"}, "egress"),
        ({"SOME_API_KEY": "x"}, "credentials_environment"),
        (git_of("http.extraheader", "x"), "credentials_environment"),
        ({"TMPDIR": "SHARED"}, "nothing_needed_on_the_shared_disk"),
        ({"HF_HUB_CACHE": "SHARED"}, "nothing_needed_on_the_shared_disk"),
    ],
    ids=[
        "the network is reached",
        "a credential in the environment",
        "one among git's",
        "the job on the shared disk",
        "the weights on the shared disk",
    ],
)
def test_no_server_is_started_where_isolation_does_not_hold(world, more, check):
    job, _ = job_of(world, cards.route(), function="mlp")
    programs, hub = stand_ins(world)
    env = {name: value for name, value in os.environ.items() if not machine.shut.CREDENTIAL.search(name)}
    env |= {"HF_HUB_CACHE": str(hub)}
    if "SHARED" in more.values():
        # the disk the runner shares, and what is put on it
        shared = world / "shared"
        shutil.copytree(hub, shared / "hub", dirs_exist_ok=True)
        said = json.loads(programs.read_text()) | {"shared": [str(shared)]}
        programs.write_text(json.dumps(said))
        more = {name: str(shared / "hub" if name == "HF_HUB_CACHE" else shared) for name in more}
    env |= more
    out = world / "out"
    words = command_of(world, job, out, programs)
    done = subprocess.run(words, capture_output=True, text=True, timeout=300, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    said = json.loads((out / "isolation_check.json").read_text())
    assert said["passed"] is False and said["checks"][check]["ok"] is False, said
    assert "x" not in json.dumps(said["checks"].get("credentials_environment", {}).get("evidence"))
    assert not (out / "card").exists() and not (out / "logs/install.log").exists()


def test_a_credential_file_on_the_disk_stops_it_too(world):
    job, _ = job_of(world, cards.route(), function="mlp")
    (world / "home").mkdir()
    (world / "home/.netrc").write_text("machine m login l password p\n")
    code, said, out = on_the_machine(world, job)
    assert code == 0, said
    found = json.loads((out / "isolation_check.json").read_text())["checks"]["credentials_disk"]
    evidence = {"present": [str(world / "home/.netrc")], "empty_directory": []}
    assert found == {"ok": False, "evidence": evidence}


@pytest.mark.parametrize("reached", [False, True], ids=["unreached", "reached"])
def test_what_is_looked_at_from_inside(tmp_path, reached):
    """The script itself, not shut in: what it can do it says it can."""
    (tmp_path / "weights").mkdir()
    (tmp_path / "canary").write_text("c")
    (tmp_path / "token").write_text("t")
    answer = (
        "return type('C', (), {'close': lambda s: None})()"
        if reached
        else "raise OSError(101, 'unreachable')"
    )
    wrapped = f"import socket\ndef connect(*a, **k):\n    {answer}\nsocket.create_connection = connect\n"
    (tmp_path / "disk").mkdir()
    (tmp_path / "disk/a").write_text("a")

    def looked(shared):
        args = [
            tmp_path / "weights",
            tmp_path / "canary",
            json.dumps(shared),
            json.dumps(["10.0.0.1", 443]),
            tmp_path / "token",
        ]
        done = subprocess.run(
            [sys.executable, "-c", wrapped + machine.LOOK, *map(str, args)],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return json.loads(done.stdout[5:])

    said = looked([[str(tmp_path / "disk"), str(tmp_path / "disk/a")]])
    assert {name: ok for name, (ok, _) in said.items()} == {
        "git_settings_gone": True,
        "egress": not reached,
        "metadata_and_token": False,
        "outside_hidden": False,
        "weights_read_only": False,
        "shared_disks_out_of_reach": False,
    }
    reasons = {"list": "1 entries", "read": "it was done", "write": "it was done"}
    assert said["shared_disks_out_of_reach"][1] == {str(tmp_path / "disk"): reasons}
    assert (tmp_path / "canary").read_text() == "x" and not list((tmp_path / "weights").iterdir())
    assert [path.name for path in (tmp_path / "disk").iterdir()] == ["a"]  # what was written is taken back
    assert looked([])["shared_disks_out_of_reach"] == [True, "no network mounts"]


def mounted(monkeypatch, *mounts):
    """The mount table reads as an image's root and ``mounts``, whatever this machine has mounted."""
    monkeypatch.setattr(machine.shut, "mounts", lambda: [("/", "overlay"), *((str(p), k) for p, k in mounts)])


def test_every_network_mount_but_the_weights_one_is_a_shared_disk(tmp_path, monkeypatch):
    disk, weights = tmp_path / "data", tmp_path / "models"
    nested = [disk / "users/a", disk / "scratch/users/a"]
    for directory in (*nested, weights / "hub", tmp_path / "local", tmp_path / "added"):
        directory.mkdir(parents=True)
    mounted(
        monkeypatch,
        (disk, "nfs"),
        (weights, "nfs4"),
        (nested[0], "nfs"),
        (nested[1], "lustre"),
        (tmp_path / "local", "ext4"),
    )
    made = a_machine(tmp_path, monkeypatch, programs={"homes": [], "shared": [str(tmp_path / "added")]})
    monkeypatch.setattr(made, "hub", weights / "hub")
    expected = sorted(str(path) for path in (disk, *nested, tmp_path / "added"))
    assert made.shared_places() == expected
    assert made.on_the_shared_disk() == ([], str(weights))
    # what is added is covered where this program may mount, unless something needed is in it
    assert made.covering() == ["--cover-network", "--cover", str(tmp_path / "added")]
    made.added = [str(weights)]
    assert made.covering() == ["--cover-network"]
    assert made.on_the_shared_disk() == (["the weights"], str(weights))
    made.added = []
    # weights on a network disk that others are mounted below are on a shared one
    monkeypatch.setattr(made, "hub", disk / "hub")
    assert made.on_the_shared_disk() == (["the weights"], str(disk))
    shutil.rmtree(made.base)


def test_what_is_needed_on_a_disk_of_any_name_is_found(tmp_path, monkeypatch):
    (tmp_path / "volume").mkdir()
    monkeypatch.setattr(machine.tempfile, "tempdir", str(tmp_path / "volume"))
    mounted(monkeypatch, (tmp_path / "volume", "ceph"))
    made = a_machine(tmp_path, monkeypatch, programs={"homes": []})
    monkeypatch.setattr(made, "hub", tmp_path / "hub")
    assert made.on_the_shared_disk() == (["the job's local directory"], "/")
    mounted(monkeypatch)
    assert made.on_the_shared_disk() == ([], "/") and made.shared_places() == []
    shutil.rmtree(made.base)


@pytest.mark.parametrize("reached", [False, True], ids=["out of reach", "one of them reached"])
def test_each_shared_disk_is_tried_from_inside(tmp_path, monkeypatch, reached):
    """Shut in for real: every mount point, nested ones too, is listed, read and written to."""
    hub, disk = tmp_path / "hub", tmp_path / "data"
    places = [disk, disk / "users/a", disk / "scratch/users/a"]
    for directory in (hub, *places):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "file").write_text("of another")
    made = a_machine(tmp_path, monkeypatch, programs={"homes": []})
    if reached:  # a directory the shut-in process is given stands for a disk it was not to reach
        places.append(made.work / "mounted-here")
        places[-1].mkdir()
        (places[-1] / "file").write_text("of another")
    mounted(monkeypatch, *((place, "nfs") for place in places))
    monkeypatch.setattr(made, "hub", hub)
    made.isolation(hub)
    found = json.loads((made.out / "isolation_check.json").read_text())["checks"]
    assert found["shut_in"]["ok"], found
    disks = found["shared_disks_out_of_reach"]
    assert set(disks["evidence"]) == {str(place) for place in places}, disks
    assert disks["ok"] is not reached, disks
    for place in places[:3]:
        assert set(disks["evidence"][str(place)].values()) <= {"refused", "not there"}, disks
        assert [path.name for path in place.iterdir() if path.is_file()] == ["file"]
    if reached:
        assert disks["evidence"][str(places[-1])]["read"] == "it was done", disks
    shutil.rmtree(made.base)


def test_the_two_that_gained_are_measured_together(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    cards.write(tree, {"aklr/a.py": "A = 0\n", "aklr/b.py": "B = 0\n"})
    cards.git(tree, "init", "-q")
    cards.git(tree, "add", "-A")
    cards.git(tree, "commit", "-qm", "base")
    patches = {}
    for name in "ab":
        (tree / f"aklr/{name}.py").write_text(f"{name.upper()} = 1\n")
        patches[name] = tmp_path / f"{name}.patch"
        patches[name].write_text(cards.git(tree, "diff"))
        cards.git(tree, "checkout", "-q", ".")
    goal = {"metric": "total_token_throughput", "repeats": 2, "points": [4]}
    (tmp_path / "job.json").write_text(json.dumps({"goal": goal}))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    made = machine.Machine(tmp_path / "job.json", tree, tmp_path / "out", {"homes": []})

    def results(digest, gain):
        repetitions = []
        for repeat, label in enumerate("ABBA"):
            raw = {
                "total_token_throughput": 100 + repeat // 2 + (gain if label == "B" else 0),
                "p90_ttft_ms": 1.0,
                "p90_tpot_ms": 1.0,
            }
            repetitions.append({"version": label, "error": None, "points": [{"conc": 4, "raw": raw}]})
        return {"outcome": "measured", "repetitions": repetitions, "candidate": {"patches": [digest]}}

    done = {}
    for name in "ab":
        digest = hashlib.sha256(patches[name].read_bytes()).hexdigest()
        done[name] = ([(digest, patches[name])], {})
        machine.write(made.out / f"compare/{name}.json", results(digest, 20))
    seen = []

    def measure(label, b_tree, plan):
        seen.append((label, (b_tree / "aklr/a.py").read_text(), (b_tree / "aklr/b.py").read_text()))
        return {"outcome": "measured"}, {"fits": True}, {}

    monkeypatch.setattr(made, "measure", measure)
    made.combined(done, {})
    assert seen == [("combined", "A = 1\n", "B = 1\n")]
    said = json.loads((made.out / "combined.json").read_text())
    digests = [done[name][0][0][0] for name in "ab"]
    assert said["candidate"] == {"patches": digests} and said["vram"] == {"fits": True}
    assert (tree / "aklr/a.py").read_text() == "A = 0\n"  # the checkout itself is not touched
    # one that did not gain leaves nothing to put together
    (made.out / "combined.json").unlink()
    machine.write(made.out / "compare/b.json", results(digests[1], 0))
    made.combined(done, {})
    assert not (made.out / "combined.json").exists() and len(seen) == 1
    # measured files go beside the patches; of two that change one file differently, the later is left out
    path, gained = "aklr/plugins/impls/x.json", {"c": "one\n", "d": "another\n"}
    for name, text in gained.items():
        file = tmp_path / f"{name}.json"
        file.write_text(text)
        done[name] = ([], {path: (hashlib.sha256(text.encode()).hexdigest(), file)})
        said = results("", 20)
        said["candidate"] = {"patches": [], "schemas": {path: done[name][1][path][0]}}
        machine.write(made.out / f"compare/{name}.json", said)
    seen.clear()
    monkeypatch.setattr(
        made, "measure", lambda label, b_tree, plan: seen.append((b_tree / path).read_text()) or ({}, {}, {})
    )
    shutil.rmtree(made.trusted / "tree-combined")
    made.ends = time.monotonic() + 100  # no time for a fourth and fifth server run: nothing is put together
    (made.out / "combined.json").unlink(missing_ok=True)
    made.combined(done, {})
    assert seen == [] and not (made.out / "combined.json").exists()
    made.ends = None
    made.combined(done, {})
    assert seen == ["one\n"]
    said = json.loads((made.out / "combined.json").read_text())["candidate"]
    assert said == {"patches": [digests[0]], "schemas": {path: done["c"][1][path][0]}}
    shutil.rmtree(made.base)


def test_a_helper_that_left_its_group_is_ended_with_the_step_and_nothing_else(tmp_path):
    script = f"""
import importlib.util, os, subprocess, sys
spec = importlib.util.spec_from_file_location("card_machine", {str(CARD / "machine.py")!r})
machine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(machine)
machine.subreaper()
keeper = subprocess.Popen(["sleep", "60"])
kept = set(machine.below(()))
quiet = "stdout=s.DEVNULL, stderr=s.DEVNULL"
leave = f"import subprocess as s; print(s.Popen(['sleep', '60'], start_new_session=True, {{quiet}}).pid)"
left = int(subprocess.check_output([sys.executable, "-c", leave]))
assert left in machine.below(kept) and keeper.pid not in machine.below(kept)
machine.sweep(kept)
try:
    os.kill(left, 0)
    raise SystemExit("it lives")
except ProcessLookupError:
    pass
assert keeper.poll() is None
keeper.kill()
"""
    done = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr


# a step that starts a server with a helper in its group and stops it the way the benchmarks do (utils.server.stop)
STOPS_A_SERVER = """
import os, signal, subprocess, sys, time
helper = "[sys.executable, '-c', 'import time; time.sleep(60)']"
server = f"import subprocess, sys, time; subprocess.Popen({helper}); time.sleep(60)"
server = subprocess.Popen([sys.executable, "-c", server], start_new_session=True)
time.sleep(1)
began = time.monotonic()
os.killpg(server.pid, signal.SIGTERM)
while time.monotonic() - began < 30:
    server.poll()
    try:
        os.killpg(server.pid, 0)
    except ProcessLookupError:
        break
    time.sleep(0.1)
print("STOPPED", time.monotonic() - began, flush=True)
"""


def test_a_server_stopped_inside_a_step_is_gone_at_once(tmp_path):
    """The helper outlives the server and comes to this program, the subreaper. Left uncollected until the step ends,
    it would hold the server's group, and whoever stops a server would wait its whole grace."""
    script = f"""
import importlib.util, os, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("card_machine", {str(CARD / "machine.py")!r})
machine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(machine)
machine.subreaper()
made = machine.Machine.__new__(machine.Machine)
made.ends = None
made.base, made.out, made.env = Path({str(tmp_path / "base")!r}), Path({str(tmp_path / "out")!r}), dict(os.environ)
made.base.mkdir()
made.out.mkdir()
print(made.run("stop", [sys.executable, "-c", {STOPS_A_SERVER!r}], 120))
"""
    done = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=90)
    assert done.returncode == 0, done.stdout + done.stderr
    took = float(done.stdout.split("STOPPED ")[1].split()[0])
    assert took < 10, done.stdout


def test_candidates_run_as_ranked_and_only_while_the_jobs_time_lasts(tmp_path, monkeypatch):
    job = {"goal": {"repeats": 2}, "order": ["c2", "c3", "c1"], "limit_s": 10000}
    job["candidates"] = {name: {"measure_plan": "x"} for name in ("c1", "c2", "c3")}
    made = a_machine(tmp_path, monkeypatch, job)
    for name in (
        "install",
        "toolchain",
        "restore_built",
        "warm",
        "keep_built",
        "combined",
        "hold_to_the_card",
    ):
        monkeypatch.setattr(made, name, lambda *_: None)
    # three card servers at 150 s; without and with it two runs each and one more to see what each serves, at 600 s;
    # and the measurement of its entries
    assert made.needs({"measure_plan": "x"}) == 4650 and made.needs({"patch": "p"}) == 4050
    ran = []

    def candidate(item, files, weights, plan):
        ran.append(item)
        made.ends -= 4000  # as long as it took

    monkeypatch.setattr(made, "candidate", candidate)
    made.run_workload({}, None)
    assert ran == ["c2", "c3"]
    said = json.loads((made.out / "card/c1.json").read_text())
    assert set(said) == {"not_run", "stand_in"} and "it may take 4650 s" in said["not_run"], said
    assert sorted(path.name for path in (made.out / "card").iterdir()) == ["c1.json"]
    # what this job's own server runs took is what the next one is reckoned by
    made.server_runs_s = [300, 450]
    assert made.needs({"patch": "p"}) == 450 + 6 * 450
    # a card check that took longer than reckoned stands for the next; a shorter one takes nothing off
    made.check_runs_s = [20]
    assert made.needs({"patch": "p"}) == 450 + 6 * 450
    made.check_runs_s = [20, 800]
    assert made.needs({"patch": "p"}) == 800 + 6 * 450
    shutil.rmtree(made.base)


def test_how_long_a_card_check_took_is_kept_where_a_question_did_not_pass_too(tmp_path, monkeypatch):
    made = a_machine(tmp_path, monkeypatch, {"goal": {"repeats": 2}, "candidates": {}})
    runs = tmp_path / "runs"
    runs.mkdir()

    def run(step, *_):
        if step.startswith("card-"):
            time.sleep(0.05)
            raise machine.Broke("a question did not pass")
        (runs / "judge.json").write_text(json.dumps({"q": {}}))

    monkeypatch.setattr(made, "fresh", lambda: None)
    monkeypatch.setattr(made, "run", run)
    monkeypatch.setattr(made, "take", lambda *_: runs)
    assert made.run_plan("c1", tmp_path / "plan", tmp_path, ["q"]) == {"q": {}}
    assert len(made.check_runs_s) == 1 and made.check_runs_s[0] >= 0.05
    shutil.rmtree(made.base)


def test_before_a_server_of_this_job_ran_the_sample_s_stands_for_one(tmp_path, monkeypatch):
    made = a_machine(tmp_path, monkeypatch, {"goal": {"repeats": 2}, "candidates": {}, "server_s": 1005})
    assert made.needs({"patch": "p"}) == 450 + 6 * 1005
    made.server_runs_s = [700]
    assert made.needs({"patch": "p"}) == 450 + 6 * 700
    shutil.rmtree(made.base)


def test_a_measurement_is_given_as_long_as_its_servers_may_take(tmp_path, monkeypatch):
    job = {"goal": {"repeats": 4}, "candidates": {}, "server_s": 1000, "workload": "w", "concurrency": 8}
    made = a_machine(tmp_path, monkeypatch, job, {"watch": ["sleep", "60"], "homes": []})
    # one server of each version to see what it serves, then four of each: ten of them
    assert made.measure_s(2, 4) == 15000
    # the warm-up is one server, and servers that are short leave the limit what it was
    assert made.measure_s(1, 1) == machine.MEASURE_S
    made.server_runs_s = [300]
    assert made.measure_s(2, 4) == machine.MEASURE_S
    made.server_runs_s = []

    class Enough(Exception):
        pass

    given = []

    def run(step, words, seconds, *_):
        given.append((step, seconds))
        raise Enough

    monkeypatch.setattr(made, "run", run)
    monkeypatch.setattr(made, "fresh", lambda: None)
    monkeypatch.setattr(made, "shut", lambda argv, write: argv)
    monkeypatch.setattr(made, "shut_env", dict)
    with pytest.raises(Enough):
        made.warm()
    with pytest.raises(Enough):
        made.measure("c1", tmp_path / "tree", {})
    assert given == [("warm", machine.MEASURE_S), ("measure-c1", 15000)]
    shutil.rmtree(made.base)


def test_a_step_is_ended_by_the_jobs_clock(tmp_path, monkeypatch):
    made = a_machine(tmp_path, monkeypatch, {"limit_s": machine.WRITE_S + 3})
    began = time.monotonic()
    with pytest.raises(machine.Broke, match="ended 124"):
        made.run("sleeps", ["sleep", "60"], 600)
    assert time.monotonic() - began < 20
    shutil.rmtree(made.base)


def test_calls_served_count_only_where_the_patch_was_in(tmp_path):
    ranks = {"0": {"served": {"a@1": 2}}, "1": {"served": {"a@1": 3, "b@1": 9}}}
    verdict = {"contract": "a@1", "ranks": {"P": ranks, "N": ranks, "F": ranks, "S": ranks}}
    assert machine.served_calls(verdict) == 10


GOOD = git_of("safe.directory", "/some/tree")


@pytest.mark.parametrize(
    ("env", "proven"),
    [
        ({}, []),
        (GOOD, ["GIT_CONFIG_KEY_0"]),
        (git_of("safe.directory", "*"), ["GIT_CONFIG_KEY_0"]),
    ],
    ids=["none", "a checkout it may read", "any checkout"],
)
def test_git_settings_that_only_say_what_may_be_read_are_no_credential(env, proven):
    names, said = machine.git_settings(env)
    assert names == proven and said["ok"] is True, said
    assert "/some/tree" not in json.dumps(said)


@pytest.mark.parametrize(
    "env",
    [
        git_of("http.extraheader", "AUTHORIZATION: basic c2VjcmV0"),
        git_of("url.https://x:t0ken@host/.insteadOf", "https://host/"),
        git_of("url.ssh://host/.insteadOf", "/a"),
        git_of("Safe.Directory", "/a"),
        # one fewer than there are
        GOOD | {"GIT_CONFIG_KEY_1": "safe.directory", "GIT_CONFIG_VALUE_1": "/b"},
        git_of("safe.directory", "/a", count="2"),
        git_of("safe.directory", "/a", count="9"),
        git_of("safe.directory", "/a", count="01"),
        git_of("safe.directory", "/a@b"),
        git_of("safe.directory", "/a\n/b"),
        git_of("safe.directory", "/https://host"),
        git_of("safe.directory", "relative"),
        {"GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "/a"},
        GOOD | {"GIT_CONFIG_KEY_00": "safe.directory"},
        GOOD | {"GIT_CONFIG_PARAMETERS": "'http.extraheader'='x'"},
        GOOD | {"GIT_CONFIG_GLOBAL": "/a"},
        {"GIT_CONFIG_SYSTEM": "/a"},
    ],
    ids=[
        "a header",
        "an address with a token",
        "a rewritten address",
        "another spelling",
        "a count one short",
        "a count one over",
        "too many",
        "a padded count",
        "an @",
        "a newline",
        "an address as a path",
        "a relative path",
        "no count",
        "a number with no pair",
        "parameters",
        "another global file",
        "another system file",
    ],
)
def test_git_settings_that_could_carry_a_credential_are_refused(env):
    names, said = machine.git_settings(env)
    assert names == [] and said["ok"] is False and said["why"], said
    assert not any(
        value in json.dumps(said) for value in env.values() if len(value) > 4 and value != "safe.directory"
    )


def test_nothing_of_gits_variables_is_left_to_what_is_shut_in():
    env = GOOD | {
        "GIT_CONFIG_PARAMETERS": "p",
        "GIT_CONFIG_GLOBAL": "/a",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_DIR": "/d",
    }
    kept = machine.shut.environment(env)
    assert not [name for name in kept if name.startswith("GIT_CONFIG")] and kept["GIT_DIR"] == "/d"


# a card check that passes until its count of calls reaches the one it is told to fail at, and from then on
CHECK = """import pathlib, sys
calls = pathlib.Path(sys.argv[1])
with calls.open("a") as held:
    held.write(sys.argv[3] + "\\n")
if len(calls.read_text().split()) >= int(sys.argv[2]):
    raise SystemExit("the product of two matrices differs from the host's")
"""


@pytest.mark.parametrize(
    ("fails_at", "ran", "records"),
    [
        (9, ["c1", "c2", "c3"], {"c1": None, "c2": None, "c3": None}),
        (1, [], {}),
        (3, ["c1", "c2"], {"c1": False, "c2": True}),
        (4, ["c1", "c2", "c3"], {"c1": False, "c2": False, "c3": True}),
    ],
    ids=["right throughout", "broken from the start", "broke at the second", "broke at the last"],
)
def test_the_card_is_checked_between_candidates(tmp_path, monkeypatch, fails_at, ran, records):
    (tmp_path / "check.py").write_text(CHECK)
    calls = tmp_path / "calls"
    programs = {"check": [sys.executable, str(tmp_path / "check.py"), str(calls), str(fails_at)], "homes": []}
    job = {"goal": {"repeats": 2}, "order": ["c1", "c2", "c3"]}
    job["candidates"] = {name: {"patch": "p"} for name in job["order"]}
    made = a_machine(tmp_path, monkeypatch, job, programs)
    for name in ("install", "toolchain", "restore_built", "warm", "keep_built", "combined", "as_sampled"):
        monkeypatch.setattr(made, name, lambda *_: None)
    monkeypatch.setattr(made, "resolve", lambda: {"weights": {"repo": "org/m"}})
    monkeypatch.setattr(made, "snapshot", lambda _: tmp_path)
    monkeypatch.setattr(made, "isolation", lambda _: True)
    done = []

    def candidate(item, files, weights, plan):
        done.append(item)
        machine.write(made.out / f"card/{item}.json", {"stand_in": True, "hit": {"served": True}})
        machine.write(made.out / f"compare/{item}.json", {"outcome": "measured"})

    monkeypatch.setattr(made, "candidate", candidate)
    assert made.main() == 0
    assert done == ran
    found = {path.stem: json.loads(path.read_text()) for path in sorted((made.out / "card").glob("*.json"))}
    assert {name: said.get("card_broke", {}).get("suspect") for name, said in found.items()} == records
    stopped = made.out / "stopped.json"
    if fails_at == 9:
        assert not stopped.exists() and len(calls.read_text().split()) == 4
    else:
        said = json.loads(stopped.read_text())
        assert said["card_broke"] is True and "differs from the host's" in said["why"], said
        assert len(calls.read_text().split()) == fails_at  # nothing is run or checked after it
    for name, suspect in records.items():
        compared = json.loads((made.out / f"compare/{name}.json").read_text())
        assert compared["outcome"] == ("unverified" if suspect else "measured")
        assert ("error" in compared) is bool(suspect)
    assert set(calls.read_text().split()) == {"cuda:0"}
    shutil.rmtree(made.base)


def test_a_card_a_measurement_found_broken_is_given_nothing_more(tmp_path, monkeypatch):
    made = a_machine(tmp_path, monkeypatch, programs={})
    (tmp_path / "sealed").mkdir()
    rows = [{"schema": "a", "card_sound": False, "why": "crashed"}, {"schema": "b"}]
    monkeypatch.setattr(made, "measure_entries", lambda *_: ({"aklr/x.json": ("0", tmp_path)}, rows))
    monkeypatch.setattr(machine, "not_measured", lambda *_: {})
    for name in ("card_of_schemas", "tree_with", "measure"):
        monkeypatch.setattr(made, name, lambda *_: pytest.fail("the broken card was given more to run"))
    made.begun, made.since = ["c0", "c1"], ["c1"]
    machine.write(made.out / "card/c0.json", {"stand_in": True})
    with pytest.raises(machine.CardBroke, match="the measurement of c1 found it so after a crash"):
        made.candidate("c1", {"measure_plan": str(tmp_path / "sealed")}, tmp_path, {})
    found = {name: json.loads((made.out / f"card/{name}.json").read_text()) for name in ("c0", "c1")}
    assert [found[name]["card_broke"]["suspect"] for name in ("c0", "c1")] == [False, True]
    # a crash after which the card was seen sound stops nothing: the candidate is recorded and the next one is taken up
    rows[0] = {"schema": "a", "card_sound": True, "failed": "did_not_run"}
    rows[1] |= {"failed": "not_measured"}
    monkeypatch.setattr(made, "measure_entries", lambda *_: ({}, rows))
    monkeypatch.setattr(machine, "why_not_accepted", lambda _: {"why": "none"})
    assert made.candidate("c2", {"measure_plan": str(tmp_path / "sealed")}, tmp_path, {}) is None
    assert "card_broke" not in json.loads((made.out / "card/c2.json").read_text())
    made.hold_to_the_card({})
    shutil.rmtree(made.base)


def test_the_records_of_a_run_come_back_whatever_came_of_it(tmp_path, monkeypatch):
    made = a_machine(tmp_path, monkeypatch, programs={"judge": [sys.executable, "-c", "raise SystemExit(3)"]})
    held = made.work / "card-c1"
    for name in ("A/facts.json", "A/shadow.json", "A/server.log", "A/calls.jsonl", "A/core.bin"):
        (held / name).parent.mkdir(parents=True, exist_ok=True)
        (held / name).write_text(name)
    monkeypatch.setattr(made, "fresh", lambda: None)
    monkeypatch.setattr(made, "shut", lambda words, *_: words)
    monkeypatch.setattr(made, "shut_env", lambda: None)

    def run(step, argv, seconds, cwd=None, env=None):
        raise machine.Broke(f"{step} ended 1")

    monkeypatch.setattr(made, "run", run)
    with pytest.raises(machine.Broke, match="judge-c1 ended 1"):
        made.run_plan("c1", tmp_path / "plan", tmp_path, ["q"])
    back = made.out / "records/card-c1/A"
    assert sorted(path.name for path in back.iterdir()) == [
        "calls.jsonl",
        "facts.json",
        "server.log",
        "shadow.json",
    ]
    assert (back / "shadow.json").read_text() == "A/shadow.json"
    # where more were made than a run hands back, what was copied before that still comes back
    monkeypatch.setattr(machine.sandbox, "MADE_FILES", 2)
    held = made.work / "measured-c2"
    held.mkdir()
    for name in ("a.json", "b.json", "c.json"):
        (held / name).write_text("{}")
    with pytest.raises(machine.Broke, match="more records were made"):
        made.take(held, "measured-c2")
    assert len(list((made.out / "records/measured-c2").iterdir())) == 2
    shutil.rmtree(made.base)


def a_machine(tmp_path, monkeypatch, job=None, programs=None):
    """A Machine of an empty tree, to call one step of."""
    (tmp_path / "tree").mkdir()
    (tmp_path / "job.json").write_text(json.dumps(job or {}))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    return machine.Machine(tmp_path / "job.json", tmp_path / "tree", tmp_path / "out", programs)


REFUSED_MOUNT = "shut.py: PermissionError: [Errno 13] mount of /data: Permission denied: nothing is started\n"


@pytest.mark.parametrize(
    ("first", "goes_on"),
    [
        (REFUSED_MOUNT, True),
        (
            "shut.py: PermissionError: [Errno 1] no mount and network namespace could be made: nothing is started\n",
            False,
        ),
        ("shut.py: OSError: [Errno 22] mount of /x: Invalid argument: nothing is started\n", False),
        ("Traceback\n", False),
    ],
    ids=["mount denied", "no namespace", "another failure of a mount", "something else"],
)
def test_the_cover_is_given_up_only_where_mount_is_denied(tmp_path, monkeypatch, first, goes_on):
    made = a_machine(tmp_path, monkeypatch)
    ran = []

    def run(step, argv, *more):
        ran.append(("--cover-network" in argv, step))
        (made.base / "logs").mkdir(exist_ok=True)
        (made.base / f"logs/{step}.log").write_text(first)
        if len(ran) == 1:
            raise machine.Broke("ended 97")
        return "LOOK {}"

    monkeypatch.setattr(made, "run", run)
    if goes_on:
        assert made.look(["true"]) == "LOOK {}"
        assert ran == [(True, "isolation"), (False, "isolation-uncovered")]
        # and every later shut-in run is started the same way
        assert "--cover-network" not in made.shut(["true"], made.work)
    else:
        with pytest.raises(machine.Broke):
            made.look(["true"])
        assert ran == [(True, "isolation")] and made.cover is True
    shutil.rmtree(made.base)


@pytest.mark.parametrize("covered", [True, False])
def test_the_isolation_record_says_what_is_left_uncovered(tmp_path, monkeypatch, covered):
    made = a_machine(tmp_path, monkeypatch, programs={"homes": []})
    made.cover = covered
    monkeypatch.setattr(made, "look", lambda argv: "LOOK {}")
    made.isolation(tmp_path)
    said = json.loads((made.out / "isolation_check.json").read_text())
    assert said["residual"] == ([] if covered else [machine.UNCOVERED])
    assert covered or "cannot read, list or write" in said["residual"][0]
    shutil.rmtree(made.base)


def test_what_a_shut_in_run_left_is_taken_without_following_it(tmp_path, monkeypatch):
    made = a_machine(tmp_path, monkeypatch)
    (tmp_path / "secret.json").write_text('{"s": 1}')
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere/server.log").write_text("not of the run")
    left = made.work / "compare-c1"
    (left / "repetitions/1-A").mkdir(parents=True)
    (left / "repetitions/1-A/server.log").write_text("said")
    (left / "repetitions/1-A/dump.pt").write_text("large")
    (left / "results.json").symlink_to(tmp_path / "secret.json")
    (left / "repetitions/2-B").symlink_to(tmp_path / "elsewhere")
    taken = made.take(left, "compare-c1")
    assert sorted(str(p.relative_to(taken)) for p in taken.rglob("*") if p.is_file()) == [
        "repetitions/1-A/server.log"
    ]
    assert not taken.is_relative_to(made.work)
    # the directory itself turned into a link
    (made.work / "compare-c2").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(machine.Broke):
        made.take(made.work / "compare-c2", "compare-c2")
    shutil.rmtree(made.base)


def test_only_a_directory_with_no_entry_at_all_holds_no_credential(tmp_path):
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    assert machine.empty_directory(ssh)
    for name in ("id_rsa", ".hidden"):
        (ssh / name).write_text("")
        assert not machine.empty_directory(ssh), name
        (ssh / name).unlink()
    (ssh / "sockets").mkdir()
    assert not machine.empty_directory(ssh)
    (ssh / "sockets").rmdir()
    (tmp_path / "link").symlink_to(ssh)
    (tmp_path / "file").write_text("")
    assert not machine.empty_directory(tmp_path / "link") and not machine.empty_directory(tmp_path / "file")


def test_an_empty_ssh_directory_is_said_and_passes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    made = a_machine(tmp_path, monkeypatch, programs={"homes": [str(home)]})
    monkeypatch.setattr(made, "look", lambda argv: "LOOK {}")
    made.isolation(tmp_path)
    found = json.loads((made.out / "isolation_check.json").read_text())["checks"]["credentials_disk"]
    assert found == {"ok": True, "evidence": {"present": [], "empty_directory": [str(home / ".ssh")]}}
    shutil.rmtree(made.base)


@pytest.mark.parametrize(
    ("sampled", "said", "stops"),
    [
        ("Tree Core: RustUnifiedTreeCore", "RustUnifiedTreeCore", False),
        ("Tree Core: RustUnifiedTreeCore", "UnifiedTreeCore", True),
        ("", "UnifiedTreeCore", False),
    ],
    ids=["the sample's", "another than the sample's", "no sample's: the first one seen"],
)
def test_a_server_that_took_another_tree_core_stops_the_job(tmp_path, monkeypatch, sampled, said, stops):
    (tmp_path / "server.log").write_text(sampled + "\n")
    made = a_machine(tmp_path, monkeypatch, {"sample": {"server_log": "server.log"}})
    logs = {"A": [f"Init Unified Radix Cache. Tree Core: {said}\n"]}
    if stops:
        with pytest.raises(machine.Stop, match=f"took the tree core {said}, not RustUnifiedTreeCore"):
            made.same_core(logs)
    else:
        made.same_core(logs)
        # and from then on it is what every other server has to take
        with pytest.raises(machine.Stop):
            made.same_core({"A": ["Tree Core: SomethingElse\n"]})
    shutil.rmtree(made.base)


def test_what_sglang_looks_for_below_home_is_there_where_it_is_shut_in(tmp_path, monkeypatch):
    home = tmp_path / "home"
    built = ".cache/sglang/rust_extensions"
    cards.write(
        home,
        {
            f"{built}/core/abc/core.so": "built",
            f"{built}/targets/t/big": "x",
            ".rustup/settings.toml": "toolchain",
            ".cargo/bin/cargo": "x",
        },
    )
    made = a_machine(tmp_path, monkeypatch, programs={"homes": [str(home)]})
    made.toolchain()
    copied = made.work / "home" / built
    assert (copied / "core/abc/core.so").is_file() and not (copied / "targets").exists()
    assert (made.work / "home/.rustup/settings.toml").read_text() == "toolchain"
    words = made.shut(["true"], made.work)
    read = words[words.index("--read") + 1].split(":")
    assert {str(home / ".rustup"), str(home / ".cargo/bin")} <= set(read)
    assert str(home) not in read and str(home / ".cargo") not in read
    shutil.rmtree(made.base)


def test_the_file_that_says_the_image_is_read_from_a_copy(tmp_path, monkeypatch):
    (tmp_path / "execution.json").write_text('{"Id": "x"}')
    monkeypatch.setenv("AKLR_EXECUTION_FILE", str(tmp_path / "execution.json"))
    made = a_machine(tmp_path, monkeypatch)
    assert made.env["AKLR_EXECUTION_FILE"] == str(made.trusted / "execution.json")
    assert (made.trusted / "execution.json").read_text() == '{"Id": "x"}'
    shutil.rmtree(made.base)


def test_a_workload_that_is_not_the_one_sampled_is_not_run(tmp_path, monkeypatch):
    sampled = {"weights": {"repo": "org/m"}, "recipe_sha256": "a", "registered_sha256": None, "commit": "c"}
    (tmp_path / "plan.json").write_text(json.dumps(sampled))
    made = a_machine(tmp_path, monkeypatch, {"sample": {"plan": "plan.json"}})
    made.as_sampled(sampled | {"client": {}})
    for other in ({"recipe_sha256": "b"}, {"weights": {"repo": "org/n"}}, {"registered_sha256": "r"}):
        with pytest.raises(machine.Broke, match=next(iter(other))):
            made.as_sampled(sampled | other)
    shutil.rmtree(made.base)


def test_the_registration_is_taken_with_the_recipes_beside_it(tmp_path, monkeypatch):
    cards.write(
        tmp_path, {"inputs/sample/registered.yaml": "models: {}\n", "inputs/sample/recipes/a.json": "{}"}
    )
    job = {"workload": "w", "concurrency": 4, "sample": {"registered": "inputs/sample/registered.yaml"}}
    made = a_machine(tmp_path, monkeypatch, job)
    assert made.registered == made.trusted / "registered/registered.yaml"
    assert (made.registered.parent / "recipes/a.json").is_file()
    assert made.measured_words([], 1, made.work)[-2:] == ["--registered", str(made.registered)]
    shutil.rmtree(made.base)


def test_the_load_clients_checkout_can_be_looked_at_without_its_remote(tmp_path):
    # a remote that hands out no more blobs than are asked for, as GitHub does for the client
    origin, source = tmp_path / "remote/o/c.git", tmp_path / "source"
    cards.write(
        source,
        {".gitignore": "*.log\n", "other/.gitignore": "x\n", "inferencex-e2e/infx/__init__.py": "A = 1\n"},
    )
    quiet = {"check": True, "capture_output": True, "text": True}
    who = ["-c", "user.name=t", "-c", "user.email=t@t"]
    for words in (["init", "-q"], ["add", "-A"], [*who, "commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(source), *words], **quiet)
    subprocess.run(["git", "clone", "-q", "--bare", str(source), str(origin)], **quiet)
    for name in ("uploadpack.allowFilter", "uploadpack.allowAnySHA1InWant"):
        subprocess.run(["git", "-C", str(origin), "config", name, "true"], **quiet)
    sha = subprocess.run(["git", "-C", str(origin), "rev-parse", "HEAD"], **quiet).stdout.strip()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"PYTHONPATH": str(REPO / "benchmarks"), "GIT_CONFIG_COUNT": "1"}
    env["GIT_CONFIG_KEY_0"] = f"url.file://{tmp_path}/remote/.insteadOf"
    env["GIT_CONFIG_VALUE_0"] = "https://github.com/"
    step = [sys.executable, "-B", "-c", machine.FETCH, "o/c", sha]
    subprocess.run([*step, str(tmp_path / "work")], env=env, **quiet)
    # a run has a copy of it and no way to any remote
    shutil.copytree(tmp_path / "work", tmp_path / "copy")
    shut = env | {"GIT_ALLOW_PROTOCOL": "none", "GIT_NO_LAZY_FETCH": "1"}
    checkout = tmp_path / "copy/inferencex"
    (checkout / "left-there").write_text("")
    (checkout / "left-there").unlink()
    said = subprocess.run(
        ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=all"], env=shut, **quiet
    )
    assert said.stdout == ""
    kept = (checkout / ".git").stat().st_ino
    subprocess.run([*step, str(tmp_path / "copy")], env=shut, **quiet)
    assert (checkout / ".git").stat().st_ino == kept


def test_the_log_being_written_is_followed_into_the_programs_own_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(machine, "LIVE_S", 0.01)
    made = object.__new__(machine.Machine)
    made.base, made.work = tmp_path, tmp_path / "work"
    (tmp_path / "logs").mkdir()
    log = made.work / "compare-x/repetitions/1-A/server.log"
    log.parent.mkdir(parents=True)
    log.write_text("starting\n")
    ran = threading.Event()
    follower = threading.Thread(target=made.follow, args=("measure-x", "compare-x", ran))
    follower.start()
    target, until = tmp_path / "logs/server-measure-x.log", time.monotonic() + 10
    while not (target.is_file() and target.read_text() == "starting\nready\n") and time.monotonic() < until:
        log.write_text("starting\nready\n")
        time.sleep(0.02)
    ran.set()
    follower.join(10)
    assert not follower.is_alive() and target.read_text() == "starting\nready\n"


# in place of `supplement/measure.py run`: it leaves what measured.json beside it says, as the run on the card would
KERNELS = """
import json, sys
from pathlib import Path
words = sys.argv[1:]
given = lambda name: words[words.index(name) + 1]
said = json.loads(Path(__file__).with_name("measured.json").read_text())
assert given("--image") == said["image"] and Path(given("--plan"), "plan.json").is_file()
assert Path(given("--tree"), "aklr").is_dir()
out = Path(given("--out"))
out.mkdir(parents=True)
for name, text in said["files"].items():
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(text)
"""
THE_IMAGE = "registry/img@sha256:" + "d" * 64


def to_be_measured(world, result=None, accepted=None):
    """(job.json of one candidate that only lacks a measurement, the programs, HF_HUB_CACHE, the schema file's path,
    the text the measurement accepts). ``result`` over what its results.json says; ``accepted``: the text it leaves
    under accepted/, else the one it names."""
    path, text = cards.schema_file()
    frozen = json.loads(text)
    for row in frozen["workloads"]:
        for name in ("accuracy", "speedup", "microseconds"):
            row.pop(name, None)
    frozen = json.dumps(frozen)
    at = world / "job"
    plan = at / "inputs/c1/measure_plan"
    cards.write(plan, {f"schemas/{path}": frozen})
    rows = [{"m": m} for m in (4, 5, 6, 7, 8)]
    entry = {"schema": path, "sha256": hashlib.sha256(frozen.encode()).hexdigest(), "rows": rows}
    (plan / "plan.json").write_text(json.dumps({"entries": [entry]}))
    server = {"server": cards.server_of(), "aiter": cards.SAMPLE_AITER}
    (plan / "server.json").write_text(json.dumps(server))
    (at / "inputs/sample").mkdir(parents=True)
    env = {"launch": {"profile": {"env": {"HF_HUB_OFFLINE": "1"}}}}
    (at / "inputs/sample/manifest.json").write_text(json.dumps(env))
    job = {
        "candidates": {"c1": {"measure_plan": "inputs/c1/measure_plan"}},
        "goal": {"metric": "total_token_throughput", "repeats": 1, "points": [4]},
        "workload": "w",
        "concurrency": 4,
        "sample": {"manifest": "inputs/sample/manifest.json"},
        "image_ref": THE_IMAGE,
        "sites": {"c1": {"gemm@1.0": "sglang.srt.model.Model.moe"}},
    }
    (at / "job.json").write_text(json.dumps(job))
    said = {"contract": "gemm@1.0", "schema": path, "rows": rows, "suggested": True, "failed": "", "why": ""}
    said["native_check"] = [{"said": {"status": "same"}}]
    said["accepted"] = {
        "file": path,
        "tree": path,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "rows": rows,
    }
    said |= result or {}
    said = {name: value for name, value in said.items() if value is not None}
    files = {"results.json": json.dumps([said]), f"accepted/{path}": accepted or text}
    programs, hub = stand_ins(world)
    (world / "stand_kernels.py").write_text(KERNELS)
    (world / "measured.json").write_text(json.dumps({"image": THE_IMAGE, "files": files}))
    program = json.loads(programs.read_text())
    program["kernels"] = [sys.executable, "-B", str(world / "stand_kernels.py")]
    programs.write_text(json.dumps(program))
    return at / "job.json", programs, hub, path, text


def machine_of(world, job, programs, hub):
    """(exit code, what it printed, OUT)."""
    env = {name: value for name, value in os.environ.items() if not machine.shut.CREDENTIAL.search(name)}
    env |= {"HF_HUB_CACHE": str(hub), "PYTHONPATH": os.pathsep.join([str(world / "image"), str(REPO)])}
    env |= git_of("safe.directory", "*") | runner_of(world)
    words = command_of(world, job, world / "out", programs)
    done = subprocess.run(words, capture_output=True, text=True, timeout=900, env=env)
    return done.returncode, done.stdout + done.stderr, world / "out"


def test_a_candidate_that_lacks_a_measurement_is_measured_carded_and_compared(real_world):
    job, programs, hub, path, text = to_be_measured(real_world)
    code, said, out = machine_of(real_world, job, programs, hub)
    assert code == 0, said
    digest = hashlib.sha256(text.encode()).hexdigest()
    assert (out / "card/c1.json").is_file(), said
    record = json.loads((out / "card/c1.json").read_text())
    assert record["schemas"] == {path: digest} and "patch_sha256" not in record, record
    assert record["hit"]["served"] is True and record["precision"] == {"above_native": False}, (record, said)
    assert record["vram"]["fits"] is True and record["server_stopped"] is True, record
    compared = json.loads((out / "compare/c1.json").read_text())
    assert compared["candidate"] == {"patches": [], "schemas": {path: digest}}
    assert (out / "measured/c1/accepted" / path).read_text() == text
    assert json.loads((out / "measured/c1/results.json").read_text())[0]["accepted"]["sha256"] == digest


def test_where_no_file_is_accepted_no_server_is_started(world):
    lost = {"suggested": False, "failed": "speed", "why": "1.01x", "accepted": None}
    job, programs, hub, path, _ = to_be_measured(world, lost)
    code, said, out = machine_of(world, job, programs, hub)
    assert code == 0, said
    record = json.loads((out / "card/c1.json").read_text())
    assert record["measure"] == {"suggested": False, "failed": "speed", "why": f"{path}: 1.01x"}, record
    assert record["server_stopped"] is True and "hit" not in record
    assert not (out / "compare").exists() and not (out / "measured/c1/accepted").exists()
    assert not list((out / "logs").glob("card-*")) and not list((out / "logs").glob("measure-*"))


def test_a_schema_file_with_no_result_or_one_that_says_so_was_not_measured(tmp_path):
    (tmp_path / "plan.json").write_text(json.dumps({"entries": [{"schema": n} for n in "abc"]}))
    said = [{"schema": "a", "failed": "speed"}, {"schema": "b", "failed": "not_measured"}]
    assert machine.not_measured(tmp_path, said) == {"entries": 3, "not_measured": 2}
    assert machine.not_measured(tmp_path, [{"schema": n, "failed": ""} for n in "abc"]) == {}


@pytest.mark.parametrize("taken", [True, False], ids=["a file accepted", "none accepted"])
def test_a_measurement_that_ended_part_way_says_how_much_was_not_measured(real_world, taken):
    lost = {"suggested": False, "failed": "speed", "why": "1.01x", "accepted": None}
    job, programs, hub, path, _ = to_be_measured(real_world, None if taken else lost)
    plan = job.parent / "inputs/c1/measure_plan"
    said = json.loads((plan / "plan.json").read_text())
    # a second schema file of the plan that the measurement never came to
    later = f"{path.removesuffix('.json')}_later.json"
    cards.write(plan, {f"schemas/{later}": (plan / "schemas" / path).read_text()})
    said["entries"].append(said["entries"][0] | {"schema": later})
    (plan / "plan.json").write_text(json.dumps(said))
    code, printed, out = machine_of(real_world, job, programs, hub)
    assert code == 0 and (out / "card/c1.json").is_file(), printed
    record = json.loads((out / "card/c1.json").read_text())
    assert record["measure"]["entries"] == 2 and record["measure"]["not_measured"] == 1, record
    assert ("schemas" in record) is taken and ("why" in record["measure"]) is not taken, record


@pytest.mark.parametrize(
    "result, accepted, said",
    [
        ({}, "something else", "is not the one the result names"),
        ({"schema": "aklr/plugins/impls/other.json"}, None, "no entry of the plan"),
        ({"accepted": {"file": "../x", "tree": "../x", "sha256": "0"}}, None, "is not named or not there"),
    ],
    ids=["other bytes", "another name", "a path of its own"],
)
def test_an_accepted_file_that_is_not_the_named_one_is_not_taken(world, result, accepted, said):
    job, programs, hub, _, _ = to_be_measured(world, result, accepted)
    code, printed, out = machine_of(world, job, programs, hub)
    assert code == 0, printed
    assert said in printed and not (out / "card/c1.json").exists(), printed
    assert not (out / "measured/c1/accepted").exists() and not (out / "compare").exists()


# in place of the run that compiles beforehand: says whether a kernel was there at its start, "builds" it as the engine
# would (the library, its mark and the lock of who asked), and then measures as the stand-in does
BUILDS = """
import os, sys
from pathlib import Path
words = sys.argv[1:]
cache = Path(words[words.index("--work") + 1]).parent / "cache/install"
kernel = cache / "aklr-kernels/hip/k/d"
print("HAD", (kernel / "built").is_file(), flush=True)
kernel.mkdir(parents=True, exist_ok=True)
for name in (kernel / "built", kernel / "lib.so", kernel.parent / "d.lock"):
    if not name.is_file():
        name.write_text("x")
measure = str(Path(__file__).with_name("stand_measure.py"))
os.execv(sys.executable, [sys.executable, "-B", measure, *words])
"""
THIS_MACHINE = {
    "image": "sha256:" + "a" * 64,
    "aiter_commit": "b" * 40,
    "aiter_source": "image",
    "torch": "2.0",
    "python": "3.12",
    "hipcc": "HIP version: 7.0; AMD clang version 23.0.0git (https://example.invalid abc)",
    "rocm": "7.0",
    "flydsl": "1.0",
    "triton": "3.0",
}


def with_a_store(world, identity=THIS_MACHINE):
    """(a way to run the job once more, the store): the stand-ins build a kernel beforehand, and say what machine this
    is, or fail at saying it where ``identity`` is None."""
    programs, hub = stand_ins(world)
    (world / "stand_builds.py").write_text(BUILDS)
    (world / "aiter_here").mkdir()
    said = {"identity": identity, "aiter_file": str(world / "aiter_here/__init__.py")}
    told = f"print('IDENTITY ' + {json.dumps(json.dumps(said))})" if identity else "raise SystemExit(3)"
    program = json.loads(programs.read_text())
    program["warm"] = [sys.executable, "-B", str(world / "stand_builds.py"), "warm"]
    program["identity"] = [sys.executable, "-c", told]
    programs.write_text(json.dumps(program))
    env = {name: value for name, value in os.environ.items() if not machine.shut.CREDENTIAL.search(name)}
    env |= {"HF_HUB_CACHE": str(hub), "PYTHONPATH": os.pathsep.join([str(world / "image"), str(REPO)])}
    env |= git_of("safe.directory", "*")
    store = world / "store"

    def run(job, out):
        words = [*command_of(world, job, world / out, programs), "--warm-cache", str(store)]
        done = subprocess.run(words, capture_output=True, text=True, timeout=900, env=env)
        assert done.returncode == 0, done.stdout + done.stderr
        return world / out

    return run, store


def entries(store):
    return sorted(entry.name for entry in store.iterdir()) if store.is_dir() else []


def warm_cache_of(out):
    return json.loads((out / "warm_cache.json").read_text())


def test_what_the_unchanged_checkout_built_is_kept_and_put_in_place_the_next_time(world):
    job, _ = job_of(world, cards.route(), function="mlp", repeats=1)
    run, store = with_a_store(world)

    first = run(job, "first")
    said = warm_cache_of(first)
    assert said["used"] is None and said["why"] == "the store has no entry this run may use", said
    assert "HAD False" in (first / "logs/warm.log").read_text()
    assert said["saved"]["entries"]["aklr-kernels/hip"] == 1 and entries(store) == [said["saved"]["entry"]], (
        said
    )

    second = run(job, "second")
    again = warm_cache_of(second)
    assert again["used"] == said["saved"]["entry"], again
    assert "HAD True" in (second / "logs/warm.log").read_text(), "it was not in place before the server"
    assert again["hit"]["aklr-kernels/hip"] == 1 and again["built"]["aklr-kernels/hip"] == 0, again
    assert again["saved"] is None and entries(store) == [said["saved"]["entry"]], again


def test_the_shut_in_run_takes_from_the_store_and_adds_nothing_to_it(world):
    job, _ = job_of(world, cards.route(), function="mlp", repeats=1)
    run, store = with_a_store(world)
    run(job, "first")
    kept = entries(store)
    goal = {"metric": "total_token_throughput", "repeats": 1, "points": [4]}
    job.write_text(json.dumps(json.loads(job.read_text()) | {"candidates": {}, "goal": goal}))

    out = run(job, "baseline")
    said = warm_cache_of(out)
    assert said["used"] == kept[0] and "saved" not in said, said
    assert said["hit"]["aklr-kernels/hip"] == 1 and said["built"]["flydsl-runtime"] == 1, said
    compiled = json.loads((out / "card/baseline.json").read_text())["compiled"]["caches"]
    assert compiled["aklr-kernels/hip"] == 0 and compiled["flydsl-runtime"] == 1, compiled
    assert entries(store) == kept


@pytest.mark.parametrize("identity", [None, THIS_MACHINE | {"image": None}], ids=["not said", "no image"])
def test_a_machine_that_cannot_say_what_it_is_uses_no_entry_and_keeps_none(world, identity):
    job, _ = job_of(world, cards.route(), function="mlp", repeats=1)
    run, store = with_a_store(world, identity)
    out = run(job, "first")
    said = warm_cache_of(out)
    assert said["used"] is None and said["why"] and entries(store) == [], said
    assert json.loads((out / "card/c1.json").read_text())["server_stopped"] is True


def test_a_combined_run_is_reckoned_with_the_servers_it_starts(tmp_path, monkeypatch, capsys):
    made = a_machine(tmp_path, monkeypatch, {"goal": {"repeats": 2}, "candidates": {}, "server_s": 600})
    monkeypatch.setattr(machine, "gain_of", lambda *_: ("passed",))
    monkeypatch.setattr(made, "hold_to_the_card", lambda _: pytest.fail("started with too little time"))
    done = {}
    for name in ("c1", "c2"):
        machine.write(made.out / f"compare/{name}.json", {"outcome": "measured"})
        done[name] = ([(name, f"{name}.patch")], {})
    # time for two runs of each version, not for the one more of each that a measurement starts
    made.ends = time.monotonic() + 5 * 600 + machine.WRITE_S
    made.combined(done, {})
    said = capsys.readouterr().out
    assert "no combined measurement" in said and "it may take 3600 s" in said, said
    shutil.rmtree(made.base)
