"""One server of the card check, run on the machine, and what it did written down.

    python3 serve.py --plan DIR --group K --arm P|N|F|S --tree AKLR --weights DIR --out NEW_DIR
        [--port N] [--python PYTHON]

``--plan`` is what plan.py wrote and ``--tree`` a checkout at its base. The arms:

    P  the group's patches and schema files, the sample's own server: does it start, and do the routes get to ask AKLR
    N  neither, CUDA graphs off and the group's contracts disabled, the requests twice: what the engine computes
    F  the patches and schema files, else as N: with AKLR handing every call back, the patched functions have to return
       what N's did
    S  as F, but calls of each set of input shapes also run with AKLR serving and are saved for shadow.py; the engine
       goes on with what it computes without AKLR

The server has to be the sample's: what each of its processes was started with is held against what the sample's server
was launched with (facts.json "env_differs"), and one that differs gets no request. What could not be read is not a
difference: it is listed in facts.json "unchecked", the server is driven all the same, and judge.py passes nothing of it.
In a plan made with --trial, so are a cache that was not flushed, a first request past "first_s" and an engine that is
not seen to be done with a request, where the collectives say no rank is out of step.

Once the server is ready it first gets two requests with "first_s" to answer in. Where one does not return then, or
the server is not ready in time with a rank inside a collective, every process of the server is asked for its Python
stacks (calls/stacks-<pid>.txt) before it is stopped, and facts.json says the collectives did not complete, apart from
a server that did not start: what each rank last entered is in calls/comm-<pid>.json.

The server gets the image's environment (the plan's, where it holds one; else a short list of this process's names)
and the sample's, and nothing else of this process's but the cards it may see. ``NEW_DIR`` gets server.log, calls/ (probe/card_probe.py) and facts.json.
"""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("P", "N", "F", "S")
GRAPH_FLAGS = ("--cuda-graph-backend-decode", "--cuda-graph-backend-prefill")
# the same as JSON, which the engine takes over the flags above
GRAPH_JSON = "--cuda-graph-config"
# what sitecustomize.py of the probe says into server.log where the probe could not start
NOT_STARTED = "card probe not started"
# of this process's environment, what a server gets where the image's own is not given
KEPT = ("PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "PYTHONPATH", "ROCM_PATH", "HIP_PATH")
# how many times the quiet time ranks of a group that are not level are waited for (settled())
PATIENCE = 20
# which cards the job was given: the server's whatever its environment is made of
CARDS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
# what scripts/install_aklr.sh writes into its aklr.env: a sample's server runs with it, so each arm's takes it from
# this process's environment
INSTALLED = (
    "FLYDSL_RUNTIME_CACHE_DIR",
    "FLYDSL_AUTOTUNE_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "AKLR_KERNEL_CACHE_DIR",
    "PIP_CACHE_DIR",
    "AITER_JIT_DIR",
    "AKLR_COMPAT_PATCHES_STRICT",
)
# what the card itself sets in a server, whatever the sample's had: not held against what the sample's was launched with
OWN = ("PYTHONPATH", "AKLR_TRACE", "AKLR_MEASURED_DIR")
# which network the ranks of one machine meet on: the machine's the job runs on, not the sample's (shut in there is no
# network but lo, shut.py)
NETWORK = ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME")
# what only this run of the program put into its environment, of the names a server takes for switches of its own.
# AKLR_EXECUTION_FILE tells the tree's benchmarks which image they are in (benchmarks/utils/image.py); no server reads
# it, and the sampling's server does not get it (benchmarks/utils/server.py, INFRA_ENV)
OF_THIS_RUN = ("AKLR_EXECUTION_FILE",)


def command_of(command, arm, weights, port, python):
    """The sample's launch line for ``arm``: its places filled in and, but for P, the CUDA graphs off."""
    said = [w.replace("${E2E_MODEL_PATH}", str(weights)).replace("${E2E_PORT}", str(port)) for w in command]
    if said[0] in ("python", "python3"):
        said[0] = python
    if arm == "P":
        return said
    kept, skip = [], False
    for word in said:
        if skip:
            skip = False
        elif word.split("=")[0] in (*GRAPH_FLAGS, GRAPH_JSON):
            skip = "=" not in word
        else:
            kept.append(word)
    return kept + [word for flag in GRAPH_FLAGS for word in (flag, "disabled")]


def server_env(plan_dir, plan):
    """What the sample's server runs in, whatever it serves: the image's environment where the plan carries it; else,
    where it carries what the sample's server was launched with, this process's whole environment, as the sampling gives
    its server its own; else the basic variables of it."""
    image, sampled = plan_dir / "image_env.json", plan.get("sampled_env")
    if image.is_file():
        env = json.loads(image.read_text())
    elif sampled is not None:
        env = {name: value for name, value in os.environ.items() if name not in OF_THIS_RUN}
    else:
        env = {name: os.environ[name] for name in KEPT if name in os.environ}
    env |= {name: os.environ[name] for name in (*CARDS, *INSTALLED) if name in os.environ}
    # what the launcher of the sample filled in is not a value
    env |= {k: v for k, v in (plan["server"].get("env") or {}).items() if "${" not in str(v)}
    # the switches among them; the path of the installed checkout is each server's own
    env |= {k: v for k, v in (sampled or {}).items() if k != "PYTHONPATH"}
    env |= {name: os.environ[name] for name in NETWORK if name in os.environ}
    # this program's own directory is none of a server's: the sampling takes its own off too (capture.environment)
    own = HERE.parents[1]
    paths = env.pop("PYTHONPATH", "").split(os.pathsep)
    if others := [path for path in paths if path and Path(path).resolve() != own]:
        env["PYTHONPATH"] = os.pathsep.join(others)
    return env


def unlike_sample(plan, group, arm, environ):
    """The names in which ``environ``, of a process of the server, is not what the sample's server was launched with.
    Nothing where the plan says nothing of that."""
    if (sampled := plan.get("sampled_env")) is None:
        return []
    expected = {k: v for k, v in sampled.items() if k not in (*OWN, *NETWORK)}
    if arm in ("N", "F"):
        expected["AKLR_DISABLE"] = ",".join(group["contracts"])
    differs = {name for name, value in expected.items() if environ.get(name) != value}
    # AKLR's own switches that the sample's server did not have
    known = (*expected, *INSTALLED, *OWN, "AKLR_SGLANG_PLUGIN", "AKLR_DISABLE")
    differs |= {name for name in environ if name.startswith("AKLR_") and name not in known}
    return sorted(differs)


def env_check(plan, group, arm, process, calls):
    """(unlike_sample of every process of the server's own group that loaded the probe, the launched one among them, by
    what each recorded as it started; what of that could not be read). Not by /proc/<pid>/environ: the engine names its
    processes, which writes over what that reads."""
    pids = {process.pid} | {int(file.stem.split("-")[1]) for file in calls.glob("stacks-*.txt")}
    differs, unread, read = set(), set(), 0
    for pid in sorted(pids):
        try:
            if os.getpgid(pid) != process.pid:
                continue
        except ProcessLookupError:
            continue
        read += 1
        try:
            environ = json.loads((calls / f"env-{pid}.json").read_text())
        except (OSError, ValueError):
            unread.add("a process of the server left no record of its environment")
            continue
        differs |= set(unlike_sample(plan, group, arm, environ))
    if not read:
        unread.add("no process of the server could be read")
    return sorted(differs), sorted(unread)


def environment(args, plan, group, version_path, probe_config):
    env = server_env(args.plan, plan)
    paths = [str(HERE / "probe"), str(version_path), *filter(None, env.get("PYTHONPATH", "").split(":"))]
    env |= {
        "PYTHONPATH": ":".join(paths),
        "PYTHONDONTWRITEBYTECODE": "1",
        "AKLR_SGLANG_PLUGIN": "1",
        "AKLR_TRACE": "op",
        "PS_CARD_PROBE": str(probe_config),
    }
    if args.arm in ("N", "F"):
        env["AKLR_DISABLE"] = ",".join(group["contracts"])
    if plan["measured"]:
        env["AKLR_MEASURED_DIR"] = str(args.plan / "measured")
    return env


def prepared(args, group):
    """The checkout this arm serves: the base one for N, else a copy with the group's patches applied and its schema
    files put in."""
    if args.arm == "N":
        return args.tree
    tree = args.out / "tree"
    shutil.copytree(args.tree, tree, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    # no checkout above the copy is git's: it would skip what lies outside its own paths without a word
    env = os.environ | {"GIT_CEILING_DIRECTORIES": str(args.out)}
    for name in group["patches"]:
        patch = args.plan / "patches" / f"{name}.patch"
        if hashlib.sha256(patch.read_bytes()).hexdigest() != name:
            raise SystemExit(f"{patch} is not the patch the plan names")
        subprocess.run(["git", "apply", str(patch)], cwd=tree, env=env, check=True, timeout=120)
    for name, digest in group["schemas"].items():
        given = args.plan / "schemas" / name
        if hashlib.sha256(given.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{given} is not the schema file the plan names")
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(given, tree / name)
    return tree


def linked(tree, work):
    """A directory that, on PYTHONPATH, is ``tree`` installed (benchmarks/workload/version.py of the checkout)."""
    sys.path.insert(0, str(tree / "benchmarks"))
    from workload.version import Version

    return Version("card", tree).link(work)


def post(port, path, body=None, seconds=60):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method="POST")
    request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=seconds) as response:
        return response.status, response.read()


def ask(port, model, prompt, max_tokens, seconds):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True}
    try:
        status, said = post(port, "/v1/completions", body, seconds)
        text = json.loads(said)["choices"][0]["text"]
        return {"status": status, "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
    except (OSError, ValueError, KeyError, IndexError) as error:
        said = {"status": getattr(error, "code", None), "error": f"{type(error).__name__}: {error}"[:300]}
        if isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError):
            said["timed_out"] = seconds
        return said


class Unanswered(Exception):
    """A request that did not return in its time."""

    def __init__(self, seconds, what="a request did not return within"):
        super().__init__(f"{what} {seconds:g} s")


def answered(said):
    """``said``, or Unanswered."""
    if "timed_out" in said:
        raise Unanswered(said["timed_out"])
    return said


def rank_states(calls):
    """What each process of the server last wrote of its rank's collectives (probe/card_probe.py)."""
    states = []
    for file in sorted(calls.glob("comm-*.json")):
        try:
            states.append(json.loads(file.read_text()))
        except (OSError, ValueError):
            continue
    return states


def incomplete(states):
    """What says that the ranks' collectives did not complete, or None: a rank inside one, or ranks of one group that
    entered a collective among them a different number of times."""
    held = [s for s in states if s.get("collectives")]
    if inside := sorted({s["rank"] for s in held if (s.get("last") or {}).get("state") == "entered"}):
        return f"ranks {inside} are inside a collective"
    entered = {}
    for state in held:
        for key, count in state["collectives"].items():
            among = entered.setdefault(key, {})
            among[state["rank"]] = among.get(state["rank"], 0) + count
    for key, counts in sorted(entered.items()):
        name, _, among = key.rpartition("@")
        said = {int(r): counts.get(int(r), 0) for r in among.split(",") if r}
        if len(set(said.values())) > 1:
            return f"the ranks of a group entered {name} a different number of times: {said}"
    return None


def hung(process, calls, why):
    """What facts.json says of ranks that no longer go in step: why, the last collective of each rank, and the processes
    asked for their Python stacks."""
    last = {s["rank"]: s["last"] for s in rank_states(calls) if s.get("last")}
    return {"why": why, "last": last, "asked": stacks_of(process, calls)}


def stacks_of(process, calls):
    """Have every process of the server's own group that left a stack file write its Python stacks into it."""
    asked = []
    for file in sorted(calls.glob("stacks-*.txt")):
        pid = int(file.stem.split("-")[1])
        try:
            if os.getpgid(pid) == process.pid:  # no other process is ever signalled
                os.kill(pid, signal.SIGUSR2)
                asked.append(pid)
        except ProcessLookupError:
            continue
    time.sleep(5)
    return asked


def ready(process, port, seconds):
    """None once the server answers its health check; else why it did not."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if (code := process.poll()) is not None:
            return f"the server ended with {code} before it was ready"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as response:
                if response.status == 200:
                    return None
        except OSError:
            pass
        time.sleep(1)
    return f"the server was not ready after {seconds} s"


def stop(process):
    """End the server's own process group."""
    for sign, seconds in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(process.pid, sign)
        except ProcessLookupError:
            return
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            process.poll()  # the leader, once ended, is collected: then an empty group is gone
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.2)


def label(path, text):
    """Say what the calls from here on belong to (probe/card_probe.py)."""
    staged = path.with_suffix(".new")
    staged.write_text(text)
    os.replace(staged, path)


def model_of(plan):
    command = [part for word in plan["server"]["command"] for part in word.split("=", 1)]
    named = "--served-model-name" in command
    return command[command.index("--served-model-name") + 1] if named else "default"


def standing(calls):
    """Where the ranks' collectives stand, or None while a rank is inside one."""
    states = rank_states(calls)
    if any((s.get("last") or {}).get("state") == "entered" for s in states):
        return None
    return sorted(
        (s["pid"], sum(s["collectives"].values()), sum(s.get("calls", {}).values())) for s in states
    )


def in_step(states):
    """Whether the ranks of each group the server talks in are where each other is: none inside a collective, each
    having entered the group's collectives as often and started as many calls of each sampled function."""
    if incomplete(states):
        return False
    calls = {s["rank"]: json.dumps(s.get("calls", {}), sort_keys=True) for s in states}
    groups = {key.rpartition("@")[2] for s in states for key in s.get("collectives", {})}
    return all(len({calls.get(int(r)) for r in among.split(",")}) == 1 for among in groups if among)


def settled(calls, seconds, limit, apart=None):
    """True once what the last request left running is done on every rank: for ``seconds`` no rank entered a collective
    or started a sampled call and none was inside one, and the ranks of each group stand level (in_step), so that none
    is still on its way to a call the others have made. Ranks that stay quiet and not level for PATIENCE times
    ``seconds`` do not do the same, which judge.py reads from what they wrote: they are taken as they stand, and
    ``apart``, a list the caller keeps, is told, so that this is waited for once. False where none of this came within
    ``limit`` seconds."""
    apart = [] if apart is None else apart
    end = time.monotonic() + max(limit, seconds)
    before, since = standing(calls), time.monotonic()
    while True:
        if before is not None and (quiet := time.monotonic() - since) >= seconds:
            if apart or in_step(rank_states(calls)):
                return True
            if quiet >= PATIENCE * seconds:
                apart.append(True)
                return True
        if time.monotonic() > end:
            return False
        time.sleep(0.05)
        if (now := standing(calls)) != before or now is None:
            before, since = now, time.monotonic()


def goes_on(args, plan, facts, why):
    """Whether the server is driven on past a thing the engine did not do as it was waited for: in a trial, where no
    rank's collectives say that one is out of step. ``why`` is written down then."""
    if not plan.get("trial") or incomplete(rank_states(args.out / "calls")):
        return False
    facts.setdefault("unchecked", []).append(why)
    return True


def settle(args, plan, facts):
    """Before the label changes: every rank has to find the same one at the same call. An engine that a trial has once
    given up on seeing done is given its quiet time from then on."""
    if args.unsettled:
        time.sleep(plan["settle_s"])
    elif not settled(args.out / "calls", plan["settle_s"], plan["first_s"], args.apart):
        why = f"the engine was not seen to be done with a request within {plan['first_s']:g} s"
        if not goes_on(args, plan, facts, f"{why}: calls may be written down under the next request"):
            raise Unanswered(plan["first_s"], "the ranks were not done with a request after")
        args.unsettled = True


def first(args, plan, said, port, facts):
    """Two requests with little time to answer in, before any that counts: a rank that skips a collective shows here."""
    label(args.out / "window", "first")
    for prompt in said["serial"][:2]:
        one = ask(port, model_of(plan), prompt, said["max_tokens"], plan["first_s"])
        late = f"a first request did not return within {plan['first_s']:g} s, no collective left incomplete"
        if "timed_out" in one and goes_on(args, plan, facts, late):
            break
        answered(one)
    settle(args, plan, facts)


def drive(args, plan, said, port, facts):
    """The serial requests, pass by pass, labelled s<pass>.<request>; then the load, all at once (labelled "load", and
    for S "s1.load"): N, F and S compare calls of it too.

    A label is changed only once the engine has finished what the last request left running, so that every rank of a
    model finds the same label at the same call: they have to agree on which calls run twice."""
    model = model_of(plan)
    window = args.out / "window"
    facts["passes"] = []
    for number in range(1, (plan["passes"] if args.arm == "N" else 1) + 1):
        label(window, "")
        try:
            post(port, "/flush_cache")
        except urllib.error.HTTPError as error:
            why = f"the engine's cache was not flushed before pass {number}: HTTP {error.code}"
            if not goes_on(args, plan, facts, why):
                raise
        answers = []
        for index, prompt in enumerate(said["serial"]):
            label(window, f"s{number}.{index}")
            answers.append(answered(ask(port, model, prompt, said["max_tokens"], plan["request_s"])))
            settle(args, plan, facts)
        facts["passes"].append(answers)
    label(window, "s1.load" if args.arm == "S" else "load")
    with ThreadPoolExecutor(said["concurrency"]) as pool:
        facts["load"] = list(
            pool.map(lambda p: ask(port, model, p, said["max_tokens"], plan["request_s"]), said["load"])
        )
    for one in facts["load"]:
        answered(one)
    # an engine may run a step on after its last answer: a server stopped in the middle of one leaves a rank one
    # collective ahead of the others
    settle(args, plan, facts)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("plan", "tree", "weights", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--group", required=True, type=int)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--port", type=int, default=30100)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    args.plan, args.tree, args.out = args.plan.resolve(), args.tree.resolve(), args.out.resolve()
    args.apart = []  # settled(): the ranks of a group were found not to do the same
    args.unsettled = False  # settle(): a trial gave up on seeing the engine done
    plan = json.loads((args.plan / "plan.json").read_text())
    given = (args.plan / "requests.json").read_bytes()
    if hashlib.sha256(given).hexdigest() != plan["requests_sha256"]:
        raise SystemExit("the requests are not the ones the plan was written with")
    group, said = plan["groups"][args.group], json.loads(given)
    args.out.mkdir(parents=True)
    calls = args.out / "calls"
    calls.mkdir()
    version_path = linked(prepared(args, group), args.out)
    compared = {}
    for name in group["questions"]:
        question = plan["questions"][name]
        compared.setdefault(question["target"], []).append(question["contract"])
    probe = {
        "targets": group["targets"],
        "out": str(calls),
        "env": sorted(set(plan.get("sampled_env") or ()) - set(OWN)),  # recorded by each process (the probe)
        "digests": args.arm in ("N", "F"),
        "limit": plan["limit"],
        "window": str(args.out / "window"),
        "collectives": plan["collectives"],
        "twice": None
        if args.arm not in ("N", "F")
        else {"every": plan["shadow_every"], "calls": plan["shadow_calls"], "total": plan["shadow_total"]},
        "shadow": None
        if args.arm != "S"
        else {
            "dir": str(args.out / "dumps"),
            "contracts": compared,
            "hand_back": group["contracts"],
            "every": plan["shadow_every"],
            "calls": plan["shadow_calls"],
            "total": plan["shadow_total"],
            "ranks": plan["shadow_ranks"],
        },
    }
    (args.out / "probe.json").write_text(json.dumps(probe))
    command = command_of(plan["server"]["command"], args.arm, args.weights, args.port, args.python)
    env = environment(args, plan, group, version_path, args.out / "probe.json")
    facts = {"arm": args.arm, "group": args.group, "command": command, "ready": False, "fault": None}
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that the server is stopped below
    started = time.monotonic()
    with open(args.out / "server.log", "w") as log:
        process = subprocess.Popen(
            command, cwd=args.out, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        facts["fault"] = ready(process, args.port, plan["ready_timeout_s"])
        if not facts["fault"]:
            facts["ready"], facts["ready_s"] = True, round(time.monotonic() - started)
            if plan.get("sampled_env") is not None:
                facts["env_differs"], unread = env_check(plan, group, args.arm, process, calls)
                if unread:
                    facts["unchecked"] = unread
        if facts.get("env_differs"):
            facts["fault"] = (
                f"the server's environment is not the sample's: {', '.join(facts['env_differs'])}"
            )
        elif not facts["fault"]:
            first(args, plan, said, args.port, facts)
            drive(args, plan, said, args.port, facts)
            facts["requests_s"] = round(time.monotonic() - started) - facts["ready_s"]
        elif process.poll() is None and (why := incomplete(rank_states(calls))):
            # still starting, as it captures its graphs, and its ranks no longer in step
            facts["comm"] = hung(process, calls, f"{facts['fault']}: {why}")
    except Unanswered as error:
        facts["fault"] = str(error)
        if why := incomplete(rank_states(calls)):
            facts["comm"] = hung(process, calls, f"{error}: {why}")
        else:  # it did not answer and nothing says a collective is why: the stacks are all there is
            stacks_of(process, calls)
    except (OSError, urllib.error.URLError) as error:
        facts["fault"] = f"the server could not be driven: {type(error).__name__}: {error}"[:300]
    finally:
        if facts["ready"] and not facts["fault"] and (code := process.poll()) is not None:
            facts["fault"] = f"the server ended with {code} under the requests"
        # what is logged from here on is the stopping's: an engine that is told to stop logs what it gives up on
        facts["stop_at_byte"] = (args.out / "server.log").stat().st_size
        stopping = time.monotonic()
        stop(process)
        facts["stop_s"] = round(time.monotonic() - stopping)
        logged = (args.out / "server.log").read_bytes()
        lines = logged.decode(errors="replace").splitlines()
        served = logged[: facts["stop_at_byte"]].decode(errors="replace").splitlines()
        # anywhere in a line: the engine logs one behind its own words
        facts["tracebacks"] = sum("Traceback (most recent call last)" in line for line in served)
        if failed := next((line[line.index(NOT_STARTED) :] for line in lines if NOT_STARTED in line), None):
            facts.setdefault("unchecked", []).append(f"a process of the server: {failed[:300]}")
        facts["log_tail"] = lines[-40:]
        (args.out / "facts.json").write_text(json.dumps(facts, indent=1) + "\n")
    print(args.arm, "ready" if facts["ready"] else "not ready", facts["fault"] or "")
    return 0 if facts["ready"] and not facts["fault"] else 1


if __name__ == "__main__":
    sys.exit(main())
