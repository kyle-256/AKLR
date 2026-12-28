"""The whole card check on one machine: the servers, the comparison of numbers and the verdicts.

    python3 job.py --plan DIR --tree AKLR --weights DIR --out NEW_DIR [--port N] [--deadline SECONDS] [--device cuda]

The cards the sample's server takes are the ones this process sees. A group of changes is served P, N and, where it
holds a patch, F; where a kernel served a call in P, also S, whose saved calls shadow.py then judges. The shared servers
run first. Where one of them does not pass every question it holds, each of those gets servers of its own, the ones that
did not pass first: what one change breaks is not held against the other. Past ``--deadline`` no server is started and
the running one is stopped; what did not run is judged as not run. ``NEW_DIR`` gets one directory a server and
judge.json.

Where a server's ranks no longer went in step (facts.json "comm"), no further server is started: what there is, is
judged, and the machine is free to be given back.

Before any server, the AITER a server of the plan would import is asked its commit (installed.py, in the server's
environment; NEW_DIR/aiter.json). Where that is not the commit the sample ran, or there is no AITER to import, nothing
is served. Where the commit cannot be told, the servers run, aiter.json says "unchecked" and judge.py passes nothing.
A server's own "unchecked" (serve.py) stops nothing either, and no question gets servers of its own for that alone.

NEW_DIR/timing.json says how long each step took.

Exit 0: every question that was given a card ended wired, alone and together. 1: one did not. 2: there is no verdict.

A plan made with --trial tries the tool and accepts nothing. Every group whose graph server got ready gets its S
server and shadow.py, whatever was served, no question gets servers of its own, and the exit is never 0: 4 where every server ran and answered and what
they left was judged, 5 where the run broke off on the way.
"""

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PASSED = ("wired_native", "wired_served")
TRIAL_DONE, TRIAL_BROKEN = 4, 5
# the most one group's comparison of numbers, and the verdicts, are given
SHADOW_S, JUDGE_S = 900, 600


def said(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def run(words, seconds, env=None):
    """A script of this directory to its end, or stopped once ``seconds`` have passed; its exit code."""
    process = subprocess.Popen([sys.executable, str(HERE / words[0]), *map(str, words[1:])], env=env)
    try:
        return process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        process.terminate()  # serve.py stops its server on this
        try:
            return process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
            return process.wait()


def served(run_directory, contracts):
    """Whether a kernel served a call of one of ``contracts`` in this server."""
    for file in (run_directory / "calls").glob("calls-*.jsonl"):
        for text in file.read_text(errors="replace").splitlines():
            try:
                asked = json.loads(text).get("asked", [])
            except ValueError:
                continue
            if any(c in contracts and a == "served" and m in ("dispatch", "serving") for c, m, a in asked):
                return True
    return False


def came_up(run_directory):
    """Whether this server got ready, whatever it did after."""
    file = run_directory / "facts.json"
    return file.is_file() and bool(json.loads(file.read_text()).get("ready"))


def asked_aiter(plan_dir, plan, out):
    """What installed.py says in the server's environment; without "path" where it did not say."""
    from serve import server_env

    try:
        done = subprocess.run(
            [sys.executable, str(HERE / "installed.py")],
            env=server_env(plan_dir, plan),
            cwd=out,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return {"commit": None, "from": "installed.py did not end within 600 s"}
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"commit": None, "from": f"installed.py failed: {done.stderr.strip()[-300:]}"}


def other_aiter(plan_dir, plan, out):
    """(what keeps this machine from standing for the sample's AITER, or None; why that could not be told, or None)."""
    from release import same_commit

    found = asked_aiter(plan_dir, plan, out)
    said = (
        f"the installed AITER is {found.get('commit') or 'of no known commit'} ({found.get('from')}) and the sample "
        f"ran {plan.get('aiter') or 'one the plan does not name'}"
    )
    why = unread = None
    if not same_commit(found.get("commit"), plan.get("aiter")):
        # another commit, or nothing to import, is another AITER; a commit nobody can tell is one not checked
        if plan.get("aiter") and not found.get("commit") and found.get("path", "") is not None:
            unread = said
        else:
            why = said
    record = found | {"sample": plan.get("aiter"), "unchecked": unread}
    (out / "aiter.json").write_text(json.dumps(record) + "\n")
    return why, unread


def main(argv=None):
    from serve import server_env

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("plan", "tree", "weights", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--port", type=int, default=30100)
    parser.add_argument("--deadline", type=float, default=3600.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.plan, args.out = args.plan.resolve(), args.out.resolve()
    plan = json.loads((args.plan / "plan.json").read_text())
    if not plan.get("trial"):
        return checked(args, plan, server_env)
    try:
        return checked(args, plan, server_env)
    except Exception:  # noqa: BLE001  a trial that breaks off says so by its own exit
        traceback.print_exc()
        return TRIAL_BROKEN


def checked(args, plan, server_env):
    """The job itself: its exit code."""
    trial = bool(plan.get("trial"))
    end = time.monotonic() + args.deadline
    args.out.mkdir(parents=True)
    spent = []

    def took(step, started, code):
        spent.append({"step": step, "seconds": round(time.monotonic() - started, 1), "exit": code})
        (args.out / "timing.json").write_text(json.dumps(spent, indent=1) + "\n")

    def timed(step, words, seconds, env=None):
        started = time.monotonic()
        code = run(words, seconds, env)
        took(step, started, code)
        return code

    started = time.monotonic()
    why, unread = other_aiter(args.plan, plan, args.out)
    took("aiter", started, 1 if why else 0)
    if why:
        said(f"{why}: nothing is served")
        return TRIAL_BROKEN if trial else 2
    if unread:
        said(f"not checked, and nothing will pass: {unread}")

    stopped = []

    def serve(number, arm):
        if stopped:
            return None
        if (left := end - time.monotonic()) <= 0:
            said(f"group {number} arm {arm}: not started, the deadline passed")
            return None
        out = args.out / f"g{number}-{arm}"
        words = ["serve.py", "--plan", args.plan, "--group", number, "--arm", arm, "--tree", args.tree]
        code = timed(out.name, [*words, "--weights", args.weights, "--out", out, "--port", args.port], left)
        said(f"group {number} arm {arm}: exit {code}")
        facts = out / "facts.json"
        found = json.loads(facts.read_text()) if facts.is_file() else {}
        for one in found.get("unchecked", []):
            said(f"group {number} arm {arm}: not checked: {one}")
        if comm := found.get("comm"):
            said(
                f"the collective communication did not complete: {comm['why']}; no further server is started"
            )
            stopped.append(comm["why"])
        elif found.get("env_differs"):
            said(f"{found['fault']}; no further server is started")
            stopped.append(found["fault"])
        return out

    def check(number):
        group = plan["groups"][number]
        said(f"group {number}: {', '.join(group['questions'])}")
        graphs = serve(number, "P")
        serve(number, "N")
        if group["patches"]:
            serve(number, "F")
        if graphs and (served(graphs, group["contracts"]) or (trial and came_up(graphs))):
            shadow = serve(number, "S")
            if shadow and (trial or (shadow / "dumps").is_dir()):
                words = ["shadow.py", "--plan", args.plan, "--run", shadow, "--device", args.device]
                left, env = max(min(end - time.monotonic(), SHADOW_S), 1), server_env(args.plan, plan)
                code = timed(f"{shadow.name} shadow", words, left, env)
                said(f"group {number} comparison of numbers: exit {code}")

    def verdicts():
        if timed("judge", ["judge.py", "--plan", args.plan, "--runs", args.out], JUDGE_S):
            return None
        file = args.out / "judge.json"
        return json.loads(file.read_text()) if file.is_file() else None

    shared = [number for number, group in enumerate(plan["groups"]) if "alone" not in group]
    for number in shared:
        check(number)
    if (found := verdicts()) is None:
        return TRIAL_BROKEN if trial else 2
    if trial:
        steps = [
            f"g{number}-{arm}"
            for number in shared
            for arm in ("P", "N", *(["F"] if plan["groups"][number]["patches"] else []), "S")
        ]
        wanted = {*steps, *(f"g{number}-S shadow" for number in shared)}
        complete = (
            bool(shared) and not stopped and wanted <= {one["step"] for one in spent if not one["exit"]}
        )
        said(f"the trial {'ran to its end' if complete else 'broke off'}: it accepts nothing")
        return TRIAL_DONE if complete else TRIAL_BROKEN
    own = {group["alone"]: number for number, group in enumerate(plan["groups"]) if "alone" in group}
    apart = []
    # by what was seen of each: a server of its own does not make up for what could not be checked
    seen = {name: one.get("seen", one["outcome"]) for name, one in found.items()}
    for number in shared:
        held = plan["groups"][number]["questions"]
        if any(seen[name] not in PASSED for name in held):
            apart += sorted((n for n in held if n in own), key=lambda n: seen[n] in PASSED)
    for name in apart:
        check(own[name])
    if apart and (found := verdicts()) is None:
        return 2
    carded = [v for v in found.values() if v["outcome"] != "refused"]
    passed = all(v["outcome"] in PASSED and v["together"] in PASSED for v in carded)
    return 0 if carded and passed else 1


if __name__ == "__main__":
    sys.exit(main())
