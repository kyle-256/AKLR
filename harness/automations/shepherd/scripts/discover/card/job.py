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
environment; NEW_DIR/aiter.json). Where that is not the commit the sample ran, nothing is served.

Exit 0: every question that was given a card ended wired, alone and together. 1: one did not. 2: there is no verdict.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PASSED = ("wired_native", "wired_served")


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


def other_aiter(plan_dir, plan, out):
    """What keeps this machine from standing for the sample's AITER, or None."""
    from release import same_commit
    from serve import server_env

    done = subprocess.run(
        [sys.executable, str(HERE / "installed.py")],
        env=server_env(plan_dir, plan),
        cwd=out,
        capture_output=True,
        text=True,
        timeout=600,
    )
    try:
        found = json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        found = {"commit": None, "from": f"installed.py failed: {done.stderr.strip()[-300:]}"}
    (out / "aiter.json").write_text(json.dumps(found | {"sample": plan.get("aiter")}) + "\n")
    if same_commit(found.get("commit"), plan.get("aiter")):
        return None
    return (
        f"the installed AITER is {found.get('commit') or 'of no known commit'} ({found.get('from')}) and the sample "
        f"ran {plan.get('aiter') or 'one the plan does not name'}"
    )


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
    end = time.monotonic() + args.deadline
    args.plan, args.out = args.plan.resolve(), args.out.resolve()
    plan = json.loads((args.plan / "plan.json").read_text())
    args.out.mkdir(parents=True)
    if why := other_aiter(args.plan, plan, args.out):
        said(f"{why}: nothing is served")
        return 2

    stopped = []

    def serve(number, arm):
        if stopped:
            return None
        if (left := end - time.monotonic()) <= 0:
            said(f"group {number} arm {arm}: not started, the deadline passed")
            return None
        out = args.out / f"g{number}-{arm}"
        words = ["serve.py", "--plan", args.plan, "--group", number, "--arm", arm, "--tree", args.tree]
        code = run([*words, "--weights", args.weights, "--out", out, "--port", args.port], left)
        said(f"group {number} arm {arm}: exit {code}")
        facts = out / "facts.json"
        if facts.is_file() and (comm := json.loads(facts.read_text()).get("comm")):
            said(
                f"the collective communication did not complete: {comm['why']}; no further server is started"
            )
            stopped.append(comm["why"])
        return out

    def check(number):
        group = plan["groups"][number]
        said(f"group {number}: {', '.join(group['questions'])}")
        graphs = serve(number, "P")
        serve(number, "N")
        if group["patches"]:
            serve(number, "F")
        if graphs and served(graphs, group["contracts"]):
            shadow = serve(number, "S")
            if shadow and (shadow / "dumps").is_dir():
                words = ["shadow.py", "--plan", args.plan, "--run", shadow, "--device", args.device]
                code = run(words, max(end - time.monotonic(), 1), env=server_env(args.plan, plan))
                said(f"group {number} comparison of numbers: exit {code}")

    def verdicts():
        if run(["judge.py", "--plan", args.plan, "--runs", args.out], 600):
            return None
        file = args.out / "judge.json"
        return json.loads(file.read_text()) if file.is_file() else None

    shared = [number for number, group in enumerate(plan["groups"]) if "alone" not in group]
    for number in shared:
        check(number)
    if (found := verdicts()) is None:
        return 2
    own = {group["alone"]: number for number, group in enumerate(plan["groups"]) if "alone" in group}
    apart = []
    for number in shared:
        held = plan["groups"][number]["questions"]
        if any(found[name]["outcome"] not in PASSED for name in held):
            apart += sorted((n for n in held if n in own), key=lambda n: found[n]["outcome"] in PASSED)
    for name in apart:
        check(own[name])
    if apart and (found := verdicts()) is None:
        return 2
    carded = [v for v in found.values() if v["outcome"] != "refused"]
    passed = all(v["outcome"] in PASSED and v["together"] in PASSED for v in carded)
    return 0 if carded and passed else 1


if __name__ == "__main__":
    sys.exit(main())
