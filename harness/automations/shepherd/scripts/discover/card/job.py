"""The whole card check on one machine: every group's servers, the comparison of numbers and the verdicts.

    python3 job.py --plan DIR --tree AKLR --weights DIR --out NEW_DIR [--port N] [--deadline SECONDS] [--device cuda]

The cards the sample's server takes are the ones this process sees. Each group is served P, N and F; where a kernel
served a call in P, also S, whose saved calls shadow.py then judges. Past ``--deadline`` no server is started and the
running one is stopped; what did not run is judged as not run. ``NEW_DIR`` gets one directory a server and judge.json.

Exit 0: every question that was given a card ended wired. 1: one did not. 2: there is no verdict.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PASSED = ("wired_native", "wired_served")


def said(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def run(words, seconds):
    """A script of this directory to its end, or stopped once ``seconds`` have passed; its exit code."""
    process = subprocess.Popen([sys.executable, str(HERE / words[0]), *map(str, words[1:])])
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


def main(argv=None):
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

    def serve(group, arm):
        if (left := end - time.monotonic()) <= 0:
            said(f"group {group} arm {arm}: not started, the deadline passed")
            return None
        out = args.out / f"g{group}-{arm}"
        words = ["serve.py", "--plan", args.plan, "--group", group, "--arm", arm, "--tree", args.tree]
        code = run([*words, "--weights", args.weights, "--out", out, "--port", args.port], left)
        said(f"group {group} arm {arm}: exit {code}")
        return out

    for number, group in enumerate(plan["groups"]):
        graphs = [serve(number, arm) for arm in ("P", "N", "F")][0]
        if graphs and served(graphs, group["contracts"]):
            shadow = serve(number, "S")
            if shadow and (shadow / "dumps").is_dir():
                left = max(end - time.monotonic(), 1)
                code = run(["shadow.py", "--run", shadow, "--device", args.device], left)
                said(f"group {number} comparison of numbers: exit {code}")
    if (
        run(["judge.py", "--plan", args.plan, "--runs", args.out], 600)
        or not (args.out / "judge.json").is_file()
    ):
        return 2
    verdicts = json.loads((args.out / "judge.json").read_text())
    carded = [v["outcome"] for v in verdicts.values() if v["outcome"] != "refused"]
    return 0 if carded and all(outcome in PASSED for outcome in carded) else 1


if __name__ == "__main__":
    sys.exit(main())
