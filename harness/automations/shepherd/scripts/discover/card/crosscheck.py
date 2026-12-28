"""What a run shut in says of itself, held against what it did not write.

A server with a change in it writes its own log, and can write every file of the run it is part of. What is believed of
it here is only what agrees with readings it could not write: the cards' own, the time the run took as seen from
outside, the workload's plan, and the server without the change as it was read before anything of the change ran.
These find numbers that are wrong or do not belong together. They do not stop code that sets out to make every record
of a run agree: that takes a load client outside what is shut in, which this is not. The limits that follow:
a duration is only held to the time its server ran, so one that was made shorter is not found; the client keeps no
time of each request, so the latency percentiles cannot be made again (CHECKED says so in every comparison); a server
with the change that holds device memory it has no use for can make the cards' readings agree with a KV pool it does
not have, which is for the review of the patch to find; and the bytes a KV token takes are those of the server without
the change, so a change that makes a token smaller or larger is not judged by what it really holds.
"""

import json
import re
from datetime import datetime

RECORDS_BYTES = 4 * 1024 * 1024
# what a KV pool may be said to be above the one without the change, and away from what the cards' readings leave
MORE, APART = 0.01, 0.02
# results.json against the client's own file of a point
SUM_APART = 0.005
# the seconds a time written to the second may be off by
SECOND = 2
SOURCES = {
    "steady_gb": "the cards' own readings",
    "peak_gb": "the cards' own readings",
    "total_gb": "the cards' own readings",
    "kv_left_gb": "tokens: the server with the change; bytes a token: the server without it",
    "kv_needed_gb": "tokens: the workload's plan; bytes a token: the server without the change",
    "out_of_memory": "the server with the change",
    "without": "the cards and the server before anything of the change ran",
}


# what every comparison says of itself
CHECKED = {
    "throughput": "recomputed from the client's lengths and duration",
    "latency": "as the run said it, not recomputed",
}
# of results.json's "run", what two runs have to have alike for one to be read against the other: the request set, the
# cards, the weights, the image and what is installed in it
ALIKE = ("workloads", "gpus", "weights", "image", "client", "recipe_sha256", "server_packages")


def read(path):
    """A record a shut-in process may have written, or None: a plain file of a sane size that holds an object."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > RECORDS_BYTES:
            return None
        said = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError):
        return None
    return said if isinstance(said, dict) else None


def epoch(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def configured(results, version):
    """How a version's server and load were set up, by the run's own results.json: what ALIKE names, the launch
    command and the launch environment but the module path, which is the checkout's."""
    run = results.get("run") or {}
    launch = ((results.get("versions") or {}).get(version) or {}).get("launch") or {}
    env = {name: value for name, value in (launch.get("env") or {}).items() if name != "PYTHONPATH"}
    return {name: run.get(name) for name in ALIKE} | {"command": launch.get("command"), "env": env}


def unlike(reference, other):
    """The names of what two configured() differ in."""
    return sorted(name for name in reference.keys() | other.keys() if reference.get(name) != other.get(name))


def tree_cores(text):
    """The radix tree cores a server's log says it took."""
    return sorted(set(re.findall(r"Tree Core: (\w+)", text)))


def workload_of(plan, name):
    return next((w for w in plan.get("workloads") or [] if w.get("id") == name), None)


def load_tokens(plan, concurrency):
    """What the load holds at once, by the plan: the concurrency times a request's input and output, at the largest
    workload. Infinite where the plan does not say, so that it never fits."""
    try:
        return max(concurrency * (w["isl"] + w["osl"]) for w in plan["workloads"])
    except (KeyError, TypeError, ValueError):
        return float("inf")


def points(out, results):
    """Each load of a run: (its repetition, its point, the client's own file of it or None)."""
    for number, repetition in enumerate(results.get("repetitions") or [], 1):
        folder = out / "repetitions" / f"{number}-{repetition.get('version')}"
        for point in repetition.get("points") or []:
            file = folder / str(point.get("workload")) / f"c{point.get('conc')}" / "result.json"
            yield repetition, point, read(file) if file.resolve().is_relative_to(out.resolve()) else None


def unserved(out, results, plan):
    """{version: why its load was not served whole}, by the client's file of each point: every request there, completed,
    none failed, and as many tokens returned as were asked for."""
    found = {}
    seen = set()
    for repetition, point, said in points(out, results):
        version = repetition.get("version")
        seen.add(version)
        where = f"{version} c{point.get('conc')}"
        workload = workload_of(plan, point.get("workload"))
        try:
            asked = max(workload["num_prompts_per_conc"] * point["conc"], workload["min_num_prompts"])
            whole = (
                point["status"] == "ok"
                and said["num_prompts"] == said["completed"] == asked == len(said["output_lens"])
                and said["benchmark_outcome"]["failed"] == 0
                and sum(said["output_lens"]) == said["total_output_tokens"]
                # a fixed length is asked for, and the client has the engine go on past the model's end
                and (workload["random_range_ratio"] != 1.0 or set(said["output_lens"]) == {workload["osl"]})
            )
        except (KeyError, TypeError, ValueError):
            whole = False
        if not whole:
            found.setdefault(version, []).append(f"{where}: the load was not served whole")
    for repetition in results.get("repetitions") or []:
        version = repetition.get("version")
        if repetition.get("error"):
            found.setdefault(version, []).append(f"{version}: {str(repetition['error'])[:200]}")
        elif version not in seen:
            found.setdefault(version, []).append(f"{version}: no load was run")
    return found


def restarted(logs):
    """{version: why} of the versions a server of which started more than once in one log."""
    return {
        version: [f"{version}: a server started again"]
        for version, texts in logs.items()
        if any(text.count("server_args=") > 1 for text in texts)
    }


def unadded(out, results, window):
    """Why results.json does not add up: with the throughput the client's per-request lengths make over its duration,
    or with the time the run took as seen from outside, ``window`` (began, ended)."""
    began, ended = window
    faults, last = [], began
    for repetition in results.get("repetitions") or []:
        try:
            start, finish = epoch(repetition["started_at"]), epoch(repetition["finished_at"])
        except (KeyError, TypeError, ValueError):
            return ["a repetition says no time"]
        if start < last - SECOND or finish > ended + SECOND or finish < start:
            faults.append(f"{repetition.get('version')}: a repetition outside the time the run took")
        last = finish
    for repetition, point, said in points(out, results):
        where = f"{repetition.get('version')} c{point.get('conc')}"
        try:
            duration = float(said["duration"])
            summed = (sum(said["input_lens"]) + sum(said["output_lens"])) / duration
            told = float(point["raw"]["total_token_throughput"])
            room = epoch(repetition["finished_at"]) - epoch(point["started_at"])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            faults.append(f"{where}: no per-request record to add up")
            continue
        if not abs(told - summed) <= SUM_APART * summed:
            faults.append(
                f"{where}: results.json says {told:.1f} tokens/s, the client's lengths make {summed:.1f}"
            )
        if not 0 < duration <= room + SECOND:
            faults.append(f"{where}: a load of {duration:.1f} s in {room:.0f} s")
    return faults


def judged(vram, reference, faults, load, differs=()):
    """``vram`` of memory.record with what it may be believed for. ``reference``: the same of the server without the
    change, read before anything of the change ran; ``faults``: why the load was not served whole; ``load``: the tokens
    it holds at once; ``differs``: what the run of the reference was set up differently in, which makes it none.
    ``fits`` is True, False, or None where a number is not borne out, with why under "unproven"."""
    no, unproven = list(faults), []
    if differs:
        reference = None
        unproven.append(f"the server without the change was set up otherwise: {', '.join(differs)}")
    if vram.get("out_of_memory"):
        no.append("the server says it ran out of memory")
    peak, total = vram.get("peak_gb"), vram.get("total_gb")
    if peak is None or total is None:
        unproven.append("the cards' readings are not all there")
    elif peak > total + 0.01:
        no.append(f"a reading of {peak} GB on a card of {total} GB")
    needed = left = None
    said = ("kv_tokens", "gb_per_token", "steady_gb")
    if not reference or any(reference.get(name) is None for name in said):
        unproven.append("there is no reading of the server without the change")
    elif vram.get("kv_tokens") is None or vram.get("steady_gb") is None:
        unproven.append("the server with the change left no reading")
    else:
        each = reference["gb_per_token"]
        left, before = vram["kv_tokens"] * each, reference["kv_tokens"] * each
        # what the server without the change holds beside its pool is what one with it is taken to hold
        derived = before + vram["steady_gb"] - reference["steady_gb"]
        if left > before * (1 + MORE):
            unproven.append(
                f"it says its pool is {left:.2f} GB, more than the {before:.2f} GB without the change"
            )
        if abs(left - derived) > APART * before:
            unproven.append(f"it says its pool is {left:.2f} GB; the cards' readings leave {derived:.2f} GB")
        if load == float("inf"):
            unproven.append("the plan does not say what the load holds")
        else:
            needed = load * each
            if not left >= needed:
                no.append(f"a pool of {left:.2f} GB for a load of {needed:.2f} GB")
    fits = False if no else None if unproven else True
    return vram | {
        "fits": fits,
        "kv_left_gb": None if left is None else round(left, 2),
        "kv_needed_gb": None if needed is None else round(needed, 2),
        "why_not": no,
        "unproven": unproven,
        "from": SOURCES,
    }
