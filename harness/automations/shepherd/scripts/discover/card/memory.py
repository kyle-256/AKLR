"""What a server's memory was with a change and without it, and whether its KV pool still holds the load.

    python3 -I memory.py watch --tree AKLR --out samples.jsonl [--every 1.0]     # until it is killed

``watch`` runs beside `python3 -m workload measure` and writes the used VRAM of the job's GPUs, one line a look. What
was measured is then put together from those lines, the run's results.json and the engine's own words in each server's
log: ``record`` returns {"fits", "steady_gb", "peak_gb", "kv_left_gb", "kv_needed_gb"} of the version with the change,
the same of the one without it under "without", and how much the two differ under "more". Whatever could not be read
is None, and ``fits`` is then False.

The steady value is the median over the later half of each load, the peak the largest look between a server's start and
its end; both are per GPU, of the fullest one. These are what the engine says and the cards show; what of it is believed
of a server with a change in it is crosscheck.py's.
"""

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

POOL = re.compile(
    r"KV Cache is allocated\..*?#tokens: (\d+), K size: ([\d.]+) GB, V size: ([\d.]+) GB", re.MULTILINE
)
HELD = re.compile(r"max_total_num_tokens=(\d+).*?available_gpu_mem=([\d.]+) GB")
OUT_OF_MEMORY = re.compile(r"out of memory|OutOfMemoryError", re.IGNORECASE)


def watch(tree, out, every):
    sys.path.insert(0, str(Path(tree) / "benchmarks"))
    from utils.server import amd_smi, job_gpus

    mine = job_gpus()
    with open(out, "a") as lines:
        while True:
            used, total = {}, {}
            for gpu in amd_smi("metric", "--mem-usage"):
                if int(gpu["gpu"]) in mine:
                    used[gpu["gpu"]] = float(gpu["mem_usage"]["used_vram"]["value"])
                    total[gpu["gpu"]] = float(gpu["mem_usage"]["total_vram"]["value"])
            lines.write(json.dumps({"t": time.time(), "used_mb": used, "total_mb": total}) + "\n")
            lines.flush()
            time.sleep(every)


def looks(path):
    """``[(time, MB of the fullest GPU)]``; a line cut off by the end of the watch is left out."""
    found = []
    for line in Path(path).read_text().splitlines():
        try:
            said = json.loads(line)
            found.append((float(said["t"]), max(float(v) for v in said["used_mb"].values())))
        except (ValueError, KeyError, TypeError):
            continue
    return found


def total_gb(path):
    """What a card holds, the smallest the looks say, or None."""
    found = []
    for line in Path(path).read_text().splitlines():
        try:
            found += [float(v) for v in json.loads(line)["total_mb"].values()]
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return round(min(found) / 1024, 2) if found else None


def epoch(stamp):
    """The seconds of a results.json time, which is written in UTC with a Z."""
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def occupancy(samples, repetitions):
    """``{version: {"steady_gb", "peak_gb", "looks"}}`` over that version's repetitions."""
    seen = {}
    for one in repetitions:
        label = one["version"]
        peak, steady = seen.setdefault(label, ([], []))
        began, ended = epoch(one["started_at"]), epoch(one["finished_at"])
        peak += [mb for t, mb in samples if began <= t <= ended]
        for point in one.get("points") or []:
            took = point.get("elapsed_s")
            # a point that does not say how long it took gives no steady value: the repetition's end does not stand in
            if point.get("status") != "ok" or not point.get("started_at") or took is None:
                continue
            load = epoch(point["started_at"])
            # up to the load's own end, not the repetition's: its server is stopped in between, with the cards empty
            steady += [mb for t, mb in samples if load + took / 2 <= t <= min(ended, load + took)]
    return {
        label: {
            "steady_gb": round(statistics.median(steady) / 1024, 2) if steady else None,
            "peak_gb": round(max(peak) / 1024, 2) if peak else None,
            "looks": len(peak),
        }
        for label, (peak, steady) in seen.items()
    }


def engine_said(log):
    """What the engine's own lines of one server say: the largest KV pool, what it holds, and what was left."""
    pools = [(int(n), float(k) + float(v)) for n, k, v in POOL.findall(log)]
    tokens, gb = max(pools, key=lambda pool: pool[1]) if pools else (None, None)
    held = HELD.findall(log)
    return {
        "kv_tokens": int(held[-1][0]) if held else None,
        "free_gb": float(held[-1][1]) if held else None,
        "kv_gb": gb,
        "gb_per_token": gb / tokens if pools and tokens else None,
        "out_of_memory": bool(OUT_OF_MEMORY.search(log)),
    }


def pool_of(logs, load_tokens):
    """The KV pool of one version over its servers: the smallest any of them had, against what the load holds."""
    said = [engine_said(log) for log in logs]
    if not said or any(s["kv_tokens"] is None or s["gb_per_token"] is None for s in said):
        return {
            "kv_left_gb": None,
            "kv_needed_gb": None,
            "kv_tokens": None,
            "gb_per_token": None,
            "free_gb": None,
            "out_of_memory": any(s["out_of_memory"] for s in said),
        }
    least = min(said, key=lambda s: s["kv_tokens"])
    return {
        "kv_left_gb": round(least["kv_tokens"] * least["gb_per_token"], 2),
        "kv_needed_gb": round(load_tokens * least["gb_per_token"], 2),
        "kv_tokens": least["kv_tokens"],
        "gb_per_token": least["gb_per_token"],
        "free_gb": min(s["free_gb"] for s in said),
        "out_of_memory": any(s["out_of_memory"] for s in said),
    }


def record(samples, results, logs, load_tokens, without="A", with_it="B"):
    """``logs``: {version: the texts of its servers' logs}; ``load_tokens``: what the load holds at once, its
    concurrency times a request's input and output."""
    used = occupancy(samples, results.get("repetitions") or [])
    sides = {}
    for label in (without, with_it):
        side = used.get(label) or {"steady_gb": None, "peak_gb": None, "looks": 0}
        sides[label] = side | pool_of(logs.get(label) or [], load_tokens)
    a, b = sides[without], sides[with_it]
    known = all(b[name] is not None for name in ("steady_gb", "peak_gb", "kv_left_gb", "kv_needed_gb"))
    fits = known and not b["out_of_memory"] and b["kv_left_gb"] >= b["kv_needed_gb"]
    more = {
        name: round(b[name] - a[name], 2) if a[name] is not None and b[name] is not None else None
        for name in ("steady_gb", "peak_gb", "kv_left_gb", "free_gb")
    }
    return b | {"fits": fits, "without": a, "more": more}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("watch")
    one.add_argument("--tree", required=True, type=Path)
    one.add_argument("--out", required=True, type=Path)
    one.add_argument("--every", type=float, default=1.0)
    args = parser.parse_args(argv)
    watch(args.tree, args.out, args.every)


if __name__ == "__main__":
    main()
