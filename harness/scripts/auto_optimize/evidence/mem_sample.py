#!/usr/bin/env python3
"""Peak VRAM of each card while a server runs: a process of its own that only reads sysfs (no GPU runtime, nothing
in the server process).

    python3 mem_sample.py --out memory.json [--cards 0,1] [--interval 3]      # until SIGTERM / SIGINT

`--cards` are HIP device indices of this machine or container (the KFD GPU nodes, in order, whose render node is
here); without it every such card. The file is rewritten after every reading, so a kill loses one interval at most.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path


def cards(sysfs: Path, dev: Path) -> list[int]:
    """Render minors of the GPUs, in the order the runtime numbers them."""
    found = []
    nodes = sysfs / "class/kfd/kfd/topology/nodes"
    for node in sorted(nodes.iterdir(), key=lambda p: int(p.name)):
        try:
            properties = dict(
                line.split(maxsplit=1) for line in (node / "properties").read_text().splitlines()
            )
        except OSError:  # a card this container may not see
            continue
        minor = int(properties.get("drm_render_minor", 0))
        if int(properties.get("simd_count", 0)) and minor and (dev / f"dri/renderD{minor}").exists():
            found.append(minor)
    return found


def used_mib(sysfs: Path, minor: int) -> float:
    return int((sysfs / f"class/drm/renderD{minor}/device/mem_info_vram_used").read_text()) / (1 << 20)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--cards", help="HIP device indices, comma-separated; default: all")
    parser.add_argument("--interval", type=float, default=3.0)
    parser.add_argument("--count", type=int, help="stop after this many readings")
    parser.add_argument("--sysfs", default="/sys", type=Path)
    parser.add_argument("--dev", default="/dev", type=Path)
    args = parser.parse_args(argv)
    every = cards(args.sysfs, args.dev)
    wanted = [int(c) for c in args.cards.split(",")] if args.cards else list(range(len(every)))
    if not wanted or max(wanted) >= len(every):
        raise SystemExit(f"cards {wanted}: {len(every)} GPUs here")
    stop = []
    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, lambda *_: stop.append(True))
    doc = {
        "format": "mem-samples/1",
        "job": Path(args.out).absolute().parent.name,
        "interval_s": args.interval,
        "started": time.time(),
        "cards": {
            str(c): {"render_minor": every[c], "samples": 0, "first_mib": None, "peak_mib": 0.0}
            for c in wanted
        },
    }
    out, readings = Path(args.out), 0
    while not stop and (args.count is None or readings < args.count):
        for c in wanted:
            state = doc["cards"][str(c)]
            try:
                now = round(used_mib(args.sysfs, every[c]), 1)
            except (OSError, ValueError) as error:
                state["error"] = f"{type(error).__name__}: {error}"
                continue
            state["samples"] += 1
            state["first_mib"] = now if state["first_mib"] is None else state["first_mib"]
            state["peak_mib"] = max(state["peak_mib"], now)
        readings += 1
        doc["ended"] = time.time()
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc))
        os.replace(tmp, out)
        if args.count is None or readings < args.count:
            time.sleep(args.interval)  # a signal ends the sleep early only by raising; one interval at most
    print(f"{readings} readings -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
