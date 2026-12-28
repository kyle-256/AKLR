# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The kernels that were launched, from a profile: what a sample launched at a call site, and what one call of a
contract's Baseline launches.

    launches.py TRACE... --at NAME_PART [--before N] [--after M] --contract ID --axes JSON --out SITE.json

Where the sample names no operator for some launches of a call site, discover/patch/baseline_check.py cannot say
whether a contract's Baseline runs what the sample ran. The launches can: ``measure.py`` takes this file and, on the
card, asks for the same kernels with the same names, grids and blocks, as many and in the same order.

TRACE are profiler traces of the sample (.json or .json.gz). Around every launch whose kernel name holds NAME_PART, the N
launches before it, itself and the M after it are one occurrence of the call site. Every occurrence in every trace has
to be the same, or nothing is written: the window then is not the call site's own.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

FIELDS = ("name", "grid", "block")


def of_events(events):
    """[{name, grid, block}] of the kernel launches among a trace's events, in the order they were made."""
    found = [e for e in events if e.get("cat") == "cuda_runtime" and "kernel" in e.get("args", {})]
    found.sort(key=lambda e: (e["ts"], e["args"].get("correlation", 0)))
    return [
        {"name": e["args"]["kernel"], "grid": list(e["args"]["grid"]), "block": list(e["args"]["block"])}
        for e in found
    ]


def captured(events):
    """The launches that one graph capture recorded: those between its begin and its end. A profile holds others too,
    such as the fills ``torch.cuda.graph`` makes before it begins to capture. ValueError where the profile does not
    hold exactly one capture."""
    runtime = [e for e in events if e.get("cat") == "cuda_runtime"]
    runtime.sort(key=lambda e: (e["ts"], e.get("args", {}).get("correlation", 0)))
    begins = [i for i, e in enumerate(runtime) if e["name"] == "hipStreamBeginCapture"]
    ends = [i for i, e in enumerate(runtime) if e["name"] == "hipStreamEndCapture"]
    if len(begins) != 1 or len(ends) != 1 or ends[0] < begins[0]:
        raise ValueError(f"{len(begins)} capture begins and {len(ends)} ends: not one capture")
    return of_events(runtime[begins[0] + 1 : ends[0]])


def match(site, launched):
    """(same, why): whether ``launched`` are the call site's launches, one by one."""
    if not site:
        return False, "the call site's launches are not given"
    if len(launched) != len(site):
        return False, f"{len(launched)} launches here, {len(site)} in the sample"
    for at, (wanted, got) in enumerate(zip(site, launched, strict=True), 1):
        for field in FIELDS:
            if wanted[field] != got[field]:
                return False, f"launch {at}: {field} {got[field]!r}, the sample's {wanted[field]!r}"
    return True, "every launch is the same in name, grid, block and order"


def recorded(call, path):
    """The launches a graph capture of ``call`` records, on the current card; the profile is kept at ``path``."""
    import torch

    for _ in range(3):  # outside the profiler: what compiles or tunes itself on a first call has done so
        call()
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            held = call()
    profile.export_chrome_trace(str(path))
    del held
    return captured(json.loads(Path(path).read_text())["traceEvents"])


def site_of(traces, at, before, after):
    """The one window of launches around every launch of ``traces`` whose name holds ``at``; ValueError where there
    is none, where one is cut off or where two differ."""
    window = None
    for path in traces:
        opened = gzip.open if str(path).endswith(".gz") else open
        with opened(path, "rt") as handle:
            run = of_events(json.load(handle)["traceEvents"])
        for i, launch in enumerate(run):
            if at not in launch["name"]:
                continue
            if i < before or i + after >= len(run):
                raise ValueError(f"{path}: the window of launch {i} is cut off")
            here = run[i - before : i + after + 1]
            if window is not None and here != window:
                raise ValueError(f"{path}: the window of launch {i} differs from an earlier one")
            window = here
    if window is None:
        raise ValueError(f"no launch of the traces has {at!r} in its name")
    return window


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("traces", nargs="+")
    parser.add_argument("--at", required=True)
    parser.add_argument("--before", type=int, default=0)
    parser.add_argument("--after", type=int, default=0)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--axes", required=True, help='the sizes of the call, such as {"n_tokens": 64}')
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.before < 0 or args.after < 0:
        parser.error("--before and --after cannot be negative")
    try:
        window = site_of(args.traces, args.at, args.before, args.after)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    site = {
        "contract": args.contract,
        "axes": json.loads(args.axes),
        "launches": window,
        "read_from": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in args.traces},
    }
    Path(args.out).write_text(json.dumps(site, indent=1) + "\n")
    for one in window:
        print(one["grid"], one["block"], one["name"][:100])


if __name__ == "__main__":
    main()
