# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a profile does with the graph captures whose stacks were refused (stack_probe/).

A capture that cannot be given its stacks is moved beside the others' folder, so that no reader takes it, and with it
every other rank's capture of the same graph: the trace checks hold each graph to one capture of every process. That
costs the profile nothing while no window needs the graph. The profile fails when a window replays one that was moved,
when no capture of a kind of graph is left, or when the refused are too many to be chance.

Standard library only: it reads traces and moves files.
"""

from __future__ import annotations

import collections
import gzip
import json
import re
from pathlib import Path

from workload.prefill_graphs import recording_of

FOLDER = "capture_stacks_refused"  # beside graph_capture_profile/
# More refused captures than this of one process, or than this share of one kind of graph, are not chance.
MOST_OF_A_PROCESS = 3
MOST_OF_A_KIND = 0.1
# Taken off a capture's file name, this says which graph it is of: the trace checks group captures the same way.
OF_RANK = re.compile(r"_rank\d+(?=\.)")
# <kind>_<batch>_rank<n>.json[.gz]: DecodeCudaGraphRunner_bs_128_rank0.json.gz
NAME = re.compile(
    r"^(?P<kind>.+?)_(?P<batch>(?:bs|num_tokens)_\d+(?:_chunks\d+)?)(?:_seg\d+)?_rank(?P<rank>\d+)\.json"
)
_CALLS = ("cuda_runtime", "cuda_driver")


def _events(path: Path) -> list[dict]:
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as file:
        data = json.loads(file.read())
    return data if isinstance(data, list) else data["traceEvents"]


def _kernel(name: str) -> str:
    return name.removesuffix(".kd")


def captured_names(path: Path) -> tuple[str, ...]:
    """The kernels a capture holds, in order: those launched that never ran."""
    events = _events(path)
    ran = {(e.get("args") or {}).get("correlation") for e in events if e.get("cat") == "kernel"}
    calls = sorted(
        (
            e
            for e in events
            if e.get("cat") in _CALLS
            and (e.get("args") or {}).get("kernel")
            and e["args"].get("correlation") not in ran
        ),
        key=lambda e: e["ts"],
    )
    return tuple(_kernel(e["args"]["kernel"]) for e in calls)


def replayed_names(path: Path) -> set[tuple[str, ...]]:
    """The kernels of each graph a window's trace replays, in order. A graph that ran on several streams is left out:
    no capture can be matched to it."""
    events = _events(path)
    kernels = collections.defaultdict(list)
    for e in events:
        if e.get("cat") == "kernel" and not e["name"].startswith("__amd_"):
            kernels[(e.get("args") or {}).get("correlation")].append(e)
    out = set()
    for e in events:
        if e.get("cat") in _CALLS and "GraphLaunch" in e.get("name", ""):
            ran = sorted(kernels.get((e.get("args") or {}).get("correlation"), []), key=lambda k: k["ts"])
            if ran and len({(k.get("args") or {}).get("stream") for k in ran}) == 1:
                out.add(tuple(_kernel(k["name"]) for k in ran))
    return out


def _of(name: str) -> tuple[str, str, int | None]:
    """(kind of graph, batch, rank) of a capture's file name."""
    if found := NAME.match(name):
        return found["kind"], found["batch"], int(found["rank"])
    rank = re.search(r"_rank(\d+)\.json", name)
    return re.sub(r"_rank\d+\.json.*$", "", name), "", None if rank is None else int(rank[1])


def set_aside(
    captures: list[Path], facts: dict[str, dict], windows: dict[tuple[str, int], Path | None]
) -> tuple[list[dict], list[str]]:
    """Where ``facts`` (by file name, stacks_account's) say that one of ``captures`` has no stacks, move it into FOLDER
    with every other rank's capture of the same graph, and say (what was moved, why the profile fails for it). Of what
    was moved, ``refused`` says which were refused themselves. ``windows``: (phase, rank) to that window's trace."""
    refused = {file.name for file in captures if facts.get(file.name, {}).get("by") == "none"}
    if not refused:
        return [], []
    of_ranks = collections.defaultdict(list)  # graph: the ranks whose capture of it was refused
    for name in sorted(refused):
        of_ranks[OF_RANK.sub("", name)].append(_of(name)[2])
    records, moved = [], {}
    for file in captures:
        ranks = of_ranks.get(OF_RANK.sub("", file.name))
        if ranks is None:
            continue
        folder = file.parent.parent / FOLDER
        folder.mkdir(exist_ok=True)
        moved[file.name] = file.rename(folder / file.name)
        kind, batch, rank = _of(file.name)
        itself = file.name in refused
        records.append(
            {
                "file": file.name,
                "graph": kind,
                "batch": batch,
                "rank": rank,
                "refused": itself,
                "why": facts[file.name].get("why")
                if itself
                else f"moved with rank {', '.join(map(str, ranks))}'s capture of the same graph, which was refused",
            }
        )
    # only what was refused says how likely a refusal is: what went along with it does not count, and the files made of
    # one recording of a prefill graph count once
    itself = list({recording_of(one["file"]): one for one in records if one["refused"]}.values())
    problems = []
    for rank, times in sorted(collections.Counter(one["rank"] for one in itself).items(), key=str):
        if times > MOST_OF_A_PROCESS:
            first = next(one for one in itself if one["rank"] == rank)
            problems.append(
                f"{times} graph captures of rank {rank} have no Python stacks, more than {MOST_OF_A_PROCESS}: "
                f"{first['file']}: {first['why']}"
            )
    total = collections.Counter(_of(name)[0] for name in {recording_of(file.name) for file in captures})
    for kind, times in sorted(collections.Counter(one["graph"] for one in itself).items()):
        if times > MOST_OF_A_KIND * total[kind]:
            first = next(one for one in itself if one["graph"] == kind)
            problems.append(
                f"{times} of the {total[kind]} captures of {kind} have no Python stacks, more than "
                f"{MOST_OF_A_KIND:.0%}: {first['file']}: {first['why']}"
            )
    left = {_of(file.name)[0] for file in captures if file.name not in moved}
    for kind in sorted({one["graph"] for one in records} - left):
        problems.append(f"no capture of {kind} is left once the graphs with a refused capture are moved")
    # No window may replay what was moved, by the whole run of its kernels' names. Every rank's copy is looked for, as
    # their names need not be equal. A kept capture with equal names does not serve: a reader takes a capture by its
    # batch, so it is another graph's shapes that it would read there.
    try:
        lacking = {}
        for one in sorted(records, key=lambda one: one["refused"]):  # a refused one is the better to name
            if names := captured_names(moved[one["file"]]):
                lacking[names] = one["file"]
            else:
                problems.append(
                    f"whether a window replays {one['file']} cannot be told: it holds no launch that did not run"
                )
        for (phase, rank), trace in sorted(windows.items()):
            if trace is None or not lacking:
                continue
            problems += [
                f"the {phase} window of rank {rank} replays the graph of {lacking[names]}, which was moved for want "
                "of Python stacks"
                for names in sorted(replayed_names(trace) & set(lacking))
            ]
    except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
        problems.append(
            f"whether a window replays a capture without stacks cannot be told: {type(error).__name__}: {error}"
        )
    return records, problems
