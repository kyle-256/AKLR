# SPDX-License-Identifier: MIT
"""The captures of SGLang's breakable prefill graphs, made from what prefill_probe/ traced.

A breakable graph is many CUDA graphs with eager code between them, one launch each. A reader takes a replayed kernel's
stack and shapes from a capture whose launches are the replay's kernels, name for name, so each recorded graph becomes a
capture file of its own. Only the buckets the prefill window's steps replayed are kept. Every replay of those steps has
to be some file's launches; what is not is written down with the reason, and the profile fails.

Standard library only: it reads the traces, it starts nothing.
"""

from __future__ import annotations

import collections
import gzip
import json
import re
import shutil
from pathlib import Path

# the stage of a prefill window's step, and whose prefill graph it replays
ROLES = {"EXTEND": "target", "DRAFT": "draft"}
# the stages whose graphs the engine captures itself: a prefill window may hold their steps too
DECODES = {"DECODE", "VERIFY"}
STEP = re.compile(r"^step\[([A-Z_]+)(?:[^\]]*?\btoks=(\d+))?")
NOTHING_SAID = "the probe left no status: it was not loaded, or nothing imported what it wraps"
# the files made here
OURS = re.compile(r"PrefillCudaGraphRunner\d*_num_tokens_\d+(?:_chunks\d+)?_seg\d+_rank\d+\.json\.gz$")
CALLS = ("cuda_runtime", "cuda_driver")
SEGMENT = re.compile(r"_seg\d+(?=_rank)")
SPANS = ("python_function", "cpu_op", "user_annotation")


def recording_of(name: str) -> str:
    """The name of the probe's trace that the file ``name`` was made from; ``name`` itself where none made it."""
    return SEGMENT.sub("", name) if OURS.search(name) else name


def read(path: Path) -> dict:
    with gzip.open(path, "rb") as file:
        data = json.loads(file.read())
    return {"traceEvents": data} if isinstance(data, list) else data


def _thread(event: dict) -> tuple:
    return event.get("pid"), event.get("tid")


def _end(event: dict) -> float:
    return event["ts"] + event.get("dur", 0)


def _name(kernel: str) -> str:
    return kernel.removesuffix(".kd")


def _recordings(events: list[dict]) -> list[tuple[dict, dict]]:
    """The (begin, end) calls of each graph recording, in order."""
    marks = sorted(
        (
            e
            for e in events
            if e.get("cat") in CALLS
            and ("StreamBeginCapture" in e.get("name", "") or "StreamEndCapture" in e.get("name", ""))
        ),
        key=lambda e: e["ts"],
    )
    found, begun = [], None
    for mark in marks:
        if "StreamBeginCapture" in mark["name"]:
            if begun is not None:
                raise ValueError("a recording began inside another")
            begun = mark
        else:
            if begun is None or _thread(begun) != _thread(mark):
                raise ValueError("a recording ended that had not begun")
            found.append((begun, mark))
            begun = None
    if begun is not None:
        raise ValueError("a recording never ended")
    return found


def split(data: dict) -> list[tuple[list[str], dict]]:
    """Per recorded graph of one bucket's trace, in order: the kernels it launched and a trace of them alone -- the
    launch calls, what was open around them on their thread and the shape records written inside the recording."""
    events = data["traceEvents"]
    header = {key: value for key, value in data.items() if key != "traceEvents"}
    metadata = [e for e in events if e.get("ph") == "M"]
    spans, launches, others = collections.defaultdict(list), collections.defaultdict(list), {}
    op_of = {}  # per process one op: a capture's reader tells the process that wrote it by an op's pid
    for e in events:
        cat, args = e.get("cat"), e.get("args") or {}
        if cat in SPANS and e.get("ph") == "X":
            spans[_thread(e)].append(e)
            if cat == "cpu_op" and not e.get("name", "").startswith("kernel_shapes::"):
                op_of.setdefault(e.get("pid"), e)
            if cat == "cpu_op" and "External id" in args:
                others[args["External id"]] = e
        elif cat in CALLS and args.get("kernel"):
            launches[_thread(e)].append(e)
    for found in (*spans.values(), *launches.values()):
        found.sort(key=lambda e: e["ts"])
    # recordings follow one another, so each thread's spans are walked once
    waiting, open_spans = collections.defaultdict(int), collections.defaultdict(list)
    out = []
    for begin, end in _recordings(events):
        thread, low, high = _thread(begin), begin["ts"], _end(end)
        found, at = spans[thread], waiting[thread]
        while at < len(found) and found[at]["ts"] <= high:
            open_spans[thread].append(found[at])
            at += 1
        waiting[thread] = at
        open_spans[thread] = [e for e in open_spans[thread] if _end(e) >= low]
        inside = [e for e in launches[thread] if low <= e["ts"] <= high]
        around = [
            e
            for e in open_spans[thread]
            if e["ts"] >= low or not e.get("name", "").startswith("kernel_shapes::")
        ]
        # the op a launch names may be on another thread
        named = [others.get((e.get("args") or {}).get("External id")) for e in inside]
        away = [e for e in named if e is not None and _thread(e) != thread]
        kept = [*metadata, begin, *inside, end, *around, *away]
        if not any(e.get("cat") == "cpu_op" for e in kept) and begin.get("pid") in op_of:
            # open around no launch here, it gives none of them a shape
            kept.append(op_of[begin.get("pid")])
        out.append(([_name(e["args"]["kernel"]) for e in inside], {**header, "traceEvents": kept}))
    return out


def captured_names(data: dict) -> list[str]:
    """The kernels a capture file holds: those launched that never ran."""
    events = data["traceEvents"]
    ran = {(e.get("args") or {}).get("correlation") for e in events if e.get("cat") == "kernel"}
    calls = sorted(
        (
            e
            for e in events
            if e.get("cat") in CALLS
            and (e.get("args") or {}).get("kernel")
            and e["args"].get("correlation") not in ran
        ),
        key=lambda e: e["ts"],
    )
    return [_name(e["args"]["kernel"]) for e in calls]


def replays(data: dict) -> tuple[list[dict], list[tuple[str, ...] | None]]:
    """The prefill steps of a window's trace that launch graphs, and per launch the kernels it replayed: None where
    they ran on several streams, which no capture can be matched to. With them, the kernels of each graph replayed in
    no step: the draft's graphs replay under other annotations than a step's."""
    steps, launched, kernels = [], [], collections.defaultdict(list)
    for e in data["traceEvents"]:
        cat = e.get("cat")
        if cat == "kernel":
            kernels[(e.get("args") or {}).get("correlation")].append(e)
        elif cat in CALLS and "GraphLaunch" in e.get("name", ""):
            launched.append(e)
        elif cat == "user_annotation" and e.get("ph") == "X" and (step := STEP.match(e.get("name", ""))):
            if step[1] in ROLES or step[1] in DECODES:
                toks = None if step[2] is None else int(step[2])
                steps.append((e["ts"], _end(e), step[1], toks, _thread(e)))
    steps.sort(key=lambda s: s[0])
    out = [{"stage": s[2], "toks": s[3], "launches": []} for s in steps]
    outside = []
    for call in sorted(launched, key=lambda e: e["ts"]):
        ran = sorted(kernels.get((call.get("args") or {}).get("correlation"), []), key=lambda k: k["ts"])
        ran = [k for k in ran if not k["name"].startswith("__amd_")]
        streams = {(k.get("args") or {}).get("stream") for k in ran}
        for at, (low, high, _, _, thread) in enumerate(steps):
            if thread == _thread(call) and low <= call["ts"] < high:
                out[at]["launches"].append(None if len(streams) > 1 else [_name(k["name"]) for k in ran])
                break
        else:
            if ran:
                outside.append(None if len(streams) > 1 else tuple(_name(k["name"]) for k in ran))
    return [step for step in out if step["launches"] and step["stage"] in ROLES], outside


def _segment_name(raw: str, at: int) -> str:
    stem, rank = raw.removesuffix(".json.gz").rsplit("_rank", 1)
    return f"{stem}_seg{at:03d}_rank{rank}.json.gz"


class _Rank:
    """One rank's buckets: what the engine captures, what was traced, and the files made of those its steps
    replayed."""

    def __init__(self, rank: int, said: list[dict], raw: Path, out: Path, problems: list[str]):
        self.rank, self.raw, self.out, self.problems = rank, raw, out, problems
        self.sizes, self.captures = collections.defaultdict(set), collections.defaultdict(list)
        for process in said:
            for role, sizes in process.get("buckets", {}).items():
                self.sizes[role].update(sizes)
            for one in process.get("captures", []):
                if one["rank"] == rank:
                    self.captures[one["role"], one["size"]].append({**one, "pid": process["pid"]})
        self.buckets: dict[tuple[str, int], dict] = {}

    def bucket(self, role: str, toks: int) -> dict | None:
        """The files of the bucket a step of ``toks`` tokens replays: as SGLang pads, the smallest it captures that
        holds them."""
        size = min((size for size in self.sizes[role] if size >= toks), default=None)
        where = f"rank {self.rank}: the {role} bucket"
        if size is None:
            why = (
                "it is larger than the engine's largest"
                if self.sizes[role]
                else "the engine's sizes are not known"
            )
            self._once(f"{where} of a step of {toks} tokens cannot be told: {why}")
            return None
        if (role, size) not in self.buckets:
            self.buckets[role, size] = self._make(role, size, f"{where} {size}")
        return self.buckets[role, size]

    def _once(self, text: str) -> None:
        if text not in self.problems:
            self.problems.append(text)

    def _make(self, role: str, size: int, where: str) -> dict:
        made = {"role": role, "size": size, "segments": [], "empty": 0, "files": [], "names": set()}
        found = self.captures[role, size]
        if not found:
            self._once(f"{where} has no trace of its recording")
        kinds = collections.Counter((one["runner"], one["chunks"]) for one in found)
        if repeated := [kind for kind, times in kinds.items() if times > 1]:
            # a recapture overwrites its file; two processes of one rank would too, and only one would be left
            if len({one["pid"] for one in found}) > 1:
                self._once(f"{where} was recorded by several processes of this rank: {repeated}")
        for one in {one["file"]: one for one in found}.values():
            try:
                graphs = split(read(self.raw / one["file"]))
            except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
                self._once(f"{where}: {one['file']} cannot be split: {type(error).__name__}: {error}")
                continue
            if len(graphs) != one["segments"]:
                self._once(
                    f"{where}: {one['segments']} graphs were recorded and {one['file']} holds {len(graphs)} recordings"
                )
                continue
            made["segments"].append(len(graphs))
            for at, (names, trace) in enumerate(graphs):
                if not names:
                    made["empty"] += 1
                    continue
                file = self.out / _segment_name(one["file"], at)
                self.out.mkdir(parents=True, exist_ok=True)
                with gzip.open(file, "wt", compresslevel=6) as written:
                    json.dump(trace, written)
                made["files"].append(file.name)
                made["names"].add(tuple(names))
        return made


def _said(raw: Path, problems: list[str]) -> list[dict]:
    said = []
    for file in sorted(raw.glob("status_*.json")):
        try:
            said.append(json.loads(file.read_text()))
        except (OSError, ValueError) as error:
            problems.append(f"{file.name} cannot be read: {type(error).__name__}")
    return said


def _engines_own(out: Path) -> set[tuple[str, ...]]:
    """The launches of the prefill captures the engine wrote itself (its other graph backends may)."""
    found = set()
    for file in out.glob("*.json.gz"):
        named = "prefill" in file.name.lower() or "piecewise" in file.name.lower()
        if named and not OURS.search(file.name):
            found.add(tuple(captured_names(read(file))))
    return found


def _unaccounted(out: Path, outside: list[tuple[str, ...] | None]) -> int:
    """How many of the replays in no step are the kernels of no capture the engine wrote. Those made here do not count:
    they would account for a prefill graph whose step was not told."""
    left = collections.Counter(outside)
    # the smallest first: the draft's captures, which most of these replays are of, are small beside the decode's
    for file in sorted(out.glob("*.json.gz"), key=lambda f: f.stat().st_size):
        if not any(kernels is not None for kernels in left):
            break
        if not OURS.search(file.name):
            left.pop(tuple(captured_names(read(file))), None)
    return sum(left.values())


def make(raw: Path, windows: dict[int, Path], out: Path) -> dict:
    """Write to ``out`` the captures of the prefill graphs that ``windows`` (rank to prefill window trace) replayed,
    from the probe's directory ``raw``. Returns the manifest's record; its ``problems`` are why a replay of a prefill
    step is left without a capture. ``raw`` is removed, but for the traces of replayed buckets where there are
    problems."""
    problems: list[str] = []
    said = _said(raw, problems)
    record = {
        "status": "not needed",
        "problems": problems,
        "processes": [
            {
                "pid": process.get("pid"),
                "patched": process.get("patched", []),
                "problems": process.get("problems", []),
                "skipped": process.get("skipped", []),
                "traced": len(process.get("captures", [])),
                "spent_s": process.get("spent_s"),
                "budget_s": process.get("budget_s"),
            }
            for process in said
        ],
        "ranks": {},
    }
    keep: set[str] = set()
    for rank, trace in sorted(windows.items()):
        steps, outside = replays(read(trace))
        unknown = _unaccounted(out, outside)
        if unknown:
            problems.append(
                f"rank {rank}: {unknown} graph replays of the prefill window are in no step and match no capture the "
                "engine wrote"
            )
        elif not any(launch is None or launch for step in steps for launch in step["launches"]):
            continue
        record["status"] = "captured"
        if not said and NOTHING_SAID not in problems:
            problems.append(NOTHING_SAID)
        held = _Rank(rank, said, raw, out, problems)
        without = collections.Counter()
        chosen = []
        for step in steps:
            role = ROLES[step["stage"]]
            if step["toks"] is None:
                problems.append(f"rank {rank}: a {step['stage']} step does not say its tokens")
                continue
            bucket = held.bucket(role, step["toks"])
            chosen.append((step, bucket))
        engine = _engines_own(out)
        for step, bucket in chosen:
            known = engine | (bucket["names"] if bucket else set())
            for launch in step["launches"]:
                if launch is None:
                    without[step["stage"], "ran on several streams"] += 1
                elif launch and tuple(launch) not in known:
                    without[step["stage"], f"{len(launch)} kernels"] += 1
        problems += [
            f"rank {rank}: {times} graph replays of {stage} steps ({what}) have no capture"
            for (stage, what), times in sorted(without.items())
        ]
        stages = collections.defaultdict(lambda: collections.defaultdict(set))
        for step, _ in chosen:
            stage = stages[step["stage"]]
            stage["toks"].add(step["toks"])
            stage["graphs_per_step"].add(len(step["launches"]))
            stage["with_kernels_per_step"].add(sum(launch != [] for launch in step["launches"]))
        record["ranks"][str(rank)] = {
            "steps": {
                name: {
                    "count": sum(step["stage"] == name for step, _ in chosen),
                    **{key: sorted(values) for key, values in said_of.items()},
                }
                for name, said_of in sorted(stages.items())
            },
            "buckets": [
                {key: value for key, value in bucket.items() if key != "names"}
                for _, bucket in sorted(held.buckets.items())
            ],
        }
        keep |= {one["file"] for role, size in held.buckets for one in held.captures[role, size]}
    if problems and record["status"] == "captured":
        record["status"] = "failed"
        problems += [
            f"the probe of pid {one['pid']} said: {line}"
            for one in record["processes"]
            for line in one["problems"]
        ]
        for file in raw.glob("*.json.gz") if raw.is_dir() else []:
            if file.name not in keep:
                file.unlink()
    else:
        shutil.rmtree(raw, ignore_errors=True)
    return record
