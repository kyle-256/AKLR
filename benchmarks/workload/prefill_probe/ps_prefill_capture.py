# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Traces the capture of SGLang's breakable prefill CUDA graphs (README.md): one profiler around the recording of each
bucket's graph, its warm-ups left out. SGLang's files are not changed: its two classes are wrapped as their modules are
imported. Nothing here raises into the server; what goes wrong is written to status_<pid>.json beside the traces, and
workload/prefill_graphs.py reads both after the run."""

from __future__ import annotations

import functools
import gzip
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

RUNNER = "sglang.srt.model_executor.runner.prefill_cuda_graph_runner"
BREAKABLE = "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph"
# The profiler's time for one model's buckets in one process. The engine captures the largest first; a bucket past the
# time is captured by it as ever, without a trace. The target and the draft model have their own.
BUDGET_S = 120.0

_current = threading.local()
_lock = threading.Lock()


class Probe:
    def __init__(self, out: str, budget: float):
        self.out = Path(out)
        self.said = {
            "pid": os.getpid(),
            "budget_s": budget,
            "spent_s": {},  # by role, each held to budget_s
            "patched": [],
            "problems": [],
            "buckets": {},  # by role, the sizes the engine's runners capture: a step replays the smallest that holds it
            "captures": [],
            "skipped": [],
        }
        self.runners: list[tuple[str, int]] = []  # (role, id of the runner object), in the order first seen
        self.primed = False

    def write(self) -> None:
        with _lock:
            try:
                self.out.mkdir(parents=True, exist_ok=True)
                partial = self.out / f".status_{os.getpid()}.tmp"
                partial.write_text(json.dumps(self.said, indent=1))
                partial.replace(self.out / f"status_{os.getpid()}.json")
            except OSError as error:
                _say(f"status not written: {error}")

    def problem(self, text: str) -> None:
        _say(text)
        self.said["problems"].append(text)
        self.write()

    def role_of(self, runner) -> tuple[str, int]:
        """(target or draft, which of that role's runners in this process)."""
        role = "draft" if runner.model_runner.is_draft_worker else "target"
        if (role, id(runner)) not in self.runners:
            self.runners.append((role, id(runner)))
        return role, [held for held in self.runners if held[0] == role].index((role, id(runner)))


def _say(text: str) -> None:
    print(f"prefill graph capture probe: {text}", file=sys.stderr, flush=True)


def _tag(probe: Probe, runner, size: int, chunks: int) -> dict:
    from sglang.srt.runtime_context import get_parallel

    role, index = probe.role_of(runner)
    probe.said["buckets"][role] = sorted(
        {*probe.said["buckets"].get(role, ()), *map(int, runner.capture_num_tokens)}
    )
    return {
        "role": role,
        "runner": index,
        "size": int(size),
        "chunks": int(chunks),
        "rank": int(get_parallel().tp_rank),
        "recorded": False,
    }


def trace_name(tag: dict) -> str:
    name = ("Draft" if tag["role"] == "draft" else "") + "PrefillCudaGraphRunner"
    name += str(tag["runner"] + 1) if tag["runner"] else ""
    name += f"_num_tokens_{tag['size']}"
    name += f"_chunks{tag['chunks']}" if tag["chunks"] else ""
    return f"{name}_rank{tag['rank']}.json.gz"


def _start_profiler(probe: Probe):
    """A running profiler for the graph about to be recorded, or None with the reason written down."""
    tag = getattr(_current, "tag", None)
    if tag is None:
        return None
    tag["recorded"] = True
    key = {name: tag[name] for name in ("role", "runner", "size", "chunks", "rank")}
    if probe.said["spent_s"].get(tag["role"], 0.0) >= probe.said["budget_s"]:
        reason = f"the {probe.said['budget_s']:.0f} s of the {tag['role']} model's buckets were spent"
        probe.said["skipped"].append({**key, "reason": reason})
        probe.write()
        return None
    began = time.monotonic()
    try:
        from torch.profiler import ProfilerActivity, profile

        def made():
            activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
            return profile(activities=activities, with_stack=True, record_shapes=True)

        if not probe.primed:
            # the profiler initialises on its first start in a process: not on the first bucket, the largest one
            first = made()
            first.start()
            first.stop()
            probe.primed = True
        profiler = made()
        profiler.start()
    except Exception as error:  # noqa: BLE001
        probe.problem(f"no profiler for {key}: {type(error).__name__}: {error}")
        return None
    return profiler, key, began


def _finish(probe: Probe, started, segments: int | None) -> None:
    """Stop and export; ``segments``: how many graphs were recorded, None when the recording failed."""
    profiler, key, began = started
    try:
        profiler.stop()
        if segments is None:
            probe.problem(f"the recording of {key} failed: no trace of it is kept")
        else:
            file = probe.out / trace_name(key)
            probe.out.mkdir(parents=True, exist_ok=True)
            _export(profiler, file)
            probe.said["captures"].append(
                {
                    **key,
                    "file": file.name,
                    "segments": segments,
                    "seconds": round(time.monotonic() - began, 3),
                }
            )
    except Exception as error:  # noqa: BLE001
        probe.problem(f"no trace of {key}: {type(error).__name__}: {error}")
    spent = probe.said["spent_s"]
    spent[key["role"]] = spent.get(key["role"], 0.0) + time.monotonic() - began
    probe.write()


def _export(profiler, file: Path) -> None:
    """``file`` (.json.gz), packed lightly: torch's own .gz export packs at the slowest level, which takes several
    seconds a bucket, and the profiler has a budget of time."""
    plain = file.with_suffix("")
    profiler.export_chrome_trace(str(plain))
    try:
        with plain.open("rb") as written, gzip.open(file, "wb", compresslevel=1) as packed:
            shutil.copyfileobj(written, packed, 1 << 20)
    finally:
        plain.unlink()


def patch_runner(probe: Probe, module) -> None:
    cls = getattr(module, "PrefillCudaGraphRunner", None)
    original = getattr(cls, "capture_one_shape", None)
    if original is None:
        probe.problem(f"{module.__name__} has no PrefillCudaGraphRunner.capture_one_shape")
        return

    @functools.wraps(original)
    def capture_one_shape(self, size, *args, **kwargs):
        try:
            tag = _tag(probe, self, size, kwargs.get("prefix_num_chunks", 0))
        except Exception as error:  # noqa: BLE001
            probe.problem(f"the bucket {size} cannot be told: {type(error).__name__}: {error}")
            tag = None
        probe.write()
        _current.tag = tag
        try:
            result = original(self, size, *args, **kwargs)
        finally:
            _current.tag = None
        if tag is not None and not tag["recorded"]:
            probe.problem(
                f"the {tag['role']} bucket {tag['size']} recorded no breakable graph (another prefill graph backend?)"
            )
        return result

    cls.capture_one_shape = capture_one_shape
    probe.said["patched"].append("PrefillCudaGraphRunner.capture_one_shape")
    probe.write()


def patch_breakable(probe: Probe, module) -> None:
    cls = getattr(module, "BreakableCUDAGraphCapture", None)
    enter, leave = getattr(cls, "__enter__", None), getattr(cls, "__exit__", None)
    if enter is None or leave is None:
        probe.problem(f"{module.__name__} has no BreakableCUDAGraphCapture context")
        return

    @functools.wraps(enter)
    def entered(self):
        started = _start_profiler(probe)
        try:
            result = enter(self)
        except BaseException:
            if started:
                _finish(probe, started, None)
            raise
        self._ps_started = started
        return result

    @functools.wraps(leave)
    def left(self, *args):
        whole = False
        try:
            result = leave(self, *args)
            whole = not args or args[0] is None
            return result
        finally:
            started, self._ps_started = getattr(self, "_ps_started", None), None
            if started:
                segments = len(getattr(self.cuda_graph, "_segments", ())) if whole else None
                _finish(probe, started, segments)

    cls.__enter__, cls.__exit__ = entered, left
    probe.said["patched"].append("BreakableCUDAGraphCapture")
    probe.write()


PATCHES = {RUNNER: patch_runner, BREAKABLE: patch_breakable}


def _patch(probe: Probe, module) -> None:
    try:
        PATCHES[module.__name__](probe, module)
    except Exception as error:  # noqa: BLE001
        probe.problem(f"{module.__name__} not patched: {type(error).__name__}: {error}")


class Finder:
    """Patches each of the two modules once it has run; where it is and how it loads stay the other finders' own."""

    def __init__(self, probe: Probe):
        self.probe = probe

    def find_spec(self, name, path=None, target=None):
        if name not in PATCHES:
            return None
        for finder in sys.meta_path:
            find = getattr(finder, "find_spec", None)
            if finder is self or find is None:
                continue
            if spec := find(name, path, target):
                break
        else:
            return None
        run = getattr(spec.loader, "exec_module", None)
        if run is None:
            self.probe.problem(f"{name} is loaded by {type(spec.loader).__name__}, which cannot be followed")
            return spec

        def exec_module(module):
            run(module)
            _patch(self.probe, module)

        spec.loader.exec_module = exec_module
        return spec


def start(out: str, budget: float | None = None) -> Probe:
    budget = float(os.environ.get("PS_PREFILL_CAPTURE_BUDGET_S") or BUDGET_S) if budget is None else budget
    probe = Probe(out, budget)
    for name in PATCHES:
        if name in sys.modules:
            _patch(probe, sys.modules[name])
    sys.meta_path.insert(0, Finder(probe))
    return probe
