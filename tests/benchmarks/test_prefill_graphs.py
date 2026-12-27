# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The captures of SGLang's breakable prefill graphs: the probe run as a server would run it, a Python started with its
directory on PYTHONPATH over stand-ins for SGLang and torch, and what is made of its traces."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys

import pytest
from workload import prefill_graphs, profile

# What the probe wraps, shaped as SGLang 1.0.0 has it, and a profiler whose trace holds the graphs just recorded.
STAND_INS = {
    # RECORDED: each call of the last capture, (name, kernel, when); MARKS: record_function's events; TRACED: whether
    # each profiler was asked for Python stacks
    "torch/__init__.py": """\
RECORDED, MARKS, TRACED = [], [], []


class _Tensor:
    def view(self, size):
        return self


def empty(size):
    return _Tensor()
""",
    "torch/profiler.py": """\
import contextlib, json, os, sys, threading, time
import torch


def said(what):
    if os.environ.get("PROFILER_LOG"):
        with open(os.environ["PROFILER_LOG"], "a") as log:
            log.write(what + "\\n")


class ProfilerActivity:
    CPU, CUDA = "cpu", "cuda"


@contextlib.contextmanager
def record_function(name):
    began = time.time_ns()
    yield
    torch.MARKS.append((name, began, time.time_ns()))


class profile:
    def __init__(self, activities, with_stack, record_shapes):
        assert record_shapes
        self.with_stack = with_stack

    def start(self):
        if os.environ.get("NO_PROFILER"):
            raise RuntimeError("a profiler is running")
        torch.MARKS.clear()
        torch.TRACED.append(self.with_stack)
        said("start")

    def stop(self):
        if self.with_stack:
            sys.setprofile(None)  # as torch's tracer leaves the thread
        said("stop")

    def export_chrome_trace(self, path):
        base = (time.time_ns() // 10**9 - 1000) * 10**9
        at = {"pid": os.getpid(), "tid": threading.get_native_id()}

        def event(cat, name, began, ended, args):
            times = {"ts": (began - base) / 1000, "dur": (ended - began) / 1000}
            return {"ph": "X", "cat": cat, "name": name, **at, **times, "args": args}

        events = [event("user_annotation", *mark, {}) for mark in torch.MARKS]
        for correlation, (name, kernel, when) in enumerate(torch.RECORDED, 1):
            when += int(os.environ.get("LAUNCH_SKEW_NS", "0"))
            args = {"kernel": kernel + ".kd", "correlation": correlation} if kernel else {}
            events.append(event("cuda_runtime", name, when, when, args))
        assert path.endswith(".json"), path  # the probe packs it itself
        with open(path, "w") as file:
            json.dump({"baseTimeNanoseconds": base, "traceEvents": events}, file)
""",
    "sglang/__init__.py": "",
    "sglang/srt/__init__.py": "",
    "sglang/srt/runtime_context.py": """\
import os
from types import SimpleNamespace


def get_parallel():
    return SimpleNamespace(tp_rank=int(os.environ.get("RANK", "0")))
""",
    "sglang/srt/model_executor/__init__.py": "",
    "sglang/srt/model_executor/runner/__init__.py": "",
    "sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py": """\
from types import SimpleNamespace

from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    BreakableCUDAGraphCapture,
)


class PrefillCudaGraphRunner:
    def __init__(self, draft=False, breakable=True):
        self.model_runner = SimpleNamespace(is_draft_worker=draft)
        self.breakable = breakable
        self.capture_num_tokens = [16, 32]

    def capture_one_shape(self, size, *, prefix_num_chunks=0, graphs=(("gemm", "norm"), (), ("sample",)), fail=False):
        if self.breakable:
            with BreakableCUDAGraphCapture(SimpleNamespace(_segments=[]), graphs):
                if fail:
                    raise ValueError("capture failed")
        return size
""",
    "sglang/srt/model_executor/runner_backend_utils/__init__.py": "",
    "sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/__init__.py": "",
    "sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py": """\
import time

import torch


class BreakableCUDAGraphCapture:
    def __init__(self, cuda_graph, graphs):
        self.cuda_graph, self.graphs = cuda_graph, graphs

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.cuda_graph._segments.extend(self.graphs)
        torch.RECORDED = [call for graph in self.graphs for call in record(graph)]
        return False


def record(graph):
    calls = []
    for name, kernel in [("hipStreamBeginCapture", None), *(("launch", k) for k in graph), ("hipStreamEndCapture", None)]:
        when = time.time_ns()
        time.sleep(0.001)  # the call is made halfway through this one
        calls.append((name, kernel, when + 500_000))
    return calls
""",
    "sitecustomize.py": "import os, pathlib\nif os.environ.get('NEXT_RAN'):\n    pathlib.Path(os.environ['NEXT_RAN']).touch()\n",
}
IMPORT = "from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner as Runner\n"
BREAKABLE = "sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py"
RUNNER = "sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py"


@pytest.fixture
def serve(tmp_path):
    """Run a program the way a server process of a profile runs, and return what the probe wrote."""
    site = tmp_path / "site"
    for name, text in STAND_INS.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text(text)

    def run(program, **env):
        env = {
            "PATH": os.environ["PATH"],
            "PYTHONPATH": os.pathsep.join([str(profile.PREFILL_PROBE), str(site)]),
            "PS_PREFILL_CAPTURE_DIR": str(tmp_path / "raw"),
            **env,
        }
        found = subprocess.run(
            [sys.executable, "-c", program], env=env, capture_output=True, text=True, timeout=120
        )
        said = [json.loads(f.read_text()) for f in (tmp_path / "raw").glob("status_*.json")]
        return found, said

    run.site, run.raw = site, tmp_path / "raw"
    return run


def test_every_bucket_of_both_models_is_traced_under_a_name_of_its_own(tmp_path, serve):
    program = (
        IMPORT
        + "for r in (Runner(), Runner(draft=True)):\n    for size in (32, 16): r.capture_one_shape(size)\n"
    )
    found, (said,) = serve(
        program + "r.capture_one_shape(32, prefix_num_chunks=2)", RANK="3", NEXT_RAN=str(tmp_path / "next")
    )
    assert found.returncode == 0, found.stderr
    assert (tmp_path / "next").exists()
    assert sorted(said["patched"]) == [
        "BreakableCUDAGraphCapture",
        "PrefillCudaGraphRunner.capture_one_shape",
    ]
    assert not said["problems"] and not said["skipped"]
    assert [f.name for f in serve.raw.glob("*.json")] == [
        f"status_{said['pid']}.json"
    ]  # no unpacked trace is left
    assert [(c["role"], c["size"], c["chunks"], c["rank"], c["segments"]) for c in said["captures"]] == [
        ("target", 32, 0, 3, 3),
        ("target", 16, 0, 3, 3),
        ("draft", 32, 0, 3, 3),
        ("draft", 16, 0, 3, 3),
        ("draft", 32, 2, 3, 3),
    ]
    names = sorted(p.name for p in serve.raw.glob("*.json.gz"))
    assert names == [
        "DraftPrefillCudaGraphRunner_num_tokens_16_rank3.json.gz",
        "DraftPrefillCudaGraphRunner_num_tokens_32_chunks2_rank3.json.gz",
        "DraftPrefillCudaGraphRunner_num_tokens_32_rank3.json.gz",
        "PrefillCudaGraphRunner_num_tokens_16_rank3.json.gz",
        "PrefillCudaGraphRunner_num_tokens_32_rank3.json.gz",
    ]
    assert said["buckets"] == {"target": [16, 32], "draft": [16, 32]}


def test_the_profiler_starts_once_before_the_first_bucket_and_once_per_bucket(tmp_path, serve):
    program = IMPORT + "r = Runner()\nfor size in (32, 16): r.capture_one_shape(size)"
    found, (said,) = serve(program, PROFILER_LOG=str(tmp_path / "log"))
    assert found.returncode == 0, found.stderr
    assert (tmp_path / "log").read_text().split() == ["start", "stop"] * 3
    assert [c["size"] for c in said["captures"]] == [32, 16]


def account(tmp_path):
    """What the probe wrote into stack_probe's account."""
    (said,) = (tmp_path / "stacks").glob("status_*.json")
    return json.loads(said.read_text())


def python_frames(path):
    events = json.loads(gzip.decompress(path.read_bytes()))["traceEvents"]
    launch = next(e for e in events if e.get("cat") == "cuda_runtime" and e["args"])
    return launch, [e for e in events if e.get("cat") == "python_function"]


def test_each_capture_has_the_stacks_of_the_thread_that_recorded_it(tmp_path, serve):
    # of the two profilers the first is the priming; neither is asked for stacks
    program = IMPORT + (
        "import sys, torch\ndef engine():\n    Runner().capture_one_shape(32)\nengine()\n"
        "assert sys.getprofile() is None and torch.TRACED == [False, False]"
    )
    found, (said,) = serve(program, PS_CAPTURE_STACKS_DIR=str(tmp_path / "stacks"))
    assert found.returncode == 0, found.stderr
    assert not said["problems"]
    stacks = account(tmp_path)
    assert (stacks["pid"], stacks["prefill"]) == (said["pid"], True)
    (one,) = stacks["graph_captures"]
    assert (one["file"], one["by"]) == ("PrefillCudaGraphRunner_num_tokens_32_rank0.json.gz", "thread")
    assert (one["launches"], one["launches_outside"], one["launches_crossing"]) == (3, 0, 0)
    launch, frames = python_frames(serve.raw / one["file"])
    holding = [e["name"] for e in frames if e["ts"] <= launch["ts"] <= e["ts"] + e["dur"]]
    for function in ("engine", "capture_one_shape", "__exit__", "record"):
        assert any(name.endswith(f"): {function}") for name in holding), (function, holding)
    assert not any("ps_stacks.py" in e["name"] for e in frames)


def test_a_thread_whose_profile_function_is_taken_keeps_it_and_torch_takes_the_stacks(tmp_path, serve):
    program = (
        "import sys\ndef theirs(*args): pass\nsys.setprofile(theirs)\n"
        + IMPORT
        + "Runner().capture_one_shape(32)\nimport torch\n"
        "assert sys.getprofile() is theirs and torch.TRACED == [True, True]"
    )
    found, _ = serve(program, PS_CAPTURE_STACKS_DIR=str(tmp_path / "stacks"))
    assert found.returncode == 0, found.stderr
    (one,) = account(tmp_path)["graph_captures"]
    assert one["by"] == "torch" and "already had a profile function" in one["why"]


def test_a_trace_whose_launches_sit_in_no_frame_is_kept_without_stacks_and_said(tmp_path, serve):
    found, (said,) = serve(
        IMPORT + "Runner().capture_one_shape(32)",
        PS_CAPTURE_STACKS_DIR=str(tmp_path / "stacks"),
        LAUNCH_SKEW_NS=str(10**10),
    )
    assert found.returncode == 0, found.stderr
    (one,) = account(tmp_path)["graph_captures"]
    assert one["by"] == "none" and "3 sit in no recorded frame" in one["why"]
    assert said["problems"] == [f"{one['file']} has no stacks: {one['why']}"]
    assert [c["file"] for c in said["captures"]] == [one["file"]]
    launch, frames = python_frames(serve.raw / one["file"])
    assert launch["args"]["kernel"] == "gemm.kd" and not frames


def test_a_server_that_imports_neither_module_writes_nothing(serve):
    found, said = serve("print('ran')")
    assert (found.returncode, found.stdout.strip(), said) == (0, "ran", [])


@pytest.mark.parametrize(
    "env, call, problem",
    [
        ({"NO_PROFILER": "1"}, "r.capture_one_shape(32)", "no profiler for"),
        ({}, "Runner(breakable=False).capture_one_shape(32)", "recorded no breakable graph"),
    ],
)
def test_what_cannot_be_traced_is_said_and_the_engine_captures_as_ever(serve, env, call, problem):
    found, (said,) = serve(f"{IMPORT}r = Runner()\nassert {call} == 32", **env)
    assert found.returncode == 0, found.stderr
    assert problem in said["problems"][0] and not said["captures"]
    assert said["buckets"] == {"target": [16, 32]}


def test_a_failed_capture_fails_as_before_and_leaves_no_trace(serve):
    found, (said,) = serve(IMPORT + "Runner().capture_one_shape(32, fail=True)")
    assert found.returncode != 0 and "ValueError: capture failed" in found.stderr
    assert "the recording of" in said["problems"][0] and not list(serve.raw.glob("*.json.gz"))


def test_a_bucket_past_its_models_time_is_left_to_the_engine_and_the_other_model_has_its_own(serve):
    program = (
        IMPORT
        + "for r in (Runner(), Runner(draft=True)):\n    for size in (32, 16): r.capture_one_shape(size)"
    )
    found, (said,) = serve(program, PS_PREFILL_CAPTURE_BUDGET_S="1e-9")
    assert found.returncode == 0, found.stderr
    # the target's time is spent after its largest bucket; the draft's largest is still traced
    assert [(c["role"], c["size"]) for c in said["captures"]] == [("target", 32), ("draft", 32)]
    assert [(s["role"], s["size"]) for s in said["skipped"]] == [("target", 16), ("draft", 16)]
    assert said["skipped"][0]["reason"] == "the 0 s of the target model's buckets were spent"
    assert sorted(said["spent_s"]) == ["draft", "target"]


@pytest.mark.parametrize(
    "file, gone, problem",
    [
        (RUNNER, "def capture_one_shape", "no PrefillCudaGraphRunner.capture_one_shape"),
        (BREAKABLE, "class BreakableCUDAGraphCapture", "no BreakableCUDAGraphCapture context"),
    ],
)
def test_a_class_that_is_not_there_is_named(serve, file, gone, problem):
    renamed = serve.site / file
    name = gone.split()[1]
    renamed.write_text(
        renamed.read_text().replace(gone, f"{gone.split()[0]} other_{name}", 1)
        + ("" if "def " in gone else f"\n{name}_ = None\n")
    )
    if file == BREAKABLE:
        runner = serve.site / RUNNER
        runner.write_text(runner.read_text().replace(f"    {name},", f"    other_{name} as {name},"))
    found, (said,) = serve(IMPORT)
    assert found.returncode == 0, found.stderr
    assert any(problem in line for line in said["problems"]), said


def test_what_the_probe_traced_becomes_one_capture_a_graph(tmp_path, serve):
    program = (
        IMPORT
        + "for r in (Runner(), Runner(draft=True)):\n    for size in (32, 16): r.capture_one_shape(size)\n"
    )
    found, _ = serve(program)
    assert found.returncode == 0, found.stderr
    window = write(tmp_path / "prefill.json.gz", steps(("EXTEND", 20, GRAPHS), ("DRAFT", 16, GRAPHS)))
    record = prefill_graphs.make(serve.raw, {0: window}, tmp_path / "captures")
    assert (record["status"], record["problems"]) == ("captured", [])
    assert sorted(f.name for f in (tmp_path / "captures").iterdir()) == [
        "DraftPrefillCudaGraphRunner_num_tokens_16_seg000_rank0.json.gz",
        "DraftPrefillCudaGraphRunner_num_tokens_16_seg002_rank0.json.gz",
        "PrefillCudaGraphRunner_num_tokens_32_seg000_rank0.json.gz",
        "PrefillCudaGraphRunner_num_tokens_32_seg002_rank0.json.gz",
    ]
    for file in (tmp_path / "captures").iterdir():
        assert (
            prefill_graphs.OURS.search(file.name)
            and "prefill" in file.name.lower()
            and "_bs_" not in file.name
        )
    rank = record["ranks"]["0"]
    assert [(b["role"], b["size"], b["segments"], b["empty"]) for b in rank["buckets"]] == [
        ("draft", 16, [3], 1),
        ("target", 32, [3], 1),
    ]
    assert rank["steps"]["EXTEND"] == {
        "count": 1,
        "toks": [20],
        "graphs_per_step": [3],
        "with_kernels_per_step": [2],
    }
    assert not serve.raw.exists()


# What is made of the traces.

GRAPHS = [["gemm", "norm"], [], ["sample"]]


def call(name, ts, **args):
    return {
        "ph": "X",
        "cat": "cuda_runtime",
        "name": name,
        "ts": ts,
        "dur": 0.5,
        "pid": 1,
        "tid": 1,
        "args": args,
    }


def span(cat, name, ts, dur, **args):
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "pid": 1, "tid": 1, "args": args}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as file:
        json.dump(data, file)
    return path


def steps(*found):
    """A window's trace: per step its stage, its tokens and the kernels of each graph it launches."""
    events, ts, correlation = [], 0, 0
    for stage, toks, graphs in found:
        begin = ts
        for kernels in graphs:
            ts, correlation = ts + 1, correlation + 1
            events.append(call("hipGraphLaunch", ts, correlation=correlation))
            events += [
                {
                    "cat": "kernel",
                    "name": f"{k}.kd",
                    "ts": ts + 0.1 * at,
                    "args": {"correlation": correlation, "stream": 7},
                }
                for at, k in enumerate(kernels)
            ]
        said = "" if toks is None else f" toks={toks}"
        events.append(span("user_annotation", f"step[{stage} bs=1{said}]", begin, ts - begin + 1))
        ts += 10
    return {"traceEvents": events}


def bucket(*graphs):
    """A bucket's trace: the graphs recorded, under one frame, each with an eager launch after it."""
    events = [
        {"ph": "M", "name": "process_name", "pid": 1, "args": {}},
        span("python_function", "forward", 0, 10000),
    ]
    ts = 10
    for kernels in graphs:
        events.append(span("cpu_op", "kernel_shapes::before", ts, 0.1))
        events.append(call("hipStreamBeginCapture", ts + 1))
        ts += 2
        for kernel in kernels:
            events.append(span("cpu_op", f"kernel_shapes::{kernel}", ts, 0.1))
            events.append(span("python_function", f"run_{kernel}", ts + 0.5, 2))
            events.append(call("hipModuleLaunchKernel", ts + 1, kernel=f"{kernel}.kd", correlation=ts))
            ts += 5
        events.append(call("hipStreamEndCapture", ts))
        events.append(call("hipModuleLaunchKernel", ts + 1, kernel="eager.kd", correlation=ts + 1))
        events.append({"cat": "kernel", "name": "eager.kd", "ts": ts + 2, "args": {"correlation": ts + 1}})
        ts += 10
    return {"with_stack": True, "distributedInfo": {"rank": 0}, "traceEvents": events}


def test_a_graph_keeps_its_launches_what_was_open_around_them_and_no_other(tmp_path):
    parts = prefill_graphs.split(bucket(["gemm", "norm"], [], ["sample"]))
    assert [names for names, _ in parts] == [["gemm", "norm"], [], ["sample"]]
    for names, trace in parts:
        assert (trace["with_stack"], trace["distributedInfo"]) == (True, {"rank": 0})
        assert prefill_graphs.captured_names(trace) == names
        held = [e["name"] for e in trace["traceEvents"] if e.get("cat") in ("python_function", "cpu_op")]
        assert sorted(held) == sorted(
            ["forward", *(f"run_{n}" for n in names), *(f"kernel_shapes::{n}" for n in names)]
        )


def test_every_capture_names_its_process_by_an_op():
    data = bucket(["gemm"], ["sample"])
    data["traceEvents"] = [e for e in data["traceEvents"] if e.get("cat") != "cpu_op"]
    data["traceEvents"].append(span("cpu_op", "aten::empty", 1, 0.1))
    for _, trace in prefill_graphs.split(data):
        assert [e["name"] for e in trace["traceEvents"] if e.get("cat") == "cpu_op"] == ["aten::empty"]


def test_a_recording_that_did_not_end_is_refused():
    data = bucket(["gemm"])
    data["traceEvents"] = [e for e in data["traceEvents"] if e.get("name") != "hipStreamEndCapture"]
    with pytest.raises(ValueError, match="never ended"):
        prefill_graphs.split(data)


def test_replays_are_read_per_prefill_step_as_the_gpu_ran_them():
    data = steps(("EXTEND", 8, [["a", "__amd_copy"], []]), ("DECODE", 1, [["b"]]), ("DRAFT", None, [["c"]]))
    data["traceEvents"][1]["args"]["stream"] = 7
    two = next(e for e in data["traceEvents"] if e.get("name") == "c.kd")
    data["traceEvents"].append({**two, "args": {**two["args"], "stream": 8}})
    assert prefill_graphs.replays(data) == (
        [
            {"stage": "EXTEND", "toks": 8, "launches": [["a"], []]},
            {"stage": "DRAFT", "toks": None, "launches": [None]},
        ],
        [],
    )


@pytest.mark.parametrize("step", [None, "PREFILL", "another thread"])
def test_a_replay_in_no_step_of_a_known_stage_is_not_passed_over(tmp_path, step):
    window = steps(("EXTEND" if step in (None, "another thread") else step, 20, GRAPHS))
    said = window["traceEvents"][-1]
    if step is None:
        window["traceEvents"].remove(said)
    if step == "another thread":
        said["tid"] = 2
    assert prefill_graphs.replays(window) == ([], [("gemm", "norm"), ("sample",)])
    record = made(tmp_path, window, problems=["the bucket 16 cannot be told"])
    assert record["status"] == "failed"
    assert record["problems"] == [
        "rank 0: 2 graph replays of the prefill window are in no step and match no capture the engine wrote",
        "the probe of pid 7 said: the bucket 16 cannot be told",
    ]


def engine_capture(tmp_path, name, *kernels):
    """A capture the engine wrote itself: one graph's launches."""
    calls = [
        call("hipModuleLaunchKernel", at, kernel=f"{k}.kd", correlation=at) for at, k in enumerate(kernels, 1)
    ]
    write(tmp_path / "captures" / name, {"traceEvents": calls})


def and_a_decode(window, *graphs):
    """``window`` and a round of decode behind it, its draft's graphs under annotations that are no steps."""
    last = max(e["ts"] for e in window["traceEvents"]) + 100
    for at, kernels in enumerate(graphs):
        ts, correlation = last + 10 * at, 900 + at
        window["traceEvents"].append(span("user_annotation", "draft_extend" if at else "draft", ts - 1, 3))
        window["traceEvents"].append(call("hipGraphLaunch", ts, correlation=correlation))
        window["traceEvents"] += [
            {
                "cat": "kernel",
                "name": f"{k}.kd",
                "ts": ts + 0.1 * n,
                "args": {"correlation": correlation, "stream": 7},
            }
            for n, k in enumerate(kernels)
        ]
    return window


def test_the_drafts_graphs_of_a_decode_in_the_window_are_the_engines_to_capture(tmp_path):
    engine_capture(tmp_path, "EAGLEDraftCudaGraphRunner_bs_48_rank0.json.gz", "embed", "attend")
    engine_capture(tmp_path, "EAGLEDraftExtendCudaGraphRunner_bs_48_rank0.json.gz", "extend")
    record = made(tmp_path, and_a_decode(steps(("EXTEND", 20, GRAPHS)), ["embed", "attend"], ["extend"]))
    assert (record["status"], record["problems"]) == ("captured", [])


@pytest.mark.parametrize(
    "unheld",
    [
        ["embed", "other"],  # of no capture at all
        [
            "gemm",
            "norm",
        ],  # of a prefill graph's capture, made here: a step that was not told must not pass by it
    ],
)
def test_a_replay_in_no_step_that_the_engine_did_not_capture_fails(tmp_path, unheld):
    engine_capture(tmp_path, "EAGLEDraftCudaGraphRunner_bs_48_rank0.json.gz", "embed", "attend")
    record = made(tmp_path, and_a_decode(steps(("EXTEND", 20, GRAPHS)), ["embed", "attend"], unheld))
    assert record["status"] == "failed"
    assert record["problems"] == [
        "rank 0: 1 graph replays of the prefill window are in no step and match no capture the engine wrote"
    ]


def made(tmp_path, window, traced=(("target", 32),), sizes=None, raw=None, rank=0, **said):
    """The record of a run whose probe traced ``traced`` buckets of ``GRAPHS``."""
    directory = tmp_path / "raw"
    captures = []
    for role, size in traced:
        name = (
            f"{'Draft' if role == 'draft' else ''}PrefillCudaGraphRunner_num_tokens_{size}_rank{rank}.json.gz"
        )
        write(directory / name, bucket(*GRAPHS) if raw is None else raw)
        captures.append(
            {"role": role, "runner": 0, "size": size, "chunks": 0, "rank": rank, "file": name, "segments": 3}
        )
    if sizes is None:
        sizes = {role: [size for r, size in traced if r == role] for role, _ in traced}
    status = {
        "pid": 7,
        "patched": ["both"],
        "buckets": sizes,
        "captures": captures,
        **said,
    }
    directory.mkdir(exist_ok=True)
    (directory / "status_7.json").write_text(json.dumps(status))
    return prefill_graphs.make(
        directory, {rank: write(tmp_path / "prefill.json.gz", window)}, tmp_path / "captures"
    )


@pytest.mark.parametrize(
    "window, options, problem",
    [
        # the bucket the step replays was not traced: a larger one that was does not stand in for it
        (
            steps(("EXTEND", 20, GRAPHS)),
            {"traced": [("target", 64)], "sizes": {"target": [32, 64]}},
            "the target bucket 32 has no trace",
        ),
        (steps(("EXTEND", 40, GRAPHS)), {}, "it is larger than the engine's largest"),
        (
            steps(("DRAFT", 20, GRAPHS)),
            {},
            "draft bucket of a step of 20 tokens cannot be told: the engine's sizes",
        ),
        (steps(("EXTEND", None, GRAPHS)), {}, "does not say its tokens"),
        (
            steps(("EXTEND", 20, [["gemm"], ["sample"]])),
            {},
            "1 graph replays of EXTEND steps (1 kernels) have no",
        ),
        (steps(("EXTEND", 20, GRAPHS)), {"raw": bucket(["gemm", "norm"], ["sample"])}, "holds 2 recordings"),
        (
            steps(("EXTEND", 20, GRAPHS)),
            {"raw": {"traceEvents": [call("hipStreamEndCapture", 1)]}},
            "cannot be split",
        ),
    ],
)
def test_a_replay_left_without_its_capture_fails_with_the_reason(tmp_path, window, options, problem):
    record = made(tmp_path, window, **options)
    assert record["status"] == "failed"
    assert any(problem in line for line in record["problems"]), record["problems"]


def test_a_probe_that_left_no_status_is_said(tmp_path):
    window = write(tmp_path / "prefill.json.gz", steps(("EXTEND", 20, GRAPHS)))
    record = prefill_graphs.make(tmp_path / "raw", {0: window}, tmp_path / "captures")
    assert record["status"] == "failed" and record["problems"][0] == prefill_graphs.NOTHING_SAID
    assert not (tmp_path / "captures").exists()


def test_a_step_that_replays_no_graph_needs_no_capture(tmp_path):
    record = made(tmp_path, steps(("EXTEND", 20, [[]])), problems=["a small bucket failed"])
    assert (record["status"], record["problems"], record["ranks"]) == ("not needed", [], {})
    assert record["processes"][0]["problems"] == ["a small bucket failed"]
    assert not (tmp_path / "raw").exists() and not (tmp_path / "captures").exists()


def test_a_failed_run_keeps_the_traces_of_the_replayed_buckets_alone(tmp_path):
    window = steps(("EXTEND", 20, [["other"]]))
    made(tmp_path, window, traced=[("target", 32), ("target", 16)])
    assert [f.name for f in (tmp_path / "raw").glob("*.json.gz")] == [
        "PrefillCudaGraphRunner_num_tokens_32_rank0.json.gz"
    ]


def test_the_captures_the_engine_wrote_itself_count(tmp_path):
    write(
        tmp_path / "captures/Prefill_full_bs_1_rank0.json.gz",
        bucket(["other"])
        | {"traceEvents": [call("hipModuleLaunchKernel", 1, kernel="other.kd", correlation=1)]},
    )
    record = made(tmp_path, steps(("EXTEND", 20, [["other"]])))
    assert (record["status"], record["problems"]) == ("captured", [])
