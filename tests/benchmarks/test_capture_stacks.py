# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The stacks of SGLang's graph captures: the stack probe run as a server would run it, a Python started with its
directory on PYTHONPATH, with torch's own profiler scheduled as SGLang 1.0.0 schedules it, against torch's own
stacks; and the checks a trace must pass to be given its stacks."""

from __future__ import annotations

import contextlib
import gzip
import importlib.util
import json
import os
import re
import subprocess
import sys
import types

import pytest
from workload import profile

# SGLang 1.0.0's runner_backend/capture_profile.py, as far as the probe and the profiler see it
CAPTURE_PROFILE = """\
import torch
from torch.profiler import ProfilerActivity, profile


def create_cuda_capture_profile(per_shape, out):
    if not per_shape:
        return profile(activities=[ProfilerActivity.CPU], record_shapes=True)

    def on_trace_ready(prof):
        prof.export_chrome_trace(f"{out}/shape_{prof.step_num}.json.gz")

    return profile(
        activities=[ProfilerActivity.CPU],
        schedule=torch.profiler.schedule(wait=2, warmup=0, active=1, repeat=0),
        record_shapes=True,
        with_stack=True,
        on_trace_ready=on_trace_ready,
    )
"""
ENGINE = """\
import sys
import torch
from sglang.srt.model_executor.runner_backend.capture_profile import create_cuda_capture_profile


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 8)

    def forward(self, y):
        INSIDE
        return torch.relu(self.linear(y))


def capture(out):
    model = torch.nn.Sequential(Block(), Block())
    x = torch.ones(8, 8)
    with create_cuda_capture_profile(True, out) as prof:
        for _ in range(2):  # two shapes
            for _ in range(2):
                model(x)
                prof.step()
            model(x)
            prof.step()


BEFORE
capture(sys.argv[1])
AFTER
"""


@pytest.fixture
def serve(tmp_path):
    """Run the engine the way a server process of a profile runs, and return the traces and what the probe wrote."""
    pytest.importorskip("torch")
    site = tmp_path / "site"
    package = site / "sglang/srt/model_executor/runner_backend"
    package.mkdir(parents=True)
    (package / "capture_profile.py").write_text(CAPTURE_PROFILE)
    for folder in (package, *package.parents):
        if folder == site:
            break
        (folder / "__init__.py").touch()

    def run(name, probe=True, before="", inside="pass", after=""):
        out, raw = tmp_path / name, tmp_path / f"{name}_status"
        out.mkdir()
        program = ENGINE.replace("BEFORE", before).replace("INSIDE", inside).replace("AFTER", after)
        path = [str(profile.STACK_PROBE)] * probe + [str(site)]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(path), "PS_CAPTURE_STACKS_DIR": str(raw)}
        script = tmp_path / f"{name}_server" / "engine.py"
        script.parent.mkdir()
        script.write_text(program)
        found = subprocess.run(
            [sys.executable, str(script), str(out)],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert found.returncode == 0, found.stderr
        traces = [json.loads(gzip.decompress(f.read_bytes())) for f in sorted(out.glob("*.json.gz"))]
        assert [f.name for f in out.iterdir() if not f.name.endswith(".json.gz")] == []
        said = [json.loads(f.read_text()) for f in raw.glob("status_*.json")]
        return traces, said

    return run


def chains(trace):
    """For each linear operator, the names of the frames it was called in, outermost first. Frames are told apart by
    their times, as the readers of these traces nest them; addresses are left out."""
    frames = sorted(
        (e for e in trace["traceEvents"] if e.get("cat") == "python_function"),
        key=lambda e: (e["ts"], -e["dur"]),
    )
    out = []
    for op in (e for e in trace["traceEvents"] if e.get("cat") == "cpu_op" and e["name"] == "aten::linear"):
        holding = [
            e
            for e in frames
            if e["tid"] == op["tid"] and e["ts"] <= op["ts"] and op["ts"] + op["dur"] <= e["ts"] + e["dur"]
        ]
        out.append([re.sub(r" at 0x[0-9a-f]+>", ">", e["name"]) for e in holding])
    return out


def test_the_stacks_read_as_torchs_tracer_writes_them(serve):
    theirs, said_theirs = serve("torch", probe=False)
    ours, (said,) = serve("thread")
    assert said_theirs == [] and len(theirs) == len(ours) == 2
    assert said["patched"] == ["capture_profile.profile"] and said["problems"] == []
    assert [(c["file"], c["by"]) for c in said["graph_captures"]] == [
        ("shape_3.json.gz", "thread"),
        ("shape_6.json.gz", "thread"),
    ]
    assert all(c["clock_error_ns"] >= 0 and c["launches_outside"] == 0 for c in said["graph_captures"])
    for mine, tracer in zip(ours, theirs):
        assert mine["with_stack"] == 1
        found, expected = chains(mine), chains(tracer)
        assert len(found) == 2 and found == expected
        assert [n for n in found[1] if n.startswith("nn.Module: ")] == [
            "nn.Module: Sequential_0",
            "nn.Module: Block_1",
            "nn.Module: Linear_1",
        ]
        assert found[0][-1].startswith("<built-in ")
        assert not any("ps_stacks.py" in e["name"] for e in mine["traceEvents"])


def test_a_thread_whose_profile_function_is_taken_keeps_it_and_torch_takes_the_stacks(serve):
    before = "def theirs(*args): pass\nsys.setprofile(theirs)"
    traces, (said,) = serve("taken", before=before, after="assert sys.getprofile() is theirs")
    assert [c["by"] for c in said["graph_captures"]] == ["torch", "torch"]
    assert "already had a profile function" in said["graph_captures"][0]["why"]
    assert all(any(e.get("cat") == "python_function" for e in t["traceEvents"]) for t in traces)


def test_a_recording_that_was_broken_leaves_a_trace_without_stacks_and_says_so(serve):
    traces, (said,) = serve("broken", inside="sys.setprofile(None)")
    assert [c["by"] for c in said["graph_captures"]] == ["none", "none"]
    assert "was replaced" in said["graph_captures"][0]["why"] and len(said["problems"]) == 2
    assert len(traces) == 2
    for trace in traces:
        assert "with_stack" not in trace
        assert not any(e.get("cat") == "python_function" for e in trace["traceEvents"])


def test_a_recording_that_fails_is_not_seen_by_the_code_it_watches(serve):
    # the recording's log is made to fail while it runs
    before = (
        "import ps_stacks\n"
        "def add(entry):\n    raise MemoryError('no room')\n"
        "old = ps_stacks.Stacks.start\n"
        "def start(self):\n    old(self)\n    cell = self.hook.__closure__[self.hook.__code__.co_freevars.index('add')]\n"
        "    cell.cell_contents = add\n"
        "ps_stacks.Stacks.start = start"
    )
    traces, (said,) = serve("failing", before=before)
    assert [c["by"] for c in said["graph_captures"]] == ["none", "none"]
    assert "the recording failed: MemoryError: no room" in said["graph_captures"][0]["why"]
    assert len(traces) == 2


@pytest.fixture
def stacks():
    spec = importlib.util.spec_from_file_location(
        "ps_stacks_under_test", profile.STACK_PROBE / "ps_stacks.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = 10**18


def recorded(module, tmp_path, launches, operators=()):
    """One frame of 10 to 30 us that was entered while recording, and a trace with these launches and operators."""
    recording = module.Stacks()
    call = compile("", "/engine/forward.py", "exec")
    recording.log = [BASE + 10_000, call, 1, BASE + 30_000, None, None]
    recording.began, recording.ended, recording.trim = BASE, BASE + 40_000, lambda file: file
    events = []
    for end, at in ((0, BASE), (1, BASE + 40_000)):
        for i in range(module.MARKS):
            clock = at + 100 * i
            recording.marks[end].append((clock, clock + 10, clock + 20))
            events.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": module.MARK,
                    "ts": (clock + 5 - BASE) / 1000,
                    "dur": 0,
                }
            )
    for n, (at, tid) in enumerate(launches, 1):
        args = {"correlation": n, "kernel": "gemm"}
        events.append(
            {"ph": "X", "cat": "cuda_runtime", "name": "hipLaunchKernel", "ts": at, "dur": 1, "args": args}
        )
        events[-1]["tid"] = tid
    for at, dur in operators:
        events.append({"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": at, "dur": dur})
    for event in events:
        event.setdefault("tid", 7)
        event["pid"] = 7
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"baseTimeNanoseconds": BASE, "traceEvents": events}, indent=1))
    return recording, plain


def test_the_launches_must_sit_in_the_frames(stacks, tmp_path):
    out = tmp_path / "trace.json"
    recording, plain = recorded(stacks, tmp_path, launches=[(15, 7)], operators=[(12, 8)])
    said = stacks.write(recording, plain, out)
    assert (said["launches"], said["launches_outside"], said["launches_crossing"]) == (1, 0, 0)
    assert said["clock_offset_ns"] == 0 and said["clock_error_ns"] <= 5
    assert said["clock_shift_ns"] == 0  # every offset the marks allow puts this launch in the frame
    (frame,) = [e for e in json.loads(out.read_text())["traceEvents"] if e.get("cat") == "python_function"]
    assert (frame["name"], frame["ts"], frame["dur"], frame["tid"]) == (
        "/engine/forward.py(1): <module>",
        10,
        20,
        7,
    )


@pytest.mark.parametrize(
    "launches, operators, said",
    [
        ([(35, 7)], [], "1 sit in no recorded frame"),
        ([(15, 8)], [], "1 sit in no recorded frame"),  # another thread's
        ([(12, 7)], [(5, 10)], "1 in a frame that their operator crosses"),
    ],
)
def test_a_trace_whose_launches_and_frames_disagree_is_not_written(
    stacks, tmp_path, launches, operators, said
):
    recording, plain = recorded(stacks, tmp_path, launches, operators)
    with pytest.raises(stacks.StacksError, match=said):
        stacks.write(recording, plain, tmp_path / "trace.json")
    assert not (tmp_path / "trace.json").exists()


@pytest.mark.parametrize(
    "closer, taken",
    [
        ("<built-in method __exit__ of torch._C._profiler.RecordFunctionFast object at 0x1>", True),
        ("<built-in method __exit__ of _thread.lock object at 0x1>", False),
    ],
)
def test_the_operator_of_a_range_that_a_later_call_closes_is_not_held_against_the_frames(
    stacks, tmp_path, closer, taken
):
    # torch.compile's ranges: each operator event begins before the call of __exit__ inside which it ends
    recording, plain = recorded(stacks, tmp_path, launches=[(13, 7)], operators=[(12, 6), (22, 4)])
    closing = [
        entry
        for began, ended in ((16_000, 20_000), (24_000, 28_000))
        for entry in (BASE + began, closer, None, BASE + ended, None, -2)  # -2: the end of a C function
    ]
    recording.log[3:3] = closing
    if not taken:
        with pytest.raises(stacks.StacksError, match="cross a frame at best"):
            stacks.write(recording, plain, tmp_path / "trace.json")
        return
    said = stacks.write(recording, plain, tmp_path / "trace.json")
    assert (said["calls_checked"], said["calls_crossing"], said["launches_crossing"]) == (1, 0, 0)


def test_the_launches_settle_what_the_marks_leave_open(stacks, tmp_path):
    # the launch ends 3 ns after the frame as the marks place it, which they cannot tell from inside it
    # the operator keeps the frame from having run wholly before the launch
    recording, plain = recorded(stacks, tmp_path, launches=[(29.903, 7)], operators=[(28.9, 1.05)])
    events = json.loads(plain.read_text())
    next(e for e in events["traceEvents"] if e["cat"] == "cuda_runtime")["dur"] = 0.1
    plain.write_text(json.dumps(events, indent=1))
    said = stacks.write(recording, plain, tmp_path / "trace.json")
    assert said["clock_shift_ns"] == said["clock_offset_ns"] > 3
    assert said["launches_outside"] == 0 and said["calls_crossing"] == 0 and said["clock_plateau_ns"] > 0
    (frame,) = [
        e
        for e in json.loads((tmp_path / "trace.json").read_text())["traceEvents"]
        if e.get("cat") == "python_function"
    ]
    assert frame["ts"] + frame["dur"] >= 29.903 + 0.1


def layers(count=20, start=1500, end=200, later=lambda layer: 0):
    """A recording of one call a layer inside one frame, the launch made by a built-in inside it that begins ``start``
    ns before the launch and ends ``end`` ns after it: (frames, launches), ``later(layer)`` moving a layer's frames."""
    frames, launches = [(0, 10**9, None)], []
    for layer in range(count):
        at, move = 100_000 * (layer + 1), later(layer)
        frames.append((at + move, at + 50_000 + move, 0))
        frames.append((at + 10_000 - start + move, at + 13_000 + end + move, len(frames) - 1))
        launches.append((at + 10_000, at + 13_000))
    return frames, launches


def busy(launches, start=1500, end=200):
    """Other calls of the thread around the layers of ``layers``, none closer than 2000 ns to where a built-in's frame
    belongs: without them a frame could be moved clean off its launch and cross nothing."""
    calls = []
    for layer, (began, ended) in enumerate(launches):
        step = 400 + layer * 37 % 90
        before, after = began - start - 2000, ended + end + 2000
        for first, last in ((before - 3200, before - 300), (after, after + 23_000)):
            calls.extend((at, at + 300) for at in range(first, last, step))
    return calls


def fitted(stacks, frames, launches, error, launchers=(), **around):
    """fit_moves on these layers: (move at the first call, at the last, width, crossing)."""
    calls = sorted(launches + busy(launches, **around))
    return stacks.fit_moves([(began, ended) for began, ended, _ in frames], calls, launches, launchers, error)


@pytest.mark.parametrize("off", [-1000, -300, 0, 400, 1200])
def test_frames_are_moved_to_where_no_call_crosses_them(stacks, off):
    frames, launches = layers(later=lambda layer: off)
    # the innermost frames hold their launches for moves of -200 to 1500 ns from where they were, and the marks allow
    # 2000 ns either way: the middle of what both allow
    first, last, width, crossing = fitted(stacks, frames, launches, 2000)
    assert (first, last, crossing) == (first, first, 0) and width == 1700
    assert first == (max(-200 - off, -2000) + min(1500 - off, 2000)) // 2


def test_frames_are_moved_no_further_than_the_marks_allow(stacks):
    # moves of 100 ns and more keep the launches whole, and the marks allow 450 ns either way
    frames, launches = layers(later=lambda layer: -300)
    assert fitted(stacks, frames, launches, 450)[0] == 275


def test_frames_stay_where_every_allowed_move_keeps_the_calls_whole(stacks):
    frames, launches = layers(count=3, start=1900, end=1900)
    assert fitted(stacks, frames, launches, 500, start=1900, end=1900)[0] == 0


def test_a_drift_that_the_marks_got_wrong_is_found_from_the_calls(stacks):
    # each layer's frames are 60 ns further back than the layer before's: no single move keeps them all whole
    frames, launches = layers(count=40, later=lambda layer: -60 * layer)
    first, last, _, crossing = fitted(stacks, frames, launches, 3000)
    assert crossing == 0 and last - first == pytest.approx(2340, abs=200)
    for layer, (began, ended) in enumerate(launches):
        inner_began, inner_ended, _ = frames[2 * layer + 2]
        move = first + (last - first) * (began - launches[0][0]) / (launches[-1][0] - launches[0][0])
        assert inner_began + move <= began and ended <= inner_ended + move


def test_two_moves_that_fit_the_calls_are_refused_however_many_frames_hold_the_launches(stacks):
    # three frames ran one inside another just before the frame that launches: moved 700 ns later they hold the launch,
    # and more frames do than at the move that is right
    frames, launches, calls = [(0, 1_000_000)], [], []
    for at in range(1_000, 401_000, 10_000):
        frames += [(at + 1_000 + 10 * depth, at + 1_700 - 10 * depth) for depth in range(3)]
        frames.append((at + 1_750, at + 2_450))
        launches.append((at + 1_850, at + 2_250))
        calls.append((at + 1_800, at + 2_300))  # the operator around the launch
    with pytest.raises(stacks.StacksError, match="two separate moves"):
        stacks.fit_moves(frames, sorted(calls + launches), launches, [], 900)


def test_the_launchers_own_frames_have_to_agree_with_the_calls(stacks):
    frames, launches = layers()
    inner = [(began, ended) for began, ended, _ in frames[2::2]]
    assert fitted(stacks, frames, launches, 500, inner)[0] == 150
    with pytest.raises(stacks.StacksError, match="outside the frame of the built-in that makes them"):
        fitted(stacks, frames, launches, 500, [(began + 2500, ended + 2500) for began, ended in inner])


@pytest.mark.parametrize(
    "kwargs, error, said",
    [
        (
            {"count": 40, "later": lambda layer: 5000 if layer >= 20 else 0},
            6000,
            "keeps the thread's calls whole|two separate moves",
        ),
        ({"later": lambda layer: 2200}, 500, "only further off than the marks allow"),
        # marks this loose also allow moves that take every launch out of its innermost frame and cross nothing
        ({"count": 40, "later": lambda layer: -100 * layer}, 6000, "two separate moves"),
    ],
)
def test_calls_that_cannot_settle_the_move_are_refused(stacks, kwargs, error, said):
    frames, launches = layers(**kwargs)
    with pytest.raises(stacks.StacksError, match=said):
        fitted(stacks, frames, launches, error)


def test_frames_running_at_the_start_last_as_long_as_the_recording(stacks):
    pytest.importorskip("torch")  # the marks are torch calls
    recording = stacks.Stacks()
    profiler = {}
    source = "def step(recording):\n    recording.start()\n"
    exec(compile(source, "/site/torch/profiler/profiler.py", "exec"), profiler)

    def context():  # a context manager's generator, which starts the recording and yields while it runs
        profiler["step"](recording)
        yield

    def run():
        entered = context()
        next(entered)
        divmod(1, 1)  # what runs under it
        recording.stop()

    run()
    frames = {name.rsplit(" ", 1)[-1]: (began, ended) for began, ended, name, *_ in recording.frames()}
    called, step, yielded, ran = frames["divmod>"], frames["step"], frames["context"], frames["run"]
    # torch's tracer writes what was running at the start to the end of the recording, the profiler's own excepted
    assert yielded[1] > recording.ended > called[1] and yielded[0] < called[0]
    assert ran[0] < yielded[0] and ran[1] > yielded[1]
    assert step[1] < called[0]


def called_under(recording, run):
    """(the name of each frame by its last word, the last word of the frame it is in) of what ran under ``run``."""
    recording.start()
    run()
    recording.stop()
    frames = recording.frames()
    short = [name.rsplit(" ", 1)[-1] for _, _, name, *_ in frames]
    return [
        (short[i], short[above])
        for i, (_, _, _, _, above, mine) in enumerate(frames)
        if mine and above is not None
    ]


@pytest.mark.parametrize("arguments", [(), ((),)], ids=["plain", "empty"])
def test_a_built_in_bound_to_an_object_does_not_close_the_frame_that_calls_it(stacks, arguments):
    # as pybind11's methods are: CPython 3.12 tells a profile function that such a call returned, not that it began
    pytest.importorskip("torch")
    bound = types.MethodType(len, "abc")

    def inner():
        bound()
        divmod(1, 1)

    def refused():
        types.MethodType(divmod, 1)(0)

    def outer():
        inner()
        with contextlib.suppress(ZeroDivisionError):
            refused()
        abs(1)

    under = called_under(stacks.Stacks(), outer)
    assert ("divmod>", "inner") in under and ("abs>", "outer") in under and ("inner", "outer") in under
    assert ("len>", "inner") in under


def test_a_call_of_a_bound_built_in_with_starred_arguments_is_told_of_neither_way(stacks):
    pytest.importorskip("torch")
    bound = types.MethodType(len, "abc")

    def outer():
        bound(*())
        divmod(1, 1)

    under = called_under(stacks.Stacks(), outer)
    assert ("divmod>", "outer") in under and ("len>", "outer") not in under
    assert getattr(sys, "monitoring", None) is None or not any(
        sys.monitoring.get_tool(i) == "ps_stacks" for i in range(6)
    )


def test_calls_and_returns_that_do_not_add_up_are_refused(stacks):
    pytest.importorskip("torch")
    recording = stacks.Stacks()

    def outer():
        recording.log.extend((0, None, None))  # a return that no frame made

    with pytest.raises(stacks.StacksError, match="do not add up"):
        called_under(recording, outer)


@pytest.mark.parametrize("mode", ["", "inference_mode"])
def test_the_profiler_records_the_call_each_mark_is_made_around(stacks, tmp_path, mode):
    torch = pytest.importorskip("torch")
    recording = stacks.Stacks()
    with torch.inference_mode(mode == "inference_mode"):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
            recording.start()
            recording.stop()
    profiler.export_chrome_trace(str(tmp_path / "plain.json"))
    trace = json.loads((tmp_path / "plain.json").read_text())
    events, base = trace["traceEvents"], int(trace["baseTimeNanoseconds"])
    marks = sorted(
        (e for e in events if e.get("name") == stacks.MARK and e.get("cat") == "user_annotation"),
        key=lambda e: e["ts"],
    )
    calls = stacks.calls_in(marks, events)
    assert len(calls) == 2 * stacks.MARKS and None not in calls
    clock = recording.marks[0] + recording.marks[1]
    with_calls = stacks.fit_marks(marks[: stacks.MARKS], calls[: stacks.MARKS], clock[: stacks.MARKS], base)
    without = stacks.fit_marks(marks[: stacks.MARKS], [None] * stacks.MARKS, clock[: stacks.MARKS], base)
    assert with_calls[1] <= without[1]


def probe_said(tmp_path, *processes):
    """Status files as the probe leaves them, one a process: (pid, {file: how}, problems)."""
    raw = tmp_path / "capture_stacks"
    raw.mkdir()
    for pid, captures, problems in processes:
        status = {
            "pid": pid,
            "problems": problems,
            "graph_captures": [{"file": n, **how} for n, how in captures.items()],
        }
        (raw / f"status_{pid}.json").write_text(json.dumps(status))


def names(rank, *shapes):
    return [f"Runner_bs_{shape}_rank{rank}.json.gz" for shape in shapes]


def test_the_manifest_says_by_process_how_each_capture_got_its_stacks(tmp_path):
    zero = {name: {"by": "thread", "clock_error_ns": at} for at, name in enumerate(names(0, 1, 2), 3)}
    one = {name: {"by": "thread", "clock_error_ns": 9} for name in names(1, 1, 2)}
    probe_said(tmp_path, (10, zero, []), (11, one, ["a word from the probe"]), (12, {}, []))
    captures = [tmp_path / name for name in (*zero, *one)]
    said = profile.stacks_account(tmp_path, captures, "thread", range(2))
    assert said["processes"] == [
        {"pid": 10, "ranks": [0], "captures": 2, "by": {"thread": 2}, "clock_error_ns": 4},
        {"pid": 11, "ranks": [1], "captures": 2, "by": {"thread": 2}, "clock_error_ns": 9},
    ]
    assert said["graph_captures"] == {**zero, **one}
    assert (said["missing"], said["problems"], said["asked"], said["windows"]) == (
        [],
        ["a word from the probe"],
        "thread",
        "torch",
    )
    assert not (tmp_path / "capture_stacks").exists()


@pytest.mark.parametrize(
    "recorded, written, missing",
    [
        ([0], [(0, 1, 2)], "rank 1 wrote no graph capture"),
        (
            [0],
            [(0, 1, 2), (1, 1, 2)],
            "rank 1: the stack probe reported nothing of 2 of its 2 graph captures",
        ),
        ([0, 1], [(0, 1, 2), (1, 1)], "rank 1 lacks 1 captures another rank wrote"),
    ],
)
def test_a_process_that_is_not_in_the_account_fails_the_profile(tmp_path, recorded, written, missing):
    files = {rank: names(rank, *shapes) for rank, *shapes in written}
    probe_said(tmp_path, *((10 + rank, {n: {"by": "thread"} for n in files[rank]}, []) for rank in recorded))
    captures = [tmp_path / name for rank in files for name in files[rank]]
    said = profile.stacks_account(tmp_path, captures, "thread", range(2))
    assert len(said["missing"]) == 1 and missing in said["missing"][0], said["missing"]


def test_a_file_made_of_a_prefill_graphs_recording_is_accounted_as_its_recording(tmp_path):
    raw = "PrefillCudaGraphRunner_num_tokens_{}_rank{}.json.gz"
    made = "PrefillCudaGraphRunner_num_tokens_{}_seg{:03d}_rank{}.json.gz"
    how = {rank: {"by": "thread", "clock_error_ns": 5 + rank} for rank in range(2)}
    probe_said(tmp_path, *((10 + rank, {names(rank, 1)[0]: {"by": "thread"}}, []) for rank in range(2)))
    traced = {0: (1024,), 1: (1024, 2048)}  # rank 1's window also replayed a larger bucket
    for rank, buckets in traced.items():
        status = {
            "pid": 10 + rank,
            "prefill": True,
            "problems": [],
            "graph_captures": [{"file": raw.format(size, rank), **how[rank]} for size in buckets],
        }
        (tmp_path / "capture_stacks" / f"status_{10 + rank}_prefill.json").write_text(json.dumps(status))
    files = [names(rank, 1)[0] for rank in range(2)]
    files += [
        made.format(size, at, rank) for rank, sizes in traced.items() for size in sizes for at in (0, 1)
    ]
    unsaid = made.format(4096, 0, 1)
    said = profile.stacks_account(
        tmp_path, [tmp_path / name for name in (*files, unsaid)], "thread", range(2)
    )
    assert said["graph_captures"][made.format(2048, 1, 1)] == how[1]
    assert said["processes"] == [
        {"pid": 10, "ranks": [0], "captures": 2, "by": {"thread": 2}, "clock_error_ns": 5},
        {"pid": 11, "ranks": [1], "captures": 3, "by": {"thread": 3}, "clock_error_ns": 6},
    ]
    assert said["missing"] == [
        "rank 1: the stack probe reported nothing of 1 of its 6 graph captures, the first " + unsaid
    ]


def test_nothing_is_missing_when_torch_was_asked_to_take_the_stacks(tmp_path):
    said = profile.stacks_account(tmp_path, [tmp_path / names(0, 1)[0]], "torch", range(8))
    assert said["missing"] == [] and said["graph_captures"] == {"Runner_bs_1_rank0.json.gz": {"by": "torch"}}
