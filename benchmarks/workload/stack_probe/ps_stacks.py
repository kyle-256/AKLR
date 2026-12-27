# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Python stacks of a recording, taken on the thread that records, by sys.setprofile (and, from CPython 3.12, a
sys.monitoring callback for the calls that does not tell of), beside a profiler that takes none, and written into its trace as the python_function events torch's Python tracer would have written.

Before torch 2.12 that tracer (with_stack=True) sets its hook on every thread of the process whenever a profiler starts
and stops, by swapping itself into each thread's state, and a server's graph capture has faulted in PyEval_SetProfile
under it. https://github.com/pytorch/pytorch/pull/178551 removed the swapping: from torch 2.12 on this module can go.

The names are the tracer's: ``file(line): function`` with the same path prefixes taken off, ``nn.Module: Class_n`` for
a module's call, the repr of a built-in function. Of the other threads only the stacks they were in when the recording
began are written, not what they called afterwards. The frames' times are Python's clock, set against the profiler's by
marks both see and then by the calls the thread made, which no Python frame can partly overlap; a trace whose calls no
move of the frames keeps whole gets no frames at all."""

from __future__ import annotations

import bisect
import dis
import gzip
import itertools
import json
import statistics
import sys
import threading
import time
import types
from pathlib import Path

MARK = "ps_stack_clock"
# The call made inside each mark: the profiler times an operator's own span, which leaves far less of the Python call
# around it unaccounted for than a mark's span leaves of its ``with``.
MARKED = "aten::view"
MARKS = 5  # at each end of a recording
# What an operator may reach over the edge of a frame that holds its launch, beyond the clocks' own error, before the two
# clocks are taken to disagree.
TOLERANCE_NS = 1000
# A Python frame holds a call its thread made, or ran before it or after it: it cannot partly overlap one. The frames
# are moved to where the fewest (frame, call) pairs do (fit_moves). A few may still do there, for the clocks' jitter and
# for a call that one frame begins and another ends (_allowed): up to CROSSING, or one call in CROSSING_SHARE.
CROSSING = 16
CROSSING_SHARE = 1000
CALLS = 6000  # the calls held against the frames: every launch and an even share of the rest, for the time it takes
PARTS = 8  # the stretches of a recording fitted apart, to find a drift of the clocks that the marks got wrong
LAUNCHER = "<built-in function launch>"  # a built-in call that makes one launch: a second witness of the move
# torch.compile marks its regions with torch._C._profiler.RecordFunctionFast. The operator event of such a range begins in
# one call and ends in a later call of __exit__, so it crosses frames however right the clocks are (_calls).
_CLOSES_A_RANGE = "__exit__ of torch._C._profiler."
# The frames that start a recording: torch's profiler and the probes around it. They are the ones a recording finds
# running that it writes as ending when they return (Stacks.frames).
_OF_THE_PROFILER = ("ps_stacks.py", "ps_graph_stacks.py", "ps_prefill_capture.py", "sitecustomize.py")
STEP_NS = 20  # apart from one another the frames that were already running are made to begin and to end
_MODULE = -1  # in the log, in place of a line: the entry is a module's call
_C_END = -2  # in the log, in place of a line: a C function returned or raised
# CPython 3.12 tells a profile function that a C function bound to an object, as pybind11's methods are, returned, but not
# that it was called: a sys.monitoring callback hears the call, as torch's tracer does. A call with *args it tells of
# neither way, and that one is left out.
_BUILT_IN = (types.BuiltinFunctionType, types.MethodDescriptorType)
_STARRED = dis.opmap.get("CALL_FUNCTION_EX")
_TOOLS = (3, 4, 1, 0)  # sys.monitoring's tool ids, in the order one is taken; torch's profiler takes 2
_RUNTIME = ("cuda_runtime", "cuda_driver")


class StacksError(Exception):
    """Why a trace cannot be given its stacks."""


def _module_call():
    import torch

    module = getattr(getattr(torch, "nn", None), "Module", None)
    return getattr(vars(module).get("__call__"), "__code__", None) if module else None


def _entry(frame, module_call):
    """What a frame runs and its line: a module's call is the module."""
    if frame.f_code is module_call:
        return frame.f_locals.get("self"), _MODULE
    return frame.f_code, frame.f_lineno


def _stack(frame, module_call) -> list[tuple]:
    """A thread's frames from ``frame`` out, outermost first."""
    held = []
    while frame is not None:
        held.append(_entry(frame, module_call))
        frame = frame.f_back
    return held[::-1]


def _of_the_profiler(what, line) -> bool:
    """Whether a frame of a stack (what it runs, its line) is of torch's profiler or of a probe around it."""
    file = "" if line == _MODULE else what.co_filename
    return "/torch/profiler/" in file or Path(file).name in _OF_THE_PROFILER


def _trimmer():
    """A frame's file as the tracer writes it."""
    try:
        from torch.profiler.python_tracer import _prefix_regex

        prefixes = _prefix_regex()
    except ImportError:
        prefixes = []

    def trim(file: str) -> str:
        return next((file[len(prefix) :] for prefix in prefixes if file.startswith(prefix)), file)

    return trim


class Stacks:
    """One recording. ``start`` and ``stop`` are called on the thread whose launches the trace is of, inside the
    profiler's own start and stop."""

    def __init__(self):
        # flat: time, what, line for each event. No container is made per event, so the recording does not set off the
        # garbage collector while a graph is being recorded.
        self.log: list = []
        self.marks: tuple[list, list] = ([], [])
        self.others: list[list] = []  # the stacks other threads were in at the start, outermost first
        self.hook = None
        self.whole = 0  # how many of the outermost frames running at the start are not the profiler's own
        self.tool: int | None = None  # the sys.monitoring tool id held while recording
        self.real: list | None = None  # what the thread's frames were running when the recording stopped
        self.problem: str | None = None
        self.began = self.ended = 0
        self.trim = None

    def _mark(self, end: int) -> None:
        import torch
        from torch.profiler import record_function

        one = torch.empty(1)  # on the CPU: nothing here reaches a GPU
        for _ in range(MARKS):
            before = time.time_ns()
            with record_function(MARK):
                entered = time.time_ns()
                one.view(1)
                returned = time.time_ns()
            self.marks[end].append((before, entered, returned))

    def start(self) -> None:
        if (other := sys.getprofile()) is not None:
            raise StacksError(
                f"this thread already has a profile function ({type(other).__module__}.{type(other).__qualname__})"
            )
        self._mark(0)
        module_call = self.module_call = _module_call()

        own = threading.get_ident()
        self.others = [_stack(f, module_call) for ident, f in sys._current_frames().items() if ident != own]
        held = _stack(sys._getframe(0), module_call)
        self.whole = len(held)
        while self.whole and _of_the_profiler(*held[self.whole - 1]):
            self.whole -= 1
        self.began = time.time_ns()
        for at, (what, line) in enumerate(held):
            self.log.extend((self.began - STEP_NS * (len(held) - at), what, line))
        add, now = self.log.extend, time.time_ns

        def hook(frame, event, arg):
            at = now()
            try:
                if event == "call":
                    code = frame.f_code
                    if code is module_call:
                        add((at, frame.f_locals.get("self"), _MODULE))
                    else:
                        add((at, code, frame.f_lineno))
                elif event == "c_call":
                    add((at, repr(arg), None))
                elif event == "return":
                    add((at, None, None))
                else:  # c_return, c_exception
                    add((at, None, _C_END))
            except Exception as error:  # noqa: BLE001
                # what a profile function raises is raised in the code it watches: that code must not see it
                self.problem = f"the recording failed: {type(error).__name__}: {error}"
                sys.setprofile(None)

        self.hook = hook
        self._hear_bound_calls(own, add, now)
        sys.setprofile(hook)

    def _hear_bound_calls(self, own: int, add, now) -> None:
        monitoring = getattr(sys, "monitoring", None)
        if monitoring is None:
            return  # before 3.12 a profile function is told of every call of a C function
        tool = next((at for at in _TOOLS if monitoring.get_tool(at) is None), None)
        if tool is None:
            raise StacksError("no sys.monitoring tool id is free to hear the calls of bound C functions with")

        def called(code, offset, callee, argument):
            try:
                if (
                    type(callee) is types.MethodType
                    and isinstance(callee.__func__, _BUILT_IN)
                    and code.co_code[offset] != _STARRED
                    and threading.get_ident() == own
                ):
                    add((now(), repr(callee.__func__), None))
            except Exception as error:  # noqa: BLE001
                self.problem = f"the recording failed: {type(error).__name__}: {error}"

        monitoring.use_tool_id(tool, "ps_stacks")
        monitoring.register_callback(tool, monitoring.events.CALL, called)
        monitoring.set_events(tool, monitoring.events.CALL)
        self.tool = tool

    def stop(self) -> None:
        if self.hook is None:
            return
        real = [what for what, _ in _stack(sys._getframe(0), self.module_call)]
        if sys.getprofile() is self.hook:
            sys.setprofile(None)
            self.real = real
        else:
            self.problem = (
                self.problem or "the thread's profile function was replaced while the recording ran"
            )
        if self.tool is not None:
            sys.monitoring.set_events(self.tool, 0)
            sys.monitoring.register_callback(self.tool, sys.monitoring.events.CALL, None)
            sys.monitoring.free_tool_id(self.tool)
            self.tool = None
        self.ended = time.time_ns()
        self.hook = None
        self._mark(1)
        self.trim = _trimmer()

    def frames(self) -> list[list]:
        """[began, ended, name, module id or None, parent's index or None, on the recording thread] in the order the
        frames of each thread began. This file's own calls are left out."""
        names: dict = {}
        modules: dict = {}

        def named(what, line):
            if line is None:
                return what, None
            if line == _MODULE:
                seen = modules.setdefault(type(what), {})
                at = seen.setdefault(id(what), len(seen))
                return f"nn.Module: {type(what).__name__}_{at}", at
            if (id(what), line) not in names:
                names[id(what), line] = f"{self.trim(what.co_filename)}({line}): {what.co_name}"
            return names[id(what), line], None

        def own(what, line):
            return line not in (None, _MODULE) and what.co_filename == __file__

        out: list[list] = []
        # (index in out, or None for one left out; whether all under it is left out too; whether it is a C function;
        # what it runs)
        running: list[tuple] = []
        # As torch's tracer writes them, a frame that was running at the start lasts as long as the recording, also
        # where it returns or yields before its end: what a reader of the trace nests by time stays under it.
        whole: list[int] = []  # their places in out, outermost first
        found = 0  # the frames running at the start that have been read
        times, whats, lines = self.log[0::3], self.log[1::3], self.log[2::3]
        for at, what, line in zip(times, whats, lines):
            if what is None:
                # the end of a C function closes nothing but a C function, should one be told of as ending only; a
                # Python frame's end closes those left on top of it too
                while running and (line != _C_END or running[-1][2]):
                    index, _, in_c, _ = running.pop()
                    if index is not None:
                        out[index][1] = at
                    if line == _C_END or not in_c:
                        break
                continue
            if at < self.began:
                found += 1
                if found <= self.whole and not own(what, line):
                    whole.append(len(out))
            under = bool(running) and running[-1][1]
            if under or own(what, line):
                # a call made while recording hides what it calls; a frame that was running at the start only itself
                running.append((None, under or at >= self.began, line is None, what))
                continue
            above = next((index for index, *_ in reversed(running) if index is not None), None)
            name, module = named(what, line)
            running.append((len(out), False, line is None, what))
            out.append([at, None, name, module, above, True])
        if self.real is not None:
            left = [what for _, _, in_c, what in running if not in_c]
            if len(left) != len(self.real) or any(a is not b for a, b in zip(left, self.real)):
                raise StacksError(
                    f"the recorded calls and returns do not add up: they leave {len(left)} Python frames running where "
                    f"the thread was in {len(self.real)}, or other ones"
                )
        for depth, (index, *_) in enumerate(running):
            if index is not None:
                out[index][1] = self.ended + STEP_NS * (len(running) - depth)
        for depth, index in enumerate(whole):  # past every other frame's end, the outermost the furthest
            out[index][1] = self.ended + STEP_NS * (len(running) + len(whole) - depth)
        for held in self.others:
            above = None
            for depth, (what, line) in enumerate(held):
                if own(what, line):
                    continue
                name, module = named(what, line)
                began = self.began + STEP_NS * depth
                out.append([began, self.ended - STEP_NS * depth, name, module, above, False])
                above = len(out) - 1
        return out


def fit_marks(marks: list[dict], calls: list, clock: list[tuple], base: int) -> tuple[int, int, int]:
    """(the profiler's time less Python's, the most that can be off, when) from marks seen by both clocks. ``calls``:
    per mark the event of the operator called inside it, or None."""
    seen = [base + round(mark["ts"] * 1000) for mark in marks]
    low = [at - entered for at, (_, entered, _) in zip(seen, clock)]
    high = [at - before for at, (before, _, _) in zip(seen, clock)]
    for call, (_, entered, returned) in zip(calls, clock):
        if call is not None:  # it began after Python read ``entered`` and ended before it read ``returned``
            began, ended = _span(call)
            low.append(base + ended - returned)
            high.append(base + began - entered)
    when = (clock[0][0] + clock[-1][2]) // 2
    if max(low) <= min(high):
        return (max(low) + min(high)) // 2, (min(high) - max(low) + 1) // 2, when
    middles = [at - (before + entered) // 2 for at, (before, entered, _) in zip(seen, clock)]
    offset = int(statistics.median(middles))
    error = max(
        abs(middle - offset) + (entered - before + 1) // 2
        for middle, (before, entered, _) in zip(middles, clock)
    )
    return offset, error, when


def calls_in(marks: list[dict], events: list[dict]) -> list:
    """Per mark, the event of the operator it was called around, or None where the trace has none."""
    named = sorted(
        (e for e in events if e.get("name") == MARKED and e.get("cat") == "cpu_op" and e.get("ph") == "X"),
        key=lambda e: e["ts"],
    )
    times = [e["ts"] for e in named]
    found = []
    for mark in marks:
        began, ended = _span(mark)
        inside = (
            e
            for e in named[bisect.bisect_left(times, mark["ts"]) :]
            if (e["pid"], e["tid"]) == (mark["pid"], mark["tid"]) and began <= _span(e)[0]
        )
        call = next(inside, None)
        found.append(call if call is not None and _span(call)[1] <= ended else None)
    return found


def _launches(events: list[dict]) -> list[dict]:
    """The calls that launch kernels, as the evidence pack counts them."""
    kernels = {
        (event.get("args") or {}).get("correlation") for event in events if event.get("cat") == "kernel"
    }
    return [
        event
        for event in events
        if event.get("cat") in _RUNTIME
        and event.get("ph") == "X"
        and "Graph" not in event.get("name", "")
        and (
            (event.get("args") or {}).get("correlation") in kernels or (event.get("args") or {}).get("kernel")
        )
    ]


def _span(event: dict) -> tuple[int, int]:
    """(began, ended) of a trace's event in ns."""
    began = round(event["ts"] * 1000)
    return began, began + round(event.get("dur", 0) * 1000)


def _crossing(frames: list[tuple], calls: list[tuple[int, int]], reach: int) -> list[int]:
    """Per move s of the frames from -reach to reach, at index s + reach: how many (frame, call) pairs partly overlap
    once every frame is s later. ``frames``: (began, ended), as they began."""
    begins = [began for began, _ in frames]
    ends, of_ends = zip(*sorted((ended, began) for began, ended in frames))
    steps = [0] * (2 * reach + 2)
    for began, ended in calls:
        # a frame that began before the call and ends inside it
        for at in range(bisect.bisect_left(ends, began - reach), bisect.bisect_right(ends, ended + reach)):
            low = max(began - ends[at] + 1, -reach)
            high = min(began - of_ends[at] - 1, ended - ends[at] - 1, reach)
            if low <= high:
                steps[low + reach] += 1
                steps[high + reach + 1] -= 1
        # one that begins inside it and ends after it
        first, last = bisect.bisect_left(begins, began - reach), bisect.bisect_right(begins, ended + reach)
        for at in range(first, last):
            since, until = frames[at]
            low = max(began - since + 1, ended - until + 1, -reach)
            high = min(ended - since - 1, reach)
            if low <= high:
                steps[low + reach] += 1
                steps[high + reach + 1] -= 1
    return list(itertools.accumulate(steps))[:-1]


def _allowed(calls: int) -> int:
    """Of this many calls, the pairs that may still cross at the best move: one in 50 of a few calls."""
    return max(1, calls // CROSSING_SHARE, min(CROSSING, calls // 50))


def _stretches(counts: list[int], reach: int, calls: int) -> list[tuple[int, int]]:
    """The stretches of moves with which about as few pairs cross as with any. Less than 100 ns apart they are one."""
    level = min(counts) + min(max(4, calls // (2 * CROSSING_SHARE)), calls // 100)
    out: list[tuple[int, int]] = []
    for move, count in enumerate(counts, -reach):
        if count <= level:
            if out and move - out[-1][1] <= 100:
                out[-1] = (out[-1][0], move)
            else:
                out.append((move, move))
    return out


def _held(frames: list[tuple], launches: list[tuple[int, int]]):
    """For a stretch of moves: in how many frames, all launches together, the launches sit at its middle."""
    begins = [began for began, _ in frames]
    ends = sorted(ended for _, ended in frames)

    def held(stretch: tuple[int, int]) -> int:
        move = (stretch[0] + stretch[1]) // 2
        # the frames that hold a launch are those begun by its start, less those ended before its end
        return sum(
            bisect.bisect_right(begins, b - move) - bisect.bisect_left(ends, e - move) for b, e in launches
        )

    return held


def _drift(frames: list[tuple], calls: list[tuple[int, int]], launches: set, reach: int) -> float:
    """The move per ns that no single move can stand for: PARTS stretches of the recording are fitted apart, and a line
    is laid through the middles of those that fit. So few calls can also be cleared by moving frames off their launches:
    of a part's fitting moves the one is taken with which its launches sit in the most frames."""
    points = []
    for number in range(PARTS):
        part = calls[number * len(calls) // PARTS : (number + 1) * len(calls) // PARTS]
        if not part:
            continue
        counts = _crossing(frames, part, reach)
        if min(counts) > _allowed(len(part)):
            continue
        held = _held(frames, [launch for launch in part if launch in launches])
        low, high = max(_stretches(counts, reach, len(part)), key=lambda x: (held(x), x[1] - x[0]))
        points.append((statistics.fmean(began for began, _ in part), (low + high) / 2))
    if len({at for at, _ in points}) < 2:
        return 0.0
    return statistics.linear_regression(*zip(*points)).slope


def fit_moves(
    frames: list[tuple], calls: list[tuple[int, int]], launches: list[tuple[int, int]], launchers: list[tuple],
    error: int,
) -> tuple[int, int, int, int]:  # fmt: skip
    """(how much later to move the frames at the first call, the same at the last, the width of the range of moves that
    does as well, the pairs that still cross there), in ns. ``frames``: (began, ended) of the recording thread, as they
    began; ``calls``: the spans of that thread's calls that are held against them, as they began; ``launches``: the
    launches among them; ``launchers``: (began, ended) of the frames of LAUNCHER.

    The marks leave the clocks up to ``error`` apart, while a frame outlasts the launch it makes by a few hundred ns
    only: a smaller mistake than that takes the innermost frames off their launches and nothing shows it. The calls say
    more: at the right move no frame partly overlaps one, and a few hundred ns off hundreds do."""
    if not frames or not calls:
        return 0, 0, 0, 0  # nothing to go by; _place says what is wrong with such a trace
    reach = error + TOLERANCE_NS
    limit = _allowed(len(calls))
    start, drift = calls[0][0], 0.0
    counts = _crossing(frames, calls, reach)
    if min(counts):
        # the marks at the two ends are each off by up to ``error``, and so is the drift taken from them
        slope = _drift(frames, calls, set(launches), reach)

        def straight(spans: list[tuple]) -> list[tuple]:
            return [(b + round(slope * (b - start)), e + round(slope * (e - start))) for b, e in spans]

        if slope and min(moved := _crossing(straight(frames), calls, reach)) < min(counts):
            drift, counts, launchers = slope, moved, straight(launchers)
            frames = straight(frames)
    least = min(counts)
    if least > limit:
        raise StacksError(
            f"no move of the frames keeps the thread's calls whole: {least} of {len(calls)} cross a frame at best"
        )
    stretches = _stretches(counts, reach, len(calls))
    if len(stretches) > 1:
        # off their launches the frames can sit where no call crosses them; every launch then lacks a frame there
        held = _held(frames, launches)
        ranked = sorted(((held(stretch), stretch) for stretch in stretches), reverse=True)
        if ranked[0][0] - ranked[1][0] <= len(launches) // 2:
            raise StacksError("the thread's calls fit two separate moves of the frames equally well")
        stretches = [ranked[0][1]]
    ((low, high),) = stretches
    across = round(
        drift * (calls[-1][0] - start)
    )  # how much more the frames move at the last call than at the first
    allowed = (-error - min(across, 0), error - max(across, 0))
    if high < allowed[0] or low > allowed[1]:
        raise StacksError(
            f"the thread's calls fit the frames only further off than the marks allow, {error} ns"
        )
    move = (max(low, allowed[0]) + min(high, allowed[1])) // 2
    # a second witness, by name: a launcher's frame with one launch anywhere near it has to hold that launch
    starts = [began for began, _ in launches]
    pairs = apart = 0
    for began, ended in launchers:
        near = range(bisect.bisect_left(starts, began - reach), bisect.bisect_right(starts, ended + reach))
        if len(near) == 1:
            launched, done = launches[near[0]]
            pairs += 1
            apart += not (began + move <= launched and done <= ended + move)
    if apart > max(2, pairs // 1000):
        raise StacksError(
            f"the calls and the launches' own frames disagree: {apart} of {pairs} launches are outside the frame of "
            "the built-in that makes them"
        )
    return move, move + across, high - low, counts[move + reach]


def _calls(
    events: list[dict], thread: tuple, window: tuple[int, int], closing: list[tuple], reach: int
) -> tuple[list, list]:
    """(the spans of the thread's calls that no frame may cross, those of its launches), both as they began: the
    launches and an even share of the operators and runtime calls made while the recording ran.

    ``closing``: the spans of the calls that end a range (_CLOSES_A_RANGE), as they began, known to ``reach`` ns. The
    operator that ends inside one is that range's, not a call, and is left out."""
    launches = sorted(_span(e) for e in _launches(events) if (e["pid"], e["tid"]) == thread)
    opened = [began for began, _ in closing]

    def of_a_range(began: int, ended: int) -> bool:
        at = bisect.bisect_left(opened, ended + reach) - 1
        return at >= 0 and closing[at][0] > began - reach and closing[at][1] + reach > ended

    others = sorted(
        span
        for event in events
        if event.get("ph") == "X"
        and event.get("cat") in ("cpu_op", *_RUNTIME)
        and (event.get("pid"), event.get("tid")) == thread
        for span in [_span(event)]
        if window[0] <= span[0] and span[1] <= window[1]
        if not (event["cat"] == "cpu_op" and of_a_range(*span))
    )
    share = others[:: max(1, len(others) // CALLS)]
    return sorted(set(share).union(launches)), launches


def _place(events: list[dict], frames: list[tuple], thread: tuple, error: int) -> dict:
    """How the launches sit in the frames. ``frames``: (began, ended, parent) of the recording thread, in ns as the
    profiler counts them, in the order they began."""

    operators = sorted(
        _span(event)
        for event in events
        if event.get("cat") == "cpu_op" and event.get("ph") == "X" and (event["pid"], event["tid"]) == thread
    )
    starts = [began for began, _ in operators]
    reach = []  # the furthest end of the operators begun so far
    for _, ended in operators:
        reach.append(max(ended, reach[-1] if reach else ended))
    began_at = [frame[0] for frame in frames]
    outside = crossing = 0
    launches = _launches(events)
    for launch in launches:
        began, ended = _span(launch)
        index = None
        if (launch["pid"], launch["tid"]) == thread:
            index = bisect.bisect_right(began_at, began) - 1
            index = None if index < 0 else index
            while index is not None and frames[index][1] < ended:
                index = frames[index][2]
        if index is None:
            outside += 1
            continue
        first, last = frames[index][0], frames[index][1]
        # every operator open at the launch nests with the launch's innermost frame, or the clocks disagree
        at = bisect.bisect_right(starts, began) - 1
        while at >= 0 and reach[at] >= ended:
            op_began, op_ended = operators[at]
            at -= 1
            if op_ended < ended:
                continue
            before, after = first - op_began, op_ended - last
            if (before > 0 > after and before > error + TOLERANCE_NS) or (
                after > 0 > before and after > error + TOLERANCE_NS
            ):
                crossing += 1
                break
    return {"launches": len(launches), "launches_outside": outside, "launches_crossing": crossing}


def write(stacks: Stacks, plain: Path, out: Path) -> dict:
    """``plain``, the profiler's exported trace without stacks, with the recording's frames, at ``out`` (.json, or
    .json.gz packed lightly). Returns what was done. Raises StacksError, and writes nothing, when the frames cannot be
    trusted."""
    if stacks.problem:
        raise StacksError(stacks.problem)
    if not stacks.ended:
        raise StacksError("the recording of the stacks did not run")
    text = plain.read_text()
    trace = json.loads(text)
    base, events = int(trace["baseTimeNanoseconds"]), trace["traceEvents"]
    marks = sorted(
        (e for e in events if e.get("name") == MARK and e.get("cat") == "user_annotation"),
        key=lambda e: e["ts"],
    )
    if len(marks) != 2 * MARKS:
        raise StacksError(f"the trace holds {len(marks)} of the {2 * MARKS} clock marks")
    calls = calls_in(marks, events)
    first, last = (
        fit_marks(marks[:MARKS], calls[:MARKS], stacks.marks[0], base),
        fit_marks(marks[MARKS:], calls[MARKS:], stacks.marks[1], base),
    )
    error, drift = max(first[1], last[1]), last[0] - first[0]
    slope = drift / max(last[2] - first[2], 1)
    thread = (marks[0]["pid"], marks[0]["tid"])

    def profilers(at: int) -> int:  # ns since the trace's base
        return at + first[0] + round(slope * (at - first[2])) - base

    frames = stacks.frames()
    for frame in frames:
        frame[0], frame[1] = profilers(frame[0]), profilers(frame[1])
    own = [(frame[0], frame[1]) for frame in frames if frame[5]]
    closing = sorted((frame[0], frame[1]) for frame in frames if frame[5] and _CLOSES_A_RANGE in frame[2])
    window = profilers(stacks.began), profilers(stacks.ended)
    calls, launches = _calls(events, thread, window, closing, error)
    launchers = [(frame[0], frame[1]) for frame in frames if frame[5] and frame[2] == LAUNCHER]
    first_move, last_move, plateau, crossing = fit_moves(own, calls, launches, launchers, error)
    start, length = (calls[0][0], calls[-1][0] - calls[0][0]) if calls else (0, 0)

    def moved(at: int) -> int:
        return at + first_move + (round((last_move - first_move) * (at - start) / length) if length else 0)

    for frame in frames:
        frame[0], frame[1] = moved(frame[0]), moved(frame[1])
    mine = [(frame[0], frame[1], frame[4]) for frame in frames if frame[5]]
    shift = (first_move + last_move) // 2
    placed = _place(events, mine, thread, error)
    said = {
        "by": "thread",
        "frames": len(frames),
        **placed,
        "clock_offset_ns": first[0]
        + shift,  # the one used: what the marks say, and what the launches add to it
        "clock_error_ns": error,
        "clock_shift_ns": shift,  # halfway through the recording
        "clock_shift_drift_ns": last_move - first_move,
        "clock_plateau_ns": plateau,
        "calls_checked": len(calls),
        "calls_crossing": crossing,
        "clock_drift_ns": drift,
    }
    if placed["launches_outside"] or placed["launches_crossing"]:
        raise StacksError(
            f"of {placed['launches']} launches, {placed['launches_outside']} sit in no recorded frame and "
            f"{placed['launches_crossing']} in a frame that their operator crosses; the clocks may be off by {error} ns"
        )

    quoted: dict = {}
    lines = []
    for index, (began, ended, name, module, above, on_thread) in enumerate(frames):
        if name not in quoted:
            quoted[name] = json.dumps(name)
        args = f'"Python id": {index + 1}, "Python parent id": {"null" if above is None else above + 1}'
        if module is not None:
            args += f', "Python module id": {module}'
        tid = thread[1] if on_thread else 0
        lines.append(
            f'{{"ph": "X", "cat": "python_function", "name": {quoted[name]}, "pid": {thread[0]}, "tid": {tid}, '
            f'"ts": {began / 1000:.3f}, "dur": {(ended - began) / 1000:.3f}, "args": {{{args}}}}}'
        )
    key = '"traceEvents": ['
    head, found, tail = text.partition(key)
    if not found:
        raise StacksError("the profiler's trace holds no list of events in the layout read here")
    opener = gzip.open(out, "wt", compresslevel=1) if out.suffix == ".gz" else out.open("w")
    with opener as packed:
        packed.write(head + '"with_stack": 1,\n  ' + key + "\n")
        for line in lines:
            packed.write(line + ",\n")
        packed.write(tail.lstrip())
    return said
