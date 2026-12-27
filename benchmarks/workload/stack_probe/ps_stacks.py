# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Python stacks of a recording, taken on the thread that records, by sys.setprofile, beside a profiler that takes
none, and written into its trace as the python_function events torch's Python tracer would have written.

Before torch 2.12 that tracer (with_stack=True) sets its hook on every thread of the process whenever a profiler starts
and stops, by swapping itself into each thread's state, and a server's graph capture has faulted in PyEval_SetProfile
under it. https://github.com/pytorch/pytorch/pull/178551 removed the swapping: from torch 2.12 on this module can go.

The names are the tracer's: ``file(line): function`` with the same path prefixes taken off, ``nn.Module: Class_n`` for
a module's call, the repr of a built-in function. Of the other threads only the stacks they were in when the recording
began are written, not what they called afterwards. The frames' times are Python's clock, set against the profiler's by
marks both see and then by the launches themselves; a trace whose launches do not sit in the frames after that gets no
frames at all."""

from __future__ import annotations

import bisect
import gzip
import json
import statistics
import sys
import threading
import time
from pathlib import Path

MARK = "ps_stack_clock"
# The call made inside each mark: the profiler times an operator's own span, which leaves far less of the Python call
# around it unaccounted for than a mark's span leaves of its ``with``.
MARKED = "aten::view"
MARKS = 5  # at each end of a recording
# What an operator may reach over the edge of a frame that holds its launch, beyond the clocks' own error, before the two
# clocks are taken to disagree.
TOLERANCE_NS = 1000
# The narrowest range of moves of the frames that the launches may agree on (fit_launches).
PLATEAU_NS = 500
STEP_NS = 20  # apart from one another the frames that were already running are made to begin and to end
_MODULE = -1  # in the log, in place of a line: the entry is a module's call
_RUNTIME = ("cuda_runtime", "cuda_driver")


class StacksError(Exception):
    """Why a trace cannot be given its stacks."""


def _module_call():
    import torch

    module = getattr(getattr(torch, "nn", None), "Module", None)
    return getattr(vars(module).get("__call__"), "__code__", None) if module else None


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
        module_call = _module_call()

        def entry(frame):
            if frame.f_code is module_call:
                return frame.f_locals.get("self"), _MODULE
            return frame.f_code, frame.f_lineno

        def stack(frame):
            held = []
            while frame is not None:
                held.append(entry(frame))
                frame = frame.f_back
            return held[::-1]

        own = threading.get_ident()
        self.others = [stack(frame) for ident, frame in sys._current_frames().items() if ident != own]
        held = stack(sys._getframe(0))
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
                else:  # return, c_return, c_exception
                    add((at, None, None))
            except Exception as error:  # noqa: BLE001
                # what a profile function raises is raised in the code it watches: that code must not see it
                self.problem = f"the recording failed: {type(error).__name__}: {error}"
                sys.setprofile(None)

        self.hook = hook
        sys.setprofile(hook)

    def stop(self) -> None:
        if self.hook is None:
            return
        if sys.getprofile() is self.hook:
            sys.setprofile(None)
        else:
            self.problem = (
                self.problem or "the thread's profile function was replaced while the recording ran"
            )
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
        running: list[
            tuple
        ] = []  # (index in out, or None for one left out; whether all under it is left out too)
        times, whats, lines = self.log[0::3], self.log[1::3], self.log[2::3]
        for at, what, line in zip(times, whats, lines):
            if what is None:
                if running:
                    index = running.pop()[0]
                    if index is not None:
                        out[index][1] = at
                continue
            under = bool(running) and running[-1][1]
            if under or own(what, line):
                # a call made while recording hides what it calls; a frame that was running at the start only itself
                running.append((None, under or at >= self.began))
                continue
            above = next((index for index, _ in reversed(running) if index is not None), None)
            name, module = named(what, line)
            running.append((len(out), False))
            out.append([at, None, name, module, above, True])
        for depth, (index, _) in enumerate(running):
            if index is not None:
                out[index][1] = self.ended + STEP_NS * (len(running) - depth)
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


def _holds(frames: list[tuple], starts: list[int], began: int, ended: int, reach: int):
    """For one launch: of each frame that holds it once the frames are moved later by at most ``reach`` either way,
    the moves (low, high) with which it does. ``frames``: (began, ended, parent), as they began, ``starts``."""
    first = bisect.bisect_right(starts, began - reach)
    near, index = [], first - 1 if first else None
    while index is not None:  # running when the range of moves begins: a frame and those it was called from
        near.append(index)
        index = frames[index][2]
    near.extend(range(first, bisect.bisect_right(starts, began + reach)))
    for index in near:
        low, high = max(ended - frames[index][1], -reach), min(began - frames[index][0], reach)
        if low <= high:
            yield low, high


def _deepest(ranges: list[tuple[int, int]]) -> tuple[int, list[tuple[int, int]]]:
    """Of closed ranges of integers: the most that hold one number, and the ranges of the numbers that as many hold."""
    steps = sorted([(low, 1) for low, _ in ranges] + [(high + 1, -1) for _, high in ranges])
    most, at_most, held = 0, [], 0
    for index, (at, step) in enumerate(steps[:-1]):
        held += step
        until = steps[index + 1][0] - 1
        if until < at or held < max(most, 1):
            continue
        if held > most:
            most, at_most = held, [(at, until)]
        elif at_most[-1][1] + 1 >= at:
            at_most[-1] = (at_most[-1][0], until)
        else:
            at_most.append((at, until))
    return most, at_most


def fit_launches(frames: list[tuple], launches: list[tuple[int, int]], error: int) -> tuple[int, int | None]:
    """(how much later to move the frames, the width of the range of moves that does as well), both in ns.

    The marks leave the clocks up to ``error`` apart, while a frame outlasts the launch it makes by a few hundred ns
    only: a smaller mistake than that would take the innermost frames off their launches and nothing would show it.
    The launches say more: the frames are moved to where the launches together sit in the most frames, to the middle of
    the moves that keep them there and that the marks allow."""
    reach = error + TOLERANCE_NS
    starts = [frame[0] for frame in frames]
    halves: tuple[list, list] = ([], [])
    for number, (began, ended) in enumerate(sorted(launches)):
        halves[number >= len(launches) // 2].extend(_holds(frames, starts, began, ended, reach))
    most, ranges = _deepest(halves[0] + halves[1])
    if not most:  # nothing to go by; _place says what is wrong with such a trace
        return 0, None
    if len(ranges) > 1:
        raise StacksError("the launches fit two separate offsets of the clocks equally well")
    ((low, high),) = ranges
    # each half of the launches has to be as deep there as anywhere near: far off, frames that ran before a launch can
    # be moved over it, so a half's best over the whole reach says nothing
    near = (low - TOLERANCE_NS, high + TOLERANCE_NS)
    if most < sum(_deepest([(max(a, near[0]), min(b, near[1])) for a, b in half if a <= near[1] and b >= near[0]])[0]
                  for half in halves):  # fmt: skip
        raise StacksError("the first and the second half of the launches fit different offsets of the clocks")
    if low <= -error and high >= error:
        return 0, high - low  # every offset the marks allow puts the launches in the same frames
    if high - low < PLATEAU_NS:
        raise StacksError(f"the launches agree on the clocks' offset only within {high - low} ns")
    if high < -error or low > error:
        raise StacksError(f"the launches fit the frames only further off than the marks allow, {error} ns")
    return (max(low, -error) + min(high, error)) // 2, high - low  # no further than the marks allow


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
    mine = [(frame[0], frame[1], frame[4]) for frame in frames if frame[5]]
    own = [_span(launch) for launch in _launches(events) if (launch["pid"], launch["tid"]) == thread]
    shift, plateau = fit_launches(mine, own, error)
    for frame in frames:
        frame[0], frame[1] = frame[0] + shift, frame[1] + shift
    mine = [(began + shift, ended + shift, above) for began, ended, above in mine]
    placed = _place(events, mine, thread, error)
    said = {
        "by": "thread",
        "frames": len(frames),
        **placed,
        "clock_offset_ns": first[0]
        + shift,  # the one used: what the marks say, and what the launches add to it
        "clock_error_ns": error,
        "clock_shift_ns": shift,
        "clock_plateau_ns": plateau,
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
