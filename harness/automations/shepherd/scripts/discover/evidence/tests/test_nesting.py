# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frames that end together, late in a boot, hold one another whichever way a float rounds their ends."""

import gzip
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import evidence_pack  # noqa: E402

OUTER = "/w/aklr/core/runtime/runnable.py(40): __call__"
INNER = "/s/sglang/srt/layers/x.py(10): forward"
# from one of torch's traces: both end at 7510126445395661 ns, and as floats ts + dur of the outer one is the smaller
ENDS_TOGETHER = [(7510126154929.687, 290465.974), (7510126154930.587, 290465.074)]


def trace(tmp_path, spans):
    events = [
        {
            "ph": "X",
            "cat": "python_function",
            "name": name,
            "pid": 1,
            "tid": 1,
            "ts": ts,
            "dur": dur,
            "args": {},
        }
        for name, (ts, dur) in zip((OUTER, INNER), spans)
    ]
    ts = spans[1][0] + 1.0
    call = {
        "ph": "X",
        "cat": "cuda_runtime",
        "name": "hipModuleLaunchKernel",
        "pid": 1,
        "tid": 1,
        "ts": ts,
        "dur": 2.0,
    }
    events.append({**call, "args": {"correlation": 7}})
    events.append({**call, "cat": "kernel", "name": "k", "pid": 2, "args": {"correlation": 7}})
    path = tmp_path / "trace.json.gz"
    with gzip.open(path, "wt") as out:
        json.dump({"traceEvents": events}, out)
    return path, events


def test_a_frame_that_ends_with_the_one_inside_it_stays_around_the_launch(tmp_path):
    (outer, long), (inner, short) = ENDS_TOGETHER
    assert outer + long < inner + short  # as floats it would be taken to end first
    path, events = trace(tmp_path, ENDS_TOGETHER)
    found, without = evidence_pack.launches_of(path, {}, set())
    (stack,) = found["k"].values()
    assert [f["function"] for f in stack["frames"]] == ["forward", "__call__"] and not without
    by_aklr, _, with_frames = evidence_pack.ARGS.Launches(events).of(events[-2], None)
    assert by_aklr and with_frames


@pytest.mark.parametrize("past", [-0.001, 0.0, 0.001, 30.0])
def test_a_span_holds_a_launch_inside_it_whenever_the_one_between_them_ends(past):
    span = {"ph": "X", "pid": 1, "tid": 1}
    over = {**span, "cat": "cpu_op", "name": "over", "ts": 7510126154929.687, "dur": 50.0}
    under = {**span, "cat": "python_function", "name": "under", "ts": 7510126154939.687, "dur": 40.0 + past}
    ended = {**span, "cat": "cpu_op", "name": "ended", "ts": 7510126154931.687, "dur": 2.0}
    call = {**span, "cat": "cuda_runtime", "name": "launch", "ts": 7510126154949.687, "dur": 2.0}
    around = evidence_pack.ARGS.Around([under, ended, over])
    assert [e["name"] for e in around(call)] == ["under", "over"]
