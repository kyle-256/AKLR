# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a profile does with the graph captures whose stacks were refused."""

from __future__ import annotations

import gzip
import json

import pytest
from workload.refused_captures import captured_names, replayed_names, set_aside


def write(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps({"traceEvents": events}).encode()))
    return path


def capture(folder, name, kernels):
    """A capture of a graph: its kernels launched, none run."""
    launches = [
        {"cat": "cuda_runtime", "name": "hipLaunchKernel", "ts": at, "args": {"correlation": at, "kernel": k}}
        for at, k in enumerate(kernels, 1)
    ]
    return write(folder / "graph_capture_profile" / name, launches)


def window(path, *replays):
    """A window's trace that replays these graphs, one launch each."""
    events = []
    for number, kernels in enumerate(replays, 1):
        call = {
            "cat": "cuda_runtime",
            "name": "hipGraphLaunch",
            "ts": number,
            "args": {"correlation": number},
        }
        events.append(call)
        events += [
            {
                "cat": "kernel",
                "name": f"{k}.kd",
                "ts": number + at,
                "args": {"correlation": number, "stream": 3},
            }
            for at, k in enumerate(kernels)
        ]
    return write(path, events)


def names(rank, *sizes, kind="Decode"):
    return [f"{kind}CudaGraphRunner_bs_{size}_rank{rank}.json.gz" for size in sizes]


def setup(tmp_path, refused, shapes, ranks=1):
    """Twenty decode captures a rank, the bs given in ``refused`` (rank, bs) refused. ``shapes``: bs, or (rank, bs), to
    kernels."""
    captures, facts = [], {}
    for rank in range(ranks):
        for bs, name in zip(range(1, 21), names(rank, *range(1, 21))):
            captures.append(capture(tmp_path, name, shapes.get((rank, bs), shapes.get(bs, ["gemm"] * bs))))
            how = {"by": "none", "why": "StacksError: apart"} if (rank, bs) in refused else {"by": "thread"}
            facts[name] = how
    return captures, facts


def test_the_names_of_a_capture_and_of_a_replay_are_read_alike(tmp_path):
    held = capture(tmp_path, "x.json.gz", ["gemm.kd", "norm"])
    trace = window(tmp_path / "decode.json.gz", ["gemm", "__amd_rocclr_copyBuffer", "norm"])
    assert captured_names(held) == ("gemm", "norm")
    assert replayed_names(trace) == {("gemm", "norm")}


def test_a_refused_capture_no_window_replays_is_only_moved(tmp_path):
    captures, facts = setup(tmp_path, {(0, 7)}, {})
    trace = window(tmp_path / "decode.json.gz", ["gemm"] * 3, ["gemm"] * 9)
    records, problems = set_aside(captures, facts, {("decode", 0): trace})
    assert problems == []
    assert records == [
        {
            "file": "DecodeCudaGraphRunner_bs_7_rank0.json.gz",
            "graph": "DecodeCudaGraphRunner",
            "batch": "bs_7",
            "rank": 0,
            "refused": True,
            "why": "StacksError: apart",
        }
    ]
    assert not (tmp_path / "graph_capture_profile" / records[0]["file"]).exists()
    assert (tmp_path / "capture_stacks_refused" / records[0]["file"]).is_file()


def test_a_window_that_replays_a_refused_graph_fails(tmp_path):
    captures, facts = setup(tmp_path, {(0, 7)}, {})
    trace = window(tmp_path / "decode.json.gz", ["gemm"] * 7)
    _, problems = set_aside(captures, facts, {("decode", 0): trace, ("prefill", 0): None})
    assert len(problems) == 1
    assert "the decode window of rank 0 replays the graph of DecodeCudaGraphRunner_bs_7_rank0" in problems[0]


def test_every_ranks_capture_of_a_graph_goes_with_the_refused_one(tmp_path):
    captures, facts = setup(tmp_path, {(3, 7)}, {}, ranks=8)
    records, problems = set_aside(captures, facts, {})
    assert problems == []
    assert [(one["rank"], one["refused"]) for one in records] == [(rank, rank == 3) for rank in range(8)]
    assert {one["batch"] for one in records} == {"bs_7"}
    assert records[0]["why"] == "moved with rank 3's capture of the same graph, which was refused"
    for rank in range(8):  # each graph that stays has a capture of every rank, and the moved one has none
        kept = tmp_path / "graph_capture_profile"
        assert len(list(kept.glob(f"*_rank{rank}.json.gz"))) == 19
        assert (tmp_path / "capture_stacks_refused" / names(rank, 7)[0]).is_file()


def test_a_window_that_replays_what_another_ranks_capture_held_fails(tmp_path):
    captures, facts = setup(tmp_path, {(3, 7)}, {(5, 7): ["norm", "gemm"]}, ranks=8)
    trace = window(tmp_path / "decode.json.gz", ["norm", "gemm"])
    _, problems = set_aside(captures, facts, {("decode", 5): trace})
    assert problems == [
        "the decode window of rank 5 replays the graph of DecodeCudaGraphRunner_bs_7_rank5.json.gz, which was moved "
        "for want of Python stacks"
    ]


def test_equal_kernels_in_a_kept_capture_do_not_serve_a_moved_one(tmp_path):
    captures, facts = setup(tmp_path, {(0, 7)}, {4: ["gemm"] * 7})  # bs 4 and bs 7 hold the same kernels
    trace = window(tmp_path / "decode.json.gz", ["gemm"] * 7)
    records, problems = set_aside(captures, facts, {("decode", 0): trace})
    assert [one["batch"] for one in records] == ["bs_7"]
    assert len(problems) == 1 and "DecodeCudaGraphRunner_bs_7_rank0" in problems[0]


def test_what_goes_along_is_not_counted_as_refused(tmp_path):
    # two graphs of rank 3 and two of rank 5: four move of each rank, two of each were refused, of 160 captures
    captures, facts = setup(tmp_path, {(3, 2), (3, 4), (5, 6), (5, 8)}, {}, ranks=8)
    records, problems = set_aside(captures, facts, {})
    assert len(records) == 32 and problems == []


def test_a_kind_of_graph_with_nothing_left_fails(tmp_path):
    captures, facts = setup(tmp_path, set(), {}, ranks=8)
    captures += [capture(tmp_path, names(rank, 32, kind="Prefill")[0], ["qkv"]) for rank in range(8)]
    facts[names(3, 32, kind="Prefill")[0]] = {"by": "none", "why": "StacksError: apart"}
    records, problems = set_aside(captures, facts, {})
    assert len(records) == 8
    assert (
        "no capture of PrefillCudaGraphRunner is left once the graphs with a refused capture are moved"
        in problems
    )


def test_the_files_made_of_one_prefill_recording_count_as_one_refusal(tmp_path):
    captures, facts = [], {}
    for rank in range(2):
        for size in range(1, 13):
            for at in range(4):  # one recording of a bucket, four graphs
                name = f"PrefillCudaGraphRunner_num_tokens_{size}_seg{at:03d}_rank{rank}.json.gz"
                captures.append(capture(tmp_path, name, [f"qkv{size}x{at}"]))
                facts[name] = {"by": "none", "why": "apart"} if (rank, size) == (0, 7) else {"by": "thread"}
    records, problems = set_aside(captures, facts, {})
    assert problems == []
    assert len(records) == 8 and sum(one["refused"] for one in records) == 4


def test_a_moved_capture_that_holds_no_launch_cannot_be_checked(tmp_path):
    captures, facts = setup(tmp_path, {(0, 7)}, {7: []})
    _, problems = set_aside(captures, facts, {})
    assert problems == [
        "whether a window replays DecodeCudaGraphRunner_bs_7_rank0.json.gz cannot be told: it holds no launch that "
        "did not run"
    ]


@pytest.mark.parametrize(
    "refused, said",
    [
        ({(0, 2), (0, 4), (0, 6), (0, 8)}, "4 graph captures of rank 0 have no Python stacks, more than 3"),
        ({(0, 2), (0, 4), (0, 6)}, "3 of the 20 captures of DecodeCudaGraphRunner have no Python stacks"),
    ],
)
def test_too_many_refused_captures_are_not_chance(tmp_path, refused, said):
    captures, facts = setup(tmp_path, refused, {})
    _, problems = set_aside(captures, facts, {})
    assert any(said in problem for problem in problems), problems


def test_two_refused_captures_of_twenty_are_left_to_chance(tmp_path):
    captures, facts = setup(tmp_path, {(0, 2), (0, 4)}, {})
    assert set_aside(captures, facts, {})[1] == []


def test_a_window_that_cannot_be_read_is_not_taken_for_one_that_needs_nothing(tmp_path):
    captures, facts = setup(tmp_path, {(0, 7)}, {})
    broken = tmp_path / "decode.json.gz"
    broken.write_bytes(b"cut")
    _, problems = set_aside(captures, facts, {("decode", 0): broken})
    assert len(problems) == 1 and "cannot be told" in problems[0]
