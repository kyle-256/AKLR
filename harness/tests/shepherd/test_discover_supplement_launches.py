# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Where the sample names no operator for a launch, the launches themselves say whether a contract's Baseline runs what
the sample ran: the same kernels by name, grid and block, as many, in the same order. Profiles here are made up."""

import contextlib
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.supplement import launches, measure  # noqa: E402


def launch(name, ts, grid=(4, 1, 1), block=(64, 1, 1)):
    args = {"kernel": name, "grid": list(grid), "block": list(block), "correlation": int(ts)}
    return {"cat": "cuda_runtime", "name": "hipLaunchKernel", "ts": ts, "args": args}


def marker(name, ts):
    return {"cat": "cuda_runtime", "name": name, "ts": ts, "args": {"correlation": int(ts)}}


def capture(*inside, begin=10, end=20):
    """A profile of one graph capture: two fills made on entering it, then what it records."""
    fills = [launch("fill", 1), launch("fill", 2)]
    edges = [marker("hipStreamBeginCapture", begin), marker("hipStreamEndCapture", end)]
    later = {"cat": "kernel", "name": "quant", "ts": 30, "args": {}}
    return [later, *inside, *fills, *edges]


def named(found):
    return [one["name"] for one in found]


def test_only_what_the_capture_records_is_counted():
    events = capture(launch("gemm", 12), launch("quant", 11), launch("after", 25))
    assert named(launches.captured(events)) == ["quant", "gemm"]
    assert named(launches.of_events(events)) == ["fill", "fill", "quant", "gemm", "after"]


@pytest.mark.parametrize(
    "change",
    [
        lambda events: [e for e in events if e["name"] != "hipStreamBeginCapture"],
        lambda events: [e for e in events if e["name"] != "hipStreamEndCapture"],
        lambda events: [*events, marker("hipStreamBeginCapture", 40), marker("hipStreamEndCapture", 41)],
        lambda events: capture(launch("quant", 11), begin=20, end=10),
    ],
)
def test_a_profile_without_exactly_one_capture_says_nothing(change):
    with pytest.raises(ValueError, match="not one capture"):
        launches.captured(change(capture(launch("quant", 11))))


SITE = launches.of_events([launch("quant", 1), launch("gemm", 2, (8, 1, 1)), launch("quant", 3)])


def test_the_same_launches_match():
    assert launches.match(SITE, [dict(one) for one in SITE])[0]


@pytest.mark.parametrize(
    "launched, why",
    [
        (SITE[:2], "2 launches here, 3 in the sample"),
        ([*SITE, SITE[0]], "4 launches here"),
        ([SITE[1], SITE[0], SITE[2]], "launch 1: name"),
        ([SITE[0], SITE[1] | {"grid": [9, 1, 1]}, SITE[2]], "launch 2: grid"),
        ([SITE[0], SITE[1], SITE[2] | {"block": [32, 1, 1]}], "launch 3: block"),
        ([SITE[0], SITE[1] | {"name": "gemm<16>"}, SITE[2]], "launch 2: name"),
    ],
)
def test_any_difference_is_no_match(launched, why):
    same, said = launches.match(SITE, launched)
    assert not same and why in said


def test_nothing_given_matches_nothing():
    assert not launches.match([], [])[0]


def traced(path, *names):
    events = [launch(name, at) for at, name in enumerate(names)]
    opened = gzip.open if path.suffix == ".gz" else open
    with opened(path, "wt") as handle:
        json.dump({"traceEvents": events}, handle)
    return path


def test_the_call_site_is_the_one_window_around_its_launch(tmp_path):
    first = traced(tmp_path / "a.json.gz", "x", "quant", "gemm", "reduce", "y", "quant", "gemm", "reduce")
    second = traced(tmp_path / "b.json", "quant", "gemm", "reduce")
    assert named(launches.site_of([first, second], "gemm", 1, 1)) == ["quant", "gemm", "reduce"]
    out = tmp_path / "site.json"
    command = [
        str(first),
        str(second),
        "--at",
        "gemm",
        "--before",
        "1",
        "--after",
        "1",
        "--contract",
        "x@1.0",
    ]
    launches.main([*command, "--axes", '{"n_tokens": 8}', "--out", str(out)])
    said = json.loads(out.read_text())
    assert (said["contract"], said["axes"]) == ("x@1.0", {"n_tokens": 8})
    assert named(said["launches"]) == ["quant", "gemm", "reduce"] and set(said["read_from"]) == {
        "a.json.gz",
        "b.json",
    }


@pytest.mark.parametrize(
    "names, why",
    [
        (("quant", "gemm", "reduce", "other", "gemm", "reduce"), "differs from an earlier one"),
        (("gemm", "reduce"), "cut off"),
        (("quant", "gemm"), "cut off"),
        (("quant", "reduce"), "no launch of the traces"),
    ],
)
def test_a_window_that_is_not_the_call_sites_own_is_not_written(tmp_path, names, why):
    trace = traced(tmp_path / "a.json", *names)
    command = [str(trace), "--at", "gemm", "--before", "1", "--after", "1", "--contract", "x@1.0"]
    with pytest.raises(SystemExit, match=why):
        launches.main([*command, "--axes", "{}", "--out", str(tmp_path / "site.json")])
    assert not (tmp_path / "site.json").exists()


def test_the_capture_is_taken_of_a_warm_call(tmp_path, monkeypatch):
    events, calls, inside = capture(launch("quant", 11)), [], []

    class Profile:
        def __enter__(self):
            assert len(calls) == 3  # warm before anything is profiled
            return self

        def __exit__(self, *_):
            return False

        def export_chrome_trace(self, path):
            Path(path).write_text(json.dumps({"traceEvents": events}))

    @contextlib.contextmanager
    def graph(held):
        inside.append(True)
        yield
        inside.pop()

    # what a capture asks of torch, with no card and no torch needed
    cuda = SimpleNamespace(synchronize=lambda: None, CUDAGraph=object, graph=graph)
    activity = SimpleNamespace(CPU="cpu", CUDA="cuda")
    profiler = SimpleNamespace(profile=lambda **said: Profile(), ProfilerActivity=activity)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, profiler=profiler))
    found = launches.recorded(lambda: calls.append(bool(inside)), tmp_path / "trace.json")
    assert calls == [False, False, False, True] and named(found) == ["quant"]


@pytest.mark.parametrize(
    "said, launched, status",
    [
        ("unchecked", SITE, "same_by_kernels"),
        ("unchecked", SITE[:2], "unchecked"),
        ("same", SITE, "same"),
        ("same", SITE[:2], "unchecked"),
    ],
)
def test_the_launches_decide_where_the_check_cannot_and_take_away_a_same_they_do_not_bear_out(
    said, launched, status
):
    found = measure.by_launches({"status": said, "why": "told"}, SITE, launched)
    assert found["status"] == status and "told | launches: " in found["why"] and found["launched"] == launched


@pytest.mark.parametrize(
    "program, site, asked, status",
    [
        ("unchecked", SITE, 1, "same_by_kernels"),
        ("same", SITE, 1, "same"),
        ("differs", SITE, 0, "differs"),
        ("unchecked", None, 0, "unchecked"),
        ("same", None, 0, "same"),
    ],
)
def test_the_card_takes_a_capture_only_where_launches_are_given_and_the_check_does_not_refuse(
    tmp_path, monkeypatch, program, site, asked, status
):
    taken = []
    card = object.__new__(measure.Card)
    card.out, card.device, card.profiles = tmp_path, 0, 0
    card.baseline_call = lambda entry, axes: (None, {})
    monkeypatch.setattr(measure.baseline_check, "baseline_check", lambda *a: {"status": program})
    monkeypatch.setattr(measure.launches, "recorded", lambda call, path: taken.append(path) or SITE)
    cuda = SimpleNamespace(set_device=lambda device: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    axes = {"n_tokens": 8}
    entry = {"native": {}, "sites": [{"axes": axes, "launches": site}] if site else []}
    assert card.native(entry, axes)["status"] == status and len(taken) == asked
