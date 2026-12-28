"""discover/card/memory.py on made-up looks, results and server logs."""

import importlib.util
import json
from pathlib import Path

import pytest

CARD = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/discover/card"
spec = importlib.util.spec_from_file_location("card_memory", CARD / "memory.py")
memory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory)

LOG = """\
[2026-01-01 00:00:00 PID1] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: {n}, K size: {k} GB, V size: {k} GB
[2026-01-01 00:00:00 PID1] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: {n}, K size: 1.00 GB, V size: 1.00 GB
[2026-01-01 00:00:01 PID1] max_total_num_tokens={n}, chunked_prefill_size=16384, available_gpu_mem={free} GB
"""


def server_log(n=1_000_000, k=50.0, free=8.0, extra=""):
    return LOG.format(n=n, k=k, free=free) + extra


def repetition(version, began, load, ended, status="ok", took=None):
    def at(seconds):
        return f"2026-01-01T00:{seconds // 60:02d}:{seconds % 60:02d}Z"

    return {
        "version": version,
        "started_at": at(began),
        "finished_at": at(ended),
        "points": [
            {"status": status, "started_at": at(load), "elapsed_s": ended - load if took is None else took}
        ],
    }


def looks_of(values):
    """One look a second from 00:00:00: ``values`` are (from, to, MB) spans."""
    base = memory.epoch("2026-01-01T00:00:00Z")
    return [(base + t, mb) for first, last, mb in values for t in range(first, last)]


# A serves 0..100 with its load from 20; B serves 100..200 with its load from 120
RESULTS = {"repetitions": [repetition("A", 0, 20, 100), repetition("B", 100, 120, 200)]}
SAMPLES = looks_of(
    [
        (0, 50, 10240),
        (50, 60, 30720),
        (60, 101, 20480),
        (101, 150, 10240),
        (150, 155, 40960),
        (155, 201, 22528),
    ]
)


def recorded(a=None, b=None, load=48 * 9216, samples=SAMPLES, results=RESULTS):
    logs = {"A": [a or server_log()], "B": [b or server_log()]}
    return memory.record(samples, results, logs, load)


def test_the_two_sides_and_what_the_change_takes_more():
    said = recorded(b=server_log(free=6.5))
    assert (said["steady_gb"], said["peak_gb"]) == (22.0, 40.0)
    assert (said["without"]["steady_gb"], said["without"]["peak_gb"]) == (20.0, 30.0)
    assert said["more"] == {"steady_gb": 2.0, "peak_gb": 10.0, "kv_left_gb": 0.0, "free_gb": -1.5}
    assert said["fits"] is True
    assert said["kv_left_gb"] == 100.0 and said["kv_needed_gb"] == pytest.approx(48 * 9216 / 10000, abs=0.01)


def test_a_pool_that_no_longer_holds_the_load_does_not_fit():
    assert recorded(b=server_log(n=400_000, k=20.0))["fits"] is False


def test_out_of_memory_does_not_fit():
    assert recorded(b=server_log(extra="torch.OutOfMemoryError: HIP out of memory\n"))["fits"] is False


@pytest.mark.parametrize(
    "gap",
    [
        {"b": "no pool line here\n"},
        {"samples": looks_of([(0, 101, 10240)])},
        {"results": {"repetitions": [repetition("A", 0, 20, 100), repetition("B", 100, 120, 200, "failed")]}},
        {"results": {"repetitions": [repetition("A", 0, 20, 100)]}},
    ],
    ids=["no pool in the log", "no looks at B", "B's load failed", "B never ran"],
)
def test_what_could_not_be_read_does_not_fit(gap):
    assert recorded(**gap)["fits"] is False


def test_the_fullest_gpu_counts_and_a_cut_line_is_left_out(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text(json.dumps({"t": 1, "used_mb": {"0": 5, "1": 9}}) + "\n" + '{"t": 2, "used_')
    assert memory.looks(path) == [(1.0, 9.0)]


def test_the_steady_value_is_of_the_load_and_not_of_the_server_being_stopped():
    # the load ends at 40; the repetition only at 100, the cards empty from 45 on as its server is gone
    results = {"repetitions": [repetition(v, 0, 20, 100, took=20) for v in "AB"]}
    samples = looks_of([(0, 45, 20480), (45, 101, 1024)])
    said = recorded(samples=samples, results=results)
    assert (said["steady_gb"], said["without"]["steady_gb"]) == (20.0, 20.0)
    # where a point does not say how long it took, there is no steady value and it does not fit
    for one in results["repetitions"]:
        del one["points"][0]["elapsed_s"]
    said = recorded(samples=samples, results=results)
    assert said["steady_gb"] is None and said["fits"] is False
