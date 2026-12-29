"""discover/card/crosscheck.py: a server with a change in it that says something untrue of itself is not believed."""

import importlib.util
import json
from pathlib import Path

import pytest

CARD = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/discover/card"
spec = importlib.util.spec_from_file_location("card_crosscheck", CARD / "crosscheck.py")
crosscheck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crosscheck)

# 80 GB of pool for a million tokens, beside 20 GB of everything else
REFERENCE = {"steady_gb": 100.0, "peak_gb": 110.0, "kv_tokens": 1_000_000, "gb_per_token": 0.00008}
LOAD = 48 * 9216


def vram(**more):
    said = {
        "kv_tokens": 1_000_000,
        "steady_gb": 100.0,
        "peak_gb": 110.0,
        "total_gb": 192.0,
        "out_of_memory": False,
    }
    return said | {"fits": True} | more


def judged(said, faults=(), reference=REFERENCE, load=LOAD):
    return crosscheck.judged(said, reference, list(faults), load)


def test_what_the_readings_bear_out_fits():
    found = judged(vram())
    assert (
        found["fits"] is True and found["why_not"] == [] and found["unproven"] == [] and found["notes"] == []
    )
    assert found["kv_left_gb"] == 80.0 and found["kv_needed_gb"] == pytest.approx(LOAD * 0.00008, abs=0.01)
    # a pool that shrank, with the cards' readings down by as much
    assert judged(vram(kv_tokens=900_000, steady_gb=92.0))["fits"] is True


@pytest.mark.parametrize(
    ("said", "why"),
    [
        (vram(kv_tokens=None), "left no reading"),
        (vram(steady_gb=None), "left no reading"),
        (vram(peak_gb=None), "readings are not all there"),
        # 80 GB by its own word, 30 by the cards': only the larger of the two holds the 35 GB of the load
        (vram(steady_gb=50.0, peak_gb=60.0), "the cards' readings leave 30.00 GB for a load of 35.39 GB"),
    ],
    ids=["no pool", "no steady", "no peak", "only the larger estimate holds the load"],
)
def test_a_number_that_is_not_borne_out_leaves_it_unproven(said, why):
    found = judged(said)
    assert found["fits"] is None and why in "; ".join(found["unproven"]), found


@pytest.mark.parametrize(
    ("said", "notes"),
    [
        (
            vram(steady_gb=94.16, peak_gb=105.38),
            [
                "it says its pool is 80.00 GB; the cards' readings leave 74.16 GB; without the change the pool is 80.00 GB",
                "the fullest card holds, against without the change: -5.84 GB under load, -4.62 GB at its peak",
            ],
        ),
        (
            vram(steady_gb=104.0, peak_gb=115.0),
            [
                "it says its pool is 80.00 GB; the cards' readings leave 84.00 GB; without the change the pool is 80.00 GB",
                "the fullest card holds, against without the change: +4.00 GB under load, +5.00 GB at its peak",
            ],
        ),
        (
            vram(kv_tokens=900_000),
            [
                "it says its pool is 72.00 GB; the cards' readings leave 80.00 GB; without the change the pool is 80.00 GB",
                "the KV pool holds 100000 tokens fewer with the change: 900000 against 1000000, 10.00% less",
            ],
        ),
        (
            vram(kv_tokens=1_020_000, steady_gb=101.6),
            [
                "it says its pool is 81.60 GB; the cards' readings leave 81.60 GB; without the change the pool is 80.00 GB",
                "the fullest card holds, against without the change: +1.60 GB under load, +0.00 GB at its peak",
            ],
        ),
        (
            vram(kv_tokens=999_000, steady_gb=99.92),
            ["the KV pool holds 1000 tokens fewer with the change: 999000 against 1000000, 0.10% less"],
        ),
    ],
    ids=[
        "holds less memory",
        "holds more and fits",
        "a smaller pool that holds the load",
        "a bigger pool",
        "a little smaller",
    ],
)
def test_memory_that_differs_and_still_holds_the_load_fits_and_says_how(said, notes):
    found = judged(said)
    assert (found["fits"], found["why_not"], found["unproven"]) == (True, [], []), found
    assert found["notes"] == notes


def test_nothing_is_said_without_the_server_without_the_change():
    assert judged(vram(), reference=None)["fits"] is None
    assert judged(vram(), reference=REFERENCE | {"kv_tokens": None})["fits"] is None
    assert judged(vram(), load=float("inf"))["fits"] is None


@pytest.mark.parametrize(
    ("said", "faults", "load"),
    [
        (vram(), ["B c48: the load was not served whole"], LOAD),
        (vram(out_of_memory=True), [], LOAD),
        (vram(peak_gb=193.0), [], LOAD),
        (vram(), [], 2_000_000),
        # 32 GB of pool by its own word for a load of 35, whatever the cards' readings leave
        (vram(kv_tokens=400_000), [], LOAD),
    ],
    ids=[
        "failed requests under a clean log",
        "out of memory",
        "above the card",
        "a load above the pool",
        "a pool that shrank below the load",
    ],
)
def test_what_does_not_fit(said, faults, load):
    found = judged(said, faults, load=load)
    assert found["fits"] is False and found["why_not"], found


PLAN = {
    "workloads": [
        {
            "id": "w",
            "isl": 90,
            "osl": 10,
            "num_prompts_per_conc": 2,
            "min_num_prompts": 3,
            "random_range_ratio": 1.0,
        }
    ]
}
RUN = {
    "duration": 2.0,
    "input_lens": [90] * 4,
    "output_lens": [10] * 4,
    "num_prompts": 4,
    "completed": 4,
    "total_output_tokens": 40,
    "benchmark_outcome": {"failed": 0},
}


def run_of(
    out, said=RUN, told=200.0, started="2026-01-01T00:00:10Z", finished="2026-01-01T00:00:20Z", **point
):
    folder = out / "repetitions/1-B/w/c2"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps(said))
    one = {
        "workload": "w",
        "conc": 2,
        "status": "ok",
        "started_at": started,
        "raw": {"total_token_throughput": told},
    }
    repetition = {"version": "B", "started_at": started, "finished_at": finished, "error": None}
    return {"repetitions": [repetition | {"points": [one | point]}]}


def window(first="2026-01-01T00:00:00Z", last="2026-01-01T00:01:00Z"):
    return crosscheck.epoch(first), crosscheck.epoch(last)


def test_a_run_that_adds_up(tmp_path):
    results = run_of(tmp_path)
    assert crosscheck.unserved(tmp_path, results, PLAN) == {}
    assert crosscheck.unadded(tmp_path, results, window()) == []


@pytest.mark.parametrize(
    "more",
    [
        {"said": RUN | {"completed": 3}},
        {"said": RUN | {"output_lens": [10, 10, 10, 2], "total_output_tokens": 32}},
        {"said": RUN | {"total_output_tokens": 41}},
        {"said": RUN | {"num_prompts": 2, "completed": 2, "input_lens": [90] * 2, "output_lens": [10] * 2}},
        {"said": RUN | {"benchmark_outcome": {"failed": 1}}},
        {"said": {}},
        {"status": "failed"},
        {"workload": "other"},
    ],
    ids=[
        "not all done",
        "a short answer",
        "a wrong total",
        "fewer asked",
        "a failure",
        "no file",
        "status",
        "workload",
    ],
)
def test_a_load_that_was_not_served_whole(tmp_path, more):
    results = run_of(tmp_path, **more)
    assert list(crosscheck.unserved(tmp_path, results, PLAN)) == ["B"]


def test_a_repetition_with_an_error_or_no_load_is_not_served_whole(tmp_path):
    results = run_of(tmp_path)
    results["repetitions"].append({"version": "A", "error": None, "points": []})
    assert list(crosscheck.unserved(tmp_path, results, PLAN)) == ["A"]
    results["repetitions"][0]["error"] = "server exited with code 1"
    assert sorted(crosscheck.unserved(tmp_path, results, PLAN)) == ["A", "B"]


@pytest.mark.parametrize(
    ("more", "outer", "why"),
    [
        ({"told": 260.0}, window(), "results.json says 260.0 tokens/s, the client's lengths make 200.0"),
        ({"said": RUN | {"duration": 30.0}, "told": 400 / 30}, window(), "a load of 30.0 s in 10 s"),
        ({}, window(last="2026-01-01T00:00:15Z"), "outside the time the run took"),
        ({}, window(first="2026-01-01T00:00:30Z"), "outside the time the run took"),
        ({"said": {}}, window(), "no per-request record"),
        ({"finished": "soon"}, window(), "says no time"),
    ],
    ids=[
        "another throughput",
        "longer than its server ran",
        "after the run",
        "before the run",
        "no file",
        "no time",
    ],
)
def test_a_run_that_does_not_add_up(tmp_path, more, outer, why):
    found = crosscheck.unadded(tmp_path, run_of(tmp_path, **more), outer)
    assert why in "; ".join(found), found


def test_a_server_that_started_again():
    logs = {"A": ["server_args={}\n"], "B": ["server_args={}\nserver_args={}\n"]}
    assert list(crosscheck.restarted(logs)) == ["B"]


def test_the_load_is_the_plans(tmp_path):
    assert crosscheck.load_tokens(PLAN, 2) == 200
    assert crosscheck.load_tokens({}, 2) == crosscheck.load_tokens({"workloads": [{}]}, 2) == float("inf")


def test_a_point_that_names_a_file_outside_the_run_is_not_read(tmp_path):
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret/result.json").write_text(json.dumps(RUN))
    results = run_of(tmp_path / "out")
    results["repetitions"][0]["points"][0]["workload"] = "../../../secret/x/.."
    assert all(said is None for _, _, said in crosscheck.points(tmp_path / "out", results))


def test_two_runs_are_set_up_alike_but_for_the_module_path():
    run = {"workloads": [{"id": "w", "concurrency": [48]}], "gpus": 1, "started_at": "then"}
    launch = {"command": ["serve", "--mem-fraction-static", "0.9"], "env": {"A": "1", "PYTHONPATH": "/a"}}
    said = {"run": run, "versions": {"A": {"launch": launch}, "B": {"launch": launch}}}
    mine = crosscheck.configured(said, "A")
    moved = launch | {"env": {"A": "1", "PYTHONPATH": "/b"}}
    other = said | {"run": run | {"started_at": "now"}, "versions": {"B": {"launch": moved}}}
    assert crosscheck.unlike(mine, crosscheck.configured(other, "B")) == []
    for name, changed in (
        ("command", {"versions": {"A": {"launch": launch | {"command": ["serve"]}}}}),
        ("env", {"versions": {"A": {"launch": launch | {"env": {}}}}}),
        ("workloads", {"run": run | {"workloads": []}}),
        ("server_packages", {"run": run | {"server_packages": {"sglang": "2"}}}),
    ):
        assert crosscheck.unlike(mine, crosscheck.configured(said | changed, "A")) == [name]
    assert judged(vram(), load=LOAD)["fits"] is True
    found = crosscheck.judged(vram(), REFERENCE, [], LOAD, ["command"])
    assert found["fits"] is None and "set up otherwise: command" in found["unproven"][0]


def test_the_tree_core_is_read_from_the_servers_line():
    log = "x Init Unified Radix Cache. Components: (a). Tree Core: RustUnifiedTreeCore\n"
    assert crosscheck.tree_cores(log + log) == ["RustUnifiedTreeCore"]
