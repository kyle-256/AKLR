# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The workload interface, on fake checkouts, servers and clients."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
import yaml
from e2e_perf import model_config
from e2e_perf.runtime import switches
from workload import __main__ as cli
from workload import definition, measure, prefill_graphs, profile, profile_vllm, served, version

from tests.benchmarks import fake_serving

ROOT = Path(__file__).parents[2]
WORKLOAD = "dsv41flash-fp4-tp4/mi355x/sglang/8k1k"
KERNEL = "aklr/plugins/sglang/models/toy/impls/triton/toy_n8/0123456789abcdef.json"
KERNEL_HASH = version.kernel_hash(
    {"entry_point": "k.py::run", "sources": [{"path": "k.py", "content": "new"}]}
)
SERVED = (
    f"W [aklr op] pid=7 contract=toy@1.0 scenario=toy_n8 point=n=8, m=2 result=served "
    f"kernel=triton:toy_n8:{KERNEL_HASH} reason=-"
)
FALLBACK = "W [aklr op] pid=7 contract=toy@1.0 scenario=toy_n8 point=n=9, m=2 result=fallback kernel=- reason=not_measured"


def write_json(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def schema(measured=False, source="new") -> dict:
    workload = {"axes": {"n": 8}, **({"accuracy": "passed", "speedup": 1.5} if measured else {})}
    kernel = {"entry_point": "k.py::run", "sources": [{"path": "k.py", "content": source}]}
    return {"contract_id": "toy@1.0", "name": "toy_n8", "workloads": [workload], "kernel": kernel}


def make_checkout(root: Path) -> Path:
    """An AKLR checkout with the packages its entry points name, and one unmeasured kernel."""
    for package in (
        "aklr",
        "aklr/plugins",
        "aklr/plugins/sglang",
        "aklr/plugins/vllm",
        "aklr/plugins/aiter",
        "aklr/plugins/aiter/provider",
    ):
        (root / package).mkdir(parents=True)
        (root / package / "__init__.py").write_text("def register(): pass\ndef provider(): pass\n")
    (root / "pyproject.toml").write_text(
        '[project]\nname = "aklr"\ndependencies = ["pytest>=1"]\n'
        '[project.entry-points."sglang.srt.plugins"]\naklr = "aklr.plugins.sglang:register"\n'
        '[project.entry-points."vllm.general_plugins"]\naklr = "aklr.plugins.vllm:register"\n'
        '[project.entry-points."aiter.plugins"]\naklr = "aklr.plugins.aiter.provider:provider"\n'
    )
    (root / "stack.json").write_text((ROOT / "stack.json").read_text())
    write_json(root / KERNEL, schema())
    return root


@pytest.fixture
def versions(tmp_path):
    """Version files: `old` without new kernels, `new` with one and its measurements."""
    write_json(tmp_path / "measured" / KERNEL, schema(measured=True))
    old = {"checkout": str(make_checkout(tmp_path / "old"))}
    new = {
        "checkout": str(make_checkout(tmp_path / "new")),
        "measured": str(tmp_path / "measured"),
        "new_kernels": [KERNEL],
    }
    return {"old": write_json(tmp_path / "old.json", old), "new": write_json(tmp_path / "new.json", new)}


@pytest.fixture
def host(tmp_path, monkeypatch):
    fake = fake_serving.install(tmp_path / "host", monkeypatch)
    load_recipe = model_config.load_recipe

    def quick_recipe(group):
        recipe = load_recipe(group)
        recipe["runtime"].update(ready_timeout_s=30, poll_s=0.05)
        recipe["launch"]["env"]["FAKE_SERVER"] = json.dumps(fake.server_options)
        return recipe

    fake.server_options = {"trace": [SERVED, FALLBACK]}
    monkeypatch.setattr("e2e_perf.plan.load_recipe", quick_recipe)
    return fake


def run(tmp_path, command, *args):
    """(exit code, results.json or None) of one command at concurrency 48."""
    out = tmp_path / "out"
    code = cli.main(
        [command, "--workload", WORKLOAD, "--concurrency", "48", "--out", str(out), *map(str, args)]
    )
    results = out / "results.json"
    return code, json.loads(results.read_text()) if results.exists() else None


# The definition and what may be changed in it.


def test_show_prints_the_recipes_launch_with_aklr_on(capsys):
    assert cli.main(["show", "--workload", WORKLOAD]) == 0
    shown = json.loads(capsys.readouterr().out)
    (group,) = model_config.groups(model_config.load_config(), "dsv41flash-fp4-tp4", "sglang")
    recipe = model_config.load_recipe(group)
    assert shown["launch"]["command"] == recipe["launch"]["command"]
    assert shown["launch"]["env"] == {**recipe["launch"]["env"], **switches("sglang", "enabled")}
    assert shown["parameters"]["concurrency"] == [1, 2, 8, 16, 48]
    assert shown["parameters"]["overrides"] == {}
    assert shown["definition"]["workloads"][0]["isl"] == 8192


@pytest.mark.parametrize(
    "args, message",
    [
        (["--workload", "nope"], WORKLOAD),
        (["--workload", WORKLOAD, "--concurrency", "49"], "1, 2, 8, 16, 48"),
    ],
)
def test_an_unknown_workload_or_concurrency_is_refused_with_the_known_ones(capsys, args, message):
    assert cli.main(["show", *args]) == cli.EXIT_CODES["refused"]
    assert message in capsys.readouterr().err


def show_overrides(tmp_path, capsys, overrides, grant):
    checkout = make_checkout(tmp_path / "checkout")
    path = write_json(tmp_path / "version.json", {"checkout": str(checkout), "overrides": overrides})
    args = ["show", "--workload", WORKLOAD, "--version", str(path)]
    if grant is not None:
        args += ["--grant", str(write_json(tmp_path / "grant.json", grant))]
    code = cli.main(args)
    captured = capsys.readouterr()
    return code, captured.err if code else json.loads(captured.out)["launch"]


def test_granted_overrides_change_only_what_they_name(tmp_path, capsys):
    grant = {
        "arguments": {
            "mem-fraction-static": ["0.88", "0.9"],
            "chunked-prefill-size": ["8192"],
            "disable-radix-cache": ["on", "off"],
        },
        "env": {"SGLANG_USE_ROCM700A": ["1"]},
    }
    overrides = {
        "mem-fraction-static": "0.9",
        "chunked-prefill-size": "8192",
        "disable-radix-cache": "off",
        "SGLANG_USE_ROCM700A": "1",
    }
    code, launch = show_overrides(tmp_path, capsys, overrides, grant)
    assert code == 0
    command = launch["command"]
    assert command[command.index("--mem-fraction-static") + 1] == "0.9"
    assert command[-2:] == ["--chunked-prefill-size", "8192"]
    assert "--disable-radix-cache" not in command and "--watchdog-timeout" in command
    assert launch["env"]["SGLANG_USE_ROCM700A"] == "1"


@pytest.mark.parametrize(
    "overrides, grant, message",
    [
        ({"mem-fraction-static": "0.9"}, None, "not granted"),
        ({"mem-fraction-static": "0.95"}, {"arguments": {"mem-fraction-static": ["0.9"]}}, "0.9"),
        ({"NEW_ENV": "1"}, {"arguments": {"mem-fraction-static": ["0.9"]}}, "not granted"),
        ({}, {"arguments": {"model-path": ["/other"]}}, "model-path"),
        ({}, {"arguments": {"tp": ["8"]}}, "tp"),
        ({}, {"env": {"AKLR_DISABLE": ["1"]}}, "AKLR_DISABLE"),
        ({}, {"environment": {}}, "environment"),
    ],
)
def test_an_override_outside_the_grant_is_refused(tmp_path, capsys, overrides, grant, message):
    code, error = show_overrides(tmp_path, capsys, overrides, grant)
    assert code == cli.EXIT_CODES["refused"]
    assert message in error


# Versions.


def test_a_kernel_hash_is_the_one_aklr_logs():
    spec = pytest.importorskip("aklr.core.contract.spec")
    path = next((ROOT / "aklr/plugins/sglang/models/deepseek_v41/impls/triton").glob("*/*.json"))
    kernel = json.loads(path.read_text())["kernel"]
    assert version.kernel_hash(kernel) == spec.KernelSpec.model_validate(kernel).content_hash[:12]


def test_a_version_replaces_the_installed_aklr_and_its_entry_points(tmp_path, versions):
    installed = version.load(versions["old"], "A").link(tmp_path / "installed")
    selected = version.load(versions["new"], "B")
    path = selected.link(tmp_path / "links")
    loaded = version.loaded(selected, "sglang", {"PYTHONPATH": f"{path}:{installed}"})
    checkout = tmp_path / "new"
    assert loaded["aklr"] == str(checkout / "aklr/__init__.py")
    assert loaded["entry_points"] == {
        "sglang.srt.plugins": str(checkout / "aklr/plugins/sglang/__init__.py"),
        "aiter.plugins": str(checkout / "aklr/plugins/aiter/provider/__init__.py"),
    }
    with pytest.raises(RuntimeError, match="loads AKLR from"):
        version.loaded(selected, "sglang", {"PYTHONPATH": f"{installed}:{path}"})


def test_a_version_whose_dependencies_the_image_lacks_is_refused(tmp_path, versions):
    project = tmp_path / "new" / "pyproject.toml"
    project.write_text(project.read_text().replace("pytest>=1", "pytest>=9999"))
    selected = version.load(versions["new"], "A")
    with pytest.raises(RuntimeError, match="pytest>=9999"):
        version.loaded(selected, "sglang", {"PYTHONPATH": str(selected.link(tmp_path / "links"))})


def test_a_version_records_its_sources_and_measurements(tmp_path, versions):
    before = version.load(versions["new"], "A").identity()
    (tmp_path / "new/aklr/__init__.py").write_text("changed = 1\n")
    after = version.load(versions["new"], "A").identity()
    assert before["measured_digest"] == after["measured_digest"] and len(before["measured_digest"]) == 64
    assert before["aklr_digest"] != after["aklr_digest"]


def remove_measurement(root):
    (root / "measured" / KERNEL).unlink()


def leave_unmeasured(root):
    write_json(root / "measured" / KERNEL, schema())


def measure_another_kernel(root):
    write_json(root / "measured" / KERNEL, schema(measured=True, source="other"))


def measure_a_missing_kernel(root):
    write_json(root / "measured" / KERNEL.replace("0123", "4567"), schema(measured=True))


def use_another_image(root):
    stack = json.loads((root / "new/stack.json").read_text())
    write_json(root / "new/stack.json", {**stack, "sglang_image": "other@sha256:" + "0" * 64})


@pytest.mark.parametrize(
    "change, message",
    [
        (remove_measurement, "no measured schema"),
        (leave_unmeasured, "no measured schema"),
        (measure_another_kernel, "another kernel"),
        (measure_a_missing_kernel, "does not hold"),
        (use_another_image, "sglang_image"),
    ],
)
def test_a_version_that_would_silently_serve_something_else_is_refused(
    tmp_path, versions, host, capsys, change, message
):
    change(tmp_path)
    for command in ("measure", "profile", "served"):
        code, results = run(tmp_path, command, "--version", versions["new"])
        assert (code, results) == (cli.EXIT_CODES["refused"], None)
        assert message in capsys.readouterr().err
    assert host.servers == []


# Measuring.


def test_two_versions_alternate_on_their_own_servers(tmp_path, versions, host):
    old, fast, faster, older = ({"total_token_throughput": 4000.0 + step} for step in (0, 800, 880, 40))
    host.set_client(old, fast, faster, older)
    code, results = run(
        tmp_path, "measure", "--version", versions["old"], "--version", versions["new"], "--repeats", "2"
    )
    assert (code, results["outcome"], results["error"]) == (0, "measured", None)
    assert [repetition["version"] for repetition in results["repetitions"]] == ["A", "B", "B", "A"]
    point = results["repetitions"][1]["points"][0]
    assert point["raw"]["total_token_throughput"] == 4800.0 and point["raw"]["p90_ttft_ms"] == 500.0
    # the served check of A and of B, then the four repetitions
    first, second, *servers = host.servers
    assert first["env"]["AKLR_TRACE"] == second["env"]["AKLR_TRACE"] == "all"
    assert all("AKLR_TRACE" not in server["env"] for server in servers)
    assert all(server["env"]["AKLR_DISABLE"] == "0" for server in servers)
    assert [server["env"].get("AKLR_MEASURED_DIR") for server in servers] == [
        None,
        str(tmp_path / "measured"),
        str(tmp_path / "measured"),
        None,
    ]
    assert len({tuple(server["argv"][:-1]) for server in host.servers}) == 1
    throughput = results["comparison"]["48"]["total_token_throughput"]
    assert throughput["A"] == 4020.0 and throughput["B"] == 4840.0
    assert throughput["change"] == pytest.approx(4840 / 4020 - 1)
    assert throughput["noise"] == pytest.approx(80 / 4840)
    run_record = results["run"]
    assert run_record["weights"]["revision"] == "abc123" and run_record["hardware"]["devices"]
    assert run_record["image"]["run"].startswith("lmsysorg/sglang:")
    recorded = results["versions"]["B"]
    assert recorded["loaded"]["aklr"].startswith(str(tmp_path / "new"))
    assert recorded["launch"]["env"]["AKLR_MEASURED_DIR"] == str(tmp_path / "measured")


def test_the_server_gets_exactly_what_show_prints(tmp_path, versions, host, capsys):
    assert cli.main(["show", "--workload", WORKLOAD, "--version", str(versions["new"])]) == 0
    shown = json.loads(capsys.readouterr().out)["launch"]
    assert run(tmp_path, "measure", "--version", versions["new"])[0] == 0
    started = host.servers[-1]
    port = started["argv"][-1]
    model = started["argv"][started["argv"].index("--model-path") + 1]
    known = {"${E2E_PORT}": port, "${E2E_MODEL_PATH}": model}
    assert [known.get(arg, arg) for arg in shown["command"]] == started["argv"]
    work = str(tmp_path / "out/work")
    for name, value in shown["env"].items():
        assert started["env"][name] == value.replace("${WORK}", work)


def test_an_expected_kernel_that_is_not_served_makes_the_run_invalid(tmp_path, versions, host):
    host.server_options["trace"] = [FALLBACK]
    code, results = run(tmp_path, "measure", "--version", versions["old"], "--version", versions["new"])
    assert (code, results["outcome"]) == (cli.EXIT_CODES["invalid"], "invalid")
    assert results["repetitions"] == [] and results["comparison"] is None
    assert KERNEL in results["error"] and "not_measured" in results["error"]


def test_a_failed_point_fails_the_run(tmp_path, versions, host):
    host.set_client({"total_token_throughput": 4000.0, "completed": 1})
    code, results = run(tmp_path, "measure", "--version", versions["old"])
    assert (code, results["outcome"]) == (cli.EXIT_CODES["failed"], "failed")
    assert "requests completed" in results["error"]


def repetition(label, throughput, ttft=500.0):
    raw = {"total_token_throughput": throughput, "p90_ttft_ms": ttft, "p90_tpot_ms": 20.0}
    return {"version": label, "points": [{"conc": 48, "status": "ok", "raw": raw}]}


def test_one_version_reports_its_noise_and_one_pair_its_change():
    alone = measure.compare([repetition("A", 100.0), repetition("A", 104.0)])["48"]["total_token_throughput"]
    assert alone["change"] is None and alone["noise"] == pytest.approx(4 / 102)
    pair = measure.compare([repetition("A", 100.0), repetition("B", 90.0, ttft=550.0)])["48"]
    assert pair["total_token_throughput"]["change"] == pytest.approx(-0.1)
    assert pair["total_token_throughput"]["noise"] is None
    assert pair["p90_ttft_ms"]["change"] == pytest.approx(0.1)
    assert pair["total_token_throughput"]["higher_is_better"] and not pair["p90_ttft_ms"]["higher_is_better"]


# What the versions serve.


def test_served_lists_every_served_call_and_every_fallback(tmp_path, versions, host):
    code, results = run(tmp_path, "served", "--version", versions["new"])
    assert (code, results["outcome"]) == (0, "served")
    report = json.loads((tmp_path / "out/served.json").read_text())["A"]
    assert [call["point"] for call in report["served"]] == ["n=8, m=2"]
    assert [(call["point"], call["reason"]) for call in report["fallbacks"]] == [("n=9, m=2", "not_measured")]
    (expected,) = report["expected"]
    assert expected["served"] is True and expected["kernel"] == KERNEL_HASH
    assert expected["fallbacks"] == {"not_measured": ["n=9, m=2"]}


def test_calls_logged_by_several_ranks_are_one_call(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("\n".join([SERVED, SERVED.replace("pid=7", "pid=8"), "unrelated"]))
    (call,) = served.read_calls(log)
    assert call["processes"] == 2 and call["kernel"].endswith(KERNEL_HASH)


def test_a_route_that_the_engine_called_is_listed_once(tmp_path):
    line = "W [aklr plugin] pid=%d framework=sglang target=sglang.a.f route=toy result=fallback reason=out_of_contract"
    log = tmp_path / "server.log"
    log.write_text("\n".join([line % 7, SERVED, line % 8]))
    (route,) = served.read_routes(log)
    assert route == {
        "target": "sglang.a.f",
        "route": "toy",
        "result": "fallback",
        "reason": "out_of_contract",
    }


def test_an_op_the_run_never_reached_is_named(tmp_path):
    kernel = {"path": KERNEL, "contract": "toy@1.0", "kernel": KERNEL_HASH}
    (judged,) = served.judge([], [kernel])
    assert judged["served"] is False
    assert "no call reached toy@1.0" in served.why_not_served(judged)


def test_another_kernel_serving_the_call_is_named(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(SERVED.replace(KERNEL_HASH, "f" * 12))
    kernel = {"path": KERNEL, "contract": "toy@1.0", "kernel": KERNEL_HASH}
    (judged,) = served.judge(served.read_calls(log), [kernel])
    assert judged["served"] is False
    assert f"triton:toy_n8:{'f' * 12} served n=8, m=2" in served.why_not_served(judged)


# Profiling.


@pytest.mark.parametrize(
    "options, waves", [((), profile.WAVES_BEFORE_WINDOW), (("--waves-before-window", "5"), 5)]
)
def test_a_profile_captures_both_phases_of_every_rank_under_load(
    tmp_path, versions, host, monkeypatch, options, waves
):
    options = (*options, "--route-record", "--keep-sources")
    host.set_client(point_s=30)
    # what the image's environment imports: stand-ins for the engine and AITER, the latter with a compiled file too
    site = tmp_path / "site"
    for name, held in (("sglang", ["__init__.py"]), ("aiter", ["__init__.py", "ops/gemm.py", "ops/lib.so"])):
        for file in held:
            (site / name / file).parent.mkdir(parents=True, exist_ok=True)
            (site / name / file).touch()
    monkeypatch.setattr(
        "e2e_perf.runtime.execution_identity",
        lambda plan: ({"image_id": "sha256:1"}, {"PYTHONPATH": str(site)}),
    )
    # a wave of the dry run is said to take 1000 s, and the wait for the window is noted and not slept
    real_dry_run, real_sleep, waited = profile.dry_run, time.sleep, []

    def timed(plan, server, host_entry, workload, conc, out, record):
        real_dry_run(plan, server, host_entry, workload, conc, out, record)
        record["dry_run_s"] = 1000.0 * workload["dry_run_prompts_per_conc"]

    monkeypatch.setattr(profile, "dry_run", timed)
    monkeypatch.setattr(profile.time, "sleep", lambda s: waited.append(s) if s >= 100 else real_sleep(s))
    tool = tmp_path / "TraceLens/TraceLens/TraceUtils/generic_shape_profiler"
    tool.mkdir(parents=True)
    (tool / "sitecustomize.py").touch()
    code, results = run(
        tmp_path,
        "profile",
        "--version",
        versions["new"],
        "--tracelens",
        tmp_path / "TraceLens",
        *options,
    )
    assert (code, results["outcome"], results["error"]) == (0, "captured", None)
    assert waited == [1000.0 * waves] and results["capture"]["waves_before_window"] == waves
    (server,) = host.servers
    assert server["argv"][-1] == "--enable-profile-cuda-graph"
    assert server["env"]["PS_ROUTE_ATTRS_DIR"] == str(tmp_path / "out/route_attrs")
    traces = str(tmp_path / "out/traces")
    assert server["env"]["SGLANG_TORCH_PROFILER_DIR"] == traces
    assert server["env"]["SGLANG_GRAPH_BATCH_CAPTURE"] == "1"
    assert server["env"]["TRACELENS_SHAPE_DISCOVERY"] == "1"
    assert server["env"]["PS_PROCESS_RECORD_DIR"] == str(tmp_path / "out/processes")
    assert server["env"]["PS_CAPTURE_STACKS_DIR"] == str(tmp_path / "out/capture_stacks")
    assert server["env"]["PS_PREFILL_CAPTURE_DIR"] == str(tmp_path / "out/prefill_capture_raw")
    # our probes' sitecustomize first: each runs the next, the shape tool's last
    hooks = (profile.ROUTE_PROBE, profile.PROCESS_RECORD, profile.STACK_PROBE, profile.PREFILL_PROBE, tool)
    assert server["env"]["PYTHONPATH"].startswith(":".join(map(str, hooks)) + ":")
    prefill, stop, decode, _ = host.posts
    assert (prefill["path"], stop["path"]) == ("/start_profile", "/stop_profile")
    assert (decode["body"]["profile_id"], decode["body"]["num_steps"]) == ("decode", 16)
    assert prefill["body"] == {
        "output_dir": traces,
        "profile_id": "prefill",
        "num_steps": 4,
        "activities": ["CPU", "GPU"],
        "with_stack": True,
        "record_shapes": True,
        "detailed_annotations": True,
        "merge_profiles": False,
    }
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    captured = [(trace["phase"], trace["rank"]) for trace in manifest["traces"]]
    assert captured == [(phase, rank) for phase in ("prefill", "decode") for rank in range(4)]
    assert all(trace["bytes"] and trace["kernels"] == 3 for trace in manifest["traces"])
    assert [trace["steps"] for trace in manifest["traces"][3:5]] == [{"EXTEND": 4}, {"DECODE": 16}]
    assert [window["steps"] for window in manifest["windows"]] == [4, 16] and manifest[
        "requests_in_flight"
    ] == 48
    assert [Path(trace["file"]).parts[0] for trace in manifest["graph_captures"]] == ["traces"] * 4
    stacks = manifest["capture_stacks"]
    assert [(one["ranks"], one["by"]) for one in stacks["processes"]] == [
        ([n], {"thread": 1}) for n in range(4)
    ]
    assert (stacks["asked"], stacks["missing"]) == ("thread", [])
    assert manifest["switches"]["AKLR_AITER_PLUGIN"] == "1" and manifest["switches"]["AKLR_DISABLE"] == "0"
    assert manifest["sources"] == {"sglang": "sources/sglang", "aiter": "sources/aiter"}
    assert json.loads((tmp_path / "out/sources.json").read_text()) == manifest["sources"]
    kept = (tmp_path / "out/sources/aiter").rglob("*.*")
    assert sorted(str(p.relative_to(tmp_path / "out/sources/aiter")) for p in kept) == [
        "aiter/__init__.py",
        "aiter/ops/gemm.py",
    ]
    assert "repetitions" not in results


def test_a_profile_asks_the_server_for_nothing_new_unless_told_to(tmp_path, versions, host):
    """The server's environment, arguments and requests of a plain profile: the probe and the sources are asked for."""
    host.set_client(point_s=30)
    tool = tmp_path / "TraceLens/TraceLens/TraceUtils/generic_shape_profiler"
    tool.mkdir(parents=True)
    (tool / "sitecustomize.py").touch()
    code, results = run(
        tmp_path, "profile", "--version", versions["new"], "--tracelens", tmp_path / "TraceLens"
    )
    assert (code, results["outcome"], results["error"]) == (0, "captured", None)
    traces = str(tmp_path / "out/traces")
    assert results["capture"]["env"] == {
        "SGLANG_TORCH_PROFILER_DIR": traces,
        "SGLANG_GRAPH_BATCH_CAPTURE": "1",
        "PS_PREFILL_CAPTURE_DIR": str(tmp_path / "out/prefill_capture_raw"),
        "PS_PREFILL_CAPTURE_BUDGET_S": "120",
        "TRACELENS_SHAPE_DISCOVERY": "1",
        "PS_CAPTURE_STACKS_DIR": str(tmp_path / "out/capture_stacks"),
        "PYTHONPATH": f"{profile.STACK_PROBE}:{profile.PREFILL_PROBE}:{tool}",
    }
    assert results["capture"]["arguments"] == ["--enable-profile-cuda-graph"]
    assert results["capture"]["request"] == {
        "output_dir": traces,
        "activities": ["CPU", "GPU"],
        "with_stack": True,
        "record_shapes": True,
        "detailed_annotations": True,
        "merge_profiles": False,
    }
    (server,) = host.servers
    assert not {"PS_ROUTE_ATTRS_DIR", "PS_PROCESS_RECORD_DIR"} & set(server["env"])
    assert str(profile.ROUTE_PROBE) not in server["env"]["PYTHONPATH"]
    assert str(profile.PROCESS_RECORD) not in server["env"]["PYTHONPATH"]
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert "sources" not in manifest and manifest["switches"]["AKLR_AITER_PLUGIN"] == "1"
    assert manifest["prefill_graph_captures"]["status"] == "not needed"
    assert not (tmp_path / "out/sources").exists() and not (tmp_path / "out/sources.json").exists()


@pytest.mark.parametrize("command", ["measure", "served"])
def test_only_a_profile_that_asks_mounts_the_route_probe(tmp_path, versions, host, command):
    code, _ = run(tmp_path, command, "--version", versions["new"])
    assert code == 0 and host.servers
    for server in host.servers:
        assert not {"PS_ROUTE_ATTRS_DIR", "PS_PROCESS_RECORD_DIR"} & set(server["env"])
        assert str(profile.ROUTE_PROBE) not in server["env"].get("PYTHONPATH", "")
        assert str(profile.PROCESS_RECORD) not in server["env"].get("PYTHONPATH", "")
        assert str(profile.PREFILL_PROBE) not in server["env"].get("PYTHONPATH", "")
        assert "PS_PREFILL_CAPTURE_DIR" not in server["env"]


def test_a_profile_fails_when_one_process_says_nothing_of_its_captures(tmp_path, versions, host):
    host.set_client(point_s=30)
    host.server_options["silent_rank"] = 3
    code, results = run(tmp_path, "profile", "--version", versions["new"])
    assert (code != 0, results["outcome"]) == (True, "failed")
    assert results["error"].startswith(
        "rank 3: the stack probe reported nothing of 1 of its 1 graph captures"
    )
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert [one["ranks"] for one in manifest["capture_stacks"]["processes"]] == [[0], [1], [2]]


def test_a_capture_without_stacks_is_set_aside_and_fails_only_a_run_that_needs_it(tmp_path, versions, host):
    host.set_client(point_s=30)
    host.server_options["graph_sizes"] = [1, 2]
    host.server_options["refused_files"] = ["DecodeCudaGraphRunner_bs_1_rank3.json.gz"]
    code, results = run(tmp_path, "profile", "--version", versions["new"])
    # one of the eight captures of its kind is more than a tenth
    assert (code != 0, results["outcome"]) == (True, "failed")
    assert results["error"].startswith("1 of the 8 captures of DecodeCudaGraphRunner have no Python stacks")
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    # only rank 3's capture was refused, and the graph goes with every rank's
    moved = [f"DecodeCudaGraphRunner_bs_1_rank{rank}.json.gz" for rank in range(4)]
    assert [(one["file"], one["refused"]) for one in manifest["capture_stacks"]["refused"]] == [
        (name, name == moved[3]) for name in moved
    ]
    assert all((tmp_path / "out/traces/capture_stacks_refused" / name).is_file() for name in moved)
    assert [one["file"] for one in manifest["graph_captures"]] == [
        f"traces/graph_capture_profile/DecodeCudaGraphRunner_bs_2_rank{rank}.json.gz" for rank in range(4)
    ]


def test_a_profile_asked_for_torchs_stacks_mounts_no_stack_probe(tmp_path, versions, host):
    host.set_client(point_s=30)
    code, results = run(tmp_path, "profile", "--version", versions["new"], "--capture-stacks", "torch")
    assert (code, results["outcome"], results["error"]) == (0, "captured", None)
    (server,) = host.servers
    assert "PS_CAPTURE_STACKS_DIR" not in server["env"]
    assert str(profile.STACK_PROBE) not in server["env"].get("PYTHONPATH", "")
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert manifest["capture_stacks"]["asked"] == "torch" and not manifest["capture_stacks"]["processes"]


def test_a_profile_of_the_steps_times_alone_leaves_off_what_slows_the_engine(tmp_path, versions, host):
    host.set_client(point_s=30)
    code, results = run(tmp_path, "profile", "--version", versions["new"], "--timing-only", "--keep-sources")
    assert (code, results["outcome"], results["error"]) == (0, "captured", None)
    (server,) = host.servers
    assert "--enable-profile-cuda-graph" not in server["argv"]
    probes = {
        "SGLANG_GRAPH_BATCH_CAPTURE",
        "PS_ROUTE_ATTRS_DIR",
        "PS_PROCESS_RECORD_DIR",
        "PS_CAPTURE_STACKS_DIR",
    }
    assert not probes & set(server["env"])
    assert str(profile.ROUTE_PROBE) not in server["env"].get("PYTHONPATH", "")
    assert results["capture"]["arguments"] in ([], ())
    # nothing is added to the server whose steps are only timed: not the prefill graphs' probe either
    assert results["capture"]["env"] == {"SGLANG_TORCH_PROFILER_DIR": str(tmp_path / "out/traces")}
    assert "PS_PREFILL_CAPTURE_DIR" not in server["env"]
    assert str(profile.PREFILL_PROBE) not in server["env"]["PYTHONPATH"]
    assert "prefill_graph_captures" not in json.loads((tmp_path / "out/manifest.json").read_text())
    for window in (host.posts[0], host.posts[2]):
        body = window["body"]
        assert (body["with_stack"], body["record_shapes"]) == (False, False)
        assert body["detailed_annotations"]


@pytest.mark.parametrize("asked", [("--tracelens", "TraceLens"), ("--route-record",)])
def test_the_steps_times_alone_record_no_shapes_and_mount_no_probe(tmp_path, versions, host, asked):
    code, _ = run(tmp_path, "profile", "--version", versions["new"], "--timing-only", *asked)
    assert code == cli.EXIT_CODES["refused"]
    assert not host.servers


@pytest.mark.parametrize(
    "options, message",
    [({"kernels": 0}, "no GPU kernel"), ({"running": 3}, "concurrency")],
)
def test_a_profile_that_missed_the_load_or_the_gpu_fails(
    tmp_path, versions, host, monkeypatch, options, message
):
    monkeypatch.setattr("workload.profile.LOAD_TIMEOUT_S", 0.3)
    host.set_client(point_s=30)
    host.server_options.update(options)
    code, results = run(tmp_path, "profile", "--version", versions["old"])
    assert (code, results["outcome"]) == (cli.EXIT_CODES["failed"], "failed")
    assert message in results["error"]


def test_a_prefill_graph_without_a_capture_fails_the_profile_and_says_why(tmp_path, versions, host):
    host.set_client(point_s=30)
    host.server_options.update({"replay": True})
    code, results = run(tmp_path, "profile", "--version", versions["new"])
    assert (code, results["outcome"]) == (cli.EXIT_CODES["failed"], "failed")
    assert f"prefill graph capture: {prefill_graphs.NOTHING_SAID}" in results["error"]
    record = json.loads((tmp_path / "out/manifest.json").read_text())["prefill_graph_captures"]
    assert record["status"] == "failed"
    assert any(
        "graph replays of EXTEND steps (1 kernels) have no capture" in line for line in record["problems"]
    )


def test_the_time_of_the_prefill_graphs_traces_is_the_commands(tmp_path, versions, host):
    host.set_client(point_s=30)
    code, results = run(tmp_path, "profile", "--version", versions["new"], "--prefill-capture-seconds", "45")
    assert (code, results["capture"]["env"]["PS_PREFILL_CAPTURE_BUDGET_S"]) == (0, "45")
    assert host.servers[0]["env"]["PS_PREFILL_CAPTURE_BUDGET_S"] == "45"


def test_the_prefill_graphs_captures_do_not_stand_for_the_engines(tmp_path, versions, host, monkeypatch):
    """The engine's decode captures are all missing and the files made of the prefill graphs are there. The profile
    fails, which stops a sample before its baseline."""
    host.set_client(point_s=30)

    def only_the_prefill_graphs(raw, windows, folder):
        for file in folder.glob("*.json.gz"):
            file.unlink()
        (folder / "PrefillCudaGraphRunner_num_tokens_32_seg000_rank0.json.gz").write_bytes(b"made here")
        return {"status": "captured", "problems": []}

    monkeypatch.setattr(prefill_graphs, "make", only_the_prefill_graphs)
    code, results = run(tmp_path, "profile", "--version", versions["new"])
    assert (code, results["outcome"]) == (cli.EXIT_CODES["failed"], "failed")
    # (the stack probe's account also says that no rank wrote a capture)
    assert results["error"].split("; ")[0] == "no trace of the CUDA graphs' capture"


def test_a_profile_takes_one_version_and_one_concurrency(versions, tmp_path, capsys):
    args = [
        "profile",
        "--workload",
        WORKLOAD,
        "--out",
        str(tmp_path / "out"),
        "--version",
        str(versions["old"]),
    ]
    assert cli.main(args) == cli.EXIT_CODES["refused"]
    assert "one concurrency" in capsys.readouterr().err


# Profiling vLLM.

VLLM_WORKLOAD = "minimaxm3-fp8/mi355x/vllm/8k1k"


@pytest.fixture
def vllm_host(tmp_path, host, monkeypatch):
    """The fake host, with stand-ins for what the image's environment imports and for the tokenizer's prompts."""
    site = tmp_path / "site"
    for name in ("vllm", "aiter"):
        (site / name).mkdir(parents=True)
        (site / name / "__init__.py").touch()
    monkeypatch.setattr(
        "e2e_perf.runtime.execution_identity",
        lambda plan: ({"image_id": "sha256:1"}, {"PYTHONPATH": str(site)}),
    )
    monkeypatch.setattr(
        profile_vllm, "random_prompts", lambda path, tokens, count, seed, trust: [[7] * tokens] * count
    )
    monkeypatch.setattr(profile_vllm, "AFTER_WINDOWS_S", 0)
    tool = tmp_path / "TraceLens/TraceLens/TraceUtils/generic_shape_profiler"
    tool.mkdir(parents=True)
    (tool / "sitecustomize.py").touch()
    snapshot = host.hub / "models--MiniMaxAI--MiniMax-M3-MXFP8/snapshots/abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "weights.safetensors").write_bytes(b"weights")
    host.set_client(point_s=30)
    return host


def eager(tmp_path, path):
    """The version file ``path`` with an eager server, and the grant that allows it, in ``grant.json``."""
    write_json(tmp_path / "grant.json", {"arguments": {"enforce-eager": ["on"]}})
    said = json.loads(path.read_text()) | {"overrides": {"enforce-eager": "on"}}
    return write_json(tmp_path / "eager.json", said)


def profile_vllm_run(tmp_path, versions, *options):
    out = tmp_path / "out"
    command = ["profile", "--workload", VLLM_WORKLOAD, "--concurrency", "48", "--out", str(out)]
    command += ["--version", str(eager(tmp_path, versions["new"])), "--waves-before-window", "1"]
    command += ["--grant", str(tmp_path / "grant.json"), *map(str, options)]
    code = cli.main(command)
    results = json.loads((out / "results.json").read_text())
    manifest = out / "manifest.json"
    return code, results, json.loads(manifest.read_text()) if manifest.exists() else None


def test_a_vllm_profile_records_each_phase_in_two_windows(tmp_path, versions, vllm_host):
    code, results, manifest = profile_vllm_run(
        tmp_path, versions, "--tracelens", tmp_path / "TraceLens", "--route-record", "--keep-sources"
    )
    assert (code, results["outcome"], results["error"]) == (0, "captured", None)
    (server,) = vllm_host.servers
    assert server["argv"][0] == "vllm" and "--enforce-eager" in server["argv"]
    config = json.loads(server["argv"][server["argv"].index("--profiler-config") + 1])
    assert config["torch_profiler_dir"] == str(tmp_path / "out/traces")
    assert (config["torch_profiler_with_stack"], config["torch_profiler_record_shapes"]) == (False, False)
    tool = tmp_path / "TraceLens/TraceLens/TraceUtils/generic_shape_profiler"
    hooks = [profile.ROUTE_PROBE, profile.PROCESS_RECORD, profile_vllm.SHAPE_SWITCH, tool]
    assert server["env"]["PYTHONPATH"].startswith(":".join(map(str, hooks)) + ":")
    assert server["env"]["TRACELENS_SHAPE_FORCE_RECORD_SHAPES"] == "0"
    assert server["env"]["PS_PROCESS_RECORD_DIR"] == str(tmp_path / "out/processes")

    stacks = {"with_stack": True, "record_shapes": True}
    assert [post["body"] for post in vllm_host.posts if post["path"] == "/start_profile"] == [
        {"profile_prefix": "decode-timed", "max_iterations": 16},
        {"profile_prefix": "decode-stacks", "max_iterations": 16, "profiler_kwargs": stacks},
        {"profile_prefix": "prefill-timed"},
        {"profile_prefix": "prefill-stacks", "profiler_kwargs": stacks},
    ]
    assert manifest["workload"] == VLLM_WORKLOAD and manifest["requests_in_flight"] == 48
    assert manifest["graph_mode"] == "eager" and manifest["complete"] and not manifest["failed_windows"]
    assert manifest["switches"]["AKLR_VLLM_PLUGIN"] == "1"
    assert manifest["profiler"]["decode_steps_per_window"] == 16
    assert manifest["prefill"]["prompt_tokens"] == 8192 and manifest["prefill"]["count"] == 6
    windows = manifest["windows"]
    assert [(w["phase"], w["kind"], w["used"]) for w in windows] == [
        (phase, kind, True) for phase in ("decode", "prefill") for kind in ("timed", "stacks")
    ]
    assert all(w["server_processes"] == windows[0]["server_processes"] != [] for w in windows)
    assert all(w["started_at"] <= w["exported_at"] for w in windows)
    for window in windows:
        # a prefill window also holds two steps without requests after each request's
        steps = 16 if window["phase"] == "decode" else 18
        assert [len(t["steps"]) for t in window["traces"]] == [steps] * 4
        assert all(t["kernels"] == steps and t["bytes"] and not t["cut"] for t in window["traces"])
        assert set(window["traces"][0]["steps"][0]) == {"name", "pid", "ts"}
    assert windows[0]["load"] == windows[1]["load"] == {"concurrency": 48}
    assert windows[2]["load"] == windows[3]["load"] and windows[3]["prompt_tokens"] == [8192] * 6
    (held,) = manifest["decode_loads"]
    assert held["started_at"] <= held["stopped_at"]
    said = json.loads((tmp_path / "out/prefill_reference.json").read_text())
    assert len(said["reference_ms"]) == 7
    assert {name: len(ms) for name, ms in said["window_ms"].items()} == {
        "prefill-timed": 6,
        "prefill-stacks": 6,
    }
    assert manifest["sources"] == {"vllm": "sources/vllm", "aiter": "sources/aiter"}


@pytest.mark.parametrize("lost", ["decode-stacks", "prefill-timed"])
def test_a_vllm_window_that_does_not_finish_leaves_the_others_recorded(
    tmp_path, versions, vllm_host, monkeypatch, lost
):
    monkeypatch.setattr(profile_vllm, "WINDOW_TIMEOUT_S", 2)
    vllm_host.server_options["lose"] = lost
    code, results, manifest = profile_vllm_run(tmp_path, versions)
    assert (code, results["outcome"]) == (cli.EXIT_CODES["failed"], "failed")
    assert f"no {lost} trace of every rank" in results["error"] and f"no {lost} window" in results["error"]
    assert [failed["window"] for failed in manifest["failed_windows"]] == [lost]
    assert len(manifest["windows"]) == 3 and lost not in [w["window"] for w in manifest["windows"]]
    assert manifest["complete"]


@pytest.mark.parametrize(
    "options, message",
    [
        ({"running": 3}, "no decode at concurrency 48"),
        ({"kernels": 0}, "a rank has no step or no GPU kernel"),
        ({"cut": 40}, "a trace is cut"),
        ({"steps_per_request": 2}, "not one whole prompt each"),
        ({"step_tokens": 4096}, "not one whole prompt each"),
        ({"miscount": 1}, "other prompt lengths"),
        ({"no_switch": True}, "the shape switch did not set the tracer"),
    ],
)
def test_a_vllm_profile_that_cannot_be_read_fails(
    tmp_path, versions, vllm_host, monkeypatch, options, message
):
    monkeypatch.setattr(profile_vllm, "LOAD_TIMEOUT_S", 0.5)
    vllm_host.server_options.update(options)
    code, results, _ = profile_vllm_run(tmp_path, versions, "--tracelens", tmp_path / "TraceLens")
    assert (code, results["outcome"]) == (cli.EXIT_CODES["failed"], "failed")
    assert message in results["error"]


def test_a_vllm_profile_is_refused_for_a_server_that_replays_graphs(tmp_path, versions, vllm_host, capsys):
    out = tmp_path / "out"
    command = ["profile", "--workload", VLLM_WORKLOAD, "--concurrency", "48", "--out", str(out)]
    assert cli.main([*command, "--version", str(versions["new"])]) == cli.EXIT_CODES["refused"]
    assert "needs an eager server" in capsys.readouterr().err and not vllm_host.servers and not out.exists()


def test_a_vllm_profile_has_no_times_alone_form(tmp_path, versions, vllm_host, capsys):
    out = tmp_path / "out"
    command = ["profile", "--workload", VLLM_WORKLOAD, "--concurrency", "48", "--out", str(out)]
    assert (
        cli.main([*command, "--version", str(versions["new"]), "--timing-only"]) == cli.EXIT_CODES["refused"]
    )
    assert "no --timing-only" in capsys.readouterr().err and not vllm_host.servers


def test_the_servers_processes_are_its_own_tree_with_their_start_times():
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys, time\nsubprocess.run([sys.executable, '-c', 'import time; time.sleep(30)'])",
        ]
    )
    try:
        deadline = time.monotonic() + 20
        while len(found := profile_vllm.server_processes(child.pid)) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (
            len(found) == 2 and found[0]["pid"] == child.pid and os.getpid() not in [p["pid"] for p in found]
        )
        assert all(abs(p["started_epoch"] - time.time()) < 60 for p in found)
        assert profile_vllm.server_processes(child.pid) == found
    finally:
        for process in reversed(found):
            os.kill(process["pid"], signal.SIGKILL)
        child.wait()


@pytest.mark.parametrize(
    "annotation, context, generation",
    [
        ("execute_context_1(8192)_generation_0(0)", 8192, 0),
        ("execute_context_0(0)_generation_48(48)", 0, 48),
        ("execute_9_context_1(sq8192sk1qq2qk3)_generation_2(sq2sk3qq4qk5)", 8192, 2),
    ],
)
def test_both_forms_of_vllms_step_annotation_are_read(annotation, context, generation):
    assert [int(n) for n in profile_vllm.STEP.match(annotation).groups()] == [context, generation]


def test_a_prefill_windows_prompts_are_ordinary_tokens_of_the_workloads_length(monkeypatch):
    class Tokenizer:
        all_special_ids = [0, 1]
        added_tokens_decoder = {2: "<image>"}

        def __len__(self):
            return 6

    loaded = []

    def from_pretrained(path, trust_remote_code):
        loaded.append((path, trust_remote_code))
        return Tokenizer()

    stand_in = types.ModuleType("transformers")
    stand_in.AutoTokenizer = types.SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", stand_in)
    prompts = profile_vllm.random_prompts("/weights", 64, 3, 0, True)
    assert loaded == [("/weights", True)] and [len(prompt) for prompt in prompts] == [64] * 3
    assert {token for prompt in prompts for token in prompt} == {3, 4, 5} and prompts[0] != prompts[1]


def test_the_shape_switch_sets_the_tracer_by_each_windows_record_shapes(tmp_path):
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch/__init__.py").touch()
    (tmp_path / "torch/profiler.py").write_text(
        "class profile:\n    def __init__(self, **kwargs):\n        pass\n"
    )
    code = (
        "import os\nfrom torch.profiler import profile\n"
        "for shapes in (False, True, False):\n"
        "    profile(record_shapes=shapes)\n"
        "    print(os.environ['TRACELENS_SHAPE_DISCOVERY'])\n"
    )
    env = {"PYTHONPATH": f"{profile_vllm.SHAPE_SWITCH}:{tmp_path}", "TRACELENS_SHAPE_DISCOVERY": "1"}
    done = subprocess.run(
        [sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, check=True, cwd=tmp_path
    )
    assert done.stdout.split() == ["0", "1", "0"]
    assert done.stderr.count("profiler made with record_shapes=False") == 2


def test_a_used_output_directory_is_refused(tmp_path, versions, host, capsys):
    assert run(tmp_path, "measure", "--version", versions["old"])[0] == 0
    assert run(tmp_path, "measure", "--version", versions["old"])[0] == cli.EXIT_CODES["refused"]
    assert "fresh" in capsys.readouterr().err


def test_every_e2e_group_is_a_workload():
    config = model_config.load_config()
    ids = definition.workload_ids(config)
    assert WORKLOAD in ids and len(ids) == len(model_config.groups(config)) == len(set(ids))


# A runner's own models.

REGISTERED = "glm53-fp8/mi355x/sglang/8k1k"


def registration(tmp_path, *, change=lambda model: None, recipe_change=lambda recipe: None, name="glm53-fp8"):
    """A registration of GLM-5.3 as problem_points.yaml has it, serving on stack.json's AITER by a copy of the tree's
    recipe of it."""
    public = model_config.APP_DIR / "recipes/GLM/mi355x/sglang/serving.glm53-fp8.json"
    recipe = json.loads(public.read_text()) | {"aiter": "stack"}
    recipe_change(recipe)
    write_json(tmp_path / "serving.json", recipe)
    model = dict(yaml.safe_load(model_config.PROBLEM_POINTS.read_text())["models"]["glm53-fp8"])
    held = hashlib.sha256(public.read_bytes()).hexdigest()
    model["recipes"] = {"mi355x/sglang": {"file": "serving.json", "aiter": "stack"}}
    if name == "glm53-fp8":
        model["recipes"]["mi355x/sglang"]["public_sha256"] = held
    change(model)
    file = tmp_path / "registered.yaml"
    file.write_text(yaml.safe_dump({"models": {name: model}}))
    return file


def test_a_registered_model_is_resolved_with_its_own_recipe(tmp_path, capsys):
    file = registration(tmp_path)
    plan = definition.resolve(REGISTERED, [48], file)
    assert plan["recipe"]["aiter"] == "stack" and plan["recipe_file"] == str(tmp_path / "serving.json")
    assert plan["workloads"][0]["concurrency"] == [48]
    record = plan["registered"]
    assert record["recipe"] == plan["recipe"] and record["concurrency"] == [1, 2, 8, 16, 48]
    assert record["weights"]["repo"] == "zai-org/GLM-5.3"
    assert cli.main(["show", "--workload", REGISTERED, "--registered", str(file)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert "registered" not in shown["definition"] and "zai-org/GLM-5.3" in shown["launch"]["command"]
    # the daily points are resolved as ever, and hold nothing of a registration
    daily = definition.resolve(WORKLOAD, [48], file)
    assert "registered" not in daily and "recipe_file" not in daily
    assert daily == definition.resolve(WORKLOAD, [48])


def test_a_model_the_runner_did_not_register_is_unknown(capsys):
    assert cli.main(["show", "--workload", REGISTERED]) == cli.EXIT_CODES["refused"]
    assert "unknown workload" in capsys.readouterr().err


@pytest.mark.parametrize(
    "kwargs, said",
    [
        ({"name": "glm52-fp8"}, "is e2e.yaml's: a registration adds models, it changes none"),
        (
            {"change": lambda m: m["weights"].update(revision="0" * 40)},
            "has other weights than problem_points.yaml",
        ),
        (
            {"change": lambda m: m["recipes"]["mi355x/sglang"].update(aiter="image")},
            "names the AITER 'image'",
        ),
        (
            {"change": lambda m: m["recipes"]["mi355x/sglang"].pop("public_sha256")},
            "the registration says None",
        ),
        (
            {"change": lambda m: m["recipes"]["mi355x/sglang"].update(public_sha256="0" * 64)},
            "has the sha256",
        ),
        ({"change": lambda m: m.update(recipes={})}, "needs one recipe for each of mi355x/sglang"),
        ({"change": lambda m: m.update(isl=8)}, "and nothing else"),
        ({"recipe_change": lambda r: r.update(gpus=4)}, "gpus must equal"),
    ],
)
def test_a_registration_that_does_not_hold_together_is_refused(tmp_path, capsys, kwargs, said):
    file = registration(tmp_path, **kwargs)
    assert (
        cli.main(["show", "--workload", REGISTERED, "--registered", str(file)]) == cli.EXIT_CODES["refused"]
    )
    assert said in capsys.readouterr().err
