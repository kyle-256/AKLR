# SPDX-License-Identifier: MIT
"""Capture steps of a vLLM server: each phase twice on one server, once for its kernels' times and once for who
launched them.

vLLM records no Python for what a CUDA graph replays, so the server must run eager: the launch holds
``--enforce-eager``, from the recipe or a granted override, and ``measure`` of the same version times that same server
(the manifest says ``graph_mode``). A ``timed`` window records the kernels without stacks or shapes, a ``stacks`` window
records both, and a reader matches the two launch by launch. A decode window holds steps under the workload's load at
its concurrency. A prefill window holds single requests of the workload's input length, one after the other on an idle
server: not the mixed batch of a loaded server, but steps that both windows cut alike.

The manifest is written after every window. A window that does not finish within its limit is listed with the reason,
and the others are still recorded. prefill_reference.json holds the client's milliseconds of single requests without the
profiler, beside those of each prefill window's requests.
"""

from __future__ import annotations

import contextlib
import gzip
import http.client
import json
import os
import random
import re
import time
import zlib
from pathlib import Path

from e2e_perf import client
from e2e_perf.runtime import Server, await_ready, client_target, dry_run
from utils.files import utc_now, write_json

from workload.definition import Refused
from workload.profile import (
    CLIENT_STARTED,
    LOAD_TIMEOUT_S,
    PROCESS_RECORD,
    ROUTE_PROBE,
    SHAPE_TOOL,
    SWITCHES,
    WINDOWS,
    _keep_sources,
    _load,
    _request,
    _wait,
)
from workload.session import Session

DECODE_STEPS = WINDOWS["decode"]
# The single requests of a prefill window. Each is expected to be one step of the engine with requests in it.
PREFILL_REQUESTS = 6
# The same requests without the profiler; a reader leaves the first one out.
REFERENCE_REQUESTS = PREFILL_REQUESTS + 1
# The load goes on this long after the decode windows: a reader compares the server's throughput lines on both sides
# of the windows, and it logs one every few seconds.
AFTER_WINDOWS_S = 90
# One window, from the wait for its load to its traces written.
WINDOW_TIMEOUT_S = 900
# What the engine is asked after a window that failed, so that it takes the next start.
STOP_TIMEOUT_S = 120
LOAD_POLL_S = 0.2
# What a window records beside the launches, over the server's profiler settings, for that window alone.
KINDS = {"timed": {}, "stacks": {"with_stack": True, "record_shapes": True}}
# Sets the TraceLens shape tracer by each window's record_shapes (shape_switch/sitecustomize.py).
SHAPE_SWITCH = Path(__file__).resolve().parent / "shape_switch"
SWITCH_LINE = "profiler made with record_shapes={}"
# vLLM's step annotation, with or without detailed_trace_annotation: context requests (their tokens), then
# generation requests.
STEP = re.compile(r"execute(?:_\d+)?_context_\d+\((?:sq)?(\d+)\D.*?generation_(\d+)\(")
FIELD = re.compile(r'"(cat|name|pid|ts)": (?:"([^"]*)"|([\d.]+))')
# A request or a window fails on these; anything else is a defect of this program.
FAILURES = (RuntimeError, OSError, ValueError, KeyError, http.client.HTTPException)


def check_launch(command: list[str]) -> None:
    if "--enforce-eager" not in command:
        raise Refused(
            "a vLLM profile needs an eager server, as vLLM records no Python stacks for what a CUDA graph replays: "
            'grant {"arguments": {"enforce-eager": ["on"]}} and set it in the version\'s overrides, so that measure '
            "times the same server"
        )


def _gauge(server: Server, name: str) -> float:
    text = _request(server, "/metrics")
    lines = [line for line in str(text).splitlines() if line.startswith(f"vllm:{name}{{")]
    if not lines:
        raise RuntimeError(f"the server's /metrics has no vllm:{name}")
    return sum(float(line.rsplit(" ", 1)[1]) for line in lines)


def _is_idle(server: Server) -> bool:
    return _gauge(server, "num_requests_running") == 0 and _gauge(server, "num_requests_waiting") == 0


def _is_decoding(server: Server, conc: int) -> bool:
    return _gauge(server, "num_requests_running") == conc and _gauge(server, "num_requests_waiting") == 0


def server_processes(root: int) -> list[dict]:
    """The server's process and its descendants, each with when it started. Only the server's own tree is read: a
    shared machine holds far more processes."""
    boot = float(re.search(r"^btime (\d+)", Path("/proc/stat").read_text(), re.M)[1])
    tick = os.sysconf("SC_CLK_TCK")
    members, found = [root], []
    for pid in members:
        with contextlib.suppress(OSError):
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            found.append({"pid": pid, "started_epoch": round(boot + int(fields[19]) / tick, 2)})
            # a child is listed under the thread that started it
            for listing in Path(f"/proc/{pid}/task").glob("*/children"):
                members += sorted(map(int, listing.read_text().split()))
    return found


def _trace_files(traces: Path, window: str) -> list[Path]:
    """vLLM names a worker's trace <prefix>_<host>_<pid>_rank<n>.<time>.pt.trace.json[.gz]."""
    return sorted(traces.rglob(f"{window}_*.pt.trace.json*"))


def _read_trace(file: Path, out: Path) -> dict:
    """The engine's steps a trace annotates, in time order, and its number of GPU kernels. Reading it whole also
    proves that it was written whole. Read line by line: a window with stacks is too large to hold as one object."""
    opener = gzip.open if file.suffix == ".gz" else open
    steps, kernels, cut = [], 0, False
    category, step = None, None
    try:
        with opener(file, "rt", errors="replace") as lines:
            for line in lines:
                for key, value, number in FIELD.findall(line):
                    if key == "cat":
                        category, step = value, None
                        kernels += value == "kernel"
                    elif key == "name":
                        is_step = category == "user_annotation" and STEP.match(value)
                        step = {"name": value} if is_step else None
                    elif step is not None:
                        step[key] = int(number) if key == "pid" else float(number)
                        if key == "ts":
                            steps.append(step)
                            step = None
    except (EOFError, OSError, zlib.error):
        cut = True
    return {
        "file": str(file.relative_to(out)),
        "bytes": file.stat().st_size,
        "kernels": kernels,
        "cut": cut,
        "steps": sorted(steps, key=lambda step: step["ts"]),
    }


def random_prompts(
    model_path: str, tokens: int, count: int, seed: int, trust_remote_code: bool
) -> list[list[int]]:
    """Different random prompts of exactly ``tokens`` ordinary token ids."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    special = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
    ordinary = [token for token in range(len(tokenizer)) if token not in special]
    draw = random.Random(seed)
    return [draw.choices(ordinary, k=tokens) for _ in range(count)]


def _complete(server: Server, model: str, prompt: list[int], timeout: float) -> tuple[int, float]:
    """One request to its single output token: the prompt tokens the server counted, the client's milliseconds."""
    body = {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "ignore_eos": True}
    asked = time.monotonic()
    answer = _request(server, "/v1/completions", body, timeout=timeout)
    return answer["usage"]["prompt_tokens"], round((time.monotonic() - asked) * 1000, 1)


class _Limit:
    def __init__(self, seconds: float):
        self.end = time.monotonic() + seconds

    def left(self) -> float:
        return max(self.end - time.monotonic(), 0.001)


class _Capture:
    """The windows of one server, and the manifest that lists them."""

    def __init__(self, server: Server, out: Path, ranks: int, header: dict):
        self.server, self.out, self.ranks = server, out, ranks
        self.traces = out / "traces"
        # the processes of the warm server: a window records which of them are still the same
        self.processes = server_processes(server.process.pid)
        self.manifest = {**header, "windows": [], "failed_windows": [], "complete": False}

    def save(self) -> None:
        write_json(self.out / "manifest.json", self.manifest)

    def _alive(self) -> list[dict]:
        now = server_processes(self.server.process.pid)
        return [process for process in self.processes if process in now]

    def record(self, phase: str, kind: str, load: dict, drive) -> None:
        """One window: ``drive(limit)`` makes the engine take its steps and returns what to note beside them. A decode
        window ends by itself after its steps; a prefill window when it is stopped."""
        name = f"{phase}-{kind}"
        print(f"[{utc_now()}] capturing {name}", flush=True)
        body = {"profile_prefix": name}
        if KINDS[kind]:
            body["profiler_kwargs"] = KINDS[kind]
        if phase == "decode":
            body["max_iterations"] = DECODE_STEPS
        window = {
            "window": name,
            "phase": phase,
            "kind": kind,
            "used": True,
            "started_at": utc_now(),
            "load": load,
            "server_processes": self._alive(),
        }

        def written() -> bool:
            return len(_trace_files(self.traces, name)) >= self.ranks

        limit = _Limit(WINDOW_TIMEOUT_S)
        try:
            _request(self.server, "/start_profile", body, timeout=limit.left())
            window.update(drive(limit))
            if phase == "decode":
                _wait(written, self.server, limit.left(), f"{name} trace of every rank")
            # the engine exports on the step that reaches the window's steps or on this request, and answers after it
            _request(self.server, "/stop_profile", {}, timeout=limit.left())
            _wait(written, self.server, limit.left(), f"{name} trace of every rank")
        except FAILURES as error:
            self.fail(name, error)
            with contextlib.suppress(*FAILURES):
                _request(self.server, "/stop_profile", {}, timeout=STOP_TIMEOUT_S)
            return
        window["exported_at"] = utc_now()
        window["traces"] = [_read_trace(file, self.out) for file in _trace_files(self.traces, name)]
        self.manifest["windows"].append(window)
        self.save()

    def fail(self, name: str, error: Exception) -> None:
        print(f"[{utc_now()}] {name} failed: {type(error).__name__}: {error}", flush=True)
        self.manifest["failed_windows"].append({"window": name, "error": f"{type(error).__name__}: {error}"})
        self.save()


def _with_requests(steps: list[dict]) -> list[str]:
    """The names of the steps that ran requests: between two requests the engine can make steps without any."""
    return [step["name"] for step in steps if STEP.match(step["name"]).groups() != ("0", "0")]


def _problems(windows: list[dict], isl: int) -> list[str]:
    """What makes the recorded windows unusable."""
    problems, prefill = [], {}
    for window in windows:
        name, phase = window["window"], window["phase"]
        steps = [step["name"] for trace in window["traces"] for step in trace["steps"]]
        if any(trace["cut"] for trace in window["traces"]):
            problems.append(f"{name}: a trace is cut")
        elif not all(trace["steps"] and trace["kernels"] for trace in window["traces"]):
            problems.append(f"{name}: a rank has no step or no GPU kernel")
        elif phase == "decode":
            if not any(int(STEP.match(step)[2]) for step in steps):
                problems.append(f"{name}: no step generates")
        else:
            prefill[window["kind"]] = [_with_requests(trace["steps"]) for trace in window["traces"]]
            for rank in prefill[window["kind"]]:
                counts = [tuple(map(int, STEP.match(step).groups())) for step in rank]
                if counts != [(isl, 0)] * PREFILL_REQUESTS:
                    problems.append(f"{name}: its steps are not one whole prompt each: {rank}")
                    break
    if len(prefill) == len(KINDS) and prefill["timed"] != prefill["stacks"]:
        problems.append("the two prefill windows differ in their steps")
    return problems


def run(
    session: Session,
    tracelens: Path | None,
    waves_before_window: int,
    route_record: bool = False,
    keep_sources: bool = False,
) -> str:
    """The arguments are those of ``workload.profile.run``."""
    (version,), plan, host, out = session.versions, session.plan, session.host, session.out
    (workload,) = plan["workloads"]
    (conc,) = workload["concurrency"]
    isl, model = workload["isl"], plan["recipe"]["served_model_name"]
    traces = out / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    waves = workload["dry_run_prompts_per_conc"] or workload["num_prompts_per_conc"]
    warm_up = {**workload, "dry_run_prompts_per_conc": waves}
    config = {
        "profiler": "torch",
        "torch_profiler_dir": str(traces),
        "torch_profiler_with_stack": False,
        "torch_profiler_record_shapes": False,
        "ignore_frontend": True,
        # the table vLLM writes beside each trace takes minutes of CPU after a window with stacks, and nothing reads it
        "torch_profiler_dump_cuda_time_total": False,
    }
    arguments = ("--profiler-config", json.dumps(config))
    env, hooks = {}, []
    if route_record:
        env["PS_ROUTE_ATTRS_DIR"] = str(out / "route_attrs")
        hooks.append(ROUTE_PROBE)
    if keep_sources:
        env["PS_PROCESS_RECORD_DIR"] = str(out / "processes")
        hooks.append(PROCESS_RECORD)
    if tracelens is not None:
        # the switch comes before the tool: it keeps the tracer out of the windows that record no shapes
        env["TRACELENS_SHAPE_DISCOVERY"] = "1"
        env["TRACELENS_SHAPE_FORCE_RECORD_SHAPES"] = "0"
        hooks += [SHAPE_SWITCH, tracelens / SHAPE_TOOL]
    if hooks:
        env["PYTHONPATH"] = os.pathsep.join(map(str, hooks))
    session.results["capture"] = {
        "arguments": arguments,
        "env": env,
        "window_overrides": KINDS,
        "waves_before_window": waves_before_window,
    }
    served = session.server_environment(version, env)
    problems = []
    with session.server(version, out / "server", env, arguments) as server:
        if down := await_ready(server, plan["recipe"]["runtime"], host):
            raise RuntimeError(down)
        timing = {}
        dry_run(plan, server, host, warm_up, conc, out / "client", timing)
        prefill = {
            "requests": "single, one after the other, on an idle server; not a loaded server's mixed batch",
            "prompt_tokens": isl,
            "output_tokens": 1,
            "count": PREFILL_REQUESTS,
        }
        header = {
            "workload": session.results["workload"],
            "requests_in_flight": conc,
            "graph_mode": "eager",
            "switches": {name: served.get(name) for name in SWITCHES},
            "profiler": {
                "server_config": {key: value for key, value in config.items() if key != "torch_profiler_dir"},
                "window_overrides": KINDS,
                "decode_steps_per_window": DECODE_STEPS,
            },
            "prefill": prefill,
        }
        if keep_sources:
            header["sources"] = _keep_sources(served, plan["framework"]["id"], out)
        capture = _Capture(server, out, plan["recipe"]["gpus"], header)
        capture.save()

        target = client_target(plan, server, host, workload, conc)
        argv = client.client_argv(*target, out / "client" / "result.json")
        log = out / "client" / "client.log"
        with _load(argv, host["inferencex"], log) as load:
            started_at = utc_now()
            _wait(
                lambda: CLIENT_STARTED in log.read_text(),
                server,
                plan["recipe"]["runtime"]["point_timeout_s"],
                "start of the client's requests",
            )
            time.sleep(timing["dry_run_s"] / waves * waves_before_window)

            for kind in KINDS:
                try:
                    _wait(
                        lambda: _is_decoding(server, conc),
                        server,
                        LOAD_TIMEOUT_S,
                        f"decode at concurrency {conc}",
                        LOAD_POLL_S,
                    )
                except FAILURES as error:
                    capture.fail(f"decode-{kind}", error)
                    continue
                # the load drives the engine: nothing to send
                capture.record("decode", kind, {"concurrency": conc}, lambda limit: {})
            if load.poll() is not None:
                problems.append("the client ended before the windows did")
            time.sleep(AFTER_WINDOWS_S)
            capture.manifest["decode_loads"] = [{"started_at": started_at, "stopped_at": utc_now()}]
            capture.save()

        count = PREFILL_REQUESTS
        times = {"reference_ms": [], "window_ms": {}}
        try:
            trusted = "--trust-remote-code" in session.launches[version.label]["command"]
            seed = workload["seed"]
            drawn = random_prompts(
                host["model_path"], isl, REFERENCE_REQUESTS + count * len(KINDS), seed, trusted
            )
            _wait(lambda: _is_idle(server), server, LOAD_TIMEOUT_S, "idle server", LOAD_POLL_S)
            # without the profiler: compiles what a single request needs, and is what the windows' times are set beside
            for prompt in drawn[:REFERENCE_REQUESTS]:
                times["reference_ms"].append(_complete(server, model, prompt, LOAD_TIMEOUT_S)[1])
            write_json(out / "prefill_reference.json", times)
        except FAILURES as error:
            capture.fail("prefill-reference", error)
            drawn = None

        def send(kind: str, prompts: list[list[int]]):
            def drive(limit: _Limit) -> dict:
                answered = [_complete(server, model, prompt, limit.left()) for prompt in prompts]
                times["window_ms"][f"prefill-{kind}"] = [ms for _, ms in answered]
                write_json(out / "prefill_reference.json", times)
                return {"prompt_tokens": [n for n, _ in answered]}

            return drive

        for index, kind in enumerate(KINDS):
            if drawn is None:
                break
            try:
                _wait(lambda: _is_idle(server), server, LOAD_TIMEOUT_S, "idle server", LOAD_POLL_S)
            except FAILURES as error:
                capture.fail(f"prefill-{kind}", error)
                continue
            asked = {"requests_one_at_a_time": count, "prompt_tokens": isl, "output_tokens": 1}
            start = REFERENCE_REQUESTS + index * count
            capture.record("prefill", kind, asked, send(kind, drawn[start : start + count]))

        manifest = capture.manifest
        manifest["complete"] = True
        capture.save()

    recorded = {(window["phase"], window["kind"]) for window in manifest["windows"]}
    problems += [f"{failed['window']}: {failed['error']}" for failed in manifest["failed_windows"]]
    problems += [
        f"no {phase}-{kind} window" for phase in WINDOWS for kind in KINDS if (phase, kind) not in recorded
    ]
    problems += _problems(manifest["windows"], isl)
    for window in manifest["windows"]:
        if window["phase"] == "prefill" and set(window["prompt_tokens"]) != {isl}:
            problems.append(f"{window['window']}: the server counted other prompt lengths than {isl}")
    if tracelens is not None:
        said = (out / "server" / "server.log").read_text(errors="replace")
        for kind, shapes in (("timed", False), ("stacks", True)):
            wanted = sum(window["kind"] == kind for window in manifest["windows"])
            if said.count(SWITCH_LINE.format(shapes)) < wanted:
                problems.append(f"the shape switch did not set the tracer in the {kind} windows")
    session.results["error"] = "; ".join(problems) or None
    return "failed" if problems else "captured"
