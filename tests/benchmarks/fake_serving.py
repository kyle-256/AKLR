# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A fake `sglang` or `vllm` server, InferenceX client and GPU host, so that the benchmark runtimes run without a GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Records its arguments and environment, answers what the runtimes ask of SGLang, and logs an op's dispatch when
# AKLR_TRACE is on. FAKE_SERVER (JSON, in the recipe's environment) says how it misbehaves.
SERVER = """#!{python}
import glob, gzip, http.server, json, os, sys
from pathlib import Path

options = json.loads(os.environ.get("FAKE_SERVER", "{{}}"))
with open("{starts}", "a") as log:
    log.write(json.dumps({{"argv": [Path(sys.argv[0]).name, *sys.argv[1:]], "env": dict(os.environ)}}) + "\\n")
if options.get("exit"):
    sys.exit(options["exit"])
if os.environ.get("AKLR_TRACE") == "all":
    for line in options.get("trace", []):
        print(line, flush=True)
if "--enable-profile-cuda-graph" in sys.argv:
    graphs = Path(os.environ["SGLANG_TORCH_PROFILER_DIR"], "graph_capture_profile")
    graphs.mkdir(parents=True)
    for rank in range(4):  # each rank's process records its own, and the stack probe mounted on it says how
        said = os.environ.get("PS_CAPTURE_STACKS_DIR")
        records = []
        for size in options.get("graph_sizes", [1]):
            name = f"DecodeCudaGraphRunner_bs_{{size}}_rank{{rank}}.json.gz"
            launch = {{"cat": "cuda_runtime", "name": "hipLaunchKernel", "ts": 1, "args": {{"kernel": "gemm"}}}}
            (graphs / name).write_bytes(gzip.compress(json.dumps({{"traceEvents": [launch]}}).encode()))
            how = {{"by": "none", "why": "no stacks"}} if name in options.get("refused_files", []) else {{"by": "thread"}}
            records.append({{"file": name, **how}})
        if said and rank != options.get("silent_rank"):
            status = {{"pid": 100 + rank, "problems": [], "graph_captures": records}}
            Path(said).mkdir(parents=True, exist_ok=True)
            Path(said, f"status_{{rank}}.json").write_text(json.dumps(status))


VLLM = Path(sys.argv[0]).name == "vllm"
# vLLM's profiler: the window it is recording, the requests answered in it, and the decode windows it has ended.
window, answered, decoded = None, 0, 0


def write_window(steps, prefix):
    # a trace a rank as Kineto writes it: an annotation for each engine step and the GPU's kernels
    traces = json.loads(sys.argv[sys.argv.index("--profiler-config") + 1])["torch_profiler_dir"]
    for rank in range(4):
        events = []
        for n, step in enumerate(steps):
            events.append({{"ph": "X", "cat": "user_annotation", "name": step, "pid": 7, "ts": 10.0 * n}})
            events += [{{"ph": "X", "cat": "kernel", "name": "gemm", "ts": 10.0 * n + 1}}] * options.get("kernels", 1)
        path = Path(traces, f"{{prefix}}_host_{{rank}}_rank{{rank}}.1.pt.trace.json.gz")
        path.parent.mkdir(parents=True, exist_ok=True)
        text = '{{"traceEvents": [\\n' + ",\\n".join(map(json.dumps, events)) + "\\n]}}"
        path.write_bytes(gzip.compress(text.encode())[: options.get("cut")])


class Handler(http.server.BaseHTTPRequestHandler):
    def vllm_get(self):
        if self.path != "/metrics":
            return self.answer(200, {{}})
        # loaded until both decode windows were asked for, idle from then on
        running = options.get("running", 48) if decoded < 2 else 0
        self.send_response(200)
        self.end_headers()
        lines = [f'vllm:num_requests_running{{{{engine="0"}}}} {{running}}.0', 'vllm:num_requests_waiting{{{{engine="0"}}}} 0.0']
        lines.append('vllm:num_requests_waiting_by_reason{{{{engine="0"}}}} 5.0')
        self.wfile.write("\\n".join(lines).encode())

    def vllm_post(self, body):
        global window, answered, decoded
        if self.path == "/v1/completions":
            answered += 1
            tokens = len(body["prompt"]) + options.get("miscount", 0)
            return self.answer(200, {{"usage": {{"prompt_tokens": tokens}}}})
        if self.path == "/start_profile":
            window, answered = body["profile_prefix"], 0
            if os.environ.get("TRACELENS_SHAPE_DISCOVERY") and not options.get("no_switch"):
                shapes = bool(body.get("profiler_kwargs", {{}}).get("record_shapes"))
                print(f"[shape switch] profiler made with record_shapes={{shapes}}", flush=True)
            if "max_iterations" in body:
                decoded += 1
                if window != options.get("lose"):
                    step = "execute_context_0(0)_generation_48(48)"
                    write_window([step] * body["max_iterations"], window)
        if self.path == "/stop_profile" and window and window.startswith("prefill") and window != options.get("lose"):
            step = f"execute_context_1({{options.get('step_tokens', 8192)}})_generation_0(0)"
            # as vLLM does: two steps without requests follow each request's
            steps = [step] * options.get("steps_per_request", 1) + ["execute_context_0(0)_generation_0(0)"] * 2
            write_window(steps * answered, window)
            window = None
        self.answer(200, {{}})

    def do_GET(self):
        if VLLM:
            return self.vllm_get()
        # Requests wait to be prefilled until something was captured.
        waiting = 0 if glob.glob(os.environ.get("SGLANG_TORCH_PROFILER_DIR", "") + "/*-TP-*") else 1
        load = {{"num_running_reqs": options.get("running", 48), "num_waiting_reqs": waiting}}
        loads = {{"loads": [load]}}
        self.answer(200, loads if self.path.startswith("/v1/loads") else {{}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{{}}")
        with open("{posts}", "a") as log:
            log.write(json.dumps({{"path": self.path, "body": body}}) + "\\n")
        if VLLM:
            return self.vllm_post(body)
        if self.headers.get("Authorization") != "Bearer " + os.environ.get("SGLANG_ADMIN_API_KEY", ""):
            # SGLang's profiler takes only its admin key, and refuses everyone when it was started without one.
            return self.answer(403, {{}})
        if self.path == "/start_profile":
            step = "EXTEND" if body["profile_id"] == "prefill" else "DECODE"
            for rank in range(4):
                events = [{{"cat": "user_annotation", "name": f"step[{{step}} bs=48]"}}] * body["num_steps"]
                events += [{{"cat": "kernel", "name": "gemm"}}] * options.get("kernels", 3)
                if options.get("replay") and step == "EXTEND":
                    # a step that replays a graph of one kernel
                    at = {{"ph": "X", "pid": 1, "tid": 1, "ts": 0, "dur": 100}}
                    events += [
                        {{**at, "cat": "user_annotation", "name": "step[EXTEND bs=1 toks=100]"}},
                        {{**at, "cat": "cuda_runtime", "name": "hipGraphLaunch", "args": {{"correlation": 7}}}},
                        {{"cat": "kernel", "name": "gemm.kd", "ts": 1, "args": {{"correlation": 7}}}},
                    ]
                path = Path(body["output_dir"], f"{{body['profile_id']}}-TP-{{rank}}.trace.json.gz")
                path.parent.mkdir(parents=True, exist_ok=True)
                text = '{{"traceEvents": [\\n' + ",\\n".join(map(json.dumps, events)) + "\\n]}}"
                path.write_bytes(gzip.compress(text.encode()))
        # As SGLang answers when num_steps has already ended the profile.
        self.answer(500 if self.path == "/stop_profile" else 200, {{}})

    def answer(self, status, body):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args):
        pass


port = int(sys.argv[sys.argv.index("--port") + 1])
http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""

# Writes the result of the nth call from the "results" list beside it (the last one repeats).
CLIENT = """
import json, sys, time
from pathlib import Path

def option(name):
    return sys.argv[sys.argv.index(name) + 1]

here = Path(__file__).parent
with open(here / "calls", "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
print("Starting main benchmark run...", flush=True)
settings = json.loads((here / "settings.json").read_text())
is_dry_run = Path(option("--result-dir")).name == "dry-run"
if not is_dry_run:
    time.sleep(settings["point_s"])
measured = here / "measured"
index = len(measured.read_text()) if measured.exists() else 0
values = settings["results"][min(index, len(settings["results"]) - 1)]
if not is_dry_run:
    measured.write_text("x" * (index + 1))
result = {"completed": int(option("--num-prompts")), "p90_ttft_ms": 500.0, "p90_tpot_ms": 20.0, "itls": [1]}
if not is_dry_run:
    result.update(values)
Path(option("--result-dir"), option("--result-filename")).write_text(json.dumps(result))
"""


class FakeHost:
    """What the fake processes recorded, and the settings of the next ones."""

    def __init__(self, root: Path):
        self.root = root
        self.hub = root / "hub"
        self.client = root / "inferencex"
        self.package = self.client / "inferencex-e2e" / "infx" / "bench_serving"

    def set_client(self, *results: dict, point_s: float = 0) -> None:
        settings = {"results": results or [{"total_token_throughput": 4000.0}], "point_s": point_s}
        (self.package / "settings.json").write_text(json.dumps(settings))

    def _records(self, path: Path) -> list:
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    @property
    def servers(self) -> list[dict]:
        return self._records(self.root / "starts")

    @property
    def posts(self) -> list[dict]:
        return self._records(self.root / "posts")

    @property
    def client_calls(self) -> list[list[str]]:
        return self._records(self.package / "calls")


def install(root: Path, monkeypatch, repo: str = "deepseek-ai/DeepSeek-V4.1-Flash") -> FakeHost:
    """Put the fakes in place of `sglang`, InferenceX, the GPUs and the image's inspection."""
    from e2e_perf import runtime

    host = FakeHost(root)
    snapshot = host.hub / f"models--{repo.replace('/', '--')}" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "weights.safetensors").write_bytes(b"weights")
    host.package.mkdir(parents=True)
    (host.package.parent / "__init__.py").touch()
    (host.package / "__init__.py").touch()
    (host.package / "benchmark_serving.py").write_text(CLIENT)
    host.set_client()
    binaries = root / "bin"
    binaries.mkdir()
    for name in ("sglang", "vllm"):
        server = binaries / name
        server.write_text(SERVER.format(python=sys.executable, starts=root / "starts", posts=root / "posts"))
        server.chmod(0o755)
    monkeypatch.setenv("PATH", str(binaries), prepend=":")
    monkeypatch.setenv("HF_HUB_CACHE", str(host.hub))
    monkeypatch.setattr(runtime, "wait_gpus_idle", lambda: 0)
    monkeypatch.setattr(runtime, "observed_hardware", lambda: {"devices": [{"name": "MI355X"}]})
    monkeypatch.setattr(runtime, "validate_hardware", lambda observed, expected: None)
    monkeypatch.setattr(
        runtime, "execution_identity", lambda plan: ({"image_id": "sha256:1"}, {"FROM_IMAGE": "1"})
    )
    monkeypatch.setattr(runtime, "server_packages", lambda framework: {framework: "1.0.0"})
    monkeypatch.setattr(runtime, "fetch", lambda *args: host.client)
    return host
