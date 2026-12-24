#!/usr/bin/env python3
"""One torch-profiler window of a server that is up and under load, for a trace job (never a timed one).

    trace_window.py --framework sglang --base-url http://127.0.0.1:PORT --out DIR [--steps 64] [--admin-key K]
    trace_window.py --framework vllm   --base-url http://127.0.0.1:PORT [--seconds 10]

SGLang writes into DIR (start the server with --admin-api-key and SGLANG_TORCH_PROFILER_DIR). vLLM writes where the
server was told at start (its profiler config or VLLM_TORCH_PROFILER_DIR). Start a trace job's server with
DEBUG_CLR_GRAPH_PACKET_CAPTURE=0.
"""

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path


def post(base: str, path: str, body: dict, key: str | None, timeout: float) -> None:
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST")
    request.add_header("Content-Type", "application/json")
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # an HTTP error raises: rc != 0
        response.read()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--framework", required=True, choices=("sglang", "vllm"))
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--out")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--admin-key")
    args = parser.parse_args(argv)
    if args.framework == "vllm":
        post(args.base_url, "/start_profile", {}, args.admin_key, 600)
        time.sleep(args.seconds)
        post(args.base_url, "/stop_profile", {}, args.admin_key, 1800)
        print("window closed; the traces are in the server's profiler directory")
        return
    if not args.out:
        raise SystemExit("sglang needs --out")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    body = {
        "output_dir": str(out),
        "num_steps": args.steps,
        "activities": ["CPU", "GPU"],
        "with_stack": False,
        "record_shapes": False,
        "profile_prefix": "window",
        "detailed_annotations": True,
    }
    post(args.base_url, "/start_profile", body, args.admin_key, 1200)
    deadline = time.monotonic() + max(args.seconds, 60)
    while time.monotonic() < deadline and not list(out.rglob("*.json.gz")):
        time.sleep(2)
    if not list(out.rglob("*.json.gz")):  # the load ended short of the steps: close the window
        post(args.base_url, "/stop_profile", {}, args.admin_key, 900)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline and not list(out.rglob("*.json.gz")):
            time.sleep(2)
    found = list(out.rglob("*.json.gz"))
    print(f"{len(found)} trace files in {out}")
    if not found:
        sys.exit(1)


if __name__ == "__main__":
    main()
