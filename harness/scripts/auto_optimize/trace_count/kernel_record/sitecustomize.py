"""Records which AKLR kernels went into a CUDA graph capture, to tell them apart from kernels of the same name.

Put this directory first on a server's PYTHONPATH and set

    KH_OUT=<directory>           one kernel_record.<pid>.json a process, rewritten every few seconds
    KH_ARMED=<file>   (optional) calls outside a capture are counted only once it exists; calls inside one always are

Without KH_OUT it only runs the image's own sitecustomize. Timing runs go without it.

It wraps KernelDispatcher.dispatch, which every kernel of a dispatched AKLR op is launched through (aiter's provider
included). Not seen: the DeepSeek-V4.1 and V4 Pro monokernels and KDA prefill's two planning helpers, which launch
directly. For each call it keeps the contract, the schema, the kernel's entry symbol (the trace's kernel name starts
with it), the rows (first dim of the first tensor argument), whether the stream was capturing and which capture,
and whether a kernel ran or why not. Counting is in memory; a background thread writes the file.
"""

from __future__ import annotations

import atexit
import functools
import importlib.abc
import importlib.util
import json
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

TARGET = "aklr.core.runtime.dispatch._dispatcher"
FIELDS = ("contract", "schema", "symbol", "rows", "when", "capture", "outcome")
COUNTS: Counter = Counter()
LOCK = threading.Lock()
STATE = {"writer": None, "armed": False, "captures": 0, "open": None, "errors": 0, "rank": None}


def fail(error: Exception) -> None:
    """A recorder never breaks the server: say so once, count the rest (the file carries the count)."""
    STATE["errors"] += 1
    if STATE["errors"] == 1:
        print(f"[kernel_record] {type(error).__name__}: {error}", file=sys.stderr)


def rank(torch) -> int:
    if STATE["rank"] is None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            STATE["rank"] = torch.distributed.get_rank()
        else:
            return int(os.environ.get("RANK") or -1)
    return STATE["rank"]


def flush(torch) -> None:
    with LOCK:
        items = list(COUNTS.items())
    doc = {
        "format": "kernel-record/1",
        "pid": os.getpid(),
        "rank": rank(torch),
        "armed": STATE["armed"],
        "captures": STATE["captures"],
        "errors": STATE["errors"],
        "records": [dict(zip(FIELDS, key), calls=n) for key, n in items],
    }
    path = Path(os.environ["KH_OUT"]) / f"kernel_record.{os.getpid()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc))
    os.replace(tmp, path)


def start_writer(torch) -> None:
    """One writer a process (a forked child starts its own)."""
    STATE["writer"] = os.getpid()
    armed = os.environ.get("KH_ARMED")
    STATE["armed"] = not armed

    def loop() -> None:
        written = None
        while True:
            try:
                if not STATE["armed"] and os.path.exists(armed):
                    STATE["armed"] = True
                state = (sum(COUNTS.values()), STATE["armed"], STATE["errors"])
                if state != written:
                    flush(torch)
                    written = state
            except Exception as error:  # noqa: BLE001
                fail(error)
            time.sleep(1.0)

    threading.Thread(target=loop, daemon=True, name="kernel_record").start()
    atexit.register(flush, torch)


def note(torch, fallback, dispatcher, call, result) -> None:
    capturing = torch.cuda.is_current_stream_capturing()
    if STATE["writer"] != os.getpid():
        start_writer(torch)
    if not capturing and not STATE["armed"]:
        return
    outcome = result.value if isinstance(result, fallback) else "ran"
    schema = symbol = None
    if outcome == "ran" and dispatcher.table is not None:
        _, _, runnable = dispatcher.table.lookup(
            call
        )  # no side effects; the call above marked its key warmed
        metadata = getattr(runnable, "metadata", None)
        if metadata is not None:
            schema, symbol = metadata.schema_name, metadata.misc.get("entry_symbol")
    rows = next((int(v.shape[0]) for v in call.values() if isinstance(v, torch.Tensor) and v.dim()), None)
    key = (
        dispatcher.contract.contract_id,
        schema,
        symbol,
        rows,
        "capture" if capturing else "eager",
        STATE["open"] if capturing else None,
        outcome,
    )
    with LOCK:
        COUNTS[key] += 1


def patch_captures(torch) -> None:
    """Number the captures (a segmented graph captures once a segment)."""
    cls = torch.cuda.CUDAGraph
    begin, end = cls.capture_begin, cls.capture_end

    @functools.wraps(begin)
    def capture_begin(self, *args, **kwargs):
        out = begin(self, *args, **kwargs)
        STATE["captures"] += 1
        STATE["open"] = STATE["captures"]
        return out

    @functools.wraps(end)
    def capture_end(self, *args, **kwargs):
        STATE["open"] = None
        return end(self, *args, **kwargs)

    cls.capture_begin, cls.capture_end = capture_begin, capture_end


def install(module) -> None:
    cls = module.KernelDispatcher
    if getattr(cls, "_kernel_record", False):  # a second copy of this hook would count every call twice
        return
    original, fallback, torch = cls.dispatch, module.FallbackReason, module.torch

    @functools.wraps(original)
    def dispatch(self, call):
        result = original(self, call)
        try:
            note(torch, fallback, self, call, result)
        except Exception as error:  # noqa: BLE001
            fail(error)
        return result

    cls.dispatch = dispatch
    cls._kernel_record = True
    try:
        patch_captures(torch)
    except Exception as error:  # noqa: BLE001 -- calls are still counted, with no capture numbers
        fail(error)
    print(f"[kernel_record] recording dispatches to {os.environ['KH_OUT']}", file=sys.stderr)


class Finder(importlib.abc.MetaPathFinder):
    """Runs `install` on the dispatcher module right after it is first imported."""

    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            try:
                install(module)
            except Exception as error:  # noqa: BLE001
                fail(error)

        spec.loader.exec_module = exec_module
        return spec


def chain() -> None:
    """Run the sitecustomize this one hides, the next on sys.path."""
    here = Path(__file__).resolve().parent
    entries = [Path(entry or ".").resolve() for entry in sys.path]
    # only what comes after this one: picking any other would have two such hooks run each other for ever
    for entry in entries[entries.index(here) + 1 :] if here in entries else entries:
        found = entry / "sitecustomize.py"
        if entry != here and found.is_file():
            spec = importlib.util.spec_from_file_location("sitecustomize_hidden", found)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return


if os.environ.get("KH_OUT"):
    if TARGET in sys.modules:
        install(sys.modules[TARGET])
    else:
        sys.meta_path.insert(0, Finder())
chain()
