"""In a running server: the kernel symbols each AKLR kernel package has compiled, read from the compiled objects.

    PYTHONPATH=<this dir>:...  AKLR_SYMBOLS_OUT=<dir>     # the server's environment
    touch <dir>/dump                                       # after warm-up and load: every process writes <pid>.json

    python3 -I sitecustomize.py <dir>                      # one {schema file: [symbols]} over every <pid>.json

Without AKLR_SYMBOLS_OUT it only runs the sitecustomize it hides. Nothing is wrapped and nothing runs on the launch
path: a thread looks for the trigger file, and a dump walks the heap once (do not trigger inside a timed window).

AKLR imports a kernel as the package ``_aklr_<language>_<first 16 digits of the kernel's content hash>``, which is
what ties a compiled object to its schema files. Read: FlyDSL (the ``kernel_metadata`` of the compiled module) and
Triton (``CompiledKernel.name``). Not read: HIP and HSACO.

A symbol listed is one that was compiled in this process, over all shapes it compiled: a kernel that only some row
counts launch is listed too. ``per_compile`` keeps the symbols of each compilation apart.
"""

from __future__ import annotations

import atexit
import gc
import hashlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

PACKAGE = re.compile(r"^_aklr_(flydsl|triton)_([0-9a-f]{16})(?:\.|$)")
KERNEL = re.compile(r'#gpu\.kernel_metadata<"([^"]+)"')


def _flydsl(function):
    """[[symbol, ...] of each compilation] of a flyc.jit function."""
    artifacts = list(getattr(function, "_mem_cache", {}).values())
    last = getattr(function, "_last_compiled", None)
    if last and all(last[1] is not a for a in artifacts):
        artifacts.append(last[1])
    found = [sorted(set(KERNEL.findall(getattr(a, "_ir_text", "") or ""))) for a in artifacts]
    return [names for names in found if names], len(artifacts)


def _triton(function):
    found = []
    for entry in list(getattr(function, "device_caches", {}).values()):
        for kernel in list(entry[0].values()):
            name = getattr(kernel, "name", None)
            if isinstance(name, str):
                found.append([name])
    return found, len(found)


def collect() -> dict:
    """{"kernels": {"<language>:<hash>": {module, per_compile}}, "unread": [modules compiled but not readable]}."""
    kernels, unread = {}, set()
    for obj in gc.get_objects():
        classes = {c.__name__ for c in type(obj).__mro__}
        if "JitFunction" in classes:
            python, read = getattr(obj, "func", None), _flydsl
        elif "JITFunction" in classes:
            python, read = getattr(obj, "fn", None), _triton
        else:
            continue
        module = getattr(python, "__module__", "") or ""
        package = PACKAGE.match(module)
        if not package:
            continue
        found, compiled = read(obj)
        if compiled and not found:
            unread.add(module)
        if found:
            entry = kernels.setdefault(f"{package[1]}:{package[2]}", {"module": module, "per_compile": []})
            for names in found:
                if names not in entry["per_compile"]:
                    entry["per_compile"].append(names)
    return {"kernels": kernels, "unread": sorted(unread)}


def kernel_hash(kernel: dict) -> str:
    """AKLR's KernelSpec.content_hash, from a schema's json."""
    parts = {
        "entry_point": kernel["entry_point"],
        "sources": [[s["path"], s["content"]] for s in kernel["sources"]],
    }
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def schema_files(package_dir, wanted: set) -> dict:
    """{"<language>:<hash>": [schema file relative to the aklr package]} for the wanted kernels."""
    found = {}
    for path in Path(package_dir).rglob("impls/**/*.json"):
        try:
            kernel = json.loads(path.read_text())["kernel"]
            key = f"{kernel['language']}:{kernel_hash(kernel)}"
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if key in wanted:
            found.setdefault(key, []).append(str(path.relative_to(package_dir)))
    return found


def dump(directory) -> Path:
    out = collect()
    package = sys.modules.get("aklr")
    files = {}
    if package and out["kernels"]:
        files = schema_files(Path(package.__file__).parent, set(out["kernels"]))
    for key, entry in out["kernels"].items():
        entry["schemas"] = sorted(files.get(key, []))
        entry["symbols"] = sorted({n for names in entry["per_compile"] for n in names})
    out.update(pid=os.getpid(), argv=sys.argv[:4], time=time.time())
    path = Path(directory) / f"{os.getpid()}.json"
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(out, indent=1))
    scratch.replace(path)
    return path


def merged(directory) -> dict:
    """{schema file: [symbols]} over every process's dump; kernels no schema file matched keep their hash key."""
    out = {}
    for path in sorted(Path(directory).glob("*.json")):
        for key, entry in json.loads(path.read_text())["kernels"].items():
            for name in entry["schemas"] or [key]:
                out[name] = sorted(set(out.get(name, [])) | set(entry["symbols"]))
    return out


def _watch(directory) -> None:
    trigger, seen = Path(directory) / "dump", None
    while True:
        time.sleep(2)
        try:
            stamp = trigger.stat().st_mtime_ns
        except OSError:
            continue
        if stamp != seen:
            seen = stamp
            try:
                dump(directory)
            except Exception as error:  # the server goes on whatever happens here
                print(
                    f"live_symbols: dump failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True
                )


def start(directory) -> None:
    Path(directory).mkdir(parents=True, exist_ok=True)

    def thread():
        threading.Thread(target=_watch, args=(directory,), name="live_symbols", daemon=True).start()

    thread()
    os.register_at_fork(after_in_child=thread)

    def last():
        if any(m.startswith("_aklr_") for m in list(sys.modules)):
            dump(directory)

    atexit.register(last)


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


if __name__ == "__main__":
    print(json.dumps(merged(sys.argv[1]), indent=1))
else:
    if os.environ.get("AKLR_SYMBOLS_OUT") and not getattr(sys, "_aklr_live_symbols", False):
        sys._aklr_live_symbols = True
        start(os.environ["AKLR_SYMBOLS_OUT"])
    chain()
