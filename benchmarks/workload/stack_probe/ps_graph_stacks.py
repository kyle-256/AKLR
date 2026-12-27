# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Has the stacks of SGLang's graph captures recorded by ps_stacks.py instead of torch's Python tracer (README.md). No
file of SGLang changes: the name ``profile`` in its module that builds the captures' profiler is replaced, so that a
profiler asked for stacks records them on the capturing thread. How the stacks of each exported trace were taken, and
what went wrong, is written to status_<pid>.json; nothing here raises into the server."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sys
import threading
from pathlib import Path

TARGET = "sglang.srt.model_executor.runner_backend.capture_profile"
_lock = threading.Lock()


class Probe:
    def __init__(self, out: str, stacks):
        self.out, self.stacks = Path(out), stacks
        self.said = {"pid": os.getpid(), "patched": [], "problems": [], "graph_captures": []}

    def write(self) -> None:
        with _lock:
            try:
                self.out.mkdir(parents=True, exist_ok=True)
                partial = self.out / f".status_{os.getpid()}.tmp"
                partial.write_text(json.dumps(self.said, indent=1))
                partial.replace(self.out / f"status_{os.getpid()}.json")
            except OSError as error:
                _say(f"status not written: {error}")

    def problem(self, text: str) -> None:
        _say(text)
        self.said["problems"].append(text)
        self.write()

    def record(self, file: str, said: dict) -> None:
        self.said["graph_captures"].append({"file": Path(file).name, **said})
        self.write()


def _say(text: str) -> None:
    print(f"graph capture stacks: {text}", file=sys.stderr, flush=True)


def _without_stacks(plain: Path, path: str) -> None:
    """``plain`` at ``path`` as torch's own export would have written it."""
    if path.endswith(".gz"):
        with plain.open("rb") as written, gzip.open(path, "wb", compresslevel=1) as packed:
            shutil.copyfileobj(written, packed, 1 << 20)
    else:
        shutil.copyfile(plain, path)


def thread_stacked(base, probe: Probe):
    """``base``, torch's profiler: a Python stack it is asked for is taken on the thread that records instead."""

    class ThreadStacked(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._ps_asked = self.with_stack  # whether stacks were asked for
            self._ps_own = False  # whether this thread records them
            self._ps_why = None  # why it does not
            self._ps_theirs = None  # the thread's profile function, where torch's tracer takes the stacks
            self._ps_recording = None

        def prepare_trace(self):
            if self._ps_asked:
                other = sys.getprofile()
                self._ps_own = other is None
                self._ps_why, self._ps_theirs = None, other
                if not self._ps_own:
                    kind = f"{type(other).__module__}.{type(other).__qualname__}"
                    self._ps_why = f"this thread already had a profile function ({kind})"
                self.with_stack = not self._ps_own
            super().prepare_trace()

        def start_trace(self):
            super().start_trace()
            self._ps_recording = None
            if self._ps_own:
                try:
                    recording = probe.stacks.Stacks()
                    recording.start()
                    self._ps_recording = recording
                except Exception as error:  # noqa: BLE001
                    self._ps_why = f"the recording did not start: {type(error).__name__}: {error}"

        def stop_trace(self):
            try:
                if self._ps_recording is not None:
                    self._ps_recording.stop()
            except Exception as error:  # noqa: BLE001
                self._ps_recording, self._ps_why = None, f"the recording did not stop: {error}"
            finally:
                super().stop_trace()
                # torch's tracer leaves the thread with no profile function when it stops
                if callable(self._ps_theirs) and sys.getprofile() is None:
                    sys.setprofile(self._ps_theirs)

        def export_chrome_trace(self, path: str):
            if not self._ps_own:
                super().export_chrome_trace(path)
                if self._ps_asked:
                    probe.record(path, {"by": "torch", "why": self._ps_why})
                return
            recording, self._ps_recording = self._ps_recording, None
            plain = Path(f"{path}.plain.json")
            super().export_chrome_trace(str(plain))
            try:
                if recording is None:
                    raise probe.stacks.StacksError(self._ps_why or "no recording was made")
                said = probe.stacks.write(recording, plain, Path(path))
            except Exception as error:  # noqa: BLE001
                # the trace is kept, with no stacks: the evidence check refuses it
                said = {"by": "none", "why": f"{type(error).__name__}: {error}"}
                probe.problem(f"{Path(path).name} has no stacks: {said['why']}")
                _without_stacks(plain, path)
            finally:
                plain.unlink(missing_ok=True)
            probe.record(path, said)

    return ThreadStacked


def patch(probe: Probe, module) -> None:
    original = getattr(module, "profile", None)
    if original is None or not hasattr(module, "create_cuda_capture_profile"):
        probe.problem(f"{module.__name__} is not the module read here: torch takes the captures' stacks")
        return
    traced = thread_stacked(original, probe)

    def profile(*args, **kwargs):
        return (traced if kwargs.get("with_stack") else original)(*args, **kwargs)

    module.profile = profile
    probe.said["patched"].append("capture_profile.profile")
    probe.write()


def _patch(probe: Probe, module) -> None:
    try:
        patch(probe, module)
    except Exception as error:  # noqa: BLE001
        probe.problem(f"{module.__name__} not patched: {type(error).__name__}: {error}")


class Finder:
    """Patches the module once it has run; where it is and how it loads stay the other finders' own."""

    def __init__(self, probe: Probe):
        self.probe = probe

    def find_spec(self, name, path=None, target=None):
        if name != TARGET:
            return None
        for finder in sys.meta_path:
            find = getattr(finder, "find_spec", None)
            if finder is self or find is None:
                continue
            if spec := find(name, path, target):
                break
        else:
            return None
        run = getattr(spec.loader, "exec_module", None)
        if run is None:
            self.probe.problem(f"{name} is loaded by {type(spec.loader).__name__}, which cannot be followed")
            return spec

        def exec_module(module):
            run(module)
            _patch(self.probe, module)

        spec.loader.exec_module = exec_module
        return spec


def start(out: str, stacks) -> Probe:
    """``stacks``: the module ps_stacks."""
    probe = Probe(out, stacks)
    if TARGET in sys.modules:
        _patch(probe, sys.modules[TARGET])
    sys.meta_path.insert(0, Finder(probe))
    return probe
