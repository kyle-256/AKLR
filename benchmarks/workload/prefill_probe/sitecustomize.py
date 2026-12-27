# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Loads the prefill graph capture probe (ps_prefill_capture.py) into a server that has this directory on PYTHONPATH
and PS_PREFILL_CAPTURE_DIR set. The sitecustomize this one hides, if any, runs after it."""

import importlib.util
import os
import sys
from pathlib import Path


def chain() -> None:
    """Run the next sitecustomize after this one on sys.path (only after: one before this has run already)."""
    here = Path(__file__).resolve().parent
    entries = [Path(entry or ".").resolve() for entry in sys.path]
    for entry in entries[entries.index(here) + 1 :] if here in entries else []:
        found = entry / "sitecustomize.py"
        if entry != here and found.is_file():
            spec = importlib.util.spec_from_file_location("_after_prefill_probe_sitecustomize", found)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return


def prefill_capture(out: str) -> None:
    """Start the probe (ps_prefill_capture.py beside this file); one that fails says so and stays out."""
    try:
        spec = importlib.util.spec_from_file_location(
            "ps_prefill_capture", Path(__file__).resolve().parent / "ps_prefill_capture.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.start(out)
    except Exception as error:  # noqa: BLE001
        print(
            f"prefill graph capture probe not started: {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )


if os.environ.get("PS_PREFILL_CAPTURE_DIR"):
    prefill_capture(os.environ["PS_PREFILL_CAPTURE_DIR"])
chain()
