# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Loads the graph captures' stack recorder (ps_graph_stacks.py) into a server that has this directory on PYTHONPATH
and PS_CAPTURE_STACKS_DIR set. The sitecustomize this one hides, if any, runs after it."""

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
            spec = importlib.util.spec_from_file_location("_after_stack_probe_sitecustomize", found)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return


def beside(name: str):
    """A module of this directory."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def graph_stacks(out: str) -> None:
    """Start the recorder; one that fails says so and stays out."""
    try:
        beside("ps_graph_stacks").start(out, beside("ps_stacks"))
    except Exception as error:  # noqa: BLE001
        print(
            f"graph capture stacks not started: {type(error).__name__}: {error}", file=sys.stderr, flush=True
        )


if os.environ.get("PS_CAPTURE_STACKS_DIR"):
    graph_stacks(os.environ["PS_CAPTURE_STACKS_DIR"])
chain()
