"""Loads card_probe.py into a server that has this directory on PYTHONPATH and PS_CARD_PROBE set. The sitecustomize
this one hides, if any, runs after it."""

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def chain():
    """Run the next sitecustomize after this one on sys.path (only after: one before this has run already)."""
    entries = [Path(entry or ".").resolve() for entry in sys.path]
    for entry in entries[entries.index(HERE) + 1 :] if HERE in entries else []:
        found = entry / "sitecustomize.py"
        if entry != HERE and found.is_file():
            spec = importlib.util.spec_from_file_location("_after_card_probe_sitecustomize", found)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return


def start(config):
    """Start the probe. One that fails says so and stays out: the judge then finds no line of it."""
    try:
        spec = importlib.util.spec_from_file_location("card_probe", HERE / "card_probe.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.start(config)
    except Exception as error:  # noqa: BLE001
        print(f"card probe not started: {type(error).__name__}: {error}", file=sys.stderr, flush=True)


if os.environ.get("PS_CARD_PROBE"):
    start(os.environ["PS_CARD_PROBE"])
chain()
