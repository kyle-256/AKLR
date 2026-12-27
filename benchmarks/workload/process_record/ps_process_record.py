# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""One server process's own statement of what it runs: AKLR's switches as the process has them, the engine, AITER and
AKLR it imported (file, version, commit), whether AKLR is a provider of AITER's plugin interface, and where it stands:
its rank in torch.distributed and the cards it holds.

sitecustomize.py calls start() where PS_PROCESS_RECORD_DIR is set. A process that has loaded AKLR or AITER writes
process.<pid>.json there (schema aklr-server-process/1), again when what it would say changes, and at exit. Nothing is
wrapped and no call is watched: a thread looks at what is loaded. Of the environment, only the switches named in
SWITCHES are written.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import re
import sys
import threading
import time
from importlib import metadata
from pathlib import Path

SCHEMA = "aklr-server-process/1"
SWITCHES = ("AKLR_AITER_PLUGIN", "AKLR_SGLANG_PLUGIN", "AKLR_VLLM_PLUGIN", "AKLR_DISABLE", "AITER_PLUGINS")
LIBRARIES = {"sglang": "sglang", "vllm": "vllm", "aiter": "amd-aiter", "aklr": "aklr"}  # module: distribution
INSTALLED = {"site-packages", "dist-packages"}
EVERY_S = 2.0


def head_of(git: Path) -> str | None:
    """The commit a checkout's .git stands at; a worktree's .git is a file that names its directory."""
    if git.is_file():
        git = git.parent / git.read_text().partition("gitdir:")[2].strip()
    head = git / "HEAD"
    if not head.is_file():
        return None
    said = head.read_text().strip()
    if not said.startswith("ref: "):
        return said
    common = git / "commondir"
    shared = git / common.read_text().strip() if common.is_file() else git
    ref = said[5:]
    for root in (git, shared):
        if (root / ref).is_file():
            return (root / ref).read_text().strip()
    packed = shared / "packed-refs"
    lines = packed.read_text().splitlines() if packed.is_file() else []
    return next((line.split()[0] for line in lines if line.endswith(" " + ref)), None)


def commit_of(distribution: str, version: str | None, path: str) -> str | None:
    """Of an installed package, what its distribution says; of one imported from anywhere else, its checkout's HEAD."""
    resolved = Path(path).resolve()  # an import path may be a directory of links into the checkout
    if not INSTALLED & set(resolved.parts):
        git = next((parent / ".git" for parent in resolved.parents if (parent / ".git").exists()), None)
        return git and head_of(git)
    if found := re.search(r"\+g([0-9a-f]{7,40})", version or ""):
        return found[1]
    try:
        url = json.loads(metadata.distribution(distribution).read_text("direct_url.json") or "{}")
    except (metadata.PackageNotFoundError, ValueError):
        return None
    return (url.get("vcs_info") or {}).get("commit_id")


def imported() -> dict:
    out = {}
    for module, distribution in LIBRARIES.items():
        loaded = sys.modules.get(module)
        if loaded is None:
            continue
        path = getattr(loaded, "__file__", None) or next(iter(getattr(loaded, "__path__", [])), None)
        try:
            version = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            version = getattr(loaded, "__version__", None)
        out[distribution] = {
            "version": version,
            "file": path,
            "commit": commit_of(distribution, version, path) if path else None,
        }
    return out


def aiter_said() -> dict:
    """Whether this AITER has a plugin interface, and who is enabled as a provider of it."""
    plugin = sys.modules.get("aiter.plugin")
    if plugin is None:
        try:
            found = importlib.util.find_spec("aiter.plugin") is not None  # asks without importing it
        except (ImportError, ValueError):
            found = False
        return {"interface": found, "enabled": []}
    return {"interface": True, "enabled": sorted(plugin.status().get("enabled") or ())}


def holds_a_card() -> bool:
    """A rank of a torch.distributed group with card memory: what runs the model. Asking never starts CUDA."""
    torch = sys.modules.get("torch")
    try:
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return False
        cards = range(torch.cuda.device_count()) if torch.cuda.is_initialized() else ()
        return sum(torch.cuda.memory_allocated(card) for card in cards) > 0
    except Exception:  # noqa: BLE001 -- no torch, or one half imported
        return False


def rank_said() -> tuple[tuple[int, int] | None, str | None]:
    """((rank, world size) of this process in torch.distributed, why it is not known)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None, "torch is not loaded"
    try:
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return None, "torch.distributed is not initialized"
        return (int(torch.distributed.get_rank()), int(torch.distributed.get_world_size())), None
    except Exception as error:  # noqa: BLE001 -- one half imported, or a group that is gone
        return None, f"{type(error).__name__}: {error}"[:200]


def cards_said() -> tuple[list[str] | None, str | None]:
    """(the UUIDs of the cards this process holds memory on, why they are not known). A card's number in the process says
    nothing: an engine may show each process one card alone. Asking never starts CUDA."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None, "torch is not loaded"
    try:
        if not torch.cuda.is_initialized():
            return None, "CUDA is not initialized"
        held = [card for card in range(torch.cuda.device_count()) if torch.cuda.memory_allocated(card) > 0]
        return [str(torch.cuda.get_device_properties(card).uuid) for card in held], None
    except Exception as error:  # noqa: BLE001
        return None, f"{type(error).__name__}: {error}"[:200]


class Record:
    def __init__(self, out: Path) -> None:
        self.out, self.written, self.model_process, self.failed = out, None, False, False
        self.forget()

    def forget(self) -> None:
        self.rank, self.cards = None, set()

    def place(self) -> dict:
        """Where the process stands. What was read once stays: at exit the group is gone and the memory given back.
        What was never read is null, with the reason in ``unread``."""
        rank, why_rank = rank_said()
        self.rank = rank or self.rank
        cards, why_cards = cards_said()
        self.cards.update(cards or ())
        said = {"rank": None, "world_size": None, "cards": None, "unread": {}}
        if self.rank:
            said["rank"], said["world_size"] = self.rank
        else:
            said["unread"]["rank"] = why_rank
        if self.cards or cards is not None:
            said["cards"] = sorted(self.cards)
        else:
            said["unread"]["cards"] = why_cards
        return said

    def statement(self) -> dict | None:
        # once true it stays: at exit the memory is given back
        self.model_process = self.model_process or holds_a_card()
        if not (self.model_process or "aklr" in sys.modules or "aiter" in sys.modules):
            return None
        said = {
            "schema": SCHEMA,
            "pid": os.getpid(),
            "model_process": self.model_process,
            "env": {name: os.environ[name] for name in SWITCHES if name in os.environ},
            "imports": imported(),
            "plugin": {"registered": any(f"aklr.plugins.{f}" in sys.modules for f in ("sglang", "vllm"))},
            **self.place(),
        }
        if "aiter" in sys.modules:
            said["aiter"] = aiter_said()
        return said

    def write(self) -> None:
        try:
            said = self.statement()
            text = said and json.dumps(said, sort_keys=True)
            if not text or text == self.written:
                return
            self.out.mkdir(parents=True, exist_ok=True)
            part = self.out / f".process.{os.getpid()}.part"
            part.write_text(text)
            os.replace(part, self.out / f"process.{os.getpid()}.json")
            self.written = text
        except Exception as error:  # noqa: BLE001 -- the server is not disturbed
            if not self.failed:
                self.failed = True
                print(f"process record: {type(error).__name__}: {error}", file=sys.stderr, flush=True)

    def watch(self) -> None:
        while True:
            time.sleep(EVERY_S)
            self.write()


def start(out: str) -> Record:
    record = Record(Path(out))

    def listen() -> None:
        record.written, record.model_process = None, False  # a forked child speaks for itself
        record.forget()
        threading.Thread(target=record.watch, name="process-record", daemon=True).start()

    listen()
    os.register_at_fork(after_in_child=listen)
    atexit.register(record.write)
    return record
