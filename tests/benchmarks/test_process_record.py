# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What a served process says of itself when the process record is mounted, run as a server would run it: a Python
started with the record's directory on PYTHONPATH, over stand-ins for the libraries."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from workload import profile

STAND_INS = {
    "aklr/__init__.py": "",
    "aklr/plugins/__init__.py": "",
    "aklr/plugins/sglang/__init__.py": "",
    "sglang/__init__.py": "__version__ = '1.0.0'\n",
    "aiter/__init__.py": "",
    "aiter/plugin.py": "def status():\n    return {'enabled': ['aklr'], 'config_source': 'environment'}\n",
    "torch/__init__.py": """\
import os


class distributed:
    is_available = staticmethod(lambda: True)
    is_initialized = staticmethod(lambda: not os.environ.get("NO_GROUP"))
    get_rank = staticmethod(lambda: 3)
    get_world_size = staticmethod(lambda: 8)


class cuda:
    is_initialized = staticmethod(lambda: not os.environ.get("NO_CUDA"))
    device_count = staticmethod(lambda: 2)
    memory_allocated = staticmethod(lambda card: 1024 * card)

    @staticmethod
    def get_device_properties(card):
        if os.environ.get("NO_CUDA") or os.environ.get("NO_UUID"):
            raise RuntimeError(f"no properties of card {card}")
        return type("Properties", (), {"uuid": f"uuid-of-card-{card}"})
""",
    "sitecustomize.py": "import os, pathlib\nif os.environ.get('NEXT_RAN'):\n    pathlib.Path(os.environ['NEXT_RAN']).touch()\n",
}
SECRET = "do-not-write-this-down"


@pytest.fixture
def serve(tmp_path):
    """Run a program the way a server process of a profile with --keep-sources runs."""
    site = tmp_path / "site"
    for name, text in STAND_INS.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text(text)

    def run(program, **env):
        env = {
            "PATH": os.environ["PATH"],
            "PYTHONPATH": f"{profile.PROCESS_RECORD}{os.pathsep}{site}",
            "PS_PROCESS_RECORD_DIR": str(tmp_path / "processes"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "AKLR_AITER_PLUGIN": "1",
            "AKLR_SGLANG_PLUGIN": "1",
            "AKLR_OTHER_SETTING": SECRET,
            "SERVICE_API_KEY": SECRET,
            "NEXT_RAN": str(tmp_path / "next_ran"),
        } | env
        subprocess.run([sys.executable, "-c", program], env=env, cwd=tmp_path, check=True, timeout=120)
        written = sorted((tmp_path / "processes").glob("process.*.json"))
        return [(path, json.loads(path.read_text())) for path in written]

    return run


def test_a_model_process_states_its_switches_libraries_and_provider(serve, tmp_path):
    ((path, said),) = serve("import torch, sglang, aiter.plugin, aklr.plugins.sglang")
    assert path.name == f"process.{said['pid']}.json"
    assert said["schema"] == "aklr-server-process/1" and said["model_process"] is True
    assert said["env"] == {"AKLR_AITER_PLUGIN": "1", "AKLR_SGLANG_PLUGIN": "1"}
    assert (said["rank"], said["world_size"], said["cards"], said["unread"]) == (3, 8, ["uuid-of-card-1"], {})
    assert said["plugin"] == {"registered": True}
    assert said["aiter"] == {"interface": True, "enabled": ["aklr"]}
    assert set(said["imports"]) == {"sglang", "amd-aiter", "aklr"}
    assert said["imports"]["sglang"]["file"] == str(tmp_path / "site/sglang/__init__.py")
    assert SECRET not in path.read_text()
    assert (tmp_path / "next_ran").exists()  # the sitecustomize the record's hides still runs


def test_a_process_without_a_card_or_a_provider_says_so(serve):
    ((_, said),) = serve("import aiter")
    assert said["model_process"] is False and said["plugin"] == {"registered": False}
    assert said["aiter"] == {"interface": True, "enabled": []}
    assert (said["rank"], said["world_size"], said["cards"]) == (None, None, None)
    assert said["unread"] == {"rank": "torch is not loaded", "cards": "torch is not loaded"}


@pytest.mark.parametrize(
    "env, rank, cards, unread",
    [
        ("NO_GROUP", None, ["uuid-of-card-1"], {"rank": "torch.distributed is not initialized"}),
        ("NO_CUDA", 3, None, {"cards": "CUDA is not initialized"}),
        ("NO_UUID", 3, None, {"cards": "RuntimeError: no properties of card 1"}),
    ],
)
def test_what_cannot_be_read_is_null_with_the_reason(serve, env, rank, cards, unread):
    ((_, said),) = serve("import torch, aiter", **{env: "1"})
    assert (said["rank"], said["cards"], said["unread"]) == (rank, cards, unread)


def test_what_was_read_stays_when_the_group_and_the_memory_are_gone(serve):
    gone = "torch.distributed.is_initialized = lambda: False; torch.cuda.memory_allocated = lambda card: 0"
    program = f"import time, torch, aiter; time.sleep(3); {gone}; import sglang"  # the exit writes again, sglang now in
    ((_, said),) = serve(program)
    assert "sglang" in said["imports"] and said["model_process"] is True
    assert (said["rank"], said["world_size"], said["cards"], said["unread"]) == (3, 8, ["uuid-of-card-1"], {})


def test_a_process_that_loads_neither_library_writes_nothing(serve):
    assert serve("import json") == []


def test_nothing_is_written_where_no_directory_is_named(serve):
    assert serve("import aiter, aklr", PS_PROCESS_RECORD_DIR="") == []
