# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The card-less check says something only where the image runs the AITER the card will run, and only one line for each
entry and size. What runs inside the image is stood in for."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.supplement import native_check, native_in_image  # noqa: E402

COMMIT = "a" * 40


def installed(monkeypatch, info):
    held = SimpleNamespace(read_text=lambda name: info if info is None else json.dumps(info))
    monkeypatch.setattr(native_in_image, "distribution", lambda name: held)


def test_the_aiter_of_an_image_is_the_commit_it_was_installed_from(monkeypatch):
    installed(monkeypatch, {"url": "git+https://example.invalid/aiter", "vcs_info": {"commit_id": COMMIT}})
    assert native_in_image.installed_aiter() == COMMIT


def test_a_checkout_installed_in_place_says_its_own_commit(monkeypatch, tmp_path):
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    for words in (["init", "-q"], ["commit", "-qm", "aiter", "--allow-empty"]):
        subprocess.run([*git, *words], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    installed(monkeypatch, {"url": tmp_path.as_uri(), "dir_info": {"editable": True}})
    assert native_in_image.installed_aiter() == head


@pytest.mark.parametrize("info", [None, {"url": "file:///nowhere/at/all", "dir_info": {}}])
def test_a_version_that_cannot_be_read_is_no_version(monkeypatch, info):
    installed(monkeypatch, info)
    assert native_in_image.installed_aiter().startswith("unreadable")


def test_another_aiter_than_the_trees_says_nothing_of_any_entry(monkeypatch, tmp_path, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"aiter": "b" * 40, "entries": [{"schema": "s.json", "rows": [{}]}]}))
    installed(monkeypatch, {"vcs_info": {"commit_id": COMMIT}})
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(native_in_image, "stand_in", lambda *a: pytest.fail("nothing is stood in for"))
    with pytest.raises(SystemExit, match="install that one into the image"):
        native_in_image.main(str(plan), str(tmp_path))
    assert "FACTS" not in capsys.readouterr().out


def ran(code=0, out="", err=""):
    return SimpleNamespace(returncode=code, stdout=out, stderr=err)


def test_one_line_for_each_entry_and_size_is_taken_and_nothing_else():
    lines = ["FACTS {}", "FACTS {}"]
    assert native_check.facts_of(ran(out="\n".join(["IMPORTS {}", *lines])), 2) == lines


@pytest.mark.parametrize(
    "done, why",
    [
        (None, "did not end"),
        (ran(out="FACTS {}"), "1 of 2 lines"),
        (ran(out="FACTS {}\nFACTS {}\nFACTS {}"), "3 of 2 lines"),
        (
            ran(code=1, out="FACTS {}\nFACTS {}", err="install that one into the image"),
            "exit 1(.|\n)*install",
        ),
    ],
)
def test_a_check_that_did_not_end_well_gives_no_lines(done, why):
    with pytest.raises(SystemExit, match=why):
        native_check.facts_of(done, 2)


def test_no_card_is_shown_inside_whatever_the_image_or_the_server_set():
    config = {"config": {"Env": ["PATH=/usr/bin", "HIP_VISIBLE_DEVICES=0"]}}
    env = native_check.environment(config, "/tmp/x", ["ROCR_VISIBLE_DEVICES=1", "A=b"])
    seen = dict(word.split("=", 1) for word in env)  # the last of a name is what `env` keeps
    assert seen["HIP_VISIBLE_DEVICES"] == seen["ROCR_VISIBLE_DEVICES"] == ""
    assert seen["PATH"] == "/tmp/x/bin:/usr/bin" and seen["A"] == "b" and seen["PYTHONPATH"] == "/tmp/x/tree"


def test_the_schema_files_of_a_plan_have_to_be_of_one_card(tmp_path):
    cards = {"a.json": "MI355X", "b.json": "MI355X", "c.json": "MI300X"}
    for name, hardware in cards.items():
        target = {"arch": "gfx950" if hardware == "MI355X" else "gfx942", "hardware": hardware}
        (tmp_path / name).write_text(json.dumps({"kernel": {"targets": [target]}}))
    assert (
        native_check.target_of(tmp_path, [{"schema": "a.json"}, {"schema": "b.json"}])["hardware"] == "MI355X"
    )
    with pytest.raises(SystemExit, match="not of one card"):
        native_check.target_of(tmp_path, [{"schema": "a.json"}, {"schema": "c.json"}])
