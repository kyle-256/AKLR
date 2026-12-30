"""What a confined program leaves is taken only as files and directories of its own: no link is followed out of the
sandbox, on the way to it either, nothing special is opened and there is a limit on how much."""

import json
import os
import re
import signal
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover import sandbox  # noqa: E402
from discover.patch import verify, write  # noqa: E402

CALLS = "calls.pid1.0.jsonl"


@pytest.fixture
def outside(tmp_path):
    """A file of the host's that nothing a confined program leaves may bring along."""
    (tmp_path / "host").mkdir()
    (tmp_path / "host" / CALLS).write_text("not the program's\n")
    return tmp_path / "host" / CALLS


def made(tmp_path):
    (tmp_path / "scratch/home/calls").mkdir(parents=True)
    return tmp_path / "scratch"


def nothing_taken(tmp_path, why):
    assert why
    assert not (tmp_path / "taken").exists() or not any((tmp_path / "taken").rglob("*"))


def test_the_recorded_calls_are_taken(tmp_path):
    scratch = made(tmp_path)
    (scratch / "home/calls" / CALLS).write_text("{}\n")
    assert verify.collected(scratch, "home/calls", tmp_path / "taken") is None
    assert (tmp_path / "taken" / CALLS).read_text() == "{}\n"


def test_nothing_left_is_nothing_taken(tmp_path):
    (tmp_path / "scratch/home").mkdir(parents=True)
    assert verify.collected(tmp_path / "scratch", "home/calls", tmp_path / "taken") is None
    assert not (tmp_path / "taken").exists()


def test_a_file_that_is_a_link_is_not_followed(tmp_path, outside):
    scratch = made(tmp_path)
    (scratch / "home/calls" / CALLS).symlink_to(outside)
    nothing_taken(tmp_path, verify.collected(scratch, "home/calls", tmp_path / "taken"))


@pytest.mark.parametrize("linked", ["home/calls", "home"])
def test_a_directory_on_the_way_that_is_a_link_is_not_followed(tmp_path, outside, linked):
    scratch = made(tmp_path)
    at = scratch / linked
    target = outside.parent
    if linked == "home":
        (outside.parent / "calls").mkdir()
        (outside.parent / "calls" / CALLS).write_text("not the program's\n")
        (scratch / "home/calls").rmdir()
    at.rmdir()
    at.symlink_to(target)
    nothing_taken(tmp_path, verify.collected(scratch, "home/calls", tmp_path / "taken"))


def test_a_special_file_is_not_opened(tmp_path):
    scratch = made(tmp_path)
    os.mkfifo(scratch / "home/calls" / CALLS)
    nothing_taken(tmp_path, verify.collected(scratch, "home/calls", tmp_path / "taken"))


def test_more_than_the_job_takes_back_is_refused(tmp_path, monkeypatch):
    scratch = made(tmp_path)
    (scratch / "home/calls" / CALLS).write_text("x" * 11)
    monkeypatch.setattr(sandbox, "MADE_BYTES", 10)
    nothing_taken(tmp_path, verify.collected(scratch, "home/calls", tmp_path / "taken"))


def test_a_target_that_holds_something_is_not_written_over(tmp_path):
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken/kept").write_text("")
    with pytest.raises(SystemExit, match="there already"):
        verify.check("repo", "rev", {}, None, tmp_path / "image", calls=tmp_path / "taken")


HELD = "0123456789abcdef0123456789abcdef01234567"  # the AITER that the stand-in image says it holds


def run_of_a_check(tmp_path, monkeypatch, left, printed):
    """verify.check with the sandbox stood in for: ``left(directory)`` is what the patched code leaves, ``printed``
    the lines it prints."""
    (tmp_path / "image/rootfs/tmp").mkdir(parents=True)
    held = {"config": {"Env": ["PATH=/usr/bin", f"AITER_COMMIT={HELD}"]}}
    (tmp_path / "image/config.json").write_text(json.dumps(held))

    def tree_at(repo, base, patch, into):
        into.mkdir()

    def ran(command, limit):
        inside = next(a for a in command if a.endswith("/verify_in_image.py")).split("/")[-2]
        home = tmp_path / "image/rootfs/tmp" / inside / "home"
        (home / "calls").mkdir()
        left(home / "calls")
        return verify.subprocess.CompletedProcess(command, 0, "".join(f"{p}\n" for p in printed), "")

    monkeypatch.setattr(verify, "tree_at", tree_at)
    monkeypatch.setattr(verify, "held", ran)
    monkeypatch.setattr(os, "chown", lambda *args: None)
    case = {"device": {"arch": "a1", "hardware": "H1"}, "aiter": {"commit": HELD, "version": "1.0"}}
    return verify.check("repo", "rev", case, None, tmp_path / "image", calls=tmp_path / "calls")


SAID = 'FACTS {"verdict": "not_taken", "why": "no route"}'


def stood_in(tmp_path, monkeypatch, ran):
    """An image's directory and the sandbox stood in for by ``ran``; the case of a check of it."""
    (tmp_path / "image/rootfs/tmp").mkdir(parents=True)
    held = {"config": {"Env": ["PATH=/usr/bin", f"AITER_COMMIT={HELD}"]}}
    (tmp_path / "image/config.json").write_text(json.dumps(held))
    monkeypatch.setattr(verify, "tree_at", lambda repo, base, patch, into: into.mkdir())
    monkeypatch.setattr(verify, "held", ran)
    monkeypatch.setattr(os, "chown", lambda *args: None)
    return {"device": {"arch": "a1", "hardware": "H1"}, "aiter": {"commit": HELD, "version": "1.0"}}


def test_a_check_that_dies_says_by_what(tmp_path, monkeypatch):
    error = "PermissionError: [Errno 13] Permission denied: '/dev/null'"

    def died(command, limit):
        said = f'Traceback (most recent call last):\n  File "x.py", line 1\n{error}\n'
        return verify.subprocess.CompletedProcess(command, 1, "", said)

    case = stood_in(tmp_path, monkeypatch, died)
    result = verify.check("repo", "rev", case, None, tmp_path / "image")
    assert result["why"] == f"the check ended with exit 1: {error}" and result["log"][-1] == error


def test_a_check_that_is_told_to_end_leaves_no_directory_in_the_image(tmp_path, monkeypatch):
    def told(command, limit):
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("the signal did not end the check")

    case = stood_in(tmp_path, monkeypatch, told)
    (tmp_path / "case.json").write_text(json.dumps(case))
    words = ["verify.py", "--repo", "repo", "--base", "rev", "--case", str(tmp_path / "case.json")]
    words += ["--image", str(tmp_path / "image"), "--out", str(tmp_path / "out.json")]
    monkeypatch.setattr(sys, "argv", words)
    # a handler that does nothing: a program that installs none of its own then fails here instead of ending pytest
    before = signal.signal(signal.SIGTERM, lambda number, frame: None)
    try:
        with pytest.raises(SystemExit) as ended:
            verify.main()
    finally:
        signal.signal(signal.SIGTERM, before)
    assert ended.value.code == 128 + signal.SIGTERM
    assert list((tmp_path / "image/rootfs/tmp").iterdir()) == [] and not (tmp_path / "out.json").exists()


def test_a_check_takes_back_the_calls_it_recorded(tmp_path, monkeypatch):
    result = run_of_a_check(tmp_path, monkeypatch, lambda d: (d / CALLS).write_text("{}\n"), [SAID])
    assert result["verdict"] == "not_taken" and result["call_files"] == [CALLS]


def test_a_check_that_left_a_link_is_not_a_pass(tmp_path, monkeypatch, outside):
    result = run_of_a_check(tmp_path, monkeypatch, lambda d: (d / CALLS).symlink_to(outside), [SAID])
    assert result["verdict"] == "undecided" and "not taken" in result["why"] and result["call_files"] == []
    assert not (tmp_path / "calls").exists()


def test_facts_printed_twice_decide_nothing(tmp_path, monkeypatch):
    other = 'FACTS {"verdict": "undecided", "why": "other"}'
    result = run_of_a_check(tmp_path, monkeypatch, lambda d: None, [SAID, other])
    assert result["verdict"] == "undecided" and "more than once" in result["why"]


def agent_tree(tmp_path):
    tree = tmp_path / "work/q1/tree"
    for prefix in write.ALLOWED:
        (tree / prefix).mkdir(parents=True)
    (tree / "aklr/plugins/route.py").write_text("x = 1\n")
    return tree


def test_the_agents_allowed_files_are_taken(tmp_path):
    write.taken_from(agent_tree(tmp_path), tmp_path / "taken")
    assert write.allowed_files(tmp_path / "taken") == {"aklr/plugins/route.py": b"x = 1\n"}


@pytest.mark.parametrize("linked", ["", "aklr", "aklr/plugins", "aklr/plugins/route.py"])
def test_a_tree_of_an_agent_with_a_link_in_it_or_on_the_way_is_refused(tmp_path, linked):
    tree = agent_tree(tmp_path)
    at = tree / linked
    moved = tmp_path / "host"
    at.rename(moved)
    at.symlink_to(moved)
    with pytest.raises((OSError, ValueError)):
        write.taken_from(tree, tmp_path / "taken")


def test_a_special_file_in_an_agents_tree_is_refused(tmp_path):
    tree = agent_tree(tmp_path)
    os.mkfifo(tree / "aklr/plugins/pipe")
    with pytest.raises(ValueError, match="no file and no directory"):
        write.taken_from(tree, tmp_path / "taken")


def test_the_card_says_itself_as_a_gpu_agent_with_its_compute_units():
    said = verify.rocminfo({"device": {"arch": "gfx950"}, "compute_units": 304})
    # how AITER finds the agents and, in a GPU's block, the count
    (_, gpu) = re.split(r"Agent\s*\d+", said)
    assert "Device Type:             GPU" in gpu and re.search(r"Compute Unit\s*:\s*(\d+)", gpu)[1] == "304"
    assert re.search(r"^  Name:\s+gfx950$", gpu, re.M)
