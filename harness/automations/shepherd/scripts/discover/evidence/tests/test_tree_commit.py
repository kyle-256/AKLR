"""The commit a pack records for the tree it read."""

import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import evidence_pack  # noqa: E402


def git(at, *argv):
    command = [
        "git",
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "core.hooksPath=/dev/null",
    ]
    return subprocess.run(
        [*command, "-C", str(at), *argv], capture_output=True, text=True, check=True
    ).stdout.strip()


def test_the_commit_of_a_linked_worktree_and_of_a_packed_ref_is_read(tmp_path):
    main, linked = tmp_path / "main", tmp_path / "linked"
    (main / "aklr").mkdir(parents=True)
    (main / "aklr/__init__.py").write_text("")
    git(main, "init", "-q", "-b", "trunk")
    git(main, "add", "-A")
    git(main, "commit", "-q", "-m", "one")
    head = git(main, "rev-parse", "HEAD")
    git(main, "worktree", "add", "-q", "-b", "other", str(linked))  # its .git is a file, not a directory
    git(main, "pack-refs", "--all")  # no file under refs/ names the commit
    assert not (main / ".git/refs/heads/trunk").exists()
    assert evidence_pack.commit_of(main) == head
    assert evidence_pack.commit_of(linked) == head


def test_no_pack_is_made_of_a_tree_whose_commit_cannot_be_read(tmp_path):
    plain, inside = tmp_path / "plain", tmp_path / "checkout/below"
    plain.mkdir()
    inside.mkdir(parents=True)
    git(tmp_path / "checkout", "init", "-q")
    (inside / "file").write_text("")
    git(tmp_path / "checkout", "add", "-A")
    git(tmp_path / "checkout", "commit", "-q", "-m", "one")
    for tree in (plain, inside):  # no checkout; a directory inside one, whose commit is not this tree's
        with pytest.raises(SystemExit, match="cannot be read, so no pack is made"):
            evidence_pack.commit_of(tree)
