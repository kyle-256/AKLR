"""The check runs on the AITER that the sample was served on, or decides nothing."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover.patch import verify  # noqa: E402

FILES = {
    "aiter/__init__.py": "",
    "aiter/ops/quant.py": "def quant(x):\n    return x\n",
    "aiter/configs/tuned.csv": "a,b\n",
    "csrc/quant.cu": "float n = max(m, 1e-10f);\n",
    "gradlib/__init__.py": "",
    "worker_limits.py": "LIMIT = 1\n",
    "hsa/gfx950/kernel.co": "built for a card",
    "docs/readme.md": "not imported",
}
OTHER = "f" * 40  # what an image holds where it holds another AITER


def git(repository, *arguments):
    who = {f"GIT_{role}_{key}": "t" for role in ("AUTHOR", "COMMITTER") for key in ("NAME", "EMAIL")}
    done = subprocess.run(
        ["git", "-C", str(repository), *arguments], check=True, capture_output=True, env=os.environ | who
    )
    return done.stdout.decode().strip()


@pytest.fixture
def repository(tmp_path):
    """A repository of an AITER with one commit; ``repository.head`` names it."""
    at = tmp_path / "aiter.git"
    for file, text in FILES.items():
        (at / file).parent.mkdir(parents=True, exist_ok=True)
        (at / file).write_text(text)
    (at / "aiter/linked.py").symlink_to("/etc/hostname")
    git(at, "init", "-q")
    git(at, "add", "-A")
    git(at, "commit", "-q", "-m", "sampled")

    class Repository(type(at)):
        head = git(at, "rev-parse", "HEAD")

    return Repository(at)


def below(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink())


@pytest.mark.parametrize(
    "one, other, same",
    [
        ("0123456789abcdef", "012345678", True),
        ("012345678", "0123456789abcdef", True),
        ("ABCDEF012", "abcdef0123", True),
        ("01234567", "0123456789", False),  # too short to say which commit
        ("0123456789", "0123456799", False),
        (None, "0123456789", False),
        ("0123456789", None, False),
    ],
)
def test_two_names_of_a_commit(one, other, same):
    assert verify.same_commit(one, other) is same


def test_the_files_of_the_sampled_commit_are_put_where_the_image_imports_them(tmp_path, repository):
    # what lies in the working directory is no part of the commit
    (repository / "aiter/ops/quant.py").write_text("changed\n")
    (repository / "aiter/untracked.py").write_text("")
    into = tmp_path / "put"
    said = {"commit": repository.head[:9], "version": "0.1.30.post2"}
    assert verify.put_sampled(said, repository, into, "/tmp/verify-x/aiter_sampled") is None
    wanted = [name for name in FILES if not name.startswith(("hsa/", "docs/"))]
    record = "amd_aiter-0.1.30.post2.dist-info"
    added = ["aiter/_version.py", f"{record}/METADATA", f"{record}/direct_url.json"]
    assert below(into) == sorted(wanted + added)  # the link is not made
    assert (into / "aiter/ops/quant.py").read_text() == FILES["aiter/ops/quant.py"]
    assert "0.1.30.post2" in (into / "aiter/_version.py").read_text()
    assert "Name: amd-aiter\nVersion: 0.1.30.post2\n" in (into / record / "METADATA").read_text()
    assert json.loads((into / record / "direct_url.json").read_text()) == {
        "url": "file:///tmp/verify-x/aiter_sampled",
        "dir_info": {"editable": True},
        "vcs_info": {"vcs": "git", "commit_id": repository.head},
    }


@pytest.mark.parametrize(
    "more, why",
    [
        ({"version": None}, "records no version"),
        ({"version": "1.0\nName: other"}, "records no version"),
        ({"version": "../1.0"}, "records no version"),
        ({"version": "1.0+g000000000"}, "is not of commit"),
        ({"commit": "0" * 40}, "does not hold commit"),
        ({"commit": "HEAD"}, "is not the name of a commit"),  # git would resolve it, to whatever it holds now
    ],
)
def test_what_cannot_be_put_is_said(tmp_path, repository, more, why):
    said = {"commit": repository.head, "version": "1.0"} | more
    assert why in verify.put_sampled(said, repository, tmp_path / "put", "/tmp/in")
    assert not (tmp_path / "put").exists()


def test_a_commit_with_a_name_that_leaves_the_directory_is_not_written(tmp_path, repository):
    """git can be made to hold "..", and the files are written by the host, outside the sandbox."""

    def made(*command, given):
        done = subprocess.run(
            ["git", "-C", str(repository), *command], check=True, capture_output=True, input=given.encode()
        )
        return done.stdout.decode().strip()

    blob = made("hash-object", "-w", "--stdin", given="outside\n")
    tree = made("mktree", given=f"100644 blob {blob}\tescaped\n")
    tree = made("mktree", given=f"040000 tree {tree}\t..\n")
    tree = made("mktree", given=f"100644 blob {blob}\t__init__.py\n040000 tree {tree}\t..\n")
    root = made("mktree", given=f"040000 tree {tree}\taiter\n")
    said = {"commit": git(repository, "commit-tree", root, "-m", "crafted"), "version": "0.1.30"}
    into = tmp_path / "deeper" / "put"
    into.mkdir(parents=True)
    assert "leaves its directory" in verify.put_sampled(said, repository, into, "/tmp/in")
    assert not list(tmp_path.rglob("escaped"))


def test_without_a_repository_nothing_is_put(tmp_path):
    said = {"commit": OTHER, "version": "1.0"}
    assert "--aiter-repo" in verify.put_sampled(said, None, tmp_path / "put", "/tmp/in")


def checked(tmp_path, monkeypatch, image_commit, sample, imported=None, **more):
    """verify.check with the sandbox stood in for. Returns its result and what was run inside, or None where nothing
    was. ``imported``: where the check says AITER came from, below the check's own directory."""
    held = ["PATH=/usr/bin"] + ([f"AITER_COMMIT={image_commit}"] if image_commit else [])
    (tmp_path / "image/rootfs/tmp").mkdir(parents=True, exist_ok=True)
    (tmp_path / "image/config.json").write_text(json.dumps({"config": {"Env": held}}))
    ran = []

    def held_run(command, limit):
        inside = next(a for a in command if a.endswith("/verify_in_image.py")).rsplit("/", 1)[0]
        ran.append({"inside": inside, "env": dict(a.split("=", 1) for a in command if "=" in a[:40])})
        facts = {"verdict": "not_taken", "why": "no route"}
        if imported:
            facts |= {"aiter_file": imported.format(inside=inside), "aiter_version": "1.0"}
        return verify.subprocess.CompletedProcess(command, 0, f"FACTS {json.dumps(facts)}\n", "")

    monkeypatch.setattr(verify, "tree_at", lambda repo, base, patch, into: into.mkdir())
    monkeypatch.setattr(verify, "held", held_run)
    monkeypatch.setattr(os, "chown", lambda *args: None)
    case = {"device": {"arch": "a1", "hardware": "H1"}} | ({"aiter": sample} if sample else {})
    result = verify.check("repo", "rev", case, None, tmp_path / "image", **more)
    return result, ran[0] if ran else None


@pytest.mark.parametrize(
    "image_commit, sample, why",
    [
        ("a" * 40, None, "does not say which AITER"),
        ("a" * 40, {"commit": None, "version": "1.0"}, "does not say which AITER"),
        ("a" * 40, {"commit": "b" * 40, "version": "1.0"}, "--aiter-repo"),
        (None, {"commit": "b" * 40, "version": "1.0"}, "--aiter-repo"),
    ],
)
def test_another_aiter_than_the_sample_s_decides_nothing_and_nothing_is_run(
    tmp_path, monkeypatch, image_commit, sample, why
):
    result, ran = checked(tmp_path, monkeypatch, image_commit, sample)
    assert ran is None and result["verdict"] == "undecided" and result["applied"]
    assert why in result["why"] and "not the sample's" in result["why"] and result["aiter"]["from"] is None
    assert "needs_builder" not in result


def test_the_image_s_aiter_stands_where_it_is_the_sample_s(tmp_path, monkeypatch):
    sample = {"commit": "a" * 9, "version": "1.0+gaaaaaaaaa"}
    result, ran = checked(tmp_path, monkeypatch, "a" * 40, sample, imported="/opt/aiter/aiter/__init__.py")
    assert ran["env"]["PYTHONPATH"] == f"{ran['inside']}/tree"
    assert result["verdict"] == "not_taken" and result["aiter"] == sample | {
        "image_commit": "a" * 40,
        "from": "image",
        "file": "/opt/aiter/aiter/__init__.py",
        "installed": "1.0",
    }


@pytest.mark.parametrize(
    "imported, stands",
    [
        ("{inside}/aiter_sampled/aiter/__init__.py", True),
        ("/opt/aiter/aiter/__init__.py", False),
        ("{inside}/tree/aiter/__init__.py", False),
        (None, True),  # it was never imported
    ],
)
def test_the_sample_s_aiter_is_taken_from_the_repository_and_has_to_be_what_is_imported(
    tmp_path, monkeypatch, repository, imported, stands
):
    sample = {"commit": repository.head, "version": "1.0"}
    result, ran = checked(tmp_path, monkeypatch, OTHER, sample, imported, aiter_repo=repository)
    assert ran["env"]["PYTHONPATH"] == f"{ran['inside']}/tree:{ran['inside']}/aiter_sampled"
    assert result["aiter"]["from"] == "sample_sources"
    assert result["verdict"] == ("not_taken" if stands else "undecided")
    assert stands or "not the sample's AITER" in result["why"]
