"""Preparing the directory the checks without a card run in: from the registry by crane, or from an unpacked directory of
the same image, and with another AITER put in its place. crane, the image, the repositories and the wheel are stand-ins
of a few files; the build of the modules is stood in for, as it compiles for an hour."""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.flow import checkimage  # noqa: E402
from discover.patch import prepare_image  # noqa: E402

OLD = "1" * 40
SITE = "opt/venv/lib/python3.12/site-packages"


def write(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(said if isinstance(said, str) else json.dumps(said))


def as_made(path):
    """What lstat would say of the node root had made where there is a plain file: its own mode, the numbers of its
    name. Anything else is as it is."""
    found = os.lstat(path)
    if not stat.S_ISREG(found.st_mode) or Path(path).name not in checkimage.NODES:
        return found
    numbers = os.makedev(*checkimage.NODES[Path(path).name])
    return SimpleNamespace(st_mode=stat.S_IFCHR | stat.S_IMODE(found.st_mode), st_rdev=numbers)


@pytest.fixture(autouse=True)
def nodes(monkeypatch):
    monkeypatch.setattr(checkimage, "node_status", as_made)


def root_of_an_image(rootfs):
    write(rootfs / "src/aiter/aiter/__init__.py", "old")
    record = {"url": "file:///src/aiter", "dir_info": {"editable": True}, "vcs_info": {"commit_id": OLD}}
    write(rootfs / SITE / "amd_aiter-1.dist-info/direct_url.json", record)
    write(rootfs / SITE / "amd_aiter-1.dist-info/INSTALLER", "pip")
    write(rootfs / SITE / "flydsl/__init__.py", "old flydsl")
    write(rootfs / SITE / "flydsl-1.0.dist-info/METADATA", "Version: 1.0")
    for record_of in (rootfs / SITE).glob("*.dist-info"):
        record_of.chmod(0o755)  # as an image holds them, whatever this run's umask is
    # plain files where an image has its device nodes, which only root can make; see as_made
    for name in checkimage.NODES:
        write(rootfs / "dev" / name, "")
        (rootfs / "dev" / name).chmod(0o666)


def unpacked(directory):
    """An unpacked image in ``directory`` and its name as name@sha256:…"""
    root_of_an_image(directory / "rootfs")
    config = json.dumps({"config": {"Env": [f"AITER_COMMIT={OLD}", "PATH=/usr/bin"]}})
    write(directory / "config.json", config)
    write(
        directory / "manifest.json",
        {"config": {"digest": f"sha256:{hashlib.sha256(config.encode()).hexdigest()}"}},
    )
    return f"repo/a@sha256:{hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest()}"


def git(directory, *words):
    command = ["git", "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@localhost", *words]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def repositories(tmp_path, flydsl="2.0"):
    """A stand-in AITER whose tree names a composable_kernel commit and a FlyDSL; (its repo, ck's repo, commit)."""
    ck, aiter = tmp_path / "ck", tmp_path / "aiter"
    for directory in (ck, aiter):
        directory.mkdir()
        git(directory, "init", "-q")
    write(ck / "include/ck.hpp", "ck")
    git(ck, "add", "-A")
    git(ck, "commit", "-qm", "ck")
    write(aiter / "aiter/__init__.py", "new")
    write(aiter / "requirements.txt", f'flydsl=={flydsl}; sys_platform != "win32"\n')
    git(aiter, "add", "-A")
    git(
        aiter,
        "update-index",
        "--add",
        "--cacheinfo",
        f"160000,{git(ck, 'rev-parse', 'HEAD')},{prepare_image.CK}",
    )
    git(aiter, "commit", "-qm", "release")
    git(aiter, "tag", "v1.2.3")
    git(aiter, "commit", "-qm", "after", "--allow-empty")
    return aiter, ck, git(aiter, "rev-parse", "HEAD")


def wheel(tmp_path, version="2.0"):
    path = tmp_path / f"flydsl-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as held:
        held.writestr("flydsl/__init__.py", "new flydsl")
        held.writestr(f"flydsl-{version}.dist-info/METADATA", f"Version: {version}")
    return path


@pytest.fixture(autouse=True)
def reachable(monkeypatch):
    """pytest's directories let no other user in; nothing here runs as one."""
    monkeypatch.setattr(prepare_image.checkimage, "closed_to_the_sandbox", lambda directory: None)


@pytest.fixture
def built(monkeypatch):
    asked = []

    def build(rootfs, checkout, version, arch, cores):
        asked.append((checkout, version, arch, cores.count))
        write(Path(f"{rootfs}{checkout}") / "aiter/jit/one.so", "module")

    monkeypatch.setattr(prepare_image, "build", build)
    return asked


def arguments(image, out, source, aiter, ck, commit, held):
    said = ["--image", image, "--out", str(out), "--from", str(source), "--aiter-commit", commit]
    return [
        *said,
        "--aiter-repo",
        str(aiter),
        "--ck-repo",
        str(ck),
        "--flydsl-wheel",
        str(held),
        "--cores",
        "0-3",
    ]


def files_of(directory):
    return {
        str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()
    }


def test_another_aiter_is_put_in_and_where_it_came_from_is_not_written(tmp_path, built):
    image = unpacked(tmp_path / "source")
    before = files_of(tmp_path / "source")
    aiter, ck, commit = repositories(tmp_path)
    out = tmp_path / "store/stacked"
    prepare_image.main(arguments(image, out, tmp_path / "source", aiter, ck, commit[:12], wheel(tmp_path)))
    assert files_of(tmp_path / "source") == before
    assert checkimage.choose(tmp_path / "store", image, commit) == (out, commit)
    assert built == [("/src/aiter", "1.2.3.post1", "gfx950", 4)]
    assert (out / "rootfs/src/aiter/aiter/__init__.py").read_text() == "new"
    assert (out / "rootfs/src/aiter" / prepare_image.CK / "include/ck.hpp").read_text() == "ck"
    assert (
        out / "rootfs/src/aiter/aiter/_version.py"
    ).read_text() == '__version__ = version = "1.2.3.post1"\n'
    assert (out / "rootfs" / SITE / "flydsl/__init__.py").read_text() == "new flydsl"
    assert not (out / "rootfs" / SITE / "flydsl-1.0.dist-info").exists()
    env = json.loads((out / "config.json").read_text())["config"]["Env"]
    again = arguments(image, tmp_path / "named", tmp_path / "source", aiter, ck, commit, wheel(tmp_path))
    prepare_image.main([*again, "--aiter-version", "9.9.9"])
    assert built[-1][1] == "9.9.9"
    assert env == ["PATH=/usr/bin", f"AITER_COMMIT={commit}"]
    assert (out / "manifest.json").read_bytes() == before["manifest.json"]


@pytest.mark.parametrize("commit", [None, OLD])
def test_the_image_s_own_aiter_needs_no_build(tmp_path, built, commit):
    image = unpacked(tmp_path / "source")
    said = ["--image", image, "--out", str(tmp_path / "out"), "--from", str(tmp_path / "source")]
    prepare_image.main(said + (["--aiter-commit", commit] if commit else []))
    assert not built and checkimage.installed_aiter(tmp_path / "out") == OLD


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ("image", "was not unpacked from that image"),
        ("wheel", "asks for flydsl 2.0: give its wheel"),
        ("repositories", "needs --aiter-repo and --ck-repo"),
        ("out", "FileExistsError"),
        ("shut", "cannot read other-1.dist-info: was something installed"),
    ],
)
def test_what_cannot_be_prepared_is_said(tmp_path, built, change, said):
    image = unpacked(tmp_path / "source")
    aiter, ck, commit = repositories(tmp_path)
    held = wheel(tmp_path, "1.9" if change == "wheel" else "2.0")
    if change == "image":
        image = f"repo/a@sha256:{'0' * 64}"
    if change == "out":
        (tmp_path / "out").mkdir()
    if change == "shut":
        write(tmp_path / "source/rootfs" / SITE / "other-1.dist-info/METADATA", "Name: other")
        (tmp_path / "source/rootfs" / SITE / "other-1.dist-info").chmod(0o700)
    words = arguments(image, tmp_path / "out", tmp_path / "source", aiter, ck, commit, held)
    if change == "repositories":
        words = words[:8]
    with pytest.raises(SystemExit, match=said):
        prepare_image.main(words)
    assert not built


CRANE = """#!/bin/sh
case "$1" in
  manifest) cat {made}/manifest.json ;;
  config) cat {made}/config.json ;;
  export) cat {made}/rootfs.tar ;;
esac
"""


@pytest.fixture
def mknod(monkeypatch):
    """mknod as any user may call it: a plain file, of the mode asked for under the umask, as mknod's own is."""
    asked = {}

    def stand_in(path, mode, device):
        asked[Path(path).name] = (stat.S_ISCHR(mode), device)
        os.close(os.open(path, os.O_CREAT | os.O_EXCL, stat.S_IMODE(mode)))

    monkeypatch.setattr(prepare_image.os, "mknod", stand_in)
    return asked


def test_without_a_directory_to_start_from_the_image_is_unpacked_with_crane(
    tmp_path, monkeypatch, built, mknod
):
    made = tmp_path / "registry"
    image = unpacked(made)
    shutil.rmtree(made / "rootfs/dev")  # an export of an image holds no device nodes
    with tarfile.open(made / "rootfs.tar", "w") as held:
        held.add(made / "rootfs", arcname=".")
    write(tmp_path / "bin/crane", CRANE.format(made=made))
    (tmp_path / "bin/crane").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    prepare_image.main(["--image", image, "--out", str(tmp_path / "out")])
    assert checkimage.choose(tmp_path / "out", image) == (tmp_path / "out", OLD)
    assert mknod == {name: (True, os.makedev(*numbers)) for name, numbers in checkimage.NODES.items()}
    # the checks run as nobody: every node has to be open to it, whatever the umask of the preparation
    for name in checkimage.NODES:
        assert stat.S_IMODE((tmp_path / "out/rootfs/dev" / name).stat().st_mode) == 0o666, name
    # what the registry gives is held to the digest asked for
    write(made / "manifest.json", "{}")
    with pytest.raises(SystemExit, match="not the one the name's digest is of"):
        prepare_image.main(["--image", image, "--out", str(tmp_path / "again")])


def test_a_wheel_is_not_written_through_a_file_the_source_shares(tmp_path, built):
    image = unpacked(tmp_path / "source")
    write(tmp_path / "source/rootfs" / SITE / "extra.py", "of the image")
    aiter, ck, commit = repositories(tmp_path)
    held = wheel(tmp_path)
    with zipfile.ZipFile(held, "a") as more:
        more.writestr("extra.py", "of the wheel")
    prepare_image.main(arguments(image, tmp_path / "out", tmp_path / "source", aiter, ck, commit, held))
    assert (tmp_path / "source/rootfs" / SITE / "extra.py").read_text() == "of the image"
    assert (tmp_path / "out/rootfs" / SITE / "extra.py").read_text() == "of the wheel"


SETUP = """import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.getcwd(), "aiter"))
from jit import core

with ThreadPoolExecutor(max_workers=1) as executor:
    list(executor.map(core.build_module, [f"module_{n}" for n in ("a", "bad", "c", "d", "e")]))
"""

CORE = """from pathlib import Path


def build_module(md_name):
    if md_name == "module_bad":
        raise RuntimeError("does not compile")
    Path(md_name).write_text("")
"""


def test_a_module_that_does_not_build_is_named_and_the_rest_are_still_built(tmp_path):
    write(tmp_path / "setup.py", SETUP)
    write(tmp_path / "aiter/jit/__init__.py", "")
    write(tmp_path / "aiter/jit/core.py", CORE)
    write(tmp_path / "scripts/build.py", prepare_image.BUILD)
    command = [sys.executable, "-I", "-S", "-B", str(tmp_path / "scripts/build.py")]
    said = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True).stdout
    assert "[prepare] left out module_bad: does not compile" in said
    assert sorted(p.name for p in tmp_path.glob("module_*")) == [f"module_{n}" for n in "acde"]


@pytest.mark.parametrize(("listed", "targets"), [("gfx950", "gfx950"), (None, "gfx942")])
def test_the_build_targets_what_the_image_s_own_did(tmp_path, monkeypatch, listed, targets):
    env = ["PATH=/usr/bin", *([f"GPU_ARCH_LIST={listed}"] if listed else [])]
    write(tmp_path / "config.json", {"config": {"Env": env}})
    (tmp_path / "rootfs/src/aiter").mkdir(parents=True)
    given = []

    def run(command, stdout, **kwargs):
        given.append((tmp_path / "rootfs/tmp/aitbuild/env.sh").read_text())
        stdout.write(b"noise\n[prepare] left out module_bad: does not compile\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(prepare_image, "output", lambda command, **kwargs: b"")
    monkeypatch.setattr(prepare_image.subprocess, "run", run)
    monkeypatch.setattr(prepare_image.os, "chown", lambda *a: None)
    left = prepare_image.build(tmp_path / "rootfs", "/src/aiter", "1.0", "gfx942", prepare_image.Cores("0-3"))
    assert left == ["module_bad"]
    assert f"export GPU_ARCHS={targets}\n" in given[0]
    assert not (tmp_path / "rootfs/tmp/aitbuild").exists()


def test_without_crane_it_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_image.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match=f"crane is not on PATH: .*{checkimage.CRANE_SHA256}"):
        prepare_image.main(["--image", f"a@sha256:{'0' * 64}", "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        prepare_image.main(["--image", "a:latest", "--out", str(tmp_path / "other")])
