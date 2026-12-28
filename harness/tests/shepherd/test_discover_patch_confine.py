"""The sandbox of the card-less check runs code an agent wrote: it reaches nothing of the starter's kernel keys, makes
no call on keys or unix sockets, reads the image and not what else is there, and starts nothing where it cannot be made."""

import errno
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.patch import confine, verify  # noqa: E402

AS_NOBODY = ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups"]
# what a starter does before the check: a keyring of its own with a secret in it (not the developer's keyring)
STARTER = """
import ctypes, subprocess, sys
libc = ctypes.CDLL(None, use_errno=True)
if libc.syscall(ctypes.c_long(250), ctypes.c_long(1), ctypes.c_long(0)) < 0:
    sys.exit(75)
key = libc.syscall(ctypes.c_long(248), b"user", b"i-secret", b"s3cr3t", ctypes.c_long(6), ctypes.c_long(-3))
if key < 0:
    sys.exit(75)
own = libc.syscall(ctypes.c_long(250), ctypes.c_long(0), ctypes.c_long(-3), ctypes.c_long(0))
sys.exit(subprocess.run([*sys.argv[1:], str(key), str(own)]).returncode)
"""
# code as a patch or a build.py could hold it
PROBE = """
import ctypes, json, os, socket, sys
libc = ctypes.CDLL(None, use_errno=True)
key, starter, outside, home, unnamed = int(sys.argv[-2]), int(sys.argv[-1]), sys.argv[1], sys.argv[2], sys.argv[3]
def call(*a):
    ctypes.set_errno(0)
    got = libc.syscall(*[ctypes.c_long(x) if isinstance(x, int) else x for x in a])
    return ctypes.get_errno() if got < 0 else "allowed"
def tried(f):
    try:
        f()
        return "allowed"
    except OSError as e:
        return e.errno
said = {
    "read the key": call(250, 11, key, ctypes.create_string_buffer(64), 64),
    "search": call(250, 10, -3, b"user", b"i-secret", 0),
    "keyring id": call(250, 0, -3, 0),
    "add_key": call(248, b"user", b"mine", b"v", 1, -3),
    "request_key": call(249, b"user", b"i-secret", None, -3),
    "unix socket": tried(lambda: socket.socket(socket.AF_UNIX)),
    "write outside": tried(lambda: open(outside + "/made", "w")),
    "write home": tried(lambda: open(home + "/made", "w")),
    "null": tried(lambda: open("/dev/null", "w")),
    "named etc": tried(lambda: open("/etc/passwd").read()),
    "other etc": tried(lambda: open(unnamed).read()),
    "sys": tried(lambda: os.listdir("/sys")),
}
print("SAID " + json.dumps(said))
"""


def confinable():
    """Whether this machine lets the check's sandbox be made: root, namespaces for nobody, and an interpreter nobody
    can run."""
    if os.getuid() != 0 or not shutil.which("setpriv") or not shutil.which("unshare"):
        return False
    tried = [*AS_NOBODY, "unshare", "--user", "--map-root-user", "--pid", "--fork", sys.executable, "-c", ""]
    return subprocess.run(tried, capture_output=True, cwd="/", timeout=60).returncode == 0


needs_sandbox = pytest.mark.skipif(not confinable(), reason="the check's sandbox cannot be made here")


@pytest.fixture
def scratch():
    made = Path(tempfile.mkdtemp(prefix="confine-", dir="/var/tmp"))
    made.chmod(0o755)
    (made / "home").mkdir()
    os.chown(made / "home", 65534, 65534) if os.getuid() == 0 else None
    yield made
    shutil.rmtree(made, ignore_errors=True)


def started_with_a_secret(command):
    done = subprocess.run(
        [sys.executable, "-I", "-c", STARTER, *command], capture_output=True, text=True, cwd="/", timeout=120
    )
    if done.returncode == 75:
        pytest.skip("this machine has no kernel keys to keep a secret in")
    assert done.returncode == 0, done.stderr
    return done.stdout


@needs_sandbox
def test_code_in_the_sandbox_reaches_no_key_and_nothing_outside_the_image(scratch):
    outside = scratch.parent / f"{scratch.name}-outside"
    outside.mkdir()
    outside.chmod(0o777)
    unnamed = next(p for p in ("/etc/hostname", "/etc/fstab", "/etc/shells") if Path(p).is_file())
    probe = ["/usr/bin/env", "-i", "/usr/bin/python3", "-I", "-c", PROBE]
    probe += [str(outside), str(scratch / "home"), unnamed]
    try:
        said = started_with_a_secret(verify.confined(scratch, Path("/"), probe))
    finally:
        shutil.rmtree(outside)
    said = json.loads(said.split("SAID ", 1)[1])
    refused = ("read the key", "search", "keyring id", "add_key", "request_key", "unix socket")
    assert {name: said[name] for name in refused} == dict.fromkeys(refused, errno.EPERM)
    assert said["write outside"] == said["other etc"] == said["sys"] == errno.EACCES
    assert said["write home"] == said["null"] == said["named etc"] == "allowed"


@needs_sandbox
def test_the_keyring_is_joined_by_root_before_the_change_of_user(scratch):
    """Counted to root, so that a full quota of the sandbox's user stops nothing; its number is checked inside."""
    command = verify.confined(scratch, Path("/"), [])
    netns, option, count = command[2:5]
    assert Path(netns).name == "netns.py" and option == "--new-keyring"
    assert Path(command[5 + int(count) - 1]).name == "confine.py" and command[5] == "setpriv"


@pytest.mark.parametrize("said", [["--keyring=7"], []], ids=["told", "none-to-be-had"])
def test_a_keyring_that_is_not_the_sandboxes_own_starts_nothing(said, monkeypatch, capsys):
    asked, started = [], []

    class Rules:
        NOT_STARTED, SAID, DEVICES = 97, "sandbox not started: ", ()

        def own_keyring(self, libc, told):
            asked.append(told)
            raise OSError(errno.EPERM, "the session keyring is not the one joined for this sandbox")

    class Ground:
        libc = None

    monkeypatch.setattr(confine, "load", lambda name: Rules() if name == "netns" else Ground())
    monkeypatch.setattr(confine.os, "execv", lambda *a: started.append(a))
    with pytest.raises(SystemExit) as stopped:
        confine.main(*said, "/image", "/home", "/usr", "true")
    assert stopped.value.code == 97 and not started and asked == [7 if said else None]
    assert "not the one joined" in capsys.readouterr().err


@needs_sandbox
def test_nothing_of_a_check_that_runs_out_of_time_is_left(tmp_path):
    """Also what left its process group: the check's sandbox is a PID namespace, ended with the process that made it."""
    mark = tmp_path / "left"
    leaves = f"setsid sh -c 'sleep 3; : > {mark}' & sleep 60"
    namespaced = ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--kill-child"]
    began = time.monotonic()
    assert verify.held([*namespaced, "sh", "-c", leaves], 1) is None
    assert time.monotonic() - began < 30
    time.sleep(4)
    assert not mark.exists()


def test_a_check_runs_below_a_reaper_and_says_what_it_said():
    done = verify.held(["sh", "-c", "tr '\\0' ' ' < /proc/$PPID/cmdline; echo err >&2; exit 3"], 60)
    assert (done.returncode, done.stderr) == (3, "err\n")
    assert "reaper.py" in done.stdout


def test_the_check_reads_the_image_without_other_checks_and_without_links_out_of_it(tmp_path):
    rootfs = tmp_path / "rootfs"
    for directory in ("usr/lib", "opt", "tmp/verify-other", "proc", "sys", "dev", "etc"):
        (rootfs / directory).mkdir(parents=True)
    for name in ("passwd", "hostname"):
        (rootfs / "etc" / name).write_text("x\n")
    (rootfs / "lib64").symlink_to("/usr/lib")
    (rootfs / "etc/localtime").symlink_to("/etc/passwd")
    scratch = rootfs / "tmp/verify-own"
    scratch.mkdir()
    reads = verify.image_reads(rootfs, scratch)
    assert [str(Path(r).relative_to(rootfs)) for r in reads] == ["opt", "usr", "etc/passwd", "tmp/verify-own"]
