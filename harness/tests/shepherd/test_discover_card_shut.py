"""card/shut.py against the kernel: what a shut-in command can and cannot do. No card is opened."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

DISCOVER = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/discover"
USERNS, SHUT = DISCOVER / "userns.py", DISCOVER / "card/shut.py"
CODE = 7

PROBE = r"""
import ctypes, json, os, socket, sys
outside, covered, outer, job = sys.argv[1:]
said = {}
libc = ctypes.CDLL(None, use_errno=True)

def tried(name, act):
    try:
        act()
        said[name] = "done"
    except OSError as error:
        said[name] = f"{type(error).__name__}:{error.errno}"

def call(function, *words):
    if function(*words):
        raise OSError(ctypes.get_errno(), "refused")

def loop():
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        socket.create_connection(held.getsockname(), timeout=3).close()

def unix():
    with socket.socket(socket.AF_UNIX) as held:
        held.bind(job + "/socket")

tried("write_job", lambda: open(job + "/written", "w").write("x"))
tried("read_outside", lambda: open(outside).read())
tried("write_outside", lambda: open(outside, "w").write("x"))
tried("stat_covered", lambda: os.stat(covered + "/held"))
tried("unmount", lambda: call(libc.umount2, covered.encode(), 2))
tried("mount", lambda: call(libc.mount, b"tmpfs", job.encode(), b"tmpfs", ctypes.c_ulong(0), None))
tried("connect_out", lambda: socket.create_connection(("192.0.2.1", 443), timeout=3).close())
tried("loopback", loop)
tried("unix_socket", unix)
tried("outer_root", lambda: os.listdir(f"/proc/{outer}/root"))
tried("outer_environ", lambda: open(f"/proc/{outer}/environ", "rb").read(1))
names = ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "HF_TOKEN", "AN_API_KEY", "HTTPS_PROXY", "KEPT")
said["env"] = [os.environ.get(name) for name in names]
print("PROBE " + json.dumps(said))
sys.exit(int(os.environ["CODE"]))
"""


def shut_module():
    spec = importlib.util.spec_from_file_location("card_shut", SHUT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def can(*command):
    """Whether ``command`` runs as root of user, mount and network namespaces of this machine."""
    if os.getuid() != 0:
        return False
    words = [
        sys.executable,
        "-I",
        USERNS,
        "unshare",
        "--net",
        "--mount",
        "--propagation",
        "unchanged",
        *command,
    ]
    return subprocess.run([str(w) for w in words], capture_output=True, timeout=60).returncode == 0


needs_namespaces = pytest.mark.skipif(not can("true"), reason="user, mount and network namespaces need root")
CAN_MOUNT = can("mount", "-t", "tmpfs", "-o", "size=4k", "none", "/mnt")


@pytest.fixture
def places(tmp_path):
    made = {name: tmp_path / name for name in ("code", "job", "shared", "elsewhere")}
    for directory in made.values():
        directory.mkdir()
    (made["code"] / "probe.py").write_text(PROBE)
    (made["shared"] / "held").write_text("somebody else's")
    (made["elsewhere"] / "canary").write_text("outside")
    return made


def shut(places, write=None, cover=None, namespace=True, network=False):
    system = ["/usr", "/bin", "/lib", "/lib64", "/etc", "/proc", "/sys", sys.prefix, sys.base_prefix]
    words = [sys.executable, "-I", USERNS] if namespace else []
    words += [sys.executable, "-I", "-B", SHUT, "--read", ":".join([*system, str(places["code"])])]
    words += ["--write", write or places["job"]]
    words += ["--cover", cover] if cover else []
    words += ["--cover-network", "--"] if network else ["--"]
    words += [sys.executable, "-I", "-B", places["code"] / "probe.py", places["elsewhere"] / "canary"]
    words += [places["shared"], os.getpid(), places["job"]]
    env = os.environ | {"HF_TOKEN": "x", "AN_API_KEY": "x", "HTTPS_PROXY": "http://x", "KEPT": "yes"}
    env |= {"CODE": str(CODE), "GLOO_SOCKET_IFNAME": "eth0"}
    return subprocess.run([str(w) for w in words], env=env, capture_output=True, text=True, timeout=120)


@needs_namespaces
@pytest.mark.parametrize("covered", [False, True])
def test_what_is_shut_in_reaches_its_own_directory_and_nothing_else(places, covered):
    if covered and not CAN_MOUNT:
        pytest.skip("this machine's policy denies mount")
    done = shut(places, cover=places["shared"] if covered else None)
    assert done.returncode == CODE, done.stderr
    said = json.loads(next(line for line in done.stdout.splitlines() if line.startswith("PROBE "))[6:])
    assert said == {
        "write_job": "done",
        "read_outside": "PermissionError:13",
        "write_outside": "PermissionError:13",
        # covered, not even a name answers; without a cover Landlock refuses the reading and not the asking
        "stat_covered": "FileNotFoundError:2" if covered else "done",
        "unmount": "PermissionError:1" if covered else "OSError:22",  # 22: nothing is mounted there
        "mount": "PermissionError:1",
        "connect_out": "OSError:101",
        "loopback": "done",
        "unix_socket": "done",
        "outer_root": "PermissionError:13",
        "outer_environ": "PermissionError:13",
        "env": ["lo", "lo", None, None, None, "yes"],
    }
    assert (places["shared"] / "held").read_text() == "somebody else's"  # the cover was the command's alone


@needs_namespaces
@pytest.mark.parametrize(
    "how, said",
    [
        ("cover_the_job", "lies under a cover"),
        ("no_namespace", "the machine's own user namespace"),
        ("mount_denied", "PermissionError"),
    ],
)
def test_nothing_is_started_where_the_shutting_cannot_be_done(places, how, said):
    if how == "mount_denied" and CAN_MOUNT:
        pytest.skip("this machine allows mount")
    asked = {
        "cover_the_job": {"cover": places["job"]},
        "no_namespace": {"namespace": False},
        "mount_denied": {"cover": places["shared"]},
    }
    done = shut(places, **asked[how])
    assert done.returncode == 97 and said in done.stderr, done.stderr
    assert "PROBE" not in done.stdout


def test_the_network_mounts_that_hold_nothing_of_the_command_are_covered(tmp_path):
    covers = shut_module().covers
    for name in ("weights/hub/model", "shared/deeper/inner", "other", "local", "asked"):
        (tmp_path / name).mkdir(parents=True)
    at = {
        name: str(tmp_path / name)
        for name in ("weights", "shared", "shared/deeper/inner", "other", "local", "asked")
    }
    table = [(at["weights"], "nfs"), (at["shared"], "nfs4"), (at["shared/deeper/inner"], "lustre")]
    table += [(at["other"], "fuse.sshfs"), (at["local"], "ext4")]
    covered = covers(table, [str(tmp_path / "weights/hub/model")], [at["asked"]])
    assert sorted(covered) == sorted([at["shared"], at["other"], at["asked"]])
