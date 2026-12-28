"""Runs a command of the card check shut in: what it imports and serves was written by an agent.

    python3 -I userns.py python3 -I shut.py --read DIR:DIR... --write DIR:DIR... [--cover DIR] [--cover-network]
        -- COMMAND...

Started as root of a user namespace of its own (userns.py). It makes a network namespace and a mount namespace, lays
an empty read-only tmpfs over each --cover and, with --cover-network, over every network file system that holds none of
the --read and --write directories, brings up loopback, confines itself with Landlock (kernel/landlock.py) to --read,
--write and the card's devices, and runs COMMAND with the names of credentials taken out of its environment. The
command reaches the cards and its own loopback. It cannot take a cover off again: Landlock refuses every mount and
unmount. A container whose own policy denies mount (AppArmor's docker-default does) can cover nothing: then nothing is
started.

Where any of that cannot be done it exits 97 and starts nothing.

Not held: system calls are not filtered, because a server's processes talk over unix sockets; no PID namespace is
made, so the caller ends what it started by its process group. Both are for the machine to close by being deleted."""

import ctypes
import fcntl
import glob
import importlib.util
import os
import re
import socket
import struct
import sys
from pathlib import Path

CLONE_NEWNS, CLONE_NEWNET = 0x00020000, 0x40000000
MS_RDONLY, MS_NOSUID, MS_NODEV = 1, 2, 4
SIOCGIFFLAGS, SIOCSIFFLAGS, IFF_UP = 0x8913, 0x8914, 1
REFUSED = 97
NETWORK_FILE_SYSTEMS = re.compile(
    r"nfs4?|lustre|ceph|cifs|smb3|smbfs|wekafs|glusterfs|beegfs|gpfs|virtiofs|9p|fuse(\..*)?"
)
DEVICES = ("/dev/kfd", "/dev/dri/*", "/dev/null", "/dev/zero", "/dev/urandom", "/dev/random")
SHARED_MEMORY = "/dev/shm"
# what the command does not start with: names that carry a credential or a way out of the machine
CREDENTIAL = re.compile(
    r"_AUTH$|KEY|TOKEN|SECRET|PASSW|CREDENTIAL|^ANTHROPIC_|^MODEL_|ASKPASS|_PROXY$|INDEX_URL|"
    r"^SSH_AUTH_SOCK$|^DOCKER_AUTH_CONFIG$|^GIT_SSH_COMMAND$|^MYSQL_PWD$",
    re.IGNORECASE,
)
# a server of one machine finds its own ranks on loopback, whatever interface the machine's environment names
LOOPBACK_ONLY = {"GLOO_SOCKET_IFNAME": "lo", "NCCL_SOCKET_IFNAME": "lo"}

libc = ctypes.CDLL(None, use_errno=True)


def refused(what):
    print(f"shut.py: {what}: nothing is started", file=sys.stderr, flush=True)
    sys.exit(REFUSED)


def mounts():
    """[(mount point, file system type)] of this mount namespace."""
    said = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        head, tail = line.split(" - ", 1)
        point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), head.split()[4])
        said.append((point, tail.split()[0]))
    return said


def within(path, directory):
    return path == directory or path.startswith(directory.rstrip("/") + "/")


def covers(table, kept, extra):
    """The directories to cover: each network mount that holds nothing of ``kept``, and ``extra``. A directory below
    another one to cover needs no cover of its own."""
    wanted = [point for point, kind in table if NETWORK_FILE_SYSTEMS.fullmatch(kind)]
    wanted = [point for point in wanted if not any(within(k, point) for k in kept)] + list(extra)
    done = []
    for point in sorted({os.path.realpath(p) for p in wanted if os.path.isdir(p)}, key=len):
        if not any(within(point, one) for one in done):
            done.append(point)
    return done


def mount(source, target, kind, flags, data=None):
    words = [None if w is None else w.encode() for w in (source, target, kind)]
    if libc.mount(*words, ctypes.c_ulong(flags), None if data is None else data.encode()):
        error = ctypes.get_errno()
        raise OSError(error, f"mount of {target}: {os.strerror(error)}")


def loopback_up():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        asked = struct.pack("16sH14x", b"lo", 0)
        flags = struct.unpack("16sH", fcntl.ioctl(sock, SIOCGIFFLAGS, asked)[:18])[1]
        fcntl.ioctl(sock, SIOCSIFFLAGS, struct.pack("16sH14x", b"lo", flags | IFF_UP))


def environment(env):
    # git's settings by variables go as a whole: their names belong together (git stops at a count whose key is missing),
    # and a header with a token is set this way
    kept = {k: v for k, v in env.items() if not (CREDENTIAL.search(k) or k.startswith("GIT_CONFIG"))}
    return kept | LOOPBACK_ONLY


def landlock():
    here = Path(__file__).resolve()
    for place in (here.parents[2] / "kernel/landlock.py", here.parent / "landlock.py"):
        if place.is_file():
            spec = importlib.util.spec_from_file_location("landlock", place)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise OSError("kernel/landlock.py is not beside these scripts")


def parse(words):
    said, names, network = {"--read": [], "--write": [], "--cover": []}, iter(words), False
    for name in names:
        if name == "--":
            command = list(names)
            if not said["--write"] or not command:
                refused("a --write directory and a command are needed")
            return said["--read"], said["--write"], said["--cover"], network, command
        if name == "--cover-network":
            network = True
            continue
        value = next(names, None)
        if name not in said or value is None:
            refused(f"what is {name}?")
        said[name] += [part for part in value.split(":") if part]
    refused("there is no -- before the command")


def main(words):
    read, write, extra, network, command = parse(words)
    if os.getuid() != 0:
        refused("it is started as root of a user namespace of its own (userns.py)")
    if Path("/proc/self/uid_map").read_text().split()[:3] == ["0", "0", "4294967295"]:
        refused("this is the machine's own user namespace; start it through userns.py")
    try:
        module = landlock()
        if libc.unshare(CLONE_NEWNS | CLONE_NEWNET):
            raise OSError(ctypes.get_errno(), "no mount and network namespace could be made")
        # what is mounted here is not seen outside: the mounts of a lesser user namespace take and give none back
        kept = [os.path.realpath(p) for p in (*read, *write)]
        covered = covers(mounts() if network else [], kept, extra)
        if held := sorted({k for k in kept for one in covered if within(k, one)}):
            raise OSError(f"what the command is to read or write lies under a cover: {', '.join(held)}")
        for point in covered:
            mount("tmpfs", point, "tmpfs", MS_RDONLY | MS_NOSUID | MS_NODEV, "size=4k,mode=0700")
        loopback_up()
        devices = [path for pattern in DEVICES for path in glob.glob(pattern) if not os.path.isdir(path)]
        readable = [p for p in read if os.path.isdir(p)]
        writable = [p for p in (*write, SHARED_MEMORY) if os.path.isdir(p)]
        module.confine(readable, writable, devices, [p for p in read if os.path.isfile(p)])
        env = environment(os.environ)
        print(
            f"shut.py: covered {len(covered)} mounts, confined to {len(writable)} writable directories",
            flush=True,
        )
        os.execvpe(command[0], command, env)
    except OSError as error:
        refused(f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main(sys.argv[1:])
