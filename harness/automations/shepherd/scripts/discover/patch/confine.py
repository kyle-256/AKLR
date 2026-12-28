"""The sandbox of the card-less check. What runs there is a patch an agent wrote, so it is held as the job's programs
are, with the same functions (netns.py, kernel/landlock.py), and shut in the serving image besides.

    python3 -I confine.py [--keyring=NUMBER] ROOTFS WRITABLE READABLE:READABLE:... COMMAND...

Started in the sandbox's user and namespaces, through ``netns.py --new-keyring``, which as root joins the session
keyring first and says its NUMBER. It confines itself to READABLE and WRITABLE with Landlock, sees that the keyring is
the sandbox's own, refuses the system calls netns.py refuses (kernel keys, unix sockets, attributes) and runs COMMAND
with ROOTFS as its root. Where any of that cannot be done it exits 97 and starts nothing.

verify.py puts netns.py and landlock.py beside a copy of this file."""

import importlib.util
import os
import sys
from pathlib import Path


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(*args):
    netns = load("netns")
    told = None
    if args[0].startswith("--keyring="):
        told, args = int(args[0].removeprefix("--keyring=")), args[1:]
    root, writable, readable, *command = args
    try:
        landlock = load("landlock")
        netns.own_keyring(landlock.libc, told)
        readable = readable.split(":")
        devices = [os.path.join(root, device.lstrip("/")) for device in netns.DEVICES]
        files = [path for path in readable if os.path.isfile(path)]
        landlock.confine(readable, writable, [d for d in devices if os.path.exists(d)], files)
        netns.only_ip_sockets(landlock.libc)
        os.chroot(root)
        os.chdir("/")
        os.execv(command[0], command)
    except OSError as error:
        print(f"{netns.SAID}{error}", file=sys.stderr, flush=True)
        sys.exit(netns.NOT_STARTED)


if __name__ == "__main__":
    main(*sys.argv[1:])
