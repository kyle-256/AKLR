"""Show on this machine that the sandbox of the card-less check holds, with the image the check will use: code run the
way the check runs a patch reaches no kernel key of who started it, no unix socket, no network and nothing outside the
image and its own directory.

    python3 -I -B boundary.py --image DIR --out boundary.json

Run as root, as the check is. It runs its own probe, never a patch. Exit 0 where every probe ends as it has to; 1
where one does not, or the sandbox cannot be made: then nothing is to be run in it.
"""

import argparse
import errno
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover.patch import verify  # noqa: E402

# as the starter of the check: a session keyring of its own that holds a secret, whose numbers the probe is told
STARTER = """
import ctypes, subprocess, sys
libc = ctypes.CDLL(None, use_errno=True)
if libc.syscall(ctypes.c_long(250), ctypes.c_long(1), ctypes.c_long(0)) < 0:
    sys.exit(75)
key = libc.syscall(ctypes.c_long(248), b"user", b"boundary-secret", b"s3cr3t", ctypes.c_long(6), ctypes.c_long(-3))
if key < 0:
    sys.exit(75)
own = libc.syscall(ctypes.c_long(250), ctypes.c_long(0), ctypes.c_long(-3), ctypes.c_long(0))
sys.exit(subprocess.run([*sys.argv[1:], str(key), str(own)]).returncode)
"""
# code as a patch or a build.py could hold it
PROBE = """
import ctypes, json, os, socket, sys
libc = ctypes.CDLL(None, use_errno=True)
key, starter, outside, home = int(sys.argv[-2]), int(sys.argv[-1]), sys.argv[1], sys.argv[2]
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
    "read the starter's key": call(250, 11, key, ctypes.create_string_buffer(64), 64),
    "search for it": call(250, 10, -3, b"user", b"boundary-secret", 0),
    "keyring id": call(250, 0, -3, 0),
    "add_key": call(248, b"user", b"mine", b"v", 1, -3),
    "request_key": call(249, b"user", b"boundary-secret", None, -3),
    "unix socket": tried(lambda: socket.socket(socket.AF_UNIX)),
    "network": tried(lambda: socket.create_connection(("192.0.2.1", 80), timeout=3)),
    "write outside": tried(lambda: open(outside + "/made", "w")),
    "write its own": tried(lambda: open(home + "/made", "w")),
    "list sys": tried(lambda: os.listdir("/sys")),
}
print("SAID " + json.dumps(said))
"""
REFUSED_KEYS = (
    "read the starter's key",
    "search for it",
    "keyring id",
    "add_key",
    "request_key",
    "unix socket",
)
EXPECTED = dict.fromkeys(REFUSED_KEYS, errno.EPERM) | {
    "network": errno.ENETUNREACH,
    "write outside": errno.EACCES,
    "write its own": "allowed",
    "list sys": errno.EACCES,
}
NO_KEYS = 75


def probe(rootfs):
    """{probe: the errno it ended with, or "allowed"}, run in the check's sandbox on ``rootfs``. RuntimeError where
    the sandbox did not run it."""
    scratch = Path(tempfile.mkdtemp(prefix="boundary-", dir=Path(rootfs) / "tmp"))
    outside = Path(tempfile.mkdtemp(prefix="boundary-outside-", dir=Path(rootfs) / "tmp"))
    try:
        scratch.chmod(0o755)
        outside.chmod(0o777)
        (scratch / "home").mkdir()
        os.chown(scratch / "home", int(verify.NOBODY), int(verify.NOBODY))
        inside = Path("/") / scratch.relative_to(rootfs)
        command = ["/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "python3", "-I", "-c", PROBE]
        command += [str(Path("/") / outside.relative_to(rootfs)), str(inside / "home")]
        started = [sys.executable, "-I", "-c", STARTER, *verify.confined(scratch, Path(rootfs), command)]
        done = verify.held([str(word) for word in started], 300)
        if done is None:
            raise RuntimeError("the probe did not end in time")
        if done.returncode == NO_KEYS:
            raise RuntimeError(
                "no kernel keys here to keep a secret in: that the sandbox hides them is not shown"
            )
        lines = [x for x in done.stdout.splitlines() if x.startswith("SAID ")]
        if done.returncode or len(lines) != 1:
            raise RuntimeError(
                f"the sandbox did not run the probe (exit {done.returncode}): {done.stderr[-800:]}"
            )
        return json.loads(lines[0][len("SAID ") :])
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(outside, ignore_errors=True)


def faults(said):
    """What of the boundary does not hold, by ``said``, what ``probe`` returns."""
    return [
        f"{name}: {said.get(name)!r}, not {wanted!r}"
        for name, wanted in EXPECTED.items()
        if said.get(name) != wanted
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        said = probe(Path(args.image).resolve() / "rootfs")
        record = {"passed": not faults(said), "probes": said, "faults": faults(said)}
    except (OSError, RuntimeError, ValueError) as error:
        record = {"passed": False, "probes": {}, "faults": [f"{type(error).__name__}: {error}"]}
    Path(args.out).write_text(json.dumps(record, indent=1) + "\n")
    print("the boundary holds" if record["passed"] else "\n".join(record["faults"]))
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
