"""``unshare --user --map-root-user`` for a job that is root, with nobody mapped beside root: a file of nobody's, such
as one of a shared mount or a /dev/null that a container gives to nobody, stays one that the job's program opens, as it
does outside. Writing a map of two users is root's to do, and there may be no newuidmap for unshare to do it with.

    python3 -I userns.py COMMAND...

The command runs as root of the new user namespace and does not outlive this process.
"""

import ctypes
import os
import signal
import sys

CLONE_NEWUSER, PR_SET_PDEATHSIG = 0x10000000, 1
MAPPED = "0 0 1\n65534 65534 1\n"


def main(*command):
    libc = ctypes.CDLL(None, use_errno=True)
    (made, say_made), (mapped, say_mapped) = os.pipe(), os.pipe()
    child = os.fork()
    if not child:
        os.close(made)
        os.close(say_mapped)
        if libc.unshare(CLONE_NEWUSER):
            raise OSError(ctypes.get_errno(), "no user namespace could be made")
        libc.prctl(PR_SET_PDEATHSIG, ctypes.c_ulong(signal.SIGKILL), 0, 0, 0)
        os.write(say_made, b"1")
        if os.read(mapped, 1) != b"1":
            os._exit(1)
        os.execvp(command[0], command)
    os.close(say_made)
    os.close(mapped)
    if os.read(made, 1) == b"1":
        for name in ("uid_map", "gid_map"):
            with open(f"/proc/{child}/{name}", "w") as out:
                out.write(MAPPED)
        os.write(say_mapped, b"1")
    code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    os._exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main(*sys.argv[1:])
