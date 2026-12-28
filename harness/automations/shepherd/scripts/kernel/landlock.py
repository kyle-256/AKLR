"""Run a command that writes only below one directory, and reads only there and below a few others:

    python3 -I landlock.py READABLE:READABLE:... WRITABLE COMMAND...

Landlock (docs.kernel.org/userspace-api/landlock.html) needs no privileges. It also denies the command to inspect a
process that is not confined with it, so /proc shows it no other environment. sandbox.py starts this as the first
process of a PID namespace.
"""

import ctypes
import os
import struct
import subprocess
import sys

CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
PR_SET_NO_NEW_PRIVS = 38
# Before it, files elsewhere could be truncated.
MINIMUM_ABI = 3
EVERY_RIGHT = (1 << 15) - 1
# Execute, read files and list directories.
READ = 0b1101
READ_FILE = 1 << 2
# What applies to a single device file: write, read and truncate it.
DEVICE = 1 << 1 | READ_FILE | 1 << 14

libc = ctypes.CDLL(None, use_errno=True)


def syscall(number, *arguments):
    return libc.syscall(number, *(ctypes.c_long(a) if isinstance(a, int) else a for a in arguments))


def confine(readable, writable, devices=None, files=()):
    """Confine this process and those it starts, for good. ``writable``: a directory, or several. ``devices``: where
    given, the files below /dev that may be read and written, and nothing else there; without it all of /dev may be, as
    a coding agent's tests need. ``files``: single files that may be read besides what is below ``readable``."""
    if syscall(CREATE_RULESET, 0, 0, 1) < MINIMUM_ABI:
        raise OSError(f"this kernel has no Landlock of ABI {MINIMUM_ABI} or later")
    handled = struct.pack("Q", EVERY_RIGHT)
    ruleset = syscall(CREATE_RULESET, handled, len(handled), 0)
    allowed = {path: READ for path in readable if os.path.isdir(path)}
    allowed |= {path: READ_FILE for path in files if os.path.isfile(path)}
    allowed |= dict.fromkeys(
        [writable] if isinstance(writable, (str, os.PathLike)) else writable, EVERY_RIGHT
    )
    allowed |= {"/dev": EVERY_RIGHT} if devices is None else dict.fromkeys(devices, DEVICE)
    for path, rights in allowed.items():
        rule = struct.pack("=Qi", rights, os.open(path, os.O_PATH))
        if syscall(ADD_RULE, ruleset, 1, rule, 0):
            raise OSError(ctypes.get_errno(), f"Landlock refused the rule for {path}")
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) or syscall(RESTRICT_SELF, ruleset, 0):
        raise OSError(ctypes.get_errno(), "Landlock did not confine the process")


def run(command):
    """The command's exit code. The first process of a namespace also has to collect those that lost their parent."""
    started = subprocess.Popen(command)
    while True:
        pid, status = os.wait()
        if pid == started.pid:
            code = os.waitstatus_to_exitcode(status)
            return code if code >= 0 else 128 - code


if __name__ == "__main__":
    confine(sys.argv[1].split(":"), sys.argv[2])
    # Without the handlers' clean-up: the namespace ends with this process.
    os._exit(run(sys.argv[3:]))
