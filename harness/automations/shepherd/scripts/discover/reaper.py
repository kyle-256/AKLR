"""Stands between the job and one of its sandboxes, so that nothing the sandbox leaves is left to the machine.

    python3 -I reaper.py JOB COMMAND...

A process whose parent ended before it goes to the machine's first process. Where that one collects nothing (a
container started with ``sleep``), the process stays when it ends and keeps its kernel keyring: a user may hold only so
many, and then no sandbox of that user starts any more. This process is the subreaper of what it starts, so they come
here instead. A sandbox that is ended from outside leaves them; one that ends by itself leaves none.

JOB is the job's process id. COMMAND runs in a session of its own. This process waits until nothing of it is left and
ends as COMMAND did, with its exit code or by its signal. It kills COMMAND's process group when it is told to end
(SIGTERM, SIGINT, SIGHUP) and when the job dies.
"""

import ctypes
import os
import signal
import subprocess
import sys

PR_SET_PDEATHSIG, PR_SET_CHILD_SUBREAPER = 1, 36
ENDING = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


def main(job, *command):
    group, told = [], []

    def end(*_):
        told.append(True)
        for leader in group:
            try:
                os.killpg(leader, signal.SIGKILL)
            except ProcessLookupError:
                pass

    for sign in ENDING:
        signal.signal(sign, end)
    libc = ctypes.CDLL(None, use_errno=True)
    for option, value in ((PR_SET_CHILD_SUBREAPER, 1), (PR_SET_PDEATHSIG, signal.SIGTERM)):
        if libc.prctl(option, ctypes.c_ulong(value), 0, 0, 0):
            raise OSError(ctypes.get_errno(), "the sandbox's processes could not be taken over")
    if os.getppid() != int(job):  # it died before its death could be asked for: nothing is started
        return 1
    # kept until the end: a Popen that is let go collects its child itself where that has ended already, and then the
    # status of a short command is lost
    process = subprocess.Popen(command, start_new_session=True)
    child = process.pid
    group.append(child)
    if told:  # told to end while the command was being started
        end()
    code = 1
    while True:
        try:
            ended = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOWAIT).si_pid
        except ChildProcessError:
            break
        if ended == child:
            end()  # before it is collected: until then its number is still its group's
            group.clear()
        status = os.waitpid(ended, 0)[1]
        if ended == child:
            code = process.returncode = os.waitstatus_to_exitcode(status)
    if code < 0:
        if -code != signal.SIGKILL:
            signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
