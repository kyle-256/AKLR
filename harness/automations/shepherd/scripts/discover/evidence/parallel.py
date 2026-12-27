"""One process a trace: a trace takes a minute to read, and the traces of a sample do not depend on each other.

The processes are forked here and answer through files: multiprocessing's pools need semaphores below /dev/shm, which a
confined run does not have. An answer is pickled. It is written and read by one program and its own children, under one
confinement, in a directory that only its user can open and that is gone when the call returns: whoever can write an
answer could as well write the program's memory. Nothing outside reads them.

A fork copies only the thread that asks for it, and a lock another thread holds stays held in the copy for ever. So a
process that has more than one thread reads the items itself, one after another, with the same answers. Where there is
no /proc to count them in (a sandbox that may not mount one), a process is taken to have one thread if Python started
no other and nothing is loaded that starts threads of its own."""

import _thread
import os
import pickle
import reprlib
import signal
import sys
import tempfile
import time
import traceback

# as many as the traces of one sample: four ranks and their graph captures
MOST = 8
# seconds the processes of one call may take together: under the hour a program is given, so that it says what hung
LIMIT = 1800
# packages that start threads Python does not count
NATIVE = ("numpy", "torch", "pyarrow", "polars")


def each(function, items, most=MOST, seconds=LIMIT):
    """[function(item)] in the items' order, each in a process of its own, at most ``most`` at a time. What
    ``function`` raises is raised here, for the first item that raised it; what it returns has to pickle. A process that
    ends without its whole answer fails the call: there is no list with one missing. So does a call whose processes
    have not all ended after ``seconds``; what still runs then is killed. Items read in this process have no such
    limit. ``most`` has to be a positive whole number, else ValueError."""
    if type(most) is not int or most < 1:  # nothing would ever be started, or the limit would hold nothing
        raise ValueError(f"at most {most!r} processes at a time: it has to be a positive whole number")
    items = list(items)
    if len(items) < 2:
        return [function(item) for item in items]
    if not alone():
        print(
            f"one thread is not all this process has: {len(items)} items are read one after another",
            file=sys.stderr,
        )
        return [_meant(pickle.loads(_said(function, item))) for item in items]
    until = time.monotonic() + seconds
    with tempfile.TemporaryDirectory(prefix="each_") as made:  # mode 0700
        answers = [os.path.join(made, str(n)) for n in range(len(items))]
        running, ended = {}, [None] * len(items)  # {process id: its item's number}, each item's wait status

        def one_ends():
            if not _wait(running, ended, until):
                late = ", ".join(f"item {n + 1} ({_short(items[n])})" for n in sorted(running.values()))
                name = getattr(getattr(function, "func", function), "__name__", "a process")
                raise RuntimeError(
                    f"reading the sample took more than {seconds} s: {name} had not finished {late}, of {len(items)}"
                )

        try:
            for number, (item, answer) in enumerate(zip(items, answers)):
                if len(running) == most:
                    one_ends()
                running[_start(function, item, answer)] = number
            while running:
                one_ends()
        finally:
            _end(running)
        return [_read(answer, status) for answer, status in zip(answers, ended)]


def alone():
    """Whether this process has one thread, as far as it can be told."""
    try:
        return len(os.listdir("/proc/self/task")) == 1
    except OSError:  # _count(): the threads Python started that still run, the main one aside
        return _thread._count() == 0 and not any(name in sys.modules for name in NATIVE)


def _wait(running, ended, until):
    """Wait for whichever of ``running`` ends first: a slow one must not leave the others' places empty. Only these are
    waited for, not any child of this process. False when none has ended by ``until`` (time.monotonic)."""
    while True:
        for process in running:
            done, status = os.waitpid(process, os.WNOHANG)
            if done:
                ended[running.pop(process)] = status
                return True
        if time.monotonic() >= until:
            return False
        time.sleep(0.005)


def _end(running):
    """Kill and collect what of ``running`` still runs, so that nothing of a failed call stays behind."""
    for process in running:
        os.kill(process, signal.SIGKILL)
    # one stuck in the kernel (a hung mount) dies only later: it is not waited for without end
    until = time.monotonic() + 10
    statuses = {}
    while running and _wait(running, statuses, until):
        pass


def _short(item):
    short = reprlib.Repr()
    short.maxstring = short.maxother = 200
    return short.repr(item)


def _said(function, item):
    """What ``function(item)`` returned or raised, as the bytes of an answer."""
    try:
        said = True, function(item)
    except BaseException as error:
        said = False, error
    try:
        data = pickle.dumps(said)
        if not said[0]:  # an exception is made again from its args alone, which not every class takes
            pickle.loads(data)
    except Exception:
        data = pickle.dumps((False, RuntimeError(f"{type(said[1]).__name__}: {said[1]}")))
    return data


def _meant(said):
    worked, value = said
    if not worked:
        raise value
    return value


def _start(function, item, answer):
    """The id of a process that writes what ``function(item)`` returned or raised to the file ``answer``."""
    sys.stdout.flush()
    sys.stderr.flush()
    if process := os.fork():
        return process
    code = 1
    try:
        data = _said(function, item)
        with open(answer, "wb") as out:
            out.write(data)
        code = 0  # only once the whole answer is written
    except BaseException:
        traceback.print_exc()  # no answer can be written, and the parent sees only the status
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # nothing of the parent's is cleaned up here


def _read(answer, status):
    if status:
        raise RuntimeError(f"a process reading the sample ended without its answer (wait status {status})")
    try:
        with open(answer, "rb") as held:
            said = pickle.load(held)
    except (OSError, EOFError, pickle.UnpicklingError) as error:
        raise RuntimeError("a process reading the sample ended without its answer") from error
    return _meant(said)
