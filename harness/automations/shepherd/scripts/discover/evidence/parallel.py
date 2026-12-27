"""One process a trace: a trace takes a minute to read, and the traces of a sample do not depend on each other.

The processes are forked here and answer through files: multiprocessing's pools need semaphores below /dev/shm, which a
confined run does not have. An answer is pickled. It is written and read by one program and its own children, under one
confinement, in a directory that only its user can open and that is gone when the call returns: whoever can write an
answer could as well write the program's memory. Nothing outside reads them."""

import os
import pickle
import sys
import tempfile
import time
import traceback

# as many as the traces of one sample: four ranks and their graph captures
MOST = 8


def each(function, items, most=MOST):
    """[function(item)] in the items' order, each in a process of its own, at most ``most`` at a time. What
    ``function`` raises is raised here, for the first item that raised it; what it returns has to pickle. A process that
    ends without its whole answer fails the call: there is no list with one missing. ``most`` has to be a positive whole
    number, else ValueError."""
    if type(most) is not int or most < 1:  # nothing would ever be started, or the limit would hold nothing
        raise ValueError(f"at most {most!r} processes at a time: it has to be a positive whole number")
    items = list(items)
    if len(items) < 2:
        return [function(item) for item in items]
    with tempfile.TemporaryDirectory(prefix="each_") as made:  # mode 0700
        answers = [os.path.join(made, str(n)) for n in range(len(items))]
        running, ended = {}, [None] * len(items)  # {process id: its item's number}, each item's wait status
        try:
            for number, (item, answer) in enumerate(zip(items, answers)):
                if len(running) == most:
                    _wait(running, ended)
                running[_start(function, item, answer)] = number
        finally:
            while running:
                _wait(running, ended)
        return [_read(answer, status) for answer, status in zip(answers, ended)]


def _wait(running, ended):
    """Wait for whichever of ``running`` ends first: a slow one must not leave the others' places empty. Only these are
    waited for, not any child of this process."""
    while True:
        for process in running:
            done, status = os.waitpid(process, os.WNOHANG)
            if done:
                ended[running.pop(process)] = status
                return
        time.sleep(0.005)


def _start(function, item, answer):
    """The id of a process that writes what ``function(item)`` returned or raised to the file ``answer``."""
    sys.stdout.flush()
    sys.stderr.flush()
    if process := os.fork():
        return process
    code = 1
    try:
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
            worked, said = pickle.load(held)
    except (OSError, EOFError, pickle.UnpicklingError) as error:
        raise RuntimeError("a process reading the sample ended without its answer") from error
    if not worked:
        raise said
    return said
