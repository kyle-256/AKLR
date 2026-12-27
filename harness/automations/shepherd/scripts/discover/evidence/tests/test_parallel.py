"""One process a trace: the answers come in the items' order, and a process that ends without its whole answer fails
the call."""

import collections
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import parallel  # noqa: E402

ALONE = parallel.alone


@pytest.fixture(autouse=True)
def forks(monkeypatch):
    """As in the programs that call each(): one thread. A test runner may have more, as under pytest -n."""
    monkeypatch.setattr(parallel, "alone", lambda: True)


def twice(item):
    return item * 2, os.getpid()


def test_each_item_is_read_in_a_process_of_its_own_and_answered_in_order():
    answers = parallel.each(twice, range(20), 3)
    assert [value for value, _ in answers] == list(range(0, 40, 2))
    assert len({process for _, process in answers}) == 20 and os.getpid() not in {p for _, p in answers}


def test_a_slow_item_holds_no_other_back(tmp_path):
    def read(item):
        if item == 0:  # ends only once the third has started, which it can only in the second's place
            until = time.monotonic() + 30
            while not (tmp_path / "third").exists():
                assert time.monotonic() < until, "the third was never started"
                time.sleep(0.01)
        if item == 2:
            (tmp_path / "third").touch()
        return item

    assert parallel.each(read, range(3), 2) == [0, 1, 2]


@pytest.mark.parametrize("most", [0, -1, 1.5, "2", None, True])
@pytest.mark.parametrize("items", [[], [1], [1, 2]], ids=["none", "one", "two"])
def test_a_number_of_processes_that_is_no_positive_whole_number_is_refused(most, items):
    with pytest.raises(ValueError, match="positive whole number"):
        parallel.each(twice, items, most)


def test_one_item_is_read_here():
    assert parallel.each(twice, [4]) == [(8, os.getpid())]


def test_no_semaphore_is_asked_for(monkeypatch):
    import multiprocessing.synchronize

    monkeypatch.setattr(multiprocessing.synchronize.SemLock, "__init__", None)  # as where /dev/shm is closed
    assert [value for value, _ in parallel.each(twice, range(4))] == [0, 2, 4, 6]


def test_what_the_first_item_in_order_raised_is_raised_here():
    def refuse(item):
        if item:
            raise ValueError(f"item {item}")
        return item

    with pytest.raises(ValueError, match="item 1"):
        parallel.each(refuse, range(4))


class Both(Exception):
    def __init__(self, what, where):
        super().__init__(f"{what} at {where}")


def test_an_exception_that_cannot_be_made_again_keeps_its_name_and_message():
    def refuse(item):
        raise Both("no such kernel", "line 7")

    with pytest.raises(RuntimeError, match="^Both: no such kernel at line 7$"):
        parallel.each(refuse, range(2))


def test_an_answer_that_cannot_be_written_says_why(capfd):
    def full(item):
        import builtins

        def refused(path, mode="r", *args, **kwargs):  # in this process alone: it was forked
            if "w" in mode:
                raise OSError(28, "No space left on device")
            return whole(path, mode, *args, **kwargs)

        whole, builtins.open = builtins.open, refused
        return item

    with pytest.raises(RuntimeError, match="ended without its answer"):
        parallel.each(full, range(2))
    assert "No space left on device" in capfd.readouterr().err


def ends(how):
    def end(item):
        if item == 2:
            if how == "killed":
                os.kill(os.getpid(), signal.SIGKILL)
            if how == "exit code":
                os._exit(3)
            if how == "no answer":
                os._exit(0)
        return item

    return end


@pytest.mark.parametrize("how", ["killed", "exit code", "no answer"])
def test_a_process_that_ends_without_its_answer_fails_the_call(how):
    with pytest.raises(RuntimeError, match="ended without its answer"):
        parallel.each(ends(how), range(4))


def test_half_an_answer_fails_the_call(monkeypatch):
    whole = parallel.pickle.dumps
    monkeypatch.setattr(parallel.pickle, "dumps", lambda said: whole(said)[: len(whole(said)) // 2])
    with pytest.raises(RuntimeError, match="ended without its answer"):
        parallel.each(twice, range(3))


def test_the_answers_are_in_a_directory_of_the_users_own_that_is_gone_afterwards(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def mode_of_the_directory(item):
        (made,) = tmp_path.iterdir()
        return stat.S_IMODE(made.stat().st_mode)

    assert parallel.each(mode_of_the_directory, range(2)) == [0o700, 0o700]
    assert list(tmp_path.iterdir()) == []


def test_a_process_with_one_thread_reads_in_processes_of_their_own():
    code = "import os, parallel; print(len({*parallel.each(lambda item: os.getpid(), range(3))} - {os.getpid()}))"
    env = os.environ | {"PYTHONPATH": str(Path(parallel.__file__).parent)}
    done = subprocess.run(
        [sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=60
    )
    assert done.stdout == "3\n", done.stderr


def test_beside_another_thread_the_items_are_read_here(monkeypatch):
    monkeypatch.setattr(parallel, "alone", ALONE)
    lock, held, leave = threading.Lock(), threading.Event(), threading.Event()

    def holder():
        with lock:
            held.set()
            time.sleep(0.5)
        leave.wait()

    def read(item):
        with lock:  # a process forked while the other thread holds it would wait here for ever
            return twice(item)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert held.wait(10)
        answers = parallel.each(read, range(3), seconds=20)
    finally:
        leave.set()
        thread.join()
    assert answers == [(0, os.getpid()), (2, os.getpid()), (4, os.getpid())]


def closed(path):
    raise PermissionError(13, "Permission denied", path)


def test_where_proc_cannot_be_read_a_process_with_one_thread_still_forks():
    code = (
        "import os, parallel\n"
        "def closed(path): raise PermissionError(13, 'denied', path)\n"
        "parallel.os.listdir = closed\n"
        "print(len({*parallel.each(lambda item: os.getpid(), range(3))} - {os.getpid()}))"
    )
    env = os.environ | {"PYTHONPATH": str(Path(parallel.__file__).parent)}
    done = subprocess.run(
        [sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=60
    )
    assert done.stdout == "3\n", done.stderr


@pytest.mark.parametrize("what", ["a thread of Python's", "a library with threads of its own"])
def test_where_proc_cannot_be_read_and_there_may_be_threads_the_items_are_read_here(monkeypatch, what):
    monkeypatch.setattr(parallel, "alone", ALONE)
    monkeypatch.setattr(parallel.os, "listdir", closed)
    for name in parallel.NATIVE:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(parallel._thread, "_count", lambda: 0)
    if what == "a thread of Python's":
        monkeypatch.setattr(parallel._thread, "_count", lambda: 1)
    else:
        monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    assert parallel.each(twice, range(3)) == [(0, os.getpid()), (2, os.getpid()), (4, os.getpid())]


def test_read_here_or_in_processes_the_answers_are_the_same(monkeypatch):
    def read(item):
        return collections.Counter(a=item), collections.defaultdict(list, b=[item]), {item}, (item, Path("x"))

    def refuse(item):
        if item:
            raise ValueError(f"item {item}")
        return item

    def odd(item):
        raise Both("no such kernel", "line 7")

    def said(function):
        try:
            answers = parallel.each(function, range(3))
        except Exception as error:
            return type(error), str(error)
        return answers, [[type(part) for part in answer] for answer in answers]

    forked = [said(function) for function in (read, refuse, odd, lambda item: lambda: item)]
    monkeypatch.setattr(parallel, "alone", lambda: False)
    assert [said(function) for function in (read, refuse, odd, lambda item: lambda: item)][:3] == forked[:3]
    assert said(lambda item: lambda: item)[0] is forked[3][0] is RuntimeError


def test_a_process_that_does_not_end_fails_the_call_and_none_stays(tmp_path):
    def sleeps(item):
        (tmp_path / str(item)).write_text(str(os.getpid()))
        if item:
            time.sleep(600)
        return item

    began = time.monotonic()
    with pytest.raises(
        RuntimeError, match=r"more than 2 s: sleeps had not finished item 2 \(1\), item 3 \(2\), of 4"
    ):
        parallel.each(sleeps, range(4), 2, seconds=2)
    assert time.monotonic() - began < 30
    assert sorted(made.name for made in tmp_path.iterdir()) == ["0", "1", "2"]
    for made in tmp_path.iterdir():
        with pytest.raises(ProcessLookupError):
            os.kill(int(made.read_text()), 0)
