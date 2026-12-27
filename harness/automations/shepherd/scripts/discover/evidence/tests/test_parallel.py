"""One process a trace: the answers come in the items' order, and a process that ends without its whole answer fails
the call."""

import os
import signal
import stat
import sys
import tempfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import parallel  # noqa: E402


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
