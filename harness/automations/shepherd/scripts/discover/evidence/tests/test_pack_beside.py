"""The programs that run beside the packer's own work are processes of their own and no threads, and none of them
outlives the pack, however it ends."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import check  # noqa: E402
import pack  # noqa: E402
import synthetic  # noqa: E402

TREE = synthetic.TREE


def running(pid_file):
    """Whether the process that wrote its number there still runs."""
    try:
        with open(f"/proc/{pid_file.read_text()}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def script(path, body):
    path.write_text(f"import os, sys, time\nfrom pathlib import Path\n{body}")
    return path


def sleeper(tmp_path):
    pid_file = tmp_path / "pid"
    body = f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\ntime.sleep(60)\n"
    return script(tmp_path / "sleeper.py", body), pid_file


def started(pid_file):
    until = time.monotonic() + 30
    while time.monotonic() < until:
        if pid_file.is_file() and pid_file.read_text():
            return
        time.sleep(0.01)
    raise AssertionError("the program did not start")


def test_what_a_program_beside_prints_is_handed_back_and_one_that_fails_stops(tmp_path):
    loud = script(tmp_path / "loud.py", "sys.stdout.write('x' * 2_000_000)\n")
    fails = script(tmp_path / "fails.py", "sys.exit('it could not')\n")
    threads = threading.active_count()
    with pack.beside() as start:
        first, second = start("the loud one", [loud]), start("the failing one", [fails])
        assert threading.active_count() == threads
        assert first() == "x" * 2_000_000
        with pytest.raises(pack.Stopped, match=r"the failing one failed \(rc 1\): it could not"):
            second()


def test_a_program_beside_that_takes_too_long_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "PROGRAM_SECONDS", 1.0)
    path, pid_file = sleeper(tmp_path)
    with pytest.raises(subprocess.TimeoutExpired), pack.beside() as start:
        answer = start("the slow one", [path])
        answer()
    assert not running(pid_file)


def test_nothing_beside_outlives_the_block(tmp_path):
    path, pid_file = sleeper(tmp_path)
    with pytest.raises(RuntimeError), pack.beside() as start:
        start("the slow one", [path])
        started(pid_file)
        raise RuntimeError("something else went wrong")
    assert not running(pid_file)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    if synthetic.commit_of(TREE) is None:
        pytest.skip("the sample's frames and measured values are held against a git checkout of AKLR")
    return synthetic.write(tmp_path_factory.mktemp("made"), TREE)


@pytest.mark.parametrize("still_running", ["the contract index", "the route program"])
def test_a_pack_that_fails_while_a_program_runs_beside_it_says_why_and_leaves_nothing(
    made, tmp_path, monkeypatch, still_running
):
    """``still_running`` writes into the pack's directories for some seconds, and what comes after its start fails."""
    pid_file = tmp_path / "pid"
    index = still_running == "the contract index"
    writes = 'sys.argv[sys.argv.index("--out") + 1]' if index else 'sys.argv[sys.argv.index("--items") + 1]'
    slow = script(
        tmp_path / "slow.py",
        f"into = Path({writes})\n"
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "until = time.monotonic() + 20\n"
        "while time.monotonic() < until:\n"
        "    try:\n"
        "        (into / f'left{time.monotonic_ns()}').write_text('')\n"
        "    except OSError:\n"
        "        pass\n"
        "    time.sleep(0.002)\n",
    )
    campaign = tmp_path / "campaign" / "check"
    campaign.mkdir(parents=True)
    (campaign / "check.py").write_text("")
    script(
        campaign / "contracts_index.py",
        'out = Path(sys.argv[sys.argv.index("--out") + 1])\n'
        "(out / 'contracts').mkdir()\n"
        "(out / 'contracts.md').write_text('')\n",
    )

    class Popen(subprocess.Popen):
        def __init__(self, argv, *args, **kwargs):
            name = Path(str(argv[2])).name if len(argv) > 2 else ""
            if index and name == "contracts_index.py":
                argv = [argv[0], "-B", str(slow), *argv[3:]]
            elif index and name == "evidence_pack.py":
                started(pid_file)
                argv = [argv[0], "-c", "import sys; sys.exit('made to fail')"]
            elif not index and name == "route_decisions.py":
                argv = [argv[0], "-B", str(slow), *argv[3:]]
            super().__init__(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", Popen)
    if not index:

        def fail(*_):
            started(pid_file)
            raise RuntimeError("made to fail")

        monkeypatch.setattr(pack, "under_of", fail)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    threads = threading.active_count()
    sources = made / "sources"
    argv = [made, TREE, sources / "sglang", sources / "aiter", tmp_path / "pack"]
    argv += ["--campaign", campaign.parent, "--evidence-only"]

    assert pack.main([str(a) for a in argv]) == check.EXIT_REFUSED

    (problem,) = json.loads((tmp_path / "pack" / "check.json").read_text())["problems"]
    assert problem["id"] == "pack" and "made to fail" in problem["what"], problem
    assert not running(pid_file)
    assert os.listdir(tmp_path / "tmp") == []
    assert [p.name for p in tmp_path.glob("pack*")] == ["pack"]
    assert threading.active_count() == threads
