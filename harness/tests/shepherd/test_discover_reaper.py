"""Nothing of a sandbox is left to the machine (reaper.py), with the real namespaces of the machine that runs the
tests, and a sandbox that cannot be set up says why in the run's record."""

import ctypes
import errno
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover import agents, netns, run, sandbox

# Stands where a machine's first process would: what a job leaves without a parent comes here, and is written down.
SPY = """
import ctypes, json, os, sys
ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
job = os.fork()
if not job:
    os.execv(sys.executable, [sys.executable, "-B", "-c", *sys.argv[2:]])
orphans, code = [], None
while True:
    try:
        pid = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOWAIT).si_pid
    except ChildProcessError:
        break
    if pid != job:
        orphans.append(pid)
    status = os.waitpid(pid, 0)[1]
    if pid == job:
        code = os.waitstatus_to_exitcode(status)
with open(sys.argv[1], "w") as out:
    json.dump({"code": code, "orphans": orphans}, out)
"""
# argv: the scripts, "program" or "agent", how long its command sleeps, its time limit, a file for the job's process id
JOB = """
import os, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from discover import sandbox
kind, seconds, limit = sys.argv[2], sys.argv[3], float(sys.argv[4])
Path(sys.argv[5]).write_text(str(os.getpid()))
if kind == "program":
    with tempfile.TemporaryDirectory() as at:
        try:
            done = sandbox.apart(lambda made: ["sleep", seconds], [], Path(at) / "out", limit)
        except subprocess.TimeoutExpired:
            sys.exit(3)
    sys.exit(done.returncode)
stage = sandbox.Stage()
try:
    directory = stage.add_agent("g1")
    env = sandbox.environment(stage, directory)
    command = ["sleep", seconds]
    code = sandbox.run(stage, directory, stage.root / "none.sock", command, env, "", stage.root / "log", limit)
finally:
    stage.remove()
sys.exit(3 if code == 124 else code)
"""


@pytest.fixture(scope="module", autouse=True)
def needs_a_sandbox():
    with tempfile.TemporaryDirectory() as directory:
        done = sandbox.apart(lambda made: ["true"], [], Path(directory) / "none", 60)
    if done.returncode:
        pytest.skip(f"no sandbox on this machine: {done.stderr[-300:]}")


@pytest.fixture
def place():
    """A directory that the sandbox's user can reach, for the stage and the files of one job."""
    with tempfile.TemporaryDirectory(dir="/var/tmp") as directory:
        os.chmod(directory, 0o755)
        yield Path(directory)


def keys(user):
    """How many kernel keys ``user`` holds, or None where that cannot be read."""
    try:
        lines = Path("/proc/key-users").read_text().split("\n")
    except OSError:
        return None
    held = {int(line.split(":")[0]): int(line.split()[3].split("/")[0]) for line in lines if line}
    return held.get(user, 0)


def user_of(kind):
    """Whose keys a sandbox of this kind holds: an agent's is another user where the job is root."""
    return sandbox.NOBODY if kind == "agent" and os.getuid() == 0 else os.getuid()


def until(holds, what, seconds=60):
    end = time.monotonic() + seconds
    while not (held := holds()):
        assert time.monotonic() < end, what
        time.sleep(0.05)
    return held


def no_more_keys(user, before):
    if before is not None:  # the kernel takes a key back a moment after its last holder is gone
        until(lambda: keys(user) <= before, f"kernel keys of user {user} were left behind", 30)


def processes():
    """``(process id, its parent, the words of its command line)`` of every process that is still at work."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            words = (entry / "cmdline").read_bytes().split(b"\0")
            state, parent = (entry / "stat").read_text().rsplit(")", 1)[1].split()[:2]
        except OSError:
            continue
        if state != "Z":
            yield int(entry.name), int(parent), [word.decode(errors="replace") for word in words if word]


def spied(place, *asked):
    """The job run below the spy: ``(the spy's process, the file of what it saw, the file of the job's id)``."""
    saw, ran = place / "saw.json", place / "job.pid"
    command = [sys.executable, "-B", "-c", SPY, str(saw), JOB, str(SCRIPTS), *asked, str(ran)]
    env = os.environ | {"DISCOVER_STAGE_PARENT": str(place)}
    return subprocess.Popen(command, env=env, start_new_session=True), saw, ran


@pytest.mark.parametrize("kind", ["program", "agent"])
@pytest.mark.parametrize(
    "seconds, limit, code", [("0", "60", 0), ("600", "3", 3)], ids=["ends by itself", "past its limit"]
)
def test_a_sandbox_leaves_nothing_behind(place, kind, seconds, limit, code):
    before = keys(user_of(kind))
    spy, saw, _ = spied(place, kind, seconds, limit)
    assert spy.wait(120) == 0
    assert json.loads(saw.read_text()) == {"code": code, "orphans": []}
    no_more_keys(user_of(kind), before)


@pytest.mark.parametrize("kind", ["program", "agent"])
def test_a_job_killed_outright_leaves_no_process_of_its_sandbox(place, kind):
    before, mark = keys(user_of(kind)), f"600.{os.getpid()}{len(kind)}"
    spy, saw, ran = spied(place, kind, mark, "600")
    try:
        until(
            lambda: any(words == ["sleep", mark] for _, _, words in processes()),
            "the sandbox did not start",
        )
        job = int(ran.read_text())
        # what the job itself started: the sandbox's reaper, and an agent's watcher
        beside = {pid for pid, parent, _ in processes() if parent == job}
        os.kill(job, signal.SIGKILL)
        assert spy.wait(120) == 0
    finally:
        spy.kill()
        spy.wait()
    said = json.loads(saw.read_text())
    assert said["code"] == -signal.SIGKILL and set(said["orphans"]) <= beside
    assert not any(mark in words for _, _, words in processes())
    no_more_keys(user_of(kind), before)


def test_a_full_quota_of_keys_is_said_to_be_one():
    class Full:
        def syscall(self, *arguments):
            ctypes.set_errno(errno.EDQUOT)
            return -1

    with pytest.raises(OSError, match="as many kernel keys as it may"):
        netns.leave_keyrings(Full())


def test_an_agent_whose_sandbox_did_not_start_says_why(tmp_path):
    stage = sandbox.Stage()
    try:
        launcher = stage.tools / "netns.py"
        text = launcher.read_text()
        assert text.count("leave_keyrings(landlock.libc)\n") == 1
        fails = "raise OSError(errno.EDQUOT, 'no new session keyring could be joined')\n"
        launcher.write_text(text.replace("leave_keyrings(landlock.libc)\n", fails))
        socket_path = stage.root / "no.sock"
        ran = agents.run_agents(
            stage, {"g2": "a task"}, socket_path, tmp_path, "answers.json", 60, client=("true",)
        )
    finally:
        stage.remove()
    assert ran["g2"]["exit"] == netns.NOT_STARTED and ran["g2"]["answer"] is None
    assert "no new session keyring could be joined" in ran["g2"]["not_started"]
    stopped = run.unanswered(ran, ["g2"])
    assert stopped.why == "no answer of g2: the sandbox did not start"
    assert "no new session keyring could be joined" in str(stopped)


def test_an_agent_that_ran_and_left_no_answer_is_not_said_to_have_failed_to_start():
    stopped = run.unanswered({"g1": {"exit": 1}, "g2": {"exit": netns.NOT_STARTED}}, ["g1", "g2"])
    assert str(stopped) == "no answer of g1, g2"
