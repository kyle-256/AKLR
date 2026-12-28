"""Nothing of a sandbox is left to the machine (reaper.py), with the real namespaces of the machine that runs the
tests, and a sandbox that cannot be set up says why in the run's record."""

import ctypes
import errno
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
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


def held_before(kind):
    """The keys of those a sandbox of this kind could count against: the job's user, and the agents' where that is
    another."""
    users = {os.getuid(), sandbox.NOBODY if kind == "agent" and os.getuid() == 0 else os.getuid()}
    return {user: keys(user) for user in users}


def until(holds, what, seconds=60):
    end = time.monotonic() + seconds
    while not (held := holds()):
        assert time.monotonic() < end, what
        time.sleep(0.05)
    return held


def no_more_keys(before):
    for user, held in before.items():
        if held is not None:  # the kernel takes a key back a moment after its last holder is gone
            until(lambda u=user, h=held: keys(u) <= h, f"kernel keys of user {user} were left behind", 30)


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
    before = held_before(kind)
    spy, saw, _ = spied(place, kind, seconds, limit)
    assert spy.wait(120) == 0
    assert json.loads(saw.read_text()) == {"code": code, "orphans": []}
    no_more_keys(before)


@pytest.mark.parametrize("kind", ["program", "agent"])
def test_a_job_killed_outright_leaves_no_process_of_its_sandbox(place, kind):
    before, mark = held_before(kind), f"600.{os.getpid()}{len(kind)}"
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
    no_more_keys(before)


def test_a_full_quota_of_keys_is_said_to_be_one():
    class Full:
        def syscall(self, *arguments):
            ctypes.set_errno(errno.EDQUOT)
            return -1

    with pytest.raises(OSError, match="as many kernel keys as it may"):
        netns.leave_keyrings(Full())


# argv: the scripts, a case, landlock.py, what may be read and what written
TOLD = """
import ctypes, sys
sys.path.insert(0, sys.argv[1])
from discover import netns
libc = ctypes.CDLL(None, use_errno=True)

def call(number, *given):
    return libc.syscall(ctypes.c_long(number), *(ctypes.c_long(a) if isinstance(a, int) else a for a in given))

case = sys.argv[2]
starters = call(250, 0, -3, 0)
joined = netns.leave_keyrings(libc)
if case == "a named one":
    joined = call(250, 1, b"aklr-test-named")
if case == "one with a key" and call(248, b"user", b"aklr-test-planted", b"x", 1, -3) < 0:
    sys.exit("no key could be planted")
told = {"another number": joined + 1, "the starter's": starters}.get(case, joined)
if case == "the one joined":  # the rest of main() needs the namespaces, which the agents' sandboxes here have
    netns.own_keyring(libc, told)
    sys.exit(print("ran"))
netns.main(sys.argv[3], "", "1", sys.argv[4], sys.argv[5], "echo", "ran", keyring=told)
"""


@pytest.mark.parametrize(
    "case, why",
    [
        ("the one joined", None),
        ("another number", "is not the one joined for this sandbox"),
        ("the starter's", "is not the one joined for this sandbox"),
        ("one with a key", "holds a key"),
        ("a named one", "is not an anonymous one"),
    ],
)
def test_a_sandbox_told_of_a_keyring_starts_with_that_one_alone(tmp_path, case, why):
    command = [sys.executable, "-I", "-c", TOLD, str(SCRIPTS), case, str(sandbox.LANDLOCK)]
    command += [":".join([*sandbox.SYSTEM, *sandbox.prefixes()]), str(tmp_path)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if why is None:
        assert (done.returncode, done.stdout) == (0, "ran\n"), done.stderr
    else:
        assert (done.returncode, done.stdout) == (netns.NOT_STARTED, ""), done.stderr
        assert netns.SAID in done.stderr and why in done.stderr


def before_the_change_of_user(joining):
    """netns.py's first step, with ``joining`` as what joins the keyring; it is to run ``echo ran``."""
    code = (
        "import errno, sys\n"
        f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
        "from discover import netns\n"
        f"{joining}\n"
        "netns.join_then_run(1, ['echo', 'ran'])\n"
    )
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("number, said", [(123, "--keyring=123 ran\n"), (None, "ran\n")])
def test_the_step_before_the_change_of_user_tells_the_number_it_joined(number, said):
    done = before_the_change_of_user(f"netns.leave_keyrings = lambda libc: {number}")
    assert (done.returncode, done.stdout) == (0, said), done.stderr


def test_no_exit_status_is_lost_however_short_the_command():
    """A command may have ended before the reaper asks: nothing but its own wait may collect it."""
    command = [
        sys.executable,
        "-I",
        str(SCRIPTS / "discover/reaper.py"),
        str(os.getpid()),
        "sh",
        "-c",
        "exit 3",
    ]
    with ThreadPoolExecutor(48) as pool:
        codes = list(pool.map(lambda _: subprocess.run(command).returncode, range(800)))
    assert {code: codes.count(code) for code in set(codes)} == {3: 800}


def test_the_step_before_the_change_of_user_says_why_it_stopped():
    done = before_the_change_of_user(
        "def full(libc):\n    raise OSError(errno.EDQUOT, 'no new session keyring could be joined')\n"
        "netns.leave_keyrings = full"
    )
    assert (done.returncode, done.stdout) == (netns.NOT_STARTED, ""), done.stderr
    assert done.stderr.startswith(netns.SAID) and "no new session keyring could be joined" in done.stderr


# argv: a user's id. Takes every kernel key that user may hold and keeps them until its input ends; says why no more.
TAKES = """
import ctypes, os, sys
user = int(sys.argv[1])
os.setgroups([])
os.setgid(user)
os.setuid(user)
libc = ctypes.CDLL(None, use_errno=True)
into_its_own, taken = ctypes.c_long(-2), 0
while libc.syscall(ctypes.c_long(248), b"user", b"aklr-test-%d" % taken, b"x", ctypes.c_long(1), into_its_own) > 0:
    taken += 1
print(ctypes.get_errno(), flush=True)
sys.stdin.read()
"""


@pytest.mark.skipif(os.getuid() != 0, reason="only a job that is root has another user for its agents")
def test_agents_start_where_their_user_holds_every_key_it_may(place, monkeypatch):
    held = {0: keys(0)}
    if held[0] is None:
        pytest.skip("the kernel's count of keys cannot be read")
    listed = {int(line.split(":")[0]) for line in Path("/proc/key-users").read_text().split("\n") if line}
    # a user nothing else runs as, so that the machine's "nobody" is left alone
    user = next(n for n in range(64000 + os.getpid() % 1000, 65500) if n not in listed)
    monkeypatch.setattr(sandbox, "NOBODY", user)
    stage, taker = sandbox.Stage(place), None
    os.chmod(place, 0o755)

    def one(name):
        directory = stage.add_agent(name)
        log, env = stage.root / f"{name}.log", sandbox.environment(stage, directory)
        code = sandbox.run(stage, directory, stage.root / "no.sock", ["true"], env, "", log, 60)
        return code, log.read_text()

    try:
        launcher = stage.tools / "netns.py"
        text, line = launcher.read_text(), "own_keyring(landlock.libc, keyring)\n"
        assert text.count(line) == 1
        # it also says which session keyring it has when the check has passed
        shows = "print('keyring', landlock.libc.syscall(*map(ctypes.c_long, (250, 0, -3, 0))), flush=True)\n"
        launcher.write_text(text.replace(line, f"{line}        {shows}"))
        code, out = one("first")
        if code:
            pytest.skip(f"no agent's sandbox on this machine: {out[-300:]}")
        until(lambda: keys(user) == 0, "the first sandbox's keys were left behind", 30)
        taker = subprocess.Popen(
            [sys.executable, "-I", "-c", TAKES, str(user)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        if (why := taker.stdout.readline().strip()) != str(errno.EDQUOT):
            pytest.skip(f"the keys of a user could not be used up: error {why}")
        full = keys(user)
        with ThreadPoolExecutor(8) as pool:
            ran = list(pool.map(one, [f"g{n}" for n in range(8)]))
        assert [code for code, _ in ran] == [0] * 8, ran
        joined = {int(out.split()[1]) for _, out in ran}
        starters = ctypes.CDLL(None).syscall(*map(ctypes.c_long, (250, 0, -3, 0)))
        assert len(joined) == 8 and starters not in joined and keys(user) == full
    finally:
        stage.remove()
        if taker:
            taker.stdin.close()
            taker.wait(30)
    until(lambda: keys(user) == 0, "the keys taken for the test were left behind", 30)
    no_more_keys(held)


# argv: a key's number
READS = """
import ctypes, sys
libc = ctypes.CDLL(None, use_errno=True)
held = ctypes.create_string_buffer(64)
read = (ctypes.c_long(11), ctypes.c_long(int(sys.argv[1])), held, ctypes.c_long(64))
got = libc.syscall(ctypes.c_long(250), *read)
print("read", got, held.value.decode() if got > 0 else ctypes.get_errno(), flush=True)
"""
# argv: the scripts, "program" or "agent", which calls the machine refuses, a directory for the stage, READS.
# It holds a key in a session keyring of its own, then refuses those calls to itself and to all it starts, as a
# container's seccomp profile does.
MACHINE = """
import ctypes, struct, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from discover import netns, sandbox
kind, refused, at, reads = sys.argv[2:]
libc = ctypes.CDLL(None, use_errno=True)
netns.leave_keyrings(libc)
added = (b"user", b"aklr-test-starters", b"canary", ctypes.c_long(6), ctypes.c_long(-3))
key = libc.syscall(ctypes.c_long(248), *added)
command = [sys.executable, "-I", "-c", reads, str(key)]
print("outside", subprocess.run(command, capture_output=True, text=True, timeout=60).stdout, end="")
number, every = (netns.LOAD, netns.NUMBER), [(netns.EQUAL, n, "deny", None) for n in netns.KEYRINGS]
joining = [
    (netns.EQUAL, netns.KEYRINGS[2], None, "allow"),
    (netns.LOAD, netns.FIRST),
    (netns.EQUAL, netns.JOIN_SESSION_KEYRING, "deny", None),
]
ends = ["allow", (netns.RETURN, netns.ALLOW), "deny", (netns.RETURN, netns.ERRNO | 1)]
code = netns.assembled([number, *(every if refused == "every call" else joining), *ends])
held = ctypes.create_string_buffer(code)
program = ctypes.create_string_buffer(struct.pack("HxxxxxxP", len(code) // 8, ctypes.addressof(held)))
if libc.prctl(38, ctypes.c_ulong(1), 0, 0, 0) or libc.prctl(22, ctypes.c_ulong(2), program, 0, 0):
    sys.exit("no filter could be set")
if kind == "program":
    done = sandbox.apart(lambda made: command, [], Path(at) / "out", 60)
    print("inside", done.returncode, done.stdout + done.stderr)
else:
    stage = sandbox.Stage(at)
    try:
        directory = stage.add_agent("g1")
        log, env = stage.root / "log", sandbox.environment(stage, directory)
        ended = sandbox.run(stage, directory, stage.root / "no.sock", command, env, "", log, 60)
        print("inside", ended, log.read_text())
    finally:
        stage.remove()
"""


@pytest.mark.skipif(platform.machine() != "x86_64", reason="the filter knows the system calls of x86_64 only")
@pytest.mark.parametrize("kind", ["program", "agent"])
@pytest.mark.parametrize("refused", ["every call", "joining alone"])
def test_where_no_keyring_can_be_joined_the_starters_is_not_readable_either(place, kind, refused):
    command = [sys.executable, "-B", "-c", MACHINE, str(SCRIPTS), kind, refused, str(place), READS]
    done = subprocess.run(command, capture_output=True, text=True, timeout=120)
    outside, _, inside = done.stdout.partition("\ninside ")
    assert outside == "outside read 6 canary", done.stdout + done.stderr
    if refused == "every call":  # nothing to join, and nothing to read: the sandbox starts
        assert inside.split("\n")[:2] == ["0 read -1 1", ""], done.stdout + done.stderr
    else:  # the starter's could be read: it does not
        assert inside.startswith(f"{netns.NOT_STARTED} {netns.SAID}"), done.stdout + done.stderr
        assert "can still be read" in inside and "canary" not in inside


def test_an_agent_whose_sandbox_did_not_start_says_why(tmp_path):
    stage = sandbox.Stage()
    try:
        launcher = stage.tools / "netns.py"
        text = launcher.read_text()
        assert text.count("own_keyring(landlock.libc, keyring)\n") == 1
        fails = "raise OSError(errno.EDQUOT, 'no new session keyring could be joined')\n"
        launcher.write_text(text.replace("own_keyring(landlock.libc, keyring)\n", fails))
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
