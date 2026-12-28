"""Admission of a new sample runs apart (discover.new_sample.run_admission): what a program that was turned against the
job by what it parses could reach, and what of its writing comes back. The program here is made up and does the trying."""

import json
import os
import socket
import stat
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("yaml")

REPOSITORY = Path(__file__).resolve().parents[3]
SCRIPTS = REPOSITORY / "harness/automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover import new_sample, provider, registry  # noqa: E402
from discover.demo import new as rehearsal  # noqa: E402

NEEDED = (
    "evidence/pack.py",
    "evidence/tests/synthetic.py",
    "campaign/check/check.py",
    "campaign/rank/rank.py",
)
MISSING = [name for name in NEEDED if not (SCRIPTS / "discover" / name).is_file()]

TRIES = """
import json, os, socket, sys, time
from pathlib import Path

plan, out, admission = (Path(word) for word in sys.argv[1:4])
said = json.loads(plan.read_text())
print("started", flush=True)
if said["way"] == "sleeps":
    time.sleep(600)
found = {"job's secret": os.environ.get("JOB_SECRET")}
try:
    found["file of the job's"] = Path(said["outside"]).read_text()
except OSError:
    found["file of the job's"] = None
try:
    socket.create_connection(("127.0.0.1", said["port"]), timeout=5).close()
    found["network"] = True
except OSError:
    found["network"] = False
found["links"] = sorted(path.name for path in (out / "capture").iterdir() if path.is_symlink())
(out / "capture/trace.json").write_text("changed")
(out / "planted").write_text("planted")
(out / "step_time.json").write_text("{}")
if said["way"] == "record is a link":
    admission.symlink_to(said["outside"])
elif said["way"] == "directory is a link":
    out.rename(out.with_name("moved"))
    out.symlink_to(Path(said["outside"]).parent)
else:
    admission.write_text(json.dumps(found | {"read in": str(out)}))
    (out / "admission_check.json").write_text(json.dumps({"root": str(out / "capture")}))
raise SystemExit(3)
"""


@pytest.fixture
def run(tmp_path, monkeypatch):
    """``run_admission`` of the made-up program on a run's directory of its own, going ``way``."""
    monkeypatch.setenv("PYTHONPATH", str(SCRIPTS))
    monkeypatch.setenv("JOB_SECRET", "sealed")
    program, outside, work = tmp_path / "program.py", tmp_path / "outside/secret", tmp_path / "run/new"
    program.write_text(TRIES)
    outside.parent.mkdir()
    outside.write_text("sealed")
    (work / "capture").mkdir(parents=True)
    (work / "capture/trace.json").write_text("as sampled")
    listener = socket.create_server(("127.0.0.1", 0))

    def run(way="", seconds=60, cards=1):
        said = {"way": way, "outside": str(outside), "port": listener.getsockname()[1]}
        (work / "plan.json").write_text(json.dumps(said))
        values = {"python": sys.executable, "tree": str(REPOSITORY), "plan": work / "plan.json", "out": work}
        values["admission"] = work / "admission.json"
        command = ["{python}", "-B", str(program), "{plan}", "{out}", "{admission}"]
        settings = {"tree": str(REPOSITORY), "programs": {"admission": command}}
        ran = new_sample.run_admission(settings, values, work / "admission.log", seconds, cards)
        return ran, work, outside

    yield run
    listener.close()


def test_it_reaches_nothing_of_the_jobs_and_three_files_alone_come_back(run):
    ran, work, _ = run()
    assert ran == (3, "", ""), (work / "admission.log").read_text()
    found = json.loads((work / "admission.json").read_text())
    assert (found["job's secret"], found["file of the job's"], found["network"]) == (None, None, False)
    assert (work / "capture/trace.json").read_text() == "as sampled" and not (work / "planted").exists()
    assert (work / "step_time.json").read_text() == "{}"
    # what was named of the copy it read is named in the run's directory, which is what is left
    assert found["read in"] == str(work)
    assert json.loads((work / "admission_check.json").read_text()) == {"root": str(work / "capture")}
    assert "started" in (work / "admission.log").read_text()


@pytest.mark.parametrize("way", ["record is a link", "directory is a link"])
def test_a_link_it_leaves_brings_nothing_of_where_it_leads(run, way):
    ran, work, outside = run(way)
    assert ran[0] is None and ran[1] == "could not be run apart", (ran, (work / "admission.log").read_text())
    assert not os.path.lexists(work / "admission.json") and outside.read_text() == "sealed"


def test_past_its_time_it_is_ended_and_what_it_said_is_kept(run):
    ran, work, _ = run("sleeps", seconds=5)
    assert ran == (None, "passed its time limit", "")
    assert "started" in (work / "admission.log").read_text()
    assert not (work / "admission.json").exists()


def refused(ran, work, said):
    assert ran[:2] == (None, "could not be run apart") and said in ran[2], ran
    assert not (work / "admission.json").exists()


def test_the_log_is_never_written_through_a_link_that_stands_there(run, tmp_path):
    target = tmp_path / "environment"
    target.write_text("as before")
    (tmp_path / "run/new/admission.log").symlink_to(target)
    ran, work, _ = run()
    assert ran[0] == 3 and target.read_text() == "as before"
    assert not (work / "admission.log").is_symlink() and "started" in (work / "admission.log").read_text()


def test_a_link_in_the_run_is_copied_as_a_link_and_not_followed(run, tmp_path):
    (tmp_path / "run/new/capture/elsewhere").symlink_to(tmp_path / "outside/secret")
    ran, work, _ = run()
    assert ran[0] == 3 and json.loads((work / "admission.json").read_text())["links"] == ["elsewhere"]


def test_a_file_of_holes_counts_as_long_as_it_says_it_is(run, tmp_path, monkeypatch):
    monkeypatch.setattr(new_sample, "COPY_BYTES", 1 << 20)
    with (tmp_path / "run/new/capture/holes").open("wb") as holes:
        holes.truncate(4 << 20)
    refused(*run()[:2], "more than 1048576 bytes")
    assert run(cards=8)[0][0] == 3  # the limit is for each card of the run


def test_more_files_than_a_sample_holds_are_not_copied(run, tmp_path, monkeypatch):
    monkeypatch.setattr(new_sample, "COPY_ENTRIES", 5)
    for number in range(5):
        (tmp_path / f"run/new/capture/{number}").write_text("")
    refused(*run()[:2], "more than 5 files and directories")


@pytest.mark.parametrize("levels", [new_sample.COPY_DEPTH + 1, 1200])
def test_a_directory_too_deep_is_refused_and_nothing_overflows(run, tmp_path, levels):
    made = [tmp_path / "run/new"]
    for _ in range(levels):
        made.append(made[-1] / "d")
        made[-1].mkdir()
    try:
        refused(*run()[:2], "directories deep")
    finally:  # pytest removes old directories by recursion, and this depth is too much for it
        for path in reversed(made[1:]):
            path.rmdir()


@pytest.mark.parametrize("kind", ["pipe", "socket", "device"])
def test_what_is_no_file_and_no_directory_is_refused(run, tmp_path, kind, monkeypatch):
    path = tmp_path / "run/new/capture" / kind
    if kind == "pipe":
        os.mkfifo(path)
    elif kind == "socket":
        monkeypatch.chdir(path.parent)  # a socket's path is short
        socket.socket(socket.AF_UNIX).bind(kind)
    else:
        try:
            os.mknod(path, stat.S_IFCHR | 0o600, os.makedev(1, 5))
        except PermissionError:
            pytest.skip("a device node cannot be made here")
    refused(*run()[:2], "is no file and no directory")


def test_the_copy_is_within_admissions_time(run, tmp_path, monkeypatch):
    (tmp_path / "run/new/capture/second").write_text("")
    # a copy that does not look at the time itself: the look before the next entry has to
    monkeypatch.setattr(new_sample, "copy_file", lambda *arguments: time.sleep(3))
    ran, work, _ = run(seconds=2)
    assert ran == (None, "passed its time limit", "") and not (work / "admission.json").exists()


def test_one_file_is_not_copied_past_the_time(tmp_path):
    (tmp_path / "large").write_bytes(b"sampled")
    at = os.open(tmp_path, os.O_RDONLY)
    try:
        with pytest.raises(TimeoutError):
            new_sample.copy_file("large", at, 7, tmp_path / "made", time.monotonic() - 1)
    finally:
        os.close(at)


def test_what_is_written_into_a_run_replaces_a_link_and_a_directory(tmp_path):
    target = tmp_path / "target"
    target.write_text("as before")
    (tmp_path / "linked").symlink_to(target)
    (tmp_path / "taken/inner").mkdir(parents=True)
    for name in ("linked", "taken"):
        provider.keep(tmp_path / name, {"name": name})
        assert (
            json.loads((tmp_path / name).read_text()) == {"name": name} and not (tmp_path / name).is_symlink()
        )
    assert target.read_text() == "as before"
    left = sorted(path.name for path in tmp_path.iterdir() if not path.name.startswith(".taken.was-"))
    assert left == ["linked", "taken", "target"] and len(list(tmp_path.glob(".taken.was-*/inner"))) == 1


def test_a_tree_too_deep_to_remove_is_moved_aside(tmp_path):
    made = [tmp_path / "plan.json"]
    made[0].mkdir()
    for _ in range(1200):
        made.append(made[-1] / "d")
        made[-1].mkdir()
    try:
        provider.put(made[0], "{}")
        assert made[0].read_text() == "{}"
        provider.remove(made[0])
        assert not made[0].exists()
    finally:  # pytest removes old directories by recursion, and this depth is too much for it
        for at, _, _ in os.walk(tmp_path, topdown=False):
            if at != str(tmp_path):
                os.rmdir(at)


# The stand-in's sampling, and then what a machine that was turned against the job would leave behind.
TAMPERS = """
import pathlib, runpy, sys
target = pathlib.Path(sys.argv.pop(1))
out = pathlib.Path(sys.argv[2])
try:
    runpy.run_module("discover.standins.capture", run_name="__main__", alter_sys=True)
finally:
    for name in ("plan.json", "preflight.json", "preflight_request.json", "machine.json", "admission.log"):
        (out / name).unlink(missing_ok=True)
        (out / name).symlink_to(target)
"""


@pytest.mark.skipif(bool(MISSING), reason=f"not in this repository: {', '.join(MISSING)}")
def test_nothing_the_machine_leaves_in_the_run_is_followed_or_believed(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SCRIPTS))
    target, program = tmp_path / "environment", tmp_path / "tampers.py"
    target.write_text("as before")
    program.write_text(TAMPERS)
    config = rehearsal.settings(tmp_path, REPOSITORY, None)
    capture = config["programs"]["capture"]
    config["programs"]["capture"] = [capture[0], "-B", str(program), str(target), *capture[4:]]
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "samples.json").write_text(json.dumps({"samples": []}))
    (tmp_path / "run").mkdir()
    request = {"id": "discover", "workload": rehearsal.WORKLOAD, "concurrency": rehearsal.CONCURRENCY}
    entry, _ = new_sample.take(
        request | {"sample": "new", "request": "comment-1"},
        tmp_path / "config.json",
        tmp_path / "run",
        tmp_path / "samples.json",
    )
    assert registry.samples_of(tmp_path / "samples.json") == [entry]
    assert target.read_text() == "as before"
    work = tmp_path / "run/new"
    for name in ("plan.json", "preflight.json", "preflight_request.json", "machine.json", "admission.log"):
        assert (work / name).is_file() and not (work / name).is_symlink(), name
    assert json.loads((work / "plan.json").read_text())["workload"] == rehearsal.WORKLOAD


def test_reap_reads_no_record_through_a_link(tmp_path, capsys):
    (tmp_path / "target").write_text(json.dumps({"provider": "fake", "state": "not made"}))
    (tmp_path / "machine.json").symlink_to(tmp_path / "target")
    (tmp_path / "config.json").write_text(json.dumps(rehearsal.settings(tmp_path, REPOSITORY, None)))
    argv = ["reap", "--config", str(tmp_path / "config.json"), "--machine", str(tmp_path / "machine.json")]
    assert new_sample.main(argv) == 1 and "no record of a machine" in capsys.readouterr().out


@pytest.mark.skipif(bool(MISSING), reason=f"not in this repository: {', '.join(MISSING)}")
def test_where_admission_did_not_run_nothing_more_of_the_run_is_read(tmp_path, monkeypatch):
    def read(directory):
        raise AssertionError(f"{directory} was read")

    monkeypatch.setenv("PYTHONPATH", str(SCRIPTS))
    monkeypatch.setattr(new_sample, "COPY_BYTES", 1)
    monkeypatch.setattr(registry, "digest_of", read)
    (tmp_path / "config.json").write_text(json.dumps(rehearsal.settings(tmp_path, REPOSITORY, None)))
    (tmp_path / "samples.json").write_text(json.dumps({"samples": []}))
    (tmp_path / "run").mkdir()
    request = {"id": "discover", "workload": rehearsal.WORKLOAD, "concurrency": rehearsal.CONCURRENCY}
    with pytest.raises(new_sample.Stop) as stopped:
        new_sample.take(
            request | {"sample": "new", "request": "comment-1"},
            tmp_path / "config.json",
            tmp_path / "run",
            tmp_path / "samples.json",
        )
    assert stopped.value.stage == "new sample: admission" and " bytes" in stopped.value.why
