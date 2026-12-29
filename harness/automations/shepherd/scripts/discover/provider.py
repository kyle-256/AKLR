"""A machine for one sampling job, and how it is given back.

This repository holds the interface and a stand-in (fake_machine.py). A provider of real machines is a Python file the
runner's owner names in the runner's configuration, never anything a request names. Its ``provider(settings)`` returns an
object with:

    admits                  True where start() holds a job that carries job["grant"] to its authorization: it calls
                            discover.grant.admit right before it asks for the machine. Such a job is given to no other.
    start(job) -> handle    run job["command"] on a machine of its own, writing below job["out"]. The provider ends that
                            machine by itself once it has run the job for job["run_s"] whole seconds, whether or not
                            anyone asks; time spent waiting for a machine is not of those. It returns as soon as a machine
                            may exist, and raises only where none was made. The handle is JSON and holds enough for the
                            three calls below, from any process.
    status(handle) -> {"state": "starting" | "running" | "succeeded" | "failed", "why": str}
                            "starting" until a machine runs the job. "failed" of a job that no machine ever ran says
                            "ran": False. "starting" with "none_to_come": why says that no machine is to be expected for
                            the job, though one was asked for, as where the cluster gave up on making one.
    stop(handle)            end the job and give the machine back; doing it twice is not an error
    gone(handle) -> bool    True only after looking and finding no such machine

Credentials reach a provider through the environment alone: the handle is written to machine.json.
"""

import importlib.util
import json
import math
import os
import signal
import tempfile
import time
from pathlib import Path

# How often a machine that was told to stop is looked for, and how long between the looks.
LOOKS, BETWEEN = 5, 2.0


class MachineError(Exception):
    """A machine that could not be had, or whose job did not finish. The message may be said outside the runner: it
    holds nothing of the machine."""


class Interrupted(BaseException):
    """The process was told to end while it held a machine."""


def load(name, settings):
    """The provider ``name``: "fake", or the path of a file with ``provider(settings)``."""
    if name == "fake":
        from discover import fake_machine

        return fake_machine.Provider(**settings)
    path = Path(name).resolve()
    spec = importlib.util.spec_from_file_location("discover_provider", path)
    if not spec or not path.is_file():
        raise MachineError("the runner's configuration names no provider of machines that can be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.provider(settings)


def remove(path):
    """Leave nothing at ``path``. The machine that samples writes where this is called: a link there is removed and never
    followed, and a directory is moved aside, as a tree it made can be deeper than a removal by recursion goes."""
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        os.rename(path, tempfile.mkdtemp(prefix=f".{path.name}.was-", dir=path.parent))  # onto an empty one
    else:
        path.unlink(missing_ok=True)


def put(path, data):
    """``data``, bytes or text, as the whole of the file ``path``. The machine that samples writes in the directory of a
    run too: what stands at ``path`` is replaced and never written through."""
    path = Path(path)
    descriptor, part = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as held:
            os.fchmod(held.fileno(), 0o644)
            held.write(data.encode(errors="replace") if isinstance(data, str) else data)
        if path.is_dir() and not path.is_symlink():
            remove(path)
        os.replace(part, path)
    except BaseException:
        Path(part).unlink(missing_ok=True)
        raise


def keep(path, record):
    put(path, json.dumps(record, indent=1))


def held_s(path):
    """The seconds a machine was held for the record run_on wrote at ``path``. None where no machine was had for it: there
    is no record, as start() was not reached; start() raised; or the job was never seen to run and its request is checked
    to be gone. math.inf where that cannot be told: a start that was interrupted, or a machine not checked to be gone."""
    try:
        record = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None
    if record.get("state") == "not made":
        return None
    since, gone = record.get("running_since"), record.get("gone_verified")
    if since is None:
        return None if record.get("handle") is not None and gone else math.inf
    return gone - since if gone else math.inf


def never_ran(path):
    """Whether run_on's record at ``path`` shows a machine that was made, never ran the job and is seen to be gone: the
    one case in which another is asked for by itself."""
    try:
        record = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    made = record.get("handle") is not None and record.get("state") != "not made"
    return made and record.get("running_since") is None and bool(record.get("gone_verified"))


def settled(job, path):
    """Closes what was admitted for ``job``, by the record at ``path``. A machine that ran and is not seen to have ended
    well has failed; one of which it cannot be told whether it ran stays open, which admits nothing more."""
    said = job.get("grant") or {}
    if not said.get("entry"):
        return
    from discover import grant

    record = json.loads(Path(path).read_text())
    if record.get("state") == "not made":
        end, held = "not_made", None
    elif record.get("running_since") is not None:
        end, held = "succeeded" if record.get("state") == "succeeded" else "failed", held_s(path)
    elif never_ran(path):
        end, held = "never_ran", None
    else:
        return
    try:
        grant.settle(said["path"], said["entry"], end, None if held == math.inf else held)
    except grant.Refused as error:  # it stays open, which admits nothing more
        keep(path, record | {"not_settled": str(error)[:300]})


def release(provider, record, path, between=BETWEEN):
    """Stop the machine of ``record`` and look for it. Nothing that goes wrong here is raised: it is written down, and
    record["gone_verified"] stays None where the machine was not seen to be gone."""
    handle = record.get("handle")
    if handle is None:
        return
    held = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        for look in range(LOOKS):
            try:
                provider.stop(handle)
                record["stopped"] = record.get("stopped") or time.time()
            except Exception as error:
                record["stop_error"] = f"{type(error).__name__}: {error}"[:300]
            try:
                if provider.gone(handle) is True:
                    record["gone_verified"] = time.time()
                    return
            except Exception as error:
                record["look_error"] = f"{type(error).__name__}: {error}"[:300]
            if look < LOOKS - 1:
                time.sleep(between)
    finally:
        keep(path, record)
        for number, handler in held.items():
            signal.signal(number, handler)


def said_of(record):
    """The sentence on what became of the machine, for whoever reads the reply."""
    machine = "stand-in machine" if record.get("stand_in") else "machine"
    if record.get("handle") is None:
        if record.get("state") == "not made":
            return f"No {machine} was made."
        return f"Whether a {machine} was made is not known: the owner of the runner has to look."
    if record.get("gone_verified"):
        return f"The {machine} was stopped and checked to be gone."
    return f"The deletion of the {machine} was not verified: the owner of the runner has to look."


def run_on(provider, job, record, path, queue_s, poll=1.0, between=BETWEEN):
    """Run ``job`` on one machine and give the machine back, however this ends. It may wait ``queue_s`` for a machine to
    run it, and then run for job["run_s"]. ``record``, written to ``path`` as it changes, says what became of both. Raises
    MachineError where the job did not succeed."""

    def interrupt(number, frame):
        raise Interrupted(number)

    before = {s: signal.signal(s, interrupt) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        record |= {"run_s": job["run_s"], "handle": None, "state": "asked", "gone_verified": None}
        keep(path, record)
        if job.get("grant") and not getattr(provider, "admits", False):
            record["state"] = "not made"
            keep(path, record)
            raise MachineError("The runner's provider of machines does not hold a job to an authorization.")
        began = time.time()
        try:
            record["handle"] = provider.start(job)
        except (
            Exception
        ):  # by the interface start() raises only where no machine was made; an interrupt says nothing
            record["state"] = "not made"
            keep(path, record)
            settled(job, path)
            raise
        record |= {"state": "started", "started": began}
        keep(path, record)
        while True:
            said = provider.status(record["handle"])
            ran = said.get("state") in ("running", "succeeded", "failed") and said.get("ran") is not False
            first = ran and "running_since" not in record
            if first:
                record["running_since"] = time.time()
            if said.get("state") != record["state"] or first:
                record["state"] = said.get("state")
                keep(path, record)  # a run that is killed leaves what was last seen
            if record["state"] == "succeeded":
                return
            if record["state"] == "failed":
                record["why"] = str(said.get("why"))[:300]
                raise MachineError("Sampling failed on the machine; its log is on the runner.")
            if "running_since" not in record:
                if record["state"] == "starting" and said.get("none_to_come"):
                    record["why"] = str(said["none_to_come"])[:300]
                    raise MachineError("No machine is to be had for the job.")
                if time.time() > began + queue_s:
                    raise MachineError("The machine did not come up in time.")
            elif time.time() > record["running_since"] + job["run_s"]:
                raise MachineError("Sampling passed its time limit.")
            time.sleep(poll)
    finally:
        release(provider, record, path, between)
        if record.get("handle") is not None:
            settled(job, path)
        for number, handler in before.items():
            signal.signal(number, handler)
