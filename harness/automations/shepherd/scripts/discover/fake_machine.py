"""A stand-in for a machine (provider.py): the job is a process group on this host. For rehearsing the flow and the ways
it fails. It isolates nothing.

``mode`` picks what goes wrong: "no-start" no machine is made, "never-ready" it never comes up, "hangs" the job does not
end, "fails" the job fails, "stop-fails" the stop call fails and the machine outlives its own deadline too,
"not-verified" it cannot be seen to be gone.
"""

import os
import signal
import subprocess
import sys
from pathlib import Path

from discover import grant, run
from discover.provider import MachineError

MODES = ("ok", "no-start", "never-ready", "hangs", "fails", "stop-fails", "not-verified")
# Runs the job, ends it at the machine's own deadline and leaves how it ended beside its log.
WRAPPER = """
import subprocess, sys
from pathlib import Path
try:
    said = str(subprocess.run(sys.argv[3:], timeout=float(sys.argv[2])).returncode)
except subprocess.TimeoutExpired:
    said = "the machine's deadline passed"
except OSError as error:
    said = type(error).__name__
Path(sys.argv[1]).write_text(said)
"""
IDLE = [sys.executable, "-c", "import time; time.sleep(86400)"]
# How long a machine that cannot be stopped runs past its deadline: bounded, as this host is shared.
LINGERS = 60


def born(pid):
    """When the process ``pid`` started, or None where there is none that still runs: a number alone names no process."""
    try:
        said = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return None if said[0] == "Z" else said[19]


class Provider:
    admits = True

    def __init__(
        self, state, mode="ok", name_prefix=None
    ):  # it names no machine: the prefix is the grant's to hold
        if mode not in MODES:
            raise ValueError(f"the stand-in machine has no mode {mode!r}")
        self.state, self.mode, self.processes = Path(state), mode, {}

    def start(self, job):
        if job.get("grant"):
            try:
                grant.admit(job)
            except grant.Refused as error:
                raise MachineError(str(error)) from error
        if self.mode == "no-start":
            raise MachineError("No machine could be started.")
        self.state.mkdir(parents=True, exist_ok=True)
        ended = self.state / "ended"
        ended.unlink(missing_ok=True)
        command = job["command"]
        if self.mode in ("never-ready", "hangs", "stop-fails"):
            command = IDLE
        if self.mode == "fails":
            command = [sys.executable, "-c", "raise SystemExit(1)"]
        left = max(1.0, job["run_s"])
        if self.mode == "stop-fails":
            left += LINGERS
        if self.mode == "hangs":
            left += 30  # the caller's limit is what is to end it, however late the caller looks
        wrapped = [sys.executable, "-c", WRAPPER, str(ended), str(left), *command]
        with (self.state / "log").open("ab") as log:
            env = run.quiet_environment()
            process = subprocess.Popen(wrapped, stdout=log, stderr=log, env=env, start_new_session=True)
        self.processes[process.pid] = process
        return {
            "id": f"fake-{process.pid}",
            "pid": process.pid,
            "born": born(process.pid),
            "ended": str(ended),
        }

    def _alive(self, handle):
        if process := self.processes.get(handle["pid"]):
            process.poll()
        return handle["born"] is not None and born(handle["pid"]) == handle["born"]

    def status(self, handle):
        if self.mode == "never-ready":
            return {"state": "starting"}
        if self._alive(handle):  # asked once: it may end between two questions
            return {"state": "running"}
        ended = Path(handle["ended"])
        if not ended.is_file():
            return {"state": "failed", "why": "no result"}
        said = ended.read_text()
        return {"state": "succeeded"} if said == "0" else {"state": "failed", "why": said}

    def stop(self, handle):
        if self.mode == "stop-fails":
            raise MachineError("the stop call failed")
        if self._alive(handle):
            os.killpg(handle["pid"], signal.SIGKILL)  # the group this provider started, and no other
            if process := self.processes.get(handle["pid"]):
                process.wait(timeout=30)

    def gone(self, handle):
        return self.mode != "not-verified" and not self._alive(handle)
