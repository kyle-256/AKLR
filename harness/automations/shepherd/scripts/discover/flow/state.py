"""The records of a run: what each stage did, on what, and with which programs.

    <run>/flow.json                      what the run was started on, what it has used, what was done to it since
    <run>/NN-<stage>/attempt-K/stage.json    one attempt of a stage, beside the files it wrote

An attempt's directory is never written again once its record says how it ended.
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

from discover import provider, repository

RUN_SCHEMA = "discover-flow/1"
STAGE_SCHEMA = "discover-flow-stage/1"
HERE = Path(__file__).resolve()
LEFT_OUT = ("__pycache__", ".pytest_cache", "tests")
ATTEMPT = re.compile(r"attempt-(\d+)\Z")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest_value(value):
    return digest_bytes(json.dumps(value, sort_keys=True).encode())


def _file_digest(path):
    held = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(1 << 20):
            held.update(block)
    return held.hexdigest()


def digest(path, left_out=()):
    """The digest of a file, or of every file below a directory with its name. A link counts as what it points at by
    name and is never followed. None where there is nothing."""
    path = Path(path)
    if path.is_symlink():
        return digest_bytes(b"link:" + os.fsencode(os.readlink(path)))
    if path.is_file():
        return _file_digest(path)
    if not path.is_dir():
        return None
    held = hashlib.sha256()
    for directory, below, files in os.walk(path):
        below[:] = sorted(name for name in below if name not in left_out)
        links = [name for name in below if os.path.islink(os.path.join(directory, name))]
        for name in sorted([*files, *links]):
            found = Path(directory, name)
            relative = os.fsencode(found.relative_to(path).as_posix())
            held.update(relative + b"\0" + str(digest(found)).encode() + b"\n")
    return held.hexdigest()


def programs_digest():
    """Of what a stage runs of this repository: a change there is a change of programs, not of what the run was started
    on."""
    programs = (HERE.parents[1], repository.root() / "benchmarks")
    return digest_value([digest(directory, LEFT_OUT) for directory in programs])


def write_json(path, said):
    provider.put(path, json.dumps(said, indent=1) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


class Records:
    def __init__(self, out):
        self.out = Path(out).resolve()

    @property
    def run_file(self):
        return self.out / "flow.json"

    def run(self):
        return read_json(self.run_file)

    def save_run(self, said):
        write_json(self.run_file, said)

    def stage_directory(self, index, stage):
        return self.out / f"{index:02d}-{stage.name}"

    def attempts(self, index, stage):
        """The numbers of the attempts that left a record, in order."""
        directory = self.stage_directory(index, stage)
        found = []
        for path in directory.glob("attempt-*"):
            if (match := ATTEMPT.match(path.name)) and (path / "stage.json").is_file():
                found.append(int(match.group(1)))
        return sorted(found)

    def latest(self, index, stage):
        """``(record, directory)`` of the newest attempt, or ``(None, None)``."""
        numbers = self.attempts(index, stage)
        if not numbers:
            return None, None
        directory = self.stage_directory(index, stage) / f"attempt-{numbers[-1]}"
        return read_json(directory / "stage.json"), directory

    def open_attempt(self, index, stage):
        base = self.stage_directory(index, stage)
        base.mkdir(parents=True, exist_ok=True)
        taken = [int(m.group(1)) for path in base.glob("attempt-*") if (m := ATTEMPT.match(path.name))]
        number = max(taken, default=0) + 1
        directory = base / f"attempt-{number}"
        directory.mkdir()
        return number, directory
