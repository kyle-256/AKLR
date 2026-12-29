"""Stands in for the programs and the machines of a rehearsed flow (discover/flow/rehearse.py), with what fault.json of
its set-up says to break.

    python3 -m discover.standins.flow <set-up directory> preflight|capture|admission|card <arguments of that program>

As a provider of machines (provider.py) it is fake_machine's, which isolates nothing.
"""

import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover import fake_machine  # noqa: E402
from discover.flow.rehearse import fault_of  # noqa: E402
from discover.standins import admission, capture, preflight  # noqa: E402

THROUGHPUT, TTFT, TPOT = 1000.0, 500.0, 20.0
FAILS = "capture/rehearsal_fails_admission"  # in a sample that is not to pass admission


def point(conc, scale):
    raw = {
        "total_token_throughput": THROUGHPUT * scale,
        "p90_ttft_ms": TTFT / scale,
        "p90_tpot_ms": TPOT / scale,
    }
    return {"conc": conc, "raw": raw, "error": None}


def repetitions(conc, scales, repeats=2):
    """A B B A: each version's ``repeats`` repetitions, at ``scales`` times the stand-in speed."""
    pairs = [("A", "B") if i % 2 == 0 else ("B", "A") for i in range(repeats)]
    order = [(v, i) for i, pair in enumerate(pairs) for v in pair if v in scales]
    return [{"version": v, "error": None, "points": [point(conc, scales[v][i % 2])]} for v, i in order]


def write(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(said, indent=1) + "\n")


def sample(fault, argv):
    if fault.get("sample") == "machine":
        print("the stand-in machine fails", file=sys.stderr)
        return 3
    code = capture.main(argv)
    plan, out = json.loads(Path(argv[0]).read_text()), Path(argv[1])
    # two samplings are never the same files, and a kept sample is named by them
    (out / "capture/rehearsal_taken.txt").write_text(f"{time.time_ns()}\n")
    if fault.get("sample") == "admission":
        (out / FAILS).write_text("disturbance_gate\n")
    scales = {"A": (1.0, 1.2 if fault.get("baseline") == "noisy" else 1.004)}
    said = {"outcome": "measured", "stand_in": True, "repetitions": repetitions(plan["concurrency"], scales)}
    write(out / "baseline/results.json", said)
    return code


def admit(argv):
    """The stand-in of admission. It runs confined and reads only the run, so that a sample is to fail it stands in the
    sample itself."""
    marker = Path(argv[1]) / FAILS
    return admission.main(argv + (["--fail", marker.read_text().strip()] if marker.is_file() else []))


def compared(conc, patches, scale, repeats):
    said = {"outcome": "measured", "error": None, "stand_in": True, "candidate": {"patches": patches}}
    scales = {"A": (1.0, 1.004), "B": (scale, scale * 1.004)}
    return said | {"repetitions": repetitions(conc, scales, repeats)}


def card(fault, argv):
    """A candidate with an odd number gains 8 %, one with an even number less than the spread of its repetitions: what
    one gains does not depend on which others came along."""
    job, out, sent = json.loads(Path(argv[0]).read_text()), Path(argv[1]), Path(argv[0]).parent
    named = [
        *job["sample"].values(),
        *(path for files in job["candidates"].values() for path in files.values()),
    ]
    if missing := [path for path in named if Path(path).is_absolute() or not (sent / path).exists()]:
        print(f"the job directory does not hold {missing}", file=sys.stderr)
        return 2
    checks = {"stand_in": "no server is started"}
    passed = fault.get("card") != "isolation"
    write(out / "isolation_check.json", {"passed": passed, "checks": checks, "stand_in": True})
    conc, repeats, gained = job["concurrency"], job["goal"]["repeats"], []
    for index, (item, files) in enumerate(sorted(job["candidates"].items())):
        digest = hashlib.sha256((sent / files["patch"]).read_bytes()).hexdigest()
        broken = fault.get("card") if index == 0 else None
        vram = {"fits": broken != "memory", "steady_gb": 100.0, "peak_gb": 104.0}
        vram |= {"kv_left_gb": 10.0 if broken == "memory" else 60.0, "kv_needed_gb": 40.0}
        record = {"patch_sha256": digest, "stand_in": True, "vram": vram}
        record["hit"] = {"served": True, "evidence": "stand-in"}
        record["precision"] = {"above_native": broken == "precision"}
        write(out / f"card/{item}.json", record)
        number = int(re.sub(r"\D", "", item.rsplit("-", 1)[-1]) or 0)
        scale = 1.08 if number % 2 and fault.get("compare") != "noise" else 1.001
        write(out / f"compare/{item}.json", compared(conc, [digest], scale, repeats))
        if scale > 1.01:
            gained.append(digest)
    if len(gained) > 1:
        write(out / "combined.json", compared(conc, gained, 1.1, repeats))
    return 0


def run(argv):
    setup, program, rest = argv[0], argv[1], argv[2:]
    if program == "admission":
        return admit(rest)
    fault = fault_of(setup)
    if program == "preflight":
        extra = ["--block", "image"] if fault.get("preflight") == "image" else []
        return preflight.main(rest + extra)
    return {"capture": sample, "card": card}[program](fault, rest)


class Provider(fake_machine.Provider):
    """fake_machine's, where the card job's machine can be left not seen to be gone (decide:restore)."""

    def __init__(self, state, setup, name_prefix=None):
        super().__init__(state, name_prefix=name_prefix)
        self.setup = setup

    def start(self, job):
        if job["name"].startswith("flow-card") and fault_of(self.setup).get("decide") == "restore":
            self.mode = "not-verified"
        return super().start(job)


def provider(settings):
    return Provider(**settings)


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
