#!/usr/bin/env python3
"""No card, no server: made-up job directories and sysfs, the real reader, sampler and scorer code.

python3 -B test_evidence.py <AKLR checkout>
"""

import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gsm8k_score  # noqa: E402
import rows  # noqa: E402

OP = (
    "[aklr op] pid={pid} contract=toy@1.0 scenario=toy_h{h} point=n_tokens={n},hidden_size={h},n_slots={slots} "
    "result={result} kernel={kernel} reason={reason}"
)


def score_doc(job: str, **changed) -> dict:
    """accuracy.json as the scorer leaves it for a whole run."""
    return {
        "format": "accuracy/1",
        "job": job,
        "suite": "gsm8k",
        "metric": "strict-match",
        "base_url": "http://none",
        "model": "toy",
        "conc": 64,
        "score": 0.93,
        "samples": 1319,
        "other": {},
        "results": [],
    } | changed


def run(*argv, code=0, **env):
    done = subprocess.run(
        [sys.executable, "-B", *map(str, argv)],
        capture_output=True,
        text=True,
        timeout=300,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **env),
    )
    assert done.returncode == code, f"{argv}: rc {done.returncode}\n{done.stdout}\n{done.stderr}"
    return done.stdout


def route_keys() -> None:
    op, n = rows.route_key("toy@1.0", "toy_h64", "n_tokens=8,hidden_size=64,n_slots=961")
    assert (op, n) == ("toy@1.0|toy_h64", 8) and isinstance(n, int)
    # a shape that varies with the load is not in the op
    assert rows.route_key("toy@1.0", "toy_h64", "n_tokens=8,hidden_size=64,n_slots=5")[0] == op
    assert rows.route_key("toy@1.0", "toy_h64", "m=16,n=4")[1] == 16
    assert rows.route_key("toy@1.0", "toy_h64", "kind=x")[1] == "kind=x"


def routes(tmp: Path) -> None:
    log = tmp / "server.log"
    lines = []
    for rank, pid in enumerate((900, 100)):  # pids not in rank order: the prefix says which is which
        lines.append(f"(Worker_TP{rank}_DCP0 pid={pid}) INFO ready")
        lines.append(OP.format(pid=pid, h=64, n=8, slots=1, result="served", kernel="f:a", reason="-"))
    lines.append(OP.format(pid=100, h=64, n=8, slots=2, result="fallback", kernel="-", reason="not_warmed"))
    log.write_text("\n".join(lines) + "\n")
    found, note = rows.read_routes(log, 2)
    assert note is None, note
    assert [(r["rank"], r["served"], r["reason"]) for r in found] == [
        (0, True, None),
        (1, False, "not_warmed"),
    ]
    # a line cut before its result: nothing is said to have been served
    log.write_text("\n".join(lines) + "\n[aklr op] pid=900 contract=toy@1.0 scenario=toy_h64 point=n_tok\n")
    found, note = rows.read_routes(log, 2)
    assert found == [] and "cut" in note
    # processes that cannot be told apart: no routes rather than a partial set
    log.write_text("\n".join(lines[1::2]) + "\n")
    found, note = rows.read_routes(log, 4)
    assert found == [] and note


def memory(tmp: Path) -> None:
    sysfs, dev = tmp / "sys", tmp / "dev"
    nodes = [
        (0, 0, 0),
        (1, 128, 64),
        (2, 129, 64),
        (3, 130, 64),
    ]  # a CPU node, two GPUs here, one not handed over
    for node, minor, simd in nodes:
        where = sysfs / f"class/kfd/kfd/topology/nodes/{node}"
        where.mkdir(parents=True)
        (where / "properties").write_text(f"simd_count {simd}\ndrm_render_minor {minor}\n")
        if minor:
            device = sysfs / f"class/drm/renderD{minor}/device"
            device.mkdir(parents=True)
            (device / "mem_info_vram_used").write_text(str((minor - 127) << 30))
    (dev / "dri").mkdir(parents=True)
    for minor in (128, 129):
        (dev / f"dri/renderD{minor}").write_text("")
    run(
        HERE / "mem_sample.py",
        "--out",
        tmp / "mem.json",
        "--sysfs",
        sysfs,
        "--dev",
        dev,
        "--count",
        2,
        "--interval",
        0.1,
    )
    doc = json.loads((tmp / "mem.json").read_text())
    assert {c: (v["render_minor"], v["samples"], v["peak_mib"]) for c, v in doc["cards"].items()} == {
        "0": (128, 2, 1024.0),
        "1": (129, 2, 2048.0),
    }, doc
    assert doc["job"] == tmp.name, doc
    run(
        HERE / "mem_sample.py",
        "--out",
        tmp / "mem2.json",
        "--sysfs",
        sysfs,
        "--dev",
        dev,
        "--cards",
        "2",
        "--count",
        1,
        code=1,
    )


FAKE_LM_EVAL = """#!{python}
import json, sys
from pathlib import Path
argv = sys.argv[1:]
out = Path(argv[argv.index("--output_path") + 1])
out.mkdir(parents=True, exist_ok=True)
effective = int(Path(__file__).with_name("effective").read_text())
(out / "results_1.json").write_text(json.dumps({{"results": {{"gsm8k": {{"exact_match,strict-match": 0.93,
    "exact_match,flexible-extract": 0.94}}}}, "n-samples": {{"gsm8k": {{"effective": effective}}}}}}))
"""


def accuracy(tmp: Path, checkout: Path) -> None:
    inferencex = tmp / "inferencex"
    (inferencex / "infx/evals").mkdir(parents=True)
    (inferencex / "infx/evals/gsm8k.yaml").write_text("task: gsm8k\ndataset_path: x\n")
    python = tmp / "fake-python"
    python.write_text(FAKE_LM_EVAL.format(python=sys.executable))
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    # what the score is read against: a dataset file, the task and its patch
    answers = tmp / "data/datasets/openai___gsm8k/main/gsm8k-test.arrow"
    answers.parent.mkdir(parents=True)
    answers.write_bytes(b"the reference answers")
    (tmp / "patch").mkdir()
    (tmp / "patch/sitecustomize.py").write_text("# the patch\n")
    host = {
        "inferencex": str(inferencex),
        "patch": str(tmp / "patch"),
        "python": str(python),
        "env": {"HF_DATASETS_CACHE": str(tmp / "data/datasets")},
        "manifest": str(tmp / "files.json"),
    }
    (tmp / "host.json").write_text(json.dumps(host))
    gsm8k_score.record(host, tmp / "files.json")
    common = (
        HERE / "gsm8k_score.py",
        "score",
        "--aklr",
        checkout,
        "--work",
        tmp,
        "--base-url",
        "http://none",
        "--model",
        "toy",
        "--max-model-len",
        "32768",
    )
    out = tmp / "job-acc/accuracy.json"
    out.parent.mkdir()
    (out.parent / "job.json").write_text(json.dumps({"op": "quality"}))
    (tmp / "effective").write_text("1319")

    def scored(ok: bool, why: str = "") -> None:
        run(*common, "--out", out, code=0 if ok else 1)
        doc = json.loads(out.read_text())
        assert ("score" in doc) == ok and why in doc.get("error", ""), doc
        assert rows.row(out.parent, {}).get("accuracy") == (0.93 if ok else None), doc

    scored(True)  # and the reader takes what the scorer writes
    doc = json.loads(out.read_text())
    assert doc["score"] == 0.93 and doc["samples"] == 1319 and doc["results"] and doc["job"] == "job-acc", doc
    for name, path in (
        ("answers", answers),
        ("task", inferencex / "infx/evals/gsm8k.yaml"),
        ("patch", tmp / "patch/sitecustomize.py"),
    ):
        was = path.read_bytes()
        for changed in (was + b" ", None):
            path.unlink() if changed is None else path.write_bytes(changed)
            scored(False, "not the files setup recorded")
        path.write_bytes(was)
    newer = answers.parent.parent / "other/gsm8k-test.arrow"  # offline, a newer revision is the one loaded
    newer.parent.mkdir()
    for added in (tmp / "patch/json.py", inferencex / "infx/evals/extra.yaml", newer):
        added.write_text("x")
        scored(False, "not the files setup recorded")
        added.unlink()
    newer.parent.rmdir()
    (tmp / "elsewhere").mkdir()
    (tmp / "elsewhere/gsm8k-test.arrow").write_text("x")
    newer.parent.symlink_to(tmp / "elsewhere")
    scored(False, "not the files setup recorded")
    newer.parent.unlink()
    # what loading and importing leave: a lock stays, a made cache and bytecode go before the score
    lock, cache, compiled = (
        answers.parent / "gsm8k.lock",
        answers.parent / "cache-0123.arrow",
        tmp / "patch/x.pyc",
    )
    for path in (lock, cache, compiled):
        path.write_text("x")
    scored(True)
    assert lock.exists() and not cache.exists() and not compiled.exists(), list(answers.parent.iterdir())
    answers.write_bytes(b"other answers")  # a later setup does not take the changed file for the original
    try:
        gsm8k_score.record(host, tmp / "files.json")
        raise AssertionError("recorded again over a changed file")
    except SystemExit as error:
        assert "not the files recorded" in str(error)
    scored(False, "not the files setup recorded")
    answers.write_bytes(b"the reference answers")
    (tmp / "host.json").write_text(json.dumps({k: v for k, v in host.items() if k != "manifest"}))
    scored(False, "no record of the files")
    (tmp / "host.json").write_text(json.dumps(host))
    (tmp / "effective").write_text("1300")  # not every question scored: no score
    scored(False, "1300")


def one_job_numbers(tmp: Path) -> None:
    """A peak or a score only of this job and, for the peak, of every one of its cards."""

    def peak(n_ranks, cards, **extra):
        raw = tmp / "job-7"
        raw.mkdir(exist_ok=True)
        job = {"op": "serve", "n_ranks": n_ranks, "conc": 2}
        (raw / "job.json").write_text(json.dumps({k: v for k, v in job.items() if v is not None}))
        (raw / "memory.json").write_text(
            json.dumps(
                {"cards": {str(i): {"samples": s, "peak_mib": p} for i, (s, p) in enumerate(cards)}} | extra
            )
        )
        return rows.row(raw, {}).get("memory")

    mine = {"format": "mem-samples/1", "job": "job-7"}
    assert peak(2, [(3, 10.0), (3, 20.0)], **mine) == 20.0
    assert peak(2, [(3, 10.0)], **mine) is None  # a card not there
    assert peak(2, [(3, 10.0), (0, 0.0)], **mine) is None  # a card never read
    assert peak(None, [(3, 10.0)], **mine) is None  # how many cards: not said, not taken for one
    assert peak(1, [(3, 10.0)], format="mem-samples/1", job="job-8") is None  # another job's file
    assert peak(1, [(3, 10.0)], format="mem-samples/1") is None
    assert peak(1, [(3, 10.0)]) == 10.0  # written by hand (a stub): nothing to hold it against

    raw = tmp / "quality-1"
    raw.mkdir()
    (raw / "job.json").write_text(json.dumps({"op": "quality"}))

    def taken(doc) -> float | None:
        (raw / "accuracy.json").write_text(json.dumps(doc))
        return rows.row(raw, {}).get("accuracy")

    good = score_doc("quality-1")
    assert taken(good) == 0.93
    for changed in (
        {"score": 0},
        {"score": 1},
        {"score": 0.0},
        {"score": 1.0},
        {"score": 93.0},
        {"score": True},
        {"score": float("nan")},
        {"score": "0.93"},
        {"samples": 1318},
        {"samples": 0},
        {"samples": 1319.0},
        {"error": "boom"},
        {"by": "hand"},
        {"suite": "niah"},
        {"format": "accuracy/2"},
        {"job": "quality-0"},
        {"results": "x"},
    ):
        assert taken(good | changed) is None, changed
    for field in rows.SCORE_FIELDS:
        assert taken({k: v for k, v in good.items() if k != field}) is None, field
    assert taken({"score": 0.93}) is None  # written by hand
    assert taken([0.93]) is None


def main() -> None:
    checkout = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        route_keys()
        for part in ("routes", "memory", "accuracy", "numbers"):
            (tmp / part).mkdir()
        routes(tmp / "routes")
        memory(tmp / "memory")
        accuracy(tmp / "accuracy", checkout)
        one_job_numbers(tmp / "numbers")
    print("ok")


if __name__ == "__main__":
    main()
