"""One run's raw outputs -> one row, the input of the evidence assembly of the program that ran it.

    row(raw_dir, meta) -> dict
    route_key(contract, scenario, point) -> (op, rows)      # the same function writes a plan's expected_calls

`raw_dir` holds what one job left:

    job.json                  {id, op: serve|quality|trace, began, ended, cards, host, tree, measured, ground, conc,
                               n_ranks, requests_asked: {concurrency: requests a repeat}, capture_sizes (optional)}
    client_c<conc>_r<i>.json  the load client's own result, one a repeat, warm-ups not among them
    spec_c<conc>.json         optional: {acceptance_length} of a speculative point, from the server's metrics
    server.log                the server's whole log
    memory.json               mem_sample.py's output: in the row only with a sample of every one of the job's cards
    accuracy.json             gsm8k_score.py's output, taken only as it writes a run that scored every question
                              (both name the job that wrote them: another job's file is not this run's number)
    trace/*.json.gz           one torch-profiler trace a rank

What a job did not leave is not in the row: nothing is filled in. `files` names the file behind each item.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trace_count"))

# the axis of a route's point that counts a step's rows: the first of these the point has, else its first axis
ROWS_AXES = ("n_tokens", "num_tokens", "n_rows", "m", "tokens", "batch", "n")
# metric name in a row -> the client's (vLLM's bench result and SGLang's use the same)
METRICS = {
    "throughput": "total_token_throughput",
    "output_tps": "output_throughput",
    "p90_step_ms": "p90_tpot_ms",
    "ttft_ms": "median_ttft_ms",
}
# a filtered log may cut a long line: nothing after a whole `result=` word is needed to say whether it was served
# what gsm8k_score.py writes for a run that scored every question of the suite, these fields and no others
SCORE_FIELDS = {
    "format",
    "job",
    "suite",
    "metric",
    "base_url",
    "model",
    "conc",
    "score",
    "samples",
    "other",
    "results",
}
SAMPLES = 1319  # benchmarks/accuracy/accuracy.yaml suites.gsm8k.samples
OP_LINE = re.compile(
    r"\[aklr op\] pid=(\d+) contract=(\S+) scenario=(\S+) point=(.*?) result=(served|fallback) "
    r"(?:kernel=\S*(?: reason=(\S+))?)?"
)
# a worker's TP rank beside its pid in one bracket of a log prefix: "(Worker_TP3_DCP0 pid=5)", "[.. PID5 TP3]"
RANKED = (
    re.compile(r"\((?:\w*?)TP(\d+)[\w ]*?pid=(\d+)\)"),
    re.compile(r"\[[^\]]*?PID(\d+)[^\]]*?\bTP(\d+)\b"),
)


def route_key(contract: str, scenario: str, point: str):
    """(op, rows) of a wiring line.

    op is `contract|scenario`. The scenario (the schema's name) carries the model's fixed shapes (n, k, heads) and
    none of what varies with the load (requests, bank rows, per-rank widths), so a call has one op on every rank and
    in every arm. rows is the step's row count, an int, because the judge looks up a call's route and its trace
    count under the same rows; a point with no integer rows axis keeps its whole text."""
    axes = dict(part.split("=", 1) for part in point.split(",") if "=" in part)
    name = next((a for a in ROWS_AXES if a in axes), next(iter(axes), None))
    if name is None or not axes[name].lstrip("-").isdigit():
        return f"{contract}|{scenario}", point
    return f"{contract}|{scenario}", int(axes[name])


def read_routes(path, n_ranks: int):
    """(routes, note): one record a (rank, op, rows); served when every logged call was, else the first reason
    another was not. ([], why) when a line cannot be given to a rank: a partial set would read as a lost card."""
    calls, ranks_of, unread = {}, {}, 0
    with open(path, errors="replace") as log:
        for line in log:
            if "TP" in line:
                for i, pattern in enumerate(RANKED):
                    for found in pattern.finditer(line):
                        rank, pid = found.groups() if i == 0 else found.groups()[::-1]
                        ranks_of[pid] = int(rank)
            if "[aklr op]" not in line:
                continue
            matches = list(OP_LINE.finditer(line))
            unread += line.count("[aklr op]") - len(matches)
            for found in matches:
                pid, contract, scenario, point, result, reason = found.groups()
                op, rows = route_key(contract, scenario, point)
                state = calls.setdefault((pid, op, rows), [True, None])
                if result != "served" and state[0]:
                    state[:] = False, reason if reason not in (None, "-") else result
    if unread:  # a line that cannot be read may be a fallback: nothing can be said to have been served
        return [], f"{unread} wiring lines are cut before their result"
    if not calls:
        return [], "the log has no [aklr op] line"
    pids = sorted({pid for pid, _, _ in calls}, key=int)
    note = None
    if n_ranks == 1:
        rank = dict.fromkeys(pids, 0)
    elif all(p in ranks_of for p in pids):
        rank = {p: ranks_of[p] for p in pids}
    elif len(pids) == n_ranks:
        rank = {p: i for i, p in enumerate(pids)}
        note = (
            "ranks are the logging pids in ascending order: the log does not say which pid is which TP rank"
        )
    else:
        return (
            [],
            f"{len(pids)} processes logged ops for {n_ranks} ranks and the log does not say which is which",
        )
    merged = {}
    for (pid, op, rows), (served, reason) in calls.items():
        state = merged.setdefault((rank[pid], op, rows), [True, None])
        if not served and state[0]:
            state[:] = False, reason
    routes = [
        {"rank": r, "op": op, "rows": rows, "served": served, "reason": reason}
        for (r, op, rows), (served, reason) in sorted(merged.items(), key=str)
    ]
    return routes, note


def client_metrics(results: list[dict]) -> dict:
    """The median over a point's repeats of each metric every one of them has."""
    out = {}
    for name, key in METRICS.items():
        values = [r[key] for r in results if isinstance(r.get(key), (int, float))]
        if values and len(values) == len(results):
            out[name] = statistics.median(values)
    return out


def load(path: Path):
    return json.loads(path.read_text())


def of_this_job(doc: dict, raw: Path, job: dict) -> bool:
    """The sampler and the scorer write the name of the folder they wrote into, which is the job's id. A file without
    `format` is not one of theirs and says nothing either way."""
    return "format" not in doc or doc.get("job") == job.get("id", raw.name)


def serve_part(raw: Path, job: dict) -> dict:
    row, files = {}, {}
    points: dict[str, list] = {}
    for path in sorted(raw.glob("client_c*_r*.json")):
        found = re.fullmatch(r"client_c(\w+?)_r(\d+)\.json", path.name)
        if found:
            points.setdefault(found[1], []).append((path, load(path)))
    metrics, asked, done, known = {}, job.get("requests_asked") or {}, 0, True
    errors = 0
    for conc, runs in points.items():
        metrics[conc] = client_metrics([d for _, d in runs])
        for _, d in runs:
            completed = d.get("completed")
            failed = d.get("failed", (d.get("benchmark_outcome") or {}).get("failed"))
            if failed is None and completed is not None and str(conc) in {str(k) for k in asked}:
                failed = int({str(k): v for k, v in asked.items()}[str(conc)]) - completed
            if completed is None or failed is None:
                known = False
            else:
                done, errors = done + completed, errors + failed
        files[f"metrics.{conc}"] = [str(p) for p, _ in runs]
    if metrics:
        row["metrics"] = metrics
        if known:
            row["requests"], row["errors"] = done, errors
        first = str((job.get("conc") if not isinstance(job.get("conc"), list) else job["conc"][0]))
        accept = [d.get("accept_len", d.get("acceptance_length")) for _, d in points.get(first, [])]
        spec = (
            raw / f"spec_c{first}.json"
        )  # the server's own draft counters, where the client does not report them
        if spec.is_file():
            accept = [load(spec).get("acceptance_length")]
            files["accept_len"] = str(spec)
        if accept and all(isinstance(a, (int, float)) for a in accept):
            row["accept_len"] = statistics.median(accept)
    log = raw / "server.log"
    if log.is_file() and job.get("n_ranks"):
        routes, note = read_routes(log, job["n_ranks"])
        if routes:
            row["routes"] = routes
            files["routes"] = str(log)
        if note:
            row.setdefault("notes", []).append(note)
    memory = raw / "memory.json"
    if memory.is_file():
        doc = load(memory)
        cards = doc.get("cards", {})
        peaks = [c["peak_mib"] for c in cards.values() if c.get("samples")]
        # a peak of every card of this job or no number: the largest of the others says nothing of the one nobody saw
        if peaks and len(peaks) == len(cards) == job.get("n_ranks") and of_this_job(doc, raw, job):
            row["memory"], files["memory"] = max(peaks), str(memory)
        else:
            row.setdefault("notes", []).append(
                f"{memory}: {len(peaks)} of {job.get('n_ranks')} cards sampled, written by job {doc.get('job')!r}: "
                "no memory number"
            )
    return row | {"files": files}


def not_a_score(doc, job_id) -> str | None:
    """Why a file is not this job's score of the whole suite, or None. A fraction of exactly 0 or 1 is taken for what
    a hand or a broken setup writes."""
    if not isinstance(doc, dict):
        return "not an object"
    if "error" in doc:
        return f"the scorer says {doc['error']!r}"
    if set(doc) != SCORE_FIELDS:
        return f"not the scorer's fields: {sorted(set(doc) ^ SCORE_FIELDS)} missing or added"
    if (doc["format"], doc["suite"]) != ("accuracy/1", "gsm8k"):
        return f"format {doc['format']!r}, suite {doc['suite']!r}"
    if doc["job"] != job_id:
        return f"written by job {doc['job']!r}, not {job_id!r}"
    if type(doc["samples"]) is not int or doc["samples"] != SAMPLES:
        return f"{doc['samples']!r} of {SAMPLES} questions scored"
    if type(doc["score"]) is not float or not 0 < doc["score"] < 1:
        return f"score {doc['score']!r} is not a fraction between 0 and 1"
    if not isinstance(doc["results"], list):
        return "results is not a list"
    return None


def quality_part(raw: Path, job: dict) -> dict:
    path = raw / "accuracy.json"
    if not path.is_file():
        return {"files": {}}
    doc = load(path)
    why = not_a_score(doc, job.get("id", raw.name))
    if why:
        return {"files": {}, "notes": [f"{path}: no score: {why}"]}
    return {"accuracy": doc["score"], "files": {"accuracy": [str(path), *doc["results"]]}}


def trace_part(raw: Path, job: dict) -> dict:
    traces = sorted((raw / "trace").rglob("*.json.gz")) + sorted((raw / "trace").rglob("*.trace.json"))
    if not traces:
        return {"files": {}}
    import trace_count

    entries, checks, _ = trace_count.kernel_counts(
        [("arm", str(p)) for p in traces], sizes=job.get("capture_sizes") or ()
    )
    counts = [{k: v for k, v in e.items() if k != "arm"} for e in entries]
    # a kernel with records outside every step: a 0 the caller writes for it would be a guess
    unplaced = sorted({name for c in checks for name in c["kernels_outside_steps"]})
    out = {"counts": counts, "files": {"counts": [str(p) for p in traces]}}
    # the traced server's own wiring lines: a row the trace shows ran needs a record, and only this log has it
    log = raw / "server.log"
    if log.is_file() and job.get("n_ranks"):
        routes, note = read_routes(log, job["n_ranks"])
        if routes:
            out["routes"], out["files"]["trace_routes"] = routes, str(log)
        if note:
            out["notes"] = [f"{log}: {note}"]
    if unplaced:
        out["unplaced_kernels"] = unplaced
    return out


def merge_routes(first, second):
    """One record a (rank, op, rows) of two servers' wiring: served only if both served it."""
    merged = {}
    for route in (*first, *second):
        key = route["rank"], route["op"], route["rows"]
        if key not in merged or (merged[key]["served"] and not route["served"]):
            merged[key] = route
    return [merged[key] for key in sorted(merged, key=str)]


def row(raw_dir, meta: dict) -> dict:
    """`meta`: run_id, arm, block, position, env_hash, workload_hash, seed, whichever the caller has. A quality or a
    trace job gives only its own part (accuracy, or counts) and `files`, for the caller to add to the arm's run."""
    raw = Path(raw_dir).resolve()
    job = load(raw / "job.json")
    kind = job.get("op", "serve")
    if kind == "quality":
        return quality_part(raw, job)
    if kind == "trace":
        return trace_part(raw, job)
    if kind != "serve":
        raise ValueError(f"{raw}: job op {kind!r} is none of serve, quality, trace")
    out = dict(meta)
    for name, key in (
        ("tree", "tree"),
        ("measured", "measured"),
        ("cards", "cards"),
        ("started_at", "began"),
        ("ended_at", "ended"),
    ):
        if job.get(key) is not None:
            out[name] = job[key]
    part = serve_part(raw, job)
    part["files"]["job"] = str(raw / "job.json")
    return out | part | {"source": str(raw)}
