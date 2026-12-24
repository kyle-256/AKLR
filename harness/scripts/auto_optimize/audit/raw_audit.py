#!/usr/bin/env python3
"""Rebuild each verdict's evidence from the machine's raw files and hold it, field by field, to what the run recorded.
The companion of audit_run.py, which does not reread the measurements.

    python3 -B raw_audit.py RUN --rpc DIR [--before LOOP] [--json OUT]

RUN holds artifacts/ and spend.jsonl; DIR holds raw/<job>/ (or is that folder). Raw files are read by ../evidence/rows.py.
How runs are put together is written again here; nothing of the program that ran the experiment is imported.

The baseline is audited too, since its noise says how many pairs a verdict needs: its runs like any others, and noise
and pairs worked out again from the raw files of every timed job of the batch that finished, kept in the record or not.

Compared: each timed run's metrics (step time, first token, throughput), requests, errors and accepted length, block,
cards and times; accuracy; peak memory, run by run; kernel counts; wiring records; which finished jobs are in the
evidence at all; and the wiring records of hooked framework functions (rows "*": the server's plugin lines and those
outside their version policy, added to timed runs on one card). For each job of the native arm, its server's log must
show no AKLR at work; a log without AKLR_TRACE says less by being silent. Not compared: tree names, env / workload
digests, seeds, positions.

A value that differs is a mismatch. A value whose raw file is not there is "not checked", never a pass.
Exit 0: everything compared and equal. 1: a mismatch, or no verdict. 2: RUN cannot be read. 3: equal as far as read,
some not checked.
"""

import argparse
import collections
import contextlib
import hashlib
import io
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.append(str(Path(__file__).resolve().parents[1] / "evidence"))
import rows  # noqa: E402

# what a server with AKLR at work writes: a served op, a served plugin, or sglang functions hooked
AT_WORK = re.compile(r"\[aklr (?:op|plugin)\] [^\n]*?\bresult=served\b|\baklr hooks [1-9]")


PLUGIN = re.compile(r"\[aklr plugin\] pid=\d+ framework=\S+ target=(\S+) route=\S+ result=(\S+) reason=(\S+)")
OUTSIDE = re.compile(
    r"aklr hooks \d+ sglang functions on sglang \S+?(?:; not (.*?), outside their version policy)?(?:; not .*)?$",
    re.M,
)


def hooked_functions(text: str) -> list[dict]:
    """The hooked framework functions a server's log speaks of, as wiring records: served where the hook ever took."""
    took, why = {}, collections.defaultdict(set)
    for target, result, reason in PLUGIN.findall(text):
        took[target] = took.get(target, False) or result == "served"
        why[target] |= {reason} - {"-"}
    found = [
        {"rank": 0, "op": t, "rows": "*", "served": s, "reason": None if s else ",".join(sorted(why[t]))}
        for t, s in took.items()
    ]
    outside = OUTSIDE.search(text)
    for target in outside[1].split(", ") if outside and outside[1] else []:
        found.append({"rank": 0, "op": target, "rows": "*", "served": False, "reason": "version"})
    return found


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Report:
    def __init__(self):
        self.bad, self.unread, self.ok = [], [], collections.Counter()

    def check(self, kind, job, field, recorded, raw):
        """One value of the record against the same value of the raw files (None: they do not have it)."""
        if raw is None:
            self.unread.append(f"{kind} {job} {field}: not in the raw files (recorded {recorded!r})")
        elif raw != recorded:
            self.bad.append(f"{kind} {job} {field}: recorded {recorded!r}, raw {raw!r}")
        else:
            self.ok[kind] += 1


def book(*folders):
    """{job id: what the spend book says of it}, of this run and the one it follows."""
    jobs = {}
    for folder in folders:
        for line in (folder / "spend.jsonl").read_text().splitlines():
            e = json.loads(line) if line.strip() else {}
            if e.get("kind") != "job":
                continue
            if e.get("event") == "reserved":
                jobs[e["id"]] = dict(e, state="open", outcome=None)
            elif e["id"] in jobs:
                jobs[e["id"]].update(state=e["event"], outcome=e.get("outcome"))
    return jobs


def arm_of(entry) -> str:
    return str(entry["key"]).rsplit("/", 1)[-1]


def read_job(root: Path, jid: str, rep: Report, cache: dict):
    """(job.json, row) of one job's raw folder, or None. A job is read once, its traces can be large; what was found
    wrong with its files is said for every verdict that stands on it."""
    if jid not in cache:
        found = Report()
        cache[jid] = read_files(root, jid, found), found
    got, found = cache[jid]
    rep.bad += found.bad
    rep.unread += found.unread
    return got


def read_files(root: Path, jid: str, rep: Report):
    """The files are first held to the digests the job left."""
    found = [p for p in root.glob("*" + jid) if p.is_dir() and (p.name == jid or p.name.endswith("-" + jid))]
    if len(found) != 1:
        rep.unread.append(f"job {jid}: {'no raw folder' if not found else f'{len(found)} raw folders'}")
        return None
    raw = found[0]
    try:
        job = json.loads((raw / "job.json").read_text())
    except (OSError, ValueError) as error:
        rep.unread.append(f"job {jid}: job.json cannot be read ({type(error).__name__})")
        return None
    sealed = job.get("files")
    if sealed is None:
        rep.unread.append(f"job {jid}: no sealed file list, whether the files are as left was not checked")
    else:
        for name, was in sealed.items():
            if not (raw / name).is_file():
                rep.unread.append(f"job {jid}: {name}, there when sealed, is gone")
            elif sha(raw / name) != was:
                rep.bad.append(f"file {jid} {name}: not the digest recorded when the job ended")
        for f in sorted(raw.rglob("*")):
            if f.is_file() and f.name != "job.json" and str(f.relative_to(raw)) not in sealed:
                rep.bad.append(f"file {jid} {f.relative_to(raw)}: added after sealing")
    try:
        quiet = io.StringIO()  # the trace counter talks
        with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            row = rows.row(raw, {})
        log = raw / "server.log"  # None: no log; "": nothing of AKLR at work in it
        text = log.read_text(errors="replace") if log.is_file() else None
        found = AT_WORK.search(text) if text is not None else None
        return job, row | {
            "at_work": None if text is None else found[0] if found else "",
            "hooked": hooked_functions(text or ""),
        }
    except Exception as error:  # noqa: BLE001 -- a file that cannot be read is what is being looked for
        rep.bad.append(f"file {jid}: cannot be read ({type(error).__name__}: {str(error)[:120]})")
        return None


def framework_alone(jid, op, got, rep):
    """One job of the arm that is to be the framework alone."""
    found = got[1]["at_work"]
    if found:
        rep.bad.append(f"native {jid}: AKLR is at work in the log of the native arm ({found[:200]!r})")
    elif found == "":
        rep.ok["native without AKLR"] += 1
    elif op != "trace":  # a trace job brings no score and no timing
        rep.unread.append(f"native {jid}: no server.log, cannot see whether AKLR was on")


def timing(recorded, read, jobs, rep):
    for r in recorded:
        jid = r.get("run_id")
        if jid not in read:
            rep.unread.append(f"timing {jid}: the raw files of this run were not read")
            continue
        job, row = read[jid]
        for conc, values in r.get("metrics", {}).items():
            for name, value in values.items():
                kind = "ttft" if name.startswith("ttft") else "timing"
                rep.check(
                    kind, jid, f"metrics.{conc}.{name}", value, row.get("metrics", {}).get(conc, {}).get(name)
                )
        for conc, values in row.get("metrics", {}).items():
            for name in sorted(set(values) - set(r.get("metrics", {}).get(conc, {}))):
                rep.bad.append(f"timing {jid} metrics.{conc}.{name}: in the raw files, not recorded")
        for name, kind in (("requests", "requests"), ("errors", "requests"), ("accept_len", "accept_len")):
            if name in r or name in row:
                rep.check(kind, jid, name, r.get(name), row.get(name))
        for name, key in (("cards", "cards"), ("started_at", "began"), ("ended_at", "ended")):
            if name in r:
                rep.check("run", jid, name, r[name], job.get(key))
        entry = jobs.get(jid)
        if entry:
            rep.check("run", jid, "arm", r.get("arm"), arm_of(entry))
            block = re.match(r"b(\d+)/", str(entry["key"]))
            if block and "block" in r:
                rep.check("run", jid, "block", r["block"], int(block[1]))


def accuracy(evidence, quality, rep):
    """quality: {arm: {job: (score or None, why the reader does not take the file or None)}}. The record keeps scores by
    arm only, so the two sides are held as multisets."""
    recorded = evidence.get("accuracy", {})
    for arm in sorted({*recorded, *quality}):
        mine, want = quality.get(arm, {}), sorted(recorded.get(arm, []))
        have = sorted(score for score, _ in mine.values() if score is not None)
        absent = [j for j, (score, why) in mine.items() if score is None and why is None]
        refused = {j: why for j, (score, why) in mine.items() if why}
        if absent or (want and not mine):
            rep.unread.append(
                f"accuracy {arm} ({', '.join(absent) or 'no scoring job matches'}): no raw score file, recorded {want}"
            )
        elif have != want and refused:
            for jid, why in refused.items():
                rep.bad.append(
                    f"accuracy {arm} ({jid}): the score file gives no score as read now ({why}), recorded {want}"
                )
        elif have != want:
            rep.bad.append(
                f"accuracy {arm} ({', '.join(f'{j}={s}' for j, (s, _) in mine.items())}): recorded {want}, raw {have}"
            )
        else:
            rep.ok["accuracy"] += len(want)


def memory(evidence, read, rep):
    recorded = evidence.get("memory", {})
    for arm in sorted({r["arm"] for r in evidence.get("runs", [])}):
        ids = [r["run_id"] for r in evidence["runs"] if r["arm"] == arm]
        peaks = {j: read[j][1].get("memory") for j in ids if j in read}
        if arm not in recorded:
            if len(peaks) == len(ids) and None not in peaks.values():
                rep.bad.append(
                    f"memory {arm}: the arm is not recorded, though every run has it in the raw files {peaks}"
                )
            else:
                rep.unread.append(f"memory {arm}: the arm is not recorded")
            continue
        if len(recorded[arm]) != len(ids):
            rep.bad.append(f"memory {arm}: {len(recorded[arm])} numbers recorded for {len(ids)} timed runs")
            continue
        for jid, value in zip(ids, recorded[arm]):  # written in the order of the runs
            rep.check("memory", jid, "peak_mib", value, peaks.get(jid))


def counts(evidence, traced, rep):
    """traced: {arm: {job: counts or None}}, of the arm's trace jobs."""
    recorded = collections.defaultdict(dict)
    for e in evidence.get("kernel_counts", []):
        recorded[e["arm"]][e["rank"], e["phase"], e["rows"], e["kernel"]] = e
    for arm in sorted({*recorded, *traced}):
        mine = traced.get(arm, {})
        if not mine or any(c is None for c in mine.values()):
            if recorded.get(arm):
                missing = [j for j, c in mine.items() if c is None] or "no trace job matches"
                rep.unread.append(
                    f"counts {arm}: {len(recorded[arm])} recorded, raw trace absent ({missing})"
                )
            continue
        calls, groups = collections.Counter(), {}
        for jid, entries in mine.items():
            for c in entries:
                calls[c["rank"], c["phase"], c["rows"], c["kernel"]] += c["calls"]
                groups.setdefault((c["rank"], c["phase"], c["rows"]), {})[jid] = c["steps"]
        for key, e in recorded[arm].items():
            who, what = f"{arm} ({', '.join(mine)})", f"rank{key[0]} {key[2]} {key[3]}"
            if key[:3] not in groups:
                rep.bad.append(f"counts {who} {what}: no such steps in the raw trace")
                continue
            rep.check("counts", who, f"{what} calls", e["calls"], calls[key])
            rep.check("counts", who, f"{what} steps", e["steps"], sum(groups[key[:3]].values()))
        for key in sorted(set(calls) - set(recorded.get(arm, {})), key=str):
            rep.bad.append(
                f"counts {arm} rank{key[0]} {key[2]} {key[3]}: {calls[key]} calls in the raw files, not recorded"
            )


def wiring(evidence, plan, routed, timed_ids, n_ranks, rep):
    """routed: {arm: {job: routes}}, of the arm's timed and trace jobs."""
    recorded = collections.defaultdict(dict)
    for q in evidence.get("routes", []):
        recorded[q["arm"]][q["rank"], q["op"], q["rows"]] = q
    for arm in sorted({*recorded, *routed} & set(plan["arms"])):
        seen = {}
        for jid, routes in routed.get(arm, {}).items():
            for q in routes:
                seen.setdefault((q["rank"], q["op"], q["rows"]), []).append(
                    (jid, q["served"], q.get("reason"))
                )
        mine = recorded.get(arm, {})
        if not mine:
            asked = {(e["op"], e["rows"]) for e in plan.get("expected_calls", []) if e.get("arm") == arm}
            short = []
            for jid in (j for j in routed.get(arm, {}) if j in timed_ids):
                logged = collections.defaultdict(set)
                for q in routed[arm][jid]:
                    logged[q["op"], q["rows"]].add(q["rank"])
                if not logged or any(logged.get(k) != set(range(n_ranks)) for k in asked | set(logged)):
                    short.append(jid)
            if seen and not short:
                rep.bad.append(
                    f"wiring {arm}: the arm is not recorded, though every run's log has it ({len(seen)} rows)"
                )
            elif seen or asked:
                rep.unread.append(f"wiring {arm}: the arm is not recorded; runs whose logs lack it: {short}")
            continue
        for key, q in mine.items():
            what = f"rank{key[0]} {key[1].split('|')[0]} rows={key[2]}"
            if key not in seen:
                (rep.bad if seen else rep.unread).append(f"wiring {arm} {what}: not in the raw logs")
                continue
            refused = [(j, why) for j, served, why in seen[key] if not served]
            who = f"{arm} ({', '.join(sorted({j for j, _ in refused} or {j for j, _, _ in seen[key]}))})"
            rep.check("wiring", who, f"{what} served", q["served"], not refused)
            if refused and not q["served"] and q.get("reason") not in {why for _, why in refused}:
                rep.bad.append(
                    f"wiring {who} {what} reason: recorded {q.get('reason')!r}, raw {sorted({w for _, w in refused}, key=str)}"
                )
        for key in sorted(set(seen) - set(mine), key=str):
            rep.bad.append(
                f"wiring {arm} ({', '.join(j for j, _, _ in seen[key])}) rank{key[0]} "
                f"{key[1].split('|')[0]} rows={key[2]}: in the raw files, not recorded"
            )


def refusal(row) -> str | None:
    """Why the reader does not take a job's score file, or None (taken, or not there)."""
    why = [n.split("no score: ", 1)[1] for n in row.get("notes", []) if "no score: " in n]
    return why[0] if why else None


def one_baseline(recorded, blocks, metric, table, at, jobs, root: Path, cache: dict):
    """(report, pairs the raw files give or "unknown") of one baseline.set: its rows, and the noise taken again."""
    rep = Report()
    timed = [r for r in blocks if "extra" not in r]
    ids = [r.get("run_id") for r in timed]
    steps = {jobs[j]["step"] for j in ids if j in jobs}
    ran = {
        j: e
        for j, e in jobs.items()
        if e.get("step") in steps and e.get("op") == "serve" and e["outcome"] == "done"
    }
    for jid in sorted(set(ran) - set(ids)):
        rep.bad.append(f"job {jid} ({ran[jid]['key']}): done in the spend book, not in the baseline")
    for jid in sorted(set(ids) - set(ran), key=str):
        rep.bad.append(f"job {jid}: in the baseline, not done in the spend book")
    read = {}
    for jid in sorted({*(j for j in ids if j), *ran}):
        got = read_job(root, jid, rep, cache)
        if got:
            read[jid] = got
            if jid in jobs and arm_of(jobs[jid]) == "native" and jid in ran:
                framework_alone(jid, "serve", got, rep)
    timing(timed, read, jobs, rep)
    for r in timed:
        raw = read[r["run_id"]][1].get("memory") if r.get("run_id") in read else None
        if r.get("memory") is not None or raw is not None:
            rep.check("memory", r.get("run_id"), "peak_mib", r.get("memory"), raw)
    for r in (x for x in blocks if x.get("extra") == "quality"):
        got = read_job(root, r["run_id"], rep, cache)
        if got and r["run_id"] in jobs and arm_of(jobs[r["run_id"]]) == "native":
            framework_alone(r["run_id"], "quality", got, rep)
        if got and refusal(got[1]):
            rep.bad.append(
                f"accuracy {r['run_id']}: the score file gives no score as read now ({refusal(got[1])}), recorded {r.get('accuracy')}"
            )
        elif got:
            rep.check("accuracy", r["run_id"], "score", r.get("accuracy"), got[1].get("accuracy"))

    values, missing = {}, []
    for jid, e in ran.items():
        block = re.match(r"b(\d+)/", str(e["key"]))
        if block and arm_of(e) in ("best", "again"):
            value = read[jid][1].get("metrics", {}).get(at, {}).get(metric) if jid in read else None
            if value:
                values.setdefault(int(block[1]), {})[arm_of(e)] = value
            else:
                missing.append(jid)
    ratios = [math.log(v["again"] / v["best"]) for _, v in sorted(values.items()) if len(v) == 2]
    if missing or len(ratios) < 2:
        rep.unread.append(
            f"noise: too few raw values to work out again (missing {missing}, paired blocks {len(ratios)}); recorded {recorded.get('noise')!r}, "
            f"{recorded.get('pairs')!r} pairs"
        )
        return rep, "unknown"
    noise = statistics.stdev(ratios)
    need = next((n for n, most in table if noise <= most), None)
    if math.isclose(noise, recorded.get("noise", -1.0), rel_tol=1e-9, abs_tol=1e-12):
        rep.ok["noise"] += 1
    else:
        rep.bad.append(
            f"noise: recorded {recorded.get('noise')!r}, from the raw files {noise!r} ({len(ratios)} blocks)"
        )
    if recorded.get("pairs") == need:
        rep.ok["pairs"] += 1
    else:
        rep.bad.append(
            f"pairs: recorded {recorded.get('pairs')}, the noise from the raw files asks for {need}"
        )
    return rep, need


def logged_wiring(row, op, n_ranks) -> list[dict]:
    """The wiring records one job adds, as the loop makes them: hooked functions only to a timed run's, one that has
    op records, and only on one card (the log does not say a hook by card)."""
    routes = row.get("routes", [])
    return routes + row["hooked"] if op == "serve" and routes and n_ranks == 1 else routes


def one_verdict(plan, evidence, jobs, root: Path, cache: dict) -> Report:
    rep, read = Report(), {}
    ids = [s[len("raw/") :] for s in evidence.get("sources", []) if s.startswith("raw/")]
    if not ids:
        rep.unread.append("the evidence lists no source jobs (sources)")
    for jid in ids:
        got = read_job(root, jid, rep, cache)
        if got:
            read[jid] = got
        entry = jobs.get(jid)
        if entry is None:
            rep.bad.append(f"job {jid}: not in the spend book")
        elif (entry["state"], entry["outcome"]) != ("released", "done"):
            rep.bad.append(f"job {jid}: the spend book has it as {entry['state']}/{entry['outcome']}")
        if got and got[0].get("n_ranks") is not None:
            rep.check("run", jid, "n_ranks", evidence.get("n_ranks"), got[0]["n_ranks"])
    # a finished job of the same batch and of an arm in the plan that the evidence leaves out
    steps = {jobs[j]["step"] for j in ids if j in jobs and jobs[j].get("op") == "serve"}
    for jid, e in jobs.items():
        if (
            e.get("step") in steps
            and e.get("op") == "serve"
            and e["outcome"] == "done"
            and arm_of(e) in plan["arms"]
            and jid not in ids
        ):
            rep.bad.append(f"job {jid} ({e['key']}): done in the spend book, not in the evidence")

    runs = evidence.get("runs", [])
    for r in runs:
        if r.get("run_id") not in ids:
            rep.bad.append(f"job {r.get('run_id')}: among the timed runs, not in sources")
    quality, traced, routed = {}, {}, {}
    for jid in ids:
        entry, got = jobs.get(jid), read.get(jid)
        if not entry:
            continue
        arm, op = arm_of(entry), entry.get("op")
        if got and (arm == "native" or plan["arms"].get(arm, {}).get("role") == "native"):
            framework_alone(jid, op, got, rep)
        if op == "quality":
            quality.setdefault(arm, {})[jid] = (
                (got[1].get("accuracy"), refusal(got[1])) if got else (None, None)
            )
        if op == "trace":
            traced.setdefault(arm, {})[jid] = got[1].get("counts") if got else None
        if got and op in ("serve", "trace"):
            routed.setdefault(arm, {})[jid] = logged_wiring(got[1], op, evidence.get("n_ranks"))
        if op == "serve" and jid not in {r.get("run_id") for r in runs}:
            rep.bad.append(f"job {jid} ({entry['key']}): in sources, not among the timed runs")
    timing(runs, read, jobs, rep)
    accuracy(evidence, quality, rep)
    memory(evidence, read, rep)
    counts(evidence, traced, rep)
    wiring(evidence, plan, routed, {r.get("run_id") for r in runs}, evidence.get("n_ranks") or 1, rep)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--rpc", type=Path, required=True)
    ap.add_argument("--before", type=Path, help="the run this one follows")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    root = a.rpc / "raw" if (a.rpc / "raw").is_dir() else a.rpc
    folders = [*([a.before] if a.before else []), a.run]

    def say(title, rep, extra):
        state = "MISMATCH" if rep.bad else "incomplete" if rep.unread else "equal"
        done = ", ".join(f"{k} {n}" for k, n in sorted(rep.ok.items()))
        print(f"{title}: {state}; values equal: {done or 'none'}")
        for what, lines in (("mismatch", rep.bad), ("not checked", rep.unread)):
            for line in lines[:12]:
                print(f"    {what}  {line}")
            if len(lines) > 12:
                print(f"    {what}  ... {len(lines) - 12} more (all in --json)")
        out.append(
            extra | {"state": state, "mismatched": rep.bad, "not_checked": rep.unread, "equal": dict(rep.ok)}
        )

    try:
        jobs = book(*folders)
        arts, own = {}, set()
        for folder in folders:
            for p in sorted((folder / "artifacts").glob("*/*")):
                try:
                    arts[p.name] = json.loads(p.read_bytes())
                except ValueError:
                    continue
                if folder == a.run:
                    own.add(p.name)
        verdicts = {
            n: v
            for n, v in arts.items()
            if n in own and isinstance(v, dict) and {"plan_sha256", "evidence_sha256"} <= set(v)
        }
        out, cache, needs = [], {}, []
        events = [
            json.loads(line)
            for f in folders
            if (f / "events.jsonl").is_file()
            for line in (f / "events.jsonl").read_text().splitlines()
            if line.strip()
        ]
        baselines = [e for e in events if e.get("type") == "baseline.set"]
        ats = [p["objective"]["at"] for p in (arts.get(v["plan_sha256"]) for v in verdicts.values()) if p]
        if not baselines or not ats:
            why = (
                "no baseline.set in the ledger"
                if not baselines
                else "no plan to read the measured point from"
            )
            lost = Report()
            lost.unread.append(f"baseline: {why}, noise and pairs not checked")
            say("baseline", lost, {"baseline": None})
        else:
            request = json.loads((a.run / "request.json").read_text())
            for e in baselines:
                blocks = arts.get(e["data"].get("blocks"))
                if blocks is None:
                    rep, need = Report(), "unknown"
                    rep.unread.append("the baseline's rows are not among the artifacts")
                else:
                    rep, need = one_baseline(
                        e["data"],
                        blocks,
                        request["metric"],
                        request.get("pairs", []),
                        ats[0],
                        jobs,
                        root,
                        cache,
                    )
                needs.append(need)
                runs = sum("extra" not in r for r in blocks or [])
                say(
                    f"baseline seq {e.get('seq')} ({runs} runs, noise {e['data'].get('noise', 0):.5f}, {e['data'].get('pairs')} pairs)",
                    rep,
                    {"baseline": e.get("seq")},
                )
        for name, v in sorted(verdicts.items()):
            plan, evidence = arts.get(v["plan_sha256"]), arts.get(v["evidence_sha256"])
            if plan is None or evidence is None:
                lost = Report()
                lost.unread.append("the plan or the evidence is not among the artifacts")
                say(f"verdict {name[:12]}", lost, {"verdict": name})
                continue
            rep = one_verdict(plan, evidence, jobs, root, cache)
            if needs and "unknown" not in needs:
                if plan.get("pairs") in needs:
                    rep.ok["pairs"] += 1
                else:
                    rep.bad.append(
                        f"the plan asks for {plan.get('pairs')} pairs, the baseline from the raw files for {sorted(needs, key=str)}"
                    )
            say(
                f"verdict {name[:12]} {plan.get('id')} ({v.get('verdict')})",
                rep,
                {"verdict": name, "plan": plan.get("id")},
            )
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        print(f"cannot audit {a.run}: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    mismatched, unread = sum(bool(x["mismatched"]) for x in out), sum(bool(x["not_checked"]) for x in out)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    code = 1 if mismatched or not verdicts else 3 if unread else 0
    print(
        f"RAW AUDIT {('PASS', 'FAIL', '', 'INCOMPLETE')[code]}: {len(verdicts)} verdicts + {len(out) - len(verdicts)} baselines, "
        f"{mismatched} mismatched, {unread} incomplete"
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
