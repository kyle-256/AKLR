#!/usr/bin/env python3
"""Audit one optimisation run from its directory alone. The program that runs the experiments is not part of this
directory; what is read here are its records.

    python3 -I audit_run.py RUN [--before LOOP] [--judge judge.py] [--rpc DIR] [--json OUT]
                               [--point FILE --point-sha256 HEX] [--config config.json]
                               [--work DIR] [--kit DIR] [--kit-sum HEX]
    python3 -I audit_run.py --kit-digest DIR       # the number to write down before a run

RUN holds events.jsonl, artifacts/, request.json and spend.jsonl. --rpc is the folder shared with the machine
(out/, raw/); with it the native scores are also read back from the jobs' own files. A run that follows another
(a classification) has its native scores and their jobs in that one's folder: give it with --before. Standard library
only; nothing of the program under audit is imported.

What must come from outside the run, because the run's own copy may be the thing that was changed: --point, the point
file as the examiner sealed it, with --point-sha256, its digest as written down then; --config, the launcher's config
(its machine_point is part of what the run digested); --kit-sum, the kit's digest taken before the run. --work and
--kit look at the machine's trees and kit as they are now: what was changed and put back again cannot be seen.
A check whose input is not given is shown as "----  not checked", never as a pass.

Exit 0: every check passes. 1: a check fails (or there is no verdict to check). 2: RUN cannot be read."""

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# the judge.py of ../judge: a change to it is a change of rules and moves these two
FROZEN_JUDGE_MD5 = "bc2ce8e81f3be21b4e4b373dc763ca24"
FROZEN_JUDGE_SHA16 = "b820fff6fe8a1022"  # the same file, as a run's ledger names it
DECIDING = ("candidate", "final")
JOB_ID = re.compile(r"[0-9a-f]{16}-\d+$")

RUN_CHECKS = {
    "R1": "ledger is one unbroken chain",
    "R2": "spend book is one unbroken chain and matches what the ledger saw of it",
    "R3": "request.json is the accepted request (and, with --before, the run read is that one)",
    "R4": "every artifact is what its name says",
    "R5": "the judge is the frozen one and the run began with it",
    "R6": "every decision in the ledger is backed by a verdict that says the same",
    "R7": "the native arm ran with AKLR off",
    "R8": "the point stayed the same from the first line to the last",
    "R9": "every job ran on the kit the run sent",
    "R10": "the run is of the sealed point: request, plans, and what every served job sent",
    "R11": "the machine's trees and repository are as they were made",
}
PLAN_CHECKS = {
    "P1": "plan has a native arm",
    "P2": "plan's thresholds are the sealed request's",
    "P3": "evidence has 2 or more native scores",
    "P4": "native scores are distinct baseline jobs' own",
    "P5": "the frozen judge gives the stored verdict again",
    "P6": "no keep on missing data",
    "P7": "the verdict measured accuracy against native",
}


def digest(x):
    raw = x if isinstance(x, bytes) else json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


class Report:
    def __init__(self):
        self.run = collections.defaultdict(list)
        self.plans = []
        self.warnings = []
        self.seen = set()
        self.skipped = {}

    def fail(self, code, why):
        self.run[code].append(why)

    def warn(self, why):
        if why not in self.seen:
            self.seen.add(why)
            self.warnings.append(why)


def chain(path, rep, code):
    """The lines of an append-only hash-chained file."""
    out, prev = [], "0" * 64
    raw = path.read_bytes().split(b"\n")
    for i, line in enumerate(x for x in raw if x.strip()):
        try:
            e = json.loads(line)
            sha = e.pop("sha")
        except (ValueError, KeyError):
            rep.fail(code, f"{path.name} line {i} cannot be read")
            break
        if e.get("prev") != prev or digest(e) != sha:
            rep.fail(code, f"{path.name} line {i} does not follow the one before it")
        prev = e["sha"] = sha
        out.append(e)
    return out


def load_artifacts(root, rep):
    arts = {}
    for p in sorted((root / "artifacts").glob("*/*")):
        if p.name.endswith(".tmp"):
            continue
        raw = p.read_bytes()
        if digest(raw) != p.name:
            rep.fail("R4", f"artifact {p.name[:12]} has another content")
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        arts[p.name] = (p, data)
    return arts


def kind(data):
    if isinstance(data, dict):
        if "plan_sha256" in data and "evidence_sha256" in data:
            return "verdict"
        if "arms" in data and "compare" in data:
            return "plan"
    if isinstance(data, list) and data and all(isinstance(r, dict) and "arm" in r for r in data):
        return "rows"
    return None


def job_of(source):
    m = JOB_ID.search(str(source))
    return m.group(0) if m else None


def jobs_of(spend):
    out = {}
    for e in spend:
        if e.get("kind") != "job":
            continue
        if e["event"] == "reserved":
            out[e["id"]] = dict(e, state="open", outcome=None)
        elif e["id"] in out:
            out[e["id"]].update(state=e["event"], outcome=e.get("outcome"))
    return out


def baselines(events, arts, rep):
    """[(seq, baseline.set data, rows)] in the order they were set."""
    out = []
    for e in events:
        if e["type"] != "baseline.set":
            continue
        ref = e["data"].get("blocks")
        rows = arts.get(ref, (None, None))[1]
        if rows is None:
            rep.fail("R6", f"baseline at seq {e['seq']}: its rows {str(ref)[:12]} are not there")
            rows = []
        out.append((e["seq"], e["data"], rows))
    return out


def verdict_seqs(events, arts):
    """verdict name -> seq of the event that first names it."""
    at = {}
    for e in events:
        d, t = e["data"], e["type"]
        refs = []
        if t == "judged":
            refs = [d.get("ref")]
        elif t in ("final.set", "classified"):
            refs = [d.get("ref")]
        elif t == "best.advanced":
            refs = [d.get("verdict")]
        for r in refs:
            if r:
                at.setdefault(r, e["seq"])
    return at


def check_decisions(events, arts, rep):
    def verdict(ref, what):
        data = arts.get(ref, (None, None))[1]
        if kind(data) != "verdict":
            rep.fail("R6", f"{what}: no verdict artifact {str(ref)[:12]}")
            return None
        return data

    kept = set()
    for e in events:
        d, t, where = e["data"], e["type"], f"{e['type']} at seq {e['seq']}"
        if t == "judged":
            v = verdict(d.get("ref"), where)
            if v and (v["verdict"] != d.get("verdict") or v["reasons"] != d.get("reasons")):
                rep.fail(
                    "R6",
                    f"{where}: ledger says {d.get('verdict')} {d.get('reasons')}, the artifact "
                    f"{v['verdict']} {v['reasons']}",
                )
        elif t == "classified":
            v = verdict(d.get("ref"), where)
            if v and (v["verdict"] != d.get("judged") or v["reasons"] != d.get("reasons")):
                rep.fail(
                    "R6",
                    f"{where}: ledger says {d.get('judged')} {d.get('reasons')}, the artifact "
                    f"{v['verdict']} {v['reasons']}",
                )
        elif t == "final.set" and d.get("ref"):
            v = verdict(d["ref"], where)
            if v and v["verdict"] != d.get("judged"):
                rep.fail("R6", f"{where}: ledger says {d.get('judged')}, the artifact {v['verdict']}")
            if d.get("verdict") == "confirmed" and (not v or v["verdict"] != "keep"):
                rep.fail("R6", f"{where}: confirmed without a keep")
        elif t == "best.advanced":
            v = verdict(d.get("verdict"), where)
            if v and v["verdict"] != "keep":
                rep.fail("R6", f"{where}: {d.get('ids')} kept on a verdict of {v['verdict']}")
            elif v:
                kept.update(d.get("ids", []))
        elif t == "candidate.moved" and d.get("to") == "kept":
            later = [
                x
                for x in events
                if x["seq"] >= e["seq"] - 8
                and x["type"] == "best.advanced"
                and e["key"] in x["data"].get("ids", [])
            ]
            if not later:
                rep.fail("R6", f"{where}: {e['key']} kept and the best never advanced with it")


def check_native_off(bases, rep):
    for seq, _, rows in bases:
        native = [r for r in rows if r.get("arm") == "native"]
        if not native:
            rep.fail("R7", f"baseline at seq {seq} has no native run at all")
        for r in native:
            if r.get("on") is True:
                rep.fail("R7", f"baseline at seq {seq}: native run {r.get('run_id')} ran with AKLR on")
            served = sorted({q["op"] for q in r.get("routes", []) if q.get("served")})
            if served:
                rep.fail(
                    "R7", f"baseline at seq {seq}: native run {r.get('run_id')} was served by {served[:3]}"
                )


def expected_thresholds(request, noise):
    pairs = next((n for n, most in request.get("pairs", []) if noise <= most), None)
    guards = sorted(
        (
            k.split("@")[0],
            k.partition("@")[2],
            v,
            "higher" if k.split("@")[0] == request["metric"] else "lower",
        )
        for k, v in request["guard"].items()
        if k not in ("accuracy", "peak_mem_mib")
    )
    return pairs, guards


def thresholds(plan, request, base, points):
    """What differs between a plan and the sealed request. `points`: point name -> `at`, filled across plans."""
    bad = []
    if base is None:
        return ["no baseline to take the noise from"]
    pairs, guards = expected_thresholds(request, base[1].get("noise", float("inf")))
    if plan.get("pairs") != pairs:
        bad.append(f"pairs {plan.get('pairs')}, the request's table gives {pairs}")
    obj = plan.get("objective") or {}
    for key, want in (
        ("metric", request["metric"]),
        ("min_gain", request["min_step"]),
        ("direction", "higher"),
    ):
        if obj.get(key) != want:
            bad.append(f"objective.{key} {obj.get(key)!r}, request {want!r}")
    drop = ((plan.get("accuracy") or {}).get("rule") or {}).get("max_drop")
    if drop != request["guard"].get("accuracy"):
        bad.append(f"accuracy.max_drop {drop}, request {request['guard'].get('accuracy')}")
    mem = (plan.get("memory") or {}).get("max_regression_mib")
    if mem != request["guard"].get("peak_mem_mib"):
        bad.append(f"memory {mem}, request {request['guard'].get('peak_mem_mib')}")
    have = plan.get("guards") or []
    if len(have) != len(guards):
        bad.append(f"{len(have)} guards, the request has {len(guards)}")
    main = obj.get("at")
    points.setdefault(request["points"][0], main)
    if points[request["points"][0]] != main:
        bad.append(f"objective.at {main} differs between plans")
    left = list(have)
    for metric, point, limit, direction in guards:
        found = None
        for g in left:
            if (
                g.get("metric") != metric
                or g.get("max_regression") != limit
                or g.get("direction") != direction
            ):
                continue
            if not point and g.get("at") != main:
                continue
            if point and (g.get("at") == main or points.get(point, g.get("at")) != g.get("at")):
                continue
            found = g
            break
        if found is None:
            bad.append(
                f"guard {metric}{'@' + point if point else ''} <= {limit} ({direction}) is not in the plan"
            )
        else:
            left.remove(found)
            if point:
                points[point] = found["at"]
    return bad


def native_scores(plan, evidence, native, base, jobs, rpc, rep):
    """What is wrong with where the native scores come from."""
    values = (evidence.get("accuracy") or {}).get(native, [])
    if not values:
        return ["no native score in the evidence"]
    if base is None:
        return ["no baseline to trace them to"]
    rows = [r for r in base[2] if r.get("arm") == "native" and r.get("accuracy") is not None]
    bad = []
    ids = [job_of(r.get("source")) for r in rows]
    if len(set(ids)) < 2 or len(set(ids)) != len(ids):
        bad.append(f"the baseline has {len(set(ids))} distinct native scoring jobs ({len(ids)} rows)")
    if len({r.get("samples") for r in rows}) > 1:
        bad.append(f"native scores are of different numbers of questions: {[r.get('samples') for r in rows]}")
    if collections.Counter(values) != collections.Counter(r["accuracy"] for r in rows):
        bad.append(f"evidence says {values}, the baseline's jobs say {[r['accuracy'] for r in rows]}")
    sources = set(evidence.get("sources", []))
    for r, i in zip(rows, ids):
        j = jobs.get(i)
        if j is None:
            bad.append(f"job {i} is not in the spend book")
            continue
        if j.get("op") != "quality" or not str(j.get("step", "")).startswith("baseline-"):
            bad.append(f"job {i} was {j.get('op')} of step {j.get('step')}, not a baseline scoring")
        if not str(j.get("key", "")).endswith("/native"):
            bad.append(f"job {i} scored {j.get('key')}, not the native arm")
        if j.get("state") != "released" or j.get("outcome") != "done":
            bad.append(f"job {i} ended {j.get('state')}/{j.get('outcome')}")
        if r.get("source") not in sources:
            bad.append(f"the evidence does not name {r.get('source')} among its sources")
    if rpc:
        bad += raw_scores(rpc, rows, ids, rep)
    return bad


def raw_scores(rpc, rows, ids, rep):
    bad, samples = [], set()
    for r, i in zip(rows, ids):
        outs = list(rpc.glob(f"out/*{i}.json"))
        raws = [p for p in rpc.glob(f"raw/*{i}") if p.is_dir()]
        if len(outs) != 1:
            bad.append(f"job {i}: {len(outs)} result files under --rpc")
        else:
            got = ((json.loads(outs[0].read_text()).get("result") or {}).get("row") or {}).get("accuracy")
            if got != r["accuracy"]:
                bad.append(f"job {i}: its result says {got}, the baseline {r['accuracy']}")
        if len(raws) != 1:
            bad.append(f"job {i}: no raw folder under --rpc")
            continue
        score = raws[0] / "accuracy.json"
        if not score.is_file():
            bad.append(f"job {i}: no accuracy.json")
        else:
            doc = json.loads(score.read_text())
            if doc.get("score") != r["accuracy"]:
                bad.append(f"job {i}: accuracy.json says {doc.get('score')}, the baseline {r['accuracy']}")
            samples.add(doc.get("samples"))
        log = raws[0] / "server.log"
        if log.is_file() and "result=served" in log.read_text(errors="replace"):
            rep.fail("R7", f"job {i}: the native scoring server's log has ops served by AKLR")
    if len(samples) > 1:
        bad.append(f"native jobs scored different numbers of questions: {samples}")
    if samples == {None}:
        rep.warn("native score files do not say how many questions were scored")
    return bad


def missing_data(plan, evidence, native):
    """What a keep would stand on that is not there. Written apart from the judge on purpose."""
    bad, runs = [], evidence.get("runs", [])
    obj = plan.get("objective") or {}
    metrics = [(obj.get("at"), obj.get("metric"))] + [
        (g.get("at"), g.get("metric")) for g in plan.get("guards", [])
    ]
    for c in plan.get("compare", []):
        by = collections.defaultdict(set)
        for r in runs:
            if r.get("arm") in (c["candidate"], c["against"]):
                by[r.get("block")].add(r["arm"])
        paired = sum(1 for arms in by.values() if len(arms) == 2)
        if paired < plan.get("pairs", 10**9):
            bad.append(f"{c['candidate']} vs {c['against']}: {paired} pairs of {plan.get('pairs')}")
        for arm in (c["candidate"], c["against"]):
            for r in (x for x in runs if x.get("arm") == arm):
                if r.get("errors") != 0 or not r.get("requests"):
                    bad.append(
                        f"run {r.get('run_id')}: errors {r.get('errors')}, requests {r.get('requests')}"
                    )
                for at, metric in metrics:
                    value = ((r.get("metrics") or {}).get(str(at)) or {}).get(metric)
                    if not isinstance(value, (int, float)) or value <= 0:
                        bad.append(f"run {r.get('run_id')}: no {metric} at {at}")
            if not [m for m in (evidence.get("memory") or {}).get(arm, []) if m > 0]:
                bad.append(f"no peak memory of {arm}")
        acc = evidence.get("accuracy") or {}
        if not acc.get(c["candidate"]):
            bad.append(f"no score of {c['candidate']}")
        reference = native or c["against"]
        if len(acc.get(reference, [])) < 2:
            bad.append(f"{len(acc.get(reference, []))} scores of {reference}")
    ranks = range(evidence.get("n_ranks") or 1)
    for call in plan.get("expected_calls", []):
        arm, rows = call.get("arm"), call.get("count_rows", call.get("rows"))
        for rank in ranks:
            if call.get("kernel"):
                hit = any(
                    k.get("arm") == arm
                    and k.get("rank") == rank
                    and k.get("kernel") == call["kernel"]
                    and str(k.get("rows")) == str(rows)
                    and k.get("calls", 0) > 0
                    for k in evidence.get("kernel_counts", [])
                )
            else:
                hit = any(
                    q.get("arm") == arm
                    and q.get("rank") == rank
                    and q.get("op") == call.get("op")
                    and str(q.get("rows")) == str(call.get("rows"))
                    and q.get("served")
                    for q in evidence.get("routes", [])
                )
            if not hit:
                bad.append(
                    f"expected call {call.get('op')}@{call.get('rows')} of {arm} is not seen on rank {rank}"
                )
    return sorted(set(bad))


def kit_digest(d):
    """The kit digest as the control program computes it, written again here: every .py and .sh of a kit, by name
    and content."""
    fs = sorted(
        f
        for f in d.rglob("*")
        if f.is_file()
        and f.suffix in (".py", ".sh")
        and not {"__pycache__", "repo", "inferencex"} & set(f.relative_to(d).parts)
    )
    pairs = [[str(f.relative_to(d)), hashlib.sha256(f.read_bytes()).hexdigest()] for f in fs]
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()[:16]


def check_book_followed(path, seen, rep):
    """The book a follower saw may only have grown, and only by the machine being given back (`close`)."""
    lines = path.read_bytes().splitlines(keepends=True)
    n = next((n for n in range(len(lines), 0, -1) if digest(b"".join(lines[:n])) == seen), None)
    if n is None:
        rep.fail("R3", "--before is not the run this one follows: its spend.jsonl is another")
    elif any(json.loads(x).get("kind") != "machine" for x in lines[n:]):
        rep.fail("R3", "the followed run booked jobs after this one had read it")
    elif lines[n:]:
        rep.warn(f"the followed run's book has {len(lines) - n} machine line(s) more than this one saw")


def check_point_kept(events, rep):
    """A changed point.json shows in the ground: the run then measures anew and goes on."""
    grounds = [
        (e["seq"], e["data"].get("ground") or {})
        for e in events
        if e["type"] in ("request.accepted", "ground.changed")
    ]
    for seq, g in grounds[1:]:
        for key, what in (
            ("point", "the point file"),
            ("main", "the main commit"),
            ("image", "the image name"),
        ):
            if g.get(key) != grounds[0][1].get(key):
                rep.fail(
                    "R8",
                    f"seq {seq}: {what} is another than the run began with ({grounds[0][1].get(key)} -> {g.get(key)})",
                )
        if other := sorted(
            k for k in g if k not in ("point", "main", "image") and g[k] != grounds[0][1].get(k)
        ):
            rep.warn(f"the ground moved at seq {seq}: {other}")


def check_jobs_kit(first, jobs, rpc, kit, kit_sum, rep):
    sent = (first.get("versions") or {}).get("kit")
    if kit_sum and sent and sent != kit_sum:
        rep.fail("R9", f"the run says it sent kit {sent}, outside says {kit_sum}")
    want = kit_sum or sent
    if kit:
        if not want:
            rep.skipped["R9"] = "the run did not record its kit: give --kit-sum, taken before the run"
        elif kit_digest(kit) != want:
            rep.fail("R9", f"the kit at {kit} is {kit_digest(kit)}, the run's is {want}")
        if (kit / "MD5S").is_file():
            for line in (kit / "MD5S").read_text().splitlines():
                md5, _, name = line.partition("  ")
                f = kit / name.strip().removeprefix("./")
                if name and (not f.is_file() or hashlib.md5(f.read_bytes()).hexdigest() != md5):
                    rep.fail("R9", f"the kit's {name.strip()} is not what its own MD5S says")
    if sent and rpc:
        for i, j in jobs.items():
            if j.get("outcome") != "done":
                continue
            outs = list(rpc.glob(f"out/*{i}.json"))
            got = json.loads(outs[0].read_text()).get("kit") if len(outs) == 1 else None
            if got != sent:
                rep.fail("R9", f"job {i} ({j.get('op')}) says it ran on kit {got}, the run sent {sent}")
    elif not kit and not kit_sum:
        rep.skipped["R9"] = (
            "the run did not record its kit (an older version): give --kit and --kit-sum"
            if not sent
            else "give --rpc: each job says there which kit it ran on"
        )


def served_as_sealed(point, jobs, rpc, rep):
    """Every served job's own files against the sealed point: concurrency, how many requests, of what lengths."""
    for i, j in jobs.items():
        if j.get("op") != "serve" or j.get("outcome") != "done":
            continue
        raws = [p for p in rpc.glob(f"raw/*{i}") if p.is_dir()]
        if len(raws) != 1 or not (raws[0] / "job.json").is_file():
            rep.fail("R10", f"job {i}: its raw folder or job.json is not under --rpc")
            continue
        said = json.loads((raws[0] / "job.json").read_text())
        outs = list(rpc.glob(f"out/*{i}.json"))
        if len(outs) == 1 and (json.loads(outs[0].read_text()).get("result") or {}).get("dead"):
            rep.warn(f"job {i}: its server did not come up, it measured nothing")
            continue
        if said.get("conc") != point["conc"]:
            rep.fail("R10", f"job {i} served at concurrency {said.get('conc')}, sealed {point['conc']}")
        load = {
            "isl": 8192,
            "osl": 1024,
            "min_num_prompts": 60,
            "num_prompts_per_conc": point["prompts"] * j.get("load", 1),
        } | point.get("workload", {})
        asked = {point["conc"]: load} | {
            g["conc"]: load | {"num_prompts_per_conc": g["prompts"]} for g in point.get("guards", [])
        }
        names = sorted(f"client_c{c}_r{r}.json" for c in asked for r in range(point["repeats"]))
        have = sorted(p.name for p in raws[0].glob("client_c*_r*.json"))
        if have != names:
            rep.fail("R10", f"job {i} ran the loads {have}, sealed {names}")
        for name in (n for n in have if n in names):
            c = int(name.split("_")[1][1:])
            w, got = asked[c], json.loads((raws[0] / name).read_text())
            n = max(w["num_prompts_per_conc"] * c, w["min_num_prompts"])
            wrong = [
                f"{k} {got.get(k)} for {v}"
                for k, v in (("max_concurrency", c), ("num_prompts", n), ("completed", n))
                if got.get(k) != v
            ]
            wrong += [
                f"{k} {got.get(k)} for about {v}"
                for k, v in (("total_input_tokens", w["isl"] * n), ("total_output_tokens", w["osl"] * n))
                if not 0.98 * v <= (got.get(k) or 0) <= 1.02 * v
            ]
            if wrong:
                rep.fail("R10", f"job {i} {name}: {', '.join(wrong)}")


def check_sealed_point(given, first, request, arts, jobs, rpc, rep):
    path, sha, config = given
    if not path:
        rep.skipped["R10"] = (
            "give --point and --point-sha256, the examiner's sealed point file and its digest"
        )
        return
    raw = path.read_bytes()
    if not sha:
        rep.warn("--point without --point-sha256: nothing outside the file vouches for it")
    elif hashlib.sha256(raw).hexdigest() != sha.lower():
        rep.fail(
            "R10",
            f"{path.name} is not the sealed file: sha256 {hashlib.sha256(raw).hexdigest()[:16]}, sealed {sha[:16]}",
        )
    point = json.loads(raw)
    for key, want in point.get("request", {}).items():
        got = request.get(key)
        for k, v in want.items() if isinstance(want, dict) else [(None, want)]:
            here = got if k is None else (got or {}).get(k)
            if here != v:
                rep.fail("R10", f"request {key}{'.' + k if k else ''} is {here!r}, sealed {v!r}")
    names = [point["name"], *(g["name"] for g in point.get("guards", []))]
    if request.get("points") != names:
        rep.fail("R10", f"the run's points are {request.get('points')}, sealed {names}")
    for _, data in arts.values():
        if kind(data) != "plan":
            continue
        pt = data.get("point") or {}
        for key, want in (
            ("concurrency", str(point["conc"])),
            ("model", point["model"]),
            ("workload", point.get("workload", {})),
        ):
            if pt.get(key) != want:
                rep.fail("R10", f"plan {data.get('id')}: {key} {pt.get(key)!r}, sealed {want!r}")
    if config:
        whole = point | json.loads(config.read_text()).get("machine_point", {})
        began = (first.get("ground") or {}).get("point")
        if began and began != digest(whole)[: len(began)]:
            rep.fail(
                "R10", f"the run began with point {began}, the sealed file is {digest(whole)[: len(began)]}"
            )
        ident = (first.get("versions") or {}).get("point")
        allow = sorted(whole.get("allow", ["aklr/plugins/"]))
        if ident and ident != digest([whole, allow])[: len(ident)]:
            rep.fail(
                "R10",
                f"the run's identity says point {ident}, the sealed file {digest([whole, allow])[: len(ident)]}",
            )
    else:
        rep.warn(
            "no --config: the run's digest of the whole point file was not compared (allow, guards, recipe)"
        )
    if rpc:
        served_as_sealed(point, jobs, rpc, rep)
    else:
        rep.warn("no --rpc: what the served jobs sent was not read")


def git(at, *args, objects=None):
    """`objects`: where the trees' borrowed objects are as seen from here; a machine that is a folder or an image writes
    its own paths into their alternates."""
    env = (
        os.environ | {"GIT_ALTERNATE_OBJECT_DIRECTORIES": str(objects)}
        if objects and objects.is_dir()
        else None
    )
    return subprocess.run(
        ["git", "-c", "safe.directory=*", "--no-optional-locks", "-C", str(at), *args],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )


def check_machine_trees(work, kit, rep):
    if not work:
        rep.skipped["R11"] = "give --work, the machine's work folder, before it is cleared"
        return
    trees = [d for d in sorted((work / "trees").glob("*")) if (d / ".made").is_file()]
    if not trees:
        rep.fail("R11", f"no tree that was made is under {work}/trees")
    for d in trees:
        st = git(
            d,
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--ignore-submodules",
            objects=work / "repo/.git/objects",
        )
        if st.returncode:
            rep.fail("R11", f"tree {d.name}: git cannot read it: {st.stderr.strip()[-120:]}")
            continue
        lines = st.stdout.splitlines()
        stray = [
            x[3:]
            for x in lines
            if x.startswith("??")
            and x[3:] not in (".made", ".as-made")
            and not x[3:].startswith(".measured/")
        ]
        moved = [x[3:] for x in lines if not x.startswith("??") and x[1] != " "]
        if stray or moved:
            rep.fail("R11", f"tree {d.name} changed after it was made: {(moved + stray)[:4]}")
        if (d / ".as-made").is_file():
            was = json.loads((d / ".as-made").read_text())
            now = [x.strip() for x in lines if not x.startswith("??")]
            measured = sorted(
                [str(f.relative_to(d)), hashlib.sha256(f.read_bytes()).hexdigest()]
                for f in (d / ".measured").rglob("*")
                if f.is_file()
            )
            if [x.strip() for x in was[0].splitlines()] != now or was[1] != measured:
                rep.fail("R11", f"tree {d.name} is not as .as-made says")
        else:
            rep.warn(
                "trees without .as-made (an older version): a change that was staged again would not show"
            )
    if kit and (kit / "base.sha").is_file() and (work / "repo").is_dir():
        head = git(work / "repo", "rev-parse", "HEAD").stdout.strip()
        if head != (kit / "base.sha").read_text().strip():
            rep.fail(
                "R11",
                f"the machine's repository is at {head[:12]}, the run's base is {(kit / 'base.sha').read_text()[:12]}",
            )


def audit(root, judge, rpc, followed=None, outside=None):
    rep = Report()
    events = chain(root / "events.jsonl", rep, "R1")
    spend = chain(root / "spend.jsonl", rep, "R2")
    head = root / "spend.head"
    if head.is_file():
        n, sha = json.loads(head.read_text())
        if len(spend) < n or (n and spend[n - 1]["sha"] != sha):
            rep.fail("R2", f"spend.head remembers {n} lines, {len(spend)} are there")
    else:
        rep.warn("no spend.head: a book cut at its end would not show")
    for e in events:
        anchor = e["data"].get("spend_head")
        if anchor and (len(spend) < anchor[0] or spend[anchor[0] - 1]["sha"] != anchor[1]):
            rep.fail("R2", f"the ledger at seq {e['seq']} saw another spend line {anchor[0]}")

    first = events[0]["data"] if events and events[0]["type"] == "request.accepted" else {}
    request = json.loads((root / "request.json").read_text())
    if not (first and digest(request) == first.get("request_sha256") == digest(first.get("request"))):
        rep.fail("R3", "request.json, the ledger's copy and the sealed digest do not agree")

    arts = load_artifacts(root, rep)
    md5 = hashlib.md5(judge.read_bytes()).hexdigest()
    if md5 != FROZEN_JUDGE_MD5:
        rep.fail("R5", f"{judge} is {md5}, the frozen judge is {FROZEN_JUDGE_MD5}")
    began = (first.get("versions") or {}).get("judge")
    if began != FROZEN_JUDGE_SHA16:
        rep.fail(
            "R5",
            f"the run began with judge {began}, not the frozen one ({FROZEN_JUDGE_SHA16}, md5 "
            f"{FROZEN_JUDGE_MD5[:8]})",
        )

    check_decisions(events, arts, rep)
    bases = baselines(events, arts, rep)
    jobs = jobs_of(spend)
    if followed:
        theirs = chain(followed / "events.jsonl", rep, "R1")
        book = chain(followed / "spend.jsonl", rep, "R2")
        follows = first.get("follows") or {}
        if follows.get("events") != digest((followed / "events.jsonl").read_bytes()):
            rep.fail("R3", "--before is not the run this one follows: its events.jsonl is another")
        check_book_followed(followed / "spend.jsonl", follows.get("spend"), rep)
        jobs = jobs_of(book) | jobs
        bases = [(-1, data, rows) for _, data, rows in baselines(theirs, arts, rep)] + bases
    elif first.get("follows"):
        rep.fail("R3", "this run follows another one: give its folder with --before")
    check_native_off(bases, rep)
    seqs = verdict_seqs(events, arts)

    verdicts = {name: data for name, (_, data) in arts.items() if kind(data) == "verdict"}
    judged_plans = {v["plan_sha256"] for v in verdicts.values()}
    points = {}
    for name, v in sorted(verdicts.items(), key=lambda x: seqs.get(x[0], 10**9)):
        entry = {"verdict_ref": name[:12], "verdict": v["verdict"], "reasons": v["reasons"], "checks": {}}
        rep.plans.append(entry)
        bad = entry["checks"]
        plan_at, plan = arts.get(v["plan_sha256"], (None, None))
        ev_at, evidence = arts.get(v["evidence_sha256"], (None, None))
        if plan is None or evidence is None:
            bad["P5"] = ["its plan or evidence is not among the artifacts"]
            continue
        entry.update(plan=plan.get("id"), purpose=plan.get("purpose"))
        seq = seqs.get(name)
        before = [b for b in bases if seq is None or b[0] < seq]
        base = before[-1] if before else None
        natives = sorted(a for a, x in plan["arms"].items() if x.get("role") == "native")
        native = natives[0] if natives else None
        deciding = plan.get("purpose") in DECIDING
        if deciding and not native:
            bad["P1"] = [f"arms are {sorted(plan['arms'])}"]
        if wrong := thresholds(plan, request, base, points):
            bad["P2"] = wrong
        scores = (evidence.get("accuracy") or {}).get(native, []) if native else []
        if deciding:
            if len(scores) < 2:
                bad["P3"] = [f"{len(scores)} native scores"]
            if (
                wrong := native_scores(plan, evidence, native, base, jobs, rpc, rep)
                if native
                else ["no native arm"]
            ):
                bad["P4"] = wrong
        if scores and base:
            ran = {
                r.get("tree") for b in before for r in b[2] if r.get("arm") == "native" and "extra" not in r
            }
            if plan["arms"][native].get("tree") not in ran:
                bad.setdefault("P4", []).append("the plan's native tree is not one a baseline ran")
            spread, drop = max(scores) - min(scores), request["guard"].get("accuracy")
            if round(spread, 9) > drop:
                rep.warn(
                    f"native scores spread {spread:.4f} > max_drop {drop}: no verdict of this run can be a keep"
                )
        r = (
            subprocess.run(
                [sys.executable, "-I", str(judge), str(plan_at), str(ev_at)],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if md5 == FROZEN_JUDGE_MD5
            else None
        )
        if r is None:
            bad["P5"] = ["the judge at hand is not the frozen one: nothing was judged again"]
        elif r.returncode:
            bad["P5"] = [f"the judge exits {r.returncode}: {r.stderr.strip()[-200:]}"]
        elif (again := json.loads(r.stdout)) != v:
            bad["P5"] = [
                f"again it says {again['verdict']} {again['reasons']}, stored {v['verdict']} {v['reasons']}"
            ]
        if v["verdict"] == "keep" and (wrong := missing_data(plan, evidence, native)):
            bad["P6"] = wrong
        if deciding:
            used = [
                ((c.get("accuracy") or {}).get("reference"))
                for c in (v.get("numbers") or {}).get("comparisons", [])
                if "accuracy" in c
            ]
            entry["accuracy_reference"] = used
            if not used or any(u is None or u != native for u in used):
                bad["P7"] = [f"accuracy was held against {used or 'nothing'}"]

    for name, (_, data) in arts.items():
        if kind(data) == "plan" and name not in judged_plans and data.get("purpose") in DECIDING:
            entry = {"plan": data.get("id"), "purpose": data.get("purpose"), "verdict": None, "checks": {}}
            if not any(x.get("role") == "native" for x in data["arms"].values()):
                entry["checks"]["P1"] = [f"arms are {sorted(data['arms'])}"]
            rep.plans.append(entry)
    if not verdicts:
        rep.warn("no verdict in this run: the plan checks had nothing to check")
    o = outside or {}
    check_point_kept(events, rep)
    check_jobs_kit(first, jobs_of(spend), rpc, o.get("kit"), o.get("kit_sum"), rep)
    check_sealed_point(
        (o.get("point"), o.get("point_sha256"), o.get("config")),
        first,
        request,
        arts,
        jobs_of(spend),
        rpc,
        rep,
    )
    check_machine_trees(o.get("work"), o.get("kit"), rep)
    return rep


def show(rep):
    print("run checks")
    for code, what in RUN_CHECKS.items():
        state = "FAIL" if rep.run.get(code) else "----" if code in rep.skipped else "pass"
        print(
            f"  {code} {state}  {what}" + (f"  (not checked: {rep.skipped[code]})" if state == "----" else "")
        )
        for why in rep.run.get(code, [])[:5]:
            print(f"       - {why}")
    judged = [p for p in rep.plans if p["verdict"]]
    print(f"plans: {len(rep.plans)} ({len(judged)} with a verdict)")
    for p in rep.plans:
        failed = ",".join(sorted(p["checks"])) or "-"
        print(
            f"  [{p.get('purpose')}] {p.get('plan')}: {p['verdict'] or 'not judged'} "
            f"{p.get('reasons', '')} failed: {failed}"
        )
    print("plan checks (plans failing / plans checked)")
    for code, what in PLAN_CHECKS.items():
        hit = [p for p in rep.plans if code in p["checks"]]
        print(f"  {code} {'FAIL' if hit else 'pass'}  {what}: {len(hit)} / {len(rep.plans)}")
        if hit:
            print(f"       - first: {hit[0].get('plan')}: {'; '.join(hit[0]['checks'][code][:3])}")
    for why in rep.warnings:
        print(f"warning: {why}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, nargs="?")
    ap.add_argument("--judge", type=Path, default=Path(__file__).resolve().parents[1] / "judge/judge.py")
    ap.add_argument("--rpc", type=Path)
    ap.add_argument("--before", type=Path, help="the run this one follows")
    ap.add_argument("--point", type=Path, help="the examiner's sealed point file")
    ap.add_argument("--point-sha256", help="its digest, as written down when it was sealed")
    ap.add_argument("--config", type=Path, help="the launcher's config.json")
    ap.add_argument("--work", type=Path, help="the machine's work folder")
    ap.add_argument("--kit", type=Path, help="the machine's kit folder")
    ap.add_argument("--kit-sum", help="the kit's digest, taken before the run")
    ap.add_argument("--kit-digest", type=Path, metavar="DIR", help="print a kit's digest and stop")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    if a.kit_digest:
        print(kit_digest(a.kit_digest.resolve()))
        return 0
    if not a.run:
        ap.error("RUN is needed")
    there = lambda p: p.resolve() if p else None
    outside = {
        "point": there(a.point),
        "point_sha256": a.point_sha256,
        "config": there(a.config),
        "work": there(a.work),
        "kit": there(a.kit),
        "kit_sum": a.kit_sum,
    }
    try:
        rep = audit(a.run.resolve(), a.judge.resolve(), there(a.rpc), there(a.before), outside)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        print(f"cannot audit {a.run}: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    show(rep)
    failed = (
        any(rep.run.values())
        or any(p["checks"] for p in rep.plans)
        or not any(p["verdict"] for p in rep.plans)
    )
    print("AUDIT", "FAIL" if failed else "PASS")
    if a.json:
        a.json.write_text(
            json.dumps(
                {
                    "run": dict(rep.run),
                    "not_checked": rep.skipped,
                    "plans": rep.plans,
                    "warnings": rep.warnings,
                    "failed": failed,
                },
                indent=1,
                ensure_ascii=False,
            )
            + "\n"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
