#!/usr/bin/env python3
"""Count, from torch-profiler traces, how often each GPU kernel ran per step, and compare two arms.

    python3 -I trace_count.py count --arm off=rank0.json.gz [--arm off=...] --arm on=... \
        [--require NAME ...] [--plan plan.json] [--capture-sizes 7,14,...] --out counts.json
    python3 -I trace_count.py compare counts.json --base off --cand on [--layers 24,69,92] [--out report.md]

`count` writes `kernel_counts` in the layout of ../CONTRACT.md: one entry per arm, rank, phase, rows and kernel,
with `calls` over `steps` traced steps. A kernel absent from an arm is written as `calls: 0` wherever another arm (or
--require / the plan) names it, unless the trace cannot say (records it could not attribute), in which case no entry
is written and the reason is listed under `trace_checks`. `graph_launches_without_kernels` is the trace's count of
graph launches none of whose kernels the profiler recorded; above 0, a zero is not a zero.

The step parser is the repository's harness/scripts/op_census/trace.py.
Traces are read one at a time.
"""

import argparse
import collections
import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def upstream():
    spec = importlib.util.spec_from_file_location(
        "op_census_trace", HERE.parents[1] / "op_census" / "trace.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def rank_of(path, events_meta):
    info = events_meta.get("distributedInfo") or {}
    if isinstance(info.get("rank"), int):
        return info["rank"]
    m = re.search(r"(?:rank|TP-?)(\d+)", Path(path).name)
    if not m:
        raise SystemExit(f"{path}: no rank in the trace's metadata or its file name")
    return int(m[1])


def read(trace_module, path):
    """(events, metadata) of one trace file."""
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        data = json.loads(f.read())
    if isinstance(data, list):
        return data, {}
    return data.pop("traceEvents"), data


def short(name):
    """A kernel's symbol, shortened for a table."""
    return name.replace("void ", "").replace("(anonymous namespace)::", "")[:90]


def bucket(tokens, sizes):
    """The rows the graph of a step of ``tokens`` tokens sees: the smallest capture size holding them."""
    for size in sizes:
        if size >= tokens:
            return size
    return tokens


def kernel_counts(specs, required=(), sizes=()):
    """(kernel_counts entries, a check record a trace, required names no trace has) of [(arm, trace path), ...]."""
    trace = upstream()
    sizes, required = sorted(sizes), set(required)
    calls = collections.Counter()  # (arm, rank, phase, rows, kernel)
    steps = collections.Counter()  # (arm, rank, phase, rows)
    durs = collections.defaultdict(list)  # (arm, phase, rows, kernel)
    lost = collections.Counter()  # (arm, rank): graph launches without kernels
    loose = collections.defaultdict(set)  # (arm, rank): kernels seen outside every step
    checks = []
    for arm, path in specs:
        events, meta = read(trace, path)
        rank = rank_of(path, meta)
        parsed = trace.analyse(events)
        del events
        if not parsed.steps:
            raise SystemExit(
                f"{path}: no step annotation (step[...] or execute_context_...), nothing to count per step"
            )
        lost[arm, rank] += parsed.graph_launches_empty
        outside = [a[1] for a in (*parsed.unmatched, *parsed.no_step) if a[0] == "kernel"]
        loose[arm, rank].update(outside)
        kept = 0
        for step in parsed.steps:
            if step.phase == "idle":
                continue
            # SGLang's speculative steps (DRAFT, VERIFY) carry no token count: they are grouped by stage and batch size
            # the capture sizes are what graphs pad to: tokens for vLLM, the batch for SGLang, whose prefill
            # runs eager; a plain SGLang decode step is one token a request, so its batch is its row count
            sglang = step.framework == "sglang"
            if step.tokens:
                rows = step.tokens if sglang else bucket(step.tokens, sizes)
            else:
                batch = bucket(step.bs, sizes)
                rows = batch if step.stage == "DECODE" else f"{step.stage} bs={batch}"
            kernels = [(a[1], a[3]) for a in step.activities if a[0] == "kernel"]
            if not kernels:
                continue  # a span with no GPU work: not a step that ran on the device
            kept += 1
            steps[arm, rank, step.phase, rows] += 1
            for name, dur in kernels:
                name = name.removesuffix(".kd")
                calls[arm, rank, step.phase, rows, name] += 1
                durs[arm, step.phase, rows, name].append(dur)
        unplaced = sorted({x.removesuffix(".kd") for x in outside})
        checks.append(
            {
                "arm": arm,
                "rank": rank,
                "trace": str(path),
                "steps_counted": kept,
                "graph_launches": parsed.graph_launches,
                "graph_launches_without_kernels": parsed.graph_launches_empty,
                "steps_after_last_record": parsed.steps_after_last_record,
                "kernel_records_outside_steps": len(outside),
                "kernels_outside_steps": unplaced,
            }
        )
        print(
            f"{arm} rank {rank}: {kept} steps, {parsed.graph_launches_empty} empty graph launches, "
            f"{len(outside)} kernel records outside steps ({path})",
            file=sys.stderr,
        )
    # the names a (phase, rows) must speak of: what any arm ran there, and what the plan asks about
    named = collections.defaultdict(set)
    for (_, _, phase, rows, name), _n in calls.items():
        named[phase, rows].add(name)
    required = {r.removesuffix(".kd") for r in required}
    # a required name no trace has, but which is part of names it does have (FlyDSL suffixes its symbols: f_0), is a
    # mis-spelt symbol rather than a kernel that did not run: no zero is written for it
    seen_names = {name for (*_, name) in calls} | {x.removesuffix(".kd") for s in loose.values() for x in s}
    unresolved = {r: sorted(n for n in seen_names if r in n)[:8] for r in required - seen_names}
    unresolved = {r: m for r, m in unresolved.items() if m}
    for r, matches in sorted(unresolved.items()):
        print(
            f"WARNING: no kernel is named {r!r}; did you mean one of {matches}? No zero written for it",
            file=sys.stderr,
        )
    required -= set(unresolved)
    out = []
    for (arm, rank, phase, rows), n_steps in sorted(steps.items(), key=str):
        for name in sorted(named[phase, rows] | required):
            n = calls.get((arm, rank, phase, rows, name), 0)
            if n == 0 and any(name == x.removesuffix(".kd") for x in loose[arm, rank]):
                continue  # it ran somewhere the trace cannot place: a zero would be a guess
            entry = {
                "arm": arm,
                "rank": rank,
                "phase": phase,
                "rows": rows,
                "kernel": name,
                "calls": n,
                "steps": n_steps,
                "graph_launches_without_kernels": lost[arm, rank],
            }
            seen = durs.get((arm, phase, rows, name))
            if seen:
                entry["p50_us"] = round(statistics.median(seen), 2)
            out.append(entry)
    return out, checks, unresolved


def count(args):
    specs = []
    for spec in args.arm:
        arm, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--arm takes NAME=TRACE, got {spec!r}")
        specs.append((arm, path))
    required = set(args.require)
    if args.plan:
        for call in json.loads(Path(args.plan).read_text()).get("expected_calls", []):
            if call.get("kernel"):
                required.add(call["kernel"])
            required.update(call.get("displaces") or [])
    sizes = [int(x) for x in args.capture_sizes.split(",")] if args.capture_sizes else []
    out, checks, unresolved = kernel_counts(specs, required, sizes)
    sources = [str(Path(path).resolve()) for _, path in specs]
    doc = {"kernel_counts": out, "trace_checks": checks, "unresolved_names": unresolved, "sources": sources}
    Path(args.out).write_text(json.dumps(doc, indent=0))
    print(f"{len(out)} entries -> {args.out}", file=sys.stderr)


def compare(args):
    doc = json.loads(Path(args.counts).read_text())
    layers = sorted(int(x) for x in args.layers.split(",")) if args.layers else []
    table = collections.defaultdict(dict)  # (phase, rows) -> {(arm, kernel): [(calls/steps, p50)] over ranks}
    steps = collections.defaultdict(dict)  # (phase, rows) -> {arm: {rank: steps}}
    for e in doc["kernel_counts"]:
        key = e["phase"], e["rows"]
        table[key].setdefault((e["arm"], e["kernel"]), []).append((e["calls"] / e["steps"], e.get("p50_us")))
        steps[key].setdefault(e["arm"], {})[e["rank"]] = e["steps"]
    lossy = [c for c in doc["trace_checks"] if c["graph_launches_without_kernels"]]
    out = [f"# {args.base} → {args.cand}: difference in kernel calls per step", ""]
    if lossy:
        out.append(
            "**Some graph launches recorded no kernel at all ("
            + ", ".join(
                f"{c['arm']} rank {c['rank']}: {c['graph_launches_without_kernels']}/{c['graph_launches']}"
                for c in lossy
            )
            + "): a 0 below is not a 0.**"
        )
        out.append("")
    one_side = []
    for key in sorted(table, key=str):
        arms = steps[key]
        if args.base not in arms or args.cand not in arms:
            one_side.append((key, {a: sum(r.values()) for a, r in arms.items()}))
            continue
        names = sorted({k for a, k in table[key] if a in (args.base, args.cand)})
        rows = []
        for name in names:
            b = table[key].get((args.base, name), [(0, None)])
            c = table[key].get((args.cand, name), [(0, None)])
            pb, pc = statistics.mean(x for x, _ in b), statistics.mean(x for x, _ in c)
            tb = statistics.median([t for _, t in b if t] or [0])
            tc = statistics.median([t for _, t in c if t] or [0])
            rows.append((name, pb, pc, pc - pb, tb, tc))
        phase, n_rows = key
        label = f"{n_rows} rows" if isinstance(n_rows, int) else n_rows
        out += [
            f"## {phase}, {label} ({args.base} {max(arms[args.base].values())} steps, "
            f"{args.cand} {max(arms[args.cand].values())} steps)",
            "",
        ]
        changed = [r for r in rows if abs(r[3]) > args.tolerance]
        same = len(rows) - len(changed)
        if not changed:
            out.append(
                "Both arms have the same kernel names and calls per step: **cannot tell** (either nothing is wired, or a "
                "kernel of the same name is, which the trace cannot separate)."
            )
            slower = [r for r in rows if r[4] and r[5] and abs(r[5] / r[4] - 1) > 0.15 and r[2] >= 1]
            for name, pb, pc, _d, tb, tc in slower[:6]:
                out.append(
                    f"- hint, not proof: `{short(name)}` {pc:g} calls a step, median duration {tb:g} → {tc:g} µs"
                )
            out.append("")
            continue
        out += [
            "Grouped by the difference in calls per step; new and old kernels on one line only match in count, which "
            "does not prove which replaced which.",
            "",
            "| calls a step | layers | new kernels | gone or fewer | same name, more |",
            "|--:|---|---|---|---|",
        ]
        groups = collections.defaultdict(lambda: ([], [], []))  # |delta| -> (new, fewer, same name more)
        for name, pb, pc, d, _tb, _tc in changed:
            new, fewer, more = groups[round(abs(d), 2)]
            if pb == 0:
                new.append(f"`{short(name)}`")
            elif d < 0:
                fewer.append(f"`{short(name)}`" + ("" if pc == 0 else f" ({pb:g}→{pc:g})"))
            else:
                more.append(f"`{short(name)}` ({pb:g}→{pc:g})")
        for d, cells in sorted(groups.items(), reverse=True):
            fit = "—"
            if layers:
                hits = [
                    f"{round(d / n)}×{n}"
                    for n in layers
                    if round(d / n) >= 1 and abs(d - round(d / n) * n) <= args.tolerance
                ]
                fit = ", ".join(hits) if hits else "no match"
            out.append(f"| {d:g} | {fit} | " + " | ".join("<br>".join(c) or "—" for c in cells) + " |")
        out += ["", f"The other {same} kernels are the same in both arms.", ""]
    if one_side:
        out += ["## Groups with steps in one arm only (not comparable)", ""]
        out += [f"- {p}, {r}: {', '.join(f'{a} {n} steps' for a, n in m.items())}" for (p, r), m in one_side]
    text = "\n".join(out) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    sys.stdout.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("--arm", action="append", required=True, metavar="NAME=TRACE")
    c.add_argument("--require", nargs="*", default=[], help="kernels to write as 0 where absent")
    c.add_argument("--plan", help="plan.json: its expected_calls kernels and displaces are required too")
    c.add_argument("--capture-sizes", help="graph capture sizes: rows are bucketed to them")
    c.add_argument("--out", required=True)
    m = sub.add_parser("compare")
    m.add_argument("counts")
    m.add_argument("--base", required=True)
    m.add_argument("--cand", required=True)
    m.add_argument("--layers", help="layer counts a difference should be a multiple of, comma-separated")
    m.add_argument(
        "--tolerance", type=float, default=0.5, help="calls a step below which two arms are the same"
    )
    m.add_argument("--out")
    args = parser.parse_args(argv)
    (count if args.cmd == "count" else compare)(args)


if __name__ == "__main__":
    main()
