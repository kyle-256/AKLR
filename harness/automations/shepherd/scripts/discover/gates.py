"""The two gates of a captured sample against its baseline, for SGLang and vLLM.

usage: gates.py <sglang|vllm> <timed decode trace> <captured server log> <baseline dir> <concurrency> \
         <capture manifest.json|-> <out.json>

1. interference: outside its profiling windows the captured server ran as fast as the baseline's servers, within MARK
   either way. Over it, the sample is not used. Log lines with at least LOADED_SHARE of the asked requests running are
   compared by tokens/s for one running request, like with like: a line whose interval held no prefill (vLLM: prompt
   throughput 0; SGLang: no "Prefill batch" line since the decode line before it) decides, when each side has ENOUGH of
   them. Lines that share their interval with prefill are recorded and decide nothing: how much of the interval the
   prefill took differs from line to line. With too few decode-only lines the client's time from one wave of requests
   to the next decides instead, again with ENOUGH on each side. The client's log has no clock time, so the waves a
   profiling window slowed cannot be left out of that median.
2. duration: the step period of the timed window against the baseline's latency of a token. SGLang: over MARK blocks.
   vLLM: recorded and does not block (its profiler lengthens an eager step). Either way the baseline's step time is
   written, and a share of a step is taken of that one, never of the profiled one.
A gate that cannot be compared says "not compared": it is not passed.

Where the manifest times the decode load (decode_loads), the interference section also gives the decode-only lines of
the two sides of the windows apart: from the load's start to the first window, and from the last decode window's export
to the load's stop.

prefill (no gate; the denominator of a prefill share): a vLLM prefill window holds single requests on an idle server, so
the capture also times the same requests with no profiler before it (prefill_reference.json beside the manifest, the
first request of each set not counted). The profiler is folded out of the window's step time by the two request times:
  prefill_denominator_ms = window_step_ms * reference_ttft_ms / window_ttft_ms
reference_spread is (longest - shortest) / median of the unprofiled requests, difference_to_window the denominator
against window_step_ms.
window_step_ms: in the used timed window (first rank), the median time from the start of a step that holds prompt
tokens to the start of the next such step. The requests go one after the other, and the engine annotates empty steps
while a request's kernels still run, so the next annotated step is not the end of the request's step. That needs one
prompt step per request; with another number (a chunked prompt) the section says "not compared".
*_ttft_ms: the median client time to the one output token. Where that cannot be had the field is left out and the
section says "not compared". An SGLang prefill window is a mixed batch under load, which a single idle request is not
like: its section says "not compared" and gives the profiled window's own step time (window_step_ms, from the start of
an EXTEND step to the next step's start). prefill_denominator_ms is written only where an unprofiled reference was used:
whoever packs a sample without it takes the window's time and says so.

Exit code: 0 the sample can be used; 3 a gate failed; 4 a gate could not be compared.
"""

import bisect
import calendar
import gzip
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

MARK = 0.10
# how a step's host annotation begins: SGLang's and vLLM's
STEPS = ("step[", "execute_context_")
# of the client's result, the first that every measured point holds
LATENCIES = ("median_itl_ms", "median_tpot_ms", "p90_tpot_ms")
# a log line counts when at least this part of the asked requests are running
LOADED_SHARE = 0.8
# the fewest lines of one kind, or wave times, a side's median is taken of
ENOUGH = 5
# a vLLM step that holds prompt tokens (the engine also annotates steps with nothing in them)
PROMPT_STEP = re.compile(r"execute_context_\d+\([1-9]\d*\)_")
# What one dispatch costs a server under AKLR_TRACE=op once its line is written, microseconds: a set lookup under a
# lock, timed on a CPU of the development host (0.44 served, 0.49 fallen back). The share of a step it takes is written
# into the record, and noted beside the step times where it is over TRACE_MARK.
TRACE_US = 0.49
TRACE_MARK = 0.005
TRACE_FRAME = re.compile(r"aklr/core/runtime/dispatch/_trace\.py\(\d+\): op$")
# the fewest requests, the first one not counted, a prefill time is taken of
REQUESTS = 5
LOADED = {
    "vllm": re.compile(
        r"(?P<at>\d\d-\d\d \d\d:\d\d:\d\d) .*prompt throughput: (?P<prompt>[0-9.]+) tokens/s, "
        r"Avg generation throughput: (?P<rate>[0-9.]+) tokens/s, Running: (?P<running>\d+) reqs"
    ),
    "sglang": re.compile(
        r"\[\d{4}-(?P<at>\d\d-\d\d \d\d:\d\d:\d\d).*Decode batch, #running-req: (?P<running>\d+),.*"
        r"gen throughput \(token/s\): (?P<rate>[0-9.]+)"
    ),
}
# a client's progress bar: requests done, requests asked, the time since the bar began
PROGRESS = re.compile(r" (\d+)/(\d+) \[((?:\d+:)?\d\d:\d\d)<")


def windows_of(manifest: str) -> list[tuple[float, float]]:
    """The profiling windows of a capture, UTC seconds, each with the log interval that can still hold its end."""
    if manifest == "-":
        return []
    spans = []
    for window in json.loads(Path(manifest).read_text()).get("windows", []):
        start, end = (
            calendar.timegm(time.strptime(window[name], "%Y-%m-%dT%H:%M:%SZ"))
            for name in ("started_at", "exported_at")
        )
        spans.append((start, end + 10))
    return spans


def epoch_of(stamp: str) -> int:
    return calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"))


def loaded_lines(framework: str, log: Path, concurrency: int, year: int):
    """(UTC seconds, whether prefill shared the line's interval, tokens/s for one running request) of every line with
    at least LOADED_SHARE of the asked requests running."""
    prefill = False
    for line in log.read_text(errors="replace").splitlines():
        if framework == "sglang" and "Prefill batch" in line:
            prefill = True
            continue
        found = LOADED[framework].search(line)
        if not found:
            continue
        shared = prefill if framework == "sglang" else float(found["prompt"]) > 0
        prefill = False
        running, rate = int(found["running"]), float(found["rate"])
        if running < LOADED_SHARE * concurrency or rate <= 0:
            continue
        at = calendar.timegm(time.strptime(f"{year}-{found['at']}", "%Y-%m-%d %H:%M:%S"))
        yield at, shared, rate / running


def rates_by_kind(framework: str, logs: list[Path], concurrency: int, windows: list) -> tuple[dict, int]:
    """(the lines' rates by kind, lines left out for a window)."""
    rates, left_out = {"decode_only": [], "with_prefill": []}, 0
    year = time.gmtime(windows[0][0] if windows else 0).tm_year
    for log in logs:
        for at, shared, rate in loaded_lines(framework, log, concurrency, year):
            if any(start <= at <= end for start, end in windows):
                left_out += 1
                continue
            rates["with_prefill" if shared else "decode_only"].append(rate)
    return rates, left_out


def judged(difference: float) -> dict:
    return {"difference": difference, "result": "fail" if abs(difference) > MARK else "pass"}


def lines_compared(captured: list, baseline: list) -> dict:
    record = {"captured_lines": len(captured), "baseline_lines": len(baseline), "result": "not compared"}
    if min(len(captured), len(baseline)) < ENOUGH:
        return record
    ours, theirs = statistics.median(captured), statistics.median(baseline)
    return (
        record
        | {"captured_tok_per_s_a_request": ours, "baseline_tok_per_s_a_request": theirs}
        | judged(ours / theirs - 1)
    )


def wave_times(log: Path, concurrency: int) -> list[int]:
    """Seconds from the first completion seen of one wave of requests to that of the next, in the progress of the
    client's main run: of its bars, the one with the most requests (the warm-up's is shorter)."""
    seen = PROGRESS.findall(log.read_text(errors="replace").replace("\r", "\n"))
    most = max((int(total) for _, total, _ in seen), default=0)
    first = {}
    for count, total, clock in seen:
        seconds = 0
        for part in clock.split(":"):
            seconds = 60 * seconds + int(part)
        if int(total) == most and int(count):
            wave = (int(count) - 1) // concurrency
            first[wave] = min(seconds, first.get(wave, seconds))
    return [first[wave + 1] - first[wave] for wave in sorted(first) if wave + 1 in first]


def waves_compared(manifest: str, base: str, concurrency: int) -> dict:
    record = {"result": "not compared"}
    if manifest == "-":
        return record | {"reason": "no capture manifest"}
    try:
        captured = wave_times(Path(manifest).parent / "client" / "client.log", concurrency)
        baseline = [
            seconds
            for log in sorted(Path(base).rglob(f"c{concurrency}/client.log"))
            for seconds in wave_times(log, concurrency)
        ]
    except OSError as error:
        return record | {"reason": f"{type(error).__name__}: {error}"}
    record |= {"captured_waves": len(captured), "baseline_waves": len(baseline)}
    if min(len(captured), len(baseline)) < ENOUGH:
        return record
    ours, theirs = statistics.median(captured), statistics.median(baseline)
    # a longer wave is a slower server: the difference is of speed, as for the lines
    return record | {"captured_wave_s": ours, "baseline_wave_s": theirs} | judged(theirs / ours - 1)


def segments_of(framework: str, log: Path, concurrency: int, manifest: str, baseline: float) -> dict:
    """The decode-only lines before the first window and after the last decode window, each against the baseline's."""
    document = json.loads(Path(manifest).read_text())
    loads, windows = document.get("decode_loads") or [], document.get("windows") or []
    decode = [window for window in windows if window["phase"] == "decode"]
    if not loads or not decode or "stopped_at" not in loads[-1]:
        return {}
    spans = {
        "before": (
            epoch_of(loads[0]["started_at"]),
            min(epoch_of(window["started_at"]) for window in windows),
        ),
        "after": (
            max(epoch_of(window["exported_at"]) for window in decode) + 10,
            epoch_of(loads[-1]["stopped_at"]),
        ),
    }
    lines = list(loaded_lines(framework, log, concurrency, time.gmtime(spans["before"][0]).tm_year))
    out = {}
    for name, (start, end) in spans.items():
        rates = [rate for at, shared, rate in lines if not shared and start <= at < end]
        rate = statistics.median(rates) if len(rates) >= ENOUGH else None
        out[name] = {
            "tok_per_s_a_request": rate,
            "lines": len(rates),
            "difference": None if rate is None else rate / baseline - 1,
        }
    return out


def step_period_ms(trace: str) -> tuple[float, int]:
    """The median time from one step's start to the next one's, and how many steps there are."""
    with gzip.open(trace, "rt") as file:
        events = json.load(file)["traceEvents"]
    starts = sorted(
        event["ts"]
        for event in events
        if event.get("cat") == "user_annotation" and str(event.get("name", "")).startswith(STEPS)
    )
    if len(starts) < 2:
        raise ValueError(f"{len(starts)} step annotations")
    return statistics.median(b - a for a, b in zip(starts, starts[1:])) / 1000, len(starts)


def periods_of(events, wanted) -> list[float]:
    """Milliseconds from each wanted step's start to the start of the step annotated after it."""
    steps = sorted(
        (event["ts"], bool(wanted(str(event.get("name", "")))))
        for event in events
        if event.get("cat") == "user_annotation" and str(event.get("name", "")).startswith(STEPS)
    )
    return [(after[0] - step[0]) / 1000 for step, after in zip(steps, steps[1:]) if step[1]]


def prompt_periods(events) -> tuple[list[float], int]:
    """(milliseconds from each prompt step's start to the next prompt step's, the number of prompt steps)."""
    starts = sorted(
        event["ts"]
        for event in events
        if event.get("cat") == "user_annotation" and PROMPT_STEP.match(str(event.get("name", "")))
    )
    return [(after - start) / 1000 for start, after in zip(starts, starts[1:])], len(starts)


def baseline_ms(base: str, concurrency: int) -> tuple[str, float]:
    results = [
        json.loads(path.read_text()) for path in sorted(Path(base).rglob(f"c{concurrency}/result.json"))
    ]
    if not results:
        raise ValueError("no measured point")
    for name in LATENCIES:
        values = [result.get(name) for result in results]
        # a time no token can take is not another metric's to stand in for: the step time would be of it
        if any(v is not None and not (type(v) in (int, float) and 0 < v < math.inf) for v in values):
            raise ValueError(f"a measured point's {name} is no positive number")
        if all(v is not None for v in values):
            return name, statistics.median(values)
    raise ValueError("the client's result holds no latency of a token")


def interference(framework, log, base, concurrency, manifest) -> dict:
    record = {"mark": MARK, "result": "not compared"}
    try:
        windows = windows_of(manifest)
        captured, left_out = rates_by_kind(framework, [Path(log)], concurrency, windows)
        baseline, _ = rates_by_kind(framework, sorted(Path(base).rglob("server.log")), concurrency, [])
    except (OSError, ValueError, KeyError) as error:
        return record | {"reason": f"{type(error).__name__}: {error}"}
    record["lines_left_out_for_windows"] = left_out
    for kind in captured:
        record[kind] = lines_compared(captured[kind], baseline[kind])
    deciding, basis = record["decode_only"], "decode_only"
    if deciding["result"] == "not compared":
        record["client_waves"] = waves_compared(manifest, base, concurrency)
        deciding, basis = record["client_waves"], "client_waves"
    if deciding["result"] == "not compared":
        return record | {
            "reason": f"fewer than {ENOUGH} decode-only lines and fewer than {ENOUGH} wave times on a side"
        }
    if manifest != "-" and basis == "decode_only":
        record["segments"] = segments_of(
            framework, Path(log), concurrency, manifest, deciding["baseline_tok_per_s_a_request"]
        )
    return record | {"basis": basis, "difference": deciding["difference"], "result": deciding["result"]}


def duration(framework, trace, base, concurrency) -> dict:
    blocks = framework == "sglang"
    record = {"mark": MARK, "blocks_over_mark": blocks, "result": "not compared"}
    try:
        name, latency = baseline_ms(base, concurrency)
        record |= {"baseline_metric": name, "baseline_step_ms": latency}
        period, steps = step_period_ms(trace)
    except (OSError, ValueError, KeyError) as error:
        return record | {"reason": f"{type(error).__name__}: {error}"}
    difference = period / latency - 1
    if abs(difference) <= MARK:
        result = "pass"
    else:
        result = "fail" if blocks else "over, recorded"
    return record | {
        "capture_step_period_ms": period,
        "capture_steps": steps,
        "difference": difference,
        "result": result,
        "note": "the timed window ran under the profiler",
    }


def sglang_prefill(profile: Path) -> dict:
    record = {
        "result": "not compared",
        "reason": "the prefill window is a mixed batch under load: no like-for-like reference",
    }
    try:
        (trace,) = sorted(profile.glob("traces/prefill-*.trace.json.gz"))[:1]
        with gzip.open(trace, "rt") as file:
            events = json.load(file)["traceEvents"]
    except (OSError, ValueError, KeyError) as error:
        return record | {"window_step": f"{type(error).__name__}: {error}"}
    steps = periods_of(events, lambda name: name.startswith("step[EXTEND"))
    if not steps:
        return record | {"window_step": "no EXTEND step annotations in the window"}
    return record | {"window_step_ms": statistics.median(steps), "window_steps": len(steps)}


def prefill(framework, manifest) -> dict:
    record = {"result": "not compared"}
    if manifest == "-":
        return record | {"reason": "no capture manifest"}
    profile = Path(manifest).parent
    if framework == "sglang":
        return sglang_prefill(profile)
    try:
        measured = json.loads((profile / "prefill_reference.json").read_text())
        (window,) = [
            one
            for one in json.loads(Path(manifest).read_text())["windows"]
            if one["phase"] == "prefill" and one["kind"] == "timed" and one["used"]
        ]
        unprofiled = measured["reference_ms"][1:]
        profiled = measured["window_ms"][window["window"]][1:]
        if min(len(unprofiled), len(profiled)) < REQUESTS:
            return record | {"reason": measured.get("reason") or f"fewer than {REQUESTS} counted requests"}
        with gzip.open(profile / window["traces"][0]["file"], "rt") as file:
            events = json.load(file)["traceEvents"]
        steps, prompt_steps = prompt_periods(events)
        requests = len(measured["window_ms"][window["window"]])
        if prompt_steps != requests or not steps:
            return record | {
                "reason": f"{prompt_steps} steps with prompt tokens for {requests} requests in the window"
            }
    except (OSError, ValueError, KeyError) as error:
        return record | {"reason": f"{type(error).__name__}: {error}"}
    step, alone, inside = statistics.median(steps), statistics.median(unprofiled), statistics.median(profiled)
    return {
        "result": "compared",
        "window": window["window"],
        "window_step_ms": step,
        "window_steps": len(steps),
        "window_ttft_ms": inside,
        "window_requests": len(profiled),
        "reference_ttft_ms": alone,
        "reference_requests": len(unprofiled),
        "reference_spread": (max(unprofiled) - min(unprofiled)) / alone,
        "difference_to_window": alone / inside - 1,
        "algorithm": "window_step_ms * reference_ttft_ms / window_ttft_ms",
        "denominator_ms": step * alone / inside,
    }


def traced_per_step(path: Path, wanted) -> tuple[float, int] | None:
    """(traced dispatches from the start of a wanted step to the start of the step annotated after it, on average, the
    number of such steps) in one process's trace; None where the trace holds no Python frames or no such step."""
    with gzip.open(path, "rt") as file:
        events = json.load(file)["traceEvents"]
    steps = sorted(
        (event["ts"], bool(wanted(str(event.get("name", "")))))
        for event in events
        if event.get("cat") == "user_annotation" and str(event.get("name", "")).startswith(STEPS)
    )
    spans = [(start, after) for (start, taken), (after, _) in zip(steps, steps[1:]) if taken]
    frames = [event for event in events if event.get("cat") == "python_function"]
    if not spans or not frames:
        return None
    calls = sorted(event["ts"] for event in frames if TRACE_FRAME.search(str(event.get("name", ""))))
    inside = sum(
        bisect.bisect_left(calls, after) - bisect.bisect_left(calls, start) for start, after in spans
    )
    return inside / len(spans), len(spans)


def dispatch_cost(record: dict, trace: str, profile: Path) -> None:
    """Write into ``record`` what AKLR_TRACE=op, on in both of this sample's servers, takes of a step: the dispatches a
    step of the profiled server's traces times TRACE_US, over the step time shares are of."""
    prefills = sorted(profile.glob("traces/prefill-*.trace.json.gz"))[:1]
    third = record["prefill"]
    phases = {
        "decode": (Path(trace), lambda name: True, record["share_denominator_ms"], record["duration"]),
        "prefill": (
            prefills[0] if prefills else None,
            lambda name: name.startswith("step[EXTEND") or PROMPT_STEP.match(name),
            third.get("denominator_ms", third.get("window_step_ms")),
            third,
        ),
    }
    record["dispatch_trace"] = cost = {"us_per_dispatch": TRACE_US}
    for phase, (path, wanted, step_ms, section) in phases.items():
        try:
            counted = traced_per_step(path, wanted) if path else None
        except (OSError, ValueError, KeyError) as error:
            cost[phase] = {"reason": f"{type(error).__name__}: {error}"}
            continue
        if not counted or not step_ms:
            cost[phase] = {"reason": "no step with Python frames to count in, or no step time"}
            continue
        per_step, steps = counted
        share = per_step * TRACE_US / 1000 / step_ms
        cost[phase] = {"per_step": per_step, "steps": steps, "share": share}
        if share > TRACE_MARK:
            said = f"AKLR_TRACE=op takes about {share:.1%} of a step in both servers"
            section["note"] = f"{section['note']}; {said}" if "note" in section else said
            print(f"gate {phase}: {said} ({per_step:.0f} dispatches a step at {TRACE_US} us)")


def traced(manifest: str) -> bool:
    """Whether the sample says its servers ran with AKLR_TRACE=op."""
    if manifest == "-":
        return False
    try:
        return json.loads(Path(manifest).read_text())["dispatch_records"]["on"] is True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main(argv: list[str]) -> int:
    framework, trace, log, base, concurrency, manifest, out = argv
    if framework not in LOADED:
        raise SystemExit("the framework is sglang or vllm")
    first = interference(framework, log, base, int(concurrency), manifest)
    second = duration(framework, trace, base, int(concurrency))
    results = (first["result"], second["result"])
    code = 3 if "fail" in results else 4 if "not compared" in results else 0
    record = {
        "framework": framework,
        "concurrency": int(concurrency),
        "interference": first,
        "duration": second,
        "share_denominator_ms": second.get("baseline_step_ms"),
        "usable": code == 0,
        "prefill": prefill(framework, manifest),
    }
    third = record["prefill"]
    if third["result"] == "compared":
        record["prefill_denominator_ms"] = third["denominator_ms"]
    if traced(manifest):
        dispatch_cost(record, trace, Path(manifest).parent)
    Path(out).write_text(json.dumps(record, indent=1) + "\n")
    if "difference" in first:
        if first["basis"] == "decode_only":
            side = first["decode_only"]
            said = (
                f"captured {side['captured_tok_per_s_a_request']:.2f} tok/s a request, baseline "
                f"{side['baseline_tok_per_s_a_request']:.2f} ({side['captured_lines']} and {side['baseline_lines']} "
                "decode-only lines)"
            )
        else:
            side = first["client_waves"]
            said = (
                f"captured {side['captured_wave_s']:.1f} s a wave, baseline {side['baseline_wave_s']:.1f} "
                f"({side['captured_waves']} and {side['baseline_waves']} waves)"
            )
        print(f"gate interference: {said}, difference {first['difference']:+.1%}: {first['result']}")
    else:
        print(f"gate interference: not compared ({first.get('reason')})")
    shared = first.get("with_prefill")
    if shared:
        said = f"{shared['captured_lines']} and {shared['baseline_lines']} lines"
        if "difference" in shared:
            said += f", difference {shared['difference']:+.1%}"
        print(f"gate interference: lines sharing prefill, recorded only: {said}")
    if first.get("segments"):
        said = [
            f"{name} the windows "
            + (
                "too few lines"
                if side["tok_per_s_a_request"] is None
                else f"{side['tok_per_s_a_request']:.2f} tok/s "
                f"a request ({side['difference']:+.1%}, {side['lines']} lines)"
            )
            for name, side in first["segments"].items()
        ]
        print(f"gate interference: {', '.join(said)}")
    if "difference" in second:
        print(
            f"gate duration: step {second['capture_step_period_ms']:.1f} ms, baseline {second['baseline_metric']} "
            f"{second['baseline_step_ms']:.1f} ms, difference {second['difference']:+.1%}: {second['result']}"
        )
    else:
        print(f"gate duration: not compared ({second.get('reason')})")
    if third["result"] == "compared":
        print(
            f"gate prefill: window step {third['window_step_ms']:.1f} ms, a request {third['window_ttft_ms']:.1f} ms in "
            f"the window and {third['reference_ttft_ms']:.1f} ms without the profiler, denominator "
            f"{third['denominator_ms']:.1f} ms ({third['difference_to_window']:+.1%} to the window step); "
            f"{third['reference_requests']} requests without the profiler spread {third['reference_spread']:.1%}"
        )
    else:
        line = f"gate prefill: not compared ({third['reason']})"
        if "window_step_ms" in third:
            line += f"; profiled window step {third['window_step_ms']:.1f} ms"
        print(line)
    print(f"gate sample: {('usable', 'NOT USABLE', 'NOT USABLE (not compared)')[(0, 3, 4).index(code)]}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
