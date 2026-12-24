#!/usr/bin/env python3
"""Independent judge: ``python3 -I judge.py plan.json evidence.json > verdict.json`` (CONTRACT v2.4).

Pure: standard library only, no clock, no network, no environment; the same two files give the same bytes.

Findings go into four buckets and the judging order reads them: invalid (the evidence does not show the planned
experiment); revert (a guard, accuracy or memory number that is there and fails); blocker (hit, pairs, order or
identity of a run is missing or was not carried out: nothing can be kept or reverted on the gain); quality (a
guard, accuracy or memory number is missing: it stops a keep, not a no-gain revert). Nothing absent counts as a
pass."""

import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from fractions import Fraction

RULES_VERSION = "v2.4"
ACCEPTED_PLAN_VERSIONS = ("v2.1", "v2.2", "v2.3", "v2.4")  # no later version changes the format of a plan
INVALID, REVERT, BLOCKER, QUALITY = "invalid", "revert", "blocker", "quality"
ORDER_CODES = (
    "order_not_mixed",
    "order_not_executed",
    "missing:order",
    "blocks_interleaved",
    "cards_not_mixed",
    "runs_overlap",
)
ALTERNATED_REPS = 10  # fewer reps in one job do not balance an order
NOT_QUALIFIED = "not_qualified"  # the one reason a row outside expected_calls may stop being served
# one-sided 95 % Student t by degrees of freedom; past 30 the value at 30, which only widens the interval
T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771, 1.761, 1.753,
       1.746, 1.740, 1.734, 1.729, 1.725, 1.721, 1.717, 1.714, 1.711, 1.708, 1.706, 1.703, 1.701, 1.699, 1.697)  # fmt: skip
ROLES = ("best", "candidate", "combo", "without", "start", "intact", "native")
PURPOSES = ("candidate", "final", "bench")


class BadInput(Exception):
    pass


class Findings:
    def __init__(self):
        self.codes = {INVALID: set(), REVERT: set(), BLOCKER: set(), QUALITY: set()}
        self.details = set()

    def flag(self, bucket, code, detail=""):
        self.codes[bucket].add(code)
        if detail:
            self.details.add(f"{code}: {detail}")


# ---------------------------------------------------------------- reading


def _no_constant(text):
    raise BadInput(f"not a finite number: {text}")


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise BadInput(f"duplicate key {key!r}")
        out[key] = value
    return out


def load(data):
    try:
        out = json.loads(data.decode("utf-8"), parse_constant=_no_constant, object_pairs_hook=_no_duplicates)
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise BadInput(f"not JSON: {error}") from None
    need(isinstance(out, dict), "the top level is not an object")
    return out


def need(condition, what):
    if not condition:
        raise BadInput(what)


def is_num(x):
    # the bound also turns away inf (which 1e400 parses to), nan and integers no float holds
    return isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) <= sys.float_info.max


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def is_key(x):
    return isinstance(x, str) or is_int(x)


# The speculative steps of an SGLang trace are named by their requests, not by the rows an op is given
STEP_NAME = re.compile(r"(?:VERIFY|DRAFT) bs=([1-9][0-9]*)")


def converts(call):
    """True where a call's count_rows names a step whose requests times tokens_per_request are exactly its rows."""
    name, tokens = call.get("count_rows"), call.get("tokens_per_request")
    step = STEP_NAME.fullmatch(name) if isinstance(name, str) else None
    return step is not None and tokens is not None and call["rows"] == int(step[1]) * tokens


def counted_rows(call):
    """The rows a call's kernel counts are filed under; its route records are always filed under ``rows``."""
    return call["rows"] if call.get("count_rows") is None else call["count_rows"]


def key_of(x):
    """A rows / block / card value as a dictionary key: 16 and "16" are different."""
    return json.dumps(x, sort_keys=True)


def records(obj, name):
    value = obj.get(name, [])
    need(
        isinstance(value, list) and all(isinstance(v, dict) for v in value),
        f"{name} is not a list of objects",
    )
    return value


def check_plan(plan):
    for name in ("rules_version", "id"):
        need(isinstance(plan.get(name), str), f"plan.{name} is not a string")
    need(plan.get("purpose") in PURPOSES, f"plan.purpose is none of {PURPOSES}")
    need(isinstance(plan.get("point"), dict), "plan.point is missing")
    gpus = plan["point"].get("gpus")
    need(gpus is None or (is_int(gpus) and gpus >= 1), "plan.point.gpus is not a positive integer")
    arms = plan.get("arms")
    need(isinstance(arms, dict) and arms, "plan.arms is empty")
    for name, arm in arms.items():
        need(isinstance(arm, dict) and arm.get("role") in ROLES, f"arm {name}: unknown role")
    compare = records(plan, "compare")
    need(compare, "plan.compare is empty")
    for entry in compare:
        need(
            entry.get("candidate") in arms and entry.get("against") in arms,
            "compare names an arm not in plan.arms",
        )
        need(entry["candidate"] != entry["against"], "compare sets an arm against itself")
    need(is_int(plan.get("pairs")) and plan["pairs"] >= 1, "plan.pairs is not a positive integer")
    need(isinstance(plan.get("spec_decode"), bool), "plan.spec_decode is not a boolean")
    objective = plan.get("objective")
    need(isinstance(objective, dict), "plan.objective is missing")
    check_metric(objective, "objective")
    need(is_num(objective.get("min_gain")) and objective["min_gain"] >= 0, "objective.min_gain is not >= 0")
    other = objective.get("min_gain_equalized", 0)
    need(is_num(other) and other >= 0, "objective.min_gain_equalized is not >= 0")
    for guard in records(plan, "guards"):
        check_metric(guard, "guard")
        need(
            is_num(guard.get("max_regression")) and guard["max_regression"] >= 0,
            "guard.max_regression is not >= 0",
        )
    for call in records(plan, "expected_calls"):
        need(call.get("arm") in arms, "expected_calls names an arm not in plan.arms")
        need(isinstance(call.get("op"), str) and is_key(call.get("rows")), "expected_calls needs op and rows")
        for name in ("displaces", "allow_fallback"):
            value = call.get(name, [])
            need(
                isinstance(value, list) and all(isinstance(v, str) for v in value),
                f"{name} is not a list of names",
            )
        for name in ("kernel", "phase"):
            need(call.get(name) is None or isinstance(call[name], str), f"a call's {name} is not a name")
        per_step = call.get("per_step")
        need(per_step is None or (is_num(per_step) and per_step >= 0), "per_step is not >= 0")
        counted, tokens = call.get("count_rows"), call.get("tokens_per_request")
        need(counted is None or is_key(counted), "count_rows is not a row count or a step name")
        need(
            tokens is None or (is_int(tokens) and tokens >= 1), "tokens_per_request is not a positive integer"
        )
    accuracy = plan.get("accuracy")
    if accuracy is not None:
        need(
            isinstance(accuracy, dict) and isinstance(accuracy.get("suite"), str),
            "plan.accuracy has no suite",
        )
        rule = accuracy.get("rule")
        need(
            isinstance(rule, dict) and is_num(rule.get("max_drop")) and rule["max_drop"] >= 0,
            "accuracy.rule.max_drop",
        )
    memory = plan.get("memory")
    if memory is not None:
        need(
            isinstance(memory, dict) and is_num(memory.get("max_regression_mib")), "memory.max_regression_mib"
        )


def check_metric(entry, what):
    need(isinstance(entry.get("metric"), str) and is_key(entry.get("at")), f"{what} needs metric and at")
    need(entry.get("direction") in ("higher", "lower"), f"{what}.direction is neither higher nor lower")


def check_evidence(evidence):
    ids = set()
    for run in records(evidence, "runs"):
        need(
            isinstance(run.get("run_id"), str) and isinstance(run.get("arm"), str),
            "a run needs run_id and arm",
        )
        need(is_key(run.get("block")), "a run needs a block")
        need(run["run_id"] not in ids, f"run_id {run['run_id']} twice")
        ids.add(run["run_id"])
        for name in ("requests", "errors"):
            need(
                run.get(name) is None or (is_int(run[name]) and run[name] >= 0), f"run {name} is not a count"
            )
        cards = run.get("cards")
        need(
            cards is None or (isinstance(cards, list) and all(is_key(c) for c in cards)),
            "cards is not a list",
        )
        need(run.get("metrics") is None or isinstance(run["metrics"], dict), "run.metrics is not an object")
        accept = run.get("accept_len")
        need(accept is None or (is_num(accept) and accept > 0), "accept_len is not > 0")
    n = evidence.get("n_ranks")
    need(n is None or (is_int(n) and n >= 1), "n_ranks is not a positive integer")
    for route in records(evidence, "routes"):
        need(isinstance(route.get("arm"), str) and is_int(route.get("rank")), "a route needs arm and rank")
        need(isinstance(route.get("op"), str) and is_key(route.get("rows")), "a route needs op and rows")
        need(isinstance(route.get("served"), bool), "route.served is not a boolean")
    for count in records(evidence, "kernel_counts"):
        need(isinstance(count.get("arm"), str) and is_int(count.get("rank")), "a count needs arm and rank")
        need(
            isinstance(count.get("phase"), str) and isinstance(count.get("kernel"), str),
            "a count needs phase, kernel",
        )
        need(is_key(count.get("rows")), "a count needs rows")
        for name in ("calls", "steps", "graph_launches_without_kernels"):
            need(
                count.get(name) is None or (is_int(count[name]) and count[name] >= 0),
                f"count {name} is not a count",
            )
    for entry in records(evidence, "static_lost"):
        need(
            isinstance(entry.get("arm"), str) and isinstance(entry.get("op"), str),
            "static_lost needs arm and op",
        )
        need(
            is_key(entry.get("rows")) and isinstance(entry.get("reason"), str),
            "static_lost needs rows and reason",
        )
    for name in ("accuracy", "memory"):
        table = evidence.get(name) or {}
        need(isinstance(table, dict), f"evidence.{name} is not an object")
        for values in table.values():
            need(
                isinstance(values, list) and all(is_num(v) for v in values),
                f"evidence.{name} holds a non-number",
            )


# ---------------------------------------------------------------- runs


def moment(value):
    """(kind, seconds) of epoch seconds or ISO 8601 text, None if unreadable. A text without an offset is its own
    kind: it can be ordered only against others without one."""
    if is_num(value):
        return "aware", float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        kind = "naive" if parsed.tzinfo is None else "aware"
        return kind, (parsed.replace(tzinfo=parsed.tzinfo or timezone.utc)).timestamp()
    return None


def span(run):
    start, end = moment(run.get("started_at")), moment(run.get("ended_at"))
    if start is None or end is None or start[0] != end[0] or end[1] <= start[1]:
        return None
    return start[0], start[1], end[1]


def cards_of(run):
    return set(map(key_of, run.get("cards") or []))


def check_identity(plan, mine, found, label):
    """The two arms ran the planned trees under one environment and one load, and nothing failed."""
    for field, differs, missing in (
        ("env_hash", "env_differs", "missing:env"),
        ("workload_hash", "workload_differs", "missing:workload"),
        ("requests", "load_differs", "missing:requests"),
    ):
        if any(r.get(field) in (None, "") for r in mine):
            found.flag(BLOCKER, missing, label)
        if len({key_of(r[field]) for r in mine if r.get(field) not in (None, "")}) > 1:
            found.flag(INVALID, differs, label)
    gpus = plan["point"].get("gpus")
    if gpus is None:
        found.flag(BLOCKER, "missing:gpus", "plan.point.gpus")
    for r in mine:
        name = r["run_id"]
        for field in ("tree", "measured"):
            planned, ran = plan["arms"][r["arm"]].get(field), r.get(field)
            if planned in (None, "") or ran in (None, ""):
                found.flag(BLOCKER, "missing:tree", f"{name}: {field}")
            elif planned != ran:
                found.flag(INVALID, f"{field}_mismatch", f"{name}: {ran}, plan {planned}")
        if r.get("errors") is None:
            found.flag(BLOCKER, "missing:errors", name)
        elif r["errors"] > 0:
            found.flag(INVALID, "failed_requests", f"{name}: {r['errors']}")
        if r.get("requests") == 0:
            found.flag(INVALID, "no_requests", name)
        if not r.get("cards"):
            found.flag(BLOCKER, "missing:cards", name)
        elif gpus is not None and len(cards_of(r)) != gpus:
            found.flag(INVALID, "cards_wrong_count", f"{name}: {len(cards_of(r))} cards, plan {gpus}")


def pair_by_block(plan, runs, candidate, against, mine, found):
    """{block: (candidate run, reference run)}."""
    by_block = {}
    for r in mine:
        slot = by_block.setdefault(key_of(r["block"]), {})
        if r["arm"] in slot:
            found.flag(INVALID, "duplicate_run", f"block {r['block']} arm {r['arm']}")
        slot[r["arm"]] = r
    others = {c["against"] for c in plan["compare"] if c["candidate"] == candidate}
    in_block = {}
    for r in runs:
        in_block.setdefault(key_of(r["block"]), set()).add(r["arm"])
    pairs = {}
    for block, slot in by_block.items():
        if candidate in slot and against in slot:
            pairs[block] = (slot[candidate], slot[against])
        elif against in slot or not (in_block[block] & others):
            found.flag(
                BLOCKER, "unpaired_run", f"block {block}: only {sorted(slot)} of {candidate} vs {against}"
            )
    return pairs


def check_order(mine, pairs, found, label):
    """By started_at: two runs never share a card at once, two pairs never share a card at once, and the numbers of
    pairs with the candidate first and with the reference first differ by one at most."""
    spans = {r["run_id"]: span(r) for r in mine}
    if any(s is None for s in spans.values()) or len({s[0] for s in spans.values() if s}) > 1:
        found.flag(BLOCKER, "missing:order", label)
        return
    for i, a in enumerate(mine):
        for b in mine[i + 1 :]:
            (_, s1, e1), (_, s2, e2) = spans[a["run_id"]], spans[b["run_id"]]
            if s1 < e2 and s2 < e1 and share(cards_of(a), cards_of(b)):
                found.flag(BLOCKER, "runs_overlap", f"{a['run_id']} and {b['run_id']}")
    blocks = []  # (start, end, block, cards, candidate ran first)
    for block, (c, r) in pairs.items():
        sc, sr = spans[c["run_id"]], spans[r["run_id"]]
        candidate_first = sc[1] < sr[1]
        if sc[1] == sr[1]:
            found.flag(BLOCKER, "order_not_executed", f"block {block}: the two arms started together")
        blocks.append(
            (min(sc[1], sr[1]), max(sc[2], sr[2]), block, cards_of(c) | cards_of(r), candidate_first)
        )
        if not (is_num(c.get("position")) and is_num(r.get("position"))):
            found.flag(BLOCKER, "missing:order", f"block {block}: no position")
        elif c["position"] == r["position"] or (c["position"] < r["position"]) != candidate_first:
            found.flag(BLOCKER, "order_not_executed", f"block {block}: position does not match started_at")
    first = sum(b[4] for b in blocks)
    if abs(first - (len(blocks) - first)) > 1:
        found.flag(BLOCKER, "order_not_mixed", f"{label}: candidate first in {first} of {len(blocks)} pairs")
    blocks.sort(key=lambda b: b[:3])
    for i, (_, end, a, cards, _) in enumerate(blocks):
        for start, _, b, others, _ in blocks[i + 1 :]:
            if start < end and share(cards, others):
                found.flag(BLOCKER, "blocks_interleaved", f"blocks {a} and {b} share a card at once")


def alternated(candidate, reference):
    """One job ran the two arms rep by rep, so their order is balanced inside it. Read for a bench only."""
    job, reps = candidate.get("job_id"), candidate.get("alternated_reps")
    if not (isinstance(job, str) and job and is_int(reps) and reps >= ALTERNATED_REPS):
        return False
    return reference.get("job_id") == job and reference.get("alternated_reps") == reps


def share(cards, others):
    """Unrecorded cards count as shared."""
    return not cards or not others or bool(cards & others)


def check_cards(pairs, found, label):
    """A pair on two groups of cards is accepted only if each arm changed cards from pair to pair."""
    if all(cards_of(c) == cards_of(r) for c, r in pairs.values() if c.get("cards") and r.get("cards")):
        return
    for side in (0, 1):
        if len({frozenset(cards_of(p[side])) for p in pairs.values() if p[side].get("cards")}) < 2:
            found.flag(BLOCKER, "cards_not_mixed", f"{label}: an arm stayed on its own cards")


def check_runs(plan, runs, candidate, against, found):
    label = f"{candidate} vs {against}"
    mine = [r for r in runs if r["arm"] in (candidate, against)]
    for arm in (candidate, against):
        if not any(r["arm"] == arm for r in mine):
            found.flag(BLOCKER, "missing:runs", arm)
    check_identity(plan, mine, found, label)
    pairs = pair_by_block(plan, runs, candidate, against, mine, found)
    inside = {b: p for b, p in pairs.items() if plan["purpose"] == "bench" and alternated(*p)}
    done = {r["run_id"] for p in inside.values() for r in p}
    timed = [r for r in mine if r["run_id"] not in done]
    check_order(timed, {b: p for b, p in pairs.items() if b not in inside}, found, label)
    check_cards(pairs, found, label)
    return pairs


# ---------------------------------------------------------------- hits and coverage


class Hits:
    def __init__(self, plan, evidence, found):
        self.plan, self.found = plan, found
        self.n = evidence.get("n_ranks")
        self.calls = plan.get("expected_calls", [])
        self.static = evidence.get("static_lost", [])
        self.unpredicted = False  # a call was judged without a planned count a step
        self.mapped = False  # a call's kernel counts were looked up under a step name
        self.routes = self.index(evidence.get("routes", []), ("arm", "op", "rows", "rank"))
        self.counts = self.index(
            evidence.get("kernel_counts", []), ("arm", "phase", "rows", "kernel", "rank")
        )
        self.by_row, self.count_ranks = (
            {},
            {},
        )  # everything of one row together: real evidence has 10^5 records
        for key, route in self.routes.items():
            self.by_row.setdefault(key[:-1], {})[key[-1]] = route
        for key, count in self.counts.items():
            self.count_ranks.setdefault(key[:-1], {})[key[-1]] = count

    def index(self, entries, fields):
        out = {}
        for entry in entries:
            key = tuple(key_of(entry[f]) if f == "rows" else entry[f] for f in fields)
            if key in out:
                self.found.flag(INVALID, "duplicate_record", str(key))
            out[key] = entry
        return out

    def complete(self, table, head, what):
        """Every rank or none of them: a part of them is a lost card record."""
        if self.n is None:
            return
        present = set(table.get(head, ()))
        if present and present != set(range(self.n)):
            self.found.flag(INVALID, "missing_rank", f"{what}: ranks {sorted(present)} of {self.n}")

    def count(self, arm, phase, rows, kernel, rank):
        """Calls a traced step, None where the trace cannot say (flagged): no row, no steps, or graph launches whose
        kernels it lost or did not report, which can hide calls from any count."""
        where = f"{arm} rank {rank} {phase} rows {rows} {kernel}"
        head = (arm, phase, key_of(rows), kernel)
        self.complete(self.count_ranks, head, f"kernel counts of {arm} {kernel} rows {rows}")
        entry = self.counts.get((arm, phase, key_of(rows), kernel, rank))
        if entry is None or entry.get("calls") is None or not entry.get("steps"):
            self.found.flag(BLOCKER, "missing:hit", f"no kernel count for {where}")
            return None
        if entry.get("graph_launches_without_kernels") != 0:  # unrecorded loss is not "no loss"
            self.found.flag(BLOCKER, "missing:hit", f"the trace lost graph kernels, or does not say: {where}")
            return None
        return Fraction(entry["calls"], entry["steps"])

    def check(self, references):
        """``references``: {candidate arm: the arm its change is measured from}."""
        gpus = self.plan["point"].get("gpus")
        if self.n is None:
            self.found.flag(BLOCKER, "missing:hit", "evidence.n_ranks is missing")
        elif gpus is not None and self.n != gpus:
            self.found.flag(INVALID, "missing_rank", f"n_ranks {self.n}, plan {gpus} cards")
        for arm, reference in references.items():
            verified = [self.check_call(c, reference) for c in self.calls if c["arm"] == arm]
            if not any(verified):
                self.found.flag(BLOCKER, "missing:hit", f"no expected call of {arm} was verified")
            self.whole_batch(arm)

    def check_call(self, call, reference):
        """True when the trace shows this call on at least one rank. The route check does not need a kernel name."""
        arm, op, rows = call["arm"], call["op"], call["rows"]
        found, ranks = self.found, range(self.n or 0)
        self.complete(self.by_row, (arm, op, key_of(rows)), f"routes of {arm} {op} rows {rows}")
        served_ranks = []
        for rank in ranks:
            where = f"{arm} rank {rank} {op} rows {rows}"
            route = self.routes.get((arm, op, key_of(rows), rank))
            if route is None:
                found.flag(BLOCKER, "missing:hit", f"no route record for {where}")
            elif not route["served"] and route.get("reason") not in call.get("allow_fallback", []):
                found.flag(INVALID, "unexpected_fallback", f"{where}: {route.get('reason')}")
            if route is None or route["served"]:
                served_ranks.append((rank, route is not None))
        if any(call.get(name) is None for name in ("kernel", "phase")):
            found.flag(BLOCKER, "missing:hit", f"{arm} {op} rows {rows}: no kernel or phase to count")
            return False
        if call.get("count_rows") is not None:
            if not converts(call):
                given = (
                    f"count_rows {call['count_rows']!r}, tokens_per_request {call.get('tokens_per_request')}"
                )
                found.flag(BLOCKER, "missing:hit", f"{arm} {op} rows {rows}: {given} do not give these rows")
                return False
            self.mapped = True
        verified = False
        for rank, logged in served_ranks:
            if self.check_rank(call, reference, rank, logged):
                verified = True
        if call.get("per_step") is None:
            self.unpredicted = True
            counted = counted_rows(call)
            rates = {
                self.count(arm, call["phase"], counted, call["kernel"], rank) for rank, _ in served_ranks
            }
            if len(rates - {None}) > 1:
                found.flag(BLOCKER, "missing:hit", f"{arm} {op} rows {rows}: the cards count differently")
                return False
        return verified

    def check_rank(self, call, reference, rank, logged):
        arm, rows, kernel, phase = call["arm"], counted_rows(call), call["kernel"], call["phase"]
        found = self.found
        where = f"{arm} rank {rank} rows {rows} {kernel}"
        mine = self.count(arm, phase, rows, kernel, rank)
        if mine is None:
            return False
        if mine == 0:
            found.flag(INVALID, "served_not_run" if logged else "zero_calls", where)
            return False
        proven = logged
        expected = None if call.get("per_step") is None else Fraction(str(call["per_step"]))
        theirs = self.count(reference, phase, rows, kernel, rank)
        if expected is None:  # no count was planned: every step, and nothing of it in the reference
            if theirs is None:
                proven = False
            elif theirs != 0 or mine < 1:
                proven = False
                found.flag(
                    BLOCKER, "missing:hit", f"{where}: {mine} a step, {reference} {theirs}: not shown new"
                )
        elif expected == 0:
            found.flag(BLOCKER, "missing:hit", f"{where}: per_step 0, a count cannot tell the arms apart")
            proven = False
        elif theirs is None:
            proven = False
        elif mine - theirs != expected:
            proven = False
            detail = f"{where}: {mine - theirs} more a step than {reference}, planned {expected}"
            found.flag(INVALID, "count_mismatch", detail)
        for native in call.get("displaces", []):
            now = self.count(arm, phase, rows, native, rank)
            then = self.count(reference, phase, rows, native, rank)
            if now is None or then is None:
                proven = False
            elif not now < then:
                proven = False
                found.flag(INVALID, "native_not_displaced", f"{where}: {native} {now} a step, was {then}")
        return proven

    def whole_batch(self, arm):
        ops = {(c["op"], key_of(c["rows"])) for c in self.calls if c["arm"] == arm}
        mine = [v for (a, op, rows, _), v in self.routes.items() if a == arm and (op, rows) in ops]
        if mine and all(not v["served"] and v.get("reason") == "no_schema" for v in mine):
            self.found.flag(INVALID, "no_schema_all", arm)

    def rows_of(self, arm):
        """{(op, rows): {rank: route}} of one arm."""
        return {key[1:]: by_rank for key, by_rank in self.by_row.items() if key[0] == arm}

    def check_wiring_records(self, arm, reference):
        """Lost coverage can only be seen where both arms say what they serve: every row the candidate logs on every
        card, and, unless the reference is native (it serves nothing), the reference's rows too."""
        for op, rows in sorted(self.rows_of(arm)):
            self.complete(self.by_row, (arm, op, rows), f"routes of {arm} {op} rows {rows}")
        if self.plan["arms"][reference]["role"] == "native":
            return
        theirs = self.rows_of(reference)
        if not theirs:
            self.found.flag(BLOCKER, "missing:coverage", f"{reference} has no route record at all")
        for (op, rows), by_rank in sorted(theirs.items()):
            if self.n is not None and set(by_rank) != set(range(self.n)):
                what = f"routes of {reference} {op} rows {rows}: ranks {sorted(by_rank)} of {self.n}"
                self.found.flag(BLOCKER, "missing:coverage", what)

    def lost(self, arm, reference):
        """(lost, unseen): what the reference served and the candidate no longer does, whatever it gains; and the rows
        the reference served that the candidate's traffic never reached, which are not compared. Not merely unreached:
        an op the candidate logs at none of the rows the reference served of it, a row the candidate's kernel counts
        show it ran, and a row in expected_calls."""
        self.check_wiring_records(arm, reference)
        mine, theirs = self.rows_of(arm), self.rows_of(reference)
        expected = {(c["op"], key_of(c["rows"])) for c in self.calls if c["arm"] == arm}
        out, unseen = [], []
        served = sorted(k for k, by_rank in theirs.items() if any(v["served"] for v in by_rank.values()))
        reached = {op for op, rows in served if (op, rows) in mine}
        ran = {
            rows for (name, _, rows, _, _), count in self.counts.items() if name == arm and count.get("steps")
        }
        for op, rows in served:
            by_rank = mine.get((op, rows), {})
            if not by_rank and op in reached and rows not in ran and (op, rows) not in expected:
                unseen.append({"arm": arm, "op": op, "rows": json.loads(rows)})
                continue
            gone = {}
            for rank, route in by_rank.items():
                if not route["served"]:
                    gone.setdefault(str(route.get("reason")), []).append(rank)
            if not by_rank:
                gone["no_record"] = []
            for reason, ranks in sorted(gone.items()):
                out.append(
                    {"arm": arm, "op": op, "rows": json.loads(rows), "reason": reason, "ranks": sorted(ranks)}
                )
                if reason == "no_record":
                    self.found.flag(BLOCKER, "missing:coverage", f"{arm} {op} rows {rows}: {reason}")
                else:
                    self.judge_lost(arm, op, rows, reason, expected)
        for entry in sorted(self.static, key=lambda e: (e["op"], key_of(e["rows"]), e["reason"])):
            if entry["arm"] == arm:
                out.append(
                    dict({k: entry[k] for k in ("arm", "op", "rows", "reason")}, ranks=[], source="static")
                )
                self.judge_lost(arm, entry["op"], key_of(entry["rows"]), entry["reason"], expected)
        return out, unseen

    def judge_lost(self, arm, op, rows, reason, expected):
        what = f"{arm} {op} rows {rows}: {reason}"
        if (op, rows) in expected:
            allowed = [
                c for c in self.calls if c["arm"] == arm and c["op"] == op and key_of(c["rows"]) == rows
            ]
            if not any(reason in c.get("allow_fallback", []) for c in allowed):
                self.found.flag(INVALID, "unexpected_fallback", what)
        elif reason != NOT_QUALIFIED:
            self.found.flag(INVALID, "broke_other_rows", what)


# ---------------------------------------------------------------- numbers


def value_of(run, spec):
    at = (run.get("metrics") or {}).get(str(spec["at"]))
    value = at.get(spec["metric"]) if isinstance(at, dict) else None
    return value if is_num(value) and value > 0 else None  # a zero is a placeholder, not a measurement


def better(candidate, reference, direction):
    """Above 1 where the candidate is better."""
    return candidate / reference if direction == "higher" else reference / candidate


def log_interval(ratios):
    """(estimate, low, high) of the gain from paired ratios; the bounds are None with fewer than two."""
    logs = [math.log(r) for r in ratios]
    n = len(logs)
    mean = math.fsum(logs) / n
    estimate = round(math.expm1(mean), 9)
    if n < 2:
        return estimate, None, None
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in logs) / (n - 1))
    half = T95[min(n - 1, len(T95)) - 1] * sd / math.sqrt(n)
    return estimate, round(math.expm1(mean - half), 9), round(math.expm1(mean + half), 9)


def gains(plan, pairs, label, found):
    """The objective over the pairs, raw and, under speculative decoding, at the reference's acceptance length."""
    objective = plan["objective"]
    raw, equalized, lacking = [], [], False
    for c, r in pairs.values():
        mine, theirs = value_of(c, objective), value_of(r, objective)
        if mine is None or theirs is None:
            found.flag(BLOCKER, "missing:objective", f"{label}: {c['run_id']} or {r['run_id']}")
            continue
        ratio = better(mine, theirs, objective["direction"])
        raw.append(ratio)
        if plan["spec_decode"]:
            if c.get("accept_len") and r.get("accept_len"):
                equalized.append(ratio * r["accept_len"] / c["accept_len"])
            else:
                lacking = True
    if lacking:
        found.flag(BLOCKER, "missing:accept_len", label)
    if len(raw) < max(plan["pairs"], 2):
        found.flag(BLOCKER, "pairs_short", f"{label}: {len(raw)} of {plan['pairs']} (an interval needs 2)")
    if len(pairs) > plan["pairs"]:
        found.flag(BLOCKER, "pairs_exceed", f"{label}: {len(pairs)} run, {plan['pairs']} planned")
    out = {"pairs": len(raw)}
    for name, ratios in (("raw", raw), ("equalized", equalized)):
        if ratios:
            estimate, low, high = log_interval(ratios)
            out[name] = {"gain": estimate, "low": low, "high": high}
    return out


def intervals(plan, result):
    """(interval, the gain it has to reach) of the raw number and, if there is one, the equalized number."""
    objective = plan["objective"]
    lines = {"raw": objective["min_gain"]}
    lines["equalized"] = objective.get("min_gain_equalized", objective["min_gain"])
    return [(result[name], line) for name, line in lines.items() if name in result]


def reading(plan, result):
    """keep / revert only where every number says so."""
    said = []
    for i, line in intervals(plan, result):
        if i["low"] is None:
            said.append("unclear")
        elif i["low"] > 0 and i["gain"] >= line:
            said.append("keep")
        elif i["high"] < line:
            said.append("revert")
        else:
            said.append("unclear")
    if said and all(s == "keep" for s in said):
        return "keep"
    if said and all(s == "revert" for s in said):
        return "revert"
    return "split" if len(set(said)) > 1 else "unclear"


def check_guards(plan, pairs, label, found):
    out = []
    if not plan.get("guards"):
        found.flag(QUALITY, "missing:guard", "the plan names none")
    for guard in plan.get("guards", []):
        name = f"{guard['metric']}@{guard['at']}"
        ratios = []
        for c, r in pairs.values():
            mine, theirs = value_of(c, guard), value_of(r, guard)
            if mine is not None and theirs is not None:
                ratios.append(mine / theirs)
        if len(ratios) < plan["pairs"]:
            found.flag(QUALITY, f"missing:guard:{name}", f"{label}: {len(ratios)} of {plan['pairs']} pairs")
        if ratios:
            change = math.expm1(math.fsum(map(math.log, ratios)) / len(ratios))
            worse = round(-change if guard["direction"] == "higher" else change, 9)
            out.append({"guard": name, "regression": worse, "max": guard["max_regression"]})
            if worse > guard["max_regression"]:
                found.flag(REVERT, f"guard_failed:{name}", f"{label}: {worse:.4f} worse")
    return out


def check_accuracy(plan, evidence, candidate, against, label, found):
    spec = plan.get("accuracy")
    if spec is None:
        found.flag(QUALITY, "missing:accuracy", "the plan has no accuracy section")
        return None
    natives = sorted(a for a, arm in plan["arms"].items() if arm["role"] == "native")
    reference = natives[0] if natives else against
    table = evidence.get("accuracy") or {}
    mine, theirs = table.get(candidate, []), table.get(reference, [])
    if not mine or len(theirs) < 2:
        found.flag(QUALITY, "missing:accuracy", f"{label}: {len(mine)} scores, {len(theirs)} of {reference}")
        return None
    if all(x == 1 for x in mine) or all(x in (0, 1) for x in mine + theirs):
        found.flag(QUALITY, "missing:accuracy", f"{label}: scores of exactly 0 or 1 are placeholders")
        return None
    drop = spec["rule"]["max_drop"]
    spread = round(max(theirs) - min(theirs), 9)
    short = round(math.fsum(theirs) / len(theirs) - math.fsum(mine) / len(mine), 9)
    if spread > drop:
        found.flag(QUALITY, "quality_unknown", f"{reference} itself spreads {spread}")
    elif short > drop:
        found.flag(REVERT, "accuracy_failed", f"{label}: {short} below {reference}")
    return {"reference": reference, "drop": short, "reference_spread": spread, "max_drop": drop}


def check_memory(plan, evidence, candidate, against, label, found):
    spec = plan.get("memory")
    table = evidence.get("memory") or {}
    mine = [x for x in table.get(candidate, []) if x > 0]
    theirs = [x for x in table.get(against, []) if x > 0]
    if spec is None or not mine or not theirs:
        found.flag(QUALITY, "missing:memory", label if spec is not None else "the plan has no memory section")
        return None
    delta = round(max(mine) - max(theirs), 9)
    if delta > spec["max_regression_mib"]:
        found.flag(REVERT, "memory_failed", f"{label}: {delta} MiB more")
    return delta


# ---------------------------------------------------------------- verdict


def split_compare(plan):
    """(the comparisons the verdict is taken from, the ones that only set final_class)."""
    compare = plan["compare"]
    if plan["purpose"] != "final":
        return compare, []
    against_start = [c for c in compare if plan["arms"][c["against"]]["role"] == "start"]
    if not against_start:
        return compare, []
    return against_start, [c for c in compare if c not in against_start]


def check_side(plan, runs, entry, found):
    """The comparison against the intact tree: what makes the experiment wrong counts for the verdict, what is
    merely not there only leaves the class open."""
    side = Findings()
    candidate, against = entry["candidate"], entry["against"]
    pairs = check_runs(plan, runs, candidate, against, side)
    result = {"candidate": candidate, "against": against}
    result.update(gains(plan, pairs, f"{candidate} vs {against}", side))
    found.codes[INVALID] |= side.codes[INVALID]
    if pairs:
        found.codes[BLOCKER] |= {c for c in side.codes[BLOCKER] if c in ORDER_CODES}
    found.details |= side.details
    result["complete"] = not (side.codes[INVALID] or side.codes[BLOCKER])
    return result


def final_class(plan, verdict, reasons, primary, side):
    """(class, why it is not a stronger one). Without an intact arm there is no class, only the verdict."""
    if not any(arm["role"] == "intact" for arm in plan["arms"].values()):
        return None, "no_intact_arm"
    if verdict == "revert" and reasons == ["gain_below_min"]:
        return "no_gain", None
    if verdict != "keep":
        return "insufficient", None
    has_start = any(plan["arms"][c["against"]]["role"] == "start" for c in primary)
    pool = side if has_start else primary
    whole = []
    for candidate in sorted(
        {c["candidate"] for c in primary}
    ):  # each judged arm against the intact tree itself
        own = [
            c for c in pool if c["candidate"] == candidate and plan["arms"][c["against"]]["role"] == "intact"
        ]
        if not own or not all(c.get("complete", True) for c in own):
            return "insufficient", "intact_incomplete"
        whole += own
    bounds = [b for c in whole for b in intervals(plan, c)]
    if all(i["low"] > line for i, line in bounds):
        return "new_gain", None
    if has_start and all(i["low"] >= -line and i["high"] <= line for i, line in bounds):
        return "recovered", None
    if has_start and any(i["high"] < 0 for i, _ in bounds):
        return "insufficient", "partial_recovery"
    return "insufficient", "intact_unclear"


def decide(plan, found, comparisons):
    """(verdict, reasons) in the judging order."""
    if found.codes[INVALID]:
        return "invalid", sorted(found.codes[INVALID])
    if found.codes[REVERT]:
        return "revert", sorted(found.codes[REVERT])
    if found.codes[BLOCKER]:
        return "inconclusive", sorted(found.codes[BLOCKER] | found.codes[QUALITY])
    readings = {c["reading"] for c in comparisons}
    if "revert" in readings:
        return "revert", ["gain_below_min"]
    if found.codes[QUALITY]:
        return "inconclusive", sorted(found.codes[QUALITY])
    if readings != {"keep"}:
        return "inconclusive", ["raw_equalized_disagree" if "split" in readings else "gain_unclear"]
    if plan["purpose"] == "bench":
        return "inconclusive", ["bench_never_keeps"]
    return "keep", ["gain_passed"]


def judge(plan_bytes, evidence_bytes):
    verdict = {
        "verdict": "invalid",
        "reasons": [],
        "numbers": {},
        "lost_coverage": [],
        "unseen_rows": [],
        "notes": [],
        "rules_version": RULES_VERSION,
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "evidence_sha256": hashlib.sha256(evidence_bytes).hexdigest(),
    }
    found = Findings()
    try:
        plan = load(plan_bytes)
        if plan.get("purpose") == "final":
            verdict["final_class"] = "insufficient"
        check_plan(plan)
        evidence = load(evidence_bytes)
        check_evidence(evidence)
        for entry in evidence.get("static_lost", []):
            need(entry["arm"] in plan["arms"], "static_lost names an arm not in plan.arms")
    except BadInput as error:
        verdict["reasons"] = ["bad_input"]
        verdict["numbers"] = {"details": [f"bad_input: {error}"]}
        return verdict
    if plan["rules_version"] not in ACCEPTED_PLAN_VERSIONS:
        found.flag(INVALID, "rules_version_mismatch", plan["rules_version"])

    primary, secondary = split_compare(plan)
    if plan["purpose"] != "bench":
        references = {}
        for entry in primary:
            references.setdefault(entry["candidate"], entry["against"])
        hits = Hits(plan, evidence, found)
        hits.check(references)
        if hits.mapped:
            verdict["notes"].append("count_rows_mapped")
        if hits.unpredicted:
            verdict["notes"].append("per_step_not_predicted")
        for arm, reference in references.items():
            lost, unseen = hits.lost(arm, reference)
            verdict["lost_coverage"] += lost
            verdict["unseen_rows"] += unseen
        if verdict["unseen_rows"] and "static_lost" not in evidence:
            verdict["notes"].append("unseen_not_checked")  # said, not held against the verdict

    runs = evidence.get("runs", [])
    comparisons = []
    for entry in primary:
        candidate, against = entry["candidate"], entry["against"]
        label = f"{candidate} vs {against}"
        pairs = check_runs(plan, runs, candidate, against, found)
        result = {"candidate": candidate, "against": against}
        result.update(gains(plan, pairs, label, found))
        result["guards"] = check_guards(plan, pairs, label, found)
        result["accuracy"] = check_accuracy(plan, evidence, candidate, against, label, found)
        result["memory_delta_mib"] = check_memory(plan, evidence, candidate, against, label, found)
        result["reading"] = reading(plan, result)
        comparisons.append(result)
    side = [check_side(plan, runs, entry, found) for entry in secondary]

    verdict["verdict"], verdict["reasons"] = decide(plan, found, comparisons)
    if plan["purpose"] == "final":
        kind, why = final_class(plan, verdict["verdict"], verdict["reasons"], comparisons, side)
        verdict["final_class"] = kind
        if why:
            verdict["reasons"] = sorted(verdict["reasons"] + [why])
    verdict["numbers"] = {"comparisons": comparisons + side, "details": sorted(found.details)}
    return verdict


def render(verdict):
    return json.dumps(verdict, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def main(argv):
    if len(argv) != 3:
        sys.stderr.write("usage: judge.py plan.json evidence.json\n")
        return 2
    with open(argv[1], "rb") as plan, open(argv[2], "rb") as evidence:
        sys.stdout.write(render(judge(plan.read(), evidence.read())))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
