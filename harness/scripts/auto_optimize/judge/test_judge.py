#!/usr/bin/env python3
"""Tests of judge.py: ``python3 -I test_judge.py [path/to/judge.py]``.

One clean experiment that must be kept, and for every rule a change to it that the rule has to catch (or, where the
rule has a tolerated side, a change it has to let through). All numbers are made up."""

import ast
import contextlib
import copy
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

JUDGE = Path(__file__).resolve().with_name("judge.py")


def load_judge(path):
    spec = importlib.util.spec_from_file_location("judge_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NOISE = (0.0, 0.001, -0.001, 0.0005)


def stamp(minute):
    return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minute)).isoformat()


def make_run(arm, block, position, *, tree, gain=1.0, cards=(0, 1), minute=None):
    start = block * 100 + position * 20 if minute is None else minute
    return {
        "run_id": f"{arm}-{block}",
        "arm": arm,
        "tree": tree,
        "measured": "m-" + tree,
        "block": block,
        "position": position,
        "started_at": stamp(start),
        "ended_at": stamp(start + 10),
        "cards": list(cards),
        "env_hash": "env",
        "workload_hash": "load",
        "requests": 100,
        "errors": 0,
        "metrics": {"16": {"tps": 100.0 * gain * (1 + NOISE[block % 4]), "p90": 50.0}},
    }


def arm(tree, role):
    return {"tree": tree, "measured": "m-" + tree, "role": role, "changes": []}


def count(arm_name, rank, kernel, calls, *, rows=64, steps=36, lost=0):
    return {
        "arm": arm_name,
        "rank": rank,
        "phase": "decode",
        "rows": rows,
        "kernel": kernel,
        "calls": calls,
        "steps": steps,
        "graph_launches_without_kernels": lost,
    }


def route(arm_name, rank, op, served, reason="", rows=64):
    return {"arm": arm_name, "rank": rank, "op": op, "rows": rows, "served": served, "reason": reason}


def clean():
    """(plan, evidence) of an experiment that passes every rule: +3 % at concurrency 16, four pairs."""
    plan = {
        "rules_version": "v2.4",
        "id": "example",
        "point": {"model": "M", "framework": "F", "gpus": 2, "concurrency": [16], "workload": "W"},
        "purpose": "candidate",
        "arms": {"base": arm("t0", "best"), "cand": arm("t1", "candidate")},
        "compare": [{"candidate": "cand", "against": "base"}],
        "pairs": 4,
        "spec_decode": False,
        "objective": {"metric": "tps", "at": "16", "direction": "higher", "min_gain": 0.005},
        "guards": [{"metric": "p90", "at": "16", "direction": "lower", "max_regression": 0.02}],
        "expected_calls": [
            {
                "id": "e1",
                "arm": "cand",
                "op": "op_a",
                "rows": 64,
                "kernel": "new_kernel",
                "displaces": ["native_kernel"],
                "phase": "decode",
                "per_step": 1,
                "allow_fallback": [],
            }
        ],
        "accuracy": {"suite": "s", "rule": {"max_drop": 0.005}},
        "memory": {"max_regression_mib": 256},
    }
    runs = []
    for block in range(4):
        order = ("base", "cand") if block % 2 == 0 else ("cand", "base")
        for position, name in enumerate(order):
            tree = "t0" if name == "base" else "t1"
            runs.append(make_run(name, block, position, tree=tree, gain=1.0 if name == "base" else 1.03))
    routes, counts = [], []
    for rank in range(2):
        routes += [route("base", rank, "op_a", False, "no_route"), route("cand", rank, "op_a", True)]
        routes += [route("base", rank, "op_b", True, rows=8), route("cand", rank, "op_b", True, rows=8)]
        counts += [count("base", rank, "new_kernel", 0), count("cand", rank, "new_kernel", 36)]
        counts += [count("base", rank, "native_kernel", 36), count("cand", rank, "native_kernel", 0)]
    evidence = {
        "runs": runs,
        "n_ranks": 2,
        "routes": routes,
        "kernel_counts": counts,
        "accuracy": {"base": [0.951, 0.952], "cand": [0.951, 0.952]},
        "memory": {"base": [1000, 1000], "cand": [1010, 1010]},
        "sources": [],
    }
    return plan, evidence


def final():
    """The same candidate judged at the end: +3 % over the start arm, equal to the intact arm."""
    plan, evidence = clean()
    plan["purpose"] = "final"
    plan["arms"] = {
        "start": arm("t0", "start"),
        "cand": arm("t1", "candidate"),
        "intact": arm("t2", "intact"),
    }
    plan["compare"] = [{"candidate": "cand", "against": "start"}, {"candidate": "cand", "against": "intact"}]
    for table in ("runs", "routes", "kernel_counts"):
        for entry in evidence[table]:
            if entry["arm"] == "base":
                entry["arm"] = "start"
                if table == "runs":
                    entry["run_id"] = f"start-{entry['block']}"
    for table in ("accuracy", "memory"):
        evidence[table]["start"] = evidence[table].pop("base")
    orders = (("start", "cand", "intact"), ("intact", "cand", "start"))
    gains = {"start": 1.0, "cand": 1.03, "intact": 1.03}
    runs = []
    for block in range(4):
        for position, name in enumerate(orders[block % 2]):
            tree = plan["arms"][name]["tree"]
            runs.append(make_run(name, block, position, tree=tree, gain=gains[name]))
    evidence["runs"] = runs
    return plan, evidence


def runs_of(evidence, name=None, block=None):
    return [r for r in evidence["runs"] if name in (None, r["arm"]) and block in (None, r["block"])]


def set_metric(evidence, name, metric, value, block=None):
    """value: a number, or a function of the block."""
    for run in runs_of(evidence, name, block):
        run["metrics"]["16"][metric] = value(run["block"]) if callable(value) else value


def drop(evidence, table, **match):
    evidence[table] = [e for e in evidence[table] if not all(e[k] == v for k, v in match.items())]


def edit(evidence, table, change, **match):
    hit = [e for e in evidence[table] if all(e[k] == v for k, v in match.items())]
    assert hit, (table, match)
    for entry in hit:
        entry.update(change)


def retime(evidence, name, block, minute, position=None):
    (run,) = runs_of(evidence, name, block)
    run["started_at"], run["ended_at"] = stamp(minute), stamp(minute + 10)
    if position is not None:
        run["position"] = position


class JudgeTest(unittest.TestCase):
    def judge(self, plan, evidence):
        return J.judge(json.dumps(plan).encode(), json.dumps(evidence).encode())

    def expect(self, change, verdict, code=None, *, make=clean, **fields):
        plan, evidence = make()
        change(plan, evidence)
        out = self.judge(plan, evidence)
        note = json.dumps({k: out.get(k) for k in ("verdict", "reasons", "final_class")}, ensure_ascii=False)
        note += "\n" + "\n".join(out["numbers"].get("details", []))
        self.assertEqual(out["verdict"], verdict, note)
        if code is not None:
            self.assertIn(code, out["reasons"], note)
        for key, value in fields.items():
            self.assertEqual(out.get(key), value, note)
        return out


def nothing(plan, evidence):
    pass


class Basics(JudgeTest):
    def test_clean_experiment_is_kept(self):
        jitter = lambda p, e: set_metric(
            e, "cand", "tps", lambda b: (103.0 + 0.1 * (-1) ** b) * (1 + NOISE[b])
        )
        out = self.expect(jitter, "keep", "gain_passed", lost_coverage=[])
        raw = out["numbers"]["comparisons"][0]["raw"]
        self.assertAlmostEqual(raw["gain"], 0.03, places=4)
        self.assertLess(raw["low"], raw["gain"])
        self.assertGreater(raw["high"], raw["gain"])
        self.assertNotIn("final_class", out)
        self.assertEqual(out["rules_version"], "v2.4")

    def test_same_input_same_output_and_list_order_does_not_matter(self):
        plan, evidence = clean()
        data = json.dumps(plan).encode(), json.dumps(evidence).encode()
        self.assertEqual(J.render(J.judge(*data)), J.render(J.judge(*data)))
        shuffled = copy.deepcopy(evidence)
        for name in ("runs", "routes", "kernel_counts"):
            shuffled[name].reverse()
        a, b = self.judge(plan, evidence), self.judge(plan, shuffled)
        self.assertEqual((a["verdict"], a["reasons"]), (b["verdict"], b["reasons"]))

    def test_interval_uses_one_sided_95_t(self):
        plan, evidence = clean()
        out = self.judge(plan, evidence)
        ratios = [1.03] * 4
        estimate, low, high = J.log_interval(ratios)
        self.assertEqual((estimate, low, high), (0.03, 0.03, 0.03))
        estimate, low, high = J.log_interval([1.0, 1.1])
        self.assertAlmostEqual(low, -0.2237, places=3)  # df 1: t = 6.314
        self.assertAlmostEqual(high, 0.4170, places=3)
        self.assertEqual(out["numbers"]["comparisons"][0]["pairs"], 4)

    def test_lines_of_zero_and_a_single_card_are_allowed(self):
        def zero(p, e):
            p["objective"]["min_gain"] = 0
            p["guards"][0]["max_regression"] = 0
            p["accuracy"]["rule"]["max_drop"] = 0
            e["accuracy"] = {"base": [0.951, 0.951], "cand": [0.951, 0.951]}

        self.expect(zero, "keep")

        def one_card(p, e):
            p["point"]["gpus"] = e["n_ranks"] = 1
            for table in ("routes", "kernel_counts"):
                drop(e, table, rank=1)
            for run in e["runs"]:
                run["cards"] = [0]

        self.expect(one_card, "keep")

    def test_old_plan_versions_are_read_and_others_refused(self):
        for version in ("v2.1", "v2.2", "v2.3"):
            self.expect(lambda p, e: p.update(rules_version=version), "keep")  # noqa: B023
        self.expect(lambda p, e: p.update(rules_version="v1"), "invalid", "rules_version_mismatch")

    def test_command_line(self):
        plan, evidence = clean()
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder, "plan.json"), Path(folder, "evidence.json")]
            paths[0].write_text(json.dumps(plan))
            paths[1].write_text(json.dumps(evidence))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(J.main(["judge.py", str(paths[0]), str(paths[1])]), 0)
            self.assertEqual(json.loads(out.getvalue())["verdict"], "keep")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(J.main(["judge.py"]), 2)


class Readme(unittest.TestCase):
    # codes judge.py builds from variables or conditional expressions, so the walk below cannot see them
    BUILT = (
        "bad_input env_differs workload_differs load_differs missing:env missing:workload missing:requests "
        "tree_mismatch measured_mismatch served_not_run zero_calls raw_equalized_disagree gain_unclear"
    ).split()

    def test_every_reason_code_is_explained(self):
        codes = set(self.BUILT)
        for node in ast.walk(ast.parse(JUDGE.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "flag":
                part = node.args[1]
                part = part.values[0] if isinstance(part, ast.JoinedStr) else part
                if isinstance(part, ast.Constant):
                    codes.add(part.value)
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
                for item in node.value.elts[1:]:
                    codes |= {c.value for c in ast.walk(item) if isinstance(c, ast.Constant) and c.value}
        text = Path(__file__).resolve().with_name("README.md").read_text(encoding="utf-8")
        for code in sorted(codes, key=str):
            if (
                isinstance(code, str) and re.fullmatch(r"[a-z_:]+", code) and code != "split"
            ):  # "split" is a reading
                self.assertIn("`" + code, text, code)
        self.assertGreater(len(codes), 45)


class BadInput(JudgeTest):
    def refused(self, plan_bytes, evidence_bytes):
        out = J.judge(plan_bytes, evidence_bytes)
        self.assertEqual((out["verdict"], out["reasons"]), ("invalid", ["bad_input"]), out)

    def test_text_that_is_not_plain_json(self):
        plan, evidence = clean()
        good = json.dumps(plan).encode(), json.dumps(evidence).encode()
        self.refused(b"{", good[1])
        self.refused(good[0], b"[]")
        self.refused(good[0], good[1].replace(b"1010", b"NaN", 1))
        self.refused(good[0], good[1].replace(b"1010", b"Infinity", 1))
        self.refused(good[0], good[1].replace(b'"n_ranks": 2', b'"n_ranks": 2, "n_ranks": 2'))

    def test_numbers_no_float_holds(self):
        plan, evidence = clean()
        for huge in ("1e400", "1" + "0" * 400):
            text = json.dumps(plan).replace('"min_gain": 0.005', f'"min_gain": {huge}')
            self.refused(text.encode(), json.dumps(evidence).encode())
            text = json.dumps(evidence).replace('"tps": 100.0', f'"tps": {huge}', 1)
            out = J.judge(json.dumps(plan).encode(), text.encode())
            self.assertEqual(
                (out["verdict"], "missing:objective" in out["reasons"]), ("inconclusive", True), out
            )

    def test_wrong_types(self):
        changes = [
            lambda p, e: p.pop("id"),
            lambda p, e: p.update(purpose="other"),
            lambda p, e: p.pop("point"),
            lambda p, e: p["point"].update(gpus=0),
            lambda p, e: p.update(arms={}),
            lambda p, e: p.update(arms=["base", "cand"]),
            lambda p, e: p["objective"].pop("metric"),
            lambda p, e: p["objective"].pop("at"),
            lambda p, e: p["arms"]["base"].update(role="other"),
            lambda p, e: p.update(compare=[]),
            lambda p, e: p["compare"][0].update(against="nobody"),
            lambda p, e: p["compare"][0].update(against="cand"),
            lambda p, e: p.update(pairs=0),
            lambda p, e: p.update(spec_decode="no"),
            lambda p, e: p.pop("objective"),
            lambda p, e: p["objective"].update(direction="up"),
            lambda p, e: p["objective"].update(min_gain=-0.01),
            lambda p, e: p["objective"].update(min_gain_equalized="x"),
            lambda p, e: p["guards"][0].update(max_regression=None),
            lambda p, e: p["expected_calls"][0].update(arm="nobody"),
            lambda p, e: p["expected_calls"][0].pop("rows"),
            lambda p, e: p["expected_calls"][0].update(displaces="native"),
            lambda p, e: p["expected_calls"][0].update(kernel=7),
            lambda p, e: p["expected_calls"][0].update(per_step=-1),
            lambda p, e: p["accuracy"].pop("suite"),
            lambda p, e: p["accuracy"].update(rule={"min_delta": -0.005}),
            lambda p, e: p["memory"].update(max_regression_mib="256"),
            lambda p, e: e["runs"][0].pop("arm"),
            lambda p, e: e["runs"][0].pop("block"),
            lambda p, e: e["runs"][1].update(run_id=e["runs"][0]["run_id"]),
            lambda p, e: e["runs"][0].update(errors=True),
            lambda p, e: e["runs"][0].update(cards="0,1"),
            lambda p, e: e["runs"][0].update(metrics=[1]),
            lambda p, e: e["runs"][0].update(accept_len=0),
            lambda p, e: e.update(n_ranks=0),
            lambda p, e: e["routes"][0].pop("rank"),
            lambda p, e: e["routes"][0].pop("op"),
            lambda p, e: e["routes"][0].update(served="yes"),
            lambda p, e: e["kernel_counts"][0].pop("rank"),
            lambda p, e: e["kernel_counts"][0].pop("kernel"),
            lambda p, e: e["kernel_counts"][0].pop("rows"),
            lambda p, e: e["kernel_counts"][0].update(calls=1.5),
            lambda p, e: e.update(accuracy=[0.9]),
            lambda p, e: e["memory"].update(cand=["1"]),
            lambda p, e: e.update(runs={}),
        ]
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                plan, evidence = clean()
                change(plan, evidence)
                self.refused(json.dumps(plan).encode(), json.dumps(evidence).encode())


class Identity(JudgeTest):
    def test_environment_load_and_requests_must_match(self):
        for field, value, differs, missing in (
            ("env_hash", "other", "env_differs", "missing:env"),
            ("workload_hash", "other", "workload_differs", "missing:workload"),
            ("requests", 99, "load_differs", "missing:requests"),
        ):
            self.expect(lambda p, e: e["runs"][1].update({field: value}), "invalid", differs)  # noqa: B023
            self.expect(lambda p, e: e["runs"][1].pop(field), "inconclusive", missing)  # noqa: B023

    def test_tree_and_measured_values(self):
        self.expect(lambda p, e: e["runs"][1].update(tree="t9"), "invalid", "tree_mismatch")
        self.expect(lambda p, e: e["runs"][1].update(measured="m9"), "invalid", "measured_mismatch")
        self.expect(lambda p, e: e["runs"][1].pop("tree"), "inconclusive", "missing:tree")
        self.expect(lambda p, e: p["arms"]["cand"].pop("measured"), "inconclusive", "missing:tree")

    def test_failed_and_absent_requests(self):
        self.expect(lambda p, e: e["runs"][2].update(errors=1), "invalid", "failed_requests")
        self.expect(lambda p, e: e["runs"][2].pop("errors"), "inconclusive", "missing:errors")
        self.expect(lambda p, e: [r.update(requests=0) for r in e["runs"]], "invalid", "no_requests")

    def test_cards(self):
        self.expect(lambda p, e: [r.update(cards=[0]) for r in e["runs"]], "invalid", "cards_wrong_count")
        self.expect(lambda p, e: e["runs"][0].pop("cards"), "inconclusive", "missing:cards")
        self.expect(lambda p, e: p["point"].pop("gpus"), "inconclusive", "missing:gpus")


class Pairs(JudgeTest):
    def test_pair_count(self):
        def three_of_four(p, e):
            drop(e, "runs", block=3)

        self.expect(three_of_four, "inconclusive", "pairs_short")
        self.expect(lambda p, e: drop(e, "runs", block=3, arm="cand"), "inconclusive", "pairs_short")
        self.expect(lambda p, e: p.update(pairs=3), "inconclusive", "pairs_exceed")

        def one_pair(p, e):
            p["pairs"] = 1
            e["runs"] = runs_of(e, block=0)

        self.expect(one_pair, "inconclusive", "pairs_short")

    def test_an_arm_with_no_run(self):
        out = self.expect(lambda p, e: drop(e, "runs", arm="cand"), "inconclusive", "missing:runs")
        self.assertIn("missing:runs: cand", out["numbers"]["details"])
        self.assertNotIn("missing:runs: base", out["numbers"]["details"])

    def test_a_run_with_no_partner_on_top_of_the_planned_pairs(self):
        for name, tree in (("cand", "t1"), ("base", "t0")):
            extra = lambda p, e: e["runs"].append(make_run(name, 4, 0, tree=tree))  # noqa: B023
            self.expect(extra, "inconclusive", "unpaired_run")

    def test_two_runs_of_one_arm_in_a_block(self):
        def twice(p, e):
            extra = copy.deepcopy(e["runs"][0])
            extra.update(run_id="again", started_at=stamp(900), ended_at=stamp(910))
            e["runs"].append(extra)

        self.expect(twice, "invalid", "duplicate_run")


class Order(JudgeTest):
    def test_the_same_arm_first_every_time(self):
        def base_first(p, e):
            for block in range(4):
                retime(e, "base", block, block * 100, 0)
                retime(e, "cand", block, block * 100 + 20, 1)

        self.expect(base_first, "inconclusive", "order_not_mixed")

    def in_order(self, firsts):
        """A change giving as many pairs as ``firsts``, each naming the arm that runs first in it."""

        def change(p, e):
            p["pairs"] = len(firsts)
            e["runs"] = []
            for block, first in enumerate(firsts):
                for position, name in enumerate((first, "cand" if first == "base" else "base")):
                    tree, gain = ("t0", 1.0) if name == "base" else ("t1", 1.03)
                    e["runs"].append(make_run(name, block, position, tree=tree, gain=gain))

        return change

    def test_balanced_orders_need_not_alternate(self):
        self.expect(self.in_order(["base", "cand", "cand", "base"]), "keep")  # ABBA-BAAB
        self.expect(self.in_order(["base", "base", "cand", "cand"]), "keep")
        self.expect(self.in_order(["base", "base", "cand"]), "keep")  # one more on one side

    def test_orders_out_of_balance(self):
        self.expect(self.in_order(["base"] * 7 + ["cand"]), "inconclusive", "order_not_mixed")
        self.expect(self.in_order(["cand"] * 7 + ["base"]), "inconclusive", "order_not_mixed")
        self.expect(self.in_order(["base"] * 3 + ["cand"]), "inconclusive", "order_not_mixed")  # two apart

    def test_position_says_one_thing_and_the_clock_another(self):
        def all_base_first(p, e):
            for block in range(4):
                retime(e, "base", block, block * 20)
                retime(e, "cand", block, 200 + block * 20)

        out = self.expect(all_base_first, "inconclusive", "order_not_executed")
        self.assertIn("blocks_interleaved", out["reasons"])

    def test_no_time_or_no_position(self):
        self.expect(lambda p, e: e["runs"][0].pop("ended_at"), "inconclusive", "missing:order")
        self.expect(lambda p, e: e["runs"][0].update(started_at="soon"), "inconclusive", "missing:order")
        self.expect(lambda p, e: e["runs"][0].update(ended_at=stamp(-5)), "inconclusive", "missing:order")
        self.expect(lambda p, e: e["runs"][0].pop("position"), "inconclusive", "missing:order")
        naive = "2026-01-01T00:00:00"
        self.expect(
            lambda p, e: e["runs"][0].update(started_at=naive, ended_at=naive),
            "inconclusive",
            "missing:order",
        )

    def test_epoch_seconds_are_read(self):
        def seconds(p, e):
            for run in e["runs"]:
                for name in ("started_at", "ended_at"):
                    run[name] = datetime.fromisoformat(run[name]).timestamp()

        self.expect(seconds, "keep")

    def test_back_to_back_is_not_overlap(self):
        def tight(p, e):
            for run in e["runs"]:
                minute = run["block"] * 20 + run["position"] * 10
                run["started_at"], run["ended_at"] = stamp(minute), stamp(minute + 10)

        self.expect(tight, "keep")
        self.expect(lambda p, e: (tight(p, e), e["runs"].reverse()), "keep")  # the later run listed first

    def test_a_run_that_took_no_time(self):
        self.expect(
            lambda p, e: e["runs"][0].update(ended_at=e["runs"][0]["started_at"]),
            "inconclusive",
            "missing:order",
        )

    def test_two_arms_started_together(self):
        def together(p, e):
            for run in e["runs"]:
                run["cards"] = [0, 1] if (run["arm"] == "base") == (run["block"] < 2) else [2, 3]
            retime(e, "cand", 0, 0)

        self.expect(together, "inconclusive", "order_not_executed")

    def test_offsets_are_read_as_instants(self):
        def beijing(p, e):
            for run in runs_of(e, "cand"):
                for name in ("started_at", "ended_at"):
                    zone = timezone(timedelta(hours=8))
                    run[name] = datetime.fromisoformat(run[name]).astimezone(zone).isoformat()

        self.expect(beijing, "keep")

        def one_as_seconds(p, e):
            for name in ("started_at", "ended_at"):
                e["runs"][0][name] = datetime.fromisoformat(e["runs"][0][name]).timestamp()

        self.expect(one_as_seconds, "keep")

    def test_two_runs_on_one_card_at_once(self):
        self.expect(lambda p, e: retime(e, "cand", 0, 5), "inconclusive", "runs_overlap")

    def test_pairs_side_by_side_on_other_cards_are_fine(self):
        def parallel(p, e):
            # blocks 0 and 2 on cards 0,1; blocks 1 and 3 on cards 2,3, at the same times
            for block, cards, minute in ((0, [0, 1], 0), (1, [2, 3], 0), (2, [0, 1], 100), (3, [2, 3], 100)):
                first, second = ("base", "cand") if block in (0, 3) else ("cand", "base")
                for position, name in enumerate((first, second)):
                    retime(e, name, block, minute + 20 * position, position)
                    runs_of(e, name, block)[0]["cards"] = cards

        self.expect(parallel, "keep")

    def test_pairs_interleaved_on_one_card(self):
        def interleaved(p, e):
            retime(e, "base", 0, 0)
            retime(e, "cand", 0, 120)
            retime(e, "cand", 1, 20)
            retime(e, "base", 1, 140)

        self.expect(interleaved, "inconclusive", "blocks_interleaved")

    def test_arms_on_different_cards(self):
        def own_cards(p, e):
            for run in e["runs"]:
                run["cards"] = [0, 1] if run["arm"] == "base" else [2, 3]

        self.expect(own_cards, "inconclusive", "cards_not_mixed")

        def one_arm_moves(p, e):
            for run in runs_of(e, "cand"):
                run["cards"] = [2, 3] if run["block"] % 2 else [4, 5]

        self.expect(one_arm_moves, "inconclusive", "cards_not_mixed")

        def swapped(p, e):
            for run in e["runs"]:
                run["cards"] = [0, 1] if (run["arm"] == "base") == (run["block"] < 2) else [2, 3]

        self.expect(swapped, "keep")


class Hit(JudgeTest):
    def test_a_fallback_nobody_announced(self):
        def one_rank(p, e):
            edit(e, "routes", {"served": False, "reason": "no_schema"}, arm="cand", op="op_a", rank=1)

        self.expect(one_rank, "invalid", "unexpected_fallback")

    def test_a_call_without_a_kernel_name_is_still_checked_for_fallback(self):
        def unnamed(p, e):
            for name in ("kernel", "phase", "per_step"):
                p["expected_calls"][0].pop(name)

        self.expect(unnamed, "inconclusive", "missing:hit")

        def unnamed_and_fallen(p, e):
            unnamed(p, e)
            edit(e, "routes", {"served": False, "reason": "no_schema"}, arm="cand", op="op_a")

        out = self.expect(unnamed_and_fallen, "invalid", "unexpected_fallback")
        self.assertIn("no_schema_all", out["reasons"])

    def test_an_announced_fallback_is_not_a_fault(self):
        def second_call(p, e):
            p["expected_calls"].append(
                dict(p["expected_calls"][0], rows=8, id="e2", allow_fallback=["too_small"])
            )
            for rank in range(2):
                e["routes"].append(route("cand", rank, "op_a", False, "too_small", rows=8))

        self.expect(second_call, "keep")

        def only_call_fell_back(p, e):
            p["expected_calls"][0]["allow_fallback"] = ["too_small"]
            edit(e, "routes", {"served": False, "reason": "too_small"}, arm="cand", op="op_a")

        self.expect(only_call_fell_back, "inconclusive", "missing:hit")

    def test_one_verified_call_does_not_cover_another(self):
        def second(p, e, call=None, counts=(), routes=True):
            p["expected_calls"].append(dict(p["expected_calls"][0], id="e2", rows=8, **(call or {})))
            for rank in range(2):
                if routes:
                    e["routes"].append(route("cand", rank, "op_a", True, rows=8))
                e["kernel_counts"] += [count(*c[:1], rank, *c[1:2], c[2], rows=8, lost=c[3]) for c in counts]

        new = [("base", "new_kernel", 0, 0), ("cand", "new_kernel", 36, 0)]
        native = [("base", "native_kernel", 36, 0), ("cand", "native_kernel", 0, 0)]
        self.expect(lambda p, e: second(p, e, counts=new + native), "keep")
        gaps = {
            "no count": dict(counts=native + new[:1]),
            "blind zero": dict(counts=native + [new[0], ("cand", "new_kernel", 0, 2)]),
            "no route": dict(counts=new + native, routes=False),
            "no kernel": dict(counts=new + native, call={"kernel": None}),
            "per_step 0": dict(counts=new + native, call={"per_step": 0}),
            "lossy mismatch": dict(counts=native + [new[0], ("cand", "new_kernel", 18, 2)]),
        }
        for name, gap in gaps.items():
            with self.subTest(name):
                self.expect(lambda p, e: second(p, e, **gap), "inconclusive", "missing:hit")  # noqa: B023

    def test_fewer_ranks_than_the_plan_has_cards(self):
        def one_rank(p, e):
            e["n_ranks"] = 1
            for table in ("routes", "kernel_counts"):
                drop(e, table, rank=1)

        self.expect(one_rank, "invalid", "missing_rank")

    def test_the_log_says_served_and_the_trace_has_none(self):
        self.expect(
            lambda p, e: edit(e, "kernel_counts", {"calls": 0}, arm="cand", kernel="new_kernel", rank=1),
            "invalid",
            "served_not_run",
        )

    def test_no_call_and_no_route_record(self):
        def nothing_at_all(p, e):
            drop(e, "routes", arm="cand", op="op_a")
            edit(e, "kernel_counts", {"calls": 0}, arm="cand", kernel="new_kernel")

        out = self.expect(nothing_at_all, "invalid", "zero_calls")
        self.assertNotIn("served_not_run", out["reasons"])

    def test_no_route_record(self):
        self.expect(lambda p, e: drop(e, "routes", arm="cand", op="op_a"), "inconclusive", "missing:hit")

    def test_counts_that_do_not_add_up(self):
        half = lambda p, e: edit(e, "kernel_counts", {"calls": 18}, arm="cand", kernel="new_kernel")
        self.expect(half, "invalid", "count_mismatch")
        double = lambda p, e: edit(e, "kernel_counts", {"calls": 72}, arm="cand", kernel="new_kernel")
        self.expect(double, "invalid", "count_mismatch")

        def lost_kernels(p, e):
            edit(
                e,
                "kernel_counts",
                {"calls": 18, "graph_launches_without_kernels": 3},
                arm="cand",
                kernel="new_kernel",
            )

        self.expect(lost_kernels, "inconclusive", "missing:hit")

    def test_per_step_is_the_difference_from_the_other_arm(self):
        def shared_name(p, e):
            edit(e, "kernel_counts", {"calls": 36}, arm="base", kernel="new_kernel")
            edit(e, "kernel_counts", {"calls": 72}, arm="cand", kernel="new_kernel")

        self.expect(shared_name, "keep")
        self.expect(
            lambda p, e: edit(e, "kernel_counts", {"calls": 36}, arm="base", kernel="new_kernel"),
            "invalid",
            "count_mismatch",
        )

    def test_a_call_with_no_planned_count(self):
        def unplanned(p, e, cand=36, base=0, other=None):
            del p["expected_calls"][0]["per_step"]
            edit(e, "kernel_counts", {"calls": cand}, arm="cand", kernel="new_kernel")
            edit(e, "kernel_counts", {"calls": base}, arm="base", kernel="new_kernel")
            if other is not None:
                edit(e, "kernel_counts", {"calls": other}, arm="cand", kernel="new_kernel", rank=1)

        for calls in (36, 72):
            out = self.expect(lambda p, e: unplanned(p, e, cand=calls), "keep")  # noqa: B023
            self.assertEqual(out["notes"], ["per_step_not_predicted"])
        self.assertEqual(self.expect(nothing, "keep")["notes"], [])
        for gap in ({"cand": 18}, {"base": 36, "cand": 72}, {"other": 72}):
            with self.subTest(gap):
                self.expect(lambda p, e: unplanned(p, e, **gap), "inconclusive", "missing:hit")  # noqa: B023
        self.expect(lambda p, e: unplanned(p, e, other=0), "invalid", "served_not_run")
        no_row = lambda p, e: (unplanned(p, e), drop(e, "kernel_counts", arm="base", kernel="new_kernel"))
        self.expect(no_row, "inconclusive", "missing:hit")
        native = lambda p, e: (
            unplanned(p, e),
            edit(e, "kernel_counts", {"calls": 36}, arm="cand", kernel="native_kernel"),
        )
        self.expect(native, "invalid", "native_not_displaced")

    def test_an_unplanned_count_is_not_covered_by_another_call_that_is(self):
        def second(cand, base=0):
            def change(p, e):
                call = {"id": "e2", "arm": "cand", "op": "op_c", "rows": 8, "kernel": "k2", "phase": "decode"}
                p["expected_calls"].append(call)
                for rank in range(2):
                    e["routes"] += [route("base", rank, "op_c", False, "no_route", rows=8)]
                    e["routes"] += [route("cand", rank, "op_c", True, rows=8)]
                    e["kernel_counts"] += [count("base", rank, "k2", base, rows=8)]
                    e["kernel_counts"] += [count("cand", rank, "k2", cand[rank], rows=8)]

            return change

        self.expect(second((36, 36)), "keep")
        for change in (second((36, 72)), second((18, 18)), second((72, 72), base=36)):
            self.expect(change, "inconclusive", "missing:hit")

    def speculative(self, count_rows="VERIFY bs=16", tokens=4, **edits):
        """The call's counts filed under a step name, its route records under the rows the op is given."""

        def change(p, e):
            call = p["expected_calls"][0]
            if count_rows is not None:
                call["count_rows"] = count_rows
                for entry in e["kernel_counts"]:
                    entry["rows"] = count_rows
            if tokens is not None:
                call["tokens_per_request"] = tokens
            call.update(edits)

        return change

    def test_counts_under_a_speculative_step_name(self):
        for name in ("VERIFY bs=16", "DRAFT bs=16"):
            with self.subTest(name):
                self.assertEqual(self.expect(self.speculative(name), "keep")["notes"], ["count_rows_mapped"])
        unplanned = self.expect(self.speculative(per_step=None), "keep")
        self.assertEqual(unplanned["notes"], ["count_rows_mapped", "per_step_not_predicted"])
        self.assertEqual(self.expect(self.speculative(None, None), "keep")["notes"], [])
        self.assertEqual(self.expect(self.speculative(None, 4), "keep")["notes"], [])

    def test_a_step_name_must_give_the_call_s_rows(self):
        for name, tokens in (
            ("VERIFY bs=16", 8),
            ("VERIFY bs=8", 4),
            ("VERIFY bs=16", None),
            ("EXTEND bs=16", 4),
            ("VERIFY bs=16 toks=64", 4),
            ("VERIFY bs=064", 1),
            (64, 1),
        ):
            with self.subTest(name=name, tokens=tokens):
                out = self.expect(self.speculative(name, tokens), "inconclusive", "missing:hit")
                self.assertEqual(out["notes"], [])

    def test_a_step_name_s_counts_are_read_like_rows(self):
        def zero(p, e):
            self.speculative()(p, e)
            edit(e, "kernel_counts", {"calls": 0}, arm="cand", kernel="new_kernel")

        self.expect(zero, "invalid", "served_not_run")

        def same_native(p, e):
            self.speculative()(p, e)
            edit(e, "kernel_counts", {"calls": 36}, arm="cand", kernel="native_kernel")

        self.expect(same_native, "invalid", "native_not_displaced")

        def not_filed(p, e):
            self.speculative()(p, e)
            edit(e, "kernel_counts", {"rows": 64})

        self.expect(not_filed, "inconclusive", "missing:hit")

        def uneven(p, e):
            self.speculative(per_step=None)(p, e)
            edit(e, "kernel_counts", {"calls": 72}, arm="cand", kernel="new_kernel", rank=1)

        self.expect(uneven, "inconclusive", "missing:hit")

    def test_the_route_is_still_looked_up_by_rows(self):
        def declined(p, e):
            self.speculative()(p, e)
            edit(e, "routes", {"served": False, "reason": "no_route"}, arm="cand", op="op_a")

        self.expect(declined, "invalid", "unexpected_fallback")

    def test_step_name_fields_of_the_wrong_type_are_bad_input(self):
        for name, value in (("count_rows", 1.5), ("tokens_per_request", 0), ("tokens_per_request", "4")):
            with self.subTest(name=name, value=value):
                self.expect(lambda p, e: p["expected_calls"][0].update({name: value}), "invalid", "bad_input")  # noqa: B023

    def test_a_bad_step_name_is_not_covered_by_another_call_that_is_verified(self):
        def second(p, e):
            call = dict(p["expected_calls"][0], id="e2", op="op_c", rows=8, count_rows="VERIFY bs=8")
            p["expected_calls"].append(dict(call, tokens_per_request=4))
            for rank in range(2):
                e["routes"] += [route("base", rank, "op_c", False, "no_route", rows=8)]
                e["routes"] += [route("cand", rank, "op_c", True, rows=8)]

        self.expect(second, "inconclusive", "missing:hit")

    def test_per_step_zero_proves_nothing(self):
        def ported(p, e):
            p["expected_calls"][0]["per_step"] = 0
            edit(e, "kernel_counts", {"calls": 36}, arm="base", kernel="new_kernel")

        self.expect(ported, "inconclusive", "missing:hit")

    def test_the_replaced_kernel_must_run_less(self):
        self.expect(
            lambda p, e: edit(e, "kernel_counts", {"calls": 36}, arm="cand", kernel="native_kernel"),
            "invalid",
            "native_not_displaced",
        )
        self.expect(
            lambda p, e: drop(e, "kernel_counts", arm="cand", kernel="native_kernel"),
            "inconclusive",
            "missing:hit",
        )
        self.expect(
            lambda p, e: drop(e, "kernel_counts", arm="base", kernel="native_kernel"),
            "inconclusive",
            "missing:hit",
        )

    def test_a_count_that_is_not_there(self):
        self.expect(
            lambda p, e: drop(e, "kernel_counts", arm="cand", kernel="new_kernel"),
            "inconclusive",
            "missing:hit",
        )
        self.expect(
            lambda p, e: drop(e, "kernel_counts", arm="base", kernel="new_kernel"),
            "inconclusive",
            "missing:hit",
        )
        self.expect(
            lambda p, e: edit(e, "kernel_counts", {"steps": 0}, arm="cand", kernel="new_kernel"),
            "inconclusive",
            "missing:hit",
        )
        self.expect(lambda p, e: p.update(expected_calls=[]), "inconclusive", "missing:hit")

    def test_a_zero_from_a_trace_that_lost_kernels(self):
        def blind(p, e):
            edit(
                e,
                "kernel_counts",
                {"calls": 0, "graph_launches_without_kernels": 2},
                arm="cand",
                kernel="new_kernel",
            )

        out = self.expect(blind, "inconclusive", "missing:hit")
        self.assertNotIn("served_not_run", out["reasons"])
        self.expect(
            lambda p, e: edit(e, "kernel_counts", {"graph_launches_without_kernels": 2}, arm="base"),
            "inconclusive",
            "missing:hit",
        )

    def test_no_count_from_a_trace_that_lost_kernels_is_used(self):
        """Lost kernels hide calls, so a non-zero count misleads too: a low reference count makes the difference look
        larger, a low native count looks like a replacement."""

        def partly_replaced(p, e, lost):
            edit(
                e,
                "kernel_counts",
                {"calls": 18, "graph_launches_without_kernels": lost},
                arm="cand",
                kernel="native_kernel",
            )

        self.expect(lambda p, e: partly_replaced(p, e, 0), "keep")
        self.expect(lambda p, e: partly_replaced(p, e, 1), "inconclusive", "missing:hit")
        for arm_name, kernel in (("cand", "new_kernel"), ("base", "native_kernel")):  # both counts as planned
            change = lambda p, e: edit(
                e,
                "kernel_counts",
                {"graph_launches_without_kernels": 1},
                arm=arm_name,  # noqa: B023
                kernel=kernel,  # noqa: B023
            )
            out = self.expect(change, "inconclusive", "missing:hit")
            self.assertNotIn("count_mismatch", out["reasons"])

    def test_every_card_has_its_record(self):
        self.expect(lambda p, e: drop(e, "routes", rank=1, arm="cand", op="op_a"), "invalid", "missing_rank")
        self.expect(lambda p, e: drop(e, "kernel_counts", rank=1, arm="cand"), "invalid", "missing_rank")
        self.expect(lambda p, e: drop(e, "routes", rank=1, arm="cand", op="op_b"), "invalid", "missing_rank")
        self.expect(lambda p, e: e.update(n_ranks=1), "invalid", "missing_rank")
        self.expect(lambda p, e: e.pop("n_ranks"), "inconclusive", "missing:hit")

    def test_a_record_twice(self):
        self.expect(lambda p, e: e["routes"].append(dict(e["routes"][0])), "invalid", "duplicate_record")
        self.expect(
            lambda p, e: e["kernel_counts"].append(dict(e["kernel_counts"][0])), "invalid", "duplicate_record"
        )


class Coverage(JudgeTest):
    def fall(self, reason, **more):
        def change(p, e):
            edit(e, "routes", {"served": False, "reason": reason}, arm="cand", op="op_b")

        return change

    def test_not_qualified_is_listed_and_judged_on(self):
        out = self.expect(self.fall("not_qualified"), "keep")
        self.assertEqual(
            out["lost_coverage"],
            [{"arm": "cand", "op": "op_b", "rows": 8, "reason": "not_qualified", "ranks": [0, 1]}],
        )

    def test_any_other_reason_is_breakage(self):
        out = self.expect(self.fall("no_schema"), "invalid", "broke_other_rows")
        self.assertEqual(out["lost_coverage"][0]["reason"], "no_schema")

    def test_a_row_neither_arm_serves_is_not_lost(self):
        def never(p, e):
            for rank in range(2):
                e["routes"] += [route(name, rank, "op_c", False, "no_route") for name in ("base", "cand")]

        self.expect(never, "keep", lost_coverage=[])

    def test_an_expected_row_may_fall_back_for_a_listed_reason(self):
        def expected_row(p, e):
            p["expected_calls"].append(
                dict(p["expected_calls"][0], op="op_b", rows=8, id="e2", allow_fallback=["x"])
            )
            self.fall("x")(p, e)

        self.expect(expected_row, "keep")

    def reference_also_reached(self, e, rows, served=True, op="op_b"):
        for rank in range(2):
            e["routes"].append(route("base", rank, op, served, "" if served else "no_route", rows=rows))

    def test_a_row_the_candidate_s_traffic_never_reached_is_not_compared(self):
        out = self.expect(lambda p, e: self.reference_also_reached(e, 9), "keep", lost_coverage=[])
        self.assertEqual(out["unseen_rows"], [{"arm": "cand", "op": "op_b", "rows": 9}])
        self.assertEqual(out["notes"], ["unseen_not_checked"])

        def checked(p, e):
            self.reference_also_reached(e, 9)
            e["static_lost"] = []

        self.assertEqual(self.expect(checked, "keep")["notes"], [])
        nothing_unseen = self.expect(nothing, "keep", unseen_rows=[])
        self.assertEqual(nothing_unseen["notes"], [])
        out = self.expect(
            lambda p, e: self.reference_also_reached(e, 9, served=False), "keep", unseen_rows=[]
        )

    def test_an_op_the_candidate_says_nothing_of(self):
        out = self.expect(
            lambda p, e: drop(e, "routes", arm="cand", op="op_b"), "inconclusive", "missing:coverage"
        )
        self.assertEqual(out["lost_coverage"][0]["reason"], "no_record")
        self.assertEqual(out["unseen_rows"], [])

    def test_a_row_the_candidate_ran_without_a_route_record_is_missing(self):
        def ran(name, steps):
            def change(p, e):
                self.reference_also_reached(e, 9)
                for rank in range(2):
                    e["kernel_counts"].append(count(name, rank, "native_kernel", steps, rows=9, steps=steps))

            return change

        out = self.expect(ran("cand", 36), "inconclusive", "missing:coverage", unseen_rows=[])
        self.assertEqual([(x["rows"], x["reason"]) for x in out["lost_coverage"]], [(9, "no_record")])
        for idle in (ran("cand", 0), ran("base", 36)):
            self.expect(idle, "keep", lost_coverage=[])

    def test_a_record_at_another_row_does_not_show_the_op_was_reached(self):
        def elsewhere(p, e):
            drop(e, "routes", arm="cand", op="op_b")
            e["routes"] += [route("cand", rank, "op_b", False, "no_schema", rows=32) for rank in range(2)]

        out = self.expect(elsewhere, "inconclusive", "missing:coverage", unseen_rows=[])
        self.assertEqual([(x["rows"], x["reason"]) for x in out["lost_coverage"]], [(8, "no_record")])

    def test_an_expected_row_that_was_never_reached_is_missing(self):
        def expected_row(p, e):
            p["expected_calls"].append(dict(p["expected_calls"][0], op="op_b", rows=9, id="e2"))
            self.reference_also_reached(e, 9)

        out = self.expect(expected_row, "inconclusive", "missing:coverage", unseen_rows=[])
        self.assertIn("missing:hit", out["reasons"])

    def static(self, reason, rows=77, arm_name="cand", op="op_b"):
        def change(p, e):
            e["static_lost"] = [{"arm": arm_name, "op": op, "rows": rows, "reason": reason}]

        return change

    def test_rows_found_lost_from_the_trees_are_listed_and_judged_like_the_rest(self):
        out = self.expect(self.static("not_qualified"), "keep")
        row = {
            "arm": "cand",
            "op": "op_b",
            "rows": 77,
            "reason": "not_qualified",
            "ranks": [],
            "source": "static",
        }
        self.assertEqual(out["lost_coverage"], [row])
        self.expect(self.static("no_schema"), "invalid", "broke_other_rows")
        self.assertEqual(self.expect(self.static("no_schema", arm_name="base"), "keep")["lost_coverage"], [])
        self.expect(self.static("not_qualified", rows=64, op="op_a"), "invalid", "unexpected_fallback")
        self.expect(self.static("not_qualified", arm_name="nobody"), "invalid", "bad_input")
        whole = {"arm": "cand", "op": "op_b", "rows": 1, "reason": "not_qualified"}
        for broken in (
            {"arm": "cand"},
            {"arm": "cand", "op": "op_b", "rows": 1},
            dict(whole, op=7),
            dict(whole, arm=7),
        ):
            self.expect(lambda p, e: e.update(static_lost=[broken]), "invalid", "bad_input")  # noqa: B023

    def test_one_expected_call_s_reasons_do_not_excuse_another(self):
        def two_calls(p, e):
            p["expected_calls"][0]["allow_fallback"] = ["x"]
            p["expected_calls"].append(
                dict(p["expected_calls"][0], op="op_b", rows=8, id="e2", allow_fallback=[])
            )
            self.static("x", rows=8)(p, e)

        self.expect(two_calls, "invalid", "unexpected_fallback")

    def test_a_lost_expected_row_needs_its_reason_listed(self):
        def expected_row(p, e, allow):
            p["expected_calls"].append(
                dict(p["expected_calls"][0], op="op_b", rows=8, id="e2", allow_fallback=allow)
            )
            self.fall("not_qualified")(p, e)

        self.expect(lambda p, e: expected_row(p, e, []), "invalid", "unexpected_fallback")
        out = self.expect(lambda p, e: expected_row(p, e, ["not_qualified"]), "keep")
        self.assertEqual(len(out["lost_coverage"]), 1)


def parts(value, path=()):
    """The path of every single thing in a piece of evidence: each key and each list element, at every depth."""
    children = (
        value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    )
    for key, child in children:
        yield (*path, key)
        yield from parts(child, (*path, key))


def without(evidence, path):
    out = copy.deepcopy(evidence)
    node = out
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]
    return out


def why_harmless(plan, evidence, path):
    """Why a keep may stand with this one thing taken away, None if it may not."""
    table = path[0]
    if table == "sources":
        return "file paths for people, not read"
    if table == "accuracy" and len(path) == 3 and path[1] == "cand":
        return "the candidate needs one score (the reference needs two)"
    if table == "memory" and len(path) == 3 and len(evidence["memory"][path[1]]) > 1:
        return "another peak reading of the arm remains"
    entry = evidence[table][path[1]] if table in ("routes", "kernel_counts", "runs") and len(path) > 1 else {}
    if table == "routes" and path[2:] == ("reason",) and (entry["served"] or entry["arm"] != "cand"):
        return "the reason is read only where the candidate does not serve"
    intact = "intact" in plan["arms"]
    if intact and (entry.get("arm") == "intact" and table != "runs" or path[1:2] == ("intact",)):
        return "the intact arm's wiring, traces, accuracy and memory are not read"
    if intact and entry.get("arm") == "intact" and path[2:] in (("metrics", "16", "p90"),):
        return "guards are judged against the start arm only"
    return None


class Withheld(JudgeTest):
    def still_kept(self, make):
        plan, evidence = make()
        good = self.judge(plan, evidence)
        self.assertEqual(good["verdict"], "keep")
        for path in parts(evidence):
            out = self.judge(plan, without(evidence, path))
            if out["verdict"] == "keep" and out.get("final_class") == good.get("final_class"):
                yield plan, evidence, path

    def test_no_single_missing_thing_goes_unnoticed(self):
        for make in (clean, final):
            with self.subTest(make.__name__):
                kept = list(self.still_kept(make))
                unexplained = [
                    path for plan, evidence, path in kept if why_harmless(plan, evidence, path) is None
                ]
                self.assertEqual(unexplained, [])
                self.assertGreater(len(kept), 0)  # the walk does reach the harmless ones

    def test_a_reference_arm_that_says_nothing_of_its_wiring(self):
        silent = lambda p, e: drop(e, "routes", arm="base")
        self.expect(silent, "inconclusive", "missing:coverage")
        one_card = lambda p, e: drop(e, "routes", arm="base", op="op_b", rank=1)
        self.expect(one_card, "inconclusive", "missing:coverage")
        self.expect(
            lambda p, e: (silent(p, e), p["arms"]["base"].update(role="native")), "keep", lost_coverage=[]
        )

    def test_a_row_only_the_candidate_logs(self):
        def extra(served):
            def change(p, e):
                for rank in range(2):
                    e["routes"].append(
                        route("cand", rank, "op_n", served, "" if served else "no_route", rows=8)
                    )

            return change

        self.expect(extra(True), "keep")
        self.expect(
            extra(False), "keep", lost_coverage=[]
        )  # the reference's traffic never reached it: not compared
        half = lambda p, e: (extra(True)(p, e), drop(e, "routes", arm="cand", op="op_n", rank=1))
        self.expect(half, "invalid", "missing_rank")

    def test_a_trace_that_does_not_say_what_it_lost(self):
        def unsaid(p, e, calls_of=None, calls=None):
            if calls_of:
                edit(e, "kernel_counts", {"calls": calls}, arm="cand", kernel=calls_of)
            for entry in e["kernel_counts"]:
                del entry["graph_launches_without_kernels"]

        self.expect(unsaid, "inconclusive", "missing:hit")
        out = self.expect(lambda p, e: unsaid(p, e, "new_kernel", 0), "inconclusive", "missing:hit")
        self.assertNotIn("served_not_run", out["reasons"])


class Gain(JudgeTest):
    def test_no_gain_is_reverted(self):
        self.expect(
            lambda p, e: set_metric(e, "cand", "tps", lambda b: 100.1 * (1 + NOISE[b])),
            "revert",
            "gain_below_min",
        )

    def test_a_gain_inside_the_noise_is_left_open(self):
        values = {0: 96.0, 1: 106.0, 2: 98.0, 3: 104.0}
        self.expect(lambda p, e: set_metric(e, "cand", "tps", values.get), "inconclusive", "gain_unclear")

    def test_a_clear_but_small_estimate_is_not_kept(self):
        values = lambda b: (100.45 + 0.3 * (-1) ** b) * (1 + NOISE[b])
        self.expect(lambda p, e: set_metric(e, "cand", "tps", values), "inconclusive", "gain_unclear")

    def flat(self, p, e, base, cand):
        set_metric(e, "base", "tps", base)
        set_metric(e, "cand", "tps", cand)

    def test_exactly_on_the_line_is_kept(self):
        self.expect(lambda p, e: self.flat(p, e, 100.0, 100.5), "keep")

    def test_no_change_at_a_line_of_zero_is_neither_kept_nor_reverted(self):
        def same(p, e):
            p["objective"]["min_gain"] = 0
            self.flat(p, e, 100.0, 100.0)

        self.expect(same, "inconclusive", "gain_unclear")

    def test_lower_is_better(self):
        def latency(p, e, value):
            p["objective"] = {"metric": "lat", "at": "16", "direction": "lower", "min_gain": 0.005}
            set_metric(e, "base", "lat", 100.0)
            set_metric(e, "cand", "lat", value)

        self.expect(lambda p, e: latency(p, e, 97.0), "keep")
        self.expect(lambda p, e: latency(p, e, 103.0), "revert", "gain_below_min")

    def test_missing_or_placeholder_objective(self):
        self.expect(
            lambda p, e: runs_of(e, "cand", 0)[0]["metrics"]["16"].pop("tps"),
            "inconclusive",
            "missing:objective",
        )
        self.expect(
            lambda p, e: set_metric(e, "cand", "tps", 0, block=0), "inconclusive", "missing:objective"
        )
        self.expect(lambda p, e: runs_of(e, "base", 0)[0].pop("metrics"), "inconclusive", "missing:objective")

    def spec(self, p, e, accept=None):
        p["spec_decode"] = True
        for run in e["runs"]:
            if accept is not None:
                run["accept_len"] = accept[run["arm"]]

    def test_speculative_decoding_needs_both_numbers(self):
        self.expect(lambda p, e: self.spec(p, e), "inconclusive", "missing:accept_len")
        self.expect(lambda p, e: self.spec(p, e, {"base": 4.0, "cand": 4.0}), "keep")

        def one_arm(p, e):
            self.spec(p, e)
            for run in runs_of(e, "base"):
                run["accept_len"] = 4.0

        self.expect(one_arm, "inconclusive", "missing:accept_len")
        longer = lambda p, e: self.spec(p, e, {"base": 4.0, "cand": 4.12})
        self.expect(longer, "inconclusive", "raw_equalized_disagree")

        def both_fail(p, e):
            self.spec(p, e, {"base": 4.0, "cand": 4.0})
            set_metric(e, "cand", "tps", lambda b: 100.1 * (1 + NOISE[b]))

        self.expect(both_fail, "revert", "gain_below_min")

    def test_the_equalized_number_may_have_its_own_line(self):
        def small_after_equalizing(p, e):
            self.spec(p, e, {"base": 4.0, "cand": 4.1})

        self.expect(small_after_equalizing, "inconclusive", "raw_equalized_disagree")

        def own_line(p, e):
            small_after_equalizing(p, e)
            p["objective"]["min_gain_equalized"] = 0.001

        self.expect(own_line, "keep")

    def test_a_bench_is_never_kept(self):
        self.expect(lambda p, e: p.update(purpose="bench"), "inconclusive", "bench_never_keeps")

        def bench_without_hits(p, e):
            p["purpose"] = "bench"
            e["routes"], e["kernel_counts"] = [], []
            set_metric(e, "cand", "tps", lambda b: 99.0 * (1 + NOISE[b]))

        self.expect(bench_without_hits, "revert", "gain_below_min")


class Bench(JudgeTest):
    def one_job(self, p, e, purpose="bench", reps=30, other=None):
        """Every pair was one job alternating the two arms: no times, no positions. ``other`` alters the second run."""
        p["purpose"] = purpose
        for run in e["runs"]:
            run.update(job_id=f"job-{run['block']}", alternated_reps=reps)
            for name in ("started_at", "ended_at", "position"):
                del run[name]
        e["runs"][1].update(other or {})

    def test_arms_alternated_in_one_job_need_no_times(self):
        out = self.expect(lambda p, e: self.one_job(p, e), "inconclusive", "bench_never_keeps")
        self.assertEqual(out["reasons"], ["bench_never_keeps"])
        self.expect(lambda p, e: self.one_job(p, e, reps=10), "inconclusive", "bench_never_keeps")

        def slower(p, e):
            self.one_job(p, e)
            set_metric(e, "cand", "tps", lambda b: 99.0 * (1 + NOISE[b]))

        self.expect(slower, "revert", "gain_below_min")

    def test_the_two_arms_must_say_the_same_job_and_count(self):
        for other in ({"job_id": "elsewhere"}, {"alternated_reps": 31}):
            self.expect(lambda p, e: self.one_job(p, e, other=other), "inconclusive", "missing:order")  # noqa: B023
        self.expect(lambda p, e: self.one_job(p, e, reps=9), "inconclusive", "missing:order")
        for reps in (None, "30", 30.0):
            self.expect(lambda p, e: self.one_job(p, e, reps=reps), "inconclusive", "missing:order")  # noqa: B023
        for job in (None, "", 7):
            blank = lambda p, e: (self.one_job(p, e), [r.update(job_id=job) for r in e["runs"]])  # noqa: B023
            self.expect(blank, "inconclusive", "missing:order")

    def test_a_candidate_or_final_cannot_use_it(self):
        self.expect(lambda p, e: self.one_job(p, e, purpose="candidate"), "inconclusive", "missing:order")
        self.expect(
            lambda p, e: self.one_job(p, e, purpose="final"), "inconclusive", "missing:order", make=final
        )


class Quality(JudgeTest):
    def test_guard(self):
        self.expect(lambda p, e: set_metric(e, "cand", "p90", 51.0), "keep")
        self.expect(lambda p, e: set_metric(e, "cand", "p90", 51.1), "revert", "guard_failed:p90@16")
        higher = lambda p, e: p["guards"][0].update(direction="higher")
        self.expect(
            lambda p, e: (higher(p, e), set_metric(e, "cand", "p90", 48.9)), "revert", "guard_failed:p90@16"
        )
        self.expect(lambda p, e: p.pop("guards"), "inconclusive", "missing:guard")
        one = lambda p, e: runs_of(e, "cand", 2)[0]["metrics"]["16"].pop("p90")
        self.expect(one, "inconclusive", "missing:guard:p90@16")

    def test_accuracy(self):
        self.expect(lambda p, e: e["accuracy"].update(base=[0.951, 0.951], cand=[0.946, 0.946]), "keep")
        self.expect(lambda p, e: e["accuracy"].update(base=[0.95, 0.955], cand=[0.952, 0.953]), "keep")
        self.expect(lambda p, e: e["accuracy"].update(cand=[0.94, 0.941]), "revert", "accuracy_failed")
        self.expect(lambda p, e: p.pop("accuracy"), "inconclusive", "missing:accuracy")
        self.expect(lambda p, e: e.pop("accuracy"), "inconclusive", "missing:accuracy")
        self.expect(lambda p, e: e["accuracy"].update(base=[0.95]), "inconclusive", "missing:accuracy")
        self.expect(lambda p, e: e["accuracy"].update(cand=[]), "inconclusive", "missing:accuracy")
        self.expect(lambda p, e: e["accuracy"].update(cand=[1.0, 1.0]), "inconclusive", "missing:accuracy")
        self.expect(
            lambda p, e: e["accuracy"].update(cand=[0, 0], base=[0, 0]), "inconclusive", "missing:accuracy"
        )
        self.expect(lambda p, e: e["accuracy"].update(base=[0.95, 0.96]), "inconclusive", "quality_unknown")

    def test_the_native_arm_is_the_accuracy_reference(self):
        def native(p, e, scores):
            p["arms"]["vendor"] = arm("tn", "native")
            e["accuracy"]["vendor"] = scores

        self.expect(lambda p, e: native(p, e, [0.97, 0.971]), "revert", "accuracy_failed")
        self.expect(lambda p, e: native(p, e, [0.95, 0.951]), "keep")

    def test_memory(self):
        self.expect(lambda p, e: e["memory"].update(cand=[1256, 1000]), "keep")
        self.expect(lambda p, e: e["memory"].update(cand=[1257, 1000]), "revert", "memory_failed")
        self.expect(lambda p, e: p.pop("memory"), "inconclusive", "missing:memory")
        self.expect(lambda p, e: e.pop("memory"), "inconclusive", "missing:memory")
        self.expect(lambda p, e: e["memory"].update(cand=[0]), "inconclusive", "missing:memory")
        self.expect(lambda p, e: e["memory"].update(base=[0]), "inconclusive", "missing:memory")

    def test_the_judging_order(self):
        def bad_and_wrong(p, e):
            e["accuracy"]["cand"] = [0.90, 0.90]
            e["runs"][0]["errors"] = 1

        self.expect(bad_and_wrong, "invalid", "failed_requests")

        def bad_without_hit(p, e):
            e["accuracy"]["cand"] = [0.90, 0.90]
            e["kernel_counts"] = []

        self.expect(bad_without_hit, "revert", "accuracy_failed")

        def no_gain_without_accuracy(p, e):
            e.pop("accuracy")
            set_metric(e, "cand", "tps", lambda b: 99.0 * (1 + NOISE[b]))

        self.expect(no_gain_without_accuracy, "revert", "gain_below_min")

        def no_gain_without_hit(p, e):
            e["kernel_counts"] = []
            set_metric(e, "cand", "tps", lambda b: 99.0 * (1 + NOISE[b]))

        self.expect(no_gain_without_hit, "inconclusive", "missing:hit")


class Final(JudgeTest):
    def check(self, change, verdict, kind, code=None):
        return self.expect(change, verdict, code, make=final, final_class=kind)

    def intact_at(self, value):
        return lambda p, e: set_metric(e, "intact", "tps", lambda b: value(b) * (1 + NOISE[b]))

    def test_recovered(self):
        self.check(nothing, "keep", "recovered")

    def test_new_gain(self):
        self.check(self.intact_at(lambda b: 101.0), "keep", "new_gain")

    def flat(self, p, e, start, cand, intact):
        for name, value in (("start", start), ("cand", cand), ("intact", intact)):
            set_metric(e, name, "tps", value)

    def test_the_ends_of_the_recovered_band(self):
        self.check(
            lambda p, e: self.flat(p, e, 100.0, 100.5, 100.0), "keep", "recovered"
        )  # +min_gain exactly
        self.check(lambda p, e: self.flat(p, e, 98.0, 99.5, 100.0), "keep", "recovered")  # -min_gain exactly

    def test_the_intact_pairs_may_be_blocks_of_their_own(self):
        def apart(p, e):
            drop(e, "runs", arm="intact")
            for block in range(4):
                first, second = ("cand", "intact") if block % 2 == 0 else ("intact", "cand")
                for position, name in enumerate((first, second)):
                    tree = p["arms"][name]["tree"]
                    run = make_run(
                        name,
                        block + 4,
                        position,
                        tree=tree,
                        gain=1.03,
                        minute=1000 + block * 100 + 20 * position,
                    )
                    run["run_id"] = f"{name}-late-{block}"
                    e["runs"].append(run)

        self.check(apart, "keep", "recovered")

    def test_partial_recovery(self):
        self.check(self.intact_at(lambda b: 105.0), "keep", "insufficient", "partial_recovery")

    def test_an_interval_too_wide_to_call_recovered(self):
        self.check(
            self.intact_at(lambda b: (100.0, 106.0, 101.0, 105.0)[b]),
            "keep",
            "insufficient",
            "intact_unclear",
        )

    def test_no_gain(self):
        flat = lambda p, e: set_metric(e, "cand", "tps", lambda b: 100.05 * (1 + NOISE[b]))
        self.check(flat, "revert", "no_gain", "gain_below_min")

    def test_reverted_for_another_reason(self):
        self.check(
            lambda p, e: set_metric(e, "cand", "p90", 60.0), "revert", "insufficient", "guard_failed:p90@16"
        )

    def test_the_intact_arm_only_sets_the_class(self):
        self.check(lambda p, e: drop(e, "runs", arm="intact"), "keep", "insufficient", "intact_incomplete")
        self.check(
            lambda p, e: drop(e, "runs", arm="intact", block=3), "keep", "insufficient", "intact_incomplete"
        )
        self.check(lambda p, e: p["compare"].pop(), "keep", "insufficient", "intact_incomplete")
        slower = lambda p, e: set_metric(e, "intact", "p90", 10.0)
        self.check(slower, "keep", "recovered")

    def add_twin(self, p, e):
        """A fourth arm in every block, measured like the candidate and wired like it, balanced against the others."""
        p["arms"]["twin"] = arm("t9", "combo")
        p["expected_calls"].append(dict(p["expected_calls"][0], arm="twin", id="twin-call"))
        for table in ("routes", "kernel_counts"):
            e[table] += [dict(entry, arm="twin") for entry in e[table] if entry["arm"] == "cand"]
        for table in ("accuracy", "memory"):
            e[table]["twin"] = list(e[table]["cand"])
        for run in runs_of(e, "cand"):
            block = run["block"]
            twin = dict(run, arm="twin", run_id=f"twin-{block}", tree="t9", measured="m-t9")
            minute = block * 100 + (60 if block % 2 == 0 else -20)  # after the others, then before them
            twin["started_at"], twin["ended_at"] = stamp(minute), stamp(minute + 10)
            e["runs"].append(twin)
        for block in range(4):
            for position, run in enumerate(sorted(runs_of(e, block=block), key=lambda r: r["started_at"])):
                run["position"] = position

    def test_only_the_judged_arm_s_own_comparison_with_intact_counts(self):
        def another_arm(p, e):
            self.add_twin(p, e)
            p["compare"][1]["candidate"] = "twin"

        self.check(another_arm, "keep", "insufficient", "intact_incomplete")

        def two_judged(p, e):
            another_arm(p, e)
            p["compare"].append({"candidate": "twin", "against": "start"})

        self.check(two_judged, "keep", "insufficient", "intact_incomplete")

        def both_have_their_own(p, e):
            two_judged(p, e)
            p["compare"].append({"candidate": "cand", "against": "intact"})

        self.check(both_have_their_own, "keep", "recovered")

    def changed(self, change):
        plan, evidence = final()
        change(plan, evidence)
        return plan, evidence

    def test_a_misspelt_arm_against_intact_is_refused(self):
        wrong = lambda p, e: p["compare"][1].update(candidate="cnad")
        self.check(wrong, "invalid", "insufficient", "bad_input")

    def test_two_intact_arms_that_disagree(self):
        def two(p, e, second):
            p["arms"]["intact2"] = arm("t8", "intact")
            p["compare"].append({"candidate": "cand", "against": "intact2"})
            for run in runs_of(e, "intact"):
                again = dict(run, arm="intact2", run_id=f"intact2-{run['block']}", tree="t8", measured="m-t8")
                minute = run["block"] * 100 + 60
                again["started_at"], again["ended_at"] = stamp(minute), stamp(minute + 10)
                again["metrics"] = {"16": {"tps": second * (1 + NOISE[run["block"]]), "p90": 50.0}}
                runs_of(e, "cand", run["block"])[0]["position"] = 1
                again["position"] = 3 if run["block"] % 2 == 0 else 0
                if run["block"] % 2:
                    again["started_at"], again["ended_at"] = stamp(minute - 75), stamp(minute - 65)
                e["runs"].append(again)

        self.check(lambda p, e: two(p, e, 103.0), "keep", "recovered")
        self.check(lambda p, e: two(p, e, 101.0), "keep", "insufficient", "intact_unclear")
        out = self.judge(*self.changed(lambda p, e: two(p, e, 105.0)))
        self.assertEqual((out["verdict"], out["final_class"]), ("keep", "insufficient"), out["reasons"])

    def test_what_is_wrong_with_the_intact_runs_counts(self):
        wrong = lambda p, e: runs_of(e, "intact", 1)[0].update(env_hash="other")
        self.check(wrong, "invalid", "insufficient", "env_differs")

        def intact_always_last(p, e):
            for block in range(4):
                first, second = ("start", "cand") if block % 2 == 0 else ("cand", "start")
                for position, name in enumerate((first, second, "intact")):
                    retime(e, name, block, block * 100 + 20 * position, position)

        self.check(intact_always_last, "inconclusive", "insufficient", "order_not_mixed")

    def test_no_intact_arm(self):
        def without(p, e):
            del p["arms"]["intact"]
            p["compare"].pop()
            drop(e, "runs", arm="intact")
            for block in (1, 3):
                retime(e, "cand", block, block * 100, 0)
                retime(e, "start", block, block * 100 + 20, 1)

        self.check(without, "keep", None, "no_intact_arm")

    def test_no_start_arm(self):
        def only_intact(p, e):
            p["compare"] = [{"candidate": "cand", "against": "intact"}]
            drop(e, "runs", arm="start")
            set_metric(e, "intact", "tps", lambda b: 100.0 * (1 + NOISE[b]))
            for block in range(4):
                first, second = ("intact", "cand") if block % 2 == 0 else ("cand", "intact")
                retime(e, first, block, block * 100, 0)
                retime(e, second, block, block * 100 + 20, 1)
            for table in ("routes", "kernel_counts"):
                for entry in e[table]:
                    entry["arm"] = "intact" if entry["arm"] == "start" else entry["arm"]
            for table in ("accuracy", "memory"):
                e[table]["intact"] = e[table].pop("start")

        self.check(only_intact, "keep", "new_gain")

        def equal(p, e):
            only_intact(p, e)
            set_metric(e, "intact", "tps", lambda b: 103.0 * (1 + NOISE[b]))

        self.check(equal, "revert", "no_gain")

    def test_bad_input_still_says_the_class_is_open(self):
        self.check(lambda p, e: p.pop("pairs"), "invalid", "insufficient", "bad_input")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        JUDGE = Path(sys.argv.pop(1)).resolve()
    J = load_judge(JUDGE)
    unittest.main()
