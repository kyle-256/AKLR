"""What the card check found, from the plan and what serve.py wrote.

    python3 -I judge.py --plan DIR --runs DIR

``--runs`` holds one directory a server, g<group>-<arm>; judge.json is written there. A question ends as ``failed``,
``undecided``, ``wired_native`` (AKLR was asked and handed the call back) or ``wired_numbers_unchecked`` (a kernel
served: its numbers are not judged here). Nothing that could not be compared counts as passing.
"""

import argparse
import json
import sys
from pathlib import Path

FAILED, UNDECIDED, REFUSED = "failed", "undecided", "refused"
UNSERVED, SERVED = "wired_native", "wired_numbers_unchecked"


class Run:
    """One server: serve.py's facts and the probe's lines of all its processes."""

    def __init__(self, path):
        self.facts = json.loads((path / "facts.json").read_text())
        self.wrapped, self.missing, self.calls = set(), {}, {}
        for file in sorted((path / "calls").glob("calls-*.jsonl")):
            for text in file.read_text(errors="replace").splitlines():
                try:
                    line = json.loads(text)
                except ValueError:  # a process stopped while writing
                    continue
                if "wrapped" in line:
                    self.wrapped |= set(line["wrapped"])
                    self.missing |= line["missing"]
                else:
                    self.calls.setdefault(line["target"], []).append(line)

    def fault(self):
        """What kept the server from answering every request, or None."""
        if not self.facts["ready"] or self.facts["fault"]:
            return self.facts["fault"] or "the server was not ready"
        answers = [a for one in self.facts.get("passes", []) for a in one] + self.facts.get("load", [])
        if bad := [a for a in answers if a.get("status") != 200]:
            return (
                f"{len(bad)} of {len(answers)} requests failed: {bad[0].get('error', bad[0].get('status'))}"
            )
        return None if answers else "no request was made"

    def texts(self, number):
        return [a.get("text_sha256") for a in self.facts["passes"][number]]

    def outputs(self, target, number):
        """{(rank, digest of the inputs): what each such call returned} in the serial requests of pass ``number``.
        Calls are matched by what they were given, not by their place: an engine that schedules ahead runs a step
        more or less between two requests."""
        found = {}
        for line in self.calls.get(target, []):
            if line["window"].startswith(f"s{number}.") and line.get("in") and line.get("out"):
                found.setdefault((line["rank"], line["in"]), []).append(line["out"])
        return found


def answers(run, target, contract):
    return [(m, a) for line in run.calls.get(target, []) for c, m, a in line["asked"] if c == contract]


def wiring(run, target, contract):
    """(outcome, why) from the patched server with its graphs on."""
    if target not in run.wrapped:
        return (
            UNDECIDED,
            f"the probe did not wrap {target}: {run.missing.get(target, 'no process wrapped it')}",
        )
    if not run.calls.get(target):
        return UNDECIDED, "not reached: the sampled function was never called"
    if raised := [line["raised"] for line in run.calls[target] if "raised" in line]:
        return FAILED, f"the call site raised: {raised[0]}"
    if not (asked := answers(run, target, contract)):
        return FAILED, f"not routed: the function ran and AKLR was never asked for {contract}"
    if any(a == "served" and m in ("dispatch", "serving") for m, a in asked):
        return SERVED, "a AKLR kernel served calls"
    return (
        UNSERVED,
        f"AKLR handed every call back: {', '.join(sorted({a for _, a in asked if a != 'served'}))}",
    )


def compare(first, second):
    """(calls of ``second`` given what a call of ``first`` was given, those that returned what none of them did)."""
    shared = [(key, out) for key, outs in second.items() if key in first for out in outs]
    return len(shared), sum(out not in first[key] for key, out in shared)


def returns_tensors(run, target):
    return any(line.get("out_shapes") for line in run.calls.get(target, []))


def equality(native, off, target, contract, alone):
    """(outcome or None where it holds, why): with AKLR handing every call back, the patch changes no output."""
    if fault := native.fault():
        return UNDECIDED, f"the server without the patch did not run: {fault}"
    if fault := off.fault():
        return FAILED, f"the patched server with the contracts off did not run: {fault}"
    if any(a == "served" for _, a in answers(off, target, contract)):
        return UNDECIDED, "AKLR_DISABLE did not take: AKLR still serves calls"
    one, two = native.outputs(target, 1), native.outputs(target, 2)
    if native.texts(0) != native.texts(1) or compare(one, two)[1] or compare(two, one)[1]:
        return (
            UNDECIDED,
            "without the patch the engine differs from itself: equality bit for bit cannot be asked",
        )
    compared, differing = compare(one, off.outputs(target, 1))
    if differing:
        return (
            FAILED,
            f"{differing} of {compared} calls returned what the unpatched engine never did for the same inputs",
        )
    if off.texts(0) != native.texts(0):
        if alone:
            return FAILED, "the answers differ from the unpatched engine's"
        return UNDECIDED, "the answers of this shared server differ: serve its questions apart"
    if not compared:
        return UNDECIDED, "no call could be compared: no inputs in common, or none written down"
    if not returns_tensors(native, target):
        return UNDECIDED, "the function returns no tensor: only the answers' text was compared"
    return None, f"{compared} calls bit for bit as unpatched, and the same answers"


def judged(plan, runs, name, question):
    if question["refused"]:
        return REFUSED, question["refused"]
    number = next(k for k, g in enumerate(plan["groups"]) if name in g["questions"])
    arms = {arm: runs / f"g{number}-{arm}" for arm in ("P", "N", "F")}
    if absent := [arm for arm, path in arms.items() if not (path / "facts.json").is_file()]:
        return UNDECIDED, [f"these arms did not run: {', '.join(absent)}"]
    graphs, native, off = (Run(arms[arm]) for arm in ("P", "N", "F"))
    target, contract = question["target"], question["contract"]
    found = []
    if fault := graphs.fault():
        # the same machine serves without the patch, so the fault is the patch's to answer for
        found.append((UNDECIDED if native.fault() else FAILED, f"the patched server did not run: {fault}"))
    else:
        found.append(wiring(graphs, target, contract))
        if graphs.facts["tracebacks"] > native.facts["tracebacks"]:
            found.append((FAILED, "the patched server logs tracebacks the unpatched one does not"))
    alone = len(plan["groups"][number]["questions"]) == 1
    found.append(equality(native, off, target, contract, alone))
    outcomes = [outcome for outcome, _ in found]
    for outcome in (FAILED, UNDECIDED, UNSERVED, SERVED):
        if outcome in outcomes:
            return outcome, [why for _, why in found]
    raise AssertionError(outcomes)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    args = parser.parse_args(argv)
    plan = json.loads((args.plan / "plan.json").read_text())
    said = {}
    for name, question in plan["questions"].items():
        outcome, why = judged(plan, args.runs, name, question)
        said[name] = {"outcome": outcome, "why": why}
        print(name, outcome, "; ".join(why))
    (args.runs / "judge.json").write_text(json.dumps(said, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
