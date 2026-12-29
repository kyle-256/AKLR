"""What the card check found, from the plan and what serve.py and shadow.py wrote.

    python3 -I judge.py --plan DIR --runs DIR

``--runs`` holds one directory a server, g<group>-<arm>; judge.json is written there. A question ends as
``comm_incomplete`` (a server's ranks no longer went in step: a rank inside a collective, or the ranks in them a
different number of times, when a request did not return), ``failed``,
``undecided``, ``wired_native`` (AKLR was asked and handed the call back), ``wired_served`` (a kernel served, and no
error of it is above the engine's) or ``wired_numbers_unchecked`` (a kernel served and arm S did not run). Nothing
that could not be compared counts as passing. Where a question had a server of its own as well as a shared one, the
outcome is that of its own, and ``together`` is that of the shared one.

judge.json also says of each server what each of its ranks did: how often AKLR served and handed back each of the
question's contracts and how often a collective was entered inside its sampled functions. Where the ranks did not do
the same, that is said and the question is not passed, whether or not the server answered.

Bits are compared inside one server on one call's inputs (probe/card_probe.py), which holds for any engine: the
engine's own function twice without the change, and twice and then as patched with every contract handed back; where
AKLR serves, the engine's answer before AKLR's run of a call and after it. Calls of the two servers that were given the
same inputs have to have answered them alike as well: that is where a change that alters something else as it loads
shows. The servers' answers are compared in text only where the engine's own two passes answer alike.

What could not be checked of the machine or of one of the question's servers (aiter.json and facts.json "unchecked") is
said, and nothing of it passes: what would have been wired ends "undecided", with "seen" saying how it would have ended.
"""

import argparse
import json
import sys
from pathlib import Path

FAILED, UNDECIDED, REFUSED = "failed", "undecided", "refused"
UNSERVED, UNCHECKED, SERVED = "wired_native", "wired_numbers_unchecked", "wired_served"
COMM = "comm_incomplete"
# of a plan made with --trial: every question that got a card ends so, and no outcome of such a run is a pass
TRIAL = "trial_only"
TRIAL_WHY = "a trial of the tool: what it found is listed, and it accepts nothing"
TABLES = ("served", "handed_back", "sampled")
# as probe/card_probe.py names it where it could not watch it
DISPATCHER = "aklr.core.runtime.dispatch._dispatcher"


class Run:
    """One server: serve.py's facts and the probe's lines of all its processes."""

    def __init__(self, path):
        self.path = path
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

    def raised(self, target):
        return next((line["raised"] for line in self.calls.get(target, []) if "raised" in line), None)


def answers(run, target, contract):
    return [(m, a) for line in run.calls.get(target, []) for c, m, a in line["asked"] if c == contract]


def wiring(run, question):
    """(outcome, why) from the patched server with its graphs on."""
    target, contract = question["target"], question["contract"]
    if target not in run.wrapped:
        return (
            UNDECIDED,
            f"the probe did not wrap {target}: {run.missing.get(target, 'no process wrapped it')}",
        )
    if not run.calls.get(target):
        return UNDECIDED, "not reached: the sampled function was never called"
    if raised := run.raised(target):
        return FAILED, f"the call site raised: {raised}"
    if DISPATCHER in run.missing:
        return UNDECIDED, f"AKLR's dispatcher could not be watched: {run.missing[DISPATCHER]}"
    if not (asked := answers(run, target, contract)):
        return FAILED, f"not routed: the function ran and AKLR was never asked for {contract}"
    if any(a == "served" and m in ("dispatch", "serving") for m, a in asked):
        return UNCHECKED, "a AKLR kernel served calls"
    handed = ", ".join(sorted({a for _, a in asked if a != "served"}))
    if question["kind"] == "schema":
        return UNDECIDED, f"the new schema files served nothing: AKLR handed every call back: {handed}"
    return UNSERVED, f"AKLR handed every call back: {handed}"


def compare(first, second):
    """(calls of ``second`` given what a call of ``first`` was given, those that returned what none of them did)."""
    shared = [(key, out) for key, outs in second.items() if key in first for out in outs]
    return len(shared), sum(out not in first[key] for key, out in shared)


def returns_tensors(run, target):
    return any(line.get("out_shapes") for line in run.calls.get(target, []))


def texts_alike(native):
    """Whether the engine's own two passes answered alike: where not, no two servers' texts can be compared."""
    return native.texts(0) == native.texts(1)


def differs_from_itself(native, target):
    """Whether without the change the function answered the same inputs otherwise: run twice in the server, or from one
    pass to the other."""
    one, two = native.outputs(target, 1), native.outputs(target, 2)
    twice = any(line.get("alike") is False for line in native.calls.get(target, []))
    return twice or bool(compare(one, two)[1] or compare(two, one)[1])


def in_server(run, target):
    """(the calls that were run beside the engine's own function, why the first that could not be was not)."""
    lines = run.calls.get(target, [])
    done = [line for line in lines if "alike" in line and "uncompared" not in line]
    return done, next((line["uncompared"] for line in lines if "uncompared" in line), None)


def equality(native, off, target, contract, alone):
    """(outcome or None where it holds, why): with AKLR handing every call back, the patch changes no output. ``off``
    is None where there is no patch."""
    if fault := native.fault():
        return UNDECIDED, f"the server without the change did not run: {fault}"
    if off is not None:
        if fault := off.fault():
            return FAILED, f"the patched server with the contracts off did not run: {fault}"
        if any(a == "served" for _, a in answers(off, target, contract)):
            return UNDECIDED, "AKLR_DISABLE did not take: AKLR still serves calls"
    if differs_from_itself(native, target):
        return (
            UNDECIDED,
            "without the change the engine differs from itself on the same inputs: equality bit for bit cannot be asked",
        )
    steady = texts_alike(native)
    no_text = "the engine's own two passes answer differently, so texts cannot be compared"
    if off is None:
        return None, "no code is changed" if steady else f"no code is changed; {no_text}"
    (before, unrun), (beside, uncompared) = in_server(native, target), in_server(off, target)
    if unlike_itself := sum(not line["alike"] for line in beside):
        return FAILED, (
            f"with the change loaded the engine's own function differs from itself on {unlike_itself} of {len(beside)} "
            "calls, which without the change it does not"
        )
    if other := sum(line.get("same") is False for line in beside):
        if any(line.get("same") is False for line in before):
            return UNDECIDED, (
                "without the change the server does not answer as the engine's own function does: what the patched "
                "one is to answer cannot be asked of that function"
            )
        return FAILED, (
            f"with AKLR handing back, {other} of {len(beside)} calls returned or wrote other than the engine's own "
            "function did on the same inputs"
        )
    one = native.outputs(target, 1)
    compared, differing = compare(one, off.outputs(target, 1))
    if differing:
        return (
            FAILED,
            f"{differing} of {compared} calls returned what the unpatched engine never did for the same inputs",
        )
    if steady and off.texts(0) != native.texts(0):
        if alone:
            return FAILED, "the answers differ from the unpatched engine's"
        return UNDECIDED, "the answers of this shared server differ: serve its questions apart"
    if steady and not compared:
        lines = [line for run in (native, off) for line in run.calls.get(target, [])]
        first = next((f"; {line['undigested']}" for line in lines if "undigested" in line), "")
        return UNDECIDED, f"no call could be compared: no inputs in common, or none written down{first}"
    if not returns_tensors(native, target):
        return UNDECIDED, "the function returns and writes no tensor: only the answers' text was compared"
    if missed := uncompared or unrun:
        return UNDECIDED, f"some calls could not be run beside the engine's own function: {missed}"
    if not before or not beside:
        return UNDECIDED, "no call was run beside the engine's own function, without the change or with it"
    ran_beside = f"{len(beside)} calls bit for bit as the engine's own function on the same inputs"
    if steady:
        return None, f"{compared} calls bit for bit as unpatched, and the same answers; {ran_beside}"
    return None, (
        f"{ran_beside}; of calls with the same inputs in both servers there are {compared}, none differing, and the "
        f"rest rests on the review of the change; {no_text}"
    )


def above(sides, metric, output):
    """Whether the kernel's error is above the engine's; a number that is missing counts as above."""
    mine = sides["aklr"].get(metric, {}).get(output)
    return mine is None or not mine <= sides["native"][metric][output]


def reach(entry):
    """Which requests and batch sizes the compared calls were of."""
    calls = entry.get("calls") or []
    requests = sorted({call["request"] for call in calls})
    if not requests:
        return ""
    said = f"; compared were calls of request{'s' * (len(requests) > 1)} {', '.join(requests)}"
    if sizes := sorted({call["lead"] for call in calls if call.get("lead") is not None}):
        said += f" at leading sizes {sizes[0]} to {sizes[-1]}"
    return said


def small_batches_alone(entry, lines):
    """Whether AKLR took calls of the load segment, the requests sent at once, and none of them was compared: what was
    checked is then the small batches alone. Of schema files, only the calls their kernels took count."""
    own = {tuple(one) for one in entry.get("own") or ()}
    taken = any(
        str(line.get("window", "")).endswith(".load")
        and line.get("served")
        and (not own or any(tuple(one) in own for one in line.get("served_by") or ()))
        for line in lines
    )
    return taken and all(call["request"] != "load" for call in entry.get("calls") or ())


def shadowed(plan, run, native, name, question):
    """(outcome, why) of the calls arm S compared (shadow.py): every metric of every output, pooled over all of them,
    with no margin. A metric above the engine's fails where every request that was compared has it above too; where the
    requests disagree it is noise and nothing is decided."""
    if fault := run.fault():
        return UNDECIDED, f"arm S did not run: {fault}"
    if raised := run.raised(question["target"]):
        return FAILED, f"with AKLR serving the call raised: {raised}"
    lines = run.calls.get(question["target"], [])
    wrote = next((", ".join(line["wrote_input"]) for line in lines if line.get("wrote_input")), None)
    if wrote:
        wrote = f"the kernel writes into an input the contract does not have it write: {wrote}"
    checked = [line for line in lines if "alike" in line]
    if left := sum(not line["alike"] for line in checked):
        if wrote:
            return FAILED, wrote
        if differs_from_itself(native, question["target"]):
            return (
                UNDECIDED,
                "the function differs from itself without the change: what AKLR's run leaves is not seen",
            )
        return FAILED, (
            f"after AKLR's run of a call the engine's own function answers other than before it, on {left} of "
            f"{len(checked)} calls: that run leaves something behind"
        )
    if texts_alike(native) and run.texts(0) != native.texts(0):
        if wrote:
            return FAILED, wrote
        return (
            UNDECIDED,
            "the compared run changed the answers: a second run of a call is not the engine's own",
        )
    file = run.path / "shadow.json"
    entry = json.loads(file.read_text()).get(name) if file.is_file() else None
    unsaved = next((line["unsaved"] for line in lines if "unsaved" in line), None)
    if entry and entry["stray"]:
        return FAILED, (
            "with the kernel serving, the call writes what it leaves alone without AKLR: " + entry["stray"][0]
        )
    if wrote:  # what the function's own arguments do not show: an input the kernel got by another way
        return FAILED, wrote
    if not entry or not entry["compared"]:
        if not entry:
            why = "no served call was saved" if file.is_file() else "shadow.py did not run"
            why += f" ({unsaved})" if unsaved else ""
        elif entry["why_not"]:
            why = entry["why_not"]
        else:
            why = f"none of the {entry['others']} saved calls was served by the new schema files"
        return UNDECIDED, f"no served call was compared: {why}"
    if entry["past_bound"]:
        return FAILED, f"past the contract's error bound: {entry['past_bound'][0]}"
    if not entry["glue_calls"]:
        return UNDECIDED, "the function returns and writes nothing to compare it with itself by"
    if not entry["glue"] <= plan["glue"]:
        return FAILED, (
            "what the function returns or writes with the kernel serving is not what it returns without AKLR: "
            f"{entry['glue']:.3g} apart, past {plan['glue']}"
        )
    by_baseline = "baseline" in entry["rulers"]
    total = entry["total"]
    worse = [(m, o) for m, sizes in total["native"].items() for o in sizes if above(total, m, o)]
    said = "; ".join(
        f"{m} of {o}: {total['aklr'].get(m, {}).get(o)} over {total['native'][m][o]}" for m, o in worse
    )
    if any(all(above(one, m, o) for one in entry["requests"].values()) for m, o in worse):
        return FAILED, f"less exact than the engine in every request: {said}"
    if worse:
        return UNDECIDED, f"above the engine's in sum, but not in every request: {said}"
    if entry["unbounded"]:
        return UNDECIDED, f"the contract's error bound could not be checked: {entry['unbounded'][0]}"
    uncompared = next((line["uncompared"] for line in lines if "uncompared" in line), None)
    if entry["why_not"] or unsaved or uncompared:
        missed = entry["why_not"] or unsaved or uncompared
        return UNDECIDED, f"some served calls could not be compared: {missed}"
    against = ", against the contract's Baseline (the function does more than the op)" if by_baseline else ""
    if small_batches_alone(entry, lines):
        compared = f"{entry['compared']} calls compared{reach(entry)}"
        return UNDECIDED, f"only small batches were checked, no call of the load segment: {compared}"
    capped = sum(bool(line.get("capped")) for line in lines)
    left_out = f"; {capped} more calls of shapes compared here were left out, for the disk" if capped else ""
    said = f"{entry['compared']} calls compared{against}: no error above the engine's"
    if checked:
        left_out += (
            f"; the engine's own answers to {len(checked)} calls are bit for bit the same after AKLR's run"
        )
    if not texts_alike(native):
        left_out += "; the engine's own two passes answer differently, so texts cannot be compared"
    return SERVED, f"{said}{reach(entry)}{left_out}"


def arms_of(plan, number):
    """The servers without which a group says nothing."""
    return ("P", "N", "F") if plan["groups"][number]["patches"] else ("P", "N")


def ran(plan, runs, number):
    return [arm for arm in arms_of(plan, number) if not (runs / f"g{number}-{arm}" / "facts.json").is_file()]


def size_of(plan, *names):
    """A count the server's command gives under one of ``names``, or 1."""
    words = [part for word in (plan["server"] or {}).get("command", []) for part in str(word).split("=", 1)]
    return next((int(words[i + 1]) for i, w in enumerate(words[:-1]) if w in names), 1)


def ranks_of(path, contracts):
    """{rank: {table: {name: count}}} of one server, of the processes that did any of it."""
    found = {}
    for file in sorted((path / "calls").glob("comm-*.json")):
        try:
            state = json.loads(file.read_text())
        except ValueError:
            continue
        kept = {
            table: {k: n for k, n in state[table].items() if table == "sampled" or k in contracts}
            for table in TABLES
        }
        if not any(kept.values()):
            continue
        held = found.setdefault(state["rank"], {table: {} for table in TABLES})
        for table, counts in kept.items():
            for name, count in counts.items():
                held[table][name] = held[table].get(name, 0) + count
    return found


def closest(plan, path):
    """The groups of ranks of one server whose answers are compared: for each rank the smallest groups it is in, as the
    server's collectives were seen to be among them; every rank together for one that was seen in none."""
    seen = set()
    for file in sorted((path / "calls").glob("comm-*.json")):
        try:
            state = json.loads(file.read_text())
        except ValueError:
            continue
        seen |= {among_of(key) for key in state["collectives"]}
    every = tuple(range(size_of(plan, "--tp", "--tp-size", "--tensor-parallel-size")))
    found = set()
    for rank in every:
        held = [group for group in seen if rank in group and len(group) > 1]
        smallest = min(map(len, held), default=0)
        found |= {group for group in held if len(group) == smallest} or {every}
    return sorted(found)


def among_of(key):
    """The ranks a collective's count, kept as "name@0,1,2,3", was taken among."""
    return tuple(int(rank) for rank in key.rpartition("@")[2].split(",") if rank)


def apart(plan, path, contracts):
    """What differs between ranks of one server that have to go in step, or None. What AKLR served and handed back is
    held equal among the ranks of each closest group, and how often a collective was entered among the ranks it is
    among. What differs from one group to another says nothing: the groups need not run the same requests."""
    tp = size_of(plan, "--tp", "--tp-size", "--tensor-parallel-size")
    if tp < 2:
        return None
    ranks = ranks_of(path, contracts)
    none = {table: {} for table in TABLES}
    for group in closest(plan, path):
        for table in ("served", "handed_back"):
            said = {r: ranks.get(r, none)[table] for r in group}
            if len({json.dumps(one, sort_keys=True) for one in said.values()}) > 1:
                return f"{table.replace('_', ' ')} differs between the ranks {list(group)} of a group: {said}"
    for key in sorted({key for held in ranks.values() for key in held["sampled"]}):
        group = among_of(key) or tuple(range(tp))
        said = {r: ranks.get(r, none)["sampled"].get(key, 0) for r in group}
        if len(set(said.values())) > 1:
            name = key.rpartition("@")[0]
            return f"sampled differs between the ranks {list(group)} of a group: {name} was entered {said}"
    return None


def between(plan, path, contracts):
    """{table: {group: counts}} where what AKLR served or handed back differs from one group to another."""
    ranks = ranks_of(path, contracts)
    groups, found = closest(plan, path), {}
    for table in ("served", "handed_back"):
        said = {",".join(map(str, g)): ranks.get(g[0], {}).get(table, {}) for g in groups}
        if len({json.dumps(one, sort_keys=True) for one in said.values()}) > 1:
            found[table] = said
    return found


def stuck(plan, runs, number):
    """Why the collectives of a server of the group did not complete, or None."""
    for arm in arms_of(plan, number):
        facts = runs / f"g{number}-{arm}" / "facts.json"
        if facts.is_file() and (comm := json.loads(facts.read_text()).get("comm")):
            stacks = f"g{number}-{arm}/calls/stacks-*.txt"
            return (
                f"arm {arm}: the collective communication did not complete: {comm['why']} (the stacks are in {stacks}, "
                "each rank's last collective in facts.json)"
            )
    return None


def unlike(plan, runs, number):
    """Why a server of the group was not the sample's, or None."""
    for arm in (*arms_of(plan, number), "S"):
        facts = runs / f"g{number}-{arm}" / "facts.json"
        if facts.is_file() and (found := json.loads(facts.read_text())).get("env_differs"):
            return f"arm {arm}: {found['fault']}"
    return None


def unchecked(plan, runs, number):
    """What could not be checked of the machine or of a server of the group."""
    found = []
    file = runs / "aiter.json"
    if file.is_file() and (why := json.loads(file.read_text()).get("unchecked")):
        found.append(f"not checked: {why}")
    for arm in (*arms_of(plan, number), "S"):
        facts = runs / f"g{number}-{arm}" / "facts.json"
        if facts.is_file():
            said = json.loads(facts.read_text()).get("unchecked", [])
            found += [f"not checked in arm {arm}: {why}" for why in said]
    return found


def of_group(plan, runs, number, name, question):
    """(outcome, why, how it would have ended with everything checked) of one question by the servers of one group."""
    outcome, why = seen_of(plan, runs, number, name, question)
    if not (unseen := unchecked(plan, runs, number)):
        return outcome, why, outcome
    held = UNDECIDED if outcome in (UNSERVED, UNCHECKED, SERVED) else outcome
    return held, [*why, *unseen], outcome


def seen_of(plan, runs, number, name, question):
    """(outcome, why) of one question by what the servers of one group were seen to do."""
    if why := stuck(plan, runs, number):
        return COMM, [why]
    if why := unlike(plan, runs, number):
        return UNDECIDED, [why]
    if absent := ran(plan, runs, number):
        return UNDECIDED, [f"these arms did not run: {', '.join(absent)}"]
    arms = {arm: Run(runs / f"g{number}-{arm}") for arm in arms_of(plan, number)}
    graphs, native, off = arms["P"], arms["N"], arms.get("F")
    found = []
    shadow = runs / f"g{number}-S"
    if fault := graphs.fault():
        # the same machine serves without the change, so the fault is the change's to answer for
        found.append((UNDECIDED if native.fault() else FAILED, f"the patched server did not run: {fault}"))
    else:
        found.append(wiring(graphs, question))
        if found[-1][0] == UNCHECKED and (shadow / "facts.json").is_file():
            found[-1] = shadowed(plan, Run(shadow), native, name, question)
        elif plan.get("trial") and (shadow / "facts.json").is_file():
            found.append(
                shadowed(plan, Run(shadow), native, name, question)
            )  # nothing served: nothing to compare
        if graphs.facts["tracebacks"] > native.facts["tracebacks"]:
            found.append((FAILED, "the patched server logs tracebacks the unpatched one does not"))
    alone = len(plan["groups"][number]["questions"]) == 1
    found.append(equality(native, off, question["target"], question["contract"], alone))
    contracts = set(plan["groups"][number]["contracts"])
    for arm, run in arms.items():
        # without it neither what was asked nor that nothing served with the contracts off is known
        if DISPATCHER in run.missing and arm != "P":
            why = run.missing[DISPATCHER]
            found.append((UNDECIDED, f"arm {arm}: AKLR's dispatcher could not be watched: {why}"))
        if size_of(plan, "--tp", "--tp-size", "--tensor-parallel-size") > 1:
            if unseen := sorted(set(plan["collectives"]) & set(run.missing)):
                found.append(
                    (UNDECIDED, f"arm {arm}: {unseen} could not be watched: {run.missing[unseen[0]]}")
                )
        if why := apart(plan, run.path, contracts):
            found.append((UNDECIDED, f"arm {arm}: {why}"))
    outcomes = [outcome for outcome, _ in found]
    for outcome in (FAILED, UNDECIDED, UNSERVED, UNCHECKED, SERVED):
        if outcome in outcomes:
            return outcome, [why for _, why in found]
    raise AssertionError(outcomes)


def judged(plan, runs, name, question):
    """What judge.json says of one question."""
    if question["refused"]:
        return {"outcome": REFUSED, "why": question["refused"], "together": None}
    shared = next(k for k, g in enumerate(plan["groups"]) if "alone" not in g and name in g["questions"])
    outcome, why, seen = of_group(plan, runs, shared, name, question)
    contracts = set(plan["groups"][shared]["contracts"])
    counts = {
        arm: ranks_of(runs / f"g{shared}-{arm}", contracts)
        for arm in ("P", "N", "F", "S")
        if (runs / f"g{shared}-{arm}" / "calls").is_dir()
    }
    said = {"outcome": outcome, "why": why, "together": outcome, "ranks": counts}
    if seen != outcome:
        said["seen"] = seen
    if differ := {
        arm: found for arm in counts if (found := between(plan, runs / f"g{shared}-{arm}", contracts))
    }:
        said["between_groups"] = differ  # listed, not held against the question
    own = next((k for k, g in enumerate(plan["groups"]) if g.get("alone") == name), None)
    if own is None or len(ran(plan, runs, own)) == len(arms_of(plan, own)):
        return said
    if absent := ran(plan, runs, own):
        said["why"] = [*why, f"on its own these arms did not run: {', '.join(absent)}"]
        return said
    others = ", ".join(n for n in plan["groups"][shared]["questions"] if n != name)
    said["outcome"], found, seen = of_group(plan, runs, own, name, question)
    said.pop("seen", None)
    if seen != said["outcome"]:
        said["seen"] = seen
    said["why"] = [*found, f"together with {others}: {outcome}"]
    return said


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
        said[name] = judged(plan, args.runs, name, question)
        if released := question.get("released"):
            said[name] |= {"released": released, "why": [*released, *said[name]["why"]]}
        if review := question.get("review"):
            how = (
                "on a card" if review["conclusion"] != "safe_to_trial" else "on a card for this trial alone,"
            )
            by = f"undecided without a card: {how} by the review of {review['reviewer']}"
            said[name] |= {"review": review, "why": [by, *said[name]["why"]]}
        if plan.get("trial") and said[name]["outcome"] != REFUSED:
            why = [TRIAL_WHY, *said[name]["why"]]
            said[name].pop("seen", None)  # no outcome, whatever it would have been
            said[name] |= {"outcome": TRIAL, "together": TRIAL, "why": why}
        print(name, said[name]["outcome"], "; ".join(said[name]["why"]))
    (args.runs / "judge.json").write_text(json.dumps(said, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
