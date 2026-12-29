"""What the facts of a check add up to. They come from the process that imports the patched tree, so the verdict is
reached here, outside the sandbox: the check may say a call is not taken or cannot be decided, and only this program
says it is taken, from what was hooked, asked and returned, and from what the patch changed.

The verdict is "taken", "not_taken" or "undecided"; the last is never a pass.
"""

import json

# what a "taken" rests on; facts without one of these, or with another kind of value, decide nothing
NEEDED = {
    "target": str,
    "route_files": list,
    "route_returns": list,
    "dispatches": list,
    "dispatches_with_every_kernel": list,
    "native": dict,
    "patched": dict,
    "patched_with_every_kernel": dict,
    "changed_behaviour": list,
    "built_state": list,
    "raised": (dict, type(None)),
    "values": dict,
}


def undecided(why, facts=None):
    return (facts or {}) | {"verdict": "undecided", "why": why}


def not_taken(why, facts):
    return facts | {"verdict": "not_taken", "why": why}


def fault_of(facts):
    """What is missing from the facts or is of another kind than the check writes, or None."""
    for name, kind in NEEDED.items():
        if name not in facts or not isinstance(facts[name], kind):
            return f"{name} is missing or malformed"
    for name in ("dispatches", "dispatches_with_every_kernel"):
        for one in facts[name]:
            if not (isinstance(one, dict) and {"contract", "result", "contract_takes_it", "at"} <= set(one)):
                return f"an entry of {name} is malformed"
    if not all(isinstance(one, dict) and "fallback" in one and "at" in one for one in facts["route_returns"]):
        return "an entry of route_returns is malformed"
    return None


def file_of(at):
    return str(at or "").rsplit(":", 1)[0]


COMPARED = {"at", "reached", "against", "equal", "why", "writes", "result_used", "narrows"}
SAMPLED = "the sampled shapes"
# why the numbers of a call could not be compared, and so what would compare them
CANNOT = {
    "no_reference": "the contract's Reference stands for nothing that runs there: compare what the launched kernel "
    "writes with what the engine's function writes, on a card",
    "host": "it does not run on this machine: run the same comparison on a card at the sampled shapes",
    "other": "the check could not set up the comparison: read why, fix the call the check makes or the patch, "
    "and check again",
    "held": "the diagnosis left open whether the two sides' precision agrees: compare both errors with one "
    "reference on the same inputs, on a card",
}


def numbers_of(values):
    """("match" | "differ" | "unchecked", why) from the comparisons the check ran. "match" takes a comparison at
    the sampled shapes that reached AKLR's op, and none that differs."""
    comparisons = values.get("comparisons")
    if not isinstance(comparisons, list) or not all(
        isinstance(c, dict) and COMPARED <= set(c) for c in comparisons
    ):
        return "unchecked", "the comparisons are malformed"
    for c in comparisons:
        if c["narrows"]:
            return "differ", f"{c['at']}: narrows {c['narrows'][0]}, which the engine's function does not"
        if c["writes"]:
            return (
                "differ",
                f"{c['at']}: writes the argument {c['writes'][0]}, which the engine's function leaves",
            )
        if c["result_used"] is False:
            return "differ", f"{c['at']}: the caller gets the same whatever AKLR's op writes"
        if c["equal"] is False:
            return "differ", f"{c['at']}: {c['why']}"
    if fixed := values.get("fixed_constants"):
        return "differ", f"keeps {fixed[0]} as it was where the engine's own follows what the call holds"
    if values.get("unchecked"):
        return "unchecked", values["unchecked"]
    sampled = [c for c in comparisons if c["at"] == SAMPLED]
    if not sampled:
        return "unchecked", "the sampled shapes were not compared"
    if missing := next((c for c in sampled if c["equal"] is not True), None):
        return "unchecked", missing["why"] or "nothing was compared"
    if not all(c["reached"] is True and c["result_used"] is True for c in sampled):
        return "unchecked", "the comparison did not go through AKLR's op"
    against = {c["against"] for c in sampled}
    by = "the engine's function" if against == {"native"} else "the question's statement of the call only"
    return "match", f"match {by}, within the contract's bound ({len(comparisons)} comparisons)"


def cannot_of(values):
    """The key of ``CANNOT`` for numbers ``numbers_of`` found unchecked."""
    if values.get("unchecked"):
        said = values.get("cannot")
    else:
        held = values.get("comparisons")
        held = held if isinstance(held, list) else []
        sampled = [c for c in held if isinstance(c, dict) and c.get("at") == SAMPLED]
        said = next((c.get("cannot") for c in sampled if c.get("equal") is not True), None)
    # it comes from the process that imports the patched tree: nothing but a known kind is passed on
    return said if isinstance(said, str) and said in CANNOT else "other"


# the only reasons of the check's environment for which a change it did not decide may still go on a card (card/plan.py)
CAUSES = (
    "missing_module",
    "aiter_version",
    "too_large_here",
    "no_reference",
    "config_unpublished",
    "reads_values",
)
# how a module that the image holds no build of shows: AITER tries to compile it on its first call, which fails here
NOT_BUILT = ("failed jit build", "raise_build_error", "] build [module_")
# verify_in_image.TOO_BIG and the words of publish_server, which this process does not import
TOO_BIG = "the sampled shapes are too large to run here"
NO_COMMAND = "the case names no start command"


def cause_of(result):
    """Which of ``CAUSES`` left ``result``, the record of a check, undecided; None where it decided, or where what
    left it open is not the environment's. What it goes by comes from the interpreter that ran the patched tree."""
    numbers = result.get("numbers") or {}
    if result.get("verdict") != "undecided" or numbers.get("status") == "differ":
        return None
    if (result.get("raised") or {}).get("unpublished"):
        # without a start command there is no server to put on a card either: that is not excused
        config = result.get("server_config") or {}
        return None if config.get("why") == NO_COMMAND else "config_unpublished"
    aiter = result.get("aiter") or {}
    if aiter and aiter.get("from") is None:
        return "aiter_version"  # the sample's AITER could not be put there
    if result.get("reads_values"):
        return "reads_values"  # judge() alone says this (stopped_at_a_value_read)
    said = json.dumps([result.get(name) for name in ("why", "raised", "log")] + [numbers.get("why")])
    if any(one in said for one in NOT_BUILT):
        return "missing_module"
    if numbers.get("why") == TOO_BIG:
        return "too_large_here"
    if numbers.get("cannot") == "no_reference":
        return "no_reference"
    return None


def stopped_at_a_value_read(case, facts, touched):
    """Whether all that kept the patched route from being followed is that it reads a tensor's value, which no check
    without values has: torch's own refusal of the read, asked for by a file the patch changes, after the expected
    contract had taken every call made of it and a kernel would serve each, while the engine's own function had
    returned. It says that the check could not follow the route, never that the route is right."""
    raised = facts["raised"]
    asked = [r for r in facts["dispatches"] if r["contract"] == case["takeover"]["contract"]]
    return bool(
        raised.get("value_read") is True
        and touched is not None
        and file_of(raised.get("reader")) in touched
        and "returned" in facts["native"]
        and asked
        and all(r["contract_takes_it"] is True and r["result"] == "served" for r in asked)
        and not any(x["fallback"] for x in facts["route_returns"])
    )


def judge(case, facts, touched):
    """The verdict on ``case`` from ``facts``. ``touched``: the files the patch changes, None without a patch."""
    if not isinstance(facts, dict):
        return undecided("the check left no facts")
    facts = {name: said for name, said in facts.items() if name != "reads_values"}  # only said below
    if "verdict" in facts:
        if facts["verdict"] not in ("not_taken", "undecided"):
            return undecided("the check itself cannot say a call is taken", facts)
        return facts
    if fault := fault_of(facts):
        return undecided(f"the facts of the check do not hold together: {fault}", facts)
    expected, site = case["takeover"]["contract"], case["call_site"]
    module = site["file"].removesuffix(".py").replace("/", ".")
    name = site["function"].rsplit(".", 1)[-1]
    target = facts["target"]
    if not (target.startswith(module + ".") and target.rsplit(".", 1)[-1] == name):
        return undecided("the facts are of another function than the sampled call site", facts)
    seen, returns = facts["dispatches"], facts["route_returns"]
    points = {
        json.dumps(r["point"], sort_keys=True): r["point"]
        for r in facts["dispatches_with_every_kernel"] + seen
        if r["contract"] == expected and "point" in r
    }
    facts = facts | {"points": list(points.values())}
    native, patched, as_taken = facts["native"], facts["patched"], facts["patched_with_every_kernel"]
    if raised := facts["raised"]:
        said = (
            f"{raised.get('type')} at {raised.get('at') or 'a place outside the tree'}: {raised.get('said')}"
        )
        if raised.get("unpublished"):
            why = (facts.get("server_config") or {}).get("why") or "the part it reads is not among them"
            return undecided(f"the check did not publish the engine's config ({why}): {said}", facts)
        if read := raised.get("built_incomplete"):
            why = f"the built call is incomplete, and the call raised reading what it lacks ({read}): {said}"
            return undecided(why, facts)
        if stopped_at_a_value_read(case, facts, touched):
            why = f"the route reads a tensor's value at {raised['reader']}, which a check without values cannot follow"
            return undecided(why, facts | {"reads_values": raised["reader"]})
        if raised.get("at") and raised.get("broken") and "returned" in native:
            return not_taken(f"the route raises {said}", facts)
        return undecided(f"the call raised {said}", facts)
    if "returned" in native and (patched != native or as_taken != native):
        return not_taken("the route returns something else than the engine's own function", facts)
    if facts["changed_behaviour"]:
        return not_taken(f"behaviour changes with {facts['changed_behaviour'][0].get('with')}", facts)

    def unbuilt(last):
        return undecided(
            f"handed back at {last['at']}, where what a model's build sets ({facts['built_state'][0]}) is not here",
            facts,
        )

    asked = [r for r in seen if r["contract"] == expected]
    if not asked:
        if facts["built_state"] and returns and returns[-1]["fallback"] in ("out_of_contract", "disabled"):
            return unbuilt(returns[-1])
        if seen:
            why = f"the call asks {seen[0]['contract']} at {seen[0]['at']}, not {expected}"
        elif returns:
            last = returns[-1]
            why = f"handed back at {last['at']}" + (
                f" ({last['fallback']})" if last["fallback"] else " without asking an op"
            )
        else:
            why = "the route asked no op"
        return not_taken(why, facts)
    if silent := facts.get("calls_that_never_ask"):
        return not_taken(f"built call {silent[0]} of {facts.get('calls')} never asks {expected}", facts)
    if bad := next((r for r in asked if r["contract_takes_it"] is not True), None):
        why = f"{expected} does not take the call made at {bad['at']}"
        if missing := bad.get("not_passed"):
            why += f": the call passes no {' and no '.join(missing)}, which only the caller can allocate"
        return not_taken(why, facts)
    if handed_back := [x for x in returns if x["fallback"] in ("out_of_contract", "disabled")]:
        if facts["built_state"]:
            return unbuilt(handed_back[-1])
        return not_taken(f"handed back at {handed_back[-1]['at']} ({handed_back[-1]['fallback']})", facts)
    states = sorted({r["result"] for r in asked})
    if any(s in ("disabled", "not_warmed") for s in states):
        return undecided(f"the dispatch answers {states} here", facts)
    if touched is not None:
        through = set(facts["route_files"]) | {file_of(r["at"]) for r in asked}
        if not through & set(touched):
            return undecided("the call is said to be taken by code the patch does not touch", facts)
    status, why = numbers_of(facts["values"])
    kind = {"cannot": cannot_of(facts["values"])} if status == "unchecked" else {}
    if held := case.get("held"):
        # a match on this machine does not settle what the diagnosis holds the question on
        if status == "match":
            status, why, kind = "unchecked", f"the diagnosis holds it: {held}", {"cannot": "held"}
        elif status == "unchecked":
            why = f"{why}; the diagnosis also holds it: {held}"
    facts = facts | {
        "wiring": "taken",
        "numbers": {"status": status, "why": why} | kind,
        "kernel_state": states,
    }
    if status == "differ":
        return not_taken(f"the numbers differ: {why}", facts)
    if status == "unchecked":
        return undecided(f"AKLR takes the call and its numbers are not checked: {why}", facts)
    return facts | {"verdict": "taken", "why": f"{expected} asked at {asked[-1]['at']}; numbers {why}"}
