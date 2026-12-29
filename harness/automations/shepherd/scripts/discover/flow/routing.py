"""Where one ranked question goes, from what the programs before it wrote: the ranking's list and verdict, the handoff's
row and case, and the status of the points it lacks (supplement/candidates.py). Nothing here reads prose to decide.

Only a "route" goes on to have its change written. Every other question has somewhere to go:

  kernel   an implementation is missing: a kernel or a provider op. The handoff's target or the points say what of
  measure  only a measurement is missing: a point nobody measured, or two kernels nobody compared on the same inputs
  person   a hold, or a change that is not the program's to make (an interface of AITER, a precedent)
  unclear  it cannot be told
  later    nothing to do now: too small, or the tree serves it already
"""

from dataclasses import dataclass

ROUTE, KERNEL, MEASURE, PERSON, UNCLEAR, LATER = "route", "kernel", "measure", "person", "unclear", "later"
DESTINATION = {
    KERNEL: "kernel_target",
    MEASURE: "to_measure",
    PERSON: "waits_for_person",
    UNCLEAR: "cannot_judge",
    LATER: "not_tried",
}
# statuses of a point that a route cannot use: no kernel of the contract, or none at the native precision
NO_KERNEL = {"no_schema", "no_point_same_precision"}
# of supplement/candidates.py's tiers
NEEDS_WRITING, NEEDS_MEASURING = {"write", "faster"}, {"measure", "try"}
KERNEL_LACKS = "a point of it has no kernel that serves it, or only a slow one"
# a verdict of the diagnosis that the ranking lists none of (section "said")
SAID = {
    "taken_over": (LATER, "AKLR serves it already"),
    "aklr_direct": (LATER, "AKLR's own kernel serves it, with no contract"),
    "fused_elsewhere": (LATER, "an AKLR fused kernel that the call reaches computes it"),
    "new_contract": (KERNEL, "no contract takes it: a contract and a kernel have to be written"),
    "copy_only": (LATER, "it moves data and computes nothing"),
    "waiting": (LATER, "its launches mostly wait for other cards or the host"),
    "undecided": (UNCLEAR, "the diagnosis could not tell"),
}
# handoff.py's outlets, for a question that gets no route
OUTLETS = {
    "aiter_provider": (KERNEL, "it takes an op in AKLR's aiter provider"),
    "aiter_interface": (PERSON, "AITER has to open an interface"),
    "precedent": (PERSON, "whether to write such a route is a person's call"),
    "native_unclear": (UNCLEAR, "what the native side runs cannot be told"),
}


@dataclass
class Place:
    kind: str
    reason: str
    why: str

    @property
    def destination(self):
        """ "" for a route, which goes on."""
        return DESTINATION.get(self.kind, "")


def held_text(holds):
    return "; ".join(f"{name}: {said}" if said else name for name, said in holds.items())


def missing_points(row, tiers):
    """A question a route already asks about: what its points lack. One question stands for several points: those a
    kernel can be measured at go on even where others of it need one written."""
    if tiers & NEEDS_MEASURING:
        why = "a kernel sits at its points or next to them and is not measured there"
        if tiers & NEEDS_WRITING:
            why += "; others of its points need a kernel written"
        return Place(MEASURE, "unmeasured", why)
    if tiers & NEEDS_WRITING:
        return Place(KERNEL, "kernel_missing", KERNEL_LACKS)
    if tiers == {"served"}:
        return Place(LATER, "served_by_the_tree", "the tree's schemas serve its points already")
    return Place(UNCLEAR, "points_unkeyed", "what the sample holds does not give the keys of its points")


def no_kernel_for(row):
    """Why a route would reach nothing that could serve the call, else None. A shape the contract's workload merely does
    not list is no such reason: the kernel is there, and the check says what serves it."""
    needs = set(row.get("needs") or ())
    if "faster_kernel" in needs:
        return "the kernel that exists is slower than the native one"
    points = [point for entry in row.get("originals") or () for point in entry.get("points") or ()]
    statuses = {point.get("status") for point in points}
    if "kernel" in needs and statuses and statuses <= NO_KERNEL:
        return "the contract has no kernel for it, or none at the native precision"
    return None


def of_the_handoff(row, handed, held):
    """A question whose call no route asks about, or whose route declines it."""
    if not handed or not handed.get("handed_over"):
        why = str((handed or {}).get("why") or "the handoff does not list it")
        kind, said = OUTLETS.get((handed or {}).get("outlet"), (UNCLEAR, None))
        return Place(
            kind, (handed or {}).get("outlet") or "not_handed_over", f"{said}: {why}" if said else why
        )
    if why := no_kernel_for(row):
        return Place(KERNEL, "kernel_missing", f"the call needs a route and a kernel: {why}")
    if held:
        return Place(MEASURE, "compare_first", f"both kernels' errors have to be measured first: {held}")
    return Place(ROUTE, "route", "wiring alone reaches AKLR; what serves it is found by the check")


# the one hold of the ranking that the comparison in service answers, where the handoff's case says that it does
DIFFERS = "numeric_difference"
# what is said wherever a change that went on past that hold is named: a run cannot tell from a description of a
# difference whether the calls it compared held the inputs that the description is about
INPUTS_UNCHECKED = (
    "Whether the workload reached the inputs on which the two sides are said to differ is not established: they count "
    "as not checked, and a person has to look before this is merged."
)


def left_open(differs):
    """The two sides' stated difference, on one line, with what it leaves to a person."""
    said = "; ".join(" ".join(str(one).split()) for one in differs)
    return f"AKLR and the engine are said to differ: {said.rstrip('.')}. {INPUTS_UNCHECKED}"


def place(row, handed=None, tiers=(), held=None, differs=()):
    """``row``: the ranked question with its "section". ``handed``: its row of the handoff's index. ``tiers``: the
    statuses of its points. ``held``: what the handoff's case says the diagnosis holds its precision on. ``differs``:
    the difference of the numbers that the case leaves to the comparison in service: a question that the ranking holds
    on that and on nothing else goes on."""
    if row["section"] == "said" and (said := SAID.get(row.get("verdict"))):
        return Place(said[0], row["verdict"], said[1])
    if row["section"] == "hold" and not (differs and set(row.get("holds") or {}) == {DIFFERS}):
        return Place(PERSON, "held", held_text(row.get("holds") or {}) or "the ranking holds it")
    if row["section"] == "low":
        return Place(LATER, "low_gain", "the most it could gain is under the ranking's floor")
    if row.get("verdict") == "points_missing":
        return missing_points(row, set(tiers))
    if row.get("verdict") in ("route_missing", "declined"):
        return of_the_handoff(row, handed, held)
    return Place(UNCLEAR, "unlisted_verdict", f"the ranking lists it with verdict {row.get('verdict')!r}")


def reads_a_value(where):
    """What is said wherever a change that reads a tensor's value is named."""
    return (
        f"The route reads a tensor's value at {where}: every forward outside a graph capture that reaches it waits for "
        "the device once more. A check without values could not follow the route past that read, so nothing there "
        "counts as checked until a card has compared it."
    )


def after_check(row, result):
    """``(facts, place)`` of a written change, from its row of the chain and the record of the check without a card.
    facts: {"wiring", "numbers", "cause"}. ``place`` is None where the change goes on to the review."""
    tests = row.get("tests") or {}
    numbers = (result.get("numbers") or {}).get("status") or "unchecked"
    if "taken" in (result.get("wiring"), result.get("verdict")):
        wiring = "taken"
    else:
        wiring = "undecided" if result.get("verdict") == "undecided" else "not_taken"
    cause = result.get("cause_code") or ""
    facts = {"wiring": wiring, "numbers": numbers, "cause": cause}
    if cause == "reads_values":
        facts["value_read"] = str(result.get("reads_values"))
    why = str(result.get("why") or "the check gives no reason")
    if str(row.get("why") or "").startswith(why):
        why = str(row["why"])  # with what the chain added: what became of the builder that was asked
    if tests.get("exit") != 0:
        return facts, Place(UNCLEAR, "tests_failed", "the patch's tests did not pass")
    if tests.get("doubles_unheld"):
        said = "its tests stand in for AKLR in a way nothing held to the op's contract"
        return facts, Place(UNCLEAR, "doubles_unheld", said)
    if tests.get("wired") is not True:
        said = "no record that a case of the patch's tests passed with the op's double taking a call of its contract"
        return facts, Place(UNCLEAR, "tests_failed", said)
    if numbers == "differ":
        return facts, Place(UNCLEAR, "wrong_numbers", why)
    if wiring == "not_taken":
        return facts, Place(UNCLEAR, "not_taken", why)
    if wiring == "taken":
        states = set(result.get("kernel_state") or ())
        if states != {"served"}:
            if states and states <= {"served", "not_measured"}:
                return facts, Place(MEASURE, "unmeasured", "the route is taken and its point is not measured")
            said = f"the route is taken and no committed kernel serves the call ({', '.join(sorted(states))})"
            return facts, Place(KERNEL, "kernel_missing", said)
        if numbers == "match":
            return facts | {"cause": ""}, None
    if cause:
        return facts, None
    return facts, Place(UNCLEAR, "numbers_unchecked" if wiring == "taken" else "undecided", why)
