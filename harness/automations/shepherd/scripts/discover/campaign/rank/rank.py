"""The checked questions of one sample as a list a person can act on, the most valuable first.

    rank.py --pack <evidence dir> --merged merged.json --out <new dir> [--about about.json]
            [--compared compared.json] [--verified records.json] [--tree <AKLR tree> | --contracts contracts.json]

It changes no verdict. It puts each question that AKLR could take over into one of five lists. The first two are work to
hand out, the third is a comparison to make first, and the others are never handed out:

    reuse   wiring alone serves it: a measured, passing point exists for these sizes, and ``--compared`` shows that the
            kernel's error is not above the native kernel's
    kernel  the interface fits, a kernel or a measurement is missing; the new kernel has to show the same
    check   as reuse, and nobody compared the two kernels yet; also every question whose two sides differ in a floor or an
            epsilon, or where one side's were not read, until the errors of both are known on inputs that reach them or a
            person's record of both sources says (``--verified``, verified.py)
    hold    disputed, not confirmed by the independent review, less exact than native, or read by a person to differ from
            native in a floor or an epsilon: listed with why
    low     the most it could gain is under LOW of the step

AKLR holds a kernel to its contract's reference and never to the native kernel. So neither the contract's bounds, not
even bounds of zero, nor what an answer says of the numerics shows that a kernel may take the native one's place: only the
errors of both do, on the same inputs, against one reference, of every output and of every input written in place.

Which these are is read from the AKLR tree that ``--tree`` names, whose Python is run for it, or from what
contract_facts.py wrote of one. The tree that a pack names is never run: a pack may come from anywhere.

The gain is what the step would save if every launch of the question took no longer than the shortest launches of the
sample take: its time in the step x (1 - launch floor / its median launch). It is an upper bound, not a forecast.
A launch of a dense matrix product (DENSE) has a second floor, the read floor: the bytes of its operands that the card's
last-level cache cannot hold, at the card's peak memory bandwidth (CARDS). Where it is the higher one and the launch is
at least that long, it takes the launch floor's place. The card is the one the pack's workload names. Beside that bound
the report says what it would be were the operands read whole from memory: not a bound, and nothing is ordered by it.
``about`` (JSON) says what the report is of: load, versions, commit, run, how it was made.
"""

import argparse
import collections
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import verified

HERE = Path(__file__).resolve().parent
# the source trees whose frames a report shows of a stack
PACKAGES = ("aklr", "aiter", "sglang", "vllm")
LOW = 0.001
COMMENT_LIMIT = 60000  # GitHub takes 65536 characters in one comment
LISTED = ("declined", "route_missing", "points_missing")
# A card's last-level cache and peak memory bandwidth, as its maker states them. The cache is read as MiB, the larger of
# the two readings, and the bandwidth is the peak: neither takes more off a bound than the card's figures allow.
CARDS = {
    # AMD Instinct MI355X data sheet (amd.com, documents/instinct-tech-docs/product-briefs,
    # amd-instinct-mi355x-gpu-brochure.pdf): 256 MB Infinity Cache, 8 TB/s peak memory bandwidth
    "mi355x": {"cache_bytes": 256 << 20, "bytes_per_us": 8e6},
}
# the contracts that are one dense matrix product, and the operands that a launch of it reads
DENSE = {
    "bmm@1.0": ("a", "b"),
    "gemm@1.0": ("a", "b"),
    "gemm_a4w4_mxfp4@1.0": ("a", "b"),
    "gemm_a8w8@1.0": ("a", "b"),
    "gemm_a8w8_blockwise_scaled@1.0": ("a", "b"),
    "glm53_head@1.0": ("hidden_states", "lm_head_weight"),
    "mxfp8_bf16_linear@1.0": ("x", "weight"),
    "mxfp8_linear@1.0": ("x", "w"),
}
BYTES = {
    **dict.fromkeys(("float64", "int64"), 8),
    **dict.fromkeys(("float32", "int32"), 4),
    **dict.fromkeys(("bfloat16", "float16"), 2),
    **dict.fromkeys(("float8_e4m3fn", "float8_e5m2", "int8", "uint8", "bool"), 1),
}
# the checker's record of the two sides' small constants that asks for no comparison
NOTHING_OPEN = ("same", "none", "none_seen")
LISTS = ("reuse", "kernel", "check", "hold", "low")
KINDS = {"reuse": "interface reuse", "kernel": "kernel needed", "check": "compare first"}
# What the tables call a question to hand out that is not ready, by what is left to do.
NEEDED = {
    "kernel": "kernel to write",
    "measurement": "measurement needed",
    "faster_kernel": "faster kernel needed",
    "warming": "warm-up needed",
}
# What two kernels' errors against one reference are compared in: each is 0 for no error and grows with it. A ratio in dB
# or a similarity runs the other way. The largest error and an average are both asked for: one kernel can be better in
# one of them and worse in the other.
AVERAGES = ("mean_abs", "rmse", "relative_l2")
COUNTS = ("max_ulp", "mismatches")
TITLES = {
    "reuse": "Interface reuse: wiring alone reaches a kernel that is measured",
    "kernel": "Kernel needed: the contract takes the call, a kernel or its measurement is missing",
    "check": "Compare first: whether AKLR's arithmetic may take the native one's place is not known",
    "hold": "On hold, not handed out",
    "low": "Low gain, not handed out",
}
NAMES = {
    "declined": "a route declined the call",
    "route_missing": "no route asks for the call",
    "points_missing": "wired, a kernel or its measurement is missing",
}
# What a reservation that goes along with a question can be about.
SETTLE = ("accuracy", "gain", "plugin_rule", "speed")
SHARED = ("overlaps", "may overlap")
WHOLE = 0.9995  # of an item or a stack: the parts are rounded
OTHERS = {
    "taken_over": "already served by AKLR",
    "new_contract": "needs a new contract and a new kernel",
    "fused_elsewhere": "already inside a fused AKLR kernel",
    "waiting": "time spent waiting for another GPU",
    "copy_only": "moves data, computes nothing",
    "undecided": "not decided: the evidence is not enough",
}
NAMES |= OTHERS
HOLDS = {
    "replaces_aiter": "it would replace an AITER function, or a function that only wraps one AITER call",
    "other_version": "the sampled AITER keeps this function closed and stack.json's opens it: a sample on that one decides",
    "numeric_difference": "it differs from native at extreme values, such as a precision floor: a person has to accept that",
    "constants": "the floors or epsilons of the two sides differ, or were not read",
    "other_arithmetic": "the floors or epsilons differ, as a person read both sources: the contract cannot take the "
    "native one's place as it stands, so it is changed or a new one made",
    "less_exact": "the kernel that exists is less exact than the native one",
    "rule_unread": "whether it keeps the plugin rule could not be decided",
    "does_not_bind": "the arguments do not bind as they are written",
    "params_incomplete": "the answer does not say what every argument of the contract is",
    "incomplete": "the cost, the risk, why it is not served or the two sides' number formats are missing",
    "doubted": "the analysis itself has doubts",
    "not_confirmed": "the independent review did not confirm it",
    "changed": "the second answer changed the verdict: the two rounds disagree",
    "accuracy_failed": "the kernel at this point failed its accuracy check",
    "points_unread": "what the schemas have for this call could not be read",
}
# what is left to do before a call is served, as the check read it from the schemas: (the short note a table shows, what
# the report says of it, how to verify the work)
LEFT = {
    "kernel": (
        "write a kernel or compile the point",
        "no compiled kernel serves this point: a kernel has to be written, or the point of one compiled",
        "Write the kernel or compile the point for these sizes, then measure it on one GPU",
    ),
    "measurement": (
        "measure the kernel",
        "a kernel is compiled at this point and is not measured: it has to be measured",
        "Measure the kernel that is there for these sizes on one GPU",
    ),
    "warming": (
        "register the kernel for warm-up",
        "the kernel at this point is not registered for warm-up",
        "Register the point for warm-up and see in the log that it is warmed",
    ),
    "faster_kernel": (
        "needs a faster kernel, not a measurement",
        "the kernel is measured here and is too slow: a faster kernel is needed, not a measurement",
        "Write a faster kernel for these sizes and measure it on one GPU",
    ),
}
# what is left that hands nothing out: the question is held
HELD = {"accuracy": HOLDS["accuracy_failed"], "unread": HOLDS["points_unread"]}


def plain(text):
    """Text an agent or a trace wrote, safe inside a comment: one line, no HTML, no mention, no image."""
    text = " ".join(str(text if text is not None else "").split())
    text = text.replace("<", "&lt;").replace("![", "! [")
    return re.sub(r"(^|[^\w`])@(?=\w)", "\\1@\u200b", text)


def code(text):
    return "`" + " ".join(str(text).split()).replace("`", "'") + "`"


class Times:
    """time.json: the step shares are of, the launch floor and each item's time in a step, all of one rank."""

    def __init__(self, said):
        # the baseline server's step where the pack has one: a profiled step is longer and would understate a share
        self.step_from = said.get("step_from") or "window"
        key = "step_us_baseline" if self.step_from == "baseline" else "step_us_median"
        step = said.get(key)
        self.step_us, self.floor_us = step, said.get("launch_floor_us")
        self.items = said.get("items") or {}
        self.request = said.get("request") or {}
        for name, value in ((key, self.step_us), ("launch_floor_us", self.floor_us)):
            if not (isinstance(value, (int, float)) and value > 0):
                raise SystemExit(f"time.json has no positive {name}")

    def bounds(self, covers, reached=None, read=None):
        """{item: (its share of the step, upper bound of what the step saves of it)}. Of an item only the part a change
        at the call site reaches can be saved. ``read``: {item: the read floor of its launches, us}."""
        out = {}
        for i in covers:
            one = self.items.get(i)
            if not one or not all(
                isinstance(one.get(k), (int, float)) for k in ("us_per_step", "one_launch_us_median")
            ):
                raise SystemExit(f"time.json has no us_per_step and one_launch_us_median of {i}")
            part = one["us_per_step"] / self.step_us
            launch = one["one_launch_us_median"]
            floor, to_read = self.floor_us, (read or {}).get(i, 0.0)
            # a launch shorter than the read is not one that reads the operands, such as a split GEMM's reduction
            if launch >= to_read:
                floor = max(floor, to_read)
            above = 1 - floor / launch if launch > floor else 0.0
            out[i] = (part, part * (reached or {}).get(i, 1.0) * above)
        return out

    def bound(self, covers, reached=None, read=None):
        """The two of all the items together."""
        each = self.bounds(covers, reached, read).values()
        return sum(share for share, _ in each), sum(gain for _, gain in each)


def read_in(pack, name):
    """A JSON file of the pack; one that lies elsewhere, by its name or as a link, is not read."""
    path = (pack / name).resolve()
    if not path.is_relative_to(pack.resolve()):
        raise SystemExit(f"{name} is not inside the pack")
    return json.loads(path.read_text())


def card_of(pack):
    """The card of the sample, by the workload the pack's index names (<model>/<card>/<engine>/<load>), or None."""
    if not (pack / "index.json").is_file():
        return None
    workload = (read_in(pack, "index.json").get("load_info") or {}).get("workload")
    parts = workload.split("/") if isinstance(workload, str) else []
    return parts[1] if len(parts) > 1 else None


def read_floor(question, card):
    """What a launch of this question takes at least to read the operands the last-level cache cannot hold, or why
    nothing is taken off for it. None for a question that is not a dense matrix product."""
    operands = [DENSE.get((one.get("takeover") or {}).get("contract")) for one in question["originals"]]
    if not all(operands):
        return None
    if card not in CARDS:
        return {
            "us_per_launch": 0.0,
            "why_none": "the pack names no card whose cache and bandwidth are known here",
        }
    sizes = []
    for one, names in zip(question["originals"], operands):
        params = one["takeover"].get("params") or {}
        args = {arg.get("name"): arg for arg in one.get("args") or []}
        total = 0
        for name in names:
            arg = args.get(params[name]) if isinstance(params.get(name), str) else None
            shape = (arg or {}).get("shape")
            if not (shape and arg.get("dtype") in BYTES and all(isinstance(n, int) and n > 0 for n in shape)):
                return {
                    "us_per_launch": 0.0,
                    "why_none": f"the shape or dtype of its operand {params.get(name) or name} is not read",
                }
            total += math.prod(shape) * BYTES[arg["dtype"]]
        sizes.append(total)
    # the smallest of the calls the question holds: no launch is taken to read more than each of them does
    held = CARDS[card]
    us = max(0, min(sizes) - held["cache_bytes"]) / held["bytes_per_us"]
    return {"us_per_launch": round(us, 3), "operand_bytes": min(sizes), "card": card} | held


def stack_of(pack, question):
    """One sampled stack of the question that passes the call site: the framework's and AKLR's frames, outer first."""
    site = question["originals"][0].get("call_site") or {}
    for i in question["covers"]:
        if not re.fullmatch(r"\w[\w.-]*", i):
            raise SystemExit(f"{i!r} is no item of a pack")
        item = read_in(pack, f"items/{i}.json")
        for stack in item.get("stacks", []):
            frames = [f for f in stack["frames"] if f.get("package") in PACKAGES]
            where = [(f.get("rel") or f.get("file"), f["line"], f["function"]) for f in frames]
            if any(site and w[0].endswith(site["file"]) and w[1] == site["line"] for w in where):
                return list(reversed(where))
    return []


def apart_in(held):
    """Which values the checker's record sets apart: by purpose where it says the purposes."""
    sides = (
        ("native", "native has"),
        ("contract", "the contract has"),
        ("native_only", "only native has"),
        ("contract_only", "only the contract has"),
    )

    def of(row):
        return ", ".join(f"{say} {value}" for key, say in sides for value in row.get(key) or [])

    rows = [f"{row.get('purpose')}: {of(row)}" for row in held.get(held["status"]) or []]
    return "; ".join(rows) if rows else of(held)


def unread_in(held):
    """The sampled kernels whose bodies the checker's record says it did not read, told by why."""
    by = {}
    for symbol, why in sorted((held.get("unread_kernels") or {}).items()):
        name = symbol if len(symbol) <= 60 else f"{symbol[:60]}..."
        by.setdefault(why, []).append(name)
    return "; ".join(
        f"{why}: {', '.join(names[:4])}" + (f" and {len(names) - 4} more" if names[4:] else "")
        for why, names in sorted(by.items())
    )


def wants_zero_rows(one):
    """A sampled kernel that has a source to read was not read: a comparison has to go where a constant would act."""
    held = one.get("constants") or {}
    return any(why != "binary only" for why in (held.get("unread_kernels") or {}).values())


def constants_lines(one):
    """What the report says of the floors and epsilons of an entry's two sides."""
    held, reading, out = one.get("constants") or {}, one.get("source_reading") or {}, []
    if held.get("status") in ("differ", "unread"):
        head = "differ" if held["status"] == "differ" else "not read on both sides"
        out.append(f"- **Constants {head}**: {plain(apart_in(held))}")
    elif held.get("status") == "unchecked":
        out.append(f"- **Constants not compared**: {plain(held.get('why'))}")
    elif held.get("status") == "none_seen":
        out.append(
            "- **Constants**: none seen on either side. Not every sampled kernel was read, so this does not show "
            "that the two sides agree"
        )
    elif held.get("status") in NOTHING_OPEN:
        compiled = (
            "Of compiled code only the sampled kernels' own bodies were read"
            if (held.get("compiled") or {}).get("read")
            else "Compiled code was not read"
        )
        out.append(
            f"- **Constants**: none differ in what was read. {compiled}, so this does not show that the two sides agree"
        )
    if unread := unread_in(held):
        out.append(f"- **Kernel bodies not read**: {plain(unread)}")
    if held.get("not_run"):
        out.append(
            "- **Branches not counted**: the sampled calls did not take "
            f"{plain(', '.join(held['not_run']))}; a route has to hand such calls back"
        )
    if record := reading.get("record"):
        said = (
            "agree; rounding and the order of sums are not part of this, so the errors are still measured"
            if record["verdict"] == "agree"
            else f"differ: {record['difference']}"
        )
        out.append(
            f"- **Read by hand**: where this call goes the floors and epsilons {plain(said)}. "
            f"By {plain(record['by'])}: {plain('; '.join(record['basis']))}"
        )
    elif reading.get("stale"):
        out.append(f"- **A record does not apply**: {plain(reading['stale'])}")
    return out


def why_native(one):
    """Why the native kernel ran: the condition that declined, or the line that shows no route hangs there."""
    if one["verdict"] == "declined":
        said = one["declines"]
        values = ", ".join(f"{k} = {v}" for k, v in (said.get("values") or {}).items())
        return f"{code(said['file'] + ':' + str(said['line']))}: the condition {code(said['source'])} does not let it through ({plain(values)})"
    said = one.get("not_served_because")
    if isinstance(said, dict):
        return f"{plain(said.get('says'))} ({code(str(said.get('file')) + ':' + str(said.get('line')))})"
    return "not given"


def facts_of(tree):
    """{contract: its outputs, the inputs its kernel writes in place, its bounds} of a tree the caller trusts."""
    command = [sys.executable, "-B", str(HERE / "contract_facts.py"), "--tree", str(tree)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if done.returncode:
        raise SystemExit(f"the contracts of {tree} cannot be read: {done.stderr[-400:]}")
    return json.loads(done.stdout.splitlines()[-1])


def passed(one):
    """What of the call two measurements have to share: each tensor's name, shape and dtype."""
    return sorted((str(a.get("name")), list(a.get("shape") or []), str(a.get("dtype"))) for a in one)


def compared_with_native(one, facts, compared):
    """(whether the errors of both kernels are known for this call, why not or what is less exact)."""
    takeover = one.get("takeover") or {}
    contract = takeover.get("contract")
    said, held = compared.get(one.get("id")), facts.get(contract)
    if not isinstance(said, dict):
        return False, "nobody measured both kernels' errors on the same inputs"
    if not held:
        return False, f"which tensors {contract} writes is not known: give --tree or --contracts"
    if said.get("contract") != contract or passed(said.get("args") or []) != passed(one.get("args") or []):
        return False, "the comparison is of another contract or of other arguments"
    if said.get("params") != (takeover.get("params") or {}):
        return False, "the comparison passed other params than the question does"
    if missing := [k for k in ("inputs", "reference", "source") if not is_text(said.get(k))]:
        return False, f"the comparison does not give its {', '.join(missing)}"
    absent = set(said.get("absent") or [])
    if extra := sorted(absent - set(held.get("optional") or [])):
        return False, f"the comparison leaves out {', '.join(extra)}, which every call writes"
    names = sorted({*held["outputs"], *held["written_in_place"]} - absent)
    errors = said.get("errors") if isinstance(said.get("errors"), dict) else {}
    if "max_abs" not in errors or not set(errors) & set(AVERAGES):
        return False, f"the comparison needs max_abs and one of {', '.join(AVERAGES)}"
    if unknown := sorted(set(errors) - {"max_abs", *AVERAGES, *COUNTS}):
        return False, f"{', '.join(unknown)} is no metric that is smaller for the better kernel"
    worse = []
    for metric, sides in errors.items():
        native, aklr = (sides.get(side) if isinstance(sides, dict) else None for side in ("native", "aklr"))
        if not names or not all(is_error_of(side, names) for side in (native, aklr)):
            return False, f"the comparison needs both kernels' {metric} of each of {', '.join(names)}"
        worse += [f"{metric} of {n} {aklr[n]:g} over {native[n]:g}" for n in names if aklr[n] > native[n]]
    return True, ", ".join(worse) or None


def is_text(said):
    return isinstance(said, str) and bool(said.strip())


def is_error_of(side, names):
    """A number that can be an error for each of ``names`` and for nothing else."""
    return (
        isinstance(side, dict)
        and sorted(side) == names
        and all(type(size) in (int, float) and math.isfinite(size) and size >= 0 for size in side.values())
    )


def constants_of(one):
    """The values of the small constants that a comparison has to reach: those that one side of an entry has and the
    other has not, and, where a sampled kernel was not read, all that either side was read to have."""
    said = one.get("constants") or {}
    apart = {*(said.get("native_only") or []), *(said.get("contract_only") or [])}
    if said.get("status") == "unread" and said.get("unread_kernels"):
        apart |= {*(said.get("native") or {}), *(said.get("reference") or {})}
    return sorted(apart)


def read_by_hand(one):
    """The record of a person's reading that applies to this entry, or None (verified.py)."""
    return (one.get("source_reading") or {}).get("record")


def constants_open(question, facts, compared):
    """Why the small constants of the two sides are not settled, or None. They are settled by a person's record of both
    sources, or by the errors of both kernels where the comparison says that its inputs reach every value that only one
    side has."""
    out = []
    for one in question["originals"]:
        status = (one.get("constants") or {}).get("status")
        if status in NOTHING_OPEN or read_by_hand(one):
            continue
        values = constants_of(one)
        if compared_with_native(one, facts, compared)[0]:
            if set(values) <= set(compared[one["id"]].get("reaches") or []):
                continue
        if status in ("differ", "unread"):
            said = one["constants"]
            how = "the two sides differ in" if status == "differ" else "one side was not read to have"
            if status == "unread" and not (said.get("native_only") or said.get("contract_only")):
                how = "not every sampled kernel was read, so it is open whether both sides have"
            out.append(f"{how} {', '.join(values)}: no comparison on inputs that reach them")
        else:
            out.append("the floors and epsilons of the two sides were not compared")
    return "; ".join(dict.fromkeys(out)) or None


def condition_of(question, facts):
    """What the errors of a kernel have to show before it may take the native one's place, by contract."""
    asked = []
    for contract in sorted(
        {str((one.get("takeover") or {}).get("contract")) for one in question["originals"]}
    ):
        held = facts.get(contract)
        names = sorted({*held["outputs"], *held["written_in_place"]}) if held else []
        which = ", ".join(names) or "every output and every input written in place"
        bounds = (
            f"; its own bounds, {', '.join(held['bounds'])}, are not enough"
            if held and held["bounds"]
            else ""
        )
        asked.append(f"{contract}: {which}{bounds}")
    reach = sorted({value for one in question["originals"] for value in constants_of(one)})
    also = f", with inputs that reach {', '.join(reach)}" if reach else ""
    if any(wants_zero_rows(one) for one in question["originals"]):
        also += (
            ", and with rows near zero and all zero among the inputs, their errors reported apart "
            "(not every sampled kernel was read)"
        )
    return (
        "On the same inputs and against one reference, the kernel's measured error is not above the native kernel's, "
        f"for each of these ({'; '.join(asked)}){also}"
    )


def holds_of(question):
    unasked = {"holds": ["rule_unread"] if question["verdict"] in LISTED else []}
    dispatch = question.get("dispatch") or unasked
    out = [(h, None) for h in dispatch.get("holds", [])]
    out += [("doubted", s) for s in dispatch.get("said") or [] if "doubted" in dispatch.get("holds", [])]
    review = question.get("review")
    if not (isinstance(review, dict) and review.get("stands") is True):
        out.append(
            (
                "not_confirmed",
                (review or {}).get("reason")
                if isinstance(review, dict)
                else "there is no independent review",
            )
        )
    if question.get("earlier"):
        out.append(("changed", None))
    kept = {}
    for name, why in out:
        kept[name] = why or kept.get(name)
    return kept


def priority(which, gain):
    """P1 first. Cheap and worth half a percent, then cheap or worth one percent, then the rest."""
    if which in ("reuse", "check"):
        return "P1" if gain >= 0.005 else "P2"
    return "P2" if gain >= 0.01 else "P3"


def left_of(question):
    """(what is left to do, the rows of the points that are short, the check's words for it) over a question's entries."""
    entries = question["originals"]
    needs = sorted({need for one in entries for need in one.get("needs") or ()})
    rows = [row for one in entries for row in one.get("points") or ()]
    said = "; ".join(dict.fromkeys(one["points_note"] for one in entries if one.get("points_note")))
    return needs, rows, said


def slowness(rows):
    """What was measured of the kernels that are too slow, each once."""
    return list(
        dict.fromkeys(
            f"measured {row['speedup']:.2f} times the native kernel's speed, below the {row['threshold']} it has to reach"
            for row in rows
            if row.get("status") == "not_qualified" and row.get("speedup") is not None
        )
    )


def list_of(question, holds, gain, facts, compared):
    """(the list a question belongs to, what is not compared yet). A question of several parts is handed out as one: a
    part whose kernel exists is compared first, also where another part still needs its kernel."""
    needs, _, said = left_of(question)
    if "accuracy" in needs:
        holds["accuracy_failed"] = said or None
    if "unread" in needs:
        holds["points_unread"] = said or None
    read = [read_by_hand(one) for one in question["originals"]]
    if apart := [r["difference"] for r in read if r and r["verdict"] == "differ"]:
        holds["other_arithmetic"] = "; ".join(dict.fromkeys(apart))
    is_whole = question.get("after_wiring") == "ready"
    exist = [one for one in question["originals"] if is_whole or one.get("after_wiring") == "ready"]
    if not exist:
        # what the new kernel has to show settles what an answer said of the numerics
        holds.pop("numeric_difference", None)
    known = [compared_with_native(one, facts, compared) for one in exist]
    if worse := [why for is_known, why in known if is_known and why]:
        holds["less_exact"] = "; ".join(worse)
    said = [why for is_known, why in known if not is_known]
    # the checker holds a question for its constants: no person's word lifts that, a comparison that reaches them does
    if "constants" in holds:
        del holds["constants"]
        said.append(constants_open(question, facts, compared))
    open_ = "; ".join(dict.fromkeys(filter(None, said))) or None
    work = "check" if open_ else "reuse" if is_whole else "kernel"
    return "hold" if holds else "low" if gain < LOW else work, open_


def ranked(pack, merged, times, facts, compared, records=None):
    lists = {name: [] for name in LISTS}
    card = card_of(pack)
    for question in merged["questions"]:
        if question["verdict"] not in LISTED and not question.get("earlier"):
            continue
        # set here whatever an entry carried under this name: nothing an answer says is a person's reading
        originals = [
            one | {"source_reading": records.of(one) if records else None} for one in question["originals"]
        ]
        question = question | {"originals": originals}
        read = read_floor(question, card)
        floors = dict.fromkeys(question["covers"], read["us_per_launch"]) if read else None
        share, gain = times.bound(question["covers"], question.get("reached"), floors)
        by_launch = times.bound(question["covers"], question.get("reached"))[1]
        # one call of the kernel also stands for these launches, which other questions cover
        removes = question.get("removes") or {}
        gone = times.bound(removes, removes)[1]
        unsure = question.get("removes_open") or {}
        gain += gone
        by_launch += gone
        whole = None
        if read and "operand_bytes" in read:
            us = read["operand_bytes"] / read["bytes_per_us"]
            floors = dict.fromkeys(question["covers"], us)
            whole = round(times.bound(question["covers"], question.get("reached"), floors)[1] + gone, 6)
        holds = holds_of(question)
        which, not_compared = list_of(question, holds, gain, facts, compared)
        one = question["originals"][0]
        lists[which].append(
            {
                "id": question["id"],
                "verdict": question["verdict"],
                "after_wiring": question.get("after_wiring"),
                **({"needs": left_of(question)[0]} if left_of(question)[0] else {}),
                "covers": question["covers"],
                "share_of_kernel_time": question["share"],
                "share_of_step": round(share, 6),
                "gain_bound_of_step": round(gain, 6),
                "gain_bound_by_launch_floor_of_step": round(by_launch, 6),
                "read_floor": read,
                "gain_bound_if_read_whole_of_step": whole,
                "reached": question.get("reached") or {},
                "removes": removes,
                "launches": question.get("launches") or {},
                "gain_bound_of_removed": round(gone, 6),
                "removes_open": unsure,
                "gain_bound_of_open": round(times.bound(unsure, unsure)[1], 6),
                "gain_bound_of_request": end_to_end(times, gain),
                "priority": priority(which, gain) if which in KINDS else None,
                "holds": holds,
                "settle_first": (question.get("dispatch") or {}).get("settle_first") or [],
                "accuracy_condition": condition_of(question, facts) if which in KINDS else None,
                "not_compared": not_compared,
                "contract": (one.get("takeover") or {}).get("contract"),
                "call_site": one.get("call_site") or {"file": "?", "line": 0, "function": "?"},
                "args": one.get("args") or [],
                "why_native": why_native(one),
                "stack": stack_of(pack, question),
                **(
                    {"native_kernels": native_kernels(pack, question["covers"])}
                    if left_of(question)[0]
                    else {}
                ),
                "originals": question["originals"],
                "review": question.get("review"),
                "earlier": question.get("earlier") or [],
            }
        )
    order = {"P1": 0, "P2": 1, "P3": 2, None: 3}
    for held in lists.values():
        held.sort(key=lambda q: (order[q["priority"]], -q["gain_bound_of_step"], q["id"]))
    listed = [q for which in KINDS for q in lists[which]]
    for question in listed:
        question["marks"] = marks_of(question, listed)
    return lists


def marks_of(question, listed):
    """What a table says beside a question in a word or two, of the program's own words: what has to be settled before the
    work starts, by its author's word or by the reviewer's, and which questions count launches that this one counts."""
    said = {kind for one in question["settle_first"] for kind in (one["kind"], one["review_kind"])}
    kinds = sorted(said, key=SETTLE.index)
    needs, rows, _ = left_of(question)
    out = [LEFT[need][0] for need in needs if need in LEFT]
    if slow := slowness(rows):
        out.append("; ".join(slow))
    out += [f"settle first: {', '.join(kinds).replace('_', ' ')}"] if kinds else []
    beside = {}
    for other in listed:
        if other is not question and (shared := share_launches(question, other)):
            beside.setdefault(shared, []).append(other["id"])
    return out + [f"{how} {', '.join(beside[how])}: do not add up" for how in SHARED if how in beside]


def counted_of(question):
    """{item: (how much of it the question counts, {n: part} of its stacks where the question names them)}."""
    parts = {i: question["reached"].get(i, 1.0) for i in question["covers"]} | question["removes"]
    return {i: (part, question["launches"].get(i) or None) for i, part in parts.items()}


def share_launches(one, other):
    """ "overlaps", "may overlap" or None: whether two questions count the same launches."""
    here, there = counted_of(one), counted_of(other)
    out = None
    for i in here.keys() & there.keys():
        (part, stacks), (part_there, stacks_there) = here[i], there[i]
        if WHOLE <= max(part, part_there) or (
            stacks and stacks_there and stacks.keys() & stacks_there.keys()
        ):
            return SHARED[0]
        if not (stacks and stacks_there):
            out = SHARED[1]
    return out


def end_to_end(times, gain):
    """The bound as a share of a request's time, when the sample says how much of it this phase is."""
    fraction = times.request.get("phase_fraction")
    return round(gain * fraction, 6) if isinstance(fraction, (int, float)) and 0 < fraction <= 1 else None


VERIFY = {
    "reuse": "Switch only this route in one and the same stack: first see in the log that the kernel serves, then compare the "
    "outputs, then the step time",
    "check": "Measure both kernels' errors as the accuracy condition says, and only then wire the route",
    "kernel": "Measure the kernel for these sizes on one GPU first: its error not above the native kernel's and no slower than "
    "it; then wire the route and compare the outputs and the step time",
}


def native_kernels(pack, covers):
    """{item: the names of the native kernels it launches}, for those that name one."""
    named = {
        i: [kernel["name"] for kernel in read_in(pack, f"items/{i}.json").get("kernels", [])] for i in covers
    }
    return {i: names for i, names in named.items() if names}


def left_lines(one, times, native):
    """What is left to do for one entry, the points it is left at and the native kernels to hold a new one against."""
    rows = one.get("points") or []
    said = [LEFT[need][1] if need in LEFT else HELD[need] for need in one["needs"]]
    if one.get("after_wiring_claimed") == "ready":
        said.append("the answer said wiring alone serves it; the schemas do not bear that out")
    out = [f"- **What is left to do**: {'; '.join(said + slowness(rows))}"]
    if one.get("points_note"):
        out.append(f"  - As the schemas have it: {plain(one['points_note'])}")
    for row in rows:
        facts = [f"contract {code(row['contract'])}", f"axes {code(json.dumps(row['axes']))}"]
        facts += [f"dtypes {code(json.dumps(row['dtypes']))}", f"layout {code(row['layout'])}"]
        if row.get("attrs"):
            facts.append(f"attributes {code(json.dumps(row['attrs']))}")
        facts.append(f"status {code(row['status'])}")
        if row.get("kernels"):
            facts.append(f"kernels {code(', '.join(row['kernels']))}")
        out.append(f"  - Point: {', '.join(facts)}")
    for i in one.get("covers") or []:
        if i in native and i in times.items:
            of = times.items[i]
            a_step = of.get("launches_per_step")
            out.append(
                f"  - Native kernels to hold it against ({i}): {', '.join(code(name) for name in native[i])}; "
                f"{of['us_per_step']:.0f} us a step, {of['one_launch_us_median']:.1f} us a launch"
                + ("" if a_step is None else f", {a_step:g} launches a step")
            )
    return out


def how_to_verify(question, which):
    """The verification of a question: by what is left to do where the check said it, else by its list."""
    needs, rows, _ = left_of(question)
    work = [LEFT[need][2] for need in needs if need in LEFT]
    ready = [question, *question["originals"]]
    if which == "check" and work and not any(one.get("after_wiring") == "ready" for one in ready):
        return (
            "No kernel at this point can be compared yet: first settle the floors and epsilons (a contract that works "
            "with the native ones), then measure a new kernel against the native one as the accuracy condition says"
        )
    if which != "kernel" or not work:
        return VERIFY[which]
    bar = sorted({row["threshold"] for row in rows if row.get("threshold")})
    speed = (
        f"at least {bar[-1]} times its speed" if bar else "faster than it by the margin the dispatch asks for"
    )
    then = (
        "the route is there already: see in the log that the kernel serves"
        if question["originals"][0]["verdict"] == "points_missing"
        else "only then wire the route"
    )
    return (
        f"{'. '.join(work)}: its error not above the native kernel's and {speed}; {then}, and compare the outputs and "
        "the step time"
    )


def read_whole(question):
    """The bound were the operands read whole, where that is another figure than the bound itself, or None."""
    whole = question.get("gain_bound_if_read_whole_of_step")
    if whole is None or f"{whole:.2%}" == f"{question['gain_bound_of_step']:.2%}":
        return None
    return whole


def read_line(read, question):
    """What a question says of its read floor, the second floor, beside the launch floor."""
    if why := read.get("why_none"):
        return f"- **Read floor**: none taken off, {why}"
    size, cache = read["operand_bytes"], read["cache_bytes"]
    whole = read_whole(question)
    beside = (
        ""
        if whole is None
        else f". Were its operands read whole from memory, nothing from the cache, the bound would be {whole:.2%}: "
        "that one is not a bound"
    )
    if not read["us_per_launch"]:
        return f"- **Read floor**: none, its operands ({size / 1e6:.0f} MB a launch) fit in the last-level cache{beside}"
    return (
        f"- **Read floor**: {read['us_per_launch']:.1f} us a launch: {size / 1e9:.2f} GB of operands, less what the "
        f"{cache >> 20} MiB last-level cache holds, at {read['bytes_per_us'] / 1e6:g} TB/s peak ({read['card']}). It "
        "counts for the launches at least that long; by the launch floor alone the bound would be "
        f"{question['gain_bound_by_launch_floor_of_step']:.2%} of the step{beside}"
    )


def details(question, which, times):
    out = [
        f"#### {question['priority'] or '—'} · {question['id']} · {plain(question['call_site']['function'])}"
    ]
    gain = f"at most {question['gain_bound_of_step']:.2%} of the step"
    if question["gain_bound_of_request"] is not None:
        gain += f", at most {question['gain_bound_of_request']:.2%} of the whole request"
    items = [times.items[i] for i in question["covers"]]
    basis = ", ".join(
        f"{o['us_per_step']:.0f} us a step, {o['one_launch_us_median']:.1f} us a launch" for o in items[:4]
    )
    more = f" and {len(items) - 4} more" if len(items) > 4 else ""
    out.append(
        f"- **Upper bound of the gain**: {gain}. It takes {question['share_of_step']:.2%} of the step ({basis}{more}); "
        f"step {times.step_us / 1000:.2f} ms ({'baseline' if times.step_from == 'baseline' else 'profiled window'}), "
        f"launch floor {times.floor_us:.1f} us. A bound, not a forecast"
    )
    beside = sum(o.get("off_critical_path") or 0 for o in items) / max(
        sum(o["us_per_step"] for o in items), 1e-9
    )
    if read := question.get("read_floor"):
        out.append(read_line(read, question))
    partly = {i: r for i, r in question["reached"].items() if r < 0.995}
    if partly:
        said = ", ".join(f"{r:.0%} of {i}" for i, r in partly.items())
        out.append(
            f"- **Out of reach**: a change here reaches {said}, and the bound counts only that; the other launches come from "
            "other functions, or are calls the contract does not take"
        )
    if question["removes"]:
        gone = ", ".join(f"{r:.0%} of {i}" for i, r in question["removes"].items())
        out.append(
            f"- **Launches it makes unnecessary**: {gone}, {question['gain_bound_of_removed']:.2%} of the bound above. Where "
            "the table's note names another question that counts them too, do not add the bounds up"
        )
    if question["removes_open"]:
        may = ", ".join(f"{r:.0%} of {i}" for i, r in question["removes_open"].items())
        out.append(
            f"- **To check, not counted**: it may make {may} unnecessary as well, at most {question['gain_bound_of_open']:.2%} "
            "of the step more. Its arguments take a tensor of these launches, which can also be their result"
        )
    for said in dict.fromkeys(
        m["calls_not_asked"] for m in question["originals"] if m.get("calls_not_asked")
    ):
        out.append(
            f"- **Calls that were not asked one by one**: {plain(said)}; the bound is not lowered for them"
        )
    if beside >= 0.1:
        out.append(
            f"- **Note**: {beside:.0%} of this time runs beside the main stream; saving it may not shorten the step"
        )
    for one in question["settle_first"]:
        kind, seen = (one[k].replace("_", " ") for k in ("kind", "review_kind"))
        also = f"; to the review, about the {seen}" if seen != kind else ""
        out.append(
            f"- **Settle first** (a reservation of the analysis, about the {kind}{also}): {plain(one['said'])} "
            f"The review: {plain(one['review'])}"
        )
    if question["holds"]:
        said = "; ".join(
            HOLDS.get(h, plain(h)) + (f" ({plain(why)})" if why else "")
            for h, why in question["holds"].items()
        )
        out.append(f"- **Why it is on hold**: {said}")
    if suggests := plain((question["review"] or {}).get("suggests")):
        out.append(f"- **The review adds**: {suggests}")
    if question["earlier"]:
        last = question["originals"][0]
        for one in question["earlier"]:
            seen = one.get("review") or {}
            out.append(
                f"- **First round**: {NAMES.get(one.get('verdict'), one.get('verdict'))}. {plain(one.get('why'))}"
                f" Review: {plain(seen.get('reason')) or 'none'}"
            )
        out.append(
            f"- **Second answer**: {NAMES.get(last['verdict'], last['verdict'])}. {plain(last.get('why'))}"
        )
    for n, one in enumerate(question["originals"]):
        if one["verdict"] not in LISTED:
            continue  # what it became takes no interface: the two rounds above say it
        site, takeover = one["call_site"], one["takeover"]
        head = "" if len(question["originals"]) == 1 else f" ({n + 1}/{len(question['originals'])})"
        out.append(
            f"- **Call site**{head}: {code(site['file'] + ':' + str(site['line']))} {code(site['function'])}"
        )
        args = "; ".join(
            f"{code(a['name'])} {plain(a['shape'])} {plain(a.get('dtype'))}" for a in one["args"]
        )
        out.append(f"- **Arguments**: {args}")
        out.append(
            f"- **How AKLR takes it**: contract {code(takeover.get('contract'))}. {plain(takeover.get('change'))}"
        )
        if at := one.get("attach"):
            out.append(
                f"- **Where it attaches** (read from the sources): {at['how']} on {code(at['at'])}, in {code(at['in'])}; "
                "nothing in AITER or in the framework is changed"
                + (
                    ". What is said above of a change in AITER is not part of this work"
                    if at.get("elsewhere")
                    else ""
                )
            )
        if one.get("interface"):
            way = one["interface"]
            todo = "; ".join(way["needs"]) or "it was on when the sample was taken"
            out.append(
                f"  - Through AITER's plugin interface (op={plain(way['op'])}, "
                f"selector {code(way['selector'] or 'none yet')}): {plain(todo)}"
            )
        if takeover.get("params"):
            out.append(f"  - Argument mapping: {code(json.dumps(takeover['params'], ensure_ascii=False))}")
        out.append(f"- **Why it is not served now**: {why_native(one)}")
        note = one.get("after_wiring_note")
        if one.get("needs"):
            out += left_lines(one, times, question["native_kernels"])
        else:
            out.append(
                "- **Once wired**: "
                + (
                    "a measured point that passes exists and can serve"
                    if one.get("after_wiring") == "ready"
                    else "a kernel, a point or a measurement is missing"
                    + (f" ({plain(note)})" if note else "")
                )
            )
        out.append(f"- **Cost**: {plain(one.get('cost')) or 'not given'}")
        out.append(f"- **Risk**: {plain(one.get('risk')) or 'not given'}")
        if isinstance(one.get("numerics"), dict):
            held = one["numerics"]
            sides = "; ".join(
                f"{label}: {plain(held[k].get('says'))} ({code(str(held[k].get('file')) + ':' + str(held[k].get('line')))})"
                for k, label in (("native", "native"), ("aklr", "AKLR"))
            )
            out.append(f"- **Number formats**: {'the same' if held.get('same') else 'different'}. {sides}")
        if one.get("numeric_difference"):
            out.append(f"- **Numeric difference**: {plain(one['numeric_difference'])}")
        out += constants_lines(one)
        if one.get("plugin_rule"):
            out.append(
                f"- **Plugin rule**: {plain(one['plugin_rule'])}. {plain(one.get('plugin_rule_basis'))}"
            )
        out.append(f"- **Analysis**: {plain(one.get('why'))}")
    if which in KINDS:
        out.append(f"- **Accuracy condition**: {plain(question['accuracy_condition'])}")
    if question["not_compared"]:
        out.append(f"- **Not compared yet**: {plain(question['not_compared'])}")
    if which in VERIFY:
        out.append(f"- **How to verify**: {how_to_verify(question, which)}")
    if question["stack"]:
        frames = "\n".join(f"{file}:{line} {function}" for file, line, function in question["stack"])
        out += [
            "",
            "<details><summary>Sampled call stack, outer first</summary>",
            "",
            "```",
            frames.replace("```", "'''"),
            "```",
            "",
            "</details>",
        ]
    return out


def union_of(counted):
    """(the least, the most) of an item that several questions count together, each given as (part, {n: part} or None). A
    stack that two of them name is counted once. The two differ where a question does not name its stacks, or counts only
    some calls of a stack that another one counts too: which of them are the same is not known then."""
    named = [(part / sum(stacks.values()), stacks) for part, stacks in counted if stacks]
    unnamed = [part for part, stacks in counted if not stacks]
    least = most = 0.0
    for n, weight in {n: w for _, stacks in named for n, w in stacks.items()}.items():
        parts = [1.0 if part >= WHOLE else part for part, stacks in named if n in stacks]
        least += weight * max(parts)
        most += weight * min(1.0, sum(parts))
    return max(least, *unnamed, 0.0), min(1.0, most + sum(unnamed))


def read_floors(questions):
    """{item: the read floor that every question counting it allows}; none for one that a question makes unnecessary."""
    floors = {}
    for question in questions:
        us = (question.get("read_floor") or {}).get("us_per_launch", 0.0)
        for item in question["covers"]:
            floors[item] = min(floors.get(item, us), us)
    return floors | {item: 0.0 for question in questions for item in question["removes"]}


def together(questions, times):
    """{item: (the least, the most)}: between which the bound lies of what the step saves of it by all the questions."""
    counted = {}
    for question in questions:
        for item, one in counted_of(question).items():
            counted.setdefault(item, []).append(one)
    whole = {item: gain for item, (_, gain) in times.bounds(counted, read=read_floors(questions)).items()}
    return {item: tuple(whole[item] * part for part in union_of(held)) for item, held in counted.items()}


def at_most(questions, times):
    """{item: what the step saves of it at most by all the questions}."""
    return {item: most for item, (_, most) in together(questions, times).items()}


def kind_of(which, question):
    """What a table calls a question. "kernel needed" is said only where the question does not say more."""
    needs = question.get("needs") if which == "kernel" else None
    return ", ".join(dict.fromkeys(NEEDED.get(need, "held") for need in needs or ())) or KINDS[which]


def handed(lists):
    """The questions to hand out, counted by what the tables call them."""
    counted = collections.Counter(kind_of("kernel", question) for question in lists["kernel"])
    rest = ", ".join(f"{kind} {n}" for kind, n in counted.items()) or f"{KINDS['kernel']} 0"
    return f"{KINDS['reuse']} {len(lists['reuse'])}, {rest}"


def title_of(which, questions):
    """A section's heading. It does not say "Kernel needed" over questions that lack something else."""
    if which == "kernel" and any(question.get("needs") not in (None, ["kernel"]) for question in questions):
        return "Not served yet: the contract takes the call, and each question says what is left to do"
    return TITLES[which]


def report(lists, merged, times, about):
    given = lists["reuse"] + lists["kernel"]
    out = ["## What AKLR could take over in this sample", ""]
    out += [f"- {plain(k)}: {plain(v)}" for k, v in about.items()]
    both = together(given, times).values()
    least, total = (sum(one[k] for one in both) for k in (0, 1))
    unsure = (
        f" (from {least:.2%}, if all that may be the same launches are: the sample does not tell)"
        if f"{least:.2%}" != f"{total:.2%}"
        else ""
    )
    out += [
        "",
        f"**{len(given)} to hand out** ({handed(lists)}), "
        f"together at most {total:.2%} of the step{unsure}; {len(lists['check'])} to compare first, on hold {len(lists['hold'])}, "
        f"low gain {len(lists['low'])}.",
    ]
    if waiting := [q["id"] for q in lists["hold"] if list(q["holds"]) == ["other_version"]]:
        out.append(
            f"**{len(waiting)} of those on hold wait for nothing but another sample** ({', '.join(waiting)}): the sampled AITER "
            "keeps their function closed, the one that stack.json names opens it."
        )
    if not given:
        out.append(
            "**This sample has nothing to hand out.** That is reported as it is and does not count as a finding."
        )
    out += [
        "",
        "Every gain is an upper bound and was not measured on a GPU; a profiled step is longer than one without the profiler.",
        "",
    ]
    if given or lists["check"]:
        # a column of its own only where some question has a second figure
        beside = any(read_whole(q) is not None for which in KINDS for q in lists[which])
        second = " If read whole (not a bound) |" if beside else ""
        out += [
            f"| Priority | Question | Kind | Call site | Contract | At most of the step |{second} Note |",
            "|---|---|---|---|---|---|---|" + ("---|" if beside else ""),
        ]
        for which in KINDS:
            for q in lists[which]:
                whole = read_whole(q)
                if not beside:
                    second = ""
                elif whole is None:
                    second = " — |"
                else:
                    second = f" {whole:.2%}; the bound takes {q['read_floor']['cache_bytes'] >> 20} MiB of cache off |"
                out.append(
                    f"| {q['priority']} | {q['id']} | {kind_of(which, q)} | {code(q['call_site']['function'])} | "
                    f"{code(q['contract'])} | {q['gain_bound_of_step']:.2%} |{second} "
                    f"{plain('; '.join(q['marks'])) or '—'} |"
                )
        out.append("")
    for which in LISTS:
        if lists[which]:
            out += [f"### {title_of(which, lists[which])} ({len(lists[which])})", ""]
            for question in lists[which]:
                out += [*details(question, which, times), ""]
    out += ["### The other hotspots", "", "| Verdict | Questions | Kernel time |", "|---|---|---|"]
    for verdict, title in OTHERS.items():
        held = [q for q in merged["questions"] if q["verdict"] == verdict and not q.get("earlier")]
        if held:
            out.append(f"| {title} | {len(held)} | {sum(q['share'] for q in held):.1%} |")
    unread = [q for q in merged["questions"] if q["verdict"] == "undecided" and not q.get("earlier")]
    if unread:
        out += ["", "Not decided:"]
        for q in unread:
            one = q["originals"][0]
            why = "; ".join(one.get("rejected_because") or []) or one.get("missing")
            out.append(f"- {q['id']} ({' '.join(q['covers'])}, {q['share']:.1%}): {plain(why)}")
    clashes = merged.get("conflicts") or []
    if clashes:
        out += [
            "",
            f"Different verdicts for one place, not merged ({len(clashes)}): "
            f"{'; '.join(', '.join(c['ids']) for c in clashes)}",
        ]
    return "\n".join(out) + "\n"


def said_of(merged):
    """[{"id", "verdict", "file", "function"}]: what was concluded at each call site, for a reader of several phases."""
    out = []
    for question in merged["questions"]:
        sites = {
            (str(site.get("file")), str(site.get("function")))
            for one in question.get("originals") or []
            if isinstance(site := one.get("call_site"), dict)
        }
        told = {"id": question["id"], "verdict": question["verdict"]}
        out += [told | {"file": file, "function": function} for file, function in sorted(sites)]
    return out


def cut(text):
    """The report as one comment: whole details blocks dropped from the end, never half of one."""
    if len(text) <= COMMENT_LIMIT:
        return text
    parts = text.split("\n<details>")
    head, blocks = parts[0], parts[1:]
    slim = head + "".join(b.partition("</details>")[2] for b in blocks)
    note = "\n\n(Shortened to fit one comment: the call stacks are in report_full.md.)\n"
    if len(slim) + len(note) > COMMENT_LIMIT:
        slim = slim[: COMMENT_LIMIT - len(note)].rsplit("\n#### ", 1)[0]
    return slim + note


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--merged", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--about", type=Path)
    parser.add_argument("--compared", type=Path, help="{question part: the errors of both kernels}")
    parser.add_argument("--verified", type=Path, help="what a person read in both sources (verified.py)")
    parser.add_argument(
        "--tree",
        type=Path,
        help="an AKLR tree you trust: its Python is run to read its contracts, unless --contracts says them, and "
        "--verified reads its files",
    )
    parser.add_argument("--contracts", type=Path, help="what contract_facts.py wrote of such a tree")
    parser.add_argument(
        "--aiter-repo",
        type=Path,
        help="a git repository of the AITER that was sampled, with --aiter-commit: its objects are read for the files "
        "that a record names and that did not come with the sample",
    )
    parser.add_argument("--aiter-commit", help="the commit of --aiter-repo that was sampled")
    args = parser.parse_args(argv)
    if bool(args.aiter_repo) != bool(args.aiter_commit):
        raise SystemExit("--aiter-repo and --aiter-commit go together")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: a ranked list is written once")
    merged = json.loads(args.merged.read_text())
    times = Times(read_in(args.pack, "time.json"))
    about = json.loads(args.about.read_text()) if args.about else {}
    facts = (
        json.loads(args.contracts.read_text()) if args.contracts else facts_of(args.tree) if args.tree else {}
    )
    compared = json.loads(args.compared.read_text()) if args.compared else {}
    records = None
    if args.verified:
        if not args.tree:
            raise SystemExit("--verified needs --tree: a record names files of the AKLR tree")
        aiter = (args.aiter_repo, args.aiter_commit) if args.aiter_repo else None
        records = verified.Records(args.verified, args.pack, args.tree, aiter)
    lists = ranked(args.pack, merged, times, facts, compared, records)
    full = report(lists, merged, times, about)
    args.out.mkdir(parents=True, exist_ok=True)
    said = {
        "schema": "aklr-ranked/2",
        "about": about,
        "low_under": LOW,
        "step_us_median": times.step_us,
        "step_from": times.step_from,
        "launch_floor_us": times.floor_us,
        "card": card_of(args.pack),
        "merged_sha256": hashlib.sha256(args.merged.read_bytes()).hexdigest(),
        "suggested": len(lists["reuse"]) + len(lists["kernel"]),
        "to_compare": len(lists["check"]),
        "said_of": said_of(merged),
        **lists,
    }
    (args.out / "ranked.json").write_text(json.dumps(said, ensure_ascii=False, indent=1) + "\n")
    (args.out / "report_full.md").write_text(full)
    (args.out / "report.md").write_text(cut(full))
    print(", ".join(f"{n} {len(lists[n])}" for n in LISTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
