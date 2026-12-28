# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which points of a sample only lack a measurement, as one list for a job on a card.

    candidates.py --tree AKLR --out NEW_DIR [--records DIR]... [--reviewed reviewed.json=EVIDENCE]...
                  [--evidence EVIDENCE]...

A point comes from AKLR's own call records (AKLR_EXPORT=1), which give its key exactly, or from the points of a
checked question whose call site is wired. A pack's route records do not record the contract's key, so their
fallbacks for a missing point are only counted. Every status is read from --tree, not from what the sample ran.

    served   a schema of the tree serves the point
    measure  (A) a compiled kernel sits at the point and is not measured: its schema file is measured
    try      (B) no kernel sits at the point, and the kernel of a neighbouring point may serve it: the same contract,
             attributes and layout, and either
               - the same constant axes and passing near these sizes (within a factor of 2 per variable axis), or
                 one input dtype apart and passing at these sizes: all of them;
               - the same dtypes, other constant axes, no code that writes its own value of them, and passing near
                 these sizes: ranked by how far its sizes are (in doublings, all axes) less the doublings of speed it
                 was measured to give at the nearest sizes. The first --neighbours are measured; a few more are listed
                 behind them ("rank", "keep") and take the place of one that the card-less check, or the kernel's own
                 code, would not take.
             A schema file for each, with no measurement, is written below NEW_DIR/schemas
    faster   a kernel is measured at the point and is too slow
    write    none of these: a kernel has to be written
    unkeyed  what the sample holds does not give the contract's key, or a scalar its call passed

A checked question stands for every call its items hold, so each shape the sample called the contract with in the same
way is a point of its own. Scalars are those the sample's calls passed, never the contract's defaults.

A point that needs a kernel (faster, write) carries "target", what a writer of one starts from: the bounds the
contract holds its outputs to, what the sample launched there and how long it took, the bytes any kernel has to read
and write, and the kernels of the tree nearest to it, each with what keeps it from serving.

What gets measured is decided by measuring: this list only says what is worth a card.
"""

import argparse
import ast
import collections
import importlib.util
import inspect
import json
import math
import re
import sys
import textwrap
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2]
CHECK = SCRIPTS / "discover/campaign/check"
sys.path.insert(0, str(SCRIPTS))

from discover.patch import handoff
from discover.patch import target as starts

# the dispatcher's reasons that say a point is missing or lacks a kernel fast enough
MISSING = ("no_schema", "no_workload", "no_point_same_precision", "not_measured", "not_qualified")
NO_KERNEL = ("no_schema", "no_workload", "no_point_same_precision")
# questions whose call AKLR's plugin already asks about: a measured point is all it takes to serve it
WIRED = ("points_missing", "declined")
# kernels of another size measured at a point, at most
NEIGHBOURS = 3
# and listed behind them, to take the place of one that is not
SPARES = 3
# kernels named as the nearest ones to a point that needs a kernel written
CLOSEST = 3


def checker():
    """The campaign's answer checker, under a name of its own: the evidence programs have a ``check`` too."""
    if not (CHECK / "check.py").is_file():
        raise SystemExit(
            f"the tree is read as discover/campaign/check reads it, and {CHECK} is not in this checkout: "
            "https://github.com/zhenhuang12/AKLR/pull/185"
        )
    if "campaign_check" not in sys.modules:
        sys.path.insert(0, str(CHECK))
        spec = importlib.util.spec_from_file_location("campaign_check", CHECK / "check.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["campaign_check"] = module
        spec.loader.exec_module(module)
    return sys.modules["campaign_check"]


class Tree:
    """The contracts and committed schemas of a tree, read as the service reads them."""

    def __init__(self, tree):
        check = checker()
        from discover.trusted_tree import base_tree

        self.root = Path(base_tree(tree))
        self.served = check.as_served(self.root).resolve()
        sys.path[:0] = [str(self.served)]
        import aklr_bind

        from aklr.core.contract.registry import ContractRegistry

        self.formats, self.bind = check.formats, aklr_bind
        self.registry = ContractRegistry.default()
        self.lookup = aklr_bind.Tree.__new__(aklr_bind.Tree)  # its lookup of one key, not its search
        self.lookup.registry, self.lookup.schemas = self.registry, {}
        self.held, self.read = {}, {}

    def contract(self, contract_id):
        [found] = [c for c in self.registry.contracts() if c.contract_id == contract_id]
        return found

    def schemas(self, contract):
        """[(path, schema)] of the contract that have a kernel."""
        if contract.contract_id not in self.read:
            passed, _ = self.registry.read_schemas(contract.op_package)
            self.read[contract.contract_id] = [
                (self.relative(p), s)
                for p, s in passed
                if s.contract_id == contract.contract_id and s.kernel.sources
            ]
        return self.read[contract.contract_id]

    def relative(self, path):
        """The path inside the tree."""
        return str((self.served / path).resolve().relative_to(self.served))

    def status(self, contract, point):
        """What the tree's dispatch table has at the point."""
        if contract.contract_id not in self.held:
            self.held[contract.contract_id] = self.bind.Contract(contract)
        held = self.held[contract.contract_id]
        carried = self.formats([contract.contract_id, *[d for d in point.dtypes.values() if d]])
        return self.lookup.point(held, held.codec.to_fast_key(point), frozenset(carried), self.formats)


def qualified(workload):
    """Measured here, passing and fast enough to be served."""
    from aklr.core.platform.env import DEFAULT_MIN_SPEEDUP

    return workload.accuracy == "passed" and (workload.speedup or 0) >= DEFAULT_MIN_SPEEDUP


def var_axes(contract, point):
    absent = contract.absent_axes(point.attrs)
    return {n: point.axes[n] for n in contract.var_axes if n not in absent}


def apart(tree, contract, schema, point):
    """([input dtypes], [constant axes]) in which the schema's key differs from the point's, each as "name: theirs ->
    ours", or None where it is no neighbour at all."""
    rows = var_axes(contract, point)
    if list(rows) != list(schema.var_axes):
        return None
    theirs = schema.point(rows)
    if theirs.attrs != point.attrs or theirs.layout_variant_name != point.layout_variant_name:
        return None
    dtypes = [f"{n}: {theirs.dtypes[n]} -> {d}" for n, d in point.dtypes.items() if theirs.dtypes[n] != d]
    sizes = [
        f"{n}: {theirs.axes[n]} -> {v}"
        for n, v in point.axes.items()
        if n not in rows and theirs.axes[n] != v
    ]
    return dtypes, sizes


def nearest(schema, rows):
    """(how far in doublings, the workload) of the passing workload nearest these sizes of the variable axes, within a
    factor of 2 per axis and 4 in all; None where the schema has none so near."""
    near = []
    for w in (w for w in schema.workloads if qualified(w)):
        far = [abs(math.log2(v / w.axes[n])) for n, v in rows.items() if v and w.axes[n]]
        if len(far) == len(rows) and max(far, default=0) <= starts.PER_AXIS and sum(far) <= starts.IN_ALL:
            near.append((sum(far), -w.speedup, len(near), w))
    if not near:
        return None
    far, _, _, workload = min(near)
    return far, workload


def writes(kernel, value):
    """Whether the kernel's code writes the number itself, so that it is of that size only. Comments, docstrings and
    numbers inside names do not count."""
    said = re.compile(rf"(?<![\w.]){value}[uUlL]*(?![\w.])")
    for source in kernel.sources:
        try:
            tree = ast.parse(source.content)
        except (SyntaxError, ValueError):  # not Python: HIP
            code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source.content, flags=re.S)
            if said.search(code):
                return True
            continue
        texts = {
            id(n.value)
            for n in ast.walk(tree)
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or id(node) in texts:
                continue
            if type(node.value) is int and node.value == value:
                return True
            if isinstance(node.value, str) and said.search(node.value):
                return True
    return False


def neighbours(tree, contract, point, most=NEIGHBOURS):
    """[(path, schema, what differs)] of the kernels worth trying at the point, each kernel once: first those of the
    point's constant axes, the same hardware's schema with the most passing workloads first, then at most ``most`` of
    other sizes, the best ranked first."""
    rows = var_axes(contract, point)
    found, sized = [], []
    for path, schema in tree.schemas(contract):
        if (differs := apart(tree, contract, schema, point)) is None:
            continue
        dtypes, sizes = differs
        if not sizes:
            if len(dtypes) > 1:
                continue
            passing = [w for w in schema.workloads if qualified(w)]
            if dtypes and not any(all(w.axes[n] == v for n, v in rows.items()) for w in passing):
                continue
            if not dtypes and nearest(schema, rows) is None:
                continue
            found.append((path, schema, dtypes))
        elif not dtypes and (near := nearest(schema, rows)):
            theirs = schema.point(rows).axes
            pairs = [(theirs[n], v) for n, v in point.axes.items() if n not in rows and theirs[n] != v]
            if not all(a > 0 and b > 0 for a, b in pairs) or any(writes(schema.kernel, a) for a, _ in pairs):
                continue
            far, workload = near
            rank = far + sum(abs(math.log2(a / b)) for a, b in pairs) - math.log2(workload.speedup)
            sized.append((rank, path, schema, sizes))
    once = {}
    for path, schema, differs in sorted(
        found, key=lambda x: (len(x[2]), -sum(map(qualified, x[1].workloads)))
    ):
        once.setdefault(schema.kernel.content_hash, (path, schema, differs))
    others = {}
    for _, path, schema, differs in sorted(sized, key=lambda x: x[:2]):
        if schema.kernel.content_hash not in once and len(others) < most:
            others.setdefault(schema.kernel.content_hash, (path, schema, differs))
    return [*once.values(), *others.values()]


def unmeasured_at(tree, contract, point, workload):
    """([the schema files that hold the point with no measurement, in rows written for the workload's scalars], [the
    scalars the other unmeasured rows there are written for])."""
    codec = tree.held[contract.contract_id].codec
    wanted = codec.match_key(codec.to_fast_key(point))
    held, elsewhere = [], []
    for path, schema in tree.schemas(contract):
        rows = [
            w
            for w in schema.workloads
            if codec.match_key(codec.to_fast_key(schema.point(w.axes))) == wanted
            and w.speedup is None
            and w.accuracy != "failed"
        ]
        if any(dict(w.scalars) == dict(workload.scalars) for w in rows):
            held.append(path)
        else:
            elsewhere += [dict(w.scalars) for w in rows]
    return held, elsewhere


def passed_scalars(contract):
    """{operator function: {argument position or keyword: scalar}}: how the contract's Baseline hands its scalars to
    the operators it calls, read from its source."""
    from aklr.core.contract.spec import TensorSpec

    scalars = {n for n, s in contract.inputs.items() if not isinstance(s, TensorSpec)}
    try:
        source = textwrap.dedent(inspect.getsource(type(contract.baseline)))
    except (OSError, TypeError):
        return {}
    found = collections.defaultdict(dict)
    for call in ast.walk(ast.parse(source)):
        if not isinstance(call, ast.Call):
            continue
        name = getattr(call.func, "attr", getattr(call.func, "id", None))
        positional = []
        for value in call.args:
            if isinstance(value, ast.Starred):
                break  # what follows has no position of its own
            positional.append(value)
        for where, value in [*enumerate(positional), *((k.arg, k.value) for k in call.keywords)]:
            if isinstance(value, ast.Name) and value.id in scalars:
                found[name][where] = value.id
    return found


def scalar_value(spec, text):
    """A recorded scalar as the contract's dtype reads it; ValueError where the text is not one."""
    if spec.dtype.value == "bool":
        if str(text) not in ("True", "False"):
            raise ValueError(text)
        return str(text) == "True"
    try:
        number = int(str(text))
    except ValueError:
        number = float(str(text))
    return spec.normalize(number)


def recorded_scalars(contract, records):
    """{scalar: {values}} that the sample's launches were recorded to pass."""
    passed = passed_scalars(contract)
    found = collections.defaultdict(set)
    for record in records:
        where = passed.get(str(record.get("op") or "").rpartition("::")[2], {})
        for arg in record.get("args") or []:
            if arg.get("shape") or arg.get("value") is None:
                continue
            name = arg.get("param") if arg.get("param") in where.values() else where.get(arg.get("position"))
            if name is None:
                continue
            try:
                found[name].add(scalar_value(contract.inputs[name], arg["value"]))
            except ValueError:
                continue
    return dict(found)


def workload_at(contract, point, given):
    """The point's workload with the scalars the sample's calls passed. ``given``: {scalar: {values}}. A scalar they do
    not give as one value raises: no default stands in for it."""
    from aklr.core.contract.spec import TensorSpec

    present = [
        n
        for n, s in contract.inputs.items()
        if not isinstance(s, TensorSpec) and (s.present_when is None or point.attrs.get(s.present_when))
    ]
    if unknown := [
        f"{n} ({'several values' if given.get(n) else 'no value'})"
        for n in present
        if len(given.get(n, ())) != 1
    ]:
        raise ValueError(f"the sample's calls do not give the scalar {', '.join(unknown)}")
    return contract.workload_for(point, {n: next(iter(given[n])) for n in present})


def reference_of(contract, point):
    """What a kernel's outputs are held to at the point."""
    bounds = {}
    for name, spec in contract.outputs.items():
        if point.dtypes.get(name):
            bounds[name] = [
                ({"when": when} if when else {}) | bound.model_dump(mode="json")
                for when, bound in spec.error_bounds
            ]
    floor = "no metric of error against the reference above the Baseline's, both measured on the card"
    return {"error_bounds": bounds, "and": floor}


def bytes_of(contract, point, side):
    """The bytes of the tensors of one side (inputs or outputs) at the point: the least a kernel reads or writes."""
    from aklr.core.contract.semantics import DTYPE_TRAITS
    from aklr.core.contract.spec import TensorSpec

    total = 0
    for name, spec in side.items():
        if isinstance(spec, TensorSpec) and point.dtypes.get(name):
            # a 4-bit dtype is stored two values a byte, which its stored shape already counts
            bits = max(DTYPE_TRAITS[point.dtypes[name]].bits, 8)
            total += math.prod(contract.storage_shape_of(name, point)) * bits // 8
    return total


def closest(tree, contract, point, most=CLOSEST):
    """The tree's kernels of the contract nearest the point, whether or not one could be tried there, each with what
    keeps it from serving it."""
    rows = var_axes(contract, point)
    found = []
    for path, schema in tree.schemas(contract):
        if list(schema.var_axes) != list(rows):
            continue
        theirs = schema.point(rows)
        passing = [w for w in schema.workloads if qualified(w)]

        def off(workload):
            return sum(
                abs(math.log2(v / workload.axes[n])) for n, v in rows.items() if v and workload.axes[n]
            )

        beside = min(passing, key=off, default=None)
        why, other_keys = [], 0
        if theirs.attrs != point.attrs:
            why.append("other attributes")
        if theirs.layout_variant_name != point.layout_variant_name:
            why.append("another layout")
        why += [
            f"{n} is {theirs.dtypes[n]}, not {d}" for n, d in point.dtypes.items() if d != theirs.dtypes[n]
        ]
        other_keys, far = len(why), 0.0
        for name, value in point.axes.items():
            if name in rows or theirs.axes[name] == value:
                continue
            why.append(f"{name} is {theirs.axes[name]}, not {value}")
            if theirs.axes[name] > 0 and value > 0:
                far += abs(math.log2(value / theirs.axes[name]))
            if writes(schema.kernel, theirs.axes[name]):
                why.append(f"its code writes {theirs.axes[name]}")
        if not passing:
            why.append("nothing of it passed here")
        elif nearest(schema, rows) is None:
            why.append("it passed at no size within a factor of 2 per axis of these")
        said = {"from": path, "keeps_it_from_serving": why}
        if beside:
            said["measured"] = {"axes": dict(beside.axes), "speedup": beside.speedup}
        # its own sizes first, then what was measured nearest these rows, then the faster
        rank = (
            other_keys,
            far,
            off(beside) if beside else math.inf,
            -(beside.speedup if beside else 0),
            path,
        )
        found.append((rank, schema.kernel.content_hash, said))
    once = {}
    for _, content, said in sorted(found, key=lambda x: x[0]):
        once.setdefault(content, said)
    return list(once.values())[:most]


def target_of(tree, contract, point, one):
    """What a writer of a kernel for the point starts from."""
    records = one.get("records") or []
    return {
        "reference": reference_of(contract, point),
        "sample": {
            "launched": handoff.native_of(records).get("ops", []),
            "scalars": {name: sorted(values) for name, values in one["scalars"].items()},
            "time": one.get("native_time") or [],
        },
        "bytes": {
            "read": bytes_of(contract, point, contract.inputs),
            "written": bytes_of(contract, point, contract.outputs),
        },
        "nearest": closest(tree, contract, point),
    }


def time_of(item):
    """What the sample spent in the launches of an item, on the rank that spent the most: a launch and a step."""
    ranks = [r for r in ((item or {}).get("time") or {}).get("ranks") or [] if r.get("launches")]
    if not ranks:
        return None
    top = max(ranks, key=lambda r: r.get("us") or 0)
    said = {"item": str(item.get("id")), "us_per_launch": round((top.get("us") or 0) / top["launches"], 1)}
    return said | {k: top[k] for k in ("launches_per_step", "us_per_step", "share") if k in top}


def from_records(tree, directory):
    """Wanted points of AKLR's call records."""
    from aklr.core.contract.export import read_calls

    for record in read_calls(Path(directory)):
        if record.point is None or record.fallback_reason not in MISSING:
            continue
        yield {
            "point": record.point,
            "scalars": record.scalars,
            "calls": record.n_calls,
            "source": f"records {directory}",
            "covers": [],
        }


def point_of(tree, row):
    """The PointSpec of one row of a checked question, which leaves absent tensors out."""
    from aklr.core.contract.spec import PointSpec, TensorSpec

    contract = tree.contract(row["contract"])
    tensors = [
        n
        for side in (contract.inputs, contract.outputs)
        for n, s in side.items()
        if isinstance(s, TensorSpec)
    ]
    return PointSpec(
        contract_id=row["contract"],
        axes=row["axes"],
        dtypes={n: row["dtypes"].get(n) for n in tensors},
        attrs=row["attrs"],
        layout_variant_name=row["layout"],
    )


def texts(mapping):
    return {k: str(v) for k, v in mapping.items()}


def other_dtypes(records, maps, dtypes):
    """The arguments recorded in another dtype than ``dtypes`` says, under the mappings of their operator."""
    found = set()
    for op, params, _ in maps:
        for record in records:
            if record.get("op") != op:
                continue
            seen = {str(a.get("position")): a for a in record.get("args") or [] if a.get("shape")}
            for position, name in params:
                if position in seen and dtypes.get(name):
                    dtype = handoff.dtype_name(seen[position].get("dtype"))
                    if dtype != dtypes[name]:
                        found.add(f"{name} is {dtype}")
    return sorted(found)


def members_of(items, row):
    """The calls of the covered items that ask the row's contract as the listed point does: the same attributes, and
    the arguments in the same places of the same operator. Yields (axes, item, records of those launches, [arguments
    recorded in another dtype than the row's])."""
    asked = []
    for item in items:
        for entry in item.get("contracts") or []:
            for taken in entry.get("taken") or []:
                if taken.get("contract_id") != row["contract"]:
                    continue
                for point in taken.get("points") or []:
                    if texts(point.get("attrs") or {}) != texts(row["attrs"]):
                        continue
                    maps = {
                        (
                            entry.get("op"),
                            tuple(sorted((m.get("params") or {}).items())),
                            tuple(m.get("transposed") or []),
                        )
                        for m in point.get("mappings") or []
                    }
                    asked.append((item, entry, point["axes"], maps))
    ours = set().union(*(maps for _, _, axes, maps in asked if axes == row["axes"]))
    for item, entry, axes, maps in asked:
        if not (matched := maps & ours):
            continue
        launched = {(f.get("trace"), f.get("correlation")) for f in entry.get("from") or []}
        recorded = item.get("native_args") or []
        records = [r for r in recorded if (r.get("trace"), r.get("correlation")) in launched]
        yield axes, str(item.get("id")), records, other_dtypes(records, matched, row["dtypes"])


def from_reviewed(tree, reviewed, evidence, left):
    """Wanted points of checked questions: every shape the items of a question called a listed contract with. A question
    whose call site no route asks about is left to ``left``."""
    for question in json.loads(Path(reviewed).read_text())["questions"]:
        listed = [r for one in question.get("originals") or [] for r in one.get("points") or []]
        if not listed:
            continue
        label = f"{Path(reviewed).parent.name}:{question.get('id')}"
        if question.get("verdict") not in WIRED:
            if missing := [r for r in listed if r.get("status") in MISSING]:
                why = "not wired: a measurement alone serves nothing"
                left.append({"source": label, "points": len(missing), "why": why})
            continue
        covers = question.get("covers") or []
        items = list(handoff.items_of(evidence, covers))
        held = {str(one.get("id")): one for one in items}
        for row in listed:
            members = list(members_of(items, row))
            if not any(axes == row["axes"] for axes, *_ in members):
                # no item says which call asked for it: all that the question covers speak for it
                members.append((row["axes"], None, handoff.records_of(evidence, covers), []))
            for axes, item, records, others in members:
                point = point_of(tree, row | {"axes": axes})
                why = (
                    f"its call has other dtypes than the listed point: {', '.join(others)}" if others else ""
                )
                yield {
                    "point": point,
                    "scalars": recorded_scalars(tree.contract(row["contract"]), records),
                    "calls": None,
                    "source": label,
                    "covers": [item] if item else covers,
                    "records": records,
                    "unkeyed": why,
                    "native_time": [t for i in ([item] if item else held) if (t := time_of(held.get(i)))],
                }


def native_by_contract(evidence):
    """{contract name: the native operators of the hot spots whose routes call it}."""
    out = collections.defaultdict(list)
    for path in sorted(Path(evidence, "items").glob("*.json")):
        item = json.loads(path.read_text())
        if str((item.get("origin") or {}).get("kind")).startswith("aklr"):
            continue  # the route served these calls: not what the native code launches
        for name in {op for route in item.get("routes") or [] for op in route.get("ops_called") or {}}:
            out[name] += item.get("native_args") or []
    return out


def unkeyed(evidence):
    """The pack's route fallbacks for a missing point, by route and reason: their keys are not recorded."""
    attributes = json.loads(Path(evidence, "route_attributes.json").read_text())
    found = collections.Counter()
    for route in attributes["routes"]:
        for group in route["groups"]:
            asked = group["calls"].get("window", 0) + group["calls"].get("capture", 0)
            for returned in group["returned"]:
                reason = str(returned.get("reason") or "").lower()
                if asked and reason in MISSING:
                    found[(f"{route['file']}:{route['function']}", reason)] += 1
    return [
        {"route": route, "reason": reason, "argument_groups": n}
        for (route, reason), n in sorted(found.items())
    ]


def as_sets(scalars):
    """{scalar: {values}}, from that or from the values of one call."""
    return {n: set(v) if isinstance(v, (set, frozenset)) else {v} for n, v in scalars.items()}


def classify(tree, wanted, most=NEIGHBOURS):
    """(measure rows, try rows, the others) for the wanted points, each point once."""
    merged = {}
    for one in wanted:
        key = (one["point"].contract_id, one["point"].key())
        one = one | {"scalars": as_sets(one["scalars"])}
        if key not in merged:
            merged[key] = one | {"sources": [one["source"]]}
            continue
        held = merged[key]
        held["sources"] = sorted({*held["sources"], one["source"]})
        held["covers"] = sorted({*held["covers"], *one["covers"]})
        held["records"] = [*held.get("records", []), *one.get("records", [])]
        times = [*held.get("native_time", []), *one.get("native_time", [])]
        held["native_time"] = list({t["item"]: t for t in times}.values())
        held["unkeyed"] = held.get("unkeyed") or one.get("unkeyed")
        for name, values in one["scalars"].items():
            held["scalars"][name] = held["scalars"].get(name, set()) | values
    measure, tries, others = [], {}, []
    for one in merged.values():
        point = one["point"]
        contract = tree.contract(point.contract_id)
        said = {
            "contract": point.contract_id,
            "axes": point.axes,
            "dtypes": {n: d for n, d in point.dtypes.items() if d},
            "attrs": point.attrs,
            "layout": point.layout_variant_name,
            "sources": one["sources"],
            "calls": one["calls"],
        }
        try:
            if one.get("unkeyed"):
                raise ValueError(one["unkeyed"])
            contract.check_point(point)
            if not contract.domain.contains(point):
                raise ValueError("outside the contract's domain")
            found = tree.status(contract, point)
            status = found["status"]
            said["var_axes"] = list(var_axes(contract, point))
            # a served point or one that only needs another kernel is not run: its scalars decide nothing
            if status == "not_measured" or status in NO_KERNEL:
                workload = workload_at(contract, point, one["scalars"])
                said["scalars"] = dict(workload.scalars)
        except ValueError as error:
            others.append(said | {"tier": "unkeyed", "why": str(error)[:200]})
            continue
        if status == "usable":
            others.append(said | {"tier": "served", "why": f"served by {found['name']}"})
        elif status == "not_measured":
            schemas, elsewhere = unmeasured_at(tree, contract, point, workload)
            if schemas:
                measure.append(said | {"schemas": schemas, "one": one})
            else:
                why = f"the unmeasured rows there are written for other scalars: {elsewhere}"
                others.append(said | {"tier": "other_scalars", "why": why[:200]})
        elif status == "not_qualified":
            said["target"] = target_of(tree, contract, point, one)
            others.append(said | {"tier": "faster", "why": f"measured {found.get('speedup')}"})
        elif status in NO_KERNEL and (near := neighbours(tree, contract, point, most + SPARES)):
            pinned = {n: v for n, v in point.axes.items() if n not in var_axes(contract, point)}
            fixed = json.dumps([pinned, said["dtypes"], point.attrs, said["layout"]], sort_keys=True)
            rank = 0
            for path, schema, diffs in near:
                group = (point.contract_id, fixed, schema.kernel.content_hash)
                row = tries.setdefault(
                    group,
                    said | {"axes": pinned, "from": path, "differs": diffs, "kernel": schema.kernel, "rows": [],
                            "point": point, "one": one, "sources": [], "nearby": []},
                )  # fmt: skip
                if apart(tree, contract, schema, point)[1]:  # of another size: in the order they were ranked
                    row["rank"], row["keep"] = min(rank, row.get("rank", rank)), most
                    rank += 1
                row["rows"].append(workload)
                row["sources"] = sorted({*row["sources"], *one["sources"]})
                if beside := nearest(schema, var_axes(contract, point)):
                    row["nearby"].append({"axes": dict(beside[1].axes), "speedup": beside[1].speedup})
        elif status in NO_KERNEL:
            said["target"] = target_of(tree, contract, point, one)
            others.append(said | {"tier": "write", "why": f"{status}, and no neighbouring kernel"})
        else:
            others.append(said | {"tier": status, "why": "neither a measurement nor a new point"})
    return measure, list(tries.values()), others


def write_schema(tree, out, row):
    """The candidate's schema file below ``out``, with the neighbour's kernel and no measurement; its path."""
    from aklr.core.contract import locate

    contract = tree.contract(row["contract"])
    schema = contract.narrow(row["point"], workloads=row["rows"], kernel=row["kernel"])
    op = locate.op_dir(contract.op_package).resolve().relative_to(tree.served)
    path = out / "schemas" / op / schema.relative_path()
    if errors := contract.schema_errors(path, schema):
        raise ValueError("; ".join(errors)[:300])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.schema_text(), encoding="utf-8")
    return str(path.relative_to(out / "schemas"))


def native_of(row, evidence_of):
    """What the sample launched for the point, for the check that the contract's Baseline runs the same."""
    one = row.pop("one")
    if one.get("records"):
        records = one["records"]
    else:
        name = row["contract"].split("@")[0]
        records = [r for by_name in evidence_of for r in by_name.get(name, [])]
    return handoff.native_of(records)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tree", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--records", action="append", default=[])
    parser.add_argument("--reviewed", action="append", default=[], metavar="reviewed.json=EVIDENCE")
    parser.add_argument("--evidence", action="append", default=[])
    parser.add_argument(
        "--neighbours", type=int, default=NEIGHBOURS, help="kernels of another size tried at a point, at most"
    )
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True)
    from discover.trusted_tree import declare

    declare(args.tree)  # the tree named to this program is the one it may import
    tree = Tree(args.tree)

    wanted, not_wired = [], []
    for directory in args.records:
        wanted += from_records(tree, directory)
    for said in args.reviewed:
        reviewed, _, evidence = said.partition("=")
        wanted += from_reviewed(tree, reviewed, evidence, not_wired)
    measure, tries, others = classify(tree, wanted, args.neighbours)
    evidence = [*args.evidence, *(s.partition("=")[2] for s in args.reviewed if "=" in s)]
    natives = [native_by_contract(e) for e in evidence]
    for row in measure:
        row["native"] = native_of(row, natives)
    for row in tries:
        row["native"] = native_of(row, natives)
        try:
            row["schema"] = write_schema(tree, out, row)
        except ValueError as error:
            row["refused"] = str(error)[:300]
        row["rows"] = [dict(w.axes) | dict(w.scalars) for w in row["rows"]]
        del row["point"], row["kernel"]
    # a sample's phases hold the same record of the routes
    routes = list({(r["route"], r["reason"]): r for e in args.evidence for r in unkeyed(e)}.values())
    listed = {
        "measure": measure,
        "try": tries,
        "others": others,
        "not_wired": not_wired,
        "unkeyed_routes": routes,
    }
    (out / "measure.json").write_text(json.dumps(listed, indent=1) + "\n")
    counts = collections.Counter(r["tier"] for r in others)
    counts.update({"measure": len(measure), "try": sum("refused" not in r for r in tries)})
    print(json.dumps({**counts, "not_wired": len(not_wired), "unkeyed_routes": len(routes)}))


if __name__ == "__main__":
    main()
