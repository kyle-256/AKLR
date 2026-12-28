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
             attributes and layout, and either one input dtype or one constant axis apart and passing at these
             sizes, or the same key and passing at sizes within a factor of 2 per axis. A schema file for it, with
             no measurement, is written below NEW_DIR/schemas
    faster   a kernel is measured at the point and is too slow
    write    none of these: a kernel has to be written
    unkeyed  what the sample holds does not give the contract's key

What gets measured is decided by measuring: this list only says what is worth a card.
"""

import argparse
import collections
import importlib.util
import json
import math
import sys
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
    """What makes the schema's key differ from the point's, or None where it is no neighbour at all."""
    rows = var_axes(contract, point)
    if list(rows) != list(schema.var_axes):
        return None
    theirs = schema.point(rows)
    if theirs.attrs != point.attrs or theirs.layout_variant_name != point.layout_variant_name:
        return None
    diffs = [f"{n}: {theirs.dtypes[n]} -> {d}" for n, d in point.dtypes.items() if theirs.dtypes[n] != d]
    diffs += [
        f"{n}: {theirs.axes[n]} -> {v}"
        for n, v in point.axes.items()
        if n not in rows and theirs.axes[n] != v
    ]
    return diffs


def covers(contract, schema, diffs, rows):
    """Whether what the schema has passing speaks for these sizes of the variable axes."""
    passing = [w for w in schema.workloads if qualified(w)]
    if diffs:
        return any(all(w.axes[n] == v for n, v in rows.items()) for w in passing)
    for w in passing:
        far = [abs(math.log2(v / w.axes[n])) for n, v in rows.items() if v and w.axes[n]]
        if len(far) == len(rows) and max(far, default=0) <= starts.PER_AXIS and sum(far) <= starts.IN_ALL:
            return True
    return False


def neighbours(tree, contract, point):
    """[(path, schema, what differs)] of the kernels worth trying at the point, each kernel once, the same
    hardware's schema with the most passing workloads first."""
    found = []
    for path, schema in tree.schemas(contract):
        diffs = apart(tree, contract, schema, point)
        if diffs is None or len(diffs) > 1 or not covers(contract, schema, diffs, var_axes(contract, point)):
            continue
        found.append((path, schema, diffs))
    once = {}
    for path, schema, diffs in sorted(found, key=lambda x: (len(x[2]), -sum(map(qualified, x[1].workloads)))):
        once.setdefault(schema.kernel.content_hash, (path, schema, diffs))
    return list(once.values())


def unmeasured_at(tree, contract, point):
    """The schema files that hold the point with no measurement."""
    codec = tree.held[contract.contract_id].codec
    wanted = codec.match_key(codec.to_fast_key(point))
    out = []
    for path, schema in tree.schemas(contract):
        for w in schema.workloads:
            here = codec.match_key(codec.to_fast_key(schema.point(w.axes)))
            if here == wanted and w.speedup is None and w.accuracy != "failed":
                out.append(path)
                break
    return out


def workload_at(contract, point, given):
    """The point's workload with the scalars the call gave, the contract's defaults for the others."""
    from aklr.core.contract.spec import TensorSpec

    present = {
        n
        for n, s in contract.inputs.items()
        if not isinstance(s, TensorSpec) and (s.present_when is None or point.attrs.get(s.present_when))
    }
    return contract.workload_for(point, {k: v for k, v in given.items() if k in present})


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


def from_reviewed(tree, reviewed, evidence, left):
    """Wanted points of checked questions. A question whose call site no route asks about is left to ``left``."""
    for question in json.loads(Path(reviewed).read_text())["questions"]:
        answers = question.get("originals") or []
        rows = [r for one in answers for r in one.get("points") or [] if r.get("status") in MISSING]
        if not rows:
            continue
        label = f"{Path(reviewed).parent.name}:{question.get('id')}"
        if question.get("verdict") not in WIRED:
            left.append(
                {"source": label, "points": len(rows), "why": "not wired: a measurement alone serves nothing"}
            )
            continue
        given = {}
        for one in answers:
            for name, value in ((one.get("takeover") or {}).get("params") or {}).items():
                if isinstance(value, dict) and type(value.get("value")) in (int, float, bool):
                    given[name] = value["value"]
        for row in rows:
            yield {
                "point": point_of(tree, row),
                "scalars": given,
                "calls": None,
                "source": label,
                "covers": question.get("covers") or [],
                "evidence": evidence,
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


def classify(tree, wanted):
    """(measure rows, try rows, the others) for the wanted points, each point once."""
    merged = {}
    for one in wanted:
        key = (one["point"].contract_id, one["point"].key())
        if key not in merged:
            merged[key] = one | {"sources": [one["source"]]}
        else:
            merged[key]["sources"] = sorted({*merged[key]["sources"], one["source"]})
            merged[key]["covers"] = merged[key]["covers"] or one["covers"]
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
            contract.check_point(point)
            if not contract.domain.contains(point):
                raise ValueError("outside the contract's domain")
            found = tree.status(contract, point)
            workload = workload_at(contract, point, one["scalars"])
            said["var_axes"] = list(var_axes(contract, point))
        except ValueError as error:
            others.append(said | {"tier": "unkeyed", "why": str(error)[:200]})
            continue
        status = found["status"]
        if status == "usable":
            others.append(said | {"tier": "served", "why": f"served by {found['name']}"})
        elif status == "not_measured":
            measure.append(said | {"schemas": unmeasured_at(tree, contract, point), "one": one})
        elif status == "not_qualified":
            others.append(said | {"tier": "faster", "why": f"measured {found.get('speedup')}"})
        elif status in NO_KERNEL and (near := neighbours(tree, contract, point)):
            pinned = {n: v for n, v in point.axes.items() if n not in var_axes(contract, point)}
            fixed = json.dumps([pinned, said["dtypes"], point.attrs, said["layout"]], sort_keys=True)
            for path, schema, diffs in near:
                group = (point.contract_id, fixed, schema.kernel.content_hash)
                row = tries.setdefault(
                    group,
                    said | {"axes": pinned, "from": path, "differs": diffs, "kernel": schema.kernel, "rows": [],
                            "point": point, "one": one, "sources": []},
                )  # fmt: skip
                row["rows"].append(workload)
                row["sources"] = sorted({*row["sources"], *one["sources"]})
        elif status in NO_KERNEL:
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
    if one["covers"] and one.get("evidence"):
        records = handoff.records_of(one["evidence"], one["covers"])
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
    measure, tries, others = classify(tree, wanted)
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
