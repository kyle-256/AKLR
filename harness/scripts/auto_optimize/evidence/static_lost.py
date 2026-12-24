"""Rows the control tree serves and the candidate tree does not, read from the two trees without a card.

    python3 -I static_lost.py --arm NAME --control TREE --candidate TREE --versions versions.json --out OUT.json
        [--control-measured DIR] [--candidate-measured DIR] [--control-env K=V ...] [--candidate-env K=V ...]
        [--arch gfx950] [--hardware "AMD Instinct MI355X"] [--replaces FUNCTION ...]

--replaces (repeatable) names a hooked function whose lost route the candidate replaces on purpose by another one:
it is not put in static_lost but listed under `replaced_routes`. A name that matches no lost route ends the run.

versions.json says what the image has: {"sglang": "1.0.0", "vllm": null, "torch": "2.11.0+rocm10.0.0",
"triton": "3.8.0", "flydsl": "0.4.2", "aiter": "0.1.29"}. null: not installed. A name left out: unknown (a kernel that
requires it is taken as loaded, and listed under `unjudged` where the two trees differ in it). --*-env takes the
arm's AKLR_* settings (AKLR_DISABLE, AKLR_MIN_SPEEDUP); the caller's own AKLR_* variables are not read.

Each tree is read by its own AKLR in its own process: its contracts, its schema reader (with the measured
directory), its target and requirement filters and its DispatchTable, which is where the qualification rule is. No
kernel is built. A point's state is what a call with that point's key would be told.

OUT: {static_lost, replaced_routes, static_gained, routes, unjudged, inputs}. `static_lost` is what the judge takes as
evidence.static_lost: {arm, op, rows, reason, ...}, op and rows written by rows.route_key. A route the image's
framework version no longer admits is one entry too: op "route|<framework>|<target>", rows "*", reason
"route_not_hooked". `static_gained` is the other direction, for reading only: its reason is the control tree's answer.
`points` are the call points under an (op, rows) that are lost, `still_served_points` those of the same (op, rows)
that are not, `because` what the candidate's schemas say of a lost point.
Exit 2 and no output when a tree's schemas do not load: its server would not start.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RESULT = "\n--static-lost-result--\n"


# ---------------------------------------------------------------- one tree, in its own process


class Unresolved(Exception):
    pass


class Source:
    """A module's text, enough to evaluate the arguments of its route declarations."""

    cache: dict = {}

    def __init__(self, tree: Path, path: Path):
        self.tree, self.path = tree, path
        self.module = ".".join(path.relative_to(tree).with_suffix("").parts).removesuffix(".__init__")
        self.ast = ast.parse(path.read_text())
        self.names = {}
        for node in self.ast.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                self.names[node.targets[0].id] = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
                self.names[node.target.id] = node.value
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.level == 0
                and node.module.startswith("aklr")
            ):
                for alias in node.names:
                    self.names[alias.asname or alias.name] = (node.module, alias.name)

    @classmethod
    def of(cls, tree: Path, module: str) -> "Source":
        path = tree.joinpath(*module.split("."))
        path = path.with_suffix(".py") if path.with_suffix(".py").is_file() else path / "__init__.py"
        if path not in cls.cache:
            if not path.is_file():
                raise Unresolved(module)
            cls.cache[path] = cls(tree, path)
        return cls.cache[path]

    def value(self, node, bound=None, depth=0):
        bound = bound or {}
        if depth > 20:
            raise Unresolved("recursion")
        again = lambda n: self.value(n, bound, depth + 1)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.Tuple, ast.List)):
            out = []
            for item in node.elts:
                if isinstance(item, ast.Starred):
                    out += again(item.value)
                else:
                    out.append(again(item))
            return tuple(out)
        if isinstance(node, ast.Name):
            if node.id in bound:
                return bound[node.id]
            entry = self.names.get(node.id)
            if entry is None:
                raise Unresolved(node.id)
            if isinstance(entry, tuple):
                other = Source.of(self.tree, entry[0])
                return other.value(ast.Name(id=entry[1]), None, depth + 1)
            return again(entry)
        if isinstance(node, ast.JoinedStr):  # f"{_MODULE}.forward"
            parts = []
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    if part.conversion != -1 or part.format_spec is not None:
                        raise Unresolved(ast.dump(node)[:80])
                    parts.append(str(again(part.value)))
                else:
                    parts.append(part.value)
            return "".join(parts)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return again(node.left) + again(node.right)
        if isinstance(node, ast.Subscript):
            index = node.slice
            if isinstance(index, ast.Slice):
                return again(node.value)[
                    slice(*(None if p is None else again(p) for p in (index.lower, index.upper, index.step)))
                ]
            return again(node.value)[again(index)]
        raise Unresolved(ast.dump(node)[:80])


ROUTE_DECORATORS = {"sglang_route": "sglang", "vllm_route": "vllm"}


def called_name(node) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    f = node.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def declaration(source: Source, call: ast.Call, bound=None) -> list[dict]:
    """The routes one `sglang_route(...)` / `vllm_route(...)` call declares, one a hooked function."""
    framework = ROUTE_DECORATORS[called_name(call)]
    keywords = {k.arg: k.value for k in call.keywords}
    args = [source.value(a, bound) for a in call.args]
    versions = source.value(keywords["versions"], bound)
    versions = (versions,) if isinstance(versions, str) else tuple(versions)
    group = source.value(keywords["group"], bound) if "group" in keywords else None
    if framework == "sglang":
        return [
            {"framework": framework, "target": args[0], "caller": None, "versions": versions, "group": None}
        ]
    return [
        {"framework": framework, "target": callee, "caller": args[0], "versions": versions, "group": group}
        for callee in args[1:]
    ]


def route_declarations(tree: Path) -> tuple[list[dict], list[str]]:
    """Every route the plugins declare, read from their text (importing them needs the frameworks), and what could
    not be read. A function that declares a route from its own parameters (a decorator factory) is followed to its
    uses; such a route is `conditional`: the factory may leave it undeclared at run time."""
    routes, unread, factories, sources = [], [], {}, []
    for path in sorted((tree / "aklr" / "plugins").rglob("*.py")):
        if path.name == "hook.py" and path.parent.name in ("sglang", "vllm"):
            continue
        source = Source.of(
            tree, ".".join(path.relative_to(tree).with_suffix("").parts).removesuffix(".__init__")
        )
        sources.append(source)
        decorators = set()
        for node in ast.walk(source.ast):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                if called_name(dec) in ROUTE_DECORATORS:
                    decorators.add(dec)
                    try:
                        for d in declaration(source, dec):
                            routes.append(d | {"route": f"{source.module}.{node.name}", "conditional": False})
                    except Unresolved as e:
                        decorators.add(dec)
                        unread.append(f"{source.module}:{dec.lineno}: {e}")
        for outer in source.ast.body:
            if not isinstance(outer, ast.FunctionDef):
                continue
            params = [a.arg for a in outer.args.args]
            for node in ast.walk(outer):
                if called_name(node) in ROUTE_DECORATORS and node not in decorators:
                    factories.setdefault(outer.name, (source, params, []))[2].append(node)
                    decorators.add(node)
        for node in ast.walk(source.ast):
            if called_name(node) in ROUTE_DECORATORS and node not in decorators:
                unread.append(f"{source.module}:{node.lineno}: a declaration outside a decorator or factory")
    for name, (home, params, calls) in factories.items():
        for source in sources:
            for node in ast.walk(source.ast):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for dec in node.decorator_list:
                    if called_name(dec) != name:
                        continue
                    try:
                        bound = dict(zip(params, (source.value(a) for a in dec.args)))
                        seen = set()
                        for call in calls:  # one declaration may be written on two paths of the factory
                            for d in declaration(home, call, bound):
                                key = (d["target"], d["caller"], d["versions"])
                                if key not in seen:
                                    seen.add(key)
                                    routes.append(
                                        d | {"route": f"{source.module}.{node.name}", "conditional": True}
                                    )
                    except Unresolved as e:
                        unread.append(f"{source.module}:{dec.lineno}: {e}")
    return routes, unread


def admitted_routes(routes: list[dict], versions: dict) -> None:
    """Sets each route's `hooked`: True/False on the image's framework version, None where it is not given."""
    for framework in ("sglang", "vllm"):
        mine = [r for r in routes if r["framework"] == framework]
        if not versions.get(framework):
            for r in mine:
                r["hooked"] = False if framework in versions else None
            continue
        hook = importlib.import_module(f"aklr.plugins.{framework}.hook")
        hook.version = lambda name: versions[name]  # the image's, not this machine's
        if framework == "sglang":
            installed = hook.sglang_version()
            for r in mine:
                r["hooked"] = hook.sglang_version_matches(installed, r["versions"])
        else:
            installed = hook.vllm_version()
            blocked = {r["group"] for r in mine if r["group"] is not None and installed not in r["versions"]}
            for r in mine:
                r["hooked"] = installed in r["versions"] and r["group"] not in blocked


def child(request: dict) -> dict:
    tree = Path(request["tree"]).resolve()
    for name in [n for n in os.environ if n.startswith("AKLR_")]:
        del os.environ[name]
    os.environ.update(request["env"])
    sys.path.insert(0, str(tree))
    import aklr

    if Path(aklr.__file__).resolve().parents[1] != tree:
        raise SystemExit(f"aklr was imported from {aklr.__file__}, not from {tree}")
    import torch

    from aklr.core.contract import locate
    from aklr.core.contract.fastkey import FastKeyCodec
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.contract.spec import PointSpec, axes_text
    from aklr.core.platform import env, toolchain
    from aklr.core.platform.device import DeviceTarget
    from aklr.core.runtime.dispatch._dispatcher import DispatchTable, FallbackReason

    versions = request["versions"]
    toolchain.toolchain_version = lambda name: versions.get(name)  # the image's, not this machine's

    # as DispatcherRegistry.init reads them, without the device and the kernel builds
    measured, min_speedup = env.AKLR_MEASURED_DIR, env.AKLR_MIN_SPEEDUP
    registry = ContractRegistry.default()
    contracts = {c.contract_id: c for c in registry.contracts()}
    off = set(contracts) if env.all_disabled() else set(env.disabled_contracts()) & set(contracts)
    live = {i: c for i, c in contracts.items() if i not in off}
    schemas, errors = [], []
    for package in sorted({c.op_package for c in live.values()}):
        passed, bad = registry.read_schemas(
            package, skipped_contract_ids=frozenset(off), measured_dir=measured
        )
        schemas += [(p, s) for p, s in passed if s.kernel.sources]
        errors += bad
    if errors:
        return {"load_errors": errors}

    ignored = []
    if measured is not None:
        expected = set()
        for package in locate.op_packages():
            op_dir = locate.op_dir(package)
            expected |= {
                measured.joinpath(*package.split("."), p.relative_to(op_dir))
                for p in locate.committed_schema_paths(op_dir)
            }
        ignored = sorted(str(p) for p in measured.rglob("*.json") if p not in expected)

    def label(path: Path) -> str:
        base = measured if measured is not None and path.is_relative_to(measured) else tree
        return ("measured:" if base == measured else "") + str(path.relative_to(base))

    target = DeviceTarget.from_names(request["arch"], request["hardware"])
    if not target.is_complete:
        raise SystemExit(f"unknown device {request['arch']} / {request['hardware']}")
    loaded, skipped, unknown_of = {i: [] for i in live}, {i: [] for i in live}, {}
    for path, schema in schemas:
        requires = dict(schema.kernel.requires or {})
        if not DeviceTarget.matches_target(target, schema.kernel.targets):
            why = "another target"
        else:
            why = toolchain.unmet_requirement({k: v for k, v in requires.items() if k in versions})
        if why:
            skipped[schema.contract_id].append((label(path), schema, why))
            continue
        unknown_of[label(path)] = sorted(f"{k}{v}" for k, v in requires.items() if k not in versions)
        loaded[schema.contract_id].append((schema, label(path), schema.workloads))
    tables = {
        i: DispatchTable.from_schemas(contracts[i], torch.device("cpu"), loaded[i], min_speedup=min_speedup)
        for i in live
        if loaded[i]
    }
    codecs = {i: FastKeyCodec.from_contract(c) for i, c in contracts.items()}

    def state(contract_id, point):
        """(what a call at `point` is told, the schema file serving it, its match key)."""
        if contract_id not in contracts:
            return "no_contract", None, None
        codec = codecs[contract_id]
        match = codec.match_key(codec.to_fast_key(point))
        if contract_id in off:
            return FallbackReason.DISABLED.value, None, match
        table = tables.get(contract_id)
        if table is None:
            return FallbackReason.NO_SCHEMA.value, None, match
        if not table.runnables:  # the dispatcher is closed with one reason for every call
            return table.closed_reason.value, None, match
        if match in table.runnables:
            return "served", table.runnables[match], match
        return (table.fallback_reasons.get(match) or FallbackReason.NO_WORKLOAD).value, None, match

    def rows_of_key(contract_id, match):
        """Why the key is not served: what the tree's schemas say of it."""
        codec, out = codecs[contract_id], []
        for schema, name, workloads in loaded.get(contract_id, []):
            for w in workloads:
                if codec.match_key(codec.to_fast_key(schema.point(w.axes))) == match:
                    out.append(f"{name}: accuracy={w.accuracy} speedup={w.speedup}")
        for name, schema, why in skipped.get(contract_id, []):
            for w in schema.workloads:
                if codec.match_key(codec.to_fast_key(schema.point(w.axes))) == match:
                    out.append(f"{name}: not loaded ({why}) speedup={w.speedup}")
        return out[:4]

    served = {}
    for contract_id, table in tables.items():
        contract, codec = contracts[contract_id], codecs[contract_id]
        for schema, _, workloads in loaded[contract_id]:
            for w in workloads:
                key = codec.to_fast_key(schema.point(w.axes))
                kernel = table.runnables.get(codec.match_key(key))
                if kernel is None:
                    continue
                point = codec.to_point(key)  # as the wiring log names a call
                served.setdefault(
                    point.key(),
                    {
                        "contract": contract_id,
                        "point": point.model_dump(mode="json"),
                        "scenario": contract.name_at(point),
                        "text": axes_text(point.axes),
                        "any_size": [a for a in contract.domain.axes if contract.axes[a].any_size],
                        "unknown": unknown_of[kernel],
                    },
                )

    answers = []
    for query in request["queries"]:
        contract_id, data, note = query["contract"], dict(query["point"]), None
        if contract_id not in contracts:
            same = [i for i in contracts if i.split("@")[0] == contract_id.split("@")[0]]
            if len(same) == 1:
                contract_id = data["contract_id"] = same[0]
                note = f"the contract is {same[0]} in this tree"
        try:
            got, kernel, match = state(contract_id, PointSpec(**data))
        except (ValueError, KeyError) as e:  # the point is outside this tree's contract
            got, kernel, match, note = "out_of_contract", None, None, f"{type(e).__name__}: {str(e)[:200]}"
        answer = {"state": got, "note": note, "unknown": unknown_of.get(kernel, [])}
        if got != "served" and match is not None:
            answer["because"] = rows_of_key(contract_id, match)
        answers.append(answer)

    routes, unread = route_declarations(tree)
    admitted_routes(routes, versions)
    files = {
        str(p.relative_to(tree)): hashlib.sha1(p.read_bytes()).hexdigest()
        for p in sorted((tree / "aklr").rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".json", ".pyc")
    }
    return {
        "served": list(served.values()),
        "answers": answers,
        "routes": routes,
        "unread_routes": unread,
        "files": files,
        "ignored_measured": ignored,
        "n_schemas": len(schemas),
        "n_loaded": sum(map(len, loaded.values())),
    }


# ---------------------------------------------------------------- the comparison


def run_child(request: dict) -> dict:
    done = subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--child"],
        input=json.dumps(request),
        capture_output=True,
        text=True,
    )
    if done.returncode or RESULT not in done.stdout:
        sys.stderr.write(done.stdout[-2000:] + done.stderr[-6000:])
        raise SystemExit(f"reading {request['tree']} failed (rc {done.returncode})")
    out = json.loads(done.stdout.rsplit(RESULT, 1)[1])
    if out.get("load_errors"):
        sys.stderr.write("\n".join(out["load_errors"][:20]) + "\n")
        raise SystemExit(
            f"{request['tree']}: {len(out['load_errors'])} schema load errors, its server would not start"
        )
    return out


def lost_entries(route_key, rows_axes, points: list[dict], answers: list[dict]) -> list[dict]:
    """`points` served by one tree and the other tree's `answers` -> one entry an (op, rows, reason) not served."""
    out, kept = {}, {}
    for point, answer in zip(points, answers, strict=True):
        op, rows = route_key(point["contract"], point["scenario"], point["text"])
        if answer["state"] == "served":
            kept[op, rows] = kept.get((op, rows), 0) + 1
            continue
        entry = out.setdefault(
            (op, rows, answer["state"]),
            {"op": op, "rows": rows, "reason": answer["state"], "points": [], "because": [], "notes": []},
        )
        entry["points"].append(point["text"])
        entry["because"] += [b for b in answer.get("because", []) if b not in entry["because"]]
        if answer["note"] and answer["note"] not in entry["notes"]:
            entry["notes"].append(answer["note"])
        axes = [part.split("=")[0] for part in point["text"].split(",") if "=" in part]
        axis = next((a for a in rows_axes if a in axes), axes[0] if axes else None)
        if axis in point["any_size"]:
            entry["every_row_count"] = (
                True  # the rows axis is not in the key: every size falls back with this one
            )
    for (op, rows, _), entry in out.items():
        entry["still_served_points"] = kept.get((op, rows), 0)
    return [out[k] for k in sorted(out, key=str)]


def compare_routes(control: list[dict], candidate: list[dict]) -> dict:
    def index(routes):
        out = {}
        for r in routes:
            out.setdefault((r["framework"], r["target"]), []).append(r)
        return out

    a, b = index(control), index(candidate)
    out = {"lost": [], "gained": [], "dropped_beside_another": [], "versions_changed": [], "unjudged": []}
    for key in sorted(set(a) | set(b)):
        old, new = a.get(key, []), b.get(key, [])
        entry = {
            "framework": key[0],
            "target": key[1],
            "control": [{"route": r["route"], "versions": list(r["versions"])} for r in old],
            "candidate": [{"route": r["route"], "versions": list(r["versions"])} for r in new],
        }
        changed = sorted(map(str, (r["versions"] for r in old))) != sorted(
            map(str, (r["versions"] for r in new))
        )
        states = [r["hooked"] for r in old + new]
        if None in states:
            if changed:
                out["unjudged"].append(entry)
            continue
        was, now = sum(r["hooked"] for r in old), sum(r["hooked"] for r in new)
        if was and not now:
            out["lost"].append(entry)
        elif now and not was:
            out["gained"].append(entry)
        elif now < was:
            out["dropped_beside_another"].append(entry)
        if changed:
            out["versions_changed"].append(entry | {"hooked_on_image": [bool(was), bool(now)]})
    return out


def main() -> None:
    if sys.argv[1:] == ["--child"]:
        result = child(json.loads(sys.stdin.read()))
        sys.stdout.write(RESULT + json.dumps(result))
        return
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--arm", required=True, help="the candidate arm's name in plan.arms")
    for side in ("control", "candidate"):
        parser.add_argument(f"--{side}", required=True, type=Path)
        parser.add_argument(f"--{side}-measured", type=Path)
        parser.add_argument(f"--{side}-env", action="append", default=[], metavar="K=V")
    parser.add_argument("--versions", required=True, type=Path)
    parser.add_argument("--arch", default="gfx950")
    parser.add_argument("--hardware", default="AMD Instinct MI355X")
    parser.add_argument("--replaces", action="append", default=[], metavar="FUNCTION")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    sys.path.append(str(Path(__file__).resolve().parent))
    from rows import ROWS_AXES, route_key

    versions = json.loads(args.versions.read_text())
    requests = {}
    for side in ("control", "candidate"):
        env = dict(item.split("=", 1) for item in getattr(args, f"{side}_env"))
        measured = getattr(args, f"{side}_measured")
        if measured is not None:
            if not measured.is_dir():
                raise SystemExit(f"{measured} is not a directory")
            env["AKLR_MEASURED_DIR"] = str(measured.resolve())
        requests[side] = {
            "tree": str(getattr(args, side).resolve()),
            "env": env,
            "versions": versions,
            "arch": args.arch,
            "hardware": args.hardware,
            "queries": [],
        }

    control = run_child(requests["control"])
    candidate = run_child(requests["candidate"] | {"queries": control["served"]})
    back = run_child(requests["control"] | {"queries": candidate["served"]})

    lost = [
        {"arm": args.arm} | e
        for e in lost_entries(route_key, ROWS_AXES, control["served"], candidate["answers"])
    ]
    gained = lost_entries(route_key, ROWS_AXES, candidate["served"], back["answers"])
    routes = compare_routes(control["routes"], candidate["routes"])
    unmatched = sorted(set(args.replaces) - {r["target"] for r in routes["lost"]})
    if unmatched:
        raise SystemExit(f"--replaces {unmatched}: no route of these is lost")
    replaced = [r for r in routes["lost"] if r["target"] in args.replaces]
    for r in routes["lost"]:
        if r["target"] in args.replaces:
            continue
        lost.append(
            {
                "arm": args.arm,
                "op": f"route|{r['framework']}|{r['target']}",
                "rows": "*",
                "reason": "route_not_hooked",
                "control": r["control"],
                "candidate": r["candidate"],
            }
        )

    unjudged = []
    changed = sorted(
        f
        for f in set(control["files"]) | set(candidate["files"])
        if control["files"].get(f) != candidate["files"].get(f)
    )
    if changed:
        unjudged.append(
            {
                "what": "source files differ: what a route or a kernel does at run time (its own fallbacks, its speed "
                "against the schema's measurement) is not seen here",
                "files": changed,
            }
        )
    needs = {}
    for point, answer in zip(control["served"], candidate["answers"], strict=True):
        new = sorted(set(answer["unknown"]) - set(point["unknown"]))
        if answer["state"] == "served" and new:
            needs.setdefault((point["contract"], tuple(new)), []).append(point["text"])
    for (contract, new), points in sorted(needs.items()):
        unjudged.append(
            {
                "what": "the candidate's kernel requires a version versions.json does not give",
                "contract": contract,
                "requires": list(new),
                "points": len(points),
            }
        )
    for side, data in (("control", control), ("candidate", candidate)):
        if data["unread_routes"]:
            unjudged.append(
                {
                    "what": f"route declarations of the {side} tree that could not be read",
                    "at": data["unread_routes"],
                }
            )
        if data["ignored_measured"]:
            unjudged.append(
                {
                    "what": f"files of the {side} measured directory that match no committed schema path: AKLR does not read them",
                    "files": data["ignored_measured"],
                }
            )
    conditional = sorted({r["target"] for r in control["routes"] + candidate["routes"] if r["conditional"]})
    if conditional:
        unjudged.append(
            {
                "what": "routes declared only if the framework's source matches at start",
                "targets": conditional,
            }
        )
    if routes["unjudged"]:
        unjudged.append(
            {
                "what": "version policies that changed for a framework versions.json does not give",
                "routes": routes["unjudged"],
            }
        )

    inputs = {
        side: {
            "tree": requests[side]["tree"],
            "env": requests[side]["env"],
            "schemas": data["n_schemas"],
            "schemas_loaded": data["n_loaded"],
            "points_served": len(data["served"]),
            "routes": len(data["routes"]),
            "routes_hooked": {
                f: sum(1 for r in data["routes"] if r["framework"] == f and r["hooked"])
                for f in ("sglang", "vllm")
            },
        }
        for side, data in (("control", control), ("candidate", candidate))
    }
    out = {
        "static_lost": lost,
        "replaced_routes": replaced,
        "static_gained": gained,
        "routes": {k: v for k, v in routes.items() if k != "unjudged"},
        "unjudged": unjudged,
        "inputs": inputs | {"versions": versions, "arch": args.arch, "hardware": args.hardware},
    }
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(
        f"{len(lost)} lost, {len(gained)} gained, {len(routes['lost'])} routes lost ({len(replaced)} replaced on purpose), "
        f"{len(unjudged)} unjudged -> {args.out}"
    )


if __name__ == "__main__":
    main()
