"""Turn a reviewed question list into one target for a patch-writing agent and one case for the check, per question.

    python3 handoff.py --reviewed reviewed.json --pack EVIDENCE --capture CAPTURE --tree AKLR --out DIR
                       [--phase NAME] [--arch ARCH] [--verified records.json]

A question is handed over when its verdict is "route_missing" or "declined", its review says it stands, and neither
the plugin rule nor a person's comparison of the two sides closes it. Every question of the run is listed in
DIR/index.json, handed over or with why not, and so is every item of the pack that no question covers. A question on
another hold is handed over with its holds: a patch for it may wire the call, and is still not ready to serve.

How a call is taken over follows section 2 of harness/skills/add-aklr-plugin/SKILL.md, read off the sampled stacks
that pass the call site. Where every one of them runs one and the same AITER function, no route is written: a route
does not replace it, AITER asks AKLR itself or has to be given an interface, and the row says which. Where some run an
AITER function and some what the engine or torch computes itself, the target says to route only the latter. A stack
that goes into AITER without showing which function runs, or an operator of AITER's with no frame of it, is not the
engine's own computation: the outlet is "native_unclear" and nothing is written. So it is where the sampled AITER's
sources do not show whether its interface is put on the function.

Where the sampled AITER puts no interface on the function, AKLR's provider holds that function under a selector and an
engine plugin of the tree already routes for an AITER without an interface (``aiter_*.py``), the outlet is "precedent":
no patch is written, and whether to write such a route is a person's call. That the route's conditions can be made the
selector's is for that person to confirm.

A "declined" question is one a route on the stack hands back on purpose. Its target carries the condition's line, what
is written beside it and the commit that wrote it, for the writer to say why it hands back before changing it.
"""

import argparse
import ast
import gzip
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover.patch.baseline_check import ROUTED  # noqa: E402
from discover.patch.built_call import turned  # noqa: E402

HERE = Path(__file__).resolve().parent
TAKES = ("route_missing", "declined")
# holds that say the takeover itself breaks the plugin rule
RULE_BROKEN = ("replaces_aiter", "other_version")
# holds that leave open whether the two sides' numbers agree, which a comparison without a card does not settle
PRECISION_HOLDS = ("constants", "numeric_difference", "other_arithmetic", "less_exact")
# AITER's frames that only pass a call on: its plugin interface and the wrapper of its built kernels
AITER_PASSES = ("aiter/plugin/", "aiter/jit/core.py")
# of a commit's message, what a target takes
HISTORY_LIMIT = 2000
# only SGLang's plugin can be run without a card
ENGINES = ("sglang",)
# torch's names, as the profiler writes a tensor's dtype
DTYPES = {
    "float": "float32",
    "half": "float16",
    "double": "float64",
    "int": "int32",
    "long": "int64",
    "short": "int16",
    "char": "int8",
    "signedchar": "int8",
    "unsignedchar": "uint8",
}


def traces_of(pack, capture):
    """The traces the pack was built from, all of them below the sample's directory."""
    index = json.loads(Path(pack, "index.json").read_text())
    root = Path(capture).resolve()
    out = []
    for trace in index["inputs"]["traces"]:
        path = Path(trace["path"]).resolve()
        if not path.is_relative_to(root):
            path = root / path.name
        if path.is_file():
            out.append(path)
    if not out:
        raise SystemExit(f"none of the pack's traces is below {capture}")
    return sorted(out)


def head_of(trace):
    opener = gzip.open if trace.suffix == ".gz" else open
    with opener(trace, "rt", errors="replace") as said:
        return said.read(20000)


def card_of(traces):
    """(the card's name as schemas write it, its compute units or None), as the capture's traces say them."""
    hardware = units = None
    for trace in traces:
        head = head_of(trace)
        if not hardware and (found := re.search(r'"deviceProperties".*?"name":\s*"([^"]+)"', head, re.S)):
            hardware = re.sub(r"^AMD(?: INSTINCT)?\s+", "", " ".join(found.group(1).upper().split()))
        if not units and (found := re.search(r'"numSms":\s*(\d+)', head)):
            units = int(found.group(1))
    if not hardware:
        raise SystemExit("the capture names no device")
    return hardware, units


def arch_of(tree, hardware):
    """The architecture the tree's own schemas pair with this card."""
    found = set()
    for schema in Path(tree, "aklr").rglob("impls/**/*.json"):
        for target in (json.loads(schema.read_text()).get("kernel") or {}).get("targets") or []:
            if str(target.get("hardware", "")).upper() == hardware and target.get("arch"):
                found.add(target["arch"])
    if len(found) != 1:
        raise SystemExit(
            f"the tree's schemas do not give one arch for {hardware}: {sorted(found)}; pass --arch"
        )
    return found.pop()


def items_of(pack, covers):
    for hotspot in covers:
        item = Path(pack, "items", f"{Path(str(hotspot)).name}.json")
        if item.is_file():
            yield json.loads(item.read_text())


def stack_of(pack, covers):
    """The first sampled stack of the first item the question covers, innermost frame first."""
    for item in items_of(pack, covers[:1]):
        stacks = item.get("stacks") or []
        if stacks:
            return [
                {k: f.get(k) for k in ("rel", "line", "function")}
                for f in stacks[0]["frames"]
                if f.get("rel")
            ]
    return []


def dtype_name(said):
    name = str(said).split("::")[-1].lower().replace(" ", "")
    return DTYPES.get(name, name)


def records_of(pack, covers):
    """What the profiler recorded of the arguments of the launches the question covers."""
    return [record for item in items_of(pack, covers) for record in item.get("native_args") or []]


def seen_in(records, arg):
    """The recorded tensor that is this argument, as it is or with its last two dimensions turned; None if none."""
    if not arg.get("shape"):
        return None
    for transposed in (False, True):
        for record in records:
            for seen in record.get("args") or []:
                if not seen.get("shape"):
                    continue
                shape = turned(seen["shape"]) if transposed else seen["shape"]
                if list(shape) == list(arg["shape"]) and dtype_name(seen.get("dtype")) == str(
                    arg.get("dtype")
                ):
                    stride = seen.get("stride")
                    return {
                        "op": record.get("op"),
                        "position": seen.get("position"),
                        "transposed": transposed,
                        "shape": list(shape),
                        "dtype": dtype_name(seen.get("dtype")),
                        "stride": turned(stride) if transposed else stride,
                    }
    return None


def around_of(records):
    """The operators around each launch the records are of, innermost first. A level whose arguments another launch
    recorded first is not among them."""
    launches = {}
    for record in records:
        if record.get("level") is not None:
            key = (record.get("trace"), record.get("correlation"))
            launches.setdefault(key, {})[record["level"]] = str(record.get("op") or "")
    return [[levels[level] for level in sorted(levels)] for levels in launches.values()]


def native_of(records, stacks=None):
    """The operators that launched the sampled kernels (the innermost of each launch's chain). A launch the profiler
    recorded only shapes for names none. Where AITER routes an operator around a launch, "routed" names it and "within"
    what launched inside it (baseline_check.ROUTED).

    A card's profiler also names what a composite operator runs inside it (masked_fill's copy_), which a check on
    fake tensors does not see. Where a launch has torch operators around its innermost one, "chains" lists, for each
    kind of launch, the operator of "ops" followed by those around it. ``stacks``: the evidence's launch stacks, whose
    "ops" name them all; without them they are put together from the records."""
    launches, routed = {}, {}
    for record in records:
        key = (record.get("trace"), record.get("correlation"))
        ops = launches.setdefault(key, set())
        op = str(record.get("op") or "")
        if record.get("level") == 0 and op.partition("::")[0] not in ("", "kernel_shapes", "launcher_shapes"):
            ops.add(op)
        if op.startswith(ROUTED):
            routed.setdefault(op, set()).add(key)
    found = {
        "ops": sorted(set().union(*launches.values()) if launches else []),
        "launches_without_an_operator": sum(not ops for ops in launches.values()),
    }
    if routed:
        within = {
            name: sorted({op for key in keys for op in launches[key] if not op.startswith(ROUTED)})
            for name, keys in routed.items()
        }
        found |= {"routed": sorted(routed), "within": {name: ops for name, ops in within.items() if ops}}
    around = around_of(records) if stacks is None else [stack.get("ops") or [] for stack in stacks]
    chains = {
        (chain[0], *(op for op in chain[1:] if op.startswith("aten::")))
        for chain in around
        if chain and chain[0] in found["ops"]
    }
    if any(len(chain) > 1 for chain in chains):
        found["chains"] = sorted(map(list, chains))
    return found


def witnesses_of(records, native):
    """``records`` in the order an argument is looked up in: an operator that a check on fake tensors can see it at
    comes before one that only a card runs inside another."""
    inner = {chain[0] for chain in native.get("chains") or [] if len(chain) > 1}
    return sorted(records, key=lambda record: record.get("op") in inner)


def aiter_of(manifest, sources):
    """The AITER the sample was served on: the commit and version its record names, else what the version file of
    the sources it carries says (an abbreviated commit); None where neither does."""
    said = manifest.get("aiter") if isinstance(manifest.get("aiter"), dict) else {}
    if said.get("commit"):
        return {"commit": str(said["commit"]), "version": said.get("version"), "from": "manifest"}
    path = Path(sources, "aiter", "_version.py") if sources else None
    if not (path and path.is_file()):
        return None
    text = path.read_text(errors="replace")
    if not (version := re.search(r"^__version__\s*=\s*(?:version\s*=\s*)?['\"]([^'\"]+)['\"]", text, re.M)):
        return None
    commit = re.search(r"\+g([0-9a-f]{7,40})", version[1])
    return {"commit": commit[1] if commit else None, "version": version[1], "from": "version_file"}


# how open a status of the checker's constants is; one it does not have here counts as not read
OPENNESS = {"none": 0, "none_seen": 1, "same": 2, "unchecked": 3, "differ": 4}


def constants_of(question):
    """The small constants the checker read for the question's entries, the values of all of them on each side with
    where they stand, under the most open status; None where it read them for none."""
    said = [o["constants"] for o in question.get("originals") or [] if isinstance(o.get("constants"), dict)]
    if not said:
        return None
    worst = max((c.get("status") for c in said), key=lambda status: OPENNESS.get(status, 3))
    sides = {}
    for side in ("native", "reference"):
        found = {}
        for entry in said:
            for value, at_ in (entry.get(side) or {}).items():
                found.setdefault(value, set()).update(at_)
        sides[side] = {value: sorted(at_) for value, at_ in sorted(found.items())}
    unread = {symbol: why for entry in said for symbol, why in (entry.get("unread_kernels") or {}).items()}
    return {"status": worst} | sides | ({"unread_kernels": unread} if unread else {})


def sides_of(pack, covers, site):
    """({AITER function the engine called: the covered items that run it}, the items that also run what is not
    AITER's, whether AITER's interface is seen on an AITER call, the (file, function) of every AITER frame there that
    does more than pass a call on, the items that run something of AITER's that cannot be named), over the sampled
    stacks that pass the call site."""
    name = str(site["function"]).rsplit(".", 1)[-1]
    aiter, own, routed, inside, unseen = {}, set(), False, set(), set()
    for item in items_of(pack, covers):
        stacks = item.get("stacks") or []
        here = [
            s
            for s in stacks
            if any(
                f.get("rel") == site["file"] and str(f.get("function")).rsplit(".", 1)[-1] == name
                for f in s["frames"]
            )
        ]
        ops = [str(r.get("op")) for r in item.get("native_args") or []]
        routed |= any(op.startswith(ROUTED) for op in ops)
        named = [
            op for op in ops if op.partition("::")[0] not in ("", "kernel_shapes", "launcher_shapes", "None")
        ]
        of_aiter = bool(named) and all(op.startswith("aiter") for op in named)
        shown, bare = False, False
        for stack in here or stacks:
            theirs = [f for f in stack["frames"] if str(f.get("rel")).startswith("aiter/")]
            routed |= any(f["rel"].startswith("aiter/plugin/") for f in theirs)
            # frames are inner first: the last that does more than pass the call on is what the engine called
            called = [f for f in theirs if not f["rel"].startswith(AITER_PASSES)]
            inside |= {(f["rel"], str(f["function"])) for f in called}
            if called:
                aiter.setdefault(f"{called[-1]['rel']}:{called[-1]['function']}", set()).add(item.get("id"))
                shown = True
            elif theirs:
                unseen.add(item.get("id"))
            else:
                bare = True
        # a stack without a frame of AITER's is the engine's own work unless the operator it ran is AITER's
        if bare and not of_aiter:
            own.add(item.get("id"))
        elif of_aiter and not shown:
            unseen.add(item.get("id"))
    return aiter, own, routed, inside, unseen


def marked_for_routing(root, rel, function):
    """True where AITER's plugin interface (the module aiter.plugin, a package or one file) is put on ``function`` of
    the file ``rel`` below ``root``, as a decorator or as a call; False where nothing of the file does; None where that
    cannot be told."""
    try:
        tree = ast.parse(Path(root, rel).read_text(errors="replace"))
    except (OSError, SyntaxError):
        return None
    package = rel.split("/")[:-1]

    def of_the_module(dotted):
        return dotted == "aiter.plugin" or dotted.startswith("aiter.plugin.")

    bound = set()  # what the file calls the interface by
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".") if node.module else []
            if node.level:
                module = package[: len(package) - node.level + 1] + module
            bound |= {a.asname or a.name for a in node.names if of_the_module(".".join([*module, a.name]))}
        elif isinstance(node, ast.Import):
            bound |= {a.asname or a.name for a in node.names if of_the_module(a.name)}

    def put_on(node):
        """Whether ``node``, put on the function, is the interface; None where it may be a form of it not known here."""
        parts = []
        while isinstance(node, (ast.Call, ast.Attribute)):
            if isinstance(node, ast.Attribute):
                parts.insert(0, node.attr)
            node = node.func if isinstance(node, ast.Call) else node.value
        dotted = ".".join([node.id, *parts]) if isinstance(node, ast.Name) else ".".join(parts)
        if any(dotted == one or dotted.startswith(one + ".") for one in bound):
            return True
        return None if re.search("route|plugin", dotted, re.IGNORECASE) else False

    name = function.rsplit(".", 1)[-1]
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    defined = [node for node in ast.walk(tree) if isinstance(node, kinds) and node.name == name]
    if not defined:
        return None
    said = {put_on(decorator) for node in defined for decorator in node.decorator_list}
    said |= {
        put_on(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and any(getattr(a, "id", None) == name for a in node.args)
    }
    return True if True in said else None if None in said else False


def interface_on(sources, inside):
    """Whether the sampled AITER at ``sources`` puts its interface on a function of ``inside``; None where that cannot
    be told."""
    if not sources or not inside:
        return None
    said = {marked_for_routing(sources, rel, function) for rel, function in inside}
    return True if True in said else None if None in said else False


def imports_of(path):
    """{(module, name)} of the ``from module import name`` statements of a file, wherever they stand."""
    return {
        (node.module, alias.name)
        for node in ast.walk(ast.parse(path.read_text(errors="replace")))
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }


def precedent(tree, engine, inside):
    """(the engine plugin's modules that route for an AITER without an interface, the providers that hold a function
    of ``inside`` under a selector) where the tree has both, else None."""
    # an op's provider, not the provider package's own switches
    op_of_a_provider = "aklr.plugins.aiter.provider."
    routes = [
        path.relative_to(tree).as_posix()
        for path in sorted(Path(tree, "aklr/plugins", engine).glob("aiter_*.py"))
        if any(str(module).startswith(op_of_a_provider) for module, _ in imports_of(path))
    ]
    wanted = {(rel.removesuffix(".py").replace("/", "."), f.rsplit(".", 1)[-1]) for rel, f in inside}
    holds = [
        folder.relative_to(tree).as_posix()
        for folder in sorted(Path(tree, "aklr/plugins/aiter/provider").glob("*"))
        if (folder / "selector.py").is_file() and any(imports_of(f) & wanted for f in folder.glob("*.py"))
    ]
    return (routes, holds) if routes and holds else None


def no_route_for(aiter, own, unseen, interface, found=None):
    """(where the takeover goes, why no route is written for it), or None where a route may be written. ``interface``:
    whether AITER has its interface on the one function, None where that cannot be told."""
    if unseen:
        return "native_unclear", (
            f"{', '.join(sorted(unseen))} run something of AITER's that the sampled stacks do not name: whether a route "
            "would replace it cannot be told (add-aklr-plugin SKILL.md section 2)"
        )
    if own or len(aiter) != 1:
        return None
    [function] = aiter
    why = (
        f"the native side is one AITER function, {function}, and the takeover fuses nothing more: a route does "
        "not replace it (add-aklr-plugin SKILL.md section 2); "
    )
    if interface:
        return "aiter_provider", why + "it goes to an op in AKLR's aiter provider, which AITER asks"
    if interface is None:
        return "native_unclear", why + "whether the sampled AITER has its interface on it cannot be told"
    if found:
        routes, holds = found
        return "precedent", why + (
            f"the sampled AITER puts no interface on it, {', '.join(holds)} holds it under a selector, and the tree "
            f"already routes for an AITER without an interface in {', '.join(routes)}: whether to write such a route "
            "is a person's call"
        )
    return "aiter_interface", why + (
        "no interface of AITER is on it: AITER has to open one, or an op in AKLR's aiter provider takes it once "
        "the installed AITER routes it"
    )


def outlet_of(pack, covers, site, tree, engine, sources):
    """(None where a route may be written, else (outlet, why); {AITER function: items}; the engine's own items)."""
    aiter, own, routed, inside, unseen = sides_of(pack, covers, site)
    interface = True if routed else interface_on(sources, inside)
    found = precedent(tree, engine, inside) if interface is False else None
    return no_route_for(aiter, own, unseen, interface, found), aiter, own


def introduced_by(tree, file, line):
    """(what the commit that last wrote ``line`` says, None), or (None, why its history cannot be read)."""
    git = ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-C", str(tree)]
    # a partial clone would fetch what it lacks, into a repository this program only reads
    env = os.environ | {"GIT_NO_LAZY_FETCH": "1"}

    def said(*command):
        done = subprocess.run([*git, *command], capture_output=True, text=True, errors="replace", env=env)
        if done.returncode:
            raise OSError((done.stderr.strip().splitlines() or ["git failed"])[-1])
        return done.stdout

    try:
        blamed = said("blame", "--porcelain", "-L", f"{line},{line}", "HEAD", "--", file).splitlines()
        if "boundary" in blamed and said("rev-parse", "--is-shallow-repository").strip() == "true":
            return None, "the checkout is shallow and the line is older than its history"
        message = said("log", "-1", "--format=%h %ad %s%n%n%b", "--date=short", blamed[0].split()[0])
    except OSError as error:
        return None, str(error)
    kept = [one for one in message.splitlines() if not re.match(r"[A-Za-z-]+-by:", one)]
    return "\n".join(kept).strip()[:HISTORY_LIMIT], None


def beside_condition(text, line):
    """The docstring of the function holding ``line`` and the comments above the function, inside it up to the line
    and on the line."""
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    around = [
        n for n in ast.walk(ast.parse(text)) if isinstance(n, functions) and n.lineno <= line <= n.end_lineno
    ]
    holder = max(around, key=lambda n: n.lineno, default=None)
    lines = text.splitlines()
    start = min([holder.lineno, *[d.lineno for d in holder.decorator_list]]) if holder else line
    while start > 1 and lines[start - 2].strip().startswith("#"):
        start -= 1
    said = [ast.get_docstring(holder)] if holder else []
    said += [one.strip() for one in lines[start - 1 : line - 1] if one.strip().startswith("#")]
    if "#" in lines[line - 1]:
        said.append(lines[line - 1][lines[line - 1].index("#") :])
    return "\n".join(one for one in said if one)


def declining(answer, tree):
    """The condition by which a route on the stack hands the sampled call back, with what explains it. Raises
    ValueError where the answer's line is not in the tree or it names no sampled value the condition rests on."""
    said = answer.get("declines") or {}
    file, line, source = str(said.get("file")), said.get("line"), str(said.get("source") or "").strip()
    root = Path(tree).resolve()
    path = (root / file).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"the tree has no {file}, which the answer says declines")
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    if not (type(line) is int and 0 < line <= len(lines) and source and source in lines[line - 1]):
        raise ValueError(f"line {line} of {file} does not read as the answer quotes it")
    values = said.get("values")
    if not (isinstance(values, dict) and values):
        raise ValueError("the answer names no sampled value that its condition rests on")
    commit, unread = introduced_by(root, file, line)
    return {
        "route": answer["takeover"].get("route"),
        "file": file,
        "line": line,
        "source": source,
        "values": values,
        "beside": beside_condition(text, line),
        "commit": commit,
        "no_history": unread,
    }


def declined_findings(declined):
    """The condition as the writer's target says it."""
    history = declined["commit"] or f"(it cannot be read here: {declined['no_history']})"
    return "\n".join(
        [
            f"The route on the stack hands this call back on purpose, at {declined['file']}:{declined['line']}: "
            f"`{declined['source']}`, true here with {json.dumps(declined['values'])}.",
            f"Written beside it:\n{declined['beside'] or '(nothing)'}",
            f"The commit that wrote the line:\n{history}",
            "Open the condition only for the values named above: every other value is still handed back. The "
            "condition is not removed.",
        ]
    )


def reserved_on_accuracy(dispatch):
    """Whether a reservation of the analysis or of its review is about accuracy."""
    settle = dispatch.get("settle_first") or []
    kinds = [*(dispatch.get("kinds") or []), *(one.get(k) for one in settle for k in ("kind", "review_kind"))]
    return "accuracy" in kinds


def left_to_the_comparison(question):
    """What the diagnosis says the two sides' numbers differ in, where that is all it holds the question on and a
    kernel that serves the call exists: comparing both sides with one reference on the same inputs in service, where
    the new one may be no further off than the engine's, is the answer to it. Empty otherwise."""
    dispatch = question.get("dispatch") or {}
    if question.get("after_wiring") != "ready" or dispatch.get("holds") != ["numeric_difference"]:
        return []
    if reserved_on_accuracy(dispatch):
        return []
    said = [str(one.get("numeric_difference") or "") for one in question["originals"]]
    return list(dict.fromkeys(filter(None, said)))


def precision_held(question):
    """What the diagnosis left open about the two sides' numbers, or None."""
    dispatch = question.get("dispatch") or {}
    settle = dispatch.get("settle_first") or []
    if not reserved_on_accuracy(dispatch) and not set(dispatch.get("holds") or []) & set(PRECISION_HOLDS):
        return None
    said = dispatch.get("said") or [one.get("said") for one in settle]
    said = [said] if isinstance(said, str) else said
    return " ".join(str(one) for one in said if one) or "the diagnosis holds it on the two sides' precision"


def target_of(identifier, question, answer, stack, manifest, declined=None, aiter=()):
    """The kernel campaign's plugin target: the hotspot as the diagnosis read it."""
    site, takeover = answer["call_site"], answer["takeover"]
    args = answer.get("args") or []
    hotspot = {
        "id": identifier,
        "metric": "share of GPU kernel time",
        "where": ", ".join(question.get("covers") or []),
        "why": answer.get("why"),
        "call_site": f"{site['file']}:{site['line']} {site['function']}",
        "evidence": "; ".join(f"{e.get('file')}: {e.get('says')}" for e in answer.get("evidence") or []),
        "shapes": "; ".join(f"{a['name']} {a.get('shape')}" for a in args),
        "dtypes": "; ".join(f"{a['name']} {a.get('dtype')}" for a in args),
        "share": question["share"],
        "stack": [f"{f['rel']}:{f['line']} {f['function']}" for f in stack],
    }
    findings = "\n".join(
        [
            f"Interface that should serve the call: {takeover.get('contract')}.",
            f"Parameters: {json.dumps(takeover.get('params'))}.",
            f"Change proposed by the diagnosis: {takeover.get('change')}",
            f"Route: {takeover.get('route')}",
            f"After wiring: {question.get('after_wiring')} (needs_points: no measured kernel covers these shapes "
            "yet; that is expected and not part of this target).",
            *([declined_findings(declined)] if declined else []),
            *(
                [
                    f"Part of what is sampled here runs in AITER's own function ({', '.join(sorted(aiter))}): a route "
                    "does not replace it (SKILL.md section 2). Route only what the engine or torch computes itself."
                ]
                if aiter
                else []
            ),
        ]
    )
    return {
        "id": identifier,
        "workload": manifest.get("workload"),
        "concurrency": manifest.get("requests_in_flight"),
        "hotspot": hotspot,
        "findings": findings,
        "language": "flydsl",
    } | ({"declined": True} if declined else {})


def server_of(tree, manifest):
    """How the sample's server was started: the command of the measured launch as ``manifest`` records it, else that of
    the tree's recipe for the workload where it holds exactly one. "env" is the recipe's: a card takes the sampled
    environment from the manifest itself. None where neither gives a command."""
    key, hardware, engine = (str(manifest.get("workload")).split("/") + ["", "", ""])[:3]
    found = sorted(
        Path(tree, "benchmarks/e2e_perf/recipes").glob(f"*/{hardware}/{engine}/serving.{key}.json")
    )
    recipe = found[0] if len(found) == 1 else None
    launch = (json.loads(recipe.read_text()).get("launch") or {}) if recipe else {}
    sampled = ((manifest.get("launch") or {}).get("baseline") or {}).get("command")
    if not (command := sampled or launch.get("command")):
        return None
    return {
        "recipe": recipe.relative_to(tree).as_posix() if recipe else None,
        "command": command,
        "env": launch.get("env") or {},
        "command_of": "sample" if sampled else "recipe",
    }


def read_by_hand(path, pack, tree):
    """The person's comparison records as the ranking reads them; None where none were given."""
    if not path:
        return None
    sys.path.insert(0, str(HERE.parent / "campaign/rank"))
    import verified

    return verified.Records(path, pack, tree)


def closed(question, records):
    """Why this question is not handed over, or None."""
    if question.get("verdict") not in TAKES:
        why = f"the diagnosis says {question.get('verdict')}: no plugin change follows from that here"
        refused = question.get("rejected_because")
        return why + (f"; the evidence check refused the answer: {str(refused)[:300]}" if refused else "")
    review = question.get("review") or {}
    if review.get("stands") is not True:
        return "the review does not say it stands"
    dispatch = question.get("dispatch") or {}
    if broken := [h for h in dispatch.get("holds") or [] if h in RULE_BROKEN]:
        return f"the plugin rule: {', '.join(broken)}"
    for part in question["originals"]:
        record = records and records.of(part)["record"]
        if record and record["verdict"] == "differ":
            return f"a person read both sources and they differ: {record['difference']}"
    return None


def handed_over(question):
    """The entry of the question that names both where the call is and what should take it."""
    return next((a for a in question["originals"] if a.get("call_site") and a.get("takeover")), None)


def uncovered(pack, reviewed):
    """The items of the pack that no question covers and that the run does not list apart."""
    index = json.loads(Path(pack, "index.json").read_text())
    covered = {i for question in reviewed["questions"] for i in question.get("covers") or []}
    covered |= {one.get("id") for one in reviewed.get("aklr_direct") or []}
    return [item["id"] for item in index.get("items") or [] if item["id"] not in covered]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("reviewed", "pack", "capture", "tree", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--phase", default="all", help="the phase of the pack, which starts the ids")
    parser.add_argument("--arch", help="where the tree's schemas do not give one for the card")
    parser.add_argument(
        "--verified", help="what a person read in both sources (rank/verified.py), for this program only"
    )
    args = parser.parse_args(argv)

    reviewed = json.loads(Path(args.reviewed).read_text())
    questions = reviewed["questions"]
    manifest = json.loads(Path(args.capture, "manifest.json").read_text())
    engine = (str(manifest.get("workload")).split("/") + ["", "", ""])[2]
    hardware, units = card_of(traces_of(args.pack, args.capture))
    inputs = json.loads(Path(args.pack, "index.json").read_text()).get("inputs") or {}
    sources = ((inputs.get("sources") or {}).get("aiter") or {}).get("root")
    device = {"arch": args.arch or arch_of(args.tree, hardware), "hardware": hardware}
    records = read_by_hand(args.verified, args.pack, args.tree)
    server = server_of(args.tree, manifest)
    out = Path(args.out)
    out.mkdir(parents=True)
    index = []
    for place, question in enumerate(questions, 1):
        number = str(question.get("id") or place).lstrip("Qq")
        identifier = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{args.phase}-q{number}")
        row = {
            "id": identifier,
            "question": question.get("id"),
            "verdict": question.get("verdict"),
            "share": question.get("share"),
            "after_wiring": question.get("after_wiring"),
            "holds": (question.get("dispatch") or {}).get("holds") or [],
        }
        why = closed(question, records)
        answer = None if why else handed_over(question)
        if not why and engine not in ENGINES:
            why = f"a call of {engine or 'an unnamed engine'} cannot be checked without a card here"
        if not why and answer is None:
            why = "no entry of it gives both a call site and a takeover"
        declined = None
        if not why and question["verdict"] == "declined":
            try:
                declined = declining(answer, args.tree)
            except (ValueError, SyntaxError) as error:
                why = f"the condition that declines cannot be handed over: {error}"
        covers = question["covers"]
        elsewhere, aiter, own = (
            outlet_of(args.pack, covers, answer["call_site"], args.tree, engine, sources)
            if not why
            else (None, {}, set())
        )
        if not why and declined is None and elsewhere:
            outlet, why = elsewhere
            row |= {"outlet": outlet, "contract": answer["takeover"].get("contract")}
        if why:
            index.append(row | {"handed_over": False, "why": why})
            continue
        stack = stack_of(args.pack, covers)
        folder = out / identifier
        folder.mkdir()
        target = target_of(identifier, question, answer, stack, manifest, declined, aiter if own else ())
        recorded = records_of(args.pack, covers)
        native = native_of(recorded, [s for i in items_of(args.pack, covers) for s in i.get("stacks") or []])
        witnesses = witnesses_of(recorded, native)
        given = [a | {"seen": seen_in(witnesses, a)} for a in answer.get("args") or []]
        case = {
            "engine": engine,
            "device": device,
            "compute_units": units,
            "native": native,
            "call_site": answer["call_site"],
            "args": given,
            "takeover": answer["takeover"],
            "stack": stack,
            "server": server,
        }
        if declined:
            case["declined"] = {k: declined[k] for k in ("route", "file", "line", "source", "values")}
        if differs := left_to_the_comparison(question):
            case["numeric_difference"] = differs
        elif held := precision_held(question):
            case["held"] = held
        if aiter_said := aiter_of(manifest, sources):
            case["aiter"] = aiter_said
        if read := constants_of(question):
            case["constants"] = read
            # a kernel that has a source to read was not read: the comparison on a card goes where a constant acts
            if any(why != "binary only" for why in read.get("unread_kernels", {}).values()):
                case["card_inputs"] = (
                    "rows near zero and all zero among the inputs, their errors reported apart"
                )
        for name, data in (("target.json", target), ("case.json", case)):
            (folder / name).write_text(json.dumps(data, indent=1) + "\n")
        index.append(
            row
            | {
                "handed_over": True,
                "call_site": target["hotspot"]["call_site"],
                "contract": answer["takeover"].get("contract"),
                "arguments_not_in_the_record": [a["name"] for a in given if a.get("shape") and not a["seen"]],
                "native_ops": native["ops"],
                "stack_frames": len(stack),
            }
        )
    if missed := uncovered(args.pack, reviewed):
        row = {"id": f"{args.phase}-uncovered", "handed_over": False, "items": missed}
        index.append(row | {"why": f"no question of the diagnosis covers: {', '.join(missed)}"})
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    for row in index:
        print(row["id"], "->", "handed over" if row["handed_over"] else row["why"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
