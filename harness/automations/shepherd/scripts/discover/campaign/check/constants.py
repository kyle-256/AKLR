"""The small constants of the framework's function and of a contract's reference.

A floor or an epsilon changes results only at the edges, which the shapes of a sample do not show and which random
inputs seldom reach. Read statically: the float literals below 1e-3 in magnitude, and finfo's tiny and eps, that each
side reaches through the calls and module constants it uses, however deep. Each is kept with its line, what it is for,
and whether the sampled calls use it:

- used: on the path the sampled calls take.
- maybe: on a side of a branch that nothing says was taken, a default that a caller may or may not replace, or in one
  of several definitions of a name.
- unused: a default that every call which reaches it replaces, or a statement the sampled calls cannot have run. What
  they cannot have run is known where the sampled stacks name what the function called (off_path), and where a route on
  the function recorded the attributes that a condition reads (decided_by).

A constant is compared with those of its own purpose, a floor with a floor; where the source does not say the purpose,
with any of the same value. ``differ``: both sides use a constant of one purpose, and one side uses a value that the
other cannot be using. ``unread``: a value that one side uses, or may use, was not read on the other. ``unchecked``: a
side could not be read at all. ``same`` and ``none`` do not show that the two agree: compiled code is read only where
the source of the sampled kernels is given (constants_cpp.py), and then only the kernels' own bodies. Nothing is
imported or run here.
"""

import ast
import operator

SMALL = 1e-3
FINFO = ("tiny", "eps", "smallest_normal")
CLAMPS = ("clamp", "clamp_min", "clip")
MAXIMA = ("max", "maximum", "fmax")
USED, MAYBE, UNUSED = "used", "maybe", "unused"
STRENGTH = {UNUSED: 0, MAYBE: 1, USED: 2}
# the purpose of a constant whose use does not say one
ANY = "other"
COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}
# what needs no comparison of the two kernels before the work is handed out
NOTHING_OPEN = ("same", "none", "none_seen")


class Sources:
    def __init__(self, roots):
        self.roots, self.parsed = list(roots), {}

    def file_of(self, module):
        for root in self.roots:
            stem = root.joinpath(*module.split("."))
            for found in (stem.with_suffix(".py"), stem / "__init__.py"):
                if found.is_file():
                    return found
        return None

    def module(self, name):
        """(definitions, imports, tree) of a module of the roots, or None."""
        if name not in self.parsed:
            found, self.parsed[name] = self.file_of(name), None
            if found:
                try:
                    tree = ast.parse(found.read_text(errors="replace"))
                except SyntaxError:
                    return None
                package = name if found.name == "__init__.py" else name.rpartition(".")[0]
                self.parsed[name] = (definitions(tree.body), imports(tree, package), tree)
        return self.parsed[name]


def definitions(body):
    """{name: nodes} of functions, classes and assignments, also of those under an ``if``, ``try`` or ``with``."""
    found = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.setdefault(node.name, []).append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    found.setdefault(target.id, []).append(node)
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            inner = [*node.body, *getattr(node, "orelse", []), *getattr(node, "finalbody", [])]
            inner += [s for handler in getattr(node, "handlers", []) for s in handler.body]
            for name, nodes in definitions(inner).items():
                found.setdefault(name, []).extend(nodes)
    return found


def imports(tree, package):
    """{local name: (module, attribute or None)} of every import, wherever it stands."""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join([*parts, base] if base else parts)
            for alias in node.names:
                found[alias.asname or alias.name] = (base, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                head = alias.name.partition(".")[0]
                found[alias.asname or head] = (alias.name if alias.asname else head, None)
    return found


def resolved(sources, module, name, attribute):
    """([(module, definition)] that ``name``, or ``name.attribute``, names, whether the name has more than one
    meaning)."""
    defined, imported, _ = sources.module(module)
    at, wanted = module, name
    if name not in defined and name in imported:
        at, wanted = imported[name]
        if wanted is None or (attribute and sources.file_of(f"{at}.{wanted}")):
            at, wanted = (at if wanted is None else f"{at}.{wanted}"), attribute
    if not wanted or not (other := sources.module(at)):
        return [], False
    found = other[0].get(wanted, [])
    return [(at, one) for one in found], len(found) > 1 or (name in defined and name in imported)


def small(node):
    """The small constant that a node is, or None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, float) and 0 < abs(node.value) < SMALL:
        return repr(node.value)
    if isinstance(node, ast.Attribute) and node.attr in FINFO and isinstance(node.value, ast.Call):
        if ast.unparse(node.value.func).endswith("finfo"):
            return f"finfo.{node.attr}"
    return None


def called_by(call):
    """The expression a call calls; kernel[grid](...) calls the kernel."""
    return call.func.value if isinstance(call.func, ast.Subscript) else call.func


def last_name(expression):
    if isinstance(expression, ast.Attribute):
        return expression.attr
    return expression.id if isinstance(expression, ast.Name) else ""


def hint(name):
    """What a constant of this name is for, or None."""
    low = str(name or "").lower()
    if "floor" in low or low.startswith("min_") or low.endswith("_min"):
        return "floor"
    return "epsilon" if "eps" in low else None


def parents_of(top):
    return {id(child): parent for parent in ast.walk(top) for child in ast.iter_child_nodes(parent)}


def context(node, parents):
    """What the value at ``node`` is for, as the expression around it says, or None."""
    parent = parents.get(id(node))
    # these hand the value on as it is
    while (
        isinstance(parent, (ast.UnaryOp, ast.BoolOp))
        or isinstance(parent, ast.IfExp)
        and node is not parent.test
    ):
        node, parent = parent, parents.get(id(parent))
    if isinstance(parent, ast.keyword):
        called = last_name(getattr(parents.get(id(parent)), "func", None))
        return "floor" if parent.arg == "min" and called in CLAMPS else hint(parent.arg)
    if isinstance(parent, ast.Call) and node is not parent.func:
        return "floor" if last_name(parent.func) in CLAMPS + MAXIMA else None
    if isinstance(parent, (ast.BinOp, ast.AugAssign)) and isinstance(parent.op, ast.Add):
        return "epsilon"
    return "threshold" if isinstance(parent, ast.Compare) else None


def read_as(sources, module, scope, name, depth=0):
    """What a value held in ``name`` is for, as ``scope`` uses it, or as a function it hands it to does; or None."""
    parents = parents_of(scope)
    for node in ast.walk(scope):
        if not (isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)):
            continue
        if said := context(node, parents):
            return said
        holder = parents.get(id(node))
        keyword = holder.arg if isinstance(holder, ast.keyword) else None
        call = parents.get(id(holder)) if keyword else holder
        if depth == 3 or not isinstance(call, ast.Call):
            continue
        callee = called_by(call)
        if isinstance(callee, ast.Name):
            targets = resolved(sources, module, callee.id, None)[0]
        elif isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name):
            targets = resolved(sources, module, callee.value.id, callee.attr)[0]
        else:
            continue
        for at, function in targets:
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            names = [a.arg for a in [*function.args.posonlyargs, *function.args.args]]
            place = next((i for i, a in enumerate(call.args) if a is node), None)
            passed = keyword or (names[place] if place is not None and place < len(names) else None)
            if passed and (said := read_as(sources, at, function, passed, depth + 1)):
                return said
    return None


def walk(top, use, skipped, decided):
    """(node, how the sampled calls use it) of ``top`` and of what stands below it, but for the nodes whose id is in
    ``skipped``. The defaults of ``top`` itself are read apart."""
    todo = [(top, use)]
    while todo:
        node, how = todo.pop()
        if id(node) in skipped:
            continue
        yield node, how
        for field, value in ast.iter_fields(node):
            for at, child in enumerate(value if isinstance(value, list) else [value]):
                if not isinstance(child, ast.AST) or node is top and isinstance(child, ast.arguments):
                    continue
                open_ = (
                    isinstance(node, (ast.If, ast.IfExp))
                    and field in ("body", "orelse")
                    and id(node) not in decided
                    or isinstance(node, (ast.ExceptHandler, ast.match_case))
                    and field == "body"
                    or isinstance(node, ast.BoolOp)
                    and at > 0
                    # the defaults of a function inside: its callers are not followed
                    or isinstance(child, ast.arguments)
                )
                todo.append((child, MAYBE if open_ else how))


def bound_by(call, function):
    """(the parameters of ``function`` that ``call`` certainly passes, whether * or ** may pass more)."""
    names = [a.arg for a in [*function.args.posonlyargs, *function.args.args]]
    if names[:1] in (["self"], ["cls"]) and isinstance(called_by(call), ast.Attribute):
        names = names[1:]
    bound, open_ = set(), any(k.arg is None for k in call.keywords)
    for at, argument in enumerate(call.args):
        if isinstance(argument, ast.Starred):
            open_ = True
            break
        bound.update(names[at : at + 1])
    return bound | {k.arg for k in call.keywords if k.arg}, open_


def default_use(parameter, calls, use):
    """(how the default of ``parameter`` is used by the calls that reach its function, why where it is not)."""
    if not calls:
        return MAYBE, "no call of the function is read"
    left = [how for bound, open_, how in calls if parameter not in bound and not open_]
    if left:
        return min(use, max(left, key=STRENGTH.get), key=STRENGTH.get), None
    if all(parameter in bound for bound, _, _ in calls):
        return UNUSED, "every call that reaches it passes the parameter"
    return MAYBE, "a call with * or ** may pass the parameter"


def occurrence(value, module, line, purpose, use, why=None):
    where = f"{module.replace('.', '/')}.py:{line}"
    return {"value": value, "where": where, "purpose": purpose, "use": use, "why": why}


def reached(sources, starts, skipped=frozenset(), decided=frozenset()):
    """The constants of the ``(module, node, owning class or None)`` in ``starts`` and of what they call, as
    occurrences. ``skipped`` holds the ids of nodes that did not run, ``decided`` of branches whose way is known."""
    found, seen, calls, functions = [], {}, {}, {}
    todo = [(module, node, owner, USED, None) for module, node, owner in starts]
    while todo:
        module, node, owner, use, asked = todo.pop()
        key = (module, node.lineno, node.col_offset)
        # each definition once at each strength: what is read does not depend on the way it was reached
        if STRENGTH[use] <= STRENGTH[seen.get((key, asked), UNUSED)]:
            continue
        seen[key, asked] = use
        tree, parents = sources.module(module)[2], parents_of(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            held = functions.get(key, (module, node, UNUSED))[2]
            functions[key] = (module, node, max(use, held, key=STRENGTH.get))
        nodes = list(walk(node, use, skipped, decided))
        calling = {id(called_by(n)): n for n, _ in nodes if isinstance(n, ast.Call)}
        for n, how in nodes:
            if value := small(n):
                purpose = context(n, parents)
                holder = parents.get(id(n))
                if not purpose and isinstance(holder, (ast.Assign, ast.AnnAssign)):
                    targets = holder.targets if isinstance(holder, ast.Assign) else [holder.target]
                    scope = tree if holder is node else node
                    for name in [t.id for t in targets if isinstance(t, ast.Name)]:
                        purpose = purpose or read_as(sources, module, scope, name) or asked or hint(name)
                found.append(occurrence(value, module, n.lineno, purpose or ANY, how))
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                name, attribute = n.id, None
            elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                name, attribute = n.value.id, n.attr
            else:
                continue
            call, method = calling.get(id(n)), name == "self" and owner is not None and attribute
            if method:
                targets = [
                    (module, one)
                    for one in owner.body
                    if isinstance(one, ast.FunctionDef) and one.name == attribute
                ]
                unsure = False
            else:
                targets, unsure = resolved(sources, module, name, attribute)
            for at, definition in targets:
                assigned = isinstance(definition, (ast.Assign, ast.AnnAssign))
                # a function or a class is followed where it is called, a module's constant wherever it is used
                if not (call or assigned or method):
                    continue
                there = MAYBE if unsure else how
                if call and isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    reached_by = (at, definition.lineno, definition.col_offset)
                    calls.setdefault(reached_by, []).append((*bound_by(call, definition), there))
                wanted = (context(n, parents) or hint(attribute or name)) if assigned else None
                owning = definition if isinstance(definition, ast.ClassDef) else owner if method else None
                todo.append((at, definition, owning, there, wanted))
    for key, (module, function, use) in functions.items():
        arguments = function.args
        positional = [*arguments.posonlyargs, *arguments.args]
        with_default = positional[len(positional) - len(arguments.defaults) :]
        pairs = [*zip(with_default, arguments.defaults), *zip(arguments.kwonlyargs, arguments.kw_defaults)]
        for parameter, default in pairs:
            for n in ast.walk(default) if default else ():
                if value := small(n):
                    how, why = default_use(parameter.arg, calls.get(key), use)
                    purpose = context(n, parents_of(default)) or read_as(
                        sources, module, function, parameter.arg
                    )
                    purpose = purpose or hint(parameter.arg) or ANY
                    found.append(occurrence(value, module, n.lineno, purpose, how, why))
    return found


def blocks_of(statement):
    """The lists of statements inside a compound statement."""
    parts = [getattr(statement, name, []) for name in ("body", "orelse", "finalbody")]
    parts += [one.body for name in ("handlers", "cases") for one in getattr(statement, name, [])]
    return [part for part in parts if part]


def returns(block):
    """Whether a run that enters ``block`` cannot get to what stands after it in the same function but by an error."""
    if any(isinstance(n, (ast.Break, ast.Continue)) for s in block for n in ast.walk(s)):
        return False
    last = block[-1]
    if isinstance(last, ast.If):
        return bool(last.orelse) and returns(last.body) and returns(last.orelse)
    return isinstance(last, ast.Return)


def holding(statements, line):
    """The one of ``statements`` that ``line`` is in, or None."""
    return next((s for s in statements if s.lineno <= line <= s.end_lineno), None)


def leaves(statement, line):
    """Whether a run that got to ``line`` inside ``statement`` returns before it is past the statement."""
    if isinstance(statement, ast.Return):
        return True
    if isinstance(statement, ast.If):
        sides = (statement.body, statement.orelse)
    elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
        sides = (statement.body,)
    else:
        return False
    for side in sides:
        if inner := holding(side, line):
            return returns(side) or leaves(inner, line)
    return False


def off_path(function, line):
    """The statements of ``function`` that did not run in a call that got to ``line``: a side of an ``if`` that ends
    before the line and always returns, what stands after a statement in which the call returns, both outside a ``try``,
    whose handlers can go on; and, outside loops, the other side of an ``if`` that holds the line."""
    out = []

    def visit(statements, looped, tried):
        for at, statement in enumerate(statements):
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(statement, ast.If):
                for side, other in ((statement.body, statement.orelse), (statement.orelse, statement.body)):
                    if not side:
                        continue
                    if not tried and side[-1].end_lineno < line and returns(side):
                        out.extend(side)
                    elif not looped and holding(other, line):
                        out.extend(side)
                    else:
                        visit(side, looped, tried)
            else:
                for block in blocks_of(statement):
                    loop = isinstance(statement, (ast.For, ast.AsyncFor, ast.While))
                    visit(block, looped or loop, tried or bool(getattr(statement, "handlers", None)))
            if not tried and holding([statement], line) and leaves(statement, line):
                out.extend(statements[at + 1 :])
                return

    visit(function.body, False, False)
    return out


def not_run(function, called):
    """The statements of ``function`` that did not run in any sampled call, from the names of what the sampled stacks
    show it calling. None where one of the names is not called in the function, so the line it got to is not known."""
    if not called or any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await)) for n in ast.walk(function)):
        return []
    lines = []
    for name in called:
        at = [
            n.lineno
            for n in ast.walk(function)
            if isinstance(n, ast.Call) and ast.unparse(called_by(n)).rpartition(".")[2] == name
        ]
        if not at:
            return []
        lines += at
    paths = [off_path(function, line) for line in lines]
    held = set.intersection(*[{id(s) for s in path} for path in paths])
    return [s for s in paths[0] if id(s) in held]


def truth(test, recorded):
    """True or False where the recorded values decide a condition, else None."""
    if said := recorded.get(ast.unparse(test)):
        ways = {bool(value) for value in said}
        return ways.pop() if len(ways) == 1 else None
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        inner = truth(test.operand, recorded)
        return None if inner is None else not inner
    if isinstance(test, ast.BoolOp):
        parts = [truth(value, recorded) for value in test.values]
        settles = isinstance(test.op, ast.Or)  # one part that is this settles the whole
        if settles in parts:
            return settles
        return None if None in parts else not settles
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.comparators[0], ast.Constant):
        said, compare_ = recorded.get(ast.unparse(test.left)), COMPARISONS.get(type(test.ops[0]))
        if said and compare_:
            try:
                ways = {bool(compare_(value, test.comparators[0].value)) for value in said}
            except TypeError:
                return None
            return ways.pop() if len(ways) == 1 else None
    return None


def decided_by(function, recorded):
    """(what the recorded values keep every sampled call of ``function`` from, the ids of the branches they decide).
    ``recorded`` is {expression: values}; what the function itself assigns is not taken from it."""
    stored = [ast.unparse(n) for n in ast.walk(function) if isinstance(getattr(n, "ctx", None), ast.Store)]
    recorded = {k: v for k, v in recorded.items() if not any(k == s or k.startswith(f"{s}.") for s in stored)}
    gone, decided = [], set()
    for node in ast.walk(function):
        if isinstance(node, (ast.If, ast.IfExp)) and (way := truth(node.test, recorded)) is not None:
            decided.add(id(node))
            dead = node.orelse if way else node.body
            gone += dead if isinstance(node, ast.If) else [dead]
    return gone, decided


def function_holding(tree, line):
    """(the innermost function that holds ``line``, the innermost class around it or None), or (None, None)."""
    found, waiting = (None, None), [(tree, None)]
    while waiting:
        node, owner = waiting.pop()
        for child in ast.iter_child_nodes(node):
            inside = child if isinstance(child, ast.ClassDef) else owner
            waiting.append((child, inside))
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                first = min([child.lineno, *[d.lineno for d in child.decorator_list]])
                if first <= line <= child.end_lineno and (found[0] is None or child.lineno > found[0].lineno):
                    found = (child, owner)
    return found


def paired(native, reference):
    """(where the two sides differ, what one side has and the other has not, the values of each side that the other
    was not read to have)."""
    sides = {"native": native, "contract": reference}

    def held(side, purpose, uses):
        """The values that a side has for a purpose. A constant whose use does not say its purpose may be for any."""
        return {
            o["value"]
            for o in sides[side]
            if o["use"] in uses and (ANY in (purpose, o["purpose"]) or o["purpose"] == purpose)
        }

    differ, unread, only = [], [], {"native": set(), "contract": set()}
    for purpose in sorted({o["purpose"] for o in [*native, *reference] if o["use"] != UNUSED}):
        of_it = {side: [o for o in said if o["purpose"] == purpose] for side, said in sides.items()}
        own = {side: {o["value"] for o in said if o["use"] == USED} for side, said in of_it.items()}
        may = {side: {o["value"] for o in said if o["use"] != UNUSED} for side, said in of_it.items()}
        native_only = may["native"] - held("contract", purpose, (USED,))
        contract_only = may["contract"] - held("native", purpose, (USED,))
        only["native"] |= native_only
        only["contract"] |= contract_only
        apart = (own["native"] - held("contract", purpose, (USED, MAYBE))) | (
            own["contract"] - held("native", purpose, (USED, MAYBE))
        )
        if purpose != ANY and own["native"] and own["contract"] and apart:
            differ.append(
                {"purpose": purpose, "native": sorted(own["native"]), "contract": sorted(own["contract"])}
            )
        elif native_only or contract_only:
            unread.append(
                {
                    "purpose": purpose,
                    "native_only": sorted(native_only),
                    "contract_only": sorted(contract_only),
                }
            )
    return differ, unread, only


def listed(occurrences, uses, note=False):
    """{value: ["file:line", ...]} of the occurrences used in one of ``uses``, with why where ``note``."""
    found = {}
    for o in occurrences:
        if o["use"] in uses:
            where = f"{o['where']}: {o['why']}" if note else o["where"]
            found.setdefault(o["value"], set()).add(where)
    return {value: sorted(where) for value, where in sorted(found.items())}


def unread_said(said):
    """ "source not read: a, b; binary only: c" of the sampled kernels whose bodies ``said`` records as not read."""
    by = {}
    for symbol, why in sorted((said.get("unread_kernels") or {}).items()):
        name = symbol if len(symbol) <= 60 else f"{symbol[:60]}..."
        by.setdefault(why, []).append(name)
    return "; ".join(
        f"{why}: {', '.join(names[:4])}" + (f" and {len(names) - 4} more" if names[4:] else "")
        for why, names in sorted(by.items())
    )


def compare(roots, module, line, references, called=(), recorded=None, compiled=(), unread_kernels=None):
    """What the function at ``line`` of ``module`` and the reference classes ``[(module, name), ...]`` work with.
    ``roots`` are the directories the modules are read from, ``called`` the names of what the sampled stacks show the
    function calling (none where one of them is not known), ``recorded`` {expression: values} of the function's
    attributes as a route on it read them, ``compiled`` the occurrences read from the sampled kernels' source,
    ``unread_kernels`` {symbol: why} of the sampled kernels whose bodies were not read."""
    sources = Sources(roots)
    loaded = sources.module(module)
    function, owner = function_holding(loaded[2], line) if loaded else (None, None)
    if function is None:
        return {"status": "unchecked", "why": f"no function at line {line} of {module}"}
    theirs = []
    for at, name in references:
        held = sources.module(at)
        node = next((n for n in (held[0].get(name, []) if held else []) if isinstance(n, ast.ClassDef)), None)
        if node is None:
            return {"status": "unchecked", "why": f"the reference {name} is not in the sources of {at}"}
        theirs.append((at, node, node))
    if not theirs:
        return {"status": "unchecked", "why": "the contract has no reference of its own to read"}
    skipped = not_run(function, set(called))
    gone, decided = decided_by(function, recorded or {})
    skipped += [s for s in gone if s not in skipped]
    left_out = {id(s) for s in skipped}
    for node in ast.walk(function):
        if isinstance(node, ast.If):
            if any(side and all(id(s) in left_out for s in side) for side in (node.body, node.orelse)):
                decided.add(id(node))
    start = [(module, function, owner)]
    native = reached(sources, start, left_out, decided)
    taken = {(o["value"], o["where"]) for o in native}
    why = "only in statements that the sampled calls did not run"
    native += [
        o | {"use": UNUSED, "why": why}
        for o in reached(sources, start)
        if (o["value"], o["where"]) not in taken
    ]
    native += list(compiled)
    reference = reached(sources, theirs)
    differ, unread, only = paired(native, reference)
    both = {"native": native, "reference": reference}
    used = {side: listed(said, (USED, MAYBE)) for side, said in both.items()}
    status = "differ" if differ else "unread" if unread else "same" if used["native"] else "none"
    # a body that was not read may hold anything: the sides are not said to agree, and none is only none seen
    if unread_kernels:
        status = {"same": "unread", "none": "none_seen"}.get(status, status)
    return ({"unread_kernels": dict(unread_kernels)} if unread_kernels else {}) | {
        "status": status,
        **used,
        "maybe": {
            side: sorted(set(listed(said, (MAYBE,))) - set(listed(said, (USED,))))
            for side, said in both.items()
        },
        "not_used": {side: listed(said, (UNUSED,), note=True) for side, said in both.items()},
        "native_only": sorted(only["native"]),
        "contract_only": sorted(only["contract"]),
        "differ": differ,
        "unread": unread,
        "not_run": [f"{module.replace('.', '/')}.py:{s.lineno}-{s.end_lineno}" for s in skipped],
    }
