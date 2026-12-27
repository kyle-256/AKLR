"""The small constants of the framework's function and of a contract's reference.

A floor or an epsilon changes results only at the edges, which the shapes of a sample do not show and which random
inputs seldom reach. Read statically: the float literals below 1e-3 in magnitude, and finfo's tiny and eps, that each
side reaches through the calls and module constants it uses, however deep.

Of the framework's function, the statements that cannot have run in the sampled calls are left out. They are known only
where the sampled stacks name what the function called: see off_path. A route has to hand the other calls back.

``differ``: each side has one the other does not. ``unchecked``: one side could not be read. ``same`` and ``none`` do
not show that the two agree: what runs in compiled code is not read. Nothing is imported or run here.
"""

import ast

SMALL = 1e-3
FINFO = ("tiny", "eps", "smallest_normal")
# what needs no comparison of the two kernels before the work is handed out
NOTHING_OPEN = ("same", "none")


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


def walk(node, skipped):
    """``node`` and everything below it, but for the nodes whose id is in ``skipped``."""
    todo = [node]
    while todo:
        one = todo.pop()
        if id(one) not in skipped:
            yield one
            todo += ast.iter_child_nodes(one)


def constants_in(node, skipped=frozenset()):
    for n in walk(node, skipped):
        if isinstance(n, ast.Constant) and isinstance(n.value, float) and 0 < abs(n.value) < SMALL:
            yield repr(n.value), n.lineno
        elif isinstance(n, ast.Attribute) and n.attr in FINFO and isinstance(n.value, ast.Call):
            if ast.unparse(n.value.func).endswith("finfo"):
                yield f"finfo.{n.attr}", n.lineno


def called_by(call):
    """The expression a call calls; kernel[grid](...) calls the kernel."""
    return call.func.value if isinstance(call.func, ast.Subscript) else call.func


def names_in(node, skipped=frozenset()):
    """(name, attribute or None, whether it is called) of the names and dotted names a definition uses."""
    nodes = list(walk(node, skipped))
    called = {id(called_by(n)) for n in nodes if isinstance(n, ast.Call)}
    for n in nodes:
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            yield n.id, None, id(n) in called
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            yield n.value.id, n.attr, id(n) in called


def reached(sources, starts, skipped=frozenset()):
    """{constant: ["file:line", ...]} of the ``(module, node, owning class or None)`` in ``starts`` and of what they
    call. ``skipped`` holds the ids of nodes that are not read."""
    found, seen = {}, set()
    todo = list(starts)
    while todo:
        module, node, owner = todo.pop()
        # each definition once: what is read does not depend on the way it was reached
        if (module, node.lineno, node.col_offset) in seen:
            continue
        seen.add((module, node.lineno, node.col_offset))
        defined, imported, _ = sources.module(module)
        for value, line in constants_in(node, skipped):
            found.setdefault(value, set()).add(f"{module.replace('.', '/')}.py:{line}")
        for name, attribute, called in names_in(node, skipped):
            if name == "self" and owner is not None and attribute:
                todo += [
                    (module, method, owner)
                    for method in owner.body
                    if isinstance(method, ast.FunctionDef) and method.name == attribute
                ]
                continue
            at, wanted = module, name
            if name not in defined and name in imported:
                at, wanted = imported[name]
                if wanted is None or (attribute and sources.file_of(f"{at}.{wanted}")):
                    at, wanted = (at if wanted is None else f"{at}.{wanted}"), attribute
            if wanted and (other := sources.module(at)):
                for definition in other[0].get(wanted, []):
                    # a function or a class is followed where it is called, a module's constant wherever it is used
                    if called or isinstance(definition, (ast.Assign, ast.AnnAssign)):
                        owning = definition if isinstance(definition, ast.ClassDef) else None
                        todo.append((at, definition, owning))
    return {value: sorted(where) for value, where in found.items()}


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


def compare(roots, module, line, references, called=()):
    """What the function at ``line`` of ``module`` and the reference classes ``[(module, name), ...]`` work with.
    ``roots`` are the directories the modules are read from, ``called`` the names of what the sampled stacks show the
    function calling: none where one of them is not known."""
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
    native = reached(sources, [(module, function, owner)], {id(s) for s in skipped})
    reference = reached(sources, theirs)
    native_only, contract_only = sorted(set(native) - set(reference)), sorted(set(reference) - set(native))
    status = "differ" if native_only or contract_only else "same" if native else "none"
    return {
        "status": status,
        "native": native,
        "reference": reference,
        "native_only": native_only,
        "contract_only": contract_only,
        "not_run": [f"{module.replace('.', '/')}.py:{s.lineno}-{s.end_lineno}" for s in skipped],
    }
