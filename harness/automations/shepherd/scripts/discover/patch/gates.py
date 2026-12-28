# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Whether a route's hand-backs still ask about a value, read from its source without running it.

A hand-back is decided by a test whose branch returns a FallbackReason (or a name holding one), and by what the
functions such a test calls return. A value only written to a log or set aside is not asked about. Functions of
AKLR a test calls are followed; what belongs to the engine or torch is not, a patch cannot change it."""

import ast
import posixpath

HANDED_BACK = "FallbackReason"
AKLR = "aklr"


def _functions(tree):
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}


def _module_file(module, names_from=None):
    base = module.replace(".", "/")
    return [f"{base}.py", f"{base}/__init__.py"] if names_from is None else [f"{base}/{names_from}.py"]


def _imports(rel, tree):
    """({name: (module files, function)}, {alias: module files}) of what ``tree`` imports of AKLR, anywhere in it."""
    functions, modules = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                parts = posixpath.dirname(rel).split("/")
                parts = parts[: len(parts) - node.level + 1]
                module = ".".join([*parts, module] if module else parts)
            if module.partition(".")[0] != AKLR:
                continue
            for alias in node.names:
                bound = alias.asname or alias.name
                functions[bound] = (_module_file(module), alias.name)
                modules[bound] = _module_file(module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.partition(".")[0] == AKLR:
                    modules[alias.asname or alias.name] = _module_file(alias.name)
    return functions, modules


class _Source:
    def __init__(self, source_of):
        self.source_of, self.read = source_of, {}

    def module(self, rel):
        """(functions, imported functions, imported modules) of a file, or None where it is not there to read."""
        if rel not in self.read:
            text = self.source_of(rel)
            try:
                tree = None if text is None else ast.parse(text)
            except (SyntaxError, ValueError):
                tree = None
            self.read[rel] = None if tree is None else (_functions(tree), *_imports(rel, tree))
        return self.read[rel]

    def called(self, rel, func):
        """(file, function node) of an AKLR function ``func`` names; "outside" for what is no AKLR function of a
        module; None where it is one and cannot be found."""
        functions, imported, modules = self.module(rel)
        if isinstance(func, ast.Name):
            if func.id in functions:
                return rel, functions[func.id]
            if func.id not in imported:
                return "outside"
            files, name = imported[func.id]
        elif isinstance(func, ast.Attribute):
            held = ast.unparse(func.value)
            if held not in modules:
                return "outside"
            files, name = modules[held], func.attr
        else:
            return "outside"
        for file in files:
            if found := self.module(file):
                # a name a package re-exports, or a class, is not followed
                return (file, found[0][name]) if name in found[0] else None
        return None


def _gives_back(value):
    """Whether a route's return of ``value`` may hand the call back."""
    return isinstance(value, ast.Name) or any(
        isinstance(n, ast.Name) and n.id == HANDED_BACK for n in ast.walk(value)
    )


def _tests(function, route):
    """What in ``function`` decides a hand-back; for a helper, every test and every return."""
    out, returned = [], []
    for node in ast.walk(function):
        if isinstance(node, ast.If | ast.IfExp):
            branches = [*node.body, *node.orelse] if isinstance(node, ast.If) else [node.body, node.orelse]
            if not route or any(
                isinstance(n, ast.Return) and n.value is not None and _gives_back(n.value)
                for branch in branches
                for n in ast.walk(branch)
            ):
                out.append(node.test)
            elif isinstance(node, ast.IfExp) and any(_gives_back(b) for b in branches):
                out.append(node.test)
        elif isinstance(node, ast.Return) and node.value is not None:
            if not route:
                out.append(node.value)
            elif isinstance(node.value, ast.Call):
                returned.append(node.value)
    return out, returned


def _behind(function, expressions):
    """``expressions`` and what was assigned in ``function`` to the names they read."""
    assigned = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign | ast.NamedExpr) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        assigned.setdefault(name.id, []).append(node.value)
    out, waiting = [], list(expressions)
    while waiting:
        expression = waiting.pop()
        out.append(expression)
        for node in ast.walk(expression):
            if isinstance(node, ast.Name):
                waiting += assigned.pop(node.id, [])
    return out


def _reads(expression, name):
    for node in ast.walk(expression):
        if isinstance(node, ast.Attribute) and node.attr == name:
            return True
        if isinstance(node, ast.Name) and node.id == name:
            return True
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("getattr", "hasattr"):
            if any(isinstance(a, ast.Constant) and a.value == name for a in node.args):
                return True
    return False


def asks(source_of, file, function, name):
    """True where a test that can hand back the call of the route ``function`` of ``file`` reads ``name`` (the last
    part of "attn.size"), False where none does, None where that cannot be told: the route, or an AKLR function its
    tests call, is not found. ``source_of(rel)`` gives a file's text, None where there is none."""
    source, name = _Source(source_of), name.rsplit(".", 1)[-1]
    if not (start := source.module(file)) or function not in start[0]:
        return None
    waiting, seen, unclear = [(file, start[0][function], True)], set(), False
    while waiting:
        rel, node, route = waiting.pop()
        if (rel, node.name, route) in seen:
            continue
        seen.add((rel, node.name, route))
        tests, returned = _tests(node, route)
        # what a route returns by calling on is a route too: its own tests can hand the call back
        calls = [(call.func, True) for call in returned]
        for expression in _behind(node, tests):
            if _reads(expression, name):
                return True
            calls += [(n.func, False) for n in ast.walk(expression) if isinstance(n, ast.Call)]
        for func, as_route in calls:
            found = source.called(rel, func)
            if found is None:
                unclear = True
            elif found != "outside":
                waiting.append((*found, as_route))
    return None if unclear else False
