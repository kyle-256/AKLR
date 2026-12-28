"""The small constants of the sampled Triton kernels, read from the sources that came with the sample.

A kernel that Triton compiles is a Python function under ``triton.jit``, and its symbol is that function's name, or that
name followed by the values it was specialized with. A ``repr`` handed to ``triton.jit`` names the symbol itself, so the
names it was built with, and those a launch gives it, count as the function's too, and where the symbol writes a flag
of the kernel as false, what stands under that flag was not built. The function is read as the framework's functions are
(constants.py), with what it calls. It counts as read only where every call in it, and in what it calls, leads into a
source that is read, or is one of Triton's, torch's, math's or Python's own.
"""

import ast
import builtins
from pathlib import Path

import constants

# what a call in a kernel may go to with no body of ours to read: the compiler's operations and the libraries it takes
OWN = ("triton", "torch", "math", "numpy")
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def is_jit(decorator, imported):
    called = ast.unparse(decorator.func if isinstance(decorator, ast.Call) else decorator)
    return called == "triton.jit" or called == "jit" and imported.get("jit", ("",))[0].startswith("triton")


def is_text(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def named_by_repr(sources, module, definition):
    """(the names that the ``repr`` of a kernel was built with, the launch arguments that replace them, the constants
    that it writes into the symbol, in order).

    Read from the call that builds it: a first argument that is a name, a list of names second, and ``name_key``, which
    names the argument of a launch that gives the kernel another one.
    """
    names, keys, ordered = set(), set(), []
    for decorator in definition.decorator_list:
        for value in (k.value for k in getattr(decorator, "keywords", []) if k.arg == "repr"):
            built = [value]
            if isinstance(value, ast.Name):
                built = [
                    getattr(node, "value", None)
                    for _, node in constants.resolved(sources, module, value.id, None)[0]
                ]
            for call in (one for one in built if isinstance(one, ast.Call)):
                names |= {a.value for a in call.args[:1] if is_text(a)}
                keys |= {k.value.value for k in call.keywords if k.arg == "name_key" and is_text(k.value)}
                listed = call.args[1] if len(call.args) > 1 else None
                if isinstance(listed, (ast.List, ast.Tuple)) and all(map(is_text, listed.elts)):
                    ordered = [one.value for one in listed.elts]
    return names, keys, ordered


def switched_off(symbol, name, ordered, definition):
    """The flags of a kernel that ``symbol`` writes as false.

    The symbol is ``name`` followed by ``_key_value`` for every constant of ``ordered``. Nothing is taken from one that
    does not read so, and no flag that the kernel binds again.
    """
    rest, values = symbol.removeprefix(name), {}
    for key, after in zip(ordered, [*ordered[1:], None]):
        if not rest.startswith(f"_{key}_"):
            return frozenset()
        rest = rest[len(key) + 2 :]
        if (end := len(rest) if after is None else rest.find(f"_{after}_")) < 0:
            return frozenset()
        values[key], rest = rest[:end], rest[end:]
    bound = {n.id for n in ast.walk(definition) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    constexpr = {
        a.arg
        for a in [*definition.args.args, *definition.args.kwonlyargs]
        if a.annotation and ast.unparse(a.annotation).endswith("constexpr")
    }
    return frozenset(key for key, value in values.items() if value == "0" and key in constexpr - bound)


def built(statements, off):
    """The nodes of ``statements`` that are compiled where the flags in ``off`` are false."""
    todo = list(statements)
    while todo:
        node = todo.pop()
        yield node
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id in off:
            todo += node.orelse
        else:
            todo += ast.iter_child_nodes(node)


def launched_as(roots, keys):
    """{function: names} that launches below ``roots`` give by an argument that ``keys[function]`` says renames it."""
    wanted, found = set().union(*keys.values()), {}
    for path in (p for root in map(Path, roots) for p in sorted(root.rglob("*.py")) if wanted):
        text = path.read_text(errors="replace")
        if not any(key in text for key in wanted):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
            if (name := constants.last_name(constants.called_by(call))) in keys:
                given = {k.value.value for k in call.keywords if k.arg in keys[name] and is_text(k.value)}
                found.setdefault(name, set()).update(given)
    return found


def defined_in(roots, sources):
    """({name: [(module, definition)]} of the functions under ``triton.jit`` in the modules below ``roots``, under every
    name that one of them may be compiled under, {definition: the constants its symbol writes, in order})."""
    found = {}
    for root in map(Path, roots):
        for path in sorted(root.rglob("*.py")):
            if "jit" not in path.read_text(errors="replace"):
                continue
            parts = path.relative_to(root).with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            # the first root that holds a module is the one that the module is read from
            if not module or sources.file_of(module) != path or not (loaded := sources.module(module)):
                continue
            for name, nodes in loaded[0].items():
                found.setdefault(name, []).extend(
                    (module, node)
                    for node in nodes
                    if isinstance(node, FUNCTIONS)
                    and any(is_jit(one, loaded[1]) for one in node.decorator_list)
                )
    found = {name: functions for name, functions in found.items() if functions}
    names, keys, ordered = {name: {name} for name in found}, {}, {}
    for name, functions in found.items():
        for module, node in functions:
            given, renaming, ordered[node] = named_by_repr(sources, module, node)
            names[name] |= given
            keys.setdefault(name, set()).update(renaming)
    for name, given in launched_as(roots, keys).items():
        names[name] |= given
    # a name that two functions may be compiled under is both of theirs
    compiled = {}
    for name, functions in found.items():
        for one in sorted(names[name]):
            compiled.setdefault(one, []).extend(functions)
    return compiled, ordered


def unfollowed(sources, module, definition, off=frozenset()):
    """The calls of a kernel, and of what it calls, that lead to no source that is read. ``off``: the kernel's flags that
    are false."""
    todo, seen, lost = [(module, definition, off)], set(), set()
    while todo:
        module, node, off = todo.pop()
        if (module, node.lineno) in seen:
            continue
        seen.add((module, node.lineno))
        defined, imported, _ = sources.module(module)
        for call in (n for n in built(node.body, off) if isinstance(n, ast.Call)):
            callee = constants.called_by(call)
            base = callee
            while isinstance(base, ast.Attribute):
                base = base.value
            # a method of what an expression gives, or of a local value, is the compiler's
            if not isinstance(base, ast.Name):
                continue
            name = base.id
            if name in imported and imported[name][0].partition(".")[0] in OWN:
                continue
            if isinstance(callee, ast.Name):
                targets = constants.resolved(sources, module, name, None)[0]
            elif name not in imported and name not in defined:
                continue
            elif isinstance(callee.value, ast.Name):
                targets = constants.resolved(sources, module, name, callee.attr)[0]
            else:
                targets = []
            if functions := [(at, one) for at, one in targets if isinstance(one, FUNCTIONS)]:
                todo += [(at, one, frozenset()) for at, one in functions]
            elif not (isinstance(callee, ast.Name) and hasattr(builtins, name)):
                lost.add(ast.unparse(callee))
    return lost


def function_of(symbol, functions):
    """The function that ``symbol`` was compiled from: the longest name that it is, or starts with."""
    names = [name for name in functions if symbol == name or symbol.startswith(f"{name}_")]
    return max(names, key=len, default=None)


def index(roots):
    """(the sources below ``roots``, the Triton kernels in them), which ``read`` takes."""
    sources = constants.Sources(roots)
    return sources, *defined_in(roots, sources)


def read(kernels, indexed):
    """(occurrences, {"read": {name: [where]}, "unread": {symbol: why}, "rest": [symbols no Triton kernel is found for]})
    of the sampled ``kernels``, from the sources of ``index``."""
    sources, functions, ordered = indexed
    occurrences, said, taken = [], {"read": {}, "unread": {}, "rest": []}, set()
    for symbol in kernels:
        if not (name := function_of(symbol, functions)):
            said["rest"].append(symbol)
            continue
        definitions = functions[name]
        if name not in taken:
            found = constants.reached(sources, [(module, node, None) for module, node in definitions])
            if len(definitions) > 1:
                found = [o | {"use": constants.MAYBE} for o in found]
            occurrences += found
            taken.add(name)
        # what of a kernel was built is the symbol's to say, so two symbols of one name are answered apart
        if any(
            unfollowed(sources, module, node, switched_off(symbol, name, ordered[node], node))
            for module, node in definitions
        ):
            said["unread"][symbol] = "source not read"
        else:
            said["read"][name] = [f"{m.replace('.', '/')}.py:{n.lineno}" for m, n in definitions]
    return occurrences, said
