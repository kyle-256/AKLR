"""A sampled call whose outer arguments the record does not give: somebody else's ``build()`` makes them.

It is believed only if the engine's own function, run on what it built with no plugin hooked, issues every
operator the profiler recorded, with the recorded shapes, dtypes and strides, and along the sampled path: the
engine functions between the call site and one of those operators are those of the sampled stack. Only what the
engine's own code issues counts, so a build cannot issue the operators itself.

An object of the engine's classes that ``build()`` made is also held to its constructor: what ``__init__`` sets on
every way through it and the object lacks is found. A call that fails reading such an attribute, or one a stand-in
of ``build()``'s lacks and the engine's own object has, says nothing of who reads it.
"""

import ast
import collections
import importlib.util
import inspect
import os
import re
import sys
import textwrap
import traceback
import typing
from pathlib import Path
from types import SimpleNamespace

# libraries whose frames stand between an operator and the code that asked for it
BETWEEN = ("torch", "triton", "einops")
# the engine packages, as the profiler's stack paths name them
ENGINE = ("sglang/", "aiter/")
# an operator's own compile-and-launch layer: what runs inside an operator, not a path the engine takes
INSIDE_OPERATORS = ("aiter/jit/",)
# a launch the profiler recorded shapes for and named no operator
SHAPES_ONLY = ("kernel_shapes", "launcher_shapes")


def package_dir(name):
    spec = importlib.util.find_spec(name)
    return os.path.dirname(os.path.realpath(spec.origin)) + os.sep if spec and spec.origin else None


class Seen:
    """The operators and kernel launches the engine's own code issues while ``on``."""

    def __init__(self, checker, engine=("sglang", "aiter")):
        self.on = False
        self.ops, self.launches, self.names = [], [], set()
        self.engine = tuple(filter(None, map(package_dir, engine)))
        # where the profiler's stack paths start: the directory holding each engine package
        self.roots = tuple(os.path.dirname(os.path.dirname(d)) + os.sep for d in self.engine)
        own = (os.path.realpath(__file__), os.path.realpath(checker))
        self.between = tuple(filter(None, map(package_dir, BETWEEN))) + own

    def asked_by(self):
        """The engine functions that asked for what runs now, innermost first, as (file, function); empty unless the
        engine's own code asked."""
        frame, chain = sys._getframe(1), []
        while frame:
            name = os.path.realpath(frame.f_code.co_filename)
            if not name.startswith(self.between):
                of = next((i for i, d in enumerate(self.engine) if name.startswith(d)), None)
                if of is None and not chain:
                    return []
                if of is not None and not name[len(self.roots[of]) :].startswith(INSIDE_OPERATORS):
                    chain.append((name[len(self.roots[of]) :], frame.f_code.co_name))
            frame = frame.f_back
        return chain

    def record(self, torch, into, name, args):
        if not self.on or not (chain := self.asked_by()):
            return
        self.names.add(name)
        for position, value in enumerate(args):
            if isinstance(value, torch.Tensor):
                into.append(
                    {
                        "op": name,
                        "position": position,
                        "chain": chain,
                        "shape": list(value.shape),
                        "dtype": str(value.dtype).removeprefix("torch."),
                        "stride": list(value.stride()),
                    }
                )


def recording(torch, seen):
    """Two modes: composite operators (aten::linear) show only as Python calls, the rest at the dispatcher."""
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode

    class Dispatched(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.record(torch, seen.ops, func.name() if hasattr(func, "name") else str(func), args)
            return func(*args, **(kwargs or {}))

    class Called(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            name = getattr(func, "__name__", "")
            if name and not name.startswith("__"):
                seen.record(torch, seen.ops, f"aten::{name}", args)
            return func(*args, **(kwargs or {}))

    return Called(), Dispatched()


def probed(probe, args, kwargs, unset):
    """``args`` and ``kwargs`` with the values of ``probe`` put where the call holds them: "attn.size" sets ``size`` on
    the objects of the call that have it, "size" the argument of that name. A name nothing of the call holds, or that
    cannot be set, is added to ``unset``."""
    for name, value in probe.items():
        *path, leaf = name.split(".")
        held = not path and leaf in kwargs
        if held:
            kwargs = kwargs | {leaf: value}
        for holder in [*args, *kwargs.values()] if path else []:
            for part in path[1:]:
                holder = getattr(holder, part, None)
            if not hasattr(holder, leaf):
                continue
            try:
                setattr(holder, leaf, value)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                continue
            held = True
        if not held:
            unset.append(name)
    return args, kwargs


def probe_answer(probe, contract, dispatches, returns, unset, raised):
    """What a run at the values of ``probe`` shows of the route: "not_taken" where it handed the call back, else
    "undecided", with "probe_served" where AKLR served the call."""
    at = ", ".join(f"{name}={value!r}" for name, value in probe.items())
    if unset:
        why = f"nothing of the call holds {', '.join(sorted(set(unset)))}: {at} cannot be tried"
        return {"verdict": "undecided", "why": why}
    if any(r["contract"] == contract and r["result"] == "served" for r in dispatches):
        return {"verdict": "undecided", "why": f"AKLR serves the call with {at}", "probe_served": True}
    if returns and all(line["fallback"] for line in returns):
        return {"verdict": "not_taken", "why": f"handed back with {at}", "handed_back": True}
    why = f"the route gave no answer with {at}: {raised or 'it did not return'}"
    return {"verdict": "undecided", "why": why}


def calls_of(torch, source, device):
    """A fresh [(args, kwargs), ...] from the build's source."""
    scope = {}
    exec(compile(source, "<build.py>", "exec"), scope)  # noqa: S102 - runs confined, as the patch does
    calls = scope["build"](torch, device)
    if not isinstance(calls, list) or not calls:
        raise TypeError("build() returns a non-empty list of (args, kwargs)")
    return [(tuple(args), dict(kwargs)) for args, kwargs in calls]


def of_engine(cls):
    return f"{cls.__module__.replace('.', '/')}/".startswith(ENGINE)


def may_return(node):
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return False
    return isinstance(node, ast.Return) or any(may_return(child) for child in ast.iter_child_nodes(node))


def always_set(body, me):
    """({attribute: line} that ``body`` sets on ``me`` whichever way it goes, whether it calls a base's __init__)."""
    sets, chains = {}, False

    def every(ways):
        """What all of ``ways`` set, those left out that end by raising: no object comes of them."""
        nonlocal chains
        ways = [always_set(way, me) for way in ways if not (way and isinstance(way[-1], ast.Raise))]
        if ways:
            chains = chains or all(chained for _, chained in ways)
            for name, line in ways[0][0].items():
                if all(name in other for other, _ in ways):
                    sets.setdefault(name, line)

    for node in body:
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                for one in ast.walk(target):
                    if isinstance(one, ast.Attribute) and isinstance(one.ctx, ast.Store):
                        if isinstance(one.value, ast.Name) and one.value.id == me:
                            sets.setdefault(one.attr, node.lineno)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func, given = node.value.func, node.value.args
            if isinstance(func, ast.Attribute) and func.attr == "__init__":
                chains = True
            elif isinstance(func, ast.Attribute) and func.attr.startswith(("register_", "add_module")):
                if isinstance(func.value, ast.Name) and func.value.id == me:
                    if given and isinstance(given[0], ast.Constant) and isinstance(given[0].value, str):
                        sets.setdefault(given[0].value, node.lineno)
        elif isinstance(node, ast.With):
            every([node.body])
        elif isinstance(node, ast.If) and node.orelse:
            every([node.body, node.orelse])
        elif isinstance(node, ast.Try):
            every([node.body + node.orelse, *(handler.body for handler in node.handlers)])
            every([node.finalbody])
        if may_return(node):
            break  # what follows may not run
    return sets, chains


def constructed(cls):
    """{attribute: "file:line"} that the engine's constructors of ``cls`` set on every way through them."""
    found = {}
    for base in cls.__mro__:
        init = vars(base).get("__init__")
        if init is None:
            continue
        if not of_engine(base):
            break
        try:
            lines, start = inspect.getsourcelines(init)
            function = ast.parse(textwrap.dedent("".join(lines))).body[0]
            me = function.args.args[0].arg
            path = base.__module__.replace(".", "/")
            path += "/__init__.py" if inspect.getsourcefile(init).endswith("__init__.py") else ".py"
        except (OSError, TypeError, SyntaxError, IndexError, AttributeError):
            break  # no source to read: a generated or a compiled constructor
        sets, chains = always_set(function.body, me)
        for name, line in sets.items():
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{base.__name__.lstrip('_')}{name}"
            found.setdefault(name, f"{path}:{start + line - 1}")
        if not chains:
            break
    return found


def holds(obj, name):
    """Whether the object itself has ``name``, running nothing of it. A default on the class does not count."""
    own = getattr(obj, "__dict__", {})
    if name in own or any(name in own.get(store, {}) for store in ("_parameters", "_buffers", "_modules")):
        return True
    on_class = inspect.getattr_static(type(obj), name, None)
    if inspect.ismemberdescriptor(on_class):
        return hasattr(obj, name)
    return hasattr(type(on_class), "__set__")  # a property keeps it under a name of its own


def reached(calls):
    """(object, where it is, how deep) for the arguments of ``calls`` and what they hold, each object once and the
    arguments themselves first, at depth 1."""
    queue = collections.deque()
    for args, kwargs in calls:
        queue.extend((held, f"args[{i}]", 1) for i, held in enumerate(args))
        queue.extend((held, f"kwargs[{name!r}]", 1) for name, held in kwargs.items())
    seen = set()
    while queue:
        value, on, depth = queue.popleft()
        if id(value) in seen:
            continue
        seen.add(id(value))
        yield value, on, depth
        if depth >= 6:
            continue
        if isinstance(value, (tuple, list)):
            queue.extend((held, f"{on}[{i}]", depth + 1) for i, held in enumerate(value))
        elif isinstance(value, dict):
            queue.extend((held, f"{on}[{key!r}]", depth + 1) for key, held in value.items())
        elif of_engine(type(value)) or isinstance(value, SimpleNamespace):
            fields = list(getattr(value, "__dict__", {}).items())
            fields += [(f, getattr(value, f, None)) for f in getattr(type(value), "__struct_fields__", ())]
            queue.extend((held, f"{on}.{name}", depth + 1) for name, held in fields)


def lacking(calls):
    """[{"on", "class", "attribute", "set_at", "direct"}]: what the engine's constructors set and an object of the
    engine's classes among the arguments of ``calls``, or held by one, does not hold. "direct" says it is an argument."""
    found = []
    for value, on, depth in reached(calls):
        cls = type(value)
        if of_engine(cls) and not isinstance(value, (tuple, list, dict)):
            name = f"{cls.__module__}.{cls.__qualname__}"
            found.extend(
                {"on": on, "class": name, "attribute": attribute, "set_at": at, "direct": depth == 1}
                for attribute, at in constructed(cls).items()
                if not holds(value, attribute)
            )
    return found


def declared(function, on):
    """The engine class the signature of ``function`` declares for the argument at ``on``, or None."""
    function = inspect.unwrap(function)
    parameters = inspect.signature(function).parameters
    if at := re.fullmatch(r"args\[(\d+)\]", on):
        name = next(iter(list(parameters)[int(at[1]) :]), None)
    else:
        name = at[1] if (at := re.fullmatch(r"kwargs\['(\w+)'\]", on)) else None
    if name not in parameters:
        return None
    annotation = parameters[name].annotation
    if isinstance(annotation, str):  # as written: each name of it that the module holds
        found = [function.__globals__.get(word) for word in re.findall(r"\w+", annotation)]
    else:
        found = [annotation, *typing.get_args(annotation)]
    return next((c for c in found if isinstance(c, type) and of_engine(c)), None)


def class_names(cls):
    """What the engine's classes among ``cls`` and its bases declare, or set on an object of theirs."""
    names = set()
    for base in cls.__mro__:
        if not of_engine(base):
            continue
        names |= set(vars(base)) | set(vars(base).get("__annotations__", {}))
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(base)))
        except (OSError, TypeError, SyntaxError):
            continue
        names |= {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
            if isinstance(node.value, ast.Name) and node.value.id == "self"
        }
    return names


def written(name, attached):
    """Where the engine's source sets ``name`` on an object or declares it in a class, as "file:line"; None where it
    does neither. ``attached``: only what is set on another object than the one whose method sets it."""
    for prefix in ENGINE:
        spec = importlib.util.find_spec(prefix.rstrip("/"))
        for root in (spec.submodule_search_locations or []) if spec else []:
            for path in sorted(Path(root).rglob("*.py")):
                text = path.read_text(errors="replace")
                if name not in text:
                    continue
                try:
                    tree = ast.parse(text)
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    line = None
                    if (
                        isinstance(node, ast.Attribute)
                        and node.attr == name
                        and isinstance(node.ctx, ast.Store)
                    ):
                        own = isinstance(node.value, ast.Name) and node.value.id == "self"
                        line = None if attached and own else node.lineno
                    elif isinstance(node, ast.ClassDef) and not attached:
                        line = next((item.lineno for item in node.body if name in declares(item)), None)
                    if line:
                        return f"{prefix}{path.relative_to(root).as_posix()}:{line}"
    return None


def declares(item):
    """The names a statement of a class body declares."""
    if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
        return {item.name}
    targets = item.targets if isinstance(item, ast.Assign) else [getattr(item, "target", None)]
    return {target.id for target in targets if isinstance(target, ast.Name)}


def lacking_of(torch, source, device):
    """``lacking`` of a fresh build; [] where there is none to look at, which ``check`` says."""
    try:
        return lacking(calls_of(torch, source, device))
    except (Exception, SystemExit):  # noqa: BLE001
        return []


def read_of_stand_in(error, function):
    """What a stand-in of build()'s was read for and lacked, said in a few words, where the engine's own has it: the
    class ``function`` declares for that argument, or the engine's source. None where neither has it, or where the
    object is none that build() made."""
    obj, name = getattr(error, "obj", None), getattr(error, "name", None)
    if not (isinstance(error, AttributeError) and isinstance(obj, SimpleNamespace) and name):
        return None
    calls = getattr(error, "built_calls", [])
    on = next((on for value, on, _ in reached(calls) if value is obj), None)
    if on is None:
        return None
    cls = declared(function, on)
    if cls is not None and name in class_names(cls):
        return f"{name} of the stand-in at {on}, which {cls.__qualname__} has"
    if where := written(name, attached=cls is not None):
        return f"{name} of the stand-in at {on}, which the engine has at {where}"
    return None


def read_of_lacking(error, found):
    """Which of ``found`` was being read when ``error`` was raised, said in a few words; None where none was."""
    if not isinstance(error, AttributeError):
        return None
    name, obj = getattr(error, "name", None), getattr(error, "obj", None)
    kind = None if obj is None else type(obj).__name__
    if said := re.fullmatch(r"'(\w+)' object has no attribute '(\w+)'", str(error)):
        name, kind = name or said[2], kind or said[1]
    for one in found:
        if one["attribute"] == name and one["class"].rsplit(".", 1)[-1] == kind:
            return f"{one['class']}.{name}, which its __init__ sets at {one['set_at']}"
    return None


def address_fake_tensors(torch):
    """Gives every storage of a fake tensor an address range of its own, as a card's allocator would. torch says 0
    for all of them: a key function's test that an output shares no byte with an input then refuses every call
    that passes its outputs, and a route that compares pointers sees every tensor as one."""
    from torch._subclasses.fake_tensor import FakeTensor

    bases = {}
    offset_of = FakeTensor.data_ptr
    real_address = torch.UntypedStorage.data_ptr

    def base(storage):
        # _cdata names the storage itself, whichever tensor or view it is read from
        return bases.setdefault(storage._cdata, (len(bases) + 1) << 40)

    FakeTensor.data_ptr = lambda tensor: base(tensor.untyped_storage()) + offset_of(tensor)
    torch.UntypedStorage.data_ptr = lambda storage: (
        base(storage) if storage.device.type == "meta" else real_address(storage)
    )


def bodies_run(enabled):
    """A card runs an AITER op's Python body inside the op; a fake tensor runs one or the other. Returns the
    previous setting, None without AITER."""
    try:
        from aiter.jit.utils.torch_guard import run_python_ops_for_real
    except ImportError:
        return None
    return run_python_ops_for_real(enabled)


def state_of(module):
    """What the module and its classes hold, by identity."""

    def held(owner, scope):
        return {(owner, n): id(v) for n, v in scope.items() if not n.startswith(("__", "_abc"))}

    found = held(module.__name__, vars(module))
    for value in list(vars(module).values()):
        if isinstance(value, type) and value.__module__ == module.__name__:
            found |= held(value.__qualname__, vars(value))
    return found


def turned(values):
    """The last two dimensions exchanged, as the transpose of a matrix has them."""
    return values[:-2] + values[-2:][::-1] if values and len(values) >= 2 else values


def as_received(record):
    """A record of an argument as the operator got it. handoff.py keeps the argument's own shape and stride and marks
    where the operator was handed its transpose (``x @ weight.T``)."""
    if not record.get("transposed"):
        return record
    sides = {"shape": turned(record["shape"]), "stride": turned(record.get("stride"))}
    return record | sides | {"transposed": False}


def same_tensor(record, got):
    return (
        got["shape"] == record["shape"]
        and got["dtype"] == record["dtype"]
        and (record.get("stride") is None or got["stride"] == record["stride"])
    )


def told(t):
    return f"{t['op']} argument {t['position']}: {t['shape']} {t['dtype']} stride {t.get('stride')}"


def not_run(ops, chains, ran):
    """The operators of ``ops`` that nothing in ``ran`` stands for. Each kind of launch of one needs the operator
    itself or one it was launched inside (handoff.native_of "chains"): a card's run shows what a composite operator
    runs inside it, a fake tensor's only the composite one."""
    launched = {op: [chain for chain in chains if chain[0] == op] or [[op]] for op in ops}
    return [op for op in ops if not all(ran.intersection(chain) for chain in launched[op])]


def unmet(records, native_ops, seen, chains=()):
    missing = []
    for record in records:
        space, _, name = record["op"].partition("::")
        if space in SHAPES_ONLY:
            hit = any(
                same_tensor(record, t)
                and (space != "kernel_shapes" or t["op"].lstrip("_") == name.lstrip("_"))
                for t in seen.launches + (seen.ops if space == "launcher_shapes" else [])
            )
        else:
            hit = any(
                t["op"] == record["op"] and t["position"] == record["position"] and same_tensor(record, t)
                for t in seen.ops
            )
        if not hit:
            missing.append(told(record))
    for op in not_run(native_ops, chains, seen.names):
        outer = sorted({o for chain in chains if chain[0] == op for o in chain[1:]})
        around = f" (nor, around it, {', '.join(outer)})" if outer else ""
        missing.append(f"operator {op} never ran{around}")
    return missing


def sampled_path(stack, site):
    """The sampled stack's engine functions from the innermost to the call site, or None if the stack has no frame
    of the call site."""
    path = []
    for frame in stack:
        rel = str(frame.get("rel"))
        if not rel.startswith(ENGINE) or rel.startswith(INSIDE_OPERATORS):
            continue  # what hooked the engine, or runs inside an operator, is no part of the engine's path
        path.append((frame.get("rel"), frame.get("function")))
        if path[-1] == (site["file"], site["function"].rsplit(".", 1)[-1]):
            return path
    return None


def path_differs(path, records, seen):
    """None if a recorded operator ran along the sampled path, else the paths it ran along."""
    ran = set()
    for t in seen.ops + seen.launches:
        if any(same_tensor(r, t) for r in records) and path[-1] in t["chain"]:
            ran.add(tuple(t["chain"][: t["chain"].index(path[-1]) + 1]))
    if tuple(path) in ran:
        return None
    return [" <- ".join(function for _, function in chain) for chain in sorted(ran)]


def kept(text, head=300, tail=1500):
    """``text``, or its start and its end: of a module that does not compile, the error is at the end."""
    return text if len(text) <= head + tail else f"{text[:head]}\n[...]\n{text[-tail:]}"


def check(torch, source, original, module, records, native_ops, stack, site, seen, device, chains=()):
    """None if the built call reproduces the record; else what was wrong, said to whoever wrote build(). The
    caller holds the fake tensor mode."""
    if not records:
        return {"why_not": "the record gives no tensor to check a built call against"}
    records = [as_received(record) for record in records]
    failed = []
    # once as ops, once with their bodies run: together, what a card's profiler sees, the outer op and the inner
    for bodies in (False, True):
        called, dispatched = recording(torch, seen)
        previous = bodies_run(bodies)
        try:
            before = state_of(module)
            calls = calls_of(torch, source, device)
            if state_of(module) != before:
                return {"why_not": "build() changes the engine's module or one of its classes"}
            seen.on = True
            try:
                with dispatched, called:
                    for args, kwargs in calls:
                        original(*args, **kwargs)
            finally:
                seen.on = False
        except (Exception, SystemExit) as e:  # noqa: BLE001
            frames = traceback.extract_tb(e.__traceback__)
            failed.append(
                {
                    "why_not": kept(f"{type(e).__name__}: {e}"),
                    "where": [f"{f.filename}:{f.lineno} {f.name}" for f in frames[-5:]],
                }
            )
        finally:
            if previous is not None:
                bodies_run(previous)
    if len(failed) == 2:
        return failed[0]
    if missing := unmet(records, native_ops, seen, chains):
        observed = sorted({told(t) for t in seen.ops + seen.launches})
        return {
            "why_not": "the run does not reproduce the record",
            "missing": missing,
            "observed": observed[:60],
            "raised": failed[0] if failed else None,
        }
    path = sampled_path(stack, site)
    if path is None:
        return {
            "why_not": "the sampled stack has no frame of the call site, so the built call's path cannot be checked"
        }
    if (ran := path_differs(path, records, seen)) is not None:
        return {
            "why_not": "the run takes another path than the sampled stack",
            "sampled_path": " <- ".join(function for _, function in path),
            "built_paths": ran[:10],
        }
    return None
