"""A sampled call whose outer arguments the record does not give: somebody else's ``build()`` makes them.

It is believed only if the engine's own function, run on what it built with no plugin hooked, issues every
operator the profiler recorded, with the recorded shapes, dtypes and strides, and along the sampled path: the
engine functions between the call site and one of those operators are those of the sampled stack. Only what the
engine's own code issues counts, so a build cannot issue the operators itself.
"""

import importlib.util
import os
import sys
import traceback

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
