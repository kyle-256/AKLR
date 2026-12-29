"""Inside the serving image, no card: does the tree's route hand one sampled call to the expected contract?

    verify_in_image.py <case.json> <tree> [--list]

What a card would add is stood in for, and nothing else: the names SGLang binds only when it finds one, the
sampled card's arch and model for the dispatch tables, and kernels, AKLR's and the engine's, that run nothing. Tensors are fake cuda
tensors of the sampled shapes and dtypes. So this checks wiring and dispatch, never a number a kernel computes.

Prints one line "FACTS <json>": what was hooked, what was asked, what the caller got back. The program outside the
sandbox judges them (verdict.py). Where the check cannot get that far, the facts carry a verdict of their own,
"not_taken" or "undecided"; a "taken" printed here is never believed.
"""

import argparse
import ast
import faulthandler
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import subprocess
import sys
import traceback
import types
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import built_call  # noqa: E402
from baseline_check import baseline_check, open_routed  # noqa: E402

case = json.load(open(sys.argv[1]))
TREE = os.path.realpath(sys.argv[2])
LISTING = "--list" in sys.argv
ROUTE_DIR = os.path.join(TREE, "aklr", "plugins") + os.sep


def say(facts):
    # which AITER the facts are of: where it was imported from and what AKLR reads as its version
    if aiter := sys.modules.get("aiter"):
        try:
            installed = importlib.metadata.version("amd-aiter")
        except importlib.metadata.PackageNotFoundError:
            installed = None
        facts = facts | {"aiter_file": getattr(aiter, "__file__", None), "aiter_version": installed}
    print("FACTS " + json.dumps(facts, ensure_ascii=False), flush=True)
    sys.exit(0)


def undecided(why, **more):
    say({"verdict": "undecided", "why": why, **more})


def own_jit_directory():
    """AITER builds or copies into the directory it runs from unless told another; the image's prebuilt modules
    are read where they are, through links, and nothing of the image is written."""
    ours = os.environ.get("AITER_JIT_DIR")
    spec = importlib.util.find_spec("aiter")
    if not ours or spec is None:
        return
    there = os.path.join(os.path.dirname(spec.origin), "jit")
    os.makedirs(ours, exist_ok=True)
    for name in os.listdir(there):
        if name not in ("build", "flydsl_cache", "__pycache__") and not os.path.lexists(
            os.path.join(ours, name)
        ):
            os.symlink(os.path.join(there, name), os.path.join(ours, name))


def declare_routes():
    """Import every module of the tree that declares a sglang route, to learn which names the targets need. Only the
    listing process does this: what gets hooked is what the plugin's own register() imports."""
    from aklr.plugins.sglang import hook

    for path in sorted(Path(TREE, "aklr", "plugins", "sglang").rglob("*.py")):
        if path.name != "hook.py" and "sglang_route" in path.read_text(errors="replace"):
            parts = path.relative_to(TREE).with_suffix("").parts
            importlib.import_module(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return hook


def split_target(target):
    """``a.b.C.f`` as (module name, attribute path), the module being the longest importable prefix."""
    parts = target.split(".")
    for n in range(len(parts) - 1, 0, -1):
        name = ".".join(parts[:n])
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name and (name == e.name or name.startswith(e.name + ".")):
                continue
            raise
        return name, parts[n:]
    raise ModuleNotFoundError(target)


def resolve(module, path):
    value = sys.modules[module]
    for part in path:
        value = getattr(value, part)
    return value


def listing():
    """The modules of the route targets, and the targets the image does not define without a card, as
    {"modules": [...], "missing": {module: [names]}}."""
    modules, missing = [], {}
    for declared in declare_routes().routes():
        try:
            module, path = split_target(declared.target)
        except ModuleNotFoundError:
            continue
        modules.append(module)
        if len(path) == 1 and not hasattr(sys.modules[module], path[0]):
            missing.setdefault(module, []).append(path[0])
    return {"modules": sorted(set(modules)), "missing": missing}


class Bind(importlib.abc.MetaPathFinder):
    """Binds the names of ``missing`` when their module is imported: aiter's own function of the name, as the
    module does under a card, else a stand-in that cannot be called."""

    def __init__(self, missing, stood_in):
        self.missing, self.stood_in = missing, stood_in

    def find_spec(self, name, path, target=None):
        if name not in self.missing:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path, target)
        if spec is None:
            return None
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            for attr in self.missing[name]:
                if hasattr(module, attr):
                    continue
                try:
                    value = getattr(importlib.import_module("aiter"), attr)
                except (ImportError, AttributeError):

                    def value(*args, _name=f"{name}.{attr}", **kwargs):
                        raise RuntimeError(f"no card: {_name} is not defined here")

                    self.stood_in.add(f"{name}.{attr}")
                setattr(module, attr, value)

        spec.loader.exec_module = exec_module
        return spec


def definition_at(module_file, line, name):
    """The attribute path of the function named ``name`` ("f" or "Class.f") whose definition holds ``line``."""
    found, wanted = [], name.split(".")

    def walk(node, path):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                here = [*path, child.name]
                if not isinstance(child, ast.ClassDef) and here[-len(wanted) :] == wanted:
                    start = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                    if start <= line <= child.end_lineno:
                        found.append(here)
                walk(child, here)
            else:
                walk(child, path)

    walk(ast.parse(open(module_file).read()), [])
    return max(found, key=len) if found else None


def tensor_or_value(spec, device, sizes=None):
    """The argument ``spec`` states. ``sizes``: {a sampled size: the one to make it instead}."""
    import torch

    if "shape" in spec and spec.get("dtype"):
        # what the profiler recorded of the sampled call, where it has this argument; a variant asks for its own
        seen = {} if spec.get("changed") else spec.get("seen") or {}
        dtype = getattr(torch, str(seen.get("dtype") or spec["dtype"]).removeprefix("torch."), None)
        if not isinstance(dtype, torch.dtype):
            undecided(f"argument {spec['name']}: unknown dtype {spec['dtype']!r}")
        shape, stride = tuple(seen.get("shape") or spec["shape"]), seen.get("stride")
        if sizes:
            shape, stride = tuple(sizes.get(n, n) for n in shape), None
        if stride and len(stride) == len(shape) and all(n > 0 for n in shape):
            elements = 1 + sum((n - 1) * step for n, step in zip(shape, stride))
            return torch.empty(elements, dtype=dtype, device=device).as_strided(shape, stride)
        return torch.empty(shape, dtype=dtype, device=device)
    if "value" in spec:
        return spec["value"]
    undecided(f"argument {spec['name']}: the sample gives neither shape and dtype nor a value")


def path_of(name):
    """(root, attributes, turned) of an argument named as an expression, ("self", ["a", "b"], True) for
    "self.a.b.t()"; None unless it is a path of attributes followed by methods that only turn or copy a tensor."""
    try:
        node = ast.parse(name, mode="eval").body
    except SyntaxError:
        return None
    attributes, turns = [], 0
    while not isinstance(node, ast.Name):
        outermost = not attributes
        if outermost and isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method, given = node.func.attr, [ast.unparse(a) for a in node.args]
            if node.keywords:
                return None
            if (method == "t" and not given) or (
                method == "transpose" and sorted(given) in (["-1", "-2"], ["0", "1"])
            ):
                turns += 1
            elif given or method not in ("contiguous", "detach"):
                return None
            node = node.func.value
        elif outermost and isinstance(node, ast.Attribute) and node.attr in ("T", "mT"):
            turns, node = turns + 1, node.value
        elif isinstance(node, ast.Attribute):
            attributes.insert(0, node.attr)
            node = node.value
        else:
            return None
    return node.id, attributes, bool(turns % 2)


def arguments(function, args, device="cuda", change=None, sizes=None):
    """Keyword arguments of ``function`` from the sampled ``args``; "self.a.b" builds a stand-in ``self``, and
    "a.t()" makes ``a`` the tensor whose turn was sampled."""
    given = {a["name"]: a for a in args}
    change = change or {}
    out, unused = {}, set(given)
    paths = {n: found for n in given if (found := path_of(n))}

    def value_of(said):
        value = tensor_or_value(given[said] | change.get(said, {}), device, sizes)
        return value.mT if paths[said][2] else value

    for name, parameter in inspect.signature(function).parameters.items():
        of_this = [said for said, path in paths.items() if path[0] == name]
        if whole := [said for said in of_this if not paths[said][1]]:
            out[name] = value_of(whole[0])
            unused.discard(whole[0])
        elif of_this:
            stand_in = types.SimpleNamespace()
            for said in of_this:
                *middle, last = paths[said][1]
                holder = stand_in
                for part in middle:
                    if not hasattr(holder, part):
                        setattr(holder, part, types.SimpleNamespace())
                    holder = getattr(holder, part)
                setattr(holder, last, value_of(said))
                unused.discard(said)
            out[name] = stand_in
        elif parameter.default is inspect.Parameter.empty and parameter.kind not in (
            parameter.VAR_POSITIONAL,
            parameter.VAR_KEYWORD,
        ):
            undecided(f"the sample gives no value for parameter {name!r} of {function.__qualname__}")
    return out, sorted(unused)


def split(function, kwargs):
    positional, named = [], {}
    for name, parameter in inspect.signature(function).parameters.items():
        if name not in kwargs:
            continue
        if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD) and not named:
            positional.append(kwargs[name])
        else:
            named[name] = kwargs[name]
    return positional, named


def call(function, kwargs):
    positional, named = split(function, kwargs)
    return function(*positional, **named)


def tensors_of(value, name, found, seen, depth=0):
    """Every tensor the argument ``value`` holds, as {the path to it: the tensor}."""
    import torch

    if isinstance(value, torch.Tensor):
        found.setdefault(name, value)
        return
    if depth > 5 or id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, (list, tuple)):
        items = enumerate(value)
    elif isinstance(value, dict):
        items = value.items()
    elif isinstance(value, torch.nn.Module):
        own = [(k, v) for k, v in vars(value).items() if not k.startswith("_")]
        items = [*value._parameters.items(), *value._buffers.items(), *value._modules.items(), *own]
    elif hasattr(value, "__dict__") and not isinstance(
        value, (type, types.ModuleType, types.FunctionType, types.MethodType)
    ):
        items = vars(value).items()
    else:
        return
    for key, item in list(items):
        tensors_of(item, f"{name}.{key}", found, seen, depth + 1)


def shift_floats(value, seen, depth=0):
    """Change every float the argument ``value`` holds that is no switch: what follows it shows as following."""
    if depth > 5 or id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, (list, tuple)):
        items = enumerate(value)
    elif isinstance(value, dict):
        items = value.items()
    elif hasattr(value, "__dict__") and not isinstance(
        value, (type, types.ModuleType, types.FunctionType, types.MethodType)
    ):
        items = [*vars(value).items(), *getattr(value, "_modules", {}).items()]
    else:
        return
    for key, item in list(items):
        if type(item) is float and item not in (0.0, 1.0) and hasattr(value, "__dict__"):
            setattr(value, key, item * 1.5)
        else:
            shift_floats(item, seen, depth + 1)


def shrunk(sizes, factors):
    """{a sampled size: a smaller one} keeping what power of two up to 256 divides it, no two alike."""
    smaller, taken = {}, set(sizes)
    for size, factor in zip(sorted(n for n in sizes if n >= 64), factors):
        step = min(size & -size, 256)
        new = step * factor
        while new in taken:
            new += step
        if new < size:
            smaller[size] = new
            taken.add(new)
    return smaller


class Traces:
    """The engine's function and the patched one, traced on the same arguments for value_check to run again."""

    def __init__(self, value_check, original, hooked, seen_by_engine):
        self.check, self.original, self.hooked, self.engine = value_check, original, hooked, seen_by_engine
        self.names = list(inspect.signature(original).parameters)

    def one(self, function, args, kwargs):
        found = {}
        for i, value in enumerate(args):
            tensors_of(value, self.names[i] if i < len(self.names) else str(i), found, set())
        for name, value in kwargs.items():
            tensors_of(value, name, found, set())
        tape = self.check.Tape()
        before = len(self.engine.launches)
        self.check.CURRENT.append(tape)
        self.engine.on = True
        try:
            with tape:
                returned, error = function(*args, **kwargs), None
        except SystemExit:
            raise
        except BaseException as e:  # noqa: BLE001
            returned, error = None, f"{type(e).__name__}: {e}".splitlines()[0][:200]
        finally:
            self.engine.on = False
            self.check.CURRENT.pop()
        tape.launched = [x["op"] for x in self.engine.launches[before:]]
        return self.check.Run(tape, found, returned, error)

    def sampled_call(self, change=None, sizes=None, device="cuda"):
        return split(self.original, arguments(self.original, case["args"], device, change, sizes)[0])

    def with_other_floats(self):
        """(the engine's run, the patched run) with the floats the call holds changed, or None where it holds none."""
        if case.get("builder"):
            import torch

            device = torch.device("cuda", 0)
            made = [built_call.calls_of(torch, case["builder"], device)[0] for _ in range(2)]
            for args, kwargs in made:
                shift_floats([*args, *kwargs.values()], set())
            return self.one(self.original, *made[0]), self.one(self.hooked, *made[1])
        change = {
            a["name"]: {"value": a["value"] * 1.5}
            for a in case["args"]
            if type(a.get("value")) is float and a["value"] not in (0.0, 1.0)
        }
        if not change:
            return None
        return (
            self.one(self.original, *self.sampled_call(change)),
            self.one(self.hooked, *self.sampled_call(change)),
        )

    def pairs(self, variants):
        """([(where, the engine's run, the patched run)], why the values cannot be checked or None)."""
        import torch

        if case.get("builder"):
            device = torch.device("cuda", 0)
            made = [built_call.calls_of(torch, case["builder"], device) for _ in range(2)]
            out = []
            for index, (native, patched) in enumerate(zip(*made)):
                out.append(
                    ("the sampled shapes", self.one(self.original, *native), self.one(self.hooked, *patched))
                )
                if index == 2:
                    break
            too_big = any(not affordable(native.inputs) for _, native, _ in out)
            return ([], TOO_BIG) if too_big else (out, None)
        native = self.one(self.original, *self.sampled_call())
        if not affordable(native.inputs):
            return [], TOO_BIG
        out = [("the sampled shapes", native, self.one(self.hooked, *self.sampled_call()))]
        sizes = {n for t in native.inputs.values() for n in t.shape if n > 1}
        for factors in ((3, 5, 7, 9, 11, 13, 15, 17), (12, 20, 28, 36, 44, 52, 60, 68)):
            smaller = shrunk(sizes, factors)
            if not smaller:
                break
            where = "shapes " + ", ".join(f"{a} as {b}" for a, b in sorted(smaller.items()))
            other = self.one(self.original, *self.sampled_call(sizes=smaller))
            if other.error and not native.error:
                continue  # the engine itself does not take these sizes
            patched = self.one(self.hooked, *self.sampled_call(sizes=smaller))
            out.append((where, other, patched))
            if any(node[0] == "aklr" for node in patched.tape.nodes):
                break
        # every other way the call was tried, asked of AKLR or not: a route may answer one itself
        for label, device, change in variants:
            other = self.one(self.original, *self.sampled_call(change, device=device))
            if not other.error:
                out.append((label, other, self.one(self.hooked, *self.sampled_call(change, device=device))))
        return out, None


TOO_BIG = "the sampled shapes are too large to run here"


def affordable(inputs):
    """Whether a call on these tensors is small enough to run on the CPU."""
    sizes = {n for t in inputs.values() for n in t.shape if n > 1}
    largest = max((t.numel() for t in inputs.values()), default=0)
    return math.prod(sizes) <= 3 * 10**11 and largest <= 2**28


def signature_of(value):
    import torch

    if isinstance(value, torch.Tensor):
        return ["tensor", list(value.shape), str(value.dtype), value.device.type]
    if isinstance(value, (tuple, list)):
        return [signature_of(v) for v in value]
    return ["value", type(value).__name__]


# the records of the dispatcher, and of each built call apart
RECORDS, PER_CALL = [], []


# the names of case["probe"] that nothing of a call holds
UNSET = []


def built_outcome(function, device):
    """``outcome`` of a built call: every call of a fresh build."""
    import torch

    returned, calls = [], []
    PER_CALL.clear()
    try:
        calls = built_call.calls_of(torch, case["builder"], device)
        for args, kwargs in calls:
            args, kwargs = built_call.probed(case.get("probe") or {}, args, kwargs, UNSET)
            before = len(RECORDS)
            try:
                returned.append(signature_of(function(*args, **kwargs)))
            finally:
                PER_CALL.append(RECORDS[before:])
        return {"returned": returned}, None
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001
        e.built_calls = calls  # what was built for the run that raised
        return {"raised": type(e).__name__, "said": str(e)[:200]}, e


def outcome(function, spec_args, device, change):
    """(what it returned or raised, the traceback) of one call with fresh tensors."""
    if case.get("builder"):
        import torch

        return built_outcome(function, torch.device("cuda", 0))
    kwargs = built_call.probed(
        case.get("probe") or {}, (), arguments(function, spec_args, device, change)[0], UNSET
    )[1]
    try:
        return {"returned": signature_of(call(function, kwargs))}, None
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001
        return {"raised": type(e).__name__, "said": str(e)[:200]}, e


def in_tree(filename):
    return os.path.realpath(filename).startswith(ROUTE_DIR)


def place(filename, line):
    return f"{os.path.relpath(os.path.realpath(filename), TREE)}:{line}"


def value_read(error):
    """Whether ``error`` is torch refusing to give the value of a tensor that has none."""
    from torch._subclasses.fake_tensor import DataDependentOutputException

    return type(error) is DataDependentOutputException


def reader_of(error):
    """Whose code asked: the innermost frame of ``error`` that is neither torch's nor this check's own. Below the tree
    it is told from the tree's root, so that it can be held to the files a patch changes."""
    import torch

    torch_dir = os.path.dirname(os.path.realpath(torch.__file__)) + os.sep
    # the check's programs stand beside this one; the tree under check may stand below their directory
    own = os.path.dirname(os.path.realpath(__file__))
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        name = os.path.realpath(frame.filename)
        if not name.startswith(torch_dir) and os.path.dirname(name) != own:
            below = name.startswith(TREE + os.sep)
            return place(name, frame.lineno) if below else f"{name}:{frame.lineno}"
    return None


def unpublished(error):
    """Whether ``error`` is the engine refusing to read a part of its runtime config that was not published."""
    frames = traceback.extract_tb(error.__traceback__)
    refused = isinstance(error, ValueError) and "not published" in str(error)
    return refused and bool(frames) and frames[-1].filename.endswith("sglang/srt/runtime_context.py")


def publish_server(server):
    """Publish the engine's runtime config as its own parser reads the recipe's start command: a route reads it when
    it is called. No model is read, so a value the engine would take from one stays as given."""
    command = [str(c) for c in (server or {}).get("command") or []]
    if not command:
        return {"published": False, "why": "the case names no start command"}
    argv = command[next((i for i, c in enumerate(command) if i and c.startswith("--")), len(command)) :]
    argv = [re.sub(r"\$\{\w*PORT\w*\}", "30000", c) for c in argv]
    argv = [re.sub(r"\$\{\w+\}", "/nonexistent/model", c) for c in argv]
    try:
        from sglang.srt import runtime_context
        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)

        def built():
            return ServerArgs.from_cli_args(parser.parse_args(argv))

        server_args, resolved = built(), True
        try:
            server_args.resolve_once()
        except (Exception, SystemExit):  # noqa: BLE001
            server_args, resolved = built(), False
        runtime_context.get_context().set_server_args(server_args)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        return {"published": False, "why": f"{type(e).__name__}: {e}"[:200]}
    said = {"published": True, "resolved": resolved, "from": server.get("recipe")}
    return said | {"command_of": server.get("command_of")}


def card_is_there(device, compute_units):
    """Answer the engine's and AITER's questions about the card as the sampled one would. Whatever would then run
    on the card is stood in for."""
    import torch

    major, minor = (9, 5) if device["arch"].startswith("gfx95") else (9, 0)
    card = types.SimpleNamespace(
        gcnArchName=device["arch"],
        name=device["hardware"],
        major=major,
        minor=minor,
        multiProcessorCount=compute_units,
        multi_processor_count=compute_units,
    )
    torch.cuda.device_count = lambda: 1
    torch.cuda.current_device = lambda: 0
    torch.cuda.get_device_properties = lambda device=None: card
    torch.cuda.get_device_capability = lambda device=None: (major, minor)
    torch.cuda.get_device_name = lambda device=None: card.name
    # AITER takes the current stream as a raw handle before a compiled call, also one that only works out a size
    torch._C._cuda_getCurrentRawStream = lambda device=None: 0
    # a fake tensor on a card there is would open a real one
    from torch._subclasses import fake_tensor

    fake_tensor.init_gpu_context = lambda device: None
    built_call.address_fake_tensors(torch)
    # no value is ever read, and drawing one for a module's weights would ask the card for its generator
    for name in (
        "uniform_",
        "normal_",
        "trunc_normal_",
        "kaiming_uniform_",
        "kaiming_normal_",
        "xavier_uniform_",
        "xavier_normal_",
    ):
        setattr(torch.nn.init, name, lambda tensor, *args, **kwargs: tensor)
    try:
        import triton
        from triton.backends.compiler import GPUTarget

        class Driver:
            def get_current_target(self):
                return GPUTarget("hip", card.gcnArchName, 64)

        triton.runtime.driver.set_active(Driver())
    except ImportError:
        pass


def import_on_the_card(names, routes=False):
    """Import ``names`` (with ``routes``, also the targets of the routes the tree declares) while torch says a card is there: the engine binds its GPU
    names, and takes its HIP way, when it is imported so. torch says it only meanwhile, since with it indexing a
    fake tensor opens a real device; what the engine asks later, its own is_hip answers. {name: why it failed}."""
    import torch

    real, failed = torch.cuda.is_available, {}
    torch.cuda.is_available = lambda: True
    try:
        for name in names:
            try:
                importlib.import_module(name)
            except Exception as e:  # noqa: BLE001
                failed[name] = f"{type(e).__name__}: {e}"[:200]
        for declared in declare_routes().routes() if routes else ():
            try:
                split_target(declared.target)
            except ModuleNotFoundError:
                continue
    finally:
        torch.cuda.is_available = real
    from sglang.srt.utils import device as engine_device

    asked = engine_device.is_hip
    for module in list(sys.modules.values()):
        if (
            str(getattr(module, "__name__", "")).startswith("sglang")
            and getattr(module, "is_hip", None) is asked
        ):
            module.is_hip = lambda: True
    return failed


def engine_modules():
    """The modules the sample names: the call site's, then those of the sampled stack."""
    files = [case["call_site"]["file"], *(f.get("rel") for f in case.get("stack") or [])]
    wanted = [str(f) for f in files if str(f).startswith("sglang/") and str(f).endswith(".py")]
    return list(dict.fromkeys(f.removesuffix(".py").replace("/", ".") for f in wanted))


def main():
    faulthandler.enable()  # a native crash says where it was
    open_routed()  # before anything imports AITER
    own_jit_directory()
    card_is_there(case["device"], case.get("compute_units") or 256)
    import torch as engine_torch

    engine_torch.set_grad_enabled(False)  # the server computes no gradients, and autograd would ask the card
    if LISTING:
        import_on_the_card(engine_modules(), routes=True)
        print("LISTING " + json.dumps(listing()), flush=True)
        return

    listed = subprocess.run(
        [sys.executable, "-B", *sys.argv, "--list"], capture_output=True, text=True, timeout=600
    )
    lines = [x for x in listed.stdout.splitlines() if x.startswith("LISTING ")]
    if listed.returncode or not lines:
        undecided("the tree's routes do not import in the image", log=listed.stderr.strip().splitlines()[-4:])
    found = json.loads(lines[-1][len("LISTING ") :])
    stood_in = set()
    sys.meta_path.insert(0, Bind(found["missing"], stood_in))

    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    import torch
    import value_check
    from torch._subclasses.fake_tensor import FakeTensorMode

    from aklr.core.platform.device import DeviceTarget
    from aklr.core.runtime.builder import BuilderRegistry, Runnable, RunnableMetadata
    from aklr.core.runtime.dispatch import _dispatcher
    from aklr.core.runtime.dispatch._registry import DispatcherRegistry

    device = torch.device("cuda", 0)
    seen_by_engine = built_call.Seen(__file__)
    DispatcherRegistry._probe_device = staticmethod(lambda: (device, DeviceTarget(**case["device"])))
    BuilderRegistry.build = lambda self, schema: Runnable(
        lambda **kwargs: None,
        RunnableMetadata(
            build_type=schema.kernel.language,
            contract_id=schema.contract_id,
            schema_name=schema.name,
            content_hash=schema.kernel.content_hash,
        ),
    )
    torch.cuda.is_current_stream_capturing = lambda: False
    try:
        # the engine's own Triton kernels run nothing either, so that its functions return here as they would
        from triton.runtime.jit import JITFunction

        JITFunction.run = lambda self, *args, **kwargs: seen_by_engine.record(
            torch, seen_by_engine.launches, getattr(getattr(self, "fn", None), "__name__", ""), args
        )
    except ImportError:
        pass

    site = case["call_site"]
    module_name = site["file"].removesuffix(".py").replace("/", ".")
    try:
        failed = import_on_the_card([*engine_modules(), *found["modules"]])
        if why := failed.get(module_name):
            undecided(f"the sampled module does not import: {why}")
        module = importlib.import_module(module_name)
    except Exception as e:  # noqa: BLE001
        undecided(f"the sampled module does not import: {type(e).__name__}: {e}"[:300])
    path = definition_at(module.__file__, site["line"], site["function"])
    if path is None:
        undecided(f"no function {site['function']!r} at {site['file']}:{site['line']} in the image's source")
    original = resolve(module_name, path)
    target = ".".join([module_name, *path])
    # what the sampled stack's callers hold under the function's name, before any hook
    callers = []
    for frame in case.get("stack") or []:
        rel = frame.get("rel")
        if rel and rel != site["file"] and rel.endswith(".py"):
            try:
                holder = importlib.import_module(rel.removesuffix(".py").replace("/", "."))
            except Exception:  # noqa: BLE001
                continue
            callers.append((holder, frame))
    held_before = [(h, f) for h, f in callers if h.__dict__.get(path[-1]) is original]

    records, calls_taken = RECORDS, {}
    # False: the tree's own tables. True: as if every call a contract takes had a kernel, so that a route runs
    # all of its way; a route that returns something else then is wrong although no Point is there yet.
    as_if = [False]

    def taken_by(contract, call_args):
        codec = _dispatcher.FastKeyCodec.from_contract(contract)
        key = _dispatcher.FastKeyFnGenerator(codec, device).generate()(call_args)
        if key is None or not contract.domain.contains(codec.to_point(key)):
            return None, codec
        return key, codec

    def record(method):
        real = getattr(_dispatcher.KernelDispatcher, method)

        def wrapped(self, call_args):
            caller = sys._getframe(1)
            while caller and not in_tree(caller.f_code.co_filename):
                caller = caller.f_back
            given = dict(call_args)  # dispatch writes the buffers it allocates into the call
            with value_check.paused():
                key, codec = taken_by(self.contract, call_args)
                if not as_if[0]:
                    result = real(self, call_args)
                elif key is None:
                    result = _dispatcher.FallbackReason.OUT_OF_CONTRACT
                elif method == "dispatch":
                    result = _dispatcher.AllocOutputsFnGenerator(codec, device).generate()(key, call_args)
                else:
                    result = RunnableMetadata(
                        build_type="flydsl",
                        contract_id=self.contract.contract_id,
                        schema_name="as-if",
                        content_hash="0" * 64,
                    )
            if key is not None and not isinstance(result, _dispatcher.FallbackReason):
                value_check.asked(self.contract, method, given, result, codec.to_point(key))
            entry = {
                "contract": self.contract.contract_id,
                "method": method,
                "at": place(caller.f_code.co_filename, caller.f_lineno) if caller else None,
                "call": {
                    k: signature_of(v) if isinstance(v, torch.Tensor) else repr(v)[:60]
                    for k, v in call_args.items()
                },
                "contract_takes_it": key is not None,
            }
            if key is None:
                entry["not_passed"] = [o for o in self.contract.required_outputs if given.get(o) is None]
            if key is not None:
                # where a kernel for this call has to be: what the kernel line needs of the question
                point = codec.to_point(key)
                entry["point"] = {
                    part: {
                        k: v if isinstance(v, (int, bool, float, str, type(None))) else str(v)
                        for k, v in (getattr(point, part, None) or {}).items()
                    }
                    for part in ("axes", "dtypes", "attrs")
                } | {"layout": str(getattr(point, "layout_variant", "") or "")}
            reason = result if isinstance(result, _dispatcher.FallbackReason) else None
            entry["result"] = reason.value if reason else "served"
            if method == "serving" and not reason:
                entry["kernel"] = result.kernel_ref
            records.append(entry)
            if key is not None and method == "dispatch":
                calls_taken.setdefault(self.contract.contract_id, (self.contract, dict(call_args)))
            return result

        setattr(_dispatcher.KernelDispatcher, method, wrapped)

    for method in ("dispatch", "serving"):
        record(method)

    server_config = publish_server(case.get("server"))
    left_out = []  # what the constructors of the engine's classes set and build() did not
    if case.get("builder"):
        # before any hook is installed: what the engine's own function does with what was built
        records_of_args = [a["seen"] for a in case["args"] if a.get("seen")]
        with FakeTensorMode(allow_non_fake_inputs=True):
            problem = built_call.check(
                torch,
                case["builder"],
                original,
                module,
                records_of_args,
                (case.get("native") or {}).get("ops") or [],
                case.get("stack") or [],
                case["call_site"],
                seen_by_engine,
                device,
                (case.get("native") or {}).get("chains") or [],
            )
            left_out = built_call.lacking_of(torch, case["builder"], device)
        if problem or case.get("build_only"):
            why = f"the built call does not stand: {problem['why_not']}" if problem else "built"
            say(
                {
                    "verdict": "undecided",
                    "why": built_call.kept(why),
                    "built": not problem,
                    "build": problem,
                    "lacking": left_out,
                    "target": target,
                    "server_config": server_config,
                }
            )
    try:
        from sglang.srt.plugins.hook_registry import HookRegistry

        import aklr.plugins.sglang as plugin

        hook = plugin.hook
        plugin.register()
        HookRegistry.apply_hooks()
        DispatcherRegistry.default().init_once()
    except SystemExit as e:
        say({"verdict": "not_taken", "why": f"the plugin cannot start: {e}"[:400], "target": target})
    except Exception as e:  # noqa: BLE001
        read = {"raised": {"unpublished": unpublished(e)}, "server_config": server_config}
        undecided(f"the plugin did not start here: {type(e).__name__}: {e}"[:300], **read)

    installed = hook.sglang_version()
    on_target = [r for r in hook.routes() if r.target == target]
    on_stack = sorted(
        {
            r.target
            for r in hook.routes()
            for f in case.get("stack") or []
            if f.get("rel")
            and r.target.startswith(f["rel"].removesuffix(".py").replace("/", ".") + ".")
            and r.target.rsplit(".", 1)[-1] == f.get("function")
        }
    )
    base = {
        "target": target,
        "routes_on_stack": on_stack,
        "stood_in": sorted(stood_in),
        "server_config": server_config,
    }
    if target in stood_in:
        undecided("the target is a name the image does not define without a card", **base)
    hooked = resolve(module_name, path)
    if hooked is original:
        if on_target:
            why = f"the route's versions {on_target[0].versions} do not admit sglang {installed}"
            say({"verdict": "not_taken", "why": why, **base})
        if others := [t for t in on_stack if t != target]:
            undecided(
                f"a route sits on another function of the stack, which the sample gives no arguments for: {others}",
                **base,
            )
        say({"verdict": "not_taken", "why": f"no route hooks {target}", **base})
    for holder, frame in held_before:
        if holder.__dict__.get(path[-1]) is original:
            why = f"the caller {frame['rel']}:{frame.get('line')} holds the function by its own name, which no hook changes"
            say({"verdict": "not_taken", "why": why, **base})

    route_codes = {r.route.__code__ for r in on_target}
    route_lines = []

    def tracer(frame, event, arg):
        if not in_tree(frame.f_code.co_filename):
            return None

        def local(frame, event, arg):
            if event == "return" and frame.f_code in route_codes:
                handed_back = isinstance(arg, _dispatcher.FallbackReason)
                route_lines.append(
                    {
                        "at": place(frame.f_code.co_filename, frame.f_lineno),
                        "fallback": arg.value if handed_back else None,
                    }
                )
            return local

        return local

    with FakeTensorMode(allow_non_fake_inputs=True):

        def traced():
            records.clear()
            route_lines.clear()
            sys.settrace(tracer)
            try:
                got, error = outcome(hooked, case["args"], "cuda", None)
            finally:
                sys.settrace(None)
            return got, error, list(records), list(route_lines)

        if probe := case.get("probe"):
            got, _, seen, lines = traced()
            contract = case["takeover"]["contract"]
            say(built_call.probe_answer(probe, contract, seen, lines, UNSET, got.get("raised")) | base)
        unused = [] if case.get("builder") else arguments(original, case["args"])[1]
        native, _ = outcome(original, case["args"], "cuda", None)
        calls_taken.clear()
        patched, error, seen, returns = traced()
        per_call = list(PER_CALL)
        as_if[0] = True
        as_taken, as_error, seen_as_taken, _ = traced()
        if error is None:
            error, patched = as_error, as_taken if as_error is not None else patched
        asked_call = calls_taken.get(case["takeover"]["contract"])
        baseline = (
            baseline_check(*asked_call, case.get("native") or {})
            if asked_call
            else {"status": "unchecked", "why": "the call never reached the contract"}
        )
        # the same call with other arguments: taken or not, the caller gets what it got before
        changed_behaviour, also_takes = [], []
        tensors = [a for a in case["args"] if "shape" in a and a.get("dtype")]
        # other devices and dtypes cannot be asked of a built call: the result says so
        variants = [] if case.get("builder") else [("on the CPU", "cpu", {})]
        for other in () if case.get("builder") else ("float16", "float32"):
            for a in tensors:
                if other not in str(a["dtype"]):
                    variants.append(
                        (f"{a['name']} as {other}", "cuda", {a["name"]: {"dtype": other, "changed": True}})
                    )
            if len(tensors) > 1 and any(other not in str(a["dtype"]) for a in tensors):
                together = {a["name"]: {"dtype": other, "changed": True} for a in tensors}
                variants.append((f"every tensor as {other}", "cuda", together))
        for label, on, change in variants:
            before, _ = outcome(original, case["args"], on, change)
            records.clear()
            after, _ = outcome(hooked, case["args"], on, change)
            # not a verdict: what the route takes beyond the sample, whose numbers nothing here checks
            if any(r["result"] == "served" for r in records):
                also_takes.append(label)
            if "returned" in before and before != after:
                changed_behaviour.append({"with": label, "native": before, "patched": after})
        traced_pairs, unchecked = [], "the call never reached the contract"
        moved = None
        if asked_call and error is None:
            as_if[0] = True
            traces = Traces(value_check, original, hooked, seen_by_engine)
            traced_pairs, unchecked = traces.pairs(variants)
            # last: it writes on the objects a call holds
            moved = traces.with_other_floats() if traced_pairs else None

    # outside the fake mode: the records run again on real tensors
    torch.set_num_threads(8)
    comparisons = []
    params = case["takeover"].get("params")
    sampled = {a["name"]: tuple(a["shape"]) for a in case["args"] if a.get("shape")}
    for where, native_run, patched_run in traced_pairs:
        try:
            shown = value_check.judged(asked_call[0], native_run, patched_run, params, path_of, sampled)
        except Exception as e:  # noqa: BLE001
            unchecked = f"{where}: the comparison did not run: {type(e).__name__}: {e}"[:300]
            continue
        comparisons.append({"at": where} | shown)
    fixed = []
    if moved:
        fixed = value_check.fixed_constants(asked_call[0].contract_id, traced_pairs[0][1:], moved)

    built_state = sorted(
        {
            # state a plugin sets while a model is built is not here: a route beside such a hook may hand back for lack of it
            other.target
            for route in on_target
            for other in hook.routes()
            if other.route.__module__ == route.route.__module__ and other.target.endswith(".__init__")
        }
    )
    facts = base | {
        "route_files": sorted(
            {
                place(r.route.__code__.co_filename, r.route.__code__.co_firstlineno).rsplit(":", 1)[0]
                for r in on_target
                if in_tree(r.route.__code__.co_filename)
            }
        ),
        "route_returns": returns,
        "dispatches": seen,
        "dispatches_with_every_kernel": seen_as_taken,
        "native": native,
        "patched": patched,
        "patched_with_every_kernel": as_taken,
        "arguments_not_parameters": unused,
        "changed_behaviour": changed_behaviour,
        "also_takes": also_takes,
        "baseline": baseline,
        "arguments_not_in_the_record": [
            a["name"] for a in case["args"] if a.get("shape") and not a.get("seen")
        ],
        "values": {
            "comparisons": comparisons,
            "unchecked": unchecked,
            "cannot": "host" if unchecked == TOO_BIG else None,
            "fixed_constants": fixed,
        },
        "built_state": built_state,
        "raised": None,
    }
    if case.get("builder"):
        facts |= {
            "built": True,
            "lacking": left_out,
            "calls": len(per_call),
            "variants_tried": False,
            "calls_that_never_ask": [
                i + 1
                for i, made in enumerate(per_call)
                if not any(r["contract"] == case["takeover"]["contract"] for r in made)
            ],
        }
    if error is not None:
        frames = [f for f in traceback.extract_tb(error.__traceback__) if in_tree(f.filename)]
        at = place(frames[-1].filename, frames[-1].lineno) if frames else None
        broken = isinstance(
            error, (TypeError, AttributeError, NameError, KeyError, ValueError, AssertionError)
        )
        facts["raised"] = {
            "type": patched.get("raised"),
            "said": patched.get("said"),
            "at": at,
            "broken": broken,
            "unpublished": unpublished(error),
            "value_read": value_read(error),
            "reader": reader_of(error),
        }
        read = built_call.read_of_lacking(error, left_out) or built_call.read_of_stand_in(error, original)
        if read:
            facts["raised"]["built_incomplete"] = read
    say(facts)


if __name__ == "__main__":
    main()
