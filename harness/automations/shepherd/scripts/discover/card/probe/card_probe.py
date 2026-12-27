"""Loaded into each process of a server of the card check (sitecustomize.py beside this file). Once sglang has applied
its plugins' hooks, it wraps the sampled functions and AKLR's dispatcher and writes down, for each call of a sampled
function, which contracts were asked inside it and what they answered, and, where digests are asked for, a digest of
the tensors it was given and of what it handed back. It changes nothing that is computed.

PS_CARD_PROBE names a JSON file: {"targets": ["module.Class.method", ...], "out": directory, "digests": bool,
"window": a file, "limit": the calls of one function that are written down under one label, "shadow": null or {"dir": directory, "calls":
the calls of one function compared under one label, "ranks": the ranks whose compared calls are saved}}. The label is what the
window file holds when the call is made ("" while there is none: the server is starting), so that the driver can say
which request a call belongs to. Each process writes calls-<pid>.jsonl into "out": first what it wrapped, then one
line a call.

With "shadow", a compared call of a sampled function runs twice on the same arguments: as it is, and with AKLR handing
every call back. The engine gets the second result, so it goes on as it would without AKLR. What the kernel was given,
what the function returned each time, what the kernel filled and the Point it served are saved for shadow.py to judge
afterwards. Every rank runs a compared call twice, saved or not: a function with a collective in it needs them all to.
"""

import ctypes
import functools
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import os
import pkgutil
import sys
import threading

HOOKS = "sglang.srt.plugins.hook_registry"
DISPATCHER = "aklr.core.runtime.dispatch._dispatcher"
ASKS = ("dispatch", "fallback_reason", "serving")


def digest(value):
    """(digest, shapes of the tensors) of the tensors and plain values in ``value``, their places included. An object
    of another kind counts by its type alone."""
    import torch

    held, shapes = hashlib.blake2b(digest_size=16), []

    def add(value):
        if isinstance(value, torch.Tensor):
            tensor = value.detach()
            shapes.append(list(tensor.shape))
            held.update(f"tensor {list(tensor.shape)} {tensor.dtype};".encode())
            flat = tensor.cpu().contiguous().reshape(-1).view(torch.uint8)
            if flat.numel():  # the bytes where they are: no copy, and no numpy asked for
                held.update((ctypes.c_char * flat.numel()).from_address(flat.data_ptr()))
        elif isinstance(value, dict):
            for key in sorted(value, key=repr):
                held.update(f"{key!r}:".encode())
                add(value[key])
        elif isinstance(value, (list, tuple)):
            held.update(f"{len(value)} items;".encode())
            for item in value:
                add(item)
        elif value is None or isinstance(value, (bool, int, float, str)):
            held.update(f"{value!r};".encode())
        else:
            held.update(f"a {type(value).__name__};".encode())

    add(value)
    return held.hexdigest(), shapes


def held(value):
    """A copy of the tensors of ``value`` on the CPU, as a flat list in their order."""
    import torch

    if isinstance(value, torch.Tensor):
        return [value.detach().to("cpu", copy=True)]
    if isinstance(value, dict):
        value = [value[key] for key in sorted(value, key=repr)]
    if isinstance(value, (list, tuple)):
        return [tensor for item in value for tensor in held(item)]
    return []


def snapshot(dispatcher, call, written):
    """What a served kernel was given, and the Point that says how it is laid out. ``written``: the arguments it
    writes into, as they were before."""
    import torch

    from aklr.core.contract.fastkey import FastKeyCodec

    contract = dispatcher.contract
    point = FastKeyCodec.from_contract(contract).to_point(dispatcher.table.lookup(call)[0])
    args = {
        name: value.detach().to("cpu", copy=True).contiguous() if isinstance(value, torch.Tensor) else value
        for name, value in call.items()
        if name not in contract.outputs
    }
    shapes = {
        name: list(contract.dtype_storage_shape_of(name, point))
        for name in contract.tensors()
        if name in contract.outputs or isinstance(call.get(name), torch.Tensor)
    }
    return {
        "contract": contract.contract_id,
        "variant": point.layout_variant_name,
        "args": args | written,
        "shapes": shapes,
    }


def answer(method, result):
    """What the dispatcher answered: "served", or the reason it hands the call back for."""
    if type(result).__name__ == "FallbackReason":
        return str(result.value)
    return "served" if result is not None or method == "fallback_reason" else "nothing"


def rank():
    distributed = getattr(sys.modules.get("torch"), "distributed", None)
    if distributed is not None and distributed.is_available() and distributed.is_initialized():
        return distributed.get_rank()
    return 0


class Recorder:
    def __init__(self, config):
        self.config = config
        self.calls = threading.local()
        self.lock = threading.Lock()
        self.counts = {}
        self.out = (None, None)  # (process id, file)
        self.wrapped = False
        self.disabled = None  # the dispatcher's answer for a contract that is off
        self.capture = None  # while a compared call runs with AKLR: what its served kernels were given
        self.forced = (
            False  # while it runs again: every question of the dispatcher is answered with ``disabled``
        )
        self.saved = 0

    def write(self, line):
        with self.lock:
            if self.out[0] != os.getpid():
                path = os.path.join(self.config["out"], f"calls-{os.getpid()}.jsonl")
                self.out = (os.getpid(), open(path, "a"))
            self.out[1].write(json.dumps(line) + "\n")
            self.out[1].flush()

    def window(self):
        try:
            with open(self.config["window"]) as given:
                return given.read()
        except FileNotFoundError:
            return ""

    def next_call(self, key):
        with self.lock:
            self.counts[key] = self.counts.get(key, 0) + 1
            return self.counts[key] - 1

    def digested(self, line, side, value):
        """A digest that cannot be taken is written down as such: the server's call goes on."""
        try:
            line[side], shapes = digest(value)
            line[f"{side}_shapes"] = shapes
        except Exception as error:  # noqa: BLE001
            line["undigested"] = f"{type(error).__name__}: {error}"[:300]

    def recording(self, name, function):
        @functools.wraps(function)
        def recorded(*args, **kwargs):
            if self.forced:  # inside the second run of a compared call
                return function(*args, **kwargs)
            window = self.window()
            number = self.next_call((window, name))
            if number >= self.config["limit"]:
                return function(*args, **kwargs)
            line = {"target": name, "window": window, "n": number, "rank": rank(), "asked": []}
            shadow = self.config.get("shadow")
            if shadow and window.startswith("s") and number < shadow["calls"] and self.capture is None:
                return self.shadowed(line, function, args, kwargs)
            if self.config["digests"]:
                self.digested(line, "in", (args, kwargs))
            stack = self.calls.__dict__.setdefault("stack", [])
            stack.append(line)
            try:
                result = function(*args, **kwargs)
                if self.config["digests"]:
                    self.digested(line, "out", result)
                return result
            except BaseException as error:
                line["raised"] = f"{type(error).__name__}: {error}"[:300]
                raise
            finally:
                stack.pop()
                self.write(line)

        return recorded

    def shadowed(self, line, function, args, kwargs):
        stack = self.calls.__dict__.setdefault("stack", [])
        stack.append(line)
        self.capture, theirs = [], None
        try:
            theirs = held(function(*args, **kwargs))
        except Exception as error:  # noqa: BLE001  the engine goes on with its own result below
            line["raised"] = f"{type(error).__name__}: {error}"[:300]
        finally:
            captured, self.capture = self.capture, None
            stack.pop()
        self.forced = True
        try:
            result = function(*args, **kwargs)
        finally:
            self.forced = False
        line["served"] = len(captured)
        try:
            if theirs is not None and len(captured) == 1 and line["rank"] in self.config["shadow"]["ranks"]:
                line["saved"] = self.save(line, captured[0], theirs, held(result))
        except Exception as error:  # noqa: BLE001
            line["unsaved"] = f"{type(error).__name__}: {error}"[:300]
        self.write(line)
        return result

    def save(self, line, given, theirs, native):
        """One compared call as a file; a large tensor, as the weights every call passes, once by its content."""
        import torch

        directory = self.config["shadow"]["dir"]
        os.makedirs(os.path.join(directory, "blobs"), exist_ok=True)
        for name, value in given["args"].items():
            if isinstance(value, torch.Tensor) and value.numel() * value.element_size() > 1 << 20:
                key = digest(value)[0]
                path = os.path.join(directory, "blobs", f"{key}.pt")
                if not os.path.exists(path):
                    torch.save(value, f"{path}.{os.getpid()}")
                    os.replace(f"{path}.{os.getpid()}", path)
                given["args"][name] = {"blob": key}
        self.saved += 1
        name = f"{os.getpid()}-{self.saved}.pt"
        who = {key: line[key] for key in ("target", "window", "n", "rank")}
        torch.save(given | who | {"aklr": theirs, "native": native}, os.path.join(directory, name))
        return name

    def watching(self, method, real):
        @functools.wraps(real)
        def asked(dispatcher, call):
            if self.forced:
                return self.disabled
            written = None
            if self.capture is not None and method == "dispatch":
                names = dispatcher.contract.mutable_inputs
                written = {n: call[n].detach().to("cpu", copy=True) for n in names if n in call}
            result = real(dispatcher, call)
            if written is not None and answer(method, result) == "served":
                self.capture.append(snapshot(dispatcher, call, written) | {"filled": held(result)})
            if stack := self.calls.__dict__.get("stack"):
                said = [dispatcher.contract.contract_id, method, answer(method, result)]
                if said not in stack[-1]["asked"]:
                    stack[-1]["asked"].append(said)
            return result

        return asked

    def wrap(self):
        if self.wrapped:
            return
        self.wrapped = True
        done, missing = [], {}
        try:
            module = importlib.import_module(DISPATCHER)
            dispatcher, self.disabled = module.KernelDispatcher, module.FallbackReason.DISABLED
            for method in ASKS:
                setattr(dispatcher, method, self.watching(method, getattr(dispatcher, method)))
        except Exception as error:  # noqa: BLE001
            missing[DISPATCHER] = f"{type(error).__name__}: {error}"[:300]
        for name in self.config["targets"]:
            try:
                parent_name, _, attribute = name.rpartition(".")
                parent = pkgutil.resolve_name(parent_name)
                held = inspect.getattr_static(parent, attribute)
                if isinstance(held, (staticmethod, classmethod)):
                    new = type(held)(self.recording(name, held.__func__))
                else:
                    new = self.recording(name, getattr(parent, attribute))
                setattr(parent, attribute, new)
                done.append(name)
            except Exception as error:  # noqa: BLE001
                missing[name] = f"{type(error).__name__}: {error}"[:300]
        self.write({"wrapped": done, "missing": missing})


class After(importlib.abc.MetaPathFinder):
    """Calls ``then(module)`` once the module ``name`` has run."""

    def __init__(self, name, then):
        self.name, self.then = name, then

    def find_spec(self, name, path=None, target=None):
        if name != self.name:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None:
            return None
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            self.then(module)

        spec.loader.exec_module = exec_module
        return spec


def start(config_file):
    with open(config_file) as given:
        recorder = Recorder(json.load(given))

    def hooked(module):
        registry = module.HookRegistry
        apply = inspect.getattr_static(registry, "apply_hooks").__func__

        def apply_then_wrap(cls, *args, **kwargs):
            result = apply(cls, *args, **kwargs)
            recorder.wrap()
            return result

        registry.apply_hooks = classmethod(apply_then_wrap)

    sys.meta_path.insert(0, After(HOOKS, hooked))
    return recorder
