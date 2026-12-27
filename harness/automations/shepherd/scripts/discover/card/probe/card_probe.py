"""Loaded into each process of a server of the card check (sitecustomize.py beside this file). Once sglang has applied
its plugins' hooks, it wraps the sampled functions and AKLR's dispatcher and writes down, for each call of a sampled
function, which contracts were asked inside it and what they answered, and, where digests are asked for, a digest of
the tensors it was given and of what it handed back. It changes nothing that is computed.

PS_CARD_PROBE names a JSON file: {"targets": ["module.Class.method", ...], "out": directory, "digests": bool,
"window": a file, "limit": the calls of one function that are written down under one label}. The label is what the
window file holds when the call is made ("" while there is none: the server is starting), so that the driver can say
which request a call belongs to. Each process writes calls-<pid>.jsonl into "out": first what it wrapped, then one
line a call.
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
            window = self.window()
            number = self.next_call((window, name))
            if number >= self.config["limit"]:
                return function(*args, **kwargs)
            line = {"target": name, "window": window, "n": number, "rank": rank(), "asked": []}
            if self.config["digests"]:
                self.digested(line, "in", (args, kwargs))
            held = self.calls.__dict__.setdefault("stack", [])
            held.append(line)
            try:
                result = function(*args, **kwargs)
                if self.config["digests"]:
                    self.digested(line, "out", result)
                return result
            except BaseException as error:
                line["raised"] = f"{type(error).__name__}: {error}"[:300]
                raise
            finally:
                held.pop()
                self.write(line)

        return recorded

    def watching(self, method, real):
        @functools.wraps(real)
        def asked(dispatcher, call):
            result = real(dispatcher, call)
            if held := self.calls.__dict__.get("stack"):
                said = [dispatcher.contract.contract_id, method, answer(method, result)]
                if said not in held[-1]["asked"]:
                    held[-1]["asked"].append(said)
            return result

        return asked

    def wrap(self):
        if self.wrapped:
            return
        self.wrapped = True
        done, missing = [], {}
        try:
            dispatcher = importlib.import_module(DISPATCHER).KernelDispatcher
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
