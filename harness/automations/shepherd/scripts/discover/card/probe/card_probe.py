"""Loaded into each process of a server of the card check (sitecustomize.py beside this file). Once sglang has applied
its plugins' hooks, it wraps the sampled functions and AKLR's dispatcher and writes down, for each call of a sampled
function, which contracts were asked inside it and what they answered, and, where digests are asked for, a digest of
the tensors it was given and of what it handed back. It changes nothing that is computed.

PS_CARD_PROBE names a JSON file: {"targets": ["module.Class.method", ...], "out": directory, "env": [names], "digests": bool,
"window": a file, "limit": the calls of one function that are written down under one label, "collectives":
["module.Class.method", ...], "shadow": null or what follows}. The label is what the window file holds when the call is made ("" while there is none: the server is
starting), so that the driver can say which request a call belongs to. Each process writes calls-<pid>.jsonl into
"out": first what it wrapped, then one line a call. It also keeps comm-<pid>.json there, rewritten as it goes, with
its rank, what AKLR answered how often, how often each of "collectives" was entered among which ranks
("name@0,1,2,3"), inside a sampled function and at all, and the last one; and SIGUSR2 makes it write the Python stack of each of its threads to stacks-<pid>.txt. So a
server whose ranks no longer go in step can be asked where each of them is.

"shadow": {"dir": directory, "contracts": {target: the contracts compared in it}, "hand_back": [contracts], "every":
counted per request, function and set of input shapes, the first call is compared and after it one in this many, "calls":
how many of them at the most, "total": how many beyond the first ones in one process, "ranks": the ranks whose compared
calls are saved}. AKLR hands every call of a "hand_back" contract back, as it does with the contract
disabled, except while a compared call runs the first time: then the target's contracts are served. That call then
runs again on the same arguments and the engine gets this second result, so it goes on as the unpatched one would.
What the kernel was given, what the function returned each time, what the kernel filled and what served it are saved for
shadow.py to judge afterwards. Which calls are compared depends on their shapes and order alone, which the ranks of a
model share: every rank runs a compared call twice, saved or not, as a function with a collective in it needs them to.
"""

import ctypes
import faulthandler
import functools
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import os
import pkgutil
import signal
import sys
import threading
import time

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
    key, match, runnable = dispatcher.table.lookup(call)
    point = FastKeyCodec.from_contract(contract).to_point(key)
    args, attrs = {}, {}
    for name, value in call.items():
        if name in contract.outputs:
            continue
        if isinstance(value, torch.Tensor):
            # what an engine notes on a tensor, a layout it is in among them: the copy has to say the same
            noted = {k: v for k, v in vars(value).items() if isinstance(v, (bool, int, float, str))}
            attrs |= {name: noted} if noted else {}
            value = value.detach().to("cpu", copy=True).contiguous()
        args[name] = value
    shapes = {
        name: list(contract.dtype_storage_shape_of(name, point))
        for name in contract.tensors()
        if name in contract.outputs or isinstance(call.get(name), torch.Tensor)
    }
    return {
        "contract": contract.contract_id,
        "variant": point.layout_variant_name,
        "args": args | written,
        "attrs": attrs,
        "shapes": shapes,
        "match": list(match),
        "kernel": runnable.metadata.content_hash,
    }


def answer(method, result):
    """What the dispatcher answered: "served", or the reason it hands the call back for."""
    if type(result).__name__ == "FallbackReason":
        return str(result.value)
    return "served" if result is not None or method == "fallback_reason" else "nothing"


def shapes_of(value, found):
    """The shapes of the tensors in ``value``, in their places' order."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        found.append(tuple(value.shape))
    elif isinstance(value, dict):
        for key in sorted(value, key=repr):
            shapes_of(value[key], found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            shapes_of(item, found)
    return found


def joined():
    """torch.distributed once this process has joined, else None."""
    distributed = getattr(sys.modules.get("torch"), "distributed", None)
    if distributed is not None and distributed.is_available() and distributed.is_initialized():
        return distributed
    return None


def rank():
    distributed = joined()
    return distributed.get_rank() if distributed else 0


def members(args, kwargs):
    """The global ranks one call of a collective is among: those of the engine's group it is a method of, else of the
    process group it is given, else every rank; none where this process has joined no other."""
    if args and isinstance(getattr(args[0], "ranks", None), (list, tuple)):
        return sorted(args[0].ranks)
    if not (distributed := joined()):
        return []
    for value in (kwargs.get("group"), *args):
        if isinstance(value, distributed.ProcessGroup):
            return sorted(distributed.get_process_group_ranks(value))
    return list(range(distributed.get_world_size()))


class Recorder:
    def __init__(self, config):
        self.config = config
        self.calls = threading.local()
        self.lock = threading.Lock()
        self.counts = {}
        self.out = (None, None)  # (process id, file)
        self.wrapped = False
        self.disabled = None  # the dispatcher's answer for a contract that is off
        self.inside = False  # while a compared call runs, either time
        self.capture = None  # while it runs with AKLR: what the served kernels of its contracts were given
        self.taking = set()  # those contracts
        self.seen = {}  # {(request, target, shapes): calls made}
        self.taken = {}  # {(request, target, shapes): calls compared}
        self.further = 0  # compared calls that were not the first of their request and shapes
        self.saved = 0
        self.comm = {
            "served": {},
            "handed_back": {},
            "sampled": {},
            "collectives": {},
            "calls": {},
            "last": None,
        }
        self.state = (None, None)  # (process id, file descriptor)
        self.width = 8192  # of comm-<pid>.json, which only ever grows

    def noted(self):
        """Rewrite this process's comm-<pid>.json, in one write."""
        if self.state[0] != os.getpid():
            path = os.path.join(self.config["out"], f"comm-{os.getpid()}.json")
            self.state = (os.getpid(), os.open(path, os.O_WRONLY | os.O_CREAT, 0o644))
        said = json.dumps({"pid": os.getpid(), "rank": rank()} | self.comm).encode()
        # padded with blanks, so that a shorter state leaves nothing of a longer one behind
        self.width = max(self.width, len(said))
        os.pwrite(self.state[1], said.ljust(self.width), 0)

    def tally(self, table, key):
        with self.lock:
            self.comm[table][key] = self.comm[table].get(key, 0) + 1

    def counting(self, name, function):
        @functools.wraps(function)
        def counted(*args, **kwargs):
            among = f"{name}@{','.join(map(str, members(args, kwargs)))}"  # counted by the group it is among
            self.tally("collectives", among)
            if self.calls.__dict__.get("stack"):
                self.tally("sampled", among)
            last = {
                "name": among,
                "n": self.comm["collectives"][among],
                "shapes": shapes_of((args, kwargs), []),
            }
            self.comm["last"] = last | {"state": "entered", "at": time.time()}
            self.noted()
            state = "raised"  # one that raises has been left: no rank waits inside it
            try:
                result = function(*args, **kwargs)
                state = "returned"
            finally:
                self.comm["last"] = last | {"state": state, "at": time.time()}
                self.noted()
            return result

        return counted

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

    def chosen(self, request, name, args, kwargs):
        """Whether this call is one to compare; the same answer on every rank of a model. The judging is by request: the
        first call of a function at each set of input shapes in each one always is."""
        shadow = self.config["shadow"]
        key = (request, name, tuple(shapes_of((args, kwargs), [])))
        with self.lock:
            seen = self.seen.get(key, 0)
            self.seen[key] = seen + 1
            # not the first calls alone: a model that calls a function once a layer does so with the same shapes
            if seen % shadow["every"] or self.taken.get(key, 0) >= shadow["calls"]:
                return False
            if seen:
                if self.further >= shadow["total"]:
                    return False
                self.further += 1
            self.taken[key] = self.taken.get(key, 0) + 1
            return True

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
            if self.inside:  # a sampled function called inside a compared call
                return function(*args, **kwargs)
            window = self.window()
            number = self.next_call((window, name))
            # counted once the label is read: ranks of a group that have started as many calls have all read it
            self.tally("calls", name)
            self.noted()
            line = {"target": name, "window": window, "n": number, "rank": rank(), "asked": []}
            if (
                self.config.get("shadow")
                and window.startswith("s")
                and self.chosen(window.split(".", 1)[1], name, args, kwargs)
            ):
                return self.shadowed(line, function, args, kwargs)
            if number >= self.config["limit"]:
                return function(*args, **kwargs)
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
        self.inside, theirs, captured = True, None, []
        try:
            self.capture, self.taking = [], set(self.config["shadow"]["contracts"][line["target"]])
            try:
                theirs = held(function(*args, **kwargs))
            except Exception as error:  # noqa: BLE001  the engine goes on with its own result below
                line["raised"] = f"{type(error).__name__}: {error}"[:300]
            finally:
                captured, self.capture = self.capture, None
                stack.pop()
            result = function(*args, **kwargs)
        finally:
            self.inside = False
        line["served"] = len(captured)
        try:
            if theirs is not None and len(captured) == 1 and captured[0] is not None:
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
            shadow, capturing, saving, written = self.config.get("shadow"), False, False, {}
            if shadow:
                contract_id = dispatcher.contract.contract_id
                capturing = self.capture is not None and contract_id in self.taking
                if contract_id in shadow["hand_back"] and not capturing:
                    return self.disabled  # as the dispatcher of a disabled contract answers all three
                saving = capturing and method == "dispatch" and rank() in shadow["ranks"]
                if saving:
                    names = dispatcher.contract.mutable_inputs
                    written = {n: call[n].detach().to("cpu", copy=True) for n in names if n in call}
            result = real(dispatcher, call)
            if capturing and method == "dispatch" and answer(method, result) == "served":
                said = None  # a rank that saves nothing counts the call
                if saving:
                    filled = result if isinstance(result, tuple) else (result,)
                    said = snapshot(dispatcher, call, written)
                    said["filled"] = [None if one is None else held(one)[0] for one in filled]
                self.capture.append(said)
            if method == "dispatch":
                taken = answer(method, result) == "served"
                self.tally("served" if taken else "handed_back", dispatcher.contract.contract_id)
                self.noted()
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
        for name in self.config["collectives"]:
            try:
                parent_name, _, attribute = name.rpartition(".")
                parent = pkgutil.resolve_name(parent_name)
                setattr(parent, attribute, self.counting(name, getattr(parent, attribute)))
                done.append(name)
            except Exception as error:  # noqa: BLE001
                missing[name] = f"{type(error).__name__}: {error}"[:300]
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


def keep_environment(config):
    """Write env-<pid>.json: what this process was started with, of the names in "env" and AKLR's own. Read now, before
    the engine names its processes, which writes over the memory /proc/<pid>/environ is read from."""
    asked = config.get("env") or []
    held = {name: value for name, value in os.environ.items() if name in asked or name.startswith("AKLR_")}
    path = os.path.join(config["out"], f"env-{os.getpid()}.json")
    with open(f"{path}.part", "w") as out:
        json.dump(held, out)
    os.replace(f"{path}.part", path)


def start(config_file):
    with open(config_file) as given:
        recorder = Recorder(json.load(given))
    # before anything can hang: the driver signals the processes that left this file, and no other, and looks for the
    # record below of each of them, so that one whose record failed is seen
    stacks = open(os.path.join(recorder.config["out"], f"stacks-{os.getpid()}.txt"), "a")
    faulthandler.register(signal.SIGUSR2, file=stacks, all_threads=True, chain=False)
    try:
        keep_environment(recorder.config)
    except Exception as error:  # noqa: BLE001  the calls are watched all the same
        print(f"card probe left no environment: {type(error).__name__}: {error}", file=sys.stderr, flush=True)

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
