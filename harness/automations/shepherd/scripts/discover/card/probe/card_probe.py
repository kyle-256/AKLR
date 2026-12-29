"""Loaded into each process of a server of the card check (sitecustomize.py beside this file). Once sglang has applied
its plugins' hooks, it wraps the sampled functions and AKLR's dispatcher and writes down, for each call of a sampled
function, which contracts were asked inside it and what they answered, and, where digests are asked for, a digest of
the tensors it was given and of what it handed back. A function that hands back nothing wrote its result into its
arguments: its digest is of the tensors it changed, and those are left out of the digest of what it was given. The probe
changes nothing that is computed.

PS_CARD_PROBE names a JSON file: {"targets": ["module.Class.method", ...], "out": directory, "env": [names], "digests": bool,
"window": a file, "limit": the calls of one function that are written down under one label, "collectives":
["module.Class.method", ...], "shadow": null or what follows, "twice": null or {"every", "calls", "total"} as below}.
The label is what the window file holds when the call is made ("" while there is none: the server is starting), so that
the driver can say which request a call belongs to. Each process writes calls-<pid>.jsonl into
"out": first what it wrapped, then one line a call. It also keeps comm-<pid>.json there, rewritten as it goes, with
its rank, what AKLR answered how often, how often each of "collectives" was entered among which ranks
("name@0,1,2,3"), inside a sampled function and at all, and the last one; and SIGUSR2 makes it write the Python stack of each of its threads to stacks-<pid>.txt. So a
server whose ranks no longer go in step can be asked where each of them is.

"shadow": {"dir": directory, "contracts": {target: the contracts compared in it}, "hand_back": [contracts], "every":
counted per request, function and set of input shapes, the first call is compared and after it one in this many, "calls":
how many of them at the most, "total": how many beyond the first ones in one process, "ranks": the ranks whose compared
calls are saved}. AKLR hands every call of a "hand_back" contract back, as it does with the contract
disabled, except while a compared call runs the first time: then the target's contracts are served. That call then
runs again on the same arguments, every tensor the first run changed put back as it was, and the engine gets this second
result, so it goes on as the unpatched one would. What the kernel was given, what each run returned and what it left in
the arguments it wrote, what the kernel filled and what served it are saved for shadow.py to judge afterwards; so is
every argument the run with AKLR changed that the other did not and the contract does not have the kernel write. An
input of the op that the kernel wrote into although the contract does not have it, which only the dispatcher sees, is
named in the call's line ("wrote_input"). A call whose arguments are too large to keep a copy of (PUT_BACK_BYTES) is
not saved, and says so ("unsaved"). Which calls are compared depends on their shapes and order alone, which the ranks of
a model share: every rank runs a compared call the same number of times, saved or not, as a function with a collective
in it needs them to. Which of them are saved is each saving rank's own choice (save()).

A compared call is one of the engine's requests, never one of the probe's own. Before the run with AKLR it is run once
with every contract handed back, and everything that run wrote is put back: what the engine's own answer is before AKLR
runs and after it has to be the same bit for bit (line["alike"]), or AKLR's run left something behind.

"twice": the probe holds each target as it was before the plugins' hooks took it. A call chosen as above, among those
of the first pass and of the load segment, runs that function twice (line["alike"]: it answers the same inputs alike)
and then as the server has it, whose answer is held against it (line["same"]). Each run starts from the arguments as
they were given; the engine gets the last. A call that cannot be run so says why (line["uncompared"]).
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
PUT_BACK_BYTES = 4 << 30  # of the tensor arguments of one compared call: a copy of them is kept while it runs
# what one server's saved calls may take on the machine's disk until shadow.py has read them, and the part of it that
# is held back for shapes of which no call is saved yet
KEPT_BYTES, FIRST_BYTES = 60 << 30, 12 << 30
# the load segment comes last: the requests before it take at most half of KEPT_BYTES, and at most SERIAL_SAVED of the
# MOST_SAVED calls a server saves, which shadow.py has one by one to read and compare in the time it is given
MOST_SAVED, SERIAL_SAVED = 24, 18
PIECE_BYTES = 16 << 20  # a large tensor is saved in pieces of this size, each once by its content
# a second call of a request and shape is saved only where it adds this much or less
CHEAP_BYTES = 1 << 30
INPUTS_LOOKED = 8  # served calls of a contract whose read-only inputs are held against what they were


def as_bytes(tensor):
    import torch

    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def tensor_digest(value):
    """The hash of one tensor's shape, type and bytes."""
    one = hashlib.blake2b(f"tensor {list(value.shape)} {value.dtype};".encode(), digest_size=16)
    flat = as_bytes(value)
    if flat.numel():  # the bytes where they are: no copy, and no numpy asked for
        one.update((ctypes.c_char * flat.numel()).from_address(flat.data_ptr()))
    return one


def digest(value, each=None):
    """(digest, shapes of the tensors) of the tensors and plain values in ``value``, their places included. An object
    of another kind counts by its type alone. ``each``: gets (tensor, its tensor_digest in hex) of every tensor."""
    import torch

    held, shapes = hashlib.blake2b(digest_size=16), []

    def add(value):
        if isinstance(value, torch.Tensor):
            shapes.append(list(value.shape))
            one = tensor_digest(value)
            held.update(one.digest())
            if each is not None:
                each.append((value, one.hexdigest()))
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
    add = None  # it calls itself, a cycle: left standing, it holds the tensors of each until a gc run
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


def once(*lists):
    """Make the equal tensors of ``lists`` one tensor, which torch.save writes once; the bytes of those left."""
    import torch

    kept = []
    for values in lists:
        for index, one in enumerate(values):
            if one is None:
                continue
            for other in kept:
                if (other.shape, other.dtype) == (one.shape, one.dtype) and torch.equal(
                    as_bytes(other), as_bytes(one)
                ):
                    values[index] = other
                    break
            else:
                kept.append(one)
    return sum(tensor.numel() * tensor.element_size() for tensor in kept)


def copied(tensor):
    return tensor.detach().to("cpu", copy=True).contiguous()


def pieces(tensor):
    """(the bytes of a CPU tensor, [(digest, start, size)] of them in pieces of PIECE_BYTES)."""
    flat, found = as_bytes(tensor), []
    for start in range(0, flat.numel(), PIECE_BYTES):
        size = min(PIECE_BYTES, flat.numel() - start)
        view = (ctypes.c_char * size).from_address(flat.data_ptr() + start)
        found.append((hashlib.sha256(view).hexdigest(), start, size))
    return flat, found


def without(value, written):
    """``value`` with each tensor of ``written`` ({id: tensor}) as its shape and type alone."""
    if id(value) in written:
        return f"written {list(value.shape)} {value.dtype}"
    if isinstance(value, dict):
        return {key: without(one, written) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [without(one, written) for one in value]
    return value


def tensors_of(function, args, kwargs):
    """[(tensor, the argument it is or is in)] of a call's arguments, each tensor once."""
    import torch

    try:
        names = list(inspect.signature(function).parameters)
    except (TypeError, ValueError):
        names = []
    found = {}

    def add(value, place):
        if isinstance(value, torch.Tensor):
            found.setdefault(id(value), (value, place))
        elif isinstance(value, dict):
            for key in sorted(value, key=repr):
                add(value[key], f"{place}[{key!r}]")
        elif isinstance(value, (list, tuple)):
            for index, one in enumerate(value):
                add(one, f"{place}[{index}]")

    for index, value in enumerate(args):
        add(value, names[index] if index < len(names) else f"argument {index}")
    for name, value in kwargs.items():
        add(value, name)
    add = None  # as in digest(): the engine counts on the memory of these tensors once a call is over
    return list(found.values())


def memory_of(function, value):
    """{(address, size)} of the tensors in ``value``: where they are, without holding on to them."""
    return {(tensor.data_ptr(), tensor.numel()) for tensor, _ in tensors_of(function, (value,), {})}


class Arguments:
    """The tensors one call was given, each kept as it was: what a run of the call changed is read off and put back."""

    def __init__(self, function, args, kwargs):
        self.given, self.before, self.why = tensors_of(function, args, kwargs), [], None
        size = sum(tensor.numel() * tensor.element_size() for tensor, _ in self.given)
        if size > PUT_BACK_BYTES:
            self.why = f"its tensor arguments are {size >> 20} MiB: too large to keep a copy of"
            return
        try:
            self.before = [copied(tensor) for tensor, _ in self.given]
        except Exception as error:  # noqa: BLE001
            self.why = f"an argument could not be copied: {type(error).__name__}: {error}"[:300]

    def changed(self):
        """{index: a copy of what is there now} of the tensors that are not as they were."""
        import torch

        found = {}
        for index, was in enumerate(self.before):
            now = copied(self.given[index][0])
            if now.shape != was.shape or not torch.equal(as_bytes(now), as_bytes(was)):
                found[index] = now
        return found

    def put_back(self, changed):
        import torch

        with torch.no_grad():
            for index in changed:
                self.given[index][0].copy_(self.before[index])

    def left_behind(self, first, returned, result, written_by_contract):
        """(what each of the two runs returned and left in its arguments, the arguments only the first run wrote of
        those the contract does not have the kernel write). ``first``: what the first run changed; ``returned``,
        ``result``: the memory_of() what each run returned."""
        second = self.changed()
        handed = returned & result
        # an argument that both runs hand back is compared as what was returned; where only one does, the other may
        # have left it unfilled, so it is compared as an argument too
        own = {i for i, (tensor, _) in enumerate(self.given) if (tensor.data_ptr(), tensor.numel()) in handed}
        both = sorted({*first, *second} - own)
        stray = [
            self.given[i][1]
            for i in sorted(set(first) - set(second) - own)
            if self.given[i][0].untyped_storage().data_ptr() not in written_by_contract
        ]
        return [[run.get(i, self.before[i]) for i in both] for run in (first, second)], stray


def ran(arguments, result):
    """(what one run of a call came to: what it returned and what it left in the arguments it changed; those)."""
    changed = arguments.changed()
    left = {index: tensor_digest(now).hexdigest() for index, now in changed.items()}
    return (digest(result)[0], left), changed


def resolved(name):
    """(what holds the target ``name``, its name there, what is there, the function in that)."""
    parent_name, _, attribute = name.rpartition(".")
    parent = pkgutil.resolve_name(parent_name)
    there = inspect.getattr_static(parent, attribute)
    if isinstance(there, (staticmethod, classmethod)):
        return parent, attribute, there, there.__func__
    return parent, attribute, there, getattr(parent, attribute)


def snapshot(dispatcher, call, before):
    """What a served kernel was given, and the Point that says how it is laid out. ``before``: its tensor arguments as
    they were before it ran."""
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
            value = before[name]
        args[name] = value
    shapes = {
        name: list(contract.dtype_storage_shape_of(name, point))
        for name in contract.tensors()
        if name in contract.outputs or isinstance(call.get(name), torch.Tensor)
    }
    return {
        "contract": contract.contract_id,
        "variant": point.layout_variant_name,
        "args": args,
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
        self.inside = False  # while a compared call runs, any of its times
        self.originals = {}  # {target: the engine's own function, as it was before the plugins' hooks}
        self.unkept = {}  # {target: why it is not held}
        self.capture = None  # while it runs with AKLR: what the served kernels of its contracts were given
        self.taking = set()  # those contracts
        self.seen = {}  # {(request, target, shapes): calls made}
        self.taken = {}  # {(request, target, shapes): calls compared}
        self.further = 0  # compared calls that were not the first of their request and shapes
        self.saved = 0
        self.kept = 0  # bytes of the saved calls
        self.kept_of = set()  # {(contract, kernel, match)} of them
        self.kept_in = set()  # {(request, (contract, kernel, match))} of them
        self.kept_where = set()  # the addresses their large arguments were at
        self.pieces = set()  # the digests of the pieces on the disk
        self.looked = {}  # {contract: served calls whose read-only inputs were looked at}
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
        shadow = self.config.get("shadow") or self.config["twice"]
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

    def compared_of(self, window):
        """The request whose calls under this label may be chosen for comparing, or None: where AKLR serves in turn,
        any request's; where the engine's function is run beside the server's, the first pass and the load segment."""
        if self.config.get("shadow"):
            return window.split(".", 1)[1] if window.startswith("s") else None
        if self.config.get("twice") and (window == "load" or window.startswith("s1.")):
            return window.split(".", 1)[-1]
        return None

    def keep(self):
        """Hold the targets as they are before the plugins' hooks take them."""
        for name in self.config["targets"] if self.config.get("twice") else ():
            try:
                self.originals.setdefault(name, resolved(name)[3])
            except Exception as error:  # noqa: BLE001
                self.unkept[name] = f"{type(error).__name__}: {error}"[:300]

    def alone(self, line, function, arguments, args, kwargs):
        """What one run of ``function`` on the call's arguments came to, everything it wrote there put back; or None,
        and line["uncompared"] says why."""
        if arguments.why:
            line["uncompared"] = arguments.why
            return None
        inside, self.inside = self.inside, True
        try:
            # the result is held no longer than this
            came, changed = ran(arguments, function(*args, **kwargs))
            arguments.put_back(changed)
            return came
        except Exception as error:  # noqa: BLE001  the engine's own call follows and says what it says
            line["uncompared"] = f"the engine's own function: {type(error).__name__}: {error}"[:300]
            try:
                arguments.put_back(arguments.changed())
            except Exception as again:  # noqa: BLE001
                arguments.why = f"what it wrote could not be put back: {type(again).__name__}: {again}"[:300]
            return None
        finally:
            self.inside = inside

    def twice(self, line, name, args, kwargs):
        """The engine's own function run twice on what the call was given: (the arguments, what it came to), or None."""
        if (original := self.originals.get(name)) is None:
            why = self.unkept.get(name, "no hook was applied")
            line["uncompared"] = f"the engine's own function was not held: {why}"
            return None
        arguments = Arguments(original, args, kwargs)
        first = self.alone(line, original, arguments, args, kwargs)
        second = None if first is None else self.alone(line, original, arguments, args, kwargs)
        if second is None:
            return None
        line["alike"] = first == second
        return arguments, second

    def digested(self, line, side, value, each=None):
        """A digest that cannot be taken is written down as such: the server's call goes on."""
        try:
            line[side], shapes = digest(value, each)
            line[f"{side}_shapes"] = shapes
        except Exception as error:  # noqa: BLE001
            line["undigested"] = f"{type(error).__name__}: {error}"[:300]

    def digested_writes(self, line, args, kwargs, before):
        """Of a call that returned nothing: "out" is of the tensors it changed, and "in" is without them, whose
        contents before the call say nothing where they are only written into. ``before``: (tensor, digest) of each."""
        try:
            written = {
                id(tensor): tensor for tensor, was in before if tensor_digest(tensor).hexdigest() != was
            }
        except Exception as error:  # noqa: BLE001
            line["undigested"] = f"{type(error).__name__}: {error}"[:300]
            return
        if written:
            self.digested(line, "in", without((args, kwargs), written))
            self.digested(line, "out", list(written.values()))
        else:
            self.digested(line, "out", None)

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
            request = self.compared_of(window)
            chosen = request is not None and self.chosen(request, name, args, kwargs)
            if chosen and self.config.get("shadow"):
                return self.shadowed(line, function, args, kwargs)
            if number >= self.config["limit"] and not chosen:
                return function(*args, **kwargs)
            before = []
            if self.config["digests"]:
                self.digested(line, "in", (args, kwargs), before)
            own = self.twice(line, name, args, kwargs) if chosen else None
            stack = self.calls.__dict__.setdefault("stack", [])
            stack.append(line)
            try:
                result = function(*args, **kwargs)
                if own is not None:
                    try:
                        line["same"] = ran(own[0], result)[0] == own[1]
                    except Exception as error:  # noqa: BLE001
                        line["uncompared"] = f"{type(error).__name__}: {error}"[:300]
                if self.config["digests"]:
                    if result is None:
                        self.digested_writes(line, args, kwargs, before)
                    else:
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
        self.inside, theirs, returned, captured, first = True, None, None, [], {}
        try:
            arguments = Arguments(function, args, kwargs)
            # every contract handed back: the engine's own answer to this call, before AKLR runs
            own = self.alone(line, function, arguments, args, kwargs)
            stack.append(line)
            self.capture, self.taking = [], set(self.config["shadow"]["contracts"][line["target"]])
            try:
                returned = function(*args, **kwargs)
                theirs = held(returned)
            except Exception as error:  # noqa: BLE001  the engine goes on with its own result below
                line["raised"] = f"{type(error).__name__}: {error}"[:300]
            finally:
                captured, self.capture = self.capture, None
                stack.pop()
            # the second run starts where the first did, whatever the first wrote
            if arguments.why is None:
                try:
                    first = arguments.changed()
                    arguments.put_back(first)
                except Exception as error:  # noqa: BLE001
                    why = f"what the first run changed could not be put back: {type(error).__name__}: {error}"
                    arguments.why = why[:300]
            # only where its results were: held on to, they would take device memory through the second run
            returned = memory_of(function, returned)
            result = function(*args, **kwargs)
            if own is not None:
                try:
                    line["alike"] = ran(arguments, result)[0] == own
                except Exception as error:  # noqa: BLE001
                    line["uncompared"] = f"{type(error).__name__}: {error}"[:300]
        finally:
            self.inside = False
        line["served"] = len(captured)
        if wrote := sorted({name for said in captured if said for name in said.pop("wrote", ())}):
            line["wrote_input"] = wrote
        # which kernels took it, for the judge to tell whether a question's own kernels served what was sent at once
        if taken := [
            [said["kernel"], repr(tuple(said["match"]))] for said in captured if said and "kernel" in said
        ]:
            line["served_by"] = taken
        try:
            if theirs is not None and len(captured) == 1 and captured[0] is not None:
                if arguments.why:
                    line["unsaved"] = arguments.why
                else:
                    handed = memory_of(function, result)
                    writes = set(captured[0].pop("writes"))
                    (left, own), stray = arguments.left_behind(first, returned, handed, writes)
                    self.save(line, captured[0], theirs + left, held(result) + own, stray)
        except Exception as error:  # noqa: BLE001
            line["unsaved"] = f"{type(error).__name__}: {error}"[:300]
        self.write(line)
        return result

    def save(self, line, given, theirs, native, stray):
        """One compared call as a file, named in line["saved"]; a large argument in pieces, each once by its content,
        so that a pool that changed here and there since it was last saved costs those pieces. What is saved is shared
        out over the requests: of each request one call of each shape, the load segment's half of the disk kept free
        for it, and further calls only where they cost little. A call left out so says line["capped"]; one of a shape
        none of which could be saved says why in line["unsaved"]."""
        import torch

        directory = self.config["shadow"]["dir"]
        request = line["window"].split(".", 1)[-1]
        shape = (given["contract"], given["kernel"], tuple(given["match"]))
        where = given.pop("where", ())
        first, new_request = shape not in self.kept_of, (request, shape) not in self.kept_in
        ranks = len(self.config["shadow"]["ranks"])  # every rank that saves has its share
        if first:
            limit, most = KEPT_BYTES, None
        elif request == "load":
            limit, most = KEPT_BYTES - FIRST_BYTES, MOST_SAVED
        else:
            limit, most = KEPT_BYTES // 2, SERIAL_SAVED
        # a second one of a request is looked at further only where its large arguments are where a saved one's were
        if most is not None and (self.saved >= most or not new_request and where not in self.kept_where):
            line["capped"] = True
            return
        size = once(given["filled"], theirs, native)
        large, new = {}, {}
        for name, value in given["args"].items():
            if not isinstance(value, torch.Tensor):
                continue
            if value.numel() * value.element_size() <= 1 << 20:
                size += value.numel() * value.element_size()
                continue
            flat, found = large[name] = pieces(value)
            new |= {key: (flat, start, length) for key, start, length in found if key not in self.pieces}
        size += sum(length for _, _, length in new.values())
        if not first and not new_request and size > CHEAP_BYTES:
            line["capped"] = True
            return
        if self.kept + size > limit // ranks:
            if first:
                line["unsaved"] = (
                    f"no call of its shape could be kept: a server's saved calls stop at {KEPT_BYTES >> 30} GiB"
                )
            else:
                line["capped"] = True
            return
        blobs = os.path.join(directory, "blobs")
        os.makedirs(blobs, exist_ok=True)
        for key, (flat, start, length) in new.items():
            path = os.path.join(blobs, f"{key}.bin")
            with open(f"{path}.{os.getpid()}", "wb") as file:
                file.write((ctypes.c_char * length).from_address(flat.data_ptr() + start))
            os.replace(f"{path}.{os.getpid()}", path)
            self.pieces.add(key)
            self.kept += length
        for name, (_, found) in large.items():
            value = given["args"][name]
            given["args"][name] = {
                "pieces": [key for key, _, _ in found],
                "dtype": str(value.dtype).removeprefix("torch."),
                "shape": list(value.shape),
            }
        self.saved += 1
        name = f"{os.getpid()}-{self.saved}.pt"
        who = {key: line[key] for key in ("target", "window", "n", "rank")}
        outcome = {"aklr": theirs, "native": native, "stray": stray}
        torch.save(given | who | outcome, os.path.join(directory, name))
        self.kept += os.path.getsize(os.path.join(directory, name))
        self.kept_of.add(shape)
        self.kept_in.add((request, shape))
        self.kept_where.add(where)
        line["saved"] = name

    def watching(self, method, real):
        @functools.wraps(real)
        def asked(dispatcher, call):
            shadow, capturing, saving, before = self.config.get("shadow"), False, False, {}
            if shadow:
                contract_id = dispatcher.contract.contract_id
                capturing = self.capture is not None and contract_id in self.taking
                if contract_id in shadow["hand_back"] and not capturing:
                    return self.disabled  # as the dispatcher of a disabled contract answers all three
                saving = capturing and method == "dispatch" and rank() in shadow["ranks"]
                if saving:
                    import torch

                    # as the kernel is given them: it may write into any of them
                    outputs = dispatcher.contract.outputs
                    before = {
                        n: copied(v)
                        for n, v in call.items()
                        if n not in outputs and isinstance(v, torch.Tensor)
                    }
            result = real(dispatcher, call)
            if capturing and method == "dispatch" and answer(method, result) == "served":
                said = None  # a rank that saves nothing counts the call
                if saving:
                    filled = result if isinstance(result, tuple) else (result,)
                    said = snapshot(dispatcher, call, before)
                    said["filled"] = [None if one is None else held(one)[0] for one in filled]
                    contract = dispatcher.contract
                    said["where"] = tuple(
                        v.data_ptr()
                        for n, v in call.items()
                        if n not in contract.outputs
                        and isinstance(v, torch.Tensor)
                        and v.numel() * v.element_size() > 1 << 20
                    )
                    # an input the contract does not have the kernel write, among them what hangs on the engine's
                    # objects and reaches the kernel as an argument: written into, the second run would read it
                    if self.looked.get(contract.contract_id, 0) < INPUTS_LOOKED:
                        self.looked[contract.contract_id] = self.looked.get(contract.contract_id, 0) + 1
                        said["wrote"] = [
                            n
                            for n, was in before.items()
                            if n not in contract.mutable_inputs
                            and not torch.equal(as_bytes(copied(call[n])), as_bytes(was))
                        ]
                    said["writes"] = [
                        call[n].untyped_storage().data_ptr()
                        for n in (*contract.outputs, *contract.mutable_inputs)
                        if isinstance(call.get(n), torch.Tensor)
                    ]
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
                parent, attribute, there, function = resolved(name)
                new = self.recording(name, function)
                if isinstance(there, (staticmethod, classmethod)):
                    new = type(there)(new)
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
            recorder.keep()
            result = apply(cls, *args, **kwargs)
            recorder.wrap()
            return result

        registry.apply_hooks = classmethod(apply_then_wrap)

    sys.meta_path.insert(0, After(HOOKS, hooked))
    return recorder
