"""Whether the numbers of a patched call match the engine's, with no card.

The check traces the engine's function and the patched one on fake tensors. A ``Tape`` keeps the operators each one
ran, and each op the patched one asked of AKLR as one node. Both records are then run again on real CPU tensors,
a node of AKLR's running the contract's Reference in the place of a kernel, and what the two hand back is compared
under the contract's own error bound. Where the engine's function cannot run on a CPU (it launches a kernel of its
own), the patched one is compared with the Reference of the call as the question states it.

This says nothing about a kernel: it says the route hands AKLR the right arguments and does with the result what
the engine would.
"""

import hashlib

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map

# the largest product of the distinct sizes of a call's tensors that is replayed at the sampled shapes
BUDGET = 3 * 10**11


class Unreplayable(Exception):
    """This record cannot be run on a CPU."""


class Tape(TorchDispatchMode):
    """The operators one call ran, in order, and the calls it made of AKLR."""

    def __init__(self):
        super().__init__()
        self.nodes, self.paused, self.asked_to_serve = [], 0, False
        self.launched = []  # engine kernels the call launched, which this record does not hold

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if not self.paused:
            self.nodes.append(("op", func, args, kwargs or {}, out))
        return out


# the tape of the call being traced, if any: the dispatcher's wrapper writes AKLR's calls into it
CURRENT = []


class paused:
    """What runs within is AKLR's own work, not the call's."""

    def __enter__(self):
        for tape in CURRENT:
            tape.paused += 1

    def __exit__(self, *exc):
        for tape in CURRENT:
            tape.paused -= 1


def asked(contract, method, call_args, result, point):
    """One call the route made of AKLR that AKLR took."""
    for tape in CURRENT:
        if method == "dispatch":
            tape.nodes.append(("aklr", contract, dict(call_args), result, point))
        else:
            tape.asked_to_serve = True


def seeded(name):
    return torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(name.encode()).digest()[:7], "big"))


def real_like(fake, name):
    """A CPU tensor of the shape, dtype and strides of ``fake`` whose values show a wrong wiring: none symmetric,
    the first slice zero, the next tiny, the third large."""
    shape, dtype, generator = tuple(fake.shape), fake.dtype, seeded(name)
    if dtype == torch.bool:
        values = torch.rand(shape, generator=generator) < 0.5
    elif dtype.is_floating_point or dtype.is_complex:
        values = torch.randn(shape, generator=generator, dtype=torch.float32) + 0.1
        if values.dim() and values.shape[0] >= 4:
            values[0] = 0
            values[1] *= 1e-9
            values[2] *= 8
    else:
        high = max(2, min([n for n in shape if n > 1] or [2]))
        values = torch.randint(0, min(high, 127), shape, generator=generator)
    if fake.is_contiguous() or not all(n > 0 for n in shape):
        return values.to(dtype)
    stride = fake.stride()
    storage = torch.zeros(1 + sum((n - 1) * step for n, step in zip(shape, stride)), dtype=dtype)
    view = storage.as_strided(shape, stride)
    view.copy_(values)
    return view


# operators a card has and a CPU has not: the same operator on the operands converted to the type it accumulates in
ACCUMULATING = ("aten.mm.dtype", "aten.bmm.dtype", "aten.mv.dtype", "aten.matmul.dtype")


def run_operator(func, args, kwargs):
    if str(func) not in ACCUMULATING:
        return func(*args, **kwargs)
    given = [*args, *kwargs.values()]
    wide = next(x for x in given if isinstance(x, torch.dtype))
    operands = [x for x in given if isinstance(x, torch.Tensor)]
    if any(x.is_floating_point() and torch.finfo(x.dtype).eps < torch.finfo(wide).eps for x in operands):
        raise Unreplayable(f"{func} accumulates in less than its operands hold")
    plain = getattr(torch.ops.aten, str(func).split(".")[1])
    return plain(*(x.to(wide) for x in operands))


def operands_written(func, args, kwargs):
    """The tensors an operator's schema says it writes, among what it was called with."""
    found = []
    for index, argument in enumerate(func._schema.arguments if hasattr(func, "_schema") else ()):
        if argument.alias_info is None or not argument.alias_info.is_write:
            continue
        given = args[index] if index < len(args) else kwargs.get(argument.name)
        found += [x for x in tree_flatten(given)[0] if isinstance(x, torch.Tensor)]
    return found


def replay(tape, inputs, perturb=None):
    """(real tensor by id of the fake one, the real inputs by name, the names written to) after the record of ``tape``
    ran on the CPU. ``inputs`` is {name: fake tensor}. ``perturb``: the index of the node of AKLR's whose outputs get
    noise. A name is written to where an operator writes its memory, whether or not that changes a value."""
    env, real, memory, touched = {}, {}, {}, set()
    for name, fake in inputs.items():
        real[name] = real_like(fake, name)
        env[id(fake)] = real[name]
        if real[name].numel():
            memory.setdefault(real[name].untyped_storage().data_ptr(), set()).add(name)

    def writes(tensors):
        for tensor in tensors:
            if tensor.numel():
                touched.update(memory.get(tensor.untyped_storage().data_ptr(), ()))

    def value(x):
        if isinstance(x, torch.Tensor):
            if id(x) not in env:
                raise Unreplayable(f"a tensor made outside the call is used, {tuple(x.shape)} {x.dtype}")
            return env[id(x)]
        if isinstance(x, torch.device):
            return torch.device("cpu")
        return x

    def bind(fake, got):
        fakes, got = tree_flatten(fake)[0], tree_flatten(got)[0]
        for one, value_of in zip(fakes, got):
            if isinstance(one, torch.Tensor):
                env[id(one)] = value_of

    for index, node in enumerate(tape.nodes):
        try:
            if node[0] == "op":
                _, func, args, kwargs, out = node
                given, named = tree_map(value, args), tree_map(value, kwargs)
                got = run_operator(func, given, named)
                writes(operands_written(func, given, named))
                if "empty" in str(func):
                    # memory nothing has written: it shows where it reaches a result
                    for made in tree_flatten(got)[0]:
                        if isinstance(made, torch.Tensor) and made.is_floating_point():
                            made.fill_(float("nan"))
                bind(out, got)
            else:
                _, contract, call, out, _ = node
                writes(run_reference(contract, call, out, env, value, index == perturb))
        except Unreplayable as e:
            raise Unreplayable(f"{e}, at {node[1] if node[0] == 'op' else node[1].contract_id}"[:240]) from e
        except SystemExit:
            raise
        except BaseException as e:  # noqa: BLE001
            said = f"{type(e).__name__}: {e}".splitlines()[0]
            what = str(node[1]) if node[0] == "op" else f"the Reference of {node[1].contract_id}"
            raise Unreplayable(f"{what} does not run on a CPU: {said}"[:240]) from e
    return env, real, touched


def reference_of(contract, call):
    if contract.ranks is not None:
        raise Unreplayable("the op needs every rank's call")
    return contract.reference.reference(**call)


def run_reference(contract, call_args, out, env, value, noisy):
    """What a kernel of ``contract`` would write, as its Reference computes it. The tensors written."""
    if not isinstance(out, (torch.Tensor, tuple, list)):
        return []  # the dispatcher handed the call back
    call = {k: value(v) for k, v in call_args.items()}
    expected = reference_of(contract, call)
    if noisy:
        expected = {
            name: noise(tensor, name) if tensor.is_floating_point() else tensor + 1
            for name, tensor in expected.items()
        }
    leaves = [out] if isinstance(out, torch.Tensor) else list(out)
    for name, leaf in zip(contract.outputs, leaves):
        want = expected[name]
        if id(leaf) in env:
            env[id(leaf)].copy_(want)
        else:
            env[id(leaf)] = want.to(leaf.dtype).reshape(leaf.shape).clone()
    for name in contract.mutable_inputs:
        env[id(call_args[name])].copy_(expected[name])
    return [env[id(leaf)] for leaf in leaves] + [env[id(call_args[name])] for name in contract.mutable_inputs]


def noise(tensor, name):
    scale = tensor.float().nan_to_num().std().item() if tensor.numel() > 1 else 1.0
    return (tensor.float() + (scale + 1.0) * torch.randn(tensor.shape, generator=seeded(name))).to(
        tensor.dtype
    )


def results_of(env, returned, real, inputs, touched=()):
    """(the tensors a call handed back, by place; the names of the inputs it wrote: ``touched``, and those whose values
    are no longer what they were)."""
    leaves = {}
    for index, fake in enumerate(tree_flatten(returned)[0]):
        if not isinstance(fake, torch.Tensor):
            continue
        if id(fake) not in env:
            raise Unreplayable("the call hands back a tensor made outside it")
        leaves[index] = env[id(fake)]
    written = []
    for name, fake in inputs.items():
        before = real_like(fake, name)
        if name in touched or not torch.equal(before, real[name]):
            written.append(name)
    return leaves, written


def never_written(tensor):
    return tensor.is_floating_point() and tensor.numel() > 0 and bool(tensor.isnan().all())


def bound_of(contract, point, place):
    """The contract's error bound for the call at ``point`` of the output at ``place`` among its results."""
    names = list(contract.outputs)
    name = names[place] if isinstance(place, int) and place < len(names) else names[0]
    spec = contract.outputs[name]
    if point is not None:
        absent = contract.absent_axes(point.attrs)
        var = {n for n in contract.var_axes if n not in absent}
        pinned = {k: v for k, v in contract.domain.symbols(point).items() if k not in var}
        spec = spec.narrow(point.attrs, point.dtypes[name], pinned)
    return spec.error_bounds[0][1]


def compare(contract, point, got, expected):
    """None when each result of ``got`` is within the contract's bound of ``expected``'s, else how one is not."""
    if set(got) != set(expected):
        return f"the results are {sorted(map(str, got))} against {sorted(map(str, expected))}"
    for place in sorted(got, key=str):
        a, y = got[place], expected[place]
        if a.shape != y.shape or a.dtype != y.dtype:
            return f"result {place} is {tuple(a.shape)} {a.dtype} against {tuple(y.shape)} {y.dtype}"
        if not a.is_floating_point():
            if not torch.equal(a, y):
                return f"result {place} differs"
            continue
        passed, detail = bound_of(contract, point, place).compare(a, y)
        if not passed:
            return f"result {place}: {detail}"
    return None


VIEW_OPS = (
    "view",
    "_reshape_alias",
    "reshape",
    "permute",
    "transpose",
    "t",
    "expand",
    "unsqueeze",
    "squeeze",
)
VIEW_OPS += ("slice", "select", "narrow", "split", "split_with_sizes", "unbind", "chunk", "detach", "alias")
VIEW_OPS += ("clone", "contiguous")


def narrowed(tape, inputs):
    """The conversions of an argument, or of a view of one, to a type that holds less."""
    root = {id(fake): name for name, fake in inputs.items()}
    found = set()

    def holds_less(source, target):
        if not source.is_floating_point:
            return False
        if not target.is_floating_point:
            return target != torch.bool
        a, b = torch.finfo(source), torch.finfo(target)
        return b.eps > a.eps or b.max < a.max

    for node in tape.nodes:
        if node[0] != "op":
            continue
        _, func, args, kwargs, out = node
        given = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]
        made = [x for x in tree_flatten(out)[0] if isinstance(x, torch.Tensor)]
        name = str(func).split(".")[1] if str(func).startswith("aten.") else str(func)
        if name == "copy_" and len(given) >= 2:
            source, target = given[1], given[0]
        elif name in ("to", "_to_copy", "_to_dtype") and given and made:
            source, target = given[0], made[0]
        else:
            if name in VIEW_OPS and given and id(given[0]) in root:
                for one in made:
                    root.setdefault(id(one), root[id(given[0])])
            continue
        if id(source) in root:
            if holds_less(source.dtype, target.dtype):
                found.add(f"{root[id(source)]}: {source.dtype} to {target.dtype}".replace("torch.", ""))
            else:
                root.setdefault(id(target), root[id(source)])
    return found


def equal_bits(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(((a == b) | (a.isnan() & b.isnan())).all()) if a.is_floating_point() else torch.equal(a, b)


class Run:
    """One traced call: its record, its arguments by name, and what it handed back."""

    def __init__(self, tape, inputs, returned, error=None):
        self.tape, self.inputs, self.returned, self.error = tape, inputs, returned, error

    def replayed(self, perturb=None):
        """(what the caller ends with, by place or written argument; the names written; the arguments)."""
        env, real, touched = replay(self.tape, self.inputs, perturb)
        results, written = results_of(env, self.returned, real, self.inputs, touched)
        results |= {f"after {name}": real[name] for name in written}
        return results, written, real

    def used(self):
        """Whether what each of AKLR's calls writes reaches what the caller gets; None without such a call."""
        nodes = [i for i, node in enumerate(self.tape.nodes) if node[0] == "aklr"]
        if not nodes:
            return None
        plain = self.replayed()[0]
        for index in nodes:
            other = self.replayed(index)[0]
            if set(other) == set(plain) and all(equal_bits(plain[k], other[k]) for k in plain):
                return False
        return True


def floats_of(tape):
    """The float constants the operators of a record were given."""
    return {
        x
        for node in tape.nodes
        if node[0] == "op"
        for x in tree_flatten((node[2], node[3]))[0]
        if isinstance(x, float)
    }


def stated_call(params, real, path_of, sampled=None):
    """The keyword arguments of the Reference as the question states them over the arguments ``real``, or None
    where a statement is not one this reads. ``sampled``: {a sampled argument's name: its shape}."""
    call = {}
    for name, said in (params or {}).items():
        if isinstance(said, dict) and set(said) == {"value"}:
            call[name] = said["value"]
        elif not isinstance(said, str):
            call[name] = said
        elif isinstance(getattr(torch, said.removeprefix("torch."), None), torch.dtype):
            call[name] = getattr(torch, said.removeprefix("torch."))
        elif found := path_of(said):
            root, attributes, turned = found
            tensor = real.get(".".join([root, *attributes]))
            if tensor is None and said in (sampled or {}):
                # an object built for the check holds it as an attribute: the one of that name and sampled shape
                held = [t for n, t in real.items() if n.endswith(f".{root}")]
                held = [t for t in held if tuple((t.mT if turned else t).shape) == sampled[said]]
                if len(held) != 1:
                    return None
                tensor = held[0]
            if tensor is not None:
                call[name] = tensor.mT if turned else tensor
            elif attributes or turned or any(n.split(".")[0] == root for n in real):
                return None
            else:
                call[name] = said
        else:
            return None
    return call or None


def stated_floats(params):
    for name, said in (params or {}).items():
        if isinstance(said, dict) and set(said) == {"value"}:
            said = said["value"]
        if isinstance(said, float):
            yield name, said


def constants_of(tape, contract_id):
    """The float constants AKLR was asked with, by parameter."""
    return [
        (name, value)
        for node in tape.nodes
        if node[0] == "aklr" and node[1].contract_id == contract_id
        for name, value in node[2].items()
        if isinstance(value, float)
    ]


def same_number(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def fixed_constants(contract_id, before, after):
    """The constants AKLR is given that stayed although the engine's own moved, from (the engine's run, the patched
    run) before and after the floats the call holds were changed: a route that wrote one out. A constant stayed where
    it was the engine's and the engine's no longer is, or where every constant the engine passes moved."""
    passed, passed_after = (floats_of(pair[0].tape) - {0.0, 1.0} for pair in (before, after))
    every_one_moved = bool(passed and passed_after) and not any(
        same_number(a, b) for a in passed for b in passed_after
    )
    given = dict(constants_of(before[1].tape, contract_id))
    return sorted(
        name
        for name, value in constants_of(after[1].tape, contract_id)
        if name in given
        and value not in (0.0, 1.0)
        and same_number(value, given[name])
        and (
            every_one_moved
            or any(same_number(value, x) for x in passed)
            and not any(same_number(value, x) for x in passed_after)
        )
    )


def judged(contract, native, patched, params, path_of, sampled=None):
    """What one pair of traced calls shows: {"reached", "against", "equal", "why", "writes", "result_used",
    "narrows", "cannot"}; ``equal`` is None where nothing could be compared, and ``why`` then says why, and
    ``cannot`` what kind of why, by the keys of verdict.py's ``CANNOT``."""
    made = [n for n in patched.tape.nodes if n[0] == "aklr" and n[1].contract_id == contract.contract_id]
    point = made[0][4] if made else None
    seen = {
        "reached": bool(made),
        "against": None,
        "equal": None,
        "why": None,
        "cannot": None,
        "writes": [],
        "result_used": None,
        "narrows": sorted(narrowed(patched.tape, patched.inputs) - narrowed(native.tape, native.inputs)),
        "engine_not_run": None,  # why the engine's own function could not be the other side
    }
    # ``serving`` with no dispatch of the op is a route that launches the kernel itself; before a dispatch it only
    # asks whether there is one
    if patched.tape.launched or (patched.tape.asked_to_serve and not made):
        why = "a kernel is launched beside AKLR's dispatch, which no Reference stands for"
        return seen | {"why": why, "cannot": "no_reference"}
    if patched.error:
        return seen | {"why": f"the patched call raises here: {patched.error}"}
    why_not_native = None
    try:
        if native.error:
            raise Unreplayable(f"the engine's function raises here: {native.error}")
        if native.tape.launched:
            raise Unreplayable(f"the engine's function launches {native.tape.launched[0]}")
        expected, native_writes, _ = native.replayed()
        if any(never_written(t) for t in expected.values()):
            raise Unreplayable("the engine's function leaves memory no operator writes")
    except Unreplayable as e:
        expected, native_writes, why_not_native = None, None, str(e)
    try:
        got, writes, real = patched.replayed()
        seen["result_used"] = patched.used()
    except Unreplayable as e:
        return seen | {"why": f"the patched call cannot be run here: {e}", "cannot": "host"}
    if unwritten := [place for place, t in got.items() if never_written(t)]:
        why = f"result {unwritten[0]} of the patched call is written by no operator here"
        return seen | {"why": why, "cannot": "host"}
    if expected is not None:
        seen["against"] = "native"
        seen["writes"] = sorted(set(writes) - set(native_writes))
        why = compare(contract, point, got, expected)
        if why is None:
            known = floats_of(native.tape) | {said for _, said in stated_floats(params)} | {0.0, 1.0}
            for name, value in constants_of(patched.tape, contract.contract_id):
                if not any(same_number(value, other) for other in known):
                    return seen | {
                        "why": f"AKLR is given {name}={value!r}, which neither the engine's function nor the "
                        "question names, and the values here do not show its effect"
                    }
        return seen | {"equal": why is None, "why": why}
    # no engine's side to run: the call as the question states it
    # from here the engine's side does not run here, whatever else stands in the way
    seen |= {"against": "question", "engine_not_run": why_not_native, "cannot": "host"}
    stated_by, passed, own = dict(stated_floats(params)), floats_of(native.tape), {}
    for name, value in constants_of(patched.tape, contract.contract_id):
        if name not in stated_by or same_number(value, stated_by[name]):
            continue
        # the call at hand may hold a constant of its own, as an object built for the check does: the engine passes it
        engine_has_it = any(same_number(value, x) for x in passed)
        if engine_has_it and not any(same_number(stated_by[name], x) for x in passed):
            own[name] = value
            continue
        why = f"{name} is {value!r} where the question says {stated_by[name]!r}"
        return seen | {"equal": False, "why": why, "cannot": None}
    real = {name: real_like(fake, name) for name, fake in patched.inputs.items()}
    call = stated_call(params, real, path_of, sampled)
    if call is None:
        return seen | {
            "why": f"{why_not_native}; and the question does not state the call in a form read here"
        }
    call |= own
    try:
        stated = reference_of(contract, call)
    except Exception as e:  # noqa: BLE001
        said = f"{type(e).__name__}: {e}".splitlines()[0]
        return seen | {"why": f"{why_not_native}; and the question's call does not run: {said}"[:300]}
    returned = {k: v for k, v in got.items() if isinstance(k, int)}
    names = list(contract.outputs)
    if len(returned) != len(names):
        return seen | {
            "why": f"{why_not_native}; and the results cannot be matched to the contract's outputs"
        }
    expected = {place: stated[name].to(returned[place].dtype) for place, name in zip(sorted(returned), names)}
    if any(expected[k].shape != returned[k].shape for k in expected):
        return seen | {
            "why": f"{why_not_native}; and the question's call has other shapes than what is handed back"
        }
    buffers = {name for name in writes if any(name in str(said) for said in (params or {}).values())}
    seen["writes"] = sorted(set(writes) - buffers)
    why = compare(contract, point, returned, expected)
    return seen | {"equal": why is None, "why": why, "cannot": None}
