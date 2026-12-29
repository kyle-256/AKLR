"""Whether the Baseline of a contract runs what the sample ran. Importing this runs nothing, so any program can hold a
contract to the same rule as the card-less check.

Both sides are read at one level, the operator nearest each kernel, and by one name, the one a profiler records
(without the overload). AITER routes some operators through a provider
(``aiter_routed::x``), one custom op whose body no dispatch mode sees into. ``open_routed``, called before AITER is
imported, has these run as plain functions while a check is on. What launched inside one has to be the same on both
sides, its name alone says nothing, and a check in which one ran whole is unchecked.

The Baseline is run without and with AITER's Python bodies. A pass that stops is said ("stopped"), and then nothing is
concluded from what was not seen: the check is unchecked where it would have said the two differ, and wherever a routed
op's insides were to be compared, since the pass that went deepest may be the one that stopped."""

import functools
import importlib.abc
import sys
import threading

if __package__:
    from . import built_call
else:  # beside the other files of the check inside the image
    import built_call

ROUTED = "aiter_routed::"
# AITER's guard is imported under both of these names, each a module with switches of its own; compiled ops take the first
GUARDS = ("torch_guard", "aiter.jit.utils.torch_guard")
# operators that only look at a tensor differently: not what computes
VIEWS = {
    f"aten::{n}"
    for n in (
        "t",
        "transpose",
        "view",
        "reshape",
        "permute",
        "contiguous",
        "to",
        "expand",
        "unsqueeze",
        "squeeze",
        "flatten",
        "detach",
        "_reshape_alias",
    )
}
# what a routed op calls that launches nothing, so no sample can name it
SILENT = (
    VIEWS
    | {
        f"aten::{n}"
        for n in (
            "empty",
            "empty_like",
            "empty_strided",
            "slice",
            "select",
            "narrow",
            "as_strided",
            "split",
            "split_with_sizes",
            "chunk",
            "unbind",
        )
    }
    | {"prim::device", "aiter::get_cu_num_custom_op", "aiter::get_gfx_custom_op"}
)
_state = threading.local()  # inside: the routed ops being run; absent or None while no check is on


def _opened(register):
    """AITER's registration of a routed op, with the body called directly while a check is on."""

    def either(op, native, routed, *args, **kwargs):
        whole = register(op, native, routed, *args, **kwargs) or routed
        name = ROUTED + op.replace(".", "_")

        @functools.wraps(routed)
        def call(*given, **named):
            inside = getattr(_state, "inside", None)
            if inside is None:
                return whole(*given, **named)
            inside.append(name)
            try:
                return routed(*given, **named)
            finally:
                inside.pop()

        call.__aiter_plugin_op__ = getattr(routed, "__aiter_plugin_op__", None)
        return call

    return either


class _Opening(importlib.abc.MetaPathFinder):
    """Takes the registration over as ``aiter.plugin`` is imported, before any op is registered with it."""

    def find_spec(self, name, path, target=None):
        if name != "aiter.plugin":
            return None
        # whichever would have found it, an editable one too
        later = sys.meta_path[sys.meta_path.index(self) + 1 :]
        found = (finder.find_spec(name, path, target) for finder in later if hasattr(finder, "find_spec"))
        spec = next((spec for spec in found if spec is not None), None)
        if spec is None or spec.loader is None:
            return spec
        run = spec.loader.exec_module

        def run_and_open(module):
            run(module)
            if hasattr(module, "_as_custom_op"):
                module._as_custom_op = _opened(module._as_custom_op)

        spec.loader.exec_module = run_and_open
        return spec


def open_routed():
    """Has AITER's routed ops show what they launch while a check is on. It does so only when called before AITER is
    imported; a routed op registered before stays whole and makes a check that reaches it unchecked."""
    if "aiter" not in sys.modules and not any(isinstance(finder, _Opening) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Opening())


def host_scalars_run(enabled):
    """A scalar an AITER op works out on the host, a padded size say, has no value to give on a fake tensor: while this
    is on the op's function runs and gives it. Returns what puts the switches back."""
    switched = []
    for name in GUARDS:
        switch = getattr(sys.modules.get(name), "run_host_scalar_ops_for_real", None)
        if switch is not None:
            switched.append((switch, switch(enabled)))

    def restore():
        for switch, previous in switched:
            switch(previous)

    return restore


def baseline_check(contract, call_args, sample):
    """Whether the contract's Baseline, which every kernel is compared with, runs what the sample ran. Only "same"
    allows kernel work: a kernel as accurate as another implementation may be less accurate than the engine's."""
    from torch.utils._python_dispatch import TorchDispatchMode

    ran = []  # (operator, the routed ops it ran inside)

    class Log(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = (func.name() if hasattr(func, "name") else str(func)).partition(".")[0]
            ran.append((name, tuple(getattr(_state, "inside", None) or ())))
            return func(*args, **(kwargs or {}))

    given = set(sample.get("ops") or []) - VIEWS
    wanted = sorted(op for op in given if not op.startswith(ROUTED))
    within = sample.get("within") or {}
    said = {"contract": contract.contract_id, "sample_ops": wanted}
    if sample.get("routed"):
        said["sample_routed"] = sample["routed"]
    # once as ops, once with their Python bodies run: what a card's profiler records is the outer op and the inner
    passes, failed = [], []
    for bodies in (False, True):
        previous = built_call.bodies_run(bodies)
        restore = host_scalars_run(bodies)
        ran.clear()
        _state.inside = []
        try:
            with Log():
                contract.baseline.baseline(**call_args)
            passes.append(list(ran))
        except SystemExit:
            raise
        except BaseException as e:  # noqa: BLE001
            failed.append(f"{type(e).__name__}: {e}")
        finally:
            _state.inside = None
            if previous is not None:
                built_call.bodies_run(previous)
            restore()
    if not passes:
        return said | {"status": "unchecked", "why": f"the Baseline cannot run here: {failed[0]}"[:200]}
    if failed:
        said["stopped"] = failed[0][:300]
    every = [seen for one in passes for seen in one]
    said["baseline_ops"] = sorted({op for op, _ in every if not op.startswith(ROUTED)} - VIEWS)
    whole = sorted({op for op, _ in every if op.startswith(ROUTED)})
    if whole:
        why = f"{', '.join(whole)} ran whole: what it launches cannot be seen"
        return said | {"status": "unchecked", "why": why}
    opened = {name for _, inside in every for name in inside}
    if opened:
        said["baseline_routed"] = sorted(opened)
    if failed and (inside_both := sorted(set(within) & opened)):
        why = f"a pass stopped with {said['stopped']}; what ran inside {', '.join(inside_both)} cannot be compared"
        return said | {"status": "unchecked", "why": why[:600]}
    wrong = []
    chains = sample.get("chains") or []
    missing = built_call.not_run(wanted, chains, {op for op, _ in every})
    if missing:
        wrong.append(f"the Baseline does not run {', '.join(missing)}")
    # inside a routed op the two sides are held to each other both ways: another branch of it is another computation
    for name in sorted(set(within) & opened):
        # the last pass that ran went deepest, and its operators are the ones nearest the kernels
        deepest = {op for op, inside in passes[-1] if name in inside} - SILENT
        seen = {op for op, inside in every if name in inside}
        lacking = built_call.not_run(sorted(set(within[name]) - VIEWS), chains, seen)
        # what a fake tensor shows in place of the operator a card ran inside it
        outer = {o for chain in chains if chain[0] in within[name] for o in chain[1:]}
        more = sorted(deepest - set(within[name]) - outer)
        if lacking:
            wrong.append(f"inside {name} the Baseline does not run {', '.join(lacking)}")
        if more:
            wrong.append(f"inside {name} the Baseline also runs {', '.join(more)}")
    if wrong and failed:
        why = f"a pass stopped with {said['stopped']}; as far as it was followed, {'; '.join(wrong)}"
        return said | {"status": "unchecked", "why": why[:600]}
    if wrong:
        return said | {"status": "differs", "why": "; ".join(wrong)}
    if not wanted or sample.get("launches_without_an_operator") or len(wanted) < len(given):
        return said | {
            "status": "unchecked",
            "why": "the sample names no operator for some of these launches",
        }
    return said | {"status": "same"}
