"""Judge the calls arm S saved: the errors of the kernel and of the engine against the contract's reference.

    python3 shadow.py --plan DIR --run RUNS/g0-S [--device cuda]

Run on the machine once that server has stopped, with the server's environment: the version it served is read from the
run's own directory. What a kernel was given is stored in its layout; the reference takes row-major, so each tensor is
put back first.

What the function returned with AKLR serving, and left in the arguments it wrote, is held to what it was without, as a
whole and for every call: a route that drops or adds a step after the op shows there and nowhere else. An argument only
the run with AKLR wrote, which the contract does not have the kernel write, is listed under "stray".

The engine's side of the numbers is what the function returned without AKLR. Where the function does more than the op
(a sum over the ranks after it, more layers after it), that is not the op's output: there the contract's Baseline is run
on the same inputs. The Baseline stands for the engine only where it is shown to run what the sample ran: of schema files
measure.py showed it, of a patch patch/baseline_check.py is asked here. Of a question that brings schema files, only the
calls those files served count.

shadow.json holds, of each question, the errors of both sides pooled over all compared calls, per request, and under
"calls" of every compared call by itself.

Writes shadow.json into the run's directory. A call that cannot be compared is counted with why, never as passed.
"""

import argparse
import ctypes
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SIDES = ("aklr", "native")


def decode(layout, stored, shape):
    """The row-major tensor of ``shape`` that ``layout`` stores as ``stored``. A layout moves elements and pads, so where
    each element went is read off by storing their numbers, some bits of them at a time, in elements of the same size;
    what reads the same whether zeros or ones were stored is padding."""
    import torch

    size = stored.element_size()
    kind, bits = {1: (torch.uint8, 8), 2: (torch.int16, 15), 4: (torch.int32, 31), 8: (torch.int64, 62)}[size]
    count = math.prod(shape)

    def encoded(values):
        return layout.encode(values.to(kind).reshape(tuple(shape))).contiguous().reshape(-1)

    numbers = torch.arange(count, dtype=torch.int64)
    holds = encoded(torch.zeros(count, dtype=torch.int64)) != encoded(torch.ones(count, dtype=torch.int64))
    places = 0
    for plane in range(max(1, -(-count.bit_length() // bits))):
        part = encoded((numbers >> (bits * plane)) & ((1 << bits) - 1))
        places = places + (part.to(torch.int64) << (bits * plane))
    if holds.numel() != stored.numel() or not torch.equal(places[holds].sort().values, numbers):
        raise ValueError(f"the {layout.kind} layout does more than move elements")
    raw = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]
    data = stored.cpu().contiguous().reshape(-1).view(raw)
    out = torch.empty(count, dtype=raw)
    out[places[holds]] = data[holds]
    return out.view(stored.dtype).reshape(tuple(shape))


def row_major(variant, name, value, shape):
    if variant.layout_of(name).kind == "row_major":
        return value
    return decode(variant.layout_of(name), value, shape)


def assembled(blobs, saved):
    """The tensor card_probe.py saved in pieces."""
    import torch

    dtype = getattr(torch, saved["dtype"])
    total = math.prod(saved["shape"]) * torch.empty(0, dtype=dtype).element_size()
    data, at = torch.empty(total, dtype=torch.uint8), 0
    for key in saved["pieces"]:
        with open(blobs / f"{key}.bin", "rb") as file:
            size = os.fstat(file.fileno()).st_size
            if at + size > total:
                raise ValueError("the saved pieces are more than the tensor")
            view = (ctypes.c_char * size).from_address(data.data_ptr() + at)
            if file.readinto(view) != size:
                raise ValueError("a saved piece is not whole")
        at += size
    if at != total:
        raise ValueError("the saved pieces are less than the tensor")
    return data.view(dtype).reshape(tuple(saved["shape"]))


def lead_of(dump):
    """The leading size of the call's first tensor, its batch where it has one, for whoever reads what was compared."""
    for value in dump["args"].values():
        shape = value["shape"] if isinstance(value, dict) else getattr(value, "shape", ())
        if len(shape):
            return int(shape[0])
    return None


def calls_of(contract, dump, blobs, held, device):
    """(the call as the kernel got it, the call with every tensor row-major) on ``device``. ``held``: the large tensors
    already read, by their content."""
    import torch

    variant = contract.layout_variants.by_name[dump["variant"]]
    kernel, plain = {}, {}
    for name, value in dump["args"].items():
        if isinstance(value, dict) and set(value) == {"pieces", "dtype", "shape"}:
            key = (*value["pieces"], value["dtype"], *value["shape"])
            if key not in held:
                held[key] = assembled(blobs, value)
            value = held[key]
        kernel[name] = plain[name] = value
        if isinstance(value, torch.Tensor):
            if name in dump["shapes"]:
                plain[name] = row_major(variant, name, value, dump["shapes"][name])
            plain[name] = plain[name].to(device)
            kernel[name] = value.to(device, copy=True)
            for key, noted in dump["attrs"].get(name, {}).items():
                setattr(kernel[name], key, noted)
    return kernel, plain


def outputs_of(tensors, reference, names, device):
    """What the function returned, as the op's outputs; ValueError where it returned something else."""
    if len(tensors) != len(names) or any(t.numel() != reference[n].numel() for t, n in zip(tensors, names)):
        raise ValueError("the function returns something else than the op's outputs")
    return {name: t.to(device).reshape(reference[name].shape) for t, name in zip(tensors, names)}


def same(first, second):
    import torch

    return len(first) == len(second) and all(
        a.dtype == b.dtype and a.numel() == b.numel() and torch.equal(a, b.reshape(a.shape))
        for a, b in zip(first, second)
    )


def apart(with_aklr, without):
    """(how far what the function returned is from itself, at worst; how many tensors were compared): the relative L2
    of a floating tensor, the share of the elements that differ of any other."""
    if [(t.shape, t.dtype) for t in with_aklr] != [(t.shape, t.dtype) for t in without]:
        return math.inf, 1
    worst, count = 0.0, 0
    for a, b in zip(with_aklr, without):
        if not b.numel():
            continue
        if b.is_floating_point():
            a, b = a.double(), b.double()
            off, size = (a - b).norm().item(), b.norm().item()
            far = off / size if size else (math.inf if off else 0.0)
        else:
            far = (a != b).double().mean().item()
        worst, count = max(worst, far if far == far else math.inf), count + 1
    return worst, count


def served_by(contract, registry, plan_dir, question):
    """{(kernel, match key)} of what the question's schema files serve."""
    from aklr.core.contract.fastkey import FastKeyCodec

    codec, found = FastKeyCodec.from_contract(contract), set()
    for name in question["schemas"]:
        schema = registry.parse_schema((plan_dir / "schemas" / name).read_bytes(), name)
        for workload in schema.workloads:
            key = codec.match_key(codec.to_fast_key(schema.point(workload.axes)))
            found.add((schema.kernel.content_hash, key))
    return found


def judged(question, dumps, run, plan_dir, device):
    """What the saved calls of one question say."""
    import torch
    from discover.patch import baseline_check
    from discover.supplement.compare import Pool, by_metric

    from aklr.core.contract.registry import ContractRegistry

    registry = ContractRegistry.default()
    contract = registry.get(question["contract"])
    entry = {"compared": 0, "others": 0, "why_not": {}, "past_bound": [], "unbounded": []}
    entry |= {"rulers": [], "glue": None, "glue_calls": 0, "stray": [], "calls": []}
    pools, own, ready, shown = {}, None, False, None
    for file, dump in dumps:
        held = {}  # of this call alone: what every call passed, kept, would fill the memory
        try:
            if contract.ranks is not None:
                raise ValueError("a collective op is not compared here")
            if question["kind"] == "schema":
                own = served_by(contract, registry, plan_dir, question) if own is None else own
                if (dump["kernel"], tuple(dump["match"])) not in own:
                    entry["others"] += 1
                    continue
            if dump["stray"]:  # listed whether or not the numbers of the call can be compared
                where = f"{file.name}: request {dump['window'].split('.', 1)[1]}, call {dump['n']}"
                entry["stray"].append(f"{where}: {', '.join(dump['stray'])}")
            kernel_call, call = calls_of(contract, dump, run / "dumps" / "blobs", held, device)
            filled = {n: t for n, t in zip(contract.outputs, dump["filled"]) if t is not None}
            names = list(filled)
            for name in contract.outputs:
                call[name] = None
                if name in contract.required_outputs:
                    call[name] = torch.empty(dump["shapes"][name], dtype=filled[name].dtype, device=device)
            reference = contract.reference.reference(**call)
            variant = contract.layout_variants.by_name[dump["variant"]]
            glue = apart(dump["aklr"], dump["native"])
            if same(dump["aklr"], list(filled.values())):
                ruler = "engine"
                got = {side: outputs_of(dump[side], reference, names, device) for side in SIDES}
            else:
                ruler = "baseline"
                if not ready:
                    contract.baseline.setup()
                    ready = True
                if question["kind"] == "patch":
                    if shown is None:  # a call of its own: a Baseline may write into what it is given
                        fresh = calls_of(contract, dump, run / "dumps" / "blobs", held, device)[0]
                        shown = baseline_check.baseline_check(contract, fresh, question["native"] or {})
                    if shown["status"] != "same":
                        why = shown.get("why") or shown["status"]
                        raise ValueError(f"the contract's Baseline is not shown to be the engine's: {why}")
                native = contract.baseline.baseline(**kernel_call)
                kernel_side = {
                    n: row_major(variant, n, t, dump["shapes"][n]).to(device).reshape(reference[n].shape)
                    for n, t in filled.items()
                }
                got = {
                    "aklr": kernel_side,
                    "native": {n: native[n].reshape(reference[n].shape) for n in names},
                }
            request = dump["window"].split(".", 1)[1]
            alone = {side: {name: Pool() for name in names} for side in SIDES}
            for side in SIDES:
                for name in names:
                    alone[side][name].add(got[side][name], reference[name])
            for scope in ("total", request):
                into = pools.setdefault(scope, {side: {} for side in SIDES})
                for side in SIDES:
                    for name in names:
                        into[side].setdefault(name, Pool()).add(got[side][name], reference[name])
        except Exception as error:  # noqa: BLE001  one call that cannot be compared does not end the others
            why = f"{type(error).__name__}: {error}"[:300]
            entry["why_not"][why] = entry["why_not"].get(why, 0) + 1
            continue
        entry["compared"] += 1
        errors = {side: by_metric(alone[side]) for side in SIDES}
        entry["calls"].append(
            {"file": file.name, "request": request, "n": dump["n"], "ruler": ruler, "errors": errors}
            | {"lead": lead_of(dump)}
        )
        entry["rulers"] = sorted({*entry["rulers"], ruler})
        entry["glue"] = max(glue[0], entry["glue"] or 0.0)
        entry["glue_calls"] += bool(glue[1])
        where = f"{file.name}: request {request}, call {dump['n']}"
        try:
            if failed := contract.reference.check(got["aklr"], reference, contract):
                entry["past_bound"].append(f"{where}: {failed}")
        except Exception as error:  # noqa: BLE001
            entry["unbounded"].append(f"{where}: {type(error).__name__}: {error}"[:300])
    if ready:
        contract.baseline.teardown()
    # of a schema question, the kernels and keys its files serve: a call another kernel took is not its own
    if own is not None:
        entry["own"] = sorted([kernel, repr(tuple(key))] for kernel, key in own)
    errors = {scope: {side: by_metric(one[side]) for side in SIDES} for scope, one in pools.items()}
    entry["total"] = errors.pop("total", None)
    entry["requests"] = errors
    return entry


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("plan", "run"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    run, plan_dir = args.run.resolve(), args.plan.resolve()
    try:
        import discover.supplement.compare  # noqa: F401
        from discover.patch import baseline_check
    except ImportError as error:
        raise SystemExit(f"shadow.py needs discover/supplement and discover/patch: {error}") from error
    baseline_check.open_routed()  # before anything imports AITER
    sys.path.insert(0, str(run / "versions" / "card"))
    import torch

    plan = json.loads((plan_dir / "plan.json").read_text())
    group = plan["groups"][json.loads((run / "facts.json").read_text())["group"]]
    # the saved calls of a server are tens of GiB: each is in memory only while it is compared
    files = {}
    for file in sorted((run / "dumps").glob("*.pt")):
        dump = torch.load(file, weights_only=True, mmap=True)  # its tensors are not read for this
        files.setdefault((dump["target"], dump["contract"]), []).append(file)
    found = {}
    for name in group["questions"]:
        question = plan["questions"][name]
        if mine := files.get((question["target"], question["contract"])):
            dumps = ((file, torch.load(file, weights_only=True)) for file in mine)
            found[name] = judged(question, dumps, run, plan_dir, args.device)
            print(name, f"{found[name]['compared']} compared", found[name]["why_not"] or "")
    (run / "shadow.json").write_text(json.dumps(found, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
