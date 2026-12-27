"""Judge the calls arm S saved: the errors of the kernel and of the engine's own against the contract's reference.

    python3 shadow.py --run RUNS/g0-S [--device cuda]

Run on the machine once that server has stopped: the version it served is read from the run's own directory. What a
kernel was given is stored in its layout; the reference takes row-major, so each tensor is put back first. Writes
shadow.json into the run's directory. A call that cannot be compared is counted with why, never as passed.
"""

import argparse
import json
import math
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


def call_of(contract, dump, blobs, device):
    """The reference's arguments: the kernel's call with every tensor row-major."""
    import torch

    variant = contract.layout_variants.by_name[dump["variant"]]
    call = {}
    for name, value in dump["args"].items():
        if isinstance(value, dict) and set(value) == {"blob"}:
            value = torch.load(blobs / f"{value['blob']}.pt", weights_only=True)
        if isinstance(value, torch.Tensor):
            if name in dump["shapes"] and variant.layout_of(name).kind != "row_major":
                value = decode(variant.layout_of(name), value, dump["shapes"][name])
            value = value.to(device)
        call[name] = value
    return call


def outputs_of(tensors, reference, names, device):
    """What the function returned, as the op's outputs; ValueError where it returned something else."""
    if not tensors:
        raise ValueError("the function returns no tensor")
    if len(tensors) != len(names) or any(t.numel() != reference[n].numel() for t, n in zip(tensors, names)):
        raise ValueError("the function returns something else than the op's outputs")
    return {name: t.to(device).reshape(reference[name].shape) for t, name in zip(tensors, names)}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    try:
        from discover.supplement.compare import Pool, by_metric
    except ImportError as error:
        raise SystemExit(f"shadow.py needs discover/supplement/compare.py: {error}") from error
    sys.path.insert(0, str(run / "versions" / "card"))
    import torch

    from aklr.core.contract.registry import ContractRegistry

    found = {}
    for file in sorted((run / "dumps").glob("*.pt")):
        dump = torch.load(file, weights_only=True)
        entry = found.setdefault(
            dump["target"], {"compared": 0, "why_not": {}, "past_bound": [], "unbounded": []}
        )
        entry.setdefault("pools", {})
        try:
            contract = ContractRegistry.default().get(dump["contract"])
            if contract.ranks is not None:
                raise ValueError("a collective op is not compared here")
            call = call_of(contract, dump, run / "dumps" / "blobs", args.device)
            for name in contract.outputs:
                call[name] = None
                if name in contract.required_outputs:
                    call[name] = torch.empty(
                        dump["shapes"][name], dtype=dump["native"][0].dtype, device=args.device
                    )
            reference = contract.reference.reference(**call)
            names = list(contract.outputs)
            # where the function did more than the op, what it returned is nothing the op's reference speaks of
            ran, filled = dump["aklr"], dump["filled"]
            if len(ran) != len(filled) or not all(
                torch.equal(a, b.reshape(a.shape)) for a, b in zip(ran, filled)
            ):
                raise ValueError("the function returns something else than the op's outputs")
            got = {side: outputs_of(dump[side], reference, names, args.device) for side in SIDES}
        except Exception as error:  # noqa: BLE001  one call that cannot be compared does not end the others
            why = f"{type(error).__name__}: {error}"[:300]
            entry["why_not"][why] = entry["why_not"].get(why, 0) + 1
            continue
        entry["compared"] += 1
        request = dump["window"].split(".", 1)[1]
        for scope in ("total", request):
            pools = entry["pools"].setdefault(
                scope, {side: {name: Pool() for name in names} for side in SIDES}
            )
            for side in SIDES:
                for name in names:
                    pools[side][name].add(got[side][name], reference[name])
        where = f"{file.name}: request {request}, call {dump['n']}"
        try:
            if failed := contract.reference.check(got["aklr"], reference, contract):
                entry["past_bound"].append(f"{where}: {failed}")
        except Exception as error:  # noqa: BLE001
            entry["unbounded"].append(f"{where}: {type(error).__name__}: {error}"[:300])
    for entry in found.values():
        errors = {
            scope: {side: by_metric(pools[side]) for side in SIDES}
            for scope, pools in entry.pop("pools").items()
        }
        entry["total"] = errors.pop("total", None)
        entry["requests"] = errors
    (run / "shadow.json").write_text(json.dumps(found, indent=1) + "\n")
    for target, entry in found.items():
        print(target, f"{entry['compared']} compared", entry["why_not"] or "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
