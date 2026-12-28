# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The errors of a candidate kernel and of the native implementation against one reference, on the same inputs.

AKLR's validation holds a kernel to its contract's reference and never to the native kernel, so a kernel that passes
may still be less exact than what it replaces. Here both run on the same inputs, the errors of every output are pooled
over fixed seeds, and one metric of one output above the native one's is enough to drop the kernel.

A kernel taken from a neighbouring key may not read the field that differs. Where the new dtype is finer than the
neighbour's, the input is rounded to the neighbour's dtype first: the kernel has to give other outputs and other
errors, on inputs that the coarser dtype cannot hold. Otherwise the inputs do not test that field and it is no pass.

On a card the candidate's kernel runs in a process of its own (candidate_run.py) and only hands its outputs back: the
process that judges imports none of its code.
"""

import json
import math
import sys
from pathlib import Path

from discover.supplement import crash as crashes
from discover.supplement import exchange

CANDIDATE = Path(__file__).with_name("candidate_run.py")
# the longest the process of a candidate's kernel may take over the calls of one size
CANDIDATE_SECONDS = 900

METRICS = ("max_abs", "mean_abs", "rmse", "relative_l2")
# the significand bits of the plain floating types: the more of them, the finer the dtype
BITS = {"float64": 53, "float32": 24, "float16": 11, "bfloat16": 8}


class Pool:
    """The errors of one output over every seed, as if the seeds' elements were one tensor."""

    def __init__(self):
        self.count, self.total, self.squares, self.norm, self.top, self.mismatches = 0, 0.0, 0.0, 0.0, 0.0, 0
        self.floating = True

    def add(self, got, reference):
        import torch

        if got.shape != reference.shape:
            raise ValueError(
                f"an output of shape {tuple(got.shape)} for a reference of {tuple(reference.shape)}"
            )
        self.floating = got.is_floating_point()
        got, reference = got.detach().double(), reference.detach().double()
        apart = (got - reference).abs()
        apart[(got == reference) | (got.isnan() & reference.isnan())] = 0
        apart[apart.isnan()] = math.inf
        finite = torch.nan_to_num(reference, nan=0.0, posinf=0.0, neginf=0.0)
        self.count += apart.numel()
        self.total += apart.sum().item()
        self.squares += (apart * apart).sum().item()
        self.norm += (finite * finite).sum().item()
        self.top = max(self.top, apart.max().item() if apart.numel() else 0.0)
        self.mismatches += int((apart != 0).sum().item())

    def said(self):
        count = max(self.count, 1)
        relative = math.sqrt(self.squares / self.norm) if self.norm else (math.inf if self.squares else 0.0)
        out = {"max_abs": self.top, "mean_abs": self.total / count, "rmse": math.sqrt(self.squares / count)}
        out["relative_l2"] = relative
        if not self.floating:
            out["mismatches"] = self.mismatches
        return out


def by_metric(pools):
    """{metric: {output: error}} of {output: Pool}."""
    said = {name: pool.said() for name, pool in pools.items()}
    metrics = sorted({metric for one in said.values() for metric in one})
    return {metric: {name: one[metric] for name, one in said.items() if metric in one} for metric in metrics}


def worse(native, new):
    """What of the new kernel's errors is above the native one's, each said once; a missing number is worse."""
    out = []
    for metric, sizes in native.items():
        for name, size in sizes.items():
            mine = (new.get(metric) or {}).get(name)
            if mine is None or not mine <= size:
                out.append(f"{metric} of {name}: {mine} over {size}")
    return out


def finer(new, old):
    """Whether dtype ``new`` holds values that ``old`` cannot, both plain floating types."""
    return new in BITS and old in BITS and BITS[new] > BITS[old]


def both_sides(pools):
    """{metric: {side: {output: error}}} of {side: {output: Pool}}."""
    errors = {side: by_metric(pool) for side, pool in pools.items()}
    metrics = sorted(set(errors["native"]) | set(errors["aklr"]))
    return {m: {side: errors[side].get(m, {}) for side in ("native", "aklr")} for m in metrics}


def cloned(inputs):
    import torch

    return {name: value.clone() if torch.is_tensor(value) else value for name, value in inputs.items()}


def asked(inputs, coarse):
    """(the input rounded or None, the inputs) of every call a comparison makes of the kernel for one seed, in its
    order: as drawn, then with each input of ``coarse`` rounded to its dtype."""
    import torch

    yield None, inputs
    for name, dtype in coarse:
        yield name, inputs | {name: inputs[name].to(getattr(torch, dtype)).to(inputs[name].dtype)}


def compare(draw, reference, native, kernel, outputs, seeds, coarse=()):
    """Both kernels' errors against the reference on the inputs ``draw(seed)`` gives for each seed: pooled over the
    seeds, which is what is judged, and of each seed alone under ``by_seed``. ``coarse``: [(input, the neighbour's
    dtype)] to round in turn, for the proof that the kernel reads the finer dtype."""
    import torch

    pools = {side: {name: Pool() for name in outputs} for side in ("native", "aklr")}
    proofs = {
        name: {"dtype": dtype, "inputs_beyond_it": False, "outputs_changed": False, "pools": None}
        for name, dtype in coarse
    }
    for name, proof in proofs.items():
        proof["pools"] = {output: Pool() for output in outputs}
    by_seed = []
    for seed in seeds:
        inputs = draw(seed)
        expected = reference(cloned(inputs))
        calls = asked(inputs, coarse)
        got = {"native": native(cloned(inputs)), "aklr": kernel(cloned(next(calls)[1]))}
        alone = {side: {name: Pool() for name in outputs} for side in pools}
        for side, pool in pools.items():
            for name in outputs:
                pool[name].add(got[side][name], expected[name])
                alone[side][name].add(got[side][name], expected[name])
        by_seed.append({"seed": seed, "errors": both_sides(alone)})
        for name, coarser in calls:
            proof = proofs[name]
            proof["inputs_beyond_it"] |= bool((coarser[name] != inputs[name]).any())
            other = kernel(cloned(coarser))
            for output in outputs:
                proof["pools"][output].add(other[output], expected[output])
                proof["outputs_changed"] |= not torch.equal(other[output], got["aklr"][output])
    errors = {side: by_metric(pool) for side, pool in pools.items()}
    for name, proof in proofs.items():
        rounded = by_metric(proof.pop("pools"))
        proof["errors_rounded"] = rounded
        proof["passed"] = proof["inputs_beyond_it"] and proof["outputs_changed"] and rounded != errors["aklr"]
    return {
        "errors": both_sides(pools),
        "by_seed": by_seed,
        "worse": worse(errors["native"], errors["aklr"]),
        "proofs": proofs,
    }


def placed(words, **places):
    """``words`` with {tree}, {in} and {out} put in: the caller's way to shut a candidate's process in."""
    for name, place in places.items():
        words = [word.replace("{" + name + "}", str(place)) for word in words]
    return list(words)


def failed(out, log, code):
    """What is known of why the candidate's process gave no outputs. Both files are a stranger's."""
    crash = crashes.crash_of(code, log)
    try:
        with exchange.opened(out) as held:
            raised = str(json.loads(exchange.read(held, "error.json", exchange.TEXT_LIMIT))["why"])[:1200]
    except (OSError, ValueError, KeyError, TypeError):
        raised = None
    if crash:
        why = "; ".join(part for part in (crashes.told(crash), raised) if part)
    else:
        said = crashes.tail(log)[-500:].strip()
        why = raised or f"the candidate's process {crashes.ended(code)}: {said}"
    return crashes.CandidateFailed(why, crash)


def outputs_apart(tree, schema_path, axes, device, calls, shapes, scratch, through=()):
    """The outputs a schema file's kernel gives for each of ``calls``, its inputs, in turn: from a process of its own,
    started behind the words of ``through``. Nothing is read of it before it and all it started have ended."""
    given, out, log = scratch / "in", scratch / "out", scratch / "candidate.log"
    given.mkdir()
    out.mkdir()
    count = 0
    for inputs in calls:
        exchange.store(given / f"{count:04d}", inputs)
        count += 1
    command = placed(through, tree=tree, **{"in": given}, out=out)
    command += [sys.executable, "-B", str(CANDIDATE), str(tree), str(schema_path), json.dumps(axes)]
    command += [str(given), str(out), device]
    code = crashes.run(command, log, CANDIDATE_SECONDS)
    if code != 0:
        raise failed(out, log, code)
    for index in range(count):
        try:
            yield exchange.load(out / f"{index:04d}", device, shapes)
        except (OSError, ValueError) as error:
            raise crashes.CandidateFailed(
                f"what the candidate's process left is not its outputs: {error}"
            ) from None


def on_card(tree, schema_path, axes, device, seeds, scratch, coarse=(), through=()):
    """``compare`` of one workload of a schema file of ``tree``, on ``device``; ``scratch``: an empty directory for what
    goes to and from the candidate's process."""
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    registry = ContractRegistry.default()
    schema = registry.parse_schema(Path(schema_path).read_bytes(), str(schema_path))
    contract = registry.get(schema.contract_id)
    if contract.ranks is not None:
        raise ValueError("a collective op is not compared here")
    workload = ContractWorkload.of(schema, axes)
    # drawn once and held here: the candidate is given copies, and the reference is worked out from these
    drawn = {seed: moved(workload.draw(f"compare {seed}", device), "cpu") for seed in seeds}

    def draw(seed):
        return moved(drawn[seed], device)

    def reference(inputs):
        return contract.reference.reference(**workload.reference_call(inputs, device))

    shapes = {name: tuple(reference(draw(seeds[0]))[name].shape) for name in contract.outputs}
    calls = (inputs for seed in seeds for _, inputs in asked(draw(seed), coarse))
    got = outputs_apart(tree, schema_path, axes, device, calls, shapes, scratch, through)
    return compare(
        draw,
        reference,
        lambda inputs: contract.baseline.baseline(**workload.assemble_call(inputs, device)),
        lambda inputs: next(got),
        list(contract.outputs),
        seeds,
        coarse,
    )


def moved(inputs, device):
    """``inputs`` with every tensor on ``device``."""
    import torch

    return {name: value.to(device) if torch.is_tensor(value) else value for name, value in inputs.items()}
