# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The errors of a candidate kernel and of the native implementation against one reference, on the same inputs.

AKLR's validation holds a kernel to its contract's reference and never to the native kernel, so a kernel that passes
may still be less exact than what it replaces. Here both run on the same inputs, the errors of every output are pooled
over fixed seeds, and one metric of one output above the native one's is enough to drop the kernel.

A kernel taken from a neighbouring key may not read the field that differs. Where the new dtype is finer than the
neighbour's, the input is rounded to the neighbour's dtype first: the kernel has to give other outputs and other
errors, on inputs that the coarser dtype cannot hold. Otherwise the inputs do not test that field and it is no pass.
"""

import math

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
        got = {"native": native(cloned(inputs)), "aklr": kernel(cloned(inputs))}
        alone = {side: {name: Pool() for name in outputs} for side in pools}
        for side, pool in pools.items():
            for name in outputs:
                pool[name].add(got[side][name], expected[name])
                alone[side][name].add(got[side][name], expected[name])
        by_seed.append({"seed": seed, "errors": both_sides(alone)})
        for name, proof in proofs.items():
            rounded = inputs[name].to(getattr(torch, proof["dtype"])).to(inputs[name].dtype)
            proof["inputs_beyond_it"] |= bool((rounded != inputs[name]).any())
            other = kernel(cloned(inputs) | {name: rounded})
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


def on_card(schema_path, axes, device, seeds, coarse=()):
    """``compare`` of one workload of a schema file of the imported tree, on ``device``."""
    from pathlib import Path

    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    registry = ContractRegistry.default()
    schema = registry.parse_schema(Path(schema_path).read_bytes(), str(schema_path))
    contract = registry.get(schema.contract_id)
    if contract.ranks is not None:
        raise ValueError("a collective op is not compared here")
    built = BuiltKernel.build(schema, device)
    workload = ContractWorkload.of(schema, axes)
    return compare(
        lambda seed: workload.draw(f"compare {seed}", device),
        lambda inputs: contract.reference.reference(**workload.reference_call(inputs, device)),
        lambda inputs: contract.baseline.baseline(**built.call(inputs, axes)),
        lambda inputs: built.bind(inputs, axes)(),
        list(contract.outputs),
        seeds,
        coarse,
    )
