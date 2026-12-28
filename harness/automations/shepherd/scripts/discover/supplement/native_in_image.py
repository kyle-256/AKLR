# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Inside the serving image, no card: what discover.patch.baseline_check says of each entry of a plan, at each size.

    native_in_image.py plan.json TREE      (native_check.py runs it; the patch check's files are copied beside it)

Tensors are fake cuda tensors, kernels run nothing, and the card is stood in for as the patch check does it. It says
nothing where the image's AITER is not the one the plan names: the Baseline of another one is not the card's.
"""

import json
import os
import subprocess
import sys
import types
from importlib.metadata import distribution
from urllib.parse import unquote, urlparse


def installed_aiter():
    """The commit of the AITER that is installed: of a checkout installed in place, that checkout's."""
    try:
        info = json.loads(distribution("amd-aiter").read_text("direct_url.json"))
        if "vcs_info" in info:
            return info["vcs_info"]["commit_id"]
        here = unquote(urlparse(info["url"]).path)
        command = ["git", "-c", f"safe.directory={here}", "-C", here, "rev-parse", "HEAD"]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as error:  # noqa: BLE001 -- what cannot be read is not the one asked for
        return f"unreadable: {type(error).__name__}"


def stand_in(target, compute_units, imports):
    # verify_in_image takes a JSON file and a tree from the arguments as it is imported: ours are such a pair
    import verify_in_image
    from baseline_check import open_routed

    open_routed()  # before anything imports AITER
    verify_in_image.own_jit_directory()
    verify_in_image.card_is_there(target, compute_units)
    import torch

    torch.set_grad_enabled(False)
    failed = verify_in_image.import_on_the_card(["aiter", *imports])
    print("IMPORTS " + json.dumps(failed), file=sys.stderr, flush=True)
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.current_stream = lambda device=None: types.SimpleNamespace(
        device=torch.device(device or "cuda:0")
    )
    try:
        from triton.runtime.jit import JITFunction

        JITFunction.run = lambda self, *args, **kwargs: None
    except ImportError:
        pass


def said_of(tree, entry, axes):
    """The check's answer for one entry at one size, on fake tensors of that size."""
    import torch
    from baseline_check import baseline_check
    from torch._subclasses.fake_tensor import FakeTensorMode

    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    path = os.path.join(tree, entry["schema"])
    registry = ContractRegistry.default()
    with open(path, "rb") as handle:
        schema = registry.parse_schema(handle.read(), path)
    contract = registry.get(schema.contract_id)
    workload = ContractWorkload.of(schema, axes)
    call = workload.assemble_call(workload.draw("compare 0", "cpu"), "cpu")
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = {
            k: torch.empty(v.shape, dtype=v.dtype, device="cuda") if isinstance(v, torch.Tensor) else v
            for k, v in call.items()
        }
        return baseline_check(contract, fake, entry["native"])


def main(plan_path, tree):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # where the patch check's files are
    with open(plan_path) as handle:
        plan = json.load(handle)
    entries = plan["entries"]
    if (here := installed_aiter()) != plan["aiter"]:
        raise SystemExit(
            f"the image's AITER is {here}, the tree's stack.json names {plan['aiter']}: install that one into the image"
        )
    with open(os.path.join(tree, entries[0]["schema"])) as handle:
        target = json.load(handle)["kernel"]["targets"][0]
    stand_in(target, int(os.environ["CU_NUM"]), plan.get("imports") or [])
    for entry in entries:
        for axes in entry["rows"]:
            try:
                said = said_of(tree, entry, axes)
            except Exception as error:  # noqa: BLE001 -- what cannot be asked here is left to the card
                said = {"status": "unchecked", "why": f"{type(error).__name__}: {error}"[:300]}
            print("FACTS " + json.dumps({"schema": entry["schema"], "axes": axes, "said": said}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
