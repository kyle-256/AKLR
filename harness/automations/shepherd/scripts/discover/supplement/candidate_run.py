# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Run a candidate's kernel on the inputs a judging process left, and leave its outputs there.

    candidate_run.py TREE SCHEMA AXES IN OUT DEVICE

measure.py starts it (compare.py): the process that judges imports none of the candidate's code, and reads what this one
leaves as a stranger's (exchange.py). IN holds a directory a call, taken in the order of their names; OUT gets one of the
same name for each, or error.json and exit 1. TREE and IN are only read."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exchange  # noqa: E402


def main(tree, schema_path, axes, given, out, device):
    sys.path.insert(0, tree)
    try:
        from aklr.core.contract.registry import ContractRegistry
        from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel

        registry = ContractRegistry.default()
        schema = registry.parse_schema(Path(schema_path).read_bytes(), schema_path)
        outputs = list(registry.get(schema.contract_id).outputs)
        built = BuiltKernel.build(schema, device)
        for call in sorted(os.listdir(given)):
            inputs = exchange.load(Path(given) / call, device)
            got = built.bind(inputs, json.loads(axes))()
            exchange.store(Path(out) / call, {name: got[name] for name in outputs})
    except (Exception, SystemExit) as error:  # whatever stops the kernel is what the result says of it
        why = f"{type(error).__name__}{exchange.raised_at(error)}: {exchange.shortened(str(error))}"
        (Path(out) / "error.json").write_text(json.dumps({"why": why}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main(*sys.argv[1:7])
