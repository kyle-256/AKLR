# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A schema that declares a scenario and carries no kernel sources is no kernel, to the packer's binding and to the
check's (discover/campaign/check, where the tree holds it): the two say the same of the same schemas."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("torch")

PACKER = Path(__file__).resolve().parents[1] / "aklr_bind.py"
CHECK = PACKER.parents[1] / "campaign/check/aklr_bind.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COPIES = {name: path for name, path in (("packer", PACKER), ("check", CHECK)) if path.is_file()}


@pytest.fixture(scope="module", params=sorted(COPIES))
def copy(request):
    """(one copy's Tree, its gemm contract, a schema of it that has sources and its path)."""
    tree = load(f"aklr_bind_{request.param}", COPIES[request.param]).Tree()
    held = next(c for c in tree.contracts if c.contract.contract_id == "gemm@1.0")
    path, schema = next((p, s) for p, s in tree.schemas_of(held)[0] if s.workloads)
    return tree, held, path, schema


def status(tree, held, schemas, schema):
    """What the lookup says at ``schema``'s first workload where the tree's gemm schemas are ``schemas``."""
    key = held.codec.to_fast_key(schema.point(schema.workloads[0].axes))
    before, table = tree.schemas.get(held.contract.op_package), dict(held.table)
    tree.schemas[held.contract.op_package] = (schemas, [])
    held.table.clear()
    try:
        return tree.point(held, key, frozenset(), lambda names: set())["status"]
    finally:
        tree.schemas[held.contract.op_package] = before
        held.table.clear()
        held.table.update(table)


def test_a_declared_scenario_is_not_a_kernel_that_waits_for_its_measurement(copy):
    tree, held, path, schema = copy
    declared = schema.model_copy(update={"kernel": schema.kernel.model_copy(update={"sources": ()})})
    assert status(tree, held, [(path, schema)], schema) != "no_schema"
    assert status(tree, held, [(path, declared)], schema) == "no_schema"


def test_the_list_of_a_contracts_schemas_marks_the_declared_ones(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PACKER.parent))
    packer = load("evidence_pack_declared", PACKER.parent / "evidence_pack.py")
    for name, sources in (("built", ["kernel.py"]), ("declared", [])):
        said = {"kernel": {"sources": sources}, "workloads": [{"axes": {"m": 1}}]}
        (tmp_path / f"{name}.json").write_text(json.dumps(said))
    contracts = {"gemm": [{"path": "built.json"}, {"path": "declared.json"}]}
    states = packer.schema_states(contracts, tmp_path, set())
    held = {"op": "aten::mm", "events": 1, "args": [{"dims": [2, 2], "dtype": "bfloat16", "strides": [2, 1]}]}
    held |= {"source": "trace", "level": "op", "trace": "t", "correlation": 1}
    taken = {"contract_id": "gemm@1.0", "points": [{"point": {"status": "no_workload"}}]}
    said = {"taken": [taken], "contracts": 1, "skipped": []}
    [request] = packer.requests_of([held], "aten::mm")
    [row] = packer.contracts_said({request: said}, [held], "aten::mm", states, tmp_path)
    listed = row["taken"][0]["schemas_of_contract"]
    assert [s.get("declared_only", False) for s in listed] == [False, True]
    assert "declared_only" not in listed[0]


@pytest.mark.skipif(len(COPIES) < 2, reason="the check is not in this checkout")
def test_the_two_bindings_say_the_same_of_every_declared_point():
    said = {}
    for name, path in COPIES.items():
        tree = load(f"aklr_bind_both_{name}", path).Tree()
        held = next(c for c in tree.contracts if c.contract.contract_id == "gemm@1.0")
        every = tree.registry.read_schemas(held.contract.op_package)[0]
        keys = [
            held.codec.to_fast_key(s.point(w.axes))
            for _, s in every
            if s.contract_id == held.contract.contract_id and not s.kernel.sources
            for w in s.workloads
        ]
        assert keys, "the tree declares no gemm scenario to hold the two against"
        said[name] = [tree.point(held, key, frozenset(), lambda names: set())["status"] for key in keys]
    assert said["packer"] == said["check"]
