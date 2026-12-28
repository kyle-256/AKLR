# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which points of a sample are listed for a card: an unmeasured kernel, a neighbouring point's kernel, or none. The
schemas of each case are fixed here, taken from the tree's own, so that what the tree measures later changes nothing."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.supplement import candidates  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
MOE = "deepseek_v2_fp8_moe@1.0"
ROWS = (8192, 16384)


@pytest.fixture(scope="module")
def tree():
    if not (candidates.CHECK / "check.py").is_file():
        pytest.skip("this checkout does not have discover/campaign/check, which the tree is read with")
    for needed in ("torch", "pydantic"):  # the tree's contracts are imported
        pytest.importorskip(needed)
    from discover import trusted_tree

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(trusted_tree.DECLARED, "")
        trusted_tree.declare(REPO)
        return candidates.Tree(REPO)


@pytest.fixture(scope="module")
def moe(tree):
    """{(correction_bias dtype, inter_dim): schema} of one MoE contract's kernels measured at the large sizes."""
    found = {}
    for path, schema in tree.schemas(tree.contract(MOE)):
        passing = {w.axes["n_tokens"] for w in schema.workloads if candidates.qualified(w)}
        if set(ROWS) <= passing and schema.axes["model_dim"].lo == 6144:
            bias = schema.inputs["correction_bias"].dtype.any_of[0].value
            found.setdefault((bias, schema.axes["inter_dim"].lo), (path, schema))
    return found


def hold(tree, monkeypatch, schemas):
    """The tree has these schemas of the contract and no others."""
    monkeypatch.setattr(tree.lookup, "schemas_of", lambda held: (list(schemas), 0))
    monkeypatch.setitem(tree.read, MOE, list(schemas))
    monkeypatch.setattr(tree, "held", {})  # a dispatch table is built once a contract


def point_like(tree, schema, rows, **dtypes):
    point = schema.point({"n_tokens": rows})
    return point.model_copy(update={"dtypes": point.dtypes | dtypes})


def wanted(point, **more):
    scalars = {"routed_scaling_factor": 2.5}
    return {"point": point, "scalars": scalars, "calls": 1, "source": "test", "covers": []} | more


def test_neighbouring_kernels_are_tried_where_no_kernel_sits(tree, moe, monkeypatch, tmp_path):
    other_dtype, other_size = moe[("bfloat16", 256)], moe[("float32", 512)]
    hold(tree, monkeypatch, [other_dtype, other_size])
    asked = [point_like(tree, other_dtype[1], rows, correction_bias="float32") for rows in ROWS]
    measure, tries, others = candidates.classify(tree, [wanted(p) for p in asked])
    assert measure == [] and others == []
    said = sorted(tuple(row["differs"]) for row in tries)
    assert said == [("correction_bias: bfloat16 -> float32",), ("inter_dim: 512 -> 256",)]
    for row in tries:
        assert sorted(w.axes["n_tokens"] for w in row["rows"]) == list(ROWS)
        written = tmp_path / "schemas" / candidates.write_schema(tree, tmp_path, row)
        schema = tree.registry.parse_schema(written.read_bytes(), str(written))
        assert schema.point({"n_tokens": ROWS[0]}).dtypes["correction_bias"] == "float32"
        assert schema.point({"n_tokens": ROWS[0]}).axes["inter_dim"] == 256
        assert [(w.speedup, w.accuracy) for w in schema.workloads] == [(None, None)] * len(ROWS)
        assert schema.kernel.content_hash == row["kernel"].content_hash


def test_a_served_point_is_not_listed_and_a_distant_key_is_not_a_neighbour(tree, moe, monkeypatch):
    sibling = moe[("bfloat16", 256)]
    served = point_like(tree, sibling[1], ROWS[0])
    # two things apart from the only kernel there is: the bias's dtype and the expert size
    far = point_like(tree, moe[("float32", 512)][1], ROWS[0])
    hold(tree, monkeypatch, [sibling])
    measure, tries, others = candidates.classify(tree, [wanted(served), wanted(far)])
    assert (measure, tries) == ([], [])
    assert sorted(row["tier"] for row in others) == ["served", "write"]


def test_a_kernel_that_nobody_measured_is_measured(tree, moe, monkeypatch):
    path, schema = moe[("bfloat16", 256)]
    bare = tuple(w.model_copy(update={"speedup": None, "accuracy": None}) for w in schema.workloads)
    hold(tree, monkeypatch, [(path, schema.model_copy(update={"workloads": bare}))])
    measure, tries, others = candidates.classify(tree, [wanted(point_like(tree, schema, ROWS[0]))])
    assert (tries, others) == ([], [])
    assert [(row["schemas"], row["axes"]["n_tokens"]) for row in measure] == [([path], ROWS[0])]


def test_a_question_whose_call_no_route_asks_about_is_left(tree, tmp_path):
    row = {"contract": MOE, "status": "no_workload"}
    questions = [{"id": "Q1", "verdict": "route_missing", "originals": [{"points": [row]}]}]
    reviewed = tmp_path / "decode" / "reviewed.json"
    reviewed.parent.mkdir()
    reviewed.write_text(json.dumps({"questions": questions}))
    left = []
    assert list(candidates.from_reviewed(tree, reviewed, str(tmp_path), left)) == []
    assert [(one["source"], one["points"]) for one in left] == [("decode:Q1", 1)]


def test_route_records_count_fallbacks_that_ran_and_keep_no_key(tmp_path):
    def group(reason, window, capture):
        return {"calls": {"window": window, "capture": capture}, "returned": [{"reason": reason}]}

    groups = [group("NO_WORKLOAD", 0, 3), group("NO_WORKLOAD", 0, 0), group("OUT_OF_CONTRACT", 5, 0)]
    routes = [{"file": "aklr/plugins/x/api.py", "function": "_forward", "groups": groups}]
    (tmp_path / "route_attributes.json").write_text(json.dumps({"routes": routes}))
    assert candidates.unkeyed(tmp_path) == [
        {"route": "aklr/plugins/x/api.py:_forward", "reason": "no_workload", "argument_groups": 1}
    ]
