# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which points of a sample are listed for a card: an unmeasured kernel, a neighbouring point's kernel, or none. The
schemas of each case are fixed here, taken from the tree's own, so that what the tree measures later changes nothing."""

import json
import re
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


def not_writing(pair, number):
    """(path, schema) of the same kernel with the number taken out of its code."""
    from aklr.core.contract.spec import KernelSpec

    path, schema = pair
    said = schema.kernel.model_dump(mode="json")
    for source in said["sources"]:
        source["content"] = re.sub(rf"(?<![\w.]){number}(?![\w.])", "ASKED", source["content"])
    return path, schema.model_copy(update={"kernel": KernelSpec.model_validate(said)})


def test_neighbouring_kernels_are_tried_where_no_kernel_sits(tree, moe, monkeypatch, tmp_path):
    other_dtype, written_for_512 = moe[("bfloat16", 256)], moe[("float32", 512)]
    asked = [point_like(tree, other_dtype[1], rows, correction_bias="float32") for rows in ROWS]
    # the tree's kernel of the other expert size has "f == 512" in its code: it is of that size only
    assert candidates.writes(written_for_512[1].kernel, 512)
    hold(tree, monkeypatch, [other_dtype, written_for_512])
    _, tries, _ = candidates.classify(tree, [wanted(p) for p in asked])
    assert [row["differs"] for row in tries] == [["correction_bias: bfloat16 -> float32"]]

    other_size = not_writing(written_for_512, 512)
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


GEMM, NORM = "gemm@1.0", "rmsnorm@1.0"
# 1e-5 as the kernel receives it, in float32
SAMPLED_EPSILON = 9.999999747378752e-06


def made(tree, contract_id, axes, speedup, source="", at=None, dtypes=None):
    """(path, schema) of a schema of the contract at ``axes`` whose made-up kernel passed at the sizes ``at`` of the
    variable axis with this speedup; None: nothing measured."""
    from aklr.core.contract.spec import KernelSpec, PointSpec

    contract = tree.contract(contract_id)
    taken = next(s for _, s in tree.schemas(contract) if s.kernel.language == "triton")
    # a comment of its own, so that each made kernel is another one: comments are no code
    content = f"# {sorted(axes.items())} {speedup}\n{source}def kernel():\n    return None\n"
    said = taken.kernel.model_dump(mode="json") | {
        "entry_point": "kernel.py::kernel",
        "sources": [{"path": "kernel.py", "content": content}],
        "requires": {"triton": ">=3.0"},
    }
    if contract_id == GEMM:
        names, attrs = ("a", "b", "out"), {"trans_b": True, "has_bias": False}
    else:
        names, attrs = ("input", "weight", "normalized"), {"use_model_sensitive_rmsnorm": 0}
    point = PointSpec(
        contract_id=contract_id,
        axes=axes,
        dtypes={n: (dtypes or {}).get(n, "bfloat16") if n in names else None for n in contract.tensors()},
        attrs=attrs,
        layout_variant_name="row_major",
    )
    scalars = {} if contract_id == GEMM else {"epsilon": SAMPLED_EPSILON}
    var = next(n for n in contract.var_axes if n in axes)
    measured = {} if speedup is None else {"speedup": speedup, "accuracy": "passed", "microseconds": 1.0}
    rows = [{"axes": {var: size}, "scalars": scalars} | measured for size in at or [axes[var]]]
    schema = contract.narrow(point, workloads=rows, kernel=KernelSpec.model_validate(said))
    return f"made/{schema.name}/{schema.kernel.content_hash[:16]}.json", schema


def hold_made(tree, monkeypatch, contract_id, schemas):
    monkeypatch.setattr(tree.lookup, "schemas_of", lambda held: (list(schemas), 0))
    monkeypatch.setitem(tree.read, contract_id, list(schemas))
    monkeypatch.setattr(tree, "held", {})


def gemm_row(n=46080, k=6144, **more):
    dtypes = {"a": "bfloat16", "b": "bfloat16", "out": "bfloat16"}
    attrs = {"trans_b": True, "has_bias": False}
    row = {"contract": GEMM, "axes": {"m": 48, "n": n, "k": k}, "dtypes": dtypes, "attrs": attrs}
    return row | {"layout": "row_major", "status": "no_workload"} | more


def test_kernels_of_another_size_are_ranked_by_how_far_and_how_fast_they_are(tree, monkeypatch):
    def of(n, speedup, k=6144, **more):
        return made(tree, GEMM, {"m": 64, "n": n, "k": k}, speedup, **more)

    wanted_row = gemm_row()
    contract = tree.contract(GEMM)
    near = of(50016, 1.8, source='"""Tuned at n=50016."""\n# and k = 6144 for 46080\n')
    far_and_fast = of(19360, 3.0)
    slower = of(25008, 1.2)
    beyond = of(4096, 1.4, k=1536)
    # none of these is one to try: each writes its own size, or passed nowhere near these sizes, or not fast enough
    guarded = of(50000, 9.0, source="GUARD = 50000\n")
    said_in_a_string = of(48000, 9.0, source="WHY = 'n == 48000 only'\n")
    one_size_of_m = of(46000, 9.0, at=[256])
    no_faster = of(46592, 1.0)
    everything = [beyond, slower, far_and_fast, near, guarded, said_in_a_string, one_size_of_m, no_faster]
    hold_made(tree, monkeypatch, GEMM, everything)
    point = candidates.point_of(tree, wanted_row)
    got = [path for path, _, _ in candidates.neighbours(tree, contract, point)]
    assert got == [near[0], far_and_fast[0], slower[0]]
    assert [p for p, _, _ in candidates.neighbours(tree, contract, point, most=5)] == [*got, beyond[0]]
    assert [p for p, _, _ in candidates.neighbours(tree, contract, point, most=1)] == [near[0]]
    measure, tries, others = candidates.classify(tree, [wanted_scalars(point)])
    assert (measure, others) == ([], [])
    # those behind the first are listed too, to take the place of one that is not measured
    assert [row["from"] for row in tries] == [*got, beyond[0]]
    assert [(row["rank"], row["keep"]) for row in tries] == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert [row["nearby"] for row in tries][0] == [{"axes": {"m": 64}, "speedup": 1.8}]


def wanted_scalars(point, **scalars):
    return {"point": point, "scalars": scalars, "calls": 1, "source": "test", "covers": []}


def recorded(op, shapes, correlation, scalars=()):
    """A launch as the profiler records its operator: tensors in the first places, then the scalars."""
    args = [{"position": i, "shape": list(shape), "dtype": "BFloat16"} for i, shape in enumerate(shapes)]
    args += [{"position": i, "value": value, "dtype": "Scalar"} for i, value in scalars]
    return {"op": op, "level": 0, "trace": "t", "correlation": correlation, "args": args}


def asked(op, contract_id, correlation, points):
    """An item's entry of the contracts that take a launch."""
    launched = [{"op": op, "trace": "t", "correlation": correlation}]
    taken = [
        {
            "contract_id": contract_id,
            "points": [{"axes": a, "attrs": b, "mappings": [c]} for a, b, c in points],
        }
    ]
    return {"op": op, "from": launched, "taken": taken}


def diagnosed(tmp_path, row, items, covers):
    """A checked question and the evidence its items are in."""
    evidence = tmp_path / "evidence"
    (evidence / "items").mkdir(parents=True)
    for name, item in items.items():
        (evidence / "items" / f"{name}.json").write_text(json.dumps({"id": name} | item))
    (evidence / "route_attributes.json").write_text('{"routes": []}')
    reviewed = tmp_path / "decode" / "reviewed.json"
    reviewed.parent.mkdir()
    question = {"id": "Q1", "verdict": "points_missing", "covers": covers, "originals": [{"points": [row]}]}
    reviewed.write_text(json.dumps({"questions": [question]}))
    return reviewed, str(evidence)


def norm_item(correlation, epsilons):
    """An item whose RMSNorm launches passed these values of epsilon, one launch each."""
    op, attrs = "aiter::rmsnorm2d_fwd", {"use_model_sensitive_rmsnorm": "0"}
    maps = {"params": {"0": "input", "1": "weight"}, "transposed": []}
    records, entries = [], []
    for number, epsilon in enumerate(epsilons, correlation):
        said = [] if epsilon is None else [(2, epsilon)]
        records.append(recorded(op, [(48, 6144), (6144,)], number, said))
        entries.append(asked(op, NORM, number, [({"n_tokens": 48, "hidden_size": 6144}, attrs, maps)]))
    return {"native_args": records, "contracts": entries}


def norm_row():
    dtypes = {"input": "bfloat16", "weight": "bfloat16", "normalized": "bfloat16"}
    row = {"contract": NORM, "axes": {"n_tokens": 48, "hidden_size": 6144}, "dtypes": dtypes}
    return row | {"attrs": {"use_model_sensitive_rmsnorm": 0}, "layout": "row_major", "status": "no_workload"}


def test_the_plan_holds_the_epsilon_the_sample_passed_and_not_the_contracts(tree, monkeypatch, tmp_path):
    from discover import trusted_tree
    from discover.supplement import measure

    contract = tree.contract(NORM)
    assert contract.inputs["epsilon"].default == 1e-6
    hold_made(tree, monkeypatch, NORM, [made(tree, NORM, {"n_tokens": 64, "hidden_size": 6144}, 1.3)])
    reviewed, evidence = diagnosed(
        tmp_path, norm_row(), {"h1": norm_item(1, ["1.0000000000000001e-05"])}, ["h1"]
    )
    monkeypatch.setattr(candidates, "Tree", lambda _: tree)
    monkeypatch.setattr(trusted_tree, "declare", lambda *_: None)
    listing = tmp_path / "list"
    candidates.main(["--tree", str(REPO), "--out", str(listing), "--reviewed", f"{reviewed}={evidence}"])
    [row] = json.loads((listing / "measure.json").read_text())["try"]
    assert row["scalars"] == {"epsilon": SAMPLED_EPSILON}
    plan = measure.freeze(listing / "measure.json", REPO, tmp_path / "plan")
    [entry] = plan["entries"]
    held = json.loads((tmp_path / "plan/schemas" / entry["schema"]).read_text())
    assert [w["scalars"] for w in held["workloads"]] == [{"epsilon": SAMPLED_EPSILON}]


@pytest.mark.parametrize(
    "epsilons, why",
    [([None], "epsilon (no value)"), (["1e-05", "1e-06"], "epsilon (several values)")],
)
def test_a_scalar_the_sample_does_not_give_as_one_value_is_no_key(tree, monkeypatch, tmp_path, epsilons, why):
    hold_made(tree, monkeypatch, NORM, [made(tree, NORM, {"n_tokens": 64, "hidden_size": 6144}, 1.3)])
    reviewed, evidence = diagnosed(tmp_path, norm_row(), {"h1": norm_item(1, epsilons)}, ["h1"])
    wanted = list(candidates.from_reviewed(tree, reviewed, evidence, []))
    measure, tries, others = candidates.classify(tree, wanted)
    assert (measure, tries) == ([], [])
    assert [one["tier"] for one in others] == ["unkeyed"] and why in others[0]["why"]


def test_an_unmeasured_kernel_written_for_another_epsilon_is_not_measured(tree, monkeypatch, tmp_path):
    def held(epsilon):
        path, schema = made(tree, NORM, {"n_tokens": 48, "hidden_size": 6144}, None)
        rows = tuple(w.model_copy(update={"scalars": {"epsilon": epsilon}}) for w in schema.workloads)
        return path, schema.model_copy(update={"workloads": rows})

    reviewed, evidence = diagnosed(tmp_path, norm_row(), {"h1": norm_item(1, ["1e-05"])}, ["h1"])
    for epsilon, listed, tiers in ((SAMPLED_EPSILON, 1, []), (1e-6, 0, ["other_scalars"])):
        hold_made(tree, monkeypatch, NORM, [held(epsilon)])
        wanted = list(candidates.from_reviewed(tree, reviewed, evidence, []))
        measure, tries, others = candidates.classify(tree, wanted)
        assert (len(measure), tries, [one["tier"] for one in others]) == (listed, [], tiers)


def gemm_item(correlation, n, k, attrs=None, dtype="BFloat16"):
    """An item with one gemm launch; the listing also gives the reading with a and b swapped, as the packs do."""
    op, said = "aiter::gemm_a16w16", attrs or {"trans_b": "True", "has_bias": "False"}
    record = recorded(op, [(48, k), (n, k)], correlation)
    record["args"][0]["dtype"] = dtype
    ours = ({"m": 48, "n": n, "k": k}, said, {"params": {"0": "a", "1": "b"}, "transposed": []})
    swapped = ({"m": n, "n": 48, "k": k}, said, {"params": {"1": "a", "0": "b"}, "transposed": []})
    return {"native_args": [record], "contracts": [asked(op, GEMM, correlation, [ours, swapped])]}


def test_every_shape_the_sample_called_the_contract_with_is_a_point(tree, monkeypatch, tmp_path):
    hold_made(tree, monkeypatch, GEMM, [made(tree, GEMM, {"m": 64, "n": 50016, "k": 6144}, 1.8)])
    items = {
        "h1": gemm_item(1, 46080, 6144),
        "h2": gemm_item(2, 6144, 6144),
        "h3": gemm_item(3, 6144, 23040),
        "h4": gemm_item(4, 6656, 6144, attrs={"trans_b": "False", "has_bias": "False"}),
        "h5": gemm_item(5, 4096, 6144, dtype="Half"),
        "h6": gemm_item(6, 2048, 6144),
    }
    # h6 is not among what the question covers
    reviewed, evidence = diagnosed(tmp_path, gemm_row(), items, ["h1", "h2", "h3", "h4", "h5"])
    wanted = list(candidates.from_reviewed(tree, reviewed, evidence, []))
    assert [(w["point"].axes["n"], w["point"].axes["k"], w["covers"]) for w in wanted] == [
        (46080, 6144, ["h1"]),
        (6144, 6144, ["h2"]),
        (6144, 23040, ["h3"]),
        (4096, 6144, ["h5"]),
    ]
    measure, tries, others = candidates.classify(tree, wanted)
    assert [(row["axes"]["n"], row["axes"]["k"]) for row in tries] == [
        (46080, 6144),
        (6144, 6144),
        (6144, 23040),
    ]
    assert [(one["axes"]["n"], one["tier"]) for one in others] == [(4096, "unkeyed")]
    assert "a is float16" in others[0]["why"]
    # what the sample launched for a shape is what that shape's own launches were
    assert [w["records"][0]["correlation"] for w in wanted] == [1, 2, 3, 5]


def test_a_point_that_needs_a_kernel_says_what_a_writer_of_one_starts_from(tree, monkeypatch, tmp_path):
    guarded = made(tree, GEMM, {"m": 64, "n": 50000, "k": 6144}, 1.8, source="GUARD = 50000\n")
    narrow = made(tree, GEMM, {"m": 64, "n": 4096, "k": 1536}, 1.4, source="GUARD = 4096\n")
    hold_made(tree, monkeypatch, GEMM, [narrow, guarded])
    ranks = [
        {"rank": 0, "launches": 4, "us": 40.0, "launches_per_step": 1.0, "us_per_step": 10.0, "share": 0.3},
        {"rank": 1, "launches": 4, "us": 36.0, "launches_per_step": 1.0, "us_per_step": 9.0, "share": 0.2},
    ]
    items = {"h1": gemm_item(1, 46080, 6144) | {"time": {"ranks": ranks}}}
    reviewed, evidence = diagnosed(tmp_path, gemm_row(), items, ["h1"])
    measure, tries, [one] = candidates.classify(
        tree, list(candidates.from_reviewed(tree, reviewed, evidence, []))
    )
    assert (measure, tries, one["tier"]) == ([], [], "write")
    target = one["target"]
    assert [bound["kind"] for bound in target["reference"]["error_bounds"]["out"]]
    assert "Baseline" in target["reference"]["and"]
    assert target["sample"] == {
        "launched": ["aiter::gemm_a16w16"],
        "scalars": {},
        "time": [
            {"item": "h1", "us_per_launch": 10.0, "launches_per_step": 1.0, "us_per_step": 10.0, "share": 0.3}
        ],
    }
    # two bytes an element: a and b are read, out is written
    assert target["bytes"] == {"read": 2 * (48 * 6144 + 46080 * 6144), "written": 2 * 48 * 46080}
    first, second = target["nearest"]
    assert (first["from"], second["from"]) == (guarded[0], narrow[0])
    assert first["keeps_it_from_serving"] == ["n is 50000, not 46080", "its code writes 50000"]
    assert first["measured"] == {"axes": {"m": 64}, "speedup": 1.8}
    assert "k is 1536, not 6144" in second["keeps_it_from_serving"]
    json.dumps(one)  # it goes into a file
