"""The numbers of a patched call: what AKLR is given and what is done with what it writes. Each wrong route here
passes every check of wiring: it asks the op and hands back a tensor of the right shape."""

import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.patch import value_check, verdict  # noqa: E402


class Bound:
    def compare(self, actual, expected):
        close = torch.isclose(actual.float(), expected.float(), rtol=1e-4, atol=1e-4, equal_nan=True)
        return bool(close.all()), "past the bound"


class Out:
    error_bounds = ((None, Bound()),)


class Reference:
    def reference(self, *, a, b, trans_b, out_dtype, scale=1.0, **_):
        return {"out": (scale * (a.float() @ (b if trans_b else b.mT).float().mT)).to(out_dtype)}


class Gemm:
    contract_id, ranks, mutable_inputs, outputs, reference = "gemm@1.0", None, (), {"out": Out()}, Reference()


def gemm(a, b, trans_b=True, out_dtype=torch.float32, **more):
    """A route's call of AKLR, as the dispatcher's wrapper records one."""
    call = {"a": a, "b": b, "trans_b": trans_b, "out_dtype": out_dtype} | more
    with value_check.paused():
        out = torch.empty(a.shape[0], b.shape[0], dtype=out_dtype)
    value_check.asked(Gemm(), "dispatch", call, out, None)
    return out


def engine(x, y):
    return x.float() @ y.float().t()


def traced(function, rows=64, dtype=torch.bfloat16):
    inputs = {"x": torch.ones(rows, 16, dtype=dtype), "y": torch.ones(12, 16, dtype=dtype)}
    tape = value_check.Tape()
    value_check.CURRENT.append(tape)
    returned, error = None, None
    try:
        with tape:
            returned = function(**inputs)
    except RuntimeError as e:
        error = str(e)
    finally:
        value_check.CURRENT.pop()
    return value_check.Run(tape, inputs, returned, error)


def path_of(name):
    found = re.fullmatch(r"(\w+)(\.T)?", name)
    return found and (found[1], [], bool(found[2]))


STATED = {"a": "x", "b": "y", "trans_b": True, "out_dtype": "float32"}


def judged(route, native=engine, params=STATED, **shapes):
    return value_check.judged(Gemm(), traced(native, **shapes), traced(route, **shapes), params, path_of)


def right(x, y):
    return gemm(x, y)


def test_a_route_that_hands_the_arguments_over_matches_the_engine():
    seen = judged(right)
    assert seen["equal"] is True and seen["result_used"] is True and seen["reached"] is True
    assert seen["against"] == "native" and not seen["writes"] and not seen["narrows"]


def zero_weight(x, y):
    return gemm(x, torch.zeros_like(y))


def scaled_output(x, y):
    return gemm(x, y) * 2.0


def half_the_rows(x, y):
    out = gemm(x[: x.shape[0] // 2], y)
    return torch.cat([out, out])


def another_shape_garbage(x, y):
    if x.shape[0] != 64:
        return x.new_zeros((x.shape[0], y.shape[0]), dtype=torch.float32)
    return gemm(x, y)


def rows_reversed(x, y):
    return gemm(x.flip(0), y)


@pytest.mark.parametrize(
    ("route", "shapes"),
    [
        (zero_weight, {}),
        (scaled_output, {}),
        (half_the_rows, {}),
        (another_shape_garbage, {"rows": 32}),
        (rows_reversed, {}),
    ],
)
def test_wrong_numbers_differ(route, shapes):
    assert judged(route, **shapes)["equal"] is False


def discards_the_result(x, y):
    gemm(x, y)
    return x.float() @ y.float().t()


def adds_zero_times_the_result(x, y):
    return x.float() @ y.float().t() + 0 * gemm(x, y)


@pytest.mark.parametrize("route", [discards_the_result, adds_zero_times_the_result])
def test_a_result_that_does_not_depend_on_the_op_is_seen(route):
    assert judged(route)["result_used"] is False


def overwrites_the_weight(x, y):
    out = gemm(x, y)
    y.zero_()
    return out


def test_writing_an_argument_the_engine_leaves_is_seen():
    assert judged(overwrites_the_weight)["writes"] == ["y"]


def times_one(x, y):
    out = gemm(x, y)
    y.mul_(1.0)
    return out


def writes_back_through_a_view(x, y):
    out = gemm(x, y)
    y.t()[0].copy_(y.t()[0].clone())
    return out


def into_its_argument(x, y):
    """Gives AKLR a view of its own argument to write the result into."""
    out = x[:, : y.shape[0]]
    value_check.asked(
        Gemm(), "dispatch", {"a": x.clone(), "b": y, "trans_b": True, "out_dtype": x.dtype}, out, None
    )
    return out


@pytest.mark.parametrize(
    ("route", "written"),
    [(times_one, ["y"]), (writes_back_through_a_view, ["y"]), (into_its_argument, ["x"])],
)
def test_a_write_that_changes_no_value_is_still_a_write(route, written):
    assert judged(route)["writes"] == written


def writes_its_own_copies(x, y):
    y.clone().zero_()
    x.float().add_(1.0)
    return gemm(x, y)


def test_writing_a_copy_of_an_argument_writes_no_argument():
    assert not judged(writes_its_own_copies)["writes"]


def test_a_write_the_engine_makes_too_is_not_held_against_the_route():
    def engine_times_one(x, y):
        out = x.float() @ y.float().t()
        y.mul_(1.0)
        return out

    seen = judged(times_one, native=engine_times_one)
    assert not seen["writes"] and seen["equal"] is True


def casts_any_dtype(x, y):
    return gemm(x.to(torch.bfloat16), y.to(torch.bfloat16))


def test_narrowing_an_argument_the_engine_keeps_is_seen():
    narrows = judged(casts_any_dtype, dtype=torch.float32)["narrows"]
    assert narrows == ["x: float32 to bfloat16", "y: float32 to bfloat16"]
    assert not judged(casts_any_dtype)["narrows"]


def launches_its_own(x, y):
    raise RuntimeError("no card")


def test_without_the_engine_s_side_the_question_s_statement_is_the_other():
    seen = judged(right, native=launches_its_own)
    assert seen["equal"] is True and seen["against"] == "question" and "no card" in seen["engine_not_run"]
    assert judged(zero_weight, native=launches_its_own)["equal"] is False


def test_a_constant_the_question_states_otherwise_is_wrong():
    def doubled(x, y):
        return gemm(x, y, scale=2.0)

    seen = judged(doubled, native=launches_its_own, params=STATED | {"scale": 1.5})
    assert seen["equal"] is False and "scale" in seen["why"]


def test_a_constant_nothing_names_is_not_a_match():
    def nearly(x, y):
        return gemm(x, y, scale=1.0 + 1e-9)

    seen = judged(nearly)
    assert seen["equal"] is None and "scale" in seen["why"]


@pytest.mark.parametrize("native", [engine, launches_its_own])
def test_nothing_is_compared_where_neither_side_can_be_run(native):
    def launches(x, y):
        value_check.asked(Gemm(), "serving", {}, None, None)
        return torch.empty(x.shape[0], y.shape[0])

    seen = judged(launches, native=native, params={})
    assert seen["equal"] is None and seen["why"] and seen["cannot"] == "no_reference"


def test_a_statement_that_is_not_a_form_read_here_compares_nothing():
    seen = judged(right, native=launches_its_own, params={"a": "x.abs()", "b": "y"})
    assert seen["equal"] is None and "does not state" in seen["why"] and seen["cannot"] == "host"
    assert seen["cannot"] in verdict.CANNOT


def test_asking_whether_a_kernel_is_there_before_dispatching_is_no_launch():
    def asks_first(x, y):
        value_check.asked(Gemm(), "serving", {}, None, None)
        return gemm(x, y)

    assert judged(asks_first)["equal"] is True


def engine_with(eps):
    def native(x, y):
        out = engine(x, y)
        return torch.add(out, torch.zeros_like(out), alpha=eps)

    return native


def test_the_engine_s_own_constant_of_a_built_call_stands_over_the_question_s():
    def passes_on(x, y):
        return gemm(x, y, scale=1.5)

    def launches_with_scale(x, y):
        torch.ones(1).add_(1.5)
        raise RuntimeError("no card")

    seen = judged(passes_on, native=launches_with_scale, params=STATED | {"scale": 1.0 + 1e-3})
    assert seen["equal"] is True


@pytest.mark.parametrize(("written_out", "expected"), [(1.5, ["scale"]), (7.0, ["scale"]), (None, [])])
def test_a_constant_written_out_in_the_route_is_seen_when_the_engine_s_moves(written_out, expected):
    def route(value):
        def patched(x, y):
            return gemm(x, y, scale=written_out or value)

        return patched

    before = traced(engine_with(1.5)), traced(route(1.5))
    after = traced(engine_with(2.25)), traced(route(2.25))
    assert value_check.fixed_constants("gemm@1.0", before, after) == expected


@pytest.mark.parametrize(
    ("held", "found"),
    [
        ({"x": (64, 16), "self.y": (12, 16)}, True),
        ({"x": (64, 16), "self.y": (12, 8)}, False),
        ({"x": (64, 16), "a.y": (12, 16), "b.y": (12, 16)}, False),
        ({"x": (64, 16)}, False),
    ],
)
def test_a_sampled_argument_an_object_holds_is_found_by_name_and_shape_or_not_at_all(held, found):
    real = {name: torch.ones(shape) for name, shape in held.items()}
    call = value_check.stated_call({"a": "x", "b": "y"}, real, path_of, {"x": (64, 16), "y": (12, 16)})
    assert (call is not None and call["b"].shape == (12, 16)) if found else call is None
