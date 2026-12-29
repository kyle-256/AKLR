"""A pytest plugin for the tests an agent writes of its change: a double put in an AKLR op's place takes only the
calls the op itself keys (the contract's fast key: the outputs its caller has to pass, dtypes, ranks, how the shapes
go together, strides). A double that allocates what the op leaves to its caller passes a route the op refuses. A call
the contract does not key reaches the double too, which then has to hand it back as the op would: a FallbackReason,
and nothing else.

    python -m pytest -p op_doubles ...

It holds the doubles set with pytest's monkeypatch. When the run ends it says which ops' doubles took a call their
contract keys, and of every test case how it ended and which of those ops took one during it."""

import functools
import inspect
import json
import pkgutil

# how the line that names the ops whose doubles were held begins, and the line of what every test case did
SAID = "AKLR op doubles held to their contracts: "
CASES_SAID = "AKLR op doubles by test case: "
HELD = set()
TOOK = {}  # test case -> the ops whose doubles took a keyed call during it
CASES = {}  # test case -> how it ended
NOW = [None]  # the test case that runs


def op_of(value):
    """The AKLR api function that ``value`` is, or stands for; None for anything else."""
    if isinstance(value, Held):
        return value.op
    dispatched = "_dispatcher" in getattr(value, "__globals__", {})
    return value if dispatched and hasattr(value, "fallback_reason") else None


class Held:
    """``double`` behind the key function of the contract that the api function ``op`` dispatches."""

    def __init__(self, op, double):
        from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator

        self.op, self.double = op, double
        self.contract = op.__globals__["_dispatcher"].contract
        # no device: a test's tensors are the CPU's
        self.fast_key = FastKeyFnGenerator(FastKeyCodec.from_contract(self.contract), None).generate()
        self.signature = inspect.signature(op)
        functools.update_wrapper(self, op, updated=())

    def __call__(self, *args, **kwargs):
        __tracebackhide__ = True  # what is printed of a refusal is the call that made it and why
        given = self.signature.bind(*args, **kwargs).arguments
        call = {p.name: given.get(p.name, p.default) for p in self.contract.api_params}
        if self.fast_key(call) is None:
            from aklr.core.runtime.dispatch import FallbackReason

            said = self.double(*args, **kwargs)
            if isinstance(said, FallbackReason):
                return said
            passed = ", ".join(name for name, value in call.items() if value is not None)
            raise AssertionError(
                f"{self.contract.contract_id} does not take this call (passed: {passed}), so its double may only "
                f"hand it back with a FallbackReason, as the op would; it returned {type(said).__name__}"
            )
        HELD.add(self.contract.contract_id)
        if NOW[0] is not None:
            TOOK.setdefault(NOW[0], set()).add(self.contract.contract_id)
        return self.double(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.__dict__["double"], name)


def holding(setattr_):
    """MonkeyPatch.setattr, holding a double that goes where an AKLR op is."""
    # pytest's mark for "no value given" is private, and its name differs between versions
    unsaid = inspect.signature(setattr_).parameters["value"].default

    def held(current, double):
        op = op_of(current)
        return Held(op, double) if op is not None and callable(double) and op_of(double) is None else double

    def held_setattr(self, target, name, value=unsaid, raising=True):
        if isinstance(target, str) and value is unsaid:
            # one dotted name and the double; what does not resolve is left for pytest to complain of
            path, _, attribute = target.rpartition(".")
            try:
                current = getattr(pkgutil.resolve_name(path), attribute)
            except (AttributeError, ImportError, ValueError):
                current = None
            name = held(current, name)
        elif isinstance(name, str):
            value = held(getattr(target, name, None), value)
        setattr_(self, target, name, value, raising=raising)

    return held_setattr


def pytest_configure(config):
    from _pytest import monkeypatch as patching

    patching.MonkeyPatch.setattr = holding(patching.MonkeyPatch.setattr)


def pytest_runtest_logstart(nodeid, location):
    NOW[0] = nodeid


def pytest_runtest_logreport(report):
    # the call of a case says how it ended; a setup or teardown that did not pass says otherwise
    if report.when == "call" or report.outcome != "passed":
        CASES[report.nodeid] = "xfail" if hasattr(report, "wasxfail") else report.outcome


def pytest_terminal_summary(terminalreporter):
    if HELD:
        terminalreporter.write_line(SAID + ", ".join(sorted(HELD)))
    cases = {case: [ended, sorted(TOOK.get(case, ()))] for case, ended in CASES.items()}
    terminalreporter.write_line(CASES_SAID + json.dumps(cases))
