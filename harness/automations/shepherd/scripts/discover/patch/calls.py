"""A sandboxed agent per question writes the outer arguments of a sampled call, seeing neither the patch nor AKLR.

    VENV/bin/python calls.py --repo REPO --base REV --engine-source DIR --targets HANDOFF_DIR --image IMAGE
        --out OUT --only ID ... [--tries 3] [--minutes N] [--sandbox-uid UID]

A profiler records the tensors the operators got, not the arguments of the Python function a route hangs on. What an
agent builds here is believed only by built_call.py's check, run in the serving image with no plugin hooked: the
engine's own function, run on it, reproduces the record along the sampled path. What was wrong goes back to a fresh
agent.
"""

import argparse
import concurrent.futures
import functools
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover import agents, endpoint, sandbox
from discover.patch import built_call, verify, write

FILE_LIMIT = 1 << 18
ENGINE = ("sglang/", "aiter/")
# said to the builder of a call that stands and is not complete
UNFINISHED = (
    "the call stands, and it is not complete: these objects lack attributes that the __init__ of their class sets "
    "(set_at); add them, with the values the source and the start command give"
)

PROMPT = """You are reconstructing one call inside a serving engine from a profiler's record, so that a program can
run the engine's own function again. Work only below {OUT}. The engine's installed source is {IN}/engine (the sglang
package); read it, do not change it.

```json
__CALL__
```

`function` was running when the profiler recorded the tensors of `recorded`: each is an argument the named operator
received inside it (`kernel_shapes::` and `launcher_shapes::` name a kernel launch instead of an operator). `stack`
is the sampled Python stack, innermost first; the function and what it called there is the path your call must take.
`values_at_this_call`, where given, are values of the function's state in the sample: build what you build so.
The server was started as `server` says, and its configuration is published to sglang.srt.runtime_context before
your code runs.

Write {OUT}/build.py:

    def build(torch, device):
        ...
        return [(args, kwargs), ...]  # called as function(*args, **kwargs); usually one entry

Tensors are fake ones (shape, dtype and stride, no values) made with torch on `device`: there is no GPU and there
are no weights, and kernels run nothing, so nothing may depend on a value. Build no more than the call needs. The
object the function is a method of is made with `object.__new__(cls)` (with `torch.nn.Module.__init__` for a module);
any other object is a types.SimpleNamespace with just the fields that are read (empty if none are), and None only
where the engine itself holds None: make no object of the engine's only to fill an attribute or an argument. One thing
is not left to what the function reads: where the object it is a method of, or an argument, is of a class of the
engine's, it holds every attribute that the __init__ of its class, and of the classes it inherits from, sets on every
way through it. Give each the value the source and the start command give it; where one cannot be determined, leave it
out and say in report.json's summary which, and why. Take sizes from the record and from how the server is
configured (what one rank holds, not the whole model). Change nothing of the engine's modules or classes, and do not
compute anything the function should compute.

It is accepted only if the function itself, run on what you built, issues every recorded operator with the recorded
shapes, dtypes and strides, through the same functions as the sampled stack. Where "around" names composite
operators for one of them, the card ran it inside those, and issuing one of those counts. You cannot run the engine
here. If an earlier attempt is in {OUT}/previous_build.py, {OUT}/problem.json says why it was not accepted: fix that.

When done, write {OUT}/report.json: {"built": true or false, "summary": "..."}. If it cannot be built, say why
instead of faking it.
"""


def around_said(native):
    """{"around": {operator: the composite ones it ran inside}} for the operators that every sampled launch had one
    around; nothing where no operator is such."""
    kinds = {}
    for chain in native.get("chains") or []:
        kinds.setdefault(chain[0], []).append(chain[1:])
    around = {op: sorted({o for one in found for o in one}) for op, found in kinds.items() if all(found)}
    return {"around": around} if around else {}


def asked(case):
    """What the agent is told: the record and the server, nothing of AKLR, the diagnosis's proposal or any patch."""
    site = case["call_site"]
    module = site["file"].removesuffix(".py").replace("/", ".")
    received = [(a["name"], built_call.as_received(a["seen"])) for a in case["args"] if a.get("seen")]
    recorded = [
        {"name": name, **{k: seen[k] for k in ("op", "position", "shape", "dtype", "stride")}}
        for name, seen in received
    ]
    served = case.get("server") or {}
    # which plugins the server loaded is no part of the engine's call
    env = {k: v for k, v in (served.get("env") or {}).items() if k != "SGLANG_PLUGINS"}
    return {
        "function": f"{module}.{site['function']}",
        "file": site["file"],
        "line": site["line"],
        "recorded": recorded,
        "operators": (case.get("native") or {}).get("ops") or [],
        **around_said(case.get("native") or {}),
        "stack": [f for f in case.get("stack") or [] if str(f.get("rel")).startswith(ENGINE)],
        "server": {"command": served.get("command"), "env": env},
    } | ({"values_at_this_call": case["declined"]["values"]} if case.get("declined") else {})


def judged(args, stage, records, cases, out, attempt, item):
    """(question, what the try was, the build.py it left, whether that stands) of one agent's ``(name, question)``."""
    name, i = item
    record, here = records[name], out / i
    here.mkdir(exist_ok=True)
    report = (record.pop("answer") or b"").decode(errors="replace")[:2000]
    tried = write.usage_of(record) | {"report": report}
    source = agents.left_by(stage.work / name, "build.py")
    if source is None or len(source) > FILE_LIMIT:
        return i, tried | {"why": record.get("not_started") or "no build.py was left"}, None, None
    (here / f"build.try{attempt}.py").write_bytes(source)
    case = cases[i] | {"builder": source.decode(errors="replace"), "build_only": True}
    checked = verify.check(args.repo, args.base, case, None, args.image, **write.taking(args.aiter_repo))
    tried |= {"why": checked.get("why"), "problem": checked.get("build"), "log": checked.get("log")}
    if left_out := checked.get("lacking"):
        tried["lacking"] = left_out
    return i, tried, source, bool(checked.get("built"))


def required(lacking):
    """Those of ``lacking`` that send a build back: the ones an argument of the call lacks, not what it holds."""
    return [
        {name: said for name, said in one.items() if name != "direct"} for one in lacking if one["direct"]
    ]


def problem_of(tried, built):
    """What the next try is told was wrong with this one."""
    left_out = {"lacking": needed} if (needed := required(tried.get("lacking") or [])) else {}
    if built:
        return {"why": UNFINISHED} | left_out
    return {name: tried.get(name) for name in ("why", "problem", "log")} | left_out


def arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("repo", "base", "engine-source", "targets", "image", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--only", nargs="+", required=True)
    parser.add_argument("--aiter-repo", help="a git repository of AITER, for the check (verify.py)")
    parser.add_argument("--tries", type=int, default=3)
    parser.add_argument("--minutes", type=int, default=20, help="of one agent")
    parser.add_argument(
        "--sandbox-uid", type=int, help="another unprivileged user than nobody for the agents"
    )
    parser.add_argument("--parallel", type=int, default=5, help="how many agents at once")
    parser.add_argument("--budget", help="what this program may ask of the model (JSON), else budget.json")
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    if args.sandbox_uid:
        sandbox.NOBODY = args.sandbox_uid
    cases = {i: json.loads(Path(args.targets, i, "case.json").read_text()) for i in args.only}
    out = Path(args.out)
    out.mkdir(parents=True)
    os.environ.setdefault("DISCOVER_STAGE_PARENT", "/var/tmp")
    stage, server = sandbox.Stage(), None
    rows = {i: {"id": i, "built": False, "tries": []} for i in args.only}
    try:
        stage.add_tool(shutil.which("claude"), "claude")
        stage.add_input(args.engine_source, "engine")
        if fault := agents.startup_fault(stage, "claude"):
            raise SystemExit(f"the agents' client does not start in its sandbox: {fault}")
        url, key, subscription = endpoint.credentials(os.environ)
        budget = endpoint.Budget.of(args.budget) if args.budget else endpoint.Budget.of()
        budget.keep(out / "model_use.jsonl")
        socket = stage.root / "model.sock"
        server = endpoint.start_endpoint(socket, url, key, agents.MODEL, budget, subscription)
        pending, given, started = list(args.only), {}, time.time()
        unfinished = {}  # id -> (source, all it lacks) of the build that stands and whose arguments lack the fewest
        for attempt in range(1, args.tries + 1):
            if not pending:
                break
            names = {f"{i}-try{attempt}": i for i in pending}
            prompts = {
                n: PROMPT.replace("__CALL__", json.dumps(asked(cases[i]), indent=1)) for n, i in names.items()
            }
            records = agents.run_agents(
                stage,
                prompts,
                socket,
                out / "logs",
                "report.json",
                args.minutes * 60,
                parallel=args.parallel,
                given={n: given.get(i, {}) for n, i in names.items()},
            )

            with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
                judge = functools.partial(judged, args, stage, records, cases, out, attempt)
                for i, tried, source, built in pool.map(judge, names.items()):
                    rows[i]["tries"].append(tried)
                    left_out = tried.get("lacking") or []
                    needed = required(left_out)
                    said = "built" if built else tried["why"]
                    said += f", {len(needed)} attributes of the arguments lacking" if needed else ""
                    print(f"try {attempt} {i}: {said}"[:300], flush=True)
                    if built and not needed:
                        rows[i] |= {"built": True} | ({"lacking": left_out} if left_out else {})
                        (out / i / "build.py").write_bytes(source)
                        pending.remove(i)
                        continue
                    if built and (i not in unfinished or len(needed) < len(required(unfinished[i][1]))):
                        unfinished[i] = (source, left_out)
                    if source is not None:
                        given[i] = {
                            "previous_build.py": source,
                            "problem.json": json.dumps(problem_of(tried, built), indent=1).encode(),
                        }
        for i in pending:
            if i in unfinished:  # it is used as it is, and what it lacks is on the record
                source, left_out = unfinished[i]
                rows[i] |= {"built": True, "lacking": left_out}
                (out / i / "build.py").write_bytes(source)
        summary = {
            "base": args.base,
            "model": agents.MODEL,
            "wall_seconds": round(time.time() - started),
            "model_use": budget.report(),
            "rows": list(rows.values()),
        }
        (out / "builds.json").write_text(json.dumps(summary, indent=1) + "\n")
    finally:
        if server:
            server.shutdown()
        stage.remove()
    return 0


if __name__ == "__main__":
    sys.exit(main())
