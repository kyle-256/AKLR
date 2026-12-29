"""The command of discover/flow (see the package)."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover import grant, new_sample  # noqa: E402
from discover.flow import engine, rehearse, rounds, state  # noqa: E402
from discover.flow.stages import stages  # noqa: E402
from discover.trusted_tree import declare  # noqa: E402

FAULT_IDLE = 4  # a rehearsal whose fault did not take effect
GOAL = {"metric": "total_token_throughput", "repeats": 2, "max_noise": 0.05}
METRICS = ("total_token_throughput", "p90_ttft_ms", "p90_tpot_ms")
MODEL_LIMITS = grant.MODEL
# the limits that are the authorization's to give where the run has one
FROM_GRANT = ("machine_starts", "card_hours", "model")
# the words that say a run with no configuration file of the user's, beside --workload
SAID = ("runner", "concurrency", "goal", "repeats", "aiter_stack", "sample", "new_sample", "candidates")
CANDIDATES = 4


def arguments(argv):
    parser = argparse.ArgumentParser(
        prog="discover.flow", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", required=True, type=Path, help="the run's directory")
    parser.add_argument("--config", type=Path, help="flow.json")
    parser.add_argument(
        "--workload",
        help="<model>/<gpu setup>/<framework>/<isl>k<osl>k: in place of --config, with --runner and --concurrency; the "
        "configuration is written beside --out",
    )
    parser.add_argument("--runner", type=Path, help="with --workload: runner.json, the machine's set-up")
    parser.add_argument("--concurrency", type=int, help="with --workload")
    parser.add_argument("--goal", choices=METRICS, help=f"with --workload (default: {GOAL['metric']})")
    parser.add_argument(
        "--aiter-stack",
        choices=("image", "stack"),
        help="with --workload: say that this AITER is meant. It has to be the recipe's; ① asks for the word where AKLR "
        "cannot plug into every path of the image's",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        help=f"with --workload: how often each side of the comparison is measured (default: {GOAL['repeats']}, the least)",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        help=f"with --workload: how many are taken to the card (default: {CANDIDATES})",
    )
    kept = parser.add_mutually_exclusive_group()
    kept.add_argument(
        "--sample", help="with --workload: a kept sample's id (default: a kept one that fits, else new)"
    )
    kept.add_argument(
        "--new-sample", action="store_true", help="with --workload: sample again even where one fits"
    )
    parser.add_argument(
        "--grant",
        type=Path,
        help="the authorization of this run's machines (discover.grant): the limits on machines, card hours and the "
        "model come from it, and the configuration says none of them",
    )
    parser.add_argument(
        "--request-grant",
        type=Path,
        metavar="FILE",
        help="write what an authorization of this run has to say, its limits left to fill in, and start nothing",
    )
    parser.add_argument("--resume", action="store_true", help="go on with the run in --out")
    parser.add_argument(
        "--after",
        type=Path,
        metavar="RUN",
        help="the round that comes after that run, with its next/flow.json",
    )
    parser.add_argument(
        "--allow-new-programs",
        action="store_true",
        help="keep what stages left that ran before this repository's programs changed",
    )
    parser.add_argument("--redo", action="append", default=[], metavar="STAGE[:ITEM]")
    parser.add_argument("--until", metavar="STAGE", help="end after this stage; --resume goes on")
    parser.add_argument(
        "--add-limits",
        type=Path,
        metavar="RECORD",
        help='with --resume: a record {"add": {...}, "by", "why"} that raises what this run may spend; "queue_s" in it '
        "says how long to wait for a machine from then on",
    )
    parser.add_argument("--rehearse", action="store_true", help="no GPU, no model: stand-ins throughout")
    parser.add_argument(
        "--tree",
        type=Path,
        help="of a rehearsal (default: a checkout of this repository's commit, made for it)",
    )
    parser.add_argument("--setup", type=Path, help="of a rehearsal (default: <out>.setup)")
    parser.add_argument(
        "--records",
        type=Path,
        help="of a rehearsal: a card job that really ran (its job/ and machine/), for ⑧ on to read its records",
    )
    parser.add_argument(
        "--as-written",
        action="store_true",
        help="with --records: return them as the machine wrote them, its memory not judged again",
    )
    parser.add_argument(
        "--break", action="append", default=[], dest="broken", metavar="STAGE:FAULT", help="of a rehearsal"
    )
    args = parser.parse_args(argv)
    if args.workload:
        if args.config or args.rehearse or args.after:
            parser.error("--workload is in place of --config, and goes with no rehearsal or later round")
        if not (args.runner and args.concurrency):
            parser.error("--workload takes --runner and --concurrency")
        if not (args.grant or args.request_grant):
            parser.error("--workload takes --grant, or --request-grant: the limits are the authorization's")
    elif given := [n for n in SAID if getattr(args, n) is not None and getattr(args, n) is not False]:
        parser.error(f"--{given[0].replace('_', '-')} goes with --workload")
    elif args.rehearse == bool(args.config):
        parser.error("give --config, --workload, or --rehearse which writes its own")
    if args.broken and not args.rehearse:
        parser.error("--break is for a rehearsal")
    if (args.records or args.as_written) and not args.rehearse:
        parser.error("--records is for a rehearsal")
    if args.as_written and not args.records:
        parser.error("--as-written goes with --records")
    if args.after and args.rehearse:
        parser.error("--after goes with the --config that run left in next/")
    if (args.grant or args.request_grant) and (args.rehearse or args.after or args.add_limits):
        parser.error("an authorization goes with --config alone: no rehearsal, later round or added limits")
    if args.grant and args.request_grant:
        parser.error("an authorization is asked for or used, not both")
    if "sample" in args.redo:  # a sample is taken again only where ① is asked again for one
        args.redo.append("preflight")
    args.faults = {}
    for said in args.broken:
        name, _, fault = said.partition(":")
        if fault not in rehearse.FAULTS.get(name, ()):
            known = ", ".join(f"{n}:{f}" for n, faults in rehearse.FAULTS.items() for f in faults)
            parser.error(f"--break takes one of: {known}")
        args.faults[name] = fault
    return args


def write_config(args):
    """The configuration of a run said on the command line, written beside its directory once: the authorization holds
    the run to it, so the same words go on with the run and other words are another run."""
    runner = args.runner.resolve()
    try:
        settings = new_sample.settings_of(runner)
    except new_sample.Stop as stop:
        raise engine.Refused(stop.why) from stop
    said = {
        "runner": str(runner),
        "samples": str(Path(settings["keep"]) / "samples.json"),
        "workload": args.workload,
        "concurrency": args.concurrency,
        "sample": args.sample or "new",
        "again": args.new_sample,
        "base_commit": engine.tree_commit(settings["tree"]),
        "goal": {"repeats": GOAL["repeats"] if args.repeats is None else args.repeats},
        "limits": {"candidates": CANDIDATES if args.candidates is None else args.candidates, "rounds": 1},
    }
    if args.goal:
        said["goal"]["metric"] = args.goal
    if args.aiter_stack:
        said["aiter_stack"] = args.aiter_stack
    out = args.out.resolve()
    path = out.with_name(out.name + ".flow.json")
    try:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            state.write_json(path, said)
        elif state.read_json(path) != said:
            why = f"{path} says another run than these words: give the same ones, or another --out"
            raise engine.Refused(why)
    except (OSError, ValueError) as error:
        raise engine.Refused(f"the configuration at {path} cannot be read or written: {error}") from error
    return path


def load(path, granted=None):
    """The configuration of a run, with its defaults filled in and its paths resolved; or engine.Refused. ``granted``:
    the limits of FROM_GRANT where an authorization gives them, and the configuration then says none of them."""
    path = Path(path).resolve()
    try:
        said = state.read_json(path)
        for name in ("runner", "samples"):
            said[name] = str((path.parent / said[name]).resolve())
        said.setdefault("sample", "new")
        said.setdefault("again", False)
        said["goal"] = GOAL | {"points": [said["concurrency"]]} | said.get("goal", {})
        goal, limits = said["goal"], said["limits"]
        wrong = []
        if granted is not None:
            wrong += [f"limits.{n} (the authorization gives it)" for n in FROM_GRANT if n in limits]
            limits = said["limits"] = limits | granted
        wrong += [n for n in ("workload", "sample") if not isinstance(said[n], str)]
        wrong += [] if said.get("aiter_stack") in (None, "image", "stack") else ["aiter_stack"]
        wrong += [] if type(said["concurrency"]) is int else ["concurrency"]
        wrong += [] if "gpus" not in said or type(said["gpus"]) is int and said["gpus"] >= 1 else ["gpus"]
        wrong += [] if goal["metric"] in METRICS else ["goal.metric"]
        wrong += [] if type(goal["repeats"]) is int and goal["repeats"] >= 2 else ["goal.repeats"]
        wrong += [] if 0 < goal["max_noise"] < 1 else ["goal.max_noise"]
        points = goal["points"]
        wrong += [] if points and all(type(p) is int for p in points) else ["goal.points"]
        wrong += [
            f"limits.{n}" for n in ("machine_starts", "card_hours") if type(limits[n]) not in (int, float)
        ]
        wrong += (
            [] if type(limits["candidates"]) is int and limits["candidates"] >= 1 else ["limits.candidates"]
        )
        model = limits["model"]
        counted = type(model) is dict and set(model) == set(MODEL_LIMITS)
        counted = counted and all(type(model[n]) is int and model[n] >= 0 for n in MODEL_LIMITS)
        wrong += [] if counted else [f"limits.model (needs {', '.join(MODEL_LIMITS)})"]
        wrong += [] if type(limits["rounds"]) is int and limits["rounds"] >= 1 else ["limits.rounds"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise engine.Refused(f"the configuration cannot be read: {type(error).__name__}: {error}") from error
    if wrong:
        raise engine.Refused(f"wrong in the configuration: {', '.join(wrong)}")
    return said


def main(argv=None):
    args = arguments(argv)
    try:
        if args.workload:
            args.config = write_config(args)
        elif args.rehearse:
            setup = args.setup or args.out.with_name(args.out.name + ".setup")
            args.config = rehearse.set_up(setup, args.tree, args.faults, args.records, args.as_written)
        authorization, granted = None, None
        if args.grant:
            authorization = grant.load(args.grant)
            granted = {name: authorization[name] for name in FROM_GRANT}
        elif args.request_grant:
            granted = {"machine_starts": 0, "card_hours": 0, "model": dict.fromkeys(MODEL_LIMITS, 0)}
        config = load(args.config, granted)
        try:
            runner = new_sample.settings_of(config["runner"])
        except new_sample.Stop as stop:
            raise engine.Refused(stop.why) from stop
        if args.request_grant:
            state.write_json(args.request_grant, grant.request(args.out, args.config, config["runner"]))
            print(f"what to authorize: {args.request_grant}", flush=True)
            return engine.COMPLETE
        if authorization:
            now = grant.bound(args.out, args.config, config["runner"])
            if changed := [name for name in grant.BOUND if authorization[name] != now[name]]:
                raise engine.Refused(f"not what was authorized: {', '.join(changed)}")
        after = None
        if args.after:
            after = rounds.follow(args.after, config, args.out, args.resume, runner)
        fixed = {
            "config": state.digest(args.config),
            "runner": state.digest(config["runner"]),
            "tree": engine.tree_commit(runner["tree"]),
        }
        if after:
            fixed["after"] = after["sha256"]
        pinned = config.get("base_commit")
        if not pinned and not runner.get("rehearsal"):
            raise engine.Refused(
                "a real run names the commit of its AKLR tree: base_commit in the configuration"
            )
        if pinned and pinned != fixed["tree"]:
            raise engine.Refused(
                f"the runner's tree is at {fixed['tree'][:12]}, not at base_commit {pinned[:12]}"
            )
        # the programs this starts are run as modules of this package, and import only the tree the run is on
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [str(rehearse.SCRIPTS), *filter(None, [os.environ.get("PYTHONPATH")])]
        )
        declare(runner["tree"], fixed["tree"])
        context = engine.Context(
            state.Records(args.out),
            config,
            runner,
            config["runner"],
            config["samples"],
            fixed,
            args.faults,
        )
        context.after = after
        if authorization:
            context.grant, context.grant_file = authorization, args.grant.resolve()
            context.config_file = args.config.resolve()
        ended = engine.run(
            stages(),
            context,
            fixed,
            resume=args.resume,
            allow_new_programs=args.allow_new_programs,
            redo=args.redo,
            until=args.until,
            add_limits=args.add_limits,
        )
    except (engine.Refused, rounds.Refused, grant.Refused) as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return engine.REFUSED
    print(f"report: {context.out / 'report.md'}", flush=True)
    order = [stage.name for stage in stages()]
    if args.faults and ended != engine.STOPPED and (idle := rehearse.idle_faults(context, order, args.until)):
        said = f"asked to break {', '.join(idle)} and nothing shows it: this rehearsal shows nothing"
        print(said, file=sys.stderr)
        return FAULT_IDLE
    return ended


if __name__ == "__main__":
    sys.exit(main())
