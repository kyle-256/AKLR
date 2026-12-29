"""One authorization for the machines of one run, in place of a go record for each job.

Whoever assigns the cards writes it before the run: ``request`` says what it is to hold the run to, ``sign`` writes it
beside an empty account of what was asked for. The provider of machines calls ``admit`` right before it asks for a
machine, and ``settle`` closes what was admitted. An authorization holds for one run: the first to start takes it.

It allows one more machine in place of one that was made and never ran the job. Once a job has run on a machine and not
ended well, nothing more is admitted: another try takes another authorization.

This holds our own programs to what was allowed. It is no defence against another process of the same user.
"""

import argparse
import contextlib
import fcntl
import json
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from discover import provider, repository  # noqa: E402
from discover.flow import state  # noqa: E402

MODEL = ("requests", "input_tokens", "output_tokens", "weighted_input_tokens")
# what the authorization is held against, each the digest of a file, of the programs or of where the run is
BOUND = ("run", "config", "runner", "head", "programs", "provider", "gate")
# what the one who signs fills in
LIMITS = ("machine_starts", "card_hours", "gpus", "job_s", "name_prefix", "queue_s", "model", "not_after")
KEYS = {*BOUND, *LIMITS, "by", "at"}
# how a job that was admitted ended: no machine was made; one was made and never ran the job; it ran and ended well; it
# ran and did not end well
ENDS = ("not_made", "never_ran", "succeeded", "failed")


class Refused(Exception):
    """Nothing is to be asked for on this authorization."""


def of_gate(words):
    """The digest of the files the words of the runner's gate name."""
    return state.digest_value([state.digest(word) for word in words or () if Path(word).is_file()])


def head():
    """The commit of the checkout these programs are."""
    done = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(repository.root()), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if done.returncode:
        raise Refused(f"the commit of these programs cannot be read: {done.stderr.strip()[:200]}")
    return done.stdout.strip()


def provider_file(name):
    """The file of the provider of machines the runner names."""
    return Path(__file__).with_name("fake_machine.py") if name == "fake" else Path(name).resolve()


def of_provider(name):
    """The digest of the provider of machines and of every program beside it, as what it sends with a job is there."""
    own = provider_file(name)
    beside = sorted(p for p in own.parent.iterdir() if p.suffix in (".py", ".sh") and p.is_file())
    return state.digest_value([(one.name, state.digest(one)) for one in [own, *beside]])


def bound(run, config, runner):
    """What an authorization of this run has to say of it: of the run's directory ``run``, its configuration, the
    runner's configuration, these programs, the provider of machines the runner names and the runner's gate."""
    settings = state.read_json(runner)
    return {
        "run": str(Path(run).resolve()),
        "config": state.digest(config),
        "runner": state.digest(runner),
        "head": head(),
        "programs": state.programs_digest(),
        "provider": of_provider(settings["provider"]),
        "gate": of_gate((settings.get("check") or {}).get("gate")),
    }


def _account(path):
    return Path(f"{path}.account")


def _read(path, what):
    try:
        path = Path(path)
        if path.is_symlink():
            raise ValueError("it is a link")
        return json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise Refused(f"{what} cannot be read at {path}: {type(error).__name__}: {error}") from error


def _number(value, kinds=(int,)):
    return type(value) in kinds and value > 0


def load(path):
    """The authorization at ``path``, in force now; or Refused."""
    said = _read(path, "the authorization")
    if not isinstance(said, dict) or set(said) != KEYS:
        raise Refused(f"the authorization has to hold {', '.join(sorted(KEYS))} and nothing else")
    wrong = [
        name for name in (*BOUND, "name_prefix", "by") if not (isinstance(said[name], str) and said[name])
    ]
    wrong += [name for name in ("machine_starts", "gpus", "job_s", "queue_s") if not _number(said[name])]
    wrong += [] if _number(said["card_hours"], (int, float)) else ["card_hours"]
    model = said["model"]
    if not (isinstance(model, dict) and set(model) == set(MODEL) and all(_number(v) for v in model.values())):
        wrong.append(f"model ({', '.join(MODEL)})")
    times = {}
    for name in ("at", "not_after"):
        try:
            times[name] = datetime.fromisoformat(said[name])
            if times[name].utcoffset() is None:
                wrong.append(f"{name} (no offset from UTC)")
        except (TypeError, ValueError):
            wrong.append(name)
    if wrong:
        raise Refused(f"wrong in the authorization: {', '.join(wrong)}")
    if datetime.now(UTC) > times["not_after"]:
        raise Refused(f"the authorization was good until {said['not_after']}")
    return said


@contextlib.contextmanager
def accounted(path):
    """The account of the authorization at ``path``, locked, and written back where the block ends well. It is made with
    the authorization: one that is not there, or is another's, says nothing of what was used, so nothing is admitted."""
    account = _account(path)
    try:
        lock = os.open(f"{account}.lock", os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as error:
        raise Refused(f"the account cannot be locked: {type(error).__name__}: {error}") from error
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        said = _read(account, "the account of the authorization")
        sound = isinstance(said, dict) and set(said) == {"authorization", "run_id", "asked"}
        if not sound or not isinstance(said["asked"], list):
            raise Refused(f"the account at {account} is not one")
        if said["authorization"] != state.digest(path):
            raise Refused("the authorization is not the one the account was opened for")
        held = json.dumps(said, sort_keys=True)
        yield said
        if json.dumps(said, sort_keys=True) != held:
            state.write_json(account, said)
    finally:
        os.close(lock)


def take(path, run_id):
    """Holds the authorization at ``path`` to the run ``run_id``: the first run to start takes it."""
    load(path)
    with accounted(path) as account:
        if account["run_id"] not in (None, run_id):
            raise Refused("the authorization was taken by another run")
        account["run_id"] = run_id


def used(account):
    """``(machine starts, card hours)`` the account counts."""
    counted = [one for one in account["asked"] if one["end"] != "not_made"]
    return len(counted), sum(one["card_hours"] for one in counted)


def made_since(machines, at):
    """How many of ``machines``, as the cluster lists them, were made at or after ``at``."""
    try:
        since = datetime.fromisoformat(at)
        return sum(datetime.fromisoformat(one["created"]) >= since for one in machines)
    except (KeyError, TypeError, ValueError) as error:
        raise Refused(f"the list of machines cannot be read: {type(error).__name__}: {error}") from error


def admit(job, dry=False, machines=None):
    """Admit one machine for ``job``, as the last thing before it is asked for; with ``dry``, only say whether it would
    be. job["grant"] holds what the run says of itself: {"path", "run_id", "config", "runner", "run"}, the last three the
    run's configuration file, the runner's and its directory. What is admitted is returned and put in
    job["grant"]["entry"], for ``settle`` to close. ``machines``: what the cluster lists under the name prefix, each
    with its "created" time, where the provider can ask; the starts are the larger of the account's and theirs."""
    try:
        said = job["grant"]
        path, run_id = said["path"], said["run_id"]
        gpus, seconds = job.get("gpus"), job["run_s"]
        now = bound(said["run"], said["config"], said["runner"])
        settings = state.read_json(said["runner"])["provider_settings"]
    except (KeyError, TypeError, OSError, ValueError) as error:
        raise Refused(f"the job does not say its run: {type(error).__name__}: {error}") from error
    grant = load(path)
    if changed := [name for name in BOUND if grant[name] != now[name]]:
        raise Refused(f"not what was authorized: {', '.join(changed)}")
    if settings.get("name_prefix") != grant["name_prefix"]:
        raise Refused("the machines' name prefix is not the authorized one")
    if not Path(job["out"]).resolve().is_relative_to(Path(grant["run"])):
        raise Refused("the job writes outside the authorized run")
    if gpus is None:
        gpus = json.loads(Path(job["plan"]).read_text()).get("gpus")
    if not _number(gpus) or gpus > grant["gpus"]:
        raise Refused(f"{gpus} cards for one job, {grant['gpus']} authorized")
    if not _number(seconds) or seconds > grant["job_s"]:
        raise Refused(f"{seconds} s for one job, {grant['job_s']} authorized")
    with accounted(path) as account:
        if account["run_id"] != run_id:
            raise Refused("the authorization was taken by another run, or by none")
        if any(one["end"] == "failed" for one in account["asked"]):
            raise Refused(
                "a job of this run ran and did not end well: another try takes another authorization"
            )
        if any(one["end"] is None for one in account["asked"]):
            raise Refused("a machine that was admitted before is not accounted for yet")
        starts, hours = used(account)
        if machines is not None:
            starts = max(starts, made_since(machines, grant["at"]))
        most = gpus * seconds / 3600
        if starts + 1 > grant["machine_starts"]:
            raise Refused(f"{starts} of {grant['machine_starts']} machine starts used")
        if hours + most > grant["card_hours"]:
            raise Refused(f"{hours:.2f} of {grant['card_hours']} card hours used, this may take {most:.2f}")
        if dry:
            return None
        entry = said["entry"] = uuid.uuid4().hex  # where whoever follows the machine finds what to settle
        account["asked"].append(
            {
                "entry": entry,
                "name": str(job.get("name")),
                "job": state.digest(job["job_dir"]) if job.get("job_dir") else state.digest(job["plan"]),
                "gpus": gpus,
                "run_s": seconds,
                "at": state.now(),
                "card_hours": most,
                "end": None,
            }
        )
    return entry


def settle(path, entry, end, held_s=None):
    """Closes the admitted entry: ``end`` of ENDS. ``held_s``: the seconds the machine was held where it is seen to be
    gone; else what was reserved stays counted. A machine that never ran the job counts as a start and no card hours."""
    if end not in ENDS:
        raise ValueError(f"an entry ends as one of {', '.join(ENDS)}")
    with accounted(path) as account:
        found = [one for one in account["asked"] if one["entry"] == entry]
        if len(found) != 1 or found[0]["end"] is not None:
            raise Refused("there is no open entry of that name in the account")
        one = found[0]
        one["end"] = end
        if end in ("not_made", "never_ran"):
            one["card_hours"] = 0
        elif held_s is not None:
            one["card_hours"] = one["gpus"] * min(held_s, one["run_s"]) / 3600


def request(run, config, runner):
    """What there is to sign for a run of ``config`` on ``runner`` in the directory ``run``: everything bound, and the
    limits left to the one who signs."""
    prefix = (state.read_json(runner).get("provider_settings") or {}).get("name_prefix")
    if not (isinstance(prefix, str) and prefix):
        raise Refused("the runner's provider_settings name no name_prefix, which an authorization is held to")
    said = bound(run, config, runner) | {name: None for name in LIMITS}
    return said | {"name_prefix": prefix}


def sign(asked, out, by):
    """Writes the authorization at ``out`` and its empty account; neither may be there."""
    said = asked | {"by": by, "at": datetime.now(UTC).isoformat(timespec="seconds")}
    out = Path(out).resolve()
    if out.exists() or _account(out).exists():
        raise Refused(f"{out} or its account is there already: an authorization is not written over")
    state.write_json(out, said)
    try:
        load(out)
    except Refused:
        out.unlink()
        raise
    state.write_json(_account(out), {"authorization": state.digest(out), "run_id": None, "asked": []})
    return said


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="discover.grant", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("do", choices=("sign", "show"))
    parser.add_argument(
        "--request", type=Path, help="what discover.flow request printed, with the limits filled in"
    )
    parser.add_argument("--out", type=Path, required=True, help="the authorization")
    parser.add_argument("--by")
    args = parser.parse_args(argv)
    try:
        if args.do == "sign":
            if not (args.request and args.by):
                parser.error("sign takes --request and --by")
            said = sign(_read(args.request, "the request"), args.out, args.by)
            print(json.dumps(said, indent=1))
        else:
            load(args.out)
            with accounted(args.out) as account:
                starts, hours = used(account)
                print(json.dumps(account | {"starts": starts, "card_hours": hours}, indent=1))
    except (Refused, provider.MachineError) as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
