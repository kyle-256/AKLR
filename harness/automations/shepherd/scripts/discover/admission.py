"""Admits a captured sample, or says what keeps it out.

    python3 -B -m discover.admission <plan.json> <out> <admission.json> --tree <AKLR tree of the plan's commit>

<out> holds capture/, the profile command's folder, baseline/, the measure command's, and preflight.json, the
dependency check's record. Nothing is run on a machine.
Written: <admission.json>, the record discover.verdicts reads; <out>/step_time.json, the record of discover.gates; and
<out>/admission_check.json, the report of the evidence check.

The checks, each of them said once:

  sample_present     the listing of the sample is readable, is of the planned workload and concurrency, and what it names
                     is there, with the served sources; the folder holds no link
  baseline_present   two repetitions or more without the profiler, of the planned commit, launched and served as the
                     captured server was, and the manifest's launch block says those two launches
  capture_check      the AITER is accounted for, the processes that ran the model say they loaded what was planned with
                     AKLR on, and the evidence check finds nothing wrong with the sample but what lost_kernels covers
  lost_kernels       the evidence check read the sample and every kernel it has to have is recorded
  disturbance_gate   outside its windows the captured server ran as fast as the baseline (discover.gates)
  step_time          there is a step time that shares can be taken of
  route_record       the served processes left what their routes read

A record that is missing has not passed: no launch or AITER block in the manifest, a server that did not print its
arguments, or printed them empty or so that they cannot be read. Nothing is filled in or guessed.

The launch of the baseline is compared with the capture's here, from the run records and the server logs themselves;
the manifest's account of it has to say the same. A comparison ends as alike, different, or not to be verified, and
only the first passes:
  - the baseline is the two measured runs 1-A and 2-A, each with its server log and a result with every request done
  - the commands and the environments the two runs recorded are the same
  - what each server printed of itself shows the command it was started with, option by option; a value written as
    ${...} or as JSON only has to be there. vLLM leaves out an option whose value is its default: such an option passes
    only where the sample's own vLLM sources give that value as the default (engine_defaults.py), and the record says
    which files and lines, since the logs cannot show it
  - the captured server and each measured one printed the same, but for the arguments listed below
The served AITER is held against three records: the dependency check made before dispatch (preflight.json), the one
made on the machine before anything was installed (manifest.json, aiter.dependency_check) and what was found installed
(manifest.json, aiter). The source has to be the plan's in all of them, the version there in all three and the same, the
commit there in both checks and the same, and the same as the package's where the package names one; where it names
none, the record says the commit is the checks' alone. A stack AITER has to name the commit that the tree's stack.json
pins.

A check that cannot be made has not passed either.

Exit codes: 0 admitted; 3 a check did not pass; 2 it cannot be judged (no readable plan, no tree, no evidence check).
"""

import argparse
import ast
import collections
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from discover import engine_defaults, evidence_modules, gates, registry, verdicts

# the measured runs a baseline is made of
RUNS = ("1-A", "2-A")
# the line each server prints its arguments on
SAID = {"vllm": "non-default args: ", "sglang": "server_args="}
# arguments every start picks anew
PER_START = {"vllm": {"port"}, "sglang": {"port", "random_seed"}}
# arguments the profile command sets on the captured server alone, with what the baseline's server has to say instead
PROBES = {
    "vllm": {"profiler_config": "None"},
    "sglang": {"enable_profile_cuda_graph": "False", "admin_api_key": "None"},
}
ALLOWED = set.union(*PER_START.values(), *PROBES.values())
# what a statement has to name, whatever the command gives (any one name of a group); SGLang prints every argument,
# vLLM those that are not at their default
REQUIRED = {
    "vllm": [("model", "model_tag")],
    "sglang": [
        ("model_path",),
        ("tp_size",),
        ("mem_fraction_static",),
        ("chunked_prefill_size",),
        ("cuda_graph_config",),
    ],
}
# options the server prints under another name than the command gives: the aliases and renamed options of SGLang's
# argument definitions (srt/arg_groups), which prints the field's name
ALIASES = {
    "vllm": {},
    "sglang": {
        "model": "model_path",
        "nccl_init_addr": "dist_init_addr",
        "tensor_parallel_size": "tp_size",
        "data_parallel_size": "dp_size",
        "pipeline_parallel_size": "pp_size",
        "decode_context_parallel_size": "dcp_size",
        "attention_data_parallel_size": "attn_dp_size",
        "attention_context_parallel_size": "attn_cp_size",
        "moe_data_parallel_size": "moe_dp_size",
        "expert_parallel_size": "ep_size",
        "ep": "ep_size",
        "elastic_ep_join_mode": "ep_join_mode",
        "elastic_ep_join_rank_offset": "ep_join_rank_offset",
        "speculative_draft_model": "speculative_draft_model_path",
        "context_bucket": "cuda_graph_prefill_max_context",
        "enable_hicache": "enable_hierarchical_cache",
        "hierarchical_sparse_attention_extra_config": "hisparse_config",
        "fp8_gemm_backend": "fp8_gemm_runner_backend",
        "fp4_gemm_backend": "fp4_gemm_runner_backend",
    },
}
# an argument the engine changes after reading it: being there, and alike on both sides, is all that is asked
REWRITTEN = {"vllm": set(), "sglang": {"mem_fraction_static"}}
# the architectures of a draft for which SGLang serves EAGLE and NEXTN as FROZEN_KV_MTP
GEMMA4_DRAFTS = {"Gemma4AssistantForCausalLM", "Gemma4UnifiedAssistantForCausalLM"}
# the algorithms, as printed, whose handler makes the draft tokens the steps and one where top-k is one
LINEAR_WIDTH = {"'EAGLE'", "'EAGLE3'", "'STANDALONE'"}
# a quoted string, or the text an object prints of itself (<...>), in the order they come
TOKENS = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|<(?:[^<>]|<[^<>]*>)*>""")
COLOUR = re.compile(r"\x1b\[[0-9;]*m")
# a run's own copy of the version it serves, the one path that differs between two runs by where they were made
RUN_COPY = re.compile(r"/.*/work/(versions/\w+)")
ROUTE_ATTRS = "route_attrs.*.json"
PROCESS_RECORDS = "processes/process.*.json"
# the events of a trace that the process's own threads record, under its pid; a card's are under the card's index
HOST_EVENTS = {"cpu_op", "cuda_driver", "cuda_runtime", "python_function", "user_annotation"}


class Unjudged(Exception):
    """The sample cannot be judged at all."""


class Failed(Exception):
    """A check did not pass; the message says why."""


def need(met, why):
    if not met:
        raise Failed(why)


def evidence():
    """The modules of the evidence check (evidence_modules.py: under names of their own)."""
    folder = evidence_modules.FOLDER
    if not (folder / "check.py").is_file():
        raise Unjudged(
            f"{folder} holds no evidence check: the tree of discover has to hold discover/evidence"
        )
    return evidence_modules.load("capture", "check", "route_record")


def read(path):
    said = verdicts.read(path)
    need(isinstance(said, dict), f"{path.name} is not there or is not a JSON object")
    return said


def links_in(folder):
    return sorted(
        str(Path(base, name).relative_to(folder))
        for base, folders, files in os.walk(folder)
        for name in folders + files
        if Path(base, name).is_symlink()
    )


def sample_present(run):
    folder = run.out / "capture"
    need(folder.is_dir() and not folder.is_symlink(), "there is no capture folder")
    need(not (links := links_in(folder)), f"the capture folder holds links, e.g. {links[:3]}")
    sample = run.capture.load(folder)
    wanted = (run.plan["workload"], run.plan["concurrency"])
    need(
        (sample.workload, sample.requests_in_flight) == wanted,
        f"the sample is of {sample.workload} at {sample.requests_in_flight}, the plan of {wanted[0]} at {wanted[1]}",
    )
    need(sample.traces.get("decode"), "the sample lists no timed decode trace")
    if sample.eager:
        need(
            not (bare := sorted(set(sample.traces) - set(sample.evidence))),
            f"no window with stacks of {bare}",
        )
    listed = [*sample.traces.values(), *sample.evidence.values(), sample.captures]
    named = [one["path"] for held in listed for one in held]
    need(not (gone := [p.name for p in named if not p.is_file()]), f"listed and not there: {gone[:3]}")
    for name in (run.framework, "aiter"):
        need((folder / "sources" / name).is_dir(), f"the sample holds no sources/{name}")
    need((folder / "results.json").is_file(), "the sample has no results.json")
    ended = read(folder / "results.json").get("outcome")
    need(ended == "captured", f"the sample's own results.json says its run ended {ended!r}, not 'captured'")
    return f"phases {sorted(sample.traces)}", {"files": len(named)}


def statement(text):
    """{argument: its value as written} of one printed dict. A value may be the text of an object: it is compared as
    text and never evaluated."""
    text = TOKENS.sub(lambda m: repr(m[0]) if m[0].startswith("<") else m[0], text)
    held = ast.parse(text, mode="eval").body
    if not isinstance(held, ast.Dict) or not held.keys:
        raise ValueError("an empty statement")
    names = [key.value if isinstance(key, ast.Constant) else None for key in held.keys]
    if not all(isinstance(name, str) for name in names) or len(set(names)) != len(names):
        raise ValueError("an argument is named twice, or not at all")
    return {name: ast.unparse(value) for name, value in zip(names, held.values)}


def server_arguments(framework, log):
    """What the server of a log said it was started with, the same every time it said it."""
    where = f"{log.parent.name}/{log.name}"
    need(log.is_file(), f"there is no {where}")
    marker, said = SAID[framework] + "{", []
    with log.open(errors="replace") as lines:
        for line in lines:
            line = COLOUR.sub("", line)
            if marker in line:
                try:
                    said.append(statement("{" + line.split(marker, 1)[1].strip()))
                except (SyntaxError, ValueError) as error:
                    why = str(error) if isinstance(error, ValueError) else "it is cut off or not a dict"
                    raise Failed(f"the arguments {where} prints cannot be read: {why}") from None
    need(said, f"{where} does not say what its server was given")
    need(all(one == said[0] for one in said), f"{where} has two sets of arguments")
    return said[0]


def options_of(command):
    """{option: the words that follow it} of a launch command."""
    found, words = {}, None
    for word in command:
        if word.startswith("--"):
            name, given, value = word[2:].partition("=")
            words = found[name.replace("-", "_")] = [value] if given else []
        elif words is not None:
            words.append(word)
    return found


def same_value(word, printed):
    """Whether a word of the command and a value the server printed say the same."""
    if isinstance(printed, bool):
        return word.lower() == str(printed).lower()
    if isinstance(printed, int | float):
        try:
            return float(word) == printed
        except ValueError:
            return False
    return isinstance(printed, str) and word == printed


def field_of(framework, option, said):
    """The name the server prints an option of the command under, or None where that cannot be told."""
    aliases = ALIASES[framework]
    if option in aliases:
        return aliases[option]
    if option in said or framework != "sglang":
        return option if option in said else None
    # argparse takes a prefix of one option for that option. SGLang prints every argument, so the prefix can be looked
    # for among what it prints; vLLM prints only some, where a prefix would prove nothing
    meant = {aliases.get(name, name) for name in (*said, *aliases) if name.startswith(option)}
    return meant.pop() if len(meant) == 1 else None


def eagle_resolved(given, said, draft):
    """(what SGLang serves a command's EAGLE or NEXTN as, why that cannot be told). It is FROZEN_KV_MTP where the draft
    the command gives is a Gemma 4 assistant, and EAGLE otherwise. SGLang decides this before it fills in a draft path
    of its own (the target's, for some architectures), so without a draft in the command it is EAGLE whatever path is
    printed. ``given``: the names the command's options are printed under; ``draft``: (the path the sample's copy of the
    draft's config.json was taken from, the architectures that file names), None where the sample holds none."""
    if other := {"config", "decrypted_draft_config_file"}.intersection(given):
        return (
            None,
            f"the command gives {', '.join(sorted(other))}, which can name another draft than it shows",
        )
    if "speculative_draft_model_path" not in given:
        return "EAGLE", None
    if draft is None:
        return None, "the sample holds no config.json of the draft"
    path, architectures = draft
    if said.get("speculative_draft_model_path") != repr(path):
        return None, "the sample's config.json of the draft is not of the path the server says"
    return "FROZEN_KV_MTP" if GEMMA4_DRAFTS.intersection(architectures) else "EAGLE", None


def other_spellings(framework, name, word, said):
    """The values a server may print for a word of the command that it rewrites, where SGLang's argument resolution
    changes what was given (srt/arg_groups, declare_resolution). What it rewrites only for other hardware, DP attention,
    a model without chunked prefill or a hierarchical cache is not listed: such a sample does not pass."""
    if framework != "sglang":
        return []
    if name == "speculative_algorithm":
        return [word.upper()]  # put in capitals; EAGLE and NEXTN go through eagle_resolved
    steps = said.get("speculative_num_steps", "")
    if (
        name == "speculative_num_draft_tokens"
        and said.get("speculative_algorithm") in LINEAR_WIDTH
        and said.get("speculative_eagle_topk") == "1"
        and steps.isdigit()
    ):
        # without a tree of candidates the verified width is the number of steps and one
        return [str(int(steps) + 1)]
    return []


def command_shown(framework, command, said, draft=None, sources=None, proofs=None):
    """How far a server's statement shows that it was started with ``command``: (what it contradicts, what it cannot
    show, what the command gives that the statement cannot prove: not printed, or put over by the engine). ``sources``:
    the sample's vLLM sources, which alone can show that an option vLLM did not print is its default; ``proofs`` is
    filled with where they show it."""
    differs, untold, unprinted = [], [], []
    for names in REQUIRED[framework]:
        if all(said.get(name) in (None, "None", "''") for name in names):
            untold.append(f"no {' or '.join(names)} is printed")
    if not set(said) - ALLOWED:
        untold.append("nothing but arguments that may differ is printed")
    options = options_of(command)
    given = {field_of(framework, option, said) or option for option in options}
    for option, words in options.items():
        name, off = field_of(framework, option, said), False
        # --no-x is printed as x being off
        if name is None and not words and option.startswith("no_"):
            name, off = field_of(framework, option[3:], said), True
        if name not in said:
            # only vLLM leaves an argument out, where it is the default; SGLang prints every one
            if framework != "vllm" or sources is None:
                untold.append(f"{option} is not printed")
                continue
            try:
                proof = engine_defaults.unprinted(sources, option, words)
            except engine_defaults.Unread as why:
                untold.append(f"{option} is not printed, and {why}")
                continue
            unprinted.append(f"{option}={' '.join(words)}" if words else option)
            if proofs is not None:
                proofs[option] = proof
            continue
        if name in REWRITTEN[framework] or any("${" in word or word.startswith(("{", "[")) for word in words):
            continue
        try:
            printed = ast.literal_eval(said[name])
        except (SyntaxError, ValueError):
            untold.append(f"{name} is not printed as a value")
            continue
        word = words[0].upper() if len(words) == 1 else None
        if framework == "sglang" and name == "speculative_algorithm" and word in ("EAGLE", "NEXTN"):
            served, why = eagle_resolved(given, said, draft)
            if why:
                untold.append(f"what {word} is served as: {why}")
            elif printed != served:
                differs.append(
                    f"the command gives {name} {words[0]}, the server says {said[name]}, not {served}"
                )
            continue
        if not words:
            alike = printed is (not off)
        elif isinstance(printed, list | tuple):
            alike = len(printed) == len(words) and all(map(same_value, words, printed))
        else:
            alike = len(words) == 1 and same_value(words[0], printed)
        if not alike and len(words) == 1:
            alike = any(
                same_value(other, printed) for other in other_spellings(framework, name, words[0], said)
            )
            if alike and name == "speculative_num_draft_tokens":
                unprinted.append(f"{name}={words[0]}")  # the engine puts its own width over the command's
        if not alike:
            given = " ".join(words) or ("off" if off else "on")
            differs.append(f"the command gives {name} {given}, the server says {said[name]}")
    return differs, untold, unprinted


def served_apart(framework, captured, baseline):
    """The arguments two servers differ in that no list allows."""
    absent = object()
    apart = []
    for name in sorted(set(captured) | set(baseline)):
        ours, theirs = captured.get(name, absent), baseline.get(name, absent)
        if ours == theirs or name in PER_START[framework]:
            continue
        if name in PROBES[framework] and (theirs is absent or theirs == PROBES[framework][name]):
            continue
        apart.append(name)
    return apart


def agreed(differs, untold):
    """A comparison passes only where nothing differs and nothing could not be verified."""
    reasons = [("different", differs), ("cannot be verified", untold)]
    need(
        not (differs or untold), " | ".join(f"{kind}: {'; '.join(found)}" for kind, found in reasons if found)
    )


def draft_config(run):
    """(the path a draft's config.json was copied from, the architectures the copy names), or None where the sample
    holds no copy that can be read and is the one the manifest describes. The manifest's own word on the architectures
    is not taken."""
    try:
        entry = read(run.out / "capture/manifest.json")["launch"]["reported_arguments"]["draft_config"]
        data = (run.out / "capture/draft_config.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            return None
        architectures = json.loads(data)["architectures"]
        if not (isinstance(architectures, list) and all(isinstance(name, str) for name in architectures)):
            return None
        return str(entry["of"]), architectures
    except (Failed, OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def launch_of(results, name):
    """(command, environment) the run recorded for its server."""
    launch = results["versions"]["A"]["launch"]
    env = dict(launch["env"])
    if "PYTHONPATH" in env:
        entries = env["PYTHONPATH"].split(":")
        env["PYTHONPATH"] = ":".join(m[1] if (m := RUN_COPY.fullmatch(e)) else e for e in entries)
    need(isinstance(launch["command"], list) and launch["command"], f"{name}/results.json records no command")
    return launch["command"], env


def launch_block(run, recorded, arguments, unproven):
    """(what differs, what cannot be verified) of the manifest's own account of the two launches. ``arguments``: the
    names the servers were found to differ in, as (not allowed, allowed), or None where a log was not read."""
    said = read(run.out / "capture/manifest.json").get("launch")
    if not (isinstance(said, dict) and all(isinstance(said.get(name), dict) for name in recorded)):
        return [], ["manifest.json has no launch block"]
    differs = []
    if said.get("same_but_probes") is not True:
        differs.append("manifest.json does not say the two servers were launched alike but for the probes")
    for name, results in recorded.items():
        launch = results["versions"]["A"]["launch"]
        if any(said[name].get(key) != launch.get(key) for key in ("command", "env")):
            differs.append(f"manifest.json's launch.{name} is not what that run's results.json recorded")
    reported = said.get("reported_arguments")
    if not isinstance(reported, dict):
        return differs, ["manifest.json's launch block has no reported_arguments"]
    if arguments is not None and (reported.get("differing"), reported.get("differing_allowed")) != arguments:
        differs.append("manifest.json's launch.reported_arguments are not what the server logs say")
    listed = reported.get("unproven") or []
    if arguments is not None and sorted(listed) != sorted(unproven):
        differs.append(f"manifest.json lists {listed} as unproven, the server logs leave {sorted(unproven)}")
    return differs, []


def measured_runs(run, differs, untold):
    """The folders of the measured runs, after saying what is missing from them."""
    kept = run.out / "baseline/repetitions"
    there = sorted(path.name for path in kept.iterdir()) if kept.is_dir() else []
    if there != list(RUNS):
        untold.append(f"the baseline is of {', '.join(there) or 'no run'}, not of {' and '.join(RUNS)}")
    point = Path(run.plan["workload"].rsplit("/", 1)[-1], f"c{run.plan['concurrency']}")
    for name in there:
        folder = kept / name
        if list(folder.glob("*/c*/result.json")) != [folder / point / "result.json"]:
            untold.append(f"{name} does not hold the one result.json, at {point}")
        else:
            said = verdicts.read(folder / point / "result.json")
            said = said if isinstance(said, dict) else {}
            asked, done = said.get("num_prompts"), said.get("completed")
            if type(done) is not int or done < 1 or done != asked:
                untold.append(f"{name} completed {done} of {asked} requests")
        if not (folder / point / "client.log").is_file():
            untold.append(f"{name} has no client.log at {point}")
    return [kept / name for name in there]


def baseline_present(run):
    ours, theirs = read(run.out / "capture/results.json"), read(run.out / "baseline/results.json")
    need(theirs.get("outcome") == "measured", f"the baseline's outcome is {theirs.get('outcome')!r}")
    for name, results in (("capture", ours), ("baseline", theirs)):
        need(results.get("workload") == run.plan["workload"], f"{name}/results.json is of another workload")
        commit = results["versions"]["A"].get("aklr_sha")
        need(
            commit == run.plan["commit"], f"{name}/results.json served commit {commit}, the plan's is another"
        )
    digests = {results["versions"]["A"].get("aklr_digest") for results in (ours, theirs)}
    need(len(digests) == 1 and None not in digests, "the two runs served different AKLR files")

    differs, untold, unprinted = [], [], set()
    (command, env), (their_command, their_env) = launch_of(ours, "capture"), launch_of(theirs, "baseline")
    if command != their_command:
        only = [a for a in command if a not in their_command], [a for a in their_command if a not in command]
        differs.append(
            f"the launch commands differ: only the capture's has {only[0]}, only the baseline's {only[1]}"
        )
    if apart := sorted(k for k in set(env) | set(their_env) if env.get(k) != their_env.get(k)):
        differs.append(f"the servers' environments differ in {', '.join(apart)}")

    repetitions = measured_runs(run, differs, untold)
    servers = [("the captured server", run.out / "capture/server/server.log", command)]
    servers += [(path.name, path / "server.log", their_command) for path in repetitions]
    said, proofs = {}, {}
    sources = engine_defaults.Sources(run.out / "capture/sources/vllm") if run.framework == "vllm" else None
    for name, log, started in servers:
        try:
            said[name] = server_arguments(run.framework, log)
        except Failed as failed:
            untold.append(f"{name}: {failed}")
            continue
        against, unknown, left_out = command_shown(
            run.framework, started, said[name], draft_config(run), sources, proofs
        )
        differs += [f"{name}: {one}" for one in against]
        untold += [f"{name}: {one}" for one in unknown]
        unprinted |= set(left_out)

    captured = said.pop("the captured server", None)
    differing, unlisted = set(), set()
    for name, baseline in said.items() if captured is not None else ():
        differing |= {k for k in set(captured) | set(baseline) if captured.get(k) != baseline.get(k)}
        if apart := served_apart(run.framework, captured, baseline):
            unlisted |= set(apart)
            differs.append(f"the captured server and {name} were given different {', '.join(apart)}")
    every = captured is not None and said and len(said) == len(repetitions)
    found = (sorted(unlisted), sorted(differing - unlisted)) if every else None
    left = {one.split("=")[0] for one in unprinted}
    against, unknown = launch_block(run, {"profile": ours, "baseline": theirs}, found, left)
    differs, untold = differs + against, untold + unknown

    if unprinted:
        run.recorded["launch_the_logs_cannot_prove"] = sorted(unprinted)
    if proofs:  # engine defaults: the logs cannot show them, the sample's own sources do
        run.recorded["defaults_the_sample_sources_show"] = [proofs[option] for option in sorted(proofs)]
    agreed(differs, untold)
    return f"{len(repetitions)} repetitions, launched and served alike", {"repetitions": len(repetitions)}


def served_aiter(run):
    """The manifest's account of the AITER the server ran: where it came from, and whether the request asked for it."""
    said = read(run.out / "capture/manifest.json").get("aiter")
    need(
        isinstance(said, dict) and said.get("source") in ("image", "stack"),
        "cannot be verified: manifest.json has no aiter.source",
    )
    return said


def same_commit(a, b):
    """A full commit and its abbreviation of at least seven characters are the same commit."""
    return bool(a and b) and min(len(a), len(b)) >= 7 and (a.startswith(b) or b.startswith(a))


def evidence_check(run):
    """The report of the evidence check, made once for the two checks that read it."""
    if run.report is None:
        folder = run.out / "capture"
        said = verdicts.read(folder / "manifest.json")
        aiter = said.get("aiter") if isinstance(said, dict) else None
        source = aiter.get("source") if isinstance(aiter, dict) else None
        roots = {name: folder / "sources" / name for name in (run.framework, "aiter")}
        report, sample = run.check.run(
            folder, run.tree, roots, None, "image" if source == "image" else "stack"
        )
        run.report = report.document(), sample is not None
        (run.out / "admission_check.json").write_text(json.dumps(run.report[0], indent=1))
    return run.report


def aiter_account(run, served):
    """(what differs, what cannot be verified) between the plan, the two dependency checks and what was served."""
    before = (read(run.out / "preflight.json").get("stack") or {}).get("aiter")
    on_machine = served.get("dependency_check")
    checks = {
        "preflight.json": before if isinstance(before, dict) else {},
        "the machine's dependency check": on_machine if isinstance(on_machine, dict) else {},
    }
    differs, untold = [], []

    sources = {"manifest.aiter.source": served["source"], "plan.aiter_stack": run.plan["aiter_stack"]}
    sources |= {name: check.get("from") for name, check in checks.items()}
    untold += [
        f"{name} does not say where the AITER is from" for name, source in sources.items() if not source
    ]
    if len({source for source in sources.values() if source}) > 1:
        differs.append(
            "the AITER's source: " + ", ".join(f"{name} {source}" for name, source in sources.items())
        )

    versions = {"manifest.aiter": served.get("version")}
    versions |= {name: check.get("version") for name, check in checks.items()}
    untold += [f"{name} names no AITER version" for name, version in versions.items() if not version]
    if len({version for version in versions.values() if version}) > 1:
        differs.append(
            "the AITER's version: " + ", ".join(f"{name} {said}" for name, said in versions.items())
        )

    commits = {name: check.get("commit") for name, check in checks.items()}
    untold += [f"{name} names no AITER commit" for name, commit in commits.items() if not commit]
    commits = {name: commit for name, commit in commits.items() if commit}
    if served.get("commit"):
        commits["manifest.aiter"] = served["commit"]
    elif commits:
        run.recorded["aiter_commit"] = "the package names none: it is the dependency checks' alone"
    if len(commits) > 1 and not all(same_commit(a, b) for a in commits.values() for b in commits.values()):
        differs.append(
            "the AITER's commit: " + ", ".join(f"{name} {commit}" for name, commit in commits.items())
        )

    if served["source"] == "stack":
        # stack.json of the tree, not what the manifest says it holds
        pinned = verdicts.read(run.tree / "stack.json")
        pinned = pinned.get("aiter") if isinstance(pinned, dict) else None
        named = {
            "the served AITER": served.get("commit"),
            "manifest.aiter.stack_commit": served.get("stack_commit"),
        }
        if not pinned:
            untold.append("the tree's stack.json names no AITER commit")
        untold += [f"{name} names no commit of a stack AITER" for name, commit in named.items() if not commit]
        differs += [
            f"{name} is commit {commit}, the tree's stack.json says {pinned}"
            for name, commit in named.items()
            if pinned and commit and not same_commit(commit, pinned)
        ]
    if not (isinstance(served.get("path"), str) and served["path"]):
        untold.append("manifest.aiter does not say where the AITER was imported from")
    return differs, untold


def cards_of(run):
    cards = run.plan.get("gpus")
    need(
        type(cards) is int and cards >= 1, "cannot be verified: the plan does not say how many cards it takes"
    )
    return cards


def model_processes(run, sample):
    """Every record that says a process ran the model: the preflight's and the process's own."""
    models = [said for said in run.check.stated_processes(sample) if said.get("model_process") is True]
    need(models, "cannot be verified: the sample names no process that ran the model")
    need(
        all(type(said.get("pid")) is int for said in models),
        "cannot be verified: a process that ran the model has no pid",
    )
    return models


def own_records(run, sample):
    """{pid: record} of the processes that ran the model, from each one's own record. Of a plan of several cards these
    alone say a process's rank, world size and card: the preflight's record of it says less."""
    takes = f"the plan takes {cards_of(run)} cards"
    own = {}
    for path in sorted(sample.root.glob(PROCESS_RECORDS)):
        said = read(path)
        if said.get("model_process") is True:
            pid = said.get("pid")
            need(type(pid) is int, f"cannot be verified: {path.name} has no pid")
            need(pid not in own, f"two records say they are of the process {pid}")
            own[pid] = said
    missing = sorted({said["pid"] for said in model_processes(run, sample)} - set(own))
    need(
        not missing,
        f"cannot be verified: {takes}, and the model process {', '.join(map(str, missing))} left no record of its own",
    )
    for pid, said in own.items():
        need(
            type(said.get("rank")) is int,
            f"cannot be verified: {takes}, and the model process {pid} says no rank",
        )
    return own


def parallel_of(run):
    """(data parallel size, whether attention is data parallel), as the profiled server said it was given them."""
    said = server_arguments(run.framework, run.out / "capture/server/server.log")
    # vLLM prints only what is not the default, SGLang every field
    name, default = ("data_parallel_size", "1") if run.framework == "vllm" else ("dp_size", None)
    try:
        size = int(said.get(name, default))
        attention = said.get("enable_dp_attention") == "True" or int(said.get("attn_dp_size", "1")) > 1
    except (TypeError, ValueError):
        raise Failed(f"cannot be verified: the server does not say its {name}") from None
    need(size >= 1, f"cannot be verified: the server says its {name} is {size}")
    return size, attention


def one_card_each(run, own):
    """(world size) where the processes are one a card: as many as the plan takes cards, each on one card and no two
    on the same, ranked 0..world-1 once in each of the server's data parallel copies."""
    cards = cards_of(run)
    takes = f"the plan takes {cards} cards"
    need(len(own) == cards, f"{takes}, and {len(own)} processes have a record of running the model")
    held = {}
    for pid, said in sorted(own.items()):
        on = said.get("cards")
        need(
            isinstance(on, list) and on and all(isinstance(one, str) and one for one in on),
            f"cannot be verified: the model process {pid} does not say which card it ran on",
        )
        need(len(on) == 1, f"the model process {pid} held {len(on)} cards: {', '.join(on)}")
        need(on[0] not in held, f"the processes {held.get(on[0])} and {pid} ran on one card, {on[0]}")
        held[on[0]] = pid
    need(
        all(type(said.get("world_size")) is int and said["world_size"] >= 1 for said in own.values()),
        "cannot be verified: a process that ran the model says no world size",
    )
    worlds = sorted({said["world_size"] for said in own.values()})
    need(len(worlds) == 1, f"the processes say world sizes {worlds}")
    world = worlds[0]
    copies, attention = parallel_of(run)
    need(
        world * copies == cards or (attention and world == cards),
        f"{takes}, the processes say a world of {world} and the server a data parallel size of {copies}",
    )
    ranks = collections.Counter(said["rank"] for said in own.values())
    need(
        ranks == {rank: cards // world for rank in range(world)},
        f"the processes of a world of {world} say the ranks {sorted(ranks.elements())}",
    )
    return world


def who_of(path):
    """(rank, world size, pids of the host's events) as the trace itself says them, or why it cannot be read."""
    capture, _, _ = evidence()
    try:
        events, meta = capture.read_events(path)
        info = meta.get("distributedInfo") or {}
        pids = {e.get("pid") for e in events if e.get("cat") in HOST_EVENTS and e.get("ph") == "X"}
        return info.get("rank"), info.get("world_size"), sorted(pids, key=str)
    except (capture.Unreadable, AttributeError, TypeError) as error:
        return f"{type(error).__name__}: {error}"


def trace_groups(sample):
    """{what was recorded once on every card: [(the rank the listing gives or None, path)]}: each phase's traces of
    each kind of window, and each graph's captures."""
    groups = {}
    for kind, listed in (("timed", sample.traces), ("stacks", sample.evidence)):
        for phase, traces in listed.items():
            groups[f"{phase} {kind} traces"] = [(one["rank"], one["path"]) for one in traces]
    for one in sample.captures:
        name = str(one["path"].relative_to(sample.root))
        rank = re.search(r"rank(\d+)", one["path"].name)
        group = groups.setdefault(f"captures of {re.sub(r'rank[0-9]+', 'rank*', name)}", [])
        group.append((int(rank[1]) if rank else None, one["path"]))
    return groups


def card_records(run, sample):
    """Of a plan of several cards: the process records name one process a card, and every phase's traces of each kind
    of window and every graph's captures are one of each of those processes, under its rank. Rank and pid are read
    from the trace itself, not from the listing or the file's name."""
    own = own_records(run, sample)
    world = one_card_each(run, own)
    expected = collections.Counter((pid, said["rank"]) for pid, said in own.items())
    groups = trace_groups(sample)
    need(groups, "cannot be verified: the sample lists no trace")
    paths = sorted({path for group in groups.values() for _, path in group})
    _, check, _ = evidence()
    said = dict(zip(paths, check.parallel.each(who_of, paths)))
    for what, group in groups.items():
        need(
            len({path for _, path in group}) == len(group) == len(own),
            f"{what}: {len({path for _, path in group})} files for {len(own)} processes",
        )
        seen = collections.Counter()
        for listed, path in group:
            name = path.name
            need(not isinstance(said[path], str), f"cannot be verified: {name} cannot be read: {said[path]}")
            rank, size, pids = said[path]
            need(
                type(rank) is int and type(size) is int,
                f"cannot be verified: {name} does not say its rank and world size",
            )
            need(size == world, f"{name} says a world of {size}, and the processes one of {world}")
            need(listed is None or listed == rank, f"{name} is listed as rank {listed} and says rank {rank}")
            need(
                len(pids) == 1 and type(pids[0]) is int,
                f"cannot be verified: the host's events of {name} are of the processes {pids}",
            )
            seen[pids[0], rank] += 1
        need(
            seen == expected,
            f"{what}: they are of (pid, rank) {sorted(seen.elements())}, and the process records say "
            f"{sorted(expected.elements())}",
        )


def served_processes(run):
    """Each process that ran the model says it loaded the engine, the AITER and AKLR, with the engine's AKLR plugin
    registered and AKLR not disabled. There are no fewer of them than ranks with a decode trace: a process whose record
    is gone is not one that did not run."""
    sample = run.capture.load(run.out / "capture")
    models = model_processes(run, sample)
    pids = {said["pid"] for said in models}
    ranks = {one["rank"] for one in sample.traces.get("decode", []) if one["rank"] is not None}
    need(
        len(pids) >= len(ranks),
        f"cannot be verified: the decode traces are of {len(ranks)} ranks, and {len(pids)} processes say they ran "
        "the model",
    )
    for said in models:
        who = f"the model process {said['pid']}"
        imports, env, plugin = (
            held if isinstance(held := said.get(name), dict) else {} for name in ("imports", "env", "plugin")
        )
        unsaid = [
            name
            for name in (run.framework, "amd-aiter", "aklr")
            if not (isinstance(imports.get(name), dict) and imports[name].get("file"))
        ]
        need(not unsaid, f"cannot be verified: {who} does not say where it loaded {', '.join(unsaid)} from")
        need(plugin.get("registered") is True, f"{who} does not say the engine's AKLR plugin is registered")
        need(env.get("AKLR_DISABLE") == "0", f"{who} does not say AKLR_DISABLE is 0")


def capture_check(run):
    said = verdicts.read(run.out / "capture/manifest.json")
    if isinstance(said, dict) and (unchecked := said.get("graphs_unchecked")):
        run.recorded["graphs_unchecked"] = unchecked  # what the sampling could not hold to the server's log
    aiter = served_aiter(run)
    run.recorded["aiter"] = aiter
    agreed(*aiter_account(run, aiter))
    served_processes(run)
    if cards_of(run) > 1:
        card_records(run, run.capture.load(run.out / "capture"))
    document, loaded = evidence_check(run)
    found = [row for row in document["problems"] if row["id"] != "kernel-records"]
    need(not found, "; ".join(f"[{row['id']}] {row['what']}" for row in found))
    need(loaded, "the evidence check could not read the sample")
    excused = [row["id"] for row in document["waived"]]
    need(
        "aiter-no-plugin" not in excused or aiter.get("stated") is True,
        "the image's AITER has no plugin interface and the request did not say it meant the image's",
    )
    return "nothing wrong", {"waived": len(excused)}


def lost_kernels(run):
    document, loaded = evidence_check(run)
    found = [row for row in document["problems"] if row["id"] == "kernel-records"]
    need(not found, "; ".join(row["what"] for row in found))
    need(loaded, "the evidence check could not read the sample, so no kernel was looked for")
    return "every kernel that has to be recorded is", {}


def gates_record(run):
    """The gates' record of the sample, made once for the two checks that read it."""
    if run.gated is None:
        folder = run.out / "capture"
        sample = run.capture.load(folder)
        need(sample.traces.get("decode"), "no timed decode trace to compare")
        trace = min(sample.traces["decode"], key=lambda one: (one["rank"] or 0, one["path"].name))["path"]
        record = run.out / "step_time.json"
        arguments = [run.framework, trace, folder / "server/server.log", run.out / "baseline"]
        arguments += [run.plan["concurrency"], folder / "manifest.json", record]
        gates.main([str(a) for a in arguments])
        run.gated = read(record)
    return run.gated


def disturbance_gate(run):
    record = gates_record(run)
    interference, duration = record["interference"], record["duration"]
    difference = interference.get("difference")
    said = f"interference {interference['result']}, duration {duration['result']}"
    need(
        interference["result"] == "pass",
        f"{said}: {interference.get('reason') or f'difference {difference:+.1%}'}",
    )
    need(not duration["blocks_over_mark"] or duration["result"] == "pass", said)
    return said, {"difference": difference, "duration_difference": duration.get("difference")}


def step_time(run):
    record = gates_record(run)
    fault = verdicts.step_time_fault(record)
    need(fault is None, f"step_time.json: {fault}")
    numbers = {
        name: record[name] for name in ("share_denominator_ms", "prefill_denominator_ms") if name in record
    }
    return "usable", numbers


def route_record(run):
    """Every record lists the routes it saw asked, and every process that ran the model has its own. A record that
    lists none says nothing of them, whatever its errors say; a route that no call hit in the windows is listed."""
    folder = run.out / "capture/route_attrs"
    files = sorted(folder.glob(ROUTE_ATTRS)) if folder.is_dir() else []
    need(files, "the sample has no route_attrs/ record: the probe did not run in the profiled server")
    records = {path.name: read(path) for path in files}
    for name, record in records.items():
        errors = record.get("errors")
        need(
            isinstance(errors, list) and all(isinstance(one, str) for one in errors),
            f"cannot be verified: {name} does not list its errors",
        )
        said = "; ".join(errors)
        routes = record.get("routes")
        need(
            isinstance(routes, list) and routes,
            f"cannot be verified: {name} records no route" + (f", and says: {said}" if said else ""),
        )
        need(
            all(
                isinstance(route, dict)
                and all(
                    isinstance(route.get(key), str) and route[key] for key in ("kind", "file", "function")
                )
                for route in routes
            ),
            f"cannot be verified: {name} has a route without its kind, file or function",
        )
    run.recorded["route_attr_errors"] = sorted(
        f"{name}: {one}" for name, record in records.items() for one in record["errors"]
    )
    sample = run.capture.load(run.out / "capture")
    own = own_records(run, sample) if cards_of(run) > 1 else {}
    for pid in sorted({said["pid"] for said in model_processes(run, sample)}):
        name = f"route_attrs.{pid}.json"
        need(name in records, f"cannot be verified: the model process {pid} left no {name}")
        need(records[name].get("pid") == pid, f"cannot be verified: {name} is not of the process {pid}")
        if own:
            rank = records[name].get("rank")
            need(
                type(rank) is int,
                f"cannot be verified: the plan takes {cards_of(run)} cards, and {name} says no rank",
            )
            need(
                rank == own[pid]["rank"],
                f"{name} says rank {rank}, and the process's record {own[pid]['rank']}",
            )
    phases = sorted(sample.traces)
    documents = [run.routes.document(folder, run.out / "capture/manifest.json", phase) for phase in phases]
    numbers = {"files": len(files), "routes": max(len(d["routes"]) for d in documents)}
    return "recorded", numbers


CHECKS = {
    "sample_present": sample_present,
    "baseline_present": baseline_present,
    "capture_check": capture_check,
    "lost_kernels": lost_kernels,
    "disturbance_gate": disturbance_gate,
    "step_time": step_time,
    "route_record": route_record,
}


class Run:
    def __init__(self, plan, out, tree):
        try:
            self.plan = json.loads(Path(plan).read_text())
            self.framework = self.plan["framework"]["name"]
            missing = [
                k for k in ("workload", "concurrency", "commit", "aiter_stack") if not self.plan.get(k)
            ]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise Unjudged(f"the plan cannot be read: {type(error).__name__}: {error}") from error
        if missing or self.framework not in SAID:
            raise Unjudged(f"the plan does not settle {', '.join(missing) or 'a framework that is read'}")
        self.out, self.tree = Path(out).resolve(), Path(tree).resolve()
        if not self.out.is_dir():
            raise Unjudged(f"{out} is no folder")
        if not (self.tree / "aklr" / "core").is_dir():
            raise Unjudged(f"{tree} is no AKLR checkout")
        self.capture, self.check, self.routes = evidence()
        self.report = self.gated = None
        self.recorded = {}


def judge(run):
    """The rows of the record: every check, whatever the others came to."""
    rows = []
    for name, check in CHECKS.items():
        try:
            why, numbers = check(run)
            ok = True
        except Failed as failed:
            ok, why, numbers = False, str(failed), {}
        except (Exception, SystemExit) as error:  # what cannot be checked has not passed
            ok, why, numbers = False, f"could not be checked: {type(error).__name__}: {error}", {}
        rows.append({"id": name, "ok": ok, "why": why[:2000], "numbers": numbers})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("admission", type=Path)
    parser.add_argument("--tree", required=True, type=Path, help="the AKLR checkout of the plan's commit")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from discover.trusted_tree import declare

    declare(args.tree)  # the tree named to this program is the one it may import
    try:
        run = Run(args.plan, args.out, args.tree)
    except Unjudged as error:
        print(f"admission: cannot judge: {error}", file=sys.stderr)
        return 2
    (run.out / "step_time.json").unlink(missing_ok=True)
    rows = judge(run)
    passed = all(row["ok"] for row in rows)
    record = run.out / "step_time.json"
    try:
        sums = registry.digest_of(run.out / "capture")
    except (Exception, SystemExit):
        sums, passed = None, False
    if run.gated:
        kept = ("interference", "duration", "prefill")
        run.recorded["gates"] = {name: run.gated.get(name, {}).get("result") for name in kept}
    if run.report:
        run.recorded |= {"check_waived": run.report[0]["waived"], "check_notes": run.report[0]["notes"]}
    document = {
        "schema": verdicts.ADMITTED,
        "verdict": "pass" if passed else "fail",
        "capture_sums_sha256": sums,
        "step_time_sha256": verdicts.digest(record.read_bytes()) if record.is_file() else None,
        "checks": rows,
        "recorded": run.recorded,
    }
    partial = args.admission.with_name(args.admission.name + ".partial")
    partial.write_text(json.dumps(document, indent=1))
    partial.replace(args.admission)
    for row in rows:
        print(f"admission {row['id']}: {'pass' if row['ok'] else 'NOT PASSED'}: {row['why']}")
    print(f"admission: {document['verdict']}")
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
