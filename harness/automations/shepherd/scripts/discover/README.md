# discover: what AKLR could take over in a sample

From one profiler sample of a served model, list the places where AKLR could take over the framework's own GPU work:
which call, which contract, how much of the step it is at most, and why. No patch is written, no kernel is built and
nothing runs on a GPU.

```
sample ──> evidence pack ──> agents' answers ──> checker ──> independent review ──> ranked lists
           evidence/         run.py              campaign/check   run.py            campaign/rank
```

The programs refuse instead of guessing. A sample that misses something is turned away with what would supply it, and a
conclusion the checker or the review does not take is reported as not decided. An answer the checker rejects goes back
to its agent once, with the reasons; `run_record.json` records under `returned` what was rejected, what still is, and
what the asking cost.

## Try it without a GPU or a model

For an end-to-end run, use a trusted Git checkout that includes the [ranker](https://github.com/zhenhuang12/AKLR/pull/182),
[checker](https://github.com/zhenhuang12/AKLR/pull/185) and [evidence builder](https://github.com/zhenhuang12/AKLR/pull/186).
The independent workflow branch can run the intake and reply tests without those components.

Packing and checking a sample import AKLR's contracts, so this needs Python 3.12 on Linux with PyYAML, pydantic and torch
(the CPU build does). Where one is missing, the command says which and stops before it writes anything.

```bash
python -m pip install pyyaml packaging numpy pytest pydantic==2.13.4
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH=harness/automations/shepherd/scripts
out=$(mktemp -d)
python -m discover.demo --out "$out/demo"
```

`discover.demo` starts its other programs with the interpreter that runs it. `evidence/pack.sh`, which packs a sample by
hand, starts `python3` from `PATH`, and so do the programs under it: activate the environment that has torch, or put its
`bin` first on `PATH`, rather than calling its interpreter by path.

It writes a small synthetic sample (invented kernels and timings) with a decode and a prefill window, takes a request
from an issue body (`demo/issue.md`), runs the whole path for both and writes the reply to
`$out/demo/simulation/issue/`.
`simulation/steps.md` says of each step whether it ran for real or what stood in for it.

No model is asked: `demo/answers.py` writes stand-in answers from the sample's evidence pack into
`$out/demo/answers/`, so there are no stored answers to go stale, and it stops where the tree given with
`--tree` no longer bears one out. One conclusion is wrong on purpose, for the review to turn down and the second round
to answer. To see a run that does not finish, remove one file from a copy of those answers and give the copy with
`--replay`: the run names the missing answer and the reply says it is not completed. `--models` asks real models instead.

The tests of the whole path are apart from the other shepherd tests, which need only pytest and PyYAML. With the
packages above and pytest installed:

```bash
python -m pytest -v -rs harness/tests/shepherd/test_discover_chain.py
```

Where one is missing they are skipped and say which. They take a few minutes, most of it packing the sample.

## What it needs

- Linux, Python 3.12, and the Python dependencies of the AKLR tree: its contracts are imported.
- An AKLR checkout **you trust**, given as `--tree`. Its Python is run. A path that a sample or a pack names is never
  imported.
- The source of the framework (the directory that holds `sglang/` or `vllm/`) and of AITER (holds `aiter/`), as they
  were served when the sample was taken.
- A sample. `evidence/README.md` says which layouts are read and what refuses one.
- For real models: the `claude` command on `PATH`, and the model service in `ANTHROPIC_BASE_URL` and
  `ANTHROPIC_API_KEY` (or `MODEL_BASE_URL` and `MODEL_API_KEY`). `DISCOVER_MODEL` picks another model than the default,
  `claude-opus-5-6`. `budget.json` limits the requests and tokens of one run.

  The two phases are analysed at once, up to `--parallel` agents each, and each counts what it spends on its own: a
  request the limit refuses ends the phase that made it and leaves the other to be finished, ranked and handed on. A
  phase so ended is recorded as `not_analysed` and said first in `overview.md` and in the run's report: nothing was
  concluded about it. `--resume` takes such a run up again. Until the analyses are done, the phase with the smaller part
  of a request's time may spend no more than its part of the hot spots; where less is left after them than they cost,
  the reviews take turns, the larger part first. A model served by another process (`DISCOVER_MODEL_SOCKET`) cannot
  be counted by phase, and the phases are analysed one after the other. The agents cannot send a command to the
  background: waiting for one lets their cached context run out.
- Landlock ABI 3 or later, `unshare` with user, network, IPC and process namespaces, and `setpriv`, for the demo and
  replays too: the job's programs that read a sample or an agent's answer run apart (`sandbox.apart`), and where the
  machine lets nothing run apart the run stops. Where AppArmor grants an ordinary user's namespace nothing, as Ubuntu
  does, that has to be lifted for the job or granted to `unshare`.

## Run it on a sample

```bash
export PYTHONPATH=harness/automations/shepherd/scripts
python3 -m discover.local --capture <sample directory> --framework-source <framework source> \
    --tree <AKLR checkout> --out <new directory>
```

`--aiter-source` is `<sample>/sources/aiter` unless given. `--phase prefill|decode` reads one phase. The results:

| Path under `--out` | What |
|---|---|
| `run/overview.md` | the questions of all phases in one table |
| `run/<phase>/rank/report.md` | each question with its call stack, arguments, reason, cost and risk |
| `run/<phase>/rank/ranked.json` | the same as data: `reuse`, `kernel`, `check`, `hold`, `low` |
| `run/run_record.json` | what ran: model, inputs, tokens used, and what a person did (`--manual`) |
| `job.json` | the stage the run reached and, if it stopped, why |

`reuse` and `kernel` can be handed to someone. `check` cannot yet: a kernel exists, and its error has not been compared
with the native one. Pass that comparison with `--compared` (format: `campaign/rank/README.md`).

`--replay <directory>` reads recorded answers, `<phase>/logs/<kind>/<name>.answer`, instead of asking a model. Those are
the files a real run leaves under `run/<phase>/logs/`.

## From an issue

The reply on the issue keeps what can be handed out apart from what has to be compared first, and each phase's report
follows as a comment of its own. A rerun rewrites the same comments, and withdraws the report of every phase it wrote
none for, so that an earlier list never stands beside a run that did not finish. Only comments that the workflow's own
account wrote are touched.

One file leaves the runner, `reply.json` (`reply.py`): what the reply shows, with paths made relative and addresses,
host names, the names of trace files and what looks like a key taken out. It holds lists and reports only of a run
that finished: of one that stopped, or that has a phase with no readable list, it says where and why, and what the
completeness gate found missing. An error's text is not passed on. The pack,
the records of the run and what the job printed stay on the runner. That scrubbing works by patterns: it does not turn a
sample you must keep private into one you may publish. In a public repository the comments, the artifact and the
workflow's log are public, and GitHub writes a self-hosted runner's name and paths into that log.

To try the path locally, with files in place of GitHub:

```bash
python3 -m discover.simulate --issue issue.md --capture <sample> --framework-source <framework source> \
    --tree <AKLR checkout> --out <new directory> [--replay <recorded answers>]
```

To turn it on in a repository (`workflows/discover-campaign.yml`, off by default):

1. A self-hosted runner that meets the needs above and keeps the samples.
2. A file on that runner that lists them. A request names a sample by its id and can name no path (`new` is not an id: see below):

   ```json
   {"samples": [{"id": "glm-sglang-1", "workload": "<model>/<target>/<framework>/<workload>", "concurrency": 48,
                 "capture": "/data/samples/1", "sha256": "/data/samples/1.sha256",
                 "tree": {"path": "/data/aklr"}, "sglang": {"path": "/data/sglang"}, "aiter": {"path": "/data/aiter"}}]}
   ```

   `sha256` is the output of `sha256sum` over every file of the sample, with paths relative to it. Optional: `phases`,
   `aiter_stack`, `compared`, `kind`.
3. Repository variables `DISCOVER_ENABLED=true`, `DISCOVER_RUNNER=<runner label>`, `DISCOVER_SAMPLES=<that file>`, and
   optionally `DISCOVER_MODEL` and `DISCOVER_KEEP` (a directory on the runner that keeps each run's records and log;
   without it they go with the job's temporary directory).
4. Secrets `DISCOVER_MODEL_BASE_URL` and `DISCOVER_MODEL_API_KEY`.

Then open an issue from the template "AKLR framework opportunities", or comment:

```
/aklr-discover
workload: <model>/<target>/<framework>/<workload>
concurrency: 48
sample: <id>
```

Only someone who can write to the repository gets a run. A request from a pull request or a fork gets none.

## A new sample (`sample: new`)

A request can ask for the sample to be taken: `sample: new`, and `again: yes` to take one although the same measurement
is kept. It is off. Turning it on needs the repository variables `DISCOVER_NEW_SAMPLES=true` and
`DISCOVER_NEW_SAMPLE_CONFIG`, a file on the runner (its form is at the head of `new_sample.py`) that names the AKLR
checkout the server is built from, the directory of the kept samples, a provider of machines (`provider.py`) and three
programs: the dependency preflight, the sampling and admission. The list of `DISCOVER_SAMPLES` has to be writable by the
job.

**What they see of the job's environment.** The provider of machines is called inside the job's own process and sees all
of it, so an SSH agent or a proxy with a password works for asking for a machine, looking at it and stopping it. A program
the job starts on the runner itself (preflight, admission, the checks and the ranking) gets none of the variables that
name a key, a token or a password or that sign in (`SSH_AUTH_SOCK`, `GIT_SSH_COMMAND`, `*_AUTH` and the like), and no
user name or password in the address of a proxy or a package index: give such a program its credentials in files. What
`capture` and `weights` see on the machine is for the provider to decide.

The run plans from the recipe in the tree and uses a kept sample where there is one. Otherwise it runs the preflight,
asks for one machine, samples on it, stops it and looks that it is gone, runs admission, keeps the sample read-only and
analyses it. A step that does not pass ends the run: nothing is kept of a sample that admission turned down, and no part
of a result is posted. The reply says where it stopped and whether the machine was seen to be gone; where it was not, it
says so and does not say "deleted". A machine is waited for at most `limits_s.start`, and the sampling on it may run
`limits_s.capture` from when it begins. `limits_s.total` bounds the steps without that wait, so the two together have to
stay below the workflow job's time limit.

**What has to be shown** is listed in `verdicts.py`, and nowhere else. The preflight and admission pass only where the
program ends with 0 and its document holds all of it; a missing, repeated or unnamed check, an `ok` that is not `true`,
a document of another shape, or one that does not name the files of this run by their sums, is a stop.

- Preflight (`dependency-preflight/1`): `verdict` pass or partial, `verified.{image,aiter,plugin,server_params}.ok`,
  `request_file_sha256` of the request this run wrote, and `weights.status` present, deferred or not_named. No machine is
  asked for otherwise. The check `interface` has to be there once, with `ok` true or false. Where the recipe serves on the
  image's AITER and its `ok` is false, the request has to say `aiter_stack: image`: the sampling keeps such a sample only where it does, and can
  tell only after the server has run. Where it says they are present, the preflight has to say for each
  repository what admitted its weights (`admitted`), with a licence name in `license`, or `accepted by the request`,
  which counts only where the runner has a record `{repo, revision, license_sha256}` for that repository
  (`preflight_request.accepted_licenses`); the preflight prints the record to add. A bare repository name accepts
  nothing, and a tree whose preflight does not say what admitted the weights is older than this rule and takes none. A
  licence is read as identifiers with commas between them (`mit`, `apache-2.0, mit`), none of them a word such as
  `other`, `unknown` or `null`. Where the weights were deferred or not named, the runner's `weights` program looks for
  them on the machine before anything is sampled; it prints what `preflight.py weights` prints, and sampling goes on only
  where it ends with 0 and each repository's line is taken by the same rules. A refusal for the licence, by the check's document or by the look, is said to be
  the licence's. A licence is read as identifiers with commas between them (`mit`, `apache-2.0, mit`), none of them a
  word such as `other`, `unknown` or `null`; written any other way it is not read.
- Admission (`sample-admission/1`): `verdict` pass; the checks `sample_present`, `baseline_present`, `capture_check`,
  `lost_kernels`, `disturbance_gate`, `step_time` and `route_record` once each; `capture_sums_sha256`, the sum of the list
  of sums of `capture/`; and `step_time_sha256` of `step_time.json`, whose `usable` is true and whose
  `share_denominator_ms` (and `prefill_denominator_ms`, where given) is a positive time.
- The sample's own record of the AITER, `aiter` in `capture/manifest.json`: `source`, `image` or `stack`, which is the
  plan's; `version` and `path`, the installed package's; and `commit`, the package's own, as the server's processes
  reported it. An `image` package that names no commit may have the one the dependency check lists
  (`dependency_check.commit`) instead; a `stack` one may not. What the record says twice has to agree
  (`dependency_check.from`, `.version` and `.commit`, `replaced_by_install`), and a `stack` AITER has to be at the commit
  `stack.json` names. A sample that lacks any of these is not kept, and one kept without them is not used again; only a
  stand-in's sample does without a commit. Its entry lists what was recorded, which the reply repeats without the path,
  and for the image's own AITER the runner's `stack_aiter` checkout where it has one. The job looks at that checkout when
  it analyses: unless it is then a git checkout of its own, at the commit `stack.json` names and unchanged, the checker
  is not given it, and the reply says that nothing was compared, and why.

**A kept sample** has an id computed from the workload, the concurrency, the AKLR commit, the image's digest, the AITER
stack, the recipe's sum, the provider of machines, whether it is a rehearsal's and the sums of the capture, of `step_time.json` and of `admission.json`. The same capture with
any of these different is kept as another sample, with its own record; an earlier record is never handed out for it. A
request is answered from a kept sample only where all but the sums are the same as the plan's (the newest such one), only
after its sums have been taken again (a sample changed since it was sealed stops the run, for the runner's owner to look
at), and only while its sealed admission record still holds every check listed now: one that does not is passed over,
and the reply names what it lacks. A sample asked for by its id is held to the same.

**A model e2e.yaml does not have** is sampled where the runner registers it: `"registered": "<file>"` in the
configuration names the runner's own file of such models (`benchmarks/workload/README.md`). The plan holds the digest of
what it took from the file, the sampling stops where the file gives something else by then, the sample holds that record
and the recipe (`capture/registered/`), and a kept sample is used again only for a plan of the same digest.

**A rehearsal** is marked in the runner's configuration, `"rehearsal": true`. The stand-ins (`fake`, `standins/`) are
taken on such a runner and nowhere else, a document that says `stand_in` passes nowhere else, and neither kind of runner
is answered with a sample the other kept. Every reply about a rehearsal or about a sample that stand-ins made says so.

A run that was killed could not give its machine back. The provider ends every machine once its job has run its time, and
`python3 -m discover.new_sample reap --config <file> --machine <out>/new/machine.json` stops it and looks for it.

**The sampling program** (`capture.py`, what a runner names as `programs.capture`) runs on the machine, in the recipe's
image. It runs the preflight there again, installs the tree (`scripts/install_aklr.sh`), takes `workload profile` and
then `workload measure --repeats 2` from one version file and one work directory, and writes `capture/` and `baseline/`.
It needs all of [#187](https://github.com/zhenhuang12/AKLR/pull/187), the servers' process record and the profile's
`--keep-sources`, `--route-record` and `--waves-before-window`, and the dependency check of
[#189](https://github.com/zhenhuang12/AKLR/pull/189), `benchmarks/workload/preflight.py`. Its test runs that reach the
install are skipped, saying so, in a checkout without #187.
On a plan of N > 1 cards the model processes, by their own process records, have to be N processes holding N different
cards, one each and each named, as ranks 0..N-1 of one world, with no data-parallel replica stated by the server (so
world size times replicas is N). The traces of each window, timed or with stacks, those of each captured graph, and the
route records have to be one of each of those processes. A trace is matched by the pid, rank and world size it states
itself, never by its name or by how many there are, and one that holds the CPU operators of two processes is of neither;
a route record by its pid, and by its rank where it states one, and the record of a process that is no model process is
not read. This needs a process record that states rank and cards. A plan with data-parallel replicas, or SGLang pipeline
stages, is not sampled: replicas repeat the ranks, and their graph captures and those of pipeline stages take each
other's file names. On one card nothing of this is asked. `capture_run.json` lists what each model process said under
`model_processes`.
What every rank lacks alike is found against the server's arguments and log, for SGLang, on any number of cards. A
server whose arguments say it replays decode steps from graphs has to have traces of their capture. Each kind of graph
its log says it captured (`Capture ... CUDA graph begin` and `end`, in either case, and `Capture single-CG draft extend`)
has to have a trace at every batch size the log lists, and both attention graphs where the log or a trace's name says
there are two. What cannot be read is refused: the arguments, a kind the check does not know, a kind whose batch sizes
should be listed and are not (the extend of a draft of several layers lists none). A capture moved aside for want of its stacks is not lacked, and prefill graphs, whose
capture SGLang does not trace, are not asked for. A profile that fails this stops the run at `versions`, before the
baseline.

With `--warm-cache <directory>`, a directory later samplings reach too, what an earlier one compiled is put into the
cache directory before a server starts, and what this one compiles is saved there (`warm_cache.py`). An entry is used
only where its manifest names the run's image, AITER commit, where that AITER came from (the image or `stack.json`) and
toolchain. It may be of another AKLR commit: HIP
extensions are named by their sources, and FlyDSL's and Triton's own caches are taken only where the entry holds the
kernels they were built from, each in the tree unchanged and taking nothing of AKLR's from beyond its sources. Triton
names the files of a compiled kernel by their whole paths, so the restore points them at the run's own cache directory;
a kernel one of whose files is not beside the others is left as it is, and built again.

`capture_run.json` and the sample's `manifest.json` say under `warm_cache` which entry was used or why none, and what
was restored, hit, built, rewritten and saved. `rewritten` counts the restored compiled files that were written again:
built again although restored. One left alone was read from the entry, or no server asked for it.

A restore that fails half way takes back what it had put in place, or names what it could not. The directory is trusted
as the tree is: what it holds is loaded. None of this fails a sampling.

With `--dispatch-records`, off by default, the sample also says what AKLR dispatched (`dispatch_records.py`): both
servers run with `AKLR_TRACE=op`, and the profiled one with `AKLR_EXPORT`, whose call records go to
`capture/call_records/`. It stays off where a plugin the server loads reads `AKLR_EXPORT` (vLLM's do), or where the
sampled tree's `workload` does not take the switches. A route could still take another path while exporting, so the two
servers' dispatch lines are compared by contract and scenario: where they differ the records are left out of the sample,
and where they cannot be compared they are kept and marked `unchecked`. The manifest says all of it under
`dispatch_records`, and the step-time record what the logging takes of a step.

A run that stops keeps what it had sampled in `unpassed/`, with the step and the reason in `unpassed/stopped.json`; it
is no sample, and past 2 GiB for each card of the run (so up to 16 GiB under `<out>` on eight cards) the logs and
results alone are kept. The program stops, naming the step in
`capture_run.json`, where:

- which AITER serves (the image's or `stack.json`'s) is not the same by the recipe, the preflight, what the install left
  or replaced, and what each server process says it imported. The sample records it (`manifest.json`, `aiter`), and
  `sources.json` passes it to the packing;
- the imported `aiter` is not of the `amd-aiter` distribution that is read, that version cannot be read, or the checkout
  it was installed from has local changes; the engine installed is not of the version the image's tag states;
- the installed packages are not those the dependency check expects (`expected.packages`); an image's AITER is not the
  one whose `RECORD` the check states for that image (byte for byte), or names no commit where none is stated;
- the dependency check made before the machine was asked for (`<out>/preflight.json`) says another AITER source,
  version or commit than the one on the machine, or lacks one of them. A run on its own has no such file: that is
  recorded, and admission judges it;
- `--tracelens` is not an unchanged checkout at the pinned commit, which `manifest.json` records;
- a server process loaded another AKLR or engine than planned, the engine's plugin is not registered, AKLR is no enabled
  provider of AITER's plugin interface, or `AITER_PLUGINS` turns that interface off;
- the measurement is not exactly the two runs asked for, each with its log, one result and all its requests completed;
- the servers' own statements of their arguments do not pass. Every log is read, and every statement in it: each has to
  be whole, non-empty and like the others, name the model (SGLang also its parallel size, memory fraction, prefill chunk
  and CUDA graph configuration) and every option of the launch command with the command's value, where that is a plain
  one. Between the profiled server and a measured one only the probes and what a server takes anew at each start may
  differ. The verdict is `same`, `differing` or `unverifiable`, and only `same` passes. A vLLM server states only what
  differs from its parser's defaults. Those are read from the image before anything serves (the run stops there where
  they cannot be). An option that repeats one is recorded as unproven, the log cannot bear it out, and passes only where
  the installed vLLM's sources, read as `engine_defaults.py` reads a sample's for admission, show the same default; where
  the parser and the sources do not give it alike the run stops before anything serves, naming the option.

The log of the install, `logs/install.log`, carries the time of each line (UTC), and `capture_run.json` says under the
step's `parts_s` how long the reading of the image before it, the script and the reading after it took: time spent
downloading, compiling or reading the installed packages can then be told apart. Where the profile or a measurement
fails and its server's log tells of a server that did not run on, `capture_run.json` and `unpassed/stopped.json` say so
under `server`, and the reason names it: the interpreter's fatal error with the first frames of the thread it names, or
the first traceback's last frames and exception, and what the last traceback raised (as `error`).

What the program does not show:

- The measured servers are not asked what they loaded. That they loaded what the profiled one did rests on one version
  file, one work directory, the same launch and the same statements of their arguments.

A vLLM recipe without `--enforce-eager` is profiled only with `--grant`, the workload owner's file of permitted
overrides. Where `AKLR_EXECUTION_FILE` is not set it is written from the registry, which needs `skopeo` on the machine.
The program has run against stand-ins alone: it has not run on a GPU.

**Admission** (`discover.admission`, with the two gates against the baseline in `discover.gates`) reads what the capture
left and runs nothing on a machine. In the runner's configuration:

```json
"admission": ["{python}", "-B", "-m", "discover.admission", "{plan}", "{out}", "{admission}", "--tree", "{tree}"]
```

It needs the evidence check (`evidence/`) beside it and judges nothing without it (exit 2). A record that is missing does
not pass: no launch or AITER block in the manifest, a server that did not print its arguments. The launches are compared
from the run records and from the line in which each server prints its arguments. The baseline is the two runs `1-A` and
`2-A` with every request done; each server has to show the command it was started with, option by option; and the captured
server may differ from a measured one only in the port, the random seed, the profiler's switch and configuration and the
key of its control calls. vLLM leaves out an option whose value is its default (`--tensor-parallel-size 1`,
`--moe-backend auto`). Such an option passes only where the sample's own vLLM sources give the command's value as that
default, and the record says that the logs cannot show it, and which files and lines do (`engine_defaults.py`). The
sources are read as syntax trees, not run. A default is read only where it is a literal, `Field(default=literal)` or
`OtherClass.field` followed at most twice, and every place that gives it has to say the same; anything else (an option the
sources do not register, a computed or factory default, two different defaults) cannot be verified. The AITER is held the same way: the preflight's record, the check made again on
the machine and what was found installed have to name one source, version and commit. Of a plan of more than one card,
the processes' own records (`capture/processes/`) have to name one process a card, each with its rank, its world size
and one card, and each phase's traces of each kind of window and each graph's captures have to be one of each of those
processes, under the rank and pid that the trace itself states. Its tests are
`harness/tests/shepherd/test_discover_admission.py`.

**Not connected: a sample from a real machine.** This repository holds no provider of real machines. The preflight is
`benchmarks/workload/preflight.py` where the tree has it; the rehearsal runs neither it nor admission. What is here
rehearses the flow
with stand-ins (`standins/`, `fake_machine.py`), and no GPU sample has been taken this way:

```bash
python3 -m discover.demo.new --out /tmp/discover-new            # to the reply
python3 -m discover.demo.new --out /tmp/discover-new-2 --fail timeout
```

`--fail` takes `preflight`, `no-start`, `never-ready`, `timeout`, `job`, `stop`, `unverified`, `admission` or `analysis`.
`steps.md` says of each step whether it ran for real.

## Rehearse it on a real issue

`/aklr-rehearsal`, alone on the first line of a comment, runs `discover.demo` (above, not a new sample) on a runner of
GitHub's and writes its reply on that issue: the request, both phases and the reply, by the programs a real run uses, on
the made-up sample with stand-in answers. No model is asked, no key is read, no GPU and no runner of your own is needed,
and nothing else the comment or the issue says is used. Every comment, and the one file the run uploads, says that it is
synthetic. Its comments carry markers of their own, so they never replace or withdraw those of a real run on the same
issue, and nothing of it is kept as a sample or counted as a result. It has nothing to do with the `rehearsal` setting of
a runner's configuration (above).

It is off. To turn it on (`workflows/discover-rehearsal.yml`), set the repository variables
`DISCOVER_REHEARSAL_ENABLED=true` and `DISCOVER_REHEARSAL_USERS`, the logins that may ask, separated by spaces or commas.
Each of them also needs write access; with the list empty nobody can ask. The code that runs is the default branch's
commit of the run. The command is read from that branch too, so it works once the workflow is merged there.

## The whole chain for one workload

`discover.flow` goes from the sample to the same workload served with and without the change, and keeps the change or
rolls it back. `runner.json` describes the machine and is set up once; the run is said on the command line. The names
and paths below are examples.

```bash
export PYTHONPATH=harness/automations/shepherd/scripts
run="--runner runner.json --workload example-model/mi355x1/sglang/8k1k --concurrency 32 --out runs/example-1"
# what there is to authorize; nothing is started
python3 -m discover.flow $run --request-grant runs/example-1.asked.json
# whoever assigns the cards fills in the limits left empty there, and signs
python3 -m discover.grant sign --request runs/example-1.asked.json --out runs/example-1.grant.json --by someone
# the run; after a stop, the same words with --resume
python3 -m discover.flow $run --grant runs/example-1.grant.json
```

- `--aiter-stack image` or `stack` says that this AITER is meant; it has to be the recipe's. ① stops and asks for it
  where AKLR cannot plug into every path of the image's AITER.
- Also: `--goal` (`total_token_throughput`, `p90_ttft_ms` or `p90_tpot_ms`), `--repeats` (how often each side of the
  comparison is measured: 2, the least), `--candidates` (4), and `--sample <id>` or `--new-sample` where a kept sample
  that fits is not to be used.
- The limits: `machine_starts`, `card_hours`, the `gpus` and `job_s` of one job, `queue_s`, `model` (requests, input,
  output and weighted input tokens) and `not_after`.
- An authorization holds for one run, and for the directory, configuration, runner, programs, provider of machines (with
  the programs beside it) and gate it was asked for. `discover.grant show --out <grant>` says what was used.
- A machine that was made and never ran the job counts as a start, and one more is had in its place. Once a job has run
  on a machine and not ended well, nothing more is admitted: another try takes another authorization.
- `runner.json` may name the card program as `{scripts}/discover/card/machine.py`, and its `provider_settings` name the
  `name_prefix` of its machines. Where the provider can say that the machine's set-up lacks something, ① stops on it.

What the ranking holds goes to a person, with one exception. A question held on `numeric_difference` and on nothing
else, whose kernel exists for every entry, gets its change written: the difference it states is one the comparison in
service (⑧) answers, both sides against one reference on the same inputs, with the change kept only where its error is
no larger than the engine's. Where ⑧ did not make that comparison, or could not make all of it, the change is not kept.
The stated difference goes with the change into the review's record, the report and, where it is kept, `kept.json` and
the next round's commit, each saying that whether the workload reached the inputs it is about is not established and
that a person has to look before merging. The reviewing agent (⑦+) is not shown it.

The stages and what a resumed run does again: `flow/__init__.py`, `flow/engine.py`. Without a GPU or a model:
`python3 -m discover.flow --rehearse --out <new directory>`.

## Limits

- Every gain is an upper bound from the sample. None was measured.
- **Sampling from an issue is rehearsed only** (above): off by default, SGLang only, and no run has used a GPU.
- **The agents' confinement has not been independently verified.** Each agent runs with its inputs read-only, one
  directory to write, no network but the model, no key in its environment, of `/dev` only the null and random devices,
  no IPC with the machine's processes, no use of the kernel's keyrings, and a `/proc` of its own (`sandbox.py`, `netns.py`, `endpoint.py`). Where the
  machine lets none be mounted (a container that masks `/proc`, or a security profile that forbids mounting) it has no
  `/proc` but the list of processors; `run_record.json` says which it was (`sandbox`, `own_proc`). Do not take that for a security boundary: use a runner on which anyone who can write to the repository
  may run code.
- Where the job is root, an agent's session keyring is joined before the change of user, so it is counted against root:
  a machine on which `nobody` holds as many kernel keys as it may still starts its agents. A sandbox starts with a
  keyring that is new and empty; where the machine refuses the calls on keyrings, it starts only if the starter's
  cannot be read either.
- A sandbox is given no card and reads nothing of `/sys`. A ROCm build of torch in it answers that there is no card,
  so a test that skips without one skips: `ROCPROFILER_REGISTER_ENABLED=0` is set, for otherwise the question reads the
  cards' topology there and aborts the process.
- A sandbox that is ended from outside, by its time limit or by the job's death, leaves processes without a parent. A
  reaper above each sandbox (`reaper.py`) collects them, so that a runner whose first process collects nothing does not
  fill up with them and their kernel keys. Where the job itself is killed, the reaper and the watcher (`watch.py`) are
  left to the runner's first process; they hold no key of the sandbox. A sandbox that cannot be set up is said so, with
  the reason, in the run's record.
- **The job's own programs run apart**: the evidence pack, the contract index, the merge, the confirmation, the ranking
  and the overview reach no network, get nothing of the job's environment, read what they are given and write a directory
  of their own. **Admission of a new sample runs apart too**, on a copy of the run's directory: its record, the step
  time and the check's report alone come back. It also reads the tree and the files its command names by an absolute
  path, and a runner on which the sandbox cannot be made keeps no new sample. The machine that sampled writes in that
  directory, so the copy takes directories, plain files and links (never followed), up to 8 GiB a card, 200,000 entries
  and 64 levels, within admission's time limit; what is past a limit is not admitted.
- A pack records the paths of its traces and sources. They are copied into what the agents read only where they lie
  below the sample's directory or a source directory given on the command line; anything else stops the run.
- The agents read the text of a sample: its traces and source files. Run only samples you trust.
- A sample that passes the gate can still be unrepresentative: the lists are about that sample and that load only.
- An agent's judgement varies from run to run. The same sample run twice gives much the same conclusions, but the list
  of what is handed out can differ.

## Files

| File | What |
|---|---|
| `local.py`, `simulate.py`, `demo/` | the three ways to run it by hand |
| `intake.py`, `job.py`, `publish.py` | the steps of the workflow |
| `flow/`, `grant.py` | the whole chain for one workload, and the authorization of its machines |
| `new_sample.py`, `registry.py`, `verdicts.py`, `weights_first.py` | taking a new sample, keeping it, and what it has to show |
| `capture.py` | sampling on the machine |
| `warm_cache.py` | what one sampling compiled, kept for the next |
| `dispatch_records.py` | what AKLR dispatched in the two servers of a sample, where asked |
| `admission.py`, `gates.py` | holding a new sample to its checks, the two against its baseline among them |
| `provider.py`, `fake_machine.py`, `standins/` | the machine a sample is taken on, and what rehearses it |
| `rehearsal.py` | who may start a rehearsal on an issue, and its reply's markers and labels |
| `reply.py` | what a run may say outside its runner |
| `run.py`, `review.py`, `review_task.md`, `agents.py` | the analysis, the review and the second round |
| `sandbox.py`, `netns.py`, `userns.py`, `reaper.py`, `watch.py`, `endpoint.py`, `budget.json` | where the agents and the job's programs run, and what a run may spend |
| `evidence/`, `campaign/check/`, `campaign/rank/` | the evidence pack, the checker and the ranking |

Where a directory is missing, the programs say which and stop.
