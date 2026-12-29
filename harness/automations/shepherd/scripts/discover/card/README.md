# The card check

What a change still has to show on a card after it passed the checks without one: that the sample's own server starts
with it and reaches AKLR through it, that with AKLR handing every call back it computes what the engine computes without
it, and that where a kernel serves, no error of it is above the engine's own.

Two kinds of change are checked, together on one server or each alone:

- a patch of the plugins that `../patch/` wrote and checked;
- schema files with their measurements, and no change of code, that `../supplement/measure.py` suggested.

```bash
# before a card is asked for
python3 -I plan.py --tree AKLR --reviewed FILE --out PLAN --chain OUT \
    --schemas MEASURED --site CONTRACT=module.Class.method      # either of --chain and --schemas, or both
# on the machine, with the cards the sample's server takes and nothing else visible
python3 job.py --plan PLAN --tree AKLR --weights DIR --out RUNS [--deadline SECONDS]
```

`job.py` runs `serve.py` once a server, `shadow.py` on what arm S saved and `judge.py`; each also runs on its own. It
exits 0 when every question that got a card ended wired, alone and together; 1 when one did not; 2 when there is no
verdict, the installed AITER not being the sample's among the reasons.

Each server runs with the job's cards, the sample's own settings and what `scripts/install_aklr.sh` wrote into its
`aklr.env`, taken from the job's environment: load that file before `job.py`, as the sampling does. With
`plan.py --capture-manifest`, the sample's `capture/manifest.json`, a server also gets all the sample's server was
launched with, AKLR's switches among it, on top of the job's whole environment, as the sampling's server has it. Once
ready, what each of its processes recorded as it started is held against that record (the engine names its processes,
which writes over what `/proc/<pid>/environ` reads): a server that has another environment gets no request, and no
server is started after it. What could not be read is not another environment: see below. `--image-env` gives the servers the image's environment in place of the
job's; without either they get the basic variables of it.

Each step has its own limit: a server `--ready-seconds` (3600) to be ready, the first two requests `--first-seconds`
(600) each, every other one `--request-seconds` (900), a group's comparison of numbers 900 s and the verdicts 600 s.

## What gets a card

`plan.py` refuses a question unless all of these hold; what was not found counts against it.

A patch:

- changes `aklr/plugins/` and `tests/` alone, and makes no link, rename or copy;
- was found "taken" without a card with its numbers matching, or the check decided nothing about it and a review record
  of it says so (below); one found "not_taken" never gets a card;
- carries no number of its own where the engine has one of the call's;
- passed its tests, with no test double that nothing held to the op's contract;
- if its question is held on a small constant, has that hold released (below).

Schema files:

- are ones `measure.py` suggested, under `accepted/`, and schema files of a plugin;
- differ from a file the tree already has in their measurements alone;
- belong to a contract whose function `--site` names.

With `--frozen DIR`, the sealed plan the files were measured from, a file is also held to its file of that plan: the
same in all but `accuracy`, `speedup` and `microseconds` of its rows, and that file the one the plan was sealed with.
The reviewer's list then holds the frozen file, which was there before the card was.

Every patch and every schema file needs its sha256 in the reviewer's list. The server is the one the handed-over
questions name, or that of `--server`, a `case.json` of the sample; there is one sample a plan.

### One AITER

A card has to run the AITER the sample ran. Each handed-over question and `--server`'s `case.json` name its commit
(`"aiter": {"commit": ...}`); a question without one gets no card. Where the check without a card ran another commit, or
does not say which, it decided nothing about the patch ("undecided"), and a review record may stand for it (below). On
the machine, before any server, `job.py` asks the AITER a server would import for its commit (`installed.py`: a
checkout's HEAD, or what the installed package says), writes it to `aiter.json` and serves nothing where it differs or
there is no AITER to import. The requests, the sizes, every setting and the thresholds are written into the plan, which
is not changed once a server ran.

### What could not be checked

Where the machine's AITER or a server's environment could not be read (a process without a record, a probe that did
not start, a package that names no commit), nothing is stopped: the servers run and their data is kept. `aiter.json` or
the server's `facts.json` lists it (`unchecked`), `judge.py` says it, and nothing of it passes: what would have been
wired ends `undecided`, with `seen` saying how it would have ended.

### A patch the check without a card decided nothing about

The check can end "undecided" because of where it ran and not because of the patch. A review record of the patch, one
JSON file a record passed with `--review-record FILE`, may stand for it:

```json
{"patch_sha256": "<sha256 of plugin.patch>", "reviewer": "<who>", "conclusion": "<one of the two below>",
 "cause": "check_environment", "why": "<why>"}
```

| `conclusion` | Who says it | What else is needed |
| --- | --- | --- |
| `verify_on_card` | a person who read the patch and why the check decided nothing | nothing |
| `isolated_run_ok` | the automatic review (`discover/flow`), which says only that the patch may be run on an isolated machine | the check's own `cause_code` in `verify.json` (or `verify_built.json`) is one of `missing_module`, `aiter_version`, `too_large_here`, `no_reference`, `config_unpublished` or `reads_values` (the patched route reads a tensor's value, which no check without values can follow: said only where torch refused such a read, a file the patch changes asked for it, the expected contract had taken every call and a kernel would serve each, and the engine's own function had returned; the review and the report say that the route waits for the device there); that the check ran another AITER than the sample, or does not say which, `plan.py` sees itself and counts as `aiter_version` |

All five are needed. Any other conclusion or cause keeps the patch off the card, and so does a record of another sha256:
a patch changed by a byte is reviewed again. A record is a permission to try and nothing more: whether the patch is
accepted is decided by what the card shows. It stands for the check alone: "not_taken" on the sample's AITER, numbers
that differ, constants, tests and the reviewer's list count as without it. `plan.json` and `judge.json` carry the record
with what the check itself said, and the outcome says that the question was undecided without a card and went on one by
that review.

A plan made with `--trial` also takes `"conclusion": "safe_to_trial"`, whatever the check's cause code: the reviewer
holds that the patch can be served on a machine, hands back what it does not take and passes its tests, and says nothing
of its numbers. A plan without `--trial` refuses it. The rest is as above: the record is of one sha256, and it stands
for a check that decided nothing alone.

### A question held on a small constant

Where the engine's function and the contract's reference do not show the same floors and epsilons, the question is held.
On eight ranks the hold is released only by what was measured on one card against the engine's own kernel, given with
`--compare FILE` (what a driver of `../supplement/compare.py` wrote, `"kind": "native_compare"`), and the plan refuses
it unless all of these hold:

- its contract is the question's, its schema file (`schema_sha256`) and the sources in it (`kernel_sources_sha256`,
  `"<schema file>#<source>"`) are the ones a server of the plan gets (the file as it stands in `--tree`, committed or
  not, and which no patch of the plan changes), and `compare.py` is the one that pooled;
- some point has the shapes and types the sample called with, and the sample ran no shape without a kernel;
- at every point the engine's own was shown on the card to be what the sample ran (`same`, or `same_by_kernels`), and
  without a card it was not shown to differ;
- the kernel ran the sample's AITER, the card passed its check before and after, and no metric of any output is above
  the engine's, with or without the floor, on the sample's inputs or on rows of very small values.

What that releases depends on the status the sample's diagnosis gave the constants. Unread (`unchecked`, `unread`): the
measurement releases it, and every point needs rows of very small values. Read and different (`differ`, or anything
else): a measurement does not release it; a person has to read both sources and record that they agree
(`--constants-record FILE`, `aklr-verified-constants/1` as `../campaign/rank/verified.py` reads it), a second person has
to confirm that record (`--constants-review FILE`: `{"record_sha256", "reviewer", "conclusion": "confirmed"}`), and
every source the record was read from has to be unchanged (`--source PACKAGE=DIR` names where each package's are; AKLR's
are `--tree`). A record that says they differ refuses the question whatever else was given. A comparison given for a
question that is not held has to hold as well. The outcome says what released the hold and names the files.

## The servers

Changes that can share a server do. Where one shares a server with another, it also has a group of its own, and
`job.py` runs those only when the shared server does not pass every question: what one change breaks is not held against
the other, and each question says how it ended alone (`outcome`) and together (`together`).

Each group is served by the sample's launch line:

| Arm | Change | CUDA graphs | The group's contracts | Requests | What it shows |
| --- | --- | --- | --- | --- | --- |
| P | yes | as sampled | on | one by one, then all at once | the server starts; each route is reached and asks AKLR |
| N | no | off | `AKLR_DISABLE` | one by one, twice, then all at once | what the engine computes, and whether its functions and its answers are the same twice |
| F | yes | off | `AKLR_DISABLE` | one by one, then all at once | the patched functions compute what the engine's own do (only where there is a patch) |
| S | yes | off | handed back, but in a compared call | one by one, then all at once | the numbers, and that AKLR's run leaves nothing behind (only where a kernel served in P) |

`probe/card_probe.py` is loaded into the server's processes. It wraps the sampled functions and AKLR's dispatcher after
the plugins' hooks were applied, and writes down what was asked and, in N and F, a digest of each call's tensors and
results. In N and F it also holds each sampled function as it was before the hooks took it.

The requests are the same for every server: prompts of words, one of token ids for each size of the schema files' rows
(and of `--tokens`), since a kernel is served at its listed sizes alone, and a load sent all at once. An engine may run a
step on after an answer has left. The requests are told apart by a label the ranks read as they call, so it changes only
once, for `--settle` seconds (3), no rank has entered a collective or started a sampled call and none is inside one, and
the ranks of each group have done the same number of both: a rank that is slow to a call the others have made is waited
for, however quiet the server is. Ranks that stay quiet and unlike for twenty times as long do not do the same, which
`judge.py` reports, and are waited for that once.

## Bit for bit

An engine need not answer the same requests with the same words twice, so what a change computes is compared inside one
server, on one call's inputs. In N and F, a call chosen as arm S chooses them (below), among those of the first pass and
of the load segment, runs the engine's own function twice and then as the server has it, every tensor a run wrote into
its arguments put back before the next. The engine gets the last result.

- In N the two runs of the engine's function have to be alike. Where they are not, the function differs from itself and
  equality is not asked: `undecided`. The same inputs answered otherwise from one pass to the other say that too.
- In F the two runs have to be alike, as they were in N, and what the patched function then returns and writes, with
  every contract handed back, has to be what the engine's own did. Either failing is `failed`.
- Calls of N's and F's serial requests that were given the same inputs have to have answered them alike, too: a change
  that alters something else as it loads alters the engine's own function in F, and only the unpatched server shows it.
  How often there was such a call is in the verdict; on an engine whose requests run differently it can be rare, and
  what the change does beyond that rests on the review of it.
- Where N's two passes answered the requests alike, F has to answer as N did as well. Where they did not, texts say
  nothing and the verdict says so.
- A traceback is counted against a server only up to where the check told it to stop (`stop_at_byte` in `facts.json`):
  an engine that is stopped logs what it gives up on.

## Ranks that no longer go in step

A patch that runs before or instead of a collective can leave one rank out of it, which a server of one process cannot
show. So each process of a server writes down (`calls/comm-<pid>.json`) how often AKLR served and handed back, how often
it entered each of the plan's collectives (`--collective`, the engine's all-gather by default) among which ranks,
inside the sampled functions and at all, and which it entered last. Once a server is ready it first gets two requests
with `--first-seconds` (600) to return in. Where one does not, or a later request does not return, or the server is not
ready in time, and a rank is inside a collective or the ranks of one group entered it a different number of times,
every process is asked for its Python stacks (`calls/stacks-<pid>.txt`), the server is stopped, the outcome is
`comm_incomplete`, apart from a server that did not start, and `job.py` starts no further server.

Where the server did answer, the groups are those the collectives were seen to be among; none is assumed. The question
is not passed where the ranks of a group entered one of its collectives a different number of times, or where AKLR
served or handed back differently among the ranks of a rank's smallest group. What differs from one group to another is
only listed (`between_groups` in `judge.json`): groups need not run the same requests.

## The numbers

In arm S some calls run twice, counted apart for each request, function and set of input shapes: the first such call
always does, and after it one in `--every` (7), `--compared` (6) of them at the most, while the process has compared
fewer than 96 beyond the first ones. The judging is by request, so no request is left without a shape it ran. A model
calls such a function once a layer with the same shapes, so the first calls alone would be its first layers, and a step
that shares no factor with the number of layers reaches others. Such a call runs three times: with every contract handed
back, with AKLR serving the contract under test, and handed back again, every tensor a run changed put back as it was in
between: a function that writes into its arguments starts each time from the same place. The engine's answer before
AKLR's run and after it have to be the same bit for bit; where they are not, and N shows the function to repeat itself,
the run with AKLR left something behind that changes what comes after it: `failed`. The engine gets the last result, and
every other call of the group's contracts is handed back too, so where N's two passes answered alike the server has to
answer as N did. Which calls are compared depends on the request, shapes and order alone, which the ranks of a model
share.

`shadow.py` judges the saved calls on the card afterwards. First, of every compared call, what the function returned
with AKLR serving, and left in the arguments it wrote, is held to what it was without: the relative L2 of a floating
tensor and the share of differing elements of any other may be no more than the plan's `glue` (`plan.py --glue`, 0.1).
A route that drops or adds a step after the op shows there and nowhere else. An argument that only the run with AKLR
wrote, and that the contract does not have the kernel write, is `failed` whatever its size. A call whose tensor
arguments are too large to keep a copy of (4 GiB) is not compared, and the question is `undecided` with that reason.

What one server saves stops at 60 GiB, shared by the ranks that save. A large argument is saved in pieces of 16 MiB,
each once by its content, so a KV pool saved again costs the pieces that changed. The saves are shared out over the
requests: of each request one call of each shape, then further ones only where they add little. The requests before the
load segment take at most half of the disk and 18 of the 24 calls a server saves, which `shadow.py` loads and compares
one at a time. A call left out of a shape that has one saved is counted in the verdict; a shape none of whose calls
could be saved leaves the question `undecided`. The verdict names the requests and leading tensor sizes compared, and
where AKLR took calls of the load segment and none of them was compared the question is `undecided`: only small batches
were checked. An input of the op that the kernel wrote into although the contract does not have it, seen by the
dispatcher right after the kernel on the first calls of a contract, is `failed`; a tensor that hangs on the engine's
objects and is no argument of the op is not looked at.

Then the numbers, against the contract's reference:

- **The engine's side** is what the sampled function returned without AKLR, where the function returns the op's outputs.
  Where it does more (a sum over the ranks after the op, more layers), the contract's Baseline runs on the same inputs
  and is the engine's side. The Baseline stands for the engine only where it is shown to run what the sample ran: of
  schema files `measure.py` showed it on a card, of a patch `../patch/baseline_check.py` is asked on the first such call.
- Errors are pooled over all compared calls, every metric of every output, with no margin. Above the engine's in every
  request is `failed`; above it in the sum but not in every request is noise, and `undecided`. `shadow.json` also keeps
  the errors of both sides of each compared call by itself.
- Every compared call is also held to the contract's error bound.
- Of schema files, only the calls those files served are judged.

## A trial of the tool

`plan.py --trial` makes a plan that tries the check itself on a machine: does a server start, are the labels and the
calls what they should be, are the results collected, how long does each step take (`timing.json`). The gate is the same.
Every group whose graph server got ready also gets its S server and `shadow.py`, even where nothing was served, and then
says that nothing could be compared. A cache that was not flushed, a first request past `--first-seconds` and an engine
that is not seen to be done with a request are listed (`unchecked`) and the server is driven on, unless the collectives
say a rank is out of step. No question gets servers of its own. Whatever was found is listed, every question that got a card ends
`trial_only`, and `job.py` exits 4 where the run got to its end and 5 where it broke off on the way: never 0.

## What `judge.py` says

| Outcome | Meaning |
| --- | --- |
| `refused` | `plan.py` kept it off the card; why is listed |
| `comm_incomplete` | a server's ranks no longer went in step and a request did not return |
| `trial_only` | a plan made with `--trial`: what was found is listed and nothing is accepted |
| `failed` | the server did not start or answer, the route raised or never asked its contract, an output differs, or a kernel is less exact |
| `undecided` | nothing decides it: no call, a function of the engine differs from itself, the new files served nothing, nothing could be compared, or the machine or a server could not be checked |
| `wired_native` | a patch is wired, and AKLR handed every call back (no kernel there yet) |
| `wired_numbers_unchecked` | wired, and a kernel served, but arm S did not run |
| `wired_served` | wired, a kernel served, and no error of it is above the engine's |

## Limits

- "Bit for bit" covers the calls that were compared in N, F and S, and between N and F the calls the requests made, up to
  the plan's limit for each function and request. Of a function that returns nothing, the tensor arguments it changed are
  what is compared, whole: a part of one that it does not write and that differs between two servers reads as a
  difference. An object a function returns that is no tensor, list or dict is compared by its type alone.
- Only tensors among a function's arguments, in lists and dicts too, are watched: a write into an object's own buffers,
  or past the end of an argument, is not seen.
- Where a function does more than the op, the engine's op is not observed but replayed by the Baseline, which
  `baseline_check.py` holds to the sample by the operators it launches, not by their results.
- `glue` catches a route that does other than the engine around the op, not a small error: that is the numbers' to
  judge. Implementations that differ by more than it on their own, as 4-bit activations do, need it raised.
- A collective contract's numbers are not compared.
- What the service gains takes a timed comparison of the service with and without the change, which this does not do.
- The calls of arm S are saved under `RUNS`, a large tensor once by its content: the weights of each compared layer.
  `RUNS` needs that much disk, and the reference memory on the card.
- `shadow.py` pools errors with `../supplement/compare.py`, the same as the schema files were measured with.
