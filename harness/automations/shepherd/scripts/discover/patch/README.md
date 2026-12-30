# From a diagnosis to a checked plugin patch

The diagnosis (`../run.py`) ends with a list of reviewed questions. These programs take the ones AKLR has no route
for and the ones its route declines, have an agent write the plugin change, check it without a GPU, and say what a
kernel campaign would start from. Every question ends in a row of `summary.md`: how it ended, or where it stopped and
why. Nothing is pushed, opened or run on a card.

```bash
python3 chain.py --capture CAPTURE --tree AKLR --image IMAGE --out NEW_DIR
```

`CAPTURE` is the sample's directory, with the engine's and AITER's sources under `sources/`. The chain builds the
evidence pack from it (`--pack` starts from one built before), says how the sample is to be judged with
`--aiter-stack image` and `--regression` as a workflow request does, and writes what a person put in beside those
inputs into `summary.md`.

`AKLR` is a clean git checkout; its HEAD is what every step reads and patches. `IMAGE` holds `rootfs/` and
`config.json` of the serving image the sample ran on. The check starts a chroot with its own namespaces, so the
command runs as root. Only SGLang calls can be checked without a card today.

## Before the first run

- The `claude` client is on `PATH`: every agent is one run of it in a sandbox.
- The model is named by `MODEL_BASE_URL` and `MODEL_API_KEY` (or `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY`).
- `IMAGE` is unpacked beforehand; the chain stops at once where it holds no `rootfs/` or `config.json`. `REF` names
  the image by its digest, `name@sha256:…`, and `manifest.json` has to be that manifest byte for byte: a run of the
  whole flow (`discover.flow`) takes the directory for a workload only by it.

  ```bash
  python3 -I patch/prepare_image.py --image REF --out IMAGE
  ```

  It unpacks `REF` with `crane`, or with `--from DIR` shares an unpacked directory of the same image by hard link.
  Where the workload is served on another AITER than the image holds, `--aiter-commit`, `--aiter-repo`, `--ck-repo`
  and `--flydsl-wheel` put that one in its place and build its modules inside the image, which takes an hour or more on
  64 cores; `--aiter-version` names the commit's version where the repository has no tags. It needs root.

  An image that holds a copy of AKLR, or that something was installed into after it was unpacked, is refused: the
  checks are of the tree under test.

  The checks run as nobody, so the preparation, and ① of a run, refuse an image whose `dev/null`, `zero`, `random` or
  `urandom` is missing or shut to other users. `crane` is not downloaded for you: where an image has to be unpacked and
  it is not on `PATH`, the message says which release to take, its sha256 and where to put it. A run that finds its
  image prepared needs no `crane`.

  The flow's `check.image` may also name a directory that holds several of these. It takes the one unpacked from the
  workload's image whose installed AITER is the one the workload is served on, and stops at ① where none is. An image
  into which another AITER was installed keeps the first `manifest.json`; its `config.json` names that AITER in
  `AITER_COMMIT`.

- Where the sample's server ran the image's own AITER, add `--aiter-stack image`; the gate of the evidence pack
  refuses the sample without it.

A diagnosis that stops prints the reason its `run_record.json` gives. `run.py --resume` goes on from there, and
`chain.py --pack OUT/pack --run RESUMED` with a new `--out` takes it up again.

`--parallel N` (5 without it) is how many agents run at once, in the diagnosis, the writers and the builders.

There is no switch that stops after the diagnosis. To write patches for some questions only, start again with a new
`--out`, the earlier run's pack and diagnosis, and the ids: `--pack OUT/pack --run OUT/run --only ID...`. The ids are
in `OUT/targets/index.json`; the earlier run may be interrupted once that file is there.

| program | does |
|---|---|
| `handoff.py` | each confirmed `route_missing` or `declined` question as `target.json` (what the writer is told) and `case.json` (what the check calls); every other question with why not |
| `write.py` | one agent per question in a sandbox, which cannot read `harness/automations` or `harness/tests`; only `aklr/plugins/` and `tests/plugins/` of what it leaves are taken. The change's tests run with each AKLR op double set by monkeypatch held to the op's contract (`op_doubles.py`); a test file that stands something in by other means is marked as no evidence. A change goes back to its writer where the screen before the review would refuse it (`discover/flow/reviewer.py`; the writer's task lists what it refuses), where its tests do not pass, or where no case of them passed with the op's double taking a call of its contract: with what was found and nothing else, twice at most in all. Each return is in the row (`returns`), with the test files, functions and cases it took away; what still holds after the last is refused as without a return. A change written before runs recorded which cases take a call is refused the same way, and `--redo patch` writes it again |
| `calls.py`, `built_call.py` | where the sample does not give the call's outer arguments, an agent writes `build()`, accepted only if the engine's own function then issues exactly the sampled operators. An object of an engine class is also held to what its `__init__`, and its bases', set on every way through them. What the function's own object or an argument of the call lacks is named to the builder with the line that sets it, within its tries, and nothing else of the run; what an object held by one of them lacks is only recorded. A build that still lacks something is used as it is and the record says what (`lacking`). A route that raises reading such an attribute, or a field a stand-in of the build's lacks and the engine has, is left undecided, not held against the patch, and the review alone does not put it on a card |
| `verify.py`, `verify_in_image.py`, `value_check.py`, `verdict.py` | the card-less check, below |
| `target.py` | for a change that is taken, matches and has no usable kernel: the schema and starting kernel of a campaign, from the calls the dispatch recorded |
| `reads.py` | what each agent of a run was given and read |

## What is handed over, and what is not

A route never replaces an AITER function, or a function that only wraps one (section 2 of
`harness/skills/add-aklr-plugin/SKILL.md`). Where every sampled stack through the call site runs one and the same
AITER function, no patch is written: the row gives the outlet, `aiter_provider` (AITER asks AKLR there) or
`aiter_interface` (AITER has to open one). Where some stacks run AITER's own function and some what the engine or
torch computes, the writer is told to route only the latter. A stack that goes into AITER without showing which function
runs, or an operator of AITER's with no frame of it, is not taken for the engine's own work: the outlet is
`native_unclear` and no patch is written. So it is where the sampled AITER's sources do not show whether its interface is
on the function.

`precedent` is left to a person. It takes all of: the sampled AITER puts its plugin interface neither on the function
the engine called nor on what that calls; a provider of AKLR with a selector imports one of them; and an `aiter_*.py` of
the engine's plugin already routes for an AITER without the interface. The row names that file. No patch
is written, and it does not count as taken. Whether the route's conditions can be made the selector's is not checked.

A `declined` call is handed back on purpose. Its target gives the condition's line, what is written beside it and the
commit that wrote it, where the checkout holds its history. A patch is taken only if the writer's report says why the
call is handed back and why it can be opened now, and if the check shows that by running the call: without the patch it
is handed back, and with the patch it is then tried at values of the condition that the sample does not show.

| the patched route, at those values | the row |
| --- | --- |
| hands every one back | taken |
| takes some, and a test that can hand the call back still reads the value | `widened_for_a_person`: the values and the writer's reason are listed; it counts only once a person has agreed |
| takes some, and no such test reads the value any more | `condition_removed`: not taken |

`gates.py` answers the second column from the source, without running it: a test whose branch returns a
`FallbackReason`, and what the functions such a test calls return. A value only written to a log, set aside, or asked
where nothing is handed back does not count. Where the source cannot be told, the change goes to a person, not to a
refusal. Where either run does not get an answer, the check is tried once more with a builder, and else the row is
undecided. What the diagnosis holds on precision stays unchecked here, whatever the comparison on this machine says
(`numbers.cannot`: `held`). One case is not held here: a question held on `numeric_difference` alone, with its kernel
there (`after_wiring`: `ready`). Its case carries the stated difference under `numeric_difference` in place of `held`,
and the comparison on a card is what answers it: a match on this machine keeps nothing by itself.

## What "taken" means

Two columns, and both have to pass.

**Wiring.** The patch applies; a route hooks the sampled function; the caller's own reference to it is replaced; the
call asks the expected contract and the contract takes it; what comes back has the shape, type and device the
engine's function returns, also with other dtypes and on the CPU; the code that asks is code the patch changed.

**Numbers.** The engine's function and the patched one are traced on fake tensors, and both records run again on
random CPU tensors, the contract's Reference standing for the kernel. They have to agree within the contract's own
error bound at the sampled shapes, at a second set of shapes, and for each variant the engine takes. Also not
allowed: writing an argument the engine leaves, a result that does not depend on what the op writes, narrowing an
argument the engine keeps, a constant neither the engine nor the question names. Where the engine's function cannot
run on a CPU, the patched one is compared with the Reference of the call as the question states it, and the result
says so. What cannot be compared is `unchecked`, which is not a pass; `numbers.cannot` says what kind of thing stands
in the way (`no_reference`, `host`, `held`, `other`), and the report says how each kind can be compared.

A verdict is `taken`, `not_taken` or `undecided`. The process that imports the patched tree only reports facts;
`verdict.py` judges them outside its sandbox.

**Which AITER.** A verdict is of the AITER the sample was served on. Where the image's `AITER_COMMIT` names another,
pass `--aiter-repo`, a git repository of AITER that holds the sample's commit: the check takes that commit's sources
from it, compares each file with the commit's own name for it, and imports them instead. Nothing is checked out or
fetched, and the job cannot write them. The prebuilt code of the image is not used with them, so what needs it decides
nothing. Without the repository, or where the sample names no commit or no version, the verdict is `undecided` before
anything runs. `aiter` in the result says which AITER it was and where it was imported from.

## How the check is shut in

The check imports a patch an agent wrote and runs an agent's `build.py`, so its sandbox is held to what the job's own
programs are held to (`sandbox.apart`, which holds the sample to admission), with the same functions, and shut in the
serving image besides (`verify.py`, `confine.py`).

| | the check | the job's programs |
| --- | --- | --- |
| Network | a namespace of its own, nothing in it | the same; loopback relays nothing without a model socket |
| IPC | a namespace of its own | the same |
| Unix sockets | refused (`netns.only_ip_sockets`), stream pairs excepted | the same |
| Kernel keys | the session keyring is joined as root before the change of user (`netns.py --new-keyring`) and its number checked inside; the calls on keys are refused | a keyring joined inside; the calls are refused |
| User | nobody | the job's user, to read what the job was given |
| Readable | the image, without `tmp`, `proc`, `sys`, `dev` and all of `etc` but the files `sandbox.SYSTEM` names; no link out of it; the check's own directory | `sandbox.SYSTEM`, the interpreter, what the program is given |
| Writable | the check's `home` | the program's own directory |
| Environment | the image's and the sample server's, built here; nothing of the job's | built here; nothing of the job's |
| `/proc` | none | one of its own where the machine allows, else the list of processors |
| `/sys` | none | none |
| Devices | `null`, `zero`, `urandom`, `random`, those the image's `dev` holds | the same four |
| Attributes (mode, owner, times) | the calls succeed and do nothing | the same |
| Lifetime | a PID namespace ended with its maker, below `reaper.py`; a time limit | the same |

An image unpacked by `crane export` has no device nodes. Where the code under check opens one, make them first:
`mknod -m 666 IMAGE/rootfs/dev/null c 1 3`, and `zero` (1 5), `random` (1 8), `urandom` (1 9) the same way.

## What the check does not show

- No kernel runs. Its accuracy and speed are the campaign's and the admission's to measure.
- Numbers are compared on random data at the shapes and dtypes above, not on the service's data or other shapes.
- A route that launches a kernel itself (`serving`, or calling AITER directly) cannot be compared.
- Behaviour that depends on values is not reachable with fake tensors.
- The facts come from the interpreter that imports the patch: code written to deceive the check could. A patch is
  still reviewed by a person before it is merged.
