# Optimize and deliver kernels

## Route

Use this playbook to write kernels for AKLR schemas that have none. The Orchestrator owns the request across
runs. A fixed, fully specified request can enter `kernel-campaign.yml` directly. Making a kernel that AKLR already
serves faster is not supported yet: say so, and do not dispatch it.

Each target is one schema, or one regime of its Points. Its Worker runs the campaign of `harness/skills/forge-loop-campaign`: it prepares the task,
runs KernelForge's loop, reviews and stress-tests the kept kernel, and has `aklr validate` measure it in a clone the
agent had no access to. Only that measurement counts for the goal.

- **Maximize**, the default: keep the best kernel until no direction is left to try. Then the goal is met.
- **Reach**, only when the request states a speedup: stop once every Point reaches it over AKLR's baseline. When the
  request asks for an average or another statistic, ask, because the Worker decides per Point.

Escalate conflicting tradeoffs and changes to the authorized scope.

## The plan

`targets` is a JSON array of 1 to 64 objects:

- `id`: a lowercase slug matching `[a-z0-9][a-z0-9_-]{0,63}`, unique in the plan. Keep a target's `id` when you
  continue it: its saved state is found by it.
- `schema`: the schema's name, the directory under `aklr/plugins/**/impls/<language>/`. It must have no kernel,
  and the plan is refused when kernels of the same name already serve all of its Points, or when several schemas without
  a kernel share the name.
- `points`: the Points this target writes a kernel for, a list of `axes` exactly as the schema's `workloads` write them,
  e.g. `[{"m":1},{"m":2}]`. Omit it for all Points. Keep it when you continue the target: with other Points it starts over.
- `starting_kernel`: the kernel to start from, a `kernel.py` or a directory with one, as a path in this repository. It
  must pass AKLR on every Point of the target. A plain GEMM, with no inputs but `a`, `b` and `bias`, needs none. Every
  other schema does: when the request names none, ask for it, and propose the nearest kernels under
  `harness/scripts/kernel_book/sources/` or already delivered for the op. `backend` must be its language. A HIP kernel
  cannot be one.
- `backend`: `flydsl` (default), `triton`, `gluon` or `tlx`.
- `ranks`: an integer from 1 to 8, the GPUs the schema's kernel runs on. Default 1. A node has 8.
- `hours`: the loop's time limit, from 1 to 12, over all runs of the request. Default 12. Each hour of a
  target costs about $10 to $17 of model use.
- `speedup`: the factor of Reach, or omitted for Maximize.
- `simulate`: only when the request asks for a simulated campaign. It replaces `schema` and ends the target on a test
  worker, without an agent or a kernel, as `success`, `unmet`, `failure`, `stopped` or `interrupted` (interrupted on
  attempt 1, a success when the run is re-run). Never infer a speedup or accuracy from it.

When targets were given at dispatch, use exactly those. Otherwise take the targets the request
names explicitly and fill in only the defaults it does not state. Never invent a target, a rank
count, a speedup or a simulation.

Then follow "Split small M from large M" in `harness/skills/forge-loop-campaign/SKILL.md` § Before step 1: a schema whose
Points have different bounds becomes one target per regime, with the same `schema`, an `id` and `points` of its own, and
each Point in exactly one of them. Each regime is a campaign with a card and a cost of its own, so say in `reason` where
you split and why. Do not split targets that were given at dispatch.

## Missing or unclear conditions

When the request does not name its targets, names more than 64, or states anything that does not
fit the plan above, do not dispatch. With an issue, call `add_comment` on the supplied issue number,
listing exactly what is missing or wrong and how to re-run (`/shepherd kernel` or the
`shepherd:kernel` label). Without an issue,
call `noop` with the same explanation.

## Dispatch

When the plan is complete, call `kernel_campaign` once, with no `ref` and with exactly these string
inputs: `request` is the supplied request, unchanged, `issue` is the supplied issue number or an empty string,
`continues` is the Worker run to resume or an empty string, `reason` is one sentence on why you
delegate this plan, `targets` is the plan as compact JSON, `deliver` is `"false"`. Only a maintainer dispatching `kernel-campaign` directly may
authorize delivery. Post no comment after a dispatch: the campaign reports its own progress and
records its conclusion on the issue. A request has one campaign at a time: a second
dispatch is refused unless it continues the latest one after it ended.

## Recovery and delivery

Check the saved plan and the result artifact for each target before deciding what to repeat.
Leave targets that met their goal alone. Continue the others by how they ended:

- `interrupted` or without a result: continue unchanged. The Worker resumes from the last round it saved.
- `failure`: the report says which step failed. Continue only when the evidence shows what to change, or that the
  failure was not the target's own.
- `unmet` because the time limit was reached: ask whether to continue, naming the best speedup and the cost of more
  hours. Never extend it yourself: more hours need a new request from a person.
- `stopped`, or `unmet` for another reason: continue only with new information, a changed goal or a strategy the
  evidence has not ruled out. Otherwise ask whether to accept the best result.

A simulated `failure`, `stopped` or `unmet` target ends the same way every time, so ask instead. A person can
still rerun the failed jobs with `/shepherd retry <run_id>`. A revised objective or wider scope warrants a
separate request. A completed assignment alone cannot close a request with outstanding targets.

A run that a maintainer dispatched with `deliver` opens a draft PR with its validated kernels when every goal is met.
Report regressions and gaps, and keep human changes on an existing PR. Ask before a partial delivery outside the
agreed scope.
