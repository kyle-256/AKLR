# How often each kernel really ran, counted from traces

| File | What it does |
|---|---|
| `trace_count.py` | `count`: reads each arm's per-card traces and writes `kernel_counts` ([../CONTRACT.md](../CONTRACT.md)); `compare`: per-step differences between two arms. Steps and kernels are attributed by [`../../op_census/trace.py`](../../op_census/trace.py) |
| `kernel_record/sitecustomize.py` | measurement hook: records which AKLR kernels went into a graph (tells apart kernels that share a name) |
| `test_kernel_record.py` | the hook against stand-ins, without cards: `python3 -B test_kernel_record.py <AKLR checkout>` |

## Use

    python3 -I trace_count.py count --arm off=<rank0.json.gz> [--arm off=<rank1> ...] --arm on=<...> \
        [--plan plan.json] [--require KERNEL ...] [--capture-sizes 7,14,...] --out counts.json
    python3 -I trace_count.py compare counts.json --base off --cand on --layers 24,69 --out diff.md

## What a plan writer needs to know

- **Kernel names are the symbols in the trace**, not op names (FlyDSL adds a suffix, such as `latent_moe_front_0`). A
  `--require` name that no arm has but that is part of some kernel's name raises a warning and **no 0 is written** (listed in
  `unresolved_names`).
- **rows**: for vLLM, the step's token count, folded up to the smallest capture size not below it when `--capture-sizes` is
  given. For SGLang, `--capture-sizes` are the captured **batch sizes**: speculative steps and DECODE steps without
  speculation fold `bs` to them, prefill steps with `toks=` (eager) do not. Speculative SGLang steps (DRAFT / VERIFY) carry
  no token count, so rows is the string `"VERIFY bs=16"`; steps with `toks=` give an integer. A plan writes `rows` the same
  way.
- A count of zero is written as `calls: 0`. It is not written when the kernel has records outside all steps or the name does
  not match (the judge then has no number). `graph_launches_without_kernels` is passed on as it is.
- Two arms are compared by grouping new and old kernels by count only. Matching counts do not prove which replaced which.

## Limits

Counting is exact as far as the trace holds: a kernel replayed from a graph is attributed to its step through the launch's
correlation id, with or without AKLR.

| Case | How it shows / what to do |
|---|---|
| graph packet capture hides the kernel records of a whole graph | `graph_launches_without_kernels` > 0: the row counts as not counted. Start the traced server with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` and look at this field on a new image before trusting it |
| the profiler has a per-card record limit and stops silently | `trace_checks.steps_after_last_record` > 0: shorten the window |
| a ported kernel keeps AITER's name | a trace cannot tell them apart; use the hook below |
| only steps inside the window are seen | a row count that did not occur is not counted; take more windows |

Group by row count, never by a per-step average alone: one path may serve some row counts and not others.

## Same-named kernels: the measurement hook

Verified by reading the code and against stand-ins only; its records are not used as evidence by the judge.

The hook wraps `KernelDispatcher.dispatch`; it does no GPU work and reads no tensor values, so a captured graph does not
change. It adds time to every dispatch: do not load it on a timed arm (leave it off `PYTHONPATH`, or leave `KH_OUT` unset).
Paths that do not go through this entry point are not seen.

Read it by (row count, kernel symbol): how often the hook saw it at capture, and how often the trace shows it per step.

- Capture records at least the number of layers, and per-step counts that match: AKLR's kernel.
- No capture record while the trace still shows the name every step: AITER's (for example a kernel only called during
  warm-up that fell back to native at capture).
- A dispatch that fell back at capture (`not_warmed`, `no_schema`, ...) says why in the record.

Three cases need a person: capturing one size in two modes doubles the records; a breakable graph captures a step in pieces
(sum by row count); a draft and a main model using one op add up. A kernel launched on a stream that was not captured is
not in the replay.
