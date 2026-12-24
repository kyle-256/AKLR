# Judging and audit tools for automated kernel optimization

The part of an optimization loop that decides and checks: a judge with fixed rules, readers that turn a server's raw
outputs into the judge's inputs, and audits that hold a run's records to what its files say.

**This is not the whole loop.** Not in this directory:

- the program that proposes candidates, runs the experiments and keeps the books;
- the step that puts the rows of all arms together into one `evidence.json`;
- the tests of the two audit scripts, which need that program's records.

| Directory | What it holds |
|---|---|
| [`CONTRACT.md`](CONTRACT.md) | the files between the program that runs an experiment and the judge |
| [`judge/`](judge/README.md) | `judge.py`, its tests and mutation check, and made-up adversarial inputs |
| [`evidence/`](evidence/README.md) | readers and samplers: rows from raw folders, accuracy, peak memory, kernel names, static coverage comparison |
| [`trace_count/`](trace_count/README.md) | how often each kernel really ran, counted from torch-profiler traces |
| `audit/` | `audit_run.py` checks one run from its directory; `raw_audit.py` rebuilds its evidence from the raw files |

## Tests

No card is needed. Run each from its own directory, as a script (not through pytest); `$AKLR` is an AKLR checkout.

    cd judge       && python3 -I test_judge.py && python3 -I mutate.py
    cd evidence    && python3 -B test_evidence.py $AKLR && python3 -B test_symbols.py $AKLR
    cd evidence    && python3 -B test_live_symbols.py $AKLR        # needs FlyDSL
    cd trace_count && python3 -B test_kernel_record.py $AKLR

## Audits

Each script's docstring says what it reads and what it cannot see. A check whose input is not given is reported as not
checked, never as a pass. `audit_run.py` pins the digests of `judge/judge.py`: a run recorded under any other copy of
the judge fails check R5, and a change to the judge has to change the two constants with it.

## Limits

The readers and audits were written against one serving setup (SGLang and vLLM with AKLR, ROCm cards, torch-profiler
traces). Their tests use stand-ins and made-up inputs; passing them is not evidence that a measurement on real cards is
right.
