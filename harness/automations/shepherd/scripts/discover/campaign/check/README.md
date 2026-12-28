# Checking an agent's answers about a sample

An agent reads an evidence pack and says, for every item of it, whether AKLR could take the framework's call over
(`../agent/TASK.md` is its task). The programs here give the facts and check the facts its answers rest on. They never
say what an answer should be: a claim that cannot be verified turns the entry into `undecided`, with the reason.
Nothing needs a GPU or a model. They need Python with torch, and the dependencies of AKLR.

| Program | What it does |
|---|---|
| `contracts_index.py --tree <AKLR> --out <new dir>` | lists every contract of the tree for the agent to read |
| `check.py --pack <evidence> --tree <AKLR> --answers answers.json --out checked.json` | checks the answers |
| `merge.py --pack <evidence> --tree <AKLR> --out <new dir> g1/answers.json g2/answers.json` | joins the answers of several groups into one frozen question list |
| `confirm.py --pack <evidence> --tree <AKLR> --merged merged.json --out reviewed.json review.json` | puts an independent review beside the questions |
| `discriminate.py --aklr <AKLR> ...` | tells whether a function of a dependency can be taken over |
| `../agent/make_schema.py [--check]` | writes `../agent/answers.schema.json` from the checker's own names |

## The evidence pack is not trusted

An evidence pack may come from anyone.

- AKLR is imported only from the tree given with `--tree`, which you must trust. A tree path the pack records is never
  used. Without `--tree` the program stops with a non-zero exit code.
- When the commit the pack records is not the commit of `--tree`, a warning is printed, and both are written to the
  result.
- Ids of the pack that become part of a path may not hold a separator or `..`.
- The pack does name the directories of the framework sources, which are read and parsed, never imported. A result
  quotes lines of them: read a stranger's pack before you send results back to its author.

## Precision

That a contract allows no error does not mean its output equals the native one bit for bit. Nothing here releases a
kernel because of a contract's error bounds.

For every question it lists, `check.py` records in `constants` the floors and epsilons (float literals below 1e-3 in
magnitude, finfo's `tiny` and `eps`) that the function at the call site and the contract's reference reach through their
calls (`constants.py`), each with its line, its purpose and whether the sampled calls use it. A sample's shapes show
neither a floor nor an epsilon, and random inputs seldom reach them.

A constant is not counted where the sampled calls cannot have used it (`not_used`): a default that every call which
reaches it replaces, or a statement they did not run, named in `not_run`. What they did not run is known from the sampled
stacks, which say what the function called, and from the attributes that a route on the function read in the sample.
A constant in a branch that nothing decides is one the calls may use (`maybe`).

Only constants of one purpose are compared, a floor with a floor. The question is held in three cases: `differ`, where
both sides use one and their values part; `unread`, where a value of one side was not read on the other; `unchecked`,
where a side could not be read at all. `same` and `none` do not show that the two agree.

The bodies of the sampled kernels are read too: those of the entries an answer covers and those that other entries
launch in the same steps of the function, such as a quantization that many callers share, but not what AKLR launched.
`merge.py` reads the entries that hand one function to one contract together.

- A Triton kernel is read from the sources that came with the sample (`constants_triton.py`), with what it calls. It
  counts as read only where every call in it leads into a source that is read, or is the compiler's or Python's own.
  Where a kernel is given a `repr`, the names that it was built with and that a launch gives it are the kernel's too,
  and what stands under a flag that the symbol writes as false was not built.
- AITER's C++ is read only where the AITER that was sampled is given, as `--aiter-repo` with `--aiter-commit`
  (`constants_cpp.py`): the commit has to hold every Python file of AITER that came with the sample, and of each sampled
  kernel found in its `csrc` only the kernel's own body is read, not what the body calls. A constant under an
  `if constexpr` that a bool parameter of the template decides is counted as the arguments in the sampled symbol say.

Every other kernel is listed in `unread_kernels` with why: `binary only`, where it is shown to have no source (a kernel
of a generated ROCm library or runtime, or one that a code object under `hsa/` of the sampled commit holds); `sources
not given`, where no AITER repository that fits the sample was given; `source not read` otherwise. A body that was not
read may hold anything, so:

- `same` becomes `unread`: the two sides are not said to agree. A person's record of both sources lifts it, or a
  comparison on inputs that reach every value either side was read to have.
- `none` becomes `none_seen`: no constant was seen on either side. It holds nothing, since no kernel replaces a native
  one before the errors of both were measured on the same inputs. Where one of those kernels has a source to read (any
  reason but `binary only`), that comparison has to include rows near zero and all zero, with their errors reported
  apart: `rank.py` says so in the condition of the question and `handoff.py` in `card_inputs` of the case.

## Tests

```bash
# No torch: pytest and pyyaml are enough. The Shepherd tests workflow runs these.
python -m pytest harness/tests/shepherd/test_discover_check*.py
# The cases that bind a call: torch and the dependencies of AKLR, no card. The same workflow, in a job with CPU torch.
python -m pytest harness/automations/shepherd/scripts/discover/campaign/check
```

The data is made up, and both sets build it with `harness/tests/shepherd/discover_check_world.py`. AKLR is read from
the repository the tests are in, or from `AKLR_TREE`.
