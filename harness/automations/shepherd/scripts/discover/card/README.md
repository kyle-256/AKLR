# The card check

What a patch of the plugins still has to show after it passed the check without a card (`../patch/`): that the
sample's own server starts with it and gets to AKLR through it, and that with AKLR handing every call back it
computes what the engine computes without it.

```bash
python3 -I plan.py --chain OUT --tree AKLR --reviewed FILE --out PLAN      # before a card is asked for
python3 serve.py --plan PLAN --group 0 --arm P --tree AKLR --weights DIR --out RUNS/g0-P      # on the machine
python3 -I judge.py --plan PLAN --runs RUNS
```

## Which patches get a card

`plan.py` refuses a question unless all of these hold; what was not found counts against it.

- the patch changes `aklr/plugins/` and `tests/` alone, and makes no link, rename or copy;
- the check without a card found its call taken and its numbers matching, and the question and the patch carry no
  number of their own where the engine has one of the call's;
- its tests passed;
- its sha256 is in the reviewer's list.

The patches that apply together share a server. The requests and every setting are written into the plan, which is not
changed once a server ran.

## The servers

Each group is served three times, every time by the sample's launch line.

| Arm | Patch | CUDA graphs | The group's contracts | Requests | What it shows |
| --- | --- | --- | --- | --- | --- |
| P | yes | as sampled | on | one by one, then all at once | the server starts; each route is reached and asks AKLR |
| N | no | off | `AKLR_DISABLE` | one by one, twice | what the engine computes, and whether it is the same twice |
| F | yes | off | `AKLR_DISABLE` | one by one | the patched functions return what N's did |

`probe/card_probe.py` is loaded into the server's processes. It wraps the sampled functions and AKLR's dispatcher
after the plugins' hooks were applied, and writes down what was asked and, in N and F, a digest of each call's tensors
and results. It changes nothing that is computed.

## What `judge.py` says

| Outcome | Meaning |
| --- | --- |
| `refused` | `plan.py` kept it off the card; why is listed |
| `failed` | the patched server did not start or answer, the route raised or never asked its contract, or an output differs |
| `undecided` | nothing decides it: the probe saw no call, the engine differs from itself, or nothing could be compared |
| `wired_native` | wired, and AKLR handed every call back (no kernel there yet) |
| `wired_numbers_unchecked` | wired, and a kernel served: **its numbers are not judged here** |

"Bit for bit" covers the calls the requests made, up to the plan's limit for each function and request. A function
whose work is all in place returns no tensor; then only the answers' text is compared, and that is `undecided`.

## Not here yet

The comparison of a serving kernel's numbers with the sampled native op's, on the calls of a real server.
