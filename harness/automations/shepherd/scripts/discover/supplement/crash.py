# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""A process that runs a candidate's kernel, and what is known of one that did not end well.

    crash.py DEVICE

As a program it is the small check that a card still computes, which measure.py runs after a candidate's process crashed.
"""

import os
import re
import signal
import subprocess
import sys

# the signals a process dies of when its own code or the GPU's runtime ends it; a shell around it says 128 more
DEATHS = (signal.SIGABRT, signal.SIGSEGV, signal.SIGBUS, signal.SIGILL, signal.SIGFPE, signal.SIGKILL)
# what AMD's runtime prints when a kernel faults the card
GPU_SAID = re.compile(r"memory fault|memory access fault|memory_fault|HSA_STATUS_ERROR|GPU reset", re.I)
KERNEL_NAMED = re.compile(r"\bkernel: ([A-Za-z_][A-Za-z0-9_.]*)")
LOG_READ = 1 << 16


class CandidateFailed(Exception):
    """A process that runs the candidate's kernel did not give its result. The message is what it, or the way it ended,
    says. ``crash``: None where the kernel only raised; else how the process ended and what the card said of it."""

    def __init__(self, why, crash=None):
        super().__init__(why)
        self.crash = crash


def run(command, log, seconds, **options):
    """``command`` to its end with its output in ``log``, in a process group of its own that is ended with it. Its exit
    code, or None where it did not end in ``seconds``."""
    with open(log, "wb") as handle:
        process = subprocess.Popen(
            command, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, **options
        )
        try:
            return process.wait(seconds)
        except subprocess.TimeoutExpired:
            return None
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def signal_of(code):
    """The name of the signal an exit code tells of, or None."""
    if code is None:
        return None
    number = -code if code < 0 else code - 128
    if code < 0 or number in DEATHS:
        try:
            return signal.Signals(number).name
        except ValueError:
            return f"signal {number}"
    return None


def ended(code):
    """How a process ended, in words."""
    if code is None:
        return "did not end in time"
    if name := signal_of(code):
        return f"was killed by {name} (exit {code if code > 0 else 128 - code})"
    return f"ended with exit {code}"


def tail(log):
    """The last of a log, which is a stranger's text."""
    with open(log, "rb") as handle:
        handle.seek(max(0, os.fstat(handle.fileno()).st_size - LOG_READ))
        return handle.read(LOG_READ).decode(errors="replace")


def crash_of(code, log, gave=False):
    """None where the process ended on its own and the card said nothing, else {"ended", "card", "kernels"}: how it
    ended, the lines of the GPU's runtime, and the GPU kernels they name. ``gave``: whether it left its result, so that a
    line of the runtime alone is not a crash."""
    card = [line.strip()[:300] for line in tail(log).splitlines() if GPU_SAID.search(line)]
    if code is not None and signal_of(code) is None and (gave or not card):
        return None
    named = sorted({name for line in card for name in KERNEL_NAMED.findall(line)})
    return {"ended": ended(code), "card": card[:4], "kernels": named}


def told(crash):
    """A crash as one reason."""
    said = f"the candidate's process {crash['ended']}"
    return f"{said}; the card said: {' | '.join(crash['card'])}" if crash["card"] else said


def multiplies(device):
    """A small product on ``device``, exact in float32, against the host's: it raises where the card does not give it."""
    import torch

    drawn = torch.Generator().manual_seed(0)
    a, b = (torch.randint(-4, 5, (256, 256), generator=drawn).float() for _ in range(2))
    got = (a.to(device) @ b.to(device)).cpu()
    if not torch.equal(got, a @ b):
        raise RuntimeError(f"the product of two matrices on {device} differs from the host's")


if __name__ == "__main__":
    multiplies(sys.argv[1])
