# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Inside the serving image, no card: what discover.patch.baseline_check says of each entry of a plan, at each size,
and of a kernel taken from another point whether its own code refuses a call of that size ("refuses").

    native_in_image.py plan.json TREE      (native_check.py runs it; the patch check's files are copied beside it)

Tensors are fake cuda tensors, kernels run nothing, and the card is stood in for as the patch check does it. It says
nothing where the image's AITER is not the one the plan names: the Baseline of another one is not the card's. It runs
the Python of the tree's kernels, which may be a model's work, so it runs only where native_check.py shuts it in
(verify.confined, which mounts no /proc).
"""

import contextlib
import json
import os
import re
import subprocess
import sys
import traceback
import types
from importlib.metadata import distribution
from urllib.parse import unquote, urlparse

# the languages whose launches the stand-in holds back: a kernel of another compiles for a card as it is built or run
PROBED = ("triton",)
# what the stand-in replaces and trying a kernel puts back for that while
HELD_BACK = {}


class FrontEndDone(Exception):
    """Raised once the compiler's front end has run: nothing after it is wanted, and nothing is launched."""


def installed_aiter():
    """The commit of the AITER that is installed: of a checkout installed in place, that checkout's."""
    try:
        info = json.loads(distribution("amd-aiter").read_text("direct_url.json"))
        if "vcs_info" in info:
            return info["vcs_info"]["commit_id"]
        here = unquote(urlparse(info["url"]).path)
        command = ["git", "-c", f"safe.directory={here}", "-C", here, "rev-parse", "HEAD"]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as error:  # noqa: BLE001 -- what cannot be read is not the one asked for
        return f"unreadable: {type(error).__name__}"


def stand_in(target, compute_units, imports):
    # verify_in_image takes a JSON file and a tree from the arguments as it is imported: ours are such a pair
    import verify_in_image
    from baseline_check import open_routed

    open_routed()  # before anything imports AITER
    verify_in_image.own_jit_directory()
    verify_in_image.card_is_there(target, compute_units)
    import torch

    torch.set_grad_enabled(False)
    with contextlib.suppress(ImportError):
        from triton.runtime.jit import JITFunction

        HELD_BACK["run"] = JITFunction.run
    failed = verify_in_image.import_on_the_card(["aiter", *imports])
    print("IMPORTS " + json.dumps(failed), file=sys.stderr, flush=True)
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.current_stream = lambda device=None: types.SimpleNamespace(
        device=torch.device(device or "cuda:0")
    )
    try:
        from triton.runtime.jit import JITFunction

        JITFunction.run = lambda self, *args, **kwargs: None
    except ImportError:
        pass


def said_of(tree, entry, axes):
    """The check's answer for one entry at one size, on fake tensors of that size."""
    import torch
    from baseline_check import baseline_check
    from torch._subclasses.fake_tensor import FakeTensorMode

    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    path = os.path.join(tree, entry["schema"])
    registry = ContractRegistry.default()
    with open(path, "rb") as handle:
        schema = registry.parse_schema(handle.read(), path)
    contract = registry.get(schema.contract_id)
    workload = ContractWorkload.of(schema, axes)
    call = workload.assemble_call(workload.draw("compare 0", "cpu"), "cpu")
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = {
            k: torch.empty(v.shape, dtype=v.dtype, device="cuda") if isinstance(v, torch.Tensor) else v
            for k, v in call.items()
        }
        return baseline_check(contract, fake, entry["native"])


@contextlib.contextmanager
def compiling():
    """Within it a launch of a Triton or Gluon kernel runs the compiler's front end, which is where a kernel's
    static_assert is, and launches nothing."""
    from triton.compiler.compiler import ASTSource
    from triton.runtime import driver
    from triton.runtime.jit import JITFunction

    sources = [ASTSource]
    with contextlib.suppress(ImportError):
        from triton.experimental.gluon._runtime import GluonASTSource

        sources.append(GluonASTSource)

    def front_end(make_ir):
        def only(self, *args, **kwargs):
            make_ir(self, *args, **kwargs)
            raise FrontEndDone

        return only

    def compile_only(self, key, signature, device, constexprs, options, attrs, warmup):
        target = self.device_caches[device][2]
        source = self.ASTSource(self, signature, constexprs, attrs)
        with contextlib.suppress(FrontEndDone):
            self.compile(source, target=target, options=options.__dict__)
        # the launch returns here where there is no kernel to launch

    held = [(JITFunction, name, getattr(JITFunction, name)) for name in ("run", "_do_compile")]
    held += [(source, "make_ir", source.__dict__["make_ir"]) for source in sources]
    JITFunction.run, JITFunction._do_compile = HELD_BACK["run"], compile_only
    for source in sources:
        source.make_ir = front_end(source.__dict__["make_ir"])
    driver.active.get_current_device = lambda: 0
    driver.active.get_current_stream = lambda device=None: 0
    try:
        yield
    finally:
        for owner, name, value in held:
            setattr(owner, name, value)


def asserted_at_compile(error):
    """The line of the static_assert that ``error`` comes from, or None. The compiler raises it as itself or, from a
    function the kernel calls, as the cause of another error."""
    while error is not None:
        if type(error).__name__ == "CompileTimeAssertionFailure":
            lines, at = (error.src or "").split("\n"), getattr(error.node, "lineno", 0)
            return lines[at - 1].strip() if 0 < at <= len(lines) else "static_assert"
        error = error.__cause__
    return None


def refusal(error, root):
    """``error`` as said where it is a kernel's own refusal: a static_assert met as it compiles, or an assert or a
    raise written in its own files, below ``root``; else None."""
    if line := asserted_at_compile(error):
        return f"CompileTimeAssertionFailure as it is compiled ({line[:200]})"
    frames = traceback.extract_tb(error.__traceback__)
    last = frames[-1] if frames else None
    if not (root and last and last.filename.startswith(root + os.sep)):
        return None
    if not re.match(r"(assert|raise)\b", last.line or ""):
        return None
    where = f"{os.path.relpath(last.filename, root)}:{last.lineno}"
    return f"{type(error).__name__} at {where} ({last.line[:200]})"


def tried(tree, name, axes):
    """What the kernel of a schema file does with a call of these sizes, on fake tensors with its launches compiled as
    far as the front end and nothing launched: "" where it takes it, the line of its own that refuses it, or None
    where nothing can be told."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.runtime.builder import BuilderRegistry
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    root = None
    try:
        path = os.path.join(tree, name)
        with open(path, "rb") as handle:
            schema = ContractRegistry.default().parse_schema(handle.read(), path)
        # what a kernel prints is not a line of this check
        if schema.kernel.language not in PROBED:
            return None
        with contextlib.redirect_stdout(sys.stderr):
            runnable = BuilderRegistry.get_instance().build(schema)
        root = sys.modules[runnable.metadata.misc["module_name"].split(".")[0]].__path__[0]
        built = BuiltKernel.build(schema, "cuda:0")
        drawn = ContractWorkload.of(schema, axes).draw("compare 0", "cpu")
        with contextlib.redirect_stdout(sys.stderr), compiling(), FakeTensorMode(allow_non_fake_inputs=True):
            fake = {
                k: torch.empty(v.shape, dtype=v.dtype, device="cuda") if isinstance(v, torch.Tensor) else v
                for k, v in drawn.items()
            }
            built.bind(fake, axes)()
    except (Exception, SystemExit) as error:  # a kernel that cannot be tried here is left to the card
        return refusal(error, root)
    return ""


def refuses(tree, entry, axes):
    """The line by which the entry's kernel refuses this size, or None. It counts only where the kernel it was taken
    from, tried the same way at a size it passed at, takes that call: what stops it there too is not about the size."""
    if entry.get("from") in (None, entry["schema"]) or not (said := tried(tree, entry["schema"], axes)):
        return None
    with open(os.path.join(tree, entry["from"])) as handle:
        passed = [w["axes"] for w in json.load(handle)["workloads"] if w.get("accuracy") == "passed"]
    return said if passed and tried(tree, entry["from"], passed[0]) == "" else None


def main(plan_path, tree):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # where the patch check's files are
    with open(plan_path) as handle:
        plan = json.load(handle)
    entries = plan["entries"]
    if (here := installed_aiter()) != plan["aiter"]:
        raise SystemExit(
            f"the image's AITER is {here}, the tree's stack.json names {plan['aiter']}: install that one into the image"
        )
    if os.path.exists("/proc/self"):
        raise SystemExit("the tree's kernels are run only inside native_check.py's sandbox: this is not it")
    with open(os.path.join(tree, entries[0]["schema"])) as handle:
        target = json.load(handle)["kernel"]["targets"][0]
    stand_in(target, int(os.environ["CU_NUM"]), plan.get("imports") or [])
    found = []
    for entry in entries:
        for axes in entry["rows"]:
            try:
                said = said_of(tree, entry, axes)
            except Exception as error:  # noqa: BLE001 -- what cannot be asked here is left to the card
                said = {"status": "unchecked", "why": f"{type(error).__name__}: {error}"[:300]}
            found.append((entry, axes, said))
    # after every Baseline was asked: what importing a candidate's code changes reaches none of them
    for entry, axes, said in found:
        line = {"schema": entry["schema"], "axes": axes, "said": said}
        if why := refuses(tree, entry, axes):
            line["refuses"] = why
        print("FACTS " + json.dumps(line), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
