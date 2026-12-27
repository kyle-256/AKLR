"""A layout variant's mark that is the tensor's own property (ndim) is compared, never written."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("aklr_contract_binder", HERE.parent / "aklr_bind.py")
binder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(binder)


class Tensor:
    """As a torch tensor's, ``ndim`` is its own property and cannot be written."""

    def __init__(self, *shape):
        self.shape = shape

    @property
    def ndim(self):
        return len(self.shape)


def marked_key(call, marks):
    held = SimpleNamespace(key_of=lambda call: "key")
    return binder.Contract.marked_key(held, call, marks)


def a_rank_the_tensor_has_is_taken_and_another_is_not(tensor):
    call = {name: tensor(2, 3, 4) for name in ("w1", "w1_scale")}
    marks = {"w1.is_shuffled": True, "w1_scale.ndim": 3}
    assert marked_key(call, marks) == "key"
    assert marked_key(call, marks | {"w1_scale.ndim": 2}) is None
    assert not hasattr(call["w1"], "is_shuffled") and call["w1_scale"].ndim == 3


def a_mark_on_a_tensor_the_call_has_not_takes_nothing(tensor):
    assert marked_key({"w1": tensor(2)}, {"w1_scale.ndim": 1}) is None


def test_a_rank_the_tensor_has_is_taken_and_another_is_not():
    a_rank_the_tensor_has_is_taken_and_another_is_not(Tensor)


def test_a_mark_on_a_tensor_the_call_has_not_takes_nothing():
    a_mark_on_a_tensor_the_call_has_not_takes_nothing(Tensor)


def test_both_hold_of_torch_tensors():
    # in a process of its own: importing torch starts threads, and other tests of the pytest process fork
    program = """import sys
sys.path.insert(0, sys.argv[1])
import torch
import test_marked_key as held


def tensor(*shape):
    return torch.empty(*shape, device="meta")


held.a_rank_the_tensor_has_is_taken_and_another_is_not(tensor)
held.a_mark_on_a_tensor_the_call_has_not_takes_nothing(tensor)
"""
    done = subprocess.run(
        [sys.executable, "-B", "-c", program, str(HERE)],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
