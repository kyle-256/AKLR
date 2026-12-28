# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""How the inputs of a call go to the process that runs a candidate's kernel and how its outputs come back: a directory
a call, with call.json and the raw bytes of each tensor.

Nothing is unpickled. What comes back is read as a stranger's: exactly the tensors asked for, of the shapes asked for,
of a known dtype, each from a plain file of exactly its size, with no link followed."""

import contextlib
import ctypes
import json
import math
import os
import stat
import traceback
from pathlib import Path

MANIFEST = "call.json"
# the most a manifest or an error file may hold
TEXT_LIMIT = 1 << 20
DTYPES = (
    "bfloat16",
    "bool",
    "float16",
    "float32",
    "float64",
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
    "int16",
    "int32",
    "int64",
    "int8",
    "uint16",
    "uint32",
    "uint64",
    "uint8",
)


def raised_at(error):
    """Where an error was raised, by file name: of a kernel's own assert that line is often all there is to read."""
    frames = traceback.extract_tb(error.__traceback__)
    if not frames:
        return ""
    return f" at {Path(frames[-1].filename).name}:{frames[-1].lineno} ({(frames[-1].line or '')[:200]})"


def shortened(text, most=600):
    """``text`` with its middle left out where it is longer than ``most``: a compiler's error opens with the source and
    says at its end what is wrong."""
    if len(text) <= most:
        return text
    head = most // 3
    return f"{text[:head]} [...] {text[head - most :]}"


def store(directory, values):
    """Write ``values``, {name: a tensor or a JSON value}, into ``directory``, which is made."""
    import torch

    directory = Path(directory)
    directory.mkdir()
    tensors, scalars = {}, {}
    for index, (name, value) in enumerate(values.items()):
        if not torch.is_tensor(value):
            scalars[name] = value
            continue
        held = value.detach().cpu().contiguous()
        dtype = str(held.dtype).removeprefix("torch.")
        if dtype not in DTYPES:
            raise ValueError(f"{name}: a tensor of {dtype} is not handed over")
        data = b""
        if held.numel():
            data = (ctypes.c_char * (held.numel() * held.element_size())).from_address(held.data_ptr())
        file = f"{index}.bin"
        with open(directory / file, "xb") as handle:
            handle.write(data)
        tensors[name] = {"dtype": dtype, "shape": list(held.shape), "file": file}
    (directory / MANIFEST).write_text(json.dumps({"tensors": tensors, "scalars": scalars}))


@contextlib.contextmanager
def opened(directory):
    """A descriptor of ``directory``, which is itself no link."""
    held = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield held
    finally:
        os.close(held)


def read(directory, name, limit, size=None):
    """The bytes of the plain file ``name`` of the open ``directory``: at most ``limit``, or exactly ``size``."""
    held = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(held, "rb") as handle:
        found = os.fstat(handle.fileno())
        if not stat.S_ISREG(found.st_mode):
            raise ValueError(f"{name} is no plain file")
        if found.st_size > limit or (size is not None and found.st_size != size):
            raise ValueError(f"{name} holds {found.st_size} bytes, not {size if size is not None else limit}")
        return handle.read(found.st_size)


def load(directory, device, shapes=None):
    """{name: value} of what ``directory`` holds, tensors on ``device``. With ``shapes``, {name: shape}, the directory is
    a stranger's: it has to hold exactly these tensors, of those shapes, and no other value."""
    import torch

    with opened(directory) as held:
        said = json.loads(read(held, MANIFEST, TEXT_LIMIT))
        tensors, scalars = (said.get(k) if isinstance(said, dict) else None for k in ("tensors", "scalars"))
        if not isinstance(tensors, dict) or not isinstance(scalars, dict):
            raise ValueError(f"{MANIFEST} is not the list of a call's values")
        if shapes is not None and (set(tensors) != set(shapes) or scalars):
            raise ValueError(f"the values are {sorted(tensors) + sorted(scalars)}, not {sorted(shapes)}")
        values = dict(scalars)
        for name, tensor in tensors.items():
            dtype, shape, file = (
                tensor.get(k) if isinstance(tensor, dict) else None for k in ("dtype", "shape", "file")
            )
            if dtype not in DTYPES:
                raise ValueError(f"{name}: no dtype of those handed over")
            if not isinstance(shape, list) or not all(type(n) is int and n >= 0 for n in shape):
                raise ValueError(f"{name}: no shape")
            if shapes is not None and shape != list(shapes[name]):
                raise ValueError(f"{name}: of shape {shape}, not {list(shapes[name])}")
            if not isinstance(file, str) or file != os.path.basename(file) or file in ("", ".", ".."):
                raise ValueError(f"{name}: not a file of this directory")
            kind = getattr(torch, dtype)
            size = math.prod(shape) * torch.empty(0, dtype=kind).element_size()
            data = read(held, file, size, size)
            flat = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(kind) if size else None
            values[name] = (flat.reshape(shape) if size else torch.empty(shape, dtype=kind)).to(device)
        return values
