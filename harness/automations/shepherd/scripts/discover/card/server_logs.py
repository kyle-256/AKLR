"""The servers' logs of a run, read out of the directory what is shut in writes to: while it runs, the end of the one
being written; after it, each of them, up to a size. What lies there may have been put there by what is shut in, so no
link is followed at any level, only a plain file of one name is read, and only names a measurement gives."""

import os
import re
import stat

LIVE_BYTES = 64 << 10  # of the log being written, what whoever looks is given
HEAD_BYTES, TAIL_BYTES = 1 << 20, 3 << 20  # of a finished one: how it started and how it ended
MOST_LOGS = 32
REPETITION = re.compile(r"(\d{1,4})-[AB]")
SECRET = re.compile(
    rb"((?:api_key|token|secret|password)[^0-9A-Za-z<\n]{1,6})[A-Za-z0-9._/+-]{8,}", re.IGNORECASE
)
KEYS = re.compile(rb"(?:hf_|sk-)[A-Za-z0-9_-]{10,}")


def masked(data):
    """``data`` with what looks like a key taken out."""
    return KEYS.sub(b"<masked>", SECRET.sub(rb"\1<masked>", data))


def opened(top, parts, directory=False):
    """A descriptor of the plain file (or the directory) ``parts`` below the directory ``top``, or None."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        held = os.open(top, flags | os.O_DIRECTORY)
    except OSError:
        return None
    try:
        for part in parts[:-1]:
            under = os.open(part, flags | os.O_DIRECTORY, dir_fd=held)
            os.close(held)
            held = under
        # O_NONBLOCK: a pipe left under the name does not hold the reader
        found = os.open(parts[-1], flags | (os.O_DIRECTORY if directory else os.O_NONBLOCK), dir_fd=held)
    except OSError:
        return None
    finally:
        os.close(held)
    said = os.fstat(found)
    if directory or (stat.S_ISREG(said.st_mode) and said.st_nlink == 1):
        return found
    os.close(found)
    return None


def span(held, start, size):
    """``size`` bytes from ``start``, or as many as there are."""
    parts = []
    while size > 0 and (part := os.pread(held, size, start)):
        parts.append(part)
        start, size = start + len(part), size - len(part)
    return b"".join(parts)


def ends(work, made, name, head, tail):
    """The first ``head`` and the last ``tail`` bytes of a repetition's server log, masked, or None."""
    held = opened(work, (made, "repetitions", name, "server.log"))
    if held is None:
        return None
    try:
        size = os.fstat(held).st_size
        if size <= head + tail:
            return masked(span(held, 0, size))
        between = f"\n... {size - head - tail} bytes left out ...\n".encode()
        return masked(span(held, 0, head)) + between + masked(span(held, size - tail, tail))
    finally:
        os.close(held)


def repetitions(work, made):
    """The repetitions of the run that writes below ``work``/``made``, in the order they were begun."""
    held = opened(work, (made, "repetitions"), directory=True)
    if held is None:
        return []
    try:
        names = [name for name in os.listdir(held) if REPETITION.fullmatch(name)]
    finally:
        os.close(held)
    return sorted(names, key=lambda name: int(name.split("-")[0]))[:MOST_LOGS]


def follow(work, made, target):
    """The end of the log of the last repetition begun, put at ``target``, which whoever looks may read at any time."""
    if not (names := repetitions(work, made)):
        return
    if (said := ends(work, made, names[-1], 0, LIVE_BYTES)) is not None:
        part = target.with_name(f".{target.name}.part")
        part.write_bytes(said)
        part.replace(target)


def keep(work, made, into, step):
    """Each repetition's server log below ``work``/``made`` as ``into``/<step>-<repetition>.log."""
    for name in repetitions(work, made):
        if (said := ends(work, made, name, HEAD_BYTES, TAIL_BYTES)) is not None:
            into.mkdir(parents=True, exist_ok=True)
            (into / f"{step}-{name}.log").write_bytes(said)
