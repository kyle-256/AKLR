"""The small constants of the sampled compiled kernels, read from the AITER source they were built from.

The source is a repository and a commit that whoever runs the checker names; nothing of it is run or checked out. It is
read only where the commit holds, byte for byte, every Python file of AITER that came with the sample. Of each sampled
kernel found there, the body of its own function is read and nothing that the body calls: float literals below 1e-3,
FLT_MIN, FLT_EPSILON, numeric_limits' min and epsilon, and the names that the sources define as such a float. One in a
branch, a conditional statement or a ?: is one the kernel may use, except where an ``if constexpr`` on a bool parameter
of the template decides it: the sampled symbol says which argument the kernel was built with.
"""

import hashlib
import re

import constants

NUMBER = r"(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
LITERAL = re.compile(rf"(?<![\w.])({NUMBER})[fF]?(?![\w.])")
LIMITS = re.compile(r"\b(FLT_MIN|FLT_EPSILON|numeric_limits<[^<>]*>::(?:min|epsilon)\(\))")
DEFINED = re.compile(
    rf"(?:\bconstexpr\s+(?:float|double)\s+(\w+)\s*=|^\s*#\s*define\s+(\w+)\s)\s*\(?\s*({NUMBER})[fF]?\s*\)?\s*(?:;|$)"
)
NOT_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
BRANCH = re.compile(r"\b(?:if|else|switch|case|default|catch)\b")
# the kernels of ROCm's libraries that come as code objects with no source: Tensile's, the runtime's, RCCL's
GENERATED = ("Cijk_", "__amd_", "ncclDevKernel")


def why_unread(symbol, git=None, commit=None):
    """Why the body of a sampled kernel was not read. Only a kernel that is shown to have no source is "binary only":
    one of a generated library, or one that a code object under hsa/ of the sampled commit holds. ``git`` answers from
    a repository in which ``commit`` is the sampled AITER; without it nothing was looked in."""
    if symbol.startswith(GENERATED):
        return "binary only"
    if git is None:
        return "sources not given"
    if re.fullmatch(r"\w+", symbol) and git("grep", "-l", "-F", "-e", symbol, commit, "--", "hsa/*.co"):
        return "binary only"
    return "source not read"


def bare(text):
    """The text with comments and strings blanked, lines kept."""
    return NOT_CODE.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)


def function_of(symbol):
    """The name of the function that a kernel's symbol is of, or None."""
    if symbol.startswith("_Z"):
        nested, name = symbol.startswith("_ZN"), None
        rest = symbol[3 if nested else 2 :]
        while length := re.match(r"\d+", rest):
            end = length.end() + int(length.group())
            name, rest = rest[length.end() : end], rest[end:]
            if not nested:
                break
        return name
    plain, depth = [], 0
    for letter in symbol:
        depth += letter in "<("
        if not depth:
            plain.append(letter)
        depth -= letter in ">)"
    words = "".join(plain).split()
    return words[-1].rpartition("::")[2] if words else None


def closing(text, at, opened, closed):
    """The place of what closes the bracket at ``at``, or None."""
    depth = 0
    for place in range(at, len(text)):
        depth += (text[place] == opened) - (text[place] == closed)
        if not depth:
            return place
    return None


def bodies(text, name):
    """(start, end) of the braces of every definition of ``name`` in the text."""
    for found in re.finditer(rf"\b{re.escape(name)}\b", text):
        at = found.end()
        if text[at:].lstrip().startswith("<"):
            end = closing(text, text.index("<", at), "<", ">")
            at = len(text) if end is None else end + 1
        if not text[at:].lstrip().startswith("("):
            continue
        end = closing(text, text.index("(", at), "(", ")")
        if end is None:
            continue
        at = end + 1
        # what may stand between the parameters and the body
        while more := re.match(r"\s*(const|noexcept|override|final|__attribute__)\b", text[at:]):
            at += more.end()
            if text[at:].lstrip().startswith("("):
                at = closing(text, text.index("(", at), "(", ")") + 1
        if text[at:].lstrip().startswith("{"):
            start = text.index("{", at)
            if (end := closing(text, start, "{", "}")) is not None:
                yield start, end


def split_top(text):
    """``text`` cut at the commas that stand in no bracket."""
    parts, depth = [""], 0
    for letter in text:
        depth += (letter in "<([") - (letter in ">)]")
        if letter == "," and not depth:
            parts.append("")
        else:
            parts[-1] += letter
    return [part.strip() for part in parts]


def arguments_of(symbol, name):
    """The template arguments that a demangled symbol gives ``name``, or None where it shows none."""
    if not (found := re.search(rf"\b{re.escape(name)}<", symbol)):
        return None
    end = closing(symbol, found.end() - 1, "<", ">")
    return None if end is None else split_top(symbol[found.end() : end])


def known_of(symbols, name, text, start):
    """{parameter: bool} of the bool template parameters of the definition whose body opens at ``start`` that every
    sampled symbol of ``name`` gives the same argument."""
    head = re.split(r"[;{}]", text[:start])[-1]
    if not (found := re.search(r"\btemplate\s*<", head)):
        return {}
    end = closing(head, found.end() - 1, "<", ">")
    given = [arguments_of(symbol, name) for symbol in symbols]
    if end is None or any(arguments is None for arguments in given):
        return {}
    known = {}
    for place, parameter in enumerate(split_top(head[found.end() : end])):
        if declared := re.match(r"bool\s+(\w+)", parameter):
            said = {arguments[place] if place < len(arguments) else None for arguments in given}
            if said in ({"true"}, {"false"}):
                known[declared[1]] = said == {"true"}
    return known


def decided(text, start, end, known):
    """(braces that are built, braces that are not) of the ``if constexpr`` statements between ``start`` and ``end``
    whose condition is a parameter of ``known`` or its negation."""
    built, left = [], []
    for found in re.finditer(r"\bif\s+constexpr\s*\(\s*(!?)\s*(\w+)\s*\)\s*(?=\{)", text[start:end]):
        if found[2] not in known:
            continue
        holds = known[found[2]] != bool(found[1])
        then = (start + found.end(), closing(text, start + found.end(), "{", "}"))
        (built if holds else left).append(then)
        if then[1] is not None and (other := re.match(r"\s*else\s*(?=\{)", text[then[1] + 1 : end])):
            at = then[1] + 1 + other.end()
            (left if holds else built).append((at, closing(text, at, "{", "}")))
    return built, left


def branches(text, start, end):
    """The (start, end) of the braces inside a body that a branch opens."""
    for place in range(start + 1, end):
        if text[place] == "{":
            head = re.split(r"[;{}]", text[max(start, place - 400) : place])[-1]
            if BRANCH.search(head) and (close := closing(text, place, "{", "}")) is not None:
                yield place, close


def purpose_of(text, start, end, at, name):
    """What the constant at ``at``, in the body between ``start`` and ``end``, is for."""
    if said := constants.hint(name):
        return said
    before = re.split(r"[;{}]", text[start:at])[-1]
    if re.search(r"\b(?:std::)?(?:max|fmaxf?|clamp)\s*\([^;]*$", before):
        return "floor"
    if re.search(r"\+\s*$", before):
        return "epsilon"
    if re.search(r"(?:[<>]=?|==|!=)\s*$", before):
        return "threshold"
    if held := re.search(r"(\w+)\s*=\s*(?:\w+::)*$", before):
        variable = held.group(1)
        if re.search(rf"\b(?:std::)?(?:max|fmaxf?)\s*\([^;]*\b{variable}\b", text[start:end]):
            return "floor"
        return constants.hint(variable) or constants.ANY
    return constants.ANY


def in_body(text, start, end, defined):
    """[(value, place, name or None)] of the constants between ``start`` and ``end``."""
    body, found = text[start:end], []
    for number in LITERAL.finditer(body):
        if 0 < abs(float(number.group(1))) < constants.SMALL:
            found.append((repr(float(number.group(1))), start + number.start(), None))
    for limit in LIMITS.finditer(body):
        kind = "eps" if re.search(r"EPSILON|epsilon", limit.group()) else "tiny"
        found.append((f"finfo.{kind}", start + limit.start(), None))
    for name, values in defined.items():
        for used in re.finditer(rf"\b{name}\b", body):
            found += [(value, start + used.start(), name) for value in values]
    return found


def read(kernels, held, git, commit):
    """(occurrences, what was read) of the sampled ``kernels``. ``held`` is the directory of the AITER that came with the
    sample, and ``git(*arguments)`` answers from the repository's objects, or None."""
    listing = git("ls-tree", "-r", "-z", "--full-tree", commit, "--", "aiter", "csrc")
    if not listing:
        return [], {"why": f"commit {commit} of the given AITER repository cannot be read"}
    blobs = {}
    for entry in filter(None, listing.split(b"\0")):
        described, _, path = entry.partition(b"\t")
        blobs[path.decode(errors="surrogateescape")] = described.split()[2].decode()
    sampled = sorted(held.rglob("*.py")) if held else []
    sampled = [path for path in sampled if path.name != "_version.py" and path.is_file()]
    if not sampled:
        return [], {"why": "no AITER source came with the sample to compare the commit with"}
    for path in sampled:
        data, name = path.read_bytes(), path.relative_to(held).as_posix()
        if blobs.get(name) != hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest():
            return [], {"why": f"the sampled AITER is not commit {commit}: {name} differs"}
    defined, texts = {}, {}
    said = git("grep", "-h", "-E", r"constexpr +(float|double) |^ *# *define ", commit, "--", "csrc")
    for line in (said or b"").decode(errors="replace").splitlines():
        if (found := DEFINED.search(line.split("//")[0])) and 0 < abs(
            float(found.group(3))
        ) < constants.SMALL:
            defined.setdefault(found.group(1) or found.group(2), set()).add(repr(float(found.group(3))))

    def text_of(path):
        if path not in texts:
            texts[path] = bare((git("cat-file", "blob", blobs[path]) or b"").decode(errors="replace"))
        return texts[path]

    occurrences, read_, not_found = [], {}, []
    symbols = {}
    for kernel in kernels:
        symbols.setdefault(function_of(kernel) or kernel, []).append(kernel)
    for name in sorted(symbols):
        listed = (
            git("grep", "-l", "-w", "-F", "-e", name, commit, "--", "csrc")
            if re.fullmatch(r"\w+", name)
            else None
        )
        for entry in (listed or b"").decode(errors="replace").splitlines():
            path = entry.partition(":")[2]
            text = text_of(path)
            for start, end in bodies(text, name):
                read_.setdefault(name, []).append(f"{path}:{text.count(chr(10), 0, start) + 1}")
                built, left = decided(text, start, end, known_of(symbols[name], name, text, start))
                open_ = [block for block in branches(text, start, end) if block not in built]
                for value, at, label in in_body(text, start, end, defined):
                    statement = re.split(r"[;{}]", text[start:at])[-1] + text[at:end].split(";")[0]
                    unsure = (
                        any(a < at < b for a, b in open_)
                        or re.match(r"\s*(?:if|else)\b", statement)
                        or "?" in statement
                        or len(defined.get(label, ())) > 1
                    )
                    gone = any(a < at < b for a, b in left)
                    occurrences.append(
                        {
                            "value": value,
                            "where": f"{path}:{text.count(chr(10), 0, at) + 1}",
                            "purpose": purpose_of(text, start, end, at, label),
                            "use": constants.UNUSED
                            if gone
                            else constants.MAYBE
                            if unsure
                            else constants.USED,
                            "why": "the template arguments of the sampled kernel leave it out"
                            if gone
                            else None,
                        }
                    )
        if name not in read_:
            not_found.append(name)
    return occurrences, {"commit": commit, "read": read_, "not_found": not_found}
