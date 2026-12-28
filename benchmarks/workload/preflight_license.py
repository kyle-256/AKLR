# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""May a snapshot's weights be used: under a license that needs no acceptance, or because the owner of the machine has
accepted these terms. The one place that decides it; preflight_weights.py asks here and says the answer.

A license needs no acceptance only where every name the model card gives is one of ``STANDARD`` and every license file
of the snapshot is, apart from its title and copyright notices, the standard text of one of them. A gated card, another
file of terms, another name, or a text that differs by a word needs an acceptance, which is of one snapshot and its
terms: ``{"repo", "revision": the snapshot, "license_sha256": digest of its files of terms, or null where it has
none}``. A directory has no commit: its ``revision`` is a digest of its files' names, sizes and times (``snapshot_of``).
A repository's name alone accepts nothing. What is not recognized here needs an acceptance."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

# the licenses taken without an acceptance: the SHA-256 of each standard text as normalized() leaves it
STANDARD: dict[str, tuple[str, ...]] = {
    "apache-2.0": (  # with its appendix, and without
        "404d04440dd29631b8b306239115dbaba5879becacacb4aa157c92d74b727811",
        "2915f2a6c8ec9d9680993e764739d226a3175d0c399acc1ceabc07fb75d84005",
    ),
    "bsd-2-clause": ("11cf92b65eda2f9cd73e18d3066283da5c37dd1f10edf0e3ac9889ac7634fe65",),
    "bsd-3-clause": ("f7737e83d7d22d6fcf82026dec12bd6d8a182362b207e402117edff1f58bcad4",),
    "mit": ("56959050891f7b737ac4e803051170c7197f02df73d80bd9a78d968e305bf558",),
}
# a file or folder states terms where its name holds one of these words, whatever follows them
TERMS_NAME = re.compile(r"licen[cs]e|agreement|eula|terms|polic|copying|acceptable[._ -]?use", re.IGNORECASE)
# the files of terms that may be a standard license text
LICENSE_FILE = re.compile(r"licen[cs]e([._ -].*)?", re.IGNORECASE)
# a file of weights past TERMS_BYTES states no terms, whatever it is called
WEIGHTS = (
    ".bin",
    ".ckpt",
    ".gguf",
    ".ggml",
    ".h5",
    ".msgpack",
    ".npy",
    ".npz",
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
)
TERMS_BYTES = 1 << 20  # a file of terms past this is not read
TERMS_FILES = 200  # nor is a folder of more files than this
TITLE = re.compile(
    r"(the )?mit license( \(mit\))?|apache license|version 2\.0, january 2004|https?://www\.apache\.org/licenses/?"
    r'|(the )?bsd [23]-clause( "(simplified|new" or "revised)")? license'
)
# a copyright notice: a year and who holds it, with nothing said after that
# a word of a holder's name: a full stop inside it ("Amazon.com") ends no sentence
NAME_WORD = r"(\[[\w&'()-]+\]|[\w&'()-]+(\.[\w-]+)*)"
COPYRIGHT = re.compile(
    r"copyright( \(c\))?( ©)? (\[?\d{4}\]?|\[yyyy\])( ?[-–,] ?(\d{4}|present))*,? "
    rf"(?P<holder>\[name of copyright owner\]|{NAME_WORD}([ ,]+{NAME_WORD}){{0,7}})"
    r"(,? (inc|ltd|co|corp|llc|l\.l\.c|s\.a|gmbh|plc)\.?)?( (and|or) its affiliates)?\.?( all rights reserved)?\.?"
)
# words a holder's name does not hold and a condition does
CONDITION = re.compile(
    r"\b(above|academic|agree\w*|approv\w*|ask|below|commercial\w*|consent|except\w*|exempt\w*|fee|forbid\w*|if|"
    r"licen[cs]\w*|may|military|must|no|non\w*|not|only|permi\w*|prohibit\w*|requir\w*|research|restrict\w*|"
    r"shall|terms?|unless|use[sd]?|using|without)\b"
)
# the Apache appendix leaves a place for a notice after these words
APPENDIX = "identification within third-party archives."
MARKER = re.compile(r"^(\d+\.|[*•-])[ \t]+")
ACCEPT = "to accept these terms once they are read, put into accepted_licenses"
# what an acceptance record has to say beside the repository, and the form of each
RECORD = {"revision": re.compile(r"[0-9a-f]{40}"), "license_sha256": re.compile(r"[0-9a-f]{64}")}


def files_below(folder: Path) -> list[Path]:
    """Every file in a folder of terms; ValueError where it cannot be read whole."""
    found = []
    for root, directories, names in os.walk(folder, onerror=unreadable):
        if any(os.path.islink(os.path.join(root, d)) for d in directories):
            raise ValueError(f"{folder.name} holds a link to a folder and is not read")
        found += [Path(root, name) for name in names]
        if len(found) > TERMS_FILES:
            raise ValueError(f"{folder.name} holds too many files to be read as terms")
    return found


def unreadable(error: OSError):
    raise error


def terms_files(snapshot: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """(the license files, the other files of terms) of a snapshot, ``{name: path}``: the files at its top that are
    named as terms, and every file of a folder so named."""
    licenses, others = {}, {}
    for entry in sorted(snapshot.iterdir()):
        if not TERMS_NAME.search(entry.name):
            continue
        if entry.is_dir():
            others |= {p.relative_to(snapshot).as_posix(): p for p in sorted(files_below(entry))}
        elif entry.suffix.lower() not in WEIGHTS or entry.stat().st_size <= TERMS_BYTES:
            (licenses if LICENSE_FILE.fullmatch(entry.name) else others)[entry.name] = entry
    return licenses, others


def snapshot_of(directory: Path) -> str:
    """What stands for the commit of a directory, which has none: a digest of the name, size and time of each of its
    files. Weights written over in place change it; reading them all would not be done before every run."""
    lines, seen = [], set()
    for root, directories, names in os.walk(directory, onerror=unreadable, followlinks=True):
        real = os.path.realpath(root)
        if real in seen:
            directories.clear()
            continue
        seen.add(real)
        directories[:] = sorted(d for d in directories if not d.startswith("."))
        for name in sorted(n for n in names if not n.startswith(".")):
            path = os.path.join(root, name)
            held = os.stat(path)
            lines.append(f"{os.path.relpath(path, directory)} {held.st_size} {held.st_mtime_ns}\n")
    return hashlib.sha1("".join(sorted(lines)).encode()).hexdigest()


def read(path: Path) -> bytes:
    if path.stat().st_size > TERMS_BYTES:
        raise ValueError(f"{path.name} is too large to be read as terms")
    return path.read_bytes()


def digest(contents: dict[str, bytes]) -> str | None:
    """The digest an acceptance names, of ``{file name: its bytes}``: of one file, that file's own SHA-256; of several,
    that of a line ``name SHA-256`` for each, by name; None of none."""
    if not contents:
        return None
    if len(contents) == 1:
        return hashlib.sha256(next(iter(contents.values()))).hexdigest()
    lines = "".join(f"{name} {hashlib.sha256(contents[name]).hexdigest()}\n" for name in sorted(contents))
    return hashlib.sha256(lines.encode()).hexdigest()


def normalized(text: str) -> str:
    """A license's words: without its title, its copyright notices where a notice belongs (above the text, or in the
    place the Apache appendix leaves for one), list markers, line breaks, case and curly quotes."""
    text = text.lstrip("\ufeff").lower()
    text = text.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"}))
    words: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        bare = " ".join(line.strip("#*= \t").split())
        if TITLE.fullmatch(bare) or bare == "all rights reserved.":
            continue
        if (notice := COPYRIGHT.fullmatch(bare)) and not CONDITION.search(notice["holder"]):
            if not words or " ".join(words[-4:]) == APPENDIX:
                continue
        words += MARKER.sub("", line).split()
    return " ".join(words)


def is_standard(content: bytes, names: list[str]) -> bool:
    """Whether a license file holds the standard text of one of ``names``."""
    held = hashlib.sha256(normalized(content.decode("utf-8", errors="replace")).encode()).hexdigest()
    return any(held in STANDARD.get(name, ()) for name in names)


def unaccepted(records: list[dict], revision: str, terms: str | None) -> str:
    """Why the request's records for one repository do not accept its snapshot ``revision`` with these ``terms``; empty
    where they do. What a record says is not repeated."""
    if len(records) > 1:
        return f"accepted_licenses has {len(records)} records for this repository: keep one"
    record = records[0]
    # null is what a record says of a snapshot with no license file, never of the revision
    unusable = [
        name
        for name, form in RECORD.items()
        if name not in record or not (record[name] is None or form.fullmatch(str(record[name])))
    ]
    if record.get("revision") is None:
        unusable = list(dict.fromkeys(["revision", *unusable]))
    if unusable:
        return f"its record in accepted_licenses has no usable {' and no usable '.join(unusable)}"
    changed = []
    if record["revision"] != revision:
        changed.append("the snapshot is not the accepted one")
    if record["license_sha256"] != terms:
        changed.append("the license files are not the accepted ones")
    return f"what was accepted has changed: {' and '.join(changed)}" if changed else ""


def unlisted(card: dict, licenses: dict, others: dict, contents: dict[str, bytes]) -> str:
    """Why these terms need an acceptance; empty where they need none. ``card``: {"gated": [keys], "stated": every name
    the model card gives, lowercase}."""
    if card["gated"]:
        return f"its model card gates access ({', '.join(card['gated'])})"
    stated = card["stated"]
    if not stated or not all(name in STANDARD for name in stated):
        says = f"its card says {', '.join(name[:60] for name in stated)}" if stated else "its card names none"
        return (
            f"the license is not verified: {says}, and only {', '.join(sorted(STANDARD))} need no acceptance"
        )
    if others:
        return f"the license is not verified: there are other terms ({', '.join(list(others)[:5])})"
    if odd := [name for name in licenses if not is_standard(contents[name], stated)]:
        return (
            f"the license is not verified: {', '.join(odd)} is not the standard text of {', '.join(stated)}"
        )
    return ""


def admit(
    snapshot: Path, card: dict, repo: str, revision: str | None, accepted: list
) -> tuple[str | None, str, str | None]:
    """(what admits the weights of ``snapshot``, or None; why nothing does; the digest of their terms). ``revision``: the
    snapshot's commit, None for a directory the request names (``snapshot_of`` stands for it); ``accepted``: the request's accepted_licenses. A record
    for the repository decides alone, so that what was accepted and has changed stops the run. What admits them is
    printed before ", license " and the card's names: it may not hold those words itself."""
    try:
        licenses, others = terms_files(snapshot)
        contents = {name: read(path) for name, path in (licenses | others).items()}
        held = revision or snapshot_of(snapshot)
    except OSError as error:  # its words name the file's whole path
        return None, f"a file of it or of its terms cannot be read ({type(error).__name__})", None
    except ValueError as error:
        return None, str(error), None
    terms = digest(contents)
    records = [item for item in accepted if isinstance(item, dict) and item.get("repo") == repo]
    if records:
        if not (why := unaccepted(records, held, terms)):
            return "accepted by the request", "", terms
    elif not (why := unlisted(card, licenses, others, contents)):
        return (
            "standard license text" if licenses else "model card alone (no license text checked)",
            "",
            terms,
        )
    elif repo in accepted:
        why += "; its name alone in accepted_licenses no longer accepts it"
    else:
        why += "; the request does not accept it"
    shown = repo if revision else "<the directory, as the request names it>"
    record = {"repo": shown, "revision": held, "license_sha256": terms}
    return None, f"{why}; {ACCEPT}: {json.dumps(record)}", terms
