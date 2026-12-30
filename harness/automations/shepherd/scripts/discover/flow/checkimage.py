"""Which unpacked image the checks without a card run in, for one workload.

The checks of ⑥ and ⑦ run in a copy of the serving image on this machine. The runner's "check" "image" names one such
directory (rootfs/, config.json, manifest.json), or a directory that holds several. The one used is chosen by what the
sample says and never by its name:

- its manifest.json is the manifest of the image the workload is served on, so its sha256 is the digest in that
  image's name, and
- the AITER installed in it is the one the workload is served on.

Where none is, the run stops at ① and says what is missing and how to prepare it."""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse

from discover import registry
from discover.flow.interface import Stop

# where the interpreters of the serving images keep what is installed
SITES = ("opt/*/lib/python3*/*-packages", "usr/lib/python3*/*-packages", "usr/local/lib/python3*/*-packages")
HEX = re.compile(r"[0-9a-f]{40}")
LINKS = 40
LOOKING = "looking for the image the checks without a card run in"
# the device nodes an image needs below rootfs/dev, as (major, minor): an export of an image holds none
NODES = {"null": (1, 3), "zero": (1, 5), "random": (1, 8), "urandom": (1, 9)}
# crane unpacks an image and is not downloaded by any program here: what to fetch, held to the release's own sum
CRANE_VERSION, CRANE_FILE = "v0.22.1", "go-containerregistry_Linux_x86_64.tar.gz"
CRANE_SHA256 = "0ab7a1d6932a213aed964ce97666c3077fe691c8606413674a8b3e0b9ec4cda0"
CRANE_WANTED = (
    f"crane is not on PATH: take it from go-containerregistry {CRANE_VERSION}, "
    f"https://github.com/google/go-containerregistry/releases/download/{CRANE_VERSION}/{CRANE_FILE} "
    f"(sha256 {CRANE_SHA256}), and put the crane it holds in a directory of PATH, such as /usr/local/bin. "
    "Nothing is downloaded for you."
)


def directories(place):
    """The unpacked images at ``place``: itself where it is one, else those it holds."""
    place = Path(place)
    if (place / "rootfs").is_dir():
        return [place]
    return sorted(path for path in place.iterdir() if (path / "rootfs").is_dir()) if place.is_dir() else []


def inside(rootfs, path):
    """``path`` of the image as a file or directory on this machine, its links followed as the image's own would be,
    which never leaves ``rootfs``; None where there is none."""
    at, parts, links = Path(rootfs), [part for part in Path(path).parts if part != "/"], 0
    while parts:
        part = parts.pop(0)
        if part == "..":
            at = at if at == Path(rootfs) else at.parent
            continue
        if (at / part).is_symlink():
            links += 1
            if links > LINKS:
                return None
            target = os.readlink(at / part)
            at = Path(rootfs) if target.startswith("/") else at
            parts = [p for p in Path(target).parts if p != "/"] + parts
            continue
        at = at / part
    return at if at.exists() else None


def text_of(rootfs, path):
    found = inside(rootfs, path)
    return found.read_text() if found and found.is_file() else None


def head_of(rootfs, checkout):
    """The commit a git checkout of the image is at, read from its files: git is not run in a tree of the image's."""
    head = (text_of(rootfs, f"{checkout}/.git/HEAD") or "").strip()
    if not head.startswith("ref: "):
        return head if HEX.fullmatch(head) else None
    ref = head.removeprefix("ref: ")
    if said := text_of(rootfs, f"{checkout}/.git/{ref}"):
        return said.strip() if HEX.fullmatch(said.strip()) else None
    for line in (text_of(rootfs, f"{checkout}/.git/packed-refs") or "").splitlines():
        commit, _, name = line.partition(" ")
        if name == ref and HEX.fullmatch(commit):
            return commit
    return None


def commit_of_record(rootfs, record):
    """The commit of AITER that one installed record of it says, or None where it says none."""
    try:
        said = json.loads(text_of(rootfs, f"{record}/direct_url.json") or "{}")
        if "vcs_info" in said:
            return said["vcs_info"]["commit_id"]
        if said.get("dir_info", {}).get("editable"):
            if commit := head_of(rootfs, unquote(urlparse(said["url"]).path)):
                return commit
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    named = re.search(r"\+g([0-9a-f]{7,40})", Path(record).name)
    return named and named[1]


def installed_aiter(directory):
    """The commit of the AITER installed in the unpacked image ``directory``, or None where it cannot be told."""
    rootfs = Path(directory, "rootfs")
    records = [path for site in SITES for path in rootfs.glob(f"{site}/amd_aiter-*.dist-info")]
    found = {commit_of_record(rootfs, f"/{path.relative_to(rootfs)}") for path in records}
    return found.pop() if len(found) == 1 else None


def config_commit(directory):
    """The AITER_COMMIT of the image's environment, which the check reads to tell which AITER the image holds."""
    said = json.loads(Path(directory, "config.json").read_text())
    return dict(one.split("=", 1) for one in said["config"]["Env"] or []).get("AITER_COMMIT")


def as_unpacked(directory):
    """Whether config.json is still the one the manifest names: false of an image something was put into."""
    try:
        manifest = json.loads(Path(directory, "manifest.json").read_text())
        said = hashlib.sha256(Path(directory, "config.json").read_bytes()).hexdigest()
        return manifest["config"]["digest"] == f"sha256:{said}"
    except (OSError, ValueError, KeyError, TypeError):
        return False


def aklr_copy(directory):
    """Where the unpacked image holds AKLR of its own, as the image names the place, or None. A check is of the tree
    under test: another AKLR beside it could be what is imported, or what an agent reads."""
    rootfs = Path(directory, "rootfs")

    def failed(error):
        raise error  # a directory that cannot be listed is not one that holds nothing

    for here, inner, _ in os.walk(rootfs, onerror=failed):
        if os.path.basename(here) == "aklr" and {"core", "plugins"} <= set(inner):
            return f"/{os.path.relpath(here, rootfs)}"
        if record := next((n for n in inner if n.startswith("aklr-") and n.endswith("-info")), None):
            return f"/{os.path.relpath(os.path.join(here, record), rootfs)}"
    return None


def node_status(path):
    """What stands at a device node's path, a link not followed. A test answers for it: only root can make a node."""
    return os.lstat(path)


def shut_nodes(directory):
    """What of the unpacked image's device nodes is not what a check needs, a few words each. Each has to be the
    character device of its name, open to nobody, whom the check runs as. Anything else in its place is refused: what
    one check wrote into an ordinary file would be there for the next one to read."""
    if Path(directory, "rootfs", "dev").is_symlink():
        return ["/dev is a link"]
    shut = []
    for name, numbers in NODES.items():
        try:
            found = node_status(Path(directory, "rootfs", "dev", name))
        except OSError:
            shut.append(f"there is no /dev/{name}")
            continue
        if stat.S_ISLNK(found.st_mode):
            shut.append(f"/dev/{name} is a link")
        elif stat.S_ISREG(found.st_mode):
            shut.append(f"/dev/{name} is an ordinary file")
        elif not stat.S_ISCHR(found.st_mode):
            shut.append(f"/dev/{name} is no character device")
        elif (at := (os.major(found.st_rdev), os.minor(found.st_rdev))) != numbers:
            shut.append(f"/dev/{name} is the device {at[0]}:{at[1]}, not {numbers[0]}:{numbers[1]}")
        elif found.st_mode & 0o006 != 0o006:
            shut.append(f"/dev/{name} is {stat.filemode(found.st_mode)}")
    return shut


def unfit(directory, digest, commit):
    """``(why the unpacked image ``directory`` does not serve, "")`` or ``("", the commit of its AITER)``: ``digest``
    of the workload's image, ``commit`` of the AITER it is served on, or None where that is the image's own."""
    try:
        manifest = Path(directory, "manifest.json")
        if not manifest.is_file():
            return "it has no manifest.json, so which image it was unpacked from cannot be told", ""
        said = f"sha256:{hashlib.sha256(manifest.read_bytes()).hexdigest()}"
        if said != digest:
            return f"it was unpacked from {said[:19]}", ""
        if not (installed := installed_aiter(directory)):
            return "which AITER is installed in it cannot be read", ""
        if (named := config_commit(directory)) and not registry.same_commit(named, installed):
            return f"its config.json says AITER {named[:12]} and {installed[:12]} is installed", ""
        if commit and not registry.same_commit(installed, commit):
            return f"it holds AITER {installed[:12]}", ""
        if found := aklr_copy(directory):
            return f"it holds a copy of AKLR at {found}", ""
        if shut := shut_nodes(directory):
            return f"its devices are not what the checks, run as nobody, need: {', '.join(shut)}", ""
    except (OSError, ValueError, KeyError, TypeError) as error:
        return f"it cannot be read: {type(error).__name__}", ""
    return "", installed


def how_to_prepare(image, commit):
    other = f" --aiter-commit {commit} --aiter-repo REPO --ck-repo REPO --flydsl-wheel FILE" if commit else ""
    said = (
        'Prepare one in a new directory below the one the runner\'s "check" "image" names: python3 -I '
        f"discover/patch/prepare_image.py --image {image} --out DIRECTORY/NAME{other} (it needs crane, or --from "
        "an unpacked directory of the image; see discover/patch/README.md)."
    )
    return said if shutil.which("crane") else f"{said} {CRANE_WANTED}"


def choose(place, image, commit=None):
    """``(directory, commit of its AITER)`` of the unpacked image at ``place`` that serves the workload's ``image``
    (name@sha256:…) on AITER ``commit``, None where it is the image's own; or Stop saying what there is."""
    digest = registry.image_digest(image)
    if not digest.startswith("sha256:"):
        raise Stop("check_image_missing", LOOKING, f"the workload's image {image} is not named by its digest")
    fit, passed_over = [], []
    for directory in directories(place):
        why, installed = unfit(directory, digest, commit)
        if why:
            passed_over.append(f"{directory.name}: {why}")
        else:
            fit.append((not as_unpacked(directory), directory.name, directory, installed))
    if fit:
        # the image's own AITER is that of an image nothing was put into
        _, _, directory, installed = min(fit)
        return directory, installed
    needs = f"AITER {commit[:12]}" if commit else "the image's own AITER"
    looked = "; ".join(passed_over) or "there is none"
    said = f"the checks need {image} with {needs} installed. Of the images there: {looked}. "
    raise Stop("check_image_missing", LOOKING, said + how_to_prepare(image, commit))


def closed_to_the_sandbox(directory):
    """The first of ``directory`` and those above it that lets no other user in, or None: the checks run as nobody,
    which has to reach the image's files by their path."""
    for path in (Path(directory).resolve(), *Path(directory).resolve().parents):
        if not path.stat().st_mode & stat.S_IXOTH:
            return path
    return None


def holds(repository, commit):
    """Whether the git repository holds ``commit``, without fetching it where the clone is a partial one."""
    command = [
        "git",
        "-c",
        "safe.directory=*",
        "-C",
        str(repository),
        "cat-file",
        "-e",
        f"{commit}^{{commit}}",
    ]
    env = os.environ | {"GIT_NO_LAZY_FETCH": "1"}
    return subprocess.run(command, capture_output=True, env=env, timeout=60).returncode == 0


def held_to(context):
    """{"image_ref", "aiter"}: what ②, which has the sample, or else ①, held the check's image to; {} where neither
    did, which is a rehearsal or a record made before they said it."""
    for stage in ("baseline", "preflight"):
        if stage in getattr(context, "places", {}) and (record := context.record(stage)[0]):
            if "check_image_ref" in record.get("facts", {}):
                facts = record["facts"]
                return {"image_ref": facts["check_image_ref"], "aiter": facts["check_aiter"]}
    return {}


def image_ref(context):
    """The image of the card's machine, as name@sha256:…: the workload's, or else what the runner's "check" says."""
    return held_to(context).get("image_ref") or (context.runner.get("check") or {}).get("image_ref")


def hold(check, image, commit):
    """The facts a stage records once the runner's "check" serves the workload's ``image`` on AITER ``commit``
    (None: the image's own, not known before the sample), or Stop. A runner's "image_ref" may give the image another
    name, as a mirror does, and may not name another image."""
    if (named := check.get("image_ref")) and registry.image_digest(named) != registry.image_digest(image):
        said = f'"check" "image_ref" names {named} and the workload is served on {image}'
        raise Stop("check_image_differs", "holding the runner's image_ref to the sample's", said)
    directory, installed = choose(check["image"], image, commit)
    if closed := closed_to_the_sandbox(directory):
        said = f"the checks run as nobody, which cannot pass through {closed.name}: chmod o+x it"
        raise Stop("check_image_unreachable", "looking for the image the checks without a card run in", said)
    # the chain is given the repository to read the sampled AITER from
    if (repository := check.get("aiter_repo")) and not holds(repository, installed):
        said = (
            f'the repository "check" "aiter_repo" names does not hold AITER {installed[:12]}. Fetch it: '
            f"git -C AITER_REPO fetch origin {installed}"
        )
        raise Stop("aiter_commit_missing", "looking for the AITER of the workload", said)
    return {"check_image_ref": named or image, "check_aiter": installed, "check_image": directory.name}
