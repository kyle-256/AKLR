"""The image the checks without a card run in is chosen by what the workload says: the manifest it was unpacked from
and the AITER installed in it. ① says what is missing before anything is asked for, ② holds the sample that was taken to
it. Stand-in images of a few files; no model, no card and no sandbox."""

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.flow import checkimage  # noqa: E402
from discover.flow.interface import Stop  # noqa: E402
from discover.flow.stages import baseline, patch, preflight  # noqa: E402

ONE, TWO = "1" * 40, "2" * 40
SITE = "rootfs/opt/venv/lib/python3.12/site-packages"
CLOSED = checkimage.closed_to_the_sandbox


@pytest.fixture(autouse=True)
def reachable(monkeypatch):
    """pytest's directories let no other user in; nothing here runs as one."""
    monkeypatch.setattr(checkimage, "closed_to_the_sandbox", lambda directory: None)


def write(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(said if isinstance(said, str) else json.dumps(said))


def as_made(path):
    """What lstat would say of the node root had made where a test has put a plain file: its own mode, the numbers of
    its name. Anything else is as it is."""
    found = os.lstat(path)
    if not stat.S_ISREG(found.st_mode) or Path(path).name not in checkimage.NODES:
        return found
    numbers = os.makedev(*checkimage.NODES[Path(path).name])
    return SimpleNamespace(st_mode=stat.S_IFCHR | stat.S_IMODE(found.st_mode), st_rdev=numbers)


@pytest.fixture(autouse=True)
def nodes(monkeypatch):
    monkeypatch.setattr(checkimage, "node_status", as_made)


def devices(directory):
    """Plain files where the image has its device nodes, which only root can make; see as_made."""
    for name in checkimage.NODES:
        write(directory / "rootfs/dev" / name, "")
        (directory / "rootfs/dev" / name).chmod(0o666)


def unpacked(directory, commit=ONE, image="a", env=None, derived=False, record=None):
    """An unpacked image in ``directory`` of the image ``image``, with AITER ``commit``; its name as name@sha256:…"""
    config = {"config": {"Env": [f"AITER_COMMIT={env or commit}"]}}
    said = json.dumps(config)
    manifest = {"config": {"digest": f"sha256:{hashlib.sha256(said.encode()).hexdigest()}"}, "of": image}
    write(directory / "manifest.json", manifest)
    write(directory / "config.json", said + ("\n" if derived else ""))
    record = record or {"vcs_info": {"commit_id": commit}}
    write(directory / SITE / "amd_aiter-1.dist-info/direct_url.json", record)
    devices(directory)
    return f"repo/{image}@sha256:{hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest()}"


def test_the_image_is_chosen_by_what_it_was_unpacked_from_and_not_by_its_name(tmp_path):
    other = unpacked(tmp_path / "a-first", image="other")
    wanted = unpacked(tmp_path / "z-last", image="wanted")
    assert other != wanted
    assert checkimage.choose(tmp_path, wanted, ONE) == (tmp_path / "z-last", ONE)
    # the one directory named as before, not a directory of them
    assert checkimage.choose(tmp_path / "z-last", wanted, ONE[:9]) == (tmp_path / "z-last", ONE)


def test_nothing_that_serves_is_said_with_what_there_is_and_how_to_prepare_it(tmp_path):
    wanted = unpacked(tmp_path / "old", commit=TWO)
    unpacked(tmp_path / "elsewhere", image="other")
    (tmp_path / "bare/rootfs").mkdir(parents=True)
    with pytest.raises(Stop) as stopped:
        checkimage.choose(tmp_path, wanted, ONE)
    said = stopped.value.error
    assert stopped.value.reason == "check_image_missing"
    assert f"{wanted} with AITER {ONE[:12]} installed" in said
    assert f"old: it holds AITER {TWO[:12]}" in said and "elsewhere: it was unpacked from sha256:" in said
    assert "bare: it has no manifest.json" in said
    assert (
        f"discover/patch/prepare_image.py --image {wanted} --out DIRECTORY/NAME --aiter-commit {ONE} " in said
    )
    assert str(tmp_path) not in said  # a path of this machine is not for a record that is shown


def answering(monkeypatch, name, status):
    """``status`` is what stands at /dev/``name``, and the other nodes are as made."""
    monkeypatch.setattr(
        checkimage, "node_status", lambda path: status(path) if Path(path).name == name else as_made(path)
    )


def other_numbers(path):
    return SimpleNamespace(st_mode=stat.S_IFCHR | 0o666, st_rdev=os.makedev(1, 5))


@pytest.mark.parametrize(
    "shut, said",
    [
        (lambda node, patch: node.unlink(), "there is no /dev/null"),
        (lambda node, patch: node.chmod(0o644), "/dev/null is crw-r--r--"),
        (lambda node, patch: (node.unlink(), node.symlink_to("/dev/null")), "/dev/null is a link"),
        (lambda node, patch: answering(patch, "null", os.lstat), "/dev/null is an ordinary file"),
        (lambda node, patch: answering(patch, "null", other_numbers), "/dev/null is the device 1:5, not 1:3"),
        (
            lambda node, patch: answering(patch, "null", lambda path: os.lstat(path.parent)),
            "no character device",
        ),
        (
            lambda node, patch: (node.parent.rename(node.parents[1] / "d"), node.parent.symlink_to("d")),
            "/dev is",
        ),
    ],
    ids=[
        "missing",
        "shut to others",
        "a link",
        "an ordinary file",
        "other numbers",
        "a directory",
        "dev a link",
    ],
)
def test_an_image_whose_devices_are_not_what_the_check_needs_does_not_serve(
    tmp_path, monkeypatch, shut, said
):
    wanted = unpacked(tmp_path / "image")
    assert checkimage.choose(tmp_path / "image", wanted)  # it serves until one thing is wrong with it
    shut(tmp_path / "image/rootfs/dev/null", monkeypatch)
    with pytest.raises(Stop) as stopped:
        checkimage.choose(tmp_path, wanted)
    assert "its devices are not what the checks, run as nobody, need: " in stopped.value.error
    assert said in stopped.value.error


@pytest.mark.parametrize("crane", [None, "/usr/local/bin/crane"], ids=["without crane", "with crane"])
def test_what_to_fetch_is_said_only_where_an_image_has_to_be_made_and_crane_is_missing(
    tmp_path, monkeypatch, crane
):
    monkeypatch.setattr(checkimage.shutil, "which", lambda name: crane)
    wanted = unpacked(tmp_path / "other", image="other")
    with pytest.raises(Stop) as stopped:
        checkimage.choose(
            tmp_path, wanted.replace("repo/other@", "repo/a@").rsplit(":", 1)[0] + ":" + "0" * 64
        )
    said = stopped.value.error
    for word in (checkimage.CRANE_VERSION, checkimage.CRANE_SHA256, "/usr/local/bin"):
        assert (word in said) is (crane is None), said
    # an image that is there needs no crane
    assert checkimage.choose(tmp_path, wanted) == (tmp_path / "other", ONE)


@pytest.mark.parametrize(
    ("holds", "found"),
    [
        (["rootfs/tmp/left/repo/aklr/core", "rootfs/tmp/left/repo/aklr/plugins"], "/tmp/left/repo/aklr"),
        ([f"{SITE}/aklr-0.0.0+auto.dist-info"], f"/{SITE.removeprefix('rootfs/')}/aklr-0.0.0+auto.dist-info"),
        (["rootfs/usr/share/aklr/core"], None),
    ],
)
def test_an_image_that_holds_an_aklr_of_its_own_does_not_serve(tmp_path, holds, found):
    wanted = unpacked(tmp_path / "image")
    for one in holds:
        (tmp_path / "image" / one).mkdir(parents=True)
    if not found:
        assert checkimage.choose(tmp_path, wanted) == (tmp_path / "image", ONE)
        return
    with pytest.raises(Stop) as stopped:
        checkimage.choose(tmp_path, wanted)
    assert f"image: it holds a copy of AKLR at {found}" in stopped.value.error


def test_a_name_without_a_digest_names_no_one_image(tmp_path):
    unpacked(tmp_path / "one")
    with pytest.raises(Stop, match="not named by its digest"):
        checkimage.choose(tmp_path, "repo/a:latest", ONE)


def test_an_image_whose_config_names_another_aiter_than_is_installed_does_not_serve(tmp_path):
    # verify.py reads AITER_COMMIT to tell whether it has to put the sampled AITER in front of the image's
    wanted = unpacked(tmp_path / "one", commit=ONE, env=TWO)
    with pytest.raises(Stop, match=f"its config.json says AITER {TWO[:12]} and {ONE[:12]} is installed"):
        checkimage.choose(tmp_path, wanted, ONE)


def test_the_image_s_own_aiter_is_that_of_an_image_nothing_was_put_into(tmp_path):
    unpacked(tmp_path / "a-derived", commit=TWO, derived=True)
    wanted = unpacked(tmp_path / "b-as-it-was", commit=ONE)
    # both are of the one manifest: the digest does not tell them apart
    write(tmp_path / "a-derived/manifest.json", (tmp_path / "b-as-it-was/manifest.json").read_text())
    assert checkimage.choose(tmp_path, wanted) == (tmp_path / "b-as-it-was", ONE)
    assert checkimage.choose(tmp_path, wanted, TWO) == (tmp_path / "a-derived", TWO)


def checkout(directory, head, **refs):
    write(directory / "rootfs/src/aiter/.git/HEAD", head)
    for name, said in refs.items():
        write(directory / "rootfs/src/aiter/.git" / name.replace("__", "/"), said)


@pytest.mark.parametrize(
    ("head", "refs", "commit"),
    [
        (ONE, {}, ONE),
        ("ref: refs/heads/main\n", {"refs__heads__main": TWO + "\n"}, TWO),
        ("ref: refs/heads/main\n", {"packed-refs": f"# pack\n{TWO} refs/heads/main\n"}, TWO),
        ("ref: refs/heads/gone\n", {}, None),
        ("not a commit", {}, None),
    ],
)
def test_the_commit_of_a_checkout_installed_in_place_is_read_from_its_files(tmp_path, head, refs, commit):
    record = {"url": "file:///src/aiter", "dir_info": {"editable": True}}
    unpacked(tmp_path / "one", record=record)
    checkout(tmp_path / "one", head, **refs)
    assert checkimage.installed_aiter(tmp_path / "one") == commit


def test_a_record_that_names_no_commit_leaves_the_version_to_say_it(tmp_path):
    unpacked(tmp_path / "one", record={"url": "file:///nowhere"})
    assert checkimage.installed_aiter(tmp_path / "one") is None
    os.rename(
        tmp_path / "one" / SITE / "amd_aiter-1.dist-info",
        tmp_path / "one" / SITE / f"amd_aiter-1+g{ONE[:9]}.dist-info",
    )
    assert checkimage.installed_aiter(tmp_path / "one") == ONE[:9]


def test_two_installed_records_that_disagree_tell_nothing(tmp_path):
    unpacked(tmp_path / "one")
    write(tmp_path / "one" / SITE / "amd_aiter-2.dist-info/direct_url.json", {"vcs_info": {"commit_id": TWO}})
    assert checkimage.installed_aiter(tmp_path / "one") is None


def test_a_link_of_the_image_is_followed_inside_it(tmp_path):
    rootfs = tmp_path / "rootfs"
    write(rootfs / "data/kept", "of the image")
    write(tmp_path / "data/kept", "of this machine")
    (rootfs / "absolute").symlink_to("/data/kept")
    (rootfs / "climbing").symlink_to("../../../data/kept")
    (rootfs / "round").symlink_to("round")
    for name in ("absolute", "climbing"):
        assert checkimage.inside(rootfs, f"/{name}").read_text() == "of the image"
    assert checkimage.inside(rootfs, "/../../data/kept").read_text() == "of the image"
    assert checkimage.inside(rootfs, "/round") is None and checkimage.inside(rootfs, "/absent") is None


def repository(directory):
    """A git repository with one commit, and that commit."""
    git = ["git", "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    directory.mkdir()
    for words in (["init", "-q"], ["commit", "-qm", "one", "--allow-empty"]):
        subprocess.run([*git, *words], check=True)
    said = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    return said.stdout.strip()


def test_the_repository_of_aiter_has_to_hold_what_is_served(tmp_path):
    commit = repository(tmp_path / "aiter")
    image = unpacked(tmp_path / "one", commit=commit)
    check = {"image": str(tmp_path / "one"), "aiter_repo": str(tmp_path / "aiter")}
    assert checkimage.hold(check, image, commit)["check_aiter"] == commit
    image = unpacked(tmp_path / "two", commit=TWO)
    with pytest.raises(Stop) as stopped:
        checkimage.hold(check | {"image": str(tmp_path / "two")}, image, TWO)
    assert stopped.value.reason == "aiter_commit_missing" and f"fetch origin {TWO}" in stopped.value.error


def test_an_image_the_sandbox_s_user_cannot_reach_is_said_at_once(tmp_path, monkeypatch):
    image = unpacked(tmp_path / "one")
    (tmp_path / "one").chmod(0o700)
    assert CLOSED(tmp_path / "one") == (tmp_path / "one").resolve()
    (tmp_path / "one").chmod(0o711)
    assert (
        CLOSED(tmp_path / "one") != (tmp_path / "one").resolve()
    )  # pytest's own directory above it, closed too
    monkeypatch.setattr(checkimage, "closed_to_the_sandbox", lambda directory: directory)
    with pytest.raises(Stop, match="cannot pass through one: chmod o\\+x it"):
        checkimage.hold({"image": str(tmp_path / "one")}, image, ONE)


def test_the_runner_may_give_the_image_another_name_and_not_another_image(tmp_path):
    image = unpacked(tmp_path / "one")
    check = {"image": str(tmp_path / "one")}
    assert checkimage.hold(check, image, ONE) == {
        "check_image_ref": image,
        "check_aiter": ONE,
        "check_image": "one",
    }
    mirror = "mirror/a@" + image.split("@")[1]
    assert checkimage.hold(check | {"image_ref": mirror}, image, ONE)["check_image_ref"] == mirror
    with pytest.raises(Stop, match="check_image_differs"):
        checkimage.hold(check | {"image_ref": f"repo/a@sha256:{'0' * 64}"}, image, ONE)


class Context(SimpleNamespace):
    """As much of the engine's context as these ask for: the records of the stages that ran."""

    def __init__(self, runner, **records):
        super().__init__(runner=runner, rehearsal=False, places=dict.fromkeys(records), records=records)

    def record(self, name):
        return self.records[name], None


def test_the_later_stages_take_the_image_that_was_held_to_the_workload(tmp_path):
    image = unpacked(tmp_path / "store/right", image="right")
    unpacked(tmp_path / "store/aaa", image="other")
    check = {"gate": ["gate"], "image": str(tmp_path / "store")}
    facts = checkimage.hold(check, image, ONE)
    for name in ("preflight", "baseline"):
        context = Context({"check": check}, **{name: {"facts": facts}})
        said = patch.settings(context)
        assert (said["image"], said["image_ref"]) == (str(tmp_path / "store/right"), image)
        assert checkimage.image_ref(context) == image
    # what the sample was served on is known only at ②: its word stands over ①'s
    later = unpacked(tmp_path / "store/later", image="later")
    records = {"preflight": {"facts": facts}, "baseline": {"facts": checkimage.hold(check, later, ONE)}}
    assert patch.settings(Context({"check": check}, **records))["image_ref"] == later
    # gone since: said, not replaced by another
    (tmp_path / "store/right/manifest.json").unlink()
    with pytest.raises(Stop, match="check_image_missing"):
        patch.settings(Context({"check": check}, preflight={"facts": facts}))
    assert checkimage.image_ref(Context({"check": check | {"image_ref": "x@sha256:0"}})) == "x@sha256:0"


def kept_sample(tmp_path, monkeypatch, image, commit):
    entry = {"id": "s-0", "sha256": str(tmp_path / "kept/SHA256SUMS"), "image": image}
    entry["aiter_served"] = {"commit": commit}
    monkeypatch.setattr(preflight.registry, "samples_of", lambda _: [entry])
    monkeypatch.setattr(preflight.intake, "choose", lambda *_: (entry, None))
    write(tmp_path / "kept/plan.json", {"gpus": 1})
    return entry


def test_preflight_holds_a_kept_sample_s_image_before_anything_is_asked(tmp_path, monkeypatch):
    image = unpacked(tmp_path / "one", commit=ONE)
    kept_sample(tmp_path, monkeypatch, image, TWO)
    monkeypatch.setattr(preflight, "connected", lambda runner: None)
    monkeypatch.setattr(preflight, "hold_the_guard_list", lambda check: None)
    monkeypatch.setattr(preflight, "agents_at_hand", lambda environ: None)
    asked = []  # what the provider of machines would be asked about
    monkeypatch.setattr(preflight, "hold_the_machine_to", lambda runner, image: asked.append(image))
    config = {"sample": "s-0", "workload": "w", "concurrency": 1}
    runner = {"check": {"image": str(tmp_path / "one")}}
    context = SimpleNamespace(config=config, samples=None, rehearsal=False, runner=runner)
    with pytest.raises(Stop, match="check_image_missing"):
        preflight.Preflight().run(context, tmp_path)
    kept_sample(tmp_path, monkeypatch, image, ONE)
    facts = preflight.Preflight().run(context, tmp_path).facts
    assert (facts["check_image_ref"], facts["check_aiter"]) == (image, ONE)
    assert asked == [image, image]


def test_the_sample_that_was_taken_is_held_to_the_image_at_the_baseline(tmp_path, monkeypatch):
    image = unpacked(tmp_path / "one", commit=ONE)
    write(
        tmp_path / "entry.json",
        {"image": image, "aiter_served": {"commit": TWO}, "sha256": str(tmp_path / "x")},
    )
    context = SimpleNamespace(rehearsal=False, runner={"check": {"image": str(tmp_path / "one")}})
    context.output = lambda *_: tmp_path / "entry.json"
    with pytest.raises(Stop, match=f"with AITER {TWO[:12]} installed"):
        baseline.Baseline().run(context, tmp_path)


def test_preflight_asks_the_guard_list_and_looks_for_the_agents(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(preflight, "connected", lambda runner: None)
    monkeypatch.setattr(preflight, "hold_the_guard_list", asked.append)

    def at_hand(environ):
        raise Stop("no_agents", "looking", "none")

    monkeypatch.setattr(preflight, "agents_at_hand", at_hand)
    context = SimpleNamespace(rehearsal=False, runner={"check": {"image": "x"}}, config={})
    with pytest.raises(Stop, match="no_agents"):
        preflight.Preflight().run(context, tmp_path)
    assert asked == [{"image": "x"}]


@pytest.mark.parametrize(
    ("env", "client", "missing"),
    [
        ({"ANTHROPIC_BASE_URL": "u", "ANTHROPIC_API_KEY": "sekret"}, "/bin/claude", ""),
        ({"MODEL_BASE_URL": "u", "MODEL_API_KEY": "sekret"}, "/bin/claude", ""),
        ({"DISCOVER_MODEL_SOCKET": "s"}, "/bin/claude", ""),
        ({"ANTHROPIC_API_KEY": "sekret"}, "/bin/claude", "no model: set ANTHROPIC_BASE_URL"),
        ({"DISCOVER_MODEL_SOCKET": "s"}, None, "claude, is not on PATH"),
    ],
)
def test_a_run_no_agent_could_answer_stops_before_it_starts(monkeypatch, env, client, missing):
    monkeypatch.setattr(preflight.shutil, "which", lambda name: client)
    if not missing:
        return preflight.agents_at_hand(env)
    with pytest.raises(Stop) as stopped:
        preflight.agents_at_hand(env)
    assert stopped.value.reason == "no_agents" and missing in stopped.value.error
    assert "sekret" not in stopped.value.error


def test_the_guard_list_is_asked_about_both_checks(tmp_path):
    gate = tmp_path / "gate.py"
    write(gate, "import sys\nopen(sys.argv[0] + '.asked', 'a').write(sys.argv[2] + '\\n')\n")
    patch.hold_the_guard_list({"gate": ["{python}", str(gate)]})
    assert Path(f"{gate}.asked").read_text().split() == ["verify.py", "native_check.py"]
    write(gate, "import sys\nsys.exit('not reviewed: ' + sys.argv[2])\n")
    with pytest.raises(Stop, match="not reviewed: verify.py"):
        patch.hold_the_guard_list({"gate": ["{python}", str(gate)]})
