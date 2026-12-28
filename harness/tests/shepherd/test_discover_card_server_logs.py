"""discover/card/server_logs.py on made-up run directories, among them what something shut in could leave there."""

import importlib.util
import os
from pathlib import Path

CARD = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/discover/card"
spec = importlib.util.spec_from_file_location("card_server_logs", CARD / "server_logs.py")
server_logs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_logs)


def run_of(tmp_path, **logs):
    """A work directory with one run's repetitions, ``{name with _ for -: the log's text}``."""
    work = tmp_path / "work"
    for name, text in logs.items():
        folder = work / "compare-x/repetitions" / name.removeprefix("r").replace("_", "-")
        folder.mkdir(parents=True)
        (folder / "server.log").write_text(text)
    return work


def kept(tmp_path, work):
    server_logs.keep(work, "compare-x", tmp_path / "into", "measure-x")
    return {path.name: path.read_text() for path in sorted((tmp_path / "into").glob("*"))}


def test_each_repetitions_log_is_kept_and_the_last_one_followed(tmp_path):
    work = run_of(tmp_path, r1_A="first\n", r2_B="second\n", r10_A="tenth\n")
    assert kept(tmp_path, work) == {
        "measure-x-1-A.log": "first\n",
        "measure-x-10-A.log": "tenth\n",
        "measure-x-2-B.log": "second\n",
    }
    target = tmp_path / "server-measure-x.log"
    server_logs.follow(work, "compare-x", target)
    assert target.read_text() == "tenth\n"  # the one begun last, by its number and not by its name
    assert not (tmp_path / f".{target.name}.part").exists()


def test_a_long_log_keeps_its_start_and_its_end(tmp_path, monkeypatch):
    monkeypatch.setattr(server_logs, "HEAD_BYTES", 4)
    monkeypatch.setattr(server_logs, "TAIL_BYTES", 4)
    monkeypatch.setattr(server_logs, "LIVE_BYTES", 3)
    work = run_of(tmp_path, r1_A="headmiddletail")
    assert kept(tmp_path, work) == {"measure-x-1-A.log": "head\n... 6 bytes left out ...\ntail"}
    server_logs.follow(work, "compare-x", tmp_path / "live.log")
    assert (tmp_path / "live.log").read_bytes() == b"\n... 11 bytes left out ...\nail"


def test_what_looks_like_a_key_is_taken_out(tmp_path):
    text = "api_key=abcdefgh12345678 token: 'zzzzzzzzzzzz' hf_abcdefghijkl max_total_num_tokens=9521344 api_key: None\n"
    said = kept(tmp_path, run_of(tmp_path, r1_A=text))["measure-x-1-A.log"]
    assert "abcdefgh" not in said and "zzzz" not in said
    assert "max_total_num_tokens=9521344" in said and "api_key: None" in said


def test_nothing_is_read_through_a_link_a_second_name_or_a_pipe(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("not to be read")
    work = run_of(tmp_path, r1_A="fine\n")
    runs = work / "compare-x/repetitions"
    for name in ("2-A", "3-A", "4-A", "6-A", "not-a-name"):
        (runs / name).mkdir()
    (runs / "2-A/server.log").symlink_to(secret)
    os.link(secret, runs / "3-A/server.log")
    os.mkfifo(runs / "4-A/server.log")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "server.log").write_text("not to be read")
    (runs / "5-A").symlink_to(outside)  # a directory reached by a link
    (runs / "not-a-name/server.log").write_text("not to be read")
    assert kept(tmp_path, work) == {"measure-x-1-A.log": "fine\n"}
    server_logs.follow(work, "compare-x", tmp_path / "live.log")  # the last begun has no log
    assert not (tmp_path / "live.log").exists()
    # the run's own directory, or what holds the repetitions, replaced by a link
    (tmp_path / "elsewhere/repetitions/1-A").mkdir(parents=True)
    (tmp_path / "elsewhere/repetitions/1-A/server.log").write_text("not to be read")
    (work / "compare-y").symlink_to(tmp_path / "elsewhere")
    (work / "compare-z").mkdir()
    (work / "compare-z/repetitions").symlink_to(tmp_path / "elsewhere/repetitions")
    assert server_logs.repetitions(work, "compare-y") == server_logs.repetitions(work, "compare-z") == []
    assert server_logs.repetitions(work, "compare-none") == []
