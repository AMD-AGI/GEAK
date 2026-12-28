import json
import subprocess

import pytest
from slot_case import commit, git

import run as converter
import snapshot
from component_config import Run, write_json


def ready(slot, **over):
    path = slot.run / "config.json"
    write_json(path, converter.convert(slot.task(**over), slot.run, "stub"))
    run = Run(path)
    snapshot.record_baseline(run)
    return run


def publish(slot, run, **how):
    return snapshot.publish(run, "a change", str(slot.evidence), **how)


def held(run, number):
    folder = run.outbox / f"{number:04d}"
    return folder, json.loads((folder / "keep.json").read_text()), json.loads((folder / "packages.json").read_text())


def test_workspace_and_two_packages_replay_from_the_bases(slot):
    run = ready(slot)
    commit(slot.ws, "a.py", "a = 2\n")
    commit(slot.tmp / "aiter", "k.py", "aiter = 2\n")
    commit(slot.tmp / "other", "new.py", "x\n")
    assert publish(slot, run) == 1
    folder, keep, pk = held(run, 1)
    assert keep["previous"] is None and keep["parent"] == keep["root"] == slot.root
    assert [p["name"] for p in pk["packages"]] == ["aiter", "other"]
    for p in pk["packages"]:
        assert snapshot._replays(slot.tmp / p["name"], p["base"], (folder / p["patch"]).read_bytes()) == p["head_tree"]
    assert (run.outbox / "LATEST").read_text().strip() == "0001"


def test_later_workspace_edit_still_carries_the_package_and_a_reverted_one_disappears(slot):
    run = ready(slot)
    commit(slot.tmp / "aiter", "k.py", "aiter = 2\n")
    publish(slot, run)
    folder, keep, _ = held(run, 1)
    assert (folder / "served.patch").read_bytes() == b""  # package only
    second = commit(slot.ws, "a.py", "a = 3\n")
    publish(slot, run)
    _, keep, pk = held(run, 2)
    assert keep["parent"] == slot.root and keep["commit"] == second
    assert pk["packages"][0]["patch"] == "packages/aiter.patch" and pk["packages"][1]["patch"] is None
    commit(slot.tmp / "aiter", "k.py", "aiter = 1\n")
    publish(slot, run)
    folder, _, pk = held(run, 3)
    assert pk["packages"][0]["patch"] is None and pk["packages"][0]["sha256"] is None
    assert not (folder / "packages").exists()


def test_launch_only_with_an_appended_table(slot):
    run = ready(slot)
    new = slot.tmp / "new.csv"
    new.write_text("b,2\n")
    slot.launch(AITER_CONFIG_GEMM=f"{slot.table}:{new}")
    publish(slot, run)
    folder, keep, _ = held(run, 1)
    files = keep["tables"]["AITER_CONFIG_GEMM"]["files"]
    assert [f["path"] for f in files] == [str(slot.table), str(new)]
    assert (folder / "tables/AITER_CONFIG_GEMM/new.csv").read_text() == "b,2\n"
    assert (folder / "served.patch").read_bytes() == b""  # the launch file is config.json, not source


@pytest.mark.parametrize("spoil, says", [
    (lambda s: s.launch(AITER_CONFIG_GEMM=str(s.evidence)), "append"),
    (lambda s: s.launch(AITER_CONFIG_GEMM=f"{s.table}:/nowhere.csv"), "not a file"),
    (lambda s: s.launch(PYTHONPATH="/tmp/overlay"), "no delivered tree"),
    (lambda s: (s.ws / "a.py").write_text("a = 9\n"), "uncommitted"),
    (lambda s: (s.tmp / "aiter" / "n.py").write_text("n\n"), "untracked"),
    (lambda s: None, "nothing differs"),
])
def test_refuses_and_leaves_the_outbox_as_it_was(slot, spoil, says):
    run = ready(slot)
    spoil(slot)
    with pytest.raises(snapshot.Refused, match=says):
        publish(slot, run)
    assert not (run.outbox / "LATEST").exists()
    assert [p.name for p in run.outbox.iterdir()] == [".lock"]


def test_common_profile_refuses_a_separate_package(slot):
    run = ready(slot, packages=None, snapshot={"outbox": "keeps", "extensions": []},
                workspace={"path": str(slot.ws), "base": slot.root, "guarded": [str(slot.tmp / "aiter")]})
    commit(slot.ws, "a.py", "a = 2\n")
    with pytest.raises(snapshot.Refused, match="aiter"):
        publish(slot, run, depends=["aiter"])
    assert publish(slot, run) == 1
    assert not (run.outbox / "0001/packages.json").exists()
    commit(slot.ws, "a.py", "a = 3\n")
    commit(slot.tmp / "aiter", "k.py", "aiter = 2\n")
    with pytest.raises(snapshot.Refused, match="changed since the run started"):
        publish(slot, run)
    assert (run.outbox / "LATEST").read_text().strip() == "0001"


@pytest.mark.parametrize("cut", ["before", "after"])
def test_a_crash_around_the_rename_never_moves_latest(slot, cut, monkeypatch):
    run = ready(slot)
    commit(slot.ws, "a.py", "a = 2\n")
    publish(slot, run)
    commit(slot.ws, "a.py", "a = 3\n")
    whole = run.outbox / "0002"
    if cut == "before":
        (run.outbox / ".0002.tmp").mkdir()
    else:
        subprocess.run(["cp", "-r", run.outbox / "0001", whole], check=True)
    assert snapshot.reconcile(run.outbox)
    assert snapshot.latest(run.outbox) == 1 and not whole.exists() and not (run.outbox / ".0002.tmp").exists()
    assert (run.outbox / ".unpublished/0002").exists() == (cut == "after")
    assert publish(slot, run) == 2


def test_the_admitted_commit_not_head(slot):
    run = ready(slot)
    admitted = commit(slot.ws, "a.py", "a = 2\n")
    commit(slot.ws, "a.py", "unjudged\n")
    publish(slot, run, commit=admitted)
    folder, keep, _ = held(run, 1)
    assert keep["commit"] == admitted and b"unjudged" not in (folder / "served.patch").read_bytes()


def test_needs_evidence(slot):
    run = ready(slot)
    commit(slot.ws, "a.py", "a = 2\n")
    with pytest.raises(snapshot.Refused, match="evidence"):
        snapshot.publish(run, "x", str(slot.tmp / "none"))


def test_binary_and_deleted_files(slot):
    run = ready(slot)
    (slot.ws / "b.bin").write_bytes(bytes(range(256)))
    (slot.ws / "a.py").unlink()
    git(slot.ws, "add", "-A")
    git(slot.ws, "commit", "-qm", "b")
    assert publish(slot, run) == 1
