"""layer/tools/revendor.py (unpinned, MKREJUDGE3 INCIDENT-2): re-copies exactly the judge manifest's mk_ut/ + family
bytes into an unlocked task, re-pins meta.family as scaffold writes it, keeps a hard-linked snapshot's bytes, and
refuses a locked task, a non-vendored mk_ut/ file or an inconsistent family pin."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(LAYER, "tools", "revendor.py")
sys.path.insert(0, os.path.join(LAYER, "judge"))
import ut_gates  # noqa: E402

FID = "linear_state_decoder"


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _task(tmp_path):
    """A task vendored from an 'older judge': mk_ut/family.py and run/family.json differ from the manifest."""
    t = tmp_path / "task"
    (t / "mk_ut").mkdir(parents=True)
    (t / "run").mkdir()
    for f in ut_gates.VENDORED:
        shutil.copyfile(os.path.join(LAYER, "judge", f), t / "mk_ut" / f)
    (t / "mk_ut" / "__init__.py").write_text("")
    (t / "mk_ut" / "family.py").write_bytes(open(os.path.join(LAYER, "judge", "family.py"), "rb").read() + b"# old\n")
    shutil.copyfile(os.path.join(LAYER, "task_template", "unittest.py"), t / "unittest.py")
    old_fam = json.load(open(os.path.join(LAYER, "families", f"{FID}.json")))
    old_fam["description"] += " (older)"
    (t / "run" / "family.json").write_text(json.dumps(old_fam))
    meta = {"tp": 2, "family": {"id": FID, "sha256": _sha(t / "run" / "family.json")}, "phases": ["decode"]}
    (t / "meta.json").write_text(json.dumps(meta))
    for p in (t / "mk_ut" / "family.py", t / "run" / "family.json"):
        os.chmod(p, 0o444)
    return t, meta


def _run(task, *extra, rec=None):
    cmd = [sys.executable, "-B", TOOL, "--task", str(task)] + (["--record", str(rec)] if rec else []) + list(extra)
    return subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def test_dry_then_apply_copies_manifest_bytes_and_keeps_snapshot(tmp_path):
    t, meta = _task(tmp_path)
    man = json.load(open(ut_gates.MANIFEST_PATH))
    snap = tmp_path / "snap"
    snap.mkdir()
    os.link(t / "mk_ut" / "family.py", snap / "family.py")          # what `lock ut` does to live files
    os.link(t / "run" / "family.json", snap / "family.json")
    before = {p: _sha(snap / p) for p in ("family.py", "family.json")}
    r = _run(t, rec=tmp_path / "dry.json")
    assert r.returncode == 0 and "REVENDOR: DRY" in r.stdout, r.stdout + r.stderr
    plan = json.load(open(tmp_path / "dry.json"))["plan"]
    assert sorted(p["file"] for p in plan) == ["mk_ut/family.py", "run/family.json"]
    assert _sha(t / "mk_ut" / "family.py") != man["files"]["judge/family.py"]           # dry wrote nothing
    r = _run(t, "--apply", rec=tmp_path / "apply.json")
    assert r.returncode == 0 and "REVENDOR: APPLIED" in r.stdout, r.stdout + r.stderr
    assert _sha(t / "mk_ut" / "family.py") == man["files"]["judge/family.py"]
    assert _sha(t / "run" / "family.json") == man["families"][FID]
    m2 = json.load(open(t / "meta.json"))
    assert m2["family"] == {"id": FID, "sha256": man["families"][FID]}
    assert {k: v for k, v in m2.items() if k != "family"} == {k: v for k, v in meta.items() if k != "family"}
    assert {p: _sha(snap / p) for p in before} == before                                # snapshot bytes kept
    assert os.stat(t / "mk_ut" / "family.py").st_mode & 0o777 == 0o444                   # mode kept
    rep = ut_gates.Report()
    ut_gates.check_vendored(str(t), {"judge": {}}, rep)
    ut_gates.check_family_pin(str(t), m2, rep)
    assert rep.errors == [], rep.errors
    r = _run(t)
    assert r.returncode == 0 and "REVENDOR: DRY []" in r.stdout                          # idempotent


def test_refusals(tmp_path):
    t, meta = _task(tmp_path)
    (t / "verdict").mkdir()
    r = _run(t, "--apply")
    assert r.returncode == 2 and "locked" in r.stdout
    (t / "verdict").rmdir()
    (t / "mk_ut" / "extra.py").write_text("x = 1\n")
    r = _run(t, "--apply")
    assert r.returncode == 2 and "non-vendored" in r.stdout
    (t / "mk_ut" / "extra.py").unlink()
    (t / "meta.json").write_text(json.dumps(dict(meta, family={"id": FID, "sha256": "0" * 64})))
    r = _run(t, "--apply")
    assert r.returncode == 2 and "meta.family.sha256" in r.stdout
    assert _sha(t / "mk_ut" / "family.py") != json.load(open(ut_gates.MANIFEST_PATH))["files"]["judge/family.py"]
