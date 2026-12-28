"""MKDRAFT5-4 (MKDRAFT4-3, draft4/tv run 3): the static step on a task whose mk_ut/ and run/family.json ALREADY hold this
judge's bytes, but whose meta.judge.ut_manifest_sha is another judge's (re-vendored, then `--from controls` skipped
the generate step), said "run revendor --apply" while revendor.py had nothing to do: a loop.

Now the hint names the real step: when nothing is left to re-vendor, ``meta.judge.ut_manifest_sha`` is re-pinned by
``mkut run --from generate`` (which re-runs every later step: smoke rebuilds the reference, controls re-record,
static), and revendor.py says the same when its plan is empty. A task whose bytes DO differ still gets
"revendor --apply, then run --from generate" (MKREJUDGE3-1: re-vendor before re-judge); a locked task still gets the
re-freeze first. Fails on 293facc8 (the meta.judge hint always names revendor; revendor prints only `DRY []`)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(LAYER, "judge"))
import ut_gates  # noqa: E402

FID = "linear_state_decoder"
GEN = "--from generate"


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _manifest(tmp_path):
    """A manifest of the judge tree as it is on disk (this branch may not be re-pinned yet)."""
    man = json.load(open(ut_gates.MANIFEST_PATH))
    man["files"] = dict(man["files"], **{f"judge/{f}": _sha(os.path.join(LAYER, "judge", f)) for f in ut_gates.VENDORED})
    man["families"] = dict(man.get("families") or {}, **{FID: _sha(os.path.join(LAYER, "families", f"{FID}.json"))})
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(man))
    return str(p)


def _task(tmp_path, man_p, judge_sha):
    t = tmp_path / "task"
    (t / "mk_ut").mkdir(parents=True)
    (t / "run").mkdir()
    for f in ut_gates.VENDORED:
        shutil.copyfile(os.path.join(LAYER, "judge", f), t / "mk_ut" / f)
    (t / "mk_ut" / "__init__.py").write_text("")
    shutil.copyfile(os.path.join(LAYER, "task_template", "unittest.py"), t / "unittest.py")
    shutil.copyfile(os.path.join(LAYER, "families", f"{FID}.json"), t / "run" / "family.json")
    meta = {"tp": 2, "phases": ["decode"], "family": {"id": FID, "sha256": _sha(t / "run" / "family.json")},
            "judge": {"ut_manifest_sha": judge_sha}}
    (t / "meta.json").write_text(json.dumps(meta))
    return t, meta


def _errs(t, meta, man_p):
    rep = ut_gates.Report()
    ut_gates.check_vendored(str(t), meta, rep, manifest_path=man_p)
    return [e for e in rep.errors if "meta.judge.ut_manifest_sha" in e]


def test_nothing_to_revendor_names_the_generate_step(tmp_path):
    man_p = _manifest(tmp_path)
    t, meta = _task(tmp_path, man_p, "0" * 64)
    errs = _errs(t, meta, man_p)
    assert len(errs) == 1
    assert GEN in errs[0] and "revendor.py" not in errs[0].split("run:")[-1], errs[0]
    assert "nothing to re-vendor" in errs[0]
    assert ut_gates.revendor_needed(str(t), meta, man_p) is False


def test_bytes_differ_still_revendor_first(tmp_path):
    man_p = _manifest(tmp_path)
    t, meta = _task(tmp_path, man_p, "0" * 64)
    p = t / "mk_ut" / "family.py"
    p.write_bytes(p.read_bytes() + b"# older\n")
    errs = _errs(t, meta, man_p)
    assert errs and "revendor.py" in errs[0] and GEN in errs[0] and \
        errs[0].index("revendor.py") < errs[0].index(GEN), errs
    assert ut_gates.revendor_needed(str(t), meta, man_p) is True
    # an older family instance alone also needs revendor
    t2, meta2 = _task(tmp_path / "f", man_p, "0" * 64)
    fam = json.load(open(t2 / "run" / "family.json"))
    fam["description"] = str(fam.get("description", "")) + " (older)"
    (t2 / "run" / "family.json").write_text(json.dumps(fam))
    meta2["family"]["sha256"] = _sha(t2 / "run" / "family.json")
    assert ut_gates.revendor_needed(str(t2), meta2, man_p) is True
    assert "revendor.py" in _errs(t2, meta2, man_p)[0]


def test_locked_task_still_refreeze_first(tmp_path):
    man_p = _manifest(tmp_path)
    t, meta = _task(tmp_path, man_p, "0" * 64)
    (t / "verdict").mkdir()
    errs = _errs(t, meta, man_p)
    assert errs and "locked (verdict/)" in errs[0] and "re-freeze of layer-ut.md section 11 first" in errs[0]


def test_current_pin_no_error(tmp_path):
    man_p = _manifest(tmp_path)
    t, meta = _task(tmp_path, man_p, _sha(man_p))
    assert _errs(t, meta, man_p) == []


def test_revendor_tool_says_the_same(tmp_path):
    """revendor.py with an empty plan prints the generate step for a stale meta.judge pin (the static hint's text).
    Needs the judge tree == its manifest (revendor refuses a dirty tree): skipped on an un-re-pinned branch."""
    man = json.load(open(ut_gates.MANIFEST_PATH))
    if any(man["files"].get(f"judge/{f}") != _sha(os.path.join(LAYER, "judge", f)) for f in ut_gates.VENDORED):
        pytest.skip("judge tree != judge/manifest.json (not re-pinned yet): revendor.py refuses a dirty tree")
    t, meta = _task(tmp_path, ut_gates.MANIFEST_PATH, "0" * 64)
    r = subprocess.run([sys.executable, "-B", os.path.join(LAYER, "tools", "revendor.py"), "--task", str(t)],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0 and "REVENDOR: DRY []" in r.stdout, r.stdout + r.stderr
    assert ut_gates.generate_hint(str(t)).strip(" []") in r.stdout, r.stdout
    t2, _ = _task(tmp_path / "ok", ut_gates.MANIFEST_PATH, _sha(ut_gates.MANIFEST_PATH))
    r = subprocess.run([sys.executable, "-B", os.path.join(LAYER, "tools", "revendor.py"), "--task", str(t2)],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0 and GEN not in r.stdout, r.stdout
