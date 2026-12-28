"""MKMTP M1-4 (INCIDENT-2): a task frozen before a judge change either still passes the judge-version gates of the
new judge (S1 vendored mk_ut/, S1f family pin, meta.judge) or is refused WITH the exact command that fixes it
(layer/tools/revendor.py, then `run --from generate`), and running that command makes those gates pass.

Production path: ``ut_gates.verify(task, static_only=True)`` (what `mkut verify ut --static-only` / the `static` step
run). The task is vendored from this judge, then one vendored file / the family instance / the meta.judge pin is set
to "an older judge's" bytes -- parametrized over EVERY vendored file, so a future judge change to any of them is
covered (INCIDENT-2 was mk_ut/family.py + run/family.json; the old message named no command)."""
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(LAYER, "judge"))
import ut_gates  # noqa: E402

FID = "linear_state_decoder"
VERSION_GATES = ("vendored mk_ut/", "judge manifest families[", "meta.judge.ut_manifest_sha")
CMD_RE = re.compile(r"run: (python3 -B \S+/tools/revendor\.py --task \S+ --apply), then "
                    r"(python3 -B \S+/mkut\.py run --task \S+ --gpu-ids <its TP group> --from generate)\]")
# MKDRAFT5-4: nothing left to re-vendor (only meta.judge is another judge's): the hint names the generate step alone
GEN_RE = re.compile(r"nothing to re-vendor .*run: (python3 -B \S+/mkut\.py run --task \S+ --gpu-ids <its TP group> "
                    r"--from generate)\]")


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _task(tmp_path):
    """A task vendored from THIS judge (mk_ut/, unittest.py, run/family.json, meta.family / meta.judge pins)."""
    t = tmp_path / "task"
    (t / "mk_ut").mkdir(parents=True)
    (t / "run").mkdir()
    for f in ut_gates.VENDORED:
        shutil.copyfile(os.path.join(LAYER, "judge", f), t / "mk_ut" / f)
    (t / "mk_ut" / "__init__.py").write_text("")
    shutil.copyfile(os.path.join(LAYER, "task_template", "unittest.py"), t / "unittest.py")
    shutil.copyfile(os.path.join(LAYER, "families", f"{FID}.json"), t / "run" / "family.json")
    meta = {"tp": 2, "phases": ["decode"], "family": {"id": FID, "sha256": _sha(t / "run" / "family.json")},
            "judge": {"ut_manifest_sha": _sha(ut_gates.MANIFEST_PATH)}}
    (t / "meta.json").write_text(json.dumps(meta))
    return t


def _version_errors(t):
    body = ut_gates.verify(str(t), gpu_ids="", static_only=True)
    errs = [p["text"] for p in body["problems"]]
    return [e for e in errs if any(g in e for g in VERSION_GATES)]


def _older(t, which):
    """Make ``t`` look frozen under an older judge in one respect."""
    if which == "family.json":
        fam = json.load(open(t / "run" / "family.json"))
        fam["description"] = str(fam.get("description", "")) + " (older judge)"
        (t / "run" / "family.json").write_text(json.dumps(fam))
        m = json.load(open(t / "meta.json"))
        m["family"]["sha256"] = _sha(t / "run" / "family.json")      # consistent, as scaffold wrote it then
        (t / "meta.json").write_text(json.dumps(m))
    elif which == "meta.judge":
        m = json.load(open(t / "meta.json"))
        m["judge"]["ut_manifest_sha"] = "0" * 64
        (t / "meta.json").write_text(json.dumps(m))
    else:
        p = t / "mk_ut" / which
        p.write_bytes(p.read_bytes() + b"\n# vendored from an older judge\n")


def test_current_task_passes_the_version_gates(tmp_path):
    t = _task(tmp_path)
    assert _version_errors(t) == []


def test_verify_body_exposes_errors(tmp_path):
    """Guard for this test file: the production verdict body carries the gate errors it reads."""
    t = _task(tmp_path)
    _older(t, "family.py")
    assert _version_errors(t), ut_gates.verify(str(t), gpu_ids="", static_only=True)


@pytest.mark.parametrize("which", list(ut_gates.VENDORED) + ["family.json", "meta.judge"])
def test_older_task_is_refused_with_the_exact_command_that_fixes_it(tmp_path, which):
    t = _task(tmp_path)
    _older(t, which)
    errs = _version_errors(t)
    assert errs, f"{which}: an older judge's bytes were not refused"
    if which == "meta.judge":
        # MKDRAFT5-4: mk_ut/ and the family already hold this judge's bytes (revendor.py: nothing to do): the hint names
        # the generate step only (it re-pins meta.judge and re-runs every later step); it needs the capture's GPU env,
        # so here: the printed command is one the run tool accepts, and the pin it writes clears the gate
        assert all(GEN_RE.search(e) and "revendor.py --task" not in e for e in errs), errs
        ra = shlex.split(GEN_RE.search(errs[0]).group(1))
        h = subprocess.run([sys.executable, "-B", ra[2], "run", "--help"], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        assert h.returncode == 0 and "--from" in h.stdout and "--gpu-ids" in h.stdout and "--task" in h.stdout, \
            h.stdout + h.stderr
        m = json.load(open(t / "meta.json"))
        m["judge"]["ut_manifest_sha"] = _sha(ut_gates.MANIFEST_PATH)
        (t / "meta.json").write_text(json.dumps(m))
        assert _version_errors(t) == []
        return
    cmds = set()
    for e in errs:
        m = CMD_RE.search(e)
        assert m, f"refused without the exact command: {e}"
        cmds.add(m.groups())
    assert len(cmds) == 1
    revendor, run = cmds.pop()
    argv = shlex.split(revendor)
    assert argv[3:5] == ["--task", str(t)] and os.path.isfile(argv[2])
    # step 1 exactly as printed (python3 -> this interpreter): fixes S1 / S1f
    p = subprocess.run([sys.executable] + argv[1:] + ["--record", str(tmp_path / "rec.json")], capture_output=True,
                       text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert p.returncode == 0 and "REVENDOR: APPLIED" in p.stdout, p.stdout + p.stderr
    left = _version_errors(t)
    assert left == [], left


def test_locked_older_task_names_the_refreeze_first(tmp_path):
    t = _task(tmp_path)
    _older(t, "family.py")
    (t / "verdict").mkdir()
    errs = _version_errors(t)
    assert errs and all("locked (verdict/)" in e and "re-freeze of layer-ut.md section 11 first" in e
                        and "revendor.py" in e for e in errs), errs


def test_inconsistent_family_pin_gets_no_revendor_command(tmp_path):
    """revendor.py refuses a task whose meta.family.sha256 != run/family.json: no command that would only be refused."""
    t = _task(tmp_path)
    fam = json.load(open(t / "run" / "family.json"))
    fam["description"] = "edited"
    (t / "run" / "family.json").write_text(json.dumps(fam))
    errs = _version_errors(t)
    assert [e for e in errs if "families[" in e] and not [e for e in errs if "families[" in e and "revendor" in e]
