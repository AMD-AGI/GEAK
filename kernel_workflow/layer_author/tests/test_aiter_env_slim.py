"""tools/aiter_env.py after MKSLIM3-T4: the combo table (REPRO_COMBOS / U3_WHEN and its matchers, no caller) moved to
kernel-ut layer/examples/tools/aiter_repro_combos.json; what stays (the filesystem preflight aiter_tables.py imports)
is AST-equal to the file it was cut from, and still answers on a fake package."""
import ast
import os
import subprocess
import sys

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(LA))
REL = "kernel_workflow/layer_author/skills/layer-contract/tools/aiter_env.py"
TOOLS = os.path.join(LA, "skills", "layer-contract", "tools")
sys.path.insert(0, TOOLS)
import aiter_env  # noqa: E402

KEPT = ("pkg_dir", "install_mode", "jit_dir_hazard", "_writable_dir", "effective_tmpdir", "pinned_merges",
        "tmpdir_hazard", "preflight")
MOVED = ("REPRO_COMBOS", "U3_WHEN", "match_combo", "u3_combo", "u3_rule_holds", "combo_rows")


def _defs(src):
    return {n.name: ast.dump(n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}


def test_kept_defs_equal_to_c3832199():
    try:
        old = subprocess.run(["git", "-C", REPO, "show", f"c3832199:{REL}"], check=True, capture_output=True,
                             text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        pytest.skip(f"c3832199:{REL} not readable ({e})")
    with open(os.path.join(REPO, REL)) as fh:
        new = _defs(fh.read())
    assert sorted(new) == sorted(KEPT)
    od = _defs(old)
    assert {k: od[k] for k in KEPT} == new


def test_table_moved_out():
    assert not [m for m in MOVED if hasattr(aiter_env, m)]
    kut = os.path.join(REPO, "e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut/layer/examples/tools")
    assert os.path.isfile(os.path.join(kut, "aiter_repro_combos.json"))


def test_preflight_on_fake_wheel(tmp_path):
    pkg = tmp_path / "aiter"
    (pkg / "jit").mkdir(parents=True)
    (pkg / "jit" / "module_a.so").write_bytes(b"")
    (pkg / "install_mode").write_text("install\n")
    jd = tmp_path / "jitdir"
    jd.mkdir()
    env = {"AITER_JIT_DIR": str(jd), "AITER_CONFIG_GEMM_A8W8": "a.csv" + os.pathsep + "b.csv"}
    ids = [h["id"] for h in aiter_env.preflight(env, pkg=str(pkg))]
    assert ids[0] == aiter_env.JIT_HAZARD
    priv = tmp_path / "tmp"
    priv.mkdir()
    assert aiter_env.preflight(dict(env, TMPDIR=str(priv), AITER_JIT_DIR=str(pkg / "jit")), pkg=str(pkg)) == []
    assert aiter_env.effective_tmpdir({"TMPDIR": str(priv)}) == (str(priv), "TMPDIR")
