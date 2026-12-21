"""pytest entry: python -m pytest <skill>/scripts/superasm_check/tests (run from <skill>/scripts, or with it on PYTHONPATH).

Needs the instruction table once (SUPERASM_SRC=<SuperAssembler checkout>, see isa_model.py); no GPU, no superasm
import, no torch."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from superasm_check import isa_model, miniyaml
from superasm_check import parse as P
from superasm_check.cli import check_file, main
from superasm_check.tests import cases_superasm as C
from superasm_check.tests import run_cases as R

try:
    isa_model.table()
    HAVE_TABLE = True
except isa_model.IsaSourceNotFound:
    HAVE_TABLE = False

needs_table = pytest.mark.skipif(not HAVE_TABLE, reason="set SUPERASM_SRC to a SuperAssembler checkout")


@needs_table
@pytest.mark.parametrize("name", list(C.CASES))
def test_case(name):
    ok, why, _ = R.check_case(name, C.CASES[name])
    assert ok, why


@needs_table
@pytest.mark.parametrize("path", R.sample_files(), ids=lambda p: p.name)
def test_sample_no_false_positive(path):
    assert R.check_sample(path) == []


@needs_table
def test_fix_inserts_nops_and_clears_hazard(tmp_path):
    src = R.CASES_DIR / "h11_readfirstlane.s"
    out = tmp_path / "fixed.s"
    assert main(["check", str(src), "--fix", str(out), "--rules", "hazards"]) == 1
    assert "s_nop 0" in out.read_text()
    res = check_file(out, ("hazards",))
    assert not [f for f in res["findings"] if f["severity"] == "error"]


def test_refuses_other_targets(tmp_path):
    src = R.CASES_DIR / "h11_readfirstlane.s"
    assert main(["check", str(src), "--arch", "gfx950"]) == 2
    llvm = tmp_path / "k.s"
    llvm.write_text('.amdgcn_target "amdgcn-amd-amdhsa--gfx950"\n' + src.read_text())
    assert main(["check", str(llvm)]) == 2
    with pytest.raises(P.UnsupportedTarget):
        P.load(llvm)


def test_miniyaml_metadata():
    text = (R.CASES_DIR / "c13_kernarg_y.s").read_text()
    meta = text.split(".amdgpu_metadata", 1)[1].split(".end_amdgpu_metadata", 1)[0]
    d = miniyaml.safe_load(meta)
    k = d["amdhsa.kernels"][0]
    assert d["amdhsa.version"] == [1, 0]
    assert k[".name"] == "c13_kernarg_y" and k[".wavefront_size"] == 64
    assert [a[".name"] for a in k[".args"]] == ["x", "y"]
    assert miniyaml.safe_load("a: [ 256, 1, 1 ]\nb: yes\nc: 'y'\nd: 0x10\ne: ~\n") == \
        {"a": [256, 1, 1], "b": True, "c": "y", "d": 16, "e": None}


def test_cli_module_runs():
    r = subprocess.run([sys.executable, "-m", "superasm_check", "rules"], capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parents[2])
    assert r.returncode == 0 and "HZ-VALU-VGPR-LANEREAD" in r.stdout and "RA-RENUMBER" not in r.stdout
