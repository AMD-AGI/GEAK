"""The op templates' own CPU tests (``knowledge/op_templates/<op>/tests/``) run in this suite, so they cannot rot
against the tree again (WP-T: they loaded OLD ``kernel_workflow/layer/scripts/`` paths and 10 of 11 failed).

Each template's tests run in their own pytest subprocess from the template directory (they load ``params`` /
``op_model`` / ``ref_stage_lib`` by path under fixed module names; one process per template keeps those apart).
GPU parts (FlyDSL compiles, the stage unittest) skip themselves on a host without ``flydsl`` / a GPU."""
import os
import re
import subprocess
import sys

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(LA, "knowledge", "op_templates")


def _with_tests():
    return sorted(d for d in os.listdir(TEMPLATES) if os.path.isdir(os.path.join(TEMPLATES, d, "tests")))


@pytest.mark.parametrize("op", _with_tests())
def test_template_cpu_tests_pass(op):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTEST_ADDOPTS", None)
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                       cwd=os.path.join(TEMPLATES, op), env=env, capture_output=True, text=True, timeout=900)
    tail = "\n".join((r.stdout + r.stderr).splitlines()[-40:])
    assert r.returncode == 0, f"{op}/tests failed:\n{tail}"
    assert re.search(r"\d+ passed", r.stdout), tail


def test_no_template_code_loads_old_script_paths():
    """op_model.py and the template tests load the layer-contract tools (ref_stage_lib, backend_table,
    stage_templates, contract_ref_emit*) of this tree, never OLD ``kernel_workflow/layer/scripts/``; the one
    exception is a comparison with an OLD-only tool that skips when the file is absent."""
    bad = []
    for dp, ds, fs in os.walk(TEMPLATES):
        ds[:] = [d for d in ds if d != "__pycache__"]
        for f in fs:
            if not f.endswith(".py"):
                continue
            p = os.path.join(dp, f)
            with open(p) as fh:
                for i, ln in enumerate(fh, 1):
                    if re.search(r'"\.\.",\s*"scripts"', ln) and "skeleton_spec.py" not in ln:
                        bad.append(f"{os.path.relpath(p, TEMPLATES)}:{i}")
    assert bad == []
