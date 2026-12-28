"""Shared pytest setup for the layer_author (Module B) tests (CPU only)."""
import os
import sys

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LA, "judge")
RUNTIME = os.path.join(LA, "runtime")
GEAK = os.path.abspath(os.path.join(LA, "..", ".."))
KUT = os.path.join(GEAK, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut")
sys.dont_write_bytecode = True
for p in (JUDGE, LA):
    if p not in sys.path:
        sys.path.insert(0, p)

OLD_TREE_DEFAULT = "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/dev_t0fix/t6_tree"


@pytest.fixture(scope="session")
def old_tree():
    """The OLD tree (feat/geak_monokernel_pr @044c6464), read only; tests that need it skip without it."""
    p = os.environ.get("MK_OLD_TREE", OLD_TREE_DEFAULT)
    if not os.path.isdir(p):
        pytest.skip(f"OLD tree not found at {p} (set MK_OLD_TREE)")
    return p


@pytest.fixture(scope="session")
def la_dir():
    return LA


@pytest.fixture(scope="session")
def kut_dir():
    return KUT


@pytest.fixture(scope="session")
def geak_dir():
    return GEAK
