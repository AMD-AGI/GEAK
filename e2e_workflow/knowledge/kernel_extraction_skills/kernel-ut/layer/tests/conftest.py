"""Shared pytest setup for the layer UT tests (CPU only)."""
import os
import sys

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LAYER, "judge")
REPO = os.path.abspath(os.path.join(LAYER, "..", "..", "..", "..", ".."))
sys.dont_write_bytecode = True
for p in (JUDGE, LAYER):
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


OLD_EFB_SHA = "efb9aa57"
OLD_EFB_REF = "old_remote/feat/geak_monokernel_pr"
OLD_EFB_DEFAULT = "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/dev_t0fix/scratch/mksync/old_efb9aa57"


@pytest.fixture(scope="session")
def old_tree_efb(tmp_path_factory):
    """The OLD tree at efb9aa57 (044c6464 + the 21 vLLM target_verify commits; MKSYNC), read only:
    $MK_OLD_TREE_EFB, else the MKSYNC archive, else ``git archive`` of the repo's OLD remote ref when it resolves to
    efb9aa57; tests that need it skip without it."""
    import subprocess
    for p in (os.environ.get("MK_OLD_TREE_EFB"), OLD_EFB_DEFAULT):
        if p and os.path.isdir(os.path.join(p, "kernel_workflow", "layer", "scripts")):
            return p
    try:
        sha = subprocess.run(["git", "-C", REPO, "rev-parse", "--short=8", OLD_EFB_REF], capture_output=True,
                             text=True, timeout=60).stdout.strip()
        if sha != OLD_EFB_SHA:
            raise RuntimeError(sha)
        d = tmp_path_factory.mktemp("old_efb9aa57")
        a = subprocess.run(["git", "-C", REPO, "archive", OLD_EFB_SHA, "kernel_workflow/layer", "e2e_workflow/scripts"],
                           capture_output=True, timeout=300)
        subprocess.run(["tar", "-x", "-C", str(d)], input=a.stdout, check=True, timeout=300)
        return str(d)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"OLD efb9aa57 tree not found (set MK_OLD_TREE_EFB): {exc}")


@pytest.fixture(scope="session")
def layer_dir():
    return LAYER


@pytest.fixture(scope="session")
def repo_dir():
    return REPO
