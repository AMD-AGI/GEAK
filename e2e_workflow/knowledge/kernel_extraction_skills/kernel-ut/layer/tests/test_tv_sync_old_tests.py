"""MKSYNC equivalence: OLD efb9aa57's own vLLM target_verify tests, run on the branch's ported hooks (CPU).

The four tv files of ``examples/vllm/hooks`` are OLD 044c6464..efb9aa57 3-way merged onto the 044c6464 port. Here the
OLD test files of the synced commits (nested decode qsl, hybrid verify generation, Qwen4Exp QSA ring / own index
buffers) and the tv1 suites they extend run against an overlay: the OLD efb9aa57 ``kernel_workflow/layer`` tree with
every branch hooks/ file copied over its OLD namesake. So every generator / guard / replay function the tests reach is
the branch's bytes, on OLD's fixtures and expectations.

* the synced files (``SYNCED``) must pass completely;
* the older tv1 suites may fail only in ``PORT_FAILS``: tests that assert OLD's task-root layout / OLD's pinned shas
  (the branch keeps a task's harness in ``<task>/hooks/``, its hook module is ``layer_hooks.py``, KNOWN_SHA lists the
  ported bytes). The same set fails on the pre-sync branch hooks over OLD 044c6464 (MKSYNC PROGRESS.md).
Tests in these files that exercise OLD judge modules (verify_freeze / freeze_layer / facts, e.g. JudgeRingTest) run
OLD's judge here; the branch judge's ring rule has its own tests (test_ut_gates_tv_ring.py).
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = example_hooks.proven_dir("vllm")      # tv1: retired from the tree (MKSLIM2 WP-D1)
SYNCED = ("test_vllm_tv_hybrid.py", "test_vllm_tv_nested_decode.py", "test_vllm_tv_qsa.py", "test_vllm_tv_qsa2.py",
          "test_vllm_tv_qsa3.py")
TV1 = ("test_vllm_tv_generator.py", "test_vllm_tv_guard.py", "test_vllm_tv_registry.py", "test_vllm_tv_replay.py")
PORT_FAILS = {
    "test_vllm_tv_registry.py::ConstantsSyncTest::test_known_sha_is_the_frozen_tables",
    "test_vllm_tv_registry.py::RegistryTest::test_problems",
    "test_vllm_tv_registry.py::InstallTest::test_cases_py_exec_twice_no_tv_over_tv",
    "test_vllm_tv_registry.py::InstallTest::test_composition_with_quant_guard_and_prefix_topk",
    "test_vllm_tv_registry.py::InstallTest::test_real_composition_with_quant_guard_and_prefix_topk",
    "test_vllm_tv_replay.py::VerifyKVTest::test_timing_and_eager_cases_reach_verify",
    "test_vllm_tv_replay.py::SequenceTest::test_decode_fresh_steps_rewrite_positions_through_the_io_role",
    "test_vllm_tv_replay.py::SequenceTest::test_fresh_verify_length_uses_the_true_window",
    "test_vllm_tv_replay.py::SequenceTest::test_fresh_verify_positions_and_pages",
    "test_vllm_tv_replay.py::SequenceTest::test_fresh_verify_requires_positions_arg",
    "test_vllm_tv_replay.py::SequenceTest::test_multi_cache_run_plans_every_cache_once",
    "test_vllm_tv_replay.py::SequenceTest::test_run_refuses_a_broken_chain",
    "test_vllm_tv_replay.py::SequenceTest::test_sequence_case_counts",
    "test_vllm_tv_replay.py::SequenceTest::test_single_cache_fresh_verify",
    "test_vllm_tv_replay.py::SequenceTest::test_single_cache_run_crosses_blocks",
    "test_vllm_tv_replay.py::SequenceTest::test_verify_only_sigs_never_reach_the_base_sequence",
    "test_vllm_tv_replay.py::PatchHarnessTest::test_apply_speculative_before_the_original",
    "test_vllm_tv_replay.py::SetupTest::test_setup_without_the_mt_refusal",
}


@pytest.fixture(scope="module")
def overlay(old_tree_efb, tmp_path_factory):
    pytest.importorskip("torch")
    d = tmp_path_factory.mktemp("tv_overlay")
    shutil.copytree(os.path.join(old_tree_efb, "kernel_workflow"), d / "kernel_workflow")
    if os.path.isdir(os.path.join(old_tree_efb, "e2e_workflow")):
        shutil.copytree(os.path.join(old_tree_efb, "e2e_workflow"), d / "e2e_workflow")
    scripts = d / "kernel_workflow" / "layer" / "scripts"
    for f in sorted(os.listdir(HOOKS)):
        if f.endswith(".py") and f != "__init__.py":
            shutil.copyfile(os.path.join(HOOKS, f), scripts / f)
    return d / "kernel_workflow" / "layer" / "tests"


def _run(tests_dir, files):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", *files],
                       cwd=str(tests_dir), capture_output=True, text=True, env=env, timeout=1500)
    failed = set(re.findall(r"^FAILED (\S+)", r.stdout, re.M)) | set(re.findall(r"^ERROR (\S+)", r.stdout, re.M))
    return r, failed


def test_synced_old_tests_pass_on_branch_hooks(overlay):
    for f in SYNCED:
        assert (overlay / f).is_file(), f
    r, failed = _run(overlay, SYNCED)
    assert r.returncode == 0 and not failed, r.stdout[-4000:] + r.stderr[-2000:]
    assert re.search(r"\b(\d+) passed", r.stdout) and int(re.search(r"\b(\d+) passed", r.stdout).group(1)) == 122   # == OLD efb9aa57 on its own tree (122 passed, 2 skipped)


def test_tv1_old_tests_fail_only_on_port_layout(overlay):
    r, failed = _run(overlay, TV1)
    failed = {re.sub(r" - .*$", "", f) for f in failed}
    assert failed <= PORT_FAILS, sorted(failed - PORT_FAILS)
    assert "passed" in r.stdout, r.stdout[-3000:]
