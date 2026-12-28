"""MKGEN T07: before the capture nothing in meta declares a returned top-k; the new-layout opt-in is the shim naming
the harness (OLD: scaffold vendored topk_out.FILES into the task root). hooks/topk_out.files_for and
hooks/cases_sglang_mt.is_topk_task must follow the shim, and only the shims that name it opt in."""
import importlib.util
import os
import shutil

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = example_hooks.hooks_dir("sglang")


def _topk():
    spec = importlib.util.spec_from_file_location("_t_topk_out", os.path.join(HOOKS, "topk_out.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("shim,opts_in", [("sglang_dsa_decoder/sglang_mt", True),
                                          ("decoder_residual_1pool/sglang_mt", False),
                                          ("dsv4_hc_unfused_sglang/sglang_mt", False)])
def test_shim_opt_in(tmp_path, shim, opts_in):
    T = _topk()
    task = tmp_path / "task"
    shutil.copytree(HOOKS, task / "hooks")
    shutil.copyfile(example_hooks.shim(shim), task / "layer_hooks.py")
    meta = {"mt": {"schema": "mk.mt/1", "phases": ["decode"]}, "framework": {"name": "sglang"}}
    assert bool(T.files_for(meta, str(task))) is opts_in
    assert T.shim_names_harness(str(task)) is opts_in
    assert T.files_for({"compare": {"topk_out": {"form": "x"}}}, str(task)) == T.FILES     # a declaration still opts in
    assert T.files_for(meta, None) == ()
