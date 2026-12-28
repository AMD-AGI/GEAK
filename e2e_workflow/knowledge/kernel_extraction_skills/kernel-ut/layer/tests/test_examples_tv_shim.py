"""MKGEN T26: the vLLM tv example shim on a target_verify task (kept apart from test_examples.py so the later merge
into feat/mk_skills does not touch that file's tail)."""
import os

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LAYER, "examples")


def test_vllm_tv_shim_has_control_body_for_tv_task(tmp_path):
    """MKGEN T26: on a target_verify task the family's custom tv controls make U-L1 require ``control_body``; the tv
    example shim must pass the hook lint under that meta (the generic lint test above uses a decode-only meta)."""
    import importlib.util
    import json
    import shutil
    import sys
    fam_py = os.path.join(LAYER, "judge", "family.py")
    spec = importlib.util.spec_from_file_location("_mk_test_examples_family_tv", fam_py)
    F = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = F
    spec.loader.exec_module(F)
    task = tmp_path / "task"
    example_hooks.copy("vllm", task / "hooks", proven=True)
    shutil.copy(os.path.join(LAYER, "tools", "prune_checkpoint.py"), task / "hooks")
    shutil.copy(example_hooks.shim("decoder_attn_indexer_2pool/vllm_tv"), task / "layer_hooks.py")
    (task / "mk_ut").mkdir()
    integ = {f"hooks/{f}": "0" * 64 for f in os.listdir(task / "hooks")}
    integ["layer_hooks.py"] = "0" * 64
    meta = {"framework": {"name": "vllm"}, "compare": {"form": "decoder_residual"}, "integrity": integ, "tp": 2,
            "mt": {"schema": "mk.mt/1", "phases": ["decode", "target_verify"]}, "vllm_tv": {"generation": "tv1"}}
    with open(os.path.join(LAYER, "families", "decoder_attn_indexer_2pool.json")) as fh:
        fam = json.load(fh)
    assert "control_body" in F.required_hooks(str(task), meta, fam)
    probs = F.lint_hooks(str(task), meta, fam)
    assert not probs, probs[:6]
