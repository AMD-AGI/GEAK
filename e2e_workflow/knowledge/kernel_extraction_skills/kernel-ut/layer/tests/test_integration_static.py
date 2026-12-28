"""CPU integration of the REAL judge on a realistic task: mkut scaffold + the ported vLLM example hooks + the OLD T13
grid / facts / controls (read only, copied) -> `mkut run --only generate` -> ut_gates.run_static. Only errors the host
cannot satisfy are allowed (no vLLM installed: S12; the OLD manifest's generator.mt shas are OLD files: S14 MT
identity). Skips when the OLD campaign tree is absent."""
import json
import os
import shutil
import subprocess
import sys

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD_TASK = ("/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/dev_t0fix/p3/mk/la_qw_q3_32b_v032_densemt/eval/"
            "layers/la_qw_q3_32b_v032_densemt_dense_tp2_task")
ALLOWED = ("framework vllm is not installed here", "MT manifest: ", "pruned checkpoint vs facts/checkpoint.json")
CAT = {"skip_all_reduce": "tp_allreduce", "scale_input_layernorm": "norm", "scale_post_attention_layernorm": "norm",
       "negate_self_attn_k_norm": "norm", "negate_self_attn_q_norm": "norm"}


@pytest.mark.skipif(not os.path.isdir(OLD_TASK), reason="OLD T13 task not available")
def test_real_static_gates_on_t13_like_task(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    shutil.copy(os.path.join(OLD_TASK, "facts", "..", "meta.json"), tmp_path / "old_meta.json")
    om = json.load(open(tmp_path / "old_meta.json"))
    cfg = os.path.join(om["model_path"], "config.json")
    if not os.path.isfile(cfg):
        pytest.skip("model config not readable")
    shutil.copy(cfg, model / "config.json")
    t = tmp_path / "task"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", GEAK_GPU_LEASE_ACTIVE="1")
    py = [sys.executable, "-B", os.path.join(LAYER, "mkut.py")]
    r = subprocess.run(py + ["scaffold", "--task", str(t), "--family", "decoder_residual_1pool", "--target",
                             "vllm.model_executor.models.qwen3:Qwen3DecoderLayer", "--prefix", "model.layers.1",
                             "--model", str(model), "--kind", "dense", "--index", "1", "--layer-indices", "1,2,3",
                             "--tp", "2", "--tp-groups", "0+1", "--contexts", "1024,8192", "--widths", "1,4",
                             "--framework", "vllm", "--", "--tensor-parallel-size", "2"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    example_hooks.copy("vllm", t / "hooks")
    shutil.copy(os.path.join(LAYER, "examples", "decoder_residual_1pool", "vllm_mt", "layer_hooks.py"), t)
    shutil.copy(os.path.join(OLD_TASK, "ut_manifest.json"), t / "cases.json")
    for sub in ("facts", "reference_io", "layer_weights"):
        for f in os.listdir(os.path.join(OLD_TASK, sub)):
            if f.endswith(".json"):
                shutil.copy(os.path.join(OLD_TASK, sub, f), t / sub / f)
    shutil.rmtree(t / "controls")
    shutil.copytree(os.path.join(OLD_TASK, "controls"), t / "controls")
    m = json.load(open(t / "meta.json"))
    for k in ("compare", "loaded_formats", "stage_boundaries_captured", "mt", "layer_harness", "numerics",
              "capabilities", "gfx", "framework", "regime"):
        if k in om:
            m[k] = om[k]
    m.get("numerics", {}).pop("negative_controls", None)
    json.dump(m, open(t / "meta.json", "w"))
    c = json.load(open(t / "controls" / "controls.json"))
    for k, v in c.items():
        if isinstance(v, dict) and k in CAT:
            v["category"] = CAT[k]
    json.dump(c, open(t / "controls" / "controls.json", "w"))
    cs = json.load(open(t / "facts" / "capture_summary.json"))
    cs.setdefault("preflight", {"skipped": "CPU integration test"})
    json.dump(cs, open(t / "facts" / "capture_summary.json", "w"))
    r = subprocess.run([sys.executable, "-B", os.path.join(LAYER, "tools", "write_iface.py"), "--task", str(t)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "resolve_instance: ok" in r.stdout, r.stdout + r.stderr
    r = subprocess.run(py + ["run", "--task", str(t), "--gpu-ids", "0,1", "--only", "generate"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    code = ("import json,sys; sys.path.insert(0, %r); import ut_gates; t=%r; m=json.load(open(t+'/meta.json')); "
            "r=ut_gates.Report(); ut_gates.run_static(t,m,r,ut_gates.graph_regime(t,m)); print(json.dumps(r.errors))"
            % (os.path.join(LAYER, "judge"), str(t)))
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env)
    errors = json.loads(r.stdout.strip().splitlines()[-1])
    unexpected = [e for e in errors if not e.startswith(ALLOWED)]
    assert not unexpected, unexpected
