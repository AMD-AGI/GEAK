"""layer/tools/checkpoint_fact.py (one command per framework writes facts/checkpoint.json with the task's own
generator: MKUT8 T13n copied `prefix_live.py checkpoint` stdout, T15n found the r1 generator by hand) and
layer/tools/prune_select.py + prune_v2/ (OLD's v2 cut, MM-I11: MKUT8 T19 vendored OLD's v2 by hand). CPU: the prune
cache is pre-seeded, so the pruner only resolves the dir (no safetensors needed)."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(LAYER, "tools")
FX = os.path.join(LAYER, "tests", "fixtures", "prune_v2")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make(tmp_path, fw, r1=False, cfg=None, index=1, cut="prune_checkpoint.py"):
    model = tmp_path / "Model-X"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(cfg or {"num_hidden_layers": 8, "model_type": "qwen3"}))
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    task = tmp_path / "task"
    example_hooks.copy(fw, task / "hooks")
    shutil.copyfile(os.path.join(TOOLS, cut), task / "hooks" / "prune_checkpoint.py")
    meta = {"model_path": str(model), "representative_index": index, "tp": 2,
            "regime": {"framework": fw, "env": {}, "serve_flags": [], "engine": {}}, "framework": {"name": fw}}
    if r1:
        meta["sgl_fix"] = {"schema": "mk.sgl_fix/1", "generation": "r1", "version": "3", "fixes": []}
    (task / "meta.json").write_text(json.dumps(meta))
    return task, model


def seed_cache(tmp_path, task, model, k):
    pc = _load("_t_pc", str(task / "hooks" / "prune_checkpoint.py"))
    cache = tmp_path / "prune_cache"
    out = cache / f"{model.name}_L{k}_{pc.cache_key(str(model), k, False)}"
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(pc.prune_config(json.load(open(model / "config.json")), k)))
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}))
    (out / "model-00001-of-00001.safetensors").write_bytes(b"shard")
    (out / ".prune_done.json").write_text(json.dumps({"model_dir": str(out), "num_hidden_layers": k}))
    return cache, out


def run(tool, *args, env=None):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **(env or {}))
    return subprocess.run([sys.executable, "-B", os.path.join(TOOLS, tool)] + list(args), capture_output=True,
                          text=True, env=e)


@pytest.mark.parametrize("fw,r1", [("vllm", False), ("sglang", False), ("sglang", True)])
def test_checkpoint_fact_writes_the_pin(tmp_path, fw, r1):
    task, model = make(tmp_path, fw, r1)
    pc = _load("_t_pc_k", str(task / "hooks" / "prune_checkpoint.py"))
    k = pc.keep_for_layer(json.load(open(model / "config.json")), 1)
    k = max(k, 3) if fw == "sglang" else k
    cache, out = seed_cache(tmp_path, task, model, k)
    r = run("checkpoint_fact.py", "--task", str(task), env={"MK_PRUNE_CACHE": str(cache)})
    assert r.returncode == 0, r.stdout + r.stderr
    gen = "prefix_live_sglang_r1.py" if r1 else ("prefix_live_sglang.py" if fw == "sglang" else "prefix_live.py")
    assert f"via hooks/{gen}" in r.stdout
    pin = json.load(open(task / "facts" / "checkpoint.json"))
    assert pin["pruned_name"] == out.name and pin["keep_layers"] == k and pin["prune_version"] == 1
    assert pin["shards"] == {"model-00001-of-00001.safetensors": {
        "bytes": 5, "sha256": hashlib.sha256(b"shard").hexdigest()}}
    r = run("checkpoint_fact.py", "--task", str(task), "--check", env={"MK_PRUNE_CACHE": str(cache)})
    assert r.returncode == 0 and "SAME" in r.stdout
    pin["index_sha256"] = "0" * 64
    (task / "facts" / "checkpoint.json").write_text(json.dumps(pin))
    r = run("checkpoint_fact.py", "--task", str(task), "--check", env={"MK_PRUNE_CACHE": str(cache)})
    assert r.returncode == 1 and "index_sha256" in r.stdout


def test_checkpoint_fact_needs_cache(tmp_path):
    task, _ = make(tmp_path, "vllm")
    env = {k: v for k, v in os.environ.items() if k != "MK_PRUNE_CACHE"}
    r = subprocess.run([sys.executable, "-B", os.path.join(TOOLS, "checkpoint_fact.py"), "--task", str(task)],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "MK_PRUNE_CACHE" in (r.stdout + r.stderr)


def test_prune_v2_is_old_bytes(old_tree):
    p = os.path.join(old_tree, "kernel_workflow", "layer", "scripts", "prune_v2", "prune_checkpoint.py")
    assert open(p, "rb").read() == open(os.path.join(TOOLS, "prune_v2", "prune_checkpoint.py"), "rb").read()


def test_prune_select_minimax_v2_qwen_v1(tmp_path):
    PS = _load("_t_ps", os.path.join(TOOLS, "prune_select.py"))
    mm = json.load(open(os.path.join(FX, "MiniMax-M3-MXFP8.config.json")))
    qw = json.load(open(os.path.join(FX, "Qwen3-32B.config.json")))
    d = PS.decide(mm, 3, "vllm")
    assert d["version"] == 2 and d["issue"] == "MM-I11" and d["k1"] == d["k2"] and d["config_differs"]
    assert d["source"].endswith(os.path.join("prune_v2", "prune_checkpoint.py"))
    assert PS.decide(qw, 1, "vllm")["version"] == 1 and PS.decide(qw, 1, "sglang")["version"] == 1
    # MM-I11: v2 truncates the nested per-layer kind lists v1 leaves at full length
    k = d["k2"]
    v2 = PS.v2().prune_config(mm, k)
    v1 = PS.v1().prune_config(mm, k)
    assert json.dumps(v1) != json.dumps(v2)


def test_prune_select_vendor(tmp_path):
    task, model = make(tmp_path, "vllm", cfg=json.load(open(os.path.join(FX, "MiniMax-M3-MXFP8.config.json"))), index=3)
    (task / "freeze_spec.json").write_text(json.dumps({"steps": 8}))
    r = run("prune_select.py", "--task", str(task), "--vendor")
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(r.stdout.split("PRUNE_SELECT: ", 1)[1])["version"] == 2
    assert open(task / "hooks" / "prune_checkpoint.py", "rb").read() == \
        open(os.path.join(TOOLS, "prune_v2", "prune_checkpoint.py"), "rb").read()
    assert json.load(open(task / "freeze_spec.json"))["prune"] == "v2"


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_prune_cache_explain_new_layout(tmp_path, fw):
    # `mkut.py prune-cache explain` read <task>/prefix_live.py and an OLD frameworks module (MKUT8: ModuleNotFoundError)
    task, model = make(tmp_path, fw, r1=(fw == "sglang"))
    pc = _load("_t_pc_e", str(task / "hooks" / "prune_checkpoint.py"))
    k = pc.keep_for_layer(json.load(open(model / "config.json")), 1)
    cache, out = seed_cache(tmp_path, task, model, max(k, 3) if fw == "sglang" else k)
    r = run("prune_cache.py", "explain", "--task", str(task), env={"MK_PRUNE_CACHE": str(cache)})
    assert r.returncode == 0, r.stdout + r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["pruned_dir"] == str(out) and got["state"] == "ok"
