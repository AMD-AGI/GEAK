"""mkut.py scaffold (real layer dir, CPU): the grid / regime flags write the freeze_spec / meta keys OLD
`freeze_layer init` (+ `_base_meta`) wrote for them (UT8 skill gap: every row had to fill meta.mt, layer_harness,
target_callable `.forward`, freeze_spec.steps and the production env by hand)."""
import json
import os
import subprocess
import sys

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD_T13 = ("/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/dev_t0fix/p3/mk/la_qw_q3_32b_v032_densemt/eval/"
           "layers/la_qw_q3_32b_v032_densemt_dense_tp2_task")
BASE = ["--family", "decoder_residual_1pool", "--prefix", "model.layers.1", "--kind", "moe", "--index", "1",
        "--tp", "2", "--tp-groups", "0+1", "--contexts", "1024,8192", "--widths", "1,4"]


def scaffold(tmp_path, *extra, fw="sglang", target="sglang.srt.models.qwen3_moe:Qwen3MoeDecoderLayer", serve=()):
    model = tmp_path / "model"
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))
    task = tmp_path / "task"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", os.path.join(LAYER, "mkut.py"), "scaffold", "--task", str(task),
                        "--target", target, "--model", str(model), "--framework", fw] + BASE + list(extra)
                       + ["--"] + list(serve or ["--tp", "2"]), capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    if r.returncode:
        return r.returncode, out, None, None
    return 0, out, json.loads((task / "meta.json").read_text()), json.loads((task / "freeze_spec.json").read_text())


def test_mt_flags_write_old_keys(tmp_path):
    rc, out, meta, spec = scaffold(tmp_path, "--env", "SGLANG_USE_AITER=0", "--env", "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1",
                                   "--ctx-mix", "1024,2048,4096,8192", "--steps", "8",
                                   "--speed-env", "SGLANG_USE_AITER=1")
    assert rc == 0, out
    assert meta["mt"] == {"schema": "mk.mt/1", "phases": ["decode"], "ctx_mix": [[1024, 2048, 4096, 8192]]}
    assert meta["layer_harness"] == "cases_sglang_mt"
    assert meta["target_callable"] == "sglang.srt.models.qwen3_moe:Qwen3MoeDecoderLayer.forward"
    assert meta["candidate_bind"]["target"] == "sglang.srt.models.qwen3_moe:Qwen3MoeDecoderLayer"
    ne = meta["native_envs"]
    assert ne["reference"] == meta["regime"]["env"] and ne["speed_baseline"] == {"SGLANG_USE_AITER": "1"}
    assert spec["steps"] == 8 and spec["ctx_mix"] == [[1024, 2048, 4096, 8192]]
    assert spec["speed_baseline_env"] == {"SGLANG_USE_AITER": "1"} and "speed_env" not in spec
    # never a criterion / grid change
    assert meta["widths"] == [1, 4] and meta["context_buckets"] == [1024, 8192] and meta["phases"] == ["decode"]


def test_plain_decode_writes_no_mt(tmp_path):
    rc, out, meta, spec = scaffold(tmp_path, fw="vllm", target="vllm.model_executor.models.qwen3:Qwen3DecoderLayer")
    assert rc == 0, out
    assert "mt" not in meta and "layer_harness" not in meta and "native_envs" not in meta
    assert spec["steps"] == 8 and "ctx_mix" not in spec
    assert meta["target_callable"].endswith(":Qwen3DecoderLayer.forward")


def test_target_verify_q_from_flags_and_checked(tmp_path):
    serve = ["--tp", "2", "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3",
             "--max-running-requests", "8"]
    rc, out, meta, spec = scaffold(tmp_path, "--phases", "decode,target_verify", "--verify-num-reqs", "1,4",
                                   serve=serve)
    assert rc == 0, out
    v = meta["mt"]["verify"]
    assert v["q_per_req"] == 4 and v["num_reqs"] == [1, 4] and v["algorithm"] == "EAGLE"
    assert spec["q_per_req"] == 4 and spec["speculative"]["num_draft_tokens"] == 4
    rc, out, _, _ = scaffold(tmp_path / "b", "--phases", "decode,target_verify", "--verify-num-reqs", "1",
                             "--q-per-req", "3", serve=serve)
    assert rc == 1 and "--q-per-req 3 != the serve flags' 4" in out
    rc, out, _, _ = scaffold(tmp_path / "c", "--phases", "decode,target_verify", "--verify-num-reqs", "16",
                             serve=serve)
    assert rc == 1 and "> --max-running-requests 8" in out
    rc, out, _, _ = scaffold(tmp_path / "d", "--phases", "decode,target_verify", "--verify-num-reqs", "1")
    assert rc == 1 and "speculative serve flags" in out
    rc, out, _, _ = scaffold(tmp_path / "e", "--verify-num-reqs", "1")
    assert rc == 1 and "without --phases" in out


def test_refusals(tmp_path):
    rc, out, _, _ = scaffold(tmp_path, target="a.b:Cls.forward")
    assert rc == 1 and "<module>:<LayerClass>" in out
    rc, out, _, _ = scaffold(tmp_path / "b", "--env", "X=1", "--speed-env", "X=1")
    assert rc == 1 and "changes no variable" in out
    rc, out, _, _ = scaffold(tmp_path / "c", "--ctx-mix", "1024,1024")
    assert rc == 1 and "all equal" in out


@pytest.mark.skipif(not os.path.isdir(OLD_T13), reason="OLD T13 task not available")
def test_matches_old_t13_meta(tmp_path):
    om = json.load(open(os.path.join(OLD_T13, "meta.json")))
    ospec = json.load(open(os.path.join(OLD_T13, "freeze_spec.json")))
    rc, out, meta, spec = scaffold(tmp_path, "--ctx-mix", ",".join(map(str, ospec["ctx_mix"][0])), fw="vllm",
                                   target=ospec["target"])
    assert rc == 0, out
    for k in ("mt", "layer_harness", "target_callable"):
        assert meta[k] == om[k], k
    assert spec["steps"] == ospec["steps"]


T13_ENV = ["VLLM_ROCM_USE_AITER=1", "VLLM_ROCM_USE_AITER_MOE=0", "VLLM_ROCM_USE_AITER_LINEAR=0", "MK_SORTED_MOE_TOPK=1",
           "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1"]
T13_SERVE = ["--tensor-parallel-size", "2", "--max-model-len", "40960"]


def _env_args(pairs):
    return [x for p in pairs for x in ("--env", p)]


def test_speed_env_that_only_drops_points_to_deploy_regime(tmp_path):
    # MKUT8 T13n: the production env (SPEED_ENVS) is a subset of the run env; OLD init refused --speed-env too
    rc, out, _, _ = scaffold(tmp_path, *_env_args(T13_ENV), "--speed-env", "VLLM_ROCM_USE_AITER=1", fw="vllm",
                             target="vllm.model_executor.models.qwen3:Qwen3DecoderLayer", serve=T13_SERVE)
    assert rc == 1 and "changes no variable" in out and "--deploy-regime" in out


def test_deploy_regime_records_production_the_judge_accepts(tmp_path):
    import ut_gates as UG
    prod = {"serve_flags": T13_SERVE, "env": {"VLLM_ROCM_USE_AITER": "1", "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"}}
    rc, out, meta, spec = scaffold(tmp_path, *_env_args(T13_ENV), "--deploy-regime", json.dumps(prod), fw="vllm",
                                   target="vllm.model_executor.models.qwen3:Qwen3DecoderLayer", serve=T13_SERVE)
    assert rc == 0, out
    ov = {"source": "deploy_regime", "env": {"VLLM_ROCM_USE_AITER_MOE": "0", "VLLM_ROCM_USE_AITER_LINEAR": "0",
                                              "MK_SORTED_MOE_TOPK": "1"}}
    assert meta["freeze_overrides"] == [ov] and spec["freeze_overrides"] == [ov]
    assert meta["native_envs"]["speed_baseline"] == prod["env"] and spec["speed_baseline_env"] == prod["env"]
    assert meta["native_envs"]["reference"] == meta["regime"]["env"] and "speed_baseline_serve_flags" not in spec
    assert "deploy_regime" not in spec
    rep = UG.Report()
    UG.check_regime_records(str(tmp_path / "task"), meta, rep)
    assert not rep.errors, rep.errors
    assert UG.production_of_meta(meta) == UG.regime_record(prod["serve_flags"], prod["env"])


def test_deploy_regime_flags_differ_and_refusals(tmp_path):
    import ut_gates as UG
    prod = {"serve_flags": T13_SERVE + ["--enable-prefix-caching"], "env": {"A": "1"}}
    rc, out, meta, spec = scaffold(tmp_path, "--env", "A=0", "--deploy-regime", json.dumps(prod), fw="vllm",
                                   target="vllm.model_executor.models.qwen3:Qwen3DecoderLayer", serve=T13_SERVE)
    assert rc == 0, out
    assert meta["native_envs"]["speed_baseline_serve_flags"] == prod["serve_flags"]
    rep = UG.Report()
    UG.check_regime_records(str(tmp_path / "task"), meta, rep)
    assert not rep.errors, rep.errors
    rc, out, _, _ = scaffold(tmp_path / "b", "--env", "A=0", "--deploy-regime", json.dumps(prod), "--speed-env",
                             "A=1", fw="vllm", target="vllm.model_executor.models.qwen3:Qwen3DecoderLayer",
                             serve=T13_SERVE)
    assert rc == 1 and "two production regimes" in out
    rc, out, _, _ = scaffold(tmp_path / "c", "--env", "A=0", "--deploy-regime",
                             json.dumps({"serve_flags": T13_SERVE, "env": {"A": "0"}}), fw="vllm",
                             target="vllm.model_executor.models.qwen3:Qwen3DecoderLayer", serve=T13_SERVE)
    assert rc == 1 and "nothing to record" in out
