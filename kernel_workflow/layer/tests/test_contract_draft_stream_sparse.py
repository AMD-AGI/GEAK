"""CPU tests of the T6c Contract draft for a stream-mixing residual layer with a low-rank sparse attention and a
hash-routed / clamped MoE (DeepSeek-V4-shaped; no model name in the code under test):

* a synthetic task (weight index after the DSv4 hca / csa / swa / hash loaded formats, a capture summary with
  the per-boundary call counts, a toy model source) drafts hc_attn, attn, hc_ffn, router, the shared expert
  stages and experts_ar, with no input_norm / post_norm (those norms are folded into the fused stream call);
* the hash variant's router has an input_ids port, the attention variants select their weights / natives;
* the attention stage is kv: true with a kv_write_skip naming every recorded cache (kv_write_keep passes);
* the generic stub ref_stages.py (CHECKS at the captured boundaries with call=, LAYER over the output arity);
* the 4 real frozen DSv4 tasks (T6/b_gpu/r3, read-only) draft the same cut and their native sources resolve.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, _HERE)

import contract_draft as CD  # noqa: E402
import contract_stage as CS  # noqa: E402
from test_contract_draft import _rowmajor  # noqa: E402

H, HC, E, TOPK, TP = 4096, 4, 256, 6, 4

SRC = '''
class GateLinear:
    def __init__(self, *a, **k): pass

class FusedMoEFactory:
    def __init__(self, *a, **k): pass

class RMSNorm:
    def __init__(self, *a, **k): pass

class Attn:
    def __init__(self, config, prefix=""):
        self.attn_sink = None

class Mlp:
    def __init__(self, hidden_size, swiglu_limit=None, prefix=""): pass

class MoE:
    def __init__(self, config, prefix=""):
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.swiglu_limit = config.swiglu_limit
        self.scoring_func = getattr(config, "scoring_func", "sqrtsoftplus")
        self.gate = GateLinear(config.hidden_size, config.n_routed_experts)
        self.shared_experts = Mlp(hidden_size=config.hidden_size, swiglu_limit=self.swiglu_limit)
        self.experts = FusedMoEFactory(gate=self.gate, scoring_func=self.scoring_func,
                                       routed_scaling_factor=self.routed_scaling_factor,
                                       swiglu_limit=self.swiglu_limit, renormalize=config.norm_topk_prob)

class Layer:
    def __init__(self, config, prefix=""):
        self.attn = Attn(config)
        self.ffn = MoE(config)
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
'''

LOG = [
    "(Worker pid=1) INFO 11-16 16:09:44 [cuda_communicator.py:353] Using ['AITER_CUSTOM', 'PYNCCL'] all-reduce "
    "backends (in dispatch order) for group 'tp:0' out of potential backends: ['QUICK_REDUCE', 'AITER_CUSTOM'].",
    "(Worker_TP0 pid=1) INFO 11-16 16:09:48 [attention.py:122] Using DeepSeek's fp8_ds_mla KV cache format.",
    "(Worker_TP0 pid=1) INFO 11-16 16:09:48 [mxfp4.py:827] Using 'TRITON_UNFUSED' Mxfp4 MoE backend.",
]

F8 = "float8_e4m3fnuz"


def _params(kind):
    """The loaded-format weight index of one layer kind (shapes / dtypes of the T6b r3 captures, rank 0)."""
    p = {f"hc_{s}_fn": ([24, HC * H], "float32") for s in ("attn", "ffn")}
    p.update({f"hc_{s}_base": ([24], "float32") for s in ("attn", "ffn")})
    p.update({f"hc_{s}_scale": ([3], "float32") for s in ("attn", "ffn")})
    p.update({
        "attn.attn_sink": ([16], "float32"), "attn._wqa_wkv_scale": ([12, 32], "float32"),
        "attn._wo_b_scale": ([32, 16], "float32"), "attn.fused_wqa_wkv.weight": ([1536, H], F8),
        "attn.q_norm.weight": ([1024], "bfloat16"), "attn.wq_b.weight": ([8192, 1024], F8),
        "attn.wq_b.weight_scale_inv": ([64, 8], "float32"), "attn.kv_norm.weight": ([512], "bfloat16"),
        "attn.wo_a.weight": ([2048, H], F8), "attn.wo_a.weight_scale_inv": ([16, 32], "float32"),
        "attn.wo_b.weight": ([H, 2048], F8),
        "ffn.gate.weight": ([E, H], "bfloat16"),
        "ffn.shared_experts._gateup_scale": ([8, 32], "float32"),
        "ffn.shared_experts.gate_up_proj.weight": ([1024, H], F8),
        "ffn.shared_experts.down_proj.weight": ([H, 512], F8),
        "ffn.shared_experts.down_proj.weight_scale_inv": ([32, 4], "float32"),
        "attn_norm.weight": ([H], "bfloat16"), "ffn_norm.weight": ([H], "bfloat16"),
    })
    if kind in ("hca", "csa", "csa_hash"):
        p.update({"attn.compressor.ape": ([128, 512], "float32"),
                  "attn.compressor.fused_wkv_wgate.weight": ([1024, H], "bfloat16"),
                  "attn.compressor.norm.weight": ([512], "bfloat16")})
    if kind in ("csa", "csa_hash"):
        p.update({"attn.indexer.wq_b.weight": ([8192, 1024], F8),
                  "attn.indexer.wq_b.weight_scale_inv": ([64, 8], "float32"),
                  "attn.indexer.weights_proj.weight": ([64, H], "bfloat16"),
                  "attn.indexer.compressor.ape": ([4, 256], "float32"),
                  "attn.indexer.compressor.fused_wkv_wgate.weight": ([512, H], "bfloat16"),
                  "attn.indexer.compressor.norm.weight": ([128], "bfloat16")})
    if kind.endswith("hash"):
        p["ffn.gate.tid2eid"] = ([129280, TOPK], "int32")
    else:
        p["ffn.gate.e_score_correction_bias"] = ([E], "float32")
    return p


DEEP = {
    "ffn.experts.routed_experts|quant_method.moe_quant_config._w1.scale.b_mx_scale.storage.data":
        ([E, 128, 1024], "uint8"),
    "ffn.experts.routed_experts|quant_method.moe_quant_config._w2.scale.b_mx_scale.storage.data":
        ([E, 16, H], "uint8"),
    "ffn.experts.routed_experts|w13_weight.storage.data": ([E, 2048, 1024], "uint8"),
    "ffn.experts.routed_experts|w2_weight.storage.data": ([E, 256, H], "uint8"),
}
CAPTURED = ["attn", "ffn", "attn_norm", "ffn_norm", "mhc_pre", "mhc_post", "mhc_fused_post_pre"]
HC_OUT = ["(1, 4, 4096):bfloat16", "(1, 4, 1):float32", "(1, 4, 4):float32", "(1, 4096):bfloat16"]


def _summary(hc_calls=2, norm_calls=0):
    return {"layer": "pkg.toy:Layer", "layer_index": 3, "n_steps": 21, "boundaries": CAPTURED, "skipped": 0,
            "first_step": {
                "args": ["(1, 4096):bfloat16", "(1,):int64", "(1,):int32", "(1, 4, 1):float32",
                         "(1, 4, 4):float32", "(1, 4, 4096):bfloat16"],
                "out": ["(1, 4096):bfloat16", "(1, 4, 4096):bfloat16", "(1, 4, 1):float32", "(1, 4, 4):float32"],
                "boundaries": {"attn": ["(1, 4096):bfloat16"], "ffn": ["(1, 4096):bfloat16"],
                               "attn_norm": [["(1, 4096):bfloat16"]] * norm_calls,
                               "ffn_norm": [["(1, 4096):bfloat16"]] * norm_calls,
                               "mhc_pre": [], "mhc_post": [], "mhc_fused_post_pre": [HC_OUT] * hc_calls}}}


IO = {"args": [{"name": "x", "index": 0, "role": "carried", "out": 0},
               {"name": "positions", "index": 1, "role": "context", "sub": "positions"},
               {"name": "input_ids", "index": 2, "role": "context", "sub": "ids"},
               {"name": "post_mix", "index": 3, "role": "carried", "out": 2},
               {"name": "res_mix", "index": 4, "role": "carried", "out": 3},
               {"name": "residual", "index": 5, "role": "carried", "out": 1}],
      "outputs": [{"arg": 0}, {"arg": 5}, {"arg": 3}, {"arg": 4}]}


def make_task(root, kind="hca", *, hc_calls=2, norm_calls=0, kv_extra=None):
    """A synthetic frozen task of one DSv4-shaped kind under ``root``; returns its path."""
    os.makedirs(os.path.join(root, "src", "pkg"), exist_ok=True)
    open(os.path.join(root, "src", "pkg", "__init__.py"), "w").close()
    open(os.path.join(root, "src", "pkg", "toy.py"), "w").write(SRC)
    os.makedirs(os.path.join(root, "model"), exist_ok=True)
    ratios = {"swa_hash": 0, "hca": 128, "csa": 4, "csa_hash": 4}
    json.dump({"hidden_size": H, "hc_mult": HC, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6, "n_routed_experts": E,
               "num_experts_per_tok": TOPK, "moe_intermediate_size": 2048, "n_shared_experts": 1,
               "scoring_func": "sqrtsoftplus", "routed_scaling_factor": 1.5, "swiglu_limit": 10.0,
               "norm_topk_prob": True, "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
               "qk_rope_head_dim": 64, "q_lora_rank": 1024, "o_groups": 8, "index_topk": 512,
               "compress_ratios": [0, 0, 4, ratios[kind]], "rms_norm_eps": 1e-6, "torch_dtype": "bfloat16",
               "model_type": "toy_stream", "quantization_config": {"quant_method": "fp8",
                                                                   "weight_block_size": [128, 128]}},
              open(os.path.join(root, "model", "config.json"), "w"))
    ev = os.path.join(root, "eval")
    t = os.path.join(ev, "layers", f"toy_{kind}_task")
    os.makedirs(os.path.join(t, "layer_weights"), exist_ok=True)
    os.makedirs(os.path.join(t, "reference_io"), exist_ok=True)
    params = _params(kind)
    json.dump({"params": {n: [s, d, _rowmajor(s)] for n, (s, d) in params.items()},
               "buffers": {"attn.rotary_emb.cos_sin_cache": [[1 << 20, 64], "float32", [64, 1]]},
               "attrs": {"attn.kv_cache": [[0], "bfloat16", [1]]},
               "deep": {n: [s, d, _rowmajor(s)] for n, (s, d) in DEEP.items()}},
              open(os.path.join(t, "layer_weights", "rank0.json"), "w"))
    json.dump({"tp": TP, "gfx": "gfx942", "model_path": os.path.join(root, "model"), "widths": [1],
               "layer_kind": kind, "representative_index": 3, "target_callable": "pkg.toy:Layer.forward",
               "regime": {"env": {"VLLM_ROCM_USE_AITER": "1"}, "kv_cache_dtype": "fp8",
                          "serve_flags": ["--tensor-parallel-size", "4"]},
               "stage_boundaries_captured": CAPTURED, "io": IO},
              open(os.path.join(t, "meta.json"), "w"))
    json.dump(_summary(hc_calls, norm_calls), open(os.path.join(t, "reference_io", "rank0.json"), "w"))
    if kv_extra is not None:
        import torch
        torch.save({"framework": {}, "steps": [{"args": [], "out": [], "extra": kv_extra}]},
                   os.path.join(t, "reference_io", "rank0.pt"))
    cap = os.path.join(ev, "capture", f"toy_{kind}_task")
    os.makedirs(cap, exist_ok=True)
    open(os.path.join(cap, "server.log"), "w").write("\n".join(LOG) + "\n")
    return t


KV3 = {"kv_caches": [
    {"key": "model.layers.3.attn", "path": "attn", "spec": {"cache_dtype_str": "fp8_ds_mla"},
     "kv_cache_shape": [100, 2, 584], "kv_cache_dtype": "torch.uint8", "block_size": 256, "tokens_per_entry": 128,
     "window": None},
    {"key": "model.layers.3.attn.swa_cache", "path": "attn.swa_cache_layer", "spec": {"cache_dtype_str": "fp8_ds_mla"},
     "kv_cache_shape": [100, 64, 584], "kv_cache_dtype": "torch.uint8", "block_size": 64, "tokens_per_entry": 1,
     "window": 128},
    {"key": "model.layers.3.attn.compressor.state_cache", "path": "attn.compressor.state_cache", "spec": {},
     "kv_cache_shape": [100, 8, 1024], "kv_cache_dtype": "torch.float32", "block_size": 8, "tokens_per_entry": 1,
     "window": 128}]}
LEGACY = {"layer_name": "model.layers.1.attn.swa_cache", "attn_module": "attn.swa_cache_layer",
          "kv_cache_shape": [100, 64, 584], "kv_cache_dtype": "torch.uint8", "kv_block_dim": 0, "block_size": 64,
          "window": 128, "kv_window": []}


class _Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        p = mock.patch.dict(os.environ, {"MK_VLLM_SRC": os.path.join(self.d, "src")})
        p.start()
        self.addCleanup(p.stop)
        self.n = 0

    def facts(self, kind="hca", **kw):
        self.n += 1
        t = make_task(os.path.join(self.d, f"t{self.n}"), kind, **kw)
        with mock.patch.dict(os.environ, {"MK_VLLM_SRC": os.path.join(self.d, f"t{self.n}", "src")}):
            return t, CD.collect_facts(t)

    def stages(self, kind="hca", **kw):
        _, f = self.facts(kind, **kw)
        stages, checks, report = CD.build_stages(f)
        return f, stages, checks, report


CUT = ["hc_attn", "attn", "hc_ffn", "router", "shared_gate_up", "shared_down", "experts_ar"]


class StreamSparseDraftTest(_Base):
    def test_cut_and_no_norm_stages(self):
        f, stages, checks, report = self.stages("hca")
        self.assertEqual(report["recipes"], ["hc_stream_attn", "attn_sparse_latent", "hc_stream_ffn", "moe_routed"])
        self.assertEqual([s["id"] for s in stages], CUT)
        # the norms ran 0 times (folded into the fused stream call): no input_norm / post_norm stage
        self.assertFalse(f["has_input_layernorm"])
        self.assertFalse(f["has_post_layernorm"])
        self.assertEqual(f["norms_folded"], ["input_layernorm", "post_attention_layernorm"])
        self.assertEqual(f["boundary_calls"]["mhc_fused_post_pre"], 2)
        self.assertEqual({c["name"]: (c["stages"], c.get("call", 0)) for c in checks}, {
            "hc_attn": (["hc_attn"], 0), "self_attn": (["attn"], 0), "hc_ffn": (["hc_ffn"], 1),
            "mlp": (["router", "shared_gate_up", "shared_down", "experts_ar"], 0)})
        # every stage is covered by a check
        self.assertEqual({s for c in checks for s in c["stages"]}, set(CUT))

    def test_ports_chain(self):
        _, stages, _, _ = self.stages("hca")
        by = {s["id"]: s for s in stages}
        self.assertEqual([x["name"] for x in by["hc_attn"]["inputs"]], ["x", "residual", "post_mix", "res_mix"])
        self.assertEqual([x["name"] for x in by["hc_attn"]["outputs"]], ["residual1", "post_mix1", "res_mix1", "ln1_out"])
        self.assertEqual(by["hc_attn"]["inputs"][1]["shape"], "[w,4,4096]")
        self.assertEqual([x["name"] for x in by["attn"]["inputs"]], ["positions", "ln1_out"])
        self.assertEqual([x["name"] for x in by["hc_ffn"]["inputs"]], ["attn_out", "residual1", "post_mix1", "res_mix1"])
        self.assertEqual([x["name"] for x in by["hc_ffn"]["outputs"]], ["residual2", "post_mix2", "res_mix2", "ln2_out"])
        self.assertEqual(by["hc_attn"]["weights"], ["hc_attn_fn", "hc_attn_base", "hc_attn_scale", "attn_norm.weight"])
        self.assertEqual(by["hc_ffn"]["weights"], ["hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "ffn_norm.weight"])
        edges = CS.name_edges(stages)
        self.assertEqual(edges[("hc_ffn", "residual1")], ("hc_attn", "residual1"))
        self.assertEqual(edges[("router", "ln2_out")], ("hc_ffn", "ln2_out"))
        self.assertEqual(edges[("experts_ar", "shared_out")], ("shared_down", "shared_out"))
        self.assertEqual(by["attn"]["tp"], TP)
        self.assertEqual(by["experts_ar"]["tp"], TP)

    def test_router_variants(self):
        _, stages, _, _ = self.stages("hca")
        r = next(s for s in stages if s["id"] == "router")
        self.assertEqual([x["name"] for x in r["inputs"]], ["ln2_out"])
        self.assertEqual(r["weights"], ["ffn.gate.weight", "ffn.gate.e_score_correction_bias"])
        _, stages, _, _ = self.stages("swa_hash")
        r = next(s for s in stages if s["id"] == "router")
        self.assertEqual([x["name"] for x in r["inputs"]], ["ln2_out", "input_ids"])
        self.assertEqual(r["inputs"][1]["dtype"], "int32")
        self.assertEqual(r["inputs"][1].get("draw"), "keep")
        self.assertEqual(r["weights"], ["ffn.gate.weight", "ffn.gate.tid2eid"])
        # OT-A2: the hash router requests router_topk's table selection on the (now mapped) MoE backend table
        t = r["template"]
        self.assertEqual((t["op"], t["backend"], t["weight"]), ("router_topk", "vllm/triton_unfused_mxfp4_moe",
                                                                "mlp.router"))
        self.assertTrue(t["resolve_ok"], t)
        self.assertEqual((t["deploy"]["hash_routing"], t["deploy"]["hash_table_dtype"]), (True, "int32"))
        self.assertEqual((t["op_params"]["selection"], t["op_params"]["table_fmt"], t["op_params"]["id_order"]),
                         ("table", "int32", "table"))

    def test_attention_variants(self):
        want = {"swa_hash": (False, False), "hca": (True, False), "csa": (True, True), "csa_hash": (True, True)}
        for kind, (comp, idx) in want.items():
            with self.subTest(kind=kind):
                f, stages, _, report = self.stages(kind)
                self.assertEqual([s["id"] for s in stages], CUT)
                a = next(s for s in stages if s["id"] == "attn")
                self.assertEqual((f["has_compressor"], f["has_indexer"]), (comp, idx))
                self.assertEqual(any(".compressor." in w for w in a["weights"]), comp)
                self.assertEqual(any(".indexer." in w for w in a["weights"]), idx)
                self.assertIn("attn.fused_wqa_wkv.weight", a["weights"])
                self.assertIn("attn._wqa_wkv_scale", a["weights"])
                self.assertIn("attn.rotary_emb.cos_sin_cache", a["weights"])
                self.assertNotIn("attn.kv_cache", a["weights"])               # a runtime attr, not a weight
                st = next(r for r in CD.list_recipes() if r["id"] == "attn_sparse_latent")
                var = next(s for s in st["stages"] if CD._when(f, s["when"]))
                ops = {f"{b}:{o}" for _, b, o in CD.native_specs(var, f)}
                self.assertIn("rocm_sparse_mla_dsv4:sparse_mla_decode", ops)
                self.assertEqual("dsv4_compressor_indexer:compress" in ops, comp)
                self.assertEqual("dsv4_compressor_indexer:index_topk" in ops, idx)
                if idx:
                    self.assertIn("index_sets", a["note"])
                    self.assertIn("unordered index set", a["note"])

    def test_attention_kv_write_skip(self):
        _, stages, _, _ = self.stages("hca", kv_extra=KV3)
        a = next(s for s in stages if s["id"] == "attn")
        self.assertTrue(a["kv"])
        self.assertNotIn("kv_write", a)
        for c in ("attn (fp8_ds_mla", "attn.swa_cache (fp8_ds_mla", "attn.compressor.state_cache (float32",
                  "one entry per 128 tokens", "sequence cases"):
            self.assertIn(c, a["kv_write_skip"])
        self.assertEqual(CS.kv_write_keep_problems([a]), [])

    def test_kv_cache_facts_both_formats(self):
        f = self.facts("hca", kv_extra=KV3)[1]
        self.assertEqual(f["kv_cache_count"], 3)
        self.assertEqual(f["kv_caches"][0]["record_fmt"], "fp8_ds_mla")
        self.assertEqual(f["kv_caches"][2]["page_shape"], [8, 1024])
        # legacy single-cache record: one entry, and the legacy geometry facts are unchanged
        f = self.facts("swa_hash", kv_extra=LEGACY)[1]
        self.assertEqual(f["kv_cache_count"], 1)
        self.assertEqual(f["kv_caches"][0]["key"], "model.layers.1.attn.swa_cache")
        self.assertEqual(f["kv_cache_shape"], [100, 64, 584])
        self.assertEqual(f["kv_block_size"], 64)
        self.assertIn("attn.swa_cache (uint8, page [64, 584]", f["kv_cache_list"])

    def test_moe_facts_and_shared_repack(self):
        f, stages, _, report = self.stages("csa")
        self.assertEqual(f["moe_act_limit"], 10.0)
        self.assertEqual(f["moe_routed_scaling_factor"], 1.5)
        self.assertEqual(f["moe_knowledge_backend"], "triton_unfused_mxfp4_moe")
        self.assertTrue(f["shared_gate_up_repacked"])
        self.assertEqual(f["shared_gate_up_scale"], "ffn.shared_experts._gateup_scale")
        by = {s["id"]: s for s in stages}
        self.assertEqual(by["shared_gate_up"]["weights"],
                         ["ffn.shared_experts.gate_up_proj.weight", "ffn.shared_experts._gateup_scale"])
        # OT-A1: the repacked variant requests the B-preshuffled linear table; its scale is the moved one (named by
        # the fact shared_gate_up_scale), the shuffle comes from the repack fallback (no tensor_attrs recorded here)
        t = by["shared_gate_up"]["template"]
        self.assertEqual((t["op"], t["backend"]), ("linear", "vllm/fp8_bpreshuffle_linear"))
        self.assertEqual({k: t["deploy"].get(k) for k in ("w_shuffled", "scale_attr", "scale_shape", "scale_stride",
                                                          "scale_dtype", "weight_dtype", "act_limit")},
                         {"w_shuffled": True, "scale_attr": "_gateup_scale", "scale_shape": [8, 32],
                          "scale_stride": [32, 1], "scale_dtype": "fp32", "weight_dtype": "fp8_e4m3fnuz",
                          "act_limit": 10.0})
        self.assertEqual(t["op_params"]["w_scale_attr"], "_gateup_scale")
        # fix round (review F3): the clamp limit is the keyword the shared expert's constructor call receives
        # (self.shared_experts = Mlp(..., swiglu_limit=self.swiglu_limit), self.swiglu_limit = config.swiglu_limit)
        self.assertEqual(t["deploy_sources"]["act_limit"], "model_sub_ctor_kw")
        self.assertFalse(any(n.get("stage") == "shared_gate_up" and "post-load repack" in " ".join(n["unverified"])
                             for n in report["resolve_notes"]))
        # the toy model source assigns no act_fn: the epilogue is reported missing, never guessed
        note = next(n for n in report["resolve_notes"] if n.get("stage") == "shared_gate_up")
        self.assertIn("epilogue_act", note["missing"])
        self.assertFalse(t["resolve_ok"])
        self.assertEqual(by["shared_down"]["weights"], ["ffn.shared_experts.down_proj.weight",
                                                        "ffn.shared_experts.down_proj.weight_scale_inv"])
        self.assertEqual(sorted(by["experts_ar"]["weights"]), sorted(DEEP))
        self.assertEqual([x["name"] for x in by["experts_ar"]["inputs"]][-1], "shared_out")
        # router / experts natives are the knowledge ops of the MoE backend's table (native_fallback), also now
        # that the backend is mapped for the templates (OT integration: the ref draft reads their ref block)
        self.assertEqual(f["moe_backend"], "triton_unfused_mxfp4_moe")
        rec = next(r for r in CD.list_recipes() if r["id"] == "moe_routed")
        rt = next(s for s in rec["stages"] if s["id"] == "router" and CD._when(f, s["when"]))
        self.assertEqual(CD.native_specs(rt, f), [("native", "triton_unfused_mxfp4_moe", "router")])
        ex = next(s for s in rec["stages"] if s["id"] == "experts_ar" and CD._when(f, s["when"]))
        self.assertEqual(CD.native_specs(ex, f), [("native", "triton_unfused_mxfp4_moe", "experts"),
                                                  ("native_ar", "tp_all_reduce", "all_reduce")])
        # OT-A3: experts_ar requests moe_experts with the backend op's tensors in the template's order
        t = by["experts_ar"]["template"]
        self.assertEqual((t["op"], t["backend"]), ("moe_experts", "vllm/triton_unfused_mxfp4_moe"))
        self.assertEqual([w.rsplit("|", 1)[1] for w in by["experts_ar"]["weights"]],
                         ["w13_weight.storage.data", "quant_method.moe_quant_config._w1.scale.b_mx_scale.storage.data",
                          "w2_weight.storage.data", "quant_method.moe_quant_config._w2.scale.b_mx_scale.storage.data"])

    def test_unfused_or_single_call_not_drafted(self):
        # the fused stream boundary called once (or not recorded): the hc recipes do not match
        _, stages, _, report = self.stages("hca", hc_calls=1)
        self.assertNotIn("hc_attn", [s["id"] for s in stages])
        self.assertTrue(any(s["id"] == "hc_stream_attn" and "called 1 times" in s["reason"] for s in report["skipped"]))

    def test_norms_that_ran_keep_their_stages(self):
        f, _, _, _ = self.stages("hca", norm_calls=1)
        self.assertTrue(f["has_input_layernorm"])
        self.assertTrue(f["has_post_layernorm"])

    def test_draft_writes_stub_refs(self):
        t, f = self.facts("csa_hash", kv_extra=KV3)
        out = os.path.join(self.d, "contract")
        with mock.patch.dict(os.environ, {"MK_VLLM_SRC": os.path.join(self.d, f"t{self.n}", "src")}):
            r = CD.draft(t, out)
        self.assertTrue(r["ok"], r["report"]["problems"])
        self.assertEqual(r["n_stages"], 7)
        rep = json.load(open(os.path.join(out, "draft_report.json")))
        self.assertNotIn("stub_notes", rep)
        text = open(os.path.join(out, "ref_stages.py")).read()
        ns = {"__file__": os.path.join(out, "ref_stages.py")}
        sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
        try:
            exec(compile(text, "ref_stages.py", "exec"), ns)
        finally:
            sys.path.pop(0)
        self.assertEqual(set(ns["CHECKS"]), {"hc_attn", "self_attn", "hc_ffn", "mlp"})
        self.assertEqual(ns["CHECKS"]["mlp"]["stages"], ["router", "shared_gate_up", "shared_down", "experts_ar"])
        self.assertEqual(ns["LAYER_OUTPUTS"], ["x", "residual", "post_mix", "res_mix"])
        self.assertEqual(ns["HC_MULT"], 4)
        self.assertEqual(ns["ACT_LIMIT"], 10.0)
        self.assertEqual(len(ns["KV_CACHES"]), 3)
        self.assertIn("S.boundary(r, i, 'mhc_fused_post_pre', call=1)", text)
        self.assertIn("S.boundary(r, i, 'attn', call=0)", text)
        self.assertIn("S.boundary(r, i, 'ffn', call=0)", text)
        self.assertNotIn("qkv_proj", text)                               # not the GQA seed
        for sid in CUT:
            self.assertTrue(callable(ns[sid]), sid)
        with self.assertRaises(NotImplementedError) as cm:
            ns["router"](None, None, {})
        self.assertIn("L.topk_route(fixed_ids=)", str(cm.exception))
        with self.assertRaises(NotImplementedError) as cm:
            ns["attn"](None, None, {}, {})
        self.assertIn("L.indexer_scores", str(cm.exception))

    def test_stub_refs_show_the_kv_stage_its_caches(self):
        """T6c fixer: the kv stage's stub takes ``caches`` and documents the multi-cache entry fields;
        its check skeleton builds them with layer_capture.kv_entries before composing."""
        import inspect
        t, f = self.facts("csa_hash", kv_extra=KV3)
        out = os.path.join(self.d, "contract")
        with mock.patch.dict(os.environ, {"MK_VLLM_SRC": os.path.join(self.d, f"t{self.n}", "src")}):
            r = CD.draft(t, out)
        self.assertTrue(r["ok"], r["report"]["problems"])
        text = open(os.path.join(out, "ref_stages.py")).read()
        ns = {"__file__": os.path.join(out, "ref_stages.py")}
        sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
        try:
            exec(compile(text, "ref_stages.py", "exec"), ns)
        finally:
            sys.path.pop(0)
        self.assertEqual(list(inspect.signature(ns["attn"]).parameters), ["positions", "ln1_out", "caches", "W"])
        self.assertEqual(list(inspect.signature(ns["router"]).parameters)[-1], "W")
        self.assertNotIn("caches", inspect.signature(ns["router"]).parameters)
        doc = ns["attn"].__doc__
        for key in ("LC.kv_entries(S.extra(r, i))", "entries_per_block", "tokens_per_entry", "first_block",
                    "AFTER this step's write"):
            self.assertIn(key, doc)
        seen = []

        class S:
            tp = 1

            def boundary(self, r, i, name, call=0):
                return {"args": [], "kwargs": {}, "out": []}

            def extra(self, r, i):
                seen.append((r, i))
                return {"kv_caches": [{"key": "k", "path": "attn.swa_cache_layer"}]}
        with self.assertRaises(NotImplementedError):
            ns["CHECKS"]["self_attn"]["run"](S(), 0)
        self.assertEqual(seen, [(0, 0)])                   # caches built from the step's extra
        with self.assertRaises(NotImplementedError):
            ns["CHECKS"]["mlp"]["run"](S(), 0)
        self.assertEqual(seen, [(0, 0)])                   # a check without a kv stage does not read them


_DEV = os.environ.get("MK_DEV_DATA", "")   # dev-only data root (replaces <dev>); tests needing it skip when unset
R3 = os.path.join(_DEV, "fc_test_v3/T6/b_gpu/r3/layers")
KINDS = ("swa_hash", "hca", "csa_hash", "csa")


def _r3(kind):
    return os.path.join(R3, f"DeepSeek-V4-Flash_{kind}_tp4_task")


@unittest.skipUnless(bool(_DEV) and all(os.path.isfile(os.path.join(_r3(k), "meta.json")) for k in KINDS),
                     "T6b r3 DSv4 frozen tasks not on disk (MK_DEV_DATA)")
class RealDsv4TasksTest(unittest.TestCase):
    """The 4 frozen DSv4 tasks (read-only): the draft writes into a temp dir only."""

    def test_real_drafts(self):
        for kind in KINDS:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as out:
                r = CD.draft(_r3(kind), out)
                self.assertTrue(r["ok"], r["report"]["problems"])
                st = json.load(open(os.path.join(out, "stages.json")))
                ids = [s["id"] for s in st["stages"]]
                self.assertEqual(ids, CUT)
                by = {s["id"]: s for s in st["stages"]}
                hash_ = kind.endswith("hash")
                self.assertEqual([x["name"] for x in by["router"]["inputs"]],
                                 ["ln2_out", "input_ids"] if hash_ else ["ln2_out"])
                self.assertEqual("ffn.gate.tid2eid" in by["router"]["weights"], hash_)
                self.assertTrue(by["attn"]["kv"])
                self.assertIn("attn.swa_cache", by["attn"]["kv_write_skip"])
                self.assertEqual(CS.kv_write_keep_problems(st["stages"]), [])
                self.assertEqual("attn.compressor.ape" in by["attn"]["weights"], kind != "swa_hash")
                self.assertEqual("attn.indexer.weights_proj.weight" in by["attn"]["weights"], kind.startswith("csa"))
                # native_sources: every stage that names a native backend resolves to installed files
                ns = json.load(open(os.path.join(out, "native_sources.json")))
                rep = json.load(open(os.path.join(out, "draft_report.json")))
                self.assertEqual(rep.get("native_source_errors"), [], rep.get("native_source_errors"))
                self.assertEqual(set(ns), set(CUT))
                probs, _ = CS.native_sources_problems(out)
                self.assertEqual(probs, [])
                compile(open(os.path.join(out, "ref_stages.py")).read(), "ref_stages.py", "exec")


if __name__ == "__main__":
    unittest.main()
