"""CPU tests of the draft on a Qwen3-MoE-style layer (T2): softmax router without a correction bias
or router_logits_dtype, unquantized MoE, attention backend logged as ROCm's 'Overriding with X'."""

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

import contract_aliases as CA  # noqa: E402
import contract_draft as CD  # noqa: E402
import contract_stage as CS  # noqa: E402
from test_contract_draft import _rowmajor  # noqa: E402

HID, E, TOPK, INTER, HQ, HKV, HD = 2048, 128, 8, 768, 8, 1, 128

SRC = '''
class GateLinear:
    def __init__(self, *a, **k): pass

class FusedMoEFactory:
    def __init__(self, *a, **k): pass

class SparseMoeBlock:
    def __init__(self, config, prefix=""):
        self.gate = GateLinear(config.hidden_size, config.num_experts, prefix=f"{prefix}.gate")
        self.experts = FusedMoEFactory(gate=self.gate, num_experts=config.num_experts,
                                       top_k=config.num_experts_per_tok, hidden_size=config.hidden_size,
                                       intermediate_size=config.moe_intermediate_size,
                                       renormalize=config.norm_topk_prob, prefix=f"{prefix}.experts")

class Layer:
    def __init__(self, config):
        self.mlp = SparseMoeBlock(config)
'''

LOG = [
    "(Worker_TP0 pid=1) INFO 11-16 07:32:00 [cuda_communicator.py:353] Using ['CUSTOM', 'PYNCCL'] all-reduce "
    "backends (in dispatch order) for group 'tp:0' out of potential backends: ['QUICK_REDUCE', 'CUSTOM', 'PYNCCL'].",
    "(Worker_TP0 pid=1) INFO 11-16 07:32:03 [rocm.py:894] Found incompatible backend(s) [TURBOQUANT] with "
    "AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'TRITON_ATTN'].",
    "(Worker_TP0 pid=1) INFO 11-16 07:32:03 [unquantized.py:365] Using TRITON Unquantized MoE backend out of "
    "potential backends: ['ROCm AITER', 'TRITON', 'BATCHED_TRITON'].",
]


class QwenMoeDraftTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)

    def _task(self, *, bias=False, logits_kw=None):
        d = self.d
        os.makedirs(os.path.join(d, "src", "pkg"))
        src = SRC if logits_kw is None else SRC.replace(
            "renormalize=config.norm_topk_prob,", f"renormalize=config.norm_topk_prob, router_logits_dtype={logits_kw},")
        open(os.path.join(d, "src", "pkg", "toy.py"), "w").write(src)
        os.makedirs(os.path.join(d, "model"))
        json.dump({"hidden_size": HID, "num_experts": E, "num_experts_per_tok": TOPK, "moe_intermediate_size": INTER,
                   "norm_topk_prob": True, "num_attention_heads": 4 * HQ, "num_key_value_heads": 4 * HKV,
                   "head_dim": HD, "rms_norm_eps": 1e-6, "torch_dtype": "bfloat16"},
                  open(os.path.join(d, "model", "config.json"), "w"))
        ev = os.path.join(d, "eval")
        t = os.path.join(ev, "layers", "toy_task")
        os.makedirs(os.path.join(t, "layer_weights"))
        params = {"input_layernorm.weight": ([HID], "bfloat16"), "post_attention_layernorm.weight": ([HID], "bfloat16"),
                  "self_attn.qkv_proj.weight": ([(HQ + 2 * HKV) * HD, HID], "bfloat16"),
                  "self_attn.o_proj.weight": ([HID, HQ * HD], "bfloat16"),
                  "mlp.gate.weight": ([E, HID], "bfloat16"),
                  "mlp.experts.w13_weight": ([E, 2 * INTER // 4, HID], "bfloat16"),
                  "mlp.experts.w2_weight": ([E, HID, INTER // 4], "bfloat16")}
        if bias:
            params["mlp.gate.e_score_correction_bias"] = ([E], "float32")
        json.dump({"params": {n: [s, dt, _rowmajor(s)] for n, (s, dt) in params.items()}},
                  open(os.path.join(t, "layer_weights", "rank0.json"), "w"))
        json.dump({"tp": 4, "gfx": "gfx942", "model_path": os.path.join(d, "model"), "widths": [1],
                   "target_callable": "pkg.toy:Layer.forward",
                   "regime": {"env": {}, "serve_flags": ["--tensor-parallel-size", "4"], "kv_cache_dtype": "auto"},
                   "compare": {"form": "decoder_residual", "router": {"module": "mlp.gate", "topk": TOPK,
                                                                    "scoring": "softmax", "bias": None}}},
                  open(os.path.join(t, "meta.json"), "w"))
        cap = os.path.join(ev, "capture", "toy_task")
        os.makedirs(cap)
        open(os.path.join(cap, "server.log"), "w").write("\n".join(LOG) + "\n")
        with mock.patch.dict(os.environ, {"MK_VLLM_SRC": os.path.join(d, "src")}):
            return t, CD.collect_facts(t)

    def test_rocm_overriding_line_names_the_attention_backend(self):
        t, f = self._task()
        self.assertEqual(f["attn_raw"], "ROCM_ATTN")
        self.assertEqual(f["attn_backend_path"], "vllm/ROCM_ATTN")
        # inspect's backend lines (what the architect reads) carry it too
        self.assertTrue(any("Overriding with ROCM_ATTN" in x for x in CS._backend_lines(t)["lines"]))

    def test_router_logits_dtype_defaults_to_the_model_dtype(self):
        _, f = self._task()
        self.assertEqual(f["router_logits_dtype"], "bf16")
        _, f2 = (self.setUp(), self._task(logits_kw="torch.float32"))[1]
        self.assertEqual(f2["router_logits_dtype"], "fp32")

    def test_router_weights_follow_the_table_and_no_phantom_bias(self):
        _, f = self._task()
        stages, _, report = CD.build_stages(f)
        router = next(s for s in stages if s["id"] == "router")
        experts = next(s for s in stages if s["id"] == "experts_ar")
        self.assertNotIn("mlp.gate.e_score_correction_bias", router["weights"])
        self.assertEqual(next(o for o in router["outputs"] if o["name"] == "topk_weights")["dtype"], "fp32")
        self.assertEqual(next(i for i in experts["inputs"] if i["name"] == "topk_weights")["dtype"], "fp32")
        ok, why = CS._template_derives(router, router["template"], [1])
        self.assertTrue(ok, why)

    def test_bias_kept_when_the_layer_has_one(self):
        names = ["mlp.gate.weight", "mlp.gate.e_score_correction_bias"]
        self.assertEqual(CA.expand_weight_list(names, names), names)
        self.assertEqual(CA.expand_weight_list(names, ["mlp.gate.weight"]), ["mlp.gate.weight"])


if __name__ == "__main__":
    unittest.main()
