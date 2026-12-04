"""CPU tests (M4 integration): the Contract draft's shared-expert linear stages and addend (V9), the
post-norm MoE identification and its router_topk / moe_experts requests (V12 / V13), the fused norm +
quant and the gated-residual norm tables (V5 / V10), and ir_rms_norm's per-head rule (V5). Every table
input either resolves from Freeze facts through deploy_map.json or is reported missing (never defaulted)."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from copy import deepcopy
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, _HERE)

import backend_table as BT  # noqa: E402
import contract_aliases as CA  # noqa: E402
import contract_draft as CD  # noqa: E402
from test_contract_draft import _rowmajor, _synthetic  # noqa: E402

SH_INTER = 1024


def _with_index(f, extra):
    """``f`` with ``extra`` weight-index entries ([shape, dtype(, stride)]) added everywhere."""
    for e in extra.values():
        if len(e) == 2:
            e.append(_rowmajor(e[0]))
    f["params"].update(extra)
    f["weight_index"].update(extra)
    f["all_names"] = list(f["weight_index"])
    f["weight_strides"] = {n: e[2] for n, e in f["weight_index"].items()}
    f["stride_source"] = {n: "index" for n in f["weight_index"]}
    return f


def _shared(gate=False, **over):
    """Facts of a synthetic MoE layer (mxfp4 routed experts) with a merged gate | up shared expert."""
    f = _synthetic("moe")
    H = f["hidden"]
    extra = {"mlp.shared_experts.gate_up_proj.weight": [[2 * SH_INTER, H], "bfloat16"],
             "mlp.shared_experts.down_proj.weight": [[H, SH_INTER], "bfloat16"]}
    if gate:
        extra["mlp.shared_expert_gate.weight"] = [[1, H], "bfloat16"]
    _with_index(f, extra)
    f["model_src"] = deepcopy(f["model_src"])
    f["model_src"]["attrs"].update({"mlp": "ToyMoE", "ToyMoE.shared_experts": "ToyMLP", "ToyMLP.act_fn": "SiluAndMul"})
    f["golden"] = dict(f["golden"], custom_ops=["all"])
    f.update(tp=1, has_shared_expert=True, has_shared_gate_up=True, has_shared_expert_gate=gate,
             shared_inter=SH_INTER, shared_weight_dtype="bf16", shared_linear_backend="unquantized_linear",
             shared_linear_backend_path="vllm/unquantized_linear", moe_routed_scaling_factor=1.0)
    f.update(over)
    return f


class SharedExpertsTest(unittest.TestCase):
    """V9: a layer with shared-expert weights drafts shared_gate_up / shared_down linear stages whose
    output is the experts stage's addend; a layer without them is drafted as before."""

    def test_shared_linear_stages_and_the_addend(self):
        stages, _, report = CD.build_stages(_shared())
        by = {s["id"]: s for s in stages}
        self.assertEqual([s["id"] for s in stages if s["id"] in ("router", "shared_gate_up", "shared_down",
                                                                    "shared_experts", "experts_ar")],
                         ["router", "shared_gate_up", "shared_down", "experts_ar"])
        gu, dn, ex = by["shared_gate_up"]["template"], by["shared_down"]["template"], by["experts_ar"]["template"]
        self.assertTrue(gu["resolve_ok"], report["resolve_notes"])
        self.assertEqual((gu["deploy"]["m"], gu["deploy"]["k"]), (2 * SH_INTER, 4096))
        self.assertEqual(gu["deploy"]["epilogue_act"], "silu")
        self.assertTrue(dn["resolve_ok"], report["resolve_notes"])
        self.assertEqual((dn["deploy"]["m"], dn["deploy"]["k"]), (4096, SH_INTER))
        self.assertNotIn("epilogue_act", dn["deploy"])
        self.assertEqual(by["shared_gate_up"]["outputs"][0]["shape"], f"[w,{SH_INTER}]")
        self.assertEqual(by["shared_gate_up"]["weights"], ["mlp.shared_experts.gate_up_proj.weight"])
        self.assertEqual(by["shared_down"]["weights"], ["mlp.shared_experts.down_proj.weight"])
        # the experts stage takes the shared output as its role-addend input
        ins = by["experts_ar"]["inputs"]
        self.assertEqual([i["name"] for i in ins], ["ln2_out", "topk_ids", "topk_weights", "shared_out"])
        self.assertEqual(ins[3].get("role"), "addend")
        self.assertIs(ex["deploy"]["shared_in_stage"], True)
        self.assertEqual(ex["deploy_sources"]["shared_in_stage"], "expr")
        self.assertEqual(ex["deploy"]["routed_scaling_factor"], 1.0)
        self.assertIs(ex["deploy"]["apply_routed_scale_to_output"], False)
        self.assertTrue(ex["resolve_ok"], report["resolve_notes"])
        self.assertEqual(ex["op_params"]["addend"], "bf16")
        self.assertEqual(ex["op_params"]["out_scale"], 1.0)

    def test_the_runner_scale_reaches_out_scale(self):
        f = _shared(moe_routed_scaling_factor=2.5)
        f["model_src"]["calls"] = {"FusedMoE": [{"scoring_func": "sigmoid", "apply_routed_scale_to_output": True}]}
        stages, _, _ = CD.build_stages(f)
        ex = next(s for s in stages if s["id"] == "experts_ar")["template"]
        self.assertEqual(ex["op_params"]["out_scale"], 2.5)

    def test_shared_addend_under_tp_is_out_of_scope(self):
        stages, _, report = CD.build_stages(_shared(tp=2))
        ex = next(s for s in stages if s["id"] == "experts_ar")["template"]
        self.assertFalse(ex["resolve_ok"])
        note = next(n for n in report["resolve_notes"] if n["stage"] == "experts_ar")
        self.assertTrue(any("shared_in_stage" in str(o) or "shared output" in str(o) for o in note["out_of_scope"]),
                        note)

    def _unquantized(self, apply):
        f = _shared()
        for n in [n for n in f["weight_index"] if n.startswith("mlp.experts")]:
            f["weight_index"].pop(n)
            f["params"].pop(n, None)
            f["deep"].pop(n, None)
        _with_index(f, {"mlp.experts.w13_weight": [[64, 1024, 4096], "bfloat16"],
                        "mlp.experts.w2_weight": [[64, 4096, 512], "bfloat16"]})
        f.update(moe_backend="unquantized_moe", moe_backend_path="vllm/unquantized_moe", moe_routed_scaling_factor=2.5,
                 moe_routed_scale_kwargs={"routed_scaling_factor": 2.5, "apply_routed_scale_to_output": apply})
        stages, _, report = CD.build_stages(f)
        return next(s for s in stages if s["id"] == "experts_ar")["template"], report

    def test_unquantized_experts_take_the_addend_and_state_an_unknown_runner_scale(self):
        ex, report = self._unquantized(True)
        self.assertIs(ex["deploy"]["shared_in_stage"], True)
        self.assertNotIn("experts_ar", [n["stage"] for n in report["resolve_notes"] if n.get("missing")])
        self.assertEqual((ex["op_params"]["addend"], ex["op_params"]["out_scale"]), ("bf16", 2.5))
        # a runtime-decided keyword is stated as None (not known): out of scope with routed_scaling_factor 2.5
        ex, report = self._unquantized(None)
        self.assertIn("apply_routed_scale_to_output", ex["deploy"])
        self.assertIsNone(ex["deploy"]["apply_routed_scale_to_output"])
        self.assertFalse(ex["resolve_ok"])
        note = next(n for n in report["resolve_notes"] if n["stage"] == "experts_ar")
        self.assertTrue(any("not known" in str(o) for o in note["out_of_scope"]), note)

    def test_a_gated_shared_expert_keeps_the_gate_in_shared_down(self):
        stages, _, _ = CD.build_stages(_shared(gate=True))
        by = {s["id"]: s for s in stages}
        self.assertTrue(by["shared_gate_up"]["template"]["resolve_ok"])
        self.assertIsNone(by["shared_down"].get("template"))
        self.assertIn("gate", by["shared_down"]["note"])
        self.assertEqual([i["name"] for i in by["shared_down"]["inputs"]], ["shared_act", "ln2_out"])
        self.assertIn("mlp.shared_expert_gate.weight", by["shared_down"]["weights"])
        self.assertEqual(by["experts_ar"]["inputs"][3].get("role"), "addend")

    def test_split_shared_weights_keep_one_stage_without_a_template(self):
        f = _shared()
        for n in ("mlp.shared_experts.gate_up_proj.weight", "mlp.shared_experts.down_proj.weight"):
            del f["params"][n], f["weight_index"][n]
        _with_index(f, {"mlp.shared_experts.gate_proj.weight": [[SH_INTER, 4096], "bfloat16"]})
        f.update(has_shared_gate_up=False, shared_inter=None, shared_weight_dtype=None,
                 shared_linear_backend="", shared_linear_backend_path="")
        stages, _, _ = CD.build_stages(f)
        ids = [s["id"] for s in stages]
        self.assertIn("shared_experts", ids)
        self.assertNotIn("shared_gate_up", ids)
        self.assertIsNone(next(s for s in stages if s["id"] == "shared_experts").get("template"))

    def test_the_no_shared_layer_is_unchanged(self):
        stages, _, report = CD.build_stages(_synthetic("moe"))
        ids = [s["id"] for s in stages]
        self.assertFalse({"shared_gate_up", "shared_down", "shared_experts"} & set(ids))
        ex = next(s for s in stages if s["id"] == "experts_ar")
        self.assertEqual([i["name"] for i in ex["inputs"]], ["ln2_out", "topk_ids", "topk_weights"])
        self.assertFalse(any(i.get("role") for i in ex["inputs"]))
        self.assertEqual(ex["consumes"], ["route", "mlp_in", "shared"])
        self.assertIs(ex["template"]["deploy"]["shared_in_stage"], False)
        self.assertEqual(ex["template"]["op_params"]["addend"], "")
        self.assertTrue(ex["template"]["resolve_ok"], report["resolve_notes"])
        # the recipe's no-shared experts stage is the pre-M4 stage plus its `when`
        recipe = next(r for r in CD.list_recipes() if r["id"] == "moe_routed")
        plain = [s for s in recipe["stages"] if s["id"] == "experts_ar" and s.get("when") == "!has_shared_expert"]
        self.assertEqual(len(plain), 1)
        self.assertEqual(len(plain[0]["inputs"]), 3)

    def test_the_epilogue_module_is_followed_through_a_branchy_decoder_layer(self):
        f = _shared()
        f["model_src"]["layer_class"] = "Layer"
        f["model_src"]["attrs"]["mlp"] = "DenseMLP"                     # the last assignment wins in attrs
        f["model_src"]["self_exprs"] = {"Layer": {"mlp": ["ToyMoE(config)", "DenseMLP(config)"]}}
        stages, _, _ = CD.build_stages(f)
        gu = next(s for s in stages if s["id"] == "shared_gate_up")["template"]
        self.assertEqual(gu["deploy"]["epilogue_act"], "silu")


def _post_norm_facts(**over):
    """Facts of a synthetic post-norm MoE layer (bf16 experts under ``feed_forward``), identified."""
    f = _synthetic("moe")
    H, E, I = 2048, 64, 256
    for n in [n for n in f["weight_index"] if n.startswith("mlp.")]:
        f["params"].pop(n, None)
        f["weight_index"].pop(n, None)
        f["deep"].pop(n, None)
    _with_index(f, {"feed_forward.router.weight": [[E, 4096], "float32"],
                    "feed_forward.expert_bias": [[E], "float32"],
                    "feed_forward.experts.w13_weight": [[E, 2 * I, H], "bfloat16"],
                    "feed_forward.experts.w2_weight": [[E, H, I], "bfloat16"],
                    "feed_forward.post_expert_norm.weight": [[H], "bfloat16"]})
    f["boundaries"] = ["self_attn", "feed_forward"]
    f["model_src"] = {"attrs": {}, "calls": {"FusedMoEFactory": [{"scoring_func": "sigmoid"}]}}
    f.update(tp=1, moe_backend="post_norm_moe", moe_backend_path="vllm/post_norm_moe",
             cfg={"num_experts_per_tok": 8, "routed_scaling_factor": 2.5, "hidden_size": 4096},
             moe_router_kwargs={"router_score_normalization": "sigmoid", "router_score_division_eps": 1e-15},
             moe_post_expert_norm_kwargs={"eps": 1e-5, "has_weight": True, "zero_centered_gamma": True},
             moe_post_expert_norm_weight_first=True, moe_post_expert_norm_gain=None)
    f.update(over)
    return f


def _req(op, **t):
    """The MoE stage requests a Contract writes for a post-norm MoE block (README 'Post-norm MoE blocks')."""
    if op == "router_topk":
        return {"id": "router", "inputs": [{"name": "ffn_in", "shape": "[w,4096]", "dtype": "bf16"}],
                "outputs": [{"name": "topk_ids", "shape": "[w,8]", "dtype": "int32"},
                            {"name": "topk_weights", "shape": "[w,8]", "dtype": "fp32"}],
                "template": dict({"op": "router_topk", "backend": "vllm/post_norm_moe", "weight": "mlp.router"}, **t)}
    return {"id": "experts", "inputs": [{"name": "expert_in", "shape": "[w,2048]", "dtype": "bf16"},
                                        {"name": "topk_ids", "shape": "[w,8]", "dtype": "int32"},
                                        {"name": "topk_weights", "shape": "[w,8]", "dtype": "fp32"}],
            "outputs": [{"name": "experts_out", "shape": "[w,2048]", "dtype": "bf16"}],
            "template": dict({"op": "moe_experts", "backend": "vllm/post_norm_moe", "experts": "mlp.experts"}, **t)}


class PostNormMoeTest(unittest.TestCase):
    """V12 / V13: the post-norm MoE path is identified by structure and its requests resolve from the
    facts, reporting exactly the inputs Freeze does not record."""

    def test_alias_and_structural_identification(self):
        self.assertEqual(CA.MOE_BACKEND_TO_TABLE["post_norm_moe"], "post_norm_moe")
        self.assertTrue(CA.table_exists("vllm", "post_norm_moe", CD.TABLES_ROOT))
        self.assertIn("post_norm_moe", CD._SYMBOLIC_BACKENDS["$moe_backend_path"])
        ok = {"runner_post_expert_norm": True, "finalize_deferred": True}
        self.assertEqual(CA.structural_moe_backend(ok), "post_norm_moe")
        for bad in ({"runner_post_expert_norm": True, "finalize_deferred": None},
                    {"runner_post_expert_norm": False, "finalize_deferred": True}, {}, None):
            self.assertIsNone(CA.structural_moe_backend(bad))

    def test_router_request_resolves(self):
        f, rep = _post_norm_facts(), {}
        t = CD._fill_template(_req("router_topk"), f, rep)
        self.assertTrue(t["resolve_ok"], rep)
        d = t["deploy"]
        self.assertEqual((d["topk"], d["n_experts"], d["hidden"], d["gate_weight_dtype"]), (8, 64, 4096, "fp32"))
        self.assertEqual((d["route_scale"], d["score_normalization"], d["division_eps"]), (2.5, "sigmoid", 1e-15))
        self.assertIsNone(d["output_multiplier"])
        self.assertEqual(t["op_params"]["routed_scale"], 2.5)
        self.assertEqual(t["op_params"]["renorm_eps"], 1e-15)

    def test_router_reports_the_unreadable_route_scale(self):
        f, rep = _post_norm_facts(cfg={"num_experts_per_tok": 8}), {}
        t = CD._fill_template(_req("router_topk"), f, rep)
        self.assertFalse(t["resolve_ok"])
        note = rep["resolve_notes"][0]
        self.assertEqual(sorted(note["missing_how"]), ["route_scale"])
        self.assertIn("routed_scaling_factor", note["missing_how"]["route_scale"]["why"])

    def test_experts_request_reports_exactly_the_gain(self):
        f, rep = _post_norm_facts(), {}
        t = CD._fill_template(_req("moe_experts"), f, rep)
        self.assertFalse(t["resolve_ok"])
        note = rep["resolve_notes"][0]
        self.assertEqual(sorted(note["missing_how"]), ["post_norm_gain"])
        self.assertIn("constructor", note["missing_how"]["post_norm_gain"]["why"])
        d = t["deploy"]
        self.assertEqual(d["experts_weight_fmt"], "bf16")
        self.assertEqual((d["local_experts"], d["inter_per_rank"]), (64, 256))
        self.assertEqual(d["w13_stride"], _rowmajor([64, 512, 2048]))
        self.assertEqual(d["w2_stride"], _rowmajor([64, 2048, 256]))
        self.assertEqual((d["post_norm_eps"], d["post_norm_weight_first"], d["post_norm_w_dtype"]),
                         (1e-5, True, "bf16"))
        self.assertNotIn("reduce_dtype", d)                              # env absent: vLLM's default
        # the Contract supplies the gain it read off the loaded module: the request resolves
        rep = {}
        t = CD._fill_template(_req("moe_experts", deploy={"post_norm_gain": 1.0}), f, rep)
        self.assertTrue(t["resolve_ok"], rep)
        self.assertEqual((t["op_params"]["post_norm"], t["op_params"]["post_norm_gain"]), ("rms", 1.0))
        self.assertIs(t["op_params"]["post_norm_w_first"], True)

    def test_experts_env_and_out_of_scope_paths(self):
        f = _post_norm_facts(tp=2, env={"VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE": "BF16"})
        rep = {}
        t = CD._fill_template(_req("moe_experts", deploy={"post_norm_gain": 1.0}), f, rep)
        self.assertEqual(t["deploy"]["reduce_dtype"], "bf16")
        self.assertFalse(t["resolve_ok"])
        self.assertTrue(any("tp > 1" in str(o) or "all-reduced" in str(o) for o in rep["resolve_notes"][0]["out_of_scope"]))
        f = _post_norm_facts()
        for n in ("feed_forward.experts.w13_weight", "feed_forward.experts.w2_weight"):
            f["weight_index"][n][1] = "uint8"
        t = CD._fill_template(_req("moe_experts", deploy={"post_norm_gain": 1.0}), f, {})
        self.assertEqual(t["deploy"]["experts_weight_fmt"], "mxfp4_w4a4")
        self.assertFalse(t["resolve_ok"])

    def test_moe_routed_does_not_cut_a_post_norm_block(self):
        f = _post_norm_facts()
        _, _, report = CD.build_stages(f)
        self.assertNotIn("moe_routed", report["recipes"])
        self.assertTrue(any(s["id"] == "moe_routed" and "post_expert_norm" in s["reason"] for s in report["skipped"]))


class CollectFactsTest(unittest.TestCase):
    """collect_facts on a synthetic Freeze task: the post-norm MoE structure read off the model source
    (runner_args, moe_config_cls, router=, imports followed) wins over the logged experts line."""

    NORMS = '''
class BaseNorm:
    applies_weight_before_norm = False

class ScaleFirstNorm(BaseNorm):
    applies_weight_before_norm = True

class DeferCfg:
    def should_defer_moe_finalize(self, num_tokens: int) -> bool:
        """doc"""
        return num_tokens > {limit}
'''
    SRC = '''
from pkg.norms import BaseNorm, ScaleFirstNorm, DeferCfg

class Router:
    def __init__(self, top_k, router_score_normalization="sigmoid", router_score_division_eps=None):
        pass

class Block:
    def __init__(self, config):
        self.route_scale = config.routed_scaling_factor
        self.router = GateLinear(config.hidden_size, config.num_local_experts, bias=False)
        self.moe_router = Router(top_k=config.num_experts_per_tok, router_score_normalization="sigmoid",
                                 router_score_division_eps=1e-15)
        self.post_expert_norm: BaseNorm | None = (ScaleFirstNorm(config.moe_hidden_size, eps=config.post_norm_eps,
                                                                 has_weight=True, zero_centered_gamma=True))
        self.experts = FusedMoEFactory(num_experts=config.num_local_experts, router=self.moe_router,
                                       routed_scaling_factor=self.route_scale,
                                       runner_args={"post_expert_norm": self.post_expert_norm},
                                       moe_config_cls=DeferCfg)

class Layer:
    def __init__(self, config):
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feed_forward = Block(config)
'''

    def _task(self, limit=0, log=None):
        d = self.d
        os.makedirs(os.path.join(d, "src", "pkg"), exist_ok=True)
        with open(os.path.join(d, "src", "pkg", "toy.py"), "w") as fh:
            fh.write(self.SRC)
        with open(os.path.join(d, "src", "pkg", "norms.py"), "w") as fh:
            fh.write(self.NORMS.replace("{limit}", str(limit)))
        os.makedirs(os.path.join(d, "model"), exist_ok=True)
        with open(os.path.join(d, "model", "config.json"), "w") as fh:
            json.dump({"hidden_size": 1024, "num_local_experts": 16, "num_experts_per_tok": 4,
                       "routed_scaling_factor": 2.5, "post_norm_eps": 1e-5, "rms_norm_eps": 1e-6,
                       "moe_hidden_size": 512}, fh)
        t = os.path.join(d, "task")
        os.makedirs(os.path.join(t, "layer_weights"), exist_ok=True)
        params = {"input_layernorm.weight": ([1024], "bfloat16"),
                  "feed_forward.router.weight": ([16, 1024], "float32"),
                  "feed_forward.experts.w13_weight": ([16, 256, 512], "bfloat16"),
                  "feed_forward.experts.w2_weight": ([16, 512, 128], "bfloat16"),
                  "feed_forward.post_expert_norm.weight": ([512], "bfloat16")}
        with open(os.path.join(t, "layer_weights", "rank0.json"), "w") as fh:
            json.dump({"params": {n: [s, dt, _rowmajor(s)] for n, (s, dt) in params.items()}}, fh)
        if log:
            with open(os.path.join(t, "server.log"), "w") as fh:
                fh.write(log)
        with open(os.path.join(t, "meta.json"), "w") as fh:
            json.dump({"tp": 1, "gfx": "gfx942", "model_path": os.path.join(d, "model"), "widths": [1],
                       "target_callable": "pkg.toy:Layer.forward", "regime": {}}, fh)
        CD.MS._TREES.clear()
        with mock.patch.dict(os.environ, {"MK_VLLM_SRC": os.path.join(d, "src")}):
            return CD.collect_facts(t)

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)

    LOG = "INFO Using TRITON Unquantized MoE backend out of potential backends: ['TRITON'].\n"

    def test_the_structure_identifies_post_norm_moe(self):
        f = self._task(log=self.LOG)
        self.assertEqual(f["moe_structure"], {"runner_post_expert_norm": True, "finalize_deferred": True})
        self.assertEqual(f["moe_backend"], "post_norm_moe")
        self.assertEqual(f["moe_backend_path"], "vllm/post_norm_moe")
        self.assertTrue(f["moe_backend_source"].startswith("model source structure"))
        self.assertEqual(f["moe_table_logged"], "unquantized_moe")
        self.assertEqual(f["moe_post_expert_norm_attr"], "post_expert_norm")
        self.assertEqual(f["moe_post_expert_norm_class"], "ScaleFirstNorm")
        self.assertEqual(f["moe_post_expert_norm_kwargs"],
                         {"eps": 1e-5, "has_weight": True, "zero_centered_gamma": True})
        self.assertIs(f["moe_post_expert_norm_weight_first"], True)     # class constant, import followed
        self.assertEqual(f["moe_router_kwargs"],                         # literal / config keywords only
                         {"top_k": 4, "router_score_normalization": "sigmoid", "router_score_division_eps": 1e-15})
        self.assertEqual(f["moe_routed_scaling_factor"], 2.5)            # self.route_scale = config.<field>
        self.assertIs(f["moe_apply_routed_scale_to_output"], False)
        self.assertEqual(f["moe_routed_scale_kwargs"],
                         {"routed_scaling_factor": 2.5, "apply_routed_scale_to_output": False})
        self.assertIsNone(f["moe_post_expert_norm_gain"])
        self.assertTrue(f["is_moe"])
        # the identified layer's experts request resolves but for the gain the constructor computes
        rep = {}
        req = _req("moe_experts")
        req["inputs"][0]["shape"] = req["outputs"][0]["shape"] = "[w,512]"
        t = CD._fill_template(req, f, rep)
        self.assertEqual(sorted(rep["resolve_notes"][0]["missing_how"]), ["post_norm_gain"])
        self.assertEqual((t["deploy"]["post_norm_eps"], t["deploy"]["local_experts"], t["deploy"]["inter_per_rank"]),
                         (1e-5, 16, 128))

    def test_a_finalize_that_is_not_deferred_is_not_identified(self):
        f = self._task(limit=1, log=self.LOG)                           # num_tokens > 1: False for one token
        self.assertEqual(f["moe_structure"], {"runner_post_expert_norm": True, "finalize_deferred": False})
        self.assertEqual(f["moe_backend"], "unquantized_moe")
        self.assertEqual(f["moe_backend_source"], "regime / server.log")

    def test_no_structure_and_no_log_stays_unresolved(self):
        f = self._task(limit=1)
        self.assertEqual(f["moe_backend"], "")
        self.assertIsNone(f["moe_backend_source"])


def _norm_stage(table, inputs, outputs, **t):
    return {"id": "norm", "inputs": inputs, "outputs": outputs,
            "template": dict({"op": "rmsnorm", "backend": f"vllm/{table}"}, **t)}


ROW = lambda n, dt="bf16", s="[w,4096]": {"name": n, "shape": s, "dtype": dt}


class FusedNormQuantTest(unittest.TestCase):
    """V5: fused_rms_norm_quant's rules (fused_op from the golden's compile pass state)."""

    def _facts(self, fq, **cfg):
        f = _synthetic("dense_fp8")
        f["golden"] = dict(f["golden"], inductor=fq is not False, fuse_norm_quant=fq)
        f["model_src"] = deepcopy(f["model_src"])
        f.update(cfg)
        return f

    def _stage(self, **t):
        return _norm_stage("fused_rms_norm_quant", [ROW("attn_out"), ROW("residual")],
                           [ROW("ln2_out", "fp8_e4m3fnuz"), ROW("ln2_scale", "fp32", "[w,32]"), ROW("residual_out")],
                           weight="post_attention_layernorm", **t)

    def test_an_eager_golden_is_not_fused(self):
        rep = {}
        t = CD._fill_template(self._stage(), self._facts(False), rep)
        self.assertEqual(t["deploy"]["fused_op"], "")
        self.assertEqual((t["deploy"]["residual"], t["deploy"]["norm_class"], t["deploy"]["act_group"]),
                         (True, "RMSNorm", 128))
        self.assertEqual(rep["resolve_notes"][0]["missing_how"], {})
        self.assertTrue(any("not fused" in str(o) for o in rep["resolve_notes"][0]["out_of_scope"]))

    def test_a_compiled_golden_reports_the_fused_op(self):
        rep = {}
        t = CD._fill_template(self._stage(), self._facts(True), rep)
        self.assertNotIn("fused_op", t["deploy"])
        self.assertEqual(sorted(rep["resolve_notes"][0]["missing_how"]), ["fused_op"])
        self.assertIn("compiled graph", rep["resolve_notes"][0]["missing_how"]["fused_op"]["why"])
        # the Contract read 'aiter' off the compiled graph: the request resolves
        rep = {}
        t = CD._fill_template(self._stage(deploy={"fused_op": "aiter"}), self._facts(True), rep)
        self.assertTrue(t["resolve_ok"], rep)
        self.assertEqual((t["op_params"]["out_group"], t["op_params"]["out_max"], t["op_params"]["out_fmt"]),
                         (128, 240.0, "fp8_e4m3fnuz"))

    def test_no_block_size_reports_the_group(self):
        rep = {}
        CD._fill_template(self._stage(deploy={"fused_op": "c"}), self._facts(True, cfg={}), rep)
        self.assertEqual(sorted(rep["resolve_notes"][0]["missing_how"]), ["act_group"])


class GatedNormTest(unittest.TestCase):
    """V10: muse_fused_rmsnorm's rules on a synthetic gated-residual boundary (a weight-less post-norm,
    a channel-wise stream gate, a weighted next pre-norm)."""

    def _facts(self, coeffs=True):
        f = _synthetic("dense_bf16")
        H = f["hidden"]
        extra = {"add_attn.gate": [[H], "float32"], "pre_ffn_norm.weight": [[H], "bfloat16"]}
        if coeffs:
            extra.update({"add_attn.alpha": [[H], "float32"], "add_attn.beta": [[H], "float32"]})
        _with_index(f, extra)
        f["cfg"] = {"hidden_size": H, "rms_norm_eps": 1e-6}
        f["model_src"] = {"attrs": {"post_attn_norm": "MuseSpark1xRMSNorm", "pre_ffn_norm": "MuseSpark1xRMSNorm",
                                    "add_attn": "MuseSpark1xNormPreservingResidualConnection"},
                          "attr_kwargs": {"post_attn_norm": {"eps": "post_norm_eps", "has_weight": "False",
                                                             "zero_centered_gamma": "True"},
                                          "pre_ffn_norm": {"eps": "config.rms_norm_eps", "zero_centered_gamma": "True"}},
                          "calls": {}}
        return f

    def _stage(self, n_out=2, **t):
        outs = [ROW("ffn_in"), ROW("stream_out", "fp32")][2 - n_out:]
        return _norm_stage("muse_fused_rmsnorm", [ROW("attn_out"), ROW("stream", "fp32")], outs,
                           weight="post_attn_norm", connection="add_attn", next_weight="pre_ffn_norm", **t)

    def test_boundary_reports_exactly_the_unrecorded_attributes(self):
        rep = {}
        t = CD._fill_template(self._stage(), self._facts(), rep)
        d = t["deploy"]
        self.assertEqual((d["call"], d["norm_class"], d["has_weight"], d["x_dtype"], d["stream_dtype"]),
                         ("boundary", "MuseSpark1xRMSNorm", False, "bf16", "fp32"))
        self.assertEqual((d["use_stream_gate"], d["channel_wise"], d["coefficients_ready"], d["hidden"]),
                         (True, True, True, 4096))
        self.assertEqual((d["zero_centered_gamma"], d["next_eps"], d["next_param_dtype"], d["next_has_weight"]),
                         (True, 1e-6, "bf16", True))
        missing = rep["resolve_notes"][0]["missing_how"]
        # eps: the decoder layer passes a local variable; gain: computed by the constructor;
        # param_dtype: a weight-less post-norm ('' is the Contract's to state)
        self.assertEqual(sorted(missing), ["eps", "gain_center", "param_dtype"])
        self.assertIn("constructor", missing["gain_center"]["why"])
        rep = {}
        t = CD._fill_template(self._stage(deploy={"eps": 1e-5, "gain_center": 1.0, "param_dtype": "",
                                                  "next_gain_center": 1.0}), self._facts(), rep)
        self.assertTrue(t["resolve_ok"], rep)
        p = t["op_params"]
        self.assertEqual((p["residual_mode"], p["weight_fmt"], p["gain_center"], p["gate_alpha"], p["gate_shape"]),
                         ("gated", "", 0.0, "buffer", "channel"))
        self.assertEqual((p["next_eps"], p["next_weight_fmt"], p["next_gain_center"]), (1e-6, "bf16", 1.0))

    def test_gated_call_and_unmaterialised_coefficients(self):
        rep = {}
        t = CD._fill_template(self._stage(n_out=1, deploy={"eps": 1e-5, "gain_center": 1.0, "param_dtype": ""}),
                              self._facts(coeffs=False), rep)
        self.assertEqual(t["deploy"]["call"], "gated")
        self.assertIs(t["deploy"]["coefficients_ready"], False)
        self.assertNotIn("use_stream_gate", t["deploy"])
        self.assertFalse(t["resolve_ok"])
        self.assertTrue(any("materialise" in str(o) for o in rep["resolve_notes"][0]["out_of_scope"]))


class IrRmsNormTest(unittest.TestCase):
    """V5: ir_rms_norm's per_head and norm_quant_fused rules."""

    def _stage(self, x, w):
        f = _synthetic("dense_bf16")
        f["golden"] = dict(f["golden"], fuse_norm_quant=False)          # an eager golden (collect_facts _golden)
        _with_index(f, {"self_attn.q_norm.weight": [[w], "bfloat16"]})
        f["model_src"] = deepcopy(f["model_src"])
        f["model_src"]["attrs"]["self_attn.q_norm"] = "RMSNorm"
        st = _norm_stage("ir_rms_norm", [x], [dict(x, name="q_normed")], weight="self_attn.q_norm")
        rep = {}
        return CD._fill_template(st, f, rep), rep

    def test_per_head_from_the_port_or_the_weight(self):
        t, rep = self._stage(ROW("q", s="[w,32,128]"), 128)
        self.assertIs(t["deploy"]["per_head"], True)
        self.assertIs(t["deploy"]["norm_quant_fused"], False)
        t, _ = self._stage(ROW("q", s="[w,4096]"), 128)           # weight numel != hidden
        self.assertIs(t["deploy"]["per_head"], True)
        t, rep = self._stage(ROW("x", s="[w,4096]"), 4096)
        self.assertIs(t["deploy"]["per_head"], False)
        self.assertTrue(t["resolve_ok"], rep)

    def test_hidden_row_norms_keep_their_op_params(self):
        for kind in ("dense_bf16", "dense_fp8", "moe"):
            f = _synthetic(kind)
            # without the pass state recorded the rule yields nothing and the table's default decides
            stages, _, _ = CD.build_stages(f)
            for s in stages:
                if (s.get("template") or {}).get("op") == "rmsnorm":
                    self.assertNotIn("norm_quant_fused", s["template"]["deploy"])
                    self.assertTrue(s["template"]["resolve_ok"])
            f["golden"] = dict(f["golden"], fuse_norm_quant=False)
            stages, _, _ = CD.build_stages(f)
            for s in stages:
                t = s.get("template") or {}
                if t.get("op") == "rmsnorm":
                    with self.subTest(kind=kind, stage=s["id"]):
                        self.assertIs(t["deploy"]["per_head"], False)
                        self.assertIs(t["deploy"]["norm_quant_fused"], False)
                        self.assertTrue(t["resolve_ok"])

    def test_a_compiled_golden_with_the_pass_on_leaves_it_to_the_table(self):
        f = _synthetic("dense_bf16")
        f["golden"] = dict(f["golden"], inductor=True, fuse_norm_quant=True)
        stages, _, report = CD.build_stages(f)
        t = next(s for s in stages if s["id"] == "post_norm")["template"]
        self.assertNotIn("norm_quant_fused", t["deploy"])
        self.assertFalse(t["resolve_ok"])


class GoldenAndLintTest(unittest.TestCase):

    def test_golden_reads_the_fusion_pass(self):
        ln = ("compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, 'backend': 'inductor', "
              "'pass_config': {'fuse_norm_quant': True}, 'cudagraph_mode': <CUDAGraphMode.FULL: 2>}")
        self.assertIs(CD._golden({}, ln)["fuse_norm_quant"], True)
        ln0 = "compilation_config={'mode': <CompilationMode.NONE: 0>, 'backend': 'inductor'}"
        self.assertIs(CD._golden({}, ln0)["fuse_norm_quant"], False)
        self.assertIs(CD._golden({"engine": {"enforce_eager": True}}, "")["fuse_norm_quant"], False)
        ln1 = "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, 'backend': 'inductor'}"
        self.assertIsNone(CD._golden({}, ln1)["fuse_norm_quant"])

    def test_the_new_tables_are_covered_and_lint_adds_nothing(self):
        dmap = CD.load_deploy_map()["tables"]
        for table, op in (("fused_rms_norm_quant", "rmsnorm"), ("muse_fused_rmsnorm", "rmsnorm"),
                          ("post_norm_moe", "router_topk"), ("post_norm_moe", "moe_experts"),
                          ("aiter_w4a16_moe", "moe_experts"), ("unquantized_moe", "moe_experts"),
                          ("aiter_fp8_block_moe", "moe_experts")):
            with self.subTest(table=table, op=op):
                inputs = BT.load(table)["ops"][op]["inputs"]
                no_default = {k for k, s in inputs.items() if "default" not in s}
                self.assertLessEqual(no_default, set(dmap[table][op]))
                self.assertLessEqual(set(k for k in dmap[table][op] if not k.startswith("_")), set(inputs))
        mine = [r for r in CD.list_recipes() if r["id"] == "moe_routed"]
        self.assertEqual(CD.lint_recipes(mine), [])

    def test_a_literal_table_of_another_framework_is_not_loaded(self):
        stage = {"id": "shared_gate_up", "template": {"op": "linear", "backend": "vllm/fp8_bpreshuffle_linear",
                                                      "weight": "mlp.shared_experts.gate_up_proj"}}
        rep = {}
        self.assertIsNone(CD._fill_template(deepcopy(stage), {"framework": "sglang"}, rep))
        note = rep["resolve_notes"][0]
        self.assertEqual(note["missing"], ["backend_table"])
        self.assertIn("pins a vllm table", note["unverified"][0])

    def test_no_model_names_in_the_new_code_paths(self):
        import ast
        for mod, fns in (("contract_draft.py", ("_moe_structure_facts", "_module_class")),
                         ("contract_aliases.py", ("structural_moe_backend",)),
                         ("model_source.py", ("call_kw_module", "call_kw_name", "class_constant", "method_return",
                                              "kw_resolved", "_mro", "_find_class", "_imports"))):
            tree = ast.parse(open(os.path.join(os.path.join(os.path.dirname(_HERE), "scripts"), mod)).read())
            for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in fns]:
                consts = " ".join(n.value.lower() for n in ast.walk(fn) if isinstance(n, ast.Constant)
                                  and isinstance(n.value, str))
                for name in ("deepseek", "qwen", "kimi", "mimo", "muse", "spark", "llama"):
                    self.assertNotIn(name, consts, (mod, fn.name))


if __name__ == "__main__":
    unittest.main()
