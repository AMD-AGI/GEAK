"""CPU tests: the Contract draft requests mla_decode (N1) for an MLA layer's attention stage and
delta_rule_decode (N2) for a gated-delta-rule layer's recurrence stage, with every table input either
resolved from Freeze facts through deploy_map.json or reported missing (never defaulted)."""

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
import stage_templates as ST  # noqa: E402
from test_contract_draft import _rowmajor, _synthetic  # noqa: E402

MLA_MOD = "self_attn.mla_attn.mla_attn"
H, KV_LORA, ROPE, NOPE, V = 16, 512, 64, 128, 128       # heads per rank, latent, rope, nope, v
HK, HV, DK, DV = 4, 8, 128, 128                          # gated-delta-rule heads / dims per rank
META = {"gfx": "gfx942", "framework": {"name": "vllm"}}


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


def _mla(table="TRITON_MLA", **over):
    """Facts of a synthetic MLA layer (latent cache captured 3-D, W_UK_T / W_UV after loading)."""
    f = _synthetic("mla")
    _with_index(f, {f"{MLA_MOD}.W_UK_T": [[H, NOPE, KV_LORA], "bfloat16", [(NOPE + V) * KV_LORA, KV_LORA, 1]],
                    f"{MLA_MOD}.W_UV": [[H, KV_LORA, V], "bfloat16", [(NOPE + V) * KV_LORA, 1, KV_LORA]]})
    f.update(nh=H, vhd=V, attn_out=H * V, kv_lora=KV_LORA, rope_dim=ROPE, nope_dim=NOPE,
             attn_backend=table, attn_backend_path=f"vllm/{table}", mla_backend=table,
             mla_backend_path=f"vllm/{table}", kv_cache_dtype="auto", kv_block_size=16, block_table_stride=256,
             cu_count=304, kv_cache_shape=[100, 16, KV_LORA + ROPE], kv_cache_stride=_rowmajor([100, 16, KV_LORA + ROPE]),
             mla_kv_cache_stride=_rowmajor([100, 16, KV_LORA + ROPE]), mla_kv_lora_rank=KV_LORA, mla_rope_dim=ROPE,
             mla_nope_dim=NOPE, mla_v_dim=V, mla_softmax_scale=None, num_speculative_tokens=0, dcp_size=None,
             aiter_mla_bmm=False, spec_decode=False,
             aiter_mla_decode_kernel=None, aiter_mla_asm_tile=None, aiter_mla_asm_p_fmt=None,
             aiter_mla_asm_splits_max=None, aiter_mla_asm_split_work=None)
    f.update(over)
    return f


def _gdn(**over):
    """Facts of a synthetic gated-delta-rule layer (MoE MLP), as collect_facts gives them."""
    f = _synthetic("moe")
    hid = f["hidden"]
    for n in [n for n in f["params"] if n.startswith("self_attn.")]:
        del f["params"][n], f["weight_index"][n]
    qkvz = 2 * HK * DK + 2 * HV * DV
    _with_index(f, {"linear_attn.in_proj_qkvz.weight": [[qkvz, hid], "bfloat16"],
                    "linear_attn.in_proj_ba.weight": [[2 * HV, hid], "bfloat16"],
                    "linear_attn.conv1d.weight": [[2 * HK * DK + HV * DV, 1, 4], "bfloat16"],
                    "linear_attn.A_log": [[HV], "float32"], "linear_attn.dt_bias": [[HV], "bfloat16"],
                    "linear_attn.norm.weight": [[DV], "bfloat16"],
                    "linear_attn.out_proj.weight": [[hid, HV * DV], "bfloat16"]})
    f["model_src"] = deepcopy(f["model_src"])
    f["model_src"]["attrs"]["linear_attn"] = "GatedDeltaNetAttention"
    f.update(boundaries=["linear_attn", "mlp", "input_layernorm", "post_attention_layernorm"],
             cfg={"linear_key_head_dim": DK, "rms_norm_eps": 1e-6}, spec_decode=False, has_linear_attn=True,
             gdn_hv=HV, gdn_hk=HK, gdn_dk=DK, gdn_dv=DV, gdn_out=HV * DV, gdn_qkvz_out=qkvz, gdn_ba_out=2 * HV,
             gdn_conv_dim=2 * HK * DK + HV * DV, gdn_scale=DK ** -0.5,
             linear_state_dtype=None, linear_state_stride=None, aiter_gdn_kernels=None,
             **{f"gdn_{k}_backend": "unquantized_linear" for k in ("qkvz", "ba", "out")},
             **{f"gdn_{k}_backend_path": "vllm/unquantized_linear" for k in ("qkvz", "ba", "out")})
    f.update(over)
    return f


def _ospec(st, width=1, widths=(1, 2)):
    """The op_spec.json part params.derive reads, from a drafted stage (``w`` -> the width)."""
    sub = lambda xs: [dict(x, shape=x["shape"].replace("w", str(width))) for x in xs]  # noqa: E731
    return {"stage": st["id"], "inputs": sub(st["inputs"]), "outputs": sub(st["outputs"]),
            "weights": st["weights"], "widths": list(widths), "dtype": "bf16", "regime": "decode"}


def _stage(stages, sid):
    return next(s for s in stages if s["id"] == sid)


def _note(report, sid, op):
    return next(n for n in report["resolve_notes"] if n["stage"] == sid and n["op"] == op)


class MlaDraftTest(unittest.TestCase):
    def test_attn_requests_mla_decode_and_reports_only_the_scale(self):
        stages, _, report = CD.build_stages(_mla())
        self.assertIn("attn_mla", report["recipes"])
        self.assertNotIn("attn_qkv_paged", report["recipes"])
        a = _stage(stages, "attn")
        t = a["template"]
        self.assertEqual((t["op"], t["backend"]), ("mla_decode", "vllm/TRITON_MLA"))
        self.assertEqual(a["weights"], [f"{MLA_MOD}.W_UK_T", f"{MLA_MOD}.W_UV"])
        self.assertEqual([x["name"] for x in a["inputs"]], ["q_pe", "q_nope", "kv_latent", "k_pe"])
        self.assertEqual(a["outputs"][0]["shape"], f"[w,{H * V}]")
        self.assertTrue(a["kv"])
        d = t["deploy"]
        self.assertEqual(d["kv_cache_stride"], [16 * (KV_LORA + ROPE), KV_LORA + ROPE, 1])
        self.assertEqual(d["w_uk_t_stride"], [(NOPE + V) * KV_LORA, KV_LORA, 1])
        self.assertEqual(d["w_uv_stride"], [(NOPE + V) * KV_LORA, 1, KV_LORA])
        self.assertEqual((d["kv_lora_rank"], d["num_heads"], d["num_cus"], d["max_query_len"]), (KV_LORA, H, 304, 1))
        self.assertEqual(t["deploy_sources"]["w_uk_t_stride"], "weight_stride")
        # softmax_scale is the only input Freeze does not yield: reported with why, never defaulted
        self.assertNotIn("softmax_scale", d)
        self.assertFalse(t["resolve_ok"])
        note = _note(report, "attn", "mla_decode")
        self.assertEqual(note["missing"], ["softmax_scale"])
        self.assertIn("mscale", note["missing_how"]["softmax_scale"]["why"])
        # the latent cache write is declared: one "head" whose K is latent | rope, no V (stage_cases latent slot)
        self.assertEqual(a["kv_write"]["layout_hint"]["kv_strides"],
                         {"page": 16 * (KV_LORA + ROPE), "pos": KV_LORA + ROPE, "rope_offset": KV_LORA})
        self.assertEqual(a["kv_write"]["layout"],
                         {"kv_strides": {"page": 16 * (KV_LORA + ROPE), "head": 0, "pos": KV_LORA + ROPE, "v_offset": 0},
                          "kv_fmt": "bf16", "kv_heads": 1, "qk": KV_LORA + ROPE, "v": 0, "block_size": 16})
        import contract_stage as CS
        self.assertEqual(CS.kv_write_layout(a["kv_write"]), a["kv_write"]["layout"])
        self.assertGreater(a["kv_write"]["numerics"]["tol"], 0)
        self.assertEqual(report["resolve_errors"], [])
        # mla_absorb hands the rotated k_pe to attn
        self.assertIn("k_pe", [x["name"] for x in _stage(stages, "mla_absorb")["outputs"]])

    def test_the_supplied_scale_resolves_and_derives(self):
        stages, _, _ = CD.build_stages(_mla())
        a = _stage(stages, "attn")
        t = deepcopy(a["template"])
        t["deploy"]["softmax_scale"] = (NOPE + ROPE) ** -0.5          # what the Contract fills in
        r = BT.resolve(BT.load("TRITON_MLA"), "mla_decode", t["deploy"])
        self.assertTrue(r["ok"] and not r["missing"], r)
        self.assertEqual(set(r["op_params"]), set(BT.load("TRITON_MLA")["ops"]["mla_decode"]["op_params"]))
        self.assertEqual((r["op_params"]["splits_max"], r["op_params"]["split_work"]), (608, 512))
        m = ST.match(dict(a, template=t), _ospec(a), META)
        self.assertTrue(m["ok"], m["reasons"])
        self.assertEqual(m["params"]["ABSORB_OUT"], "in_kernel")
        self.assertEqual(m["params"]["WUK_PATH"], f"{MLA_MOD}.W_UK_T")

    def test_aiter_mla_reports_the_measured_inputs(self):
        stages, _, report = CD.build_stages(_mla("ROCM_AITER_MLA", mla_softmax_scale=(NOPE + ROPE) ** -0.5))
        t = _stage(stages, "attn")["template"]
        self.assertEqual(t["backend"], "vllm/ROCM_AITER_MLA")
        note = _note(report, "attn", "mla_decode")
        self.assertEqual(sorted(note["missing"]),
                         ["asm_p_fmt", "asm_split_work", "asm_splits_max", "asm_tile", "decode_kernel"])
        for k in ("asm_p_fmt", "asm_split_work", "asm_splits_max", "asm_tile"):
            self.assertIn("MEASURED", note["missing_how"][k]["why"])
        for k in note["missing"]:
            self.assertNotIn(k, t["deploy"])

    def test_an_mla_layer_on_a_non_mla_table_omits_the_template(self):
        stages, _, report = CD.build_stages(_mla(mla_backend="", mla_backend_path="",
                                                 attn_backend_path="vllm/TRITON_ATTN_DIFFKV"))
        self.assertIsNone(_stage(stages, "attn")["template"])
        self.assertTrue(any(n["stage"] == "attn" and n["op"] == "mla_decode" and n["missing"]
                            for n in report["resolve_notes"]), report["resolve_notes"])
        self.assertEqual(report["native_source_errors"], [])

    def test_spec_decode_and_dcp_come_from_the_deployment(self):
        stages, _, report = CD.build_stages(_mla(num_speculative_tokens=2, dcp_size=2,
                                                 mla_softmax_scale=0.07))
        t = _stage(stages, "attn")["template"]
        self.assertEqual((t["deploy"]["max_query_len"], t["deploy"]["dcp_world_size"]), (3, 2))
        self.assertTrue(_note(report, "attn", "mla_decode")["out_of_scope"])


class GdnDraftTest(unittest.TestCase):
    def test_delta_rule_requests_the_template_and_reports_unrecorded_facts(self):
        stages, _, report = CD.build_stages(_gdn())
        self.assertIn("linear_attn_gdn", report["recipes"])
        self.assertFalse({"attn_qkv_paged", "attn_mla"} & set(report["recipes"]))
        self.assertEqual([s["id"] for s in stages][:6],
                         ["input_norm", "in_proj_qkvz", "in_proj_ba", "conv", "delta_rule", "out_proj_ar"])
        d = _stage(stages, "delta_rule")
        t = d["template"]
        self.assertEqual((t["op"], t["backend"]), ("delta_rule_decode", "vllm/gdn_decode"))
        self.assertTrue(d["kv"])
        self.assertEqual(d["state_write"]["name"], "ssm_state")
        self.assertNotIn("kv_write", d)
        self.assertEqual(t["deploy"]["layer_class"], "GatedDeltaNetAttention")
        self.assertEqual(t["deploy_sources"]["layer_class"], "model_attr_class")
        self.assertEqual(t["deploy"]["kda_decode_kernel"], "n/a")
        self.assertIsNone(t["deploy"]["gate_lower_bound"])
        self.assertEqual(t["deploy"]["norm_activation"], "silu")
        self.assertAlmostEqual(t["deploy"]["scale"], DK ** -0.5)
        self.assertEqual((t["deploy"]["norm_weight_dtype"], t["deploy"]["dt_bias_dtype"]), ("bf16", "bf16"))
        note = _note(report, "delta_rule", "delta_rule_decode")
        self.assertEqual(sorted(note["missing"]), ["aiter_gdn_kernels", "state_dtype", "state_stride"])
        for k in note["missing"]:
            self.assertNotIn(k, t["deploy"])
            self.assertIn("Freeze does not", note["missing_how"][k]["why"])
        self.assertFalse(t["resolve_ok"])
        # the linear stages resolve; out_proj carries the all-reduce round
        for sid in ("in_proj_qkvz", "in_proj_ba", "out_proj_ar"):
            self.assertTrue(_stage(stages, sid)["template"]["resolve_ok"], sid)
        self.assertEqual(_stage(stages, "out_proj_ar")["allreduce"], {"round": "trunc"})
        self.assertIsNone(_stage(stages, "conv")["template"])
        self.assertEqual(report["resolve_errors"], [])

    def test_supplied_state_facts_resolve_and_derive(self):
        f = _gdn(linear_state_dtype="bf16", linear_state_stride=[HV * DV * DK, DV * DK, DK, 1],
                 aiter_gdn_kernels=False)
        stages, _, report = CD.build_stages(f)
        d = _stage(stages, "delta_rule")
        t = d["template"]
        self.assertTrue(t["resolve_ok"], report["resolve_notes"])
        self.assertEqual(t["op_params"]["state_fmt"], "bf16")
        self.assertEqual(t["op_params"]["pad_index_max"], 0)             # FLA path: aiter kernels absent
        self.assertLess(d["state_write"]["numerics"]["tol"], 0.5)
        m = ST.match(d, _ospec(d), META)
        self.assertTrue(m["ok"], m["reasons"])
        # delta_rule_decode v2 (U5): one task per (value head, v split)
        self.assertEqual(m["estimate"]["1"]["tasks"], HV * m["estimate"]["1"]["v_split"])
        self.assertGreater(m["estimate"]["1"]["v_split"], 1)

    def test_a_missing_head_dim_is_reported(self):
        stages, _, report = CD.build_stages(_gdn(gdn_scale=None, cfg={"rms_norm_eps": 1e-6}))
        note = _note(report, "delta_rule", "delta_rule_decode")
        self.assertIn("scale", note["missing"])
        self.assertIn("linear_key_head_dim", note["missing_how"]["scale"]["why"])


class DenseUnaffectedTest(unittest.TestCase):
    def test_dense_layer_recipes_and_templates(self):
        for kind, recipes in (("dense_bf16", ["attn_qkv_paged", "dense_mlp_split"]),
                              ("dense_fp8", ["attn_qkv_paged", "dense_mlp"])):
            with self.subTest(kind=kind):
                stages, _, report = CD.build_stages(_synthetic(kind))
                self.assertEqual(report["recipes"], recipes)
                a = _stage(stages, "attn")
                self.assertEqual(a["template"]["op"], "decode_attention")
                self.assertIn("kv_write", a)
                self.assertNotIn("state_write", a)
                self.assertFalse(any(s["id"] in ("delta_rule", "conv", "mla_absorb") for s in stages))
                skipped = {s["id"]: s["reason"] for s in report["skipped"]}
                self.assertIn("missing boundary role linear_attn", skipped["linear_attn_gdn"])


class AliasesAndLintTest(unittest.TestCase):
    def test_mla_backend_names_map_to_the_tables(self):
        for raw, table in (("TRITON_MLA", "TRITON_MLA"), ("ROCM_AITER_MLA", "ROCM_AITER_MLA"),
                           ("ROCM_AITER_TRITON_MLA", "ROCM_AITER_MLA"), ("AITER_TRITON_MLA", "ROCM_AITER_MLA")):
            with self.subTest(raw=raw):
                line = f"INFO [rocm.py:903] Using {raw} backend out of potential backends: ['{raw}']."
                be = CA.parse_backends({}, [line], tables_root=CD.TABLES_ROOT)
                self.assertEqual((be["attn_raw"], be["attn_table"]), (raw, table))
        self.assertTrue(set(CA.MLA_ATTN_TABLES) <= set(CA.ATTN_BACKEND_TO_TABLE.values()))

    def test_symbolic_backends_split_mla_from_paged(self):
        self.assertFalse(set(CD._SYMBOLIC_BACKENDS["$attn_backend_path"]) & set(CA.MLA_ATTN_TABLES))
        self.assertEqual(set(CD._SYMBOLIC_BACKENDS["$mla_backend_path"]), set(CA.MLA_ATTN_TABLES))

    def test_lint_is_clean_for_the_new_recipes_and_tables(self):
        mine = [r for r in CD.list_recipes() if r["id"] in ("attn_mla", "linear_attn_gdn")]
        self.assertEqual(len(mine), 2)
        self.assertEqual(CD.lint_recipes(mine), [])
        dmap = CD.load_deploy_map()["tables"]
        for table, op in (("TRITON_MLA", "mla_decode"), ("ROCM_AITER_MLA", "mla_decode"),
                          ("gdn_decode", "delta_rule_decode")):
            with self.subTest(table=table):
                inputs = BT.load(table)["ops"][op]["inputs"]
                no_default = {k for k, s in inputs.items() if "default" not in s}
                self.assertLessEqual(no_default, set(dmap[table][op]))

    def test_no_model_names_in_the_new_code_paths(self):
        import ast
        src = open(os.path.join(os.path.join(os.path.dirname(_HERE), "scripts"), "contract_draft.py")).read()
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_mla_gdn_facts")
        consts = " ".join(n.value.lower() for n in ast.walk(fn) if isinstance(n, ast.Constant)
                          and isinstance(n.value, str))
        for name in ("deepseek", "qwen", "kimi", "mimo"):
            self.assertNotIn(name, consts)


class CollectFactsTest(unittest.TestCase):
    """collect_facts on a synthetic Freeze task: shapes from the loaded weights, the layer class and the
    MLA scale from the model source (AST), the deployment's spec / dcp from the regime."""

    SRC = '''
class LinearAttn:
    def __init__(self, config):
        pass

class LatentAttn:
    def __init__(self, config):
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.scaling = self.qk_head_dim ** -0.5
        self.mla_attn = MultiHeadLatentAttentionWrapper(self.hidden_size, self.num_heads, self.scaling)

class ScaledLatentAttn:
    def __init__(self, config):
        self.scaling = self.qk_head_dim ** -0.5
        if config.rope_scaling:
            self.scaling = self.scaling * 1.5
        self.mla_attn = MultiHeadLatentAttentionWrapper(self.hidden_size, self.num_heads, self.scaling)

class Layer:
    def __init__(self, config):
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.{attr} = {cls}(config)
'''

    def _task(self, d, attr, cls, cfg, params, regime):
        os.makedirs(os.path.join(d, "src", "pkg"))
        with open(os.path.join(d, "src", "pkg", "toy.py"), "w") as fh:
            fh.write(self.SRC.replace("{attr}", attr).replace("{cls}", cls))
        os.makedirs(os.path.join(d, "model"))
        with open(os.path.join(d, "model", "config.json"), "w") as fh:
            json.dump(cfg, fh)
        t = os.path.join(d, "task")
        os.makedirs(os.path.join(t, "layer_weights"))
        with open(os.path.join(t, "layer_weights", "rank0.json"), "w") as fh:
            json.dump({"params": {n: [s, dt, _rowmajor(s)] for n, (s, dt) in params.items()}}, fh)
        with open(os.path.join(t, "meta.json"), "w") as fh:
            json.dump({"tp": 2, "gfx": "gfx942", "model_path": os.path.join(d, "model"), "widths": [1],
                       "target_callable": "pkg.toy:Layer.forward", "regime": regime}, fh)
        with mock.patch.dict(os.environ, {"MK_VLLM_SRC": os.path.join(d, "src")}):
            return CD.collect_facts(t)

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)

    def test_gdn_layer_facts(self):
        hid = 1024
        params = {"input_layernorm.weight": ([hid], "bfloat16"),
                  "linear_attn.in_proj_qkvz.weight": ([2 * HK * DK + 2 * HV * DV, hid], "bfloat16"),
                  "linear_attn.in_proj_ba.weight": ([2 * HV, hid], "bfloat16"),
                  "linear_attn.conv1d.weight": ([2 * HK * DK + HV * DV, 1, 4], "bfloat16"),
                  "linear_attn.A_log": ([HV], "float32"), "linear_attn.dt_bias": ([HV], "bfloat16"),
                  "linear_attn.norm.weight": ([DV], "float32"),
                  "linear_attn.out_proj.weight": ([hid, HV * DV], "float8_e4m3fnuz")}
        f = self._task(self.d, "linear_attn", "LinearAttn",
                       {"hidden_size": hid, "linear_key_head_dim": DK, "rms_norm_eps": 1e-6, "torch_dtype": "bfloat16"},
                       params, {"env": {}, "serve_flags": ["--tensor-parallel-size", "2"]})
        self.assertIn("linear_attn", f["boundaries"])
        self.assertNotIn("self_attn", f["boundaries"])
        self.assertTrue(f["has_linear_attn"])
        self.assertEqual((f["gdn_hv"], f["gdn_hk"], f["gdn_dk"], f["gdn_dv"], f["gdn_out"]), (HV, HK, DK, DV, HV * DV))
        self.assertEqual(f["gdn_out_backend_path"], "vllm/fp8_block_linear")
        self.assertEqual(f["gdn_qkvz_backend_path"], "vllm/unquantized_linear")
        self.assertIs(f["spec_decode"], False)
        self.assertIsNone(f["linear_state_dtype"])
        stages, _, report = CD.build_stages(f)
        self.assertIn("linear_attn_gdn", report["recipes"])
        t = _stage(stages, "delta_rule")["template"]
        self.assertEqual(t["deploy"]["layer_class"], "LinearAttn")
        self.assertEqual(t["deploy"]["norm_weight_dtype"], "fp32")
        self.assertIn("state_dtype", _note(report, "delta_rule", "delta_rule_decode")["missing"])

    def test_mla_layer_facts(self):
        hid = 2048
        cfg = {"hidden_size": hid, "num_attention_heads": 2 * H, "kv_lora_rank": KV_LORA, "qk_rope_head_dim": ROPE,
               "qk_nope_head_dim": NOPE, "v_head_dim": V, "torch_dtype": "bfloat16"}
        params = {"input_layernorm.weight": ([hid], "bfloat16"),
                  "self_attn.q_a_proj.weight": ([768, hid], "bfloat16"),
                  "self_attn.kv_a_proj_with_mqa.weight": ([KV_LORA + ROPE, hid], "bfloat16"),
                  "self_attn.o_proj.weight": ([hid, H * V], "bfloat16")}
        spec = {"env": {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_FP8BMM": "1"},
                "deployed_engine": {"speculative_config": {"num_speculative_tokens": 1}},
                "serve_flags": ["--decode-context-parallel-size", "2"]}
        f = self._task(self.d, "self_attn", "LatentAttn", cfg, params, spec)
        self.assertTrue(f["is_mla"])
        self.assertEqual((f["mla_kv_lora_rank"], f["mla_rope_dim"], f["mla_nope_dim"], f["mla_v_dim"]),
                         (KV_LORA, ROPE, NOPE, V))
        self.assertAlmostEqual(f["mla_softmax_scale"], (NOPE + ROPE) ** -0.5)
        self.assertEqual((f["spec_decode"], f["num_speculative_tokens"], f["dcp_size"]), (True, 1, 2))
        self.assertTrue(f["aiter_mla_bmm"])
        self.assertIsNone(f["mla_kv_cache_stride"])          # no captured latent cache
        self.assertEqual(f["mla_backend_path"], "")           # no backend in the regime / log
        # a conditional scale correction (mscale) is not attributed
        d2 = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d2)
        f = self._task(d2, "self_attn", "ScaledLatentAttn", cfg, params, {"env": {}})
        self.assertIsNone(f["mla_softmax_scale"])
        self.assertIsNone(f["spec_decode"])                   # no engine args / flags recorded
        self.assertFalse(f["aiter_mla_bmm"])


class StubRefsTest(unittest.TestCase):
    """T6c (F5): a cut without a fused qkv_proj (MLA, gated delta rule) gets the generic stub
    ref_stages.py, not the GQA seed: every stage raises NotImplementedError, CHECKS cover the
    drafted checks."""

    def _emit(self, f):
        stages, checks, _ = CD.build_stages(f)
        txt = CD.emit_ref_stages(f, stages, checks)
        return stages, checks, txt

    def _exec(self, txt):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        with open(os.path.join(d, "stages.json"), "w") as fh:
            json.dump({"stages": []}, fh)
        ns = {"__file__": os.path.join(d, "ref_stages.py")}
        exec(compile(txt, "ref_stages.py", "exec"), ns)
        return ns

    def test_mla_and_gdn_get_the_stub(self):
        for name, f in (("mla", _mla()), ("gdn", _gdn())):
            with self.subTest(name):
                stages, checks, txt = self._emit(f)
                self.assertFalse(any(s["id"] == "qkv_proj" for s in stages))
                self.assertNotIn("def qkv_proj(", txt)
                self.assertIn("raise NotImplementedError", txt)
                ns = self._exec(txt)
                self.assertEqual(set(ns["CHECKS"]), {c["name"] for c in checks})
                for st in stages:
                    self.assertTrue(callable(ns[st["id"]]), st["id"])
                    n_in = len(st.get("inputs") or []) + (1 if st.get("kv") else 0) + 1
                    with self.assertRaises(NotImplementedError):
                        ns[st["id"]](*([None] * n_in))
                with self.assertRaises(NotImplementedError):
                    ns["LAYER"](None, 0)

    def test_check_names(self):
        self.assertEqual({c["name"] for c in self._emit(_mla())[1]},
                         {"input_layernorm", "self_attn", "post_attention_layernorm", "mlp"})
        self.assertEqual({c["name"] for c in self._emit(_gdn())[1]},
                         {"input_layernorm", "linear_attn", "post_attention_layernorm", "mlp"})


if __name__ == "__main__":
    unittest.main()
