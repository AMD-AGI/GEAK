"""I4 CPU tests: the Contract draft of an MLA layer with a token-granular lightning indexer (recipe
attn_mla_indexed), the sparse backend tables and their deploy_map rules, the sparse backend parsing.

* a synthetic indexed-MLA task (weight index in the loaded format of such a layer, a toy model source whose
  attention class hard-wires a sparse MLA backend class, a server log with the indexer's logits line, a capture
  holding two caches) drafts the indexer / sparse-MLA cut; the indexer stage requests sparse_indexer and its
  output is an index set (meta.index_sets), the attention requests mla_decode with kv_select index_list, and
  both resolve + derive (the attention once its two measured inputs are supplied); a json-only copy reports
  the capture geometry missing instead of guessing it;
* a layer of the compressed / stream kind (indexer under another module name, no kv_b_proj) and a GQA layer do
  not match and are not reported (their drafts stay byte-identical);
* contract_aliases.parse_backends / parse_sparse_backends read the new log lines and regime names, and leave
  every pre-existing key unchanged;
* every input of the new tables without a default has a deploy_map rule, every rule names a table input;
* the real frozen GLM-style task (read-only; skipped when absent) drafts the same requests.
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

import backend_table as BT  # noqa: E402
import contract_aliases as CA  # noqa: E402
import contract_draft as CD  # noqa: E402
import model_source as MS  # noqa: E402
import stage_templates as ST  # noqa: E402
from test_contract_draft import _rowmajor  # noqa: E402

F8 = "float8_e4m3fnuz"
H, TP, NH = 6144, 4, 16
NEW_TABLES = (("vllm", "rocm_aiter_sparse_indexer", "sparse_indexer"), ("vllm", "ROCM_AITER_MLA_SPARSE", "mla_decode"),
              ("vllm", "MINIMAX_M3_SPARSE_INDEXER", "sparse_indexer"), ("vllm", "MINIMAX_M3_SPARSE", "decode_attention"),
              ("sglang", "sgl_dsa", "sparse_indexer"), ("sglang", "sgl_dsa", "mla_decode"),
              ("sglang", "sgl_minimax_sparse_hip", "sparse_indexer"),
              ("sglang", "sgl_minimax_sparse_hip", "decode_attention"))

SRC = '''
class RMSNorm:
    def __init__(self, *a, **k): pass

class SparseBackendX:
    pass

class BaseAttn:
    def __init__(self, config, prefix="", attn_backend=None):
        self.attn_backend = attn_backend

class IndexedAttn(BaseAttn):
    def __init__(self, config, prefix=""):
        super().__init__(config, prefix, attn_backend=%s)

class Layer:
    def __init__(self, config, prefix=""):
        self.self_attn = IndexedAttn(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
'''

PARAMS = {
    "self_attn.W_UV": ([NH, 512, 256], "bfloat16", [229376, 1, 512]),
    "self_attn.W_UK_T": ([NH, 192, 512], "bfloat16", [229376, 512, 1]),
    "self_attn.kv_b_proj.weight": ([7168, 512], F8, None),
    "self_attn.kv_b_proj.weight_scale_inv": ([56, 4], "float32", None),
    "self_attn.indexer.wq_b.weight": ([4096, 2048], F8, None),
    "self_attn.indexer.wq_b.weight_scale_inv": ([32, 16], "float32", None),
    "self_attn.indexer.wk_weights_proj.weight": ([160, H], "bfloat16", None),
    "self_attn.indexer.k_norm.weight": ([128], "float32", None),
    "self_attn.indexer.k_norm.bias": ([128], "float32", None),
    "self_attn.fused_qkv_a_proj.weight": ([2624, H], F8, None),
    "self_attn.fused_qkv_a_proj.weight_scale_inv": ([21, 48], "float32", None),
    "self_attn.q_a_layernorm.weight": ([2048], "bfloat16", None),
    "self_attn.q_b_proj.weight": ([4096, 2048], F8, None),
    "self_attn.q_b_proj.weight_scale_inv": ([32, 16], "float32", None),
    "self_attn.kv_a_layernorm.weight": ([512], "bfloat16", None),
    "self_attn.o_proj.weight": ([H, 4096], F8, None),
    "self_attn.o_proj.weight_scale_inv": ([48, 32], "float32", None),
    "input_layernorm.weight": ([H], "bfloat16", None),
    "post_attention_layernorm.weight": ([H], "bfloat16", None),
}
CFG = {"hidden_size": H, "num_attention_heads": 64, "q_lora_rank": 2048, "kv_lora_rank": 512,
       "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256, "index_n_heads": 32,
       "index_head_dim": 128, "index_topk": 2048, "rope_parameters": {"rope_theta": 1e6, "rope_type": "default"},
       "rms_norm_eps": 1e-5, "torch_dtype": "bfloat16", "model_type": "toy_indexed",
       "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}
LOGITS_LINE = ("(Worker_TP0 pid=1) INFO 11-17 14:32:14 [rocm_aiter_mla_sparse.py:816] Using AITER paged-MQA logits "
               "from aiter.ops.triton.attention.pa_mqa_logits.")
INDEX_SETS = {"topk_indices_buffer": {"rule": "sorted_rows_negative_last",
                                      "writers": ["self_attn", "self_attn.indexer_op"], "width": 2048}}
SUMMARY = {"layer": "pkg.toy:Layer", "layer_index": 3, "n_steps": 3,
           "boundaries": ["self_attn", "input_layernorm", "post_attention_layernorm"],
           "first_step": {"args": ["(1,):int64", "(1, 6144):bfloat16", "(1, 6144):bfloat16"],
                          "out": ["(1, 6144):bfloat16", "(1, 6144):bfloat16"],
                          "boundaries": {"self_attn": ["(1, 6144):bfloat16"]}},
           "kv_caches": [{"key": "model.layers.3.self_attn.attn", "block_size": 16, "tokens_per_entry": 1},
                         {"key": "model.layers.3.self_attn.indexer.k_cache", "block_size": 16,
                          "tokens_per_entry": 1}]}


def _kv_extra():
    import torch
    bt = torch.zeros(1, 8216, dtype=torch.int32)[:, :65]
    return {"kv_caches": [
        {"key": "model.layers.3.self_attn.attn", "path": "self_attn", "kv_cache_shape": [100, 16, 576],
         "kv_cache_dtype": "torch.bfloat16", "kv_block_dim": 0, "block_size": 16, "tokens_per_entry": 1,
         "window": None, "block_table": bt, "spec": {"cache_dtype_str": "auto"}},
        {"key": "model.layers.3.self_attn.indexer.k_cache", "path": "self_attn.indexer.k_cache",
         "kv_cache_shape": [100, 16, 132], "kv_cache_dtype": "torch.uint8", "kv_block_dim": 0, "block_size": 16,
         "tokens_per_entry": 1, "window": None, "block_table": bt, "spec": {}}]}


def make_task(root, *, backend_cls="SparseBackendX", with_pt=True, log=True, regime_extra=None):
    """A synthetic frozen task of an indexed-MLA layer under ``root``; returns its path."""
    os.makedirs(os.path.join(root, "src", "pkg"), exist_ok=True)
    open(os.path.join(root, "src", "pkg", "__init__.py"), "w").close()
    open(os.path.join(root, "src", "pkg", "toy.py"), "w").write(SRC % backend_cls)
    os.makedirs(os.path.join(root, "model"), exist_ok=True)
    json.dump(CFG, open(os.path.join(root, "model", "config.json"), "w"))
    ev = os.path.join(root, "eval")
    t = os.path.join(ev, "layers", "toy_indexed_task")
    os.makedirs(os.path.join(t, "layer_weights"), exist_ok=True)
    os.makedirs(os.path.join(t, "reference_io"), exist_ok=True)
    json.dump({"params": {n: [s, d, st or _rowmajor(s)] for n, (s, d, st) in PARAMS.items()},
               "buffers": {"self_attn.rotary_emb.cos_sin_cache": [[202752, 64], "bfloat16", [64, 1]],
                           "self_attn._k_scale": [[], "float32", []]}},
              open(os.path.join(t, "layer_weights", "rank0.json"), "w"))
    regime = {"env": {"VLLM_ROCM_USE_AITER": "1"}, "kv_cache_dtype": "auto",
              "engine": {"max_model_len": 131336}, "serve_flags": ["--tensor-parallel-size", "4"]}
    regime.update(regime_extra or {})
    json.dump({"tp": TP, "gfx": "gfx942", "cu_count": 304, "model_path": os.path.join(root, "model"),
               "widths": [1], "layer_kind": "toy_indexed", "representative_index": 3, "layer_indices": [3],
               "target_callable": "pkg.toy:Layer.forward", "regime": regime, "index_sets": INDEX_SETS,
               "stage_boundaries_captured": ["self_attn", "input_layernorm", "post_attention_layernorm"]},
              open(os.path.join(t, "meta.json"), "w"))
    json.dump(SUMMARY, open(os.path.join(t, "reference_io", "rank0.json"), "w"))
    if with_pt:
        import torch
        torch.save({"framework": {}, "steps": [{"args": [], "out": [], "extra": _kv_extra()}]},
                   os.path.join(t, "reference_io", "rank0.pt"))
    cap = os.path.join(ev, "capture", "toy_indexed_task")
    os.makedirs(cap, exist_ok=True)
    open(os.path.join(cap, "server.log"), "w").write((LOGITS_LINE + "\n") if log else "")
    return t


class _Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.n = 0
        # the toy backend class is the one the alias map knows for this test
        p = mock.patch.dict(CA.SPARSE_ATTN_BACKEND_CLASSES, {"SparseBackendX": "ROCM_AITER_MLA_SPARSE"})
        p.start()
        self.addCleanup(p.stop)

    def facts(self, **kw):
        self.n += 1
        root = os.path.join(self.d, f"t{self.n}")
        t = make_task(root, **kw)
        with mock.patch.dict(os.environ, {"MK_VLLM_SRC": os.path.join(root, "src")}):
            return t, CD.collect_facts(t)

    def stages(self, **kw):
        _, f = self.facts(**kw)
        stages, checks, report = CD.build_stages(f)
        return f, CD.refine_numerics(stages, f), checks, report


CUT = ["input_norm", "qkv_a", "index_kw", "norm_rope", "q_b", "index_q", "q_rope_quant", "indexer", "attn",
       "o_proj_ar"]


def _ospec(st, widths=(1,)):
    return {"inputs": st.get("inputs") or [], "outputs": st.get("outputs") or [], "weights": st.get("weights") or [],
            "widths": list(widths), "tp": st.get("tp", 1), "cache": st.get("cache"),
            **({"allreduce": dict(st["allreduce"])} if isinstance(st.get("allreduce"), dict) else {})}


class IndexedDraftTest(_Base):
    def test_cut_and_requests(self):
        f, stages, checks, report = self.stages()
        self.assertIn("attn_mla_indexed", report["recipes"])
        self.assertNotIn("attn_mla", report["recipes"])
        self.assertEqual([s["id"] for s in stages], CUT)
        by = {s["id"]: s for s in stages}
        self.assertEqual(by["indexer"]["template"]["op"], "sparse_indexer")
        self.assertEqual(by["indexer"]["template"]["backend"], "vllm/rocm_aiter_sparse_indexer")
        self.assertEqual(by["attn"]["template"]["op"], "mla_decode")
        self.assertEqual(by["attn"]["template"]["backend"], "vllm/ROCM_AITER_MLA_SPARSE")
        for sid in ("norm_rope", "q_rope_quant"):
            self.assertIsNone(by[sid]["template"])
            self.assertTrue(by[sid]["template_skip"].startswith("no template:"), sid)
        for sid in ("qkv_a", "q_b", "index_q", "index_kw", "o_proj_ar"):
            self.assertEqual(by[sid]["template"]["op"], "linear", sid)
            self.assertNotIn("drop_absent_scales", by[sid])
        self.assertIn("self_attn.o_proj.weight_scale_inv", by["o_proj_ar"]["weights"])
        self.assertEqual(by["attn"]["weights"], ["self_attn.W_UK_T", "self_attn.W_UV"])
        # the hand-off chain: every input of a stage is an earlier output or a layer input
        produced = {"hidden", "residual", "positions"}
        for s in stages:
            for x in s["inputs"]:
                self.assertIn(x["name"], produced, f"{s['id']}.{x['name']}")
            produced |= {o["name"] for o in s["outputs"]}
        self.assertEqual(checks[-1]["stages"], CUT[1:])

    def test_index_set_output(self):
        f, stages, _, _ = self.stages()
        idx = next(s for s in stages if s["id"] == "indexer")
        out = idx["outputs"][0]
        self.assertEqual((out["name"], out["shape"], out["dtype"]), ("topk_indices", "[w,2048]", "int32"))
        num = idx["numerics"]["topk_indices"]
        self.assertEqual(num["index_set"], {"rule": "sorted_rows_negative_last", "buffer": "topk_indices_buffer",
                                            "width": 2048})
        import contract_stage as CS
        self.assertTrue(CS.is_count_numerics(CS.stage_numerics(idx, "topk_indices")))
        self.assertTrue(idx["kv"])
        self.assertIn("self_attn.indexer.k_cache", idx["kv_write_skip"])
        self.assertEqual(idx["cache"], "self_attn.indexer.k_cache")
        self.assertEqual(CS.kv_write_keep_problems(stages), [])

    def test_indexer_resolves_and_derives(self):
        f, stages, _, report = self.stages()
        idx = next(s for s in stages if s["id"] == "indexer")
        t = idx["template"]
        self.assertTrue(t["resolve_ok"], report.get("resolve_notes"))
        op = t["op_params"]
        self.assertEqual((op["granularity"], op["score"], op["topk"], op["force_first"], op["force_local"]),
                         ("token", "relu_weighted_sum", 2048, 0, 0))
        self.assertEqual((op["q_fmt"], op["k_fmt"], op["k_scale"], op["k_layout"]),
                         ("fp8_e4m3fnuz", "fp8_e4m3fnuz", "fp32_per_token", "shuffle16"))
        self.assertEqual((op["cache_block"], op["k_strides"], op["bt_stride"], op["max_len"]),
                         (16, {"page": 2112}, 8216, 131336))
        self.assertEqual((op["kv_write"], op["k_quant"], op["fp8_max"]), ("fold", "ue8m0", 224.0))
        m = ST.match(idx, _ospec(idx), {"gfx": "gfx942", "framework": "vllm"})
        self.assertTrue(m["ok"], m["reasons"])
        self.assertEqual((m["params"]["N_HEADS"], m["params"]["CACHE_KEY"]), (32, "self_attn.indexer.k_cache"))

    def test_attn_measured_inputs_reported_then_derive(self):
        f, stages, _, report = self.stages()
        att = next(s for s in stages if s["id"] == "attn")
        self.assertFalse(att["template"]["resolve_ok"])
        note = next(n for n in report["resolve_notes"] if n["stage"] == "attn" and n["op"] == "mla_decode")
        self.assertEqual(sorted(note["missing"]), ["asm_p_fmt", "asm_tile"])
        self.assertIn("MEASURED", note["missing_how"]["asm_tile"]["how"])
        dep = dict(att["template"]["deploy"], asm_tile=16, asm_p_fmt="bf16")
        m = ST.match(dict(att, template=dict(att["template"], deploy=dep)), _ospec(att),
                     {"gfx": "gfx942", "framework": "vllm"})
        self.assertTrue(m["ok"], m["reasons"])
        p = m["params"]
        self.assertEqual((p["KV_SELECT"], p["N_SEL"], p["IDX_PORT"]), ("index_list", 2048, "topk_indices"))
        self.assertEqual((p["SCALE"], p["SPLITS_MAX"], p["SPLIT_WORK"], p["BLOCK_SIZE"]), (0.0625, 304, 128, 16))
        # the latent cache write is declared from the sparse table's own rules
        self.assertEqual(att["kv_write"]["layout"]["kv_strides"], {"page": 9216, "head": 0, "pos": 576, "v_offset": 0})

    def test_json_only_copy_reports_missing_geometry(self):
        f, stages, _, report = self.stages(with_pt=False)
        note = next(n for n in report["resolve_notes"] if n["stage"] == "indexer")
        self.assertEqual(sorted(note["missing"]), ["block_table_stride", "indexer_cache_stride"])
        self.assertEqual(f["indexer_kv_block_size"], 16)            # from reference_io/rank0.json
        self.assertIsNone(f["indexer_kv_cache_stride"])

    def test_backend_identification(self):
        _, f = self.facts()
        self.assertEqual((f["indexer_backend"], f["indexer_backend_impl"]),
                         ("rocm_aiter_sparse_indexer", "aiter.ops.triton.attention.pa_mqa_logits"))
        self.assertEqual(f["sparse_mla_backend_path"], "vllm/ROCM_AITER_MLA_SPARSE")
        self.assertIn("attn_backend=SparseBackendX", f["sparse_attn_backend_source"])
        # an unknown backend class: no table, the attention request is omitted (reported), nothing guessed
        f2, stages, _, report = self.stages(backend_cls="SomethingElse")
        self.assertEqual(f2["sparse_attn_backend"], "")
        self.assertIsNone(next(s for s in stages if s["id"] == "attn")["template"])
        self.assertTrue(any(n["stage"] == "attn" and n["op"] == "mla_decode" and n["missing"]
                            and "table" in n["missing"][0] for n in report["resolve_notes"]))
        # no indexer log line and no regime: no indexer table
        f3, stages3, _, _ = self.stages(log=False)
        self.assertEqual(f3["indexer_backend"], "")
        self.assertIsNone(next(s for s in stages3 if s["id"] == "indexer")["template"])
        # the regime names a sparse attention backend
        f4, _, _, _ = self.stages(backend_cls="SomethingElse",
                                  regime_extra={"sparse_attn_backend": "ROCM_AITER_MLA_SPARSE"})
        self.assertEqual((f4["sparse_attn_backend"], f4["sparse_attn_backend_source"]),
                         ("ROCM_AITER_MLA_SPARSE", "regime / server.log"))

    def test_new_facts_are_not_overridden(self):
        real = CD._sparse_indexed_facts
        sentinel = {}

        def fake(*a, **k):
            out = real(*a, **k)
            sentinel.update({key: ("SENTINEL", key) for key in out})
            return dict(sentinel)
        with mock.patch.object(CD, "_sparse_indexed_facts", side_effect=fake):
            _, f = self.facts()
        self.assertTrue(sentinel)
        self.assertEqual({k: f[k] for k in sentinel}, sentinel)


class RecipeMatchTest(unittest.TestCase):
    def setUp(self):
        self.recipe = next(r for r in CD.list_recipes() if r["id"] == "attn_mla_indexed")

    def _facts(self, names):
        return {"all_names": names, "params": {n: None for n in names}, "boundaries": ["self_attn"],
                "boundary_calls": None}

    def test_indexed_mla_names_match(self):
        self.assertEqual(CD.recipe_skip_reason(self.recipe, self._facts(list(PARAMS))), "")

    def test_compressed_stream_layer_not_matched_nor_reported(self):
        names = ["attn.fused_wqa_wkv.weight", "attn.wq_b.weight", "attn.wo_a.weight", "attn.wo_b.weight",
                 "attn.indexer.wq_b.weight", "attn.indexer.weights_proj.weight",
                 "attn.indexer.compressor.fused_wkv_wgate.weight", "attn.compressor.ape"]
        f = self._facts(names)
        self.assertNotEqual(CD.recipe_skip_reason(self.recipe, f), "")
        self.assertFalse(CD._partly_matches(self.recipe, f))

    def test_gqa_and_plain_mla_not_matched_nor_reported(self):
        gqa = ["self_attn.qkv_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight",
               "self_attn.k_norm.weight"]
        self.assertFalse(CD._partly_matches(self.recipe, self._facts(gqa)))
        self.assertNotEqual(CD.recipe_skip_reason(self.recipe, self._facts(gqa)), "")
        mla = ["self_attn.q_a_proj.weight", "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_b_proj.weight",
               "self_attn.o_proj.weight"]
        self.assertIn("missing weight role self_attn.index_k_proj", CD.recipe_skip_reason(self.recipe, self._facts(mla)))

    def test_new_roles_do_not_change_existing_role_of(self):
        for n, want in (("self_attn.indexer.wq_b.weight", "self_attn.indexer"),
                        ("attn.indexer.wq_b.weight", "self_attn.indexer"),
                        ("self_attn.q_norm.weight", "self_attn.q_norm"),
                        ("self_attn.o_proj.weight", "self_attn.o_proj")):
            self.assertEqual(CA.role_of(n), want, n)
        self.assertEqual(CA.role_of("self_attn.fused_qkv_a_proj.weight"), "self_attn.fused_qkv_a_proj")

    def test_lint_recipes(self):
        self.assertEqual(CD.lint_recipes(), [])
        self.assertEqual(CD.lint_recipes(framework="sglang"), [])


class SparseParseTest(unittest.TestCase):
    MM_IDX = "INFO [indexer.py:568] MiniMax M3 indexer: selected Triton (no fmha_sm100) [topk_blocks=16]"
    MM_ATT = "INFO [sparse_attention.py:566] MiniMax M3 sparse attention selected Triton (kv_cache_dtype=auto, topk_blocks=16)"

    def test_vllm_lines(self):
        root = CD.TABLES_ROOT
        be = CA.parse_backends({}, [LOGITS_LINE], framework="vllm", tables_root=root)
        self.assertEqual((be["indexer_raw"], be["indexer_table"]), ("rocm_aiter_sparse_attn_indexer",
                                                                    "rocm_aiter_sparse_indexer"))
        self.assertIsNone(be["sparse_attn_table"])
        be = CA.parse_backends({}, [], framework="vllm", tables_root=root, sparse_lines=[self.MM_IDX, self.MM_ATT])
        self.assertEqual((be["indexer_table"], be["indexer_impl"]), ("MINIMAX_M3_SPARSE_INDEXER", "Triton"))
        self.assertEqual((be["sparse_attn_table"], be["sparse_attn_impl"]), ("MINIMAX_M3_SPARSE", "Triton"))
        be = CA.parse_sparse_backends({}, ["... sparse attention selected AITER_SPARSE_PA (kv_cache_dtype=fp8, x)"],
                                      tables_root=root)
        self.assertEqual((be["sparse_attn_table"], be["sparse_attn_impl"]), ("MINIMAX_M3_SPARSE", "AITER_SPARSE_PA"))

    def test_sglang_and_regime(self):
        root = CD.TABLES_ROOT
        be = CA.parse_sparse_backends({"attention_backend": "nsa"}, [], framework="sglang", tables_root=root)
        self.assertEqual((be["indexer_table"], be["sparse_attn_table"]), ("sgl_dsa", "sgl_dsa"))
        line = "[MiniMaxSparse] Backend initialized (score_type='max', main_attn=triton, index_topk_freq=1)"
        be = CA.parse_sparse_backends({}, [line], framework="sglang", tables_root=root)
        self.assertEqual((be["indexer_table"], be["sparse_attn_impl"]), ("sgl_minimax_sparse_hip", "triton"))
        be = CA.parse_sparse_backends({"sparse_attn_backend": "SOME_FUTURE_SPARSE"}, [], tables_root=root)
        self.assertEqual((be["sparse_attn_raw"], be["sparse_attn_table"]), ("SOME_FUTURE_SPARSE", None))
        be = CA.parse_sparse_backends({}, [], tables_root=root)
        self.assertEqual(set(be.values()), {None})

    def test_existing_keys_unchanged(self):
        lines = ["Using TRITON_ATTN_DIFFKV for attention.",
                 "Using ['QUICK_REDUCE', 'AITER_CUSTOM', 'PYNCCL'] all-reduce backends (in dispatch order) for "
                 "group 'tp:0' out of potential backends: [].", LOGITS_LINE]
        a = CA.parse_backends({}, lines[:2], framework="vllm", tables_root=CD.TABLES_ROOT)
        b = CA.parse_backends({}, lines, framework="vllm", tables_root=CD.TABLES_ROOT,
                              sparse_lines=[self.MM_IDX, self.MM_ATT])
        sparse = set(CA.parse_sparse_backends({}, []))
        self.assertEqual({k: v for k, v in a.items() if k not in sparse}, {k: v for k, v in b.items() if k not in sparse})


class TablesAndDeployMapTest(unittest.TestCase):
    def test_tables_validate(self):
        for fw, t, op in NEW_TABLES:
            src = BT.src_for(fw)
            self.assertEqual(BT.validate(BT.load(t, fw), src if src and os.path.isdir(src) else None), [], t)
            self.assertIn(op, BT.load(t, fw)["ops"])

    def test_deploy_map_covers_every_input(self):
        dmap = CD.load_deploy_map()["tables"]
        for fw, t, op in NEW_TABLES:
            inputs = BT.load(t, fw)["ops"][op]["inputs"]
            rules = dmap[t][op]
            self.assertEqual(sorted(set(inputs) - set(rules)), [], f"{t}.{op}: inputs without a rule")
            self.assertEqual(sorted(k for k in rules if not k.startswith("_") and k not in inputs), [],
                             f"{t}.{op}: stale rules")

    def test_k_write_rule_reads_the_stage_cut(self):
        rule = CD.load_deploy_map()["tables"]["rocm_aiter_sparse_indexer"]["sparse_indexer"]["k_write_in_stage"]
        with_k = {"inputs": [{"name": "index_q"}, {"name": "index_weights"}, {"name": "index_k"}]}
        without = {"inputs": [{"name": "index_q"}, {"name": "index_weights"}]}
        self.assertIs(CD.deploy_value(rule, {}, {}, {}, with_k)[0], True)
        self.assertIs(CD.deploy_value(rule, {}, {}, {}, without)[0], False)

    def test_resolve_examples(self):
        # GLM-style indexer on gfx942 with AITER, fold cut: every template key; AITER off: out of scope
        t = BT.load("rocm_aiter_sparse_indexer")
        dep = {"gfx": "gfx942", "use_aiter": True, "index_topk": 2048, "index_head_dim": 128, "indexer_block_size": 16,
               "indexer_cache_stride": [2112, 132, 1], "block_table_stride": 8216, "max_model_len": 131336,
               "k_write_in_stage": True}
        r = BT.resolve(t, "sparse_indexer", dep)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"]["fp8_max"], 224.0)
        self.assertFalse(BT.resolve(t, "sparse_indexer", dict(dep, use_aiter=False))["ok"])
        self.assertEqual(BT.resolve(t, "sparse_indexer", dict(dep, gfx="gfx950"))["op_params"]["q_fmt"], "fp8_e4m3")
        # block-max indexer (Triton impl): per-head block selection with a forced local block
        t = BT.load("MINIMAX_M3_SPARSE_INDEXER")
        dep = {"gfx": "gfx942", "indexer_impl": "Triton", "sparse_block_size": 128, "topk_blocks": 16,
               "init_blocks": 0, "local_blocks": 1, "score_type": "max", "index_cache_block": 128,
               "index_cache_stride": [16384, 128, 1], "block_table_stride": 1024, "max_model_len": 131072}
        r = BT.resolve(t, "sparse_indexer", dep)
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["op_params"]["score"], r["op_params"]["force_local"], r["op_params"]["k_strides"],
                          r["op_params"]["kv_write"]), ("block_max", 1, {"page": 16384, "pos": 128}, "none"))
        self.assertFalse(BT.resolve(t, "sparse_indexer", dict(dep, indexer_impl="MSA"))["ok"])
        # block-sparse attention (Path A): block_list with 16 split chunks at width 1, one kv head
        t = BT.load("MINIMAX_M3_SPARSE")
        dep = {"gfx": "gfx942", "model_dtype": "bf16", "kv_cache_dtype": "auto", "attend_impl": "Triton",
               "num_kv_heads": 1, "head_size": 128, "sparse_block_size": 128, "topk_blocks": 16,
               "softmax_scale": 128 ** -0.5, "kv_cache_stride": [32768, 32768, 256, 1], "block_size": 128,
               "block_table_stride": 1024, "width": 1}
        r = BT.resolve(t, "decode_attention", dep)
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["op_params"]["kv_select"], r["op_params"]["select_block"], r["op_params"]["segments"],
                          r["op_params"]["partial_fmt"]), ("block_list", 128, 16, "bf16"))
        self.assertEqual(BT.resolve(t, "decode_attention", dict(dep, width=32))["op_params"]["segments"], 8)
        self.assertFalse(BT.resolve(t, "decode_attention", dict(dep, attend_impl="AITER_SPARSE_PA"))["ok"])
        # the SGLang tables resolve out of scope on their defaults (fused top-k / token-level tables)
        r = BT.resolve(BT.load("sgl_dsa", "sglang"), "sparse_indexer",
                       {"gfx": "gfx942", "sglang_use_aiter": True, "index_topk": 2048, "index_page_size": 64,
                        "index_cache_stride": 8448, "index_page_table_stride": 2048, "max_len": 131072})
        self.assertFalse(r["ok"])
        self.assertTrue(any("physical token slots" in w for w in r["out_of_scope"]))


class ModelSourceTest(unittest.TestCase):
    def test_init_kw_name_follows_bases(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        os.makedirs(os.path.join(d, "pkg"))
        open(os.path.join(d, "pkg", "__init__.py"), "w").close()
        open(os.path.join(d, "pkg", "base.py"), "w").write(
            "class B:\n    def __init__(self, c, attn_backend=None):\n        pass\n"
            "class Mid(B):\n    def __init__(self, c):\n        super().__init__(c, attn_backend=KeptBackend)\n")
        open(os.path.join(d, "pkg", "toy.py"), "w").write(
            "from pkg.base import Mid\nclass Leaf(Mid):\n    pass\n"
            "class Two(Mid):\n    def __init__(self, c):\n        f(attn_backend=A)\n        g(attn_backend=B)\n"
            "class Layer:\n    def __init__(self, c):\n        self.self_attn = Leaf(c)\n")
        src = MS.read("pkg.toy:Layer.forward", d, {})
        self.assertEqual(MS.init_kw_name(src, "Leaf", "attn_backend"), "KeptBackend")
        self.assertIsNone(MS.init_kw_name(src, "Two", "attn_backend"))
        self.assertIsNone(MS.init_kw_name(src, "Leaf", "other_kw"))


_DEV = os.environ.get("MK_DEV_DATA", "")   # dev-only data root (replaces <dev>); tests needing it skip when unset
SCR = os.path.join(_DEV, "indexer_dev_v2")
REAL = f"{SCR}/i4/eval_copy/layers/GLM-5.1-FP8-5layer_dsa_moe_tp4_task"
REAL_PT = f"{SCR}/eval_glm/layers/GLM-5.1-FP8-5layer_dsa_moe_tp4_task/reference_io/rank0.pt"


@unittest.skipUnless(bool(_DEV) and os.path.isfile(os.path.join(REAL, "meta.json")),
                     "the frozen GLM-style task copy is not on disk (MK_DEV_DATA)")
class RealIndexedTaskTest(unittest.TestCase):
    def test_real_draft_requests_the_templates(self):
        with tempfile.TemporaryDirectory() as out:
            r = CD.draft(REAL, out)
            self.assertTrue(r["ok"], r["report"]["problems"])
            self.assertIn("attn_mla_indexed", r["recipes"])
            st = {s["id"]: s for s in json.load(open(os.path.join(out, "stages.json")))["stages"]}
        self.assertEqual(st["indexer"]["template"]["op"], "sparse_indexer")
        self.assertEqual(st["attn"]["template"]["op"], "mla_decode")
        self.assertEqual(st["attn"]["template"]["op_params"], {})       # missing inputs: nothing guessed
        self.assertEqual(st["indexer"]["numerics"]["topk_indices"]["index_set"]["buffer"], "topk_indices_buffer")

    @unittest.skipUnless(bool(_DEV) and os.path.isfile(REAL_PT), "the frozen capture is not on disk (MK_DEV_DATA)")
    def test_real_indexer_derives_with_the_capture_geometry(self):
        f = CD.collect_facts(REAL, reference_pt=REAL_PT)
        stages, _, _ = CD.build_stages(f)
        idx = next(s for s in stages if s["id"] == "indexer")
        self.assertTrue(idx["template"]["resolve_ok"])
        m = ST.match(idx, _ospec(idx), {"gfx": f["gfx"], "framework": "vllm"})
        self.assertTrue(m["ok"], m["reasons"])
        self.assertEqual((m["params"]["K_PAGE_BYTES"], m["params"]["MAX_LEN"], m["params"]["TOPK"]),
                         (2112, 131336, 2048))


if __name__ == "__main__":
    unittest.main()
