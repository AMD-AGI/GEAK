"""CPU tests of ``params.py`` (stdlib + unittest): REQUIRED / conditional refusals, every refusal rule, the
parameter block round trip, and ``fill`` (ast-parses, fully renamed). Run from the template dir:

    python3 -m unittest tests/test_params.py
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.dirname(HERE)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load("_slat_params", os.path.join(TDIR, "params.py"))

FNUZ, OCP = "fp8_e4m3fnuz", "fp8_e4m3"
WEIGHTS = {"qkv": "m.qkv.weight", "qkv_scale": "m.qkv.scale", "q_norm": "m.q_norm.weight",
           "kv_norm": "m.kv_norm.weight", "q_b": "m.q_b.weight", "q_b_scale": "m.q_b.scale", "o_a": "m.o_a.weight",
           "o_a_scale": "m.o_a.scale", "o_b": "m.o_b.weight", "o_b_scale": "m.o_b.scale", "sink": "m.sink",
           "rotary": "m.rotary.cos_sin", "compressor": "m.cmp.weight", "compressor_ape": "m.cmp.ape",
           "compressor_norm": "m.cmp.norm", "index_compressor": "m.icmp.weight", "index_compressor_ape": "m.icmp.ape",
           "index_compressor_norm": "m.icmp.norm", "index_q_b": "m.iq_b.weight", "index_q_b_scale": "m.iq_b.scale",
           "index_weights": "m.iw.weight"}
CACHES = {"window": "m.swa", "compressed": "m", "compressor_state": "m.cmp.state", "index_key": "m.ik",
          "index_state": "m.icmp.state"}


def spec(hidden=1024, tp=1, width=1, weights=None):
    return {"widths": [width], "tp": tp, "allreduce": {"round": "rne"},
            "inputs": [{"name": "pos", "shape": "[w]", "dtype": "int64"},
                       {"name": "h", "shape": f"[w,{hidden}]", "dtype": "bf16"}],
            "outputs": [{"name": "o", "shape": f"[w,{hidden}]", "dtype": "bf16"}],
            "weights": list((weights or WEIGHTS).values())}


def params(select="indexer", **kw):
    g = {"select": select, "n_heads": 16, "head_dim": 512, "rope_dim": 64, "q_lora_rank": 512, "o_groups": 1,
         "o_lora_rank": 512, "rms_eps": 1e-6, "window": 64,
         "record": {"nope": 448, "rope": 64, "quant_block": 64, "row_bytes": 584}, "swa_fmt": FNUZ,
         "swa_fp8_max": 224.0, "record_amax_floor": 1e-4, "swa_entries_per_page": 64, "w_fmt": FNUZ,
         "w_block": [128, 128], "qkv_layout": "bpreshuffle_16x16", "o_b_layout": "row",
         "act_quant": {"group": 128, "fmt": FNUZ, "scale_op": "mul_recip", "q_op": "mul_recip", "eps": 1e-10},
         "q_quant": {"group": 128, "fmt": FNUZ, "scale_op": "mul_recip", "q_op": "mul_recip"},
         "o_a_weight_fmt": "bf16", "p_fmt": "bf16", "tile": 32, "heads_per_block": 16, "max_splits": 16,
         "split_wave_cost": 0.04, "cu_count": 64, "nan_keys_zero": True, "weights": dict(WEIGHTS),
         "caches": dict(CACHES),
         "w_row_strides": {"qkv": 1024, "q_b": 640, "o_a": 8448, "o_b": 512, "index_q_b": 512}}
    if select in ("all", "indexer"):
        g.update(compress_ratio=4, overlap=True, cmp_fmt=OCP, cmp_fp8_max=448.0, cmp_entries_per_page=64,
                 state_entries_per_page=4, proj_fmt="fp32", max_model_len=4096)
    if select == "indexer":
        g.update(index_heads=32, index_dim=128, index_topk=256, key_fmt=OCP, key_fp8_max=448.0,
                 key_read_fmt=FNUZ, key_scale="fp32", key_entries_per_page=64, iq_fmt=FNUZ, iq_fp8_max=224.0,
                 iq_amax_floor=1e-4, index_softmax_scale=128 ** -0.5, index_head_scale=32 ** -0.5,
                 relu_nan="maxnum", weights_fold_fmt="fp32")
    g.update(kw)
    return g


class DeriveOk(unittest.TestCase):
    def test_variants(self):
        for sel in P.SELECTS:
            with self.subTest(select=sel):
                d = P.derive(spec(), params(sel))
                self.assertTrue(d["ok"], d["reasons"])
                self.assertEqual(d["params"]["SELECT"], sel)
                self.assertGreaterEqual(d["params"]["WIDTH"], 1)
                self.assertEqual(d["params"]["THREADS"], 256)
                for k in ("vgpr", "lds_bytes", "scratch_bytes"):
                    self.assertIn(k, d["estimate"])

    def test_window_variant_has_no_compressor_keys(self):
        d = P.derive(spec(), params("window"))
        self.assertTrue(d["ok"], d["reasons"])
        p = d["params"]
        self.assertEqual((p["RATIO"], p["INDEX_HEADS"], p["W_CMP"], p["C_IDX_KEY"]), (0, 0, "", ""))

    def test_tp_allreduce(self):
        d = P.derive(spec(tp=4), params())
        self.assertTrue(d["ok"], d["reasons"])
        self.assertEqual((d["params"]["TP"], d["params"]["AR"], d["params"]["AR_ROUND"]), (4, True, "rne"))

    def test_ports_named_from_spec(self):
        p = P.derive(spec(), params())["params"]
        self.assertEqual((p["X_PORT"], p["POS_PORT"], p["OUT_PORT"], p["HIDDEN"]), ("h", "pos", "o", 1024))

    def test_split_heuristic(self):
        # one head block on many CUs: 16 splits; window only on 128 keys snaps down to 4
        self.assertEqual(P.decode_num_splits(1, 1, 128, 512, 32, 304, 0.04, 16), 16)
        self.assertEqual(P.decode_num_splits(1, 1, 128, 0, 32, 304, 0.04, 16), 4)
        d = P.derive(spec(), params("window", window=128))
        self.assertEqual(d["params"]["SPLITS"], 4)

    def test_split_rule(self):
        # the template's split count: one TILE of keys per split at the longest list (window + selection), <= 64
        self.assertEqual(P.derive(spec(), params("indexer", window=128, index_topk=512))["params"]["SPLITS"], 20)
        self.assertEqual(P.derive(spec(), params("window", window=64))["params"]["SPLITS"], 2)
        self.assertEqual(P.derive(spec(), params("all", max_model_len=1 << 20))["params"]["SPLITS"], 64)

    def test_preshuffle_flags(self):
        p = P.derive(spec(), params(o_b_layout="bpreshuffle_16x16", qkv_layout="row"))["params"]
        self.assertEqual((p["QKV_PRESHUFFLE"], p["OB_PRESHUFFLE"]), (False, True))


class Refusals(unittest.TestCase):
    def refused(self, op_params, op_spec=None, gfx="gfx942", width=None, frag="", **kw):
        d = P.derive(op_spec or spec(), op_params, gfx=gfx, width=width, **kw)
        self.assertFalse(d["ok"])
        if frag:
            self.assertTrue(any(frag in r for r in d["reasons"]), d["reasons"])
        return d

    def test_sglang_layout_refused(self):
        """An SGLang gfx942 cache layout is refused before anything else, with every needed kernel change (1)-(10)
        named; no kv_layout (every vLLM table) or the packed record layout derives exactly as before."""
        for layout in P.SGLANG_LAYOUTS + ("sglang_" + "ds" + "v4" + "_unified_bf16",):
            for sel in P.SELECTS:
                with self.subTest(layout=layout, select=sel):
                    d = self.refused(dict(params(sel), kv_layout=layout), frag=layout)
                    text = "\n".join(d["reasons"])
                    for i in range(1, 11):
                        self.assertIn(f"({i}) ", text)
                    # refused before the missing-key check: even an empty op_params names the layout
                    self.refused({"kv_layout": layout}, frag="(3) ")
        self.refused(dict(params("indexer"), kv_layout="paged_bf16"), frag="packed_fp8_ds_mla")
        for sel in P.SELECTS:
            with self.subTest(select=sel):
                a = P.derive(spec(), params(sel))
                b = P.derive(spec(), dict(params(sel), kv_layout=P.PACKED_LAYOUT))
                self.assertTrue(a["ok"], a["reasons"])
                self.assertEqual((a["ok"], a["params"], a["reasons"], a["estimate"]),
                                 (b["ok"], b["params"], b["reasons"], b["estimate"]))
                self.assertEqual(P.derive(spec(), dict(params(sel), kv_layout=None))["params"], a["params"])

    def test_every_required_key(self):
        for sel in P.SELECTS:
            base = params(sel)
            for k in P.required_for(base):
                with self.subTest(select=sel, key=k):
                    g = dict(base)
                    del g[k]
                    self.refused(g, frag=k)

    def test_conditional_keys_listed(self):
        self.assertIn("index_topk", P.required_for(params("indexer")))
        self.assertNotIn("index_topk", P.required_for(params("all")))
        self.assertIn("compress_ratio", P.required_for(params("all")))
        self.assertNotIn("compress_ratio", P.required_for(params("window")))

    def test_rules(self):
        cases = [
            (params(select="sparse"), "select"),
            (params(n_heads=0), "positive integers"),
            (params(head_dim=256, record={"nope": 192, "rope": 64, "quant_block": 64}), "head_dim"),
            (params(rope_dim=32), "rope_dim"),
            (params(record={"nope": 448, "rope": 64, "quant_block": 128}), "record"),
            (params(record={"nope": 448, "rope": 64, "quant_block": 64, "row_bytes": 600}), "row_bytes"),
            (params(q_lora_rank=768), "q_lora_rank"),
            (params(n_heads=24), "n_heads"),
            (params(o_groups=3), "o_groups"),
            (params(o_groups=1, o_lora_rank=384), "o_lora_rank"),
            (params(tile=64), "tile"),
            (params(w_fmt=OCP), "w_fmt"),
            (params(w_block=[128, 64]), "w_block"),
            (params(qkv_layout="shuffled"), "qkv_layout"),
            (params(o_b_layout="x"), "o_b_layout"),
            (params(act_quant={"group": 64, "fmt": FNUZ, "scale_op": "mul_recip", "q_op": "mul_recip",
                               "eps": 1e-10}), "act_quant"),
            (params(act_quant={"group": 128, "fmt": FNUZ, "scale_op": "mul_recip", "q_op": "mul_recip"}), "eps"),
            (params(q_quant={"group": 128, "fmt": FNUZ, "scale_op": "div", "q_op": "mul_recip"}), "q_quant"),
            (params(o_a_weight_fmt="fp8"), "o_a_weight_fmt"),
            (params(p_fmt="fp16"), "p_fmt"),
            (params(swa_fmt="bf16"), "swa_fmt"),
            (params(swa_fmt=FNUZ, swa_fp8_max=448.0), "swa_fmt"),
            (params(record_amax_floor=0), "record_amax_floor"),
            (params(rms_eps=0), "rms_eps"),
            (params(nan_keys_zero=1), "nan_keys_zero"),
            (params(max_splits=128), "max_splits"),
            (params(overlap="yes"), "overlap"),
            (params(cmp_fmt="bf16"), "cmp_fmt"),
            (params(proj_fmt="bf16"), "proj_fmt"),
            (params(compress_ratio=1), "compress_ratio"),
            (params(compress_ratio=256, overlap=True), "compress_ratio"),
            (params(index_dim=64), "index_dim"),
            (params(index_heads=30), "index_heads"),
            (params(index_heads=128, index_head_scale=128 ** -0.5), "index_heads"),
            (params(key_fmt="bf16"), "key_fmt"),
            (params(iq_fmt=OCP, iq_fp8_max=448.0), "iq_fmt"),
            (params(key_read_fmt="bf16"), "key_read_fmt"),
            (params(key_read_fmt=OCP), "key_read_fmt"),                 # the fp8 MFMA reads e4m3fnuz bytes
            (params(index_heads=40), "index_heads"),                   # MFMA head blocks of 16
            (params(key_entries_per_page=40), "key_entries_per_page"),  # 16-entry score groups share a page
            (params(key_scale="ue8m0x4"), "key_scale"),
            (params(relu_nan="propagate"), "relu_nan"),
            (params(weights_fold_fmt="bf16"), "weights_fold_fmt"),
            (params(index_topk=1 << 20), "index_topk"),
            (params(index_softmax_scale=0), "index_softmax_scale"),
            (params(w_row_strides={"qkv": 1024, "q_b": 500, "o_a": 8192, "o_b": 512, "index_q_b": 512}), "q_b"),
            (params(w_row_strides={"qkv": 1024, "q_b": 512, "o_a": 8192, "o_b": 512}), "index_q_b"),
            (params(w_row_strides={"qkv": 1152, "q_b": 512, "o_a": 8192, "o_b": 512, "index_q_b": 512}), "packed"),
        ]
        for g, frag in cases:
            with self.subTest(frag=frag):
                self.refused(g, frag=frag)

    def test_index_dim_rope(self):
        # index_dim fixed at 128 by the wave layout; rope parity is checked separately
        self.refused(params(index_dim=128, rope_dim=63), frag="rope_dim")

    def test_gfx(self):
        self.refused(params(), gfx="gfx950", frag="gfx")

    def test_width(self):
        # width R > 1 (R decode requests, one row each) fits since the multi-batch change; 0 and > MAX_WIDTH do not
        for w in (2, 3, 4, 6, 7):
            with self.subTest(width=w):
                d = P.derive(spec(width=w), params())
                self.assertTrue(d["ok"], d["reasons"])
                self.assertEqual(d["params"]["WIDTH"], w)
                self.assertTrue(P.derive(spec(), params(), width=w)["ok"])
        self.refused(params(), width=0, frag="width")
        self.refused(params(), op_spec=spec(width=P.MAX_WIDTH + 1), frag="width")

    def test_verify_q(self):
        # a chain verify step: width = R x Q token rows (phase C); Q must divide the width
        for q in (1, 3, 6, 7):
            for r in (1, 2, 4):
                with self.subTest(q=q, r=r):
                    d = P.derive(spec(width=r * q), params(), width=r * q, q_per_req=q)
                    self.assertTrue(d["ok"], d["reasons"])
                    self.assertEqual(d["params"]["WIDTH"], r * q)
                    for key in ("regime", "phase"):
                        s = dict(spec(width=r * q), **{key: "target_verify", "q_per_req": q})
                        self.assertTrue(P.derive(s, params())["ok"], (key, q, r))
        for q, w in ((3, 7), (6, 4), (7, 8), (2, 1)):
            with self.subTest(q=q, width=w):
                self.refused(params(), op_spec=spec(width=w), q_per_req=q, frag="width % q_per_req")
                s = dict(spec(width=w), regime="target_verify", q_per_req=q)
                self.refused(params(), op_spec=s, frag="width % q_per_req")
        for q in (0, -1, True, 2.0, "7"):
            self.refused(params(), op_spec=spec(width=7), q_per_req=q, frag="q_per_req")
        s = dict(spec(width=7), regime="target_verify")
        self.refused(params(), op_spec=s, frag="without op_spec.q_per_req")
        for ph in ("draft", "draft_extend", "prefill", "extend", "idle"):
            for key in ("regime", "phase"):
                self.refused(params(), op_spec=dict(spec(width=7), **{key: ph}), frag=repr(ph))
        s = spec(width=7)
        s["cases"] = [{"sig": "w1_ctx64", "regime": "decode", "width": 1},
                      {"sig": "tv_r1q7_ctx64", "regime": "target_verify", "width": 7, "q_per_req": 7},
                      {"phase": "target_verify", "width": 28, "q_per_req": 7}]
        self.assertTrue(P.derive(s, params(), width=7, q_per_req=7)["ok"])
        self.assertTrue(P.derive(s, params(), width=1)["ok"])
        for bad, frag in (({"sig": "tv_r1q7_ctx64", "regime": "target_verify", "width": 6, "q_per_req": 7},
                           "tv_r1q7_ctx64"),
                          ({"sig": "w4_ctx1", "regime": "decode", "width": 4, "q_per_req": 2}, "w4_ctx1"),
                          ({"sig": "pf", "phase": "prefill", "width": 4}, "'prefill'"),
                          ({"sig": "tv_big", "phase": "target_verify", "width": 70, "q_per_req": 7}, "tv_big")):
            s = spec(width=7)
            s["cases"] = [bad]
            self.refused(params(), op_spec=s, frag=frag)

    def test_decode_q1_spellings_accepted(self):
        for extra in ({"regime": "decode"}, {"phase": "decode"}, {"q_per_req": 1}, {"regime": ""},
                      {"cases": [{"sig": "w4_ctx64_mix", "regime": "decode", "num_reqs": 4, "q_per_req": 1}]}):
            with self.subTest(extra=extra):
                s = dict(spec(width=4), **extra)
                self.assertTrue(P.derive(s, params(), q_per_req=1)["ok"])

    def test_hidden(self):
        self.refused(params(), op_spec=spec(hidden=1000), frag="hidden")

    def test_ports(self):
        s = spec()
        s["inputs"] = s["inputs"][1:]
        self.refused(params(), op_spec=s, frag="inputs")
        s = spec()
        s["outputs"] = s["outputs"] * 2
        self.refused(params(), op_spec=s, frag="outputs")
        s = spec()
        s["outputs"][0]["shape"] = "[w,2048]"
        self.refused(params(), op_spec=s, frag="hidden size")

    def test_allreduce_round(self):
        s = spec(tp=2)
        s["allreduce"] = {"round": "stochastic"}
        self.refused(params(), op_spec=s, frag="allreduce")

    def test_weight_and_cache_paths(self):
        g = params()
        del g["weights"]["index_q_b"]
        self.refused(g, frag="index_q_b")
        g = params()
        g["weights"]["qkv"] = "m.not_listed"
        self.refused(g, frag="op_spec.weights")
        g = params()
        del g["caches"]["index_key"]
        self.refused(g, frag="index_key")
        self.refused(params(weights=[]), frag="weights")

    def test_lds_limit(self):
        orig = P.LDS_LIMIT
        try:
            P.LDS_LIMIT = 1024
            self.refused(params(), frag="LDS")
        finally:
            P.LDS_LIMIT = orig


class WidthTest(unittest.TestCase):
    """Width R > 1: one filled copy serves every width (only WIDTH differs), the scratch estimate scales the flags
    (a region per row) and keeps ws (the rows share it); width 1 derives exactly as before."""

    W1_ESTIMATE = {"note": "plus 4 B per compressed entry of the index-key cache (indexer keys) in ws"}

    def test_params_equal_but_width(self):
        for sel in P.SELECTS:
            base = P.derive(spec(), params(sel))
            self.assertTrue(base["ok"], base["reasons"])
            for w in (3, 6, 7):
                with self.subTest(select=sel, width=w):
                    d = P.derive(spec(), params(sel), width=w)
                    self.assertTrue(d["ok"], d["reasons"])
                    self.assertEqual({k: v for k, v in d["params"].items() if k != "WIDTH"},
                                     {k: v for k, v in base["params"].items() if k != "WIDTH"})
                    self.assertEqual(d["params"]["WIDTH"], w)

    def test_estimate_scales_the_flags_only(self):
        e1 = P.derive(spec(), params())["estimate"]
        self.assertEqual(e1["note"], self.W1_ESTIMATE["note"])
        self.assertEqual(e1["scratch"][1]["elems"], 8 * P.MAX_BLOCKS)
        for w in (3, 7):
            with self.subTest(width=w):
                e = P.derive(spec(), params(), width=w)["estimate"]
                self.assertEqual(e["lds_bytes"], e1["lds_bytes"])
                self.assertEqual(e["vgpr"], e1["vgpr"])
                self.assertEqual(e["scratch"][0], e1["scratch"][0])                   # ws shared by the rows
                self.assertEqual(e["scratch"][1]["elems"], w * e1["scratch"][1]["elems"])
                self.assertEqual(e["scratch_bytes"] - e1["scratch_bytes"], (w - 1) * 8 * 8 * P.MAX_BLOCKS)
                self.assertIn("read once per row", e["note"])

    def test_width_one_render_unchanged(self):
        """The width-1 parameter block (and so the filled source) is what it was before the multi-batch change:
        no new parameter, WIDTH 1."""
        p = P.derive(spec(), params())["params"]
        self.assertEqual(p["WIDTH"], 1)
        self.assertNotIn("Q_PER_REQ", P.ORDER)
        self.assertEqual(sorted(p), sorted(P.ORDER))
        src = P.template_source()
        f1 = P.fill(src, p).splitlines()
        f4 = P.fill(src, P.derive(spec(), params(), width=4)["params"]).splitlines()
        self.assertEqual([(a, b) for a, b in zip(f1, f4) if a != b], [("WIDTH = 1", "WIDTH = 4")])

    def test_stage_templates_match_widths(self):
        """stage_templates.match over widths [1, 4]: ok, one filled copy (WIDTH 1) and an estimate per width."""
        scripts = os.path.normpath(os.path.join(TDIR, "..", "..", "..", "skills", "layer-contract", "tools"))
        ST = _load("_slat_stage_templates", os.path.join(scripts, "stage_templates.py"))
        s = spec()
        s["widths"] = [1, 4]
        m = ST.match({"id": "attn", "template": {"op": "sparse_latent_attn", "op_params": params()}}, s,
                     {"gfx": "gfx942", "framework": {"name": "vllm"}})
        self.assertTrue(m["ok"], m["reasons"])
        self.assertEqual(m["params"]["WIDTH"], 1)
        self.assertEqual(sorted(m["estimate"]), ["1", "4"])
        # verify steps (phase C): the same filled copy, one estimate per verify width; a Q that does not divide is
        # refused
        for q in (3, 6, 7):
            s["cases"] = [{"phase": "decode", "width": 1, "q_per_req": 1},
                          {"phase": "target_verify", "width": q, "q_per_req": q},
                          {"phase": "target_verify", "width": 4 * q, "q_per_req": q}]
            m = ST.match({"id": "attn", "template": {"op": "sparse_latent_attn", "op_params": params()}}, s,
                         {"gfx": "gfx942", "framework": {"name": "vllm"}})
            self.assertTrue(m["ok"], m["reasons"])
            self.assertEqual(m["params"]["WIDTH"], 1)
            self.assertEqual(m["verify_cases"], [{"phase": "target_verify", "width": q, "q_per_req": q},
                                                 {"phase": "target_verify", "width": 4 * q, "q_per_req": q}])
            self.assertEqual(sorted(m["estimate"]), sorted(["1", "4", f"target_verify_w{q}_q{q}",
                                                            f"target_verify_w{4 * q}_q{q}"]))
        s["cases"] = [{"phase": "target_verify", "width": 6, "q_per_req": 4}]
        m = ST.match({"id": "attn", "template": {"op": "sparse_latent_attn", "op_params": params()}}, s,
                     {"gfx": "gfx942", "framework": {"name": "vllm"}})
        self.assertFalse(m["ok"])
        self.assertTrue(any("width % q_per_req" in r for r in m["reasons"]), m["reasons"])


class StageSourceTest(unittest.TestCase):
    """The device file's width interface, read as source (no flydsl here; tests/test_mt_template_compile.py
    builds it)."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(TDIR, "stage_sparse_latent_attn.py")) as fh:
            cls.src = fh.read()
        cls.tree = ast.parse(cls.src)

    def fn(self, name):
        return next(n for n in self.tree.body if isinstance(n, ast.FunctionDef) and n.name == name)

    def test_device_function_takes_width_and_row_strides(self):
        f = self.fn("stage_sparse_latent_attn")
        kw = [a.arg for a in f.args.kwonlyargs]
        self.assertEqual(kw[-3:], ["width", "bt_row_strides", "q_per_req"])
        self.assertNotIn("decode width 1 only", self.src)

    def test_launcher_keeps_its_arguments(self):
        f = self.fn("sparse_latent_attn_launcher")
        self.assertEqual([a.arg for a in f.args.args], ["width", "n_blocks", "bt_row_strides", "q_per_req"])
        names = next(n for n in self.tree.body if isinstance(n, ast.Assign) and
                     getattr(n.targets[0], "id", None) == "ARG_NAMES")
        self.assertEqual(len(ast.literal_eval(names.value)), 41)          # the launch ABI is unchanged

    def test_flags_and_bt_args(self):
        self.assertIn("def flags_bytes(width=1):", self.src)
        self.assertIn("FLAGS_ROW_BYTES = N_PHASES * MAX_BLOCKS * 8", self.src)
        self.assertIn('BT_ARGS = ("c_swa_bt",)', self.src)

    def test_mk_stage_passes_row_strides(self):
        with open(os.path.join(TDIR, "mk_stage.py")) as fh:
            ms = fh.read()
        ast.parse(ms)
        self.assertIn("bt_row_strides=rs", ms)
        self.assertIn("_scratch_for(x.device, max_entries, width)", ms)
        self.assertIn("flags_bytes(width)", ms)


class RenderFill(unittest.TestCase):
    def setUp(self):
        self.p = P.derive(spec(), params())["params"]
        self.src = P.template_source()

    def test_round_trip(self):
        for sel in P.SELECTS:
            with self.subTest(select=sel):
                p = P.derive(spec(tp=2), params(sel))["params"]
                self.assertEqual(P.parse_block(P.render(p)), p)
                self.assertEqual(P.parse_block(P.fill(self.src, p)), p)

    def test_template_block_is_neutral_and_parses(self):
        blk = P.parse_block(self.src)
        self.assertEqual(sorted(blk), sorted(P.ORDER))

    def test_fill_parses_and_renames(self):
        out = P.fill(self.src, self.p, device_fn="stage_attn")
        ast.parse(out)
        self.assertNotIn("stage_sparse_latent_attn", out)
        tree = ast.parse(out)
        self.assertIn("stage_attn", [n.name for n in tree.body if isinstance(n, ast.FunctionDef)])

    def test_fill_without_block_raises(self):
        with self.assertRaises(ValueError):
            P.fill("x = 1\n", self.p)

    def test_no_specialisation(self):
        """No model names / model sizes in the code a fill copies."""
        for f in ("stage_sparse_latent_attn.py", "mk_stage.py", "params.py"):
            with open(os.path.join(TDIR, f)) as fh:
                text = fh.read().lower()
            with self.subTest(file=f):
                for word in ("deepseek", "dsv4", "v4-flash", "glm", "minimax", "qwen", "kimi", "csa_moe"):
                    self.assertNotIn(word, text)

    def test_mk_stage_import_renamed(self):
        with open(os.path.join(TDIR, "mk_stage.py")) as fh:
            entry = fh.read()
        out = re.sub(r"\bstage_sparse_latent_attn\b", "stage_attn", entry)
        ast.parse(out)
        self.assertIn("import stage_attn as _stage_module", out)


if __name__ == "__main__":
    unittest.main()
