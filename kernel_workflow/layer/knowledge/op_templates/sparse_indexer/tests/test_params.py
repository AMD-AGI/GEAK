"""CPU tests of sparse_indexer/params.py (stdlib + unittest; no GPU, no torch)."""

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


P = _load("sparse_indexer_params", os.path.join(TDIR, "params.py"))

FNUZ = "fp8_e4m3fnuz"


def port(n, shape, dt):
    return {"name": n, "shape": shape, "dtype": dt}


def dsa(width=1, **over):
    """A GLM-like relu_weighted_sum token indexer with a fold and a scores output."""
    spec = {"inputs": [port("q", f"[{width}, 32, 128]", FNUZ), port("weights", f"[{width}, 32]", "fp32"),
                       port("k_new", f"[{width}, 128]", "fp32")],
            "outputs": [port("topk_indices", f"[{width}, 2048]", "int32"),
                        port("topk_scores", f"[{width}, 2048]", "fp32")],
            "weights": [], "widths": [width]}
    op = {"granularity": "token", "block_size": 1, "score": "relu_weighted_sum", "topk": 2048, "force_first": 0,
          "force_local": 0, "q_fmt": FNUZ, "k_fmt": FNUZ, "k_scale": "fp32_per_token", "k_layout": "shuffle16",
          "cache_block": 16, "bt_stride": 8200, "k_strides": {"page": 2112}, "max_len": 131200, "kv_write": "fold",
          "k_quant": "ue8m0", "fp8_max": 224.0}
    op.update(over)
    return spec, op


def blockmax(heads=4, width=3, out3=True, **over):
    k = 8
    oshape = f"[{width}, {heads}, {k}]" if out3 else f"[{width}, {k}]"
    spec = {"inputs": [port("q", f"[{width}, {heads}, 64]", "bf16")],
            "outputs": [port("topk_indices", oshape, "int32"), port("topk_scores", oshape, "fp32")],
            "weights": [], "widths": [width]}
    op = {"granularity": "block", "block_size": 64, "score": "block_max", "topk": k, "force_first": 1,
          "force_local": 2, "q_fmt": "bf16", "k_fmt": "bf16", "k_scale": "", "k_layout": "rows", "cache_block": 64,
          "bt_stride": 48, "k_strides": {"page": 4672, "pos": 72}, "max_len": 3000, "kv_write": "none"}
    op.update(over)
    return spec, op


class DeriveTest(unittest.TestCase):
    def ok(self, spec, op, **kw):
        r = P.derive(spec, op, **kw)
        self.assertTrue(r["ok"], r["reasons"])
        return r

    def bad(self, spec, op, pat, **kw):
        r = P.derive(spec, op, **kw)
        self.assertFalse(r["ok"])
        self.assertTrue(any(re.search(pat, x) for x in r["reasons"]), r["reasons"])
        return r

    def test_dsa_derives(self):
        r = self.ok(*dsa())
        p = r["params"]
        self.assertEqual((p["N_HEADS"], p["HEAD_DIM"], p["TOPK"], p["H_SEL"]), (32, 128, 2048, 1))
        self.assertEqual((p["Q_PORT"], p["W_PORT"], p["KN_PORT"], p["IDX_PORT"], p["SC_PORT"]),
                         ("q", "weights", "k_new", "topk_indices", "topk_scores"))
        self.assertEqual(p["K_PAGE_BYTES"], 2112)
        self.assertEqual(p["KN_FMT"], "fp32")
        self.assertFalse(p["SCORES_FIRST"])

    def test_blockmax_derives_per_head(self):
        p = self.ok(*blockmax())["params"]
        self.assertEqual((p["H_SEL"], p["IDX_3D"], p["W_PORT"], p["KN_PORT"]), (4, True, "", ""))
        self.assertEqual((p["K_PAGE_BYTES"], p["K_POS_BYTES"]), (4672 * 2, 72 * 2))

    def test_every_required_key_is_required(self):
        spec, op = dsa()
        for k in P.required_for(op):
            o = dict(op)
            o.pop(k)
            self.bad(spec, o, re.escape(repr(k)))

    def test_required_for_fold(self):
        self.assertIn("k_quant", P.required_for({"kv_write": "fold"}))
        self.assertIn("fp8_max", P.required_for({"kv_write": "fold"}))
        self.assertNotIn("k_quant", P.required_for({"kv_write": "none"}))
        self.assertEqual(set(P.REQUIRED) | {"k_quant", "fp8_max"}, set(P.required_for({"kv_write": "fold"})))

    def test_scratch_estimate(self):
        r = self.ok(*dsa())
        est = r["estimate"]
        names = {x["name"]: x for x in est["scratch"]}
        g = P.geometry(r["params"])
        self.assertEqual(names["idx_keys"], {"name": "idx_keys", "dtype": "u32", "elems": g["maxc"]})
        self.assertTrue(g["filter"])
        self.assertEqual(names["idx_flags"]["elems"], g["nch"] + g["nfg"])
        self.assertEqual(names["idx_lkeys"]["elems"], g["nfg"] * 2048)
        self.assertEqual(names["idx_lidx"]["dtype"], "i32")
        self.assertEqual(est["scratch_bytes"], P.scratch_bytes(est["scratch"]))
        self.assertGreaterEqual(g["maxc"], 131200)
        self.assertEqual(est["tasks"], g["nch"] + g["nfg"] + 1)

    def test_no_filter_for_short_rows_or_per_head(self):
        g = P.geometry(self.ok(*blockmax())["params"])
        self.assertFalse(g["filter"])
        self.assertEqual({x["name"] for x in self.ok(*blockmax())["estimate"]["scratch"]}, {"idx_keys", "idx_flags"})
        spec, op = dsa(max_len=8000, bt_stride=500)
        g = P.geometry(self.ok(spec, op)["params"])
        self.assertFalse(g["filter"])
        self.assertEqual(g["tasks"], g["nch"] + 1)

    def test_scratch_scales_with_width(self):
        a = self.ok(*dsa(width=1))["estimate"]["scratch"][0]["elems"]
        b = self.ok(*dsa(width=2))["estimate"]["scratch"][0]["elems"]
        self.assertEqual(b, 2 * a)

    def test_params_do_not_change_with_width(self):
        a = self.ok(*dsa(width=1))["params"]
        b = self.ok(*dsa(width=4))["params"]
        self.assertEqual({k: v for k, v in a.items() if k != "WIDTH"}, {k: v for k, v in b.items() if k != "WIDTH"})

    # --- rejections -----------------------------------------------------------------------------------

    def test_fp8_not_the_archs(self):
        self.bad(*dsa(), r"gfx950's fp8", gfx="gfx950")

    def test_q_and_k_formats_must_match(self):
        spec, op = dsa(q_fmt="bf16")
        self.bad(spec, op, "one MFMA type")

    def test_packed_needs_fp8_and_scale(self):
        self.bad(*dsa(k_scale=""), "packs fp8 values and an fp32 scale")

    def test_rows_needs_bf16_without_scale(self):
        spec, op = blockmax(k_scale="fp32_per_token")
        self.bad(spec, op, "plain bf16 element cache")

    def test_blockmax_needs_block_granularity(self):
        self.bad(*blockmax(granularity="token", block_size=1), "granularity must be 'block'")

    def test_block_sizes(self):
        self.bad(*blockmax(block_size=8), "multiple of 16")
        self.bad(*blockmax(block_size=48), "power of two")
        spec, op = dsa(granularity="block", block_size=6)
        self.bad(spec, op, "4, 8 or a multiple of 16")
        self.ok(*dsa(granularity="block", block_size=4))
        self.ok(*dsa(granularity="block", block_size=32))

    def test_token_granularity_is_block_one(self):
        self.bad(*dsa(block_size=4), "block_size 1")

    def test_topk_must_match_the_output(self):
        self.bad(*dsa(topk=1024), "disagrees")

    def test_forced_must_fit(self):
        self.bad(*blockmax(force_first=5, force_local=4), "do not fit")
        self.bad(*blockmax(force_first=-1), "non-negative")

    def test_per_head_selection_needs_a_head_axis(self):
        spec, op = blockmax(out3=False)
        self.bad(spec, op, r"must be \[rows, 4, k\]")
        spec, op = blockmax(heads=1, out3=False)
        self.ok(spec, op)

    def test_one_selection_per_row_is_two_dims(self):
        spec, op = dsa()
        spec["outputs"] = [port("topk_indices", "[1, 4, 2048]", "int32")]
        self.bad(spec, op, r"must be \[rows, k\]")

    def test_scores_shape_matches(self):
        spec, op = dsa()
        spec["outputs"][1]["shape"] = "[1, 1024]"
        self.bad(spec, op, "not the index output's shape")

    def test_cache_block_multiple_of_16(self):
        self.bad(*dsa(cache_block=8, k_strides={"page": 8 * 132}), "multiple of 16")

    def test_page_too_short(self):
        self.bad(*dsa(k_strides={"page": 2048}), "shorter than")

    def test_rows_strides(self):
        self.bad(*blockmax(k_strides={"page": 4672}), r"\{page, pos\}")
        self.bad(*blockmax(k_strides={"page": 4672, "pos": 60}), "overlap")
        self.bad(*blockmax(k_strides={"page": 4672, "pos": 68}), "16-byte")

    def test_fold_rules(self):
        self.bad(*dsa(k_quant="cast"), "plain cast")
        self.bad(*dsa(fp8_max=0.0), "positive fp8_max")
        spec, op = dsa()
        spec["inputs"] = spec["inputs"][:2]
        self.bad(spec, op, "current token's index key")
        spec, op = blockmax(kv_write="fold", k_quant="ue8m0", fp8_max=224.0)
        spec["inputs"].append(port("k_new", "[3, 64]", "fp32"))
        self.bad(spec, op, "packed k_layout")
        spec, op = dsa(kv_write="none")
        self.bad(spec, op, "with kv_write 'none'")

    def test_fold_head_dim(self):
        spec, op = dsa()
        spec["inputs"] = [port("q", "[1, 32, 256]", FNUZ), port("weights", "[1, 32]", "fp32"),
                          port("k_new", "[1, 256]", "fp32")]
        self.bad(spec, op, "1 or 2")

    def test_relu_needs_weights_and_blockmax_has_none(self):
        spec, op = dsa()
        spec["inputs"] = [spec["inputs"][0], spec["inputs"][2]]
        self.bad(spec, op, "head weights")
        spec, op = blockmax()
        spec["inputs"].append(port("weights", "[3, 4]", "fp32"))
        self.bad(spec, op, "which has none")

    def test_head_dim_bytes(self):
        spec, op = blockmax()
        spec["inputs"] = [port("q", "[3, 4, 48]", "bf16")]
        op["k_strides"] = {"page": 64 * 48, "pos": 48}
        self.bad(spec, op, "multiple of 64 bytes")

    def test_score_fmt(self):
        self.bad(*dsa(score_fmt="bf16"), "rounded logits")
        self.ok(*dsa(score_fmt=""))

    def test_tp_and_weights_refused(self):
        spec, op = dsa()
        spec["tp"] = 2
        self.bad(spec, op, "tp 2")
        spec, op = dsa()
        spec["weights"] = ["self_attn.indexer.wq_b.weight"]
        self.bad(spec, op, "reads no layer weight")

    def test_threads(self):
        spec, op = dsa()
        spec["skeleton"] = {"threads": 192}
        self.bad(spec, op, "THREADS 192")
        spec["skeleton"] = {"threads": 512}
        self.assertEqual(self.ok(spec, op)["params"]["THREADS"], 512)

    def test_budget(self):
        spec, op = dsa()
        spec["skeleton"] = {"budget": {"vgpr": 64}}
        self.bad(spec, op, "over the skeleton's budget")

    def test_port_name_collision(self):
        spec, op = dsa()
        spec["inputs"][0]["name"] = "lane"
        spec["outputs"][0]["name"] = "tid"
        self.bad(spec, op, "collides")

    def test_positional_ports(self):
        spec, op = dsa()
        spec["inputs"] = [port("iq", "[1, 32, 128]", FNUZ), port("hw", "[1, 32]", "fp32"),
                          port("kk", "[1, 128]", "fp32")]
        spec["outputs"] = [port("sel_scores", "[1, 2048]", "fp32"), port("sel", "[1, 2048]", "int32")]
        p = self.ok(spec, op)["params"]
        self.assertEqual((p["Q_PORT"], p["W_PORT"], p["KN_PORT"], p["IDX_PORT"], p["SC_PORT"], p["SCORES_FIRST"]),
                         ("iq", "hw", "kk", "sel", "sel_scores", True))

    def test_extra_input_refused(self):
        spec, op = dsa()
        spec["inputs"].append(port("hidden", "[1, 6144]", "bf16"))
        self.bad(spec, op, "reads nothing else")

    def test_port_kinds(self):
        spec, op = dsa()
        spec["skeleton"] = {"inputs": {"q": {"kind": "handoff"}, "weights": {"kind": "layer_input"}},
                            "outputs": {"topk_indices": {"kind": "handoff"}, "topk_scores": {"kind": "layer_output"}}}
        p = self.ok(spec, op)["params"]
        self.assertEqual((p["Q_HANDOFF"], p["W_HANDOFF"], p["KN_HANDOFF"], p["IDX_HANDOFF"], p["SC_HANDOFF"]),
                         (True, False, True, True, False))

    def test_cache_key(self):
        spec, op = dsa()
        spec["cache"] = "indexer.k_cache"
        self.assertEqual(self.ok(spec, op)["params"]["CACHE_KEY"], "indexer.k_cache")


class PortsTest(unittest.TestCase):
    def test_skeleton_ports_row_selection(self):
        p = P.derive(*dsa(width=2))["params"]
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["inputs"]["q"], {"unit": {"dim": 1, "size": 1}, "tiles": 32, "kind": "handoff"})
        self.assertEqual(sp["inputs"]["weights"]["unit"], {"dim": 1, "size": 16})
        self.assertEqual(sp["inputs"]["weights"]["tiles"], 2)
        self.assertEqual(sp["inputs"]["k_new"]["tiles"], 8)
        self.assertEqual(sp["outputs"]["topk_indices"], {"unit": {"dim": 0, "size": 1}, "tiles": 2, "kind": "handoff"})
        self.assertEqual(sp["outputs"]["topk_scores"]["tiles"], 2)
        self.assertEqual(sp["tasks"], P.geometry(p)["tasks"])

    def test_skeleton_ports_head_selection(self):
        p = P.derive(*blockmax())["params"]
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["outputs"]["topk_indices"], {"unit": {"dim": 1, "size": 1}, "tiles": 4, "kind": "handoff"})
        self.assertEqual(set(sp["inputs"]), {"q"})

    def test_small_head_count_weights_one_tile(self):
        spec, op = dsa()
        spec["inputs"] = [port("q", "[1, 8, 128]", FNUZ), port("weights", "[1, 8]", "fp32"),
                          port("k_new", "[1, 128]", "fp32")]
        p = P.derive(spec, op)["params"]
        self.assertEqual(P.skeleton_ports(p)["inputs"]["weights"], {"unit": {"dim": 1, "size": 8}, "tiles": 1,
                                                                    "kind": "handoff"})


class RenderFillTest(unittest.TestCase):
    def test_render_round_trips(self):
        p = P.derive(*dsa())["params"]
        block = P.render(p)
        env = {}
        exec(block, env)
        for k in P.ORDER:
            self.assertEqual(env[k], p[k], k)
        self.assertEqual(set(P.ORDER), set(P.NOTES))
        self.assertEqual(set(P.ORDER), set(p))

    def test_fill_renames_and_parses(self):
        spec, op = dsa()
        spec["inputs"] = [port("index_q", "[1, 32, 128]", FNUZ), port("index_weights", "[1, 32]", "fp32"),
                          port("index_k", "[1, 128]", "fp32")]
        spec["outputs"] = [port("topk_idx", "[1, 2048]", "int32"), port("topk_val", "[1, 2048]", "fp32")]
        p = P.derive(spec, op)["params"]
        out = P.fill(P.template_source(), p, device_fn="stage_s_indexer")
        tree = ast.parse(out)
        self.assertNotIn("stage_sparse_indexer", out)
        fns = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("stage_s_indexer", fns)
        for arg in P.PORT_ARGS:
            self.assertNotRegex(out, rf"\b{arg}\b")
        lits = {n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr in ("wait", "wait_all", "publish")
                and getattr(n.func.value, "id", "") == "io"}
        self.assertEqual(lits, {"index_q", "index_weights", "index_k", "topk_idx", "topk_val"})

    def test_fill_drops_the_io_of_absent_ports(self):
        p = P.derive(*blockmax())["params"]
        p = dict(p, SC_PORT="")
        out = P.fill(P.template_source(), p)
        tree = ast.parse(out)
        lits = {n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr in ("wait", "wait_all", "publish")
                and getattr(n.func.value, "id", "") == "io"}
        self.assertEqual(lits, {"q", "topk_indices"})

    def test_fill_needs_the_block(self):
        with self.assertRaises(ValueError):
            P.fill("x = 1\n", P.derive(*dsa())["params"])

    def test_template_has_one_block_and_device_fn(self):
        src = P.template_source()
        self.assertEqual(len(P.BLOCK_RE.findall(src)), 1)
        self.assertIn("def stage_sparse_indexer(", src)


class ConstantsTest(unittest.TestCase):
    def test_conditional_keys_are_known(self):
        for switch, by in P.CONDITIONAL_REQUIRED.items():
            self.assertIn(switch, P.REQUIRED)
            for keys in by.values():
                for k in keys:
                    self.assertNotIn(k, P.REQUIRED)

    def test_off_values(self):
        self.assertEqual(P.OFF_VALUES, {"SCORE_FMT": [""]})
        self.assertEqual(P.OPTIONAL, ("score_fmt",))

    def test_stage_constants_mirror_geometry(self):
        """The stage computes its chunking from its parameter block exactly like params.geometry."""
        src = P.template_source()
        self.assertRegex(src, rf"(?m)^FSPAN = {P.FSPAN}\b")
        for name in ("SEG", "CT", "NCH", "MAXC", "NFG", "FILTER"):
            self.assertRegex(src, rf"(?m)^{name} = ", name)
        for spec, op in (dsa(), blockmax(), blockmax(heads=1, out3=False)):
            p = P.derive(spec, op)["params"]
            env = {}
            exec(P.render(p), env)
            nw = env["THREADS"] // 64
            b = env["BLOCK_SIZE"] if env["GRANULARITY"] == "block" else 1
            seg = max(16, b)
            ct = seg * nw * max(1, P.CT_TARGET // (seg * nw))
            self.assertRegex(src, rf"(?m)^CT_TARGET = {P.CT_TARGET}\b")
            g = P.geometry(p)
            self.assertEqual((g["seg"], g["ct"], g["nch"], g["maxc"]),
                             (seg, ct, -(-env["MAX_LEN"] // ct), -(-env["MAX_LEN"] // ct) * ct // b))


if __name__ == "__main__":
    unittest.main()
