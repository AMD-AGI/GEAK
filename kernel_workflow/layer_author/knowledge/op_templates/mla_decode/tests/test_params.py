"""mla_decode template: parameter derivation, rejections and the source fill (CPU, stdlib only)."""

import ast
import copy
import importlib.util
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.dirname(HERE)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TDIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load("params")
M = _load("op_model")

IK, SEP, PF8 = "dsv3_tp8_fp8_inkernel", "kimi_tp8_bf16_separate_w2", "dsv3_tp4_fp8_pfp8_w3"
SPL = "fp8raw_splits256_w1"


def _spec(name, **skeleton):
    s = M.op_spec(name)
    if skeleton:
        s["skeleton"] = skeleton
    return s


class DeriveTest(unittest.TestCase):
    def _ok(self, name, spec=None, op_params=None, gfx="gfx942"):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name), gfx=gfx)
        self.assertTrue(r["ok"], r["reasons"])
        return r

    def _rejects(self, name, why, *, spec=None, op_params=None, gfx="gfx942"):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name), gfx=gfx)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])
        return r

    def test_every_bench_shape_fits(self):
        for name in M.shape_names():
            for w in M.widths(name):
                with self.subTest(shape=name, width=w):
                    r = P.derive(M.op_spec(name, width=w), M.op_params(name), gfx="gfx942", width=w)
                    self.assertTrue(r["ok"], r["reasons"])
                    p, e = r["params"], r["estimate"]
                    self.assertEqual(set(p), set(P.ORDER))
                    self.assertEqual(p["WIDTH"], w)
                    g = P.geometry(p)
                    self.assertEqual(e["tasks"], 2 * p["N_HEADS"] + w * g["ng"] * g["nc"])
                    self.assertEqual(e["lds_bytes"], P.lds_bytes(p))
                    self.assertEqual(e["scratch_bytes"], 0)
                    self.assertEqual(e["heads_per_task"] * g["ng"], p["N_HEADS"])

    def test_lds_formula_matches_the_measured_allocation(self):
        # .amdhsa_group_segment_fixed_size of the 256-thread gfx942 builds ($SCR/U3/isa_final)
        measured = {IK: 51776, SEP: 52352, PF8: 35392, SPL: 51776}
        for name, lds in measured.items():
            with self.subTest(shape=name):
                self.assertEqual(P.derive(M.op_spec(name), M.op_params(name))["estimate"]["lds_bytes"], lds)

    def test_vgpr_estimate_bounds_the_measured_builds(self):
        # .amdhsa_next_free_vgpr (VGPRs + AGPRs) of the gfx942 builds ($SCR/U3/isa_final, isa_t512)
        measured = {(IK, 256): 363, (SEP, 256): 262, (PF8, 256): 376, (SPL, 256): 361, (IK, 512): 254}
        for (name, threads), vgpr in measured.items():
            with self.subTest(shape=name, threads=threads):
                r = P.derive(_spec(name, threads=threads), M.op_params(name))
                self.assertTrue(r["ok"], r["reasons"])
                est = r["estimate"]["vgpr"]
                self.assertGreaterEqual(est, vgpr)
                self.assertLessEqual(est, vgpr * 1.15)

    def test_paths_that_spill_above_256_threads_are_refused(self):
        # measured at 512 threads: the bf16-as-stored path 56 bytes of scratch, the three-part path 648
        for name in (SEP, PF8):
            with self.subTest(shape=name):
                self._rejects(name, "512 threads leave 256 per wave", spec=_spec(name, threads=512))

    def test_geometry_of_the_bench_shapes(self):
        g = {n: P.geometry(P.derive(M.op_spec(n), M.op_params(n))["params"]) for n in (IK, SEP, PF8, SPL)}
        self.assertEqual((g[IK]["hg"], g[IK]["ng"], g[IK]["nc"], g[IK]["tasks"]), (16, 1, 128, 160))
        self.assertEqual((g[SEP]["hg"], g[SEP]["ng"], g[SEP]["nc"], g[SEP]["tasks"]), (8, 1, 1, 18))
        self.assertEqual((g[PF8]["hg"], g[PF8]["ng"], g[PF8]["nc"], g[PF8]["tasks"]), (16, 2, 4, 88))
        # more fixed splits than chunks: a chunk walks two splits
        self.assertGreater(M.op_params(SPL)["splits_max"], P.CHUNK_CAP)
        self.assertEqual((g[SPL]["c_parts"], g[PF8]["c_parts"], g[SEP]["raw_bf16"]), (1, 3, True))

    def test_tile_must_be_whole_mfma_blocks(self):
        op = M.op_params(IK)
        op["tile"] = 24
        self._rejects(IK, "tile 24 is not a multiple of 16", op_params=op)

    def test_lds_over_the_cap(self):
        # a bf16 cache at tile 64: a round stages 64 positions per wave
        op = M.op_params(SEP)
        op["tile"] = 64
        self._rejects(SEP, "is over 65536", op_params=op)

    def test_latent_span_per_wave(self):
        s = M.op_spec(SEP)
        s["inputs"][2]["shape"] = "[2, 576]"
        s["outputs"][0]["shape"] = "[2, 8, 576]"
        s["skeleton"] = {"threads": 512}
        op = M.op_params(SEP)
        op["kv_strides"] = {"page": 64 * 704, "pos": 704, "rope_offset": 640}
        self._rejects(SEP, "LATENT 576 is not a multiple of 512", spec=s, op_params=op)

    def test_the_bench_is_all_foreign_and_covers_the_hidden_axes(self):
        names = M.shape_names(include_test_model=False)
        self.assertGreaterEqual(len(names), 3)
        ps = {n: M.op_params(n) for n in names}
        self.assertEqual({p["kv_fmt"] for p in ps.values()}, {"bf16", "fp8_e4m3fnuz"})
        self.assertEqual({M.SHAPES[n]["absorb_out"] for n in names}, {"in_kernel", "separate"})
        self.assertEqual({M.widths(n)[0] > 1 for n in names}, {True, False})
        self.assertEqual({M.SHAPES[n]["w_layout"] for n in names}, {"kv_b_view", "contiguous"})
        self.assertEqual({bool(p["split_work"]) for p in ps.values()}, {True, False})

    def test_shapes_come_from_the_spec_and_switches_from_op_params(self):
        p = self._ok(IK)["params"]
        self.assertEqual((p["N_HEADS"], p["NOPE"], p["ROPE"], p["LATENT"], p["V_DIM"]), (16, 128, 64, 512, 128))
        self.assertEqual(p["ABSORB_OUT"], "in_kernel")
        self.assertEqual((p["TILE"], p["SPLITS_MAX"], p["SPLIT_WORK"], p["P_FMT"]), (16, 608, 512, "bf16"))
        self.assertEqual((p["WUK_HEAD_STRIDE"], p["WUK_NOPE_STRIDE"], p["WUK_LAT_STRIDE"]), (256 * 512, 512, 1))
        self.assertEqual((p["WUV_HEAD_STRIDE"], p["WUV_LAT_STRIDE"], p["WUV_V_STRIDE"]), (256 * 512, 1, 512))
        self.assertEqual(p["KSCALE_PATH"], "self_attn.mla_attn._k_scale")
        s = self._ok(SEP)["params"]
        self.assertEqual((s["ABSORB_OUT"], s["V_DIM"], s["WUV_PATH"], s["KSCALE_PATH"]), ("separate", 0, "", ""))
        self.assertEqual((s["KV_POS_STRIDE"], s["KV_ROPE_OFFSET"]), (640, 576))

    def test_the_skeleton_sets_threads(self):
        r = self._ok(IK, spec=_spec(IK, threads=128))
        self.assertEqual(r["params"]["THREADS"], 128)

    def test_kv_scale_path_falls_back_to_the_w_uk_module(self):
        s = M.op_spec(IK)
        s["weights"] = [w for w in s["weights"] if not w.endswith("_k_scale")]
        self.assertEqual(self._ok(IK, spec=s)["params"]["KSCALE_PATH"], "self_attn.mla_attn._k_scale")

    def test_k_pe_as_rows_one_head_dim(self):
        s = M.op_spec(IK)
        s["inputs"][3]["shape"] = "[1, 1, 64]"
        self._ok(IK, spec=s)

    def test_ports_by_position_when_names_are_unknown(self):
        s = M.op_spec(IK)
        for x, n in zip(s["inputs"], ("a_in", "b_in", "c_in", "d_in")):
            x["name"] = n
        p = self._ok(IK, spec=s)["params"]
        self.assertEqual((p["Q_NOPE_PORT"], p["Q_PE_PORT"], p["KV_C_PORT"], p["K_PE_PORT"]),
                         ("a_in", "b_in", "c_in", "d_in"))

    def test_absorb_out_given_and_agreeing(self):
        op = M.op_params(IK)
        op["absorb_out"] = "in_kernel"
        self._ok(IK, op_params=op)

    # --- every REQUIRED key, and the conditional ones -------------------------------------------

    def test_every_backend_fact_is_required(self):
        for name in (IK, SEP):
            for key in P.required_for(M.op_params(name), M.op_spec(name)):
                with self.subTest(shape=name, missing=key):
                    op = M.op_params(name)
                    del op[key]
                    self._rejects(name, repr(key), op_params=op)

    def test_required_for(self):
        self.assertEqual(P.required_for({"kv_write": "fold"}), list(P.REQUIRED))
        self.assertIn("w_uv_strides", P.required_for({}, M.op_spec(IK)))
        self.assertNotIn("w_uv_strides", P.required_for({}, M.op_spec(SEP)))
        self.assertEqual(set(P.CONDITIONAL_REQUIRED), {"kv_write"})

    # --- one test per rejection rule ----------------------------------------------------------------

    def test_missing_ports(self):
        s = M.op_spec(IK)
        s["inputs"] = s["inputs"][:3]
        self._rejects(IK, "no ['k_pe']", spec=s)

    def test_not_one_output(self):
        s = M.op_spec(IK)
        s["outputs"] = s["outputs"] * 2
        self._rejects(IK, "are not exactly one", spec=s)

    def test_not_one_token_per_row(self):
        s = M.op_spec(IK)
        s["inputs"][0]["shape"] = "[1, 2, 16, 128]"
        self._rejects(IK, "one query token per row", spec=s)

    def test_symbolic_dims_are_out(self):
        s = M.op_spec(IK)
        s["inputs"][2]["shape"] = "[w, L]"
        self._rejects(IK, "constant dims", spec=s)

    def test_port_dtype(self):
        s = M.op_spec(IK)
        s["inputs"][1]["dtype"] = "fp32"
        self._rejects(IK, "reads and writes bf16 ports", spec=s)

    def test_port_kind(self):
        s = _spec(IK, inputs={"q_nope": {"kind": "layer_input"}})
        self._rejects(IK, "is a layer_input", spec=s)

    def test_head_mismatch(self):
        s = M.op_spec(IK)
        s["inputs"][1]["shape"] = "[1, 8, 64]"
        self._rejects(IK, "q_pe has 8 heads", spec=s)

    def test_rope_mismatch(self):
        s = M.op_spec(IK)
        s["inputs"][3]["shape"] = "[1, 32]"
        self._rejects(IK, "k_pe has 32 rope dims", spec=s)

    def test_separate_output_must_be_the_latent(self):
        s = M.op_spec(SEP)
        s["outputs"][0]["shape"] = "[2, 8, 128]"
        self._rejects(SEP, "is 3-D but not", spec=s)

    def test_flat_output_must_divide_into_heads(self):
        s = M.op_spec(IK)
        s["outputs"][0]["shape"] = "[1, 2050]"
        self._rejects(IK, "is not a multiple of 16 heads", spec=s)

    def test_absorb_out_disagreeing(self):
        op = M.op_params(IK)
        op["absorb_out"] = "separate"
        self._rejects(IK, "the stage cut decides it", op_params=op)

    def test_kv_write_none_is_not_in_the_template(self):
        op = M.op_params(IK)
        op["kv_write"] = "none"
        self._rejects(IK, "kv_write 'none' is not one of", op_params=op)

    def test_unknown_kv_format(self):
        op = M.op_params(IK)
        op["kv_fmt"] = "fp16"
        self._rejects(IK, "kv_fmt 'fp16' is not one of", op_params=op)

    def test_fp8_must_be_the_arch_format(self):
        self._rejects(IK, "is not gfx950's fp8", gfx="gfx950")
        op = M.op_params(SEP)
        op["p_fmt"] = "fp8_e4m3fnuz"
        self._rejects(SEP, "p_fmt 'fp8_e4m3fnuz' is not gfx950's fp8", op_params=op, gfx="gfx950")

    def test_bf16_only_switches(self):
        for key in ("kv_scale", "kv_read_fmt", "q_lat_fmt", "o_lat_fmt"):
            with self.subTest(key=key):
                op = M.op_params(IK)
                op[key] = "fp16"
                self._rejects(IK, f"{key} 'fp16' is not one of", op_params=op)

    def test_unknown_p_format(self):
        op = M.op_params(IK)
        op["p_fmt"] = "fp16"
        self._rejects(IK, "p_fmt 'fp16' is not one of", op_params=op)

    def test_scale_on_a_bf16_cache(self):
        op = M.op_params(SEP)
        op["kv_scale"] = "div"
        self._rejects(SEP, "kv_scale is set on a bf16 cache", op_params=op)

    def test_fp8_query_is_out(self):
        op = M.op_params(IK)
        op["q_fmt"] = "fp8_e4m3fnuz"
        self._rejects(IK, "a query quantised to fp8", op_params=op)

    def test_separate_needs_a_bf16_latent(self):
        op = M.op_params(SEP)
        op["o_lat_fmt"] = ""
        self._rejects(SEP, "the latent output port is bf16", op_params=op)

    def test_weight_format(self):
        op = M.op_params(IK)
        op["w_fmt"] = "fp8_e4m3fnuz"
        self._rejects(IK, "only bf16 W_UK / W_UV", op_params=op)

    def test_non_positive_geometry(self):
        for key in ("block_size", "tile", "splits_max", "bt_stride"):
            with self.subTest(key=key):
                op = M.op_params(IK)
                op[key] = 0
                self._rejects(IK, "must all be positive", op_params=op)

    def test_negative_split_work(self):
        op = M.op_params(IK)
        op["split_work"] = -1
        self._rejects(IK, "split_work -1 is negative", op_params=op)

    def test_non_positive_scale(self):
        op = M.op_params(IK)
        op["scale"] = 0.0
        self._rejects(IK, "scale 0.0 is not positive", op_params=op)

    def test_kv_strides_shape(self):
        op = M.op_params(IK)
        op["kv_strides"] = {"page": 1, "head": 1, "pos": 1, "v_offset": 1}
        self._rejects(IK, "is not {page, pos, rope_offset}", op_params=op)

    def test_kv_strides_zero(self):
        op = M.op_params(IK)
        op["kv_strides"] = dict(op["kv_strides"], pos=0)
        self._rejects(IK, "page and pos must be positive", op_params=op)

    def test_rope_inside_the_latent(self):
        op = M.op_params(IK)
        op["kv_strides"] = dict(op["kv_strides"], rope_offset=256)
        self._rejects(IK, "inside the 512 latent dims", op_params=op)

    def test_position_shorter_than_its_parts(self):
        op = M.op_params(IK)
        op["kv_strides"] = dict(op["kv_strides"], pos=512)
        self._rejects(IK, "is shorter than one position's rope_offset", op_params=op)

    def test_page_shorter_than_its_positions(self):
        op = M.op_params(IK)
        op["kv_strides"] = dict(op["kv_strides"], page=576)
        self._rejects(IK, "is shorter than block_size", op_params=op)

    def test_w_uk_strides_shape(self):
        op = M.op_params(IK)
        op["w_uk_strides"] = {"head": 1, "nope": 1}
        self._rejects(IK, "w_uk_strides", op_params=op)

    def test_w_uv_strides_shape(self):
        op = M.op_params(IK)
        op["w_uv_strides"] = {"head": 1, "lat": 0, "v": 1}
        self._rejects(IK, "w_uv_strides", op_params=op)

    def test_reserved_or_bad_port_names(self):
        for bad in ("kv_cache", "not-an-id"):
            with self.subTest(name=bad):
                s = M.op_spec(IK)
                s["outputs"][0]["name"] = bad
                self._rejects(IK, f"port name {bad!r}", spec=s)

    def test_no_w_uk(self):
        s = M.op_spec(IK)
        s["weights"] = [w for w in s["weights"] if not w.endswith("W_UK_T")]
        self._rejects(IK, "no W_UK", spec=s)

    def test_no_w_uv_in_kernel(self):
        s = M.op_spec(IK)
        s["weights"] = [w for w in s["weights"] if not w.endswith("W_UV")]
        self._rejects(IK, "no W_UV", spec=s)

    def test_unknown_weight(self):
        s = M.op_spec(IK)
        s["weights"] = s["weights"] + ["self_attn.o_proj.weight"]
        self._rejects(IK, "not W_UK / W_UV / the cache scale", spec=s)

    def test_threads(self):
        self._rejects(IK, "THREADS 96", spec=_spec(IK, threads=96))

    def test_dims_must_be_wave_multiples(self):
        for idx, shape, why in ((2, "[1, 480]", "LATENT 480"), (1, "[1, 16, 32]", "ROPE 32")):
            with self.subTest(why=why):
                s = M.op_spec(IK)
                s["inputs"][idx]["shape"] = shape
                if idx == 1:
                    s["inputs"][3]["shape"] = "[1, 32]"
                self._rejects(IK, why, spec=s)
        s = M.op_spec(IK)
        s["outputs"][0]["shape"] = "[1, 1536]"           # 16 heads x 96
        self._rejects(IK, "V_DIM 96", spec=s)

    def test_non_positive_nope(self):
        s = M.op_spec(IK)
        s["inputs"][0]["shape"] = "[1, 16, 0]"
        self._rejects(IK, "NOPE 0 is not positive", spec=s)

    def test_non_positive_width(self):
        r = P.derive(M.op_spec(IK), M.op_params(IK), width=0)
        self.assertFalse(r["ok"])
        self.assertTrue(any("width 0" in x for x in r["reasons"]), r["reasons"])

    def test_latent_too_wide_for_the_striping(self):
        s = M.op_spec(SEP)
        s["inputs"][2]["shape"] = "[2, 2048]"
        s["outputs"][0]["shape"] = "[2, 8, 2048]"
        op = M.op_params(SEP)
        op["kv_strides"] = {"page": 64 * 2176, "pos": 2176, "rope_offset": 2112}
        self._rejects(SEP, "latent dims per score lane is over 64", spec=s, op_params=op)

    def test_over_the_skeleton_vgpr_budget(self):
        self._rejects(IK, "over the skeleton's budget 64", spec=_spec(IK, budget={"vgpr": 64}))

    def test_over_the_skeleton_lds_budget(self):
        self._rejects(IK, "bytes of LDS over the skeleton's budget 4096",
                      spec=_spec(IK, budget={"vgpr": 512, "lds_bytes": 4096}))
        r = P.derive(_spec(IK, budget={"vgpr": 512, "lds_bytes": 51776}), M.op_params(IK))
        self.assertTrue(r["ok"], r["reasons"])

    def test_estimate_by_path(self):
        # a bf16 cache read as stored needs fewer registers than a converted one
        a = P.derive(M.op_spec(SEP), M.op_params(SEP))["estimate"]["vgpr"]
        b = P.derive(M.op_spec(IK), M.op_params(IK))["estimate"]["vgpr"]
        self.assertLess(a, b)
        self.assertEqual(P.derive(_spec(IK, threads=512), M.op_params(IK))["estimate"]["vgpr"], P.VGPR_CVT_LOW)


class PortsTest(unittest.TestCase):
    def test_in_kernel_ports(self):
        p = P.derive(M.op_spec(IK), M.op_params(IK))["params"]
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["tasks"], 16 + 128 + 16)
        self.assertEqual(sp["inputs"]["q_nope"], {"unit": {"dim": 1, "size": 1}, "tiles": 16, "kind": "handoff"})
        self.assertEqual(sp["inputs"]["kv_c"], {"unit": {"dim": 1, "size": 16}, "tiles": 32, "kind": "handoff"})
        self.assertEqual(sp["inputs"]["k_pe"]["tiles"], 4)
        self.assertEqual(sp["outputs"]["out"], {"unit": {"dim": 1, "size": 16}, "tiles": 128, "kind": "handoff"})

    def test_separate_ports(self):
        p = P.derive(M.op_spec(SEP), M.op_params(SEP))["params"]
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["outputs"]["out"], {"unit": {"dim": 1, "size": 1}, "tiles": 8, "kind": "handoff"})


class RenderFillTest(unittest.TestCase):
    def _params(self, name=IK):
        return P.derive(M.op_spec(name), M.op_params(name))["params"]

    def test_render_round_trips(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                params = self._params(name)
                block = P.render(params)
                ns = {}
                exec(block, {}, ns)                             # noqa: S102 -- our own rendered literals
                self.assertEqual(ns, params)
                self.assertTrue(block.startswith("# --- parameters"))
                self.assertTrue(block.rstrip().endswith("-"))

    def test_fill_replaces_the_block_and_renames(self):
        params = self._params()
        params = dict(params, Q_NOPE_PORT="qn_in", OUT_PORT="attn_out")
        src = P.fill(P.template_source(), params, device_fn="stage_s_attn")
        tree = ast.parse(src)
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("stage_s_attn", names)
        self.assertNotIn("stage_mla_decode", src)
        self.assertNotRegex(src, r"\bport_(q_nope|q_pe|kv_c|k_pe|out)\b")
        self.assertIn('io.wait("qn_in", h)', src)
        self.assertIn('io.publish("attn_out"', src)
        self.assertIn(P.render(params), src)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "stage_s_attn")
        kw = [a.arg for a in fn.args.kwonlyargs]
        self.assertIn("qn_in", kw)
        self.assertIn("attn_out", kw)

    def test_every_io_call_names_a_port_after_fill(self):
        for name in M.shape_names():
            params = self._params(name)
            src = P.fill(P.template_source(), params, device_fn="stage_x")
            ports = {params[k] for k in P.PORT_ARGS.values()}
            for m in re.finditer(r"io\.(wait|wait_all|publish)\(\"([^\"]+)\"", src):
                self.assertIn(m.group(2), ports, m.group(0))

    def test_fill_needs_the_block(self):
        with self.assertRaises(ValueError):
            P.fill("x = 1\n", self._params())

    def test_template_block_is_placeholder_and_complete(self):
        src = P.template_source()
        block = P.BLOCK_RE.search(src).group(0)
        ns = {}
        exec(block, {}, ns)                                     # noqa: S102
        self.assertEqual(set(ns), set(P.ORDER))

    def test_no_model_names_in_the_template_code(self):
        for f in ("stage_mla_decode.py", "mk_stage.py", "params.py"):
            with open(os.path.join(TDIR, f)) as fh:
                text = fh.read()
            self.assertIsNone(re.search(r"mimo|qwen|deepseek|kimi|muse|3712|3392", text, re.I), f)


class FilesTest(unittest.TestCase):
    def test_provenance(self):
        with open(os.path.join(TDIR, "provenance.json")) as fh:
            prov = json.load(fh)
        self.assertGreaterEqual(prov["version"], 1)
        for k in ("upstream", "verified_on", "known_limits"):
            self.assertIn(k, prov)
        self.assertIn("caveat", prov["verified_on"])
        for u in prov["upstream"]:
            self.assertIn("took", u)
            self.assertIn("did_not_take", u)

    def test_template_md_sections(self):
        with open(os.path.join(TDIR, "template.md")) as fh:
            text = fh.read()
        for h in ("## Does it fit this stage?", "## Parameters", "## The switches that decide", "## Shape of the code",
                  "## Resources", "## Known limits", "## Verification"):
            self.assertIn(h, text)

    def test_mk_stage_imports_what_the_stage_defines(self):
        with open(os.path.join(TDIR, "mk_stage.py")) as fh:
            tree = ast.parse(fh.read())
        imp = next(n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "stage_mla_decode")
        stage = ast.parse(P.template_source())
        defined = {t.id for n in stage.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        defined |= {n.name for n in stage.body if isinstance(n, ast.FunctionDef)}
        for a in imp.names:
            self.assertIn(a.name, defined)

    def test_bench_tolerances_are_derived(self):
        for name in M.shape_names():
            t = M.tol(name)
            self.assertGreater(t["tol"], 0)
            self.assertTrue(t["derivation"])
            st = M.stage_spec(name)
            self.assertEqual(st["kv_write"]["name"], "kv_cache")
            self.assertEqual(copy.deepcopy(st["outputs"][0]["tol"]), t["tol"])



class TpWriteRefusedTest(unittest.TestCase):
    """U1: a tp > 1 stage that writes the latent cache write is refused by derive (the multi-rank bench sums row-parallel
    partials; a per-rank cache / state write is not modelled) -- the same stage at tp 1 derives as before."""

    def test_tp2_is_refused_and_tp1_unchanged(self):
        sel = lambda name: True
        names = [n for n in M.SHAPES if sel(n)]
        self.assertTrue(names)
        for name in names:
            with self.subTest(shape=name):
                spec, ops = M.op_spec(name), M.op_params(name)
                base = P.derive(copy.deepcopy(spec), copy.deepcopy(ops))
                self.assertTrue(base["ok"], base["reasons"])
                self.assertEqual(P.derive(dict(copy.deepcopy(spec), tp=1), copy.deepcopy(ops))["params"], base["params"])
                r = P.derive(dict(copy.deepcopy(spec), tp=2), copy.deepcopy(ops))
                self.assertFalse(r["ok"])
                self.assertTrue(any("tp 2" in x for x in r["reasons"]), r["reasons"])

if __name__ == "__main__":
    unittest.main()
