"""decode_attention template: parameter derivation, rejections and the source fill (CPU, stdlib only)."""

import ast
import copy
import importlib.util
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.dirname(HERE)
REPO = os.path.normpath(os.path.join(TDIR, "..", "..", "..", "..", ".."))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TDIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load("params")
M = _load("op_model")


def _spec(name, **skeleton):
    s = M.op_spec(name)
    if skeleton:
        s["skeleton"] = skeleton
    return s


class DeriveTest(unittest.TestCase):
    def test_every_bench_shape_fits(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                r = P.derive(M.op_spec(name), M.op_params(name), gfx="gfx942")
                self.assertTrue(r["ok"], r["reasons"])
                p, e = r["params"], r["estimate"]
                self.assertEqual(set(p), set(P.ORDER))
                # version 6: one task per (kv head, SPLIT-th of its segments) (every bench group fits one
                # task: <= HMAX heads); SPLIT > 1 declares the merge's stage scratch
                group = p["N_Q_HEADS"] // p["N_KV_HEADS"]
                self.assertLessEqual(group, P.HMAX)
                hg = p["QGROUP"] or group          # a split stage with few tasks narrows its groups (default_qgroup)
                self.assertEqual(e["tasks"], p["N_KV_HEADS"] * (group // hg) * p["SPLIT"])
                self.assertEqual(e["heads_per_task"], hg)
                if p["QGROUP"]:
                    self.assertGreater(p["SPLIT"], 1)
                self.assertEqual(e["split"], p["SPLIT"])
                self.assertEqual(e["vgpr"], P.estimate_vgpr(p))
                self.assertGreater(e["vgpr"], P.VGPR_BASE)
                self.assertEqual((e["lds_bytes"], e["scratch_bytes"]), (P.lds_bytes(p), 4 * P.scratch_elems(p)))
                if p["SPLIT"] > 1:
                    self.assertEqual(e["scratch"], [{"name": "split", "dtype": "u32", "elems": P.scratch_elems(p)}])
                else:
                    self.assertNotIn("scratch", e)
                self.assertLessEqual(e["lds_bytes"], 65536)
                if p["KV_WRITE"] == "fold":
                    self.assertEqual(e["kv_writers"], p["N_KV_HEADS"])

    # .amdhsa_next_free_vgpr / group segment of the stage kernel per bench shape (gfx942, FlyDSL 0.4.0,
    # version 5, THREADS 256), from the ISA dumps of U2 (<dev>/template_dev_v2/U2/isa_mfma): the
    # estimate must not undercut what the kernel uses, and the LDS formula must be the kernel's.
    # threads -> {shape: (VGPRs, LDS bytes)}; no shape spills (scratch 0) at either block size
    MEASURED = {
        256: {"gqa16_fp8_split": (257, 33024), "gqa8_bf16_exact": (248, 16512), "swa_sinks_w2": (269, 4160),
              "mha_bf16_w4": (172, 1088), "fold_gqa4_bf16": (282, 8256), "fold_fp8_swa_xpacked_w2": (339, 4160),
              "fold_mha_split_pad_w3": (238, 2112), "gate_fold_flat_gqa3": (279, 8256),
              "gate_qgate_eager_sinks_w3": (173, 4160), "gate_rms_fold_fp8_v192": (270, 6208),
              "sinkbf16_swa_fold_fp8_w2": (246, 16512), "swa_nosink_split_t128_w2": (266, 6272)},
        512: {"gqa16_fp8_split": (169, 33024), "gqa8_bf16_exact": (173, 16512), "swa_sinks_w2": (156, 4160),
              "mha_bf16_w4": (137, 1088), "fold_gqa4_bf16": (197, 8256), "fold_fp8_swa_xpacked_w2": (234, 4160),
              "fold_mha_split_pad_w3": (154, 2112), "gate_fold_flat_gqa3": (201, 8256),
              "gate_qgate_eager_sinks_w3": (114, 4160), "gate_rms_fold_fp8_v192": (228, 6208),
              "sinkbf16_swa_fold_fp8_w2": (165, 16512), "swa_nosink_split_t128_w2": (237, 6272)},
    }

    def test_the_estimate_covers_the_measured_kernel(self):
        for threads, table in self.MEASURED.items():
            for name, (vgpr, lds) in table.items():
                with self.subTest(shape=name, threads=threads):
                    e = P.derive(_spec(name, threads=threads), M.op_params(name))["estimate"]
                    self.assertGreaterEqual(e["vgpr"], vgpr)
                    self.assertEqual(e["lds_bytes"], lds)
                    self.assertEqual(e["vgpr_by_threads"][str(threads)], e["vgpr"])
                    if threads > P.FULL_VGPR_THREADS:
                        # the capped round fits the 256-VGPR wave at 512 threads
                        self.assertLessEqual(e["vgpr"], 256)

    def test_the_kernel_mirrors_the_capped_round(self):
        src = P.template_source()
        self.assertEqual(P.FULL_VGPR_THREADS, 256)
        self.assertIn("POSW = max(TILE, WAVE if THREADS <= 256 else WAVE // 2)", src)
        self.assertIn("V_EARLY = THREADS <= 256", src)
        self.assertIn("RS = min(NW, 4)", src)

    def test_heads_per_task(self):
        self.assertEqual(P.HMAX, 16)
        for group, hg in ((1, 1), (2, 2), (6, 6), (8, 8), (16, 16), (24, 12), (32, 16), (20, 10), (17, 1)):
            with self.subTest(group=group):
                self.assertEqual(P.heads_per_task(group), hg)
        p = {"N_Q_HEADS": 64, "N_KV_HEADS": 2}
        self.assertEqual(P.n_tasks(p), 4)                     # 32 heads per kv head: two tasks of 16

    def test_the_kernel_mirrors_the_task_split(self):
        src = P.template_source()
        self.assertIn(f"HMAX = {P.HMAX} ", src)
        self.assertIn("HG = QGROUP or max(c for c in range(1, min(GROUP, HMAX) + 1) if GROUP % c == 0)", src)
        self.assertIn("TASKS = N_KV_HEADS * CHUNKS * SPLIT", src)
        self.assertIn("SPT = SEGMENTS // SPLIT", src)
        self.assertIn(f"REC = V_DIM + {P.REC_PAD}", src)
        self.assertIn("SCRATCH_ELEMS = FLAG_OFF // 4 + 2 * TASKS", src)
        # the per-task tile range of params.split_tiles, and the owner = the last split (the highest index)
        for line in ("span = _mul(tps, _ci32(SPT))", "t_lo = _mul(sp, span)",
                     "t_hi = arith.MinSIOp(_mul(arith.AddIOp(sp, _ci32(1)).result, span), n_tiles).result",
                     "tile_lo = arith.MaxSIOp(tile_start, t_lo).result",
                     "is_owner = _cmp(arith.CmpIPredicate.eq, sp, _ci32(SPLIT - 1))",
                     "sp = arith.RemUIOp(task, _ci32(SPLIT)).result"):
            self.assertIn(line, src)

    def test_the_bench_has_a_window_past_segment_0_without_sinks(self):
        # version 4 combined an empty segment 0 (no sink) as exp(-inf - -inf) = NaN; this shape's longest
        # context starts the window past segment 0 (and its 128-position tiles put two positions per lane)
        s = M.SHAPES["swa_nosink_split_t128_w2"]
        op = s["op_params"]
        self.assertFalse(op["sinks"] or s["from_test_model"])
        L, tile, segs, win = max(s["contexts"]), op["tile"], op["segments"], op["window"]
        tps = -(-L // (segs * tile))
        self.assertGreater(segs, 1)
        self.assertGreater(((L - win) // tile) // tps, 0)
        self.assertGreater(tile, P.WAVE)

    def test_tile_must_be_a_power_of_two_of_at_least_16(self):
        for tile in (8, 48, 96):
            with self.subTest(tile=tile):
                op = M.op_params("gqa8_bf16_exact")
                op["tile"] = tile
                self._rejects("gqa8_bf16_exact", "is not a power of two >= 16", op_params=op)
        op = M.op_params("gqa8_bf16_exact")
        op["tile"] = 128
        self.assertTrue(P.derive(M.op_spec("gqa8_bf16_exact"), op)["ok"])

    def test_the_bench_has_shapes_beyond_the_development_model(self):
        self.assertGreaterEqual(len(M.shape_names(include_test_model=False)), 2)

    def test_shapes_come_from_the_spec_and_switches_from_op_params(self):
        r = P.derive(M.op_spec("gqa16_fp8_split"), M.op_params("gqa16_fp8_split"))
        p = r["params"]
        self.assertEqual((p["N_Q_HEADS"], p["QK_DIM"], p["V_DIM"]), (16, 192, 128))
        self.assertEqual((p["TILE"], p["SEGMENTS"], p["P_FMT"]), (32, 16, "fp8_e4m3fnuz"))

    def test_the_skeleton_sets_threads(self):
        r = P.derive(_spec("gqa8_bf16_exact", threads=128), M.op_params("gqa8_bf16_exact"))
        self.assertEqual(r["params"]["THREADS"], 128)

    def _rejects(self, name, why, *, spec=None, op_params=None, gfx="gfx942"):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name),
                     gfx=gfx)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_every_backend_fact_is_required(self):
        for key in P.REQUIRED:
            with self.subTest(missing=key):
                op = M.op_params("gqa8_bf16_exact")
                del op[key]
                self._rejects("gqa8_bf16_exact", repr(key), op_params=op)

    def test_fp8_must_be_the_arch_format(self):
        self._rejects("gqa16_fp8_split", "is not gfx950's fp8", gfx="gfx950")

    def test_unknown_format(self):
        op = M.op_params("gqa8_bf16_exact")
        op["p_fmt"] = "fp16"
        self._rejects("gqa8_bf16_exact", "'fp16' is not one of", op_params=op)

    def test_empty_kv_format(self):
        op = M.op_params("gqa8_bf16_exact")
        op["kv_fmt"] = ""
        self._rejects("gqa8_bf16_exact", "kv_fmt is empty", op_params=op)

    def test_head_dims_must_be_wave_multiples(self):
        s = M.op_spec("gqa8_bf16_exact")
        s["inputs"][0]["shape"] = "[1, 8, 96]"
        self._rejects("gqa8_bf16_exact", "QK_DIM 96 is not a multiple of 64", spec=s)

    def test_heads_must_divide_into_kv_heads(self):
        op = M.op_params("gqa8_bf16_exact")
        op["n_kv_heads"] = 3
        self._rejects("gqa8_bf16_exact", "do not divide", op_params=op)

    def test_output_heads_must_match(self):
        s = M.op_spec("gqa8_bf16_exact")
        s["outputs"][0]["shape"] = "[1, 4, 128]"
        self._rejects("gqa8_bf16_exact", "output has 4 heads", spec=s)

    def test_symbolic_heads_are_out(self):
        s = M.op_spec("gqa8_bf16_exact")
        s["inputs"][0]["shape"] = "[w, H, 128]"
        self._rejects("gqa8_bf16_exact", "not constants", spec=s)

    def test_not_one_token_per_row(self):
        s = M.op_spec("gqa8_bf16_exact")
        s["inputs"][0]["shape"] = "[1, 4, 8, 128]"
        self._rejects("gqa8_bf16_exact", "not [rows, heads, dim]", spec=s)

    def test_window_shorter_than_a_tile(self):
        op = M.op_params("swa_sinks_w2")
        op["window"] = 16
        self._rejects("swa_sinks_w2", "shorter than one tile", op_params=op)

    def test_heads_too_wide_for_the_striping(self):
        s = M.op_spec("gqa8_bf16_exact")
        s["inputs"][0]["shape"] = "[1, 8, 512]"
        s["outputs"][0]["shape"] = "[1, 8, 512]"
        self._rejects("gqa8_bf16_exact", "LDS-staged variant", spec=s)

    def test_over_the_skeleton_vgpr_budget(self):
        self._rejects("gqa16_fp8_split", "over the skeleton's budget",
                      spec=_spec("gqa16_fp8_split", budget={"vgpr": 50}))

    def test_threads_not_a_wave_multiple(self):
        self._rejects("gqa8_bf16_exact", "THREADS 96",
                      spec=_spec("gqa8_bf16_exact", threads=96))

    def test_the_bench_covers_more_than_one_cache_layout(self):
        self.assertGreaterEqual(len({M.SHAPES[n]["kv_layout"] for n in M.shape_names()}), 3)

    def test_strides_are_rendered(self):
        r = P.derive(M.op_spec("swa_sinks_w2"), M.op_params("swa_sinks_w2"))
        st = M.kv_strides("swa_sinks_w2")
        p = r["params"]
        self.assertEqual((p["KV_PAGE_STRIDE"], p["KV_HEAD_STRIDE"], p["KV_POS_STRIDE"], p["KV_V_OFFSET"]),
                         (st["page"], st["head"], st["pos"], st["v_offset"]))

    def test_a_layout_name_is_not_strides(self):
        op = M.op_params("gqa8_bf16_exact")
        op["kv_strides"] = "N2BHD"
        self._rejects("gqa8_bf16_exact", "needs another template", op_params=op)

    def test_strides_missing_a_key(self):
        op = M.op_params("gqa8_bf16_exact")
        del op["kv_strides"]["v_offset"]
        self._rejects("gqa8_bf16_exact", "needs another template", op_params=op)

    def test_v_inside_k(self):
        op = M.op_params("gqa8_bf16_exact")
        op["kv_strides"]["v_offset"] = 64
        self._rejects("gqa8_bf16_exact", "inside K's 128 dims", op_params=op)

    def test_page_shorter_than_its_positions(self):
        op = M.op_params("gqa8_bf16_exact")
        op["kv_strides"]["page"] = 128
        self._rejects("gqa8_bf16_exact", "is shorter than block_size", op_params=op)

    def test_no_query(self):
        s = M.op_spec("gqa8_bf16_exact")
        s["inputs"] = []
        self._rejects("gqa8_bf16_exact", "no query input", spec=s)


class PortsTest(unittest.TestCase):
    def test_one_head_per_tile_and_per_task(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                sp = P.skeleton_ports(p)
                spec = M.op_spec(name)
                self.assertEqual(set(sp["inputs"]), {x["name"] for x in spec["inputs"]})
                self.assertEqual(set(sp["outputs"]), {x["name"] for x in spec["outputs"]})
                one = {"dim": 1, "size": 1}
                q = sp["inputs"][p["Q_PORT"]]
                self.assertEqual((q["unit"], q["tiles"], q["kind"]), (one, p["N_Q_HEADS"], "handoff"))
                o = sp["outputs"][p["OUT_PORT"]]
                if p["OUT_FLAT"]:
                    # [rows, heads * v]: 16-column tiles, V_DIM / 16 of them per head (per task)
                    self.assertEqual((o["unit"], o["tiles"], o["kind"]),
                                     ({"dim": 1, "size": 16}, p["N_Q_HEADS"] * p["V_DIM"] // 16, "handoff"))
                else:
                    self.assertEqual((o["unit"], o["tiles"], o["kind"]), (one, p["N_Q_HEADS"], "handoff"))
                if p["KV_WRITE"] == "fold":
                    for port in (p["K_PORT"], p["V_PORT"]):
                        x = sp["inputs"][port]
                        self.assertEqual((x["unit"], x["tiles"], x["kind"]), (one, p["N_KV_HEADS"], "handoff"))
                if p["O_GATE"]:
                    x = sp["inputs"][p["G_PORT"]]
                    if p["G_FLAT"]:
                        self.assertEqual((x["unit"], x["tiles"]), ({"dim": 1, "size": 16},
                                                                   p["N_Q_HEADS"] * p["V_DIM"] // 16))
                    else:
                        self.assertEqual((x["unit"], x["tiles"]), (one, p["N_Q_HEADS"]))
                if p["KV_WRITE"] != "fold":
                    self.assertEqual(len(sp["inputs"]), 2 if p["O_GATE"] else 1)
                    for x in list(sp["inputs"].values()) + list(sp["outputs"].values()):
                        self.assertEqual((x["unit"], x["tiles"], x["kind"]),
                                         ({"dim": 1, "size": 1}, p["N_Q_HEADS"], "handoff"))
                # version 6: one task per (kv head, split); the tile units above are unchanged
                self.assertEqual(sp["tasks"], P.n_tasks(p))
                group = p["N_Q_HEADS"] // p["N_KV_HEADS"]
                self.assertEqual(sp["tasks"], p["N_KV_HEADS"] * (group // (p["QGROUP"] or group)) * p["SPLIT"])

    def test_flat_output_tiles_are_whole_heads(self):
        p = P.derive(M.op_spec("fold_mha_split_pad_w3"), M.op_params("fold_mha_split_pad_w3"))["params"]
        sp = P.skeleton_ports(p)
        tiles = sp["outputs"]["attn_out"]["tiles"]
        owners = sp["tasks"] // p["SPLIT"]          # the publishing task of each (kv head, chunk)
        self.assertEqual(tiles % owners, 0)
        self.assertEqual(tiles // owners, p["V_DIM"] // 16)

    def test_a_task_publishes_whole_heads_of_its_group(self):
        # GQA: every task owns GROUP heads, i.e. GROUP * V_DIM / 16 whole flattened tiles
        p = P.derive(M.op_spec("sinkbf16_swa_fold_fp8_w2"), M.op_params("sinkbf16_swa_fold_fp8_w2"))["params"]
        sp = P.skeleton_ports(p)
        tiles = sp["outputs"][p["OUT_PORT"]]["tiles"]
        group = p["N_Q_HEADS"] // p["N_KV_HEADS"]
        self.assertEqual(tiles // sp["tasks"], group * p["V_DIM"] // 16)
        self.assertEqual(sp["inputs"][p["Q_PORT"]]["tiles"] // sp["tasks"], group)

    def test_port_names_are_the_stage_s(self):
        p = P.derive(M.op_spec("fold_fp8_swa_xpacked_w2"), M.op_params("fold_fp8_swa_xpacked_w2"))["params"]
        self.assertEqual((p["Q_PORT"], p["K_PORT"], p["V_PORT"], p["OUT_PORT"]), ("query", "key", "value", "out"))
        sp = P.skeleton_ports(p)
        self.assertEqual(set(sp["inputs"]), {"query", "key", "value"})


def _fold_spec(*, q=(16, 192), k=(2, 192), v=(2, 128), out="[w, 2048]", names=("q_rot", "k_rot", "v", "attn")):
    """An op_spec shaped like a real contract's attention stage (q_rot / k_rot / v in, flattened out)."""
    heads = lambda n, h, dd: {"name": n, "shape": f"[w, {h}, {dd}]", "dtype": "bf16"}  # noqa: E731
    return {"inputs": [heads(names[0], *q), heads(names[1], *k), heads(names[2], *v)],
            "outputs": [{"name": names[3], "shape": out, "dtype": "bf16"}], "widths": [1]}


def _fold_params(**over):
    op = {"n_kv_heads": 2, "kv_fmt": "fp8_e4m3fnuz", "block_size": 16, "bt_stride": 64, "scale": 0.07,
          "tile": 32, "segments": 16, "window": 128, "q_fmt": "fp8_e4m3fnuz", "p_fmt": "fp8_e4m3fnuz",
          "sinks": True, "sink_fmt": "fp32", "kv_write": "fold", "kv_scale": "div", "o_gate": "",
          "kv_strides": {"page": 10240, "head": 5120, "pos": 320, "v_offset": 192}}
    op.update(over)
    return op


class FoldTest(unittest.TestCase):
    """kv_write = "fold": the current token's key / value as inputs, the cache write in the stage."""

    def _rejects(self, why, *, spec=None, op_params=None, gfx="gfx942"):
        r = P.derive(spec or _fold_spec(), op_params if op_params is not None else _fold_params(), gfx=gfx)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])
        return r

    def test_a_contract_shaped_attention_stage_fits(self):
        r = P.derive(_fold_spec(), _fold_params())
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        self.assertEqual((p["N_Q_HEADS"], p["N_KV_HEADS"], p["QK_DIM"], p["V_DIM"]), (16, 2, 192, 128))
        self.assertEqual((p["KV_WRITE"], p["KV_SCALE"], p["OUT_FLAT"]), ("fold", "div", True))
        self.assertEqual((p["Q_PORT"], p["K_PORT"], p["V_PORT"], p["OUT_PORT"]), ("q_rot", "k_rot", "v", "attn"))
        self.assertEqual(r["estimate"]["kv_writers"], 2)
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["outputs"]["attn"], {"unit": {"dim": 1, "size": 16}, "tiles": 128, "kind": "handoff"})
        self.assertEqual(sp["inputs"]["k_rot"]["tiles"], 2)

    def test_a_3d_output_keeps_head_tiles(self):
        r = P.derive(_fold_spec(out="[w, 16, 128]"), _fold_params())
        self.assertTrue(r["ok"], r["reasons"])
        self.assertFalse(r["params"]["OUT_FLAT"])
        self.assertEqual(P.skeleton_ports(r["params"])["outputs"]["attn"]["unit"], {"dim": 1, "size": 1})

    def test_kv_write_is_required_and_has_no_default(self):
        op = _fold_params()
        del op["kv_write"]
        self._rejects("'kv_write'", op_params=op)

    def test_unknown_kv_write(self):
        self._rejects("kv_write 'paged' is not one of", op_params=_fold_params(kv_write="paged"))

    def test_fold_requires_kv_scale(self):
        op = _fold_params()
        del op["kv_scale"]
        self._rejects("'kv_scale'], which kv_write = 'fold' requires", op_params=op)

    def test_required_for_is_conditional(self):
        self.assertIn("kv_scale", P.required_for({"kv_write": "fold"}))
        self.assertNotIn("kv_scale", P.required_for({"kv_write": "none"}))
        self.assertEqual(P.required_for({})[:len(P.REQUIRED)], list(P.REQUIRED))
        self.assertEqual(P.CONDITIONAL_REQUIRED["kv_write"], {"fold": ["kv_scale"]})

    def test_none_does_not_need_kv_scale(self):
        r = P.derive(M.op_spec("gqa8_bf16_exact"), M.op_params("gqa8_bf16_exact"))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertNotIn("kv_scale", M.op_params("gqa8_bf16_exact"))

    def test_unknown_kv_scale(self):
        self._rejects("kv_scale 'mul' is not one of", op_params=_fold_params(kv_scale="mul"))

    def test_kv_scale_on_a_bf16_cache(self):
        self._rejects("kv_scale is set on a bf16 cache",
                      op_params=_fold_params(kv_fmt="bf16", q_fmt="", p_fmt="bf16"))

    def test_fold_needs_the_key_input(self):
        s = _fold_spec()
        s["inputs"] = [s["inputs"][0], s["inputs"][2]]
        self._rejects("needs the current token's key", spec=s)

    def test_fold_needs_the_value_input(self):
        s = _fold_spec()
        s["inputs"] = s["inputs"][:2]
        self._rejects("needs the current token's value", spec=s)

    def test_key_heads_must_be_the_kv_heads(self):
        self._rejects("has 4 heads, op_params n_kv_heads 2", spec=_fold_spec(k=(4, 192)))

    def test_key_dim_must_be_the_query_s(self):
        self._rejects("has head dim 128, the query 192", spec=_fold_spec(k=(2, 128)))

    def test_value_dim_must_be_the_output_s(self):
        self._rejects("has head dim 64, the output 128", spec=_fold_spec(v=(2, 64)))

    def test_key_must_be_bf16(self):
        s = _fold_spec()
        s["inputs"][1]["dtype"] = "fp8_e4m3fnuz"
        self._rejects("the template loads bf16", spec=s)

    def test_none_with_key_value_inputs_is_a_mismatch(self):
        self._rejects("kv_write is 'none'", op_params=_fold_params(kv_write="none"))

    def test_flat_output_columns_must_split_into_heads(self):
        self._rejects("not a multiple of the query's 16 heads", spec=_fold_spec(out="[w, 2040]"))

    def test_flat_output_head_must_be_whole_tiles(self):
        r = self._rejects("is not a multiple of 16", spec=_fold_spec(out="[w, 640]", v=(2, 40)))
        self.assertEqual(r["params"]["V_DIM"], 40)

    def test_port_name_that_shadows_template_code(self):
        self._rejects("collides with a name in the template's code",
                      spec=_fold_spec(names=("q_rot", "k_rot", "v", "scale")))

    def test_port_name_not_an_identifier(self):
        self._rejects("is not an identifier", spec=_fold_spec(names=("q_rot", "k_rot", "v", "attn.out")))

    def test_port_names_must_be_distinct(self):
        s = _fold_spec(names=("q_rot", "k_rot", "v", "v"))
        self._rejects("are not distinct", spec=s)

    def test_fp8_cache_must_be_the_arch_format(self):
        self._rejects("is not gfx950's fp8", gfx="gfx950")


class XPackedTest(unittest.TestCase):
    """kv_strides with the x dimension (K packed in x-groups, V dim-strided): the paged-attention layout."""

    def _x(self, **over):
        st = dict(M.kv_strides("fold_fp8_swa_xpacked_w2"))
        st.update(over)
        return st

    def _rejects(self, why, st):
        op = M.op_params("fold_fp8_swa_xpacked_w2")
        op["kv_strides"] = st
        r = P.derive(M.op_spec("fold_fp8_swa_xpacked_w2"), op)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_the_bench_strides_render(self):
        st = M.kv_strides("fold_fp8_swa_xpacked_w2")
        self.assertEqual(sorted(st), sorted(P.STRIDES + P.X_STRIDES))
        p = P.derive(M.op_spec("fold_fp8_swa_xpacked_w2"), M.op_params("fold_fp8_swa_xpacked_w2"))["params"]
        self.assertEqual((p["KV_X"], p["KV_X_STRIDE"], p["KV_V_POS_STRIDE"], p["KV_V_DIM_STRIDE"]),
                         (st["x"], st["x_stride"], st["v_pos"], st["v_dim"]))
        self.assertEqual((p["KV_POS_STRIDE"], p["KV_V_OFFSET"]), (st["pos"], st["v_offset"]))

    def test_plain_strides_leave_the_extension_off(self):
        p = P.derive(M.op_spec("gqa8_bf16_exact"), M.op_params("gqa8_bf16_exact"))["params"]
        self.assertEqual((p["KV_X"], p["KV_X_STRIDE"], p["KV_V_POS_STRIDE"], p["KV_V_DIM_STRIDE"]), (0, 0, 0, 0))

    def test_an_unknown_layout_key_is_rejected(self):
        self._rejects("needs another template", self._x(v_block=4))

    def test_a_partial_extension_is_rejected(self):
        st = self._x()
        del st["v_dim"]
        self._rejects("needs another template", st)

    def test_x_must_divide_the_lane_stripes(self):
        self._rejects("is not a power of two dividing 64", self._x(x=12))

    def test_x_packed_strides_must_be_positive(self):
        self._rejects("needs positive x_stride, v_pos, v_dim and v_offset", self._x(v_dim=0))

    def test_bools_are_not_strides(self):
        self._rejects("needs another template", self._x(v_pos=True))


class RegressionTest(unittest.TestCase):
    def test_older_shapes_take_the_off_values(self):
        for name in ("gqa16_fp8_split", "gqa8_bf16_exact", "swa_sinks_w2", "mha_bf16_w4"):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                if name == "gqa16_fp8_split":
                    # version 6 (task book T1): a full-context kv head with few tasks splits its segments
                    # by default -- the one deliberate change of an older shape's parameters
                    self.assertEqual((p["SPLIT"], p["QGROUP"]), (16, 4))
                    p = dict(p, SPLIT=1, QGROUP=0)
                self.assertEqual((p["KV_WRITE"], p["KV_SCALE"], p["K_PORT"], p["V_PORT"], p["OUT_FLAT"]),
                                 ("none", "", "", "", False))
                self.assertEqual((p["Q_PORT"], p["OUT_PORT"]), ("q", "out"))
                self.assertEqual((p["O_GATE"], p["O_GATE_FMT"], p["O_NORM"], p["O_NORM_EPS"], p["G_PORT"],
                                  p["G_ROW"], p["G_HEAD"], p["G_OFF"], p["G_FLAT"]),
                                 ("", "", "", 0.0, "", 0, 0, 0, False))
                for k, offs in P.OFF_VALUES.items():
                    # SINK_FMT: "fp32" on the older sink shape, "" without sinks (both off)
                    self.assertIn(p[k], offs + (("",) if k == "SINK_FMT" else ()))
                self.assertEqual(p["SINK_FMT"], "fp32" if p["SINKS"] else "")
                self.assertEqual(p["SINK_PATH"], "")


class FillTest(unittest.TestCase):
    def setUp(self):
        self.src = P.template_source()
        self.params = P.derive(M.op_spec("swa_sinks_w2"), M.op_params("swa_sinks_w2"))["params"]

    def test_the_template_carries_a_parameter_block(self):
        self.assertIsNotNone(P.BLOCK_RE.search(self.src))

    def test_the_template_block_has_every_parameter_and_no_bench_shape(self):
        ns = {}
        exec(P.BLOCK_RE.search(self.src).group(0), ns)
        self.assertEqual(set(P.ORDER) - set(ns), set())
        shown = {k: ns[k] for k in ("N_Q_HEADS", "N_KV_HEADS", "QK_DIM", "V_DIM", "BLOCK_SIZE")}
        for name in M.shape_names():
            s, op = M.SHAPES[name], M.op_params(name)
            bench = {"N_Q_HEADS": s["n_q_heads"], "N_KV_HEADS": op["n_kv_heads"], "QK_DIM": s["qk_dim"],
                     "V_DIM": s["v_dim"], "BLOCK_SIZE": op["block_size"]}
            self.assertNotEqual(shown, bench, f"the placeholder block is bench shape {name}")

    def test_render_is_the_params(self):
        ns = {}
        exec(P.render(self.params), ns)
        self.assertEqual({k: ns[k] for k in P.ORDER}, self.params)

    def test_fill_replaces_the_block_and_parses(self):
        out = P.fill(self.src, self.params)
        ast.parse(out)
        self.assertEqual(len(P.BLOCK_RE.findall(out)), 1)
        self.assertIn(P.render(self.params), out)
        self.assertIn("WINDOW = 256", out)
        self.assertIn("SINKS = True", out)

    def test_fill_renames_the_device_function(self):
        out = P.fill(self.src, self.params, device_fn="stage_attn_core")
        tree = ast.parse(out)
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("stage_attn_core", names)
        self.assertNotIn("stage_decode_attention", out)

    def test_fill_is_idempotent_on_its_own_output(self):
        once = P.fill(self.src, self.params)
        p2 = copy.deepcopy(self.params)
        p2["TILE"] = 64
        self.assertIn("TILE = 64", P.fill(once, p2))

    def test_source_without_a_block_is_refused(self):
        with self.assertRaises(ValueError):
            P.fill("def stage_decode_attention():\n    pass\n", self.params)

    def _io_names(self, src):
        """{(call, port)} of every io.wait / io.publish with a string-literal port in ``src``."""
        out = set()
        for n in ast.walk(ast.parse(src)):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("wait", "publish")
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == "io" and n.args
                    and isinstance(n.args[0], ast.Constant)):
                out.add((n.func.attr, n.args[0].value))
        return out

    def test_fill_names_the_stage_s_ports(self):
        p = P.derive(M.op_spec("fold_gqa4_bf16"), M.op_params("fold_gqa4_bf16"))["params"]
        out = P.fill(self.src, p, device_fn="stage_attn")
        self.assertEqual(self._io_names(out), {("wait", "q_rot"), ("wait", "k_rot"), ("wait", "v"),
                                                ("publish", "attn")})
        self.assertNotIn("port_q", out)
        self.assertNotIn("port_out", out)
        tree = ast.parse(out)
        fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "stage_attn"][0]
        args = {a.arg for a in fn.args.kwonlyargs}
        self.assertTrue({"q_rot", "k_rot", "v", "attn", "slot_mapping", "k_scale", "v_scale"} <= args)

    def test_fill_without_fold_drops_the_kv_waits(self):
        out = P.fill(self.src, self.params)
        self.assertEqual(self._io_names(out), {("wait", "q"), ("publish", "out")})
        self.assertIsNone(P.KV_WAIT_RE.search(out))
        self.assertIsNotNone(P.KV_WAIT_RE.search(self.src))

    def test_the_template_names_its_ports_by_placeholder(self):
        self.assertEqual(self._io_names(self.src), {("wait", "port_q"), ("wait", "port_k"), ("wait", "port_v"),
                                                     ("wait", "port_g"), ("publish", "port_out")})

    def test_every_bench_shape_fills_and_parses(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                out = P.fill(self.src, p, device_fn="stage_x")
                ast.parse(out)
                spec = M.op_spec(name)
                want = {("wait", x["name"]) for x in spec["inputs"]} | {("publish", spec["outputs"][0]["name"])}
                self.assertEqual(self._io_names(out), want)


class ToleranceTest(unittest.TestCase):
    def test_query_rounding_is_not_a_tolerance_term(self):
        """Rounding the same stored bf16 on both sides is bit-identical, so q_fmt must not widen."""
        with_q = M.tol("gqa16_fp8_split")["tol"]
        saved = M.SHAPES["gqa16_fp8_split"]["op_params"]["q_fmt"]
        try:
            M.SHAPES["gqa16_fp8_split"]["op_params"]["q_fmt"] = ""
            self.assertEqual(M.tol("gqa16_fp8_split")["tol"], with_q)
        finally:
            M.SHAPES["gqa16_fp8_split"]["op_params"]["q_fmt"] = saved

    def test_the_numerator_rounding_is(self):
        self.assertGreater(M.tol("swa_sinks_w2")["tol"], 10 * M.tol("gqa8_bf16_exact")["tol"])

    def test_the_written_cache_is_compared_exactly(self):
        """Both sides store KV_FMT(x [/ scale]) of the same bf16 input with the same fp32 divide."""
        for name in M.shape_names():
            with self.subTest(shape=name):
                st = M.stage_spec(name)
                if M.SHAPES[name]["op_params"]["kv_write"] == "fold":
                    self.assertEqual(st["kv_write"]["numerics"]["max_abs"], 0.0)
                    self.assertTrue(st["kv"])
                else:
                    self.assertNotIn("kv_write", st)

    def test_fold_adds_no_output_tolerance(self):
        saved = dict(M.SHAPES["fold_mha_split_pad_w3"]["op_params"])
        try:
            M.SHAPES["fold_mha_split_pad_w3"]["op_params"]["kv_write"] = "none"
            none_tol = M.tol("fold_mha_split_pad_w3")["tol"]
        finally:
            M.SHAPES["fold_mha_split_pad_w3"]["op_params"].clear()
            M.SHAPES["fold_mha_split_pad_w3"]["op_params"].update(saved)
        self.assertEqual(M.tol("fold_mha_split_pad_w3")["tol"], none_tol)


class BenchTest(unittest.TestCase):
    """The new foreign shapes cover the fold branches on hidden axes, not only sizes."""

    def test_fold_shapes_cover_the_spec(self):
        fold = {n: M.SHAPES[n] for n in M.shape_names(include_test_model=False)
                if M.SHAPES[n]["op_params"]["kv_write"] == "fold"}
        self.assertGreaterEqual(len(fold), 3)
        self.assertTrue(any(s["op_params"]["kv_fmt"] == "bf16" and s["n_q_heads"] == 4 * s["op_params"]["n_kv_heads"]
                            and not s["op_params"]["window"] for s in fold.values()))
        self.assertTrue(any(s["op_params"]["kv_scale"] == "div" and s["op_params"]["window"] and s["op_params"]["sinks"]
                            and s["widths"] == [2] and s["kv_layout"] == "LHBNC_X" and s["k_scale"] != 1.0
                            for s in fold.values()))
        self.assertTrue(any(s["n_q_heads"] == s["op_params"]["n_kv_heads"] and s["op_params"]["segments"] > 1
                            and s["pad_rows"] for s in fold.values()))
        self.assertTrue(any(s.get("out_flat") for s in fold.values()))
        self.assertTrue(any(not s.get("out_flat") for s in fold.values()))

    def test_the_bench_covers_the_x_packed_layout(self):
        self.assertIn("LHBNC_X", {M.SHAPES[n]["kv_layout"] for n in M.shape_names()})


def _bt():
    path = os.path.normpath(os.path.join(TDIR, "..", "..", "..", "skills", "layer-contract", "tools", "backend_table.py"))
    spec = importlib.util.spec_from_file_location("_dat_backend_table", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BackendTableTest(unittest.TestCase):
    """The backend tables that name this template resolve to op_params derive accepts (and their
    out_of_scope rules fire where the template does not model the backend)."""

    @classmethod
    def setUpClass(cls):
        cls.BT = _bt()

    def _resolve(self, backend, deploy):
        return self.BT.resolve(self.BT.load(backend), "decode_attention", deploy)

    def test_every_table_covers_the_template(self):
        for backend in ("TRITON_ATTN_DIFFKV", "ROCM_ATTN", "ROCM_AITER_UNIFIED_ATTN"):
            with self.subTest(backend=backend):
                # this template's op only (other ops of the table belong to other templates)
                self.assertEqual([x for x in self.BT.validate(self.BT.load(backend))
                                  if x.startswith("ops.decode_attention")], [])
                ops = self.BT.load(backend)["ops"]["decode_attention"]["op_params"]
                self.assertTrue(set(P.required_for({"kv_write": "fold"})) <= set(ops))
                self.assertTrue(set(P.required_for({"kv_write": "fold", "o_gate": "sigmoid", "o_norm": "rms"}))
                                <= set(ops))

    def test_diffkv_folds_the_write(self):
        dep = {"gfx": "gfx942", "model_dtype": "bf16", "kv_cache_dtype": "fp8", "num_q_heads": 16,
               "num_kv_heads": 2, "head_size_qk": 192, "head_size_v": 128, "block_size": 16, "width": 1,
               "decode_cudagraph": False, "sliding_window": 128, "has_sinks": True, "softmax_scale": 192 ** -0.5,
               "kv_cache_stride": [10240, 5120, 320, 1], "block_table_stride": 64, "sink_dtype": "fp32"}
        r = self._resolve("TRITON_ATTN_DIFFKV", dep)
        self.assertTrue(r["ok"], r["out_of_scope"])
        self.assertEqual((r["op_params"]["kv_write"], r["op_params"]["kv_scale"]), ("fold", "div"))
        self.assertEqual(r["op_params"]["sink_fmt"], "fp32")
        d = P.derive(_fold_spec(), r["op_params"])
        self.assertTrue(d["ok"], d["reasons"])
        r2 = self._resolve("TRITON_ATTN_DIFFKV", dict(dep, v_scaled_by_model=True))
        self.assertFalse(r2["ok"])

    _ROCM = {"gfx": "gfx942", "model_dtype": "bf16", "kv_cache_dtype": "fp8", "num_q_heads": 4, "num_kv_heads": 2,
             "head_size": 128, "block_size": 16, "width": 2, "max_model_len": 4096, "sliding_window": 64,
             "softmax_scale": 128 ** -0.5, "block_table_stride": 80, "sink_dtype": "",
             # LHBNC: page = Hkv * D * B, V half num_blocks pages away
             "kv_cache_stride": [4096, 127 * 4096, 2048, 1]}

    def test_rocm_attn_triton_fallback_is_the_x_packed_template(self):
        r = self._resolve("ROCM_ATTN", self._ROCM)
        self.assertTrue(r["ok"], r["out_of_scope"])
        op = r["op_params"]
        self.assertEqual(op["kv_strides"], {"page": 4096, "head": 2048, "pos": 16, "v_offset": 127 * 4096,
                                            "x": 16, "x_stride": 256, "v_pos": 1, "v_dim": 16})
        self.assertEqual((op["tile"], op["segments"], op["q_fmt"], op["p_fmt"], op["kv_write"]),
                         (16, 1, "", "bf16", "fold"))
        spec = M.op_spec("fold_fp8_swa_xpacked_w2")
        d = P.derive(spec, op)
        self.assertTrue(d["ok"], d["reasons"])
        self.assertEqual(op["kv_strides"], M.kv_strides("fold_fp8_swa_xpacked_w2"))

    def test_rocm_attn_custom_kernel_is_out_of_scope(self):
        r = self._resolve("ROCM_ATTN", dict(self._ROCM, sliding_window=0))
        self.assertFalse(r["ok"])
        self.assertTrue(any("HIP custom paged attention" in w for w in r["out_of_scope"]))
        # block-interior LBHNC: not packed, so the Triton fallback (in scope) runs
        r = self._resolve("ROCM_ATTN", dict(self._ROCM, sliding_window=0, kv_cache_stride=[8192, 4096, 2048, 1]))
        self.assertTrue(r["ok"], r["out_of_scope"])

    def test_rocm_attn_non_unit_scales_are_out_of_scope(self):
        r = self._resolve("ROCM_ATTN", dict(self._ROCM, k_scale=0.3))
        self.assertFalse(r["ok"])

    def test_rocm_attn_fused_rope_cache_reads_only(self):
        r = self._resolve("ROCM_ATTN", dict(self._ROCM, use_aiter=True, fuse_rope_kvcache=True))
        self.assertEqual(r["op_params"]["kv_write"], "none")

    def test_rocm_attn_layout_with_the_x_keys_is_rejected_by_a_four_stride_reader(self):
        # the rope_kv template reads only the four strides: an x-packed layout is a rejection there
        op = self._resolve("ROCM_ATTN", self._ROCM)["op_params"]
        self.assertEqual(sorted(op["kv_strides"]), sorted(P.STRIDES + P.X_STRIDES))

    _AITER = {"gfx": "gfx942", "model_dtype": "bf16", "kv_cache_dtype": "auto", "num_q_heads": 8, "num_kv_heads": 2,
              "head_size": 128, "head_size_v": 128, "block_size": 64, "width": 1, "sliding_window": 128,
              "softmax_scale": 128 ** -0.5, "kv_cache_stride": [32768, 16384, 256, 1], "block_table_stride": 64,
              "sink_dtype": ""}

    def test_aiter_unified_bf16_and_fp8(self):
        r = self._resolve("ROCM_AITER_UNIFIED_ATTN", self._AITER)
        self.assertTrue(r["ok"], r["out_of_scope"])
        op = r["op_params"]
        self.assertEqual((op["kv_fmt"], op["tile"], op["segments"], op["q_fmt"], op["p_fmt"], op["kv_scale"]),
                         ("bf16", 64, 1, "", "bf16", ""))
        r = self._resolve("ROCM_AITER_UNIFIED_ATTN", dict(self._AITER, kv_cache_dtype="fp8", block_size=16))
        self.assertTrue(r["ok"], r["out_of_scope"])
        op = r["op_params"]
        self.assertEqual((op["kv_fmt"], op["tile"], op["q_fmt"], op["p_fmt"], op["kv_scale"]),
                         ("fp8_e4m3fnuz", 32, "fp8_e4m3fnuz", "fp8_e4m3fnuz", "div"))
        heads = lambda n, h, dd: {"name": n, "shape": f"[w, {h}, {dd}]", "dtype": "bf16"}  # noqa: E731
        spec = {"inputs": [heads("q_rot", 8, 128), heads("k_rot", 2, 128), heads("v", 2, 128)],
                "outputs": [{"name": "attn", "shape": "[w, 1024]", "dtype": "bf16"}], "widths": [1]}
        d = P.derive(spec, op)
        self.assertTrue(d["ok"], d["reasons"])

    def test_aiter_unified_full_attention_is_out_of_scope(self):
        r = self._resolve("ROCM_AITER_UNIFIED_ATTN", dict(self._AITER, sliding_window=0))
        self.assertFalse(r["ok"])


def _gate_spec(form="sep", *, name=None, fold=False, out_flat=False, dtype="bf16", gshape=None, extra=()):
    """A no-fold (or fold) attention op_spec with the output gate as an input: ``form`` "sep"
    ([w, 8, 128]), "sep_flat" ([w, 1024]), "q_gate" ([w, 8, 128 + 128]) or None (no gate input)."""
    heads = lambda n, h, dd: {"name": n, "shape": f"[w, {h}, {dd}]", "dtype": "bf16"}  # noqa: E731
    ins = [heads("q", 8, 128)]
    if fold:
        ins += [heads("k", 2, 128), heads("v", 2, 128)]
    if form:
        nm = name or {"sep": "gate", "sep_flat": "gate", "q_gate": "q_gate"}[form]
        sh = gshape or {"sep": "[w, 8, 128]", "sep_flat": "[w, 1024]", "q_gate": "[w, 8, 256]"}[form]
        ins.append({"name": nm, "shape": sh, "dtype": dtype})
    ins += [heads(n, 8, 128) for n in extra]
    out = {"name": "out", "shape": "[w, 1024]" if out_flat else "[w, 8, 128]", "dtype": "bf16"}
    return {"inputs": ins, "outputs": [out], "widths": [1]}


def _gate_params(**over):
    op = {"n_kv_heads": 2, "kv_fmt": "bf16", "block_size": 16, "bt_stride": 64, "scale": 0.088,
          "tile": 16, "segments": 1, "window": 0, "q_fmt": "", "p_fmt": "bf16", "sinks": False,
          "kv_write": "none", "o_gate": "sigmoid", "o_gate_fmt": "", "o_norm": "",
          "kv_strides": {"page": 8192, "head": 2048, "pos": 128, "v_offset": 4096}}
    op.update(over)
    return op


class GateTest(unittest.TestCase):
    """o_gate = "sigmoid": the model's output gate (optionally behind the per-head RMS norm) in the stage."""

    def _ok(self, spec, op):
        r = P.derive(spec, op)
        self.assertTrue(r["ok"], r["reasons"])
        return r["params"]

    def _rejects(self, why, *, spec=None, op_params=None):
        r = P.derive(spec or _gate_spec(), op_params if op_params is not None else _gate_params())
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_a_separate_3d_gate_port(self):
        p = self._ok(_gate_spec("sep"), _gate_params())
        self.assertEqual((p["O_GATE"], p["G_PORT"], p["G_ROW"], p["G_HEAD"], p["G_OFF"], p["G_FLAT"]),
                         ("sigmoid", "gate", 1024, 128, 0, False))
        self.assertEqual(P.skeleton_ports(p)["inputs"]["gate"], {"unit": {"dim": 1, "size": 1}, "tiles": 8,
                                                                 "kind": "handoff"})

    def test_a_separate_flat_gate_port(self):
        p = self._ok(_gate_spec("sep_flat", name="og"), _gate_params())
        self.assertEqual((p["G_PORT"], p["G_ROW"], p["G_HEAD"], p["G_OFF"], p["G_FLAT"]), ("og", 1024, 128, 0, True))
        self.assertEqual(P.skeleton_ports(p)["inputs"]["og"], {"unit": {"dim": 1, "size": 16}, "tiles": 64,
                                                               "kind": "handoff"})

    def test_the_gate_packed_after_q_per_head(self):
        p = self._ok(_gate_spec("q_gate"), _gate_params())
        self.assertEqual((p["G_PORT"], p["G_ROW"], p["G_HEAD"], p["G_OFF"], p["G_FLAT"]),
                         ("q_gate", 8 * 256, 256, 128, False))

    def test_every_gate_name(self):
        for nm in P.GATE_NAMES:
            with self.subTest(name=nm):
                self.assertEqual(self._ok(_gate_spec("sep", name=nm), _gate_params())["G_PORT"], nm)

    def test_the_rms_gate(self):
        p = self._ok(_gate_spec("sep", fold=True), _gate_params(kv_write="fold", kv_scale="", o_norm="rms",
                                                               o_norm_eps=1e-6))
        self.assertEqual((p["O_NORM"], p["O_NORM_EPS"], p["KV_WRITE"]), ("rms", 1e-6, "fold"))

    def test_o_gate_is_required(self):
        op = _gate_params()
        del op["o_gate"]
        self._rejects("'o_gate'", op_params=op)

    def test_sigmoid_requires_the_rounding_and_the_norm(self):
        for k in ("o_gate_fmt", "o_norm"):
            with self.subTest(key=k):
                op = _gate_params()
                del op[k]
                self._rejects(f"'{k}'", op_params=op)

    def test_required_for_the_gate(self):
        self.assertEqual(P.CONDITIONAL_REQUIRED["o_gate"], {"sigmoid": ["o_gate_fmt", "o_norm"]})
        self.assertEqual(P.CONDITIONAL_REQUIRED["o_norm"], {"rms": ["o_norm_eps"]})
        keys = P.required_for({"o_gate": "sigmoid", "o_norm": "rms"})
        self.assertTrue({"o_gate", "o_gate_fmt", "o_norm", "o_norm_eps"} <= set(keys))
        self.assertNotIn("o_gate_fmt", P.required_for({"o_gate": ""}))
        self.assertIn("o_gate", P.REQUIRED)

    def test_unknown_values(self):
        self._rejects("o_gate 'silu' is not one of", op_params=_gate_params(o_gate="silu"))
        self._rejects("o_gate_fmt 'fp8_e4m3fnuz' is not one of", op_params=_gate_params(o_gate_fmt="fp8_e4m3fnuz"))
        self._rejects("o_norm 'layer' is not one of", op_params=_gate_params(o_norm="layer"))

    def test_the_rms_epsilon_is_a_number(self):
        for eps in (None, 0.0, -1e-6, True, "1e-6", 2.0):
            with self.subTest(eps=eps):
                op = _gate_params(o_norm="rms")
                if eps is not None:
                    op["o_norm_eps"] = eps
                self._rejects("o_norm_eps", op_params=op)

    def test_a_gate_needs_its_input(self):
        self._rejects("needs the gate as an input", spec=_gate_spec(None))

    def test_a_gate_input_without_o_gate(self):
        for form in ("sep", "q_gate"):
            with self.subTest(form=form):
                self._rejects("looks like the attention output gate", spec=_gate_spec(form),
                              op_params=_gate_params(o_gate=""))

    def test_the_norm_without_the_gate(self):
        self._rejects("without o_gate", spec=_gate_spec(None), op_params=_gate_params(o_gate="", o_norm="rms",
                                                                                       o_norm_eps=1e-6))

    def test_both_gate_forms(self):
        spec = _gate_spec("sep")
        spec["inputs"].append({"name": "q_gate", "shape": "[w, 8, 256]", "dtype": "bf16"})
        self._rejects("both a separate gate input", spec=spec)

    def test_gate_shapes(self):
        self._rejects("is not [rows, 8, 128] or [rows, 1024]", spec=_gate_spec("sep", gshape="[w, 8, 64]"))
        self._rejects("is not [rows, 8, 128] or [rows, 1024]", spec=_gate_spec("sep", gshape="[w, 2048]"))
        self._rejects("q_gate input q_gate [w, 8, 128]", spec=_gate_spec("q_gate", gshape="[w, 8, 128]"))

    def test_the_gate_is_bf16(self):
        self._rejects("the template loads a bf16 gate", spec=_gate_spec("sep", dtype="fp32"))

    def test_an_input_the_template_does_not_read(self):
        self._rejects("are not ones this template reads", spec=_gate_spec("sep", extra=("gate_x",)))
        self._rejects("are not ones this template reads", spec=_gate_spec(None, extra=("gate_x",)),
                      op_params=_gate_params(o_gate=""))

    def test_fill_waits_for_the_gate(self):
        src = P.template_source()
        for name in M.shape_names():
            p = P.derive(M.op_spec(name), M.op_params(name))["params"]
            out = P.fill(src, p, device_fn="stage_x")
            with self.subTest(shape=name):
                waits = {n for c, n in FillTest._io_names(self, out) if c == "wait"}
                if p["O_GATE"]:
                    self.assertIn(p["G_PORT"], waits)
                    self.assertIsNotNone(P.GATE_WAIT_RE.search(out))
                    self.assertNotIn("port_g", out)
                else:
                    self.assertIsNone(P.GATE_WAIT_RE.search(out))
                    self.assertNotIn(("wait", "port_g"), FillTest._io_names(self, out))

    def test_the_gate_is_rendered(self):
        p = P.derive(M.op_spec("gate_rms_fold_fp8_v192"), M.op_params("gate_rms_fold_fp8_v192"))["params"]
        block = P.render(p)
        for line in ("O_GATE = 'sigmoid'", "O_NORM = 'rms'", "O_NORM_EPS = 0.05", "G_PORT = 'og'", "G_HEAD = 192"):
            self.assertIn(line, block)

    def test_the_gate_adds_its_roundings_to_the_tolerance(self):
        name = "gate_qgate_eager_sinks_w3"
        saved = dict(M.SHAPES[name]["op_params"])
        try:
            with_fmt = M.tol(name)
            M.SHAPES[name]["op_params"]["o_gate_fmt"] = ""
            no_fmt = M.tol(name)
            M.SHAPES[name]["op_params"]["o_gate"] = ""
            no_gate = M.tol(name)
        finally:
            M.SHAPES[name]["op_params"].clear()
            M.SHAPES[name]["op_params"].update(saved)
        self.assertGreater(with_fmt["tol"], no_fmt["tol"])
        self.assertGreater(no_fmt["tol"], no_gate["tol"])
        self.assertTrue(any("attention output materialised in bf16" in x for x in no_fmt["derivation"]))
        self.assertTrue(any("eager" in x for x in with_fmt["derivation"]))

    def test_the_bench_covers_the_gate_forms(self):
        g = {n: M.SHAPES[n] for n in M.shape_names(include_test_model=False) if M.SHAPES[n]["op_params"].get("o_gate")}
        self.assertGreaterEqual(len(g), 3)
        self.assertEqual({s["gate"]["form"] for s in g.values()}, {"sep", "sep_flat", "q_gate"})
        self.assertEqual({s["op_params"]["kv_write"] for s in g.values()}, {"none", "fold"})
        self.assertEqual({s["op_params"]["o_gate_fmt"] for s in g.values()}, {"", "bf16"})
        self.assertIn("rms", {s["op_params"]["o_norm"] for s in g.values()})

    def test_the_bench_gate_reads_the_right_half(self):
        torch = __import__("torch")
        x = M.make_inputs("gate_qgate_eager_sinks_w3", 5, 3, "cpu")
        g = M.gate_of("gate_qgate_eager_sinks_w3", x)
        self.assertEqual(tuple(g.shape), (3, 4, 64))
        self.assertTrue(torch.equal(g, x["q_gate"][..., 64:]))

    # --- the tables: o_gate from the deploy's o_gate_in_stage (the Contract's cut), default off ----
    _DIFF = {"gfx": "gfx942", "model_dtype": "bf16", "kv_cache_dtype": "auto", "num_q_heads": 8,
             "num_kv_heads": 2, "head_size_qk": 128, "head_size_v": 128, "block_size": 16, "width": 1,
             "decode_cudagraph": False, "softmax_scale": 128 ** -0.5,
             "kv_cache_stride": [4096, 2048, 256, 1], "block_table_stride": 64, "sink_dtype": ""}

    def _res(self, backend, dep):
        BT = _bt()
        return BT.resolve(BT.load(backend), "decode_attention", dep)

    def test_tables_default_to_no_gate(self):
        r = self._res("TRITON_ATTN_DIFFKV", self._DIFF)
        self.assertTrue(r["ok"], r["out_of_scope"])
        self.assertEqual((r["op_params"]["o_gate"], r["op_params"]["o_norm"]), ("", ""))

    def test_tables_sigmoid_rounding_follows_the_compile(self):
        for compiled, emulate, fmt in ((True, False, ""), (False, False, "bf16"), (True, True, "bf16")):
            with self.subTest(compiled=compiled, emulate=emulate):
                r = self._res("TRITON_ATTN_DIFFKV", dict(self._DIFF, o_gate_in_stage="sigmoid", gate_compiled=compiled,
                                                         inductor_emulate_casts=emulate))
                self.assertTrue(r["ok"], r["out_of_scope"])
                self.assertEqual((r["op_params"]["o_gate"], r["op_params"]["o_gate_fmt"], r["op_params"]["o_norm"]),
                                 ("sigmoid", fmt, ""))
                spec = _gate_spec("sep", fold=True)
                d = P.derive(spec, r["op_params"])
                self.assertTrue(d["ok"], d["reasons"])

    def test_tables_compile_state_unknown_is_out_of_scope(self):
        r = self._res("TRITON_ATTN_DIFFKV", dict(self._DIFF, o_gate_in_stage="sigmoid"))
        self.assertFalse(r["ok"])
        self.assertTrue(any("Inductor" in w for w in r["out_of_scope"]))

    def test_tables_rms_gate(self):
        r = self._res("TRITON_ATTN_DIFFKV", dict(self._DIFF, o_gate_in_stage="rms_sigmoid", o_norm_eps=1e-5))
        self.assertTrue(r["ok"], r["out_of_scope"])
        self.assertEqual((r["op_params"]["o_gate"], r["op_params"]["o_gate_fmt"], r["op_params"]["o_norm"],
                          r["op_params"]["o_norm_eps"]), ("sigmoid", "", "rms", 1e-5))
        self.assertFalse(self._res("TRITON_ATTN_DIFFKV", dict(self._DIFF, o_gate_in_stage="rms_sigmoid"))["ok"])
        self.assertFalse(self._res("TRITON_ATTN_DIFFKV", dict(self._DIFF, o_gate_in_stage="swish"))["ok"])

    def test_every_attention_table_has_the_gate_rules(self):
        BT = _bt()
        for backend in ("TRITON_ATTN_DIFFKV", "ROCM_ATTN", "ROCM_AITER_UNIFIED_ATTN"):
            with self.subTest(backend=backend):
                o = BT.load(backend)["ops"]["decode_attention"]
                self.assertTrue({"o_gate", "o_gate_fmt", "o_norm", "o_norm_eps"} <= set(o["op_params"]))
                self.assertEqual(o["inputs"]["o_gate_in_stage"]["default"], "''")
                # the compile state is not guessed: unknown is None, which a gated stage turns out of scope
                self.assertEqual(o["inputs"]["gate_compiled"]["default"], "None")
        r = self._res("ROCM_AITER_UNIFIED_ATTN", dict(BackendTableTest._AITER, o_gate_in_stage="sigmoid",
                                                      gate_compiled=False))
        self.assertTrue(r["ok"], r["out_of_scope"])
        self.assertEqual(r["op_params"]["o_gate_fmt"], "bf16")
        r = self._res("ROCM_ATTN", dict(BackendTableTest._ROCM, o_gate_in_stage="rms_sigmoid", o_norm_eps=1e-6))
        self.assertTrue(r["ok"], r["out_of_scope"])
        self.assertEqual(r["op_params"]["o_norm"], "rms")


def _deploy_map():
    import json
    path = os.path.normpath(os.path.join(TDIR, "..", "..", "contract_recipes", "deploy_map.json"))
    with open(path) as fh:
        return json.load(fh)


class SinkTest(unittest.TestCase):
    """sink_fmt / SINK_PATH: the sink tensor at the stage's listed weight path, in its own format (bf16
    or fp32), widened by the kernel; none listed keeps mk_stage's attribute lookup."""

    NAME = "sinkbf16_swa_fold_fp8_w2"

    def _derive(self, weights=None, **over):
        spec = M.op_spec(self.NAME)
        if weights is not None:
            spec["weights"] = list(weights)
        op = dict(M.op_params(self.NAME), **over)
        return P.derive(spec, op)

    def test_the_sink_path_comes_from_the_op_spec_weights(self):
        r = self._derive()
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["SINKS"], r["params"]["SINK_FMT"], r["params"]["SINK_PATH"]),
                         (True, "bf16", "self_attn.swa_sink_bias"))

    def test_no_listed_sink_keeps_the_attribute_lookup(self):
        r = self._derive(weights=[])
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["SINK_FMT"], r["params"]["SINK_PATH"]), ("bf16", ""))
        for name in ("swa_sinks_w2", "fold_fp8_swa_xpacked_w2", "gate_qgate_eager_sinks_w3"):
            p = P.derive(M.op_spec(name), M.op_params(name))["params"]
            self.assertEqual((p["SINK_FMT"], p["SINK_PATH"]), ("fp32", ""), name)

    def test_other_weights_are_not_sinks(self):
        r = self._derive(weights=["self_attn.attn._k_scale", "self_attn.sink_proj.weight", "self_attn.swa_sink_bias"])
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual(r["params"]["SINK_PATH"], "self_attn.swa_sink_bias")

    def test_two_sink_weights_are_refused(self):
        r = self._derive(weights=["self_attn.swa_sink_bias", "self_attn.attn_sinks"])
        self.assertFalse(r["ok"])
        self.assertTrue(any("ambiguous" in x for x in r["reasons"]))

    def test_a_listed_sink_with_sinks_off_is_refused(self):
        r = self._derive(sinks=False)
        self.assertFalse(r["ok"])
        self.assertTrue(any("sinks is off" in x for x in r["reasons"]))
        p = self._derive(weights=[], sinks=False)["params"]
        self.assertEqual((p["SINK_FMT"], p["SINK_PATH"]), ("", ""))

    def test_sink_fmt_is_required_with_sinks_and_not_defaulted(self):
        op = M.op_params(self.NAME)
        del op["sink_fmt"]
        r = P.derive(M.op_spec(self.NAME), op)
        self.assertFalse(r["ok"])
        self.assertTrue(any("sink_fmt" in x for x in r["reasons"]))
        self.assertIn("sink_fmt", P.required_for({"sinks": True}))
        self.assertNotIn("sink_fmt", P.required_for({"sinks": False}))
        self.assertEqual(P.CONDITIONAL_REQUIRED["sinks"], {True: ["sink_fmt"]})
        # without sinks the key is not read
        op = dict(M.op_params("gqa16_fp8_split"))
        self.assertNotIn("sink_fmt", op)
        self.assertTrue(P.derive(M.op_spec("gqa16_fp8_split"), op)["ok"])

    def test_unknown_sink_formats_are_refused(self):
        for bad in ("fp16", "fp8_e4m3fnuz", "", None, "float32"):
            with self.subTest(fmt=bad):
                self.assertFalse(self._derive(sink_fmt=bad)["ok"])

    def test_off_value_of_the_old_format(self):
        self.assertEqual(P.OFF_VALUES["SINK_FMT"], ("fp32",))
        self.assertEqual(P.SINK_FMTS, ("fp32", "bf16"))

    def test_fill_renders_the_sink_keys(self):
        p = self._derive()["params"]
        out = P.fill(P.template_source(), p)
        ast.parse(out)
        self.assertIn("SINK_FMT = 'bf16'", out)
        self.assertIn("SINK_PATH = 'self_attn.swa_sink_bias'", out)

    def test_the_kernel_widens_a_bf16_sink_on_load(self):
        src = P.template_source()
        self.assertIn('SINKS and SINK_FMT == "bf16"', src)
        # a 2-byte load at head * 2, bitcast to bf16 and extended (exact), never a host conversion
        i = src.index('SINKS and SINK_FMT == "bf16"')
        body = src[i:i + 700]
        for needle in ("_i16()", "_ci32(2)", "BitcastOp(_bf16()", "ExtFOp(_f32()"):
            self.assertIn(needle, body)

    def test_mk_stage_reads_the_path_and_converts_nothing(self):
        with open(os.path.join(TDIR, "mk_stage.py")) as fh:
            src = fh.read()
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_sinks")
        seg = ast.get_source_segment(src, fn)
        self.assertIn("SINK_PATH", seg)
        self.assertIn("_SINK_DTYPES[SINK_FMT]", seg)
        calls = {n.func.attr for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        self.assertFalse(calls & {"to", "float", "bfloat16", "type", "copy_", "clone"}, calls)

    def test_bench_shape_reproduces_the_defect(self):
        s = M.SHAPES[self.NAME]
        self.assertFalse(s["from_test_model"])
        self.assertTrue(s["op_params"]["window"] and s["op_params"]["kv_write"] == "fold")
        self.assertEqual(s["op_params"]["sink_fmt"], "bf16")
        attr = s["sink"]["path"].rpartition(".")[2]
        self.assertTrue(attr.endswith("_sink_bias"))
        self.assertEqual(M.op_spec(self.NAME)["weights"], [s["sink"]["path"]])
        self.assertEqual(M.stage_spec(self.NAME)["weights"], [s["sink"]["path"]])
        try:
            import torch
        except ImportError:
            self.skipTest("no torch")
        layer = M.Layer(self.NAME, "cpu")
        t = getattr(layer.self_attn, attr)
        self.assertEqual((t.dtype, t.numel()), (torch.bfloat16, s["n_q_heads"]))
        # the v3 lookup (the default attribute names on self_attn / the layer, fp32) finds nothing
        names = ("sinks", "attn_sinks")
        found = [n for m in (layer.self_attn, layer) for n in names if getattr(m, n, None) is not None]
        self.assertEqual(found, [])
        # the bench's logits are the bf16 parameter widened exactly
        w = M.sinks_of(self.NAME, layer)
        self.assertEqual(w.dtype, torch.float32)
        self.assertTrue(torch.equal(w, t.detach().float()))
        self.assertIsNone(M.sinks_of(self.NAME, layer, variant="sinks_dropped"))
        self.assertFalse(torch.equal(M.sinks_of(self.NAME, layer, variant="sink_fmt_flip"), w))

    def test_old_sink_shapes_keep_their_fp32_buffer(self):
        try:
            import torch
        except ImportError:
            self.skipTest("no torch")
        layer = M.Layer("swa_sinks_w2", "cpu")
        self.assertEqual(layer.self_attn.sinks.dtype, torch.float32)
        self.assertTrue(torch.equal(M.sinks_of("swa_sinks_w2", layer), layer.self_attn.sinks))

    def test_masked_positions_are_not_addressed_past_the_row(self):
        # L5 (the real stage): the block table ends at the row's last block, so a tile's tail past
        # seq_len - 1 must address a valid position (clamped), not the next table entry
        src = P.template_source()
        # version 5: the clamp is _clamp(); the block-table reads (_page_entries) and every K / V address of
        # the round (_round_body) go through it
        i = src.index("def _clamp(")
        j = src.index("# --- scores:", i)
        body = src[i:j]
        self.assertIn("apos = _clamp(pos, last, first)", body)                # the table entries
        self.assertIn("apos = arith.MinSIOp(pos, lastp).result", body)
        self.assertIn("apos = arith.MaxSIOp(apos, first).result", body)
        self.assertIn("arith.DivUIOp(apos, _ci32(BLOCK_SIZE))", body)
        self.assertIn("arith.RemUIOp(apos, _ci32(BLOCK_SIZE))", body)
        self.assertNotIn("DivUIOp(pos, _ci32(BLOCK_SIZE))", body)
        self.assertIn("slot_bytes(clamp(kpos), POS_BYTES)", body)          # the K rows
        self.assertIn("apos = clamp(pos)", body)                            # the page bases and the V rows
        self.assertEqual(body.count("slot_bytes("), 3)                      # def + K + V, no unclamped one

    def test_bench_poisons_the_block_table_past_each_row(self):
        try:
            import torch
        except ImportError:
            self.skipTest("no torch")
        for name in M.shape_names():
            with self.subTest(shape=name):
                s, p = M.SHAPES[name], M.SHAPES[name]["op_params"]
                w, ctx = M.widths(name)[0], M.contexts(name)[0]
                kv = M.make_kv(name, ctx, w, "cpu")
                if M._tok(name):
                    # version 7 (SGLang req_to_token): each decode row's own table row, poisoned past its length
                    # (an SGLang padding row has length 1)
                    bt = M.table_rows(name, kv)
                    for r, n in enumerate(kv.lens):
                        self.assertTrue(bool((bt[r, n:] == M.BT_POISON).all()))
                        self.assertTrue(bool((bt[r, :n] < M.BT_POISON).all()))
                    continue
                per_row = -(-ctx // int(p["block_size"]))
                bt = kv.md.block_table
                self.assertTrue(bool((bt[:, per_row:] == M.BT_POISON).all()))
                self.assertTrue(bool((bt[:, :per_row] < M.BT_POISON).all()))

    # --- tables / deploy_map ---------------------------------------------------------------------

    def test_tables_take_the_format_from_the_sink_dtype(self):
        BT = _bt()
        base = dict(BackendTableTest._AITER)
        for backend, dep in (("ROCM_AITER_UNIFIED_ATTN", base), ("ROCM_ATTN", dict(BackendTableTest._ROCM)),
                             ("TRITON_ATTN_DIFFKV", dict(GateTest._DIFF))):
            with self.subTest(backend=backend):
                o = BT.load(backend)["ops"]["decode_attention"]
                self.assertNotIn("default", o["inputs"]["sink_dtype"])   # a weight fact, never defaulted
                self.assertIn("sink_fmt", o["op_params"])
                r = BT.resolve(BT.load(backend), "decode_attention", dict(dep, has_sinks=True, sink_dtype="bf16"))
                self.assertEqual(r["op_params"]["sink_fmt"], "bf16")
                r = BT.resolve(BT.load(backend), "decode_attention", dict(dep, has_sinks=False, sink_dtype=""))
                self.assertEqual(r["op_params"]["sink_fmt"], "")
                r = BT.resolve(BT.load(backend), "decode_attention", dict(dep, has_sinks=True, sink_dtype="fp16"))
                self.assertFalse(r["ok"])
                self.assertTrue(any("sink tensor" in w for w in r["out_of_scope"]))
                d = dict(dep, has_sinks=True)
                d.pop("sink_dtype")
                self.assertIn("sink_dtype", BT.resolve(BT.load(backend), "decode_attention", d)["missing"])

    def test_diffkv_bf16_sinks_derive_with_the_listed_path(self):
        BT = _bt()
        dep = {"gfx": "gfx942", "model_dtype": "bf16", "kv_cache_dtype": "fp8", "num_q_heads": 8,
               "num_kv_heads": 1, "head_size_qk": 192, "head_size_v": 128, "block_size": 16, "width": 2,
               "decode_cudagraph": False, "sliding_window": 64, "has_sinks": True, "softmax_scale": 192 ** -0.5,
               "kv_cache_stride": [16 * 320, 16 * 320, 320, 1], "block_table_stride": 48, "sink_dtype": "bf16"}
        r = BT.resolve(BT.load("TRITON_ATTN_DIFFKV"), "decode_attention", dep)
        self.assertTrue(r["ok"], r["out_of_scope"])
        d = P.derive(M.op_spec(self.NAME), r["op_params"])
        self.assertTrue(d["ok"], d["reasons"])
        self.assertEqual((d["params"]["SINK_FMT"], d["params"]["SINK_PATH"]), ("bf16", "self_attn.swa_sink_bias"))

    def test_deploy_map_reads_the_stage_sink_weight_dtype(self):
        BT = _bt()
        dm = _deploy_map()
        idx = {"self_attn.swa_sink_bias": [[8], "bfloat16"], "self_attn.attn_sinks": [[8], "float32"],
               "self_attn.o_proj.weight": [[64, 64], "bfloat16"], "self_attn.h_sink": [[8], "float16"]}
        cases = ((["self_attn.swa_sink_bias"], True, "bf16"), (["self_attn.o_proj.weight", "self_attn.attn_sinks"], True, "fp32"),
                 ([], False, ""), ([], True, None), (["self_attn.missing_sink"], True, None),
                 (["self_attn.h_sink"], True, "float16"))
        for backend in ("TRITON_ATTN_DIFFKV", "ROCM_ATTN", "ROCM_AITER_UNIFIED_ATTN"):
            rule = dm["tables"][backend]["decode_attention"]["sink_dtype"]
            self.assertEqual(rule["from"], "expr")
            self.assertEqual(rule["bind"]["w"], {"from": "stage", "key": "weights"})
            for w, hs, want in cases:
                with self.subTest(backend=backend, w=w, hs=hs):
                    self.assertEqual(BT.evaluate(rule["expr"], {"w": w, "idx": idx, "hs": hs}), want)



class SGLangKVTest(unittest.TestCase):
    """Version 7: SGLang's token-addressed KV -- V in its own allocation (kv_strides v_page / v_head / v_pos), the
    table SGLang's req_to_token read at req_pool_indices (bt_rows "req_pool", 64-bit entry offsets), page size 1,
    the log-sum-exp split merge (split_merge "lse"); every new key off keeps the version-6 parameters."""

    SGL = ("sgl_mimo_full_fold_fp8_tok", "sgl_tok_gqa4_bf16_pad_w3")
    NEW_OFF = {"BT_ROWS": "", "KV_SPLIT": False, "KV_V_PAGE_STRIDE": 0, "KV_V_HEAD_STRIDE": 0, "SPLIT_MERGE": ""}

    def _derive(self, name, **over):
        op = dict(M.op_params(name), **over)
        return P.derive(M.op_spec(name), op)

    def test_the_sglang_shapes_render_the_new_keys(self):
        for name in self.SGL:
            with self.subTest(shape=name):
                s, op = M.SHAPES[name], M.op_params(name)
                r = self._derive(name)
                self.assertTrue(r["ok"], r["reasons"])
                p = r["params"]
                hkv = op["n_kv_heads"]
                self.assertEqual((p["BT_ROWS"], p["KV_SPLIT"], p["SPLIT_MERGE"], p["BLOCK_SIZE"]),
                                 ("req_pool", True, "lse", 1))
                self.assertEqual((p["KV_PAGE_STRIDE"], p["KV_HEAD_STRIDE"], p["KV_POS_STRIDE"], p["KV_V_OFFSET"]),
                                 (hkv * s["qk_dim"], s["qk_dim"], 0, 0))
                self.assertEqual((p["KV_V_PAGE_STRIDE"], p["KV_V_HEAD_STRIDE"], p["KV_V_POS_STRIDE"]),
                                 (hkv * s["v_dim"], s["v_dim"], 0))
                self.assertEqual((p["KV_X"], p["KV_X_STRIDE"], p["KV_V_DIM_STRIDE"]), (0, 0, 0))
        self.assertTrue(M.SHAPES["sgl_mimo_full_fold_fp8_tok"]["from_test_model"])
        self.assertFalse(M.SHAPES["sgl_tok_gqa4_bf16_pad_w3"]["from_test_model"])

    def test_every_other_shape_keeps_the_new_keys_off(self):
        for name in M.shape_names():
            if name in self.SGL:
                continue
            with self.subTest(shape=name):
                p = self._derive(name)["params"]
                self.assertEqual({k: p[k] for k in self.NEW_OFF}, self.NEW_OFF)

    def test_the_mimo_shape_is_the_sglang_table_s_statement(self):
        # the op_params the backend table sgl_triton_decode resolves for the development model's full-attention
        # stage (TP4 rank) are the bench shape's, key for key
        bt = _bt()
        table = bt.load("sgl_triton_decode", "sglang")
        self.assertEqual([x for x in bt.validate(table) if x.startswith("ops.decode_attention")], [])
        dep = {"gfx": "gfx942", "model_dtype": "bf16", "kv_cache_dtype": "fp8_e4m3", "num_q_heads": 16,
               "num_kv_heads": 1, "head_size_qk": 192, "head_size_v": 128, "block_size": 1, "width": 1,
               "sliding_window": 0, "has_sinks": False, "softmax_scale": 192 ** -0.5, "kv_cache_stride": [192, 192, 1],
               "block_table_stride": 140004, "o_gate_in_stage": "", "sink_dtype": "", "device_core_count": 304,
               "v_cache_stride": [128, 128, 1], "max_kv_splits": 16}
        r = bt.resolve(table, "decode_attention", dep)
        self.assertTrue(r["ok"], r)
        name = "sgl_mimo_full_fold_fp8_tok"
        mine = {k: v for k, v in M.op_params(name).items() if k != "threads"}
        self.assertEqual(r["op_params"], mine)
        self.assertTrue(P.derive(M.op_spec(name), r["op_params"])["ok"])

    def test_stride_rules_of_the_separate_v(self):
        name = "sgl_mimo_full_fold_fp8_tok"
        st = M.op_params(name)["kv_strides"]
        cases = {
            "v_offset": dict(st, v_offset=192),                  # V has its own base pointer
            "v_page": dict(st, v_page=0),
            "partial": {k: v for k, v in st.items() if k != "v_head"},
            "x_and_v": dict(st, x=16, x_stride=16, v_dim=1),       # the two extensions do not mix
            "head_overlap": None,
        }
        for what, kvs in cases.items():
            if kvs is None:
                continue
            with self.subTest(case=what):
                self.assertFalse(self._derive(name, kv_strides=kvs)["ok"])
        # a paged separate V needs positive position strides
        r = self._derive(name, block_size=16, bt_rows="")
        self.assertFalse(r["ok"])
        self.assertTrue(any("pos and v_pos" in x for x in r["reasons"]), r["reasons"])
        ok = self._derive(name, block_size=16, bt_rows="",
                          kv_strides=dict(st, page=16 * 192, pos=192, v_page=16 * 128, v_pos=128))
        self.assertTrue(ok["ok"], ok["reasons"])
        # two kv heads whose rows overlap
        other = "sgl_tok_gqa4_bf16_pad_w3"
        st2 = M.op_params(other)["kv_strides"]
        self.assertFalse(self._derive(other, kv_strides=dict(st2, v_head=32))["ok"])
        self.assertTrue(self._derive(other)["ok"])

    def test_req_pool_rows_are_token_rows(self):
        name = "sgl_mimo_full_fold_fp8_tok"
        st = dict(M.op_params(name)["kv_strides"], page=32 * 192, pos=192, v_page=32 * 128, v_pos=128)
        r = self._derive(name, block_size=32, kv_strides=st)
        self.assertFalse(r["ok"])
        self.assertTrue(any("req_to_token holds one cache row per token" in x for x in r["reasons"]), r["reasons"])

    def test_unknown_values_are_refused(self):
        name = "sgl_mimo_full_fold_fp8_tok"
        for key, val in (("bt_rows", "i64"), ("split_merge", "mean"), ("sink_at", "combine")):
            with self.subTest(key=key):
                r = self._derive(name, **{key: val})
                self.assertFalse(r["ok"])
                self.assertTrue(any(key in x for x in r["reasons"]), r["reasons"])
        # the version-6 statements without the new keys are the off values
        p = P.derive(M.op_spec("mimo_full_fold_fp8_long"), {k: v for k, v in M.op_params("mimo_full_fold_fp8_long").items()
                                                             if k not in ("bt_rows", "split_merge")})["params"]
        self.assertEqual({k: p[k] for k in self.NEW_OFF}, self.NEW_OFF)

    def test_the_kernel_forms_the_req_to_token_offset_in_64_bits(self):
        # SGLang's req_to_token [4097, 140004] int32: (4096 * 140004 + pos) * 4 > 2^31, so with BT_ROWS the row
        # index (int64 req_pool_indices) and the entry offset stay 64-bit; the vLLM path keeps its i32 offset
        src = P.template_source()
        self.assertIn('rpi = llvm.LoadOp(_i64(), d._ptr(d.addr(args_["rows"], _i64_of(_mul(row, _ci32(8))))), '
                      'alignment=8).result', src)
        self.assertIn("btrow = arith.MulIOp(rpi, d.c_i64(BT_STRIDE)).result", src)
        self.assertIn("eoff = arith.MulIOp(arith.AddIOp(btrow, _i64_of(pidx)).result, d.c_i64(4)).result", src)
        self.assertIn("eoff = _i64_of(_mul(arith.AddIOp(bt_row, pidx).result, _ci32(4)))", src)
        self.assertIn("bt_row = _mul(row, _ci32(BT_STRIDE)) if btrow is None else None", src)
        self.assertGreater((4096 * 140004 + 131071) * 4, 2 ** 31 - 1)

    def test_the_kernel_reads_and_writes_v_through_its_own_base(self):
        src = P.template_source()
        self.assertIn('"vcache": d.as_i64(v_cache) if KV_SPLIT else None', src)
        self.assertIn('_load_words(args_["vcache"] if KV_SPLIT else args_["cache"]', src)
        self.assertIn('vdst = args_["vcache"]', src)
        self.assertIn("io.store(vdst, ", src)
        self.assertIn("V_PAGE_BYTES = (KV_V_PAGE_STRIDE if KV_SPLIT else KV_PAGE_STRIDE) * ESIZE", src)
        self.assertIn("VVEC = (_pow2_div(V_PAGE_BYTES, V_HEAD_BYTES, V_POS_BYTES", src)
        self.assertIn("vbase_of = vpbase_of if KV_SPLIT else pbase_of", src)

    def test_mk_stage_reads_the_sglang_handle(self):
        with open(os.path.join(TDIR, "mk_stage.py")) as fh:
            src = fh.read()
        # MKSLIM3-T1: the launcher reads roles as the handle declares them (kv.mk_fields); the SGLang names are the
        # example hook's declaration (below) and the deprecated --legacy-fields table (same names as WP-T's)
        roles = next(ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n, ast.Assign)
                     and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["ROLES"])
        with open(os.path.join(os.path.dirname(TDIR), "legacy_fields.json")) as fh:
            fb = json.load(fh)["ops"]["decode_attention"]
        for role, names in (("k_cache", ["k_cache", "cache"]), ("v_cache", ["v_cache"]),
                            ("token_table", ["req_to_token"]), ("table_rows", ["req_pool_indices"]),
                            ("seq_lens_i32", ["seq_lens_i32"])):
            self.assertIn(role, roles)
            self.assertEqual(fb[role], names)
        for line in ('rows = _first(_cands(kv, "table_rows", (kv,)), "token table rows", torch.int64)',
                     'bt = _first(_cands(kv, "token_table", (kv,)), "token table", torch.int32)',
                     'seq = _first(_cands(kv, "seq_lens_i32", (kv,)), "int32 sequence lengths", torch.int32)',
                     'cache = _buffer(kv, "k_cache", "K cache")', 'vcache = _buffer(kv, "v_cache", "V cache")',
                     'got["v_cache"] = a["vcache"]', 'got["bt_rows"] = a["rows"]'):
            self.assertIn(line, src)
        # the SGLang handle's own fields (cases_sglang.DecodeKV) are what the bench hands the stage
        # OLD scripts/cases_sglang.py is the kernel-ut SGLang example hook now
        with open(os.path.join(REPO, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut", "layer",
                               "examples", "sglang", "hooks", "cases_sglang.py")) as fh:
            cs = fh.read()
        for attr in ("self.k_cache, self.v_cache", "self.req_to_token", "self.req_pool_indices",
                     "self.seq_lens_i32", "self.slots"):
            self.assertIn(attr, cs)
        for decl in ('k_cache="k_cache"', 'v_cache="v_cache"', 'token_table="req_to_token"',
                     'table_rows="req_pool_indices"', 'seq_lens_i32="seq_lens_i32"', 'slot_mapping="slots"'):
            self.assertIn(decl, cs)

    def test_the_bench_handle_is_sglang_s(self):
        try:
            import torch
        except ImportError:
            self.skipTest("no torch")
        name = "sgl_tok_gqa4_bf16_pad_w3"
        kv = M.make_kv(name, 77, 3, "cpu")
        self.assertIsNone(kv.cache)
        self.assertIsNone(kv.md)
        self.assertEqual((kv.req_to_token.dtype, kv.req_pool_indices.dtype, kv.seq_lens.dtype, kv.seq_lens_i32.dtype,
                          kv.slots.dtype), (torch.int32, torch.int64, torch.int64, torch.int32, torch.int64))
        # row 1 is SGLang CUDA-graph padding: req_pool_indices 0, seq_len 1, the dummy slot 0
        self.assertEqual((kv.rows_host[1], kv.lens[1], kv.slot_host[1]), (0, 1, 0))
        # a real row's tokens: descending pool rows, never row 0, slot = the last position's row
        ids = kv.req_to_token[kv.rows_host[0], :77]
        self.assertTrue(bool((ids[1:] < ids[:-1]).all()))
        self.assertGreater(int(ids.min()), 0)
        self.assertEqual(kv.slot_host[0], int(ids[76]))
        # the readback is the K buffer then the V buffer
        rb = M.kv_readback(name, kv)
        self.assertEqual(rb.numel(), kv.k_cache.numel() + kv.v_cache.numel())
        # the development model's table rows sit past 2^31 bytes
        mimo = "sgl_mimo_full_fold_fp8_tok"
        kv2 = M.make_kv(mimo, 1024, 1, "cpu")
        self.assertEqual(tuple(kv2.req_to_token.shape), (4097, 140004))
        self.assertGreater(kv2.rows_host[0] * 140004 * 4, 2 ** 31)


class TpWriteRefusedTest(unittest.TestCase):
    """U1: a tp > 1 stage that writes a folded cache write is refused by derive (the multi-rank bench sums row-parallel
    partials; a per-rank cache / state write is not modelled) -- the same stage at tp 1 derives as before."""

    def test_tp2_is_refused_and_tp1_unchanged(self):
        sel = lambda name: M.op_params(name).get('kv_write') == 'fold'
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
