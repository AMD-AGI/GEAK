"""moe_experts template: parameter derivation, rejections and the source fill (CPU, stdlib only)."""

import ast
import copy
import importlib.util
import os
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

DEV = "mxfp4_silu_e256_k8_h4096_i512"
OAI = "swigluoai_bias_e32_k4_h2880_i384_w2"
CAT = "concat_silu_e64_k6_h2048_i256_f32inter_w3"


def _spec(name, **skeleton):
    s = M.op_spec(name)
    if skeleton:
        s["skeleton"] = skeleton
    return s


def _port(spec, name):
    return next(q for q in spec["inputs"] + spec["outputs"] if q["name"] == name)


class DeriveTest(unittest.TestCase):
    def test_every_bench_shape_fits(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                r = P.derive(M.op_spec(name), M.op_params(name), gfx="gfx942")
                self.assertTrue(r["ok"], r["reasons"])
                p, e = r["params"], r["estimate"]
                # OT-B1 / B4: the optional switches add their keys (ORDER_B) only when on; the original
                # assertion is kept for every shape without them
                b_keys = {k for k in P.ORDER_B if k in p}
                if not b_keys:
                    self.assertEqual(set(p), set(P.ORDER))
                else:
                    self.assertEqual(set(p), set(P.ORDER) | b_keys)
                # V8: one task per 32 intermediate columns, or per activation-quant group with ACT_Q
                # (the original assertion, kept for every shape without ACT_Q); OT-B4: per pick incl. shared
                picks = p["TOPK"] + p.get("SHARED", 0)
                if not p["ACT_Q"]:
                    self.assertEqual(e["tasks"], p["WIDTH"] * picks * p["INTER"] // 32)
                else:
                    self.assertEqual(e["tasks"], p["WIDTH"] * picks * p["INTER"] // p["ACT_GROUP"])
                self.assertEqual(e["lds_bytes"], P.lds_bytes(p))
                self.assertEqual(e["scratch_bytes"], 0)

    def test_the_bench_has_shapes_beyond_the_development_model(self):
        self.assertGreaterEqual(len(M.shape_names(include_test_model=False)), 2)

    def test_shapes_and_ports_come_from_the_spec_and_switches_from_op_params(self):
        p = P.derive(M.op_spec(OAI), M.op_params(OAI))["params"]
        self.assertEqual((p["WIDTH"], p["HIDDEN"], p["TOPK"], p["N_EXPERTS"], p["INTER"]), (2, 2880, 4, 32, 384))
        self.assertEqual((p["X_PORT"], p["ID_PORT"], p["WT_PORT"], p["OUT_PORT"]),
                         ("x", "topk_ids", "topk_weights", "out"))
        self.assertEqual((p["ACT"], p["ACT_ALPHA"], p["ACT_LIMIT"], p["ACT_RESIDUAL"]), ("swigluoai", 1.702, 7.0, True))
        self.assertEqual((p["BIAS_FMT"], p["B13_PATH"], p["B2_PATH"]), ("fp32", M.B13, M.B2))
        self.assertEqual(p["WT_FMT"], "bf16")
        self.assertEqual(p["W13_STRIDES"], tuple(M.op_params(OAI)["w13_strides"][c] for c in "ekn"))

    def test_strides_are_the_layouts(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                lay = M._layout(name)
                for t in ("w13", "w13_scale", "w2", "w2_scale"):
                    if t in lay:            # V8: bf16 weights have no scale tensors
                        self.assertEqual(p[t.upper() + "_STRIDES"], lay[t][1])
                    else:
                        self.assertEqual(p[t.upper() + "_STRIDES"], (0, 0, 0))

    def test_every_foreign_shape_uses_another_layout(self):
        """Not just other sizes: the n / expert / scale strides are not the development model's formulas."""
        def vllm(name):
            E, H, I = M.op_params(name)["n_experts"], M.SHAPES[name]["hidden"], M.SHAPES[name]["inter"]
            return {"e": H // 2 * 2 * I, "k": 1, "n": H // 2}, {"e": H // 32 * 2 * I, "k": 2 * I, "n": 1}

        self.assertEqual((M.op_params(DEV)["w13_strides"], M.op_params(DEV)["w13_scale_strides"]), vllm(DEV))
        for name in M.shape_names(include_test_model=False):
            with self.subTest(shape=name):
                op = M.op_params(name)
                self.assertNotEqual((op["w13_strides"], op.get("w13_scale_strides")), vllm(name))

    def test_routing_inputs_are_told_apart_by_dtype(self):
        s = M.op_spec(DEV)
        s["inputs"] = s["inputs"][::-1]
        p = P.derive(s, M.op_params(DEV))["params"]
        self.assertEqual((p["X_PORT"], p["ID_PORT"], p["WT_PORT"]), ("x", "topk_ids", "topk_weights"))

    def test_bf16_routing_weights_are_not_taken_for_x(self):
        p = P.derive(M.op_spec(OAI), M.op_params(OAI))["params"]
        self.assertEqual((p["X_PORT"], p["WT_PORT"], p["WT_FMT"]), ("x", "topk_weights", "bf16"))

    def test_no_bias_takes_four_weights(self):
        p = P.derive(M.op_spec(DEV), M.op_params(DEV))["params"]
        self.assertEqual((p["BIAS_FMT"], p["B13_PATH"], p["B2_PATH"]), ("", "", ""))
        self.assertEqual((p["W13_PATH"], p["W13S_PATH"], p["W2_PATH"], p["W2S_PATH"]), (M.W13, M.W13S, M.W2, M.W2S))

    def test_port_kinds_come_from_the_skeleton(self):
        sk = {"inputs": {"x": {"kind": "layer_input"}, "topk_ids": {"kind": "layer_input"},
                         "topk_weights": {"kind": "layer_input"}},
              "outputs": {"out": {"kind": "handoff"}}}
        p = P.derive(_spec(DEV, **sk), M.op_params(DEV))["params"]
        self.assertEqual((p["X_HANDOFF"], p["ID_HANDOFF"], p["WT_HANDOFF"], p["OUT_HANDOFF"]), (False, False, False, True))
        p = P.derive(M.op_spec(DEV), M.op_params(DEV))["params"]
        self.assertEqual((p["X_HANDOFF"], p["ID_HANDOFF"], p["WT_HANDOFF"], p["OUT_HANDOFF"]), (True, True, True, False))

    def test_the_skeleton_sets_threads(self):
        r = P.derive(_spec(DEV, threads=512), M.op_params(DEV))
        self.assertEqual(r["params"]["THREADS"], 512)

    def _rejects(self, name, why, *, spec=None, op_params=None):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name))
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_every_backend_fact_is_required(self):
        for key in P.REQUIRED:
            with self.subTest(missing=key):
                op = M.op_params(DEV)
                del op[key]
                self._rejects(DEV, repr(key), op_params=op)

    def test_unknown_switch_values(self):
        for key, bad in (("w_fmt", "fp8"), ("scale_fmt", "ue4m3"), ("scale_swizzle", "cdna4"),
                         ("gate_up", "split"), ("act", "gelu"), ("acc", "fp16"), ("bias_fmt", "bf16"),
                         ("inter_fmt", "fp8"), ("gamma_at", "gemm1_in"), ("expert_out_fmt", "fp16"),
                         # V8: bf16 became a valid combine format (a running bf16 sum); fp16 is not one
                         ("combine_fmt", "fp16"), ("out_fmt", "fp32")):
            with self.subTest(key=key):
                op = M.op_params(DEV)
                op[key] = bad
                self._rejects(DEV, f"{key} {bad!r} is not one of", op_params=op)

    def test_group_is_one_16_byte_load(self):
        op = M.op_params(DEV)
        op["w_group"] = 16
        self._rejects(DEV, "w_group 16 is not 32", op_params=op)

    def test_activation_constants(self):
        op = M.op_params(OAI)
        op["act_alpha"] = 0.0
        self._rejects(OAI, "act_alpha 0.0 is not positive", op_params=op)
        op = M.op_params(OAI)
        op["act_limit"] = -1.0
        self._rejects(OAI, "act_limit -1.0 is not positive", op_params=op)

    def test_out_fmt_is_the_output_dtype(self):
        s = M.op_spec(DEV)
        s["outputs"][0]["dtype"] = "fp32"
        self._rejects(DEV, "out_fmt is 'bf16'", spec=s)

    def test_stride_records(self):
        for bad, why in (([1, 2, 3], "is not {'e', 'k', 'n'}"), ({"e": 1, "k": "x", "n": 2}, "not integer strides"),
                         ({"e": 0, "k": 1, "n": 16}, "non-positive stride")):
            with self.subTest(bad=bad):
                op = M.op_params(DEV)
                op["w13_scale_strides"] = bad
                self._rejects(DEV, why, op_params=op)

    def test_k_must_be_contiguous(self):
        op = M.op_params(DEV)
        op["w2_strides"] = dict(op["w2_strides"], k=2)
        self._rejects(DEV, "w2_strides k stride 2 is not 1", op_params=op)

    def test_rows_must_be_16_byte_aligned(self):
        op = M.op_params(DEV)
        op["w13_strides"] = dict(op["w13_strides"], n=2056)
        self._rejects(DEV, "are not multiples of 16 bytes", op_params=op)

    def test_hidden_and_inter_whole_groups(self):
        s = M.op_spec(DEV)
        for q in s["inputs"][:1] + s["outputs"]:
            q["shape"] = "[1, 4080]"
        self._rejects(DEV, "hidden 4080 is not a multiple of 32", spec=s)
        s = M.op_spec(DEV)
        for q in s["inputs"][:1] + s["outputs"]:
            q["shape"] = "[1, 32]"
        self._rejects(DEV, "of at least 64", spec=s)
        op = M.op_params(DEV)
        op["inter"] = 500
        self._rejects(DEV, "inter 500 is not a positive multiple of 32", op_params=op)

    def test_top_k_range(self):
        op = M.op_params(DEV)
        op["n_experts"] = 4
        self._rejects(DEV, "top-k 8 is outside", op_params=op)
        op = M.op_params(DEV)
        op["n_experts"] = 0
        self._rejects(DEV, "n_experts 0 is not positive", op_params=op)

    def test_symbolic_hidden_is_out(self):
        s = M.op_spec(DEV)
        s["inputs"][0]["shape"] = "[w, H]"
        self._rejects(DEV, "constant hidden", spec=s)

    def test_routing_shapes_must_agree(self):
        s = M.op_spec(DEV)
        _port(s, "topk_weights")["shape"] = "[1, 6]"
        self._rejects(DEV, "one [rows, k]", spec=s)

    def test_output_must_be_the_input_shape(self):
        s = M.op_spec(DEV)
        s["outputs"][0]["shape"] = "[1, 2048]"
        self._rejects(DEV, "is not the input's", spec=s)

    def test_ports_not_the_expected_set(self):
        s = M.op_spec(DEV)
        _port(s, "topk_ids")["dtype"] = "int64"
        self._rejects(DEV, "are not hidden rows + int32 expert ids", spec=s)
        s = M.op_spec(DEV)
        s["outputs"].append(dict(s["outputs"][0], name="out2"))
        self._rejects(DEV, "are not hidden rows + int32 expert ids", spec=s)

    def test_weight_list(self):
        s = M.op_spec(DEV)
        s["weights"] = s["weights"][:3]
        self._rejects(DEV, "w13, w13 scale, w2, w2 scale, in that order", spec=s)
        s = M.op_spec(OAI)
        s["weights"] = s["weights"][:4]
        self._rejects(OAI, "and the w13 / w2 biases", spec=s)

    def test_port_name_shadowing_the_code(self):
        s = M.op_spec(DEV)
        s["inputs"][0]["name"] = "lane"
        s["outputs"][0]["shape"] = s["inputs"][0]["shape"]
        self._rejects(DEV, "collides with a name", spec=s)

    def test_over_the_skeleton_vgpr_budget(self):
        self._rejects(DEV, "over the skeleton's budget", spec=_spec(DEV, budget={"vgpr": 40}))

    def test_over_the_lds_budget(self):
        self._rejects(DEV, "LDS bytes", spec=_spec(DEV, budget={"lds_bytes": 4096}))

    def test_threads_not_a_wave_multiple(self):
        self._rejects(DEV, "THREADS 96", spec=_spec(DEV, threads=96))


class PortsTest(unittest.TestCase):
    def test_x_by_16_columns_routing_and_output_by_row(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                sp = P.skeleton_ports(p)
                spec = M.op_spec(name)
                # V9: an addend shape has a fourth input (tested in V13Test); the original set otherwise.
                self.assertEqual(set(sp["inputs"]) - ({"shared"} if p["ADDEND"] else set()),
                                 {"x", "topk_ids", "topk_weights"})
                self.assertEqual(set(sp["outputs"]), {"out"})
                x = sp["inputs"]["x"]
                self.assertEqual((x["unit"], x["tiles"], x["kind"]),
                                 ({"dim": 1, "size": 16}, p["HIDDEN"] // 16, _port(spec, "x")["kind"]))
                for n in ("topk_ids", "topk_weights"):
                    got = sp["inputs"][n]
                    self.assertEqual((got["unit"], got["tiles"], got["kind"]),
                                     ({"dim": 0, "size": 1}, p["WIDTH"], _port(spec, n)["kind"]))
                got = sp["outputs"]["out"]
                self.assertEqual((got["unit"], got["tiles"], got["kind"]),
                                 ({"dim": 0, "size": 1}, p["WIDTH"], _port(spec, "out")["kind"]))
                self.assertEqual(sp["tasks"], P.tasks(p))

    def test_the_bench_covers_every_port_kind(self):
        kinds = {(n, k) for s in M.SHAPES.values() for n, k in s["kinds"].items()}
        for port in ("x", "topk_ids", "topk_weights"):
            self.assertIn((port, "handoff"), kinds)
            self.assertIn((port, "layer_input"), kinds)
        self.assertIn(("out", "handoff"), kinds)
        self.assertIn(("out", "layer_output"), kinds)

    def test_the_bench_covers_every_switch(self):
        ops = [s["op_params"] for s in M.SHAPES.values()]
        for key, values in (("gate_up", P.GATE_UPS), ("act", P.ACTS), ("bias_fmt", P.BIAS_FMTS),
                            ("inter_fmt", P.INTER_FMTS), ("expert_out_fmt", P.EXPERT_OUT_FMTS),
                            ("act_residual", (True, False))):
            with self.subTest(key=key):
                self.assertEqual(set(values) - {o[key] for o in ops}, set())
        self.assertTrue(any(o["act_limit"] is not None for o in ops))
        self.assertTrue(any(o["act_alpha"] != 1.0 for o in ops))
        self.assertEqual({"fp32", "bf16"} - {s["wt_fmt"] for s in M.SHAPES.values()}, set())
        self.assertGreaterEqual(len({s["layout"] for s in M.SHAPES.values()}), 3)
        self.assertTrue(any(s["hidden"] // 32 % 64 for s in M.SHAPES.values()), "no shape guards the k lanes")


class FillTest(unittest.TestCase):
    def setUp(self):
        self.src = P.template_source()
        self.params = P.derive(M.op_spec(OAI), M.op_params(OAI))["params"]

    def test_the_template_carries_a_parameter_block(self):
        self.assertIsNotNone(P.BLOCK_RE.search(self.src))

    def test_the_template_block_has_every_parameter_and_no_bench_shape(self):
        ns = {}
        exec(P.BLOCK_RE.search(self.src).group(0), ns)
        self.assertEqual(set(P.ORDER) - set(ns), set())
        for name in M.shape_names():
            s = M.SHAPES[name]
            self.assertNotEqual(ns["HIDDEN"], s["hidden"], f"the placeholder hidden is bench shape {name}'s")
            self.assertNotEqual(ns["INTER"], s["inter"], f"the placeholder inter is bench shape {name}'s")
            self.assertNotEqual(ns["N_EXPERTS"], s["op_params"]["n_experts"],
                                f"the placeholder expert count is bench shape {name}'s")

    def test_render_is_the_params(self):
        ns = {}
        exec(P.render(self.params), ns)
        self.assertEqual({k: ns[k] for k in P.ORDER}, self.params)

    def test_fill_replaces_the_block_and_parses(self):
        out = P.fill(self.src, self.params)
        ast.parse(out)
        self.assertEqual(len(P.BLOCK_RE.findall(out)), 1)
        self.assertIn(P.render(self.params), out)
        self.assertIn("HIDDEN = 2880", out)
        self.assertIn("ACT = 'swigluoai'", out)

    def test_fill_renames_the_ports_to_the_stage_ports(self):
        p = copy.deepcopy(self.params)
        p.update(X_PORT="normed", ID_PORT="route_ids", WT_PORT="route_w", OUT_PORT="layer_out")
        out = P.fill(self.src, p)
        tree = ast.parse(out)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "stage_moe_experts")
        args = [a.arg for a in fn.args.kwonlyargs]
        self.assertEqual(args[:6], ["tid", "bid", "n_blocks", "normed", "route_ids", "route_w"])
        self.assertIn("layer_out", args)
        self.assertNotIn("port_", out.split("# --- end of parameters")[1])

    def test_every_io_call_names_a_port_of_the_stage_as_a_literal(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                sp = P.skeleton_ports(p)
                for n in ast.walk(ast.parse(P.fill(self.src, p))):
                    f = getattr(n, "func", None)
                    if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "io"
                            and f.attr in ("wait", "wait_all", "publish")):
                        continue
                    ports = sp["outputs"] if f.attr == "publish" else sp["inputs"]
                    self.assertIsInstance(n.args[0], ast.Constant)
                    self.assertIn(n.args[0].value, ports)

    def test_fill_renames_the_device_function(self):
        out = P.fill(self.src, self.params, device_fn="stage_mlp_experts")
        tree = ast.parse(out)
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("stage_mlp_experts", names)
        self.assertNotIn("stage_moe_experts", out)

    def test_fill_is_idempotent_on_its_own_output(self):
        once = P.fill(self.src, self.params)
        p2 = copy.deepcopy(self.params)
        p2["ACT_ALPHA"] = 1.5
        self.assertIn("ACT_ALPHA = 1.5", P.fill(once, p2))

    def test_source_without_a_block_is_refused(self):
        with self.assertRaises(ValueError):
            P.fill("def stage_moe_experts():\n    pass\n", self.params)

    def test_lds_bytes_is_the_kernel_layout(self):
        """params.lds_bytes and the stage module's LDS_BYTES describe the same allocation."""
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                tree = ast.parse(P.fill(self.src, p))
                ns = {}
                for node in tree.body:
                    if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
                        try:
                            exec(compile(ast.Module([node], []), "<fill>", "exec"), ns)
                        except Exception:
                            pass
                self.assertEqual(ns["LDS_BYTES"], P.lds_bytes(p))


FP8 = "fp8blk_tiled_actq_e256_k8_h7168_i256"
BF = "bf16_dense_gu_rounded_e128_k8_h2048_i768_w2"


class WideFormatsTest(unittest.TestCase):
    """V8: block-scaled fp8 and bf16 expert weights, activation quant, tile shuffle, the extra roundings."""

    def _rejects(self, name, why, *, spec=None, op_params=None, gfx="gfx942"):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name), gfx=gfx)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_the_new_shapes_carry_their_switches(self):
        p = P.derive(M.op_spec(FP8), M.op_params(FP8))["params"]
        self.assertEqual((p["W_FMT"], p["SCALE_FMT"], p["W_BLOCK_N"], p["W_BLOCK_K"], p["W_TILE_N"]),
                         ("fp8_e4m3fnuz", "fp32", 128, 128, 16))
        self.assertEqual((p["ACT_Q"], p["ACT_GROUP"], p["ACT_SCALE_OP"], p["ACT_Q_OP"], p["ACT_EPS"]),
                         ("fp8_e4m3fnuz", 128, "mul_recip", "mul_recip", 1e-10))
        self.assertEqual((p["GATE_UP"], p["COMBINE_FMT"], p["GU_FMT"], p["GATE_ACT_FMT"]), ("concat", "bf16", "", ""))
        self.assertEqual(p["W13_STRIDES"], (512 * 7168, 1, 7168))
        self.assertEqual(p["W13_SCALE_STRIDES"], (4 * 56, 1, 56))
        p = P.derive(M.op_spec(BF), M.op_params(BF))["params"]
        self.assertEqual((p["W_FMT"], p["SCALE_FMT"], p["W_TILE_N"], p["GU_FMT"], p["GATE_ACT_FMT"], p["ACT_Q"]),
                         ("bf16", "", 0, "bf16", "bf16", ""))
        self.assertEqual((p["W13S_PATH"], p["W2S_PATH"], p["W13_PATH"], p["W2_PATH"]), ("", "", M.W13, M.W2))

    def test_mxfp4_shapes_keep_every_new_switch_off(self):
        for name in (DEV, OAI, CAT):
            p = P.derive(M.op_spec(name), M.op_params(name))["params"]
            self.assertEqual((p["W_BLOCK_N"], p["W_BLOCK_K"], p["W_TILE_N"], p["GU_FMT"], p["GATE_ACT_FMT"],
                              p["ACT_Q"], p["ACT_GROUP"], p["ACT_SCALE_OP"], p["ACT_Q_OP"], p["ACT_EPS"]),
                             (0, 0, 0, "", "", "", 0, "", "", 0.0))

    def test_required_follows_the_weight_format(self):
        self.assertEqual(P.required_for(M.op_params(DEV)), P.REQUIRED + P.REQUIRED_MX)
        self.assertEqual(set(P.required_for(M.op_params(FP8))),
                         set(P.REQUIRED + P.REQUIRED_FP8 + P.REQUIRED_ACT_Q))
        self.assertEqual(set(P.required_for(M.op_params(BF))), set(P.REQUIRED + P.REQUIRED_BF16))
        op = M.op_params(FP8)
        op["act_q"] = ""
        self.assertEqual(set(P.required_for(op)), set(P.REQUIRED + P.REQUIRED_FP8))

    def test_every_conditional_key_is_required(self):
        for name, keys in ((DEV, P.REQUIRED_MX), (FP8, P.REQUIRED_FP8 + P.REQUIRED_ACT_Q), (BF, P.REQUIRED_BF16)):
            for key in keys:
                with self.subTest(shape=name, missing=key):
                    op = M.op_params(name)
                    del op[key]
                    self._rejects(name, repr(key), op_params=op)

    def test_bf16_takes_no_scale_keys(self):
        op = M.op_params(BF)
        self.assertNotIn("w13_scale_strides", op)
        self.assertTrue(P.derive(M.op_spec(BF), op)["ok"])

    def test_fp8_must_be_the_archs(self):
        op = M.op_params(FP8)
        op["w_fmt"] = "fp8_e4m3"
        self._rejects(FP8, "is not gfx942's fp8", op_params=op)
        self._rejects(FP8, "is not gfx950's fp8", gfx="gfx950")

    def test_fp8_scales_are_fp32_blocks(self):
        op = M.op_params(FP8)
        op["scale_fmt"] = "e8m0"
        self._rejects(FP8, "scale_fmt 'e8m0' is not one of ('fp32',)", op_params=op)
        for bad, why in (({"n": 128}, "is not {n, k} of positive ints"), ({"n": 0, "k": 128}, "positive ints"),
                         ({"n": 128, "k": 48}, "w_block k 48 is not a multiple of 32")):
            with self.subTest(bad=bad):
                op = M.op_params(FP8)
                op["w_block"] = bad
                self._rejects(FP8, why, op_params=op)

    def test_tile_shuffle_values(self):
        for bad, why in (({"n": 16, "k": 64}, "tiles of k = 32"), ({"n": 12, "k": 32}, "power-of-two n"),
                         ({"n": 16}, "is not {} or {n, k} of ints")):
            with self.subTest(bad=bad):
                op = M.op_params(FP8)
                op["w_tile"] = bad
                self._rejects(FP8, why, op_params=op)

    def test_a_shuffled_weight_is_a_dense_storage(self):
        op = M.op_params(FP8)
        op["w2_strides"] = dict(op["w2_strides"], n=op["w2_strides"]["n"] + 64)
        self._rejects(FP8, "a tile-shuffled weight must be a dense [E, N, K] storage", op_params=op)

    def test_untiled_rows_are_16_byte_aligned(self):
        op = M.op_params(BF)
        op["w13_strides"] = dict(op["w13_strides"], n=2052)
        self._rejects(BF, "are not multiples of 16 bytes", op_params=op)
        op = M.op_params(BF)
        op["w2_strides"] = dict(op["w2_strides"], k=2)
        self._rejects(BF, "w2_strides k stride 2 is not 1", op_params=op)

    def test_activation_quant_values(self):
        for key, bad, why in (("act_q", "fp8_e4m3", "act_q 'fp8_e4m3' is not '' or gfx942's fp8"),
                              ("act_group", 96, "act_group 96 is not 64 x 1, 2, 4 or 8"),
                              ("act_group", 384, "act_group 384 is not 64 x 1, 2, 4 or 8"),
                              ("act_group", 512, "act_group 512 does not divide"),
                              ("act_scale_op", "round", "act_scale_op 'round' is not one of"),
                              ("act_q_op", "rcp", "act_q_op 'rcp' is not one of"),
                              ("act_eps", -1.0, "act_eps -1.0 is negative")):
            with self.subTest(key=key, bad=bad):
                op = M.op_params(FP8)
                op[key] = bad
                self._rejects(FP8, why, op_params=op)

    def test_act_q_off_needs_no_act_keys_and_slices_by_32(self):
        op = M.op_params(FP8)
        op["act_q"] = ""
        for k in P.REQUIRED_ACT_Q:
            del op[k]
        r = P.derive(M.op_spec(FP8), op)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["ACT_Q"], P.slice_of(r["params"])), ("", 32))
        self.assertEqual(r["estimate"]["tasks"], 1 * 8 * 256 // 32)

    def test_act_q_slices_by_the_group_and_holds_its_scales(self):
        p = P.derive(M.op_spec(FP8), M.op_params(FP8))["params"]
        self.assertEqual(P.slice_of(p), 128)
        self.assertEqual(P.tasks(p), 1 * 8 * 256 // 128)
        self.assertEqual(P.lds_bytes(p), 2 * 7168 + 4 * 128 + 16 + 4 * (7168 // 128) + 16)

    def test_the_rounded_silu_is_the_plain_silu_path_only(self):
        op = M.op_params(BF)
        op["act_limit"] = 7.0
        self._rejects(BF, "gate_act_fmt with a clamp limit", op_params=op)
        for key in ("gu_fmt", "gate_act_fmt"):
            with self.subTest(key=key):
                op = M.op_params(BF)
                op[key] = "fp16"
                self._rejects(BF, f"{key} 'fp16' is not one of", op_params=op)

    def test_bf16_weight_list(self):
        s = M.op_spec(BF)
        self.assertEqual(s["weights"], [M.W13, M.W2])
        s["weights"] = [M.W13, M.W13S, M.W2, M.W2S]
        self._rejects(BF, "this template takes w13, w2, in that order", spec=s)
        op = M.op_params(BF)
        op["bias_fmt"] = "fp32"
        self._rejects(BF, "w13, w2 and the w13 / w2 biases", op_params=op)

    def test_the_bench_covers_the_new_switches(self):
        ops = [s["op_params"] for s in M.SHAPES.values()]
        self.assertEqual({"mxfp4", "fp8_e4m3fnuz", "bf16"} - {o["w_fmt"] for o in ops}, set())
        self.assertEqual(set(P.COMBINE_FMTS) - {o["combine_fmt"] for o in ops}, set())
        self.assertTrue(any(o.get("act_q") for o in ops))
        self.assertTrue(any(o.get("gu_fmt") for o in ops) and any(o.get("gate_act_fmt") for o in ops))
        tiles = {bool(o.get("w_tile")) for o in ops if o["w_fmt"] != "mxfp4"}
        self.assertEqual(tiles, {True, False})

    def test_the_wide_tolerances_count_their_roundings(self):
        d = M.tol(FP8)["derivation"]
        self.assertTrue(any("quantised to fp8" in x for x in d))
        self.assertTrue(any("combine running sum" in x for x in d))
        self.assertFalse(any("gate / up GEMM outputs rounded" in x for x in d))
        d = M.tol(BF)["derivation"]
        self.assertTrue(any("gate / up GEMM outputs rounded to bf16" in x for x in d))
        self.assertTrue(any("silu(g) rounded to bf16" in x for x in d))
        self.assertFalse(any("quantised to fp8" in x for x in d))

    def test_the_backend_tables_resolve_to_the_bench_shapes(self):
        """The new backend tables give exactly the bench's op_params for the deployments they model."""
        bt = os.path.normpath(os.path.join(TDIR, "..", "..", "..", "skills", "layer-contract", "tools", "backend_table.py"))
        spec = importlib.util.spec_from_file_location("_moe_bt", bt)
        B = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(B)
        if not os.path.isfile(B.path("vllm", "aiter_fp8_block_moe")):
            self.skipTest("no aiter_fp8_block_moe table")
        st = lambda s: [s[c] for c in "enk"]  # noqa: E731  (torch order of [E, N, K])
        want = M.op_params(FP8)
        r = B.resolve(B.load("aiter_fp8_block_moe"), "moe_experts", {
            "gfx": "gfx942", "tp": 8, "use_aiter": True, "activation": "silu", "weight_block": [128, 128],
            "hidden_dtype": "bf16", "tokens": 1, "w13_stride": st(want["w13_strides"]),
            "w2_stride": st(want["w2_strides"]), "w13_scale_stride": st(want["w13_scale_strides"]),
            "w2_scale_stride": st(want["w2_scale_strides"]), "local_experts": 256, "inter_per_rank": 256})
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"], want)
        want = M.op_params(BF)
        r = B.resolve(B.load("unquantized_moe"), "moe_experts", {
            "gfx": "gfx942", "tp": 1, "use_aiter": False, "activation": "silu", "hidden_dtype": "bf16",
            "w13_stride": st(want["w13_strides"]), "w2_stride": st(want["w2_strides"]),
            "local_experts": 128, "inter_per_rank": 768})
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"], want)


class ToleranceTest(unittest.TestCase):
    def test_every_output_has_numerics(self):
        for name in M.shape_names():
            st = M.stage_spec(name)
            self.assertEqual(set(st["numerics"]), {o["name"] for o in st["outputs"]})
            for o in st["outputs"]:
                self.assertEqual(o["tol"], st["numerics"][o["name"]]["tol"])

    def test_bf16_stores_widen_the_tolerance(self):
        d_dev, d_cat = M.tol(DEV)["derivation"], M.tol(CAT)["derivation"]
        self.assertTrue(any("intermediate rounded to bf16" in x for x in d_dev))
        self.assertTrue(any("weighted expert row rounded to bf16" in x for x in d_dev))
        self.assertFalse(any("intermediate rounded" in x for x in d_cat))
        self.assertFalse(any("expert row rounded" in x for x in d_cat))
        self.assertGreater(M.tol(DEV)["tol"], M.tol(CAT)["tol"])

    def test_the_output_rounding_is_always_there(self):
        for name in M.shape_names():
            self.assertTrue(any("output rounded to bf16" in x for x in M.tol(name)["derivation"]))


PN = "bf16_prenorm_postnorm_e64_k8_h4096_i256_w2"
AD = "mxfp4_shared_addend_e64_k6_h2048_i256_w2"
PW = "bf16_postnorm_wlast_rsf_addend_e32_k4_h1536_i384_w3"


def _bt():
    path = os.path.normpath(os.path.join(TDIR, "..", "..", "..", "skills", "layer-contract", "tools", "backend_table.py"))
    spec = importlib.util.spec_from_file_location("_moe_bt13", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class V13Test(unittest.TestCase):
    """V13: pre-expert norm, post-expert finalize norm (gamma after the norm); V9: the runner's output scale
    and the shared-expert addend; the post_norm_moe and aiter_w4a16_moe table rules."""

    def _rejects(self, name, why, *, spec=None, op_params=None):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name))
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_the_norm_shape(self):
        p = P.derive(M.op_spec(PN), M.op_params(PN))["params"]
        self.assertEqual((p["PRE_NORM"], p["PRE_NORM_EPS"], p["PRE_NORM_GAIN"], p["PRE_NORM_W_FIRST"], p["PRE_NORM_W_FMT"]),
                         ("rms", 1e-5, 1.0, False, "bf16"))
        self.assertEqual((p["POST_NORM"], p["POST_NORM_EPS"], p["POST_NORM_GAIN"], p["POST_NORM_W_FIRST"],
                          p["POST_NORM_W_FMT"]), ("rms", 1e-5, 1.0, True, "bf16"))
        self.assertEqual((p["PRE_NORM_PATH"], p["POST_NORM_PATH"], p["GAMMA_AT"], p["COMBINE_FMT"]),
                         (M.PRE_W, M.POST_W, "post_norm", "fp32"))
        self.assertEqual((p["W_FMT"], p["GU_FMT"], p["GATE_ACT_FMT"], p["EXPERT_OUT_FMT"]), ("bf16", "bf16", "bf16", "bf16"))
        self.assertEqual((p["OUT_SCALE"], p["ADDEND"], p["ADD_PORT"]), (1.0, "", ""))

    def test_the_addend_shapes(self):
        p = P.derive(M.op_spec(AD), M.op_params(AD))["params"]
        self.assertEqual((p["ADDEND"], p["ADD_PORT"], p["ADD_HANDOFF"], p["OUT_SCALE"], p["W_FMT"]),
                         ("bf16", "shared", True, 1.0, "mxfp4"))
        p = P.derive(M.op_spec(PW), M.op_params(PW))["params"]
        self.assertEqual((p["ADDEND"], p["ADD_PORT"], p["ADD_HANDOFF"], p["OUT_SCALE"]), ("bf16", "shared", False, 2.5))
        self.assertEqual((p["POST_NORM_W_FIRST"], p["POST_NORM_W_FMT"], p["POST_NORM_GAIN"], p["EXPERT_OUT_FMT"],
                          p["PRE_NORM"]), (False, "fp32", 0.0, "", ""))

    def test_the_new_shapes_are_foreign_with_new_hidden_axes(self):
        for name in (PN, AD, PW):
            self.assertIn(name, M.shape_names(include_test_model=False))
        self.assertIn(5, M.contexts(PN))
        self.assertIn(5, M.contexts(PW))

    def test_old_shapes_keep_every_v13_switch_off(self):
        for name in (DEV, OAI, CAT, FP8, BF):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                self.assertEqual((p["PRE_NORM"], p["POST_NORM"], p["OUT_SCALE"], p["ADDEND"], p["ADD_PORT"],
                                  p["PRE_NORM_PATH"], p["POST_NORM_PATH"], p["GAMMA_AT"]),
                                 ("", "", 1.0, "", "", "", "", "gemm2_out"))
        self.assertEqual(P.OFF_VALUES["OUT_SCALE"], [1.0])

    def test_a_norm_makes_its_keys_required(self):
        want = {f"pre_norm_{k}" for k in P.NORM_KEYS} | {f"post_norm_{k}" for k in P.NORM_KEYS}
        self.assertTrue(want <= set(P.required_for(M.op_params(PN))))
        self.assertFalse(want & set(P.required_for(M.op_params(BF))))
        for key in sorted(want):
            with self.subTest(key=key):
                op = M.op_params(PN)
                del op[key]
                self._rejects(PN, key, op_params=op)

    def test_norm_and_gamma_rules(self):
        op = M.op_params(PN)
        op["gamma_at"] = "gemm2_out"
        self._rejects(PN, "the routing weight multiplies the normalised row", op_params=op)
        op = M.op_params(BF)
        op["gamma_at"] = "post_norm"
        self._rejects(BF, "gamma_at 'post_norm' without a post_norm", op_params=op)
        op = M.op_params(PN)
        op["combine_fmt"] = "bf16"
        self._rejects(PN, "summed in fp32", op_params=op)
        for key, val, why in (("pre_norm", "layer", "is not one of"), ("post_norm_w_fmt", "", "a norm without a weight"),
                              ("pre_norm_eps", -1.0, "is negative"), ("post_norm_eps", "x", "are not numbers")):
            with self.subTest(key=key):
                op = M.op_params(PN)
                op[key] = val
                self._rejects(PN, why, op_params=op)

    def test_out_scale_values(self):
        for v, why in ((0.0, "positive finite"), (-2.0, "positive finite"), ("x", "not a number")):
            with self.subTest(v=v):
                op = M.op_params(PW)
                op["out_scale"] = v
                self._rejects(PW, why, op_params=op)

    def test_addend_ports(self):
        s = M.op_spec(PW)
        s["inputs"] = [q for q in s["inputs"] if q["name"] != "shared"]
        self._rejects(PW, "the [rows, hidden] bf16 addend", spec=s)
        s = M.op_spec(PW)
        _port(s, "shared")["shape"] = "[3, 512]"
        r = P.derive(s, M.op_params(PW))
        self.assertFalse(r["ok"])
        op = M.op_params(BF)
        op["addend"] = "fp32"
        s = M.op_spec(PW)
        r = P.derive(s, dict(M.op_params(PW), addend="fp32"))
        self.assertTrue(any("addend 'fp32' is not one of" in x for x in r["reasons"]), r["reasons"])

    def test_the_marked_addend_wins_over_the_order(self):
        s = M.op_spec(PW)
        sh = _port(s, "shared")
        s["inputs"] = [sh] + [q for q in s["inputs"] if q is not sh]
        p = P.derive(s, M.op_params(PW))["params"]
        self.assertEqual((p["X_PORT"], p["ADD_PORT"]), ("x", "shared"))
        del sh["role"]
        p = P.derive(s, M.op_params(PW))["params"]
        self.assertEqual((p["X_PORT"], p["ADD_PORT"]), ("shared", "x"), "unmarked: the second row input is the addend")

    def test_norm_weights_follow_the_expert_weights(self):
        s = M.op_spec(PN)
        s["weights"] = s["weights"][:-1]
        self._rejects(PN, "the post-expert norm weight", spec=s)
        p = P.derive(M.op_spec(PW), M.op_params(PW))["params"]
        self.assertEqual((p["PRE_NORM_PATH"], p["POST_NORM_PATH"]), ("", M.POST_W))

    def test_the_addend_is_a_16_column_input(self):
        p = P.derive(M.op_spec(AD), M.op_params(AD))["params"]
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["inputs"]["shared"], {"unit": {"dim": 1, "size": 16}, "tiles": 2048 // 16, "kind": "handoff"})
        p = P.derive(M.op_spec(PN), M.op_params(PN))["params"]
        self.assertNotIn("shared", P.skeleton_ports(p)["inputs"])

    def test_fill_keeps_the_addend_code_only_with_an_addend(self):
        src = P.template_source()
        p = P.derive(M.op_spec(PN), M.op_params(PN))["params"]
        out = P.fill(src, p)
        ast.parse(out)
        self.assertNotIn("port_add", out)
        self.assertNotIn(P.ADDEND_ONLY, out)
        p = P.derive(M.op_spec(AD), M.op_params(AD))["params"]
        out = P.fill(src, p)
        ast.parse(out)
        self.assertNotIn("port_add", out)
        self.assertIn('io.wait_all("shared", THREADS)', out)

    def test_lds_holds_the_norm_partials(self):
        p = P.derive(M.op_spec(PN), M.op_params(PN))["params"]
        q = dict(p, PRE_NORM="", POST_NORM="")
        self.assertEqual(P.lds_bytes(p) - P.lds_bytes(q), P.RED_BYTES)

    def test_the_tolerances_count_the_new_roundings(self):
        d = M.tol(PN)["derivation"]
        self.assertTrue(any("pre-expert norm output" in x for x in d))
        self.assertTrue(any("post-expert norm" in x for x in d))
        d = M.tol(PW)["derivation"]
        self.assertTrue(any("scaled output" in x for x in d))
        self.assertTrue(any("output + addend" in x for x in d))
        self.assertFalse(any("pre-expert" in x for x in d))
        d = M.tol(BF)["derivation"]
        self.assertFalse(any("addend" in x or "norm" in x for x in d))

    def test_the_post_norm_table_resolves_to_the_norm_shape(self):
        B = _bt()
        if not os.path.isfile(B.path("vllm", "post_norm_moe")):
            self.skipTest("no post_norm_moe table")
        want = M.op_params(PN)
        st = lambda s: [s[c] for c in "enk"]  # noqa: E731
        dep = {"gfx": "gfx942", "tp": 1, "experts_weight_fmt": "bf16", "post_norm_eps": 1e-5, "post_norm_gain": 1.0,
               "post_norm_weight_first": True, "post_norm_w_dtype": "bf16", "pre_norm_in_stage": True,
               "pre_norm_eps": 1e-5, "pre_norm_gain": 1.0, "pre_norm_weight_first": False, "pre_norm_w_dtype": "bf16",
               "w13_stride": st(want["w13_strides"]), "w2_stride": st(want["w2_strides"]), "local_experts": 64,
               "inter_per_rank": 256}
        r = B.resolve(B.load("post_norm_moe"), "moe_experts", dep)
        self.assertTrue(r["ok"], r)
        got = dict(r["op_params"])
        self.assertEqual((got.pop("out_scale"), got.pop("addend")), (1.0, ""))
        self.assertEqual(got, want)
        self.assertTrue(P.derive(M.op_spec(PN), r["op_params"])["ok"])
        r = B.resolve(B.load("post_norm_moe"), "moe_experts", dict(dep, pre_norm_in_stage=False))
        self.assertEqual((r["op_params"]["pre_norm"], r["op_params"]["pre_norm_eps"]), ("", 0.0))
        for kw in ({"tp": 4}, {"experts_weight_fmt": "mxfp4_w4a4"}, {"experts_weight_fmt": "fp8_w8a8"},
                   {"expert_parallel": True}, {"pre_norm_eps": None}):
            with self.subTest(kw=kw):
                self.assertFalse(B.resolve(B.load("post_norm_moe"), "moe_experts", dict(dep, **kw))["ok"])

    def test_the_w4a16_table_maps_the_runner_tail(self):
        B = _bt()
        st = lambda s: [s[c] for c in "ekn"]  # noqa: E731
        want = M.op_params(DEV)
        dep = {"gfx": "gfx942", "tp": 1, "activation": "silu", "local_experts": 256, "inter_per_rank": 512,
               "w13_stride": st(want["w13_strides"]), "w13_scale_stride": st(want["w13_scale_strides"]),
               "w2_stride": st(want["w2_strides"]), "w2_scale_stride": st(want["w2_scale_strides"])}
        t = B.load("aiter_w4a16_moe")
        r = B.resolve(t, "moe_experts", dep)
        self.assertEqual((r["op_params"]["out_scale"], r["op_params"]["addend"]), (1.0, ""))
        r = B.resolve(t, "moe_experts", dict(dep, shared_in_stage=True, routed_scaling_factor=2.5,
                                             apply_routed_scale_to_output=True))
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["op_params"]["out_scale"], r["op_params"]["addend"]), (2.5, "bf16"))
        r = B.resolve(t, "moe_experts", dict(dep, shared_in_stage=True, routed_scaling_factor=2.5))
        self.assertEqual(r["op_params"]["out_scale"], 1.0, "the router applies the scale")
        self.assertFalse(B.resolve(t, "moe_experts", dict(dep, shared_in_stage=True, tp=2))["ok"])


SI = "bf16_situ_latent_e64_k16_h2048_i256_w2"


class V14Test(unittest.TestCase):
    """V14: the SiTU activation (vLLM MoEActivation.SITU) and (V9) the unquantized / fp8 tables' runner tail."""

    def _rejects(self, name, why, *, spec=None, op_params=None):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name))
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_the_situ_shape(self):
        r = P.derive(M.op_spec(SI), M.op_params(SI))
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        self.assertEqual((p["ACT"], p["ACT_BETA"], p["ACT_LBETA"], p["GU_FMT"], p["GATE_ACT_FMT"], p["INTER_FMT"]),
                         ("situ", 4.0, 25.0, "bf16", "", "bf16"))
        self.assertEqual((p["TOPK"], p["HIDDEN"], p["INTER"], p["N_EXPERTS"]), (16, 2048, 256, 64))
        self.assertFalse(M.SHAPES[SI]["from_test_model"])
        self.assertLessEqual(p["TOPK"], P.MAX_TOPK)
        self.assertEqual(r["estimate"]["tasks"], 2 * 16 * 256 // 32)

    def test_situ_without_a_linear_beta(self):
        op = M.op_params(SI)
        op["act_linear_beta"] = None
        r = P.derive(M.op_spec(SI), op)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual(r["params"]["ACT_LBETA"], 0.0)

    def test_the_situ_constants_are_required(self):
        self.assertEqual(P.CONDITIONAL_REQUIRED["act"], {"situ": ["act_beta", "act_linear_beta"]})
        for key in ("act_beta", "act_linear_beta"):
            with self.subTest(missing=key):
                op = M.op_params(SI)
                del op[key]
                self._rejects(SI, repr(key), op_params=op)
        self.assertIn("act_beta", P.required_for(M.op_params(SI)))
        self.assertNotIn("act_beta", P.required_for(M.op_params(BF)))

    def test_bad_situ_constants(self):
        for key, val, why in (("act_beta", 0.0, "act_beta 0.0"), ("act_beta", None, "act_beta None"),
                              ("act_beta", "4", "act_beta '4'"), ("act_linear_beta", 0.0, "act_linear_beta 0.0"),
                              ("act_linear_beta", -25.0, "act_linear_beta -25.0")):
            with self.subTest(key=key, val=val):
                op = M.op_params(SI)
                op[key] = val
                self._rejects(SI, why, op_params=op)

    def test_situ_has_no_alpha_clamp_or_residual(self):
        for key, val in (("act_alpha", 1.702), ("act_limit", 7.0), ("act_residual", True)):
            with self.subTest(key=key):
                op = M.op_params(SI)
                op[key] = val
                self._rejects(SI, "SiTU has none of them", op_params=op)

    def test_old_shapes_keep_situ_off(self):
        for name in M.shape_names():
            if name == SI:
                continue
            p = P.derive(M.op_spec(name), M.op_params(name))["params"]
            self.assertEqual((p["ACT_BETA"], p["ACT_LBETA"]), (0.0, 0.0), name)
            self.assertNotEqual(p["ACT"], "situ")

    def test_render_round_trips_and_the_fill_parses(self):
        p = P.derive(M.op_spec(SI), M.op_params(SI))["params"]
        ns = {}
        exec(P.render(p), ns)
        self.assertEqual({k: ns[k] for k in P.ORDER}, p)
        ast.parse(P.fill(P.template_source(), p, device_fn="stage_experts"))

    def test_the_situ_tolerance_term(self):
        saved = copy.deepcopy(M.SHAPES[SI]["op_params"])
        try:
            a = M.tol(SI)["tol"]
            M.SHAPES[SI]["op_params"]["act"] = "silu"
            self.assertGreater(a, M.tol(SI)["tol"], "situ's activation term is larger (two tanh)")
        finally:
            M.SHAPES[SI]["op_params"] = saved

    def _situ_dep(self, **kw):
        want = M.op_params(SI)
        st = lambda s: [s[c] for c in "enk"]  # noqa: E731
        d = {"gfx": "gfx942", "tp": 8, "use_aiter": False, "activation": "situ", "hidden_dtype": "bf16",
             "w13_stride": st(want["w13_strides"]), "w2_stride": st(want["w2_strides"]),
             "local_experts": 64, "inter_per_rank": 256, "situ_beta": 4.0, "situ_linear_beta": 25.0}
        d.update(kw)
        return want, d

    def test_unquantized_triton_situ_resolves_to_the_bench_shape(self):
        B = _bt()
        want, dep = self._situ_dep()
        r = B.resolve(B.load("unquantized_moe"), "moe_experts", dep)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"], want)
        got = P.derive(M.op_spec(SI), r["op_params"])
        self.assertTrue(got["ok"], got["reasons"])

    def test_situ_out_of_scope_cases(self):
        B = _bt()
        t = B.load("unquantized_moe")
        _, dep = self._situ_dep()
        for kw in ({"use_aiter": True}, {"situ_beta": "not_recorded"}, {"situ_linear_beta": "not_recorded"},
                   {"situ_beta": None}):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                d = dict(dep, **kw)
                if kw.get("situ_beta", 0) == "not_recorded":
                    del d["situ_beta"]
                if kw.get("situ_linear_beta", 0) == "not_recorded":
                    del d["situ_linear_beta"]
                self.assertFalse(B.resolve(t, "moe_experts", d)["ok"])
        r = B.resolve(t, "moe_experts", dict(dep, situ_linear_beta=None))
        self.assertTrue(r["ok"], r)
        self.assertIsNone(r["op_params"]["act_linear_beta"])
        for table in ("aiter_fp8_block_moe", "aiter_w4a16_moe", "post_norm_moe"):
            o = B.load(table)["ops"]["moe_experts"]
            self.assertTrue(any("situ" in c["when"] or "activation not in" in c["when"] or "activation !=" in c["when"]
                                for c in o["out_of_scope"]), table)
            env = {"activation": "situ"}
            self.assertTrue(any(B.evaluate(c["when"], env) for c in o["out_of_scope"]
                                if B.names(c["when"]) <= {"activation"}), table)

    def test_v9_runner_tail_rules_in_the_unquantized_and_fp8_tables(self):
        B = _bt()
        st = lambda s: [s[c] for c in "enk"]  # noqa: E731
        want = M.op_params(BF)
        dep = {"gfx": "gfx942", "tp": 1, "use_aiter": False, "activation": "silu", "hidden_dtype": "bf16",
               "w13_stride": st(want["w13_strides"]), "w2_stride": st(want["w2_strides"]),
               "local_experts": 128, "inter_per_rank": 768}
        f8 = M.op_params(FP8)
        dep8 = {"gfx": "gfx942", "tp": 1, "use_aiter": True, "activation": "silu", "weight_block": [128, 128],
                "hidden_dtype": "bf16", "tokens": 1, "w13_stride": st(f8["w13_strides"]),
                "w2_stride": st(f8["w2_strides"]), "w13_scale_stride": st(f8["w13_scale_strides"]),
                "w2_scale_stride": st(f8["w2_scale_strides"]), "local_experts": 256, "inter_per_rank": 256}
        for table, d in (("unquantized_moe", dep), ("aiter_fp8_block_moe", dep8)):
            with self.subTest(table=table):
                t = B.load(table)
                inputs = t["ops"]["moe_experts"]["inputs"]
                self.assertEqual({k: inputs[k]["default"] for k in ("shared_in_stage", "routed_scaling_factor",
                                                                     "apply_routed_scale_to_output")},
                                 {"shared_in_stage": "False", "routed_scaling_factor": "None",
                                  "apply_routed_scale_to_output": "False"})
                r = B.resolve(t, "moe_experts", d)
                self.assertEqual((r["op_params"]["out_scale"], r["op_params"]["addend"]), (1.0, ""))
                r = B.resolve(t, "moe_experts", dict(d, shared_in_stage=True, routed_scaling_factor=2.5,
                                                     apply_routed_scale_to_output=True))
                self.assertTrue(r["ok"], r)
                self.assertEqual((r["op_params"]["out_scale"], r["op_params"]["addend"]), (2.5, "bf16"))
                r = B.resolve(t, "moe_experts", dict(d, routed_scaling_factor=2.5))
                self.assertTrue(r["ok"], r)
                self.assertEqual(r["op_params"]["out_scale"], 1.0, "the router applies the scale")
                self.assertFalse(B.resolve(t, "moe_experts", dict(d, shared_in_stage=True, tp=2))["ok"])
                self.assertFalse(B.resolve(t, "moe_experts", dict(d, routed_scaling_factor=2.5,
                                                                  apply_routed_scale_to_output=None))["ok"])


if __name__ == "__main__":
    unittest.main()


class AllReduceTest(unittest.TestCase):
    """A tp > 1 stage (every rank holds INTER / tp of each expert, then the TP all-reduce: the development
    model's experts_ar at tp 4): the device function writes this rank's partial (partial_only in the slot),
    the standalone launcher sums the ranks as the deployed all-reduce rounds (task book T2)."""

    def _tp(self, name, tp=4, rnd="trunc"):
        s = M.op_spec(name)
        s["tp"] = tp
        if rnd is not None:
            s["allreduce"] = {"round": rnd}
        return s

    def test_a_tp_stage_all_reduces_with_its_rounding(self):
        r = P.derive(self._tp(DEV), M.op_params(DEV))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["AR"], r["params"]["AR_ROUND"]), (True, "trunc"))
        r = P.derive(M.op_spec(DEV), M.op_params(DEV))
        self.assertEqual((r["params"]["AR"], r["params"]["AR_ROUND"]), (False, ""))
        self.assertIn(False, P.OFF_VALUES["AR"])
        self.assertIn("", P.OFF_VALUES["AR_ROUND"])

    def test_refusals(self):
        for rnd in (None, "rtz"):
            with self.subTest(round=rnd):
                r = P.derive(self._tp(DEV, rnd=rnd), M.op_params(DEV))
                self.assertFalse(r["ok"])
                self.assertIn("allreduce.round", " ".join(r["reasons"]))
        # an op the model applies to the summed output cannot be applied to one rank's partial
        # (OT-A3: an addend that is the rank's partial -- addend_at "partial" -- is not such an op; without
        # addend_at the addend is refused for the missing fact, A3Test)
        for name in M.shape_names():
            p = P.derive(M.op_spec(name), M.op_params(name))["params"]
            if p.get("POST_NORM") or p.get("OUT_SCALE", 1.0) != 1.0:
                with self.subTest(shape=name):
                    r = P.derive(self._tp(name), M.op_params(name))
                    self.assertFalse(r["ok"])
                    self.assertIn("summed output", " ".join(r["reasons"]))
            elif p.get("ADDEND"):
                with self.subTest(shape=name):
                    r = P.derive(self._tp(name), M.op_params(name))
                    if M.op_params(name).get("addend_at") == "partial":
                        self.assertTrue(r["ok"], r["reasons"])
                    else:
                        self.assertFalse(r["ok"])
                        self.assertIn("addend_at", " ".join(r["reasons"]))

    def test_the_kernel_and_the_launcher_carry_it(self):
        src = P.template_source()
        self.assertIn("width=WIDTH, partial_only=False):", src)
        self.assertIn("if OUT_HANDOFF or partial_only:", src)
        self.assertIn("if OUT_HANDOFF and not partial_only:", src)
        mk = open(os.path.join(TDIR, "mk_stage.py")).read()
        self.assertIn("dst = torch.empty_like(out) if AR else out", mk)
        self.assertIn("rounding=AR_ROUND", mk)


class WeightPathTest(unittest.TestCase):
    """layer_capture's deep weight paths (``module.path|attr.chain``, how a Contract names an mxfp4 expert's
    storage) resolve in mk_stage._get (task book T2: the run2 stage failed on them)."""

    def test_deep_paths_resolve(self):
        tree = ast.parse(open(os.path.join(TDIR, "mk_stage.py")).read())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_get")
        ns = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "mk_stage._get", "exec"), ns)

        class O:
            pass
        layer = O()
        layer.mlp = O()
        layer.mlp.experts = O()
        layer.mlp.experts.routed_experts = O()
        layer.mlp.experts.routed_experts.w13_weight = O()
        layer.mlp.experts.routed_experts.w13_weight.storage = O()
        layer.mlp.experts.routed_experts.w13_weight.storage.data = "tensor"
        self.assertEqual(ns["_get"](layer, "mlp.experts.routed_experts|w13_weight.storage.data", "w13"), "tensor")
        self.assertEqual(ns["_get"](layer, "mlp.experts.routed_experts.w13_weight.storage.data", "w13"), "tensor")
        with self.assertRaises(RuntimeError):
            ns["_get"](layer, "mlp.experts.routed_experts|w2_weight.storage.data", "w2")


SG = "fp8blk_tiled_actq_e256_k8_h4096_i512_sglang"


class SGLangShapeTest(unittest.TestCase):
    """D4 (SGLang port): the development model's experts as SGLang's aiter CK 2-stage fp8 path holds them
    (knowledge/backends/sglang/sgl_aiter_fp8_moe.json) -- the existing fp8 block / tile-shuffle family, no
    new parameter."""

    def test_the_mimo_sglang_geometry_derives(self):
        r = P.derive(M.op_spec(SG), M.op_params(SG), gfx="gfx942")
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        self.assertEqual((p["HIDDEN"], p["INTER"], p["TOPK"], p["N_EXPERTS"], p["WIDTH"]), (4096, 512, 8, 256, 1))
        # w13 [256, 1024, 4096], s13 [256, 8, 32], w2 [256, 4096, 512], s2 [256, 32, 4] (SGLang's tensors)
        self.assertEqual(p["W13_STRIDES"], (1024 * 4096, 1, 4096))
        self.assertEqual(p["W13_SCALE_STRIDES"], (8 * 32, 1, 32))
        self.assertEqual(p["W2_STRIDES"], (4096 * 512, 1, 512))
        self.assertEqual(p["W2_SCALE_STRIDES"], (32 * 4, 1, 4))
        self.assertEqual((p["W_FMT"], p["W_TILE_N"], p["ACT_Q"], p["ACT_GROUP"], p["GATE_UP"], p["COMBINE_FMT"],
                          p["EXPERT_OUT_FMT"], p["GU_FMT"], p["GATE_ACT_FMT"], p["AR"]),
                         ("fp8_e4m3fnuz", 16, "fp8_e4m3fnuz", 128, "concat", "bf16", "bf16", "", "", False))
        self.assertEqual(r["estimate"]["tasks"], 8 * 512 // 128)

    def test_no_new_switch_beyond_the_vllm_fp8_table_shape(self):
        geom = ("inter",) + P.STRIDE_KEYS
        a = {k: v for k, v in M.op_params(SG).items() if k not in geom}
        b = {k: v for k, v in M.op_params(FP8).items() if k not in geom}
        self.assertEqual(a, b)
        self.assertTrue(M.SHAPES[SG]["from_test_model"])

    def test_tiled16_is_aiter_shuffle_weight_16x16(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        # aiter/ops/shuffle.py shuffle_weight(x, layout=(16, 16)) for 1-byte elements, transcribed:
        # view(-1, N/16, 16, K/32, 2, 16).permute(0, 1, 3, 4, 2, 5)
        name = "_sg_small"
        M.SHAPES[name] = dict(M.SHAPES[SG], hidden=64, inter=32,
                              op_params=dict(M.SHAPES[SG]["op_params"], n_experts=2))
        try:
            for t, (n, k) in (("w13", (64, 64)), ("w2", (64, 32))):
                logical = torch.randint(0, 256, (2, n, k), dtype=torch.uint8)
                shuf = logical.view(-1, n // 16, 16, k // 32, 2, 16).permute(0, 1, 3, 4, 2, 5).contiguous()
                got = M._logical(name, shuf.reshape(-1), t, torch.arange(2))
                self.assertTrue(torch.equal(got, logical), t)
        finally:
            del M.SHAPES[name]

    def test_the_sglang_table_resolves_to_the_bench_shape(self):
        bt = os.path.normpath(os.path.join(TDIR, "..", "..", "..", "skills", "layer-contract", "tools", "backend_table.py"))
        spec = importlib.util.spec_from_file_location("_moe_bt_d4", bt)
        B = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(B)
        if not os.path.isfile(B.path("sglang", "sgl_aiter_fp8_moe")):
            self.skipTest("no sglang/sgl_aiter_fp8_moe table")
        # MiMo-V2.6-Flash at TP 4: SGLang's tensors after process_weights_after_loading (torch strides)
        r = B.resolve(B.load("sgl_aiter_fp8_moe", "sglang"), "moe_experts", dict(
            gfx="gfx942", tp=4, use_aiter=True, moe_runner_backend="aiter", fp4_experts=True, fp4_dequant=True,
            weight_block=[128, 128], activation="silu", hidden_dtype="bf16", tokens=1,
            w13_stride=[1024 * 4096, 4096, 1], w2_stride=[4096 * 512, 512, 1], w13_scale_stride=[8 * 32, 32, 1],
            w2_scale_stride=[32 * 4, 4, 1], local_experts=256, inter_per_rank=512))
        self.assertEqual((r["missing"], r["out_of_scope"]), ([], []))
        self.assertEqual(r["op_params"], M.op_params(SG))
A3_DS = "mxfp4_concat_clamp10_addend_ar_tp4_trunc_e256_k6_h4096_i512"
A3_F1 = "mxfp4_ilv_gu_siluround_ar_tp2_rne_nouter_e64_k4_h2048_i256_w2"
A3_F2 = "mxfp4_concat_clamp7_addend_ar_tp2_trunc_padded_e32_k4_h1536_i384_w3"


class A3Test(unittest.TestCase):
    """OT-A3: an unfused mxfp4 backend (the first GEMM's output stored bf16, optionally silu(g) too) and a
    shared-expert addend that is this rank's partial, added before the TP all-reduce (addend_at "partial");
    the multi-rank bench shapes."""

    def test_the_tp_shapes_derive(self):
        want = {A3_DS: (4, "trunc", "bf16", "", "bf16", "concat", 10.0),
                A3_F1: (2, "rne", "bf16", "bf16", "", "interleaved", None),
                A3_F2: (2, "trunc", "bf16", "", "bf16", "concat", 7.0)}
        for name, (n, rnd, gu, ga, add, gate_up, lim) in want.items():
            with self.subTest(shape=name):
                s = M.op_spec(name)
                self.assertEqual((s["tp"], s["allreduce"]), (n, {"round": rnd}))
                r = P.derive(s, M.op_params(name))
                self.assertTrue(r["ok"], r["reasons"])
                p = r["params"]
                self.assertEqual((p["W_FMT"], p["AR"], p["AR_ROUND"], p["GU_FMT"], p["GATE_ACT_FMT"], p["ADDEND"],
                                  p["GATE_UP"], p["ACT_LIMIT"]), ("mxfp4", True, rnd, gu, ga, add, gate_up, lim))
                self.assertEqual(set(p), set(P.ORDER), "no new parameter")

    def test_the_foreign_shapes_cover_the_new_branches(self):
        foreign = [n for n in M.shape_names(include_test_model=False)]
        par = {n: P.derive(M.op_spec(n), M.op_params(n))["params"] for n in foreign}
        self.assertTrue([n for n, p in par.items() if p["W_FMT"] == "mxfp4" and p["GU_FMT"] == "bf16"])
        self.assertTrue([n for n, p in par.items() if p["W_FMT"] == "mxfp4" and p["GATE_ACT_FMT"] == "bf16"])
        self.assertTrue([n for n, p in par.items() if p["AR"] and p["ADDEND"]])
        self.assertTrue([n for n, p in par.items() if p["AR"] and not p["ADDEND"]])
        self.assertEqual({par[n]["AR_ROUND"] for n in (A3_F1, A3_F2)}, {"rne", "trunc"})
        self.assertFalse(M.SHAPES[A3_F1]["from_test_model"] or M.SHAPES[A3_F2]["from_test_model"])
        self.assertTrue(M.SHAPES[A3_DS]["from_test_model"])

    def test_a_tp_addend_needs_addend_at(self):
        op = M.op_params(A3_DS)
        del op["addend_at"]
        r = P.derive(M.op_spec(A3_DS), op)
        self.assertFalse(r["ok"])
        self.assertIn("missing 'addend_at'", " ".join(r["reasons"]))
        for bad in ("reduced", "", None, "after"):
            with self.subTest(addend_at=bad):
                r = P.derive(M.op_spec(A3_DS), dict(op, addend_at=bad))
                self.assertFalse(r["ok"])
                self.assertIn("addend_at", " ".join(r["reasons"]))
        r = P.derive(M.op_spec(A3_DS), dict(op, addend_at="partial"))
        self.assertTrue(r["ok"], r["reasons"])

    def test_addend_at_is_ignored_at_tp_1(self):
        # tp 1: no partial / reduced distinction; the V9 shape states no addend_at and stays as it was
        r = P.derive(M.op_spec(AD), M.op_params(AD))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertNotIn("addend_at", M.op_params(AD))
        r2 = P.derive(M.op_spec(AD), dict(M.op_params(AD), addend_at="partial"))
        self.assertEqual(r["params"], r2["params"])

    def test_mxfp4_roundings_are_required_and_checked(self):
        # backend facts with no default (fix round): a missing one is a refusal naming it, for every mxfp4 shape
        self.assertTrue(set(P.MX_ROUNDINGS) <= set(P.REQUIRED_MX))
        self.assertFalse(set(P.MX_ROUNDINGS) & set(P.OPTIONAL))
        self.assertEqual(P.CONDITIONAL_REQUIRED["w_fmt"]["mxfp4"], list(P.REQUIRED_MX))
        for name in M.shape_names():
            if not M._mx(name):
                continue
            for key in P.MX_ROUNDINGS:
                with self.subTest(shape=name, missing=key):
                    op = M.op_params(name)
                    self.assertIn(key, op, "every mxfp4 bench shape states it")
                    del op[key]
                    self.assertIn(key, P.required_for(op))
                    r = P.derive(M.op_spec(name), op)
                    self.assertFalse(r["ok"])
                    self.assertIn("missing", " ".join(r["reasons"]))
                    self.assertIn(repr(key), " ".join(r["reasons"]))
        # stated '' (the fused kernel): fp32, as the pre-OT-A3 render
        p = P.derive(M.op_spec(DEV), M.op_params(DEV))["params"]
        self.assertEqual((p["GU_FMT"], p["GATE_ACT_FMT"]), ("", ""))
        p = P.derive(M.op_spec(DEV), dict(M.op_params(DEV), gu_fmt="bf16", gate_act_fmt="bf16"))["params"]
        self.assertEqual((p["GU_FMT"], p["GATE_ACT_FMT"]), ("bf16", "bf16"))
        for key in P.MX_ROUNDINGS:
            with self.subTest(key=key):
                r = P.derive(M.op_spec(DEV), dict(M.op_params(DEV), **{key: "fp16"}))
                self.assertFalse(r["ok"])
                self.assertIn(key, " ".join(r["reasons"]))
        # a rounded silu(g) is read only for the plain silu: refused with the clamp
        r = P.derive(M.op_spec(A3_DS), dict(M.op_params(A3_DS), gate_act_fmt="bf16"))
        self.assertFalse(r["ok"])
        self.assertIn("gate_act_fmt", " ".join(r["reasons"]))

    def test_the_bench_stage_is_multi_rank(self):
        for name in (A3_DS, A3_F1, A3_F2):
            with self.subTest(shape=name):
                st = M.stage_spec(name)
                self.assertEqual(st["tp"], M.tp(name))
                self.assertEqual(st["allreduce"], {"round": M.ar_round(name), "partial_fmt": "bf16",
                                                   "ref_partial_fmt": ""})
                self.assertEqual(st["outputs"][0]["rank"], "all (reduced)")
                der = " ".join(M.tol(name)["derivation"])
                self.assertIn("all-reduce sum", der)
                self.assertIn(f"all-reduce output ({M.ar_round(name)})", der)
        for name in M.shape_names():
            if name not in (A3_DS, A3_F1, A3_F2):
                with self.subTest(shape=name):
                    self.assertEqual(M.tp(name), 1)
                    self.assertNotIn("allreduce", M.stage_spec(name))
                    self.assertNotIn("tp", M.op_spec(name))

    def test_the_bench_takes_a_rank(self):
        import inspect
        for fn in (M.Layer, M.make_inputs):
            self.assertIn("rank", inspect.signature(fn).parameters)
        self.assertEqual(M._seed(100, 0), 100)
        self.assertNotEqual(M._seed(100, 1), 100)

    def test_the_render_round_trips_and_the_fill_parses(self):
        for name in (A3_DS, A3_F1, A3_F2):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                src = P.fill(P.template_source(), p, device_fn="stage_experts_ar")
                ast.parse(src)
                tree = ast.parse(P.render(p))
                got = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body}
                self.assertEqual(got, {k: p[k] for k in P.ORDER})
                self.assertEqual("# addend-only" in src, bool(p["ADDEND"]))

    def test_the_triton_unfused_table_resolves_to_the_dev_shape(self):
        """Active once the integrator merged the moe_experts op into triton_unfused_mxfp4_moe.json
        ($SCR/A3/table_op_moe_experts.json)."""
        B = _bt()
        t = B.load("triton_unfused_mxfp4_moe")
        if "moe_experts" not in t.get("ops", {}):
            self.skipTest("triton_unfused_mxfp4_moe has no moe_experts op yet (OT-A3 shared request)")
        op = M.op_params(A3_DS)
        st = lambda k: [op[k][c] for c in "ekn"]  # noqa: E731
        dep = {"gfx": "gfx942", "tp": 4, "activation": "silu", "gemm1_clamp_limit": 10.0, "has_bias": False,
               "expert_parallel": False, "hidden_dtype": "bf16", "apply_router_weight_on_input": False,
               "triton_kernels_version": "3.8", "prepare_finalize": "MoEPrepareAndFinalizeNoDPEPModular",
               "shared_in_stage": True,
               "w13_stride": st("w13_strides"), "w13_scale_stride": st("w13_scale_strides"),
               "w2_stride": st("w2_strides"), "w2_scale_stride": st("w2_scale_strides"),
               "local_experts": 256, "inter_per_rank": 512, "routed_scaling_factor": 1.5,
               "apply_routed_scale_to_output": False}
        r = B.resolve(t, "moe_experts", dep)
        self.assertTrue(r["ok"] and not r["missing"], r)
        self.assertEqual({k: r["op_params"].get(k) for k in op}, op)
        self.assertTrue(P.derive(M.op_spec(A3_DS), r["op_params"])["ok"])


W4A = "mxfp4_w4a4_cktile_swz_postnorm_e64_k8_h2048_i256_w2"
W4B = "mxfp4_w4a4_floor_shared2_padded_e66_k4_h1536_i384_w3"
FSE = "bf16_cktile_fse_shared2_e34_k6_h2048_i704_w2"


class B1B4Test(unittest.TestCase):
    """OT-B1 (W4A4: mxfp4 weights with mxfp4 activations, the aiter CK tile shuffle and e8m0 scale tile) and OT-B4
    (shared experts appended to the expert tensors as fused always-on picks)."""

    def _derive(self, name, op=None, spec=None, gfx="gfx942"):
        return P.derive(spec or M.op_spec(name), op if op is not None else M.op_params(name), gfx=gfx)

    def _rejects(self, name, why, op, spec=None):
        r = self._derive(name, op, spec)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_the_w4a4_shapes_derive(self):
        for gfx in ("gfx942", "gfx950"):
            r = self._derive(W4A, gfx=gfx)
            self.assertTrue(r["ok"], r["reasons"])
            p = r["params"]
            self.assertEqual((p["W_FMT"], p["ACT_Q"], p["ACT_GROUP"], p["ACT_SCALE_OP"], p["ACT_EPS"], p["ACT_SCALE_ROUND"],
                              p["W_TILE_N"], p["SCALE_SWIZZLE"], p["POST_NORM"], p["GAMMA_AT"]),
                             ("mxfp4", "mxfp4", 32, "mul_recip", 1e-10, "rceil", 16, (32, 8), "rms", "post_norm"))
            self.assertEqual(r["estimate"]["vgpr"], P.VGPR_EST_MX_TILED)
        p = self._derive(W4B)["params"]
        self.assertEqual((p["ACT_Q"], p["ACT_SCALE_ROUND"], p["W_TILE_N"], p["SCALE_SWIZZLE"], p["INTER_FMT"],
                          p["COMBINE_FMT"], p["SHARED"], p["SHARED_ID0"], p["SHARED_SCORE"]),
                         ("mxfp4", "floor", 0, "", "", "bf16", 2, 64, 1.0))
        self.assertEqual(self._derive(W4B)["estimate"]["vgpr"], P.VGPR_EST_MX_ACTQ)

    def test_the_new_shapes_are_foreign_and_cover_the_new_branches(self):
        for n in (W4A, W4B, FSE):
            self.assertFalse(M.SHAPES[n]["from_test_model"])
        ops = [M.op_params(n) for n in M.shape_names(include_test_model=False)]
        self.assertTrue(any(o.get("act_q") == "mxfp4" and o.get("w_tile") and o.get("scale_swizzle") for o in ops))
        self.assertEqual({o.get("act_scale_round") for o in ops if o.get("act_q") == "mxfp4"}, set(P.ACT_SCALE_ROUNDS))
        fused = [o for o in ops if o.get("shared_fusion")]
        self.assertEqual({o["w_fmt"] for o in fused}, {"mxfp4", "bf16"})

    def test_old_shapes_gain_no_parameter(self):
        """Every shape without the new switches derives exactly the A3 parameter set and renders no new line."""
        for name in M.shape_names():
            op = M.op_params(name)
            if op.get("shared_fusion") or op.get("act_q") == "mxfp4":
                continue
            with self.subTest(shape=name):
                p = self._derive(name)["params"]
                self.assertEqual(set(p), set(P.ORDER))
                block = P.render(p)
                for k in P.ORDER_B:
                    self.assertNotIn(f"\n{k} = ", block)

    def test_act_q_mxfp4_makes_its_keys_required(self):
        self.assertEqual(P.required_for({"act_q": "mxfp4"})[-len(P.REQUIRED_ACT_Q_MX):], P.REQUIRED_ACT_Q_MX)
        for key in P.REQUIRED_ACT_Q_MX:
            with self.subTest(missing=key):
                op = M.op_params(W4A)
                del op[key]
                self._rejects(W4A, f"op_params is missing ['{key}']", op)

    def test_act_q_mxfp4_refusals(self):
        for over, why in (({"act_group": 64}, "act_group 64 is not 32"),
                          ({"act_scale_round": "even"}, "act_scale_round 'even' is not one of"),
                          ({"act_scale_op": "rsqrt"}, "act_scale_op 'rsqrt' is not one of"),
                          ({"act_eps": 0.0}, "act_eps 0.0 is not positive"),
                          ({"act_q": "fp8_e4m3fnuz"}, "only 'mxfp4' (W4A4) is read for mxfp4 weights")):
            with self.subTest(over=over):
                op = dict(M.op_params(W4A), **over)
                self._rejects(W4A, why, op)
        # the activation quant is read for mxfp4 weights only
        op = dict(M.op_params(BF), act_q="mxfp4", act_group=32, act_scale_op="div", act_q_op="div", act_eps=1e-10,
                  act_scale_round="rceil")
        self._rejects(BF, "act_q 'mxfp4' with 'bf16' weights", op)
        op = dict(M.op_params(FP8), act_q="mxfp4", act_scale_round="rceil")
        self._rejects(FP8, "act_q 'mxfp4' is not '' or gfx942's fp8", op)

    def test_mxfp4_tile_and_scale_swizzle_refusals(self):
        for over, why in (({"w_tile": {"n": 16, "k": 64}}, "mxfp4 tiles are {n, k} with k = 32 bytes"),
                          ({"w_tile": {"n": 12, "k": 32}}, "a power-of-two n"),
                          ({"scale_swizzle": {"n": 32, "k": 4}}, "or the e8m0 scale tile"),
                          ({"scale_swizzle": "cdna4"}, "or the e8m0 scale tile")):
            with self.subTest(over=over):
                self._rejects(W4A, why, dict(M.op_params(W4A), **over))
        # a tile-shuffled weight whose N rows are not whole tiles (w13: 2I = 512 rows, n 1024), dense strides
        op = dict(M.op_params(W4A), w_tile={"n": 1024, "k": 32})
        r = self._derive(W4A, op)
        self.assertFalse(r["ok"])
        self.assertEqual(r["reasons"], ["w13_strides: N 512 / K/2 1024 bytes are not whole 1024 x 32-byte tiles"])
        # ... and whose K/2 bytes are not whole 32-byte tiles (w2: K = inter 272 -> 136 bytes), dense strides
        op = M.op_params(W4A)
        op["inter"] = 272
        op["w13_strides"] = {"e": 2 * 272 * 1024, "k": 1, "n": 1024}
        op["w2_strides"] = {"e": 2048 * 136, "k": 1, "n": 136}
        op["w13_scale_strides"] = {"e": 2 * 272 * 64, "k": 1, "n": 64}
        self._rejects(W4A, "w2_strides: N 2048 / K/2 136 bytes are not whole 16 x 32-byte tiles", op)
        op = M.op_params(W4A)
        op["w13_strides"] = dict(op["w13_strides"], n=op["w13_strides"]["n"] + 16)
        self._rejects(W4A, "a tile-shuffled mxfp4 weight must be a dense [E, N, K/2] byte storage", op)
        op = M.op_params(W4A)
        op["w2_scale_strides"] = {"e": 2048 * 12, "k": 1, "n": 12}
        self._rejects(W4A, "swizzled scales are a dense [E, N, Kp] byte storage", op)
        op = dict(M.op_params(W4A), n_experts=63)
        op["w13_scale_strides"] = dict(op["w13_scale_strides"])
        r = self._derive(W4A, op)
        self.assertTrue(r["ok"], r["reasons"])          # 63 x 512 rows are whole 32-row tiles
        spec = M.op_spec(W4A)
        op = dict(M.op_params(W4A), inter=264)          # 2I = 528 rows per expert: E * 528 not whole tiles at E 63
        op["n_experts"] = 63
        r = self._derive(W4A, op, spec)
        self.assertFalse(r["ok"])
        self.assertTrue(any("are not whole 32-row tiles" in x for x in r["reasons"]), r["reasons"])

    def test_shared_fusion_keys_and_refusals(self):
        self.assertEqual(set(P.required_for({"shared_fusion": "appended"})) - set(P.REQUIRED), set(P.REQUIRED_SHARED))
        for key in P.REQUIRED_SHARED:
            with self.subTest(missing=key):
                op = M.op_params(FSE)
                del op[key]
                self._rejects(FSE, f"op_params is missing ['{key}']", op)
        for over, why in (({"shared_fusion": "separate"}, "shared_fusion 'separate' is not one of"),
                          ({"shared_experts": 0}, "shared_experts 0 is not a positive int"),
                          ({"shared_experts": True}, "shared_experts True is not a positive int"),
                          ({"shared_id0": 33}, "are not expert slots of the 34"),
                          ({"shared_id0": -1}, "are not expert slots"),
                          ({"shared_score": 0.0}, "shared_score 0.0 is not a positive finite number"),
                          ({"shared_score": float("inf")}, "is not a positive finite number"),
                          ({"shared_score": "sigmoid"}, "a per-token shared gate is the router's"),
                          ({"shared_experts": 60}, "top-k 6 + 60 shared picks is over 64")):
            with self.subTest(over=over):
                op = dict(M.op_params(FSE), **over)
                if over.get("shared_experts") == 60:
                    op["n_experts"] = 200
                    op["shared_id0"] = 100
                self._rejects(FSE, why, op)
        op = dict(M.op_params(PN), shared_fusion="appended", shared_experts=1, shared_id0=63, shared_score=1.0)
        self._rejects(PN, "shared_fusion with a post-expert norm", op)
        op = dict(M.op_params(AD), shared_fusion="appended", shared_experts=1, shared_id0=63, shared_score=1.0)
        self._rejects(AD, "shared_fusion with an addend", op)

    def test_shared_picks_count_in_tasks_ports_and_fill(self):
        src = P.template_source()
        for name, ns in ((FSE, 2), (W4B, 2), (BF, 0)):
            with self.subTest(shape=name):
                p = self._derive(name)["params"]
                self.assertEqual(P.picks(p), p["TOPK"] + ns)
                self.assertEqual(P.skeleton_ports(p)["tasks"], P.tasks(p))
                out = P.fill(src, p)
                ast.parse(out)
                self.assertEqual("NPICK = TOPK + SHARED" in out, bool(ns))
                self.assertEqual("# shared-off" in out, not ns)
                self.assertEqual("# shared-only" in out, bool(ns))
                ns_ = {}
                for node in ast.parse(out).body:
                    if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
                        try:
                            exec(compile(ast.Module([node], []), "<fill>", "exec"), ns_)
                        except Exception:
                            pass
                self.assertEqual(ns_["NPICK"], p["TOPK"] + ns)
                self.assertEqual(ns_["LDS_BYTES"], P.lds_bytes(p))

    def test_render_round_trips_with_the_new_keys(self):
        for name in (W4A, W4B, FSE):
            with self.subTest(shape=name):
                p = self._derive(name)["params"]
                ns = {}
                exec(P.render(p), ns)
                self.assertEqual({k: ns[k] for k in p}, p)

    def test_the_tolerances_count_the_new_terms(self):
        d = " ".join(M.tol(W4A)["derivation"])
        self.assertIn("mxfp4 per 32", d)
        self.assertIn("u=2^-2", d)
        d = " ".join(M.tol(FSE)["derivation"])
        self.assertIn("7 roundings of a running sum", d)        # 6 routed + 2 shared picks
        self.assertNotIn("mxfp4", " ".join(M.tol(FP8)["derivation"]))

    def test_the_tables_resolve_to_the_bench_shapes(self):
        B = _bt()
        ekn = lambda s: [s["e"], s["n"], s["k"]]  # noqa: E731
        want = M.op_params(W4A)
        dep = {"gfx": "gfx950", "tp": 1, "experts_weight_fmt": "mxfp4_w4a4", "post_norm_eps": 1e-5,
               "post_norm_gain": 1.0, "post_norm_weight_first": True, "post_norm_w_dtype": "bf16",
               "pre_norm_in_stage": False, "w13_stride": ekn(want["w13_strides"]), "w2_stride": ekn(want["w2_strides"]),
               "w13_scale_stride": ekn(want["w13_scale_strides"]), "w2_scale_stride": ekn(want["w2_scale_strides"]),
               "local_experts": 64, "inter_per_rank": 256}
        r = B.resolve(B.load("post_norm_moe"), "moe_experts", dep)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"], want)
        self.assertTrue(P.derive(M.op_spec(W4A), r["op_params"], gfx="gfx950")["ok"])
        for kw in ({"gfx": "gfx942"}, {"w2_scale_stride": None}, {"tp": 2}):
            with self.subTest(kw=kw):
                self.assertFalse(B.resolve(B.load("post_norm_moe"), "moe_experts", dict(dep, **kw))["ok"])
        if not os.path.isfile(B.path("vllm", "aiter_fse_moe")):
            self.skipTest("no aiter_fse_moe table")
        want = M.op_params(FSE)
        dep = {"gfx": "gfx942", "tp": 1, "fse_enabled": True, "experts_weight_fmt": "bf16", "activation": "silu",
               "hidden_dtype": "bf16", "topk": 6, "n_routed_experts": 32, "n_fused_shared": 2, "shared_gate": "none",
               "ports_topk": 6, "w13_stride": ekn(want["w13_strides"]), "w2_stride": ekn(want["w2_strides"]),
               "local_experts": 34, "inter_per_rank": 704}
        r = B.resolve(B.load("aiter_fse_moe"), "moe_experts", dep)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"], want)
        self.assertTrue(P.derive(M.op_spec(FSE), r["op_params"])["ok"])
        # the router's combined buffer in the ports: the plain path
        r = B.resolve(B.load("aiter_fse_moe"), "moe_experts", dict(dep, ports_topk=8))
        self.assertTrue(r["ok"] and r["op_params"]["shared_fusion"] == "")
        for kw in ({"shared_gate": "sigmoid"}, {"fse_enabled": False}, {"expert_parallel": True}, {"ports_topk": 7}):
            with self.subTest(kw=kw):
                self.assertFalse(B.resolve(B.load("aiter_fse_moe"), "moe_experts", dict(dep, **kw))["ok"])
