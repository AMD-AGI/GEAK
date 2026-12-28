"""rmsnorm template: parameter derivation, rejections and the source fill (CPU, stdlib only)."""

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

ADD = "add_h5120_torchnative_w2"
PLAIN = "plain_h2880_w4"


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
                if p["PER_HEAD"]:
                    self.assertEqual(e["tasks"], p["HEADS"])
                elif p["OUT_FMT"]:
                    self.assertEqual(e["tasks"], p["HIDDEN"] // p["OUT_GROUP"])
                else:
                    self.assertEqual(e["tasks"], p["HIDDEN"] // 16)
                quant = (P.VGPR_QUANT_BASE + P.VGPR_QUANT_PER_ROW * p["WIDTH"]) if p["OUT_FMT"] else 0
                # v3: the gated residual and the next norm add their own terms (0 for every other shape)
                gated = (P.VGPR_GATED_BASE + P.VGPR_GATED_PER_ROW * p["WIDTH"]) if p["GATED"] else 0
                nxt = P.VGPR_NEXT_PER_ROW * p["WIDTH"] if p["NEXT_NORM"] else 0
                self.assertEqual(e["vgpr"], P.VGPR_BASE + P.VGPR_PER_ROW * p["WIDTH"] + quant + gated + nxt)
                if not M.op_params(name).get("residual_mode"):
                    self.assertEqual((gated, nxt), (0, 0))
                self.assertEqual((e["lds_bytes"], e["scratch_bytes"]), (0, 0))

    def test_the_bench_has_shapes_beyond_the_development_model(self):
        self.assertGreaterEqual(len(M.shape_names(include_test_model=False)), 2)

    def test_shapes_and_ports_come_from_the_spec_and_switches_from_op_params(self):
        p = P.derive(M.op_spec(ADD), M.op_params(ADD))["params"]
        self.assertEqual((p["WIDTH"], p["HIDDEN"], p["RESIDUAL"]), (2, 5120, True))
        self.assertEqual((p["X_PORT"], p["RES_PORT"], p["OUT_PORT"], p["RESOUT_PORT"]),
                         ("x", "residual", "normed", "new_residual"))
        self.assertEqual((p["SUM_FMT"], p["NORM_FMT"], p["EPS"]), ("", "bf16", 1e-5))
        self.assertEqual(p["WEIGHT_PATH"], M.WEIGHT)

    def test_no_residual_drops_its_ports_and_sum_rounding(self):
        op = M.op_params(PLAIN)
        op["sum_fmt"] = "bf16"
        p = P.derive(M.op_spec(PLAIN), op)["params"]
        self.assertEqual((p["RESIDUAL"], p["RES_PORT"], p["RESOUT_PORT"], p["SUM_FMT"]), (False, "", "", ""))

    def test_port_kinds_come_from_the_skeleton(self):
        sk = {"inputs": {"x": {"kind": "layer_input"}}, "outputs": {"normed": {"kind": "layer_output"}}}
        p = P.derive(_spec(PLAIN, **sk), M.op_params(PLAIN))["params"]
        self.assertEqual((p["X_HANDOFF"], p["OUT_HANDOFF"]), (False, False))
        p = P.derive(M.op_spec(ADD), M.op_params(ADD))["params"]
        self.assertEqual((p["X_HANDOFF"], p["RES_HANDOFF"], p["OUT_HANDOFF"], p["RESOUT_HANDOFF"]),
                         (False, False, True, True))

    def test_the_skeleton_sets_threads(self):
        r = P.derive(_spec(ADD, threads=128), M.op_params(ADD))
        self.assertEqual(r["params"]["THREADS"], 128)

    def _rejects(self, name, why, *, spec=None, op_params=None):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name))
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_every_backend_fact_is_required(self):
        for key in P.REQUIRED:
            with self.subTest(missing=key):
                op = M.op_params(ADD)
                del op[key]
                self._rejects(ADD, repr(key), op_params=op)

    def test_unknown_format(self):
        op = M.op_params(ADD)
        op["norm_fmt"] = "fp16"
        self._rejects(ADD, "'fp16' is not one of", op_params=op)

    def test_unknown_weight_format(self):
        op = M.op_params(ADD)
        op["weight_fmt"] = "fp16"
        self._rejects(ADD, "weight_fmt 'fp16'", op_params=op)

    def test_hidden_must_tile(self):
        s = M.op_spec(PLAIN)
        for q in s["inputs"] + s["outputs"]:
            q["shape"] = "[4, 2888]"
        self._rejects(PLAIN, "not a positive multiple of 16", spec=s)

    def test_mismatched_hidden(self):
        s = M.op_spec(ADD)
        s["outputs"][0]["shape"] = "[2, 4096]"
        self._rejects(ADD, "one constant hidden", spec=s)

    def test_symbolic_hidden_is_out(self):
        s = M.op_spec(PLAIN)
        for q in s["inputs"] + s["outputs"]:
            q["shape"] = "[w, H]"
        self._rejects(PLAIN, "one constant hidden", spec=s)

    def test_not_rows(self):
        # [rows, heads, dim] is the per-head form now (test_a_three_dim_port_is_per_head); a rank-4
        # port and a mix of the two forms are neither.
        s = M.op_spec(PLAIN)
        for q in s["inputs"] + s["outputs"]:
            q["shape"] = "[4, 2, 8, 2880]"
        self._rejects(PLAIN, "[rows, hidden]", spec=s)
        s = M.op_spec(PLAIN)
        s["inputs"][0]["shape"] = "[4, 8, 360]"
        self._rejects(PLAIN, "[rows, hidden]", spec=s)

    def test_a_three_dim_port_is_per_head(self):
        s = M.op_spec(PLAIN)
        for q in s["inputs"] + s["outputs"]:
            q["shape"] = "[4, 8, 2880]"
        r = P.derive(s, M.op_params(PLAIN))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["PER_HEAD"], r["params"]["HEADS"], r["params"]["HEAD_DIM"],
                          r["params"]["HIDDEN"]), (True, 8, 2880, 8 * 2880))

    def test_not_bf16(self):
        s = M.op_spec(PLAIN)
        s["inputs"][0]["dtype"] = "fp16"
        self._rejects(PLAIN, "this template reads and writes bf16", spec=s)

    def test_fused_add_must_return_the_new_residual(self):
        s = M.op_spec(ADD)
        s["outputs"] = s["outputs"][:1]
        self._rejects(ADD, "a fused add returns", spec=s)

    def test_two_plain_inputs_are_out(self):
        s = M.op_spec(ADD)
        s["inputs"][1]["name"] = "y"
        self._rejects(ADD, "are not one input", spec=s)

    def test_weightless_is_out(self):
        s = M.op_spec(PLAIN)
        s["weights"] = []
        self._rejects(PLAIN, "exactly one norm weight", spec=s)

    def test_port_name_shadowing_the_code(self):
        s = M.op_spec(PLAIN)
        s["inputs"][0]["name"] = "weight"
        self._rejects(PLAIN, "collides with a name", spec=s)

    def test_eps_positive(self):
        op = M.op_params(PLAIN)
        op["eps"] = 0.0
        self._rejects(PLAIN, "eps 0.0 is not positive", op_params=op)

    def test_over_the_skeleton_vgpr_budget(self):
        self._rejects(ADD, "over the skeleton's budget", spec=_spec(ADD, budget={"vgpr": 50}))

    def test_threads_not_a_wave_multiple(self):
        self._rejects(ADD, "THREADS 96", spec=_spec(ADD, threads=96))


class PortsTest(unittest.TestCase):
    def test_sixteen_columns_per_tile_and_per_task(self):
        """The [rows, hidden] bf16 shapes (per-head and fp8-output shapes: the tests below)."""
        for name in [n for n in M.shape_names() if not M.SHAPES[n].get("heads")
                     and not M.SHAPES[n]["op_params"].get("out_fmt")]:
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                sp = P.skeleton_ports(p)
                spec = M.op_spec(name)
                self.assertEqual(set(sp["inputs"]), {x["name"] for x in spec["inputs"]})
                self.assertEqual(set(sp["outputs"]), {x["name"] for x in spec["outputs"]})
                for part in ("inputs", "outputs"):
                    for x in spec[part]:
                        got = sp[part][x["name"]]
                        self.assertEqual((got["unit"], got["tiles"], got["kind"]),
                                         ({"dim": 1, "size": 16}, p["HIDDEN"] // 16, x["kind"]))
                self.assertEqual(sp["tasks"], p["HIDDEN"] // 16)

    def test_the_bench_covers_every_port_kind(self):
        kinds = {(n, k) for s in M.SHAPES.values() for n, k in s["kinds"].items()}
        for port in ("x", "residual", "normed", "new_residual"):
            self.assertIn((port, "handoff"), kinds)
        for port in ("x", "residual"):
            self.assertIn((port, "layer_input"), kinds)
        self.assertIn(("new_residual", "layer_output"), kinds)


class FillTest(unittest.TestCase):
    def setUp(self):
        self.src = P.template_source()
        self.params = P.derive(M.op_spec(ADD), M.op_params(ADD))["params"]

    def test_the_template_carries_a_parameter_block(self):
        self.assertIsNotNone(P.BLOCK_RE.search(self.src))

    def test_the_template_block_has_every_parameter_and_no_bench_shape(self):
        ns = {}
        exec(P.BLOCK_RE.search(self.src).group(0), ns)
        self.assertEqual(set(P.ORDER) - set(ns), set())
        for name in M.shape_names():
            self.assertNotEqual(ns["HIDDEN"], M.SHAPES[name]["hidden"], f"the placeholder is bench shape {name}")

    def test_render_is_the_params(self):
        ns = {}
        exec(P.render(self.params), ns)
        self.assertEqual({k: ns[k] for k in P.ORDER}, self.params)

    def test_fill_replaces_the_block_and_parses(self):
        out = P.fill(self.src, self.params)
        ast.parse(out)
        self.assertEqual(len(P.BLOCK_RE.findall(out)), 1)
        self.assertIn(P.render(self.params), out)
        self.assertIn("HIDDEN = 5120", out)
        self.assertIn("NORM_FMT = 'bf16'", out)

    def test_fill_renames_the_ports_to_the_stage_ports(self):
        p = copy.deepcopy(self.params)
        p.update(X_PORT="attn_out", RES_PORT="resid_in", OUT_PORT="hidden_normed", RESOUT_PORT="resid_out")
        tree = ast.parse(P.fill(self.src, p))
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "stage_rmsnorm")
        args = [a.arg for a in fn.args.kwonlyargs]
        self.assertEqual(args[:8], ["tid", "bid", "n_blocks", "attn_out", "weight", "hidden_normed",
                                    "resid_in", "resid_out"])
        self.assertNotIn("port_", P.fill(self.src, p).split("# --- end of parameters")[1])

    def test_fill_without_residual_keeps_the_unused_arguments(self):
        p = P.derive(M.op_spec(PLAIN), M.op_params(PLAIN))["params"]
        out = P.fill(self.src, p)
        ast.parse(out)
        self.assertIn("port_residual=None", out)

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
        out = P.fill(self.src, self.params, device_fn="stage_post_norm")
        tree = ast.parse(out)
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("stage_post_norm", names)
        self.assertNotIn("stage_rmsnorm", out)

    def test_fill_is_idempotent_on_its_own_output(self):
        once = P.fill(self.src, self.params)
        p2 = copy.deepcopy(self.params)
        p2["EPS"] = 1e-3
        self.assertIn("EPS = 0.001", P.fill(once, p2))

    def test_source_without_a_block_is_refused(self):
        with self.assertRaises(ValueError):
            P.fill("def stage_rmsnorm():\n    pass\n", self.params)


class ToleranceTest(unittest.TestCase):
    def test_every_output_has_numerics(self):
        for name in M.shape_names():
            st = M.stage_spec(name)
            self.assertEqual(set(st["numerics"]), {o["name"] for o in st["outputs"]})
            for o in st["outputs"]:
                self.assertEqual(o["tol"], st["numerics"][o["name"]]["tol"])

    def test_the_sum_rounding_is_not_a_tolerance_term(self):
        """Both sides round the same exact bf16 + bf16 sum, so sum_fmt must not widen."""
        name = "add_h4096_addfirst"
        with_sum = M.tol(name)["tol"]
        saved = M.SHAPES[name]["op_params"]["sum_fmt"]
        try:
            M.SHAPES[name]["op_params"]["sum_fmt"] = ""
            self.assertEqual(M.tol(name)["tol"], with_sum)
        finally:
            M.SHAPES[name]["op_params"]["sum_fmt"] = saved

    def test_the_norm_rounding_is(self):
        self.assertGreater(M.tol(ADD)["tol"], 1.5 * M.tol(PLAIN)["tol"])


HEADS = "perhead_32x128_native"
HEADS_W3 = "perhead_8x128_unitoff_w3"
QUANT = "add_h7168_fp8g128_aiter"
QUANT_C = "plain_h2048_fp8g64_c_ue8m0_w2"


def _rejects(tc, name, why, *, spec=None, op_params=None, gfx="gfx942"):
    r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name), gfx=gfx)
    tc.assertFalse(r["ok"])
    tc.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])
    return r


class PerHeadTest(unittest.TestCase):
    def test_per_head_params_come_from_the_port_shapes(self):
        p = P.derive(M.op_spec(HEADS), M.op_params(HEADS))["params"]
        self.assertEqual((p["PER_HEAD"], p["HEADS"], p["HEAD_DIM"], p["HIDDEN"], p["RESIDUAL"]),
                         (True, 32, 128, 4096, False))
        self.assertEqual((p["OUT_FMT"], p["OUT_GROUP"], p["SCALE_PORT"]), ("", 0, ""))
        p = P.derive(M.op_spec(HEADS_W3), M.op_params(HEADS_W3))["params"]
        self.assertEqual((p["WIDTH"], p["HEADS"], p["HEAD_DIM"], p["UNIT_OFFSET"]), (3, 8, 128, True))

    def test_one_task_and_one_tile_per_head(self):
        for name in (HEADS, HEADS_W3):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                sp = P.skeleton_ports(p)
                spec = M.op_spec(name)
                for part in ("inputs", "outputs"):
                    for x in spec[part]:
                        got = sp[part][x["name"]]
                        self.assertEqual((got["unit"], got["tiles"], got["kind"]),
                                         ({"dim": 1, "size": 1}, p["HEADS"], x["kind"]))
                self.assertEqual(sp["tasks"], p["HEADS"])

    def test_head_dim_must_tile(self):
        s = M.op_spec(HEADS)
        for q in s["inputs"] + s["outputs"]:
            q["shape"] = "[1, 32, 120]"
        _rejects(self, HEADS, "head_dim 120 is not a positive multiple of 16", spec=s)

    def test_heads_must_agree(self):
        s = M.op_spec(HEADS)
        s["outputs"][0]["shape"] = "[1, 16, 256]"
        _rejects(self, HEADS, "constant heads and head_dim", spec=s)

    def test_no_fused_add_per_head(self):
        s = M.op_spec(ADD)
        for q in s["inputs"] + s["outputs"]:
            q["shape"] = "[2, 40, 128]"
        _rejects(self, ADD, "a per-head norm ([rows, heads, head_dim]) with a fused residual add", spec=s)

    def test_no_fp8_output_per_head(self):
        s = M.op_spec(QUANT)
        for q in s["inputs"] + s["outputs"][:2]:
            q["shape"] = "[1, 56, 128]"
        _rejects(self, QUANT, "or an fp8 output is not in this template", spec=s)

    def test_per_head_fill_waits_per_head_and_publishes_once(self):
        p = P.derive(M.op_spec(HEADS), M.op_params(HEADS))["params"]
        tree = ast.parse(P.fill(P.template_source(), p))
        calls = [(n.func.attr, n.args[0].value) for n in ast.walk(tree)
                 if isinstance(getattr(n, "func", None), ast.Attribute) and isinstance(n.func.value, ast.Name)
                 and n.func.value.id == "io" and n.func.attr in ("wait", "wait_all", "publish")]
        self.assertIn(("wait", "x"), calls)
        self.assertIn(("publish", "normed"), calls)


class QuantTest(unittest.TestCase):
    def test_fp8_params_come_from_op_params_and_the_ports(self):
        p = P.derive(M.op_spec(QUANT), M.op_params(QUANT))["params"]
        self.assertEqual((p["OUT_FMT"], p["OUT_GROUP"], p["OUT_SCALE"], p["OUT_MAX"], p["OUT_EPS"],
                          p["OUT_IN_FMT"], p["SCALE_PORT"], p["SCALE_HANDOFF"]),
                         ("fp8_e4m3fnuz", 128, "fp32", 240.0, 1e-10, "", "normed_scale", True))
        p = P.derive(M.op_spec(QUANT_C), M.op_params(QUANT_C))["params"]
        self.assertEqual((p["OUT_GROUP"], p["OUT_SCALE"], p["OUT_MAX"], p["OUT_IN_FMT"], p["SCALE_HANDOFF"],
                          p["RESIDUAL"]), (64, "ue8m0", 224.0, "bf16", False, False))

    def test_every_quant_fact_is_required_by_an_fp8_port(self):
        for key in P.QUANT_KEYS:
            with self.subTest(missing=key):
                op = M.op_params(QUANT)
                del op[key]
                _rejects(self, QUANT, repr(key), op_params=op)

    def test_required_for(self):
        self.assertEqual(P.required_for({}), list(P.REQUIRED))
        self.assertEqual(P.required_for({"out_fmt": ""}), list(P.REQUIRED))
        self.assertEqual(set(P.required_for({"out_fmt": "fp8_e4m3fnuz"})),
                         set(P.REQUIRED) | set(P.QUANT_KEYS[1:]))
        self.assertEqual(set(P.required_for({}, M.op_spec(QUANT))), set(P.REQUIRED) | set(P.QUANT_KEYS))
        self.assertEqual(P.required_for({}, M.op_spec(ADD)), list(P.REQUIRED))

    def test_conditional_required_covers_every_arch_fp8(self):
        for fmt in P.ARCH_FP8.values():
            self.assertEqual(set(P.CONDITIONAL_REQUIRED["out_fmt"][fmt]), set(P.QUANT_KEYS[1:]))
        self.assertEqual(P.CONDITIONAL_REQUIRED["out_fmt"][""], [])

    def test_one_task_per_quant_group(self):
        for name in (QUANT, QUANT_C):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                sp = P.skeleton_ports(p)
                spec = M.op_spec(name)
                G = p["OUT_GROUP"]
                self.assertEqual(sp["tasks"], p["HIDDEN"] // G)
                for part in ("inputs", "outputs"):
                    for x in spec[part]:
                        got = sp[part][x["name"]]
                        want = (({"dim": 1, "size": 1}, p["HIDDEN"] // G) if x["name"] == M.SCALE
                                else ({"dim": 1, "size": 16}, p["HIDDEN"] // 16))
                        self.assertEqual((got["unit"], got["tiles"], got["kind"]), want + (x["kind"],))

    def test_out_fmt_must_be_the_port_dtype_and_the_arch_fp8(self):
        op = M.op_params(QUANT)
        op["out_fmt"] = "fp8_e4m3"
        _rejects(self, QUANT, "is not the normed port's dtype", op_params=op)
        _rejects(self, QUANT, "is not gfx950's fp8", gfx="gfx950")

    def test_out_group_must_tile_and_divide(self):
        for g, why in ((96, "dividing hidden"), (120, "multiple of 16"), (0, "positive multiple")):
            with self.subTest(group=g):
                op = M.op_params(QUANT)
                op["out_group"] = g
                _rejects(self, QUANT, f"out_group {g} is not", op_params=op)

    def test_out_group_must_be_a_number(self):
        op = M.op_params(QUANT)
        op["out_group"] = "128x"
        _rejects(self, QUANT, "are not numbers", op_params=op)

    def test_unknown_out_scale(self):
        op = M.op_params(QUANT)
        op["out_scale"] = "e4m3"
        _rejects(self, QUANT, "out_scale 'e4m3' is not one of", op_params=op)

    def test_out_max_within_the_format(self):
        for mx in (448.0, 0.0, -1.0):
            with self.subTest(out_max=mx):
                op = M.op_params(QUANT)
                op["out_max"] = mx
                _rejects(self, QUANT, f"out_max {mx} is not in (0, 240.0]", op_params=op)

    def test_out_eps_positive(self):
        op = M.op_params(QUANT)
        op["out_eps"] = 0.0
        _rejects(self, QUANT, "out_eps 0.0 is not positive", op_params=op)

    def test_unknown_out_in_fmt(self):
        op = M.op_params(QUANT)
        op["out_in_fmt"] = "fp16"
        _rejects(self, QUANT, "out_in_fmt 'fp16' is not one of", op_params=op)

    def test_fp8_without_a_scale_port(self):
        s = M.op_spec(QUANT)
        s["outputs"] = s["outputs"][:2]
        _rejects(self, QUANT, "there is no scale output", spec=s)

    def test_scale_port_shape_and_dtype(self):
        s = M.op_spec(QUANT)
        s["outputs"][2]["shape"] = "[1, 112]"
        _rejects(self, QUANT, "not [rows, hidden / out_group] = [1, 56]", spec=s)
        s = M.op_spec(QUANT)
        s["outputs"][2]["dtype"] = "bf16"
        _rejects(self, QUANT, "the template writes fp32 scales", spec=s)

    def test_scale_without_fp8_output(self):
        s = M.op_spec(QUANT)
        s["outputs"][0]["dtype"] = "bf16"
        _rejects(self, QUANT, "op_params say the backend writes an fp8_e4m3fnuz normed output", spec=s)
        _rejects(self, QUANT, "scale output normed_scale without an fp8 normed output", spec=s)

    def test_outputs_in_template_order(self):
        s = M.op_spec(QUANT)
        s["outputs"] = [s["outputs"][0], s["outputs"][2], s["outputs"][1]]
        _rejects(self, QUANT, "are not in the order ['normed', 'new_residual', 'normed_scale']", spec=s)
        s = M.op_spec(ADD)
        s["outputs"] = s["outputs"][::-1]
        _rejects(self, ADD, "are not in the order ['normed', 'new_residual']", spec=s)

    def test_two_scale_ports_are_out(self):
        s = M.op_spec(QUANT)
        s["outputs"].append(dict(s["outputs"][2], name="other_scale"))
        _rejects(self, QUANT, "one quant scale output", spec=s)

    def test_fp8_input_is_out(self):
        s = M.op_spec(QUANT)
        s["inputs"][0]["dtype"] = "fp8_e4m3fnuz"
        _rejects(self, QUANT, "port x is fp8_e4m3fnuz", spec=s)

    def test_quant_estimate_and_budget(self):
        r = P.derive(M.op_spec(QUANT), M.op_params(QUANT))
        self.assertEqual(r["estimate"]["vgpr"], P.VGPR_BASE + P.VGPR_PER_ROW + P.VGPR_QUANT_BASE
                         + P.VGPR_QUANT_PER_ROW)
        _rejects(self, QUANT, "over the skeleton's budget", spec=_spec(QUANT, budget={"vgpr": 60}))

    def test_fill_keeps_the_quant_lines_only_with_an_fp8_output(self):
        src = P.template_source()
        p = P.derive(M.op_spec(QUANT), M.op_params(QUANT))["params"]
        out = P.fill(src, p)
        ast.parse(out)
        self.assertIn('io.publish("normed_scale", t)', out)
        self.assertNotIn("quant_scales", out.split("# --- end of parameters")[1])
        out = P.fill(src, P.derive(M.op_spec(ADD), M.op_params(ADD))["params"])
        self.assertFalse([ln for ln in out.splitlines() if ln.rstrip().endswith(P.QUANT_ONLY)])
        self.assertIn(P.QUANT_ONLY, src)
        self.assertIn("quant_scales=None", out)

    def test_pre_existing_shapes_keep_the_new_keys_off(self):
        for name in ("add_h4096_addfirst", ADD, PLAIN, "unitoff_h1536_f32w_w3", "gemma_h3200_bf16w"):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                for k in ("PER_HEAD", "HEADS", "HEAD_DIM", "OUT_FMT", "OUT_GROUP", "OUT_SCALE", "OUT_MAX",
                          "OUT_EPS", "OUT_IN_FMT", "SCALE_PORT", "SCALE_HANDOFF"):
                    self.assertFalse(p[k], k)

    def test_the_bench_covers_the_new_branches(self):
        foreign = [n for n in M.shape_names(include_test_model=False)]
        self.assertGreaterEqual(len(foreign), 8)
        ops = [M.op_params(n) for n in foreign]
        self.assertTrue(any(M.SHAPES[n].get("heads") for n in foreign))
        self.assertTrue(any(M.SHAPES[n].get("heads") and M.op_params(n)["unit_offset"] for n in foreign))
        self.assertEqual({o.get("out_scale") for o in ops if o.get("out_fmt")}, set(P.OUT_SCALES))
        self.assertEqual({o.get("out_in_fmt") for o in ops if o.get("out_fmt")}, set(P.FMTS))
        self.assertTrue(any(o.get("out_fmt") and M.SHAPES[n]["residual"] for n, o in zip(foreign, ops)))
        self.assertTrue(any(4 in M.contexts(n) for n in foreign if M.op_params(n).get("out_fmt")))


class QuantToleranceTest(unittest.TestCase):
    def test_every_quant_output_has_numerics(self):
        st = M.stage_spec(QUANT)
        self.assertEqual(set(st["numerics"]), {"normed", "new_residual", M.SCALE})

    def test_the_fp8_output_admits_one_fp8_ulp_and_the_scale_is_tight(self):
        num = M.stage_spec(QUANT)["numerics"]
        self.assertGreater(num["normed"]["tol"], 2 * 2 * 2.0 ** -4)
        self.assertLess(num[M.SCALE]["tol"], 1e-4)
        # a bf16-rounded quant input (out_in_fmt) is a whole bf16 ulp in the scale's tolerance
        self.assertGreater(M.stage_spec(QUANT_C)["numerics"][M.SCALE]["tol"], 2 * 2 * 2.0 ** -8)


class BackendTableTest(unittest.TestCase):
    """The fused norm + quant table covers the template's conditional keys; the IR table routes."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "_rms_bt", os.path.join(TDIR, "..", "..", "..", "skills", "layer-contract", "tools", "backend_table.py"))
        self.B = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.B)

    def test_tables_cover_required_and_conditional(self):
        for be in ("ir_rms_norm", "fused_rms_norm_quant"):
            with self.subTest(table=be):
                t = self.B.load(be)
                o = t["ops"]["rmsnorm"]
                self.assertEqual([k for k in P.REQUIRED if k not in o["op_params"]], [])
                self.assertEqual(self.B.conditional_gaps(P.CONDITIONAL_REQUIRED, o["op_params"]), [])

    def _deploy(self, **kw):
        d = {"gfx": "gfx942", "fused_op": "aiter", "residual": True, "x_dtype": "bf16", "param_dtype": "bf16",
             "norm_class": "RMSNorm", "eps": 1e-6, "act_group": 128}
        d.update(kw)
        return d

    def test_fused_aiter_resolves_and_derives(self):
        t = self.B.load("fused_rms_norm_quant")
        r = self.B.resolve(t, "rmsnorm", self._deploy())
        self.assertTrue(r["ok"], r)
        self.assertEqual({k: r["op_params"][k] for k in M.op_params(QUANT)}, M.op_params(QUANT))
        got = P.derive(M.op_spec(QUANT), r["op_params"])
        self.assertTrue(got["ok"], got["reasons"])

    def test_fused_c_resolves(self):
        t = self.B.load("fused_rms_norm_quant")
        r = self.B.resolve(t, "rmsnorm", self._deploy(fused_op="c", residual=False, act_group=64))
        self.assertTrue(r["ok"], r)
        p = r["op_params"]
        self.assertEqual((p["norm_fmt"], p["out_in_fmt"], p["out_max"], p["out_eps"], p["out_group"],
                          p["out_scale"]), ("bf16", "bf16", 224.0, 1.0 / 512, 64, "fp32"))
        r = self.B.resolve(t, "rmsnorm", self._deploy(fused_op="c", gfx="gfx950"))
        self.assertEqual((r["op_params"]["out_max"], r["op_params"]["out_fmt"]), (448.0, "fp8_e4m3"))

    def test_fused_out_of_scope(self):
        t = self.B.load("fused_rms_norm_quant")
        for kw in ({"fused_op": ""}, {"eps": 1e-4}, {"norm_class": "GemmaRMSNorm"},
                   {"fused_op": "aiter", "act_group": 64}, {"param_dtype": "fp32"}, {"scale_transposed": True},
                   {"gfx": "gfx90a"}):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                self.assertFalse(self.B.resolve(t, "rmsnorm", self._deploy(**kw))["ok"])

    def test_ir_table_routes_a_fused_norm_and_keeps_its_params(self):
        t = self.B.load("ir_rms_norm")
        d = {"gfx": "gfx942", "norm_class": "RMSNorm", "residual": True, "x_dtype": "bf16",
             "param_dtype": "bf16", "eps": 1e-6, "inductor": False, "cudagraph": False}
        r = self.B.resolve(t, "rmsnorm", d)
        self.assertTrue(r["ok"], r)
        self.assertEqual(set(r["op_params"]), set(P.REQUIRED))
        r = self.B.resolve(t, "rmsnorm", dict(d, norm_quant_fused=True))
        self.assertFalse(r["ok"])
        self.assertTrue(any("fused_rms_norm_quant" in w for w in r["out_of_scope"]))

    def test_ir_table_per_head(self):
        t = self.B.load("ir_rms_norm")
        d = {"gfx": "gfx942", "norm_class": "RMSNorm", "residual": False, "x_dtype": "bf16",
             "param_dtype": "bf16", "eps": 1e-6, "inductor": False, "cudagraph": False, "per_head": True}
        r = self.B.resolve(t, "rmsnorm", d)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"]["norm_fmt"], "")     # the eager capture's vllm_c: one rounding
        got = P.derive(M.op_spec(HEADS), r["op_params"])
        self.assertTrue(got["ok"], got["reasons"])
        self.assertEqual((got["params"]["SUM_FMT"], got["params"]["PER_HEAD"]), ("", True))
        self.assertFalse(self.B.resolve(t, "rmsnorm", dict(d, residual=True))["ok"])


G1 = "gated_h3584_chan_boundary_insc"
G2 = "gated_h2048_scalar_weightless_w3"
G3 = "gated_h1024_const_alpha_next_f32out"
F1 = "plain_h2560_f32in_gain_w4"
F2 = "plain_h1536_weightless_f32out"
F3 = "perhead_16x128_weightless_w2"
V3_KEYS = ("X_F32", "RES_F32", "OUT_F32", "GAIN_CENTER", "INPUT_SCALE", "GATED", "ALPHA_BUF", "ALPHA_CONST",
           "GATE_CHANNEL", "GATE_Y_FMT", "NEXT_NORM", "NEXT_EPS", "NEXT_WEIGHT_FMT", "NEXT_GAIN_CENTER",
           "NEXT_INPUT_SCALE", "NEXT_WEIGHT_PATH", "ALPHA_PATH", "BETA_PATH")


def _io_calls(src):
    return [(n.func.attr, n.args[0].value) for n in ast.walk(ast.parse(src))
            if isinstance(getattr(n, "func", None), ast.Attribute) and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "io" and n.func.attr in ("wait", "wait_all", "publish")]


class GatedTest(unittest.TestCase):
    """residual_mode 'gated': the gated residual, alone or with the next norm (the whole boundary)."""

    def p(self, name, **kw):
        r = P.derive(kw.get("spec") or M.op_spec(name), kw.get("op") or M.op_params(name))
        self.assertTrue(r["ok"], r["reasons"])
        return r["params"]

    def test_boundary_params_come_from_op_params_and_the_ports(self):
        p = self.p(G1)
        self.assertEqual((p["GATED"], p["RESIDUAL"], p["SUM_FMT"], p["GAIN_CENTER"], p["INPUT_SCALE"],
                          p["ALPHA_BUF"], p["ALPHA_CONST"], p["GATE_CHANNEL"], p["GATE_Y_FMT"]),
                         (True, True, "", 1.0, True, True, 0.0, True, ""))
        self.assertEqual((p["NEXT_NORM"], p["NEXT_EPS"], p["NEXT_WEIGHT_FMT"], p["NEXT_GAIN_CENTER"],
                          p["NEXT_INPUT_SCALE"]), (True, 1e-5, "bf16", 1.0, False))
        self.assertEqual((p["X_F32"], p["RES_F32"], p["OUT_F32"]), (False, True, False))
        self.assertEqual((p["WEIGHT_PATH"], p["NEXT_WEIGHT_PATH"], p["ALPHA_PATH"], p["BETA_PATH"]),
                         (M.WEIGHT, M.NEXT_WEIGHT, M.ALPHA, M.BETA))
        self.assertEqual((p["OUT_PORT"], p["RESOUT_PORT"]), ("normed", "new_residual"))

    def test_stream_only_gate_has_no_normed_port(self):
        p = self.p(G2)
        self.assertEqual((p["OUT_PORT"], p["OUT_HANDOFF"], p["NEXT_NORM"], p["WEIGHT_FMT"], p["WEIGHT_PATH"],
                          p["GATE_CHANNEL"], p["GATE_Y_FMT"], p["RES_F32"]),
                         ("", False, False, "", "", False, "bf16", False))
        sp = P.skeleton_ports(p)
        self.assertEqual(set(sp["outputs"]), {"new_residual"})
        self.assertEqual(sp["tasks"], p["HIDDEN"] // 16)
        self.assertEqual(sp["outputs"]["new_residual"]["tiles"], p["HIDDEN"] // 16)

    def test_constant_alpha_and_fp32_normed(self):
        p = self.p(G3)
        self.assertEqual((p["ALPHA_BUF"], p["ALPHA_CONST"], p["ALPHA_PATH"], p["BETA_PATH"], p["OUT_F32"],
                          p["NEXT_INPUT_SCALE"], p["NEXT_WEIGHT_FMT"], p["NEXT_WEIGHT_PATH"], p["GAIN_CENTER"]),
                         (False, 1.0, "", M.BETA, True, True, "fp32", M.NEXT_WEIGHT, 0.25))

    def test_every_gate_and_norm_key_is_required(self):
        for key in P.NORM_KEYS + P.GATE_KEYS + P.NEXT_KEYS:
            with self.subTest(missing=key):
                op = M.op_params(G1)
                del op[key]
                _rejects(self, G1, repr(key), op_params=op)

    def test_next_keys_only_with_a_normed_output(self):
        self.assertEqual(set(P.required_for(M.op_params(G2), M.op_spec(G2))),
                         set(P.REQUIRED) | set(P.NORM_KEYS) | set(P.GATE_KEYS))
        self.assertEqual(set(P.required_for(M.op_params(G1), M.op_spec(G1))),
                         set(P.REQUIRED) | set(P.NORM_KEYS) | set(P.GATE_KEYS) | set(P.NEXT_KEYS))

    def test_required_for_residual_mode(self):
        self.assertEqual(set(P.required_for({"residual_mode": "add"})), set(P.REQUIRED) | set(P.NORM_KEYS))
        self.assertEqual(set(P.required_for({"residual_mode": "gated"})),
                         set(P.REQUIRED) | set(P.NORM_KEYS) | set(P.GATE_KEYS))
        self.assertEqual(P.CONDITIONAL_REQUIRED["residual_mode"]["add"], list(P.NORM_KEYS))

    def test_unknown_residual_mode(self):
        op = M.op_params(F1)
        op["residual_mode"] = "mix"
        _rejects(self, F1, "residual_mode 'mix' is not one of", op_params=op)

    def test_gated_needs_the_stream(self):
        op = dict(M.op_params(G1), residual_mode="gated")
        _rejects(self, PLAIN, "needs the stream", op_params=dict(M.op_params(PLAIN), **{
            k: op[k] for k in P.NORM_KEYS + P.GATE_KEYS}, residual_mode="gated"))

    def test_add_mode_needs_a_normed_output(self):
        s = M.op_spec(G2)
        op = dict(M.op_params(G2), residual_mode="add")
        _rejects(self, G2, "are not one input", spec=s, op_params=op)

    def test_bad_gate_values(self):
        for key, val, why in (("gate_alpha", "tensor", "gate_alpha 'tensor' is neither"),
                              ("gate_shape", "row", "gate_shape 'row' is not one of"),
                              ("gate_y_fmt", "fp16", "gate_y_fmt 'fp16' is not one of"),
                              ("gain_center", "one", "gain_center 'one' is not a finite number"),
                              ("next_eps", 0.0, "next_eps 0.0 is not positive"),
                              ("next_weight_fmt", "fp16", "next_weight_fmt 'fp16' is not one of"),
                              ("next_gain_center", None, "next_gain_center None is not a finite number")):
            with self.subTest(key=key):
                op = M.op_params(G1)
                op[key] = val
                _rejects(self, G1, why, op_params=op)

    def test_gate_tensors_must_match_the_alpha_switch(self):
        op = M.op_params(G1)
        op["gate_alpha"] = 1.0
        _rejects(self, G1, "but the stage lists an alpha tensor", op_params=op)
        s = M.op_spec(G1)
        s["weights"] = [w for w in s["weights"] if w != M.ALPHA]
        _rejects(self, G1, "gate_alpha 'buffer' reads the layer's alpha tensor", spec=s)
        s = M.op_spec(G1)
        s["weights"] = [w for w in s["weights"] if w != M.BETA]
        _rejects(self, G1, "reads the layer's beta tensor", spec=s)
        s = M.op_spec(PLAIN)
        s["weights"] = s["weights"] + [M.BETA]
        _rejects(self, PLAIN, "gate tensors without residual_mode 'gated'", spec=s)

    def test_norm_weights_count_with_the_next_norm(self):
        s = M.op_spec(G1)
        s["weights"] = [w for w in s["weights"] if w != M.NEXT_WEIGHT]
        _rejects(self, G1, "exactly two norm weights", spec=s)
        op = M.op_params(G1)
        op.update(next_weight_fmt="", next_gain_center=0.0)
        _rejects(self, G1, "exactly one norm weight", op_params=op)

    def test_weightless_next_norm_has_no_offset(self):
        op = M.op_params(G1)
        op["next_weight_fmt"] = ""
        s = M.op_spec(G1)
        s["weights"] = [w for w in s["weights"] if w != M.NEXT_WEIGHT]
        _rejects(self, G1, "a weight-less next norm has no weight", spec=s, op_params=op)

    def test_no_gated_residual_per_head_or_with_fp8(self):
        s = M.op_spec(G1)
        for q in s["inputs"] + s["outputs"]:
            q["shape"] = "[2, 28, 128]"
        _rejects(self, G1, "a per-head norm ([rows, heads, head_dim]) with a fused residual add", spec=s)
        s = M.op_spec(G1)
        s["outputs"][0]["dtype"] = "fp8_e4m3fnuz"
        s["outputs"].append({"name": "normed_scale", "shape": "[2, 28]", "dtype": "fp32", "kind": "handoff"})
        op = dict(M.op_params(G1), out_fmt="fp8_e4m3fnuz", out_group=128, out_scale="fp32", out_max=240.0,
                  out_eps=1e-10, out_in_fmt="")
        _rejects(self, G1, "a gated residual with an fp8 output is not in this template", spec=s, op_params=op)

    def test_stream_ports_agree_and_add_mode_stays_bf16(self):
        s = M.op_spec(G1)
        s["outputs"][1]["dtype"] = "bf16"
        _rejects(self, G1, "differ in dtype", spec=s)
        s = M.op_spec(ADD)
        s["inputs"][1]["dtype"] = s["outputs"][1]["dtype"] = "fp32"
        _rejects(self, ADD, "a fused add over fp32 rows", spec=s)

    def test_stream_named_ports_are_residual_ports(self):
        s = M.op_spec(G2)
        s["inputs"][1]["name"], s["outputs"][0]["name"] = "stream", "new_stream_out"
        s["skeleton"] = {}
        r = P.derive(s, M.op_params(G2))
        self.assertFalse(r["ok"])                                  # 'stream' collides with the launcher
        s["inputs"][1]["name"] = "hidden_stream"
        r = P.derive(s, M.op_params(G2))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["RES_PORT"], r["params"]["RESOUT_PORT"]), ("hidden_stream", "new_stream_out"))

    def test_fill_drops_the_normed_lines_without_a_normed_output(self):
        src = P.template_source()
        out = P.fill(src, self.p(G2))
        ast.parse(out)
        self.assertIn(P.NORMED_ONLY, src)
        self.assertFalse([ln for ln in out.splitlines() if ln.rstrip().endswith(P.NORMED_ONLY)])
        calls = _io_calls(out)
        self.assertNotIn("normed", [c[1] for c in calls])
        self.assertIn(("publish", "new_residual"), calls)
        self.assertIn(("wait_all", "residual"), calls)
        out = P.fill(src, self.p(G1))
        self.assertIn(("publish", "normed"), _io_calls(out))

    def test_device_function_takes_the_gate_and_next_weight(self):
        tree = ast.parse(P.fill(P.template_source(), self.p(G1)))
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "stage_rmsnorm")
        args = [a.arg for a in fn.args.kwonlyargs]
        for a in ("next_weight", "gate_alpha", "gate_beta"):
            self.assertIn(a, args)

    def test_gated_estimate(self):
        r = P.derive(M.op_spec(G1), M.op_params(G1))
        w = r["params"]["WIDTH"]
        self.assertEqual(r["estimate"]["vgpr"], P.VGPR_BASE + P.VGPR_PER_ROW * w + P.VGPR_GATED_BASE
                         + P.VGPR_GATED_PER_ROW * w + P.VGPR_NEXT_PER_ROW * w)


class V3NormTest(unittest.TestCase):
    """The gain centre, the weight side, a weight-less norm and fp32 rows (with residual_mode stated)."""

    def test_gain_center_and_fp32_rows(self):
        p = P.derive(M.op_spec(F1), M.op_params(F1))["params"]
        self.assertEqual((p["GAIN_CENTER"], p["UNIT_OFFSET"], p["X_F32"], p["OUT_F32"], p["GATED"]),
                         (1.0, False, True, False, False))
        p = P.derive(M.op_spec(F2), M.op_params(F2))["params"]
        self.assertEqual((p["WEIGHT_FMT"], p["WEIGHT_PATH"], p["OUT_F32"], p["X_F32"]), ("", "", True, False))

    def test_weightless_per_head(self):
        p = P.derive(M.op_spec(F3), M.op_params(F3))["params"]
        self.assertEqual((p["PER_HEAD"], p["HEADS"], p["HEAD_DIM"], p["WEIGHT_FMT"]), (True, 16, 128, ""))
        self.assertEqual(P.skeleton_ports(p)["tasks"], 16)

    def test_weightless_needs_residual_mode(self):
        op = M.op_params(F2)
        del op["residual_mode"]
        _rejects(self, F2, "weight_fmt '' is not one of", op_params=op)

    def test_weightless_spec_must_not_list_a_weight(self):
        s = M.op_spec(F2)
        s["weights"] = [M.WEIGHT]
        _rejects(self, F2, "takes no norm weight", spec=s)

    def test_weightless_has_no_offset_or_weight_side(self):
        for kw in ({"gain_center": 1.0}, {"unit_offset": True}, {"input_scale": True}):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                _rejects(self, F2, "a weight-less norm (weight_fmt '') has no weight", op_params=dict(M.op_params(F2), **kw))
        _rejects(self, F2, "a weight-less norm has none", op_params=dict(M.op_params(F2), norm_fmt="bf16"))

    def test_unit_offset_and_gain_are_exclusive(self):
        _rejects(self, F1, "unit_offset and a non-zero gain_center", op_params=dict(M.op_params(F1), unit_offset=True))

    def test_input_scale_with_norm_rounding_is_out(self):
        _rejects(self, F1, "input_scale (the weight before the norm) with a norm_fmt",
                 op_params=dict(M.op_params(F1), input_scale=True, norm_fmt="bf16"))

    def test_fp8_from_fp32_rows_is_out(self):
        s = M.op_spec(QUANT)
        s["inputs"][0]["dtype"] = "fp32"
        _rejects(self, QUANT, "a fused add over fp32 rows", spec=s)
        s = M.op_spec(QUANT_C)
        s["inputs"][0]["dtype"] = "fp32"
        _rejects(self, QUANT_C, "an fp8 output from fp32 rows", spec=s)

    def test_other_dtypes_still_out(self):
        s = M.op_spec(F1)
        s["inputs"][0]["dtype"] = "fp16"
        _rejects(self, F1, "this template reads and writes bf16", spec=s)

    def test_pre_existing_shapes_keep_the_v3_keys_off(self):
        for name in [n for n in M.shape_names() if not M.op_params(n).get("residual_mode")]:
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                for k in V3_KEYS:
                    self.assertFalse(p[k], k)
                self.assertEqual(set(P.required_for(M.op_params(name), M.op_spec(name))),
                                 set(P.REQUIRED) | (set(P.QUANT_KEYS) if M.op_params(name).get("out_fmt") else set()))

    def test_the_bench_covers_the_v3_branches(self):
        foreign = M.shape_names(include_test_model=False)
        gated = [n for n in foreign if M.op_params(n).get("residual_mode") == "gated"]
        self.assertGreaterEqual(len(gated), 2)
        ops = {n: M.op_params(n) for n in gated}
        self.assertEqual({o["gate_shape"] for o in ops.values()}, set(P.GATE_SHAPES))
        self.assertEqual({o["gate_alpha"] == "buffer" for o in ops.values()}, {True, False})
        self.assertEqual({bool(o["weight_fmt"]) for o in ops.values()}, {True, False})
        self.assertEqual({o["gate_y_fmt"] for o in ops.values()}, set(P.FMTS))
        self.assertTrue(any(o["gain_center"] not in (0.0, 1.0) for o in ops.values()))
        self.assertTrue(any(o["input_scale"] for o in ops.values()))
        self.assertEqual({M.SHAPES[n].get("next", False) for n in gated}, {True, False})
        self.assertEqual({M._dt(M.SHAPES[n], "residual") for n in gated}, {"bf16", "fp32"})
        nxt = [n for n in gated if M.SHAPES[n].get("next")]
        self.assertEqual({M.op_params(n)["next_input_scale"] for n in nxt}, {True, False})
        v3 = [n for n in foreign if M.op_params(n).get("residual_mode")]
        self.assertTrue(any(M._dt(M.SHAPES[n], "x") == "fp32" for n in v3))
        self.assertTrue(any(M._dt(M.SHAPES[n], "normed") == "fp32" for n in v3))
        self.assertTrue(any(M.SHAPES[n].get("heads") and not M.op_params(n)["weight_fmt"] for n in v3))
        kinds = {(p, k) for n in gated for p, k in M.SHAPES[n]["kinds"].items()}
        for port in ("residual", "new_residual"):
            self.assertIn((port, "handoff"), kinds)

    def test_v3_tolerances(self):
        num = M.stage_spec(G1)["numerics"]
        self.assertLess(num["new_residual"]["tol"], 1e-4)          # an fp32 stream: fp32 steps only
        self.assertLess(num["normed"]["tol"], 0.01)
        self.assertGreater(M.stage_spec(G2)["numerics"]["new_residual"]["tol"], 2 * 2 * 2.0 ** -8)
        self.assertLess(M.stage_spec(F2)["numerics"]["normed"]["tol"], 1e-4)
        self.assertEqual(set(M.stage_spec(G2)["numerics"]), {"new_residual"})
        self.assertEqual(M.tol(G2), M.stage_spec(G2)["numerics"]["new_residual"])


class MuseTableTest(unittest.TestCase):
    """knowledge/backends/vllm/muse_fused_rmsnorm.json: resolve -> derive on the bench's v3 shapes."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "_rms_bt3", os.path.join(TDIR, "..", "..", "..", "skills", "layer-contract", "tools", "backend_table.py"))
        self.B = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.B)
        self.t = self.B.load("muse_fused_rmsnorm")

    def d(self, **kw):
        out = {"gfx": "gfx942", "call": "boundary", "norm_class": "MuseSpark1xRMSNormWithInputScale",
               "has_weight": True, "zero_centered_gamma": True, "gain_center": 1.0, "eps": 1e-6,
               "param_dtype": "bf16", "x_dtype": "bf16",
               "connection_class": "MuseSpark1xNormPreservingResidualConnection", "use_stream_gate": True,
               "channel_wise": True, "stream_dtype": "fp32", "hidden": 3584,
               "next_norm_class": "MuseSpark1xRMSNorm", "next_has_weight": True, "next_zero_centered_gamma": True,
               "next_gain_center": 1.0, "next_eps": 1e-5, "next_param_dtype": "bf16"}
        out.update(kw)
        return out

    def check(self, name, deploy):
        r = self.B.resolve(self.t, "rmsnorm", deploy)
        self.assertTrue(r["ok"], r)
        want = M.op_params(name)
        self.assertEqual({k: r["op_params"][k] for k in want}, want)
        got = P.derive(M.op_spec(name), r["op_params"])
        self.assertTrue(got["ok"], got["reasons"])

    def test_covers_required_and_conditional(self):
        o = self.t["ops"]["rmsnorm"]["op_params"]
        self.assertEqual([k for k in P.REQUIRED + P.NORM_KEYS + P.GATE_KEYS + P.NEXT_KEYS if k not in o], [])
        self.assertEqual(self.B.conditional_gaps(P.CONDITIONAL_REQUIRED, o), [])
        self.assertEqual(self.B.validate(self.t), [])

    def test_boundary(self):
        self.check(G1, self.d())

    def test_stream_only_fallback(self):
        self.check(G2, self.d(call="gated", norm_class="MuseSpark1xRMSNorm", has_weight=False, gain_center=1.0,
                              param_dtype="", eps=1e-5, channel_wise=False, stream_dtype="bf16", hidden=2048,
                              contiguous=False))

    def test_constant_alpha_two_kernel_boundary(self):
        self.check(G3, self.d(norm_class="MuseSpark1xRMSNorm", gain_center=0.25, param_dtype="fp32", eps=1e-5,
                              use_stream_gate=False, stream_dtype="bf16", hidden=1024,
                              next_norm_class="MuseSpark1xRMSNormWithInputScale", next_zero_centered_gamma=False,
                              next_gain_center=1.0, next_eps=1e-6, next_param_dtype="fp32"))

    def test_plain_norms(self):
        self.check(F1, self.d(call="norm", norm_class="MuseSpark1xRMSNorm", eps=1e-5, x_dtype="fp32"))
        self.check(F2, self.d(call="norm", norm_class="MuseSpark1xRMSNorm", has_weight=False,
                              zero_centered_gamma=False, param_dtype="", eps=1e-5))
        self.check(F3, self.d(call="norm", norm_class="MuseSpark1xRMSNorm", has_weight=False,
                              zero_centered_gamma=False, param_dtype="", eps=1e-5))

    def test_gain_needs_zero_centered_gamma_and_a_weight(self):
        r = self.B.resolve(self.t, "rmsnorm", self.d(call="norm", norm_class="MuseSpark1xRMSNorm",
                                                     zero_centered_gamma=False))
        self.assertEqual(r["op_params"]["gain_center"], 0.0)
        r = self.B.resolve(self.t, "rmsnorm", self.d(call="norm", norm_class="MuseSpark1xRMSNorm", has_weight=False,
                                                     param_dtype=""))
        self.assertEqual((r["op_params"]["gain_center"], r["op_params"]["weight_fmt"]), (0.0, ""))

    def test_out_of_scope(self):
        for kw in ({"call": "fused"}, {"var_override": True}, {"x_dtype": "fp16"},
                   {"connection_class": "MuseSpark1xResidualConnection"}, {"coefficients_ready": False},
                   {"use_stream_gate": None}, {"stream_dtype": "fp16"}, {"same_shape": False},
                   {"flashinfer": True}, {"next_eps": None}, {"call": "gated", "residual_arg": True},
                   {"call": "norm", "residual_arg": True},
                   {"next_var_override": True}, {"next_param_dtype": "fp16"},
                   {"gfx": "gfx90a"}, {"param_dtype": "fp16"}):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                self.assertFalse(self.B.resolve(self.t, "rmsnorm", self.d(**kw))["ok"])

    def test_forward_native_add_is_the_templates_fused_add(self):
        r = self.B.resolve(self.t, "rmsnorm", self.d(call="norm", norm_class="MuseSpark1xRMSNorm", residual_arg=True))
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["op_params"]["residual_mode"], r["op_params"]["sum_fmt"], r["op_params"]["norm_fmt"]),
                         ("add", "", ""))
        s = M.op_spec(ADD)
        got = P.derive(s, r["op_params"])
        self.assertTrue(got["ok"], got["reasons"])
        self.assertEqual((got["params"]["GAIN_CENTER"], got["params"]["SUM_FMT"]), (1.0, ""))

    def test_the_ir_table_is_unchanged(self):
        o = self.B.load("ir_rms_norm")["ops"]["rmsnorm"]["op_params"]
        self.assertEqual(set(o), set(P.REQUIRED))


if __name__ == "__main__":
    unittest.main()
