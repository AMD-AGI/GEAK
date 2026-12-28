"""router_topk template: parameter derivation, rejections and the source fill (CPU, stdlib only)."""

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

BIAS = "sig_bias_e256_k8"
SOFT = "softmax_e128_k8_bf16logits_w2"
GRP = "grouped_top2_sig_e64_f32w_w3"
GMAX = "grouped_max_softmax_e160_norenorm_w2"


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
                tab = M.op_params(name).get("selection") == "table"
                # V-A2: the table selection's parameters exist only with it
                # (and the zero-sum guard's only when it is on)
                guard = M.op_params(name).get("renorm_guard") == "nonpos_one"
                self.assertEqual(set(p), set(P.ORDER) | (set(P.TABLE_ORDER) if tab else set())
                                 | ({"RENORM_GUARD"} if guard else set()))
                # v4 (U4): a row's GEMV over ceil(experts / SLICE_EXPERTS) tasks (V-A2: the table's k
                # experts for the table selection)
                n = p["TOPK"] if tab else p["N_EXPERTS"]
                self.assertEqual(e["tasks"], p["WIDTH"] * -(-n // P.slice_experts()))
                self.assertEqual(e["slices"], -(-n // P.slice_experts()))
                self.assertEqual(e["workspace_bytes"], 4 * p["WIDTH"] * (n + 1))
                self.assertEqual(e["lds_bytes"], P.lds_bytes(p))
                self.assertEqual(e["scratch_bytes"], 0)

    def test_the_bench_has_shapes_beyond_the_development_model(self):
        self.assertGreaterEqual(len(M.shape_names(include_test_model=False)), 2)

    def test_shapes_and_ports_come_from_the_spec_and_switches_from_op_params(self):
        p = P.derive(M.op_spec(GRP), M.op_params(GRP))["params"]
        self.assertEqual((p["WIDTH"], p["HIDDEN"], p["TOPK"], p["N_EXPERTS"]), (3, 1536, 6, 64))
        self.assertEqual((p["X_PORT"], p["W_PORT"], p["ID_PORT"]), ("x", "topk_weights", "topk_ids"))
        self.assertEqual((p["GROUPED"], p["N_GROUP"], p["TOPK_GROUP"], p["GROUP_SCORE"]), (True, 8, 3, "top2_sum"))
        self.assertEqual((p["WEIGHT_FMT"], p["BIAS_FMT"], p["ROUTED_SCALE"]), ("fp32", "bf16", 2.5))
        self.assertEqual((p["GATE_PATH"], p["BIAS_PATH"]), (M.GATE, M.BIAS))

    def test_outputs_are_told_apart_by_dtype(self):
        s = M.op_spec(BIAS)
        s["outputs"] = s["outputs"][::-1]
        p = P.derive(s, M.op_params(BIAS))["params"]
        self.assertEqual((p["W_PORT"], p["ID_PORT"]), ("topk_weights", "topk_ids"))

    def test_one_group_or_every_group_kept_is_the_plain_top_k(self):
        for ng, tg in ((1, 1), (8, 8), (0, 0)):
            with self.subTest(n_group=ng, topk_group=tg):
                op = M.op_params(GRP)
                op.update(n_group=ng, topk_group=tg, group_score="top2_sum")
                p = P.derive(M.op_spec(GRP), op)["params"]
                self.assertEqual((p["GROUPED"], p["N_GROUP"], p["TOPK_GROUP"], p["GROUP_SCORE"]),
                                 (False, 1, 1, ""))

    def test_no_bias_takes_the_gate_alone(self):
        p = P.derive(M.op_spec(SOFT), M.op_params(SOFT))["params"]
        self.assertEqual((p["BIAS_FMT"], p["BIAS_PATH"]), ("", ""))

    def test_port_kinds_come_from_the_skeleton(self):
        sk = {"inputs": {"x": {"kind": "layer_input"}},
              "outputs": {"topk_weights": {"kind": "layer_output"}, "topk_ids": {"kind": "layer_output"}}}
        p = P.derive(_spec(BIAS, **sk), M.op_params(BIAS))["params"]
        self.assertEqual((p["X_HANDOFF"], p["W_HANDOFF"], p["ID_HANDOFF"]), (False, False, False))
        p = P.derive(M.op_spec(BIAS), M.op_params(BIAS))["params"]
        self.assertEqual((p["X_HANDOFF"], p["W_HANDOFF"], p["ID_HANDOFF"]), (True, True, True))

    def test_the_skeleton_sets_threads(self):
        r = P.derive(_spec(BIAS, threads=512), M.op_params(BIAS))
        self.assertEqual(r["params"]["THREADS"], 512)

    def _rejects(self, name, why, *, spec=None, op_params=None):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name))
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_every_backend_fact_is_required(self):
        for key in P.REQUIRED:
            with self.subTest(missing=key):
                op = M.op_params(BIAS)
                del op[key]
                self._rejects(BIAS, repr(key), op_params=op)

    def test_unknown_switch_values(self):
        for key, bad in (("scoring", "relu"), ("logits_fmt", "fp16"), ("weight_fmt", "fp8"),
                         ("bias_fmt", "fp16"), ("tie_break", "random"), ("id_order", "expert_desc"),
                         ("unbias", "fp64_sub"), ("weight_out_fmt", "fp16")):
            with self.subTest(key=key):
                op = M.op_params(BIAS)
                op[key] = bad
                self._rejects(BIAS, f"{key} {bad!r} is not one of", op_params=op)

    def test_weight_out_fmt_is_the_output_dtype(self):
        op = M.op_params(BIAS)
        op["weight_out_fmt"] = "bf16"
        self._rejects(BIAS, "weight_out_fmt 'bf16' but the weights output topk_weights is fp32", op_params=op)
        p = P.derive(M.op_spec(SOFT), M.op_params(SOFT))["params"]
        self.assertEqual(p["W_OUT_FMT"], "bf16")

    def test_unbias_needs_a_bias(self):
        op = M.op_params(SOFT)
        op["unbias"] = "fp32_sub"
        self._rejects(SOFT, "without a bias", op_params=op)

    def test_renorm_eps_not_negative(self):
        op = M.op_params(BIAS)
        op["renorm_eps"] = -1e-6
        self._rejects(BIAS, "renorm_eps -1e-06 is negative", op_params=op)

    def test_unknown_group_score(self):
        op = M.op_params(GRP)
        op["group_score"] = "sum"
        self._rejects(GRP, "group_score 'sum'", op_params=op)

    def test_groups_must_divide_the_experts(self):
        op = M.op_params(GRP)
        op.update(n_group=6, topk_group=3)
        self._rejects(GRP, "not a multiple of n_group 6", op_params=op)

    def test_top2_needs_two_per_group(self):
        op = M.op_params(GRP)
        op.update(n_group=64, topk_group=8)
        self._rejects(GRP, "needs 2 experts per group", op_params=op)

    def test_too_many_groups(self):
        s = M.op_spec(GMAX)
        op = M.op_params(GMAX)
        op.update(n_experts=160, n_group=80, topk_group=3)
        self._rejects(GMAX, "over 64", spec=s, op_params=op)

    def test_top_k_over_the_kept_groups(self):
        op = M.op_params(GRP)
        op.update(n_group=16, topk_group=1)
        self._rejects(GRP, "top-k 6 is over the 1 kept groups x 4 experts", op_params=op)

    def test_too_many_experts(self):
        op = M.op_params(BIAS)
        op["n_experts"] = 520
        self._rejects(BIAS, "outside 1..512", op_params=op)

    def test_top_k_over_the_experts(self):
        op = M.op_params(BIAS)
        op["n_experts"] = 4
        self._rejects(BIAS, "top-k 8 is outside", op_params=op)

    def test_hidden_must_fill_whole_loads(self):
        s = M.op_spec(BIAS)
        s["inputs"][0]["shape"] = "[1, 4000]"
        self._rejects(BIAS, "not a positive multiple of 512", spec=s)
        s = M.op_spec(GRP)
        s["inputs"][0]["shape"] = "[3, 1600]"
        self._rejects(GRP, "not a positive multiple of 256", spec=s)

    def test_symbolic_hidden_is_out(self):
        s = M.op_spec(BIAS)
        s["inputs"][0]["shape"] = "[w, H]"
        self._rejects(BIAS, "constant hidden", spec=s)

    def test_mismatched_outputs(self):
        s = M.op_spec(BIAS)
        s["outputs"][1]["shape"] = "[1, 6]"
        self._rejects(BIAS, "one [rows, k]", spec=s)

    def test_output_dtypes(self):
        s = M.op_spec(BIAS)
        s["outputs"][1]["dtype"] = "int64"
        self._rejects(BIAS, "an int32 ids output", spec=s)

    def test_input_not_bf16(self):
        s = M.op_spec(BIAS)
        s["inputs"][0]["dtype"] = "fp16"
        self._rejects(BIAS, "this template reads bf16 rows", spec=s)

    def test_bias_needs_its_weight(self):
        s = M.op_spec(BIAS)
        s["weights"] = s["weights"][:1]
        self._rejects(BIAS, "the gate weight and the score-correction bias", spec=s)
        s = M.op_spec(SOFT)
        s["weights"] = s["weights"] + ["gate.bias"]
        self._rejects(SOFT, "the gate weight alone", spec=s)

    def test_port_name_shadowing_the_code(self):
        s = M.op_spec(BIAS)
        s["inputs"][0]["name"] = "gate_weight"
        self._rejects(BIAS, "collides with a name", spec=s)

    def test_routed_scale_positive(self):
        op = M.op_params(BIAS)
        op["routed_scale"] = 0.0
        self._rejects(BIAS, "routed_scale 0.0 is not positive", op_params=op)

    def test_over_the_skeleton_vgpr_budget(self):
        self._rejects(BIAS, "over the skeleton's budget", spec=_spec(BIAS, budget={"vgpr": 40}))

    def test_over_the_lds_budget(self):
        self._rejects(BIAS, "LDS bytes", spec=_spec(BIAS, budget={"lds_bytes": 4096}))

    def test_threads_not_a_wave_multiple(self):
        self._rejects(BIAS, "THREADS 96", spec=_spec(BIAS, threads=96))


class PortsTest(unittest.TestCase):
    def test_x_by_16_columns_outputs_by_row_slices_per_row(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                sp = P.skeleton_ports(p)
                spec = M.op_spec(name)
                tab = M.op_params(name).get("selection") == "table"
                self.assertEqual(set(sp["inputs"]), {"x", M.TID} if tab else {"x"})
                if tab:
                    t = sp["inputs"][M.TID]
                    self.assertEqual((t["unit"], t["tiles"], t["kind"]),
                                     ({"dim": 0, "size": 1}, p["WIDTH"], spec["inputs"][1]["kind"]))
                self.assertEqual(set(sp["outputs"]), {"topk_weights", "topk_ids"})
                x = sp["inputs"]["x"]
                self.assertEqual((x["unit"], x["tiles"], x["kind"]),
                                 ({"dim": 1, "size": 16}, p["HIDDEN"] // 16, spec["inputs"][0]["kind"]))
                for o in spec["outputs"]:
                    got = sp["outputs"][o["name"]]
                    self.assertEqual((got["unit"], got["tiles"], got["kind"]),
                                     ({"dim": 0, "size": 1}, p["WIDTH"], o["kind"]))
                self.assertEqual(sp["tasks"], p["WIDTH"] * P.slices(p))
                self.assertEqual(sp["tasks"], P.derive(M.op_spec(name), M.op_params(name))["estimate"]["tasks"])

    def test_the_bench_covers_every_port_kind(self):
        kinds = {(n, k) for s in M.SHAPES.values() for n, k in s["kinds"].items()}
        for port in ("x", "topk_weights", "topk_ids"):
            self.assertIn((port, "handoff"), kinds)
        self.assertIn(("x", "layer_input"), kinds)
        self.assertIn(("topk_weights", "layer_output"), kinds)
        self.assertIn(("topk_ids", "layer_output"), kinds)

    def test_the_bench_covers_every_switch(self):
        ops = [s["op_params"] for s in M.SHAPES.values()]
        for key, values in (("scoring", P.SCORINGS), ("logits_fmt", P.LOGITS_FMTS), ("weight_fmt", P.WEIGHT_FMTS),
                            ("bias_fmt", P.BIAS_FMTS), ("group_score", P.GROUP_SCORES),
                            ("renormalize", (True, False)), ("tie_break", P.TIE_BREAKS),
                            ("id_order", P.ID_ORDERS), ("unbias", P.UNBIASES),
                            ("weight_out_fmt", P.W_OUT_FMTS)):
            with self.subTest(key=key):
                self.assertEqual(set(values) - {o[key] for o in ops}, set())
        self.assertTrue(any(o["routed_scale"] != 1.0 for o in ops))
        self.assertTrue(any(o["renorm_eps"] for o in ops))
        self.assertTrue(any(s["dup_pairs"] for s in M.SHAPES.values()), "no shape has exact ties")
        self.assertTrue({s["op_params"]["tie_break"] for s in M.SHAPES.values() if s["dup_pairs"]} >= set(P.TIE_BREAKS),
                        "exact ties are not exercised under every tie-break")


class FillTest(unittest.TestCase):
    def setUp(self):
        self.src = P.template_source()
        self.params = P.derive(M.op_spec(GRP), M.op_params(GRP))["params"]

    def test_the_template_carries_a_parameter_block(self):
        self.assertIsNotNone(P.BLOCK_RE.search(self.src))

    def test_the_template_block_has_every_parameter_and_no_bench_shape(self):
        ns = {}
        exec(P.BLOCK_RE.search(self.src).group(0), ns)
        self.assertEqual(set(P.ORDER) - set(ns), set())
        for name in M.shape_names():
            s = M.SHAPES[name]
            self.assertNotEqual(ns["HIDDEN"], s["hidden"], f"the placeholder hidden is bench shape {name}'s")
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
        self.assertIn("HIDDEN = 1536", out)
        self.assertIn("GROUP_SCORE = 'top2_sum'", out)

    def test_fill_renames_the_ports_to_the_stage_ports(self):
        p = copy.deepcopy(self.params)
        p.update(X_PORT="normed", W_PORT="route_w", ID_PORT="route_ids")
        out = P.fill(self.src, p)
        tree = ast.parse(out)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "stage_router_topk")
        args = [a.arg for a in fn.args.kwonlyargs]
        self.assertEqual(args[:7], ["tid", "bid", "n_blocks", "normed", "gate_weight", "route_w", "route_ids"])
        # V-A2: a top-k stage keeps the table selection's token-id argument unused (defaulted), nothing else
        self.assertNotIn("port_", out.split("# --- end of parameters")[1].replace("port_tid", ""))
        self.assertNotIn('io.wait_all("port_tid"', out)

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
        out = P.fill(self.src, self.params, device_fn="stage_mlp_router")
        tree = ast.parse(out)
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("stage_mlp_router", names)
        self.assertNotIn("stage_router_topk", out)

    def test_fill_is_idempotent_on_its_own_output(self):
        once = P.fill(self.src, self.params)
        p2 = copy.deepcopy(self.params)
        p2["ROUTED_SCALE"] = 1.5
        self.assertIn("ROUTED_SCALE = 1.5", P.fill(once, p2))

    def test_source_without_a_block_is_refused(self):
        with self.assertRaises(ValueError):
            P.fill("def stage_router_topk():\n    pass\n", self.params)


class ToleranceTest(unittest.TestCase):
    def test_every_output_has_numerics(self):
        for name in M.shape_names():
            st = M.stage_spec(name)
            self.assertEqual(set(st["numerics"]), {o["name"] for o in st["outputs"]})
            for o in st["outputs"]:
                self.assertEqual(o["tol"], st["numerics"][o["name"]]["tol"])

    def test_ids_are_exact(self):
        for name in M.shape_names():
            self.assertEqual(M._numerics(name)["topk_ids"].get("max_abs"), 0.0)

    def test_bf16_logits_drop_the_dot_term(self):
        """Both sides score the same bf16 logits (near-boundary rows are redrawn), so the gate dot does
        not widen the weights' tolerance."""
        self.assertFalse(any("gate logit" in d for d in M.tol(SOFT)["derivation"]))
        self.assertTrue(any("gate logit" in d for d in M.tol(BIAS)["derivation"]))

    def test_a_bf16_weights_output_allows_one_bf16_ulp(self):
        self.assertTrue(any("stored weight rounded to bf16" in d for d in M.tol(SOFT)["derivation"]))
        self.assertGreaterEqual(M.tol(SOFT)["tol"], 2.0 ** -7)
        self.assertLess(M.tol(BIAS)["tol"], 1e-4)


NOAUX = "noaux_grouped_sig_bf16bias_e256_k8_h7168_w2"
SMR = "softmax_renorm_e128_k8_h4096_scoredesc"


def _bt():
    path = os.path.normpath(os.path.join(TDIR, "..", "..", "..", "skills", "layer-contract", "tools", "backend_table.py"))
    spec = importlib.util.spec_from_file_location("_router_bt", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class V7Test(unittest.TestCase):
    """V7: the grouped noaux_tc-style and the softmax-renormalised foreign shapes, the table mapping."""

    def test_the_grouped_shape_is_a_biased_grouped_router(self):
        p = P.derive(M.op_spec(NOAUX), M.op_params(NOAUX))["params"]
        self.assertEqual((p["HIDDEN"], p["N_EXPERTS"], p["TOPK"], p["WIDTH"]), (7168, 256, 8, 2))
        self.assertEqual((p["SCORING"], p["LOGITS_FMT"], p["BIAS_FMT"], p["UNBIAS"]), ("sigmoid", "bf16", "bf16", "fp32_sub"))
        self.assertEqual((p["GROUPED"], p["N_GROUP"], p["TOPK_GROUP"], p["GROUP_SCORE"]), (True, 8, 4, "top2_sum"))
        self.assertEqual((p["RENORMALIZE"], p["RENORM_EPS"], p["ROUTED_SCALE"]), (True, 0.0, 2.5))
        self.assertEqual((p["TIE_BREAK"], p["ID_ORDER"], p["W_OUT_FMT"]), ("lower_id", "expert_asc", "fp32"))
        self.assertEqual(M.SHAPES[NOAUX]["dup_pairs"], 0, "the bench must not certify aiter's tied order")

    def test_the_softmax_shape_writes_picks_in_score_order(self):
        p = P.derive(M.op_spec(SMR), M.op_params(SMR))["params"]
        self.assertEqual((p["HIDDEN"], p["N_EXPERTS"], p["TOPK"]), (4096, 128, 8))
        self.assertEqual((p["SCORING"], p["LOGITS_FMT"], p["GROUPED"], p["BIAS_FMT"]), ("softmax", "bf16", False, ""))
        self.assertEqual((p["TIE_BREAK"], p["ID_ORDER"], p["W_OUT_FMT"], p["RENORM_EPS"]),
                         ("lower_id", "score_desc", "fp32", 0.0))
        self.assertFalse(p["X_HANDOFF"])
        self.assertGreater(M.SHAPES[SMR]["dup_pairs"], 0, "exact ties must test lower_id")

    def test_both_new_shapes_are_foreign(self):
        self.assertIn(NOAUX, M.shape_names(include_test_model=False))
        self.assertIn(SMR, M.shape_names(include_test_model=False))

    def test_a_router_over_512_experts_is_rejected_not_extended(self):
        for e in (513, 1024):
            with self.subTest(n_experts=e):
                op = M.op_params(NOAUX)
                op["n_experts"] = e
                r = P.derive(M.op_spec(NOAUX), op)
                self.assertFalse(r["ok"])
                self.assertTrue(any("outside 1..512" in x for x in r["reasons"]), r["reasons"])
        self.assertEqual(P.MAX_EPL, 8)

    def _resolve(self, table, **kw):
        B = _bt()
        if not os.path.isfile(B.path("vllm", table)):
            self.skipTest(f"no {table} table")
        return B, B.resolve(B.load(table), "router_topk", kw)

    def test_the_new_tables_map_the_grouped_routing_to_the_bench_shape(self):
        for table in ("aiter_fp8_block_moe", "unquantized_moe"):
            with self.subTest(table=table):
                _, r = self._resolve(table, scoring_func="sigmoid", renormalize=True, use_grouped_topk=True,
                                     correction_bias=True, num_expert_group=8, topk_group=4, topk=8,
                                     n_experts=256, logits_dtype="bf16", gate_weight_dtype="bf16",
                                     routed_scaling_factor=2.5, apply_routed_scale_to_output=False,
                                     use_aiter=True, gfx="gfx942", tokens=2)
                self.assertTrue(r["ok"], r)
                self.assertEqual(r["op_params"], M.op_params(NOAUX))

    def test_the_new_tables_map_softmax_routing_to_the_bench_shape(self):
        for table in ("aiter_fp8_block_moe", "unquantized_moe"):
            for aiter in (True, False):
                with self.subTest(table=table, aiter=aiter):
                    _, r = self._resolve(table, scoring_func="softmax", renormalize=True, use_grouped_topk=False,
                                         topk=8, n_experts=128, logits_dtype="bf16", gate_weight_dtype="bf16",
                                         use_aiter=aiter, gfx="gfx942", tokens=1)
                    self.assertTrue(r["ok"], r)
                    self.assertEqual(r["op_params"], M.op_params(SMR))

    def test_the_new_tables_refuse_what_they_did_not_read(self):
        base = dict(scoring_func="sigmoid", renormalize=True, use_grouped_topk=True, correction_bias=True,
                    num_expert_group=8, topk_group=4, topk=8, n_experts=256, logits_dtype="bf16",
                    gate_weight_dtype="bf16", routed_scaling_factor=2.5, apply_routed_scale_to_output=False,
                    use_aiter=True, gfx="gfx942", tokens=2)
        for kw in ({"use_aiter": False},                         # torch grouped_topk: unsorted ids
                   {"num_expert_group": 4},                      # another aiter grouped kernel
                   {"apply_routed_scale_to_output": None},       # who applies the scale is unknown
                   {"tokens": 20000},                            # moe_fused_gate
                   {"fused_shared_experts": True},
                   {"scoring_func": "softmax", "correction_bias": False}):   # softmax with real groups
            with self.subTest(kw=kw):
                _, r = self._resolve("aiter_fp8_block_moe", **dict(base, **kw))
                self.assertFalse(r["ok"], kw)
        soft = dict(scoring_func="softmax", renormalize=True, use_grouped_topk=False, topk=8, n_experts=128,
                    logits_dtype="bf16", gate_weight_dtype="bf16", use_aiter=True, gfx="gfx942", tokens=1)
        for kw in ({"tokens": 5000}, {"gfx": "gfx1250"}, {"routed_scaling_factor": 2.0}):
            with self.subTest(kw=kw):
                _, r = self._resolve("unquantized_moe", **dict(soft, **kw))
                self.assertFalse(r["ok"], kw)

    def test_the_w4a16_table_maps_its_grouped_path_but_keeps_it_out_of_scope(self):
        B, r = self._resolve("aiter_w4a16_moe", routing_method="DeepSeekV3", topk=8, n_experts=256,
                             logits_dtype="fp32", gate_weight_dtype="bf16", correction_bias=True, tokens=1,
                             num_expert_group=8, topk_group=4)
        self.assertFalse(r["ok"])
        self.assertTrue(any("exact tie" in w for w in r["out_of_scope"]), r["out_of_scope"])
        p = r["op_params"]
        self.assertEqual((p["tie_break"], p["id_order"], p["unbias"], p["group_score"], p["n_group"]),
                         ("lower_id", "score_desc", "", "top2_sum", 8))
        _, flat = self._resolve("aiter_w4a16_moe", routing_method="DeepSeekV3", topk=8, n_experts=256,
                                logits_dtype="fp32", gate_weight_dtype="bf16", correction_bias=True, tokens=1)
        self.assertTrue(flat["ok"], flat)
        self.assertEqual((flat["op_params"]["tie_break"], flat["op_params"]["id_order"]), ("higher_id", "expert_asc"))


X3 = "fp32gate_bf16x3_sig_selbias_eps_e256_k8_h8192_w2"
LM = "softmax_logitmul_selbias_bigeps_e64_k4_h2048_w3"


class V12Test(unittest.TestCase):
    """V12: the fp32-exact bf16x3 logits, an unfolded logit multiplier, + division eps, a selection-only
    bias with unbiased weights (sigmoid and softmax), and the post_norm_moe table."""

    def _rejects(self, name, why, op_params):
        r = P.derive(M.op_spec(name), op_params)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_the_bf16x3_shape(self):
        p = P.derive(M.op_spec(X3), M.op_params(X3))["params"]
        self.assertEqual((p["HIDDEN"], p["N_EXPERTS"], p["TOPK"], p["WIDTH"]), (8192, 256, 8, 2))
        self.assertEqual((p["SCORING"], p["LOGITS_FMT"], p["WEIGHT_FMT"], p["LOGIT_MUL"]), ("sigmoid", "bf16x3", "fp32", 1.0))
        self.assertEqual((p["BIAS_FMT"], p["UNBIAS"], p["RENORMALIZE"], p["RENORM_EPS"], p["ROUTED_SCALE"]),
                         ("fp32", "", True, 1e-15, 2.5))
        self.assertEqual((p["TIE_BREAK"], p["ID_ORDER"], p["W_OUT_FMT"], p["GROUPED"]), ("lower_id", "score_desc", "fp32", False))

    def test_the_multiplier_shape(self):
        p = P.derive(M.op_spec(LM), M.op_params(LM))["params"]
        self.assertEqual((p["SCORING"], p["LOGITS_FMT"], p["WEIGHT_FMT"], p["LOGIT_MUL"]), ("softmax", "", "bf16", 0.5))
        self.assertEqual((p["BIAS_FMT"], p["UNBIAS"], p["RENORM_EPS"], p["ROUTED_SCALE"]), ("fp32", "", 0.01, 1.5))
        self.assertFalse(p["X_HANDOFF"])
        self.assertIn("LOGIT_MUL = 0.5", P.render(p))

    def test_both_v12_shapes_are_foreign_and_tie_exercised(self):
        for name in (X3, LM):
            self.assertIn(name, M.shape_names(include_test_model=False))
            self.assertGreater(M.SHAPES[name]["dup_pairs"], 0)

    def test_bf16x3_needs_an_fp32_gate(self):
        op = M.op_params(X3)
        op["weight_fmt"] = "bf16"
        s = M.op_spec(X3)
        r = P.derive(s, op)
        self.assertFalse(r["ok"])
        self.assertTrue(any("splits an fp32 gate weight" in x for x in r["reasons"]), r["reasons"])

    def test_logit_mul_values(self):
        for v, why in ((0.0, "positive finite"), (-1.0, "positive finite"), ("x", "not a number"),
                       (float("inf"), "positive finite")):
            with self.subTest(v=v):
                op = M.op_params(LM)
                op["logit_mul"] = v
                self._rejects(LM, why, op)
        op = M.op_params(SOFT)
        op["logit_mul"] = 0.5
        self._rejects(SOFT, "logit_mul with bf16 logits", op)

    def test_logit_mul_is_optional_and_off_by_default(self):
        self.assertNotIn("logit_mul", P.REQUIRED)
        self.assertEqual(P.required_for(M.op_params(X3)), P.REQUIRED)
        self.assertEqual(P.OFF_VALUES["LOGIT_MUL"], [1.0])
        for name in (BIAS, SOFT, GRP, GMAX, NOAUX, SMR):
            with self.subTest(shape=name):
                self.assertNotIn("logit_mul", M.op_params(name))
                self.assertEqual(P.derive(M.op_spec(name), M.op_params(name))["params"]["LOGIT_MUL"], 1.0)

    def test_the_kernel_rounds_logits_only_for_bf16(self):
        src = P.template_source()
        self.assertIn('if fmt != "bf16":', src)
        self.assertIn("LOGIT_MUL", src.split("# --- end of parameters")[1])

    def test_bf16x3_tolerance_is_the_fp32_dot(self):
        d = M.tol(X3)["derivation"]
        self.assertTrue(any("gate logit" in x for x in d), d)
        self.assertFalse(any("bf16 logit rounding" in x for x in d), d)
        d = M.tol(SOFT)["derivation"]
        self.assertTrue(any("bf16 logit rounding" in x for x in d), d)

    def _router(self, **kw):
        B = _bt()
        if not os.path.isfile(B.path("vllm", "post_norm_moe")):
            self.skipTest("no post_norm_moe table")
        d = dict(gfx="gfx950", tokens=16, topk=8, n_experts=256, hidden=8192, gate_weight_dtype="fp32",
                 route_scale=2.5, output_multiplier=0.25)
        d.update(kw)
        return B.resolve(B.load("post_norm_moe"), "router_topk", d)

    def test_the_post_norm_table_maps_to_the_bf16x3_shape(self):
        r = self._router()
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"], M.op_params(X3))

    def test_the_post_norm_table_logit_and_multiplier_rules(self):
        self.assertEqual(self._router(tokens=2)["op_params"]["logits_fmt"], "")
        self.assertEqual(self._router(gfx="gfx942")["op_params"]["logits_fmt"], "")
        self.assertEqual(self._router(hidden=6144)["op_params"]["logits_fmt"], "")
        r = self._router(multiplier_folded=False)
        self.assertEqual(r["op_params"]["logit_mul"], 0.25)
        self.assertEqual(self._router(multiplier_folded=False, output_multiplier=None)["op_params"]["logit_mul"], 1.0)
        r = self._router(division_eps=None, score_normalization="softmax", tokens=3, gfx="gfx942",
                         multiplier_folded=False, output_multiplier=0.5, route_scale=1.5, n_experts=64, topk=4,
                         hidden=2048, gate_weight_dtype="bf16")
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["op_params"]["renorm_eps"], r["op_params"]["scoring"], r["op_params"]["logit_mul"]),
                         (0.0, "softmax", 0.5))

    def test_the_post_norm_table_refuses_what_it_did_not_read(self):
        for kw in ({"score_normalization": "sqrtsoftplus"}, {"router_on_cuda": False}, {"hidden_dtype": "fp32"},
                   {"gfx": "gfx1250"}):
            with self.subTest(kw=kw):
                self.assertFalse(self._router(**kw)["ok"])

    def test_resolved_params_derive(self):
        r = self._router()
        got = P.derive(M.op_spec(X3), r["op_params"], gfx="gfx950")
        self.assertTrue(got["ok"], got["reasons"])


class U4SplitTest(unittest.TestCase):
    """v4 (U4): the GEMV of a row is split over expert slices; the last slice to finish routes the row."""

    def setUp(self):
        self.src = P.template_source()

    def _const(self, name):
        for n in ast.parse(self.src).body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == name:
                return n.value
        raise KeyError(name)

    def test_slice_experts_is_read_from_the_stage_source(self):
        self.assertEqual(P.slice_experts(), ast.literal_eval(self._const("SLICE_EXPERTS")))
        se = P.slice_experts()
        self.assertTrue(1 <= se <= 64 and se & (se - 1) == 0, "a power of 2 up to a wave (the reduce-scatter)")

    def test_tasks_cover_every_expert_of_every_row(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                # the logits a row needs: every expert's, or the table's k (V-A2)
                n = p["TOPK"] if P.table(p) else p["N_EXPERTS"]
                self.assertEqual(P.nslot(p), n)
                self.assertGreaterEqual(P.slices(p) * P.slice_experts(), n)
                self.assertLess((P.slices(p) - 1) * P.slice_experts(), n)
                self.assertEqual(P.tasks(p), p["WIDTH"] * P.slices(p))

    def test_more_than_one_task_per_decode_row(self):
        p = P.derive(M.op_spec(BIAS), M.op_params(BIAS))["params"]
        self.assertEqual(p["WIDTH"], 1)
        self.assertGreater(P.derive(M.op_spec(BIAS), M.op_params(BIAS))["estimate"]["tasks"], 1)

    def test_the_lds_estimate_follows_the_threads(self):
        p = P.derive(M.op_spec(GRP), M.op_params(GRP))["params"]
        p512 = P.derive(_spec(GRP, threads=512), M.op_params(GRP))["params"]
        se = P.slice_experts()
        self.assertEqual(P.lds_bytes(p512) - P.lds_bytes(p), 4 * 4 * se)
        self.assertEqual(P.lds_bytes(p), 2 * p["HIDDEN"] + 4 * 4 * se + 4 * 64)   # grouped: 64 x EPL scores

    def test_the_bias_stays_optional_after_fill(self):
        # skeleton_fused.bind passes an optional stage argument when slot_args returns it
        for name, has_bias in ((BIAS, True), (SOFT, False)):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                out = P.fill(self.src, p, device_fn="stage_router")
                fn = next(n for n in ast.parse(out).body if isinstance(n, ast.FunctionDef) and n.name == "stage_router")
                dflt = {a.arg: d is not None for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults)}
                self.assertFalse(dflt["ws"])
                self.assertTrue(dflt["bias"])
                self.assertEqual(P.fill(out, p), out)

    def test_mk_stage_hands_the_workspace_to_the_slot(self):
        with open(os.path.join(TDIR, "mk_stage.py")) as fh:
            src = fh.read()
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "slot_args")
        self.assertIn('"ws"', ast.get_source_segment(src, fn))
        self.assertIn("ws_bytes", src)


if __name__ == "__main__":
    unittest.main()


class OutputOrderTest(unittest.TestCase):
    """The stage's own output order (task book T2: the moe_routed recipe lists topk_ids before topk_weights,
    and the harness pairs outputs by position): run() follows it."""

    def test_ids_first_is_derived_from_the_stage_s_output_order(self):
        name = M.shape_names()[0]
        spec = M.op_spec(name)
        p = P.derive(spec, M.op_params(name))["params"]
        self.assertIs(p["IDS_FIRST"], False)
        self.assertIn(False, P.OFF_VALUES["IDS_FIRST"])
        flipped = dict(spec, outputs=list(reversed(spec["outputs"])))
        r = P.derive(flipped, M.op_params(name))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertIs(r["params"]["IDS_FIRST"], True)
        # the same ports and tasks either way
        self.assertEqual(P.skeleton_ports(r["params"]), P.skeleton_ports(p))

    def test_the_launcher_returns_the_stage_s_order(self):
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mk_stage.py")).read()
        self.assertIn("return (ids, wts) if IDS_FIRST else (wts, ids)", src)
        self.assertNotIn("return (wts, ids)\n", src)


LR = "sig_bias_e256_k8_lanerank_sglang"


def _aiter_tie_rank(expert_id):
    """aiter 285579b6 csrc/kernels/topk_softmax_kernels_group.cu:315-331 (legacy_topk_lane_rank /
    legacy_topk_tie_rank, WARP_SIZE 64, kLegacyTopKLocalBits 5), transcribed line by line."""
    vec4_id = expert_id >> 2
    lane = vec4_id & 63
    local_pos = ((vec4_id >> 6) << 2) | (expert_id & 3)
    low2 = (lane & 3) ^ (3 if (lane & 4) else 0)
    bit2 = (((lane >> 2) ^ (lane >> 3)) & 1) << 2
    lane_rank = ((~lane) & 0x38) | bit2 | low2
    return (lane_rank << 5) | local_pos


class LaneRankTest(unittest.TestCase):
    """D4 (SGLang port): aiter's register top-k (SGLang biased_grouped_topk_hip at one group) orders exact
    ties by a lane rank, neither id order: optional ``tie_order`` 'aiter_lane_rank'."""

    def _rejects(self, name, why, op):
        r = P.derive(M.op_spec(name), op)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_the_sglang_shape_derives(self):
        r = P.derive(M.op_spec(LR), M.op_params(LR))
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        self.assertEqual((p["TIE_ORDER"], p["ID_ORDER"], p["UNBIAS"], p["RENORM_EPS"], p["BIAS_FMT"],
                          p["LOGITS_FMT"], p["GROUPED"], p["N_EXPERTS"], p["TOPK"], p["HIDDEN"]),
                         ("aiter_lane_rank", "score_desc", "", 0.0, "fp32", "", False, 256, 8, 4096))
        self.assertTrue(M.SHAPES[LR]["from_test_model"])

    def test_tie_order_is_optional_and_off_for_every_other_shape(self):
        self.assertNotIn("tie_order", P.REQUIRED)
        self.assertIn("tie_order", P.OPTIONAL)
        self.assertEqual(P.OFF_VALUES["TIE_ORDER"], [""])
        for name in M.shape_names():
            if name == LR:
                continue
            with self.subTest(shape=name):
                self.assertNotIn("tie_order", M.op_params(name))
                self.assertEqual(P.derive(M.op_spec(name), M.op_params(name))["params"]["TIE_ORDER"], "")

    def test_tie_order_values_and_scope(self):
        op = M.op_params(LR)
        op["tie_order"] = "lane"
        self._rejects(LR, "tie_order 'lane' is not one of", op)
        op = M.op_params(GRP)
        op["tie_order"] = "aiter_lane_rank"
        self._rejects(GRP, "tie_order 'aiter_lane_rank' with grouped top-k", op)
        op = M.op_params(GMAX)                 # 160 experts, also grouped
        op["tie_order"] = "aiter_lane_rank"
        self._rejects(GMAX, "needs a multiple of 64", op)

    def test_the_bench_rank_is_aiters(self):
        for e in range(512):
            self.assertEqual(M.lane_rank(e), _aiter_tie_rank(e))
        self.assertEqual(len({M.lane_rank(e) for e in range(512)}), 512)
        self.assertLess(max(M.lane_rank(e) for e in range(512)), 1 << 16)   # the kernel's key packing

    def test_the_twins_tie_both_ways(self):
        s = M.SHAPES[LR]
        self.assertEqual(len(s["dup_ids"]), s["dup_pairs"])
        lower = [a for a, c in s["dup_ids"] if M.lane_rank(min(a, c)) < M.lane_rank(max(a, c))]
        higher = [a for a, c in s["dup_ids"] if M.lane_rank(min(a, c)) > M.lane_rank(max(a, c))]
        self.assertTrue(lower and higher, "the shape must tell the lane rank from both id orders")

    def test_the_kernel_packs_the_rank_into_the_key(self):
        src = P.template_source()
        body = src.split("# --- end of parameters")[1]
        self.assertIn('if TIE_ORDER == "aiter_lane_rank":', body)
        self.assertIn("_lane_rank(e_i32)", body)

    def test_the_reference_routes_by_rank(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        c = torch.tensor([[0.5, 0.9, 0.5, 0.9, 0.1] + [0.0] * 251], dtype=torch.float64)
        o = M._order(c, "aiter_lane_rank")[0].tolist()
        want = sorted(range(256), key=lambda e: (-float(c[0, e]), _aiter_tie_rank(e)))
        self.assertEqual(o, want)
        # Counter-proof on the bench: some row of the shape is routed differently by either id order.
        layer = M.Layer(LR, "cpu")
        differs = {"lower_id": False, "higher_id": False}
        for ctx in M.contexts(LR):
            for seed in range(3):
                x = M.make_inputs(LR, ctx, 1, "cpu", seed=seed)["x"]
                _, ids = M.ref64(LR, layer, {"x": x}, None)
                l = M._logits64(LR, x)
                sc = l.sigmoid() + layer.gate.e_score_correction_bias.double()
                for tie in differs:
                    if M._order(sc, tie)[:, :8].tolist() != ids.tolist():
                        differs[tie] = True
        self.assertEqual(differs, {"lower_id": True, "higher_id": True})

    def test_the_sglang_table_resolves_to_the_bench_shape(self):
        B = _bt()
        if not os.path.isfile(B.path("sglang", "sgl_aiter_fp8_moe")):
            self.skipTest("no sglang/sgl_aiter_fp8_moe table")
        r = B.resolve(B.load("sgl_aiter_fp8_moe", "sglang"), "router_topk", dict(
            use_aiter=True, use_grouped_topk=True, scoring_func="sigmoid", renormalize=True, topk=8, n_experts=256,
            logits_dtype="fp32", gate_weight_dtype="bf16", num_expert_group=1, topk_group=1, correction_bias=True,
            bias_dtype="fp32", routed_scaling_factor=1.0, gfx="gfx942", tokens=1))
        self.assertEqual((r["missing"], r["out_of_scope"]), ([], []))
        self.assertEqual(r["op_params"], M.op_params(LR))
        self.assertTrue(P.derive(M.op_spec(LR), r["op_params"])["ok"])
DSS = "sqrtsoftplus_bias_e256_k6_h4096_idsfirst"
DSH = "table_sqrtsoftplus_e256_k6_h4096_v129280_idsfirst"
FSP = "sqrtsoftplus_nobias_norenorm_bf16logits_e128_k4_h2048_w2"
FT64 = "table_sigmoid_i64_dups_f32gate_e64_k7_h1536_guard_w3"
FTB = "table_sqrtsoftplus_bf16logits_eps_e48_k3_h2560_w2"
UNFUSED = "triton_unfused_mxfp4_moe"
SHAPES_OLD = "softmax_renorm_e128_k8_h4096_scoredesc"     # a shape from before V-A2


class VA2Test(unittest.TestCase):
    """OT-A2: sqrtsoftplus scoring and the token-id table selection (two variants told apart by the fact keys
    ``scoring`` and ``selection``, not by a layer), and the router_topk rules of the unfused MXFP4 table."""

    def _derive(self, name, spec=None, **op):
        o = M.op_params(name)
        o.update(op)
        return P.derive(spec or M.op_spec(name), o)

    def _refused(self, r, text):
        self.assertFalse(r["ok"])
        self.assertTrue(any(text in x for x in r["reasons"]), r["reasons"])

    # -- the shapes ------------------------------------------------------------------------------------
    def test_the_development_model_shapes_and_foreign_ones_cover_both_variants(self):
        self.assertTrue(M.SHAPES[DSS]["from_test_model"] and M.SHAPES[DSH]["from_test_model"])
        foreign = [n for n in (FSP, FT64, FTB) if not M.SHAPES[n]["from_test_model"]]
        self.assertEqual(len(foreign), 3)
        ops = {n: M.op_params(n) for n in foreign}
        # the new branches each have a foreign shape: sqrtsoftplus top-k, the table selection
        self.assertTrue(any(o["scoring"] == "sqrtsoftplus" and o.get("selection") != "table" for o in ops.values()))
        self.assertGreaterEqual(sum(o.get("selection") == "table" for o in ops.values()), 2)
        # the table shapes differ on hidden axes: table / token-id dtype, renormalisation, logits format,
        # repeated table experts, port kinds
        self.assertEqual({ops[FT64]["table_fmt"], ops[FTB]["table_fmt"]}, {"int64", "int32"})
        self.assertEqual({M.SHAPES[FT64]["tid_fmt"], M.SHAPES[FTB]["tid_fmt"]}, {"int64", "int32"})
        # renormalisation: off (FSP), with the zero-sum guard (FT64), with an epsilon and no guard (FTB)
        self.assertEqual((ops[FSP]["renormalize"], ops[FT64]["renorm_guard"], ops[FTB]["renorm_guard"]),
                         (False, "nonpos_one", ""))
        self.assertGreater(ops[FTB]["renorm_eps"], 0.0)
        self.assertTrue(M.SHAPES[FT64]["table_dups"])
        self.assertEqual({M.SHAPES[n]["kinds"][M.TID] for n in (DSH, FT64)}, {"layer_input", "handoff"})

    def test_sqrtsoftplus_is_a_scoring_value_and_adds_no_key(self):
        r = self._derive(DSS)
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        # the only new parameter is the zero-sum guard's (rendered only when on); FSP has it off
        self.assertEqual(set(p), set(P.ORDER) | {"RENORM_GUARD"})
        self.assertEqual(set(self._derive(FSP)["params"]), set(P.ORDER))
        self.assertEqual((p["SCORING"], p["BIAS_FMT"], p["UNBIAS"], p["TIE_BREAK"], p["ID_ORDER"], p["ROUTED_SCALE"]),
                         ("sqrtsoftplus", "fp32", "fp32_sub", "lower_id", "score_desc", 1.5))
        self.assertIs(p["IDS_FIRST"], True)
        self.assertNotIn("SELECTION", P.render(p))

    def test_the_table_selection_parameters(self):
        r = self._derive(DSH)
        self.assertTrue(r["ok"], r["reasons"])
        p, e = r["params"], r["estimate"]
        self.assertEqual((p["SELECTION"], p["TABLE_FMT"], p["TID_FMT"], p["TID_PORT"], p["TID_HANDOFF"]),
                         ("table", "int32", "int32", M.TID, False))
        self.assertEqual((p["GATE_PATH"], p["TABLE_PATH"], p["BIAS_PATH"]), (M.GATE, M.TABLE, ""))
        self.assertEqual(p["ID_ORDER"], "table")
        # only the k table experts' logits: ceil(6 / 4) slices per row
        self.assertEqual((e["slices"], e["tasks"]), (2, 2 * p["WIDTH"]))
        self.assertEqual(e["workspace_bytes"], 4 * p["WIDTH"] * (p["TOPK"] + 1))
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["inputs"][M.TID], {"unit": {"dim": 0, "size": 1}, "tiles": p["WIDTH"], "kind": "layer_input"})
        p2 = self._derive(FT64)["params"]
        self.assertEqual((p2["TABLE_FMT"], p2["TID_FMT"], p2["TID_HANDOFF"]), ("int64", "int64", True))

    def test_the_inputs_are_told_apart_by_dtype(self):
        s = M.op_spec(DSH)
        s["inputs"] = s["inputs"][::-1]
        r = P.derive(s, M.op_params(DSH))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["X_PORT"], r["params"]["TID_PORT"]), ("x", M.TID))

    def test_absent_selection_is_the_top_k(self):
        o = M.op_params(DSS)
        o.pop("selection")
        r = P.derive(M.op_spec(DSS), o)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual(r["params"], self._derive(DSS)["params"])
        self.assertEqual(P.required_for(o), P.REQUIRED + ("renorm_guard",))
        self.assertEqual(P.required_for(M.op_params(DSH)), P.REQUIRED + ("table_fmt", "renorm_guard"))
        self.assertEqual(P.required_for(M.op_params(SHAPES_OLD)), P.REQUIRED)
        self.assertEqual(P.CONDITIONAL_REQUIRED, {"selection": {"table": ["table_fmt", "renorm_guard"]}})

    # -- refusals (each one new with V-A2) --------------------------------------------------------------
    def test_unknown_selection(self):
        self._refused(self._derive(DSS, selection="hash"), "selection 'hash' is not one of")

    def test_the_table_needs_its_element_type(self):
        o = M.op_params(DSH)
        o.pop("table_fmt")
        self._refused(P.derive(M.op_spec(DSH), o), "missing ['table_fmt']")
        self._refused(self._derive(DSH, table_fmt="int16"), "table_fmt 'int16' is not one of")

    def test_the_table_takes_elementwise_scores_only(self):
        self._refused(self._derive(DSH, scoring="softmax"), "needs every expert's logit")

    def test_the_table_takes_no_bias(self):
        self._refused(self._derive(DSH, bias_fmt="fp32"), "selection bias")

    def test_the_table_writes_its_column_order(self):
        self._refused(self._derive(DSH, id_order="score_desc"), "column order")
        self._refused(self._derive(DSS, id_order="table"), "id_order 'table'")

    def test_the_table_does_not_group(self):
        self._refused(self._derive(DSH, n_group=8, topk_group=4, group_score="top2_sum"), "nothing to group")

    def test_the_table_ports(self):
        s = M.op_spec(DSH)
        s["inputs"] = s["inputs"][:1]
        self._refused(P.derive(s, M.op_params(DSH)), "token ids int32 / int64")
        s = M.op_spec(DSH)
        s["inputs"][1] = dict(s["inputs"][1], shape="[w, 2]")
        self._refused(P.derive(s, M.op_params(DSH)), "not one id per row")
        s = M.op_spec(DSH)
        s["inputs"][1] = dict(s["inputs"][1], dtype="bf16")
        self._refused(P.derive(s, M.op_params(DSH)), "token ids int32 / int64")
        # a top-k stage with a token-id port is not this variant either
        self._refused(P.derive(M.op_spec(DSH), dict(M.op_params(DSH), selection="topk", id_order="score_desc")),
                      "are not one input")

    def test_the_table_weights(self):
        s = M.op_spec(DSH)
        s["weights"] = s["weights"][:1]
        self._refused(P.derive(s, M.op_params(DSH)), "the gate weight and the token-id table")

    def test_the_table_k_fits_a_wave(self):
        s = M.op_spec(FT64)
        for o in s["outputs"]:
            o["shape"] = "[3, 65]"
        self._refused(P.derive(s, M.op_params(FT64)), "lane j holds table column j")

    def test_the_table_is_not_bounded_by_the_selection_lanes(self):
        # 1024 experts: the top-k refuses (MAX_EPL), the table selection ranks nothing
        self._refused(self._derive(DSS, n_experts=1024), "outside 1..512")
        self.assertTrue(self._derive(DSH, n_experts=1024)["ok"])

    # -- the zero-sum guard (review fix): renorm_guard ---------------------------------------------------
    def test_the_guard_is_required_on_the_new_paths(self):
        for name in (DSS, DSH):
            with self.subTest(shape=name):
                o = M.op_params(name)
                o.pop("renorm_guard")
                self._refused(P.derive(M.op_spec(name), o), "renorm_guard")

    def test_the_guard_is_absent_on_the_old_paths(self):
        o = M.op_params(SHAPES_OLD)
        self.assertNotIn("renorm_guard", o)
        r = P.derive(M.op_spec(SHAPES_OLD), o)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertNotIn("RENORM_GUARD", r["params"])
        self.assertNotIn("RENORM_GUARD", P.render(r["params"]))

    def test_unknown_guard(self):
        self._refused(self._derive(DSS, renorm_guard="max_eps"), "renorm_guard 'max_eps' is not one of")

    def test_the_guard_with_an_epsilon_is_not_read(self):
        self._refused(self._derive(DSH, renorm_eps=1e-6), "renorm_guard 'nonpos_one' with renorm_eps")
        self.assertTrue(self._derive(FTB)["ok"])

    def test_the_guard_parameter_and_its_device_code(self):
        on, off = self._derive(DSH)["params"], self._derive(FTB)["params"]
        self.assertIs(on["RENORM_GUARD"], True)
        self.assertNotIn("RENORM_GUARD", off)
        self.assertIn("RENORM_GUARD = True", P.render(on))
        src = P.template_source()
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_finish_store")
        self.assertIn("if RENORM_GUARD:", ast.get_source_segment(src, fn))

    def test_the_native_guard_on_a_zero_sum_row(self):
        import torch
        for name, guard in ((DSH, True), (FTB, False)):
            with self.subTest(shape=name):
                p = M.op_params(name)
                d = M._denom(p, torch.tensor([[0.0], [2.0]]))
                self.assertEqual(d.flatten().tolist(), [1.0, 2.0] if guard else [0.0, 2.0])

    # -- fill / render ---------------------------------------------------------------------------------
    def test_render_round_trips_the_table_parameters(self):
        p = self._derive(DSH)["params"]
        ns = {}
        exec(P.render(p), ns)
        self.assertEqual({k: ns[k] for k in p}, p)
        self.assertEqual([ln.split(" = ")[0] for ln in P.render(p).splitlines()[1:-1]],
                         list(P.ORDER) + list(P.TABLE_ORDER) + ["RENORM_GUARD"])

    def test_the_off_values_stand_above_the_parameter_block(self):
        src = P.template_source()
        head = src[:P.BLOCK_RE.search(src).start()]
        ns = {}
        for n in ast.parse(head).body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in P.TABLE_ORDER + P.SWITCH_ORDER:
                ns[n.targets[0].id] = ast.literal_eval(n.value)
        self.assertEqual(set(ns), set(P.TABLE_ORDER + P.SWITCH_ORDER))
        self.assertEqual(ns["SELECTION"], "topk")
        self.assertIs(ns["RENORM_GUARD"], False)

    def test_fill_of_the_table_selection(self):
        p = self._derive(FT64)["params"]
        out = P.fill(P.template_source(), p, device_fn="stage_router")
        tree = ast.parse(out)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stage_router")
        dflt = {a.arg: d is not None for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults)}
        self.assertIn(M.TID, dflt)
        self.assertTrue(dflt["table"])
        self.assertNotIn("port_", out.split("# --- end of parameters")[1])
        self.assertIn(f'io.wait_all("{M.TID}", THREADS)', out)
        top = P.fill(P.template_source(), self._derive(DSS)["params"])
        self.assertNotIn("io.wait_all(\"port_tid\"", top)
        self.assertEqual(P.fill(out, p), out)

    def test_mk_stage_hands_the_table_to_the_slot(self):
        with open(os.path.join(TDIR, "mk_stage.py")) as fh:
            src = fh.read()
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "slot_args")
        self.assertIn('"table"', ast.get_source_segment(src, fn))
        self.assertIn("TID_PORT", src)

    # -- tolerance ---------------------------------------------------------------------------------------
    def test_sqrtsoftplus_tolerance_carries_its_fp32_evaluation(self):
        for name in (DSS, DSH, FSP, FTB):
            with self.subTest(shape=name):
                d = M.tol(name)["derivation"]
                self.assertTrue(any("sqrtsoftplus in fp32" in x for x in d), d)
        self.assertFalse(any("sqrtsoftplus" in x for x in M.tol(FT64)["derivation"]))
        self.assertIn("table", M.stage_spec(DSH)["numerics"]["topk_ids"]["derivation"][0])
        self.assertEqual(M.stage_spec(DSH)["numerics"]["topk_ids"]["tol"], 0.0)

    def test_ids_first_shapes_list_the_ids_first(self):
        self.assertEqual([o["name"] for o in M.op_spec(DSS)["outputs"]], ["topk_ids", "topk_weights"])
        self.assertEqual([o["name"] for o in M.op_spec(FT64)["outputs"]], ["topk_weights", "topk_ids"])

    # -- the backend table -----------------------------------------------------------------------------
    def _resolve(self, **kw):
        B = _bt()
        base = dict(scoring_func="sqrtsoftplus", renormalize=True, topk=6, n_experts=256, logits_dtype="fp32",
                    gate_weight_dtype="bf16", routed_scaling_factor=1.5, apply_routed_scale_to_output=False,
                    use_aiter=True, gfx="gfx942")
        base.update(kw)
        return B, B.resolve(B.load(UNFUSED), "router_topk", base)

    def test_the_table_maps_score_routing_to_the_bench_shape(self):
        _, r = self._resolve(correction_bias=True, bias_dtype="fp32")
        self.assertTrue(r["ok"], r)
        want = M.op_params(DSS)
        self.assertEqual({k: r["op_params"][k] for k in want}, want)
        self.assertTrue(P.derive(M.op_spec(DSS), r["op_params"])["ok"])

    def test_the_table_maps_hash_routing_to_the_bench_shape(self):
        _, r = self._resolve(hash_routing=True, hash_table_dtype="int32")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["op_params"], M.op_params(DSH))
        self.assertTrue(P.derive(M.op_spec(DSH), r["op_params"])["ok"])

    def test_the_table_refuses_what_it_did_not_read(self):
        for kw, why in ((dict(scoring_func="sigmoid", correction_bias=True, bias_dtype="fp32"), "only the sqrtsoftplus"),
                        (dict(use_aiter=False, correction_bias=True, bias_dtype="fp32"), "dsv4_topk"),
                        (dict(vision_layers=2, correction_bias=True, bias_dtype="fp32"), "bias_vl"),
                        (dict(correction_bias=True, bias_dtype="bf16"), "as fp32"),
                        (dict(hash_routing=True, hash_table_dtype="int16"), "int32 or int64"),
                        (dict(hash_routing=True, hash_table_dtype="int32", n_experts=96), "no kernel"),
                        (dict(hash_routing=True, hash_table_dtype="int32", apply_routed_scale_to_output=None),
                         "not known"),
                        (dict(hash_routing=True, hash_table_dtype="int32", fused_shared_experts=True), "fused shared"),
                        (dict(hash_routing=True, hash_table_dtype="int32", logits_dtype="fp16"), "fp32 or bf16"),
                        # review fix: the GEMM tiers of an fp32 gate weight and of gfx950 are not read
                        (dict(correction_bias=True, bias_dtype="fp32", gate_weight_dtype="fp32"), "fp32 gate weight"),
                        (dict(hash_routing=True, hash_table_dtype="int32", gfx="gfx950"), "gfx950"),
                        (dict(correction_bias=True, bias_dtype="fp32", gfx="gfx90a"), "gfx942")):
            with self.subTest(kw=kw):
                _, r = self._resolve(**kw)
                self.assertFalse(r["ok"], r)
                self.assertTrue(any(why in x for x in r["out_of_scope"]), r["out_of_scope"])

    def test_the_table_s_runner_scale_and_hash_without_aiter(self):
        _, r = self._resolve(hash_routing=True, hash_table_dtype="int64", apply_routed_scale_to_output=True,
                             use_aiter=False)
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["op_params"]["routed_scale"], r["op_params"]["table_fmt"]), (1.0, "int64"))

    def test_the_knowledge_op_stays(self):
        B = _bt()
        t = B.load(UNFUSED)
        self.assertIsNone(t["ops"]["router"]["template"])
        self.assertEqual(t["ops"]["router_topk"]["template"], "router_topk")
        self.assertEqual(B.validate(t), [])
