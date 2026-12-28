"""hc_stream template: parameter derivation, rejections and the source fill (CPU, stdlib only)."""

import ast
import copy
import importlib.util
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

DSV4 = "dsv4_hc4_h4096_trunc"
TORCH = "torchref_hc2_h2560_rne_stored_w2"
NONORM = "aiter_nonorm_hc4_h7168_w3"
HC3 = "rne_exact_hc3_h1280_f32w_w4"


def _derive(name, change=None, drop=(), spec=None, **kw):
    op = M.op_params(name)
    op.update(change or {})
    for k in drop:
        op.pop(k, None)
    return P.derive(spec or M.op_spec(name), op, **kw)


def _refused(test, r, *words):
    test.assertFalse(r["ok"], r["params"])
    text = " ".join(r["reasons"])
    for w in words:
        test.assertIn(w, text)


def _stage_consts(params):
    """The filled stage module's top-level constants and its scratch / LDS helpers, executed without FlyDSL."""
    src = P.fill(P.template_source(), params)
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.Assign)
            or (isinstance(n, ast.FunctionDef) and n.name in ("own_off", "flag_off", "scratch_elems", "lds_bytes"))]
    env = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<stage>", "exec"), env)
    return env


class DeriveTest(unittest.TestCase):
    def test_every_bench_shape_fits(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                r = P.derive(M.op_spec(name), M.op_params(name), gfx="gfx942")
                self.assertTrue(r["ok"], r["reasons"])
                p, e = r["params"], r["estimate"]
                self.assertEqual(set(p), set(P.ORDER))
                self.assertEqual(e["tasks"], 2 * (p["HIDDEN"] // 16) + 1)
                self.assertEqual(e["scratch"], [{"name": "mix_part", "dtype": "u32", "elems": P.scratch_elems(p)}])
                self.assertEqual(e["scratch_bytes"], 4 * P.scratch_elems(p))

    def test_the_bench_has_shapes_beyond_the_development_model(self):
        foreign = M.shape_names(include_test_model=False)
        self.assertGreaterEqual(len(foreign), 2)
        # hidden axes: rounding mode, mix source, the folded norm and its variance source, fn's row stride
        ops = [M.op_params(s) for s in foreign]
        self.assertEqual({o["store_round"] for o in ops}, {"rne", "trunc"})
        self.assertEqual({o["mix_from"] for o in ops}, {"stored", "unrounded"})
        self.assertEqual({o["fused_norm"] for o in ops}, {True, False})
        self.assertIn("rounded", {o.get("norm_var") for o in ops})
        self.assertTrue(any(o["mix_weight_strides"][0] > M.SHAPES[s]["hc"] * M.SHAPES[s]["hidden"]
                            for s, o in zip(foreign, ops)))

    def test_shapes_ports_and_paths_come_from_the_spec(self):
        p = _derive(DSV4)["params"]
        self.assertEqual((p["WIDTH"], p["HIDDEN"], p["HC"], p["ITERS"]), (1, 4096, 4, 20))
        self.assertEqual((p["X_PORT"], p["RES_PORT"], p["POST_PORT"], p["COMB_PORT"]),
                         ("attn_out", "residual1", "post_mix1", "res_mix1"))
        self.assertEqual((p["RESOUT_PORT"], p["POSTOUT_PORT"], p["COMBOUT_PORT"], p["OUT_PORT"]),
                         ("residual2", "post_mix2", "res_mix2", "ln2_out"))
        self.assertEqual((p["FN_PATH"], p["BASE_PATH"], p["SCALE_PATH"], p["NORM_PATH"]),
                         ("hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "ffn_norm.weight"))
        self.assertEqual((p["STORE_ROUND"], p["MIX_FROM"], p["NORM_VAR"], p["NORM_FMT"]), ("trunc", "unrounded", "exact", ""))
        self.assertEqual(p["FN_ROW_STRIDE"], 16384)
        p = _derive(NONORM)["params"]
        self.assertEqual((p["FUSED_NORM"], p["NORM_PATH"], p["NORM_EPS"], p["NORM_VAR"], p["NORM_WEIGHT_FMT"]),
                         (False, "", 0.0, "", ""))

    def test_weights_are_found_by_their_last_name_component_in_any_order(self):
        s = M.op_spec(DSV4)
        s["weights"] = ["ffn_norm.weight", "hc.ffn_scale", "hc.ffn_fn", "hc.ffn_base"]
        p = P.derive(s, M.op_params(DSV4))["params"]
        self.assertEqual((p["FN_PATH"], p["BASE_PATH"], p["SCALE_PATH"], p["NORM_PATH"]),
                         ("hc.ffn_fn", "hc.ffn_base", "hc.ffn_scale", "ffn_norm.weight"))

    def test_port_kinds_come_from_the_skeleton(self):
        s = M.op_spec(TORCH)
        s["skeleton"] = {"inputs": {"x": {"kind": "layer_input"}}, "outputs": {"new_post_mix": {"kind": "layer_output"}}}
        p = P.derive(s, M.op_params(TORCH))["params"]
        self.assertEqual((p["X_HANDOFF"], p["POSTOUT_HANDOFF"], p["RES_HANDOFF"], p["OUT_HANDOFF"]),
                         (False, False, True, True))

    def test_threads_come_from_the_skeleton(self):
        s = M.op_spec(DSV4)
        s["skeleton"] = {"threads": 512}
        self.assertEqual(P.derive(s, M.op_params(DSV4))["params"]["THREADS"], 512)
        s["skeleton"] = {"threads": 96}
        _refused(self, P.derive(s, M.op_params(DSV4)), "THREADS 96")

    def test_one_parameter_set_serves_every_width(self):
        a = _derive(TORCH, width=1)["params"]
        b = _derive(TORCH, width=3)["params"]
        self.assertEqual({k: v for k, v in a.items() if k != "WIDTH"}, {k: v for k, v in b.items() if k != "WIDTH"})


class RefusalTest(unittest.TestCase):
    def test_each_required_fact_missing_is_refused(self):
        for k in P.REQUIRED:
            with self.subTest(key=k):
                _refused(self, _derive(DSV4, drop=(k,)), "op_params is missing", k)

    def test_norm_facts_are_required_only_with_a_folded_norm(self):
        for k in P.NORM_KEYS:
            with self.subTest(key=k):
                _refused(self, _derive(DSV4, drop=(k,)), "op_params is missing", k)
        self.assertEqual(P.required_for({"fused_norm": False}), list(P.REQUIRED))
        self.assertTrue(_derive(NONORM, drop=P.NORM_KEYS)["ok"])

    def test_scalar_values(self):
        for change, word in (({"rms_eps": 0.0}, "rms_eps"), ({"rms_eps": "x"}, "rms_eps"), ({"pre_eps": -1e-6}, "pre_eps"),
                             ({"sinkhorn_eps": -1.0}, "sinkhorn_eps"), ({"post_mult": float("nan")}, "post_mult"),
                             ({"post_mult": True}, "post_mult"), ({"sinkhorn_iters": 0}, "sinkhorn_iters"),
                             ({"sinkhorn_iters": True}, "sinkhorn_iters"), ({"sinkhorn_iters": 2.5}, "sinkhorn_iters"),
                             ({"norm_eps": 0}, "norm_eps")):
            with self.subTest(change=change):
                _refused(self, _derive(DSV4, change), word)

    def test_switch_values(self):
        for change, word in (({"store_round": "rtz"}, "store_round"), ({"mix_from": "rounded"}, "mix_from"),
                             ({"mix_weight_fmt": "bf16"}, "mix_weight_fmt"), ({"fused_norm": "yes"}, "fused_norm"),
                             ({"norm_var": "stored"}, "norm_var"), ({"norm_fmt": "fp16"}, "norm_fmt"),
                             ({"norm_fmt": None}, "norm_fmt"), ({"norm_fmt": False}, "norm_fmt"),
                             ({"norm_fmt": 0}, "norm_fmt"),
                             ({"norm_weight_fmt": "fp16"}, "norm_weight_fmt")):
            with self.subTest(change=change):
                _refused(self, _derive(DSV4, change), word)

    def test_fn_strides(self):
        for st in ([16383, 1], [16384, 2], [16384], "16384,1", [16384.0, 1], [True, 1]):
            with self.subTest(strides=st):
                _refused(self, _derive(DSV4, {"mix_weight_strides": st}), "mix_weight_strides")
        self.assertTrue(_derive(DSV4, {"mix_weight_strides": [16448, 1]})["ok"])

    def test_separate_norm_rounding_needs_the_stored_collapse_and_nearest(self):
        _refused(self, _derive(TORCH, {"store_round": "trunc"}), "norm_fmt 'bf16'")
        _refused(self, _derive(TORCH, {"norm_var": "exact"}), "norm_fmt 'bf16'")

    def test_weights(self):
        for ws, word in ((["hc_ffn_base", "hc_ffn_scale", "ffn_norm.weight"], "mixing fn"),
                         (["hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "hc_x_scale", "ffn_norm.weight"], "mixing scale"),
                         (["hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"], "norm weight"),
                         (["hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "a.weight", "b.weight"], "norm weight")):
            with self.subTest(weights=ws):
                s = M.op_spec(DSV4)
                s["weights"] = ws
                _refused(self, P.derive(s, M.op_params(DSV4)), word)
        s = M.op_spec(NONORM)
        s["weights"] = list(s["weights"]) + ["norm.weight"]
        _refused(self, P.derive(s, M.op_params(NONORM)), "norm weight")

    def test_port_layout(self):
        def spec(mut):
            s = copy.deepcopy(M.op_spec(TORCH))
            mut(s)
            return P.derive(s, M.op_params(TORCH))
        _refused(self, spec(lambda s: s["inputs"].pop()), "4 inputs")
        _refused(self, spec(lambda s: s["outputs"].append(dict(s["outputs"][0], name="extra"))), "4 inputs")
        # the call's order: x, streams, post, comb
        _refused(self, spec(lambda s: s["inputs"].insert(1, s["inputs"].pop(2))), "streams")
        _refused(self, spec(lambda s: s["inputs"][2].update(shape="[2, 2, 2]")), "post mix port")
        _refused(self, spec(lambda s: s["inputs"][3].update(shape="[2, 2, 3]")), "comb port")
        _refused(self, spec(lambda s: s["outputs"][0].update(shape="[2, 3, 2560]")), "new streams port")
        _refused(self, spec(lambda s: s["outputs"][3].update(shape="[2, 2048]")), "out port")
        _refused(self, spec(lambda s: s["inputs"][0].update(dtype="fp32")), "port x is fp32")
        _refused(self, spec(lambda s: s["outputs"][1].update(dtype="bf16")), "new_post_mix is bf16")
        _refused(self, spec(lambda s: s["inputs"][1].update(shape="[2, n, 2560]")), "constant n and H")

    def test_hidden_streams_and_width_limits(self):
        def spec(n, H, w=2):
            s = copy.deepcopy(M.op_spec(TORCH))
            shapes = ([w, H], [w, n, H], [w, n, 1], [w, n, n])
            for q, sh in zip(s["inputs"], shapes):
                q["shape"] = str(sh)
            for q, sh in zip(s["outputs"], (shapes[1], shapes[2], shapes[3], shapes[0])):
                q["shape"] = str(sh)
            return s
        op = M.op_params(TORCH)
        op["mix_weight_strides"] = [9 * 2560, 1]
        _refused(self, P.derive(spec(9, 2560), op), "n = 9")
        _refused(self, P.derive(spec(2, 2552), op), "H = 2552")
        self.assertTrue(P.derive(spec(8, 2560), dict(op, mix_weight_strides=[8 * 2560, 1]))["ok"])
        _refused(self, P.derive(spec(2, 2560, 17), op, width=17), "width 17")

    def test_port_names_must_be_identifiers_unique_and_not_the_codes(self):
        for bad in ("lane", "width", "mix_part", "norm_weight", "x-1", "residual"):
            with self.subTest(name=bad):
                s = copy.deepcopy(M.op_spec(TORCH))
                s["inputs"][0]["name"] = bad
                _refused(self, P.derive(s, M.op_params(TORCH)), "port name")

    def test_the_real_port_names_are_usable(self):
        for names in (("x", "residual", "post_mix", "res_mix", "residual1", "post_mix1", "res_mix1", "ln1_out"),
                      ("attn_out", "residual1", "post_mix1", "res_mix1", "residual2", "post_mix2", "res_mix2", "ln2_out")):
            s = copy.deepcopy(M.op_spec(DSV4))
            for q, nm in zip(s["inputs"] + s["outputs"], names):
                q["name"] = nm
            self.assertTrue(P.derive(s, M.op_params(DSV4))["ok"], names)

    def test_vgpr_budget(self):
        s = M.op_spec(DSV4)
        s["skeleton"] = {"budget": {"vgpr": 64}}
        _refused(self, P.derive(s, M.op_params(DSV4)), "over the skeleton's budget")


class SkeletonPortsTest(unittest.TestCase):
    def test_units_tiles_and_kinds(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = _derive(name)["params"]
                sp = P.skeleton_ports(p)
                n, H = p["HC"], p["HIDDEN"]
                self.assertEqual(sp["tasks"], 2 * H // 16 + 1)
                kinds = M.SHAPES[name]["kinds"]
                for side, names in (("inputs", M.SHAPES[name]["ports"][0]), ("outputs", M.SHAPES[name]["ports"][1])):
                    self.assertEqual(list(sp[side]), list(names))
                    for k, nm in enumerate(names):
                        e = sp[side][nm]
                        row = (side == "inputs" and k == 0) or (side == "outputs" and k == 3)
                        self.assertEqual(e["unit"], {"dim": 1, "size": 16} if row else {"dim": 1, "size": 1})
                        self.assertEqual(e["tiles"], H // 16 if row else n)
                        self.assertEqual(e["kind"], kinds[nm])

    def test_units_match_the_rule_based_skeleton(self):
        # OLD kernel_workflow/layer/scripts/skeleton_spec.py (the route=stages Fuse skeleton) has no equivalent in this
        # tree; the comparison runs only next to a checkout that still has it.
        path = os.path.normpath(os.path.join(TDIR, "..", "..", "..", "scripts", "skeleton_spec.py"))
        if not os.path.isfile(path):
            self.skipTest("OLD scripts/skeleton_spec.py (route=stages skeleton) is not part of this tree")
        try:
            spec = importlib.util.spec_from_file_location("_hc_skeleton_spec", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"skeleton_spec not importable here: {e}")
        p = _derive(DSV4)["params"]
        sp = P.skeleton_ports(p)
        shapes = {"attn_out": ["w", 4096], "residual1": ["w", 4, 4096], "post_mix1": ["w", 4, 1],
                  "res_mix1": ["w", 4, 4], "ln2_out": ["w", 4096]}
        for nm, sh in shapes.items():
            got = (sp["inputs"].get(nm) or sp["outputs"].get(nm))["unit"]
            self.assertEqual(got, mod.default_unit(sh, 304), nm)


class FillTest(unittest.TestCase):
    def test_render_round_trips(self):
        for name in M.shape_names():
            p = _derive(name)["params"]
            block = P.render(p)
            env = {}
            exec(compile(block, "<block>", "exec"), env)
            self.assertEqual({k: env[k] for k in P.ORDER}, {k: p[k] for k in P.ORDER})

    def test_fill_renames_ports_and_the_device_function(self):
        p = _derive(DSV4)["params"]
        out = P.fill(P.template_source(), p, device_fn="stage_hc_ffn")
        tree = ast.parse(out)
        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("stage_hc_ffn", fns)
        self.assertNotIn("stage_hc_stream", fns)
        args = [a.arg for a in fns["stage_hc_ffn"].args.kwonlyargs]
        for nm in M.SHAPES[DSV4]["ports"][0] + M.SHAPES[DSV4]["ports"][1]:
            self.assertIn(nm, args)
        self.assertIn("mix_part", args)
        self.assertNotRegex(out, r"\bport_(x|residual|post|comb|new_residual|new_post|new_comb|out)\b")
        # every io call names a real port as a string literal
        names = set(M.SHAPES[DSV4]["ports"][0] + M.SHAPES[DSV4]["ports"][1])
        for lit in re.findall(r"io\.(?:wait|wait_all|publish)\(\"([^\"]+)\"", out):
            self.assertIn(lit, names)

    def test_the_stage_scratch_and_lds_agree_with_the_estimate(self):
        for name in M.shape_names():
            r = _derive(name)
            env = _stage_consts(r["params"])
            w = r["params"]["WIDTH"]
            self.assertEqual(env["scratch_elems"](w), r["estimate"]["scratch"][0]["elems"])
            self.assertEqual(env["lds_bytes"](w), r["estimate"]["lds_bytes"])
            self.assertEqual(env["SCRATCH"], r["estimate"]["scratch"][0]["name"])
            self.assertEqual(env["TASKS"], r["estimate"]["tasks"])
            # the flags start 8-byte aligned after the owner's records
            self.assertEqual(env["flag_off"](w) % 8, 0)
            self.assertGreaterEqual(env["flag_off"](w), env["own_off"](w) + 4 * w * (r["params"]["HC"] + 1))

    def test_the_placeholder_block_is_neutral(self):
        src = P.template_source()
        block = P.BLOCK_RE.search(src).group(0)
        env = {}
        exec(compile(block, "<block>", "exec"), env)
        self.assertEqual(set(P.ORDER) - set(env), set())
        for name in M.shape_names():
            self.assertNotEqual((env["HIDDEN"], env["HC"]), (M.SHAPES[name]["hidden"], M.SHAPES[name]["hc"]))


class OpModelTest(unittest.TestCase):
    def test_tolerances(self):
        # the DeepSeek-V4 shape's tolerances are the gold contract's (same derivation, PG 5)
        num = M._numerics(DSV4)
        self.assertAlmostEqual(num["out"]["tol"], 0.03125810623168945, places=15)
        self.assertAlmostEqual(num["new_residual"]["tol"], 0.015625266560074985, places=15)
        self.assertAlmostEqual(num["new_post_mix"]["tol"], 3.123283386230469e-05, places=15)
        self.assertAlmostEqual(num["new_res_mix"]["tol"], 3.5881996154785156e-05, places=15)
        for name in M.shape_names():
            st = M.stage_spec(name)
            self.assertEqual([o["name"] for o in st["outputs"]], list(M.SHAPES[name]["ports"][1]))
            self.assertTrue(all(o["tol"] > 0 for o in st["outputs"]))


class BackendTableTest(unittest.TestCase):
    """aiter_mhc.json carries the fused call twice: op hc_post_pre (template-less; contract_ref_emit_hc reads its
    ``ref``) and op hc_stream (this template's rules). The facts hc_stream copied keep the same id and must stay
    identical, so the two copies cannot drift apart."""

    def test_copied_facts_stay_identical(self):
        import json
        path = os.path.join(TDIR, "..", "..", "backends", "vllm", "aiter_mhc.json")
        if not os.path.isfile(path):
            self.skipTest("backend table not next to the template")
        with open(path) as fh:
            ops = json.load(fh)["ops"]
        a = {f["id"]: f for f in ops["hc_post_pre"]["facts"]}
        b = {f["id"]: f for f in ops["hc_stream"]["facts"]}
        self.assertTrue(set(a) <= set(b), sorted(set(a) - set(b)))
        for fid in a:
            with self.subTest(fact=fid):
                self.assertEqual(a[fid], b[fid])
        self.assertEqual(ops["hc_stream"]["template"], "hc_stream")


if __name__ == "__main__":
    unittest.main()
