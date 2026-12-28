"""rope_kv template: parameter derivation, rejections and the source fill (CPU, stdlib only)."""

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
FOREIGN = "gqa8_bf16_gptj_w2"          # bf16 cache, k_rot handed off
FP8 = "mqa16_fp8_partial"              # fp8 cache with a scale, no k_rot
PACKED = "packed_gqa8_neox_none_w2"    # packed q|k|v, no cache write
VDIFF = "packed_mha6_gptj_vdiff_w3"    # packed, v dim != qk dim, heads straddling 16-column tiles, v_mul
PPAGED = "packed_gqa2_vmul_paged_w2"   # packed with the cache write and v_mul


def _tasks(name):
    """One task per query head; without the cache write one more per kv head (k_rot / v)."""
    s = M.SHAPES[name]
    none = s["op_params"]["kv_write"] == "none"
    return s["n_q_heads"] + (s["op_params"]["n_kv_heads"] if none and (s["k_out"] or s.get("packed")) else 0)


class DeriveTest(unittest.TestCase):
    def test_every_bench_shape_fits(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                r = P.derive(M.op_spec(name), M.op_params(name), gfx="gfx942")
                self.assertTrue(r["ok"], r["reasons"])
                p, e = r["params"], r["estimate"]
                self.assertEqual(set(p), set(P.ORDER))
                self.assertEqual(e["tasks"], _tasks(name))
                self.assertEqual((e["lds_bytes"], e["scratch_bytes"]), (0, 0))
                self.assertEqual(p["K_OUT"], M.SHAPES[name]["k_out"])

    def test_the_bench_has_shapes_beyond_the_development_model(self):
        self.assertGreaterEqual(len(M.shape_names(include_test_model=False)), 2)

    def test_shapes_come_from_the_spec_and_switches_from_op_params(self):
        p = P.derive(M.op_spec(FP8), M.op_params(FP8))["params"]
        self.assertEqual((p["N_Q_HEADS"], p["N_KV_HEADS"], p["HEAD_DIM"], p["V_DIM"]), (16, 1, 192, 128))
        self.assertEqual((p["ROT_DIM"], p["NEOX"], p["KV_FMT"], p["KV_SCALE"], p["K_ROUND"]),
                         (64, True, "fp8_e4m3fnuz", "div", "bf16"))
        p = P.derive(M.op_spec(FOREIGN), M.op_params(FOREIGN))["params"]
        self.assertEqual((p["NEOX"], p["COS_SIN_FMT"], p["K_OUT"]), (False, "fp32", True))

    def test_the_skeleton_sets_threads(self):
        s = M.op_spec(FOREIGN)
        s["skeleton"] = {"threads": 128}
        self.assertEqual(P.derive(s, M.op_params(FOREIGN))["params"]["THREADS"], 128)

    def _rejects(self, name, why, *, spec=None, op_params=None, gfx="gfx942"):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name),
                     gfx=gfx)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def _op(self, name, **kw):
        op = M.op_params(name)
        op.update(kw)
        return op

    def test_every_backend_fact_is_required(self):
        for key in P.REQUIRED:
            with self.subTest(missing=key):
                op = M.op_params(FOREIGN)
                del op[key]
                self._rejects(FOREIGN, repr(key), op_params=op)

    def test_fp8_must_be_the_arch_format(self):
        self._rejects(FP8, "is not gfx950's fp8", gfx="gfx950")

    def test_switch_values(self):
        for key, bad in (("rope_style", "mrope"), ("cos_sin_fmt", "fp16"), ("rope_math", "fp16_ops"),
                         ("k_round", "fp8"), ("kv_scale", "mul"), ("kv_fmt", "int8")):
            with self.subTest(key=key):
                self._rejects(FOREIGN, f"{key} {bad!r}", op_params=self._op(FOREIGN, **{key: bad}))

    def test_a_scale_needs_an_fp8_cache(self):
        self._rejects(FOREIGN, "kv_scale is set on a bf16 cache", op_params=self._op(FOREIGN, kv_scale="div"))

    def test_rotary_dim_must_be_even_and_inside_the_head(self):
        # (v3: rotary_dim 0 is a NoPE stage, see NoPETest)
        for rot in (-2, 63, 130):
            with self.subTest(rot=rot):
                self._rejects(FOREIGN, f"rotary_dim {rot}", op_params=self._op(FOREIGN, rotary_dim=rot))

    def test_strides_must_be_the_four_of_one_allocation(self):
        self._rejects(FOREIGN, "kv_strides", op_params=self._op(FOREIGN, kv_strides={"page": 1, "head": 2}))
        st = dict(M.kv_strides(FOREIGN), v_offset=3)
        self._rejects(FOREIGN, "inside K's", op_params=self._op(FOREIGN, kv_strides=st))
        st = dict(M.kv_strides(FOREIGN), page=8)
        self._rejects(FOREIGN, "is shorter than block_size", op_params=self._op(FOREIGN, kv_strides=st))

    def test_ports(self):
        s = M.op_spec(FOREIGN)
        s["inputs"][1]["shape"] = "[2, 2, 64]"
        self._rejects(FOREIGN, "k head dim 64 != q head dim 128", spec=s)
        s = M.op_spec(FOREIGN)
        s["inputs"][3]["dtype"] = "int32"
        self._rejects(FOREIGN, "reads int64 positions", spec=s)
        s = M.op_spec(FOREIGN)
        s["inputs"] = s["inputs"][:3]
        self._rejects(FOREIGN, "no positions input", spec=s)
        s = M.op_spec(FOREIGN)
        s["outputs"][0]["shape"] = "[2, 8, 64]"
        self._rejects(FOREIGN, "rope keeps the shape", spec=s)

    def test_heads_must_divide_into_kv_heads(self):
        s = M.op_spec(FOREIGN)
        for x in s["inputs"][1:3]:
            x["shape"] = x["shape"].replace(", 2,", ", 3,")
        s["outputs"][1]["shape"] = s["outputs"][1]["shape"].replace(", 2,", ", 3,")
        self._rejects(FOREIGN, "do not divide into 3 kv heads", spec=s)


class PortsTest(unittest.TestCase):
    def test_k_rot_is_a_port_only_when_the_stage_has_it(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                sp = P.skeleton_ports(P.derive(M.op_spec(name), M.op_params(name))["params"])
                self.assertEqual("k_rot" in sp["outputs"], M.SHAPES[name]["k_out"])
                if M.SHAPES[name].get("no_positions"):
                    self.assertNotIn("positions", sp["inputs"])
                else:
                    self.assertEqual(sp["inputs"]["positions"]["kind"], "layer_input")
                self.assertEqual(sp["tasks"], _tasks(name))


class FillTest(unittest.TestCase):
    def filled(self, name, fn=None):
        p = P.derive(M.op_spec(name), M.op_params(name))["params"]
        return p, P.fill(P.template_source(), p, device_fn=fn)

    def test_the_block_is_rendered_and_the_source_parses(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p, src = self.filled(name)
                tree = ast.parse(src)
                got = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                       for t in n.targets if isinstance(t, ast.Name) and t.id in P.ORDER}
                self.assertEqual(got, {k: p[k] for k in P.ORDER})

    def test_the_k_rot_publish_is_dropped_without_k_rot(self):
        _, src = self.filled(FP8)
        self.assertNotIn('"k_rot"', src)
        self.assertIn('io.publish("q_rot", h)', src)
        _, src = self.filled(FOREIGN)
        self.assertIn('io.publish("k_rot", g, enabled=lead)', src)

    def test_rename(self):
        _, src = self.filled(FOREIGN, fn="stage_qk_rope")
        self.assertIn("def stage_qk_rope(", src)
        self.assertNotIn("stage_rope_kv", src)

    def test_a_source_without_the_markers_is_refused(self):
        p = P.derive(M.op_spec(FOREIGN), M.op_params(FOREIGN))["params"]
        with self.assertRaises(ValueError):
            P.fill("x = 1\n", p)
        src = P.template_source().replace("# --- k_rot hand-off", "# k_rot hand-off")
        with self.assertRaises(ValueError):
            P.fill(src, p)

    def test_op_params_are_not_mutated(self):
        op = M.op_params(FOREIGN)
        before = copy.deepcopy(op)
        P.derive(M.op_spec(FOREIGN), op)
        self.assertEqual(op, before)


def _io_ports(src):
    """``{"wait": {...}, "publish": {...}}``: the port literals of every io call in ``src``."""
    got = {"wait": set(), "wait_all": set(), "publish": set()}
    for n in ast.walk(ast.parse(src)):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "io" and n.func.attr in got):
            arg = n.args[0]
            got[n.func.attr].add(arg.value if isinstance(arg, ast.Constant) else ast.unparse(arg))
    return got


def _packed_spec(hq=4, hk=2, d=32, dv=16, n=None, w=1, names=("qkv", "positions", "q_rot", "k_rot", "v")):
    n = hq * d + hk * d + hk * dv if n is None else n
    heads = lambda nm, h, dd: {"name": nm, "shape": f"[{w}, {h}, {dd}]", "dtype": "bf16"}  # noqa: E731
    return {"inputs": [{"name": names[0], "shape": f"[{w}, {n}]", "dtype": "bf16"},
                       {"name": names[1], "shape": f"[{w}]", "dtype": "int64"}],
            "outputs": [heads(names[2], hq, d), heads(names[3], hk, d), heads(names[4], hk, dv)],
            "widths": [w]}


NONE_OP = {"rotary_dim": 16, "rope_style": "neox", "cos_sin_fmt": "bf16", "rope_math": "fp32",
           "kv_write": "none", "v_mul": 1.0, "qkv_layout": "q|k|v", "pre_norm": ""}


class KvWriteSwitchTest(unittest.TestCase):
    """kv_write: "paged" requires the cache facts, "none" does not read them (CONDITIONAL_REQUIRED)."""

    def test_conditional_required_is_declared_for_both_values(self):
        self.assertIn("kv_write", P.REQUIRED)
        # pre_norm: v3; kv_scale (its "mul_recip" needs kv_sat, read only under kv_write "paged"): v4
        self.assertEqual(set(P.CONDITIONAL_REQUIRED), {"kv_write", "pre_norm", "kv_scale"})
        self.assertEqual(P.NESTED_IN["kv_scale"], ("kv_write", "paged"))
        self.assertEqual(set(P.CONDITIONAL_REQUIRED["kv_write"]), set(P.KV_WRITES))
        self.assertEqual(set(P.CONDITIONAL_REQUIRED["kv_write"]["paged"]),
                         {"k_round", "kv_fmt", "kv_scale", "block_size", "kv_strides"})
        self.assertEqual(P.CONDITIONAL_REQUIRED["kv_write"]["none"], [])
        for k in P.CONDITIONAL_REQUIRED["kv_write"]["paged"]:
            self.assertNotIn(k, P.REQUIRED)

    def test_required_for(self):
        self.assertEqual(P.required_for({"kv_write": "none"}), list(P.REQUIRED))
        self.assertEqual(P.required_for({"kv_write": "paged"}),
                         list(P.REQUIRED) + P.CONDITIONAL_REQUIRED["kv_write"]["paged"])
        self.assertEqual(P.required_for({}), list(P.REQUIRED))
        self.assertIn("qkv_layout", P.required_for({"kv_write": "none"}, M.op_spec(PACKED)))
        self.assertNotIn("qkv_layout", P.required_for({"kv_write": "paged"}, M.op_spec(FOREIGN)))

    def test_every_paged_cache_fact_is_required(self):
        for name in (FOREIGN, PPAGED):
            for key in P.CONDITIONAL_REQUIRED["kv_write"]["paged"]:
                with self.subTest(shape=name, missing=key):
                    op = M.op_params(name)
                    del op[key]
                    r = P.derive(M.op_spec(name), op)
                    self.assertFalse(r["ok"])
                    self.assertTrue(any(repr(key) in x and "missing" in x for x in r["reasons"]), r["reasons"])

    def test_none_needs_no_cache_fact_and_ignores_given_ones(self):
        op = M.op_params(PACKED)
        for key in P.CONDITIONAL_REQUIRED["kv_write"]["paged"]:
            self.assertNotIn(key, op)
        r = P.derive(M.op_spec(PACKED), op)
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        off = {"KV_FMT": "", "KV_SCALE": "", "K_ROUND": "", "BLOCK_SIZE": 0, "KV_PAGE_STRIDE": 0,
               "KV_HEAD_STRIDE": 0, "KV_POS_STRIDE": 0, "KV_V_OFFSET": 0, "KV_WRITE": "none"}
        self.assertEqual({k: p[k] for k in off}, off)
        # cache facts a table resolves anyway (even wrong ones) are not read without the write
        op.update(kv_fmt="int8", kv_scale="mul", k_round="fp8", block_size=0, kv_strides={"page": 1})
        r2 = P.derive(M.op_spec(PACKED), op)
        self.assertTrue(r2["ok"], r2["reasons"])
        self.assertEqual(r2["params"], p)

    def test_kv_write_values(self):
        r = P.derive(M.op_spec(PACKED), dict(M.op_params(PACKED), kv_write="fused"))
        self.assertFalse(r["ok"])
        self.assertTrue(any("kv_write 'fused'" in x for x in r["reasons"]), r["reasons"])
        op = M.op_params(PACKED)
        del op["kv_write"]
        r = P.derive(M.op_spec(PACKED), op)
        self.assertTrue(any("'kv_write'" in x for x in r["reasons"]), r["reasons"])

    def test_paged_needs_v(self):
        s = M.op_spec(FOREIGN)
        s["inputs"] = [x for x in s["inputs"] if x["name"] != "v"]
        r = P.derive(s, M.op_params(FOREIGN))
        self.assertFalse(r["ok"])
        self.assertTrue(any("needs v" in x for x in r["reasons"]), r["reasons"])

    def test_old_shapes_keep_the_cache_write_and_the_off_values(self):
        for name in ("mqa16_fp8_partial", FOREIGN, "mha4_fp8_native_w4", "gqa3_fp8_fused_w3"):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                self.assertEqual((p["KV_WRITE"], p["V_MUL"], p["V_OUT"], p["PACKED"], p["QKV_N"], p["K_OFF"],
                                  p["V_OFF"], p["QKV_PORT"], p["VOUT_PORT"]),
                                 ("paged", 1.0, False, False, 0, 0, 0, "", ""))
                for k, offs in P.OFF_VALUES.items():
                    if p[k] or k == "KROT_PORT":
                        self.assertIn(p[k], offs + ("",), k)

    def test_separate_inputs_without_the_write(self):
        """A rope-only stage with separate q / k inputs (no v at all): the rotation alone."""
        s = M.op_spec(FOREIGN)
        s["inputs"] = [x for x in s["inputs"] if x["name"] != "v"]
        op = {k: v for k, v in M.op_params(FOREIGN).items() if k not in P.CONDITIONAL_REQUIRED["kv_write"]["paged"]}
        op["kv_write"] = "none"
        r = P.derive(s, op)
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        self.assertEqual((p["V_DIM"], p["V_PORT"], p["V_OUT"], p["K_OUT"]), (0, "", False, True))
        sp = P.skeleton_ports(p)
        self.assertEqual(set(sp["inputs"]), {"q", "k", "positions"})
        self.assertEqual(sp["tasks"], 8 + 2)
        src = P.fill(P.template_source(), p)
        io = _io_ports(src)
        self.assertEqual(io["wait"], {"q", "k"})
        self.assertEqual(io["publish"], {"q_rot", "k_rot"})


class VMulTest(unittest.TestCase):
    def test_v_mul_is_required_and_a_finite_number(self):
        op = M.op_params(VDIFF)
        del op["v_mul"]
        r = P.derive(M.op_spec(VDIFF), op)
        self.assertTrue(any("'v_mul'" in x for x in r["reasons"]), r["reasons"])
        for bad in ("0.7", None, True, float("nan"), float("inf")):
            with self.subTest(v_mul=bad):
                r = P.derive(M.op_spec(VDIFF), dict(M.op_params(VDIFF), v_mul=bad))
                self.assertFalse(r["ok"])
                self.assertTrue(any("v_mul" in x and "finite number" in x for x in r["reasons"]), r["reasons"])

    def test_the_multiplier_reaches_the_parameter_block(self):
        p = P.derive(M.op_spec(VDIFF), M.op_params(VDIFF))["params"]
        self.assertEqual(p["V_MUL"], 1.37)
        self.assertIn("V_MUL = 1.37", P.render(p))
        self.assertEqual(P.derive(M.op_spec(PPAGED), M.op_params(PPAGED))["params"]["V_MUL"], 1.5)

    def test_a_multiplier_with_nowhere_to_go_is_refused(self):
        s = M.op_spec(FOREIGN)
        op = {k: v for k, v in M.op_params(FOREIGN).items() if k not in P.CONDITIONAL_REQUIRED["kv_write"]["paged"]}
        op.update(kv_write="none", v_mul=0.5)
        r = P.derive(s, op)
        self.assertFalse(r["ok"])
        self.assertTrue(any("neither hands v off" in x for x in r["reasons"]), r["reasons"])


class PackedTest(unittest.TestCase):
    def test_offsets_follow_the_output_shapes_in_split_order(self):
        for name in M.shape_names():
            if not M.SHAPES[name].get("packed"):
                continue
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                qs, ks, vs = M.qkv_cols(name)
                self.assertTrue(p["PACKED"])
                self.assertEqual((p["Q_OFF"], p["K_OFF"], p["V_OFF"], p["QKV_N"]), (0, qs, qs + ks, qs + ks + vs))
                self.assertEqual((p["N_Q_HEADS"] * p["HEAD_DIM"], p["N_KV_HEADS"] * p["HEAD_DIM"],
                                  p["N_KV_HEADS"] * p["V_DIM"]), (qs, ks, vs))
                self.assertEqual((p["K_OUT"], p["V_OUT"], p["QKV_PORT"], p["Q_PORT"], p["V_PORT"]),
                                 (True, True, "qkv", "", ""))

    def test_v_dim_differs_from_qk_dim(self):
        p = P.derive(M.op_spec(VDIFF), M.op_params(VDIFF))["params"]
        self.assertEqual((p["HEAD_DIM"], p["V_DIM"], p["K_OFF"], p["V_OFF"], p["QKV_N"]), (72, 40, 432, 864, 1104))
        p = P.derive(_packed_spec(hq=16, hk=2, d=192, dv=128), dict(NONE_OP, rotary_dim=64))["params"]
        self.assertEqual((p["K_OFF"], p["V_OFF"], p["QKV_N"]), (3072, 3456, 3712))

    def test_a_padded_or_interleaved_row_is_refused(self):
        r = P.derive(_packed_spec(n=4 * 32 + 2 * 32 + 2 * 16 + 32), NONE_OP)
        self.assertFalse(r["ok"])
        self.assertTrue(any("q|k|v split" in x for x in r["reasons"]), r["reasons"])

    def test_columns_must_tile_by_16(self):
        r = P.derive(_packed_spec(hq=1, hk=1, d=20, dv=4), dict(NONE_OP, rotary_dim=8))
        self.assertFalse(r["ok"])
        self.assertTrue(any("16-column tile" in x for x in r["reasons"]), r["reasons"])

    def test_qkv_layout_is_required_and_checked(self):
        op = dict(NONE_OP)
        del op["qkv_layout"]
        r = P.derive(_packed_spec(), op)
        self.assertTrue(any("'qkv_layout'" in x for x in r["reasons"]), r["reasons"])
        r = P.derive(_packed_spec(), dict(NONE_OP, qkv_layout="q|kv_chunked"))
        self.assertTrue(any("qkv_layout 'q|kv_chunked'" in x for x in r["reasons"]), r["reasons"])
        self.assertTrue(P.derive(_packed_spec(), NONE_OP)["ok"])

    def test_packed_needs_k_rot_and_v_outputs(self):
        s = _packed_spec()
        s["outputs"] = s["outputs"][:2]
        r = P.derive(s, NONE_OP)
        self.assertTrue(any("needs k_rot and v outputs" in x for x in r["reasons"]), r["reasons"])
        s = _packed_spec()
        s["outputs"] = [s["outputs"][0], s["outputs"][2]]
        r = P.derive(s, NONE_OP)
        self.assertTrue(any("needs k_rot and v outputs" in x for x in r["reasons"]), r["reasons"])

    def test_packed_and_separate_inputs_together_are_refused(self):
        s = _packed_spec()
        s["inputs"].append({"name": "q", "shape": "[1, 4, 32]", "dtype": "bf16"})
        r = P.derive(s, NONE_OP)
        self.assertTrue(any("both a packed qkv input and separate" in x for x in r["reasons"]), r["reasons"])

    def test_packed_input_must_be_two_dimensional(self):
        s = _packed_spec()
        s["inputs"][0]["shape"] = "[1, 4, 64]"
        r = P.derive(s, NONE_OP)
        self.assertTrue(any("is not [rows, N]" in x for x in r["reasons"]), r["reasons"])

    def test_output_order_and_unknown_outputs(self):
        s = _packed_spec()
        s["outputs"] = [s["outputs"][1], s["outputs"][0], s["outputs"][2]]
        r = P.derive(s, NONE_OP)
        self.assertTrue(any("in the order" in x for x in r["reasons"]), r["reasons"])
        s = _packed_spec()
        s["outputs"].append({"name": "attn", "shape": "[1, 4, 32]", "dtype": "bf16"})
        r = P.derive(s, NONE_OP)
        self.assertTrue(any("['attn'] are not q_rot / k_rot / v" in x for x in r["reasons"]), r["reasons"])

    def test_v_heads_must_match_k(self):
        s = _packed_spec()
        s["outputs"][2]["shape"] = "[1, 4, 8]"           # 4 heads x 8 = the same 32 columns
        r = P.derive(s, NONE_OP)
        self.assertTrue(any("v has 4 heads, k 2" in x for x in r["reasons"]), r["reasons"])

    def test_skeleton_ports_tile_the_packed_row_by_16_columns(self):
        p = P.derive(M.op_spec(VDIFF), M.op_params(VDIFF))["params"]
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["inputs"]["qkv"], {"unit": {"dim": 1, "size": 16}, "tiles": 1104 // 16, "kind": "handoff"})
        self.assertEqual(sp["inputs"]["positions"]["kind"], "layer_input")
        for o, tiles in (("q_rot", 6), ("k_rot", 6), ("v", 6)):
            self.assertEqual(sp["outputs"][o], {"unit": {"dim": 1, "size": 1}, "tiles": tiles, "kind": "handoff"})
        self.assertEqual(sp["tasks"], 6 + 6)
        # with the cache write k_rot / v are the query-head tasks' (the lead of each group)
        sp = P.skeleton_ports(P.derive(M.op_spec(PPAGED), M.op_params(PPAGED))["params"])
        self.assertEqual(sp["tasks"], 4)
        self.assertEqual(set(sp["outputs"]), {"q_rot", "k_rot", "v"})


class PortNamesTest(unittest.TestCase):
    def test_every_io_call_names_a_port_of_the_stage(self):
        """What the stage gate's shape check demands of the filled source, for every bench shape."""
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                sp = P.skeleton_ports(p)
                io = _io_ports(P.fill(P.template_source(), p, device_fn="stage_x"))
                handoff_in = {n for n, x in sp["inputs"].items() if x["kind"] == "handoff"}
                self.assertLessEqual(io["wait"], handoff_in)
                self.assertEqual(io["wait_all"], set())
                self.assertEqual(io["publish"], set(sp["outputs"]))
                if M.SHAPES[name].get("packed"):
                    self.assertEqual(io["wait"], {"qkv"})

    def test_ports_are_renamed_to_the_stage_names(self):
        s = _packed_spec(names=("qkv_states", "position_ids", "query_rot", "key_rot", "v_out"))
        s["inputs"][0]["name"] = "qkv"            # the template recognises the packed input as qkv
        p = P.derive(s, NONE_OP)["params"]
        self.assertEqual((p["QKV_PORT"], p["POS_PORT"], p["QROT_PORT"], p["KROT_PORT"], p["VOUT_PORT"]),
                         ("qkv", "position_ids", "query_rot", "key_rot", "v_out"))
        src = P.fill(P.template_source(), p, device_fn="stage_qk_rope")
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stage_qk_rope")
        kw = {a.arg for a in fn.args.kwonlyargs}
        self.assertLessEqual({"qkv", "position_ids", "query_rot", "key_rot", "v_out"}, kw)
        self.assertNotIn("port_qkv", kw)
        io = _io_ports(src)
        self.assertEqual(io["publish"], {"query_rot", "key_rot", "v_out"})
        self.assertNotIn('"port_', src.split("# --- end of parameters")[1].replace('"port_q"', ""))

    def test_a_port_name_that_clashes_with_the_code_is_refused(self):
        """Guard for a future alias: a recognised name that shadows the template's code is refused."""
        keep = P.POS_NAMES
        try:
            for bad in ("kv_cache", "tid", "width", "class"):
                with self.subTest(name=bad):
                    P.POS_NAMES = keep + (bad,)
                    s = _packed_spec(names=("qkv", bad, "q_rot", "k_rot", "v"))
                    r = P.derive(s, NONE_OP)
                    self.assertFalse(r["ok"])
                    self.assertTrue(any("clash with names in the template's code" in x for x in r["reasons"]),
                                    r["reasons"])
        finally:
            P.POS_NAMES = keep
        # a v output named like an input is not taken for the v output
        s = M.op_spec(FOREIGN)
        s["outputs"].append({"name": "v", "shape": "[2, 2, 128]", "dtype": "bf16"})
        r = P.derive(s, M.op_params(FOREIGN))
        self.assertTrue(any("['v'] are not q_rot / k_rot / v" in x for x in r["reasons"]), r["reasons"])

    def test_every_recognised_port_name_is_usable(self):
        """No alias the template recognises may clash with its own code."""
        al = set(P.Q_NAMES + P.K_NAMES + P.V_NAMES + P.QKV_NAMES + P.POS_NAMES + P.QROT_NAMES + P.KROT_NAMES
                 + P.VOUT_NAMES)
        self.assertEqual(al & P._reserved(), set())
        for pos in P.POS_NAMES:
            s = _packed_spec()
            s["inputs"][1]["name"] = pos
            r = P.derive(s, NONE_OP)
            self.assertTrue(r["ok"], r["reasons"])
            self.assertEqual(r["params"]["POS_PORT"], pos)

    def test_reserved_names_exclude_the_placeholders_and_launcher_args(self):
        res = P._reserved()
        for n in list(P.PORT_ARGS.values()) + list(P.LAUNCHER_ARGS):
            self.assertNotIn(n, res)
        for n in ("kv_cache", "tid", "io", "width", "slot_mapping", "d", "arith"):
            self.assertIn(n, res)

    def test_separate_aliases_are_renamed(self):
        s = M.op_spec(FOREIGN)
        for x, n in zip(s["inputs"], ("query", "key", "value", "position_ids")):
            x["name"] = n
        s["outputs"][0]["name"], s["outputs"][1]["name"] = "query_rot", "key_rot"
        p = P.derive(s, M.op_params(FOREIGN))["params"]
        io = _io_ports(P.fill(P.template_source(), p))
        self.assertEqual(io["wait"], {"query", "key", "value"})
        self.assertEqual(io["publish"], {"query_rot", "key_rot"})


class BudgetTest(unittest.TestCase):
    def test_the_estimate_covers_the_measured_isa_and_a_small_budget_is_refused(self):
        # the gate measured at most 43 VGPRs over the bench shapes (template.md, Resources)
        self.assertGreaterEqual(P.VGPR_EST, 43)
        for name in (PACKED, FOREIGN):
            with self.subTest(shape=name):
                s = M.op_spec(name)
                s["skeleton"] = {"threads": 256, "budget": {"vgpr": 32}}
                r = P.derive(s, M.op_params(name))
                self.assertFalse(r["ok"])
                self.assertTrue(any("over the skeleton's budget 32" in x for x in r["reasons"]), r["reasons"])

    def test_the_norm_estimate_covers_its_measured_isa(self):
        # v3: the gate measured 28-67 VGPRs on the pre-norm shapes (67: sep_gqa2_qknorm_w32_bf16ops_paged_w4)
        self.assertGreaterEqual(P.VGPR_EST_NORM, 67)
        for name in M.shape_names():
            with self.subTest(shape=name):
                e = P.derive(M.op_spec(name), M.op_params(name))["estimate"]
                norm = M.SHAPES[name]["op_params"]["pre_norm"] == "rms_per_head"
                self.assertEqual(e["vgpr"], P.VGPR_EST_NORM if norm else P.VGPR_EST)

    def test_threads_must_be_whole_waves(self):
        s = M.op_spec(PACKED)
        s["skeleton"] = {"threads": 96}
        r = P.derive(s, M.op_params(PACKED))
        self.assertTrue(any("THREADS 96" in x for x in r["reasons"]), r["reasons"])


class NumericsTablesTest(unittest.TestCase):
    """The stage spec's numerics per output and the cache's, as the bench derives them."""

    def test_v_is_exact_without_a_multiply(self):
        st = M.stage_spec(PACKED)
        self.assertEqual(st["numerics"]["v"].get("max_abs"), 0.0)
        st = M.stage_spec(VDIFF)
        self.assertGreater(st["numerics"]["v"]["tol"], 0.0)
        self.assertLess(st["numerics"]["v"]["tol"], st["numerics"]["q_rot"]["tol"])

    def test_no_write_means_no_cache_and_an_untouched_cache(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                st = M.stage_spec(name)
                none = M.SHAPES[name]["op_params"]["kv_write"] == "none"
                self.assertEqual(st["kv"], not none)
                self.assertIn("kv_write", st)
                self.assertEqual(st["kv_write"]["numerics"].get("max_abs") == 0.0, none)

    def test_old_shapes_keep_their_tolerances(self):
        """v3 adds norm terms only to the norm shapes: the v2 tolerances are unchanged."""
        v2 = {"mqa16_fp8_partial": (0.0078127, 0.1328129), "gqa8_bf16_gptj_w2": (0.0078127, 0.0078127),
              "mha4_fp8_native_w4": (0.0234375, 0.1484376), "gqa3_fp8_fused_w3": (0.0078127, 0.1250004),
              PPAGED: (0.0078127, 0.0234380)}
        for name, (t, kt) in v2.items():
            with self.subTest(shape=name):
                self.assertAlmostEqual(M.tol(name)["tol"], t, places=6)
                self.assertAlmostEqual(M.kv_tol(name)["tol"], kt, places=6)

    def test_the_norm_terms_enter_the_norm_shapes(self):
        # the rounding before the weight and before the rotation are whole ulps (2u each)
        self.assertAlmostEqual(M.tol(QKN)["tol"], 2 * (2 * 2 ** -8 + 2 * 2 ** -8 + 2 ** -8), places=4)
        # NoPE: the round before the (absent) rotation is the output's store, not an extra term
        self.assertLess(M.tol(NOPE)["tol"], 2 * (2 ** -8 + 2 ** -7))
        self.assertGreater(M.tol(NOPE)["tol"], M.tol(PACKED)["tol"])
        self.assertTrue(any("sum of squares" in w for w in M.tol(FUSED)["derivation"]))
        self.assertTrue(any("sum of squares" in w for w in M.kv_tol(FUSED)["derivation"]))


QKN = "packed_gqa4_qknorm_neox_none_w2"         # weighted bf16 qk-norm (native rounding), packed, GQA
NOPE = "packed_nope_qknorm_none_w3"             # NoPE + weightless qk-norm, no positions input
FUSED = "packed_gqa2_qknorm_fused_gptj_fp8_w2"  # weightless norm fp32 into the rotation, fp8 cache write
SEPN = "sep_gqa2_qknorm_w32_bf16ops_paged_w4"   # separate inputs, fp32 weights, bf16_ops rope, paged


class PreNormTest(unittest.TestCase):
    """v3: pre_norm "rms_per_head" -- a per-head RMSNorm of q and k fused ahead of the rotation."""

    def _derive(self, name, spec=None, **kw):
        op = M.op_params(name)
        op.update(kw)
        return P.derive(spec or M.op_spec(name), op)

    def _rejects(self, name, why, spec=None, **kw):
        r = self._derive(name, spec, **kw)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def test_pre_norm_is_required_and_its_keys_conditional(self):
        self.assertIn("pre_norm", P.REQUIRED)
        self.assertEqual(set(P.CONDITIONAL_REQUIRED["pre_norm"]), set(P.PRE_NORMS))
        self.assertEqual(P.CONDITIONAL_REQUIRED["pre_norm"][""], [])
        keys = P.CONDITIONAL_REQUIRED["pre_norm"]["rms_per_head"]
        self.assertEqual(set(keys), {"pre_norm_eps", "pre_norm_weight", "pre_norm_fmt", "pre_norm_round"})
        self.assertEqual(P.required_for({"pre_norm": "rms_per_head", "kv_write": "none"}), list(P.REQUIRED) + keys)
        for k in keys:
            self.assertNotIn(k, P.REQUIRED)
        for name in (QKN, SEPN, NOPE):
            for k in keys + ["pre_norm"]:
                with self.subTest(shape=name, missing=k):
                    op = M.op_params(name)
                    del op[k]
                    r = P.derive(M.op_spec(name), op)
                    self.assertFalse(r["ok"])
                    self.assertTrue(any(repr(k) in x and "missing" in x for x in r["reasons"]), r["reasons"])

    def test_off_ignores_the_norm_keys_and_old_shapes_stay_off(self):
        for name in (FOREIGN, FP8, PACKED, VDIFF, PPAGED, "packed_mqa16_vmul_none"):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                self.assertEqual({k: p[k] for k in ("PRE_NORM", "PRE_NORM_EPS", "PRE_NORM_W", "PRE_NORM_FMT",
                                                    "PRE_NORM_ROUND", "Q_NORM_PATH", "K_NORM_PATH")},
                                 {"PRE_NORM": "", "PRE_NORM_EPS": 0.0, "PRE_NORM_W": "", "PRE_NORM_FMT": "",
                                  "PRE_NORM_ROUND": "", "Q_NORM_PATH": "", "K_NORM_PATH": ""})
        # norm keys a table resolves anyway (None when the model has no norm) are not read
        r = P.derive(M.op_spec(PACKED), dict(M.op_params(PACKED), pre_norm_eps=None, pre_norm_weight=None,
                                             pre_norm_fmt="", pre_norm_round=""))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertTrue(P.derive(M.op_spec(PACKED), dict(M.op_params(PACKED), pre_norm=None))["ok"])

    def test_switch_values(self):
        for key, bad in (("pre_norm", "layer_norm"), ("pre_norm_weight", "fp16"), ("pre_norm_fmt", "fp8"),
                         ("pre_norm_round", "fp32")):
            with self.subTest(key=key):
                self._rejects(QKN, f"{key} {bad!r}", **{key: bad})
        for eps in (0, -1e-6, True, float("inf"), None, "1e-6"):
            with self.subTest(eps=eps):
                self._rejects(QKN, "pre_norm_eps", pre_norm_eps=eps)

    def test_unmodelled_combinations_are_refused(self):
        self._rejects(NOPE, "a weightless norm has none", pre_norm_fmt="bf16")
        self._rejects(SEPN, "is not a backend", pre_norm_round="")

    def test_the_shapes_derive_the_norm(self):
        p = self._derive(QKN)["params"]
        self.assertEqual((p["PRE_NORM"], p["PRE_NORM_EPS"], p["PRE_NORM_W"], p["PRE_NORM_FMT"], p["PRE_NORM_ROUND"]),
                         ("rms_per_head", 1e-6, "bf16", "bf16", "bf16"))
        self.assertEqual((p["Q_NORM_PATH"], p["K_NORM_PATH"]), (M.Q_NORM_W, M.K_NORM_W))
        p = self._derive(FUSED)["params"]
        self.assertEqual((p["PRE_NORM_W"], p["PRE_NORM_ROUND"], p["Q_NORM_PATH"], p["KV_WRITE"]),
                         ("", "", "", "paged"))
        p = self._derive(SEPN)["params"]
        self.assertEqual((p["PRE_NORM_W"], p["PRE_NORM_FMT"], p["ROPE_MATH"], p["PACKED"]),
                         ("fp32", "", "bf16_ops", False))

    def test_norm_weights_must_match_the_switches(self):
        s = M.op_spec(QKN)
        s["weights"] = [M.Q_NORM_W]
        self._rejects(QKN, "exactly one k norm weight", spec=s)
        s["weights"] = [M.K_NORM_W]
        self._rejects(QKN, "exactly one q norm weight", spec=s)
        # the rotary table a real Contract lists among the weights is not a norm weight, and is fine
        s["weights"] = [M.Q_NORM_W, M.K_NORM_W, "self_attn.rotary_emb.cos_sin_cache"]
        r = self._derive(QKN, spec=s)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["Q_NORM_PATH"], r["params"]["K_NORM_PATH"]), (M.Q_NORM_W, M.K_NORM_W))
        s["weights"] = [M.Q_NORM_W, "self_attn.query_norm.weight", M.K_NORM_W]
        self._rejects(QKN, "exactly one q norm weight", spec=s)
        # weightless with weights listed; weights listed without a norm (the safety net)
        s = M.op_spec(NOPE)
        s["weights"] = [M.Q_NORM_W, M.K_NORM_W]
        self._rejects(NOPE, "a weightless norm", spec=s)
        s = M.op_spec(QKN)
        self._rejects(QKN, "but pre_norm is ''", spec=s, pre_norm="")
        # aliases and bare module paths are recognised
        s["weights"] = ["model.layers.3.self_attn.query_norm.weight", "key_norm"]
        p = self._derive(QKN, spec=s)["params"]
        self.assertEqual((p["Q_NORM_PATH"], p["K_NORM_PATH"]), ("model.layers.3.self_attn.query_norm.weight", "key_norm"))

    def test_a_q_only_stage_takes_only_the_q_weight(self):
        s = M.op_spec(FOREIGN)
        s["outputs"] = s["outputs"][:1]
        s["inputs"] = [x for x in s["inputs"] if x["name"] != "v"]
        s["weights"] = [M.Q_NORM_W]
        op = {k: v for k, v in M.op_params(FOREIGN).items() if k not in P.CONDITIONAL_REQUIRED["kv_write"]["paged"]}
        op.update(kv_write="none", pre_norm="rms_per_head", pre_norm_eps=1e-6, pre_norm_weight="bf16",
                  pre_norm_fmt="", pre_norm_round="bf16")
        r = P.derive(s, op)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["Q_NORM_PATH"], r["params"]["K_NORM_PATH"]), (M.Q_NORM_W, ""))
        s["weights"] = [M.Q_NORM_W, M.K_NORM_W]
        r = P.derive(s, op)
        self.assertTrue(any("neither hands k off nor writes it" in x for x in r["reasons"]), r["reasons"])

    def test_the_filled_source_has_the_norm_and_reads_the_weights(self):
        for name in (QKN, NOPE, FUSED, SEPN):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                src = P.fill(P.template_source(), p)
                tree = ast.parse(src)
                got = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                       for t in n.targets if isinstance(t, ast.Name) and t.id in P.ORDER}
                self.assertEqual(got["PRE_NORM"], "rms_per_head")
                self.assertEqual(got["Q_NORM_PATH"], p["Q_NORM_PATH"])
                io = _io_ports(src)
                self.assertEqual(io["wait_all"], set())
                self.assertEqual(io["publish"], {"q_rot", "k_rot", "v"} if M.SHAPES[name].get("packed")
                                 else {"q_rot", "k_rot"})


class NoPETest(unittest.TestCase):
    """v3: rotary_dim 0 -- no rotation, no table, no positions; the norm, v and the KV write remain."""

    def test_no_rope_keys_are_required(self):
        op = M.op_params(NOPE)
        for k in P.ROPE_KEYS:
            self.assertNotIn(k, op)
        self.assertEqual([k for k in P.required_for(op) if k in P.ROPE_KEYS], [])
        self.assertEqual(set(P.ROPE_KEYS) & set(P.required_for({"rotary_dim": 64})), set(P.ROPE_KEYS))
        r = P.derive(M.op_spec(NOPE), op)
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        self.assertEqual((p["ROT_DIM"], p["NEOX"], p["COS_SIN_FMT"], p["ROPE_MATH"], p["POS_PORT"]),
                         (0, False, "", "", ""))
        # rope keys given anyway (even nonsense) are ignored
        r2 = P.derive(M.op_spec(NOPE), dict(op, rope_style="mrope", cos_sin_fmt="fp16", rope_math="x"))
        self.assertEqual(r2["params"], p)

    def test_positions_are_needed_only_to_rotate(self):
        s = M.op_spec(NOPE)
        self.assertNotIn("positions", [x["name"] for x in s["inputs"]])
        s = M.op_spec(PACKED)
        s["inputs"] = [x for x in s["inputs"] if x["name"] != "positions"]
        r = P.derive(s, M.op_params(PACKED))
        self.assertTrue(any("no positions input" in x for x in r["reasons"]), r["reasons"])
        s = M.op_spec(PACKED)
        r = P.derive(s, dict(M.op_params(PACKED), rotary_dim=0))     # a NoPE stage that has positions
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual(r["params"]["POS_PORT"], "positions")

    def test_a_nope_paged_write_without_a_norm(self):
        """NoPE without a norm and with the cache write: the stage only writes K / V (and hands q on)."""
        op = M.op_params(FOREIGN)
        for k in P.ROPE_KEYS:
            del op[k]
        op["rotary_dim"] = 0
        r = P.derive(M.op_spec(FOREIGN), op)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["ROT_DIM"], r["params"]["KV_WRITE"]), (0, "paged"))

    def test_skeleton_ports_without_positions(self):
        p = P.derive(M.op_spec(NOPE), M.op_params(NOPE))["params"]
        sp = P.skeleton_ports(p)
        self.assertEqual(set(sp["inputs"]), {"qkv"})
        self.assertEqual(set(sp["outputs"]), {"q_rot", "k_rot", "v"})
        self.assertEqual(sp["tasks"], 8 + 2)


class PerLayerThetaTest(unittest.TestCase):
    def test_the_template_never_reads_a_base(self):
        """Per-layer theta needs no parameter: the table is the layer's buffer (template.md)."""
        self.assertNotIn("theta", " ".join(P.ORDER).lower())
        self.assertNotIn("rope_base", P.template_source())
        self.assertIn("per-layer theta", open(os.path.join(TDIR, "template.md")).read())



class TpWriteRefusedTest(unittest.TestCase):
    """U1: a tp > 1 stage that writes a paged cache write is refused by derive (the multi-rank bench sums row-parallel
    partials; a per-rank cache / state write is not modelled) -- the same stage at tp 1 derives as before."""

    def test_tp2_is_refused_and_tp1_unchanged(self):
        sel = lambda name: M.op_params(name).get('kv_write') == 'paged'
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

class CosSinSrcTest(unittest.TestCase):
    """v5: cos_sin_src -- the layer holds an fp32 table, the backend reads its bf16 cast (SGLang's
    RotaryEmbedding.cos_sin_cache_as(bf16)); the kernel loads fp32 and rounds each element on load."""

    SGL = "packed_mqa16_sgl_fp32src_none"
    SRC32 = "packed_gqa4_fp32src_fp32math_w2"

    def test_absent_is_the_off_value_and_old_shapes_are_unchanged(self):
        for name in M.shape_names():
            if "cos_sin_src" in M.SHAPES[name]["op_params"]:
                continue
            with self.subTest(shape=name):
                op = M.op_params(name)
                p = P.derive(M.op_spec(name), op)["params"]
                self.assertEqual(p["COS_SIN_SRC"], "")
                # "", None and the table's own format all mean "stored as read": the same params
                for same in ("", None, op.get("cos_sin_fmt")):
                    self.assertEqual(P.derive(M.op_spec(name), dict(op, cos_sin_src=same))["params"], p)
        self.assertNotIn("cos_sin_src", P.REQUIRED)
        self.assertNotIn("COS_SIN_SRC", P.OFF_VALUES)      # its off value "" is falsy

    def test_the_sglang_shape(self):
        r = P.derive(M.op_spec(self.SGL), M.op_params(self.SGL), gfx="gfx942")
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        self.assertEqual((p["N_Q_HEADS"], p["N_KV_HEADS"], p["HEAD_DIM"], p["V_DIM"], p["QKV_N"], p["ROT_DIM"]),
                         (16, 1, 192, 128, 16 * 192 + 192 + 128, 64))
        self.assertEqual((p["NEOX"], p["COS_SIN_FMT"], p["COS_SIN_SRC"], p["ROPE_MATH"], p["KV_WRITE"], p["V_MUL"]),
                         (True, "bf16", "fp32", "bf16_ops", "none", 1.0))
        self.assertEqual((p["K_OUT"], p["V_OUT"], p["PACKED"]), (True, True, True))
        self.assertEqual(M._max_pos(self.SGL), 140288)
        self.assertEqual(max(M.positions(self.SGL, max(M.contexts(self.SGL)), 1)), 140287)

    def test_values(self):
        op = M.op_params(self.SRC32)
        for bad, why in (("fp16", "is not one of"), ("bf16x", "is not one of"), (32, "is not one of")):
            with self.subTest(cos_sin_src=bad):
                r = P.derive(M.op_spec(self.SRC32), dict(op, cos_sin_src=bad))
                self.assertFalse(r["ok"])
                self.assertTrue(any("cos_sin_src" in x and why in x for x in r["reasons"]), r["reasons"])
        # a bf16 table read as fp32 is not a backend read here
        r = P.derive(M.op_spec(self.SRC32), dict(op, cos_sin_fmt="fp32", cos_sin_src="bf16"))
        self.assertFalse(r["ok"])
        self.assertTrue(any("cos_sin_src" in x for x in r["reasons"]), r["reasons"])
        # an fp32 table read as fp32 is the plain fp32 table
        r = P.derive(M.op_spec(self.SRC32), dict(op, cos_sin_fmt="fp32", cos_sin_src="fp32"))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["COS_SIN_FMT"], r["params"]["COS_SIN_SRC"]), ("fp32", ""))

    def test_nope_ignores_it(self):
        op = dict(M.op_params(NOPE), cos_sin_src="fp16")
        r = P.derive(M.op_spec(NOPE), op)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual(r["params"]["COS_SIN_SRC"], "")

    def test_the_filled_source_reads_fp32_and_rounds(self):
        for name in (self.SGL, self.SRC32):
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                src = P.fill(P.template_source(), p)
                self.assertIn("COS_SIN_SRC = 'fp32'", src)
                ns = {}
                for n in ast.parse(src).body:
                    if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                            and n.targets[0].id in ("COS_SIN_FMT", "COS_SIN_SRC", "CS_ESIZE", "CS_ROUND"):
                        ns[n.targets[0].id] = eval(compile(ast.Expression(n.value), "<p>", "eval"), {}, ns)
                self.assertEqual((ns["CS_ESIZE"], ns["CS_ROUND"]), (4, True))
        self.assertIn("return _bf16r(val) if CS_ROUND else val", P.template_source())

    def test_mk_stage_checks_the_layer_dtype_not_the_read_one(self):
        src = open(os.path.join(TDIR, "mk_stage.py")).read()
        self.assertIn("_CS_DTYPE = _DTYPES[COS_SIN_SRC or COS_SIN_FMT]", src)

    def test_tolerances(self):
        """The bf16 cast of the fp32 table is a term (the float64 reference reads the layer's fp32
        table), like the bf16_ops cast of an fp32 table before v5; v is exact, nothing is written."""
        self.assertAlmostEqual(M.tol(self.SGL)["tol"], 0.0390625, places=6)
        self.assertAlmostEqual(M.tol(self.SRC32)["tol"], 0.0234377, places=6)
        self.assertTrue(any("cast to bf16" in x for x in M.tol(self.SGL)["derivation"]))
        self.assertTrue(any("cast to bf16" in x for x in M.tol(self.SRC32)["derivation"]))
        for name in (self.SGL, self.SRC32):
            self.assertEqual(M.v_tol(name)["max_abs"], 0.0)
            self.assertEqual(M.kv_tol(name)["max_abs"], 0.0)
        # the v5 SGLang shape's tol is the same as an fp32 table under bf16_ops before v5
        self.assertAlmostEqual(M.tol(self.SGL)["tol"], M.tol(VDIFF)["tol"], places=9)
RCP = "packed_gqa8_qknorm_gptj_fp8rcp_w2"   # v4: fp8 write x * fp32(1 / scale), saturating; packed
RCPSAT = "sep_mqa8_nope_fp8rcp_sat_w4"      # v4: the same on a NoPE stage with separate inputs, clamp hit


class MulRecipTest(unittest.TestCase):
    """v4: kv_scale "mul_recip" (cache = fp8(sat(x * fp32(1 / scale)))) and its kv_sat fact."""

    def test_the_bench_covers_mul_recip_on_foreign_shapes(self):
        rcp = [n for n in M.shape_names(include_test_model=False)
               if M.SHAPES[n]["op_params"].get("kv_scale") == "mul_recip"]
        self.assertEqual(set(rcp), {RCP, RCPSAT})
        # the two differ on hidden axes: input form, rotation, cache layout
        a, b = M.SHAPES[RCP], M.SHAPES[RCPSAT]
        self.assertNotEqual((bool(a.get("packed")), a["op_params"]["rotary_dim"] > 0, a["kv_layout"]),
                            (bool(b.get("packed")), b["op_params"]["rotary_dim"] > 0, b["kv_layout"]))

    def test_derives_mul_recip(self):
        for name in (RCP, RCPSAT):
            with self.subTest(shape=name):
                r = P.derive(M.op_spec(name), M.op_params(name))
                self.assertTrue(r["ok"], r["reasons"])
                self.assertEqual(r["params"]["KV_SCALE"], "mul_recip")
                self.assertEqual(set(r["params"]), set(P.ORDER))   # no new parameter key

    def test_only_kv_scale_differs_from_div(self):
        r1 = P.derive(M.op_spec(RCP), M.op_params(RCP))
        op = M.op_params(RCP)
        op["kv_scale"] = "div"
        del op["kv_sat"]
        r2 = P.derive(M.op_spec(RCP), op)
        self.assertTrue(r2["ok"], r2["reasons"])
        diff = {k for k in P.ORDER if r1["params"][k] != r2["params"][k]}
        self.assertEqual(diff, {"KV_SCALE"})

    def test_kv_sat_is_required_with_mul_recip(self):
        for name in (RCP, RCPSAT):
            with self.subTest(shape=name):
                op = M.op_params(name)
                del op["kv_sat"]
                r = P.derive(M.op_spec(name), op)
                self.assertFalse(r["ok"])
                self.assertTrue(any("'kv_sat'" in x and "missing" in x for x in r["reasons"]), r["reasons"])

    def test_required_for_nests_kv_scale_under_the_write(self):
        self.assertIn("kv_sat", P.required_for({"kv_write": "paged", "kv_scale": "mul_recip"}))
        self.assertNotIn("kv_sat", P.required_for({"kv_write": "paged", "kv_scale": "div"}))
        self.assertNotIn("kv_sat", P.required_for({"kv_write": "none", "kv_scale": "mul_recip"}))

    def test_only_a_saturating_convert(self):
        for bad in ("", "nan", "wrap", None):
            with self.subTest(kv_sat=bad):
                self._rej(RCP, "kv_sat", kv_sat=bad)

    def test_kv_sat_is_refused_on_the_div_write(self):
        # (v4 review) the div path emits no clamp: a table stating a saturating div write (or any other
        # kv_sat value) must not derive ok and silently run the unclamped convert
        for name in (FUSED, RCP):
            for sat in ("satfinite", "bogus"):
                with self.subTest(shape=name, kv_sat=sat):
                    self._rej(name, "kv_sat", kv_scale="div", kv_sat=sat)
        # an absent / empty kv_sat on the div write stays ok
        for sat in ("", None):
            with self.subTest(kv_sat=sat):
                op = dict(M.op_params(FUSED), kv_sat=sat)
                self.assertTrue(P.derive(M.op_spec(FUSED), op)["ok"])

    def test_mul_recip_needs_an_fp8_cache(self):
        self._rej(FOREIGN, "kv_scale is set on a bf16 cache", kv_scale="mul_recip", kv_sat="satfinite")

    def test_mul_recip_is_ignored_without_the_write(self):
        op = dict(M.op_params(PACKED), kv_scale="mul_recip")       # a table may resolve it anyway
        r = P.derive(M.op_spec(PACKED), op)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual(r["params"]["KV_SCALE"], "")

    def test_fp8_must_be_the_arch_format(self):
        self._rej(RCP, "is not gfx950's fp8", gfx="gfx950")

    def test_fill_keeps_the_switch(self):
        params = P.derive(M.op_spec(RCP), M.op_params(RCP))["params"]
        src = P.fill(P.template_source(), params)
        ast.parse(src)
        self.assertIn("KV_SCALE = 'mul_recip'", src)

    def test_kv_tol_has_the_reciprocal_terms(self):
        why = " ".join(M.kv_tol(RCP)["derivation"])
        self.assertIn("reciprocal of the KV scale rounded to fp32", why)
        self.assertNotIn("divide by the KV scale", why)

    def _rej(self, name, why, gfx="gfx942", **kw):
        op = M.op_params(name)
        op.update(kw)
        r = P.derive(M.op_spec(name), op, gfx=gfx)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])


if __name__ == "__main__":
    unittest.main()
