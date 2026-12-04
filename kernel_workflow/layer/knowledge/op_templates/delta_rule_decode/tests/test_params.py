"""delta_rule_decode template: parameter derivation, rejections and the source fill (CPU, stdlib only)."""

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
GDN = "gdn_hk4_hv8_bf16state"              # per-head gate, GQA, bf16 state with slot gaps, flat out
PAD = "gdn_hk2_hv4_w2_fp32state_pad"       # aiter padding rule, 3-D out, flat z, fp32 params
KDA = "kda_h8_w2_channel_lb"               # per-channel lower-bounded gate, sigmoid norm
KV = "kda_h4_dk64_softplus_kvstate_pad"    # k-major state, dk 64, flat gate


def _spec(name, **ports):
    """op_spec of ``name`` with some ports' shapes / names / dtypes replaced: ports={role_name: dict}."""
    s = copy.deepcopy(M.op_spec(name))
    for x in s["inputs"] + s["outputs"]:
        if x["name"] in ports:
            x.update(ports[x["name"]])
    return s


class DeriveTest(unittest.TestCase):
    def test_every_bench_shape_fits(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                r = P.derive(M.op_spec(name), M.op_params(name), gfx="gfx942")
                self.assertTrue(r["ok"], r["reasons"])
                p, e = r["params"], r["estimate"]
                self.assertEqual(set(p), set(P.ORDER))
                # U5: every bench shape splits its value heads over several blocks
                self.assertGreater(p["VSPLIT"], 1)
                self.assertEqual(e["tasks"], M.SHAPES[name]["n_v_heads"] * p["VSPLIT"])
                self.assertEqual(e["scratch_bytes"], 0)
                self.assertGreater(e["lds_bytes"], 0)
                nw = p["THREADS"] // 64
                words = p["WIDTH"] * p["N_V_HEADS"] * (p["V_DIM"] + p["VSPLIT"] * nw) + p["N_V_HEADS"]
                self.assertEqual(e["ws_bytes"], (4 * words + 15) // 16 * 16)

    def test_v_split_policy(self):
        # the largest power of two up to VSPLIT_MAX leaving each wave >= VSPLIT_MIN_ROWS rows
        self.assertEqual(P._vsplit(128, 4), 8)
        self.assertEqual(P._vsplit(64, 4), 4)
        self.assertEqual(P._vsplit(128, 8), 4)
        self.assertEqual(P._vsplit(128, 1), 16)
        self.assertEqual(P._vsplit(8, 4), 1)          # 2 rows per wave: no split
        self.assertEqual(P._vsplit(96, 4), 4)         # 8 splits would leave 3 rows per wave
        for dv, nw in ((128, 4), (64, 4), (256, 4), (192, 4), (128, 8)):
            vs = P._vsplit(dv, nw)
            self.assertEqual(dv % (vs * nw), 0)
            self.assertGreaterEqual(dv // (vs * nw), min(P.VSPLIT_MIN_ROWS, dv // nw))

    def test_state_vec(self):
        r = {n: P.derive(M.op_spec(n), M.op_params(n))["params"] for n in M.shape_names()}
        self.assertEqual(r[GDN]["STATE_VEC"], 8)       # bf16, k contiguous: 16 bytes
        self.assertEqual(r[PAD]["STATE_VEC"], 4)       # fp32
        self.assertEqual(r[KV]["STATE_VEC"], 1)        # k-major: a lane's columns are not contiguous
        op = M.op_params(PAD)
        op["state_strides"] = dict(op["state_strides"], slot=op["state_strides"]["slot"] + 2)
        self.assertEqual(P.derive(M.op_spec(PAD), op)["params"]["STATE_VEC"], 2)   # 8-byte aligned slots

    def test_the_bench_has_shapes_beyond_the_development_model(self):
        self.assertGreaterEqual(len(M.shape_names(include_test_model=False)), 2)
        # and they differ on hidden axes, not only in size
        ops = [M.op_params(n) for n in M.shape_names(include_test_model=False)]
        for key in ("gate_granularity", "gate_fn", "state_fmt", "pad_index_max", "norm_act"):
            self.assertGreater(len({str(o[key]) for o in ops}), 1, key)
        self.assertGreater(len({str(o["state_strides"]["col"]) for o in ops}), 1)

    def test_shapes_come_from_the_spec_and_switches_from_op_params(self):
        p = P.derive(M.op_spec(GDN), M.op_params(GDN))["params"]
        self.assertEqual((p["N_K_HEADS"], p["N_V_HEADS"], p["K_DIM"], p["V_DIM"]), (4, 8, 128, 128))
        self.assertEqual((p["GATE_PER_CHANNEL"], p["GATE_FN"], p["STATE_FMT"], p["PAD_INDEX_MAX"], p["OUT_RANK"]),
                         (False, "softplus", "bf16", 0, 2))
        self.assertEqual((p["STATE_SLOT_STRIDE"], p["STATE_ROW_STRIDE"], p["STATE_COL_STRIDE"]),
                         (8 * 128 * 128 + 4096, 128, 1))
        p = P.derive(M.op_spec(KDA), M.op_params(KDA))["params"]
        self.assertEqual((p["GATE_PER_CHANNEL"], p["A_COLS"], p["GATE_FN"], p["GATE_LOWER_BOUND"], p["NORM_ACT"]),
                         (True, 128, "lower_bound_sigmoid", -5.0, "sigmoid"))
        self.assertEqual((p["A_PORT"], p["B_PORT"], p["Z_PORT"], p["OUT_PORT"]), ("g", "beta", "g2", "o"))
        p = P.derive(M.op_spec(KV), M.op_params(KV))["params"]
        self.assertEqual((p["STATE_ROW_STRIDE"], p["STATE_COL_STRIDE"], p["K_DIM"]), (1, 64, 64))

    def test_the_skeleton_sets_threads(self):
        s = M.op_spec(GDN)
        s["skeleton"] = {"threads": 512}
        r = P.derive(s, M.op_params(GDN))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual(r["params"]["THREADS"], 512)
        self.assertEqual(r["params"]["VSPLIT"], 4)
        self.assertEqual(r["estimate"]["rows_per_wave"], 4)

    def _rejects(self, name, why, *, spec=None, op_params=None):
        r = P.derive(spec or M.op_spec(name), op_params if op_params is not None else M.op_params(name))
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])

    def _op(self, name, **kw):
        op = M.op_params(name)
        op.update(kw)
        return op

    def test_every_backend_fact_is_required(self):
        for name in (GDN, KDA):
            for key in P.required_for(M.op_params(name)):
                with self.subTest(shape=name, missing=key):
                    op = M.op_params(name)
                    del op[key]
                    self._rejects(name, "missing", op_params=op)

    def test_conditional_keys(self):
        self.assertIn("softplus_threshold", P.required_for({"gate_fn": "softplus"}))
        self.assertNotIn("gate_lower_bound", P.required_for({"gate_fn": "softplus"}))
        self.assertIn("gate_lower_bound", P.required_for({"gate_fn": "lower_bound_sigmoid"}))
        self.assertIn("l2norm_eps", P.required_for({"qk_norm": "l2"}))
        self.assertNotIn("l2norm_eps", P.required_for({"qk_norm": "none"}))
        # the switch's other branch does not need its keys
        op = self._op(GDN, qk_norm="none")
        del op["l2norm_eps"]
        self.assertTrue(P.derive(M.op_spec(GDN), op)["ok"])
        op = self._op(KDA, gate_fn="softplus", softplus_threshold=20.0)
        del op["gate_lower_bound"]
        self.assertTrue(P.derive(M.op_spec(KDA), op)["ok"])
        for sw, val in P.CONDITIONAL_REQUIRED.items():
            for v, keys in val.items():
                self.assertTrue(set(keys) <= set(P.required_for({sw: v})))

    def test_missing_ports(self):
        for role, pname in (("q", "q"), ("k", "k"), ("v", "v"), ("a", "a"), ("b", "b"), ("z", "z")):
            with self.subTest(port=role):
                s = M.op_spec(GDN)
                s["inputs"] = [x for x in s["inputs"] if x["name"] != pname]
                self._rejects(GDN, "no ", spec=s)
        s = M.op_spec(GDN)
        s["outputs"] = []
        self._rejects(GDN, "no output", spec=s)

    def test_extra_ports(self):
        s = M.op_spec(GDN)
        s["outputs"] = s["outputs"] + [dict(s["outputs"][0], name="state_out")]
        self._rejects(GDN, "produces one", spec=s)
        s = M.op_spec(GDN)
        s["inputs"] = s["inputs"] + [{"name": "conv_state", "shape": "[1, 3, 3072]", "dtype": "bf16"}]
        self._rejects(GDN, "reads nothing else", spec=s)

    def test_qkv_must_be_heads(self):
        self._rejects(GDN, "is not [rows, heads, dim]", spec=_spec(GDN, q={"shape": "[1, 512]"}))
        self._rejects(GDN, "q and k share", spec=_spec(GDN, q={"shape": "[1, 2, 128]"}))

    def test_head_grouping(self):
        self._rejects(GDN, "do not divide", spec=_spec(GDN, q={"shape": "[1, 3, 128]"}, k={"shape": "[1, 3, 128]"}))

    def test_dtypes(self):
        self._rejects(GDN, "reads bf16", spec=_spec(GDN, v={"dtype": "fp32"}))
        self._rejects(GDN, "writes bf16", spec=_spec(GDN, out={"dtype": "fp32"}))

    def test_port_shapes(self):
        self._rejects(GDN, "is not [rows, 8, 128]", spec=_spec(GDN, z={"shape": "[1, 8, 64]"}))
        self._rejects(GDN, "neither", spec=_spec(GDN, a={"shape": "[1, 7]"}))
        self._rejects(GDN, "output", spec=_spec(GDN, out={"shape": "[1, 8, 64]"}))

    def test_tiles_must_not_cut_heads(self):
        # dv 24: a flat z of 8 x 24 columns is tiled by 16, which cuts heads
        s = _spec(GDN, v={"shape": "[1, 8, 24]"}, z={"shape": "[1, 192]"}, out={"shape": "[1, 8, 24]"})
        self._rejects(GDN, "cut through", spec=s)
        # dv 8 with a flat output: a 16-column tile holds two heads (two tasks would publish it)
        s = _spec(GDN, v={"shape": "[1, 8, 8]"}, z={"shape": "[1, 8, 8]"}, out={"shape": "[1, 64]"})
        self._rejects(GDN, "published by two tasks", spec=s)

    def test_port_names(self):
        # an output named like an input (the device function takes both as keyword arguments)
        self._rejects(GDN, "not distinct", spec=_spec(GDN, out={"name": "v", "shape": "[1, 1024]"}))
        # a port named like an identifier of the template's code: 'beta' is recognised as b, so rename
        # the role-recognised port after derive's lookup by using the output (any name is accepted there)
        self._rejects(GDN, "clash", spec=_spec(GDN, out={"name": "lane"}))
        self._rejects(GDN, "clash", spec=_spec(GDN, out={"name": "math"}))
        self._rejects(GDN, "not identifiers", spec=_spec(GDN, out={"name": "class"}))
        self._rejects(GDN, "not identifiers", spec=_spec(GDN, out={"name": "o-1"}))

    def test_switch_values(self):
        for key, bad in (("gate_granularity", "group"), ("beta_fn", "tanh"), ("state_fmt", "fp16"),
                         ("o_fmt", "fp8"), ("norm_act", "gelu"), ("norm_weight_fmt", "fp16"),
                         ("dt_bias_fmt", "fp8"), ("head_map", "cyclic")):
            with self.subTest(key=key):
                self._rejects(GDN, f"{key} {bad!r} is not one of", op_params=self._op(GDN, **{key: bad}))
        self._rejects(GDN, "gate_fn 'exp' is not one of", op_params=self._op(GDN, gate_fn="exp"))
        self._rejects(GDN, "qk_norm 'rms' is not one of", op_params=self._op(GDN, qk_norm="rms"))
        self._rejects(GDN, "cut the conv into its own stage", op_params=self._op(GDN, conv="in_kernel"))

    def test_gate_granularity_must_match_the_gate_input(self):
        self._rejects(GDN, "'channel' but the gate input", op_params=self._op(GDN, gate_granularity="channel"))
        self._rejects(KDA, "'head' but the gate input", op_params=self._op(KDA, gate_granularity="head"))

    def test_numbers(self):
        self._rejects(GDN, "scale", op_params=self._op(GDN, scale=0.0))
        self._rejects(GDN, "not a finite number", op_params=self._op(GDN, scale=float("nan")))
        self._rejects(GDN, "norm_eps", op_params=self._op(GDN, norm_eps=-1e-6))
        self._rejects(GDN, "not a finite number", op_params=self._op(GDN, softplus_threshold=float("inf")))
        self._rejects(KDA, "must be negative", op_params=self._op(KDA, gate_lower_bound=0.5))
        self._rejects(GDN, "is negative", op_params=self._op(GDN, l2norm_eps=-1.0))
        self._rejects(GDN, "not a finite number", op_params=self._op(GDN, scale=True))

    def test_pad_index_max_is_an_int(self):
        self._rejects(GDN, "pad_index_max", op_params=self._op(GDN, pad_index_max=0.0))
        self._rejects(GDN, "pad_index_max", op_params=self._op(GDN, pad_index_max=False))

    def test_state_strides(self):
        good = M.state_strides(GDN)
        for bad in ({"slot": 1, "head": 2, "row": 3}, dict(good, col=0), dict(good, row=-1),
                    dict(good, row=True), "contiguous"):
            with self.subTest(strides=bad):
                self._rejects(GDN, "state_strides", op_params=self._op(GDN, state_strides=bad))
        self._rejects(GDN, "overlap", op_params=self._op(GDN, state_strides=dict(good, row=64)))
        self._rejects(GDN, "shorter than one slot", op_params=self._op(GDN, state_strides=dict(good, slot=1000)))

    def test_threads_and_dims(self):
        s = M.op_spec(GDN)
        s["skeleton"] = {"threads": 96}
        self._rejects(GDN, "not a positive multiple of 64", spec=s)
        s = _spec(GDN, q={"shape": "[1, 4, 96]"}, k={"shape": "[1, 4, 96]"})
        self._rejects(GDN, "is not a multiple of 64", spec=s)
        s = _spec(GDN, q={"shape": "[1, 4, 320]"}, k={"shape": "[1, 4, 320]"})
        self._rejects(GDN, "is not a multiple of 64", spec=s)
        s = _spec(GDN, v={"shape": "[1, 8, 66]"}, z={"shape": "[1, 8, 66]"}, out={"shape": "[1, 8, 66]"})
        self._rejects(GDN, "does not split over", spec=s)
        # one wave, dv 130: the only split (2) leaves 65 rows per wave, more than a lane can hold
        s = _spec(GDN, v={"shape": "[1, 8, 130]"}, z={"shape": "[1, 8, 130]"}, out={"shape": "[1, 8, 130]"})
        s["skeleton"] = {"threads": 64}
        self._rejects(GDN, "rows per wave", spec=s)
        s = M.op_spec(GDN)
        s["skeleton"] = {"threads": 64}               # v1 refused this (128 rows per wave); v2 splits 16 ways
        r = P.derive(s, M.op_params(GDN))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["VSPLIT"], r["estimate"]["rows_per_wave"]), (16, 8))

    def test_estimate_covers_the_measured_vgprs(self):
        # U5 ISA dumps (gfx942, 256 threads), template.md "Resources"
        measured = {GDN: 64, PAD: 96, KDA: 96, KV: 93}
        for name, vgpr in measured.items():
            with self.subTest(shape=name):
                e = P.derive(M.op_spec(name), M.op_params(name))["estimate"]
                self.assertGreaterEqual(e["vgpr"], vgpr)
                self.assertLessEqual(e["vgpr"], vgpr + 24)        # honest, not padded into rejection

    def test_budgets(self):
        s = M.op_spec(GDN)
        s["skeleton"] = {"threads": 256, "budget": {"vgpr": 32}}
        self._rejects(GDN, "VGPRs over the skeleton's budget", spec=s)
        s["skeleton"] = {"threads": 256, "budget": {"vgpr": 256, "lds_bytes": 8}}
        self._rejects(GDN, "LDS bytes over", spec=s)


class PortsTest(unittest.TestCase):
    def _tiles(self, unit, per, head):
        """Python model of the device code's _tile_list."""
        tc = per if unit == 1 else unit
        if per % tc == 0:
            n = per // tc
            return [head * n + c for c in range(n)]
        return [head // (tc // per)]

    def test_ports_units_and_tasks(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                sp = P.skeleton_ports(p)
                s = M.SHAPES[name]
                self.assertEqual(sp["tasks"], s["n_v_heads"] * p["VSPLIT"])
                for x in M.op_spec(name)["inputs"]:
                    self.assertEqual(sp["inputs"][x["name"]]["kind"], "handoff")
                for role, (pname, rank) in s["ports"].items():
                    ports = sp["outputs"] if role == "out" else sp["inputs"]
                    u = ports[pname]["unit"]
                    if rank == 3:
                        self.assertEqual(u, {"dim": 1, "size": 1})

    def _run_tasks(self, p, order):
        """Python model of the device task loop: task t = (head t // VSPLIT, split t % VSPLIT) waits for its
        head's input tiles, owns its split's state rows, counts itself in on the head's counter; the
        head's last arrival publishes the head's output tiles (every task calls publish, only the last
        one's is enabled). Returns (published tiles, state rows owned per (head, row), waits, counters)."""
        vs, hv, dv = p["VSPLIT"], p["N_V_HEADS"], p["V_DIM"]
        rps = dv // vs
        grp = hv // p["N_K_HEADS"]
        cnt = [0] * hv
        published, owners, waits = [], {}, []
        for t in order:
            h, j = divmod(t, vs)
            for role, per, head in (("Q", p["K_DIM"], h // grp), ("K", p["K_DIM"], h // grp),
                                    ("V", dv, h), ("A", p["A_COLS"], h), ("B", 1, h), ("Z", dv, h)):
                waits.append((role, self._tiles(p[f"{role}_UNIT"], per, head)))
            for i in range(j * rps, (j + 1) * rps):
                owners[(h, i)] = owners.get((h, i), 0) + 1
            old, cnt[h] = cnt[h], cnt[h] + 1
            if vs == 1 or old == vs - 1:
                cnt[h] = 0
                published += self._tiles(p["OUT_UNIT"], dv, h)
        return published, owners, waits, cnt

    def test_every_output_tile_is_published_exactly_once_and_waits_are_in_range(self):
        import random
        rng = random.Random(5)
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                sp = P.skeleton_ports(p)
                n_out = sp["outputs"][p["OUT_PORT"]]["tiles"]
                tasks = list(range(sp["tasks"]))
                # any arrival order (blocks finish in any order; grid-stride with 1 / 7 / 304 blocks)
                for order in [tasks, tasks[::-1]] + [rng.sample(tasks, len(tasks)) for _ in range(20)]:
                    pub, owners, waits, cnt = self._run_tasks(p, order)
                    self.assertEqual(sorted(pub), list(range(n_out)))          # each tile exactly once
                    self.assertEqual(cnt, [0] * p["N_V_HEADS"])                # counters left zero
                    # every state row of every head has exactly one owner
                    self.assertEqual(owners, {(h, i): 1 for h in range(p["N_V_HEADS"])
                                              for i in range(p["V_DIM"])})
                    for role, ts in waits:
                        n = sp["inputs"][p[f"{role}_PORT"]]["tiles"]
                        self.assertTrue(all(0 <= t < n for t in ts), role)


class SourceTest(unittest.TestCase):
    def test_render_round_trips(self):
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                block = P.render(p)
                ns = {}
                exec(compile(block, "<block>", "exec"), ns)
                self.assertEqual({k: ns[k] for k in P.ORDER}, p)

    def test_fill_parses_and_renames(self):
        src = P.template_source()
        self.assertTrue(P.BLOCK_RE.search(src))
        for name in M.shape_names():
            with self.subTest(shape=name):
                p = P.derive(M.op_spec(name), M.op_params(name))["params"]
                out = P.fill(src, p, device_fn="stage_my_delta")
                tree = ast.parse(out)
                fns = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
                self.assertIn("stage_my_delta", fns)
                self.assertNotIn("stage_delta_rule_decode", out)
                self.assertNotRegex(out, r"\bport_[a-z]+\b")
                for key in P.PORT_ARGS:
                    self.assertIn(f'"{p[key]}"', out)          # io.wait / publish literals
                ns = {}
                exec(compile(P.BLOCK_RE.search(out).group(0), "<b>", "exec"), ns)
                self.assertEqual(ns["N_V_HEADS"], p["N_V_HEADS"])
                fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "stage_my_delta")
                kw = {a.arg for a in fn.args.kwonlyargs}
                self.assertTrue({p[k] for k in P.PORT_ARGS} <= kw)

    def test_fill_without_a_block_fails(self):
        with self.assertRaises(ValueError):
            P.fill("x = 1\n", P.derive(M.op_spec(GDN), M.op_params(GDN))["params"])

    def test_fill_keeps_the_name_without_device_fn(self):
        p = P.derive(M.op_spec(GDN), M.op_params(GDN))["params"]
        self.assertIn("def stage_delta_rule_decode(", P.fill(P.template_source(), p))

    def test_no_model_names_in_the_template(self):
        pat = re.compile(r"mimo|qwen|deepseek|kimi|muse|3712|3392", re.I)
        for f in ("stage_delta_rule_decode.py", "mk_stage.py", "params.py"):
            with open(os.path.join(TDIR, f)) as fh:
                self.assertIsNone(pat.search(fh.read()), f)

    def test_tolerances(self):
        for name in M.shape_names():
            t, st = M.tol(name), M.state_tol(name)
            self.assertGreater(t["tol"], 0)
            self.assertGreater(st["tol"], 0)
            self.assertTrue(t["derivation"] and st["derivation"])
            spec = M.stage_spec(name)
            self.assertEqual(spec["state_write"]["name"], "ssm_state")
            self.assertTrue(spec["kv"])



class TpWriteRefusedTest(unittest.TestCase):
    """U1: a tp > 1 stage that writes the recurrent state write is refused by derive (the multi-rank bench sums row-parallel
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
