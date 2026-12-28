"""mla_decode template, version 3: the ``kv_select`` variant (``"index_list"``: sparse MLA over an int32 index
list). Parameter derivation, rejections, skeleton ports, the fill, the bench's index lists, and (with torch)
the bench's native against its float64 reference. CPU only."""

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

GLM, FOREIGN = "glm51_tp4_sparse_bf16", "fp8_idx64_sep_w2"
OLD = [n for n in M.shape_names() if not M.is_index_list(n)]

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False


def _derive(name, spec=None, op_params=None, width=None):
    return P.derive(spec or M.op_spec(name, width=width), op_params if op_params is not None else M.op_params(name),
                    gfx="gfx942", width=width)


class DeriveIndexListTest(unittest.TestCase):
    def _rejects(self, name, why, *, spec=None, op_params=None):
        r = _derive(name, spec=spec, op_params=op_params)
        self.assertFalse(r["ok"])
        self.assertTrue(any(why in x for x in r["reasons"]), r["reasons"])
        return r

    def test_index_list_shapes_derive(self):
        for name, nsel in ((GLM, 2048), (FOREIGN, 64)):
            with self.subTest(shape=name):
                r = _derive(name)
                self.assertTrue(r["ok"], r["reasons"])
                p = r["params"]
                self.assertEqual(p["KV_SELECT"], "index_list")
                self.assertEqual(p["N_SEL"], nsel)
                self.assertEqual(p["IDX_PORT"], M.IDX_PORT)
                self.assertEqual(set(p), set(P.ORDER))

    def test_glm_params_are_the_notes_facts(self):
        p = _derive(GLM)["params"]
        self.assertEqual((p["N_HEADS"], p["NOPE"], p["ROPE"], p["LATENT"], p["V_DIM"]), (16, 192, 64, 512, 256))
        self.assertEqual((p["KV_FMT"], p["KV_SCALE"], p["BLOCK_SIZE"]), ("bf16", "", 16))
        self.assertEqual((p["KV_PAGE_STRIDE"], p["KV_POS_STRIDE"], p["KV_ROPE_OFFSET"]), (16 * 576, 576, 512))
        self.assertEqual(p["SCALE"], 0.0625)
        self.assertEqual((p["SPLITS_MAX"], p["SPLIT_WORK"]), (304, 128))
        self.assertEqual(p["ABSORB_OUT"], "in_kernel")

    def test_old_shapes_are_contiguous_at_off_values(self):
        for name in OLD:
            with self.subTest(shape=name):
                p = _derive(name)["params"]
                self.assertEqual((p["KV_SELECT"], p["N_SEL"], p["IDX_PORT"]), ("contiguous", 0, ""))
                self.assertIn(p["KV_SELECT"], P.OFF_VALUES["KV_SELECT"])
                explicit = _derive(name, op_params=dict(M.op_params(name), kv_select="contiguous"))
                self.assertEqual(explicit["params"], p)
                self.assertEqual(explicit["estimate"], _derive(name)["estimate"])

    def test_kv_select_is_optional_not_conditional(self):
        self.assertIn("kv_select", P.OPTIONAL)
        self.assertNotIn("kv_select", P.REQUIRED)
        self.assertNotIn("kv_select", P.required_for({"kv_select": "index_list"}, M.op_spec(GLM)))

    def test_unknown_kv_select(self):
        self._rejects(OLD[0], "kv_select 'sparse'", op_params=dict(M.op_params(OLD[0]), kv_select="sparse"))

    def test_index_list_needs_the_int32_port(self):
        s = M.op_spec(GLM)
        s["inputs"] = [x for x in s["inputs"] if x["name"] != M.IDX_PORT]
        self._rejects(GLM, "no int32 input", spec=s)

    def test_contiguous_rejects_an_int32_input(self):
        s = M.op_spec(GLM)
        self._rejects(GLM, "needs kv_select = 'index_list'", spec=s,
                      op_params={k: v for k, v in M.op_params(GLM).items() if k != "kv_select"})

    def test_n_sel_multiple_of_16_and_constant(self):
        for shape in ("[1, 2040]", "[1, k]", "[1, 1, 2048]"):
            with self.subTest(shape=shape):
                s = M.op_spec(GLM)
                next(x for x in s["inputs"] if x["name"] == M.IDX_PORT)["shape"] = shape
                self._rejects(GLM, "is not [rows, N_SEL]", spec=s)

    def test_index_port_is_a_handoff(self):
        s = M.op_spec(GLM)
        s["skeleton"] = {"inputs": {M.IDX_PORT: {"kind": "layer_input"}}}
        self._rejects(GLM, "the index list is the indexer stage's hand-off", spec=s)

    def test_two_int32_inputs(self):
        s = M.op_spec(GLM)
        s["inputs"].append(dict(next(x for x in s["inputs"] if x["name"] == M.IDX_PORT), name="positions"))
        r = _derive(GLM, spec=s)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual(r["params"]["IDX_PORT"], M.IDX_PORT)
        for x in s["inputs"]:
            if x["name"] == M.IDX_PORT:
                x["name"] = "sel"
        self._rejects(GLM, "which one is the index list", spec=s)

    def test_index_port_name_must_not_shadow_the_code(self):
        s = M.op_spec(GLM)
        next(x for x in s["inputs"] if x["name"] == M.IDX_PORT)["name"] = "idx"
        self._rejects(GLM, "collides with a name in the template's code", spec=s)

    def test_vgpr_estimate_of_the_index_walk(self):
        # v 256 with a one-row W_UV prefetch: the whole register file (AGPR spill, see params.WUV_PREFETCH_WORDS)
        self.assertEqual(_derive(GLM)["estimate"]["vgpr"], P.VGPR_MAX)
        self.assertEqual(_derive(FOREIGN)["estimate"]["vgpr"], P.VGPR_CVT + P.VGPR_IDX)

    def test_vgpr_estimate_bounds_the_measured_builds(self):
        # .amdhsa_next_free_vgpr of the gfx942 builds, gate/i3_gate_new1 resources leg (256 threads)
        for name, vgpr in ((GLM, 506), (FOREIGN, 300)):
            with self.subTest(shape=name):
                self.assertGreaterEqual(_derive(name)["estimate"]["vgpr"], vgpr)

    def test_tp_refused_for_index_list_too(self):
        r = P.derive(dict(copy.deepcopy(M.op_spec(GLM)), tp=4), M.op_params(GLM))
        self.assertFalse(r["ok"])


class PortsFillTest(unittest.TestCase):
    def test_skeleton_ports(self):
        p = _derive(GLM)["params"]
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["inputs"][M.IDX_PORT], {"unit": {"dim": 1, "size": 16}, "tiles": 128, "kind": "handoff"})
        self.assertEqual(sp["tasks"], 16 + 128 + 16)
        for name in OLD:
            sp = P.skeleton_ports(_derive(name)["params"])
            self.assertNotIn(M.IDX_PORT, sp["inputs"])
            self.assertEqual(len(sp["inputs"]), 4)

    def test_fill_index_list(self):
        params = dict(_derive(GLM)["params"], IDX_PORT="sel_in")
        src = P.fill(P.template_source(), params, device_fn="stage_sparse_attn")
        self.assertIn('io.wait_all("sel_in", THREADS)', src)
        self.assertNotRegex(src, r"\bport_idx\b")
        self.assertRegex(src, r"\bsel_in=None\b")
        compile(src, "filled", "exec")

    def test_fill_contiguous_drops_the_index_wait(self):
        for name in OLD:
            src = P.fill(P.template_source(), _derive(name)["params"], device_fn="stage_x")
            self.assertNotIn("index hand-off waits", src)
            self.assertNotRegex(src, r'io\.\w+\("port_idx"')
            compile(src, "filled", "exec")

    def test_every_io_call_names_a_port(self):
        for name in (GLM, FOREIGN):
            params = _derive(name)["params"]
            src = P.fill(P.template_source(), params, device_fn="stage_x")
            ports = {params[k] for k in P.PORT_ARGS.values()}
            for m in re.finditer(r"io\.(wait|wait_all|publish)\(\"([^\"]+)\"", src):
                self.assertIn(m.group(2), ports, m.group(0))


class BenchTest(unittest.TestCase):
    def test_op_spec_index_port(self):
        s = M.op_spec(FOREIGN)
        x = next(x for x in s["inputs"] if x["name"] == M.IDX_PORT)
        self.assertEqual((x["dtype"], x["shape"]), ("int32", "[2, 64]"))

    def test_split_rule_on_the_walk(self):
        p = M.op_params(GLM)
        # aiter sparse: min(next_pow2(max(1, min(L, 2048) // 128)), CUs)
        for ctx, want in ((1024, 8), (20480, 16), (131072, 16)):
            self.assertEqual(M.n_splits(p, M.walk_lens(GLM, M.row_lens(GLM, ctx, 1))), want)
        self.assertEqual(M.walk_lens(OLD[0], [5000]), [5000])

    def test_tolerance_counts_the_selected_entries(self):
        full = M.tol(GLM)["tol"]
        orig = M.is_index_list
        try:
            M.is_index_list = lambda name: False
            dense = M.tol(GLM)["tol"]
        finally:
            M.is_index_list = orig
        self.assertLess(full, dense)

    @unittest.skipUnless(HAVE_TORCH, "torch")
    def test_index_rows_are_canonical(self):
        for name in (GLM, FOREIGN):
            s = M.SHAPES[name]
            for ctx in M.contexts(name):
                for seed in (0, 3):
                    w = M.widths(name)[0]
                    t = M.index_rows(name, ctx, w, seed)
                    self.assertEqual(tuple(t.shape), (w, s["n_sel"]))
                    for r, L in enumerate(M.row_lens(name, ctx, w)):
                        row = [int(v) for v in t[r]]
                        sel = [v for v in row if v >= 0]
                        k = max(1, min(L, s["n_sel"]) - (s["idx_short"] if r else 0))
                        self.assertEqual(len(sel), k)
                        self.assertEqual(row[:k], sel)                      # -1 padding last
                        self.assertEqual(sel, sorted(set(sel)))             # ascending, distinct
                        self.assertTrue(all(0 <= v < L for v in sel))
                        if k >= L:
                            self.assertEqual(sel, list(range(L)))
                        elif seed % 4 != 3:
                            self.assertIn(L - 1, sel)
                        else:
                            self.assertNotIn(L - 1, sel)

    @unittest.skipUnless(HAVE_TORCH, "torch")
    def test_native_matches_ref64_on_cpu(self):
        L = _load_lib()
        name = FOREIGN
        t = M.tol(name)["tol"]
        layer = M.Layer(name, "cpu")
        for ctx in (3, 40):
            kv = M.make_kv(name, ctx, 2, "cpu")
            x = M.make_inputs(name, ctx, 2, "cpu", seed=1)
            M.kv_reset(name, kv)
            got = M.native(name)(layer, **x, kv=kv)[0]
            ref, rcache = M.ref64(name, layer, x, kv)
            self.assertLess(L.max_rel_err(got.float(), ref), t / 4)
            self.assertEqual(L.max_rel_err(M.kv_readback(name, kv), rcache), 0.0)
            # a wrong index list (entries + 1) is far outside the tolerance
            bad = x[M.IDX_PORT].clone()
            bad[bad >= 0] += 1
            for r, n in enumerate(kv.lens):
                bad[r][bad[r] >= n] = n - 1
            fr = M._ref64(name, layer, dict(x, **{M.IDX_PORT: bad}), kv)[0]
            self.assertGreater(L.max_rel_err(got.float(), fr), t)


def _load_lib():
    spec = importlib.util.spec_from_file_location(
        "ref_stage_lib", os.path.join(TDIR, "..", "..", "..", "skills", "layer-contract", "tools", "ref_stage_lib.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ref_stage_lib"] = mod
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    unittest.main()
