"""decode_attention version 8: kv_select "block_list" (a block-sparse attention over the blocks an indexer selected,
vLLM MiniMax-M3 Path A) and partial_fmt (bf16 segment partials merged by log-sum-exp). CPU; the bench / reference
checks need torch and are skipped without it."""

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

MM = "minimax_m3_sparse_fold_bf16_long"
FG = "blocklist_gqa8_fp8_perhead_pad_w2"
BL = (MM, FG)
OFF = {"KV_SELECT": "contiguous", "SEL_PORT": "", "SEL_BLOCK": 0, "SEL_N": 0, "SEL_PER_HEAD": False,
       "PARTIAL_FMT": ""}


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def _derive(name, spec=None, **over):
    op = dict(M.op_params(name), **over)
    for k in [k for k, v in over.items() if v is None]:
        del op[k]
    return P.derive(spec if spec is not None else M.op_spec(name), op)


def _spec_with_sel(name, shape=None, dtype="int32", sel_name=None):
    s = copy.deepcopy(M.op_spec(name))
    for x in s["inputs"]:
        if x["name"] == M.SHAPES[name]["sel"]["name"]:
            if shape is not None:
                x["shape"] = shape
            x["dtype"] = dtype
            if sel_name is not None:
                x["name"] = sel_name
    return s


class DeriveTest(unittest.TestCase):
    def test_the_block_list_shapes_derive(self):
        r = _derive(MM)
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        self.assertEqual({k: p[k] for k in OFF}, {"KV_SELECT": "block_list", "SEL_PORT": "topk_indices",
                                                   "SEL_BLOCK": 128, "SEL_N": 16, "SEL_PER_HEAD": False,
                                                   "PARTIAL_FMT": "bf16"})
        # 16 segments of one entry -> one task per segment, query heads narrowed to 64 tasks
        self.assertEqual((p["SPLIT"], p["QGROUP"], p["TILE"], p["SEGMENTS"]), (16, 4, 128, 16))
        self.assertEqual(r["estimate"]["tasks"], 64)
        self.assertEqual(r["estimate"]["scratch"][0]["elems"], P.scratch_elems(p))
        r = _derive(FG)
        self.assertTrue(r["ok"], r["reasons"])
        p = r["params"]
        self.assertEqual({k: p[k] for k in OFF}, {"KV_SELECT": "block_list", "SEL_PORT": "block_ids",
                                                   "SEL_BLOCK": 64, "SEL_N": 8, "SEL_PER_HEAD": True,
                                                   "PARTIAL_FMT": "bf16"})
        self.assertEqual((p["SPLIT"], p["SEGMENTS"], p["N_KV_HEADS"]), (4, 4, 2))

    def test_every_older_shape_keeps_the_new_keys_off(self):
        for name in M.shape_names():
            if name in BL:
                continue
            with self.subTest(shape=name):
                p = _derive(name)["params"]
                self.assertEqual({k: p[k] for k in OFF}, OFF)
        self.assertEqual(P.OFF_VALUES["KV_SELECT"], ("contiguous",))
        # an explicit "contiguous" is the absent key
        name = "mimo_full_fold_fp8_long"
        self.assertEqual(_derive(name, kv_select="contiguous")["params"], _derive(name)["params"])

    def test_select_block_is_required_with_block_list(self):
        self.assertEqual(P.CONDITIONAL_REQUIRED["kv_select"], {"block_list": ["select_block"]})
        self.assertIn("select_block", P.required_for({"kv_select": "block_list"}))
        self.assertNotIn("select_block", P.required_for({}))
        r = _derive(MM, select_block=None)
        self.assertFalse(r["ok"])
        self.assertTrue(any("select_block" in x for x in r["reasons"]), r["reasons"])

    def _refuses(self, name, needle, spec=None, **over):
        r = _derive(name, spec=spec, **over)
        self.assertFalse(r["ok"])
        self.assertTrue(any(needle in x for x in r["reasons"]), r["reasons"])

    def test_select_block_rules(self):
        self._refuses(MM, "power of two", select_block=96, tile=96)
        self._refuses(MM, "power of two", select_block=32, tile=32, block_size=32,
                      kv_strides=dict(M.op_params(MM)["kv_strides"]))
        self._refuses(MM, "!= tile", tile=64)
        self._refuses(FG, "multiple of block_size", block_size=48)

    def test_what_the_block_sparse_backends_do_not_have(self):
        self._refuses(MM, "sliding window", window=256)
        self._refuses(MM, "sinks", sinks=True, sink_fmt="fp32")
        self._refuses(MM, "bt_rows", bt_rows="req_pool")
        self._refuses(MM, "split_merge", split_merge="lse")

    def test_the_selection_port(self):
        self._refuses(MM, "needs the selection", spec=_spec_with_sel(MM, sel_name="ids"))
        self._refuses(MM, "int32", spec=_spec_with_sel(MM, dtype="int64"))
        self._refuses(FG, "lists per row", spec=_spec_with_sel(FG, shape="[2, 3, 8]"))
        self._refuses(FG, "is not [rows, NB]", spec=_spec_with_sel(FG, shape="[2, 2, 8, 1]"))
        self._refuses(FG, "is not [rows, NB]", spec=_spec_with_sel(FG, shape="[2, 2, n]"))
        # the per-row form of the per-head shape is accepted (one list for both kv heads)
        r = _derive(FG, spec=_spec_with_sel(FG, shape="[2, 8]"))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertFalse(r["params"]["SEL_PER_HEAD"])

    def test_contiguous_refuses_a_selection_it_would_ignore(self):
        self._refuses(MM, "looks like a block selection", kv_select="contiguous", partial_fmt="")
        name = "mimo_full_fold_fp8_long"
        self._refuses(name, "select_block is set", select_block=128)
        self._refuses(name, "kv_select 'block_list' only", partial_fmt="bf16")

    def test_unknown_values(self):
        self._refuses(MM, "kv_select 'sparse'", kv_select="sparse")
        self._refuses(MM, "partial_fmt 'fp8'", partial_fmt="fp8")

    def test_a_bf16_partial_needs_one_task_per_segment(self):
        s = copy.deepcopy(M.op_spec(MM))
        s["perf"] = {"split": 8}
        self._refuses(MM, "one task per backend segment", spec=s)
        # a skeleton slot without the split's scratch cannot run it (no fallback to one task)
        s = copy.deepcopy(M.op_spec(MM))
        s["skeleton"] = {"threads": 256}
        self._refuses(MM, "one task per backend segment", spec=s)
        # ... with the scratch it can
        p = _derive(MM)["params"]
        s["skeleton"] = {"threads": 256, "scratch": {"split": {"dtype": "u32", "elems": {"1": P.scratch_elems(p)}}}}
        self.assertTrue(_derive(MM, spec=s)["ok"])
        # without the partial a block list may run in one task (the (m, l, acc) merge of its segments)
        s["skeleton"] = {"threads": 256}
        r = _derive(MM, spec=s, partial_fmt="")
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual(r["params"]["SPLIT"], 1)


class PortsTest(unittest.TestCase):
    def test_the_selection_tiles(self):
        p = _derive(MM)["params"]
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["inputs"]["topk_indices"], {"unit": {"dim": 1, "size": 16}, "tiles": 1,
                                                        "kind": "handoff"})
        p = _derive(FG)["params"]
        sp = P.skeleton_ports(p)
        self.assertEqual(sp["inputs"]["block_ids"], {"unit": {"dim": 1, "size": 1}, "tiles": 2, "kind": "handoff"})
        self.assertEqual(sp["tasks"], P.n_tasks(p))


class FillTest(unittest.TestCase):
    def setUp(self):
        self.src = P.template_source()

    @staticmethod
    def _waits(src):
        out = set()
        for n in ast.walk(ast.parse(src)):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "wait"
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == "io" and n.args
                    and isinstance(n.args[0], ast.Constant)):
                out.add(n.args[0].value)
        return out

    def test_the_template_carries_the_selection_wait_commented_out(self):
        self.assertIsNotNone(P.SEL_WAIT_RE.search(self.src))
        self.assertNotIn("port_s", self._waits(self.src))
        self.assertIn('# io.wait("port_s", g if SEL_PER_HEAD else _ci32(0))', self.src)

    def test_fill_waits_for_the_selection_of_a_block_list(self):
        for name in BL:
            with self.subTest(shape=name):
                p = _derive(name)["params"]
                out = P.fill(self.src, p, device_fn="stage_x")
                ast.parse(out)
                self.assertIn(p["SEL_PORT"], self._waits(out))
                self.assertNotIn("port_s", out)
                fn = [n for n in ast.walk(ast.parse(out)) if isinstance(n, ast.FunctionDef) and n.name == "stage_x"][0]
                self.assertIn(p["SEL_PORT"], {a.arg for a in fn.args.kwonlyargs})

    def test_fill_drops_the_selection_wait_otherwise(self):
        p = _derive("mimo_full_fold_fp8_long")["params"]
        out = P.fill(self.src, p)
        self.assertIsNone(P.SEL_WAIT_RE.search(out))
        self.assertNotIn("io.wait(\"port_s\"", out)
        # the kernel keeps its (unused) selection argument under the placeholder name
        self.assertIn("port_s=None", out)

    def test_the_kernel_mirrors_the_block_list_plan(self):
        for line in ('BLOCK_LIST = KV_SELECT == "block_list"',
                     "SEL_CHUNK = -(-SEL_N // SEGMENTS) if BLOCK_LIST else 0",
                     "nblk = _cdiv(L, _ci32(SEL_BLOCK))",
                     "n_tiles = arith.MinSIOp(nblk, _ci32(SEL_N)).result",
                     "tps = _ci32(SEL_CHUNK) if SEGMENTS > 1 else None",
                     'bl["t_hi"] = t_hi if SPLITTING else n_tiles',
                     "j = arith.MinSIOp(kt, _ci32(SEL_N - 1)).result",
                     "_cmp(arith.CmpIPredicate.slt, e, bl[\"nblk\"])",
                     "apos = arith.MinSIOp(arith.AddIOp(lbase, jpos).result, last).result",
                     "lse = _sel(nz, _fadd(m_h, math.LogOp(dsum).result), _cf32(NINF))",
                     "alpha = _sel(alive, alpha, _cf32(1.0))"):
            self.assertIn(line, self.src)
        # the plan of params (a selected entry is one tile, one per wave round) is what the kernel asserts
        self.assertEqual(P.MIN_SELECT_BLOCK, 64)
        self.assertIn("if BLOCK_LIST and (TPW != 1 or SEL_BLOCK != TILE or SEL_N < 1):", self.src)

    def test_mk_stage_passes_the_selection(self):
        with open(os.path.join(TDIR, "mk_stage.py")) as fh:
            src = fh.read()
        for line in ("from stage_decode_attention import KV_SELECT, SEL_PORT", "s = inputs[SEL_PORT]",
                     "if s.dtype != torch.int32 or not s.is_contiguous():", '_ptr(a["rows"]), _ptr(s),'):
            self.assertIn(line, src)
        with open(os.path.join(TDIR, "stage_decode_attention.py")) as fh:
            ksrc = fh.read()
        self.assertIn("a_vc: Int64, a_rows: Int64, a_s: Int64", ksrc)
        self.assertIn("port_s=a_s if BLOCK_LIST else None", ksrc)


class BenchTest(unittest.TestCase):
    def test_the_shapes(self):
        s = M.SHAPES[MM]
        op = s["op_params"]
        # MiniMax-M3 at TP4 (i1_vllm_minimax.md 0 / F): 16 q heads on 1 kv head, head dim 128, scale 128^-0.5, bf16
        # cache [blocks, kv_heads, 128, 2 * 128] (K then V per position), 16 selected blocks of 128
        self.assertEqual((s["n_q_heads"], s["qk_dim"], s["v_dim"], op["n_kv_heads"], op["kv_fmt"]),
                         (16, 128, 128, 1, "bf16"))
        self.assertEqual((op["block_size"], op["select_block"], op["tile"], s["sel"]["n"]), (128, 128, 128, 16))
        self.assertEqual(op["scale"], 128 ** -0.5)
        self.assertEqual(M.kv_strides(MM), {"page": 128 * 256, "head": 128 * 256, "pos": 256, "v_offset": 128})
        self.assertEqual((op["kv_write"], op["partial_fmt"], op["p_fmt"], op["q_fmt"]), ("fold", "bf16", "bf16", ""))
        self.assertTrue({1024, 20480, 131072} <= set(s["contexts"]))
        self.assertTrue(any(c % 128 for c in s["contexts"]))                     # a partial last block
        f = M.SHAPES[FG]
        self.assertEqual((f["sel"]["form"], f["op_params"]["n_kv_heads"], f["n_q_heads"]), ("head", 2, 16))
        self.assertTrue(f["op_params"]["kv_fmt"].startswith("fp8"))
        self.assertEqual((f["widths"], f["pad_rows"]), ([2], [1]))
        self.assertGreater(f["op_params"]["select_block"], f["op_params"]["block_size"])
        self.assertGreater(-(-f["sel"]["n"] // f["op_params"]["segments"]), 1)   # a segment spans two entries
        self.assertFalse(f["from_test_model"])

    def test_the_tolerance_counts_the_partials(self):
        t = M.tol(MM)
        self.assertTrue(any("partial output" in x for x in t["derivation"]), t["derivation"])
        self.assertTrue(any("K=2048" in x for x in t["derivation"]), t["derivation"])
        self.assertEqual(M.stage_spec(MM)["kv_write"]["numerics"]["max_abs"], 0.0)

    def test_the_selection_is_canonical(self):
        torch = _torch()
        if torch is None:
            self.skipTest("no torch")
        for name in BL:
            s = M.SHAPES[name]
            B, nsel = s["op_params"]["select_block"], s["sel"]["n"]
            for ctx in s["contexts"] + [B * nsel + 1, 2 * B - 1]:
                w = M.widths(name)[0]
                sel = M.make_selection(name, ctx, w, seed=3)
                self.assertEqual(sel.dtype, torch.int32)
                lists = sel.reshape(w, -1, nsel)
                for r in range(w):
                    for h in range(lists.shape[1]):
                        with self.subTest(shape=name, ctx=ctx, row=r, head=h):
                            row = lists[r, h].tolist()
                            nb = 0 if r in s["pad_rows"] else -(-ctx // B)
                            got = [x for x in row if x >= 0]
                            self.assertEqual(len(got), min(nsel, nb))
                            self.assertEqual(row, got + [-1] * (nsel - len(got)))
                            self.assertEqual(got, sorted(set(got)))
                            if nb:
                                self.assertIn(nb - 1, got)
                                self.assertLess(max(got), nb)
            # a per-head shape draws each kv head's list on its own
            if s["sel"]["form"] == "head":
                lists = M.make_selection(name, 5000, 2, seed=0)
                self.assertFalse(torch.equal(lists[0, 0], lists[0, 1]))

    def test_the_native_is_the_reference_and_the_switches_show(self):
        torch = _torch()
        if torch is None:
            self.skipTest("no torch")
        L = M._lib()
        for name, ctx, must in ((FG, 5000, ("list_of_head0", "tail_unmasked", "block_off_by_one", "sel_ignored")),
                                (FG, 300, ("pad_as_block0",)),
                                (MM, 1000, ("pad_as_block0", "tail_unmasked", "stale_last"))):
            w = M.widths(name)[0]
            tol = M.tol(name)["tol"]
            layer = M.Layer(name, "cpu")
            kv = M.make_kv(name, ctx, w, "cpu")
            x = M.make_inputs(name, ctx, w, "cpu", seed=0)
            ref = M.ref64(name, layer, x, kv)
            M.kv_reset(name, kv)
            out = M.native(name)(layer, kv=kv, **x)[0]
            with self.subTest(shape=name, ctx=ctx):
                self.assertLessEqual(L.max_rel_err(out, ref[0]), tol / 4)
                self.assertTrue(torch.equal(M.kv_readback(name, kv).to(torch.float64), ref[1]))
                if name == FG:
                    # the padding row: zero output, nothing written for it
                    self.assertEqual(float(out.reshape(w, -1)[1].abs().max()), 0.0)
            for v in must:
                M.kv_reset(name, kv)
                bad = M.native(name, variant="no_write" if v == "stale_last" else v)(layer, kv=kv, **x)[0]
                with self.subTest(shape=name, ctx=ctx, variant=v):
                    self.assertGreater(L.max_rel_err(bad, ref[0]), tol)


if __name__ == "__main__":
    unittest.main()
