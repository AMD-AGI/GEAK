"""sparse_latent_attn width R > 1 on the synthetic bench (``op_model.py``), CPU (needs torch; skipped without it).

- width 1 is the bench it was: ``make_kv`` / ``make_inputs`` at width 1 build a plain ``KV`` (one table row) and
  row 0 of a width-R case is exactly that cache (pages, table, x row);
- a width-R case (:class:`KVRows`): request r at ``row_contexts(ctx, R)`` (or a given ``ctx_list``), its own
  pages behind row r of every ``[R, n]`` int32 table (what ``mk_stage`` reads, row stride = n), positions
  ``ctx_r - 1``;
- the torch-fp32 native (the backend algorithm, which writes the caches) agrees with the float64 reference on every
  row of widths 3 / 4 with different contexts (indexer rows on both sides of the selection threshold), and the
  check is sharp: row r computed on row 0's caches misses by several tol.

    python3 -m pytest tests/test_mt_template_op_model.py      (in a torch image, e.g. mk-vllm-001)
"""

from __future__ import annotations

import importlib.util
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.dirname(HERE)
HAVE_TORCH = importlib.util.find_spec("torch") is not None


def _model():
    spec = importlib.util.spec_from_file_location("_slat_mt_op_model", os.path.join(TDIR, "op_model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (shape, ctx, width): window only; compressor without indexer; the indexer with rows at 2052 / 2039 / 2026 / 2013
# (513 entries: the top-k selection; 509 / 506 / 503: every entry)
CASES = (("window_ocp_h32_g4_pfp32", 65, 4), ("all_r8_noovl_fnuz_g1", 129, 3), ("dsv4_flash_tp4_indexer", 2052, 4))


@unittest.skipUnless(HAVE_TORCH, "torch")
class BenchWidthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.M = _model()
        cls.L = cls.M._lib()

    def test_shapes_declare_width_four(self):
        for name in self.M.shape_names():
            with self.subTest(shape=name):
                self.assertEqual(self.M.widths(name), [1, 4])
                self.assertEqual(self.M.op_spec(name)["widths"], [1])        # the default op_spec is width 1
                self.assertTrue(self.M.estimate(name, width=4)["ok"])

    def test_row_contexts(self):
        self.assertEqual(self.M.row_contexts(65, 4), [65, 52, 39, 26])
        self.assertEqual(self.M.row_contexts(10, 3), [10, 1, 1])
        self.assertEqual(self.M.row_contexts(7, 1), [7])

    def test_width_one_is_the_old_bench_and_row_zero(self):
        M, torch = self.M, self.torch
        for name, ctx, w in CASES:
            with self.subTest(shape=name):
                k1 = M.make_kv(name, ctx, 1, "cpu")
                self.assertIs(type(k1), M.KV)
                self.assertEqual(k1.ctx, ctx)
                kw = M.make_kv(name, ctx, w, "cpu")
                self.assertIsInstance(kw, M.KVRows)
                self.assertEqual(kw.ctx_list, M.row_contexts(ctx, w))
                self.assertEqual((kw.ctx, kw.p, kw.width), (ctx, ctx - 1, w))
                for n, t in k1.tables.items():
                    self.assertEqual(tuple(t.shape), (1, len(k1.tables_host[n])))
                    self.assertEqual(kw.rows_host[0][n], k1.tables_host[n])            # row 0 = the width-1 cache
                    pages = k1.cpu[n].shape[0]
                    self.assertTrue(torch.equal(kw.cpu[n][:pages], k1.cpu[n]))
                i1 = M.make_inputs(name, ctx, 1, "cpu", seed=3)
                iw = M.make_inputs(name, ctx, w, "cpu", seed=3)
                pn = M.SHAPES[name]["ports"]
                self.assertEqual(i1[pn["pos"]].tolist(), [ctx - 1])
                self.assertEqual(iw[pn["pos"]].tolist(), [c - 1 for c in kw.ctx_list])
                self.assertTrue(torch.equal(iw[pn["x"]][:1], i1[pn["x"]]))
                self.assertEqual(M.flops(name, ctx, w), sum(M.flops(name, c, 1) for c in kw.ctx_list))

    def test_tables_one_row_per_request(self):
        M, torch = self.M, self.torch
        name = "all_r8_noovl_fnuz_g1"
        kv = M.make_kv(name, 0, 3, "cpu", ctx_list=[129, 40, 1000])
        self.assertEqual(kv.ctx_list, [129, 40, 1000])
        for n, t in kv.tables.items():
            with self.subTest(cache=n):
                self.assertEqual(t.dtype, torch.int32)
                self.assertTrue(t.is_contiguous())
                self.assertEqual(t.shape[0], 3)
                self.assertEqual(t.stride(0), max(len(r[n]) for r in kv.rows_host))
                seen = []
                for r, rows in enumerate(kv.rows_host):
                    self.assertEqual(t[r, :len(rows[n])].tolist(), rows[n])
                    # padded with the request's own page
                    self.assertEqual(set(t[r, len(rows[n]):].tolist()) - set(rows[n]), set())
                    seen.append(set(rows[n]))
                for a in range(1, 3):
                    self.assertGreater(min(seen[a]), max(seen[a - 1]), "requests' pages overlap")
                self.assertLess(max(seen[2]), kv.cpu[n].shape[0])
        with self.assertRaises(ValueError):
            M.make_kv(name, 0, 3, "cpu", ctx_list=[129, 40])
        with self.assertRaises(ValueError):
            M.make_inputs(name, 0, 3, "cpu", ctx_list=[129, 40])

    def test_native_matches_reference_on_every_row(self):
        M, L = self.M, self.L
        for name, ctx, w in CASES:
            with self.subTest(shape=name, width=w):
                layer = M.Layer(name, "cpu")
                kv = M.make_kv(name, ctx, w, "cpu")
                M.bind(layer, kv)
                ins = M.make_inputs(name, ctx, w, "cpu", seed=1)
                tr = {}
                ref = M._ref64(name, layer, dict(ins, kv=kv), kv, trace=tr)[0]
                self.assertEqual(tuple(ref.shape), (w, M.SHAPES[name]["hidden"]))
                self.assertEqual(len(tr["rows"]), w)
                M.kv_reset(name, kv)
                out = M.native(name)(layer, **dict(ins, kv=kv))[0]
                self.assertEqual(tuple(out.shape), tuple(ref.shape))
                tol = M.tol(name)["tol"]
                errs = [L.max_rel_err(out[r:r + 1], ref[r:r + 1]) / tol for r in range(w)]
                self.assertLess(max(errs), 1.0, errs)
                if name == "dsv4_flash_tp4_indexer":
                    # rows on both sides of the selection threshold: row 0 selects, the others attend every entry
                    self.assertIn("SEL", tr["rows"][0])
                    self.assertTrue(all("SEL" not in t for t in tr["rows"][1:]))
                # counter-check: row r's x on row 0's caches (a stage that reads table row 0 for every row)
                pn = M.SHAPES[name]["ports"]
                for r in range(1, w):
                    M.kv_reset(name, kv)
                    bad = M._native(name, layer, {pn["x"]: ins[pn["x"]][r:r + 1], pn["pos"]: ins[pn["pos"]][r:r + 1],
                                                  "kv": kv.row(0)})[0]
                    self.assertGreater(L.max_rel_err(bad, ref[r:r + 1]) / tol, 2.0, (name, r))


if __name__ == "__main__":
    unittest.main()
