"""sparse_latent_attn chain verify (q_per_req Q > 1) on the synthetic bench (``op_model.py``), CPU (needs torch).

- ``make_kv`` / ``make_inputs`` with ``q_per_req``: a :class:`KVVerify` of R requests x Q token rows (request-major),
  request r's tokens at ctx_r - Q .. ctx_r - 1 behind row r of [R, n] tables, ``q_per_req`` on the handle;
- the float64 reference runs every request's Q tokens as Q decode steps in order (token j reads the recomputed
  writes of tokens 0 .. j - 1), and the torch-fp32 native (the backend algorithm, writing the caches token after
  token) agrees with it on every row (err / tol < 1) for Q 3 / 6 / 7, across a compressor group end and an indexer
  key closed inside the block;
- the check is sharp: the same rows computed "in parallel" (every token on the pristine caches, ignoring the
  block's own writes) miss the reference;
- verify rows of a request do not depend on the other requests of the step (R 2 vs R 1), and the reference's
  cache writes decode to the native's;
- decode benches are unchanged (width 1 / width R keep their types and contents).

    python3 -m pytest tests/test_mt_ctemplates_verify_op_model.py      (in a torch image, e.g. mk-vllm-001)
"""

from __future__ import annotations

import importlib.util
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.dirname(HERE)
HAVE_TORCH = importlib.util.find_spec("torch") is not None


def _model():
    spec = importlib.util.spec_from_file_location("_slat_ctv_op_model", os.path.join(TDIR, "op_model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (shape, ctx_list (contexts after the step), Q): a ratio-8 group end at position 127 inside the block (entry 15
# closed by token 5, attended by token 6); a window-only shape with two requests; the DSv4 indexer shape where
# token 2 closes entry 511 (and its index key) and token 6 (513 entries) runs the top-k selection over it
CASES = (("all_r8_noovl_fnuz_g1", [129], 7), ("all_r8_noovl_fnuz_g1", [129, 100], 3),
         ("window_ocp_h32_g4_pfp32", [65, 52], 3), ("window_ocp_h32_g4_pfp32", [70], 6),
         ("dsv4_flash_tp4_indexer", [2052], 7))


@unittest.skipUnless(HAVE_TORCH, "torch")
class VerifyBenchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.M = _model()
        cls.L = cls.M._lib()
        cls._runs = {}

    def run_case(self, name, ctx_list, q):
        key = (name, tuple(ctx_list), q)
        if key not in self._runs:
            M = self.M
            T = len(ctx_list) * q
            layer = M.Layer(name, "cpu")
            kv = M.make_kv(name, 0, T, "cpu", ctx_list=ctx_list, q_per_req=q)
            M.bind(layer, kv)
            ins = M.make_inputs(name, 0, T, "cpu", seed=1, ctx_list=ctx_list, q_per_req=q)
            tr = {}
            ref = M._ref64(name, layer, dict(ins, kv=kv), kv, trace=tr)[0]
            M.kv_reset(name, kv)
            ntr = {}
            out = M._native(name, layer, dict(ins, kv=kv), trace=ntr)[0]
            self._runs[key] = (layer, kv, ins, ref, out, tr, ntr)
        return self._runs[key]

    def test_layout(self):
        M, torch = self.M, self.torch
        for q in (3, 6, 7):
            for ctx_list in ([129], [129, 40, 1000]):
                with self.subTest(q=q, ctx_list=ctx_list):
                    T = len(ctx_list) * q
                    kv = M.make_kv("all_r8_noovl_fnuz_g1", 0, T, "cpu", ctx_list=ctx_list, q_per_req=q)
                    self.assertIsInstance(kv, M.KVVerify)
                    self.assertEqual((kv.width, kv.num_reqs, kv.q_per_req), (T, len(ctx_list), q))
                    self.assertEqual(kv.prefix_list, [c - q for c in ctx_list])
                    want = [c - q + j for c in ctx_list for j in range(q)]
                    self.assertEqual(kv.positions, want)
                    for n, t in kv.tables.items():
                        self.assertEqual(tuple(t.shape)[0], len(ctx_list))         # a table row per request
                    for i in range(T):
                        tok = kv.token(i)
                        self.assertEqual(tok.p, want[i])
                        self.assertEqual(tok.tables_host, kv.rows_host[i // q])
                    ins = M.make_inputs("all_r8_noovl_fnuz_g1", 0, T, "cpu", ctx_list=ctx_list, q_per_req=q)
                    pn = M.SHAPES["all_r8_noovl_fnuz_g1"]["ports"]
                    self.assertEqual(ins[pn["pos"]].tolist(), want)
                    self.assertEqual(tuple(ins[pn["x"]].shape), (T, M.SHAPES["all_r8_noovl_fnuz_g1"]["hidden"]))
                    self.assertEqual(M.flops("all_r8_noovl_fnuz_g1", 0, T, ctx_list=ctx_list, q_per_req=q),
                                     sum(M.flops("all_r8_noovl_fnuz_g1", p + 1, 1) for p in want))
        with self.assertRaises(ValueError):
            M.make_kv("all_r8_noovl_fnuz_g1", 0, 7, "cpu", ctx_list=[129], q_per_req=3)
        with self.assertRaises(ValueError):
            M.make_kv("all_r8_noovl_fnuz_g1", 0, 7, "cpu", ctx_list=[5], q_per_req=7)
        with self.assertRaises(ValueError):
            M.make_inputs("all_r8_noovl_fnuz_g1", 0, 14, "cpu", ctx_list=[129], q_per_req=7)
        # decode benches keep their types
        self.assertIs(type(M.make_kv("all_r8_noovl_fnuz_g1", 129, 1, "cpu")), M.KV)
        self.assertIs(type(M.make_kv("all_r8_noovl_fnuz_g1", 129, 3, "cpu")), M.KVRows)
        self.assertFalse(hasattr(M.make_kv("all_r8_noovl_fnuz_g1", 129, 3, "cpu"), "q_per_req"))

    def test_native_matches_the_sequential_reference(self):
        M, L = self.M, self.L
        for name, ctx_list, q in CASES:
            with self.subTest(shape=name, ctx_list=ctx_list, q=q):
                _, kv, ins, ref, out, tr, _ = self.run_case(name, ctx_list, q)
                T = len(ctx_list) * q
                self.assertEqual(tuple(ref.shape), (T, M.SHAPES[name]["hidden"]))
                self.assertEqual(len(tr["rows"]), T)
                tol = M.tol(name)["tol"]
                errs = [L.max_rel_err(out[i:i + 1], ref[i:i + 1]) / tol for i in range(T)]
                self.assertLess(max(errs), 1.0, errs)
                if name == "dsv4_flash_tp4_indexer":
                    # tokens 0-5 attend every entry (<= 512), token 6 selects among 513 (incl. entry 511, closed
                    # by token 2 inside the block)
                    self.assertEqual(["SEL" in t for t in tr["rows"]], [False] * 6 + [True])
                if name == "all_r8_noovl_fnuz_g1" and ctx_list == [129]:
                    self.assertEqual([t["N_KEYS"][1] for t in tr["rows"]], [15, 15, 15, 15, 15, 16, 16])
                    self.assertIn("ENTRY", tr["rows"][5])

    def test_parallel_rows_miss(self):
        """Every token on the pristine caches (a stage that ignores the block's own earlier writes): token 0 is
        the same, later tokens miss (the window records / state rows of the earlier tokens are stale bytes)."""
        M, L = self.M, self.L
        for name, ctx_list, q in CASES:
            with self.subTest(shape=name, ctx_list=ctx_list, q=q):
                layer, kv, ins, ref, out, _, _ = self.run_case(name, ctx_list, q)
                pn = M.SHAPES[name]["ports"]
                tol = M.tol(name)["tol"]
                bad = []
                for i in range(kv.width):
                    b = M._ref64(name, layer, {pn["x"]: ins[pn["x"]][i:i + 1], pn["pos"]: ins[pn["pos"]][i:i + 1]},
                                 kv.token(i))[0]
                    bad.append(L.max_rel_err(b, ref[i:i + 1]) / tol)
                good = [L.max_rel_err(out[i:i + 1], ref[i:i + 1]) / tol for i in range(kv.width)]
                for i in range(0, kv.width, q):
                    self.assertEqual(bad[i], 0.0)                      # a request's first token reads no own write
                self.assertGreater(max(bad), 5 * max(good), (bad, good))
                if name != "dsv4_flash_tp4_indexer":
                    self.assertGreater(max(bad), 1.0, bad)

    def test_requests_are_independent(self):
        M, torch = self.M, self.torch
        _, _, _, r1, _, _, _ = self.run_case("all_r8_noovl_fnuz_g1", [129], 3)
        _, _, _, r2, _, _, _ = self.run_case("all_r8_noovl_fnuz_g1", [129, 100], 3)
        self.assertTrue(torch.equal(r2[:3], r1))

    def test_reference_writes_decode_to_the_natives(self):
        """The working caches after the reference's token loop hold, at the step's positions, records that decode
        to what the native wrote (window rows; the compressed entry closed in the block)."""
        M, L, torch = self.M, self.L, self.torch
        name, ctx_list, q = "all_r8_noovl_fnuz_g1", [129], 7
        _, kv, _, _, _, tr, _ = self.run_case(name, ctx_list, q)
        G = M._G(name)
        work = tr["caches"]
        # the native's writes: run it again on reset caches and read the device (CPU) caches back
        layer, kv2, ins, _, _, _, _ = self.run_case(name, ctx_list, q)
        M.kv_reset(name, kv2)
        M._native(name, layer, dict(ins, kv=kv2))
        nat = M.kv_readback(name, kv2)
        for role, fmt, ents in (("window", G.g["swa_fmt"], kv.positions), ("compressed", G.g["cmp_fmt"], [15])):
            epb = G.epb[role]
            tab = kv.rows_host[0][M._cache_name(role)]
            idx = torch.tensor([tab[e // epb] for e in ents]), torch.tensor([e % epb for e in ents])

            def dec(buf):
                data, sc = M._rec_views(buf, epb)
                rec = torch.cat([data[idx], sc[idx]], -1)
                return L.ds_mla_decode(rec, nope=G.nope, rope=G.rope, quant_block=64, fmt=fmt, layout="token")
            a, b = dec(work[M._cache_name(role)]), dec(nat[M._cache_name(role)])
            pristine = dec(kv.cpu[M._cache_name(role)])
            scale = b.abs().amax()
            self.assertLess(float((a - b).abs().amax() / scale), 0.07, role)            # within an fp8 step
            self.assertGreater(float((pristine - b).abs().amax() / scale), 0.3, role)   # stale bytes are not it


if __name__ == "__main__":
    unittest.main()
