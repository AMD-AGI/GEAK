"""CPU tests of decode_attention version 6: a kv head's split-K segments dealt to SPLIT tasks and merged by the
last one (the owner) -- the derive rules, the per-task tile plan the kernel mirrors (params.split_tiles), and a
CPU emulation of the split + merge against the backend algorithm (op_model) and the float64 reference, with
counter-proofs (a merge without the frame rescale, a dropped split, a segment boundary one tile off).

    cd knowledge/op_templates/decode_attention && python3 -m pytest -q tests/test_split.py
"""

import importlib.util
import os
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _by_path("decode_attention_params_split", os.path.join(HERE, "params.py"))
M = _by_path("decode_attention_op_model_split", os.path.join(HERE, "op_model.py"))

try:
    import torch
    HAVE_TORCH = True
except Exception:  # pragma: no cover
    HAVE_TORCH = False


def _p(**over):
    p = {"N_Q_HEADS": 16, "N_KV_HEADS": 1, "QK_DIM": 192, "V_DIM": 128, "WIDTH": 1, "TILE": 32, "SEGMENTS": 16,
         "WINDOW": 0, "SPLIT": 16, "QGROUP": 0, "THREADS": 512}
    p.update(over)
    return p


class SplitDeriveTest(unittest.TestCase):
    def test_the_default_splits_a_full_context_kv_head_with_few_tasks(self):
        self.assertEqual(P.default_split(_p())[0], 16)
        self.assertEqual(P.default_split(_p(WINDOW=128))[0], 1)                       # windowed: v5
        self.assertEqual(P.default_split(_p(SEGMENTS=1))[0], 1)                       # backend does not split
        self.assertEqual(P.default_split(_p(N_Q_HEADS=128, N_KV_HEADS=64))[0], 1)     # 64 tasks already
        # capped at MAX_SPLIT_TASKS: 32 base tasks x 8 = 256
        self.assertEqual(P.default_split(_p(N_Q_HEADS=32, N_KV_HEADS=32))[0], 8)
        # the cap keeps a divisor of the segments
        self.assertEqual(P.default_split(_p(N_Q_HEADS=48, N_KV_HEADS=48, SEGMENTS=12))[0], 4)

    def test_the_mimo_and_foreign_long_shapes_split_and_the_windowed_ones_do_not(self):
        for name, split in (("mimo_full_fold_fp8_long", 16), ("gqa4_bf16_sinks_long_w2", 16),
                            ("gqa16_fp8_split", 16), ("mha_bf16_w4", 1), ("swa_sinks_w2", 1),
                            ("sinkbf16_swa_fold_fp8_w2", 1), ("swa_nosink_split_t128_w2", 1)):
            with self.subTest(shape=name):
                r = P.derive(M.op_spec(name), M.op_params(name))
                self.assertTrue(r["ok"], r["reasons"])
                self.assertEqual(r["params"]["SPLIT"], split)
        r = P.derive(M.op_spec("mimo_full_fold_fp8_long"), M.op_params("mimo_full_fold_fp8_long"))
        e = r["estimate"]
        # 16 segments x (16 heads in groups of 4): 64 tasks (default_qgroup), 512 threads
        self.assertEqual((e["tasks"], r["params"]["QGROUP"], e["heads_per_task"], r["params"]["THREADS"]), (64, 4, 4, 512))
        # one record of V_DIM + 4 fp32 per (row, head, non-owner split), one flag per task
        self.assertEqual(e["scratch"][0]["elems"], 1 * 16 * 15 * (128 + P.REC_PAD) + 2 * 64)
        self.assertEqual(e["scratch_bytes"], 4 * e["scratch"][0]["elems"])

    def test_the_default_narrows_the_query_groups_of_a_split_stage_with_few_tasks(self):
        # reach SPLIT_BELOW_TASKS with the largest divisor >= MIN_QGROUP, never above MAX_SPLIT_TASKS
        self.assertEqual(P.default_qgroup(_p()), 4)                                   # 1 x (16/4) x 16 = 64
        self.assertEqual(P.default_qgroup(_p(SPLIT=1)), 0)                            # v5: no split, no change
        self.assertEqual(P.default_qgroup(_p(N_Q_HEADS=32, N_KV_HEADS=8)), 0)         # 8 x 1 x 16 = 128 already
        self.assertEqual(P.default_qgroup(_p(N_Q_HEADS=4, N_KV_HEADS=1, SPLIT=4)), 2)  # floor MIN_QGROUP: 8 tasks
        self.assertEqual(P.default_qgroup(_p(N_Q_HEADS=12, N_KV_HEADS=3, SPLIT=2)), 2)
        self.assertEqual(P.default_qgroup(_p(N_Q_HEADS=16, N_KV_HEADS=4, SPLIT=8)), 2)  # 4 x 2 x 8 = 64
        # an explicit perf.heads_per_task wins
        name = "mimo_full_fold_fp8_long"
        r = P.derive(dict(M.op_spec(name), perf={"heads_per_task": 16}), M.op_params(name))
        self.assertEqual((r["params"]["QGROUP"], r["estimate"]["tasks"]), (16, 16))
        # a skeleton slot sized for the wider groups keeps them (the narrower ones need more flags)
        need16 = r["estimate"]["scratch"][0]["elems"]
        slot = {"threads": 512, "budget": {"vgpr": 256, "lds_bytes": 65536},
                "scratch": {"split": {"dtype": "u32", "elems": {"1": need16}}}}
        r = P.derive(dict(M.op_spec(name), skeleton=slot), M.op_params(name))
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["SPLIT"], r["params"]["QGROUP"], r["estimate"]["tasks"]), (16, 0, 16))

    def test_perf_overrides_and_their_refusals(self):
        name = "mimo_full_fold_fp8_long"
        op = M.op_params(name)

        def der(perf):
            return P.derive(dict(M.op_spec(name), perf=perf), op)
        r = der({"split": 4, "heads_per_task": 8})
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["SPLIT"], r["params"]["QGROUP"], r["estimate"]["tasks"]), (4, 8, 8))
        self.assertEqual(der({"split": 1})["params"]["SPLIT"], 1)
        self.assertNotIn("scratch", der({"split": 1})["estimate"])
        for perf, why in (({"split": 3}, "does not divide"), ({"split": 0}, "does not divide"),
                          ({"heads_per_task": 5}, "not a divisor"), ({"heads_per_task": 32}, "not a divisor")):
            with self.subTest(perf=perf):
                r = der(perf)
                self.assertFalse(r["ok"])
                self.assertIn(why, " ".join(r["reasons"]))

    def test_a_skeleton_slot_without_the_scratch_keeps_one_task(self):
        name = "mimo_full_fold_fp8_long"
        op = M.op_params(name)
        slot = {"threads": 512, "budget": {"vgpr": 256, "lds_bytes": 65536, "scratch_bytes": 0}}
        r = P.derive(dict(M.op_spec(name), skeleton=slot), op)
        self.assertTrue(r["ok"], r["reasons"])
        self.assertEqual((r["params"]["SPLIT"], r["estimate"]["tasks"]), (1, 1))
        self.assertIn("allocates no stage scratch", r["estimate"]["split_why"])
        # an explicit split is refused instead of silently dropped
        r = P.derive(dict(M.op_spec(name), skeleton=slot, perf={"split": 16}), op)
        self.assertFalse(r["ok"])
        need = P.derive(M.op_spec(name), op)["estimate"]["scratch"][0]["elems"]
        slot = dict(slot, scratch={"split": {"dtype": "u32", "elems": {"1": need}}})
        r = P.derive(dict(M.op_spec(name), skeleton=slot), op)
        self.assertEqual(r["params"]["SPLIT"], 16)


class SplitPlanTest(unittest.TestCase):
    """The per-task tile plan (params.split_tiles, which stage_decode_attention._row mirrors line by line:
    test_params.DeriveTest.test_the_kernel_mirrors_the_task_split) against the backend's segment layout."""

    def _backend_segments(self, L, p):
        """vLLM's 3-D kernel: segment s walks tiles [max(s * tps, tile_start), min((s + 1) * tps, tile_end))
        unless s * tps * TILE >= seq_len (early return)."""
        tile, segs, window = p["TILE"], p["SEGMENTS"], p["WINDOW"]
        n_tiles = -(-L // tile)
        tps = -(-L // (segs * tile))
        tile_start = max(0, (L - window) // tile) if window else 0
        out = []
        for s in range(segs):
            if s * tps * tile >= L:
                out.append(None)
                continue
            out.append((max(s * tps, tile_start), min((s + 1) * tps, n_tiles)))
        return out

    def test_every_backend_segment_lies_in_exactly_one_task_and_the_tasks_cover_the_window(self):
        for over in ({}, {"SPLIT": 4}, {"SPLIT": 2, "SEGMENTS": 4, "TILE": 16}, {"WINDOW": 300, "SPLIT": 8},
                     {"SPLIT": 16, "TILE": 128, "SEGMENTS": 16}):
            p = _p(**over)
            spt = p["SEGMENTS"] // p["SPLIT"]
            for L in (1, 2, 31, 32, 33, 100, 511, 512, 513, 1024, 1025, 4097, 20480, 131072, 131071):
                with self.subTest(p=over, L=L):
                    segs = self._backend_segments(L, p)
                    covered = []
                    holders = 0
                    for sp in range(p["SPLIT"]):
                        lo, hi, holds = P.split_tiles(L, p, sp)
                        mine = [x for x in segs[sp * spt:(sp + 1) * spt] if x is not None and x[1] > x[0]]
                        if mine:
                            # the task's tiles are exactly its backend segments' (contiguous)
                            self.assertEqual((lo, hi), (mine[0][0], mine[-1][1]))
                        else:
                            self.assertLessEqual(hi, lo)
                        covered += list(range(lo, hi))
                        holders += int(holds)
                        if holds:
                            self.assertTrue(lo * p["TILE"] <= L - 1 < hi * p["TILE"])
                    n_tiles = -(-L // p["TILE"])
                    tile_start = max(0, (L - p["WINDOW"]) // p["TILE"]) if p["WINDOW"] else 0
                    self.assertEqual(covered, list(range(tile_start, n_tiles)))
                    self.assertEqual(holders, 1)       # one task holds (and, with fold, writes) the current token

    def test_a_short_context_lands_in_the_first_task_and_the_merge_is_a_copy(self):
        p = _p()
        for L in (1, 7, 32):
            self.assertEqual(P.split_tiles(L, p, 0)[:2], (0, 1))
            for sp in range(1, 16):
                lo, hi, holds = P.split_tiles(L, p, sp)
                self.assertLessEqual(hi, lo)
                self.assertFalse(holds)

    def test_sglang_s_split_layout_is_the_segments_at_width_1(self):
        # version 7: SGLang's triton decode (sglang/kernels/ops/attention/metadata.py get_num_kv_splits_triton,
        # decode_attention.py _fwd_grouped_kernel_stage1): num_kv_splits S per row, kv_len_per_split =
        # cdiv(cdiv(L, S), 32) * 32 positions per split from 0, tiles of BLOCK_N 32 from each split's start. At
        # width 1 (one row: min = max seq len, a 16-head block -> token_grid 1, >= 304 cores -> the max) S =
        # max(cdiv(L, cdiv(L, 1)), cdiv(L, cdiv(L, 16))) with max_kv_splits 16; the template's 16 segments of
        # cdiv(L, 16 * 32) 32-position tiles cut every context at the same positions
        cdiv = lambda a, b: -(-a // b)  # noqa: E731
        p = _p()
        for L in list(range(1, 700)) + [1023, 1024, 1025, 20480, 20481, 131071, 131072]:
            S = max(cdiv(L, cdiv(L, 1)), cdiv(L, cdiv(L, 16)))
            self.assertLessEqual(S, 16)
            kv_len = cdiv(cdiv(L, S), 32) * 32
            sgl = [(i * kv_len, min((i + 1) * kv_len, L)) for i in range(S) if i * kv_len < L]
            mine = []
            for sp in range(16):
                lo, hi, _ = P.split_tiles(L, p, sp)
                if hi > lo:
                    mine.append((lo * 32, min(hi * 32, L)))
            self.assertEqual(mine, sgl, L)

    def test_the_owner_is_the_highest_task_of_its_set(self):
        # task = (kv head, chunk) * SPLIT + sp: the owner sp = SPLIT - 1 only waits for lower task indices,
        # so a block that runs its tasks in increasing order never waits for one of its own later tasks
        for split in (2, 4, 16):
            for kc in range(3):
                tasks = [kc * split + sp for sp in range(split)]
                owner = kc * split + split - 1
                self.assertEqual(max(tasks), owner)
                self.assertTrue(all(t < owner for t in tasks if t != owner))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class SplitNumericsTest(unittest.TestCase):
    """The kernel's arithmetic, emulated on the CPU: the backend's per-segment (m, l, acc) (op_model's
    algorithm), each task combining its SPT segments in its own frame (the running max over its tiles), the
    owner merging the tasks' parts like reduce_segments -- om = max m_t, every part times exp(m_t - om),
    summed in split order, one division."""

    def _segment_parts(self, name, q_row, K, V, ctx, sinks, shift=0):
        s, p = M._cfg(name)
        tile, segs, window = int(p["tile"]), int(p["segments"]), int(p["window"])
        hq, hkv = s["n_q_heads"], int(p["n_kv_heads"])
        grp = hq // hkv
        kk = K.repeat_interleave(grp, dim=1).permute(1, 0, 2)
        vv = V.repeat_interleave(grp, dim=1).permute(1, 0, 2)
        logits = torch.einsum("hd,hld->hl", M._round_to(q_row, p["q_fmt"]), kk) * float(p["scale"])
        if window and max(ctx - window, 0):
            logits[:, :max(ctx - window, 0)] = float("-inf")
        n_tiles = -(-ctx // tile)
        pad = n_tiles * tile - ctx
        if pad:
            logits = torch.cat([logits, logits.new_full((hq, pad), float("-inf"))], 1)
            vv = torch.cat([vv, vv.new_zeros((hq, pad, vv.shape[-1]))], 1)
        S, Vt = logits.view(hq, n_tiles, tile), vv.view(hq, n_tiles, tile, vv.shape[-1])
        tps = (-(-ctx // (segs * tile))) if segs > 1 else n_tiles
        tile_start = max(0, (ctx - window) // tile) if window else 0
        out = []
        for si in range(segs):
            if si and si * tps * tile >= ctx:
                out.append(None)
                continue
            lo = max(si * tps + (shift if si else 0), tile_start)
            hi = min((si + 1) * tps + shift, n_tiles)
            m_init = sinks.reshape(hq, 1).float() if (sinks is not None and si == 0) else \
                torch.full((hq, 1), float("-inf"))
            if hi <= lo:
                out.append((m_init.squeeze(1), torch.ones(hq), torch.zeros((hq, Vt.shape[-1]))))
                continue
            Ss, Vs = S[:, lo:hi], Vt[:, lo:hi]
            m = torch.cummax(torch.maximum(Ss.amax(-1), m_init), dim=1).values
            Pp = (Ss - m[..., None]).exp()
            w = (m - m[:, -1:]).exp()
            out.append((m[:, -1], (Pp.sum(-1) * w).sum(1) + (m_init.squeeze(1) - m[:, -1]).exp(),
                        torch.einsum("hjt,hjtd->hd", M._round_to(Pp, p["p_fmt"]) * w[..., None], Vs)))
        return out

    def _split_row(self, name, q_row, K, V, ctx, sinks, split, variant=None):
        segs = int(M.op_params(name)["segments"])
        spt = segs // split
        parts = self._segment_parts(name, q_row, K, V, ctx, sinks, shift=1 if variant == "boundary_shift" else 0)
        hq, vd = q_row.shape[0], parts[0][2].shape[-1]
        tasks = []
        for t in range(split):
            seg = [x for x in parts[t * spt:(t + 1) * spt] if x is not None]
            if not seg:
                tasks.append((torch.full((hq,), float("-inf")), torch.zeros(hq), torch.zeros((hq, vd))))
                continue
            mt = torch.stack([x[0] for x in seg]).amax(0)
            ws = [torch.where(torch.isfinite(x[0]), (x[0] - mt).exp(), torch.zeros(hq)) for x in seg]
            tasks.append((mt, sum(x[1] * w for x, w in zip(seg, ws)), sum(x[2] * w[:, None] for x, w in zip(seg, ws))))
        if variant == "drop_split0":
            tasks = tasks[1:]
        if variant == "reverse":
            tasks = tasks[::-1]
        om = torch.stack([t[0] for t in tasks]).amax(0)
        den, acc = 0, 0
        for mt, d, a in tasks:
            wt = torch.ones(hq) if variant == "no_rescale" else (mt - om).exp()
            wt = torch.where(torch.isfinite(mt), wt, torch.zeros(hq))
            den, acc = den + d * wt, acc + a * wt[:, None]
        return acc / den[:, None]

    def _run(self, name, ctx, variant=None, split=None):
        s, _ = M._cfg(name)
        w = M.widths(name)[0]
        if split is None:
            split = P.derive(M.op_spec(name), M.op_params(name))["params"]["SPLIT"]
        layer = M.Layer(name, "cpu")
        kv = M.make_kv(name, ctx, w, "cpu", seed=1)
        inputs = M.make_inputs(name, ctx, w, "cpu", seed=1)
        ref = M.ref64(name, layer, dict(inputs, kv=kv), kv)
        ref = (ref[0] if isinstance(ref, (tuple, list)) else ref).double()
        pn = M._ports(name)
        q = inputs[pn["q"]]
        sinks = M.sinks_of(name, layer)
        fold = M._fold(name)
        if fold:
            kq, vq = M._cached_token(name, layer, inputs[pn["k"]], inputs[pn["v"]])
        got, nat = [], []
        for r in range(q.shape[0]):
            L = kv.lens[r]
            if fold and L == 0:
                z = torch.zeros((s["n_q_heads"], s["v_dim"]))
                got.append(z)
                nat.append(z)
                continue
            K, V = M.gather(name, kv, r, L, dtype=torch.float32)
            if fold:
                K, V = K.clone(), V.clone()
                K[L - 1], V[L - 1] = kq[r].float(), vq[r].float()
            got.append(self._split_row(name, q[r].float(), K, V, L, sinks, split, variant))
            nat.append(M._row_native(name, q[r].float(), K, V, L, sinks))
        got, nat = torch.stack(got), torch.stack(nat)
        out = M.apply_gate(name, got, inputs) if M._gated(name) else got     # as op_model.native
        scale = float(ref.abs().max())
        err_ref = float((out.to(q.dtype).double().reshape(ref.shape) - ref).abs().max()) / scale
        err_nat = float((got.double() - nat.double()).abs().max()) / float(nat.abs().max())
        return err_ref, err_nat, M.tol(name)["tol"]

    # fp32 summation-order differences only: far below one bf16 ulp of the output
    PARITY = 1e-5

    def test_the_split_merge_is_the_backend_algorithm_up_to_fp32_order(self):
        for name, ctx in (("gqa16_fp8_split", 33), ("gqa16_fp8_split", 1024), ("gate_qgate_eager_sinks_w3", 640),
                          ("fold_mha_split_pad_w3", 777), ("fold_gqa4_bf16", 1), ("mimo_full_fold_fp8_long", 1024)):
            with self.subTest(shape=name, ctx=ctx):
                err_ref, err_nat, tol = self._run(name, ctx)
                self.assertLess(err_nat, self.PARITY)
                self.assertLess(err_ref, tol / 4)

    def test_sglang_s_lse_merge_is_the_same_sum_up_to_fp32(self):
        # version 7: on the SGLang shapes the native merges the splits like SGLang's stage 2 (each split
        # normalised, lse = m + log(l), a running-max log-sum-exp in split order; split_merge "lse"); the kernel's
        # (m, l, acc) owner merge (emulated here) is the same sum: fp32 parity, and within tol / 4 of the
        # float64 reference -- the tolerance is unchanged
        for name, ctx in (("sgl_mimo_full_fold_fp8_tok", 1024), ("sgl_tok_gqa4_bf16_pad_w3", 77),
                          ("sgl_tok_gqa4_bf16_pad_w3", 1500), ("sgl_tok_gqa4_bf16_pad_w3", 2)):
            with self.subTest(shape=name, ctx=ctx):
                self.assertEqual(M.op_params(name)["split_merge"], "lse")
                err_ref, err_nat, tol = self._run(name, ctx)
                self.assertLess(err_nat, self.PARITY)
                self.assertLess(err_ref, tol / 4)
        # and the lse native agrees with the (m, l, acc) native on the same partition
        name = "sgl_tok_gqa4_bf16_pad_w3"
        kv = M.make_kv(name, 1500, 3, "cpu", seed=2)
        inputs = M.make_inputs(name, 1500, 3, "cpu", seed=2)
        K, V = M.gather(name, kv, 0, 1500, dtype=torch.float32)
        q = inputs["q"][0].float()
        lse = M._row_native(name, q, K, V, 1500, None)
        saved = M.SHAPES[name]["op_params"]["split_merge"]
        try:
            M.SHAPES[name]["op_params"]["split_merge"] = ""
            mla = M._row_native(name, q, K, V, 1500, None)
        finally:
            M.SHAPES[name]["op_params"]["split_merge"] = saved
        self.assertLess(float((lse - mla).abs().max()) / float(mla.abs().max()), self.PARITY)

    def test_the_merge_order_is_fp32_order_only(self):
        # reduce_segments' tl.sum is a tree; segment-ascending vs reversed differs in fp32 rounding only
        err_ref, err_nat, tol = self._run("gqa16_fp8_split", 1024, "reverse")
        self.assertLess(err_nat, self.PARITY)
        self.assertLess(err_ref, tol / 4)

    def test_counter_proofs(self):
        # the owner merging without the frame rescale, or without split 0: over the stage tolerance
        for variant in ("no_rescale", "drop_split0"):
            with self.subTest(variant=variant):
                err_ref, _, tol = self._run("gqa16_fp8_split", 1024, variant)
                self.assertGreater(err_ref, tol)
        # a segment boundary one tile off puts the numerators on other running maxima: inside the stage
        # tolerance (its fp8 numerator term), but far from the backend's result -- the parity check catches it
        err_ref, err_nat, tol = self._run("gqa16_fp8_split", 1024, "boundary_shift")
        self.assertGreater(err_nat, 100 * self.PARITY)
        self.assertLess(err_ref, tol)


if __name__ == "__main__":
    unittest.main()
