"""CPU tests of the returned-top-k judgment (scripts/topk_out.py, U3) and its capture (cases_sglang_topk's
recorder), with synthetic tensors only: no SGLang import (the SGLang objects are faked), no GPU."""

import hashlib
import importlib.util
import math
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
_GEAK = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
sys.path.insert(0, _SCRIPTS)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

import topk_out as T  # noqa: E402  (no torch at import)


def _imp(name):
    """A scripts-dir module (other test modules' task-dir guards may have taken the dir off sys.path)."""
    if _SCRIPTS not in sys.path:
        sys.path.insert(0, _SCRIPTS)
    return importlib.import_module(name)


def _harness_lib():
    spec = importlib.util.spec_from_file_location("_t_topk_harness_lib",
                                                  os.path.join(_GEAK, "e2e_workflow", "scripts", "harness_lib.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _h():
    hl = _harness_lib()
    return types.SimpleNamespace(flatten_outputs=hl.flatten_outputs, correct=hl.correct)


def P(rows):
    return torch.tensor(rows, dtype=torch.int32)


class StaticTest(unittest.TestCase):
    def test_rule_is_the_index_set_rule(self):
        LC = _imp("layer_capture")
        self.assertEqual(T.RULE, LC.INDEX_SET_RULE)

    def test_files_for(self):
        self.assertEqual(T.files_for({}), ())
        self.assertEqual(T.files_for({"compare": {"form": "decoder_residual"}}), ())
        self.assertEqual(T.files_for({"layer_harness": T.HARNESS}), T.FILES)
        self.assertEqual(T.files_for({"compare": {"topk_out": {"form": T.FORM}}}), T.FILES)
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(T.files_for({}, d), ())
            open(os.path.join(d, "topk_out.py"), "w").close()
            self.assertEqual(T.files_for({}, d), T.FILES)

    def test_mismatch_err_range(self):
        self.assertEqual(T.mismatch_err(1, 4), 1.25)
        self.assertEqual(T.mismatch_err(4, 4), 2.0)
        for n, r in ((1, 1), (1, 1000), (3, 7)):
            e = T.mismatch_err(n, r)
            self.assertTrue(1.0 < e <= 2.0 and math.isfinite(e))


@unittest.skipIf(torch is None, "needs torch")
class SetMismatchTest(unittest.TestCase):
    def test_canonical_rows(self):
        c = T.canonical_rows(torch.tensor([[5, -1, 2, -7], [3, 1, 2, 0]]))
        self.assertEqual(c.tolist(), [[2, 5, -1, -1], [0, 1, 2, 3]])
        self.assertEqual(c.dtype, torch.int64)

    def test_same_set_any_order_passes(self):
        ref = P([[0, 3, 7, -1], [1, 2, -1, -1]])
        self.assertEqual(T.set_mismatch(P([[7, 0, 3, -1], [2, -1, 1, -1]]), ref)[0], 0)

    def test_short_rows_select_everything_and_must_match(self):
        ref = P([[0, 1, 2, -1]])                                  # seq_len 3 <= k 4
        self.assertEqual(T.set_mismatch(P([[0, 1, 2, -1]]), ref)[0], 0)
        self.assertEqual(T.set_mismatch(P([[0, 1, -1, -1]]), ref)[0], 1)     # -1 count differs

    def test_failures(self):
        ref = P([[0, 3, 7, 9], [1, 2, 4, -1]])
        bad = {
            "drop": P([[0, 3, 7, -1], [1, 2, 4, -1]]),
            "duplicate": P([[3, 3, 7, 9], [1, 2, 4, -1]]),
            "replace": P([[0, 3, 7, 8], [1, 2, 4, -1]]),
            "foreign": P([[0, 3, 7, T.FOREIGN], [1, 2, 4, -1]]),
            "order": P([[T.ORDER] * 4, [1, 2, 4, -1]]),
            "minus_count": P([[0, 3, 7, 9], [1, 2, 4, 5]]),
            "row_swap": P([[1, 2, 4, -1], [0, 3, 7, 9]]),
        }
        for why, o in bad.items():
            n, rows, notes = T.set_mismatch(o, ref)
            self.assertGreaterEqual(n, 1, why)
            self.assertEqual(rows, 2)
        self.assertEqual(T.set_mismatch(bad["foreign"], ref)[2]["foreign"], 1)
        self.assertEqual(T.set_mismatch(bad["order"], ref)[2]["order"], "bad")
        self.assertEqual(T.set_mismatch(bad["row_swap"], ref)[0], 2)
        self.assertEqual(T.set_mismatch(bad["replace"], ref)[2]["missing"], [9])
        self.assertEqual(T.set_mismatch(bad["replace"], ref)[2]["extra"], [8])

    def test_shape_width_type_and_native_problems_fail_every_row(self):
        ref = P([[0, 3, 7, 9], [1, 2, 4, -1]])
        self.assertEqual(T.set_mismatch(P([[0, 3, 7], [1, 2, 4]]), ref)[:2], (2, 2))           # width
        self.assertEqual(T.set_mismatch(P([[0, 3, 7, 9]]), ref)[:2], (2, 2))                    # rows
        self.assertEqual(T.set_mismatch(ref.float(), ref)[:2], (2, 2))                          # not integer
        self.assertEqual(T.set_mismatch(ref, P([[0, 0, 7, 9], [1, 2, 4, -1]]))[:2], (2, 2))      # native not a set
        self.assertEqual(T.set_mismatch(ref, P([[0, 3, 7, -3], [1, 2, 4, -1]]))[:2], (2, 2))


@unittest.skipIf(torch is None, "needs torch")
class WrapCorrectTest(unittest.TestCase):
    """The judge around the real layer_compare.make_correct (decoder_residual) and harness_lib.correct."""

    def setUp(self):
        LC = _imp("layer_compare")
        g = torch.Generator().manual_seed(0)
        self.s = torch.randn(2, 16, generator=g)
        self.rr = self.s + 0.02 * torch.randn(2, 16, generator=g)
        self.br = torch.randn(2, 16, generator=g)
        self.gap = torch.full((2,), float("nan"))
        self.alt = torch.full((2, 16), float("nan"))
        self.pos = P([[0, 3, 7, -1], [1, 2, -1, -1]])
        self.h = _h()
        self.h.correct = LC.make_correct(self.h, {"form": "decoder_residual"})
        self.base = self.h.correct
        self.judge = T.wrap_correct(self.h, self.base)

    def _full(self, b, r, pos):
        return (b, r, self.s, self.gap, self.alt, pos)

    def test_bitwise_parity_when_the_sets_agree(self):
        b = self.br * (1 + 0.01)
        r = self.rr.clone()
        other = P([[7, 0, 3, -1], [2, 1, -1, -1]])     # same sets, another order
        layouts = {
            "eager 6/3": ((b, r, self.s, self.gap, self.alt, other), (self.br, self.rr, self.pos)),
            "random 6/6": (self._full(b, r, other), self._full(self.br, self.rr, self.pos)),
            "graph 3/6": ((b, r, other), self._full(self.br, self.rr, self.pos)),
            "independence 3/3": ((b, r, other), (self.br, self.rr, self.pos)),
        }
        for name, (o, ref) in layouts.items():
            want = self.base(o[:-1], ref[:-1], 0.02)       # the same leaves without the top-k
            got = self.judge(o, ref, 0.02)
            self.assertEqual(got, want, name)

    def test_a_wrong_topk_fails_even_with_an_exact_branch(self):
        bad = P([[0, 3, 8, -1], [1, 2, -1, -1]])
        ok, err = self.judge(self._full(self.br, self.rr, bad), self._full(self.br, self.rr, self.pos), 0.02)
        self.assertFalse(ok)
        self.assertEqual(err, 1.5)                    # 1 + 1/2, finite
        ok, err = self.judge(self._full(self.br * 10, self.rr, bad), self._full(self.br, self.rr, self.pos), 0.02)
        self.assertFalse(ok)
        self.assertGreater(err, 1.5)                  # the larger of the two

    def test_a_missing_topk_leaf_is_structural(self):
        ok, err = self.judge((self.br, self.rr, self.s, self.gap, self.alt),
                             self._full(self.br, self.rr, self.pos), 0.02)
        self.assertEqual((ok, err), (False, math.inf))
        ok, err = self.judge(self._full(self.br, self.rr, self.pos), (self.br, self.rr), 0.02)
        self.assertEqual((ok, err), (False, math.inf))

    def test_idempotent_and_marked(self):
        self.assertIs(T.wrap_correct(self.h, self.judge), self.judge)
        self.assertTrue(T.is_judged(self.judge))
        self.assertFalse(T.is_judged(self.base))
        orig = self.judge
        tmp = lambda out, ref, tol: orig(out, ref, tol)      # noqa: E731  (mp_harness.RefBook's shape)
        self.assertTrue(T.is_judged(tmp))

    def test_refbook_swap_keeps_the_judge(self):
        MP = _imp("mp_harness")
        self.h.correct = self.judge
        book = MP.RefBook(self.h)
        seen = []

        def check(o, ref):
            seen.append(T.is_judged(self.h.correct))
            return self.h.correct(o, ref, 0.02)
        ok, _ = book.wrap("eager", check)(self._full(self.br, self.rr, self.pos), (self.br, self.rr, self.pos))
        self.assertTrue(ok)
        self.assertEqual(seen, [True])
        self.assertIs(self.h.correct, self.judge)


@unittest.skipIf(torch is None, "needs torch")
class ToPositionsTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(3)
        self.tok = [torch.randperm(8, generator=g) + 100, torch.randperm(8, generator=g) + 40]
        self.seq = torch.tensor([6, 5])
        self.lut = T.positions_lut(self.tok, self.seq)

    def test_round_trip_with_positions_to_topk(self):
        LCS = _imp("layer_capture_sglang")
        pos = P([[0, 2, 5, -1], [1, 3, 4, -1]])
        loc = LCS.positions_to_topk(pos, self.tok, [6, 5])
        loc = T.canonical_rows(loc).to(torch.int32)            # the indexer's canonical location order
        back = T.to_positions(loc, self.lut)
        self.assertEqual(T.set_mismatch(back, pos)[0], 0)

    def test_sentinels(self):
        r0, r1 = self.tok[0], self.tok[1]
        rows = [sorted([int(r0[0]), int(r1[1])]) + [-1, -1],          # another row's location
                sorted([int(r1[0]), int(r1[6])]) + [-1, -1]]           # position 6 >= seq_len 5
        got = T.to_positions(P(rows), self.lut)
        self.assertEqual(int((got[0] == T.FOREIGN).sum()), 1)
        self.assertEqual(int((got[1] == T.FOREIGN).sum()), 1)
        self.assertEqual(got[0, 2:].tolist(), [T.PAD, T.PAD])
        out_of_pool = T.to_positions(P([[int(r0[0]), 10 ** 6, -1, -1], [int(r1[0]), -1, -1, -1]]), self.lut)
        self.assertEqual(int(out_of_pool[0, 1]), T.FOREIGN)
        unsorted = sorted([int(r0[0]), int(r0[1])], reverse=True) + [-1, -1]
        got = T.to_positions(P([unsorted, [int(r1[0]), -1, -1, -1]]), self.lut)
        self.assertEqual(got[0].tolist(), [T.ORDER] * 4)
        got = T.to_positions(P([[int(r0[0]), -1, 5, -1], [-1, -1, -1, -2]]), self.lut)
        self.assertEqual(got.tolist(), [[T.ORDER] * 4, [T.ORDER] * 4])     # -1 not last / entry < -1
        with self.assertRaises(RuntimeError):
            T.to_positions(P([[1, 2, 3, 4]]), self.lut)                      # one row of two
        with self.assertRaises(RuntimeError):
            T.to_positions(torch.zeros(2, 4), self.lut)

    def test_no_host_sync(self):
        loc = T.canonical_rows(torch.stack([self.tok[0][:4], self.tok[1][:4]])).to(torch.int32)

        def boom(*a, **k):
            raise AssertionError("host sync")
        with mock.patch.object(torch.Tensor, "item", boom), mock.patch.object(torch.Tensor, "__bool__", boom), \
                mock.patch.object(torch.Tensor, "tolist", boom):
            got = T.to_positions(loc, self.lut)
        self.assertEqual(tuple(got.shape), (2, 4))


def _fake_fc(r2t):
    fake = types.ModuleType("sglang.srt.model_executor.forward_context")
    fake.get_req_to_token_pool = lambda: types.SimpleNamespace(req_to_token=r2t)
    mods = {n: types.ModuleType(n) for n in ("sglang", "sglang.srt", "sglang.srt.model_executor")}
    mods["sglang.srt.model_executor"].forward_context = fake
    mods[fake.__name__] = fake
    return mods


class _Decode:
    def is_decode(self):
        return True


@unittest.skipIf(torch is None, "needs torch")
class RecorderTest(unittest.TestCase):
    """TopkOutRecorder (cases_sglang_topk) and own_record over the real SglRecorder, a fake layer and forward context."""

    def setUp(self):
        CT = _imp("cases_sglang_topk")
        LCS = _imp("layer_capture_sglang")
        self.CT, self.LCS = CT, CT.lcs
        self.assertIs(CT.lcs.SglRecorder, CT.TopkOutRecorder.__mro__[1])
        self.r2t = torch.zeros(4, 16, dtype=torch.int32)
        self.r2t[1, :6] = torch.tensor([9, 4, 11, 2, 7, 5], dtype=torch.int32)
        self.r2t[2, :5] = torch.tensor([3, 13, 8, 6, 12], dtype=torch.int32)
        del LCS

    def _layer(self, ret):
        lcs = self.LCS

        class Layer(torch.nn.Module):
            def forward(self, positions, hidden_states, forward_batch, prev_topk_indices=None):
                st = forward_batch.residual_stream
                st.residual = st.residual + 1
                t = ret(prev_topk_indices)
                return (hidden_states * 2, t)
        del lcs
        return Layer()

    def _fb(self):
        return types.SimpleNamespace(forward_mode=_Decode(), seq_lens=torch.tensor([6, 5]),
                                     req_pool_indices=torch.tensor([1, 2]),
                                     residual_stream=types.SimpleNamespace(residual=torch.zeros(2, 4)))

    def _record(self, ret, cls=None, prev=None, steps=1, extra=None):
        layer = self._layer(ret)
        rec = (cls or self.CT.TopkOutRecorder)(layer, max_steps=steps, extra=extra).install()
        with mock.patch.dict(sys.modules, _fake_fc(self.r2t)):
            for _ in range(steps):
                fb = self._fb()
                kw = {} if prev is None else {"prev_topk_indices": prev}
                layer(torch.tensor([5, 4]), torch.ones(2, 4), fb, **kw)
        return rec

    def test_own_topk_is_recorded_as_positions(self):
        own = P([[2, 4, 9, -1], [3, 6, 12, -1]])               # canonical locations of rows 1 / 2
        rec = self._record(lambda prev: own)
        st = rec.steps[0]
        self.assertEqual(len(st["out"]), 2)                    # still (branch, residual)
        r = st["extra"]["topk_out"]
        self.assertEqual(r["kind"], "own")
        self.assertEqual(r["positions"].tolist(), [[0, 1, 3, -1], [0, 3, 4, -1]])
        self.assertEqual((r["shape"], r["dtype"], r["n_valid"]), ([2, 4], "int32", [3, 3]))
        self.assertEqual(rec.payload().get("topk_out"), "own")
        ref = {"steps": rec.steps}
        spec = T.spec_of_ref(ref, consumers=[7, 8, 9])
        self.assertEqual((spec["form"], spec["rule"], spec["width"]), (T.FORM, T.RULE, 4))
        self.assertEqual(spec["consumer"], {"arg": "prev_topk_indices", "layers": [7, 8, 9]})
        self.assertEqual(T.reference_problems(ref, spec), [])
        self.assertTrue(T.reference_problems(ref, None))

    def test_own_with_a_base_extra(self):
        own = P([[2, 4, 9, -1], [3, 6, 12, -1]])
        rec = self._record(lambda prev: own, extra=lambda layer, a, k, o: {"kv_window": [1], "out_seen": len(o)})
        ex = rec.steps[0]["extra"]
        self.assertEqual((ex["kv_window"], ex["out_seen"], ex["topk_out"]["kind"]), ([1], 2, "own"))

    def test_passthrough_is_the_base_recorder(self):
        prev = P([[2, 4, -1, -1], [3, 6, -1, -1]])
        got = self._record(lambda p: p, prev=prev)
        base = self._record(lambda p: p, cls=self.LCS.SglRecorder, prev=prev)
        self.assertEqual(got.steps[0]["extra"], base.steps[0]["extra"])
        self.assertEqual(got.steps[0]["extra"], {"topk_out": "passthrough"})
        self.assertEqual(set(got.payload()), set(base.payload()))
        self.assertIsNone(T.spec_of_ref({"steps": got.steps}))

    def test_none_records_no_key(self):
        rec = self._record(lambda p: None)
        self.assertNotIn("extra", rec.steps[0])
        self.assertIsNone(T.spec_of_ref({"steps": rec.steps}))

    def test_refusals(self):
        bad = {
            "not canonical": P([[4, 2, 9, -1], [3, 6, 12, -1]]),
            "foreign": P([[2, 4, 13, -1], [3, 6, 12, -1]]),     # 13 is row 2's
            "duplicate": P([[2, 2, 9, -1], [3, 6, 12, -1]]),
            "rows": P([[2, 4, 9, -1]]),
        }
        for why, t in bad.items():
            with self.assertRaisesRegex(RuntimeError, "SGLang layer returns its own top-k", msg=why):
                self._record(lambda p, t=t: t)

    def test_mixed_kinds_refused(self):
        own = P([[2, 4, 9, -1], [3, 6, 12, -1]])
        calls = []

        def ret(p):
            calls.append(1)
            return own if len(calls) == 1 else None
        with self.assertRaisesRegex(RuntimeError, "mix"):
            self._record(ret, steps=2)

    def test_the_base_recorder_still_refuses(self):
        own = P([[2, 4, 9, -1], [3, 6, 12, -1]])
        with self.assertRaises(NotImplementedError) as cm:
            self._record(lambda p: own, cls=self.LCS.SglRecorder)
        self.assertIn(self.LCS.TOPK_OUT, str(cm.exception))


@unittest.skipIf(torch is None, "needs torch")
class ControlsTest(unittest.TestCase):
    def test_every_control_compiles_and_is_caught(self):
        ref_loc = P([[2, 4, 9, -1], [3, -1, -1, -1]])
        tok = [torch.tensor([9, 4, 11, 2, 7, 5]), torch.tensor([3, 13, 8, 6, 12])]
        lut = T.positions_lut(tok, torch.tensor([6, 5]))
        ref = T.to_positions(ref_loc, lut)
        expect = {"corrupt_topk_out": ("dup", 2), "drop_topk_out": ("count", 2), "unsort_topk_out": ("order", 1)}
        for name in T.CONTROLS:
            src = T.render_control(name, "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer", "generated by x")
            self.assertTrue(src.splitlines()[0].startswith(f'"""Negative control {name} (generated by x)'))
            self.assertIn("class MkDeepseekV2DecoderLayer(_Base):", src)
            t = T.apply_control(name, ref_loc.clone())
            n_bad, rows, notes = T.set_mismatch(T.to_positions(t, lut), ref)
            self.assertEqual(n_bad, expect[name][1], (name, t.tolist(), notes))
        t = T.apply_control("unsort_topk_out", ref_loc.clone())
        self.assertEqual(T.to_positions(t, lut)[0].tolist(), [T.ORDER] * 4)

    def test_control_class_corrupts_the_returned_topk(self):
        mod = types.ModuleType("_t_topk_layer_mod")

        class Base:
            def forward(self, *a, **k):
                return ("hidden", P([[2, 4, 9, -1]]))
        mod.Layer = Base
        with mock.patch.dict(sys.modules, {mod.__name__: mod}):
            ns = {}
            exec(compile(T.render_control("drop_topk_out", f"{mod.__name__}:Layer", "m"), "c", "exec"), ns)
            out = ns["MkLayer"]().forward()
        self.assertEqual(out[1].tolist(), [[2, 4, -1, -1]])


class PinnedBytesTest(unittest.TestCase):
    """The frozen GLM-5.3 tasks pin the harness files this change must not touch (verify_freeze.check_harness)."""

    TASKS = ("glm53_dense_tp8_task", "glm53_moe_shared_tp8_task")
    PINNED = ("layer_capture_sglang.py", "cases_sglang.py", "layer_compare.py", "cases_vllm.py", "mp_harness.py",
              "layer_capture.py", "prefix_live_sglang.py", "synth_ref.py", "ut_contract.py")

    def test_frozen_copies_equal_this_checkout(self):
        root = os.environ.get("MK_FROZEN_LAYERS") or "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/mk/glm53/layers"
        found = 0
        for t in self.TASKS:
            d = os.path.join(root, t)
            for f in self.PINNED:
                p = os.path.join(d, f)
                if not os.path.isfile(p):
                    continue
                found += 1
                with open(p, "rb") as a, open(os.path.join(_SCRIPTS, f), "rb") as b:
                    self.assertEqual(hashlib.sha256(a.read()).hexdigest(), hashlib.sha256(b.read()).hexdigest(),
                                     f"{t}/{f}")
        if not found:
            self.skipTest("no frozen task copies on this host")


if __name__ == "__main__":
    unittest.main()
