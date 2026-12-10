"""CPU tests of the indexer top-k boundary-tie screen.

A sparse-attention indexer keeps the k best scores of each row with a per-row top-k kernel; when the k-th and the
(k+1)-th best are equal, which tied entry is kept depends on the kernel's run-time fill order, so the native layer
is not a function of its inputs on that draw. ``cases_vllm.TopkTieWatch`` sees every top-k op call of a native
``compare_call`` (``install_topk_hooks``), ``DecoderCases.informative`` turns a tie into "not informative",
``mp_harness._draw_picker`` redraws the draw (seed + k * 1000) and records why (seeds file, ``draw_screen``), and
``verify_freeze.check_draw_screen`` recomputes the decisions and compares them with the freeze's.
"""

import argparse
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import torch  # noqa: E402

import cases_vllm as CV  # noqa: E402
import freeze_layer as FL  # noqa: E402
import mp_harness as mp  # noqa: E402

INF = float("inf")
NAN = float("nan")


def _vf():
    import importlib.util
    spec = importlib.util.spec_from_file_location("verify_freeze_tt", os.path.join(_SCRIPTS, "verify_freeze.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _row(vals, width=None):
    v = torch.tensor(vals, dtype=torch.float32)
    if width is not None and width > v.numel():
        v = torch.cat([v, torch.full((width - v.numel(),), 123.0)])     # garbage past the row's end
    return v.unsqueeze(0)


def _tie(scores, ends, k, **kw):
    return CV.topk_boundary(scores, torch.tensor(ends), k, **kw)


class BoundaryTest(unittest.TestCase):
    def test_equal_kth_and_next_is_a_tie(self):
        b = _tie(_row([5.0, 4.0, 3.0, 3.0, 1.0]), [5], 3)
        self.assertTrue(bool(b["tie"][0]))
        self.assertEqual(float(b["v_k"][0]), 3.0)
        self.assertEqual(float(b["v_k1"][0]), 3.0)
        self.assertEqual((int(b["n_above"][0]), int(b["n_eq"][0])), (2, 2))
        self.assertEqual(float(b["gap_ulps"][0]), 0.0)

    def test_tie_inside_the_selection_is_not(self):
        # 4.0 twice, both kept whatever the order: the selected SET is fixed
        b = _tie(_row([5.0, 4.0, 4.0, 3.0, 1.0]), [5], 3)
        self.assertFalse(bool(b["tie"][0]))
        b = _tie(_row([5.0, 4.0, 3.0, 1.0, 1.0]), [5], 3)     # tie below the boundary
        self.assertFalse(bool(b["tie"][0]))

    def test_just_unequal_is_not_a_tie(self):
        x = torch.tensor(3.0)
        up = float(torch.nextafter(x, torch.tensor(INF)))
        b = _tie(_row([5.0, 4.0, up, 3.0, 1.0]), [5], 3)
        self.assertFalse(bool(b["tie"][0]))
        self.assertEqual(float(b["gap_ulps"][0]), 1.0)

    def test_relative_band(self):
        b = _tie(_row([5.0, 4.0, 3.0 + 1e-6, 3.0, 1.0]), [5], 3, rel=1e-6)
        self.assertTrue(bool(b["tie"][0]))
        b = _tie(_row([5.0, 4.0, 3.001, 3.0, 1.0]), [5], 3, rel=1e-6)
        self.assertFalse(bool(b["tie"][0]))

    def test_k_beyond_the_row_length(self):
        # 3 valid entries, k = 3 or 4: every entry is selected, no boundary
        for k in (3, 4):
            b = _tie(_row([2.0, 2.0, 2.0], width=8), [3], k)
            self.assertFalse(bool(b["tie"][0]))
            self.assertTrue(torch.isnan(b["v_k"][0]))
        # k >= width (the kernel pads with -1)
        b = _tie(_row([1.0, 1.0]), [2], 2)
        self.assertFalse(bool(b["tie"][0]))
        b = _tie(_row([1.0, 1.0]), [2], 5)
        self.assertFalse(bool(b["tie"][0]))

    def test_k_zero(self):
        self.assertFalse(bool(_tie(_row([1.0, 1.0, 1.0]), [3], 0)["tie"][0]))

    def test_all_zero_scores(self):
        # relu-ed scores: every one 0 -> the k kept ones are arbitrary
        b = _tie(torch.zeros(1, 64), [64], 16)
        self.assertTrue(bool(b["tie"][0]))
        self.assertEqual((int(b["n_above"][0]), int(b["n_eq"][0])), (0, 64))
        # fewer than k+1 positive scores, the rest 0
        b = _tie(_row([3.0, 2.0, 0.0, 0.0, 0.0]), [5], 3)
        self.assertTrue(bool(b["tie"][0]))

    def test_garbage_past_the_end_is_ignored(self):
        # columns >= end hold stale values equal to v_k: not part of the row
        b = _tie(_row([5.0, 4.0, 3.0, 1.0], width=8), [4], 3)
        self.assertFalse(bool(b["tie"][0]))
        x = _row([5.0, 4.0, 3.0, 1.0, 3.0, 3.0])
        self.assertFalse(bool(_tie(x, [4], 3)["tie"][0]))
        self.assertTrue(bool(_tie(x, [5], 3)["tie"][0]))

    def test_row_starts(self):
        x = _row([3.0, 3.0, 9.0, 8.0, 1.0])
        self.assertFalse(bool(_tie(x, [5], 3, starts=torch.tensor([2]))["tie"][0]))   # 3 valid: no boundary
        self.assertTrue(bool(_tie(x, [5], 3, starts=torch.tensor([0]))["tie"][0]))    # 9, 8, 3 | 3

    def test_masked_minus_inf_tie(self):
        # fewer than k finite scores among the valid ones: the kernel fills from the -inf (masked) ones
        b = _tie(_row([5.0, -INF, -INF, -INF]), [4], 2)
        self.assertTrue(bool(b["tie"][0]))
        b = _tie(_row([5.0, 4.0, -INF, -INF]), [4], 2)
        self.assertFalse(bool(b["tie"][0]))

    def test_nan_score_is_a_tie(self):
        self.assertTrue(bool(_tie(_row([5.0, NAN, 3.0, 2.0]), [4], 2)["tie"][0]))
        self.assertFalse(bool(_tie(_row([5.0, 4.0, 3.0, NAN]), [3], 2)["tie"][0]))   # past the end

    def test_several_rows(self):
        x = torch.tensor([[5.0, 4.0, 3.0, 2.0], [1.0, 1.0, 1.0, 0.0], [7.0, 7.0, 6.0, 0.0]])
        b = _tie(x, [4, 4, 2], 2)
        self.assertEqual(b["tie"].tolist(), [False, True, False])

    def test_bf16_scores(self):
        self.assertTrue(bool(_tie(_row([2.0, 1.0, 1.0]).bfloat16(), [3], 2)["tie"][0]))


class ArgsLayoutTest(unittest.TestCase):
    def test_decode(self):
        logits = torch.zeros(4, 16)
        out = torch.zeros(4, 3, dtype=torch.int32)
        lg, starts, ends, o, k, stable = CV._topk_args("decode", (logits, 1, torch.tensor([5, 6, 7, 8]), out, 4,
                                                                  16, 1, 3), {})
        self.assertEqual(ends.tolist(), [5, 6, 7, 8])
        self.assertIsNone(starts)
        self.assertEqual((k, stable, o is out, lg.shape[0]), (3, False, True, 4))

    def test_decode_next_n(self):
        # two query rows per request: row r of a request ends at its own position
        _, _, ends, _, _, _ = CV._topk_args("decode", (torch.zeros(4, 16), 2, torch.tensor([10, 12]),
                                                       torch.zeros(4, 3), 4, 16, 1, 3), {})
        self.assertEqual(ends.tolist(), [9, 10, 11, 12])

    def test_decode_rows_slice(self):
        lg, _, ends, _, _, _ = CV._topk_args("decode", (torch.zeros(8, 16), 1, torch.tensor([3, 4]),
                                                        torch.zeros(8, 3), 2, 16, 1, 3), {})
        self.assertEqual((lg.shape[0], ends.tolist()), (2, [3, 4]))

    def test_aiter_decode_kwargs(self):
        _, starts, _, _, k, stable = CV._topk_args(
            "aiter_decode", (torch.zeros(1, 16), 1, torch.tensor([9]), torch.zeros(1, 4), 1, 16, 1),
            {"k": 4, "stable": True, "row_starts": torch.tensor([2])})
        self.assertEqual((k, stable, starts.tolist()), (4, True, [2]))

    def test_prefill_layouts(self):
        args = (torch.zeros(2, 16), torch.tensor([0, 1]), torch.tensor([5, 9]), torch.zeros(2, 3), 2, 16, 1, 3)
        _, starts, ends, _, k, _ = CV._topk_args("prefill", args, {})
        self.assertEqual((starts.tolist(), ends.tolist(), k), ([0, 1], [5, 9], 3))
        a2 = args[:4] + (None,) + args[4:]       # aiter: values before numRows
        _, starts, ends, _, k, _ = CV._topk_args("aiter_prefill", a2, {})
        self.assertEqual((starts.tolist(), ends.tolist(), k), ([0, 1], [5, 9], 3))


def _ref_topk_decode(logits, next_n, seq_lens, out, rows, s0, s1, k, order="first"):
    """A Python per-row top-k with a chosen tie order (the 'kernel')."""
    for r in range(rows):
        n = int(seq_lens[r // next_n]) - next_n + (r % next_n) + 1
        v = logits[r, :n].float()
        idx = sorted(range(n), key=lambda i: (-float(v[i]), i if order == "first" else -i))[:k]
        out[r, :len(idx)] = torch.tensor(idx, dtype=out.dtype)
        out[r, len(idx):k] = -1


class _FakeOps:
    """A module with the four top-k ops (vLLM decode layout + prefill)."""

    def __init__(self, order="first"):
        self.order = order
        self.calls = 0

    def top_k_per_row_decode(self, *args):
        self.calls += 1
        _ref_topk_decode(*args, order=self.order)

    def top_k_per_row_prefill(self, logits, starts, ends, out, rows, s0, s1, k):
        self.calls += 1
        for r in range(rows):
            lo, hi = int(starts[r]), int(ends[r])
            idx = sorted(range(lo, hi), key=lambda i: (-float(logits[r, i]), i))[:k]
            out[r, :len(idx)] = torch.tensor(idx, dtype=out.dtype)


class WatchTest(unittest.TestCase):
    def setUp(self):
        self.mod = types.ModuleType("fake_topk_mod")
        ops = _FakeOps()
        self.mod.top_k_per_row_decode = ops.top_k_per_row_decode
        self.mod.top_k_per_row_prefill = ops.top_k_per_row_prefill
        self.ops = ops
        sys.modules["fake_topk_mod"] = self.mod
        self.table = (("fake_topk_mod", "top_k_per_row_decode", "decode"),
                      ("fake_topk_mod", "top_k_per_row_prefill", "prefill"),
                      ("fake_topk_mod_absent", "top_k_per_row_decode", "decode"))
        self.addCleanup(CV.uninstall_topk_hooks)
        self.addCleanup(sys.modules.pop, "fake_topk_mod", None)

    def _decode(self, vals, k=3):
        x = torch.tensor([vals], dtype=torch.float32)
        out = torch.zeros(1, k, dtype=torch.int32)
        self.mod.top_k_per_row_decode(x, 1, torch.tensor([x.shape[1]]), out, 1, x.stride(0), x.stride(1), k)
        return out

    def test_install_is_idempotent_and_skips_absent(self):
        got = CV.install_topk_hooks(self.table)
        self.assertEqual(got, ["fake_topk_mod.top_k_per_row_decode", "fake_topk_mod.top_k_per_row_prefill"])
        w = self.mod.top_k_per_row_decode
        CV.install_topk_hooks(self.table)
        self.assertIs(self.mod.top_k_per_row_decode, w)
        CV.uninstall_topk_hooks()
        self.assertEqual(self.mod.top_k_per_row_decode, self.ops.top_k_per_row_decode)

    def test_pass_through_without_watch(self):
        CV.install_topk_hooks(self.table)
        w = CV.TopkTieWatch()
        out = self._decode([5.0, 4.0, 3.0, 3.0])
        self.assertEqual(out.tolist(), [[0, 1, 2]])
        self.assertEqual(w.note()["calls"], 0)

    def test_tie_seen_while_watching(self):
        CV.install_topk_hooks(self.table)
        w = CV.TopkTieWatch()
        with w.watching():
            self._decode([5.0, 4.0, 2.0, 1.0])              # no tie
            self._decode([5.0, 4.0, 3.0, 3.0, 0.5])         # tie at the boundary
        n = w.note()
        self.assertEqual((n["calls"], n["rows"], n["n_ties"], n["mismatch_rows"]), (2, 2, 1, 0))
        t = n["ties"][0]
        self.assertEqual((t["call"], t["row"], t["k"], t["n"], t["n_above"], t["n_eq"], t["v_k"], t["v_k1"]),
                         (1, 0, 3, 5, 2, 2, 3.0, 3.0))
        self.assertEqual(n["min_gap_ulps"], float((torch.tensor(3.0) - 2.0) / (torch.nextafter(
            torch.tensor(3.0), torch.tensor(INF)) - 3.0)))
        json.dumps(n)                                       # goes to the seeds file
        # out of the watch: nothing more recorded
        self._decode([1.0, 1.0, 1.0, 1.0])
        self.assertEqual(w.note()["calls"], 2)

    def test_prefill_op(self):
        CV.install_topk_hooks(self.table)
        w = CV.TopkTieWatch()
        x = torch.tensor([[9.0, 5.0, 2.0, 2.0, 7.0], [9.0, 8.0, 7.0, 6.0, 5.0]])     # row 0: [5, 2 | 2]
        out = torch.zeros(2, 2, dtype=torch.int32)
        with w.watching():
            self.mod.top_k_per_row_prefill(x, torch.tensor([1, 0]), torch.tensor([4, 5]), out, 2, 5, 1, 2)
        n = w.note()
        self.assertEqual((n["n_ties"], n["mismatch_rows"]), (1, 0))
        self.assertEqual(n["ties"][0]["row"], 0)

    def test_wrong_layout_counted_as_mismatch(self):
        # the op is a prefill op declared as decode: the boundary the watch computes is not the kernel's
        self.mod.top_k_per_row_decode = lambda logits, a, b, out, rows, s0, s1, k: out.fill_(0)
        CV.install_topk_hooks(self.table)
        w = CV.TopkTieWatch()
        with w.watching():
            self._decode([1.0, 5.0, 4.0, 3.0, 0.5])
        self.assertEqual(w.note()["mismatch_rows"], 1)

    def test_unparsable_call_is_an_error_not_a_crash(self):
        CV.install_topk_hooks(self.table)
        self.mod.top_k_per_row_prefill = CV._topk_wrapper(lambda *a, **k: None, "x", "prefill")
        w = CV.TopkTieWatch()
        with w.watching():
            self.mod.top_k_per_row_prefill(torch.zeros(1, 4))
        n = w.note()
        self.assertEqual((n["calls"], n["n_ties"], len(n["errors"])), (1, 0, 1))

    def test_stable_call_cannot_tie(self):
        w = CV.TopkTieWatch()
        x = torch.tensor([[5.0, 3.0, 3.0]])
        with w.watching():
            w.observe("aiter", "aiter_decode", (x, 1, torch.tensor([3]), torch.tensor([[0, 1]]), 1, 3, 1),
                      {"k": 2, "stable": True})
        self.assertEqual(w.note()["n_ties"], 0)

    def test_watch_nesting_restores(self):
        a, b = CV.TopkTieWatch(), CV.TopkTieWatch()
        with a.watching():
            with b.watching():
                self.assertIs(CV._TOPK["watch"], b)
            self.assertIs(CV._TOPK["watch"], a)
        self.assertIsNone(CV._TOPK["watch"])


def _cases(tie_rel=0.0174, form="decoder_residual", router=True):
    c = CV.DecoderCases("/nonexistent", target="m:C", prefix="model.layers.0", contexts=[1024], widths=[1])
    c.compare = {"form": form, "router": {"module": "gate", "topk": 4, "tie_rel": tie_rel}} if router else None
    return c


def _out(gap, alt_finite, rows=1, h=8):
    branch = torch.randn(rows, h)
    alt = torch.randn(rows, h) if alt_finite else torch.full((rows, h), NAN)
    return (branch, torch.randn(rows, h), torch.randn(rows, h), torch.tensor(gap), alt)


def _note(n_ties):
    return {"calls": 1, "rows": 1, "n_ties": n_ties, "ties": [], "min_gap_ulps": None, "mismatch_rows": 0,
            "errors": [], "seconds": 0.0}


class InformativeTest(unittest.TestCase):
    def test_topk_tie_makes_draw_uninformative(self):
        c, out = _cases(), _out([0.05], False)
        c._screen = (out, _note(1))
        self.assertFalse(c.informative(out))
        self.assertEqual(c.screen_note()["reasons"], ["indexer_topk_tie"])

    def test_no_tie_keeps_router_verdict(self):
        c, out = _cases(), _out([0.05], False)
        c._screen = (out, _note(0))
        self.assertTrue(c.informative(out))
        self.assertEqual(c.screen_note()["reasons"], [])
        blind = _out([1e-4], False)
        c._screen = (blind, _note(0))
        self.assertFalse(c.informative(blind))
        self.assertEqual(c.screen_note()["reasons"], ["router_near_tie"])

    def test_both_reasons(self):
        c, out = _cases(), _out([1e-4], False)
        c._screen = (out, _note(2))
        self.assertFalse(c.informative(out))
        self.assertEqual(c.screen_note()["reasons"], ["router_near_tie", "indexer_topk_tie"])

    def test_verdict_belongs_to_its_output(self):
        # a tie seen for another compare_call output is not applied to this one
        c = _cases()
        c._screen = (_out([0.05], False), _note(1))
        self.assertTrue(c.informative(_out([0.05], False)))
        self.assertIsNone(c.screen_note()["topk"])

    def test_without_router_or_compare(self):
        for c in (_cases(tie_rel=0.0), _cases(router=False)):
            out = _out([1e-4], False)
            c._screen = (out, _note(1))
            self.assertFalse(c.informative(out))
            c._screen = (out, _note(0))
            self.assertTrue(c.informative(out))

    def test_replay_without_alt(self):
        c, out = _cases(), _out([0.05], True)
        c._screen = (out, _note(1))
        self.assertFalse(c.informative(out, with_alt=False))


class CompareCallTest(unittest.TestCase):
    """compare_call watches the top-k ops of the layer call it makes."""

    def setUp(self):
        self.mod = types.ModuleType("fake_topk_mod2")
        self.mod.top_k_per_row_decode = _FakeOps().top_k_per_row_decode
        sys.modules["fake_topk_mod2"] = self.mod
        CV.install_topk_hooks((("fake_topk_mod2", "top_k_per_row_decode", "decode"),))
        self.addCleanup(CV.uninstall_topk_hooks)
        self.addCleanup(sys.modules.pop, "fake_topk_mod2", None)

    def _cases(self):
        c = _cases(router=False)
        mod = self.mod

        def call(args):
            x = args[0]
            out = torch.zeros(1, 2, dtype=torch.int32)
            mod.top_k_per_row_decode(x, 1, torch.tensor([x.shape[1]]), out, 1, x.stride(0), x.stride(1), 2)
            return (x.sum(1, keepdim=True),)
        c.call = call
        return c

    def test_tie_in_the_layer_call(self):
        c = self._cases()
        out = c.compare_call((torch.tensor([[3.0, 2.0, 2.0, 1.0]]), {}, None))
        self.assertFalse(c.informative(out))
        self.assertEqual(c.screen_note()["topk"]["ties"][0]["v_k"], 2.0)
        out = c.compare_call((torch.tensor([[3.0, 2.0, 1.5, 1.0]]), {}, None))
        self.assertTrue(c.informative(out))
        self.assertEqual(c.screen_note()["topk"]["calls"], 1)

    def test_plain_call_not_watched(self):
        c = self._cases()
        c.call((torch.tensor([[3.0, 2.0, 2.0, 1.0]]), {}, None))
        self.assertEqual(c.topk_watch.note()["calls"], 0)
        self.assertIsNone(CV._TOPK["watch"])


class _Ctl:
    def __init__(self, other_rank=()):
        self.calls = 0
        self.other = set(other_rank)    # reasons another rank saw (MIN over ranks)

    def agree(self, ok):
        self.calls += 1
        return bool(ok)


class _TieCases:
    """Native output = the seed; seeds in ``tied`` have an indexer top-k boundary tie."""

    def __init__(self, tied=(), blind=()):
        self.tied, self.blind = set(tied), set(blind)
        self.last = None

    def compare_call(self, args):
        return args

    call = compare_call

    def informative(self, out, with_alt=True):
        r = (["router_near_tie"] if out in self.blind else []) + (["indexer_topk_tie"] if out in self.tied else [])
        n = _note(1 if out in self.tied else 0)
        if out in self.tied:
            n["ties"] = [{"call": 0, "row": 0, "k": 512, "n": 32768, "n_above": 500, "n_eq": 40, "v_k": 0.0,
                          "v_k1": 0.0}]
        n["min_gap_ulps"] = None if out in self.tied else 37.0
        self.last = {"reasons": r, "topk": n}
        return not r

    def screen_note(self):
        return dict(self.last)


def _make(rng):
    return rng.initial_seed()


class PickerTest(unittest.TestCase):
    def test_tie_redrawn_and_recorded(self):
        s = mp.REDRAW_STRIDE
        pick = mp._draw_picker(_TieCases(tied={2}), _Ctl(), torch, "cpu")
        self.assertEqual(pick(_make, 1, label="w1_ctx131072"), (1, 1))
        self.assertEqual(pick(_make, 2, label="w1_ctx131072"), (2 + s, 2 + s))
        self.assertEqual(list(pick.screened), ["w1_ctx131072|2"])
        rec = pick.screened["w1_ctx131072|2"]
        self.assertEqual(rec["reasons"], ["indexer_topk_tie"])
        self.assertEqual(rec["topk"]["ties"][0]["n_eq"], 40)
        self.assertEqual(pick.stats["draws"], 3)
        self.assertEqual(pick.stats["min_gap_ulps"], 37.0)
        self.assertEqual([x["draw"] for x in pick.log], ["w1_ctx131072|1", "w1_ctx131072|2",
                                                        f"w1_ctx131072|{2 + s}"])
        self.assertEqual([x["ok"] for x in pick.log], [True, False, True])
        self.assertEqual(pick.blind, [])
        json.dumps({"screened": pick.screened, "stats": pick.stats, "log": pick.log})

    def test_reasons_agreed_over_ranks(self):
        class TwoRanks(_Ctl):
            """The other rank saw the tie; this one saw nothing (MIN all-reduce)."""
            def __init__(self):
                super().__init__()
                self.n = 0

            def agree(self, ok):
                self.n += 1
                if self.n == 1:
                    return False                     # the verdict: some rank found the draw uninformative
                if self.n == 3:                      # second reason asked: indexer_topk_tie
                    return False
                return bool(ok)
        pick = mp._draw_picker(_TieCases(), TwoRanks(), torch, "cpu")
        self.assertEqual(pick(_make, 4, label="replay")[0], 4 + mp.REDRAW_STRIDE)
        self.assertEqual(pick.screened["replay|4"]["reasons"], ["indexer_topk_tie"])

    def test_tie_and_router_draws(self):
        s = mp.REDRAW_STRIDE
        pick = mp._draw_picker(_TieCases(tied={5}, blind={5 + s}), _Ctl(), torch, "cpu")
        self.assertEqual(pick(_make, 5, label="w1")[0], 5 + 2 * s)
        self.assertEqual({k: v["reasons"] for k, v in pick.screened.items()},
                         {"w1|5": ["indexer_topk_tie"], f"w1|{5 + s}": ["router_near_tie"]})

    def test_tied_every_time_is_blind(self):
        s = mp.REDRAW_STRIDE
        pick = mp._draw_picker(_TieCases(tied={9 + k * s for k in range(mp.REDRAWS + 1)}), _Ctl(), torch, "cpu")
        pick(_make, 9, label="replay")
        self.assertEqual(pick.blind, ["replay|9"])

    def test_cases_without_screen_note(self):
        class Old:
            def compare_call(self, args):
                return args
            call = compare_call

            def informative(self, out):
                return out != 3
        pick = mp._draw_picker(Old(), _Ctl(), torch, "cpu")
        self.assertEqual(pick(_make, 3)[0], 3 + mp.REDRAW_STRIDE)
        self.assertEqual(pick.screened["|3"]["reasons"], ["uninformative"])


class OracleSeedsTest(unittest.TestCase):
    """The oracle leg writes the redraws, the screened draws and the screen stats to the seeds file."""

    def test_oracle_writes_screened(self):
        with tempfile.TemporaryDirectory() as d:
            blob = os.path.join(d, "_baseline_random")
            cases = _TieCases(tied={2, 201})
            cases.random_shapes = lambda h, meta: [{"sig": "w1_ctx131072", "make_inputs": _make}]
            cases.replay_draws_spec = lambda h, meta: {"sig": "w1_ctx131072", "seeds": [200, 201, 202],
                                                       "make_inputs": _make, "with_alt": False}
            w = mp._Rank.__new__(mp._Rank)
            w.h, w.cases, w.meta, w.torch, w.rank, w.ctl = None, cases, {"random_draws": 3}, torch, 0, _Ctl()
            res = w.do("oracle", seed=0, baseline_blob=blob)
            with open(mp._seeds_path(blob, 0)) as fh:
                seeds = json.load(fh)
            s = mp.REDRAW_STRIDE
            self.assertEqual(seeds["random"], {"w1_ctx131072|2": 2 + s})
            self.assertEqual(seeds["replay"], {"201": 201 + s})
            self.assertEqual({k: v["reasons"] for k, v in seeds["screened"].items()},
                             {"w1_ctx131072|2": ["indexer_topk_tie"], "replay|201": ["indexer_topk_tie"]})
            self.assertEqual(seeds["screen_stats"]["draws"], 8)
            self.assertEqual(len(seeds["screen_log"]), 8)
            self.assertEqual(res["redrawn"]["screened"], seeds["screened"])
            # the refs / candidate legs then draw the redrawn seed (existing path)
            blob_t = torch.load(f"{blob}.rank0.pt")
            self.assertEqual(blob_t["w1_ctx131072|2"], 2 + s)


class DrawScreenTest(unittest.TestCase):
    def _oracle(self, extra_rank1=None):
        r0 = {"rank": 0, "redrawn": {"random": {"w1|2": 1002}, "replay": {},
                                     "screened": {"w1|2": {"reasons": ["indexer_topk_tie"], "topk": {}}}}}
        r1 = {"rank": 1, "redrawn": {"random": {"w1|2": 1002}, "replay": {},
                                     "screened": extra_rank1 or {"w1|2": {"reasons": ["indexer_topk_tie"]}}}}
        return [r0, r1]

    def test_draw_screen_merges_ranks(self):
        got = mp.draw_screen(self._oracle({"w1|2": {"reasons": ["indexer_topk_tie", "router_near_tie"]}}))
        self.assertEqual(got, {"random": {"w1|2": 1002}, "replay": {},
                               "screened": {"w1|2": ["indexer_topk_tie", "router_near_tie"]}})
        self.assertIsNone(mp.draw_screen([{"rank": 0}]))
        self.assertIsNone(mp.draw_screen(None))

    def test_correctness_noise_carries_it(self):
        class Pool:
            def __init__(self, res):
                self.res = res

            def run(self, mode, **kw):
                return self.res(mode)
        ok_rep = [{"rank": 0, "ok": True, "report": {"random": [{"max_rel_err": 0.0}]}}]
        pools = {"native": Pool(lambda m: self._oracle()), "native_refs": Pool(lambda m: ok_rep),
                 "candidate": Pool(lambda m: ok_rep)}
        with mock.patch.object(mp, "merge_correct", lambda rs: (True, [], {"rank0": rs[0]["report"]})):
            ok, inc, rep, noise = mp._correctness(pools, "/x/_baseline_random", 0)
        self.assertTrue(ok)
        self.assertEqual(noise["draw_screen"]["screened"], {"w1|2": ["indexer_topk_tie"]})
        self.assertEqual(noise["draw_screen"]["random"], {"w1|2": 1002})


class VerifyRecheckTest(unittest.TestCase):
    def setUp(self):
        self.VF = _vf()
        self.ds = {"random": {"w1|2": 1002}, "replay": {}, "screened": {"w1|2": ["indexer_topk_tie"]}}

    def _eval(self, got, recorded):
        rep = self.VF.Report()
        meta = {"tol": 0.02}
        if recorded is not None:
            meta["numerics"] = {"baseline_noise": {"max_rel_err": 0.0, "draw_screen": recorded}}
        noise = {"max_rel_err": 0.0, "cases": 9}
        if got is not None:
            noise["draw_screen"] = got
        self.VF.eval_noise(noise, meta, rep, 0.1)
        return rep

    def test_same_decisions_pass(self):
        rep = self._eval(self.ds, json.loads(json.dumps(self.ds)))
        self.assertEqual(rep.errors, [])
        self.assertTrue(rep.info["draw_screen_matches_freeze"])
        self.assertEqual(rep.info["draw_screen"], self.ds)

    def test_different_decisions_fail(self):
        rep = self._eval({"random": {}, "replay": {}, "screened": {}}, self.ds)
        self.assertEqual(len(rep.errors), 1)
        self.assertIn("not a function of the inputs", rep.errors[0])
        rep = self._eval(dict(self.ds, screened={"w1|2": ["router_near_tie"]}), self.ds)
        self.assertEqual(len(rep.errors), 1)

    def test_nothing_recorded_no_comparison(self):
        self.assertEqual(self._eval(self.ds, None).errors, [])
        self.assertEqual(self._eval(None, self.ds).errors, [])


class TemplateTest(unittest.TestCase):
    def test_generated_cases_forward_screen_note(self):
        src = FL.render_cases({"kind": "k", "target": "m:C", "prefix": "model.layers.0", "contexts": [1024],
                               "widths": [1]})
        self.assertIn("def screen_note():\n    return _C.screen_note()", src)

    def test_no_model_specific_names(self):
        # generic: no model / layer / draw name in the screen
        with open(os.path.join(_SCRIPTS, "cases_vllm.py")) as fh:
            src = fh.read()
        start = src.index("# -- indexer top-k boundary ties")
        block = src[start:src.index("class DecoderCases:")]
        for word in ("DeepSeek", "deepseek", "V4", "csa", "w1_ctx", "131072", "layers."):
            self.assertNotIn(word, block)


if __name__ == "__main__":
    unittest.main()
