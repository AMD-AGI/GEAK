"""The set judgment of an index-set output (a sparse indexer's top-k; indexer task book §I2.4).

``ref_stage_lib.index_set_ref / index_set_select / index_set_violations / index_set_scores_err``,
``contract_stage.compare`` with ``numerics["index_set"]`` and ``compare_index_scores``, and
``stage_cases.make_correct`` pairing a scores output with its index-set output. Negative controls:
a swapped non-tied element, a missing forced element, scores scaled beyond the tolerance, a wrong
count, a non-canonical order and duplicates must all FAIL; swaps inside the bands must PASS.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

import torch  # noqa: E402

import contract_stage as CS  # noqa: E402
import ref_stage_lib as L  # noqa: E402
import stage_cases as SC  # noqa: E402


def _ref(scores, band=0.0, forced=None):
    return L.index_set_ref(torch.tensor(scores, dtype=torch.float64).unsqueeze(0), band,
                           None if forced is None else torch.tensor(forced).unsqueeze(0))


def _sel(ids):
    return torch.tensor([ids], dtype=torch.int32)


class SelectTest(unittest.TestCase):
    def test_canonical_selection(self):
        ref = _ref([0.1, 5.0, 3.0, float("-inf"), 4.0, 0.2])
        self.assertEqual(L.index_set_select(ref, 3).tolist(), [[1, 2, 4]])

    def test_short_row_pads_minus_one(self):
        ref = _ref([1.0, float("-inf"), 2.0, float("-inf")])
        self.assertEqual(L.index_set_select(ref, 4).tolist(), [[0, 2, -1, -1]])

    def test_forced_first(self):
        ref = _ref([0.0, 5.0, 3.0, 4.0], forced=[True, False, False, False])
        self.assertEqual(L.index_set_select(ref, 2).tolist(), [[0, 1]])

    def test_equal_scores_to_lower_index(self):
        ref = _ref([1.0, 2.0, 2.0, 2.0])
        self.assertEqual(L.index_set_select(ref, 2).tolist(), [[1, 2]])

    def test_nan_is_not_a_candidate(self):
        ref = _ref([float("nan"), 1.0, 2.0])
        self.assertEqual(L.index_set_select(ref, 3).tolist(), [[1, 2, -1]])


class ViolationsTest(unittest.TestCase):
    S = [0.1, 5.0, 3.0, float("-inf"), 4.0, 0.2, 2.9999]

    def test_exact_pass(self):
        ref = _ref(self.S)
        self.assertEqual(L.index_set_violations(_sel([1, 2, 4]), ref), 0)

    def test_near_tie_swap_inside_band_passes(self):
        ref = _ref(self.S, band=1e-3)
        self.assertEqual(L.index_set_violations(_sel([1, 4, 6]), ref), 0)

    def test_near_tie_swap_outside_band_fails(self):
        ref = _ref(self.S, band=1e-6)
        self.assertGreater(L.index_set_violations(_sel([1, 4, 6]), ref), 0)

    def test_exact_tie_either_way(self):
        ref = _ref([1.0, 2.0, 2.0, 2.0])
        for ids in ([1, 2], [1, 3], [2, 3]):
            self.assertEqual(L.index_set_violations(_sel(ids), ref), 0, ids)

    def test_non_tied_swap_fails(self):
        ref = _ref(self.S, band=1e-3)
        n, notes = L.index_set_violations(_sel([1, 2, 5]), ref, detail=True)
        self.assertGreater(n, 0)
        self.assertIn("k-th boundary", notes[0])

    def test_missing_forced_fails(self):
        ref = _ref(self.S, band=1e-3, forced=[True] + [False] * 6)
        self.assertEqual(L.index_set_violations(_sel([0, 1, 4]), ref), 0)
        n, notes = L.index_set_violations(_sel([1, 2, 4]), ref, detail=True)
        self.assertGreater(n, 0)
        self.assertIn("forced", notes[0])

    def test_non_canonical_fails(self):
        ref = _ref(self.S)
        self.assertGreater(L.index_set_violations(_sel([4, 1, 2]), ref), 0)
        self.assertGreater(L.index_set_violations(torch.tensor([[1, -1, 2, 4]], dtype=torch.int32),
                                                  L.index_set_ref(torch.tensor([self.S]), 0.0)), 0)

    def test_duplicates_fail(self):
        ref = _ref(self.S)
        self.assertGreater(L.index_set_violations(_sel([1, 1, 4]), ref), 0)

    def test_wrong_count_fails(self):
        ref = _ref([1.0, float("-inf"), 2.0, float("-inf")])
        self.assertEqual(L.index_set_violations(_sel([0, 2, -1, -1]), ref), 0)
        self.assertGreater(L.index_set_violations(_sel([2, -1, -1, -1]), ref), 0)

    def test_non_candidate_fails(self):
        ref = _ref([1.0, float("-inf"), 2.0, float("-inf")])
        self.assertGreater(L.index_set_violations(_sel([0, 1, 2, -1]), ref), 0)

    def test_out_of_range_fails(self):
        ref = _ref([1.0, 2.0])
        self.assertGreater(L.index_set_violations(_sel([0, 7]), ref), 0)

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            L.index_set_violations(_sel([0]), torch.zeros(1, 2, 4))


class CompareTest(unittest.TestCase):
    NUM = {"index_set": {"rule": "sorted_rows_negative_last"}, "tol": 1.0}

    def test_compare_index_set_branch(self):
        ref = _ref([0.1, 5.0, 3.0, 4.0])
        self.assertEqual(CS.compare(_sel([1, 2, 3]), ref, self.NUM), (True, 0.0))
        ok, err = CS.compare(_sel([0, 2, 3]), ref, self.NUM)
        self.assertFalse(ok)
        self.assertGreater(err, 0)

    def test_count_numerics(self):
        self.assertTrue(CS.is_count_numerics(self.NUM))
        self.assertTrue(CS.is_count_numerics({"tol": 0.0, "max_abs": 0.0}))
        self.assertFalse(CS.is_count_numerics({"tol": 0.01}))

    def test_existing_forms_unchanged(self):
        a = torch.tensor([1.0, 2.0])
        self.assertTrue(CS.compare(a, a.double(), {"tol": 1e-6})[0])
        self.assertEqual(CS.compare(a, a, {"tol": 0.0, "max_abs": 0.0}), (True, 0.0))
        with self.assertRaises(ValueError):
            CS.compare(a, torch.zeros(3), {"tol": 1e-3})

    def test_scores(self):
        ref = _ref([0.1, 5.0, 3.0, 4.0], forced=[True, False, False, False])
        sel = _sel([0, 1, 3])
        good = torch.tensor([[float("inf"), 5.0, 4.0]])
        num = {"index_set_scores": {"of": "idx"}, "tol": 1e-3}
        self.assertTrue(CS.compare_index_scores(good, sel, ref, num)[0])
        self.assertTrue(CS.compare_index_scores(good * (1 + 1e-4), sel, ref, num)[0])
        # scores scaled beyond the tolerance: FAIL (the set itself is unchanged by a uniform scale)
        self.assertFalse(CS.compare_index_scores(good * 1.01, sel, ref, num)[0])
        # scores not aligned with the selection: FAIL
        self.assertFalse(CS.compare_index_scores(torch.tensor([[0.0, 4.0, 5.0]]), sel, ref, num)[0])


class MakeCorrectTest(unittest.TestCase):
    def test_pairs_scores_with_their_index_set(self):
        numerics = [("idx", {"index_set": {"rule": "sorted_rows_negative_last"}, "tol": 1.0}),
                    ("scores", {"index_set_scores": {"of": "idx"}, "tol": 1e-3})]
        correct = SC.make_correct(torch, numerics)
        ref = _ref([0.1, 5.0, 3.0, 4.0])
        sel = _sel([1, 2, 3])
        sc = torch.tensor([[5.0, 3.0, 4.0]])
        ok, worst = correct((sel, sc, ref, ref), None, None)
        self.assertTrue(ok)
        ok, worst = correct((sel, sc * 1.05, ref, ref), None, None)
        self.assertFalse(ok)
        self.assertGreater(worst, 1.0)
        ok, worst = correct((_sel([0, 1, 3]), sc, ref, ref), None, None)
        self.assertFalse(ok)

    def test_existing_outputs_unchanged(self):
        numerics = [("y", {"tol": 1e-3}), ("ids", {"tol": 0.0, "max_abs": 0.0})]
        correct = SC.make_correct(torch, numerics)
        y, ids = torch.ones(4), torch.arange(3, dtype=torch.int32)
        self.assertEqual(correct((y, ids, y.double(), ids), None, None), (True, 0.0))
        ok, worst = correct((y, ids + 1, y.double(), ids), None, None)
        self.assertFalse(ok)
        self.assertEqual(worst, 3.0)


class PerHeadTest(unittest.TestCase):
    """[rows, heads, k] selections against [rows, heads, 3, N] references: judged per (row, head)."""

    def _ref(self):
        s = torch.tensor([[[0.1, 5.0, 3.0, 4.0], [9.0, 1.0, 2.0, 0.5], [1.0, 1.0, 7.0, 6.0]],
                          [[2.0, 1.0, 0.0, 3.0], [0.0, 0.0, 0.0, 5.0], [4.0, 3.0, 2.0, 1.0]]], dtype=torch.float64)
        return L.index_set_ref(s.reshape(-1, 4), 0.0).reshape(2, 3, 3, 4)

    def test_select_and_pass(self):
        ref = self._ref()
        sel = L.index_set_select(ref.reshape(-1, 3, 4), 2).reshape(2, 3, 2)
        self.assertEqual(L.index_set_violations(sel, ref), 0)
        self.assertTrue(CS.compare(sel.to(torch.int32), ref, {"index_set": {"rule": "sorted_rows_negative_last"},
                                                               "tol": 1.0})[0])

    def test_one_head_wrong_fails(self):
        ref = self._ref()
        sel = L.index_set_select(ref.reshape(-1, 3, 4), 2).reshape(2, 3, 2).clone()
        sel[1, 2] = torch.tensor([2, 3])          # head 2 of row 1 picked its two lowest scores
        self.assertGreater(L.index_set_violations(sel, ref), 0)

    def test_scores_per_head(self):
        ref = self._ref()
        sel = L.index_set_select(ref.reshape(-1, 3, 4), 2).reshape(2, 3, 2)
        sc = torch.gather(ref[:, :, 0], 2, sel)
        self.assertEqual(L.index_set_scores_err(sc, sel, ref), 0.0)
        self.assertGreater(L.index_set_scores_err(sc * 1.1, sel, ref), 0.05)


if __name__ == "__main__":
    unittest.main()
