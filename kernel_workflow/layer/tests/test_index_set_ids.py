"""CPU tests (T6c2 A1/A2): the capture keeps the native index SELECTION per step, the reference reads it.

A1 (vendored layer_capture): ``IndexSetTracker`` stores, for each step in which a submodule wrote a
constructor-supplied integer buffer as an index set, the canonical rows [:n] the consumers read
(``extra["index_sets"][name]["ids"]``, [n, width], the buffer's dtype). Additive: no ids for a buffer that
was not written or not written as a set; the declaration, ``index_set_problems`` and verify_freeze ignore the
per-step ids (only a malformed ids tensor is a new error); the ids go through the recorder's byte budget.
A2 (ref_stage_lib): ``native_index_rows(extra, name)`` reads them; ``topk_ties`` adopts them only for NaN
entries and inside the tie band (exact ties included), and counts the adoptions.

``MK_C2_SCRIPTS`` selects the scripts dir under test (default: this tree); pointing it at the pre-edit copy
makes the behaviour tests fail or error.
"""

import importlib.util
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_TREE = os.path.join(os.path.dirname(_HERE), "scripts")
_SCRIPTS = os.path.abspath(os.environ.get("MK_C2_SCRIPTS") or _TREE)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _mod(name):
    key = f"_c2ids_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, os.path.join(_SCRIPTS, f"{name}.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[key] = m                     # before exec: dataclasses look their module up
        saved = list(sys.path)
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop(key, None)
            raise
        finally:
            sys.path[:] = saved
    return sys.modules[key]


def _canonical(rows):
    big = torch.iinfo(rows.dtype).max
    s = torch.where(rows < 0, big, rows).sort(-1).values
    return torch.where(s == big, -1, s)


if HAVE_TORCH:
    class _Indexer(nn.Module):
        """Writes a permuted set into rows [:n] (a new order each call); ``dup``: a repeated index."""

        def __init__(self, buf, dup=False):
            super().__init__()
            self.buf, self.dup, self.calls = buf, dup, 0

        def forward(self, x):
            n, k = x.shape[0], self.buf.shape[1]
            g = torch.Generator().manual_seed(7 + self.calls)
            self.calls += 1
            for r in range(n):
                vals = torch.arange(k, dtype=self.buf.dtype) * 5 + r + self.calls
                vals[-1] = -1
                if self.dup:
                    vals[1] = vals[0]
                self.buf[r] = vals[torch.randperm(k, generator=g)]
            return x

    class _Attn(nn.Module):
        def __init__(self, buf, dup=False, indexer=True):
            super().__init__()
            self.topk = buf
            self.indexer = _Indexer(buf, dup) if indexer else None

        def forward(self, x):
            if self.indexer is not None:
                self.indexer(x)
            rows = self.topk[: x.shape[0]].float()
            return x + (rows * torch.arange(1, rows.shape[1] + 1)).sum(-1, keepdim=True)

    class _Layer(nn.Module):
        def __init__(self, buf, dup=False, indexer=True):
            super().__init__()
            self.attn = _Attn(buf, dup, indexer)
            self.mlp = nn.Linear(2, 2)

        def forward(self, x):
            return self.mlp(self.attn(x))


def _record(LC, layer, buf, x, steps=2, **kw):
    rec = LC.BoundaryRecorder(layer, max_steps=steps, index_sets={"topk": buf}, **kw).install()
    for _ in range(steps):
        layer(x)
    rec.remove()
    return rec


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class CapturedIdsTest(unittest.TestCase):
    """A1: the recorder keeps the canonical rows of a set-like write, per step."""

    def setUp(self):
        self.LC = _mod("layer_capture")

    def test_ids_are_the_canonical_rows_the_consumer_read(self):
        buf = torch.full((5, 6), 99, dtype=torch.int32)
        layer = _Layer(buf)
        rec = _record(self.LC, layer, buf, torch.ones(3, 2), steps=2)
        for i, st in enumerate(rec.steps):
            ev = st["extra"]["index_sets"]["topk"]
            ids = ev.get("ids")
            self.assertTrue(torch.is_tensor(ids), f"step {i}: no ids in {sorted(ev)}")
            self.assertEqual((ids.dtype, list(ids.shape), ids.device.type), (torch.int32, [3, 6], "cpu"))
            self.assertTrue(torch.equal(ids, _canonical(ids.clone())))
        # step 1's ids are what the buffer holds after the last recorded call (rows [:n] only)
        self.assertTrue(torch.equal(rec.steps[1]["extra"]["index_sets"]["topk"]["ids"], buf[:3]))
        # per-step data: the two calls wrote different sets
        self.assertFalse(torch.equal(rec.steps[0]["extra"]["index_sets"]["topk"]["ids"],
                                     rec.steps[1]["extra"]["index_sets"]["topk"]["ids"]))
        # a copy, not a view of the live buffer
        buf.fill_(0)
        self.assertNotEqual(int(rec.steps[1]["extra"]["index_sets"]["topk"]["ids"].abs().sum()), 0)

    def test_no_ids_without_a_set_write(self):
        buf = torch.tensor([[5, 1, -1, 3]], dtype=torch.int32)
        rec = _record(self.LC, _Layer(buf, indexer=False), buf, torch.ones(1, 2), steps=1)
        self.assertNotIn("ids", rec.steps[0]["extra"]["index_sets"]["topk"])
        buf2 = torch.zeros(2, 4, dtype=torch.int32)
        rec = _record(self.LC, _Layer(buf2, dup=True), buf2, torch.ones(1, 2), steps=1)
        ev = rec.steps[0]["extra"]["index_sets"]["topk"]
        self.assertEqual((ev["written"], ev["set_like"]), (True, False))
        self.assertNotIn("ids", ev)

    def test_declaration_and_checks_ignore_the_ids(self):
        LC = self.LC
        buf = torch.full((4, 6), 99, dtype=torch.int32)
        rec = _record(LC, _Layer(buf), buf, torch.ones(2, 2), steps=3)
        pay = rec.payload()
        stripped = {"steps": [{"extra": {"index_sets": {k: {kk: vv for kk, vv in e.items() if kk != "ids"}
                                                        for k, e in s["extra"]["index_sets"].items()}}}
                              for s in pay["steps"]]}
        want = {"topk": {"rule": "sorted_rows_negative_last", "writers": ["attn.indexer"], "width": 6}}
        self.assertEqual(LC.index_set_declaration(pay), want)
        self.assertEqual(LC.index_set_declaration(stripped), want)
        errs, notes, decl = LC.index_set_problems([pay, pay])
        self.assertEqual((errs, notes, decl), ([], [], want))
        # ranks may select differently per step: ids that differ across ranks are not a declaration difference
        other = {"steps": [{"extra": {"index_sets": {"topk": dict(s["extra"]["index_sets"]["topk"],
                                                                  ids=_canonical(torch.tensor([[1, 2, 3, 4, 5, -1],
                                                                                               [0, 6, 7, 8, 9, -1]],
                                                                                              dtype=torch.int32)))}}}
                           for s in pay["steps"]]}
        self.assertEqual(LC.index_set_problems([pay, other])[0], [])

    def test_malformed_ids_are_an_error(self):
        LC = self.LC
        buf = torch.full((4, 6), 99, dtype=torch.int32)
        pay = _record(LC, _Layer(buf), buf, torch.ones(2, 2), steps=1).payload()
        ev = pay["steps"][0]["extra"]["index_sets"]["topk"]
        ev["ids"] = ev["ids"].flip(-1)                          # not canonical
        errs = LC.index_set_problems([pay])[0]
        self.assertTrue(any("canonical" in e for e in errs), errs)
        ev["ids"] = ev["ids"][:1]                                # wrong shape
        self.assertTrue(any("shape" in e for e in LC.index_set_problems([pay])[0]))

    def test_ids_respect_the_byte_budget(self):
        buf = torch.full((4, 6), 99, dtype=torch.int32)
        layer = _Layer(buf)
        x = torch.ones(2, 2)
        rec = _record(self.LC, layer, buf, x, steps=1, byte_budget=10**6)
        self.assertGreaterEqual(rec.used, 2 * 6 * 4)            # the ids are counted
        rec = _record(self.LC, layer, buf, x, steps=1, case_byte_limit=40)   # 48-byte ids exceed it
        ids = rec.steps[0]["extra"]["index_sets"]["topk"]["ids"]
        self.assertIsInstance(ids, dict)
        self.assertIn("_skipped", ids)
        self.assertTrue(any(k.endswith("index_sets.topk.ids") for k in rec.skipped))
        self.assertIsNone(self.LC.index_rows(rec.steps[0]["extra"], "topk"))
        self.assertEqual(self.LC.index_set_problems([rec.payload()])[0], [])

    def test_index_rows_accessor(self):
        buf = torch.full((4, 6), 99, dtype=torch.int32)
        rec = _record(self.LC, _Layer(buf), buf, torch.ones(2, 2), steps=1)
        ex = rec.steps[0]["extra"]
        self.assertTrue(torch.equal(self.LC.index_rows(ex, "topk"), ex["index_sets"]["topk"]["ids"]))
        for bad in (None, {}, {"index_sets": {}}, {"index_sets": {"topk": {"written": False}}}):
            self.assertIsNone(self.LC.index_rows(bad, "topk"))
        self.assertIsNone(self.LC.index_rows(ex, "other"))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class VerifyFreezeIdsTest(unittest.TestCase):
    """verify_freeze.check_index_sets: per-step ids never change the derived declaration (pass semantics)."""

    def test_check_index_sets_with_ids(self):
        LC = _mod("layer_capture")
        VF = _mod("verify_freeze")
        buf = torch.full((4, 6), 99, dtype=torch.int32)
        pay = _record(LC, _Layer(buf), buf, torch.ones(2, 2), steps=2).payload()

        class Rep:
            def __init__(self):
                self.errors, self.warnings, self.info = [], [], {}

            def err(self, m):
                self.errors.append(m)

            def warn(self, m):
                self.warnings.append(m)
        decl = LC.index_set_declaration(pay)
        rep = Rep()
        VF.check_index_sets(LC, [pay["steps"]] * 4, {"index_sets": decl}, rep)
        self.assertEqual(rep.errors, [])
        self.assertTrue(any("ids" in e["topk"] for s in pay["steps"] for e in [s["extra"]["index_sets"]]))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class RefNativeIdsTest(unittest.TestCase):
    """A2: the reference reads the captured selection and adopts it only where its own ranking is undefined."""

    def setUp(self):
        self.L = _mod("ref_stage_lib")

    def test_native_index_rows(self):
        L = self.L
        ids = torch.tensor([[1, 4, -1]], dtype=torch.int32)
        ex = {"index_sets": {"topk": {"written": True, "set_like": True, "rows": 1, "width": 3, "ids": ids}}}
        self.assertIs(L.native_index_rows(ex, "topk"), ids)
        for bad in (None, {}, {"index_sets": {"topk": {"ids": {"_skipped": {}}}}}, {"index_sets": None}):
            self.assertIsNone(L.native_index_rows(bad, "topk"))

    def test_captured_ids_drive_topk_ties_end_to_end(self):
        """The rows a capture recorded feed topk_ties directly; a near-tie the kernel broke the other way
        is adopted and counted, everything clearly above / below the band is the reference's own."""
        L, LC = self.L, _mod("layer_capture")
        buf = torch.full((2, 4), -1, dtype=torch.int32)

        class W(nn.Module):
            def __init__(self):
                super().__init__()
                self.b = buf

            def forward(self, x):
                self.b[0] = torch.tensor([4, -1, 0, 1], dtype=torch.int32)   # kernel's order: arbitrary
                return x

        class Lay(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = W()

            def forward(self, x):
                return self.w(x)
        rec = _record(LC, Lay(), buf, torch.ones(1, 2), steps=1)
        nat = L.native_index_rows(rec.steps[0]["extra"], "topk")
        self.assertEqual(nat.tolist(), [[0, 1, 4, -1]])
        s = torch.tensor([[9.0, 8.0, 5.0004, 1.0, 5.0, 0.5]])
        ids, ad = L.topk_ties(s, 3, tie_rel=1e-3, native_ids=nat)
        self.assertEqual(sorted(ids[0].tolist()), [0, 1, 4])
        self.assertEqual(ad.tolist(), [1])
        ids, ad = L.topk_ties(s, 3, native_ids=nat)                     # outside an exact tie: own choice
        self.assertEqual(sorted(ids[0].tolist()), [0, 1, 2])
        self.assertEqual(ad.tolist(), [0])

    def test_exact_ties_follow_the_kernel(self):
        """Equal scores have no order: with native ids the kernel's tie-break is adopted (counted) even
        at tie_rel=0; without native ids the lower index wins as before."""
        L = self.L
        s = torch.tensor([3.0, 2.0, 1.0, 1.0, 1.0, 0.0])
        self.assertEqual(L.topk_ties(s, 3)[0].tolist(), [0, 1, 2])
        ids, ad = L.topk_ties(s, 3, native_ids=torch.tensor([4, 0, 1]))
        self.assertEqual(sorted(ids.tolist()), [0, 1, 4])
        self.assertEqual(int(ad), 1)
        ids, ad = L.topk_ties(s, 3, native_ids=torch.tensor([0, 1, 5]))    # 5 is below: not excused
        self.assertEqual(sorted(ids.tolist()), [0, 1, 2])
        self.assertEqual(int(ad), 0)

    def test_adoption_is_counted_per_row(self):
        L = self.L
        s = torch.tensor([[10.0, 5.0, 4.9999, 1.0], [float("nan"), 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0]])
        nat = torch.tensor([[0, 2], [0, 1], [0, 3]])
        ids, ad = L.topk_ties(s, 2, tie_rel=1e-3, native_ids=nat, nan="native")
        self.assertEqual([sorted(r) for r in ids.tolist()], [[0, 2], [0, 1], [0, 1]])
        self.assertEqual(ad.tolist(), [1, 1, 0])     # band swap; NaN taken; a kernel choice far below: not excused

    def test_indexer_scores_maxnum_relu(self):
        """A key whose fp8 bytes decode to NaN: torch.relu keeps NaN; a maxNum relu (Triton tl.maximum on
        AMD / NVIDIA) gives every head 0, so the key's logit is a finite 0 and the top-k is defined."""
        L = self.L
        q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        k = torch.tensor([[1.0, 2.0], [float("nan"), 1.0], [-1.0, -1.0], [0.5, 0.25]])
        w = torch.tensor([1.0, -2.0])
        p = L.indexer_scores(q, k, w)
        self.assertTrue(torch.isnan(p[1]))
        m = L.indexer_scores(q, k, w, relu_nan="maxnum", k_scale=torch.tensor([1.0, 3.0, 1.0, 2.0]))
        self.assertEqual(m.tolist(), [1.0 - 4.0, 0.0, 0.0, (0.5 - 0.5) * 2.0])
        self.assertTrue(torch.equal(L.indexer_scores(q, k[[0, 2, 3]], w, relu_nan="maxnum"), p[[0, 2, 3]]))
        with self.assertRaises(ValueError):
            L.indexer_scores(q, k, w, relu_nan="zero")


if __name__ == "__main__":
    unittest.main()
