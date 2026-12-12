"""CPU tests: the index-set rule for a per-token scratch buffer a submodule owns.

vLLM's Qwen3.8 QSA attention registers its own ``topk_indices_buffer`` (non-persistent, int32 [max_tokens, k])
and passes a view of it to its child ``self_attn.indexer``, which writes the selected SET of indices in a
run-dependent order; the attention reads the rows before it returns. The buffer is not a constructor tensor,
and the only module holding it is the reader. ``layer_capture.index_set_candidates`` adds such buffers as
candidates, ``IndexSetTracker`` opens a module passed a view of a candidate as its writer, and
``cases_vllm.index_set_hooks`` resolves the buffer by module path (``layer.get_buffer``).

``MK_OB_SCRIPTS`` selects the scripts dir under test (default: this tree).
"""

import importlib.util
import io
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_TREE = os.path.join(os.path.dirname(_HERE), "scripts")
_SCRIPTS = os.path.abspath(os.environ.get("MK_OB_SCRIPTS") or _TREE)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

NAME = "self_attn.topk_indices_buffer"


def _load(name):
    key = f"_ob_{name}_{abs(hash(_SCRIPTS))}"
    if key not in sys.modules:
        saved = list(sys.path)
        try:
            sys.path.insert(0, _SCRIPTS)
            spec = importlib.util.spec_from_file_location(key, os.path.join(_SCRIPTS, f"{name}.py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[key] = mod
            spec.loader.exec_module(mod)
        finally:
            sys.path[:] = saved
    return sys.modules[key]


if HAVE_TORCH:
    class _Indexer(nn.Module):
        """Writes a permuted SET of indices (a new order each call, -1 padding included) into ``out``."""

        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x, out):
            n, k = out.shape
            g = torch.Generator().manual_seed(900 + self.calls)
            self.calls += 1
            for r in range(n):
                vals = torch.arange(k, dtype=out.dtype) * 3 + r
                vals[-1] = -1
                out[r] = vals[torch.randperm(k, generator=g)]
            return x

    class _Attn(nn.Module):
        """Owns the buffer, passes ``topk_indices_buffer[:n]`` to its indexer and consumes the rows in index
        order before returning (an order-dependent result)."""

        def __init__(self, rows=8, k=5):
            super().__init__()
            self.register_buffer("topk_indices_buffer", torch.full((rows, k), 77, dtype=torch.int32),
                                 persistent=False)
            self.register_buffer("persistent_ids", torch.zeros(rows, k, dtype=torch.int32))
            self.register_buffer("float_scratch", torch.zeros(rows, k), persistent=False)
            self.register_buffer("flat_ids", torch.zeros(rows, dtype=torch.int32), persistent=False)
            self.indexer = _Indexer()
            self.w = nn.Parameter(torch.ones(1))
            self.seen = []

        def forward(self, x):
            n = x.shape[0]
            self.indexer(x, self.topk_indices_buffer[:n])
            rows = self.topk_indices_buffer[:n].clone()
            self.seen.append(rows)
            wts = torch.arange(1, rows.shape[1] + 1, dtype=torch.float32)
            return x + (rows.float() * wts).sum(-1, keepdim=True) * self.w

    class _Layer(nn.Module):
        def __init__(self, rows=8, k=5):
            super().__init__()
            self.self_attn = _Attn(rows, k)
            self.mlp = nn.Linear(2, 2)

        def forward(self, x):
            return self.mlp(self.self_attn(x))


def _canonical(rows):
    big = torch.iinfo(rows.dtype).max
    s = torch.where(rows < 0, big, rows).sort(-1).values
    return torch.where(s == big, -1, s)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class CandidatesTest(unittest.TestCase):
    def setUp(self):
        self.LC = _load("layer_capture")

    def test_only_nonpersistent_integer_rank2_buffers(self):
        layer = _Layer()
        self.assertEqual(sorted(self.LC.owned_index_buffers(layer)), [NAME])
        cands, owned = self.LC.index_set_candidates(layer)
        self.assertEqual(sorted(cands), [NAME])
        self.assertEqual(owned, {NAME})
        self.assertIs(cands[NAME], layer.self_attn.topk_indices_buffer)

    def test_same_storage_keeps_the_constructor_name(self):
        layer = _Layer()
        view = layer.self_attn.topk_indices_buffer[:4]
        cands, owned = self.LC.index_set_candidates(layer, {"topk_buf": view})
        self.assertEqual(sorted(cands), ["topk_buf"])
        self.assertEqual(owned, set())

    def test_constructor_non_index_tensors_dropped(self):
        layer = _Layer()
        cands, _ = self.LC.index_set_candidates(layer, {"w": torch.zeros(3, 3), "v": torch.zeros(3, dtype=torch.int64)})
        self.assertEqual(sorted(cands), [NAME])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class CaptureSideTest(unittest.TestCase):
    def setUp(self):
        self.LC = _load("layer_capture")

    def _record(self, steps=3, n=3, ctor=None):
        layer = _Layer()
        if ctor is not None:
            self.LC._CTOR[id(layer)] = {"tensors": ctor(layer)}
        try:
            rec = self.LC.BoundaryRecorder(layer, max_steps=steps).install()
            x = torch.ones(n, 2)
            outs = [layer(x) for _ in range(steps)]
            rec.remove()
        finally:
            self.LC._CTOR.pop(id(layer), None)
        return rec, outs, layer

    def test_write_attributed_to_the_argument_holder(self):
        rec, outs, layer = self._record()
        for s in rec.steps:
            ev = s["extra"]["index_sets"][NAME]
            self.assertEqual(ev["holders"], ["self_attn.indexer"])
            self.assertTrue(ev["written"] and ev["set_like"])
            self.assertNotIn("unattributed", ev)
            self.assertEqual(list(ev["ids"].shape), [3, 5])
            self.assertTrue(torch.equal(ev["ids"], _canonical(ev["ids"].clone())))

    def test_parent_reads_the_canonical_order(self):
        rec, outs, layer = self._record()
        for rows in layer.self_attn.seen:
            self.assertTrue(torch.equal(rows, _canonical(rows.clone())))
        self.assertTrue(torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2]))
        self.assertTrue((layer.self_attn.topk_indices_buffer[3:] == 77).all())

    def test_declaration_names_the_child_writer(self):
        rec, _, _ = self._record()
        decl = self.LC.index_set_declaration(rec.steps)
        self.assertEqual(sorted(decl), [NAME])
        self.assertEqual(decl[NAME]["writers"], ["self_attn.indexer"])
        self.assertEqual(decl[NAME]["width"], 5)

    def test_constructor_tensor_sharing_the_storage_is_one_candidate(self):
        rec, outs, _ = self._record(ctor=lambda lay: {"topk_buf": lay.self_attn.topk_indices_buffer})
        decl = self.LC.index_set_declaration(rec.steps)
        self.assertEqual(sorted(decl), ["topk_buf"])
        self.assertEqual(decl["topk_buf"]["writers"], ["self_attn.indexer"])
        self.assertEqual(sorted(rec.steps[0]["extra"]["index_sets"]), ["topk_buf"])

    def test_owned_buffer_skipped_in_a_call_with_more_tokens_than_rows(self):
        layer = _Layer(rows=2)
        rec = self.LC.BoundaryRecorder(layer, max_steps=1).install()
        layer.self_attn.forward = lambda x: x
        layer(torch.ones(3, 2))
        rec.remove()
        self.assertNotIn("index_sets", rec.steps[0].get("extra") or {})


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ReplaySideTest(unittest.TestCase):
    def setUp(self):
        self.LC = _load("layer_capture")
        try:
            self.CV = _load("cases_vllm")
        except Exception as exc:  # pragma: no cover - cases_vllm needs its own imports
            self.skipTest(f"cases_vllm not importable here: {exc}")

    def _replay(self, buffers):
        layer = _Layer()
        log = io.StringIO()
        decl = {NAME: {"rule": self.LC.INDEX_SET_RULE, "writers": ["self_attn.indexer"], "width": 5}}
        handles, hooked = self.CV.index_set_hooks(layer, buffers, decl, self.LC, log=log)
        x = torch.ones(3, 2)
        outs = [layer(x) for _ in range(3)]
        for h in handles:
            h.remove()
        return outs, hooked, log.getvalue(), layer

    def test_buffer_resolved_by_module_path(self):
        for buffers in (None, {}):
            outs, hooked, log, layer = self._replay(buffers)
            self.assertEqual(hooked, {NAME: ["self_attn.indexer"]})
            self.assertNotIn("not a constructor tensor", log)
            self.assertNotIn("did not run", log)
            self.assertNotIn("not found", log)
            self.assertNotEqual(layer.self_attn.indexer.calls, 0)
            for rows in layer.self_attn.seen:
                self.assertTrue(torch.equal(rows, _canonical(rows.clone())))
            self.assertTrue(torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2]))

    def test_unknown_path_noted_and_skipped(self):
        layer = _Layer()
        log = io.StringIO()
        handles, hooked = self.CV.index_set_hooks(layer, None, {"self_attn.nope": {"writers": []}}, self.LC, log=log)
        self.assertEqual((handles, hooked), ([], {}))
        self.assertIn("not a constructor tensor", log.getvalue())


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class PrefixCandidatesTest(unittest.TestCase):
    """prefix_live.Engine's layers 0..L (``prefix_index_sets``): an owned buffer with fewer rows than the engine's
    max_num_batched_tokens is not a candidate (a prefill chunk would have more tokens than rows)."""

    def setUp(self):
        self.LC = _load("layer_capture")
        self.PL = _load("prefix_live")

    def test_owned_buffer_needs_a_row_per_batched_token(self):
        P, LC = self.PL.prefix_index_sets, self.LC
        layer = _Layer(rows=8)
        self.assertEqual(sorted(P(LC, layer, None, 8)), [NAME])
        self.assertEqual(P(LC, layer, None, 9), {})
        ctor = {"topk_buf": torch.zeros(4, 5, dtype=torch.int32), "w": torch.zeros(4, 5)}
        self.assertEqual(sorted(P(LC, layer, ctor, 9)), ["topk_buf"])          # a constructor tensor stays
        self.assertEqual(sorted(P(LC, layer, ctor, 8)), [NAME, "topk_buf"])
        self.assertEqual(sorted(P(LC, None, ctor, 8)), ["topk_buf"])


if __name__ == "__main__":
    unittest.main()
