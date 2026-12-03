"""SGLang DSA decoder layers (w300_eval GLM-5.3, gaps G3 / G6): the (hidden, top-k) output, prev_topk_indices as
sequence positions, and the index-K page mapping (layer_capture_sglang / cases_sglang helpers, CPU only)."""
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

try:
    import torch
except ImportError:  # L0 without torch
    torch = None

if torch is not None:
    import layer_capture_sglang as LCS  # noqa: E402


@unittest.skipIf(torch is None, "needs torch")
class SplitOutTest(unittest.TestCase):
    def test_owed_tuple(self):
        owed = types.SimpleNamespace(contribution=object())
        self.assertEqual(LCS.split_out((owed, None)), (owed, None))
        t = torch.zeros(1, 4, dtype=torch.int32)
        self.assertIs(LCS.split_out((owed, t))[1], t)

    def test_plain_output_unchanged(self):
        h = torch.zeros(2, 8)
        self.assertEqual(LCS.split_out(h)[1], None)
        self.assertIs(LCS.split_out(h)[0], h)
        # a (branch, residual) float pair is not a top-k output
        pair = (torch.zeros(2), torch.zeros(2))
        self.assertIsNone(LCS.split_out(pair)[1])


@unittest.skipIf(torch is None, "needs torch")
class TopkPositionsTest(unittest.TestCase):
    def _fb(self, lens, rows):
        return types.SimpleNamespace(seq_lens=torch.tensor(lens), req_pool_indices=torch.tensor(rows))

    def test_roundtrip_onto_other_rows(self):
        r2t = torch.zeros(4, 16, dtype=torch.int64)
        r2t[1, :5] = torch.tensor([64, 65, 66, 67, 68])
        r2t[2, :3] = torch.tensor([128, 129, 130])
        topk = torch.tensor([[68, 64, 66, -1], [130, 128, -1, -1]], dtype=torch.int32)
        pos = LCS.topk_to_positions(topk, self._fb([5, 3], [1, 2]), r2t)
        self.assertEqual(pos.tolist(), [[4, 0, 2, -1], [2, 0, -1, -1]])
        self.assertEqual(pos.dtype, torch.int32)
        new = [torch.arange(192, 197), torch.arange(256, 259)]
        back = LCS.positions_to_topk(pos, new, [5, 3])
        self.assertEqual(back.tolist(), [[196, 192, 194, -1], [258, 256, -1, -1]])

    def test_location_outside_the_sequence_is_refused(self):
        r2t = torch.zeros(2, 8, dtype=torch.int64)
        r2t[0, :2] = torch.tensor([10, 11])
        with self.assertRaisesRegex(RuntimeError, "outside its own"):
            LCS.topk_to_positions(torch.tensor([[12, -1]]), self._fb([2], [0]), r2t)

    def test_fresh_shorter_sequence_drops_positions_past_its_length(self):
        pos = torch.tensor([[0, 1, 2, 3, -1]], dtype=torch.int32)
        back = LCS.positions_to_topk(pos, [torch.arange(64, 66)], [2])
        self.assertEqual(back.tolist(), [[64, 65, -1, -1, -1]])


@unittest.skipIf(torch is None, "needs torch")
class IndexKPagesTest(unittest.TestCase):
    def test_page_aligned(self):
        ids = torch.cat([torch.arange(128, 192), torch.arange(640, 650)])
        self.assertEqual(LCS.index_k_pages_of(ids, 64).tolist(), [2, 10])

    def test_unaligned_refused(self):
        with self.assertRaisesRegex(ValueError, "not page-aligned"):
            LCS.index_k_pages_of(torch.arange(1, 10), 64)
        ids = torch.cat([torch.arange(0, 32), torch.arange(96, 128)])     # one logical page over two pages
        with self.assertRaisesRegex(ValueError, "spread over several pages"):
            LCS.index_k_pages_of(ids, 64)

    def test_index_k_buffer_probe(self):
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        self.assertIsNone(LCS.index_k_buffer(layer, object()))           # no indexer: no index-K
        layer.self_attn.indexer = torch.nn.Module()
        layer.self_attn.indexer.layer_id = 3
        self.assertIn("no get_index_k_with_scale_buffer", LCS.index_k_buffer(layer, object()))
        buf = torch.zeros(5, 64 * 132, dtype=torch.uint8)
        pool = types.SimpleNamespace(get_index_k_with_scale_buffer=lambda i: buf, index_page_size=64,
                                     start_layer=0, skip_topk_layers=[False] * 4)
        b, ips, lid = LCS.index_k_buffer(layer, pool)
        self.assertIs(b, buf)
        self.assertEqual((ips, lid), (64, 3))
        pool.skip_topk_layers[3] = True
        self.assertIn("skip_topk", LCS.index_k_buffer(layer, pool))


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(torch is None, "needs torch")
class SglTopkLayoutTest(unittest.TestCase):
    def test_paged_v2_layout_and_tie(self):
        import cases_vllm as CV
        try:
            import cases_sglang as CS
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        self.assertIn(("sglang.srt.layers.attention.dsa.dsa_topk_backend", "_topk_transform_v2_paged",
                       "sgl_paged_v2"), CS.SGL_TOPK_OPS)
        logits = torch.tensor([[5.0, 3.0, 3.0, 1.0, 9.0], [4.0, 2.0, 1.0, 0.5, -1.0]])
        lengths = torch.tensor([4, 5])
        lg, starts, ends, out, k, stable = CS._sgl_topk_args("sgl_paged_v2", (logits, lengths, 2, object()), {})
        self.assertIs(lg, logits)
        self.assertIsNone(starts)
        self.assertIsNone(out)
        self.assertEqual((k, stable), (2, False))
        b = CV.topk_boundary(lg, ends, k)
        self.assertEqual(b["tie"].tolist(), [True, False])     # row 0: 3.0 == 3.0 at the k / k+1 boundary


    def test_vendored_cases_vllm_unchanged_and_wrapped(self):
        import cases_vllm as CV
        try:
            import cases_sglang as CS
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        self.assertNotIn("sgl_paged_v2", open(CV.__file__).read())     # the pinned file keeps its base bytes
        base = CS._CV_TOPK_ARGS
        args = (torch.zeros(1, 4), None, torch.tensor([3]), None)
        CS.cv._topk_args = CS._sgl_topk_args
        try:
            self.assertIs(CS.cv._topk_args, CS._sgl_topk_args)
            # other layouts are delegated to the vendored function unchanged
            for layout in ("decode", "prefill"):
                try:
                    r1 = base(layout, args, {})
                except Exception as e1:   # noqa: BLE001
                    r1 = type(e1)
                try:
                    r2 = CS._sgl_topk_args(layout, args, {})
                except Exception as e2:   # noqa: BLE001
                    r2 = type(e2)
                self.assertEqual(type(r1), type(r2))
        finally:
            CS.cv._topk_args = base


@unittest.skipIf(torch is None, "needs torch")
class IndexerTopkTest(unittest.TestCase):
    def test_indexer_topk(self):
        class Ind(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_id, self.index_topk = 1, 2048

        class Attn(torch.nn.Module):
            def __init__(self, ind):
                super().__init__()
                if ind:
                    self.indexer = Ind()

        class L(torch.nn.Module):
            def __init__(self, ind):
                super().__init__()
                self.self_attn = Attn(ind)
        self.assertEqual(LCS.indexer_topk(L(True)), 2048)
        self.assertIsNone(LCS.indexer_topk(L(False)))


@unittest.skipIf(torch is None, "needs torch")
class CanonicalIndexerHookTest(unittest.TestCase):
    def test_returned_topk_is_sorted_negative_last(self):
        class Ind(torch.nn.Module):
            layer_id = 3

            def forward(self, x):
                return x.clone()

        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.indexer = Ind()
        hs = LCS.canonical_indexer_hooks(layer)
        self.assertEqual(len(hs), 1)
        out = layer.self_attn.indexer(torch.tensor([[7, -1, 3, 9], [2, 1, -1, -1]], dtype=torch.int32))
        self.assertEqual(out.tolist(), [[3, 7, 9, -1], [1, 2, -1, -1]])
        for h in hs:
            h.remove()
        self.assertEqual(layer.self_attn.indexer(torch.tensor([[2, 1]])).tolist(), [[2, 1]])


class ForwardParamNamesTest(unittest.TestCase):
    def test_wrapper_subclass_resolves_to_the_base_forward(self):
        import layer_capture_sglang as L

        class Base:
            def forward(self, positions, hidden_states, forward_batch, zero_allocator, prev_topk_indices=None):
                return None

        class Mk(Base):
            def forward(self, *args, **kwargs):
                return super().forward(*args, **kwargs)

        want = ["positions", "hidden_states", "forward_batch", "zero_allocator", "prev_topk_indices"]
        self.assertEqual(L.forward_param_names(Mk), want)
        self.assertEqual(L.forward_param_names(Base), want)
        self.assertIsNone(L.forward_param_names(object))
