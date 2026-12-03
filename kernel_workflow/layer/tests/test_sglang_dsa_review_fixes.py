"""Review fixes on the SGLang DSA harness (w300_eval GLM-5.3, M2 round 2): the shared top-k's CONTENTS must come
back unchanged (not only the object), the index-K sequence runs must sit above the indexer's top-k at every frozen
width (fail closed), and the layer-class home follows a model-building hook (Ministral3 shape)."""
import contextlib
import os
import sys
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

try:
    import torch
except ImportError:  # L0 without torch
    torch = None


def _cs():
    try:
        import cases_sglang as CS
    except ModuleNotFoundError as exc:
        raise unittest.SkipTest(str(exc))
    return CS


@unittest.skipIf(torch is None, "needs torch")
class PrevTopkMutationTest(unittest.TestCase):
    def _env(self, CS, mutate):
        env = CS.LayerEnv.__new__(CS.LayerEnv)
        env.index, env._fwd_extra, env.topk_passthrough = 3, {}, True
        env.context = lambda kv: contextlib.nullcontext()
        env.stream_in = lambda kv, p, r: (p, types.SimpleNamespace(residual=p * 0))

        def layer(positions, hidden, fb, prev_topk_indices=None):
            if mutate:
                prev_topk_indices[0, 0] = 7
            return (hidden, prev_topk_indices)
        env.layer = layer
        return env

    def _call(self, CS, env):
        kv = types.SimpleNamespace(token_ids=None, fb=types.SimpleNamespace(seq_lens_cpu=torch.tensor([4])))
        prev = torch.tensor([[0, 1, 2, -1]])
        with mock.patch.object(CS.lcs, "positions_to_topk", lambda p, t, s: p.clone()), \
                mock.patch.object(CS.lcs, "split_out", lambda out: out), \
                mock.patch.object(CS.lcs, "owed_partial", lambda m: (m, None)), \
                mock.patch.object(CS.lcs, "PREV_TOPK_NAME", "prev_topk_indices"), \
                mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False):
            return env.forward(kv, torch.zeros(1), torch.ones(1, 2), torch.ones(1, 2), prev_topk_indices=prev)

    def test_passthrough_unchanged_is_exact(self):
        CS = _cs()
        b, _ = self._call(CS, self._env(CS, mutate=False))
        self.assertEqual(b.tolist(), [[1.0, 1.0]])

    def test_in_place_change_fails_the_compare(self):
        CS = _cs()
        b, _ = self._call(CS, self._env(CS, mutate=True))
        self.assertEqual(b.tolist(), [[2.0, 2.0]])     # reported as the wrong output it causes downstream


@unittest.skipIf(torch is None, "needs torch")
class IndexKSequenceRunsTest(unittest.TestCase):
    SIGS = [("w1_ctx1024", 1, 1024, [0]), ("w1_ctx8192", 1, 8192, [1]),
            ("w4_ctx1024", 4, 1024, [2]), ("w4_ctx8192", 4, 8192, [3])]

    def _cases(self, CS, topk, sigs=None):
        dc = CS.DecoderCases.__new__(CS.DecoderCases)
        dc.env = types.SimpleNamespace(index_k=object(), layer=object(), index=1)
        dc.sigs = lambda: list(sigs or self.SIGS)
        runs = []
        dc._seq_run = lambda s: runs.append([x[0] for x in s]) or [{"sig": s[0][0]}]
        dc.fresh_sequence = lambda: []
        return dc, runs

    def test_every_width_above_topk(self):
        CS = _cs()
        dc, runs = self._cases(CS, 2048)
        with mock.patch.object(CS.lcs, "indexer_topk", lambda layer: 2048), mock.patch.object(CS, "fresh_tol", lambda m: None):
            dc.sequence_cases(None, {})
        self.assertEqual(runs[1:], [["w1_ctx8192"], ["w4_ctx8192"]])

    def test_no_context_above_topk_fails_closed(self):
        CS = _cs()
        dc, runs = self._cases(CS, 2048, sigs=self.SIGS[:1] + self.SIGS[2:3])
        with mock.patch.object(CS.lcs, "indexer_topk", lambda layer: 2048), mock.patch.object(CS, "fresh_tol", lambda m: None):
            with self.assertRaisesRegex(RuntimeError, "no frozen context exceeds the indexer's top-k"):
                dc.sequence_cases(None, {})

    def test_unknown_topk_fails_closed(self):
        CS = _cs()
        dc, _ = self._cases(CS, None)
        with mock.patch.object(CS.lcs, "indexer_topk", lambda layer: None), mock.patch.object(CS, "fresh_tol", lambda m: None):
            with self.assertRaises(RuntimeError):
                dc.sequence_cases(None, {})


@unittest.skipIf(torch is None, "needs torch")
class LayerClassHookTest(unittest.TestCase):
    def test_overridden_init_model_keeps_the_registered_module(self):
        import fw_sglang as FS
        a = types.ModuleType("sglang.srt.models.fake_llama")
        b = types.ModuleType("sglang.srt.models.fake_ministral")

        class LlamaForCausalLM(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def _init_model(self):
                return None
        LlamaForCausalLM.__module__ = a.__name__
        a.LlamaForCausalLM = LlamaForCausalLM
        a.LlamaDecoderLayer = type("LlamaDecoderLayer", (torch.nn.Module,), {"__module__": a.__name__})
        Child = type("Ministral3ForCausalLM", (LlamaForCausalLM,), {"__module__": b.__name__,
                                                                    "_init_model": lambda self: None})
        b.Ministral3ForCausalLM = Child
        b.Ministral3DecoderLayer = type("Ministral3DecoderLayer", (torch.nn.Module,), {"__module__": b.__name__})
        reg = types.ModuleType("sglang.srt.models.registry")
        reg.ModelRegistry = type("R", (), {"resolve_model_cls": staticmethod(lambda archs: (Child, archs[0]))})
        with mock.patch.dict(sys.modules, {a.__name__: a, b.__name__: b, "sglang.srt.models.registry": reg}):
            cls, _ = FS.sglang_layer_class("Ministral3ForCausalLM")
        self.assertEqual(cls, "sglang.srt.models.fake_ministral:Ministral3DecoderLayer")


if __name__ == "__main__":
    unittest.main()
