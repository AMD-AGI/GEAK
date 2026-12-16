"""CPU tests of cases_sglang_topk (U3): the replay of an SGLang layer that returns its own top-k, and that every other
layer still runs the pinned cases_sglang path unchanged. No SGLang import, no GPU (the env is faked as in
test_sglang_dsa_review_fixes.PrevTopkMutationTest)."""

import contextlib
import importlib
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _ct():
    if _SCRIPTS not in sys.path:
        sys.path.insert(0, _SCRIPTS)
    try:
        return importlib.import_module("cases_sglang_topk")
    except ModuleNotFoundError as exc:
        raise unittest.SkipTest(str(exc))


def P(rows):
    return torch.tensor(rows, dtype=torch.int32)


@unittest.skipIf(torch is None, "needs torch")
class ForwardTest(unittest.TestCase):
    def setUp(self):
        self.CT = _ct()
        self.CS = self.CT.cs
        self.tok = [torch.tensor([9, 4, 11, 2, 7, 5]), torch.tensor([3, 13, 8, 6, 12])]

    def _env(self, ret, own=True, passthrough=False):
        CT = self.CT
        env = CT.TopkLayerEnv.__new__(CT.TopkLayerEnv)
        env.index, env._fwd_extra, env.topk_passthrough, env.topk_own = 6, {}, passthrough, own
        env.context = lambda kv: contextlib.nullcontext()
        env.stream_in = lambda kv, p, r: (p, types.SimpleNamespace(residual=p * 0))
        calls = []

        def layer(positions, hidden, fb, prev_topk_indices=None):
            calls.append(1)
            return (hidden, ret(prev_topk_indices))
        env.layer = layer
        env.calls = calls
        return env

    def _kv(self):
        T = self.CT.topk_out
        sl = torch.tensor([6, 5])
        return types.SimpleNamespace(token_ids=self.tok, seq_lens=sl, fb=types.SimpleNamespace(seq_lens_cpu=sl),
                                     topk_lut=T.positions_lut(self.tok, sl))

    def _call(self, env, prev=None):
        CS = self.CS
        kw = {} if prev is None else {"prev_topk_indices": prev}
        with mock.patch.object(CS.lcs, "positions_to_topk", lambda p, t, s: p.clone()), \
                mock.patch.object(CS.lcs, "owed_partial", lambda m: (m, None)), \
                mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False):
            return env.forward(self._kv(), torch.zeros(2), torch.ones(2, 3), torch.ones(2, 3), **kw)

    def test_own_forward_returns_three_leaves(self):
        own = P([[2, 4, 9, -1], [3, 6, 12, -1]])
        env = self._env(lambda prev: own)
        b, r, pos = self._call(env)
        self.assertEqual(b.tolist(), [[1.0] * 3] * 2)
        self.assertEqual(pos.tolist(), [[3, 1, 0, -1], [0, 3, 4, -1]])   # location order kept; the judge re-canonicalises
        self.assertEqual(pos.dtype, torch.int32)
        self.assertEqual(len(env.calls), 1)
        self.assertTrue(callable(env.layer) and not isinstance(env.layer, self.CT._SplitTopk))   # restored

    def test_own_forward_with_prev_keeps_the_contents_check(self):
        own = P([[2, 4, 9, -1], [3, 6, 12, -1]])

        def ret(prev):
            prev[0, 0] = 7          # a layer that also changes the shared top-k it got
            return own
        b, _, _ = self._call(self._env(ret), prev=P([[0, 1, -1, -1], [0, -1, -1, -1]]))
        self.assertEqual(b.tolist(), [[2.0] * 3] * 2)       # the b32391bf doubling, as in the base

    def test_candidate_without_its_own_topk_raises(self):
        with self.assertRaisesRegex(RuntimeError, "no top-k"):
            self._call(self._env(lambda prev: None))
        with self.assertRaisesRegex(RuntimeError, "its prev_topk_indices input"):
            self._call(self._env(lambda prev: prev), prev=P([[0, 1, -1, -1], [0, -1, -1, -1]]))

    def test_not_own_is_the_base_forward(self):
        def ret(prev):
            prev[0, 0] = 7
            return prev
        b, r = self._call(self._env(ret, own=False, passthrough=True), prev=P([[0, 1], [0, -1]]))
        self.assertEqual(b.tolist(), [[2.0] * 3] * 2)       # [[2, 2]]-style doubling: the base path
        out = self._call(self._env(lambda prev: prev, own=False, passthrough=True), prev=P([[0, 1], [0, -1]]))
        self.assertEqual(len(out), 2)

    def test_split_topk_delegates_and_is_restored_on_error(self):
        CT = self.CT
        real = types.SimpleNamespace(index_topk=2048)
        real_call = lambda *a, **k: (a[1], P([[1, 2]]))         # noqa: E731
        sink = {}
        s = CT._SplitTopk(types.SimpleNamespace(), sink)
        s.__dict__["_layer"] = real_call
        self.assertEqual(s(None, "h", None)[1], None)
        self.assertEqual((sink["calls"], sink["t"].tolist()), (1, [[1, 2]]))
        self.assertEqual(CT._SplitTopk(real, {}).index_topk, 2048)

        def boom(*a, **k):
            raise ValueError("kernel fault")
        env = self._env(lambda prev: None)
        env.layer = boom
        with self.assertRaises(ValueError):
            self._call(env)
        self.assertIs(env.layer, boom)

    def test_lcs_proxy(self):
        CT = self.CT
        env = CT.TopkLayerEnv.__new__(CT.TopkLayerEnv)
        self.assertIs(env.lcs.SglRecorder, CT.TopkOutRecorder)
        self.assertIs(env.lcs.split_out, CT.lcs.split_out)
        other = types.SimpleNamespace(SglRecorder=object, marker=1)
        env.lcs = other
        self.assertEqual(env.lcs.marker, 1)
        self.assertIs(env.lcs.SglRecorder, CT.TopkOutRecorder)


@unittest.skipIf(torch is None, "needs torch")
class CasesTest(unittest.TestCase):
    def setUp(self):
        self.CT = _ct()
        self.CS = self.CT.cs

    def _dc(self, own=True, tie=0.1):
        dc = self.CT.TopkDecoderCases.__new__(self.CT.TopkDecoderCases)
        dc.env = types.SimpleNamespace(topk_own=own, device="cpu")
        dc.compare = {"form": "decoder_residual", "router": {"tie_rel": tie}}
        dc._h = None
        return dc

    def _h(self):
        LC = importlib.import_module("layer_compare")
        h = types.SimpleNamespace(flatten_outputs=lambda x: [t for o in x for t in (o if isinstance(o, (list, tuple))
                                                                                     else [o])],
                                  correct=lambda o, r, t: (True, 0.0))
        h.correct = LC.make_correct(h, {"form": "decoder_residual"})
        return h

    def test_compare_call_and_read_out_put_the_topk_last(self):
        b, r, pos, s = torch.ones(2, 3), torch.ones(2, 3), P([[0, 1]]), torch.zeros(2, 3)
        gaps, alt = torch.tensor([0.5, 0.01]), torch.full((2, 3), float("nan"))
        dc = self._dc()
        h = self._h()
        dc._arm(h)
        with mock.patch.object(self.CS.DecoderCases, "_compare_call", lambda self, a: (b, r, pos, s, gaps, alt)):
            out = dc._compare_call(None)
        self.assertEqual([id(x) for x in out], [id(x) for x in (b, r, s, gaps, alt, pos)])
        base = self.CS.DecoderCases._router_informative(dc, (b, r, s, gaps, alt))
        self.assertEqual(dc._router_informative(out), base)
        with mock.patch.object(self.CS.DecoderCases, "replay",
                               lambda self, h, m: {"read_out": lambda: (b, r, pos, s, gaps, alt), "cases": []}):
            d = dc.replay(h, {})
        self.assertEqual([id(x) for x in d["read_out"]()], [id(x) for x in (b, r, s, gaps, alt, pos)])
        with mock.patch.object(self.CS.DecoderCases, "_compare_call", lambda self, a: (b, r, pos)):
            self.assertEqual(len(dc._compare_call(None)), 3)

    def test_guard_and_arming_after_mp_harness_replaces_correct(self):
        dc = self._dc()
        h = self._h()
        dc._h = h                                         # setup's h; mp_harness then installs layer_compare's
        with mock.patch.object(self.CS.DecoderCases, "_compare_call", lambda self, a: (1, 2, 3)):
            with self.assertRaisesRegex(RuntimeError, "topk_out judge not installed"):
                dc._compare_call(None)
            with mock.patch.object(self.CS.DecoderCases, "eager_cases", lambda self, h, m: []):
                dc.eager_cases(h, {})
            self.assertTrue(self.CT.topk_out.is_judged(h.correct))
            dc._compare_call(None)
            judge = h.correct
            dc._arm(h)
            self.assertIs(h.correct, judge)               # idempotent
            h.correct = lambda o, r, t: judge(o, r, t)   # RefBook's temporary swap: still judged, not re-wrapped
            dc._arm(h)
            self.assertIs(h.correct.__closure__[0].cell_contents, judge)

    def test_not_own_delegates_and_arms_nothing(self):
        dc = self._dc(own=False)
        h = self._h()
        before = h.correct
        with mock.patch.object(self.CS.DecoderCases, "_compare_call", lambda self, a: (1, 2, 3, 4)), \
                mock.patch.object(self.CS.DecoderCases, "random_shapes", lambda self, h, m: ["x"]):
            self.assertEqual(dc._compare_call(None), (1, 2, 3, 4))
            self.assertEqual(dc.random_shapes(h, {}), ["x"])
        self.assertIs(h.correct, before)
        step = {"out": (torch.ones(1), torch.ones(1))}
        dc._dev = lambda x: x
        self.assertEqual(len(dc.ref_out(step)), 2)

    def test_ref_out_appends_the_captured_positions(self):
        dc = self._dc()
        dc._dev = lambda x: x
        step = {"out": (torch.ones(1), torch.ones(1)), "extra": {"topk_out": {"kind": "own", "positions": P([[0]])}}}
        self.assertEqual(len(dc.ref_out(step)), 3)
        with self.assertRaises(RuntimeError):
            dc.ref_out({"out": (torch.ones(1), torch.ones(1)), "extra": {}})

    def test_build_refuses_a_reference_meta_disagreement(self):
        CT = self.CT
        own = {"steps": [{"extra": {"topk_out": {"kind": "own"}}}]}
        none = {"steps": [{"extra": {}}]}
        CT.check_declaration(own, {})                                          # before generate: not checked
        CT.check_declaration(own, {"compare": {"topk_out": {"form": "sequence_positions"}}})
        CT.check_declaration(none, {"compare": {"form": "decoder_residual"}})
        with self.assertRaisesRegex(RuntimeError, "absent"):
            CT.check_declaration(own, {"compare": {"form": "decoder_residual"}})
        with self.assertRaisesRegex(RuntimeError, "does not return"):
            CT.check_declaration(none, {"compare": {"topk_out": {"form": "x"}}})

    def test_setup_copy_matches_the_base_attribute_set(self):
        CT, CS = self.CT, self.CS
        env = types.SimpleNamespace(layer=object())
        mod = types.ModuleType("_t_topk_target")
        mod.Layer = object
        meta = {"compare": {"form": "decoder_residual"}, "regime": {"engine": {}}}
        got = {}
        for name, cls in (("base", CS.DecoderCases), ("topk", CT.TopkDecoderCases)):
            dc = cls(".", target=f"{mod.__name__}:Layer", prefix="model.layers.6", contexts=[1024], widths=[1])
            with mock.patch.dict(sys.modules, {mod.__name__: mod}), \
                    mock.patch.object(CS.LayerEnv, "build", classmethod(lambda c, *a, **k: env)), \
                    mock.patch.object(CT.TopkLayerEnv, "build", classmethod(lambda c, *a, **k: env)), \
                    mock.patch.object(CS, "install_sgl_topk_hooks", lambda: ["op"]):
                dc.setup("h", meta, 0, 1)
            got[name] = {k: v for k, v in vars(dc).items() if k != "_h"}
        self.assertEqual(set(got["base"]), set(got["topk"]))
        for k in ("compare", "tap", "topk_ops"):
            self.assertEqual(got["base"][k], got["topk"][k], k)
        self.assertIs(got["topk"]["env"], env)


if __name__ == "__main__":
    unittest.main()
