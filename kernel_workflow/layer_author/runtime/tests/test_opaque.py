"""MKCTX1 item 4 (T16): a layer of a torch.compile'd model (vLLM ``@support_torch_compile``) runs its python
forward only while Dynamo traces; the traced graph is then called for every later step WITHOUT guards
(vLLM's TorchCompileWithNoGuardsWrapper), so an admission written in the forward is baked in at trace time.
``mk_runtime.opaque`` puts the layer call into an opaque torch.library custom op: Dynamo records a call node, and
the op's python -- the adapter's eager forward, claims first -- runs at EVERY call with that call's context.
These tests model vLLM exactly that way: trace once (fullgraph), then call the captured GraphModule directly."""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ImportError:  # pragma: no cover -- the runtime tests run where torch is installed
    torch = None

from mk_runtime import claims as C  # noqa: E402

MAXC = 8192
CTX = {"ctx": 0}


@unittest.skipIf(torch is None, "torch not installed")
class Opaque(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("USER", "mk")        # torch.compile caches by getpass.getuser(): a uid without a passwd entry
        from mk_runtime import opaque as O
        self.O = O
        self.assertTrue(O.ensure())

    def _layer(self):
        O = self.O

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []
                self._mk_op_key = O.register(self, f"test.layers.{id(self)}")

            def _mk_eager_forward(self, h, r, positions):
                # stands for the adapter's eager forward: claims.admit first (here: the context only)
                cv = {"ctx": CTX["ctx"], "ctx_bound": MAXC, "problem": None, "source": "test"}
                ok = C.context_problem({"max_context": MAXC}, cv, under_capture=False) is None
                self.calls.append((CTX["ctx"], ok))
                if ok:
                    return h * 2.0, r + h            # "kernel"
                return h + 1.0, r + h                # "native"

            def forward(self, h, r, positions):
                if O.tracing():
                    return O.call(self, h, r, positions)
                return self._mk_eager_forward(h, r, positions)
        return Layer()

    def _graph(self, mod, *args):
        graphs = []

        def backend(gm, example_inputs):
            graphs.append(gm)
            return gm.forward
        torch._dynamo.reset()
        torch.compile(mod, fullgraph=True, backend=backend)(*args)
        return graphs[0]

    def test_admission_runs_at_every_call(self):
        layer = self._layer()
        h, r, pos = torch.full((4,), 3.0), torch.zeros(4), torch.arange(4)
        CTX["ctx"] = 100
        gm = self._graph(layer, h, r, pos)
        self.assertIn("mk.layer_call", gm.code)
        got = []
        for ctx in (100, MAXC, MAXC + 1, 50, 9000):
            CTX["ctx"] = ctx
            out = gm(h, r, pos)
            got.append((ctx, bool(torch.equal(out[0], h * 2.0))))
        self.assertEqual(got, [(100, True), (MAXC, True), (MAXC + 1, False), (50, True), (9000, False)])
        self.assertEqual([c for c, _ in layer.calls[-5:]], [100, MAXC, MAXC + 1, 50, 9000])

    def test_inputs_never_mutated(self):
        """The native layer may update its inputs in place (fused add + RMSNorm): the op hands it clones."""
        O = self.O

        class Inplace(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._mk_op_key = O.register(self, f"test.layers.{id(self)}")

            def _mk_eager_forward(self, h, r, positions):
                r.add_(h)
                h.mul_(0.0)
                return h, r

            def forward(self, h, r, positions):
                return O.call(self, h, r, positions) if O.tracing() else self._mk_eager_forward(h, r, positions)
        h, r = torch.full((4,), 3.0), torch.ones(4)
        gm = self._graph(Inplace(), h, r, torch.arange(4))
        out = gm(h, r, torch.arange(4))
        self.assertTrue(torch.equal(h, torch.full((4,), 3.0)) and torch.equal(r, torch.ones(4)))
        self.assertTrue(torch.equal(out[0], torch.zeros(4)) and torch.equal(out[1], torch.full((4,), 4.0)))

    def test_splitting_check(self):
        O = self.O
        self.assertTrue(O.splitting_ok(["vllm::unified_attention_with_output", O.OP]))
        self.assertFalse(O.splitting_ok(["vllm::unified_attention_with_output"]))
        self.assertFalse(O.splitting_ok(None))

        class Endless:                      # a stand-in object (the gate's drive stubs the framework): never iterate it
            def __getitem__(self, i):
                return self

            def __iter__(self):
                while True:
                    yield self
        self.assertFalse(O.splitting_ok(Endless()))

    def test_unknown_layer_key_raises(self):
        with self.assertRaises(KeyError):
            self.O.layer_of("no.such.layer")


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(torch is None, "torch not installed")
class OpaqueReview(unittest.TestCase):
    """REVIEW_ctx1 MAJOR-3 / MAJOR-4."""

    def test_graph_mode(self):
        from mk_runtime import opaque as O

        class Mode:
            def __init__(self, n):
                self.name = n

        class CC:
            def __init__(self, n):
                self.cudagraph_mode = Mode(n) if n else None
        for n in ("NONE", "PIECEWISE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
            self.assertTrue(O.graph_mode_ok(CC(n)), n)
        for n in ("FULL", None, "SOMETHING_NEW"):
            self.assertFalse(O.graph_mode_ok(CC(n)), n)    # FULL graphs replay mixed batches: native

    def test_two_copies_share_one_registry_by_key(self):
        import importlib.util
        os.environ.setdefault("USER", "mk")
        here = Path(__file__).resolve().parents[1] / "mk_runtime" / "opaque.py"
        mods = []
        for name in ("_t_opq_a", "_t_opq_b"):
            spec = importlib.util.spec_from_file_location(name, here)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            self.assertTrue(m.ensure())
            mods.append(m)
        a, b = mods
        seen = []

        class L:
            def __init__(self, tag):
                self.tag = tag

            def _mk_eager_forward(self, h, r, positions):
                seen.append(self.tag)
                return h, r
        la, lb = L("A0"), L("B0")
        self.assertEqual(a.register(la, "model.layers.7"), "model.layers.7")
        self.assertEqual(b.register(lb, "model.layers.8"), "model.layers.8")
        self.assertIsNone(b.register(L("dup"), "model.layers.7"))         # another layer under a taken key: refused
        la._mk_op_key, lb._mk_op_key = "model.layers.7", "model.layers.8"
        x = torch.ones(2)
        a.call(la, x, x, torch.arange(2))
        b.call(lb, x, x, torch.arange(2))
        a.call(lb, x, x, torch.arange(2))
        self.assertEqual(seen, ["A0", "B0", "B0"])
