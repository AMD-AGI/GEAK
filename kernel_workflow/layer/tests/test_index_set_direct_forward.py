"""CPU tests: the index-set rule when the writer's per-platform forward is called directly.

A dispatching module (vLLM ``CustomOp``: ``forward`` calls the per-platform method bound at construction) that
writes an unordered index set may be invoked by its parent as ``self.op.forward_hip(...)`` -- a direct call
that bypasses ``nn.Module`` hooks. Before the fix the capture attributed the write to the parent (the
innermost module open at that moment) and canonicalised only after the parent returned, i.e. after the
parent had already consumed the rows in their run-dependent order; the replay hooked the declared writers'
``forward`` only. ``layer_capture.hook_direct_forwards`` gives such direct calls the same pre / post events, on
the capture side (``IndexSetTracker.install``) and the replay side (``cases_vllm.index_set_hooks``).

``MK_DF_SCRIPTS`` selects the scripts dir under test (default: this tree); pointing it at the pre-edit copy
makes the behaviour tests fail.
"""

import importlib.util
import io
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_TREE = os.path.join(os.path.dirname(_HERE), "scripts")
_SCRIPTS = os.path.abspath(os.environ.get("MK_DF_SCRIPTS") or _TREE)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def _load(name):
    key = f"_df_{name}_{abs(hash(_SCRIPTS))}"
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
    class _Op(nn.Module):
        """CustomOp-like: ``forward`` dispatches to the method bound at construction (``forward_native``);
        ``forward_hip`` writes a permuted SET of indices (a new order each call) into the shared buffer."""

        def __init__(self, buf):
            super().__init__()
            self.buf, self.calls = buf, 0
            self._forward_method = self._write

        def forward(self, x):
            return self._forward_method(x)

        def forward_native(self, x):
            return self._write(x)

        def forward_hip(self, x):
            return self._write(x)

        def _write(self, x):
            n, k = x.shape[0], self.buf.shape[1]
            g = torch.Generator().manual_seed(500 + self.calls)
            self.calls += 1
            for r in range(n):
                vals = torch.arange(k, dtype=self.buf.dtype) * 5 + r
                vals[-1] = -1
                self.buf[r] = vals[torch.randperm(k, generator=g)]
            return x

    class _Attn(nn.Module):
        """Holds the buffer; fills it with -1, calls ``self.op.forward_hip`` DIRECTLY (or ``self.op(x)`` with
        ``direct=False``), then consumes the rows in index order (an order-dependent result)."""

        def __init__(self, buf, direct=True):
            super().__init__()
            self.topk = buf
            self.op = _Op(buf)
            self.direct = direct
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, x):
            n = x.shape[0]
            self.topk[:n] = -1
            if self.direct:
                self.op.forward_hip(x)
            else:
                self.op(x)
            rows = self.topk[:n].float()
            wts = torch.arange(1, rows.shape[1] + 1, dtype=torch.float32)
            return x + (rows * wts).sum(-1, keepdim=True) * self.w

    class _Layer(nn.Module):
        def __init__(self, buf, direct=True):
            super().__init__()
            self.attn = _Attn(buf, direct)
            self.mlp = nn.Linear(2, 2)

        def forward(self, x):
            return self.mlp(self.attn(x))


def _canonical(rows):
    big = torch.iinfo(rows.dtype).max
    s = torch.where(rows < 0, big, rows).sort(-1).values
    return torch.where(s == big, -1, s)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class HookDirectForwardsTest(unittest.TestCase):
    def setUp(self):
        self.LC = _load("layer_capture")

    def test_wraps_only_defined_platform_methods_and_removes(self):
        buf = torch.zeros(2, 4, dtype=torch.int32)
        op = _Op(buf)
        seen = []
        h = self.LC.hook_direct_forwards(op, lambda m, a, k: seen.append("pre"),
                                         lambda m, a, k, o: seen.append("post"))
        self.assertEqual(sorted(h.names), ["forward_hip", "forward_native"])
        op.forward_hip(torch.ones(1, 2))
        self.assertEqual(seen, ["pre", "post"])
        seen.clear()
        op(torch.ones(1, 2))        # through the dispatcher bound at construction: not wrapped
        self.assertEqual(seen, [])
        h.remove()
        op.forward_hip(torch.ones(1, 2))
        self.assertEqual(seen, [])
        self.assertNotIn("forward_hip", vars(op))

    def test_plain_module_untouched(self):
        self.assertIsNone(self.LC.hook_direct_forwards(nn.Linear(2, 2), None, None))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class CaptureSideTest(unittest.TestCase):
    def setUp(self):
        self.LC = _load("layer_capture")

    def _record(self, direct):
        buf = torch.full((6, 4), 77, dtype=torch.int32)
        layer = _Layer(buf, direct)
        rec = self.LC.BoundaryRecorder(layer, max_steps=3, index_sets={"topk_indices_buffer": buf}).install()
        x = torch.ones(2, 2)
        outs = [layer(x) for _ in range(3)]
        rec.remove()
        return rec, outs, buf

    def test_direct_call_canonicalised_before_the_consumer(self):
        rec, outs, buf = self._record(direct=True)
        # the consumer read the canonical order every call: identical outputs although the writer permutes
        self.assertTrue(torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2]))
        self.assertTrue(torch.equal(buf[:2], _canonical(buf[:2].clone())))
        self.assertTrue((buf[2:] == 77).all())
        ev = rec.steps[0]["extra"]["index_sets"]["topk_indices_buffer"]
        self.assertIn("attn.op", ev["holders"])
        self.assertTrue(ev["written"] and ev["set_like"])

    def test_normal_dispatch_still_canonicalised_once(self):
        rec, outs, buf = self._record(direct=False)
        self.assertTrue(torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2]))
        ev = rec.steps[0]["extra"]["index_sets"]["topk_indices_buffer"]
        self.assertIn("attn.op", ev["holders"])

    def test_declaration_names_the_direct_writer(self):
        rec, _, _ = self._record(direct=True)
        decl = self.LC.index_set_declaration(rec.steps)
        self.assertIn("attn.op", decl["topk_indices_buffer"]["writers"])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ReplaySideTest(unittest.TestCase):
    def setUp(self):
        self.LC = _load("layer_capture")
        try:
            self.CV = _load("cases_vllm")
        except Exception as exc:  # pragma: no cover - cases_vllm needs its own imports
            self.skipTest(f"cases_vllm not importable here: {exc}")

    def _replay(self, writers, direct=True):
        buf = torch.zeros(6, 4, dtype=torch.int32)
        layer = _Layer(buf, direct)
        log = io.StringIO()
        handles, hooked = self.CV.index_set_hooks(layer, {"topk_indices_buffer": buf},
                                                  {"topk_indices_buffer": {"writers": writers}}, self.LC, log=log)
        x = torch.ones(2, 2)
        outs = [layer(x) for _ in range(3)]
        for h in handles:
            h.remove()
        return outs, buf, hooked, log.getvalue(), layer

    def test_direct_writer_canonicalised_before_the_consumer(self):
        outs, buf, hooked, log, _ = self._replay(["attn", "attn.op"])
        self.assertEqual(hooked["topk_indices_buffer"], ["attn", "attn.op"])
        self.assertTrue(torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2]))
        self.assertTrue(torch.equal(buf[:2], _canonical(buf[:2].clone())))
        self.assertNotIn("did not run", log)

    def test_handles_restore_the_writer(self):
        _, _, _, _, layer = self._replay(["attn.op"])
        self.assertNotIn("forward_hip", vars(layer.attn.op))

    def test_normal_dispatch_unchanged(self):
        outs, _, _, log, _ = self._replay(["attn.op"], direct=False)
        self.assertTrue(torch.equal(outs[0], outs[1]))
        self.assertNotIn("did not run", log)


if __name__ == "__main__":
    unittest.main()
