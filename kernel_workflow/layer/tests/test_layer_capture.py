"""layer_capture: boundary recording on a toy layer, budgets, decode filter, deferred class install (CPU)."""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if HAVE_TORCH:
    import layer_capture as LC

    class Block(nn.Module):
        def __init__(self, idx=3):
            super().__init__()
            self.layer_idx = idx
            self.norm = nn.LayerNorm(8)
            self.proj = nn.Linear(8, 8)
            self.act = nn.GELU()

        def forward(self, x, residual=None):
            h = x if residual is None else x + residual
            return self.act(self.proj(self.norm(h))), h


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class RecorderTest(unittest.TestCase):
    def test_records_layer_io_and_every_boundary(self):
        blk = Block()
        rec = LC.BoundaryRecorder(blk, max_steps=2).install()
        xs = [torch.randn(2, 8) for _ in range(3)]
        outs = [blk(x, residual=x) for x in xs]
        rec.remove()
        self.assertEqual(len(rec.steps), 2)
        s0 = rec.steps[0]
        self.assertTrue(torch.equal(s0["args"][0], xs[0]))
        self.assertTrue(torch.equal(s0["kwargs"]["residual"], xs[0]))
        self.assertTrue(torch.equal(s0["out"][0], outs[0][0]))
        self.assertEqual(rec.names, ["norm", "proj", "act"])
        self.assertTrue(torch.equal(s0["boundaries"]["proj"][0]["args"][0], s0["boundaries"]["norm"][0]["out"]))
        self.assertTrue(torch.equal(s0["boundaries"]["act"][0]["out"], outs[0][0]))
        self.assertEqual(rec.index, 3)

    def test_boundary_inputs_are_taken_before_an_in_place_call(self):
        # vLLM's fused add + RMSNorm rewrites its inputs; MiMo boundaries recorded the rewritten ones.
        class AddNorm(nn.Module):
            def forward(self, x, residual):
                residual.add_(x)
                x.copy_(residual * 2)
                return x, residual

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = AddNorm()

            def forward(self, x, residual):
                return self.norm(x, residual)

        layer = Layer()
        rec = LC.BoundaryRecorder(layer).install()
        x, r = torch.ones(1, 4), torch.full((1, 4), 3.0)
        layer(x.clone(), r.clone())
        rec.remove()
        b = rec.steps[0]["boundaries"]["norm"][0]
        self.assertTrue(torch.equal(b["args"][0], x))
        self.assertTrue(torch.equal(b["args"][1], r))
        self.assertTrue(torch.equal(b["out"][1], x + r))

    def test_records_the_ir_op_priorities_of_the_process(self):
        import types
        from unittest import mock
        op = types.ModuleType("vllm.ir.op")
        op.IrOp = types.SimpleNamespace(registry={
            "rms_norm": types.SimpleNamespace(get_priority=lambda: ["vllm_c", "native"])})
        op._ENABLE_TORCH_WRAP = False
        ir = types.ModuleType("vllm.ir")
        ir.op = op
        fake = types.ModuleType("vllm")
        fake.ir = ir
        with mock.patch.dict(sys.modules, {"vllm": fake, "vllm.ir": ir, "vllm.ir.op": op}):
            rec = LC.BoundaryRecorder(Block())
        self.assertEqual(rec.payload()["framework"],
                         {"ir_op_priority": {"rms_norm": ["vllm_c", "native"]}, "ir_torch_wrap": False})

    def test_named_boundaries_and_unknown_name(self):
        blk = Block()
        rec = LC.BoundaryRecorder(blk, boundaries=["proj"]).install()
        blk(torch.randn(1, 8))
        self.assertEqual(list(rec.steps[0]["boundaries"]), ["proj"])
        with self.assertRaises(KeyError):
            LC.BoundaryRecorder(blk, boundaries=["attn"])

    def test_decode_filter_skips_prefill(self):
        blk = Block()
        rec = LC.BoundaryRecorder(blk, max_steps=4, select=LC.select_max_tokens(2)).install()
        blk(torch.randn(16, 8))
        blk(torch.randn(1, 8))
        self.assertEqual(len(rec.steps), 1)
        self.assertEqual(rec.steps[0]["args"][0].shape[0], 1)

    def test_case_limit_replaces_big_tensors_with_descriptors(self):
        blk = Block()
        rec = LC.BoundaryRecorder(blk, case_byte_limit=100).install()
        blk(torch.randn(64, 8))
        self.assertIn("_skipped", rec.steps[0]["args"][0])
        self.assertEqual(rec.steps[0]["args"][0]["_skipped"]["shape"], [64, 8])
        self.assertTrue(rec.skipped)

    def test_save_and_summarize(self):
        blk = Block()
        rec = LC.BoundaryRecorder(blk, max_steps=1).install()
        blk(torch.randn(2, 8))
        with tempfile.TemporaryDirectory() as d:
            path = rec.save(d, rank=1)
            self.assertTrue(path.endswith("reference_io/rank1.pt"))
            s = LC.summarize(torch.load(path, weights_only=False))
            self.assertEqual(s["n_steps"], 1)
            self.assertEqual(s["first_step"]["boundaries"]["proj"], ["(2, 8):float32"])

    def test_weight_index_records_the_live_stride(self):
        """The json index entry is [shape, dtype, stride], stride of the tensor the layer holds:
        a transposed (non-contiguous) view keeps its own strides, a contiguous tensor its row-major ones."""
        import json

        class W(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("dense", torch.zeros(6, 4, dtype=torch.bfloat16))
                base = torch.zeros(4, 6, dtype=torch.float32)
                self.register_buffer("transposed", base.t())          # [6, 4] view, stride (1, 6)

        with tempfile.TemporaryDirectory() as d:
            LC.dump_layer_weights(W(), d, rank=0)
            idx = json.load(open(os.path.join(d, "layer_weights", "rank0.json")))
            self.assertEqual(idx["buffers"]["dense"], [[6, 4], "bfloat16", [4, 1]])
            self.assertEqual(idx["buffers"]["transposed"], [[6, 4], "float32", [1, 6]])
            # old readers take the first two entries only
            shape, dtype = idx["buffers"]["transposed"][:2]
            self.assertEqual((shape, dtype), ([6, 4], "float32"))

    def test_weight_index_records_aliases_and_the_shuffle_flag(self):
        """OT-A1 R4: a tensor held under two module names is indexed once (parents first) and its other name is
        recorded under ``aliases``; a tensor carrying ``is_shuffled`` (aiter shuffle_weight) is listed under
        ``tensor_attrs``; the KINDS sections and the payload are unchanged (restore round-trips)."""
        import json

        class Child(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(4, 8), requires_grad=False)
                self.weight_scale_inv = nn.Parameter(torch.ones(1, 1), requires_grad=False)

        class Parent(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = Child()
                self.proj.weight.is_shuffled = True
                self._moved_scale = self.proj.weight_scale_inv      # registers the same Parameter on the parent

        with tempfile.TemporaryDirectory() as d:
            layer = Parent()
            LC.dump_layer_weights(layer, d, rank=0)
            idx = json.load(open(os.path.join(d, "layer_weights", "rank0.json")))
            self.assertIn("_moved_scale", idx["params"])
            self.assertNotIn("proj.weight_scale_inv", idx["params"])
            self.assertEqual(idx["aliases"], {"proj.weight_scale_inv": "_moved_scale"})
            self.assertEqual(idx["tensor_attrs"], {"is_shuffled": {"proj.weight": True}})
            res = LC.restore_layer_weights(Parent(), os.path.join(d, "layer_weights", "rank0.pt"))
            self.assertEqual((res["missing"], res["unexpected"]), ([], []))
        # the optional arguments are off by default (restore's own walk)
        out = LC.layer_tensors(Parent())
        self.assertEqual(sorted(out["params"]), ["_moved_scale", "proj.weight"])
        # nothing to record: the index keeps its old keys (no empty aliases / tensor_attrs)
        with tempfile.TemporaryDirectory() as d:
            LC.dump_layer_weights(Child(), d, rank=0)
            idx = json.load(open(os.path.join(d, "layer_weights", "rank0.json")))
            self.assertNotIn("aliases", idx)
            self.assertNotIn("tensor_attrs", idx)

    def test_layer_index_from_prefix(self):
        m = nn.Module()
        m.prefix = "model.layers.17.self_attn"
        self.assertEqual(LC.layer_index(m), 17)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class InstallTest(unittest.TestCase):
    def test_deferred_install_records_only_selected_layers(self):
        with tempfile.TemporaryDirectory() as d:
            pkg = os.path.join(d, "fakefw")
            os.makedirs(pkg)
            open(os.path.join(pkg, "__init__.py"), "w").close()
            with open(os.path.join(pkg, "model.py"), "w") as fh:
                fh.write(textwrap.dedent("""
                    import torch
                    from torch import nn

                    class Layer(nn.Module):
                        def __init__(self, i):
                            super().__init__()
                            self.layer_idx = i
                            self.proj = nn.Linear(4, 4)

                        def forward(self, x):
                            return self.proj(x)
                    """))
            out = os.path.join(d, "task")
            script = textwrap.dedent(f"""
                import os, sys
                sys.path[:0] = [{_SCRIPTS!r}, {d!r}]
                import layer_capture
                layer_capture.install_from_env()
                assert "fakefw.model" not in sys.modules, "install must not import the framework"
                import torch
                from fakefw.model import Layer
                layers = [Layer(i) for i in range(3)]
                for _ in range(4):
                    x = torch.randn(1, 4)
                    for l in layers:
                        x = l(x)
                """)
            env = dict(os.environ, MK_CAPTURE_TARGET="fakefw.model:Layer", MK_CAPTURE_OUT=out,
                       MK_CAPTURE_LAYERS="1", MK_CAPTURE_STEPS="2", RANK="0")
            p = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            payload = torch.load(os.path.join(out, "reference_io", "rank0.pt"), weights_only=False)
            self.assertEqual(payload["layer_index"], 1)
            self.assertEqual(len(payload["steps"]), 2)
            self.assertEqual(payload["boundaries"], ["proj"])


if __name__ == "__main__":
    unittest.main()
