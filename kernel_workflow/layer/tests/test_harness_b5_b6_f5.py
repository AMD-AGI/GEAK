"""CPU tests of three vendored-harness fixes (fc_test_v3, T4):

B5  layer_capture.layer_index finds the index of a decoder layer that keeps neither ``layer_idx`` nor its
    prefix (Qwen3MoeDecoderLayer) from its attention child's ``layer_name``.
B6  cases_vllm.LayerEnv.build initialises vLLM's WorkspaceManager (as GPUWorker does) before the layer is
    built: modular TRITON MoE asserts "WorkspaceManager not initialized" otherwise.
F5  cases_vllm.fresh_tol derives from meta.tol (what every other case is judged at), not from a stale
    numerics.layer_tol.
"""

import ast
import inspect
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

import cases_vllm as CV  # noqa: E402

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if HAVE_TORCH:
    import layer_capture as LC

    class _Attn(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.layer_name = name

    class _SelfAttn(nn.Module):
        def __init__(self, name):
            super().__init__()
            self.attn = _Attn(name)

    class _NoIndexLayer(nn.Module):
        """Like vLLM's Qwen3MoeDecoderLayer: no index attribute, no stored prefix."""

        def __init__(self, i):
            super().__init__()
            self.self_attn = _SelfAttn(f"model.layers.{i}.self_attn.attn")
            self.mlp = nn.Linear(4, 4)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class LayerIndexFallbackTest(unittest.TestCase):
    def test_index_from_attention_layer_name(self):
        self.assertEqual(LC.layer_index(_NoIndexLayer(7)), 7)

    def test_own_attribute_still_wins(self):
        m = _NoIndexLayer(7)
        m.layer_idx = 2
        self.assertEqual(LC.layer_index(m), 2)

    def test_no_index_anywhere(self):
        self.assertIsNone(LC.layer_index(nn.Sequential(nn.Linear(2, 2))))

    def test_install_records_index_less_layer(self):
        """End to end through install_from_env: the selected index-less layer is recorded."""
        with tempfile.TemporaryDirectory() as d:
            pkg = os.path.join(d, "fakefw")
            os.makedirs(pkg)
            open(os.path.join(pkg, "__init__.py"), "w").close()
            with open(os.path.join(pkg, "model.py"), "w") as fh:
                fh.write(textwrap.dedent("""
                    from torch import nn

                    class Attn(nn.Module):
                        def __init__(self, i):
                            super().__init__()
                            self.layer_name = f"model.layers.{i}.self_attn.attn"

                    class Layer(nn.Module):
                        def __init__(self, i):
                            super().__init__()
                            self.attn = Attn(i)
                            self.proj = nn.Linear(4, 4)

                        def forward(self, x):
                            return self.proj(x)
                    """))
            out = os.path.join(d, "task")
            script = textwrap.dedent(f"""
                import sys
                sys.path[:0] = [{_SCRIPTS!r}, {d!r}]
                import layer_capture
                layer_capture.install_from_env()
                import torch
                from fakefw.model import Layer
                layers = [Layer(i) for i in range(3)]
                for _ in range(4):
                    x = torch.randn(1, 4)
                    for l in layers:
                        x = l(x)
                """)
            env = dict(os.environ, MK_CAPTURE_TARGET="fakefw.model:Layer", MK_CAPTURE_OUT=out,
                       MK_CAPTURE_LAYERS="1", MK_CAPTURE_STEPS="2", MK_CAPTURE_BOUNDARIES="proj", RANK="0")
            p = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True,
                               timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            self.assertIn("RECORDER_ATTACHED layer 1", p.stderr)
            payload = torch.load(os.path.join(out, "reference_io", "rank0.pt"), weights_only=False)
            self.assertEqual(payload["layer_index"], 1)


class WorkspaceInitTest(unittest.TestCase):
    def _fake_vllm(self, initialized):
        calls = []
        ws = types.ModuleType("vllm.v1.worker.workspace")
        ws.init_workspace_manager = lambda device, *a, **k: calls.append(device)
        ws.is_workspace_manager_initialized = lambda: initialized
        worker = types.ModuleType("vllm.v1.worker")
        worker.workspace = ws
        mods = {"vllm": types.ModuleType("vllm"), "vllm.v1": types.ModuleType("vllm.v1"),
                "vllm.v1.worker": worker, "vllm.v1.worker.workspace": ws}
        return mods, calls

    def test_initialises_once(self):
        mods, calls = self._fake_vllm(False)
        with mock.patch.dict(sys.modules, mods):
            self.assertTrue(CV.init_workspace("cuda:0"))
        self.assertEqual(calls, ["cuda:0"])
        mods, calls = self._fake_vllm(True)
        with mock.patch.dict(sys.modules, mods):
            self.assertFalse(CV.init_workspace("cuda:0"))
        self.assertEqual(calls, [])

    def test_build_initialises_workspace_before_the_layer(self):
        """LayerEnv.build initialises the workspace before ``layer_cls(...)`` (GPUWorker order). Since fw_port B phase 2
        the runtime head is ``fw_vllm.runtime`` (called by build, with this module's ``init_workspace`` as its hook),
        whose last step is ``init_workspace(dev)``."""
        src = textwrap.dedent(inspect.getsource(CV.LayerEnv.build))
        calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)]
        lines = {}
        for c in calls:
            if isinstance(c.func, ast.Name) and c.func.id == "layer_cls":
                lines["layer_cls"] = c.lineno
            if isinstance(c.func, ast.Attribute) and c.func.attr == "runtime":
                self.assertIn("init_workspace", [k.arg for k in c.keywords])
                lines["runtime"] = c.lineno
        self.assertIn("runtime", lines, "LayerEnv.build never initialises vLLM's runtime / WorkspaceManager")
        self.assertLess(lines["runtime"], lines["layer_cls"])
        import fw_vllm as FV
        rsrc = textwrap.dedent(inspect.getsource(FV.runtime))
        body = ast.parse(rsrc).body[0].body
        last = body[-2]   # init_workspace(dev), then the return
        self.assertEqual((type(last).__name__, last.value.func.id), ("Expr", "init_workspace"))


class FreshTolTest(unittest.TestCase):
    def test_meta_tol_wins_over_stale_layer_tol(self):
        meta = {"tol": 0.03, "numerics": {"layer_tol": 0.01, "layer_tol_derivation": {"derived": 10.0}}}
        self.assertAlmostEqual(CV.fresh_tol(meta), CV.FRESH_TOL_X * 0.03)

    def test_layer_tol_when_meta_has_no_tol(self):
        meta = {"numerics": {"layer_tol": 0.01}}
        self.assertAlmostEqual(CV.fresh_tol(meta), CV.FRESH_TOL_X * 0.01)

    def test_explicit_fresh_tol_and_derived_cap(self):
        self.assertEqual(CV.fresh_tol({"tol": 0.03, "numerics": {"fresh_tol": 0.05}}), 0.05)
        meta = {"tol": 0.03, "numerics": {"layer_tol": 0.03, "layer_tol_derivation": {"derived": 0.04}}}
        self.assertAlmostEqual(CV.fresh_tol(meta), min(CV.FRESH_TOL_X * 0.03, 0.04))


if __name__ == "__main__":
    unittest.main()
