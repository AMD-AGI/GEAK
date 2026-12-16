"""Negative controls on an SGLang DSA decoder layer (w300_eval GLM-5.3): the verify_freeze control template handles a
(hidden, top-k) output, skip_all_reduce also turns off the fused all-reduce + RMSNorm entry points (DSA layers only), and
an MLA latent cache whose V aliases K gets a KV read-scale control in place of the value-scale one."""
import contextlib
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

try:
    import torch
except ImportError:
    torch = None


def _template_helpers():
    import verify_freeze as VF
    src = VF.CONTROL_TEMPLATE_SGLANG
    block = src[src.index("def _main(out):"):src.index("def _kv_rows(layer, fb):")]
    ns = {}
    exec(block, ns)       # noqa: S102 -- the template's own helper functions
    return ns


@unittest.skipIf(torch is None, "needs torch")
class ControlTemplateTupleTest(unittest.TestCase):
    def test_scale_reaches_the_owed_value_inside_a_tuple(self):
        h = _template_helpers()
        c = types.SimpleNamespace(value=torch.ones(2))
        owed = types.SimpleNamespace(contribution=c)
        fb = types.SimpleNamespace(residual_stream=types.SimpleNamespace(residual=torch.zeros(2)))
        topk = torch.tensor([[0, 1]], dtype=torch.int32)
        out = (owed, topk)
        b, r = h["_get_out"](out, fb)
        self.assertIs(b, c.value)
        new = h["_set_out"](out, fb, b * 2, r + 1)
        self.assertIsInstance(new, tuple)
        self.assertIs(new[0], owed)
        self.assertIs(new[1], topk)
        self.assertEqual(c.value.tolist(), [2.0, 2.0])
        self.assertEqual(fb.residual_stream.residual.tolist(), [1.0, 1.0])

    def test_plain_outputs_unchanged(self):
        h = _template_helpers()
        fb = types.SimpleNamespace(residual_stream=None)
        x = torch.ones(3)
        self.assertIs(h["_set_out"](x, fb, x, None), x)
        c = types.SimpleNamespace(value=x)
        owed = types.SimpleNamespace(contribution=c)
        self.assertIs(h["_set_out"](owed, fb, x * 3, None), owed)
        pair = (torch.ones(2), torch.ones(2))      # two float tensors: not a (hidden, top-k) output
        self.assertIs(h["_main"](pair)[0], pair)


class SkipAllReduceBodyTest(unittest.TestCase):
    def test_fused_entry_points_return_none_and_are_restored(self):
        import fw_sglang as FS
        body = FS.EXTRA_CONTROL_BODIES["skip_all_reduce_fused"]
        fn_src = "import contextlib\n@contextlib.contextmanager\ndef _bug(layer):\n" + body
        g = types.SimpleNamespace(fused_allreduce_rmsnorm=lambda *a: "fused", unique_name="tp")
        ps = types.SimpleNamespace(get_tp_group=lambda: g)
        mods = {"sglang": types.ModuleType("sglang"), "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.distributed": types.ModuleType("sglang.srt.distributed")}
        mods["sglang.srt.distributed"].parallel_state = ps
        from unittest import mock
        with mock.patch.dict(sys.modules, mods):
            ns = {}
            exec(fn_src, ns)   # noqa: S102
            with ns["_bug"](None):
                self.assertIsNone(g.fused_allreduce_rmsnorm(1, 2, 3, 4))
                self.assertEqual(g.all_reduce(5), 5)
            self.assertEqual(g.fused_allreduce_rmsnorm(1), "fused")
            self.assertFalse(hasattr(g, "all_reduce"))


class PlanControlsAliasTest(unittest.TestCase):
    def test_aliased_value_gets_the_read_scale_control(self):
        import freeze_layer as FL
        loaded = {"params": {"input_layernorm.weight": [[8], "bfloat16"]},
                  "buffers": [], "attrs": {"self_attn.attn_mqa.v_scale": 1.0}}
        sfx = (".v_scale",)
        with_v = FL.plan_controls(loaded, "fp8_e4m3", 8, True, v_scale_suffixes=sfx)
        self.assertIn("wrong_v_scale", with_v)
        self.assertNotIn("wrong_kv_dequant_scale", with_v)
        aliased = FL.plan_controls(loaded, "fp8_e4m3", 8, True, v_scale_suffixes=sfx, value_aliases_key=True)
        self.assertNotIn("wrong_v_scale", aliased)
        c = aliased["wrong_kv_dequant_scale"]
        self.assertEqual((c["kind"], c["path"], c["factor"]), ("kv_read_scale", "self_attn.attn_mqa", 1.5))
        self.assertEqual(c["checks"], aliased["skip_all_reduce"]["checks"])
        # no fp8 KV: neither control
        self.assertEqual(set(FL.plan_controls(loaded, "auto", 8, True, v_scale_suffixes=sfx,
                                              value_aliases_key=True)) & {"wrong_v_scale", "wrong_kv_dequant_scale"}, set())

    def test_read_scale_body_renders_and_is_sglang_only(self):
        import freeze_layer as FL
        import fw_sglang as FS
        self.assertIn("kv_read_scale", FS.EXTRA_CONTROL_BODIES)
        self.assertNotIn("kv_read_scale", FS.CONTROL_BODIES)
        src = FL.render_control("m.mod:Layer", "wrong_kv_dequant_scale", "kv_read_scale", "bug", path="self_attn.attn_mqa",
                                factor=1.5, bodies=dict(FS.CONTROL_BODIES, **FS.EXTRA_CONTROL_BODIES))
        compile(src, "<control>", "exec")
        self.assertIn("'self_attn.attn_mqa'", src)
        self.assertIn("* 1.5", src)


@unittest.skipIf(torch is None, "needs torch")
class KvReadScaleBodyTest(unittest.TestCase):
    """The body scales only this layer's buffer as read, and restores the pool's method."""

    def test_scales_this_layer_only_and_restores(self):
        import freeze_layer as FL
        import fw_sglang as FS
        src = FL.render_control("m.mod:Layer", "c", "kv_read_scale", "bug", path="attn", factor=2.0,
                                bodies=dict(FS.CONTROL_BODIES, **FS.EXTRA_CONTROL_BODIES))
        start = src.index("def _get(")
        ns = {"contextlib": contextlib, "torch": torch}
        exec(src[start:src.index("class Mk")], ns)

        class Pool:
            def __init__(self):
                self.bufs = {3: torch.ones(4, dtype=torch.float16), 5: torch.ones(4, dtype=torch.float16)}

            def get_key_buffer(self, layer_id):
                return self.bufs[layer_id]
        pool = Pool()
        fc = types.ModuleType("sglang.srt.model_executor.forward_context")
        fc.get_token_to_kv_pool = lambda: pool
        layer = types.SimpleNamespace(attn=types.SimpleNamespace(layer_id=3))
        mods = {"sglang": types.ModuleType("sglang"), "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.model_executor": types.ModuleType("sglang.srt.model_executor"),
                "sglang.srt.model_executor.forward_context": fc}
        mods["sglang.srt.model_executor"].forward_context = fc
        from unittest import mock
        with mock.patch.dict(sys.modules, mods):
            with ns["_bug"](layer):
                self.assertEqual(pool.get_key_buffer(3).tolist(), [2.0] * 4)
                self.assertEqual(pool.get_key_buffer(5).tolist(), [1.0] * 4)
        self.assertNotIn("get_key_buffer", vars(pool))
        self.assertEqual(pool.get_key_buffer(3).tolist(), [1.0] * 4)


class FusedAllReduceKindTest(unittest.TestCase):
    def test_only_dsa_layers(self):
        import freeze_layer as FL
        dsa = {"steps": [{"extra": {"attn_backend": "DeepseekSparseAttnBackend"}}]}
        other = {"steps": [{"extra": {"attn_backend": "TritonAttnBackend"}}]}
        self.assertTrue(FL.fused_ar_layer(dsa))
        self.assertFalse(FL.fused_ar_layer(other))
        self.assertFalse(FL.fused_ar_layer({}))


if __name__ == "__main__":
    unittest.main()
