"""ref_stage_lib.TemplateParams (fit-params binding, stdlib) and act_quant_fp8's additive ``fp8_max`` (torch)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import ref_stage_lib as L  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

DOC = {"stages": [
    {"id": "attn", "template": {"op": "decode_attention", "op_params": {"tile": 32, "segments": 16}}},
    {"id": "o_proj", "template": {"op": "linear", "op_params": {"act_max": 240.0}},
     "allreduce": {"op": "sum", "round": "trunc"}},
    {"id": "plain"},
]}


class TemplateParamsTest(unittest.TestCase):
    def setUp(self):
        L.reset_template_reads()

    def test_reads_values_and_records(self):
        op = L.TemplateParams(DOC)
        self.assertEqual((op("attn", "tile"), op("attn", "segments")), (32, 16))
        self.assertEqual(op.allreduce_round("o_proj"), "trunc")
        want = {("attn", "tile"), ("attn", "segments"), ("o_proj", "@allreduce.round")}
        self.assertEqual(op.reads, want)
        self.assertEqual(L.template_reads(), want)
        self.assertEqual(op.stages(), ["attn", "o_proj"])

    def test_missing_key_raises_unless_default(self):
        op = L.TemplateParams(DOC)
        with self.assertRaises(KeyError):
            op("attn", "p_fmt")
        with self.assertRaises(KeyError):
            op("plain", "tile")
        with self.assertRaises(KeyError):
            op.allreduce_round("attn")
        self.assertEqual(op("attn", "p_fmt", "bf16"), "bf16")
        self.assertEqual(op.allreduce_round("attn", "rne"), "rne")
        self.assertIn(("attn", "p_fmt"), L.template_reads())      # a read with a default is still a read

    def test_a_copy_not_a_view(self):
        doc = {"stages": [dict(DOC["stages"][0], template={"op": "x", "op_params": {"tile": 32}})]}
        op = L.TemplateParams(doc)
        doc["stages"][0]["template"]["op_params"]["tile"] = 64
        self.assertEqual(op("attn", "tile"), 32)

    def test_reads_shared_across_instances_until_reset(self):
        L.TemplateParams(DOC)("attn", "tile")
        L.TemplateParams(DOC)("o_proj", "act_max")
        self.assertEqual(L.template_reads(), {("attn", "tile"), ("o_proj", "act_max")})
        L.reset_template_reads()
        self.assertEqual(L.template_reads(), set())

    def test_list_form_and_unsupported(self):
        op = L.TemplateParams(DOC["stages"])
        self.assertEqual(op("attn", "tile"), 32)
        e = L.Unsupported("attn", "tile", 256)
        self.assertEqual((e.sid, e.key, e.value), ("attn", "tile", 256))
        self.assertIn("tile=256", str(e))


@unittest.skipUnless(HAVE_TORCH, "torch")
class ActQuantFp8MaxTest(unittest.TestCase):
    def _x(self):
        g = torch.Generator().manual_seed(3)
        return (torch.randn(4, 256, generator=g) * 3).to(torch.bfloat16)

    def test_default_is_unchanged(self):
        x = self._x()
        for kw in ({}, {"scale_op": "div"}, {"scale_op": "mul_recip", "q_op": "mul_recip"},
                   {"scale_op": "div", "ue8m0": True}):
            with self.subTest(**kw):
                a = L.act_quant_fp8(x, 128, "fp8_e4m3fnuz", **kw)
                b = L.act_quant_fp8(x, 128, "fp8_e4m3fnuz", fp8_max=None, **kw)
                c = L.act_quant_fp8(x, 128, "fp8_e4m3fnuz", fp8_max=240.0, **kw)
                self.assertTrue(torch.equal(a, b))
                self.assertTrue(torch.equal(a, c))

    def test_other_max_changes_the_codes(self):
        x = self._x()
        a = L.act_quant_fp8(x, 128, "fp8_e4m3fnuz", scale_op="div")
        b = L.act_quant_fp8(x, 128, "fp8_e4m3fnuz", scale_op="div", fp8_max=224.0)
        self.assertFalse(torch.equal(a, b))
        # 224: a group's amax maps to 224, which fnuz holds exactly
        xg = x.float().reshape(-1, 128)
        scale = xg.abs().amax(-1, keepdim=True) / torch.full((xg.shape[0], 1), 224.0)
        q = (b.reshape(-1, 128) / scale.double())
        self.assertLessEqual(float(q.abs().max()), 224.0 + 1e-9)


if __name__ == "__main__":
    unittest.main()
