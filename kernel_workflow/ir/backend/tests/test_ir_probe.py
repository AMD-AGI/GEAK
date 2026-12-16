"""Deterministic tests for the ir_probe parsers (pure text -> metric vector, no GPU)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ir_probe
from tests import fixtures as F


class TestTTGIR(unittest.TestCase):
    def test_parse_ttgir_signals(self):
        m = ir_probe.parse_ttgir(F.TTGIR)
        self.assertEqual(m["num_warps"], 4)
        self.assertEqual(m["num_stages"], 2)
        self.assertEqual(m["convert_layout"], 1)
        self.assertEqual(m["lds_bytes"], 2048)

    def test_probe_text_ttgir_ok(self):
        v = ir_probe.probe_text(F.TTGIR, "triton")
        self.assertTrue(v["ok"])
        self.assertEqual(v["tier"], "ttgir")


class TestLLVMTier(unittest.TestCase):
    def test_parse_llvm_signals(self):
        m = ir_probe.parse_llvm(F.LLVM_IR)
        self.assertEqual(m["max_vector_width"], 4)
        self.assertGreaterEqual(m["vector_ops"], 2)
        self.assertEqual(m["fast_intrinsics"], 1)
        self.assertEqual(m["fdiv_count"], 1)
        self.assertTrue(m["has_loop_md"])
        self.assertTrue(m["addrspace_local"])

    def test_probe_text_llvm_default_tier(self):
        v = ir_probe.probe_text(F.LLVM_IR, "hip")
        self.assertTrue(v["ok"])
        self.assertEqual(v["tier"], "llvm")

    def test_unsupported_tier_graceful(self):
        v = ir_probe.probe_text("garbage", "hip", tier="ttgir")
        self.assertFalse(v["ok"])
        self.assertIn("unsupported", v["notes"])


class TestAmdgcnAndCombine(unittest.TestCase):
    def test_parse_amdgcn(self):
        m = ir_probe.parse_amdgcn(F.AMDGCN)
        self.assertEqual(m["vgpr"], 40)
        self.assertEqual(m["sgpr"], 18)
        self.assertEqual(m["lds_bytes"], 2048)
        self.assertTrue(m["mma_used"])

    def test_combine_llvm_plus_amdgcn(self):
        v = ir_probe.combine_vectors(F.LLVM_IR, F.AMDGCN, lang="hip", high_tier="llvm")
        self.assertTrue(v["ok"])
        self.assertEqual(v["tier"], "llvm+amdgcn")
        # high-tier signal preserved, amdgcn occupancy ground truth present
        self.assertEqual(v["metrics"]["fdiv_count"], 1)
        self.assertEqual(v["metrics"]["vgpr"], 40)

    def test_combine_ttgir_plus_amdgcn_amdgcn_wins_lds(self):
        v = ir_probe.combine_vectors(F.TTGIR, F.AMDGCN, lang="triton", high_tier="ttgir")
        self.assertEqual(v["tier"], "ttgir+amdgcn")
        self.assertEqual(v["metrics"]["lds_bytes"], 2048)  # amdgcn ground truth

    def test_combine_both_missing_graceful(self):
        v = ir_probe.combine_vectors(None, None, lang="hip")
        self.assertFalse(v["ok"])


if __name__ == "__main__":
    unittest.main()
