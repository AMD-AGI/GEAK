"""Validate non-vendored product-scoped GPU arch JSONs under geakx/config/arch/."""
import json
import math
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ARCH_DIR = REPO_ROOT / "geakx" / "config" / "arch"


class ArchConfigSchemaTest(unittest.TestCase):
    def test_no_bare_gfx1201_config(self):
        self.assertFalse(
            (ARCH_DIR / "gfx1201.json").exists(),
            "RDNA4 configs must be product-scoped (e.g. R9700.json, R9600D.json), not bare gfx1201.json",
        )

    def test_product_scoped_rdna4_configs_valid(self):
        expected = {
            "R9700.json": (64, 32, 191.0),
            "R9600D.json": (48, 24, 99.0),
        }
        for filename, (cus, wgps, bf16) in expected.items():
            path = ARCH_DIR / filename
            self.assertTrue(path.is_file(), f"missing {path}")
            data = json.loads(path.read_text(encoding="utf-8"))

            self.assertEqual(data["arch"], "gfx1201")
            self.assertEqual(data["cu_count"], cus)
            self.assertEqual(data["wgp_count"], wgps)
            self.assertEqual(data["cu_count"], 2 * data["wgp_count"])
            self.assertIsInstance(data.get("name"), str)
            self.assertTrue(data["name"].strip())
            self.assertIsInstance(data.get("source"), str)
            self.assertTrue(data["source"].strip())

            for scalar_key in ("mem_bw_gbps", "memory_gb"):
                val = data[scalar_key]
                self.assertTrue(isinstance(val, (int, float)) and math.isfinite(val) and val > 0)

            tflops = data["max_achievable_tflops"]
            self.assertEqual(tflops["matrix_bf16"], bf16)
            self.assertEqual(tflops["matrix_fp16"], bf16)
            for key, val in tflops.items():
                self.assertTrue(
                    isinstance(val, (int, float)) and math.isfinite(val) and val > 0,
                    f"{filename} invalid ceiling {key}={val!r}",
                )
            self.assertNotIn("matrix_fp4", tflops)
            self.assertNotIn("matrix_fp6", tflops)


if __name__ == "__main__":
    unittest.main()
