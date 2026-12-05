"""Post-TTGIR backend options are replayed when kernel.ir is re-lowered."""
import types
import unittest

import capture_provider as C
import geak_ir_preprocess as P


class RelowerExtraTest(unittest.TestCase):
    def test_tables_match(self):
        self.assertEqual(C._TTGIR_RELOWER_EXTRA, P._TTGIR_RELOWER_EXTRA)

    def test_schedule_hint_and_flags_replayed(self):
        md = types.SimpleNamespace(
            num_warps=16, num_stages=2, waves_per_eu=0, matrix_instr_nonkdim=0,
            kpack=1, schedule_hint="memory-bound-attention", enable_fp_fusion=False,
            allow_flush_denorm=False, num_ctas=1, launch_cooperative_grid=False)
        options = P._relower_options(md)
        self.assertEqual(options["schedule_hint"], "memory-bound-attention")
        self.assertIs(options["enable_fp_fusion"], False)
        self.assertEqual(options["num_warps"], 16)
        from_cache = C.relower_extra_options({"schedule_hint": "none", "num_ctas": True})
        self.assertEqual(from_cache, {"schedule_hint": "none"})


if __name__ == "__main__":
    unittest.main()
