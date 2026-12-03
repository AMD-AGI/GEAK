"""G1 (w300_eval GLM-5.3): the SGLang harness binds KV locations through RunnerIds (newer SGLang) or, on a build
without it, ModelRunner.kv_index_translator; ForwardBatch(extend_is_final_cpu=...) only where the field exists."""
import dataclasses
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

import framework_reads as FR  # noqa: E402
import fw_sglang as FS  # noqa: E402


class _Owner:
    def __init__(self, tag):
        self.tag, self.calls = tag, []

    def bind_runner_slots(self, fb):
        self.calls.append(("slots", fb))


class KvIndexOwnerTest(unittest.TestCase):
    def test_prefers_runner_ids(self):
        class R:
            runner_ids, kv_index_translator = _Owner("new"), _Owner("old")
        self.assertEqual(FS.kv_index_owner(R()).tag, "new")

    def test_falls_back_to_the_translator(self):
        class R:
            kv_index_translator = _Owner("old")
        self.assertEqual(FS.kv_index_owner(R()).tag, "old")

    def test_neither_is_an_error_naming_both(self):
        with self.assertRaisesRegex(RuntimeError, "runner_ids.*kv_index_translator"):
            FS.kv_index_owner(object())


class FbFieldProbeTest(unittest.TestCase):
    def test_dataclass_field_probe(self):
        try:
            import prefix_live_sglang as PL
        except ModuleNotFoundError as exc:  # numpy/torch-free L0
            self.skipTest(str(exc))

        @dataclasses.dataclass
        class Old:
            contains_last_prefill_chunk: bool = False

        @dataclasses.dataclass
        class New(Old):
            extend_is_final_cpu: list = None
        self.assertFalse(PL._fb_has_field(Old, "extend_is_final_cpu"))
        self.assertTrue(PL._fb_has_field(New, "extend_is_final_cpu"))


class DeclaredAlternativesTest(unittest.TestCase):
    """Every shim above is declared as alternatives / an optional probe (framework_reads conventions)."""

    def test_declared(self):
        reads, _ = FR.declared("sglang")
        flat = [e for es in reads.values() for e in es]
        self.assertIn(("RunnerIds.own_plan", "sglang.srt.mem_cache.kv_index_translator:KVIndexTranslator.own_plan"), flat)
        self.assertIn(("IterationIds.bind", "sglang.srt.mem_cache.kv_loc_plan:KVLocPlan.bind"), flat)
        self.assertIn(("RunnerIds.bind_runner_slots",
                       "sglang.srt.mem_cache.kv_index_translator:KVIndexTranslator.bind_runner_slots"), flat)
        self.assertIn(("ForwardBatch.extend_is_final_cpu", None), flat)


if __name__ == "__main__":
    unittest.main()
