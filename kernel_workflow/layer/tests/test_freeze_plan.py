"""CPU tests of freeze_plan.py: draft layer kinds from a config, framework identity."""

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import freeze_plan as FP  # noqa: E402

try:
    import vllm  # noqa: F401
    HAVE_VLLM = True
except ImportError:
    HAVE_VLLM = False


def _kinds(cfg):
    return [k["layer_indices"] for k in FP.draft_kinds(cfg)]


class DraftKindsTest(unittest.TestCase):
    def test_mimo_hybrid_lists(self):
        n = 12
        hyb = [0 if i % 6 == 5 or i == 0 else 1 for i in range(n)]
        moe = [0] + [1] * (n - 1)
        kinds = _kinds({"num_hidden_layers": n, "hybrid_layer_pattern": hyb, "moe_layer_freq": moe})
        self.assertEqual(kinds, [[0], [1, 2, 3, 4, 6, 7, 8, 9, 10], [5, 11]])

    def test_lists_with_a_distinct_value_per_layer_are_not_kinds(self):
        cfg = {"num_hidden_layers": 4, "rope_scaling_per_layer": [1, 2, 3, 4]}
        self.assertEqual(_kinds(cfg), [[0, 1, 2, 3]])

    def test_deepseek_first_k_dense(self):
        self.assertEqual(_kinds({"num_hidden_layers": 5, "first_k_dense_replace": 2, "moe_layer_freq": 1}),
                         [[0, 1], [2, 3, 4]])

    def test_qwen_sparse_step_and_mlp_only(self):
        cfg = {"num_hidden_layers": 6, "decoder_sparse_step": 2, "mlp_only_layers": [5]}
        self.assertEqual(_kinds(cfg), [[0, 2, 4], [1, 3], [5]])

    def test_representative_is_not_layer_zero_when_the_kind_has_more(self):
        # Layer 0 is called with residual=None: freezing a kind there tests only the first-layer branch.
        reps = [k["representative_index"] for k in FP.draft_kinds({"num_hidden_layers": 48})]
        self.assertEqual(reps, [1])
        reps = [k["representative_index"] for k in FP.draft_kinds(
            {"num_hidden_layers": 5, "first_k_dense_replace": 2, "moe_layer_freq": 1})]
        self.assertEqual(reps, [1, 2])
        n = 12
        hyb = [0 if i % 6 == 5 or i == 0 else 1 for i in range(n)]
        moe = [0] + [1] * (n - 1)
        reps = [k["representative_index"] for k in FP.draft_kinds(
            {"num_hidden_layers": n, "hybrid_layer_pattern": hyb, "moe_layer_freq": moe})]
        self.assertEqual(reps, [0, 1, 5])   # MiMo: the dense kind is layer 0 alone

    def test_text_sub_config(self):
        cfg = {"text_config": {"num_hidden_layers": 4, "layer_types": ["sliding", "sliding", "full", "sliding"]}}
        self.assertEqual(_kinds(cfg), [[0, 1, 3], [2]])
        self.assertEqual(FP.draft_kinds(cfg)[1]["representative_index"], 2)


class FrameworkInfoTest(unittest.TestCase):
    def test_commit_from_the_installed_version(self):
        info = FP.framework_info("pip", "", "sha256:x")
        self.assertEqual((info["name"], info["image_digest"]), ("pip", "sha256:x"))
        self.assertTrue(info["version"])

    def test_src_commit_reads_a_foreign_owned_checkout(self):
        """git runs with -c safe.directory=* (root in a container over a checkout owned by another uid gave '')."""
        from unittest import mock
        import subprocess
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            ok = "safe.directory=*" in cmd
            return subprocess.CompletedProcess(cmd, 0 if ok else 128, "385262cabbae1ce315ce0576e0219b4e56f29288\n"
                                               if ok else "", "" if ok else "fatal: detected dubious ownership")
        with mock.patch.object(FP.subprocess, "run", run):
            info = FP.framework_info("pip", "/sgl-workspace/sglang", "sha256:x")
        self.assertEqual(info["src_commit"], "385262cabbae1ce315ce0576e0219b4e56f29288")
        self.assertEqual(calls[0][:3], ["git", "-c", "safe.directory=*"])
        self.assertNotIn("src_commit_note", info)

    def test_src_commit_failure_is_noted(self):
        from unittest import mock
        import subprocess
        with mock.patch.object(FP.subprocess, "run",
                               lambda cmd, **kw: subprocess.CompletedProcess(cmd, 128, "", "fatal: not a git repository")):
            info = FP.framework_info("pip", "/nowhere", "sha256:x")
        self.assertEqual(info["src_commit"], "")
        self.assertIn("not a git repository", info["src_commit_note"])

    def test_records_packages(self):
        from unittest import mock
        import frameworks as FW
        pk = {"torch": {"dist": "torch", "version": "2.13.0+rocm10.0.0", "commit": ""}}
        with mock.patch.object(FW, "installed_packages", lambda names=None: pk):
            info = FP.framework_info("pip", "", "sha256:x")
        self.assertEqual(info["packages"], pk)

    @unittest.skipUnless(HAVE_VLLM, "needs vllm")
    def test_vllm_layer_class(self):
        cls, cands = FP.layer_class("MiMoV2ForCausalLM")
        self.assertEqual(cls, "vllm.model_executor.models.mimo_v2:MiMoV2FlashDecoderLayer")
        self.assertEqual(FP.layer_class("NoSuchArch"), (None, []))


if __name__ == "__main__":
    unittest.main()
