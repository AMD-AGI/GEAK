"""CPU tests of reference_filter.py: target identity, dropping the target's own sources, role access."""

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import reference_filter as RF  # noqa: E402


def _table():
    with open(RF.DEFAULT_SOURCES) as fh:
        return json.load(fh)


def _ids(kept):
    return {s["id"] for s in kept}


class TableTest(unittest.TestCase):
    def test_shipped_table_is_valid(self):
        self.assertEqual(RF.validate(_table()), [])

    def test_other_model_monokernel_must_name_its_models(self):
        t = _table()
        t["sources"].append({"id": "anon", "category": "other_model_monokernel", "root": "FLYDSL_SRC",
                             "paths": ["kernels/x"], "models": {}})
        self.assertTrue(any("anon" in e for e in RF.validate(t)))

    def test_unknown_model_key_is_rejected(self):
        t = _table()
        t["sources"][0]["models"] = {"arch": ["X"]}
        self.assertTrue(RF.validate(t))


class IdentityTest(unittest.TestCase):
    def test_tokens_strip_heads_and_punctuation(self):
        tgt = RF.target_identity({"architectures": ["KimiK3ForConditionalGeneration"], "model_type": "kimi_k3",
                                  "text_config": {"model_type": "kimi_linear"}},
                                 ["vllm.models.kimi_k3.model:KimiK3DecoderLayer"])
        self.assertEqual(tgt["tokens"], ["kimik3", "kimilinear"])
        self.assertEqual(tgt["modules"], ["vllm.models.kimi_k3.model"])


class SelectTest(unittest.TestCase):
    def test_target_monokernels_are_dropped_for_every_role(self):
        tgt = RF.target_identity({"architectures": ["KimiK3ForConditionalGeneration"]})
        kept, dropped = RF.select(_table(), tgt)
        reasons = {d["id"]: d["reason"] for d in dropped}
        for sid in ("flydsl_k3_monokernel", "vllm_kimi_k3_mono", "flydsl_mega_moe",
                    "sgl_amd_mono_kimi_k3"):
            self.assertIn(sid, reasons)
            self.assertTrue(reasons[sid].startswith("target model"))
        self.assertIn("vllm_deepseek_v4_mono", _ids(kept))
        self.assertIn("flydsl_layer_primitives", _ids(kept))
        self.assertIn("sgl_amd_mono_common", _ids(kept))

    def test_sgl_amd_mono_root_resolves(self):
        tgt = RF.target_identity({"architectures": ["SomethingNewForCausalLM"]})
        root = os.path.abspath(os.path.join(
            _HERE, "..", "..", "..", "..", "..", "third_party", "sgl-amd-mono"))
        if not os.path.isdir(root):
            self.skipTest("third_party/sgl-amd-mono not cloned")
        kept, _ = RF.select(_table(), tgt, role="optimize",
                            roots={"SGL_AMD_MONO_SRC": root})
        common = next(s for s in kept if s["id"] == "sgl_amd_mono_common")
        self.assertTrue(common["paths"][0].endswith("sgl_amd_mono/common"))
        self.assertEqual(common["missing"], [])
        v41 = next(s for s in kept if s["id"] == "sgl_amd_mono_deepseek_v41")
        self.assertEqual(v41["missing"], [])

    def test_module_prefix_matches_a_layer_class(self):
        tgt = RF.target_identity({"architectures": ["SomethingNewForCausalLM"]},
                                 ["vllm.models.minimax_m3.layers:DecoderLayer"])
        _, dropped = RF.select(_table(), tgt)
        self.assertIn("vllm_minimax_m3_mono", {d["id"] for d in dropped})

    def test_a_close_family_name_is_not_the_target(self):
        tgt = RF.target_identity({"architectures": ["DeepseekV4ForCausalLM"]})
        kept, dropped = RF.select(_table(), tgt)
        self.assertIn("vllm_deepseek_v4_mono", {d["id"] for d in dropped})
        self.assertIn("vllm_deepseek_v41_mono", _ids(kept))

    def test_role_access_follows_the_categories(self):
        tgt = RF.target_identity({"architectures": ["SomethingNewForCausalLM"]})
        t = _table()
        by_cat = {s["id"]: s["category"] for s in t["sources"]}
        for role in t["roles"]:
            kept, _ = RF.select(t, tgt, role=role)
            for sid in _ids(kept):
                self.assertIn(role, t["categories"][by_cat[sid]]["roles"])
        kept, _ = RF.select(t, tgt, role="contract")
        self.assertFalse({sid for sid in _ids(kept) if by_cat[sid] == "other_model_monokernel"})
        kept, _ = RF.select(t, tgt, role="optimize")
        self.assertIn("vllm_kimi_k3_mono", _ids(kept))

    def test_framework_and_roots(self):
        tgt = RF.target_identity({"architectures": ["SomethingNewForCausalLM"]})
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "vllm/model_executor/models"))
            kept, dropped = RF.select(_table(), tgt, framework="vllm", roots={"FRAMEWORK_SRC": d})
            self.assertIn("sglang_native", {x["id"] for x in dropped})
            native = next(s for s in kept if s["id"] == "vllm_native")
            self.assertEqual(native["paths"][0], os.path.join(d, "vllm/model_executor/models"))
            self.assertEqual(native["missing"], native["paths"][1:])
            flydsl = next(s for s in kept if s["id"] == "flydsl_ops")
            self.assertTrue(flydsl["paths"][0].startswith("$FLYDSL_SRC/"))
            self.assertEqual(flydsl["missing"], [])

    def test_cli_writes_the_run_log(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, out = os.path.join(d, "config.json"), os.path.join(d, "refs.json")
            with open(cfg, "w") as fh:
                json.dump({"architectures": ["Glm5NextForCausalLM"], "model_type": "glm5"}, fh)
            self.assertEqual(RF.main(["--config", cfg, "--role", "optimize", "--out", out]), 0)
            with open(out) as fh:
                res = json.load(fh)
            dropped = {x["id"] for x in res["excluded"]}
            self.assertTrue({"flydsl_glm5_monokernel", "flydsl_monokernel_config", "flydsl_mega_moe_tp"} <= dropped)
            self.assertIn("flydsl_k3_monokernel", {s["id"] for s in res["sources"]})


if __name__ == "__main__":
    unittest.main()
