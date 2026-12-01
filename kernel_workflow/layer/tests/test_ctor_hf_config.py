"""CPU tests: a decoder layer whose parent model hands it a (sub-)config of the HF config as a constructor
argument (a multimodal model passing its text config to every decoder layer, I6 MiniMax-M3).

Before: ``layer_capture._ctor_value`` recorded it as ``{"unsupported": <class>}`` and the replay
(``cases_vllm.ctor_kwargs``) raised NotImplementedError, so the Freeze smoke could not even build the layer.
Now the capture records ``{"hf_config": {"class", "model_type"}}`` and the replay hands the layer the same
(sub-)config of the rebuilt vllm_config (``layer_capture.find_hf_config``). ``MK_HC_SCRIPTS`` selects the
scripts dir under test (the pre-edit copies make the behaviour tests fail).
"""

import importlib.util
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.abspath(os.environ.get("MK_HC_SCRIPTS") or os.path.join(os.path.dirname(_HERE), "scripts"))

try:
    import torch
    HAVE = True
except ImportError:
    HAVE = False


class PretrainedConfig:
    """Stand-in with the name transformers uses (the capture detects configs by class-hierarchy name, so the
    test does not depend on a transformers version's constructor validation)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def to_dict(self):
        return dict(vars(self))


def _load(name):
    key = f"_hc_{name}_{abs(hash(_SCRIPTS))}"
    if key not in sys.modules:
        saved = list(sys.path)
        try:
            sys.path.insert(0, _SCRIPTS)
            spec = importlib.util.spec_from_file_location(key, os.path.join(_SCRIPTS, f"{name}.py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[key] = mod
            spec.loader.exec_module(mod)
        finally:
            sys.path[:] = saved
    return sys.modules[key]


if HAVE:
    class _TextCfg(PretrainedConfig):
        model_type = "toy_text"

    class _TopCfg(PretrainedConfig):
        model_type = "toy_vl"

        def __init__(self, **kw):
            super().__init__(**kw)
            self.text_config = _TextCfg(hidden_size=8)

        def get_text_config(self, *a, **k):
            return self.text_config


@unittest.skipUnless(HAVE, "needs torch")
class CtorHfConfigTest(unittest.TestCase):
    def setUp(self):
        self.LC = _load("layer_capture")
        self.CV = _load("cases_vllm")
        self.top = _TopCfg()

    def test_capture_records_the_sub_config(self):
        v = self.LC._ctor_value(self.top.text_config, {}, set())
        self.assertEqual(v, {"hf_config": {"class": "_TextCfg", "model_type": "toy_text"}})

    def test_transformers5_base_name(self):
        class PreTrainedConfig:                                 # transformers >= 5 spelling of the base class
            def to_dict(self):
                return {}

        class _Cfg5(PreTrainedConfig):
            model_type = "toy5"

        self.assertEqual(self.LC._ctor_value(_Cfg5(), {}, set()),
                         {"hf_config": {"class": "_Cfg5", "model_type": "toy5"}})

    def test_vllm_config_attribute(self):
        class _Cache:
            pass

        class _VCfg:
            def __init__(self):
                self.cache_config, self.quant_config, self.n = _Cache(), _Cache(), 1

        cap = _VCfg()
        self.assertEqual(self.LC._vllm_config_attr(cap.quant_config, cap), "quant_config")
        self.assertEqual(self.LC._vllm_config_attr(_Cache(), cap), "")
        rebuilt = _VCfg()
        ctor = {"extras": {"cache_config": {"vllm_config_attr": "cache_config"},
                           "quant_config": {"vllm_config_attr": "quant_config"}}}
        out = self.CV.ctor_kwargs(ctor, torch, "cpu", vllm_config=rebuilt)
        self.assertIs(out["cache_config"], rebuilt.cache_config)
        self.assertIs(out["quant_config"], rebuilt.quant_config)
        with self.assertRaises(ValueError):
            self.CV.ctor_kwargs({"extras": {"x": {"vllm_config_attr": "nope"}}}, torch, "cpu", vllm_config=rebuilt)

    def test_capture_records_a_vllm_config_attribute(self):
        class _Cache:
            pass

        class _VCfg:
            def __init__(self):
                self.cache_config = _Cache()

        cap = _VCfg()
        self.LC._CTOR_VCFG[0] = cap
        try:
            self.assertEqual(self.LC._ctor_value(cap.cache_config, {}, set()), {"vllm_config_attr": "cache_config"})
        finally:
            self.LC._CTOR_VCFG[0] = None

    def test_other_objects_still_unsupported(self):
        self.assertEqual(self.LC._ctor_value(object(), {}, set()), {"unsupported": "object"})

    def test_replay_hands_back_the_rebuilt_sub_config(self):
        top2 = _TopCfg()                                      # the replay's own vllm_config.model_config.hf_config
        ctor = {"extras": {"config": {"hf_config": {"class": "_TextCfg", "model_type": "toy_text"}}, "n": 3}}
        out = self.CV.ctor_kwargs(ctor, torch, "cpu", hf_config=top2, lc=self.LC)
        self.assertIs(out["config"], top2.text_config)
        self.assertEqual(out["n"], 3)

    def test_top_level_config_itself(self):
        ctor = {"extras": {"config": {"hf_config": {"class": "_TopCfg", "model_type": "toy_vl"}}}}
        out = self.CV.ctor_kwargs(ctor, torch, "cpu", hf_config=self.top, lc=self.LC)
        self.assertIs(out["config"], self.top)

    def test_missing_sub_config_raises(self):
        ctor = {"extras": {"config": {"hf_config": {"class": "Nope", "model_type": "x"}}}}
        with self.assertRaises(ValueError):
            self.CV.ctor_kwargs(ctor, torch, "cpu", hf_config=self.top, lc=self.LC)

    def test_unsupported_still_raises(self):
        ctor = {"extras": {"config": {"unsupported": "Foo"}}}
        with self.assertRaises(NotImplementedError):
            self.CV.ctor_kwargs(ctor, torch, "cpu", hf_config=self.top, lc=self.LC)

    def test_layer_init_kwargs_skips_unexpected_vllm_config(self):
        class _MiniMaxStyle:
            def __init__(self, config, cache_config=None, quant_config=None, prefix=""):
                self.config = config

        kw = self.CV.layer_init_kwargs(
            _MiniMaxStyle, vllm_config=object(), prefix="layers.0",
            extras={"config": self.top.text_config, "cache_config": "c"})
        self.assertNotIn("vllm_config", kw)
        self.assertEqual(kw["prefix"], "layers.0")
        self.assertIs(kw["config"], self.top.text_config)
        self.assertEqual(kw["cache_config"], "c")

    def test_layer_init_kwargs_keeps_vllm_config_when_accepted(self):
        class _GlmStyle:
            def __init__(self, vllm_config, prefix="", **kwargs):
                self.vllm_config = vllm_config

        vcfg = object()
        kw = self.CV.layer_init_kwargs(
            _GlmStyle, vllm_config=vcfg, prefix="layers.0", extras={"n": 1})
        self.assertIs(kw["vllm_config"], vcfg)
        self.assertEqual(kw["prefix"], "layers.0")
        self.assertEqual(kw["n"], 1)


if __name__ == "__main__":
    unittest.main()
