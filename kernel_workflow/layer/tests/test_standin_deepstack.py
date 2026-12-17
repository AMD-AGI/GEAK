"""CPU tests: the model-level post-processing stand-in of a Qwen4Exp multimodal wrapper (``use_deepstack``).

``layer_capture.model_level_postprocess`` runs the architecture class's ``process_weights_after_loading`` on a
stand-in chain (wrapper -> <P>ForCausalLM -> <P>Model) built without constructors. vLLM's
``Qwen4ExpForConditionalGeneration`` hook first reads ``self.use_deepstack``, which its constructor sets to
``not language_model_only and bool(vision_config.deepstack_visual_indexes)``; the stand-in sets it the same way and
refuses True (it holds no deepstack buffers). A wrapper whose hook does not read it (GLM-5.3) is unchanged.
The classes here are stand-ins named like the real ones, in a fake module.

``MK_DS_SCRIPTS`` selects the scripts dir under test (default: this tree).
"""

import importlib.util
import os
import sys
import types
import unittest
from types import SimpleNamespace

_HERE = os.path.dirname(os.path.abspath(__file__))
_TREE = os.path.join(os.path.dirname(_HERE), "scripts")
_SCRIPTS = os.path.abspath(os.environ.get("MK_DS_SCRIPTS") or _TREE)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

FAKE = "_mk_ds_fake_models"


def _load(name):
    key = f"_ds_{name}_{abs(hash(_SCRIPTS))}"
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


def _fake_models():
    """Qwen4Exp-like and GLM-like class triples in one module (found by name, as vLLM's are)."""
    mod = types.ModuleType(FAKE)

    def text_hook(self):
        for lay in self.model._active_layers:
            lay.postprocessed = True

    def qwen_wrapper_hook(self):
        if self.use_deepstack:
            raise AssertionError("deepstack buffers rebuilt on a stand-in")
        self.seen_use_deepstack = self.use_deepstack
        self.language_model.process_weights_after_loading()

    def glm_wrapper_hook(self):
        self.language_model.process_weights_after_loading()

    for pre, wrapper_hook in (("Qwen4Exp", qwen_wrapper_hook), ("Glm9", glm_wrapper_hook)):
        base = type(f"{pre}Model", (nn.Module,), {"__module__": FAKE})
        lm = type(f"{pre}ForCausalLM", (nn.Module,), {"__module__": FAKE, "process_weights_after_loading": text_hook})
        wrapper = type(f"{pre}ForConditionalGeneration", (nn.Module,),
                       {"__module__": FAKE, "process_weights_after_loading": wrapper_hook})
        for c in (base, lm, wrapper):
            setattr(mod, c.__name__, c)
    return mod


def _config(lmo=True, indexes=(8, 16, 24), mm=True):
    return SimpleNamespace(multimodal_config=SimpleNamespace(language_model_only=lmo) if mm else None,
                           hf_config=SimpleNamespace(vision_config=SimpleNamespace(deepstack_visual_indexes=list(indexes))))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class StandinDeepstackTest(unittest.TestCase):
    def setUp(self):
        self.LC = _load("layer_capture")
        self.mod = _fake_models()
        sys.modules[FAKE] = self.mod
        self.addCleanup(sys.modules.pop, FAKE, None)

    def _run(self, cls_name, cfg):
        layer = nn.Linear(2, 2)
        name = self.LC.model_level_postprocess(layer, cfg, model_cls=getattr(self.mod, cls_name))
        return name, layer

    def test_language_model_only_sets_false_and_runs(self):
        name, layer = self._run("Qwen4ExpForConditionalGeneration", _config(lmo=True))
        self.assertTrue(name.endswith("qwen_wrapper_hook"), name)
        self.assertTrue(getattr(layer, "postprocessed", False))
        chain = self.LC._delegating_standin(self.mod.Qwen4ExpForConditionalGeneration, nn.Linear(2, 2), torch,
                                            model_config=_config(lmo=True))
        self.assertIs(chain.use_deepstack, False)

    def test_no_multimodal_config_is_language_model_only(self):
        name, layer = self._run("Qwen4ExpForConditionalGeneration", _config(mm=False))
        self.assertTrue(getattr(layer, "postprocessed", False))

    def test_no_deepstack_indexes_is_false(self):
        name, layer = self._run("Qwen4ExpForConditionalGeneration", _config(lmo=False, indexes=()))
        self.assertTrue(getattr(layer, "postprocessed", False))

    def test_deepstack_needed_refused(self):
        layer = nn.Linear(2, 2)
        with self.assertRaises(RuntimeError) as cm:
            self.LC.model_level_postprocess(layer, _config(lmo=False), model_cls=self.mod.Qwen4ExpForConditionalGeneration)
        self.assertIsInstance(cm.exception.__cause__, NotImplementedError)
        self.assertIn("deepstack", str(cm.exception))
        self.assertFalse(getattr(layer, "postprocessed", False))
        with self.assertRaises(NotImplementedError):
            self.LC._delegating_standin(self.mod.Qwen4ExpForConditionalGeneration, nn.Linear(2, 2), torch,
                                        model_config=_config(lmo=False))

    def test_wrapper_not_reading_it_unchanged(self):
        for cfg in (_config(lmo=False), None):
            name, layer = self._run("Glm9ForConditionalGeneration", cfg)
            self.assertTrue(name.endswith("glm_wrapper_hook"), name)
            self.assertTrue(getattr(layer, "postprocessed", False))

    def test_wrapper_not_reading_it_gets_no_attribute(self):
        chain = self.LC._delegating_standin(self.mod.Glm9ForConditionalGeneration, nn.Linear(2, 2), torch,
                                            model_config=_config(lmo=False))
        self.assertFalse(hasattr(chain, "use_deepstack"))


if __name__ == "__main__":
    unittest.main()
