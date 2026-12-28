"""CPU tests of mk_runtime.bind (MKHAND1): the declared bind reaches default arguments and class attributes bound at
class definition, and refuses (changing nothing) when a site does not hold the stock class. The fixture package
``fixtures/fakefw`` mirrors SGLang 512127045d qwen3_moe.py (decoder_layer_type default, model_cls class attribute)."""

import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "fixtures"))

from mk_runtime import bind as B  # noqa: E402

TGT = "fakefw.models.m:Layer"
MODULE_ONLY = {"schema": B.SCHEMA, "target": TGT, "impl": "fakefw_impl:MkLayer",
               "sites": [{"kind": "module_attr", "at": TGT}]}
FULL = dict(MODULE_ONLY, sites=MODULE_ONLY["sites"] + [
    {"kind": "default_arg", "at": "fakefw.models.m:Model.__init__", "param": "decoder_layer_type"},
    {"kind": "default_arg", "at": "fakefw.models.m:KwModel.__init__", "param": "layer_cls"},
    {"kind": "class_attr", "at": "fakefw.models.m:ForCausalLM", "attr": "layer_cls"}])


def fresh():
    for n in [n for n in sys.modules if n == "fakefw" or n.startswith("fakefw.") or n == "fakefw_impl"]:
        del sys.modules[n]
    m = importlib.import_module("fakefw.models.m")
    impl = type(sys)("fakefw_impl")
    impl.MkLayer = type("MkLayer", (m.Layer,), {})
    sys.modules["fakefw_impl"] = impl
    importlib.import_module("fakefw.models.mtp")
    return m, impl.MkLayer


class Bind(unittest.TestCase):
    def setUp(self):
        self.m, self.Mk = fresh()
        self.err = io.StringIO()

    def kinds(self, layers):
        return [type(x).__name__ for x in layers]

    def test_module_attr_only_does_not_reach_default_arg(self):     # the T15 fact
        B.install(MODULE_ONLY, stream=self.err)
        self.assertEqual(set(self.kinds(self.m.ForCausalLM(3).model.layers)), {"Layer"})
        self.assertEqual(set(self.kinds(self.m.GlobalModel(2).layers)), {"MkLayer"})

    def test_full_reaches_every_site(self):
        B.install(FULL, stream=self.err)
        self.assertEqual(set(self.kinds(self.m.ForCausalLM(3).model.layers)), {"MkLayer"})
        self.assertEqual(set(self.kinds(self.m.KwModel(2).layers)), {"MkLayer"})
        self.assertIs(self.m.ForCausalLM.layer_cls, self.Mk)
        # the draft module's own name was not declared: the draft layer stays stock
        self.assertEqual(self.kinds(sys.modules["fakefw.models.mtp"].Draft().layers), ["Layer"])
        self.assertEqual(self.err.getvalue().count("[mk_bind]"), 4)

    def test_idempotent(self):
        B.install(FULL, stream=self.err)
        B.install(FULL, stream=self.err)
        self.assertIn("(already)", self.err.getvalue())

    def test_fail_closed_changes_nothing(self):
        other = type("Other", (self.m.Layer,), {})
        self.m.ForCausalLM.layer_cls = other               # someone else's class on one site
        with self.assertRaises(B.BindError) as cm:
            B.install(FULL, stream=self.err)
        self.assertIn("not the stock", str(cm.exception))
        self.assertIs(self.m.Layer, self.m.Model.__init__.__defaults__[-1])     # module attr untouched
        self.assertNotIsInstance(self.m.GlobalModel(1).layers[0], self.Mk)

    def test_unresolvable_site(self):
        bad = dict(FULL, sites=FULL["sites"] + [{"kind": "default_arg", "at": "fakefw.models.m:Model.__init__",
                                                 "param": "nope"}])
        with self.assertRaises(B.BindError):
            B.install(bad, stream=self.err)
        self.assertIs(sys.modules["fakefw.models.m"].Layer.__name__, "Layer")

    def test_impl_must_subclass(self):
        sys.modules["fakefw_impl"].MkLayer = type("MkLayer", (), {})
        with self.assertRaises(B.BindError):
            B.install(FULL, stream=self.err)

    def test_schema(self):
        self.assertEqual(B.spec_problems(FULL), [])
        self.assertTrue(B.spec_problems(dict(FULL, sites=FULL["sites"][1:])))    # target's own site missing
        self.assertTrue(B.spec_problems(dict(FULL, schema="x")))
        self.assertTrue(B.spec_problems(dict(FULL, sites=[{"kind": "weird", "at": TGT}])))
        self.assertTrue(B.spec_problems(dict(FULL, sites=FULL["sites"] + [FULL["sites"][0]])))

    def test_refs_finds_every_site(self):
        stock = self.m.Layer
        got = B.refs(stock, prefix="fakefw")
        want = [{"kind": "module_attr", "at": "fakefw.models.m:Layer"},
                {"kind": "default_arg", "at": "fakefw.models.m:Model.__init__", "param": "decoder_layer_type"},
                {"kind": "default_arg", "at": "fakefw.models.m:KwModel.__init__", "param": "layer_cls"},
                {"kind": "class_attr", "at": "fakefw.models.m:ForCausalLM", "attr": "layer_cls"},
                {"kind": "module_attr", "at": "fakefw.models.mtp:Layer"}]
        for w in want:
            self.assertIn(w, got)
        B.install(FULL, stream=self.err)
        self.assertEqual(B.refs(stock, prefix="fakefw"), [{"kind": "module_attr", "at": "fakefw.models.mtp:Layer"}])

    def test_partial_write_rolled_back(self):                          # review m-12
        calls = {"n": 0}
        orig = B._Site.resolve

        def resolve(site):
            get, put = orig(site)
            if site.kind == "class_attr":
                def bad(v):
                    raise RuntimeError("write fails")
                return get, bad
            return get, put
        B._Site.resolve = resolve
        try:
            with self.assertRaises(RuntimeError):
                B.install(FULL, stream=self.err)
        finally:
            B._Site.resolve = orig
        self.assertIs(sys.modules["fakefw.models.m"].Layer.__name__, "Layer")
        self.assertEqual(set(self.kinds(self.m.ForCausalLM(2).model.layers)), {"Layer"})

    def test_installer_text_installs_from_its_ks(self):                 # review B-1
        with tempfile.TemporaryDirectory() as d:
            ks = os.path.join(d, "ks")
            os.makedirs(os.path.join(ks, "mk_runtime"))
            import shutil
            shutil.copy2(B.__file__, os.path.join(ks, "mk_runtime", "bind.py"))
            open(os.path.join(ks, "mk_runtime", "__init__.py"), "w").close()
            with open(os.path.join(ks, B.BIND_FILE), "w") as fh:
                json.dump(FULL, fh)
            ov = os.path.join(d, "ov")
            p = B.write_installer(ov, ks)
            import importlib.util
            spec = importlib.util.spec_from_file_location("mk_bind_installer_t", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            saved = sys.modules.pop("mk_runtime", None), {k: sys.modules.pop(k) for k in list(sys.modules)
                                                         if k.startswith("mk_runtime.")}
            try:
                mod.install()
            finally:
                for k in [k for k in sys.modules if k == "mk_runtime" or k.startswith("mk_runtime.")]:
                    del sys.modules[k]
                if saved[0] is not None:
                    sys.modules["mk_runtime"] = saved[0]
                sys.modules.update(saved[1])
                sys.path[:] = [x for x in sys.path if x != ks]
        self.assertEqual(set(self.kinds(self.m.ForCausalLM(2).model.layers)), {"MkLayer"})

    def test_uninstall(self):
        B.install(FULL, stream=self.err)
        B.uninstall(FULL)
        self.assertEqual(set(self.kinds(self.m.ForCausalLM(2).model.layers)), {"Layer"})

    def test_load_from_ks(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(B.load(d))
            with open(os.path.join(d, B.BIND_FILE), "w") as fh:
                json.dump(FULL, fh)
            B.install(d, stream=self.err)
        self.assertIs(self.m.Layer, self.Mk)


if __name__ == "__main__":
    unittest.main()
