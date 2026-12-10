"""N3a: every vLLM internal name the layer tree reads is declared next to the code (``VLLM_READS*`` dicts) and exists
in the installed vLLM.

CPU only. ``VllmReadsTest`` runs where vllm is importable (mk-vllm-001, vr-vllm; ``HIP_VISIBLE_DEVICES=`` is enough)
and fails with the list of EVERY missing name at once; the other tests run everywhere (fake modules / AST).
"""

import dataclasses
import importlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import framework_reads as FR  # noqa: E402

try:
    HAVE_VLLM = importlib.util.find_spec("vllm") is not None
except (ImportError, ValueError):
    HAVE_VLLM = False


def _fake_modules():
    """Two fake 'framework' modules: an old API (get_kv_cache_spec) and helpers."""
    new = types.ModuleType("fakefw.new")

    def get_kv_cache_layer_configs(vllm_config):
        return {}

    def groups(vllm_config, layer_configs):
        return []

    @dataclasses.dataclass
    class Ctx:
        attn_metadata: object
        no_compile_layers: dict = None

    class Spec:
        block_size = 16

        def page_size_bytes(self):
            return 0
    new.get_kv_cache_layer_configs = get_kv_cache_layer_configs
    new.groups = groups
    new.Ctx = Ctx
    new.Spec = Spec
    old = types.ModuleType("fakefw.old")
    old.get_kv_cache_spec = lambda vllm_config: {}
    mods = {"fakefw.new": new, "fakefw.old": old}

    def imp(name):
        if name in mods:
            return mods[name]
        raise ModuleNotFoundError(f"No module named {name!r}")
    return imp


class ResolverTest(unittest.TestCase):
    def setUp(self):
        self.imp = _fake_modules()

    def test_plain_dotted_field_and_signature(self):
        reads = {"fakefw.new": ["get_kv_cache_layer_configs", "Ctx.attn_metadata", "Ctx.no_compile_layers",
                                "Spec.block_size", "Spec.page_size_bytes", "groups(layer_configs)",
                                "groups(vllm_config, layer_configs)"]}
        self.assertEqual(FR.resolve(reads, self.imp), [])

    def test_every_missing_name_is_listed_at_once(self):
        reads = {"fakefw.new": ["get_kv_cache_spec", "Ctx.slot_mapping", "groups(kv_cache_specs)", "Spec.nope.x"],
                 "fakefw.gone": ["anything"]}
        got = FR.resolve(reads, self.imp)
        self.assertEqual(len(got), 5, got)
        self.assertTrue(any("get_kv_cache_spec" in g for g in got))
        self.assertTrue(any("takes no kv_cache_specs" in g for g in got))
        self.assertTrue(any("fakefw.gone: import failed" in g for g in got))

    def test_alternatives_need_one(self):
        ok = {"fakefw.new": [("get_kv_cache_layer_configs", "fakefw.old:get_kv_cache_spec")]}
        self.assertEqual(FR.resolve(ok, self.imp), [])
        ok_old = {"fakefw.new": [("nothing_new", "fakefw.old:get_kv_cache_spec")]}
        self.assertEqual(FR.resolve(ok_old, self.imp), [])
        bad = {"fakefw.new": [("nothing_new", "fakefw.old:nothing_old")]}
        got = FR.resolve(bad, self.imp)
        self.assertEqual(len(got), 1)
        self.assertIn("none of the alternatives", got[0])
        self.assertIn("nothing_new", got[0])
        self.assertIn("nothing_old", got[0])

    def test_oldest_collapses_to_the_last_alternative(self):
        reads = {"m": ["a", ("new_api", "old_api"), ("x(layer_configs)", "other:y(kv_cache_specs)")]}
        self.assertEqual(FR.oldest(reads), {"m": ["a", "old_api"], "other": ["y(kv_cache_specs)"]})

    def test_optional_probes_are_never_missing_and_report_the_branch(self):
        reads = {"fakefw.new": [("nothing_new", "fakefw.old:get_kv_cache_spec", None), ("nope", None),
                                ("get_kv_cache_layer_configs", "fakefw.old:get_kv_cache_spec")]}
        self.assertEqual(FR.resolve(reads, self.imp), [])
        got = FR.probes(reads, self.imp)
        self.assertEqual([(p["chosen"], p["index"], p["optional"]) for p in got],
                         [("fakefw.old:get_kv_cache_spec", 1, True), (None, None, True),
                          ("get_kv_cache_layer_configs", 0, False)])
        self.assertEqual(FR.oldest(reads), {"fakefw.old": ["get_kv_cache_spec"]})
        self.assertEqual(FR.entry_names("m", ("a.b(x)", "o:c[--f]", None)), [("m", "a.b"), ("o", "c")])

    def test_oldest_preferred_probes_report_the_oldest_alternative_that_resolves(self):
        reads = {"fakefw.new": [(..., "get_kv_cache_layer_configs", "fakefw.old:get_kv_cache_spec"),
                                (..., "get_kv_cache_layer_configs", "nothing_old"),
                                (..., "nothing_new", "nothing_old", None)]}
        self.assertEqual(FR.resolve(reads, self.imp), [])
        got = FR.probes(reads, self.imp)
        self.assertEqual([(p["chosen"], p["index"], p["prefers"]) for p in got],
                         [("fakefw.old:get_kv_cache_spec", 1, "oldest"), ("get_kv_cache_layer_configs", 0, "oldest"),
                          (None, None, "oldest")])
        self.assertEqual(got[0]["alternatives"], ["get_kv_cache_layer_configs", "fakefw.old:get_kv_cache_spec"])
        self.assertEqual(FR.oldest(reads), {"fakefw.old": ["get_kv_cache_spec"], "fakefw.new": ["nothing_old"]})
        self.assertEqual(FR.entry_names("m", (..., "a", "o:b")), [("m", "a"), ("o", "b")])
        missing = FR.resolve({"fakefw.new": [(..., "nothing_new", "nothing_old")]}, self.imp)
        self.assertEqual(len(missing), 1)
        self.assertNotIn("Ellipsis", missing[0])

    def test_cli_entries_parse_the_flags_on_the_registrar_parser(self):
        import argparse

        class Removed(argparse.Action):          # SGLang 1.0: registered only to stop the launch
            def __call__(self, parser, ns, values, option_string=None):
                parser.error(f"{option_string} was removed; use --per-phase")

        def legacy(p):
            p.add_argument("--model-path", required=True)
            p.add_argument("--disable-cuda-graph", action="store_true")

        def new(p):
            p.add_argument("--model-path", required=True)
            p.add_argument("--disable-cuda-graph", nargs=0, action=Removed)
            p.add_argument("--per-phase", action="store_true")

        def broken(p):
            raise RuntimeError("cannot register")

        def exits(p):                            # a registrar that calls sys.exit itself
            sys.exit(2)

        class Exit(argparse.Action):             # a removed flag whose action exits without parser.error
            def __call__(self, parser, ns, values, option_string=None):
                sys.exit(2)

        def exiting_flag(p):
            p.add_argument("--gone", nargs=0, action=Exit)
        mod = types.ModuleType("fakecli")
        mod.legacy, mod.new, mod.broken = legacy, new, broken
        mod.exits, mod.exiting_flag = exits, exiting_flag

        def imp(name):
            if name == "fakecli":
                return mod
            raise ModuleNotFoundError(name)
        ok = {"fakecli": ["legacy[--disable-cuda-graph]", "new[--per-phase]",
                          ("new[--per-phase]", "new[--disable-cuda-graph]"),
                          ("legacy[--per-phase]", "legacy[--disable-cuda-graph]")]}
        self.assertEqual(FR.resolve(ok, imp), [])
        bad = FR.resolve({"fakecli": ["new[--disable-cuda-graph]", "legacy[--per-phase]", "broken[--x]"]}, imp)
        self.assertEqual(len(bad), 3, bad)
        self.assertIn("rejected: --disable-cuda-graph was removed", bad[0])
        self.assertIn("unknown: --per-phase", bad[1])
        self.assertIn("registering the flags raised RuntimeError", bad[2])
        exited = FR.resolve({"fakecli": ["exits[--x]", "exiting_flag[--gone]"]}, imp)   # reported, never raised
        self.assertEqual(len(exited), 2, exited)
        self.assertIn("registering the flags raised SystemExit", exited[0])
        self.assertIn("parsing raised SystemExit", exited[1])
        got = FR.probes({"fakecli": [("new[--per-phase]", "new[--disable-cuda-graph]"),
                                     ("legacy[--per-phase]", "legacy[--disable-cuda-graph]")]}, imp)
        self.assertEqual([p["index"] for p in got], [0, 1])

    def test_import_scan_and_guards(self):
        src = ("import os\n"
               "def f():\n"
               "    from vllm.a import b, c as d\n"
               "    import vllm.e as e\n"
               "    try:\n"
               "        from vllm.g import h\n"
               "    except ImportError:\n"
               "        h = None\n"
               "    importlib.import_module('vllm.i')\n")
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.py")
            with open(p, "w") as fh:
                fh.write(src)
            got = [(i["module"], i["name"], i["guarded"]) for i in FR.import_scan(p, "vllm")]
        self.assertEqual(sorted(got), sorted([("vllm.a", "b", False), ("vllm.a", "c", False), ("vllm.e", "", False),
                                              ("vllm.g", "h", True), ("vllm.i", "", False)]))

    def _scan(self, src):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.py")
            with open(p, "w") as fh:
                fh.write(src)
            return FR.import_scan(p, "vllm")

    def test_only_a_try_body_is_guarded(self):
        """An import in a handler / else / finally block, or in a function defined in the try body (it runs later,
        outside the try), is not protected by that try."""
        src = ("try:\n"
               "    from vllm.body import a\n"
               "    def later():\n"
               "        from vllm.fn import b\n"
               "    g = lambda: importlib.import_module('vllm.lam')\n"
               "except ImportError:\n"
               "    from vllm.handler import c\n"
               "else:\n"
               "    from vllm.orelse import d\n"
               "finally:\n"
               "    import vllm.final\n"
               "def f():\n"
               "    try:\n"
               "        pass\n"
               "    except ValueError:\n"
               "        from vllm.notimporterror import e\n"
               "    try:\n"
               "        try:\n"
               "            from vllm.inner import h\n"
               "        finally:\n"
               "            from vllm.outerbody import i\n"
               "    except Exception:\n"
               "        pass\n")
        got = {(i["module"], i["guarded"]) for i in self._scan(src)}
        self.assertEqual(got, {("vllm.body", True), ("vllm.fn", False), ("vllm.lam", False),
                               ("vllm.handler", False), ("vllm.orelse", False), ("vllm.final", False),
                               ("vllm.notimporterror", False), ("vllm.inner", True), ("vllm.outerbody", True)})

    def test_a_handler_import_is_a_fallback_of_the_try_body(self):
        src = ("try:\n"
               "    from fakefw.new import groups\n"
               "except ImportError:\n"
               "    from fakefw.old import gone\n"
               "try:\n"
               "    from fakefw.new import absent\n"
               "except ImportError:\n"
               "    from fakefw.old import also_gone\n")
        scan = self._scan(src.replace("fakefw", "vllm"))
        self.assertEqual(scan[1]["fallback_of"], [("vllm.new", "groups")])
        self.assertNotIn("fallback_of", scan[0])
        imp = _fake_modules()
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "x.py"), "w") as fh:
                fh.write(src.replace("fakefw", "vllm"))

            def vimp(name):
                return imp(name.replace("vllm", "fakefw", 1))
            missing, guarded = FR.imports_missing("vllm", td, import_module=vimp)
        # the first fallback is not needed (its primary resolves); the second is (its primary is missing too)
        self.assertEqual(len(missing), 1, missing)
        self.assertIn("x.py:8", missing[0])
        self.assertTrue(any("x.py:4" in g and "fallback" in g for g in guarded), guarded)
        self.assertTrue(any("x.py:6" in g for g in guarded), guarded)

    def test_undeclared_imports_rule(self):
        """A name import is declared by itself, by a declared dotted path through it, or (a submodule) by its own
        module key; anything else is reported."""
        src = ("VLLM_READS = {'vllm.a': ['Cls.attr', ('new', 'vllm.b:old')], 'vllm.a.sub': ['x']}\n"
               "from vllm.a import Cls\n"
               "from vllm.a import new\n"
               "from vllm.b import old\n"
               "from vllm.a import sub\n"
               "from vllm.a import other\n"
               "import vllm.a\n"
               "import vllm.c\n"
               "try:\n"
               "    from vllm.a import Cls\n"
               "except ImportError:\n"
               "    from vllm.d import fallback\n")
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "frameworks.py"), "w") as fh:
                fh.write(src)
            got = FR.undeclared_imports("vllm", td)
        self.assertEqual(got, ["frameworks.py:6 vllm.a:other", "frameworks.py:8 vllm.c",
                               "frameworks.py:12 vllm.d:fallback"])


class DeclaredTest(unittest.TestCase):
    def test_every_reader_declares(self):
        _, per_file = FR.declared("vllm", _SCRIPTS)
        self.assertEqual(sorted(per_file), sorted(FR.READERS["vllm"]))
        for f in FR.READERS["vllm"]:
            if f == "synth_ref.py":      # reads vLLM only through cases_vllm / layer_capture / prefix_live
                continue
            self.assertTrue(per_file[f], f"{f} declares no VLLM_READS")

    def test_entries_are_well_formed(self):
        reads, _ = FR.declared("vllm", _SCRIPTS)
        for m, entries in reads.items():
            self.assertTrue(m.split(".")[0] == "vllm", m)
            for e in entries:
                if isinstance(e, tuple):
                    self.assertGreaterEqual(len(e), 2, (m, e))
                    named = e[:-1] if e[-1] is None else e      # a trailing None marks an optional probe
                    self.assertTrue(named and all(isinstance(a, str) and a for a in named), (m, e))
                else:
                    self.assertIsInstance(e, str, (m, e))

    def test_every_unguarded_import_is_declared_in_its_file(self):
        self.assertEqual(FR.undeclared_imports("vllm", _SCRIPTS), [])

    def test_the_kv_cache_api_shims_are_alternatives(self):
        _, per_file = FR.declared("vllm", _SCRIPTS)
        kv = per_file["layer_capture.py"]
        self.assertIn(("get_kv_cache_layer_configs", "get_kv_cache_spec"), kv["vllm.v1.worker.gpu.attn_utils"])
        self.assertIn(("Attention.get_kv_cache_config", "Attention.get_kv_cache_spec"),
                      kv["vllm.model_executor.layers.attention"])
        old = FR.oldest(kv)
        self.assertIn("get_kv_cache_spec", old["vllm.v1.worker.gpu.attn_utils"])
        self.assertIn("customize_attention_spec", old["vllm.v1.worker.gpu.attn_utils"])

    def test_adapter_conventions_declared(self):
        _, per_file = FR.declared("vllm", _SCRIPTS)
        fw = per_file["frameworks.py"]
        self.assertIn("ForwardContext.attn_metadata", fw["vllm.forward_context"])
        self.assertIn("get_forward_context", fw["vllm.forward_context"])

    def test_sparse_names_included(self):
        reads, _ = FR.declared("vllm", _SCRIPTS)
        self.assertIn("vllm.v1.attention.ops.rocm_aiter_mla_sparse", reads)

    def test_sglang_lists_are_collected_too(self):
        reads, _ = FR.declared("sglang", _SCRIPTS)
        self.assertIn("ServerArgs.add_cli_args", reads["sglang.srt.server_args"])

    def test_every_unguarded_sglang_import_is_declared_in_its_file(self):
        """The SGLang side of the same rule (static: no sglang needed), so SGLANG_READS cannot drift silently."""
        self.assertEqual(FR.undeclared_imports("sglang", _SCRIPTS), [])

    def test_the_flexible_argument_parser_fallback_is_an_alternative(self):
        _, per_file = FR.declared("vllm", _SCRIPTS)
        self.assertIn(("FlexibleArgumentParser", "vllm.utils:FlexibleArgumentParser"),
                      per_file["freeze_layer.py"]["vllm.utils.argparse_utils"])


@unittest.skipUnless(HAVE_VLLM, "vllm not installed here (run in mk-vllm-001 / the vLLM image)")
class VllmReadsTest(unittest.TestCase):
    def setUp(self):
        # Scoped: the importers below must see no GPU, but the empty value must not outlive the
        # test (spawned GPU tests later in the same process would inherit it).
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "")

    def test_every_declared_name_resolves(self):
        reads, _ = FR.declared("vllm", _SCRIPTS)
        self.assertEqual(FR.resolve(reads), [])

    def test_every_unguarded_import_resolves(self):
        missing, _guarded = FR.imports_missing("vllm", _SCRIPTS)
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
