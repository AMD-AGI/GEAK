"""CPU tests of fw_probe.py (static level), ut_contract.py and the shims' capability detectors (fw_port A/B).

Fake framework packages are written to a temp dir and put on sys.path, so every check runs without vLLM / SGLang.
"""

import json
import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import fw_probe as PR  # noqa: E402
import ut_contract as UC  # noqa: E402


def _write(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write(textwrap.dedent(text))
    return p


class _FakePkg(unittest.TestCase):
    """A fake framework package ``fakefw`` + a fake harness tree importing it."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.pkg = os.path.join(self.root, "pkgs")
        self.tree = os.path.join(self.root, "tree")
        os.makedirs(self.tree)
        _write(self.pkg, "fakefw/__init__.py", "")
        _write(self.pkg, "fakefw/api.py", """
            def build(cfg, layer_configs=None):
                return cfg
            def anything(**kw):
                return kw
            class Group:
                def make(self, vllm_config, device, kv_cache_group=None):
                    return 1
            """)
        _write(self.pkg, "fakefw/spawn.py", """
            import subprocess, sys
            CMD = [sys.executable, "-m", "fakefw.registry"]
            """)
        sys.path.insert(0, self.pkg)
        self.addCleanup(lambda: sys.path.remove(self.pkg))
        for m in [m for m in sys.modules if m.startswith("fakefw")]:
            del sys.modules[m]

    def tearDown(self):
        shutil.rmtree(self.root)


class CallKeywordsTest(_FakePkg):
    def test_keyword_the_installed_callable_does_not_take(self):
        _write(self.tree, "h.py", """
            from fakefw.api import build, anything, Group
            build(1, kv_cache_specs=[2])            # renamed parameter -> reported
            build(1, layer_configs=[2])             # fine
            anything(x=1)                           # **kw -> fine
            Group.make(None, vllm_config=1, device=2, kv_cache_group=3)   # fine
            Group.make(None, vllm_config=1, device=2, kernel_block_size=3)  # reported
            """)
        bad = PR.call_keywords(self.tree, "fakefw")
        self.assertEqual(sorted((b["call"], b["keyword"]) for b in bad),
                         [("fakefw.api:Group.make", "kernel_block_size"), ("fakefw.api:build", "kv_cache_specs")])
        self.assertEqual(bad[0]["file"], "h.py")

    def test_missing_names_are_left_to_the_inventory(self):
        _write(self.tree, "h.py", """
            from fakefw.api import gone
            gone(a=1)
            """)
        self.assertEqual(PR.call_keywords(self.tree, "fakefw"), [])


class SpawnTest(_FakePkg):
    def test_module_children_found(self):
        with mock.patch.dict(PR.PACKAGE, {"fake": "fakefw"}):
            hits = PR.spawns_module_children("fake")
        self.assertEqual(hits, ["fakefw/spawn.py"])

    def test_hazard_needs_shadow_spawn_and_no_safe_path(self):
        with mock.patch.dict(PR.PACKAGE, {"fake": "fakefw"}):
            rec = PR.process_section("fake", {"vendored_stems": ["unittest", "mp_harness"], "leg_env_safe_path": False})
            self.assertEqual([h["id"] for h in rec["hazards"]], ["cwd_shadows_stdlib"])
            self.assertEqual(rec["task_shadows_stdlib"], ["unittest"])
            rec = PR.process_section("fake", {"vendored_stems": ["unittest"], "leg_env_safe_path": True})
            self.assertEqual(rec["hazards"], [])
            rec = PR.process_section("fake", {"vendored_stems": ["mp_harness"], "leg_env_safe_path": False})
            self.assertEqual(rec["hazards"], [])


class VendoredStemsTest(unittest.TestCase):
    def test_this_tree_vendors_unittest(self):
        stems = PR._vendored_stems(_SCRIPTS)
        self.assertIn("unittest", stems)
        self.assertIn("mp_harness", stems)


class ServerArgsKeysTest(unittest.TestCase):
    def test_keywords_of_server_args_calls(self):
        d = tempfile.mkdtemp()
        try:
            _write(d, "cases_sglang.py", """
                def f(ServerArgs, kw):
                    return ServerArgs(**kw, disable_cuda_graph=True, model_path="x")
                """)
            keys = PR._server_args_keys(d)
            self.assertIn("disable_cuda_graph", keys)
            self.assertIn("tp_size", keys)                 # the fixed harness keys
        finally:
            shutil.rmtree(d)


class VerdictTest(unittest.TestCase):
    def test_block_inconclusive_degrade_ok(self):
        ok = {"inventory": {"missing": [], "imports_missing": []}, "capture_cli": {"ok": True}}
        self.assertEqual(PR.verdict(ok)["status"], "ok")
        r = dict(ok, inventory={"missing": ["m: import failed: RuntimeError: No gfx arch found in rocminfo output."],
                                "imports_missing": []})
        self.assertEqual(PR.verdict(r)["status"], "inconclusive")
        r = dict(ok, inventory={"missing": [], "imports_missing": ["x.py:1 a.b:c (no 'c')"]})
        v = PR.verdict(r)
        self.assertEqual(v["status"], "block")
        self.assertEqual(v["missing"], ["x.py:1 a.b:c (no 'c')"])
        r = dict(ok, capture_cli={"ok": False, "error": "the installed launcher rejects the capture command"})
        self.assertEqual(PR.verdict(r)["status"], "block")
        r = dict(ok, cli={"flags": {"--disable-cuda-graph": {"accepted": False, "message": "removed"}}})
        self.assertEqual(PR.verdict(r)["rejected_flags"], ["--disable-cuda-graph"])
        r = dict(ok, process={"hazards": [{"id": "cwd_shadows_stdlib"}]})
        self.assertEqual(PR.verdict(r)["status"], "degrade")
        r = dict(ok, capabilities={"kv_api": {"value": None, "evidence": "neither"}})
        self.assertEqual(PR.verdict(r)["unknown_interfaces"], ["kv_api"])
        r = dict(ok, config_fields={"harness_keys_missing": ["disable_cuda_graph"]})
        self.assertEqual(PR.verdict(r)["status"], "block")
        r = dict(ok, call_keywords=[{"keyword": "kv_cache_specs"}])
        self.assertEqual(PR.verdict(r)["status"], "block")


class UtContractTest(unittest.TestCase):
    def setUp(self):
        UC.reset()
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        UC.reset()
        shutil.rmtree(self.d)

    def test_evaluate_records_errors_as_unknown(self):
        def boom():
            raise ImportError("gone")
        got = UC.evaluate("s", {"a": lambda: ("x", "ev"), "b": boom, "c": lambda: True})
        self.assertEqual(got["a"], {"value": "x", "evidence": "ev"})
        self.assertIsNone(got["b"]["value"])
        self.assertIn("ImportError", got["b"]["evidence"])
        self.assertEqual(got["c"]["value"], True)

    def test_require(self):
        t = {"a": "x", "b": None}
        self.assertEqual(UC.require("s", t, "a", ("x", "y")), "x")
        with self.assertRaises(UC.UnknownInterface) as cm:
            UC.require("s", t, "b")
        self.assertIn("UNKNOWN_INTERFACE s:b", str(cm.exception))
        self.assertEqual(cm.exception.record()["cap"], "b")
        with self.assertRaises(UC.UnknownInterface):
            UC.require("s", t, "a", ("y",))

    def test_probe_json_must_agree(self):
        os.makedirs(os.path.join(self.d, "probe"))
        with open(os.path.join(self.d, "probe", "probe.json"), "w") as fh:
            json.dump({"capabilities": {"a": {"value": "x"}}}, fh)
        self.assertEqual(UC.caps("s", {"a": lambda: "x"}, task_dir=self.d), {"a": "x"})
        with self.assertRaises(UC.ProbeMismatch):
            UC.caps("s2", {"a": lambda: "y"}, task_dir=self.d)
        self.assertEqual(UC.caps("s3", {"a": lambda: "y"}, task_dir=os.path.join(self.d, "none")), {"a": "y"})


class ShimCapsTest(unittest.TestCase):
    """The detectors against fake module trees of both API generations (no vLLM / SGLang needed)."""

    def _fake_vllm(self, new):
        mods = {}

        def mod(name, **attrs):
            m = type(sys)(name)
            m.__dict__.update(attrs)
            mods[name] = m
            return m
        if new:
            mod("vllm.v1.worker.gpu.attn_utils", get_kv_cache_layer_configs=lambda c: {})

            class KVCacheGroup:
                __annotations__ = {"kv_cache_specs": dict, "manager_config": object}

            class Params:
                __annotations__ = {"sliding_window": int}

            class SlidingWindowManager:
                pass
            SlidingWindowManager.Params = Params
            mod("vllm.v1.kv_cache_interface", KVCacheGroup=KVCacheGroup)
            mod("vllm.v1.core.single_type_kv_cache_manager", SlidingWindowManager=SlidingWindowManager)

            def ggk(vllm_config, layer_configs):
                return []

            def rkl(vllm_config, layouts, layer_configs):
                return None
            mod("vllm.v1.worker.utils", customize_attention_spec=lambda b, s, n: s)
        else:
            mod("vllm.v1.worker.gpu.attn_utils", get_kv_cache_spec=lambda c: {}, customize_attention_spec=lambda b, s: s)

            class KVCacheGroupSpec:
                __annotations__ = {"layer_names": list, "kv_cache_spec": object}

            class SlidingWindowSpec:
                pass
            mod("vllm.v1.kv_cache_interface", KVCacheGroupSpec=KVCacheGroupSpec, SlidingWindowSpec=SlidingWindowSpec)

            def ggk(vllm_config, kv_cache_specs):
                return []

            def rkl(vllm_config, layouts, kv_cache_specs):
                return None
            mod("vllm.v1.worker.utils")
        mod("vllm.v1.core.kv_cache_planning", get_global_kv_cache_groups=ggk)
        mod("vllm.v1.attention.backends.utils", resolve_kv_cache_layout=rkl)
        return mods

    def test_vllm_new_and_old(self):
        import fw_vllm as V
        for new, want in ((True, {"kv_api": "layer_configs", "group_specs": "specs_dict",
                                  "global_groups_arg": "layer_configs", "resolve_layout_arg": "layer_configs",
                                  "window_source": "manager_params", "customize_spec": "worker_utils"}),
                          (False, {"kv_api": "spec", "group_specs": "single_spec", "global_groups_arg": "kv_cache_specs",
                                   "resolve_layout_arg": "kv_cache_specs", "window_source": "spec",
                                   "customize_spec": "attn_utils"})):
            mods = self._fake_vllm(new)
            with mock.patch.object(V, "_mod", side_effect=lambda n: mods[n]):
                got = UC.evaluate("fw_vllm", {k: V.CAPS[k] for k in want})
            self.assertEqual({k: v["value"] for k, v in got.items()}, want, new)

    def test_vllm_unknown(self):
        import fw_vllm as V
        m = type(sys)("x")
        with mock.patch.object(V, "_mod", return_value=m):
            self.assertIsNone(V.cap_kv_api()[0])
            self.assertIsNone(V.cap_group_specs()[0])

    def test_sglang_eager_flags_by_parser(self):
        import argparse
        import fw_sglang as S

        class Removed(argparse.Action):
            def __call__(self, parser, ns, values, option_string=None):
                parser.error("--disable-cuda-graph was removed")

        def parser(legacy, removed):
            p = argparse.ArgumentParser(add_help=False)
            p.add_argument("--model-path")
            if legacy:
                p.add_argument("--disable-cuda-graph", action="store_true")
            if removed:
                p.add_argument("--disable-cuda-graph", nargs=0, action=Removed)
                p.add_argument("--disable-decode-cuda-graph", action="store_true")
                p.add_argument("--disable-prefill-cuda-graph", action="store_true")
            return p
        self.assertEqual(S.cap_eager_flags(parser(True, False))[0], "legacy")
        self.assertEqual(S.cap_eager_flags(parser(False, True))[0], "per_phase")
        self.assertIsNone(S.cap_eager_flags(parser(False, False))[0])

    def test_sglang_server_args_fields(self):
        import dataclasses
        import fw_sglang as S

        @dataclasses.dataclass
        class DC:
            disable_cuda_graph: bool = False

        class Struct:
            __struct_fields__ = ("disable_decode_cuda_graph", "disable_prefill_cuda_graph")
        self.assertEqual(S.server_args_fields(DC), ("dataclass", ["disable_cuda_graph"]))
        self.assertEqual(S.server_args_fields(Struct)[0], "struct")
        self.assertEqual(S.server_args_fields(object), (None, None))


if __name__ == "__main__":
    unittest.main()


class DecodeComposeTest(unittest.TestCase):
    """fw_probe_decode.compose on a synthetic captured task (no GPU)."""

    def test_compose_from_facts(self):
        import fw_probe_decode as PD
        d = tempfile.mkdtemp()
        try:
            task = os.path.join(d, "eval", "layers", "M_k_tp4_task")
            for rel, obj in {
                "facts/layer.json": {"layer": "m:L", "call_names": ["positions", "x"], "args": [{"shape": [1], "dtype": "i64"}]},
                "facts/kv.json": {"multi_cache": False, "caches": [{"key": "a", "window": None, "value_profile": {"rms": 1},
                                                                    "spec": "S(...)", "block_size": 64}]},
                "facts/steps.json": {"n_steps": 2, "steps": [{"width": 1, "bucket": 1024, "seq_lens": [5]},
                                                             {"width": 1, "bucket": 20480}]},
                "facts/framework.json": {"name": "vllm"},
                "layer_weights/rank0.json": {"layer_class": "m:L", "params": {"w": [[2, 3], "bf16"]},
                                             "deep": {"e|w13_weight_triton.storage.data": {"shape": [4], "dtype": "u8"}}},
                "layer_weights/rank1.json": {},
            }.items():
                p = os.path.join(task, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w") as fh:
                    json.dump(obj, fh)
            dec = PD.compose(task)
            self.assertTrue(dec["ok"])
            self.assertEqual(dec["layer"]["call_names"], ["positions", "x"])
            self.assertNotIn("value_profile", dec["kv"]["caches"][0])
            self.assertNotIn("spec", dec["kv"]["caches"][0])
            self.assertEqual(dec["steps"]["buckets"], [1024, 20480])
            self.assertEqual(dec["tp"]["ranks_recorded"], 2)
            self.assertEqual(dec["weights"]["params"]["w"], {"shape": [2, 3], "dtype": "bf16"})
            self.assertIn("e|w13_weight_triton.storage.data", dec["weights"]["deep"])
            out = os.path.join(d, "probe.json")
            with open(out, "w") as fh:
                json.dump({"schema": "mk.probe/1", "level": "static", "verdict": {"status": "ok"}}, fh)
            rec = PD.merge_into(out, dec)
            self.assertEqual(rec["level"], "static+decode")
            self.assertEqual(rec["verdict"], {"status": "ok"})
            self.assertFalse(PD.compose(os.path.join(d, "none"))["ok"])
        finally:
            shutil.rmtree(d)


class EnvReportNamesTest(unittest.TestCase):
    """probe.json records what framework_compat's env_report.json (U3.3) also reports under the env_report names,
    with the same JSON types and the same backend domain (DESIGN.md §1.3)."""

    def test_detected_gets_the_env_report_names(self):
        import framework_compat as FC
        det = {"name": "vllm", "version": "0.32.1rc1+g0c030ba9", "image_digest": "sha256:ab", "src_commit": "f09d",
               "src_commit_source": "x", "packages": {}, "python": "3.12.3"}
        got = PR.env_report_detected(det, hip="7.2.53211", flydsl="0.1.3")
        self.assertEqual(got, {"backend": "vllm", "backend_version": det["version"],
                               "framework_version": det["version"], "rocm_version": "7.2", "flydsl_version": "0.1.3"})
        self.assertEqual(PR.env_report_detected({}, None, None)["rocm_version"], "")
        merged = dict(det, **got)
        types = dict(FC.E2E_FIELDS, **FC.MK_FIELDS)
        for k in ("backend", "backend_version", "framework_version", "rocm_version", "flydsl_version",
                  "image_digest", "src_commit", "src_commit_source", "packages", "python"):
            self.assertIn(k, types, k)
            self.assertIsInstance(merged[k], types[k], k)

    def test_backends_in_the_env_report_form(self):
        import framework_compat as FC
        self.assertEqual(PR.ENV_BACKENDS, FC.OPTIONAL_BACKENDS)
        be = {"aiter": {"ok": True}, "triton": {"ok": False, "error": "ImportError: x"},
              "flydsl": {"ok": True, "available": False}}
        avail, absent = PR.env_report_backends(be, which=lambda exe: "/usr/bin/ckProfiler" if exe == "ckProfiler"
                                               else None)
        self.assertEqual(avail, ["aiter", "ck"])
        self.assertEqual(sorted(absent), ["flydsl", "hipblaslt", "triton"])
        for b, rec in absent.items():
            self.assertEqual(sorted(rec), ["mandated_by", "probe", "remedy"])
            self.assertEqual(rec["remedy"], FC.REMEDY[b])
        # flydsl means aiter's FlyDSL wrapper (the e2e meaning), not the top-level package import
        self.assertIn("is_flydsl_available", absent["flydsl"]["probe"])
        self.assertIsInstance(avail, FC.E2E_FIELDS["available_backends"])
        self.assertIsInstance(absent, FC.E2E_FIELDS["absent_backends"])
