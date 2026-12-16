"""CPU tests of the framework dispatch (frameworks.py and the scripts that branch on it).

vLLM stays the default everywhere and its outputs are unchanged; SGLang is reached only through an explicit
framework name (meta.framework.name, a freeze spec, or --framework)."""

import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import frameworks as FW  # noqa: E402
import freeze_layer as FL  # noqa: E402
import task_scaffold as TS  # noqa: E402
import verify_freeze as VF  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class RegistryTest(unittest.TestCase):
    def test_default_and_unknown(self):
        self.assertIs(FW.get(None), FW.VLLM)
        self.assertIs(FW.get(""), FW.VLLM)
        self.assertIs(FW.get("SGLang"), FW.SGLANG)
        with self.assertRaises(SystemExit):
            FW.get("tgi")

    def test_name_of_precedence(self):
        self.assertEqual(FW.name_of({}), "vllm")                      # every pre-registry task
        self.assertEqual(FW.name_of({"regime": {"framework": "sglang"}}), "sglang")
        self.assertEqual(FW.name_of({"framework": {"name": "sglang"}, "regime": {"framework": "vllm"}}), "sglang")
        self.assertEqual(FW.name_of(None, {"framework": {"name": "sglang", "commit": "x"}}), "sglang")
        self.assertEqual(FW.name_of({"framework": {}}, default="x"), "x")

    def test_vllm_entry_is_the_old_behaviour(self):
        self.assertEqual(FW.VLLM.own_files, TS.OWN_FILES)
        self.assertEqual(FW.VLLM.cases_module, "cases_vllm")
        self.assertEqual(FW.VLLM.control_bodies, {})
        self.assertEqual(FW.VLLM.v_scale_suffixes, ("._v_scale",))
        # SGLang vendors the vLLM files too (cases_sglang reuses them, unchanged) plus its own two
        self.assertEqual(FW.SGLANG.own_files[:len(TS.OWN_FILES)], TS.OWN_FILES)
        self.assertEqual(set(FW.SGLANG.own_files) - set(TS.OWN_FILES), {"cases_sglang.py", "layer_capture_sglang.py"})

    def test_of_task(self):
        d = tempfile.mkdtemp()
        try:
            self.assertIs(FW.of_task(d), FW.VLLM)
            with open(os.path.join(d, "freeze_spec.json"), "w") as fh:
                json.dump({"framework": {"name": "sglang"}}, fh)
            self.assertIs(FW.of_task(d), FW.SGLANG)
            with open(os.path.join(d, "meta.json"), "w") as fh:
                json.dump({"framework": {"name": "vllm"}}, fh)
            self.assertIs(FW.of_task(d), FW.VLLM)                       # meta wins over the spec
        finally:
            shutil.rmtree(d)

    def test_lite_prefix_only(self):
        lp = {"ut_mode": "lite", "input_source": "prefix"}
        FW.require_lite_prefix(lp)
        for bad in ({}, {"ut_mode": "dump"}, {"ut_mode": "lite"}, {"ut_mode": "lite", "input_source": "capture"}):
            with self.assertRaises(ValueError) as cm:
                FW.require_lite_prefix(bad)
            self.assertIn("monokernel_workflow_ut-lite", str(cm.exception))
        self.assertEqual(FW.lite_files(lp), ("synth_ref.py", "prefix_live.py", "prune_checkpoint.py"))
        self.assertEqual(FW.lite_files(dict(lp, framework={"name": "sglang"})),
                         ("synth_ref.py", "prefix_live.py", "prune_checkpoint.py", "prefix_live_sglang.py"))
        with self.assertRaises(ValueError):
            FW.lite_files("dump")

    def test_backend_root(self):
        self.assertEqual(FW.backend_root("/k", "sglang"), "/k/backends/sglang")
        self.assertEqual(FW.backend_root("/k", None), "/k/backends/vllm")


class ServeCommandTest(unittest.TestCase):
    FLAGS = ["--tp", "4", "--trust-remote-code", "--context-length", "140000", "--kv-cache-dtype", "fp8_e4m3",
             "--attention-backend", "triton", "--port", "30000", "--host", "0.0.0.0"]

    def setUp(self):
        # these cases pin the launcher that still accepts --disable-cuda-graph (the detection itself:
        # SglangEagerFlagsTest), so they hold in an image with a newer SGLang installed too
        p = mock.patch.object(FW, "sglang_eager_flags", return_value=["--disable-cuda-graph"])
        p.start()
        self.addCleanup(p.stop)

    def test_sglang_capture_server(self):
        cmd = FW.sglang_serve_command("/m", 4, 8123, self.FLAGS, 131336, python="py")
        self.assertEqual(cmd[:5], ["py", "-m", "sglang.launch_server", "--model-path", "/m"])
        self.assertIn("--disable-cuda-graph", cmd)
        self.assertNotIn("--enforce-eager", cmd)
        self.assertNotIn("--tp-size", cmd)                               # the deployed --tp stays
        self.assertEqual(cmd.count("--context-length"), 1)               # the deployed one, not ours
        self.assertEqual(cmd[cmd.index("--port") + 1], "8123")
        self.assertEqual(cmd.count("--port"), 1)
        self.assertEqual(cmd.count("--host"), 1)
        self.assertEqual(cmd[cmd.index("--served-model-name") + 1], "mk_capture")

    def test_sglang_defaults_added(self):
        cmd = FW.sglang_serve_command("/m", 2, 1, ["--disable-cuda-graph"], 4096)
        self.assertEqual(cmd[cmd.index("--tp-size") + 1], "2")
        self.assertEqual(cmd[cmd.index("--context-length") + 1], "4096")
        self.assertEqual(cmd.count("--disable-cuda-graph"), 1)

    def test_serve_cmd_flags(self):
        self.assertEqual(FW.serve_cmd_flags(["vllm", "serve", "/m", "--a", "1"], "vllm"), ["--a", "1"])
        cmd = FW.sglang_serve_command("/m", 4, 1, ["--attention-backend", "triton"], 10)
        self.assertEqual(FW.serve_cmd_flags(cmd, "sglang")[:2], ["--tp-size", "4"])
        self.assertIn("--attention-backend", FW.serve_cmd_flags(cmd, "sglang"))

    def test_vllm_serve_command_unchanged(self):
        cmd = FW.serve_command("/m", 4, 8000, ["--kv-cache-dtype", "fp8"], 2048)
        self.assertEqual(cmd[:3], ["vllm", "serve", "/m"])
        self.assertIn("--enforce-eager", cmd)


class _DeprecatedRemoved:
    """argparse action factory of a removed flag: registered only to stop the launch (SGLang 1.0 style)."""

    @staticmethod
    def build():
        import argparse

        class Removed(argparse.Action):
            def __call__(self, parser, namespace, values, option_string=None):
                parser.error(f"{option_string} was removed in SGLang 1.0; use --disable-decode-cuda-graph "
                             "--disable-prefill-cuda-graph.")
        return Removed


def _fake_parser(legacy, phase):
    """A fake ``ServerArgs.add_cli_args`` parser: ``legacy`` in {"ok", "removed", None}, ``phase`` bool."""
    import argparse
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--model-path", required=True)
    p.add_argument("--tp-size", type=int, default=1)
    if legacy == "ok":
        p.add_argument("--disable-cuda-graph", action="store_true")
    elif legacy == "removed":
        p.add_argument("--disable-cuda-graph", action=_DeprecatedRemoved.build(), nargs="?",
                       default=argparse.SUPPRESS)
    if phase:
        p.add_argument("--disable-decode-cuda-graph", action="store_true")
        p.add_argument("--disable-prefill-cuda-graph", action="store_true")
        p.add_argument("--cuda-graph-backend-decode", choices=["full", "breakable", "disabled"])
    return p


class SglangEagerFlagsTest(unittest.TestCase):
    """The capture server's eager flags come from what the installed launcher accepts (feature detection)."""

    def test_old_launcher_keeps_the_legacy_flag(self):
        # older SGLang: --disable-cuda-graph accepted (even with the per-phase flags present): unchanged command
        self.assertEqual(FW.sglang_eager_flags(_fake_parser("ok", True)), ["--disable-cuda-graph"])
        self.assertEqual(FW.sglang_eager_flags(_fake_parser("ok", False)), ["--disable-cuda-graph"])

    def test_removed_legacy_flag_uses_the_per_phase_pair(self):
        self.assertEqual(FW.sglang_eager_flags(_fake_parser("removed", True)),
                         ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"])
        self.assertEqual(FW.sglang_eager_flags(_fake_parser(None, True)),
                         ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"])

    def test_neither_is_an_error(self):
        with self.assertRaises(RuntimeError):
            FW.sglang_eager_flags(_fake_parser("removed", False))

    def test_no_sglang_falls_back_to_the_legacy_flag(self):
        with mock.patch.object(FW, "_sgl_parser", side_effect=ImportError("no sglang")):
            self.assertEqual(FW.sglang_eager_flags(), ["--disable-cuda-graph"])

    def test_detection_prints_nothing(self):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            FW.sglang_eager_flags(_fake_parser("removed", True))
        self.assertEqual(err.getvalue(), "")

    def test_capture_command_with_the_per_phase_pair(self):
        flags = ["--tp", "4", "--disable-cuda-graph", "--cuda-graph-backend-decode", "full",
                 "--cuda-graph-backend-prefill=full", "--attention-backend", "triton"]
        with mock.patch.object(FW, "_sgl_parser", return_value=_fake_parser("removed", True)):
            cmd = FW.sglang_serve_command("/m", 4, 1, flags, 4096)
        self.assertNotIn("--disable-cuda-graph", cmd)                  # the removed flag would stop the launch
        self.assertEqual(cmd.count("--disable-decode-cuda-graph"), 1)
        self.assertEqual(cmd.count("--disable-prefill-cuda-graph"), 1)
        self.assertNotIn("--cuda-graph-backend-decode", cmd)            # a selector would win over the off-switch
        self.assertFalse(any(a.startswith("--cuda-graph-backend-prefill") for a in cmd))
        self.assertNotIn("full", cmd)
        self.assertEqual(cmd[cmd.index("--attention-backend") + 1], "triton")

    def test_explicit_eager_flags_win(self):
        cmd = FW.sglang_serve_command("/m", 4, 1, ["--disable-decode-cuda-graph"], 10,
                                      eager_flags=["--disable-cuda-graph"])
        self.assertEqual(cmd.count("--disable-cuda-graph"), 1)
        self.assertNotIn("--disable-decode-cuda-graph", cmd)

    def test_old_launcher_command_is_unchanged(self):
        flags = ["--tp", "4", "--kv-cache-dtype", "fp8_e4m3", "--attention-backend", "triton"]
        with mock.patch.object(FW, "_sgl_parser", return_value=_fake_parser("ok", True)):
            cmd = FW.sglang_serve_command("/m", 4, 0, flags, 131336, python="py")
        self.assertEqual(cmd, ["py", "-m", "sglang.launch_server", "--model-path", "/m", "--host", "127.0.0.1",
                               "--port", "0", "--served-model-name", "mk_capture", "--disable-cuda-graph",
                               "--context-length", "131336"] + flags)

    def test_decode_eager_understands_every_switch(self):
        self.assertFalse(FW.sglang_decode_eager({}))
        self.assertTrue(FW.sglang_decode_eager({"disable_cuda_graph": True}))
        self.assertTrue(FW.sglang_decode_eager({"disable_decode_cuda_graph": True}))
        self.assertTrue(FW.sglang_decode_eager({"cuda_graph_backend_decode": "disabled"}))
        self.assertFalse(FW.sglang_decode_eager({"disable_prefill_cuda_graph": True}))   # decode still graphed
        self.assertFalse(FW.sglang_decode_eager({"cuda_graph_backend_decode": "full"}))
        # SGLang's precedence: selector over the off-switches, explicit cuda_graph_config over everything
        self.assertFalse(FW.sglang_decode_eager({"disable_decode_cuda_graph": True, "cuda_graph_backend_decode": "full"}))
        self.assertFalse(FW.sglang_decode_eager({"disable_cuda_graph": True, "cuda_graph_backend_decode": "full"}))
        self.assertTrue(FW.sglang_decode_eager({"cuda_graph_config": {"decode": {"backend": "disabled"}}}))
        self.assertTrue(FW.sglang_decode_eager({"cuda_graph_config": '{"decode": {"backend": "disabled"}}'}))
        self.assertFalse(FW.sglang_decode_eager({"disable_decode_cuda_graph": True,
                                                 "cuda_graph_config": {"decode": {"backend": "full"}}}))
        self.assertTrue(FW.sglang_decode_eager({"cuda_graph_backend_decode": "full",
                                                "cuda_graph_config": {"decode": {"backend": "disabled"}}}))
        self.assertTrue(FW.sglang_decode_eager({"disable_decode_cuda_graph": True,
                                                "cuda_graph_config": {"prefill": {"backend": "full"}}}))

    def test_deployed_regime_eager_from_the_per_phase_flag(self):
        def fake(argv, model):
            eng = {}
            if "--disable-decode-cuda-graph" in argv:
                eng["disable_decode_cuda_graph"] = True
            if "--disable-cuda-graph" in argv:
                eng["disable_cuda_graph"] = True
            return eng, []
        with mock.patch.object(FW, "sglang_engine_kwargs", side_effect=fake):
            for flags, eager in ((["--disable-decode-cuda-graph"], True), (["--disable-cuda-graph"], True), ([], False)):
                reg = FW.sglang_deployed_regime(flags, {}, "/m", 4)
                self.assertEqual((reg["enforce_eager"], reg["cuda_graph"]), (eager, not eager), flags)
                self.assertEqual("cuda_graph_mode" in reg, not eager)


def _fake_tree():
    """A scripts dir / e2e dir pair holding stub harness files (no runtime)."""
    root = tempfile.mkdtemp()
    here, e2e = os.path.join(root, "scripts"), os.path.join(root, "e2e")
    os.makedirs(here)
    os.makedirs(e2e)
    for f in TS.ALL_OWN_FILES + TS.LITE_FILES + TS.PREFIX_FILES + TS.SGLANG_PREFIX_FILES:
        with open(os.path.join(here, f), "w") as fh:
            fh.write(f"# {f}\n")
    for f in TS.E2E_FILES:
        with open(os.path.join(e2e, f), "w") as fh:
            fh.write(f"# {f}\n")
    return root, here, e2e


class VendorTest(unittest.TestCase):
    def setUp(self):
        self.root, here, e2e = _fake_tree()
        self._saved = (TS._HERE, TS._E2E)
        TS._HERE, TS._E2E = here, e2e

    def tearDown(self):
        TS._HERE, TS._E2E = self._saved
        shutil.rmtree(self.root)

    def test_vllm_vendor_list_unchanged(self):
        t = os.path.join(self.root, "t")
        TS.vendor(t, runtime=False)
        got = sorted(f for f in os.listdir(t) if f.endswith(".py"))
        self.assertEqual(got, sorted(TS.E2E_FILES + TS.OWN_FILES + ("unittest.py",)))

    def test_sglang_vendor_adds_its_files(self):
        t = os.path.join(self.root, "t")
        TS.vendor(t, runtime=False, framework="sglang")
        got = sorted(f for f in os.listdir(t) if f.endswith(".py"))
        self.assertEqual(got, sorted(TS.E2E_FILES + FW.SGLANG.own_files + ("unittest.py",)))

    def test_lite_vendor_and_dump_refused(self):
        t = os.path.join(self.root, "t")
        TS.vendor(t, runtime=False, framework="sglang", ut_mode="lite")
        got = sorted(f for f in os.listdir(t) if f.endswith(".py"))
        self.assertEqual(got, sorted(TS.E2E_FILES + FW.SGLANG.own_files + FW.lite_files("lite", framework="sglang")
                                     + ("unittest.py",)))
        for kw in ({"ut_mode": "dump"}, {"ut_mode": "lite", "input_source": "capture"}):
            with self.assertRaises(ValueError):
                TS.vendor(os.path.join(self.root, "d"), runtime=False, **kw)
        with self.assertRaises(SystemExit) as cm:
            TS.main(["vendor", "--task", os.path.join(self.root, "d"), "--no-runtime", "--ut-mode", "dump"])
        self.assertIn("monokernel_workflow_ut-lite", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.root, "d")))

    def test_cli_framework_flag(self):
        t = os.path.join(self.root, "t")
        TS.main(["vendor", "--task", t, "--no-runtime", "--framework", "sglang"])
        self.assertTrue(os.path.isfile(os.path.join(t, "cases_sglang.py")))


class VerifyCanonicalTest(unittest.TestCase):
    def test_vllm_canonical_is_the_old_dict(self):
        # the old dict + the framework shims (fw_port B: vendored, pinned and byte-checked in every task)
        shims = {f: os.path.join(VF._HERE, f) for f in FW.SHIM_FILES}
        lite = {f: os.path.join(VF._HERE, f) for f in FW.LITE_OWN_FILES + FW.PREFIX_OWN_FILES}
        self.assertEqual(VF.canonical({}), dict(VF.CANONICAL, **shims, **lite))
        self.assertEqual(VF.canonical({"framework": {"name": "vllm"}}), dict(VF.CANONICAL, **shims, **lite))
        self.assertEqual(VF.required_pins({}), VF.REQUIRED_PINS[:len(VF.CANONICAL)] + tuple(shims) + tuple(lite)
                         + VF.REQUIRED_PINS[len(VF.CANONICAL):] + ("ut_manifest.json", "facts"))
        self.assertEqual(TS.SHIM_FILES, FW.SHIM_FILES)
        self.assertEqual(FW.VLLM.own_files[-len(FW.SHIM_FILES):], FW.SHIM_FILES)
        self.assertEqual((FW.VLLM.shim_module, FW.SGLANG.shim_module), ("fw_vllm", "fw_sglang"))

    def test_sglang_canonical(self):
        c = VF.canonical({"framework": {"name": "sglang"}})
        self.assertEqual(set(c) - set(VF.canonical({})), {"cases_sglang.py", "layer_capture_sglang.py",
                                                          "prefix_live_sglang.py"})
        self.assertIn("cases_sglang.py", VF.required_pins({"framework": {"name": "sglang"}}))

    def test_sglang_task_missing_its_harness(self):
        d = tempfile.mkdtemp()
        try:
            rep = VF.Report()
            VF.check_harness(d, rep, {"framework": {"name": "sglang"}})
            self.assertTrue(any("cases_sglang.py missing" in e for e in rep.errors), rep.errors)
            rep = VF.Report()
            VF.check_harness(d, rep, {})
            # fw_sglang.py is a shim every task vendors (fw_port B); the SGLang layer harness is not
            self.assertFalse(any("sglang" in e.replace("fw_sglang.py", "") for e in rep.errors), rep.errors)
        finally:
            shutil.rmtree(d)


class FreezeGeneratorsTest(unittest.TestCase):
    def test_render_cases_module(self):
        spec = {"kind": "k", "target": "m:L", "prefix": "model.layers.5", "contexts": [1024], "widths": [1]}
        v, s = FL.render_cases(spec), FL.render_cases(spec, cases_module="cases_sglang")
        self.assertIn('"cases_vllm.py"', v)
        self.assertNotIn("cases_sglang", v)
        self.assertIn('os.path.join(_D, "cases_sglang.py")', s)
        self.assertEqual(v.replace("cases_vllm", "cases_sglang"), s)    # the only difference

    def test_render_control_bodies(self):
        v = FL.render_control("m:L", "x", "skip_all_reduce", "bug")
        self.assertIn("from vllm.distributed import parallel_state", v)
        s = FL.render_control("m:L", "x", "skip_all_reduce", "bug", bodies=FW.SGLANG.control_bodies)
        self.assertIn("from sglang.srt.distributed import parallel_state", s)
        compile(s, "control.py", "exec")
        compile(FL.render_control("m:L", "x", "kv_scale", "bug", "self_attn.attn", 1.5,
                                  bodies=FW.SGLANG.control_bodies), "c.py", "exec")

    @unittest.skipIf(torch is None, "needs torch")
    def test_sglang_kv_scale_body_perturbs_and_restores(self):
        src = FL.render_control("fake_sgl_mod:Layer", "wrong_v_scale", "kv_scale", "bug", "attn", 1.5,
                                bodies=FW.SGLANG.control_bodies)
        mod = types.ModuleType("fake_sgl_mod")

        class Layer:
            def __init__(self):
                self.attn = types.SimpleNamespace(v_scale=torch.tensor(1.0), v_scale_float=1.0)

            def forward(self):
                return float(self.attn.v_scale), self.attn.v_scale_float
        mod.Layer = Layer
        sys.modules["fake_sgl_mod"] = mod
        try:
            ns = {}
            exec(compile(src, "ctl.py", "exec"), ns)
            layer = ns["MkLayer"]()
            self.assertEqual(layer.forward(), (1.5, 1.5))
            self.assertEqual((float(layer.attn.v_scale), layer.attn.v_scale_float), (1.0, 1.0))
        finally:
            del sys.modules["fake_sgl_mod"]

    def test_plan_controls_reads_the_stride_index(self):
        loaded = {"params": {"input_layernorm.weight": [[4096], "bfloat16", [1]],
                             "post_attention_layernorm.weight": [[4096], "bfloat16", [1]],
                             "mlp.gate.weight": [[256, 4096], "bfloat16", [4096, 1]],
                             "self_attn.attn.v_scale": [[], "float32", []]},
                  "buffers": {}}
        plan = FL.plan_controls(loaded, "fp8_e4m3", 4, True, v_scale_suffixes=FW.SGLANG.v_scale_suffixes)
        self.assertEqual(set(plan), {"skip_all_reduce", "scale_input_layernorm", "scale_post_attention_layernorm",
                                     "wrong_experts", "wrong_v_scale"})
        self.assertEqual(plan["wrong_v_scale"]["path"], "self_attn.attn")
        # vLLM selector: no "._v_scale" anywhere -> no wrong_v_scale
        self.assertNotIn("wrong_v_scale", FL.plan_controls(loaded, "fp8", 4, True))

    def test_router_spec_reads_the_stride_index(self):
        loaded = {"params": {"mlp.gate.weight": [[256, 4096], "bfloat16", [4096, 1]],
                             "mlp.gate.e_score_correction_bias": [[256], "float32", [1]]}}
        r = FL.router_spec(loaded, {"num_experts_per_tok": 8, "scoring_func": "sigmoid"}, 4096)
        self.assertEqual((r["module"], r["bias"], r["topk"]), ("mlp.gate", "mlp.gate.e_score_correction_bias", 8))

    def test_compare_spec_takes_the_normalized_names(self):
        if torch is None:
            self.skipTest("needs torch")
        h = torch.zeros(1, 8, dtype=torch.bfloat16)
        steps = [{"args": [torch.zeros(1, dtype=torch.int64), h, h], "out": (h, h)}]

        class L:
            def forward(self, positions, hidden_states, forward_batch):
                pass
        self.assertNotEqual((FL.compare_spec("/t", L, steps, {}, {}) or {}).get("form"), "decoder_residual")
        spec = FL.compare_spec("/t", L, steps, {}, {}, names=["positions", "hidden_states", "residual"])
        self.assertEqual((spec["form"], spec["hidden_arg"], spec["residual_arg"]), ("decoder_residual", 1, 2))


class CollectFrameworkTest(unittest.TestCase):
    def test_collect_refuses_another_framework(self):
        ev = tempfile.mkdtemp()
        try:
            task = os.path.join(ev, "layers", "k_task")
            os.makedirs(task)
            FL._write_json(os.path.join(task, "meta.json"), {"framework": {"name": "vllm"}, "ut_mode": "lite",
                                                             "input_source": "prefix"})
            FL._write_json(os.path.join(task, "freeze_result.json"),
                           {"layers": [{"layer_kind": "k", "smoke": "pass"}], "framework": {"name": "vllm"}})
            FL._write_json(os.path.join(task, "freeze_status.json"), {s: {"ok": True} for s in FL.STEPS})
            FL._write_json(os.path.join(ev, "plan_draft.json"), {"device": {"gfx": "gfx942"}})
            self.assertEqual(FL.collect(ev)["smoke"], "pass")
            self.assertEqual(FL.collect(ev, want_framework="vllm")["smoke"], "pass")
            r = FL.collect(ev, want_framework="sglang")
            self.assertEqual(r["smoke"], "fail")
            self.assertIn("frozen on vllm", r["notes"])
        finally:
            shutil.rmtree(ev)


class StageCasesDispatchTest(unittest.TestCase):
    def setUp(self):
        import stage_cases as SC
        self.SC = SC

    def test_vllm_class(self):
        self.assertIs(self.SC.stage_cases_class("vllm"), self.SC.StageCases)
        self.assertIs(self.SC.stage_cases_class(None), self.SC.StageCases)

    def test_stage_context_hook(self):
        sc = self.SC.StageCases.__new__(self.SC.StageCases)
        seen = []
        sc.env = types.SimpleNamespace(stage_context=lambda kv, inputs: seen.append((kv, inputs)) or "CTX")
        self.assertEqual(sc._ctx("KV", {"x": 1}), "CTX")
        self.assertEqual(seen, [("KV", {"x": 1})])

    @unittest.skipIf(torch is None, "needs torch")
    def test_kvslot_split(self):
        lay = {"kv_fmt": "fp8_e4m3fnuz", "kv_heads": 1, "qk": 4, "v": 2, "block_size": 1,
               "kv_strides": {"page": 4, "head": 4, "pos": 0, "v_offset": 0},
               "v_strides": {"page": 2, "head": 2, "pos": 0}}
        k = torch.arange(5 * 4, dtype=torch.uint8).view(5, 1, 4)
        v = (100 + torch.arange(5 * 2, dtype=torch.uint8)).view(5, 1, 2)
        ks = self.SC.KVSlotSplit((k, v), [3], lay, torch)
        self.assertEqual(int(ks.untouched()), 0)
        ks.reset()                                    # slot 3 poisoned (0x80 = fnuz NaN)
        self.assertTrue(bool(k[3].eq(0x80).all()) and bool(v[3].eq(0x80).all()))
        self.assertEqual(int(k[2, 0, 0]), 8)          # other rows untouched
        k[3].fill_(0x38)                              # a "write" of 1.0 (fnuz 0x40 = 1.0; 0x38 = 0.5)
        v[3].fill_(0x40)
        got = ks.read()
        self.assertEqual(tuple(got.shape), (1, 1, 6))
        self.assertEqual(got[0, 0, :4].tolist(), [0.5] * 4)
        self.assertEqual(got[0, 0, 4:].tolist(), [1.0] * 2)
        self.assertEqual(int(ks.untouched()), 0)
        v[0, 0, 0] = 7                                # a byte outside the slot
        self.assertEqual(int(ks.untouched()), 1)


class StageScaffoldDispatchTest(unittest.TestCase):
    def test_cases_src_substitution(self):
        import stage_scaffold as SS
        src = SS.CASES_SRC.format(sid="s", kind="k", spec="{}")
        self.assertIn("_C = sc.StageCases(_D, **SPEC)", src)


if __name__ == "__main__":
    unittest.main()
