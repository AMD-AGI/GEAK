"""CPU tests of freeze_layer.py: generated files, control choice, smoke verdict, step bookkeeping."""

import importlib
import json
import os
import shutil
import sys
import contextlib
import io
import tempfile
import textwrap
import types
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import freeze_layer as FL  # noqa: E402
import verify_freeze as VF  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

DENSE = {"params": {"self_attn.qkv_proj.weight": [[3392, 4096], "float8_e4m3fnuz"],
                    "self_attn.o_proj.weight": [[4096, 2048], "bfloat16"],
                    "mlp.gate_up_proj.weight": [[8192, 4096], "float8_e4m3fnuz"],
                    "input_layernorm.weight": [[4096], "bfloat16"],
                    "post_attention_layernorm.weight": [[4096], "bfloat16"]},
         "buffers": ["self_attn.attn._k_scale", "self_attn.attn._v_scale"]}
MOE = {"params": dict(DENSE["params"], **{"self_attn.attention_sink_bias": [[16], "bfloat16"],
                                          "mlp.gate.weight": [[256, 4096], "bfloat16"],
                                          "mlp.gate.e_score_correction_bias": [[256], "float32"]}),
       "buffers": DENSE["buffers"]}


class PlanControlsTest(unittest.TestCase):
    def test_dense_fp8_tp4(self):
        plan = FL.plan_controls(DENSE, "fp8", 4, True)
        self.assertEqual(set(plan), {"skip_all_reduce", "scale_input_layernorm",
                                     "scale_post_attention_layernorm", "wrong_v_scale"})
        self.assertEqual(plan["wrong_v_scale"]["path"], "self_attn.attn")
        for c in plan.values():
            self.assertEqual(c["checks"], ["eager", "random", "sequence", "graph_replay"])

    def test_moe_gets_router_and_sink_not_gate_up(self):
        plan = FL.plan_controls(MOE, "fp8", 4, False)
        self.assertEqual(plan["wrong_experts"]["path"], "mlp.gate.weight")
        self.assertEqual(plan["drop_attention_sink"]["path"], "self_attn.attention_sink_bias")
        self.assertNotIn("graph_replay", plan["wrong_experts"]["checks"])

    def test_tp1_bf16_kv_has_no_all_reduce_or_v_scale(self):
        plan = FL.plan_controls(DENSE, "auto", 1, True)
        self.assertEqual(set(plan), {"scale_input_layernorm", "scale_post_attention_layernorm"})

    def test_capture_index_with_strides(self):
        # layer_capture writes rank*.json entries as [shape, dtype, stride]; the controls and the
        # router spec must read them like [shape, dtype] (a 2-only filter dropped every parameter,
        # and router_spec crashed unpacking three values: T1 moe_full generate step).
        def strided(loaded):
            return {"params": {n: [v[0], v[1], [1] * len(v[0])] for n, v in loaded["params"].items()},
                    "buffers": loaded["buffers"]}
        self.assertEqual(FL.plan_controls(strided(MOE), "fp8", 4, True), FL.plan_controls(MOE, "fp8", 4, True))
        cfg = {"num_experts_per_tok": 8, "n_routed_experts": 256}
        self.assertEqual(FL.router_spec(strided(MOE), cfg, 4096), FL.router_spec(MOE, cfg, 4096))
        self.assertIsNotNone(FL.router_spec(strided(MOE), cfg, 4096))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class RenderedControlTest(unittest.TestCase):
    """The generated control breaks the layer while forward runs, and undoes it afterwards."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        with open(os.path.join(self.d, "fake_layer_mod.py"), "w") as fh:
            fh.write(textwrap.dedent("""
                import torch
                class Attn(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.register_buffer("_v_scale", torch.tensor(2.0))
                        self._v_scale_float = 2.0
                class Layer(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.norm = torch.nn.Parameter(torch.ones(4))
                        self.gate = torch.nn.Parameter(torch.arange(6.0).reshape(3, 2))
                        self.attn = Attn()
                    def forward(self, x):
                        return (x * self.norm).sum() + self.gate[0, 0] + self.attn._v_scale + self.attn._v_scale_float
            """))
        sys.path.insert(0, self.d)

    def tearDown(self):
        sys.path.remove(self.d)
        sys.modules.pop("fake_layer_mod", None)
        shutil.rmtree(self.d)

    def _control(self, kind, path, factor=1.5):
        src = FL.render_control("fake_layer_mod:Layer", "c", kind, "bug", path, factor)
        ns = {}
        exec(compile(src, "mk_adapter.py", "exec"), ns)
        return ns["MkLayer"]()

    def test_scale_zero_roll_and_v_scale(self):
        x = torch.ones(4)
        base = float(importlib.import_module("fake_layer_mod").Layer()(x))  # 4 + 0 + 2 + 2
        self.assertEqual(base, 8.0)
        for kind, path, want in (("scale", "norm", 10.0), ("zero", "norm", 4.0),
                                 ("roll_rows", "gate", 12.0), ("kv_scale", "attn", 10.0)):
            layer = self._control(kind, path)
            self.assertEqual(float(layer(x)), want, kind)
            self.assertEqual(float(super(type(layer), layer).forward(x)), base, f"{kind} not undone")


class GeneratedCasesTest(unittest.TestCase):
    SPEC = {"kind": "full_dense", "target": "vllm.model_executor.models.mimo_v2:MiMoV2FlashDecoderLayer",
            "prefix": "model.layers.0", "contexts": [1024, 20480], "widths": [1]}

    def test_passes_the_static_cases_check(self):
        task = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(task, "layer_weights"))
            with open(os.path.join(task, "cases.py"), "w") as fh:
                fh.write(FL.render_cases(self.SPEC))
            rep = VF.Report()
            VF.check_cases_source(task, os.path.dirname(task), rep, graph=True)
            self.assertEqual(rep.errors, [])
        finally:
            shutil.rmtree(task)

    def test_generated_marker_protects_hand_written_files(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "cases.py")
            self.assertTrue(FL._generated(p))
            with open(p, "w") as fh:
                fh.write(FL.render_cases(self.SPEC))
            self.assertTrue(FL._generated(p))
            with open(p, "w") as fh:
                fh.write('"""hand-written"""\n')
            self.assertFalse(FL._generated(p))
        finally:
            shutil.rmtree(d)

    def test_stub_compiles_with_and_without_a_signature(self):
        class L:
            def forward(self, positions, hidden_states, residual, flag=None):
                pass
        sig = FL.forward_signature(L)
        self.assertEqual(sig, ("positions, hidden_states, residual, flag=None", "positions, hidden_states, residual, flag"))
        for s in (sig, None):
            compile(FL.render_stub("m.x:L", s), "mk_adapter.py", "exec")


class SmokeVerdictTest(unittest.TestCase):
    GOOD = "\n".join([
        'BASELINE_NOISE: {"max_rel_err": 0.0, "cases": 24, "tol": 0.02}',
        "CORRECTNESS: PASS",
        'case w1_ctx1024: baseline_ms=0.3 optimized_ms=0.3 speedup=1.002 reps=50 rank_ms={}',
        'GEAK_TIMING_RECEIPT: {"all_primed": true, "cache_mode": "read-evict"}'])

    def test_pass(self):
        self.assertEqual(FL.smoke_verdict(self.GOOD, 0.02), (True, ""))

    def test_each_failure_is_named(self):
        ok, why = FL.smoke_verdict(self.GOOD.replace("speedup=1.002", "speedup=1.3"), 0.02)
        self.assertFalse(ok)
        self.assertIn("outside", why)
        ok, why = FL.smoke_verdict(self.GOOD.replace("PASS", "FAIL"), 0.02)
        self.assertIn("CORRECTNESS", why)
        ok, why = FL.smoke_verdict(self.GOOD.replace('"max_rel_err": 0.0', '"max_rel_err": 0.01'), 0.02)
        self.assertIn("nondeterministic", why)


class RunLoopTest(unittest.TestCase):
    def setUp(self):
        self.task = tempfile.mkdtemp()
        FL._write_json(os.path.join(self.task, "freeze_spec.json"),
                       {"kind": "k", "target": "m:C", "ut_mode": "lite", "input_source": "prefix"})
        self.calls = []

    def tearDown(self):
        shutil.rmtree(self.task)

    def _driver(self, fail=()):
        d = FL.Driver(self.task)
        for s in FL.STEPS:
            setattr(d, f"step_{s}", (lambda s=s: (self.calls.append(s), (s not in fail, s))[1]))
        d.result = lambda: {"smoke": "pass"}
        return d

    def test_stops_on_failure_and_resumes_there(self):
        self.assertEqual(self._driver(fail={"smoke"}).run(set(FL.STEPS), set()), 1)
        self.assertEqual(self.calls, ["scaffold", "capture", "generate", "pin", "smoke"])
        self.calls.clear()
        self.assertEqual(self._driver().run(set(FL.STEPS), set()), 0)
        self.assertEqual(self.calls, ["smoke", "controls", "static"])

    def test_a_rerun_step_invalidates_the_later_ones(self):
        self._driver().run(set(FL.STEPS), set())
        self.calls.clear()
        self._driver().run({"generate"}, {"generate"})
        st = json.load(open(os.path.join(self.task, "freeze_status.json")))
        self.assertEqual(sorted(st), ["capture", "generate", "scaffold"])

    def test_smoke_records_the_noise(self):
        d = FL.Driver(self.task)
        FL._write_json(os.path.join(self.task, "meta.json"), {"tol": 0.02, "numerics": {"negative_controls": {"a": {}}}})
        d._locked = lambda cmd, group: cmd
        d._run = lambda cmd, name, **kw: (0, SmokeVerdictTest.GOOD, "/x.out")
        self.assertEqual(d.step_smoke(), (True, "PASS"))
        n = json.load(open(os.path.join(self.task, "meta.json")))["numerics"]
        self.assertEqual(n["baseline_noise"], {"max_rel_err": 0.0, "cases": 24, "tol": 0.02})
        self.assertIn("negative_controls", n)


class LiteOnlyTest(unittest.TestCase):
    """Only UT-lite prefix is frozen here: other modes are refused with a pointer to the development tree."""

    INIT = ["init", "--kind", "k", "--target", "m:C", "--index", "1", "--layer-indices", "1", "--model", "/m",
            "--tp", "1", "--tp-groups", "0", "--gpu-pool", "0", "--contexts", "1024", "--gpu-lock", "/bin/true"]

    def setUp(self):
        self.task = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.task)

    def _init(self, *extra):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            try:
                rc = FL.main(self.INIT + ["--task", self.task] + list(extra) + ["--", "--enforce-eager"])
            except SystemExit as exc:
                rc = exc.code
        return rc, err.getvalue()

    def test_init_writes_a_lite_prefix_spec(self):
        self.assertEqual(self._init()[0], 0)
        spec = json.load(open(os.path.join(self.task, "freeze_spec.json")))
        self.assertEqual((spec["ut_mode"], spec["input_source"], spec["weights_source"]), ("lite", "prefix", "checkpoint"))
        self.assertEqual(self._init("--ut-mode", "lite", "--input-source", "prefix")[0], 0)

    def test_init_refuses_dump_and_capture(self):
        for extra in (("--ut-mode", "dump"), ("--input-source", "capture")):
            rc, err = self._init(*extra)
            self.assertNotEqual(rc, 0, extra)
            self.assertIn("monokernel_workflow_ut-lite", err)

    def test_driver_refuses_a_task_that_is_not_lite_prefix(self):
        for spec in ({"kind": "k"}, {"kind": "k", "ut_mode": "dump"}, {"kind": "k", "ut_mode": "lite"},
                     {"kind": "k", "ut_mode": "lite", "input_source": "capture"}):
            FL._write_json(os.path.join(self.task, "freeze_spec.json"), spec)
            with self.assertRaises(SystemExit) as cm:
                FL.Driver(self.task)
            self.assertIn("monokernel_workflow_ut-lite", str(cm.exception))
        FL._write_json(os.path.join(self.task, "freeze_spec.json"),
                       {"kind": "k", "ut_mode": "lite", "input_source": "prefix"})
        self.assertEqual(FL.Driver(self.task).kind, "k")

    def test_random_draws_default(self):
        self.assertEqual(FL.random_draws_for({}), FL.RANDOM_DRAWS_LITE)
        self.assertEqual(FL.random_draws_for({"random_draws": 5}), 5)


class FrameworkPackagesTest(unittest.TestCase):
    """V1: init records the image's aiter / triton / torch in meta.framework.packages (new tasks only)."""

    FW = {"name": "vllm", "commit": "5aea30579", "src_commit": "5aea30579ad672c3c35be43112b7a1f7b293a09e",
          "image_digest": "sha256:52b7", "version": "0.34.1rc1.dev173+g5aea30579.rocm100"}
    PKGS = {"aiter": {"dist": "amd-aiter", "version": "0.1.29.post1", "commit": ""},
            "triton": {"dist": "triton", "version": "3.8.0+git669b31ac", "commit": ""},
            "torch": {"dist": "torch", "version": "2.13.0+rocm10.0.0", "commit": ""}}

    def setUp(self):
        # vLLM framework infos with a faked installed vLLM: must not depend on the framework of the image the tests run
        # in (fw_detect refuses an explicit framework the image does not run; MK_FW_DETECT=off = CPU tooling / tests)
        from unittest import mock
        env = mock.patch.dict(os.environ, {"MK_FW_DETECT": "off"})
        env.start()
        self.addCleanup(env.stop)
        self.task = tempfile.mkdtemp()
        self.F = FL._frameworks()

    def tearDown(self):
        shutil.rmtree(self.task)

    def _init(self, fw, installed_fw):
        from unittest import mock
        with mock.patch.object(self.F, "_dist_version", lambda d: installed_fw if d == "vllm" else None), \
                mock.patch.object(self.F, "installed_packages", lambda names=None: json.loads(json.dumps(self.PKGS))), \
                mock.patch.object(FL, "_frameworks", lambda: self.F), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                rc = FL.main(LiteOnlyTest.INIT + ["--task", self.task, "--framework-info", json.dumps(fw),
                                                  "--", "--enforce-eager"])
            except SystemExit as exc:
                rc = exc.code
        if rc:
            return rc, None
        return rc, json.load(open(os.path.join(self.task, "freeze_spec.json")))["framework"]

    def test_records_the_installed_packages_when_the_framework_is_the_frozen_one(self):
        rc, fw = self._init(self.FW, self.FW["version"])
        self.assertEqual(rc, 0)
        self.assertEqual(fw, dict(self.FW, packages=self.PKGS))

    def test_another_installed_framework_records_nothing(self):
        rc, fw = self._init(self.FW, "0.32.1rc1.dev602+g5d35ce393.rocm100")
        self.assertEqual(rc, 0)
        self.assertNotIn("packages", fw)
        self.assertIn("0.32.1rc1.dev602", fw["packages_note"])
        self.assertEqual({k: v for k, v in fw.items() if k != "packages_note"}, self.FW)

    def test_given_packages_are_kept(self):
        # exactly the shape of the presets' --framework-info (SGLang: aiter's checkout commit; vLLM: '')
        given = dict(self.FW, packages={"aiter": {"dist": "amd-aiter", "version": "0.1.26.dev144+g285579b62.d20261126",
                                                  "commit": "285579b6211b0da30f35b91a890c29c823597cd1"}})
        rc, fw = self._init(given, "something else")
        self.assertEqual((rc, fw), (0, given))

    def test_malformed_given_packages_are_refused(self):
        for bad in ({"aiter": "0.1.26"}, {"aiter": {"dist": "amd-aiter", "commit": ""}},
                    {"aiter": {"version": "0.1.26", "sha": "x"}}, ["aiter"]):
            with self.subTest(bad=bad):
                self.assertNotEqual(self._init(dict(self.FW, packages=bad), self.FW["version"])[0], 0)

    def test_no_framework_info_is_left_alone(self):
        self.assertEqual(FL.record_packages({}), {})


LITE = {"ut_mode": "lite", "input_source": "prefix"}


class CollectTest(unittest.TestCase):
    """``collect``: the Freeze result of an EVAL_DIR frozen earlier (start_from=contract)."""

    def setUp(self):
        self.ev = tempfile.mkdtemp()
        FL._write_json(os.path.join(self.ev, "plan_draft.json"),
                       {"device": {"gfx": "gfx942", "marketing_name": "MI300X", "physical_cu_count": 304, "target": "t"}})
        for kind, ok in (("dense", True), ("moe", True), ("swa", False)):
            task = os.path.join(self.ev, "layers", f"{kind}_task")
            os.makedirs(task)
            FL._write_json(os.path.join(task, "meta.json"), dict(LITE))
            FL._write_json(os.path.join(task, "freeze_status.json"),
                           {s: {"ok": ok or s != "static"} for s in FL.STEPS})
            FL._write_json(os.path.join(task, "freeze_result.json"), {
                "eval_dir": "/runs/old", "device_gfx": "gfx942", "framework": {"name": "vllm"}, "smoke": "pass",
                "layers": [{"layer_kind": kind, "task_dir": f"/runs/old/layers/{kind}_task", "smoke": "pass"}]})

    def tearDown(self):
        shutil.rmtree(self.ev)

    def test_moved_run_and_incomplete_kind(self):
        r = FL.collect(self.ev)
        self.assertEqual([l["layer_kind"] for l in r["layers"]], ["dense", "moe"])
        self.assertEqual(r["layers"][0]["task_dir"], os.path.join(self.ev, "layers", "dense_task"))
        self.assertEqual((r["device_name"], r["physical_cu_count"], r["framework"]), ("MI300X", 304, {"name": "vllm"}))
        self.assertEqual(r["smoke"], "fail")
        self.assertIn("swa: freeze steps not ok: ['static']", r["notes"])

    def test_kinds_filter(self):
        r = FL.collect(self.ev, ["moe"])
        self.assertEqual((r["smoke"], [l["layer_kind"] for l in r["layers"]]), ("pass", ["moe"]))
        r = FL.collect(self.ev, ["moe", "gone"])
        self.assertEqual(r["smoke"], "fail")
        self.assertIn("gone: no frozen task", r["notes"])

    def test_fresh_contract_restores_the_frozen_task_and_moves_old_work_out(self):
        dense, moe = (os.path.join(self.ev, "layers", f"{k}_task") for k in ("dense", "moe"))
        for task, tol in ((dense, 0.17), (moe, 0.19)):
            os.makedirs(os.path.join(task, "controls"))
            FL._write_json(os.path.join(task, "meta.json"), dict(LITE, tol=tol, numerics={"layer_tol": tol}))
            FL._write_json(os.path.join(task, "controls", "controls.json"), {"a": {"checks": ["sequence"]}})
        pre = os.path.join(dense, FL.PRE_CONTRACT_DIR)
        os.makedirs(os.path.join(pre, "controls"))
        FL._write_json(os.path.join(pre, "meta.json"), dict(LITE, tol=0.02, numerics={}))
        FL._write_json(os.path.join(pre, "controls", "controls.json"), {"a": {"checks": ["eager"]}})
        os.makedirs(os.path.join(dense, FL.CALIBRATE_BACKUP_DIR))
        for d in ("contracts/dense", "stage_tasks/dense/qkv", "contracts/moe"):
            os.makedirs(os.path.join(self.ev, d))
            FL._write_json(os.path.join(self.ev, d, "x.json"), {})
        r = FL.collect(self.ev, ["dense", "moe"], fresh=True)
        self.assertEqual(r["smoke"], "pass", r["notes"])
        self.assertEqual(open(os.path.join(dense, "meta.json")).read(), open(os.path.join(pre, "meta.json")).read())
        self.assertEqual(json.load(open(os.path.join(dense, "controls", "controls.json"))), {"a": {"checks": ["eager"]}})
        self.assertFalse(os.path.exists(os.path.join(dense, FL.CALIBRATE_BACKUP_DIR)))
        self.assertTrue(os.path.isdir(pre))
        self.assertEqual(json.load(open(os.path.join(moe, "meta.json")))["tol"], 0.19)
        self.assertIn("moe: no _pre_contract", r["notes"])
        for d in ("contracts/dense", "stage_tasks/dense", "contracts/moe"):
            self.assertFalse(os.path.exists(os.path.join(self.ev, d)))
        out = os.path.join(os.path.dirname(self.ev), "retired_contracts")
        gone = sorted(f for f in os.listdir(out) if f.startswith(os.path.basename(self.ev) + "."))
        self.assertEqual(len(gone), 2)
        dense_out = os.path.join(out, [g for g in gone if ".dense." in g][0])
        self.assertTrue(os.path.isfile(os.path.join(dense_out, "stage_tasks/dense/qkv/x.json")))
        self.assertTrue(os.path.isfile(os.path.join(dense_out, "contracts/dense/x.json")))
        shutil.rmtree(out)

    def test_reuse_refs_only_on_the_same_oracle(self):
        dense = os.path.join(self.ev, "layers", "dense_task")
        os.makedirs(os.path.join(dense, "reference_io"))
        ref = os.path.join(dense, "reference_io", "rank0.json")
        with open(ref, "w") as fh:
            fh.write("x")
        c = os.path.join(self.ev, "contracts", "dense")
        os.makedirs(c)
        for f in ("ref_stages.py", "stages.json"):
            with open(os.path.join(c, f), "w") as fh:
                fh.write(f)
        FL._write_json(os.path.join(c, "ref_check.json"), {"ok": True, "oracle_fingerprint": FL.oracle_fingerprint(dense)})
        out = os.path.join(os.path.dirname(self.ev), "retired_contracts")
        try:
            FL.collect(self.ev, ["dense"], fresh=True)
            r = FL.collect(self.ev, ["dense"], fresh=True, reuse=True)
            prior = os.path.join(c, FL.PRIOR_REFS_DIR)
            self.assertIn("dense: prior refs from", r["notes"])
            self.assertEqual(open(os.path.join(prior, "ref_stages.py")).read(), "ref_stages.py")
            with open(ref, "w") as fh:
                fh.write("xy")
            r = FL.collect(self.ev, ["dense"], fresh=True, reuse=True)
            self.assertIn("dense: no prior refs", r["notes"])
            self.assertFalse(os.path.exists(prior))
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_a_task_that_is_not_lite_is_refused(self):
        FL._write_json(os.path.join(self.ev, "layers", "moe_task", "meta.json"), {"ut_mode": "dump"})
        r = FL.collect(self.ev, ["dense", "moe"])
        self.assertEqual(([l["layer_kind"] for l in r["layers"]], r["smoke"]), (["dense"], "fail"))
        self.assertIn("moe: ", r["notes"])
        self.assertIn("monokernel_workflow_ut-lite", r["notes"])

    def test_no_device_identity(self):
        os.remove(os.path.join(self.ev, "plan_draft.json"))
        r = FL.collect(self.ev, ["dense"])
        self.assertEqual(r["smoke"], "fail")
        self.assertIn("no device identity", r["notes"])



class TopkOutFreezeTest(unittest.TestCase):
    """U3: the freeze of an SGLang layer that returns its own top-k (cases_sglang_topk harness)."""

    SPEC = {"kind": "moe_full", "target": "sglang.srt.models.deepseek_v2:DeepseekV2DecoderLayer",
            "prefix": "model.layers.6", "contexts": [1024, 8192], "widths": [1, 4]}

    def test_render_cases_with_the_topk_harness(self):
        src = FL.render_cases(self.SPEC, cases_module="cases_sglang_topk")
        self.assertIn('"cases_sglang_topk.py"', src)
        compile(src, "cases.py", "exec")
        task = tempfile.mkdtemp()
        try:
            with open(os.path.join(task, "cases.py"), "w") as fh:
                fh.write(src)
            rep = VF.Report()
            VF.check_cases_source(task, os.path.dirname(task), rep, graph=True)
            self.assertEqual(rep.errors, [])
            self.assertIsNone(FL.unchecked_topk(os.path.join(task, "cases.py"), True))
            with open(os.path.join(task, "cases.py"), "w") as fh:
                fh.write(FL.render_cases(self.SPEC, cases_module="cases_sglang"))
            self.assertIn("unchecked", FL.unchecked_topk(os.path.join(task, "cases.py"), True))
            self.assertIsNone(FL.unchecked_topk(os.path.join(task, "cases.py"), False))
        finally:
            shutil.rmtree(task)

    def test_metas_without_the_key_render_byte_identically(self):
        frozen = "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/mk/glm53/layers/glm53_moe_shared_tp8_task"
        spec = dict(self.SPEC, kind="moe_shared", prefix="model.layers.3")
        drv = FL.Driver.__new__(FL.Driver)
        drv.task, drv.fw = tempfile.mkdtemp(), FL._frameworks().get("sglang")
        try:
            self.assertIsNone(drv._layer_harness())
            self.assertEqual(drv._cases_module({}), "cases_sglang")
            self.assertEqual(FL.render_cases(spec, cases_module=drv._cases_module({})),
                             FL.render_cases(spec, cases_module="cases_sglang"))
            if os.path.isfile(os.path.join(frozen, "cases.py")):
                self.assertEqual(FL.render_cases(spec, cases_module=drv._cases_module({})),
                                 open(os.path.join(frozen, "cases.py")).read())
            for f in ("topk_out.py", "cases_sglang_topk.py"):
                open(os.path.join(drv.task, f), "w").close()
            self.assertEqual(drv._layer_harness(), "cases_sglang_topk")
            self.assertEqual(drv._cases_module({}), "cases_sglang_topk")
        finally:
            shutil.rmtree(drv.task)

    def test_takes_prev_topk(self):
        class Shared:
            def forward(self, positions, hidden_states, forward_batch, zero_allocator=None, prev_topk_indices=None):
                pass

        class Wrapper(Shared):
            def forward(self, *args, **kwargs):
                pass

        class Plain:
            def forward(self, positions, hidden_states, forward_batch):
                pass
        self.assertTrue(FL.takes_prev_topk(Shared))
        self.assertTrue(FL.takes_prev_topk(Wrapper))
        self.assertFalse(FL.takes_prev_topk(Plain))

    @unittest.skipUnless(HAVE_TORCH, "torch")
    def test_add_topk_out_declares_and_refuses_the_unchecked_case(self):
        pos = torch.tensor([[0, 1, -1]], dtype=torch.int32)
        own = {"steps": [{"extra": {"topk_out": {"kind": "own", "positions": pos, "shape": [1, 3],
                                                 "dtype": "int32"}}}] * 2}
        cmp = {"form": "decoder_residual"}
        with unittest.mock.patch.object(FL, "topk_consumers", lambda cfg, idx: [7, 8, 9]):
            self.assertTrue(FL.add_topk_out(cmp, own, {}, [6]))
            with self.assertRaisesRegex(RuntimeError, "unchecked"):
                FL.add_topk_out(None, own, {}, [6])
        d = cmp["topk_out"]
        self.assertEqual((d["form"], d["rule"], d["width"], d["consumer"]),
                         ("sequence_positions", "sorted_rows_negative_last", 3,
                          {"arg": "prev_topk_indices", "layers": [7, 8, 9]}))
        cmp2 = {"form": "decoder_residual"}
        self.assertFalse(FL.add_topk_out(cmp2, {"steps": [{"extra": {"topk_out": "passthrough"}}]}, {}, [3]))
        self.assertNotIn("topk_out", cmp2)
        with self.assertRaisesRegex(RuntimeError, "mix"):
            FL.add_topk_out({"form": "x"}, {"steps": own["steps"][:1] + [{"extra": {}}]}, {}, [6])

    def test_topk_consumers_from_the_model_config(self):
        mod = types.ModuleType("sglang.srt.configs.model_config")
        mod.dsa_layer_skips_topk = lambda cfg, j: cfg.indexer_types[j] == "shared"
        mods = {n: types.ModuleType(n) for n in ("sglang", "sglang.srt", "sglang.srt.configs")}
        mods[mod.__name__] = mod
        cfg = {"num_hidden_layers": 12, "indexer_types": ["full"] * 3 + (["shared"] * 3 + ["full"]) * 2}
        with unittest.mock.patch.dict(sys.modules, mods):
            self.assertEqual(FL.topk_consumers(cfg, [6]), [7, 8, 9])
            self.assertEqual(FL.topk_consumers(cfg, [2, 6]), [3, 4, 5, 7, 8, 9])
        with unittest.mock.patch.dict(sys.modules, {"sglang.srt.configs.model_config": None}):
            # no SGLang: the config's explicit indexer_types decide; no explicit list: unresolved (None)
            self.assertEqual(FL.topk_consumers(cfg, [6]), [7, 8, 9])
            self.assertIsNone(FL.topk_consumers({"num_hidden_layers": 12}, [6]))

    def test_topk_controls_are_generated_and_hand_written_kept(self):
        task = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(task, "controls"))
            FL._write_json(os.path.join(task, "controls", "controls.json"), {"skip_all_reduce": {"checks": ["eager"]}})
            os.makedirs(os.path.join(task, "controls", "drop_topk_out"))
            with open(os.path.join(task, "controls", "drop_topk_out", "mk_adapter.py"), "w") as fh:
                fh.write('"""hand-written"""\n')
            w, k = FL.write_topk_controls(task, self.SPEC["target"], "mk_adapter", graph=True)
            self.assertEqual((w, k), (["corrupt_topk_out", "unsort_topk_out"], ["drop_topk_out"]))
            specs = json.load(open(os.path.join(task, "controls", "controls.json")))
            self.assertEqual(sorted(specs), ["corrupt_topk_out", "skip_all_reduce", "unsort_topk_out"])
            self.assertEqual(specs["corrupt_topk_out"]["checks"], ["eager", "random", "sequence", "graph_replay"])
            rep = VF.Report()
            meta = {"candidate_bind": {"impl_module": "mk_adapter"}}
            FL._write_json(os.path.join(task, "controls", "controls.json"),
                           dict(specs, drop_topk_out={"checks": ["eager"], "bug": "hand"},
                                skip_all_reduce={"checks": ["eager"], "bug": "x"}))
            os.makedirs(os.path.join(task, "controls", "skip_all_reduce"))
            open(os.path.join(task, "controls", "skip_all_reduce", "mk_adapter.py"), "w").close()
            VF.check_task_controls(task, meta, rep, graph=True)
            self.assertEqual(rep.errors, [])
        finally:
            shutil.rmtree(task)

    def _kind(self, root, name, indices, meta_extra=None, call_names=None):
        task = os.path.join(root, name)
        os.makedirs(os.path.join(task, "facts"))
        meta = dict({"layer_indices": indices}, **(meta_extra or {}))
        FL._write_json(os.path.join(task, "meta.json"), meta)
        FL._write_json(os.path.join(task, "facts", "layer.json"), {"call_names": call_names or
                                                                   ["positions", "hidden_states", "residual"]})
        return task, meta

    def test_topk_handoff_problems(self):
        root = tempfile.mkdtemp()
        try:
            prev = ["positions", "hidden_states", "residual", "prev_topk_indices"]
            dense = self._kind(root, "dense", [1])
            shared = self._kind(root, "moe_shared", [3, 4, 5, 7, 8, 9], call_names=prev)
            full_ok = self._kind(root, "moe_full", [6], {"compare": {"topk_out": {"form": "sequence_positions"}},
                                                        "topk_io": {"prev_topk_in": True, "topk_out": "own"}})
            full_bad = self._kind(root, "moe_full_bad", [6], {"topk_io": {"prev_topk_in": True, "topk_out": "own"}})
            p, n = FL.topk_handoff_problems({"dense": dense, "moe_shared": shared})
            self.assertEqual(p, [])
            self.assertTrue(any("produced by layer 2" in x for x in n) and any("produced by layer 6" in x for x in n))
            p, n = FL.topk_handoff_problems({"dense": dense, "moe_shared": shared, "moe_full": full_ok})
            self.assertEqual(p, [])
            self.assertFalse(any("produced by layer 6" in x for x in n))
            p, _ = FL.topk_handoff_problems({"moe_shared": shared, "moe_full": full_bad})
            self.assertTrue(p and all("not judged" in x for x in p), p)
            p, _ = FL.topk_handoff_problems({"moe_shared": shared, "dense6": self._kind(root, "dense6", [6])})
            self.assertTrue(p and "kind None" in p[0], p)
        finally:
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
