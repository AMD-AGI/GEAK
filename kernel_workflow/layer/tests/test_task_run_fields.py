"""CPU tests of the frozen task's run records (design v3 §8.2): run/requested_kernel.json, run/RETURN.json,
run/ut_result.json and meta.capabilities.multi_rank, written by freeze_layer where the freeze stops, and read by
the upstream kernel_workflow/scripts/detect_gpu_requirement.py (PR636)."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_L = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_L, "scripts"))

import freeze_layer as FL  # noqa: E402

# <GEAK>/kernel_workflow/scripts/detect_gpu_requirement.py: the upstream reader, used as-is
DETECT = os.path.join(os.path.dirname(_L), "scripts", "detect_gpu_requirement.py")


def _detect_module():
    spec = importlib.util.spec_from_file_location("_trf_detect_gpu_requirement", DETECT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SPEC = {"kind": "csa_moe", "target": "vllm.model_executor.models.deepseek_v4:DeepseekV4DecoderLayer", "tp": 4,
        "ut_mode": "lite", "input_source": "prefix"}
INTEGRITY = {"cases.py": "a" * 64, "facts": "b" * 64, "ut_manifest.json": "c" * 64}


def _meta(tp=4, **extra):
    return dict({"tp": tp, "layer_kind": "csa_moe", "tol": 0.02, "ut_mode": "lite", "input_source": "prefix",
                 "target_callable": f"{SPEC['target']}.forward",
                 "candidate_bind": {"kind": "rebind", "target": SPEC["target"], "impl_module": "mk_adapter",
                                    "impl_attr": "MkDeepseekV4DecoderLayer", "file": "kernel_src/mk_adapter.py"},
                 "integrity": dict(INTEGRITY),
                 "numerics": {"baseline_noise": {"max_rel_err": 0.0, "cases": 24, "tol": 0.02},
                              "negative_controls": {"skip_all_reduce": {"verdict": "caught"}}}}, **extra)


def _status(fail=None, upto=None):
    out = {}
    for s in FL.STEPS:
        out[s] = {"ok": s != fail, "seconds": 1.0, "detail": "FAIL x" if s == fail else "PASS", "at": "t"}
        if s == fail or s == upto:
            break
    return out


class _Task(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="run_fields_")
        self.task = os.path.join(self.root, "layers", "csa_moe_task")
        os.makedirs(self.task)
        FL._write_json(os.path.join(self.task, "freeze_spec.json"), SPEC)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def j(self, *rel):
        with open(os.path.join(self.task, *rel)) as fh:
            return json.load(fh)

    def has(self, *rel):
        return os.path.isfile(os.path.join(self.task, *rel))


class WriteRunFieldsTest(_Task):
    def test_frozen_tp4(self):
        FL._write_json(os.path.join(self.task, "meta.json"), _meta(capabilities={"comm": "collective_api"}))
        got = FL.write_run_fields(self.task, _status(), SPEC)
        self.assertEqual((got["status"], got["required_gpu_count"]), ("frozen", 4))
        self.assertEqual(self.j("run", "requested_kernel.json"), {
            "level": "L4", "op_kind": "decoder_layer_monokernel", "entity_kind": "decoder_layer",
            "required_gpu_count": 4, "target_callable": SPEC["target"], "source_delivery_required": False})
        self.assertEqual(self.j("run", "RETURN.json"), {"status": "frozen", "required_gpu_count": 4})
        res = self.j("run", "ut_result.json")
        self.assertEqual((res["status"], res["failed_step"], res["required_gpu_count"]), ("frozen", None, 4))
        self.assertEqual(sorted(res["verdicts"]), ["controls", "pin", "smoke", "static"])
        self.assertTrue(all(v["ok"] for v in res["verdicts"].values()))
        want = hashlib.sha256(json.dumps(INTEGRITY, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(res["task_sha256"], want)
        self.assertEqual(res["negative_controls"], {"skip_all_reduce": {"verdict": "caught"}})
        self.assertEqual(res["baseline_noise"]["cases"], 24)
        # capabilities: multi_rank added, the existing ones kept
        self.assertEqual(self.j("meta.json")["capabilities"], {"comm": "collective_api", "multi_rank": {"world_size": 4}})

    def test_failed_step(self):
        FL._write_json(os.path.join(self.task, "meta.json"), _meta())
        got = FL.write_run_fields(self.task, _status(fail="controls"), SPEC)
        self.assertEqual(got["status"], "failed")
        self.assertEqual(self.j("run", "RETURN.json"), {"status": "failed", "required_gpu_count": 4})
        res = self.j("run", "ut_result.json")
        self.assertEqual(res["failed_step"], "controls")
        self.assertIsNone(res["verdicts"]["static"])
        self.assertFalse(res["verdicts"]["controls"]["ok"])

    def test_failed_before_meta_exists(self):
        got = FL.write_run_fields(self.task, _status(fail="scaffold"), SPEC)
        self.assertEqual(got["status"], "failed")
        self.assertEqual(self.j("run", "requested_kernel.json")["required_gpu_count"], 4)
        self.assertIsNone(self.j("run", "ut_result.json")["task_sha256"])
        self.assertFalse(self.has("meta.json"))

    def test_unfinished_run_clears_a_stale_verdict(self):
        FL._write_json(os.path.join(self.task, "meta.json"), _meta())
        FL.write_run_fields(self.task, _status(), SPEC)
        got = FL.write_run_fields(self.task, _status(upto="generate"), SPEC)
        self.assertIsNone(got["status"])
        self.assertFalse(self.has("run", "RETURN.json"))
        self.assertFalse(self.has("run", "ut_result.json"))
        self.assertTrue(self.has("run", "requested_kernel.json"))

    def test_tp1_adds_no_capability(self):
        FL._write_json(os.path.join(self.task, "meta.json"), _meta(tp=1))
        FL.write_run_fields(self.task, _status(), dict(SPEC, tp=1))
        self.assertNotIn("capabilities", self.j("meta.json"))
        self.assertEqual(self.j("run", "RETURN.json")["required_gpu_count"], 1)

    def test_defaults_read_the_task(self):
        FL._write_json(os.path.join(self.task, "meta.json"), _meta())
        FL._write_json(os.path.join(self.task, "freeze_status.json"), _status())
        self.assertEqual(FL.write_run_fields(self.task)["status"], "frozen")

    def test_excluded_step_types_only_when_non_empty(self):
        """K3: a from-kf spec's kf.excluded_step_types / excluded_cases are recorded; else the key set is unchanged."""
        FL._write_json(os.path.join(self.task, "meta.json"), _meta())
        FL.write_run_fields(self.task, _status(), SPEC)
        base = self.j("run", "ut_result.json")
        for kf in ({}, {"cases": [], "excluded_step_types": []}):
            with self.subTest(kf=kf):
                FL.write_run_fields(self.task, _status(), dict(SPEC, kf=kf))
                self.assertEqual(self.j("run", "ut_result.json"), base)
        exc = [{"sig": "target_verify_w6_ctx1024", "step_type": "target_verify", "width": 6, "context": 1024,
                "weight": 0.3, "reason": "r"}]
        FL.write_run_fields(self.task, _status(), dict(SPEC, kf={"excluded_step_types": ["target_verify"],
                                                                 "excluded_cases": exc}))
        res = self.j("run", "ut_result.json")
        self.assertEqual(res.pop("excluded_step_types"), ["target_verify"])
        self.assertEqual(res.pop("excluded_cases"), exc)
        self.assertEqual(res, base)


class RequireDecodeTest(unittest.TestCase):
    """K3 defence: freeze_layer refuses (RuntimeError) a spec / manifest with a non-decode case before rendering."""

    def test_spec_kf_cases_and_workload_cases(self):
        FL.require_decode_spec(dict(SPEC), "here")
        FL.require_decode_spec(dict(SPEC, kf={"cases": [{"sig": "a", "step_type": "decode"}, {"sig": "b"}],
                                              "excluded_cases": [{"sig": "c", "step_type": "draft"}]}), "here")
        with self.assertRaisesRegex(RuntimeError, r"non-decode case \('target_verify'\) reached here"):
            FL.require_decode_spec(dict(SPEC, kf={"cases": [{"sig": "a", "step_type": "target_verify"}]}), "here")
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        wl = os.path.join(d, "wl.json")
        FL._write_json(wl, {"weights": {"w1_ctx8": 1.0}, "cases": [{"sig": "w1_ctx8", "step_type": "prefill_chunk"}]})
        with self.assertRaisesRegex(RuntimeError, "prefill_chunk"):
            FL.require_decode_spec(dict(SPEC, workload=wl), "here")
        FL._write_json(wl, {"weights": {"w1_ctx8": 1.0}})
        FL.require_decode_spec(dict(SPEC, workload=wl), "here")

    def test_manifest_regimes(self):
        FL.require_decode_manifest({"layer_cases": [{"sig": "a", "regime": "decode"}]}, "here")
        with self.assertRaisesRegex(RuntimeError, r"non-decode case \('extend'\) reached here"):
            FL.require_decode_manifest({"layer_cases": [{"sig": "a", "regime": "decode"},
                                                        {"sig": "b", "regime": "extend"}]}, "here")

    def test_capture_step_refuses_before_rendering(self):
        """The prefix capture slot calls the defence before cases.py / the manifest are written."""
        import inspect
        src = inspect.getsource(FL.Driver._prefix_capture)
        self.assertLess(src.index("require_decode_spec("), src.index("render_cases("))
        self.assertLess(src.index("require_decode_manifest("), src.index("_write_json(UM.manifest_path"))
        gen = inspect.getsource(FL.Driver.step_generate)
        self.assertLess(gen.index("require_decode_spec("), gen.index("render_cases("))
        self.assertIn("require_decode_manifest(", inspect.getsource(FL.lite_convert))


class DetectGpuRequirementTest(_Task):
    """The upstream detect_gpu_requirement.py reads tp from what freeze_layer writes."""

    def _frozen(self, tp=4):
        FL._write_json(os.path.join(self.task, "meta.json"), _meta(tp=tp))
        FL.write_run_fields(self.task, _status(), dict(SPEC, tp=tp))

    def test_detect_returns_tp4(self):
        self._frozen()
        D = _detect_module()
        r = D.detect([self.task])
        self.assertEqual((r["kind"], r["gpus_per_job"]), ("fixed", 4))
        decl = D.declaration(self.task)
        self.assertEqual(decl["required_gpu_count"], 4)
        # every one of the three declarations says 4
        self.assertEqual(sum("= 4 (declared)" in e for e in decl["evidence"]), 3, decl["evidence"])

    def test_detect_cli_declaration_and_a_run_file_argument(self):
        self._frozen()
        r = subprocess.run([sys.executable, "-I", DETECT, "--declaration", self.task], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["required_gpu_count"], 4)
        D = _detect_module()
        self.assertEqual(D.detect([os.path.join(self.task, "run", "RETURN.json")])["gpus_per_job"], 4)

    def test_declaration_of_the_handback_dir(self):
        # the delivery dir has no run/ or meta.json: support.json required_gpu_count (handback.world_size = tp)
        self._frozen()
        import handback as HB
        meta = FL._json(os.path.join(self.task, "meta.json"))
        support, _ = HB.support_of(self.task, meta, None, [])
        self.assertEqual((support["required_gpu_count"], support["tp"], HB.world_size(meta)), (4, [4], 4))
        hb = os.path.join(os.path.dirname(self.task), "deliverables", "handback")
        HB._write_json(os.path.join(hb, "support.json"), support)
        r = subprocess.run([sys.executable, "-I", DETECT, "--declaration", hb], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        decl = json.loads(r.stdout)
        self.assertEqual(decl["required_gpu_count"], 4)
        self.assertEqual(decl["evidence"][0], f"{hb}/support.json: required_gpu_count = 4 (declared)")
        # the frozen task itself still has exactly its three declarations (no support.json)
        self.assertEqual(sum("= 4 (declared)" in e for e in _detect_module().declaration(self.task)["evidence"]), 3)

    def test_tp1_is_single(self):
        self._frozen(tp=1)
        self.assertEqual(_detect_module().declaration(self.task)["required_gpu_count"], 1)


class DriverWritesThemTest(_Task):
    """Driver.run writes the records where the freeze stops (end of static, or the failed step)."""

    def _driver(self, fail=()):
        d = FL.Driver(self.task)
        for s in FL.STEPS:
            setattr(d, f"step_{s}", (lambda s=s: (s not in fail, s)))
        d.result = lambda: {"smoke": "pass"}
        return d

    def test_frozen_and_failed(self):
        FL._write_json(os.path.join(self.task, "meta.json"), _meta())
        self.assertEqual(self._driver(fail={"smoke"}).run(set(FL.STEPS), set()), 1)
        self.assertEqual(self.j("run", "RETURN.json"), {"status": "failed", "required_gpu_count": 4})
        self.assertEqual(self.j("run", "ut_result.json")["failed_step"], "smoke")
        self.assertEqual(self._driver().run(set(FL.STEPS), set()), 0)
        self.assertEqual(self.j("run", "RETURN.json"), {"status": "frozen", "required_gpu_count": 4})
        self.assertEqual(self.j("meta.json")["capabilities"]["multi_rank"], {"world_size": 4})
        # a rerun of an earlier step alone: the verdict is gone until the freeze finishes again
        self.assertEqual(self._driver().run({"pin"}, {"pin"}), 0)
        self.assertFalse(self.has("run", "RETURN.json"))
        self.assertTrue(self.has("run", "requested_kernel.json"))


if __name__ == "__main__":
    unittest.main()
