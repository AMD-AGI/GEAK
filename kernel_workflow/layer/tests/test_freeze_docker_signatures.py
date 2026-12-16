"""freeze_docker: the signature table and the classifier, on log excerpts of real freeze failures
(/home/liuji/mk_glm53_run STATUS.md / REPORT.md: GLM-5.3-Flash kda_moe on vLLM nightly-rocm101) and on the new
interface tokens of GUIDE A1-A4."""

import json
import os
import tempfile
import unittest

from _fd_helpers import load

FD = load()
from freeze_docker import signatures as S  # noqa: E402

# capture of the GLM-5.3 kda_moe task with init's default --prefix model.layers.4 (REPORT problem 5)
PREFIX_TODAY = """[freeze_layer] capture: running
[freeze_layer] capture: FAIL synth_ref build exit 1: see /mkrun/eval/capture_kda_moe.out
Traceback (most recent call last):
  File "/mkrun/eval/layers/GLM-5.3-Flash_kda_moe_tp4_task/cases_vllm.py", line 2210, in build
    res = lc.load_layer_weights(layer, ckpt, prefix, strict=True)
  File "/mkrun/eval/layers/GLM-5.3-Flash_kda_moe_tp4_task/layer_capture.py", line 1979, in load_layer_weights
    raise KeyError(f"layer weights do not match: missing={res['missing'][:20]} "
KeyError: "layer weights do not match: missing=['self_attn.f_a_proj.weight_scale_inv', 'self_attn.b_proj.weight_scale_inv'] unexpected=[]"
"""
PREFIX_A2 = ("SystemExit: LAYER_PREFIX_UNRESOLVED: layer 4: checkpoint prefixes ['model.language_model.layers.4', "
             "'mtp.layers.4'] are ambiguous; pass --prefix <served module prefix>")
PREFLIGHT_WEIGHTS = 'FREEZE_PREFLIGHT: {"ok": false, "check": "weights", "missing": ["x.weight_scale_inv"]}'

TIMEOUT_TODAY = """  File "/task/synth_ref.py", line 273, in build
    pool = mp.RankPool(task, base, label="synth_ref", timeout=timeout)
  File "/task/mp_harness.py", line 451, in _wait
    raise TimeoutError(f"pool {self.label}: {what} exceeded {self.timeout}s")
TimeoutError: pool synth_ref: build exceeded 3600s
"""
TIMEOUT_A1 = ("SYNTH_REF_TIMEOUT: synth_ref build of 3 cases x 3 contexts exceeded its limit: elapsed 7213s, "
              "limit 7200s; raise it with MK_SYNTH_REF_TIMEOUT=<s> or init --synth-ref-timeout <s>")

# p13 smoke (STATUS 2026-11-30T12:02): deterministic MoE kernels but unsorted grouped_topk -> 1 ulp
NOISE_TODAY = """CORRECTNESS: PASS
case w1_ctx1024: native=0.265ms candidate=0.266ms speedup=0.99
GEAK_TIMING_RECEIPT: {"all_primed": true}
BASELINE_NOISE: {"max_rel_err": 0.00719, "cases": 96, "tol": 0.02}
[freeze_layer] smoke: FAIL BASELINE_NOISE max_rel_err 0.00719 is not well below tol 0.02: the native path is nondeterministic
"""
NOISE_A3 = ("[freeze_layer] smoke: FAIL BASELINE_NOISE max_rel_err 60.99 is not well below tol 0.02: the native path "
            "is nondeterministic\nBASELINE_NOISE_HINT: VLLM_ROCM_USE_AITER_MOE=0, then VLLM_ROCM_USE_AITER_LINEAR=0, "
            "then --no-enable-prefix-caching (and MK_SORTED_MOE_TOPK=1)")
INCOMPLETE = ("UT_HARNESS_INCOMPLETE: native refs: rank0 eager max_rel_err null (the native layer does not reproduce "
              "its own reference)")
PREFLIGHT_DET = 'FREEZE_PREFLIGHT: {"ok": false, "check": "determinism", "max_rel_err": 0.71, "context": 1024}'
VERIFY_NOISE = "[verify_freeze] ERROR native run-to-run noise 0.0072 > 0.1 * tol=0.02\nFREEZE_VERIFY: FAIL (1 errors)"

OOM = ("ValueError: To serve at least one request with the models's max seq len (1048576), (60.00 GiB KV cache is "
       "needed, which is larger than the available KV cache memory (12.10 GiB).")
HIP_OOM = "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 8.10 GiB."
DISK = "RuntimeError: [enforce fail at inline_container.cc:664] . unexpected pos 8126464 vs 8126358"
RANK = ("RuntimeError: pool native: eager; rank 2 exited -11:\n[rank2]: Segmentation fault")
IMPORT = "Traceback (most recent call last):\nImportError: cannot import name 'get_model_architecture'"
LOCK = "ERROR: Failed to acquire GPU 4 lock after 1200s"
CONTENDED = "case w1_ctx1024: timing contended: stub speedup 1.21 outside (0.9, 1.1)"
TRACE = "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: bad thing"
DOCKER = "docker: Error response from daemon: error gathering device information while adding custom device"
UNSUP = "FREEZE_DOCKER_UNSUPPORTED: freeze_plan.py from-kf has no --env (GUIDE A3 not in this harness)"


class TableTest(unittest.TestCase):
    def setUp(self):
        self.t = S.Table()

    def primary(self, text):
        return self.t.primary(text)[0].id

    def test_table_loads_and_is_valid(self):
        with open(S.DEFAULT_TABLE) as fh:
            data = json.load(fh)
        ids = [s["id"] for s in data["signatures"]]
        for need in ("synth_ref_timeout", "layer_prefix", "baseline_noise", "oom_kv", "rank_crash", "import_error"):
            self.assertIn(need, ids)
        for s in self.t.signatures:
            self.assertIn(s.owner, S.OWNERS)
            self.assertIn(s.action["type"], S.ACTIONS)
        self.assertEqual([s.priority for s in self.t.signatures], sorted(s.priority for s in self.t.signatures))

    def test_owners(self):
        self.assertEqual(self.t.get("synth_ref_timeout").owner, "config")
        self.assertEqual(self.t.get("layer_prefix").owner, "config")
        self.assertEqual(self.t.get("baseline_noise").owner, "config")
        self.assertEqual(self.t.get("rank_crash").owner, "harness")
        self.assertEqual(self.t.get("gpu_lock_timeout").owner, "environment")

    def test_synth_ref_timeout_today_and_a1(self):
        self.assertEqual(self.primary(TIMEOUT_TODAY), "synth_ref_timeout")
        self.assertEqual(self.primary(TIMEOUT_A1), "synth_ref_timeout")
        # the generic rank-pool timeout matches too, but synth_ref's comes first
        self.assertEqual([s.id for s, _ in self.t.classify(TIMEOUT_TODAY)], ["synth_ref_timeout", "leg_timeout"])
        self.assertEqual(self.primary("Traceback (most recent call last):\n" + TIMEOUT_TODAY), "synth_ref_timeout")

    def test_synth_ref_limit(self):
        self.assertEqual(S.synth_ref_limit(TIMEOUT_TODAY), (3600.0, None))
        self.assertEqual(S.synth_ref_limit(TIMEOUT_A1), (7200.0, 7213.0))
        self.assertEqual(S.synth_ref_limit("nothing"), (None, None))

    def test_prefix(self):
        for text in (PREFIX_TODAY, PREFIX_A2, PREFLIGHT_WEIGHTS):
            self.assertEqual(self.primary(text), "layer_prefix", text)

    def test_harmless_weight_scale_inv_line_is_not_a_prefix_failure(self):
        for text in ("[vllm] loading model.layers.4.mlp.experts.w13_weight_scale_inv (fp8 block scales)",
                     "INFO process_weights_after_loading: weight_scale_inv -> scale"):
            self.assertNotIn("layer_prefix", [s.id for s, _ in self.t.classify(text)], text)
        for text in ("KeyError: 'model.layers.4.self_attn.f_a_proj.weight_scale_inv'",
                     "missing keys: ['self_attn.b_proj.weight_scale_inv']"):
            self.assertEqual(self.primary(text), "layer_prefix", text)

    def test_baseline_noise(self):
        for text in (NOISE_TODAY, NOISE_A3, INCOMPLETE, PREFLIGHT_DET, VERIFY_NOISE):
            self.assertEqual(self.primary(text), "baseline_noise", text)

    def test_successful_noise_line_is_not_a_failure(self):
        ok = 'CORRECTNESS: PASS\nBASELINE_NOISE: {"max_rel_err": 0.0, "cases": 96, "tol": 0.02}\n'
        self.assertNotIn("baseline_noise", [s.id for s, _ in self.t.classify(ok)])

    def test_noise_values(self):
        self.assertEqual(S.baseline_noise(NOISE_TODAY), 0.00719)
        self.assertEqual(S.baseline_noise(NOISE_A3), 60.99)
        self.assertEqual(S.baseline_noise(VERIFY_NOISE), 0.0072)
        self.assertIsNone(S.baseline_noise(INCOMPLETE))

    def test_preflight_noise_value(self):
        """A ladder rung that stops in the capture preflight (eval/fi2 attempts 6-7) still records a figure: the
        preflight's max_rel_err on byte-identical inputs, else on differing ones; none for a weights failure."""
        det = ('FREEZE_PREFLIGHT: {"ok": false, "check": "determinism", "max_rel_err_identical_inputs": 2.123566, '
               '"max_rel_err_differing_inputs": 0.0}\n')
        self.assertEqual(S.baseline_noise(det), 2.123566)
        diff = det.replace("2.123566", "0.0").replace('"max_rel_err_differing_inputs": 0.0', '"max_rel_err_differing_inputs": 3.71')
        self.assertEqual(S.baseline_noise(diff), 3.71)
        self.assertIsNone(S.baseline_noise('FREEZE_PREFLIGHT: {"ok": false, "check": "weights"}\n'))
        smoke = 'BASELINE_NOISE: {"max_rel_err": 1.01169, "cases": 64, "tol": 0.02}\n'
        self.assertEqual(S.baseline_noise(det + smoke), 1.01169)      # the later smoke figure wins

    def test_memory(self):
        self.assertEqual(self.primary(OOM), "oom_kv")
        self.assertEqual(self.primary(HIP_OOM), "oom_kv")

    def test_others(self):
        self.assertEqual(self.primary(DISK), "disk_full")
        self.assertEqual(self.primary(RANK), "rank_crash")
        self.assertEqual(self.primary(IMPORT), "import_error")
        self.assertEqual(self.primary(LOCK), "gpu_lock_timeout")
        self.assertEqual(self.primary(CONTENDED), "timing_contended")
        self.assertEqual(self.primary(TRACE), "harness_traceback")
        self.assertEqual(self.primary(DOCKER), "docker_error")
        self.assertEqual(self.primary(UNSUP), "harness_capability")

    def test_unmatched_is_the_fallback_with_the_tail(self):
        sig, ex = self.t.primary("line1\nline2\nsomething odd")
        self.assertEqual(sig.id, "unclassified")
        self.assertIn("something odd", ex)

    def test_priority_specific_before_generic(self):
        # the noise failure and a contended timing line in one smoke: the noise is fixed first
        self.assertEqual(self.primary(CONTENDED + "\n" + NOISE_TODAY), "baseline_noise")
        # a prefix failure inside a Traceback
        self.assertEqual(self.primary(TRACE + "\n" + PREFIX_TODAY), "layer_prefix")

    def test_excerpt_is_around_the_match(self):
        text = "\n".join(f"filler {i}" for i in range(100)) + "\n" + TIMEOUT_TODAY + "\n" + \
            "\n".join(f"after {i}" for i in range(100))
        sig, ex = self.t.primary(text)
        self.assertEqual(sig.id, "synth_ref_timeout")
        self.assertIn("exceeded 3600s", ex)
        self.assertNotIn("filler 10\n", ex)
        self.assertLess(len(ex.splitlines()), 20)

    def test_bad_table_is_refused(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.json")
            with open(p, "w") as fh:
                json.dump({"signatures": [{"id": "x", "owner": "nobody", "evidence": ["a"],
                                           "action": {"type": "retry"}}]}, fh)
            with self.assertRaises(ValueError):
                S.Table(p)
            with open(p, "w") as fh:
                json.dump({"signatures": [{"id": "x", "owner": "config", "evidence": ["a"],
                                           "action": {"type": "frobnicate"}}]}, fh)
            with self.assertRaises(ValueError):
                S.Table(p)


if __name__ == "__main__":
    unittest.main()


class DriverClassifyTest(unittest.TestCase):
    """The failed step's own evidence first; the whole phase log only when nothing matches there."""

    def setUp(self):
        from freeze_docker.config import FreezeConfig
        from freeze_docker.driver import Driver
        self.tmp = tempfile.mkdtemp()
        self.eval = os.path.join(self.tmp, "e")
        self.task = os.path.join(self.eval, "layers", "t")
        os.makedirs(self.task)
        cfg = FreezeConfig(source="init", model="/m", gpus="0+1", task=self.task, kind="kda_moe",
                           serve_flags=["--tensor-parallel-size", "2"])
        self.cfg = cfg
        self.d = Driver(cfg, run_dir=os.path.join(self.tmp, "run"), source_repo=self.tmp, table=S.Table(),
                        executor_factory=lambda root: None, log=lambda *a: None)
        self.log = os.path.join(self.tmp, "run.log")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def attempt(self, detail, step_out, log):
        att = {"n": 1, "phases": [{"name": "run", "log": self.log}], "failed_phase": "run", "failed_step": "smoke",
               "_mtimes": self.d._mtimes(self.cfg)}
        with open(self.log, "w") as fh:
            fh.write(log)
        with open(os.path.join(self.task, "freeze_status.json"), "w") as fh:
            json.dump({"capture": {"ok": True, "detail": ""}, "smoke": {"ok": False, "detail": detail}}, fh)
        if step_out is not None:
            with open(os.path.join(self.eval, "smoke_kda_moe.out"), "w") as fh:
                fh.write(step_out)
        return att

    def test_failed_step_beats_harmless_log_lines(self):
        log = ("[capture] WARNING torch.OutOfMemoryError: HIP out of memory, retrying with a smaller chunk\n"
               "[capture] KeyError: 'x.weight_scale_inv' (handled: fp8 fallback)\n" + NOISE_TODAY)
        att = self.attempt("BASELINE_NOISE max_rel_err 0.031 is not well below tol 0.02: nondeterministic",
                           'BASELINE_NOISE: {"max_rel_err": 0.031}\n', log)
        sig, _, basis, full = self.d.classify(att, self.cfg)
        self.assertEqual((sig.id, att["classified_on"]), ("baseline_noise", "failed_step"))
        self.assertEqual(S.Table().primary(full)[0].id, "layer_prefix")    # what the whole log alone would pick

    def test_falls_back_to_the_phase_log(self):
        att = self.attempt("smoke exit 1: see out", None, "Traceback (most recent call last):\nrank 1 exited -11\n")
        sig, _, _, _ = self.d.classify(att, self.cfg)
        self.assertEqual((sig.id, att["classified_on"]), ("rank_crash", "phase"))
