"""freeze_docker: repair selection (config-level actions, the BASELINE_NOISE ladder order, retry caps and
escalation), serve-flag operations and the init / from-kf commands the config turns into."""

import json
import os
import tempfile
import unittest

from _fd_helpers import load

FD = load()
from freeze_docker import fault as FAULT  # noqa: E402
from freeze_docker import flags as F  # noqa: E402
from freeze_docker.config import FreezeConfig, HarnessCaps, Unsupported  # noqa: E402
from freeze_docker.repair import Planner  # noqa: E402
from freeze_docker.signatures import Table  # noqa: E402

FLAGS = ["--tensor-parallel-size", "4", "--max-model-len", "139264", "--gpu-memory-utilization", "0.9"]


def cfg(**kw):
    base = dict(source="init", model="/m", gpus="0+1+2+3", task="/e/layers/t", kind="kda_moe",
                target="vllm.models.glm5next.common.model:Glm5NextDecoderLayer", index=4, layer_indices="4,5,6",
                contexts="1024,20480,131072", widths="1", serve_flags=list(FLAGS),
                env={"VLLM_ROCM_USE_AITER": "1"})
    base.update(kw)
    return FreezeConfig(**base)


class Caps:
    """HarnessCaps stand-in: everything on (after A1-A4) or off (today)."""
    def __init__(self, on):
        for k in ("init_synth_ref_timeout", "init_deterministic", "init_deploy_regime", "kf_synth_ref_timeout",
                  "kf_deterministic",
                  "kf_env", "kf_drop_flag", "kf_serve_flag", "kf_grid", "preflight"):
            setattr(self, k, on)
        self.prefix_fn = "infer_layer_prefix" if on else None


class FlagsTest(unittest.TestCase):
    def test_get_drop_set(self):
        self.assertEqual(F.get(FLAGS, "--max-model-len"), "139264")
        self.assertIsNone(F.get(FLAGS, "--enforce-eager"))
        self.assertEqual(F.drop(FLAGS, "--max-model-len"),
                         ["--tensor-parallel-size", "4", "--gpu-memory-utilization", "0.9"])
        self.assertEqual(F.set_flag(FLAGS, "--max-model-len", 1000)[2:4], ["--max-model-len", "1000"])
        self.assertEqual(F.set_flag(["--a=1", "--b"], "--a", "2"), ["--a", "2", "--b"])
        self.assertTrue(F.get(["--b", "--c", "1"], "--b"))

    def test_switch_negation(self):
        on = FLAGS + ["--enable-prefix-caching"]
        off = F.set_flag(on, "--no-enable-prefix-caching")
        self.assertIn("--no-enable-prefix-caching", off)
        self.assertNotIn("--enable-prefix-caching", off)
        self.assertEqual(F.parse_flag_spec("--max-model-len=8192"), ("--max-model-len", "8192"))
        self.assertEqual(F.parse_flag_spec("--no-enable-prefix-caching"), ("--no-enable-prefix-caching", None))


class CommandTest(unittest.TestCase):
    def test_init_argv_today(self):
        c = cfg(prefix="language_model.model.layers.4", synth_ref_timeout=7200)
        argv = c.init_argv("/g/s", "/g/lock.sh", Caps(False))
        self.assertEqual(argv[:3], ["python3", "/g/s/freeze_layer.py", "init"])
        self.assertIn("--prefix", argv)
        self.assertEqual(argv[argv.index("--tp-groups") + 1], "0+1+2+3")
        self.assertEqual(argv[argv.index("--gpu-pool") + 1], "0")
        self.assertEqual(argv[argv.index("--tp") + 1], "4")
        self.assertNotIn("--synth-ref-timeout", argv)     # today: the env MK_SYNTH_REF_TIMEOUT carries it
        self.assertEqual(argv[argv.index("--") + 1:], FLAGS)
        self.assertIn("VLLM_ROCM_USE_AITER=1", argv)
        with self.assertRaises(Unsupported):
            cfg(deterministic=True).init_argv("/g/s", "/g/lock.sh", Caps(False))

    def test_init_argv_after_a(self):
        argv = cfg(synth_ref_timeout=7200, deterministic=True).init_argv("/g/s", "/g/l", Caps(True))
        self.assertEqual(argv[argv.index("--synth-ref-timeout") + 1], "7200")
        self.assertIn("--deterministic", argv)

    def test_init_keeps_the_deploy_regime(self):
        c = cfg(serve_flags=FLAGS + ["--enable-prefix-caching"])
        deploy = c.pin_deploy_regime()
        self.assertEqual(deploy, {"serve_flags": FLAGS + ["--enable-prefix-caching"],
                                  "env": {"VLLM_ROCM_USE_AITER": "1"}})
        self.assertNotIn("--deploy-regime", c.init_argv("/g/s", "/g/l", Caps(False)))   # unchanged: init's default
        c.set_env("VLLM_ROCM_USE_AITER_MOE", "0")
        c.set_serve_flag("--no-enable-prefix-caching")
        with self.assertRaises(Unsupported):
            c.init_argv("/g/s", "/g/l", Caps(False))     # pre-A3 init would lose the deployment regime
        argv = c.init_argv("/g/s", "/g/l", Caps(True))
        self.assertEqual(json.loads(argv[argv.index("--deploy-regime") + 1]), deploy)
        self.assertIn("VLLM_ROCM_USE_AITER_MOE=0", argv)
        self.assertIn("--no-enable-prefix-caching", argv[argv.index("--") + 1:])
        self.assertEqual(c.copy().deploy_regime, deploy)
        c.pin_deploy_regime()
        self.assertEqual(c.deploy_regime, deploy)        # pinned once

    def test_kf_argv(self):
        c = cfg(source="kf", kf_pack="/p", serve_flags=[], env={}, kind="", index=None, layer_indices="",
                contexts="", widths="")
        argv = c.kf_argv("/g/s", "/g/l", Caps(False))
        self.assertEqual(argv[:4], ["python3", "/g/s/freeze_plan.py", "from-kf", "/p"])
        self.assertEqual(argv[argv.index("--out") + 1], "/e/layers/t/freeze_spec.json")
        c.set_env("VLLM_ROCM_USE_AITER_MOE", "0")
        c.set_serve_flag("--no-enable-prefix-caching")
        with self.assertRaises(Unsupported):
            c.kf_argv("/g/s", "/g/l", Caps(False))     # from-kf without A3 cannot take overrides
        argv = c.kf_argv("/g/s", "/g/l", Caps(True))
        self.assertIn("VLLM_ROCM_USE_AITER_MOE=0", argv)
        self.assertEqual(argv[argv.index("--serve-flag") + 1], "--no-enable-prefix-caching")
        self.assertEqual(argv[argv.index("--drop-flag") + 1], "--enable-prefix-caching")

    def test_run_and_verify_argv(self):
        c = cfg()
        self.assertEqual(c.run_argv("/s", "capture")[-2:], ["--from", "capture"])
        self.assertNotIn("--from", c.run_argv("/s"))
        self.assertEqual(c.verify_argv("/s", "/l.sh")[:3], ["bash", "/l.sh", "0"])

    def test_caps_read_from_source(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "freeze_layer.py"), "w") as fh:
                fh.write('p.add_argument("--synth-ref-timeout")\ndef infer_layer_prefix(spec):\n    pass\n')
            with open(os.path.join(d, "freeze_plan.py"), "w") as fh:
                fh.write('def main():\n    ap.add_argument("--env")\n'
                         'def from_kf(argv):\n    ap.add_argument("--drop-flag")\n    ap.add_argument("--env")\n')
            caps = HarnessCaps(d)
            self.assertTrue(caps.init_synth_ref_timeout)
            self.assertFalse(caps.init_deterministic)
            self.assertTrue(caps.kf_env and caps.kf_drop_flag)
            self.assertFalse(caps.kf_serve_flag)
            self.assertEqual(caps.prefix_fn, "infer_layer_prefix")
        real = HarnessCaps(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
        self.assertIsInstance(real.as_dict(), dict)

    def test_fault_inject(self):
        c = cfg(env={"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MOE": "0", "MK_SORTED_MOE_TOPK": "1"},
                serve_flags=FLAGS + ["--no-enable-prefix-caching"], prefix="language_model.model.layers.4")
        rec = FAULT.apply(c, 20)
        self.assertEqual(c.env, {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MOE": "1",
                                 "VLLM_ROCM_USE_AITER_LINEAR": "1"})
        self.assertIn("--enable-prefix-caching", c.effective_serve_flags())
        self.assertNotIn("--no-enable-prefix-caching", c.effective_serve_flags())
        self.assertEqual(c.prefix, "")                   # GUIDE B5: the empty prefix
        self.assertEqual(c.synth_ref_timeout, 20)
        self.assertEqual(len(rec["faults"]), 3)
        self.assertEqual(rec["prefix_mode"], "empty")
        c = cfg(prefix="language_model.model.layers.4")
        FAULT.apply(c, 20, "default")
        self.assertEqual(c.prefix, "model.layers.4")     # explicit wrong prefix (a harness with A2)
        with self.assertRaises(ValueError):
            FAULT.apply(cfg(), 20, "bogus")

    def test_layer_index_and_default_prefix_on_the_kf_path(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "meta.json"), "w") as fh:
                json.dump({"representative_index": 4,
                           "layer_variants": {"representative_per_variant": {"v1": 7}}}, fh)
            c = cfg(source="kf", kf_pack=d, index=None, serve_flags=[], env={})
            self.assertEqual(c.layer_index(), 4)
            self.assertEqual(c.layer_index({"index": 9}), 9)        # the spec this attempt wrote wins
            self.assertEqual(c.default_prefix({"index": 9}), "model.layers.9")
            self.assertEqual(cfg(source="kf", kf_pack=d, index=None, variant="v1").layer_index(), 7)
            argv = c.infer_prefix_argv("/L", "/o.json", c.layer_index({"index": 4}))
            self.assertEqual(argv[argv.index("--index") + 1], "4")
            with self.assertRaises(Unsupported):
                cfg(source="kf", kf_pack="/nonexistent", index=None).infer_prefix_argv("/L", "/o.json", None)


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.t = Table()
        self.p = Planner(self.t, max_code_repairs=1, code_repair_available=True)

    def ctx(self, **kw):
        d = {"failed_phase": "run", "failed_step": "capture", "spec": None, "noise": None, "is_moe": True,
             "tol": 0.02}
        d.update(kw)
        return d

    def decide(self, sid, text, c, **kw):
        r = self.p.decide(self.t.get(sid), text, c, self.ctx(**kw))
        self.p.note(r)
        return r

    def test_timeout_raises_x2_x4_then_escalates(self):
        c = cfg()
        r = self.decide("synth_ref_timeout", "TimeoutError: pool synth_ref: build exceeded 3600s", c)
        self.assertEqual((r.level, r.config.synth_ref_timeout, r.from_step), ("config", 7200, "capture"))
        c = r.config
        r = self.decide("synth_ref_timeout", "SYNTH_REF_TIMEOUT: elapsed 7201s, limit 7200s", c)
        self.assertEqual(r.config.synth_ref_timeout, 28800)
        c = r.config
        r = self.decide("synth_ref_timeout", "SYNTH_REF_TIMEOUT: elapsed 28801s, limit 28800s", c)
        self.assertEqual(r.config.synth_ref_timeout, 115200)
        r = self.decide("synth_ref_timeout", "SYNTH_REF_TIMEOUT: elapsed 1s, limit 115200s", r.config)
        self.assertEqual((r.level, r.escalated), ("code", True))      # cap 3 reached -> code repair
        r = self.decide("synth_ref_timeout", "SYNTH_REF_TIMEOUT: elapsed 1s, limit 115200s", c)
        self.assertEqual(r.level, "none")                               # code repair cap 1 reached

    def test_timeout_from_a_tiny_start_jumps_to_the_default_first(self):
        # the B5 fault (--fault-timeout 30): the first raise must reach a value a real capture fits in
        r = self.decide("synth_ref_timeout", "SYNTH_REF_TIMEOUT: elapsed 31 s, limit 30 s (source: env)",
                        cfg(synth_ref_timeout=30))
        self.assertEqual((r.level, r.config.synth_ref_timeout, r.from_step), ("config", 3600, "capture"))
        r = self.decide("synth_ref_timeout", "SYNTH_REF_TIMEOUT: elapsed 3601 s, limit 3600 s", r.config)
        self.assertEqual(r.config.synth_ref_timeout, 14400)            # then the x4 rung
        r = self.decide("synth_ref_timeout", "SYNTH_REF_TIMEOUT: elapsed 5000 s, limit 1000 s",
                        cfg(synth_ref_timeout=1000))
        self.assertEqual(r.config.synth_ref_timeout, 10000)            # 2 x elapsed when that is more

    def test_timeout_in_a_later_step_resumes_there(self):
        for step in ("generate", "smoke", "controls"):
            p = Planner(self.t)
            r = p.decide(self.t.get("synth_ref_timeout"), "SYNTH_REF_TIMEOUT: elapsed 3600 s, limit 3600 s",
                         cfg(synth_ref_timeout=3600), self.ctx(failed_step=step))
            self.assertEqual((r.from_step, r.phases, r.config.synth_ref_timeout), (step, ["run", "verify"], 7200))
        r = self.decide("synth_ref_timeout", "SYNTH_REF_TIMEOUT: limit 3600 s", cfg(synth_ref_timeout=3600),
                        failed_step="capture")
        self.assertEqual((r.from_step, r.phases), ("capture", None))

    def test_timeout_not_honored_goes_to_code(self):
        r = self.decide("synth_ref_timeout", "TimeoutError: pool synth_ref: build exceeded 3600s",
                        cfg(synth_ref_timeout=30))
        self.assertEqual(r.level, "code")
        self.assertIn("does not honor", r.detail)

    def test_timeout_in_verify_reruns_verify_only(self):
        r = self.decide("synth_ref_timeout", "SYNTH_REF_TIMEOUT: limit 3600s", cfg(synth_ref_timeout=3600),
                        failed_phase="verify")
        self.assertEqual((r.phases, r.from_step, r.config.synth_ref_timeout), (["verify"], None, 7200))

    def test_ladder_order_and_noise(self):
        c = cfg()
        seen = []
        for noise in (60.99, 0.031, None, 0.0072):
            r = self.decide("baseline_noise", "BASELINE_NOISE max_rel_err x is not well below tol 0.02", c,
                            noise=noise, failed_step="smoke")
            self.assertEqual((r.level, r.from_step), ("config", "scaffold"))
            self.assertIn(f"BASELINE_NOISE before: {noise}", r.detail)
            seen.append(r.rung)
            c = r.config
        self.assertEqual(seen, ["aiter_moe_off", "aiter_linear_off", "no_prefix_caching", "sorted_moe_topk"])
        self.assertEqual(c.env["VLLM_ROCM_USE_AITER_MOE"], "0")
        self.assertEqual(c.env["VLLM_ROCM_USE_AITER_LINEAR"], "0")
        self.assertEqual(c.env["MK_SORTED_MOE_TOPK"], "1")
        self.assertIn("--no-enable-prefix-caching", c.effective_serve_flags())
        r = self.decide("baseline_noise", "BASELINE_NOISE ...", c, noise=0.0072)
        self.assertEqual((r.level, r.escalated), ("code", True))

    def test_ladder_skips_satisfied_rungs_and_non_moe(self):
        c = cfg(env={"VLLM_ROCM_USE_AITER_MOE": "0"}, serve_flags=FLAGS + ["--no-enable-prefix-caching"])
        r = self.decide("baseline_noise", "UT_HARNESS_INCOMPLETE: x", c, is_moe=False)
        self.assertEqual(r.rung, "aiter_linear_off")
        r = self.decide("baseline_noise", "UT_HARNESS_INCOMPLETE: x", r.config, is_moe=False)
        self.assertEqual(r.level, "code")           # no MoE rung for a dense layer: ladder done

    def test_ladder_reads_the_kf_spec(self):
        c = cfg(source="kf", kf_pack="/p", serve_flags=[], env={})
        spec = {"env": {"VLLM_ROCM_USE_AITER_MOE": "0"}, "serve_flags": FLAGS}
        r = self.decide("baseline_noise", "BASELINE_NOISE_HINT: ...", c, spec=spec)
        self.assertEqual(r.rung, "aiter_linear_off")
        self.assertEqual(r.config.env, {"VLLM_ROCM_USE_AITER_LINEAR": "0"})

    def test_prefix(self):
        sig = self.t.get("layer_prefix")
        r = self.p.decide(sig, "layer weights do not match", cfg(), self.ctx())
        self.assertEqual(r.level, "prefix")
        r = self.p.prefix_result(sig, cfg(), {"prefix": "language_model.model.layers.4", "method": "builtin_map"})
        self.assertEqual((r.level, r.config.prefix, r.from_step), ("config", "language_model.model.layers.4",
                                                                   "scaffold"))
        r = self.p.prefix_result(sig, cfg(prefix="language_model.model.layers.4"),
                                 {"prefix": "language_model.model.layers.4"})
        self.assertEqual(r.level, "code")           # the prefix is already right: not a config problem
        r = self.p.prefix_result(sig, cfg(), {"prefix": None, "error": "ambiguous"})
        self.assertEqual(r.level, "code")
        # KF without --index: "same prefix" compares against the spec's index default, not ''
        kf = cfg(source="kf", kf_pack="/p", index=None, serve_flags=[], env={})
        r = Planner(self.t).prefix_result(sig, kf, {"prefix": "model.layers.4"}, {"index": 4, "prefix": ""})
        self.assertEqual(r.level, "code")
        r = Planner(self.t).prefix_result(sig, kf, {"prefix": "language_model.model.layers.4", "method": "m"},
                                          {"index": 4, "prefix": ""})
        self.assertEqual((r.level, r.config.prefix), ("config", "language_model.model.layers.4"))

    def test_memory(self):
        c = cfg(serve_flags=["--tensor-parallel-size", "4", "--max-model-len", "1048576"])
        r = self.decide("oom_kv", "HIP out of memory", c)
        self.assertEqual(F.get(r.config.effective_serve_flags(), "--max-model-len"), str(131072 + 8192))
        r = self.decide("oom_kv", "HIP out of memory", r.config)
        self.assertEqual(F.get(r.config.effective_serve_flags(), "--gpu-memory-utilization"), "0.85")
        r2 = self.decide("oom_kv", "larger than the available KV cache memory", r.config)
        self.assertEqual(F.get(r2.config.effective_serve_flags(), "--gpu-memory-utilization"), "0.9")
        r3 = self.decide("oom_kv", "HIP out of memory", r2.config)
        self.assertEqual(r3.level, "none")          # cap 3, escalate give_up

    def test_sglang_ladder_and_memory_use_sglang_knobs(self):
        sg = ["--tp-size", "4", "--context-length", "1048576"]
        c = cfg(serve_flags=list(sg), env={}, framework="sglang")
        r = self.decide("baseline_noise", "BASELINE_NOISE max_rel_err 1.0 is not well below tol 0.02", c,
                        noise=1.0, failed_step="smoke")
        self.assertEqual(r.rung, "no_radix_cache")         # no VLLM_ROCM_USE_AITER_* / --no-enable-prefix-caching
        self.assertEqual(r.config.env, {})
        self.assertIn("--disable-radix-cache", r.config.effective_serve_flags())
        self.assertNotIn("--no-enable-prefix-caching", r.config.effective_serve_flags())
        r = self.decide("baseline_noise", "BASELINE_NOISE ...", r.config, noise=1.0)
        self.assertEqual((r.level, r.escalated), ("code", True))
        self.assertIn("framework sglang", r.detail)
        # the spec's framework wins over the config's (an init path without --framework)
        spec = {"framework": {"name": "sglang"}, "serve_flags": sg, "env": {}, "contexts": [1024, 131072]}
        r = Planner(self.t).decide(self.t.get("oom_kv"), "torch.OutOfMemoryError: HIP out of memory",
                                   cfg(serve_flags=list(sg), env={}), self.ctx(spec=spec))
        flags = r.config.effective_serve_flags()
        self.assertEqual(F.get(flags, "--context-length"), str(131072 + 8192))
        self.assertIsNone(F.get(flags, "--max-model-len"))
        c = cfg(serve_flags=["--tp-size", "4", "--context-length", "139264"], env={}, framework="sglang")
        r = Planner(self.t).decide(self.t.get("oom_kv"), "HIP out of memory", c, self.ctx())
        self.assertEqual(F.get(r.config.effective_serve_flags(), "--mem-fraction-static"), "0.83")
        self.assertIsNone(F.get(r.config.effective_serve_flags(), "--gpu-memory-utilization"))
        r = Planner(self.t).decide(self.t.get("oom_kv"), "HIP out of memory", cfg(framework="trtllm"), self.ctx())
        self.assertEqual(r.level, "none")
        self.assertIn("trtllm", r.reason)

    def test_retry_and_cap(self):
        r = self.decide("timing_contended", "timing contended", cfg(), failed_step="smoke")
        self.assertEqual((r.level, r.from_step, r.phases), ("retry", "smoke", ["run", "verify"]))
        r = self.decide("timing_contended", "timing contended", cfg(), failed_phase="verify")
        self.assertEqual(r.phases, ["verify"])
        r = self.decide("timing_contended", "timing contended", cfg())
        self.assertEqual(r.level, "none")

    def test_code_repair_and_give_up(self):
        r = self.decide("rank_crash", "rank 2 exited -11", cfg())
        self.assertEqual((r.level, r.from_step), ("code", "scaffold"))
        r = self.decide("rank_crash", "rank 2 exited -11", cfg())
        self.assertEqual(r.level, "none")
        r = self.decide("disk_full", "No space left on device", cfg())
        self.assertEqual(r.action, "give_up")
        off = Planner(self.t, code_repair_available=False)
        r = off.decide(self.t.get("import_error"), "ImportError", cfg(), self.ctx())
        self.assertEqual(r.level, "none")
        self.assertIn("off", r.reason)


if __name__ == "__main__":
    unittest.main()
