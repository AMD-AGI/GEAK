"""CPU tests of A3: freeze_regime.py (serve-flag / env overrides, the known deterministic regimes, the
BASELINE_NOISE_HINT line), freeze_layer init --deterministic / deploy_regime, and the smoke's hint."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import freeze_layer as FL  # noqa: E402
import freeze_regime as FR  # noqa: E402

DEPLOY_FLAGS = ["--tensor-parallel-size", "4", "--max-model-len", "139264", "--enable-prefix-caching"]
DEPLOY_ENV = {"VLLM_ROCM_USE_AITER": "1"}
GLM_ENV = {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MOE": "0", "VLLM_ROCM_USE_AITER_LINEAR": "0",
           "MK_SORTED_MOE_TOPK": "1"}


class FlagsTest(unittest.TestCase):
    def test_drop_flag_removes_its_value_in_every_form(self):
        f = ["--a", "1", "--b", "--max-model-len=8", "--c", "x", "--max-model-len", "9", "--d"]
        self.assertEqual(FR.drop_flag(f, "--max-model-len"), ["--a", "1", "--b", "--c", "x", "--d"])
        self.assertEqual(FR.drop_flag(f, "--b"), ["--a", "1", "--max-model-len=8", "--c", "x", "--max-model-len", "9",
                                                  "--d"])
        self.assertEqual(FR.drop_flag(["--x", "-1", "--y"], "--x"), ["--y"])   # a negative number is a value
        self.assertEqual(FR.drop_flag(f, "--absent"), f)

    def test_set_flag_replaces_in_place_or_appends(self):
        f = ["--tp", "4", "--max-model-len=8", "--z"]
        self.assertEqual(FR.set_flag(f, "--max-model-len=16"), ["--tp", "4", "--max-model-len", "16", "--z"])
        self.assertEqual(FR.set_flag(f, "--new=1"), f + ["--new", "1"])
        self.assertEqual(FR.set_flag(f, "--z"), f)
        self.assertEqual(FR.set_flag(f, "--w"), f + ["--w"])
        # BooleanOptionalAction pairs: one replaces the other
        self.assertEqual(FR.set_flag(DEPLOY_FLAGS, "--no-enable-prefix-caching"),
                         DEPLOY_FLAGS[:-1] + ["--no-enable-prefix-caching"])
        self.assertEqual(FR.set_flag(["--no-enable-prefix-caching"], "--enable-prefix-caching"),
                         ["--enable-prefix-caching"])
        with self.assertRaises(FR.RegimeError):
            FR.set_flag(f, "oops")

    def test_flag_value(self):
        f = ["--a", "1", "--b", "--c=x", "--a", "2"]
        self.assertEqual(FR.flag_value(f, "--a"), "2")
        self.assertIs(FR.flag_value(f, "--b"), True)
        self.assertEqual(FR.flag_value(f, "--c"), "x")
        self.assertIsNone(FR.flag_value(f, "--d"))


class ComposeTest(unittest.TestCase):
    def test_nothing_applied_is_the_deployment_regime(self):
        flags, env, applied = FR.compose(DEPLOY_FLAGS, DEPLOY_ENV, [("pack", {}), ("cli", FR.cli_override())])
        self.assertEqual((flags, env, applied), (DEPLOY_FLAGS, DEPLOY_ENV, []))

    def test_order_and_record(self):
        pack = {"env": {"VLLM_ROCM_USE_AITER_MOE": "0"}, "drop_flags": ["--enable-prefix-caching"]}
        cli = FR.cli_override(env_items=["VLLM_ROCM_USE_AITER_MOE=1", "X=2"], drop_env=["VLLM_ROCM_USE_AITER"],
                              drop_flags=["--max-model-len"], serve_flags=["--no-enable-prefix-caching",
                                                                           "--tensor-parallel-size=4"])
        flags, env, applied = FR.compose(DEPLOY_FLAGS, DEPLOY_ENV, [("pack", pack), ("cli", cli)])
        self.assertEqual(env, {"VLLM_ROCM_USE_AITER_MOE": "1", "X": "2"})     # the explicit flag wins
        self.assertEqual(flags, ["--tensor-parallel-size", "4", "--no-enable-prefix-caching"])
        self.assertEqual([a["source"] for a in applied], ["pack", "cli"])
        self.assertEqual(applied[0]["env"], {"VLLM_ROCM_USE_AITER_MOE": "0"})

    def test_bad_overrides(self):
        for ov, msg in (([], "is an object"), ({"envs": {}}, "unknown keys"), ({"env": [1]}, "env is not"),
                        ({"drop_flags": ["x"]}, "does not start")):
            with self.subTest(ov=ov), self.assertRaisesRegex(FR.RegimeError, msg):
                FR.compose([], {}, [("pack", ov)])
        with self.assertRaisesRegex(FR.RegimeError, "K=V"):
            FR.cli_override(env_items=["NOEQ"])


class TableTest(unittest.TestCase):
    def test_glm_gfx942_is_the_verified_entry(self):
        e = FR.lookup("vllm", "Glm5NextForConditionalGeneration", "gfx942")
        self.assertEqual(e["key"], "glm5next-gfx942-vllm")
        self.assertTrue(e["verified"])
        ov = FR.deterministic_override("vllm", "Glm5NextForConditionalGeneration", "gfx942")
        flags, env, applied = FR.compose(DEPLOY_FLAGS, DEPLOY_ENV, [("deterministic", ov)])
        self.assertEqual(env, GLM_ENV)
        self.assertEqual(flags, ["--tensor-parallel-size", "4", "--max-model-len", "139264",
                                 "--no-enable-prefix-caching"])
        self.assertEqual((applied[0]["key"], applied[0]["verified"]), ("glm5next-gfx942-vllm", True))

    def test_other_arch_gets_the_unverified_generic_entry_and_sglang_none(self):
        e = FR.lookup("vllm", "DeepseekV4ForCausalLM", "gfx950")
        self.assertEqual((e["key"], e["verified"]), ("vllm-rocm-generic", False))
        self.assertIsNone(FR.lookup("vllm", "X", "gfx1100"))
        with self.assertRaisesRegex(FR.RegimeError, "no known deterministic"):
            FR.deterministic_override("sglang", "X", "gfx942")
        with self.assertRaisesRegex(FR.RegimeError, "gfx is unknown"):
            FR.lookup("vllm", "Glm5NextForConditionalGeneration", "")

    def test_table_entries_are_valid_overrides(self):
        for e in FR.load_table():
            FR.check_override({k: e[k] for k in FR.OVERRIDE_KEYS if k in e}, e["key"])


class NoiseHintTest(unittest.TestCase):
    def test_order_moe_then_linear_then_prefix_caching(self):
        rem = [r["what"] for r in FR.noise_remedies(DEPLOY_FLAGS, DEPLOY_ENV)]
        self.assertEqual(rem, ["VLLM_ROCM_USE_AITER_MOE=0 (with MK_SORTED_MOE_TOPK=1)", "VLLM_ROCM_USE_AITER_LINEAR=0",
                               "--no-enable-prefix-caching"])
        h = FR.noise_hint(DEPLOY_FLAGS, DEPLOY_ENV)
        self.assertTrue(h.startswith("BASELINE_NOISE_HINT: "))
        self.assertLess(h.index("VLLM_ROCM_USE_AITER_MOE=0"), h.index("VLLM_ROCM_USE_AITER_LINEAR=0"))
        self.assertLess(h.index("VLLM_ROCM_USE_AITER_LINEAR=0"), h.index("--no-enable-prefix-caching"))
        self.assertNotIn("\n", h)

    def test_only_what_is_not_applied(self):
        env = dict(DEPLOY_ENV, VLLM_ROCM_USE_AITER_MOE="0")
        self.assertEqual([r["what"] for r in FR.noise_remedies(DEPLOY_FLAGS, env)],
                         ["MK_SORTED_MOE_TOPK=1", "VLLM_ROCM_USE_AITER_LINEAR=0", "--no-enable-prefix-caching"])
        glm_flags = DEPLOY_FLAGS[:-1] + ["--no-enable-prefix-caching"]
        self.assertEqual(FR.noise_remedies(glm_flags, GLM_ENV), [])
        self.assertIn("already", FR.noise_hint(glm_flags, GLM_ENV))
        # AITER off as a whole: its sub-switches count as off (the native grouped top-k still wants the sorted order)
        self.assertEqual([r["what"] for r in FR.noise_remedies(["--no-enable-prefix-caching"], {})],
                         ["MK_SORTED_MOE_TOPK=1"])
        # a later --enable-prefix-caching wins over an earlier --no-
        self.assertEqual([r["what"] for r in FR.noise_remedies(["--no-enable-prefix-caching",
                                                                "--enable-prefix-caching"], GLM_ENV)],
                         ["--no-enable-prefix-caching"])
        self.assertTrue(FR.noise_hint([], {}, "sglang").startswith("BASELINE_NOISE_HINT: "))

    GOOD = ("CORRECTNESS: PASS\ncase w1_ctx1024: native=1 cand=1 speedup=1.002 rank_ms=[1]\n"
            'GEAK_TIMING_RECEIPT: {"all_primed": true}\nBASELINE_NOISE: {"max_rel_err": 0.0, "cases": 4}\n')

    def test_smoke_verdict_adds_the_hint_line_on_noise_only(self):
        spec = {"serve_flags": DEPLOY_FLAGS, "env": DEPLOY_ENV, "framework": {"name": "vllm"}}
        ok, why = FL.smoke_verdict(self.GOOD, 0.02, regime=spec)
        self.assertEqual((ok, why), (True, ""))
        noisy = self.GOOD.replace('"max_rel_err": 0.0', '"max_rel_err": 60.99')
        ok, why = FL.smoke_verdict(noisy, 0.02, regime=spec)
        self.assertFalse(ok)
        first, hint = why.split("\n")
        self.assertIn("BASELINE_NOISE max_rel_err 60.99", first)
        self.assertTrue(hint.startswith("BASELINE_NOISE_HINT: "))
        self.assertIn("VLLM_ROCM_USE_AITER_MOE=0", hint)
        ok, why = FL.smoke_verdict(noisy, 0.02)            # no regime: the hint lists everything
        self.assertIn("\nBASELINE_NOISE_HINT: ", why)
        ok, why = FL.smoke_verdict(self.GOOD.replace("PASS", "FAIL"), 0.02, regime=spec)
        self.assertNotIn("BASELINE_NOISE_HINT", why)

    def test_step_smoke_puts_the_hint_on_its_own_line(self):
        task = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, task)
        FL._write_json(os.path.join(task, "freeze_spec.json"),
                       {"kind": "k", "target": "m:C", "ut_mode": "lite", "input_source": "prefix",
                        "serve_flags": DEPLOY_FLAGS, "env": DEPLOY_ENV})
        FL._write_json(os.path.join(task, "meta.json"), {"tol": 0.02})
        d = FL.Driver(task)
        d._locked = lambda cmd, group: cmd
        d._run = lambda cmd, name, **kw: (0, self.GOOD.replace('"max_rel_err": 0.0', '"max_rel_err": 0.5'), "/x.out")
        ok, detail = d.step_smoke()
        self.assertFalse(ok)
        lines = detail.splitlines()
        self.assertTrue(lines[0].endswith("; see /x.out"))
        self.assertTrue(lines[1].startswith("BASELINE_NOISE_HINT: "))


class InitTest(unittest.TestCase):
    def setUp(self):
        env = unittest.mock.patch.dict(os.environ, {"MK_FW_DETECT": "off"})
        env.start()
        self.addCleanup(env.stop)
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.model = os.path.join(self.tmp, "model")
        os.makedirs(self.model)
        with open(os.path.join(self.model, "config.json"), "w") as fh:
            json.dump({"architectures": ["Glm5NextForConditionalGeneration"]}, fh)

    def _init(self, *extra, flags=DEPLOY_FLAGS, env=DEPLOY_ENV, task=None):
        task = task or os.path.join(self.tmp, "task")
        argv = ["init", "--task", task, "--ut-mode", "lite", "--kind", "kda_moe", "--target", "m.x:Layer",
                "--index", "4", "--layer-indices", "4,5", "--model", self.model, "--tp", "4", "--tp-groups",
                "0+1+2+3", "--gpu-pool", "0", "--contexts", "1024", "--framework", "vllm", "--gpu-lock",
                os.path.join(self.tmp, "lock.sh")] + list(extra)
        for k, v in env.items():
            argv += ["--env", f"{k}={v}"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(FL.main(argv + ["--"] + list(flags)), 0)
        with open(os.path.join(task, "freeze_spec.json")) as fh:
            return json.load(fh)

    def test_default_deploy_regime_is_the_given_one(self):
        spec = self._init()
        self.assertEqual(spec["deploy_regime"], {"serve_flags": DEPLOY_FLAGS, "env": DEPLOY_ENV})
        self.assertEqual((spec["serve_flags"], spec["env"]), (DEPLOY_FLAGS, DEPLOY_ENV))
        self.assertNotIn("freeze_overrides", spec)
        self.assertNotIn("preflight", spec)

    def test_deterministic_freezes_glm_under_the_verified_regime(self):
        spec = self._init("--gfx", "gfx942", "--deterministic")
        self.assertEqual(spec["env"], GLM_ENV)
        self.assertIn("--no-enable-prefix-caching", spec["serve_flags"])
        self.assertNotIn("--enable-prefix-caching", spec["serve_flags"])
        self.assertEqual(spec["deploy_regime"], {"serve_flags": DEPLOY_FLAGS, "env": DEPLOY_ENV})
        self.assertEqual(spec["freeze_overrides"][0]["source"], "deterministic")
        self.assertEqual(spec["freeze_overrides"][0]["key"], "glm5next-gfx942-vllm")

    def test_deterministic_without_gfx_or_known_entry_is_an_error(self):
        with self.assertRaisesRegex(SystemExit, "gfx is unknown"):
            self._init("--deterministic")
        with self.assertRaisesRegex(SystemExit, "no known deterministic"):
            self._init("--gfx", "gfx1100", "--deterministic")

    def test_deterministic_without_gfx_reads_the_plan_draft(self):
        """Review A3 #4: the GUIDE's init passes no --gfx; freeze_plan's <eval>/plan_draft.json has device.gfx (with
        target features, normalized)."""
        ev = os.path.join(self.tmp, "eval")
        os.makedirs(os.path.join(ev, "layers"))
        with open(os.path.join(ev, "plan_draft.json"), "w") as fh:
            json.dump({"device": {"gfx": "gfx942:sramecc+:xnack-"}}, fh)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            spec = self._init("--deterministic", task=os.path.join(ev, "layers", "kda_moe"))
        self.assertEqual(spec["freeze_overrides"][0]["key"], "glm5next-gfx942-vllm")
        self.assertEqual(spec["env"], GLM_ENV)
        self.assertIn("plan_draft.json", err.getvalue())

    def test_gfx_with_target_features_matches_the_exact_entry(self):
        self.assertEqual(FR.normalize_gfx("gfx942:sramecc+:xnack-"), "gfx942")
        self.assertEqual(FR.normalize_gfx(None), "")
        e = FR.lookup("vllm", "Glm5NextForConditionalGeneration", "gfx942:sramecc+:xnack-")
        self.assertEqual((e["key"], e["verified"]), ("glm5next-gfx942-vllm", True))
        self.assertEqual(FR.plan_gfx(os.path.join(self.tmp, "nowhere", "t")), ("", ""))

    def test_explicit_deploy_regime_and_no_preflight(self):
        dep = {"serve_flags": ["--x"], "env": {"A": "1"}}
        spec = self._init("--deploy-regime", json.dumps(dep), "--no-preflight")
        self.assertEqual(spec["deploy_regime"], dep)
        self.assertIs(spec["preflight"], False)
        with self.assertRaisesRegex(SystemExit, "a regime is"):
            self._init("--deploy-regime", json.dumps({"env": {}}))

    def test_meta_carries_the_deploy_regime(self):
        spec = self._init("--gfx", "gfx942", "--deterministic")
        task = os.path.join(self.tmp, "task")
        d = FL.Driver(task)
        with unittest.mock.patch.object(FL, "deployed_regime", lambda *a, **k: {"env": spec["env"]}), \
                unittest.mock.patch.object(FL, "engine_kwargs", lambda *a, **k: {}):
            meta = d._base_meta(["python", "-m", "x"], {}, None)
        self.assertEqual(meta["deploy_regime"], spec["deploy_regime"])
        self.assertEqual(meta["freeze_overrides"], spec["freeze_overrides"])
        self.assertEqual(meta["regime"]["env"], GLM_ENV)


if __name__ == "__main__":
    unittest.main()
