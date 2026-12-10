"""CPU tests of A3 in ``freeze_plan.py from-kf``: --env / --drop-env / --drop-flag / --serve-flag, the pack's
regime.freeze_overrides, --deterministic, --widths / --contexts, and the deployment regime kept in the spec
(``deploy_regime`` + ``kf.deploy_regime``). Without any of them the spec is the direct path's (test_freeze_plan_from_kf)."""

import contextlib
import io
import json
import os
import shlex
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import test_freeze_plan_from_kf as base  # noqa: E402  (its sys.path setup; module import: its tests are not re-collected)

FP = base.FP


class FromKfRegimeTest(unittest.TestCase):
    setUp = base.FromKfTest.setUp
    tearDown = base.FromKfTest.tearDown
    _edit = base.FromKfTest._edit
    _run = base.FromKfTest._run
    _direct = base.FromKfTest._direct
    _kf_workload = base.FromKfTest._kf_workload

    def _deploy(self):
        r = self.meta["regime"]
        return {"serve_flags": shlex.split(r["serve_flags"]), "env": {k: str(v) for k, v in r["env"].items()}}

    def test_no_override_keeps_the_deployment_regime_in_both(self):
        spec = self._run()
        dep = self._deploy()
        self.assertEqual(spec["deploy_regime"], dep)
        self.assertEqual(spec["kf"]["deploy_regime"], dep)
        self.assertEqual((spec["serve_flags"], spec["env"]), (dep["serve_flags"], dep["env"]))
        self.assertNotIn("freeze_overrides", spec)
        self.assertNotIn("grid_override", spec["kf"])

    def test_cli_overrides_change_the_freeze_regime_only(self):
        dep = self._deploy()
        flag = next(f for f in dep["serve_flags"] if f.startswith("--") and "=" not in f)
        spec = self._run("--env", "NEW_K=1", "--env", "SGLANG_USE_AITER=0", "--drop-flag", flag,
                         "--serve-flag", "--max-running-requests=7", "--serve-flag", "--some-switch")
        self.assertEqual(spec["env"], dict(dep["env"], NEW_K="1", SGLANG_USE_AITER="0"))
        self.assertNotIn(flag, spec["serve_flags"])
        i = spec["serve_flags"].index("--max-running-requests")
        self.assertEqual(spec["serve_flags"][i + 1], "7")
        self.assertEqual(spec["serve_flags"][-1], "--some-switch")
        self.assertEqual(spec["deploy_regime"], dep)
        self.assertEqual(spec["kf"]["deploy_regime"], dep)
        self.assertEqual(spec["kf"]["regime"], self.meta["regime"])
        self.assertEqual([o["source"] for o in spec["freeze_overrides"]], ["cli"])
        self.assertEqual(spec["workload"], self._kf_workload())

    def test_pack_freeze_overrides_then_cli(self):
        self._edit(lambda m: m["regime"].update(freeze_overrides={"env": {"A": "pack", "B": "pack"},
                                                                  "drop_env": ["SGLANG_USE_AITER"]}))
        spec = self._run("--env", "B=cli")
        self.assertEqual((spec["env"]["A"], spec["env"]["B"]), ("pack", "cli"))
        self.assertNotIn("SGLANG_USE_AITER", spec["env"])
        self.assertEqual(spec["deploy_regime"]["env"]["SGLANG_USE_AITER"], "1")
        self.assertEqual([o["source"] for o in spec["freeze_overrides"]], ["pack", "cli"])
        self._edit(lambda m: m["regime"].update(freeze_overrides={"bogus": 1}))
        with self.assertRaisesRegex(SystemExit, "unknown keys"):
            self._run()

    def test_deterministic_needs_a_known_entry(self):
        # the fixture is an SGLang pack: no deterministic regime is known for it
        with self.assertRaisesRegex(SystemExit, "no known deterministic"):
            self._run("--deterministic")

    def test_deterministic_glm_vllm(self):
        with open(os.path.join(self.model, "config.json"), "w") as fh:
            json.dump({"architectures": ["Glm5NextForConditionalGeneration"]}, fh)

        def vllm(m):
            m["regime"].update(framework="vllm", env={"VLLM_ROCM_USE_AITER": "1"},
                               serve_flags="--tensor-parallel-size 2 --max-model-len 300000 --enable-prefix-caching")
            m["framework"] = dict(m["framework"], name="vllm")
            m["gfx"] = "gfx942"
        self._edit(vllm)
        spec = self._run("--deterministic", "--env", "VLLM_ROCM_USE_AITER_LINEAR=1")
        self.assertEqual(spec["env"], {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MOE": "0",
                                       "VLLM_ROCM_USE_AITER_LINEAR": "1", "MK_SORTED_MOE_TOPK": "1"})
        self.assertEqual(spec["serve_flags"], ["--tensor-parallel-size", "2", "--max-model-len", "300000",
                                               "--no-enable-prefix-caching"])
        self.assertEqual(spec["deploy_regime"], {"serve_flags": ["--tensor-parallel-size", "2", "--max-model-len",
                                                                 "300000", "--enable-prefix-caching"],
                                                 "env": {"VLLM_ROCM_USE_AITER": "1"}})
        self.assertEqual([(o["source"], o.get("key")) for o in spec["freeze_overrides"]],
                         [("deterministic", "glm5next-gfx942-vllm"), ("cli", None)])

    def test_deterministic_pack_without_gfx_reads_the_plan_draft(self):
        """Review A3 #4: a pack without meta.gfx; the run's plan_draft.json has the full target name."""
        with open(os.path.join(self.model, "config.json"), "w") as fh:
            json.dump({"architectures": ["Glm5NextForConditionalGeneration"]}, fh)

        def vllm(m):
            m["regime"].update(framework="vllm", env={}, serve_flags="--tensor-parallel-size 2")
            m["framework"] = dict(m["framework"], name="vllm")
            m.pop("gfx", None)
        self._edit(vllm)
        ev = os.path.join(self.tmp, "eval")
        os.makedirs(os.path.join(ev, "layers"))
        with open(os.path.join(ev, "plan_draft.json"), "w") as fh:
            json.dump({"device": {"gfx": "gfx942:sramecc+:xnack-"}}, fh)
        with contextlib.redirect_stderr(io.StringIO()):
            spec = self._run("--deterministic", out=os.path.join(ev, "layers", "k", "freeze_spec.json"))
        self.assertEqual(spec["freeze_overrides"][0]["key"], "glm5next-gfx942-vllm")

    def test_widths_contexts_override_the_grid(self):
        m = self.meta
        w0, c0 = m["cases"][0]["width"], m["cases"][0]["context"]
        spec = self._run("--widths", str(w0), "--contexts", f"{c0},1024")
        self.assertEqual((spec["widths"], spec["contexts"]), ([w0], [c0, 1024]))
        g = spec["kf"]["grid_override"]
        self.assertEqual((g["widths"], g["contexts"]), ([w0], [c0, 1024]))
        kept = [c for c in m["cases"] if c["width"] == w0 and c["context"] in (c0, 1024)]
        self.assertEqual(spec["kf"]["cases"], kept)
        self.assertEqual(len(g["dropped_cases"]), len(m["cases"]) - len(kept))
        with open(spec["workload"]) as fh:
            wl = json.load(fh)
        self.assertAlmostEqual(sum(wl["weights"].values()), 1.0, places=12)
        self.assertIn("--widths", wl["normalization"])
        self.assertGreater(len(kept), 0)
        # ctx 1024 has no pack case: no grid point may get weight 0 (it would be timed and never counted)
        self.assertEqual(g["missing_points"], [[w0, 1024]])
        self.assertEqual(g["weighting"], "uniform")
        self.assertEqual(wl["weights"], {f"w{w0}_ctx{c0}": 0.5, f"w{w0}_ctx1024": 0.5})
        self.assertIn("uniform", wl["normalization"])
        self.assertEqual(wl["grid_override"]["missing_points"], [[w0, 1024]])
        with self.assertRaisesRegex(SystemExit, "positive integers"):
            self._run("--widths", "0")
        with self.assertRaisesRegex(SystemExit, "integers"):
            self._run("--contexts", "a,b")

    def test_grid_covered_by_the_pack_keeps_its_weights(self):
        m = self.meta
        w0, c0 = m["cases"][0]["width"], m["cases"][0]["context"]
        spec = self._run("--widths", str(w0), "--contexts", str(c0))
        g = spec["kf"]["grid_override"]
        self.assertEqual((g["missing_points"], g["weighting"]), ([], "pack"))
        with open(spec["workload"]) as fh:
            wl = json.load(fh)
        self.assertEqual(wl["weights"], {f"w{w0}_ctx{c0}": 1.0})
        self.assertAlmostEqual(g["dropped_weight"], sum(c["weight"] for c in m["cases"])
                               - sum(c["weight"] for c in m["cases"] if (c["width"], c["context"]) == (w0, c0)))
        self.assertIn(f"dropped pack weight {g['dropped_weight']:g}", wl["normalization"])

    def test_grid_without_any_pack_case_is_explicitly_uniform(self):
        """The GLM flow: the pack's contexts are long, the freeze grid short; no kept case. Not a silent default."""
        w0 = self.meta["cases"][0]["width"]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            spec = self._run("--widths", str(w0), "--contexts", "777,1024")
        g = spec["kf"]["grid_override"]
        self.assertEqual(spec["kf"]["cases"], [])
        self.assertEqual((g["weighting"], g["missing_points"]), ("uniform", [[w0, 777], [w0, 1024]]))
        self.assertIn("no pack case kept", g["why"])
        self.assertIn("WARNING", err.getvalue())
        with open(spec["workload"]) as fh:
            wl = json.load(fh)
        self.assertEqual(wl["weights"], {f"w{w0}_ctx777": 0.5, f"w{w0}_ctx1024": 0.5})
        self.assertIn("uniform", wl["normalization"])
        self.assertAlmostEqual(wl["grid_override"]["dropped_weight"], sum(c["weight"] for c in self.meta["cases"]))

    def test_grid_with_decode_exclusion_records_both(self):
        """K3 + --widths / --contexts: the normalization names the grid and dropped_weight is recorded."""
        def fn(m):
            for i, c in enumerate(m["cases"]):
                c["step_type"] = "decode" if i < 4 else "target_verify"
        self._edit(fn)
        with open(os.path.join(self.pack, "meta.json")) as fh:
            m = json.load(fh)
        dec = m["cases"][:4]
        w0, c0 = dec[0]["width"], dec[0]["context"]
        spec = self._run("--widths", str(w0), "--contexts", str(c0))
        kf = spec["kf"]
        with open(spec["workload"]) as fh:
            wl = json.load(fh)
        self.assertIn("decode cases inside --widths x --contexts", wl["normalization"])
        self.assertIn("dropped pack weight", wl["normalization"])
        self.assertEqual(wl["excluded_weight"], kf["excluded_weight"])
        self.assertAlmostEqual(wl["grid_override"]["dropped_weight"], kf["grid_override"]["dropped_weight"])
        self.assertAlmostEqual(sum(wl["weights"].values()), 1.0, places=12)

    def test_no_preflight_is_passed_to_init(self):
        self.assertIs(self._run("--no-preflight")["preflight"], False)
        self.assertNotIn("preflight", self._run())


if __name__ == "__main__":
    unittest.main()
