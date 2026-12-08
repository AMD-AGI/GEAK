"""CPU tests of the synth_ref generation timeout (A1): resolve_timeout precedence, the estimate, the
``SYNTH_REF_TIMEOUT:`` failure (build / CLI / freeze_layer's capture step), and init / from-kf / meta carrying
``synth_ref_timeout``."""

import contextlib
import io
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
sys.path.insert(0, _HERE)

import freeze_layer as FL  # noqa: E402
import freeze_plan as FP  # noqa: E402
import synth_ref as SR  # noqa: E402
from test_synth_ref import _lite_task  # noqa: E402


def _task(d, cases, index=3):
    os.makedirs(d, exist_ok=True)
    json.dump({"ut_mode": "lite", "tp": 1, "representative_index": index}, open(os.path.join(d, "meta.json"), "w"))
    json.dump({"layer_cases": [{"sig": f"w{w}_ctx{c}", "width": w, "ctx": c, "steps": 7, "seeds": [0] * n}
                               for w, c, n in cases]}, open(os.path.join(d, "ut_manifest.json"), "w"))
    return d


class ResolveTimeoutTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(SR.TIMEOUT_ENV, None)
        self.task = _task(os.path.join(self.tmp, "t"), [(1, 1024, 1)])

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_precedence(self):
        meta = {"synth_ref_timeout": 5000, "representative_index": 3}
        os.environ[SR.TIMEOUT_ENV] = "7000"
        self.assertEqual(SR.resolve_timeout(self.task, meta, explicit=9000), (9000, "explicit --timeout"))
        self.assertEqual(SR.resolve_timeout(self.task, meta), (7000, "$MK_SYNTH_REF_TIMEOUT"))
        os.environ[SR.TIMEOUT_ENV] = ""     # empty = unset
        self.assertEqual(SR.resolve_timeout(self.task, meta), (5000, "meta.synth_ref_timeout"))
        del os.environ[SR.TIMEOUT_ENV]
        self.assertEqual(SR.resolve_timeout(self.task, meta), (5000, "meta.synth_ref_timeout"))
        sec, src = SR.resolve_timeout(self.task, {"representative_index": 3})
        self.assertTrue(src.startswith("estimate"), src)
        self.assertEqual(sec, SR.estimate_timeout(self.task, {"representative_index": 3})[0])
        # meta read from the task when not passed
        json.dump({"ut_mode": "lite", "synth_ref_timeout": 4321}, open(os.path.join(self.task, "meta.json"), "w"))
        self.assertEqual(SR.resolve_timeout(self.task), (4321, "meta.synth_ref_timeout"))

    def test_explicit_below_the_floor_is_kept(self):
        # an explicit value is the user's (e.g. a fault-injection run): no floor
        self.assertEqual(SR.resolve_timeout(self.task, {}, explicit=5)[0], 5)
        os.environ[SR.TIMEOUT_ENV] = "60"
        self.assertEqual(SR.resolve_timeout(self.task, {})[0], 60)

    def test_invalid_values_are_errors(self):
        for bad in ("abc", "0", "-5", "inf"):
            os.environ[SR.TIMEOUT_ENV] = bad
            with self.assertRaises(SR.LiteRefError) as cm:
                SR.resolve_timeout(self.task, {"synth_ref_timeout": 5000})
            self.assertIn(SR.TIMEOUT_ENV, str(cm.exception))
        del os.environ[SR.TIMEOUT_ENV]
        with self.assertRaises(SR.LiteRefError):
            SR.resolve_timeout(self.task, {"synth_ref_timeout": "x"})
        with self.assertRaises(SR.LiteRefError):
            SR.resolve_timeout(self.task, {}, explicit=0)


class EstimateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.n = 0

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _est(self, cases, index=3):
        self.n += 1
        return SR.estimate_timeout(_task(os.path.join(self.tmp, str(self.n)), cases, index))[0]

    def test_floor(self):
        self.assertEqual(self._est([(1, 64, 1)]), SR.TIMEOUT_FLOOR_S)
        self.assertEqual(SR.estimate_timeout(_task(os.path.join(self.tmp, "e"), []), {})[0], SR.TIMEOUT_FLOOR_S)
        # the GLM-5.3-Flash layer 4 grid that built in 95 s: the floor
        self.assertEqual(self._est([(1, c, 1) for c in (1024, 20480, 131072)], index=4), SR.TIMEOUT_FLOOR_S)

    def test_monotonic(self):
        base = [(6, 184521, 1), (6, 219418, 1)]
        e0 = self._est(base, index=4)
        self.assertGreater(e0, SR.TIMEOUT_FLOOR_S)
        self.assertGreater(self._est(base + [(6, 289712, 1)], index=4), e0)          # more cases
        self.assertGreater(self._est([(12, 184521, 1), (6, 219418, 1)], index=4), e0)  # wider
        self.assertGreater(self._est([(6, 250000, 1), (6, 219418, 1)], index=4), e0)   # longer context
        self.assertGreater(self._est([(6, 184521, 2), (6, 219418, 1)], index=4), e0)   # more seeds
        self.assertGreater(self._est(base, index=20), e0)                               # more prefix layers
        # the pack that ran past 3600 s (widths 6/12/18 x 184521/219418/289712): hours, not one
        big = self._est([(w, c, 1) for w in (6, 12, 18) for c in (184521, 219418, 289712)], index=4)
        self.assertGreater(big, 4 * SR.TIMEOUT_FLOOR_S)
        self.assertEqual(big % 60, 0)

    def test_sglang_counts_the_kept_layer_after_l(self):
        # SGLang's cut keeps layer L+1 (prefix_live_sglang.keep_layers): one more prefix layer than vLLM
        d = _task(os.path.join(self.tmp, "fw"), [(6, 184521, 1)], index=4)
        meta = json.load(open(os.path.join(d, "meta.json")))
        sec_v, det_v = SR.estimate_timeout(d, dict(meta, framework={"name": "vllm"}))
        self.assertEqual(det_v["layers"], 5)
        self.assertEqual(SR.estimate_timeout(d, meta)[1]["layers"], 5)          # no framework record: vLLM
        for fw in ({"name": "sglang"}, "SGLang"):
            sec_s, det_s = SR.estimate_timeout(d, dict(meta, framework=fw))
            self.assertEqual(det_s["layers"], 6)
            self.assertGreater(det_s["raw_s"], det_v["raw_s"])
            self.assertGreaterEqual(sec_s, sec_v)
        self.assertEqual(SR.estimate_timeout(d, dict(meta, regime={"framework": "sglang"}))[1]["layers"], 6)

    def test_meta_grid_without_a_manifest(self):
        d = os.path.join(self.tmp, "nomani")
        os.makedirs(d)
        small = SR.estimate_timeout(d, {"widths": [1], "context_buckets": [1024]})
        large = SR.estimate_timeout(d, {"widths": [8, 16], "context_buckets": [262144, 524288],
                                        "representative_index": 4})
        self.assertEqual(small[0], SR.TIMEOUT_FLOOR_S)
        self.assertEqual(large[1]["runs"], 4)
        self.assertGreater(large[0], small[0])


class TimeoutFailureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(SR.TIMEOUT_ENV, None)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_message(self):
        m = SR.timeout_message(3601.4, 3600, "estimate (3 runs)", "pool synth_ref: setup exceeded 3600s")
        self.assertTrue(m.startswith("SYNTH_REF_TIMEOUT: "), m)
        self.assertNotIn("\n", m)
        for part in ("elapsed 3601 s", "limit 3600 s", "estimate (3 runs)", "MK_SYNTH_REF_TIMEOUT=7200",
                     "--synth-ref-timeout", "--timeout", "--from capture", "setup exceeded"):
            self.assertIn(part, m)
        self.assertEqual(SR.TIMEOUT_TOKEN, FL.SYNTH_REF_TIMEOUT_TOKEN)

    def test_message_for_an_explicit_timeout_says_raise_the_timeout(self):
        # nothing overrides an explicit --timeout: exporting the env var would not help
        m = SR.timeout_message(10.2, 9, "explicit --timeout")
        self.assertTrue(m.startswith("SYNTH_REF_TIMEOUT: "), m)
        self.assertNotIn("\n", m)
        self.assertIn("rerun with a larger --timeout (e.g. --timeout 3600)", m)
        self.assertNotIn("export", m)
        for src in ("$MK_SYNTH_REF_TIMEOUT", "meta.synth_ref_timeout", "estimate (1 runs)"):
            self.assertIn("export MK_SYNTH_REF_TIMEOUT=", SR.timeout_message(1, 3600, src))

    def _fake_task(self):
        t, _ = _lite_task(os.path.join(self.tmp, "task"))
        meta = json.load(open(os.path.join(t, "meta.json")))
        meta["tp"] = 1
        json.dump(meta, open(os.path.join(t, "meta.json"), "w"))
        os.makedirs(os.path.join(t, "baseline_overlay"))
        # the vendored mp_harness / tp_group_lock, stubbed: the pool's setup runs out of time
        with open(os.path.join(t, "mp_harness.py"), "w") as fh:
            fh.write(textwrap.dedent('''
                SEEN = {}
                class RankPool:
                    def __init__(self, task, overlay, *, label="", timeout=3600, **kw):
                        SEEN["timeout"] = timeout
                        self.label, self.timeout = label, timeout
                    def wait_ready(self):
                        raise TimeoutError(f"pool {self.label}: setup exceeded {self.timeout}s")
                    def close(self, kill=False):
                        pass
                '''))
        with open(os.path.join(t, "tp_group_lock.py"), "w") as fh:
            fh.write("def widen(task, tp):\n    return None, None\n")
        return t

    def test_build_raises_one_line_with_the_source(self):
        t = self._fake_task()
        os.environ[SR.TIMEOUT_ENV] = "4242"
        with self.assertRaises(SR.SynthRefTimeout) as cm:
            SR.build(t, widen=False)
        m = str(cm.exception)
        self.assertTrue(m.startswith("SYNTH_REF_TIMEOUT: "), m)
        self.assertIn("limit 4242 s (source: $MK_SYNTH_REF_TIMEOUT)", m)
        self.assertIn("setup exceeded 4242s", m)
        self.assertIsInstance(cm.exception, SR.LiteRefError)   # callers catching LiteRefError still do
        with self.assertRaises(SR.SynthRefTimeout) as cm:
            SR.build(t, widen=False, timeout=7)
        self.assertIn("limit 7 s (source: explicit --timeout)", str(cm.exception))

    def test_cli_prints_the_line_and_capture_surfaces_it(self):
        t = self._fake_task()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = SR.main(["build", "--task", t, "--timeout", "9"])
        self.assertEqual(rc, 1)
        text = out.getvalue()
        self.assertIn("SYNTH_REF_BUILD: FAIL", text)
        line = FL.synth_ref_timeout_line(text)
        self.assertIsNotNone(line)
        self.assertTrue(line.startswith("SYNTH_REF_TIMEOUT: elapsed "), line)
        self.assertIn("limit 9 s", line)
        self.assertIsNone(FL.synth_ref_timeout_line("SYNTH_REF_BUILD: FAIL\n{\"error\": \"x\"}"))


class SpecMetaTest(unittest.TestCase):
    INIT = ["init", "--kind", "k", "--target", "m:C", "--index", "1", "--layer-indices", "1", "--model", "/m",
            "--tp", "1", "--tp-groups", "0", "--gpu-pool", "0", "--contexts", "1024", "--gpu-lock", "/bin/true"]

    def setUp(self):
        self.task = tempfile.mkdtemp()
        env = mock.patch.dict(os.environ, {"MK_FW_DETECT": "off"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(SR.TIMEOUT_ENV, None)   # a caller's export must not decide the resolution under test

    def tearDown(self):
        shutil.rmtree(self.task)

    def _init(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                rc = FL.main(self.INIT + ["--task", self.task] + list(extra) + ["--", "--enforce-eager"])
            except SystemExit as exc:
                rc = exc.code
        spec = json.load(open(os.path.join(self.task, "freeze_spec.json"))) if rc == 0 else None
        return rc, spec

    def test_init_writes_the_key_only_when_given(self):
        rc, spec = self._init()
        self.assertEqual(rc, 0)
        self.assertNotIn("synth_ref_timeout", spec)
        rc, spec = self._init("--synth-ref-timeout", "14400")
        self.assertEqual(rc, 0)
        self.assertEqual(spec["synth_ref_timeout"], 14400)
        self.assertNotEqual(self._init("--synth-ref-timeout", "0")[0], 0)

    def _meta(self, spec):
        FL._write_json(os.path.join(self.task, "freeze_spec.json"), spec)
        d = FL.Driver(self.task)
        with mock.patch.object(FL, "engine_kwargs", lambda *a, **k: {}), \
                mock.patch.object(FL, "deployed_regime", lambda *a, **k: {}):
            return d._base_meta(["python3", "-m", "vllm"], {}, [])

    def test_caller_export_wins_over_spec_env(self):
        # the SYNTH_REF_TIMEOUT: line says to export the env var: a spec.env value must not silently shadow it
        rc, spec = self._init("--env", "MK_SYNTH_REF_TIMEOUT=100")
        self.assertEqual(rc, 0)
        self.assertEqual(FL.Driver(self.task)._env()["MK_SYNTH_REF_TIMEOUT"], "100")
        os.environ[SR.TIMEOUT_ENV] = "9000"
        self.assertEqual(FL.Driver(self.task)._env()["MK_SYNTH_REF_TIMEOUT"], "9000")

    def test_meta_carries_the_key(self):
        rc, spec = self._init("--synth-ref-timeout", "14400")
        self.assertEqual(rc, 0)
        meta = self._meta(spec)
        self.assertEqual(meta["synth_ref_timeout"], 14400)
        # the vendored synth_ref reads it
        self.assertEqual(SR.resolve_timeout(self.task, meta), (14400, "meta.synth_ref_timeout"))
        spec.pop("synth_ref_timeout")
        self.assertNotIn("synth_ref_timeout", self._meta(spec))   # every other meta unchanged


class FromKfTimeoutTest(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"MK_FW_DETECT": "off"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(SR.TIMEOUT_ENV, None)   # a caller's export must not decide the resolution under test
        self.tmp = tempfile.mkdtemp()
        self.model = os.path.join(self.tmp, "model")
        os.makedirs(self.model)
        self.pack = os.path.join(self.tmp, "pack")
        shutil.copytree(os.path.join(_HERE, "fixtures", "kf_pack_min"), self.pack)
        p = os.path.join(self.pack, "meta.json")
        m = json.load(open(p))
        for c in m["cases"]:
            c["step_type"] = "decode"
        json.dump(m, open(p, "w"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, *extra):
        out = os.path.join(self.tmp, "task", "freeze_spec.json")
        argv = ["from-kf", self.pack, "--out", out, "--model", self.model, "--gpu-lock",
                os.path.join(self.tmp, "gpu_lock.sh"), "--gpu-pool", "2", "--tp-groups", "4+5"] + list(extra)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(FP.main(argv), 0)
        return json.load(open(out))

    def test_from_kf_writes_the_key(self):
        self.assertNotIn("synth_ref_timeout", self._run())
        self.assertEqual(self._run("--synth-ref-timeout", "28800")["synth_ref_timeout"], 28800)

    def test_from_kf_rejects_a_non_positive_timeout_itself(self):
        out = os.path.join(self.tmp, "task", "freeze_spec.json")
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(SystemExit) as cm:
            FP.main(["from-kf", self.pack, "--out", out, "--model", self.model, "--gpu-pool", "2",
                     "--tp-groups", "4+5", "--synth-ref-timeout", "0"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("freeze_plan.py from-kf", err.getvalue())   # its own usage, not the nested init's
        self.assertIn("--synth-ref-timeout must be >= 1", err.getvalue())
        self.assertFalse(os.path.exists(out))

    def test_every_entry_point_takes_whole_seconds(self):
        for argv in (["build", "--task", self.tmp, "--timeout", "1.5"],):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                SR.main(argv)


if __name__ == "__main__":
    unittest.main()
