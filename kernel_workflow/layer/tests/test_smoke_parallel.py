"""CPU tests of the stage smoke's scheduling (C: stages in parallel under one TP-group lease, timing exclusive; D:
layer weights shared from memory): stage_scaffold.smoke / smoke_held / smoke_legs / smoke_gpus, mp_harness.gpu_phase /
port_range, weights_share's key, client fallback and wire. No GPU: the legs are test doubles."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import stage_scaffold as SS  # noqa: E402
import weights_share as WS  # noqa: E402
import mp_harness  # noqa: E402  (last: it takes its own dir off sys.path)

LOCK_ENVS = ("GPU_LOCK", "GPU_POOL", "MK_TP_GROUPS", "HIP_VISIBLE_DEVICES", "MK_SMOKE_PARALLEL",
             "MK_SMOKE_SHARE_WEIGHTS", "MK_GPU_PHASE_LOCK", "MK_PORT_RANGE", "MK_WEIGHTS_SHARE",
             "MK_WEIGHTS_SHARE_REPORT", "OMP_NUM_THREADS", "MK_SMOKE_RANK_THREADS", "TORCH_EXTENSIONS_DIR")


class _Env:
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in LOCK_ENVS}
        for k in LOCK_ENVS:
            os.environ.pop(k, None)
        self.tmp = tempfile.mkdtemp(prefix="smoke_par_")
        self.lock = os.path.join(self.tmp, "gpu_lock.sh")
        with open(self.lock, "w") as fh:
            fh.write("#!/bin/bash\nshift\nexec \"$@\"\n")
        os.environ.update(GPU_LOCK=self.lock, GPU_POOL="4", MK_TP_GROUPS="4+5+6+7")

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def make_root(self, tps=(1, 1, 1, 4, 1), tp=4, prefix=False, phase=True, share_file=True):
        """A layer task (meta tp, optionally live prefix) and a stage root whose build.json lists stages of ``tps``."""
        layer = os.path.join(self.tmp, "layer")
        os.makedirs(os.path.join(layer, "facts"), exist_ok=True)
        meta = {"tp": tp, "tp_groups": "4+5+6+7", "ut_mode": "lite" if prefix else "dump"}
        json.dump(meta, open(os.path.join(layer, "meta.json"), "w"))
        if prefix:
            json.dump({"input_source": "prefix"}, open(os.path.join(layer, "ut_manifest.json"), "w"))
            open(os.path.join(layer, "prefix_live.py"), "w").write("VERSION = '3'\n")
        root = os.path.join(self.tmp, "root")
        stages = []
        for i, t in enumerate(tps):
            d = os.path.join(root, f"s{i}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "mp_harness.py"), "w") as fh:
                fh.write("PHASE_LOCK_ENV = 'MK_GPU_PHASE_LOCK'\n" if phase else "# old harness\n")
            if share_file:
                open(os.path.join(d, "weights_share.py"), "w").write("# copy\n")
            stages.append({"id": f"s{i}", "task_dir": d, "tp": t, "built_at": 100.0 + i})
        json.dump({"ok": True, "root": root, "layer_task": layer, "contract": "", "refs_sha": {"a": "1"},
                   "stages": stages}, open(os.path.join(root, "build.json"), "w"))
        return root, layer, stages


def _row(sid, ok=True):
    return {"id": sid, "task_dir": f"/x/{sid}", "ok": ok, "native": {"correctness": "PASS", "speedup": 1.0},
            "wrong": {"correctness": "FAIL"}, "problems": [] if ok else [f"{sid}: bad"], "warnings": []}


class OptionsTest(_Env, unittest.TestCase):
    def test_defaults_and_env_and_args(self):
        self.assertEqual(SS.smoke_options(), ("auto", True))
        self.assertEqual(SS.smoke_options(environ={"MK_SMOKE_PARALLEL": "3", "MK_SMOKE_SHARE_WEIGHTS": "0"}),
                         (3, False))
        self.assertEqual(SS.smoke_options("2", True, environ={"MK_SMOKE_PARALLEL": "1"}), (2, True))
        self.assertEqual(SS.smoke_options("auto", False), ("auto", False))
        for bad in ("0", "x", "-2"):
            with self.assertRaises(SystemExit):
                SS.smoke_options(bad)

    def test_mode(self):
        root, layer, _ = self.make_root(tp=4)
        lock = ["bash", self.lock, "4"]
        self.assertEqual(SS.smoke_mode(layer, 1, False, lock), "serial")
        self.assertEqual(SS.smoke_mode(layer, 1, True, lock), "held")
        self.assertEqual(SS.smoke_mode(layer, "auto", False, lock), "held")
        root, layer, _ = self.make_root(tp=1)
        self.assertEqual(SS.smoke_mode(layer, "auto", True, lock), "serial", "one pool GPU: nothing to spread")
        self.assertEqual(SS.smoke_mode(layer, "auto", True, ["bash", self.lock, "4,5,6,7"]), "gpus")
        self.assertEqual(SS.smoke_mode(layer, 1, True, ["bash", self.lock, "4,5,6,7"]), "serial")

    def test_resolve_parallel(self):
        self.assertEqual(SS.resolve_parallel("auto", 4, 6), 4)
        self.assertEqual(SS.resolve_parallel("auto", 4, 2), 2)
        self.assertEqual(SS.resolve_parallel(8, 4, 6), 6)
        self.assertEqual(SS.resolve_parallel("auto", 4, 0), 1)

    def test_cli_serial_is_both_off(self):
        seen = {}
        with mock.patch.object(SS, "smoke", lambda root, st, par, shr: seen.update(par=par, shr=shr) or
                               {"ok": True}):
            SS.main(["smoke", "--root", "/r", "--serial"])
            self.assertEqual(seen, {"par": 1, "shr": False})
            SS.main(["smoke", "--root", "/r"])
            self.assertEqual(seen, {"par": None, "shr": None}, "flags absent: env / defaults decide")
            SS.main(["smoke", "--root", "/r", "--parallel", "2", "--no-share-weights"])
            self.assertEqual(seen, {"par": "2", "shr": False})


class SerialIsTheOldSmokeTest(_Env, unittest.TestCase):
    """--parallel 1 --no-share-weights: the old loop, one leg lock per leg, stage after stage, no new env / field."""

    def test_serial_calls(self):
        root, layer, stages = self.make_root(tps=(1, 1, 4))
        calls = []

        def fake(stage_dir, lock, env, work, *rest):
            calls.append((os.path.basename(stage_dir), list(lock), dict(env), rest))
            return _row(os.path.basename(stage_dir))
        with mock.patch.object(SS, "smoke_stage", fake), \
                mock.patch.object(SS.subprocess, "run", side_effect=AssertionError("no held lease")):
            r = SS.smoke(root, parallel=1, share=False)
        self.assertEqual([c[0] for c in calls], ["s0", "s1", "s2"])
        lock, env = SS._lock_cmd(layer)
        for _, lk, e, rest in calls:
            self.assertEqual(lk, lock)
            self.assertEqual(e, env)
            self.assertEqual(rest, ())
            for k in ("MK_GPU_PHASE_LOCK", "MK_PORT_RANGE", "MK_WEIGHTS_SHARE", "OMP_NUM_THREADS"):
                self.assertNotIn(k, e)
        self.assertTrue(r["ok"])
        self.assertNotIn("schedule", r)
        self.assertEqual([s["id"] for s in r["stages"]], ["s0", "s1", "s2"])
        self.assertTrue(all("schedule" not in s for s in r["stages"]))

    def test_env_switch_off(self):
        root, _, _ = self.make_root(tps=(1, 4))
        os.environ.update(MK_SMOKE_PARALLEL="1", MK_SMOKE_SHARE_WEIGHTS="0")
        with mock.patch.object(SS, "smoke_stage", lambda d, *a: _row(os.path.basename(d))), \
                mock.patch.object(SS.subprocess, "run", side_effect=AssertionError("no held lease")):
            r = SS.smoke(root)
        self.assertNotIn("schedule", r)


class HeldParentTest(_Env, unittest.TestCase):
    def test_lease_command_and_rows(self):
        root, layer, stages = self.make_root(tps=(1, 4, 1))
        seen = {}

        def fake_run(cmd, env=None, cwd=None, **kw):
            seen.update(cmd=cmd, env=env, cwd=cwd)
            out = cmd[cmd.index("--out") + 1]
            rows = [dict(_row(s["id"]), tp=s["tp"], built_at=s["built_at"]) for s in reversed(stages)]
            json.dump({"rows": rows, "schedule": {"parallel": 2}}, open(out, "w"))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with mock.patch.object(SS.subprocess, "run", fake_run):
            r = SS.smoke(root)
        cmd = seen["cmd"]
        # the lease is taken as stage_gate takes it: gpu_lock.sh on the pool, then tp_group_lock on the group
        self.assertEqual(cmd[:3], ["bash", self.lock, "4"])
        self.assertEqual(cmd[4], os.path.join(SS.HERE, "tp_group_lock.py"))
        self.assertEqual(cmd[5:8], ["--task", layer, "--"])
        self.assertIn("smoke-legs", cmd)
        self.assertEqual(seen["env"][SS.HELD_ENV], "1")
        self.assertEqual(os.listdir(os.path.dirname(seen["cwd"])).count(os.path.basename(seen["cwd"])), 0,
                         "the lease's empty cwd is removed")
        self.assertEqual([s["id"] for s in r["stages"]], ["s0", "s1", "s2"], "rows in build order")
        self.assertEqual(r["schedule"]["mode"], "held")
        self.assertEqual(r["schedule"]["parallel"], 2)
        self.assertTrue(r["ok"])

    def test_lease_lock_fault_is_no_verdict_for_every_stage(self):
        root, _, stages = self.make_root(tps=(1, 1))
        n = []

        def fake_run(cmd, **kw):
            n.append(1)
            return subprocess.CompletedProcess(cmd, 1, "", "ERROR: Failed to acquire GPU 4 lock after 1200s")
        with mock.patch.object(SS.subprocess, "run", fake_run):
            r = SS.smoke(root)
        self.assertEqual(len(n), SS.LOCK_TRIES)
        self.assertFalse(r["ok"])
        for s in r["stages"]:
            self.assertTrue(SS.no_verdict(s["native"]))
            self.assertIn("no verdict", s["problems"][0])
        self.assertEqual(r["schedule"]["fault"], "lock")

    def test_lost_stage_rows(self):
        root, _, stages = self.make_root(tps=(1, 1))

        def fake_run(cmd, **kw):
            out = cmd[cmd.index("--out") + 1]
            json.dump({"rows": [dict(_row("s1"), tp=1, built_at=101.0)], "schedule": {}}, open(out, "w"))
            return subprocess.CompletedProcess(cmd, 1, "", "Traceback ...")
        with mock.patch.object(SS.subprocess, "run", fake_run):
            r = SS.smoke(root)
        self.assertEqual([s["id"] for s in r["stages"]], ["s0", "s1"])
        self.assertIn("wrote no result", r["stages"][0]["problems"][0])
        self.assertTrue(r["stages"][1]["ok"])


class SmokeLegsTest(_Env, unittest.TestCase):
    """smoke_legs (inside the lease): phase A correctness legs of tp=1 stages N at once, phase B their timings one
    by one after ALL of phase A, phase C tp>1 stages whole and alone; N = 1: every stage whole, in order."""

    def run_legs(self, tps, par, share=False, prefix=False, delay=0.15, corr=None, mem=None):
        root, layer, stages = self.make_root(tps=tps, prefix=prefix)
        os.environ["HIP_VISIBLE_DEVICES"] = "4,5,6,7"
        log, mu = [], threading.Lock()

        def rec(kind, stage_dir, env, t0, torch_ext):
            with mu:
                log.append({"kind": kind, "id": os.path.basename(stage_dir), "env": dict(env), "t0": t0,
                            "t1": time.monotonic(), "torch_ext": torch_ext})

        def fake_corr(stage_dir, env, work, torch_ext=""):
            t0 = time.monotonic()
            time.sleep(delay)
            rec("corr", stage_dir, env, t0, torch_ext)
            if corr:
                return corr(stage_dir, work)
            return {"native": {"correctness": "PASS"}, "wrong": {"correctness": "FAIL"}, "skip_kv": None}

        def fake_timing(stage_dir, env, work, part, torch_ext=""):
            t0 = time.monotonic()
            time.sleep(delay / 3)
            rec("timing", stage_dir, env, t0, torch_ext)
            return _row(os.path.basename(stage_dir), ok=part["native"].get("correctness") == "PASS")

        def fake_whole(stage_dir, lock, env, work, torch_ext=None):
            t0 = time.monotonic()
            time.sleep(delay / 3)
            rec("whole", stage_dir, env, t0, torch_ext)
            self.assertEqual(lock, [], "inside the lease: no per-leg gpu_lock.sh")
            return _row(os.path.basename(stage_dir))
        out = os.path.join(self.tmp, "held.json")
        with mock.patch.object(SS, "stage_correctness", fake_corr), mock.patch.object(SS, "stage_timing", fake_timing), \
                mock.patch.object(SS, "smoke_stage", fake_whole), mock.patch.object(SS, "mem_cap", lambda g: mem):
            SS.smoke_legs(root, "", par, share, out)
        return json.load(open(out)), log, stages

    def test_phases(self):
        res, log, stages = self.run_legs((1, 1, 1, 4, 1, 1), "auto")
        sched = res["schedule"]
        self.assertEqual(sched["parallel"], 4)
        self.assertEqual(sched["alone_stages"], ["s3"])
        corr = [x for x in log if x["kind"] == "corr"]
        tim = [x for x in log if x["kind"] == "timing"]
        whole = [x for x in log if x["kind"] == "whole"]
        self.assertEqual(sorted(x["id"] for x in corr), ["s0", "s1", "s2", "s4", "s5"])
        self.assertEqual([x["id"] for x in tim], ["s0", "s1", "s2", "s4", "s5"], "timings in stage order")
        self.assertEqual([x["id"] for x in whole], ["s3"])
        events = sorted([(x["t0"], 1) for x in corr] + [(x["t1"], -1) for x in corr])
        cur = peak = 0
        for _, d in events:
            cur += d
            peak = max(peak, cur)
        self.assertEqual(peak, 4, "phase A: up to N at once")
        end_a = max(x["t1"] for x in corr)
        for i, x in enumerate(tim):
            self.assertGreaterEqual(x["t0"], end_a, "no timing while any correctness leg is alive")
            if i:
                self.assertGreaterEqual(x["t0"], tim[i - 1]["t1"], "timings one by one")
        self.assertGreaterEqual(whole[0]["t0"], tim[-1]["t1"])
        for x in corr:
            self.assertEqual(x["env"]["OMP_NUM_THREADS"], "4")
            self.assertEqual(x["env"]["HIP_VISIBLE_DEVICES"], "4,5,6,7")
            self.assertEqual(x["torch_ext"], "")
        for x in tim + whole:
            self.assertNotIn("OMP_NUM_THREADS", x["env"], "timed legs: the serial smoke's env")
        for a in corr:
            for b in corr:
                if a is not b and a["t0"] < b["t1"] and b["t0"] < a["t1"]:
                    self.assertNotEqual(a["env"]["MK_PORT_RANGE"], b["env"]["MK_PORT_RANGE"])
        self.assertEqual([r["id"] for r in res["rows"]], [s["id"] for s in stages])
        rows = {r["id"]: r for r in res["rows"]}
        self.assertIn("timing_s", rows["s0"]["schedule"])
        self.assertIn("correctness_s", rows["s0"]["schedule"])

    def test_parallel_one_is_every_stage_whole_in_order(self):
        res, log, stages = self.run_legs((1, 4, 1), 1, delay=0.01)
        self.assertEqual([(x["kind"], x["id"]) for x in log], [("whole", "s0"), ("whole", "s1"), ("whole", "s2")])

    def test_auto_capped_by_vram(self):
        res, log, _ = self.run_legs((1, 1, 1, 1), "auto", mem=2, delay=0.01)
        self.assertEqual(res["schedule"]["parallel"], 2)
        self.assertEqual(res["schedule"]["mem_cap"], 2)

    def test_one_stage_error_keeps_the_others(self):
        def corr(stage_dir, work):
            if stage_dir.endswith("s1"):
                raise OSError("disk full")
            return {"native": {"correctness": "PASS"}, "wrong": {"correctness": "FAIL"}, "skip_kv": None}
        res, log, _ = self.run_legs((1, 1, 1), "auto", corr=corr, delay=0.01)
        rows = {r["id"]: r for r in res["rows"]}
        self.assertTrue(rows["s0"]["ok"] and rows["s2"]["ok"])
        self.assertFalse(rows["s1"]["ok"])
        self.assertIn("disk full", rows["s1"]["problems"][0])

    def test_oom_in_phase_a_is_rerun_whole_and_alone(self):
        def corr(stage_dir, work):
            sid = os.path.basename(stage_dir)
            if sid == "s1":
                open(os.path.join(work, "s1.native.log"), "w").write("torch.OutOfMemoryError: HIP out of memory\n")
                return {"native": {"correctness": None, "incomplete": "oom"}, "wrong": {}, "skip_kv": None}
            open(os.path.join(work, f"{sid}.native.log"), "w").write("ok\n")
            return {"native": {"correctness": "PASS"}, "wrong": {"correctness": "FAIL"}, "skip_kv": None}
        res, log, _ = self.run_legs((1, 1, 1), "auto", corr=corr, delay=0.01)
        rows = {r["id"]: r for r in res["rows"]}
        self.assertTrue(rows["s1"]["ok"])
        self.assertIn("out of memory", rows["s1"]["schedule"]["rerun_alone"])
        self.assertEqual(res["schedule"]["rerun_alone"], ["s1"])
        self.assertEqual([(x["kind"], x["id"]) for x in log if x["id"] == "s1"], [("corr", "s1"), ("whole", "s1")])
        self.assertEqual([r["id"] for r in res["rows"]], ["s0", "s1", "s2"])

    def test_a_real_failure_is_not_rerun(self):
        def corr(stage_dir, work):
            ok = not stage_dir.endswith("s0")
            return {"native": {"correctness": "PASS" if ok else "FAIL"}, "wrong": {"correctness": "FAIL"},
                    "skip_kv": None}
        res, log, _ = self.run_legs((1, 1), "auto", corr=corr, delay=0.01)
        self.assertEqual(res["schedule"]["rerun_alone"], [])
        self.assertFalse({r["id"]: r for r in res["rows"]}["s0"]["ok"])

    def test_native_leg_without_verdict_is_rerun_whole_and_alone(self):
        # F1 (final e2e): a parallel leg whose stage reference rebuilt the layer (prefix_live.fetch_weights) died or
        # timed out with no CORRECTNESS line and no out-of-memory text: not a verdict, so it is smoked again alone
        def corr(stage_dir, work):
            sid = os.path.basename(stage_dir)
            open(os.path.join(work, f"{sid}.native.log"), "w").write("TimeoutError: pool native: oracle exceeded 1800s\n")
            if sid == "s1":
                return {"native": {"exit": 1, "correctness": None, "incomplete": "pool native: oracle exceeded 1800s"},
                        "wrong": {"correctness": None, "incomplete": "skipped: the native candidate did not pass"},
                        "skip_kv": None}
            return {"native": {"correctness": "PASS"}, "wrong": {"correctness": "FAIL"}, "skip_kv": None}
        res, log, _ = self.run_legs((1, 1, 1), "auto", corr=corr, delay=0.01)
        rows = {r["id"]: r for r in res["rows"]}
        self.assertTrue(rows["s1"]["ok"])
        self.assertIn("without a verdict", rows["s1"]["schedule"]["rerun_alone"])
        self.assertEqual(res["schedule"]["rerun_alone"], ["s1"])
        self.assertEqual([(x["kind"], x["id"]) for x in log if x["id"] == "s1"], [("corr", "s1"), ("whole", "s1")])

    def test_wrong_leg_without_verdict_is_rerun_whole_and_alone(self):
        # A parallel smoke in which a stage's native leg passed and the process of its wrong-candidate leg exited
        # (non-zero) without giving a correctness verdict (no CORRECTNESS line). Nobody judged the wrong candidate,
        # so "was not rejected" is not a verdict: the stage is smoked again alone. The `incomplete` text below is
        # this test's own example of such a leg's last error, not a line of a log.
        dead = {"exit": 1, "correctness": None,
                "incomplete": "PrefixError: fetching the checkpoint weights failed (rank exit codes [1, 1, 1, 0])"}

        def corr(stage_dir, work):
            sid = os.path.basename(stage_dir)
            if sid == "s1":
                return {"native": {"exit": 0, "correctness": "PASS"}, "wrong": dict(dead), "skip_kv": None}
            if sid == "s2":      # the KV-write leg died, the wrong candidate was rejected
                return {"native": {"exit": 0, "correctness": "PASS"}, "wrong": {"exit": 1, "correctness": "FAIL"},
                        "skip_kv": dict(dead)}
            return {"native": {"correctness": "PASS"}, "wrong": {"correctness": "FAIL"}, "skip_kv": None}
        res, log, _ = self.run_legs((1, 1, 1), "auto", corr=corr, delay=0.01)
        rows = {r["id"]: r for r in res["rows"]}
        self.assertTrue(rows["s1"]["ok"] and rows["s2"]["ok"])
        self.assertIn("wrong leg ended without a verdict", rows["s1"]["schedule"]["rerun_alone"])
        self.assertIn("rank exit codes [1, 1, 1, 0]", rows["s1"]["schedule"]["rerun_alone"])
        self.assertIn("skip_kv_write leg ended without a verdict", rows["s2"]["schedule"]["rerun_alone"])
        self.assertEqual(res["schedule"]["rerun_alone"], ["s1", "s2"])
        self.assertEqual([(x["kind"], x["id"]) for x in log if x["id"] == "s1"], [("corr", "s1"), ("whole", "s1")])
        self.assertEqual([(x["kind"], x["id"]) for x in log if x["id"] == "s0"], [("corr", "s0"), ("timing", "s0")])
        self.assertEqual([r["id"] for r in res["rows"]], ["s0", "s1", "s2"])

    def test_wrong_leg_still_without_verdict_alone_fails(self):
        # the re-run decides: a stage whose smoke alone fails too stays failed (never turned into a pass)
        dead = {"exit": 1, "correctness": None, "incomplete": "died"}

        def corr(stage_dir, work):
            return {"native": {"exit": 0, "correctness": "PASS"}, "wrong": dict(dead), "skip_kv": None}
        bad = dict(_row("s0"), ok=False, problems=["s0: the wrong candidate was not rejected (died)"])
        root, layer, stages = self.make_root(tps=(1, 1))
        os.environ["HIP_VISIBLE_DEVICES"] = "4,5,6,7"
        out = os.path.join(self.tmp, "held.json")
        whole = []
        with mock.patch.object(SS, "mem_cap", lambda g: None), \
                mock.patch.object(SS, "stage_correctness", lambda d, e, w, t="": corr(d, w)), \
                mock.patch.object(SS, "stage_timing", lambda d, *a, **k: _row(os.path.basename(d))), \
                mock.patch.object(SS, "smoke_stage", lambda d, *a, **k: whole.append(os.path.basename(d)) or
                                  dict(bad, id=os.path.basename(d))):
            SS.smoke_legs(root, "", "auto", False, out)
        res = json.load(open(out))
        self.assertEqual(sorted(whole), ["s0", "s1"], "each smoked again once, alone")
        self.assertEqual(res["schedule"]["rerun_alone"], ["s0", "s1"])
        self.assertTrue(all(not r["ok"] and "was not rejected" in r["problems"][0] for r in res["rows"]))

    def test_wrong_candidate_that_passed_is_not_rerun(self):
        # verdicts are never re-run: a wrong candidate that PASSED (not rejected), a wrong leg that exited non-zero
        # WITH a verdict, and the wrong leg skipped because the native one failed (no exit code)
        def corr(stage_dir, work):
            sid = os.path.basename(stage_dir)
            if sid == "s0":
                return {"native": {"exit": 0, "correctness": "PASS"}, "wrong": {"exit": 0, "correctness": "PASS"},
                        "skip_kv": None}
            if sid == "s1":
                return {"native": {"exit": 0, "correctness": "PASS"}, "wrong": {"exit": 1, "correctness": "PASS"},
                        "skip_kv": None}
            return {"native": {"exit": 1, "correctness": "FAIL"},
                    "wrong": {"correctness": None, "incomplete": "skipped: the native candidate did not pass"},
                    "skip_kv": None}
        res, log, _ = self.run_legs((1, 1, 1), "auto", corr=corr, delay=0.01)
        self.assertEqual(res["schedule"]["rerun_alone"], [])
        self.assertEqual([x["kind"] for x in log if x["kind"] == "whole"], [])
        parts = {"s0": corr("s0", ""), "s1": corr("s1", ""), "s2": corr("s2", "")}
        self.assertTrue(all(SS._part_failed(p) and SS._reject_leg_died(p) is None for p in parts.values()))
        # ... and it is reported as before
        row = SS.judge_stage("s0", "/x/s0", {"correctness": "PASS", "speedup": 1.0, "native_ms": 1.0},
                             parts["s0"]["wrong"], None, [1.0], False)
        self.assertFalse(row["ok"])
        self.assertIn("the wrong candidate was not rejected", row["problems"][0])

    def test_share_off_states(self):
        res, _, _ = self.run_legs((1, 1), "auto", share=True, prefix=False, delay=0.0)
        self.assertIn("not a live-prefix", res["schedule"]["share"]["state"])
        res, log, _ = self.run_legs((1,), 1, share=True, prefix=True, delay=0.0)
        # no real holder can start here: it fails and the legs run without MK_WEIGHTS_SHARE
        self.assertNotEqual(res["schedule"]["share"].get("state"), "on")
        self.assertTrue(all("MK_WEIGHTS_SHARE" not in x["env"] for x in log))

    def test_share_needs_the_file_in_every_stage_dir(self):
        root, layer, stages = self.make_root(tps=(1, 1), prefix=True, share_file=False)
        os.environ["HIP_VISIBLE_DEVICES"] = "4,5,6,7"
        out = os.path.join(self.tmp, "held.json")
        with mock.patch.object(SS, "smoke_stage", lambda d, *a, **k: _row(os.path.basename(d))), \
                mock.patch.object(SS, "mem_cap", lambda g: 1):
            SS.smoke_legs(root, "", "auto", True, out)
        self.assertIn("without weights_share.py", json.load(open(out))["schedule"]["share"]["state"])

    def test_holder_env_reaches_every_leg(self):
        root, layer, stages = self.make_root(tps=(1, 1, 4), prefix=True)
        os.environ["HIP_VISIBLE_DEVICES"] = "4,5,6,7"
        envs = []

        class FakeHolder:
            name = "mk_weights_test"
            ready_s = 1.0
            ready = [{"nbytes": 10, "sha256": "x"}]

            def __init__(self, *a):
                pass

            def wait(self):
                return None

            def stop(self):
                return [{"unchanged": True, "served": 2}]
        part = {"native": {"correctness": "PASS"}, "wrong": {"correctness": "FAIL"}, "skip_kv": None}
        with mock.patch.object(SS, "WeightsHolder", FakeHolder), mock.patch.object(SS, "mem_cap", lambda g: None), \
                mock.patch.object(SS, "stage_correctness", lambda d, e, *a: envs.append(e) or part), \
                mock.patch.object(SS, "stage_timing", lambda d, e, *a: envs.append(e) or _row(os.path.basename(d))), \
                mock.patch.object(SS, "smoke_stage", lambda d, l, e, *a: envs.append(e) or
                                  _row(os.path.basename(d))):
            out = os.path.join(self.tmp, "held.json")
            SS.smoke_legs(root, "", "auto", True, out)
        sh = json.load(open(out))["schedule"]["share"]
        self.assertEqual(sh["state"], "on")
        self.assertTrue(sh["unchanged"])
        self.assertEqual(len(envs), 5)
        self.assertTrue(all(e["MK_WEIGHTS_SHARE"] == "mk_weights_test" for e in envs))


class PhaseAOrderTest(_Env, unittest.TestCase):
    def test_kv_write_stages_start_first_else_stage_order(self):
        root, layer, stages = self.make_root(tps=(1, 1, 1, 1))
        kv = {"s2"}
        with mock.patch.object(SS, "kv_write_numerics", lambda st: {"x": 1} if st.get("id") in kv else {}):
            for s in stages:
                json.dump({"stage_spec": {"id": s["id"]}}, open(os.path.join(s["task_dir"], "meta.json"), "w"))
            self.assertEqual([s["id"] for s in SS.phase_a_order(stages)], ["s2", "s0", "s1", "s3"])


class SplitEqualsSerialTest(unittest.TestCase):
    """For the same leg outcomes, phase A + B (stage_correctness + stage_timing) judge a stage exactly as the serial
    smoke_stage: same verdict, problems, warnings and speedups (the parallel smoke changes when legs run, not what
    they decide)."""

    CASES = [  # (native_ms, timings, native correctness, wrong correctness, kv)
        (0.0246, [1.38, 1.71, 1.19], "PASS", "FAIL", False),
        (0.2, [1.38, 1.71, 1.19], "PASS", "FAIL", False),
        (0.2, [1.38, 1.0, 1.02], "PASS", "FAIL", False),
        (0.044, [1.259, 1.147, 1.087], "PASS", "FAIL", False),
        (0.2, [0.8, 0.85, 0.7], "PASS", "FAIL", False),
        (0.2, [0.8, 0.85, 1.3], "PASS", "FAIL", False),
        (0.2, [1.0], "PASS", "PASS", False),
        (0.2, [1.0], "FAIL", "FAIL", False),
        (0.2, [1.01], "PASS", "FAIL", True),
    ]

    def judge(self, native_ms, timings, ncorr, wcorr, kv, split):
        work = tempfile.mkdtemp()
        runs = iter(timings)
        calls = []

        def fake_run(d, lock, env, args, log, torch_ext=None):
            base = os.path.basename(d)
            calls.append((base, list(args)))
            if "_wrong_" in base:
                return {"correctness": wcorr, "incomplete": None, "log": log}
            if "_skipkv_" in base:
                return {"correctness": "FAIL" if env.get("MK_STAGE_SKIP_KV_WRITE") == "1" else "PASS",
                        "incomplete": None, "log": log}
            if "--correctness" in args:
                return {"correctness": ncorr, "native_err": 0.3, "incomplete": None, "log": log, "seconds": 1.0}
            if "--benchmark" in args:
                return {"correctness": None, "speedup": next(runs), "native_ms": native_ms, "incomplete": None,
                        "log": log, "seconds": 1.0}
            # the serial native leg: correctness, then (when it passed) the first timing
            sp = next(runs) if ncorr == "PASS" else None
            return {"correctness": ncorr, "speedup": sp, "native_ms": native_ms if sp else None,
                    "native_err": 0.3, "incomplete": None, "log": log, "seconds": 2.0}
        stage_dir = os.path.join(work, "norm")
        os.makedirs(stage_dir)
        json.dump({"stage_spec": {"id": "norm"}}, open(os.path.join(stage_dir, "meta.json"), "w"))
        with mock.patch.object(SS, "_run", fake_run), mock.patch.object(SS, "native_copy", lambda sd, dst: dst), \
                mock.patch.object(SS, "wrong_copy", lambda sd, dst: dst), \
                mock.patch.object(SS, "kv_write_numerics", lambda st: {"kv_slot": {}} if kv else {}):
            if split:
                part = SS.stage_correctness(stage_dir, {}, work)
                r = SS.stage_timing(stage_dir, {}, work, part)
            else:
                r = SS.smoke_stage(stage_dir, ["lock"], {}, work)
        return r, calls

    def test_same_judgement(self):
        for case in self.CASES:
            a, _ = self.judge(*case, split=False)
            b, calls = self.judge(*case, split=True)
            for k in ("ok", "problems", "warnings"):
                self.assertEqual(a[k], b[k], (case, k))
            self.assertEqual(a["native"]["speedups"], b["native"]["speedups"], case)
            self.assertEqual(a["native"]["speedup"], b["native"]["speedup"], case)
            self.assertEqual(a["wrong"].get("correctness"), b["wrong"].get("correctness"), case)
            self.assertEqual("skip_kv_write" in a, "skip_kv_write" in b, case)
            if case[2] != "PASS":
                self.assertFalse(any("--benchmark" in c[1] for c in calls), "no timing for a failing native")


class MemoryTest(_Env, unittest.TestCase):
    def test_auto_is_capped_by_free_vram_explicit_n_is_not(self):
        self.assertEqual(SS.resolve_parallel("auto", 4, 6, mem_cap=3), 3)
        self.assertEqual(SS.resolve_parallel(4, 4, 6, mem_cap=3), 4)
        with mock.patch.object(SS, "_vram_free_gb", lambda g: 191.0):
            self.assertEqual(SS.mem_cap(["4"], {}), 3)                       # 0.85 * 191 // 50
            self.assertEqual(SS.mem_cap(["4"], {"MK_SMOKE_LEG_VRAM_GB": "30"}), 5)
        with mock.patch.object(SS, "_vram_free_gb", lambda g: None):
            self.assertIsNone(SS.mem_cap(["4"], {}))


class GpusModeTest(_Env, unittest.TestCase):
    def test_tp1_layer_stages_one_per_pool_gpu(self):
        root, layer, stages = self.make_root(tps=(1, 1, 1), tp=1)
        os.environ["GPU_POOL"] = "4,5,6,7"
        seen, mu = [], threading.Lock()

        def fake(stage_dir, lock, env, work, *rest):
            time.sleep(0.1)
            with mu:
                seen.append((lock, env.get("MK_PORT_RANGE"), env.get("MK_GPU_PHASE_LOCK")))
            return _row(os.path.basename(stage_dir))
        with mock.patch.object(SS, "smoke_stage", fake):
            r = SS.smoke(root)
        self.assertEqual(r["schedule"]["mode"], "gpus")
        self.assertEqual(r["schedule"]["parallel"], 3)
        for lock, ports, phase in seen:
            self.assertEqual(lock[-1], "4,5,6,7", "every leg still takes its own GPU through gpu_lock.sh")
            self.assertIsNone(phase)
        self.assertEqual(len({p for _, p, _ in seen}), 3)


class PortsTest(unittest.TestCase):
    def test_slices_disjoint_inside_default_range(self):
        sl = [tuple(map(int, s.split("-"))) for s in SS.port_slices(6)]
        lo, hi = mp_harness.port_range({})
        for i, (a, b) in enumerate(sl):
            self.assertTrue(lo <= a < b <= hi)
            if i:
                self.assertLessEqual(sl[i - 1][1], a)

    def test_port_range_env(self):
        self.assertEqual(mp_harness.port_range({"MK_PORT_RANGE": "20000-20100"}), (20000, 20100))
        self.assertEqual(mp_harness.port_range({"MK_PORT_RANGE": "junk"}), mp_harness.port_range({}))
        self.assertEqual(mp_harness.port_range({"MK_PORT_RANGE": "30000-20000"}), mp_harness.port_range({}))
        saved = os.environ.get("MK_PORT_RANGE")
        os.environ["MK_PORT_RANGE"] = "21000-21400"
        try:
            for _ in range(20):
                self.assertTrue(21000 <= mp_harness._free_port() < 21400)
        finally:
            if saved is None:
                os.environ.pop("MK_PORT_RANGE")
            else:
                os.environ["MK_PORT_RANGE"] = saved


class WeightsKeyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="wskey_")
        self.model = os.path.join(self.tmp, "pruned")
        os.makedirs(self.model)
        self.task = os.path.join(self.tmp, "task")
        os.makedirs(os.path.join(self.task, "facts"))
        json.dump({"weight_map": {"model.layers.5.w": "a.safetensors", "model.embed": "b.safetensors"}},
                  open(os.path.join(self.model, "model.safetensors.index.json"), "w"))
        open(os.path.join(self.model, "config.json"), "w").write("{}")
        for f in ("a.safetensors", "b.safetensors"):
            open(os.path.join(self.model, f), "wb").write(b"x" * 100)
        for f in WS.CODE_FILES:
            open(os.path.join(self.task, f), "w").write("# v1\n")
        open(os.path.join(self.task, "facts", "checkpoint.json"), "w").write("{}")
        self.meta = {"regime": {"engine": {"dtype": "bfloat16"}, "env": {"VLLM_ROCM_USE_AITER": "1"}},
                     "representative_index": 5, "target_callable": "m:L"}

    def key(self, **kw):
        args = dict(world=4, rank=0, environ={"VLLM_ROCM_USE_AITER": "1"}, framework={"torch": "2"})
        args.update(kw)
        return WS.key_of(WS.key_detail(self.meta, self.task, self.model, 6, layer=5, target="m:L", pl_version="3",
                                       **args))

    def test_stable(self):
        self.assertEqual(self.key(), self.key())

    def test_every_input_changes_the_key(self):
        base = self.key()
        self.assertNotEqual(self.key(rank=1), base)
        self.assertNotEqual(self.key(world=8), base)
        self.assertNotEqual(self.key(environ={"VLLM_ROCM_USE_AITER": "0"}), base)
        self.assertNotEqual(self.key(environ={"VLLM_ROCM_USE_AITER": "1", "AITER_X": "1"}), base)
        self.assertNotEqual(self.key(framework={"torch": "3"}), base)
        self.assertNotEqual(WS.key_of(WS.key_detail(self.meta, self.task, self.model, 6, world=4, rank=0, layer=6,
                                                    target="m:L", pl_version="3",
                                                    environ={"VLLM_ROCM_USE_AITER": "1"},
                                                    framework={"torch": "2"})), base)
        # a shard rewritten (size / mtime), the index, the pin, the task's prefix code
        p = os.path.join(self.model, "a.safetensors")
        st = os.stat(p)
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
        k2 = self.key()
        self.assertNotEqual(k2, base)
        open(os.path.join(self.task, "facts", "checkpoint.json"), "w").write('{"x": 1}')
        k3 = self.key()
        self.assertNotEqual(k3, k2)
        open(os.path.join(self.task, "prefix_live.py"), "w").write("# v2\n")
        self.assertNotEqual(self.key(), k3)

    def test_key_diff_names_fields(self):
        a = WS.key_detail(self.meta, self.task, self.model, 6, 4, 0, environ={}, framework={})
        b = WS.key_detail(self.meta, self.task, self.model, 6, 4, 1, environ={}, framework={})
        self.assertEqual(WS.key_diff(a, b), ["rank"])


class _FakePL(types.SimpleNamespace):
    pass


def _fake_pl(task, model):
    calls = []

    def weights_for(meta, device, task=None):
        calls.append(("weights_for", task))
        return {"params": {}}, None, {}, {"index": 5}

    pl = _FakePL(weights_for=weights_for, _pinned_model=lambda m, t: (model, 6), layer_of=lambda m: 5,
                 target_of=lambda m: "m:L", VERSION="3")
    return pl, calls


class WeightsClientTest(WeightsKeyTest):
    def setUp(self):
        super().setUp()
        self._saved = {k: os.environ.get(k) for k in (WS.ENV, WS.REPORT_ENV, "RANK", "WORLD_SIZE")}
        del WS._FAILED[:]
        self.rep = os.path.join(self.tmp, "rep")

    def tearDown(self):
        del WS._FAILED[:]
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_unset_env_is_the_vehicle(self):
        os.environ.pop(WS.ENV, None)
        pl, calls = _fake_pl(self.task, self.model)
        WS.install(pl, self.task)
        pl.weights_for(self.meta, "cuda:0", task=self.task)
        self.assertEqual(calls, [("weights_for", self.task)])

    def test_works_without_p2(self):
        """D needs no on-disk weight cache: only prefix_live.weights_for is routed (install adds no other entry)
        and a miss is the plain vehicle."""
        os.environ.update({WS.ENV: f"mk_weights_nop2_{os.getpid()}", WS.REPORT_ENV: self.rep, "RANK": "0",
                           "WORLD_SIZE": "4"})
        pl, calls = _fake_pl(self.task, self.model)
        before = set(vars(pl))
        WS.install(pl, self.task)
        self.assertEqual(set(vars(pl)) - before, {"_mk_weights_share"}, "install must route weights_for only")
        self.assertTrue(pl._mk_weights_share)
        out = pl.weights_for(self.meta, "cuda:0", task=self.task)
        self.assertEqual(out[3], {"index": 5})
        self.assertEqual(calls, [("weights_for", self.task)])

    def test_no_holder_falls_back_once_and_reports(self):
        os.environ.update({WS.ENV: f"mk_weights_absent_{os.getpid()}", WS.REPORT_ENV: self.rep, "RANK": "0",
                           "WORLD_SIZE": "4"})
        pl, calls = _fake_pl(self.task, self.model)
        WS.install(pl, self.task)
        WS.install(pl, self.task)            # idempotent
        pl.weights_for(self.meta, "cuda:0", task=self.task)
        pl.weights_for(self.meta, "cuda:0", task=self.task)
        self.assertEqual(len(calls), 2, "the vehicle both times")
        rec = json.load(open(os.path.join(self.rep, f"{os.getpid()}.json")))
        self.assertEqual(rec["state"], "miss")
        self.assertEqual(len(WS._FAILED), 1, "a miss is not asked again")

    def test_key_mismatch_is_a_miss_through_the_wire(self):
        name = f"mk_weights_test_{os.getpid()}"
        os.environ.update({WS.ENV: name, WS.REPORT_ENV: self.rep, "RANK": "0", "WORLD_SIZE": "4"})
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(WS.address(name, 0))
        srv.listen(4)
        got = []

        def serve():
            conn, _ = srv.accept()
            with conn:
                got.append(WS._recv(conn))
                WS._send(conn, {"ok": True, "key": "other", "detail": {"rank": 3}})
        th = threading.Thread(target=serve, daemon=True)
        th.start()
        pl, calls = _fake_pl(self.task, self.model)
        WS.install(pl, self.task)
        pl.weights_for(self.meta, "cuda:0", task=self.task)
        th.join(10)
        srv.close()
        self.assertEqual(got[0]["rank"], 0)
        self.assertEqual(len(got[0]["key"]), 64)
        self.assertEqual(calls, [("weights_for", self.task)], "mismatch -> the vehicle")
        rec = json.load(open(os.path.join(self.rep, f"{os.getpid()}.json")))
        self.assertEqual((rec["state"], rec["why"]), ("miss", "key mismatch"))
        self.assertIn("rank", rec["fields"])

    def test_wrap_loader_only_touches_prefix_live(self):
        mods = {}

        def load(task_dir, name):
            pl, _ = _fake_pl(self.task, self.model)
            mods[name] = pl
            return pl
        w = WS.wrap_loader(load)
        self.assertIs(WS.wrap_loader(w), w)
        w(self.task, "prefix_live")
        w(self.task, "synth_ref")
        self.assertTrue(getattr(mods["prefix_live"], "_mk_weights_share", False))
        self.assertFalse(getattr(mods["synth_ref"], "_mk_weights_share", False))


class StageGateHolderTest(_Env, unittest.TestCase):
    """stage_gate.py's held legs (D): a holder only for a live-prefix task whose stage dir has weights_share.py, only
    with the TP group held, never with MK_STAGE_GATE_SHARE_WEIGHTS=0; its name reaches every leg; it is stopped."""

    def setUp(self):
        super().setUp()
        import stage_gate
        self.G = stage_gate
        self._g = os.environ.get(stage_gate.SHARE_ENV)

    def tearDown(self):
        if self._g is None:
            os.environ.pop(self.G.SHARE_ENV, None)
        else:
            os.environ[self.G.SHARE_ENV] = self._g
        super().tearDown()

    def test_when_a_holder_starts(self):
        root, layer, stages = self.make_root(tps=(1,), prefix=True)
        task = stages[0]["task_dir"]
        made = []

        class FakeHolder:
            name, ready_s = "mk_weights_gate", 1.0

            def __init__(self, *a):
                made.append(a)

            def wait(self):
                return None
        with mock.patch.object(SS, "WeightsHolder", FakeHolder):
            self.assertIsNone(self.G._weights_holder(task, layer, self.tmp), "no TP group held")
            os.environ["HIP_VISIBLE_DEVICES"] = "4,5,6,7"
            self.assertIsNotNone(self.G._weights_holder(task, layer, self.tmp))
            os.environ[self.G.SHARE_ENV] = "0"
            self.assertIsNone(self.G._weights_holder(task, layer, self.tmp), "switched off")
            os.environ.pop(self.G.SHARE_ENV)
            os.remove(os.path.join(task, "weights_share.py"))
            self.assertIsNone(self.G._weights_holder(task, layer, self.tmp), "stage dir without weights_share.py")
        root, layer, stages = self.make_root(tps=(1,), prefix=False)
        with mock.patch.object(SS, "WeightsHolder", FakeHolder):
            self.assertIsNone(self.G._weights_holder(stages[0]["task_dir"], layer, self.tmp), "dump task")
        self.assertEqual(len(made), 1)

    def test_failed_holder_is_no_holder(self):
        root, layer, stages = self.make_root(tps=(1,), prefix=True)
        os.environ["HIP_VISIBLE_DEVICES"] = "4,5,6,7"

        class Bad:
            def __init__(self, *a):
                raise RuntimeError("boom")
        with mock.patch.object(SS, "WeightsHolder", Bad):
            self.assertIsNone(self.G._weights_holder(stages[0]["task_dir"], layer, self.tmp))
        self.assertIn("boom", json.load(open(os.path.join(self.tmp, "weights_share.json")))["error"])

    def test_legs_get_the_holder_and_it_is_stopped(self):
        root, layer, stages = self.make_root(tps=(1,), prefix=True)
        task = stages[0]["task_dir"]
        json.dump({"layer_task": layer, "stage": "s0"}, open(os.path.join(task, "meta.json"), "w"))
        os.environ["HIP_VISIBLE_DEVICES"] = "4,5,6,7"
        stopped, envs = [], []

        class FakeHolder:
            name, ready_s = "mk_weights_gate", 1.0

            def __init__(self, *a):
                pass

            def wait(self):
                return None

            def stop(self):
                stopped.append(1)
                return [{"unchanged": True, "served": 4}]

        def fake_gpu_legs(run, *a):
            run("run", [])
            return {}, []
        ws = os.path.join(self.tmp, "ws")
        os.makedirs(ws)
        with mock.patch.object(SS, "WeightsHolder", FakeHolder), \
                mock.patch.object(self.G, "_gpu_legs", fake_gpu_legs), \
                mock.patch.object(SS, "_run", lambda d, lock, e, *a: envs.append(e) or {}):
            self.G._legs_here(task, ws, "s0", os.path.join(self.tmp, "gw"))
        self.assertEqual(stopped, [1])
        self.assertEqual(envs[0]["MK_WEIGHTS_SHARE"], "mk_weights_gate")
        rep = json.load(open(os.path.join(self.tmp, "gw", "weights_share.json")))
        self.assertTrue(rep["unchanged"])


class LivePrefixTest(_Env, unittest.TestCase):
    def test_only_vllm_live_prefix_tasks_share(self):
        root, layer, _ = self.make_root(prefix=True)
        self.assertTrue(SS.live_prefix(layer))
        meta = json.load(open(os.path.join(layer, "meta.json")))
        json.dump(dict(meta, framework={"name": "sglang"}), open(os.path.join(layer, "meta.json"), "w"))
        self.assertFalse(SS.live_prefix(layer), "an SGLang task's generator is prefix_live_sglang")
        root, layer, _ = self.make_root(prefix=False)
        self.assertFalse(SS.live_prefix(layer), "a dump task restores layer_weights/")


class StalePinsTest(_Env, unittest.TestCase):
    def test_weights_share_optional(self):
        self.assertIn("weights_share.py", SS.STAGE_HARNESS)
        self.assertIn("weights_share.py", SS.OPTIONAL_HARNESS)


if __name__ == "__main__":
    unittest.main()
