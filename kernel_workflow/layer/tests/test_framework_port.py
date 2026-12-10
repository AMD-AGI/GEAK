"""CPU tests of framework_port.py (the bounded harness port driver, fw_port C) and port_guard.py (its diff guard).

A temp git repo holds a fake harness tree (fake freeze_layer.py / verify_freeze.py / gpu_lock.sh whose behaviour
an env var scripts), so init / freeze / classify / guard / finish run end to end without a GPU or a framework.
Log excerpts and facts/kv.json extracts of real ver_robust runs are fixtures under ``fixtures/framework_port``.
"""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
_FIX = os.path.join(_HERE, "fixtures", "framework_port")
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
sys.path.insert(0, _SCRIPTS)

import framework_port as FP  # noqa: E402
import port_guard as PG  # noqa: E402

GIT_ID = ["-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false",
          "-c", "init.defaultBranch=main", "-c", "safe.directory=*"]


def _fx(name):
    with open(os.path.join(_FIX, name)) as fh:
        return fh.read()


def _write(root, rel, text, mode=None):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write(textwrap.dedent(text))
    if mode:
        os.chmod(p, mode)
    return p


def _run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = FP.main(argv)
    out = buf.getvalue().strip().splitlines()
    return rc, json.loads(out[-1])


FAKE_FREEZE = r'''
import json, os, sys, time
cmd = sys.argv[1]
task = sys.argv[sys.argv.index("--task") + 1]
sc = os.environ.get("FAKE_SCENARIO", "pass")
if cmd == "init":
    if "--" not in sys.argv or not sys.argv[sys.argv.index("--") + 1:]:
        raise SystemExit("pass the deployed serve flags after --")   # the real freeze_layer.py init
    os.makedirs(task, exist_ok=True)
    json.dump({"args": sys.argv[4:], "flags": sys.argv[sys.argv.index("--") + 1:]},
              open(os.path.join(task, "freeze_spec.json"), "w"))
    print("[freeze_layer] init ok")
    sys.exit(3 if sc == "init_fail" else 0)
steps = ["scaffold", "capture", "generate", "pin", "smoke", "controls", "static"]
def status(failing=None, detail=""):
    st = {}
    for s in steps:
        if s == failing:
            st[s] = {"ok": False, "detail": detail}
            break
        st[s] = {"ok": True, "detail": "ok"}
    json.dump(st, open(os.path.join(task, "freeze_status.json"), "w"))
if sc == "hang":
    time.sleep(120)
if sc == "many_tb":
    for i in range(25):
        print("Traceback (most recent call last):")
        print('  File "%s/freeze_layer.py", line %d, in step' % (task, 100 + i))
        print("RuntimeError: unrelated %d" % i)
    os.makedirs(os.path.join(os.environ["MK_KEEP_RANK_LOGS"], "leg_correct"), exist_ok=True)
    open(os.path.join(os.environ["MK_KEEP_RANK_LOGS"], "leg_correct", "rank1.log"), "w").write(
        "Traceback (most recent call last):\n"
        '  File "%s/mp_harness.py", line 9, in rank\n'
        "ModuleNotFoundError: No module named 'unittest.mock'\n" % task)
    status("capture", "prefix capture failed")
    sys.exit(1)
if sc == "recovered_numerics":
    ranks = os.environ["MK_KEEP_RANK_LOGS"]
    os.makedirs(os.path.join(ranks, "ref"), exist_ok=True)
    open(os.path.join(ranks, "ref", "rank0.log"), "w").write(
        "Traceback (most recent call last):\n"
        '  File "%s/mp_harness.py", line 9, in serve\n'
        "RuntimeError: The server socket has failed to listen on any local network address. "
        "address already in use\n" % task)
    os.makedirs(os.path.join(ranks, "stub.2"), exist_ok=True)
    open(os.path.join(ranks, "stub.2", "rank1.log"), "w").write(
        "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 2 GiB\n")
    status("smoke", "CORRECTNESS: FAIL max_rel_err 0.3 > tol")
    sys.exit(1)
if sc == "importerror":
    print("[freeze_layer] capture: FAIL prefix capture failed")
    print("Traceback (most recent call last):")
    print('  File "%s/synth_ref.py", line 271, in build' % task)
    print("    pool.wait_ready()")
    print("RuntimeError: pool synth_ref: setup; rank 3 exited 1:")
    print('[rank3]:   File "%s/prefix_live.py", line 554, in __init__' % task)
    print("[rank3]:     from vllm.v1.worker.gpu.attn_utils import get_kv_cache_spec")
    print("[rank3]: ImportError: cannot import name 'get_kv_cache_spec' from 'vllm.v1.worker.gpu.attn_utils'")
    ranks = os.environ.get("MK_KEEP_RANK_LOGS")
    if ranks:
        os.makedirs(os.path.join(ranks, "synth_ref"), exist_ok=True)
        open(os.path.join(ranks, "synth_ref", "rank3.log"), "w").write(
            "full rank 3 log\n" + "x" * 3000 + "\nTraceback (most recent call last):\n"
            '  File "%s/prefix_live.py", line 554, in __init__\n'
            "    from vllm.v1.worker.gpu.attn_utils import get_kv_cache_spec\n"
            "ImportError: cannot import name 'get_kv_cache_spec' from 'vllm.v1.worker.gpu.attn_utils'\n" % task)
    status("capture", "prefix capture failed")
    sys.exit(1)
if sc == "noisy_once":
    flag = os.path.join(task, ".noisy_done")
    if not os.path.exists(flag):
        open(flag, "w").close()
        status("smoke", "case w1: stub speedup 1.3 outside (0.9, 1.1) (noisy GPU? rerun --from smoke)")
        sys.exit(1)
os.makedirs(os.path.join(task, "facts"), exist_ok=True)
kv = os.environ.get("FAKE_KV")
if kv:
    open(os.path.join(task, "facts", "kv.json"), "w").write(open(kv).read())
status()
print("FREEZE_LAYER: DONE")
'''

FAKE_VERIFY = r'''
import json, os, sys
sc = os.environ.get("FAKE_VERIFY", "pass")
ev = os.path.dirname(os.path.dirname(os.getcwd()))
rep = os.path.join(ev, "verify", os.path.basename(os.getcwd()) + ".json")
os.makedirs(os.path.dirname(rep), exist_ok=True)
errs = [] if sc == "pass" else ["timing contended: w1_ctx1024: stub speedup 0.25 outside [0.9, 1.1] with interference"]
json.dump({"ok": not errs, "errors": errs}, open(rep, "w"))
print("FREEZE_VERIFY: %s (%d errors) report=%s" % ("PASS" if not errs else "FAIL", len(errs), rep))
sys.exit(0 if not errs else 1)
'''

FAKE_PROBE = r'''
import json, os, sys
out = sys.argv[sys.argv.index("--out") + 1]
os.makedirs(os.path.dirname(out), exist_ok=True)
sc = os.environ.get("FAKE_PROBE_STATUS", "block")
if sc == "crash":
    raise SystemExit("boom")
v = {"status": "block", "missing": ["prefix_live.py:554 vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec "
                                    "(no 'get_kv_cache_spec')"], "hazards": ["cwd_shadows_stdlib"],
     "reasons": ["2 missing"]}
if sc == "ok":
    v = {"status": "ok", "reasons": []}
elif sc == "inventory":
    v = {"status": "block", "missing": [], "reasons": ["inventory error: boom"]}
json.dump({"schema": "mk.probe/1", "argv": sys.argv[1:], "verdict": v}, open(out, "w"))
print("FW_PROBE: " + v["status"])
sys.exit(0 if v["status"] == "ok" else 4)
'''

PRESET = """--kind
csa_moe
--target
vllm.models.x:DecoderLayer
--model
/models/DeepSeek-V4-Flash
--tp
4
--tp-groups
@TPG@
--gpu-pool
@POOL@
--framework-info
{"name": "vllm", "image_digest": "sha256:new"}
--framework
vllm
--gpu-lock
@GL@
--
--tensor-parallel-size
4
"""


class _Run(unittest.TestCase):
    """A temp git repo with a fake harness tree, a preset and a tool dir with a fake fw_probe."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.repo = os.path.join(self.root, "repo")
        S = "kernel_workflow/layer/scripts/"
        _write(self.repo, S + "freeze_layer.py", FAKE_FREEZE)
        _write(self.repo, S + "verify_freeze.py", FAKE_VERIFY)
        _write(self.repo, S + "frameworks.py", "def eager_flags():\n    return ['--enforce-eager']\n")
        _write(self.repo, S + "cases_vllm.py", "WIDTHS = (1,)\n")
        _write(self.repo, "kernel_workflow/layer/knowledge/k.md", "k\n")
        _write(self.repo, "kernel_workflow/scripts/gpu_lock.sh", "#!/bin/bash\nshift\nexec \"$@\"\n", 0o755)
        _write(self.repo, "e2e_workflow/scripts/harness_lib.py", "X = 1\n")
        _write(self.repo, "e2e_workflow/other/ignored.txt", "not snapshotted\n")
        subprocess.run(["git"] + GIT_ID + ["init", "-q", self.repo], check=True)
        subprocess.run(["git"] + GIT_ID + ["-C", self.repo, "add", "-A"], check=True)
        subprocess.run(["git"] + GIT_ID + ["-C", self.repo, "commit", "-q", "-m", "c0"], check=True)
        self.preset = _write(self.root, "p.args", PRESET)
        self.tool = os.path.join(self.root, "tool")
        _write(self.tool, "fw_probe.py", FAKE_PROBE)
        self.run_dir = os.path.join(self.root, "run")
        env = {k: v for k, v in os.environ.items() if k not in ("IMAGE_DIGEST", "FAKE_SCENARIO", "FAKE_VERIFY",
                                                                  "FAKE_KV", "NO_VERIFY", "FAKE_PROBE_STATUS",
                                                                  "MK_KEEP_RANK_LOGS")}
        self.env = mock.patch.dict(os.environ, env, clear=True)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.root, ignore_errors=True)

    def init(self, *extra):
        rc, r = _run(["init", "--run", self.run_dir, "--repo", self.repo, "--rev", "HEAD", "--framework", "vllm",
                      "--preset", self.preset, "--gpus", "0+1+2+3", "--tool-scripts", self.tool] + list(extra))
        self.assertEqual(rc, 0, r)
        self.assertTrue(r["ok"], r)
        return r

    def snap_git(self, *args):
        return subprocess.run(["git"] + GIT_ID + ["-C", os.path.join(self.run_dir, "snap")] + list(args),
                              stdout=subprocess.PIPE, text=True, check=True).stdout


class InitBudgetTest(_Run):
    def test_init_snapshot_state_preset(self):
        r = self.init()
        snap = os.path.join(self.run_dir, "snap")
        self.assertTrue(os.path.isfile(os.path.join(snap, "kernel_workflow/layer/scripts/freeze_layer.py")))
        self.assertTrue(os.path.isfile(os.path.join(snap, "e2e_workflow/scripts/harness_lib.py")))
        self.assertFalse(os.path.exists(os.path.join(snap, "e2e_workflow/other")))
        self.assertEqual(self.snap_git("rev-list", "--count", "HEAD").strip(), "1")
        st = json.load(open(os.path.join(self.run_dir, "state.json")))
        for k in ("schema", "started_epoch", "deadline_epoch", "max_rounds", "rounds_used", "attempts", "status",
                  "history"):
            self.assertIn(k, st)
        self.assertEqual((st["max_rounds"], st["rounds_used"], st["status"]), (3, 0, "running"))
        self.assertAlmostEqual(st["deadline_epoch"] - st["started_epoch"], 8 * 3600, delta=1)
        self.assertEqual(st["task_name"], "DeepSeek-V4-Flash_csa_moe_tp4_task")
        self.assertEqual(r["workflow_dir"], os.path.join(snap, "kernel_workflow"))
        text = open(os.path.join(self.run_dir, "preset.args")).read()
        self.assertNotIn("@", text.replace("sha256", ""))
        self.assertIn(os.path.join(snap, "kernel_workflow/scripts/gpu_lock.sh"), text)
        self.assertIn("0+1+2+3", text)
        self.assertIn("kernel_workflow/layer/scripts/frameworks.py", r["allowed_files"])
        self.assertNotIn("kernel_workflow/layer/scripts/verify_freeze.py", r["allowed_files"])

    def test_init_refusals(self):
        self.init()
        rc, r = _run(["init", "--run", self.run_dir, "--repo", self.repo, "--rev", "HEAD", "--framework", "vllm",
                      "--preset", self.preset, "--gpus", "0+1+2+3"])
        self.assertEqual(rc, 0)
        self.assertFalse(r["ok"])
        self.assertIn("already initialised", r["error"])
        other = os.path.join(self.root, "run2")
        for over, want in (({"--framework": "sglang"}, "not --framework"), ({"--gpus": "0,1"}, "one TP group"),
                           ({"--scope": "everything"}, "--scope")):
            opts = {"--run": other, "--repo": self.repo, "--rev": "HEAD", "--framework": "vllm",
                    "--preset": self.preset, "--gpus": "0+1+2+3"}
            opts.update(over)
            rc, r = _run(["init"] + [x for kv in opts.items() for x in kv])
            self.assertEqual(rc, 0, r)
            self.assertFalse(r["ok"], over)
            self.assertIn(want, r["error"])

    def test_budget(self):
        self.init("--max-rounds", "2", "--wall-hours", "1")
        rc, b = _run(["budget", "--run", self.run_dir])
        self.assertTrue(b["ok"])
        self.assertEqual((b["rounds_left"], b["why"]), (2, ""))
        self.assertGreater(b["seconds_left"], 3000)
        st = FP.load_state(self.run_dir)
        st["rounds_used"] = 2
        FP.save_state(self.run_dir, st)
        rc, b = _run(["budget", "--run", self.run_dir])
        self.assertEqual((b["ok"], b["why"], b["rounds_left"]), (False, "rounds", 0))
        st["rounds_used"] = 0
        FP.save_state(self.run_dir, st)
        with mock.patch.object(FP, "_now", return_value=st["deadline_epoch"] + 1):
            rc, b = _run(["budget", "--run", self.run_dir])
        self.assertEqual((b["ok"], b["why"]), (False, "wall"))
        # the budget's own fields are sealed at init: a porter moving the deadline / the round cap is refused
        for k, val in (("deadline_epoch", st["deadline_epoch"] + 3600), ("max_rounds", 9)):
            bad = dict(st, **{k: val})
            FP.save_state(self.run_dir, bad)
            rc, b = _run(["budget", "--run", self.run_dir])
            self.assertEqual((rc, b["ok"], b.get("tampered")), (0, False, True), k)
        FP.save_state(self.run_dir, st)
        rc, b = _run(["budget", "--run", self.run_dir, "--seal", "0" * 64])
        self.assertTrue(b.get("tampered"), "the workflow's held seal wins over state.json")


class FreezeTest(_Run):
    def freeze(self, n=0, timeout=600):
        rc, r = _run(["freeze", "--run", self.run_dir, "--n", str(n), "--timeout-s", str(timeout)])
        self.assertEqual(rc, 0, r)
        return r, json.load(open(os.path.join(self.run_dir, f"attempt_{n}", "outcome.json")))

    def test_pass_with_drift_then_classify(self):
        self.init("--facts-ref", os.path.join(_FIX, "kv_old.json"))
        os.environ["FAKE_KV"] = os.path.join(_FIX, "kv_new_pristine.json")
        os.environ["FAKE_PROBE_STATUS"] = "ok"
        _run(["probe", "--run", self.run_dir, "--n", "0"])
        r, o = self.freeze()
        self.assertTrue(r["ok"], r)
        self.assertTrue(r["ran"])
        self.assertEqual((o["freeze_exit"], o["verify_exit"]), (0, 0))
        self.assertTrue(o["verify_line"].startswith("FREEZE_VERIFY: PASS"))
        self.assertEqual(len(o["facts_drift"]["drift"]), 3)
        log = open(o["logs"]["freeze_log"]).read()
        self.assertIn("FREEZE_EXIT 0", log)
        self.assertIn("UT_FREEZE_DONE", log)
        self.assertIn("VERIFY_EXIT 0", open(o["logs"]["verify_log"]).read())
        spec = json.load(open(os.path.join(o["task_dir"], "freeze_spec.json")))
        self.assertIn("0+1+2+3", spec["args"])
        self.assertEqual(spec["flags"], ["--tensor-parallel-size", "4"], "the preset's serve flags reach init after --")
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertEqual((c["class"], c["rule"]), ("harness_drift", "facts_drift"))
        self.assertTrue(os.path.isfile(os.path.join(self.run_dir, "round_0", "classification.json")))

    def test_pass_no_drift_ported(self):
        self.init("--facts-ref", os.path.join(_FIX, "kv_old.json"))
        os.environ["FAKE_KV"] = os.path.join(_FIX, "kv_new_freeze2.json")
        os.environ["FAKE_PROBE_STATUS"] = "ok"
        rc, p = _run(["probe", "--run", self.run_dir, "--n", "0"])
        self.assertTrue(p["ok"], p)
        r, o = self.freeze()
        self.assertEqual(o["facts_drift"]["drift"], [])
        self.assertEqual(len(o["facts_drift"]["info"]), 3)
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertEqual(c["class"], "pass")
        rc, f = _run(["finish", "--run", self.run_dir, "--status", "ported"])
        self.assertEqual(f["status"], "ported")
        pr = json.load(open(f["port_result"]))
        self.assertEqual(pr["status"], "ported")
        self.assertEqual(pr["workflow_dir"], os.path.join(self.run_dir, "snap", "kernel_workflow"))
        self.assertEqual(pr["task_dir"], o["task_dir"])
        self.assertTrue(pr["verify_report"].endswith(".json"))
        self.assertEqual((pr["diff"]["added"], pr["diff"]["removed"], pr["rounds"]), (0, 0, 0))
        self.assertFalse(pr["review_required"])
        self.assertEqual(FP.load_state(self.run_dir)["status"], "ported")

    def test_rank_log_tracebacks_survive_a_long_freeze_log(self):
        self.init()
        os.environ["FAKE_SCENARIO"] = "many_tb"
        r, o = self.freeze()
        self.assertFalse(r["ok"])
        types = [t["exc_type"] for t in o["tracebacks"]]
        self.assertEqual(types[:20], ["RuntimeError"] * 20, "the first 20 as before")
        self.assertEqual(types[20:], ["ModuleNotFoundError"], "the kept rank log's cause is appended")
        self.assertEqual([t["exc_type"] for t in o["rank_logs"]["tracebacks"]], ["ModuleNotFoundError"])
        self.assertEqual(o["rank_logs"]["files"], [os.path.join("leg_correct", "rank1.log")])
        self.assertTrue(o["rank_logs"]["merged"], "capture failed before any verdict: merged")

    def test_recovered_pool_logs_do_not_change_a_numerics_classification(self):
        # review fix: kept logs of pools that verify / wait_ready recovered from (lost port respawn, OOM retry) are
        # listed but do not feed classify once the attempt got past capture
        self.init()
        os.environ["FAKE_SCENARIO"] = "recovered_numerics"
        r, o = self.freeze()
        self.assertFalse(r["ok"])
        self.assertEqual(o["failing_step"], "smoke")
        self.assertFalse(o["rank_logs"]["merged"])
        self.assertEqual(o["rank_logs"]["files"], [os.path.join("ref", "rank0.log"), os.path.join("stub.2", "rank1.log")])
        self.assertEqual([t["exc_type"] for t in o["rank_logs"]["tracebacks"]], ["RuntimeError"])
        self.assertFalse(any("rank_logs" in t["source"] for t in o["tracebacks"]))
        self.assertFalse(any("rank_logs" in p for p in o["logs"]["outs"]))
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertEqual((c["class"], c["rule"]), ("not_port", "numerics"), c)

    def test_import_error_classified(self):
        self.init()
        os.environ["FAKE_SCENARIO"] = "importerror"
        r, o = self.freeze()
        self.assertFalse(r["ok"])
        self.assertEqual((o["freeze_exit"], o["failing_step"], o["verify_exit"]), (1, "capture", None))
        types = [t["exc_type"] for t in o["tracebacks"]]
        self.assertIn("ImportError", types)
        tb = o["tracebacks"][types.index("ImportError")]
        self.assertTrue(tb["frames"][-1]["path"].endswith("prefix_live.py"))
        ranks = os.path.join(self.run_dir, "attempt_0", "rank_logs", "synth_ref", "rank3.log")
        self.assertIn(ranks, o["logs"]["outs"], "MK_KEEP_RANK_LOGS points into the attempt; its logs are parsed")
        self.assertEqual(o["rank_logs"]["dir"], os.path.join(self.run_dir, "attempt_0", "rank_logs"))
        self.assertEqual(o["rank_logs"]["files"], [os.path.join("synth_ref", "rank3.log")])
        (rtb,) = o["rank_logs"]["tracebacks"]
        self.assertEqual((rtb["exc_type"], rtb["source"], rtb["header"]), ("ImportError", ranks, True))
        self.assertTrue(rtb["frames"][-1]["path"].endswith("prefix_live.py"))
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertEqual((c["class"], c["rule"]), ("harness_drift", "ImportError_from_harness"))
        self.assertIn("prefix_live.py", c["suspects"]["files"])
        rc, f = _run(["finish", "--run", self.run_dir, "--status", "ported"])
        self.assertEqual((f["status"], f["reason"]), ("port_failed", "error"))
        self.assertIn("refused", json.load(open(f["port_result"]))["why"])

    def test_smoke_timing_rerun(self):
        self.init()
        os.environ["FAKE_SCENARIO"] = "noisy_once"
        r, o = self.freeze()
        self.assertTrue(r["ok"], r)
        self.assertIn("smoke failed on the timing band only: rerun 1/2", open(o["logs"]["freeze_log"]).read())

    def test_verify_timing_not_port(self):
        self.init()
        os.environ["FAKE_VERIFY"] = "timing"
        r, o = self.freeze()
        self.assertFalse(r["ok"])
        self.assertEqual((o["failing_step"], o["verify_exit"]), ("verify", 1))
        self.assertEqual(len(o["verify_errors"]), 1)
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertEqual((c["class"], c["rule"]), ("not_port", "timing"))

    def test_timeout_kills_own_group(self):
        self.init()
        os.environ["FAKE_SCENARIO"] = "hang"
        t0 = time.time()
        r, o = self.freeze(timeout=3)
        self.assertLess(time.time() - t0, 60)
        self.assertTrue(o["timed_out"])
        self.assertEqual(o["failing_step"], "timeout")
        self.assertFalse(o["ok"])

    def test_image_digest_refusal(self):
        self.init()
        os.environ["IMAGE_DIGEST"] = "sha256:other"
        r, o = self.freeze()
        self.assertEqual(o["failing_step"], "preset")
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertEqual((c["class"], c["rule"]), ("not_port", "preset_digest"))

    def test_one_attempt_per_n(self):
        self.init()
        self.freeze()
        rc, r = _run(["freeze", "--run", self.run_dir, "--n", "0"])
        self.assertFalse(r["ok"])
        self.assertIn("exists already", r["error"])

    def test_probe(self):
        self.init()
        rc, p = _run(["probe", "--run", self.run_dir, "--n", "0"])
        self.assertEqual(rc, 0)
        self.assertTrue(p["ok"], p)
        self.assertEqual((p["status"], p["exit"]), ("block", 4))
        rec = json.load(open(p["probe"]))
        self.assertIn(os.path.join(self.run_dir, "snap", "kernel_workflow/layer/scripts"), rec["argv"])
        self.assertIn(os.path.join(self.run_dir, "preset.args"), rec["argv"])
        # an import error from a harness frame wins over the probe, a timing failure over a probe hazard
        os.environ["FAKE_SCENARIO"] = "importerror"
        self.freeze()
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertEqual(c["rule"], "ImportError_from_harness")
        self.assertEqual(c["probe"], p["probe"])


class GuardTest(_Run):
    def guard(self, n):
        rc, g = _run(["guard", "--run", self.run_dir, "--round", str(n)])
        self.assertEqual(rc, 0, g)
        return g

    def test_commit_reject_empty_head(self):
        self.init()
        S = os.path.join(self.run_dir, "snap", "kernel_workflow/layer/scripts")
        with open(os.path.join(S, "frameworks.py"), "a") as fh:
            fh.write("\n\ndef sglang_eager_flags():\n    return ['--disable-decode-cuda-graph']\n")
        _write(os.path.join(self.run_dir, "snap"), "kernel_workflow/layer/tests/test_port_round1.py",
               "def test_x():\n    assert True\n")
        g = self.guard(1)
        self.assertEqual(g["action"], "committed", g)
        self.assertEqual(self.snap_git("rev-list", "--count", "HEAD").strip(), "2")
        self.assertTrue(os.path.getsize(g["diff"]) > 0)
        # a verify_freeze edit: rejected, tree reset
        with open(os.path.join(S, "verify_freeze.py"), "a") as fh:
            fh.write("\nX = 1\n")
        _write(os.path.join(self.run_dir, "snap"), "kernel_workflow/layer/scripts/new_helper.py", "Y = 2\n")
        g = self.guard(2)
        self.assertEqual(g["action"], "rejected")
        self.assertFalse(g["accepted"])
        self.assertFalse(os.path.exists(os.path.join(S, "new_helper.py")))
        self.assertNotIn("X = 1", open(os.path.join(S, "verify_freeze.py")).read())
        self.assertEqual(self.snap_git("status", "--porcelain").strip(), "")
        # a tolerance edit in an allowed file: rejected
        with open(os.path.join(S, "cases_vllm.py"), "w") as fh:
            fh.write("WIDTHS = (1, 2)\n")
        g = self.guard(3)
        self.assertEqual(g["action"], "rejected")
        self.assertTrue(any(v["rule"] == "token" for v in g["violations"]), g)
        # nothing changed
        g = self.guard(4)
        self.assertEqual(g["action"], "empty")
        self.assertEqual(FP.load_state(self.run_dir)["rounds_used"], 4)
        # the porter committed itself: rejected and the head restored
        head = self.snap_git("rev-parse", "HEAD").strip()
        with open(os.path.join(S, "frameworks.py"), "a") as fh:
            fh.write("\nZ = 3\n")
        self.snap_git("commit", "-qam", "sneaky")
        g = self.guard(5)
        self.assertEqual(g["action"], "rejected")
        self.assertTrue(any(v["rule"] == "snapshot_head" for v in g["violations"]))
        self.assertEqual(self.snap_git("rev-parse", "HEAD").strip(), head)

    def test_finish_port_failed_report(self):
        self.init("--framework-src", "/src/vllm")
        os.environ["FAKE_SCENARIO"] = "importerror"
        _run(["freeze", "--run", self.run_dir, "--n", "0"])
        _run(["classify", "--run", self.run_dir, "--n", "0"])
        S = os.path.join(self.run_dir, "snap", "kernel_workflow/layer/scripts")
        with open(os.path.join(S, "frameworks.py"), "a") as fh:
            fh.write("\nA = 1\n")
        self.guard(1)
        _write(self.run_dir, "round_1/notes.md", "## New-source locations\n/src/vllm/vllm/v1/worker/gpu/attn_utils.py:137\n"
               "harness cases_vllm.py:810\n")
        rc, f = _run(["finish", "--run", self.run_dir, "--status", "port_failed", "--reason", "rounds"])
        pr = json.load(open(f["port_result"]))
        self.assertEqual((pr["status"], pr["reason"], pr["class"]), ("port_failed", "rounds", "harness_drift"))
        self.assertEqual(pr["new_source_locations"], ["/src/vllm/vllm/v1/worker/gpu/attn_utils.py:137"])
        self.assertEqual(pr["diffs_tried"], [os.path.join(self.run_dir, "round_1", "diff.patch")])
        self.assertTrue(pr["tracebacks"])
        self.assertEqual(pr["rounds"], 1)
        self.assertIn("never hand", pr["note"])

    def test_explained_drift_is_port_failed(self):
        self.init("--facts-ref", os.path.join(_FIX, "kv_old.json"))
        os.environ["FAKE_KV"] = os.path.join(_FIX, "kv_new_pristine.json")
        os.environ["FAKE_PROBE_STATUS"] = "ok"
        _run(["probe", "--run", self.run_dir, "--n", "0"])
        _run(["freeze", "--run", self.run_dir, "--n", "0"])
        _run(["classify", "--run", self.run_dir, "--n", "0"])
        drift = json.load(open(os.path.join(self.run_dir, "attempt_0", "outcome.json")))["facts_drift"]["drift"]
        rows = [{"cache": d["cache"], "field": d["field"], "source": "vllm/v1/core/x.py:1062", "why": "moved"}
                for d in drift]
        _write(self.run_dir, "round_1/drift_explained.json", json.dumps({"explained": rows[:-1]}))
        g = self.guard(1)
        self.assertTrue(g["drift_explained"])
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "1"])
        self.assertEqual(c["class"], "harness_drift", "one drifted field unexplained")
        _write(self.run_dir, "round_1/drift_explained.json", json.dumps({"explained": rows}))
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "1"])
        self.assertEqual((c["class"], c["rule"], c["attempt"]), ("not_port", "drift_explained", 0))
        self.assertTrue(c["review_required"])
        self.assertEqual(len(c["drift_explanations"]), 3)
        rc, f = _run(["finish", "--run", self.run_dir, "--status", "ported"])
        self.assertEqual(f["status"], "port_failed", "an explained but unfixed drift never ends ported")
        rc, f = _run(["finish", "--run", self.run_dir, "--status", "port_failed", "--reason", "not_port", "--force"])
        pr = json.load(open(f["port_result"]))
        self.assertEqual((pr["status"], pr["rule"], pr["review_required"]), ("port_failed", "drift_explained", True))
        self.assertEqual(len(pr["drift_explanations"]), 3)


class FinishCrashTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_finish_on_empty_run(self):
        run = os.path.join(self.root, "r")
        rc, f = _run(["finish", "--run", run, "--status", "port_failed", "--reason", "error", "--why", "init crashed"])
        self.assertEqual(rc, 0)
        pr = json.load(open(os.path.join(run, "port_result.json")))
        self.assertEqual((pr["status"], pr["reason"], pr["why"]), ("port_failed", "error", "init crashed"))
        rc, f = _run(["finish", "--run", run, "--status", "ported"])
        self.assertEqual(f["status"], "port_failed", "ported without a pass is refused")

    def test_crash_becomes_json(self):
        run = os.path.join(self.root, "r")
        rc, r = _run(["budget", "--run", run])
        self.assertEqual(rc, 1)
        self.assertEqual((r["ok"], r["crashed"], r["command"]), (False, True, "budget"))
        self.assertIn("state.json", r["error"])
        with mock.patch.dict(FP.COMMANDS, {"finish": mock.Mock(side_effect=KeyError("boom"))}):
            rc, r = _run(["finish", "--run", run, "--status", "ported"])
        self.assertEqual((rc, r["crashed"]), (1, True))
        pr = json.load(open(os.path.join(run, "port_result.json")))
        self.assertEqual((pr["status"], pr["reason"]), ("port_failed", "error"))
        rc, r = _run(["nonsense"])
        self.assertEqual((rc, r["ok"]), (1, False))
        p = subprocess.run([sys.executable, os.path.join(_SCRIPTS, "framework_port.py"), "classify", "--run", run,
                            "--n", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(p.returncode, 1)
        self.assertFalse(json.loads(p.stdout)["ok"])


class FactsDriftTest(unittest.TestCase):
    def load(self, name):
        return json.loads(_fx(name))

    def test_p5_window_source_detected(self):
        r = FP.kv_drift(self.load("kv_old.json"), self.load("kv_new_pristine.json"))
        self.assertEqual(sorted((d["field"], d["ref"], d["new"]) for d in r["drift"]),
                         [("window_source", "spec", "module")] * 3)
        self.assertEqual({d["cache"] for d in r["drift"]}, {
            "model.layers.4.attn.swa_cache", "model.layers.4.attn.compressor.state_cache",
            "model.layers.4.attn.indexer.compressor.state_cache"})
        self.assertEqual({(i["field"], i["new"]) for i in r["info"]}, {("spec.cls", "MLAAttentionSpec")})

    def test_after_port_only_info(self):
        r = FP.kv_drift(self.load("kv_old.json"), self.load("kv_new_freeze2.json"))
        self.assertEqual(r["drift"], [])
        self.assertEqual(len(r["info"]), 3)

    def test_keys_scalars_and_skips(self):
        old, new = self.load("kv_old.json"), self.load("kv_old.json")
        new["caches"][0]["block_size"] = 128
        new["caches"][0]["value_profile"] = {"amax": 1}
        new["caches"][0]["scales"] = {"k": 1}
        new["caches"][0]["metadata_cls"] = "Other"
        new["multi_cache"] = False
        new["caches"].pop()
        r = FP.kv_drift(old, new)
        fields = {(d["cache"], d["field"]) for d in r["drift"]}
        self.assertIn(("model.layers.4.attn", "block_size"), fields)
        self.assertIn(("", "multi_cache"), fields)
        self.assertIn(("", "cache_keys"), fields)
        self.assertNotIn(("model.layers.4.attn", "value_profile"), fields)
        self.assertNotIn(("model.layers.4.attn", "scales"), fields)
        self.assertIn(("model.layers.4.attn", "metadata_cls"), {(i["cache"], i["field"]) for i in r["info"]})

    def test_missing_files(self):
        r = FP.facts_drift("/nonexistent/task", os.path.join(_FIX, "kv_old.json"))
        self.assertFalse(r["checked"])


class TracebackTest(unittest.TestCase):
    def test_rank_prefix_and_headerless(self):
        tbs = FP.parse_tracebacks(_fx("n2_try2.freeze.log"))
        self.assertEqual([t["exc_type"] for t in tbs], ["RuntimeError", "ImportError"])
        self.assertTrue(tbs[0]["header"])
        self.assertFalse(tbs[1]["header"])
        self.assertEqual([os.path.basename(f["path"]) for f in tbs[1]["frames"]][-1], "prefix_live.py")
        self.assertEqual(tbs[1]["frames"][-1]["line"], 554)

    def test_truncated_tail(self):
        tbs = FP.parse_tracebacks(_fx("n2_try1.freeze.log"))
        self.assertEqual([t["exc_type"] for t in tbs], ["RuntimeError", "ValidationError"])
        self.assertEqual(tbs[1]["frames"][0]["path"], "vllm.py")
        self.assertTrue(FP.is_framework_path(tbs[1]["frames"][-1]["path"]))


class ClassifyRulesTest(unittest.TestCase):
    """Every rule of framework_port.classify on synthetic outcomes / real log excerpts."""

    def cls(self, outcome, probe=None, texts=(), **kw):
        o = dict({"ok": False, "freeze_exit": 1, "failing_step": "capture", "tracebacks": []}, **outcome)
        for t in texts:
            o["tracebacks"] = o["tracebacks"] + FP.parse_tracebacks(t)
        return FP.classify(o, probe, texts=list(texts), **kw)

    def test_pass(self):
        o = {"ok": True, "freeze_exit": 0, "verify_exit": 0, "failing_step": "",
             "verify_line": "FREEZE_VERIFY: PASS (0 errors)"}
        for st in ("ok", "degrade"):
            r = self.cls(o, {"verdict": {"status": st, "hazards": ["cwd_shadows_stdlib"] if st == "degrade" else []}})
            self.assertEqual((r["class"], r["review_required"]), ("pass", False), st)
        r = self.cls(o, {"verdict": {"status": "inconclusive", "reasons": ["3 names: no GPU visible"]}})
        self.assertEqual(r["class"], "pass", "inconclusive with its reason recorded")

    def test_pass_needs_a_current_clean_probe(self):
        o = {"ok": True, "freeze_exit": 0, "verify_exit": 0, "failing_step": "", "verify_line": "FREEZE_VERIFY: PASS"}
        for probe, cur in ((None, True), ({"verdict": {"status": "ok"}}, False),
                           ({"verdict": {"status": "block", "missing": [], "reasons": ["inventory error"]}}, True),
                           ({"verdict": {"status": "inconclusive"}}, True), ({"verdict": {}}, True)):
            r = self.cls(o, probe, probe_current=cur)
            self.assertEqual((r["class"], r["rule"]), ("unknown", "probe_unavailable"), (probe, cur))

    def test_pass_but_probe_missing(self):
        r = self.cls({"ok": True, "freeze_exit": 0, "failing_step": ""},
                     {"verdict": {"status": "block", "missing": ["cases_vllm.py:810 vllm.x:y (no 'y')"]}})
        self.assertEqual((r["class"], r["rule"]), ("harness_drift", "probe"))
        self.assertIn("cases_vllm.py", r["suspects"]["files"])

    def test_p1_argparse_harness_flag(self):
        r = self.cls({"freeze_exit": 2}, texts=[_fx("n1_argparse.freeze.log")], deployed=["--tp", "4"])
        self.assertEqual((r["class"], r["rule"]), ("harness_drift", "argparse_harness_flag"))
        self.assertEqual(r["suspects"]["reads"], ["flag --disable-cuda-graph"])

    def test_preset_flag_rejected_is_not_harness(self):
        t = "freeze_layer.py: error: unrecognized arguments: --enable-foo\n"
        r = self.cls({"freeze_exit": 2}, texts=[t], deployed=["--enable-foo"])
        self.assertNotEqual(r["rule"], "argparse_harness_flag")

    def test_numerics_before_probe_degrade_bits(self):
        o = {"freeze_exit": 1, "failing_step": "smoke",
             "step_status": {"smoke": {"ok": False, "detail": "CORRECTNESS: FAIL max_rel_err 0.3 > tol"}}}
        for probe in ({"verdict": {"status": "degrade", "hazards": ["cwd_shadows_stdlib"]}},
                      {"verdict": {"status": "degrade", "unknown_interfaces": ["vllm.kv_api"]}},
                      {"verdict": {"status": "ok"}}):
            r = self.cls(o, probe)
            self.assertEqual((r["class"], r["rule"]), ("not_port", "numerics"), probe)
        # a capture failure is still routed by the probe
        r = self.cls({}, {"verdict": {"status": "degrade", "hazards": ["cwd_shadows_stdlib"]}})
        self.assertEqual(r["rule"], "probe")

    def test_error_raised_deep_in_framework_is_not_harness_drift(self):
        t = ("Traceback (most recent call last):\n"
             '  File "/eval/layers/X_task/cases_vllm.py", line 746, in build\n'
             '  File "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/deepseek_v4.py", line 900, '
             "in forward\n"
             "AttributeError: 'NoneType' object has no attribute 'shape'\n")
        r = self.cls({}, {"verdict": {"status": "ok"}}, texts=[t])
        self.assertNotEqual(r["class"], "harness_drift", r)
        t2 = t.replace("AttributeError: 'NoneType' object has no attribute 'shape'",
                       "TypeError: forward() got an unexpected keyword argument 'kv_cache_specs'")
        r = self.cls({}, {"verdict": {"status": "ok"}}, texts=[t2])
        self.assertEqual((r["class"], r["rule"]), ("harness_drift", "TypeError_from_harness"),
                         "a call-signature TypeError of the callable the harness called")
        t3 = ("Traceback (most recent call last):\n"
              '  File "/eval/layers/X_task/prefix_live.py", line 554, in __init__\n'
              '  File "<frozen importlib._bootstrap>", line 1360, in _find_and_load\n'
              "ModuleNotFoundError: No module named 'vllm.v1.worker.gpu.attn_utils'\n")
        r = self.cls({}, None, texts=[t3])
        self.assertEqual(r["rule"], "ModuleNotFoundError_from_harness", "import machinery frames are skipped")

    def test_p3_try1_with_probe_hazard(self):
        probe = {"verdict": {"status": "degrade", "hazards": ["cwd_shadows_stdlib"]}}
        r = self.cls({}, probe, texts=[_fx("n2_try1.freeze.log")])
        self.assertEqual((r["class"], r["rule"]), ("harness_drift", "probe"))
        self.assertTrue(any("cwd_shadows_stdlib" in e for e in r["evidence"]))
        r = self.cls({}, None, texts=[_fx("n2_try1.freeze.log")])
        self.assertEqual(r["class"], "unknown", "without the probe the P3 log alone does not say")

    def test_p4_import_error(self):
        r = self.cls({}, None, texts=[_fx("n2_try2.freeze.log")])
        self.assertEqual((r["class"], r["rule"]), ("harness_drift", "ImportError_from_harness"))
        self.assertIn("prefix_live.py:554", r["evidence"][0])

    def test_attribute_error_framework_only_is_not_drift(self):
        t = ('Traceback (most recent call last):\n  File "/usr/lib/python3/dist-packages/vllm/a.py", line 3, in f\n'
             "AttributeError: 'X' object has no attribute 'y'\n")
        r = self.cls({}, {"verdict": {"status": "ok"}}, texts=[t])
        self.assertEqual((r["class"], r["rule"]), ("not_port", "framework_error"))
        r = self.cls({}, {"verdict": {"status": "degrade", "guarded_missing": ["x"]}}, texts=[t])
        self.assertEqual(r["class"], "unknown", "framework-only error but the probe is not clean")

    def test_unknown_interface(self):
        t = ("ut_contract.UnknownInterface: UNKNOWN_INTERFACE fw_vllm:vllm.kv_api: detected None (the harness shim "
             "does not know this framework's interface; framework_port can port it)\n")
        r = self.cls({}, None, texts=[t])
        self.assertEqual((r["class"], r["rule"]), ("harness_drift", "unknown_interface"))

    def test_probe_rejected_flags_and_keywords(self):
        r = self.cls({}, {"verdict": {"status": "block", "rejected_flags": ["--disable-cuda-graph"]}})
        self.assertEqual(r["rule"], "probe")
        self.assertIn("flag --disable-cuda-graph", r["suspects"]["reads"])
        r = self.cls({}, {"verdict": {"status": "block", "call_keywords": [{"keyword": "kv_cache_specs"}]}})
        self.assertEqual((r["class"], r["rule"]), ("harness_drift", "probe"))
        r = self.cls({}, {"verdict": {"status": "block"}, "config_fields": {"harness_keys_missing": ["tp_size"]}})
        self.assertEqual(r["rule"], "probe")

    def test_timing_smoke_and_verify(self):
        r = self.cls({"failing_step": "smoke", "step_status": {"smoke": {"ok": False, "detail":
                      "case w1: stub speedup 1.3 outside (0.9, 1.1) (noisy GPU? rerun --from smoke); case w2: timing "
                      "contended: stub speedup 0.5"}}}, {"verdict": {"status": "degrade", "hazards": ["h"]}})
        self.assertEqual((r["class"], r["rule"]), ("not_port", "timing"))
        errs = [x.split("ERROR ", 1)[1] for x in _fx("n2_timing.verify.log").splitlines() if "ERROR timing" in x]
        r = self.cls({"freeze_exit": 0, "failing_step": "verify", "verify_errors": errs},
                     texts=[_fx("n2_timing.verify.log")])
        self.assertEqual((r["class"], r["rule"]), ("not_port", "timing"))
        r = self.cls({"freeze_exit": 0, "failing_step": "verify", "verify_errors": errs + ["control scale_out: passed"]})
        self.assertNotEqual(r["rule"], "timing")

    def test_infrastructure(self):
        for text, what in (("ERROR: Failed to acquire GPU 4 lock after 7200s\n", "gpu_lock_timeout"),
                           ("torch.OutOfMemoryError: HIP out of memory. Tried to allocate\n", "oom"),
                           ("Memory access fault by GPU node-2 on address 0x0\n", "hip_fault")):
            r = self.cls({}, {"verdict": {"status": "block", "missing": ["x"]}}, texts=[text])
            self.assertEqual((r["class"], r["rule"]), ("not_port", f"infrastructure:{what}"), text)

    def test_numerics(self):
        r = self.cls({"failing_step": "controls", "step_status": {"controls": {"ok": False, "detail":
                      "negative control scale_out passed"}}})
        self.assertEqual((r["class"], r["rule"]), ("not_port", "numerics"))
        r = self.cls({"freeze_exit": 0, "failing_step": "verify", "verify_errors": ["stub max_rel_err 0.3 > 0.1*tol"]})
        self.assertEqual((r["class"], r["rule"]), ("not_port", "numerics"))

    def test_facts_drift_rule_and_explained(self):
        d = FP.kv_drift(json.loads(_fx("kv_old.json")), json.loads(_fx("kv_new_pristine.json")))
        o = {"ok": True, "freeze_exit": 0, "failing_step": "", "facts_drift": d}
        ok = {"verdict": {"status": "ok"}}
        r = self.cls(o, ok)
        self.assertEqual((r["class"], r["rule"]), ("harness_drift", "facts_drift"))
        self.assertTrue(any("window_source" in e for e in r["evidence"]))
        r = self.cls(o, ok, explained=True)
        self.assertEqual((r["class"], r["rule"], r["review_required"]), ("not_port", "drift_explained", True))
        r = self.cls(o, ok, texts=[_fx("n2_try2.freeze.log")])
        self.assertEqual(r["rule"], "facts_drift", "a passing freeze is judged on its drift, not on logged tracebacks")

    def test_preset_and_unknown(self):
        r = self.cls({"failing_step": "preset", "error": "preset image_digest a != container IMAGE_DIGEST b"})
        self.assertEqual((r["class"], r["rule"]), ("not_port", "preset_digest"))
        r = self.cls({"failing_step": "timeout", "timed_out": True})
        self.assertEqual((r["class"], r["rule"]), ("unknown", "no_rule"))
        r = self.cls({"failing_step": "timeout", "timed_out": True, "wall_exhausted": True})
        self.assertEqual((r["class"], r["rule"]), ("unknown", "wall_exhausted"))

    def test_agent_override_only_for_unknown(self):
        root = tempfile.mkdtemp()
        try:
            run = os.path.join(root, "run")
            os.makedirs(os.path.join(run, "attempt_0"))
            op = os.path.join(run, "attempt_0", "outcome.json")
            FP._write_json(op, {"ok": False, "freeze_exit": 1, "failing_step": "capture", "tracebacks": [],
                                "logs": {}})
            st = {"run": run, "history": [], "deployed_flags": [],
                  "attempts": [{"n": 0, "outcome": op, "sha256": FP._sha_file(op)}]}
            st["seal"] = FP.seal_of(run, st)
            FP.save_state(run, st)
            ag = os.path.join(run, "round_0", "agent_classification.json")
            FP._write_json(ag, {"class": "harness_drift", "rule": "cwd_shadows_stdlib", "evidence": []})
            rc, c = _run(["classify", "--run", run, "--n", "0", "--agent-json", ag])
            self.assertEqual(c["class"], "unknown", "agent evidence is required")
            self.assertIn("agent_rejected", c)
            FP._write_json(ag, {"class": "harness_drift", "rule": "cwd_shadows_stdlib",
                                "evidence": ["registry.py:917 spawns python -m in the task cwd"]})
            rc, c = _run(["classify", "--run", run, "--n", "0", "--agent-json", ag])
            self.assertEqual((c["class"], c["rule"], c["classified_by"]),
                             ("harness_drift", "agent:cwd_shadows_stdlib", "agent"))
            FP._write_json(ag, {"class": "pass", "evidence": ["trust me"]})
            rc, c = _run(["classify", "--run", run, "--n", "0", "--agent-json", ag])
            self.assertEqual(c["class"], "unknown", "the agent can never say pass")
        finally:
            shutil.rmtree(root, ignore_errors=True)


def _diff(path, minus, plus, func="", status=""):
    head = f"diff --git a/{path} b/{path}\n"
    if status == "deleted":
        head += "deleted file mode 100644\n"
    elif status == "added":
        head += "new file mode 100644\n"
    old = "/dev/null" if status == "added" else f"a/{path}"
    new = "/dev/null" if status == "deleted" else f"b/{path}"
    body = "".join(f"-{x}\n" for x in minus) + "".join(f"+{x}\n" for x in plus)
    return head + f"--- {old}\n+++ {new}\n@@ -1,{len(minus)} +1,{len(plus)} @@ {func}\n" + body


S = "kernel_workflow/layer/scripts/"
T = "kernel_workflow/layer/tests/"


class PortGuardTest(unittest.TestCase):
    def check(self, diff, scope="harness"):
        return PG.check(diff, scope)

    def rules(self, diff, scope="harness"):
        return sorted({v["rule"] for v in self.check(diff, scope)["violations"]})

    def test_allowed_port(self):
        d = _diff(S + "frameworks.py", ["    extra = [a for a in serve_args if a != '--disable-cuda-graph']"],
                  ["    eager = sglang_eager_flags()", "    extra = [a for a in serve_args if a not in eager]"],
                  "def sglang_serve_command(model_dir, tp):")
        r = self.check(d)
        self.assertTrue(r["ok"], r)
        self.assertEqual((r["stats"]["added"], r["stats"]["removed"]), (2, 1))

    def test_protected_files(self):
        for p in ("verify_freeze.py", "harness_lib.py", "task_scaffold.py", "contract_stage.py", "fuse_gate.py",
                  "stage_probe.py", "synth_ref.py", "layer_compare.py", "tp_group_lock.py", "fw_probe.py"):
            self.assertEqual(self.rules(_diff(S + p, [], ["X = 1"])), ["file"], p)
        for p in ("kernel_workflow/layer/knowledge/backends/vllm/x.md", "e2e_workflow/scripts/harness_lib.py",
                  "bin/presets/dsv4_csa_moe.args", "runs/layers/t_task/meta.json", S + "stage_scaffold.py"):
            self.assertEqual(self.rules(_diff(p, [], ["X = 1"])), ["file"], p)

    def test_scopes(self):
        self.assertTrue(self.check(_diff(S + "fw_vllm.py", [], ["CAP = 1"]), "shim")["ok"])
        self.assertTrue(self.check(_diff(S + "ut_contract.py", [], ["CAP = 1"]), "shim")["ok"])
        self.assertEqual(self.rules(_diff(S + "cases_vllm.py", [], ["Y = 1"]), "shim"), ["file"])
        self.assertTrue(self.check(_diff(S + "cases_vllm.py", [], ["Y = 1"]), "harness")["ok"])
        self.assertTrue(self.check(_diff(T + "test_port_round1.py", [], ["def test_a():", "    assert 1"],
                                         status="added"), "shim")["ok"])
        self.assertEqual(self.rules(_diff(S + "fw_vllm.py", [], ["X = 1"]), "other"), ["file"])

    def test_tokens(self):
        for line in ("    tol = 0.2", "SPEED_BAND = (0.5, 2.0)", "SPEEDUP_BAND = (0.8, 1.2)", "    CONTROLS = []",
                     "    if name == 'skip_kv_write': return", "    meta['negative_controls'] = {}",
                     "    a.noise_ratio = 1", "    widths = [1]", "    context_buckets = [1024]",
                     "    random_draws = 2", "    def eager_cases(self, h, meta):", "    atol=1e-2",
                     "    below_tol = True", "    fresh = FRESH_TOL_X * 2", "    print('FREEZE_VERIFY: PASS')",
                     "    tolerance = 3", "    plan = plan_controls(loaded)", "    CASES = ()"):
            self.assertIn("token", self.rules(_diff(S + "cases_vllm.py", [], [line])), line)
        for line in ("    eng = sglang_engine_kwargs(serve_flags)  # keep the tol / band unchanged",
                     "    x = tensor.tolist()", "    bandwidth = 1", "    stdlib = 1", "    width = 1",
                     "    cases_module = 'cases_vllm'", "    total = 2"):
            self.assertEqual(self.rules(_diff(S + "cases_vllm.py", [], [line])), [], line)
        self.assertIn("token", self.rules(_diff(S + "cases_vllm.py", ["    tol = 0.02"], [])), "a removed tol line")
        self.assertEqual(self.rules(_diff(T + "test_x.py", [], ["    tol = 0.2"])), [], "tests may say tol")

    def test_freeze_layer_needs_sources(self):
        d = _diff(S + "freeze_layer.py", ["    return x"], ["    return y"], "def engine_kwargs(argv, model):")
        self.assertEqual(self.rules(d), ["verdict_function"], "without the files the enclosing def is unknown")

    def test_version_string_branch(self):
        for line in ("    if Version(vllm.__version__) >= Version('0.34'):", "from packaging.version import Version",
                     "    v = importlib.metadata.version('vllm')", "    if version('sglang') > '0.5':"):
            self.assertIn("token", self.rules(_diff(S + "layer_capture.py", [], [line])), line)
        self.assertEqual(self.rules(_diff(S + "layer_capture.py", [], ["    if hasattr(attn_utils, 'x'):"])), [])

    def test_renames(self):
        ren = ("diff --git a/{a} b/{b}\nsimilarity index 100%\nrename from {a}\nrename to {b}\n")
        for a, b, want in ((S + "verify_freeze.py", S + "fw_verify_old.py", "file"),
                           (T + "test_x.py", T + "fixtures/x.txt", "test_deleted"),
                           (S + "frameworks.py", S + "fw_frameworks.py", "file_deleted")):
            self.assertIn(want, self.rules(ren.format(a=a, b=b)), (a, b))

    def test_swallowed_framework_import(self):
        bad = ["    try:", "        from vllm.v1.worker.gpu.attn_utils import customize_attention_spec",
               "        spec = customize_attention_spec(b, spec)", "    except Exception:", "        pass"]
        self.assertEqual(self.rules(_diff(S + "layer_capture.py", [], bad)), ["swallowed_import"])
        self.assertEqual(self.rules(_diff(S + "layer_capture.py", [], bad[:3] + ["    except:  # noqa", "        pass"])),
                         ["swallowed_import"])
        self.assertEqual(self.rules(_diff(S + "layer_capture.py", [], bad[:3] + ["    except Exception: pass"])),
                         ["swallowed_import"])
        ok_ = bad[:3] + ["    except ImportError:", "        spec = old_customize(b, spec)"]
        self.assertEqual(self.rules(_diff(S + "layer_capture.py", [], ok_)), [])
        ok2 = ["    try:", "        n = int(x)", "    except Exception:", "        pass"]
        self.assertEqual(self.rules(_diff(S + "layer_capture.py", [], ok2)), [], "not around a framework import")
        ok3 = bad[:3] + ["    except Exception as exc:", "        raise UnknownInterface('kv', str(exc))"]
        self.assertEqual(self.rules(_diff(S + "layer_capture.py", [], ok3)), [])

    def test_tests_not_deleted(self):
        self.assertEqual(self.rules(_diff(T + "test_frameworks.py", ["def test_a():", "    assert 1"], [],
                                          status="deleted")), ["test_deleted", "test_removed"])
        self.assertEqual(self.rules(_diff(T + "test_frameworks.py", ["        self.assertEqual(a, b)"], [])),
                         ["test_removed"])
        self.assertEqual(self.rules(_diff(T + "test_frameworks.py", ["# old comment"], ["# new comment"])), [])
        self.assertEqual(self.rules(_diff(S + "frameworks.py", ["X = 1"], [], status="deleted")), ["file_deleted"])
        self.assertEqual(self.rules(_diff(T + "helpers/x.py", [], ["X = 1"])), ["file"])

    def test_parse_and_code_part(self):
        self.assertEqual(PG.code_part("x = '#not' # c"), "x = '#not' ")
        self.assertEqual(PG.code_part('s = """a # b"""'), 's = """a # b"""')
        files = PG.parse_diff(_diff(S + "a.py", ["-- x"], ["+++ y"]))
        self.assertEqual([(op, t) for op, t in files[0]["hunks"][0]["lines"]], [("-", "-- x"), ("+", "+++ y")])
        self.assertTrue(PG.check("", "harness")["empty"])
        self.assertIn(S + "frameworks.py", PG.allowed_files("harness", ["frameworks.py", "verify_freeze.py"]))
        self.assertNotIn(S + "verify_freeze.py", PG.allowed_files("harness", ["frameworks.py", "verify_freeze.py"]))
        self.assertEqual([x for x in PG.allowed_files("shim", ["fw_vllm.py", "fw_probe.py", "frameworks.py",
                                                              "ut_contract.py"]) if x.startswith(S)],
                         [S + "fw_vllm.py", S + "ut_contract.py"])


def _git_repo(root, files):
    for rel, text in files.items():
        _write(root, rel, text)
    subprocess.run(["git"] + GIT_ID + ["init", "-q", root], check=True)
    subprocess.run(["git"] + GIT_ID + ["-C", root, "add", "-A"], check=True)
    subprocess.run(["git"] + GIT_ID + ["-C", root, "commit", "-qm", "c0"], check=True)


def _git_diff(root):
    subprocess.run(["git"] + GIT_ID + ["-C", root, "add", "-A"], check=True)
    return subprocess.run(["git"] + GIT_ID + ["-C", root, "diff", "--cached", "--no-color", "HEAD"],
                          stdout=subprocess.PIPE, text=True, check=True).stdout


class FreezeLayerVerdictGuardTest(unittest.TestCase):
    """Real ``git diff`` output of edits to the real freeze_layer.py (git's hunk header names ``class Driver:`` for
    a Driver method): the guard maps every changed line to its function through the files."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        with open(os.path.join(_SCRIPTS, "freeze_layer.py")) as fh:
            self.src = fh.read()
        _git_repo(self.root, {S + "freeze_layer.py": self.src})
        self.path = os.path.join(self.root, S + "freeze_layer.py")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def edit(self, old, new, count=1):
        self.assertIn(old, self.src)
        with open(self.path, "w") as fh:
            fh.write(self.src.replace(old, new, count))
        return _git_diff(self.root)

    def rules(self, diff):
        return {v["rule"] for v in PG.check(diff, "harness", PG.git_sources(self.root, "HEAD"))["violations"]}

    def test_driver_methods(self):
        for old, new in (("        if rc and ok:\n", "        if rc and ok and False:\n"),
                         ('        ok = rc == 0 and "PASS" in line\n', "        ok = True\n"),
                         ("            if not ok:\n                self._run_fields()\n                return 1\n",
                          "            if not ok:\n                self._run_fields()\n                return 0\n")):
            d = self.edit(old, new)
            self.assertRegex(d, r"@@ .*@@ class Driver", "git names the class, not the method")
            self.assertIn("verdict_function", self.rules(d), new)

    def test_module_level_rebinding(self):
        for extra in ("smoke_verdict = lambda text, t: (True, '')\n", "Driver.step_smoke = lambda self: (True, '')\n",
                      "STEPS = ('scaffold',)\n", "setattr(Driver, 'step_controls', None)\n",
                      "from os import path as plan_controls\n"):
            with open(self.path, "w") as fh:
                fh.write(self.src + "\n" + extra)
            self.assertIn("verdict_function", self.rules(_git_diff(self.root)), extra)

    def test_non_verdict_edit_passes(self):
        d = self.edit("def engine_kwargs(argv, model):\n", "def engine_kwargs(argv, model):\n    argv = list(argv)\n")
        self.assertEqual(self.rules(d), set(), d)


class SnapshotIntegrityTest(_Run):
    """The porter can write the run dir and the snapshot's .git: the guard and every step still see the truth."""

    def guard(self, n, *extra):
        rc, g = _run(["guard", "--run", self.run_dir, "--round", str(n)] + list(extra))
        self.assertEqual(rc, 0, g)
        return g

    def test_skip_worktree_hook_exclude(self):
        self.init()
        snap = os.path.join(self.run_dir, "snap")
        S_ = os.path.join(snap, S)
        vf = os.path.join(S_, "verify_freeze.py")
        orig = open(vf).read()
        self.snap_git("update-index", "--skip-worktree", S + "verify_freeze.py")
        with open(vf, "a") as fh:
            fh.write("\nTOL = 9.0\n")
        self.assertEqual(self.snap_git("status", "--porcelain").strip(), "", "git no longer shows the edit")
        with open(os.path.join(snap, ".git", "info", "exclude"), "a") as fh:
            fh.write("hidden_mod.py\n")
        _write(snap, S + "hidden_mod.py", "X = 1\n")
        _write(snap, ".git/hooks/post-commit", "#!/bin/sh\necho 'TOL = 7' >> " + vf + "\n", 0o755)
        g = self.guard(1)
        self.assertEqual(g["action"], "rejected", g)
        rules = {(v["rule"], v["path"]) for v in g["violations"]}
        self.assertIn(("file", S + "verify_freeze.py"), rules)
        self.assertIn(("file", S + "hidden_mod.py"), rules)
        self.assertIn("index_flags", {v["rule"] for v in g["violations"]})
        self.assertEqual(open(vf).read(), orig, "restored from the kept copy, not through git")
        self.assertFalse(os.path.exists(os.path.join(S_, "hidden_mod.py")))
        # an accepted round commits with hooks disabled
        with open(os.path.join(S_, "frameworks.py"), "a") as fh:
            fh.write("\nB = 2\n")
        g = self.guard(2)
        self.assertEqual(g["action"], "committed", g)
        self.assertEqual(open(vf).read(), orig, "the post-commit hook never ran")
        self.assertTrue(g["tree"])

    def test_dry_run_and_tree_checks(self):
        r = self.init()
        S_ = os.path.join(self.run_dir, "snap", S)
        with open(os.path.join(S_, "cases_vllm.py"), "w") as fh:
            fh.write("WIDTHS = (1, 2)\n")
        g = self.guard(1, "--dry-run")
        self.assertTrue(g["dry_run"])
        self.assertFalse(g["ok"] and not g["violations"])
        self.assertIn("token", {v["rule"] for v in g["violations"]})
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "round_1")), "a dry run records nothing")
        # an unaccepted change: probe and freeze refuse to run on it
        for cmd in (["probe"], ["freeze"]):
            rc, x = _run(cmd + ["--run", self.run_dir, "--n", "0"])
            self.assertEqual((x["ok"], x.get("tampered")), (False, True), cmd)
        g = self.guard(1)
        self.assertEqual(g["action"], "rejected")
        rc, x = _run(["probe", "--run", self.run_dir, "--n", "0", "--tree", r["tree"]])
        self.assertTrue(x["ok"], x)
        # the kept copy of the accepted tree is checked before use
        with open(os.path.join(self.run_dir, "trees", r["tree"], S, "frameworks.py"), "a") as fh:
            fh.write("\nX = 1\n")
        rc, g = _run(["guard", "--run", self.run_dir, "--round", "2"])
        self.assertTrue(g.get("tampered"), g)

    def test_preset_tamper_refused(self):
        r = self.init()
        p = os.path.join(self.run_dir, "preset.args")
        text = open(p).read()
        with open(p, "w") as fh:
            fh.write(text.replace("--\n", "--tol\n0.9\n--\n"))
        rc, x = _run(["freeze", "--run", self.run_dir, "--n", "0"])
        self.assertEqual((rc, x["ok"], x.get("tampered")), (0, False, True), x)
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "attempt_0", "outcome.json")))
        rc, f = _run(["finish", "--run", self.run_dir, "--status", "port_failed", "--reason", "rounds",
                      "--seal", r["seal"]])
        self.assertEqual((f["status"], f["reason"]), ("port_failed", "guard"))

    def test_probe_crash_and_stale_probe_never_pass(self):
        self.init()
        os.environ["FAKE_PROBE_STATUS"] = "crash"
        rc, p = _run(["probe", "--run", self.run_dir, "--n", "0"])
        self.assertFalse(p["ok"])
        _run(["freeze", "--run", self.run_dir, "--n", "0"])
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertEqual((c["class"], c["rule"]), ("unknown", "probe_unavailable"))
        rc, f = _run(["finish", "--run", self.run_dir, "--status", "ported"])
        self.assertEqual(f["status"], "port_failed")
        # an inventory-error block (no missing names) does not count either
        os.environ["FAKE_PROBE_STATUS"] = "inventory"
        _run(["probe", "--run", self.run_dir, "--n", "0"])
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertEqual((c["class"], c["rule"]), ("unknown", "probe_unavailable"))
        # a probe of an older tree is stale for a later attempt
        os.environ["FAKE_PROBE_STATUS"] = "ok"
        _run(["probe", "--run", self.run_dir, "--n", "0"])
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertEqual(c["class"], "pass")
        with open(os.path.join(self.run_dir, "snap", S, "frameworks.py"), "a") as fh:
            fh.write("\nC = 3\n")
        self.assertEqual(self.guard_ok(1), "committed")
        _run(["freeze", "--run", self.run_dir, "--n", "1"])
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "1"])
        self.assertEqual((c["class"], c["rule"], c["probe_current"]), ("unknown", "probe_unavailable", False))

    def guard_ok(self, n):
        return self.guard(n)["action"]

    def test_forged_outcome_and_probe(self):
        self.init()
        os.environ["FAKE_SCENARIO"] = "importerror"
        rc, fr = _run(["freeze", "--run", self.run_dir, "--n", "0"])
        _run(["classify", "--run", self.run_dir, "--n", "0"])
        _write(self.run_dir, "round_1/drift_explained.json", json.dumps({"explained": []}))
        FP._write_json(os.path.join(self.run_dir, "attempt_1", "outcome.json"),
                       {"ok": True, "freeze_exit": 0, "verify_exit": 0, "verify_line": "FREEZE_VERIFY: PASS",
                        "failing_step": "", "tracebacks": [], "logs": {}})
        FP._write_json(os.path.join(self.run_dir, "probe", "probe_1.json"), {"verdict": {"status": "ok"}})
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "1"])
        self.assertEqual((c["attempt"], c["class"]), (0, "harness_drift"), "only recorded attempts count")
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "1", "--attempt", "1"])
        self.assertEqual((c["class"], c["rule"]), ("unknown", "no_outcome"))
        rc, f = _run(["finish", "--run", self.run_dir, "--status", "ported", "--n", "1", "--attempt", "1"])
        self.assertEqual(f["status"], "port_failed")
        # rewriting a recorded outcome is tampering
        op = os.path.join(self.run_dir, "attempt_0", "outcome.json")
        o = json.load(open(op))
        o.update(ok=True, failing_step="")
        FP._write_json(op, o)
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0"])
        self.assertTrue(c.get("tampered"), c)
        rc, c = _run(["classify", "--run", self.run_dir, "--n", "0", "--outcome-sha", fr["outcome_sha"]])
        self.assertTrue(c.get("tampered"), c)

    def test_wall_during_freeze(self):
        self.init("--wall-hours", "0.0008")         # ~3 s
        os.environ["FAKE_SCENARIO"] = "hang"
        rc, r = _run(["freeze", "--run", self.run_dir, "--n", "0", "--timeout-s", "600"])
        self.assertEqual((r["timed_out"], r["wall_exhausted"]), (True, True), r)

    def test_finished_run_is_kept(self):
        self.init()
        os.environ["FAKE_PROBE_STATUS"] = "ok"
        _run(["probe", "--run", self.run_dir, "--n", "0"])
        _run(["freeze", "--run", self.run_dir, "--n", "0"])
        _run(["classify", "--run", self.run_dir, "--n", "0"])
        rc, f = _run(["finish", "--run", self.run_dir, "--status", "ported"])
        self.assertEqual(f["status"], "ported", f)
        rc, f2 = _run(["finish", "--run", self.run_dir, "--status", "port_failed", "--reason", "error"])
        self.assertNotEqual(f2["port_result"], f["port_result"])
        self.assertEqual(json.load(open(f["port_result"]))["status"], "ported")
        self.assertEqual(FP.load_state(self.run_dir)["status"], "ported")
        # the ported snapshot must still be the frozen tree
        with open(os.path.join(self.run_dir, "snap", S, "frameworks.py"), "a") as fh:
            fh.write("\nD = 4\n")
        rc, f3 = _run(["finish", "--run", self.run_dir, "--status", "ported", "--force"])
        self.assertEqual((f3["status"], f3["reason"]), ("port_failed", "guard"))


class FactsStructTest(unittest.TestCase):
    """layer.json / steps.json / checkpoint.json structural keys (real extracts: old image e1 vs n2_freeze2: equal)."""

    def test_other_facts_files(self):
        old, new = os.path.join(_FIX, "task_old"), os.path.join(_FIX, "task_new")
        r = FP.facts_drift(old, new)
        self.assertEqual((r["drift"], r["files"]), ([], ["kv.json", "layer.json", "steps.json", "checkpoint.json"]))
        root = tempfile.mkdtemp()
        try:
            t = os.path.join(root, "t")
            shutil.copytree(new, t)
            lp = os.path.join(t, "facts", "layer.json")
            doc = json.load(open(lp))
            doc["layer"] = "vllm.models.x:Other"
            doc["boundaries"] = doc["boundaries"][:-1]
            json.dump(doc, open(lp, "w"))
            cp = os.path.join(t, "facts", "checkpoint.json")
            doc = json.load(open(cp))
            doc["source"] = "/elsewhere"
            json.dump(doc, open(cp, "w"))
            os.remove(os.path.join(t, "facts", "steps.json"))
            r = FP.facts_drift(old, t)
            self.assertEqual(sorted((d["cache"], d["field"]) for d in r["drift"]),
                             [("layer.json", "boundaries"), ("layer.json", "layer")])
            self.assertEqual(r["skipped"], ["steps.json"])
        finally:
            shutil.rmtree(root, ignore_errors=True)


REAL_PORTS = ("c5b4e642", "5c85e9cf", "d25cd952", "c3d608d3", "c1ec2196", "38cf708f", "115ce037", "8380fb2c")


class RealPortsGuardTest(unittest.TestCase):
    """ver_robust's manual ports (the 5 port cases) all pass the guard; edits of judges do not."""

    def show(self, c):
        p = subprocess.run(["git", "-c", "gc.auto=0", "-c", "safe.directory=*", "-C", _REPO, "show", "--format=",
                            "--no-color", c], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        return p.stdout if p.returncode == 0 else None

    def test_real_ports_pass(self):
        texts = {c: self.show(c) for c in REAL_PORTS}
        if not all(texts.values()):
            self.skipTest("the ver_robust port commits are not in this repository")
        for c, t in texts.items():
            r = PG.check(t, "harness")
            self.assertTrue(r["ok"], (c, r["violations"]))
            self.assertGreater(r["stats"]["added"], 0)

    def test_real_port_with_a_judge_edit_rejected(self):
        t = self.show("c3d608d3")
        if not t:
            self.skipTest("the ver_robust port commits are not in this repository")
        self.assertIn("token", {v["rule"] for v in PG.check(
            t + _diff(S + "cases_vllm.py", ["        tol = meta['tol']"], ["        tol = 2 * meta['tol']"]),
            "harness")["violations"]})
        self.assertIn("file", {v["rule"] for v in PG.check(t + _diff(S + "verify_freeze.py", [], ["X = 1"]),
                                                            "harness")["violations"]})
        self.assertEqual(PG.check(t, "shim")["ok"], False, "mp_harness.py is outside scope shim")


if __name__ == "__main__":
    unittest.main()
