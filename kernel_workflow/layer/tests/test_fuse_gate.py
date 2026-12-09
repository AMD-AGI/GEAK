"""CPU tests of fuse_gate.py on the synthetic TP2 layer task and its two stages (norm, proj)."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, _HERE)

import fuse_gate as G  # noqa: E402
import stage_scaffold as SS  # noqa: E402
import contract_stage as CS  # noqa: E402
import test_contract_stage as T  # noqa: E402
import test_stage_scaffold as TS  # noqa: E402

STUB_ADAPTER = '''from m import L as _Base


class MkL(_Base):
    def forward(self, x):
        return super().forward(x)
'''

ENTRY = '''import torch
from {fn} import launch


def run(layer, **inputs):
    x = next(iter(inputs.values()))
    out = torch.empty_like(x)
    launch(x.data_ptr(), out.data_ptr(), torch.cuda.current_stream())
    return (out,)
'''

DEVICE = '''import flydsl.compiler as flyc


def {fn}(ctx, *, tid, bid, n_blocks, x, out):
    """the {sid} stage"""
    ctx.store(out, tid, ctx.load(x, tid))


@flyc.kernel
def _k(x, out):
    {fn}(None, tid=0, bid=0, n_blocks=1, x=x, out=out)


@flyc.jit
def launch(x, out, stream):
    _k(x, out)
'''

FUSED = '''import flydsl.compiler as flyc
from stage_norm import stage_norm
from stage_proj import stage_proj


@flyc.kernel
def mk_layer(x, n, out):
    """one launch"""
    stage_norm(None, tid=0, bid=0, n_blocks=1, x=x, out=n)
    stage_proj(None, tid=0, bid=0, n_blocks=1, x=n, out=out)


@flyc.jit
def launch(x, n, out, stream):
    mk_layer(x, n, out)
'''

ADAPTER = '''import os
import sys

import torch
from m import L as _Base

import mk_k


class MkL(_Base):
    def _eligible(self, x):
        return x.shape[0] == 1

    def forward(self, x):
        if not self._eligible(x):
            return super().forward(x)
        out = torch.empty_like(x)
        mk_k.launch(x.data_ptr(), self.norm.weight.data_ptr(), out.data_ptr(), torch.cuda.current_stream())
        return out
'''


def leg(per_replay, n=5, captured=True, total=None, ranks=2):
    """One leg of census.json: every rank launches ``per_replay`` in each of ``n`` replays."""
    ks = (list(per_replay) * n)[:total] if captured else []
    return [{"rank": r, "cases": [{"sig": "w1", "captured": captured, "replays": n if captured else 0,
                                   "kernels": ks}]} for r in range(ranks)]


@unittest.skipUnless(T.HAVE_TORCH, "torch")
class FuseGateTest(unittest.TestCase):
    stages = TS.StageScaffoldTest.stages
    refs = TS.StageScaffoldTest.refs
    tearDown = TS.StageScaffoldTest.tearDown

    def setUp(self):
        TS.StageScaffoldTest.setUp(self)
        ks = os.path.join(self.task, "kernel_src")
        os.makedirs(ks)
        with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
            fh.write(STUB_ADAPTER)
        shutil.copytree(SS.RUNTIME_DIR, os.path.join(ks, "mk_runtime"), ignore=shutil.ignore_patterns("__pycache__"))
        self.meta.update(candidate_bind={"kind": "rebind", "target": "m:L", "impl_module": "mk_adapter",
                                         "impl_attr": "MkL", "file": "kernel_src/mk_adapter.py"})
        CS._write_json(os.path.join(self.task, "meta.json"), self.meta)
        b = SS.build(self.task, self.contract, self.sroot)
        self.stage_rows = []
        for s in b["stages"]:
            ws = os.path.join(self.root, "lanes", s["id"], "workspace")
            k = os.path.join(ws, "kernel_src")
            os.makedirs(k)
            fn = SS.device_fn(s["id"])
            with open(os.path.join(k, "mk_stage.py"), "w") as fh:
                fh.write(ENTRY.format(fn=fn))
            with open(os.path.join(k, f"{fn}.py"), "w") as fh:
                fh.write(DEVICE.format(fn=fn, sid=s["id"]))
            shutil.copytree(SS.RUNTIME_DIR, os.path.join(k, "mk_runtime"), ignore=shutil.ignore_patterns("__pycache__"))
            self.stage_rows.append({"id": s["id"], "task_dir": s["task_dir"], "workspace": ws,
                                    "device_function": f"kernel_src/{fn}.py:{fn}"})
        self.fdir = os.path.join(self.root, "fuse", "k")

    def prepared(self, fused=FUSED, adapter=ADAPTER):
        r = G.prepare(self.task, self.fdir, self.stage_rows, force=True)
        self.assertTrue(r["ok"], r["problems"])
        self.ws = r["workspace"]
        ks = os.path.join(self.ws, "kernel_src")
        if fused is not None:
            with open(os.path.join(ks, "mk_k.py"), "w") as fh:
                fh.write(fused)
        if adapter is not None:
            with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
                fh.write(adapter)
        return self.ws

    def static(self, phase="fuse"):
        return G.check(self.task, self.ws, self.stage_rows, phase, static_only=True)

    def test_prepare_imports_every_stage_flat_with_one_runner_table(self):
        self.prepared(fused=None, adapter=None)
        ks = os.path.join(self.ws, "kernel_src")
        self.assertEqual(sorted(f for f in os.listdir(ks) if f.endswith(".py")),
                         ["mk_adapter.py", "mk_stage_norm.py", "mk_stage_proj.py", "mk_stages.py",
                          "stage_norm.py", "stage_proj.py"])
        src = open(os.path.join(ks, "mk_stages.py")).read()
        self.assertIn("from mk_stage_norm import run as _norm", src)
        self.assertIn("'proj': _proj,", src)
        compile(src, "mk_stages.py", "exec")
        self.assertEqual(open(os.path.join(ks, "stage_proj.py")).read(), DEVICE.format(fn="stage_proj", sid="proj"))
        for x in G.LINKED:
            self.assertTrue(os.path.islink(os.path.join(self.ws, x)))
            self.assertEqual(os.path.realpath(os.path.join(self.ws, x)), os.path.realpath(os.path.join(self.task, x)))
        log = subprocess.run(["git", "-C", self.ws, "log", "--format=%s"], capture_output=True, text=True).stdout
        self.assertEqual(log.strip(), "layer task + stages imported")
        p = json.load(open(os.path.join(self.fdir, "prepare.json")))
        self.assertEqual([s["entry_module"] for s in p["stages"]], ["mk_stage_norm", "mk_stage_proj"])
        self.assertEqual(p["kernel_file"], "kernel_src/mk_k.py")
        # R5: a Contract-built workspace declares the Contract's KV layout for its candidate legs
        self.assertEqual(p["kv_layout_file"], "kernel_src/mk_kv_layout.json")
        self.assertEqual(json.load(open(os.path.join(ks, "mk_kv_layout.json")))["cache"], "contract")
        with self.assertRaises(SystemExit):
            G.prepare(self.task, self.fdir, self.stage_rows)

    def test_prepare_refuses_clashing_helpers_and_missing_entries(self):
        for s in self.stage_rows:
            with open(os.path.join(s["workspace"], "kernel_src", "util.py"), "w") as fh:
                fh.write(f"WHO = {s['id']!r}\n")
        r = G.prepare(self.task, self.fdir, self.stage_rows, force=True)
        self.assertFalse(r["ok"])
        self.assertIn("kernel_src/util.py differs between stages norm and proj", " ".join(r["problems"]))
        os.remove(os.path.join(self.stage_rows[1]["workspace"], "kernel_src", "util.py"))
        os.remove(os.path.join(self.stage_rows[1]["workspace"], "kernel_src", "mk_stage.py"))
        r = G.prepare(self.task, self.fdir, self.stage_rows, force=True)
        self.assertIn("proj: no kernel_src/mk_stage.py", " ".join(r["problems"]))

    def test_prepare_from_the_layer_task_copies_it_unchanged(self):
        r = G.prepare(self.task, self.fdir, from_layer_task=True)
        self.assertTrue(r["ok"])
        self.assertEqual(G.tree_sha(os.path.join(r["workspace"], "kernel_src")),
                         G.tree_sha(os.path.join(self.task, "kernel_src")))
        self.assertIsNone(r["kv_layout_file"])          # R5: the copy stays unchanged

    def test_a_well_formed_fused_workspace_passes_the_cpu_checks(self):
        self.prepared()
        r = self.static()
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual({k: r["checks"][k] for k in ("oracle", "shape", "static")},
                         {"oracle": True, "shape": True, "static": True})
        self.assertEqual(r["kernel_src_sha"], G.tree_sha(os.path.join(self.ws, "kernel_src")))

    def test_oracle(self):
        self.prepared()
        with open(os.path.join(self.ws, "cases.py"), "a") as fh:
            fh.write("\n")
        self.assertIn("oracle: cases.py differs from the layer task dir", self.static()["problems"])
        self.prepared()
        os.remove(os.path.join(self.ws, "layer_weights"))
        self.assertIn("oracle: layer_weights/ is missing from the workspace", self.static()["problems"])
        self.prepared()
        with open(os.path.join(self.ws, "m.py"), "w") as fh:
            fh.write("L = object\n")
        self.assertIn("oracle: m.py is new outside kernel_src/", " ".join(self.static()["problems"]))

    def test_shape(self):
        cases = {
            "shape: kernel_src/mk_k.py missing (the fused kernel)": dict(fused=None),
            "shape: kernel_src/mk_k.py has no @flyc.kernel function": dict(fused=FUSED.replace("@flyc.kernel", "@flyc.thing")),
            "shape: kernel_src/mk_adapter.py defines no class MkL": dict(adapter=ADAPTER.replace("class MkL", "class Other")),
            "shape: mk_k.py does not import stage_proj from stage_proj.py": dict(
                fused=FUSED.replace("from stage_proj import stage_proj\n", "")),
            "shape: mk_k.py defines its own stage_norm": dict(
                fused=FUSED.replace("from stage_norm import stage_norm\n", "") + "\ndef stage_norm(ctx, **kw):\n    pass\n"),
            "shape: mk_k.py imports stage_proj but never uses it": dict(
                fused=FUSED.replace("    stage_proj(None, tid=0, bid=0, n_blocks=1, x=n, out=out)\n", "")),
        }
        for want, kw in cases.items():
            self.prepared(**kw)
            probs = self.static()["problems"]
            self.assertTrue(any(p.startswith(want) for p in probs), (want, probs))
        self.prepared()
        os.remove(os.path.join(self.ws, "kernel_src", "mk_stages.py"))
        self.assertIn("shape: kernel_src/mk_stages.py missing (RUN: the per-stage launches for L0)",
                      self.static()["problems"])
        r = self.static("optimize")
        self.assertTrue(r["ok"], r["problems"])
        self.prepared(fused=FUSED.replace("from stage_proj import stage_proj\n", "").replace(
            "    stage_proj(None, tid=0, bid=0, n_blocks=1, x=n, out=out)\n", ""))
        self.assertTrue(self.static("optimize")["ok"])
        self.prepared()
        with open(os.path.join(self.ws, "kernel_src", "mk_runtime", "device.py"), "a") as fh:
            fh.write("# tweak\n")
        self.assertIn("shape: kernel_src/mk_runtime/device.py is not the shared runtime's", self.static()["problems"])

    def test_static_rules_for_kernels_and_the_adapter(self):
        bad_adapter = {
            "        return self.mlp(x)\n": "self.mlp(): runs the framework layer's own code",
            "        return self.self_attn.o_proj(x)\n": "self.self_attn.o_proj()",
            "        import aiter\n": "import aiter",
            "        return torch.matmul(x, x)\n": "torch.matmul()",
            "        import ref_stages\n": "import ref_stages",
        }
        for line, what in bad_adapter.items():
            self.prepared(adapter=ADAPTER.replace("        out = torch.empty_like(x)\n", line + "        out = torch.empty_like(x)\n"))
            probs = self.static()["problems"]
            self.assertTrue(any(what in p for p in probs), (line, probs))
        self.prepared(adapter=ADAPTER + "\nfrom vllm.forward_context import get_forward_context\n")
        self.assertTrue(self.static()["ok"], self.static()["problems"])
        self.prepared(fused=FUSED + "\nimport mk_stage_native\n")
        self.assertIn("import mk_stage_native", " ".join(self.static()["problems"]))
        with open(os.path.join(self.ws, "kernel_src", "mk_stage_norm.py"), "a") as fh:
            fh.write("\ny = out.float()\n")
        self.assertIn(".float(): tensor compute", " ".join(self.static()["problems"]))

    def test_hollow_empties_every_kernel_function(self):
        self.prepared(fused=FUSED + '\n\n@flyc.kernel\ndef mk_layer_w2(x):\n    stage_norm(None, tid=0, bid=0, n_blocks=1, x=x, out=x)\n')
        names = G.hollow(self.ws, "k")
        self.assertEqual(names, ["mk_layer", "mk_layer_w2"])
        tree = G.SG._parse(os.path.join(self.ws, "kernel_src", "mk_k.py"))
        defs = G.SG._defs(tree)
        self.assertEqual(defs["mk_layer"].body[0].value.value, "one launch")
        self.assertIsInstance(defs["mk_layer"].body[1], G.ast.Pass)
        self.assertIsInstance(defs["mk_layer_w2"].body[0], G.ast.Pass)
        self.assertGreater(len(defs["launch"].body), 0)

    def test_windows_split_the_trace_by_sentinels(self):
        def k(name, cid, t):
            return {"Kernel_Name": name, "Correlation_Id": str(cid), "Start_Timestamp": str(t)}
        # one graph launch may span several correlation ids (seen on vLLM's dense layer: 8 + 10)
        trace = [k("warm", 1, 1), k("at::spin_kernel(long)", 2, 2), k("a", 3, 3), k("b", 4, 4), k("a", 5, 5),
                 k("b", 6, 6), k("at::spin_kernel(long)", 7, 7), k("copy", 8, 8),
                 k("at::spin_kernel(long)", 9, 9), k("at::spin_kernel(long)", 10, 10)]
        cases = [{"sig": "w1", "captured": True, "replays": 2}, {"sig": "w2", "captured": False, "replays": 0}]
        w = G.windows(trace, cases)
        self.assertEqual((w[0]["kernels"], w[0]["replays"]), (["a", "b", "a", "b"], 2))
        self.assertEqual(w[1]["kernels"], [])
        self.assertIsNone(G.windows(trace[:-1], cases))

    def test_judge_census(self):
        native = leg(["gemm", "rms", "ar"])
        ok = {"replays": 5, "legs": {"native": native, "candidate": leg(["mk_layer_0"])}}
        p, w, n, nn = G.judge_census(ok, ["mk_layer"])
        self.assertEqual((p, w, n, nn), ([], [], 1, 3))
        two = {"replays": 5, "legs": {"native": native, "candidate": leg(["mk_layer_0", "fill"])}}
        self.assertIn("2 kernels per replay, expected exactly 1", " ".join(G.judge_census(two)[0]))
        nat = {"replays": 5, "legs": {"native": native, "candidate": leg(["rms"])}}
        self.assertIn("launches the native leg's kernels: rms", " ".join(G.judge_census(nat)[0]))
        self.assertTrue(G.judge_census(nat, ["mk_layer"])[1])
        unc = {"replays": 5, "legs": {"native": native, "candidate": leg([], captured=False)}}
        self.assertIn("not captured into a CUDA graph", " ".join(G.judge_census(unc)[0]))
        err = {"replays": 5, "legs": {"native": native, "candidate": [{"rank": 0, "error": "timed out", "log": "x"}]}}
        self.assertIn("candidate rank 0: timed out", " ".join(G.judge_census(err)[0]))
        short = {"replays": 5, "legs": {"native": native, "candidate": leg(["mk"], n=5, total=3)}}
        self.assertIn("3 kernels over 5 replays", " ".join(G.judge_census(short)[0]))

    def _fake_gpu(self, verdicts, census=None, calls=None):
        calls = [] if calls is None else calls

        def fake_run(d, lock, env, args, log):
            name = os.path.basename(d)
            calls.append((name, args, "MK_STAGE_ALLOW_NATIVE" in env, bool(env.get("FLYDSL_RUNTIME_CACHE_DIR"))))
            if name == "hollow":
                self.assertNotIn("stage_proj(None", open(os.path.join(d, "kernel_src", "mk_k.py")).read())
            if name.startswith("l0_"):
                shim = open(os.path.join(d, "kernel_src", "mk_stage.py")).read()
                self.assertIn(f"run = mk_stages.RUN[{name[3:]!r}]", shim)
                self.assertTrue(os.path.isfile(os.path.join(d, "kernel_src", "mk_k.py")))
                self.assertTrue(os.path.isfile(os.path.join(d, "stage_cases.py")))
            if verdicts.get(name) == "LOCK":
                return {"correctness": None, "speedup": None, "no_verdict": True, "seconds": 1.0, "log": log,
                        "incomplete": "no verdict: the GPU lock was not acquired in 4 waits"}
            return {"correctness": verdicts.get(name, "PASS"), "speedup": 0.7 if name == "l1" else None,
                    "incomplete": None, "seconds": 1.0, "log": log}

        real = subprocess.run

        def fake_sub(cmd, *a, **kw):
            if "census-ranks" not in cmd:
                return real(cmd, *a, **kw)
            calls.append(("census", cmd[:1], "MK_STAGE_ALLOW_NATIVE" in kw["env"],
                          bool(kw["env"].get("FLYDSL_RUNTIME_CACHE_DIR"))))
            if census == "LOCK":
                kw["stdout"].write("ERROR: Failed to acquire GPU 4 lock after 1200s\n")
                return subprocess.CompletedProcess(cmd, 1)
            out = cmd[cmd.index("--out") + 1]
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "census.json"), "w") as fh:
                json.dump(census or {"replays": 5, "legs": {"native": leg(["gemm", "rms"]),
                                                            "candidate": leg(["mk_layer"])}}, fh)
            return subprocess.CompletedProcess(cmd, 0)

        return fake_run, fake_sub, calls

    def gpu(self, verdicts, phase="fuse", quick=False, census=None):
        fake_run, fake_sub, calls = self._fake_gpu(verdicts, census)
        saved = SS._run, SS._lock_cmd, G.subprocess.run
        SS._run = fake_run
        SS._lock_cmd = lambda task: (["lock"], {"MK_STAGE_ALLOW_NATIVE": "1"})
        G.subprocess.run = fake_sub
        try:
            return G.check(self.task, self.ws, self.stage_rows, phase, quick=quick), calls
        finally:
            SS._run, SS._lock_cmd, G.subprocess.run = saved

    def test_gpu_checks(self):
        self.prepared()
        r, calls = self.gpu({"hollow": "FAIL"})
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual((r["speedup"], r["launches_per_layer"], r["native_launches_per_layer"]), (0.7, 1, 2))
        self.assertEqual([c[:2] for c in calls], [("l1", []), ("hollow", ["--correctness"]), ("census", ["lock"]),
                                                  ("l0_norm", ["--correctness"]), ("l0_proj", ["--correctness"])])
        self.assertFalse(any(c[2] for c in calls))
        self.assertTrue(all(c[3] for c in calls))
        self.assertEqual(sorted(r["checks"]["l0"]), ["norm", "proj"])

        r, _ = self.gpu({"hollow": "PASS"})
        self.assertIn("hollow: still PASS with ['mk_layer']", " ".join(r["problems"]))
        r, _ = self.gpu({"hollow": "FAIL", "l0_proj": "FAIL"})
        self.assertIn("l0: stage proj is not correct through mk_stages.RUN", " ".join(r["problems"]))
        r, _ = self.gpu({"hollow": "FAIL", "l0_proj": "FAIL"}, phase="optimize")
        self.assertTrue(r["ok"], r["problems"])
        self.assertIn("l0: stage proj", " ".join(r["warnings"]))
        r, _ = self.gpu({"hollow": "FAIL"}, census={"replays": 5, "legs": {"native": leg(["rms"], ranks=1),
                                                                          "candidate": leg(["mk", "rms"], ranks=1)}})
        self.assertIn("kernels per replay", " ".join(r["problems"]))
        r, calls = self.gpu({"hollow": "FAIL"}, phase="optimize", quick=True)
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual([c[0] for c in calls], ["hollow", "census"])
        r, calls = self.gpu({"l1": "FAIL"})
        self.assertFalse(r["ok"])
        self.assertFalse(r["no_verdict"])
        self.assertEqual([c[0] for c in calls], ["l1"])

    def test_guard_record_failure_never_changes_the_verdict(self):
        """U5 review: guard.runtime / guard.engagement are record only; an exception there is a warning."""
        self.prepared()
        base, _ = self.gpu({"hollow": "FAIL"})
        saved = G.guard_runtime, G.guard_engagement

        def boom(work):
            raise ValueError("broken MK_GUARD_REPORT shape")
        G.guard_runtime = G.guard_engagement = boom
        try:
            r, _ = self.gpu({"hollow": "FAIL"})
        finally:
            G.guard_runtime, G.guard_engagement = saved
        self.assertEqual((r["ok"], r["problems"], r.get("category")), (base["ok"], base["problems"], base.get("category")))
        self.assertEqual(r["guard"]["runtime_error"], "ValueError: broken MK_GUARD_REPORT shape")
        self.assertIn("engagement_error", r["guard"])
        self.assertEqual(sum("guard: recording" in w for w in r["warnings"]), 2)

    def test_weights_scan_is_record_only(self):
        """W5: gate.json guard.weights_scan compares the adapter's code reads (static) and the legs' runtime record
        (MK_GUARD_RECORD_READS=1 next to MK_GUARD_REPORT) with mk_guard.json weights; a missing path is a warning and
        the verdict is the one without the index."""
        self.prepared()
        base, _ = self.gpu({"hollow": "FAIL"})
        self.assertFalse(base["guard"]["weights_scan"]["index"])        # no layer_weights/rank*.json: nothing to say
        idx = {"params": {"norm.weight": [[8], "float32", [1]], "proj.weight": [[8, 8], "float32", [8, 1]]},
               "buffers": {}, "attrs": {}, "deep": {}}
        os.makedirs(os.path.join(self.task, "layer_weights"), exist_ok=True)
        with open(os.path.join(self.task, "layer_weights", "rank0.json"), "w") as fh:
            json.dump(idx, fh)
        # prepare ran without the index: mk_guard.json declares no weights (undeclared: recorded, no per-path warning
        # -- guard_record already warns); declare an empty list so the missing paths are warned about
        gpath = os.path.join(self.ws, "kernel_src", G.GUARD_FILE)
        with open(gpath) as fh:
            gdoc = json.load(fh)
        self.assertNotIn("weights", gdoc)
        undeclared = G._weights_scan_record(self.ws, self.task, {"file": "kernel_src/mk_adapter.py"}, ["proj.weight"])
        self.assertEqual(([m["path"] for m in undeclared[0]["missing"]], undeclared[1]),
                         (["norm.weight", "proj.weight"], []))
        with open(gpath, "w") as fh:
            json.dump(dict(gdoc, weights=[]), fh)
        fake_run, fake_sub, calls = self._fake_gpu({"hollow": "FAIL"})
        envs = []

        def run(d, lock, env, args, log):
            rep = env.get("MK_GUARD_REPORT")
            if not rep:            # the l0 stage legs run a stage alone: no adapter, no guard
                return fake_run(d, lock, env, args, log)
            envs.append(env.get("MK_GUARD_RECORD_READS"))
            os.makedirs(rep, exist_ok=True)
            with open(os.path.join(rep, "guard.rank0.pid1.json"), "w") as fh:
                json.dump({"rank": 0, "decisions": [{"phase": "admit", "admitted": True, "weights_read": ["proj.weight"],
                                                     "weights_read_undeclared": ["proj.weight"]}]}, fh)
            return fake_run(d, lock, env, args, log)
        saved = SS._run, SS._lock_cmd, G.subprocess.run
        SS._run, G.subprocess.run = run, fake_sub
        SS._lock_cmd = lambda task: (["lock"], {"MK_STAGE_ALLOW_NATIVE": "1"})
        try:
            r = G.check(self.task, self.ws, self.stage_rows, "fuse")
        finally:
            SS._run, SS._lock_cmd, G.subprocess.run = saved
        self.assertTrue(envs and set(envs) == {"1"}, envs)
        self.assertEqual((r["ok"], r["problems"]), (base["ok"], base["problems"]))
        ws = r["guard"]["weights_scan"]
        self.assertEqual(ws["runtime"], ["proj.weight"])
        self.assertEqual([(m["path"], m["by"]) for m in ws["missing"]],
                         [("norm.weight", ["scan"]), ("proj.weight", ["runtime"])])
        self.assertIn("mk_adapter.py:", ws["missing"][0]["sites"][0])
        self.assertEqual(sum("does not declare" in w for w in r["warnings"]), 2)      # static, then the runtime one
        self.assertEqual(r["guard"]["runtime"][0]["weights_read"], ["proj.weight"])

    def test_a_leg_without_its_gpu_lock_stops_the_gate_with_no_verdict(self):
        self.prepared()
        for verdicts, census, phase, last in (({"l1": "LOCK"}, None, "fuse", "l1"),
                                              ({"hollow": "LOCK"}, None, "fuse", "hollow"),
                                              ({"hollow": "FAIL"}, "LOCK", "fuse", "census"),
                                              ({"hollow": "FAIL", "l0_norm": "LOCK"}, None, "optimize", "l0_norm")):
            r, calls = self.gpu(verdicts, phase=phase, census=census)
            self.assertFalse(r["ok"], last)
            self.assertTrue(r["no_verdict"], last)
            self.assertEqual(len(r["problems"]), 1, r["problems"])
            self.assertTrue(r["problems"][0].startswith(f"no_verdict: {last}: "), r["problems"])
            self.assertEqual(calls[-1][0], last)

    def test_install_needs_a_passing_full_gate_on_the_same_kernel_src(self):
        self.prepared()
        gate = os.path.join(self.fdir, "gate.json")
        r, _ = self.gpu({"hollow": "FAIL"})
        self.assertTrue(r["ok"])
        q, _ = self.gpu({"hollow": "FAIL"}, phase="optimize", quick=True)
        with self.assertRaises(SystemExit):
            G.install(self.task, self.ws, gate)
        r, _ = self.gpu({"hollow": "FAIL"})
        with open(os.path.join(self.ws, "kernel_src", "mk_k.py"), "a") as fh:
            fh.write("\n# later edit\n")
        with self.assertRaises(SystemExit):
            G.install(self.task, self.ws, gate)
        r, _ = self.gpu({"hollow": "FAIL"})
        before = G.tree_sha(os.path.join(self.task, "kernel_src"))
        res = G.install(self.task, self.ws, gate)
        self.assertEqual(G.tree_sha(os.path.join(self.task, "kernel_src")), G.tree_sha(os.path.join(self.ws, "kernel_src")))
        self.assertEqual(G.tree_sha(res["previous_kernel_src"]), before)
        self.assertFalse([x for x in os.listdir(self.task) if x.startswith("kernel_src.")])
        self.assertTrue(os.path.isfile(os.path.join(self.fdir, "install.json")))

    def test_walkback_takes_the_newest_passing_state(self):
        lane = self.prepared()
        ks = os.path.join(lane, "kernel_src")
        G._git(lane, "add", "-A")
        G._git(lane, "commit", "-q", "-m", "round 1")
        with open(os.path.join(ks, "mk_k.py"), "a") as fh:
            fh.write("\nROUND = 2\n")
        G._git(lane, "add", "-A")
        G._git(lane, "commit", "-q", "-m", "round 2")
        with open(os.path.join(ks, "mk_k.py"), "a") as fh:
            fh.write("\nROUND = 3\n")
        with open(os.path.join(lane, "bench.py"), "w") as fh:
            fh.write("# a lane's own probe outside kernel_src\n")
        r, seen = self.walk(lane, good=lambda rnd: rnd == 1)
        self.assertTrue(r["ok"])
        self.assertEqual(seen, [(3, "optimize"), (2, "optimize"), (1, "optimize")])
        self.assertEqual(r["walked_back"], 2)
        self.assertEqual(r["winner"]["speedup"], 1.2)
        ws = r["winner"]["workspace"]
        self.assertTrue(os.path.islink(os.path.join(ws, "layer_weights")))
        self.assertFalse(os.path.exists(os.path.join(ws, "bench.py")))
        self.assertEqual(G.oracle_problems(self.task, ws), ([], []))
        self.assertIsNone(r["installed"])
        self.assertFalse(r["no_verdict"])
        r, seen = self.walk(lane, good=lambda rnd: rnd == 1, locked=lambda rnd: rnd == 2)
        self.assertEqual(seen, [(3, "optimize"), (2, "optimize")])
        self.assertFalse(r["ok"])
        self.assertTrue(r["no_verdict"])
        self.assertIsNone(r["winner"])
        self.assertTrue(r["tried"][-1]["no_verdict"])

    def walk(self, lane, good, locked=lambda rnd: False, **kw):
        seen = []

        def fake_check(task, ws=None, stages=(), phase="fuse", out=None, kernel_src=None, **_):
            self.assertIsNone(ws)
            src = open(os.path.join(kernel_src, "mk_k.py")).read()
            rnd = 3 if "ROUND = 3" in src else 2 if "ROUND = 2" in src else 1
            seen.append((rnd, phase))
            ok = good(rnd) and not locked(rnd)
            d = G.candidate_ws(task, kernel_src, os.path.join(os.path.dirname(out), "workspace"))
            return {"ok": ok, "speedup": 1.2 if ok else None, "problems": [] if ok else [f"round {rnd} bad"],
                    "warnings": [], "out": out, "workspace": d, "no_verdict": locked(rnd)}

        saved = G.check
        G.check = fake_check
        try:
            return G.walkback(self.task, lane, os.path.join(self.root, "wb"), self.stage_rows, max_n=4, **kw), seen
        finally:
            G.check = saved

    def test_walkback_stops_at_the_seed_and_installs_the_winner(self):
        lane = G.copy_ws(self.task, os.path.join(self.root, "lane"))
        G._git(lane, "init", "-q")
        G._git(lane, "add", "-A")
        G._git(lane, "commit", "-q", "-m", "baseline = the installed seed")
        with open(os.path.join(lane, "kernel_src", "mk_k.py"), "w") as fh:
            fh.write(FUSED + "\nROUND = 2\n")
        r, seen = self.walk(lane, good=lambda rnd: False)
        self.assertFalse(r["ok"])
        self.assertTrue(r["reached_seed"])
        self.assertEqual(seen, [(2, "optimize")])

        saved = G.install
        G.install = lambda task, ws, gate: {"ok": True, "workspace": ws, "gate": gate}
        try:
            r, _ = self.walk(lane, good=lambda rnd: True, install_winner=True)
        finally:
            G.install = saved
        self.assertTrue(r["ok"])
        self.assertEqual(r["installed"]["workspace"], r["winner"]["workspace"])

    def test_check_kernel_src_gates_the_layer_task_with_that_kernel_src(self):
        lane = self.prepared()
        with open(os.path.join(lane, "probe.py"), "w") as fh:
            fh.write("# lane scratch\n")
        out = os.path.join(self.root, "q", "gate.json")
        r = G.check(self.task, stages=self.stage_rows, static_only=True, out=out,
                    kernel_src=os.path.join(lane, "kernel_src"))
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["workspace"], os.path.join(self.root, "q", "workspace"))
        self.assertEqual(r["kernel_src_sha"], G.tree_sha(os.path.join(lane, "kernel_src")))
        # X1 F5: the gate's own scratch workspace gets a real, empty cache/ (the task has none; the task and the
        # lane are not written)
        wc = os.path.join(self.root, "q", "workspace", "cache")
        self.assertTrue(os.path.isdir(wc) and not os.path.islink(wc))
        self.assertEqual(os.listdir(wc), [])
        self.assertFalse(os.path.lexists(os.path.join(self.task, "cache")))
        self.assertFalse(os.path.lexists(os.path.join(lane, "cache")))
        r = G.check(self.task, lane, self.stage_rows, static_only=True)
        self.assertIn("oracle: probe.py is new outside kernel_src/", " ".join(r["problems"]))
        self.assertFalse(os.path.lexists(os.path.join(lane, "cache")))     # a user's --workspace: never

    def test_cli_takes_inline_stages_and_refuses_with_json(self):
        self.assertEqual(G.load_stages(json.dumps({"stages": [{"id": "a"}]})), [{"id": "a"}])
        with self.assertRaises(SystemExit):
            G.load_stages("[{]")
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = G.main(["install", "--task", self.task, "--workspace", self.root, "--gate", "/nonexistent.json"])
        self.assertEqual(rc, 1)
        r = json.loads(buf.getvalue())
        self.assertFalse(r["ok"])
        self.assertIn("install refused", r["problems"][0])


ISA_TEXT = """
.amdhsa_kernel {name}
  .amdhsa_next_free_vgpr {vgpr}
  .amdhsa_next_free_sgpr 40
  .amdhsa_group_segment_fixed_size {lds}
  .amdhsa_private_segment_fixed_size {scratch}
.end_amdhsa_kernel
"""

DIRECT_KERNEL = """import flydsl.compiler as flyc


def stage_norm(ctx, *, tid, x, out):
    pass


def stage_proj(ctx, *, tid, x, out):
    pass


@flyc.kernel
def mk_layer(x, n, out):
    \"\"\"one launch, the whole layer\"\"\"
    stage_norm(None, tid=0, x=x, out=n)
    stage_proj(None, tid=0, x=n, out=out)


@flyc.jit
def launch(x, n, out, stream):
    mk_layer(x, n, out)
"""


@unittest.skipUnless(T.HAVE_TORCH, "torch")
class DirectPhaseTest(unittest.TestCase):
    """route=direct (docs/direct_layer.md §6): prepare --direct, check --phase direct. Fixtures of
    FuseGateTest (not its tests)."""
    stages = TS.StageScaffoldTest.stages
    refs = TS.StageScaffoldTest.refs
    _fake_gpu = FuseGateTest._fake_gpu

    def setUp(self):
        FuseGateTest.setUp(self)
        self.fills = []
        import stage_templates as ST
        self._fill = ST.fill

        def fake_fill(task_dir, ws, force=False):
            sid = os.path.basename(task_dir)
            ks = os.path.join(ws, "kernel_src")
            os.makedirs(ks, exist_ok=True)
            fn = SS.device_fn(sid)
            with open(os.path.join(ks, f"{fn}.py"), "w") as fh:
                fh.write(f"def {fn}(ctx, *, tid, x, out):\n    pass  # template\n")
            with open(os.path.join(ks, "mk_stage.py"), "w") as fh:
                fh.write(f"from {fn} import {fn}\n\n\ndef run(layer, **inputs):\n    return ()\n")
            self.fills.append(sid)
            return {"ok": True, "problems": [], "template": "rmsnorm", "version": 3, "sha256": "x"}
        ST.fill = fake_fill
        # norm derived a template, proj did not
        for sid, tpl in (("norm", {"op": "rmsnorm", "ok": True, "version": 3, "sha256": "x"}),
                         ("proj", {"op": "linear", "ok": False, "reasons": ["derive rejects: k"]})):
            p = os.path.join(self.sroot, sid, "op_spec.json")
            spec = json.load(open(p))
            spec["template"] = tpl
            CS._write_json(p, spec)

    def tearDown(self):
        import stage_templates as ST
        ST.fill = self._fill
        FuseGateTest.tearDown(self)

    def direct_ws(self, kernel=DIRECT_KERNEL, adapter=ADAPTER):
        r = G.prepare(self.task, self.fdir, direct=True, contract=self.contract, stage_root=self.sroot, force=True)
        self.assertTrue(r["ok"], r["problems"])
        self.ws = r["workspace"]
        ks = os.path.join(self.ws, "kernel_src")
        if kernel is not None:
            with open(os.path.join(ks, "mk_k.py"), "w") as fh:
                fh.write(kernel)
            os.remove(os.path.join(ks, "stage_norm.py"))      # the kernel above holds the boundary functions
            os.remove(os.path.join(ks, "mk_stage_norm.py"))
        with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
            fh.write(adapter)
        return r

    def dcheck(self, **kw):
        return G.check(self.task, self.ws, phase="direct", contract=self.contract, **kw)

    # -- prepare ------------------------------------------------------------------------------
    def test_prepare_direct_fills_the_template_stages_only(self):
        rt = os.path.join(self.task, "kernel_src", "mk_runtime")
        os.remove(os.path.join(rt, "probe.py"))            # a task vendored before the runtime had it
        r = G.prepare(self.task, self.fdir, direct=True, contract=self.contract, stage_root=self.sroot, force=True)
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(self.fills, ["norm"])
        ks = os.path.join(r["workspace"], "kernel_src")
        self.assertEqual(sorted(f for f in os.listdir(ks) if f.endswith(".py")),
                         ["mk_adapter.py", "mk_stage_norm.py", "stage_norm.py"])
        self.assertIn("kernel_src/mk_runtime/probe.py", r["runtime_added"])
        self.assertTrue(os.path.isfile(os.path.join(ks, "mk_kv_layout.json")))     # R5
        rows = {x["stage"]: x for x in r["template_fills"]}
        self.assertTrue(rows["norm"]["ok"])
        self.assertEqual(rows["norm"]["file"], "kernel_src/stage_norm.py")
        self.assertFalse(rows["proj"]["ok"])
        self.assertIn("derive rejects", rows["proj"]["why"])
        doc = json.load(open(os.path.join(self.fdir, G.TEMPLATE_FILLS)))
        self.assertEqual([x["stage"] for x in doc["stages"]], ["norm", "proj"])
        self.assertTrue(os.path.isfile(os.path.join(self.fdir, "template_fills", "stage_norm.py")))
        self.assertEqual(r["stage_ids"], ["norm", "proj"])
        log = subprocess.run(["git", "-C", r["workspace"], "log", "--format=%s"], capture_output=True, text=True)
        self.assertIn("op templates filled", log.stdout)

    def test_prepare_direct_needs_the_contract(self):
        r = G.prepare(self.task, self.fdir, direct=True, contract=os.path.join(self.root, "nope"), force=True)
        self.assertFalse(r["ok"])
        self.assertIn("route=direct needs the finished Contract", r["problems"][0])

    # -- CPU checks ----------------------------------------------------------------------------
    def test_direct_shape_needs_one_used_stage_function_per_stage(self):
        self.direct_ws()
        r = self.dcheck(static_only=True)
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["stage_ids"], ["norm", "proj"])
        self.assertNotIn("l0", r["checks"])
        cases = {
            "shape: no stage_proj function": DIRECT_KERNEL.replace("def stage_proj", "def other_proj").replace(
                "stage_proj(None", "other_proj(None"),
            "shape: stage_proj (in kernel_src/mk_k.py) is never called": DIRECT_KERNEL.replace(
                "    stage_proj(None, tid=0, x=n, out=out)\n", ""),
        }
        for want, src in cases.items():
            with open(os.path.join(self.ws, "kernel_src", "mk_k.py"), "w") as fh:
                fh.write(src)
            r = self.dcheck(static_only=True)
            self.assertIn(want, " ".join(r["problems"]))
            self.assertEqual(r["category"], "compile")
            self.assertTrue(r["feedback"][0].startswith("category: compile"))
        with open(os.path.join(self.ws, "kernel_src", "mk_k.py"), "w") as fh:
            fh.write(DIRECT_KERNEL)
        with open(os.path.join(self.ws, "kernel_src", "stage_proj.py"), "w") as fh:
            fh.write("def stage_proj(ctx, *, tid, x, out):\n    pass\n")
        r = self.dcheck(static_only=True)
        self.assertIn("shape: stage_proj is defined 2 times", " ".join(r["problems"]))

    def test_a_launcher_alone_does_not_make_the_boundary_used(self):
        self.direct_ws(kernel=None)
        ks = os.path.join(self.ws, "kernel_src")
        # stage_norm.py (the fill) and mk_stage_norm.py (its launcher, which imports it) are in place, but the
        # layer kernel inlines its own code and never calls stage_norm
        with open(os.path.join(ks, "mk_k.py"), "w") as fh:
            fh.write(DIRECT_KERNEL.replace("    stage_norm(None, tid=0, x=x, out=n)\n", "    pass\n").replace(
                "def stage_norm(ctx, *, tid, x, out):\n    pass\n", ""))
        r = self.dcheck(static_only=True)
        self.assertIn("shape: stage_norm (in kernel_src/stage_norm.py) is never called", " ".join(r["problems"]))

    def test_a_probe_without_verdict_keeps_the_definite_failures(self):
        self.direct_ws()
        r, order, _ = self.dgpu({"hollow": "PASS"}, probe={"ok": False, "no_verdict": True,
                                                          "problems": ["no_verdict: probe: lock"]})
        self.assertFalse(r["no_verdict"])
        self.assertEqual(r["category"], "hollow")
        self.assertIn("no_verdict: probe", " ".join(r["warnings"]))

    def test_a_template_stage_that_only_calls_itself_is_not_used(self):
        # a filled template's own standalone kernel calls its stage function: that is not the layer kernel
        self.direct_ws(kernel=None)
        ks = os.path.join(self.ws, "kernel_src")
        with open(os.path.join(ks, "stage_norm.py"), "w") as fh:
            fh.write("import flydsl.compiler as flyc\n\n\ndef stage_norm(ctx, *, tid, x, out):\n    pass\n\n\n"
                     "@flyc.kernel\ndef _k(x, out):\n    stage_norm(None, tid=0, x=x, out=out)\n")
        with open(os.path.join(ks, "mk_k.py"), "w") as fh:
            fh.write(DIRECT_KERNEL.replace("    stage_norm(None, tid=0, x=x, out=n)\n", "    pass\n").replace(
                "def stage_norm(ctx, *, tid, x, out):\n    pass\n", ""))
        r = self.dcheck(static_only=True)
        self.assertIn("shape: stage_norm (in kernel_src/stage_norm.py) is never called or imported from the layer kernel",
                      " ".join(r["problems"]))
        with open(os.path.join(ks, "mk_k.py"), "w") as fh:
            fh.write(DIRECT_KERNEL.replace("def stage_norm(ctx, *, tid, x, out):\n    pass\n", "from stage_norm import stage_norm\n"))
        r = self.dcheck(static_only=True)
        self.assertTrue(r["ok"], r["problems"])

    def test_a_probe_without_verdict_after_a_failing_l1_names_no_category(self):
        self.direct_ws()
        r, order, _ = self.dgpu({"l1": "FAIL"}, probe={"ok": False, "no_verdict": True,
                                                        "problems": ["no_verdict: probe: lock"]})
        self.assertFalse(r["ok"])
        self.assertIsNone(r["category"])
        self.assertIn("the probe gave no verdict", " ".join(r["feedback"]))

    def test_the_layer_kernel_isa_is_found_by_its_mk_kind_name(self):
        self.direct_ws()
        r, _, _ = self.dgpu({"hollow": "FAIL"}, isa={"vgpr": 600, "lds": 0, "scratch": 0})
        self.assertIn("mk_layer_0 uses 600 VGPRs", " ".join(r["problems"]))
        names = {n for n in G.SG.kernel_names(self.ws)}
        self.assertIn("mk_layer", names)
        p, mine = G.isa_problems({"mk_k_v1_w1_r2_abc": {"vgpr": 10, "lds_bytes": 0, "scratch_bytes": 0}}, {"mk_k"})
        self.assertEqual((p, sorted(mine)), ([], ["mk_k_v1_w1_r2_abc"]))

    def test_extract_turns_stage_functions_into_stage_workspaces(self):
        self.direct_ws(kernel=None)
        ks = os.path.join(self.ws, "kernel_src")
        with open(os.path.join(ks, "helper_math.py"), "w") as fh:
            fh.write("def twice(x):\n    return 2 * x\n")
        with open(os.path.join(ks, "stage_norm.py"), "w") as fh:
            fh.write("import helper_math\n\n\ndef stage_norm(ctx, *, tid, x, out):\n    pass\n")
        with open(os.path.join(ks, "mk_k.py"), "w") as fh:
            fh.write(DIRECT_KERNEL.replace("def stage_norm(ctx, *, tid, x, out):\n    pass\n", "from stage_norm import stage_norm\n"))
        out = os.path.join(self.fdir, "extract")
        r = G.extract(self.ws, self.contract, self.sroot, out)
        self.assertFalse(r["ok"])
        self.assertEqual((r["extracted"], r["not_extracted"]), (["norm"], ["proj"]))
        row = r["stages"][0]
        dks = os.path.join(row["workspace"], "kernel_src")
        self.assertEqual(sorted(f for f in os.listdir(dks) if f.endswith(".py")),
                         ["helper_math.py", "mk_stage.py", "stage_norm.py"])
        self.assertTrue(os.path.isfile(os.path.join(dks, "mk_runtime", "probe.py")))
        self.assertTrue(os.path.isfile(os.path.join(row["workspace"], "meta.json")))   # a copy of the stage task
        why = " ".join(r["stages"][1]["problems"])
        self.assertIn("stage_proj lives in kernel_src/mk_k.py, not in its own stage_proj.py", why)
        self.assertIn("no standalone launcher", why)
        r = G.extract(self.ws, self.contract, self.sroot, out, ["norm"])
        self.assertTrue(r["ok"], r)
        self.assertTrue(os.path.isfile(os.path.join(out, "extract.json")))

    # -- GPU legs (faked) ------------------------------------------------------------------------
    def dgpu(self, verdicts, probe=None, isa=None, census=None, quick=False):
        fake_run, fake_sub, calls = self._fake_gpu(verdicts, census)
        isa = isa if isa is not None else {"vgpr": 128, "lds": 0, "scratch": 0}

        def run_with_isa(d, lock, env, args, log):
            if os.path.basename(d) == "l1":
                self.assertEqual(env.get("FLYDSL_DUMP_IR"), "1")
                if isa:
                    os.makedirs(env["FLYDSL_DUMP_DIR"], exist_ok=True)
                    with open(os.path.join(env["FLYDSL_DUMP_DIR"], "mk_layer_0_final_isa.s"), "w") as fh:
                        fh.write(ISA_TEXT.format(name="mk_layer_0", **isa))
            return fake_run(d, lock, env, args, log)

        probes = []

        def fake_probe(task, ws, out, contract, steps, repeats, blocks):
            probes.append((contract, steps, repeats, blocks))
            calls.append(("probe", [], False, True))
            return dict(probe or {"ok": True, "category": None, "problems": [], "findings": [], "stages": {}})

        saved = SS._run, SS._lock_cmd, G.subprocess.run, G.run_probe
        SS._run, G.subprocess.run, G.run_probe = run_with_isa, fake_sub, fake_probe
        SS._lock_cmd = lambda task: (["lock"], {})
        try:
            r = G.check(self.task, self.ws, phase="direct", contract=self.contract, quick=quick, probe_steps=2,
                        probe_repeats=2, probe_blocks="1,all")
        finally:
            SS._run, SS._lock_cmd, G.subprocess.run, G.run_probe = saved
        return r, [c[0] for c in calls], probes

    def test_direct_gpu_legs_pass(self):
        self.direct_ws()
        r, order, probes = self.dgpu({"hollow": "FAIL"})
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(order, ["l1", "hollow", "census", "probe"])
        self.assertEqual(probes, [(self.contract, 2, 2, "1,all")])
        self.assertIsNone(r["category"])
        self.assertEqual(r["launches_per_layer"], 1)
        self.assertEqual(sorted(r["resources"]), ["mk_layer_0"])
        self.assertIn("probe", r["checks"])
        self.assertEqual(r["template_drift"], {"norm": {"template": "rmsnorm", "version": 3, "same": False,
                                                        "lines_changed": None, "missing": True}})

    def test_template_drift_is_recorded_not_judged(self):
        self.direct_ws(kernel=None)
        ks = os.path.join(self.ws, "kernel_src")
        with open(os.path.join(ks, "mk_k.py"), "w") as fh:
            fh.write(DIRECT_KERNEL.replace("def stage_norm(ctx, *, tid, x, out):\n    pass\n", "from stage_norm import stage_norm\n"))
        r = self.dcheck(static_only=True)
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["template_drift"]["norm"]["same"], True)
        with open(os.path.join(ks, "stage_norm.py"), "a") as fh:
            fh.write("# tuned\n")
        r = self.dcheck(static_only=True)
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual((r["template_drift"]["norm"]["same"], r["template_drift"]["norm"]["lines_changed"]), (False, 1))

    def test_a_probe_failure_is_a_problem_with_its_category_first(self):
        self.direct_ws()
        probe = {"ok": False, "category": "state_write", "problems": ["state_write: stage norm wrote nothing"],
                 "first_failure": {"stage": "norm", "seq": "fresh", "step": 1, "category": "state_write"},
                 "findings": [], "stages": {"norm": {"local": {"err": 0.5, "tol": 0.01, "ok": False}, "chain": {"err": 0.5}}}}
        r, order, _ = self.dgpu({"hollow": "FAIL"}, probe=probe)
        self.assertFalse(r["ok"])
        self.assertEqual(r["category"], "state_write")
        self.assertEqual(r["first_failure"]["stage"], "norm")
        self.assertIn("probe: state_write: stage norm wrote nothing", r["problems"])
        self.assertEqual(r["feedback"][0], "category: state_write")
        self.assertTrue(any(x.startswith("first step:") for x in r["feedback"]))
        self.assertEqual(r["probe"]["stages"]["norm"]["local"]["ok"], False)

    def test_a_failing_l1_still_runs_the_probe_to_localise_it(self):
        self.direct_ws()
        probe = {"ok": False, "category": "stage_numerics", "problems": ["stage_numerics: stage proj off"],
                 "first_failure": {"stage": "proj"}, "findings": [], "stages": {}}
        r, order, _ = self.dgpu({"l1": "FAIL"}, probe=probe)
        self.assertEqual(order, ["l1", "probe"])
        self.assertEqual(r["category"], "stage_numerics")
        # L1 fails, the probe passes every stage: only in the installed build
        r, order, _ = self.dgpu({"l1": "FAIL"})
        self.assertEqual(r["category"], "handoff_race")
        self.assertIn("only in the installed build", " ".join(r["feedback"]))
        # L1 fails, every stage right but the chain drifts: error accumulation, reported
        acc = {"ok": True, "category": None, "problems": [], "stages": {},
               "findings": [{"category": "error_accumulation", "text": "error_accumulation: chain grows"}]}
        r, _, _ = self.dgpu({"l1": "FAIL"}, probe=acc)
        self.assertEqual(r["category"], "error_accumulation")
        self.assertIn("probe: error_accumulation: chain grows", r["warnings"])

    def test_resources_from_the_l1_isa(self):
        self.direct_ws()
        r, _, _ = self.dgpu({"hollow": "FAIL"}, isa={"vgpr": 600, "lds": 70000, "scratch": 16})
        p = " ".join(r["problems"])
        self.assertIn("mk_layer_0 spills 16 bytes per thread to scratch", p)
        self.assertIn("uses 600 VGPRs", p)
        self.assertIn("70000 bytes of LDS", p)
        self.assertEqual(r["category"], "resources")
        r, _, _ = self.dgpu({"hollow": "FAIL"}, isa={})
        self.assertIn("left no ISA", " ".join(r["problems"]))

    def test_direct_census_and_hollow_and_no_verdict(self):
        self.direct_ws()
        r, _, _ = self.dgpu({"hollow": "PASS"})
        self.assertEqual(r["category"], "hollow")
        r, _, _ = self.dgpu({"hollow": "FAIL"}, census={"replays": 5, "legs": {"native": leg(["rms"]),
                                                                              "candidate": leg(["mk", "x"])}})
        self.assertEqual(r["category"], "census")
        r, order, _ = self.dgpu({"hollow": "FAIL"}, probe={"ok": False, "no_verdict": True,
                                                          "problems": ["no_verdict: probe: lock"]})
        self.assertTrue(r["no_verdict"])
        self.assertNotIn("category", r)
        r, order, _ = self.dgpu({"hollow": "FAIL"}, quick=True)
        self.assertEqual(order, ["hollow", "census"])
        self.assertIn("not checked with --quick", " ".join(r["warnings"]))

    def test_the_script_itself_survives_mp_harness_popping_sys_path(self):
        # as a script, sys.path[0] is scripts/: the oracle check imports mp_harness, which pops it; the lazy
        # imports of phase direct (stage_probe, contract_stage) must still resolve
        self.direct_ws()
        out = os.path.join(self.fdir, "g_cli.json")
        p = subprocess.run([sys.executable, G.THIS, "check", "--task", self.task, "--workspace", self.ws, "--phase",
                            "direct", "--static-only", "--contract", self.contract, "--out", out],
                           capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        self.assertTrue(json.load(open(out))["ok"])

    def test_cli_phase_direct(self):
        self.direct_ws()
        import contextlib
        import io
        out = os.path.join(self.fdir, "g.json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = G.main(["check", "--task", self.task, "--workspace", self.ws, "--phase", "direct", "--static-only",
                         "--contract", self.contract, "--out", out])
        self.assertEqual(rc, 0)
        self.assertEqual(json.load(open(out))["phase"], "direct")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = G.main(["prepare", "--task", self.task, "--out", self.fdir, "--force", "--direct",
                         "--contract", self.contract, "--stage-root", self.sroot])
        self.assertEqual(rc, 0)


class ExcludedModulesTest(unittest.TestCase):
    def test_the_gates_load_no_skeleton_module(self):
        """The skeleton tools are not carried: importing the gates must not load any of them."""
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import fuse_gate, stage_gate, stage_scaffold, "
                "stage_probe; print(sorted(m for m in sys.modules if m.startswith(('skeleton_', 'template_gate'))))")
        r = subprocess.run([sys.executable, "-c", code, os.path.join(os.path.dirname(_HERE), "scripts")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertEqual(r.stdout.strip(), "[]")
        import contextlib
        import io
        err = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
            G.main(["check", "--task", "/t", "--workspace", "/w", "--skeleton", "/s.json"])
        self.assertIn("unrecognized arguments: --skeleton", err.getvalue())


class KvLayoutRecordTest(unittest.TestCase):
    """mk_kv_layout.json records the Contract's kv_write layout; an SGLang layout (V in its own token-row pool,
    ``v_strides``) adds its V strides and a note; a vLLM one is written exactly as before."""

    def _write(self, layout):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        c = os.path.join(root, "contract")
        os.makedirs(c)
        st = {"id": "attn", "inputs": [], "outputs": [], "kv_write": {"layout": layout, "numerics": {"tol": 0.1}}}
        CS._write_json(os.path.join(c, "stages.json"), {"layer_kind": "k", "stages": [st]})
        return json.load(open(G.write_kv_layout(os.path.join(root, "ws"), c)))

    def test_vllm_layout(self):
        lay = {"kv_strides": {"page": 64, "head": 64, "pos": 16, "v_offset": 8}, "kv_fmt": "bf16", "kv_heads": 1,
               "qk": 8, "v": 8, "block_size": 4}
        doc = self._write(lay)
        self.assertEqual(sorted(doc), ["block_size", "cache", "contract", "kv_fmt", "kv_strides", "why"])
        self.assertEqual(doc["kv_strides"], lay["kv_strides"])

    def test_sglang_layout_keeps_its_v_strides(self):
        lay = {"kv_strides": {"page": 192, "head": 192, "pos": 0, "v_offset": 0}, "kv_fmt": "fp8_e4m3fnuz",
               "kv_heads": 1, "qk": 192, "v": 128, "block_size": 1, "v_strides": {"page": 128, "head": 128, "pos": 0}}
        doc = self._write(lay)
        self.assertEqual(doc["v_strides"], lay["v_strides"])
        self.assertEqual(doc["cache"], "contract")
        self.assertIn("SGLang", doc["note"])



# census rank stubs, run as <dir>/fuse_gate.py census-rank <rank dir> (the command line _census_rank_pids finds)
STUB_LATE = "import json, os, signal, sys, time\nd = sys.argv[2]\n" \
            "signal.signal(signal.SIGUSR1, lambda *a: json.dump({'rank': 0, 'cases': []}, " \
            "open(os.path.join(d, 'rank.json'), 'w')))\n" \
            "open(os.path.join(os.path.dirname(d), 'ready_' + os.path.basename(d)), 'w').close()\n" \
            "print('waiting', flush=True)\n" \
            "while True:\n    time.sleep(0.05)\n"
STUB_FAIL_NOISY = "import sys\nprint('Traceback (most recent call last):')\n" \
                  "print('_cv_synth_ref.LiteRefError: UT-lite task T: no live reference cache')\n" \
                  "print('W1128 simple_timer.cpp:55] [rocprofv3] output generation' * 1, flush=True)\n" \
                  "sys.stdout.write('[rocprofv3] finalization ghc::filesystem_error\\n' * 200)\nsys.exit(1)\n"
# Every stub marks itself ready (ready_rank<r> in its leg dir) once its SIGUSR1 handler is registered, and the failing
# stub waits (bounded) for its sibling's mark: under host load a sibling still starting Python would otherwise get the
# stack-dump signal before it has a handler (the default action kills it, and its log has no stack).
_STUB_HEAD = "import faulthandler, json, os, signal, sys, time\n" \
             "faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)\nd = sys.argv[2]\n" \
             "open(os.path.join(os.path.dirname(d), 'ready_' + os.path.basename(d)), 'w').close()\n"
STUB_FAIL = _STUB_HEAD + "t0 = time.time()\n" \
                         "while not os.path.exists(os.path.join(os.path.dirname(d), 'ready_rank1')) and time.time() - t0 < 20:\n" \
                         "    time.sleep(0.05)\n" \
                         "print('RuntimeError: no captured step at width 1, context 20480', flush=True)\nsys.exit(1)\n"
STUB_SLOW = _STUB_HEAD + "print('finalizing', flush=True)\ntime.sleep(60)\n"
STUB_OK = _STUB_HEAD + "json.dump({'rank': int(os.path.basename(d)[4:]), 'cases': []}, " \
                       "open(os.path.join(d, 'rank.json'), 'w'))\n"
STUB_NO_RESULT = _STUB_HEAD + "sys.exit(0)\n"


class _StubMp:
    def __init__(self, tp):
        self.tp = tp

    def _meta(self, task):
        return {}

    def legs(self, task, meta):
        return None, "native", "candidate"

    def _leg_env(self, meta, ov):
        return self.tp, dict(os.environ)


class CensusRanksLabelTest(unittest.TestCase):
    """X1 F2/F3: census_ranks says why a rank has no result; a rank still running is asked for its stacks first."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="census_labels_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)

    def run_census(self, stubs, timeout=60, tp=2):
        """``stubs``: {(leg, rank): script}. Returns (census.json, wall seconds)."""
        def cmd(rocprof, task, d):
            leg, rank = os.path.basename(os.path.dirname(d)), int(os.path.basename(d)[4:])
            f = os.path.join(self.d, "stubs", f"{leg}{rank}", "fuse_gate.py")
            os.makedirs(os.path.dirname(f), exist_ok=True)
            with open(f, "w") as fh:
                fh.write(stubs[(leg, rank)])
            return [sys.executable, f, "census-rank", d]
        t0 = time.monotonic()
        with mock.patch.object(G, "_load_mp", lambda task: _StubMp(tp)), \
                mock.patch.object(G, "_census_cmd", cmd), mock.patch.object(G, "CENSUS_STACK_WAIT_S", 1.5):
            c = G.census_ranks(os.path.join(self.d, "task"), os.path.join(self.d, "out"), timeout=timeout)
        self.assertEqual(c, json.load(open(os.path.join(self.d, "out", "census.json"))))
        return c, time.monotonic() - t0

    @staticmethod
    def errors(c, leg):
        return {r["rank"]: r.get("error") for r in c["legs"][leg]}

    def test_first_failure_is_not_a_timeout(self):
        """W6: rank 0 raised, rank 1 was still running (rocprofv3 finalization): no 'timed out' anywhere."""
        c, wall = self.run_census({("native", 0): STUB_FAIL, ("native", 1): STUB_SLOW,
                                   ("candidate", 0): STUB_OK, ("candidate", 1): STUB_OK})
        self.assertLess(wall, 30)
        e = self.errors(c, "native")
        self.assertTrue(e[0].startswith("exited 1 (see log): RuntimeError: no captured step at width 1, context "
                                        "20480\n"), e[0])
        self.assertIn("no captured step at width 1, context 20480", e[0])      # the failing rank's log tail
        self.assertEqual(e[1], "killed: rank 0 exited 1 first")
        self.assertEqual(c["waits"]["native"]["reason"], "exit")
        self.assertEqual((c["waits"]["native"]["rank"], c["waits"]["native"]["exit"]), (0, 1))
        self.assertEqual(c["waits"]["native"]["killed"], [1])
        self.assertEqual(self.errors(c, "candidate"), {0: None, 1: None})
        self.assertEqual(c["waits"]["candidate"]["reason"], "done")
        self.assertNotIn("timed out", json.dumps(c["legs"]))
        with open(c["legs"]["native"][1]["log"]) as fh:              # F3: the killed rank left its stacks
            self.assertIn("most recent call first", fh.read())
        # still census problems (the judgment is unchanged)
        p = G.judge_census(c)[0]
        self.assertTrue(any(x.startswith("census: native rank 0: exited 1") for x in p), p)
        self.assertTrue(any(x.startswith("census: native rank 1: killed: rank 0 exited 1 first") for x in p), p)

    def test_real_deadline(self):
        c, wall = self.run_census({("native", 0): STUB_SLOW, ("native", 1): STUB_SLOW,
                                   ("candidate", 0): STUB_OK, ("candidate", 1): STUB_OK}, timeout=3)
        self.assertLess(wall, 30)
        self.assertEqual(self.errors(c, "native"), {0: "timed out after 3s", 1: "timed out after 3s"})
        self.assertEqual(c["waits"]["native"]["reason"], "deadline")
        self.assertEqual(c["waits"]["native"]["killed"], [0, 1])
        for r in c["legs"]["native"]:
            with open(r["log"]) as fh:
                self.assertIn("most recent call first", fh.read())
        p = G.judge_census(c)[0]
        self.assertTrue(any(x.startswith("census: native rank 0: timed out") for x in p), p)

    def test_result_written_during_the_stack_wait_is_a_timeout(self):
        """Review 1: a rank that writes rank.json only after the deadline (here: when it gets SIGUSR1) is still
        'timed out': the stack wait never extends the timeout."""
        c, wall = self.run_census({("native", 0): STUB_LATE, ("native", 1): STUB_SLOW,
                                   ("candidate", 0): STUB_OK, ("candidate", 1): STUB_OK}, timeout=3)
        self.assertLess(wall, 30)
        self.assertTrue(os.path.isfile(os.path.join(self.d, "out", "native", "rank0", "rank.json")))
        self.assertEqual(self.errors(c, "native"), {0: "timed out after 3s", 1: "timed out after 3s"})
        self.assertEqual(c["waits"]["native"]["late_results_ignored"], [0])
        self.assertNotIn("late_results_ignored", c["waits"]["candidate"])

    def test_failure_names_the_error_before_the_tail(self):
        """Review 4: the failing rank's last error line comes first, even when the log tail is all rocprofv3
        finalization output."""
        c, _ = self.run_census({("native", 0): STUB_FAIL_NOISY, ("native", 1): STUB_OK,
                                ("candidate", 0): STUB_OK, ("candidate", 1): STUB_OK})
        e = self.errors(c, "native")[0]
        head, tail = e.split("\n", 1)
        self.assertEqual(head, "exited 1 (see log): _cv_synth_ref.LiteRefError: UT-lite task T: no live reference "
                               "cache")
        self.assertNotIn("LiteRefError", tail)                   # the tail alone would not have said it
        self.assertLessEqual(len(tail), G.CENSUS_TAIL_CHARS)

    def test_failure_text_uses_the_task_mp_harness_log_tail(self):
        log = os.path.join(self.d, "rank.log")
        with open(log, "w") as fh:
            fh.write("ValueError: boom\nend\n")
        mp = type("Mp", (), {"_log_tail": staticmethod(lambda path, n: f"[cap notice]\nTAIL{n}")})()
        self.assertEqual(G._failure_text(mp, log), f": ValueError: boom\n[cap notice]\nTAIL{G.CENSUS_TAIL_CHARS}")
        self.assertEqual(G._failure_text(object(), log), ": ValueError: boom\nValueError: boom\nend\n")
        with open(log, "w") as fh:
            fh.write("nothing here\n")
        self.assertEqual(G._failure_text(object(), log), ":\nnothing here\n")

    def test_census_rank_cmdline_match(self):
        """Review 2: only the rank's python (fuse_gate.py ... census-rank), never rocprofv3's wrapper."""
        m = G._is_census_rank_cmdline
        self.assertTrue(m(b"/usr/bin/python3\0/x/scripts/fuse_gate.py\0census-rank\0--task\0/t\0"))
        self.assertTrue(m(b"python\0fuse_gate.py\0census-rank\0"))
        self.assertFalse(m(b"/usr/bin/python3\0/opt/rocm/bin/rocprofv3\0--kernel-trace\0--\0/usr/bin/python3\0"
                           b"/x/fuse_gate.py\0census-rank\0"))
        self.assertFalse(m(b"python\0census-rank\0fuse_gate.py\0"))           # census-rank before fuse_gate.py
        self.assertFalse(m(b"python\0/x/fuse_gate.py\0census-ranks\0"))       # the parent command
        self.assertFalse(m(b"python\0-c\0code\0census-rank\0"))

    def test_census_rank_pids_skips_the_rocprofv3_wrapper(self):
        """Review 2 with a stub: a 'rocprofv3' python that runs the rank as its child; only the child is found."""
        sd = os.path.join(self.d, "rp")
        os.makedirs(sd)
        rp, rank = os.path.join(sd, "rocprofv3"), os.path.join(sd, "fuse_gate.py")
        with open(rp, "w") as fh:
            fh.write("import subprocess, sys\nsys.exit(subprocess.call(sys.argv[sys.argv.index('--') + 1:]))\n")
        with open(rank, "w") as fh:
            fh.write("import time\nprint('up', flush=True)\ntime.sleep(60)\n")
        p = subprocess.Popen([sys.executable, rp, "--kernel-trace", "--", sys.executable, rank, "census-rank", sd],
                             stdout=subprocess.PIPE, start_new_session=True)
        try:
            self.assertEqual(p.stdout.readline().strip(), b"up")
            pids = G._census_rank_pids(p)
            self.assertEqual(len(pids), 1)
            self.assertNotEqual(pids[0], p.pid)
            with open(f"/proc/{pids[0]}/cmdline", "rb") as fh:
                self.assertIn(rank.encode(), fh.read())
        finally:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            p.stdout.close()

    def test_census_rank_dumps_stacks_on_sigusr1(self):
        """F3: the census-rank entrypoint registers faulthandler on SIGUSR1 (the rank keeps running)."""
        code = ("import os, signal, sys\nsys.path.insert(0, sys.argv[1])\nimport fuse_gate as G\n"
                "G.census_rank = lambda task, out: (os.kill(os.getpid(), signal.SIGUSR1), print('ALIVE'))\n"
                "sys.exit(G.main(['census-rank', '--task', sys.argv[2], '--out', sys.argv[3]]))\n")
        p = subprocess.run([sys.executable, "-c", code, os.path.dirname(G.THIS), self.d,
                            os.path.join(self.d, "rank.json")], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        self.assertIn("ALIVE", p.stdout)
        self.assertIn("most recent call first", p.stderr)

    def test_exit_zero_without_result(self):
        c, _ = self.run_census({("native", 0): STUB_NO_RESULT, ("native", 1): STUB_OK,
                                ("candidate", 0): STUB_OK, ("candidate", 1): STUB_OK})
        self.assertEqual(self.errors(c, "native"), {0: "no result (see log)", 1: None})
        self.assertEqual(c["waits"]["native"]["killed"], [])
        self.assertTrue(G.judge_census(c)[0])

class KeepTest(unittest.TestCase):
    """fuse_gate keep: commit the gated kernel_src, and restore it after a speed round (route=direct)."""

    def setUp(self):
        self.ws = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.ws, True)
        ks = os.path.join(self.ws, "kernel_src")
        os.makedirs(ks)
        self.write("mk_l.py", "A = 1\n")
        git = ["git", "-c", "safe.directory=*", "-C", self.ws]
        subprocess.run(git + ["init", "-q"], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base"], check=True)

    def write(self, name, text):
        with open(os.path.join(self.ws, "kernel_src", name), "w") as fh:
            fh.write(text)

    def sha(self):
        return G.tree_sha(os.path.join(self.ws, "kernel_src"))

    def test_keep_commits_the_gated_tree(self):
        self.write("mk_l.py", "A = 2\n")
        gated = self.sha()
        r = G.keep(self.ws, gated)
        self.assertTrue(r["ok"], r)
        log = subprocess.run(["git", "-c", "safe.directory=*", "-C", self.ws, "log", "--format=%H %s"],
                             capture_output=True, text=True).stdout.splitlines()
        self.assertEqual(log[0], f"{r['commit']} speed refine: the gated kernel_src")
        again = G.keep(self.ws, gated)
        self.assertTrue(again["ok"])
        self.assertEqual(again["commit"], r["commit"])   # nothing new to commit

    def test_keep_refuses_a_tree_the_gate_did_not_check(self):
        gated = self.sha()
        self.write("mk_l.py", "A = 3\n")
        r = G.keep(self.ws, gated)
        self.assertFalse(r["ok"])
        self.assertIn("is not the gated tree", r["problems"][0])

    def test_restore_puts_back_the_best_tree(self):
        self.write("mk_l.py", "A = 2\n")
        best_sha = self.sha()
        best = G.keep(self.ws, best_sha)["commit"]
        self.write("mk_l.py", "A = 9\n")                 # a slower / failing speed round, committed or not
        self.write("stage_new.py", "B = 1\n")
        os.makedirs(os.path.join(self.ws, "kernel_src", "__pycache__"))
        r = G.keep(self.ws, best_sha, restore=best)
        self.assertTrue(r["ok"], r)
        self.assertEqual(self.sha(), best_sha)
        self.assertFalse(os.path.exists(os.path.join(self.ws, "kernel_src", "stage_new.py")))
        with open(os.path.join(self.ws, "kernel_src", "mk_l.py")) as fh:
            self.assertEqual(fh.read(), "A = 2\n")

    def test_restore_drops_files_a_later_commit_tracked(self):
        best_sha = self.sha()
        best = G.keep(self.ws, best_sha)["commit"]
        self.write("stage_extra.py", "C = 1\n")
        G.keep(self.ws, self.sha())                        # a later round's committed state
        r = G.keep(self.ws, best_sha, restore=best)
        self.assertTrue(r["ok"], r)
        self.assertFalse(os.path.exists(os.path.join(self.ws, "kernel_src", "stage_extra.py")))

    def test_ignored_files_the_gate_counted_come_back(self):
        with open(os.path.join(self.ws, ".gitignore"), "w") as fh:
            fh.write("*.log\n__pycache__/\n")
        self.write("tune.log", "kept\n")                   # in tree_sha, ignored by git
        best_sha = self.sha()
        best = G.keep(self.ws, best_sha)["commit"]
        os.remove(os.path.join(self.ws, "kernel_src", "tune.log"))
        self.write("mk_l.py", "A = 7\n")
        r = G.keep(self.ws, best_sha, restore=best)
        self.assertTrue(r["ok"], r)
        self.assertTrue(os.path.exists(os.path.join(self.ws, "kernel_src", "tune.log")))

    def test_restore_checks_the_sha(self):
        best = G.keep(self.ws, self.sha())["commit"]
        self.write("mk_l.py", "A = 9\n")
        r = G.keep(self.ws, "0" * 64, restore=best)
        self.assertFalse(r["ok"])
        self.assertIn("after restoring", r["problems"][0])

    def test_cli(self):
        gated = self.sha()
        p = subprocess.run([sys.executable, os.path.join(os.path.dirname(_HERE), "scripts", "fuse_gate.py"), "keep",
                            "--workspace", self.ws, "--sha", gated], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(json.loads(p.stdout)["ok"])
        self.assertIn("FUSE_KEEP: PASS", p.stderr)


class ScratchWsCacheTest(unittest.TestCase):
    """X1 F5: scratch_ws_cache gives only the gate's own scratch workspace a real cache/ dir."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="ws_cache_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.task = os.path.join(self.d, "task")
        os.makedirs(os.path.join(self.task, "kernel_src"))
        with open(os.path.join(self.task, "meta.json"), "w") as fh:
            fh.write("{}")
        self.ks = os.path.join(self.d, "ks")
        os.makedirs(self.ks)

    def test_task_without_cache(self):
        ws = G.candidate_ws(self.task, self.ks, os.path.join(self.d, "q", "workspace"))
        self.assertFalse(os.path.lexists(os.path.join(ws, "cache")))
        self.assertTrue(G.scratch_ws_cache(self.task, ws))
        c = os.path.join(ws, "cache")
        self.assertTrue(os.path.isdir(c) and not os.path.islink(c))
        self.assertFalse(os.path.lexists(os.path.join(self.task, "cache")))
        self.assertFalse(G.scratch_ws_cache(self.task, ws))               # already there: unchanged
        leg = G.copy_ws(ws, os.path.join(self.d, "leg"))               # every leg copy links it
        self.assertEqual(os.path.realpath(os.path.join(leg, "cache")), os.path.realpath(c))
        with open(os.path.join(leg, "cache", "ref.rank0.k.pt"), "w") as fh:  # a build writes through the link
            fh.write("REF")
        self.assertEqual(os.listdir(c), ["ref.rank0.k.pt"])
        self.assertFalse(os.path.lexists(os.path.join(self.task, "cache")))

    def test_task_with_cache_keeps_the_link(self):
        os.makedirs(os.path.join(self.task, "cache"))
        ws = G.candidate_ws(self.task, self.ks, os.path.join(self.d, "q", "workspace"))
        self.assertFalse(G.scratch_ws_cache(self.task, ws))
        self.assertTrue(os.path.islink(os.path.join(ws, "cache")))

    def test_never_the_task_itself(self):
        self.assertFalse(G.scratch_ws_cache(self.task, self.task))

    def test_candidate_ws_keeps_a_git_workspace(self):
        """--out next to a dev workspace under git: the gate refuses instead of deleting its history."""
        dst = os.path.join(self.d, "dev", "workspace")
        os.makedirs(os.path.join(dst, ".git"))
        with open(os.path.join(dst, "notes.md"), "w") as fh:
            fh.write("keep")
        with self.assertRaises(SystemExit) as cm:
            G.candidate_ws(self.task, self.ks, dst)
        self.assertIn("git work tree", str(cm.exception))
        self.assertTrue(os.path.isfile(os.path.join(dst, "notes.md")))

    def test_candidate_ws_refuses_its_own_input(self):
        dst = os.path.join(self.d, "w2", "workspace")
        ks = os.path.join(dst, "kernel_src")
        os.makedirs(ks)
        with self.assertRaises(SystemExit) as cm:
            G.candidate_ws(self.task, ks, dst)
        self.assertIn("inside", str(cm.exception))
        self.assertTrue(os.path.isdir(ks))
        # a gate-made scratch workspace (no .git) is replaced as before
        dst3 = os.path.join(self.d, "w3", "workspace")
        os.makedirs(dst3)
        self.assertEqual(G.candidate_ws(self.task, self.ks, dst3), dst3)
        self.assertFalse(G.scratch_ws_cache(self.task, self.task + "/"))
        self.assertFalse(os.path.lexists(os.path.join(self.task, "cache")))


class DecodeOnlyTest(unittest.TestCase):
    """K3: the gate refuses a layer task with a non-decode case (ut_manifest regime / freeze_spec kf.cases
    step_type) before any GPU leg, and records the task's kf.excluded_step_types (informational) when non-empty."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="fg_decode_")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.task = os.path.join(self.root, "task")
        self.ws = os.path.join(self.root, "lane", "workspace")
        os.makedirs(os.path.join(self.ws, "kernel_src"))
        os.makedirs(self.task)
        CS._write_json(os.path.join(self.task, "meta.json"), {
            "layer_kind": "k", "candidate_bind": {"kind": "rebind", "target": "m:L", "impl_module": "mk_adapter",
                                                  "impl_attr": "MkL", "file": "kernel_src/mk_adapter.py"}})
        CS._write_json(os.path.join(self.task, "ut_manifest.json"),
                       {"layer_cases": [{"sig": "w1_ctx8", "regime": "decode"}]})

    def run_check(self):
        gpu = mock.MagicMock(return_value=({}, [], [], {}))
        with mock.patch.object(G, "oracle_problems", return_value=([], [])), \
                mock.patch.object(G, "kv_layout_warnings", return_value=[]), \
                mock.patch.object(G, "guard_record", return_value=({}, [])), \
                mock.patch.object(G, "_weights_scan_record", return_value=({}, [])), \
                mock.patch.object(G, "shape_problems", return_value=[]), \
                mock.patch.object(G, "static_problems", return_value=[]), \
                mock.patch.object(G, "desc_static_problems", return_value=[]), \
                mock.patch.object(G, "gpu_checks", gpu), mock.patch.object(G, "guard_runtime", return_value=None), \
                mock.patch.object(G, "guard_engagement", return_value=None):
            r = G.check(self.task, self.ws)
        return r, gpu

    def spec(self, kf):
        CS._write_json(os.path.join(self.task, "freeze_spec.json"), {"kind": "k", "kf": kf})

    def test_decode_task_runs_and_reports_as_before(self):
        r, gpu = self.run_check()
        self.assertTrue(gpu.called)
        self.assertTrue(r["ok"], r["problems"])
        self.assertNotIn("excluded_step_types", r)

    def test_excluded_step_types_are_informational(self):
        self.spec({"cases": [{"sig": "a", "step_type": "decode"}], "excluded_step_types": ["target_verify"],
                   "excluded_cases": [{"sig": "b", "step_type": "target_verify"}]})
        r, gpu = self.run_check()
        self.assertTrue(gpu.called)
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["excluded_step_types"], ["target_verify"])
        self.assertEqual(json.load(open(r["out"]))["excluded_step_types"], ["target_verify"])

    def test_non_decode_case_is_refused_before_the_legs(self):
        for name, fn in (("kf step_type", lambda: self.spec({"cases": [{"sig": "a", "step_type": "draft"}]})),
                         ("manifest regime", lambda: CS._write_json(
                             os.path.join(self.task, "ut_manifest.json"),
                             {"layer_cases": [{"sig": "w1_ctx8", "regime": "prefill"}]}))):
            with self.subTest(name):
                fn()
                r, gpu = self.run_check()
                self.assertFalse(gpu.called)
                self.assertFalse(r["ok"])
                self.assertTrue(any(p.startswith("decode_only: non-decode case") and "fuse_gate check" in p
                                    for p in r["problems"]), r["problems"])
                self.assertIsNone(r["speedup"])


# -- census harness subtraction (torch-free) ------------------------------------------------------------------

def hleg(per_replay, n=5, captured=True, ranks=2, sigs=("w1",), error=None):
    """One harness leg of census.json (``harness.legs[leg]``)."""
    if error:
        return [{"rank": r, "error": error, "log": "x"} for r in range(ranks)]
    return [{"rank": r, "harness": {"ok": True}, "cases": [
        {"sig": s, "phase": "harness", "captured": captured, "replays": n if captured else 0,
         "kernels": list(per_replay) * n if captured else []} for s in sigs]} for r in range(ranks)]


def with_harness(c, h_native, h_candidate=None):
    return dict(c, harness={"schema": 1, "subtract": "native",
                            "legs": {"native": h_native, "candidate": h_native if h_candidate is None else h_candidate}})


class CensusHarnessTest(unittest.TestCase):
    H = ["fill", "copy", "copy"]

    def census(self, cand, native=("gemm", "rms"), **kw):
        c = {"replays": 5, "legs": {"native": leg(self.H + list(native)), "candidate": leg(cand, **kw)}}
        return with_harness(c, hleg(self.H))

    def problems(self, c, names=()):
        return " | ".join(G.judge_census(c, names)[0])

    def test_correct_candidate_with_harness_ops_passes(self):
        d = {}
        p, w, n, nn = G.judge_census(self.census(self.H + ["mk_layer_0"]), ["mk_layer"], d)
        self.assertEqual((p, w, n, nn), ([], [], 1, 2))
        self.assertEqual(d["mode"], "harness")
        g = d["cases"]["w1"]
        self.assertEqual(len(g), 1)
        self.assertEqual(g[0]["ranks"], [0, 1])
        self.assertEqual(g[0]["harness"], {"copy": 2, "fill": 1})
        self.assertEqual(g[0]["candidate_remainder"], {"mk_layer_0": 1})
        self.assertEqual((g[0]["native_remainder_n"], g[0]["raw_native_per_replay"], g[0]["raw_candidate_per_replay"]),
                         (2, 5, 4))
        s = G.census_summary(d, "/x/census_judged.json")
        self.assertEqual(s["cases"]["w1"], [{"ranks": [0, 1], "harness_per_replay": 3,
                                             "candidate_remainder": {"mk_layer_0": 1},
                                             "native_remainder_per_replay": 2}])
        # the legacy rule on the same windows: the harness ops count as the candidate's
        legacy = {k: v for k, v in self.census(self.H + ["mk_layer_0"]).items() if k != "harness"}
        self.assertIn("4 kernels per replay, expected exactly 1", self.problems(legacy))

    def test_extra_harness_named_kernel_fails(self):
        p = self.problems(self.census(self.H + ["mk_layer_0", "copy"]))
        self.assertIn("2 kernels per replay, expected exactly 1", p)
        self.assertIn("after the harness's own 3 op(s) per replay", p)
        self.assertIn("named like the harness's own", p)
        # the fused kernel dropped, one more harness op in its place: still one launch, but a harness op
        p = self.problems(self.census(self.H + ["fill"]))
        self.assertNotIn("kernels per replay", p)
        self.assertIn("named like the harness's own beyond the harness's count: fill", p)
        # a harness op launched twice more
        self.assertIn("3 kernels per replay", self.problems(self.census(self.H + ["mk_layer_0", "fill", "fill"])))

    def test_candidate_missing_harness_ops_fails(self):
        p = self.problems(self.census(["fill", "copy", "mk_layer_0"]))
        self.assertIn("lacks the harness's own op(s) copy x1", p)
        # it does its own work in place of the missing one: the count is right, the multiset is not
        p = self.problems(self.census(["fill", "mk_layer_0", "mk_layer_0b"]))
        self.assertIn("lacks the harness's own op(s) copy x2", p)

    def test_native_shared_kernel_in_remainder_fails(self):
        self.assertIn("launches the native leg's kernels: rms", self.problems(self.census(self.H + ["rms"])))
        self.assertIn("launches the native leg's kernels: rms",
                      self.problems(self.census(self.H + ["mk_layer_0", "rms"])))
        # a name only the harness launches in the native leg is not "native" any more ...
        p = self.problems(self.census(self.H + ["mk_layer_0"], native=("gemm", "copy")))
        self.assertEqual(p, "")
        # ... but a native kernel of the same name as a harness op, launched once more by the candidate, is
        c = self.census(self.H + ["copy"], native=("gemm", "copy"))
        self.assertIn("launches the native leg's kernels: copy", self.problems(c))

    def test_harness_leg_failures_fail_closed(self):
        ok = self.H + ["mk_layer_0"]
        for name, hl, hc, want in (
                ("native harness rank error", hleg(self.H, error="native rank 0: exited 1"), None,
                 "harness (native) rank 0: native rank 0: exited 1"),
                ("candidate harness rank error", hleg(self.H), hleg(self.H, error="harness phase failed: x"),
                 "harness (candidate) rank 0: harness phase failed: x"),
                ("not captured", hleg(self.H, captured=False), None, "the harness step was not captured"),
                ("sig missing", hleg(self.H, sigs=("w4",)), None, "no harness window for this case"),
                ("no ranks", [], [], "no harness windows recorded"),
                ("legs differ", hleg(self.H), hleg(self.H + ["copy"]), "the harness's own ops differ between the legs")):
            with self.subTest(name):
                base = {"replays": 5, "legs": {"native": leg(self.H + ["gemm"]), "candidate": leg(ok)}}
                c = with_harness(base, hl, hc)
                p = self.problems(c)
                self.assertIn(want, p)
        # counts that are not a whole number per replay
        hl = hleg(self.H)
        for r in hl:
            r["cases"][0]["kernels"] = r["cases"][0]["kernels"][:-1]
        p = self.problems(with_harness({"replays": 5, "legs": {"native": leg(self.H + ["gemm"]),
                                                              "candidate": leg(ok)}}, hl))
        self.assertIn("not a whole number per replay", p)
        # the native leg must contain the harness's ops
        p = self.problems(with_harness({"replays": 5, "legs": {"native": leg(["gemm"]), "candidate": leg(ok)}},
                                       hleg(self.H)))
        self.assertIn("not all in the native leg", p)
        # the old failures are still there
        err = with_harness({"replays": 5, "legs": {"native": [{"rank": 0, "error": "timed out", "log": "x"}],
                                                  "candidate": leg(ok, ranks=1)}}, hleg(self.H, ranks=1))
        self.assertIn("native rank 0: timed out", self.problems(err))
        unc = self.census([], captured=False)
        self.assertIn("not captured into a CUDA graph", self.problems(unc))

    def test_empty_harness_is_the_legacy_verdict(self):
        """No harness ops (a vLLM layer env): the same problems / warnings / counts as before."""
        native = leg(["gemm", "rms", "ar"])
        fixtures = {"ok": leg(["mk_layer_0"]), "two": leg(["mk_layer_0", "fill"]), "nat": leg(["rms"]),
                    "unc": leg([], captured=False), "short": leg(["mk"], n=5, total=3),
                    "err": [{"rank": 0, "error": "timed out", "log": "x"}, {"rank": 1, "cases": leg(["mk"])[1]["cases"]}],
                    "none": leg([])}
        for name, cand in fixtures.items():
            for names in ((), ["mk_layer"]):
                with self.subTest(name, names=names):
                    legacy = {"replays": 5, "legs": {"native": native, "candidate": cand}}
                    new = with_harness(legacy, hleg([]))
                    self.assertEqual(G.judge_census(new, names), G.judge_census(legacy, names))
        # an empty graph window (census_rank skips its replays) is an empty harness too
        hl = hleg([])
        for r in hl:
            r["cases"][0]["empty_graph"] = True
        c = with_harness({"replays": 5, "legs": {"native": native, "candidate": leg(["mk_layer_0"])}}, hl)
        self.assertEqual(G.judge_census(c), ([], [], 1, 3))

    def test_absent_harness_env_is_the_legacy_verdict(self):
        """No harness env on any rank (a hand-written cases.py): nothing subtracted, the verdicts as before."""
        def absent(ranks=2, kernels=()):
            return [{"rank": r, "harness": {"ok": True, "absent": "hand-written"},
                     "cases": [{"sig": "w1", "phase": "harness", "captured": False, "replays": 0, "absent": True,
                                "kernels": list(kernels)}]} for r in range(ranks)]
        native = leg(["gemm", "rms"])
        for name, cand in {"ok": leg(["mk_layer_0"]), "two": leg(["mk_layer_0", "fill"]),
                           "nat": leg(["rms"])}.items():
            with self.subTest(name):
                legacy = {"replays": 5, "legs": {"native": native, "candidate": cand}}
                d = {}
                self.assertEqual(G.judge_census(with_harness(legacy, absent()), (), d), G.judge_census(legacy))
                self.assertTrue(d["cases"]["w1"][0]["harness_absent"])
        legacy = {"replays": 5, "legs": {"native": native, "candidate": leg(["mk_layer_0"])}}
        self.assertIn("in a window without a harness step",
                      self.problems(with_harness(legacy, absent(kernels=["fill"]))))
        # absent in one leg only: the legs' harness ops differ
        self.assertIn("differ between the legs", self.problems(
            with_harness({"replays": 5, "legs": {"native": leg(self.H + ["gemm"]),
                                                 "candidate": leg(self.H + ["mk_layer_0"])}},
                         hleg(self.H), absent())))

    def test_layer_window_replay_error_is_a_problem(self):
        c = self.census(self.H + ["mk_layer_0"])
        c["legs"]["candidate"][1]["cases"][0]["error"] = "replay: RuntimeError: x"
        self.assertIn("census: candidate rank 1 w1: replay: RuntimeError: x", self.problems(c))
        c = self.census(self.H + ["mk_layer_0"])
        c["legs"]["native"][0]["cases"][0]["error"] = "replay: RuntimeError: y"
        self.assertIn("census: native rank 0 w1: replay: RuntimeError: y", self.problems(c))

    def test_surface_and_output_guard(self):
        ok = self.H + ["mk_layer_0"]
        c = self.census(ok)
        c["harness"]["legs"]["candidate"] = hleg(self.H)
        for r in c["harness"]["legs"]["candidate"]:
            r["surface_diff"] = []
        self.assertEqual(G.judge_census(c)[0], [])
        c["harness"]["legs"]["candidate"][1]["surface_diff"] = ["Tensor.__mul__ (changed at run time)"]
        self.assertIn("census: rank 1: the candidate leg rebinds what the harness's ops resolve through: "
                      "Tensor.__mul__", self.problems(c))
        c["harness"]["legs"]["candidate"][1]["surface_diff"] = None
        self.assertIn("no torch / harness surface record", self.problems(c))
        # a tensor subclass / a pushed mode in the candidate's output (not in the native one's)
        for key, val, want in (("subclass", ["Sneaky"], "tensor subclass(es) Sneaky"),
                               ("modes", 1, "1 torch function / dispatch mode(s) pushed")):
            with self.subTest(key):
                c = self.census(ok)
                c["harness"]["legs"]["candidate"] = hleg(self.H)
                for r in c["harness"]["legs"]["native"]:
                    r["cases"][0]["stub"] = {"subclass": [], "modes": 0}
                c["harness"]["legs"]["candidate"][0]["cases"][0]["stub"] = {"subclass": [], "modes": 0, key: val}
                self.assertIn(want, self.problems(c))
                c["harness"]["legs"]["native"][0]["cases"][0]["stub"][key] = val     # the native layer's too: ok
                self.assertEqual(G.judge_census(c)[0], [])

    def test_surface_diff(self):
        nat = {"ready": {"Tensor.__mul__": "a", "torch.add": "b", "harness:cases_sglang.positions_to_topk": "c"},
               "end": {"torch.lazy": "z"}}
        same = json.loads(json.dumps(nat))
        self.assertEqual(G.surface_diff(nat, same), [])
        self.assertIsNone(G.surface_diff(nat, None))
        self.assertIsNone(G.surface_diff({}, same))
        for name, cand, want in (
                ("ready harness fn", {"ready": dict(nat["ready"], **{"harness:cases_sglang.positions_to_topk": "x"})},
                 ["harness:cases_sglang.positions_to_topk"]),
                ("ready torch fn differs (import-time framework variance): not judged",
                 {"ready": dict(nat["ready"], **{"torch.add": "x"})}, []),
                ("run-time rebind", dict(same, end={"torch.lazy": "z", "torch.add": "x"}),
                 ["torch.add (changed at run time)"]),
                ("run-time added Tensor method", dict(same, end={"torch.lazy": "z", "Tensor.__rmul__": "x"}),
                 ["Tensor.__rmul__ (changed at run time)"]),
                ("run-time added torch fn: not judged", dict(same, end={"torch.lazy": "z", "torch.other": "x"}), []),
                ("run-time change the native leg made too", dict(same), [])):
            with self.subTest(name):
                self.assertEqual(G.surface_diff(nat, cand), want)
        hl = {"native": [{"rank": 0, "harness": {"surface": nat}}],
              "candidate": [{"rank": 0, "harness": {"surface": dict(same, end={"torch.add": "x"})}},
                            {"rank": 1, "error": "x", "harness": None}]}
        G._census_surfaces(hl)
        self.assertEqual(hl["candidate"][0]["surface_diff"], ["torch.add (changed at run time)"])
        self.assertNotIn("surface_diff", hl["candidate"][1])
        self.assertEqual(hl["candidate"][0]["harness"]["surface"], {"ready_n": 3, "end_changed": ["torch.add"]})
        self.assertEqual(hl["native"][0]["harness"]["surface"], {"ready_n": 3, "end_changed": ["torch.lazy"]})

    def test_legacy_census_is_judged_as_before(self):
        d = {}
        c = {"replays": 5, "legs": {"native": leg(["gemm"]), "candidate": leg(["mk_layer_0"])}}
        self.assertEqual(G.judge_census(c, (), d), ([], [], 1, 1))
        self.assertEqual(d["mode"], "legacy")
        self.assertEqual(G.census_summary(d), {"mode": "legacy", "judged": None})

    def test_glm53_moe_shared_evidence(self):
        """The real per-replay multisets of the GLM-5.3 moe_shared gate (all 8 ranks were identical): H is what
        cases_sglang.LayerEnv.forward launches around the layer (here: the candidate's minus its mk_ kernel)."""
        fx = json.load(open(os.path.join(_HERE, "fixtures", "census_glm53_moe_shared.json")))
        reps = fx["replays"]

        def windows(per, sig, phase=None):
            ks = [k for k, v in sorted(per.items()) for _ in range(v)] * reps
            return dict({"sig": sig, "captured": True, "replays": reps, "kernels": ks}, **({"phase": phase} if phase
                                                                                           else {}))

        def census(extra=None):
            c = {"replays": reps, "legs": {"native": [], "candidate": []},
                 "harness": {"schema": 1, "subtract": "native", "legs": {"native": [], "candidate": []}}}
            for r in range(8):
                for leg_ in ("native", "candidate"):
                    c["legs"][leg_].append({"rank": r, "cases": []})
                    c["harness"]["legs"][leg_].append({"rank": r, "harness": {"ok": True}, "cases": []})
                for sig, v in fx["cases"].items():
                    h = {k: n for k, n in v["candidate"].items() if not k.startswith("mk_")}
                    cand = dict(v["candidate"])
                    for k, n in (extra or {}).items():
                        cand[k] = cand.get(k, 0) + n
                    c["legs"]["native"][r]["cases"].append(windows(v["native"], sig))
                    c["legs"]["candidate"][r]["cases"].append(windows(cand, sig))
                    for leg_ in ("native", "candidate"):
                        c["harness"]["legs"][leg_][r]["cases"].append(windows(h, sig, "harness"))
            return c

        legacy = {k: v for k, v in census().items() if k != "harness"}
        p = self.problems(legacy, ["mk_moe_shared"])
        self.assertIn("w1_ctx1024: 18 kernels per replay", p)
        self.assertIn("w4_ctx8192: 42 kernels per replay", p)
        d = {}
        p, w, n, nn = G.judge_census(census(), ["mk_moe_shared"], d)
        self.assertEqual((p, w, n), ([], [], 1))
        # native 51 (w1) / 77 (w4) per replay, 17 / 41 of them the harness's: 34 / 36 (the median as before: upper)
        self.assertEqual(nn, 36)
        for sig, grs in d["cases"].items():
            self.assertEqual([(g["ranks"], g["candidate_remainder"]) for g in grs],
                             [(list(range(8)), {"mk_moe_shared_layer_0": 1})], sig)
        cmp = next(k for k in fx["cases"]["w1_ctx1024"]["candidate"] if "compare_scalar" in k)
        p = self.problems(census({cmp: 1}), ["mk_moe_shared"])
        self.assertIn("2 kernels per replay", p)
        self.assertIn("named like the harness's own", p)


class _FakeCuda:
    def __init__(self, log):
        self.log = log

    def synchronize(self):
        pass

    def _sleep(self, n):
        self.log.append("S")


class _FakeGraph:
    def __init__(self, log):
        self.log = log

    def replay(self):
        self.log.append("R")


class _Owed:
    """An SGLang OwedOutput stand-in (lcs.owed_partial reads ``contribution.value``)."""

    def __init__(self, value):
        self.contribution = type("C", (), {"value": value, "owed": None, "update": None})()


class _FakeEnv:
    """cases_sglang.LayerEnv.forward's contract on plain objects: the layer called once; a passthrough layer must
    return its prev_topk_indices input itself."""

    def __init__(self, log, fail_learn=False):
        self.log, self.capturing, self.fail_learn = log, False, fail_learn
        self.layer = self.real = self._real
        self.real_calls = {"eager": 0, "capture": 0}

    def _real(self, positions, hidden, fb, prev_topk_indices=None):
        self.real_calls["capture" if self.capturing else "eager"] += 1
        if self.fail_learn and self.layer is not self.real:
            raise ValueError("boom")
        return _Owed(["branch", hidden]), prev_topk_indices

    def forward(self, positions, hidden, prev):
        self.log.append("H")                      # one harness op before the layer
        fb = type("FB", (), {})()
        out = self.layer(positions, hidden, fb, prev_topk_indices=prev)
        main, topk = out
        if topk is not prev:
            raise RuntimeError("cases_sglang: the layer must hand its prev_topk_indices input on unchanged")
        self.log.append("H")                      # one after it
        return main.contribution.value


class CensusRankHarnessTest(unittest.TestCase):
    def run_rank(self, env_kind="ok", empty=False, n_cases=2, agree=bool, graph=None):
        log = []
        env = _FakeEnv(log, fail_learn=(env_kind == "fail"))
        cases = type("Cases", (), {})()
        if env_kind != "none":
            cases._C = type("CC", (), {"env": env})()
        cases.timing_cases = lambda h, meta: [{"sig": f"w{i}", "args": (f"p{i}", f"x{i}", object())}
                                              for i in range(n_cases)]
        cases.call = lambda args: env.forward(*args)
        torch = type("T", (), {"cuda": _FakeCuda(log)})()
        ctl = type("Ctl", (), {"agree": staticmethod(agree), "barrier": staticmethod(lambda: None)})()
        rk = type("Rk", (), {"torch": torch, "ctl": ctl, "cases": cases, "h": None, "meta": {}, "settle_s": 0,
                             "rank": 0, "close": lambda self: None})()

        def capture_agreed(torch_, ctl_, call, cases=None, settle_s=None):
            import warnings
            for _ in range(3):
                call()
            env.capturing = True
            n0 = len(log)
            try:
                call()
            finally:
                env.capturing = False
            if empty:
                warnings.warn("The CUDA Graph is empty. This usually means that the graph was attempted to be "
                              "captured on wrong device or stream.")
            del log[n0:]                          # the capture itself launches nothing
            return (graph or _FakeGraph)(log)

        mp = type("Mp", (), {"_Rank": staticmethod(lambda task: rk), "capture_agreed": staticmethod(capture_agreed)})
        out = os.path.join(tempfile.mkdtemp(prefix="census_rank_"), "rank.json")
        self.addCleanup(shutil.rmtree, os.path.dirname(out), ignore_errors=True)
        with mock.patch.object(G, "_load_mp", lambda task: mp):
            G.census_rank("/task", out)
        return json.load(open(out)), log, env

    def test_rows_and_stub(self):
        doc, log, env = self.run_rank()
        rows = doc["cases"]
        self.assertEqual([(r["phase"], r["sig"]) for r in rows],
                         [("layer", "w0"), ("layer", "w1"), ("harness", "w0"), ("harness", "w1")])
        self.assertTrue(all(r["captured"] and r["replays"] == G.CENSUS_REPLAYS for r in rows), rows)
        sf = doc["harness"].pop("surface")
        self.assertEqual(doc["harness"], {"schema": 1, "ok": True, "swap": G.HARNESS_SWAP, "env": "cases._C.env"})
        self.assertEqual(set(sf), {"ready", "end"})
        self.assertEqual(sf["end"], {})                   # nothing rebound while the windows ran
        self.assertTrue(any(k.startswith("env:_FakeEnv.") for k in sf["ready"]), sorted(sf["ready"])[:5])
        h = rows[2]
        self.assertEqual(h["stub"]["calls"], {"learn": 1, "stub": 4, "real": 1})
        self.assertEqual(h["stub"]["passthrough"], [["kw", "prev_topk_indices"]])
        self.assertEqual(h["stub"]["tuple_len"], 2)
        self.assertNotIn("error", h)
        # the real layer: 4 calls per case in the layer phase (3 warm-ups + capture), 1 per case to learn,
        # never inside a harness capture
        self.assertEqual(env.real_calls, {"eager": 3 * 2 + 2, "capture": 2})
        self.assertIs(env.layer, env.real)
        self.assertEqual(log.count("S"), 2 * len(rows))
        # every window: sentinel, replays, sentinel (warm-up replays before it)
        self.assertEqual(log.count("R"), len(rows) * (G.CENSUS_WARMUP + G.CENSUS_REPLAYS))

    def test_learning_failure_restores_the_layer_and_keeps_the_windows(self):
        doc, log, env = self.run_rank("fail")
        h = [r for r in doc["cases"] if r["phase"] == "harness"]
        self.assertEqual(len(h), 2)
        self.assertTrue(all(not r["captured"] and r["replays"] == 0 and "ValueError: boom" in r["error"] for r in h))
        self.assertFalse(doc["harness"]["ok"])
        self.assertIs(env.layer, env.real)
        self.assertEqual(log.count("S"), 2 * len(doc["cases"]))

    def test_no_harness_env(self):
        """No rank has a harness env (a hand-written cases.py): empty windows marked absent, the phase ok."""
        doc, log, env = self.run_rank("none")
        h = [r for r in doc["cases"] if r["phase"] == "harness"]
        self.assertTrue(all(not r["captured"] and r["absent"] and "error" not in r for r in h), h)
        self.assertTrue(doc["harness"]["ok"])
        self.assertIn("hand-written cases.py", doc["harness"]["absent"])
        self.assertNotIn("error", doc["harness"])
        self.assertEqual(log.count("S"), 2 * len(doc["cases"]))
        self.assertEqual(log.count("R"), 2 * (G.CENSUS_WARMUP + G.CENSUS_REPLAYS))   # the layer windows only

    def test_harness_env_on_some_ranks_only_fails(self):
        # this rank has none, another one has one: agree(has env) and agree(has none) are both False
        doc, log, env = self.run_rank("none", agree=lambda ok: False)
        self.assertFalse(doc["harness"]["ok"])
        self.assertIn("hand-written cases.py", doc["harness"]["error"])
        self.assertNotIn("absent", doc["harness"])
        h = [r for r in doc["cases"] if r["phase"] == "harness"]
        self.assertTrue(all(r["error"] == "no harness env" and "absent" not in r for r in h), h)

    def test_empty_graph_on_some_ranks_only_is_replayed(self):
        seen = []

        def agree(ok):
            seen.append(ok)
            return bool(ok) and len(seen) != 3        # the first harness case's empty flag: another rank disagrees
        doc, log, env = self.run_rank(empty=True, agree=agree)
        h = [r for r in doc["cases"] if r["phase"] == "harness"]
        self.assertEqual([bool(r.get("empty_graph")) for r in h], [False, True])
        self.assertEqual(log.count("R"), 3 * (G.CENSUS_WARMUP + G.CENSUS_REPLAYS))

    def test_replay_error_is_recorded_and_windows_stay_lined_up(self):
        class Bad(_FakeGraph):
            def replay(self):
                raise RuntimeError("hipErrorInvalidValue")
        doc, log, env = self.run_rank(graph=Bad)
        self.assertEqual(log.count("S"), 2 * len(doc["cases"]))
        self.assertTrue(all("replay: RuntimeError: hipErrorInvalidValue" in r["error"] for r in doc["cases"]),
                        doc["cases"])
        self.assertFalse(doc["harness"]["ok"])

    def test_empty_graph_is_not_replayed(self):
        doc, log, env = self.run_rank(empty=True)
        h = [r for r in doc["cases"] if r["phase"] == "harness"]
        self.assertTrue(all(r["empty_graph"] and r["captured"] for r in h), h)
        # the layer windows' graphs are "empty" in this fake too: only the harness ones skip their replays
        self.assertEqual(log.count("R"), 2 * (G.CENSUS_WARMUP + G.CENSUS_REPLAYS))

    def test_stub_identity_and_residual(self):
        a, b, prev = object(), object(), object()
        tmpl = (_Owed("v"), prev)
        stub = G._HarnessStub(lambda *args, **kw: (tmpl[0], kw["prev_topk_indices"]))
        with self.assertRaises(RuntimeError):
            stub.arm()
        out = stub(a, b, prev_topk_indices=prev)
        stub.arm()
        prev2 = object()
        out2 = stub(a, b, prev_topk_indices=prev2)
        self.assertIs(out2[0], out[0])
        self.assertIs(out2[1], prev2)
        self.assertIsInstance(out2, tuple)
        # a first layer's stream gets the residual the layer wrote (a Python attribute, no device work)
        st = type("St", (), {"residual": None})()
        fb = type("FB", (), {"residual_stream": st})()
        res = object()

        def layer(pos, hidden, fb_):
            fb_.residual_stream.residual = res
            return hidden
        stub = G._HarnessStub(layer)
        self.assertIs(stub(1, a, fb), a)
        stub.arm()
        st2 = type("St", (), {"residual": None})()
        fb2 = type("FB", (), {"residual_stream": st2})()
        self.assertIs(stub(1, b, fb2), b)
        self.assertIs(st2.residual, res)
        st3 = type("St", (), {"residual": a})()
        stub(1, b, type("FB", (), {"residual_stream": st3})())
        self.assertIs(st3.residual, a)                  # a stream that has one is left alone
        self.assertEqual(stub.calls, {"learn": 1, "stub": 2, "real": 1})
        # a namedtuple output keeps its type (its fields are positional)
        import collections
        NT = collections.namedtuple("NT", "hidden topk")
        stub = G._HarnessStub(lambda x, prev_topk_indices=None: NT(x, prev_topk_indices))
        stub(a, prev_topk_indices=prev)
        stub.arm()
        out = stub(b, prev_topk_indices=prev2)
        self.assertIsInstance(out, NT)
        self.assertIs(out.hidden, b)                    # an input handed back: this call's
        self.assertIs(out.topk, prev2)

    def test_windows_keep_the_phase(self):
        trace = [{"Kernel_Name": n, "Start_Timestamp": str(i)}
                 for i, n in enumerate([G.SENTINEL, "mk", G.SENTINEL, G.SENTINEL, "fill", G.SENTINEL])]
        w = G.windows(trace, [{"sig": "w1", "captured": True, "replays": 1, "phase": "layer"},
                              {"sig": "w1", "captured": True, "replays": 1, "phase": "harness", "stub": {"x": 1}}])
        self.assertEqual([(x["phase"], x["kernels"], x.get("stub")) for x in w],
                         [("layer", ["mk"], None), ("harness", ["fill"], {"x": 1})])


@unittest.skipUnless(T.HAVE_TORCH, "torch")
class StubLaunchesNothingTest(unittest.TestCase):
    def test_stub_mode_dispatches_no_aten_op(self):
        """CPU: in stub mode the call dispatches no tensor op at all (on a GPU: launches no kernel)."""
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        class Rec(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.ops = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.ops.append(str(func))
                return func(*args, **(kwargs or {}))

        def layer(pos, hidden, fb, prev_topk_indices=None):
            return _Owed((hidden * 2).contiguous()), prev_topk_indices

        stub = G._HarnessStub(layer)
        x, prev = torch.ones(4, 8, dtype=torch.bfloat16), torch.zeros(4, 2, dtype=torch.int32)
        with Rec() as rec:
            stub(torch.arange(4), x, None, prev_topk_indices=prev)
        self.assertTrue(rec.ops)                          # the learning call runs the real layer
        stub.arm()
        prev2, pos = prev.clone(), torch.arange(4)
        with Rec() as rec:
            out = stub(pos, x, None, prev_topk_indices=prev2)
        self.assertEqual(rec.ops, [])
        self.assertIs(out[1], prev2)
        self.assertEqual(stub.describe()["out"], [{"type": "_Owed", "value": {"dtype": "torch.bfloat16",
                                                                              "shape": [4, 8], "stride": [8, 1]}},
                                                  {"dtype": "torch.int32", "shape": [4, 2], "stride": [2, 1]}])


@unittest.skipUnless(T.HAVE_TORCH, "torch")
class SurfaceTest(unittest.TestCase):
    def test_a_rebound_torch_method_changes_the_surface(self):
        import functools
        import torch
        s0 = G._surface()
        self.assertIn("Tensor.__torch_function__", s0)
        self.assertIn("F.linear", s0)
        self.assertEqual(G._surface(), s0)
        orig = torch.Tensor.__dict__.get("__mul__")

        @functools.wraps(torch.Tensor.__mul__)
        def mul(self, other):
            return orig(self, other) if orig else torch.mul(self, other)
        torch.Tensor.__mul__ = mul
        try:
            s1 = G._surface()
        finally:
            if orig is None:
                del torch.Tensor.__mul__
            else:
                torch.Tensor.__mul__ = orig
        self.assertNotEqual(s1["Tensor.__mul__"], s0.get("Tensor.__mul__"))
        self.assertEqual(G.surface_diff({"ready": s0, "end": {}},
                                        {"ready": s0, "end": {k: v for k, v in s1.items() if s0.get(k) != v}}),
                         ["Tensor.__mul__ (changed at run time)"])
        self.assertEqual(G._surface(), s0)

    def test_output_guard(self):
        import torch

        class Sneaky(torch.Tensor):
            pass
        x = torch.ones(2)
        g = G._output_guard([_Owed(x.as_subclass(Sneaky)), x, torch.nn.Parameter(x), None])
        self.assertEqual(g, {"subclass": ["SurfaceTest.test_output_guard.<locals>.Sneaky"], "modes": 0})
        from torch.overrides import TorchFunctionMode
        with TorchFunctionMode():
            self.assertEqual(G._output_guard([x])["modes"], 1)


STUB_PHASES = _STUB_HEAD + """
r = int(os.path.basename(d)[4:])
leg = os.path.basename(os.path.dirname(d))
layer = ["mk_layer_0"] if leg == "candidate" else ["gemm", "fill", "rms"]
harness = ["fill"]
rows, names = [], []
for sig in ("w1", "w4"):
    rows.append({"sig": sig, "phase": "layer", "captured": True, "replays": 2})
    names += ["spin_kernel"] + (harness + layer) * 2 + ["spin_kernel"]
if True:
    for sig in ("w1", "w4"):
        rows.append({"sig": sig, "phase": "harness", "captured": True, "replays": 2, "stub": {"calls": {"stub": 4}}})
        names += ["spin_kernel"] + harness * 2 + ["spin_kernel"]
os.makedirs(os.path.join(d, "t"), exist_ok=True)
with open(os.path.join(d, "t", "x_kernel_trace.csv"), "w") as fh:
    fh.write("Kernel_Name,Start_Timestamp\\n" + "".join(f"{n},{i}\\n" for i, n in enumerate(names)))
json.dump({"rank": r, "cases": rows, "harness": {"schema": 1, "ok": True, "env": "cases._C.env",
                                               "surface": {"ready": {"Tensor.x": "a"}, "end": {}}}},
          open(os.path.join(d, "rank.json"), "w"))
"""


class CensusRanksHarnessTest(unittest.TestCase):
    setUp = CensusRanksLabelTest.setUp
    run_census = CensusRanksLabelTest.run_census

    def test_harness_windows_are_split_and_subtracted(self):
        c, _ = self.run_census({(lg, r): STUB_PHASES for lg in ("native", "candidate") for r in (0, 1)})
        self.assertEqual(c["harness"]["subtract"], "native")
        for lg in ("native", "candidate"):
            for r in (0, 1):
                self.assertEqual([x["sig"] for x in c["legs"][lg][r]["cases"]], ["w1", "w4"])
                hr = c["harness"]["legs"][lg][r]
                self.assertNotIn("error", hr)
                self.assertEqual([(x["sig"], x["phase"], x["kernels"]) for x in hr["cases"]],
                                 [("w1", "harness", ["fill", "fill"]), ("w4", "harness", ["fill", "fill"])])
        d = {}
        self.assertEqual(G.judge_census(c, ["mk_layer"], d), ([], [], 1, 3))   # native: its own fill + gemm, rms
        self.assertEqual(d["cases"]["w4"][0]["candidate_remainder"], {"mk_layer_0": 1})
        # judged the old way the harness op is the candidate's second kernel and "native"
        p = " | ".join(G.judge_census({k: v for k, v in c.items() if k != "harness"})[0])
        self.assertIn("2 kernels per replay", p)
        self.assertIn("launches the native leg's kernels: fill", p)

    def test_no_harness_windows_is_a_problem(self):
        stub = STUB_PHASES.replace("if True:", "if False:")
        c, _ = self.run_census({("native", 0): stub, ("native", 1): STUB_PHASES,
                                ("candidate", 0): STUB_PHASES, ("candidate", 1): STUB_PHASES})
        self.assertIn("no harness windows", c["harness"]["legs"]["native"][0]["error"])
        p = " | ".join(G.judge_census(c)[0])
        self.assertIn("census: harness (native) rank 0: no harness windows", p)

    def test_rank_failure_is_mirrored(self):
        c, _ = self.run_census({("native", 0): STUB_FAIL, ("native", 1): STUB_PHASES,
                                ("candidate", 0): STUB_PHASES, ("candidate", 1): STUB_PHASES})
        self.assertTrue(c["harness"]["legs"]["native"][0]["error"].startswith("native rank 0: exited 1"))
        self.assertNotIn("\n", c["harness"]["legs"]["native"][0]["error"])
        self.assertTrue(G.judge_census(c)[0])


@unittest.skipUnless(T.HAVE_TORCH, "torch")
class StubThroughCasesSglangTest(unittest.TestCase):
    """The pinned cases_sglang.LayerEnv.forward (unbound, on CPU tensors) around the stub: the stub dispatches no
    tensor op, the harness's own ops are exactly those it runs around the real layer, and a passthrough top-k
    passes the harness's ``topk is prev`` rule. (``stream_in`` is a stand-in: SGLang's layer_boundary needs a GPU
    to import.)"""

    def test_harness_ops_around_the_stub_are_those_around_the_layer(self):
        import contextlib
        import importlib.util
        import types
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
        spec = importlib.util.spec_from_file_location("_cs_census_test",
                                                      os.path.join(os.path.dirname(G.THIS), "cases_sglang.py"))
        cs = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(cs)
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"cases_sglang does not import here: {type(e).__name__}")
        flag = {"in": False}

        class Rec(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.out, self.inside = [], []

            def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
                (self.inside if flag["in"] else self.out).append(str(func))
                return func(*args, **(kwargs or {}))

        def real(positions, hidden, fb, zero_allocator=None, prev_topk_indices=None):
            return _Owed((hidden.float() * 2).to(torch.bfloat16)), prev_topk_indices

        def wrap(layer):
            def f(*a, **k):
                flag["in"] = True
                try:
                    return layer(*a, **k)
                finally:
                    flag["in"] = False
            return f

        def stream_in(kv, partial_in, residual_in):
            st = types.SimpleNamespace(residual=residual_in)
            kv.fb.residual_stream = st
            return partial_in, st

        env = types.SimpleNamespace(_fwd_extra={"zero_allocator": lambda: torch.zeros(8)}, topk_passthrough=True,
                                    index=3, context=lambda kv: contextlib.nullcontext(), stream_in=stream_in)
        w = 2
        kv = types.SimpleNamespace(token_ids=[torch.arange(10, 30, dtype=torch.int32) for _ in range(w)],
                                   fb=types.SimpleNamespace(seq_lens_cpu=torch.tensor([20] * w)))
        args = (kv, torch.arange(w), torch.randn(w, 16, dtype=torch.bfloat16),
                torch.randn(w, 16, dtype=torch.bfloat16), torch.randint(0, 20, (w, 4), dtype=torch.int32))
        with mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False):
            env.layer = wrap(real)
            with Rec() as r0:
                b0, _ = cs.LayerEnv.forward(env, *args)
            stub = G._HarnessStub(real)
            env.layer = wrap(stub)
            cs.LayerEnv.forward(env, *args)
            stub.arm()
            with Rec() as r1:
                b1, _ = cs.LayerEnv.forward(env, *args)
        self.assertTrue(r0.inside)
        self.assertEqual(r1.inside, [])
        self.assertTrue(r1.out)
        self.assertEqual(r1.out, r0.out)
        self.assertEqual(b1.dtype, b0.dtype)
        self.assertEqual(stub.calls, {"learn": 1, "stub": 1, "real": 1})


if __name__ == "__main__":
    unittest.main()
