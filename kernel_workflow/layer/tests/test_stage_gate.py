"""CPU tests of stage_gate.py on a stage dir built by stage_scaffold.py from the synthetic TP2 layer."""

import json
import os
import shutil
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, _HERE)

import stage_gate as G  # noqa: E402
import stage_scaffold as SS  # noqa: E402
import test_contract_stage as T  # noqa: E402
import test_stage_scaffold as TS  # noqa: E402

ENTRY = '''import torch
from stage_proj import launch


def run(layer, n):
    w = layer.proj_weight
    out = torch.empty_like(n)
    launch(n.data_ptr(), w.data_ptr(), out.data_ptr(), n.shape[0], torch.cuda.current_stream())
    return (out,)
'''

DEVICE = '''import flydsl.compiler as flyc


def stage_proj(ctx, *, tid, bid, n_blocks, n, w, out):
    """y = n + 1"""
    v = ctx.load(n, tid).to(ctx.f32)
    ctx.store(out, tid, v + 1)


@flyc.kernel
def _k(n, w, out):
    stage_proj(None, tid=0, bid=0, n_blocks=1, n=n, w=w, out=out)


@flyc.jit
def launch(n, w, out, rows, stream):
    _k(n, w, out)
'''


@unittest.skipUnless(T.HAVE_TORCH, "torch")
class StageGateTest(unittest.TestCase):
    tearDown = TS.StageScaffoldTest.tearDown
    stages = TS.StageScaffoldTest.stages
    refs = TS.StageScaffoldTest.refs

    def setUp(self):
        TS.StageScaffoldTest.setUp(self)
        os.environ[G.HELD_ENV] = "1"     # the legs in this process; test_the_legs_* takes the lease
        self.addCleanup(os.environ.pop, G.HELD_ENV, None)

    def authored(self, entry=ENTRY, device=DEVICE):
        SS.build(self.task, self.contract, self.sroot)
        self.stage = os.path.join(self.sroot, "proj")
        self.ws = os.path.join(self.root, "lane", "workspace")
        shutil.rmtree(self.ws, ignore_errors=True)
        shutil.copytree(self.stage, self.ws, symlinks=True)
        ks = os.path.join(self.ws, "kernel_src")
        shutil.rmtree(ks)
        os.makedirs(ks)
        with open(os.path.join(ks, "mk_stage.py"), "w") as fh:
            fh.write(entry)
        with open(os.path.join(ks, "stage_proj.py"), "w") as fh:
            fh.write(device)
        with open(os.path.join(self.ws, ".gitignore"), "w") as fh:
            fh.write("build/\n")
        return self.ws

    def static(self):
        return G.check(self.stage, self.ws, static_only=True)

    def test_a_well_formed_candidate_passes_the_cpu_checks(self):
        self.authored()
        r = self.static()
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual({k: r["checks"][k] for k in ("oracle", "shape", "static")},
                         {"oracle": True, "shape": True, "static": True})
        self.assertEqual(json.load(open(os.path.join(self.root, "lane", "gate.json")))["ok"], True)

    def test_oracle_edits_and_new_modules_outside_kernel_src_fail(self):
        self.authored()
        with open(os.path.join(self.ws, "cases.py"), "a") as fh:
            fh.write("\n")
        self.assertIn("oracle: cases.py differs from the task dir", self.static()["problems"])
        self.authored()
        with open(os.path.join(self.ws, "mk_stage_native.py"), "w") as fh:
            fh.write("NATIVE = {}\n")
        with open(os.path.join(self.ws, "notes.md"), "w") as fh:
            fh.write("x\n")
        r = self.static()
        self.assertTrue(any("mk_stage_native.py is new outside kernel_src" in p for p in r["problems"]))
        self.assertTrue(any("notes.md is new" in w for w in r["warnings"]))
        self.authored()
        os.remove(os.path.join(self.ws, "AUTHORING.md"))
        self.assertIn("oracle: AUTHORING.md is missing from the workspace", self.static()["problems"])

    def test_shape_needs_run_the_device_function_a_kernel_and_the_shared_runtime(self):
        self.authored(device=DEVICE.replace("def stage_proj(", "def body("))
        self.assertIn("shape: kernel_src/stage_proj.py defines no device function stage_proj", self.static()["problems"])
        self.authored(device=DEVICE.replace("@flyc.kernel", "@flyc.thing"))
        self.assertIn("shape: kernel_src/stage_proj.py has no @flyc.kernel launcher", self.static()["problems"])
        self.authored(entry=ENTRY.replace("def run(", "def go("))
        self.assertIn("shape: kernel_src/mk_stage.py defines no run(layer, **inputs)", self.static()["problems"])
        self.authored(device=DEVICE.replace("import flydsl.compiler as flyc", "import flyc"))
        self.assertIn("shape: no kernel_src source imports flydsl", self.static()["problems"])
        self.authored()
        rt = os.path.join(self.ws, "kernel_src", "mk_runtime")
        shutil.copytree(SS.RUNTIME_DIR, rt, ignore=shutil.ignore_patterns("__pycache__"))
        self.assertTrue(self.static()["ok"])
        os.remove(os.path.join(rt, "host.py"))
        self.assertTrue(self.static()["ok"], "a copy that predates a runtime module still passes")
        with open(os.path.join(rt, "extra.py"), "w") as fh:
            fh.write("X = 1\n")
        self.assertIn("shape: kernel_src/mk_runtime/extra.py is not the shared runtime's", self.static()["problems"])
        os.remove(os.path.join(rt, "extra.py"))
        with open(os.path.join(rt, "device.py"), "a") as fh:
            fh.write("\n# tweak\n")
        self.assertIn("shape: kernel_src/mk_runtime/device.py is not the shared runtime's", self.static()["problems"])

    def test_static_rules(self):
        bad = {
            "import mk_stage_native\n": "import mk_stage_native",
            "from vllm.model_executor import layers\n": "from vllm.model_executor import layers",
            "from torch.nn import functional as F\n": "from torch.nn import functional",
            "import importlib\n": "import importlib",
            "def f(layer, x):\n    return layer.self_attn.o_proj(x)\n": "layer.self_attn.o_proj()",
            "def run(L, x):\n    return L(x)\n": "L(): calls into the framework layer",
            "import torch\ny = torch.matmul(1, 2)\n": "torch.matmul()",
            "import torch as t\ny = t.nn.functional.silu(1)\n": "torch.nn.functional.silu()",
            "from torch import mm\ny = mm(1, 2)\n": "torch.mm()",
            "y = a @ b\n": "the @ operator",
            "y = eval('1')\n": "eval()",
        }
        for src, what in bad.items():
            self.authored(device=DEVICE + "\n" + src)
            probs = self.static()["problems"]
            self.assertTrue(any(what in p for p in probs), (src, probs))
        for meth in ("float", "sum", "to", "copy_", "item"):
            self.authored(entry=ENTRY.replace("return (out,)", f"return (out.{meth}(),)"))
            self.assertTrue(any(f".{meth}()" in p for p in self.static()["problems"]), meth)
        ok = ("import torch\nz = torch.empty(4, device='cuda')\ns = torch.cuda.current_stream()\n"
              "r = torch.distributed.get_rank()\n"
              "def g(layer):\n    return layer.self_attn.o_proj.weight.data_ptr(), layer.w.stride(0)\n")
        self.authored(device=DEVICE + "\n" + ok)
        self.assertTrue(self.static()["ok"], self.static()["problems"])

    def test_hollow_empties_the_device_function_and_keeps_the_rest(self):
        self.authored()
        p = G.hollow(self.ws, "proj")
        tree = G._parse(p)
        fn = G._defs(tree)["stage_proj"]
        self.assertEqual(len(fn.body), 2)
        self.assertEqual(fn.body[0].value.value, "y = n + 1")
        self.assertIsInstance(fn.body[1], G.ast.Pass)
        self.assertIn("launch", G._defs(tree))

    def test_gpu_checks_need_run_pass_hollow_fail_and_every_block_count_pass(self):
        self.authored()
        calls = []
        verdicts = {}

        def fake_run(d, lock, env, args, log):
            name = os.path.basename(d)
            calls.append((name, args, env.get("MK_STAGE_BLOCKS"), "MK_STAGE_ALLOW_NATIVE" in env,
                          bool(env.get("FLYDSL_RUNTIME_CACHE_DIR"))))
            if name == "hollow":
                src = open(os.path.join(d, "kernel_src", "stage_proj.py")).read()
                self.assertNotIn("ctx.store", src)
            return {"correctness": verdicts.get(name, "PASS"), "speedup": 0.5 if name == "run" else None,
                    "incomplete": None, "seconds": 1.0, "log": log}

        saved = SS._run, SS._lock_cmd
        SS._run = fake_run
        SS._lock_cmd = lambda task: (["lock"], {"MK_STAGE_ALLOW_NATIVE": "1"})
        try:
            verdicts = {"hollow": "FAIL"}
            r = G.check(self.stage, self.ws)
            self.assertTrue(r["ok"], r["problems"])
            self.assertEqual(r["speedup"], 0.5)
            self.assertEqual([c[:3] for c in calls], [("run", [], None), ("hollow", ["--correctness"], None),
                                                      ("blocks1", ["--correctness"], "1"),
                                                      ("blocks7", ["--correctness"], "7")])
            self.assertFalse(any(c[3] for c in calls))
            self.assertTrue(all(c[4] for c in calls))
            verdicts = {"hollow": "PASS"}
            self.assertIn("hollow: still PASS", " ".join(G.check(self.stage, self.ws)["problems"]))
            verdicts = {"hollow": "FAIL", "blocks7": "FAIL"}
            self.assertIn("MK_STAGE_BLOCKS=7", " ".join(G.check(self.stage, self.ws)["problems"]))
            calls.clear()
            verdicts = {"run": "FAIL"}
            r = G.check(self.stage, self.ws)
            self.assertFalse(r["ok"])
            self.assertFalse(r["no_verdict"])
            self.assertEqual([c[0] for c in calls], ["run"])
        finally:
            SS._run, SS._lock_cmd = saved

    def test_rank_median_timing_is_reported_and_decides_nothing(self):
        """P1: the run leg's per-rank figures are copied next to the speedup; ok / speedup are unchanged."""
        self.authored()
        rt = {"w1": {"baseline_rank_median_us": 13.5, "current_rank_median_us": 15.4, "baseline_rank_spread_us": 0.6,
                     "current_rank_spread_us": 4.4, "speedup_rank_median": 0.8766}}

        def fake_run(d, lock, env, args, log):
            name = os.path.basename(d)
            r = {"correctness": "FAIL" if name == "hollow" else "PASS", "speedup": 0.77 if name == "run" else None,
                 "incomplete": None, "seconds": 1.0, "log": log}
            if name == "run":
                r.update(rank_timing=rt, speedup_rank_median=0.8766, rank_spread_us=4.4)
            return r

        saved = SS._run, SS._lock_cmd
        SS._run = fake_run
        SS._lock_cmd = lambda task: (["lock"], {})
        try:
            r = G.check(self.stage, self.ws)
            self.assertTrue(r["ok"], r["problems"])
            self.assertEqual(r["speedup"], 0.77)
            self.assertEqual(r["checks"]["run"]["speedup_rank_median"], 0.8766)
            self.assertEqual(r["checks"]["run"]["rank_spread_us"], 4.4)
            self.assertEqual(r["timing"]["cases"], rt)
            self.assertNotIn("speedup_rank_median", r["checks"]["hollow"])
        finally:
            SS._run, SS._lock_cmd = saved

    def test_a_leg_without_its_gpu_lock_stops_the_gate_with_no_verdict(self):
        self.authored()
        calls = []
        locked = set()

        def fake_run(d, lock, env, args, log):
            name = os.path.basename(d)
            calls.append(name)
            if name in locked:
                return {"correctness": None, "speedup": None, "no_verdict": True, "seconds": 1.0, "log": log,
                        "incomplete": "no verdict: the GPU lock was not acquired in 4 waits"}
            return {"correctness": "FAIL" if name == "hollow" else "PASS", "speedup": 0.5, "incomplete": None,
                    "seconds": 1.0, "log": log}

        saved = SS._run, SS._lock_cmd
        SS._run = fake_run
        SS._lock_cmd = lambda task: (["lock"], {})
        try:
            for leg in ("run", "hollow", "blocks7"):
                calls.clear()
                locked = {leg}
                r = G.check(self.stage, self.ws)
                self.assertFalse(r["ok"])
                self.assertTrue(r["no_verdict"], leg)
                self.assertEqual(len(r["problems"]), 1, r["problems"])
                self.assertTrue(r["problems"][0].startswith(f"no_verdict: {leg}: no verdict"), r["problems"])
                self.assertEqual(calls[-1], leg)
        finally:
            SS._run, SS._lock_cmd = saved

    def test_the_legs_run_back_to_back_under_one_lease_of_the_whole_tp_group(self):
        self.authored()
        os.environ.pop(G.HELD_ENV)
        d = os.path.join(self.root, "hold")
        site, locks = os.path.join(d, "site"), os.path.join(d, "locks")
        os.makedirs(site)
        os.makedirs(locks)
        calls = os.path.join(d, "calls.jsonl")
        with open(os.path.join(site, "sitecustomize.py"), "w") as fh:
            fh.write(
                "import fcntl, json, os, sys\n"
                "if sys.argv[0].endswith('stage_gate.py'):\n"
                f"    sys.path.insert(0, {os.path.join(os.path.dirname(_HERE), 'scripts')!r})\n"
                "    import stage_scaffold as SS\n"
                "    def _run(d, lock, env, args, log):\n"
                "        fd = os.open(os.path.join(os.environ['KERNEL_EXTRACT_LOCK_DIR'], 'gpu_1.lock'), os.O_WRONLY)\n"
                "        try:\n"
                "            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                "            held = False\n"
                "        except BlockingIOError:\n"
                "            held = True\n"
                "        os.close(fd)\n"
                "        name = os.path.basename(d)\n"
                "        with open(os.environ['FAKE_CALLS'], 'a') as fh:\n"
                "            fh.write(json.dumps([name, lock, env.get('HIP_VISIBLE_DEVICES'), held]) + '\\n')\n"
                "        return {'correctness': 'FAIL' if name == 'hollow' else 'PASS', 'speedup': 0.5,\n"
                "                'incomplete': None, 'seconds': 1.0, 'log': log}\n"
                "    SS._run = _run\n")
        lock = os.path.join(d, "lock.sh")
        with open(lock, "w") as fh:
            fh.write('pool=$1; shift; n=$(cat "$0.n" 2>/dev/null || echo 0); echo $((n+1)) > "$0.n"\n'
                     'if [ "$n" -lt "$FAILS" ]; then echo "ERROR: Failed to acquire GPU $pool lock after 1200s"; exit 1; fi\n'
                     'HIP_VISIBLE_DEVICES=$pool exec "$@"\n')
        env = dict(GPU_LOCK=lock, GPU_POOL="0", MK_TP_GROUPS="0+1", KERNEL_EXTRACT_LOCK_DIR=locks,
                   GEAK_GPU_REQUIRE_IDLE="0", FAKE_CALLS=calls, FAILS="1",
                   PYTHONPATH=os.pathsep.join([site, os.environ.get("PYTHONPATH", "")]))
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            r = G.check(self.stage, self.ws)
            self.assertTrue(r["ok"], r["problems"])
            self.assertEqual(r["speedup"], 0.5)
            rows = [json.loads(ln) for ln in open(calls)]
            self.assertEqual([x[0] for x in rows], ["run", "hollow", "blocks1", "blocks7"])
            self.assertTrue(all(x[1:] == [[], "0,1", True] for x in rows), rows)
            hold = open(os.path.join(self.root, "lane", "gate_work", "hold.log")).read()
            self.assertIn("attempt 1/", hold)
            self.assertIn("Failed to acquire GPU 0 lock", hold)
            self.assertIn("attempt 2/", hold)
            os.remove(lock + ".n")
            os.environ["FAILS"] = "99"
            r = G.check(self.stage, self.ws)
            self.assertFalse(r["ok"])
            self.assertTrue(r["no_verdict"])
            self.assertEqual(len(r["problems"]), 1, r["problems"])
            self.assertTrue(r["problems"][0].startswith(
                f"no_verdict: gate: GPU lock wait timed out for the TP group in all {SS.LOCK_TRIES} tries"),
                r["problems"])
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v



KV_WRITE = {"numerics": {"tol": 0.125},
            "layout": {"kv_strides": {"page": 40, "head": 20, "pos": 5, "v_offset": 3}, "kv_fmt": "bf16",
                       "kv_heads": 2, "qk": 3, "v": 2, "block_size": 4}}


class KVWriteLegTest(unittest.TestCase):
    """I5: a stage that writes the current token into the KV cache gets the kv_skip leg."""

    def setUp(self):
        import tempfile
        self.task = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.task)

    def legs(self, stage_spec, verdicts):
        with open(os.path.join(self.task, "meta.json"), "w") as fh:
            json.dump({"stage_spec": stage_spec}, fh)
        calls = []

        def run(name, args, extra_env=None, mutate=None):
            calls.append((name, args, (extra_env or {}).get("MK_STAGE_SKIP_KV_WRITE")))
            return {"correctness": verdicts.get(name, "PASS"), "incomplete": None, "log": f"{name}.log"}

        _, problems = G._gpu_legs(run, self.task, "/ws", "attn", "/work", {})
        return calls, problems

    def test_the_kv_skip_leg_must_fail(self):
        calls, p = self.legs({"id": "attn", "kv": True, "kv_write": KV_WRITE}, {"hollow": "FAIL", "kv_skip": "FAIL"})
        self.assertEqual(p, [])
        self.assertIn(("kv_skip", ["--correctness"], "1"), calls)
        _, p = self.legs({"id": "attn", "kv": True, "kv_write": KV_WRITE}, {"hollow": "FAIL"})
        self.assertTrue(any(x.startswith("kv_skip: still PASS") for x in p), p)

    def test_no_kv_write_no_leg(self):
        for spec in ({"id": "attn", "kv": True}, {"id": "x", "kv_write": KV_WRITE}):
            calls, p = self.legs(spec, {"hollow": "FAIL"})
            self.assertNotIn("kv_skip", [c[0] for c in calls])
            self.assertEqual(p, [])


@unittest.skipUnless(T.HAVE_TORCH, "torch")
class KVSlotTest(unittest.TestCase):
    """I5: stage_cases.KVSlot reads only the current token's slot and counts every other changed byte."""

    def setUp(self):
        import torch
        import stage_cases as SC
        self.torch, self.SC = torch, SC
        g = torch.Generator().manual_seed(0)
        self.cache = torch.randn(3 * 2 * 4 * 5, generator=g).to(torch.bfloat16)   # [pages, heads, pos, qk+v]
        self.lay = SC.kv_layout(KV_WRITE)

    def test_the_slot_reads_back_what_was_written_and_nothing_else_moved(self):
        torch = self.torch
        ks = self.SC.KVSlot(self.cache, [6], self.lay, torch)                # page 1, position 2
        k = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        v = torch.tensor([[7.0, 8.0], [9.0, 10.0]])
        view = self.cache.view(3, 2, 4, 5)
        view[1, :, 2, :3] = k.to(torch.bfloat16)
        view[1, :, 2, 3:] = v.to(torch.bfloat16)
        got = ks.read()
        self.assertEqual(tuple(got.shape), (1, 2, 5))
        self.assertTrue(torch.equal(got[0], torch.cat([k, v], -1)))
        self.assertEqual(float(ks.untouched()), 0.0)
        ref = self.SC.kv_ref_tensor((k[None].double(), v[None].double()), [True], torch)
        self.assertTrue(torch.equal(ref[0].float(), got[0]))
        # a write to the next position is caught twice: the slot is stale and other bytes moved
        ks.reset()
        view[1, :, 3, :3] = k.to(torch.bfloat16)
        self.assertFalse(torch.equal(ks.read()[0], torch.cat([k, v], -1)))
        self.assertGreater(float(ks.untouched()), 0.0)
        ks.reset()
        self.assertTrue(torch.equal(self.cache.view(torch.uint8), ks.pristine.view(torch.uint8)))

    def test_timing_calls_skip_the_kv_bookkeeping(self):
        """P1: a timing case's call is the stage call alone (no reset / read-back / untouched check in the
        timed graph); a correctness call still resets, reads the slot back and counts untouched bytes."""
        torch, SC = self.torch, self.SC
        sc = object.__new__(SC.StageCases)
        calls = []

        class _KS:
            def reset(self):
                calls.append("reset")

            def read(self):
                calls.append("read")
                return torch.zeros(1)

            def untouched(self):
                calls.append("untouched")
                return torch.zeros(1)

        class _KV:
            _mk_kvslot = _KS()

        sc.io, sc.kv_write, sc.candidate = {"kv": True}, {"numerics": {"tol": 1}}, True
        sc.env = type("E", (), {"layer": None})()
        sc.fn = lambda layer, **kw: (calls.append("stage") or torch.ones(1))
        self.assertEqual(len(sc._run_fn({}, _KV())), 3)
        self.assertEqual(calls, ["reset", "stage", "read", "untouched"])
        calls.clear()
        self.assertEqual(len(sc._run_fn({}, _KV(), timing=True)), 1)
        self.assertEqual(calls, ["stage"])
        key = SC.timing_key((3, None))
        self.assertTrue(SC.is_timing_key(key))
        self.assertEqual(key[:2], (3, None))
        self.assertFalse(SC.is_timing_key((3, None)))
        self.assertFalse(SC.is_timing_key(None))

    def test_an_unwritten_slot_reads_back_as_nan(self):
        """The slot is poisoned in the pristine cache, so a captured cache that already holds the
        current token cannot make a stage that skips the write look correct."""
        torch = self.torch
        view = self.cache.view(3, 2, 4, 5)
        view[1, :, 2, :] = 1.0                       # "already written" by the capture
        ks = self.SC.KVSlot(self.cache, [6], self.lay, torch)
        ks.reset()
        self.assertTrue(bool(torch.isnan(ks.read()).all()))
        self.assertEqual(float(ks.untouched()), 0.0)
        for fmt, dt in (("fp8_e4m3fnuz", torch.float8_e4m3fnuz), ("fp8_e4m3", torch.float8_e4m3fn)):
            b = torch.tensor([self.SC.POISON[fmt]], dtype=torch.uint8)
            self.assertTrue(bool(torch.isnan(b.view(dt).float()).all()), fmt)

    def test_a_padding_row_reads_as_zero(self):
        ks = self.SC.KVSlot(self.cache, [6, -1], self.lay, self.torch)
        self.assertEqual(float(ks.read()[1].abs().sum()), 0.0)

    def test_a_latent_cache_slot_is_one_k_row_without_v(self):
        """MLA: [blocks, block_size, kv_lora + rope]; the layout's one "head" is K = latent | rope, v 0."""
        torch = self.torch
        lat, rope, B = 6, 2, 4
        cache = torch.zeros(3 * B * (lat + rope)).to(torch.bfloat16)
        kw = {"numerics": {"tol": 0.01}, "layout": {
            "kv_strides": {"page": B * (lat + rope), "head": 0, "pos": lat + rope, "v_offset": 0},
            "kv_fmt": "bf16", "kv_heads": 1, "qk": lat + rope, "v": 0, "block_size": B}}
        lay = self.SC.kv_layout(kw)
        ks = self.SC.KVSlot(cache, [5], lay, torch)                           # page 1, position 1
        row = torch.arange(1.0, lat + rope + 1.0)
        cache.view(3, B, lat + rope)[1, 1] = row.to(torch.bfloat16)
        got = ks.read()
        self.assertEqual(tuple(got.shape), (1, 1, lat + rope))
        self.assertTrue(torch.equal(got[0, 0], row))
        self.assertEqual(float(ks.untouched()), 0.0)
        ref = self.SC.kv_ref_tensor((row.view(1, 1, -1).double(), None), [True], torch)
        self.assertTrue(torch.equal(ref.float(), got))
        # v 0 is only allowed for v; a zero-width K is still rejected
        bad = {"numerics": {"tol": 0.01}, "layout": dict(kw["layout"], qk=0)}
        with self.assertRaises(ValueError):
            self.SC.kv_layout(bad)

    def test_layout_validation(self):
        import copy
        for path, bad in ((("layout", "kv_fmt"), "int8"), (("layout", "qk"), 0), (("numerics",), {})):
            kw = copy.deepcopy(KV_WRITE)
            d = kw
            for p in path[:-1]:
                d = d[p]
            d[path[-1]] = bad
            with self.assertRaises(ValueError):
                self.SC.kv_layout(kw)


class DecodeOnlyTest(unittest.TestCase):
    """K3 preflight: a non-decode case in the stage task or its layer task refuses the gate before any leg; the
    layer task's kf.excluded_step_types is recorded (informational) when non-empty."""

    def setUp(self):
        import tempfile
        self.root = tempfile.mkdtemp(prefix="sg_decode_")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.layer = os.path.join(self.root, "layer")
        self.stage = os.path.join(self.root, "stage")
        self.ws = os.path.join(self.root, "lane", "workspace")
        for d in (self.ws, self.layer, self.stage):
            os.makedirs(d)
        SS._write_json(os.path.join(self.stage, "meta.json"), {"stage": "proj", "layer_task": self.layer})
        SS._write_json(os.path.join(self.layer, "ut_manifest.json"),
                       {"layer_cases": [{"sig": "w1_ctx8", "regime": "decode"}]})

    def run_check(self):
        from unittest import mock
        gpu = mock.MagicMock(return_value=({"run": {"correctness": "PASS", "speedup": 1.2}}, []))
        with mock.patch.object(G, "oracle_problems", return_value=([], [])), \
                mock.patch.object(G, "shape_problems", return_value=[]), \
                mock.patch.object(G, "static_problems", return_value=[]), \
                mock.patch.object(G, "gpu_checks", gpu):
            r = G.check(self.stage, self.ws)
        return r, gpu

    def test_decode_and_excluded_step_types(self):
        r, gpu = self.run_check()
        self.assertTrue(gpu.called and r["ok"], r["problems"])
        self.assertNotIn("excluded_step_types", r)
        SS._write_json(os.path.join(self.layer, "freeze_spec.json"),
                       {"kf": {"cases": [{"sig": "a", "step_type": "decode"}], "excluded_step_types": ["draft"]}})
        r, gpu = self.run_check()
        self.assertTrue(gpu.called and r["ok"], r["problems"])
        self.assertEqual((r["excluded_step_types"], r["speedup"]), (["draft"], 1.2))

    def test_non_decode_case_is_refused_before_the_legs(self):
        for where, fn in (("layer kf", lambda: SS._write_json(os.path.join(self.layer, "freeze_spec.json"),
                                                              {"kf": {"cases": [{"sig": "a", "step_type": "target_verify"}]}})),
                          ("stage manifest", lambda: SS._write_json(os.path.join(self.stage, "ut_manifest.json"),
                                                                    {"layer_cases": [{"sig": "b", "regime": "extend"}]}))):
            with self.subTest(where):
                fn()
                r, gpu = self.run_check()
                self.assertFalse(gpu.called)
                self.assertFalse(r["ok"])
                self.assertTrue(any(p.startswith("decode_only: non-decode case") and "stage_gate check" in p
                                    for p in r["problems"]), r["problems"])

    def test_verify_layer_task_is_refused(self):
        """D1: a layer task frozen with --spec-k runs target_verify in its layer harness, but stage_cases builds
        decode rows only: the stage gate still refuses it before any leg."""
        SS._write_json(os.path.join(self.layer, "freeze_spec.json"),
                       {"spec_k": 3, "verify_reqs": [1],
                        "kf": {"cases": [{"sig": "a", "step_type": "target_verify"}]}})
        r, gpu = self.run_check()
        self.assertFalse(gpu.called)
        self.assertFalse(r["ok"])
        self.assertTrue(any(p.startswith("decode_only: non-decode case") and "target_verify rows" in p
                            for p in r["problems"]), r["problems"])


if __name__ == "__main__":
    unittest.main()
