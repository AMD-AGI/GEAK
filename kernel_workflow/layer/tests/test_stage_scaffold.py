"""CPU tests of stage_scaffold.py / stage_cases.py on the synthetic TP2 layer of test_contract_stage."""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, _HERE)

import test_contract_stage as T  # noqa: E402
import contract_stage as CS  # noqa: E402
import stage_scaffold as SS  # noqa: E402
import stage_cases as SC  # noqa: E402
import mp_harness  # noqa: E402

LAYER_CASES = 'SPEC = {"target": "m:Layer", "prefix": "model.layers.0", "contexts": [1024], "widths": [1]}\n'


class _Layer:
    def norm(self, x):
        return x * 2

    def proj(self, n):
        return n + 1


@unittest.skipUnless(T.HAVE_TORCH, "torch")
class StageScaffoldTest(unittest.TestCase):
    stages = T.ContractStageTest.stages
    refs = T.ContractStageTest.refs

    def setUp(self):
        T.ContractStageTest.setUp(self)
        with open(os.path.join(self.task, "cases.py"), "w") as fh:
            fh.write(LAYER_CASES)
        self.meta.update(layer_kind="k", model_path="/m", regime={"cuda_graph": True}, tp_groups="0+1", ut_mode="lite")
        CS._write_json(os.path.join(self.task, "meta.json"), self.meta)
        self.sroot = os.path.join(self.root, "stage_tasks", "k")

    def tearDown(self):
        for m in ("mk_stage_native", "mk_stage", "ref_stages"):
            sys.modules.pop(m, None)
        shutil.rmtree(self.root)

    def build(self, only=""):
        return SS.build(self.task, self.contract, self.sroot, only)

    def test_build_writes_pinned_stage_dirs_that_read_the_layer_task_by_path(self):
        b = self.build()
        self.assertEqual([s["id"] for s in b["stages"]], ["norm", "proj"])
        self.assertEqual([s["tp"] for s in b["stages"]], [1, 2])
        d = os.path.join(self.sroot, "proj")
        meta = json.load(open(os.path.join(d, "meta.json")))
        self.assertEqual(meta["target_callable"], "mk_stage_native:s_proj")
        self.assertEqual(meta["baseline_callable"], meta["target_callable"])
        self.assertEqual(meta["candidate_bind"], {"kind": "rebind", "target": "mk_stage_native:s_proj",
                                                  "impl_module": "mk_stage", "impl_attr": "run",
                                                  "file": "kernel_src/mk_stage.py"})
        self.assertEqual((meta["tol"], meta["compare"], meta["tp"], meta["tp_groups"]),
                         (1.0, {"form": "stage_ref64"}, 2, "0+1"))
        self.assertEqual(meta["numerics"]["per_output"], {"out": {"tol": 0.02}})
        native = b["stages"][1]["native_dir"]
        self.assertEqual(os.path.dirname(native), os.path.join(self.sroot, "_native"))
        self.assertFalse(native.startswith(d + os.sep))
        man = json.load(open(os.path.join(d, "baseline_overlay", "_overlay_manifest.json")))
        self.assertEqual(man["modules"], [{"module": "mk_stage_native", "file": os.path.join(native, "mk_stage_native.py")}])
        self.assertTrue(os.path.isfile(os.path.join(d, "baseline_overlay", "sitecustomize.py")))
        for k in (os.path.join(self.task, "layer_weights"), os.path.join(self.task, "reference_io"),
                  os.path.join(native, "ref_stages.py"), os.path.join(native, "mk_stage_native.py"),
                  "cases.py", "stage_cases.py", "mp_harness.py"):
            self.assertIn(k, meta["integrity"])
        self.assertEqual(mp_harness.verify_integrity(d, meta, cache=False), [])
        self.assertFalse(any(f.endswith(".pt") for _, _, fs in os.walk(self.sroot) for f in fs))
        src = open(os.path.join(d, "cases.py")).read()
        self.assertIn(f'"layer_task": "{self.task}"', src)
        self.assertIn('"stage": "proj"', src)

    def test_native_module_and_default_candidate_call_the_stage_io_native(self):
        b = self.build()
        native = b["stages"][0]["native_dir"]
        spec = importlib.util.spec_from_file_location("mk_stage_native", os.path.join(native, "mk_stage_native.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["mk_stage_native"] = mod
        spec.loader.exec_module(mod)
        x = T.torch.ones(3)
        self.assertEqual(mod.s_norm(_Layer(), x=x).tolist(), [2.0] * 3)
        self.assertEqual(mod.s_proj(_Layer(), n=x).tolist(), [2.0] * 3)

        def load(path):
            cand = importlib.util.spec_from_file_location("mk_stage", path)
            cm = importlib.util.module_from_spec(cand)
            cand.loader.exec_module(cm)
            return cm
        with self.assertRaises(NotImplementedError):
            load(os.path.join(self.sroot, "proj", "kernel_src", "mk_stage.py")).run(_Layer(), n=x)
        d = SS.native_copy(os.path.join(self.sroot, "proj"), os.path.join(self.sroot, "_smoke", "proj_native"))
        self.assertEqual(load(os.path.join(d, "kernel_src", "mk_stage.py")).run(_Layer(), n=x).tolist(), [2.0] * 3)
        meta = json.load(open(os.path.join(d, "meta.json")))
        self.assertEqual(mp_harness.verify_integrity(d, meta, cache=False), [])

    def test_op_spec_and_authoring_state_the_stage_and_are_pinned(self):
        self.build()
        d = os.path.join(self.sroot, "proj")
        spec = json.load(open(os.path.join(d, "op_spec.json")))
        self.assertEqual((spec["op_kind"], spec["stage"], spec["tp"], spec["layer_tp"], spec["widths"]),
                         ("mk_stage", "proj", 2, 2, [1]))
        self.assertEqual(spec["entry"], "kernel_src/mk_stage.py:run")
        self.assertEqual(spec["device_function"], "kernel_src/stage_proj.py:stage_proj")
        self.assertEqual(spec["outputs"][0]["tol"], 0.02)
        self.assertEqual(spec["authoring"], os.path.join(d, "AUTHORING.md"))
        self.assertTrue(os.path.isdir(spec["runtime_dir"]))
        text = open(os.path.join(d, "AUTHORING.md")).read()
        for s in ("def stage_proj(ctx", "kernel_src/stage_proj.py", "IN THE WORKSPACE", "MK_STAGE_BLOCKS",
                  "it reduces across ranks", spec["runtime_dir"], "stage_gate.py check --task " + d):
            self.assertIn(s, text)
        meta = json.load(open(os.path.join(d, "meta.json")))
        self.assertIn("op_spec.json", meta["integrity"])
        self.assertIn("AUTHORING.md", meta["integrity"])
        self.assertIn("each rank computes its own shard", open(os.path.join(self.sroot, "norm", "AUTHORING.md")).read())

    def test_op_spec_and_authoring_carry_the_l4_efficiency_requirement(self):
        """Design §6.2: the upstream author lane sees only OP_SPEC (op_spec.json) and the task dir, so the
        efficiency requirement is in both, pinned, and survives a native-source rewrite."""
        self.build()
        for sid in ("norm", "proj"):
            d = os.path.join(self.sroot, sid)
            spec = json.load(open(os.path.join(d, "op_spec.json")))
            self.assertEqual(spec["description"], SS.EFFICIENCY_DESCRIPTION)
            for s in ("correct AND efficient", "not the simplest correct baseline", "native", "decode widths",
                      "never relaxes correctness"):
                self.assertIn(s, spec["description"])
            self.assertEqual(spec["rules"].count(SS.EFFICIENCY_RULE), 1)
            text = open(os.path.join(d, "AUTHORING.md")).read()
            self.assertEqual(text.count(SS.EFFICIENCY_HEADING), 1)
            self.assertLess(text.index("## Write exactly these files"), text.index(SS.EFFICIENCY_HEADING))
            for s in ("no separate stage performance pass", "GEAK_GEOMEAN_SPEEDUP", "How the framework computes it",
                      "one thread per output row", "err / tol <= 1"):
                self.assertIn(s, text)
            self.assertNotIn("that is fine", text)
            meta = json.load(open(os.path.join(d, "meta.json")))
            self.assertEqual(mp_harness.verify_integrity(d, meta, cache=False), [])
        self.assertTrue(SS.set_native(self.sroot)["ok"])
        d = os.path.join(self.sroot, "proj")
        self.assertEqual(open(os.path.join(d, "AUTHORING.md")).read().count(SS.EFFICIENCY_HEADING), 1)
        self.assertEqual(json.load(open(os.path.join(d, "op_spec.json")))["description"], SS.EFFICIENCY_DESCRIPTION)

    def test_build_refuses_a_layer_task_that_is_not_ut_lite(self):
        for mode in (None, "dump"):
            if mode is None:
                self.meta.pop("ut_mode", None)
            else:
                self.meta["ut_mode"] = mode
            CS._write_json(os.path.join(self.task, "meta.json"), self.meta)
            with self.assertRaises(SystemExit) as e:
                self.build()
            self.assertIn("development tree (monokernel_workflow_ut-lite)", str(e.exception.code))
            self.assertIn(repr(mode), str(e.exception.code))
            self.assertFalse(os.path.exists(os.path.join(self.sroot, "build.json")))

    def test_native_sources_reach_the_author_without_touching_the_refs(self):
        self.build()
        d = os.path.join(self.sroot, "proj")
        text = open(os.path.join(d, "AUTHORING.md")).read()
        self.assertEqual(text.count(SS.NATIVE_HEADING), 1)
        self.assertIn("(none: the Contract lists no native kernel source", text)
        self.assertLess(text.index(SS.NATIVE_HEADING), text.index("## Write exactly these files"))
        spec = json.load(open(os.path.join(d, "op_spec.json")))
        self.assertEqual(spec["native_sources"], [])
        self.assertNotIn(SS.NATIVE_RULE, spec["rules"])
        self.assertEqual(CS.native_sources_problems(self.contract)[0], [])
        self.assertIn("no native_sources.json", CS.native_sources_problems(self.contract)[1][0])

        src = os.path.join(self.root, "native_gemv.py")
        with open(src, "w") as fh:
            fh.write("def gemv_kernel(x):\n    pass\n")
        entry = {"file": src, "symbol": "gemv_kernel", "what": "the K-split GEMV"}
        sha = CS.refs_sha(self.contract)
        CS._write_json(os.path.join(self.contract, CS.NATIVE_SOURCES), {"proj": [entry]})
        self.assertEqual(CS.refs_sha(self.contract), sha)
        self.assertEqual(CS.native_sources_problems(self.contract), ([], []))
        r = SS.set_native(self.sroot)
        self.assertEqual((r["ok"], r["updated"]), (True, {"norm": 0, "proj": 1}))
        text = open(os.path.join(d, "AUTHORING.md")).read()
        self.assertEqual(text.count(SS.NATIVE_HEADING), 1)
        self.assertIn(f"- `{src}`: `gemv_kernel`: the K-split GEMV", text)
        self.assertNotIn("(none: the Contract", text)
        spec = json.load(open(os.path.join(d, "op_spec.json")))
        self.assertEqual(spec["native_sources"], [entry])
        self.assertEqual(spec["rules"].count(SS.NATIVE_RULE), 1)
        meta = json.load(open(os.path.join(d, "meta.json")))
        self.assertEqual(mp_harness.verify_integrity(d, meta, cache=False), [])
        SS.set_native(self.sroot)
        self.assertEqual(open(os.path.join(d, "AUTHORING.md")).read(), text, "set_native is idempotent")
        self.build()
        self.assertEqual(open(os.path.join(d, "AUTHORING.md")).read(), text, "build writes the same section")

        with open(src, "w") as fh:
            fh.write("pass\n")
        self.assertIn("'gemv_kernel' does not occur", CS.native_sources_problems(self.contract)[1][0])
        CS._write_json(os.path.join(self.contract, CS.NATIVE_SOURCES),
                       {"nope": [], "proj": [{"file": "rel.py", "symbol": "f", "what": "w"}, {"file": src}]})
        probs = CS.native_sources_problems(self.contract)[0]
        self.assertTrue(any("'nope' is not a stage" in p for p in probs), probs)
        self.assertTrue(any("rel.py is not an existing absolute path" in p for p in probs), probs)
        self.assertTrue(any("proj[1]: needs non-empty strings" in p for p in probs), probs)
        self.assertFalse(SS.set_native(self.sroot)["ok"])

        stages = {"stages": [{"id": "a", "replaced_by": ["b", "c"]}, {"id": "b"}, {"id": "c", "replaced_by": "d"},
                             {"id": "d"}]}
        ns = {"a": [entry], "b": [dict(entry, what="own")]}
        self.assertEqual(CS.native_sources_for(ns, stages, "b")[0]["what"], "own")
        self.assertEqual(CS.native_sources_for(ns, stages, "d"), [entry])
        self.assertEqual(CS.native_sources_for(ns, stages, "x"), [])

    def test_template_request_reaches_op_spec_and_authoring(self):
        ST = SS._import("stage_templates")
        p = os.path.join(self.contract, "stages.json")
        s = json.load(open(p))
        s["stages"][0]["template"] = {"op": "rope_kv", "op_params": {"rotary_dim": 64}}
        for st in s["stages"]:
            for x in st["inputs"] + st["outputs"]:
                x.update(shape=f"[w, {T.H}]", dtype="bf16")
        s["stages"][1]["inputs"][0]["name"] = "out"
        CS._write_json(p, s)
        self.build()
        norm, proj = (os.path.join(self.sroot, x) for x in ("norm", "proj"))
        spec = json.load(open(os.path.join(norm, "op_spec.json")))
        self.assertEqual((spec["template"]["op"], spec["template"]["ok"]), ("rope_kv", False))
        self.assertTrue(spec["template"]["reasons"])
        self.assertNotIn(ST.RULE, spec["rules"])
        text = open(os.path.join(norm, "AUTHORING.md")).read()
        self.assertIn("`rope_kv` was requested but does not fit", text)
        self.assertLess(text.index(ST.HEADING), text.index("## Write exactly these files"))
        self.assertNotIn("template", json.load(open(os.path.join(proj, "op_spec.json"))))
        self.assertIn("No op template was derived", open(os.path.join(proj, "AUTHORING.md")).read())
        for d in (norm, proj):
            text = open(os.path.join(d, "AUTHORING.md")).read()
            self.assertEqual(text.count(ST.HEADING), 1, d)
            self.assertEqual(mp_harness.verify_integrity(d, json.load(open(os.path.join(d, "meta.json"))),
                                                         cache=False), [])

    def test_fence_makes_every_way_to_the_native_stage_raise(self):
        torch = T.torch
        layer = torch.nn.Sequential(torch.nn.Linear(2, 2))
        io = {"a": {"native": lambda layer, x: x}, "b": {"native": lambda layer, x: x}}
        nat = type(sys)("mk_stage_native")
        nat.NATIVE = {"a": io["a"]["native"]}
        sys.modules["mk_stage_native"] = nat
        hooks = SC.fence_native(io, layer)
        for f in (lambda: io["a"]["native"](layer, x=1), lambda: nat.NATIVE["a"](layer, x=1),
                  lambda: layer(torch.ones(1, 2)), lambda: layer[0](torch.ones(1, 2))):
            with self.assertRaises(SC.NativeFenced):
                f()
        self.assertEqual(layer[0].weight.data_ptr(), layer[0].weight.data_ptr())
        for h in hooks:
            h.remove()
        layer(torch.ones(1, 2))

    def test_rebuilding_some_stages_keeps_the_others(self):
        first = {s["id"]: s for s in self.build()["stages"]}
        again = {s["id"]: s for s in self.build("norm")["stages"]}
        self.assertEqual(again["proj"], first["proj"])
        self.assertGreater(again["norm"]["built_at"], first["norm"]["built_at"])
        with open(os.path.join(self.contract, "stages.json"), "a") as fh:
            fh.write("\n")
        split = self.build("proj")
        self.assertEqual([s["id"] for s in split["stages"]], ["proj"])
        self.assertNotEqual(split["stages"][0]["native_dir"], first["proj"]["native_dir"])
        self.assertTrue(os.path.isdir(first["norm"]["native_dir"]))
        meta = json.load(open(os.path.join(self.sroot, "norm", "meta.json")))
        self.assertEqual(mp_harness.verify_integrity(os.path.join(self.sroot, "norm"), meta, cache=False), [])

    def test_build_refuses_a_stage_without_stage_io_and_a_hand_written_layer_cases(self):
        self.refs(stage_io='{"norm": {"inputs": len, "ref": len, "native": len}}')
        with self.assertRaises(SystemExit) as e:
            self.build()
        self.assertIn("no entry for ['proj']", str(e.exception))
        self.refs()
        with open(os.path.join(self.task, "cases.py"), "w") as fh:
            fh.write("def setup(*a): pass\n")
        with self.assertRaises(SystemExit) as e:
            self.build()
        self.assertIn("no SPEC", str(e.exception))

    def test_wrong_copy_perturbs_every_output(self):
        self.build()
        d = SS.wrong_copy(os.path.join(self.sroot, "proj"), os.path.join(self.sroot, "_smoke", "proj_wrong"))
        src = open(os.path.join(d, "kernel_src", "mk_stage.py")).read()
        self.assertIn("TOLS = [0.02]", src)
        meta = json.load(open(os.path.join(d, "meta.json")))
        self.assertEqual(mp_harness.verify_integrity(d, meta, cache=False), [])

    def test_wrong_candidate_perturbs_fp8_outputs(self):
        """torch has no arithmetic on fp8 dtypes: the wrong candidate goes through fp32 and back."""
        import sys
        import types
        import torch
        fp8 = getattr(torch, "float8_e4m3fnuz", None)
        if fp8 is None:
            self.skipTest("no fp8 dtype in this torch")
        native = types.ModuleType("mk_stage_native")
        native.NATIVE = {"s": lambda layer, **kw: (kw["x"], kw["n"])}
        saved = sys.modules.get("mk_stage_native")
        sys.modules["mk_stage_native"] = native
        try:
            ns = {}
            exec(SS.WRONG_SRC.format(sid="s", tols=[0.1, 0.0], scale=SS.WRONG_SCALE), ns)
            x = torch.linspace(-3, 3, 16).to(fp8)
            y, n = ns["run"](None, x=x, n=torch.arange(4))
        finally:
            if saved is None:
                sys.modules.pop("mk_stage_native", None)
            else:
                sys.modules["mk_stage_native"] = saved
        self.assertEqual(y.dtype, fp8)
        self.assertGreater((y.float() - x.float()).abs().max().item(), 0.0)
        self.assertTrue(torch.equal(n, torch.arange(4) + 1))

    def test_smoke_verdict_needs_a_pass_since_each_build(self):
        b = {"refs_sha": {"a": 1}, "stages": [{"id": "x", "built_at": 1.0}, {"id": "y", "built_at": 2.0}]}
        rows = {"x": {"id": "x", "built_at": 1.0, "ok": True, "problems": []},
                "y": {"id": "y", "built_at": 1.5, "ok": True, "problems": []}}
        v = SS.smoke_verdict(b, rows)
        self.assertEqual((v["ok"], v["problems"]), (False, ["y: not smoked since it was built"]))
        rows["y"]["built_at"] = 2.0
        self.assertTrue(SS.smoke_verdict(b, rows)["ok"])
        rows["y"].update(ok=False, problems=["y: wrong candidate was not rejected"])
        self.assertEqual(SS.smoke_verdict(b, rows)["problems"], ["y: wrong candidate was not rejected"])

    def test_parse_unittest(self):
        out = "x\nCORRECTNESS: PASS\nGEAK_GEOMEAN_SPEEDUP: 1.02\n"
        self.assertEqual(SS.parse_unittest(out, 0), {"exit": 0, "correctness": "PASS", "speedup": 1.02,
                                                     "incomplete": None, "native_err": None, "native_ms": None})
        self.assertEqual(SS.parse_unittest('BASELINE_NOISE: {"max_rel_err": 1.03, "tol": 1.0}\n', 3)["native_err"], 1.03)
        r = SS.parse_unittest("UT_HARNESS_INCOMPLETE: native refs missing\n", 3)
        self.assertTrue(r["incomplete"].startswith("UT_HARNESS_INCOMPLETE"))
        cases = ("case w1_ctx1024: baseline_ms=0.0246 optimized_ms=0.0174 speedup=1.41 reps=1 rank_ms={}\n"
                 "case w1_ctx20480: baseline_ms=0.0231 optimized_ms=0.0171 speedup=1.35 reps=1 rank_ms={}\n")
        self.assertEqual(SS.parse_unittest(cases, 0)["native_ms"], 0.0246)
        self.assertNotIn("rank_timing", SS.parse_unittest(cases, 0))      # no per-rank times: no new fields
        self.assertEqual(SS._median_sp([1.14, None, 1.005, 1.016]), 1.016)

    def test_parse_unittest_rank_median_and_spread(self):
        # P1: one slow rank (0.018 ms) sets the gate's max-based figure; the rank median does not move
        out = ('case w1_ctx1024: baseline_ms=0.0139 optimized_ms=0.018 speedup=0.772 reps=1 rank_ms='
               '{"baseline": [0.0133, 0.0133, 0.0139, 0.0136], "current": [0.0138, 0.018, 0.0136, 0.017]}\n'
               'case w1_ctx20480: baseline_ms=0.014 optimized_ms=0.014 speedup=1.0 reps=1 rank_ms='
               '{"baseline": [0.014, 0.014, 0.014, 0.014], "current": [0.014, 0.014, 0.014, 0.014]}\n'
               "GEAK_GEOMEAN_SPEEDUP: 0.8786\nCORRECTNESS: PASS\n")
        r = SS.parse_unittest(out, 0)
        self.assertEqual(r["speedup"], 0.8786)                                # unchanged semantics
        c = r["rank_timing"]["w1_ctx1024"]
        self.assertAlmostEqual(c["baseline_rank_median_us"], 13.45)
        self.assertAlmostEqual(c["current_rank_median_us"], 15.4)
        self.assertAlmostEqual(c["current_rank_spread_us"], 4.4)
        self.assertAlmostEqual(c["speedup_rank_median"], round(13.45 / 15.4, 4))
        self.assertAlmostEqual(r["speedup_rank_median"], round(((13.45 / 15.4) * 1.0) ** 0.5, 4), places=3)
        self.assertAlmostEqual(r["rank_spread_us"], 4.4)
        self.assertIsNone(SS._rank_stats("case x: baseline_ms=1 rank_ms={not json}"))
        self.assertIsNone(SS._rank_stats('case x: baseline_ms=1 rank_ms={"baseline": [], "current": [1]}'))
        self.assertAlmostEqual(SS._median_sp([0.67, 0.94]), 0.805)

    @unittest.skipUnless(T.HAVE_TORCH, "torch")
    def test_stage_calls_run_in_the_forward_context_also_without_kv(self):
        import torch
        seen = []
        fc = types.ModuleType("vllm.forward_context")
        fc.set_forward_context = lambda md, cfg, **kw: seen.append((md, cfg, kw)) or "ctx"
        saved = {m: sys.modules.get(m) for m in ("vllm", "vllm.forward_context")}
        sys.modules["vllm"] = sys.modules.get("vllm") or types.ModuleType("vllm")
        sys.modules["vllm.forward_context"] = fc
        try:
            c = SC.StageCases.__new__(SC.StageCases)
            c.env = types.SimpleNamespace(vllm_config="cfg", layer_name="L", attn=types.SimpleNamespace())
            self.assertEqual(c._ctx(None, {"scale": 2.0, "x": torch.zeros(3, 8)}), "ctx")
            self.assertEqual(seen[-1], (None, "cfg", {"num_tokens": 3}))
            kv = types.SimpleNamespace(cache="C", md="M", slots="S", seq_lens=torch.zeros(2))
            c._ctx(kv, {})
            self.assertEqual(seen[-1], ({"L": "M"}, "cfg", {"num_tokens": 2, "slot_mapping": {"L": "S"}}))
            self.assertEqual(c.env.attn.kv_cache, "C")
        finally:
            for m, v in saved.items():
                if v is None:
                    sys.modules.pop(m, None)
                else:
                    sys.modules[m] = v

    def test_run_retries_a_gpu_lock_timeout_instead_of_judging_the_candidate(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "unittest.py"), "w") as fh:
            fh.write("print('CORRECTNESS: PASS')\n")
        lock = os.path.join(d, "lock.sh")
        with open(lock, "w") as fh:
            fh.write('shift; n=$(cat "$0.n" 2>/dev/null || echo 0); echo $((n+1)) > "$0.n"\n'
                     'if [ "$n" -lt "$FAILS" ]; then echo "ERROR: Failed to acquire GPU 0 lock after 1200s"; exit 1; fi\n'
                     'exec "$@"\n')
        log = os.path.join(d, "u.log")
        r = SS._run(d, ["bash", lock, "0"], dict(os.environ, FAILS="2"), [], log)
        self.assertEqual((r["correctness"], r["lock_waits"]), ("PASS", 2))
        self.assertIn("attempt 2/", open(log).read())
        os.remove(lock + ".n")
        r = SS._run(d, ["bash", lock, "0"], dict(os.environ, FAILS="99"), [], log)
        self.assertIsNone(r["correctness"])
        self.assertIn("no verdict: the GPU lock was not acquired", r["incomplete"])
        self.assertTrue(SS.no_verdict(r))
        self.assertFalse(SS.lock_timed_out(1, "CORRECTNESS: FAIL\nERROR: Failed to acquire GPU 0 lock after 1200s"))
        self.assertTrue(SS.lock_timed_out(3, "GPU_GROUP: FAIL GPU 5 of TP group [5, 6, 7] still locked after 1200s"))
        self.assertTrue(SS.lock_timed_out(3, "GPU_GROUP: FAIL GPU 6 of TP group [5, 6, 7] shows foreign work after 30s; "
                                             "refusing to measure on it"))
        self.assertFalse(SS.lock_timed_out(3, "GPU_GROUP: FAIL no TP group in meta.tp_groups for leader 4"))
        self.assertTrue(SS.lock_timed_out(1, "ERROR: GPU 4 still shows foreign work after 30s (busy>5% or "
                                             "VRAM>1024MB); refusing to measure on it."))
        os.remove(lock + ".n")
        r = SS._run(d, ["bash", lock, "0"], dict(os.environ, FAILS="0"), [], log)
        self.assertEqual(r["correctness"], "PASS")
        self.assertFalse(SS.no_verdict(r))

    def test_run_retries_a_gpu_ipc_fault_and_never_judges_on_one(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "unittest.py"), "w") as fh:
            fh.write("import os, sys\n"
                     "p = os.path.join(os.path.dirname(__file__), 'n')\n"
                     "n = int(open(p).read()) if os.path.exists(p) else 0\n"
                     "open(p, 'w').write(str(n + 1))\n"
                     "if n < int(os.environ['FAILS']):\n"
                     "    sys.exit('[rank2]: RuntimeError: hipIpcOpenMemHandle failed: invalid device pointer')\n"
                     "print('CORRECTNESS: PASS')\n")
        log = os.path.join(d, "u.log")
        r = SS._run(d, [], dict(os.environ, FAILS="1"), [], log)
        self.assertEqual((r["correctness"], r["lock_waits"]), ("PASS", 1))
        self.assertIn("GPU IPC handle open failed (attempt 1/", open(log).read())
        os.remove(os.path.join(d, "n"))
        r = SS._run(d, [], dict(os.environ, FAILS="99"), [], log)
        self.assertIsNone(r["correctness"])
        self.assertIn("no verdict: hipIpcOpenMemHandle failed", r["incomplete"])
        self.assertTrue(SS.no_verdict(r))
        aiter = ("[AITER] custom_all_reduce.cuh:4067 fail to call hipIpcOpenMemHandle((void**)&ipc_ptr, ...) "
                 "---> [HIP error](invalid device pointer)")
        self.assertEqual(SS.env_fault(1, aiter), "ipc")
        self.assertIsNone(SS.env_fault(1, "CORRECTNESS: FAIL\n" + aiter))
        self.assertIsNone(SS.env_fault(0, aiter))
        self.assertIsNone(SS.env_fault(1, "hipIpcOpenMemHandle failed: out of memory"))

    def test_run_keeps_the_leg_cwd_off_sys_path_for_python_m_children(self):
        # P6: vLLM's model inspection child (`python -m vllm.model_executor.models.registry`) ran in the
        # stage dir and imported its unittest.py in place of the stdlib one ("'unittest' is not a package").
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "unittest.py"), "w") as fh:
            # Guarded: imported as `unittest` by an unsafe child it must do nothing (no recursion).
            fh.write("import os, subprocess, sys\n"
                     "if __name__ == '__main__':\n"
                     "    r = subprocess.run([sys.executable, '-m', 'json.tool', '--help'], capture_output=True)\n"
                     "    m = subprocess.run([sys.executable, '-c', 'import unittest.mock'], capture_output=True)\n"
                     "    print('SAFEPATH', os.environ.get('PYTHONSAFEPATH'))\n"
                     "    print('CORRECTNESS: ' + ('PASS' if r.returncode == 0 and m.returncode == 0 else 'FAIL'))\n")
        log = os.path.join(d, "u.log")
        r = SS._run(d, [], dict(os.environ), [], log)
        with open(log) as fh:
            text = fh.read()
        self.assertEqual(r["correctness"], "PASS", text)
        self.assertIn("SAFEPATH 1", text)

    def test_inspect_fault_names_the_cause_and_is_not_a_lock_or_ipc_fault(self):
        out = ("Error in inspecting model architecture 'MiMoV2OmniForCausalLM'\n"
               "RuntimeError: Error raised in subprocess:\nTraceback (most recent call last):\n"
               '  File "/x/torch/_guards.py", line 12, in <module>\n    import unittest.mock\n'
               "ModuleNotFoundError: No module named 'unittest.mock'; 'unittest' is not a package\n\n"
               "pydantic_core._pydantic_core.ValidationError: 1 validation error for ModelConfig\n"
               "  Value error, Model architectures ['MiMoV2OmniForCausalLM'] failed to be inspected. Please "
               "check the logs for more details. [type=value_error]\n")
        self.assertEqual(SS.inspect_cause(out),
                         "ModuleNotFoundError: No module named 'unittest.mock'; 'unittest' is not a package")
        self.assertIsNone(SS.env_fault(1, out))           # not retried: deterministic until the cache is warm
        self.assertIsNone(SS.inspect_cause("CORRECTNESS: FAIL\nmax_err 3.1"))
        self.assertIsNone(SS.inspect_cause("Model architectures ['X'] are not supported for now."))
        self.assertEqual(SS.inspect_cause("Model architectures ['X'] failed to be inspected."), "see the leg log")
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "unittest.py"), "w") as fh:
            fh.write("import sys\nsys.stderr.write(%r)\nsys.exit(1)\n" % out)
        r = SS._run(d, [], dict(os.environ), [], os.path.join(d, "u.log"))
        self.assertIsNone(r["correctness"])
        self.assertFalse(SS.no_verdict(r))                 # still a failed smoke: never masked
        self.assertIn("vLLM could not inspect the model class", r["incomplete"])
        self.assertIn("'unittest' is not a package", r["incomplete"])

    def test_refresh_rebuilds_only_a_root_with_stale_pins(self):
        root = tempfile.mkdtemp()
        native, sd = os.path.join(root, "_native", "v1"), os.path.join(root, "norm")
        os.makedirs(native)
        os.makedirs(sd)
        for f in ("ref_stage_lib.py", "contract_stage.py", "frameworks.py"):
            shutil.copy2(os.path.join(SS.HERE, f), os.path.join(native, f))
        ts = SS._import("task_scaffold")
        for f in SS.STAGE_HARNESS + ts.OWN_FILES:
            shutil.copy2(os.path.join(SS.HERE, f), os.path.join(sd, f))
        for f in ts.E2E_FILES:
            shutil.copy2(os.path.join(ts._E2E, f), os.path.join(sd, f))
        SS._write_json(os.path.join(root, "build.json"), {"layer_task": "/t", "contract": "/c", "stages": [
            {"id": "norm", "task_dir": sd, "native_dir": native, "tp": 4, "built_at": 1.0}]})
        calls = []
        saved = SS.build, SS.smoke
        SS.build = lambda task, contract, r, only="": calls.append(("build", task, contract, only))
        SS.smoke = lambda r, only="": (calls.append(("smoke",)), {"ok": True, "problems": []})[1]
        try:
            r = SS.refresh(root)
            self.assertEqual((r["ok"], r["rebuilt"], calls), (True, [], []))
            # a native dir built before frameworks.py was vendored cannot load a checkpoint-weights task's weights
            os.rename(os.path.join(native, "frameworks.py"), os.path.join(native, "frameworks.py.away"))
            self.assertIn("norm: frameworks.py", SS.stale_pins(json.load(open(os.path.join(root, "build.json")))))
            os.rename(os.path.join(native, "frameworks.py.away"), os.path.join(native, "frameworks.py"))
            with open(os.path.join(native, "ref_stage_lib.py"), "a") as fh:
                fh.write("# older checkout\n")
            r = SS.refresh(root)
            self.assertEqual((r["stale"], r["rebuilt"]), (["norm: ref_stage_lib.py"], ["norm"]))
            self.assertEqual(calls, [("build", "/t", "/c", "norm"), ("smoke",)])
            os.remove(os.path.join(sd, "stage_cases.py"))
            self.assertIn("norm: stage_cases.py", SS.stale_pins(json.load(open(os.path.join(root, "build.json")))))
            with open(os.path.join(sd, "mp_harness.py"), "a") as fh:
                fh.write("# vendored by an older checkout\n")
            os.remove(os.path.join(sd, "harness_lib.py"))
            stale = SS.stale_pins(json.load(open(os.path.join(root, "build.json"))))
            self.assertIn("norm: mp_harness.py", stale)
            self.assertIn("norm: harness_lib.py", stale)
            SS.smoke = lambda r, only="": {"ok": False, "problems": ["norm: the native candidate is not correct"]}
            r = SS.refresh(root, force=True)
            self.assertFalse(r["ok"])
            self.assertEqual(r["problems"], ["norm: the native candidate is not correct"])
        finally:
            SS.build, SS.smoke = saved
        self.assertFalse(SS.refresh(tempfile.mkdtemp())["ok"])

    def test_a_relative_gpu_lock_is_resolved_against_the_callers_cwd(self):
        d, cwd = tempfile.mkdtemp(), os.getcwd()
        os.makedirs(os.path.join(d, "s"))
        open(os.path.join(d, "s", "lock.sh"), "w").close()
        saved = {k: os.environ.get(k) for k in ("GPU_LOCK", "GPU_POOL")}
        os.environ.update(GPU_LOCK="s/lock.sh", GPU_POOL="0")
        try:
            os.chdir(d)
            self.assertEqual(SS._lock_cmd(d)[0][1], os.path.join(os.path.realpath(d), "s", "lock.sh"))
            os.environ["GPU_LOCK"] = "s/missing.sh"
            with self.assertRaises(SystemExit):
                SS._lock_cmd(d)
        finally:
            os.chdir(cwd)
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_each_smoke_uses_its_own_copies(self):
        work, seen = tempfile.mkdtemp(), []
        saved = SS._run, SS.native_copy, SS.wrong_copy
        SS._run = lambda d, lock, env, args, log: {"correctness": "FAIL" if "_wrong_" in d else "PASS",
                                                   "speedup": 1.0, "native_ms": 0.01, "log": log}
        SS.native_copy = SS.wrong_copy = lambda sd, dst: (seen.append(dst), dst)[1]
        try:
            for _ in range(2):
                self.assertTrue(SS.smoke_stage("/st/norm", ["true"], {}, work)["ok"])
        finally:
            SS._run, SS.native_copy, SS.wrong_copy = saved
        self.assertEqual(len(set(seen)), 4, seen)
        self.assertTrue(all(os.path.dirname(d) == work and os.path.basename(d).startswith("norm_") for d in seen))
        self.assertEqual(os.listdir(work), [])

    def test_smoke_enforces_the_timing_band_only_above_the_short_stage_time(self):
        def smoke(native_ms, speedups):
            runs = iter(speedups)

            def fake_run(d, lock, env, args, log):
                if "_wrong_" in os.path.basename(d):
                    return {"correctness": "FAIL", "incomplete": None, "log": log}
                return {"correctness": "PASS", "speedup": next(runs), "native_ms": native_ms, "native_err": 0.3,
                        "incomplete": None, "log": log}

            saved = SS._run, SS.native_copy, SS.wrong_copy
            SS._run = fake_run
            SS.native_copy = lambda sd, dst: dst
            SS.wrong_copy = lambda sd, dst: dst
            try:
                return SS.smoke_stage("/x/input_norm", ["lock"], {}, tempfile.mkdtemp())
            finally:
                SS._run, SS.native_copy, SS.wrong_copy = saved

        r = smoke(0.0246, [1.38, 1.71, 1.19])
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["native"]["speedups"], [1.38])
        self.assertIn("timing noise, not enforced", r["warnings"][0])
        r = smoke(0.2, [1.38, 1.71, 1.19])
        self.assertFalse(r["ok"])
        self.assertEqual(r["native"]["speedups"], [1.38, 1.71, 1.19])
        self.assertIn("native-vs-native speedup 1.38 outside", r["problems"][0])
        r = smoke(0.2, [1.38, 1.0, 1.02])
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["native"]["speedup"], 1.02)
        self.assertEqual(r["warnings"], [])
        r = smoke(0.044, [1.259, 1.147, 1.087])   # TP4 o_proj: one timing in the band
        self.assertTrue(r["ok"], r["problems"])
        self.assertIn("timings [1.259, 1.147, 1.087] disagree: timing noise", r["warnings"][0])
        r = smoke(0.2, [0.8, 0.85, 1.3])
        self.assertTrue(r["ok"], r["problems"])
        r = smoke(0.2, [0.8, 0.85, 0.7])
        self.assertFalse(r["ok"])


class LayerSpecVerifyTest(unittest.TestCase):
    """A task frozen with --spec-k (verify-only: widths []) keeps its SPEC verify in every stage's cases.SPEC."""

    def _task(self, spec):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        with open(os.path.join(d, "cases.py"), "w") as fh:
            fh.write(f"SPEC = {json.dumps(spec)}\n")
        return d

    def test_layer_spec_keeps_verify(self):
        base = {"target": "m:L", "prefix": "model.layers.4", "contexts": [4096], "widths": []}
        v = {"k": 5, "reqs": [1, 2]}
        self.assertEqual(SS._layer_spec(self._task(dict(base, verify=v))), dict(base, verify=v))
        self.assertEqual(SS._layer_spec(self._task(base)), base)

    def test_stage_cases_passes_verify_to_decoder_cases(self):
        import inspect
        self.assertIn("verify", inspect.signature(SC._StageCasesMixin.__init__).parameters)
        seen = {}

        class Base:
            def __init__(self, task_dir, **kw):
                seen.update(kw)

        class C(SC._StageCasesMixin, Base):
            pass
        C("/s", layer_task="/t", native_dir="/n", stage="a", target="m:L", prefix="p", contexts=[1], widths=[],
          verify={"k": 5, "reqs": [1]})
        self.assertEqual(seen["verify"], {"k": 5, "reqs": [1]})


@unittest.skipUnless(T.HAVE_TORCH, "torch")
class StageCasesTest(unittest.TestCase):
    def test_redraw_keeps_rms_and_marked_or_integer_inputs(self):
        torch = T.torch
        g = torch.Generator().manual_seed(0)
        x = (3 * torch.randn(64, 32, generator=g)).to(torch.bfloat16)
        inputs = {"x": x, "pos": torch.arange(4), "scale": torch.ones(2), "res": x.clone()}
        specs = [{"name": "scale", "draw": "keep"}, {"name": "x", "rank": "sharded"}, {"name": "res", "rank": "all"}]
        a0, a1 = (SC.redraw(inputs, specs, 5, r, torch) for r in (0, 1))
        self.assertEqual(a0["x"].dtype, torch.bfloat16)
        self.assertAlmostEqual(float(a0["x"].float().pow(2).mean().sqrt()), 3.0, delta=0.15)
        self.assertFalse(torch.equal(a0["x"], x))
        self.assertTrue(torch.equal(a0["pos"], inputs["pos"]) and torch.equal(a0["scale"], inputs["scale"]))
        self.assertFalse(torch.equal(a0["x"], a1["x"]))
        self.assertTrue(torch.equal(a0["res"], a1["res"]))
        self.assertTrue(torch.equal(SC.redraw(inputs, specs, 5, 0, torch)["x"], a0["x"]))
        self.assertFalse(torch.equal(SC.redraw(inputs, specs, 6, 0, torch)["x"], a0["x"]))

    def test_correct_is_err_over_tol_against_the_attached_refs(self):
        torch = T.torch
        correct = SC.make_correct(torch, [("y", {"tol": 0.01}), ("ids", {"max_abs": 0.0})])
        ref = torch.linspace(1, 2, 16, dtype=torch.float64)
        ids = torch.arange(4)
        ok, e = correct((ref.to(torch.bfloat16), ids, ref, ids.double()), None, 1.0)
        self.assertTrue(ok)
        self.assertLess(e, 1.0)
        ok, e = correct(((ref * 1.05).to(torch.bfloat16), ids, ref, ids.double()), None, 1.0)
        self.assertFalse(ok)
        self.assertGreater(e, 1.0)
        ok, e = correct((ref.to(torch.bfloat16), ids + 1, ref, ids.double()), None, 1.0)
        self.assertEqual((ok, e), (False, 4.0))
        self.assertEqual(correct((ref,), None, 1.0), (False, float("inf")))
        nan = ref.clone()
        nan[0] = float("nan")
        self.assertFalse(correct((nan, ids, ref, ids.double()), None, 1.0)[0])


if __name__ == "__main__":
    unittest.main()
