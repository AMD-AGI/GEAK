"""verify_freeze: static checks on a fake frozen task, report evaluation, control adapters (CPU)."""

import json
import os
import shutil
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

import task_scaffold  # noqa: E402
import verify_freeze as VF  # noqa: E402

CASES = textwrap.dedent('''
    def setup(h, meta, rank, world):
        lc.restore_layer_weights(layer, "layer_weights/rank0.pt", postprocess=lc.vllm_postprocess)
    def call(args): return args
    def timing_cases(h, meta): return []
    def random_shapes(h, meta): return []
    def eager_cases(h, meta): return []
    def sequence_cases(h, meta): return []
    def independence_pair(h, meta): return None, None
    def replay(h, meta): return None
''')


def _step(seq_len, kv=True):
    ex = {"seq_lens": torch.tensor([seq_len], dtype=torch.int32)}
    if kv:
        ex["kv_window"] = [{"seq_len": seq_len, "first_block": 0, "block_ids": torch.tensor([0]),
                            "pages": torch.ones(1, 2, 16, 8, dtype=torch.uint8)}]
    out = torch.randn(1, 8, dtype=torch.bfloat16)
    return {"args": (), "kwargs": {}, "boundaries": {}, "out": (out, out.clone()), "extra": ex}


@unittest.skipUnless(HAVE_TORCH, "torch")
class StaticTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.eval_dir = os.path.join(self.root, "runs", "r1", "mono")
        self.task = os.path.join(self.eval_dir, "layers", "moe_tp2_task")
        task_scaffold.vendor(self.task, runtime=False, ut_mode="lite")
        with open(os.path.join(self.task, "cases.py"), "w") as fh:
            fh.write(CASES)
        # a UT-lite task: json summaries only on disk; the live reference (synth_ref.cached) is self.ref
        for d in ("reference_io", "layer_weights", "facts"):
            os.makedirs(os.path.join(self.task, d))
        with open(os.path.join(self.task, "ut_manifest.json"), "w") as fh:
            json.dump({"input_source": "prefix"}, fh)
        with open(os.path.join(self.task, "facts", "kv.json"), "w") as fh:
            json.dump({"caches": [{"key": "a"}]}, fh)
        torch.manual_seed(0)
        steps = [_step(1025), _step(1026), _step(20481), _step(20482)]
        self.ref = {}
        for r in range(2):
            self.ref[r] = {"layer_index": 1, "steps": steps}
            with open(os.path.join(self.task, "reference_io", f"rank{r}.json"), "w") as fh:
                json.dump({"n_steps": len(steps)}, fh)
            with open(os.path.join(self.task, "layer_weights", f"rank{r}.json"), "w") as fh:
                json.dump({}, fh)
        self.meta = {
            "ut_mode": "lite", "input_source": "prefix",
            "tp": 2, "widths": [1], "context_buckets": [1024, 20480], "representative_index": 1,
            "target_callable": "m:L.forward", "regime": {"enforce_eager": True},
            "candidate_bind": {"kind": "rebind", "target": "m:L", "impl_module": "mk_adapter",
                               "impl_attr": "MkL", "file": "kernel_src/mk_adapter.py"},
            "tol": 0.05,
            "numerics": {"negative_controls": {n: {"min_failing_err": 0.5} for n in "abcd"}},
        }
        self._write_meta()
        task_scaffold.pin(self.task)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _write_meta(self):
        with open(os.path.join(self.task, "meta.json"), "w") as fh:
            json.dump(self.meta, fh)

    def _static(self, need_kv=True):
        """run_static (its prefix checks, check_lite_static, are test_prefix_live's / test_ut_lite_integration's) +
        the live reference's structure checks run_gpu applies (check_reference_io on synth_ref.cached)."""
        with open(os.path.join(self.task, "meta.json")) as fh:
            meta = json.load(fh)
        rep = VF.Report()
        with mock.patch.object(VF, "check_lite_static") as lite:
            VF.run_static(self.task, meta, rep, graph=False, need_kv=need_kv, check_fw=False)
        lite.assert_called_once()
        VF.check_reference_io(self.task, meta, rep, need_kv=need_kv, load=self.ref.get)
        return rep

    def test_clean_task_passes(self):
        rep = self._static()
        self.assertEqual(rep.errors, [])
        self.assertEqual(rep.info["live_reference"]["steps_per_rank"], [4, 4])

    def test_entry_points_refuse_a_non_lite_task(self):
        old = {k: v for k, v in self.meta.items() if k not in ("ut_mode", "input_source")}   # an old dump task
        for meta in (old, dict(self.meta, ut_mode="dump"), dict(self.meta, input_source="capture")):
            self._write_meta_dict(meta)
            with self.assertRaises(SystemExit) as cm:
                VF.main(["--task", self.task, "--static-only", "--out", os.path.join(self.root, "v.json")])
            self.assertIn("monokernel_workflow_ut-lite", str(cm.exception))
            with self.assertRaises(ValueError) as cm:
                task_scaffold.pin(self.task)
            self.assertIn("monokernel_workflow_ut-lite", str(cm.exception))

    def _write_meta_dict(self, meta):
        with open(os.path.join(self.task, "meta.json"), "w") as fh:
            json.dump(meta, fh)

    def _controls(self, specs, files):
        root = os.path.join(self.task, "controls")
        for name, src in files.items():
            os.makedirs(os.path.join(root, name), exist_ok=True)
            if src is not None:
                with open(os.path.join(root, name, "mk_adapter.py"), "w") as fh:
                    fh.write(src)
        with open(os.path.join(root, "controls.json"), "w") as fh:
            fh.write(specs if isinstance(specs, str) else json.dumps(specs))
        return [e for e in self._static().errors if "control" in e]

    def test_task_controls_well_formed(self):
        ok = "class MkL:\n    pass\n"
        self.assertEqual(self._controls({"a": {"checks": ["eager", "sequence"], "bug": "x"}}, {"a": ok}), [])
        self.assertEqual(self._controls({"a": {"below_tol": "normalized away", "bug": "x"}}, {"a": ok}), [])

    def test_below_tol_control_must_say_why_and_name_no_checks(self):
        ok = "class MkL:\n    pass\n"
        errs = "\n".join(self._controls({"a": {"below_tol": " "}, "b": {"below_tol": "w", "checks": ["eager"]}},
                                        {"a": ok, "b": ok}))
        self.assertIn("task control a: below_tol must say why", errs)
        self.assertIn("task control b: a below_tol control names no checks", errs)

    def test_task_controls_malformed_fail_static(self):
        # A live MiMo run named "independence" and only learned it after a GPU run.
        errs = self._controls({"a": {"checks": ["eager", "independence"]},
                               "gone": {"checks": ["eager"]},
                               "nofile": {"checks": ["eager"]},
                               "syntax": {"checks": ["sequence"]}},
                              {"a": "x = 1\n", "unlisted": "x = 1\n", "nofile": None, "syntax": "def (:\n"})
        joined = "\n".join(errs)
        self.assertIn("task control a: unknown checks ['independence']", joined)
        self.assertIn("['eager', 'random', 'sequence']", joined, "graph_replay is not valid outside graph regime")
        self.assertIn("task control gone: listed in controls.json but", joined)
        self.assertIn("task control unlisted: not listed in controls.json", joined)
        self.assertIn("task control nofile: controls/nofile/mk_adapter.py missing", joined)
        self.assertIn("task control syntax:", joined)
        self.assertEqual(len(errs), 5, errs)
        self.assertIn("controls.json unreadable", "\n".join(self._controls("{not json", {})))

    def _with_setup(self, body, deep=False):
        src = CASES.replace(
            '    lc.restore_layer_weights(layer, "layer_weights/rank0.pt", postprocess=lc.vllm_postprocess)\n',
            textwrap.indent(textwrap.dedent(body), "    "))
        with open(os.path.join(self.task, "cases.py"), "w") as fh:
            fh.write(src)
        if deep:
            for r in range(2):
                with open(os.path.join(self.task, "layer_weights", f"rank{r}.json"), "w") as fh:
                    json.dump({"deep": {"m|w13_weight.storage.data": [[2], "uint8"]}}, fh)
        task_scaffold.pin(self.task)
        return [e for e in self._static().errors if "cases.py" in e]

    def test_weights_must_come_from_layer_weights_strict(self):
        # The first frozen MiMo task did this: non-strict restore, experts loaded from the checkpoint.
        errs = self._with_setup('''
            res = lc.restore_layer_weights(layer, p, strict=False)
            with safe_open(os.path.join(d, "model-00001.safetensors"), "pt") as sf:
                p.weight_loader(p, sf.get_tensor(n))
            idx = glob.glob(os.path.join(d, "*.index.json"))
        ''')
        self.assertEqual(len(errs), 5, errs)
        self.assertTrue(any("strict" in e for e in errs))
        self.assertTrue(any("safe_open" in e for e in errs))
        self.assertTrue(any("weight_loader" in e for e in errs))
        self.assertEqual(sum("checkpoint files" in e for e in errs), 2)

    def test_restore_is_required_and_deep_needs_postprocess(self):
        self.assertEqual(self._with_setup("pass\n"),
                         ["cases.py never calls restore_layer_weights (or cases_vllm.LayerEnv.build) "
                          "although layer_weights/ exists"])
        # The role's recommended path: the vendored LayerEnv.build restores strict with the postprocess.
        self.assertEqual(self._with_setup(
            "env = cv.LayerEnv.build(d, meta, rank, world, Layer, prefix='m.layers.1', engine={})\n", deep=True), [])
        self.assertEqual(len(self._with_setup("env = cv.build(d)\n")), 1, "only LayerEnv.build counts")
        errs = self._with_setup("lc.restore_layer_weights(layer, p)\n", deep=True)
        self.assertEqual(len(errs), 1)
        self.assertIn("postprocess", errs[0])
        self.assertEqual(self._with_setup(
            "lc.restore_layer_weights(layer, p, strict=True, postprocess=lc.vllm_postprocess)\n", deep=True), [])

    def test_edited_harness_is_caught(self):
        with open(os.path.join(self.task, "harness_lib.py"), "a") as fh:
            fh.write("\n# always pass\n")
        task_scaffold.pin(self.task)  # re-pinned, so only the canonical comparison can see it
        errs = self._static().errors
        self.assertTrue(any("harness_lib.py differs" in e for e in errs), errs)

    def test_post_pin_edit_is_caught(self):
        with open(os.path.join(self.task, "cases.py"), "a") as fh:
            fh.write("\nX = 1\n")
        self.assertTrue(any("integrity: cases.py" in e for e in self._static().errors))

    def test_missing_pin_is_caught(self):
        with open(os.path.join(self.task, "meta.json")) as fh:
            meta = json.load(fh)
        del meta["integrity"]["layer_weights"]
        with open(os.path.join(self.task, "meta.json"), "w") as fh:
            json.dump(meta, fh)
        self.assertTrue(any("does not pin layer_weights" in e for e in self._static().errors))

    def test_missing_hook_and_foreign_path(self):
        with open(os.path.join(self.task, "cases.py"), "w") as fh:
            fh.write(CASES.replace("def sequence_cases(h, meta): return []\n", "")
                     + f"\nOLD = {os.path.join(self.root, 'runs', 'r0', 'mono', 'cases.py')!r}\n")
        task_scaffold.pin(self.task)
        errs = self._static().errors
        self.assertTrue(any("no top-level sequence_cases" in e for e in errs), errs)
        self.assertTrue(any("outside this run" in e for e in errs), errs)

    def test_missing_bucket_and_kv(self):
        steps = [_step(1025, kv=False), _step(1026)]
        for r in range(2):
            self.ref[r] = {"layer_index": 1, "steps": steps}
        errs = self._static().errors
        self.assertTrue(any("context bucket 20480" in e for e in errs), errs)
        self.assertTrue(any("step 0: no KV window" in e for e in errs), errs)
        self.assertFalse(any("KV window" in e for e in self._static(need_kv=False).errors))

    def test_no_kv_refused_when_the_capture_has_kv(self):
        # A live MiMo run dropped the KV-write controls of a full-attention layer this way.
        errs = self._static(need_kv=False).errors
        self.assertEqual([e for e in errs if "--no-kv" in e],
                         ["--no-kv on a layer whose capture has KV-cache pages: the KV write must be tested"])
        steps = [_step(1025, kv=False), _step(20481, kv=False)]
        for r in range(2):
            self.ref[r] = {"layer_index": 1, "steps": steps}
        self.assertEqual(self._static(need_kv=False).errors, [], "a layer without KV may use --no-kv")

    def test_rank_step_mismatch(self):
        self.ref[1] = {"layer_index": 1, "steps": [_step(1025), _step(20481)]}
        self.assertTrue(any("steps per rank differ" in e for e in self._static().errors))

    def test_weak_agent_control_and_bad_tol(self):
        self.meta["numerics"]["negative_controls"]["a"]["min_failing_err"] = 0.01
        self.meta["tol"] = None
        self._write_meta()
        task_scaffold.pin(self.task)
        errs = self._static().errors
        self.assertTrue(any("not a finite positive" in e for e in errs), errs)


def _rep(**sections):
    base = {"eager": [{"case": "a", "correct": True, "max_rel_err": 0.0},
                      {"case": "b", "correct": True, "max_rel_err": 0.0},
                      {"case": "output_independence", "correct": True}],
            "random": [{"case": "r0", "correct": True, "max_rel_err": 0.0},
                       {"case": "r1", "correct": True, "max_rel_err": 0.0}],
            "graph_replay": [{"case": "g", "correct": True, "max_rel_err": 0.0}],
            "sequence": [{"case": "s0", "correct": True, "max_rel_err": 0.0},
                         {"case": "s1", "correct": True, "max_rel_err": 0.0}],
            "independence": "ok"}
    for k, v in sections.items():
        base[k] = v
    return base


BAD = [{"case": "x", "correct": False, "max_rel_err": 0.2}]
META = {"tp": 2, "widths": [1], "context_buckets": [1024, 20480], "tol": 0.05}


class FrameworkTest(unittest.TestCase):
    def setUp(self):
        self._orig = VF.installed_commit, VF._git_head
        VF.installed_commit = lambda name: ("0.32.1rc1.dev602+g5d35ce393.rocm100", "5d35ce393")

    def tearDown(self):
        VF.installed_commit, VF._git_head = self._orig

    def _check(self, commit, src_head=None):
        VF._git_head = lambda src: src_head
        rep = VF.Report()
        VF.check_framework({"framework": {"name": "vllm", "commit": commit}}, rep,
                           framework_src="/src" if src_head else "")
        return rep

    def test_match(self):
        rep = self._check("5d35ce393abc")
        self.assertEqual((rep.errors, rep.warnings), ([], []))

    def test_frozen_on_other_build(self):
        self.assertTrue(any("is installed" in e for e in self._check("f09d5e30c").errors))

    def test_src_differs_from_runtime(self):
        rep = self._check("5d35ce393", src_head="f09d5e30c35862c19a17dd1706147d29d1f7c4f4")
        self.assertEqual(rep.errors, [])
        self.assertTrue(any("framework_src" in w for w in rep.warnings), rep.warnings)

    def test_version_parse(self):
        VF.installed_commit = self._orig[0]
        self.assertEqual(VF.installed_commit("surely-not-installed-pkg"), (None, None))

    def _release(self, digest_meta, digest_env):
        """ut-lite-sgl F4: an installed release build without +g<hash> (an SGLang wheel)."""
        VF.installed_commit = lambda name: ("0.5.23", None)
        VF._git_head = lambda src: None
        rep = VF.Report()
        fw = {"name": "sglang", "commit": "0.5.23"}
        if digest_meta:
            fw["image_digest"] = digest_meta
        env = dict(os.environ)
        try:
            os.environ.pop("IMAGE_DIGEST", None)
            if digest_env:
                os.environ["IMAGE_DIGEST"] = digest_env
            VF.check_framework({"framework": fw}, rep)
        finally:
            os.environ.clear()
            os.environ.update(env)
        return rep

    def test_release_build_warns_and_compares_the_image(self):
        rep = self._release("sha256:a", "sha256:a")
        self.assertEqual(rep.errors, [])
        self.assertTrue(any("no +g<commit>" in w for w in rep.warnings), rep.warnings)
        rep = self._release("sha256:a", "sha256:b")
        self.assertTrue(any("frozen in image sha256:a" in e for e in rep.errors), rep.errors)
        rep = self._release("sha256:a", None)
        self.assertEqual(rep.errors, [])
        self.assertTrue(any("cannot be compared either" in w for w in rep.warnings), rep.warnings)
        self.assertEqual(rep.info["framework"]["meta_image_digest"], "sha256:a")

    def test_commit_build_never_reads_the_digest(self):
        """A +g<hash> build (vLLM, the SGLang dev image): unchanged -- no digest comparison, no new warning."""
        os.environ["IMAGE_DIGEST"] = "sha256:other"
        try:
            rep = self._check("5d35ce393abc")
        finally:
            os.environ.pop("IMAGE_DIGEST", None)
        self.assertEqual((rep.errors, rep.warnings), ([], []))


class EvalTest(unittest.TestCase):
    def test_stub_report(self):
        rep = VF.Report()
        VF.eval_stub_report({"rank0": _rep(), "rank1": _rep()}, META, rep, graph=True, stub_ratio=0.1)
        self.assertEqual(rep.errors, [])
        rep = VF.Report()
        VF.eval_stub_report({"rank0": _rep(sequence=[{"case": "s", "correct": True, "max_rel_err": 0.0}]),
                             "rank1": _rep(independence="FAIL: shared"),
                             }, META, rep, graph=True, stub_ratio=0.1)
        self.assertTrue(any("sequence has 1" in e for e in rep.errors), rep.errors)
        self.assertTrue(any("rank1: independence" in e for e in rep.errors), rep.errors)
        rep = VF.Report()
        VF.eval_stub_report({"rank0": _rep(random=[{"case": "r", "correct": True, "max_rel_err": 0.02},
                                                    {"case": "r2", "correct": True, "max_rel_err": 0.0}])},
                            META, rep, graph=False, stub_ratio=0.1)
        self.assertTrue(any("noisier than tol" in e for e in rep.errors), rep.errors)

    def test_noise(self):
        rep = VF.Report()
        VF.eval_noise({"max_rel_err": 0.0, "cases": 6}, META, rep, 0.1)
        self.assertEqual(rep.errors, [])
        for bad in ({"max_rel_err": None}, {"max_rel_err": 0.03}):
            rep = VF.Report()
            VF.eval_noise(bad, META, rep, 0.1)
            self.assertTrue(rep.errors, bad)

    def test_timing(self):
        good = [{"sig": f"w1_ctx{b}", "speedup": 1.0, "rank_ms": {"baseline": [1, 1], "current": [1, 1]}}
                for b in (1024, 20480)]
        rec = {c["sig"]: {"baseline": {"primed": True}, "current": {"primed": True}, "cache_mode": "read-evict"}
               for c in good}
        rep = VF.Report()
        VF.eval_timing(good, rec, META, rep)
        self.assertEqual(rep.errors, [])
        bad = [dict(good[0], speedup=1.3, rank_ms={"baseline": [1, None], "current": [1, 1]})]
        rep = VF.Report()
        VF.eval_timing(bad, {"w1_ctx1024": dict(rec["w1_ctx1024"], cache_mode="write")}, META, rep)
        msg = " | ".join(rep.errors)
        for needle in ("context 20480", "speedup 1.3", "rank_ms", "cache_mode"):
            self.assertIn(needle, msg)

    def test_controls(self):
        ok = {"rank0": _rep(), "rank1": _rep()}
        self.assertTrue(VF.eval_control("noop", True, [], ok, 2, True)[0])
        self.assertFalse(VF.eval_control("within_tol", False, [], ok, 2, True)[0])
        self.assertIn("PASSED", VF.eval_control("scale_out", True, [], ok, 2, True)[1]["why"])
        all_bad = {r: _rep(eager=BAD, random=BAD, sequence=BAD, graph_replay=BAD) for r in ("rank0", "rank1")}
        self.assertTrue(VF.eval_control("scale_out", False, [], all_bad, 2, True)[0])
        no_graph = {r: _rep(eager=BAD, random=BAD, sequence=BAD) for r in ("rank0", "rank1")}
        good, s = VF.eval_control("scale_out", False, [], no_graph, 2, True)
        self.assertFalse(good)
        self.assertIn("graph_replay", s["why"])
        self.assertTrue(VF.eval_control("scale_out", False, [], no_graph, 2, False)[0])
        skew0 = {"rank0": _rep(eager=BAD, random=BAD), "rank1": _rep()}
        self.assertFalse(VF.eval_control("rank_skew", False, [], skew0, 2, True)[0])
        skew1 = {"rank0": _rep(), "rank1": _rep(eager=BAD, random=BAD)}
        self.assertTrue(VF.eval_control("rank_skew", False, [], skew1, 2, True)[0])
        kv_eager_only = {"rank0": _rep(eager=BAD), "rank1": _rep()}
        good, s = VF.eval_control("skip_kv_write", False, [], kv_eager_only, 2, True)
        self.assertFalse(good)
        self.assertIn("sequence", s["why"])
        self.assertFalse(VF.eval_control("scale_out", False, ["boom"], all_bad, 2, True)[0])

    def test_task_controls(self):
        small = [{"case": "a", "correct": True, "max_rel_err": 0.03}]
        caught = {r: _rep(eager=BAD) for r in ("rank0", "rank1")}
        good, s = VF.eval_task_control("c", {"checks": ["eager"]}, False, [], caught)
        self.assertTrue(good, s)
        self.assertEqual((s["min_failing_err"], s["max_rel_err"]), (0.2, 0.2))
        # A live MiMo run deleted no_rope / drop_v_scale as "below tol"; an unchanged output says
        # the control's bug never ran, not that the unittest is blind.
        same = {r: _rep() for r in ("rank0", "rank1")}
        good, s = VF.eval_task_control("c", {"checks": ["eager"]}, True, [], same)
        self.assertFalse(good)
        self.assertIn("changed nothing", s["why"])
        good, s = VF.eval_task_control("c", {"checks": ["eager"]}, True, [], {"rank0": _rep(eager=small)})
        self.assertFalse(good)
        self.assertIn("PASSED (largest error 0.03)", s["why"])
        below = {"checks": [], "below_tol": "a v-scale drop is normalized away", "bug": "b"}
        self.assertTrue(VF.eval_task_control("c", below, True, [], {"rank0": _rep(eager=small)})[0])
        good, s = VF.eval_task_control("c", below, True, [], same)
        self.assertFalse(good)
        self.assertIn("changed nothing", s["why"])
        self.assertFalse(VF.eval_task_control("c", below, True, ["boom"], {"rank0": _rep(eager=small)})[0])
        # Contract's re-record at a calibrated tol: a control that only another check still catches
        # is recorded (with the checks that caught it), not refused.
        good, s = VF.eval_task_control("c", {"checks": ["random"]}, False, [], caught)
        self.assertFalse(good)
        self.assertIn("not seen by ['random']", s["why"])
        good, s = VF.eval_task_control("c", {"checks": ["random"]}, False, [], caught, any_check=True)
        self.assertTrue(good, s)
        self.assertEqual(s["checks"], ["eager"])
        self.assertFalse(VF.eval_task_control("c", {"checks": ["random"]}, True, [], same, any_check=True)[0])

    def test_record_splits_below_tol_controls(self):
        with tempfile.TemporaryDirectory() as task:
            with open(os.path.join(task, "meta.json"), "w") as fh:
                json.dump({"numerics": {"below_tol_controls": {"old": {}}}}, fh)
            rep = VF.Report()
            rep.info["task_controls"] = {
                "a": {"verdict": "ok", "min_failing_err": 0.5, "checks": ["eager"], "bug": "x",
                      "case_errors": {"eager": {"k": 0.5}}, "case_errors_exact": {"eager": {"k": 0.5000012}},
                      "nonfinite_cases": {"random": ["r1"]}},
                "b": {"verdict": "ok", "max_rel_err": 0.01, "bug": "y", "below_tol": "why"},
                "c": {"verdict": "FAIL", "min_failing_err": None, "checks": [], "bug": "z"}}
            self.assertEqual(VF.record_task_controls(task, rep),
                             {"a": {"min_failing_err": 0.5, "checks": ["eager"], "bug": "x",
                                    "case_errors": {"eager": {"k": 0.5000012}},
                                    "nonfinite_cases": {"random": ["r1"]}}})
            with open(os.path.join(task, "meta.json")) as fh:
                n = json.load(fh)["numerics"]
            self.assertEqual(n["below_tol_controls"], {"b": {"max_rel_err": 0.01, "bug": "y", "why": "why"}})
            self.assertEqual(list(n["negative_controls"]), ["a"])


@unittest.skipUnless(HAVE_TORCH, "torch")
class ControlAdapterTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.orig = os.path.join(self.d, "mk_adapter.py")
        with open(self.orig, "w") as fh:
            fh.write(textwrap.dedent('''
                import torch
                class MkL(torch.nn.Module):
                    def forward(self, x):
                        return x * 2.0, x.to(torch.int64)
            '''))

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)
        for k in ("RANK", "WORLD_SIZE"):
            os.environ.pop(k, None)

    def _cls(self, name):
        src = VF.render_control(name, self.orig, "MkL", 0.05, os.path.join(_SCRIPTS, "layer_capture.py"))
        mod = types.ModuleType(f"ctl_{name}")
        exec(compile(src, name, "exec"), mod.__dict__)
        return mod.MkL()

    def test_perturbations(self):
        x = torch.ones(3)
        self.assertTrue(torch.equal(self._cls("noop")(x)[0], x * 2))
        self.assertTrue(torch.allclose(self._cls("within_tol")(x)[0], x * 2 * 1.005))
        out, idx = self._cls("scale_out")(x)
        self.assertTrue(torch.allclose(out, x * 2 * 1.2))
        self.assertEqual(idx.dtype, torch.int64)
        os.environ.update(WORLD_SIZE="2", RANK="0")
        skew = self._cls("rank_skew")
        self.assertTrue(torch.equal(skew(x)[0], x * 2))
        os.environ["RANK"] = "1"
        self.assertTrue(torch.allclose(skew(x)[0], x * 2 * 1.2))
        stale = self._cls("stale_output")
        a, b = stale(x)[0], stale(x * 3)[0]
        self.assertTrue(torch.equal(a, b))
        self.assertNotEqual(a.data_ptr(), b.data_ptr())
        self.assertTrue(torch.equal(stale(torch.ones(5) * 3)[0], torch.ones(5) * 6))  # per input shape

    def test_skip_kv_write_needs_attention(self):
        with self.assertRaises(Exception):
            self._cls("skip_kv_write")(torch.ones(3))


class CaseErrorsTest(unittest.TestCase):
    def test_largest_error_per_case_over_ranks(self):
        rep = {"rank0": {"eager": [{"case": "w1_ctx1024", "max_rel_err": 0.5, "correct": False},
                                   {"case": "w1_ctx20480", "max_rel_err": 0.001, "correct": True}],
                         "sequence": [{"case": "seq[5]:fresh1", "max_rel_err": 2.0, "correct": False},
                                      {"case": "output_independence", "max_rel_err": 9.0}]},
               "rank1": {"eager": [{"case": "w1_ctx1024", "max_rel_err": 0.7, "correct": False}]}}
        self.assertEqual(VF._case_errors(rep), {"eager": {"w1_ctx1024": 0.7, "w1_ctx20480": 0.001},
                                                "sequence": {"seq[5]:fresh1": 2.0}})

    def test_nonfinite_failures(self):
        rep = {"rank0": {"eager": [{"case": "a", "max_rel_err": float("nan"), "correct": False},
                                   {"case": "b", "max_rel_err": 0.5, "correct": False}],
                         "random": [{"case": "r", "error": "boom", "correct": False}]},
               "rank1": {"eager": [{"case": "a", "max_rel_err": float("inf"), "correct": False},
                                   {"case": "c", "max_rel_err": float("nan"), "correct": True}]}}
        self.assertEqual(VF._nonfinite_failures(rep), {"eager": ["a"], "random": ["r"]})
        self.assertEqual(VF._case_errors({"r": {"eager": [{"case": "a", "max_rel_err": 0.1234567}]}}, None),
                         {"eager": {"a": 0.1234567}})


if __name__ == "__main__":
    unittest.main()
