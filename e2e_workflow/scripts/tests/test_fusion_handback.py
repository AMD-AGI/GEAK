"""fusion_handback.py: one hand-back layout for every implementer of a fusion region (no GPU)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fusion_handback as fh  # noqa: E402

SUPPORT = {"phases": ["decode", "target_verify"], "m_range": "1-256", "dtypes": ["bf16"], "refusals": ["prefill"]}
UT_OK = "import sys\nprint('CORRECTNESS: PASS')\nprint('GEAK_WEIGHTED_SPEEDUP=1.25')\nsys.exit(0)\n"
LANE = {"validation_status": "accepted", "final_weighted": 1.3}
STOCK = "def run(x):\n    return x\n"


def _wr(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(data if isinstance(data, str) else json.dumps(data))


def _rd(path):
    with open(path) as f:
        return json.load(f) if path.endswith(".json") else f.read()


def _task(root, meta_extra=None, unittest_src=UT_OK):
    t = os.path.join(root, "task")
    _wr(os.path.join(t, "kernel_src", "fused.py"), STOCK)
    _wr(os.path.join(t, "meta.json"), {"fusion_contract": True, "level": "L1", "candidate_bind": {
        "kind": "rebind", "target": "pkg.m:f", "file": "kernel_src/fused.py"}, **(meta_extra or {})})
    _wr(os.path.join(t, "unittest.py"), unittest_src)
    os.makedirs(os.path.join(t, "controls", "perturb_out"))
    _wr(os.path.join(t, "controls", "controls.json"), {"perturb_out": {"must_fail": ["eager"]}})
    return t


def _lane_patch(root, task):
    """A lane's final_patch.diff: the new kernel plus the hand-back files under kernel_src/_handback/."""
    ws = os.path.join(root, "ws")
    subprocess.run(["cp", "-a", task, ws], check=True)
    git = lambda *a, **k: subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=ws, check=True, **k)
    git("init", "-q"), git("add", "-A"), git("commit", "-qm", "base")
    _wr(os.path.join(ws, "kernel_src", "fused.py"), "def run(x):\n    return x * 1  # fused\n")
    _wr(os.path.join(ws, "kernel_src", "_handback", "support.json"), SUPPORT)
    _wr(os.path.join(ws, "kernel_src", "_handback", "notes.md"), "Delivered C (tuned and fused).\n")
    git("add", "-A")
    patch = os.path.join(root, "final_patch.diff")
    with open(patch, "w") as f:
        git("--no-pager", "diff", "--cached", "HEAD", stdout=f)
    return patch


class HandbackTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.task = _task(self.root)
        self.out = os.path.join(self.root, "handback")

    def problems(self, out=None, **kw):
        return " | ".join(fh.check(self.task, out or self.out, **kw)["problems"])

    def test_assemble_from_a_lane_then_check_leaves_the_task_dir_alone(self):
        res = fh.assemble(self.task, _lane_patch(self.root, self.task), LANE, self.out)
        self.assertTrue(res["ok"], res)
        self.assertIn("# fused", _rd(os.path.join(self.out, "kernel_src", "fused.py")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "kernel_src", "_handback")))
        self.assertEqual(_rd(os.path.join(self.out, "support.json")), SUPPORT)
        self.assertEqual(_rd(os.path.join(self.out, "ut_result.json"))["source"], "kernel_lane")
        chk = fh.check(self.task, self.out)
        self.assertTrue(chk["ok"], chk)
        self.assertEqual((round(chk["speedup"], 6), chk["warnings"]), (1.3, []))
        self.assertEqual(_rd(os.path.join(self.task, "kernel_src", "fused.py")), STOCK)

    def test_without_support_json_rejected_unless_the_region_fills_it_in(self):
        self.assertTrue(fh.assemble(self.task, "", LANE, self.out)["ok"])
        self.assertIn("support.json", self.problems())
        out2 = os.path.join(self.root, "handback2")
        res = fh.assemble(self.task, "", LANE, out2, {"phases": ["decode"], "m_range": "1-64"})
        self.assertTrue(any("derived" in w for w in res["warnings"]))
        sup = _rd(os.path.join(out2, "support.json"))
        self.assertEqual((sup["phases"], sup["m_range"], sup["derived"]), (["decode"], "1-64", True))
        # No final_patch: the lane validated nothing for this tree, so its evidence is re-verified.
        self.assertIn("no --gpu", self.problems(out2))
        self.assertEqual(self.problems(out2, run=True), "")

    def _outside(self, support=SUPPORT, ut=None, src=STOCK):
        _wr(os.path.join(self.out, "kernel_src", "fused.py"), src)
        _wr(os.path.join(self.out, "support.json"), support)
        _wr(os.path.join(self.out, "notes.md"), "outside team\n")
        _wr(os.path.join(self.out, "ut_result.json"), ut or {"correctness": "pass", "speedup": 1.25})

    def test_an_outside_hand_back_is_rerun_and_a_failing_rerun_rejected(self):
        self._outside()
        chk = fh.check(self.task, self.out, run=True)
        self.assertTrue(chk["ok"], chk)
        self.assertEqual((chk["rerun"]["correctness"], chk["rerun"]["speedup"]), ("pass", 1.25))
        self.assertTrue(os.path.isfile(os.path.join(self.out, "ut_result.kf.json")))
        self.task = _task(os.path.join(self.root, "b"), unittest_src="import sys\nsys.exit(1)\n")
        self.assertFalse(fh.check(self.task, self.out, run=True)["ok"])

    def test_code_that_does_not_compile_or_misses_the_bind_file(self):
        self._outside(src="def run(x)\n")
        self.assertIn("does not compile", self.problems())
        os.remove(os.path.join(self.out, "kernel_src", "fused.py"))
        _wr(os.path.join(self.out, "kernel_src", "other.py"), "x = 1\n")
        self.assertIn("candidate_bind.file", self.problems())

    def test_min_speedup_failed_ut_and_support_json_fields(self):
        self.task = _task(os.path.join(self.root, "c"), meta_extra={"acceptance": {"min_speedup": 1.1}})
        self._outside(ut={"correctness": "pass", "speedup": 1.05})
        self.assertIn("min_speedup", self.problems())
        _wr(os.path.join(self.out, "ut_result.json"), {"correctness": "fail", "speedup": 1.5})
        self.assertIn("passing UT", self.problems())
        _wr(os.path.join(self.out, "support.json"), {"phases": [], "refusals": "prefill"})
        for field in ("phases", "refusals", "m_range"):
            self.assertIn(field, self.problems())

    def test_a_multi_rank_hand_back_states_the_ranks_its_ut_runs(self):
        self.task = _task(os.path.join(self.root, "m"), meta_extra={"level": "L3", "mega": True, "required_gpu_count": 4})
        self._outside()
        self.assertIn("required_gpu_count must be 4", self.problems())
        _wr(os.path.join(self.out, "support.json"), {**SUPPORT, "required_gpu_count": 4})
        self.assertEqual(self.problems(run=True), "")
        out2 = os.path.join(self.root, "handback_m")
        fh.assemble(self.task, "", LANE, out2, {"phases": ["decode"], "m_range": "1-64", "required_gpu_count": 4})
        self.assertEqual(_rd(os.path.join(out2, "support.json"))["required_gpu_count"], 4)
        self.assertEqual(self.problems(out2, run=True), "")

    def test_evidence_is_bound_to_the_candidate_and_stale_files_never_survive(self):
        root = os.path.join(self.root, "hb_root")
        a = fh.assemble(self.task, _lane_patch(self.root, self.task), LANE, None, None, root)
        self.assertTrue(a["ok"], a)
        self.assertEqual(a["handback"], os.path.join(root, a["candidate_digest"][:16]))
        self.assertEqual(_rd(os.path.join(a["handback"], "ut_result.json"))["candidate_digest"], a["candidate_digest"])
        self.assertTrue(fh.check(self.task, a["handback"])["ok"])
        # Another candidate (no patch): its own directory, and the first one's evidence is not inherited.
        b = fh.assemble(self.task, "", LANE, None, {"phases": ["decode"], "m_range": "1-64"}, root)
        self.assertNotEqual(a["handback"], b["handback"])
        self.assertNotIn("candidate_digest", _rd(os.path.join(b["handback"], "ut_result.json")))
        self.assertIn("not bound", self.problems(b["handback"]))
        # Same --out reused: emptied first, so an earlier ut_result.json is not kept.
        _wr(os.path.join(self.out, "ut_result.json"), {"correctness": "pass", "speedup": 9.0, "candidate_digest": "x"})
        fh.assemble(self.task, "", LANE, self.out)
        self.assertNotEqual(_rd(os.path.join(self.out, "ut_result.json")).get("final_speedup"), 9.0)
        self.assertNotIn("candidate_digest", _rd(os.path.join(self.out, "ut_result.json")))

    def test_digest_changes_with_the_code_and_a_mismatch_is_reverified(self):
        a = fh.assemble(self.task, _lane_patch(self.root, self.task), LANE, self.out)
        _wr(os.path.join(self.out, "kernel_src", "fused.py"), "def run(x):\n    return x + 0\n")
        self.assertNotEqual(fh.candidate_digest(os.path.join(self.out, "kernel_src")), a["candidate_digest"])
        self.assertIn("not bound", self.problems())
        chk = fh.check(self.task, self.out, run=True)
        self.assertTrue(chk["ok"], chk)
        self.assertEqual(chk["rerun"]["correctness"], "pass")
        self.assertEqual(_rd(os.path.join(self.out, "ut_result.json"))["candidate_digest"], chk["candidate_digest"])
        self.task = _task(os.path.join(self.root, "bad"), unittest_src="import sys\nsys.exit(1)\n")
        _wr(os.path.join(self.out, "kernel_src", "fused.py"), "def run(x):\n    return x - 0\n")
        self.assertIn("re-verifying", self.problems(run=True))

    def test_provisional_or_unpassed_lane_results_are_not_evidence(self):
        for lane in ({**LANE, "provisional": "cand_a"}, {**LANE, "validation_status": "flagged"}):
            out = os.path.join(self.root, f"hb_{len(os.listdir(self.root))}")
            res = fh.assemble(self.task, self._patch(), lane, out)
            self.assertNotIn("candidate_digest", _rd(os.path.join(out, "ut_result.json")))
            self.assertTrue(res["ok"])
            self.assertIn("no --gpu", self.problems(out))

    def _patch(self):
        d = tempfile.mkdtemp(dir=self.root)
        return _lane_patch(d, self.task)

    def test_an_implementer_ut_result_counts_only_with_this_candidates_digest(self):
        ws_root = tempfile.mkdtemp(dir=self.root)
        patch = _lane_patch(ws_root, self.task)
        ws = os.path.join(ws_root, "ws")
        _wr(os.path.join(ws, "kernel_src", "_handback", "ut_result.json"), {"correctness": "pass", "speedup": 3.0,
                                                                            "candidate_digest": "stale"})
        subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
        with open(patch, "w") as f:
            subprocess.run(["git", "--no-pager", "diff", "--cached", "HEAD"], cwd=ws, check=True, stdout=f)
        res = fh.assemble(self.task, patch, LANE, self.out)
        self.assertTrue(any("ut_result.unbound.json" in w for w in res["warnings"]), res)
        ut = _rd(os.path.join(self.out, "ut_result.json"))
        self.assertEqual((ut["source"], ut["candidate_digest"]), ("kernel_lane", res["candidate_digest"]))

    def test_cli_prints_one_json_object(self):
        p = subprocess.run([sys.executable, os.path.join(os.path.dirname(HERE), "fusion_handback.py"), "assemble",
                            "--task-dir", self.task, "--final-patch", _lane_patch(self.root, self.task), "--out",
                            self.out, "--check", "--lane-result", json.dumps(LANE)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(json.loads(p.stdout)["ok"])



class HandbackEdgeTest(unittest.TestCase):
    """The CLI in-process and the refusal branches the end-to-end cases above do not reach."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.task = _task(self.root)
        self.out = os.path.join(self.root, "handback")

    def _outside(self, ut=None):
        _wr(os.path.join(self.out, "kernel_src", "fused.py"), STOCK)
        _wr(os.path.join(self.out, "support.json"), SUPPORT)
        _wr(os.path.join(self.out, "notes.md"), "outside team\n")
        if ut is not None:
            _wr(os.path.join(self.out, "ut_result.json"), ut)

    def test_ranks_and_lane_result_parsing_fall_back_on_bad_input(self):
        self.assertEqual(fh._ranks({"required_gpu_count": "four"}), 1)
        self.assertEqual(fh._ranks({"required_gpu_count": "x", "mega": True}), 2)
        self.assertEqual(fh._loads("{not json", {"d": 1}), {"d": 1})

    def test_the_digest_covers_a_symlink_by_its_target(self):
        ks = os.path.join(self.root, "ks")
        _wr(os.path.join(ks, "a.py"), "x = 1\n")
        os.symlink("a.py", os.path.join(ks, "b.py"))
        d1 = fh.candidate_digest(ks)
        os.remove(os.path.join(ks, "b.py"))
        os.symlink("missing.py", os.path.join(ks, "b.py"))
        self.assertNotEqual(fh.candidate_digest(ks), d1)

    def test_assemble_refuses_a_task_without_kernel_src_and_a_patch_that_does_not_apply(self):
        bare = os.path.join(self.root, "bare")
        os.makedirs(bare)
        res = fh.assemble(bare, "", LANE, self.out)
        self.assertFalse(res["ok"])
        self.assertIn("no kernel_src/", res["problems"][0])
        bad = os.path.join(self.root, "bad.diff")
        _wr(bad, "--- a/kernel_src/nope.py\n+++ b/kernel_src/nope.py\n@@ -1 +1 @@\n-a\n+b\n")
        res = fh.assemble(self.task, bad, LANE, self.out)
        self.assertFalse(res["ok"])
        self.assertIn("does not apply", " ".join(res["problems"]))

    def test_notes_are_taken_from_the_lane_report(self):
        report = os.path.join(self.root, "report.md")
        _wr(report, "# Lane report\nfused the epilogue\n")
        fh.assemble(self.task, "", {**LANE, "report_path": report}, self.out)
        self.assertIn("fused the epilogue", _rd(os.path.join(self.out, "notes.md")))

    def test_check_names_every_missing_piece(self):
        empty_task = os.path.join(self.root, "empty_task")
        os.makedirs(empty_task)
        os.makedirs(self.out)
        probs = " | ".join(fh.check(empty_task, self.out)["problems"])
        for needle in ("no readable meta.json", "kernel_src/ is missing", "notes.md is missing",
                       "ut_result.json is missing or not a JSON object"):
            self.assertIn(needle, probs)
        self.assertIn("no controls/controls.json", " ".join(fh.check(empty_task, self.out)["warnings"]))

    def test_a_flagged_ut_is_a_warning_and_no_speedup_a_problem(self):
        self._outside()
        digest = fh.candidate_digest(os.path.join(self.out, "kernel_src"))
        _wr(os.path.join(self.out, "ut_result.json"), {"correctness": "flagged", "candidate_digest": digest})
        chk = fh.check(self.task, self.out)
        self.assertIn("flagged", " ".join(chk["warnings"]))
        self.assertIn("no speedup", " ".join(chk["problems"]))

    def test_a_rerun_over_the_memory_budget_or_far_from_the_claimed_speedup(self):
        self.task = _task(os.path.join(self.root, "mem"), meta_extra={"acceptance": {"max_extra_mem_mb": 100}},
                          unittest_src="print('GEAK_WEIGHTED_SPEEDUP=2.0')\nprint('GEAK_EXTRA_MEM_MB=512')\n")
        self._outside()
        digest = fh.candidate_digest(os.path.join(self.out, "kernel_src"))
        _wr(os.path.join(self.out, "ut_result.json"), {"correctness": "pass", "speedup": 1.2, "extra_mem_mb": 10,
                                                       "candidate_digest": digest})
        chk = fh.check(self.task, self.out, run=True)
        self.assertIn("re-run: extra device memory 512 MB", " ".join(chk["problems"]))
        self.assertIn("differs from ut_result.json", " ".join(chk["warnings"]))

    def test_a_hung_unittest_is_a_failed_rerun(self):
        self.task = _task(os.path.join(self.root, "hang"), unittest_src="import time\ntime.sleep(30)\n")
        self._outside()
        res = fh._run_unittest(self.task, self.out, "", 1)
        self.assertEqual((res["exit_code"], res["correctness"], res["speedup"]), (-1, "fail", 0.0))

    def test_a_gpu_spec_runs_the_unittest_under_the_gpu_lock(self):
        calls = []
        real = fh.subprocess.run

        def fake(cmd, **kw):
            calls.append(cmd)
            return real([sys.executable, "-c", "print('GEAK_GEOMEAN_SPEEDUP=1.5')"], **kw)
        self._outside()
        fh.subprocess.run = fake
        try:
            res = fh._run_unittest(self.task, self.out, "3", 60)
        finally:
            fh.subprocess.run = real
        lock = os.path.join(os.path.dirname(HERE), "..", "..", "kernel_workflow", "scripts", "gpu_lock.sh")
        if os.path.isfile(lock):
            self.assertEqual(calls[0][:3], ["bash", lock, "3"])
        self.assertEqual(res["speedup"], 1.5)

    def test_main_assemble_check_and_check_in_process(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fh.main(["assemble", "--task-dir", self.task, "--final-patch", _lane_patch(self.root, self.task),
                          "--out", self.out, "--check", "--lane-result", json.dumps(LANE)])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertTrue(json.loads(buf.getvalue())["ok"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fh.main(["check", "--task-dir", self.task, "--handback", self.out])
        self.assertEqual((rc, json.loads(buf.getvalue())["ok"]), (0, True))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fh.main(["assemble", "--task-dir", self.task, "--out-root", os.path.join(self.root, "r"),
                          "--region", json.dumps({"phases": ["decode"], "m_range": "1-64"})])
        self.assertEqual(rc, 0, buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fh.main(["check", "--task-dir", self.task, "--handback", os.path.join(self.root, "nope")])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
