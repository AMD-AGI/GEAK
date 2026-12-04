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

    def problems(self, out=None):
        return " | ".join(fh.check(self.task, out or self.out)["problems"])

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
        self.assertEqual(self.problems(out2), "")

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
        self.assertEqual(self.problems(), "")
        out2 = os.path.join(self.root, "handback_m")
        fh.assemble(self.task, "", LANE, out2, {"phases": ["decode"], "m_range": "1-64", "required_gpu_count": 4})
        self.assertEqual(_rd(os.path.join(out2, "support.json"))["required_gpu_count"], 4)
        self.assertEqual(self.problems(out2), "")

    def test_cli_prints_one_json_object(self):
        p = subprocess.run([sys.executable, os.path.join(os.path.dirname(HERE), "fusion_handback.py"), "assemble",
                            "--task-dir", self.task, "--final-patch", _lane_patch(self.root, self.task), "--out",
                            self.out, "--check", "--lane-result", json.dumps(LANE)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(json.loads(p.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
