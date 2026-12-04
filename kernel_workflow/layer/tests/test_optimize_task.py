"""CPU tests of ``fuse_gate.py optimize-task`` (design §6.3, D6): the Optimize lane's kernel_path.

A frozen lite layer task (task_scaffold vendor + pin) becomes a dir of links to it, with a writable kernel_src/, a
read-only seed_src/ and meta.perf_baseline; the frozen pins still verify there and in a lane workspace made from it
(the lane's own materialize_workspace.sh), and the frozen task is never written.
"""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
_LANE_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "scripts")   # <GEAK>/kernel_workflow/scripts
sys.path.insert(0, _SCRIPTS)

import fuse_gate as G  # noqa: E402
import task_scaffold  # noqa: E402
import mp_harness as mp  # noqa: E402  (last: importing it drops the scripts dir from sys.path)

ADAPTER = '''import os
import sys

_KS = os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "kernel_src")
if _KS not in sys.path:
    sys.path.insert(0, _KS)

from m import L as _Base


class MkL(_Base):
    def forward(self, x):
        return super().forward(x)
'''


def snapshot(root):
    """Every path under ``root`` (links not followed) -> (mode, link target or content sha256)."""
    out = {}
    for d, dirs, fs in os.walk(root):
        for n in dirs + fs:
            p = os.path.join(d, n)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                val = "link:" + os.readlink(p)
            elif stat.S_ISDIR(st.st_mode):
                val = "dir"
            else:
                with open(p, "rb") as fh:
                    val = hashlib.sha256(fh.read()).hexdigest()
            out[os.path.relpath(p, root)] = (st.st_mode, val)
    return out


def make_frozen_task(task):
    """A frozen lite layer task as Freeze leaves it (no GPU): vendored + pinned harness, data dirs, an installed
    seed in kernel_src/ (Contract KV layout), a live-reference cache and the run artifacts of an earlier UT."""
    task_scaffold.vendor(task, runtime=False, ut_mode="lite")
    with open(os.path.join(task, "cases.py"), "w") as fh:
        fh.write("def setup(h, meta, rank, world):\n    pass\n")
    for d, files in {"layer_weights": {"rank0.pt": b"w0", "rank1.pt": b"w1"},
                     "reference_io": {"rank0.json": b"{}"},
                     "facts": {"checkpoint.json": b"{}"},
                     "run": {"requested_kernel.json": b'{"required_gpu_count": 2}'},
                     "cache": {"ref.rank0.0123.pt": b"ref0", "ref.rank0.0123.json": b"{}"},
                     "kernel_src": {"mk_adapter.py": ADAPTER.encode(), "mk_layer.py": b"# fused\n",
                                    "mk_kv_layout.json": b'{"cache": "contract"}'},
                     "baseline_ref": {"m.py.orig": b"orig"},
                     "_cand_overlay": {"sitecustomize.py": b""},
                     "__pycache__": {"x.pyc": b""}}.items():
        os.makedirs(os.path.join(task, d), exist_ok=True)
        for name, body in files.items():
            with open(os.path.join(task, d, name), "wb") as fh:
                fh.write(body)
    for name, body in {"ut_manifest.json": b'{"input_source": "prefix"}', "_baseline_random.rank0.pt": b"x",
                       "README.md": b"frozen\n"}.items():
        with open(os.path.join(task, name), "wb") as fh:
            fh.write(body)
    meta = {"ut_mode": "lite", "input_source": "prefix", "tp": 2, "layer_kind": "layer",
            "target_callable": "m:L.forward",
            "candidate_bind": {"kind": "rebind", "target": "m:L", "impl_module": "mk_adapter", "impl_attr": "MkL",
                               "file": "kernel_src/mk_adapter.py"}}
    with open(os.path.join(task, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    task_scaffold.pin(task)
    return task


def run_cli(*args):
    p = subprocess.run([sys.executable, os.path.join(_SCRIPTS, "fuse_gate.py"), *args],
                       capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout, p.stderr


class OptimizeTaskTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="mk_opt_task_")
        os.environ["MK_HASH_CACHE"] = os.path.join(self.root, "hash_cache")
        self.task = make_frozen_task(os.path.join(self.root, "frozen", "layer"))
        self.out = os.path.join(self.root, "eval", "optimize", "layer", "task")
        self.before = snapshot(self.task)

    def tearDown(self):
        os.environ.pop("MK_HASH_CACHE", None)
        for d, _dirs, fs in os.walk(self.root):        # seed_src files are read-only
            for f in fs:
                p = os.path.join(d, f)
                if not os.path.islink(p):
                    os.chmod(p, 0o644)
        shutil.rmtree(self.root, ignore_errors=True)

    def assertFrozenUntouched(self):
        self.assertEqual(snapshot(self.task), self.before)

    def test_cli_prints_one_json_line(self):
        code, out, err = run_cli("optimize-task", "--task", self.task, "--out", self.out)
        self.assertEqual(code, 0, out + err)
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 1, out)
        r = json.loads(lines[0])
        self.assertTrue(r["ok"])
        self.assertEqual(r["task"], os.path.abspath(self.out))
        self.assertEqual(r["perf_baseline"], {"kind": "kernel_src", "dir": "seed_src", "sha256": r["seed_sha256"]})
        self.assertEqual(r["seed_sha256"], mp.sha256_tree(os.path.join(self.task, "kernel_src")))
        self.assertIn("FUSE_OPTIMIZE_TASK: PASS", err)
        self.assertFrozenUntouched()

    def test_layout(self):
        r = G.optimize_task(self.task, self.out)
        real = os.path.realpath(self.task)
        for name in ("layer_weights", "reference_io", "facts", "run", "ut_manifest.json", "README.md"):
            p = os.path.join(self.out, name)
            self.assertTrue(os.path.islink(p), name)
            self.assertEqual(os.readlink(p), os.path.join(real, name))
            self.assertTrue(os.path.isabs(os.readlink(p)))
        for name in ("kernel_src", "seed_src", "baseline_overlay", "baseline_ref", "cache"):
            p = os.path.join(self.out, name)
            self.assertTrue(os.path.isdir(p) and not os.path.islink(p), name)
        # every top-level .py is a byte-identical copy (a script's resolved dir lands on sys.path)
        for name in os.listdir(self.task):
            if name.endswith(".py"):
                p = os.path.join(self.out, name)
                self.assertFalse(os.path.islink(p), name)
                self.assertEqual(mp.sha256_file(p), mp.sha256_file(os.path.join(self.task, name)), name)
        # run artifacts of the frozen task are not carried
        for name in ("_cand_overlay", "_baseline_random.rank0.pt", "__pycache__"):
            self.assertFalse(os.path.lexists(os.path.join(self.out, name)), name)
        # cache: the reference as links, side files as copies
        self.assertTrue(os.path.islink(os.path.join(self.out, "cache", "ref.rank0.0123.pt")))
        self.assertFalse(os.path.islink(os.path.join(self.out, "cache", "ref.rank0.0123.json")))
        # seed_src == kernel_src == the installed seed; seed files read-only, kernel_src writable
        seed = mp.sha256_tree(os.path.join(self.task, "kernel_src"))
        self.assertEqual(mp.sha256_tree(os.path.join(self.out, "seed_src")), seed)
        self.assertEqual(mp.sha256_tree(os.path.join(self.out, "kernel_src")), seed)
        self.assertFalse(os.stat(os.path.join(self.out, "seed_src", "mk_adapter.py")).st_mode & 0o222)
        self.assertTrue(os.stat(os.path.join(self.out, "kernel_src", "mk_adapter.py")).st_mode & 0o200)
        # meta: the frozen meta + the marker only
        with open(os.path.join(self.task, "meta.json")) as fh:
            frozen = json.load(fh)
        with open(os.path.join(self.out, "meta.json")) as fh:
            meta = json.load(fh)
        self.assertEqual(meta.pop("perf_baseline"), r["perf_baseline"])
        self.assertEqual(meta, frozen)
        self.assertFrozenUntouched()

    def test_pins_and_marker_verify(self):
        G.optimize_task(self.task, self.out)
        meta = mp._meta(self.out)
        self.assertTrue(meta["integrity"])
        self.assertEqual(mp.verify_integrity(self.out, meta, cache=False), [])
        self.assertEqual(mp.ut_mode_error(meta), None)
        pb = mp.perf_baseline(self.out, meta)
        self.assertEqual(pb, meta["perf_baseline"])
        # a seed edited after the build is refused
        p = os.path.join(self.out, "seed_src", "mk_layer.py")
        os.chmod(p, 0o644)
        with open(p, "a") as fh:
            fh.write("# slower\n")
        with self.assertRaisesRegex(RuntimeError, "seed_src/ changed"):
            mp.perf_baseline(self.out, meta)
        self.assertFrozenUntouched()

    def test_idempotent(self):
        r1 = G.optimize_task(self.task, self.out)
        s1 = snapshot(self.out)
        # the lane / a user left edits and junk behind: a re-run replaces the dir
        with open(os.path.join(self.out, "kernel_src", "mk_layer.py"), "a") as fh:
            fh.write("# edited by the lane\n")
        with open(os.path.join(self.out, "junk.txt"), "w") as fh:
            fh.write("x")
        r2 = G.optimize_task(self.task, self.out)
        self.assertEqual(r1, r2)
        self.assertEqual(snapshot(self.out), s1)
        self.assertFalse(os.path.exists(self.out + ".building"))
        self.assertFrozenUntouched()

    def test_new_seed_after_install(self):
        G.optimize_task(self.task, self.out)
        with open(os.path.join(self.task, "kernel_src", "mk_layer.py"), "a") as fh:   # a later install
            fh.write("# walkback winner\n")
        r = G.optimize_task(self.task, self.out)
        self.assertEqual(r["seed_sha256"], mp.sha256_tree(os.path.join(self.task, "kernel_src")))
        self.assertEqual(mp.sha256_tree(os.path.join(self.out, "seed_src")), r["seed_sha256"])

    def test_refusals(self):
        # an unrelated non-empty dir is never replaced
        other = os.path.join(self.root, "other")
        os.makedirs(other)
        with open(os.path.join(other, "keep.txt"), "w") as fh:
            fh.write("x")
        with self.assertRaisesRegex(SystemExit, "not an earlier optimize-task"):
            G.optimize_task(self.task, other)
        self.assertTrue(os.path.isfile(os.path.join(other, "keep.txt")))
        # out inside the task / the task inside out
        with self.assertRaisesRegex(SystemExit, "must not contain each other"):
            G.optimize_task(self.task, os.path.join(self.task, "opt"))
        with self.assertRaisesRegex(SystemExit, "must not contain each other"):
            G.optimize_task(self.task, os.path.dirname(self.task))
        # an Optimize task dir is not a frozen task
        G.optimize_task(self.task, self.out)
        with self.assertRaisesRegex(SystemExit, "itself an Optimize task dir"):
            G.optimize_task(self.out, os.path.join(self.root, "opt2"))
        self.assertFrozenUntouched()

    def test_refuses_task_without_support_or_broken_pins(self):
        # a task vendored before perf_baseline: its unittest would silently time against native
        with open(os.path.join(self.task, "mp_harness.py")) as fh:
            src = fh.read()
        old = src.replace("def perf_baseline(", "def _no_perf_baseline(")
        with open(os.path.join(self.task, "mp_harness.py"), "w") as fh:
            fh.write(old)
        task_scaffold.pin(self.task)
        with self.assertRaisesRegex(SystemExit, "predates meta.perf_baseline"):
            G.optimize_task(self.task, self.out)
        with open(os.path.join(self.task, "mp_harness.py"), "w") as fh:
            fh.write(src)
        # pins no longer hold
        with self.assertRaisesRegex(SystemExit, "fails its own pins"):
            G.optimize_task(self.task, self.out)
        self.assertFalse(os.path.lexists(self.out))

    def test_refuses_non_lite_task(self):
        with open(os.path.join(self.task, "meta.json")) as fh:
            meta = json.load(fh)
        meta.pop("ut_mode")
        with open(os.path.join(self.task, "meta.json"), "w") as fh:
            json.dump(meta, fh)
        with self.assertRaisesRegex(SystemExit, "not lite"):
            G.optimize_task(self.task, self.out)

    def test_seed_bound_like_the_candidate(self):
        """mp_harness's timing baseline on the Optimize task dir: the seed through the task's own
        harness_lib.build_candidate_overlay (overlay_setup add-rebind), as kernel_src is for the candidate."""
        G.optimize_task(self.task, self.out)
        with open(os.path.join(self.out, "kernel_src", "mk_adapter.py"), "a") as fh:
            fh.write("# candidate edit\n")
        meta = mp._meta(self.out)
        h = mp._load("harness_lib", os.path.join(self.out, "harness_lib.py"))
        seed = mp.seed_task(self.out, mp.perf_baseline(self.out, meta))
        try:
            _, sov = h.build_candidate_overlay(seed, meta)
            _, cov = h.build_candidate_overlay(self.out, meta)
            for ov, want in ((sov, ADAPTER), (cov, ADAPTER + "# candidate edit\n")):
                with open(os.path.join(ov, "mk_adapter.py")) as fh:
                    self.assertEqual(fh.read(), want)
                with open(os.path.join(ov, "_overlay_manifest.json")) as fh:
                    self.assertEqual([r["target"] for r in json.load(fh)["rebinds"]], ["m:L"])
                self.assertEqual(mp.candidate_kv_layout(ov), "contract")
            self.assertTrue(G._within(sov, seed) and not G._within(sov, self.out))
        finally:
            shutil.rmtree(seed)
        self.assertTrue(os.path.isdir(os.path.join(self.out, "seed_src")))
        self.assertFrozenUntouched()

    @unittest.skipUnless(os.path.isfile(os.path.join(_LANE_SCRIPTS, "materialize_workspace.sh"))
                         and shutil.which("tar"), "kernel_workflow/scripts/materialize_workspace.sh + tar")
    def test_lane_workspace(self):
        """What kernel_lane's Setup does with kernel_path (roles/director.md, mode=optimize): materialize, chmod the
        baseline dirs and meta read-only. The pins and the marker hold there, kernel_src is the lane's own, and
        none of it reaches the frozen task."""
        G.optimize_task(self.task, self.out)
        ws = os.path.join(self.root, "eval", "lane", "workspace")
        p = subprocess.run(["bash", os.path.join(_LANE_SCRIPTS, "materialize_workspace.sh"), "--src", self.out,
                            "--dst", ws, "--shared-root", os.path.join(self.root, "eval", "lane", "_shared"),
                            "--link-aiter"], capture_output=True, text=True, timeout=300)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        subprocess.run(["chmod", "-R", "-w", os.path.join(ws, "baseline_overlay"), os.path.join(ws, "baseline_ref")],
                       check=True)
        subprocess.run(["chmod", "-w", os.path.join(ws, "meta.json")], check=True)
        meta = mp._meta(ws)
        self.assertEqual(mp.verify_integrity(ws, meta, cache=False), [])
        self.assertEqual(mp.perf_baseline(ws, meta)["sha256"], meta["perf_baseline"]["sha256"])
        self.assertTrue(os.path.islink(os.path.join(ws, "layer_weights")))
        self.assertFalse(os.path.islink(os.path.join(ws, "kernel_src")))
        with open(os.path.join(ws, "kernel_src", "mk_layer.py"), "a") as fh:
            fh.write("# a lane edit\n")
        for d, _dirs, fs in os.walk(ws):         # restore write bits so tearDown can remove the tree
            os.chmod(d, 0o755)
        self.assertFrozenUntouched()


if __name__ == "__main__":
    unittest.main()
