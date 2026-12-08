"""freeze_docker code-level repair: the overlay (never the source repo), patch recording (NNNN-<sig>.patch +
patches.json), ``git apply --check`` of the recorded patches in a clean clone of the source, the patch library
index and the agent hook."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest

from _fd_helpers import git, load

FD = load()
from freeze_docker.overlay import Overlay, PatchLibrary, PatchRecorder, run_agent  # noqa: E402


def make_repo(root):
    src = os.path.join(root, "src")
    os.makedirs(os.path.join(src, "kernel_workflow", "layer", "scripts"))
    with open(os.path.join(src, "kernel_workflow", "layer", "scripts", "mp_harness.py"), "w") as fh:
        fh.write("TIMEOUT = 3600\n\ndef build(timeout=TIMEOUT):\n    return timeout\n")
    with open(os.path.join(src, "README.md"), "w") as fh:
        fh.write("geak\n")
    subprocess.run(["git", "init", "-q", src], check=True)
    git(src, "add", "-A")
    git(src, "commit", "-q", "-m", "base")
    return src


def edit(overlay, old, new):
    p = os.path.join(overlay, "kernel_workflow", "layer", "scripts", "mp_harness.py")
    with open(p) as fh:
        text = fh.read()
    with open(p, "w") as fh:
        fh.write(text.replace(old, new))


class PatchVerificationTest(unittest.TestCase):
    """A patch is ``passed`` only once a later attempt ran past where its failure happened."""

    def setUp(self):
        from freeze_docker.config import FreezeConfig
        from freeze_docker.driver import Driver
        from freeze_docker.signatures import Table
        self.tmp = tempfile.mkdtemp()
        cfg = FreezeConfig(source="init", model="/m", gpus="0+1", task=os.path.join(self.tmp, "e", "layers", "t"),
                           serve_flags=["--tensor-parallel-size", "2"])
        self.d = Driver(cfg, run_dir=os.path.join(self.tmp, "run"), source_repo=self.tmp, table=Table(),
                        executor_factory=lambda root: None, log=lambda *a: None)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def status(self):
        return [e["verification"]["status"] for e in self.d.recorder.load()["patches"]]

    def settle(self, n, sig, **att):
        att = dict(att, n=n)
        self.d.report["attempts"].append(att)
        self.d.verify_patches(att, sig)

    def test_settled_by_progress(self):
        self.d.report["attempts"].append({"n": 1, "failed_phase": "run", "failed_step": "smoke"})
        self.d.recorder.record("rank_crash", "rank 2 exited -11", "diff", ["f"], "agent", 1)
        for att in ({"failed_phase": "spec"},                                   # FREEZE_DOCKER_UNSUPPORTED
                    {"failed_phase": "run", "failed_step": None},               # gpu lease / docker error
                    {"failed_phase": "run", "failed_step": "capture"},          # stopped before smoke
                    {"failed_phase": "run", "failed_step": "smoke"}):           # at smoke again, another signature
            self.settle(len(self.d.report["attempts"]) + 1, "gpu_lock_timeout", **att)
            self.assertEqual(self.status(), ["pending"], att)
        self.settle(6, "timing_contended", failed_phase="run", failed_step="controls")     # past smoke
        self.assertEqual(self.status(), ["passed"])
        self.d.recorder.record("verify_fail", "FREEZE_VERIFY: FAIL", "diff", ["f"], "agent", 6)
        self.d.report["attempts"][-1].update(failed_phase="verify", failed_step=None)
        self.settle(7, "gpu_lock_timeout", failed_phase="verify")
        self.assertEqual(self.status(), ["passed", "pending"])
        self.settle(8, "verify_fail", failed_phase="verify")
        self.assertEqual(self.status(), ["passed", "failed"])

    def test_final_pass_settles_all(self):
        self.d.report["attempts"].append({"n": 1, "failed_phase": "run", "failed_step": "smoke"})
        self.d.recorder.record("rank_crash", "x", "diff", ["f"], "agent", 1)
        att = {"n": 2, "ok": True}
        self.d.report["attempts"].append(att)
        self.d.verify_patches(att, final_ok=True)
        self.assertEqual(self.status(), ["passed"])


class OverlayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = make_repo(self.tmp)
        self.head = git(self.src, "rev-parse", "HEAD").strip()
        self.run_dir = os.path.join(self.tmp, "run")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def source_untouched(self):
        self.assertEqual(git(self.src, "status", "--porcelain"), "")
        self.assertEqual(git(self.src, "rev-parse", "HEAD").strip(), self.head)
        self.assertEqual(git(self.src, "worktree", "list").count("\n"), 1)
        self.assertEqual(git(self.src, "stash", "list"), "")

    def test_copy_overlay_record_and_apply_in_source_clone(self):
        ov = Overlay(self.run_dir, self.src)
        info = ov.create()
        self.assertTrue(ov.exists() or os.path.isdir(os.path.join(ov.path, "kernel_workflow")))
        self.assertEqual(info["source_head"], self.head)
        self.assertEqual(ov.create()["base"], info["base"])          # idempotent
        rec = PatchRecorder(self.run_dir)
        edit(ov.path, "TIMEOUT = 3600", "import os\nTIMEOUT = int(os.environ.get('MK_SYNTH_REF_TIMEOUT') or 3600)")
        os.makedirs(os.path.join(ov.path, "kernel_workflow", "__pycache__"))
        with open(os.path.join(ov.path, "kernel_workflow", "__pycache__", "x.pyc"), "wb") as fh:
            fh.write(b"\0")                                              # excluded runtime artefact
        diff, files = ov.staged_diff()
        self.assertEqual(files, ["kernel_workflow/layer/scripts/mp_harness.py"])
        e1 = rec.record("synth_ref_timeout", "TimeoutError: pool synth_ref: build exceeded 30s", diff, files,
                        "agent", 2, info)
        ov.commit("p1")
        edit(ov.path, "return timeout", "return int(timeout)")
        diff2, files2 = ov.staged_diff()
        e2 = rec.record("rank crash/odd sig", "rank 1 exited -6", diff2, files2, "patch_lib:x.patch", 3, info)
        ov.commit("p2")
        self.assertEqual(e1["file"], "0001-synth_ref_timeout.patch")
        self.assertEqual(e2["file"], "0002-rank_crash_odd_sig.patch")
        data = json.load(open(os.path.join(self.run_dir, "harness_patches", "patches.json")))
        self.assertEqual(data["schema"], "freeze_docker.patches/1")
        self.assertEqual(data["source_head"], self.head)
        self.assertEqual([p["id"] for p in data["patches"]], [1, 2])
        p1 = data["patches"][0]
        for k in ("signature", "evidence", "changed_files", "source", "attempt", "verification"):
            self.assertIn(k, p1)
        self.assertEqual(p1["verification"]["status"], "pending")
        rec.verify(1, "passed", "attempt 3: synth_ref_timeout gone", 3)
        self.assertEqual(rec.load()["patches"][0]["verification"]["status"], "passed")
        self.assertEqual([e["id"] for e in rec.pending()], [2])
        # the series applies to a clean clone of the source with git apply (paths relative to the repo root)
        clone = os.path.join(self.tmp, "clone")
        subprocess.run(["git", "clone", "-q", self.src, clone], check=True)
        pdir = os.path.join(self.run_dir, "harness_patches")
        for name in ("0001-synth_ref_timeout.patch", "0002-rank_crash_odd_sig.patch"):
            r = subprocess.run(["git", "-C", clone, "apply", "--check", os.path.join(pdir, name)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            subprocess.run(["git", "-C", clone, "apply", os.path.join(pdir, name)], check=True)
        with open(os.path.join(clone, "kernel_workflow", "layer", "scripts", "mp_harness.py")) as fh:
            self.assertIn("return int(timeout)", fh.read())
        self.source_untouched()

    def test_nothing_changed_gives_an_empty_diff(self):
        ov = Overlay(self.run_dir, self.src)
        ov.create()
        self.assertEqual(ov.staged_diff(), ("", []))
        edit(ov.path, "3600", "1")
        ov.discard()
        self.assertEqual(ov.staged_diff(), ("", []))

    def test_library_patch_applies_to_overlay(self):
        lib = os.path.join(self.tmp, "lib")
        os.makedirs(lib)
        clone = os.path.join(self.tmp, "c")
        subprocess.run(["git", "clone", "-q", self.src, clone], check=True)
        edit(clone, "TIMEOUT = 3600", "TIMEOUT = 7200")
        with open(os.path.join(lib, "raise.patch"), "w") as fh:
            fh.write(git(clone, "diff"))
        with open(os.path.join(lib, "index.json"), "w") as fh:
            json.dump({"patches": [{"file": "raise.patch", "signatures": ["synth_ref_timeout"],
                                    "evidence": "exceeded \\d+s"},
                                   {"file": "other.patch", "signatures": ["rank_crash"]}]}, fh)
        pl = PatchLibrary(lib)
        self.assertEqual([os.path.basename(e["file"]) for e in pl.candidates("synth_ref_timeout", "exceeded 30s")],
                         ["raise.patch"])
        self.assertEqual(pl.candidates("synth_ref_timeout", "no match"), [])
        self.assertEqual(pl.candidates("layer_prefix", "exceeded 30s"), [])
        ov = Overlay(self.run_dir, self.src)
        ov.create()
        ok, msg = ov.apply(os.path.join(lib, "raise.patch"))
        self.assertTrue(ok, msg)
        self.assertFalse(ov.apply(os.path.join(lib, "raise.patch"))[0])   # already applied: check fails
        self.source_untouched()

    def test_library_by_name_and_by_patches_json(self):
        lib = os.path.join(self.tmp, "lib2")
        os.makedirs(lib)
        for f in ("0001-layer_prefix.patch", "import_error__fix_x.patch", "README.txt"):
            open(os.path.join(lib, f), "w").close()
        pl = PatchLibrary(lib)
        self.assertEqual(len(pl.candidates("layer_prefix")), 1)
        self.assertEqual(len(pl.candidates("import_error")), 1)
        with open(os.path.join(lib, "patches.json"), "w") as fh:     # an earlier run's harness_patches
            json.dump({"patches": [{"id": 1, "file": "0001-layer_prefix.patch", "signature": "layer_prefix",
                                    "evidence": "free text, not a regex ((("}]}, fh)
        self.assertEqual(len(PatchLibrary(lib).candidates("layer_prefix", "anything")), 1)
        self.assertEqual(PatchLibrary(lib).candidates("import_error"), [])
        self.assertEqual(PatchLibrary("").candidates("x"), [])

    def test_agent_hook(self):
        ov = Overlay(self.run_dir, self.src)
        ov.create()
        log = os.path.join(self.run_dir, "agent", "0001-x.log")
        os.makedirs(os.path.dirname(log))
        cmd = ("grep -q 'signature: rank_crash' && test \"$FREEZE_DOCKER_SIGNATURE\" = rank_crash && "
               "sed -i 's/return timeout/return timeout or 1/' kernel_workflow/layer/scripts/mp_harness.py && "
               "echo 'FREEZE_DOCKER_AGENT: {\"fixed\": true}'")
        res = run_agent(cmd, "signature: rank_crash\n", ov.path, log, 30, {"FREEZE_DOCKER_SIGNATURE": "rank_crash"})
        self.assertEqual((res["rc"], res["timed_out"]), (0, False))
        self.assertTrue(os.path.exists(res["prompt_file"]))
        self.assertIn("FREEZE_DOCKER_AGENT", open(log).read())
        diff, files = ov.staged_diff()
        self.assertEqual(files, ["kernel_workflow/layer/scripts/mp_harness.py"])
        res = run_agent("sleep 30", "x", ov.path, log, 0.5)
        self.assertTrue(res["timed_out"])
        self.source_untouched()


if __name__ == "__main__":
    unittest.main()
