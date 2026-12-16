"""freeze_docker execution: docker / in-place command construction (mounts, devices, env, GPU scheme), the dry
run, prefix inference, and the whole attempt loop on a fake harness (in-place, CPU): the fault-injected start
(deployment regime + wrong prefix + tiny synth_ref timeout) repaired step by step to FREEZE_VERIFY PASS, a
code-level repair from the patch library, the retry cap, and the report."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from _fd_helpers import LAYER, fake_model, fake_pack, fake_source, git, load

FD = load()
from freeze_docker import cli  # noqa: E402
from freeze_docker import prefix as P  # noqa: E402
from freeze_docker.executor import DOCKER_DEVICE_ARGS, Docker, InPlace, Phase, mount_list  # noqa: E402

KDA_FLAGS = ["--tensor-parallel-size", "4", "--max-model-len", "139264"]


def run_cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(argv)
    return rc, buf.getvalue()


class CommandTest(unittest.TestCase):
    def phase(self, d):
        return Phase("run", ["python3", "/g/s/freeze_layer.py", "run", "--task", "/e/layers/t"], "/e/layers/t",
                     {"MK_TP_GROUPS": "4+5+6+7", "GPU_POOL": "4", "MK_SYNTH_REF_TIMEOUT": "60"}, d)

    def test_docker_command(self):
        with tempfile.TemporaryDirectory() as d:
            ex = Docker("img:tag", ["/g", "/m", "/e", "/e/layers/t", "/e/freeze_docker/t", "/tmp/locks", "/cache"],
                        ro=["/m"], extra_args=["--shm-size", "16g"])
            argv = ex.launch_argv(self.phase(d), "t_a0001_run")
            self.assertEqual(argv[:5], ["docker", "run", "--rm", "--name", "freeze_docker_t_a0001_run"])
            joined = " ".join(argv)
            self.assertIn(" ".join(DOCKER_DEVICE_ARGS), joined)
            for want in ("--device /dev/kfd", "--device /dev/dri", "--group-add video", "--ipc=host",
                         "--network=host", "--security-opt seccomp=unconfined"):
                self.assertIn(want, joined)
            vols = [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]
            # identical paths, nested ones folded into their parent, the model read only
            self.assertEqual(sorted(vols), sorted(["/g:/g", "/m:/m:ro", "/e:/e", "/tmp/locks:/tmp/locks",
                                                   "/cache:/cache"]))
            envs = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
            self.assertIn("MK_TP_GROUPS=4+5+6+7", envs)
            self.assertIn("GPU_POOL=4", envs)
            self.assertFalse(any(e.startswith(("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")) for e in envs),
                             "all devices visible; gpu_lock / tp_group_lock pick the leased ids")
            self.assertEqual(argv[argv.index("-w") + 1], "/e/layers/t")
            self.assertEqual(argv[-4:], ["--entrypoint", "/bin/bash", "img:tag", os.path.join(d, "run.sh")])
            self.assertIn("--shm-size", argv)

    def test_in_place_command_and_script(self):
        with tempfile.TemporaryDirectory() as d:
            ph = self.phase(d)
            self.assertEqual(InPlace().launch_argv(ph, "x"), ["bash", os.path.join(d, "run.sh")])
            text = ph.script_text()
            self.assertIn("cd /e/layers/t", text)
            self.assertIn("export MK_TP_GROUPS=4+5+6+7", text)
            self.assertTrue(text.rstrip().endswith("exec python3 /g/s/freeze_layer.py run --task /e/layers/t"))

    def test_mount_list(self):
        self.assertEqual(mount_list(["/a/b", "/a", "/c", "", "/a/bc"], ro=["/c"]),
                         [("/a", "rw"), ("/c", "ro")])

    def test_process_group_kill(self):
        with tempfile.TemporaryDirectory() as d:
            ph = Phase("sleep", ["bash", "-c", "sleep 60 & sleep 60"], d, {}, d)
            ex = InPlace()
            proc, info = ex.start(ph, "x")
            self.assertEqual(info["pgid"], os.getpgid(proc.pid))
            self.assertNotEqual(info["pgid"], os.getpgid(0))     # its own group, never ours
            ex.kill(proc, info, grace_s=2)
            self.assertIsNotNone(proc.poll())


MOUNTINFO = """\
1 0 0:1 / / rw - overlay overlay rw
2 1 0:2 / /dev/shm rw - tmpfs shm rw
3 1 259:2 /home/u/proj /home/u/proj rw - ext4 /dev/nvme1n1p2 rw
4 1 0:3 /u_cache /dev/shm/u_cache rw - tmpfs tmpfs rw
5 1 259:3 / /mnt/data rw - xfs /dev/nvme2n1 rw
6 1 0:4 / /proc rw - proc proc rw
"""


class LockDirTest(unittest.TestCase):
    def test_lock_dir_problem(self):
        self.assertIsNone(cli.lock_dir_problem("/tmp/team_gpu_locks", False, False, MOUNTINFO))   # on the host
        self.assertIn("no --lock-dir", cli.lock_dir_problem("/tmp/team_gpu_locks", False, True, MOUNTINFO))
        for bad in ("/tmp/team_gpu_locks", "/dev/shm/locks", "/proc/x"):
            self.assertIn("own", cli.lock_dir_problem(bad, True, True, MOUNTINFO), bad)
        for good in ("/home/u/proj/locks", "/dev/shm/u_cache/locks", "/mnt/data/locks"):
            self.assertIsNone(cli.lock_dir_problem(good, True, True, MOUNTINFO), good)
        self.assertEqual(cli.mount_of("/home/u/proj/a/b", MOUNTINFO), ("/home/u/proj", "/home/u/proj", "ext4"))

    def test_docker_mode_in_a_container_refuses_the_default_lock_dir(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["run", "--docker", "--dry-run", "--model", fake_model(d), "--gpus", "0+1+2+3", "--task",
                    os.path.join(d, "eval", "layers", "t"), "--kind", "kda_moe", "--target", "m:L", "--index", "4",
                    "--layer-indices", "4", "--contexts", "1024", "--"] + KDA_FLAGS
            env = {k: v for k, v in os.environ.items() if k != "KERNEL_EXTRACT_LOCK_DIR"}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(cli, "in_container", lambda: True), \
                    mock.patch.object(cli, "_mountinfo", lambda: MOUNTINFO):
                rc, out = run_cli(argv)
                self.assertEqual(rc, 2)
                self.assertIn("FREEZE_DOCKER_REFUSED:", out)
                rc, out = run_cli(argv[:1] + ["--lock-dir", "/home/u/proj/locks"] + argv[1:])
                self.assertEqual(rc, 0, out)
                self.assertEqual(json.loads(out)["phases"][2]["env"]["KERNEL_EXTRACT_LOCK_DIR"], "/home/u/proj/locks")
                rc, out = run_cli(argv[:1] + ["--in-place"] + argv[2:])     # in-place: no sibling containers
                self.assertEqual(rc, 0, out)


class DryRunTest(unittest.TestCase):
    def test_docker_dry_run(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cli, "in_container", lambda: False):
            model = fake_model(d)
            task = os.path.join(d, "eval", "layers", "glm_kda_moe_tp4_task")
            rc, out = run_cli(["run", "--docker", "--dry-run", "--model", model, "--gpus", "0+1+2+3", "--task", task,
                               "--kind", "kda_moe", "--target", "m:L", "--index", "4", "--layer-indices", "4,5,6",
                               "--contexts", "1024,20480", "--prune-cache", os.path.join(d, "prune"),
                               "--env", "VLLM_ROCM_USE_AITER=1", "--"] + KDA_FLAGS)
            self.assertEqual(rc, 0)
            plan = json.loads(out)
            self.assertEqual([p["name"] for p in plan["phases"]], ["plan", "spec", "run", "verify"])
            self.assertFalse(os.path.exists(task), "a dry run creates nothing")
            launch = plan["phases"][2]["launch"]
            self.assertEqual(launch[:2], ["docker", "run"])
            self.assertIn(cli.DEFAULT_IMAGE, launch)
            self.assertEqual(plan["phases"][3]["argv"][:3], ["bash", plan["phases"][3]["argv"][1], "0"])

    def test_kf_dry_run_without_a3_is_unsupported_for_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            src = fake_source(d, with_pkg=False)
            model = fake_model(d)
            os.makedirs(os.path.join(d, "pack"))
            task = os.path.join(d, "eval", "layers", "t")
            rc, out = run_cli(["run", "--in-place", "--dry-run", "--model", model, "--gpus", "0+1", "--task", task,
                               "--kf-pack", os.path.join(d, "pack"), "--source-repo", src])
            self.assertEqual(rc, 0)
            self.assertEqual([p["name"] for p in json.loads(out)["phases"]], ["spec", "run", "verify"])
            rc, out = run_cli(["run", "--in-place", "--dry-run", "--model", model, "--gpus", "0+1", "--task", task,
                               "--kf-pack", os.path.join(d, "pack"), "--source-repo", src,
                               "--env", "VLLM_ROCM_USE_AITER_MOE=0"])
            self.assertEqual(rc, 2)
            self.assertIn("FREEZE_DOCKER_UNSUPPORTED", json.loads(out)["error"])


class PrefixTest(unittest.TestCase):
    def test_checkpoint_and_builtin_map(self):
        with tempfile.TemporaryDirectory() as d:
            m = fake_model(d)
            r = P.infer(m, 4, use_vllm=False)
            self.assertEqual((r["prefix"], r["checkpoint_prefix"], r["method"]),
                             ("language_model.model.layers.4", "model.language_model.layers.4", "builtin_map"))
        with tempfile.TemporaryDirectory() as d:
            m = fake_model(d, prefix="model", arch="LlamaForCausalLM")
            self.assertEqual(P.infer(m, 4, use_vllm=False)["prefix"], "model.layers.4")
            self.assertIsNone(P.infer(m, 99, use_vllm=False)["prefix"])

    def test_mapper_and_ambiguity(self):
        class M:
            orig_to_new_prefix = {"model.language_model.": "language_model.model.", "lm_head.": None}
        self.assertEqual(P.apply_mapper(M, "model.language_model.layers.4.x"), "language_model.model.layers.4.x")
        self.assertIsNone(P.apply_mapper(M, "lm_head.weight"))
        self.assertEqual(P.checkpoint_prefixes(["a.layers.4.w", "b.layers.4.w", "a.layers.14.w"], 4),
                         {"a.layers.4": 1, "b.layers.4": 1})

    def test_harness_function_first(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "freeze_layer.py"), "w") as fh:
                fh.write("def infer_layer_prefix(spec):\n    return 'x.model.layers.%d' % spec['index']\n")
            r = P.infer("/nonexistent", 4, scripts_dir=d)
            self.assertEqual((r["prefix"], r["method"]), ("x.model.layers.4", "freeze_layer.infer_layer_prefix"))

    def test_safetensors_header(self):
        import struct
        with tempfile.TemporaryDirectory() as d:
            hdr = json.dumps({"model.layers.1.w": {}, "__metadata__": {}}).encode()
            with open(os.path.join(d, "model.safetensors"), "wb") as fh:
                fh.write(struct.pack("<Q", len(hdr)) + hdr)
            self.assertEqual(P.checkpoint_names(d), ["model.layers.1.w"])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            m = fake_model(d)
            out = os.path.join(d, "p.json")
            rc, text = run_cli(["infer-prefix", "--model", m, "--index", "4", "--no-vllm", "--out", out])
            self.assertEqual(rc, 0)
            self.assertEqual(json.load(open(out))["prefix"], "language_model.model.layers.4")
            self.assertIn("FREEZE_DOCKER_PREFIX:", text)


class LoopTest(unittest.TestCase):
    """The attempt loop end to end on the fake harness (tests/_fd_helpers.FAKE_FREEZE_LAYER)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = fake_source(self.tmp)
        self.head = git(self.src, "rev-parse", "HEAD").strip()
        self.model = fake_model(self.tmp)
        self.task = os.path.join(self.tmp, "eval", "layers", "glm_kda_moe_tp4_task")
        self.run_dir = os.path.join(self.tmp, "run")
        self.env_backup = dict(os.environ)
        os.environ.pop("FAKE_HARNESS_BUG", None)
        os.environ["FREEZE_DOCKER_NO_VLLM"] = "1"     # the infer_prefix phase must not import vLLM on CPU CI

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.env_backup)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def argv(self, *extra, flags=KDA_FLAGS):
        return (["run", "--in-place", "--model", self.model, "--gpus", "0+1+2+3", "--task", self.task,
                 "--run", self.run_dir, "--kind", "kda_moe", "--index", "4", "--layer-indices", "4,5,6",
                 "--contexts", "1024,20480", "--source-repo", self.src, "--poll", "0.05",
                 "--lock-dir", os.path.join(self.tmp, "locks"), "--prune-cache", os.path.join(self.tmp, "prune"),
                 "--env", "VLLM_ROCM_USE_AITER=1"] + list(extra) + ["--"] + list(flags))

    def report(self):
        with open(os.path.join(self.run_dir, "freeze_docker_report.json")) as fh:
            return json.load(fh)

    def test_fault_injected_start_is_repaired_to_pass(self):
        rc, out = run_cli(self.argv("--fault-inject", "--fault-timeout", "30", "--no-code-repair"))
        rep = self.report()
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("FREEZE_DOCKER: FROZEN_VERIFIED", out)
        atts = rep["attempts"]
        self.assertEqual([a.get("signature") for a in atts],
                         ["layer_prefix", "synth_ref_timeout", "baseline_noise",
                          "baseline_noise", "baseline_noise", "baseline_noise", None])
        self.assertEqual([(a.get("repair") or {}).get("rung") for a in atts[2:6]],
                         ["aiter_moe_off", "aiter_linear_off", "no_prefix_caching", "sorted_moe_topk"])
        self.assertEqual([a["baseline_noise"] for a in atts[2:]], [60.99, 0.031, None, 0.00719, 0.0])
        # attempt configs: the prefix inferred, the timeout raised to the default (the fake capture needs >= 3600 s,
        # like a real one), the regime made deterministic
        self.assertEqual(atts[0]["config"]["prefix"], "")          # GUIDE B5: the empty prefix
        self.assertEqual(atts[0]["prefix_inference"]["prefix"], "language_model.model.layers.4")
        self.assertEqual(atts[0]["prefix_inference"]["method"], "builtin_map")
        self.assertEqual([a["config"]["synth_ref_timeout"] for a in atts[:3]], [30, 30, 3600])
        last = atts[-1]["config"]
        self.assertEqual(last["prefix"], "language_model.model.layers.4")
        self.assertEqual(last["env"]["VLLM_ROCM_USE_AITER_MOE"], "0")
        self.assertIn("--no-enable-prefix-caching", last["serve_flags"])
        self.assertNotIn("--enable-prefix-caching", last["serve_flags"])
        self.assertEqual(last["spec"]["env"]["MK_SORTED_MOE_TOPK"], "1")
        # the deployment regime stays the starting one in every spec: the repairs change the freeze regime only
        start = {"serve_flags": KDA_FLAGS + ["--enable-prefix-caching"],
                 "env": {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MOE": "1", "VLLM_ROCM_USE_AITER_LINEAR": "1"}}
        self.assertEqual(rep["inputs"]["deploy_regime"], start)
        for a in atts:
            self.assertEqual(a["config"]["spec"]["deploy_regime"], start)
        self.assertIn("--deploy-regime", atts[-1]["phases"][0]["argv"])
        self.assertNotIn("--deploy-regime", atts[0]["phases"][1]["argv"])     # unchanged regime: init's default
        # resumed from the repair's step, never by editing the spec
        self.assertEqual([a["from_step"] for a in atts[1:]], ["scaffold", "capture", "scaffold",
                                                               "scaffold", "scaffold", "scaffold"])
        self.assertEqual([p["name"] for p in atts[0]["phases"]], ["plan", "spec", "run", "infer_prefix"])
        self.assertEqual([p["name"] for p in atts[-1]["phases"]], ["spec", "run", "verify"])
        fin = rep["final"]
        self.assertEqual((fin["status"], fin["frozen"], fin["freeze_verify"]), ("frozen_verified", True, "PASS"))
        self.assertEqual(rep["fault_inject"]["after"]["synth_ref_timeout"], 30)
        for a in atts:
            for k in ("config", "phases", "baseline_noise", "freeze_status"):
                self.assertIn(k, a)
        procs = json.load(open(os.path.join(self.run_dir, "processes.json")))
        self.assertTrue(all(p["pgid"] for p in procs))
        self.assertEqual(git(self.src, "status", "--porcelain"), "")

    def _deterministic(self, *extra):
        return self.argv("--prefix", "language_model.model.layers.4", "--env", "VLLM_ROCM_USE_AITER_MOE=0",
                         "--env", "VLLM_ROCM_USE_AITER_LINEAR=0", "--env", "MK_SORTED_MOE_TOPK=1", "--no-code-repair",
                         *extra, flags=KDA_FLAGS + ["--no-enable-prefix-caching"])

    def test_refuses_an_installed_or_frozen_task(self):
        rc, out = run_cli(self._deterministic())
        self.assertEqual(rc, 0, out[-3000:])
        # frozen: a plain rerun is refused, --resume / --from / --force are not
        shutil.rmtree(self.run_dir)
        rc, out = run_cli(self._deterministic())
        self.assertEqual(rc, 2)
        self.assertIn("FREEZE_DOCKER_REFUSED:", out)
        self.assertIn("already frozen", out)
        self.assertFalse(os.path.exists(self.run_dir), "refused: nothing started")
        rc, out = run_cli(self._deterministic("--from", "smoke"))
        self.assertEqual(rc, 0, out[-3000:])
        # installed (fuse_gate install's record next to its gate.json names this task): refused even with --resume
        gate_dir = os.path.join(os.path.dirname(os.path.dirname(self.task)), "fuse", "kda_moe")
        os.makedirs(gate_dir)
        with open(os.path.join(gate_dir, "install.json"), "w") as fh:
            json.dump({"ok": True, "task_dir": self.task, "workspace": "/ws"}, fh)
        for extra in ((), ("--resume",), ("--from", "smoke")):
            shutil.rmtree(self.run_dir, ignore_errors=True)
            rc, out = run_cli(self._deterministic(*extra))
            self.assertEqual(rc, 2, extra)
            self.assertIn("FREEZE_DOCKER_REFUSED:", out)
            self.assertIn("install.json installs into it", out)
        rc, out = run_cli(self._deterministic("--dry-run"))
        self.assertEqual(rc, 2)
        self.assertIn("FREEZE_DOCKER_REFUSED:", json.loads(out)["error"])
        rc, out = run_cli(self._deterministic("--force"))
        self.assertEqual(rc, 0, out[-3000:])

    def test_installed_evidence(self):
        from freeze_docker.driver import installed_evidence
        ev = os.path.join(self.tmp, "eval")
        ks = os.path.join(self.task, "kernel_src")
        os.makedirs(ks)
        self.assertIsNone(installed_evidence(self.task, ev))
        with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
            fh.write("# generated by freeze_layer.py -- stub\n")
        self.assertIsNone(installed_evidence(self.task, ev))
        with open(os.path.join(ks, "mk_adapter.py"), "w") as fh:
            fh.write("# the mono kernel adapter\n")
        self.assertIn("not the generated stub", installed_evidence(self.task, ev))
        os.remove(os.path.join(ks, "mk_adapter.py"))
        os.makedirs(os.path.join(ks, "mk_runtime"))
        open(os.path.join(ks, "mk_runtime", "__init__.py"), "w").close()
        self.assertIn("mk_runtime", installed_evidence(self.task, ev))
        shutil.rmtree(os.path.join(ks, "mk_runtime"))
        other = os.path.join(ev, "accept", "run1", "wb0")
        os.makedirs(other)
        with open(os.path.join(other, "install.json"), "w") as fh:
            json.dump({"task_dir": os.path.join(ev, "layers", "another_task")}, fh)
        self.assertIsNone(installed_evidence(self.task, ev))         # another task's install

    def test_kf_prefix_repair_without_index(self):
        # KF run, no --index: the inference takes the index from the spec from-kf wrote
        pack = fake_pack(self.tmp, env={"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MOE": "0",
                                        "VLLM_ROCM_USE_AITER_LINEAR": "0", "MK_SORTED_MOE_TOPK": "1"},
                         serve_flags=KDA_FLAGS + ["--no-enable-prefix-caching"])
        rc, out = run_cli(["run", "--in-place", "--model", self.model, "--gpus", "0+1+2+3", "--task", self.task,
                           "--run", self.run_dir, "--kf-pack", pack, "--source-repo", self.src, "--poll", "0.05",
                           "--lock-dir", os.path.join(self.tmp, "locks"), "--no-code-repair"])
        self.assertEqual(rc, 0, out[-3000:])
        atts = self.report()["attempts"]
        self.assertEqual([a.get("signature") for a in atts], ["layer_prefix", None])
        argv = next(p["argv"] for p in atts[0]["phases"] if p["name"] == "infer_prefix")
        self.assertEqual(argv[argv.index("--index") + 1], "4")
        self.assertEqual(atts[0]["prefix_inference"]["prefix"], "language_model.model.layers.4")
        self.assertIn("'model.layers.4' -> 'language_model.model.layers.4'", atts[0]["repair"]["detail"])
        spec_argv = atts[1]["phases"][0]["argv"]
        self.assertEqual(spec_argv[spec_argv.index("--prefix") + 1], "language_model.model.layers.4")

    def test_regime_repair_without_deploy_regime_option_is_unsupported(self):
        # a pre-A3 init would record the repaired (freeze) regime as the deployment one: refuse, do not lose it
        shutil.rmtree(self.src)
        os.makedirs(os.path.join(self.tmp, "pre_a3"))
        self.src = fake_source(os.path.join(self.tmp, "pre_a3"), deploy_regime=False)
        rc, out = run_cli(self.argv("--prefix", "language_model.model.layers.4", "--no-code-repair"))
        self.assertEqual(rc, 1)
        atts = self.report()["attempts"]
        self.assertEqual([a.get("signature") for a in atts], ["baseline_noise", "harness_capability"])
        self.assertIn("--deploy-regime", atts[-1]["unsupported"])
        self.assertEqual([p["name"] for p in atts[-1]["phases"]], [])

    def test_code_repair_from_patch_library(self):
        os.environ["FAKE_HARNESS_BUG"] = "1"
        lib = os.path.join(self.tmp, "lib")
        os.makedirs(lib)
        clone = os.path.join(self.tmp, "clone")
        subprocess.run(["git", "clone", "-q", self.src, clone], check=True)
        with open(os.path.join(clone, "kernel_workflow", "layer", "scripts", "bugfix.txt"), "w") as fh:
            fh.write("fixed\n")
        git(clone, "add", "-A")
        with open(os.path.join(lib, "import_error__bugfix.patch"), "w") as fh:
            fh.write(git(clone, "diff", "--cached"))
        rc, out = run_cli(self.argv("--patch-lib", lib, "--prefix", "language_model.model.layers.4",
                                    "--env", "VLLM_ROCM_USE_AITER_MOE=0", "--env", "VLLM_ROCM_USE_AITER_LINEAR=0",
                                    "--env", "MK_SORTED_MOE_TOPK=1", flags=KDA_FLAGS + ["--no-enable-prefix-caching"]))
        self.assertEqual(rc, 0, out[-3000:])
        rep = self.report()
        atts = rep["attempts"]
        self.assertEqual(atts[0]["signature"], "import_error")
        self.assertEqual(atts[0]["repair"]["level"], "code")
        overlay = os.path.join(self.run_dir, "geak_overlay")
        self.assertEqual(atts[1]["geak_root"], overlay)
        self.assertTrue(atts[1]["phases"][0]["argv"][1].startswith(overlay))
        pj = json.load(open(os.path.join(self.run_dir, "harness_patches", "patches.json")))
        p = pj["patches"][0]
        self.assertEqual((p["file"], p["signature"], p["source"]),
                         ("0001-import_error.patch", "import_error", "patch_lib:import_error__bugfix.patch"))
        self.assertEqual(p["changed_files"], ["kernel_workflow/layer/scripts/bugfix.txt"])
        self.assertEqual(p["verification"]["status"], "passed")
        self.assertIn("ImportError", p["evidence"])
        r = subprocess.run(["git", "-C", self.src, "apply", "--check",
                            os.path.join(self.run_dir, "harness_patches", p["file"])], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(git(self.src, "status", "--porcelain"), "")         # source never written
        self.assertFalse(os.path.exists(os.path.join(self.src, "kernel_workflow", "layer", "scripts", "bugfix.txt")))
        self.assertEqual(rep["final"]["patches"], ["0001-import_error.patch"])

    def test_gives_up_without_code_repair_and_at_attempt_cap(self):
        os.environ["FAKE_HARNESS_BUG"] = "1"
        rc, out = run_cli(self.argv("--no-code-repair"))
        self.assertEqual(rc, 1)
        rep = self.report()
        self.assertEqual(len(rep["attempts"]), 1)
        self.assertEqual(rep["final"]["status"], "failed")
        self.assertIn("off", rep["attempts"][0]["repair"]["reason"])
        shutil.rmtree(self.run_dir)
        os.environ.pop("FAKE_HARNESS_BUG")
        rc, out = run_cli(self.argv("--max-attempts", "2", "--fault-inject", "--no-code-repair"))
        self.assertEqual(rc, 1)
        rep = self.report()
        self.assertEqual(len(rep["attempts"]), 2)
        self.assertIn("attempt cap 2", rep["final"]["reason"])

    def test_report_subcommand(self):
        run_cli(self.argv("--fault-inject", "--max-attempts", "1", "--no-code-repair"))
        rc, out = run_cli(["report", self.run_dir])
        self.assertEqual(rc, 0)
        self.assertIn("sig=layer_prefix", out)

    def test_wrapper_script(self):
        r = subprocess.run([sys.executable, os.path.join(LAYER, "scripts", "freeze_docker.py"), "--help"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("freeze_docker", r.stdout)


if __name__ == "__main__":
    unittest.main()
