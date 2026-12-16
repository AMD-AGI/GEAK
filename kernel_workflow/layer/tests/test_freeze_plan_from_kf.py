"""CPU tests of ``freeze_plan.py from-kf``: a KF L4 info pack (fixtures/kf_pack_min: the meta.json and
kernels/requested_kernel.json of a DeepSeek-V4.1-Flash c32 pack; model_path made placeholder) -> the
freeze_spec.json ``freeze_layer.py init --ut-mode lite`` writes, plus the pack's facts under ``kf``."""

import contextlib
import io
import json
import os
import shlex
import shutil
import sys
import tempfile
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import freeze_layer as FL  # noqa: E402
import freeze_plan as FP  # noqa: E402

PACK = os.path.join(_HERE, "fixtures", "kf_pack_min")


class FromKfTest(unittest.TestCase):
    def setUp(self):
        # the pack is an SGLang task: plan + init must not depend on the framework of the image the tests run in
        # (fw_detect refuses an explicit framework the image does not run; MK_FW_DETECT=off = CPU tooling / tests)
        env = unittest.mock.patch.dict(os.environ, {"MK_FW_DETECT": "off"})
        env.start()
        self.addCleanup(env.stop)
        self.tmp = tempfile.mkdtemp()
        self.model = os.path.join(self.tmp, "model")
        os.makedirs(self.model)
        self.lock = os.path.join(self.tmp, "gpu_lock.sh")
        self.pack = os.path.join(self.tmp, "pack")
        shutil.copytree(PACK, self.pack)
        with open(os.path.join(self.pack, "meta.json")) as fh:
            self.raw = json.load(fh)
        # the fixture's cases are all target_verify (no decode case: refused, test_target_verify_only_pack_is_refused);
        # the copy's are decode so every other test means what it meant before decode-only (K3)
        self._edit(lambda m: [c.update(step_type="decode") for c in m["cases"]])
        with open(os.path.join(self.pack, "meta.json")) as fh:
            self.meta = json.load(fh)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _edit(self, fn, path="meta.json"):
        p = os.path.join(self.pack, path)
        with open(p) as fh:
            d = json.load(fh)
        fn(d)
        with open(p, "w") as fh:
            json.dump(d, fh)

    def _run(self, *extra, out=None):
        out = out or os.path.join(self.tmp, "task", "freeze_spec.json")
        argv = ["from-kf", self.pack, "--out", out, "--model", self.model, "--gpu-lock", self.lock,
                "--gpu-pool", "2", "--tp-groups", "4+5"] + list(extra)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(FP.main(argv), 0)
        with open(out) as fh:
            return json.load(fh)

    def _direct(self, *init_args):
        """The spec of the direct path: freeze_layer init with the same values by hand."""
        task = os.path.join(self.tmp, "direct")
        m, r = self.meta, self.meta["regime"]
        argv = ["init", "--task", task, "--ut-mode", "lite", "--kind", m["layer_kind"],
                "--target", m["target_callable"], "--index", str(m["representative_index"]),
                "--layer-indices", ",".join(map(str, m["layer_indices"])), "--model", self.model,
                "--tp", str(m["tp"]), "--tp-groups", "4+5", "--gpu-pool", "2",
                "--contexts", ",".join(map(str, m["context_buckets"])), "--widths", ",".join(map(str, m["widths"])),
                "--framework", "sglang", "--framework-info", json.dumps(m["framework"]), "--gfx", m["gfx"],
                "--gpu-lock", self.lock] + list(init_args)
        for k, v in r["env"].items():
            argv += ["--env", f"{k}={v}"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(FL.main(argv + ["--"] + shlex.split(r["serve_flags"])), 0)
        with open(os.path.join(task, "freeze_spec.json")) as fh:
            return json.load(fh)

    def _kf_workload(self):
        return os.path.join(self.tmp, "task", "kf_workload.json")

    def test_spec_is_the_direct_paths_plus_kf(self):
        spec = self._run()
        kf = spec.pop("kf")
        self.assertEqual(spec, self._direct("--workload", self._kf_workload()))
        self.assertEqual(spec["ut_mode"], "lite")
        self.assertEqual(spec["input_source"], "prefix")
        self.assertEqual(spec["widths"], [6, 12, 18, 24, 30, 36, 42, 48])
        self.assertEqual(spec["contexts"], [204800, 212992, 221184, 229376, 245760, 253952])
        self.assertEqual(spec["target"],
                         "sglang.srt.models.deepseek_v4_platform_stage:forward_hc_pre_from_prev_fused_boundary")
        self.assertEqual((spec["tp"], spec["tp_groups"], spec["index"]), (2, "4+5", 0))
        self.assertEqual(spec["layer_indices"], list(range(40)))
        self.assertEqual(spec["framework"]["name"], "sglang")
        self.assertIn("--speculative-algorithm", spec["serve_flags"])
        self.assertEqual(spec["env"]["SGLANG_USE_AITER"], "1")
        self.assertEqual(kf["required_gpu_count"], 2)
        self.assertEqual(kf["regime"], self.meta["regime"])
        self.assertEqual([c["weight"] for c in kf["cases"]], [c["weight"] for c in self.meta["cases"]])
        self.assertEqual(kf["layer_variants"], self.meta["layer_variants"])
        self.assertEqual(kf["live_call_path"], self.meta["live_call_path"])
        self.assertEqual(kf["target_callable"], spec["target"])

    def test_commit_from_the_version_when_the_pack_records_none(self):
        # kf_mono's pack records {name, version}: the commit is the version's +g<hash> (verify_freeze needs it)
        self._edit(lambda m: m["framework"].pop("commit"))
        self.assertEqual(self._run()["framework"]["commit"], "6be0d75ae0")
        self._edit(lambda m: m["framework"].update(version="0.5.23"))
        self.assertNotIn("commit", self._run()["framework"])

    def test_flags_pass_through(self):
        spec = self._run("--steps", "4", "--tol", "0.05", "--compress-ratios", "4", "--random-draws", "3")
        spec.pop("kf")
        self.assertEqual(spec, self._direct("--steps", "4", "--tol", "0.05", "--compress-ratios", "4",
                                            "--random-draws", "3", "--workload", self._kf_workload()))

    def test_case_weights_become_the_task_workload(self):
        spec = self._run()
        self.assertEqual(spec["workload"], self._kf_workload())
        with open(spec["workload"]) as fh:
            wl = json.load(fh)
        want = {f"w{c['width']}_ctx{c['context']}": c["weight"] for c in self.meta["cases"]}
        self.assertEqual(len(want), len(self.meta["cases"]))   # the fixture's (width, context) are distinct
        self.assertEqual(wl["weights"], want)
        self.assertIn("cases[].weight", wl["evidence"])
        self.assertIn(os.path.join(self.pack, "meta.json"), wl["evidence"])
        # the shape ut_manifest.generate_prefix reads (meta.workload = the file's JSON)
        import ut_manifest as UM
        for c in self.meta["cases"]:
            self.assertIn(UM.sig_of(c["width"], c["context"]), wl["weights"])
        self.assertEqual(sorted(wl), ["evidence", "weights"])

    def test_weights_of_one_signature_are_summed(self):
        extra = {"sig": "decode_w6_ctx212992", "step_type": "decode", "width": 6, "context": 212992, "weight": 0.25}
        self._edit(lambda m: m["cases"].append(extra))
        spec = self._run()
        with open(spec["workload"]) as fh:
            wl = json.load(fh)
        first = self.meta["cases"][0]
        self.assertEqual((first["width"], first["context"]), (6, 212992))
        self.assertAlmostEqual(wl["weights"]["w6_ctx212992"], first["weight"] + 0.25, places=12)
        self.assertEqual(len(wl["weights"]), len(self.meta["cases"]))

    def _workload(self, spec):
        with open(spec["workload"]) as fh:
            return json.load(fh)

    def test_target_verify_only_pack_is_refused(self):
        self._edit(lambda m: (m.clear(), m.update(self.raw)))
        self.assertEqual({c["step_type"] for c in self.raw["cases"]}, {"target_verify"})
        out = os.path.join(self.tmp, "task", "freeze_spec.json")
        with self.assertRaisesRegex(SystemExit, r"no decode case \(step_types \['target_verify'\]\)"):
            self._run(out=out)
        self.assertFalse(os.path.exists(out))
        self.assertFalse(os.path.exists(self._kf_workload()))

    def _mixed(self):
        """cases 0-3 decode (one without step_type), 4-6 target_verify, 7 prefill_chunk."""
        def fn(m):
            for i, c in enumerate(m["cases"]):
                c["step_type"] = "decode" if i < 3 else self.raw["cases"][i]["step_type"]
            m["cases"][3].pop("step_type")
            m["cases"][7]["step_type"] = "prefill_chunk"
        self._edit(fn)
        with open(os.path.join(self.pack, "meta.json")) as fh:
            return json.load(fh)

    def test_mixed_pack_freezes_decode_only(self):
        m = self._mixed()
        spec = self._run()
        kf = spec.pop("kf")
        dec, exc = m["cases"][:4], m["cases"][4:]
        self.assertEqual(kf["cases"], dec)
        self.assertEqual(kf["excluded_step_types"], ["prefill_chunk", "target_verify"])
        self.assertEqual([(e["sig"], e["step_type"], e["width"], e["context"], e["weight"]) for e in kf["excluded_cases"]],
                         [(c["sig"], c["step_type"], c["width"], c["context"], c["weight"]) for c in exc])
        for e in kf["excluded_cases"]:
            self.assertIn(f"step_type {e['step_type']}: ", e["reason"])
            self.assertIn("decode", e["reason"])
        self.assertAlmostEqual(kf["excluded_weight"], sum(c["weight"] for c in exc), places=12)
        self.assertEqual(kf["step_type_default"], "no step_type: decode")
        # the grid narrows to the decode cases' widths / contexts (meta order); the pack's raw lists are kept
        self.assertEqual((kf["pack_widths"], kf["pack_context_buckets"]), (m["widths"], m["context_buckets"]))
        self.assertEqual(spec["widths"], [6, 12, 18, 24])
        self.assertEqual(spec["contexts"], [212992, 221184, 229376])
        # = the direct path with the narrowed grid
        m2 = dict(self.meta, widths=spec["widths"], context_buckets=spec["contexts"])
        self.meta, keep = m2, self.meta
        try:
            self.assertEqual(spec, self._direct("--workload", self._kf_workload()))
        finally:
            self.meta = keep
        # the workload: decode weights only, normalized to sum 1; nothing moved to another phase
        wl = self._workload(spec)
        tot = sum(c["weight"] for c in dec)
        self.assertEqual(sorted(wl["weights"]), sorted(f"w{c['width']}_ctx{c['context']}" for c in dec))
        for c in dec:
            self.assertAlmostEqual(wl["weights"][f"w{c['width']}_ctx{c['context']}"], c["weight"] / tot, places=12)
        self.assertAlmostEqual(sum(wl["weights"].values()), 1.0, places=12)
        self.assertEqual(sorted(wl), ["evidence", "excluded_step_types", "excluded_weight", "normalization", "weights"])
        self.assertEqual(wl["excluded_step_types"], kf["excluded_step_types"])
        self.assertEqual(wl["excluded_weight"], kf["excluded_weight"])
        self.assertIn("decode", wl["normalization"])

    def test_mixed_pack_with_an_explicit_workload_still_narrows(self):
        self._mixed()
        mine = os.path.join(self.tmp, "my_workload.json")
        spec = self._run("--workload", mine)
        self.assertEqual(spec["workload"], mine)
        self.assertFalse(os.path.exists(self._kf_workload()))
        self.assertEqual(spec["widths"], [6, 12, 18, 24])
        self.assertEqual(spec["kf"]["excluded_step_types"], ["prefill_chunk", "target_verify"])

    def test_the_mixed_workload_reaches_the_manifest(self):
        self._mixed()
        spec = self._run()
        import ut_manifest as UM
        task = os.path.join(self.tmp, "mtask")
        os.makedirs(task)
        with open(os.path.join(task, "meta.json"), "w") as fh:
            json.dump({"widths": spec["widths"], "context_buckets": spec["contexts"], "tp": 2,
                       "framework": {"name": "vllm"}, "workload": self._workload(spec)}, fh)
        man = UM.generate_prefix(task)
        self.assertEqual(man["workload"]["weighting"], "observed")
        self.assertEqual(man["workload"]["excluded_step_types"], ["prefill_chunk", "target_verify"])
        self.assertIn("normalization", man["workload"])
        self.assertEqual({c["regime"] for c in man["layer_cases"]}, {"decode"})
        self.assertEqual(UM.problems(man, json.load(open(os.path.join(task, "meta.json")))), [])

    def test_step_type_less_or_all_decode_pack_adds_nothing(self):
        """No excluded case: the spec and kf_workload.json are what they were before decode-only (no new key; the
        byte comparison against the base code is in the K3 C2 run)."""
        # + deploy_regime (A3: always written; = the pack's regime serve_flags / env without an override)
        old_kf = ["cases", "deploy_regime", "layer_variants", "live_call_path", "pack", "regime", "required_gpu_count",
                  "target_callable"]
        for name, fn in (("decode", lambda m: None),
                         ("no step_type", lambda m: [c.pop("step_type") for c in m["cases"]]),
                         ("empty step_type", lambda m: [c.update(step_type="") for c in m["cases"]])):
            with self.subTest(name):
                self._edit(fn)
                spec = self._run()
                kf = spec.pop("kf")
                self.assertEqual(sorted(kf), old_kf)
                self.assertEqual(spec["widths"], self.meta["widths"])
                self.assertEqual(spec["contexts"], self.meta["context_buckets"])
                self.assertEqual(sorted(self._workload(spec)), ["evidence", "weights"])
                self.assertEqual(spec, self._direct("--workload", self._kf_workload()))

    def test_an_explicit_workload_wins_and_no_cases_means_none(self):
        mine = os.path.join(self.tmp, "my_workload.json")
        spec = self._run("--workload", mine)
        self.assertEqual(spec["workload"], mine)
        self.assertFalse(os.path.exists(self._kf_workload()))
        self._edit(lambda m: m.update(cases=[]))
        spec = self._run()
        self.assertEqual(spec["workload"], "")
        self.assertFalse(os.path.exists(self._kf_workload()))

    def test_variant_selects_its_layers_and_representative(self):
        spec = self._run("--variant", "compress_ratio_0_window_only", "--index", "1")
        self.assertEqual((spec["kind"], spec["layer_indices"], spec["index"]),
                         ("compress_ratio_0_window_only", [0, 1], 1))
        self._edit(lambda m: m["layer_variants"]["representative_per_variant"].update(compress_ratio_1=21))
        spec = self._run("--variant", "compress_ratio_1", "--kind", "r1")
        self.assertEqual((spec["kind"], spec["index"]), ("r1", 21))
        self.assertEqual(spec["layer_indices"], list(range(20, 40)))

    def test_variant_without_a_representative_needs_index(self):
        with self.assertRaisesRegex(SystemExit, "--index"):
            self._run("--variant", "compress_ratio_2")
        with self.assertRaisesRegex(SystemExit, "not one of the kind"):
            self._run("--variant", "compress_ratio_2", "--index", "30")
        with self.assertRaisesRegex(SystemExit, "no layer list"):
            self._run("--variant", "representative_per_variant")

    def test_missing_or_conflicting_fields_are_errors(self):
        cases = [
            ("widths", lambda m: m.pop("widths"), "no 'widths'"),
            ("context_buckets", lambda m: m.pop("context_buckets"), "no 'context_buckets'"),
            ("target_callable", lambda m: m.pop("target_callable"), "no 'target_callable'"),
            ("regime", lambda m: m.pop("regime"), "no 'regime'"),
            ("tp", lambda m: m.update(tp=4), "tp_size"),
            ("weight", lambda m: m["cases"][0].pop("weight"), "has no weight"),
            ("case width", lambda m: m["cases"][0].update(width=7), "outside"),
            ("level", lambda m: m.update(level="L3"), "L4"),
        ]
        orig = self.meta
        for name, fn, msg in cases:
            with self.subTest(name):
                self._edit(lambda m: (m.clear(), m.update(json.loads(json.dumps(orig)))))
                self._edit(fn)
                with self.assertRaisesRegex(SystemExit, msg):
                    self._run()

    def test_requested_kernel_must_agree(self):
        self._edit(lambda r: r.update(widths=[6]), "kernels/requested_kernel.json")
        with self.assertRaisesRegex(SystemExit, "requested_kernel.widths"):
            self._run()
        self._edit(lambda r: r.update(widths=self.meta["widths"], required_gpu_count=4),
                   "kernels/requested_kernel.json")
        with self.assertRaisesRegex(SystemExit, "required_gpu_count"):
            self._run()

    def test_machine_local_values_come_from_flags(self):
        out = os.path.join(self.tmp, "x.json")
        base = ["from-kf", self.pack, "--out", out, "--gpu-pool", "2", "--tp-groups", "4+5"]
        with self.assertRaisesRegex(SystemExit, "--model"):   # meta.model_path is not a dir here
            FP.main(base + ["--gpu-lock", self.lock])
        env = os.environ.pop("GPU_LOCK", None)
        try:
            with self.assertRaisesRegex(SystemExit, "gpu-lock"):
                FP.main(base + ["--model", self.model])
        finally:
            if env is not None:
                os.environ["GPU_LOCK"] = env
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            FP.main(["from-kf", self.pack, "--out", out, "--model", self.model, "--gpu-lock", self.lock,
                     "--gpu-pool", "2"])   # --tp-groups is required
        self.assertFalse(os.path.exists(out))


class FromKfVerifyTest(FromKfTest):
    """D1: a vLLM pack with a speculative config keeps its target_verify cases (width % (k + 1) == 0) as verify
    cases of width / (k + 1) requests; draft / prefill_chunk stay excluded with their own reasons; an SGLang pack or
    one without k excludes target_verify as before."""

    K = 5   # the fixture's widths 6..48 = 1..8 requests x q 6

    def _vllm(self, k=K, flag=True, regime_k=None, mixed=False):
        def fn(m):
            m.clear()
            m.update(json.loads(json.dumps(self.raw)))
            m["framework"]["name"] = "vllm"
            m["regime"]["framework"] = "vllm"
            flags = "--tensor-parallel-size 2 --max-model-len 300000 --no-enable-prefix-caching"
            if flag:
                flags += f" --speculative-config '{{\"method\":\"mtp\",\"num_speculative_tokens\":{k}}}'"
            m["regime"]["serve_flags"] = flags
            m["regime"]["speculative"] = {} if regime_k is None else {"num_speculative_tokens": regime_k}
            if mixed:
                m["cases"][0]["step_type"] = "decode"
                m["cases"][1]["step_type"] = "decode"
                m["cases"][6]["step_type"] = "draft"
                m["cases"][7]["step_type"] = "prefill_chunk"
        self._edit(fn)
        with open(os.path.join(self.pack, "meta.json")) as fh:
            return json.load(fh)

    def test_verify_only_pack_is_frozen_as_verify(self):
        m = self._vllm()
        spec = self._run()
        kf = spec.pop("kf")
        self.assertEqual((spec["spec_k"], spec["verify_reqs"], spec["widths"]), (self.K, list(range(1, 9)), []))
        self.assertEqual(spec["contexts"], m["context_buckets"])
        self.assertEqual(kf["verify"], {"k": self.K, "q": self.K + 1, "reqs": list(range(1, 9)),
                                        "widths": [6, 12, 18, 24, 30, 36, 42, 48]})
        self.assertNotIn("excluded_step_types", kf)
        self.assertEqual(kf["cases"], m["cases"])
        wl = self._workload(spec)
        self.assertEqual(sorted(wl["weights"]),
                         sorted(f"w{c['width']}_ctx{c['context']}_q6" for c in m["cases"]))
        self.assertEqual(sorted(wl), ["evidence", "weights"])

    def test_mixed_vllm_pack_keeps_verify_only(self):
        m = self._vllm(mixed=True)
        spec = self._run()
        kf = spec["kf"]
        # a decode row of a speculative deployment is a spec row (0 drafts): excluded, never frozen as plain decode
        self.assertEqual(kf["excluded_step_types"], ["decode", "draft", "prefill_chunk"])
        reasons = {e["step_type"]: e["reason"] for e in kf["excluded_cases"]}
        self.assertIn("draft module's own layer", reasons["draft"])
        self.assertIn("no prefill chunk", reasons["prefill_chunk"])
        self.assertIn("is a spec row", reasons["decode"])
        self.assertEqual(spec["widths"], [])
        self.assertEqual(spec["verify_reqs"], [3, 4, 5, 6])
        self.assertEqual(spec["spec_k"], self.K)
        wl = self._workload(spec)
        kept = m["cases"][2:6]
        self.assertAlmostEqual(sum(wl["weights"].values()), 1.0, places=12)
        self.assertNotIn("w6_ctx212992", wl["weights"])
        self.assertIn("w18_ctx229376_q6", wl["weights"])
        self.assertEqual(wl["normalization"], "target_verify cases only, weight / sum(their weights)")
        self.assertEqual(len(wl["weights"]), len(kept))
        self.assertEqual(kf["cases"], kept)

    def test_spec_pack_without_verify_case_is_refused(self):
        def fn(m):
            for c in m["cases"]:
                c["step_type"] = "decode"
        self._vllm()
        self._edit(fn)
        with self.assertRaisesRegex(SystemExit, "no target_verify case"):
            self._run()

    def test_width_not_a_multiple_of_q_is_excluded(self):
        self._vllm(k=3, mixed=True)      # q 4: widths 12, 24, 36 divide, 18, 30 do not
        spec = self._run()
        kf = spec["kf"]
        self.assertEqual(spec["verify_reqs"], [6, 9])
        bad = [e for e in kf["excluded_cases"] if e["step_type"] == "target_verify"]
        self.assertEqual(sorted(e["width"] for e in bad), [18, 30])
        self.assertIn("width % (k + 1) == 0", bad[0]["reason"])

    def test_k_needs_the_serve_flag_and_must_agree(self):
        self._vllm(flag=False, regime_k=self.K)      # the freeze's serve flags must carry the config itself
        with self.assertRaisesRegex(SystemExit, r"no decode case"):
            self._run()
        self._vllm(regime_k=self.K)
        self.assertEqual(self._run()["spec_k"], self.K)
        self._vllm(regime_k=3)
        with self.assertRaisesRegex(SystemExit, "!= regime.speculative"):
            self._run()

    def test_no_k_keeps_the_decode_only_behaviour(self):
        self._vllm(flag=False)
        with self.assertRaisesRegex(SystemExit, r"no decode case \(step_types \['target_verify'\]\)"):
            self._run()

    def test_split_without_verify_is_decode_split(self):
        cases = [{"sig": "a", "step_type": "decode", "width": 1, "context": 10, "weight": 1.0},
                 {"sig": "b", "step_type": "target_verify", "width": 4, "context": 10, "weight": 1.0}]
        self.assertEqual(FP.phase_split(cases, [1, 4], [10], None), FP.decode_split(cases, [1, 4], [10]) + ([],))
        self.assertIsNone(FP.pack_spec_k({}, ["--speculative-config", '{"num_speculative_tokens": 3}'], "sglang"))


if __name__ == "__main__":
    unittest.main()
