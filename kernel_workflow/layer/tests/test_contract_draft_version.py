"""CPU tests of the V1 version check in contract_draft (task_packages, tables_used, version_check, draft output).

Aligned drafts must be byte-identical to what they were before the check existed; mismatched ones only add
``draft_report.json`` ``version_mismatch`` + widened ``resolve_notes`` and the draft stdout key."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from copy import deepcopy
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, _HERE)

import contract_draft as CD  # noqa: E402
from test_backend_table_versions import DSV4_FW, NEW_SGL_FW, NEW_VLLM_FW, SGL_FW  # noqa: E402
from test_contract_draft import _synthetic  # noqa: E402

# the old vLLM image's packages as a new Freeze would record them (+ hip, which only rocm-sdk citations need)
OLD_VLLM_PACKAGES = {"aiter": {"dist": "amd-aiter", "version": "0.1.26", "commit": ""},
                     "triton": {"dist": "triton", "version": "3.8.0+git669b31ac", "commit": ""},
                     "torch": {"dist": "torch", "version": "2.13.0+rocm10.0.0", "commit": ""},
                     "hip": {"dist": "hip", "version": "7.15.26333", "commit": ""}}
OLD_SGL_PACKAGES = {"aiter": {"dist": "amd-aiter", "version": "0.1.26.dev144+g285579b62.d20261115",
                              "commit": "285579b6211b0da30f35b91a890c29c823597cd1"}}
KINDS = ("dense_bf16", "dense_fp8", "moe", "mla")


def _facts(kind, fw):
    f = _synthetic(kind)
    f["meta"] = dict(f.get("meta") or {}, framework=deepcopy(fw))
    return f


def _quiet():
    return contextlib.redirect_stderr(io.StringIO())


class TaskPackagesTest(unittest.TestCase):
    def test_recorded_packages_win(self):
        f = {"meta": {"framework": NEW_VLLM_FW}}
        with mock.patch.object(CD, "_image_package", side_effect=AssertionError("image read")):
            got = CD.task_packages(f, ["aiter", "triton"])
        self.assertEqual(got["aiter"], {"version": "0.1.29.post1", "commit": "", "dist": "amd-aiter",
                                        "source": "meta.framework.packages"})
        self.assertEqual(got["triton"]["version"], "3.8.0+git669b31ac")

    def test_the_drafting_image_only_when_it_is_the_freeze_image(self):
        f = {"meta": {"framework": DSV4_FW}}
        img = {"aiter": {"dist": "amd-aiter", "version": "0.1.26", "commit": ""}}
        with mock.patch.object(CD, "_installed_version", lambda d: DSV4_FW["version"]), \
                mock.patch.object(CD, "_image_package", lambda p: img.get(p)), \
                mock.patch.dict(os.environ, {CD.IMAGE_DIGEST_ENV: DSV4_FW["image_digest"]}):
            got = CD.task_packages(f, ["aiter", "hip"])
        self.assertEqual(got["aiter"]["source"], f"image {DSV4_FW['image_digest']}")
        self.assertEqual(got["aiter"]["version"], "0.1.26")
        self.assertIn("not installed", got["hip"]["unknown"])
        # another digest: unknown, never the drafting image's value
        with mock.patch.object(CD, "_installed_version", lambda d: DSV4_FW["version"]), \
                mock.patch.object(CD, "_image_package", side_effect=AssertionError("image read")), \
                mock.patch.dict(os.environ, {CD.IMAGE_DIGEST_ENV: "sha256:other"}):
            got = CD.task_packages(f, ["aiter"])
        self.assertIn("digest", got["aiter"]["unknown"])
        self.assertIn("aiter", got["aiter"]["unknown"])
        # the digest unset and another installed framework
        env = {k: v for k, v in os.environ.items() if k != CD.IMAGE_DIGEST_ENV}
        with mock.patch.object(CD, "_installed_version", lambda d: "0.34.1rc1"), \
                mock.patch.object(CD, "_image_package", side_effect=AssertionError("image read")), \
                mock.patch.dict(os.environ, env, clear=True):
            got = CD.task_packages(f, ["aiter"])
        self.assertIn("is not the Freeze image's", got["aiter"]["unknown"])

    def test_old_task_without_packages_or_digest_is_unknown(self):
        env = {k: v for k, v in os.environ.items() if k != CD.IMAGE_DIGEST_ENV}
        with mock.patch.object(CD, "_installed_version", lambda d: SGL_FW["version"]), \
                mock.patch.dict(os.environ, env, clear=True):
            got = CD.task_packages({"meta": {"framework": SGL_FW}}, ["aiter"])
        self.assertIn("IMAGE_DIGEST=unset", got["aiter"]["unknown"])


class VersionCheckTest(unittest.TestCase):
    def check(self, kind, fw):
        f = _facts(kind, fw)
        stages, checks, report = CD.build_stages(f)
        before = deepcopy((stages, checks, report))
        with _quiet():
            vm = CD.version_check(f, stages, report)
        return f, stages, checks, report, before, vm

    def test_aligned_leaves_everything_untouched(self):
        fw = dict(DSV4_FW, packages=OLD_VLLM_PACKAGES)
        for kind in KINDS:
            with self.subTest(kind=kind):
                _, stages, checks, report, before, vm = self.check(kind, fw)
                self.assertEqual(vm, [])
                self.assertNotIn("version_mismatch", report)
                self.assertEqual(json.dumps((stages, checks, report), sort_keys=False),
                                 json.dumps(before, sort_keys=False))

    def test_aligned_prints_one_stderr_line(self):
        f = _facts("dense_fp8", dict(DSV4_FW, packages=OLD_VLLM_PACKAGES))
        stages, _, report = CD.build_stages(f)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            CD.version_check(f, stages, report)
        self.assertRegex(err.getvalue(), r"^\[contract_draft\] VERSION_CHECK aligned \(\d+ tables\)\n$")

    def test_framework_mismatch_flags_every_table_and_widens_the_notes(self):
        fw = dict(DSV4_FW, src_commit="deadbeefdeadbeefdeadbeefdeadbeefdeadbeef", packages=OLD_VLLM_PACKAGES)
        f, stages, checks, report, before, vm = self.check("dense_fp8", fw)
        self.assertEqual((stages, checks), before[:2])          # op_params, resolve_ok, template: untouched
        used = CD.tables_used(stages, f, before[2])
        self.assertEqual([(e["table"], e["op"]) for e in vm], [(u["table"], u["op"]) for u in used])
        self.assertEqual(report["version_mismatch"], vm)
        for e in vm:
            self.assertEqual(e["framework"]["verdict"], "mismatch")
            self.assertEqual((e["reason"], e["framework"]["table_commit"]), ("version_mismatch", "f09d5e30c"))
            self.assertIn("fit-params", e["action"])
        # every template stage: all op_params unverified, existing source_read ones first
        old_notes = {(n["stage"], n["op"]): n for n in before[2]["resolve_notes"]}
        for st in stages:
            t = st.get("template")
            if not t:
                continue
            with self.subTest(stage=st["id"]):
                n = next(n for n in report["resolve_notes"] if n["stage"] == st["id"] and n["op"] == t["op"]
                         and "version_mismatch" in n)
                had = list((old_notes.get((st["id"], t["op"])) or {}).get("unverified") or [])
                self.assertEqual(n["unverified"][:len(had)], had)
                self.assertEqual(set(n["unverified"]), set(had) | set(t["op_params"]))
                self.assertEqual(n["version_mismatch"], t["backend"] if "/" in t["backend"] else f"vllm/{t['backend']}")
                self.assertEqual(set(n["unverified_reason"]), set(n["unverified"]))
                for k, why in n["unverified_reason"].items():
                    self.assertEqual(why, "source_read" if k in had else "version_mismatch")
        # the notes that were there keep their other keys
        for (sid, op), n0 in old_notes.items():
            n = next(n for n in report["resolve_notes"] if n["stage"] == sid and n["op"] == op)
            for k in ("missing", "out_of_scope", "missing_how"):
                self.assertEqual(n.get(k), n0.get(k))

    def test_package_only_mismatch_flags_the_aiter_tables(self):
        pk = dict(OLD_VLLM_PACKAGES, aiter={"dist": "amd-aiter", "version": "0.1.27", "commit": ""})
        f, stages, _, report, before, vm = self.check("moe", dict(DSV4_FW, packages=pk))
        tables = {e["table"] for e in vm}
        self.assertIn("vllm/aiter_w4a16_moe", tables)
        self.assertIn("vllm/tp_all_reduce", tables)
        self.assertNotIn("vllm/ir_rms_norm", tables)          # cites no external package
        for e in vm:
            self.assertEqual(e["framework"]["verdict"], "aligned")
            self.assertEqual({p["package"] for p in e["packages"] if p["verdict"] != "aligned"}, {"aiter"})
        self.assertEqual(stages, before[0])

    def test_all_reduce_rounding_is_listed(self):
        fw = dict(DSV4_FW, src_commit="deadbeefdeadbeefdeadbeefdeadbeefdeadbeef", packages=OLD_VLLM_PACKAGES)
        _, stages, _, _, _, vm = self.check("dense_bf16", fw)
        ar = next(e for e in vm if e["table"] == "vllm/tp_all_reduce")
        self.assertEqual(ar["op"], "all_reduce")
        self.assertIn("ar_round", ar["uses"])
        self.assertEqual(ar["fields"][0], "ar_round")
        self.assertTrue(set(ar["stages"]) >= {s["id"] for s in stages if (s.get("allreduce") or {}).get("round")})
        kv = next(e for e in vm if e["table"] == "vllm/TRITON_ATTN_DIFFKV" and e["op"] == "decode_attention")
        self.assertIn("kv_write", kv["uses"])
        self.assertIn("kv_write.kv_fmt", kv["fields"])

    def test_unknown_packages_count_as_not_aligned(self):
        env = {k: v for k, v in os.environ.items() if k != CD.IMAGE_DIGEST_ENV}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(CD, "_installed_version", lambda d: DSV4_FW["version"]):
            _, _, _, report, _, vm = self.check("dense_fp8", DSV4_FW)    # old task: no packages, no digest
        self.assertTrue(vm)
        p = [p for e in vm for p in e["packages"] if p["package"] == "aiter"]
        self.assertTrue(p and all(x["verdict"] == "unknown" and "digest" in x["why"] for x in p))
        self.assertTrue(all(e["framework"]["verdict"] == "aligned" for e in vm))

    def test_new_images(self):
        """New vLLM 5aea305 (aiter 0.1.29.post1): framework mismatch everywhere, aiter mismatch on aiter tables."""
        _, _, _, _, _, vm = self.check("moe", NEW_VLLM_FW)
        self.assertTrue(vm)
        for e in vm:
            self.assertEqual(e["framework"]["verdict"], "mismatch")
            for p in e["packages"]:
                self.assertEqual(p["verdict"], "mismatch" if p["package"] == "aiter" else "aligned", p)
        self.assertTrue(any(p["package"] == "aiter" for e in vm for p in e["packages"]))


class SglangVersionCheckTest(unittest.TestCase):
    """SGLang tables cite aiter by commit: aligned on both images; the new src_commit mismatches every table."""

    def _facts(self, fw):
        f = _synthetic("dense_fp8")
        f.update(framework="sglang", meta={"framework": deepcopy(fw)}, ar_backend_table="sgl_tp_all_reduce",
                 ar_round_source="backend_table sglang/sgl_tp_all_reduce")
        return f

    def test_tables_used_from_the_report(self):
        stages = [{"id": "qkv_proj", "template": {"op": "linear", "backend": "sglang/sgl_fp8_block_linear",
                                                  "op_params": {"weight_fmt": "fp8", "acc": "fp32"}}},
                  {"id": "o_proj_ar", "allreduce": {"round": "trunc"}}]
        report = {"backends": {"ar_round_source": "backend_table sglang/sgl_tp_all_reduce"},
                  "ref_specs": {"qkv_proj": {"native": [["sgl_fp8_block_linear", "linear"]]}}}
        for fw, want in ((dict(SGL_FW, packages=OLD_SGL_PACKAGES), 0), (NEW_SGL_FW, 2)):
            f = self._facts(fw)
            rep = deepcopy(report)
            with _quiet():
                vm = CD.version_check(f, deepcopy(stages), rep)
            self.assertEqual(len(vm), want)
            for e in vm:
                self.assertEqual(e["framework"]["verdict"], "mismatch")
                self.assertEqual(e["framework"]["task_src_commit"], "385262cabbae1ce315ce0576e0219b4e56f29288")
                self.assertEqual([(p["package"], p["verdict"]) for p in e["packages"]], [("aiter", "aligned")])
            if want:
                self.assertEqual([(e["table"], e["uses"]) for e in vm],
                                 [("sglang/sgl_fp8_block_linear", ["op_params", "native_sources"]),
                                  ("sglang/sgl_tp_all_reduce", ["ar_round"])])
                n = rep["resolve_notes"][0]
                self.assertEqual((n["stage"], n["unverified"], n["version_mismatch"]),
                                 ("qkv_proj", ["weight_fmt", "acc"], "sglang/sgl_fp8_block_linear"))

    def test_unresolved_template_names_the_table_op_params(self):
        """A template the draft could not resolve (op_params {}, resolve_ok False) still rests on its table:
        fields and unverified list every op_param that table derives."""
        from backend_table import load
        want = list(load("sgl_aiter_rmsnorm", "sglang")["ops"]["rmsnorm"]["op_params"])
        self.assertTrue(want)
        stages = [{"id": "input_norm", "template": {"op": "rmsnorm", "backend": "sglang/sgl_aiter_rmsnorm",
                                                    "op_params": {}, "resolve_ok": False}}]
        report = {"resolve_notes": [{"stage": "input_norm", "backend": "sglang/sgl_aiter_rmsnorm", "op": "rmsnorm",
                                     "missing": ["eps"], "out_of_scope": [], "unverified": [], "missing_how": {}}]}
        f = self._facts(NEW_SGL_FW)
        before = deepcopy(stages)
        with _quiet():
            vm = CD.version_check(f, stages, report)
        self.assertEqual(stages, before)
        e = next(e for e in vm if e["table"] == "sglang/sgl_aiter_rmsnorm")
        self.assertEqual((e["uses"], e["fields"]), (["op_params"], want))
        n = report["resolve_notes"][0]
        self.assertEqual(n["unverified"], want)
        self.assertEqual(n["unverified_reason"], {k: "version_mismatch" for k in want})
        self.assertEqual(n["missing"], ["eps"])


class DraftStdoutTest(unittest.TestCase):
    def _run(self, result):
        import contract_stage as CS
        d = tempfile.mkdtemp()
        try:
            with open(os.path.join(d, "meta.json"), "w") as fh:
                json.dump({"layer_kind": "k", "framework": {"name": "vllm"}}, fh)
            out = io.StringIO()
            with mock.patch.object(CD, "draft", lambda *a, **k: result), \
                    mock.patch.object(CS, "_save_pre_contract", lambda t: None), contextlib.redirect_stdout(out):
                CS.main(["draft", "--task", d, "--out", os.path.join(d, "c"), "--json-only"])
            return json.loads(out.getvalue())
        finally:
            shutil.rmtree(d)

    def test_version_mismatch_only_when_present(self):
        base = {"ok": True, "out_dir": "/c", "n_stages": 1, "recipes": ["r"], "check_refs": None}
        self.assertEqual(list(self._run(dict(base))), ["ok", "out_dir", "n_stages", "recipes", "check_refs", "problems"])
        vm = [{"table": "vllm/tp_all_reduce", "op": "all_reduce", "stages": ["o_proj_ar"]}]
        got = self._run(dict(base, version_mismatch=vm))
        self.assertEqual(got["version_mismatch"], vm)


# Draft-level byte test on copies of real frozen tasks (read-only originals are copied; skipped without them).
# MK_V1_OLD_TASKS: ':'-separated task dirs (default: the DSv4 csa_moe and SGLang MiMo full_moe tasks of the
# earlier e2e runs, when present on this host).
_DEFAULT_TASKS = ("/nfs/data/dev_ji/avo/monokernel_dev/_scratch/geak_final_e2e/runs/e1_dsv4_ut/eval/layers/"
                  "DeepSeek-V4-Flash_csa_moe_tp4_task:"
                  "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/sgl_direct/runs/e2e_sgl/eval/layers/"
                  "MiMo-V2.6-Flash-MOPD_full_moe_tp4_task")
OLD_TASKS = [p for p in os.environ.get("MK_V1_OLD_TASKS", _DEFAULT_TASKS).split(":")
             if p and os.path.isfile(os.path.join(p, "meta.json"))]
OUT_FILES = ("stages.json", "draft_stages.json", "ref_stages.py", "draft_ref_stages.py", "native_sources.json",
             "draft_report.json")


def _copy_task(src, dst):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("cache", "_baseline_random*", "_pre_contract",
                                                            "_cand_overlay", "__pycache__"))


@unittest.skipUnless(OLD_TASKS, "no frozen task copies (MK_V1_OLD_TASKS)")
class DraftBytesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _task(self, src, **fw_edit):
        dst = os.path.join(self.tmp, "t", os.path.basename(src))
        shutil.rmtree(dst, ignore_errors=True)
        _copy_task(src, dst)
        p = os.path.join(dst, "meta.json")
        meta = json.load(open(p))
        meta["framework"] = dict(meta["framework"], **fw_edit)
        json.dump(meta, open(p, "w"), indent=2)
        return dst, meta

    def _draft(self, task, meta, out, noop=False):
        fw = meta["framework"]["name"]
        kw = {} if fw == "vllm" else {"framework": fw}
        ctx = mock.patch.object(CD, "version_check", lambda *a: []) if noop else contextlib.nullcontext()
        with ctx, _quiet():
            return CD.draft(task, out, **kw)

    def _bytes(self, out):
        return {f: open(os.path.join(out, f), "rb").read() for f in OUT_FILES if os.path.exists(os.path.join(out, f))}

    def test_aligned_draft_is_byte_identical(self):
        for src in OLD_TASKS:
            with self.subTest(task=os.path.basename(src)):
                fw = json.load(open(os.path.join(src, "meta.json")))["framework"]
                pk = OLD_SGL_PACKAGES if fw["name"] == "sglang" else OLD_VLLM_PACKAGES
                task, meta = self._task(src, packages=pk)
                a, b = os.path.join(self.tmp, "a"), os.path.join(self.tmp, "b")
                ra = self._draft(task, meta, a, noop=True)
                rb = self._draft(task, meta, b)
                self.assertNotIn("version_mismatch", rb)
                self.assertEqual(sorted(self._bytes(a)), sorted(OUT_FILES))
                self.assertEqual(self._bytes(a), self._bytes(b))
                self.assertEqual({k: v for k, v in ra.items() if k not in ("out_dir", "report")},
                                 {k: v for k, v in rb.items() if k not in ("out_dir", "report")})
                shutil.rmtree(a)
                shutil.rmtree(b)

    def test_new_src_commit_reports_and_changes_nothing_else(self):
        new = {"vllm": "5aea30579ad672c3c35be43112b7a1f7b293a09e", "sglang": "385262cabbae1ce315ce0576e0219b4e56f29288"}
        for src in OLD_TASKS:
            with self.subTest(task=os.path.basename(src)):
                fw = json.load(open(os.path.join(src, "meta.json")))["framework"]
                pk = OLD_SGL_PACKAGES if fw["name"] == "sglang" else OLD_VLLM_PACKAGES
                task, meta = self._task(src, packages=pk, src_commit=new[fw["name"]])
                a, b = os.path.join(self.tmp, "a"), os.path.join(self.tmp, "b")
                self._draft(task, meta, a, noop=True)
                rb = self._draft(task, meta, b)
                ba, bb = self._bytes(a), self._bytes(b)
                for f in OUT_FILES[:-1]:
                    self.assertEqual(ba[f], bb[f], f)
                ra, rep = json.loads(ba["draft_report.json"]), json.loads(bb["draft_report.json"])
                self.assertEqual(sorted(set(rep) - set(ra)), ["version_mismatch"])
                self.assertEqual([k for k in ra if ra[k] != rep[k]], ["resolve_notes"])
                self.assertTrue(rep["version_mismatch"])
                for e in rep["version_mismatch"]:
                    self.assertEqual(e["framework"]["verdict"], "mismatch")
                    self.assertTrue(all(p["verdict"] == "aligned" for p in e["packages"]), e["packages"])
                self.assertEqual(rb["version_mismatch"],
                                 [{"table": e["table"], "op": e["op"], "stages": e["stages"]}
                                  for e in rep["version_mismatch"]])
                shutil.rmtree(a)
                shutil.rmtree(b)


if __name__ == "__main__":
    unittest.main()
