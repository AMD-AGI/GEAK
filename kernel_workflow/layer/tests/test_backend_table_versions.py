"""CPU tests of backend_table's version helpers (V1): external labels, version equality, table alignment.

Real strings throughout: the labels the shipped tables cite, the versions installed in the old / new vLLM and
SGLang images (notes/v1_backend_tables.md, critic.md 1.4) and the two frozen tasks' meta.framework."""

import copy
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import backend_table as BT  # noqa: E402

# meta.framework of the frozen tasks (DSv4 csa_moe on vLLM, MiMo full_moe on SGLang), as recorded
DSV4_FW = {"name": "vllm", "commit": "5d35ce393", "src_commit": "f09d5e30c35862c19a17dd1706147d29d1f7c4f4",
           "image_digest": "sha256:0c030ba9e2e5fd2f45f2a048a1c8bb239d9674b63297166b79e258b4ce65c6cc",
           "version": "0.32.1rc1.dev602+g5d35ce393.rocm100"}
SGL_FW = {"name": "sglang", "commit": "d33d81fa9a", "src_commit": "22e1cb6d98476a936dad7e7e336b0d59f5055cbe",
          "image_digest": "sha256:2a5de3284b645fb0a7d92fbed57a630b7172f525b84fb7fe73bf3b44935a106d",
          "version": "0.5.23.dev20261115+gd33d81fa9a"}
# the new images (presets' --framework-info)
NEW_VLLM_FW = {"name": "vllm", "commit": "5aea30579", "src_commit": "5aea30579ad672c3c35be43112b7a1f7b293a09e",
               "image_digest": "sha256:52b79b6d055521197e4042eb5b28e6ef47c7edf0791ddc2cbe596975401f925c",
               "version": "0.34.1rc1.dev173+g5aea30579.rocm100",
               "packages": {"aiter": {"dist": "amd-aiter", "version": "0.1.29.post1", "commit": ""},
                            "triton": {"dist": "triton", "version": "3.8.0+git669b31ac", "commit": ""},
                            "torch": {"dist": "torch", "version": "2.13.0+rocm10.0.0", "commit": ""}}}
NEW_SGL_FW = {"name": "sglang", "commit": "512127045d", "src_commit": "385262cabbae1ce315ce0576e0219b4e56f29288",
              "image_digest": "sha256:08764853ae0b23f566e9247617d4a71f591cf1e3f8db2667c9f435026977b5e5",
              "version": "0.5.23.dev20261126+g512127045d",
              "packages": {"aiter": {"dist": "amd-aiter", "version": "0.1.26.dev144+g285579b62.d20261126",
                                     "commit": "285579b6211b0da30f35b91a890c29c823597cd1"},
                           "triton": {"dist": "triton", "version": "3.7.0+amd.rocm7.2.0.git89002410", "commit": ""},
                           "torch": {"dist": "torch", "version": "2.9.1+rocm7.2.0.lw.git7e1940d4", "commit": ""}}}
# what the old vLLM image (mk-vllm-001) has installed
OLD_VLLM_PKGS = {"aiter": {"version": "0.1.26", "commit": "", "source": "image"},
                 "triton": {"version": "3.8.0+git669b31ac", "commit": "", "source": "image"},
                 "torch": {"version": "2.13.0+rocm10.0.0", "commit": "", "source": "image"},
                 "hip": {"version": "7.15.26333", "commit": "", "source": "image"}}
OLD_SGL_PKGS = {"aiter": {"version": "0.1.26.dev144+g285579b62.d20261115",
                          "commit": "285579b6211b0da30f35b91a890c29c823597cd1", "source": "image"}}


def _pk(fw):
    return {k: dict(v, source="meta.framework.packages") for k, v in (fw.get("packages") or {}).items()}


class ParseExternalTest(unittest.TestCase):
    def p(self, label):
        r = BT.parse_external(label)
        return None if r is None else (r["package"], r["version"], r["kind"])

    def test_every_label_the_tables_cite(self):
        cases = {
            "aiter 0.1.26:ops/quant.py:64-94": ("aiter", "0.1.26", "version"),
            "aiter_meta 0.1.26:csrc/kernels/topk_softmax_kernels_group.cu": ("aiter", "0.1.26", "version"),
            "amd-aiter 0.1.26:ops/triton/_triton_kernels/quant/fused_fp8_quant.py": ("aiter", "0.1.26", "version"),
            "composable_kernel (aiter_meta 0.1.26):include/ck/x.hpp:1-2": ("aiter", "0.1.26", "version"),
            "torch 2.13.0+rocm10.0.0:torch/nn/functional.py:1": ("torch", "2.13.0+rocm10.0.0", "version"),
            "torch 2.13.0:torch/x.py": ("torch", "2.13.0", "version"),
            "triton 3.8.0:language/standard.py:10-20": ("triton", "3.8.0", "version"),
            "rocm-sdk 7.15 (container):include/hip/amd_detail/x.h:1": ("hip", "7.15", "version"),
            "vllm 0.32.1rc1.dev602+g5d35ce393:third_party/triton_kernels/matmul.py":
                ("vllm", "0.32.1rc1.dev602+g5d35ce393", "framework"),
            "aiter 285579b6:aiter/ops/quant.py": ("aiter", "285579b6", "commit"),
        }
        for label, want in cases.items():
            with self.subTest(label=label):
                self.assertEqual(self.p(label), want)

    def test_unversioned_labels_are_not_compared(self):
        for label in ("PORT_FACTS sglang_mimo_probe:x", "aiter (the image's install):aiter/x.py",
                      "sgl_kernel (lmsysorg/sglang-rocm:v0.5.23-rocm720-mi30x-20261115 build): rotary_embedding"):
            with self.subTest(label=label):
                self.assertIsNone(BT.parse_external(label))
        # the image tag's ':' sits inside the parentheses: the label keeps it
        self.assertEqual(BT.external_label("sgl_kernel (lmsysorg/sglang-rocm:v0.5.23 build): rotary"),
                         "sgl_kernel (lmsysorg/sglang-rocm:v0.5.23 build)")

    def test_a_date_like_number_is_a_version_not_a_commit(self):
        self.assertEqual(self.p("torch 20261115"), ("torch", "20261115", "version"))
        self.assertEqual(self.p("aiter 285579b62"), ("aiter", "285579b62", "commit"))

    def test_every_shipped_label_parses_or_is_on_the_not_compared_allowlist(self):
        """A new table citing an odd label fails here instead of silently escaping the version check."""
        allow = {"PORT_FACTS sglang_mimo_probe",
                 "sgl_kernel (lmsysorg/sglang-rocm:v0.5.23-rocm720-mi30x-20261115 build)",
                 "aiter (the image's install)"}
        for fw, be in BT._all_tables():
            t = BT.load(be, fw)
            if "ops" not in t:
                continue
            for op, o in t["ops"].items():
                exts = [e for f in o.get("facts") or [] for e in f.get("external") or []]
                exts += [s["external"] for s in o.get("native_sources") or [] if s.get("external")]
                for e in exts:
                    if BT.parse_external(e, fw) is None:
                        with self.subTest(table=f"{fw}/{be}", op=op):
                            self.assertIn(BT.external_label(e), allow)


class SameVersionTest(unittest.TestCase):
    def v(self, t, version="", commit="", kind="version"):
        return BT.same_version(t, {"version": version, "commit": commit}, kind)[0]

    def test_real_strings(self):
        self.assertEqual(self.v("3.8.0", "3.8.0+git669b31ac"), "aligned")            # triton: '+git..' is no '+g<hex>'
        self.assertEqual(self.v("2.13.0+rocm10.0.0", "2.13.0+rocm10.0.0"), "aligned")
        self.assertEqual(self.v("2.13.0", "2.13.0+rocm10.0.0"), "aligned")
        self.assertEqual(self.v("2.13.0+rocm10.0.0", "2.13.0+rocm7.2"), "mismatch")
        self.assertEqual(self.v("2.13.0+rocm10.0.0", "2.9.1+rocm7.2.0.lw.git7e1940d4"), "mismatch")
        self.assertEqual(self.v("0.1.26", "0.1.27"), "mismatch")
        self.assertEqual(self.v("0.1.26", "0.1.29.post1"), "mismatch")
        self.assertEqual(self.v("0.1.2", "0.1.26"), "mismatch")
        self.assertEqual(self.v("7.15", "7.15.26333"), "aligned")                    # rocm-sdk 7.15 vs HIP x.y.z
        self.assertEqual(self.v("7.15", "7.2.53211"), "mismatch")
        # dev / post / pre-release segments on the task side are other versions, not refinements
        self.assertEqual(self.v("0.1.26", "0.1.26.dev144+g285579b62.d20261126"), "mismatch")
        self.assertEqual(self.v("0.1.26", "0.1.26.post1"), "mismatch")
        self.assertEqual(self.v("7.15", "7.15.0rc1"), "mismatch")
        self.assertEqual(self.v("0.1.26.post1", "0.1.26.post1"), "aligned")
        self.assertEqual(self.v("0.1.26.dev144", "0.1.26.dev144+g285579b62.d20261126"), "aligned")
        self.assertEqual(self.v("0.32.1rc1.dev602+g5d35ce393", "0.32.1rc1.dev602+g5d35ce393.rocm100",
                                kind="framework"), "aligned")
        self.assertEqual(self.v("0.32.1rc1.dev602+g5d35ce393", "0.34.1rc1.dev173+g5aea30579.rocm100",
                                kind="framework"), "mismatch")

    def test_commits(self):
        # SGLang's aiter: the table cites a hash; the image's dist version carries it, and so does the checkout
        self.assertEqual(self.v("285579b6", "0.1.26.dev144+g285579b62.d20261126", kind="commit"), "aligned")
        self.assertEqual(self.v("285579b6", "0.1.26.dev144+g285579b62.d20261115", kind="commit"), "aligned")
        self.assertEqual(self.v("285579b6", "", "285579b6211b0da30f35b91a890c29c823597cd1", kind="commit"), "aligned")
        self.assertEqual(self.v("285579b6", "0.1.26.dev144+g1234567aa.d20261126", kind="commit"), "mismatch")
        self.assertEqual(self.v("285579b6", "0.1.26", kind="commit"), "unknown")
        self.assertEqual(self.v("285579b6", "", "", kind="commit"), "unknown")
        self.assertTrue(BT.same_commit("f09d5e30c", "F09D5E30C35862C19A17DD1706147D29D1F7C4F4"))
        self.assertFalse(BT.same_commit("f09d5e", "f09d5e30c35862c1"))                 # < 7 digits never match


class AlignmentTest(unittest.TestCase):
    def tables(self, fw):
        for f, be in BT._all_tables():
            if f == fw:
                t = BT.load(be, f)
                for op in t.get("ops") or {}:
                    yield f"{f}/{be}", t, op

    def test_old_vllm_task_is_aligned_with_every_vllm_table(self):
        for name, t, op in self.tables("vllm"):
            with self.subTest(table=name, op=op):
                a = BT.alignment(t, op, DSV4_FW, OLD_VLLM_PKGS)
                self.assertTrue(a["aligned"], a)

    def test_old_sglang_task_is_aligned_with_every_sglang_table(self):
        for name, t, op in self.tables("sglang"):
            with self.subTest(table=name, op=op):
                a = BT.alignment(t, op, SGL_FW, OLD_SGL_PKGS)
                self.assertTrue(a["aligned"], a)

    def test_meta_commit_is_never_compared(self):
        """``commit`` is the wheel's +g hash (5d35ce393 even when aligned): without src_commit -> unknown."""
        fw = {k: v for k, v in DSV4_FW.items() if k != "src_commit"}
        fw["commit"] = "f09d5e30c"
        t = BT.load("TRITON_ATTN_DIFFKV", "vllm")
        a = BT.alignment(t, "decode_attention", fw, OLD_VLLM_PKGS)
        self.assertFalse(a["aligned"])
        self.assertEqual(a["framework"]["verdict"], "unknown")
        self.assertIn("src_commit", a["framework"]["why"])

    def test_new_sglang_mismatches_every_table_but_aiter_is_aligned(self):
        pk = _pk(NEW_SGL_FW)
        for name, t, op in self.tables("sglang"):
            with self.subTest(table=name, op=op):
                a = BT.alignment(t, op, NEW_SGL_FW, pk)
                self.assertFalse(a["aligned"])
                self.assertEqual(a["framework"]["verdict"], "mismatch")
                self.assertEqual(a["framework"]["task_src_commit"], NEW_SGL_FW["src_commit"])
                for p in a["packages"]:
                    self.assertEqual((p["package"], p["verdict"]), ("aiter", "aligned"), p)
                    self.assertEqual(p["task_commit"], "285579b6211b0da30f35b91a890c29c823597cd1")

    def test_new_vllm_mismatches_framework_and_aiter(self):
        pk = _pk(NEW_VLLM_FW)
        pk["hip"] = {"version": "7.15.26333", "commit": "", "source": "image"}
        seen_aiter = 0
        for name, t, op in self.tables("vllm"):
            with self.subTest(table=name, op=op):
                a = BT.alignment(t, op, NEW_VLLM_FW, pk)
                self.assertFalse(a["aligned"])
                self.assertEqual(a["framework"]["verdict"], "mismatch")
                for p in a["packages"]:
                    want = {"aiter": "mismatch", "vllm": "mismatch", "triton": "aligned", "torch": "aligned",
                            "hip": "aligned"}[p["package"]]
                    self.assertEqual(p["verdict"], want, p)
                    seen_aiter += p["package"] == "aiter"
        self.assertGreater(seen_aiter, 10)

    def test_vllm_pseudo_package_is_compared_with_the_framework_version(self):
        t = BT.load("triton_unfused_mxfp4_moe", "vllm")
        op = next(op for op in t["ops"] if any(p["kind"] == "framework"
                                               for p in BT.op_versions(t, op)["packages"]))
        # same source commit, but the installed vllm is another build: the pseudo-package flags it
        fw = dict(DSV4_FW, version="0.34.1rc1.dev173+g5aea30579.rocm100")
        a = BT.alignment(t, op, fw, OLD_VLLM_PKGS)
        self.assertEqual(a["framework"]["verdict"], "aligned")
        pv = [p for p in a["packages"] if p["package"] == "vllm"]
        self.assertEqual([p["verdict"] for p in pv], ["mismatch"])
        self.assertEqual(pv[0]["task_source"], "meta.framework.version")
        self.assertTrue(BT.alignment(t, op, DSV4_FW, OLD_VLLM_PKGS)["aligned"])

    def test_unknown_package_is_not_aligned_and_says_why(self):
        t = BT.load("tp_all_reduce", "vllm")
        a = BT.alignment(t, "all_reduce", DSV4_FW, {"aiter": {"unknown": "no aiter version (digest)"}})
        self.assertFalse(a["aligned"])
        p = next(p for p in a["packages"] if p["package"] == "aiter")
        self.assertEqual((p["verdict"], p["why"]), ("unknown", "no aiter version (digest)"))

    def test_framework_only_tables_need_no_package(self):
        t = BT.load("ir_rms_norm", "vllm")
        op = next(iter(t["ops"]))
        self.assertEqual(BT.op_versions(t, op)["packages"], [])
        self.assertTrue(BT.alignment(t, op, DSV4_FW, {})["aligned"])

    def test_op_versions_groups_citations(self):
        t = BT.load("sgl_unquantized_linear", "sglang")
        ov = BT.op_versions(t, "linear")
        self.assertEqual(ov["framework"], {"repo": "sglang", "commit": "22e1cb6d98"})
        self.assertEqual([(p["package"], p["version"], p["kind"]) for p in ov["packages"]],
                         [("aiter", "285579b6", "commit")])
        self.assertIn("PORT_FACTS sglang_mimo_probe", ov["not_compared"])

    def test_pure(self):
        t = BT.load("TRITON_ATTN_DIFFKV", "vllm")
        before, fw, pk = copy.deepcopy(t), copy.deepcopy(DSV4_FW), copy.deepcopy(OLD_VLLM_PKGS)
        BT.alignment(t, "decode_attention", fw, pk)
        self.assertEqual((t, fw, pk), (before, DSV4_FW, OLD_VLLM_PKGS))


if __name__ == "__main__":
    unittest.main()
