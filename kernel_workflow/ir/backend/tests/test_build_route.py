"""No-GPU tests for build_candidate route selection + meta contract (no recompile run).

We don't invoke llc/Triton here (GPU/toolchain-gated); we assert the language dispatch
and error paths that don't need the toolchain: a missing kernel.ir and an unknown lang
must raise a clean RuntimeError, and the harness must select the right lowerer by lang.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geak_ir_harness as H


def _work(lang, with_ir=True):
    d = tempfile.mkdtemp(prefix="ir_route_")
    meta = {"lang": lang, "ir_tier": "llvm" if lang == "hip" else "ttgir",
            "kernel": "k", "arch": "gfx942"}
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f)
    if with_ir:
        with open(os.path.join(d, "kernel.ir"), "w") as f:
            f.write("; ir\n")
    return d, meta


class TestBuildRoute(unittest.TestCase):
    def test_missing_ir_raises(self):
        d, meta = _work("hip", with_ir=False)
        with self.assertRaises(RuntimeError):
            H.build_candidate(d, "gfx942", meta)

    def test_unknown_lang_raises(self):
        d, meta = _work("hip")
        meta["lang"] = "wasm"
        with self.assertRaises(RuntimeError):
            H.build_candidate(d, "gfx942", meta)

    def test_hip_dispatches_to_hip_lower(self):
        d, meta = _work("hip")
        with mock.patch("ir2co.hip_lower.lower",
                        return_value=(os.path.join(d, "candidate.co"),
                                      os.path.join(d, "candidate.s"))) as ml:
            cand, route = H.build_candidate(d, "gfx942", meta)
        self.assertEqual(route, "hip")
        ml.assert_called_once()

    def test_triton_dispatches_to_triton_lower(self):
        d, meta = _work("triton")
        with mock.patch("ir2co.triton_lower.lower",
                        return_value=(os.path.join(d, "candidate.co"),
                                      os.path.join(d, "candidate.s"), None)) as ml:
            cand, route = H.build_candidate(d, "gfx942", meta)
        self.assertEqual(route, "triton")
        ml.assert_called_once()

    def test_triton_lds_beyond_the_captured_dispatch_fails(self):
        d, meta = _work("triton")
        cap = os.path.join(d, "capture")
        os.mkdir(cap)
        with open(os.path.join(cap, "dispatch.json"), "w") as f:
            json.dump({"group_segment_size": 49152}, f)
        meta["capture"] = cap
        for shared, ok in ((49152, True), (65536, False)):
            ck = mock.Mock(metadata=mock.Mock(shared=shared))
            with mock.patch("ir2co.triton_lower.lower", return_value=("c", "s", ck)):
                if ok:
                    H.build_candidate(d, "gfx942", meta)
                else:
                    with self.assertRaisesRegex(RuntimeError, "LDS"):
                        H.build_candidate(d, "gfx942", meta)


def _elf(text: bytes) -> bytes:
    """Minimal ELF64 LE with one .text section (same layout as the upstream guard test)."""
    import struct
    names = b"\0.text\0.shstrtab\0"
    body_off = 64
    shoff = body_off + len(text) + len(names)
    hdr = struct.pack("<IIQQQQIIQQ", *([0] * 10))
    hdr += struct.pack("<IIQQQQIIQQ", 1, 1, 0, 0, body_off, len(text), 0, 0, 1, 0)
    hdr += struct.pack("<IIQQQQIIQQ", 7, 3, 0, 0, body_off + len(text), len(names), 0, 0, 1, 0)
    ident = b"\x7fELF\x02\x01\x01" + b"\0" * 9
    return ident + struct.pack("<HHIQQQIHHHHHH", 3, 224, 1, 0, 0, shoff, 0, 64,
                               0, 0, 64, 3, 2) + text + names + hdr


class TestRebuildFidelity(unittest.TestCase):
    """d90ead2: an UNEDITED kernel.ir must rebuild ISA-identically to ref.co."""

    def _ws(self, edited, same_isa):
        d = tempfile.mkdtemp(prefix="ir_fid_")
        for name, text in (("ref.ir", "a\n"), ("kernel.ir", "b\n" if edited else "a\n")):
            with open(os.path.join(d, name), "w") as f:
                f.write(text)
        with open(os.path.join(d, "ref.co"), "wb") as f:
            f.write(_elf(b"\x01\x02"))
        with open(os.path.join(d, "candidate.co"), "wb") as f:
            f.write(_elf(b"\x01\x02" if same_isa else b"\x01\x03"))
        return d

    def test_unedited_unfaithful_rebuild_is_reported(self):
        d = self._ws(edited=False, same_isa=False)
        err = H._rebuild_fidelity_error(d, os.path.join(d, "candidate.co"), os.path.join(d, "ref.co"))
        self.assertIn("not ISA-faithful", err)

    def test_unedited_hip_rebuild_needing_uselist_fallback_is_unfaithful(self):
        d = self._ws(edited=False, same_isa=True)
        cand = os.path.join(d, "candidate.co")
        for mode, bad in (("kept", False), ("none", False), ("all_stripped", True)):
            with open(cand + ".asm.json", "w") as f:
                json.dump({"uselistorder": mode}, f)
            err = H._rebuild_fidelity_error(d, cand, os.path.join(d, "ref.co"))
            self.assertEqual(bool(err), bad, mode)

    def test_unedited_faithful_and_edited_pass(self):
        for edited, same in ((False, True), (True, False)):
            d = self._ws(edited=edited, same_isa=same)
            self.assertEqual(H._rebuild_fidelity_error(
                d, os.path.join(d, "candidate.co"), os.path.join(d, "ref.co")), "")


class TestFlydslLds(unittest.TestCase):
    """GEAK (design §3.2): FlyDSL dynamic LDS declared by the module's launcher."""
    IR = """  llvm.func @launch(%arg0: !llvm.ptr) {
    %3 = llvm.mlir.constant(32768 : i32) : i32 loc(#l)
    gpu.launch_func <%arg0 : !llvm.ptr> @kernels::@kernel_gemm_0 blocks in (%3, %3, %3) threads in (%3, %3, %3) : i64 dynamic_shared_memory_size %3 args()
  }
"""

    def test_dynamic_size_resolved_and_absent(self):
        self.assertEqual(H._flydsl_dynamic_lds(self.IR, "kernel_gemm_0"), 32768)
        no_dyn = self.IR.replace(" dynamic_shared_memory_size %3", "")
        self.assertEqual(H._flydsl_dynamic_lds(no_dyn, "kernel_gemm_0"), 0)

    def test_unresolvable_or_missing_launch_fails_closed(self):
        with self.assertRaises(RuntimeError):
            H._flydsl_dynamic_lds(self.IR.replace("%3 = llvm.mlir.constant", "%3 = llvm.add"),
                                  "kernel_gemm_0")
        with self.assertRaises(RuntimeError):
            H._flydsl_dynamic_lds(self.IR, "other_kernel_0")


if __name__ == "__main__":
    unittest.main()
