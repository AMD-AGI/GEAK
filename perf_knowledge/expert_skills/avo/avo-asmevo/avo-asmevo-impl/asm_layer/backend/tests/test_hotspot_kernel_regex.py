"""Ported from PerfSkills-avo@35193b4 asm-workflow/backend/tests/test_hotspot_kernel_regex.py:
KernelSpanTest (29794ce) and BaselineCaptureGuardTest (0d91d62). KernelRegexTest is not
ported (it tests hotspot.py / rocprofv3 name filtering, which GEAK does not ship)."""
import unittest


class KernelSpanTest(unittest.TestCase):
    def test_compiler_annotated_label_and_function_end(self):
        import hotwindow
        lines = [
            "\t.text",
            "k1: ; @k1",
            "\ts_nop 0",
            ".Lfunc_end0:",
            "\t.size\tk1, .Lfunc_end0-k1",
            "k2: ; @k2",
            "\ts_endpgm",
        ]
        self.assertEqual(hotwindow._kernel_span(lines, "k1"), (2, 3))
        self.assertEqual(hotwindow._kernel_span(lines, "k2"), (6, 7))
        with self.assertRaises(ValueError):
            hotwindow._kernel_span(lines, "k3")


class BaselineCaptureGuardTest(unittest.TestCase):
    def _elf(self, text):
        import struct
        names = b"\0.text\0.shstrtab\0"
        body_off = 64
        shoff = body_off + len(text) + len(names)
        hdr = struct.pack("<IIQQQQIIQQ", *([0] * 10))
        hdr += struct.pack("<IIQQQQIIQQ", 1, 1, 0, 0, body_off, len(text), 0, 0, 1, 0)
        hdr += struct.pack("<IIQQQQIIQQ", 7, 3, 0, 0, body_off + len(text), len(names),
                           0, 0, 1, 0)
        ident = b"\x7fELF\x02\x01\x01" + b"\0" * 9
        return ident + struct.pack("<HHIQQQIHHHHHH", 3, 224, 1, 0, 0, shoff, 0, 64,
                                   0, 0, 64, 3, 2) + text + names + hdr

    def test_mismatch_detected_and_match_passes(self):
        import os
        import tempfile
        import geak_asm_harness as H
        with tempfile.TemporaryDirectory() as tmp:
            cap = os.path.join(tmp, "cap")
            os.makedirs(cap)
            ref = os.path.join(tmp, "ref.co")
            open(os.path.join(cap, "kernel.hsaco"), "wb").write(self._elf(b"\x01\x02"))
            open(ref, "wb").write(self._elf(b"\x01\x02"))
            self.assertEqual(H._baseline_capture_mismatch(ref, cap), "")
            open(ref, "wb").write(self._elf(b"\x01\x03"))
            self.assertIn("not the captured executable",
                          H._baseline_capture_mismatch(ref, cap))


if __name__ == "__main__":
    unittest.main()
