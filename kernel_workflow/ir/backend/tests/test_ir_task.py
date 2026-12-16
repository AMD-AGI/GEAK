"""GEAK multi-language IR task resolution + HIP kernel-scoped static feedback (no GPU)."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import ir_static_feedback as F
import ir_task as T

GLUON_SRC = ("import triton\nfrom triton.experimental import gluon\n"
             "@gluon.jit\ndef k(x):\n    pass\n")
TRITON_SRC = "import triton\n@triton.jit\ndef k(x):\n    pass\n"
FLYDSL_SRC = "import flydsl.compiler as flyc\n"


def _task(files: dict) -> Path:
    root = Path(tempfile.mkdtemp(prefix="ir_task_"))
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


class LanguageDetectionTest(unittest.TestCase):
    def test_priority_explicit_then_spec_then_task_type_then_source(self):
        cfg = "source_file_path:\n- src/k.cu\ntask_type: hip2hip\n"
        task = _task({"config.yaml": cfg, "src/k.cu": "__global__ void k(){}\n",
                      "ir_capture.json": json.dumps({"ir_lang": "flydsl"})})
        self.assertEqual(T.resolve(str(task), "gluon")["lang"], "gluon")
        self.assertEqual(T.resolve(str(task))["lang"], "flydsl")
        (task / "ir_capture.json").unlink()
        r = T.resolve(str(task))
        self.assertEqual((r["lang"], r["task_source"]), ("hip", "src/k.cu"))

    def test_triton2triton_task_type_defers_to_gluon_source(self):
        cfg = "source_file_path:\n- source/k.py\ntask_type: triton2triton\n"
        self.assertEqual(T.resolve(str(_task({"config.yaml": cfg, "source/k.py": GLUON_SRC})))["lang"],
                         "gluon")
        self.assertEqual(T.resolve(str(_task({"config.yaml": cfg, "source/k.py": TRITON_SRC})))["lang"],
                         "triton")

    def test_source_features_and_phase1_layout(self):
        self.assertEqual(T.resolve(str(_task({"kernel.py": FLYDSL_SRC})))["lang"], "flydsl")
        r = T.resolve(str(_task({"kernel.py": TRITON_SRC})))
        self.assertEqual((r["lang"], r["kerncap_language"], r["capture_command"]),
                         ("triton", "triton", []))
        self.assertEqual(T.resolve(str(_task({"k.hip": "x"})) + "/k.hip")["lang"], "hip")

    def test_missing_source_and_bad_lang_fail(self):
        with self.assertRaises(T.TaskError):
            T.resolve(str(_task({"config.yaml": "source_file_path:\n- nope.py\n"})))
        with self.assertRaises(T.TaskError):
            T.resolve(str(_task({"kernel.py": TRITON_SRC})), "cobol")


class CaptureSpecTest(unittest.TestCase):
    def test_placeholders_env_and_kerncap_language(self):
        spec = {"ir_lang": "flydsl", "kernel_name": "rmsnorm_kernel", "case": "m32n4096",
                "dispatch_index": 0, "timeout_s": 900,
                "application_command": ["python3", "d.py", "{case}", "{kernel_path}",
                                        "{task_dir}", "{task_source}"],
                "env": {"PYTHONPATH": "/p/flydsl022:", "X": "y"}}
        task = _task({"kernel.py": FLYDSL_SRC, "ir_capture.json": json.dumps(spec)})
        old = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = "/old"
        try:
            r = T.resolve(str(task))
        finally:
            if old is None:
                os.environ.pop("PYTHONPATH")
            else:
                os.environ["PYTHONPATH"] = old
        self.assertEqual(r["capture_command"], ["python3", "d.py", "m32n4096",
                                                str(task / "kernel.py"), str(task), "kernel.py"])
        self.assertEqual(r["env"], {"PYTHONPATH": "/p/flydsl022:/old", "X": "y"})
        self.assertEqual((r["kerncap_language"], r["dispatch"], r["timeout"], r["kernel"]),
                         ("", 0, 900, "rmsnorm_kernel"))

    def test_invalid_specs_fail_closed(self):
        for spec in ({"application_command": "python3 x"},
                     {"application_command": ["x", "{nope}"], "kernel_name": "k"},
                     {"application_command": ["x"]},  # no kernel_name
                     {"env": {"A": 1}}, {"ir_lang": "cuda"}):
            task = _task({"kernel.py": TRITON_SRC, "ir_capture.json": json.dumps(spec)})
            with self.assertRaises(T.TaskError, msg=spec):
                T.resolve(str(task))


LL = """define amdgpu_kernel void @_Z2k1Pf(ptr %p) {
entry:
  store float 1.0, ptr %p
  ret void
}

define amdgpu_kernel void @_Z2k2Pf(ptr %p) {
entry:
  store float 2.0, ptr %p
  ret void
}
"""

ASM = """\t.globl\t_Z2k1Pf
\t.type\t_Z2k1Pf,@function
_Z2k1Pf:                                ; @_Z2k1Pf
\tglobal_store_dword v0, v1, s[0:1]
\ts_endpgm
.Lfunc_end0:
\t.size\t_Z2k1Pf, .Lfunc_end0-_Z2k1Pf
; NumVgprs: 2
\t.globl\t_Z2k2Pf
\t.type\t_Z2k2Pf,@function
_Z2k2Pf:                                ; @_Z2k2Pf
\tglobal_store_dword v0, v1, s[0:1]
\ts_endpgm
.Lfunc_end1:
; NumVgprs: 9
\t.amdgpu_metadata
"""


class HipScopedFeedbackTest(unittest.TestCase):
    def _work(self, kernel_ir, cand_s):
        d = Path(tempfile.mkdtemp(prefix="ir_fb_"))
        (d / "meta.json").write_text(json.dumps({"lang": "hip", "kernel": "_Z2k1Pf"}))
        (d / "ref.ir").write_text(LL)
        (d / "kernel.ir").write_text(kernel_ir)
        (d / "ref.s").write_text(ASM)
        (d / "candidate.s").write_text(cand_s)
        return d

    def test_edit_of_another_kernel_is_a_lowering_noop(self):
        ir = LL.replace("store float 2.0", "store float 3.0")
        asm = ASM.replace("; NumVgprs: 9", "; NumVgprs: 12")  # only k2 changed
        fb = F.analyze(self._work(ir, asm))
        self.assertEqual(fb["scope"]["kind"], "kernel")
        self.assertTrue(fb["scope"]["whole_ir_changed"])
        self.assertEqual(fb["gate"]["decision"], "reject")
        self.assertEqual(fb["resources"]["before"]["vgpr"], 2)  # k1's, not the TU's first/last

    def test_edit_changing_the_captured_kernel_isa_is_allowed(self):
        ir = LL.replace("store float 1.0", "store float 4.0")
        asm = ASM.replace("; NumVgprs: 2", "; NumVgprs: 3")
        fb = F.analyze(self._work(ir, asm))
        self.assertEqual(fb["gate"]["decision"], "allow")
        self.assertIs(fb["ir"]["changed"], True)
        self.assertEqual(fb["resources"]["delta"]["vgpr"], 1)

    def test_non_hip_and_missing_symbol_use_whole_file(self):
        d = self._work(LL, ASM)
        (d / "meta.json").write_text(json.dumps({"lang": "flydsl", "kernel": "_Z2k1Pf"}))
        self.assertEqual(F.analyze(d)["scope"]["kind"], "whole_file")
        (d / "meta.json").write_text(json.dumps({"lang": "hip", "kernel": "_Z2k9Pf"}))
        self.assertEqual(F.analyze(d)["scope"]["kind"], "whole_file")


if __name__ == "__main__":
    unittest.main()
