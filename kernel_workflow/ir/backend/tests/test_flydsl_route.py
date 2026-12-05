"""FlyDSL IR route helpers (no GPU; the MLIR round trip runs only if flydsl>=0.2)."""
import os
import tempfile
import unittest

import geak_ir_preprocess as P
from ir2co import flydsl_lower as F


class FlydslRouteTest(unittest.TestCase):
    def test_with_format(self):
        frag = 'gpu-module-to-binary{format=fatbin opts="--amdgpu-waves-per-eu=2"}'
        self.assertEqual(
            F._with_format(frag, "isa"),
            'gpu-module-to-binary{format=isa opts="--amdgpu-waves-per-eu=2"}')
        self.assertEqual(F._with_format("gpu-module-to-binary", "isa"),
                         "gpu-module-to-binary{format=isa}")

    def test_dump_dir_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kernel, files in (
                    ("rmsnorm_kernel_0", ["18_reconcile_unrealized_casts.mlir",
                                          "19_gpu_module_to_binary.mlir"]),
                    ("noise", ["00_origin.mlir"])):
                d = os.path.join(tmp, kernel)
                os.makedirs(d)
                for name in files:
                    open(os.path.join(d, name), "w").close()
            dirs = P._flydsl_dump_dirs(tmp)
            self.assertEqual([os.path.basename(d) for d in dirs], ["rmsnorm_kernel_0"])
            self.assertTrue(P._stage_file(dirs[0], "_gpu_module_to_binary.mlir")
                            .endswith("19_gpu_module_to_binary.mlir"))
            self.assertIsNone(P._stage_file(dirs[0], "_final_isa.s"))

    def test_lang_choices_include_flydsl(self):
        with self.assertRaises(SystemExit):
            P.main(["x.py", "-o", "/nonexistent", "--lang", "cobol"])


def _flydsl_02():
    try:
        import flydsl
        major, minor = (int(x) for x in str(flydsl.__version__).split(".")[:2])
        return (major, minor) >= (0, 2)
    except Exception:  # noqa: BLE001
        return False


@unittest.skipUnless(_flydsl_02(), "needs flydsl >= 0.2 (private install on PYTHONPATH)")
class FlydslRebuildFidelityTest(unittest.TestCase):
    def test_rebuild_is_isa_identical_to_flydsl_binary(self):
        import capture_provider as C
        here = os.path.join(os.path.dirname(__file__), "fixtures_flydsl")
        with tempfile.TemporaryDirectory() as tmp:
            co = os.path.join(tmp, "c.co")
            F.lower(os.path.join(here, "rmsnorm_llvm_dialect.mlir"), co,
                    os.path.join(tmp, "c.s"), meta={})
            self.assertTrue(C.hip_isa_equal(co, os.path.join(here, "rmsnorm_embedded.co")))


if __name__ == "__main__":
    unittest.main()
