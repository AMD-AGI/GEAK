"""CPU tests of stage scratch: the declaration (mk_runtime.scratch) and the runtime vendoring."""

import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.join(os.path.dirname(_HERE), "scripts")), "runtime"))

import stage_templates as ST  # noqa: E402
from mk_runtime import scratch as S  # noqa: E402


class DeclTest(unittest.TestCase):
    def test_a_declaration_is_named_typed_and_positive(self):
        self.assertEqual(S.check_decl([{"name": "split", "dtype": "u32", "elems": 3}]), [])
        self.assertEqual(S.nbytes({"name": "split", "dtype": "u32", "elems": 3}), 12)
        bad = S.check_decl([{"name": "1x", "dtype": "u32", "elems": 3}, {"name": "a", "dtype": "f64", "elems": 1},
                            {"name": "b", "dtype": "u8", "elems": 0}, {"name": "b", "dtype": "u8", "elems": True}])
        self.assertEqual(len(bad), 5, bad)
        self.assertTrue(S.check_decl({"name": "a"}))


class VendorRuntimeTest(unittest.TestCase):
    def test_an_older_vendored_runtime_gets_the_scratch_module(self):
        tmp = tempfile.mkdtemp(prefix="vend_rt_")
        try:
            ks = os.path.join(tmp, "kernel_src")
            self.assertEqual(ST.vendor_runtime(ks), [os.path.join(ks, "mk_runtime")])
            self.assertTrue(os.path.isfile(os.path.join(ks, "mk_runtime", "scratch.py")))
            os.remove(os.path.join(ks, "mk_runtime", "scratch.py"))
            with open(os.path.join(ks, "mk_runtime", "device.py"), "a") as fh:
                fh.write("# vendored, left alone\n")
            self.assertEqual(ST.vendor_runtime(ks), [os.path.join(ks, "mk_runtime", "scratch.py")])
            self.assertTrue(open(os.path.join(ks, "mk_runtime", "device.py")).read().endswith("left alone\n"))
            self.assertEqual(ST.vendor_runtime(ks), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
