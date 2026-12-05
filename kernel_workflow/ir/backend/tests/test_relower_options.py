"""No-GPU tests: the TTGIR baseline must re-lower with the options that built it.

``prepare_triton`` snapshots ``kernel.ir`` from a live compile, and every later build
re-lowers that text through ``triton.compile``. Options that keep acting after the
TTGIR tier -- ``waves_per_eu`` above all, which becomes an LLVM function attribute
steering register allocation -- are not carried in the IR text, so unless meta.json
records them the recompiled baseline is a different object than the measured one.
"""
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geak_ir_preprocess as P  # noqa: E402
from ir2co import triton_lower  # noqa: E402

_METADATA = dict(
    num_warps=4, num_stages=2, waves_per_eu=2, matrix_instr_nonkdim=16, kpack=2,
    warp_size=64, arch="gfx942",
)


class TestRelowerOptions(unittest.TestCase):
    def test_collects_the_codegen_knobs(self):
        md = types.SimpleNamespace(**_METADATA)
        self.assertEqual(P._relower_options(md), {
            "num_warps": 4, "num_stages": 2, "waves_per_eu": 2,
            "matrix_instr_nonkdim": 16, "kpack": 2,
        })

    def test_skips_absent_and_non_integer_values(self):
        md = types.SimpleNamespace(num_warps=4, waves_per_eu=None, kpack=True)
        self.assertEqual(P._relower_options(md), {"num_warps": 4})


class FakeCompiledKernel:
    name = "fake_kernel"
    asm = {"ttgir": "// ttgir\n", "hsaco": b"\x7fELF", "amdgcn": "// amdgcn\n"}
    metadata = types.SimpleNamespace(**_METADATA)


class TestPrepareTritonRecordsOptions(unittest.TestCase):
    def test_meta_carries_the_options_that_built_the_baseline(self):
        work = tempfile.mkdtemp(prefix="ir_opts_work_")
        src_dir = tempfile.mkdtemp(prefix="ir_opts_src_")
        src = os.path.join(src_dir, "kernel.py")
        with open(src, "w") as handle:
            handle.write(
                "import types\n"
                "class _CK:\n"
                "    name = 'fake_kernel'\n"
                "    asm = {'ttgir': '// ttgir\\n', 'hsaco': b'\\x7fELF',\n"
                "           'amdgcn': '// amdgcn\\n'}\n"
                f"    metadata = types.SimpleNamespace(**{_METADATA!r})\n"
                "def warmup():\n"
                "    return _CK()\n"
            )
        P.prepare_triton(src, work)
        with open(os.path.join(work, "meta.json")) as handle:
            meta = json.load(handle)
        self.assertEqual(meta["triton_options"]["waves_per_eu"], 2)
        self.assertEqual(meta["triton_options"]["matrix_instr_nonkdim"], 16)
        self.assertEqual(meta["triton_options"]["kpack"], 2)


class TestLowerForwardsOptions(unittest.TestCase):
    def test_options_reach_the_compiler(self):
        work = tempfile.mkdtemp(prefix="ir_opts_lower_")
        ir = os.path.join(work, "kernel.ir")
        with open(ir, "w") as handle:
            handle.write("// ttgir\n")
        options = {"waves_per_eu": 2, "num_warps": 4}
        with mock.patch("ir2co.triton_lower.compile_ttgir",
                        return_value=FakeCompiledKernel()) as compiled:
            triton_lower.lower(
                ir, os.path.join(work, "candidate.co"),
                os.path.join(work, "candidate.s"), arch="gfx942",
                meta={"warp_size": 64, "triton_options": options})
        self.assertEqual(compiled.call_args.kwargs["options"], options)


if __name__ == "__main__":
    unittest.main()
