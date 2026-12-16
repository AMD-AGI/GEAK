"""No-GPU tests: the IR baseline is the kernel warmup() compiled, however it is wrapped.

Source rounds turn the kernel into autotuners behind launcher objects, so warmup()
can return an Autotuner, a list from ``Autotuner.warmup``, or nothing. The kernel
is taken from what ``JITFunction.warmup`` compiled instead of trusting the return.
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

_METADATA = dict(num_warps=4, num_stages=2, warp_size=64, arch="gfx942")


class FakeCompiled:
    def __init__(self, name, isa=b"isa"):
        self.name = name
        self.asm = {"ttgir": f"// {name}\n", "hsaco": b"\x7fELF" + isa,
                    "amdgcn": f"// {name} asm\n"}
        self.metadata = types.SimpleNamespace(**_METADATA)


class FakeJIT:
    def __init__(self, name, isa=b"isa"):
        self.name, self.isa = name, isa

    def warmup(self, *args, **kwargs):
        return FakeCompiled(self.name, self.isa)


class FakeAutotuner:
    def __init__(self, fn):
        self.fn = fn

    def warmup(self, *args, **kwargs):
        return [self.fn.warmup(*args, **kwargs)]


def _module(warmup):
    return types.SimpleNamespace(warmup=warmup)


class TestWarmupCompiledKernel(unittest.TestCase):
    def test_returned_compiled_kernel_wins(self):
        ck = FakeCompiled("direct")
        self.assertIs(P._warmup_compiled_kernel(_module(lambda: ck), FakeJIT), ck)

    def test_single_element_autotuner_list_is_unwrapped(self):
        tuned = FakeAutotuner(FakeJIT("dense"))
        no_recorder = type("NoWarmupJIT", (), {})
        got = P._warmup_compiled_kernel(_module(lambda: tuned.warmup()), no_recorder)
        self.assertEqual(got.name, "dense")

    def test_autotuner_return_falls_back_to_the_recorded_compile(self):
        tuned = FakeAutotuner(FakeJIT("_fused_moe_dense_kernel"))

        def warmup():
            tuned.warmup(grid=(1,))
            tuned.warmup(grid=(1,))
            return tuned

        got = P._warmup_compiled_kernel(_module(warmup), FakeJIT)
        self.assertEqual(got.name, "_fused_moe_dense_kernel")
        self.assertEqual(FakeJIT.warmup.__name__, "warmup")

    def test_two_distinct_compiles_are_ambiguous(self):
        def warmup():
            FakeJIT("predequant").warmup()
            FakeJIT("dense").warmup()

        with self.assertRaisesRegex(RuntimeError, r"compiled 2 kernel\(s\) \['dense', 'predequant'\]"):
            P._warmup_compiled_kernel(_module(warmup), FakeJIT)

    def test_same_name_different_binaries_are_ambiguous(self):
        def warmup():
            FakeJIT("dense", b"a").warmup()
            FakeJIT("dense", b"b").warmup()

        with self.assertRaisesRegex(RuntimeError, "compiled 2 kernel"):
            P._warmup_compiled_kernel(_module(warmup), FakeJIT)

    def test_recorder_is_removed_when_warmup_raises(self):
        original = FakeJIT.warmup

        def warmup():
            FakeJIT("dense").warmup()
            raise ValueError("bad case")

        with self.assertRaisesRegex(ValueError, "bad case"):
            P._warmup_compiled_kernel(_module(warmup), FakeJIT)
        self.assertIs(FakeJIT.warmup, original)


class TestPrepareTritonWithWrappedKernel(unittest.TestCase):
    def test_launcher_style_source_prepares_the_compiled_kernel(self):
        work = tempfile.mkdtemp(prefix="ir_wrapped_work_")
        src_dir = tempfile.mkdtemp(prefix="ir_wrapped_src_")
        src = os.path.join(src_dir, "kernel.py")
        with open(src, "w") as handle:
            handle.write(
                "from triton.runtime.jit import JITFunction\n"
                "class Autotuner:\n"
                "    def __init__(self, fn):\n"
                "        self.fn = fn\n"
                "    def warmup(self, *a, **k):\n"
                "        return [self.fn.warmup(*a, **k)]\n"
                "dense = Autotuner(JITFunction())\n"
                "def warmup():\n"
                "    dense.warmup(grid=(1,))\n"
                "    return dense\n")
        jit_mod = types.ModuleType("triton.runtime.jit")

        class JITFunction:
            def warmup(self, *args, **kwargs):
                return FakeCompiled("_fused_moe_dense_kernel")

        jit_mod.JITFunction = JITFunction
        triton = types.ModuleType("triton")
        runtime = types.ModuleType("triton.runtime")
        triton.runtime, runtime.jit = runtime, jit_mod
        with mock.patch.dict(sys.modules, {
                "triton": triton, "triton.runtime": runtime,
                "triton.runtime.jit": jit_mod}):
            meta = P.prepare_triton(src, work)
        self.assertEqual(meta["kernel"], "_fused_moe_dense_kernel")
        with open(os.path.join(work, "kernel.ir")) as handle:
            self.assertEqual(handle.read(), "// _fused_moe_dense_kernel\n")
        with open(os.path.join(work, "meta.json")) as handle:
            self.assertEqual(json.load(handle)["kernel"], "_fused_moe_dense_kernel")


if __name__ == "__main__":
    unittest.main()
