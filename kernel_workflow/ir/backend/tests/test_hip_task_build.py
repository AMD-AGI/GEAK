"""HIP task build recipe + capture alignment helpers (no ROCm/GPU needed)."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import hip_task_build as H
import capture_provider as C


NINJA = """ninja_required_version = 1.3
cxx = c++
nvcc = /opt/rocm/bin/hipcc

cuda_cflags = -DWITH_HIP -I{root}/src --offload-arch=gfx942 -DX="a b"
cuda_post_cflags =
rule cuda_compile
  command = $nvcc  $cuda_cflags -c $in -o $out $cuda_post_cflags

build bindings.o: compile {root}/src/bindings.cpp
build k.cuda.o: cuda_compile {root}/src/rocm/k.hip
"""


def _elf(sections: dict[str, bytes]) -> bytes:
    """Minimal ELF64 LE with the given PROGBITS sections + shstrtab."""
    names = b"\0"
    offsets = {}
    for name in list(sections) + [".shstrtab"]:
        offsets[name] = len(names)
        names += name.encode() + b"\0"
    body = b""
    placed = {}
    cursor = 64
    for name, data in sections.items():
        placed[name] = (cursor, len(data))
        body += data
        cursor += len(data)
    placed[".shstrtab"] = (cursor, len(names))
    body += names
    cursor += len(names)
    shoff = cursor
    headers = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    for name in list(sections) + [".shstrtab"]:
        off, size = placed[name]
        kind = 3 if name == ".shstrtab" else 1
        headers += struct.pack("<IIQQQQIIQQ", offsets[name], kind, 0, 0, off,
                               size, 0, 0, 1, 0)
    shnum = len(sections) + 2
    ident = b"\x7fELF\x02\x01\x01" + b"\0" * 9
    header = ident + struct.pack(
        "<HHIQQQIHHHHHH", 3, 224, 1, 0, 0, shoff, 0, 64, 0, 0, 64, shnum,
        shnum - 1)
    return header + body + headers


class NinjaRecipeTest(unittest.TestCase):
    def test_device_compile_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "build").mkdir()
            (root / "src/rocm").mkdir(parents=True)
            (root / "src/rocm/k.cu").write_text("//cu\n")
            (root / "src/rocm/k.hip").write_text("//hip\n")
            (root / "build/build.ninja").write_text(NINJA.format(root=root))
            argv, source = H.device_compile_command(root, "src/rocm/k.cu")
            self.assertEqual(argv[0], "/opt/rocm/bin/hipcc")
            self.assertIn("-DX=a b", argv)
            self.assertEqual(source.resolve(), (root / "src/rocm/k.hip").resolve())
            with self.assertRaises(RuntimeError):
                H.device_compile_command(root, "src/rocm/other.cu")

    def test_compile_commands_from_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.yaml").write_text(
                "source_file_path:\n- src/k.cu\ncompile_command:\n"
                "- python3 scripts/task_runner.py compile\ncorrectness_command:\n"
                "- python3 x\n")
            self.assertEqual(H._compile_commands(root),
                             ["python3 scripts/task_runner.py compile"])

    def test_strip_asm_uselistorder(self):
        text = ('uselistorder ptr asm "v_dot2c $0", "=v,0", { 1, 0 }\n'
                "  uselistorder ptr %x, { 1, 0 }\n")
        out = H.strip_asm_uselistorder(text)
        self.assertNotIn("ptr asm", out)
        self.assertIn("uselistorder ptr %x", out)

    def test_materialize_task_is_digest_keyed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / "task"
            (task / "src/rocm").mkdir(parents=True)
            (task / "build").mkdir()
            (task / "build/junk").write_text("x")
            (task / "src/rocm/k.cu").write_text("orig\n")
            (task / "src/rocm/k.hip").write_text("stale hipify\n")
            cand = root / "cand.cu"
            cand.write_text("edited\n")
            cache = root / "cache"
            copy = H.materialize_task(task, cand, "src/rocm/k.cu", cache)
            self.assertEqual((copy / "src/rocm/k.cu").read_text(), "edited\n")
            self.assertFalse((copy / "build").exists())
            self.assertFalse((copy / "src/rocm/k.hip").exists())
            self.assertEqual((task / "src/rocm/k.cu").read_text(), "orig\n")
            again = H.materialize_task(task, cand, "src/rocm/k.cu", cache)
            self.assertEqual(copy, again)
            other = root / "other.cu"
            other.write_text("other\n")
            self.assertNotEqual(
                H.materialize_task(task, other, "src/rocm/k.cu", cache), copy)


class HipIsaAlignmentTest(unittest.TestCase):
    def test_elf_sections_and_isa_equal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a.co"
            b = root / "b.co"
            c = root / "c.co"
            a.write_bytes(_elf({".text": b"\x01\x02", ".rodata": b"kd",
                                ".note": b"n", ".dynstr": b"cuid_1"}))
            b.write_bytes(_elf({".text": b"\x01\x02", ".rodata": b"kd",
                                ".note": b"n", ".dynstr": b"cuid_2"}))
            c.write_bytes(_elf({".text": b"\x01\x03", ".rodata": b"kd",
                                ".note": b"n", ".dynstr": b"cuid_1"}))
            self.assertEqual(C.elf_sections(a.read_bytes())[".text"], b"\x01\x02")
            self.assertTrue(C.hip_isa_equal(a, b))
            self.assertFalse(C.hip_isa_equal(a, c))

    def test_align_rebases_unedited_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "ws"
            cap = root / "cap"
            work.mkdir()
            cap.mkdir()
            (work / "ref.co").write_bytes(_elf({
                ".text": b"\x01", ".rodata": b"k", ".note": b"n",
                ".dynstr": b"cuid_a"}))
            (work / "ref.s").write_text("s_endpgm\n")
            (work / "kernel.ir").write_text("ir\n")
            (work / "ref.ir").write_text("ir\n")
            (work / "meta.json").write_text(json.dumps(
                {"lang": "hip", "kernel": "wvSplitK_hf_"}))
            captured = _elf({".text": b"\x01", ".rodata": b"k", ".note": b"n",
                             ".dynstr": b"cuid_b"})
            (cap / "kernel.hsaco").write_bytes(captured)
            (cap / "dispatch.json").write_text(json.dumps(
                {"mangled_name": "_Z16wvSplitK_hf_sml_Ii"}))
            for name in ("kernarg.bin", "memory_regions.json"):
                (cap / name).write_text("[]" if name.endswith("json") else "")
            orig = C.validate_capture
            C.validate_capture = lambda path: Path(path)
            try:
                result = C.align_hip_code_object(work, cap)
            finally:
                C.validate_capture = orig
            self.assertEqual(result["status"], "realigned")
            self.assertEqual((work / "ref.co").read_bytes(), captured)
            meta = json.loads((work / "meta.json").read_text())
            self.assertEqual(meta["kernel"], "_Z16wvSplitK_hf_sml_Ii")
            self.assertEqual(meta["configured_kernel"], "wvSplitK_hf_")
            sidecar = json.loads((work / "ref.co.asm.json").read_text())
            self.assertEqual(sidecar["asm"], "ref.s")
            # An edited kernel.ir is never rebased.
            (work / "kernel.ir").write_text("edited\n")
            (work / "ref.co").write_bytes(_elf({
                ".text": b"\x01", ".rodata": b"k", ".note": b"n",
                ".dynstr": b"cuid_c"}))
            C.validate_capture = lambda path: Path(path)
            try:
                result = C.align_hip_code_object(work, cap)
            finally:
                C.validate_capture = orig
            self.assertEqual(result["status"], "kernel_ir_edited")


if __name__ == "__main__":
    unittest.main()
