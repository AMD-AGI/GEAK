"""Offline tests for fail-closed IR capture preparation."""
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "asm" / "backend"))

import capture_provider as C
from realcap.identity import capture_identity as shared_capture_identity
import geak_asm_harness as A
from kerncap.pair_harness import _capture_identity as generated_capture_identity



def make_capture(root: Path, payload: bytes = b"memory") -> Path:
    capture = root / "capture"
    (capture / "memory").mkdir(parents=True)
    (capture / "dispatch.json").write_text(json.dumps({"mangled_name": "kernel"}))
    (capture / "kernarg.bin").write_bytes(b"\0")
    (capture / "kernel.hsaco").write_bytes(b"hsaco")
    (capture / "memory_regions.json").write_text(json.dumps({
        "regions": [{"base": 4096, "size": len(payload)}],
    }))
    (capture / "memory" / "region_1000.bin").write_bytes(payload)
    return capture


def make_work(root: Path) -> Path:
    work = root / "work"
    work.mkdir()
    (work / "meta.json").write_text(json.dumps({
        "lang": "hip", "oracle": "diff", "keep": "value",
    }))
    return work


def make_fused_moe_capture(root: Path, scale: bytes) -> Path:
    capture = root / "capture"
    (capture / "memory").mkdir(parents=True)
    (capture / "dispatch.json").write_text(json.dumps({
        "mangled_name": "fused_moe_kernel_gptq_awq",
    }))
    bases = [0x1000 + index * 0x100 for index in range(9)]
    (capture / "kernarg.bin").write_bytes(
        b"".join(struct.pack("<Q", base) for base in bases))
    (capture / "kernel.hsaco").write_bytes(b"hsaco")
    regions = []
    for index, base in enumerate(bases):
        payload = (
            scale if index == 3
            else (b"\0" * 8 if index == 2 else bytes([index + 1]) * 8)
        )
        regions.append({"base": base, "size": len(payload)})
        (capture / "memory" / f"region_{base:x}.bin").write_bytes(payload)
    (capture / "memory_regions.json").write_text(json.dumps({
        "regions": regions,
    }))
    return capture


def make_gemm_capture(root: Path) -> Path:
    """Five pointer slots a,b,c,a_scale,b_scale; output is argument 2."""
    capture = root / "capture"
    (capture / "memory").mkdir(parents=True)
    (capture / "dispatch.json").write_text(json.dumps({
        "mangled_name": "_gemm_a8w8_blockscale_kernel",
    }))
    bases = [0x1000 + index * 0x100 for index in range(5)]
    (capture / "kernarg.bin").write_bytes(
        b"".join(struct.pack("<Q", base) for base in bases))
    (capture / "kernel.hsaco").write_bytes(b"hsaco")
    regions = []
    for index, base in enumerate(bases):
        payload = bytes([index + 1]) * 8
        regions.append({"base": base, "size": len(payload)})
        (capture / "memory" / f"region_{base:x}.bin").write_bytes(payload)
    (capture / "memory_regions.json").write_text(json.dumps({
        "regions": regions,
    }))
    return capture


def make_test_elf(
        path: Path, text: bytes, debug_line: bytes, *,
        elf_flags: int = 0, program_flags: int = 5,
        program_vaddr: int = 0x1000) -> Path:
    """Write a minimal ELF64 object with one allocated and one debug section."""
    names = b"\0.text\0.debug_line\0.shstrtab\0"
    program_offset = 64
    program_size = 56
    debug_offset = program_offset + program_size
    text_offset = debug_offset + len(debug_line)
    names_offset = text_offset + len(text)
    section_offset = (names_offset + len(names) + 7) & ~7
    header = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\0" * 9,
        3, 224, 1, 0, program_offset, section_offset, elf_flags,
        64, program_size, 1, 64, 4, 3,
    )
    payload = bytearray(header)
    payload.extend(struct.pack(
        "<IIQQQQQQ",
        1, program_flags, text_offset, program_vaddr, program_vaddr,
        len(text), len(text), 1,
    ))
    payload.extend(debug_line)
    payload.extend(text)
    payload.extend(names)
    payload.extend(b"\0" * (section_offset - len(payload)))
    payload.extend(b"\0" * 64)
    payload.extend(struct.pack(
        "<IIQQQQIIQQ",
        names.index(b".text"), 1, 0x6, 0, text_offset, len(text),
        0, 0, 16, 0,
    ))
    payload.extend(struct.pack(
        "<IIQQQQIIQQ",
        names.index(b".debug_line"), 1, 0, 0, debug_offset, len(debug_line),
        0, 0, 1, 0,
    ))
    payload.extend(struct.pack(
        "<IIQQQQIIQQ",
        names.index(b".shstrtab"), 3, 0, 0, names_offset, len(names),
        0, 0, 1, 0,
    ))
    path.write_bytes(payload)
    return path


class TestCaptureValidation(unittest.TestCase):
    def test_semantic_code_object_hash_ignores_debug_only_variance(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            first = make_test_elf(root_path / "first.co", b"same ISA", b"line A")
            second = make_test_elf(
                root_path / "second.co", b"same ISA", b"longer line B")
            changed = make_test_elf(
                root_path / "changed.co", b"different ISA", b"line A")
            self.assertEqual(
                C.code_object_semantic_sha256(first),
                C.code_object_semantic_sha256(second),
            )
            self.assertNotEqual(
                C.code_object_semantic_sha256(first),
                C.code_object_semantic_sha256(changed),
            )

    def test_semantic_code_object_hash_includes_runtime_elf_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            baseline = make_test_elf(
                root_path / "baseline.co", b"same ISA", b"line")
            changed_elf_flags = make_test_elf(
                root_path / "elf-flags.co", b"same ISA", b"line",
                elf_flags=1)
            changed_program_flags = make_test_elf(
                root_path / "program-flags.co", b"same ISA", b"line",
                program_flags=7)
            changed_program_vaddr = make_test_elf(
                root_path / "program-vaddr.co", b"same ISA", b"line",
                program_vaddr=0x2000)

            baseline_hash = C.code_object_semantic_sha256(baseline)
            self.assertNotEqual(
                baseline_hash,
                C.code_object_semantic_sha256(changed_elf_flags),
            )
            self.assertNotEqual(
                baseline_hash,
                C.code_object_semantic_sha256(changed_program_flags),
            )
            self.assertNotEqual(
                baseline_hash,
                C.code_object_semantic_sha256(changed_program_vaddr),
            )

    def test_rejects_missing_required_asset(self):
        with tempfile.TemporaryDirectory() as td:
            capture = make_capture(Path(td))
            (capture / "kernarg.bin").unlink()
            with self.assertRaisesRegex(C.CaptureProviderError, "kernarg.bin"):
                C.validate_capture(capture)

    def test_rejects_empty_regions(self):
        with tempfile.TemporaryDirectory() as td:
            capture = make_capture(Path(td))
            (capture / "memory_regions.json").write_text('{"regions": []}')
            with self.assertRaisesRegex(C.CaptureProviderError, "no regions"):
                C.validate_capture(capture)

    def test_full_identity_changes_with_memory_content(self):
        with tempfile.TemporaryDirectory() as td:
            capture = make_capture(Path(td))
            before = C.capture_identity(capture)
            (capture / "memory" / "region_1000.bin").write_bytes(b"change")
            self.assertNotEqual(before, C.capture_identity(capture))

    def test_identity_matches_generated_persistent_contract(self):
        with tempfile.TemporaryDirectory() as td:
            capture = make_capture(Path(td))
            self.assertEqual(
                C.capture_identity(capture), shared_capture_identity(capture))

    def test_identity_matches_generated_runtime_contract(self):
        with tempfile.TemporaryDirectory() as td:
            capture = make_capture(Path(td))
            self.assertEqual(
                C.capture_identity(capture), A.capture_identity(str(capture)))

    def test_identity_is_stable_across_mtime_changes(self):
        with tempfile.TemporaryDirectory() as td:
            capture = make_capture(Path(td))
            before = C.capture_identity(capture)
            region = capture / "memory" / "region_1000.bin"
            stat_result = region.stat()
            os.utime(
                region,
                ns=(stat_result.st_atime_ns, stat_result.st_mtime_ns + 1_000_000))
            self.assertEqual(before, C.capture_identity(capture))
            self.assertEqual(before, shared_capture_identity(capture))
            self.assertEqual(before, A.capture_identity(str(capture)))
            self.assertEqual(before, generated_capture_identity(capture))

    def test_rejects_all_zero_degenerate_capture(self):
        with tempfile.TemporaryDirectory() as td:
            capture = make_capture(Path(td), b"\0" * 16)
            with self.assertRaisesRegex(
                    C.CaptureProviderError, "all-zero"):
                C.capture_quality(capture)

    def test_fused_moe_hook_rejects_zero_dequant_scale(self):
        with tempfile.TemporaryDirectory() as td:
            capture = make_fused_moe_capture(Path(td), b"\0" * 8)
            with self.assertRaisesRegex(
                    C.CaptureProviderError, "argument 3 is all-zero"):
                C.capture_quality(
                    capture, "fused_moe_kernel_gptq_awq")

    def test_fused_moe_hook_records_argument_regions(self):
        with tempfile.TemporaryDirectory() as td:
            capture = make_fused_moe_capture(Path(td), b"\x01" * 8)
            quality = C.capture_quality(
                capture, "fused_moe_kernel_gptq_awq")
            self.assertEqual(quality["argument_regions"]["3"], 3)
            self.assertEqual(quality["status"], "qualified")
            # Outputs-only allowlist: fused_moe output is argument 2 → region 2.
            self.assertEqual(quality["compare_region_indices"], [2])
            compare = json.loads(
                (capture / "compare_regions.json").read_text())
            self.assertEqual(
                compare["region_files"], ["region_1200.bin"])

    def test_gemm_hook_compares_output_region_only(self):
        with tempfile.TemporaryDirectory() as td:
            capture = make_gemm_capture(Path(td))
            quality = C.capture_quality(
                capture, "_gemm_a8w8_blockscale_kernel")
            self.assertEqual(quality["output_argument_indices"], [2])
            self.assertEqual(quality["compare_region_indices"], [2])
            self.assertEqual(
                quality["compare_region_files"], ["region_1200.bin"])
            compare = json.loads(
                (capture / "compare_regions.json").read_text())
            self.assertEqual(compare["region_files"], ["region_1200.bin"])
            self.assertEqual(compare["output_argument_indices"], [2])


class TestExistingProvider(unittest.TestCase):
    def test_updates_meta_and_copies_to_durable_destination(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            capture = make_capture(root / "source")
            work = make_work(root)
            durable = root / "durable" / "capture"
            result = C.prepare_capture(
                work, mode="existing", existing=capture, destination=durable)

            meta = json.loads((work / "meta.json").read_text())
            self.assertEqual(meta["capture"], str(durable.resolve()))
            self.assertEqual(meta["oracle"], "kerncap")
            self.assertEqual(meta["correctness_backend"], "generated-persistent")
            self.assertEqual(meta["keep"], "value")
            self.assertEqual(
                meta["capture_identity_sha256"],
                meta["capture_identity"]["sha256"])
            self.assertEqual(
                result["capture_identity_sha256"], C.capture_identity(durable))
            self.assertEqual(
                result["capture_quality"]["status"], "qualified")
            self.assertTrue((work / "capture_quality.json").is_file())
            self.assertFalse(list(work.glob(".meta.json.tmp-*")))

    def test_failure_leaves_meta_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            capture = make_capture(root / "source", b"source")
            durable = make_capture(root / "durable", b"different")
            work = make_work(root)
            before = (work / "meta.json").read_bytes()
            with self.assertRaisesRegex(
                    C.CaptureProviderError, "different evidence"):
                C.prepare_capture(
                    work, mode="existing", existing=capture,
                    destination=durable)
            self.assertEqual(before, (work / "meta.json").read_bytes())

    def test_accepts_reproducer_parent_with_nested_capture(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            capture = make_capture(root / "reproducer")
            work = make_work(root)
            C.prepare_capture(
                work, mode="existing", existing=capture.parent)
            meta = json.loads((work / "meta.json").read_text())
            self.assertEqual(meta["capture"], str(capture.resolve()))


class TestKerncapProvider(unittest.TestCase):
    def test_kerncap_mode_publishes_only_valid_capture(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = make_work(root)
            destination = root / "durable-capture"

            def fake_run_capture(**kwargs):
                output = Path(kwargs["output_dir"])
                self.assertNotEqual(output.resolve(), destination.resolve())
                self.assertTrue(output.name.startswith("kerncap-capture-"))
                make_capture(output)
                return str(output / "capture")

            capturer = types.ModuleType("kerncap.capturer")
            capturer.run_capture = fake_run_capture
            package = types.ModuleType("kerncap")
            package.__path__ = []
            with mock.patch.dict(
                    sys.modules,
                    {"kerncap": package, "kerncap.capturer": capturer}):
                result = C.prepare_capture(
                    work, mode="kerncap", destination=destination,
                    kernel="kernel", command=["python3", "workload.py"],
                    language="hip")

            self.assertTrue((destination / "dispatch.json").is_file())
            self.assertEqual(result["capture"], str(destination.resolve()))
            self.assertEqual(
                json.loads((work / "meta.json").read_text())["oracle"],
                "kerncap")

    def test_kerncap_requires_durable_destination(self):
        with tempfile.TemporaryDirectory() as td:
            work = make_work(Path(td))
            with self.assertRaisesRegex(
                    C.CaptureProviderError, "durable evidence"):
                C.prepare_capture(
                    work, mode="kerncap", kernel="k", command=["app"])


def make_triton_work(root: Path, ttgir: bytes = b"warmup ttgir\n") -> Path:
    work = root / "work"
    work.mkdir()
    for name in ("kernel.ir", "ref.ir", "ref.ttgir"):
        (work / name).write_bytes(ttgir)
    (work / "ref.s").write_text("warmup asm\n")
    make_test_elf(work / "ref.co", b"warmup ISA", b"line")
    (work / "meta.json").write_text(json.dumps({
        "lang": "triton", "ir_tier": "ttgir", "kernel": "fused_moe_kernel_gptq_awq",
        "arch": "gfx942", "warp_size": 64, "num_warps": 4, "num_stages": 2,
        "triton_options": {"num_warps": 4, "num_stages": 2},
        "oracle": "triton_source", "keep": "value",
    }))
    return work


def add_cache_entry(cache: Path, key: str, isa: bytes, ttgir: bytes,
                    name: str = "fused_moe_kernel_gptq_awq", **options) -> None:
    entry = cache / key
    entry.mkdir(parents=True)
    make_test_elf(entry / f"{name}.hsaco", isa, b"cache line " + key.encode())
    (entry / f"{name}.ttgir").write_bytes(ttgir)
    (entry / f"{name}.amdgcn").write_text(f"asm {key}\n")
    (entry / f"{name}.json").write_text(json.dumps({
        "name": name, "warp_size": 64,
        "target": {"backend": "hip", "arch": "gfx942", "warp_size": 64},
        **options,
    }))
    (entry / f"__grp__{name}.json").write_text("{}")


class TestTritonSpecializationAlignment(unittest.TestCase):
    CAPTURED = dict(num_warps=8, num_stages=3, waves_per_eu=2,
                    matrix_instr_nonkdim=16, kpack=1)

    def _kerncap(self, root: Path, work: Path, populate, environ=None, kernel="kernel"):
        seen = {}

        def fake_run_capture(**kwargs):
            cache = os.environ.get("TRITON_CACHE_DIR")
            seen["cache"] = cache
            seen["kernel_name"] = kwargs["kernel_name"]
            output = Path(kwargs["output_dir"])
            capture = make_capture(output)
            (capture / "dispatch.json").write_text(
                json.dumps({"mangled_name": kwargs["kernel_name"]}))
            make_test_elf(capture / "kernel.hsaco", b"captured ISA", b"kerncap line")
            if cache is not None and Path(cache).is_dir():
                seen["cache_was_empty"] = not any(Path(cache).iterdir())
                populate(Path(cache))
            return str(capture)

        capturer = types.ModuleType("kerncap.capturer")
        capturer.run_capture = fake_run_capture
        package = types.ModuleType("kerncap")
        package.__path__ = []
        with mock.patch.dict(os.environ, environ or {}, clear=False), \
                mock.patch.dict(sys.modules,
                                {"kerncap": package, "kerncap.capturer": capturer}):
            if environ is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            result = C.prepare_capture(
                work, mode="kerncap", destination=root / "durable",
                kernel=kernel, command=["python3", "app.py"])
            seen["after"] = os.environ.get("TRITON_CACHE_DIR")
        return result, seen

    def test_capture_follows_the_kernel_warmup_compiled(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = make_triton_work(root)
            meta = json.loads((work / "meta.json").read_text())
            meta["kernel"] = "_fused_moe_dense_kernel"
            (work / "meta.json").write_text(json.dumps(meta))
            result, seen = self._kerncap(
                root, work, lambda cache: None, kernel="fused_moe_kernel_gptq_awq")
            self.assertEqual(seen["kernel_name"], "_fused_moe_dense_kernel")
            self.assertEqual(result["capture_kernel"], "_fused_moe_dense_kernel")
            self.assertEqual(result["configured_kernel"], "fused_moe_kernel_gptq_awq")
            self.assertEqual(result["capture_quality"]["kernel_symbol"],
                             "_fused_moe_dense_kernel")
            binding = {"configured": "fused_moe_kernel_gptq_awq",
                       "compiled": "_fused_moe_dense_kernel",
                       "source": "workspace_meta"}
            self.assertEqual(result["capture_quality"]["kernel_binding"], binding)
            persisted = json.loads((work / "meta.json").read_text())
            self.assertEqual(persisted["capture_quality"]["kernel_binding"], binding)

    def test_configured_kernel_matching_the_compiled_one_is_kept(self):
        for compiled, configured in (("fused_moe_kernel_gptq_awq", "gptq_awq"),
                                     ("dense", "my_dense_kernel")):
            with self.subTest(configured=configured), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                work = make_triton_work(root)
                meta = json.loads((work / "meta.json").read_text())
                meta["kernel"] = compiled
                (work / "meta.json").write_text(json.dumps(meta))
                result, seen = self._kerncap(
                    root, work, lambda cache: None, kernel=configured)
                self.assertEqual(seen["kernel_name"], configured)
                self.assertNotIn("configured_kernel", result)
                self.assertNotIn("kernel_binding", result["capture_quality"])

    def test_unedited_workspace_is_rebased_onto_the_captured_binary(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = make_triton_work(root)

            def populate(cache):
                add_cache_entry(cache, "aaa", b"other ISA", b"c2 ttgir\n", num_warps=4)
                add_cache_entry(cache, "bbb", b"captured ISA", b"c64 ttgir\n",
                                **self.CAPTURED)
                add_cache_entry(cache, "ccc", b"captured ISA", b"x\n", name="no_ttgir")
                (cache / "ccc" / "no_ttgir.ttgir").unlink()

            result, seen = self._kerncap(root, work, populate)
            self.assertTrue(seen["cache"].startswith(tempfile.gettempdir()))
            self.assertTrue(seen["cache_was_empty"])
            self.assertIsNone(seen["after"])
            self.assertFalse(Path(seen["cache"]).exists())
            alignment = result["specialization_alignment"]
            self.assertEqual(alignment["status"], "realigned")
            for name in ("kernel.ir", "ref.ir", "ref.ttgir"):
                self.assertEqual((work / name).read_bytes(), b"c64 ttgir\n")
            self.assertEqual((work / "ref.s").read_text(), "asm bbb\n")
            capture_sha = C.code_object_semantic_sha256(root / "durable" / "kernel.hsaco")
            self.assertEqual(C.code_object_semantic_sha256(work / "ref.co"), capture_sha)
            self.assertEqual(alignment["ref_co_semantic_sha256"], capture_sha)
            meta = json.loads((work / "meta.json").read_text())
            self.assertEqual(meta["triton_options"], self.CAPTURED)
            self.assertEqual((meta["num_warps"], meta["num_stages"]), (8, 3))
            self.assertEqual(meta["specialization_source"], "kerncap_triton_cache")
            self.assertEqual(meta["specialization_replaced_ref_co_semantic_sha256"],
                             alignment["previous_ref_co_semantic_sha256"])
            self.assertEqual(meta["keep"], "value")
            self.assertEqual(meta["capture"], str((root / "durable").resolve()))
            self.assertEqual(meta["oracle"], "kerncap")
            self.assertFalse(list(work.glob(".*.tmp-*")))

    def test_edited_ambiguous_or_missing_matches_leave_the_workspace_alone(self):
        cases = {
            "kernel_ir_edited": lambda cache: add_cache_entry(
                cache, "bbb", b"captured ISA", b"c64\n", **self.CAPTURED),
            "no_cache_match": lambda cache: add_cache_entry(
                cache, "aaa", b"other ISA", b"c2\n"),
            "ambiguous_cache_match": lambda cache: (
                add_cache_entry(cache, "b1", b"captured ISA", b"one\n"),
                add_cache_entry(cache, "b2", b"captured ISA", b"two\n")),
        }
        for status, populate in cases.items():
            with self.subTest(status=status), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                work = make_triton_work(root)
                if status == "kernel_ir_edited":
                    (work / "kernel.ir").write_bytes(b"agent edit\n")
                before = {name: (work / name).read_bytes() for name in (
                    "kernel.ir", "ref.ir", "ref.ttgir", "ref.co", "ref.s")}
                result, _seen = self._kerncap(root, work, populate)
                self.assertEqual(result["specialization_alignment"]["status"], status)
                self.assertEqual(before, {name: (work / name).read_bytes()
                                          for name in before})
                meta = json.loads((work / "meta.json").read_text())
                self.assertNotIn("specialization_source", meta)
                self.assertEqual(meta["triton_options"], {"num_warps": 4, "num_stages": 2})
                self.assertEqual(meta["oracle"], "kerncap")

    def test_matching_warmup_is_kept_and_duplicate_entries_are_not_ambiguous(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = make_triton_work(root)
            make_test_elf(work / "ref.co", b"captured ISA", b"warmup line")
            before = (work / "ref.co").read_bytes()
            result, _ = self._kerncap(root, work, lambda cache: None)
            self.assertEqual(result["specialization_alignment"]["status"], "aligned")
            self.assertEqual((work / "ref.co").read_bytes(), before)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = make_triton_work(root)

            def populate(cache):
                add_cache_entry(cache, "b1", b"captured ISA", b"same\n", **self.CAPTURED)
                add_cache_entry(cache, "b2", b"captured ISA", b"same\n", **self.CAPTURED)

            result, _ = self._kerncap(root, work, populate)
            self.assertEqual(result["specialization_alignment"]["status"], "realigned")

    def test_previous_cache_dir_is_restored_even_when_capture_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = make_triton_work(root)
            seen = {}

            def failing_capture(**_kwargs):
                seen["cache"] = os.environ["TRITON_CACHE_DIR"]
                raise RuntimeError("app crashed")

            capturer = types.ModuleType("kerncap.capturer")
            capturer.run_capture = failing_capture
            package = types.ModuleType("kerncap")
            package.__path__ = []
            before = (work / "meta.json").read_bytes()
            with mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": "/user/cache"}), \
                    mock.patch.dict(sys.modules,
                                    {"kerncap": package, "kerncap.capturer": capturer}):
                with self.assertRaisesRegex(C.CaptureProviderError, "app crashed"):
                    C.prepare_capture(
                        work, mode="kerncap", destination=root / "durable",
                        kernel="k", command=["app"])
                self.assertEqual(os.environ["TRITON_CACHE_DIR"], "/user/cache")
            self.assertNotEqual(seen["cache"], "/user/cache")
            self.assertFalse(Path(seen["cache"]).exists())
            self.assertEqual(before, (work / "meta.json").read_bytes())

    def test_hip_workspace_capture_does_not_touch_triton_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = make_work(root)
            result, seen = self._kerncap(
                root, work, lambda cache: self.fail("no cache for HIP"),
                environ={"TRITON_CACHE_DIR": "/user/cache"})
            self.assertEqual(seen["cache"], "/user/cache")
            # HIP workspaces get code-object (not Triton-cache) alignment; this
            # fixture has no ref.co, so nothing is rebased.
            self.assertEqual(
                result["specialization_alignment"], {"status": "no_reference"})

    def test_relower_option_names_match_preprocess(self):
        import geak_ir_preprocess
        self.assertEqual(C._TTGIR_RELOWER_OPTIONS,
                         geak_ir_preprocess._TTGIR_RELOWER_OPTIONS)


class TestRealTritonCacheLayout(unittest.TestCase):
    """The cache scan must read what this Triton actually writes (no GPU needed)."""

    def test_compiled_cache_entry_is_found_by_semantic_hash(self):
        try:
            import triton
            import triton.language as tl
            from triton.backends.compiler import GPUTarget
            from triton.compiler import ASTSource
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"triton unavailable: {exc}")

        @triton.jit
        def scale_kernel(x_ptr, n, BLOCK: tl.constexpr):
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n
            tl.store(x_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) * 2, mask=mask)

        with tempfile.TemporaryDirectory() as cache, \
                mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": cache}):
            try:
                compiled = triton.compile(
                    ASTSource(scale_kernel, {"x_ptr": "*fp32", "n": "i32",
                                             "BLOCK": "constexpr"},
                              constexprs={"BLOCK": 128}),
                    target=GPUTarget("hip", "gfx942", 64),
                    options={"num_warps": 2, "waves_per_eu": 1})
            except Exception as exc:  # noqa: BLE001
                self.skipTest(f"triton cannot compile for gfx942 here: {exc}")
            with tempfile.TemporaryDirectory() as out:
                captured = Path(out) / "kernel.hsaco"
                captured.write_bytes(compiled.asm["hsaco"])
                matches = C._triton_cache_matches(
                    Path(cache), C.code_object_semantic_sha256(captured))
        self.assertEqual(len(matches), 1)
        match = matches[0]
        self.assertEqual(match["name"], compiled.name)
        self.assertEqual(match["ttgir"].decode(), compiled.asm["ttgir"])
        self.assertEqual(match["metadata"]["num_warps"], 2)
        self.assertEqual(match["metadata"]["waves_per_eu"], 1)
        self.assertEqual(match["metadata"]["target"]["arch"], "gfx942")


if __name__ == "__main__":
    unittest.main()
