"""Tests for capture-specific HSACO pair project generation."""

from __future__ import annotations

import json
import importlib.util
import py_compile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from kerncap.pair_harness import generate_pair_harness


# Output dumps are named after the captured virtual address, and the comparison
# cross-checks the dumped set against memory_regions.json, so fixtures must use
# the real naming and size.
REGION_BASE = 4096
REGION_SIZE = 4
REGION_NAME = f"region_{REGION_BASE:x}.bin"


def make_capture(tmp_path: Path) -> tuple[Path, Path, Path]:
    capture = tmp_path / "capture"
    memory = capture / "memory"
    memory.mkdir(parents=True)
    baseline = b"fake-amdgpu-code-object"
    (capture / "kernel.hsaco").write_bytes(baseline)
    (capture / "kernarg.bin").write_bytes(b"\0" * 16)
    (capture / "memory_regions.json").write_text(json.dumps({
        "regions": [{"base": REGION_BASE, "size": REGION_SIZE}],
    }))
    (capture / "dispatch.json").write_text(json.dumps({
        "mangled_name": "kernel",
        "grid": [256, 1, 1],
        "block": [64, 1, 1],
        "kernarg_size": 16,
        "group_segment_size": 0,
    }))
    (capture / "metadata.json").write_text(
        json.dumps({"gpu_arch": "gfx942:sramecc+:xnack-"}))
    (capture / "capture_complete").write_text("ok\n")
    reference = tmp_path / "ref.co"
    reference.write_bytes(baseline)
    optimized = tmp_path / "opt.co"
    optimized.write_bytes(b"optimized-code-object")
    return capture, reference, optimized


def load_generated_runner(project: Path):
    spec = importlib.util.spec_from_file_location(
        f"generated_runner_{time.time_ns()}", project / "run_harness.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_generate_pair_harness_rejects_empty_memory_manifest(tmp_path):
    capture, reference, optimized = make_capture(tmp_path)
    (capture / "memory_regions.json").write_text('{"regions": []}\n')
    with pytest.raises(ValueError, match="has no regions"):
        generate_pair_harness(
            str(capture), str(reference), str(optimized),
            str(tmp_path / "generated"))


def test_generate_pair_harness_project(tmp_path):
    capture, reference, optimized = make_capture(tmp_path)
    output = tmp_path / "generated"

    result = generate_pair_harness(
        str(capture), str(reference), str(optimized), str(output))

    assert result == str(output.resolve())
    for relative in (
        "verify_hsaco.hip",
        "kernarg_metadata.cpp",
        "kernarg_metadata.hpp",
        "kerncap_log.hpp",
        "vendor/nlohmann/json.hpp",
        "CMakeLists.txt",
        "Makefile",
        "run_harness.py",
        "harness_manifest.json",
        "capture/dispatch.json",
        "ref.co",
        "opt.co",
    ):
        assert (output / relative).is_file(), relative

    manifest = json.loads((output / "harness_manifest.json").read_text())
    assert manifest["capture_mode"] == "copy"
    assert manifest["kernel_symbol"] == "kernel"
    assert manifest["gpu_arch"] == "gfx942"
    assert manifest["reference_sha256"] == manifest["captured_baseline_sha256"]
    assert manifest["optimized_sha256"] != manifest["reference_sha256"]
    assert manifest["replay_source_sha256"]
    assert manifest["runner_sha256"]
    assert manifest["harness_source_sha256"]
    assert manifest["defaults"]["warmup"] == 20
    assert manifest["defaults"]["estimator"] == "trimmed_mean_5pct"
    runner = (output / "run_harness.py").read_text()
    assert manifest["runner_sha256"] == __import__("hashlib").sha256(
        runner.encode()).hexdigest()
    assert "generated-capture-harness" in runner
    assert "hip_abi_persistent_reciprocal_role_swap" in runner
    assert 'math.sqrt(fwd["speedup"] / rev["speedup"])' in runner
    assert 'defaults.get("warmup", 20)' in runner
    assert 'forward.get("contaminated")' in runner
    assert "isolated_capture_view" in runner
    assert "CAPTURE.resolve().iterdir()" in runner
    assert 'source.name == "output"' in runner
    assert ".source.sha256" in (output / "CMakeLists.txt").read_text()
    source = (output / "verify_hsaco.hip").read_text()
    assert "paired_addr" in source
    assert "refusing ABI-incompatible launch" in source
    assert "absent from module-variable executable index" in source
    assert "refusing incomplete restore" in source
    assert "module_variables.json has indexed state but" in source
    assert "does not yet support captured module variables" not in source
    # Restore-mode contract (device snapshot default, explicit host fallback).
    assert "KERNCAP_RESTORE_MODE" in source
    assert "KERNCAP_RESTORE_FLUSH_BYTES" in source
    assert '"restore_mode"' in source
    assert '"restore_fallback_reason"' in source
    assert '"restore_flush_bytes"' in source
    assert "falling back to host restore" in source
    assert "KERNCAP_RESTORE_IDLE_US" in source
    assert '"restore_idle_us"' in source
    assert "kDeviceDefaultRestoreFlushBytes = 512ull << 20;" in source
    assert "kDeviceDefaultRestoreIdleUs = 2000;" in source
    assert "KERNCAP_RESTORE_IDLE_RATIO" in source
    assert "kDeviceDefaultRestoreIdleRatio = 2.0;" in source
    assert '"restore_idle_ratio"' in source
    py_compile.compile(str(output / "run_harness.py"), doraise=True)


def test_generate_pair_harness_can_symlink_large_capture(tmp_path):
    capture, reference, optimized = make_capture(tmp_path)
    output = tmp_path / "generated"

    generate_pair_harness(
        str(capture),
        str(reference),
        str(optimized),
        str(output),
        capture_mode="symlink",
    )

    assert (output / "capture").is_symlink()
    assert (output / "capture").resolve() == capture.resolve()
    manifest = json.loads((output / "harness_manifest.json").read_text())
    assert manifest["capture_mode"] == "symlink"
    runner = (output / "run_harness.py").read_text()
    assert "capture = capture.resolve()" in runner


def test_reference_must_match_captured_baseline(tmp_path):
    capture, reference, optimized = make_capture(tmp_path)
    reference.write_bytes(b"different-reference")

    with pytest.raises(ValueError, match="byte-identical"):
        generate_pair_harness(
            str(capture),
            str(reference),
            str(optimized),
            str(tmp_path / "generated"),
        )


def test_incomplete_capture_is_rejected(tmp_path):
    capture, reference, optimized = make_capture(tmp_path)
    (capture / "kernarg.bin").unlink()

    with pytest.raises(FileNotFoundError, match="kernarg.bin"):
        generate_pair_harness(
            str(capture),
            str(reference),
            str(optimized),
            str(tmp_path / "generated"),
        )


def test_nonempty_output_is_rejected(tmp_path):
    capture, reference, optimized = make_capture(tmp_path)
    output = tmp_path / "generated"
    output.mkdir()
    (output / "keep.txt").write_text("do not overwrite")

    with pytest.raises(FileExistsError, match="not empty"):
        generate_pair_harness(
            str(capture), str(reference), str(optimized), str(output))


def test_generated_correctness_rejects_empty_outputs(tmp_path):
    capture, reference, optimized = make_capture(tmp_path)
    output = tmp_path / "generated"
    generate_pair_harness(
        str(capture), str(reference), str(optimized), str(output))
    runner = load_generated_runner(output)
    baseline = tmp_path / "baseline-output"
    candidate = tmp_path / "candidate-output"
    baseline.mkdir()
    candidate.mkdir()

    result = runner.compare_outputs(baseline, candidate)

    assert result["status"] == "fail"
    assert result["reason"] == "no output regions to compare"
    assert result["regions_total"] == 0


def test_generated_correctness_policy_evidence(tmp_path):
    capture, reference, optimized = make_capture(tmp_path)
    output = tmp_path / "generated"
    generate_pair_harness(
        str(capture), str(reference), str(optimized), str(output))
    runner = load_generated_runner(output)
    (output / "capture" / "validation_policy.json").write_text(json.dumps({
        "schema_version": 1,
        "regions": {
            REGION_NAME: {
                "ranges": [{
                    "offset": 0, "length": 4, "dtype": "float32",
                    "comparison": "allclose", "rtol": 0.0, "atol": 0.01,
                }],
            },
        },
    }))
    baseline = tmp_path / "baseline-output"
    candidate = tmp_path / "candidate-output"
    baseline.mkdir()
    candidate.mkdir()
    import struct
    (baseline / REGION_NAME).write_bytes(struct.pack("<f", 1.0))
    (candidate / REGION_NAME).write_bytes(struct.pack("<f", 1.005))

    result = runner.compare_outputs(baseline, candidate)

    assert result["status"] == "pass"
    assert result["comparison"] == "policy-aware"
    assert result["regions_equivalent"] == 1
    assert len(result["validation_policy_sha256"]) == 64
    assert result["reference_output_sha256"] != result["candidate_output_sha256"]


def _policy_case(tmp_path, policy, baseline_bytes, candidate_bytes):
    capture, reference, optimized = make_capture(tmp_path)
    output = tmp_path / "generated"
    generate_pair_harness(
        str(capture), str(reference), str(optimized), str(output))
    runner = load_generated_runner(output)
    (output / "capture" / "validation_policy.json").write_text(
        json.dumps(policy))
    baseline = tmp_path / "baseline-output"
    candidate = tmp_path / "candidate-output"
    baseline.mkdir()
    candidate.mkdir()
    (baseline / REGION_NAME).write_bytes(baseline_bytes)
    (candidate / REGION_NAME).write_bytes(candidate_bytes)
    return runner, baseline, candidate


def test_generated_correctness_rejects_policy_region_without_ranges(tmp_path):
    """An empty range list would exempt the whole region from every check."""
    runner, baseline, candidate = _policy_case(
        tmp_path,
        {"schema_version": 1,
         "regions": {REGION_NAME: {"ranges": [], "exact_outside_ranges": False}}},
        b"aaaa", b"zzzz")

    with pytest.raises(ValueError, match="declares no ranges"):
        runner.compare_outputs(baseline, candidate)


def test_generated_correctness_rejects_unaligned_policy_range(tmp_path):
    """A misaligned slice reinterprets bytes across element boundaries."""
    runner, baseline, candidate = _policy_case(
        tmp_path,
        {"schema_version": 1,
         "regions": {REGION_NAME: {"ranges": [{
             "offset": 1, "length": 2, "dtype": "float16",
             "comparison": "allclose", "rtol": 0.0, "atol": 0.01,
         }]}}},
        b"aaaa", b"zzzz")

    with pytest.raises(ValueError, match="not a multiple"):
        runner.compare_outputs(baseline, candidate)


def test_generated_correctness_rejects_policy_naming_absent_region(tmp_path):
    """Region files are named after the captured VA, so a re-capture renames
    them and a stale policy would silently revert to byte-exact."""
    runner, baseline, candidate = _policy_case(
        tmp_path,
        {"schema_version": 1,
         "regions": {"region_deadbeef.bin": {"ranges": [{
             "offset": 0, "length": 4, "dtype": "float32",
             "comparison": "allclose", "rtol": 0.0, "atol": 0.01,
         }]}}},
        b"aaaa", b"aaaa")

    with pytest.raises(ValueError, match="absent from this capture"):
        runner.compare_outputs(baseline, candidate)


def test_generated_correctness_rejects_region_missing_from_manifest(tmp_path):
    """A region whose device->host copy failed is absent from BOTH dumps, so
    only the capture manifest can reveal that it was never compared."""
    capture, reference, optimized = make_capture(tmp_path)
    output = tmp_path / "generated"
    generate_pair_harness(
        str(capture), str(reference), str(optimized), str(output))
    runner = load_generated_runner(output)
    (output / "capture" / "memory_regions.json").write_text(json.dumps({
        "regions": [{"base": REGION_BASE, "size": REGION_SIZE},
                    {"base": 8192, "size": REGION_SIZE}],
    }))
    baseline = tmp_path / "baseline-output"
    candidate = tmp_path / "candidate-output"
    baseline.mkdir()
    candidate.mkdir()
    (baseline / REGION_NAME).write_bytes(b"same")
    (candidate / REGION_NAME).write_bytes(b"same")

    result = runner.compare_outputs(baseline, candidate)

    assert result["status"] == "fail"
    assert result["reason"] == (
        "dumped output regions do not match the capture manifest")
    assert "region_2000.bin" in result["mismatches"]


def test_generated_correctness_rejects_invalid_policy_schema(tmp_path):
    capture, reference, optimized = make_capture(tmp_path)
    output = tmp_path / "generated"
    generate_pair_harness(
        str(capture), str(reference), str(optimized), str(output))
    runner = load_generated_runner(output)
    (output / "capture" / "validation_policy.json").write_text(json.dumps({
        "regions": {},
    }))
    baseline = tmp_path / "baseline-output"
    candidate = tmp_path / "candidate-output"
    baseline.mkdir()
    candidate.mkdir()
    (baseline / REGION_NAME).write_bytes(b"same")
    (candidate / REGION_NAME).write_bytes(b"same")

    with pytest.raises(ValueError, match="schema_version must be 1"):
        runner.compare_outputs(baseline, candidate)


def test_generated_correctness_isolates_concurrent_capture_outputs(
        tmp_path, monkeypatch):
    capture, reference, optimized = make_capture(tmp_path)
    output = tmp_path / "generated"
    generate_pair_harness(
        str(capture), str(reference), str(optimized), str(output),
        capture_mode="symlink")
    runner = load_generated_runner(output)
    shared_output = capture / "output"
    shared_output.mkdir()
    (shared_output / "sentinel").write_text("shared")

    def fake_run(_binary, _extra, private_capture=runner.CAPTURE, _timeout=300):
        assert private_capture.resolve() != capture.resolve()
        produced = private_capture / "output"
        produced.mkdir(exist_ok=True)
        (produced / REGION_NAME).write_bytes(b"same")
        time.sleep(0.01)
        return {}

    monkeypatch.setattr(runner, "run", fake_run)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            lambda _index: runner.correctness(Path("/fake/binary"), 30),
            range(8)))

    assert all(result["status"] == "pass" for result in results)
    assert all(result["backend"] == "generated-persistent" for result in results)
    assert (shared_output / "sentinel").read_text() == "shared"


def test_output_span_inside_a_pooled_input_region_is_poisoned(tmp_path, monkeypatch):
    """GEAK: x (input) and y (output) share one captured pooled region, and the
    capture already holds y = f(x). Whole-region probing cannot poison it (that
    breaks x); the per-pointer span probe must find y's span, so a candidate that
    writes nothing no longer matches."""
    capture, reference, optimized = make_capture(tmp_path)
    base, size = 0x10000, 8
    name = f"region_{base:x}.bin"
    for old in (capture / "memory").iterdir():
        old.unlink()
    x = bytes([1, 2, 3, 4])
    (capture / "memory" / name).write_bytes(x + bytes(v + 1 for v in x))
    (capture / "memory_regions.json").write_text(json.dumps(
        {"regions": [{"base": base, "size": size}]}))
    (capture / "kernarg.bin").write_bytes(
        base.to_bytes(8, "little") + (base + 4).to_bytes(8, "little"))
    meta = json.loads((capture / "metadata.json").read_text())
    meta["kernarg_slots"] = [
        {"offset": 0, "size": 8, "value_kind": "global_buffer"},
        {"offset": 8, "size": 8, "value_kind": "global_buffer"}]
    (capture / "metadata.json").write_text(json.dumps(meta))
    (capture / "dispatch.json").write_text(json.dumps({
        "mangled_name": "kernel", "grid": [64, 1, 1], "block": [64, 1, 1],
        "kernarg_size": 16, "group_segment_size": 0}))
    output = tmp_path / "generated"
    generate_pair_harness(str(capture), str(reference), str(optimized), str(output),
                          capture_mode="symlink")
    runner = load_generated_runner(output)

    def fake_run(_binary, extra, private_capture=runner.CAPTURE, _timeout=300):
        data = bytearray((private_capture / "memory" / name).read_bytes())
        if "--hsaco" not in extra:  # reference: y[i] = x[i] + 1 (0xFF + 1 wraps)
            data[4:8] = bytes((v + 1) & 0xFF for v in data[0:4])
        produced = private_capture / "output"
        produced.mkdir(exist_ok=True)
        (produced / name).write_bytes(bytes(data))
        return {}

    monkeypatch.setattr(runner, "run", fake_run)
    assert runner.output_regions(Path("/fake"), tmp_path / "probe", 30) == ((name, 4, 8),)
    result = runner.correctness(Path("/fake/binary"), 30)
    assert result["status"] == "fail"
