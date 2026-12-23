"""Generate a capture-specific HSACO pair harness."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from pathlib import Path


_REQUIRED_CAPTURE_ENTRIES = (
    # capture_complete is the capturer's completeness sentinel: without it the
    # region blobs may still have been flushing when the app was killed, and a
    # correctly sized but stale blob passes every downstream check.
    "capture_complete",
    "dispatch.json",
    "kernarg.bin",
    "kernel.hsaco",
    "memory_regions.json",
    "metadata.json",
    "memory",
)

_SOURCE_ASSETS = (
    ("replay.cpp", "verify_hsaco.hip"),
    ("kernarg_metadata.cpp", "kernarg_metadata.cpp"),
    ("kernarg_metadata.hpp", "kernarg_metadata.hpp"),
    ("symbol_lookup.hpp", "symbol_lookup.hpp"),
    ("kerncap_log.hpp", "kerncap_log.hpp"),
    ("kerncap_read_flush.hpp", "kerncap_read_flush.hpp"),
    ("flush_read.s", "flush_read.s"),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _capture_identity(capture: Path) -> str:
    """Full content identity for immutable formal capture evidence."""
    capture = capture.resolve()
    digest = hashlib.sha256()
    for path in sorted(item for item in capture.rglob("*") if item.is_file()):
        rel = path.relative_to(capture).as_posix()
        if rel == "output" or rel.startswith("output/"):
            continue
        stat_result = path.stat()
        size = stat_result.st_size
        digest.update(
            f"{rel}\0{size}\n".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _source_asset(name: str) -> Path:
    package = Path(__file__).resolve().parent
    candidates = [
        package.parent / "src" / name,
        package / "share" / "pair_harness" / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"pair harness source asset {name!r} is not installed; checked "
        + ", ".join(str(path) for path in candidates)
    )


def _harness_source_identity() -> str:
    """Identity of every source/template input used to generate the project."""
    digest = hashlib.sha256()
    inputs = [Path(__file__).resolve()]
    inputs.extend(_source_asset(name) for name, _ in _SOURCE_ASSETS)
    for source in inputs:
        digest.update(source.name.encode())
        digest.update(b"\0")
        digest.update(_sha256_file(source).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _write_cmake(path: Path, gpu_arch: str, replay_source_sha256: str) -> None:
    path.write_text(
        f"""cmake_minimum_required(VERSION 3.22)
project(capture_hsaco_pair_harness LANGUAGES CXX HIP)

set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm installation")
find_package(hsa-runtime64 REQUIRED HINTS ${{ROCM_PATH}})
find_package(hip REQUIRED HINTS ${{ROCM_PATH}})
find_package(amd_comgr REQUIRED HINTS ${{ROCM_PATH}})
find_package(nlohmann_json 3.2.0 REQUIRED)

add_executable(verify_hsaco verify_hsaco.hip kernarg_metadata.cpp)
# This is HIP host/module-API code and contains no device kernel.  Compile the
# .hip file as C++ so header-only JSON parsing is not instantiated in a device
# pass; hip::host still supplies the HIP runtime API and link contract.
set_source_files_properties(verify_hsaco.hip PROPERTIES LANGUAGE CXX)
set_target_properties(verify_hsaco PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED ON
)
target_include_directories(verify_hsaco PRIVATE
    "${{CMAKE_CURRENT_SOURCE_DIR}}"
)
target_link_libraries(verify_hsaco PRIVATE
    hsa-runtime64::hsa-runtime64
    hip::host
    amd_comgr
    nlohmann_json::nlohmann_json
)
target_compile_definitions(verify_hsaco PRIVATE AMD_INTERNAL_BUILD)
target_compile_options(verify_hsaco PRIVATE -O2 -Wall -Wextra)
target_link_options(verify_hsaco PRIVATE "LINKER:--allow-shlib-undefined")
add_custom_command(TARGET verify_hsaco POST_BUILD
    COMMAND ${{CMAKE_COMMAND}} -E echo
        "{replay_source_sha256}"
        > "$<TARGET_FILE:verify_hsaco>.source.sha256"
)

set(HARNESS_GPU_ARCH "{gpu_arch}" CACHE STRING "Captured GPU architecture")

# Load-only clean-cold flush kernel (KERNCAP_RESTORE_READ_FLUSH_BYTES); replay
# refuses to time when it is requested but this code object is missing.
set(FLUSH_READ_CO "$<TARGET_FILE_DIR:verify_hsaco>/kerncap_flush_read.co")
add_custom_command(TARGET verify_hsaco POST_BUILD
    COMMAND "${{ROCM_PATH}}/llvm/bin/clang" -x assembler -target amdgcn-amd-amdhsa
        -mcpu=${{HARNESS_GPU_ARCH}} -c "${{CMAKE_CURRENT_SOURCE_DIR}}/flush_read.s"
        -o "${{CMAKE_CURRENT_BINARY_DIR}}/flush_read.o"
    COMMAND "${{ROCM_PATH}}/llvm/bin/ld.lld" -shared
        "${{CMAKE_CURRENT_BINARY_DIR}}/flush_read.o" -o "${{FLUSH_READ_CO}}"
)
"""
    )


def _write_makefile(path: Path) -> None:
    path.write_text(
        """.PHONY: all configure verify correctness perf clean

BUILD_DIR ?= build

all: $(BUILD_DIR)/verify_hsaco

configure:
\tcmake -S . -B $(BUILD_DIR)

$(BUILD_DIR)/verify_hsaco: verify_hsaco.hip kernarg_metadata.cpp kerncap_read_flush.hpp flush_read.s
\tcmake -S . -B $(BUILD_DIR)
\tcmake --build $(BUILD_DIR) -j

verify: all
\t./run_harness.py --binary $(BUILD_DIR)/verify_hsaco

correctness: all
\t./run_harness.py --binary $(BUILD_DIR)/verify_hsaco --correctness-only

perf: all
\t./run_harness.py --binary $(BUILD_DIR)/verify_hsaco --perf-only

clean:
\trm -rf $(BUILD_DIR) artifacts result.json
"""
    )


def _write_runner(path: Path) -> None:
    path.write_text(
        r'''#!/usr/bin/env python3
"""Correctness and persistent paired performance for this generated harness."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CAPTURE = ROOT / "capture"
MANIFEST = ROOT / "harness_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output_identity(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        rel = path.relative_to(root).as_posix()
        digest.update(f"{rel}\0{path.stat().st_size}\n".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def atomic_json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def capture_identity(capture: Path) -> str:
    capture = capture.resolve()
    digest = hashlib.sha256()
    for path in sorted(item for item in capture.rglob("*") if item.is_file()):
        rel = path.relative_to(capture).as_posix()
        if rel == "output" or rel.startswith("output/"):
            continue
        stat_result = path.stat()
        size = stat_result.st_size
        digest.update(
            f"{rel}\0{size}\n".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def load_manifest(binary: Path) -> dict:
    manifest = json.loads(MANIFEST.read_text())
    checks = {
        CAPTURE / "kernel.hsaco": manifest["captured_baseline_sha256"],
        ROOT / "ref.co": manifest["reference_sha256"],
        ROOT / "opt.co": manifest["optimized_sha256"],
    }
    for path, expected in checks.items():
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"identity mismatch for {path}: expected {expected}, got {actual}"
            )
    source_checks = {
        ROOT / "verify_hsaco.hip": manifest["replay_source_sha256"],
        Path(__file__).resolve(): manifest["runner_sha256"],
        Path(str(binary) + ".source.sha256"):
            manifest["replay_source_sha256"],
    }
    for path, expected in source_checks.items():
        actual = (path.read_text().strip()
                  if path.name.endswith(".source.sha256")
                  else sha256_file(path))
        if actual != expected:
            raise RuntimeError(
                f"build/source identity mismatch for {path}: "
                f"expected {expected}, got {actual}")
    actual_capture = capture_identity(CAPTURE)
    if actual_capture != manifest["capture_identity_sha256"]:
        raise RuntimeError(
            "capture identity mismatch: expected "
            f"{manifest['capture_identity_sha256']}, got {actual_capture}"
        )
    return manifest


def run(binary: Path, extra: list[str], capture: Path = CAPTURE,
        timeout: int = 300) -> dict:
    command = [str(binary), str(capture), *extra, "--json"]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            process.communicate()
        raise RuntimeError(
            f"{' '.join(command)} timed out after {timeout}s") from None
    # No post-exit process-group sweep: communicate() has already reaped the
    # leader, so its pid (== pgid) is free for reuse and the signal could land on
    # an unrelated group. The replay binary spawns no children, and the timeout
    # path above still signals the group while the leader is alive.
    if process.returncode:
        raise RuntimeError(
            f"{' '.join(command)} failed ({process.returncode}):\n"
            f"{stderr[-4000:]}"
        )
    return json.loads(stdout)


def snapshot_output(capture: Path, destination: Path) -> None:
    source = capture / "output"
    if not source.is_dir():
        raise RuntimeError("verify_hsaco did not create capture/output")
    if destination.exists():
        shutil.rmtree(destination)
    shutil.move(str(source), str(destination))


def _poison_spans(poison) -> dict:
    """Region file name -> [(start, end)] byte ranges to fill with 0xFF.

    A plain name poisons the whole region; ``(name, start, end)`` poisons one
    byte range (an output tensor sharing a pooled region with inputs)."""
    spans = {}
    for item in poison:
        if isinstance(item, str):
            spans.setdefault(item, []).append((0, None))
        else:
            name, start, end = item
            spans.setdefault(name, []).append((int(start), int(end)))
    return spans


def isolated_capture_view(parent: Path, poison=()) -> Path:
    """Create a private writable output namespace over immutable capture assets.

    Memory regions named in ``poison`` are replaced by 0xFF-filled copies;
    ``(name, start, end)`` entries fill only that byte range of a copy.
    """
    view = parent / "capture_view"
    view.mkdir(parents=True)
    spans = _poison_spans(poison)
    for source in CAPTURE.resolve().iterdir():
        if source.name == "output":
            continue
        if source.name == "memory" and poison:
            (view / "memory").mkdir()
            for region in source.iterdir():
                ranges = spans.get(region.name)
                if not ranges:
                    (view / "memory" / region.name).symlink_to(region)
                    continue
                data = bytearray(region.read_bytes())
                for start, end in ranges:
                    end = len(data) if end is None else min(end, len(data))
                    data[start:end] = b"\xff" * max(0, end - start)
                (view / "memory" / region.name).write_bytes(bytes(data))
            continue
        (view / source.name).symlink_to(
            source, target_is_directory=source.is_dir())
    return view


# Maps every byte to 0x00 if it still holds the 0xFF fill, else to 0xFF.
_WRITTEN_MASK = bytes(0x00 if value == 0xFF else 0xFF for value in range(256))


def output_regions(binary: Path, parent: Path, timeout: int) -> tuple[str, ...]:
    """Pointer-argument regions the reference kernel writes without reading.

    The capture is taken after the kernel ran, so its output regions already
    hold the reference answer and a candidate that writes nothing would still
    match. A region counts as an output when filling it with 0xFF leaves every
    other region unchanged and every byte the reference writes into it equal to
    the unfilled run. Regions the kernel reads (in-place, accumulation) are left
    alone: there the reference does not reproduce the captured state, so a
    candidate that writes nothing already mismatches.
    """
    metadata = json.loads((CAPTURE / "metadata.json").read_text())
    kernarg = (CAPTURE / "kernarg.bin").read_bytes()
    regions = json.loads((CAPTURE / "memory_regions.json").read_text())["regions"]
    names = []
    pointers = {}  # region name -> (region size, sorted pointer offsets into it)
    for slot in metadata.get("kernarg_slots", []):
        if slot["value_kind"] != "global_buffer":
            continue
        address = int.from_bytes(
            kernarg[slot["offset"]:slot["offset"] + 8], "little")
        for region in regions:
            name = f"region_{int(region['base']):x}.bin"
            if (not region.get("contains_kernarg")
                    and int(region["base"]) <= address
                    < int(region["base"]) + int(region["size"])):
                if name not in names:
                    names.append(name)
                size, offsets = pointers.setdefault(name, (int(region["size"]), set()))
                offsets.add(address - int(region["base"]))

    def reference(poison, tag: str, limit: int = timeout) -> Path:
        view = isolated_capture_view(parent / tag, poison)
        run(binary, ["--hip-launch", "--dump-output"], view, limit)
        return view / "output"

    started = time.monotonic()
    base = reference((), "base")
    # A probe does the same work as the base run, only on 0xFF-filled data.
    # Filling a region a kernel spins on (e.g. a split-K semaphore) hangs it;
    # a hung probe means the same as a crashed one (the fill broke an input,
    # so the region is not a pure output), so bound it instead of waiting the
    # full timeout.
    probe_limit = min(timeout, max(120, int(4 * (time.monotonic() - started)) + 30))
    _reference = reference

    def reference(poison, tag: str) -> Path:  # noqa: F811
        return _reference(poison, tag, probe_limit)
    outputs = []
    for index, name in enumerate(names):
        try:
            probe = reference((name,), f"probe-{index}")
        except RuntimeError:
            continue  # filling an input (e.g. integer indices) can crash the reference
        if any(sha256_file(path) != sha256_file(base / path.name)
               for path in probe.iterdir() if path.name != name):
            continue
        filled = (probe / name).read_bytes()
        if filled.count(0xFF) == len(filled):
            continue
        mask = int.from_bytes(filled.translate(_WRITTEN_MASK), "little")
        clean = (base / name).read_bytes()
        if (int.from_bytes(filled, "little")
                ^ int.from_bytes(clean, "little")) & mask == 0:
            outputs.append(name)
    # Pooled allocators (e.g. PyTorch's caching allocator) place small inputs
    # and outputs in ONE captured region. Filling the whole region then breaks
    # the inputs, so the region is (rightly) not an output, yet it already
    # holds the reference answer and a candidate that writes nothing matches.
    # Probe each pointer's byte span [pointer, next pointer or region end)
    # inside such regions the same way; matching spans are poisoned too.
    for name, (size, offsets) in pointers.items():
        if name in outputs or len(offsets) < 2:
            continue
        cuts = sorted(offsets) + [size]
        for index, (start, end) in enumerate(zip(cuts, cuts[1:])):
            if end <= start:
                continue
            try:
                probe = reference(((name, start, end),), f"span-{name}-{index}")
            except RuntimeError:
                continue
            if any(sha256_file(path) != sha256_file(base / path.name)
                   for path in probe.iterdir() if path.name != name):
                continue
            filled = (probe / name).read_bytes()
            clean = (base / name).read_bytes()
            if filled[:start] != clean[:start] or filled[end:] != clean[end:]:
                continue  # the span feeds other bytes of the region: an input
            span, clean_span = filled[start:end], clean[start:end]
            if span.count(0xFF) == len(span):
                continue
            mask = int.from_bytes(span.translate(_WRITTEN_MASK), "little")
            if (int.from_bytes(span, "little")
                    ^ int.from_bytes(clean_span, "little")) & mask == 0:
                outputs.append((name, start, end))
    return tuple(outputs)


_ELEMENT_SIZES = {
    "bfloat16": 2, "float16": 2, "float32": 4, "float64": 8,
}


def numeric_values(data: bytes, dtype: str) -> list[float]:
    if dtype == "bfloat16":
        if len(data) % 2:
            raise ValueError("bfloat16 range length must be divisible by 2")
        return [
            struct.unpack("<f", struct.pack("<I", word << 16))[0]
            for (word,) in struct.iter_unpack("<H", data)
        ]
    formats = {"float16": "e", "float32": "f", "float64": "d"}
    if dtype not in formats:
        raise ValueError(f"unsupported validation dtype {dtype!r}")
    size = struct.calcsize(formats[dtype])
    if len(data) % size:
        raise ValueError(f"{dtype} range length must be divisible by {size}")
    return [
        value for (value,) in struct.iter_unpack("<" + formats[dtype], data)]


def policy_equivalent(reference: bytes, optimized: bytes, spec: dict) -> bool:
    if not isinstance(spec, dict) or not isinstance(spec.get("ranges"), list):
        raise ValueError("validation policy requires a ranges array")
    # An empty range list combined with exact_outside_ranges=false would exempt the
    # whole region from every check while still reporting "policy-aware ... pass".
    if not spec["ranges"]:
        raise ValueError("validation policy region declares no ranges")
    exact = bytearray(b"\1" * len(reference))
    for index, rule in enumerate(spec["ranges"]):
        if not isinstance(rule, dict):
            raise ValueError(
                f"validation policy range {index} must be an object")
        offset = int(rule.get("offset", -1))
        length = int(rule.get("length", -1))
        end = offset + length
        if offset < 0 or end > len(reference) or end <= offset:
            raise ValueError("validation policy range is out of bounds")
        element_size = _ELEMENT_SIZES.get(str(rule.get("dtype", "")))
        if element_size and offset % element_size:
            # A misaligned slice reinterprets bytes across element boundaries, so
            # the comparison runs on values that never existed in either buffer.
            raise ValueError(
                f"validation policy range {index} offset {offset} is not a "
                f"multiple of the {rule['dtype']} element size")
        if any(value == 0 for value in exact[offset:end]):
            raise ValueError("validation policy ranges overlap")
        exact[offset:end] = b"\0" * (end - offset)
        baseline = numeric_values(reference[offset:end], str(rule["dtype"]))
        candidate = numeric_values(optimized[offset:end], str(rule["dtype"]))
        comparison = rule.get("comparison", "allclose")
        if comparison == "cosine":
            if not all(math.isfinite(value) for value in baseline + candidate):
                return False
            dot = sum(a * b for a, b in zip(baseline, candidate))
            denominator = math.sqrt(
                sum(value * value for value in baseline)
                * sum(value * value for value in candidate))
            cosine = dot / denominator if denominator > 0 else float(
                baseline == candidate)
            if cosine < float(rule.get("minimum", 1.0)):
                return False
        elif comparison == "allclose":
            rtol = float(rule.get("rtol", 0.0))
            atol = float(rule.get("atol", 0.0))
            for baseline_value, candidate_value in zip(baseline, candidate):
                if math.isnan(baseline_value) and math.isnan(candidate_value):
                    continue
                if baseline_value == candidate_value:
                    continue
                if not (math.isfinite(baseline_value)
                        and math.isfinite(candidate_value)
                        and abs(baseline_value - candidate_value)
                        <= atol + rtol * abs(candidate_value)):
                    return False
        else:
            raise ValueError(
                f"unsupported validation comparison {comparison!r}")
    if spec.get("exact_outside_ranges", True):
        return all(
            not exact[index] or reference[index] == optimized[index]
            for index in range(len(reference)))
    return True


def semantic_compare_region_files() -> list[str]:
    """Optional pointer-backed region allowlist from capture quality hooks.

    When present, baseline/candidate equivalence is required only for these
    region files. Scratch allocator pools captured beside the dispatch are
    ignored so identical HSACO replay is not failed by nondeterministic pads.
    """
    for path in (
        CAPTURE / "compare_regions.json",
        CAPTURE / "capture_quality.json",
        CAPTURE.parent / "capture_quality.json",
    ):
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        files = payload.get("region_files") or payload.get(
            "compare_region_files") or []
        if isinstance(files, list) and files:
            return [str(name) for name in files]
    return []


def expected_output_regions() -> dict:
    """Region file name -> byte size, from the capture's own region manifest."""
    manifest = json.loads((CAPTURE / "memory_regions.json").read_text())
    regions = manifest.get("regions", [])
    if not isinstance(regions, list) or not regions:
        raise ValueError("capture memory_regions.json declares no regions")
    all_regions = {
        f"region_{int(entry['base']):x}.bin": int(entry["size"])
        for entry in regions
    }
    semantic = semantic_compare_region_files()
    if not semantic:
        return all_regions
    missing = [name for name in semantic if name not in all_regions]
    if missing:
        raise ValueError(
            "compare_regions.json names unknown capture regions: "
            + ", ".join(missing[:10]))
    return {name: all_regions[name] for name in semantic}


def compare_outputs(reference: Path, optimized: Path) -> dict:
    ref_files = sorted(path.relative_to(reference) for path in reference.rglob("*")
                       if path.is_file())
    opt_files = sorted(path.relative_to(optimized) for path in optimized.rglob("*")
                       if path.is_file())
    policy_path = CAPTURE / "validation_policy.json"
    policy_sha256 = sha256_file(policy_path) if policy_path.is_file() else ""
    policy = json.loads(policy_path.read_text()) if policy_path.is_file() else None
    if policy is not None:
        if not isinstance(policy, dict) or policy.get("schema_version") != 1:
            raise ValueError("validation policy schema_version must be 1")
        if not isinstance(policy.get("regions", {}), dict):
            raise ValueError("validation policy regions must be an object")
    policy_regions = policy.get("regions", {}) if policy is not None else {}
    semantic = semantic_compare_region_files()
    evidence = {
        "backend": "generated-persistent",
        "method": "private_capture_view_baseline_candidate",
        "comparison": (
            "policy-aware" if policy_sha256
            else ("semantic-regions" if semantic else "byte-exact")
        ),
        "validation_policy_sha256": policy_sha256,
        "semantic_region_files": list(semantic),
        "reference_output_sha256": output_identity(reference),
        "candidate_output_sha256": output_identity(optimized),
    }
    if not ref_files or not opt_files:
        return {
            **evidence,
            "status": "fail",
            "reason": "no output regions to compare",
            "regions_identical": 0,
            "regions_equivalent": 0,
            "regions_total": max(len(ref_files), len(opt_files)),
            "mismatches": [],
        }
    if ref_files != opt_files:
        return {
            **evidence,
            "status": "fail",
            "reason": "output file sets differ",
            "regions_identical": 0,
            "regions_equivalent": 0,
            "regions_total": max(len(ref_files), len(opt_files)),
            "mismatches": [
                str(path) for path in sorted(set(ref_files) ^ set(opt_files))[:20]
            ],
        }
    # A region whose device->host copy failed is simply absent from BOTH dumps, so
    # the set comparison above cannot see it. Cross-check against the capture's own
    # manifest, otherwise the very region carrying the kernel's result can be
    # dropped from the comparison and the run still reports pass.
    expected_regions = expected_output_regions()
    dumped = {rel.as_posix(): (reference / rel).stat().st_size
              for rel in ref_files}
    incomplete = sorted(
        name for name, size in expected_regions.items()
        if dumped.get(name) != size)
    # When a semantic allowlist is active, extra dumped scratch regions are OK.
    unexpected = (
        [] if semantic
        else sorted(set(dumped) - set(expected_regions))
    )
    if incomplete or unexpected:
        return {
            **evidence,
            "status": "fail",
            "reason": "dumped output regions do not match the capture manifest",
            "regions_identical": 0,
            "regions_equivalent": 0,
            "regions_total": len(expected_regions),
            "mismatches": (incomplete + unexpected)[:20],
        }
    compare_names = set(expected_regions)
    identical = 0
    mismatches = []
    for rel in ref_files:
        name = rel.as_posix()
        if name not in compare_names:
            continue
        ref_path = reference / rel
        opt_path = optimized / rel
        same_size = ref_path.stat().st_size == opt_path.stat().st_size
        equivalent = (
            same_size and sha256_file(ref_path) == sha256_file(opt_path))
        if (not equivalent and same_size
                and name in policy_regions):
            equivalent = policy_equivalent(
                ref_path.read_bytes(), opt_path.read_bytes(),
                policy_regions[name])
        if equivalent:
            identical += 1
        else:
            mismatches.append(str(rel))
    # Output files are named after the captured virtual address, so a re-capture
    # renames every region. A policy whose keys all miss would silently revert to
    # byte-exact while the evidence still advertises "policy-aware".
    stale_policy = sorted(
        set(policy_regions) - {rel.as_posix() for rel in ref_files})
    if stale_policy:
        raise ValueError(
            "validation policy names regions absent from this capture: "
            + ", ".join(stale_policy[:10]))
    total = len(compare_names)
    return {
        **evidence,
        "status": "pass" if identical == total and total > 0 else "fail",
        "regions_identical": identical,
        "regions_equivalent": identical,
        "regions_total": total,
        "mismatches": mismatches[:20],
    }


def correctness(binary: Path, timeout: int) -> dict:
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    run_root = Path(tempfile.mkdtemp(
        prefix="correctness-", dir=str(artifacts)))
    capture_before = capture_identity(CAPTURE)
    try:
        poison = output_regions(binary, run_root / "probe", timeout)
        capture = isolated_capture_view(run_root, poison)
        run(binary, ["--hip-launch", "--dump-output"], capture, timeout)
        snapshot_output(capture, run_root / "reference_output")
        run(binary, [
            "--hsaco", str(ROOT / "opt.co"),
            "--hip-launch", "--dump-output",
        ], capture, timeout)
        snapshot_output(capture, run_root / "optimized_output")
        result = compare_outputs(
            run_root / "reference_output",
            run_root / "optimized_output",
        )
        result["capture_identity_sha256"] = capture_before
        return result
    finally:
        capture_after = capture_identity(CAPTURE)
        shutil.rmtree(run_root, ignore_errors=True)
        # Only surface the identity failure when nothing else is already
        # propagating, otherwise it masks the real error (a replay crash, a
        # policy violation) and points the investigation at the capture.
        if capture_after != capture_before and sys.exc_info()[0] is None:
            raise RuntimeError(
                "capture identity changed during generated correctness")


def performance(binary: Path, iterations: int, blocks: int, warmup: int,
                timeout: int) -> dict:
    # Same isolation and identity bracket as correctness(): under capture_mode
    # symlink the capture is shared with every concurrent variant harness, so the
    # timing phase must not point the binary at it directly either.
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    run_root = Path(tempfile.mkdtemp(prefix="performance-", dir=str(artifacts)))
    capture_before = capture_identity(CAPTURE)
    try:
        capture = isolated_capture_view(run_root)
        forward_payload = run(binary, [
            "--paired-hsaco", str(ROOT / "opt.co"),
            "--paired-blocks", str(blocks),
            "--paired-warmup", str(warmup),
            "--iterations", str(iterations),
        ], capture, timeout=timeout)
        reverse_payload = run(binary, [
            "--hsaco", str(ROOT / "opt.co"),
            "--paired-hsaco", str(ROOT / "ref.co"),
            "--paired-blocks", str(blocks),
            "--paired-warmup", str(warmup),
            "--iterations", str(iterations),
        ], capture, timeout=timeout)
    finally:
        capture_after = capture_identity(CAPTURE)
        shutil.rmtree(run_root, ignore_errors=True)
        if capture_after != capture_before and sys.exc_info()[0] is None:
            raise RuntimeError(
                "capture identity changed during generated measurement")
    forward = forward_payload.get("paired")
    reverse = reverse_payload.get("paired")
    if not forward or not reverse:
        raise RuntimeError("verify_hsaco returned no reciprocal paired result")
    if forward.get("contaminated") or reverse.get("contaminated"):
        raise RuntimeError(
            "persistent measurement contained catastrophic timed outliers; "
            "discard this session and retry on a healthy GPU"
        )
    corrected = []
    for index, (fwd, rev) in enumerate(
            zip(forward["blocks"], reverse["blocks"], strict=True)):
        corrected.append({
            "index": index,
            "speedup": math.sqrt(fwd["speedup"] / rev["speedup"]),
            "slot_bias": math.sqrt(fwd["speedup"] * rev["speedup"]),
            "forward": fwd,
            "reverse": rev,
        })
    speedup = math.exp(statistics.median(
        [math.log(block["speedup"]) for block in corrected]))
    slot_bias = math.exp(statistics.median(
        [math.log(block["slot_bias"]) for block in corrected]))
    return {
        "protocol": "hip_abi_persistent_reciprocal_role_swap",
        "speedup": speedup,
        "slot_bias": slot_bias,
        "blocks": corrected,
        "forward": forward,
        "reverse": reverse,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "build/verify_hsaco")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output", type=Path, default=ROOT / "result.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--correctness-only", action="store_true")
    mode.add_argument("--perf-only", action="store_true")
    args = parser.parse_args()

    try:
        manifest = load_manifest(args.binary.resolve())
        defaults = manifest.get("defaults", {})
        iterations = (
            args.iterations if args.iterations is not None
            else int(defaults.get("iterations", 300))
        )
        blocks = (
            args.blocks if args.blocks is not None
            else int(defaults.get("blocks", 5))
        )
        warmup = (
            args.warmup if args.warmup is not None
            else int(defaults.get("warmup", 20))
        )
        if iterations <= 0 or blocks <= 0 or warmup < 0 or args.timeout <= 0:
            raise ValueError(
                "iterations, blocks and timeout must be positive; warmup must be non-negative")
        result = {
            "schema_version": 2,
            "backend": "generated-capture-harness",
            "manifest": manifest,
        }
        if not args.perf_only:
            result["correctness"] = correctness(
                args.binary.resolve(), args.timeout)
            if result["correctness"]["status"] != "pass":
                atomic_json_write(args.output, result)
                print(json.dumps(result, indent=2))
                return 1
        if not args.correctness_only:
            result["performance"] = performance(
                args.binary.resolve(), iterations, blocks, warmup, args.timeout
            )
        atomic_json_write(args.output, result)
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"verify_hsaco harness failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
'''
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def generate_pair_harness(
    capture_dir: str,
    reference_hsaco: str,
    optimized_hsaco: str,
    output_dir: str,
    capture_mode: str = "copy",
) -> str:
    """Generate a buildable project for one captured HSACO pair.

    ``copy`` is standalone. ``symlink`` avoids duplicating multi-GB captures in
    ephemeral optimization workspaces while keeping all harness source/build
    artifacts local to the workspace.
    """
    capture = Path(capture_dir).resolve()
    reference = Path(reference_hsaco).resolve()
    optimized = Path(optimized_hsaco).resolve()
    output = Path(output_dir).resolve()
    if capture_mode not in {"copy", "symlink"}:
        raise ValueError("capture_mode must be 'copy' or 'symlink'")

    missing = [name for name in _REQUIRED_CAPTURE_ENTRIES
               if not (capture / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"capture is incomplete; missing: {', '.join(missing)}")
    try:
        memory_manifest = json.loads(
            (capture / "memory_regions.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid memory_regions.json: {exc}") from exc
    regions = memory_manifest.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError(
            "capture is incomplete; memory_regions.json has no regions")
    if not reference.is_file():
        raise FileNotFoundError(f"reference HSACO not found: {reference}")
    if not optimized.is_file():
        raise FileNotFoundError(f"optimized HSACO not found: {optimized}")

    captured_hash = _sha256_file(capture / "kernel.hsaco")
    reference_hash = _sha256_file(reference)
    if reference_hash != captured_hash:
        raise ValueError(
            "reference HSACO must be byte-identical to capture/kernel.hsaco "
            "for the MVP harness")

    dispatch = json.loads((capture / "dispatch.json").read_text())
    metadata_path = capture / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    gpu_arch = str(
        metadata.get("gpu_arch")
        or metadata.get("agent_name")
        or metadata.get("isa_name")
        or "gfx90a"
    )
    if "--" in gpu_arch:
        gpu_arch = gpu_arch.rsplit("--", 1)[-1]
    gpu_arch = gpu_arch.split(":", 1)[0]

    if output.exists():
        if any(output.iterdir()):
            raise FileExistsError(f"output directory is not empty: {output}")
    else:
        output.mkdir(parents=True)

    def ignore_mutable_output(path: str, names: list[str]) -> set[str]:
        if Path(path).resolve() == capture and "output" in names:
            return {"output"}
        return set()

    if capture_mode == "copy":
        shutil.copytree(capture, output / "capture", ignore=ignore_mutable_output,
                        copy_function=_link_or_copy)
    else:
        (output / "capture").symlink_to(capture, target_is_directory=True)
    shutil.copy2(reference, output / "ref.co")
    shutil.copy2(optimized, output / "opt.co")
    for source_name, destination_name in _SOURCE_ASSETS:
        destination = output / destination_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_source_asset(source_name), destination)

    replay_source_sha256 = _sha256_file(output / "verify_hsaco.hip")
    _write_cmake(output / "CMakeLists.txt", gpu_arch, replay_source_sha256)
    _write_makefile(output / "Makefile")
    _write_runner(output / "run_harness.py")

    manifest = {
        "schema_version": 1,
        "generator": "kerncap.generate-pair-harness",
        "replay_source_sha256": replay_source_sha256,
        "runner_sha256": _sha256_file(output / "run_harness.py"),
        "harness_source_sha256": _harness_source_identity(),
        "capture_mode": capture_mode,
        "capture_identity_sha256": _capture_identity(capture),
        "captured_baseline_sha256": captured_hash,
        "reference_sha256": reference_hash,
        "optimized_sha256": _sha256_file(optimized),
        "kernel_symbol": (
            dispatch.get("mangled_name")
            or dispatch.get("kernel_name")
            or "unknown"
        ),
        "gpu_arch": gpu_arch,
        "grid": dispatch.get("grid"),
        "block": dispatch.get("block"),
        "kernarg_size": dispatch.get("kernarg_size"),
        "group_segment_size": dispatch.get("group_segment_size"),
        "defaults": {
            "iterations": 300,
            "blocks": 5,
            "warmup": 20,
            "estimator": "trimmed_mean_5pct",
        },
    }
    (output / "harness_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    return str(output)


def _link_or_copy(src, dst, *, follow_symlinks=True):
    """Hard-link immutable capture payloads; copy when linking is impossible."""
    import os as _os
    try:
        _os.link(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)
