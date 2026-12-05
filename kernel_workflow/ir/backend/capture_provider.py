#!/usr/bin/env python3
"""Prepare immutable real-capture evidence for an IR optimization workspace.

The provider either adopts an existing capture or creates one with kerncap. It
validates replay assets before atomically binding the capture to ``meta.json``.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from typing import Sequence


def _link_or_copy(src, dst, *, follow_symlinks=True):
    """Hard-link immutable capture payloads; copy when linking is impossible."""
    import os as _os
    try:
        _os.link(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)


REQUIRED_FILES = (
    "dispatch.json",
    "kernarg.bin",
    "kernel.hsaco",
    "memory_regions.json",
)
CAPTURE_QUALITY_HOOKS = {
    # Pointer argument 3 is b_scale. An all-zero dequant scale makes the
    # correctness oracle vacuous even when other (large) captured tensors are
    # nonzero.
    "fused_moe_kernel_gptq_awq": {
        # b_zp is constexpr-null and therefore absent from the packed pointer
        # slots; slots 4..7 are topk/sorted/expert/count.
        "required_nonzero_argument_indices": (0, 1, 3, 4, 5, 6, 7),
        "output_argument_indices": (2,),
    },
    # Triton FP8 block-scale GEMM: a, b, c, a_scale, b_scale.
    # Scratch/allocator regions outside these pointer slots are nondeterministic
    # across identical HSACO runs and must not gate baseline correctness.
    "_gemm_a8w8_blockscale_kernel": {
        "required_nonzero_argument_indices": (0, 1, 2, 3, 4),
        "output_argument_indices": (2,),
    },
}


def code_object_semantic_sha256(path: str | os.PathLike[str]) -> str:
    """Hash runtime-relevant ELF metadata/sections, ignoring debug variance.

    Triton can emit byte-different HSACOs for the same specialization when the
    compile context changes only DWARF line records. ELF identity, runtime
    header fields, program-header layout, and allocated sections distinguish
    actual specialization changes. File offsets are intentionally omitted
    because debug-only data can move them. Malformed/non-ELF inputs use a raw
    hash so validation remains fail-closed.
    """
    payload = Path(path).read_bytes()
    raw_sha = hashlib.sha256(payload).hexdigest()
    try:
        if payload[:6] != b"\x7fELF\x02\x01":
            return raw_sha
        header = struct.unpack_from("<16sHHIQQQIHHHHHH", payload, 0)
        ident = header[0]
        elf_type, machine, version = map(int, header[1:4])
        entry = int(header[4])
        program_offset = int(header[5])
        section_offset = int(header[6])
        flags = int(header[7])
        header_size = int(header[8])
        program_size = int(header[9])
        program_count = int(header[10])
        section_size = int(header[11])
        section_count = int(header[12])
        names_index = int(header[13])
        if (header_size < 64 or section_size < 64
                or not (0 < section_count <= 65535)
                or not (0 <= program_count < 65535)):
            return raw_sha
        if program_count:
            program_end = program_offset + program_size * program_count
            if (program_size < 56 or program_offset < header_size
                    or program_end > len(payload)):
                return raw_sha
        table_end = section_offset + section_size * section_count
        if section_offset <= 0 or table_end > len(payload):
            return raw_sha

        programs = []
        for index in range(program_count):
            offset = program_offset + index * program_size
            fields = struct.unpack_from("<IIQQQQQQ", payload, offset)
            file_offset, file_size = int(fields[2]), int(fields[5])
            if file_offset + file_size > len(payload):
                return raw_sha
            programs.append(fields)

        sections = []
        for index in range(section_count):
            offset = section_offset + index * section_size
            sections.append(
                struct.unpack_from("<IIQQQQIIQQ", payload, offset))
        if not (0 <= names_index < len(sections)):
            return raw_sha
        names_header = sections[names_index]
        names_offset, names_size = int(names_header[4]), int(names_header[5])
        if names_offset + names_size > len(payload):
            return raw_sha
        names = payload[names_offset:names_offset + names_size]

        digest = hashlib.sha256(b"geak-hsaco-runtime-elf-v2\0")
        digest.update(ident)
        digest.update(struct.pack(
            "<HHIQI", elf_type, machine, version, entry, flags))
        digest.update(struct.pack("<H", program_count))
        for fields in programs:
            program_type, program_flags = int(fields[0]), int(fields[1])
            vaddr, paddr = int(fields[3]), int(fields[4])
            file_size, memory_size, alignment = map(int, fields[5:8])
            digest.update(struct.pack(
                "<IIQQQQQ",
                program_type, program_flags, vaddr, paddr,
                file_size, memory_size, alignment,
            ))
        allocated = 0
        for fields in sections:
            name_offset, section_type, flags = (
                int(fields[0]), int(fields[1]), int(fields[2]))
            if not flags & 0x2:  # SHF_ALLOC
                continue
            data_offset, data_size = int(fields[4]), int(fields[5])
            alignment, entry_size = int(fields[8]), int(fields[9])
            if name_offset >= len(names):
                return raw_sha
            name_end = names.find(b"\0", name_offset)
            if name_end < 0:
                return raw_sha
            name = names[name_offset:name_end]
            # SHT_NOBITS occupies memory but has no bytes in the object.
            data = b"" if section_type == 8 else payload[
                data_offset:data_offset + data_size]
            if section_type != 8 and len(data) != data_size:
                return raw_sha
            digest.update(struct.pack(
                "<IQQQ", section_type, flags, alignment, entry_size))
            digest.update(struct.pack("<Q", data_size))
            digest.update(name + b"\0" + data)
            allocated += 1
        return digest.hexdigest() if allocated else raw_sha
    except (IndexError, struct.error, ValueError):
        return raw_sha


class CaptureProviderError(RuntimeError):
    """A fail-closed capture preparation error."""


def _asset_dir(path: Path) -> Path:
    """Accept either a raw capture or a kerncap reproducer containing capture/."""
    path = path.expanduser().resolve()
    nested = path / "capture"
    if (nested / "dispatch.json").is_file():
        return nested
    return path


def validate_capture(path: str | os.PathLike[str]) -> Path:
    """Return the canonical asset directory after strict offline validation."""
    capture = _asset_dir(Path(path))
    if not capture.is_dir():
        raise CaptureProviderError(f"capture directory not found: {capture}")
    for name in REQUIRED_FILES:
        asset = capture / name
        if not asset.is_file():
            raise CaptureProviderError(f"capture missing required asset: {name}")
        if asset.stat().st_size == 0:
            raise CaptureProviderError(f"capture asset is empty: {name}")
    if not (capture / "memory").is_dir():
        raise CaptureProviderError("capture missing required asset: memory/")

    try:
        dispatch = json.loads((capture / "dispatch.json").read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CaptureProviderError(f"invalid dispatch.json: {exc}") from exc
    if not isinstance(dispatch, dict) or not dispatch:
        raise CaptureProviderError("invalid dispatch.json: expected a nonempty object")

    try:
        manifest = json.loads((capture / "memory_regions.json").read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CaptureProviderError(f"invalid memory_regions.json: {exc}") from exc
    regions = manifest.get("regions") if isinstance(manifest, dict) else None
    if not isinstance(regions, list) or not regions:
        raise CaptureProviderError("memory_regions.json has no regions")
    for index, region in enumerate(regions):
        if not isinstance(region, dict):
            raise CaptureProviderError(f"memory region {index} is not an object")
        size = region.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise CaptureProviderError(
                f"memory region {index} has invalid non-positive size")
        try:
            blob_name = f"region_{int(region['base']):x}.bin"
        except (KeyError, TypeError, ValueError) as exc:
            raise CaptureProviderError(
                f"memory region {index} has invalid base") from exc
        blob = capture / "memory" / blob_name
        if not blob.is_file() or blob.stat().st_size != size:
            raise CaptureProviderError(
                f"memory region {index} blob is missing or size-mismatched")
    return capture


def capture_quality(path: str | os.PathLike[str], expected_kernel: str = "") -> dict:
    """Perform deterministic offline quality checks before lineage binding."""
    capture = validate_capture(path)
    dispatch = json.loads((capture / "dispatch.json").read_text())
    symbol = str(
        dispatch.get("mangled_name")
        or dispatch.get("kernel_name")
        or dispatch.get("symbol")
        or ""
    )
    if not symbol:
        raise CaptureProviderError("capture dispatch has no kernel symbol")
    if expected_kernel and expected_kernel not in symbol:
        raise CaptureProviderError(
            f"capture kernel symbol {symbol!r} does not match {expected_kernel!r}")
    regions = json.loads(
        (capture / "memory_regions.json").read_text())["regions"]
    def has_nonzero(path: Path) -> bool:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                if any(chunk):
                    return True
        return False

    nonzero_regions = []
    for index, _region in enumerate(regions):
        blob = capture / "memory" / f"region_{int(_region['base']):x}.bin"
        if has_nonzero(blob):
            nonzero_regions.append(index)
    if not nonzero_regions:
        raise CaptureProviderError(
            "capture is degenerate: every captured memory region is all-zero")
    hook = next(
        (
            value for name, value in CAPTURE_QUALITY_HOOKS.items()
            if name in (expected_kernel or symbol)
        ),
        {},
    )
    argument_regions: dict[str, int] = {}
    argument_offsets: dict[str, int] = {}
    if hook:
        kernarg = (capture / "kernarg.bin").read_bytes()
        for argument_index in set(
                hook.get("required_nonzero_argument_indices", ())
                + hook.get("output_argument_indices", ())):
            offset = int(argument_index) * 8
            if offset + 8 > len(kernarg):
                raise CaptureProviderError(
                    f"capture kernarg is too short for argument {argument_index}")
            pointer = struct.unpack_from("<Q", kernarg, offset)[0]
            matches = [
                (int(region["size"]), index)
                for index, region in enumerate(regions)
                if int(region["base"]) <= pointer
                < int(region["base"]) + int(region["size"])
            ]
            match = min(matches)[1] if matches else None
            if match is None:
                raise CaptureProviderError(
                    f"capture argument {argument_index} pointer is not backed "
                    "by a captured memory region")
            argument_regions[str(argument_index)] = match
            argument_offsets[str(argument_index)] = (
                pointer - int(regions[match]["base"]))
        for argument_index in hook.get(
                "required_nonzero_argument_indices", ()):
            region_index = argument_regions[str(argument_index)]
            region = regions[region_index]
            blob = (
                capture / "memory"
                / f"region_{int(region['base']):x}.bin"
            )
            offset = argument_offsets[str(argument_index)]
            with blob.open("rb") as stream:
                stream.seek(offset)
                argument_prefix = stream.read(min(
                    1024 * 1024, int(region["size"]) - offset))
            if not any(argument_prefix):
                raise CaptureProviderError(
                    f"capture semantic quality failed: argument "
                    f"{argument_index} is all-zero")
    hsaco_sha = hashlib.sha256((capture / "kernel.hsaco").read_bytes()).hexdigest()
    output_argument_indices = [
        int(index) for index in hook.get("output_argument_indices", ())]
    required_nonzero = [
        int(index)
        for index in hook.get("required_nonzero_argument_indices", ())]
    # Restrict generated-persistent compare to pointer-backed OUTPUT regions.
    # Inputs stay in required_nonzero for capture quality only: comparing full
    # input allocations (often shared allocator pools) is not needed for the
    # correctness gate and can false-fail when pads differ. Scratch pools
    # outside these slots remain excluded.
    compare_source = (
        list(output_argument_indices)
        if output_argument_indices
        else list(required_nonzero)
    )
    compare_region_indices = sorted({
        int(argument_regions[str(index)])
        for index in compare_source
        if str(index) in argument_regions
    })
    compare_region_files = [
        f"region_{int(regions[index]['base']):x}.bin"
        for index in compare_region_indices
    ]
    quality = {
        "status": "qualified",
        "kernel_symbol": symbol,
        "kernel_hsaco_sha256": hsaco_sha,
        "region_count": len(regions),
        "nonzero_region_indices": nonzero_regions,
        "argument_regions": argument_regions,
        "argument_offsets": argument_offsets,
        "quality_hook": (
            next(
                (
                    name for name in CAPTURE_QUALITY_HOOKS
                    if name in (expected_kernel or symbol)
                ),
                expected_kernel if hook else "",
            )
        ),
        "output_argument_indices": output_argument_indices,
        "required_nonzero_argument_indices": required_nonzero,
        "compare_region_indices": compare_region_indices,
        "compare_region_files": compare_region_files,
        "output_write_coverage": "required_at_baseline_correctness_gate",
    }
    if compare_region_files:
        compare_path = capture / "compare_regions.json"
        compare_path.write_text(
            json.dumps({
                "schema_version": 1,
                "region_files": compare_region_files,
                "output_argument_indices": output_argument_indices,
                "quality_hook": quality["quality_hook"],
            }, indent=2, sort_keys=True)
            + "\n"
        )
    return quality


def capture_identity(path: str | os.PathLike[str]) -> str:
    """Match geak_asm_harness capture identity exactly."""
    capture = validate_capture(path)
    digest = hashlib.sha256()
    for item in sorted(entry for entry in capture.rglob("*") if entry.is_file()):
        relative = item.relative_to(capture).as_posix()
        if relative == "output" or relative.startswith("output/"):
            continue
        stat_result = item.stat()
        digest.update(f"{relative}\0{stat_result.st_size}\n".encode())
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _copy_to_durable(source: Path, destination: Path) -> Path:
    """Atomically materialize a durable capture without replacing evidence."""
    destination = destination.expanduser().resolve()
    source_identity = capture_identity(source)
    if destination.exists():
        existing = validate_capture(destination)
        if capture_identity(existing) != source_identity:
            raise CaptureProviderError(
                f"durable destination contains different evidence: {destination}")
        return existing

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{destination.name}.tmp-", dir=str(destination.parent)))
    try:
        copied = staging / "capture"
        shutil.copytree(
            source, copied,
            ignore=lambda path, names: (
                {"output"} if Path(path).resolve() == source and "output" in names
                else set()),
            copy_function=_link_or_copy)
        if capture_identity(copied) != source_identity:
            raise CaptureProviderError("capture identity changed while copying")
        try:
            os.replace(copied, destination)
        except OSError as exc:
            if (destination.exists()
                    and capture_identity(destination) == source_identity):
                return validate_capture(destination)
            raise CaptureProviderError(
                f"could not publish durable capture {destination}: {exc}") from exc
        return validate_capture(destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _run_kerncap(
    destination: Path,
    *,
    kernel: str,
    command: Sequence[str],
    language: str | None,
    dispatch: int,
    timeout: int,
    triton_cache: Path | None = None,
) -> Path:
    if not kernel:
        raise CaptureProviderError("kerncap mode requires --kernel")
    if not command:
        raise CaptureProviderError("kerncap mode requires a workload command")
    destination = destination.expanduser().resolve()
    if destination.exists():
        raise CaptureProviderError(
            f"kerncap destination exists; refusing to overwrite: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Capture on local tmpfs first. Writing region blobs directly onto NFS
    # can publish memory_regions.json with empty memory/ (12/12 logged, 0 files).
    local = Path(tempfile.mkdtemp(prefix="kerncap-capture-"))
    try:
        try:
            from kerncap.capturer import run_capture
        except ImportError as exc:
            raise CaptureProviderError(
                "kerncap mode requires the kerncap Python package") from exc
        # kerncap hands os.environ to the workload, so a scoped TRITON_CACHE_DIR
        # makes the workload's JIT artifacts observable without leaking it.
        previous_cache = os.environ.get("TRITON_CACHE_DIR")
        if triton_cache is not None:
            os.environ["TRITON_CACHE_DIR"] = str(triton_cache)
        try:
            produced = run_capture(
                kernel_name=kernel, cmd=list(command), output_dir=str(local),
                dispatch=dispatch, timeout=timeout, language=language)
        except Exception as exc:  # kerncap exposes several runtime error types
            raise CaptureProviderError(f"kerncap capture failed: {exc}") from exc
        finally:
            if triton_cache is not None:
                if previous_cache is None:
                    os.environ.pop("TRITON_CACHE_DIR", None)
                else:
                    os.environ["TRITON_CACHE_DIR"] = previous_cache
        capture = validate_capture(produced or local)
        return _copy_to_durable(capture, destination)
    finally:
        shutil.rmtree(local, ignore_errors=True)


@contextlib.contextmanager
def _meta_lock(work: Path):
    # The whole read-modify-write is serialized: os.replace alone is atomic per
    # writer, but two concurrent preparers would both read the pre-update file
    # and the second replace would silently drop the first one's fields.
    with (work / ".meta.json.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _atomic_update_meta(
        work: Path, capture: Path, identity: str, quality: dict) -> None:
    meta_path = work / "meta.json"
    if not meta_path.is_file():
        raise CaptureProviderError(f"workspace meta.json not found: {meta_path}")
    with _meta_lock(work):
        _update_meta_locked(work, meta_path, capture, identity, quality)


# Must equal geak_ir_preprocess._TTGIR_RELOWER_OPTIONS; that module needs the
# ASM backend on sys.path, which ir_prepare_capture.sh does not provide.
_TTGIR_RELOWER_OPTIONS = (
    "num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim", "kpack",
)

# Backend options that steer lowering AFTER the TTGIR tier but are not ints
# (or are ints outside the historical tuple). ``schedule_hint`` is the sharp
# case: a fused-MoE launcher passing "memory-bound-attention" compiled to a
# different (and 21% faster) binary than the same TTGIR re-lowered without it.
_TTGIR_RELOWER_EXTRA = (
    ("schedule_hint", str), ("enable_fp_fusion", bool),
    ("allow_flush_denorm", bool), ("num_ctas", int),
    ("launch_cooperative_grid", bool),
)


def relower_extra_options(source) -> dict:
    """Typed extra relower options from a metadata object or dict."""
    out = {}
    for name, kind in _TTGIR_RELOWER_EXTRA:
        value = (source.get(name) if isinstance(source, dict)
                 else getattr(source, name, None))
        if kind is bool and isinstance(value, bool):
            out[name] = value
        elif kind is int and isinstance(value, int) and not isinstance(value, bool):
            out[name] = int(value)
        elif kind is str and isinstance(value, str):
            out[name] = value
    return out


def _read_meta(work: Path) -> dict:
    try:
        meta = json.loads((work / "meta.json").read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CaptureProviderError(f"invalid workspace meta.json: {exc}") from exc
    if not isinstance(meta, dict):
        raise CaptureProviderError("invalid workspace meta.json: expected an object")
    return meta


def _compiled_capture_kernel(work: Path, kernel: str) -> str:
    """Kernel to capture for a Triton workspace.

    The workspace IR is the kernel ``warmup()`` compiled. Source rounds rename and
    wrap kernels, so a configured name that no longer matches it (kerncap matches
    by substring either way) would capture some other dispatch, or none.
    """
    compiled = str(_read_meta(work).get("kernel") or "")
    if not compiled or (kernel and (kernel in compiled or compiled in kernel)):
        return kernel
    return compiled


def _is_triton_ttgir_workspace(work: Path) -> bool:
    try:
        meta = _read_meta(work)
    except CaptureProviderError:
        return False
    return meta.get("lang") == "triton" and meta.get("ir_tier") == "ttgir"


def _write_atomic(path: Path, payload: bytes, mode: int = 0o644) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _triton_cache_matches(cache: Path, semantic_sha: str) -> list[dict]:
    """Triton cache entries whose HSACO is the captured executable."""
    matches = []
    for hsaco in sorted(cache.rglob("*.hsaco")):
        name = hsaco.stem
        metadata_path = hsaco.with_name(f"{name}.json")
        ttgir = hsaco.with_name(f"{name}.ttgir")
        if not (metadata_path.is_file() and ttgir.is_file()):
            continue
        if code_object_semantic_sha256(hsaco) != semantic_sha:
            continue
        try:
            metadata = json.loads(metadata_path.read_text())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(metadata, dict):
            continue
        amdgcn = hsaco.with_name(f"{name}.amdgcn")
        matches.append({
            "name": str(metadata.get("name") or name),
            "hsaco": hsaco.read_bytes(),
            "ttgir": ttgir.read_bytes(),
            "amdgcn": amdgcn.read_bytes() if amdgcn.is_file() else b"",
            "metadata": metadata,
        })
    return matches


def align_triton_specialization(
        work: str | os.PathLike[str], capture: str | os.PathLike[str],
        triton_cache: str | os.PathLike[str]) -> dict:
    """Rebase an unedited Triton IR workspace onto the captured specialization.

    ``ref.co`` comes from the source's ``warmup()``, which an agent may have
    written with a different specialization than the runtime launcher. The
    capture is what the workload actually dispatched, so when the workload's
    Triton cache holds that exact executable its TTGIR/HSACO/options become the
    workspace baseline. Edited workspaces and ambiguous or missing matches are
    left untouched, and the harness still rejects any remaining mismatch.
    """
    workspace = Path(work).expanduser().resolve()
    capture_dir = validate_capture(capture)
    cache = Path(triton_cache)
    ref_co = workspace / "ref.co"
    capture_sha = code_object_semantic_sha256(capture_dir / "kernel.hsaco")
    with _meta_lock(workspace):
        if not ref_co.is_file():
            return {"status": "no_reference"}
        previous_sha = code_object_semantic_sha256(ref_co)
        if previous_sha == capture_sha:
            return {"status": "aligned", "ref_co_semantic_sha256": capture_sha}
        kernel_ir = workspace / "kernel.ir"
        ref_ir = workspace / "ref.ir"
        if (not kernel_ir.is_file() or not ref_ir.is_file()
                or kernel_ir.read_bytes() != ref_ir.read_bytes()):
            return {"status": "kernel_ir_edited",
                    "ref_co_semantic_sha256": previous_sha,
                    "capture_semantic_sha256": capture_sha}
        matches = _triton_cache_matches(cache, capture_sha) if cache.is_dir() else []
        if len({match["ttgir"] for match in matches}) != 1:
            return {"status": "no_cache_match" if not matches else "ambiguous_cache_match",
                    "ref_co_semantic_sha256": previous_sha,
                    "capture_semantic_sha256": capture_sha,
                    "cache_matches": len(matches)}
        match = matches[0]
        metadata = match["metadata"]
        target = metadata.get("target") if isinstance(metadata.get("target"), dict) else {}
        meta = _read_meta(workspace)
        for name in ("kernel.ir", "ref.ir", "ref.ttgir"):
            _write_atomic(workspace / name, match["ttgir"])
        _write_atomic(workspace / "ref.s", match["amdgcn"])
        _write_atomic(workspace / "ref.co", match["hsaco"])
        options = {
            name: int(metadata[name]) for name in _TTGIR_RELOWER_OPTIONS
            if isinstance(metadata.get(name), int)
            and not isinstance(metadata.get(name), bool)
        }
        options.update(relower_extra_options(metadata))
        meta["kernel"] = match["name"]
        meta["triton_options"] = options
        for name in ("num_warps", "num_stages"):
            if name in options:
                meta[name] = options[name]
        warp_size = metadata.get("warp_size", target.get("warp_size"))
        if isinstance(warp_size, int) and not isinstance(warp_size, bool):
            meta["warp_size"] = warp_size
        if target.get("arch"):
            meta["arch"] = str(target["arch"])
        meta["specialization_source"] = "kerncap_triton_cache"
        meta["specialization_replaced_ref_co_semantic_sha256"] = previous_sha
        _write_atomic(
            workspace / "meta.json",
            (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode())
    return {"status": "realigned", "kernel": match["name"],
            "previous_ref_co_semantic_sha256": previous_sha,
            "ref_co_semantic_sha256": capture_sha, "triton_options": options}


_HIP_ISA_SECTIONS = (".text", ".rodata", ".note")


def elf_sections(payload: bytes) -> dict[str, bytes]:
    """Name -> bytes of every SHT_PROGBITS/NOTE section in an ELF64 LE file."""
    if payload[:6] != b"\x7fELF\x02\x01":
        raise ValueError("not an ELF64 little-endian object")
    shoff = struct.unpack_from("<Q", payload, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", payload, 0x3A)
    headers = []
    for index in range(shnum):
        base = shoff + index * shentsize
        name, kind, _flags, _addr, offset, size = struct.unpack_from(
            "<IIQQQQ", payload, base)
        headers.append((name, kind, offset, size))
    strtab = headers[shstrndx]
    names = payload[strtab[2]:strtab[2] + strtab[3]]
    out = {}
    for name, kind, offset, size in headers:
        label = names[name:names.index(b"\0", name)].decode("ascii", "replace")
        out[label] = b"" if kind == 8 else payload[offset:offset + size]
    return out


def hip_isa_equal(left: str | os.PathLike[str], right: str | os.PathLike[str]) -> bool:
    """Same executable ISA + kernel descriptors + metadata note.

    hipcc embeds a per-compile ``__hip_cuid_<hash>`` symbol, so two builds of
    the same TU differ in ``.dynsym``/``.dynstr`` even when every executable
    byte is identical.
    """
    a = elf_sections(Path(left).read_bytes())
    b = elf_sections(Path(right).read_bytes())
    return all(a.get(name) == b.get(name) for name in _HIP_ISA_SECTIONS) and (
        a.get(".text") is not None)


def _is_hip_workspace(work: Path) -> bool:
    """HIP and FlyDSL workspaces rebuild through a different (but ISA-exact)
    route than the captured binary, so they share ISA-section alignment."""
    try:
        return _read_meta(work).get("lang") in ("hip", "flydsl")
    except CaptureProviderError:
        return False


def _function_line_span(path: Path, symbol: str) -> list[int] | None:
    """1-based [define, closing brace] lines of ``symbol`` in textual LLVM IR."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None
    needle = f"@{symbol}("
    for index, line in enumerate(lines):
        if line.startswith("define ") and needle in line:
            for end in range(index + 1, len(lines)):
                if lines[end] == "}":
                    return [index + 1, end + 1]
            return None
    return None


def align_hip_code_object(
        work: str | os.PathLike[str], capture: str | os.PathLike[str]) -> dict:
    """Rebase an unedited HIP IR workspace onto the captured code object.

    ``ref.co`` is ``llc`` applied to the task build's device IR. When its ISA
    sections equal the captured HSACO's, the capture *is* the baseline binary
    and becomes ``ref.co`` (removing the cuid-only semantic hash difference).
    The dispatched mangled kernel replaces a configured demangled prefix.
    Edited workspaces or real ISA differences are left untouched (the harness
    still rejects them).
    """
    workspace = Path(work).expanduser().resolve()
    capture_dir = validate_capture(capture)
    hsaco = capture_dir / "kernel.hsaco"
    capture_sha = code_object_semantic_sha256(hsaco)
    try:
        dispatch = json.loads((capture_dir / "dispatch.json").read_text())
    except (OSError, json.JSONDecodeError):
        dispatch = {}
    mangled = str(dispatch.get("mangled_name") or "")
    with _meta_lock(workspace):
        ref_co = workspace / "ref.co"
        if not ref_co.is_file():
            return {"status": "no_reference"}
        previous_sha = code_object_semantic_sha256(ref_co)
        meta = _read_meta(workspace)
        changed = False
        if mangled and meta.get("kernel") != mangled:
            meta["configured_kernel"] = meta.get("kernel")
            meta["kernel"] = mangled
            changed = True
        if mangled and meta.get("lang") == "hip":
            span = _function_line_span(workspace / "kernel.ir", mangled)
            if span and meta.get("kernel_ir_lines") != span:
                meta["kernel_ir_lines"] = span
                changed = True
        status = "aligned" if previous_sha == capture_sha else ""
        if not status:
            kernel_ir = workspace / "kernel.ir"
            ref_ir = workspace / "ref.ir"
            if (not kernel_ir.is_file() or not ref_ir.is_file()
                    or kernel_ir.read_bytes() != ref_ir.read_bytes()):
                status = "kernel_ir_edited"
            elif not hip_isa_equal(ref_co, hsaco):
                status = "isa_mismatch"
            else:
                _write_atomic(workspace / "ref.llc.co", ref_co.read_bytes())
                _write_atomic(ref_co, hsaco.read_bytes())
                ref_s = workspace / "ref.s"
                if ref_s.is_file():
                    sidecar = {
                        "asm": "ref.s", "isa_equal": True,
                        "asm_sha256": hashlib.sha256(ref_s.read_bytes()).hexdigest(),
                        "co_sha256": hashlib.sha256(ref_co.read_bytes()).hexdigest(),
                    }
                    _write_atomic(workspace / "ref.co.asm.json", (
                        json.dumps(sidecar, indent=2, sort_keys=True) + "\n").encode())
                meta["specialization_source"] = "kerncap_hip_isa_equal"
                meta["specialization_replaced_ref_co_semantic_sha256"] = previous_sha
                changed = True
                status = "realigned"
        if changed:
            _write_atomic(
                workspace / "meta.json",
                (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode())
    result = {"status": status, "previous_ref_co_semantic_sha256": previous_sha,
              "ref_co_semantic_sha256": capture_sha if status in (
                  "aligned", "realigned") else previous_sha,
              "capture_semantic_sha256": capture_sha}
    if mangled:
        result["kernel"] = mangled
    return result


def _update_meta_locked(
        work: Path, meta_path: Path, capture: Path, identity: str,
        quality: dict) -> None:
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CaptureProviderError(f"invalid workspace meta.json: {exc}") from exc
    if not isinstance(meta, dict):
        raise CaptureProviderError("invalid workspace meta.json: expected an object")

    meta["capture"] = str(capture.resolve())
    meta["capture_identity_sha256"] = identity
    meta["capture_identity"] = {
        "algorithm": "sha256",
        "scope": "full-content",
        "sha256": identity,
    }
    # ``oracle`` identifies the source of the reference dispatch. The replay
    # implementation is a separate concern and is recorded explicitly so
    # orchestration never conflates kerncap evidence with its validator.
    meta["oracle"] = "kerncap"
    meta["correctness_backend"] = "generated-persistent"
    meta["capture_quality"] = quality

    fd, temporary = tempfile.mkstemp(
        prefix=".meta.json.tmp-", dir=str(work), text=True)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(meta, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # mkstemp creates 0600, and os.replace carries the mode onto meta.json.
        # A root-container preparer would then leave the file unreadable to the
        # non-root host processes that consume it.
        os.chmod(temporary, 0o644)
        os.replace(temporary, meta_path)
        # Durably link the new inode into the directory: without this the rename
        # can be lost on a crash while the capture it describes survives.
        directory = os.open(str(work), os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def prepare_capture(
    work: str | os.PathLike[str],
    *,
    mode: str,
    existing: str | os.PathLike[str] | None = None,
    destination: str | os.PathLike[str] | None = None,
    kernel: str | None = None,
    command: Sequence[str] = (),
    language: str | None = None,
    dispatch: int = -1,
    timeout: int = 300,
) -> dict:
    """Prepare capture evidence and atomically bind it to an IR workspace."""
    workspace = Path(work).expanduser().resolve()
    if not workspace.is_dir():
        raise CaptureProviderError(f"workspace not found: {workspace}")
    alignment = None
    triton_cache = None
    try:
        if mode == "existing":
            if existing is None:
                raise CaptureProviderError("existing mode requires --capture")
            capture = validate_capture(existing)
            if destination is not None:
                capture = _copy_to_durable(capture, Path(destination))
        elif mode == "kerncap":
            if destination is None:
                raise CaptureProviderError(
                    "kerncap mode requires --destination for durable evidence")
            if _is_triton_ttgir_workspace(workspace):
                triton_cache = Path(tempfile.mkdtemp(prefix="kerncap-triton-cache-"))
                configured_kernel = kernel or ""
                kernel = _compiled_capture_kernel(workspace, configured_kernel)
            capture = _run_kerncap(
                Path(destination), kernel=kernel or "", command=command,
                language=language, dispatch=dispatch, timeout=timeout,
                triton_cache=triton_cache)
        else:
            raise CaptureProviderError(f"unsupported capture mode: {mode}")

        quality = capture_quality(capture, kernel or "")
        if triton_cache is not None and kernel != configured_kernel:
            # Consumers check captures against the configured VariantKey name.
            quality["kernel_binding"] = {
                "configured": configured_kernel,
                "compiled": kernel or "",
                "source": "workspace_meta",
            }
        identity = capture_identity(capture)
        if triton_cache is not None:
            alignment = align_triton_specialization(workspace, capture, triton_cache)
        elif _is_hip_workspace(workspace):
            alignment = align_hip_code_object(workspace, capture)
    finally:
        if triton_cache is not None:
            shutil.rmtree(triton_cache, ignore_errors=True)
    quality_path = workspace / "capture_quality.json"
    quality_path.write_text(json.dumps(quality, indent=2, sort_keys=True) + "\n")
    _atomic_update_meta(workspace, capture, identity, quality)
    result = {
        "capture": str(capture),
        "capture_identity_sha256": identity,
        "oracle": "kerncap",
        "correctness_backend": "generated-persistent",
        "capture_quality": quality,
        "capture_quality_report": str(quality_path),
    }
    if alignment is not None:
        result["specialization_alignment"] = alignment
    if mode == "kerncap":
        result["capture_kernel"] = kernel or ""
        if triton_cache is not None and kernel != configured_kernel:
            result["configured_kernel"] = configured_kernel
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="capture_provider")
    parser.add_argument("--work", required=True)
    parser.add_argument("--mode", required=True, choices=("existing", "kerncap"))
    parser.add_argument("--capture", help="existing capture or reproducer directory")
    parser.add_argument("--destination", help="durable capture destination")
    parser.add_argument("--kernel", help="kernel name/substring for kerncap")
    parser.add_argument("--language", choices=("hip", "triton"))
    parser.add_argument("--dispatch", type=int, default=-1)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--command", help="kerncap workload command string (prefer args after --)")
    parser.add_argument("workload", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    workload = list(args.workload)
    if workload[:1] == ["--"]:
        workload = workload[1:]
    if args.command:
        if workload:
            print("capture provider: use either --command or arguments after --",
                  file=sys.stderr)
            return 2
        workload = shlex.split(args.command)
    try:
        result = prepare_capture(
            args.work, mode=args.mode, existing=args.capture,
            destination=args.destination, kernel=args.kernel, command=workload,
            language=args.language, dispatch=args.dispatch, timeout=args.timeout)
    except (CaptureProviderError, OSError, ValueError) as exc:
        print(f"capture provider: FAIL: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
