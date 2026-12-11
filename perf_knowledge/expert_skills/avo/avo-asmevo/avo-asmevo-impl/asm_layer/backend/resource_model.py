"""Conservative joint resource/occupancy model for ASM rebuild steering.

The model reports actionable thresholds only for gfx942. Unknown architectures
still get raw resource facts but no guessed occupancy recommendation.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any

try:
    from regen.regenerate import regenerate as _regenerate
except Exception as exc:  # patch-only harness operation must remain importable
    _regenerate = None
    _REGEN_IMPORT_ERROR = exc
else:
    _REGEN_IMPORT_ERROR = None

_DECL = {
    "next_free_vgpr": re.compile(r"\.amdhsa_next_free_vgpr\s+(\d+)"),
    "metadata_vgpr": re.compile(r"\.vgpr_count:\s*(\d+)"),
    "next_free_sgpr": re.compile(r"\.amdhsa_next_free_sgpr\s+(\d+)"),
    "metadata_sgpr": re.compile(r"\.sgpr_count:\s*(\d+)"),
    "lds_bytes": re.compile(r"\.amdhsa_group_segment_fixed_size\s+(\d+)"),
    "scratch_bytes_per_workitem": re.compile(
        r"\.amdhsa_private_segment_fixed_size\s+(\d+)"),
    "required_workgroup_size": re.compile(
        r"\.reqd_work_group_size:\s*\[(\d+),\s*(\d+),\s*(\d+)\]"),
}

_GFX942 = {
    "simds_per_cu": 4,
    "max_waves_per_simd": 8,
    "vgprs_per_simd_per_wave_slot": 512,
    # CDNA3/gfx942 occupancy allocation granule (distinct from the 4-register
    # accum_offset alignment used by the assembler).
    "vgpr_alloc_granule": 16,
    "sgprs_per_simd": 800,
    "sgpr_alloc_granule": 16,
    "lds_bytes_per_cu": 65536,
    "lds_alloc_granule": 512,
    "wavefront_size": 64,
}


def _first_int(pattern: re.Pattern[str], text: str, default: int = 0) -> int:
    match = pattern.search(text)
    return int(match.group(1)) if match else default


def _align_up(value: int, granule: int) -> int:
    return ((value + granule - 1) // granule) * granule if value > 0 else 0


def _align_down(value: int, granule: int) -> int:
    return (value // granule) * granule


def _capture_block(meta: dict[str, Any]) -> list[int] | None:
    capture = meta.get("capture") or os.environ.get("GEAK_CAPTURE_DIR")
    if not capture:
        return None
    path = os.path.join(str(capture), "dispatch.json")
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        block = payload.get("block")
        if (isinstance(block, list) and len(block) == 3
                and all(int(value) > 0 for value in block)):
            return [int(value) for value in block]
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return None


def _metadata_block(source: str) -> list[int] | None:
    match = _DECL["required_workgroup_size"].search(source)
    return [int(match.group(index)) for index in range(1, 4)] if match else None


def _kernel_descriptor_block(source: str, kernel: str) -> str:
    """``.amdhsa_kernel <kernel>`` .. ``.end_amdhsa_kernel`` of one kernel ('' if absent)."""
    match = re.search(r"^\s*\.amdhsa_kernel\s+" + re.escape(kernel) + r"\s*$(.*?)^\s*\.end_amdhsa_kernel",
                      source, re.M | re.S)
    return match.group(1) if match else ""


def analyze_resources(source: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Return raw resource facts plus a conservative gfx942 threshold opportunity."""
    if _regenerate is None:
        raise RuntimeError(f"regen unavailable for resource analysis: {_REGEN_IMPORT_ERROR}")
    regenerated = _regenerate(source)
    kernel_name = str(meta.get("kernel", ""))
    kernel = next((item for item in regenerated.kernels
                   if item.name == kernel_name), None)
    if kernel is None and len(regenerated.kernels) == 1:
        kernel = regenerated.kernels[0]

    # Multi-kernel compiler assembly (a HIP translation unit): read the
    # descriptor of the named kernel, not the first one in the file.
    decl_source = source
    if kernel is not None and len(regenerated.kernels) > 1:
        scoped = _kernel_descriptor_block(source, kernel_name)
        if scoped:
            decl_source = scoped

    block = _capture_block(meta) or _metadata_block(source)
    wavefront = int(meta.get("wavefront_size", _GFX942["wavefront_size"]))
    threads = math.prod(block) if block else 0
    waves_per_workgroup = math.ceil(threads / wavefront) if threads else 0
    lds = _first_int(_DECL["lds_bytes"], decl_source)
    scratch = _first_int(_DECL["scratch_bytes_per_workitem"], decl_source)
    vgpr = int(kernel.vgpr_count) if kernel else 0
    sgpr = int(kernel.sgpr_count) if kernel else 0
    agpr = int(kernel.agpr_count) if kernel else 0
    # Occupancy is constrained by the register declaration encoded in the code
    # object, not merely by the highest register observed in instructions.
    # Recovered patch baselines commonly declare 256 VGPR while using ~236.
    declared_vgpr = max(
        vgpr,
        _first_int(_DECL["next_free_vgpr"], decl_source),
        (_first_int(_DECL["metadata_vgpr"], source) if decl_source is source else 0),
    )
    declared_sgpr = max(
        sgpr,
        _first_int(_DECL["next_free_sgpr"], decl_source),
        (_first_int(_DECL["metadata_sgpr"], source) if decl_source is source else 0),
    )

    result: dict[str, Any] = {
        "arch": str(meta.get("arch", "gfx942")),
        "kernel": kernel_name,
        "vgpr": vgpr,
        "sgpr": sgpr,
        "agpr": agpr,
        "declared_vgpr": declared_vgpr,
        "declared_sgpr": declared_sgpr,
        "lds_bytes": lds,
        "scratch_bytes_per_workitem": scratch,
        "block": block,
        "wavefront_size": wavefront,
        "waves_per_workgroup": waves_per_workgroup,
        "model_status": "raw_only",
        "warnings": list(regenerated.warnings),
    }
    if result["arch"] != "gfx942" or not kernel or not waves_per_workgroup:
        result["warnings"].append(
            "joint occupancy thresholds require gfx942 and a known workgroup size")
        return result

    hw = _GFX942
    allocated_vgpr = _align_up(declared_vgpr, hw["vgpr_alloc_granule"])
    allocated_sgpr = _align_up(declared_sgpr, hw["sgpr_alloc_granule"])
    allocated_lds = _align_up(lds, hw["lds_alloc_granule"])
    waves_per_simd_vgpr = min(
        hw["max_waves_per_simd"],
        hw["vgprs_per_simd_per_wave_slot"] // max(1, allocated_vgpr))
    waves_per_cu_vgpr = waves_per_simd_vgpr * hw["simds_per_cu"]
    workgroups_vgpr = waves_per_cu_vgpr // waves_per_workgroup
    waves_per_simd_sgpr = min(
        hw["max_waves_per_simd"],
        hw["sgprs_per_simd"] // max(1, allocated_sgpr))
    waves_per_cu_sgpr = waves_per_simd_sgpr * hw["simds_per_cu"]
    workgroups_sgpr = waves_per_cu_sgpr // waves_per_workgroup
    workgroups_wave_cap = (
        hw["max_waves_per_simd"] * hw["simds_per_cu"]) // waves_per_workgroup
    workgroups_lds = (hw["lds_bytes_per_cu"] // allocated_lds
                      if allocated_lds > 0 else workgroups_wave_cap)
    resident_upper_bound = max(
        0, min(workgroups_vgpr, workgroups_sgpr,
               workgroups_lds, workgroups_wave_cap))
    # Scratch residency depends on device/runtime scratch backing and cannot be
    # derived safely from the per-workitem byte declaration alone. Never claim
    # an exact occupancy threshold while scratch is present.
    resident = None if scratch > 0 else resident_upper_bound
    target = resident_upper_bound + 1
    needed_waves_per_simd = math.ceil(
        target * waves_per_workgroup / hw["simds_per_cu"])
    target_vgpr = (_align_down(
        hw["vgprs_per_simd_per_wave_slot"] // max(1, needed_waves_per_simd),
        hw["vgpr_alloc_granule"])
        if needed_waves_per_simd <= hw["max_waves_per_simd"] else 0)
    target_sgpr = (_align_down(
        hw["sgprs_per_simd"] // max(1, needed_waves_per_simd),
        hw["sgpr_alloc_granule"])
        if needed_waves_per_simd <= hw["max_waves_per_simd"] else 0)
    target_lds = _align_down(
        hw["lds_bytes_per_cu"] // max(1, target), hw["lds_alloc_granule"])
    attainable = (
        scratch == 0 and target <= workgroups_wave_cap and target_vgpr > 0)

    result.update({
        "model_status": "calibrated_gfx942",
        "allocated_vgpr": allocated_vgpr,
        "allocated_sgpr": allocated_sgpr,
        "allocated_lds_bytes": allocated_lds,
        "has_scratch_spill": scratch > 0,
        "lds_reduction_requires_static_proof": True,
        "waves_per_simd_vgpr": waves_per_simd_vgpr,
        "waves_per_simd_sgpr": waves_per_simd_sgpr,
        "resident_workgroups_per_cu": resident,
        "resident_workgroups_upper_bound_per_cu": resident_upper_bound,
        "limits": {
            "vgpr_workgroups_per_cu": workgroups_vgpr,
            "sgpr_workgroups_per_cu": workgroups_sgpr,
            "lds_workgroups_per_cu": workgroups_lds,
            "wave_cap_workgroups_per_cu": workgroups_wave_cap,
        },
        "next_residency_target": {
            "workgroups_per_cu": target,
            "max_vgpr": target_vgpr,
            "max_sgpr": target_sgpr,
            "max_lds_bytes": target_lds,
            "max_scratch_bytes_per_workitem": 0,
            "requires_vgpr_reduction": allocated_vgpr > target_vgpr,
            "requires_sgpr_reduction": allocated_sgpr > target_sgpr,
            "requires_lds_reduction": allocated_lds > target_lds,
            "requires_scratch_elimination": scratch > 0,
            "requires_joint_vgpr_lds": (
                allocated_vgpr > target_vgpr and allocated_lds > target_lds),
            "attainable_by_model": attainable,
        },
    })
    if scratch > 0:
        result["warnings"].append(
            "exact residency withheld because scratch occupancy is not calibrated")
    return result


def resource_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, int]:
    keys = ("vgpr", "sgpr", "agpr", "declared_vgpr", "declared_sgpr",
            "lds_bytes", "scratch_bytes_per_workitem",
            "resident_workgroups_per_cu")
    return {
        key: int(after.get(key, 0) or 0) - int(before.get(key, 0) or 0)
        for key in keys
    }


def lds_reduction_gate(before: dict[str, Any], after: dict[str, Any]) -> str | None:
    """Reject LDS declaration reductions whose correctness oracle is vacuous.

    At unchanged residency, reducing the declaration can pass differential
    correctness simply because no second workgroup is scheduled beside it.
    A lower LDS declaration is therefore accepted only when the joint resource
    change crosses to strictly higher modeled workgroup residency, where the
    candidate is subsequently exercised by the correctness stage.
    """
    before_lds = int(before.get("lds_bytes", 0) or 0)
    after_lds = int(after.get("lds_bytes", 0) or 0)
    if after_lds >= before_lds:
        return None
    if (before.get("model_status") != "calibrated_gfx942"
            or after.get("model_status") != "calibrated_gfx942"):
        return ("LDS reduction cannot be validated without calibrated occupancy "
                "models for both baseline and candidate")
    if (before.get("resident_workgroups_per_cu") is None
            or after.get("resident_workgroups_per_cu") is None):
        return ("LDS reduction cannot be validated while exact residency is "
                "unknown (for example, scratch is present)")
    before_residency = int(before["resident_workgroups_per_cu"])
    after_residency = int(after["resident_workgroups_per_cu"])
    if after_residency <= before_residency:
        return (
            f"LDS declaration reduced {before_lds}->{after_lds} bytes but modeled "
            f"residency did not increase ({before_residency}->{after_residency}); "
            "correctness would not validate the new LDS packing")
    # Higher theoretical residency is not proof that the captured dispatch
    # actually co-scheduled workgroups (small grids are normally spread across
    # CUs). Until a static DS-address footprint proof is available, changing the
    # allocation bound remains unsafe even when the occupancy model improves.
    return (
        f"LDS declaration reduced {before_lds}->{after_lds} bytes and modeled "
        f"residency increased {before_residency}->{after_residency}, but no "
        "verified static LDS-footprint proof is available")
