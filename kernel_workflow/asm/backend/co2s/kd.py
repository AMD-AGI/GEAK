"""Decode the 64-byte AMDHSA Kernel Descriptor (KD).

Layout and field meanings: docs/03_declaration_layer/02_kd_64byte_decode.md.
Bit positions follow the AMDHSA Kernel Descriptor ABI (LLVM
``AMDHSAKernelDescriptor.h``); per docs/REFERENCES.md these should be
re-validated against the ISA manual for a given arch before production use.

Important caveat (docs 03.02 §5): VGPR/SGPR counts in the KD are *granulated*
(encoded), and metadata counts describe logical register use rather than the
allocation that reproduces those KD bits. Directive values are therefore
back-solved from the decoded KD; metadata counts remain diagnostic only.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

KD_SIZE = 64


def _bits(value: int, lo: int, width: int) -> int:
    return (value >> lo) & ((1 << width) - 1)


def _addressable_sgprs(arch: str) -> int:
    """Max value llvm-mc accepts for ``.amdhsa_next_free_sgpr`` on this arch.

    Mirrors ``AMDGPU::IsaInfo::getAddressableNumSGPRs``: GCN3+/CDNA expose 102
    addressable SGPRs (s0-s101); VCC / xnack-mask / flat-scratch live above that
    and are accounted via the reserve flags. gfx10/11 (RDNA) also cap at 106 but
    we only target gfx9/CDNA here, so 102 is the safe clamp.
    """
    a = str(arch or "")
    if a.startswith("gfx10") or a.startswith("gfx11") or a.startswith("gfx12"):
        return 106
    return 102  # gfx9 / CDNA (gfx90a, gfx942, gfx950)


# (name, lo, width) for each rsrc register.
RSRC1_FIELDS = [
    ("granulated_workitem_vgpr_count", 0, 6),
    ("granulated_wavefront_sgpr_count", 6, 4),
    ("priority", 10, 2),
    ("float_round_mode_32", 12, 2),
    ("float_round_mode_16_64", 14, 2),
    ("float_denorm_mode_32", 16, 2),
    ("float_denorm_mode_16_64", 18, 2),
    ("priv", 20, 1),
    ("enable_dx10_clamp", 21, 1),
    ("debug_mode", 22, 1),
    ("enable_ieee_mode", 23, 1),
    ("bulky", 24, 1),
    ("cdbg_user", 25, 1),
    ("fp16_ovfl", 26, 1),
    ("wgp_mode", 29, 1),
    ("mem_ordered", 30, 1),
    ("fwd_progress", 31, 1),
]

RSRC2_FIELDS = [
    ("enable_private_segment", 0, 1),
    ("user_sgpr_count", 1, 5),
    ("enable_trap_handler", 6, 1),
    ("enable_sgpr_workgroup_id_x", 7, 1),
    ("enable_sgpr_workgroup_id_y", 8, 1),
    ("enable_sgpr_workgroup_id_z", 9, 1),
    ("enable_sgpr_workgroup_info", 10, 1),
    ("enable_vgpr_workitem_id", 11, 2),
    ("enable_exception_address_watch", 13, 1),
    ("enable_exception_memory", 14, 1),
    ("granulated_lds_size", 15, 9),
    ("enable_exception_ieee_754_fp_invalid_operation", 24, 1),
    ("enable_exception_fp_denormal_source", 25, 1),
    ("enable_exception_ieee_754_fp_division_by_zero", 26, 1),
    ("enable_exception_ieee_754_fp_overflow", 27, 1),
    ("enable_exception_ieee_754_fp_underflow", 28, 1),
    ("enable_exception_ieee_754_fp_inexact", 29, 1),
    ("enable_exception_int_divide_by_zero", 30, 1),
]

RSRC3_FIELDS = [  # gfx90a / gfx942
    ("accum_offset", 0, 6),
    ("tg_split", 16, 1),
]

PROPERTY_FIELDS = [
    ("enable_sgpr_private_segment_buffer", 0, 1),
    ("enable_sgpr_dispatch_ptr", 1, 1),
    ("enable_sgpr_queue_ptr", 2, 1),
    ("enable_sgpr_kernarg_segment_ptr", 3, 1),
    ("enable_sgpr_dispatch_id", 4, 1),
    ("enable_sgpr_flat_scratch_init", 5, 1),
    ("enable_sgpr_private_segment_size", 6, 1),
    ("enable_wavefront_size32", 10, 1),
    ("uses_dynamic_stack", 11, 1),
]


@dataclass
class KernelDescriptor:
    group_segment_fixed_size: int
    private_segment_fixed_size: int
    kernarg_size: int
    kernel_code_entry_byte_offset: int
    compute_pgm_rsrc1: int
    compute_pgm_rsrc2: int
    compute_pgm_rsrc3: int
    kernel_code_properties: int
    rsrc1: dict
    rsrc2: dict
    rsrc3: dict
    properties: dict
    # KERNARG_PRELOAD spec (uint16 at KD offset 58): bits[0:7]=length,
    # bits[7:16]=offset. Drives .amdhsa_user_sgpr_kernarg_preload_{length,offset}.
    kernarg_preload_length: int = 0
    kernarg_preload_offset: int = 0

    @property
    def accum_offset_vgprs(self) -> int:
        # rsrc3.accum_offset is encoded as (value+1)*4 VGPRs (gfx90a/942).
        return (self.rsrc3.get("accum_offset", 0) + 1) * 4


def decode(data: bytes) -> KernelDescriptor:
    if len(data) < KD_SIZE:
        raise ValueError(f"KD must be {KD_SIZE} bytes, got {len(data)}")
    group = struct.unpack_from("<I", data, 0)[0]
    private = struct.unpack_from("<I", data, 4)[0]
    kernarg = struct.unpack_from("<I", data, 8)[0]
    entry = struct.unpack_from("<q", data, 16)[0]
    rsrc3 = struct.unpack_from("<I", data, 44)[0]
    rsrc1 = struct.unpack_from("<I", data, 48)[0]
    rsrc2 = struct.unpack_from("<I", data, 52)[0]
    props = struct.unpack_from("<H", data, 56)[0]
    preload = struct.unpack_from("<H", data, 58)[0]

    return KernelDescriptor(
        group_segment_fixed_size=group,
        private_segment_fixed_size=private,
        kernarg_size=kernarg,
        kernel_code_entry_byte_offset=entry,
        compute_pgm_rsrc1=rsrc1,
        compute_pgm_rsrc2=rsrc2,
        compute_pgm_rsrc3=rsrc3,
        kernel_code_properties=props,
        rsrc1={n: _bits(rsrc1, lo, w) for n, lo, w in RSRC1_FIELDS},
        rsrc2={n: _bits(rsrc2, lo, w) for n, lo, w in RSRC2_FIELDS},
        rsrc3={n: _bits(rsrc3, lo, w) for n, lo, w in RSRC3_FIELDS},
        properties={n: _bits(props, lo, w) for n, lo, w in PROPERTY_FIELDS},
        kernarg_preload_length=_bits(preload, 0, 7),
        kernarg_preload_offset=_bits(preload, 7, 9),
    )


def emit_amdhsa_kernel(
    name: str,
    kd: KernelDescriptor,
    vgpr_count: Optional[int] = None,
    sgpr_count: Optional[int] = None,
    arch: str = "gfx942",
) -> str:
    """Reconstruct a complete, reassemblable ``.amdhsa_kernel`` block from the
    decoded KD (+ metadata VGPR/SGPR counts).

    The directive set mirrors what the AMDGPU AsmPrinter emits for gfx942/COV5,
    so reassembly reproduces a byte-identical KD (proven by the round-trip gate
    after linking, docs 04.08 §4). ``next_free_vgpr``/``next_free_sgpr`` are
    back-solved from the KD allocation granules; metadata counts can be smaller
    than the allocation and cannot reproduce the descriptor by themselves.

    ``reserve_vcc`` / ``reserve_xnack_mask`` are not stored as their own KD bits;
    they are assembler inputs that feed the granulated SGPR count. We emit the
    gfx942 defaults (vcc reserved; xnack mask reserved for the xnack-capable
    target); the round-trip gate validates the resulting granulated count.
    """
    r1, r2, r3, p = kd.rsrc1, kd.rsrc2, kd.rsrc3, kd.properties
    lines = [f"\t.amdhsa_kernel {name}"]

    def d(directive: str, value) -> None:
        lines.append(f"\t\t{directive} {value}")

    d(".amdhsa_group_segment_fixed_size", kd.group_segment_fixed_size)
    d(".amdhsa_private_segment_fixed_size", kd.private_segment_fixed_size)
    d(".amdhsa_kernarg_size", kd.kernarg_size)
    d(".amdhsa_user_sgpr_count", r2["user_sgpr_count"])
    d(".amdhsa_user_sgpr_dispatch_ptr", p["enable_sgpr_dispatch_ptr"])
    d(".amdhsa_user_sgpr_queue_ptr", p["enable_sgpr_queue_ptr"])
    d(".amdhsa_user_sgpr_kernarg_segment_ptr", p["enable_sgpr_kernarg_segment_ptr"])
    d(".amdhsa_user_sgpr_dispatch_id", p["enable_sgpr_dispatch_id"])
    d(".amdhsa_user_sgpr_kernarg_preload_length", kd.kernarg_preload_length)
    d(".amdhsa_user_sgpr_kernarg_preload_offset", kd.kernarg_preload_offset)
    d(".amdhsa_user_sgpr_private_segment_size", p["enable_sgpr_private_segment_size"])
    d(".amdhsa_uses_dynamic_stack", p["uses_dynamic_stack"])
    d(".amdhsa_enable_private_segment", r2["enable_private_segment"])
    d(".amdhsa_system_sgpr_workgroup_id_x", r2["enable_sgpr_workgroup_id_x"])
    d(".amdhsa_system_sgpr_workgroup_id_y", r2["enable_sgpr_workgroup_id_y"])
    d(".amdhsa_system_sgpr_workgroup_id_z", r2["enable_sgpr_workgroup_id_z"])
    d(".amdhsa_system_sgpr_workgroup_info", r2["enable_sgpr_workgroup_info"])
    d(".amdhsa_system_vgpr_workitem_id", r2["enable_vgpr_workitem_id"])
    # Metadata vgpr_count is logical usage (for example max architectural
    # register + 1), not necessarily the allocation encoded in RSRC1. llvm-mc
    # re-granulates next_free_vgpr in 8-register windows on gfx9/CDNA, so choose
    # the top of the decoded G window to reproduce the descriptor exactly.
    # Real gfx942 case: metadata=94, G=16; 94 re-encodes as G=11 while 136
    # faithfully re-encodes as G=16.
    g_vgpr = r1.get("granulated_workitem_vgpr_count", 0)
    next_free_vgpr = (g_vgpr + 1) * 8
    d(".amdhsa_next_free_vgpr", next_free_vgpr)

    # SGPR is subtle: the assembler re-granulates next_free_sgpr + reserved SGPRs
    # into compute_pgm_rsrc1.granulated_wavefront_sgpr_count (G). The reserve
    # flags are fixed by the target (xnack must match the target id), so rather
    # than trust the metadata .sgpr_count (which double-counts once reserves are
    # re-added), we back-solve next_free_sgpr from the *decoded* G so reassembly
    # reproduces the exact KD: pick the top of G's granule, minus the reserves we
    # emit. flat_scratch is reserved iff the KD enables it.
    g_sgpr = r1.get("granulated_wavefront_sgpr_count", 0)
    reserve_vcc = 1
    reserve_xnack = 1
    # gfx942/CDNA architects flat-scratch, so the assembler reserves it (2 SGPRs)
    # in addition to VCC (2) and the xnack mask (2): 6 reserved SGPRs total.
    reserved_sgprs = 2 * reserve_vcc + 2 * reserve_xnack + 2
    # The granulated count G maps to a *window* of next_free_sgpr values: any
    # next_free_sgpr in (G*8 - reserved, (G+1)*8 - reserved] re-granulates to the
    # same G, so the KD round-trips byte-identically. The previous code always
    # picked the top of that window ((G+1)*8 - reserved); for high-SGPR kernels
    # that can exceed the arch's addressable SGPR count and llvm-mc rejects the
    # directive ("value out of range" — e.g. G=13 -> 106 > gfx9's 102). Clamp to
    # the addressable max while staying inside the granule window.
    window_top = (g_sgpr + 1) * 8 - reserved_sgprs
    window_floor = max(0, g_sgpr * 8 - reserved_sgprs + 1)
    addressable_max = _addressable_sgprs(arch)
    next_free_sgpr = min(window_top, addressable_max)
    if next_free_sgpr < window_floor:
        # Kernel needs more SGPRs than the arch exposes (not expected for a valid
        # .co); keep the faithful value and let the round-trip gate surface it.
        next_free_sgpr = window_top
    next_free_sgpr = max(0, next_free_sgpr)
    d(".amdhsa_next_free_sgpr", next_free_sgpr)

    if "accum_offset" in r3:
        d(".amdhsa_accum_offset", kd.accum_offset_vgprs)
    d(".amdhsa_reserve_vcc", reserve_vcc)
    d(".amdhsa_reserve_xnack_mask", reserve_xnack)
    d(".amdhsa_float_round_mode_32", r1["float_round_mode_32"])
    d(".amdhsa_float_round_mode_16_64", r1["float_round_mode_16_64"])
    d(".amdhsa_float_denorm_mode_32", r1["float_denorm_mode_32"])
    d(".amdhsa_float_denorm_mode_16_64", r1["float_denorm_mode_16_64"])
    d(".amdhsa_dx10_clamp", r1["enable_dx10_clamp"])
    d(".amdhsa_ieee_mode", r1["enable_ieee_mode"])
    d(".amdhsa_fp16_overflow", r1["fp16_ovfl"])
    if "tg_split" in r3:
        d(".amdhsa_tg_split", r3["tg_split"])
    d(".amdhsa_exception_fp_ieee_invalid_op", r2["enable_exception_ieee_754_fp_invalid_operation"])
    d(".amdhsa_exception_fp_denorm_src", r2["enable_exception_fp_denormal_source"])
    d(".amdhsa_exception_fp_ieee_div_zero", r2["enable_exception_ieee_754_fp_division_by_zero"])
    d(".amdhsa_exception_fp_ieee_overflow", r2["enable_exception_ieee_754_fp_overflow"])
    d(".amdhsa_exception_fp_ieee_underflow", r2["enable_exception_ieee_754_fp_underflow"])
    d(".amdhsa_exception_fp_ieee_inexact", r2["enable_exception_ieee_754_fp_inexact"])
    d(".amdhsa_exception_int_div_zero", r2["enable_exception_int_divide_by_zero"])

    lines.append("\t.end_amdhsa_kernel")
    return "\n".join(lines) + "\n"
