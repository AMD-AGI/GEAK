"""ABI-preserving ``.text`` hot-swap (the "patch" route).

Splice an optimized ``.text`` into a reference ``.co`` while keeping the
reference's kernel descriptor, metadata, ``.args`` and every other section
byte-for-byte. This is the fast, safe optimization route: it preserves the ABI
by construction (docs/09_co_input_workflow/03_reassemble_abi_swap.md).

Hard constraint (from the IntelliKit methodology): the new ``.text`` must not be
larger than the reference ``.text``. We overwrite in place and pad the tail with
``s_nop`` so section sizes and all downstream offsets are unchanged, keeping the
ELF valid without a relink. If the new code is larger, this route does not apply
-- use the rebuild route instead.

Because resource declarations (VGPR/SGPR/LDS/scratch/accum_offset) are reused
verbatim, this route is only correct for *resource-neutral, size-non-increasing*
transforms (scheduling, waitcnt tightening, NOP trimming, in-budget register
remapping). Transforms that change resource usage must go through the rebuild
route (see design/asm_opt_agent.md).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

from . import elf as elfmod

# AMDGCN s_nop 0 (SOPP, opcode 0): word 0xBF800000, little-endian on disk.
S_NOP0 = struct.pack("<I", 0xBF800000)


class PatchError(ValueError):
    pass


@dataclass
class PatchReport:
    ref_text_size: int
    new_text_size: int
    padded_nops: int
    out_path: str


def extract_text(co_path: str) -> bytes:
    with open(co_path, "rb") as f:
        elf = elfmod.parse(f.read())
    sec = elf.section(".text")
    if sec is None:
        raise PatchError(f"{co_path}: no .text section")
    return sec.data


def patch_text_bytes(ref_raw: bytes, new_text: bytes) -> tuple[bytes, PatchReport]:
    """Return reference bytes with ``.text`` replaced by ``new_text`` (NOP-padded)."""
    elf = elfmod.parse(ref_raw)
    sec = elf.section(".text")
    if sec is None:
        raise PatchError("reference has no .text section")

    if len(new_text) > sec.size:
        raise PatchError(
            f"new .text ({len(new_text)} B) is larger than reference .text "
            f"({sec.size} B); the patch route cannot grow code -- use the "
            f"rebuild route (regenerate KD/metadata + relink)"
        )

    pad_len = sec.size - len(new_text)
    if pad_len % 4 != 0:
        raise PatchError(
            f"size gap {pad_len} B is not a multiple of 4; cannot NOP-pad cleanly"
        )
    nops = pad_len // 4
    body = new_text + (S_NOP0 * nops)
    assert len(body) == sec.size

    out = bytearray(ref_raw)
    out[sec.offset:sec.offset + sec.size] = body
    report = PatchReport(
        ref_text_size=sec.size,
        new_text_size=len(new_text),
        padded_nops=nops,
        out_path="",
    )
    return bytes(out), report


def patch_co(ref_co: str, new_text_source: str, out_co: str,
             new_is_co: bool = True) -> PatchReport:
    """Patch ``ref_co``'s ``.text`` with code from ``new_text_source``.

    ``new_text_source`` is another ``.co`` (assembled from the edited ``.s``)
    when ``new_is_co`` is True, otherwise a raw ``.text`` binary blob.
    """
    with open(ref_co, "rb") as f:
        ref_raw = f.read()
    new_text = extract_text(new_text_source) if new_is_co else open(
        new_text_source, "rb").read()

    out_raw, report = patch_text_bytes(ref_raw, new_text)
    with open(out_co, "wb") as f:
        f.write(out_raw)
    report.out_path = out_co
    return report
