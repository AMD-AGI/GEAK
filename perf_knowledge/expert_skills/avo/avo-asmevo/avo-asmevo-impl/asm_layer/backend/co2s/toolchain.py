"""Discovery and invocation of the LLVM/ROCm toolchain.

We never reimplement the AMDGCN disassembler/assembler; those are
``llvm-objdump`` / ``llvm-mc`` (docs/04_elf_code_object/07_tooling.md). This
module locates them and wraps the calls, degrading gracefully when they are
absent (e.g. on a machine without ROCm).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional

# e_flags EF_AMDGPU_MACH -> gfx name. Per docs/REFERENCES.md these are
# "remembered" values; re-validate against the ISA manual. Prefer the
# authoritative target string from the metadata note when available.
MACH_TO_GFX = {
    0x2C: "gfx900",
    0x3F: "gfx90a",
    0x4C: "gfx942",
    0x41: "gfx1100",
}

EF_AMDGPU_MACH_MASK = 0xFF

_CANDIDATE_DIRS = [
    "/opt/rocm/llvm/bin",
    "/opt/rocm/lib/llvm/bin",
]


def _find(tool: str) -> Optional[str]:
    found = shutil.which(tool)
    if found:
        return found
    for d in _CANDIDATE_DIRS:
        cand = os.path.join(d, tool)
        if os.path.isfile(cand):
            return cand
    return None


@dataclass
class Toolchain:
    objdump: Optional[str]
    mc: Optional[str]
    readelf: Optional[str]
    lld: Optional[str]

    @property
    def can_disassemble(self) -> bool:
        return self.objdump is not None

    @property
    def can_assemble(self) -> bool:
        return self.mc is not None


def discover() -> Toolchain:
    return Toolchain(
        objdump=_find("llvm-objdump"),
        mc=_find("llvm-mc"),
        readelf=_find("llvm-readelf"),
        lld=_find("ld.lld"),
    )


def gfx_from_eflags(e_flags: int) -> Optional[str]:
    return MACH_TO_GFX.get(e_flags & EF_AMDGPU_MACH_MASK)


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def disassemble_text(tc: Toolchain, co_path: str, mcpu: str) -> str:
    """Disassemble ``.text`` to ISA, raw-insn column stripped."""
    if not tc.objdump:
        raise RuntimeError("llvm-objdump not found; cannot disassemble .text")
    cp = run([tc.objdump, "-d", f"--mcpu={mcpu}", "--no-show-raw-insn", co_path])
    if cp.returncode != 0:
        raise RuntimeError(f"llvm-objdump failed: {cp.stderr.strip()}")
    return cp.stdout


def disassemble_full(tc: Toolchain, co_path: str, mcpu: str) -> str:
    """Full disassembly: modern llvm-objdump also emits .amdhsa_kernel and
    .amdgpu_metadata, designed to be reassemblable (docs 04.08 §2)."""
    return disassemble_text(tc, co_path, mcpu)


def assemble(tc: Toolchain, s_path: str, obj_path: str, mcpu: str) -> None:
    """Assemble a ``.s`` into a relocatable object with ``llvm-mc``."""
    if not tc.mc:
        raise RuntimeError("llvm-mc not found; cannot assemble .s")
    cp = run([tc.mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={mcpu}",
              "-filetype=obj", s_path, "-o", obj_path])
    if cp.returncode != 0:
        raise RuntimeError(f"llvm-mc failed: {cp.stderr.strip()}")


def link_shared(tc: Toolchain, obj_path: str, co_path: str) -> None:
    """Link a relocatable object into a loadable code object with ``ld.lld``.

    Linking is what resolves the KD ``kernel_code_entry_byte_offset`` relocation
    (offset 16) -- without it, an unlinked object's KD differs from the original
    ``.co`` in exactly those bytes, so a faithful round-trip looks like a false
    KD mismatch (docs/04_elf_code_object/08_co_to_s_roundtrip.md)."""
    if not tc.lld:
        raise RuntimeError("ld.lld not found; cannot link to a code object")
    cp = run([tc.lld, "-shared", obj_path, "-o", co_path])
    if cp.returncode != 0:
        raise RuntimeError(f"ld.lld failed: {cp.stderr.strip()}")
