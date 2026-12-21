# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""Thin wrapper over llvm-mc (the assembler hiprtc uses): assembler diagnostics + per-instruction MCInst opcode
names (the encoding the assembler picked: ..._e32 / _e64 / _dpp / _sdwa)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

_MC = os.environ.get("LLVM_MC") or str(Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "llvm" / "bin" / "llvm-mc")
MC = _MC if Path(_MC).exists() else (shutil.which("llvm-mc") or _MC)


def available() -> bool:
    return Path(MC).exists()


@dataclass
class McResult:
    ran: bool
    errors: list[tuple[int, str]] = field(default_factory=list)   # (1-based line, message)
    warnings: list[tuple[int, str]] = field(default_factory=list)
    mcinsts: list[str] = field(default_factory=list)


def assemble(text: str, mcpu: str = "gfx942") -> McResult:
    if not available():
        return McResult(False)
    try:
        r = subprocess.run([MC, "-triple=amdgcn-amd-amdhsa", f"-mcpu={mcpu}", "-show-inst", "-o", "-"],
                           input=text, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return McResult(False)
    res = McResult(True)
    for l in r.stderr.splitlines():
        m = re.match(r"^<stdin>:(\d+):\d+:\s*(error|warning):\s*(.*)$", l)
        if m:
            (res.errors if m.group(2) == "error" else res.warnings).append((int(m.group(1)), m.group(3).strip()))
    res.mcinsts = re.findall(r"<MCInst #\d+ (\w+)", r.stdout)
    return res


HINTS = [
    (r"literal operands are not supported",
     "gfx942 VOP3/VOP3P cannot encode a literal: only inline constants (-16..64, +-0.5/1/2/4, 1/(2pi)) are free. "
     "Materialise the constant with s_mov_b32 sX, <lit> (one SGPR per VALU) or v_mov_b32 vX, <lit> and pass the "
     "register (pitfall #12). A VOP2 (e32) may take one literal in src0 only."),
    (r"constant bus",
     "gfx942 VALU reads at most ONE distinct scalar value per instruction (SGPR, VCC, EXEC, M0, literal; the same "
     "SGPR twice counts once; v_cndmask's mask and v_div_fmas's implicit VCC count). Copy one operand to a VGPR "
     "(v_mov_b32) first."),
    (r"64 bit aligned|register alignment",
     "gfx90a+ requires 64-bit+ VGPR/AGPR tuples to start on an even register; SGPR pairs on even, quads on a "
     "multiple of 4 (pitfall #14)."),
    (r"invalid operand for instruction",
     "operand kind not allowed here (e.g. SGPR source in DPP, VGPR destination of v_readfirstlane)."),
    (r"too large value for (vmcnt|lgkmcnt|expcnt)", "gfx9 counters: vmcnt <= 63, lgkmcnt <= 15, expcnt <= 7."),
    (r"offset", "immediate offset out of range for this encoding (DS 16-bit unsigned, FLAT/global 13-bit signed, "
                "MUBUF 12-bit unsigned, SMEM 21-bit signed)."),
]


def hint_for(msg: str) -> str:
    for pat, h in HINTS:
        if re.search(pat, msg):
            return h
    return ""
