"""Repair passes that bridge the disassemble -> reassemble gap.

Disassembly resolves relocations to concrete values, and the assembler then
re-optimizes operand encodings -- so a faithful ``.text`` is not guaranteed for
instructions that originally carried a relocation. The dominant case is a
PC-relative call:

    s_getpc_b64 s[0:1]
    s_add_u32   s0, s0, SYM@rel32@lo+4     ; disassembles as a resolved literal
    s_addc_u32  s1, s1, SYM@rel32@hi+12    ; resolved literal re-encodes shorter

The deterministic ``resymbolize_pc_relative`` pass reconstructs the target symbol
from the instruction addresses and rewrites the operands back to ``@rel32`` form,
which restores the original (literal) encoding so the round-trip is byte-exact.

``repair`` is the extension point: deterministic passes run first; anything they
cannot resolve can be handed to an optional LLM repair callback (``llm_repair``)
that proposes ``.s`` edits, gated by re-running the round-trip verifier.
"""

from __future__ import annotations

import re
from typing import Callable, Optional

_GETPC = re.compile(r"s_getpc_b64\s+s\[(\d+):(\d+)\]")
_SOPP_BRANCH = re.compile(
    r"^(\s*)(s_(?:branch|cbranch(?:_[A-Za-z0-9_]+)?))(\s+)([^,\s]+)(.*)$"
)
_LABEL = re.compile(r"^\s*([A-Za-z_.$][\w.$]*):\s*$")


def _parse_imm(operand: str) -> Optional[int]:
    operand = operand.strip()
    try:
        if operand.lower().startswith("0x") or operand.lower().startswith("-0x"):
            return int(operand, 16)
        return int(operand, 10)
    except ValueError:
        return None


def _parse_simm16(operand: str) -> Optional[int]:
    """Decode an assembler numeric operand as a signed SOPP SIMM16.

    llvm-objdump commonly prints backward branches as unsigned decimal values
    (for example ``65168`` instead of ``-368``), so both spellings map to the
    same signed value.
    """
    value = _parse_imm(operand)
    if value is None or value < -0x8000 or value > 0xFFFF:
        return None
    raw = value & 0xFFFF
    return raw - 0x10000 if raw >= 0x8000 else raw


def _sopp_target(address: int, simm16: int) -> int:
    """Return the byte target of a 4-byte SOPP branch."""
    return address + 4 + simm16 * 4


def resymbolize_sopp_branches(
    insns: list[tuple[int, str]],
) -> tuple[list[str], int, int]:
    """Replace numeric SOPP branch offsets with generated local labels.

    Only targets that resolve to an instruction boundary in the same function
    are rewritten. Unknown targets stay numeric and are reported through the
    third return value so callers can select a byte-stable fallback.

    Returns ``(rewritten_lines, rewritten_count, unresolved_numeric_count)``.
    """
    instruction_addrs = {
        address for address, text in insns
        if address >= 0 and not _LABEL.match(text)
    }
    existing_labels = {
        address: match.group(1)
        for address, text in insns
        if address >= 0 and (match := _LABEL.match(text))
    }

    targets: dict[int, str] = {}
    branch_targets: dict[int, str] = {}
    unresolved = 0
    for index, (address, text) in enumerate(insns):
        match = _SOPP_BRANCH.match(text)
        if not match:
            continue
        simm16 = _parse_simm16(match.group(4))
        if simm16 is None:
            continue  # already symbolic or not a supported numeric operand
        target = _sopp_target(address, simm16)
        if address < 0 or target not in instruction_addrs:
            unresolved += 1
            continue
        label = existing_labels.get(target) or targets.setdefault(
            target, f".Lco2s_{target:08x}"
        )
        branch_targets[index] = label

    out: list[str] = []
    emitted: set[str] = set()
    rewritten = 0
    for index, (address, text) in enumerate(insns):
        label = targets.get(address)
        if label and label not in emitted:
            out.append(f"{label}:")
            emitted.add(label)
        existing = _LABEL.match(text)
        if existing:
            out.append(text)
            emitted.add(existing.group(1))
            continue
        replacement = branch_targets.get(index)
        if replacement:
            match = _SOPP_BRANCH.match(text)
            out.append(
                f"{match.group(1)}{match.group(2)}{match.group(3)}"
                f"{replacement}{match.group(5)}"
            )
            rewritten += 1
        else:
            out.append(text)
    return out, rewritten, unresolved


def resymbolize_pc_relative(
    insns: list[tuple[int, str]],
    sym_by_addr: dict[int, str],
) -> tuple[list[str], int]:
    """Rewrite resolved PC-relative call operands back to ``SYM@rel32@lo/hi``.

    ``insns`` is a list of ``(address, text)`` for one function (text already has
    the objdump comment column stripped). Returns ``(rewritten_texts, n_fixed)``.
    """
    texts = [t for _, t in insns]
    n_fixed = 0
    for i, (addr, text) in enumerate(insns):
        m = _GETPC.search(text)
        if not m:
            continue
        lo_reg, hi_reg = int(m.group(1)), int(m.group(2))
        base = addr + 4  # s_getpc loads the address of the following instruction

        add_re = re.compile(rf"^(\s*s_add_u32\s+s{lo_reg},\s*s{lo_reg},\s*)(\S+)\s*$")
        addc_re = re.compile(rf"^(\s*s_addc_u32\s+s{hi_reg},\s*s{hi_reg},\s*)(\S+)\s*$")
        add_idx = addc_idx = None
        lo_val = hi_val = None
        for j in range(i + 1, min(i + 8, len(insns))):
            am = add_re.match(texts[j])
            if am and add_idx is None:
                v = _parse_imm(am.group(2))
                if v is not None:
                    add_idx, lo_val = j, v & 0xFFFFFFFF
                continue
            cm = addc_re.match(texts[j])
            if cm and addc_idx is None:
                v = _parse_imm(cm.group(2))
                if v is not None:
                    addc_idx, hi_val = j, v & 0xFFFFFFFF
        if add_idx is None or addc_idx is None:
            continue

        combined = (hi_val << 32) | lo_val
        target = (base + combined) & 0xFFFFFFFFFFFFFFFF
        sym = sym_by_addr.get(target)
        if sym is None:
            continue  # leave for the LLM repair hook / report

        am = add_re.match(texts[add_idx])
        cm = addc_re.match(texts[addc_idx])
        texts[add_idx] = f"{am.group(1)}{sym}@rel32@lo+4"
        texts[addc_idx] = f"{cm.group(1)}{sym}@rel32@hi+12"
        n_fixed += 1
    return texts, n_fixed


_VREG = re.compile(r"\bv(\d+)\b")
_VRANGE = re.compile(r"\bv\[(\d+):(\d+)\]")
# v_cndmask_b32[_e32|_e64] vD, <sgpr>, <src1>, vcc  -- llvm-mc counts vcc on the
# constant bus and rejects an SGPR src0 here, though the hardware allows it.
_CNDMASK_SGPR = re.compile(
    r"^(\s*)v_cndmask_b32(?:_e32|_e64)?(\s+)(v\d+)(\s*,\s*)"
    r"(s\d+|s\[\d+:\d+\])(\s*,\s*)(\S+)(\s*,\s*)(vcc(?:_lo)?)\s*$")


def _max_vgpr(texts: list[str]) -> int:
    m = -1
    for t in texts:
        for a, b in _VRANGE.findall(t):
            m = max(m, int(a), int(b))
        for n in _VREG.findall(t):
            m = max(m, int(n))
    return m


def legalize_constant_bus(texts: list[str]) -> tuple[list[str], int]:
    """Make ``v_cndmask_b32 vD, <sgpr>, <src1>, vcc`` reassemblable.

    llvm-mc counts ``vcc`` on the constant bus and rejects a second SGPR source,
    even though the GFX9 hardware allows the SGPR + vcc carry-in for cndmask. We
    legalize by copying the SGPR into a fresh scratch VGPR (max used + 1) and
    reading that VGPR instead -- semantics-preserving. It adds one ``v_mov`` per
    occurrence (so the kernel grows -> routes through the rebuild route, whose
    ``regen`` recomputes the VGPR count to cover the scratch register)."""
    if not any(_CNDMASK_SGPR.match(t) for t in texts):
        return texts, 0
    scratch = _max_vgpr(texts) + 1
    out: list[str] = []
    n = 0
    for t in texts:
        m = _CNDMASK_SGPR.match(t)
        if not m:
            out.append(t)
            continue
        ind, sp, vd, c1, sgpr, c2, src1, c3, mask = m.groups()
        out.append(f"{ind}v_mov_b32_e32 v{scratch}, {sgpr}")
        out.append(f"{ind}v_cndmask_b32_e32{sp}{vd}{c1}v{scratch}{c2}{src1}{c3}{mask}")
        n += 1
    return out, n


# Signature for a pluggable LLM repair: given the failing .s and a short
# description of the round-trip mismatch, return a repaired .s (or None).
LlmRepair = Callable[[str, str], Optional[str]]


def repair_text_mismatch(
    s_text: str,
    co_path: str,
    mcpu: str,
    verify_fn: Callable[[str, str, str], object],
    llm_repair: Optional[LlmRepair] = None,
    max_rounds: int = 3,
) -> tuple[str, bool]:
    """Iteratively repair ``s_text`` until the round-trip verifier passes.

    Deterministic passes are applied by the caller before this; here we drive an
    optional LLM repair loop, re-verifying after each proposed edit so a wrong
    suggestion can never be accepted (the gate is ground truth)."""
    report = verify_fn(co_path, s_text, mcpu)
    if getattr(report, "ok", False):
        return s_text, True
    if llm_repair is None:
        return s_text, False
    for _ in range(max_rounds):
        diff = (f"assembled={getattr(report,'assembled',None)} "
                f"text_match={getattr(report,'text_match',None)} "
                f"kd_match={getattr(report,'kd_match',None)} "
                f"metadata_match={getattr(report,'metadata_match',None)}")
        proposal = llm_repair(s_text, diff)
        if not proposal:
            break
        report = verify_fn(co_path, proposal, mcpu)
        if getattr(report, "ok", False):
            return proposal, True
        s_text = proposal
    return s_text, False
