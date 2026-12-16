"""Regenerate the resource-accounting declaration fields from the ``.text``.

Operates on a full ``.s`` (e.g. ``co2s recover --full`` output, then edited):
attribute instructions to their kernel, scan register usage, and rewrite the
``.amdhsa_kernel`` resource directives + the ``.amdgpu_metadata`` counts. True-ABI
fields and LDS/scratch are left untouched (frozen / undecidable slots).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .scan import RegUsage, scan_line, _is_instruction

_LABEL = re.compile(r"^([A-Za-z_][\w.$]*):")
_AMDHSA_KERNEL = re.compile(r"^\s*\.amdhsa_kernel\s+(\S+)")
_END_AMDHSA = re.compile(r"^\s*\.end_amdhsa_kernel")
_META_BEGIN = re.compile(r"^\s*\.amdgpu_metadata\s*$")
_META_END = re.compile(r"^\s*\.end_amdgpu_metadata\s*$")
_ITEM = re.compile(r"^  - ")
_NAME = re.compile(r"^\s*\.name:\s*(\S+)")

# gfx942 reserves VCC(2) + xnack mask(2) + architected flat-scratch(2).
_SGPR_RESERVE = 6


def _align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


@dataclass
class KernelRegen:
    name: str
    usage: RegUsage
    next_free_vgpr: int
    next_free_sgpr: int
    accum_offset: int
    agpr_count: int
    vgpr_count: int
    sgpr_count: int


@dataclass
class RegenResult:
    text: str
    kernels: list[KernelRegen] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _kernel_names(lines: list[str]) -> set[str]:
    out = set()
    for ln in lines:
        m = _AMDHSA_KERNEL.match(ln)
        if m:
            out.add(m.group(1))
    return out


def _scan_usage(lines: list[str], kernels: set[str]) -> dict[str, RegUsage]:
    usage: dict[str, RegUsage] = {k: RegUsage() for k in kernels}
    cur: Optional[str] = None
    in_meta = False
    for ln in lines:
        if _META_BEGIN.match(ln):
            in_meta = True
        if in_meta:
            if _META_END.match(ln):
                in_meta = False
            continue
        m = _LABEL.match(ln)
        if m:
            # Only a kernel-ENTRY label (re)assigns attribution. Interior branch
            # targets that co2s emits inside a body (e.g. ``label_02CA:``) are NOT
            # kernel names; switching ``cur`` to them would silently drop every
            # instruction after the first interior label -> the heavy MFMA/AGPR
            # loop goes uncounted -> under-declared next_free_vgpr/accum_offset ->
            # AGPRs alias arch VGPRs -> corrupted output (the rebuild-route bug).
            name = m.group(1)
            if name in usage:
                cur = name
            continue
        if cur in usage and _is_instruction(ln):
            scan_line(ln, usage[cur])
    return usage


def _compute(name: str, u: RegUsage, sgpr_reserve: int) -> KernelRegen:
    vpart = u.next_free_vgpr          # arch VGPRs in use = max vN + 1
    nfs = u.next_free_sgpr
    agpr = u.agpr_count
    # gfx942/CDNA: AGPRs are allocated above the arch VGPRs; accum_offset is where
    # they start (arch VGPRs rounded up to 4) and the KD's next_free_vgpr counts
    # BOTH: next_free_vgpr = accum_offset + num_agprs. Omitting the AGPR term (a
    # past bug) under-declares the file -> AGPRs alias -> MFMA/spill faults.
    accum = _align_up(vpart, 4) if (vpart or agpr) else 0
    total_vgpr = accum + agpr
    return KernelRegen(
        name=name, usage=u,
        next_free_vgpr=total_vgpr,
        next_free_sgpr=nfs,
        accum_offset=accum if (vpart or agpr) else 0,
        agpr_count=agpr,
        vgpr_count=total_vgpr,
        sgpr_count=nfs + sgpr_reserve if nfs else 0,
    )


def _sub(line: str, directive: str, value: int) -> str:
    return re.sub(rf"({re.escape(directive)}\s+)\d+", rf"\g<1>{value}", line)


def _rewrite_kd_blocks(lines: list[str], regen: dict[str, KernelRegen]) -> list[str]:
    out = []
    cur: Optional[str] = None
    for ln in lines:
        m = _AMDHSA_KERNEL.match(ln)
        if m:
            cur = m.group(1)
        elif _END_AMDHSA.match(ln):
            cur = None
        if cur in regen:
            r = regen[cur]
            if ".amdhsa_next_free_vgpr" in ln:
                ln = _sub(ln, ".amdhsa_next_free_vgpr", r.next_free_vgpr)
            elif ".amdhsa_next_free_sgpr" in ln:
                ln = _sub(ln, ".amdhsa_next_free_sgpr", r.next_free_sgpr)
            elif ".amdhsa_accum_offset" in ln:
                ln = _sub(ln, ".amdhsa_accum_offset", r.accum_offset)
        out.append(ln)
    return out


def _rewrite_metadata(lines: list[str], regen: dict[str, KernelRegen]) -> list[str]:
    # Find the metadata block.
    mstart = mend = None
    for i, ln in enumerate(lines):
        if mstart is None and _META_BEGIN.match(ln):
            mstart = i
        elif mstart is not None and _META_END.match(ln):
            mend = i
            break
    if mstart is None or mend is None:
        return lines

    block = lines[mstart:mend + 1]
    # Identify each kernels-list item's name and line span, then rewrite counts.
    item_name: Optional[str] = None
    item_lines: list[int] = []

    def flush():
        if item_name in regen and item_lines:
            r = regen[item_name]
            for j in item_lines:
                if re.search(r"\.vgpr_count:", block[j]):
                    block[j] = re.sub(r"(\.vgpr_count:\s*)\d+", rf"\g<1>{r.vgpr_count}", block[j])
                elif re.search(r"\.sgpr_count:", block[j]):
                    block[j] = re.sub(r"(\.sgpr_count:\s*)\d+", rf"\g<1>{r.sgpr_count}", block[j])
                elif re.search(r"\.agpr_count:", block[j]):
                    block[j] = re.sub(r"(\.agpr_count:\s*)\d+", rf"\g<1>{r.agpr_count}", block[j])

    in_kernels = False
    for j, ln in enumerate(block):
        if ln.strip() == "amdhsa.kernels:":
            in_kernels = True
            continue
        if not in_kernels:
            continue
        indent = len(ln) - len(ln.lstrip(" "))
        if ln.strip() and indent == 0:   # end of the kernels list
            flush()
            item_name, item_lines = None, []
            in_kernels = False
            continue
        if _ITEM.match(ln):
            flush()
            item_lines = [j]
            m = _NAME.match(ln[3:])   # "- .name: X" on the dash line itself
            item_name = m.group(1) if m else None
            continue
        item_lines.append(j)
        m = _NAME.match(ln)
        if m:
            item_name = m.group(1)
    flush()

    return lines[:mstart] + block + lines[mend + 1:]


def regenerate(s_text: str, sgpr_reserve: int = _SGPR_RESERVE) -> RegenResult:
    lines = s_text.split("\n")
    kernels = _kernel_names(lines)
    res = RegenResult(text=s_text)
    if not kernels:
        res.warnings.append("no .amdhsa_kernel blocks found; nothing to regenerate")
        return res

    usage = _scan_usage(lines, kernels)
    regen = {name: _compute(name, usage[name], sgpr_reserve) for name in kernels}
    res.kernels = list(regen.values())

    lines = _rewrite_kd_blocks(lines, regen)
    lines = _rewrite_metadata(lines, regen)
    res.text = "\n".join(lines)
    return res
