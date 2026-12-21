# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""Instruction / descriptor / ABI constraints (rules CS-* in rules.py).

Encoding-level rules (literal in VOP3, constant bus, register alignment, DPP sources) are enforced by the assembler
too; the model-based checks here give the explanation (and a python line when a srcmap exists). When llvm-mc is
available, a model finding is reported only if llvm-mc also rejects that line (the assembler is ground truth), and
every llvm-mc error is reported (CS-ASM) with a hint.

Silent rules (the assembler cannot see them): register budgets vs the descriptor, LDS bounds (value-range
analysis), kernarg metadata (YAML names, layout, loads beyond the segment), reads of registers the hardware does
not initialise.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass

from . import isa_model as I
from . import llvm
from .parse import Inst, Kernel, Reg
from .rules import Finding, mk

# ------------------------------------------------------------------------------------------------ inline constants
INLINE_F32 = {0x3F000000, 0xBF000000, 0x3F800000, 0xBF800000, 0x40000000, 0xC0000000, 0x40800000, 0xC0800000,
              0x3E22F983}
INLINE_FLOATS = {0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 0.0}
INV2PI = 0.15915494


def is_inline(v) -> bool:
    if v is None:
        return False
    if isinstance(v, float):
        return v in INLINE_FLOATS or abs(v - INV2PI) < 1e-8 or (v.is_integer() and -16 <= v <= 64)
    if -16 <= v <= 64:
        return True
    u = v & 0xFFFFFFFF
    if u in INLINE_F32:
        return True
    if -16 <= struct.unpack("<i", struct.pack("<I", u))[0] <= 64 and v >= 0 and u > 0x7FFFFFFF:
        return True            # e.g. 0xfffffff0 == -16
    # f16 inline bit patterns (16-bit ops)
    if u in (0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118):
        return True
    return False


SCALAR_FILES = ("s", "vcc", "exec", "m0", "ttmp", "flat_scratch", "xnack_mask")


def encoding_of(inst: Inst) -> str:
    """'e32' | 'vop3' | 'vop3p' | 'dpp' | 'sdwa' | 'salu' | 'mem' | ''  (for VALU literal / constant-bus rules)."""
    m = inst.mnem
    if inst.enc_name:
        e = inst.enc_name
        if "_dpp" in e:
            return "dpp"
        if "_sdwa" in e:
            return "sdwa"
        if "_e64" in e or "VOP3" in e:
            return "vop3p" if inst.info and inst.info.enc_file == "vop3p" else "vop3"
        if "_e32" in e:
            return "e32"
        if m.startswith("v_"):
            f = inst.info.enc_file if inst.info else ""
            return "vop3p" if f == "vop3p" else ("vop3" if f == "vop3" else "e32")
    if not m.startswith("v_"):
        return "salu" if m.startswith("s_") else "mem"
    if m.endswith("_dpp"):
        return "dpp"
    if m.endswith("_sdwa"):
        return "sdwa"
    if m.endswith("_e64"):
        return "vop3"
    f = inst.info.enc_file if inst.info else ""
    if f == "vop3p" or I.is_mfma(m):
        return "vop3p"
    if f == "vop3":
        return "vop3"
    if m.endswith("_e32"):
        return "e32"
    # VOP1/VOP2/VOPC written without suffix: the assembler promotes to VOP3 when e32 cannot encode it
    ops = inst.ops
    vop3_mods = {"clamp", "mul", "div", "omod", "op_sel"}
    if any(k in inst.mods for k in vop3_mods) or any(o.abs or o.neg for o in ops):
        return "vop3"
    srcs = [o for o in ops if not o.is_dst]
    dsts = [o for o in ops if o.is_dst]
    if f in ("vop2", "vopc"):
        # src1 (and later) must be a VGPR in e32 (except the trailing vcc of v_cndmask / v_addc)
        for o in srcs[1:]:
            if o.role == "vcc" or (o.kind == "reg" and o.reg.file == "vcc"):
                continue
            if not (o.kind == "reg" and o.reg.file in ("v", "a")):
                return "vop3"
        for o in dsts:
            if o.kind == "reg" and o.reg.file == "s":
                return "vop3"
    return "e32"


def model_encoding_findings(k: Kernel, inst: Inst) -> list[Finding]:
    """Model-based CS-VOP3-LITERAL / CS-CONST-BUS / CS-REG-ALIGN / CS-DPP-SRC for one instruction."""
    out: list[Finding] = []
    m = inst.mnem
    if k.dialect == "objdump":
        return out          # already-assembled bytes: encoding legality is given
    enc = encoding_of(inst)
    if re.match(r"v_(madmk|madak|fmamk|fmaak)", m):
        enc = "e32"         # VOP2 forms with an extra literal operand
    srcs = [o for o in inst.ops if not o.is_dst]
    if m.startswith("v_"):
        lits = [o for o in srcs if o.kind in ("imm", "expr") and not (o.kind == "imm" and is_inline(o.value))]
        if lits and enc in ("vop3", "vop3p") and not m.startswith(("v_readlane", "v_writelane")):
            out.append(mk("CS-VOP3-LITERAL", k, inst, f"{enc.upper()} encoding with literal operand "
                          f"{lits[0].text!r}", llvm.hint_for("literal operands are not supported")))
        elif lits and enc == "e32" and srcs and srcs[0] is not lits[0] and not re.match(r"v_(madmk|madak|fmamk|fmaak)", m) \
                and lits[0].role not in ("simm32",):
            out.append(mk("CS-VOP3-LITERAL", k, inst, f"literal {lits[0].text!r} not in src0 (VOP1/VOP2/VOPC take a "
                          f"literal only in src0)", llvm.hint_for("literal operands are not supported")))
        # constant bus
        scal = set()
        for o in srcs:
            if o.kind == "reg" and o.reg.file == "m0" and m.startswith("v_writelane"):
                continue    # gfx9: M0 as v_writelane lane select is exempt (llvm-mc probe const_bus_writelane_m0)
            if o.kind == "reg" and o.reg.file in SCALAR_FILES:
                scal.add((o.reg.file, o.reg.lo))
            elif o.kind in ("imm", "expr") and not (o.kind == "imm" and is_inline(o.value)):
                scal.add(("lit", str(o.value if o.kind == "imm" else o.text)))
        if any(role == "vcc_impl" for _, role in inst.reads):
            scal.add(("vcc", 0))
        if enc in ("dpp",) and any(o.kind == "reg" and o.reg.file in SCALAR_FILES for o in srcs if o.role != "vcc"):
            out.append(mk("CS-DPP-SRC", k, inst, "DPP source operand is not a VGPR", llvm.hint_for("invalid operand"),
                          severity="error"))
        if len(scal) > 1:
            out.append(mk("CS-CONST-BUS", k, inst, f"{len(scal)} scalar values on the constant bus "
                          f"({', '.join(sorted(a if a != 'lit' else 'literal' for a, _ in scal))})",
                          llvm.hint_for("constant bus")))
    # alignment (gfx90a+): 64-bit+ VGPR/AGPR tuples even; SGPR pairs even, >=4 dwords 4-aligned
    for o in inst.ops:
        if o.kind != "reg":
            continue
        r = o.reg
        if r.file in ("v", "a") and r.n >= 2 and r.lo % 2:
            out.append(mk("CS-REG-ALIGN", k, inst, f"{r} starts on an odd register", llvm.hint_for("64 bit aligned")))
        elif r.file == "s" and r.n == 2 and r.lo % 2:
            out.append(mk("CS-REG-ALIGN", k, inst, f"{r} starts on an odd SGPR", llvm.hint_for("register alignment")))
        elif r.file == "s" and r.n >= 4 and r.lo % 4:
            out.append(mk("CS-REG-ALIGN", k, inst, f"{r} not 4-aligned", llvm.hint_for("register alignment")))
    return out


# ------------------------------------------------------------------------------------------------ descriptor
def desc_get(k: Kernel, key: str, default=None):
    return k.descriptor.get(key, default)


def initial_sgprs(k: Kernel) -> tuple[set[int], dict[int, str]]:
    """SGPRs initialised at wave launch (LLVM AMDGPUUsage 'Initial Kernel Execution State')."""
    d = k.descriptor
    names: dict[int, str] = {}
    n = 0
    order = [("amdhsa_user_sgpr_private_segment_buffer", 4, "private_segment_buffer"),
             ("amdhsa_user_sgpr_dispatch_ptr", 2, "dispatch_ptr"), ("amdhsa_user_sgpr_queue_ptr", 2, "queue_ptr"),
             ("amdhsa_user_sgpr_kernarg_segment_ptr", 2, "kernarg_segment_ptr"),
             ("amdhsa_user_sgpr_dispatch_id", 2, "dispatch_id"),
             ("amdhsa_user_sgpr_flat_scratch_init", 2, "flat_scratch_init"),
             ("amdhsa_user_sgpr_private_segment_size", 1, "private_segment_size")]
    for key, cnt, nm in order:
        if int(d.get(key, 0) or 0):
            for i in range(cnt):
                names[n + i] = nm
            n += cnt
    pre = int(d.get("amdhsa_user_sgpr_kernarg_preload_length", 0) or 0)
    for i in range(pre):
        names[n + i] = f"kernarg_preload[{i}]"
    n += pre
    if "amdhsa_user_sgpr_count" in d:
        n = max(n, int(d["amdhsa_user_sgpr_count"]))
    for key, nm in [("amdhsa_system_sgpr_workgroup_id_x", "workgroup_id_x"),
                    ("amdhsa_system_sgpr_workgroup_id_y", "workgroup_id_y"),
                    ("amdhsa_system_sgpr_workgroup_id_z", "workgroup_id_z"),
                    ("amdhsa_system_sgpr_workgroup_info", "workgroup_info"),
                    ("amdhsa_system_sgpr_private_segment_wavefront_offset", "private_segment_wave_offset")]:
        default = 1 if key.endswith("workgroup_id_x") else 0
        if int(d.get(key, default) or 0):
            names[n] = nm
            n += 1
    return set(range(n)), names


def kernarg_ptr_sgpr(k: Kernel) -> int | None:
    d = k.descriptor
    if not int(d.get("amdhsa_user_sgpr_kernarg_segment_ptr", 0) or 0):
        return None
    n = 0
    for key, cnt in [("amdhsa_user_sgpr_private_segment_buffer", 4), ("amdhsa_user_sgpr_dispatch_ptr", 2),
                     ("amdhsa_user_sgpr_queue_ptr", 2)]:
        if int(d.get(key, 0) or 0):
            n += cnt
    return n


def workgroup_size(k: Kernel, launch: dict | None = None) -> tuple[int | None, bool]:
    """(threads per workgroup, exact?) — exact when the launch block size is known."""
    if launch:
        for key in ("block", "block_size", "workgroup_size", "wg", "threads"):
            v = launch.get(key)
            if isinstance(v, int):
                return v, True
            if isinstance(v, (list, tuple)) and v and all(isinstance(x, int) for x in v):
                p = 1
                for x in v:
                    p *= x
                return p, True
    mf = k.metadata.get(".max_flat_workgroup_size") if k.metadata else None
    return (int(mf), False) if mf else (None, False)


# ------------------------------------------------------------------------------------------------ value ranges
TOP = None


@dataclass(frozen=True)
class Iv:
    lo: int
    hi: int
    exact: bool = False      # both bounds attained by some lane / wave

    @staticmethod
    def const(c):
        c &= 0xFFFFFFFF
        return Iv(c, c, True)


FULL = Iv(0, 0xFFFFFFFF, False)


def _join(a: Iv | None, b: Iv | None) -> Iv | None:
    if a is None or b is None:
        return None
    return Iv(min(a.lo, b.lo), max(a.hi, b.hi), False)


def _clamp(lo, hi, exact) -> Iv | None:
    if lo < 0 or hi > 0xFFFFFFFF:
        return None
    return Iv(lo, hi, exact)


def range_transfer(inst: Inst, get) -> dict[tuple[str, int], Iv | None]:
    """Interval transfer for common integer ops; returns {unit: Iv|None(unknown)} for written 32-bit units."""
    m = re.sub(r"_e(32|64)$", "", inst.mnem)
    dst = [o for o in inst.ops if o.is_dst and o.kind == "reg"]
    srcs = [o for o in inst.ops if not o.is_dst]
    out: dict = {}
    for r, _ in inst.writes:
        for u in r.units():
            out[u] = None
    if not dst or dst[0].reg.n != 1 or dst[0].reg.file not in ("v", "s"):
        return out

    def val(o):
        if o.kind == "imm" and isinstance(o.value, int):
            return Iv.const(o.value)
        if o.kind == "reg" and o.reg.n == 1 and o.reg.file in ("v", "s"):
            return get((o.reg.file, o.reg.lo))
        return None
    vs = [val(o) for o in srcs]
    res: Iv | None = None
    try:
        if m in ("v_mov_b32", "s_mov_b32", "s_movk_i32", "v_readfirstlane_b32", "v_readlane_b32") and vs and vs[0]:
            res = vs[0]
        elif m in ("v_add_u32", "s_add_u32", "s_add_i32", "v_add_co_u32") and len(vs) >= 2 and vs[0] and vs[1]:
            res = _clamp(vs[0].lo + vs[1].lo, vs[0].hi + vs[1].hi,
                         (vs[0].exact and vs[1].lo == vs[1].hi) or (vs[1].exact and vs[0].lo == vs[0].hi))
        elif m in ("v_add3_u32",) and len(vs) >= 3 and all(vs[:3]):
            consts = sum(1 for x in vs[:3] if x.lo == x.hi)
            res = _clamp(sum(x.lo for x in vs[:3]), sum(x.hi for x in vs[:3]),
                         consts >= 2 and all(x.exact for x in vs[:3]))
        elif m in ("v_sub_u32", "s_sub_u32") and len(vs) >= 2 and vs[0] and vs[1]:
            res = _clamp(vs[0].lo - vs[1].hi, vs[0].hi - vs[1].lo, vs[0].exact and vs[1].lo == vs[1].hi)
        elif m in ("v_lshlrev_b32",) and len(vs) >= 2 and vs[0] and vs[1] and vs[0].lo == vs[0].hi:
            sh = vs[0].lo & 31
            res = _clamp(vs[1].lo << sh, vs[1].hi << sh, vs[1].exact)
        elif m in ("s_lshl_b32",) and len(vs) >= 2 and vs[0] and vs[1] and vs[1].lo == vs[1].hi:
            sh = vs[1].lo & 31
            res = _clamp(vs[0].lo << sh, vs[0].hi << sh, vs[0].exact)
        elif m in ("v_lshrrev_b32",) and len(vs) >= 2 and vs[0] and vs[1] and vs[0].lo == vs[0].hi:
            sh = vs[0].lo & 31
            res = Iv(vs[1].lo >> sh, vs[1].hi >> sh, vs[1].exact)
        elif m in ("s_lshr_b32",) and len(vs) >= 2 and vs[0] and vs[1] and vs[1].lo == vs[1].hi:
            sh = vs[1].lo & 31
            res = Iv(vs[0].lo >> sh, vs[0].hi >> sh, vs[0].exact)
        elif m in ("v_and_b32", "s_and_b32") and len(vs) >= 2:
            c = next((x for x in vs[:2] if x and x.lo == x.hi), None)
            o = vs[1] if c is vs[0] else vs[0]
            if c is not None:
                hi = c.lo if o is None else min(c.lo, o.hi)
                ex = o is not None and o.exact and o.hi <= c.lo and (c.lo + 1) & c.lo == 0 and o.lo == 0
                res = Iv(0, hi, ex or (o is not None and o.exact and o.hi <= c.lo and o.lo == 0 and
                                       (c.lo + 1) & c.lo == 0))
        elif m in ("v_or_b32", "s_or_b32") and len(vs) >= 2 and vs[0] and vs[1]:
            hi = (1 << max(vs[0].hi, vs[1].hi).bit_length()) - 1 if max(vs[0].hi, vs[1].hi) else 0
            res = Iv(max(vs[0].lo, vs[1].lo), min(0xFFFFFFFF, hi | vs[0].hi | vs[1].hi), False)
        elif m in ("v_mul_u32_u24", "v_mul_lo_u32", "s_mul_i32") and len(vs) >= 2 and vs[0] and vs[1]:
            res = _clamp(vs[0].lo * vs[1].lo, vs[0].hi * vs[1].hi,
                         (vs[0].exact and vs[1].lo == vs[1].hi) or (vs[1].exact and vs[0].lo == vs[0].hi))
        elif m in ("v_mad_u32_u24",) and len(vs) >= 3 and all(vs[:3]):
            res = _clamp(vs[0].lo * vs[1].lo + vs[2].lo, vs[0].hi * vs[1].hi + vs[2].hi,
                         sum(1 for x in vs[:3] if x.lo == x.hi) >= 2 and all(x.exact for x in vs[:3]))
        elif m in ("v_lshl_add_u32",) and len(vs) >= 3 and all(vs[:3]) and vs[1].lo == vs[1].hi:
            sh = vs[1].lo & 31
            res = _clamp((vs[0].lo << sh) + vs[2].lo, (vs[0].hi << sh) + vs[2].hi,
                         (vs[0].exact and vs[2].lo == vs[2].hi) or (vs[2].exact and vs[0].lo == vs[0].hi))
        elif m in ("v_lshl_or_b32",) and len(vs) >= 3 and all(vs[:3]) and vs[1].lo == vs[1].hi:
            sh = vs[1].lo & 31
            a = _clamp(vs[0].lo << sh, vs[0].hi << sh, False)
            if a:
                hi = a.hi | ((1 << vs[2].hi.bit_length()) - 1 if vs[2].hi else 0)
                res = _clamp(a.lo, hi + vs[2].hi, False)
        elif m in ("v_bfe_u32", "s_bfe_u32") and len(vs) >= 3 and vs[2] and vs[2].lo == vs[2].hi:
            res = Iv(0, (1 << (vs[2].lo & 31)) - 1, False)
        elif m in ("v_max_u32", "s_max_u32") and len(vs) >= 2 and vs[0] and vs[1]:
            res = Iv(max(vs[0].lo, vs[1].lo), max(vs[0].hi, vs[1].hi), False)
        elif m in ("v_min_u32", "s_min_u32") and len(vs) >= 2 and vs[0] and vs[1]:
            res = Iv(min(vs[0].lo, vs[1].lo), min(vs[0].hi, vs[1].hi), False)
        elif m in ("v_cndmask_b32", "s_cselect_b32") and len(vs) >= 2:
            res = _join(vs[0], vs[1])
    except (TypeError, ValueError):
        res = None
    u = (dst[0].reg.file, dst[0].reg.lo)
    out[u] = res
    return out


def value_ranges(k: Kernel, v0: Iv | None, sgpr_init: dict[int, Iv]) -> list[dict]:
    """Forward interval analysis; returns the state *before* each instruction (dict unit->Iv, missing = unknown)."""
    n = len(k.insts)
    before: list[dict | None] = [None] * n
    if not k.blocks:
        return [{}] * n
    entry: dict = {}
    if v0 is not None:
        entry[("v", 0)] = v0
    for s, iv in sgpr_init.items():
        entry[("s", s)] = iv
    in_state: dict[int, dict] = {0: entry}
    visits: dict[int, int] = {}
    work = [0]
    while work:
        b = work.pop(0)
        st = dict(in_state[b])
        blk = k.blocks[b]
        for i in range(blk.start, blk.end):
            before[i] = dict(st)
            upd = range_transfer(k.insts[i], st.get)
            for u, iv in upd.items():
                if iv is None:
                    st.pop(u, None)
                else:
                    st[u] = iv
        for s in blk.succs:
            old = in_state.get(s)
            if old is None:
                new = dict(st)
            else:
                new = {u: _join(old[u], st[u]) for u in old if u in st}
                new = {u: v for u, v in new.items() if v is not None}
                visits[s] = visits.get(s, 0) + 1
                if visits[s] > 3:   # widen: drop anything still changing
                    new = {u: v for u, v in new.items() if old.get(u) == v}
            if old is None or new != old:
                in_state[s] = new
                if s not in work:
                    work.append(s)
    return [b if b is not None else {} for b in before]


DS_NO_MEM = ("ds_bpermute", "ds_permute", "ds_swizzle", "ds_nop")


def ds_access(inst: Inst) -> tuple[int, int, int] | None:
    """(min extra offset, max extra offset, bytes) of a DS memory access relative to vaddr."""
    m = inst.mnem
    if not m.startswith("ds_") or m.startswith(DS_NO_MEM) or "gds" in inst.mods:
        return None
    mm = re.search(r"_b(\d+)$|_([ui])(8|16|32|64)$|_(f|i|u)(32|64)$", m)
    bits = 32
    if mm:
        g = [x for x in mm.groups() if x and x.isdigit()]
        bits = int(g[-1]) if g else 32
    if "_b128" in m:
        bits = 128
    if "_b96" in m:
        bits = 96
    nbytes = max(1, bits // 8)
    if "read2" in m or "write2" in m:
        el = nbytes
        stride = 64 * el if "st64" in m else el
        o0 = int(inst.mods.get("offset0", 0) or 0)
        o1 = int(inst.mods.get("offset1", 0) or 0)
        return min(o0, o1) * stride, max(o0, o1) * stride, el
    off = inst.mods.get("offset", 0) or 0
    try:
        off = int(str(off), 0)
    except ValueError:
        off = 0
    return off, off, nbytes


# ------------------------------------------------------------------------------------------------ checks
YAML_RESERVED = {"y", "n", "yes", "no", "on", "off", "true", "false", "null", "~", ""}


def check_kernargs(k: Kernel, raw_lines: list[str]) -> list[Finding]:
    out = []
    md = k.metadata or {}
    args = md.get(".args") or []
    # names: inspect the raw YAML text too (YAML already turned 'y' into True)
    for a in args:
        nm = a.get(".name")
        if nm is None:
            continue
        if isinstance(nm, bool) or nm is None or str(nm).strip().lower() in YAML_RESERVED:
            out.append(mk("CS-KERNARG-NAME", k, None, f"kernarg name {nm!r} parses as a YAML 1.1 bool/null",
                          "rename the argument (e.g. 'y' -> 'y_ptr'); hiprtc rejects the metadata (pitfall #13)"))
    for ln, l in enumerate(raw_lines, 1):
        mm = re.match(r"^\s*\.name:\s*(\S+)\s*$", l)
        if mm and mm.group(1).strip("'\"").lower() in YAML_RESERVED and mm.group(1)[0] not in "'\"":
            if not any(f.rule == "CS-KERNARG-NAME" for f in out):
                out.append(mk("CS-KERNARG-NAME", k, None, f"line {ln}: kernarg name {mm.group(1)!r} is a YAML 1.1 "
                              f"bool/null word", "rename the argument (pitfall #13)"))
    seg = md.get(".kernarg_segment_size")
    spans = []
    for a in args:
        try:
            off, sz = int(a.get(".offset", 0)), int(a.get(".size", 0))
        except (TypeError, ValueError):
            continue
        kind = str(a.get(".value_kind", ""))
        spans.append((off, sz, str(a.get(".name")), kind))
        if kind in ("global_buffer", "dynamic_shared_pointer") and off % 8:
            out.append(mk("CS-KERNARG-LAYOUT", k, None, f"pointer arg {a.get('.name')!r} at offset {off} is not "
                          f"8-byte aligned (non-standard ABI; works with a launcher that packs by the "
                          f"metadata offsets, and SMEM needs only dword alignment)", severity="info"))
        elif kind == "by_value" and sz in (2, 4, 8) and off % min(sz, 4):
            out.append(mk("CS-KERNARG-LAYOUT", k, None, f"by_value arg {a.get('.name')!r} (size {sz}) at offset "
                          f"{off} is not dword aligned (s_load needs dword-aligned offsets)", severity="warn"))
    spans.sort()
    for (o1, s1, n1, _), (o2, s2, n2, _) in zip(spans, spans[1:]):
        if o1 + s1 > o2:
            out.append(mk("CS-KERNARG-LAYOUT", k, None, f"kernargs {n1!r} [{o1},{o1 + s1}) and {n2!r} [{o2},"
                          f"{o2 + s2}) overlap"))
    if seg is not None and spans:
        end = max(o + s for o, s, _, _ in spans)
        if int(seg) < end:
            out.append(mk("CS-KERNARG-LAYOUT", k, None, f".kernarg_segment_size {seg} < end of last arg {end}"))
    # s_load from the kernarg pointer beyond the segment
    kp = kernarg_ptr_sgpr(k)
    seg_sz = int(seg) if seg is not None else desc_get(k, "amdhsa_kernarg_size")
    if kp is not None and seg_sz:
        clobbered = False
        for inst in k.insts:
            if inst.mnem.startswith("s_load_dword") and len(inst.ops) >= 3 and not clobbered:
                base = inst.ops[1]
                if base.kind == "reg" and base.reg.file == "s" and base.reg.lo == kp:
                    off = inst.ops[2]
                    if off.kind == "imm" and isinstance(off.value, int):
                        nd = inst.ops[0].reg.n if inst.ops[0].kind == "reg" else 1
                        if off.value + 4 * nd > int(seg_sz) + (0 if nd == 1 else 4 * (nd - 1)) and off.value >= int(seg_sz):
                            out.append(mk("CS-KERNARG-LOAD", k, inst, f"loads kernarg bytes [{off.value},"
                                          f"{off.value + 4 * nd}) but the kernarg segment is {seg_sz} bytes",
                                          "add the argument with func.add_arg(...) or fix the offset (pitfall #4)"))
                        elif off.value + 4 * nd > int(seg_sz):
                            out.append(mk("CS-KERNARG-LOAD", k, inst, f"load [{off.value},{off.value + 4 * nd}) "
                                          f"extends past the {seg_sz}-byte kernarg segment (tail dwords are "
                                          f"unrelated memory)", severity="warn"))
            if any(r.file == "s" and r.lo <= kp + 1 and kp <= r.hi for r, _ in inst.writes):
                clobbered = True
    return out


def max_reg(k: Kernel, f: str) -> int:
    m = -1
    for inst in k.insts:
        for r, _ in inst.reads + inst.writes:
            if r.file == f:
                m = max(m, r.hi)
    return m


def check_budgets(k: Kernel) -> list[Finding]:
    out = []
    d = k.descriptor
    if not d:
        return out
    maxv, maxa, maxs = max_reg(k, "v"), max_reg(k, "a"), max_reg(k, "s")
    nfv = d.get("amdhsa_next_free_vgpr", d.get("_vgpr_alloc"))
    acc = d.get("amdhsa_accum_offset")
    nfs = d.get("amdhsa_next_free_sgpr")
    from_kd = bool(d.get("_from_kd"))
    alloc_v = None
    if nfv is not None:
        alloc_v = ((int(nfv) + 7) // 8) * 8
    if acc is not None:
        acc = int(acc)
        if acc % 4 or not 4 <= acc <= 256:
            out.append(mk("CS-ACCUM-OFFSET", k, None, f".amdhsa_accum_offset {acc} invalid (multiple of 4 in "
                          f"[4,256], <= next_free_vgpr {nfv})"))
    if maxv >= 0 and nfv is not None:
        lim = acc if (acc is not None and maxa >= 0) else int(nfv)
        if maxv + 1 > (alloc_v if not (acc is not None and maxa >= 0) else acc):
            out.append(mk("CS-VGPR-BUDGET", k, None, f"v{maxv} used but the descriptor allocates "
                          f"{'accum_offset=' + str(acc) if (acc is not None and maxa >= 0) else 'next_free_vgpr=' + str(nfv)}"
                          f" ({'ArchVGPRs end where AGPRs start' if (acc is not None and maxa >= 0) else 'granule 8 -> ' + str(alloc_v)})",
                          "raise .amdhsa_next_free_vgpr / accum_offset (superasm: allocate the register through the "
                          "kernel's vregs so the descriptor is derived from use)"))
        elif maxv + 1 > lim and not from_kd:
            out.append(mk("CS-VGPR-BUDGET", k, None, f"v{maxv} used but .amdhsa_next_free_vgpr={nfv} (works only "
                          f"because of the 8-register allocation granule)", severity="warn"))
    if maxa >= 0 and nfv is not None:
        base = acc if acc is not None else 0
        if base + maxa + 1 > (alloc_v or 0):
            out.append(mk("CS-AGPR-BUDGET", k, None, f"a{maxa} used: accum_offset {base} + {maxa + 1} AGPRs > "
                          f"allocated {alloc_v} VGPRs"))
    if maxs >= 0 and nfs is not None and maxs + 1 > int(nfs):
        # hardware allocates in granules of 8 (SGPR blocks); the extra VCC/FLAT_SCRATCH/XNACK SGPRs sit after
        out.append(mk("CS-SGPR-BUDGET", k, None, f"s{maxs} used but .amdhsa_next_free_sgpr={nfs}",
                      severity="error" if maxs + 1 > ((int(nfs) + 7) // 8) * 8 else "warn"))
    return out


def check_lds(k: Kernel, launch: dict | None) -> list[Finding]:
    out = []
    ds = [i for i in k.insts if ds_access(i) is not None]
    if not ds:
        return out
    lds = desc_get(k, "amdhsa_group_segment_fixed_size")
    if lds is None and k.metadata:
        lds = k.metadata.get(".group_segment_fixed_size")
    if lds is None:
        return out
    lds = int(lds)
    if lds == 0:
        # superasm kernels are launched with shared_mem=0 (no dynamic LDS); compiler output
        # (Triton/hipcc) may receive dynamic LDS at launch.
        sev = "error" if k.dialect == "superasm" else "info"
        out.append(mk("CS-LDS-UNDECLARED", k, ds[0], f"{len(ds)} LDS access(es) but group_segment_fixed_size is 0"
                      + ("" if sev == "error" else " (dynamic LDS passed at launch?)"),
                      "pass lds_size=... to the kernel / set .amdhsa_group_segment_fixed_size (pitfall #25)",
                      severity=sev))
        return out
    wg, exact_wg = workgroup_size(k, launch)
    wid = int(desc_get(k, "amdhsa_system_vgpr_workitem_id", 0) or 0)
    v0 = Iv(0, wg - 1, True) if (wg and wid == 0) else None
    init_s, names = initial_sgprs(k)
    rng = value_ranges(k, v0, {})
    from .dataflow import exec_state
    ex = exec_state(k)
    for inst in ds:
        acc = ds_access(inst)
        vaddr = next((o for o in inst.ops if o.role == "vaddr" and o.kind == "reg"), None)
        if vaddr is None:
            continue
        iv = rng[inst.idx].get((vaddr.reg.file, vaddr.reg.lo))
        if iv is None or iv.hi >= 1 << 31:
            continue
        lo = iv.lo + acc[0]
        hi = iv.hi + acc[1] + acc[2]
        if lo + acc[2] > lds:
            out.append(mk("CS-LDS-BOUND", k, inst, f"every lane accesses LDS at >= {lo} but the kernel declares "
                          f"{lds} bytes", "raise lds_size to cover every use (pitfall #25)", addr_range=[lo, hi]))
        elif hi > lds:
            sev = "error" if (iv.exact and exact_wg and ex[inst.idx] == "full") else "warn"
            if ex[inst.idx] != "full" and sev == "warn":
                sev = "info"     # EXEC restricted here: the active lanes' addresses are not modelled
            rule = "CS-LDS-BOUND" if sev == "error" else "CS-LDS-MAYBE"
            if sev == "info":
                rule = "CS-LDS-MAYBE"
            out.append(mk(rule, k, inst, f"LDS access range [{lo}, {hi}) exceeds the declared {lds} bytes "
                          f"(address range {'attained' if iv.exact else 'upper bound'} from the workitem id "
                          f"{'and launch size' if exact_wg else '(max_flat_workgroup_size)'})",
                          "raise lds_size to cover every use (pitfall #25)", severity=sev, addr_range=[lo, hi]))
    return out


def check_uninit(k: Kernel) -> list[Finding]:
    """Must-define dataflow over register units; report reads not defined on every path."""
    out = []
    if not k.blocks or not k.descriptor:
        return out
    init_s, names = initial_sgprs(k)
    wid = int(desc_get(k, "amdhsa_system_vgpr_workitem_id", 0) or 0)
    init = {("s", i) for i in init_s} | {("v", 0)} | {("exec", 0), ("exec", 1)}
    if wid and k.dialect == "objdump":
        init |= {("v", 1), ("v", 2)}
    n_blocks = len(k.blocks)

    def transfer(b, st):
        st = set(st)
        for inst in k.block_insts(k.blocks[b]):
            for r, _ in inst.writes:
                st.update(r.units())
        return st

    def solve(meet):
        IN: list = [None] * n_blocks
        IN[0] = set(init)
        changed, it = True, 0
        while changed and it < 50:
            changed = False
            it += 1
            for b in range(1, n_blocks):
                ps = [p for p in k.blocks[b].preds if IN[p] is not None]
                if not ps:
                    continue
                new = None
                for p in ps:
                    o = transfer(p, IN[p])
                    new = o if new is None else meet(new, o)
                if IN[b] is None or new != IN[b]:
                    IN[b] = new
                    changed = True
        return IN
    IN = solve(lambda a, b: a & b)          # must-defined
    MAY = solve(lambda a, b: a | b)         # may-defined
    reported = set()
    for b in range(n_blocks):
        if IN[b] is None:
            continue
        st = set(IN[b])
        may = set(MAY[b] or ())
        for inst in k.block_insts(k.blocks[b]):
            for r, role in inst.reads:
                if r.file not in ("v", "s", "a", "vcc", "m0") or role in ("d0",) and (
                        "_d16" in inst.mnem or "writelane" in inst.mnem or "_sdwa" in inst.mnem):
                    continue
                missing = [u for u in r.units() if u not in st]
                if missing and _self_cancelling(inst):
                    missing = []          # v_xor_b32 v1, v1, v1 / v_sub_u32 v1, v1, v1: result independent of v1
                if missing:
                    key = (missing[0], inst.idx)
                    if missing[0] in reported:
                        continue
                    reported.add(missing[0])
                    f, i = missing[0]
                    if f == "s" and i < 16 and i not in init_s:
                        out.append(mk("CS-USER-SGPR", k, inst, f"s{i} is read but the descriptor initialises only "
                                      f"{', '.join(f's{j}={nm}' for j, nm in sorted(names.items())) or 'no SGPRs'}",
                                      "enable the system SGPR (e.g. .amdhsa_system_sgpr_workgroup_id_y) or load "
                                      "the value"))
                    elif missing[0] not in may:
                        out.append(mk("CS-UNINIT-READ", k, inst, f"{f}{i} is read but no path from the kernel entry "
                                      f"writes it first", "initialise the register (or it is intentionally garbage)"))
                    else:
                        out.append(mk("CS-UNINIT-READ", k, inst, f"{f}{i} is not written on every path before this "
                                      f"read (fine if the paths are correlated, e.g. same branch condition)",
                                      severity="info"))
            for r, _ in inst.writes:
                st.update(r.units())
                may.update(r.units())
    return out


_CANCEL = ("_xor_b32", "_xor_b64", "_sub_u32", "_sub_i32", "_sub_f32", "_subrev_u32", "_sub_co_u32",
           "_subrev_co_u32")


def _self_cancelling(inst) -> bool:
    """x ^ x / x - x with both sources the same register: the result does not depend on the (garbage) value."""
    if not inst.mnem.endswith(_CANCEL) and not any(inst.mnem.endswith(c + "_e32") or inst.mnem.endswith(c + "_e64")
                                                   for c in _CANCEL):
        return False
    srcs = [o for o in inst.ops if not o.is_dst and o.kind == "reg"]
    return len(srcs) == 2 and srcs[0].text == srcs[1].text and not (srcs[0].neg or srcs[0].abs or srcs[1].neg
                                                                    or srcs[1].abs)


def check_misc(k: Kernel) -> list[Finding]:
    out = []
    d = k.descriptor
    has_f32 = any(re.match(r"v_(add|sub|mul|fma|fmac|mad|max|min|div|rcp|exp|log|sqrt)\w*_f32", i.mnem) for i in k.insts)
    if d and has_f32 and int(d.get("amdhsa_float_denorm_mode_32", 0) or 0) == 0 and k.dialect == "superasm":
        out.append(mk("CS-FLOAT-MODE", k, None, "FP32 denormals are flushed (.amdhsa_float_denorm_mode_32 = 0, the "
                      "default); Triton/hipcc code objects use 3",
                      "func.codeobject['amdhsa_kernel']['amdhsa_float_denorm_mode_32'] = 3 when bit-exactness vs a "
                      "denormal-preserving source matters (pitfall #15/#33)"))
    for i in k.insts:
        if i.mnem.startswith("s_setreg") and any("MODE" in o.text.upper() for o in i.ops):
            out.append(mk("CS-SETREG-MODE", k, i, "MODE register changed at run time"))
    return out


def check(af, k: Kernel, launch: dict | None = None, mc: llvm.McResult | None = None) -> list[Finding]:
    out: list[Finding] = []
    # encoding-level: llvm-mc is ground truth when available
    mc_err_lines = {}
    if mc is not None and mc.ran:
        for ln, msg in mc.errors:
            mc_err_lines.setdefault(ln, msg)
    for inst in k.insts:
        fs = model_encoding_findings(k, inst)
        if mc is not None and mc.ran:
            if inst.line in mc_err_lines:
                msg = mc_err_lines.pop(inst.line)
                if fs:
                    for f in fs:
                        f.message += f" [llvm-mc: {msg}]"
                    out.extend(fs[:1])
                else:
                    out.append(mk("CS-ASM", k, inst, f"llvm-mc: {msg}", llvm.hint_for(msg)))
            # model-only findings are dropped (the assembler accepted the line)
        else:
            out.extend(fs)
    kn = check_kernargs(k, af.text_lines if k.dialect != "objdump" else [])
    if mc is not None and mc.ran:
        for ln, msg in sorted(mc_err_lines.items()):
            name_f = next((f for f in kn if f.rule == "CS-KERNARG-NAME"), None)
            if "metadata" in msg and name_f is not None:
                name_f.message += f" [confirmed: llvm-mc line {ln}: {msg}]"
                continue
            if any(i.line == ln for i in k.insts) or len(af.kernels) == 1:
                out.append(Finding("CS-ASM", "error", k.name, ln, af.text_lines[ln - 1].strip() if ln <= len(af.text_lines) else "",
                                   f"llvm-mc: {msg}", llvm.hint_for(msg)))
    out += check_budgets(k)
    out += kn
    out += check_lds(k, launch)
    out += check_uninit(k)
    out += check_misc(k)
    return out
