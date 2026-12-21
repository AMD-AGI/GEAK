# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""gfx942 software-managed hazards (missing wait states / s_nop), rules HZ-* in rules.py.

Model (same as LLVM's GCNHazardRecognizer): every instruction between producer A and consumer B is one wait state,
``s_nop N`` is N+1 (N = imm[3:0]); the distance is the MINIMUM over all CFG paths from the nearest matching producer
on that path (loops and branches are followed backwards, bounded by the largest requirement, 19).
Required wait states come from LLVM probes (llc -mcpu=gfx942; per-MFMA table in data/mfma_wait_states.json), cross-checked
against the ISA manual §4.5 / §7.5; where the manual is laxer than LLVM (lane-mask / carry-in reads after a VALU
SGPR write, same-opcode DOT accumulate) the finding is a warn unless the ISA's own number is violated.

``write_fixed`` inserts the minimum ``s_nop`` before each consumer (``--fix out.s``).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from . import isa_model as I
from .parse import Inst, Kernel, Reg
from .rules import Finding, mk

DATA = Path(__file__).resolve().parent / "data"


@lru_cache(maxsize=1)
def mfma_table() -> dict:
    """MFMA opcode -> {column: wait states} from data/mfma_wait_states.json (gfx942, measured with llc)."""
    d = json.loads((DATA / "mfma_wait_states.json").read_text())
    cols = d["columns"]
    return {m: {c: v for c, v in zip(cols, row) if v is not None} for m, row in d["mfma"].items()}


def mfma_row(m: str) -> dict:
    t = mfma_table()
    row = t.get(m) or t.get(re.sub(r"_e64$", "", m))
    if row is None:
        # unknown MFMA: conservative 16-pass XDL numbers (ISA Table 37 maximum)
        row = {"class": "xdl", "passes": 16, "valu_read": 19, "valu_write": 19, "vmem_read": 19, "ds_read": 19,
               "srcC_exact": 0, "srcAB": 19, "srcC_war_valu_write": 15, "srcC_overlap": 17, "unknown": True}
    return row


def mfma_req(row: dict, cls: str) -> int:
    v = row.get(cls)
    if v is None or (cls == "srcC_overlap" and row.get("dst", 4) <= 2):
        p = row.get("passes", 16)
        v = {"srcC_overlap": p + 1 if row.get("class") == "xdl" else p}.get(cls, row.get("valu_read", p + 3))
    return int(v)


def wait_states(inst: Inst) -> int:
    if inst.mnem == "s_nop":
        v = inst.ops[0].value if inst.ops and inst.ops[0].kind == "imm" else 0
        return (int(v) & 0xF) + 1
    return 1


def is_dpp(inst: Inst) -> bool:
    return inst.mnem.endswith("_dpp") or any(k in inst.mods for k in (
        "quad_perm", "row_shl", "row_shr", "row_ror", "row_mirror", "row_half_mirror", "row_bcast", "wave_shl",
        "wave_rol", "wave_shr", "wave_ror"))


def is_valu(i: Inst) -> bool:
    return i.mnem.startswith("v_")


def writes_overlap(a: Inst, r: Reg, files=None) -> Reg | None:
    for w, _ in a.writes:
        if w.overlaps(r) and (files is None or w.file in files):
            return w
    return None


def hwreg_id(inst: Inst) -> str | None:
    for o in inst.ops:
        m = re.search(r"hwreg\(\s*([A-Z_0-9]+|\d+)", o.text, re.I)
        if m:
            return m.group(1).upper()
    return None


# --------------------------------------------------------------------------------------------- path search
def path_search(k: Kernel, b_idx: int, pred, limit: int):
    """Nearest instruction A (per backward CFG path) with pred(A) true, within `limit` wait states.
    Returns {a_idx: min wait states between A and B}."""
    found: dict[int, int] = {}
    best: dict[int, int] = {}
    if not k.blocks:
        return found
    stack = [(b_idx - 1, 0, k.block_of[b_idx])]
    steps = 0
    while stack:
        i, d, blk = stack.pop()
        steps += 1
        if steps > 20000:
            break
        b = k.blocks[blk]
        if i < b.start:
            for p in b.preds:
                pb = k.blocks[p]
                if pb.end > pb.start:
                    stack.append((pb.end - 1, d, p))
            continue
        if best.get(i, 1 << 30) <= d:
            continue
        best[i] = d
        a = k.insts[i]
        if pred(a):
            if d < found.get(i, 1 << 30):
                found[i] = d
            continue
        nd = d + wait_states(a)
        if nd >= limit:
            continue
        stack.append((i - 1, nd, blk))
    return found


# --------------------------------------------------------------------------------------------- rules
SGPR_FILES = ("s", "vcc")


def _v_reads(b: Inst, roles=None):
    return [(r, ro) for r, ro in b.reads if r.file in ("v", "a") and (roles is None or ro in roles)]


def _v_writes(b: Inst):
    return [(r, ro) for r, ro in b.writes if r.file in ("v", "a")]


def window(k: Kernel, b_idx: int, limit: int = 20) -> dict[int, int]:
    """All instructions within `limit` wait states before b (min distance over paths)."""
    best: dict[int, int] = {}
    if not k.blocks:
        return best
    stack = [(b_idx - 1, 0, k.block_of[b_idx])]
    while stack:
        i, d, blk = stack.pop()
        b = k.blocks[blk]
        if i < b.start:
            for p in b.preds:
                pb = k.blocks[p]
                if pb.end > pb.start:
                    stack.append((pb.end - 1, d, p))
            continue
        if best.get(i, 1 << 30) <= d:
            continue
        best[i] = d
        nd = d + wait_states(k.insts[i])
        if nd < limit:
            stack.append((i - 1, nd, blk))
    return best


def check(af, k: Kernel, launch: dict | None = None) -> list[Finding]:
    out: list[Finding] = []
    seen: set = set()
    _search = path_search

    def search(k_, b_idx, pred, limit, _win={}):  # noqa: B006 — per-call cache below
        # quick reject: no candidate producer within the window -> nothing to find
        w = _win.get(b_idx)
        if w is None:
            _win.clear()
            w = _win[b_idx] = window(k_, b_idx, 20)
        if not any(pred(k_.insts[i]) for i, d in w.items() if d < limit):
            return {}
        return _search(k_, b_idx, pred, limit)

    def report(rule, b: Inst, a_idx: int, d: int, need: int, msg: str, severity=None, **data):
        key = (rule, b.idx, a_idx)
        if key in seen:
            return
        seen.add(key)
        a = k.insts[a_idx]
        f = mk(rule, k, b, f"{msg}: {d} wait state(s) since line {a.line} `{a.text.strip()[:70]}`, need {need} "
               f"(insert s_nop {need - d - 1})" if need - d - 1 <= 15 else
               f"{msg}: {d} wait state(s) since line {a.line}, need {need}", f"s_nop {need - d - 1} before this "
               f"instruction" + (f" ({b.src_loc})" if b.src_loc else ""), severity=severity,
               missing=need - d, producer_line=a.line, need=need, have=d)
        out.append(f)

    def run(b: Inst, rule: str, regs, pred_for_reg, need_fn, msg, limit=None, severity_fn=None):
        for r in regs:
            lim = limit or 20
            hits = search(k, b.idx, lambda a, r=r: pred_for_reg(a, r), lim)
            for a_idx, d in hits.items():
                need = need_fn(k.insts[a_idx], r)
                if need is None or d >= need:
                    continue
                sev = severity_fn(k.insts[a_idx], r, d) if severity_fn else None
                report(rule, b, a_idx, d, need, msg, severity=sev)

    for b in k.insts:
        m = b.mnem
        bv = is_valu(b)
        mfma_b = I.is_mfma(m)
        # ---- VALU VGPR write -> v_readlane / v_readfirstlane source
        if I.is_lane_read(m):
            regs = [r for r, ro in b.reads if r.file == "v" and ro in ("vsrc0", "vsrc", "src0")]
            run(b, "HZ-VALU-VGPR-LANEREAD", regs,
                lambda a, r: is_valu(a) and not I.is_mfma(a.mnem) and writes_overlap(a, r),
                lambda a, r: 1, "VALU result read by a lane op")
        # ---- lane select SGPR / EXEC for readlane / writelane
        if I.is_lane_op(m):
            regs = [r for r, ro in b.reads if r.file in SGPR_FILES and ro == "ssrc1"]
            run(b, "HZ-VALU-SGPR-LANESEL", regs, lambda a, r: is_valu(a) and writes_overlap(a, r),
                lambda a, r: 4, "lane select SGPR written by a VALU")
            run(b, "HZ-VALU-EXEC-LANE", [Reg("exec", 0, 1)],
                lambda a, r: is_valu(a) and writes_overlap(a, r), lambda a, r: 4, "EXEC written by a VALU (v_cmpx)")
        # ---- VALU SGPR write -> VMEM SGPR operand
        if I.is_vmem(m):
            regs = [r for r, ro in b.reads if r.file in SGPR_FILES]
            run(b, "HZ-VALU-SGPR-VMEM", regs, lambda a, r: is_valu(a) and writes_overlap(a, r),
                lambda a, r: 5, "VMEM SGPR operand written by a VALU")
        # ---- VALU SGPR/VCC write -> VALU reads it
        if bv and not mfma_b:
            const_regs, mask_regs = [], []
            for r, ro in b.reads:
                if r.file not in SGPR_FILES:
                    continue
                if I.is_lane_op(m) and ro == "ssrc1":
                    continue
                if ro == "vcc_impl" and m.startswith("v_div_fmas"):
                    continue
                if (ro in ("vcc", "ssrc2") and re.match(r"v_(cndmask|addc|subb|subbrev)", m)) or ro == "vcc_impl":
                    mask_regs.append(r)
                else:
                    const_regs.append(r)
            run(b, "HZ-VALU-SGPR-VALU", const_regs, lambda a, r: is_valu(a) and writes_overlap(a, r),
                lambda a, r: 2, "SGPR/VCC written by a VALU, read as a VALU constant")
            run(b, "HZ-VALU-SGPR-MASK", mask_regs, lambda a, r: is_valu(a) and writes_overlap(a, r),
                lambda a, r: 2, "SGPR/VCC written by a VALU, read as a lane mask / carry-in")
            ex = [r for r, ro in b.reads if r.file == "exec" and ro != "exec"]
            run(b, "HZ-VALU-EXEC-VALUREAD", ex, lambda a, r: is_valu(a) and writes_overlap(a, r),
                lambda a, r: 2, "EXEC written by a VALU, read as a VALU constant")
        if m.startswith("v_div_fmas"):
            run(b, "HZ-VALU-VCC-DIVFMAS", [Reg("vcc", 0, 1)], lambda a, r: is_valu(a) and writes_overlap(a, r),
                lambda a, r: 4, "VCC written by a VALU before v_div_fmas")
        # ---- DPP
        if bv and is_dpp(b):
            src0 = [r for r, ro in _v_reads(b) if ro in ("vsrc0", "vsrc", "src0")]
            rest = [r for r, ro in _v_reads(b) if ro not in ("d0", "vsrc0", "vsrc", "src0")]
            run(b, "HZ-VALU-VGPR-DPP", src0, lambda a, r: is_valu(a) and not I.is_mfma(a.mnem) and writes_overlap(a, r),
                lambda a, r: 2, "DPP permuted source (src0) written by a VALU")
            run(b, "HZ-DPP-SRC1", rest, lambda a, r: is_valu(a) and not I.is_mfma(a.mnem) and writes_overlap(a, r),
                lambda a, r: 2, "DPP non-permuted source written by a VALU (LLVM-conservative)")
            run(b, "HZ-VALU-EXEC-DPP", [Reg("exec", 0, 1)], lambda a, r: is_valu(a) and writes_overlap(a, r),
                lambda a, r: 5, "EXEC written by a VALU before a DPP op")
        # ---- trans -> non-trans VALU
        if bv and not I.is_trans(m):
            regs = [r for r, ro in _v_reads(b)]
            run(b, "HZ-TRANS-VALU", regs, lambda a, r: I.is_trans(a.mnem) and writes_overlap(a, r),
                lambda a, r: 1, "transcendental result consumed by a VALU")
            run(b, "HZ-DSTSEL-VALU", regs,
                lambda a, r: is_valu(a) and str(a.mods.get("dst_sel", "DWORD")).upper() not in ("DWORD", "6")
                and writes_overlap(a, r), lambda a, r: 1, "SDWA sub-dword result consumed by a VALU")
        # ---- store data overwrite
        vw = _v_writes(b)
        if vw:
            def store_pred(a, r):
                if not (I.is_store(a.mnem) or I.is_atomic(a.mnem)):
                    return False
                for rr, ro in a.reads:
                    if ro.startswith("vdata") and rr.n > 2 and rr.overlaps(r):
                        if I.is_mubuf(a.mnem):
                            so = next((o for o in a.ops if o.role == "soffset"), None)
                            if so is not None and so.kind == "reg":
                                return False
                        return True
                return False
            if bv:
                run(b, "HZ-STORE-DATA-VALU", [r for r, _ in vw], store_pred, lambda a, r: 2,
                    "VALU overwrites >64-bit store data")
            elif I.is_vmem(m) or I.is_ds(m):
                run(b, "HZ-STORE-DATA-WRITE", [r for r, _ in vw], store_pred, lambda a, r: 1,
                    "memory op overwrites >64-bit store data")
        # ---- s_setreg
        if m.startswith(("s_getreg", "s_setreg")):
            hid = hwreg_id(b)
            if hid:
                hits = search(k, b.idx, lambda a: a.mnem.startswith("s_setreg") and hwreg_id(a) == hid, 3)
                for a_idx, d in hits.items():
                    if d < 2:
                        report("HZ-SETREG-GETREG", b, a_idx, d, 2, f"s_setreg {hid} followed by {m}")
        # ---- M0 consumers
        if m.startswith(("s_sendmsg", "s_movrel", "ds_gws", "ds_write_addtid", "ds_read_addtid")) or (
                "lds" in b.mods and I.is_vmem(m)) or ("gds" in b.mods and m.startswith("ds_")):
            run(b, "HZ-M0-SALU", [Reg("m0", 0, 0)],
                lambda a, r: a.mnem.startswith("s_") and writes_overlap(a, r), lambda a, r: 1, "M0 written by SALU")
        # ---- MFMA producers (RAW / WAW / SrcC / SrcAB)
        touched = [(r, ro, "r") for r, ro in _v_reads(b)] + [(r, ro, "w") for r, ro in _v_writes(b)]
        if touched and (bv or I.is_vmem(m) or I.is_ds(m)):
            for r, ro, rw in touched:
                hits = search(k, b.idx, lambda a, r=r: I.is_mfma(a.mnem) and writes_overlap(a, r), 20)
                for a_idx, d in hits.items():
                    a = k.insts[a_idx]
                    row = mfma_row(a.mnem)
                    adst = next((w for w, wr in a.writes if w.file in ("v", "a")), None)
                    if mfma_b:
                        if rw == "w":
                            continue
                        if ro == "src2":
                            exact = adst is not None and adst == r and a.mnem == b.mnem
                            cls = "srcC_exact" if exact else "srcC_overlap"
                            rule = "HZ-MFMA-SRCC"
                        else:
                            cls, rule = "srcAB", "HZ-MFMA-SRCAB"
                    elif bv:
                        cls, rule = ("valu_read" if rw == "r" else "valu_write"), "HZ-MFMA-RAW"
                    elif I.is_ds(m):
                        cls, rule = ("ds_read" if rw == "r" else "valu_write"), "HZ-MFMA-RAW"
                    else:
                        cls, rule = ("vmem_read" if rw == "r" else "valu_write"), "HZ-MFMA-RAW"
                    need = mfma_req(row, cls)
                    if d < need:
                        report(rule, b, a_idx, d, need, f"MFMA ({row.get('passes')} passes, {row.get('class')}) "
                               f"result {'read' if rw == 'r' else 'overwritten'} [{cls}]")
            # WAR: VALU overwrites a register an in-flight MFMA reads as SrcC
            if bv:
                for r, ro in _v_writes(b):
                    def war_pred(a, r=r):
                        if not I.is_mfma(a.mnem):
                            return False
                        for rr, rro in a.reads:
                            if rro == "src2" and rr.overlaps(r):
                                return not writes_overlap(a, r)
                        return False
                    hits = search(k, b.idx, war_pred, 16)
                    for a_idx, d in hits.items():
                        need = mfma_req(mfma_row(k.insts[a_idx].mnem), "srcC_war_valu_write")
                        if d < need:
                            report("HZ-MFMA-SRCC-WAR", b, a_idx, d, need, "VALU overwrites an MFMA SrcC operand")
        if mfma_b:
            regs = [r for r, ro in _v_reads(b)]
            run(b, "HZ-VALU-VGPR-MFMA", regs,
                lambda a, r: is_valu(a) and not I.is_mfma(a.mnem) and writes_overlap(a, r),
                lambda a, r: 2, "MFMA operand written by a VALU")
            run(b, "HZ-VALU-EXEC-MFMA", [Reg("exec", 0, 1)], lambda a, r: is_valu(a) and writes_overlap(a, r),
                lambda a, r: 4, "EXEC written by a VALU before an MFMA")
        # ---- DOT (DL ops) producers
        if touched and (bv or I.is_vmem(m) or I.is_ds(m)):
            for r, ro, rw in touched:
                hits = search(k, b.idx, lambda a, r=r: I.is_dot(a.mnem) and writes_overlap(a, r), 4)
                for a_idx, d in hits.items():
                    a = k.insts[a_idx]
                    same = a.mnem == b.mnem
                    if same and rw == "r" and ro in ("src2", "d0"):
                        if d < 1:
                            report("HZ-DOT-RAW", b, a_idx, d, 1, "same-opcode DOT accumulate (LLVM needs 1, the "
                                   "ISA 0)", severity="warn")
                    elif d < 3:
                        report("HZ-DOT-RAW", b, a_idx, d, 3, "DOT result used by a different op / as SrcA/B")
    return out


# --------------------------------------------------------------------------------------------- --fix
def write_fixed(af, findings: list[Finding], out_path: str) -> int:
    """Insert the minimum s_nop before every consumer with a hazard finding (error or warn). Returns wait states."""
    need: dict[int, int] = {}
    for f in findings:
        if not f.rule.startswith("HZ-") or f.severity == "info" or f.line is None:
            continue
        miss = int(f.data.get("missing", 0))
        if miss > 0:
            need[f.line] = max(need.get(f.line, 0), miss)
    lines = list(af.text_lines)
    total = 0
    for ln in sorted(need, reverse=True):
        n = need[ln]
        total += n
        indent = re.match(r"^\s*", lines[ln - 1]).group(0) or "  "
        ins = []
        while n > 0:
            c = min(n, 16)
            ins.append(f"{indent}s_nop {c - 1}  // superasm_check --fix")
            n -= c
        lines[ln - 1:ln - 1] = ins
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return total
