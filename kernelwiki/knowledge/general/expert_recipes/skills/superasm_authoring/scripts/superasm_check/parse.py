# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""Parse gfx942 assembly into kernels / instructions / operands / basic blocks.

Dialects (auto-detected):
  * ``superasm`` — text emitted by superasm (``str(KernelFile)``, written as <stem>.s by the task's build script)
  * ``llvm``    — LLVM AsmPrinter output (Triton / hipcc ``.s``; ``;`` comments, ``.LBB`` labels)
  * ``objdump`` — ``llvm-objdump -d --mcpu=gfx942`` disassembly (``// ADDR: ENC`` comments, raw branch offsets)
A code object (``.co`` / ``.hsaco``) is disassembled with llvm-objdump; its kernel descriptor (``.kd`` symbol in
.rodata) and metadata note are decoded, so the same checks run on any gfx942 code object.

Register files: v (VGPR), a (AGPR), s (SGPR), ttmp, and the specials vcc / exec / m0 / scc / flat_scratch /
xnack_mask (separate files so dependency tracking is exact; vcc_lo = vcc[0], vcc_hi = vcc[1]).
"""
from __future__ import annotations

import json
import re
import struct
import os
import shutil
import subprocess
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path

from . import isa_model as I
from . import miniyaml

LLVM_BIN = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "llvm" / "bin"

# gfx942 = CDNA3 (MI300X); gfx940/gfx941 are the same ISA. Everything else (gfx950 / CDNA4 in particular) has
# different hazard rules and tables, so the checker refuses it instead of guessing.
SUPPORTED_TARGETS = ("gfx940", "gfx941", "gfx942")


class UnsupportedTarget(Exception):
    pass


def llvm_tool(name: str) -> str:
    p = LLVM_BIN / name
    return str(p) if p.exists() else (shutil.which(name) or str(p))


def check_target(target: str | None, where: str) -> None:
    if target and target.split(":")[0] not in SUPPORTED_TARGETS:
        raise UnsupportedTarget(f"{where}: target {target} is not supported. superasm_check models gfx942 (CDNA3) "
                                "only; CDNA4 / gfx950 hazard rules and wait-state tables differ, so it refuses "
                                "instead of guessing")


class ParseError(Exception):
    pass


# ----------------------------------------------------------------------------------------------- data model
@dataclass(frozen=True)
class Reg:
    file: str      # v a s ttmp vcc exec m0 scc flat_scratch xnack_mask
    lo: int
    hi: int        # inclusive

    def units(self):
        return ((self.file, i) for i in range(self.lo, self.hi + 1))

    def overlaps(self, o: "Reg") -> bool:
        return self.file == o.file and self.lo <= o.hi and o.lo <= self.hi

    def __str__(self):
        if self.file in ("v", "a", "s", "ttmp"):
            return f"{self.file}{self.lo}" if self.lo == self.hi else f"{self.file}[{self.lo}:{self.hi}]"
        if self.file in ("vcc", "exec") and self.lo == self.hi:
            return f"{self.file}_{'lo' if self.lo == 0 else 'hi'}"
        return self.file

    @property
    def n(self):
        return self.hi - self.lo + 1


@dataclass
class Operand:
    text: str
    kind: str                    # reg | imm | label | off | expr | sym
    reg: Reg | None = None
    value: int | float | None = None
    neg: bool = False
    abs: bool = False
    role: str = ""               # operand name from the ISA table (vdst, src0, vsrc1, vdata, saddr, ...)
    is_dst: bool = False
    size: int = 0                # dwords expected by the ISA table (0 = unknown)


@dataclass
class Inst:
    idx: int
    line: int
    text: str
    mnem: str
    ops: list[Operand]
    mods: dict[str, str | None]
    addr: int | None = None
    target: str | None = None    # branch target label
    info: I.InstInfo | None = None
    reads: list[tuple[Reg, str]] = field(default_factory=list)    # (reg, role)
    writes: list[tuple[Reg, str]] = field(default_factory=list)
    src_loc: str | None = None    # python file:line (from <stem>.srcmap.json)
    enc_name: str | None = None   # llvm-mc MCInst opcode (V_ADD_F32_e64_vi ...) when available

    def __str__(self):
        return self.text

    @property
    def is_branch(self):
        return self.mnem.startswith("s_cbranch_") or self.mnem == "s_branch"

    @property
    def is_cond_branch(self):
        return self.mnem.startswith("s_cbranch_")

    @property
    def is_term(self):
        return self.mnem in ("s_endpgm", "s_endpgm_saved", "s_setpc_b64", "s_rfe_b64", "s_endpgm_ordered_ps_done")

    def mod(self, k, default=None):
        return self.mods.get(k, default)


@dataclass
class Block:
    id: int
    start: int
    end: int                       # exclusive
    label: str | None = None
    succs: list[int] = field(default_factory=list)
    preds: list[int] = field(default_factory=list)


@dataclass
class Kernel:
    name: str
    dialect: str
    path: str
    insts: list[Inst] = field(default_factory=list)
    labels: dict[str, int] = field(default_factory=dict)      # label -> inst index (position before that inst)
    descriptor: dict[str, int] = field(default_factory=dict)  # .amdhsa_* values
    metadata: dict = field(default_factory=dict)              # amdhsa.kernels[i] entry (YAML) when present
    blocks: list[Block] = field(default_factory=list)
    block_of: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def block_insts(self, b: Block):
        return self.insts[b.start:b.end]


@dataclass
class AsmFile:
    path: str
    dialect: str
    kernels: list[Kernel]
    text_lines: list[str]
    target: str | None = None


# ----------------------------------------------------------------------------------------------- tokenizing
SPECIAL = {
    "vcc": Reg("vcc", 0, 1), "vcc_lo": Reg("vcc", 0, 0), "vcc_hi": Reg("vcc", 1, 1),
    "exec": Reg("exec", 0, 1), "exec_lo": Reg("exec", 0, 0), "exec_hi": Reg("exec", 1, 1),
    "m0": Reg("m0", 0, 0), "scc": Reg("scc", 0, 0), "src_scc": Reg("scc", 0, 0),
    "flat_scratch": Reg("flat_scratch", 0, 1), "flat_scratch_lo": Reg("flat_scratch", 0, 0),
    "flat_scratch_hi": Reg("flat_scratch", 1, 1), "xnack_mask": Reg("xnack_mask", 0, 1),
    "xnack_mask_lo": Reg("xnack_mask", 0, 0), "xnack_mask_hi": Reg("xnack_mask", 1, 1),
    "vccz": Reg("vcc", 0, 1), "src_vccz": Reg("vcc", 0, 1), "execz": Reg("exec", 0, 1), "src_execz": Reg("exec", 0, 1),
}
SYMBOLIC_SRC = {"src_lds_direct", "lds_direct", "src_shared_base", "src_shared_limit", "src_private_base",
                "src_private_limit", "src_pops_exiting_wave_id", "shared_base", "shared_limit", "private_base",
                "private_limit", "pops_exiting_wave_id", "null"}
_REG_RE = re.compile(r"^(v|a|s|ttmp|acc)(\d+)$|^(v|a|s|ttmp|acc)\[(\d+):(\d+)\]$|^(v|a|s|ttmp|acc)\[(\d+)\]$")


@lru_cache(maxsize=65536)
def parse_reg(t: str) -> Reg | None:
    t = t.strip().lower()
    if t in SPECIAL:
        return SPECIAL[t]
    m = _REG_RE.match(t)
    if not m:
        return None
    if m.group(1):
        f, lo, hi = m.group(1), int(m.group(2)), int(m.group(2))
    elif m.group(3):
        f, lo, hi = m.group(3), int(m.group(4)), int(m.group(5))
    else:
        f, lo, hi = m.group(6), int(m.group(7)), int(m.group(7))
    if f == "acc":
        f = "a"
    return Reg(f, lo, hi)


def split_top(s: str, sep: str = ",") -> list[str]:
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def split_ws_top(s: str) -> list[str]:
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch.isspace() and depth == 0:
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def parse_number(t: str):
    t = t.strip()
    try:
        if re.match(r"^-?0x[0-9a-f]+$", t, re.I):
            return int(t, 16)
        if re.match(r"^-?\d+$", t):
            return int(t)
        if re.match(r"^-?(\d+\.\d*|\.\d+|\d+)(e[-+]?\d+)?$", t, re.I):
            return float(t)
    except ValueError:
        return None
    return None


def parse_operand(t: str) -> Operand:
    raw = t
    neg = ab = False
    t = t.strip()
    while True:
        if t.startswith("-") and (t[1:2].isalpha() or t[1:2] == "|"):
            neg, t = True, t[1:].strip()
            continue
        if t.startswith("|") and t.endswith("|"):
            ab, t = True, t[1:-1].strip()
            continue
        m = re.match(r"^(neg|abs|sext)\((.*)\)$", t)
        if m:
            if m.group(1) == "neg":
                neg = True
            elif m.group(1) == "abs":
                ab = True
            t = m.group(2).strip()
            continue
        break
    tl = t.lower()
    if tl == "off":
        return Operand(raw, "off")
    r = parse_reg(tl)
    if r is not None:
        return Operand(raw, "reg", r, neg=neg, abs=ab)
    if tl in SYMBOLIC_SRC:
        return Operand(raw, "sym", neg=neg, abs=ab)
    v = parse_number(tl)
    if v is not None:
        return Operand(raw, "imm", value=(-v if neg and isinstance(v, (int, float)) and not t.startswith("-") else v),
                       neg=False, abs=ab)
    m = re.match(r"^lit\((.*)\)$", tl)
    if m:
        v = parse_number(m.group(1))
        return Operand(raw, "imm", value=v)
    if re.match(r"^[a-z_.$][\w.$]*$", t, re.I):
        return Operand(raw, "label")
    return Operand(raw, "expr")


# ----------------------------------------------------------------------------------------------- dialect / lines
def detect_dialect(text: str) -> str:
    head = text[:200000]
    if re.search(r"//\s*[0-9A-F]{8,16}:\s+[0-9A-F]{8}", head):
        return "objdump"
    if ".amdgcn_target" in head or re.search(r"^\.LBB\d+_\d+:|^\s*;", head, re.M):
        return "llvm"
    return "superasm"


def strip_comment(line: str, dialect: str) -> tuple[str, str]:
    """(code, comment)."""
    cut = len(line)
    for tok in ("//", ";"):
        j = line.find(tok)
        if j >= 0:
            cut = min(cut, j)
    return line[:cut], line[cut:]


_WAITCNT_RE = re.compile(r"(vmcnt|lgkmcnt|expcnt)(_sat)?\((\d+)\)")


def parse_waitcnt(text: str) -> dict[str, int]:
    """s_waitcnt operand -> {'vm':n,'lgkm':n,'exp':n} (missing = no wait on that counter)."""
    d = {}
    for m in _WAITCNT_RE.finditer(text):
        c = {"vmcnt": "vm", "lgkmcnt": "lgkm", "expcnt": "exp"}[m.group(1)]
        v = int(m.group(3))
        if v < {"vm": 63, "lgkm": 15, "exp": 7}[c]:      # the max field value means "do not wait" on gfx9
            d[c] = v
    if not d:
        v = parse_number(text.strip())
        if isinstance(v, int):
            # gfx9 encoding: vmcnt[3:0] | expcnt[6:4] | lgkmcnt[11:8] | vmcnt_hi[15:14]
            vm = (v & 0xF) | ((v >> 14) & 0x3) << 4
            ex = (v >> 4) & 0x7
            lg = (v >> 8) & 0xF
            if vm != 63:
                d["vm"] = vm
            if ex != 7:
                d["exp"] = ex
            if lg != 15:
                d["lgkm"] = lg
    return d


# ----------------------------------------------------------------------------------------------- instruction
def make_inst(idx: int, line_no: int, mnem: str, rest: str, text: str) -> Inst:
    mnem = mnem.lower()
    mods: dict[str, str | None] = {}
    ops: list[Operand] = []
    if mnem == "s_waitcnt":
        ops = [Operand(rest.strip(), "expr")]
    elif mnem in ("s_setreg_b32", "s_getreg_b32", "s_setreg_imm32_b32", "s_sendmsg", "s_sendmsghalt"):
        ops = [parse_operand(c) if not c.lower().startswith(("hwreg", "sendmsg")) else Operand(c, "expr")
               for c in split_top(rest)] if rest.strip() else []
    else:
        chunks = split_top(rest) if rest.strip() else []
        for i, c in enumerate(chunks):
            toks = split_ws_top(c)
            if not toks:
                continue
            if i == len(chunks) - 1 or len(toks) > 1:
                first, extra = toks[0], toks[1:]
            else:
                first, extra = toks[0], []
            # a chunk can start with a modifier when the instruction has no operands (e.g. "buffer_wbl2 sc1")
            if re.match(r"^[a-z_0-9]+:", first) or (first.lower() in _BARE_MODS and not ops and i == len(chunks) - 1
                                                     and parse_reg(first) is None):
                extra = toks
                first = None
            if first is not None:
                ops.append(parse_operand(first))
            for e in extra:
                if ":" in e:
                    k, v = e.split(":", 1)
                    mods[k.lower()] = v
                else:
                    mods[e.lower()] = None
    inst = Inst(idx, line_no, text.strip(), mnem, ops, mods)
    return inst


_BARE_MODS = {"sc0", "sc1", "nt", "glc", "slc", "dlc", "offen", "idxen", "lds", "gds", "clamp", "off", "tfe", "lwe",
              "addr64", "da", "r128", "a16", "d16", "unorm", "row_mirror", "row_half_mirror", "bound_ctrl",
              "row_bcast:15", "row_bcast:31", "wave_shl", "wave_rol", "wave_shr", "wave_ror"}


def _sel_list(txt, default: int) -> list[int]:
    if not txt:
        return [default] * 3
    vals = [int(x) for x in re.findall(r"\d", txt)]
    return (vals + [default] * 3)[:3]


def annotate(inst: Inst) -> None:
    """Attach ISA info and compute register reads/writes (explicit + implicit)."""
    m = inst.mnem
    info = I.lookup(m, len(inst.ops))
    specs = list(info.ops)
    # FLAT atomics without return / MUBUF lds loads omit the destination operand
    if len(specs) == len(inst.ops) + 1 and specs and specs[0].is_dst and (I.is_atomic(m) or I.is_mubuf(m)):
        specs = specs[1:]
    inst.info = info
    for i, op in enumerate(inst.ops):
        if i < len(specs):
            op.role, op.is_dst, op.size = specs[i].name, specs[i].is_dst, specs[i].size
        elif op.kind == "reg":
            op.role, op.is_dst = f"op{i}", False
    reads: list[tuple[Reg, str]] = []
    writes: list[tuple[Reg, str]] = []
    returns = ("sc0" in inst.mods or "glc" in inst.mods)
    # VOP3P packed-f32 (v_pk_fma/mul/add/mov_f32 / v_pk_mov_b32): per source, op_sel picks the dword feeding the
    # low element and op_sel_hi the dword feeding the high element (ISA §VOP3P); unselected dwords are not read.
    pk64 = re.match(r"v_pk_\w+_(f32|b32)$", m) is not None
    sel = _sel_list(inst.mods.get("op_sel"), 0) if pk64 else None
    selhi = _sel_list(inst.mods.get("op_sel_hi"), 1) if pk64 else None
    src_i = -1
    for op in inst.ops:
        if op.kind != "reg":
            if not op.is_dst:
                src_i += 1
            continue
        if not op.is_dst:
            src_i += 1
        if pk64 and not op.is_dst and op.reg.n == 2 and src_i < 3:
            lo_used = sel[src_i] == 0 or selhi[src_i] == 0
            hi_used = sel[src_i] == 1 or selhi[src_i] == 1
            if lo_used and not hi_used:
                reads.append((Reg(op.reg.file, op.reg.lo, op.reg.lo), op.role))
                continue
            if hi_used and not lo_used:
                reads.append((Reg(op.reg.file, op.reg.hi, op.reg.hi), op.role))
                continue
        if op.is_dst:
            writes.append((op.reg, op.role))
        else:
            reads.append((op.reg, op.role))
            if I.is_mubuf(m) and I.is_atomic(m) and op.role == "vdata" and returns:
                writes.append((op.reg, "vdata_ret"))
    # implicit
    vector = I.is_valu(m) or I.is_vmem(m) or I.is_ds(m)
    if vector and not I.is_lane_op(m) and m not in ("v_nop",):
        reads.append((SPECIAL["exec"], "exec"))
    for r in info.impl_reads:
        if r == "D0":
            for reg, role in list(writes):
                if role in ("vdst", "sdst"):
                    reads.append((reg, "d0"))
        elif r == "SCC":
            reads.append((SPECIAL["scc"], "scc"))
        elif r == "EXEC":
            if (SPECIAL["exec"], "exec") not in reads:
                reads.append((SPECIAL["exec"], "exec"))
        elif r == "VCC":
            if not any(rr.file == "vcc" or role in ("vcc", "ssrc2", "src2") for rr, role in reads) and not (
                    "_e64" in m or m.startswith("v_div_fmas") is False):
                reads.append((SPECIAL["vcc"], "vcc_impl"))
            if m.startswith("v_div_fmas"):
                reads.append((SPECIAL["vcc"], "vcc_impl"))
        elif r == "M0":
            reads.append((SPECIAL["m0"], "m0"))
    for r in info.impl_writes:
        if r == "SCC":
            writes.append((SPECIAL["scc"], "scc"))
        elif r == "EXEC":
            writes.append((SPECIAL["exec"], "exec"))
        elif r == "VCC" and not any(w.file == "vcc" for w, _ in writes) and not any(
                op.is_dst and op.kind == "reg" and op.reg.file == "s" for op in inst.ops):
            writes.append((SPECIAL["vcc"], "vcc_impl"))
        elif r == "M0":
            writes.append((SPECIAL["m0"], "m0"))
    # hand-written supplements (each with its reason below)
    if m in ("s_cbranch_vccz", "s_cbranch_vccnz"):
        reads.append((SPECIAL["vcc"], "vcc"))
    if m in ("s_cbranch_execz", "s_cbranch_execnz"):
        reads.append((SPECIAL["exec"], "exec"))
    if I.lookup(m).key.startswith(("v_writelane", "s_cmov")) or "_d16" in m or (
            "_sdwa" in m and inst.mods.get("dst_unused", "").upper() == "UNUSED_PRESERVE"):
        for reg, role in list(writes):
            if role == "vdst":
                reads.append((reg, "d0"))
    if "lds" in inst.mods and I.is_mubuf(m):
        reads.append((SPECIAL["m0"], "m0"))
        writes[:] = [(r, ro) for r, ro in writes if ro != "vdst"]
    if m.startswith(("ds_write_addtid", "ds_read_addtid", "ds_gws", "ds_append", "ds_consume", "s_movrel", "s_sendmsg")) \
            and (SPECIAL["m0"], "m0") not in reads:
        reads.append((SPECIAL["m0"], "m0"))
    inst.reads, inst.writes = reads, writes


# ----------------------------------------------------------------------------------------------- file parsing
def _parse_metadata_yaml(text: str) -> dict:
    try:
        return miniyaml.safe_load(text) or {}
    except Exception:  # noqa: BLE001 — metadata is optional for the checks
        return {}


def text_target(text: str) -> str | None:
    """gfx target named by the text (``.amdgcn_target`` / ``amdhsa.target``); superasm's own .s names none."""
    m = re.search(r"""(?:\.amdgcn_target|amdhsa\.target:)\s*["']?amdgcn-amd-amdhsa--(gfx[0-9a-f]+)""", text[:400000])
    return m.group(1) if m else None


def parse_text(text: str, path: str = "<string>", dialect: str | None = None,
               func_syms: set[str] | None = None) -> AsmFile:
    dialect = dialect or detect_dialect(text)
    lines = text.splitlines()
    kernels: list[Kernel] = []
    cur: Kernel | None = None
    func_names: set[str] = set()
    for l in lines:
        m = re.match(r"\s*\.type\s+([\w.$]+)\s*,\s*@function", l)
        if m:
            func_names.add(m.group(1))
    descs: dict[str, dict] = {}
    meta_text: list[str] = []
    in_desc: str | None = None
    in_meta = False
    pending_labels: list[str] = []
    obj_func_re = re.compile(r"^[0-9a-fA-F]+ <([^>]+)>:")
    skipping = False
    for ln, raw in enumerate(lines, 1):
        code, comment = strip_comment(raw, dialect)
        s = code.strip()
        if dialect == "objdump":
            mfun = obj_func_re.match(raw.strip())
            if mfun:
                nm = mfun.group(1)
                if nm.startswith(".") and (func_syms is None or nm not in func_syms):
                    skipping = True          # section-start pseudo symbol (padding before the first kernel)
                    continue
                skipping = False
                if cur is None or (func_syms is not None and nm in func_syms):
                    cur = Kernel(nm, dialect, path)
                    kernels.append(cur)
                else:
                    pending_labels.append(nm)
                continue
            if skipping or not re.search(r"//\s*[0-9A-Fa-f]{8,16}:\s+[0-9A-Fa-f]{8}", comment):
                continue
        if in_meta:
            if s.startswith(".end_amdgpu_metadata"):
                in_meta = False
            else:
                meta_text.append(raw)
            continue
        if in_desc:
            if s.startswith(".end_amdhsa_kernel"):
                in_desc = None
                continue
            mm = re.match(r"\.(amdhsa_\w+)\s+(-?\w+)", s)
            if mm:
                v = parse_number(mm.group(2))
                descs[in_desc][mm.group(1)] = v if v is not None else mm.group(2)
            continue
        if not s:
            continue
        if s.startswith(".amdgpu_metadata"):
            in_meta = True
            continue
        mm = re.match(r"\.amdhsa_kernel\s+([\w.$]+)", s)
        if mm:
            in_desc = mm.group(1)
            descs[in_desc] = {}
            continue
        # labels (possibly several on one line, or label + instruction)
        while True:
            ml = re.match(r"^([\w.$]+):(?!\S)\s*(.*)$", s)
            if not ml or ml.group(1).lower() in ("offset", "offset0", "offset1"):
                break
            name = ml.group(1)
            if name in func_names or (cur is None and dialect != "objdump" and not name.startswith(".L")):
                cur = Kernel(name, dialect, path)
                kernels.append(cur)
            else:
                pending_labels.append(name)
            s = ml.group(2).strip()
        if not s:
            continue
        if s.startswith("."):
            continue
        parts = s.split(None, 1)
        mnem = parts[0]
        if not re.match(r"^[a-z][a-z0-9_]*$", mnem, re.I):
            continue
        if cur is None:
            cur = Kernel("<anon>", dialect, path)
            kernels.append(cur)
        for lab in pending_labels:
            cur.labels[lab] = len(cur.insts)
        pending_labels = []
        inst = make_inst(len(cur.insts), ln, mnem, parts[1] if len(parts) > 1 else "", raw)
        if dialect == "objdump":
            ma = re.search(r"//\s*([0-9A-Fa-f]{8,16}):\s+([0-9A-Fa-f]{8})(\s+[0-9A-Fa-f]{8})?", comment)
            if ma:
                inst.addr = int(ma.group(1), 16)
                inst.mods["_enc_dwords"] = "2" if ma.group(3) else "1"
                inst.mods["_enc0"] = ma.group(2)
        cur.insts.append(inst)
    if pending_labels and cur is not None:
        for lab in pending_labels:
            cur.labels[lab] = len(cur.insts)
    meta = _parse_metadata_yaml("\n".join(meta_text)) if meta_text else {}
    kmeta = {}
    for k in (meta.get("amdhsa.kernels") or []) if isinstance(meta, dict) else []:
        nm = str(k.get(".name", ""))
        kmeta[nm] = k
    for k in kernels:
        k.descriptor = descs.get(k.name, {}) or (next(iter(descs.values())) if len(descs) == 1 and len(kernels) == 1 else {})
        k.metadata = kmeta.get(k.name, {}) or (next(iter(kmeta.values())) if len(kmeta) == 1 and len(kernels) == 1 else {})
        if dialect == "objdump":
            _resolve_objdump_branches(k)
        for inst in k.insts:
            annotate(inst)
            if inst.is_branch:
                tgt = next((o for o in inst.ops if o.kind in ("label",)), None)
                if tgt is not None:
                    inst.target = tgt.text.strip()
        build_cfg(k)
    return AsmFile(path, dialect, kernels, lines, text_target(text))


def _resolve_objdump_branches(k: Kernel) -> None:
    by_addr = {i.addr: i.idx for i in k.insts if i.addr is not None}
    for inst in k.insts:
        if not (inst.mnem.startswith("s_cbranch_") or inst.mnem == "s_branch") or not inst.ops:
            continue
        op = inst.ops[0]
        if op.kind == "imm" and inst.addr is not None:
            simm = int(op.value) & 0xFFFF
            if simm & 0x8000:
                simm -= 0x10000
            tgt = inst.addr + 4 + 4 * simm
            if tgt in by_addr:
                name = f"addr_{tgt:X}"
                k.labels.setdefault(name, by_addr[tgt])
                inst.ops[0] = Operand(name, "label")
            else:
                k.notes.append(f"branch at line {inst.line} targets 0x{tgt:X} outside the kernel")


# ----------------------------------------------------------------------------------------------- CFG
def build_cfg(k: Kernel) -> None:
    n = len(k.insts)
    leaders = {0} if n else set()
    for lab, idx in k.labels.items():
        if idx < n:
            leaders.add(idx)
    for inst in k.insts:
        if inst.is_branch or inst.is_term:
            if inst.idx + 1 < n:
                leaders.add(inst.idx + 1)
    starts = sorted(leaders)
    k.blocks = []
    k.block_of = [0] * n
    for bi, st in enumerate(starts):
        en = starts[bi + 1] if bi + 1 < len(starts) else n
        lab = next((l for l, i in k.labels.items() if i == st), None)
        k.blocks.append(Block(bi, st, en, lab))
        for j in range(st, en):
            k.block_of[j] = bi
    start_to_block = {b.start: b.id for b in k.blocks}
    for b in k.blocks:
        last = k.insts[b.end - 1]
        succ = []
        if last.is_branch:
            t = k.labels.get(last.target) if last.target else None
            if t is not None and t in start_to_block:
                succ.append(start_to_block[t])
            elif t is not None and t >= n:
                pass
            elif last.target is not None:
                k.notes.append(f"line {last.line}: branch target {last.target!r} not found")
            if last.is_cond_branch and b.end < n:
                succ.append(start_to_block[b.end])
        elif last.is_term:
            pass
        elif b.end < n:
            succ.append(start_to_block[b.end])
        b.succs = list(dict.fromkeys(succ))
    for b in k.blocks:
        for s in b.succs:
            k.blocks[s].preds.append(b.id)


# ----------------------------------------------------------------------------------------------- code objects
def _run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise ParseError(f"{' '.join(cmd[:2])} failed: {r.stderr.strip()[:500]}")
    return r.stdout


KD_FIELDS = {  # AMDGPU kernel descriptor (64 bytes), LLVM AMDGPUUsage "Kernel Descriptor"
    "group_segment_fixed_size": (0, "I"), "private_segment_fixed_size": (4, "I"), "kernarg_size": (8, "I"),
    "kernel_code_entry_byte_offset": (16, "q"), "compute_pgm_rsrc3": (44, "I"), "compute_pgm_rsrc1": (48, "I"),
    "compute_pgm_rsrc2": (52, "I"), "kernel_code_properties": (56, "H"), "kernarg_preload": (58, "H"),
}


def decode_kd(b: bytes) -> dict:
    d = {k: struct.unpack_from("<" + f, b, off)[0] for k, (off, f) in KD_FIELDS.items()}
    r1, r2, r3, kcp = d["compute_pgm_rsrc1"], d["compute_pgm_rsrc2"], d["compute_pgm_rsrc3"], d["kernel_code_properties"]
    vgpr_blocks = r1 & 0x3F
    sgpr_blocks = (r1 >> 6) & 0xF
    out = {
        "amdhsa_group_segment_fixed_size": d["group_segment_fixed_size"],
        "amdhsa_private_segment_fixed_size": d["private_segment_fixed_size"],
        "amdhsa_kernarg_size": d["kernarg_size"],
        # gfx90a/gfx942: VGPR granule 8 (unified file, wave64) -> next_free_vgpr upper bound
        "_vgpr_alloc": (vgpr_blocks + 1) * 8,
        "_sgpr_alloc": (sgpr_blocks + 1) * 8,
        "amdhsa_float_round_mode_32": (r1 >> 12) & 3, "amdhsa_float_round_mode_16_64": (r1 >> 14) & 3,
        "amdhsa_float_denorm_mode_32": (r1 >> 16) & 3, "amdhsa_float_denorm_mode_16_64": (r1 >> 18) & 3,
        "amdhsa_dx10_clamp": (r1 >> 21) & 1, "amdhsa_ieee_mode": (r1 >> 23) & 1,
        "amdhsa_system_sgpr_private_segment_wavefront_offset": r2 & 1,
        "amdhsa_user_sgpr_count": (r2 >> 1) & 0x1F,
        "amdhsa_system_sgpr_workgroup_id_x": (r2 >> 7) & 1, "amdhsa_system_sgpr_workgroup_id_y": (r2 >> 8) & 1,
        "amdhsa_system_sgpr_workgroup_id_z": (r2 >> 9) & 1, "amdhsa_system_sgpr_workgroup_info": (r2 >> 10) & 1,
        "amdhsa_system_vgpr_workitem_id": (r2 >> 11) & 3,
        "_lds_blocks": (r2 >> 15) & 0x1FF,
        "amdhsa_accum_offset": ((r3 & 0x3F) + 1) * 4,
        "amdhsa_tg_split": (r3 >> 16) & 1,
        "amdhsa_user_sgpr_private_segment_buffer": kcp & 1, "amdhsa_user_sgpr_dispatch_ptr": (kcp >> 1) & 1,
        "amdhsa_user_sgpr_queue_ptr": (kcp >> 2) & 1, "amdhsa_user_sgpr_kernarg_segment_ptr": (kcp >> 3) & 1,
        "amdhsa_user_sgpr_dispatch_id": (kcp >> 4) & 1, "amdhsa_user_sgpr_flat_scratch_init": (kcp >> 5) & 1,
        "amdhsa_user_sgpr_private_segment_size": (kcp >> 6) & 1, "amdhsa_uses_dynamic_stack": (kcp >> 11) & 1,
        "amdhsa_user_sgpr_kernarg_preload_length": d["kernarg_preload"] & 0x7F,
        "_from_kd": 1,
    }
    return out


def elf_target(path: str) -> str | None:
    """gfx target from the code object's ELF header (EF_AMDGPU_MACH_AMDGCN_GFXnnn)."""
    try:
        hdr = _run([llvm_tool("llvm-readelf"), "-h", path])
    except (ParseError, OSError):
        return None
    m = re.search(r"EF_AMDGPU_MACH_AMDGCN_(GFX[0-9A-F]+)", hdr)
    return m.group(1).lower() if m else None


def parse_co(path: str) -> AsmFile:
    target = elf_target(path)
    check_target(target, path)
    objdump = llvm_tool("llvm-objdump")
    dis = _run([objdump, "-d", "--mcpu=gfx942", path])
    try:
        st = _run([llvm_tool("llvm-readelf"), "-sW", path])
        funcs = {l.split()[-1] for l in st.splitlines() if " FUNC " in l}
    except ParseError:
        funcs = None
    af = parse_text(dis, path, "objdump", funcs)
    af.target = target
    # kernel descriptors
    try:
        syms = _run([llvm_tool("llvm-readelf"), "-sW", path])
        rodata = _run([objdump, "-s", "-j", ".rodata", path])
        secs = _run([llvm_tool("llvm-readelf"), "-SW", path])
        notes = _run([llvm_tool("llvm-readelf"), "--notes", path])
    except ParseError:
        return af
    data = bytearray()
    base = None
    for l in rodata.splitlines():
        m = re.match(r"^\s*([0-9a-f]+)\s+((?:[0-9a-f]{2,8}\s){1,4})", l)
        if m:
            a = int(m.group(1), 16)
            if base is None:
                base = a
            hexs = "".join(m.group(2).split())
            data[a - base:a - base + len(hexs) // 2] = bytes.fromhex(hexs)
    for l in syms.splitlines():
        p = l.split()
        if len(p) >= 8 and p[-1].endswith(".kd") and base is not None:
            addr, nm = int(p[1], 16), p[-1][:-3]
            off = addr - base
            if 0 <= off and off + 64 <= len(data):
                kd = decode_kd(bytes(data[off:off + 64]))
                for k in af.kernels:
                    if k.name == nm or (len(af.kernels) == 1):
                        k.descriptor = kd
    mm = re.search(r"AMDGPU Metadata:\s*\n\s*---\s*\n(.*?)(?:\n\s*\.\.\.|\Z)", notes, re.S)
    if mm:
        meta = _parse_metadata_yaml(mm.group(1).replace("\t", " "))
        for km in (meta.get("amdhsa.kernels") or []) if isinstance(meta, dict) else []:
            for k in af.kernels:
                if str(km.get(".name")) == k.name or (len(af.kernels) == 1):
                    k.metadata = km
    return af


def load(path: str | Path) -> AsmFile:
    path = str(path)
    p = Path(path)
    if not p.exists():
        raise ParseError(f"{path}: no such file")
    with open(path, "rb") as f:
        head = f.read(4)
    if head == b"\x7fELF":
        af = parse_co(path)
    else:
        text = p.read_text(encoding="utf-8", errors="replace")
        check_target(text_target(text), path)          # refuse other targets before any instruction is decoded
        af = parse_text(text, path)
    if not af.kernels or all(not k.insts for k in af.kernels):
        raise ParseError(f"{path}: no instructions found")
    attach_srcmap(af)
    return af


def attach_srcmap(af: AsmFile) -> None:
    """<stem>.srcmap.json (optional, written by a build script): python file:line per emitted instruction."""
    p = Path(af.path)
    sm = p.with_suffix(".srcmap.json")
    if not sm.exists():
        return
    try:
        d = json.loads(sm.read_text())
    except Exception:  # noqa: BLE001
        return
    for k in af.kernels:
        locs = d.get(k.name) or d.get("insts")
        if not isinstance(locs, list):
            continue
        seq = [x for x in locs if x.get("mnem") != "label"]
        if len(seq) == len(k.insts) and all(s.get("mnem", "").lower() == i.mnem for s, i in zip(seq, k.insts)):
            for s, i in zip(seq, k.insts):
                i.src_loc = s.get("loc")
        else:
            k.notes.append("srcmap does not match the instruction stream (stale .srcmap.json?)")
