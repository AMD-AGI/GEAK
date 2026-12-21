# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""Instruction attribute model for gfx942 (CDNA3).

Generated on first use from SuperAssembler's machine-readable ISA description (read-only, never vendored):
  * ``isa/cdna3/*.md``             operand groups: per mnemonic the ordered operand list (name, size in dwords,
                                   allowed kinds) and modifiers -> operand roles (dst / src) and register widths;
  * ``isa/cdna3/inst_by_encoding.txt``  encoding class (ENC_VOP2, ENC_VOP3, ENC_DS, ...);
  * ``doc/machine_readable_spec/cdna3/README.md`` (the CDNA3 ISA manual): per-instruction pseudo-code ->
    implicit SCC / EXEC / VCC / M0 reads + writes and "D0 read" (accumulate into the destination: v_fmac, v_dot2c,
    s_addk ...); "This instruction performs N passes" -> MFMA pass count; Table 12 -> transcendental ops.

The SuperAssembler checkout is found through ``$SUPERASM_SRC`` (the checkout root) or, without importing it, through
``importlib.util.find_spec("superasm")`` when the package sits in a checkout (editable install / source tree on
sys.path). The table (about 0.6 MB) is written to a user cache dir: ``$SUPERASM_CHECK_CACHE``, else
``$XDG_CACHE_HOME/superasm_check``, else ``~/.cache/superasm_check``. It is regenerated when the source files change;
when no source is found an existing cache is used. ``python -m superasm_check regen-isa [--src DIR]`` forces it.

Only a few facts are hand-written here (each with its source): counter class per encoding (ISA §4.4), the
DS/MUBUF data-direction exceptions (atomics with sc0/glc return data), and LLVM-name aliases.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


TABLE_NAME = "isa_cdna3.json"
TABLE_VERSION = 1


class IsaSourceNotFound(RuntimeError):
    pass


def cache_dir() -> Path:
    if os.environ.get("SUPERASM_CHECK_CACHE"):
        return Path(os.environ["SUPERASM_CHECK_CACHE"])
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "superasm_check"


def _is_src(p: Path) -> bool:
    return (p / "isa" / "cdna3" / "inst_by_encoding.txt").is_file() and \
        (p / "doc" / "machine_readable_spec" / "cdna3" / "README.md").is_file()


def find_source() -> Path | None:
    """SuperAssembler checkout root: $SUPERASM_SRC, else the directory above an importable ``superasm`` package."""
    env = os.environ.get("SUPERASM_SRC")
    if env:
        p = Path(env).expanduser()
        if not _is_src(p):
            raise IsaSourceNotFound(f"SUPERASM_SRC={env} is not a SuperAssembler checkout "
                                    "(needs isa/cdna3/ and doc/machine_readable_spec/cdna3/README.md)")
        return p
    try:
        spec = importlib.util.find_spec("superasm")      # locates the package without importing it
    except (ImportError, ValueError):
        spec = None
    for loc in (spec.submodule_search_locations or []) if spec else []:
        root = Path(loc).resolve().parent
        if _is_src(root):
            return root
    return None


def _source_files(src: Path) -> list[Path]:
    isa = src / "isa" / "cdna3"
    return [isa / f"{f}.md" for f in ENC_FILES] + [isa / "inst_by_encoding.txt",
                                                    src / "doc" / "machine_readable_spec" / "cdna3" / "README.md"]


def source_digest(src: Path) -> str:
    h = hashlib.sha256(str(TABLE_VERSION).encode())
    for f in _source_files(src):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()

# Table 12 (CDNA3 ISA §4.5) "Trans Ops"
TRANS_OPS = {
    "v_exp_f32", "v_log_f32", "v_rcp_f32", "v_rcp_iflag_f32", "v_rsq_f32", "v_rcp_f64", "v_rsq_f64", "v_sqrt_f32",
    "v_sqrt_f64", "v_sin_f32", "v_cos_f32", "v_rcp_f16", "v_sqrt_f16", "v_rsq_f16", "v_log_f16", "v_exp_f16",
    "v_sin_f16", "v_cos_f16", "v_exp_legacy_f32", "v_log_legacy_f32",
}

ENC_FILES = ["ds", "flat", "mtbuf", "mubuf", "smem", "sop1", "sop2", "sopc", "sopk", "sopp", "vop1", "vop2", "vop3",
             "vop3p", "vopc"]


# --------------------------------------------------------------------------------------------- generation
def _parse_md(path: Path) -> dict[str, dict]:
    """mnemonic -> {"ops": [(name, size_dw, kinds)], "mods": [...], "file": enc file}"""
    text = path.read_text(encoding="utf-8")
    types: dict[str, tuple[int, list[str]]] = {}
    m = re.search(r"# \d+ Operand Types:\s*```(.*?)```", text, re.S)
    if m:
        for line in m.group(1).splitlines():
            line = line.strip()
            mm = re.match(r"([A-Za-z0-9_]+(?::[0-9a-f]{6})?):\s*Size:\s*(\d+)\s*dwords?:\s*(.*)", line)
            if mm:
                types[mm.group(1)] = (int(mm.group(2)), [k.strip() for k in mm.group(3).split(",") if k.strip()])
                continue
            mm = re.match(r"([A-Za-z0-9_]+(?::[0-9a-f]{6})?):\s*Other:\s*(.*)", line)
            if mm:
                types[mm.group(1)] = (0, [k.strip() for k in mm.group(2).split(",") if k.strip()])
    out: dict[str, dict] = {}
    for block in re.findall(r"^```\n(.*?)^```", text, re.S | re.M):
        for line in block.splitlines():
            if not line.strip() or line.startswith(("#", " ")):
                continue
            parts = line.split(None, 1)
            mnem = parts[0]
            if not re.match(r"^[a-z][a-z0-9_]*$", mnem):
                continue
            rest = parts[1] if len(parts) > 1 else ""
            chunks = [c.strip() for c in rest.split(",")] if rest.strip() else []
            ops, mods = [], []
            for i, c in enumerate(chunks):
                toks = c.split()
                if not toks:
                    continue
                if i == len(chunks) - 1 and len(toks) > 1:
                    mods = toks[1:]
                tok = toks[0]
                if i == 0 and len(chunks) == 1 and ":" not in tok and tok not in types and tok not in (
                        "vcc", "srsrc", "off", "waitcnt", "label", "msg", "imask", "hwreg", "simm32", "imm16"):
                    # modifier-only instruction line (e.g. "s_endpgm" or "buffer_wbl2 sc0 sc1")
                    mods = toks
                    break
                name_full = ":".join(tok.split(":")[:2])
                name = tok.split(":")[0]
                size, kinds = types.get(name_full, types.get(name, (1 if name == "vcc" else 0, [])))
                if name == "vcc":
                    size, kinds = 2, ["vcc"]
                ops.append([name, size, kinds])
            out.setdefault(mnem, {"ops": ops, "mods": mods, "file": path.stem})
    return out


def _parse_encodings(path: Path) -> dict[str, str]:
    enc, out = None, {}
    for line in path.read_text().splitlines():
        if line.startswith("ENC_"):
            enc = line.strip().rstrip(":")
            continue
        m = re.match(r"\s+([a-z0-9_]+)\s+\[", line)
        if m and enc:
            out.setdefault(m.group(1), enc)
    return out


def _norm_mfma(name: str) -> str:
    n = name.lower().replace("\\", "")
    n = re.sub(r"_(\d+)b(?=_)", "", n)      # block count tokens (_2b_, _4b_, _16b_)
    n = n.replace("_1k", "")
    return n.replace("_", "")


def _parse_manual(path: Path) -> dict[str, dict]:
    """Per instruction (lower-case mnemonic): implicit regs from the pseudo-code + MFMA passes."""
    text = path.read_text(encoding="utf-8")
    heads = list(re.finditer(r"^#### \*\*([A-Z0-9\\_]+) \d+\*\*\s*$", text, re.M))
    out: dict[str, dict] = {}
    for i, h in enumerate(heads):
        name = h.group(1).replace("\\", "").lower()
        body = text[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        code = "\n".join(re.findall(r"```(?:text)?\n(.*?)```", body, re.S) + re.findall(r"^`([^`]+)`\s*$", body, re.M))
        info: dict = {}
        stmts = [s.strip() for s in re.split(r"[;\n]", code) if s.strip() and not s.strip().startswith("//")]
        reads, writes = set(), set()
        d0_assigned = False
        for s in stmts:
            lhs, rhs = (s.split("=", 1) + [""])[:2] if re.search(r"(?<![=!<>])=(?!=)", s) else ("", s)
            if re.search(r"(?<![=!<>])=(?!=)", s):
                parts = re.split(r"(?<![=!<>])=(?!=)", s)
                lhs, rhs = "=".join(parts[:-1]), parts[-1]
            for reg in ("SCC", "EXEC", "VCC", "M0"):
                if re.search(rf"\b{reg}\b", lhs):
                    writes.add(reg)
                if re.search(rf"\b{reg}\b", rhs) or (reg in lhs and "[" in lhs and re.search(rf"\[[^\]]*\b{reg}\b", lhs)):
                    reads.add(reg)
            # D0 is an input only if it is used before the pseudo-code assigns it (e.g. v_fmac, v_dot2c, s_addk)
            if not d0_assigned and (re.search(r"\bD0\b", rhs) or re.search(r"\bD\.", rhs)):
                reads.add("D0")
            if re.search(r"\bD0\b", lhs) and "[" not in lhs.split("D0", 1)[1][:2]:
                d0_assigned = True
        if reads:
            info["reads"] = sorted(reads)
        if writes:
            info["writes"] = sorted(writes)
        m = re.search(r"This instruction performs (\d+) passes", body)
        if m:
            info["passes"] = int(m.group(1))
        out[name] = info
    return out


def regenerate(src: Path | None = None, out: Path | None = None) -> dict:
    src = Path(src) if src else find_source()
    if src is None:
        raise IsaSourceNotFound(
            "superasm_check needs SuperAssembler's ISA description once to build its instruction table: set "
            "SUPERASM_SRC to a SuperAssembler checkout (the directory holding isa/cdna3/), or run "
            "`python -m superasm_check regen-isa --src <checkout>`")
    if not _is_src(src):
        raise IsaSourceNotFound(f"{src} is not a SuperAssembler checkout (needs isa/cdna3/ and "
                                "doc/machine_readable_spec/cdna3/README.md)")
    out = Path(out) if out else cache_dir() / TABLE_NAME
    isa = src / "isa" / "cdna3"
    insts: dict[str, dict] = {}
    for f in ENC_FILES:
        for k, v in _parse_md(isa / f"{f}.md").items():
            insts.setdefault(k, v)
    enc = _parse_encodings(isa / "inst_by_encoding.txt")
    manual = _parse_manual(src / "doc" / "machine_readable_spec" / "cdna3" / "README.md")
    mfma_by_norm = {_norm_mfma(k): v["passes"] for k, v in manual.items() if "passes" in v and k.startswith("v_mfma")}
    for k, v in insts.items():
        base = re.sub(r"_(e32|e64|dpp|sdwa)$", "", k)
        v["enc"] = enc.get(k) or enc.get(base) or ""
        mi = manual.get(base, {})
        if "reads" in mi:
            v["impl_reads"] = mi["reads"]
        if "writes" in mi:
            v["impl_writes"] = mi["writes"]
        if base.startswith("v_mfma") or base.startswith("v_smfmac"):
            p = mi.get("passes") or mfma_by_norm.get(_norm_mfma(base))
            if p:
                v["passes"] = p
    data = {"source": {"isa_dir": "isa/cdna3", "manual": "doc/machine_readable_spec/cdna3/README.md",
                       "digest": source_digest(src)},
            "target": "gfx942", "version": TABLE_VERSION, "count": len(insts), "insts": insts}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=0, sort_keys=True), encoding="utf-8")
    os.replace(tmp, out)
    return data


def table_path() -> Path:
    return cache_dir() / TABLE_NAME


def _load_or_build() -> dict:
    path = table_path()
    cached = None
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
    src = find_source()
    if src is not None:
        if cached is None or cached.get("source", {}).get("digest") != source_digest(src):
            cached = regenerate(src, path)
    elif cached is None:
        regenerate(None, path)          # raises IsaSourceNotFound with the instructions
    return cached


# --------------------------------------------------------------------------------------------- lookup
@lru_cache(maxsize=1)
def table() -> dict[str, dict]:
    return _load_or_build()["insts"]


@dataclass(frozen=True)
class OpSpec:
    name: str
    size: int          # dwords (0 = not a register operand)
    kinds: tuple[str, ...]
    is_dst: bool


@dataclass
class InstInfo:
    mnemonic: str             # as written (lower case)
    key: str                  # table key used
    enc_file: str             # vop2 / vop3 / ds / mubuf / flat / smem / sop1 ...
    enc: str                  # ENC_* from inst_by_encoding
    ops: list[OpSpec] = field(default_factory=list)
    mods: list[str] = field(default_factory=list)
    impl_reads: frozenset = frozenset()
    impl_writes: frozenset = frozenset()
    passes: int = 0
    known: bool = True


_SUFFIX = re.compile(r"_(e32|e64|dpp|sdwa)$")


def _dst_prefix(ops: list) -> int:
    """Number of leading destination operands (vdst/sdst/vcc-before-any-source, sdata for loads)."""
    n = 0
    for name, _, _ in ops:
        if name in ("vdst", "sdst", "sdst0", "vdst0") or (name == "vcc" and n >= 0 and all(
                o[0] in ("vdst", "sdst", "vcc") for o in ops[:n])):
            n += 1
        else:
            break
    return n


@lru_cache(maxsize=4096)
def lookup(mnemonic: str, nops: int = -1) -> InstInfo:
    t = table()
    m = mnemonic.lower()
    cands = [m]
    base = _SUFFIX.sub("", m)
    if base != m:
        cands.append(base)
    else:
        cands += [m + "_e64"]
    key = None
    for c in cands:
        if c in t and (nops < 0 or len(t[c]["ops"]) == nops):
            key = c
            break
    if key is None:
        for c in cands:
            if c in t:
                key = c
                break
    if key is None:
        return InstInfo(m, m, _guess_file(m), "", known=False)
    e = t[key]
    ops = e["ops"]
    nd = _dst_prefix(ops)
    specs = []
    for i, (name, size, kinds) in enumerate(ops):
        is_dst = i < nd
        if e["file"] == "smem" and name == "sdata":
            is_dst = not re.match(r"s_(store|buffer_store|scratch_store)", m) and not (
                m.startswith("s_atomic") or m.startswith("s_buffer_atomic"))
        if e["file"] == "smem" and name == "sdst":
            is_dst = True
        specs.append(OpSpec(name, int(size), tuple(kinds), is_dst))
    return InstInfo(m, key, e["file"], e.get("enc", ""), specs, list(e.get("mods", [])),
                    frozenset(e.get("impl_reads", [])), frozenset(e.get("impl_writes", [])), int(e.get("passes", 0)))


def _guess_file(m: str) -> str:
    if m.startswith("ds_"):
        return "ds"
    if m.startswith(("buffer_", "tbuffer_")):
        return "mubuf"
    if m.startswith(("global_", "flat_", "scratch_")):
        return "flat"
    if m.startswith(("s_load", "s_store", "s_buffer_", "s_memtime", "s_memrealtime", "s_dcache", "s_atomic", "s_scratch")):
        return "smem"
    if m.startswith("v_mfma") or m.startswith("v_pk_") or m.startswith("v_dot"):
        return "vop3p"
    if m.startswith("v_"):
        return "vop3"
    if m.startswith("s_"):
        return "sop2"
    return ""


# --------------------------------------------------------------------------------------------- classes
def is_valu(m: str) -> bool:
    return m.startswith("v_")


def is_salu(m: str) -> bool:
    f = lookup(m).enc_file
    return m.startswith("s_") and f in ("sop1", "sop2", "sopc", "sopk", "sopp") and not is_smem(m)


def is_smem(m: str) -> bool:
    return lookup(m).enc_file == "smem" or m.startswith(("s_load", "s_buffer_load", "s_store", "s_buffer_store",
                                                          "s_memtime", "s_memrealtime", "s_dcache", "s_atomic"))


def is_ds(m: str) -> bool:
    return m.startswith("ds_")


def is_flat_any(m: str) -> bool:
    return m.startswith(("flat_", "global_", "scratch_"))


def is_mubuf(m: str) -> bool:
    return m.startswith(("buffer_", "tbuffer_"))


def is_vmem(m: str) -> bool:
    """VMEM in the hazard-table sense: MUBUF/MTBUF/FLAT (incl. global/scratch)."""
    return is_mubuf(m) or is_flat_any(m)


def is_cache_ctl(m: str) -> bool:
    return m in ("buffer_wbl2", "buffer_inv", "buffer_wbinvl1", "buffer_wbinvl1_vol", "buffer_invl2")


def is_mfma(m: str) -> bool:
    return m.startswith("v_mfma") or m.startswith("v_smfmac")


def is_dgemm(m: str) -> bool:
    return is_mfma(m) and "f64" in m


def is_sgemm(m: str) -> bool:
    """Non-XDL fp32 MFMA (gfx940 'SGEMM' rows of ISA Table 37): v_mfma_f32_*f32 / _xf32 are XDL."""
    return is_mfma(m) and bool(re.search(r"x\d+f32$|x\d+_\d+b_f32$|_f32$", m)) and "xf32" not in m and "f64" not in m


def is_xdl(m: str) -> bool:
    return is_mfma(m) and not is_dgemm(m) and not is_sgemm(m)


def is_dot(m: str) -> bool:
    return bool(re.match(r"v_dot\d", m))


def is_trans(m: str) -> bool:
    return _SUFFIX.sub("", m) in TRANS_OPS


def is_lane_read(m: str) -> bool:
    return _SUFFIX.sub("", m) in ("v_readlane_b32", "v_readfirstlane_b32")


def is_lane_op(m: str) -> bool:
    return _SUFFIX.sub("", m) in ("v_readlane_b32", "v_readfirstlane_b32", "v_writelane_b32")


def is_store(m: str) -> bool:
    return bool(re.match(r"(buffer|global|flat|scratch|tbuffer)_store", m))


def is_load(m: str) -> bool:
    return bool(re.match(r"(buffer|global|flat|scratch|tbuffer)_load", m))


def is_atomic(m: str) -> bool:
    return bool(re.match(r"(buffer|global|flat)_atomic", m))


def is_cmpx(m: str) -> bool:
    return m.startswith("v_cmpx_")


def vm_store_data_dwords(m: str) -> int:
    """dwords of store data for a VMEM store/atomic (for the store-data overwrite hazard)."""
    info = lookup(m)
    for o in info.ops:
        if o.name.startswith("vdata"):
            return o.size
    return 0


def counters(m: str, mods: set[str] | None = None) -> tuple[str, ...]:
    """Wait counters an instruction increments (CDNA3 ISA §4.4)."""
    mods = mods or set()
    if is_flat_any(m):
        return ("vm", "lgkm") if m.startswith("flat_") else ("vm",)
    if is_mubuf(m):
        if is_cache_ctl(m):
            return ("vm",)
        return ("vm",)
    if is_ds(m):
        return ("lgkm",)
    if is_smem(m):
        return ("lgkm",)
    if m in ("s_sendmsg", "s_sendmsghalt"):
        return ("lgkm",)
    return ()


if __name__ == "__main__":
    d = regenerate()
    print(f"wrote {table_path()} ({d['count']} instructions)")
