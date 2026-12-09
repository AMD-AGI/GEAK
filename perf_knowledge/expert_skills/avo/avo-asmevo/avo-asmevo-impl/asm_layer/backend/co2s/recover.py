"""Recover a ``.s`` (instructions + KD + metadata) from a ``.co``.

Strategy (docs/04_elf_code_object/08_co_to_s_roundtrip.md):
- The instruction body and a reassemblable declaration layer come from modern
  ``llvm-objdump`` (the AMDGPU backend is built for round-trip).
- Independently, we reconstruct the declaration layer straight from the binary
  (KD bytes + metadata note) without any toolchain. This is the dependency-free
  fallback and a cross-check that does not trust the disassembler.

What is *not* recoverable lives in docs 04.08 §5 (source comments, line numbers,
original local-label names). Per-sample fidelity is proven by round-trip
(see roundtrip.py), not assumed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from . import elf as elfmod
from . import kd as kdmod
from . import metadata as metamod
from . import repair as repairmod
from . import toolchain as tc

_STT_FUNC = 2


@dataclass
class RecoverResult:
    target: Optional[str]
    arch: Optional[str]
    kernels: list[str] = field(default_factory=list)
    declaration_layer: str = ""      # from-binary KD + metadata (dependency-free)
    full_s: Optional[str] = None     # reassemblable .s via llvm-objdump, if available
    warnings: list[str] = field(default_factory=list)


def _clean_objdump(text: str) -> str:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.endswith("file format elf64-amdgpu"):
            continue
        if stripped.startswith("Disassembly of section"):
            continue
        out.append(line)
    # collapse leading blank lines
    while out and not out[0].strip():
        out.pop(0)
    return "\n".join(out) + "\n"


_OBJDUMP_HEADER = re.compile(r"^([0-9A-Fa-f]+)\s+<([^>]+)>:\s*$")
_INTERIOR_LABEL = re.compile(r"^(?:label_[0-9A-Fa-f]+|\.L[\w.$]+)$")


def _clean_insn(line: str) -> str:
    """Strip the trailing ``// addr: encoding`` comment objdump appends (the
    AMDGPU backend emits it even with --no-show-raw-insn) and trailing space."""
    idx = line.find("//")
    if idx >= 0:
        line = line[:idx]
    return line.rstrip()


_OBJDUMP_ADDR = re.compile(r"//\s*([0-9A-Fa-f]+):")


def parse_objdump_functions(text: str) -> list[tuple[str, list[tuple[int, str]]]]:
    """Split ``llvm-objdump -d`` output into ``(symbol, [(addr, insn)])`` blocks,
    in disassembly (address) order. The instruction text has the trailing
    ``// addr: encoding`` comment removed (so it reassembles); the address is
    captured from that comment for relocation repair."""
    funcs: list[tuple[str, list[tuple[int, str]]]] = []
    cur_name: Optional[str] = None
    cur_insns: list[tuple[int, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.endswith("file format elf64-amdgpu"):
            continue
        if stripped.startswith("Disassembly of section"):
            continue
        m = _OBJDUMP_HEADER.match(stripped)
        if m:
            address = int(m.group(1), 16)
            name = m.group(2)
            if cur_name is not None and _INTERIOR_LABEL.fullmatch(name):
                cur_insns.append((address, f"{name}:"))
                continue
            if cur_name is not None:
                funcs.append((cur_name, cur_insns))
            cur_name = name
            cur_insns = []
            continue
        if cur_name is not None:
            if stripped == "...":
                continue  # objdump zero-run elision marker, not an instruction
            am = _OBJDUMP_ADDR.search(line)
            addr = int(am.group(1), 16) if am else -1
            insn = _clean_insn(line)
            if insn.strip():
                cur_insns.append((addr, insn))
    if cur_name is not None:
        funcs.append((cur_name, cur_insns))
    return funcs


def build_declaration_layer(elf: elfmod.ElfFile, meta: Optional[dict],
                            arch: str = "gfx942") -> tuple[str, list[str]]:
    """Reconstruct ``.amdhsa_kernel`` block(s) + ``.amdgpu_metadata`` from the
    binary alone (no toolchain). Returns (text, kernel_names)."""
    parts: list[str] = []
    names: list[str] = []

    # Readable per-kernel counts from metadata (authoritative for VGPR/SGPR).
    meta_by_name: dict[str, dict] = {}
    if meta:
        for k in metamod.kernels(meta):
            nm = k.get(".name")
            if isinstance(nm, str):
                meta_by_name[nm] = k

    for sym in elfmod.find_kd_symbols(elf):
        kname = sym.name[:-3]  # strip ".kd"
        names.append(kname)
        raw = elfmod.symbol_bytes(elf, sym)
        if len(raw) < kdmod.KD_SIZE:
            parts.append(f"\t; <kd bytes unavailable for {kname}>")
            continue
        descriptor = kdmod.decode(raw)
        mk = meta_by_name.get(kname, {})
        vgpr = mk.get(".vgpr_count")
        sgpr = mk.get(".sgpr_count")
        parts.append(
            kdmod.emit_amdhsa_kernel(
                kname,
                descriptor,
                vgpr_count=vgpr if isinstance(vgpr, int) else None,
                sgpr_count=sgpr if isinstance(sgpr, int) else None,
                arch=arch,
            )
        )

    decl = "\n".join(parts)
    if meta:
        decl += "\n" + metamod.to_yaml_block(meta)
    return decl, names


def build_full_s(elf: elfmod.ElfFile, meta: Optional[dict], objdump_text: str,
                 target: Optional[str], arch: str = "gfx942",
                 symbolize_branches: bool = True) -> str:
    """Assemble a complete, reassemblable ``.s`` from the disassembled ``.text``
    plus the reconstructed declaration layer (KD blocks + metadata).

    Layout mirrors the AMDGPU AsmPrinter (per-function ``.text`` body, the
    interleaved ``.amdhsa_kernel`` in ``.rodata``, then ``.size``), so that
    reassembling + linking reproduces the original ``.co`` byte-for-byte."""
    funcs = parse_objdump_functions(objdump_text)

    # Map function addresses -> symbol, so PC-relative calls can be re-symbolized.
    sym_by_addr: dict[int, str] = {}
    for s in elf.symbols:
        if s.stype == _STT_FUNC and s.shndx != 0 and s.name:
            sym_by_addr.setdefault(s.value, s.name)

    # KD bytes + metadata counts, keyed by kernel name.
    kd_by_name: dict[str, kdmod.KernelDescriptor] = {}
    for sym in elfmod.find_kd_symbols(elf):
        kname = sym.name[:-3]
        raw = elfmod.symbol_bytes(elf, sym)
        if len(raw) >= kdmod.KD_SIZE:
            kd_by_name[kname] = kdmod.decode(raw)
    counts: dict[str, dict] = {}
    if meta:
        for k in metamod.kernels(meta):
            nm = k.get(".name")
            if isinstance(nm, str):
                counts[nm] = k

    parts: list[str] = []
    if target:
        parts.append(f'\t.amdgcn_target "{target}"')
    parts.append("\t.amdhsa_code_object_version 5")

    for name, insns in funcs:
        is_kernel = name in kd_by_name
        insn_texts, _ = repairmod.resymbolize_pc_relative(insns, sym_by_addr)
        if symbolize_branches:
            repaired_insns = [
                (address, text)
                for (address, _), text in zip(insns, insn_texts)
            ]
            insn_texts, _, _ = repairmod.resymbolize_sopp_branches(repaired_insns)
        insn_texts, _ = repairmod.legalize_constant_bus(insn_texts)
        parts.append("\t.text")
        # objdump labels ``.text`` content not covered by a named symbol (e.g.
        # alignment NOP padding before the first kernel) with the SECTION name,
        # ``<.text>``. Emitting that as a ``.text:`` label collides with the
        # section symbol ("symbol '.text' is already defined"), so emit the bytes
        # raw -- no label/.type/.size. Any ``.``-prefixed name is section-like,
        # never a real function symbol.
        if name.startswith("."):
            parts.extend(insn_texts)
            continue
        if is_kernel:
            parts.append(f"\t.globl\t{name}")
            parts.append("\t.p2align\t8")
        else:
            parts.append("\t.p2align\t2")
        parts.append(f"\t.type\t{name},@function")
        parts.append(f"{name}:")
        parts.extend(insn_texts)
        if is_kernel:
            parts.append('\t.section\t.rodata,"a",@progbits')
            parts.append("\t.p2align\t6, 0x0")
            mk = counts.get(name, {})
            vgpr = mk.get(".vgpr_count")
            sgpr = mk.get(".sgpr_count")
            block = kdmod.emit_amdhsa_kernel(
                name, kd_by_name[name],
                vgpr_count=vgpr if isinstance(vgpr, int) else None,
                sgpr_count=sgpr if isinstance(sgpr, int) else None,
                arch=arch,
            )
            parts.append(block.rstrip("\n"))
            parts.append("\t.text")
        parts.append(f"\t.size\t{name}, .-{name}")

    if meta:
        parts.append(metamod.to_yaml_block(meta).rstrip("\n"))
    return "\n".join(parts) + "\n"


def recover(co_path: str, mcpu: Optional[str] = None,
            symbolize_branches: bool = True) -> RecoverResult:
    with open(co_path, "rb") as f:
        raw = f.read()
    elf = elfmod.parse(raw)

    meta = metamod.find_metadata(elf)
    target = metamod.target_triple(meta) if meta else None
    arch = tc.gfx_from_eflags(elf.e_flags)
    if not mcpu:
        mcpu = arch or (target.split("--")[-1] if target and "--" in target else None)

    result = RecoverResult(target=target, arch=arch)

    if elf.e_machine != elfmod.EM_AMDGPU:
        result.warnings.append(
            f"e_machine={elf.e_machine} is not EM_AMDGPU(224); is this an AMDGPU code object?"
        )

    decl, names = build_declaration_layer(elf, meta, arch=mcpu or arch or "gfx942")
    result.declaration_layer = decl
    result.kernels = names

    if not meta:
        result.warnings.append("no NT_AMDGPU_METADATA note found (.args/counts unavailable)")
    if not names:
        result.warnings.append("no '*.kd' symbols found; KD could not be located")
    if meta:
        bad = metamod.unrepresentable_arg_names(meta)
        if bad:
            result.warnings.append(
                "metadata arg name(s) {!r} are YAML-bool tokens; llvm-mc cannot "
                "reassemble this .amdgpu_metadata from text (even quoted), so a full "
                "round-trip will fail with 'invalid HSA metadata'. Optimize via the "
                "ABI-preserving 'co2s patch' route, which keeps the original (binary "
                "msgpack) metadata note intact.".format(bad)
            )

    chain = tc.discover()
    if chain.can_disassemble and mcpu:
        try:
            dis = tc.disassemble_full(chain, co_path, mcpu)
            result.full_s = build_full_s(
                elf, meta, dis, target, arch=mcpu or arch or "gfx942",
                symbolize_branches=symbolize_branches)
        except RuntimeError as e:
            result.warnings.append(str(e))
    else:
        if not chain.can_disassemble:
            result.warnings.append(
                "llvm-objdump not found: emitting declaration layer only "
                "(run on a ROCm machine for the full reassemblable .s)"
            )
        if not mcpu:
            result.warnings.append("could not determine target arch (pass --mcpu)")

    return result
