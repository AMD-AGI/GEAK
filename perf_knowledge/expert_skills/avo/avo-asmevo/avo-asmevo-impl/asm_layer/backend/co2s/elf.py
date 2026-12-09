"""Minimal, dependency-free ELF64 reader for AMDGPU code objects.

Only the bits we need to recover a ``.s`` from a ``.co`` are implemented:
sections, dynamic/static symbols, and notes. This intentionally avoids
``pyelftools`` so the tool runs anywhere (incl. machines without ROCm).

Knowledge basis: docs/04_elf_code_object/ (ELF header, sections, symbols,
note metadata).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Optional

# ELF constants we care about.
EM_AMDGPU = 224
SHT_NOTE = 7
SHT_SYMTAB = 2
SHT_DYNSYM = 11
SHT_STRTAB = 3


@dataclass
class Section:
    name: str
    sh_type: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    addralign: int
    entsize: int
    data: bytes = b""


@dataclass
class Symbol:
    name: str
    info: int
    other: int
    shndx: int
    value: int
    size: int

    @property
    def bind(self) -> int:
        return self.info >> 4

    @property
    def stype(self) -> int:
        return self.info & 0xF


@dataclass
class Note:
    name: str
    ntype: int
    desc: bytes


@dataclass
class ElfFile:
    raw: bytes
    is_64: bool
    little_endian: bool
    e_machine: int
    e_flags: int
    abi_version: int
    sections: list[Section] = field(default_factory=list)
    symbols: list[Symbol] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)

    def section(self, name: str) -> Optional[Section]:
        for s in self.sections:
            if s.name == name:
                return s
        return None


class ElfError(ValueError):
    pass


def _cstr(buf: bytes, off: int) -> str:
    end = buf.find(b"\x00", off)
    if end < 0:
        end = len(buf)
    return buf[off:end].decode("utf-8", "replace")


def parse(raw: bytes) -> ElfFile:
    if len(raw) < 64 or raw[:4] != b"\x7fELF":
        raise ElfError("not an ELF file")
    ei_class = raw[4]
    ei_data = raw[5]
    abi_version = raw[8]
    if ei_class != 2:
        raise ElfError("only ELF64 is supported (AMDGPU code objects are ELF64)")
    endian = "<" if ei_data == 1 else ">"

    # Elf64_Ehdr: 16 (e_ident) then the rest.
    (
        e_type,
        e_machine,
        e_version,
        e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from(endian + "HHIQQQIHHHHHH", raw, 16)

    elf = ElfFile(
        raw=raw,
        is_64=True,
        little_endian=(ei_data == 1),
        e_machine=e_machine,
        e_flags=e_flags,
        abi_version=abi_version,
    )

    if e_shoff == 0 or e_shnum == 0:
        return elf

    # Read raw section headers first (names resolved via shstrtab).
    raw_hdrs = []
    for i in range(e_shnum):
        base = e_shoff + i * e_shentsize
        (
            sh_name,
            sh_type,
            sh_flags,
            sh_addr,
            sh_offset,
            sh_size,
            sh_link,
            sh_info,
            sh_addralign,
            sh_entsize,
        ) = struct.unpack_from(endian + "IIQQQQIIQQ", raw, base)
        raw_hdrs.append(
            (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
             sh_link, sh_info, sh_addralign, sh_entsize)
        )

    shstr_off = raw_hdrs[e_shstrndx][4]
    shstr_size = raw_hdrs[e_shstrndx][5]
    shstrtab = raw[shstr_off:shstr_off + shstr_size]

    for h in raw_hdrs:
        (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
         sh_link, sh_info, sh_addralign, sh_entsize) = h
        name = _cstr(shstrtab, sh_name)
        data = b"" if sh_type == 8 else raw[sh_offset:sh_offset + sh_size]  # SHT_NOBITS=8
        elf.sections.append(
            Section(name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
                    sh_link, sh_info, sh_addralign, sh_entsize, data)
        )

    _parse_symbols(elf, endian)
    _parse_notes(elf, endian)
    return elf


def _parse_symbols(elf: ElfFile, endian: str) -> None:
    for sec in elf.sections:
        if sec.sh_type not in (SHT_SYMTAB, SHT_DYNSYM):
            continue
        if sec.link >= len(elf.sections):
            continue
        strtab = elf.sections[sec.link].data
        count = sec.size // 24 if sec.entsize == 0 else sec.size // sec.entsize
        for i in range(count):
            off = i * 24
            if off + 24 > len(sec.data):
                break
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
                endian + "IBBHQQ", sec.data, off
            )
            elf.symbols.append(
                Symbol(_cstr(strtab, st_name), st_info, st_other, st_shndx, st_value, st_size)
            )


def _parse_notes(elf: ElfFile, endian: str) -> None:
    for sec in elf.sections:
        if sec.sh_type != SHT_NOTE:
            continue
        buf = sec.data
        pos = 0
        while pos + 12 <= len(buf):
            namesz, descsz, ntype = struct.unpack_from(endian + "III", buf, pos)
            pos += 12
            name = buf[pos:pos + namesz]
            name = name.split(b"\x00", 1)[0].decode("utf-8", "replace")
            pos += (namesz + 3) & ~3
            desc = buf[pos:pos + descsz]
            pos += (descsz + 3) & ~3
            elf.notes.append(Note(name, ntype, desc))


def find_kd_symbols(elf: ElfFile) -> list[Symbol]:
    """Return symbols that look like kernel descriptors (``name.kd``, size 64)."""
    return [s for s in elf.symbols if s.name.endswith(".kd")]


def symbol_bytes(elf: ElfFile, sym: Symbol) -> bytes:
    """Read the bytes a symbol points at, via its owning section."""
    if sym.shndx == 0 or sym.shndx >= len(elf.sections):
        return b""
    sec = elf.sections[sym.shndx]
    start = sym.value - sec.addr
    if start < 0:
        start = sym.value  # some objects use file-relative values
    return sec.data[start:start + sym.size]
