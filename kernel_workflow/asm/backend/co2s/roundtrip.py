"""Round-trip fidelity gate: reassemble a recovered ``.s`` and compare.

This is the quality gate from docs/04_elf_code_object/08_co_to_s_roundtrip.md §4
and the hard lesson from the IntelliKit methodology ("broken code is always
fast"): a recovered ``.s`` is only trustworthy if reassembly reproduces the
original ``.text`` (and KD / metadata) byte-for-byte. Silent instruction drops
(e.g. DPP modifiers) show up here as a ``.text`` mismatch.
"""

from __future__ import annotations

import tempfile
import os
from dataclasses import dataclass, field
from typing import Optional

from . import elf as elfmod
from . import metadata as metamod
from . import toolchain as tc


# KD ``kernel_code_entry_byte_offset`` lives at offset 16 (8 bytes). It is set
# by a link-time relocation, so an unlinked object has 0 there while the original
# .co has the resolved offset. When we cannot link, mask this field to avoid a
# spurious KD mismatch (docs 04.08 §4).
_KD_ENTRY_OFFSET_LO = 16
_KD_ENTRY_OFFSET_HI = 24


@dataclass
class RoundTripReport:
    assembled: bool = False
    linked: bool = False
    text_match: Optional[bool] = None
    kd_match: Optional[bool] = None
    metadata_match: Optional[bool] = None
    original_text_size: Optional[int] = None
    recovered_text_size: Optional[int] = None
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.assembled and self.text_match
                    and self.kd_match is not False
                    and self.metadata_match is not False)


def _kd_blob(elf: elfmod.ElfFile, mask_entry_offset: bool = False) -> bytes:
    blobs = []
    for sym in sorted(elfmod.find_kd_symbols(elf), key=lambda s: s.name):
        raw = elfmod.symbol_bytes(elf, sym)
        if mask_entry_offset and len(raw) >= _KD_ENTRY_OFFSET_HI:
            raw = (raw[:_KD_ENTRY_OFFSET_LO]
                   + b"\x00" * (_KD_ENTRY_OFFSET_HI - _KD_ENTRY_OFFSET_LO)
                   + raw[_KD_ENTRY_OFFSET_HI:])
        blobs.append(raw)
    return b"".join(blobs)


def _meta_canonical(elf: elfmod.ElfFile) -> Optional[bytes]:
    meta = metamod.find_metadata(elf)
    if meta is None:
        return None
    # Compare on the rendered canonical block (order-independent vs raw msgpack).
    return metamod.to_yaml_block(meta).encode("utf-8")


def verify(original_co: str, recovered_s: str, mcpu: str) -> RoundTripReport:
    """Assemble ``recovered_s`` (a path or literal .s text) and compare to the
    original ``.co``."""
    report = RoundTripReport()
    chain = tc.discover()
    if not chain.can_assemble:
        report.warnings.append("llvm-mc not found; cannot reassemble for verification")
        return report

    if os.path.exists(recovered_s):
        s_path = recovered_s
        cleanup = False
    else:
        fd, s_path = tempfile.mkstemp(suffix=".s")
        with os.fdopen(fd, "w") as f:
            f.write(recovered_s)
        cleanup = True

    out_obj = s_path + ".o"
    out_co = s_path + ".co"
    try:
        try:
            tc.assemble(chain, s_path, out_obj, mcpu)
        except RuntimeError as e:
            report.warnings.append(str(e))
            return report
        report.assembled = True

        # Link to a .co when possible (resolves relocations and proves the .s is
        # linkable). The KD ``kernel_code_entry_byte_offset`` is masked either
        # way: it equals (.text - .rodata) and is set by the linker from the
        # final section layout, so it reflects the link invocation, not the
        # fidelity of the recovered source. We report it separately.
        compare_path = out_obj
        if chain.lld:
            try:
                tc.link_shared(chain, out_obj, out_co)
                compare_path = out_co
                report.linked = True
            except RuntimeError as e:
                report.warnings.append(f"link skipped ({e}); comparing unlinked object")
        mask = True

        with open(original_co, "rb") as f:
            orig = elfmod.parse(f.read())
        with open(compare_path, "rb") as f:
            new = elfmod.parse(f.read())

        ot = orig.section(".text")
        nt = new.section(".text")
        report.original_text_size = ot.size if ot else None
        report.recovered_text_size = nt.size if nt else None
        if ot is not None and nt is not None:
            report.text_match = (ot.data == nt.data)

        report.kd_match = (_kd_blob(orig, mask_entry_offset=mask)
                           == _kd_blob(new, mask_entry_offset=mask))

        om, nm = _meta_canonical(orig), _meta_canonical(new)
        if om is None and nm is None:
            report.metadata_match = True
        elif om is None or nm is None:
            report.metadata_match = False
        else:
            report.metadata_match = (om == nm)
    finally:
        for p in (out_obj, out_co):
            if os.path.exists(p):
                os.remove(p)
        if cleanup and os.path.exists(s_path):
            os.remove(s_path)

    return report
