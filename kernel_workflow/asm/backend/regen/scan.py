"""Scan a kernel's instruction body for register usage.

Deterministic per docs/03_declaration_layer/03 + kd_metadata_completion.md §2:
the resource counts are ``max register index + 1``. We scan ``v#`` / ``s#`` /
``a#`` operands and ``v[a:b]`` / ``s[a:b]`` / ``a[a:b]`` ranges. Special registers
(vcc, exec, m0, flat_scratch, ttmp…) are not numbered v/s/a operands, so they are
naturally excluded — the assembler reserves them separately.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_RE = {
    "v": (re.compile(r"(?<![\w.])v(\d+)\b"), re.compile(r"(?<![\w.])v\[(\d+):(\d+)\]")),
    "s": (re.compile(r"(?<![\w.])s(\d+)\b"), re.compile(r"(?<![\w.])s\[(\d+):(\d+)\]")),
    "a": (re.compile(r"(?<![\w.])a(\d+)\b"), re.compile(r"(?<![\w.])a\[(\d+):(\d+)\]")),
}


@dataclass
class RegUsage:
    max_vgpr: int = -1   # -1 = none used
    max_sgpr: int = -1
    max_agpr: int = -1

    @property
    def next_free_vgpr(self) -> int:
        return self.max_vgpr + 1 if self.max_vgpr >= 0 else 0

    @property
    def next_free_sgpr(self) -> int:
        return self.max_sgpr + 1 if self.max_sgpr >= 0 else 0

    @property
    def agpr_count(self) -> int:
        return self.max_agpr + 1 if self.max_agpr >= 0 else 0


def _is_instruction(line: str) -> bool:
    s = line.strip()
    if not s or s.startswith((".", ";", "#")):
        return False
    if s.endswith(":"):       # a label
        return False
    return True


def scan_line(line: str, usage: RegUsage) -> None:
    for key, (single, rng) in _RE.items():
        hi = -1
        for m in single.finditer(line):
            hi = max(hi, int(m.group(1)))
        for m in rng.finditer(line):
            hi = max(hi, int(m.group(1)), int(m.group(2)))
        if hi < 0:
            continue
        if key == "v":
            usage.max_vgpr = max(usage.max_vgpr, hi)
        elif key == "s":
            usage.max_sgpr = max(usage.max_sgpr, hi)
        else:
            usage.max_agpr = max(usage.max_agpr, hi)


def scan_body(lines: list[str]) -> RegUsage:
    u = RegUsage()
    for line in lines:
        if _is_instruction(line):
            scan_line(line, u)
    return u
