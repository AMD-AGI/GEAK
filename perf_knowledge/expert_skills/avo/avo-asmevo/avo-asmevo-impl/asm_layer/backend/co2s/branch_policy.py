"""Machine-enforced control-flow policy for recovered AMDGPU assembly."""

from __future__ import annotations

import os
import tempfile
from typing import Any

from . import recover
from . import repair
from . import toolchain as tcmod


def numeric_sopp_count(source: str) -> int:
    """Count numeric ``s_branch``/``s_cbranch*`` operands in assembly text."""
    total = 0
    for line in source.splitlines():
        match = repair._SOPP_BRANCH.match(line)
        if match and repair._parse_simm16(match.group(4)) is not None:
            total += 1
    return total


def _layout_from_objdump(objdump: str) -> dict[str, Any]:
    functions = []
    for name, insns in recover.parse_objdump_functions(objdump):
        addresses = []
        branches = []
        for address, text in insns:
            if address < 0 or repair._LABEL.match(text):
                continue
            addresses.append(address)
            match = repair._SOPP_BRANCH.match(text)
            if match and repair._parse_simm16(match.group(4)) is not None:
                branches.append([match.group(2), match.group(4)])
        functions.append({
            "name": name,
            "instruction_addresses": addresses,
            "numeric_branches": branches,
        })
    return {"functions": functions}


def layout_from_source(source_path: str, arch: str,
                       chain: tcmod.Toolchain | None = None) -> dict[str, Any]:
    """Assemble and disassemble *source_path* into a stable layout manifest."""
    chain = chain or tcmod.discover()
    if not (chain.can_assemble and chain.can_disassemble):
        raise RuntimeError("numeric branch policy requires llvm-mc and llvm-objdump")
    with tempfile.TemporaryDirectory(prefix="co2s_branch_policy_") as directory:
        obj = os.path.join(directory, "kernel.o")
        tcmod.assemble(chain, source_path, obj, arch)
        return _layout_from_objdump(tcmod.disassemble_full(chain, obj, arch))


def require_byte_stable_layout(source_path: str, arch: str,
                               baseline: dict[str, Any],
                               chain: tcmod.Toolchain | None = None) -> None:
    """Reject a numeric-branch candidate whose encoded layout changed."""
    candidate = layout_from_source(source_path, arch, chain)
    if candidate != baseline:
        raise RuntimeError(
            "numeric branch byte-stable fallback rejected candidate: encoded "
            "instruction addresses or branch immediates changed; recover "
            "symbolic labels before relayout"
        )
