# ported from OLD kernel_workflow/layer/scripts/isa_resources.py @044c6464 (body unchanged); the direct gate reads
# the same dump with its own moved copy (judge/direct_gate.py read_dump; drift test in tests/test_prepare_direct.py)
"""Per-kernel resources from a FlyDSL ISA dump (FLYDSL_DUMP_IR=1, FLYDSL_DUMP_DIR=<fresh dir>).

  read_dump(dir) -> {kernel: {vgpr, agpr_offset, sgpr, lds_bytes, scratch_bytes, threads,
                              loads, stores, coherent_loads, coherent_stores}}

``threads`` is the code object's ``.max_flat_workgroup_size`` (FlyDSL's ``known_block_size``).
``loads`` / ``stores`` count the kernel's global, buffer and flat load / store instructions;
``coherent_*`` those of them with ``sc1`` (gfx942: agent or system coherent, past this XCD's L2).
"""

from __future__ import annotations

import glob
import os
import re

_FIELDS = {
    "vgpr": r"\.amdhsa_next_free_vgpr\s+(\d+)",
    "agpr_offset": r"\.amdhsa_accum_offset\s+(\d+)",
    "sgpr": r"\.amdhsa_next_free_sgpr\s+(\d+)",
    "lds_bytes": r"\.amdhsa_group_segment_fixed_size\s+(\d+)",
    "scratch_bytes": r"\.amdhsa_private_segment_fixed_size\s+(\d+)",
}


def parse_isa(text: str) -> dict:
    out = {}
    for m in re.finditer(r"\.amdhsa_kernel\s+(\S+)(.*?)\.end_amdhsa_kernel", text, re.S):
        name, body = m.group(1), m.group(2)
        out[name] = {k: int(r.group(1)) if (r := re.search(p, body)) else None for k, p in _FIELDS.items()}
        out[name]["threads"] = None
        out[name].update(memory_ops(text, name))
    # amdgpu_metadata keys are sorted: a kernel's .name follows its .max_flat_workgroup_size
    # (and its .args entries, which may carry .name too, come before both).
    meta = re.search(r"\.amdgpu_metadata(.*?)\.end_amdgpu_metadata", text, re.S)
    for m in re.finditer(r"\.max_flat_workgroup_size:\s+(\d+)\s.*?\.name:\s+(\S+)", meta.group(1) if meta else "", re.S):
        if m.group(2) in out:
            out[m.group(2)]["threads"] = int(m.group(1))
    return out


def memory_ops(text: str, name: str) -> dict:
    """Vector memory loads / stores in the code of kernel ``name`` (its label up to its ``.size``)."""
    out = {"loads": 0, "stores": 0, "coherent_loads": 0, "coherent_stores": 0}
    code = re.search(rf"^{re.escape(name)}:\s*$(.*?)^\s*\.size\s+{re.escape(name)},", text, re.M | re.S)
    for m in re.finditer(r"^\s*(?:global|buffer|flat)_(load|store)\S*([^\n;]*)", code.group(1) if code else "", re.M):
        kind = m.group(1) + "s"
        out[kind] += 1
        if re.search(r"\bsc1\b", m.group(2)):
            out["coherent_" + kind] += 1
    return out


def read_dump(dump_dir: str) -> dict:
    res = {}
    for f in sorted(glob.glob(os.path.join(dump_dir, "**", "*final_isa.s"), recursive=True)):
        with open(f, errors="replace") as fh:
            res.update(parse_isa(fh.read()))
    return res


if __name__ == "__main__":      # MKREV: the D2 self-check command (python3 -B isa_resources.py <dump dir>)
    import json
    import sys
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit("usage: isa_resources.py <FLYDSL_DUMP_DIR of a fresh build>")
    _res = read_dump(sys.argv[1])
    print(json.dumps(_res, indent=1, sort_keys=True))
    sys.exit(0 if _res else "isa_resources: no *final_isa.s under the dump dir (build with FLYDSL_DUMP_IR=1)")
