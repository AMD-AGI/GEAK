# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""Shared CFG dataflow helpers."""
from __future__ import annotations

from .parse import Kernel


def exec_state(k: Kernel) -> list[str]:
    """Per instruction (state *before* it): 'full' if EXEC is provably the launch mask (all lanes of a full wave),
    else 'restricted'. EXEC becomes restricted by any write except s_mov_b64 exec, -1 or a restore from an SGPR
    pair that was copied from EXEC while it was full (s_mov_b64 / s_*_saveexec_b64 destination)."""
    n = len(k.insts)
    res = ["restricted"] * n
    if not k.blocks:
        return res
    # state: (exec_full: bool, frozenset of SGPR-pair bases holding a full-EXEC copy)
    IN: dict[int, tuple[bool, frozenset]] = {0: (True, frozenset())}
    work = [0]
    seen = 0
    while work and seen < 10000:
        seen += 1
        b = work.pop(0)
        full, saved = IN[b]
        saved = set(saved)
        blk = k.blocks[b]
        for i in range(blk.start, blk.end):
            inst = k.insts[i]
            res[i] = "full" if full else "restricted"
            m = inst.mnem
            writes_exec = any(r.file == "exec" for r, _ in inst.writes)
            # copies of EXEC
            if m == "s_mov_b64" and len(inst.ops) == 2 and inst.ops[1].kind == "reg" and inst.ops[1].reg.file == "exec" \
                    and inst.ops[0].kind == "reg" and inst.ops[0].reg.file == "s":
                if full:
                    saved.add(inst.ops[0].reg.lo)
                else:
                    saved.discard(inst.ops[0].reg.lo)
                continue
            if m.endswith("saveexec_b64") and inst.ops and inst.ops[0].kind == "reg" and inst.ops[0].reg.file == "s":
                if full:
                    saved.add(inst.ops[0].reg.lo)
                else:
                    saved.discard(inst.ops[0].reg.lo)
            # SGPR writes invalidate saved copies
            for r, _ in inst.writes:
                if r.file == "s":
                    for base in list(saved):
                        if r.lo <= base + 1 and base <= r.hi and not (m.endswith("saveexec_b64") and base == r.lo):
                            saved.discard(base)
            if writes_exec:
                src = inst.ops[1] if m in ("s_mov_b64",) and len(inst.ops) == 2 else None
                if src is not None and src.kind == "imm" and src.value in (-1, 0xFFFFFFFFFFFFFFFF):
                    full = True
                elif src is not None and src.kind == "reg" and src.reg.file == "s" and src.reg.lo in saved:
                    full = True
                else:
                    full = False
        out = (full, frozenset(saved))
        for s in blk.succs:
            old = IN.get(s)
            new = out if old is None else (old[0] and out[0], old[1] & out[1])
            if old is None or new != old:
                IN[s] = new
                if s not in work:
                    work.append(s)
    return res
