# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""Resource / occupancy report (rules RS-*).

gfx942 (CDNA3) per SIMD: 512 unified VGPRs per lane (ArchVGPR [0, accum_offset) + AGPRs), allocation granule 8,
at most 8 waves; 4 SIMDs and 64 KiB LDS per CU; a workgroup's waves are spread over the 4 SIMDs of one CU.
Sources: LLVM AMDGPUUsage (gfx90a/gfx942 VGPR allocation, accum_offset), CDNA3 ISA §2-3.
Register pressure: backward liveness on the CFG (max simultaneously live VGPR/AGPR/SGPR units, per loop).
"""
from __future__ import annotations

from . import constraints as C
from .parse import Kernel
from .rules import Finding, mk

VGPRS_PER_SIMD = 512
VGPR_GRANULE = 8
MAX_WAVES_SIMD = 8
SGPRS_PER_SIMD = 800
SGPR_GRANULE = 16
LDS_PER_CU = 65536
SIMDS_PER_CU = 4


def liveness(k: Kernel):
    """Return (live_in per block as set of units, per-inst live count of v/a/s after the instruction)."""
    nb = len(k.blocks)
    use = [set() for _ in range(nb)]
    defs = [set() for _ in range(nb)]
    for b in k.blocks:
        for inst in k.block_insts(b):
            for r, _ in inst.reads:
                for u in r.units():
                    if u not in defs[b.id]:
                        use[b.id].add(u)
            for r, _ in inst.writes:
                defs[b.id].update(r.units())
    live_in = [set() for _ in range(nb)]
    live_out = [set() for _ in range(nb)]
    changed = True
    it = 0
    while changed and it < 200:
        changed = False
        it += 1
        for b in reversed(k.blocks):
            out = set()
            for s in b.succs:
                out |= live_in[s]
            inn = use[b.id] | (out - defs[b.id])
            if out != live_out[b.id] or inn != live_in[b.id]:
                live_out[b.id], live_in[b.id] = out, inn
                changed = True
    counts = [None] * len(k.insts)
    for b in k.blocks:
        live = set(live_out[b.id])
        for inst in reversed(k.block_insts(b)):
            counts[inst.idx] = (sum(1 for f, _ in live if f == "v"), sum(1 for f, _ in live if f == "a"),
                                sum(1 for f, _ in live if f == "s"))
            for r, _ in inst.writes:
                live.difference_update(r.units())
            for r, _ in inst.reads:
                live.update(r.units())
    return live_in, counts


def loops(k: Kernel) -> list[tuple[int, int]]:
    """Natural-loop-ish regions: (header block, latch block) for back edges (succ id <= own id)."""
    out = []
    for b in k.blocks:
        for s in b.succs:
            if s <= b.id:
                out.append((s, b.id))
    return out


def report(k: Kernel, launch: dict | None = None) -> tuple[dict, list[Finding]]:
    d = k.descriptor
    fs: list[Finding] = []
    maxv, maxa, maxs = C.max_reg(k, "v"), C.max_reg(k, "a"), C.max_reg(k, "s")
    nfv = d.get("amdhsa_next_free_vgpr", d.get("_vgpr_alloc"))
    acc = d.get("amdhsa_accum_offset")
    nfs = d.get("amdhsa_next_free_sgpr")
    rep: dict = {"vgpr_used": maxv + 1, "agpr_used": maxa + 1, "sgpr_used": maxs + 1,
                 "next_free_vgpr": nfv, "accum_offset": acc, "next_free_sgpr": nfs}
    if nfv is None:
        # no descriptor (e.g. objdump text): estimate from use
        tot = (acc if (acc and maxa >= 0) else maxv + 1) + (maxa + 1 if maxa >= 0 else 0)
    else:
        tot = int(nfv)
    alloc = max(VGPR_GRANULE, ((tot + VGPR_GRANULE - 1) // VGPR_GRANULE) * VGPR_GRANULE)
    rep["vgpr_alloc"] = alloc
    waves_vgpr = min(MAX_WAVES_SIMD, VGPRS_PER_SIMD // alloc)
    sg = (int(nfs) if nfs is not None else maxs + 1) + 6          # + VCC, FLAT_SCRATCH, XNACK_MASK
    sg_alloc = ((sg + SGPR_GRANULE - 1) // SGPR_GRANULE) * SGPR_GRANULE
    waves_sgpr = min(MAX_WAVES_SIMD, SGPRS_PER_SIMD // max(sg_alloc, 1))
    lds = d.get("amdhsa_group_segment_fixed_size", (k.metadata or {}).get(".group_segment_fixed_size", 0)) or 0
    wg, exact = C.workgroup_size(k, launch)
    rep.update({"waves_per_simd_vgpr": waves_vgpr, "waves_per_simd_sgpr": waves_sgpr, "lds_bytes": int(lds),
                "workgroup_size": wg, "workgroup_size_exact": exact})
    occ = min(waves_vgpr, waves_sgpr)
    if wg:
        wpw = (wg + 63) // 64
        per_simd = (wpw + SIMDS_PER_CU - 1) // SIMDS_PER_CU
        rep["waves_per_workgroup"] = wpw
        if per_simd > waves_vgpr:
            fs.append(mk("RS-WG-FIT", k, None, f"workgroup of {wg} threads = {wpw} waves needs {per_simd} waves per "
                         f"SIMD but {alloc} VGPRs/lane allow only {waves_vgpr}",
                         "reduce VGPR use or the workgroup size", severity="error" if exact else "warn"))
        wg_per_cu_vgpr = (waves_vgpr * SIMDS_PER_CU) // wpw if wpw else 0
        wg_per_cu_lds = (LDS_PER_CU // int(lds)) if lds else 10 ** 6
        if int(lds) > LDS_PER_CU:
            fs.append(mk("RS-WG-FIT", k, None, f"LDS {lds} bytes > {LDS_PER_CU} per CU"))
        wg_cu = min(wg_per_cu_vgpr, wg_per_cu_lds, 16)
        rep["workgroups_per_cu"] = wg_cu
        occ = min(occ, (wg_cu * wpw) // SIMDS_PER_CU if wpw else occ)
    rep["occupancy_waves_per_simd"] = occ
    # pressure
    if k.blocks:
        _, counts = liveness(k)
        peak = max(((c[0] if c else 0), i) for i, c in enumerate(counts))
        peak_a = max(((c[1] if c else 0), i) for i, c in enumerate(counts))
        rep["max_live_vgpr"] = peak[0]
        rep["max_live_vgpr_line"] = k.insts[peak[1]].line if k.insts else None
        rep["max_live_agpr"] = peak_a[0]
        lp = []
        for h, latch in loops(k):
            st, en = k.blocks[h].start, k.blocks[latch].end
            m = max((counts[i][0] for i in range(st, en) if counts[i]), default=0)
            lp.append({"header_line": k.insts[st].line, "end_line": k.insts[en - 1].line, "max_live_vgpr": m,
                       "insts": en - st})
        rep["loops"] = lp
    fs.append(mk("RS-OCCUPANCY", k, None, f"occupancy {occ} waves/SIMD (VGPR {alloc}/lane -> {waves_vgpr}, SGPR "
                 f"{sg_alloc} -> {waves_sgpr}, LDS {lds} B, WG {wg})", data=rep))
    if nfv is not None and maxv >= 0:
        used = (acc if (acc is not None and maxa >= 0) else maxv + 1) + (maxa + 1 if maxa >= 0 else 0)
        used_alloc = ((used + VGPR_GRANULE - 1) // VGPR_GRANULE) * VGPR_GRANULE
        if alloc - used_alloc >= VGPR_GRANULE:
            better = min(MAX_WAVES_SIMD, VGPRS_PER_SIMD // max(used_alloc, VGPR_GRANULE))
            fs.append(mk("RS-OVERALLOC", k, None, f"descriptor allocates {alloc} VGPRs/lane but the highest register "
                         f"used needs {used_alloc}" + (f" (occupancy {waves_vgpr} -> {better} waves/SIMD possible)"
                                                       if better > waves_vgpr else ""),
                         "superasm derives next_free_vgpr from the register file size passed to vregs(); size it to use"))
    if int(d.get("amdhsa_private_segment_fixed_size", 0) or 0) > 0 or any(
            i.mnem.startswith("scratch_") for i in k.insts):
        fs.append(mk("RS-SCRATCH", k, None, f"scratch in use ({d.get('amdhsa_private_segment_fixed_size', 0)} "
                     f"bytes/lane)"))
    return rep, fs


def check(af, k: Kernel, launch: dict | None = None) -> list[Finding]:
    return report(k, launch)[1]
