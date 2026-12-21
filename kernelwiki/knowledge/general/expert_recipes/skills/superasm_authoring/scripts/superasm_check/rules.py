# superasm_check — compiler-style static checks for superasm (ROCm Super Assembler) / gfx942 assembly
"""Rule registry: every check the tool makes, with its severity and SOURCE
(``python -m superasm_check rules --format md`` prints the table).

Sources:
  ISA     = AMD CDNA3 ISA manual (SuperAssembler doc/machine_readable_spec/cdna3/README.md), section given
  LLVM    = LLVM AMDGPU backend behaviour on gfx942: GCNHazardRecognizer via
            ``llc -mcpu=gfx942 -run-pass=post-RA-hazard-rec`` on hand-written MIR (2-instruction probes; the per-MFMA
            results are kept in data/mfma_wait_states.json) or the llvm-mc assembler
  GPU     = micro-experiment on MI300X (E1-E8; numbers in the wiki page backend/superasm/verification.md)
  PITFALL = numbered entry of backend/superasm/pitfalls.md that motivated the rule
Severity: error = the code is wrong on gfx942 per a verified source; warn = likely wrong / unverified /
depends on runtime values; info = report only.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rule:
    id: str
    category: str      # hazards | constraints | waitcnt | resources
    severity: str      # error | warn | info
    title: str
    source: str
    evidence: str = ""
    pitfalls: tuple[int, ...] = ()
    verified: bool = True


RULES: dict[str, Rule] = {}


def R(*a, **k):
    r = Rule(*a, **k)
    RULES[r.id] = r
    return r


# ------------------------------------------------------------------------------------------------ hazards (NOPs)
HZ = "hazards"
LLVM_HZ = "LLVM GCNHazardRecognizer (llc -mcpu=gfx942 -run-pass=post-RA-hazard-rec), probe "
R("HZ-VALU-VGPR-LANEREAD", HZ, "error", "VALU writes VGPR -> v_readlane/v_readfirstlane reads it: 1 wait state",
  "ISA §4.5 Table 11 ('VALU writes VGPRn -> v_readlane vsrc0 reads VGPRn: 1'); " + LLVM_HZ + "valu_vgpr__readfirstlane=1",
  "GPU E1 lane_rfl/lane_rl63: 0 wait states -> 100% wrong lanes in every launch", (11,))
R("HZ-VALU-SGPR-LANESEL", HZ, "error", "VALU writes SGPR/VCC -> v_readlane/v_writelane uses it as lane select: 4",
  "ISA §4.5 Table 11; " + LLVM_HZ + "valu_sgpr__readlane_lanesel=4, valu_sgpr__writelane_lanesel=4")
R("HZ-VALU-SGPR-VMEM", HZ, "error", "VALU writes SGPR -> VMEM (MUBUF/FLAT) reads that SGPR: 5",
  "ISA §4.5 Table 11 ('Hardware assumes there is no dependency'); " + LLVM_HZ + "valu_sgpr__global_saddr=5, "
  "valu_sgpr__buffer_soffset=5, valu_sgpr__buffer_srsrc=5 (SALU writer: 0; SMEM/DS reader: 0)",
  "GPU E6 sgpr_vmem: 0-3 wait states -> wrong buffer read on ~30% of lanes / illegal memory access with an "
  "uninitialised base; 4 clean (LLVM keeps 5)")
R("HZ-VALU-SGPR-VALU", HZ, "warn", "VALU writes SGPR/VCC (v_cmp, v_readlane, v_readfirstlane, v_add_co, v_div_scale) "
  "-> VALU reads that SGPR as a constant operand: 2 (ISA + LLVM), NOT reproduced on MI300X",
  "ISA §4.5 Table 11 ('VALU writes SGPR/VCC -> VALU reads SGPR as constant: 2'); " + LLVM_HZ +
  "valu_cmp_sgpr__valu_const=2, valu_cmp_vcc__valu_const_vcc_lo=2, valu_readfirstlane__valu_const=2 (SALU reader: 0)",
  "GPU E8 sgpr_const/sgpr_mov (v_readlane s20 -> v_add/v_mov reading s20, 0 and 1 wait states, 1 and 8+ waves/SIMD, "
  "4x50 launches x 262144 lanes): 0 wrong lanes -> warn (spec says 2; aiter topksoftmax ships this pattern)")
R("HZ-VALU-SGPR-MASK", HZ, "info", "VALU writes SGPR/VCC (v_cmp, v_add_co ...) -> VALU reads it as a lane mask or "
  "carry-in (v_cndmask mask, v_addc/v_subb carry-in): LLVM inserts 2, the ISA says carry-in needs 0",
  "ISA §4.5 Table 11 ('VALU reads SGPR as carry-in: 0'); " + LLVM_HZ + "valu_cmp_vcc__cndmask_e32=2, "
  "valu_cmp_sgpr__cndmask_mask=2, valu_addco_vcc__addc_carry=2, valu_cmp_sgpr__addc_carry_sgpr=2",
  "GPU E8 sgpr_mask/sgpr_mask_e64/carry (0 and 1 wait states, 2x50 launches each occupancy): 0 wrong lanes -> info")
R("HZ-VALU-VCC-DIVFMAS", HZ, "error", "VALU writes VCC -> v_div_fmas: 4",
  "ISA §4.5 Table 11; " + LLVM_HZ + "valu_vcc__div_fmas=4 (SALU writer: 0)", "", (11,))
R("HZ-VALU-VGPR-DPP", HZ, "error", "VALU writes VGPR -> DPP reads it as the permuted source (src0): 2",
  "ISA §4.5 Table 11; " + LLVM_HZ + "valu_vgpr__dpp_src=2", "GPU E2 dpp_src0: 0 wait states -> 100% wrong lanes, "
  "1 wait state clean (LLVM keeps 2)", (11,))
R("HZ-DPP-SRC1", HZ, "info", "VALU writes VGPR -> DPP reads it as the NON-permuted src1: LLVM inserts 2",
  LLVM_HZ + "valu_vgpr__dpp_src (LLVM checks every VGPR use of a DPP op)", "GPU E2b dpp_src1 / dpp_src1_f32 (exact "
  "H2 wvsplitk reduction chain, 0 and 1 wait states, 4x50 launches): 0 wrong lanes -> info")
R("HZ-VALU-EXEC-DPP", HZ, "error", "VALU writes EXEC (v_cmpx) -> DPP op: 5",
  "ISA §4.5 Table 11 ('ALU does not forward EXEC to DPP'); " + LLVM_HZ + "valu_exec__dpp=5 (SALU writer: 0)",
  "GPU E3 exec_dpp: 0-3 wait states -> 100% wrong, 4 clean (LLVM keeps 5)", (11,))
R("HZ-VALU-EXEC-LANE", HZ, "error", "VALU writes EXEC (v_cmpx) -> v_readlane/v_readfirstlane/v_writelane: 4",
  LLVM_HZ + "valu_exec__readlane=4")
R("HZ-VALU-EXEC-VALUREAD", HZ, "error", "VALU writes EXEC (v_cmpx) -> VALU reads EXEC as a constant: 2",
  "ISA §4.5 Table 11 (v_cmpx row); " + LLVM_HZ + "valu_exec__valu_reads_exec=2")
R("HZ-VALU-EXEC-MFMA", HZ, "error", "VALU writes EXEC (v_cmpx) -> MFMA: 4",
  "ISA §7.5 Table 37 ('CDNA doesn't support execution mask forwarding with XDL/DGEMM'); " + LLVM_HZ + "valu_exec__mfma=4")
R("HZ-TRANS-VALU", HZ, "error", "Transcendental VALU (v_exp/v_log/v_rcp/v_rsq/v_sqrt/v_sin/v_cos) -> non-trans VALU "
  "consumes the result: 1", "ISA §4.5 Table 11 + Table 12; " + LLVM_HZ + "trans__valu=1, rcp__valu=1 (trans->trans 0, "
  "trans->store 0)", "GPU E4 trans: 0 wait states -> 100% wrong lanes", (11,))
R("HZ-DSTSEL-VALU", HZ, "error", "VALU with SDWA dst_sel != DWORD (sub-dword result position) -> VALU consumes the "
  "result: 1", "ISA §4.5 Table 11 (OPSEL/SDWA row); " + LLVM_HZ + "sdwa_dst_word1__valu=1 (VOP3 op_sel dst-hi: 0 in LLVM)")
R("HZ-STORE-DATA-VALU", HZ, "error", "VMEM store/atomic with >64-bit data (x3/x4, cmpswap_x2) -> VALU overwrites a data "
  "VGPR: 2 (not for buffer stores with an SGPR soffset)", "ISA §4.5 Table 11; " + LLVM_HZ +
  "store_x4_data__valu_write=2, store_x3=2, store_x2=0, buffer_store_x4 SGPR soffset=0, ds_write_b128=0")
R("HZ-STORE-DATA-WRITE", HZ, "warn", "VMEM store/atomic with >64-bit data -> a non-VALU (load) overwrites a data VGPR: 1",
  "ISA §4.5 Table 11 ('Write VGPRs holding writedata: 1'); LLVM does not model it (store_x4_data__load_write=0)",
  verified=False)
R("HZ-SETREG-GETREG", HZ, "error", "s_setreg -> s_getreg / s_setreg of the same hardware register: 2",
  "ISA §4.5 Table 11; " + LLVM_HZ + "setreg__getreg_same=2, setreg__setreg_same=2")
R("HZ-M0-SALU", HZ, "error", "SALU writes M0 -> s_sendmsg / GDS / LDS-DMA (buffer ... lds) / ds add-tid / s_movrel: 1",
  "ISA §4.5 Table 11; " + LLVM_HZ + "salu_m0__sendmsg=1, salu_m0__movrels=1, salu_m0__buffer_lds=1, "
  "salu_m0__ds_addtid=1 (ds_read: 0)")
R("HZ-VALU-VGPR-MFMA", HZ, "error", "VALU writes VGPR (incl. v_accvgpr_write) -> MFMA reads it (SrcA/B/C): 2",
  "ISA §7.5 Table 37 ('Non-DLops VALU Write VGPR -> V_MFMA* read VGPR: 2'); " + LLVM_HZ +
  "valu_vgpr__mfma_srcA=2, valu_vgpr__mfma_srcC_vgpr=2, accvgpr_write__mfma_srcC=2")
R("HZ-MFMA-RAW", HZ, "error", "MFMA writes VGPR/AGPR -> VALU (incl. v_accvgpr_read/write) / VMEM / DS / lane op "
  "reads it, or a VALU / load overwrites it (RAW+WAW): passes+3 (XDL) / passes+2 (fp32 SGEMM) / DGEMM table",
  "ISA §7.5 Table 37; LLVM per-opcode table data/mfma_wait_states.json (61 MFMA opcodes x 8 consumer classes) + probes "
  "mfma_agpr_dst__accvgpr_read=7, mfma_vgpr_dst__load_waw=7, mfma_vgpr_dst__ds_read_waw=7",
  "GPU E5 mfma_read (16x16x16 bf16 -> v_accvgpr_read): 0-4 wait states wrong, 5-6 clean (LLVM keeps 7)")
R("HZ-MFMA-SRCC", HZ, "error", "MFMA writes dst -> next MFMA reads it as SrcC: same dst exactly (back-to-back "
  "accumulate): 0 (2 for 2-pass XDL); overlapped: passes+1 (XDL) / passes (SGEMM)",
  "ISA §7.5 Table 37; LLVM data/mfma_wait_states.json (srcC_exact, srcC_overlap)")
R("HZ-MFMA-SRCAB", HZ, "error", "MFMA writes dst -> next MFMA reads it as SrcA/SrcB: passes+3 (XDL)",
  "ISA §7.5 Table 37 ('No internal forwarding path'); LLVM data/mfma_wait_states.json (srcAB)")
R("HZ-MFMA-SRCC-WAR", HZ, "error", "MFMA reads SrcC -> VALU overwrites that register (WAR): passes-1 (XDL only)",
  "ISA §7.5 Table 37 (last row); LLVM data/mfma_wait_states.json (srcC_war_valu_write: 1/3/7/15; SGEMM/DGEMM 0)")
R("HZ-DOT-RAW", HZ, "error", "DOT (v_dot*, DL ops) writes VGPR -> a different opcode (or the same opcode as SrcA/B) "
  "reads/writes it: 3; same-opcode SrcC accumulate: 1 in LLVM, 0 in the ISA (warn)",
  "ISA §7.5 Table 37 (DL ops rows); " + LLVM_HZ + "dot2_f32_f16__valu=3, dot2_f32_f16__same_srcA=3, dot2c__valu=3, "
  "dot2_f32_f16__same_srcC=1")

# ------------------------------------------------------------------------------------------------ constraints
CS = "constraints"
R("CS-ASM", CS, "error", "llvm-mc (the same assembler hiprtc uses) rejects the instruction",
  "LLVM llvm-mc -mcpu=gfx942 (assembler diagnostics, e.g. 'literal operands are not supported', 'violates constant "
  "bus restrictions', 'invalid register alignment')", "73 llvm-mc operand-legality probes", (12,))
R("CS-VOP3-LITERAL", CS, "error", "VOP3/VOP3P (incl. MFMA) operand is a literal (gfx942 VOP3 has no literal slot; "
  "inline constants -16..64, +-0.5/1/2/4, 1/(2pi) only)",
  "ISA §5.x (VOP3 encoding: no literal on CDNA3); LLVM llvm-mc 'literal operands are not supported' (probe "
  "vop3_literal)", "", (12,))
R("CS-CONST-BUS", CS, "error", "VALU reads more than one distinct SGPR/literal/special-SGPR (constant bus limit 1 on "
  "gfx942; the same SGPR twice counts once; v_writelane counts its data + lane select)",
  "ISA §6.x (VALU constant bus); LLVM llvm-mc 'violates constant bus restrictions' (probes const_bus_*)")
R("CS-REG-ALIGN", CS, "error", "64-bit-or-wider VGPR/AGPR operand not even-aligned (gfx90a+), SGPR pair not even, "
  "SGPR quad not 4-aligned", "LLVM llvm-mc 'invalid register alignment' (probes align_*)", "", (14,))
R("CS-REG-WIDTH", CS, "warn", "register operand width differs from the ISA operand size",
  "SuperAssembler isa/cdna3/*.md operand sizes", verified=False)
R("CS-VGPR-BUDGET", CS, "error", "a VGPR beyond .amdhsa_next_free_vgpr / accum_offset is used (silently clobbers "
  "AGPRs or other waves)", "LLVM AMDGPUUsage (unified VGPR file on gfx90a+: ArchVGPRs [0, accum_offset), AGPRs after); "
  "hardware allocates next_free_vgpr rounded to 8")
R("CS-AGPR-BUDGET", CS, "error", "an AGPR index + accum_offset exceeds the allocated VGPR budget",
  "LLVM AMDGPUUsage (.amdhsa_accum_offset, .amdhsa_next_free_vgpr)")
R("CS-SGPR-BUDGET", CS, "error", "an SGPR beyond .amdhsa_next_free_sgpr is used", "LLVM AMDGPUUsage (.amdhsa_next_free_sgpr)")
R("CS-ACCUM-OFFSET", CS, "error", ".amdhsa_accum_offset not a multiple of 4 in [4, 256] or > next_free_vgpr",
  "LLVM AMDGPUUsage (accum_offset constraints; the assembler also checks)")
R("CS-USER-SGPR", CS, "error", "an SGPR that the descriptor does not initialise (user SGPRs / workgroup ids) is read "
  "before it is written", "LLVM AMDGPUUsage 'Initial Kernel Execution State' (SGPR order: user SGPRs, then "
  "workgroup id x/y/z enabled by .amdhsa_system_sgpr_workgroup_id_*)",
  "agent run (A1 top-k port): s4/s8 never written -> 'illegal memory access' on the GPU; corpus (98 files) 0 hits -> error")
R("CS-UNINIT-READ", CS, "error", "register read before any write on EVERY path (error; self-cancelling x^x / x-x "
  "idioms exempt); written on some paths only: info (correlated branches)",
  "dataflow (must-define + may-define) analysis on the CFG; initial state per LLVM AMDGPUUsage",
  "agent run (A1 top-k port): never-written v/s registers after a refactor -> 'illegal memory access' on the GPU; corpus "
  "(98 files incl. aiter asm) 0 never-written hits, 83 some-path infos -> never-written = error")
R("CS-LDS-BOUND", CS, "error", "DS access provably beyond .amdhsa_group_segment_fixed_size (value-range analysis of "
  "the address: workitem id, constants)", "ISA §11 (LDS: out-of-range accesses are discarded/return 0 - silent); "
  "range analysis in constraints.py", "", (25,))
R("CS-LDS-MAYBE", CS, "warn", "DS access may exceed the LDS size (upper bound of the address range > LDS size)",
  "value-range analysis (sound over-approximation)", "", (25,), verified=False)
R("CS-LDS-UNDECLARED", CS, "error", "DS instructions present but .amdhsa_group_segment_fixed_size == 0",
  "ISA §11 / LLVM AMDGPUUsage (group_segment_fixed_size)", "", (25,))
R("CS-KERNARG-NAME", CS, "error", "kernarg name is a YAML 1.1 boolean/null word (y, n, yes, no, on, off, true, "
  "false, null, ~) -> hiprtc 'invalid HSA metadata'", "YAML 1.1 bool/null spec; observed (pitfall #13)", "", (13,))
R("CS-KERNARG-LAYOUT", CS, "error", "kernarg layout broken: overlapping args, misaligned pointer, or segment size "
  "smaller than the last arg", "LLVM AMDGPUUsage code object V5 metadata (.args offsets/sizes)", "", (4,))
R("CS-KERNARG-LOAD", CS, "error", "s_load from the kernarg pointer outside .kernarg_segment_size",
  "LLVM AMDGPUUsage (kernarg segment); reads past the segment return unrelated memory", "", (4,))
R("CS-FLOAT-MODE", CS, "info", "descriptor float mode (FP32 denormals flushed, the superasm default) - Triton/hipcc "
  "code objects keep FP32 denormals (mode 3)", "LLVM AMDGPUUsage .amdhsa_float_denorm_mode_32", "", (15, 33))
R("CS-SETREG-MODE", CS, "info", "s_setreg writes MODE (round/denorm) at run time", "ISA §3.x HW_REG_MODE")
R("CS-DPP-SRC", CS, "warn", "DPP/SDWA with an SGPR/literal source (DPP takes VGPRs only)", "ISA §6.x DPP/SDWA; LLVM llvm-mc")

# ------------------------------------------------------------------------------------------------ waitcnt
WC = "waitcnt"
R("WC-RAW", WC, "error", "a register written by an outstanding memory op (load / DS read / SMEM / atomic-return) is "
  "read before an s_waitcnt guarantees completion", "ISA §4.4 (VM_CNT/LGKM_CNT ordering: VMEM in order incl. "
  "loads+stores, LDS in order, SMEM out of order -> only lgkmcnt(0); FLAT counts both)", "GPU E7 (verification.md)", (8, 16, 26))
R("WC-WAW", WC, "error", "a register with an outstanding load result is overwritten before the load is guaranteed "
  "complete (the late load result can clobber the new value)", "ISA §4.4", "", (8,))
R("WC-SKIPPED-WAIT", WC, "warn", "a result is safe only because a conditionally skipped s_waitcnt (software "
  "wait-skip idiom: s_cbranch over a lone s_waitcnt) was unnecessary on the skip path - an invariant the analysis "
  "cannot prove", "same model as WC-RAW; the race disappears when the skipped wait is assumed executed", "", (8,))
R("WC-EXEC0-COUNT", WC, "info", "the wait relies on counting loads issued after the producer; some of them may run "
  "with EXEC=0 (they still count on gfx942)", "ISA §4.3 ('no optimization when EXEC=0; every instruction executes'); "
  "GPU E7b (verification.md)", "", (16,))
R("WC-LOOSE", WC, "warn", "s_waitcnt waits for more than any subsequent use needs (redundant serialization)",
  "same model as WC-RAW (the wait is tightened to the loosest value that still covers every use)", "", (8, 26))
R("WC-REDUNDANT", WC, "info", "s_waitcnt is a no-op (no outstanding operation of that counter on any path)",
  "same model as WC-RAW")
R("WC-END-OUTSTANDING", WC, "info", "s_endpgm with outstanding stores (fine: hardware drains them)", "ISA §4.4")
R("WC-SMEM-PARTIAL", WC, "warn", "lgkmcnt(N>0) used while an SMEM load is outstanding: SMEM returns out of order, "
  "so the SMEM result is not guaranteed", "ISA §4.4 ('scalar-memory reads can return out of order: only "
  "S_WAITCNT 0 is legitimate')")
R("WC-BARRIER-LDS", WC, "warn", "s_barrier with an outstanding LDS write and no lgkmcnt(0) before it (other waves "
  "may read stale LDS)", "LLVM SIInsertWaitcnts (waits lgkmcnt(0) before s_barrier when LDS ops are pending; "
  "gfx942 has no implicit barrier wait for LDS)")

# ------------------------------------------------------------------------------------------------ resources
RS = "resources"
R("RS-OCCUPANCY", RS, "info", "occupancy (waves/SIMD) from VGPR+AGPR, SGPR, LDS and workgroup size",
  "LLVM AMDGPUUsage / CDNA3 ISA §2: 512 unified VGPRs per lane per SIMD, granule 8, max 8 waves/SIMD; 64 KiB LDS "
  "per CU; 800 SGPRs/SIMD, granule 16")
R("RS-WG-FIT", RS, "error", "the workgroup cannot be resident on one CU (waves per WG x VGPR budget > SIMD "
  "capacity, or LDS > 64 KiB) -> launch fails", "same as RS-OCCUPANCY")
R("RS-OVERALLOC", RS, "warn", "allocated VGPRs/AGPRs/SGPRs well above the highest register used (lost occupancy)",
  "same as RS-OCCUPANCY", "", (7,))
R("RS-PRESSURE", RS, "info", "register pressure (max live VGPRs) per loop / region", "liveness analysis")
R("RS-SCRATCH", RS, "warn", "private (scratch) segment in use", "LLVM AMDGPUUsage")


@dataclass
class Finding:
    rule: str
    severity: str
    kernel: str
    line: int | None
    inst: str
    message: str
    hint: str = ""
    src_loc: str | None = None
    data: dict = field(default_factory=dict)

    def as_dict(self):
        r = RULES.get(self.rule)
        d = {"rule": self.rule, "severity": self.severity, "kernel": self.kernel, "line": self.line, "inst": self.inst,
             "message": self.message, "hint": self.hint, "src_loc": self.src_loc,
             "category": r.category if r else "", "source": r.source if r else ""}
        if self.data:
            d["data"] = self.data
        return d


def mk(rule: str, kernel, inst=None, message: str = "", hint: str = "", severity: str | None = None, **data) -> Finding:
    r = RULES[rule]
    return Finding(rule, severity or r.severity, kernel.name if hasattr(kernel, "name") else str(kernel),
                   getattr(inst, "line", None), getattr(inst, "text", "") if inst is not None else "",
                   message, hint, getattr(inst, "src_loc", None) if inst is not None else None, data)
