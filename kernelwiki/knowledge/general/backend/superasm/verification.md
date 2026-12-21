---
title: superasm (ROCm Super Assembler) — verification, static checks, hazards and debugging
kind: language
gens: [gfx942, gfx950]
regimes: [both]
status: emerging
updated: 2026-12-21
sources:
  - https://github.com/ROCm/superassembler (tag rel-v0.0.5; README, AGENTS.md, CHANGELOG.md, tests/test_hazards.py, samples/cdna4/hazard.py)
  - AMD CDNA3 ISA manual §4.4 (counters), §4.5 Tables 11-12 (software wait states), §7.5 Table 37 (MFMA dependencies)
  - GEAK checker design and evidence PyISA_kernel_workflow/docs/pyisa_tools.md (LLVM probes, GPU experiments E1-E8, 2026-11)
  - GEAK agent-flow validation PyISA_kernel_workflow/docs/new_features_validation_report.md (2026-11-25)
---

# superasm — verification and debugging

Authoring: [authoring.md](authoring.md). Pitfalls with evidence: [pitfalls.md](pitfalls.md). "PyISA" is the former
name of superasm (ROCm Super Assembler); the source paths above keep it.

## Correctness contract
- The **task's oracle** decides, comparing outputs with the frozen source kernel on its cases. Never judge by
  `.s`/`.co` equality. Tolerances come from the task (fp32 often `allclose`, integer/index exact, some tasks bit-exact).
- Poison output buffers before each correctness run (NaN or a pattern) on both sides. Repeat calls with mutated
  inputs must rewrite the outputs; graph replays must keep writing. No caching between calls, nothing that relies on
  regularities of the test data.
- Order: tiny shape with a known answer (e.g. `arange` input) → all oracle cases → random seeds → only then timing.
- Bit-exactness needs the source's recipe: same descriptor float mode (`amdhsa_float_denorm_mode_32`, round mode),
  same FMA contraction, same IEEE division/sqrt sequence, same hardware transcendental (`v_exp_f32`, `v_rcp_f32`),
  same tie rule in selections (`v_cmp_gt` keeps the earlier element, `v_cmp_ge` the later) and the same scan order.
- See also [correctness gates](../../expert_recipes/tuning/tuning-core/correctness_gates.md) and
  [engagement verification](../../profile_bottleneck/engagement_verification.md).

## Static checks without a GPU
1. **Build without `python -O`.** superasm validates operand types, register ownership, tuple alignment and LDS use
   with assertions; `-O` removes them. Switches (default `__debug__` unless noted):
   `SUPERASM_ENFORCE_GPR_TUPLE_ALIGNMENT` (default true), `SUPERASM_VALIDATE_KERNEL_ARGUMENTS` (launch arguments vs
   metadata), `SUPERASM_VALIDATE_LDS_ALLOCATED` (any `ds_*` or LDS buffer load with no LDS declared),
   `SUPERASM_ALLOCATION_TRACKER_VALIDATE_ACCESS` (`KernelTracker`).
2. **Run `superasm_check` on the `.s` (and/or the `.co`) of every build** (gfx942 only;
   [skill](../../expert_recipes/skills/superasm_authoring/SKILL.md)). It reports what superasm does not check:
   missing wait states (`HZ-*`, with `--fix`), `s_waitcnt` races and over-waits (`WC-*`), encoding and descriptor
   constraints (`CS-*`: VOP3 literal, constant bus, alignment, budgets, uninitialised reads, LDS bounds, kernarg
   layout and names) and resources (`RS-*`: occupancy, workgroup fit). `error` must be fixed; read every `warn`.
3. **Assemble for the target arch.** `superasm.rtc.build_utils.compile(kf, name, arch="gfx942"|"gfx950")` runs hiprtc
   and raises `RuntimeError` with the assembler log (literal in a gfx942 VOP3, two constant-bus reads, YAML-boolean
   kernarg names). On gfx942 the checker explains these messages with the Python line.
4. **Read what was built.** `llvm-objdump -d --mcpu=<arch>` on the `.co`, `llvm-readelf --notes` for kernarg
   offsets/sizes, `.vgpr_count`, `.sgpr_count`, LDS size. Compare the kernarg layout with what the launcher packs.

## Hazards: verified gfx942 wait states
superasm inserts no `s_nop`; `s_nop N` gives N + 1 wait states. Each row: the wait states LLVM's
`GCNHazardRecognizer` inserts (`llc -mcpu=gfx942` on 2-instruction MIR probes; the checker demands exactly these on
495/495 probe sequences), and what MI300X did with fewer (50 launches × 262 k lanes per setting, normal and
1-wave/SIMD occupancy). These facts hold for any hand-written gfx942 ISA, not only superasm.

| First instruction → second | LLVM | MI300X with fewer wait states | Rule (severity) |
|---|---|---|---|
| VALU writes VGPR → `v_readlane`/`v_readfirstlane` reads it | 1 | 0: 100 % wrong lanes; 1 clean | `HZ-VALU-VGPR-LANEREAD` (error) |
| VALU writes VGPR → DPP reads it as src0 | 2 | 0: 100 % wrong; 1 clean | `HZ-VALU-VGPR-DPP` (error) |
| VALU writes VGPR → DPP reads it as src1 (not permuted) | 2 | 0: no wrong lane (reduction chain, 4×50 launches) | `HZ-DPP-SRC1` (info) |
| VALU writes EXEC (`v_cmpx`) → DPP | 5 | 0–3: 100 % wrong; 4 clean | `HZ-VALU-EXEC-DPP` (error) |
| VALU writes EXEC → lane op / MFMA / VALU reading EXEC | 4 / 4 / 2 | — | `HZ-VALU-EXEC-*` (error) |
| Trans op (`v_rcp/v_exp/v_log/v_rsq/v_sqrt/v_sin/v_cos`) → VALU reads result | 1 | 0: 100 % wrong | `HZ-TRANS-VALU` (error) |
| VALU writes SGPR (`v_readfirstlane`) → VMEM uses it as base/offset | 5 | 0–3: wrong buffer on ~30 % of lanes, or illegal address; 4 clean | `HZ-VALU-SGPR-VMEM` (error) |
| VALU writes SGPR → `v_readlane`/`v_writelane` lane select | 4 | — | `HZ-VALU-SGPR-LANESEL` (error) |
| VALU writes SGPR → VALU reads it as a constant | 2 | 0: no wrong lane in 400 launches (spec says 2) | `HZ-VALU-SGPR-VALU` (warn) |
| VALU writes SGPR/VCC → `v_cndmask` mask, `v_addc` carry-in | 2 | 0: no wrong lane (ISA: carry-in needs 0) | `HZ-VALU-SGPR-MASK` (info) |
| VALU writes VCC → `v_div_fmas` | 4 | — | `HZ-VALU-VCC-DIVFMAS` (error) |
| VALU writes VGPR (incl. `v_accvgpr_write`) → MFMA reads it | 2 | — | `HZ-VALU-VGPR-MFMA` (error) |
| MFMA result → VALU / `v_accvgpr_read` / VMEM / DS reads it, or overwrites it | passes + 3 (XDL), passes + 2 (SGEMM); 16x16x16 bf16: 7 | 16x16x16 bf16 → `v_accvgpr_read`: 0–4 wrong (13–77 % lanes), 5 clean | `HZ-MFMA-RAW` (error) |
| MFMA → same MFMA with SrcC == dst exactly | 0 (2 for 2-pass XDL) | 4x4x4 bf16 chain: 0–1 → 100 % lanes wrong; 2 exact | `HZ-MFMA-SRCC` (error) |
| MFMA → MFMA SrcC overlapping / SrcA-B | passes + 1 / passes + 3 (XDL) | — | `HZ-MFMA-SRCC`, `HZ-MFMA-SRCAB` (error) |
| MFMA reads SrcC → VALU overwrites it (WAR) | passes − 1 (XDL) | — | `HZ-MFMA-SRCC-WAR` (error) |
| `v_dot*` → other opcode reads/writes its result | 3 | — | `HZ-DOT-RAW` (error) |
| SDWA sub-dword `dst_sel` → VALU consumes it | 1 | — | `HZ-DSTSEL-VALU` (error) |
| `buffer/global_store_dwordx3/x4` → VALU overwrites the store data | 2 (x2: 0; buffer with SGPR soffset: 0) | — | `HZ-STORE-DATA-VALU` (error) |
| `s_setreg` → `s_getreg`/`s_setreg` same register; SALU M0 → `s_sendmsg`/LDS-DMA/`s_movrel` | 2; 1 | — | `HZ-SETREG-GETREG`, `HZ-M0-SALU` (error) |

SALU writers and SMEM/DS readers need 0 (hardware interlocked). The `--fix` output was checked on the GPU: 22/22
hazardous configurations (11 patterns × 2 occupancies) wrong before, bit-identical to the safe build after.

**gfx950 differs** (upstream `tests/test_hazards.py`, `samples/cdna4/hazard.py`): trans → VALU needs 3, a 4-pass
XDL result → VALU/`v_accvgpr_read`/VMEM needs 8. The checker does not model gfx950 and refuses it.

## `s_waitcnt`: verified gfx942 counter facts
- `vmcnt` counts VMEM loads **and stores** in issue order; VMEM loads with EXEC=0 still count (GPU E7, 49.8 M
  gathered reads per mode: load → store `vmcnt(1)` and load → EXEC=0-load `vmcnt(1)` never returned early; the
  store → load control was stale in 81.8 %, a single load under `vmcnt(1)` in 100 %).
- LDS (`ds_*`) returns in order through `lgkmcnt`; **SMEM returns out of order**: only `lgkmcnt(0)` makes an
  `s_load` result safe (`WC-SMEM-PARTIAL`). FLAT counts both counters.
- A register with an outstanding load may not be overwritten before the wait (`WC-WAW`): the late result clobbers it.
- LDS written by one wave and read by another needs `s_waitcnt lgkmcnt(0)` then `s_barrier` (`WC-BARRIER-LDS`).
- A branch that skips issuing later loads changes the count; re-derive N on every path or drain with `vmcnt(0)`
  (`WC-SKIPPED-WAIT` flags a skip that is safe only by an invariant the analysis cannot prove).
- `lgkmcnt(15)` / `vmcnt(63)` mean "no wait" on gfx9.

## Launch-side checks
With `SUPERASM_VALIDATE_KERNEL_ARGUMENTS` on, `superasm.rtc.program.Function.call` checks argument count, pointer vs
by-value kind, per-argument size, 8-byte pointer offsets and total kernarg size. Pass scalars as ctypes values
(`ctypes.c_uint32`, `ctypes.c_float`), descriptors from `mubuf_host(...)`, and `global_buffer` pointers as
`hip.hipDeviceptr_t(ptr)` (from `superasm.rtc.hip_utils`); a bare `int` or `ctypes.c_void_p` fails the pointer-kind
check. A wrong order or padding in a hand-written ctypes launcher (mode b) is invisible to this check: generate the
packing from the build's metadata.

## Symptom → first suspect
| Symptom | Check |
|---|---|
| Build fails in hiprtc | Assembler log: VOP3 literal, constant bus, arch mismatch, YAML kernarg name; `superasm_check` names the Python line |
| `AssertionError` while building | Operand kind/alignment, freed register reused, `ds_*` with no LDS size |
| Stale or random values in some lanes | Missing wait states (table above) or a too-small `s_waitcnt` |
| Illegal memory access | VALU-written SGPR used as a base too early; a register no path writes (dropped in a refactor); an SGPR the descriptor does not initialise; raw `global_load` past a tail |
| Output untouched | Poisoned output still present: EXEC empty, grid/offset wrong, kernarg order |
| Last wave or epilogue corrupt | LDS size smaller than the epilogue staging area |
| One of several chained MFMA sums lost | 2-pass MFMA accumulate without 2 wait states |
| Off by one ulp | Float mode, contraction, IEEE division/sqrt sequence, bf16 rounding |
| Hang | Missing `s_endpgm`, a barrier not reached by every wave, a wait that never completes |
| fp8 values wrong | FNUZ (gfx942) vs OCP (gfx950) formats; [dtype numerics](../../hardware/shared/dtype_numerics.md) |
| Translation differs at group edges | `__shfl_down(v, off, width)` keeps a lane's own value outside its group; DPP with `bound_ctrl` writes 0 and `row_shr` never crosses a 16-lane row |
| Sub-dword results clobbered | `v_cvt_pk_fp8_f32 ... op_sel`, `_d16` loads and similar write part of a register and keep the rest: both halves belong in one register |

## Debugging tools
- **Debug stores:** copy the builder to scratch, store intermediates to a debug buffer indexed by global thread id.
- **DWARF + ROCgdb:** `@kernel(dbg_options=DbgOptions.EmitDwarfDebugLineInfo)` maps each instruction to its Python
  line; upstream `debug.py` attaches debugpy and ROCgdb to the same process.
- **No hardware:** the upstream README runs launch scripts on ROCm's `mirage` emulator (`--profile mi300x` / `mi350x`,
  `--gdb`); launch only a few workgroups.
- **Ablation for bit-exactness:** change one recipe element at a time and confirm the oracle notices before trusting a
  pass.
- Cross-language ISA pitfalls: [asm_mfma pitfalls](../asm_mfma/pitfalls.md), [HIP pitfalls](../hip_cpp/pitfalls.md).
