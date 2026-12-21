---
title: superasm (ROCm Super Assembler) — pitfalls with evidence
kind: language
gens: [gfx942]
regimes: [both]
status: emerging
updated: 2026-12-21
sources:
  - GEAK knowledge card PyISA_kernel_workflow/kb/languages/pyisa/pitfalls.md (2026-11-24; numbering kept)
  - GEAK checker design and evidence PyISA_kernel_workflow/docs/pyisa_tools.md (LLVM probes, GPU experiments E1-E8)
  - GEAK agent-flow validation PyISA_kernel_workflow/docs/new_features_validation_report.md (2026-11-25)
---

# superasm — pitfalls

superasm (ROCm Super Assembler) pitfalls from GEAK's MI300X (gfx942) runs. "PyISA" is the former name of superasm;
the source paths above keep it. The numbers are the original card's, so the checker's hints ("pitfall #11") point
here. **Checker** names the `superasm_check` rule that catches the pitfall statically
([skill](../../expert_recipes/skills/superasm_authoring/SKILL.md)); "—" means only a process rule helps.
GPU experiments E1–E8 are summarised in [verification.md](verification.md).

| # | Pitfall | Checker | Evidence |
|---|---|---|---|
| 8 | **`s_waitcnt` too tight or too loose.** Too loose races, too tight serializes the memory pipeline. Derive every `vmcnt`/`lgkmcnt` from the issue order on every path | `WC-RAW`, `WC-WAW` (error), `WC-LOOSE` (warn in loops), `WC-SKIPPED-WAIT` (warn) | GPU E7: a load read under a wait that does not cover it was stale in 100 % of 49.8 M reads (store→load control: 81.8 %). Regression cases `w8_no_wait`, `w8_too_loose`, `w8_too_tight`. Corpus of 95 workflow kernels: 0 races, 10 loose waits inside loops |
| 9 | **Assuming FlyDSL / gfx950 async defaults on gfx942.** LDS size, async copy and wait rules differ between CDNA3 and CDNA4; pin them from the frozen source and the target arch | — (the checker refuses non-gfx942 input) | Knowledge card only; no GEAK measurement |
| 10 | **Editing the `.co` or `.s` by hand.** Optimize the Python builder and rebuild; a hand-patched binary drifts from its source and from the checker's line mapping | — | Process rule from the GEAK runs |
| 11 | **superasm inserts no hazard NOPs.** `v_readfirstlane`/`v_readlane` of a VGPR written by the previous VALU returned garbage. Also: DPP after a VALU write of its source (2), DPP after a VALU EXEC write (5), trans (`v_rcp`/`v_exp`) → VALU (1), VALU-written VCC → `v_div_fmas` (4; SALU writes are fine) | `HZ-*` (error); `check --fix` inserts the minimum `s_nop` | GPU E1–E4 at 0 wait states: lane read, DPP src0, trans → 100 % wrong lanes; EXEC → DPP wrong at 0–3, clean at 4 (LLVM keeps 5). Historical top-k builds carried this bug: the stale code objects were wrong in 20/20 runs, and the checker finds it on the `.s` and on the `.co`. In an agent run the checker stopped the same pattern at build time (minute 2.7, fixed by minute 5) |
| 12 | **gfx942 VOP3 has no literal operands.** `v_med3_f32 x, x, -224.0, 224.0` must take the constants from an SGPR (≤ 1 scalar per instruction) or a VGPR; a VOP2 (e32) may take one literal in src0 | `CS-VOP3-LITERAL`, `CS-ASM` (error; also explains the hiprtc message) | llvm-mc: "literal operands are not supported"; reproduced with superasm 0.0.5 on CPU. Case `c12_vop3_literal` + fixed twin |
| 13 | **Kernarg named `y` (or `n`, `yes`, `on`, ...)** → hiprtc "invalid HSA metadata" (YAML 1.1 boolean). Use `y_ptr` | `CS-KERNARG-NAME` (error) | Reproduced with a kernarg named `n` on superasm 0.0.5. Case `c13_kernarg_y` + fixed twin |
| 14 | **A Python slice of a register tuple is exclusive** (`v[a:b]` on the generated file is inclusive, `regs[0:1]` on an allocated array is one register). 64-bit-and-wider operands need even-aligned tuples; SGPR quads 4-aligned | `CS-REG-ALIGN`, `CS-ASM` (error) | llvm-mc "invalid register alignment" (73 operand probes); superasm asserts misaligned `dwordx2` store data |
| 15 | **`.amdhsa_float_denorm_mode_32` defaults to 0 (flush).** Triton and hipcc code objects use 3; set `func.codeobject["amdhsa_kernel"]["amdhsa_float_denorm_mode_32"] = 3` when bit-exactness matters | `CS-FLOAT-MODE` (info) | Multi-language ports: matching the source's float mode was part of every bit-exact recipe |
| 16 | **`vmcnt` with EXEC=0 loads (corrected).** On gfx942 VMEM loads issued with EXEC=0 still count and retire through `vmcnt`, and loads and stores retire in order through one counter. A `vmcnt(0)` drain on tail trips is not needed; a branch that *skips* issuing the later loads still needs one | `WC-EXEC0-COUNT` (info), `WC-RAW` | GPU E7: load→store `vmcnt(1)` and load→EXEC=0-load `vmcnt(1)` never returned early in 49.8 M reads each, while the store→load control raced 81.8 % |
| 17 | **Zero-initialised outputs hide "kernel wrote nothing".** Poison outputs (both sides) before correctness runs | — | GEAK oracle design: poisoned outputs, mutated repeat inputs, graph replays |
| 18 | **Multiply-by-reciprocal is not a drop-in for `/`.** A cheaper division is acceptable only with an exhaustive proof over the real input domain (e.g. every bf16 value against every possible group absmax, compared byte for byte) plus a guarded exact fallback | — | fp8 quant kernel: 1/12 of fp8 codes flipped on the c2/c64 cases |
| 19 | **Benchmark cache residency.** Graph-replaying the same ≤ 256 MB input lets MI300X's Infinity Cache serve it. Tune bandwidth kernels on the largest case | — | Non-temporal stores made c32 look 20 % faster than c64 per byte |
| 20 | **A task-local `unittest.py` shadows the stdlib** for any script run from (or with `sys.path[0]` =) the task dir: `import torch` then fails on `unittest.mock`. Import torch before inserting the task dir into `sys.path` | — | Observed in the GEAK task harness |
| 21 | **Running an AKA `harness_run.py` writes into the read-only AKA tree** (`__pycache__/`, `build/`). Use `PYTHONDONTWRITEBYTECODE=1` and clean any `build/`, or run the frozen copy in the task's `baseline_src/` through the task's own harness | — | Observed in the GEAK task harness |
| 22 | **Power-capped benchmarking (MI300X, 750 W).** Compare kernels within one process: ABAB, short bursts, cool-downs. Under the cap, fewer cycles ≠ less time | — | A GEMM ran at ~1200 MHz under load, hit a 100 °C hotspot after ~7 s and throttled; a kernel timed right after a hot one ran at 750–900 MHz for seconds |
| 23 | **`buffer_wbl2 sc1` / `buffer_inv sc1` act on the whole XCD L2** (4 MB). As a per-tile release/acquire they serialize the GPU; use `sc1` (device-scope) stores/loads on the shared data | — | Split-K GEMM run |
| 24 | **Timing probes with 2 waves/SIMD and no barriers** undercount: wave 0 can finish long before its SIMD partner. Keep a barrier per iteration in "MFMA-only" probes, or run 1 wave/SIMD | — | GEMM probe run |
| 25 | **LDS size must cover every use, not just the main loop.** An epilogue staging area larger than the main-loop buffers silently corrupted the last wave's results | `CS-LDS-BOUND`, `CS-LDS-UNDECLARED` (error), `CS-LDS-MAYBE` (warn) | Smaller-BM GEMM build; cases `c25_lds_too_small`, `c25_lds_offset_epilogue` (+ fixed twin). superasm itself asserts `ds_*` with no LDS declared |

## Also cited by the checker
| # | Pitfall | Checker | Evidence |
|---|---|---|---|
| 4 | **Silent ABI drift.** The wrapper's kernarg order, padding and sizes must match the metadata | `CS-KERNARG-LAYOUT`, `CS-KERNARG-LOAD` (error) | Case `c_kernarg_load_oob` |
| 7 | **Ignoring occupancy.** A schedule that inflates the highest VGPR index looks clever and runs slower | `RS-OVERALLOC` (warn), `RS-OCCUPANCY` (info) | One kernel: 3 → 8 waves/SIMD after packing registers in the source |
| 26 | **`vmcnt` with stores in flight.** A wait for loads also waits for every older outstanding store; a big tile-end store burst stalls the next tile's first load wait | `WC-LOOSE` | GPU E7 (in-order counter) |
| 33 | **Descriptor float mode of a hand-written `.co`** (denorm / round / IEEE / DX10 clamp) is part of its numeric recipe; read it with `llvm-readelf --notes` / the descriptor and copy it | `CS-FLOAT-MODE` (info) | AITER `.co` ports |
| 51 | **A back-to-back MFMA accumulate (SrcC == dst exactly) still needs 2 wait states for 2-pass XDL ops** (`v_mfma_f32_4x4x4_16b_*`) | `HZ-MFMA-SRCC` (error) | Caught at build time in an agent's skinny-GEMM kernel. GPU E8: three chained 4x4x4 bf16 MFMAs with 0 or 1 wait states were wrong in 50/50 launches and 100 % of lanes (one MFMA of three lost); 2 or 3 were exact |
| 52 | **A refactor that drops the instruction setting a register leaves a read of garbage** | `CS-UNINIT-READ`, `CS-USER-SGPR` (error) | An agent run's address SGPRs were never written after a refactor: "illegal memory access" on the GPU. The checker had reported it (as a warning then, ignored); both rules are errors now. Corpus: 0 such reads in 98 shipped kernels |
