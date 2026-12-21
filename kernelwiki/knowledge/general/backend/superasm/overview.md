---
title: superasm (ROCm Super Assembler) — overview
kind: language
gens: [gfx942, gfx950]
dtypes: [fp32, fp16, bf16, fp8_e4m3_fnuz, fp8_e4m3, int8]
regimes: [both]
status: emerging
updated: 2026-12-21
sources:
  - https://github.com/ROCm/superassembler (tag rel-v0.0.5; README, AGENTS.md, CHANGELOG.md, samples/, tests/)
  - GEAK superasm translate and optimize validation runs on MI300X (2026-11), see pitfalls.md and verification.md for the cited reports
---

# superasm — overview

## TL;DR
superasm (ROCm Super Assembler; distribution `rocm_superassembler`, import `superasm`, Python >= 3.12) is an AMDGPU
ISA macro assembler embedded in Python. A Python builder emits typed CDNA3 (gfx942) or CDNA4 (gfx950) instructions;
superasm fills in the `.amdhsa_kernel` descriptor and the kernarg metadata, serializes LLVM AMDHSA assembly, and
`superasm.rtc` assembles it with hiprtc into a code object and launches it. You own every instruction: superasm
inserts **no** `s_waitcnt`, `s_barrier` or `s_nop` (CHANGELOG 0.0.5, known issues). Operand types and encodings are
checked when the instruction is emitted, but there is no encoding promotion: a VOPC with an SGPR `vsrc1` is
rejected, use the `_e64` form.

| Page | Read it for |
|---|---|
| [authoring.md](authoring.md) | Kernel skeleton, build and launch, first-build rules, translating from HIP / Triton / Gluon / FlyDSL / `.co`, optimization levers, timing |
| [pitfalls.md](pitfalls.md) | The numbered pitfalls (#8–#25 and the ones the checker cites), each with its evidence |
| [verification.md](verification.md) | Correctness contract, static checks, the verified gfx942 hazard and `s_waitcnt` facts, symptom table, debugging |
| [superasm_authoring skill](../../expert_recipes/skills/superasm_authoring/SKILL.md) | The procedure, and the static checker `superasm_check` (run it before every measurement) |

| Use superasm when | Reach elsewhere when |
|---|---|
| The last 10–50 % over a compiled kernel needs instruction-level control (waits, DPP, MFMA issue, register numbers) | A first correct kernel is enough: [Triton](../triton_amd/overview.md), [FlyDSL](../flydsl/overview.md), [HIP](../hip_cpp/overview.md) |
| Small bandwidth/latency-bound kernels (norms, quant, top-k, GEMV) where launch geometry and memory instructions dominate | Large tiled GEMM/attention with a tuned library path ([CK](../composable_kernel/ck_tile.md), AITER asm) |
| Porting a hand-written `.co` into maintainable, parameterised source | Hand `.s` editing ([raw_asm](../asm_mfma/raw_asm.md)) is shorter for a one-off patch |

## Install and the two runtime modes
Install from the SuperAssembler checkout (pin a release tag; APIs still change): `pip install "<checkout>[rtc]"`.
The `rtc` extra pulls `rocm-bindings-hip`; generating assembly needs no GPU. Never vendor, copy or path-hack it.

- **(a) Task Python >= 3.12.** Install `superasm[rtc]` into the task interpreter, then build and launch in process with
  `superasm.rtc.build_utils.build_kernel_func` (returns `(Module, Function)`) or `launch_func`.
- **(b) Older task Python (torch/triton on 3.10 etc.).** Build the `.co` in a separate 3.12 interpreter named by an
  environment variable (this wiki uses `SUPERASM_PYTHON`; a task's own build script may read another name), write the
  code object plus a JSON kernarg layout, and load it in the task process with `hipModuleLoadData` /
  `hipModuleGetFunction` / `hipModuleLaunchKernel` via ctypes, packing kernargs into one buffer passed with
  `HIP_LAUNCH_PARAM_BUFFER_POINTER` on the framework's current stream (so CUDA-graph capture works). Rebuild when the
  builder source is newer than the `.co`. Forward the variable to GPU workers like any other export.

Either way, **the task's own `scripts/` (build and launch helpers) and its oracle are authoritative**: use them
instead of writing new ones, and use the arch, entry-point signature and stream they expect.

## Coverage of this wiki
- Authoring and runtime notes apply to gfx942 and gfx950; the import line selects the ISA
  (`superasm.gen.cdna3_isa` / `cdna4_isa`).
- The static checker and the verified hazard / wait-count numbers are **gfx942 (CDNA3, MI300X) only**. CDNA4 /
  gfx950 changes hazard rules and wait states (e.g. trans → VALU needs 3, not 1), so the checker refuses gfx950
  inputs instead of guessing; on gfx950 use upstream `tests/test_hazards.py` and the ISA manual.

## Reported outcomes (GEAK, MI300X, n = 1 run each, not reproduced here)
Workflow-authored superasm ports of 10 kernels from Triton, HIP, FlyDSL, Gluon and AITER `.co` all passed their
oracles (6 bit-exact) and were faster in device time than the frozen sources, ×1.17–×5.26. Per kernel: layer norm
(HIP) ×1.63, skinny GEMM wvSplitK (HIP) ×2.07, MXFP4 silu-and-mul (FlyDSL) ×1.17, causal conv1d update (Gluon) ×1.56,
top-k softmax (AITER `.co`) ×1.39, fp8 per-token-group quant (Triton) ×5.26, bf16 GEMM a16w16 (Triton) ×3.11.
The layer-norm port was repeated in GEAK V5's generic optimize loop and cold-verified at ×1.66 (18/18 correct).
Named sources of the gains: DPP reductions, fast division where allowed, split-row decomposition, shape dispatch,
kernarg preload and XCD-aware split-K.

## Related
[asm_mfma overview](../asm_mfma/overview.md) · [MFMA intrinsics](../asm_mfma/mfma_intrinsics.md) ·
[register allocation](../asm_mfma/register_alloc.md) · [CDNA4 ISA notes](../../hardware/cdna4_mi350/isa_notes.md) ·
[wavefront / VGPR / AGPR](../../hardware/shared/wavefront_simd_vgpr_agpr.md)
