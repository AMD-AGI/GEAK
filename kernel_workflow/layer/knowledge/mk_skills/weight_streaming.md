# Skill: stream the weights at HBM speed

## When
A GEMV stage (QKV, o_proj, gate_up, down, expert GEMMs) is well above its floor in the timeline. At decode
width 1–8 every weight byte is read once per step and used for a handful of FLOPs: the layer is
HBM-bound (5.325 TB/s peak on MI300X, `perf_knowledge/hardware/cdna3_mi300/arch.md`). The floor of the
layer's GEMVs is the sum of this rank's weight bytes (shapes and dtypes from `stages.json`, scales
included) ÷ ~4.5 TB/s; compute it before deciding a GEMV stage is slow.

## Recipe
1. **Wide, coalesced loads.** 16 B per lane (`buffer_load_dwordx4`), consecutive lanes on consecutive
   addresses along K; a workgroup streams contiguous rows. Read fp8 weights as fp8, never upcast in
   memory.
2. **Dequant in registers.** Block-scaled fp8 (`weight_scale_inv`, 128×128 blocks): load one scale per
   block per row-tile, multiply after the fp32 accumulation of the block, not per element.
3. **Enough bytes in flight.** One workgroup per CU means latency must be hidden inside the workgroup:
   several outstanding loads per lane (unroll K), or double buffering through LDS. Too few rows per
   workgroup → split K across workgroups and reduce (in the same fixed order on every rank).
4. **Activation reuse.** The input vector (width × hidden) is small: keep it in LDS or registers for the
   whole stage instead of re-reading it per row.
5. **Prefetch.** Weights do not depend on the step's data. Workgroups idle during attention or a wait can
   touch the next stage's first tiles so they land in L2 (per-XCD, 4 MiB) just before use; only worth it
   when the timeline shows idle CUs.
6. Generic FlyDSL levers: `perf_knowledge/languages/flydsl/authoring_gemm_levers.md` (tiling, prefetch,
   epilogue), `patterns.md` §4–6 (split-K for skinny shapes, small-M family, fp8 preshuffle). The expert
   skill `perf_knowledge/expert_skills/skills/flydsl_fp8_blockscale_gemm/skill.md` documents the fp8
   blockscale parity fix and per-shape tiling (validated on gfx950; re-measure on gfx942).

## Pitfalls
- A one-time weight repack (preshuffle) is allowed only keyed by `data_ptr`, with its bytes reported
  (memory gate); never per call.
- MFMA is not the bottleneck at width 1; do not trade load width for MFMA-friendly layouts unless the
  timeline says compute.
- Changing K-split changes the summation order (still within tol; never the all-reduce order).

## Check
Timeline span vs floor, unittest per width, quick gate.

## Related
- Block scales are small but can cost more requests than the weights when the framework's layout
  scatters a wave's lanes over many cache lines: check the addresses one wave touches; a copy of the
  scales in the kernel's read order (made once, keyed by `data_ptr`, bytes reported) or issuing the
  scales before the weights are the options.
- When to start each stream: `early_issue_prefetch.md`; MoE specifics: `moe_mxfp4_decode.md`.
