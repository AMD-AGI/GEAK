# Mega skill link (placeholder)

Where KernelFusion points a lane writing an **L3 MegaKernel** (one persistent kernel absorbing a heavy
expert/GEMM or attention stage with its dispatch, combine or communication, e.g. MegaMoE) for the skill
on how to write one. **Not here yet: the user will supply its address or file.** Then replace the link
below, or pass it as `kf_mega_skill` (handoff `kernel_fusion.mega_skill`, env `GEAK_KF_MEGA_SKILL`),
which overrides this file.

- Mega skill: `<to be supplied: address or file path>`

Until then follow the Mega chapter of `../fusion-kernel/SKILL.md` and this skill's `[multi-rank]` items
(`references/02_in_fusion_levers.md` B10, B14, C10–C11; `references/04_rejected_and_pitfalls.md` trap 13;
`references/08_shipping_a_fused_kernel.md`).
