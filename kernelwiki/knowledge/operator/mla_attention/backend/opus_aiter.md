---
title: "Multi-head latent attention: AITER opus"
kind: implementation_knowledge
operator: mla_attention
backend: opus
provider: aiter
source_commit: 3d4c106a1424d50104477415def6f7f6feaea4c3
updated: 2026-12-16
evidence: source_reference
---

# Multi-head latent attention — AITER opus

MLA combines latent KV storage with non-positional and positional query/key components. Cache representation and projection placement can move substantial work between GEMM and attention.

OPUS implementations combine architecture-aware policies and native kernel instances. Follow policy and dispatch code to the launched entry and verify that the intended instance engages.

Pinned to AITER [`3d4c106a1`](https://github.com/ROCm/aiter/tree/3d4c106a1424d50104477415def6f7f6feaea4c3/) (2026-12-16). Entry points and summaries are extracted from that source; they say what exists, not what dispatch picks on your GPU or what is fastest. Open the file for parameters and the launch path.

## Upstream changes since `e9995854a` (2026-10-21)

Most relevant commits touching these files:

- 2026-12-02 — [HIP] [OPUS] [JIT] [MLA] gfx950 fp8 flat-row MTP decode: host planner, stage 1 and bf16 merge ([#7415](https://github.com/ROCm/aiter/pull/7415))
- 2026-11-13 — [ASM] [HIP] Walk prefix and extend as one tile stream in gfx950 MLA sparse prefill ([#7897](https://github.com/ROCm/aiter/pull/7897))
- 2026-11-12 — Replace gfx950 MLA v4 prefill 16mx8 kernels with 32mx4 kernels ([#7784](https://github.com/ROCm/aiter/pull/7784))
- 2026-11-05 — Optimize gfx950 unsplit CSR sparse MLA prefill ([#6831](https://github.com/ROCm/aiter/pull/6831))
- 2026-11-04 — [ASM] [HIP] [JIT] Clamp bf16 MLA decode kv_indices and move gfx950 kernels to opus/gfx950/ ([#7395](https://github.com/ROCm/aiter/pull/7395))
- 2026-11-04 — [ASM] [HIP] [JIT] Fold gfx1250 MLA v4.1 sparse prefill split-K in-kernel with workgroup clusters ([#7390](https://github.com/ROCm/aiter/pull/7390))
- 2026-11-03 — [ASM] [HIP] [OPUS] Add gfx1250 MLA v4.1 a8w8 sparse prefill kernels ([#7314](https://github.com/ROCm/aiter/pull/7314))
- 2026-11-02 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 a8w4 prefill kernels for an NVFP4 prefix KV ([#7124](https://github.com/ROCm/aiter/pull/7124))
- 2026-10-26 — [ASM] [HIP] [OPUS] Add gfx950 MLA v4.1 and split-K for the opus MLA sparse prefill and move it to ctypes ([#6675](https://github.com/ROCm/aiter/pull/6675))

Moved: `csrc/kernels/mla/opus/mla_decode_a16w16_16mx4_64nx1.cu` → `csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_16mx4_64nx1.cu`; `csrc/kernels/mla/opus/mla_decode_a16w16_16mx4_64nx1.hpp` → `csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_16mx4_64nx1.hpp`; `csrc/kernels/mla/opus/mla_decode_a16w16_32mx1_16nx4.cu` → `csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mx1_16nx4.cu`; `csrc/kernels/mla/opus/mla_decode_a16w16_32mx1_16nx4.hpp` → `csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mx1_16nx4.hpp`; `csrc/kernels/mla/opus/mla_decode_a16w16_32mxt_32nx1.cu` → `csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mxt_32nx1.cu`; `csrc/kernels/mla/opus/mla_decode_a16w16_32mxt_32nx1.hpp` → `csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mxt_32nx1.hpp`; `csrc/kernels/mla/opus/mla_decode_a8w8_16mx1_16nx8.hpp` → `csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_16mx1_16nx8.hpp`; `csrc/kernels/mla/opus/mla_decode_a8w8_16mx1_32nx4.hpp` → `csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_16mx1_32nx4.hpp`; `csrc/kernels/mla/opus/mla_decode_a8w8_16mx8_32nx1.hpp` → `csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_16mx8_32nx1.hpp`; `csrc/kernels/mla/opus/mla_decode_a8w8_32mx2_32nx2.cu` → `csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx2_32nx2.cu`; `csrc/kernels/mla/opus/mla_decode_a8w8_32mx2_32nx2.hpp` → `csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx2_32nx2.hpp`; `csrc/kernels/mla/opus/mla_decode_a8w8_32mx4_64nx1.cu` → `csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx4_64nx1.cu`; `csrc/kernels/mla/opus/mla_decode_a8w8_32mx4_64nx1.hpp` → `csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx4_64nx1.hpp`; `csrc/kernels/mla/opus/mla_decode_mxfp8_16mx8_32nx1.hpp` → `csrc/kernels/mla/opus/gfx950/mla_decode_mxfp8_16mx8_32nx1.hpp`; `csrc/kernels/mla/opus/mla_decode_traits.h` → `csrc/kernels/mla/opus/gfx950/mla_decode_traits.h`; `csrc/kernels/mla/opus/mla_global_load.hpp` → `csrc/kernels/mla/opus/gfx950/mla_global_load.hpp`

## Files and entry points

- [`csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_16mx4_64nx1.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_16mx4_64nx1.cu) · *changed*
  `opus_mla_decode_a16w16_16mx4_64nx1_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_16mx4_64nx1.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_16mx4_64nx1.hpp) · *changed*
  `pin_vgpr`, `pin_agpr`, `make_layout_gq`, `make_layout_rq`, `make_layout_kv_indices`, `make_layout_gkv`, `make_layout_skv`, `make_layout_rk` +28
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mx1_16nx4.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mx1_16nx4.cu) · *changed*
  `opus_mla_decode_a16w16_32mx1_16nx4_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mx1_16nx4.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mx1_16nx4.hpp) · *changed*
  `pin_vgpr`, `pin_agpr`, `make_layout_gq`, `make_layout_rq`, `make_layout_kv_indices`, `make_layout_gkv`, `make_layout_skv`, `make_layout_rk` +28
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mxt_32nx1.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mxt_32nx1.cu) · *changed*
  `opus_mla_decode_a16w16_32mx4_32nx1_kernel`, `opus_mla_decode_a16w16_32mx3_32nx1_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mxt_32nx1.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a16w16_32mxt_32nx1.hpp) · *changed*
  `pin_vgpr`, `pin_agpr`, `update_o_agpr`, `read_o_agpr`, `read_o_agpr_all`, `clear_o_agpr`, `make_layout_gq`, `make_layout_rq` +36
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_16mx1_16nx8.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_16mx1_16nx8.hpp) · *changed*
  `opus_mla_decode_a8w8_16mx1_16nx8_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_16mx1_32nx4.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_16mx1_32nx4.hpp) · *changed*
  `opus_mla_decode_a8w8_16mx1_32nx4_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_16mx8_32nx1.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_16mx8_32nx1.hpp) · *changed*
  `opus_mla_decode_a8w8_16mx8_32nx1_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx2_32nx2.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx2_32nx2.cu) · *changed*
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx2_32nx2.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx2_32nx2.hpp) · *changed*
  `opus_mla_decode_a8w8_32mx2_32nx2_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx4_64nx1.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx4_64nx1.cu) · *changed*
- [`csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx4_64nx1.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx4_64nx1.hpp) · *changed*
  `opus_mla_decode_a8w8_32mx4_64nx1_kernel`
- [`csrc/kernels/mla/opus/mla_decode_kargs.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/mla_decode_kargs.h)
- [`csrc/kernels/mla/opus/gfx950/mla_decode_mxfp8_16mx8_32nx1.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_mxfp8_16mx8_32nx1.hpp) · *changed*
  `opus_mla_decode_mxfp8_16mx8_32nx1_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_decode_traits.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_decode_traits.h) · *changed*
  `cp_local_bound`
- [`csrc/kernels/mla/opus/gfx950/mla_global_load.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_global_load.hpp) · *changed*
  `global_load`, `llvm_amdgcn_global_load_lds`, `global_load_lds`
- [`csrc/kernels/mla/opus_mla_decode_fwd.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus_mla_decode_fwd.cu) · *changed*
  `opus_mla_flat_reduce_kernel`, `opus_mla_flat_reduce_deep_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w4_16mx1_16nx4.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w4_16mx1_16nx4.hpp) · **new**
  `opus_mla_v41_prefill_a8w4_16mx1_16nx4_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w4_16mx4_64nx1.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w4_16mx4_64nx1.cu) · **new**
  `opus_mla_v41_prefill_a8w4_16mx4_64nx1_kernel`, `opus_mla_v41_prefill_a8w4_16mx4_64nx1_split_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w4_16mx4_64nx1.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w4_16mx4_64nx1.hpp) · **new**
  `pin_vgpr`, `pin_agpr`, `make_layout_gq`, `make_layout_kv_indices`, `make_layout_gkv`, `make_layout_skv`, `make_layout_gk_scale`, `make_layout_sk_scale` +50
- [`csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w8_16mx1_16nx4.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w8_16mx1_16nx4.hpp) · **new**
  `opus_mla_v41_prefill_a8w8_16mx1_16nx4_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w8_16mx4_64nx1.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w8_16mx4_64nx1.cu) · **new**
  `opus_mla_v41_prefill_a8w8_16mx4_64nx1_kernel`, `opus_mla_v41_prefill_a8w8_16mx4_64nx1_split_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w8_16mx4_64nx1.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v41_prefill_a8w8_16mx4_64nx1.hpp) · **new**
  `pin_vgpr`, `pin_agpr`, `make_layout_gq`, `make_layout_kv_indices`, `make_layout_gkv`, `make_layout_skv`, `make_layout_gk_scale`, `make_layout_sk_scale` +43
- [`csrc/kernels/mla/opus/gfx950/mla_v41_prefill_traits.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v41_prefill_traits.h) · **new**
- [`csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a16w16_16mx1_16nx4.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a16w16_16mx1_16nx4.hpp) · **new**
  `opus_mla_v4_prefill_a16w16_16mx1_16nx4_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a16w16_32mx4_32nx1.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a16w16_32mx4_32nx1.cu) · **new**
  `opus_mla_v4_prefill_a16w16_32mx4_32nx1_kernel`, `opus_mla_v4_prefill_a16w16_32mx4_32nx1_split_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a16w16_32mx4_32nx1.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a16w16_32mx4_32nx1.hpp) · **new**
  `pin_vgpr`, `pin_agpr`, `pin_o`, `pin_q`, `make_lane_offs`, `dma16`, `lds_load`, `lds_store` +4
- [`csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a8w8_16mx1_16nx4.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a8w8_16mx1_16nx4.hpp) · **new**
  `opus_mla_v4_prefill_a8w8_16mx1_16nx4_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a8w8_32mx4_32nx1.cu`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a8w8_32mx4_32nx1.cu) · **new**
  `opus_mla_v4_prefill_a8w8_32mx4_32nx1_kernel`, `opus_mla_v4_prefill_a8w8_32mx4_32nx1_split_kernel`
- [`csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a8w8_32mx4_32nx1.hpp`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v4_prefill_a8w8_32mx4_32nx1.hpp) · **new**
  `pin_vgpr`, `pin_agpr`, `pin_o`, `make_lane_offs`, `dma16`, `lds_load`, `lds_store`, `tr_load_v` +4
- [`csrc/kernels/mla/opus/gfx950/mla_v4_prefill_traits.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/gfx950/mla_v4_prefill_traits.h) · **new**
- [`csrc/kernels/mla/opus/mla_prefill_kargs.h`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/csrc/kernels/mla/opus/mla_prefill_kargs.h) · **new**
- [`aiter/ops/opus/mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/opus/mla.py) · **new** — Raw ctypes bindings of the opus MLA kernels.
  `opus_mla_decode_mxfp8_fwd`, `opus_mla_decode_fwd`, `opus_mla_decode_supported`, `opus_mla_decode_flat_plan`, `opus_mla_decode_flat_fwd`, `opus_mla_v4_prefill_a16w16_gfx950_fwd`, `opus_mla_v4_prefill_a16w16_gfx1250_fwd`, `opus_mla_v4_prefill_a8w8_gfx950_fwd` +4
- [`aiter/ops/opus/mla_flat.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/aiter/ops/opus/mla_flat.py) · **new** — Opus fp8 MLA decode on flat-row plans (gfx950).
  `OpusMlaFlatDecode`

## Tests and benchmarks

- [`op_tests/test_concat_cache_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_concat_cache_mla.py)
- [`op_tests/test_concat_cache_mla_seg.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_concat_cache_mla_seg.py)
- [`op_tests/test_flydsl_mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_flydsl_mla_reduce.py)
- [`op_tests/test_mla.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla.py)
- [`op_tests/test_mla_decode_gate.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_decode_gate.py)
- [`op_tests/test_mla_decode_pagesize64.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_decode_pagesize64.py)
- [`op_tests/test_mla_flydsl.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_flydsl.py)
- [`op_tests/test_mla_ltx.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_ltx.py)
- [`op_tests/test_mla_persistent.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_persistent.py)
- [`op_tests/test_mla_persistent_round_robin.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_persistent_round_robin.py)
- [`op_tests/test_mla_prefill_ps.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_prefill_ps.py)
- [`op_tests/test_mla_reduce.py`](https://github.com/ROCm/aiter/blob/3d4c106a1424d50104477415def6f7f6feaea4c3/op_tests/test_mla_reduce.py)
