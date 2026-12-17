// mx_quant_row.h -- one bf16 token row -> fp8 e4m3fn (OCP) with 1x32 E8M0 scales, done by one wave while the row is
// copied to its destination (the MoE dispatch quantizes in flight; no separate quant launch).
// What: lane l of iteration j owns fp8 bytes [16 l + 1024 j, +16) (16 bf16 values, two 16-byte loads); lanes 2g and
//   2g+1 share 32-value group g of the iteration. Per group: amax (floor 1e-10) * (1/448) -> its exponent, rounded up
//   when the mantissa is non-zero -> e8m0 (clamped to 255); quant scale 2^(127 - e8m0); values * scale ->
//   v_cvt_pk_fp8_f32 (4 per 32-bit word). Lane l (l % 8 == 0) packs the e8m0 bytes of groups l/2 .. l/2+3 into one
//   32-bit word (sub-dword remote stores over xGMI were slow), so scales go out as 32-bit stores too.
//   Bit-exact with aiter's per_1x32_mx_quant (fp8) in the source.
// Outputs: dst[16 l + 1024 j .. +16) fp8 bytes; scales (byte g of row = e8m0 of group g, 4 groups per 32-bit word,
//   word w at sc_words[w]) with buffer store cache policy CM (19 = sc0 | nt | sc1 in the source: write-through to the
//   peer, not kept in this XCD's L2).
// Preconditions: HID % 1024 == 0 (7168 in the source); one full wave calls it; src 16-byte aligned; dst / sc_words
//   may be peer (xGMI) memory, uncached.
// Source: moe_ep4_1L (MegaMoE EP4 one-launch kernel, AITER FlyDSL, kernels/mega_moe/dispatch.py
//   _quant_copy_token_row, lines 318-367; _FP8_E4M3_INV_MAX_POS_BITS line 266), re-expressed in HIP: same lane
//   mapping, math and packing. The FlyDSL kernel, not this header, ran on card.
// Verified in: that kernel, MegaMoE EP4 (256 experts, top-6, hidden 7168, a8w4), 1 launch, 1.35x at 64 tokens/rank
//   (re-measured 1.358x; 8192 tokens 1.238x), MI355X 12-10. This header: test_mx_quant_row.hip.
#pragma once
#include "../common/sync.h"

template <int HID, int CM = 19>
__device__ __forceinline__ void mx_quant_copy_row(const __bf16* src, uint8_t* dst, uint32_t* sc_words) {
  static_assert(HID % 1024 == 0, "hidden dim must be a multiple of 1024");
  constexpr int IT = HID / 1024;
  const int lane = threadIdx.x & 63;
  const __amdgpu_buffer_rsrc_t rd = mkr(dst), rsc = mkr(sc_words);
  u32x4 raw[IT][2];
#pragma unroll
  for (int it = 0; it < IT; ++it) {   // all loads of the row first: one memory latency per row
    raw[it][0] = *(const u32x4*)(src + (size_t)lane * 16 + it * 1024);
    raw[it][1] = *(const u32x4*)(src + (size_t)lane * 16 + it * 1024 + 8);
  }
#pragma unroll
  for (int it = 0; it < IT; ++it) {
    float v[16];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        v[h * 8 + 2 * k] = __builtin_bit_cast(float, raw[it][h][k] << 16);
        v[h * 8 + 2 * k + 1] = __builtin_bit_cast(float, raw[it][h][k] & 0xffff0000u);
      }
    float lm = 1e-10f;
#pragma unroll
    for (int i = 0; i < 16; ++i) lm = fmaxf(lm, fabsf(v[i]));
    const float gm = fmaxf(lm, __shfl_xor(lm, 1));
    const uint32_t wk = __builtin_bit_cast(uint32_t, gm * __builtin_bit_cast(float, 0x3B124925u));
    int e8 = (int)((wk >> 23) & 0xffu) + ((wk & 0x7fffffu) != 0u ? 1 : 0);
    e8 = e8 > 255 ? 255 : e8;
    const float qs = __builtin_bit_cast(float, (uint32_t)(254 - e8) << 23);
    u32x4 words;
#pragma unroll
    for (int wd = 0; wd < 4; ++wd) {
      int p = __builtin_amdgcn_cvt_pk_fp8_f32(v[4 * wd] * qs, v[4 * wd + 1] * qs, 0, false);
      p = __builtin_amdgcn_cvt_pk_fp8_f32(v[4 * wd + 2] * qs, v[4 * wd + 3] * qs, p, true);
      words[wd] = (uint32_t)p;
    }
    __builtin_amdgcn_raw_buffer_store_b128(words, rd, lane * 16 + it * 1024, 0, CM);
    const uint32_t b1 = (uint32_t)__shfl(e8, (lane + 2) & 63), b2 = (uint32_t)__shfl(e8, (lane + 4) & 63),
                   b3 = (uint32_t)__shfl(e8, (lane + 6) & 63);
    if ((lane & 7) == 0)
      __builtin_amdgcn_raw_buffer_store_b32((uint32_t)e8 | (b1 << 8) | (b2 << 16) | (b3 << 24), rsc,
                                            ((lane >> 3) + it * 8) * 4, 0, CM);
  }
}
