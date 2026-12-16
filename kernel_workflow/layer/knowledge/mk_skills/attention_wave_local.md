# Skill: decode attention with wave-local MFMA, K straight from the KV cache

Builds on `decode_attention_split.md` (how to split KV across workgroups) with what makes each workgroup
fast. Draft: measure every item against the plain version.

## When
`attn` dominates the timeline, or its span grows with context faster than the KV bytes do (barriers / LDS
round trips per key block).

## Recipe
1. **Each wave runs its own online softmax** on its key block: Sᵀ = K·Qᵀ on MFMA (e.g. 16x16x16 BF16), with K
   loaded from the KV cache directly as the MFMA operand — no LDS staging of K, no CTA barrier inside the key
   loop. P stays in registers as the A operand of PV; the waves merge (m, l, acc) once at the end.
2. **V^T through LDS with a swizzle:** a row-dependent XOR per small token unit removes the bank conflicts of
   the transposed write. A wave-private LDS slice for V^T avoids CTA barriers.
3. **q quantized cooperatively:** for FP8 KV the whole CTA writes the FP8 q into LDS once and reads it back in
   MFMA layout, instead of every lane quantizing its own copy.
4. **Long context: split-KV over many CTAs + combine** (`decode_attention_split.md`). Size the key blocks so
   the split covers the free CTAs; spread the combine over (head, dim segment) so it is not a few-CTA tail. If
   the native FP8 decode rounds P against a running max per segment (read its source in `native_sources`),
   keep the same segments, or exchange the in-segment max between the CTAs that share one, so P rounds
   identically.
5. **Long tasks read K once:** when a task's scores exceed the LDS, write them to a per-CTA HBM scratch in a
   pre-scan and let the later passes read the scores back instead of K.
6. **Write KV after the attention loop** (its stores would otherwise turn the K/V waits into `vmcnt(0)`); RoPE
   and the KV write can live in the attention CTAs.
7. **Sliding window:** one CTA per KV head with the sinks in the same softmax; align the window start down to a
   tile and treat the tokens outside the window as 0 without reading them.

## Pitfalls
- Loads shaped to avoid the transpose (narrow V loads) can be slower than the swizzled transpose; measure.
- Every buffer you add (score scratch, double-buffered K/V) costs VGPRs or LDS; check the ISA for scratch.
- The current token's K/V must go through the same FP8 quantize–dequantize as the cache, or the layer drifts.
- Widths > 1: allocate long-context attention CTAs by context length, not per row group (`multi_row_decode.md`).

## Check
Attention span vs its KV byte floor at every context bucket; bit-identical output vs the previous version
when the change is a pure schedule change.
