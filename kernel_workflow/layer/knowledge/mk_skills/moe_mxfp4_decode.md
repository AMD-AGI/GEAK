# Skill: decode MoE (router, top-k, FP4 experts) inside the layer kernel

For MoE layers with block-scaled FP4 experts (e.g. MXFP4 with E8M0 scales). Draft: measure each item. The
native routing rules (scoring function, bias, grouping, renormalization) come from the Contract's reference and
the framework sources in `native_sources`.

## When
Router / top-k / expert stages are several µs each in the timeline; experts stay well above their weight-byte
floor.

## Recipe
1. **Router logits across CTAs, selection in every CTA that needs it.** A few CTAs compute the logits and
   publish them; every consumer CTA reads all logits, applies the native scoring, picks top-k and normalizes,
   so there is no second hand-off. Keep the number of readers small if they all read the same few KB
   (`task_table_placement.md`).
2. **Top-k at wave level:** each lane first sorts its few candidates (score desc, id asc on ties); then k rounds
   compare only the lanes' heads (DPP max + ballot for the lowest lane holding it).
3. **FP4 decode in registers:** `v_perm` can build FP16 (or FP8) bytes directly from E2M1 codes, since every
   E2M1 value is exact in those formats — no LDS lookup table.
4. **Scales in read order.** If the framework's scale layout scatters a wave's lanes over many cache lines, keep
   a copy of the scales permuted to the kernel's read order (made once at bind time, keyed by `data_ptr`, bytes
   reported to the memory gate), or at least issue the scales before the weights.
5. **Several independent accumulators** for the FP4 dot products, so the FMA chain is not latency-bound.
6. **Rounding points as native:** fold the routing weight where the native kernel does, round each expert's
   result where it does (often BF16 before the sum); then the second all-reduce produces the next layer's input.
7. **Cacheable loads** for expert weights when several rows hit the same expert (widths > 1); for one row it
   does not matter.

## Pitfalls
- MFMA accumulation order differs from the native MoE kernel: no bit-identity, only tolerance. Near-tied
  routing scores flip experts; compare with the routes native actually executed, not a recomputed top-k.
- A scale copy costs memory (KV-cache capacity); account for it in the memory budget.
- Multi-row expert paths reuse LDS between rows: a missing barrier at the end is a real race.

## Check
Expert span vs its weight bytes (k experts × gate/up/down at FP4 + scales); unittest with near-tied routing.
