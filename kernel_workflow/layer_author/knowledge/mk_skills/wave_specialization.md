# Skill: two kinds of waves in every CTA, each owning a chain of stages

The lever of the `wave_split` skeleton template. Draft: measure against `staged_all_ctas` on the same layer.

## When
Each stage runs on all CTAs one after another, so memory-bound stages (norm, small GEMVs, all-reduce polling)
and the latency-bound attention never overlap; CUs idle at every hand-off.

## Recipe
- 512 threads per CTA = side A (4 waves) + side B (4 waves). A takes the long streaming stages (e.g. QKV,
  attention, gate/up); B the short dependent ones (input norm, o_proj, router, down, all-reduce reduction).
- While B does the input norm, A issues its QKV weight rows and the first K tile; while A is in attention, B
  loads the o_proj weights; down weights go out together with gate/up.
- For widths > 1, both sides can share the shared-weight GEMVs (QKV, o_proj) so neither side idles.

## Alternative
256 threads, every CTA runs every stage in order, and the overlap comes from issuing the next stage's loads early
(`early_issue_prefetch.md`) and waiting only on consumed shards (`tagged_pair_sync.md`). It has twice the
registers per lane and no cross-side coordination, so the split is a lever, not a requirement: pick by measuring
the stage timeline.

## Pitfalls
- The register budget is per side (256 VGPRs per lane with two waves per SIMD); moving more work to a side
  spills. Check spills on every variant.
- Side A and side B communicate only through tagged hand-offs; a CTA-wide barrier stalls both sides.

## Check
Stage timeline per side (`stage_timeline.md`): the B-side chain should finish inside A's attention span.
