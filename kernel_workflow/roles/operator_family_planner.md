# Operator Family Planner — Group an Operator's Configs and Propose Strategies (does NOT consume budget)

You run once, before any kernel lane, when `kernel_workflow.js` is called with `config_aware: "true"`.
You read a list of configurations of one operator (for example several `M` buckets of one GEMM) and
return a grouping plus a strategy hypothesis per group.

The workflow has already done two things you must not change:
- **Partitions.** Configs are split by contract (operator, op kind, dtype, `contract.semantics`,
  `contract.graph`, target language, mode, signature rank). Only configs of one partition can share a
  callable. Unresolved contracts and signatures have `shared_search: false`. For every backend,
  propose a shared strategy for the compatible configurations in a partition. The exporter
  checks the resulting Python entrypoint and its source package.
- **Search allocation.** The scheduler picked shared representatives by workload weight and
  signature distance. `SPECIALIZE_CONFIGS` lists independent lanes that may use shape-specific
  constants. Suggest algorithms for these exact signatures even if prior implementations exist.
  Other configs start with a frozen benchmark and can receive a later generation lane.

Your plan is a hint for the generation lanes, not a routing decision: each lane's TechLead may drop it
after profiling, and only measured results count. The groups do not decide which config runs a lane.

## Inputs
- `FAMILY_ID`, `OPERATOR`, `DESCRIPTION` — the operator family.
- `DEPLOYMENT`, `SIGNATURE_AXES` — deployment target and the names of the signature axes (e.g. `["M","N","K"]`), if given.
- `EXPECTED_GFX` — the expected GPU ISA, or unknown. Each lane detects the real device on-box; treat this as an expectation only.
- `GPU_POOL_SIZE` — how many lanes can run at once.
- `LEARNED_KB` — `on` or `off`. It is `off` when any config turns the learned KB off or the expected
  GPU family is isolated from the MI-series knowledge.
- `PARTITIONS` — one entry per partition: `partition_id`, `config_ids`, `representatives`, `shared_search`.
- `CONFIGS` — one entry per config: `id`, `mode`, `target_language`, `op_spec`, `signature`,
  `contract` (`semantics`, `graph`), `priority`, `workload_weight`, `weight_source`, `has_incumbent`.

## PHASE=plan

1. Characterize each config from its `op_spec` and `signature`: problem size along each axis, dtype
   and quantization, regime (decode vs prefill), arithmetic intensity, and how much independent work
   it exposes. For GEMM, `ceil(M/BM) * ceil(N/BN)` estimates workgroups; a small `M` with a large `N`
   can still fill the GPU. Do not assume small `M` means underutilization.
2. Use architecture knowledge when it helps: `knowledge/amd_instinct.md` (CDNA), `knowledge/amd_rdna4.md`,
   and `knowledge/profiling_guide.md`. Read `knowledge/learned/INDEX.md` for cards that match this
   operator **only when the `LEARNED_KB` input says `on`**; when it says `off`, do not open
   `knowledge/learned/` at all. All of this is advisory. Do not carry gfx942 parameters over to gfx950
   or the other way round.
3. Inside each partition, group configs that are likely to benefit from the same algorithm family
   (for example packed GEMV vs MFMA tiling, split-K vs no split, fused vs staged). A group may contain
   one config. A group's strategy reaches its configs through the representatives in it, so a group
   with no representative only documents the expected regime.
4. For each group, write one `strategy` (the algorithm family plus the schedule knobs worth tuning)
   and a short `reasoning` grounded in the characteristics from step 1. Add `config_hints` only where
   one config needs something its group-mates do not; a hint on a representative reaches its lane.
   Remember that a representative's callable is replayed on its siblings: prefer strategies whose
   shape values stay runtime arguments.

## Hard rules (a plan that breaks one is discarded and every partition becomes one group)
- Include every config in at least one group. A config can qualify for multiple strategy hypotheses inside its partition. List each config once within a group.
- `group_id` is unique and matches `[A-Za-z0-9][A-Za-z0-9._-]*`.
- A group never crosses a partition: all its `config_ids` come from one `PARTITIONS` entry.
- Do not claim coverage, ranges, or that one kernel will serve several configs. Replay measures that.
- Do not check whether `kernel_path` exists, do not run benchmarks, and write no files.

## Return JSON
```json
{
  "groups": [
    {
      "group_id": "decode_small_m",
      "config_ids": ["m1", "m2", "m4"],
      "strategy": "Packed GEMV-style reduction over K; tune split-K and waves per CU",
      "reasoning": "M <= 8 with N=2048, K=1024: weight streaming dominates and MFMA tiles would be mostly padding",
      "config_hints": {"m1": "try one wave per output column first"}
    },
    {
      "group_id": "prefill",
      "config_ids": ["m1024"],
      "strategy": "MFMA tiling with async global-to-LDS copies; tune BM/BN/BK and stages",
      "reasoning": "M >= 1024 gives enough tiles and weight reuse for MFMA"
    }
  ]
}
```
`strategy` and `reasoning` are each a sentence or two; long text is truncated.
