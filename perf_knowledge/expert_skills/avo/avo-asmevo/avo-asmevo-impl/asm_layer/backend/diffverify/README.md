# `diffverify` — the agent's G3 differential-equivalence gate

The asm-optimization agent has **no source and no reference**: the original `.co`
*is* the oracle (docs/09_co_input_workflow/04). `diffverify` decides whether a
candidate `.co` (patched/rebuilt) is numerically equivalent to the original by
running both on identical seeded inputs under an inferred launch spec and
comparing every output buffer by **cosine similarity** (asm_opt_agent.md §6, G3).

This is the implementation of the §8 "differential verification harness" item, built on the
sibling `co2s` package for ELF + metadata decoding.

## Why it's harder than the asm_bench harness

`asm_bench` builds benchmark cases *from source*, so shapes/dtypes are known.
The agent has only the `.co`, so the launch spec is **inferred from metadata
alone** (`launchspec.py`, docs/09.04 §3-§4):

- `global_buffer` → buffer (default `float`, length `N`); `by_value` → scalar
  (the trailing 4-byte one is taken as the length `N`).
- `block` = `.reqd_workgroup_size` if present, else a default capped by
  `.max_flat_workgroup_size`; `grid = ceil(N/block)`.
- Buffers are over-allocated with a trailing **canary guard**; an out-of-bounds
  write trips the guard and the result is rejected (`guard=BAD`) instead of
  silently corrupting the harness.

These are defaults — override any field via `--spec spec.json`.

## Usage (needs ROCm + a gfx942 GPU; run inside the container)

```bash
cd design/src

# inspect the inferred launch spec (no GPU needed)
python3 -m diffverify spec original.co --kernel vecadd

# G3: is candidate.co equivalent to original.co?
python3 -m diffverify check candidate.co --oracle original.co --kernel vecadd \
    --shapes 1024,100000 --seeds 1,2,3 --manifest g3.json

# G3 + G4: also time both .co and report speedup (oracle_ms / cand_ms)
python3 -m diffverify check candidate.co --oracle original.co --kernel vecadd \
    --shapes 1000003 --seeds 1,2,3 --iters 300
```

`--iters` adds **G4 timing**: warmup + `hipEvent` over N launches for each `.co`,
`speedup = oracle_ms/cand_ms`, plus a **per-shape CoV** jitter indicator. On a
shared GPU clocks are **not** locked (that would disturb other tenants); use a
large, representative shape (small shapes are dominated by launch/event noise and
show a high CoV) and rely on the median across seeds.

Verdict per run: `cos`, `maxdiff`, `guard`, `intbad`. Overall **G3 PASS** iff all
runs pass (cos ≥ threshold, guard intact, integer buffers exact). Validated on
gfx942: an equivalent candidate passes (`cos=1.0`), a wrong candidate (`a-b`)
fails (`cos≈0.50`).

## Modules

| Module | Responsibility |
| --- | --- |
| `launchspec.py` | Infer/serialize a runnable launch spec from `.co` metadata |
| `harness.py` | Render a candidate-vs-oracle HIP verifier (cos_sim + guard canary) |
| `runner.py` | `hipcc` compile once, run the shape×seed grid, aggregate the verdict |
| `cli.py` | `spec` / `check` |

## Limitations / next

- Inference covers 1-D elementwise + `float` buffers; multi-dim grids, non-float
  dtypes, and `by_value`-dimension back-solving are future work.
- No clock-locking yet (that's gate G4, separate).
- On a guard violation the spec should auto-shrink/retry; currently it just
  reports and fails.
