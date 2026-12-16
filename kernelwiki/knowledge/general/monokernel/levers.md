# Levers for a persistent layer kernel — what paid, what did not

Evidence comes from four sets of runs; every figure is a ratio from one of them, not a prediction:

- **MI300X, MiMo-V2.6-Flash, TP4**: two hand-written HIP designs (A: 512 threads, two wave sides; B: 256 threads,
  fixed stage order) and one FlyDSL kernel optimized for four GEAK rounds. Metric: serving P90 ITL at concurrency 1
  (HIP) or a weighted per-case speedup (FlyDSL).
- **GEAK kernel lanes on deployed vLLM mono kernels**: HIP for MiMo-V2.6-Flash (four one-round runs: 1.11×, 1.11×,
  1.15×, 1.19×) and FlyDSL for DeepSeek-V4.1 (1.10×).
- **MI355X, Qwen3.8-Flash-Next verify, TP1**: an expert revision of sgl-amd-mono (`afbb25a`) and a GEAK campaign
  (target 1.19–1.62× per point, +3–9% output throughput vs CI). Neither ablated its changes.

## Inventory before ranking

For each lever note the marker you looked for in the source and what you found; a lever already applied is not a
candidate. A tuned kernel is not "done": one critical-path segment still gave ≥1.1× in one round on two deployed
kernels, by **stacking** 4–5 separately verified steps on that segment. A run that planned "pure schedule,
bit-exact, 1.03–1.07×" ended at 1.05×.

On a deployed kernel without a timeline, check in this order:

1. **Move independent work before the wait.** Not just weight loads: operand conversion (fp8 K → bf16 MFMA
   operands), V-transpose slabs into LDS, cos/sin, sinks, masks, slot/address math; patch only the current token
   after the poll. Wait only for the tiles you consume. Largest single step: +6.4% to +7.0% of the layer (HIP
   MiMo); sliding-window attention −52% of its stage (FlyDSL, with one LDS exchange replacing an 8-round merge).
2. **Shorten the path after the wait.** One softmax pass per wave, back-to-back MFMA chains, a single P·V
   accumulation, branch-free rounding, fewer barriers (4 → 1), KV store deferred until the output is published:
   +2.5% to +3.7%. Fuse the down projection with the final sum and push straight into the all-reduce: −36% of those
   stages.
3. **Separate competing work.** Workgroups that own critical tiles of two stages start the second stage's loads
   last: moving attention units off o_proj's workgroups +2.0% to +3.4%. A small table every workgroup reads becomes
   a hot spot in the shared cache: top-k in every workgroup was **2.2× slower** than 8 readers per token (one per
   XCD); the latter cut the top-k stage 45%.
4. **LDS layout.** Pad rows / skew slabs on hot gathers: +1.1% to +2.0%. A misaligned (non-16-byte) LDS array cost
   about a tenth of a layer.

## Lever table

| Symptom | Lever | Measured effect | Already applied if |
| --- | --- | --- | --- |
| widths > 1 slower per row than width 1 | take every width into the kernel (rows as MFMA columns, or workgroup groups) | largest step in both HIP designs: −59% P90 in one round | stage functions take a row count; width > 1 cases run the kernel |
| one stage sets the critical path while others idle | rebalance CUs by bytes read; fold tiny stages only if they add no reads | folding the input norm into QKV cost +14% (norm was already hidden behind the QKV stream) | one stage → workgroup table, no idle partition |
| a stage starts late on busy workgroups | per-stage task tables with staggered bases; producer and consumer on one XCD | XCD-local tile map alone: noise; bases only inside bundles | `(base + i) mod grid`; XCD-keyed tile map |
| gaps between stages; time in device-wide barriers | per-tile (value, tag) hand-offs; one epoch per step; batched polls | one device-wide barrier ≈ 4–5% of a tuned layer; one epoch per step cut the layer gap ~⅔ but P90 only −0.3% | no grid barrier between stages |
| all-reduce is a serial block after its GEMM | partials from the GEMM epilogue; sum + residual + next norm in the reduce epilogue | down + final sum fused: −36% of those stages | GEMV epilogues store into peer buffers |
| a stage starts with a load ramp | issue its first loads / first K tile at kernel start | ≤ 2–3% each on P90 (first K tile at start −2.3%) | load-first passes |
| GEMV far above its byte floor | 16-byte coalesced loads, dequant in registers after block accumulation, bytes in flight, activation in LDS, scales in read order | gate/up −19% (activation in LDS + next-task prefetch), then −23% (XCD tile map, cached scales, LDS-permute lane redistribution, depth-2 loop, one-wave epilogue) | 16-byte loads before the math |
| expert GEMVs compute-bound (~20 scalar-vector instr per MFMA) | swap MFMA operand roles: activations as A, converted FP4 weights as B, one scale + one FMA per lane per K block | 1.10× of the layer (DeepSeek-V4.1 FlyDSL) | — |
| attention grows with context, few workgroups busy | split-KV with in-kernel combine (merge in split order); long tasks read K once | K read once −15% P90; block table in LDS + K/V one step ahead + combine loads first −16% at longest context | tasks per (request, key chunk) + combine |
| router / top-k / experts visible | wave-level top-k (native tie order), FP4 decoded by byte permute in registers, several accumulators | FP4 permute decode −14% P90 (bundle) | permute decode, no LDS table |

## Cross-stage reorganization (Qwen3.8 verify, MI355X)

Both independent revisions converged on two of these; neither isolated any:

- **Stage placement**: start a stage's tasks at a CTA offset after the CTAs its predecessor keeps busy, so idle CTAs
  issue the next stage's weight loads early.
- **Hoist a short serial chain** (index prep → scores → select) onto contiguous CTAs right after the round-0 tiles it
  depends on — only when that adds no projection rounds; inline its prep into the first consumer at ≤ 8 rows.
- **Nontemporal loads for one-touch weights** (MXFP4 experts, FP8 projections) so they stop evicting mailbox lines
  and reused activations; BF16 mixer/router/PLE/MTP streams stayed cached (nontemporal measured slower there).
- **Move a norm into its consumer's quantization** at few rows: publish un-normalized output plus per-row
  sum-of-squares and max-abs partials; the consumer applies norm and FP8 scale. Neutral at ≥ 16 rows.
- GEAK additionally: one FP8 scale per row shared across waves, quantized activations resident in the CTA, idle CTAs
  computing small side terms, residual kept in LDS across mixer and MLP, MoE route compaction with waves cooperating.

Per-width specialized variants and one generic kernel reached similar throughput; per-width needs its own search
and a dispatch table.

## Dead ends (measured)

| Tried | Result | Mechanism |
| --- | --- | --- |
| deeper prefetch of the same stage's weights | noise (0.996×) | per-task data wait already negligible; stage bound by its in-CU chain |
| prefetch next round's / another stage's weights (down in gate/up's slots; 2nd expert earlier) | 0.97–0.99×; gate/up lost 1.5× what down gained | memory already saturated — average-bandwidth slack is not usable slack |
| exact-fill split-KV (one chunk per CU) | no gain, output drifted ~0.4% | — |
| attention combine split 4× over more workgroups | next stage (o_proj) 2.3× slower | collided with its placement, 4× the flags |
| idle workgroups helping the KV loop | slower | loop already memory-bound |
| register double buffer for K/V | 19–81 spilled registers | VGPR cap |
| touch-ahead with direct global → LDS loads | serialized | compiler put a full memory wait before the next LDS read |
| pipelined polls; epoch-read variants at entry; I-cache warm-up | 0.98–1.00× | — |
| work stealing across XCDs (MegaMoE) | lost every time | re-reads A from HBM |

## What a schedule change may and may not alter

| Change | Effect on output | Rule |
| --- | --- | --- |
| pure placement, schedule, prefetch | none | must stay bit-identical — check it |
| K split / accumulation order in a GEMV or MoE | ~1 ulp now and then | within tolerance; say bit-identity is gone |
| order of the RMSNorm sum of squares | can flip the next FP8 code | keep the baseline's reduction tree |
| rounding points (sum + residual to BF16; FP8 quant from the FP32 normed value; per-expert rounding) | downstream drift | keep the baseline's |
| softmax form (base, sinks, per-segment running max for P) | P rounds differently | keep form and segments |
| all-reduce order | ranks stop being bit-identical | never change (fp32, rank order) |

## Do-no-harm rules

No extra launch and no fallback to the native path for an eligible width to look faster; no host sync or per-step
host work on the decode path; never remove a bound from a wait; no extra weight/scale copy under a stated memory
limit unless it replaces the original. Check the ISA for scratch after every prefetch or double buffer, and after
any change that adds state across a loop (LICM can hoist constant-folded addresses of a peeled tail to function
entry and spill them; an identity inline-asm `v_mov` that takes a per-iteration operand makes them non-hoistable).
