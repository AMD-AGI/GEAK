# Skill: issue the next stage's loads before its inputs arrive

Complements `weight_streaming.md` (how to stream a GEMV's weights) with *when* to start the streams. Draft:
measure each item.

## When
A stage's span starts with a load ramp (first bytes arrive several µs after its inputs are ready), or a stage
waits on data whose address was known long before.

## Recipe — candidates, roughly in the order they usually pay
| issue early | when | note |
|---|---|---|
| this block's rows of the first GEMV's weights (e.g. QKV) | at kernel start / during the input norm | weights never depend on the step's data |
| first K tile of the block's attention task | at kernel start | its address follows from the block table and `seq_lens` |
| the next GEMV's weights (e.g. o_proj) | during attention | attention is latency-bound; the memory system has room |
| down / second expert GEMM weights | together with gate/up, once routing is known | may compete with gate/up for bandwidth: measure |
| sliding window: the first V rounds of the window | at kernel start | the window is fixed by the position |
| small inputs before weights; block scales before the weights they scale | per stage | the math waits on the scale, not the bulk |
| next task's weights and inputs | while computing the current task | for stages with several tasks per block |

## Pitfalls
- Each early load holds VGPRs across the wait. A spill turns a win into a loss: check the ISA for scratch after
  every prefetch.
- Stores in flight (e.g. the KV write) delay the waits of later loads under in-order `vmcnt`; move such stores
  after the loop that waits.
- Gains shrink fast and a standalone bench gain may not show at the serving metric. Do the big ones (weights of
  the next GEMV, first K tile) first.

## Check
Per-stage start-to-first-use gap in the timeline; standalone layer time; ISA has no scratch.
