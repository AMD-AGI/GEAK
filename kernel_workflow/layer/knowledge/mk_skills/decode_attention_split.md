# Skill: split-KV decode attention inside the persistent kernel

## When
Attention dominates the timeline at the long context bucket (e.g. 20k tokens), or its span grows with
context while few workgroups work on it. At width 1 there are only `heads_per_rank` query heads (a few
KV heads with GQA), far fewer than the CUs.

## Recipe
1. **Split the KV sequence** of each (KV head, sequence) into chunks, one chunk per workgroup, enough
   chunks to cover the attention partition. Each workgroup computes over its chunk the running max `m`,
   the sum `l` and the unnormalized output `acc` for every query head of the group (flash-decoding).
2. **Combine in the kernel.** Each split writes `(m, l, acc)` to a scratch buffer and posts a mailbox;
   one workgroup per head (or the consumer of the attention output) waits on the head's splits and merges
   them in split order: `m* = max m_i`, `l* = Σ l_i·e^{m_i−m*}`, `out = Σ acc_i·e^{m_i−m*} / l*`.
3. **Read KV in the framework's layout.** Paged cache via the block table; fp8 KV with its k/v scales as
   the native path applies them (the Contract's reference says which). Dequant in registers.
4. **Sliding window / sinks.** For SWA layers only the last `window` tokens count: fewer chunks, and the
   split count can be lower than for full attention. Attention sinks enter the softmax as extra logits in
   the combine (once per head, not per split).
5. Generic levers: `perf_knowledge/languages/flydsl/authoring_attention_levers.md` (fusion boundary, MFMA
   orientation, which axis goes on atomics).

## Pitfalls
- Chunk count depends on the context, which changes every step: derive it on the device from `seq_lens`
  (graph replay keeps the arguments fixed), and size scratch for the largest bucket.
- Merge in a fixed split order; an arrival-order merge is nondeterministic.
- The KV write of the current token must be visible before any split reads the last block (same
  workgroup, or a mailbox between the write and the reads).
- Empty chunks (context shorter than the split count) must still post their mailbox, with `l = 0`.

## Check
Unittest (both context buckets, graph replay, sequences across steps), timeline at the long bucket,
quick gate. Per-workgroup levers: `attention_wave_local.md`; for widths > 1, give workgroups to rows by
context length (`multi_row_decode.md`).
