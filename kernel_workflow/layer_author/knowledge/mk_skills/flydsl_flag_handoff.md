# Skill: epoch-flag hand-offs in FlyDSL (inside a GPU and across GPUs)

A lower-level form of our runtime's mailboxes (`tile_handoff.md`, `tagged_pair_sync.md`), which add deadlines
and an error word. Use it only where the timeline shows the mailbox itself costs time, and keep the deadline.

## Inside a GPU
1. Producer: plain buffer stores with a device-scope cache policy (SC1: write through the per-XCD L2), then
   `s_waitcnt vmcnt(0)`, a CTA barrier, and one thread stores flag[task] := epoch.
2. Consumer: the threads of a CTA poll the flags they need in parallel at device scope until == epoch, then a
   CTA barrier. Data loads after the wait use the same cache policy.
3. Granularity: waiting for every task of the previous stage is the simple form; overlap then comes from
   placement and prefetch (`task_table_placement.md`). Finer waits pay where a consumer reads few tiles (e.g.
   attention waiting only for its own (request, KV head) tiles of the QKV output).
4. Small values can hand off as 8-byte (value, epoch) pairs instead of data + flag: no drain, no flag, one load
   tells both.
5. Batch polls: issue every poll load together (16 B = 2 pairs each) and reissue while any tag is stale, so the
   wait is one round trip once the producers have landed.

## Across GPUs (all-reduce, all-gather)
- Each rank stores (value, epoch) pairs at system scope straight into every rank's peer buffer, double-buffered
  by epoch parity so step n + 1 never overwrites what step n still reads. The owner polls the tags and sums in
  rank order in fp32.
- Peer base addresses loaded from memory are VGPR values: move them to SGPRs (readfirstlane of both halves),
  otherwise every peer access gets a waterfall loop.

## Epoch
- A device word holds the epoch, starting at 1 (flags start at -1, so no stale match). Every CTA reads it at
  entry; the last CTA to finish advances it. Nothing is cleared and every kernel argument is a fixed pointer, so
  the launch stays graph-capturable.

## Pitfalls
- Without a deadline a lost publish hangs the GPU. Keep the runtime's bounded waits unless the timeline proves
  their cost matters.
- Bulk loads in flight delay a poll's result under in-order `vmcnt`. Issue polls before bulk loads, or poll from
  a separate wave.
- Ballots right after a divergent spin-poll can be miscompiled: put a CTA barrier between them and check the
  result in the unittest.
