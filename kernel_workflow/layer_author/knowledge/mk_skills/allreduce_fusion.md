# Skill: fuse the TP all-reduce into its neighbours

## When
The timeline shows the all-reduce (after o_proj, after the MLP down projection) as a serial block: the
GEMM finishes, then a grid barrier, a cross-rank barrier, then the sum, then the next stage.

## Recipe
1. **Write partials from the GEMM epilogue.** Each GEMV workgroup writes its output rows straight into
   this rank's `partial_slot(partials[rank], seq, slot_elems, dtype)` (the double-buffered half chosen by
   `seq & 1`) instead of a separate output tensor.
2. **One cross-rank synchronization per reduction.** `allreduce_sum` does one grid barrier
   (`scope=SYSTEM`) plus one `xrank_barrier`. If two reductions are back to back with nothing in between
   that needs the first result on every rank, they cannot share it (the MLP needs the attention result);
   but the `grid_barrier` before the cross-rank one can often be replaced by per-tile mailboxes into
   workgroup 0 of the reduce (`tile_handoff.md`).
3. **Reduce in the consumer's layout.** Each workgroup sums only the slice of the hidden vector it will
   consume next (reduce-scatter style), reading that slice from every rank's partial in rank order.
4. **Residual add + next RMSNorm in the reduce epilogue.** RMSNorm needs the sum of squares of the full
   hidden row: each workgroup computes it for its slice, publishes it through a mailbox, and every
   workgroup combines the slices in a fixed order. Then the normed slice feeds the next GEMV without a
   round trip through HBM.

## Pitfalls
- **Bit-identical ranks.** The sum over ranks is fp32 in rank order; every rank must add in the same order
  and the same slices, or the ranks drift apart and the sequence check fails later.
- The fixed-order rule holds for the sum of squares too: combine slice sums in slice order, not in arrival
  order.
- Two reductions use separate partial buffers and `xrank_index`es; `slot_elems` is the capacity of one
  half (max width × hidden) and identical for every width sharing the buffer.
- Partials are read by peers over IPC: their writes must be released (the barrier or mailbox does it)
  before the peer reads.

## Check
Unittest (random parity on every rank catches order drift as a mismatch between ranks), then the quick
gate.

## Variants to measure
- Barrier-free form: each workgroup stores its output channels as (value, tag) pairs straight into
  every rank's uncached peer buffer at system scope; the owner of a slice polls the tags and sums in rank
  order (`tagged_pair_sync.md`). No grid barrier, no separate cross-rank barrier.
- Poll the pairs of a wave with several lanes in parallel rather than lane 0 alone.
