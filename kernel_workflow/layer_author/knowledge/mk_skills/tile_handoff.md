# Skill: per-tile hand-offs instead of stage-wide barriers

## When
The timeline shows gaps between consecutive stages, or most of the waiting is inside `grid_barrier`.
A grid barrier makes every workgroup wait for the slowest one of the previous stage; with ~300
workgroups and global atomics at ~116–202 ns core-to-core (`perf_knowledge/hardware/cdna3_mi300/xcd_chiplet.md`),
each barrier costs several µs of pure latency plus the skew.

## Recipe
1. Split the producer's output into tiles (e.g. row blocks of the GEMV output, heads of attention).
   After writing a tile, its producer workgroup does `mailbox_put(region, tile_idx, seq, payload)`: one
   64-bit release store of tag and payload, so the data is visible once the tag is.
2. A consumer polls only the tiles it needs: `mailbox_get(region, tile_idx, seq, deadline=...)`. A GEMV
   consumer that needs the whole input vector waits on all input tiles, but it can start loading its own
   weights before the wait (weights do not depend on the producer).
3. Keep `grid_barrier` only where every workgroup truly needs everything (before an all-reduce that reads
   the whole partial, or where the epoch must be closed), and number those with `phase`.
4. Size: `n_mailboxes` in `PeerGroup` is fixed at creation; reserve contiguous index ranges per hand-off
   in one table, with the same layout for every width.

## Pitfalls
- Tags come from `seq` only (never a host step counter), so replays get fresh tags.
- Every `mailbox_get` has a deadline and a unique `site`, and `report_unless` on failure.
- Do not poll in a bare loop around a plain load: it hangs forever when a peer dies, and Harden's fault
  injection rejects it. Use `mailbox_get` / `wait_until`.
- A consumer reading a tile through the L2 of another XCD sees it only after the release; keep the
  producer's store a release (`mailbox_put` does it) and do not cache the data in LDS before the tag.

## Check
Unittest (graph replay across widths and the sequence check exercise the tags), then the quick gate.
Harden's fault injection (a stalled rank) must end in the deadline error, not a hang.

## Cost model
Measure one device-wide grid barrier on your device with a microbench (expect a few µs on MI300X) and
multiply by the barriers per layer: with ~10 of them they can take a large share of a layer whose
weights stream in tens of µs. The limit of this skill is no grid barrier inside the layer at all, with
every wait on the tiles it consumes (`tagged_pair_sync.md`).
