# Skill: keep producers and consumers on one XCD

## When
Stages are balanced and hand-offs are per tile, but each hand-off still costs more than expected, or a
consumer re-reads data its producer just wrote. MI300X is 8 XCDs of 38 CUs, each with its own 4 MiB L2;
the only device-shared cache is the Infinity Cache (`perf_knowledge/hardware/cdna3_mi300/arch.md`,
`xcd_chiplet.md`). Data written on one XCD and read on another goes through the Infinity Fabric.

## Recipe
1. **Find the mapping first.** The hardware scheduler round-robins workgroups across the 8 XCDs
   (`xcd_chiplet.md`), so consecutive block ids usually land on different XCDs. Confirm it on the device:
   in a probe kernel, record each block's XCC id (`s_getreg_b32` of `HW_REG_XCC_ID`) and build the
   block → XCD table; do not rely on `bid % 8` without that check.
2. **Assign blocks to stages by XCD.** When a stage's tile i feeds the next stage's tile i, give both to
   blocks on the same XCD, so the consumer reads from the shared L2. Keep the stage → block table in one
   place (`cu_rebalance.md`).
3. **Spread every stage over all 8 XCDs** (multiples of 8 blocks per stage), so HBM bandwidth and L2
   capacity are used evenly.

## Pitfalls
- The mapping is a property of the dispatcher, not a guarantee; a different ROCm or a partition mode
  (CPX/SPX) can change it. Fall back to the plain plan when the probe disagrees.
- Same-XCD placement does not change visibility rules: hand-offs still need release/acquire through
  `mk_runtime`.

## Check
Timeline (wait times at the hand-offs), unittest, quick gate.

## Variant
When several block groups read the same weights (one group per decode row, `multi_row_decode.md`), put
the same index of every group on the same XCD so the duplicate reads hit that XCD's L2. A pure
placement change keeps the output bit-identical; check that it does.
