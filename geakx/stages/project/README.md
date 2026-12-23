# Project

Estimate how much a measured kernel candidate would move the serving workload, before
spending a serving comparison on it, under the
[invocation contract](../CONTRACT.md#direct-module-calls).
The projection orders candidates and chooses which to bundle into one serving
comparison; it never admits a candidate. [Evaluate](../evaluate/README.md) owns the gain.

**Input**
- the reference deployment's measured serving receipt and its client export (the
  workload ledger), plus its server configuration;
- the profile's `kernels.json` for a deployment the reference descends from: served
  device time per kernel, phase and sampling point;
- per candidate, the performance-mode UT receipts (`run/ut_result.json` with
  `gates.timing.aggregate.per_case`) of every task the candidate changes;
- an op map written for this campaign: which profile kernels and which UT task phases
  correspond to which simulator operations, and which parts of a candidate lie outside
  the simulator.

**Output** `$OUT/projection.json` and `REPORT.md`:
- the calibration: simulated vs measured reference on the campaign metric;
- per candidate: the effective ratio applied to each simulator operation, with the UT
  coverage of that operation's served time per phase; the escalated parts; the projected
  change of the campaign metric and of per-request interactivity, or `null` with a reason.

**Acceptance** ([finalize.py](finalize.py)): the reference calibration is within
`params.calibration_tolerance`; every candidate states its coverage per phase and its
escalated parts; a projection whose coverage is unknown is `null`, never assumed complete.

## Rules

1. **A UT ratio applies only to the served time its cases represent.** Restrict it to the
   phase it timed (a decode-only UT does not touch prefill), to the rows and shapes its
   guard engages, and to the share of the operation's served time the cases cover.
   Applying a ratio to every call of an operation is the largest projection error seen
   so far: it over-credited mid-size candidates by 2–3×.
2. **Escalate what the simulator cannot price.** Host and launch work, scheduling, cache
   transfer and communication placement are measured individually in a serving
   comparison. A projection that covers only the in-model part says so.
3. **Bundles are sub-additive.** The simulator adds per-kernel savings; measured
   combinations have come in below the sum. Treat a bundle's projection as optimistic and
   compare the measured bundle with it before bisecting.
4. **Projections run high.** Use them to order and to bundle. Measured gains of +1–3 %
   sat inside the projection error; do not reject on a projection near the noise band.
5. **Recalibrate on every serving measurement.** The admitted arm becomes the next
   reference; its measured value anchors the next projection.

Implementation: [inferasim](inferasim/SKILL.md).
