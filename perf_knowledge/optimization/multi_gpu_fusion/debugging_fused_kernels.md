---
title: debugging a fused kernel (truncation ladder, hang watchdog, regalloc-exposed faults)
kind: technique
gens: [gfx942, gfx950]
regimes: [prefill, decode, both]
updated: 2026-12-01
sources:
  - GEAK kernel_workflow mode=mega runs, EP8 MoE on 8x MI355X (gfx950), 2026-09..2026-11
---

# debugging a fused kernel

A fused kernel is one launch: an illegal access or hang has no location. Reading thousands of lines
of index arithmetic does not converge; bisection does, and the unit bisected is **how far the
kernel may run**.

## Instrument first
Before the first on-card run of a waiting kernel, build:
- a host-readable dump of `{observed, target}` for every counter;
- a bounded spin that sets a failure flag and exits instead of hanging;
- the smallest reproduction (one small case, capture plus a few replays).

`observed == 0` everywhere means the publishing path never ran (wiring, gate, dead code), not an
address bug. Do not swap a sound protocol for another under an unexplained hang; find which counter
misses its target.

## Compile-time truncation ladder
Numbered cut points, each a `return` guarded by a **compile-time** constant, so each rung is its own
binary with no runtime branch (a runtime branch changes register allocation; truncation also removes
the code below the cut as a suspect). Place cuts where a fault class first becomes possible:

| after | first possible |
|---|---|
| prologue / role assignment | block index outside the resident range |
| descriptor / index computation | out-of-range table lookup |
| first load | bad address, missing clamp |
| first barrier | non-uniform barrier |
| first counter wait | deadlock (target unreachable) |
| first publish | premature publish |
| epilogue store | bad output address, aliasing write |

- ~33 s per rung measured; 15 rungs is under 10 minutes. Record VGPR/LDS/spill per rung (a free
  occupancy sweep).
- A rung that **hangs** has answered too (hang ≠ illegal access). A rung that passes above one that
  failed means later code masks the fault (a clamp, a barrier).
- **Watchdog sized to a healthy rung**, not to the lease: 3–5× the healthy time (90–120 s floor), with
  `timeout --kill-after=10s`, or kill after W seconds of stdout silence. A lease-length timeout turns
  three hung rungs into 40 idle minutes on 8 GPUs.
- Record and continue; never stop at the first failing rung when the lease is the scarce resource.

## Verify the instrument before trusting a verdict (FlyDSL)
- A guard on a Python constant is compile-time only inside `const_expr(...)`. A bare `if FLAG:`
  lowers to a device `scf.if` and changes the kernel; a toggle written that way measured nothing.
- A loop-carried variable must exist on every path; creating it only under a `const_expr` branch
  breaks loop lowering. Derive it from existing values, use integer 0/1.
- Names defined above a `while`/`if` may be invisible inside the generated branch closures (trace-time
  `NameError`). If trace fails, the run used no body or a stale cached module. Require a per-cut trace
  success marker and a fresh JIT key; a rung without it is void, not a failure.
- Tell: moving or removing the suspected op does not move the fault → the knob was disconnected.

## Deterministic vs race
Re-run one failing cut several times. Stable at the same point = deterministic (usually a counter
target that is never reachable: expected-count or tile-index mismatch). Varies within one binary =
a race; measure the failure rate first, the ladder cannot localize an intermittent fault.
For a deterministic intra-rank target miss, **do not widen the fence scope**; print the counter, its
target and the work count in the implicated segment. One probe printed `total_work=4956` against a
clamp of 52864: the clamp theory was false, found in one run.

## When adding a publish breaks something else
A correctly formed publish can still kill the arm: any added store shifts register allocation and can
expose a latent uninitialized or miscomputed base/predicate address elsewhere (often in a spin-wait
loop). Tell: replace the publish with a benign constant store (`0xBEEF`, no atomic, no computed
pointer). If that faults identically, the publish is a red herring.
- Diff kernel metadata first (VGPR/SGPR, spill, scratch, LDS) and the ISA of the faulting cut against
  the clean one.
- Hold values uniform across the workgroup in SGPRs (`readfirstlane` once, in the common path before
  role branches), so every branch consumes the same scalars.
- Bind buffer resources to their real byte extent (`num_records_bytes`): a wild index then clamps to
  0 instead of faulting. In the measured case this, not base pinning, removed the fault.
- Three common codegen losses visible in metadata: a constant address offset hoisted out of the loop
  and spilled (anchor it to a per-tile runtime base); a uniform value kept in VGPRs (load to SGPR); an
  in-order `vmcnt` wait that drains a prefetch because an independent load was issued after it.

## Lease-only kernels
A kernel that calls the communication runtime (symmetric-heap accessors, peer waits, cross-device
barriers) at trace/codegen time cannot be compiled without live peers. Find out on day one: every
hypothesis then costs a full multi-rank run, so make each run answer several questions. Static ISA
screening still rejects resource hypotheses (VGPR/LDS/scratch claims) for kernels that do compile; it
cannot refute a scheduling one (a change with bit-identical resource counts measured −0.4% to −1.6%
on 4 of 4 pairs).

## Sources
- GEAK `mode=mega` EP8 MoE runs on 8x MI355X (gfx950): ladder timings, watchdog cost, FlyDSL trace
  traps, the constant-store control and the resource-extent fix.
