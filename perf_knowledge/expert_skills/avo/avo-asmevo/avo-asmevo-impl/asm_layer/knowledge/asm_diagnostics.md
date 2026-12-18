# ASM diagnostics: stall-family → action decision tree (gfx942, post-`-O3` `.co`)

> **AsmEvo note.** In AsmEvo the correctness oracle is the kerncap capture (captured output regions byte-exact vs K0 through the generated-persistent harness; tolerances only via `validation_policy.json`). Mentions of `cos_sim`/`diffverify` below describe the legacy synthetic oracle, which AsmEvo does not use. Profiling in v1 is static (`asm_profile.sh`); linex/metrix/rocprofv3/roofline scripts referenced below are not shipped. Long-form `docs/…` and `isa/…` references point to PerfSkills `asm-workflow/` and are not vendored.

This sharpens "profile → pick a transform" for the **asm-only, source-free,
differential-gated** setting. It complements `asm_optimizer_hints.md` (the transform
catalog) and `asm_optimization.md` (where real wins come from). Distilled for gfx942
(CDNA3, wave64). Everything here is reachable by editing `kernel.s`; the **scope
boundary** at the end lists what is NOT (needs source — do not attempt).

> Profile with `asm_profile.sh` (Linex/rocprofv3; omniperf/rocprof-compute for
> roofline). Map the dominant **stall family** to an action, change one thing, and let
> the differential oracle (`cos_sim ≥ 0.9999`) gate it.

## Driving the tree with rocprofv3 (gfx942)

Collect counters on a runnable bench (a binary/command that launches the kernel):

```bash
bash $ASM_WORKFLOW_DIR/scripts/asm_rocprofv3.sh /tmp/rp  <bench_cmd...>
# -> runs: rocprofv3 -i scripts/rocprofv3_counters.txt --output-format csv -d /tmp/rp -- <bench>
#    (gpu_lock-serialized) and prints the parsed counter vector.
```

Counters collected (`scripts/rocprofv3_counters.txt`, rocprof *derived* metrics; raw
`SQ_*`/`TCC_*` are the fallback if a name is missing). Map them to the stall family:

| rocprofv3 signal (derived) | Reads as | Points to |
| --- | --- | --- |
| `MemUnitBusy` high **and** `MemUnitStalled` high | memory subsystem saturated/stalling | **MEMORY** branch |
| `L2CacheHit` low + large `FetchSize`/`WriteSize` | poor reuse / bandwidth pressure | MEMORY (coalesce/vectorize, or STOP if bandwidth-bound) |
| `WriteUnitStalled` high | store path stalling | MEMORY (store coalescing / FIFO waitcnt) |
| `VALUBusy` high **but** `VALUUtilization` low | ALU issuing but lanes/packing wasted | **EXECUTION** (ILP/scheduling) or divergence |
| `MFMABusy` low on a matmul kernel | matrix units idle | EXECUTION (schedule into MFMA shadow, `s_setprio`) |
| `LDSBankConflict` > 0 | shared-memory bank conflicts | **LDS** branch (padding/swizzle → rebuild) |
| `Occupancy`/`Wavefronts` low + `GPUBusy` not saturated | scheduler starved | **OCCUPANCY** branch (only if also latency-stalled) |
| `SpilledWaves` > 0 / high `NumVGPRs` | register spills / pressure | OCCUPANCY (reduce peak VGPR → rebuild+regen) |
| `VALUUtilization` low with branchy code | inactive lanes from divergence | CONTROL-FLOW (predication vs branch) |

> **Richer alternative — Metrix (bundled) + auto-classification.** `backend/metrix`
> (vendored) decodes rocprofv3 counters into ready-made metrics that map 1:1 to this
> tree — `memory.l2_hit_rate`, `memory.coalescing_efficiency`,
> `memory.global_load_efficiency`, `memory.lds_bank_conflicts`,
> `memory.hbm_bandwidth_utilization`, `compute.hbm_arithmetic_intensity`. Prefer it
> over the raw counters above:
> `bash $ASM_WORKFLOW_DIR/scripts/asm_metrix.sh out.json [bench]` (gpu_lock-serialized;
> falls back to `asm_rocprofv3.sh` if rocprofv3/metrix are unavailable).
> - **`bench` is optional**: omit it and it profiles the kernel's OWN captured real
>   dispatch via `kerncap replay --hip-launch` (needs `GEAK_WORK_DIR` + a capture dir
>   `GEAK_CAPTURE_DIR`/`meta.capture`) — the SAME real memory used for
>   correctness/benchmark/Linex, so the family verdict reflects the production launch.
> - It then runs `asm_bottleneck.py` to **name the dominant family automatically**
>   (`GEAK_BOTTLENECK_FAMILY=…`) with evidence + the in-scope asm action this tree
>   prescribes, and writes `out.json.bottleneck.json`. The verdict is a
>   workload-relative *heuristic* — the full metric vector is always included so you
>   can override it against the table below.

> Thresholds are workload-relative — treat "high/low" as *the dominant* signal vs the
> others, not absolute cutoffs; calibrate against the roofline (omniperf /
> rocprof-compute) and a baseline run. `asm_profile.sh` (Linex/rocprofv3 `--kernel-trace`)
> still gives the **instruction-level** hot ISA + window anchors; use rocprofv3 counters
> here for the **bottleneck family**, Linex for *which instructions* to edit.

## Decision tree: stall family → asm action

```
What is the kernel waiting on? (rocprofv3 stall reasons / omniperf SoL)
│
├─ MEMORY stall  (high vmcnt waits; low L2/DRAM hit; bandwidth far below peak)
│    ├─ accesses not coalesced / narrow  → widen to global_load_dwordx4 / vectorize
│    │                                      (patch, if the data layout in regs allows)
│    ├─ redundant / repeated loads        → reuse a value already in a VGPR (CSE the
│    │                                      load away); hoist + share (patch)
│    ├─ load issued right before use       → HOIST the load into the latency shadow,
│    │                                      then recompute downstream waitcnt (patch)
│    └─ truly bandwidth-bound elementwise → STOP: no asm headroom (don't waste budget)
│
├─ EXECUTION / dependency stall  (scoreboard; long RAW chains; SFU/transcendental)
│    ├─ address-calc chain feeds load      → break the chain: precompute the next
│    │   (base + i*stride + j …)             offset earlier / strength-reduce *stride
│    │                                       to shifts for power-of-two (patch)
│    ├─ long FMA / int chain               → interleave independent work to widen ILP
│    │                                       (patch, schedule); fp16/bf16: pack with
│    │                                       v_pk_fma_f16 for ~2× VALU (patch)
│    ├─ wave-internal reduction/shuffle    → cross-lane via DPP/ds_swizzle/ds_bpermute
│    │                                       instead of an LDS round-trip (patch, CDNA3)
│    ├─ transcendental/division heavy      → fast intrinsic (v_rcp_f32, fast exp), if
│    │                                       precision allows (patch; the #1 win class)
│    └─ low MFMA utilization               → schedule indep VALU into MFMA shadow;
│                                            s_setprio around MFMA; pipeline next tile's
│                                            loads into the MFMA shadow (patch)
│
├─ LDS / lgkmcnt stall  (LDS-bound)
│    ├─ bank conflicts                     → padding/swizzle the LDS layout (REBUILD:
│    │                                       changes group_segment_fixed_size)
│    ├─ VGPR round-trip for global→LDS      → global_load_lds direct-to-LDS (REBUILD,
│    │                                       CDNA3: less VGPR pressure, frees VALU)
│    ├─ over-conservative lgkmcnt(0)        → tighten to the minimal FIFO position (patch)
│    └─ no compute/copy overlap            → double-buffer (REBUILD: more LDS)
│
├─ OCCUPANCY-limited  (few resident waves; scheduler starved)
│    └─ peak VGPR/SGPR/AGPR over a breakpoint → reduce peak to cross it, e.g.
│       135→128 VGPR for one more wave (REBUILD: regen recomputes the counts).
│       ⚠️ NOT monotonic — see below.
│
└─ BARRIER / control-flow
     ├─ divergence (many predicated paths) → predicate vs branch tradeoff (below)
     └─ s_barrier waits                    → cannot remove barriers without algorithm
                                             knowledge → usually OUT of asm scope
```

## Occupancy is NOT monotonic (don't blindly maximize it)

More resident waves only helps if there is latency to hide. Two traps:
- **High occupancy, still slow:** every wave is memory-saturated → more waves just
  queue at the same memory ports. Fix the access pattern, not the wave count.
- **Low occupancy, still fast:** compute-heavy, high-ILP, register-rich kernels (some
  GEMM/conv shapes) run well with few waves. Lowering registers to add a wave can
  *increase* spills/stalls and lose. **Measure** — only chase an occupancy breakpoint
  when profiling shows the scheduler is starved (idle issue slots + latency stalls),
  and verify the speedup; revert if `cos` holds but latency didn't improve.

## Address-dependency chains (a common hidden latency source)

Repeated `addr = base + row*stride + col` where `row/col` change each iteration forms
a long integer dependency chain that sits right before the load, so the load can't be
issued early. Asm-reachable fixes (patch route, usually bit-exact):
- **Precompute the next iteration's offset** earlier (software-pipeline the address
  math), breaking the RAW chain into the current iteration's shadow.
- **Strength-reduce** constant `*stride` to shifts/adds; fold constant offsets into the
  load's immediate offset field where the ISA allows.
- **Reuse** an already-computed address in a VGPR instead of recomputing.
After any load reorder, **recompute downstream `s_waitcnt`** (see `asm_optimizer_hints.md`).

## Predication vs branch (divergence)

`s_cbranch` is cheap when the wave is (nearly) uniform; `v_cndmask` + exec-mask
predication avoids the branch but **executes both sides' work**. Heuristic:
- Paths short and ~50/50 taken within a wave → predicate (`v_cndmask`).
- One long, rarely-taken path → branch (mask-execute the rare side).
- Wave almost always uniform → branch is essentially free; leave it.
Asm-only can flip a *small* branch to predication; it cannot reorder data to make a
wave uniform (that needs source). Gate every change on `cos`.

## Scope boundary — NOT reachable in asm-only `.co` optimization (do not attempt)

These need source / launch changes and will only waste budget here. Recognize them in
profiling, but route them out (report as "source-level", don't edit `kernel.s` for it):
- Algorithm / data-layout changes (AoS→SoA, tiling strategy, different blocking).
- Kernel **fusion / fission**, persistent kernels, launch-config / grid-block changes.
- Coalescing that requires changing the *thread→data mapping* (that's source).
- Removing `s_barrier`s or changing synchronization structure.
- Upgrading to a different MFMA tiling/opcode that needs a new data layout.
- Anything cross-kernel, or that changes `.args` / kernarg layout / launch semantics
  (frozen ABI — both routes preserve it).

The asm layer's real, in-scope levers remain: **fast-intrinsic / precision trades**
(top), **profile-guided scheduling + waitcnt**, **address-chain breaking**,
**CDNA3 instruction levers** (DPP/cross-lane reductions, `v_pk_*` packed 16-bit math,
`global_load_lds`, `s_clause`, MFMA input pipelining — see
`asm_optimization_techniques.md` §2.8), and **LDS bank/occupancy via the rebuild
route**. Spend the budget there.
