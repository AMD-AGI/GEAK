# ASM / `.co` optimizer hints

> **AsmEvo note.** In AsmEvo the correctness oracle is the kerncap capture (captured output regions byte-exact vs K0 through the generated-persistent harness; tolerances only via `validation_policy.json`). Mentions of `cos_sim`/`diffverify` below describe the legacy synthetic oracle, which AsmEvo does not use. Profiling in v1 is static (`asm_profile.sh`); linex/metrix/rocprofv3/roofline scripts referenced below are not shipped. Long-form `docs/…` and `isa/…` references point to PerfSkills `asm-workflow/` and are not vendored.

Concrete asm-level transforms, tagged by route. **Patch-route** items are safe with the
reference KD/metadata reused verbatim (size-non-increasing, resource-neutral).
**Rebuild-route** items change resource declarations and require regenerating the
declaration layer. The harness picks the route automatically (patch first, fall back to
rebuild when `.text` grows), but knowing the class tells you what is even worth trying.

## Patch route (resource-neutral, size-non-increasing)

- **Cheaper math for the same result**: replace an over-precise IEEE sequence with a
  fast intrinsic when full rounding is not required. *Worked example (21_Sigmoid, real
  +10%):* the recovered sigmoid computes `1/(1+e^-x)` via the full `v_div_scale_f32` /
  `v_div_fmas_f32` / `v_div_fixup_f32` division macro (≈40 instr for a float4). Replacing
  that block with four `v_rcp_f32_e32` keeps `cos_sim ≥ 0.9999` and runs ~1.08–1.10x.
- **Instruction scheduling / co-execution**: overlap independent VALU/LDS work inside
  MFMA or transcendental (`v_exp`/`v_rcp`) latency windows.
- **`s_waitcnt` tightening**: relax over-conservative `vmcnt`/`lgkmcnt(0)` to the minimal
  FIFO position that keeps the consumer correct. Recompute every downstream waitcnt after
  any load reorder (counters drain oldest-first).
- **NOP trimming**: drop excess `s_nop`s to the minimum the hazard requires (validate;
  under-NOPping is a silent bug).
- **`s_setprio`** around MFMA blocks.
- **In-budget register remapping**: move a clobbered value to a dead VGPR *within the
  existing `next_free_vgpr` budget* (does not change the count → stays patch route).
- **Cross-lane via DPP/swizzle instead of an LDS round-trip** (CDNA3): do a
  wave-internal reduction/shuffle/broadcast with `ds_swizzle_b32` / `ds_bpermute_b32`
  / `v_*_dpp` (`row_shr`/`row_bcast`) — eliminates a `ds_write`+`s_barrier`+`ds_read`.
  Mostly bit-exact; mind wave64 16-lane row semantics + `bound_ctrl`.
- **Packed 16-bit math `v_pk_*`** (CDNA3): on fp16/bf16, pack two elements per VGPR
  and use `v_pk_fma_f16`/`v_pk_add_f16` (≈2× VALU) where the compiler fell back to
  scalar f32. Only when the data is already paired and precision allows; `op_sel`
  picks the half.
- **`s_clause` memory bursts** (CDNA3): wrap a run of adjacent `global_load`s in an
  `s_clause` to cut issue bubbles; recompute `vmcnt` after.

## Rebuild route (changes resource declarations)

- **Occupancy tuning**: lower peak VGPR/SGPR to cross an occupancy breakpoint (e.g.
  135→128 VGPR for an extra wave). The gain comes from the *new KD count*, so the
  declaration layer must be regenerated — a patched-but-stale KD captures none of it.
- **LDS re-layout / double-buffering**: changes `group_segment_fixed_size`.
- **`global_load_lds` direct-to-LDS** (CDNA3): stream global data straight into LDS,
  skipping the VGPR round-trip (lower register pressure, frees VALU). Changes
  `group_segment_fixed_size` + adds an `lgkmcnt` path → rebuild.
- **MFMA input pipelining / AGPR accumulators**: hoist the next MFMA tile's loads into
  the current MFMA's shadow; use AGPRs for accumulation to avoid stealing VGPR
  occupancy (`accum_offset` regen'd → rebuild when AGPR count changes).
- **Software pipelining / unroll**: usually grows `.text` and register pressure → rebuild.

## Bottleneck → transform map

| Bottleneck signal | Try |
| --- | --- |
| High `lgkmcnt` waits (LDS-bound) | LDS bank/padding (rebuild), waitcnt tightening (patch) |
| High `vmcnt` waits (memory-bound) | load hoisting / FIFO fix (patch), prefetch/pipeline (rebuild) |
| Low MFMA utilization | scheduling, NOP trim, `s_setprio` (patch) |
| Occupancy-limited (few waves) | register-pressure reduction (rebuild) |
| Transcendental/division heavy | fast-intrinsic substitution e.g. `v_rcp_f32` (patch) |

Memory-bandwidth-bound elementwise kernels (plain load→op→store) have little asm
headroom — spend effort where `--profile` shows compute/latency stalls, not on
bandwidth-bound copies.

## Recipe: instruction reordering + `s_waitcnt` recomputation (patch, bit-exact)

Reordering hides latency by moving **independent** work into the shadow of a
long-latency instruction (load / MFMA / `v_exp` / `v_rcp`). It is bit-exact
(`cos=1.0`) **only if** you (a) preserve every data dependency and (b) **recompute
all downstream `s_waitcnt`** — `vmcnt`/`lgkmcnt`/`expcnt` drain **oldest-first
(FIFO)**, so changing the order of memory ops changes which value each later wait is
actually waiting for.

On `-O3` input the compiler's scheduler usually already did this (≈no-op). Only do it
**profile-guided**: `asm_profile.sh` ranks the stalled instructions — reorder to fill
*that* measured stall, don't shuffle blindly.

### How `s_waitcnt vmcnt(N)` works (why reorder forces a recompute)

`vmcnt(N)` means "wait until at most N outstanding vector-memory ops remain". Loads
complete in issue order accounting, so `vmcnt(0)` = all prior loads done, `vmcnt(1)`
= all but the most recent. If you hoist a load earlier, every later consumer's
`vmcnt` must be re-counted against the new issue order.

### Before / after (hoist a load into an FMA's shadow)

Before — the consumer stalls on the load right before using it:

```asm
	global_load_dwordx4 v[8:11], v[0:1], off      ; load A (long latency)
	s_waitcnt vmcnt(0)                            ; STALL: wait for A
	v_fma_f32 v12, v8, v20, v21                   ; use A
	global_load_dwordx4 v[4:7], v[2:3], off       ; load B (issued late)
	s_waitcnt vmcnt(0)                            ; STALL: wait for B
	v_fma_f32 v13, v4, v22, v23                   ; use B
```

After — hoist load B above the first compute so it overlaps; then **recompute the
waitcnts for the new order** (two loads now in flight: A is the "older" one):

```asm
	global_load_dwordx4 v[8:11], v[0:1], off      ; load A
	global_load_dwordx4 v[4:7], v[2:3], off       ; load B hoisted (overlaps A)
	s_waitcnt vmcnt(1)                            ; A done (1 still in flight = B)
	v_fma_f32 v12, v8, v20, v21                   ; use A while B loads
	s_waitcnt vmcnt(0)                            ; B done
	v_fma_f32 v13, v4, v22, v23                   ; use B
```

The win: load B is fetched during load A's latency + the first FMA, instead of
serially after. **The recompute is the whole point**: leaving the original
`vmcnt(0)` after the first load would now wait for *both* loads (slower or, if you
mis-set it, a silent wrong value). Counters for `lgkmcnt` (LDS/`s_load`) follow the
same FIFO rule.

### Procedure
1. `asm_profile.sh <work>` → identify the instruction stalling on `vmcnt`/`lgkmcnt`.
2. Move an independent producer (a later load, or independent VALU) into the shadow.
3. **Re-derive every `s_waitcnt` from the new order** (count outstanding ops of each
   class at each wait). Keep `vmcnt(0)` before `s_endpgm` and `lgkmcnt(0)` before
   `s_barrier`.
4. `asm_verify.sh <work> --correctness` → must be `OK` (G3 rejects a mis-counted
   wait), then `--full-benchmark`. One change at a time.

> Guardrail: if you are unsure of the new counts, set them **conservatively
> (smaller / more `vmcnt(0)`)** — that is always correct, just may forfeit some of
> the speedup. An *under*-conservative (too-large) `vmcnt` is a silent
> use-before-ready bug; G3 will reject it, but conservative-first saves a run.

## Last-mile micro-sweep (the asm analog of autotune)

`.s` has no "config space" like a Triton kernel, but several edits have a small set
of **equivalent-by-construction variants** worth a bounded best-of-N once you have a
correct candidate — try each, keep the fastest that still passes G3 (`cos ≥ 0.9999`):

- **`s_waitcnt` aggressiveness**: for a given reorder, the *correct* `vmcnt(N)` is a
  range — sweep `N ∈ {minimal, +1, +2}` (smaller = safer/slower). The most-relaxed
  value that still passes correctness is fastest.
- **`s_setprio` level** around MFMA / long-latency blocks: sweep `{0,1,2,3}`.
- **Schedule variants**: 2–3 orderings of the same independent producers into a
  latency shadow.
- **NOP count** at a hazard: the minimum that keeps `--correctness OK`.

Procedure: hold the semantic change fixed, generate the N variants, `asm_verify.sh
--correctness` each (reject any FAIL — never trade correctness for the sweep), then
`--full-benchmark` the survivors and keep the best. Bound N (≤ ~4 per knob) — this is
last-mile polish, not a search. Each variant is a normal one-change step under the
commit gate. (At the engine level this is what AVO's `operator=team` ESCALATE fan-out
or a small best-of-N achieves; for `single` operator, do it inline here.)

## Large kernels: edit only the hot window

For big kernels the preprocess can hand you a `window.s` (a contiguous hot slice of
`kernel.s`, selected by anchors or by `--profile`). Edit ONLY `window.s`; the harness
splices it back into the full `kernel.s` before assembly. Preserve the registers the
window reads on entry and the registers/memory it produces on exit — do not reference
labels or registers not present in the window, and do not emit directives there.

## Profiling

`--profile` runs Linex (rocprofv3) instruction sampling, **serialized per-GPU via
`gpu_lock`** (never run two captures on one device). It ranks ISA by stall/latency
cycles and prints suggested window anchors (`GEAK_PROFILE_WINDOW_BEGIN/END`) to target
the next edit.

## Verification reminders

- The harness compares the candidate against the original `.co` (the **oracle**).
  Acceptance is `cos_sim ≥ meta.cos` (default 0.9999; BF16 `max_diff < 1/32`); round-trip
  of an unmodified `.s` is ~1.0 within timing noise.
- Packed kernels (float4) carry `meta.pack` (e.g. 4) so buffers are sized correctly —
  do not change the packing assumed by the kernel.
- "Broken code is always fast": a large speedup from a single change is almost always a
  dropped-instruction bug. Always confirm `--correctness` first, one change at a time.
