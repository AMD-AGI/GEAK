# ASM / `.co` optimization — engineer knowledge

> **AsmEvo note.** In AsmEvo the correctness oracle is the kerncap capture (captured output regions byte-exact vs K0 through the generated-persistent harness; tolerances only via `validation_policy.json`). Mentions of `cos_sim`/`diffverify` below describe the legacy synthetic oracle, which AsmEvo does not use. Profiling in v1 is static (`asm_profile.sh`); linex/metrix/rocprofv3/roofline scripts referenced below are not shipped. Long-form `docs/…` and `isa/…` references point to PerfSkills `asm-workflow/` and are not vendored.

Load this when the kernel is an AMDGCN `.co`/`.s` (kernel_type=asm). The input is a
compiled code object with **no source and no external reference**; the original
`.co` (`ref.co` in the workspace) is your **correctness oracle** via differential
verification. Most rules below already burned real evaluation runs — read before
changing anything.

> **Read these for *what transform to try* (the actionable playbook):**
> - [`asm_optimizer_hints.md`](asm_optimizer_hints.md) — concrete transforms by route +
>   bottleneck→transform map + the worked `v_rcp_f32` example. **Start here.**
> - [`asm_optimization_techniques.md`](asm_optimization_techniques.md) — full taxonomy
>   (bottleneck → technique → route → risk), what is automatable vs LLM-territory.
> - [`asm_diagnostics.md`](asm_diagnostics.md) — **stall-family → asm-action decision
>   tree** (mapped to rocprofv3/Linex/omniperf), address-chain breaking, occupancy
>   non-monotonicity, predication-vs-branch, and the **asm-only scope boundary**
>   (what needs source — don't attempt). Use after `asm_profile.sh`.
>
> Deeper material:
> - `../docs/asm_opt_agent.md` — patch vs rebuild routes + the 5 verification gates (G0–G4)
> - `../docs/07_profiling/` — how to find the bottleneck (rocprof / roofline / counters)
> - `../docs/09_co_input_workflow/` — the recover→edit→verify loop in detail
> - `../docs/06_optimization/` — register pressure, LDS bank conflicts, scheduling
> - `../docs/08_isa_quickref.md` — ISA / counter / consistency quick reference
> - `isa/METHODOLOGY.md`, `isa/guides/`, `isa/instructions/<insn>.md` — ISA reference
>   (validated on gfx950; re-validate exact numbers on gfx942 — see `../UPSTREAM.md`)
> - `../SKILL.md` — the full ASM skill (task→doc routing)

## Where real asm wins come from (read this if you keep getting ~1.0x)

The input `.co` is almost always **already `-O3` compiled**. On such binaries the safe
*deterministic* transforms (NOP packing/trimming, adjacent `s_waitcnt` merge/dedup,
operand commute) are **mostly no-ops — the compiler already did them** (measured 0/20 on
the asm_co_bench `-O3` kernels). If you only try those, you will see ~1.0x and conclude
"no headroom". That is the wrong conclusion.

**Real assembly-level speedups come from changes the compiler *won't* make** — semantic
/ precision trade-offs and targeted scheduling that are only safe because the differential
oracle (`cos_sim ≥ 0.9999`) gates them:

1. **Fast-intrinsic / strength reduction (highest yield, patch route).** Replace an
   over-precise IEEE sequence with a fast intrinsic when full rounding is not required.
   *Worked example — 21_Sigmoid, real +10%:* the recovered sigmoid computes `1/(1+e^-x)`
   via the full `v_div_scale_f32` / `v_div_fmas_f32` / `v_div_fixup_f32` division macro
   (~40 instr for a float4). Replacing that block with four `v_rcp_f32_e32` holds
   `cos_sim ≥ 0.9999` and runs **~1.08–1.10x**. Look for: division, `exp`/`log`/`sqrt`,
   transcendentals, `x*2ⁿ`→shift.
2. **Profile-guided scheduling** to fill MFMA / transcendental / memory latency windows.
3. **Occupancy / LDS / pipelining** (rebuild route) when profiling shows you are
   occupancy- or LDS-bound.

So: **profile first, then attack the bottleneck with a compiler-won't-do transform** —
don't spend the budget on deterministic clean-ups that `-O3` already applied. And do not
bother optimizing pure bandwidth-bound elementwise copies — they have no asm headroom.

## Bottleneck → transform (cheat sheet)

| Bottleneck signal (`--profile`) | Try | Route |
| --- | --- | --- |
| Transcendental / division heavy | fast-intrinsic substitution (`v_rcp_f32`, fast `exp`) | patch |
| Low MFMA utilization (compute-bound) | instruction scheduling, `s_setprio`, NOP trim | patch |
| High `vmcnt` waits (memory-bound) | load hoisting / FIFO `s_waitcnt` fix | patch; prefetch→rebuild |
| High `lgkmcnt` waits (LDS-bound) | `s_waitcnt` tightening (patch); LDS bank/padding, double-buffer (rebuild) |
| Occupancy-limited (few waves) | reduce peak VGPR/SGPR/AGPR across a breakpoint | rebuild (`regen`) |
| Bandwidth-bound elementwise copy | (no asm headroom — skip) | — |

## Methodology (non-negotiable)

1. **Start from reference.** Work on the `kernel.s` recovered from `ref.co`. Never
   write from scratch (that is author mode, not asm-optimization).
2. **Round-trip first.** Before any edit, the unmodified `kernel.s` must reassemble
   byte-identical (`asm_preprocess` already gates this with `co2s verify`,
   `ROUND-TRIP OK`). If it is not OK, you do not have a valid baseline — stop.
3. **One logical transform at a time.** An atomic transform may update multiple
   instruction sites; edit → build → verify → measure → keep/revert.
4. **Profile, don't guess.** Use ISA-level profiling to find the real bottleneck.
5. **Correctness before speed.** A large speedup from one change is almost always a
   dropped-instruction bug. *"Broken code is always fast."* Every speedup is invalid
   until `cos_sim` holds against `ref.co`.

## Two routes (branch mode decides what is legal)

- **Patch route** (default first try; resource-neutral, **size-non-increasing**): scheduling,
  `s_waitcnt` tightening, NOP trimming, in-budget register remapping. The build
  swaps only `.text` back into `ref.co` (`co2s patch`); KD/metadata are reused.
  Under `numeric_byte_stable` this is the only legal route: do **NOT** grow code,
  edit resource declarations, or change encoded instruction addresses.
- **Rebuild route** (changes resources/occupancy/LDS/pipelining): the harness now
  **auto-selects rebuild whenever your edit changes the declaration layer** (regen'd
  register counts, or an LDS/scratch/enable-bit/ABI directive differ from the
  reference) — not only when `.text` grows. Before linking it **runs `regen`** to
  recompute `next_free_vgpr`/`next_free_sgpr`/`accum_offset` + `.vgpr/.sgpr/.agpr_count`
  from your new `.text`, so an occupancy edit (e.g. lower peak VGPR) is actually
  realized. **You still own the *undecidable* slots** `regen` freezes: LDS
  (`group_segment_fixed_size`), scratch (`private_segment_fixed_size`),
  system/user SGPR enable bits — set those yourself per
  `rebuild_asm_skill.md`. This route is allowed under
  `symbolic_cfg` / `no_numeric_branches` for one justified logical structural
  transform; preserve symbolic CFG targets and the true ABI. Force with
  `meta.route="rebuild"` only when the generated branch mode permits it.

## Universal rules (apply to every kernel)

- `s_waitcnt vmcnt(0)` before `s_endpgm` (or stores leak); `lgkmcnt(0)` before `s_barrier`.
- `vmcnt`/`lgkmcnt` drain oldest-first (FIFO) — recompute every downstream waitcnt
  after reordering loads.
- `next_free_vgpr = accum_offset + num_agprs` (not just VGPRs); VGPRs ≥ `accum_offset`
  alias AGPRs (a `ds_read` there clobbers accumulators).
- Changing register/LDS/scratch usage requires the rebuild route (sync KD/metadata),
  else silent wrong values.
- Check the MFMA opcode first — an instruction upgrade usually beats scheduling, but
  may need the rebuild route or even source (out of asm-only scope).

## How it runs in team / avo (the seam)

The editable artifact is `kernel.s` (large kernels: `window.s`). The engine drives
it through the COMMANDMENT, which for ASM points at `$ASM_WORKFLOW_DIR/scripts/`:

| Stage | Command |
| --- | --- |
| build | `asm_build.sh` — assemble `kernel.s` → candidate `.co` (patch; auto-rebuild on growth) |
| CORRECTNESS | `asm_verify.sh` — `diffverify` cos_sim/max_diff vs `ref.co` |
| BENCHMARK | `asm_verify.sh --iters` — median+CoV → `GEAK_RESULT_LATENCY_MS=` / `GEAK_RESULT_SPEEDUP=` |
| PROFILE | `asm_profile.sh` — linex/rocprofv3 (serialized via gpu_lock) |

You edit `kernel.s` and run the COMMANDMENT exactly like any text kernel; the
differential gate against `ref.co` guarantees a wrong-but-fast candidate scores 0.

See `methodology_and_hazards.md` (in the skill) for the full NOP table, cos_sim
thresholds, and symptom→cause shortcuts.
