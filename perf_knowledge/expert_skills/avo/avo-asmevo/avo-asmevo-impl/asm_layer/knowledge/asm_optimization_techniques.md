# design · Assembly-level optimization techniques (taxonomy + quick reference)

> **AsmEvo note.** In AsmEvo the correctness oracle is the kerncap capture (captured output regions byte-exact vs K0 through the generated-persistent harness; tolerances only via `validation_policy.json`). Mentions of `cos_sim`/`diffverify` below describe the legacy synthetic oracle, which AsmEvo does not use. Profiling in v1 is static (`asm_profile.sh`); linex/metrix/rocprofv3/roofline scripts referenced below are not shipped. Long-form `docs/…` and `isa/…` references point to PerfSkills `asm-workflow/` and are not vendored.

> Audience: the asm optimization agent (loaded as a skill) and human engineers.
> In one sentence: **find the bottleneck first, then pick the technique; route it to the patch or rebuild path depending on whether it changes resources or grows the code; correctness is always backstopped by the differential gate (G3) with the original `.co` as the oracle.**
> Sources: `../docs/02_asm_anatomy/`, `../docs/06_optimization/`, `../docs/07_profiling/`, `../docs/08_isa_quickref.md`; architecture/routes in [`../docs/asm_opt_agent.md`](../docs/asm_opt_agent.md); installable transforms in [`../backend/patchloop/transforms.py`](../backend/patchloop/transforms.py); agent hints in [`asm_optimizer_hints.md`](asm_optimizer_hints.md).
> Baseline arch: gfx942 (MI300 / CDNA3), wave64, COV5.

---

## 0. Scope and preconditions

At the assembly level you can change **the instruction body (`.text`) + instruction scheduling + the resource declaration layer (KD/metadata)**; you **cannot** change the high-level algorithm, the kernarg layout, launch semantics, or symbol names (that is the ABI, frozen on both paths).

Before applying any technique, answer two questions:
1. **What is the bottleneck?** (memory bandwidth / compute throughput / instruction latency / occupancy) — decide with `--profile` (Linex/rocprofv3) + roofline, do not guess (`../docs/07_profiling/`).
2. **Does it change resources or grow the code?** → decides between the **patch** path (resource-neutral, no code growth) and the **rebuild** path (regenerate the declaration layer).

> **Cross-cutting evidence (gfx942, 20 -O3 kernels from asm_co_bench)**: safe *deterministic* transforms are mostly **no-ops** on -O3 output — the compiler already did them (redundant adjacent `s_waitcnt`: 0/20). Real assembly-level gains come from **semantic/precision trade-offs the compiler will not make + targeted scheduling**, which need profiling + LLM judgement; correctness is backstopped by G3.

---

## 1. Quick reference: bottleneck → technique → path → risk

| Bottleneck signal | First-choice technique | Path | Risk / rule |
| --- | --- | --- | --- |
| high `lgkmcnt` waits (LDS-bound) | LDS bank/padding, double buffering | rebuild | changes `group_segment_fixed_size` |
| | tighten `s_waitcnt` | patch | counters are FIFO; recompute downstream |
| high `vmcnt` waits (memory-bound) | hoist/merge loads, vectorized access | patch | recompute waitcnt after reordering |
| | prefetch / software pipelining | rebuild | usually grows code + register pressure |
| low MFMA utilization (compute-bound) | instruction scheduling, `s_setprio`, NOP trimming | patch | removing NOPs can hit hazards (G3 backstop) |
| | upgrade the MFMA opcode | rebuild/source | resource/alignment changes |
| occupancy-limited (few waves) | lower peak VGPR/SGPR/AGPR across a breakpoint | rebuild | must `regen` to recompute KD counts |
| precision-heavy / division / transcendental-dense | fast intrinsic replacement (`v_rcp_f32`, ...) | patch | within precision tolerance (cos≥0.9999) |
| bandwidth-saturated elementwise | (asm ceiling, almost no headroom) | — | do not waste effort on bandwidth-bound copies |

---

## 2. Technique catalogue (detail)

Each item is tagged **[general / GPU-specific]**, **path**, and **implementation/doc in the project**.

### 2.1 Instruction selection / strength reduction
- **Slow op → fast intrinsic** [general, core] | patch: IEEE division → `v_rcp_f32` (reciprocal); fast approximations for `exp/log/sqrt`; `x*2ⁿ` → shift. **Compilers usually do not do this (precision trade-off), so it is the class with the most headroom on -O3 output.** Measured in the project: the division macro of sigmoid `1/(1+e^-x)` → 4×`v_rcp_f32`, **~1.10x** (`optimizer_hints.md`, LLM-driven).
- **Instruction fusion** [general] | patch: mul+add → `v_fma`/`v_mac`; compare+select → `v_cndmask`.
- **Stronger matrix instructions** [GPU/CDNA] | rebuild: upgrade the `v_mfma_*` opcode (`../docs/02_asm_anatomy/05_mfma_matrixcore`).

### 2.2 Instruction scheduling / latency hiding
- **Reorder independent instructions into latency windows** [general] | patch: place independent VALU after long-latency instructions (MFMA/`v_exp`/memory) (`../docs/06_optimization/05`).
- **Software pipelining / prefetch** [general] | rebuild: hoist the next iteration's loads into this iteration's compute.
- **`s_setprio`** [GPU] | patch: tune priority around MFMA blocks.

### 2.3 Memory
- **Vectorized access** [general] | patch: `global_load_dwordx4` / float4 merged moves.
- **Coalescing** [GPU] | (mostly source/layout level): adjacent lanes access contiguous addresses.
- **LDS (shared memory)** [GPU] | rebuild: stage reused data; **remove bank conflicts** (padding/swizzle, `../docs/06_optimization/04`); double buffering (changes `group_segment_fixed_size`).
- **Cache hints** [GPU] | patch: `glc/slc` control L1/L2 behaviour.

### 2.4 Synchronization / counters (GPU-specific; where silent bugs cluster)
- **Tighten `s_waitcnt`** [GPU] | patch: relax an over-conservative `vmcnt(0)/lgkmcnt(0)` to the exact FIFO position that is still correct. **Counters retire oldest-first; after changing load order you must recompute every downstream waitcnt.**
- **Merge / deduplicate waitcnt** [GPU] | patch: project transforms `merge_waitcnt` (adjacent ones take the per-counter min) and `dedup_waitcnt`. ⚠️ Measured 0/20 hits on -O3 output; mainly useful for hand-written / LLM-produced / unoptimized asm.
- **Fewer barriers** [GPU] | patch: `s_barrier` needs `lgkmcnt(0)` before it; `s_endpgm` needs `vmcnt(0)` before it (otherwise stores leak).

### 2.5 Register pressure / occupancy
- **Lower the register peak across an occupancy breakpoint** [GPU] | rebuild: e.g. 135→128 VGPR gives one more wave. The gain comes from **new KD counts**, so you must `regen` the declaration layer (`../docs/06_optimization/06`).
- **Register remapping / reuse** [general] | rebuild: project transform `remap_vgprs` (pair-safe, lowers `next_free_vgpr`).
- ⚠️ Changing VGPR/SGPR/AGPR/LDS/scratch usage **must** update KD/metadata, or values go silently wrong — G2 (`regen check`) statically blocks under-declaration.

### 2.6 Control flow
- **Less branch divergence** [GPU] | keep a wave on the same path where possible.
- **Predication instead of short branches** [general] | patch: `v_cndmask` + exec mask instead of `s_cbranch`.
- **Loop unrolling / pipelining** [general] | rebuild (`../docs/06_optimization/07`).

### 2.7 Code size / front end (icache/issue)
- **NOP packing** [GPU] | patch: project transform `pack_nops` merges redundant `s_nop` while **keeping the wait cycles** (`s_nop k` waits k+1 cycles); smaller code, provably equivalent.
- **NOP trimming** [GPU] | patch: project transform `trim_nops` removes redundant nops on the execution path (speculative; G3 backstop).

### 2.8 CDNA3-specific instruction-level levers (gfx942 / MI300; the compiler does not always use them; the differential gate backstops)

These are sweet-spot levers on wave64/CDNA3 that the compiler won't always use and that are nearly bit-exact; they are especially worth trying after fast intrinsics.

- **Cross-lane / DPP instead of an LDS round trip** [GPU/CDNA] | patch (mostly bit-exact): for reduction / shuffle / broadcast, use `ds_swizzle_b32`, `ds_permute/ds_bpermute_b32`, `v_*_dpp` (e.g. `v_add_f32_dpp` with `row_shr`/`row_bcast`) to move data across lanes register-to-register, **saving the `ds_write`+`s_barrier`+`ds_read` LDS round trip**. Fits intra-warp/wave reductions and neighbouring-lane exchange. Mind the 16-lane row/bank semantics of wave64 and `bound_ctrl`/`row_mask`/`bank_mask`.
- **Packed math `v_pk_*` (dual 16-bit issue)** [GPU/CDNA] | patch: for fp16/bf16, pack two elements into one VGPR and use `v_pk_fma_f16`/`v_pk_add_f16`/`v_pk_mul_f16` to **compute two elements per instruction** — compilers often fall back to a scalar f32 path for half precision, and manual packing can nearly double VALU throughput. Use `op_sel`/`op_sel_hi` to pick the high/low half. Only when the data is naturally paired and within precision tolerance.
- **`global_load_lds` straight into LDS** [GPU/CDNA3] | rebuild (touches the LDS declaration): CDNA3 can **move global data directly into LDS**, skipping the VGPR hop, which lowers register pressure and frees VALU. It needs `group_segment_fixed_size` and matching `s_waitcnt` (both `vmcnt` and `lgkmcnt`), hence rebuild.
- **`s_clause` memory clusters** [GPU/CDNA] | patch: use `s_clause` to declare a run of adjacent `global_load`/`buffer_load` as one clause, reducing issue bubbles and improving memory overlap. Do not insert instructions inside the clause that would break it; recompute downstream `vmcnt` afterwards.
- **MFMA input pipelining / AGPR layout** [GPU/CDNA] | patch or rebuild: beyond upgrading the opcode, the more common gain is **scheduling the next MFMA block's input loads into the current MFMA's latency shadow**, and using AGPRs (`acc_vgpr`) as accumulators so they do not compete with VGPRs for occupancy; reusing operands via `cbsz/abid/blgp` saves repeated loads. Changing AGPR usage goes through rebuild (`regen` recomputes `accum_offset`).
- **`v_fmac` accumulate reuse / `v_dot` dot products** [GPU/CDNA] | patch: for multiply-add chains use `v_fmac_f32` (implicit accumulate, saves one destination register); for low-precision inner products, `v_dot2_f32_f16`/`v_dot4_i32_i8` do 2/4-way MAC in one instruction.

> Suggested order: fast intrinsics first (§2.1) → then the DPP/`v_pk` levers of this section (patch, large gain, low risk) → scheduling/waitcnt (§2.2/2.4) → occupancy/LDS (rebuild) last. Still one change at a time, with G3 as the backstop.

---

## 3. The two paths (patch vs rebuild)

| | patch path (default, low risk) | rebuild path (higher ceiling) |
| --- | --- | --- |
| Use for | resource-neutral, no code growth | changes resources/occupancy/LDS, grows code |
| Mechanism | `co2s patch`: replaces only `.text`; KD/metadata/`.args` reused as is | `regen` recomputes KD/metadata from the new `.text` + relinks with `ld.lld` |
| Constraint | new `.text` ≤ original `.text`, no resource growth | only the **real ABI** is frozen (kernarg/symbol/launch) |
| Auto-selection | the harness defaults to patch; **when the declaration layer changes (regen count differences / LDS, scratch, enable or ABI directives edited) or `.text` grows, it switches to rebuild automatically**, and **runs `regen` automatically** before rebuild to recompute register counts (LDS/scratch/enable still need to be filled in by hand); `meta.route="rebuild"` forces it | — |

---

## 4. Verification gates (every technique must pass)

`G0` assembles (`llvm-mc`) · `G1` round-trip fidelity (`co2s verify`, a quality signal) · **`G2` static consistency** (`regen check`: VGPR/SGPR/AGPR/LDS/scratch under-declaration) · **`G3` numerical equivalence** (differential, original `.co` as the oracle, `cos≥0.9999`, **the correctness authority**) · `G4` speedup (measured with locked clocks).

> **Iron rule**: any speedup must pass G3 first. "Broken code is always fast" — a single large speedup is usually a dropped-instruction bug. Change one thing at a time and test right after.

---

## 5. What can be automated / what needs the LLM

- **Deterministic, can be hard-coded**: NOP packing/trimming, waitcnt merging, commute, pair-safe register remapping (`../backend/patchloop/transforms.py`). Mostly no-ops on -O3 output.
- **Needs profiling to locate + heuristics**: scheduling, occupancy remapping, LDS reordering.
- **Needs semantic judgement (LLM territory)**: strength reduction / fast-intrinsic replacement (rcp, ...), cross-instruction rewrites — the precision/semantic trade-offs the compiler will not make are exactly where the real assembly-level gains are; GEAK's agent proposes them and G3 backstops.

---

## 6. References
- Microarchitecture / occupancy / memory / latency / registers / loops / GEMM: `../docs/06_optimization/00–08`
- Instruction families / waitcnt / MFMA / control flow: `../docs/02_asm_anatomy/`
- Profiling (rocprof/roofline/counters): `../docs/07_profiling/`
- ISA quick reference (instruction → unit → counter → constraint → check rule): `../docs/08_isa_quickref.md`
- Paths and verification gates: `asm_opt_agent.md` (§3/§4); third-party profiling tools: `isa/README.md`
- **Cross-run experience**: the lever names in §2.1–§2.8 are the source vocabulary of canonical `skill_id`s for Skills Discovery — AVO distils experience across runs by `(arch,dtype,regime,op_class)` into tiered skills (SOLID/PROMISING/UNSTABLE/UNRELIABLE). Design: [`../../avo-workflow/docs/avo_skills_discovery_design.md`](../../avo-workflow/docs/avo_skills_discovery_design.md) (in design, pending approval).
