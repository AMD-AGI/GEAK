# Writing the whole layer directly (route=direct)

Status: **route=direct and hybrid (`direct_fallback=stages`) are both implemented and GPU-validated**: MiMo E1 full_moe and E3 swa_moe
pass end to end, and hybrid passes the §11.6 validation (`<dev>/direct_dev_v3/REPORT.md`). On DeepSeek-V4-Flash (TP4, decode width 1),
3 layer kinds were installed after Contract → direct, with whole-layer speedups over vLLM native of 3.07× for swa_hashmoe, 1.90× for csa_hashmoe and
2.29× for hca_moe (1 launch per layer); csa_moe ended as `direct_failed` (`<dev>/dsv4_direct_v3/REPORT.md`).
First draft 2026-11-12; 2026-11-13 added task C's Fuse results, op templates, probe verdicts, debug categories and the route strategy; 2026-11-16 the user decided
to implement it (section 0). In place: `scripts/stage_probe.py`, `--phase direct` and `prepare --direct` in `fuse_gate.py`,
`runtime/mk_runtime/{probe,sites}.py`, the
PHASE=direct section of `roles/fusion_engineer.md`, and the JS `route` parameter (section 12). **The default route is `route=direct`** (user decision 2026-11-26, section 0), for vLLM and SGLang tasks; without `route`, `stop_after=stageauthor` takes `route=stages`.

Related files: `stage_author.md`, `fuse.md`, `optimize.md`, `layer_contract.md`,
`roles/fusion_engineer.md`, `scripts/fuse_gate.py`, `scripts/stage_templates.py`,
`runtime/mk_runtime/stage_io.py`, `knowledge/mk_skills/INDEX.md`, `knowledge/mk_skills/stage_timeline.md`.

## 0. Route strategy: stages first, then direct / hybrid

The agent should eventually support both routes, but **not by running both in parallel right now**:

| Route | Role | Status |
|---|---|---|
| `route=stages` | Main path: each stage written and gated independently, then Fuse | Being hardened with templates and backend tables; opt-in (`route=stages`), and the fallback when direct cannot run |
| `route=direct` | Fast path: one agent writes the whole layer, probe localizes failures | This doc; ~~implement after stages is stable~~ implemented (user decision, see below) |
| hybrid (`direct` + `direct_fallback=stages`) | Recommended combination: direct first, failing stages fall back to StageAuthor | ~~do last~~ implemented, opt-in |

**Why stages first:**
1. Contract, templates, backend tables, `stage_<id>` boundaries and numerics conventions (error accumulation) are the shared foundation of both routes; if stages is unstable, direct just hits task C's class of problems faster.
2. Hybrid fallback has to split the `stage_<id>` pieces of the whole-layer kernel back into StageAuthor; without stable stage task directories and gates, fallback has nothing to land on.
3. Only once stages is stable is there a trustworthy baseline on the same EVAL_DIR to judge whether direct really saves time and whether hybrid falls back less.

**Bar for stages being "stable" (all must hold before implementing direct):**
- [ ] On the test model, template-matched stages go through StageAuthor → Fuse → install (no longer stuck at task C's fuse_failed)
- [ ] Re-tested and passing on at least one real second model
- [ ] Backend-table facts that affect numerics are at least `one_model`; the empty-cache layer_tol control has been added or has an explicit workaround
- [ ] Known common-mode issues (Fuse workspace runtime, KV/state writes, layer_tol source) have fixes or documented workarounds

Until then: this doc may keep evolving as a design; **do not write `stage_probe.py`, do not change `fuse_gate` PHASES, do not wire `route=direct` into JS.** (Superseded by the
user decision below.)

**User decision (2026-11-26): the default `route` is `direct`.** Without `route`, `stop_after=stageauthor` takes `stages`; an explicit `route` is honoured as before. Basis: the end-to-end run of the GEAK port (DeepSeek-V4 TP4, from scratch, no seed) passed the direct gate with 0 fix rounds, 1.69x the native layer, 1 launch vs 79.
SGLang tasks were first sent to `stages` (direct was vLLM only); since the probe records SGLang calls (section 5.1, "SGLang") and an
SGLang MiMo full_moe run went from scratch to an installed direct gate (`<dev>/sgl_direct` E2E-S: SGLang MiMo full_moe, TP4, from scratch, direct gate PASS 1.80x the native layer, 1 launch vs 25, 0 fix rounds), they take `direct` like vLLM tasks.

**User decision (2026-11-16): the user lifted the bar above; implement route=direct on v3 now and validate end to end**. All other rules stay: the default `route` stayed `stages` (until 2026-11-26, above); Freeze / Contract / Optimize semantics do not change; no
tol is loosened; "error accumulation" and hollow are report-only. Bar check (2026-11-15):

| Bar | Status | Evidence |
|---|---|---|
| Template-matched stages go through StageAuthor → Fuse → install | Met | `<dev>/eval_mkfast_e2e2_mimo`: 6/7 stage templates ok, fuse gate and install passed; seed 0.0127× native |
| Re-test on a second real model | **Not met** | Only single-layer captures of Qwen3 / DeepSeek-V3-5layer so far |
| Numerics-affecting backend facts ≥ `one_model`; empty-cache layer_tol | Partial | P10's `fresh_tol` + `kv_write_cases` |
| Fuse runtime, KV / state writes, layer_tol source | Met | `fuse_gate` shared-runtime check; `kv_write_keep_problems` (P9); `kv_write_cases` / `fresh_tol` (P10) |

## 1. Why

The current flow is Freeze → Contract → StageAuthor (one kernel_lane + stage_gate per stage) →
Fuse. Its strength is that every stage has a float64 reference and an independent verdict, so errors can be pinned to a stage. The cost is speed. Measurements from task C
(`runs_archive/mimo_tp4_sk_fuse_20261112_030849`, MiMo full_moe, TP4, decode width 1, `stage_budget=0`):

| Segment | Wall clock | Notes |
|---|---|---|
| Freeze + Contract (earlier run) | ~2.5–4 h | Both phases are kept |
| StageAuthor | ~6 h (03:08–09:06) | 7 stages, 4 GPUs; attn took 3 attempts, one of which handed back the old code unchanged; qkv_proj once failed to get the lock; GPU lock queueing; rocprofv3 hung twice (once filling the disk) |
| Fuse | ~1 h, ended 10:09 | **`fuse_failed`**, reasons in 1.1 |

Each stage was only made "correct" (`stage_budget=0`), adding up to ~40.9 ms/layer (`mlp` 33.6 ms, `attn` 5.9 ms); the installed seed
was hundreds of times slower than native. A direct whole-layer session (one agent writing the whole layer in one go) got its first correct kernel in ~2.3 h.

The time goes mostly to **each stage running its own full lane + multi-rank gate**, and to stages contending for the same TP group. With a single
whole-layer harness most of these costs disappear. route=direct keeps Freeze and Contract (oracle and references), and replaces the StageAuthor and
Fuse segments with **one agent writing the whole-layer kernel directly**; the final verdict still comes from `fuse_gate`.

### 1.1 Why task C's Fuse failed (route=direct will hit the same issues)

Source: `layers[0].reason` in `workflow_return.json`.

1. **The runtime in the workspace was stale**: `kernel_src/mk_runtime/` was from November 2 (missing `stage_io.py`), so no stage could import.
   `fuse_gate.py`'s shape check now rejects an `mk_runtime` that is not the shared runtime (`shape_problems` in `fuse_gate.py`); route=direct reuses this.
   Since implementation, every prepare mode fills in the shared runtime modules the task is missing (`refresh_runtime`).
2. **The attn stage only read the KV cache and did not write the current token**. stage_gate tests a single step with a given cache, so it missed this; over a whole-layer multi-step sequence the error was ~1.5.
   Takeaway: **state writes (KV cache, recurrent state) are stage outputs**; the probe must compare them, and must run multiple steps (section 5.3).
3. **After adding the write, the multi-step sequence starting from an empty cache had error 0.13, above layer_tol 0.1088**. The single-step error was 0.075, equal to the gap between qkv_proj's
   fp8 block GEMM and the aiter path used in deployment: the stage matches `ref_stages`, but is not bit-identical to aiter, and the difference accumulates step by step through the KV cache.
   layer_tol was taken from a control with a pre-filled cache (`min(derived, 4*measured)`), which does not cover the "write step by step from an empty cache" path.
   Takeaway: numerics must follow the deployed path's rounding points (backend tables in `knowledge/backends/`), and the probe must distinguish "the stage itself is wrong" from "upstream error accumulation"
   (section 5.2); the missing empty-cache control for layer_tol is a Freeze issue, recorded in section 13.

## 2. Goals and non-goals

Goals:
- Within **≤ 3 h** after Contract, obtain a gate-passing whole-layer seed (one launch per layer, L1 correct, hollow and census pass).
- Keep every verdict that does not rely on agent self-reporting: oracle untouched, L1 re-run, hollowed-out kernel must fail, rocprof counts launches.
- On failure, localize to a stage and name the error category (numerics, handoff / race, state write, hang; see section 8), instead of guessing across fix rounds.
- Seed speed no worse than the route=stages seed (compared on the same EVAL_DIR).
- Support hybrid: after direct fails, fall back per stage, so most stages get the speed and only the hard stages pay the stages cost.

Non-goals:
- No changes to Freeze, Contract or Optimize, nor to `kernel_workflow/`, `gpu_lock.sh` or the vendored harness.
- **Not a replacement for route=stages**: stages stays available (`route=stages`, the hybrid fallback); only the default changed (section 0, 2026-11-26).
- ~~Do not implement this doc before stages is stable~~ (lifted by the user, see section 0); the default `route` changed to `direct` after the end-to-end validation (section 0, 2026-11-26).
- Reference sources (`reference_sources.json`): finished monokernels for the target model are never provided; for how the native path computes, see each stage's
  `native_sources` and the backend tables.

## 2.1 Recommended usage: hybrid (direct first, per-stage fallback)

Each route has a weakness: stages localizes reliably but is slow (task C StageAuthor ~6 h); direct is fast (~2.3 h to a correct seed) but every fix round is heavy and
one error drags down the whole layer. The practical combination is not either/or, but:

1. After Contract, pre-fill the template-matched stages;
2. layer_author writes the whole layer (D1→D2→D3);
3. gate fails → probe reports the failing stage and category;
4. Local issues such as numerics / state writes: fix within direct, up to `direct_fixes` rounds;
5. Stages that still fail → StageAuthor (`stage_ids`); the rest are reused from the whole-layer `stage_<id>`, then go through Fuse (`route=stages`);
6. **Error accumulation, hollow**: not fixed on either route; reported directly to the user.

Prerequisite: the `stage_<id>` boundaries from section 4 are kept from the very first step, otherwise hybrid cannot split them out.

Route preferences computable at the end of Contract (**rules to be fixed after the section 11 measurements; for now a design memo only**):

| Condition | Preference |
|---|---|
| Most stages match a template | direct (or hybrid) |
| A new op not in the library and with no similar template (first MLA, delta-rule, etc.) | stages |
| Few stages, common structure (dense MLP, standard attention) | direct |
| Cross-step state with no template coverage | stages, or direct + multi-step probe |
| Tight time budget | direct / hybrid |
| The last direct run on the same layer kind fell back on most stages | stages |

After implementation (2026-11-15): `route` is a workflow parameter (section 7); this table is still only a memo. First data point: MiMo full_moe
(all 8 stages template-matched) direct delivered a 1.084× seed in 1 h 44 min, vs. the stages baseline of 6 h 23 min and 0.0127×. This is not a controlled comparison.

## 3. Flow

```mermaid
flowchart TD
    A["Freeze: layer oracle (unchanged)"] --> B["Contract: stages.json, ref_stages.py,<br/>native_sources.json, cu_plan, stage template requests (unchanged)"]
    B --> P["fuse_gate.py prepare --direct --contract C --stage-root R<br/>FUSE_DIR = &lt;eval_dir&gt;/direct/&lt;kind&gt;, workspace = copy of the layer task (git)<br/>template-matched stages pre-filled into kernel_src"]
    P --> L["layer_author (fusion_engineer PHASE=direct)<br/>milestones D1 → D2 → D3, commit after each passes<br/>self-checks: unittest, stage_probe, ISA resources"]
    L --> G{"fuse_gate.py check --phase direct<br/>oracle, shape, static, L1, hollow, census, probe"}
    G -- pass --> I["fuse_gate.py install → Optimize (unchanged)"]
    G -- fail, fix rounds left --> F["GATE_FEEDBACK: failure category + first failing stage + probe report"]
    F --> L
    G -- still failing --> X{"direct_fallback"}
    X -- stages --> Y["stages failing the probe go to StageAuthor (stage_ids),<br/>other stages use the stage_&lt;id&gt; functions from the whole-layer kernel; then Fuse (route=stages)"]
    X -- none --> Z["direct_failed (FUSE_DIR kept as-is)"]
```

## 4. Role: `fusion_engineer` PHASE=direct

No new role. `roles/fusion_engineer.md` gains a "PHASE=direct" section. Reason:
the rules for editable scope, gate, install and adapter are identical; the only difference is the starting point (no pre-written stages).

Inputs (in addition to the existing Fuse inputs):
- `STAGES_JSON`, `REF_STAGES` (`ref_stages.py`), `NATIVE_SOURCES` (`native_sources.json`, listing framework source
  files and symbols per stage), `STAGE_TASKS` (per-stage task directories, read-only: they contain `op_spec.json` and `AUTHORING.md`, which spell out each
  stage's inputs and outputs, dtypes, numerics rules, and whether a template applies and why).
- `TEMPLATE_FILLS`: the template-matched stages (`template.ok` in `op_spec.json`); prepare has already used `stage_templates.py fill`
  to write the parameter-filled device function into `kernel_src/stage_<id>.py`; the list gives stage, template and version.
  The fill reads `R/<sid>/op_spec.json`, which `stage_scaffold.py build` derives from the Contract's `stages.json`
  `template.op_params`, so op_params fitted by `contract_stage.py fit-params` (V2, run before build) reach the direct
  kernel with no change to `fuse_gate`.
- `REFERENCE_SOURCES`: output of `reference_filter.py`. Implementation: `reference_sources.json` has no `fusion_engineer` role, so the
  author uses `--role optimize` (stage author sources plus finished monokernels of other models; JS passes `REFERENCE_FILTER` and `MODEL_CONFIG`, see section 13).
- `PROBE`: the `stage_probe.py` command (section 5).
- `MK_SKILLS`, `PRIMITIVES`, `RUNTIME_DIR`: same as Fuse.

Conventions (required from the first step; probe, fallback and templates all depend on them):
- **Each stage keeps one `stage_<id>` device function** whose signature matches the `STAGE_IO` ports; the whole-layer kernel only does scheduling,
  handoff and synchronization. Functions may be inlined, but source boundaries must not be merged (if two stages are written into one function, probe and fallback have nothing to work with).
- **Template-matched stages start from the filled code**; only handoff and scheduling are changed. If the template body itself needs changing, give the reason in NOTES.
  The gate does not enforce this, but records whether each `stage_<id>` matches its fill output (`template_drift`, section 6) for measured comparison.
- Each stage's state-write outputs (KV cache, recurrent state) are registered as output ports in `STAGE_IO` so the probe can read them.

Milestones (`git commit` after each passes; fix rounds continue from the last commit):

| Milestone | Content | Self-check |
|---|---|---|
| D1 correct | One `@flyc.kernel` runs the whole layer (simple parallelization allowed, e.g. all CTAs do each stage in turn + grid barrier), in-kernel all-reduce, adapter wired up | `unittest.py --correctness` PASS; `stage_probe` single-step and multi-step within tol |
| D2 resources | No scratch in ISA, VGPR / LDS within budget; no bare spins, all waits go through `mk_runtime` (with deadline) | `isa_resources.py`; `fuse_gate check --phase direct --static-only` |
| D3 seed | Measure per-stage time per `stage_timeline.md`, tackle the stage with the largest share first (typically MoE and long-context attention), and re-run the D1 self-checks after every change | `unittest.py --benchmark`; timeline |

D3 has no hard bar; it is cut off by the agent's time budget (`direct_minutes`, default 120), at which point the last commit that passed both D1 and D2 is handed in.

An author that has not returned when `agent_timeout_ms` runs out is not waited for any longer, and the run ends
`direct_failed` without a gate: the guard only stops waiting, so the author may still be editing `FUSE_WORKSPACE`, and
a gate of files that change under it would prove nothing. The workspace is read once, read only (an agent-run
`git rev-list / log / diff --quiet / status`, label `timeout_tree:`): the failure `reason` and
`direct.author_timeout` (`commits` after prepare, `kernel_changed`, `head`, `dirty`, `resumable`) say whether it holds
a committed kernel, and when it does, that a new run with `direct_resume: true` gates it. Not in `mode=requalify`.
When it is a fix turn that timed out, the commits may all be ones an earlier gate judged and failed, so the reason
does not go by their number: `kernel_src`'s hash now is compared with the last gate's `kernel_src_sha` (an agent-run
read, label `fuse_tree:...:timeout`) and `direct.author_timeout` also has `last_gate` and `changed_since_gate`.
`resumable` is then `true` (the tree differs from the gated one: `direct_resume` gates it), `false` (it is the tree
that gate judged: a resume would gate the same kernel again) or `null` (one of the two hashes is missing: not known).

Lesson from task C: handed-back code must pass resource and static checks first, which is why D2 comes before D3.

## 5. New tool: `scripts/stage_probe.py`

route=stages gets its localization from testing each stage separately. route=direct makes up for it with the probe: after the whole-layer kernel runs, it reads out
the values at every stage boundary and compares them with the float64 references from `ref_stages.py`.

### 5.1 Conventions and command

- **Probe build**: `MK_PROBE=1`; like the `_prof` variant in `stage_timeline.md`, it is a separate build (different kernel name, not part of the production
  launcher). It hands **all ports** (inputs and outputs) of every stage in `stages.json` to the probe.
  Implementation (`runtime/mk_runtime/probe.py`): in probe mode the adapter calls, after each invocation, `probe.put(stage, port, tensor)` (raw byte
  buffer plus `dtype=` / `shape=`), `probe.note(blocks=...)`, `probe.error(word, site_table)`; `probe.requested_blocks()`
  (`MK_PROBE_BLOCKS`) is the number of workgroups to run, and if the build does not run with it the probe returns `probe_ports`.
  State writes (KV cache) are read by the probe itself from the cache provided by the harness, comparing before and after the call. When `stages.json` has `kv_write`, the K / V rows of the current slot
  are first set to NaN (the captured pages already contain the native write of the current token, so otherwise one cannot tell whether the kernel wrote it); after the call they are decoded per layout
  and compared with the `kv_ref` in `STAGE_IO` (`kv_write.numerics.tol`); bytes outside the page holding the current token must not change.
  **Layers with multiple KV caches** (the harness replays per cache: `cases_vllm.MultiKV`, e.g. DeepSeek-V4's SWA / compressed / indexer
  caches; 2026-11-19 SD task F2): sequences use the harness's own construction (single step = captured step `run_kv`; pre-filled cache = one `run_kv` layout over consecutive captured steps;
  empty cache = one `fresh_multi_kv` layout, rebuilding block table / slot each step, so each step reads the state written by earlier steps). For each
  cache the window pages before the call are recorded; the reference's extras, in captured format (a `kv_caches` list, or the flat record of a cache registered by prefix), are swapped for
  the pages, slots (entry units for compressed caches), block table and seq_lens the kernel actually sees. Only two state-write checks apply: nothing outside the block holding the current token
  may change; and when starting from an empty cache, caches with one entry per token must have their current slot written (compressed caches are not written every step, so they are not checked).
  There is no `kv_write` form (contracts for multi-cache layers use `kv_write_skip`), so there is no row-by-row `kv_ref` comparison; write correctness is judged by L1's
  `kv_write_cases` (byte by byte). The probe's synthetic steps use integer indices (≥ 2^30, F3): the reference may treat a step as a captured-step index (`int(i)`).
  **SGLang** (`cases_sglang`; 2026-11-26): a layer's K and V are two token-row pools (page size 1, addressed through `req_to_token`;
  `DecodeKV.cache` is None). Sequences use the harness's own construction: single = a captured step's batch; pre-filled cache = one
  `decode_kv` seeded from the first captured step with `spare` tokens, later steps `advance` on the same rows (the run is chosen with
  the harness's `_follows`); empty cache = one unseeded `decode_kv(spare=)` from position 0, advanced each step (not `fresh_sequence`,
  whose steps are seeded separately). Each call is recorded in the single-cache format: the current rows are set to NaN with the stage
  harness's split addressing (`stage_cases.kv_slot_offsets_split`, `POISON`), both pools are snapshotted, the window's rows are recorded as
  the vLLM-shaped pages `[n, H, 1, qk + v]` the SGLang capture records (so `gather_paged_kv`-based references read them unchanged), with
  compact slots, the page layout (`page_layout`, used by the judge to decode / write rows) and the batch's own `num_kv_splits` (the
  SGLang attention reference's segment grid; the captured step's value would be wrong on the empty-cache steps), and the per-window
  caches the capture records next to the pages, read from the live layer before the call (`kv["window_fields"]`, merged into each
  `kv_window[i]` by the judge; today a DSA indexer's own index-K cache: `index_k_pages` of positions 0..seq_len-1, which the attention
  reference's top-k selection reads above the indexer's top-k; the captured step's pages describe another sequence and are dropped). Bytes changed outside
  the current rows are counted on the pool rows. The verdict rules are the same code for both frameworks. Sliding-window layers go through
  the same path (their rows are the SWA pool's); validated on CPU only. The probe runs the task's vendored `cases_sglang.py`,
  whose `decode_kv` lays a row out on ascending fresh locations; only handback's GPU variants run
  `scripts/variant_harness/cases_sglang.py`, which keeps a DSA layer's capture page order (handback.md section 6,
  "Variant-only harness fixes").
- **Command**: `stage_probe.py run --task LAYER --workspace WS --out PROBE.json [--contract C] [--cases N] [--steps S]
  [--blocks B,...] [--repeats R] [--timeout SEC]` (there is also `judge --records DIR`: re-judges recorded calls on CPU only),
  run under the TP group lock:
  1. take layer inputs for N cases from the layer task's reference_io;
  2. run the probe build on every rank and collect the value of each port;
  3. compute the two references per section 5.2 and render a verdict;
  4. write `{stage: {local: {err, tol, ok}, chain: {err}}}`, the first failing stage and the failure category (section 8).
- **Re-run by the gate**: `fuse_gate --phase direct` runs the probe as one of its checks (section 6); the agent's own probe results do not count.
- **Also used for fallback**: `direct_fallback=stages` from section 3 uses the probe's failure list to decide which stages go to StageAuthor.

Implementation notes: the reference chain uses the same loading code as `contract_stage.py check-refs`; port names and the data edges between stages have already been
cross-checked by the `STAGE_IO` check in `contract_stage.py` (a consumer's input is exactly the producer's ref output), so here they are just read out.

### 5.2 Two references: the local reference decides, the chain reference is report-only

Inside the kernel, stage k consumes the stage k−1 output computed by the kernel itself, not the reference value. Comparing only against "the reference chain computed all the way from the layer input"
mixes upstream error into stage k's error: small in-tol upstream differences can, after an attention softmax or a routing top-k selection, become
out-of-tol differences downstream (if top-k picks a different expert, the MoE output is entirely different), and be misattributed to stage k. Hence two references:

| Reference | How it is computed | Use |
|---|---|---|
| **Local** (verdict) | float64 reference for stage k, with inputs taken from **the values the kernel actually fed stage k** (input ports read by the probe) | The first stage exceeding its stage tol is the faulty one; routing selection is recomputed from the kernel's own logits, so tiny upstream differences do not cause misattribution |
| **Chain** (report) | float64 reference chain stage by stage from the layer input (implementation: each stage's output is rounded to the port dtype before being passed to the next stage; slots in the KV window from earlier steps of this sequence use the chain's own writes) | Shows how error accumulates along the chain; whether the whole layer is within layer_tol is still decided by L1 |

The local reference requires all of a stage's inputs to be readable: handoff ports are exported by the probe, and weights and layer inputs are available anyway. Anything unreadable (e.g. a quantity produced
inside one stage that is not in `STAGE_IO`) means the stage boundary is drawn wrong; the probe reports an error asking for a Contract change, rather than guessing.

### 5.3 Multi-step: state writes and error accumulation

A single-step probe cannot catch errors like "KV cache not written" (task C item 2). `--steps S` (default 4) runs S consecutive decode steps, each step leaving
the state written by the kernel for the next, once from each of two starting points (implementation: reuses the harness's `cases_vllm`: the pre-filled-cache start uses
consecutive captured steps from `sequence_cases`, and the empty-cache start builds step by step on the same cache with `LayerEnv.fresh_kv`, like the v1 harness's
`fresh_sequence`; v3's `fresh_sequence` seeds each step separately, so it is not continuously written state. There are also `--cases` single-step captured cases):

- **Empty-cache start**: every step after the first depends on the state written earlier;
- **Pre-filled-cache start**: uses the cache captured by Freeze.

Every step and every stage is judged per 5.2; state-write ports are additionally compared with the slots written by the reference. The report lists local and chain error per step:
local within tol at every step while the chain error grows step by step means accumulation (the situation in task C item 3: the problem is the numerics convention, not a stage writing something wrong);
local exceeding tol from some step on means that stage is wrong at that step (e.g. it read state that was never written).

### 5.4 Handoff and races: re-run with different block counts

Run the same set of cases with `--blocks 1,7,<all>` (same as stage_gate's blocks leg). What the results mean:

- Wrong at the same stage for every block count: most likely a numerics or indexing error in that stage;
- Correct with 1 block, wrong with multiple blocks: a handoff or synchronization error (read too early, published too early, two CTAs writing the same chunk);
- Results vary across re-runs: a race. Each configuration is re-run R times (default 3); for a deterministic design all runs must be bit-identical, otherwise a race is reported.
  Implementation: for the first stage whose output differs across re-runs (its inputs being bit-identical at that point), if it also exceeds tol against the local reference there, the verdict is handoff / race; if every run is
  within tol, a `nondeterministic` finding is recorded (a gate warning) and it is not a failure. E1 measurement: the second GEMM of the `moe_experts` template accumulates over k with
  atomic adds, and the template doc states "order differs each time (well within tol)"; 1 of 4096 outputs differed by 1 ulp, which a strict "bit-identical" rule would misjudge as a race.

Measured (E1): the whole-layer kernel (each workgroup calls `stage_<id>` once per
stage, and templates step over the grid themselves) runs with 1, 7 and all blocks. A route=direct kernel must be able to run with
`MK_PROBE_BLOCKS` (section 4 conventions); the probe checks the number of blocks actually run.

The probe build writes extra buffers, so its timing differs from the production build, and a race may vanish under the probe. So the probe only localizes; the production build's L1 and
hollow remain the verdict. When L1 fails but the probe passes everything, it reports "appears only in the production build, suspected race".

### 5.5 Hangs

All waits in `mk_runtime` have a deadline; on timeout a site is recorded in the error word and the other ranks are told to stop (`sites` and
`peer_regions` in `stage_io.py`). By convention each port's wait uses its own site; after reading back the error word, the probe and gate translate it into
"which stage on which rank is waiting on which port". An outer wall-clock timeout is added on top; on timeout only the process groups it launched itself are killed.

Implementation: all waits in one launch share a single deadline, so the first one recorded in the error word may be a downstream waiter (W6: dropping the publish of `qk_rope.q_rot`,
the word recorded `o_proj_ar` waiting on `attn`). So after a timeout the probe build also reports `probe.note(unpublished=sites.unpublished(ports, g._read_u64,
g.launches()))` (tiles whose mailbox tag after the launch is not this launch's epoch); the probe judges the producer of the most upstream unpublished port to be the hung stage,
with the error word translation appended.

## 6. Verdict: `fuse_gate check --phase direct`

Add `direct` to `PHASES`. Differences from `fuse`:

| Check | fuse | direct |
|---|---|---|
| oracle (pinned files byte-identical, no extra .py) | yes | yes |
| shape: `mk_stages.py` defines RUN, `mk_<kind>.py` imports every `stage_<id>` | required | only requires each stage to have a `stage_<id>` function (section 4 conventions); shared-runtime check same as fuse |
| static (stage_gate rules) | yes | yes |
| L1 full unittest | yes | yes |
| hollow (hollowed-out kernel must FAIL) | yes | yes |
| census (exactly one kernel per replay after the harness's own per-call ops, no native kernels; see below) | yes | yes |
| L0 (each stage task re-run with the fused source) | required | not done (no per-stage entry point) |
| probe local reference, single-step + multi-step (5.2, 5.3) | — | required; the first stage exceeding tol and the category go into problems |
| probe with different block counts and re-runs (5.4) | — | required; handoff / race failures go into problems |
| ISA resources (scratch = 0, VGPR / LDS budget) | via stage_gate | checks the ISA of `mk_<kind>` directly |
| `template_drift` (whether template-matched stages match the fill output) | — | recorded only, no verdict |

install and walkback are unchanged: install only accepts a fully passing gate; Optimize's walkback uses `--phase optimize`, as today.

KV layout (R5): `prepare --direct` writes `kernel_src/mk_kv_layout.json` just like `fuse`, so the candidate legs of L1 / hollow / census / probe
get a cache in the contract layout (`kv_strides`, block outermost), while the native leg still uses the task's replay layout (lite prefix = engine core layout).
On layers like ROCM_ATTN, which select the kernel by stride and whose engine layout has K/V outermost (Qwen3), a kernel addressing by contract constants reads the wrong data without this file
(measured error on the order of 1e3). See section 3 of `fuse.md`. Lite-prefix tasks have no `layer_weights/*.pt` (weights come from the
checkpoint); every direct / probe / extract path that uses the layer task has the harness build the weights live (`prefix_live.weights_for`) and does not read these files.

Implementation details: execution order oracle → shape → static (CPU; stop if one fails) → L1 (with `FLYDSL_DUMP_IR`; resources are read from this run's ISA, limits
VGPR 512, LDS 64 KiB, scratch 0; `--quick` / `--static-only` skip the resource check) → if L1 fails, run only the probe to localize, then stop → hollow →
census → probe. `category` is the first that matches: oracle, compile (shape / static), the probe's category, on L1 failure
error_accumulation / handoff_race ("appears only in the production build" when the probe passes everything), resources, census, hollow.

Census and the harness's own ops: the pinned harness (`cases_sglang.LayerEnv.forward`) launches kernels of its own
inside every captured call, around the layer: the per-forward `zero_allocator` fill, the `prev_topk_indices` position
mapping (`lcs.positions_to_topk`), its snapshot and the shared-top-k-unchanged check (`branch * (1 + changed)`). For
GLM-5.3 moe_shared that is 17 kernels per replay at width 1 and 41 at width 4, so the raw count could never be 1. Each
census rank therefore runs, after its layer windows, a harness phase: per timing case the same `cases.call` with
`cases._C.env.layer` swapped (at run time, by fuse_gate; no task file changes) for `fuse_gate._HarnessStub`, which
learns the layer's output once (eager) and then returns it without any tensor work (a passthrough top-k as this call's
own input object), captured and replayed between two more sentinels. Its window is exactly the harness's own per-call
multiset H. `judge_census` subtracts, per rank and case, the native leg's H (exact names and counts; the candidate
leg's must be equal) from both legs: the candidate's remainder must be exactly one kernel, not named like an op of H
and not in the native leg's remainder. A candidate lacking a harness op (different forward signature or output dtype /
layout), a missing, failed or uncaptured harness phase, a window whose replay raised, or counts that are not whole per
replay are problems. A layer env without harness ops (vLLM) has H empty and gets the old verdicts; so does a task whose
`cases.py` has no `_C.env` / `env` on any rank (a hand-written `cases.py`): its harness windows are marked `absent`, H
is taken as empty (nothing subtracted: the rule without the harness phase, the stricter one; gate.json `census`
`harness_absent`); an env on some ranks only is a problem. H comes from the native leg (no candidate code runs there);
requiring the candidate leg's H to be equal also catches a candidate that patches harness code to drop a harness op X
(for good) and launches its own X. The cost: the harness's ops read the layer's output, and PyTorch picks elementwise
kernel variants by dtype / stride / alignment, so a candidate whose output has another layout than the native layer's
(e.g. a strided view into a workspace) fails ("differ between the legs" / "lacks the harness's own op") even with one
kernel: return the native output's dtype and a contiguous layout. Tamper checks (each a problem): the candidate leg
rebinding what the harness's ops resolve through -- a fingerprint (module, qualname, code location and bytes) of every
callable of `torch.Tensor` / `TensorBase` / `torch` / `torch.nn.functional`, of the vendored harness modules (the env's
module and the modules beside it: `lcs.positions_to_topk`, ...) and of the env class, taken after setup and after the
census, compared with the native rank's (`surface_diff`: harness modules / env class / Tensor methods at setup, any
run-time rebind); a layer output that is a tensor subclass, or torch function / dispatch modes left pushed when the
layer returns, where the native layer has none. Not detectable (residual hole): a patch that the candidate's forward
installs and that removes itself again before the census ends (a one-shot operator override that skips harness op X
during the real forward only and launches its own X): the stub never arms it and both snapshots see the original.
`stage_gate`'s static rules do not close it either (they forbid `import cases` / `mp_harness` / `layer_capture` /
`importlib` / `torch._C`, not a `setattr` on `torch.Tensor` or `sys.modules["cases_sglang"]`); attributing kernels
to the layer by in-graph markers would be the fix. census.json `harness` holds the harness windows (each candidate
rank's `surface_diff`); `census_out/census_judged.json` the multisets; gate.json `census` a summary.

### 6.1 Speed refines (user decision 2026-11-26)

The direct gate judges correctness only, so a kernel slower than native passed and was installed (SGLang MiMo full_moe: 0.89x in one
of three runs). When the passing gate's speedup is below `direct_speed_target` (default 1.0x native), the same `fusion_engineer`
PHASE=direct gets up to `direct_speed_refines` (default 3) speed rounds in the same workspace (`roles/fusion_engineer.md` "Speed round":
`SPEED_ROUND`, `SPEED_TARGET`, `BEST_SPEEDUP`, `BEST_GATE`, `LAST_SPEED_ROUND`; `DIRECT_MINUTES` = `direct_speed_minutes`). This is not
Optimize: no kernel_lane, no candidate floor, the full direct gate (L1, resources, census, hollow, probe) after every round.

- `fuse_gate.py keep` commits the gated `kernel_src/` (checked against the gate's `kernel_src_sha`) as the best.
- A round whose gate passes faster than the best becomes the best (`gate_speed<n>.json`); a round that fails, is not faster, or whose
  author returns no fused kernel is reverted with `keep --restore <best commit>` (checked against the best gate's sha), so install
  always gets a tree its gate checked. A restore that fails after a failing round ends the layer `direct_failed`.
- The rounds stop at the target or after `direct_speed_refines`; the best gate is installed and is the seed Optimize starts from.
  `direct.speed` in the result records `start_speedup`, `final_speedup`, `kept_round` and every round.

## 7. Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `route` | `direct` | `direct` = this doc (default; vLLM and SGLang); `stages` = the stage-by-stage flow. Without `route`, `stop_after=stageauthor` takes `stages`. (In JS) |
| `direct_minutes` | 120 | Time budget for one layer_author call (D3 cutoff) |
| `direct_fixes` | 2 | Number of times a failing gate is handed back to layer_author (no_verdict does not count). After a gate of category `contract` the fix turn still runs; when it leaves `kernel_src` as that gate saw it (same `kernel_src_sha`), the kernel is not gated again and the run ends `direct_failed` with `contract_problem: true` and the turn's notes (`contract_notes`), without the `direct_fallback=stages` fallback (not in `mode=requalify`) |
| `direct_speed_refines` | 3 | Speed rounds for a kernel that passed the gate below `direct_speed_target` (section 6.1); 0 = off |
| `direct_speed_target` | 1.0 | Gate speedup (x native) under which the speed rounds run |
| `direct_speed_minutes` | 60 | Time budget of one speed round |
| `direct_fallback` | `none` (implemented) | hybrid: `stages` = stages failing the probe go to StageAuthor, then Fuse; `none` = `direct_failed`. Both implemented; JS default is `none` (hybrid is opt-in) |
| `direct_resume` | `false` (added during implementation) | No prepare and no initial author call; directly gate the workspace already in FUSE_DIR (resume after interruption; the §11.6 fallback validation also uses it to plant a known-failing kernel). Before the first gate, `git status` of the workspace is read (an agent-run read-only command, label `resume_tree:`): uncommitted changes an interrupted run left are gated as they are, never reverted or stashed, and are named in the log, in `direct.resume_dirty` and, when that first gate fails, in the first fix turn's `GATE_FEEDBACK`. A workspace that is not a git repo, or a failed read, reports nothing |
| `probe_steps` | 4 | Number of steps for multi-step in section 5.3 |
| `probe_repeats` | 3 | Re-runs per configuration in section 5.4 |
| `mode` | `author` | `requalify` (fw_port D, `docs/requalify.md`): re-gate an installed kernel (`old_kernel_src`, `old_task_dir`, `old_contract`: absolute paths) on this task refrozen on a new framework image: `requalify.py precheck`, the old Contract copied and re-checked, the old kernel as the seed gated before any author turn, `direct_fixes` repair turns from it; status `requalified` / `repaired` / `requalify_failed`. route=direct, start_from=contract, direct_fallback=none; no speed refines, no Optimize |

Resuming uses the same `task_dir` (EVAL_DIR is always two levels above it; `args.eval_dir` need not be passed); `start_from` / `stop_after` take
`contract | stageauthor | fuse | optimize`. Under route=direct, `start_from=stageauthor` (or `fuse`) means "reuse Contract and
start from direct"; no new `start_from` value is needed. `start_from=optimize` uses the whole-layer kernel already installed in the layer task as the seed; the seed's
install record is in `<eval_dir>/direct/<kind>/`. `stop_after=fuse` stops after install as usual; `stop_after=stageauthor` is an error
under route=direct. Under route=direct, `stage_budget` only affects fallback StageAuthor.

Contract could skip a step: route=direct does not need the smoke of stage task directories (the stage_scaffold smoke in `contract_stage.py finish`
is for kernel_lane). Not skipped for now; decide after the first measurement shows how much time it takes. Fallback to StageAuthor still needs these task directories.

### 7.1 Nested (`mode=layer`)

`kernel_workflow.js mode=layer` and `e2e_workflow.js mode=layer` run `layer_author.js` one level down with `nested: true`
(`layer/README.md` section 2). That is this doc's route with these limits:

- `route=direct` only and `direct_fallback=none`: hybrid hands failing stages to StageAuthor, i.e. `kernel_lane`, a second nesting level.
  A direct kernel that still fails after `direct_fixes` ends `direct_failed` (e2e then falls back to native).
- The speed refines of section 6.1 run unchanged (`direct_speed_refines` 3, `direct_speed_target` 1.0, `direct_speed_minutes` 60; passed
  explicitly by `layerModeArgs`): each round is fully gated and the fastest passing kernel is installed.
- No Optimize: `budget` is fixed to 0 (a value > 0 is an error); `start_from` / `stop_after` cannot be `stageauthor` or `optimize`;
  `stage_ids` is refused. KF optimizes later with a top-level `layer_author.js` (`start_from=optimize`, `budget=N`) on the same task.
- `direct_resume`, `direct_fixes`, `direct_minutes`, `probe_*`, `fit_params*`, `mode=requalify` (`layer_mode=requalify`) and
  `start_from=fuse` / `stop_after=contract|fuse` work as at top level.
- The run report (`geak_report.py`) is the caller's (from the returned `llm_timeline`); `final_report.md` is still written.

## 8. Debugging: failure categories and GATE_FEEDBACK

GATE_FEEDBACK gives the category first, then the evidence, then the suggested first step; fix rounds work by category rather than re-reading the whole layer from scratch.

| Category | Criterion | Evidence | Suggested first step |
|---|---|---|---|
| compile / import | Build or import fails | Error and file/line | Fix this first; re-run prepare if the runtime is not the shared version |
| resources | scratch ≠ 0 or VGPR / LDS over budget | Per-function usage from `isa_resources.py` | Find the stage with the largest usage, check the resource notes in its template's `template.md`, or shrink the tile |
| hang | Deadline timeout or wall-clock timeout | rank, stage and port translated from the error word (5.5) | Check whether the publisher of that port publishes under every block count |
| stage numerics | Local reference exceeds tol under every block count (5.2) | First failing stage, location of the largest error | Look only at this stage; check it against the numerics rules in its `AUTHORING.md` and the backend tables |
| handoff / race | Wrong only with multiple blocks, or re-runs differ and exceed tol, or wrong only in the production build (5.4; re-runs that differ but all stay within tol are recorded as a `nondeterministic` warning) | Results for each block count and each re-run | Check the waits on this stage's input ports and the upstream publish order |
| state write | In multi-step, local exceeds tol from some step on, or a state-write port differs from the reference (5.3) | Failing step, stage, slot | Check where and when the state is written |
| error accumulation | Local all within tol, chain grows step by step, L1 exceeds layer_tol (5.3) | Per-step chain error, the stage contributing most | Change the numerics convention to the deployed path per the backend tables; not something the agent can close on its own, report to the user |
| census | Launch count is not 1 after subtracting the harness's own per-call ops, a native kernel is called, or the harness phase is missing / differs between the legs | rocprof counts; gate.json `census` (per case: harness ops, candidate remainder), `census_out/census_judged.json` | Remove intermediate multi-launch (section 12); keep the native forward signature and output dtype / layout |
| hollow | Still passes after hollowing out | Hollowed-out location | The tests do not cover this part; report to the user, do not change the tests |
| oracle (added during implementation) | A pinned file was modified, or there is an extra .py outside kernel_src | The differing files | Restore pinned files; only change kernel_src |
| probe_ports (added during implementation) | The probe build did not export some port, or did not run with / report `MK_PROBE_BLOCKS` | Missing ports, actual block count | Export per section 5.1 (`probe.put` / `probe.note(blocks=)`) |
| contract (added during implementation) | A stage's reference cannot run on probe data (reads the captured boundary, etc.) | The reference's error | Stage boundary inconsistent with Contract: report, change Contract |

Keeping "error accumulation" separate from "stage numerics" is a direct lesson from task C: that fix round did find a real error in the stage write, but the remaining gap
came from the numerics convention and the source of layer_tol, which cannot be closed within Fuse and could only be reported.

## 9. Time budget (estimates, pending measurement)

| Segment | route=stages (task C) | route=direct (target) |
|---|---|---|
| Freeze + Contract | 2.5–4 h | same |
| StageAuthor | ~6.5 h | — |
| Write whole layer (D1–D3) | — | 1.5–2.5 h (shorter the more stages match templates) |
| gate (L1, hollow, census, probe single-step + multi-step + block counts) | Fuse gate (~1 h, failed) | ~40–60 min, plus one more per fix round |
| Total (after Contract) | 7.5 h+, nothing delivered | ≤ 3 h |

Measured (2026-11-15, v3, MiMo full_moe, TP4, GPU 4–7; `<dev>/direct_dev_v3/E1/METRICS.md`, `E2/COMPARE.md`):

| Segment | route=stages (`mk_fast` e2e #2, v1, 2026-11-14) | route=direct (E1) |
|---|---|---|
| StageAuthor (+ stage calibration at the time) / write whole layer (D1–D3) | 5 h 14 min + 25 min | 1 h 31 min (D1 took 8.5 min) |
| Fuse / gate + install | 37 min | 6.5 min (gate 347 s: L1 56 s, hollow 42 s, census 101 s, probe 147 s) |
| Total (after Contract until install) | 6 h 23 min | 1 h 44 min |
| gate seed speed | 0.0127× (0.0087× re-measured with the v3 harness) | 1.084× |

The two sides are not a controlled comparison (v1 / v3 templates, 7- / 8-stage Contracts, `stage_budget=0`, different agent models); see `E2/COMPARE.md`.
The totals include an optional segment absent from the port (6.5 / 4.0 min).

Measured (2026-11-19, v3, DeepSeek-V4-Flash, TP4, GPU 4–7, route=direct, `direct_minutes=240`; attn has no template and was written by the author
itself; `<dev>/dsv4_direct_v3/REPORT.md`):

| kind | Whole-layer speedup (ctx 1k / 20k / 131k, geomean) | launch | author (D1) | gate | Result |
|---|---|---|---|---|---|
| swa_hashmoe | 3.05 / 3.09 / 3.07, **3.07×** | 1 (native 52) | 89 min (D1 22.5 min) | 478 s, 0 fix rounds | install |
| csa_hashmoe | 2.18 / 1.87 / 1.69, **1.90×** | 1 (native 91) | 195 min (D1 85.5 min) | 655 s, 0 fix rounds | install |
| hca_moe | 2.35 / 2.32 / 2.19, **2.29×** | 1 (native 54) | 146 min (D1 54 min) | 484 s, 0 fix rounds | install |
| csa_moe | — (author's unfinished version 0.45×) | — | ~146 min (never reached D1) | no gate | direct_failed: all L1 values passed, but 2 of 767 sequence checks, byte-exact KV write comparisons, were each off by 1 byte (SWA, compressed record); the author could not reproduce the summation order of the native fp32 GEMM |

## 10. Risks

| Risk | Consequence | Mitigation |
|---|---|---|
| One agent's context cannot hold the whole layer (7 stages + runtime + adapter) | Drifts from the contract midway | Milestones + commits; inputs are given as indexes only (`STAGE_TASKS/*/AUTHORING.md`), read on demand; template-matched stages are pre-filled; fix rounds start from the last commit |
| Whole-layer errors are hard to localize | Fix rounds are guesswork | The probe's local reference gives the first failing stage; section 8 gives the category |
| Tiny upstream differences amplified downstream (softmax, top-k) | Localized to the wrong stage | Verdict uses the local reference (5.2) |
| Missing state write | Single step all correct, multi-step wrong | State writes registered as ports, multi-step probe (5.3) |
| Numerics convention differs from the deployed path, error accumulates through state | L1 exceeds layer_tol, fix rounds cannot close it | Write numerics per the backend tables; section 8 lists "error accumulation" separately, reported directly |
| Probe build changes timing, race disappears | Probe passes everything but L1 fails | The production build is still the verdict; block counts and re-runs (5.4) |
| Hang | Gate has no verdict | One deadline site per port (5.5); outer wall-clock timeout |
| D1 too slow, not enough time for D3 | Slow seed | D3 tackles the largest stage first per the timeline; seed speed was never a Fuse bar anyway, Optimize continues from there |
| Agent produces no output for a long time and is judged stalled | Call interrupted | Existing `agent_stall_ms`; run long commands in the background with bounded polling |
| Structure worse than route=stages (no per-stage block count calibration) | Slow seed | The probe build also records per-stage time (reusing the events from `stage_timeline.md`); the agent tunes it in D3 |
| Agent breaks a template | Already-validated parts lose their guarantee | `template_drift` recorded; the probe's local reference covers template stages as well |
| Complex fallback path | Implementation cost | First version implements only `direct_fallback=none`; `stages` fallback deferred to step two (section 12) |

## 11. How to validate

1. CPU: unit tests for the `fuse_gate --phase direct` check table (reusing `test_fuse_gate`'s fake harness); `stage_probe` with a three-stage
   toy layer (one with routing selection, one writing state), covering: local and chain references, "first failing stage", errors on missing ports, multi-step,
   category verdicts; JS tests covering the route branch, fix rounds and fallback.
2. **Validating the probe itself: inject known errors**. Inject them one at a time into a whole-layer kernel that already passes, and require the probe to report the correct stage and category:
   | Injection | Expected |
   |---|---|
   | Add an out-of-tol perturbation to a stage's output | That stage, stage numerics |
   | Add an in-tol perturbation upstream that makes downstream top-k pick a different expert | No error (local reference); the chain report shows the difference |
   | Remove the KV cache write | attn, state write (multi-step) |
   | Remove the wait on a port | That stage, handoff / race (multiple blocks or re-runs) |
   | Remove the publish of a port | That stage, hang (site translated correctly) |
3. GPU, on the same EVAL_DIR / layer task (the implementation used `<dev>/direct_dev_v3/eval_direct_mimo`: a copy of `<dev>/eval_mkfast_e2e2_mimo`
   with the layer task's kernel_src restored to pre-install, the vendored harness synced to v3, and Contract re-run with v3), full_moe, TP4, decode width 1,
   GPU 4–7:
   `task_dir=<that EVAL_DIR>/layers/<task> route=direct start_from=stageauthor stop_after=fuse`. Record: wall clock from after Contract to install, gate seed speed,
   launch count, number of fix rounds, occurrences of each category, whether the probe ever caught a real error, number of template-matched stages and `template_drift`.
4. Compare with task C / the contemporaneous stages baseline: wall clock, seed speed, number of gate no_verdicts, whether it gets stuck on the same "error accumulation".
   The default `route` was changed to `direct` by the user decision of 2026-11-26 (section 0).
5. Run again on a second kind (swa_moe); once a second model is available, run stages / direct / hybrid once each on it.
6. hybrid: deliberately make one stage fail in direct, and confirm that after fallback to StageAuthor, Fuse succeeds.

## 12. Implementation checklist (~~start coding only after the section 0 bar is met~~ the user has decided to implement)

### 0. Prerequisites on the stages side (not part of this doc's implementation, but a precondition for starting)

See the checklist in section 0; tracked in `<dev>/template_dev/TEMPLATE_TODO.md`.

### 1. route=direct, no fallback (after the section 0 bar is passed)

- [x] `scripts/stage_probe.py` + `tests/test_stage_probe.py`: local / chain references, multi-step, block counts and re-runs, category verdicts (three-stage toy layer)
- [x] `runtime/mk_runtime`: the one-deadline-site-per-port convention, and the site → (stage, port) translation table (`sites.py`:
      one site per handoff value, listing all consumers when there are several; `probe.py` is the probe build's output path)
- [x] `fuse_gate.py`: add `direct` to `PHASES`; shape / L0 branch per section 6; probe, ISA resources, `template_drift`; unit tests
- [x] `fuse_gate.py prepare`: template-matched stages pre-written into `kernel_src` with `stage_templates.py fill`, plus `TEMPLATE_FILLS`
- [x] `roles/fusion_engineer.md`: PHASE=direct section (inputs, section 4 conventions, milestones, self-check commands, probe build conventions, section 8 categories)
- [x] JS (ported `layer_author.js`): `route`, `direct_minutes`, `direct_fixes`, `probe_steps`, `probe_repeats` parameters;
      after Contract go through `directInCopy` (reusing `fuseInCopy`'s prepare / fix loop / install,
      with different role inputs and gate phase); `whenToUse` updated; JS tests; default `route` `direct` since 2026-11-26 (section 0)
- [x] Parameter docs: the parameters in section 7
- [x] Injection validation from section 11 item 2 (`<dev>/direct_dev_v3/W6/REPORT_W6.md`: all 5 rows hit on the stages seed; re-run on the E1 seed)
- [x] GPU validation (section 11 items 3 and 4) (E1 PASS: 1 h 44 min, 1.084×; E2 comparison; W7: on the stages seed every `--phase direct` check reached a verdict)
- [x] The fuse workspace runtime must be the shared runtime (`shape_problems` in `fuse_gate.py`)

### 2. hybrid (after the first direct step passes)

- [x] `direct_fallback=stages`: probe failure list → StageAuthor (`stage_ids`); the other stages are extracted from the whole-layer kernel's `stage_<id>`
      functions as already-passing stages (`fuse_gate.py extract` + each extracted stage passes `stage_gate`; JS `directFallback`;
      `test_fuse_gate` / JS tests)
- [x] hybrid validation from section 11 item 6 (`<dev>/direct_dev_v3/H1/METRICS.md`: post_norm deliberately broken in the E1 kernel → probe localizes it → 6 stages reused, post_norm and the non-extractable experts_ar go to StageAuthor → Fuse gate PASS (L0 8/8), 3 h 09 min)
- [ ] Based on measurements, decide whether to skip Contract's stage smoke under route=direct (in E1, Contract had completed in an earlier run, so the stage smoke is not in
      E1's wall clock; the Contract re-run took 17:35–19:01, 1 h 26 min in total, of which smoke was one segment, not timed separately)
- [ ] Based on measurements, turn the route table in section 2.1 into rules (the default is `direct` since 2026-11-26)

## 12.5 One kernel for plain decode and MTP verify (target_verify; D2, 2026-12-08)

A layer frozen twice -- a plain decode task (width 1, `num_speculative_tokens` 0) and a `target_verify` task (MTP,
`--spec-k k`, q = k + 1 tokens per request; `e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut/references/layer-ut.md`, freeze_layer `--spec-k`) -- can be
served by ONE kernel_src gated on both tasks. What that needs, and what the tooling does:

- **Kernel** (GLM-5.3-Flash kda_moe is the worked example): builds keyed `(width, q_len)` -- `(1, 1)` decode,
  `(R * q, q)` verify for the frozen request counts R; every token-wise stage (mHC, projections, router, shared /
  routed experts, o_proj, both all-reduces) runs on all T = R * q rows; the KDA conv / delta rule per request:
  conv window at offset `num_accepted - 1` of the `(3 + k)`-row conv state, written back in place
  (`[old[a .. a+1], x_0 .. x_{q-1}]`), recurrent state read from slot `idx[r, a - 1]`, the state after token t stored
  to slot `idx[r, t]`, rows whose read slot is <= 0 write nothing. `num_accepted_tokens`,
  `spec_state_indices_tensor` (row stride from the tensor) and `spec_query_start_loc` are read **on the device**
  (a CUDA-graph replay with rewritten metadata is correct). The page layout moves with k: the recurrent state starts
  at `(3 + k) * conv_dim * 2` bytes. Stage scratch with zero-left counters / epoch flags at width-dependent offsets
  needs one region per build (two builds must never share them). The `linear` template's split-K partial layout
  is now taken at the call's width (it used the fill's WIDTH: any other width overlapped the tiles and the
  arrival counters).
- **Adapter**: plain decode only when the deployment has no speculative decoding (`num_spec == 0`: in a spec
  deployment every decode row is a spec row); verify only for a pure uniform verify step (`num_spec_decodes * q ==
  num_spec_decode_tokens == tokens`, no prefill / non-spec rows, the frozen k and request counts); everything else
  (varlen spec rows, mixed spec + prefill, another k or width) is `super().forward`.
- **Guard** (`mk_runtime.guard`): `mk_guard.json` `variants` -- more deployment layouts `{name, tensors,
  spec_decode}`; `admit` runs the kernel when the top-level spec or one variant holds (`variant_problems`; the
  decision records `variant`). `spec_decode.num_speculative_tokens` 0 = a plain decode layout (refuses a spec
  deployment even when its page pads to the same size). `fuse_gate.py guard-variants --kernel-src KS --task DT
  --task VT [--contract C]` writes it from the tasks' `guard_doc`s (top level = the first task) and refuses tasks
  that differ outside the layout keys. Not supported next to a Contract kv layout (`kv_strides`): a spec problem.
- **Guard in a real server (2026-12-09, from the GLM-5.3-Flash e2e A/B)** ([handback.md](handback.md) §4.1, "State
  page span" / "Backends"):
  - *State page*: the server pads the KDA state page (13415424 B, 14631936 B with MTP k = 3) past the kernel's span
    (conv + recurrent: 1085440 B / 1122304 B). The adapter's raw page view must be `[pages, 1, 1, SPAN]` int8 with the
    framework's page stride as stride(0) (`guard.state_page_view(self.self_attn.kv_cache, SPAN)`; SPAN =
    `conv_bytes(k + 1) + NH * HD * HD * 4`), never `[pages, 1, 1, page stride]`; the kernel takes the page stride at
    run time. `mk_guard.json` `span` (from `facts/kv.json` `state_layout`) lets the guard check span <= page stride
    plus the in-page layout of `self_attn.kv_cache` itself, so the adapter needs no layout check of its own (one
    that compares the same views is harmless). An `mk_guard.json` written before `span` admits only the unpadded
    page: regenerate it (`guard_retrofit --refresh-only guard.py [--state-layout FILE]`; a D2 kernel: every
    `--task` with its own `--state-layout`) before serving. A delivered adapter that builds the whole-page view must
    be changed too: its view of a padded page runs past the storage before the guard sees it.
  - *Backends*: the kernel bakes in the Triton fp8 fused-MoE expert layout of the freeze regime
    (`VLLM_ROCM_USE_AITER_MOE=0`); `mk_guard.json` `backends` records the experts' / linears' quant method and backend
    and the guard refuses (`backend`) under AITER MoE (in-place shuffled experts) instead of producing garbage. A
    spec without `backends` is not checked (`backend: undeclared` on the engagement line, a check / handback
    warning).
  - *Sorted top-k*: `MK_SORTED_MOE_TOPK` only changes the harness's native reference; `mk_guard.json`
    `moe_topk_order` then refuses an unsorted server router unless the adapter declares
    `MK_TOPK_ORDER_INDEPENDENT = True` (kda_moe: the kernel runs its own router and expert sum).
- **Contract**: the stage references must know the verify semantics. `ref_stages.py` reads the step's `spec_decode`
  (`q`, `num_accepted_tokens`) from the state cache record (`S.extra(r, i)`): `kda_conv` / `kda_rule` run per request
  (`kda_conv_verify`, `kda_rule_verify`: state ports `[R, 3 + k, conv]` / `[R, 16, 128, 128]` in, `[R, 3 + k, conv]`
  / `[R, q, 16, 128, 128]` out), `_kda_state` takes column 0 (conv) and column a - 1 (recurrent) of the request's q
  pre-write state columns. `check-refs` on the verify task: every check passes (self_attn 0.0069, LAYER 0.10).
  The layer tol of a verify task comes from `contract_stage.py calibrate --write --rerun-controls` on it like any
  task (the Freeze tol 0.02 is the baseline-noise tol, not a kernel tol).
- **Layer tol / compare**: a verify task frozen with `--spec-k` carries the Freeze baseline-noise tol (0.02) until the
  Contract's `calibrate --write --rerun-controls` runs on it (GLM-5.3 kda_moe: 0.4703 on the verify task, 0.2428 on the
  decode task). An mHC decoder layer (forward `positions, hidden_states, residual, post, comb`, four carried outputs)
  only gets a compare form with router near-tie handling since freeze_layer 9bf938eb (compare_spec fell through to
  None); without it, a native router near tie (GLM-5.3: 8th/9th biased score 3.6e-5 apart) fails every kernel on that
  draw -- re-freeze (`run --from scaffold`) tasks frozen before.
- **Probe numerics**: a state port written after each verify token can declare `"verify_compose": "tokens"` in its
  contract numerics: on a verify call its reference is `[R, q, ...]` and state column t (t + 1 sequential updates
  from the read state) is judged at (t + 1) x the single-token tol (`stage_probe.port_err`; the reported err is the
  worst column in single-token units). Column 0 keeps the single-token bound; a reference without the column axis
  gets no composition. The flag is a Contract change: it needs the user's sign-off like any other tol.
- **Probe** (`stage_probe.py`): verify calls record their `q` / `num_accepted` (`kv.spec_decode`) and the judged
  extra carries the CALL's accepted (a fresh / cached step's, not the source step's); a verify state window's q
  columns get their own logical span in the block table; a verify step's state columns are not "changed outside";
  a fresh verify step must change every state column; the empty-cache sequence (`_build_multi_verify`) is one
  `fresh_multi_kv` layout with `num_accepted` cycling (`cases_vllm.fresh_accepted`), positions t - 1 .. t + q - 2,
  so every step reads the state the kernel wrote before.

## 13. Open questions

- **Boundary of reference sources** is settled (`knowledge/reference_sources.json`): finished monokernels of other models are structural references only;
  finished kernels for the target model are never provided, and `reference_filter.py` filters them out by model name and class name. layer_author writes the whole layer and is treated as the `optimize`
  role (may use structural references).
- **Whether D1 may use multiple launches as an intermediate state.** Allowing it makes correctness easier first (one launch per stage), but census only accepts one launch,
  so the agent would have to merge before D2. Leaning toward allowing it, requiring only that the delivered commit is one launch.
- **Whether the probe build's extra buffers count toward the memory gate.** They are only allocated in the probe build, so leaning toward not counting them, but confirm the production build does not have them.
- **layer_tol lacks an empty-cache-start control** (1.1 item 3): belongs to Freeze (kernel-ut's `references/layer-ut.md`), not changed by this doc;
  until it is added, "error accumulation" failures can only be reported. **This is part of the stages stability bar.**
- **Probe for multi-cache layers** (SD F2): no row-by-row `kv_ref` comparison (write correctness judged by L1's `kv_write_cases`); compressed caches are not checked for
  "current slot written"; in empty-cache-start steps, non-KV extras such as the index set given to the reference are still from the captured step (used only as the top-k tie reference,
  `ref_stage_lib.topk_ties`).
- **Which stage tol the probe uses**: the local reference's inputs are the kernel's values rather than the reference chain's, the same condition as stage_gate, so for now
  the per-stage tol in `stages.json` is reused; whether to loosen per step in multi-step depends on the section 11 measurements. Measured: on E1 and the stages seed, single-step, pre-filled-cache
  multi-step and empty-cache multi-step (4 steps each) were all within the per-stage tol, with no sign that per-step loosening is needed.
- **Requirement that re-runs be bit-identical** (5.4): E1 measured that the atomic accumulation in the `moe_experts` template makes outputs differ run to run within tol; the implementation was changed to "record
  in-tol nondeterminism as a finding, not a race". If templates could declare whether they are deterministic (e.g. in `params.py`), the probe could
  restore the strict verdict for stages declared deterministic.
- **Whether D1 may use multiple launches as an intermediate state**: the E1 author did not use an intermediate state and wrote a single-launch kernel directly,
  reaching D1 in 8.5 minutes.
- **The probe build's extra buffers**: E1's probe build only read back the handoff buffers in the adapter, with no extra allocation.
- **`REFERENCE_SOURCES`**: `reference_sources.json` has no `fusion_engineer` role; the implementation uses `--role optimize` (stage author sources plus finished monokernels of other models).
- **Default `route`**: `direct` since the user decision of 2026-11-26 (section 0); hybrid stays opt-in.
