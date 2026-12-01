# Fusion UT contract

Read by the UT agent of a fusion region (a kernel candidate naming a region of the run's fusion profile): the
kernel-ut skill on AgentX (`kernel_extractor` PHASE=prepare), else `kernel_extractor` PHASE=extract (Milestone
loop, or HeadKernel for a region on a head's kernel). The task exists so the region can be REPLACED by fewer
(usually one) launches: `kernel_lane.js` optimizes it and the e2e integrator rebinds the seam (`candidate_bind`)
on the live server.

## FUSION UT CONTRACT

The UT must not pin the current kernel structure:

1. `kernel_src/` holds an editable copy of the seam callable (the host function launching the region) and its
   kernels; the case runner and timer call that seam from kernel_src with the recorded inputs, never the member
   kernels, so a candidate may change launch count, grid/split and intermediates.
2. Correctness compares only the region's outputs at the seam boundary (and declared in-place mutations) with the
   frozen live baseline; intermediates are not checked.
3. Proof that every member kernel fires is required for the BASELINE leg only; the candidate leg only proves the
   kernel_src seam implementation ran.
4. The negative control mutates the OUTPUT of the kernel_src seam implementation, so it still triggers after the
   members are fused away.
5. Time one call of the whole seam per case, launch overhead included.
6. Cases cover EVERY phase in which the live server calls the seam (prefill / extend chunks of every served width,
   decode, target verify, draft) with served shapes and weights, not only the phase the region was found in. Find
   them from the digest's step kinds and the source; check against the served distribution (`WORKLOAD_SUMMARY` /
   `PROFILE_WORKLOAD_JSON`, else the baseline server log, and the region's phases / m_range); add every weighted
   served shape missing; weight each case by its served share.
7. `candidate_bind` is replayed verbatim on the live server, so it binds the LIVE seam: `meta.target_callable` and
   the rebind target are what the server calls, usually e.g. `sglang.srt.models.<model>:<Layer>.forward`
   (`"kind": "rebind", "target": "<module>:<Class>.<attr>"`). Never bind a stand-in/dispatch module you wrote
   (`kernel_src/`, `baseline_overlay/`) or a module the server never imports (the packer refuses it). No Python
   seam at the live call site: return editable:false with notes "no_rebind_seam".
8. Cases call the seam with the objects the live server passes (the real layer instance, real
   attention/forward-batch/backend-metadata objects, built by or captured from live code), never stand-ins with
   attributes the live objects lack.
9. A negative control restores `kernel_src/` to its bytes just before the control (snapshot first), never to
   `baseline_ref/` (in a lane `kernel_src/` is the CANDIDATE). Run the timing gate on the restored candidate (or
   before the controls) and record the sha256 of the timed `kernel_src/` in `run/ut_result.json`.
10. Hold the candidate to the served process's MEMORY HEADROOM (after the KV pool and CUDA graphs; extra buffers
    such as pipelined send/recv, split-K workspaces, symmetric / IPC buffers starve the KV pool or abort the first
    large prefill). Compute the budget with `python3 <MEM_BUDGET_SCRIPT> --log <BASELINE_LOG> --out
    run/mem_budget.json` (default 5% of the smallest per-rank headroom after start-up; `OPERATOR_CONSTRAINTS` may
    set another share) and record `max_extra_mem_mb` as `meta.acceptance.max_extra_mem_mb`. The UT measures, per
    case, each leg's FIRST call in a fresh process (torch-allocator peak and device free-memory drop) and fails when
    the candidate's extra over baseline exceeds the budget: a single-GPU `unittest.py` passes
    `harness_lib.measure_legs(...)`' `per_case` (with `extra_mem_mb`) to `harness_lib.memory_gate(per_case, meta)`
    and exits 1 on `FAIL`; a multi-rank UT runs `mp_harness.py --max-extra-mem-mb <budget>` (gates every rank).
    Both print `GEAK_EXTRA_MEM_MB=...` and `MEMORY: PASS|FAIL`. The largest-width prefill case must be timed.

Record `"fusion_contract": true` in meta.json.

## The unified task dir (L1–L4 share it)

One GEAK task dir per region, whatever the level or implementer, with these additions (an L3 MegaKernel adds the
multi-rank part below):

- **`meta.json`** additions:
  - `fusion_contract: true`, `level` (`L1` / `L2` / `L3`), `mega` (`true` only for an L3 MegaKernel);
  - `analysis`: `"analysis.json"`;
  - `cases`: per served case `{"sig", "step_type", "width", "context", "weight"}` (step_type prefill_chunk / decode
    / target_verify / draft; weight = served share), same signatures as the timing cases;
  - `regime.speculative`: `{"algorithm", "num_draft_tokens"}` from the server flags, `null` without speculation;
  - `acceptance`: `{"min_speedup", "exact_outputs", "noise_bound", "max_extra_mem_mb"}` — lowest weighted speedup a
    hand-back must reach (1.0 unless `OPERATOR_CONSTRAINTS` says otherwise), outputs that must match bit for bit
    (in-place writes such as a KV-cache slot; `[]` if none), baseline self-noise (`run/self_noise.json`), and the
    rule-10 budget (`run/mem_budget.json`).
- **`analysis.json`**: the region's analysis entry from `FUSION_ANALYSIS` (or the `FUSION_SCOPE` entry's
  `analysis`), copied, not re-derived.
- **`controls/`**: each control is `controls/<name>/` holding files that replace their namesakes in `kernel_src/`;
  `controls/controls.json` lists `{"<name>": {"what": "...", "must_fail": ["eager", ...]}}`. At least
  `perturb_output` (seam output scaled by `1 + 4·tol`). Run each with the task's own `unittest.py` on a copy whose
  `kernel_src/` files are replaced: each must exit 1 (correctness FAIL; build/import errors do not count). Record in
  `run/controls_result.json`; point the source-delivery `negative_control_ref` at it.
- **`selfcheck.json`** (every level), summarized from `run/ut_result.json`, `run/self_noise.json`,
  `run/controls_result.json`:
  `{"stock_passes": true, "max_err_over_tol": <unchanged kernel_src/ max err ÷ tol, must be ≤ 0.1>,
  "stock_speedup": <weighted speedup of unchanged kernel_src/, must be in 0.90–1.10>,
  "controls": {"<name>": "fail" | "pass", ...} (every `must_fail` control "fail"), "memory": "PASS" (unchanged
  kernel_src/ extra ≈ 0), "ok": true, "evidence": [<run/ files>]}`. A task whose self-check is not `ok` is not
  delivered.

## L3 MegaKernel (`mega: true`)

The seam spans ranks (a heavy expert/GEMM or attention stage with its dispatch, combine or communication). Same
task dir, plus:

- **`meta.json`**: `level: "L3"`, `mega: true`, `tp`, `ep` (the deployment's), `required_gpu_count` (TP or EP size
  of the seam's group, from the region), `comm` (collectives inside the seam), plus the fields above.
- **Multi-rank harness**: `unittest.py` runs every case on `required_gpu_count` ranks via GEAK's
  `scripts/mp_harness.py` (copied unchanged beside `harness_lib.py`): one process per rank, bounded process-group
  init, same cases module on both legs, seam outputs only (max error over ranks), timing reduced to the slowest
  rank. Same protocol lines: `CORRECTNESS: PASS|FAIL` (per rank), `case <sig>: ...`, `GEAK_GEOMEAN_SPEEDUP` /
  `GEAK_WEIGHTED_SPEEDUP`. Use only the `GPU_GROUP` cards (`REQUIRED_GPU_COUNT`).
- **`weights/`**: `weights/rank<r>/` holds the tensors the framework uses after loading, including those outside
  the module tree (re-ordered experts, scales, routing tables); load them, never re-derive at test time.
- **`reference_io/`**: `reference_io/rank<r>/` holds seam inputs/outputs of every case captured from the ONLINE
  server (a capture hook on the live seam, every rank of one step) — the Mega-only exception to frozen-baseline
  outputs from generated inputs. Note the capture in `run/`.
- **`controls/`**: besides `perturb_output`, at least `single_rank_deviation` (one rank off by 4·tol),
  `missing_communication` (skips a collective, returns its local result), `stale_output` (returns the previous
  step's output or an unwritten buffer). Each must FAIL on the rank(s) it breaks.
- **Hand-back**: `support.json` adds `required_gpu_count`; `init.py` prepares every rank (symmetric-memory / IPC
  registration, JIT of every width) before the KV cache is sized.
- **Delivery**: a passing MegaKernel UT goes in the manifest's `tasks` with `gpu_group` (its `GPU_GROUP`) in
  `run/requested_kernel.json`. Never `deferred_tasks` for needing several GPUs; only a failing UT goes in
  `failed_tasks` / `deferred_tasks`, with its blocker.

## The hand-back the UT is accepted against

One directory (`scripts/fusion_handback.py`): `kernel_src/` (the only change), `support.json` (`phases`, `m_range`
or `widths`, `dtypes`, `refusals`: where it engages / falls back; `required_gpu_count` for Mega), `init.py`
(optional), `ut_result.json` (this UT on it, with `extra_mem_mb`) and `notes.md`. A GEAK kernel lane produces it via
the fusion-kernel skill. KernelFusion checks it against this task dir (`acceptance.min_speedup`,
`acceptance.max_extra_mem_mb`, the candidate_bind file) before the e2e A/B.

## AgentX: the kernel-ut skill (kernel_extractor PHASE=prepare)

Explicit user scope (overrides the default selection): build exactly ONE task for the single FUSION_SCOPE entry,
named by its `task`. Declare its device_kernels as one joint boundary (joint_ut.phases) owned by that task, reached
through the entry's seam (or the narrowest enclosing live callable; record why); the oracle is at the region
boundary. Reuse this run's evidence (PREVIOUS_WORKLOAD_JSON / PREVIOUS_RANKING_JSON / PREVIOUS_UT_DELIVERY, traces
under TRACE_DIR); no new full replay. REMAINING_MIN is all yours: do not defer or stop early for budget. Build
hard inputs (quantized operands, split/partial buffers, library-op wrappers) the way the live path does (real
tensors from MODEL_PATH, the live producer, or bind below the wrapper) and verify by running. Use only GPU_ID (Mega:
the whole GPU_GROUP, REQUIRED_GPU_COUNT ranks); write only under EVIDENCE_DIR and your task dir. Complete source
extraction, UT authoring and GPU validation; keep a failure in the delivery with its blocker; pack with
`agentx_kernel_preparation.mjs --emit-prepared` and return ONLY {delivery_path, prepared} (prepared = that
command's stdout VERBATIM). Do not optimize or integrate.

## Other workloads: kernel_extractor (PHASE=extract)

Build the immutable unittest task dir for a FUSION REGION. The baseline leg is the live, unfused region via ONE
Python seam (KERNEL.target_callable, whose body launches every kernel in KERNEL.device_kernels); candidate_bind
rebinds it to kernel_src/. Record I/O at the seam boundary (KERNEL.inputs_outputs). If the seam does not cover the
region, use the narrowest enclosing callable that does and say so in notes; if none, return editable:false with
notes "no_rebind_seam".
