# Shared strategies for config-aware operator families

Design proposal. Baseline code: `6694b3ae` on `feature/config-aware-operator-family`.

Search on representative configs, then replay each candidate on compatible siblings. GEAK dynamically generates a dispatch manifest for the current workload from its operator contracts, requested or observed configs, and measured winners. Several signatures can reference one implementation. One entrypoint can also choose among kernels when a config contains distinguishable workloads.

```mermaid
flowchart LR
  inventory[Config inventory] --> partition[Contract partitions]
  partition --> reps[Representatives]
  partition --> freeze[Sibling freeze jobs]
  reps --> generate["Generation lanes (kernel_lane.js)"]
  generate --> exportStep["Export and generality check"]
  exportStep --> replay[Replay batches]
  freeze --> replay
  replay --> gaps[Gap filling]
  gaps -->|"new lane if budget permits"| generate
  replay --> selection[family_selection.json]
  selection --> manifest[dispatch_manifest.json]
```

## Baseline behavior at `6694b3ae` and design reference

GEAK's planner already describes groups as `shared_kernel`, `per_signature`, or `internal_buckets`. The dispatcher passes that hint to every member and launches a complete `kernel_lane.js` for each. GPU parallelism overlaps those runs, but each config spends its own search budget. The catalog records one workspace-relative patch per optimized config. It has neither a runnable sibling candidate nor a measured latency against the supplied incumbent. [Family dispatcher](../kernel_workflow.js) · [Planner](../roles/operator_family_planner.md)

Artemis maintains fixed operator manifests for four predefined workloads. Its implementation illustrates how several signatures can share an entrypoint and how one entrypoint can select multiple strategies. GEAK borrows these two ideas. Its workflow, benchmarks and tests use the current workload and GEAK-generated artifacts exclusively. Artemis manifests, generated operator configs, kernels, and tuning parameters are outside those inputs. [Static manifest](https://github.com/amd-wangfan/artemis-kernel-integrations/blob/05a1a9c53f8d6aca1985dda05e1da423e45e9bf1/src/kernel_packs/profiles/qwen3_coder_fp8_tp4_gfx950/bf16_gemm.json#L6) (private repository; access required)

## Proposed workflow

| Stage | Work | Evidence or output |
| --- | --- | --- |
| 1. Form partitions from input contracts | Read the family spec (see [Inputs and budget](#inputs-and-budget)) and its config metadata, then and partition by operator ABI, device target, precision, contract-level layout semantics, and graph contract. Partitions are deterministic hard boundaries. Respect per-config backend and task constraints. Require a resolvable dispatch signature for export. | A plan with partitions, config IDs, weights, priorities, and budgets. Partitions schedule experiments. Replay establishes coverage. |
| 2. Choose representatives | Apply the cold-start rule below to each partition's configs and weights. Ask the planner once for algorithm hypotheses, eligible config IDs and runtime features. The planner may propose algorithm subgroups inside one partition. Its subgroups stay advisory and never cross a partition boundary. One config can qualify for several strategies. | A bounded list of GEAK generation jobs. Each receives the representative and the sibling signatures its callable must support. |
| 3. Generate and package | Have the family dispatcher launch `kernel_lane.js` on each representative. The dispatcher passes the sibling signatures as a hard requirement, and the lane retains per-case candidates. Standalone single-kernel runs of `kernel_lane.js` are unaffected. An operator/backend adapter exports the resulting callable from the verified workspace with its entrypoint, source, dependency/build identity, digest, and supported input contract. Before accepting the export, the adapter runs one correctness call on the farthest eligible sibling under that sibling's frozen oracle. A candidate that hard-codes representative values fails with reason `shape_specialized` and can serve only its representative. Keep the original patch for provenance. | A portable candidate per successful job, or a recorded export failure. The first adapter can support self-contained Python/Gluon GEMMs. Other backends can add adapters independently. |
| 4. Freeze sibling configs | For each config without a generation lane, run only the Setup and Benchmark phases of `kernel_lane.js`. Freeze the oracle, cases and timing protocol, and measure the stock baseline repeatedly. No optimization agent searches or edits code. Measure the incumbent as well once an incumbent adapter exists. Freeze jobs run alongside stage 3. | Per config: a frozen harness, per-case baseline with variation, and the noise band from [Tolerances](#tolerances). |
| 5. Replay candidates in batches | Bind the GEAK candidate in a clean workspace, verify which source executed, check correctness, then measure latency under the config's frozen protocol. Use the same protocol for the workload baseline (stock) and any previously selected GEAK implementation. Incumbent comparisons require the incumbent adapter. Until it exists they stay `unavailable`, as in the current implementation. | One on-disk row per candidate/config/case in `family_selection.json`, or a failure reason. Return only paths and a summary to the workflow. |
| 6. Spend on gaps | Start with eligible candidates on representative and boundary cases. Expand promising candidates to each exact config proposed for publication. Open a new generation job on the highest-priority uncovered or regressing config only when the remaining budget permits. Cache completed measurements by artifact, case, oracle, hardware/runtime, and timing protocol. | Each config ends with a measured selection or an explicit reason to retain its incumbent or stock. Report untested cells. The lane cap also bounds recovery after an invalid plan or failed job. |

### Inputs and budget

Every family run uses shared search: representative generation, sibling freeze, replay and gap filling. The family spec has these fields:

| Proposed field | Meaning |
| --- | --- |
| `family_id`, `operator` | Family identity. `family_id` is a `[A-Za-z0-9._-]` identifier. |
| `target` | Expected `gfx` token and target. Each lane still validates the real device on-box. |
| `deployment.signature_axes` | Names of the signature axes, such as `["M","N","K"]`. |
| `defaults` | Lane settings shared by every config: `mode`, `target_language`, the per-lane `budget`, `task`, `gpu_mode`, `gpu_ids` and knowledge-base switches. |
| `initial_lanes` | Representative generation lanes per partition at the start. Default 1. Their sum must not exceed `max_lanes`. |
| `max_lanes` | Cap on full `kernel_lane.js` runs across the family, counting initial, gap-filling and recovery lanes. Default: twice the sum of `initial_lanes`. |
| `replay_budget` | Cap on replay jobs. One job runs one candidate on one config across all of its frozen cases. Default: three times the config count. |
| `configs[].id` | Unique, stable config ID (see [Grouping a new operator on its first run](#grouping-a-new-operator-on-its-first-run)). |
| `configs[].kernel_path`, `configs[].op_spec` | Absolute source path and operator description. Generation lanes start from them, and freeze jobs build the oracle and cases from them. |
| `configs[].signature` | Exact values on `deployment.signature_axes`. Required for export and dispatch. |
| `configs[].signature_ranges` | Optional `[lo, hi]` interval per axis. Recorded as metadata only, never used for dispatch. |
| `configs[].contract` | `semantics` and `graph` objects. Partitioning uses them as hard boundaries. |
| `configs[].overrides` | Per-config overrides of `defaults`. Apply when the config gets a generation lane. |
| `configs[].incumbent` | Currently deployed implementation, measured once an incumbent adapter exists. |
| `configs[].workload_weight`, `configs[].weight_source` | Relative call frequency or importance, and where it came from, such as call counts, a test-case table, or a caller estimate. |
| `configs[].priority` | Integer order for gap filling and recovery lanes. |

[Current family input validation](../kernel_workflow.js)

Each generation lane spends its per-lane `budget` as a standalone lane does. Freeze jobs run once per config and sit outside both caps. Cached measurements consume no replay budget. "The remaining budget permits" a new lane when fewer than `max_lanes` lanes have started and the remaining `replay_budget` covers replaying the new candidate on its target config and its eligible siblings. Unspent replay budget never converts into lanes.

`workload_weight` orders representative selection. `priority` orders gap filling and recovery lanes, with ties broken by weight and then by config ID. Weights are informative for a partition only when at least two of its configs have distinct non-null weights and the spec records their `weight_source`. Otherwise the unweighted rule applies. Missing weights in a weighted partition count as 0.

### Tolerances

Every comparison below uses one per-config noise band \(\varepsilon_c\):

- Measure the stock baseline at least \(r\) times under the frozen protocol. Default \(r = 3\).
- \(\varepsilon_c = \max(\text{min\_improve},\ k \cdot \mathrm{CV}_c)\), where \(\mathrm{CV}_c\) is the coefficient of variation of those repeats. Default \(k = 2\). `min_improve` defaults to 0.02 in [`kernel_lane.js`](../kernel_lane.js).
- The reference is the measured incumbent when available, otherwise stock.
- A candidate **beats** the reference when its time is below \(t_\text{ref} \cdot (1 - \varepsilon_c)\).
- A candidate shows a **material regression** when its time exceeds \(t_\text{ref} \cdot (1 + \varepsilon_c)\).
- Two candidates are **equivalent** when their times differ by at most \(\varepsilon_c\) relative to the faster one.

Record \(r\), \(k\) and \(\varepsilon_c\) per config in `family_selection.json`.

### Grouping a new operator on its first run

1. **Obtain the config list.** The caller supplies `family_spec.configs[]` with a unique `id` per record, or GEAK imports configs from a test case table, a model shape inventory, or existing invocation records before any GPU benchmarking. For symbolic shapes, ask the caller to specify values of interest or a sampling rule. Record the source and scope of the resulting list.
2. **Identify configs from metadata.** Preserve caller IDs. When absent, derive a stable ID from a canonical representation of the family, target, input signature, and contract fields that distinguish the config. Detect ID conflicts on import. Keep list order, partition, and winning strategy out of the ID so regrouping preserves history.
3. **Partition by requirements and then pick representatives.** Read input/output types, quantization, layout constraints, state updates, and graph requirements from the operator interface, input metadata, and test specification. The operator spec or adapter declares which axes can vary, such as GEMM `M`. Keep these axes in each config's signature. Resolve missing requirements from source or input descriptors and isolate unresolved configs for clarification. Shape size, workload weight, and possible algorithm crossovers guide representative selection. Use the cold-start rule below when performance history is unavailable.
4. **Establish coverage by replay.** A partition is a scheduling unit, not a coverage claim. Search on the representatives, replay candidates on siblings that meet their preconditions, and open a targeted lane only for a high-priority config that fails correctness or shows a material regression, when budget permits. Publish an entry only after its own correctness and performance checks pass. The next section works through an example.

### Selecting the first representatives without performance history

The default rule uses config descriptors and the initial lane budget within one partition. It requires no kernel executions. The planner can propose algorithms after the scheduler makes a reproducible selection.

1. **Define distance.** Use varying features with known operator semantics, such as GEMM `M,N,K`. For each size axis, take \(\log_2 x\), or \(\log_2(x + 1)\) when the axis contains 0, and scale its observed minimum and maximum to 0 and 1 so that doublings are comparable. For documented categorical features use 0 for a match and 1 for a mismatch. Ignore constant axes and average the feature distances. Start with named shape axes when there is no operator-specific rule. Use config IDs only to break ties reproducibly.
2. **Apply the budget.** With informative weights (see [Inputs and budget](#inputs-and-budget)), start with the highest-weight config. Without them, a single slot goes to the actual config with the lowest average distance to the partition. With at least two slots and no informative weights, start with the farthest pair. Fill additional initial slots by maximizing distance to the nearest selected config. Select distinct representatives and reserve the recovery budget for replay findings.
3. **Check the example.** Take a new BF16 GEMM with fixed `N,K`, layout, and target and known `M ∈ {1,2,4,8,16}`, forming one partition. With only `M` varying, log coordinates are 0, 1, 2, 3, 4. With no history, one slot selects the center at `M=4`. Two select `M=1,16`. If call counts identify `M=8` as most frequent, the first two selections are `M=8,1`. Treat a size as common only with workload or prior operator evidence.
4. **Revise with replay.** Endpoints span the observed sizes and can miss an interior performance cliff. Continuing the example, replay the `M=8` and `M=1` candidates on `M=2,4,16`. If a candidate requires even `M`, its preconditions filter its replay jobs. If `M=16` fails correctness or shows a material regression, try another candidate on that config and spend a reserved lane on it if needed. Record features, weight provenance, selected IDs and reasons in the plan. Cover budget and tie cases with GPU-free tests.

### Selecting one solution for several configs

The proposed `family_selection.json` records many-to-many measurements, including failures and losing candidates. GEAK generates a workload-specific `dispatch_manifest.json` from those results. Each verified dispatch key maps to one GEAK callable. Several entries can reference the same artifact, digest, and entrypoint. Previously generated GEAK candidates can be replayed on the current workload before opening another generation lane.

| Proposed field | Meaning |
| --- | --- |
| `candidate_id`, `artifact` | Candidate identity, artifact digest and entrypoint. |
| `config_id`, `case_id` | The measured cell. |
| `status`, `reason` | `pass`, `fail_correctness`, `fail_build`, `precondition_skip`, `shape_specialized` or `error`, with a reason. |
| `latency` | Median time, repeat count and variation on the frozen protocol. |
| `reference` | Stock and incumbent times on the same protocol, or why the incumbent is unavailable, plus \(r\), \(k\), \(\varepsilon_c\). |
| `harness` | Oracle digest, harness source digest, timing basis, hardware and runtime identity. |

For existing GEAK patches, reconstruct each candidate against its own recorded base and export the runnable source. Deduplicate identical artifacts by digest and entrypoint. Distinct winning kernels for different signatures stay separate artifacts, and the manifest maps each signature to its own. A generated wrapper is used only when several strategies serve one signature under runtime guards (see [Selecting several strategies within one config](#selecting-several-strategies-within-one-config)). For the single-file pilot, package the wrapper and its private kernels together, hash that file, and test the exact bytes the manifest will load.

Rank correct candidates by repeated absolute time on the same config and timing basis. A candidate replaces an existing specialization only when it beats the measured incumbent as defined in [Tolerances](#tolerances). Retain the incumbent when that comparison is unavailable or the candidate does not beat it. Among equivalent generated candidates, prefer one that already serves other configs. Record the per-config cost of sharing. Reject a merge that would hide a material per-config regression behind a good family average.

Start with exact entries. The GEAK resolver checks target, contract, and signature before dispatch. An uncovered invocation uses the workload's compatible default path. `signature_ranges` stays metadata and is not used for dispatch. Future range support requires explicit interval support, tests of endpoints, interior and ragged sizes, exact-match precedence, and rejection of overlapping ranges.

### Workload manifest lifecycle

Each run reads the operator inventory and cases from the current workload's `family_spec`, extracted test metadata, or invocation records. The task or adapter supplies the ABI, named signature axes, target, oracle, benchmark and compatible fallback. This interface accepts new workloads without a model allowlist. For an unfamiliar ABI, GEAK can inventory the configs and use the workload fallback while a binding and replay adapter is added. [GEAK task and family inputs](../README.md)

| Proposed field | Meaning |
| --- | --- |
| `schema_version`, `workload_id`, `revision` | Format and workload-specific snapshot identity. |
| `families` | Operator identity, target, contract and signature axes declared by the workload. |
| `artifacts` | GEAK artifact ID, entrypoint, source digest and build identity. |
| `entries` | Family, target, contract and exact signature map to an artifact and its verification evidence. |
| `fallback` | Default workload callable and its supported contract. |

On a workload update, diff the inventory against its last revision. Replay eligible GEAK candidates on added signatures before opening new lanes. Reuse evidence only when artifact, cases, oracle, target/runtime and timing protocol still match. Revalidate affected entries after contract or environment changes and omit removed configs from the new snapshot. Switch revisions only after validating the complete snapshot. A miss can feed the next optimization run without starting generation on the request path.

GEAK ships the resolver as a small Python loader that the workload imports. The loader reads one validated manifest revision, checks target, contract and signature, and returns the entry's callable or the compatible fallback. Integrating the loader into model repositories is a non-goal of this proposal.

### Selecting several strategies within one config

Two strategies may compete for the **same exact signature**. If every invocation exposes the same relevant runtime features, keep both measurements and select one offline. If the config spans distinguishable cases, a single entrypoint can dispatch internally. For example, a GEMM contract that permits both contiguous and strided inputs is one partition, and it could select an aligned fast path and a general kernel at the same `M,N,K`. The guard must be observable at dispatch, cheap, and legal under the graph contract. A case label from the benchmark cannot serve as a runtime guard.

GEAK currently saves and verifies candidates using an aggregate threshold. A kernel that wins one case and loses the aggregate can disappear before the integrator sees it. In family lanes, save a bounded number of promising per-case candidates, verify them independently, and retain the ones with complementary wins. Compose the surviving strategies behind explicit guards with a valid default. Re-run correctness and performance **through the final callable** on the original cases and weights, including guard boundaries and fallback. This captures dispatch overhead and verifies which branch ran. Publish the composition only if it beats every single surviving strategy as defined in [Tolerances](#tolerances). [Lane verification and integration](../kernel_lane.js)

## Implementation sequence and pilot

1. **Build workload ingestion, sibling freeze and portable replay.** Construct a fresh GEAK test workload from a task, its stock callable, and caller-defined cases. Start with an empty manifest. Generate a candidate on a representative, freeze a sibling, export the callable with its generality check, and replay it on that sibling. Add an incumbent adapter that runs a supplied incumbent under the frozen oracle. Test source binding, digest mismatch, incompatible contracts, `shape_specialized` rejection, and an unseen signature. [GEAK source binding](../scripts/workspace_sources.py)
2. **Implement representative scheduling and GEAK manifest generation.** Replace the one-lane-per-config loop in the family dispatcher with shared search, and update the planner to propose strategies inside partitions. Load the emitted manifest through the GEAK resolver and invoke the selected artifact. Test overlapping candidate eligibility, failed lanes, exhausted `max_lanes` and `replay_budget`, informative and uninformative weights, and deterministic selection. Add a config on a second run and verify selective replay and a new manifest revision. [Dispatcher regression](../scripts/test_config_aware.js)
3. **Add multi-strategy retention and guarded composition.** For lanes launched by the family dispatcher, change the engineer save rule, the early verification filter, and the integrator in `kernel_lane.js`. Add a fixture where two candidates win different cases of one signature, plus one where guard overhead makes a single strategy faster. Require the composed callable to win the former and the single strategy to survive the latter.
4. **Measure search cost and verify workload independence.** Use six shapes from an independently defined GEAK GEMM task. Compare six per-config lanes, as the current implementation runs them, with two initial shared-search lanes plus at most one follow-up, using the same sources, caches, GPUs, cases, per-lane budget and timing protocol. Measure total tokens, wall time, GPU time for generation, freeze and replay, artifact count and per-shape latency against the per-config lanes and the workload baseline. Apply the tolerances from [Tolerances](#tolerances) and report fallbacks separately. Then build a reduction export adapter and repeat the workflow on a reduction workload with different signature axes. Require an independent manifest and correct dispatch using only its workload inputs and GEAK-generated artifacts.

Success means lower total tokens and lower total GPU time, counting generation, freeze, replay, packaging and final dispatch, while each published key passes its own oracle and shows no material regression against the per-config lanes or the workload baseline. Report wall time as well. Shared search runs generation, freeze, replay and gap filling as dependent stages, so with at least as many GPUs as configs its wall time can exceed fully parallel per-config lanes. Wall time counts as a success criterion only when the GPU pool is smaller than the config count.

## Implementation status

Shared search is the `config_aware` path. The scheduler requires matching frozen cases, execution receipts from correctness and timing, and the observed hardware and runtime before it publishes an exact entry. The regression suites cover selection and publication independently of GPU availability.

| Stage | Where |
| --- | --- |
| Validation, partitions, representatives, budgets, replay waves, selection, gap filling, composition decisions, manifest and report | [`family_search.py`](../scripts/family_search.py) `step`; [`kernel_workflow.js`](../kernel_workflow.js) only runs the lanes and agents each step returns |
| Freeze-only lane (`stop_after: "benchmark"`), repeated baseline, per-case candidates (`family_siblings`) | [`kernel_lane.js`](../kernel_lane.js), [`benchmark_engineer.md`](../roles/benchmark_engineer.md) `PHASE=repeat_baseline` |
| Export and generality check | [`family_exporter.md`](../roles/family_exporter.md), [`family_tools.py`](../scripts/family_tools.py) `export` |
| Replay and incumbent comparison | [`family_replayer.md`](../roles/family_replayer.md), `family_tools.py run-bound` and `identity` |
| Guarded composition | [`strategy_composer.md`](../roles/strategy_composer.md) |
| Resolver | [`geak_dispatch.py`](../scripts/geak_dispatch.py) |
| Tests | [`test_config_aware.js`](../scripts/test_config_aware.js), [`test_family_lane.js`](../scripts/test_family_lane.js), [`tests/test_family_search.py`](../scripts/tests/test_family_search.py), [`tests/test_family_tools.py`](../scripts/tests/test_family_tools.py) |

Call arguments beyond `family_spec`: `prior_manifest` (a parsed previous manifest for the same `workload_id`), `noise_k` (\(k\), default 2), `noise_repeats` (\(r\), default 3) and `min_improve`.

The single-file incumbent adapter requires the deployed file, content digest, editable source path and entrypoint. A candidate can replace it only after both callables pass the frozen protocol. A supplied incumbent with unavailable measurements is retained. The dispatch manifest stores a revision-local copy of each selected artifact. Reuse requires matching versioned execution evidence, entrypoint, build identity, frozen cases, protocol, hardware and runtime. Older artifacts can be replayed to obtain fresh evidence.

The six-shape GEMM and independent reduction experiments described above are external GPU acceptance checks. The in-tree regressions exercise family scheduling, artifact replay, publication and exact dispatch on CPU.

## Non-goals and open questions

Non-goals:

- Range dispatch. Entries stay exact until the range requirements above are met.
- Integrating the resolver into model repositories.
- Backends without an export adapter. Each of their configs gets its own lane, or uses the workload fallback.
- Reusing Artemis manifests, kernels or tuning parameters.

Open questions:

- The sampling policy for symbolic shapes when the caller gives no values of interest.
- Whether the defaults \(r = 3\) and \(k = 2\) hold up on noisy small-shape benchmarks.
- How to split `initial_lanes` when a family has more partitions than `max_lanes` allows.
- Whether the default `max_lanes` and `replay_budget` fit families with many configs or many partitions.
