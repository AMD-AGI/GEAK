# Shared strategies for config-aware operator families

GEAK should find the best verified implementation for each configuration of an operator and reuse that work across workloads. Two GEMM shapes can use different kernels. Several shapes can share one kernel when their measurements justify it. A workload can also choose a different winner for the same shape if its cases or execution environment differ.

GEAK combines shared search with per-config selection. Use `specialize_configs` to reserve independent searches. Config-aware runs share verified strategies across workloads by default. Each workload dispatches from its own validated snapshot. [Invocation and rollback](../README.md#reuse-across-workloads)

```mermaid
flowchart LR
  inventory[Workload inventory] --> partition[Contract partitions]
  partition --> lookup[Find compatible candidates]
  prior[Previous workload revision] --> lookup
  registry[(Operator strategy registry)] --> lookup
  lookup --> verify[Check evidence or replay on frozen cases]
  verify --> decide{More search needed?}
  decide -->|Shared| reps[Representative lanes]
  decide -->|Specialized| exact[Per-config lanes]
  reps --> exportStep[Export and check eligibility]
  exact --> exportStep
  exportStep --> verify
  decide -->|Complete or budget spent| selection[Select per exact config]
  selection -->|Verified records| registry
  selection --> manifest[Workload dispatch_manifest.json]
```

## Which optimization does GEAK run today?

| Path | What receives a full optimization lane? | How results are used |
| --- | --- | --- |
| Earlier config-aware patch `1fc82229`, through baseline `6694b3ae` | Every config. Planner labels such as `shared_kernel` and `per_signature` were hints. | `implementation_catalog.json` recorded each optimized config's patch and stock speedup. Sibling replay and incumbent timing were unavailable. |
| Default `config_aware=true` or `on` with a resolved contract | Representatives of each compatible partition, followed by budgeted gap or recovery lanes. Other configs run Setup and Benchmark only. Compatible prior artifacts can defer all initial generation in a partition. | Each config independently selects among candidates verified on its own frozen cases. Exact dispatch entries may point to different implementations or share an artifact. |
| `specialize_configs` | Each requested config receives a full independent lane. The value `"all"` reserves one per config. | Exact-only exports compete against the deployed winner and compatible shared strategies. |
| Family config with unresolved requirements | Each such config gets its own ordinary lane. | The family records `lane_only` and lists the missing contract fields. |
| `config_aware` omitted or disabled | The original optimize, author or bake-off workflow. | Standalone behavior is independent of family search and the registry. |

For five compatible configs with no prior artifacts, the default `initial_lanes=1` launches one representative and four freeze jobs. Setting `initial_lanes=5` launches five representatives, **all with the sibling portability requirement**. It cannot reproduce the earlier independent searches. Inspect `family_plan.json` for `shared_search`, `representatives` and `prior_artifacts`, then `family_selection.json` for measured winners and gaps. [Scheduling](../scripts/family_search.py) · [Dispatcher](../kernel_workflow.js) · [Planner](../roles/operator_family_planner.md)

Artemis maintains fixed operator manifests for four predefined workloads. Its implementation illustrates how several signatures can share an entrypoint and how one entrypoint can select multiple strategies. GEAK borrows these two ideas. Its workflow, benchmarks and tests use the current workload and GEAK-generated artifacts exclusively. Artemis manifests, generated operator configs, kernels, and tuning parameters are outside those inputs. [Static manifest](https://github.com/amd-wangfan/artemis-kernel-integrations/blob/05a1a9c53f8d6aca1985dda05e1da423e45e9bf1/src/kernel_packs/profiles/qwen3_coder_fp8_tp4_gfx950/bf16_gemm.json#L6) (private repository; access required)

## Workflow

| Stage | Work | Evidence or output |
| --- | --- | --- |
| 1. Partition and look up | Resolve contracts, named signatures, backend and task constraints. Read the workload's previous snapshot and look up compatible strategies across workloads. | A plan with config IDs, partition boundaries, candidate origins, priorities and budgets. |
| 2. Establish the reference | Freeze the exact cases, oracle and timing protocol. Repeat stock measurements and identify the deployed incumbent. Check existing evidence and replay eligible prior artifacts before spending on optional generation. | Current hardware and runtime identity, baseline variation, incumbent status and evidence per config. |
| 3. Allocate search | Reserve required independent lanes. Choose shared representatives for remaining gaps using the cold-start rule. The planner proposes algorithms and eligible subgroups within each partition. | Each lane records its purpose, target config, constraints and budget. A fully covered partition can skip optional generation. |
| 4. Generate and export | Run `kernel_lane.js` on the selected configs. Export the verified patch against its recorded base. For a shared candidate, probe correctness on the farthest eligible sibling. A failed generality probe restricts it to its origin. | A runnable artifact, entrypoint, build identity, digest, preconditions and provenance, or an export failure. |
| 5. Replay and refine | Verify which source ran and measure candidates in a clean workspace under each config's frozen protocol. Expand promising candidates from boundary cases. Revisit uncovered configs, failed strategies and specialization opportunities within both caps. | `family_selection.json` records measured cells, failures, skipped work and reasons for additional lanes. |
| 6. Publish | Select independently per exact key. Merge verified strategies and evidence into the registry. Validate and activate the workload's next snapshot. | Reusable operator history and a self-contained `dispatch_manifest.json` for this workload. |

### Inputs and budget

For `please optimize <task> with config_aware on`, the calling agent passes the usual absolute `kernel_path` and `workflow_dir` with `config_aware="on"`. Only `true` or `on` activates family preparation and the registry. The dispatcher does not parse lane instructions for flags.

An explicit parsed `args.family_spec` takes precedence. Otherwise GEAK reads a task-local family spec if present or derives one from the task's metadata, workload and tests. It groups named cases of the same config, preserves their weights and records the inventory source. A read-only preparation agent fills missing information from the source or test harness. GEAK requires concrete signatures and isolates unresolved contracts. The scheduler validates and saves the prepared `family_spec.json` under the evaluation directory and checks its digest on every later step. [Task inputs and precedence](../README.md#config-aware-operator-family-opt-in)

The fields below belong to `family_spec` unless marked as workflow arguments.

| Field | Meaning |
| --- | --- |
| `family_id`, `operator` | Family identity. `family_id` is a `[A-Za-z0-9._-]` identifier. |
| `workload_id` | For inferred families use `args.workload_id`, a declared workload ID, or a stable hash of the task and explicit workload paths. Supplied specs default to `family_id`. Track revisions independently for each `(workload_id, family_id)`. |
| `args.strategy_registry_dir` | Absolute override or JSON `null` to disable persistence. When omitted, use `GEAK_STRATEGY_REGISTRY_DIR`, then `$XDG_DATA_HOME/geak/strategy_registry` or `~/.local/share/geak/strategy_registry`. Keep registry data outside temporary evaluation directories. |
| `specialize_configs` | Config IDs that require independent search, or `"all"` for one independent lane per config. Default `[]` lets the scheduler choose. |
| `target` | Expected `gfx` token and target. Each lane still validates the real device on-box. |
| `deployment.signature_axes` | Names of the signature axes, such as `["M","N","K"]`. |
| `defaults` | Lane settings shared by every config: `mode`, `target_language`, the per-lane `budget`, `task`, `gpu_mode`, `gpu_ids` and knowledge-base switches. |
| `initial_lanes` | Initial shared representatives per partition, default 1. Skip configs covered by required independent lanes when assigning these slots. |
| `max_lanes` | Family-wide cap on full generation runs, including independent, representative, gap-filling and recovery lanes. See the reservation rule below. |
| `replay_budget` | Cap on replay jobs. One job runs one candidate on one config across all of its frozen cases. Default: three times the config count. |
| `configs[].id` | Unique, stable config ID (see [Grouping a new operator on its first run](#grouping-a-new-operator-on-its-first-run)). |
| `configs[].kernel_path`, `configs[].op_spec` | Absolute source path and operator description. Generation lanes start from them, and freeze jobs build the oracle and cases from them. |
| `configs[].signature` | Exact values on `deployment.signature_axes`. Required for export and dispatch. |
| `configs[].signature_ranges` | Optional `[lo, hi]` interval per axis. Recorded as metadata only, never used for dispatch. |
| `configs[].contract` | `semantics` and `graph` objects. Partitioning uses them as hard boundaries. |
| `configs[].overrides` | Per-config overrides of `defaults`. Apply when the config gets a generation lane. |
| `configs[].incumbent` | Currently deployed implementation. A supported adapter measures it on the same cases and timing basis as its challengers. |
| `configs[].workload_weight`, `configs[].weight_source` | Relative call frequency or importance, and where it came from, such as call counts, a test-case table, or a caller estimate. |
| `configs[].priority` | Integer order for gap filling and recovery lanes. |

[Current workflow arguments](../kernel_workflow.js) · [Family spec validation](../scripts/family_search.py)

Each generation lane keeps its ordinary per-lane `budget`. Freeze jobs and evidence reuse sit outside both caps. Each fresh candidate/config replay consumes one replay slot, including a replay from the registry. Count an identical artifact and measurement context once, even if several workloads supplied it.

**Budget reservations.** Count required independent lanes and `lane_only` configs once each. Reserve one origin replay for each required exportable lane before optional replay. Start from the current default lane cap, twice the sum of `initial_lanes` across supported partitions plus twice the number of `lane_only` configs. Raise this default as needed to fit required lanes and initial representatives. Reject explicit caps that cannot fit the required plan before launching work. Additional shared lanes must fit the remaining lane cap and reserve replay for their origin and eligible siblings. Additional exact-only lanes need one origin replay. Report untested candidates when either budget runs out.

`workload_weight` orders representative selection. `priority` orders gap filling and recovery lanes, with ties broken by weight and then by config ID. Weights are informative for a partition only when at least two of its configs have distinct non-null weights and the spec records their `weight_source`. Otherwise the unweighted rule applies. Missing weights in a weighted partition count as 0.

### Tolerances

Every comparison below uses one per-config noise band \(\varepsilon_c\):

- Measure the stock baseline at least \(r\) times under the frozen protocol. Default \(r = 3\).
- \(\varepsilon_c = \max(\text{min\_improve},\ k \cdot \mathrm{CV}_c)\), where \(\mathrm{CV}_c\) is the coefficient of variation of those repeats. Default \(k = 2\). `min_improve` defaults to 0.02 in [`kernel_lane.js`](../kernel_lane.js).
- Use the measured incumbent as the reference when one is deployed. Use stock if there is no incumbent. If the incumbent cannot be compared, block replacement and record the reason.
- A candidate **beats** the reference when its time is below \(t_\text{ref} \cdot (1 - \varepsilon_c)\).
- A candidate shows a **material regression** when its time exceeds \(t_\text{ref} \cdot (1 + \varepsilon_c)\).
- Two candidates are **equivalent** when their times differ by at most \(\varepsilon_c\) relative to the faster one.

Record \(r\), \(k\) and \(\varepsilon_c\) per config in `family_selection.json`.

### Grouping a new operator on its first run

1. **Obtain the config list.** The caller supplies `family_spec.configs[]` with a unique `id` per record, or GEAK imports configs from a test case table, a model shape inventory, or existing invocation records before any GPU benchmarking. For symbolic shapes, ask the caller to specify values of interest or a sampling rule. Record the source and scope of the resulting list.
2. **Identify configs from metadata.** Preserve caller IDs. When absent, derive a stable ID from a canonical representation of the family, target, input signature, and contract fields that distinguish the config. Detect ID conflicts on import. Keep list order, partition, and winning strategy out of the ID so regrouping preserves history.
3. **Partition by requirements and then pick representatives.** Read input/output types, quantization, layout constraints, state updates, and graph requirements from the operator interface, input metadata, and test specification. The operator spec or adapter declares which axes can vary, such as GEMM `M`. Keep these axes in each config's signature. Resolve missing requirements from source or input descriptors and isolate unresolved configs for clarification. Shape size, workload weight, and possible algorithm crossovers guide representative selection. Use the cold-start rule below when performance history is unavailable.
4. **Establish coverage per config.** Look up the exact signature first, then consider compatible portable candidates. Require matching evidence or successful replay on each published key. Search uncovered configs and evaluate the [specialization policy](#preserving-per-config-optimization) even when a shared kernel beats stock.

### Selecting the first representatives without performance history

The default rule uses config descriptors and the initial lane budget within one partition. It requires no kernel executions. The planner can propose algorithms after the scheduler makes a reproducible selection.

1. **Define distance.** Use varying features with known operator semantics, such as GEMM `M,N,K`. For each size axis, take \(\log_2 x\), or \(\log_2(x + 1)\) when the axis contains 0, and scale its observed minimum and maximum to 0 and 1 so that doublings are comparable. For documented categorical features use 0 for a match and 1 for a mismatch. Ignore constant axes and average the feature distances. Start with named shape axes when there is no operator-specific rule. Use config IDs only to break ties reproducibly.
2. **Apply the budget.** With informative weights (see [Inputs and budget](#inputs-and-budget)), start with the highest-weight config. Without them, a single slot goes to the actual config with the lowest average distance to the partition. With at least two slots and no informative weights, start with the farthest pair. Fill additional initial slots by maximizing distance to the nearest selected config. Select distinct representatives and reserve the recovery budget for replay findings.
3. **Check the example.** Take a new BF16 GEMM with fixed `N,K`, layout, and target and known `M ∈ {1,2,4,8,16}`, forming one partition. With only `M` varying, log coordinates are 0, 1, 2, 3, 4. With no history, one slot selects the center at `M=4`. Two select `M=1,16`. If call counts identify `M=8` as most frequent, the first two selections are `M=8,1`. Treat a size as common only with workload or prior operator evidence.
4. **Revise with replay.** Endpoints span the observed sizes and can miss an interior performance cliff. Continuing the example, replay the `M=8` and `M=1` candidates on `M=2,4,16`. If a candidate requires even `M`, its preconditions filter its replay jobs. If `M=16` fails correctness or shows a material regression, try another candidate on that config and spend a reserved lane on it if needed. Record features, weight provenance, selected IDs and reasons in the plan. Cover budget and tie cases with GPU-free tests.

### Preserving per-config optimization

Shared search saves generation work. It can miss an interior shape where a specialized implementation beats a shared kernel that already improves on stock. The scheduler makes two separate decisions for each config.

1. **Which implementations should compete?** Always include the compatible deployed winner and eligible existing specializations. When the caller supplies an incumbent, it identifies the deployed implementation. Otherwise use the active workload entry if one exists. A winner from another workload enters as a challenger. An independent lane may tune for its exact signature without the sibling portability requirement. Preserve the caller's mode, task, backend, per-lane budget, correctness rules and per-case retention. Limit that export to its exact signature unless independently qualified for broader use.
2. **Which implementation should ship?** Compare the eligible shared, specialized and composed candidates under the same frozen protocol. Apply the incumbent and stock checks below to each config. An independent search can still select a shared winner, and a representative's winner can remain specific to one shape.

Reserve explicit `specialize_configs` requests even on a registry hit. With `"all"`, run one independent search per config and skip initial representative generation. The registry still supplies comparison candidates. For automatic search, first address coverage failures and material regressions, then recover missing algorithm groups or duplicate representative exports. Spend remaining slots on high-priority or high-weight configs with a single tested strategy, an untested planner hypothesis, or prior evidence of a faster specialization. Use the priority, weight and ID order above. Record each reason, the best measured alternative and any budget denial. A stock win alone cannot establish that specialization was explored.

For example, a shared GEMM might beat stock at both `M=48` and `M=256`. If a verified `M=48` specialization exists, compare it on that key. If `M=256` has only one tested algorithm and significant workload weight, it can receive an independent lane. Publishing either winner requires its own evidence.

### Selecting one solution for several configs

`family_selection.json` records many-to-many measurements, including failures and losing candidates. GEAK generates a workload-specific `dispatch_manifest.json` from those results. Each verified dispatch key maps to one GEAK callable. Several entries can reference the same artifact, digest, and entrypoint. Previously generated GEAK candidates can be replayed on the current workload before opening another generation lane.

| Field | Meaning |
| --- | --- |
| `candidate_id`, `artifact` | Candidate identity, artifact digest and entrypoint. |
| `config_id`, `case_id` | The measured cell. |
| `status`, `reason` | `pass`, `fail_correctness`, `fail_build`, `precondition_skip`, `shape_specialized` or `error`, with a reason. |
| `latency` | Median time, repeat count and variation on the frozen protocol. |
| `reference` | Stock and incumbent times on the same protocol, or why the incumbent is unavailable, plus \(r\), \(k\), \(\varepsilon_c\). |
| `harness` | Oracle digest, harness source digest, timing basis, hardware and runtime identity. |

For existing GEAK patches, reconstruct each candidate against its own recorded base and export the runnable source. Deduplicate identical source bytes by digest while preserving entrypoint, build identity and eligibility constraints. Distinct winning kernels for different signatures stay separate artifacts, and the manifest maps each signature to its own. A generated wrapper is used only when several strategies serve one signature under runtime guards (see [Selecting several strategies within one config](#selecting-several-strategies-within-one-config)). The shared `kernel_package` exporter packages the complete editable source tree under a Python entrypoint. The package digest covers its manifest, relative paths and file bytes. Frozen replay and dispatch load the same verified implementation under a private module namespace. [Multiple source files and scheduling example](../README.md#shared-search-with-multiple-source-files)

Rank correct candidates by repeated absolute time on the same config and timing basis. Require a win over the reference as defined in [Tolerances](#tolerances) and reject any material regression against stock. Keep a valid incumbent when the comparison is unavailable or the challenger fails either check. Among equivalent qualifying challengers, prefer one that already serves other configs. Record the per-config cost of sharing. Reject a merge that would hide a material per-config regression behind a good family average.

Start with exact entries. The GEAK resolver checks target, contract, and signature before dispatch. An uncovered invocation uses the workload's compatible default path. `signature_ranges` stays metadata and is not used for dispatch. Future range support requires explicit interval support, tests of endpoints, interior and ragged sizes, exact-match precedence, and rejection of overlapping ranges.

## Maintaining verified strategies across workloads

### Registry and workload snapshots

The **operator strategy registry** stores reusable implementations and their verification history across runs. A **workload manifest** stores the exact choices for one workload revision. Updating workload B can add evidence for a strategy first found in A. Only a new validated revision of A can change what A runs.

| Record | Stable identity and contents |
| --- | --- |
| Operator compatibility | Canonical operator kind and semantics, ABI, dtypes and quantization, layout, state updates, graph requirements, target and ordered signature axes. Enforce backend, adapter and task constraints before reuse. Workload-local labels and config IDs are provenance. |
| Strategy | Content digest of the runnable package, entrypoint, adapter, build and dependency identity, preconditions, exact-only restrictions and any composition guards. Keep source bytes immutable. Record originating workload, family, config, run, patch and base when available. |
| Verification | Strategy identity, compatible operator, exact named signature, frozen measurement context and receipt version. Store case-level correctness and timings, repeated samples, reference identity, source-execution evidence, guard checks and verifying workload/revision. Preserve distinct measurements and failures. |
| Workload selection | `(workload_id, family_id, revision)` plus an exact dispatch key identifies the selected strategy and supporting evidence. Keep each workload's fallback and inventory local to that revision. |

Use two lookup keys. The registry searches by operator compatibility and exact named signature, then expands to portable candidates within the same compatibility group. The resolver searches the selected workload revision by family, target, contract and exact signature. This lets two workloads use different family labels for the same compatible operator. Manifest-local IDs such as `a1` are scoped to their snapshot.

Keep verified alternatives even when another strategy wins a workload. A future run can rank them differently as cases, weights or hardware change. The registry has no universal fastest entry.

Under `args.strategy_registry_dir`, store immutable packages by content digest, verification records by evidence digest, and a versioned index mapping each compatibility key to its strategies. For each strategy, index evidence by exact named signature and measurement context. Derive IDs from canonical, versioned representations of these fields. Keep workload IDs, frequencies and search budgets outside the strategy identity. Record provenance separately so an identical import can add a verifying workload without duplicating the package. The runtime resolver needs only the workload snapshot and its packaged files.

### Lookup, replay and promotion

1. **Read a consistent revision.** Pin the registry revision and the workload's active snapshot at planning time. Validate the identity of any supplied `prior_manifest` against the same workload and family. Discover other workloads' candidates through the registry. A change in model name or config ID alone does not exclude a compatible implementation.
2. **Filter candidates.** Check package integrity, operator compatibility, adapter, build requirements, preconditions and signature restrictions. Match axis names and values together. Prefer the local incumbent, verified exact specializations and then compatible general implementations. Skip incompatible or corrupt artifacts with a recorded reason. Never promote an unresolved contract.
3. **Decide which evidence transfers.** Freeze the receiving workload's cases first. Reuse a measurement only when the strategy identity, registry lookup key, case inputs and case weights, oracle and harness digests, correctness criteria, hardware, runtime, timing basis, protocol, repeats, stock and incumbent identities and receipt version all match. Check the recorded source digests and any guard evidence. Recompute the decision with the receiving workload's tolerance. Record where the evidence originated and where it was reused.
4. **Replay when evidence differs.** A portable implementation may still be eligible on a new shape or after a runtime, case or protocol change. Run correctness and timing on the destination workload, verify the executed bytes and measure its own reference. Charge the replay budget. A failed or untested cell grants no coverage. Retain valid observations from other contexts.
5. **Merge verified results.** Admit a strategy for a signature only after successful correctness and timing verification of the exported bytes on that signature. Store immutable artifacts and evidence, deduplicating identical imports and retries. Keep failed attempts in the search report. Exclude invalidated records from future lookup while retaining their provenance. A missing or revoked artifact triggers revalidation or fallback for affected keys. Removing a config from one inventory never deletes another workload's strategy.

### Example across two GEMM workloads

Suppose A and B use the same BF16 GEMM contract, target, `N` and `K`. The table shows one possible outcome.

| `M` | A revision 1 | B revision 1 | Registry after both runs |
| --- | --- | --- | --- |
| 16 | Kernel A | Outside B's inventory | Kernel A retains A's evidence. |
| 48 | Kernel B | Kernel B | Matching evidence allows reuse. B records the source revision. |
| 256 | Outside A's inventory | Kernel C | B tests eligible portable kernels and verifies a new specialization. |
| 512 | Kernel D | Kernel E | B's cases differ. B replays D and verifies a faster E. Both records survive. |

If A later adds `M=256`, it looks up C before generating another kernel. A can reuse C's matching evidence or replay C against A's cases. B's result at `M=512` cannot replace D in A without a qualifying comparison in A. Dropping `M=48` from A revision 2 leaves B's snapshot and the registry intact.

### Importing earlier GEAK results

- **Earlier `implementation_catalog.json`.** Read its exact signature, contract, backend, lane directory and patch. Recover the matching base revision from lane provenance or an explicitly supplied source snapshot. Reconstruct in a clean workspace, export and verify the resulting callable on the destination cases. A historical stock speedup alone grants no dispatch eligibility. Report missing bases, unsupported adapters and failed reconstruction per entry, then continue normal search.
- **Existing `dispatch_manifest.json`.** Resolve revision-local files, verify digests, and translate local artifact IDs into stable strategy identities. Preserve the original workload and revision as provenance. Import matching versioned evidence through the same checks as a fresh lookup. Replay artifacts with incomplete or stale evidence. Keep the input snapshot readable throughout migration.

### Workload manifest lifecycle

Each run reads the operator inventory and cases from the current workload's `family_spec`, extracted test metadata, or invocation records. The task or adapter supplies the ABI, named signature axes, target, oracle, benchmark and compatible fallback. This interface accepts new workloads without a model allowlist. For an unfamiliar ABI, GEAK can inventory the configs and use the workload fallback while a binding and replay adapter is added. [GEAK task and family inputs](../README.md)

| Field | Meaning |
| --- | --- |
| `schema_version`, `workload_id`, `revision` | Format and workload-specific snapshot identity. |
| `families` | Operator identity, target, contract and signature axes declared by the workload. |
| `artifacts` | GEAK artifact ID, entrypoint, source digest and build identity. |
| `entries` | Family, target, contract and exact signature map to an artifact and its verification evidence. |
| `fallback` | Default workload callable and its supported contract. |

On a workload update, compare the current inventory with that workload's last revision. Carry forward still-valid entries, revalidate changed contexts, evaluate additions and omit removed keys from the new snapshot. A miss can feed the next optimization run without starting generation on the request path.

**Preserve dispatch on an unsuccessful search.** If an incumbent is retained, carry its still-valid exact entry and artifact into the new snapshot. For an externally deployed incumbent, verify that the workload's fallback actually routes the key to it. If the incumbent has become invalid, use a verified compatible fallback or leave the key explicitly uncovered. Block activation when a required key lacks a valid route. A selection report saying `retain_incumbent` alone cannot preserve runtime behavior.

**Publish safely.** Stage immutable artifact bytes and evidence before updating the registry index. Commit the index atomically against the pinned revision. On a concurrent update, reload and merge independent additions, preserving distinct evidence. An interrupted update can leave verified candidates in the registry without changing any workload's active selection.

Package each workload revision with its own verified files and validate unique keys, references, hashes and fallback coverage through the resolver. Switch the workload's active revision atomically only if its parent is still current. On conflict, reassess the newer incumbent before retrying. A failed publication leaves the previous snapshot usable. Rollback selects a previous compatible snapshot. Reclaim files only after all retained revisions and registry records release them.

GEAK ships the resolver as a small Python loader that the workload imports. The loader reads one validated manifest revision, checks target, contract and signature, and returns the entry's callable or the compatible fallback. Integrating the loader into model repositories is a non-goal of this proposal.

### Selecting several strategies within one config

Two strategies may compete for the **same exact signature**. If every invocation exposes the same relevant runtime features, keep both measurements and select one offline. If the config spans distinguishable cases, a single entrypoint can dispatch internally. For example, a GEMM contract that permits both contiguous and strided inputs is one partition, and it could select an aligned fast path and a general kernel at the same `M,N,K`. The guard must be observable at dispatch, cheap, and legal under the graph contract. A case label from the benchmark cannot serve as a runtime guard.

Family lanes retain a bounded set of independently verified candidates with complementary per-case wins, including candidates that lose on aggregate. Compose the surviving strategies behind explicit guards with a valid default. Re-run correctness and performance **through the final callable** on the original cases and weights, including guard boundaries and fallback. This captures dispatch overhead and verifies which branch ran. Publish the composition only if it beats every single surviving strategy as defined in [Tolerances](#tolerances). [Lane verification and integration](../kernel_lane.js)

## Acceptance criteria

### CPU regression scenarios for registry and specialization

| Scenario | Required result |
| --- | --- |
| A → B → updated A | Run the overlapping GEMM inventories above with distinct workload and config IDs. Check evidence reuse at 48, new search at 256, different winners at 512, and selective reuse when A adds 256. Resolve and invoke both snapshots after removing a key from A. |
| Compatibility and evidence | Change axis order, precision, ABI, graph requirements or target and check that an incompatible key cannot hit. Change cases, oracle, runtime, protocol or incumbent and require fresh evidence. Reject corrupted bytes and receipts. Count duplicate imports once. |
| Search coverage | Compare default shared scheduling, selected independent configs and `"all"`. Check that a prior hit cannot suppress required search, that an independent lane can specialize, and that exhausted budgets leave explicit reasons. Retain complementary per-case wins and measure guard overhead. |
| Earlier results | Import a reproducible catalog patch and a versioned manifest. Verify source binding and exact dispatch. Missing patch bases and stale receipts must never create an unverified entry. |
| Incumbent retention | A challenger beats stock but loses to the deployed specialization. Also simulate an unavailable comparison. Invoke the retained route through the resolver in both cases. |
| Publication and recovery | Interleave two writers, retry an import and interrupt publication before activation. Check that evidence survives, a stale writer cannot overwrite a newer winner, and rollback restores a usable revision. Run ordinary optimize, author and bake-off regressions. |

### External GPU comparison

Use six GEAK GEMM shapes, including `M=48` and `M=256`. Compare six independent per-config lanes with two initial shared lanes plus at most one follow-up. Use identical sources, cache state, GPUs, cases, per-lane budget and timing protocol. Run the cold comparison with an empty registry. Then run a second GEMM workload with overlapping and new keys against both empty and populated registries. Report exact evidence hits, fresh replays, generation lanes avoided, artifact count, per-shape latency against stock and independent search, and fallback reasons. Repeat on a reduction workload with different signature axes to check operator isolation.

Success means lower total tokens and lower total GPU time, counting generation, freeze, replay, packaging and final dispatch, while each published key passes its own oracle and shows no material regression against the per-config lanes or the workload baseline. Report wall time as well. Shared search runs generation, freeze, replay and gap filling as dependent stages, so with at least as many GPUs as configs its wall time can exceed fully parallel per-config lanes. Wall time counts as a success criterion only when the GPU pool is smaller than the config count.

## Implementation status

The current scheduler validates frozen cases, execution receipts from correctness and timing, and observed hardware and runtime before publishing an exact entry. The regression suites cover selection and publication independently of GPU availability.

| Stage | Where |
| --- | --- |
| Automatic inventory and contract preparation | [`family_prepare.py`](../scripts/family_prepare.py), [`operator_family_preparer.md`](../roles/operator_family_preparer.md), [preparation tests](../scripts/tests/test_family_prepare.py) |
| Validation, partitions, representatives, budgets, replay waves, selection, gap filling, composition decisions, manifest and report | [`family_search.py`](../scripts/family_search.py) `step`; [`kernel_workflow.js`](../kernel_workflow.js) only runs the lanes and agents each step returns |
| Freeze-only lane (`stop_after: "benchmark"`), repeated baseline, per-case candidates (`family_siblings`) | [`kernel_lane.js`](../kernel_lane.js), [`benchmark_engineer.md`](../roles/benchmark_engineer.md) `PHASE=repeat_baseline` |
| Export and generality check | [`family_exporter.md`](../roles/family_exporter.md), [`family_tools.py`](../scripts/family_tools.py) `export` |
| Replay and incumbent comparison | [`family_replayer.md`](../roles/family_replayer.md), `family_tools.py run-bound` and `identity` |
| Guarded composition | [`strategy_composer.md`](../roles/strategy_composer.md) |
| Resolver | [`geak_dispatch.py`](../scripts/geak_dispatch.py) |
| Tests | [`test_config_aware.js`](../scripts/test_config_aware.js), [`test_family_lane.js`](../scripts/test_family_lane.js), [`tests/test_family_search.py`](../scripts/tests/test_family_search.py), [`tests/test_family_tools.py`](../scripts/tests/test_family_tools.py) |

The registry pins a consistent set of observations and the active workload revision for each evaluation directory. Use a fresh directory for a new run. `prior_manifest` accepts a parsed snapshot for the same workload and family. `prior_manifest_dir` locates revision-relative files. Legacy `implementation_catalog.json` inputs use `legacy_catalog` and `legacy_sources`. [Registry and rollback](../scripts/family_registry.py) · [Lifecycle tests](../scripts/tests/test_family_registry.py)

An incumbent Python package or module requires a deployed file, content digest, editable source path and entrypoint. Timing controls include `noise_k` (default 2), `noise_repeats` (default 3) and `min_improve` (default 0.02).

The six-shape GEMM and independent reduction experiments described above are external GPU acceptance checks. The in-tree regressions exercise family scheduling, artifact replay, publication and exact dispatch on CPU.

## Non-goals and open questions

Non-goals:

- Range dispatch. Entries stay exact until the range requirements above are met.
- Integrating the resolver into model repositories.
- Standalone native builds, precompiled binary packages and competition across requested backends.
- Reusing Artemis manifests, kernels or tuning parameters.

Open questions:

- The sampling policy for symbolic shapes when the caller gives no values of interest.
- Whether the defaults \(r = 3\) and \(k = 2\) hold up on noisy small-shape benchmarks.
- How long to retain superseded registry evidence and inactive workload revisions.
- Whether the default `max_lanes` and `replay_budget` fit families with many configs or many partitions.
