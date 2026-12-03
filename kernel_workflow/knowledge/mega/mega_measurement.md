# Mega measurement guide

Every mega role gets this file as `MEGA_MEASUREMENT_GUIDE`. It never changes how a candidate is scored: the
paired, rank-max end-to-end A/B against the frozen baseline is the only number that ranks anything. A number
you did not measure is omitted, never estimated or zero-filled.

| role / phase | section |
|---|---|
| `benchmark_engineer`, PHASE=`setup` | §4.1 |
| `verify_engineer` (`verify`), `director` (`select_mega`) | §4.2 |
| engineer (`optimize`), self-check and fast A/B | §4.3, §5 |
| anyone reading a positive-control verdict | §6 |

---

## §4 Graph contract runner (the generic `GRAPH_CONTRACT_TOOL`)

By default `GRAPH_CONTRACT_TOOL` is `scripts/mega/generic_graph_contract.py`. The runner knows nothing
about the operator. It owns the measurement:

- graph-captured accuracy per case (relL2, rank-max);
- replay liveness with fresh inputs on every replay;
- per-capacity (`_mtpr<M>`) cases, with fallback allowed only where declared;
- a cross-bucket switch test (every operator and size interleaved, graph and eager, ragged ranks);
- a repeat-same-input bitwise check per operator;
- path-marker activation on every rank;
- launches per forward;
- rank-max graph timing;
- a hang watchdog that names the stuck phase.

All operator knowledge lives in one task-owned **contract adapter**,
`EVAL_DIR/commandment_tools/graph_contract_adapter.py`, written once at setup. The protocol
(5 functions) is in the runner's docstring:

- `setup()`
- `build(capacity)`
- `make_inputs(tokens, route, iteration)`
- `forward(op, inputs)`
- `reference(inputs)`
- `cleanup()` (optional)
- `RAGGED = True` (optional) when `make_inputs` works with a different token count on each rank.
  Set it whenever the official test or bench supports per-rank token counts.

### 4.1 benchmark_engineer, PHASE=setup: write and prove the adapter

1. **Write the adapter from the task's own test/reference code.**
   - Load test helpers (reference, weight preparation, distributed setup) **by file path from the
     frozen tree** `EVAL_DIR/baseline`, using `importlib.util.spec_from_file_location`, never from a
     candidate tree. That way a candidate can never change its own reference.
   - Import the operator class normally. It resolves to the tree under test, because the runner puts
     `--candidate-tree` first on `sys.path`.
   - `build(capacity)` uses the official test's sizing convention. A `_mtpr<M>` guard is capacity `M`.
   - `make_inputs`:
     - accepts every route named in the guard ids (`<tokens>_<route>[_mtpr<M>]`);
     - is deterministic per (rank, tokens, route, iteration);
     - iteration 0 gives the canonical inputs, and every later iteration gives different values with
       the same shapes and dtypes.
   - `forward` returns this rank's valid output rows. `reference` returns the same rows.
2. **Prove it on the frozen tree, in one lease.** Use the COMMANDMENT environment and the lease
   wrapper:
   `torchrun --standalone --nproc_per_node=<ranks> $SKILL_DIR/scripts/mega/generic_graph_contract.py --self-test
   --candidate-tree $EVAL_DIR/baseline --runtime-file <adapter> --accuracy-cases <REQUIRED_ACCURACY_CASES>
   --routes <all guard routes> --mtpr-cases <tokens of every _mtpr guard> --target-guard <first TARGET_GUARDS entry>
   --switch-rounds 2 --control-env <baseline switch-off KEY=VALUE>
   --import-modules <CANDIDATE_IMPORT_MODULES> --json-output $EVAL_DIR/graph_contract_selftest.json`.
   - Require `self_test_pass: true`, with every accuracy and replay row passing.
   - Record `switch_test.status` and every `determinism` row. If the **frozen baseline** fails the
     switch test, the test cannot gate candidates: record the failing step in COMMANDMENT and add
     `--switch-advisory` to the §4.2 command (the result is then reported, not gated). If the
     frozen baseline is not bit-exact on repeated input, do not add `--require-deterministic`.
   - For reference: on an 8-rank operator of this size, a self-test typically takes about a minute.
3. **Record it.** Add a `## GRAPH_CONTRACT` section to COMMANDMENT with:
   - the adapter path and its sha256;
   - the routes;
   - the self-test JSON path;
   - the §4.2 command with the run's values filled in.

   The adapter is immutable from then on, like COMMANDMENT.
4. **If it fails.** If the self-test does not pass within about 30 minutes:
   - do not ship a half adapter: `mv` it to `graph_contract_adapter.py.broken`;
   - say so in COMMANDMENT.

   Verification then uses the COMMANDMENT correctness command. Nothing else in setup depends on
   the adapter.

### 4.2 verify_engineer (verify) and director (select_mega): the candidate claim

**When this command applies.** Use it when both hold:

- the adapter exists;
- its sha256 equals the COMMANDMENT record.

In that case it **replaces** the role's `GRAPH_CONTRACT_TOOL` command line and is the `--adapter`.
Otherwise take the role's
empty-tool branch (the COMMANDMENT graph-capable correctness command for every required case and
replay count). Say which branch you used.

```
torchrun --standalone --nproc_per_node=<ranks> GRAPH_CONTRACT_TOOL --candidate-tree "$WS"
  --runtime-file EVAL_DIR/commandment_tools/graph_contract_adapter.py
  --accuracy-cases <REQUIRED_ACCURACY_CASES> --liveness-cases <REQUIRED_ACCURACY_CASES>
  --routes <COMMANDMENT GRAPH_CONTRACT routes> --replays <GRAPH_CONTRACT_REPLAYS>
  --mtpr-cases <as the role derives them> --mtpr-fallback-max <as the role derives it>
  --target-guard <first TARGET_GUARDS entry> --fallback-capacities <see below>
  --switch-rounds 2 [--switch-advisory, only if COMMANDMENT says so]
  --rtol <ACCURACY_THRESHOLD> --frozen-baseline-ms <BASELINE_PER_CASE latency of the first TARGET_GUARDS entry>
  --min-speedup <MEGA_MIN_SPEEDUP or 1.0>
  --path-marker <candidate ACTIVATION marker> --activation-env <each candidate switch KEY=VALUE>
  --control-env <BASELINE_ACTIVATION switch KEY=VALUE> --launch-target <LAUNCH_TARGET>
  --import-modules <CANDIDATE_IMPORT_MODULES, comma-separated> --hang-timeout-s 600
  --json-output "$VERIFY_DIR/graph_contract.json"
```

**Fallback buckets.** `--fallback-capacities` lists the capacities (`_mtpr<M>`, or the shared
capacity) of the buckets the candidate's own notes declare as honest baseline fallbacks. A capacity
that belongs to the target guard is never a fallback; the runner refuses it. Leave it empty when the
candidate declares none. A fallback bucket still has to pass accuracy, replay, the switch test and
its regression floor in the scored A/B.

**Launch target.** `--launch-target` is a ceiling: fewer launches per forward pass, more fail.

Run it in one lease with the COMMANDMENT environment (`$WS` first on `PYTHONPATH`) and an outer
wall timeout.

**Reading the JSON:**

- **Claim status.** `claim_complete: true` exactly when `claim_blockers` is empty. Exit 1 with
  blockers is incomplete evidence to report, not a harness crash.
- **Evidence rows.** Copy these unchanged as your evidence:
  - `accuracy_results` and `replay_results` rows;
  - per-rank `activation` / `mtpr_activation`;
  - `launch_count`.
- **Shape adaptivity.** Quote `switch_test` (status, steps, `failed_step` if any), the
  `determinism` rows, `target_activation`, and `launch_count_by_capacity`. A `switch_test_failed`
  blocker means one path corrupts another; it is a correctness failure of the candidate.
- **Hangs.** `hang_phase` means liveness failed in that phase. Quote it verbatim; it is the
  cheapest hang localization you will get.
- **Timing.** `paired_readings`, `absolute_speedup` and `incremental_switch_speedup` are in-process
  graph timings. They are diagnostic only; the scored number stays the COMMANDMENT paired A/B. Report
  any disagreement over 5% and any `denominator_mismatch`.
- **Adapter integrity.** `adapter_sha256` different from the COMMANDMENT record voids the run.
- **Resources.** `--resource-evidence` is not gated here. Do not build a Skill resources file.

### 4.3 mega engineer: optional self-check

Before handing off, you may run the §4.2 command on your own candidate with `--replays 30`. It
catches accuracy, replay and activation failures early, and the watchdog names the phase of a hang.

Never edit the adapter. If the adapter cannot drive your candidate (for example, a changed
constructor or call signature), your candidate broke the operator's interface; fix the candidate.

## §5 Fast paired A/B while iterating (`MEGA_AB_TOOL`, mega engineer)

`MEGA_AB_TOOL` times arms against each other in CUDA graphs: one torchrun job per arm and pass,
rotated arm order, rank-max graph time, the paired delta against the first arm, an output relL2 /
bit-exact screen against the first arm, and `[megamoe] path=` marker counts per leg.

```
python3 $MEGA_AB_TOOL --tokens <T> --mtpr <M> \
    --arm base=<frozen tree> --arm cand=<candidate tree>#<switch>=<value> \
    --expect-path cand=MEGA --passes 3 --work-dir $EVAL_DIR/ab_<tag> \
    --jit-root <a directory outside every tree> --json-output <file>
```

- Wrap it in the GPU lock like every GPU command; give each arm only the switches the candidate
  reads.
- Graph timing noise is about ±1 µs. Keep a change only after at least 3 passes with a consistent
  sign; below about 1 µs use at least 5.
- It is for choosing what to keep. The score still comes from the workflow's paired A/B and the
  graph contract (§4.2).

## §6 Positive control verdicts

The positive control (a change with a known effect of `lo..hi`%) must pass before any candidate is ranked;
until then every number, including 1.000x, is uninterpretable: fix the harness, not the kernel. It passes when
it ran (`switch_present` true, the two arms ran different code), has the expected sign in every pair, reads at
least half the smallest expected effect and at most `implausible_pct` (default 2x the band), and is at least 3x
the worst null pair, with at least 5 control and 8 null pairs. Typical failures: a reading near 0 is usually an
absent switch or two arms sharing one JIT cache entry; a wrong sign is a wiring error (arms swapped, wrong guard
or binary); an effect under 3x the worst null pair needs a quieter interleave or a larger injected cost.
