# Fusing into one persistent kernel (Fuse phase)

StageAuthor hands over one FlyDSL device function per stage, each of which has passed L0 (`stage_author.md`). Fuse packs them into
**one persistent kernel**: each rank launches it exactly once per decode step, stages hand off to each other inside the kernel, and the TP all-reduce
also happens inside the kernel; the class rebinding in `kernel_src/mk_adapter.py` then replaces the native layer. The Fuse output is the seed for Optimize: it must be
correct (L1) and may be slower than native.

route=direct (one agent writes the whole layer directly, without StageAuthor) uses the same copy workspace, gate, and install mechanism (with its own FUSE_DIR
`<eval_dir>/direct/<kind>`); for the differences see
`direct_layer.md` and PHASE=direct in `roles/fusion_engineer.md`: `fuse_gate.py prepare --direct` (stages that match a template are
pre-filled) and `check --phase direct` (no L0; adds probe, ISA resources, and `template_drift`).

Related files: `roles/fusion_engineer.md`, `layer_author.js` (Fuse section), `knowledge/persistent_kernel_primitives.md`,
`runtime/mk_runtime/`, `scripts/fuse_gate.py` (new); for how the layer task directory is frozen, see `references/layer-ut.md` in kernel-ut.

## 1. Design-time problems (all resolved as described here)

The orchestration at design time already had Fuse: a single `fusion_engineer` agent wrote directly into `kernel_src/` of the layer task directory,
self-reported `fused` / `correctness` / `speedup` / `launches_per_layer`, and the JS only checked `fused && correctness contains pass`.
Comparing against the layer task directory and the StageAuthor outputs:

| # | Problem | Evidence | Consequence |
|---|---|---|---|
| 1 | L1 PASS does not show the kernel is computing anything | The `mk_adapter.py` generated at Freeze is just `super().forward(...)`; the adapter falling back to the native path is legal (for ineligible calls) | Editing only notes without writing a kernel, or an adapter that always takes the fallback, still passes L1, with speedup ≈ 1 |
| 2 | Every conclusion is self-reported | The JS reads only the agent's return value | Nobody re-checks `launches_per_layer` or `stage_regression` |
| 3 | Writing directly in the oracle directory | `LAYER_TASK_DIR/kernel_src/`, next to the pinned unittest / cases / meta | If the oracle is broken, the unittest just refuses to run and the mess must be cleaned up by hand; half-finished work from a mid-run failure stays in the deliverable directory |
| 4 | L0 regression cannot be run | The role requires "re-run each stage's unittest using the device function in the fused source", but nothing defines how to wire the fused source into the stage directory | In practice it is not done; bugs at stage handoffs only show up in L1 as whole-layer error |
| 5 | Task too large, done in one shot | One agent must simultaneously inline 9 stages, allocate CUs, do mailbox handoffs, two in-kernel all-reduces, the KV write, and the adapter | Nothing is left on failure; there is no verifiable intermediate milestone |
| 6 | STAGES has no slot for the device function | The old JS only passed the workspace | Now added in StageAuthor as `device_function` / `entry` (`stage_author.md` section 7) |

Problems 1–4 determine whether a wrong result can be detected; problem 5 determines whether the kernel can be written at all.

## 2. Flow

```mermaid
flowchart TD
    A["StageAuthor: every stage passes stage_gate<br/>STAGES[]: workspace, device_function"] --> B["fuse_gate.py prepare<br/>FUSE_DIR/workspace = copy of layer task directory<br/>kernel_src/stages/ holds each stage's source"]
    B --> C["fusion_engineer: milestone 1 chained<br/>one launch per stage, adapter calls them in order<br/>L1 PASS → commit"]
    C --> D["milestone 2 persistent<br/>one @flyc.kernel, CU partitions, mailbox, in-kernel all-reduce<br/>L1 PASS → commit"]
    D --> E{"fuse_gate.py check<br/>oracle untouched, L0 regression, L1 re-run,<br/>hollowed kernel must FAIL, rocprof launch count"}
    E -- pass --> F["fuse_gate.py install<br/>install kernel_src/ back into layer task directory and commit → Optimize"]
    E -- fail --> G["hand gate problems back to fusion_engineer for one more fix"]
    G --> E
    G -- still fails --> X["fuse_failed (FUSE_DIR kept as-is)"]
```

## 3. Working directory: write in a copy, install back after passing

`fuse_gate.py prepare --task <layer task> --stages <STAGES.json> --out <FUSE_DIR>`:

- `FUSE_DIR/workspace/` is a copy of the layer task directory (`_cand_overlay` and `_baseline_random*` are not copied; `cache/` (the synth_ref
  live reference, not pinned; linking it avoids regenerating it) and `reference_io/` (digests) are symlinks to the layer task, the latter verified
  via `meta.integrity`; `layer_weights/` exists only in dump tasks from the dev tree, not in UT-lite tasks). The original stub adapter and
  `mk_runtime/` in `kernel_src/` are kept.
- Each stage's `kernel_src/` from its StageAuthor workspace (excluding `mk_runtime/`) is copied **flat** into `kernel_src/`:
  `mk_stage.py` is renamed to `mk_stage_<id>.py`; `stage_<id>.py` and other modules keep their names. Flattening lets the author's
  `from stage_<id> import ...` work unchanged. If two stages have helper modules with the same name but different contents, prepare fails; rename them in the stage first.
- Generates `kernel_src/mk_stages.py`: `RUN = {stage id: mk_stage_<id>.run}`, which the chained milestone can use directly.
  The stage list (entry module, device function, source workspace) is written to `FUSE_DIR/prepare.json`.
- Writes `kernel_src/mk_kv_layout.json` (`{"cache": "contract", ...}`, with the Contract's `kv_strides` attached for reference; R5): this kernel reads and writes the KV cache using the Contract's
  `kv_write.layout.kv_strides` (constants, pages with block outermost), so the layer task's harness (the `mp_harness` vendored since R5) gives its
  **candidate legs** (L1, hollow, census, probe) a cache in the Contract layout (an ordinary block-outermost tensor); native legs (reference, native timing) still use the task's
  replay layout (for lite prefix tasks = the engine core's layout, e.g. K/V outermost for ROCM_ATTN). Do not delete it; `--from-layer-task`
  does not write it (an installed kernel_src already carries it). If the file is missing or the task's harness predates R5, `fuse_gate check` emits a warning (the verdict is unchanged).
  Note: the whole candidate process uses the Contract layout, including calls where the adapter falls back to `super().forward` (on Qwen-style layers with ROCM_ATTN this is the Triton fallback;
  numerics are still within tol, but the timing is Triton's).
- Writes `kernel_src/mk_guard.json` next to it (V3, `docs/handback.md` §4.1): the framework stamp (`meta.framework`) and the tensor specs of
  the KV caches / block tables (from the Contract's decode_attention `template.deploy` strides and `kv_write.layout`, else `facts/kv.json`
  with the page stride free above one page). The adapter's line `guard.admit(self, _KS, lambda: {...}, init=lambda: self._mk_init(...), group=lambda: <TP cpu group>)`
  plus `guard.call(self, _KS, run, native)` for the kernel path (`roles/fusion_engineer.md`) checks
  the installed framework and the tensors against it and against `mk_kv_layout.json` once per layer instance; a refusal is the native path.
  `fuse_gate check` records `guard` in gate.json (calls, spec, per-leg runtime decisions; a warning without the call) and never fails on it.
  U5 / U3.2: `mk_guard.json` also carries `weights` (every weight / buffer path the kernel reads with the dtype / shape /
  strides it was built for: the Contract stages' `weights` + the kernel_src's `*_PATH` constants, looked up in
  `layer_weights/rank*.json`, plus the adapter's `MK_GUARD_WEIGHTS`); the adapter passes its lazy init as
  `guard.admit(..., init=..., group=<TP cpu group>)` and runs the kernel path through `guard.call`, so a missing weight
  path, an init exception or a failed first launch is a refusal (native) agreed by every TP rank, never a crash. Each rank prints one `[mk_guard] {"event": "engaged"|"refused",
  ...}` line on its first layer call (`docs/handback.md` §4.1); check records them as `guard.engagement` (record only).
  W5: check also records `guard.weights_scan` (the weight paths the adapter / kernel_src read in code, by static scan
  and, in the GPU legs with `MK_GUARD_RECORD_READS=1`, at run time, against `mk_guard.json` `weights`; a missing one is
  a warning); collectives init runs on the guard's group are pre-agreed (a rank failing before its PeerGroup exchange
  no longer hangs the others; `admit(..., connect=)` splits them out), and a refused init closes the PeerGroups it
  built that no module-level cache still shares.
- `git init` and commit as "layer task + stages imported"; after that, one commit per milestone, so the state is readable on failure.

The agent writes only in `FUSE_DIR/workspace/kernel_src/`. After the gate passes, `fuse_gate.py install` copies `kernel_src/` back to
`LAYER_TASK_DIR/kernel_src/` (the layer task directory is not a git repo; the original `kernel_src/` is kept next to gate.json as
`prev_kernel_src_<time>/`). install only accepts a complete (non-`--quick`) passing gate, and checks that the
`kernel_src_sha` recorded by the gate matches the current workspace. Optimize takes its seed from the layer task directory (`seed_src/` from `fuse_gate.py optimize-task`,
`optimize.md` section 3).

## 4. Output layout

```
kernel_src/
  mk_adapter.py      class Mk<LayerClass>(<LayerClass>): forward signature identical to native
  mk_<kind>.py       persistent kernel: one @flyc.kernel; build(width) returns an @flyc.jit launcher
  mk_stages.py       RUN = {stage id: run(layer, **inputs)}: launches the same device function per stage on its own (for L0 regression)
  mk_stage_<id>.py   host entry of each stage (from StageAuthor's mk_stage.py)
  stage_<id>.py      device function source of each stage (may be changed during fusion; any change must pass L0 regression)
  mk_runtime/        verbatim copy of the shared runtime
```

- **Each device function has exactly one copy of its source.** `mk_<kind>.py` gets the device function via `from stage_<id> import stage_<id>`
  and does not define a function of the same name itself; `mk_stage_<id>.py` takes it from the same module. The gate checks this statically (section 6), so that what L0 regression tests
  is the very code in the fused kernel.
- **Adapter routing**: if the width is in `WIDTHS`, the call is decode-only, and no refusal condition holds, take the monokernel; otherwise `super().forward(...)`.
  The decision may only use information that is identical across all ranks (shape, dtype, config); otherwise one rank falls back while another launches, and both wait until the deadline.
  On the first eligible call (not during graph capture), build the `PeerGroup`, weight views, and compiled launcher.
- **attention / KV**: the adapter takes attention metadata from the framework's forward context (vLLM: `get_forward_context()`) and passes the
  addresses of the KV cache, slot mapping, block table, and seq lens to the kernel; the KV write happens inside the kernel, in the same format as native.
- **launch epoch**: all tags, barrier targets, and double-buffer halves are derived from the `seq` obtained from `launch_begin`, not from a step number passed from the host;
  only then is graph replay correct (`persistent_kernel_primitives.md`).

## 5. Two milestones

Writing the persistent kernel in one step is too risky (problem 5). The role works in two steps, each requiring L1 PASS and a commit:

1. **chained**: `mk_adapter.forward` calls `mk_stages.RUN[...]` in order, one launch per stage, with stages handing off through device-memory tensors.
   This verifies: adapter routing and arguments, how attention metadata is obtained, the KV write, the data interfaces and dtypes between stages, and per-rank sharding under TP.
   None of these issues relate to persistence, so they are solved first in the simplest form.
2. **persistent**: replace chained's launch sequence with the single kernel in `mk_<kind>.py`: assign workgroups to stages per `cu_plan`,
   switch handoffs to mailboxes and all-reduce to `allreduce_sum`, and give every wait a deadline. The adapter only changes the few launch lines.

Both steps share `mk_stages.py` and each `stage_<id>.py`, so when persistent goes wrong you can always fall back to chained to compare intermediates.
The gate only accepts persistent (`launches_per_layer == 1`); a result that only reaches chained is treated as `fuse_failed`, but the commits are kept
(section 9 has an alternative).

## 6. Acceptance: `fuse_gate.py check`

Same idea as `stage_gate.py`: the JS launches it with `runOnce`, and the verdict comes only from the script.

```
python3 fuse_gate.py check --task <layer task> --workspace <FUSE_DIR>/workspace --stages <STAGES.json> --out <FUSE_DIR>/gate.json
```

| Item | How it is checked | Guards against |
|---|---|---|
| oracle untouched | Everything in the workspace except `kernel_src/` is byte-identical to the layer task directory (`layer_weights/` and `reference_io/` only via `meta.integrity`); no new `.py` outside `kernel_src/`; `meta.integrity` verification passes | Editing unittest / cases / meta |
| Shape | `candidate_bind.file` defines the class `candidate_bind.impl_attr`; `mk_<kind>.py` has at least one `@...kernel` function; `mk_stages.py` defines `RUN`; for every stage with a device function, `mk_<kind>.py` imports `stage_<id>` from `stage_<id>.py`, does not define it itself, and uses it; `mk_runtime/` matches the shared runtime; some source imports flydsl | Problem 4; two diverging copies of source; private runtime edits |
| Static bans | `stage_gate`'s import / torch rules apply to `kernel_src/` (tensor-method rules only check the host entries `mk_stages.py` and `mk_stage_*.py`); the adapter may import the framework and call `super().forward`, but calls on `self` may only reach its own methods or tensor metadata (`self.mlp(...)` and `self.self_attn.o_proj(...)` are not allowed); a desc shim vendored under `kernel_src/mk_shims/` byte-identical to the shared `layer/shims/` copy gets the adapter's rules (it reads framework objects), any other file there the usual ones; a desc kernel (`mk_guard.json` `desc`) also: the adapter calls `desc.variant`, passes `desc=` to every `guard.admit`, never launches the entry module imported directly (`K.build` / `K.kernel_name`), the entry reads `__mk_desc_tag__`, `WIDTHS` within `supports.width`, `numerics` the build's all-reduce rounding ([desc.md](desc.md)) | Native computation hidden in the adapter |
| L1 re-run | Run the full layer unittest in the copy (fresh `FLYDSL_RUNTIME_CACHE_DIR`); it must PASS; speedup is taken from here | Self-reported PASS |
| Hollowed kernel | In the copy, replace the bodies of all `@...kernel` functions in `mk_<kind>.py` with `pass` (keeping docstrings) and run `--correctness`: it must not PASS | Problem 1: output not coming from the kernel (adapter took the fallback or a bypass) |
| Launch count (census) | In the copy, start two separate legs (native, candidate), each rank wrapped in `rocprofv3 --kernel-trace`: for each timing case, capture one step with the harness's `capture_agreed` and replay it 5 times between two sentinel kernels (`torch.cuda._sleep`); total kernels in the window ÷ 5 = kernels per replay. Then a harness phase per case: the same call with the layer swapped for a stub that launches nothing (`fuse_gate._HarnessStub`), so its window is exactly the harness's own per-call ops H. After subtracting the native leg's H (exact names and counts) the candidate must have exactly 1, not named like an op of H and not a kernel of the native leg's remainder | Problems 1 and 2: multiple launches, native kernels mixed in |
| L0 regression | For each stage: copy the stage directory, replace `kernel_src/` with the workspace's `kernel_src/` plus an `mk_stage.py` (`run = mk_stages.RUN[id]`), run `--correctness`; it must PASS | A stage broken during fusion |

Execution order: oracle → shape → static (CPU; stop as soon as one fails) → L1 (stop if it fails) → hollow → census → L0. `--quick`
skips L1 and L0, for Optimize's verify.

The same script is also used by Optimize: `--phase fuse|optimize` only changes whether L0 regression must pass and whether `mk_stages.py`
must exist (`optimize.md` section 4).

Outputs `gate.json`: `ok`, per-item results, speedup, `launches_per_layer`, each stage's L0 verdict, log paths;
stderr prints `FUSE_GATE: PASS|FAIL`. For one dense layer, estimate 15–25 minutes (about 10 minutes of L0 for 9 stages, two L1 runs, one profile).
Decode only (K3): a task with a non-decode case (`ut_manifest.json` `layer_cases[].regime` or `freeze_spec.json` `kf.cases[].step_type`)
fails with a `decode_only:` problem before any leg runs; the task's `kf.excluded_step_types` (from-kf) is copied to `gate.json`
`excluded_step_types` when non-empty (informational; `ok` / speedup unchanged).

- The hollow check and the launch count together answer "the whole layer really is computed by this one kernel". Both only cover the widths in `WIDTHS`;
  falling back to native at other widths is legal, and the switch-over boundary is checked by `handback.py check`.
- The census does not use the unittest's trace: the unittest's two legs are in the same process tree, the harness itself also issues flush and copy kernels, and
  eager calls clone arguments, so counting is done on graph replay. A graph is not only the layer: the SGLang harness's forward launches its own per-call ops inside it (scratch fill, prev_topk mapping and unchanged check); the harness phase measures them and they are subtracted (direct_layer.md, census). rocprofv3 (1.1.0) has been confirmed to trace kernels inside graph
  replay. One graph launch may map to multiple `Correlation_Id`s (the dense native layer has 18 kernels per replay, recorded as two ids, 8 + 10),
  so the count is total divided by number of replays, not grouped by id; otherwise a candidate issuing 2 kernels could be split into two groups of 1 each and wrongly pass.

## 7. Failure and repair

- When the gate fails, its `problems` are handed back to `fusion_engineer` as `GATE_FEEDBACK` (PHASE=fuse, same FUSE_DIR, continuing from the last
  commit); after one fix the gate runs again. If it still fails, the result is `fuse_failed`, with the gate's problems as the reason.
- When the agent itself reports `fused: false` (e.g. stuck at persistent), the gate is not run; the result is directly `fuse_failed`.

## 8. JS changes (implemented)

- Fuse section (`fuseInCopy`, mode=fuse): `fuse_gate.py prepare --force --stages '<JSON>'` (runOnce) → `fusion_engineer`
  (inputs add `FUSE_WORKSPACE`, `PREPARE_JSON`, `FUSE_GATE`, `GATE_PHASE`, `MK_SKILLS`) → `fuse_gate.py check --phase fuse`
  (runOnce) → on failure, the problems are handed back as `GATE_FEEDBACK` for one fix (`fuse_gate_fixes`, default 1; label gets `:fix1`,
  gate written to `gate_r1.json`) → on pass, `fuse_gate.py install` (runOnce). A rejected prepare / install also counts as `fuse_failed`.
- The JS cannot write files, so `--stages` is passed JSON directly (`fuse_gate.py` accepts either a path or JSON text).
- The gate's GPU checks are scheduled on this run's TP group: command prefix `GPU_LOCK=… GPU_POOL=<leaders> MK_TP_GROUPS=…`,
  not the GPUs recorded at Freeze in the layer task's `freeze_spec.json`.
- `seed_speedup`, `launches_per_layer`, and `native_launches_per_layer` in `out.fuse` come from the gate; the agent's self-reported speedup
  is recorded only as `agent_speedup`.
- `FUSE_SCHEMA` adds `milestone` (`chained` / `persistent`) and `gate` (the gate the agent ran itself, for reference only).
- JS tests (`tests/test_layer_author.js`): order prepare → fuse → gate → install; gate fails once and is then fixed;
  still fails after the fix; agent `fused:false`; prepare rejected; install rejected.

## 9. Open questions

- **What to do when only chained is reached.** Default is `fuse_failed`. An alternative is an `allow_chained` parameter: chained also proceeds to Optimize,
  with the task requiring the optimization loop's `algorithm` direction to merge the launches. Chained has about as many launches as native and has no delivery value on its own,
  so the recommendation is to keep it off by default and turn it on only for debugging.
- **How trustworthy `cu_plan` is.** The Contract's `cu_plan` is an agent estimate; Fuse may change it, but must give the actual allocation in the notes.
- **Partial buffers for multiple TP all-reduces.** Dense has two reductions, o_proj and down; when they share one `PeerGroup`, each uses its own
  buffer and `xrank_index`; do not share `slot_elems`.

## 10. Test plan

Start on dense (9 stages, two all-reduces), provided StageAuthor passes the gate on all dense stages.
Before that, the gate itself can be built first: use a "native chained version" (`mk_stages.RUN` calls each stage's native function directly, and the adapter calls them in order)
to verify the wiring of L0 regression and the L1 re-run; use the frozen task's stub adapter to verify that the hollow check and launch count mark it FAIL.

## 11. Status

| Item | Status |
|---|---|
| This design | Written (this document) |
| `fuse_gate.py` (prepare / check / install / walkback) and unit tests | Implemented; `tests/test_fuse_gate.py` passes (including `--kernel-src`, walkback stopping at the seed, `--install`, inline stages, JSON output on failure) |
| Census on GPU (dense stub adapter, GPUs 4–7) | Passed: 4 ranks × 2 cases all captured and traced successfully; native and candidate both have 18 kernels per replay, verdict FAIL (as expected); about 94 seconds |
| L1 / hollow / L0 on GPU | Passed on a real fused kernel: MiMo full_moe (vLLM; SGLang with 9 stages, L0 / L1 PASS, hollow FAIL, census 1 launch/layer, installed; SGLang support is experimental) |
| `roles/fusion_engineer.md` rewritten per sections 3–5 (copy, two milestones, `mk_stages.py`, gate feedback) | Rewritten; PHASE=direct added later |
| JS Fuse section and tests | Implemented; all JS tests pass |
| route=direct reuse (`prepare --direct`, `check --phase direct`, `extract`) | Implemented, see `direct_layer.md`; 3 layer kinds of DeepSeek-V4-Flash installed |
