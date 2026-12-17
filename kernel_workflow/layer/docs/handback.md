# L4 handback

After walkback, `layer_author` packs the layer task's results into the format of the KF handback template and hands them back (design v3 §7, D4).
The script is `scripts/handback.py`; the original template is in `knowledge/handback_template/` (verbatim as sent by KF, unmodified).

Related files: `scripts/handback.py`, `scripts/contract_stage.py` (`finish` checks refusals), `scripts/fuse_gate.py`
(walkback / install records, `tree_sha`), `roles/layer_architect.md` (writes `refusals.json`), `layer_author.js` (caller).

## 1. Commands

```bash
python3 scripts/handback.py pack  --task <frozen layer task> --eval-dir <eval_dir> \
        --accept <walkback --out directory> --out <eval_dir>/deliverables/<short_name>/handback [--contract C]
python3 scripts/handback.py check --handback <handback directory> --task <frozen layer task> [--gpu [--work W] [--fallback-tol X]]
```

Both commands print a single line of JSON and exit 0 on success, 1 otherwise. The JSON from `check` contains `ok`, `problems[]`, `warnings[]`,
`refusals_added[]`, `lhbnc`, `gpu`. When `check` fails, `layer_author` returns `status=handback_failed`, and all outputs are kept.

## 2. Handback directory

| File | Contents | Source |
|---|---|---|
| `kernel_src/` | Includes `mk_adapter.py` (`meta.candidate_bind.file`), the fused kernel `mk_<kind>.py`, `mk_runtime/`, etc. | The `kernel_src/` currently installed in the layer task (see section 3) |
| `support.json` | The 9 keys of the template: `phases`, `widths`, `max_context`, `tp`, `ep`, `required_gpu_count` (ours, next to `tp`; section 4.2), `dtypes`, `layers`, `refusals`, then our 2 extension keys `framework`, `kv_layout` (V3, section 4.1) | Frozen parameters + Contract + refusals (section 4) + `meta.framework` + `kernel_src/mk_kv_layout.json` / `mk_guard.json` |
| `init.py` | `prepare(ctx)` | The template's notes + `mk_runtime.guard.prepare` (the framework check) + import of the fused module (section 5; currently no warm-up launch) |
| `ut_result.json` | The result of the gate that accepted this kernel_src, `kernel_src_sha256` (+ `gated_kernel_src_sha256`, `delivery_rewrite` when pack rewrote the locator, section 3.1), top-level `required_gpu_count` (= `support.json`'s) | gate.json + the task's `run/ut_result.json` |
| `notes.md` | The template's four headings: which kernels were fused, key design, accuracy, unsupported cases | `stages.json`, gate, refusals; the "key design" section is left for the agent to fill in |
| `handback.json` | sha256 of every file, source of every file, full refusal records, LHBNC verdict, `freeze_regime` / `deploy_regime` / `deploy_regime_source` / `deploy_regime_check` (section 2.1) | Added by us; KF may ignore it |

### 2.1 Freeze regime and deployment regime (A3)

A task may be frozen under another regime than the one the model is deployed with (`init` / `from-kf --deterministic`,
`--env`, `--drop-flag`, `--serve-flag`; `e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut/references/layer-ut.md`
§2): the UT, every gate and the speedup run the **freeze regime** (`meta.regime`), deterministic so that the native
layer can be the oracle. `pack` writes both into `handback.json` (`regimes_of`): `freeze_regime` = `meta.regime`
serve_flags / env, `deploy_regime` = `meta.deploy_regime`, else `freeze_spec.json` `deploy_regime` / `kf.deploy_regime`,
else (a task frozen before A3) the freeze regime, with `deploy_regime_source` naming which; `pack`'s JSON returns
`deploy_regime` too, and `notes.md` says so under accuracy when the two differ.

The land and the serving A/B (e2e, KF) **must run the deployment regime** (`handback.json` `deploy_regime`: its serve
flags and env, the overlay installing `mk_adapter.py` per `candidate_bind`), on both legs (native and installed), so
the A/B measures what is deployed; the layer harness itself launches no deployment. The kernel is gated under the
freeze regime only. Under the deployment regime the native layers around it are not deterministic (AITER MoE /
linear), so the A/B checks output agreement statistically, never bit for bit, and reports its speedup against the
deployed native (the gate's speedup is against the freeze regime's native). Switches of native backends the kernel
replaces inside the layer (AITER MoE / linear) do not change what the kernel computes; a switch outside the layer that
the UT does not model (prefix caching: the model runner copies state checkpoints at block boundaries) is covered by the
A/B's output check only, so the A/B must run on the deployment regime and its agreement is the evidence that the
kernel runs correctly there.

**Not checked by the layer harness.** No gate, `verify_freeze` or smoke leg runs the candidate under the deployment
regime (its native is nondeterministic there, BASELINE_NOISE 60.99 for GLM-5.3 layer 4 under AITER, and its reference
would have to be rebuilt for that regime). `handback.json` `deploy_regime_check` says so explicitly: `{"status":
"same_regime"}` when the two regimes are equal (the gates ran the deployed regime), else `{"status": "not_run",
"required": true, "by": "land / serving A/B", "reason"}` (also in `pack`'s JSON and in `notes.md`). A consumer must
not treat such a handback as validated under `deploy_regime` until its A/B has checked the output agreement. A
correctness-only gate leg under `deploy_regime` with a statistical tolerance is open work.

## 3. Which kernel_src to take

`--accept` is the `fuse_gate.py walkback --out` directory:

1. `installed` exists in `walkback.json`: the round that walkback selected and installed into the layer task.
2. walkback installed nothing (back at the seed, or none passed): the layer task still holds the seed installed by Fuse (or direct); use its
   `fuse_gate install` record, searched in this order: if `--accept` is a gate.json, the `install.json` next to it; if `--accept` is a directory,
   `<accept>/install.json`, then `<accept>/wb*/install.json`; then `<eval_dir>/fuse/*/install.json`, and finally
   `<eval_dir>/direct/*/install.json` (the route=direct seed).

Both cases must satisfy: the current `tree_sha` of the layer task's `kernel_src/` equals the `kernel_src_sha` in the record (nobody changed it after install);
the gate the record points to is a passing complete check (not `--quick` / `--static-only`), and it checked exactly this sha.
During packing, `kernel_src/` is copied into a temporary directory and its sha recomputed; only after it matches is the whole directory renamed to `--out`.

`ut_result.json` records this sha (`fuse_gate.tree_sha`: relative paths + file sha256, excluding `__pycache__` and `*.pyc`),
plus the gate's phase, L1 correctness, speedup over native, launches per layer, the top-level `required_gpu_count` (section 4.2), and the
frozen task's own `task_sha256` / `manifest_sha256` / tol / `required_gpu_count` (nested under `task`).
When the task's `run/ut_result.json` has `excluded_step_types` (a from-kf task that left KF step types out, K3), it is copied to
`task.excluded_step_types` and to the top level; otherwise neither key exists.

### 3.1 Self-contained kernel_src (K2)

KF installs the delivered `kernel_src/` anywhere, possibly flat under another name, without `MK_TASK_DIR`. Every entry
file locates its kernel_src with the one canonical locator (`fuse_gate.KS_LOCATE`; `mk_stages.py`, the L0 shim, the
op template `mk_stage.py`, the freeze stub `mk_adapter.py`):

```python
_HERE = os.path.dirname(os.path.abspath(__file__))
_KS = (_HERE if os.path.isfile(os.path.join(_HERE, "mk_runtime", "__init__.py"))
       else os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(_HERE), "kernel_src"))
if _KS not in sys.path:
    sys.path.insert(0, _KS)
```

Every kernel_src vendors `mk_runtime/` and a harness overlay (`_cand_overlay/`, the one copied file) never has it, so the
harness takes the old branch; inside `<T>/kernel_src` (also `mp_harness.seed_task`'s symlinked one: `abspath`, not
`realpath`) `_KS` is the old string. The old rule (`MK_TASK_DIR` or `../kernel_src`) gave a non-existent `_KS` in a flat
install: `guard.admit` then finds no `mk_guard.json` and the layer silently stays native.

An install made before K2 still has the old forms. `pack` rewrites them **in the `.packing` copy only** (the task is never
written), after the installed-sha check, which is unchanged: an AST match (formatting ignored) of a module-level,
whole-line assignment of `os.path.join(MK_TASK_DIR or ../.., "kernel_src")` (adapter, `mk_stages.py`, shim),
`os.path.join(../.., "kernel_src")` (stub) or the template pair `_task_dir = MK_TASK_DIR or ../..` +
`X = os.path.join(_task_dir, "kernel_src")`, replaced by the canonical lines bound to the same name (`_kernel_src = _KS`
for the pair). Deterministic; any other module-level `sys.path` change is a pack warning (and a check problem). When a
file changed, `ut_result.json` and `handback.json` both get:

| Key | Value |
|---|---|
| `gated_kernel_src_sha256` | the installed (gated) tree's sha, the one the gate checked |
| `kernel_src_sha256` | the delivered tree's sha (as always: the handback's `kernel_src/`) |
| `delivery_rewrite` | `{"rule": "k2_locate/1", "files": {rel: {before_sha256, after_sha256, original: [{line, n, text}]}}}`: per span, the start line and line count in the delivered file and the replaced source |

Nothing changes when no file needed a rewrite (a kernel written with the canonical locator): no new keys. A handback
dir packed before K2 is not changed until it is re-packed.

## 4. support.json and refusals

| Key | Source |
|---|---|
| `phases` | The regimes appearing in `ut_manifest.json` (`decode`; `target_verify` for a task frozen with `--spec-k`) |
| `widths` | `meta.widths` ∩ `widths` in the Contract's `stages.json` (`meta.widths` if the Contract does not specify it) |
| `max_context` | The maximum of `meta.context_buckets`; the smaller of the two if the Contract specifies `max_context` |
| `tp`, `ep` | `[meta.tp]`, `[1]` |
| `required_gpu_count` | `world_size(meta)` = `meta.tp` (= the task's `run/requested_kernel.json`); section 4.2 |
| `dtypes` | The layer output dtype (`facts/layer.json`), the weight formats appearing in `meta.loaded_formats`, and the format and page size of each KV cache (`facts/kv.json`) |
| `layers` | `meta.layer_indices` |
| `refusals` | Those derived from the frozen parameters (prefill / extend, other widths, other TP, longer context, EP, `<framework> other than <version>` when Freeze recorded a version) + one per KF step type from-kf did not freeze (below) + the Contract's `refusals.json` + LHBNC (section 6) |
| `framework` (extension) | Freeze's `meta.framework`: `name`, `version`, `commit`, `src_commit`, `image_digest` (+ `packages` when recorded) |
| `kv_layout` (extension) | `kernel_src/mk_kv_layout.json` without `why`, + `runtime_check` = `kernel_src/mk_guard.json` `tensors` (None for a kernel_src without one) |

KF's `refusals` is a list of strings, so `support.json` only holds `what`; `reason`, `fallback`, and the source are in the `refusals`
of `handback.json`.

**KF step types (K3).** `freeze_plan from-kf` freezes decode cases only (`step_type` absent, empty or `decode`) and lists the
others in the task's `freeze_spec.json` `kf.excluded_cases` / `kf.excluded_step_types`. Each excluded step type becomes a refusal
under its KF name (`prefill_chunk`, `target_verify`, `draft`), source `kf`, fallback native. `phases` stays `["decode"]`. `check`
derives the list the same way, so a dropped one is "refusals lack". A task without `kf.excluded_step_types` gets no such refusal.
`pack` refuses a task that still has a non-decode case (`ut_manifest.json` regime or `freeze_spec.json` `kf.cases[].step_type`;
`ut_manifest.require_decode_task`).

**Verify tasks (D1).** A task frozen with `--spec-k k` (`meta.verify`) also refuses `num_speculative_tokens != k`,
target_verify rows with fewer than k + 1 tokens or mixed with prefill rows, and plain decode when only target_verify
was frozen; widths are refused per phase (`target_verify requests not in [..] (tokens not in [..])`, a decode width
list only for a decode phase) and `support.json` gains `spec_decode` {num_speculative_tokens, q, reqs, decode_widths}
(its `widths` are verify TOKEN widths, not narrowed by a decode Contract's `widths` [1]; `check` accepts `spec_decode` as
an optional extension key, a decode task's support.json never has it); `fuse_gate prepare` writes `mk_guard.json` `spec_decode` {num_speculative_tokens, q, reqs, phases} and
`mk_runtime.guard.admit` refuses a layer whose submodules' `num_spec` differ from k (or report none). A decode-only
task's guard and refusals are unchanged.

**Writing refusals to disk (§7.3 item 1)**: the Contract (`layer_architect`) writes `contracts/<kind>/refusals.json` in the Contract directory:

```json
{"schema": "mk_refusals/1", "refusals": [{"what": "...", "reason": "...", "fallback": "native"}]}
```

If there are no unsupported cases, write an empty list. `contract_stage.py finish` fails if the file is missing or malformed, and puts the list into the returned JSON
(`refusals`, also in `--brief`). `pack` refuses to pack if it cannot read a valid `refusals.json`.

### 4.1 Version stamp and runtime layout self-check (V3)

The KF template has no version field; the two extension keys are ours and are allow-listed in `handback.py`
(`SUPPORT_EXT_TYPES`; the template file stays the KF original, any other key is still refused). They describe what the
kernel was frozen, built and checked on, and the same data is enforced at run time by `kernel_src/mk_runtime/guard.py`:

- `fuse_gate prepare` writes `kernel_src/mk_guard.json` (`schema mk.guard/1`): the framework stamp (= `meta.framework`)
  and the tensor specs of the KV caches / block tables the adapter hands the kernel (from the Contract's decode_attention
  `template.deploy` strides and `kv_write.layout`, else `facts/kv.json` with the page stride free above one page).
  `mk_kv_layout.json` keeps its keys (the harness reads `cache`); the guard also derives the K / V expectations from it at
  run time, so editing either file changes the verdict.
- The adapter calls `guard.admit(self, _KS, lambda: {...}, init=lambda: self._mk_init(...), group=lambda: <TP cpu group>)`
  and runs the kernel path as `guard.call(self, _KS, run, native)` (`roles/fusion_engineer.md`, the U5 bullet below): on the first call of
  each layer instance it compares the installed framework (`importlib.metadata.version`) with the stamp (exact version
  string), checks that `mk_guard.json`, `mk_kv_layout.json` and this `support.json` agree, and checks the tensors' dtype,
  shape, strides, alignment, block size and K / V split. Any problem is a refusal the KF way (`fallback: native`:
  `super().forward` plus one `[mk_guard] REFUSED ...` stderr line); `MK_GUARD_STRICT=1` raises `GuardRefusal` instead.
- `MK_ALLOW_FRAMEWORK_MISMATCH=1` (exactly `1`) skips **only** the framework comparison (logged, recorded as `skipped`):
  it exists to re-run the gate of an old kernel on a new framework's UT. No workflow script sets it. The layout check is
  never skippable.
- `MK_GUARD_REPORT=<dir>` writes each rank's decisions as JSON; `fuse_gate check` sets it per GPU leg and records them in
  gate.json `guard.runtime` (record only, the verdict is unchanged). The gate legs run without `MK_GUARD_STRICT`, so a
  guard refusal in a leg falls back to the native forward; it is visible only in gate.json `guard.runtime` /
  `guard.engagement` and in census (one launch per layer after the harness's own per-call ops), and is record-only for the other legs' verdicts.
- A kernel_src prepared before V3 gets the stamp and the runtime module from `scripts/guard_retrofit.py` (copies only).
- **Weight paths and init (U5).** `mk_guard.json` `weights` = `[{path, dtype, shape, stride}]`: every weight / buffer path
  the kernel reads, as the kernel names it (`a.b.c` attributes of the layer, or `module.path|attr.chain`, e.g.
  `ffn.experts.routed_experts|w13_weight.storage.data`), with what it was built for. `fuse_gate prepare` /
  `guard_retrofit` derive it from the Contract stages' `weights` plus the kernel_src's own `*_PATH` constants, looked up in
  the task's `layer_weights/rank*.json`. On the first call of each layer instance the guard resolves every path on the layer
  and compares dtype / shape / strides; a missing path (a renamed framework attribute) or any difference refuses. The
  adapter hands its lazy state builder to the guard (`guard.admit(..., init=lambda: self._mk_init(x))`): any exception
  in it refuses, the attributes it added are removed and the ones it replaced or deleted are put back, and the layer stays
  native for good (no retry of a half-initialised kernel); the kernel-path call goes through
  `guard.call(self, _KS, run, native)`, so a failure of the first launch (FlyDSL's JIT compile) is the same refusal.
  With `guard.admit(..., group=<TP cpu group>)` the decision is collective (all-reduce MIN after the checks, after init,
  after the first call): one refusing rank makes every rank native. Paths the adapter reads only in code are declared by
  `MK_GUARD_WEIGHTS` in the adapter or `guard_retrofit --weight-path`. `MK_GUARD_STRICT=1` still raises. A spec without `weights` (pre-U5) is `undeclared`: not checked, and
  `handback check` / `fuse_gate check` warn.
- **State page span (2026-12-09).** A Mamba-style state cache (KDA / GDN: one int8 page per block that
  `MambaBase.bind_kv_cache` unpacks into per-state views, e.g. GLM-5.3 KDA conv bf16 `[3, 6144]` + recurrent fp32
  `[16, 128, 128]`) is padded in a real server: vLLM's hybrid allocator pads the state page up to the attention page
  (GLM-5.3-Flash TP4: 13415424 B per page, the layer harness's unpadded page is 1085440 B). The page stride is then
  not the kernel's size. `mk_guard.json` states the kernel's **span** apart from the page stride: tensor spec key
  `span` = `{bytes, states: [{dtype, shape, offset, bytes}], from: "<cache path>.kv_cache"}` (`fuse_gate prepare` /
  `guard_retrofit` from `facts/kv.json` `state_layout`, which the capture records from the frozen layer's views:
  `mk_runtime.guard.state_layout`; `guard_retrofit --state-layout FILE` for a task captured before), with
  `min_stride0` = the span. At admit the guard checks span <= page stride and that the framework's own per-state
  views (`from`) have exactly the contracted in-page layout (dtype, shape, contiguous inner strides, the state
  page's page stride and page count, byte offset from the page start); the page view the adapter passes may end
  anywhere from the span up to the page stride. A larger page with the contracted layout is admitted; another
  layout (a state moved, resized, retyped, an unpadded stride under a padded view) is refused, category `layout`.
  A spec without `span` (written before) is unchanged: exact tail, which still admits the harness's unpadded page.
  Retrofitting an old handback (`guard_retrofit --task T --state-layout FILE --out <handback copy>/kernel_src`)
  also rewrites the copy's `support.json` `kv_layout.runtime_check` to the new tensors (`support_updated`; the guard
  refuses a handback whose two copies differ). A D2 kernel (decode + MTP verify) passes every task: `--task DT
  --task VT --state-layout S_DT --state-layout S_VT` (or `fuse_gate guard-variants` with the same options): each
  variant gets its own span.
  **Adapter**: build the raw page view with the span, not the page stride: `[pages, 1, 1, SPAN]` int8 with
  stride(0) = the framework's page stride (`mk_runtime.guard.state_page_view(self.self_attn.kv_cache, SPAN)`), and
  give the kernel that stride at run time. A view of the whole page (`[pages, 1, 1, page stride]`) from a state
  that starts past the storage start runs past the end of the storage (`as_strided` raises: GLM-5.3 ks_v2).
- **Backends (2026-12-09).** The weights check cannot see a backend that re-lays out a weight IN PLACE: vLLM's AITER
  fp8 fused MoE (`VLLM_ROCM_USE_AITER_MOE=1`, the default under `VLLM_ROCM_USE_AITER=1`) shuffles `w13` / `w2`
  (same shape / dtype / strides, `is_shuffled = True`), aiter's block-scaled linear may B-preshuffle
  (`aiter_bpreshuffled`); a kernel built on the Triton path then reads shuffled experts (GLM-5.3 e2e: garbage
  output). `mk_guard.json` `backends` = `{module path: facts}` for the module of every declared weight path
  (`mk_runtime.guard.backend_facts`: `quant_method` class, `quant_method.fp8_backend` / `experts_cls` /
  `moe_kernel.fused_experts` / `fp8_linear` / `fp8_linear.use_bpreshuffle` / `use_marlin` / `rocm_aiter_moe_enabled`
  / `use_rocm_aiter_moe`, the module's `aiter_bpreshuffled` / `rocm_aiter_fmoe_enabled`, its parameters'
  `is_shuffled`; class / enum names, no version strings), from the capture's `layer_weights/rank*.json` `backends`
  (the frozen regime's layer) or `guard_retrofit` / `guard-variants --backends FILE`
  (`mk_runtime.guard.backend_record` of the layer built under the task's `meta.regime.env`). `backends_probes`
  records the probe set the facts were taken with; the guard probes the live module with that set (absent = the
  first set), so adding a probe never invalidates an older record. At admit (after the weights check, before init)
  each module's live facts must equal the record; any difference refuses, category `backend`, line `[mk_guard]
  REFUSED backend ...`. The engagement line's `backend` key is `ok`, the problem, or `undeclared`. **No `backends` key
  = not checked**: every kernel delivered before this (e.g. the GLM-5.3 eval_c2 handback, ks_v2) is still admitted
  under AITER MoE; the line says `backend: undeclared` and `fuse_gate check` / `handback check` warn "declares no
  backends". Re-deliver it with `guard_retrofit --backends`. A module whose facts hold only the quant method class
  (a framework build exposing none of the probes) is listed in `backends_unidentified` with a warning: there AITER
  and Triton look the same. `support.json` `refusals` text about a backend is enforced by this check.
  The facts come from the serving engine's layer (capture / a freeze-regime server); the harness gates run the
  layer the harness rebuilds, whose facts the guard compares too: a difference fails the gate with category
  `backend` (re-record the facts from the rebuilt layer, `backend_record`).
- **Sorted MoE top-k.** A freeze regime with `MK_SORTED_MOE_TOPK=1` (the harness's native reference picks the top-k
  with `torch.topk(sorted=True)`) records `mk_guard.json` `moe_topk_order: {validated_on: sorted, env, why}`: the
  kernel was checked only against a sorted native top-k. A server does not read that env; its router returns the
  same experts in another order. At admit the guard (`mk_runtime.guard.moe_topk_order`) admits when the live router
  sorts (the harness patch's `_mk_sorted_topk`, or `VLLM_BATCH_INVARIANT` read by vLLM's grouped top-k router:
  `sorted`) or the adapter declares `MK_TOPK_ORDER_INDEPENDENT = True` (class or module attribute: `declared`, the
  author's statement that the output does not depend on the native top-k order -- e.g. the kernel runs its own router
  and expert sum, GLM-5.3 kda_moe, where the order only changes the summation order at rounding level); else refused,
  category `backend`, reason `moe_topk_order: ...`. A kernel that consumes the framework's `topk_ids` order must not
  declare it.
- **Guard gaps closed (W5).**
  - *Code-only weight reads*: `fuse_gate.adapter_weight_reads` scans the adapter and kernel_src (`self` of the adapter
    class, a `layer` parameter, their local aliases; attribute chains, nested `getattr` with literal names -- a default
    is recorded as `fallback` --, path-walker helpers called with a `*_PATH` / literal path; a computed name is a
    `dynamic` entry). `fuse_gate check` records `gate.json guard.weights_scan` `{scan, runtime, declared, missing,
    dynamic}`: the reads that are weights in the task's `layer_weights` index (entries empty at capture -- KV caches
    bound later -- are skipped) against `mk_guard.json` `weights`; the GPU legs set `MK_GUARD_RECORD_READS=1`, so each
    admitted init also records `weights_read` / `weights_read_undeclared` (the layer tensors its state points into,
    by `data_ptr` range; an optional `owner.mk_guard_pointers()` adds a device pointer table). A missing path is a
    warning, never a problem. `guard_retrofit` adds every scanned path that resolves in the OLD index (source
    `scan <file>:<line>`), so `--weight-path` is only needed for what the scan cannot see (`dynamic`).
  - *Vendored runtime*: `guard_retrofit` refreshes every `kernel_src/mk_runtime/*.py` with the shared copy
    (`runtime_refreshed`; the gate's shape check wants them byte-identical). The source kernel_src is never written.
    A refreshed device-side file (anything but `guard.py` / `host.py`, e.g. after a shared all-reduce change) is
    also listed in `runtime_refreshed_device`: the kernel now compiles different code, so re-gate the copy;
    `--refresh-only guard.py --refresh-only host.py` limits the refresh to the host side.
  - *IPC handles*: `PeerGroup.__init__` closes what it opened on any failure; a refused init (its own exception, the
    agreement after it, or the first kernel call) closes the PeerGroups it created that nothing outside it still
    holds (`host.groups_since`, a referrer walk, after a device synchronize; on a first-call refusal after a TP
    barrier too); a group a module-level cache shares with the next layer stays open (`groups_kept`). A closed
    group is poisoned: its pointer attributes raise, so a stale reuse is a refusal, not a launch.
  - *Collectives during init*: the guard pre-agrees every `torch.distributed` collective init runs on its `group`, so
    one rank failing before the PeerGroup exchange makes every rank native without a hang; `admit(..., connect=)`
    splits the collective part out explicitly; a `new_group` in init is pre-agreed too when the TP group spans
    WORLD. A `GuardRefusal` from the tensors callable takes part in the agreement.
    Left: a `group=` callable that fails on one rank only, and rank-divergent eligibility, still hang (both are
    deterministic in the shipped adapters).
- **Engagement proof (U3.2).** The first decision of every TP worker prints ONE machine-readable stderr line
  `[mk_guard] {"event": "engaged"|"refused", "rank", "pid", "framework", "installed", "stamp", "framework_check":
  "match"|"skipped"|"mismatch"|"unknown", "spec", "layout", "weights", "init", "category", "reason", "fallback":
  "native"|"none", "owner", "ks", "global_rank", "world", "peer"}` (`rank`: the TP rank with `group=`, else the global
  rank; `spec` / `layout` / `weights`: `ok` or the reason; `weights` also `undeclared`; `init`: `ok` / `none` /
  `not_run` / the exception, `first call: <exception>` for a failed first launch, `refused` when the first call was refused
  only because another rank failed (category `peer`, the reason in `peer`); `peer`: `none` without a collective,
  `ok`, or why another rank made this one refuse, category `peer`). A process prints at most one `engaged` and one `refused` line per
  kernel_src (a later layer instance with the other outcome adds the second). **The integrator must require the
  `engaged` line of every TP worker in the serving log**: `mk_runtime.guard.parse_engagement(log_text, world=tp)` tells
  engaged, refused (`kind` `refused_<framework|spec|layout|weights|init|peer>`) and no line at all (the adapter never ran:
  the overlay is not installed) apart. `fuse_gate check` records the lines in gate.json `guard.engagement` (per leg from
  `MK_GUARD_REPORT`, plus the leg logs; record only, the verdict is unchanged).
- **Desc kernels (W1, `mk.desc/1`, [desc.md](desc.md)).** A kernel_src whose `mk_guard.json` has `desc` is built per
  layout from a descriptor its vendored desc shim (`kernel_src/mk_shims/<framework>/<family>.py`) reads off the live
  caches. Its support.json `framework` is the shim's range, a **list** `[{"name", "versions", "src_commits", "shim"}]`
  (the shim's `VERSIONS`; `handback check` accepts a list only for such a kernel, a dict otherwise, and requires it to
  equal the vendored shim's); the freeze refusal reads `<name> other than <version>, <version>`. The generated
  init.py's `prepare(ctx)` first picks the entry whose shim `matches(<installed version>)`; with none it prints
  `[mk_guard] REFUSED framework: <refusal> -> native`, runs `guard.prepare` (logged) and returns `{"refused": ...}`
  without importing the kernel. At admit the guard replaces the stamp comparison by the same `matches`, compares
  `mk_guard.json` `numerics` (`ar_round`) with the shim's `NATIVE` (never skippable) and runs `desc.validate` on the
  adapter's descriptor (`desc:` reasons, category `layout`); `guard.load_spec` checks the support.json list against the
  shim. Old kernels (no `desc` key) keep the dict and every rule above unchanged.

### 4.2 GPU count (`required_gpu_count`)

- **Rule** (`handback.world_size(meta)`): `required_gpu_count` = the process count of the frozen layer task = `meta.tp`,
  since a layer task runs one TP group with dp = ep = 1 (`ep: [1]`; ep > 1 is a freeze refusal). If EP / DP is ever
  supported, it is the world size tp × dp (vLLM / SGLang EP reuses the TP × DP ranks), never tp × ep.
- It is a template key next to `tp` (`knowledge/handback_template/support.json`), since KF's multi-GPU check reads
  it there; `ut_result.json` repeats it at the top level.
- GEAK itself reads the count from the frozen task, which holds it three times (`freeze_layer write_run_fields`, all
  = tp): `run/requested_kernel.json`, `run/RETURN.json`, `meta.capabilities.multi_rank.world_size`. layer_author
  requires them; `detect_gpu_requirement.py --declaration <task>` reads them. The handback writes no `run/` records:
  `support.json` is the 4th declaration, so `--declaration <handback dir>` gives the same value. Kernel and frozen
  tasks have no `support.json`; their output is unchanged.
- `layer_author` returns it as `handback.required_gpu_count` (= TP, also on `pack_failed`); e2e `mode=layer` passes
  it through (`lr.handback.required_gpu_count ?? null`).
- A handback packed before this key fails `check` (`no 'required_gpu_count'`); re-pack it.

## 5. init.py (§7.3 item 3)

The KF spec requires `prepare(ctx)` to run once on each TP worker before KV is allocated, completing JIT compilation for all widths and symmetric memory / IPC registration.
Our kernel currently initializes lazily on the first eligible call (weight tables, buffers, `PeerGroup`, launcher). Until the process-level
`prepare` split is done, `init.py` only imports: it imports the fused kernel module `mk_<kind>` from `kernel_src/`, and calls
`prepare(ctx)` only if the module itself defines it. `_KS` is `kernel_src/` next to `init.py` when it exists (this
layout), else `init.py`'s own dir (kernel_src installed flat with `init.py` in it, K2). `support.json` is read from
`dirname(_KS)` by both `mk_runtime.guard` (its stamp / kv_layout cross-check, a desc kernel's shim ranges) and a desc
kernel's `init.py` (the shim pick), so the two always read the same file. In the handback layout that is the
`support.json` next to `init.py`. **Flat layout rule:** a flat install puts `support.json` in the flat dir's *parent*
(next to the flat dir, not inside it); a `support.json` inside the flat dir is read by neither, so the guard runs
without the support.json cross-check and a desc kernel's `prepare` fails on the missing file. Do not share that
parent between two flat installs. (The guard's lookup is not moved into the flat dir: `mk_runtime/guard.py` is
vendored in every kernel_src and the gates hold the vendored copy equal to the shared runtime.) Before that it runs `mk_runtime.guard.prepare(_KS, ctx)` when the
kernel_src has `mk_runtime/guard.py` (section 4.1): the framework and spec checks (`mk_guard.json` / `mk_kv_layout.json` /
`support.json` agree) once per TP worker, logged, cached for the adapter's `admit`; a problem in either is a refusal; it raises only with `MK_GUARD_STRICT=1`. Currently no role, template, or gate requires the fused module to define `prepare`, so in practice it launches no
kernel and does not warm up the JIT, buffers, or `PeerGroup`: it is not a warm-up call. `notes.md` states this explicitly.

## 6. check

CPU part:

1. All files are present; `support.json` has exactly the template's keys + the 2 extension keys with correct types
   (`required_gpu_count` an int ≥ 1, not bool); every file's sha256 in `handback.json` still holds (edited, missing, or extra
   files after packing all count as failure).
2. adapter: `candidate_bind.file` defines the top-level class `impl_attr`, whose parent is the class of `candidate_bind.target`, actually imported from
   the target's module (`from m import C as _Base` or `import m as L` + `L.C` both work).
3. `ut_result.json` is a gate result (not the template placeholder), `status` is PASS, and the recorded `kernel_src_sha256` equals the current sha of
   `kernel_src/` in the handback directory. The gate it names must be a passing full check of that sha; with `delivery_rewrite`
   (section 3.1) of `gated_kernel_src_sha256` instead, after a revert check: a temp copy of the delivered tree is reverted from
   the recorded spans; each reverted file must hash to its `before_sha256`, the reverted tree to `gated_kernel_src_sha256`,
   re-applying the rule must give the delivered bytes back, and `handback.json`'s records must equal `ut_result.json`'s. So
   the gated tree passed the full check, and the delivered one differs from it only by the canonical locator. Without
   `delivery_rewrite` this item is as before.
3a. Locator (K2): every module-level `sys.path` change in a `kernel_src/` `.py` is `sys.path.insert(0, X)` / `append(X)` with
   X bound to the canonical `_KS` (directly or through a name such as `_kernel_src`) or to a plain
   `os.path.dirname(os.path.abspath(__file__))`; anything else fails. Changes inside functions are not looked at.
3b. Flat import (K2): `kernel_src/` is copied flat into a temp dir not named `kernel_src`; a subprocess (cwd another temp
   dir, `MK_TASK_DIR` removed, `PYTHONSAFEPATH=1`, `PYTHONPATH` entries under the handback dropped) loads the adapter by
   file path (as KF does), puts the dir on `sys.path` if the adapter did not (as `init.py`'s `prepare` does), then imports
   `mk_runtime.guard`, `mk_<kind>`, `mk_stages` and each `mk_stage_*`. `vllm`, `sglang`, `aiter`, `triton`, `torch`, `flydsl`
   and the target's root module are stubbed when the host lacks them. Fails: a module's `_KS` that is not the flat dir, a
   local module (`mk_runtime`, `stage_*`, ...) loaded from elsewhere. Warnings: a module that does not import here ("deferred
   to --gpu" when it needs a module this host lacks), a local module not found because nothing put the dir on `sys.path`
   (both fail in the `--gpu` repeat, section 6).
   `check`'s JSON has the record under `flat_import`.
4. `support.json` matches what is recomputed from "frozen parameters + Contract refusals" (+ the excluded KF step types, section 4); every refusal in the Contract is in the list. If the
   Contract gains a refusal after packing, it is reported here too. `framework` must equal `meta.framework` and `kv_layout` the handback's
   `kernel_src/mk_kv_layout.json` + `mk_guard.json` tensors. `required_gpu_count` (section 4.2) must be the world size of
   `tp` / `ep` (`tp == [required_gpu_count]`, `ep == [1]`), equal the task's `run/requested_kernel.json` when it exists,
   and equal `ut_result.json`'s top-level `required_gpu_count` (missing there is a problem too).
4a. Guard (V3): `kernel_src/mk_guard.json`'s framework must be `support.json`'s and `kernel_src/mk_runtime/guard.py` must exist (problems);
   an adapter that does not call `mk_runtime.guard.admit`, a kernel_src without `mk_guard.json` (prepared before V3), or a `mk_guard.json`
   without `weights` (a pre-U5 spec; `guard_retrofit` adds them) is a warning.
5. **LHBNC (§7.3 item 2)**: fails when the layer has a KV cache and the server's KV layout is LHBNC (K/V outermost, e.g. vLLM
   `ROCM_ATTN` for Qwen3); this refusal goes into `refusals_added` (`pack` has already written it into `support.json`). Reason: the `kv_strides` derived by the
   Contract are the contiguous strides of the captured pages (block outermost), so a kernel addressing by them, once installed in the server, reads and writes the wrong KV
   (an issue left over from R5: the Contract's `kv_strides` assume pages with block outermost, so when the server's KV layout is LHBNC the kernel reads the wrong KV). Until the Contract derivation is fixed, this verdict always applies.
   - The attention backend is taken, in order, from: `meta.regime` (`attn_backend`, `attention_backend`, `engine.attention_backend`,
     `--attention-backend`, `VLLM_ATTENTION_BACKEND`), the captured `server.log` (only dev-tree tasks have it; UT-lite does not start a server and does not write it),
     and `backends` in the Contract directory's `draft_report.json`.
   - Table of backends known to be LHBNC: `LHBNC_BACKENDS` (currently only vLLM's `ROCM_ATTN`).
   - When the task records the actual layout (`meta.regime.kv_cache_layout`, `meta.kv_layout`, `caches[].kv_layout` in
     `facts/kv.json`), the record is authoritative. For models like MiMo with a mixed full-attention / SWA spec, the engine resolves a
     block-compact layout under `ROCM_ATTN`; without this record they are conservatively failed.
   - When nothing is recorded and the backend cannot be determined, check only emits a warning (for vLLM KV layers), **does not fail**, and adds no refusal.
     SGLang tasks do not even get a warning. To make this check effective, record `meta.regime.attn_backend` or `kv_cache_layout` at Freeze.

`--gpu` part (runs on the TP group's GPUs under the task's GPU lock; not run in CPU tests):

- **Fallback**: copy the task (large directories as symlinks, `cache/` replaced by an empty directory; the frozen task itself is not written), install the handback directory's `kernel_src/`,
  keep only one case outside the supported range (a width that was frozen but is not listed in `support.json`; if none, the largest supported width + 1) at the smallest and the largest supported context bucket (a layer with its own DSA index-K cache has sequence checks only above the indexer top-k, so a smallest-bucket-only fallback could not run there),
  set `meta.tol` to `--fallback-tol` (default 1e-12, i.e. output identical to native), rewrite `ut_manifest.json` and re-pin, then run the task's
  `unittest.py --correctness`. It must PASS. This is the harness's comparison at tol 1e-12, not a byte-for-byte comparison: KV writes are still judged by the harness's
"at most one code off" rule (§7.3 item 5, to be confirmed with KF), and outputs that differ by less than 1e-12 also pass.
- **Boundary**: make another copy the same way, take the smallest and largest widths of the supported range and the smallest and largest context buckets within the supported range, and run
  `fuse_gate.py check --phase optimize --quick` (hollow + census): it must pass with 1 launch per layer (after the harness's own per-call ops), showing that the MonoKernel path is taken.
- **Flat import** (K2): item 3b again in this env (the GPU container: torch, flydsl, the framework present), nothing stubbed:
  any module that does not import fails (`gpu.flat_import`), including the adapter or a kernel module whose local import
  (`mk_runtime`, `stage_*`, ...) is not found because nothing put the delivered dir on `sys.path` before it.
- **File size cap** (`MK_RANK_MAX_FILE_MB`, default 8192, 0 = no cap; `mp_harness._cap_file_size` sets it as each
  rank's RLIMIT_FSIZE): the fallback copy's native leg writes one reference file per rank
  (`_baseline_random.refs.rank<N>.pt`), and at a width above 1 or a large context it is far larger than at width 1.
  Measured on a Qwen3.8 QSA layer, TP 4, width-2 fallback: 48,535,403,839 bytes (about 46,287 MB) per rank. Under
  `MK_RANK_MAX_FILE_MB=32768` all four files were cut at exactly 32 GiB and the check failed (`gpu fallback: width 2
  ... is not native byte for byte ...`); with `MK_RANK_MAX_FILE_MB=131072` they were written whole. The rank's error
  now starts with `MK_RANK_MAX_FILE_MB cap reached: ...` and names the file; before, it was torch's
  `inline_container.cc ... unexpected pos`. Raise the variable in the shell that runs `check --gpu`.
- Copies go in `--work` (default: `handback_gpu/` next to the handback directory).
- **Variant-only harness fixes** (`refresh_harness`, `VARIANT_FIXES`): both copies may run a replay fix the frozen task's
  vendored harness does not have, from `scripts/variant_harness/` (never vendored: `task_scaffold`, `verify_freeze`,
  `stage_scaffold`'s pins and `prefix_live_sglang`'s identity all use `scripts/<name>`, which stays byte-identical to what the
  frozen tasks hold, so `freeze_layer collect` / `verify_freeze --static-only` keep passing). Now: `variant_harness/cases_sglang.py`
  (`LayerEnv._layout_ids`: a DSA layer's replay KV in the capture's physical page order; the vendored copy replays a row on
  ascending fresh pages, while the live reference's row may sit on recycled pages, so the canonical, slot-sorted top-k summed in
  another order: GLM-5.3 dense, width-5 fallback at ctx 8192, ~1 bf16 ulp on row 0). A copy takes it only when its
  `cases_sglang.py` and this tree's `scripts/cases_sglang.py` are both the base the fix was derived from (`VARIANT_FIXES` pins its
  sha256; a test fails when either moves without the other, and another pins the fixed file's own GPU-validated sha256, so
  editing it without a GPU re-validation fails too) and every other vendored harness file it has is this tree's (never
  a mix); the copy's `ut_manifest.json` `generator.sglang.files` is re-hashed and `warnings` says so. Otherwise the copy keeps the
  frozen files and `warnings` says why. Tasks frozen from now on still vendor the base `scripts/cases_sglang.py` (vendoring is
  unchanged); promoting the fix into the vendored copy is a follow-up that needs a re-freeze of every SGLang task (their vendored
  bytes are frozen and `verify_freeze` checks them against this tree).

## 7. Known limitations

- A handback packed before K2 fails `check` (items 3a / 3b) until it is re-packed; re-packing rewrites the locator (section 3.1).

- Running native twice on the same input, only about 98.5% of KV bytes are identical (KF info pack), and the layer output may behave similarly. If the fallback check
  is unstable because of this, relax `--fallback-tol` to the magnitude of native noise and state it in the notes.
- Candidates with the Contract KV layout (R5) also run in the Contract layout during fallback: on LHBNC backends, fallback will not be byte-identical to native. Such backends
  already fail in the CPU part.
- Widths outside the supported range have no reference from Freeze; `--gpu` relies on the harness building a live reference on the fly.
- The original text of the KF MonoKernel UT interface spec (v0.6 §4) is not available locally; the template is authoritative for the schema, and it will be cross-checked once the original is obtained.
