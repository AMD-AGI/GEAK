# The UT contract of a Freeze harness, and the framework shims

What a Freeze harness must do for any serving framework, which code does the framework-neutral part, and where the
framework part lives. fw_port B, phase 1 (DESIGN.md §2 of the fw_port work): the version-sensitive framework interface
code moved into two shims, `scripts/fw_vllm.py` and `scripts/fw_sglang.py`. The capability mechanism they share is
`scripts/ut_contract.py`. Phase 2 moved the runtime blocks (the vLLM runtime head, attention metadata / builders /
forward context; the SGLang harness worker, `ForwardBatch` and decode-KV row helpers) into the same shims, and added
the decode-probe extras (`dump_decode_extra`, section 4a). Section 6 lists what is still outside.

## 1. Rules

- **One place per framework interface.** A function that calls a framework internal whose shape changed between
  releases (a renamed function, a new parameter, a field that moved, a removed CLI flag) lives in the shim of that
  framework. Its old public name stays where it was as a one-line delegation (`layer_capture.vllm_kv_layer_configs`,
  `frameworks.sglang_eager_flags`, `freeze_layer.engine_kwargs`, `cases_sglang.eager_kwargs`, ...). So callers,
  generated `cases.py` files and tests do not change.
- **Branch on capabilities, never on versions.** Every branch on an interface variant calls
  `ut_contract.variant(shim, CAPS, cap, *objects)`. The detector `CAPS[cap]` inspects the object the branch is about to
  use: a module attribute, a signature parameter, a dataclass or msgspec field, or what the framework's own argument
  parser accepts. It returns a known variant, or `None` for an unknown interface. `None` raises
  `ut_contract.UnknownInterface`, a `RuntimeError` whose message starts with `UNKNOWN_INTERFACE <shim>:<cap>` and which
  framework_port can classify. No version string is compared, and no try/except on the framework call decides the
  branch.
- **Silent fallbacks are kept and recorded.** Some old code degraded silently on purpose: a guarded import of an
  optional API (vLLM grouping and layouts), a customisation whose failure keeps the module's own spec, or the legacy
  eager flag when SGLang cannot be imported (CPU tooling). These fallbacks behave exactly as before. The variant that
  ran is recorded with `ut_contract.note`, and `ut_contract.ran(shim)` reads it back. In the Freeze, the capture
  step sets `MK_SHIM_RAN_DIR=<task>/probe` for the `synth_ref build` it runs: every rank process that took a branch
  writes its record at exit to `<task>/probe/ran.rank<R>.json` (`ut_contract.dump_ran`; never pinned, not in meta),
  and `capture_result.json` carries them as `shim_variants` (empty when the reference came from the cache and no
  rank ran).
- **Identical calls.** A moved function makes the same framework calls, in the same order, with the same arguments as
  before the move, on old-API and new-API frameworks alike. `tests/test_fw_shims.py` checks this against
  `tests/_pre_shim_reference.py`, a verbatim copy of the pre-move code (3a88ac94). Phase 2:
  `tests/test_fw_shims_b2.py` against `tests/_pre_shim_reference_b2.py` (verbatim, `git show 6ad22dfb`), which runs
  the pre-move `LayerEnv` methods / `runtime_init` with the current module's globals and compares the logged fake
  framework calls (order, arguments by identity), results and the state left behind.
- **Moved blocks keep their patch points.** A delegation passes its own module's names to the shim
  (`cases_vllm._ir_defaults` / `_worker_numerics` / `init_workspace` to `fw_vllm.runtime`, `layer_capture.
  create_group_builders` / `one_layer_kv_group` to `fw_vllm.cache_group`, `cases_sglang.server_args_fields` /
  `eager_kwargs` / `server_args_kwargs` / `alloc_memory_pool` to `fw_sglang.harness_server_args` / `start_worker`),
  so a test or tool that patches the old name still changes what runs. The phase-2 blocks add no capability, but
  they are not single-path: they carry the silent fallbacks they had at 6ad22dfb, kept verbatim and NOT routed
  through `variant` / `note` (see "Kept-unrecorded silent fallbacks" in section 6).

## 2. The contract, concept by concept

`ut_contract.CONCEPTS` is the machine-readable form of the "shim hooks" column below. `tests/test_fw_shims.py`
checks that every listed hook exists in its shim and is named in this document.

| concept | neutral code (stays) | framework part in the shims (hooks / capabilities) | framework code NOT yet in a shim, and why |
|---|---|---|---|
| **capture layer-boundary IO** (record the decode calls of one layer: inputs, outputs, submodule boundaries, KV pages) | `layer_capture.BoundaryRecorder`, the index-set tracker, `install_from_env` / the deferred import hook, `kv_entries`, `cache_window`, `spec_summary`, `kv_specs` (which calls the shim for each cache's spec / config) | vLLM: the KV-cache spec of each cache module: `module_kv_spec` (caps `module_kv`, `customize_config`, `customize_spec`, `customize_spec_arg`) and `manager_sliding_window`. Both shims: `dump_decode_extra` (the decode-probe extras, `MK_FW_PROBE_DUMP` only, section 4a) | `layer_capture.kv_window_extra` / `_cache_record` (vLLM attention metadata fields, `forward_context`), `framework_state` (vLLM IR op priorities), `layer_capture_sglang` (SGLang `OwedOutput` / `ResidualStream` normalisation, `ForwardBatch` fields). These read data layouts rather than versioned call signatures; they write the Freeze records byte for byte, so they are not moved (section 6). Their drift shows up in the decode probe (`fw_probe_decode`, now with `decode.extra`) and in verify, not as a missing name. |
| **cases** (the draws: eager, random shapes, sequences, independence pair, timing) | `cases_vllm.DecoderCases` (also used by SGLang tasks), `steps_near`, `consecutive_run`, `fresh_tol`, `RouterTap`; `freeze_layer.render_cases` | none needed: the draws are framework-free | the `kv_format` and DecodeKV allocate / advance hooks are methods of the two `LayerEnv`s (next row) |
| **replay one decode step** (rebuild the layer, its caches and metadata, run one step) | `cases_vllm.LayerEnv` skeleton (`build`, `init_caches`, `decode_kv`, `fresh_kv`, `forward`), `cache_geometry`, `token_slots`, `plan_run`, `block_table` | vLLM: the runtime head `runtime` (shared by `cases_vllm.LayerEnv.build` and `prefix_live.runtime_init`, which differ only in `set_device` / `init_distributed_always` / `engine` / `default_dtype` / `custom_all_reduce` arguments), `ir_defaults`, `worker_numerics`, `init_workspace`, `forward_context` (`set_forward_context`, the `slot_mapping` keyword only when the caller passed one), `graph_capture_context`; `vllm_kv_layer_configs` (cap `kv_api`), `kv_group_specs` (`group_specs`), `vllm_served_kv` (`global_groups_arg`), `vllm_resolve_kv_layout` (`resolve_layout_arg`), `kv_uses_slot_mapping`, `kv_served_uses_slot_mapping`, `one_layer_kv_group` (`group_from_layers`), `create_group_builders` (`builders_take_group`). SGLang: the harness worker: `harness_server_args`, `publish_runtime` (`publish` + `SpawnRanks`, `init_parallel_runtime`), `start_worker` (`TpModelWorker`, preloaded weights, `alloc_memory_pool`, attention backends), `alloc_memory_pool`, `graph_capture_context`; its `ServerArgs`: `server_args_field_set`, `eager_kwargs` (cap `eager_field`), `server_args_kwargs` | the rest of `cases_vllm.LayerEnv` / `cases_sglang.LayerEnv` (layer construction and weights, `_replay_framework_state`, KV views `alloc_cache` / `bind`, the SGLang `context` / `stream_in` / `forward` and `metadata`, both `teardown`s): see section 6. |
| **native reference** (the live reference: in-process truncated model, its prefill and the recorded decode steps) | `synth_ref` (cache key, build, load), `prefix_live.generate` / `Engine` driver, `prune_checkpoint`, `ut_manifest` | vLLM: `serve_command`, `is_multimodal` (the capture command `meta.regime.engine` is parsed from), `engine_kwargs` (cap `arg_parser`), `deployed_regime`. SGLang: `sglang_serve_command`, `sglang_eager_flags` (cap `eager_flags`), `sglang_engine_kwargs`, `sglang_decode_eager`, `sglang_deployed_regime`, `sglang_layer_class` | the prefix vehicles: `prefix_live.build_vehicle` / `Engine` (vLLM model runner, KV allocation via the shim functions above) and `prefix_live_sglang` (SGLang worker, request scheduling). Same reason as the runtime head. |
| **TP group** (ranks, groups, leg environment) | `mp_harness` (`RankPool`, `_leg_env` including `PYTHONSAFEPATH=1`, which is framework-neutral: every task vendors `unittest.py`), `tp_group_lock` | vLLM: the groups are made by `runtime` (`init_distributed_environment`, `set_custom_all_reduce`, `initialize_model_parallel`). SGLang: `tp_group` (`get_tp_group`), the groups made by `publish_runtime`. Both shims record `safe_path` | the control bodies use the group objects; the teardowns (`destroy_model_parallel`, ...) stay in the `LayerEnv`s |
| **negative controls** (wrong-on-purpose candidates verify must reject) | `freeze_layer.plan_controls` / `render_control` / `_CONTROL_BODIES` (vLLM bodies), `verify_freeze` (verdicts, unchanged) | SGLang: `CONTROL_BODIES` (`skip_all_reduce`, `kv_scale`; `frameworks.SGLANG.control_bodies` points at them); `Framework.v_scale_suffixes` stays in the registry | the vLLM control bodies stay in `freeze_layer._CONTROL_BODIES` (they are the defaults and have not drifted). `verify_freeze.CONTROL_TEMPLATE_SGLANG` stays in verify_freeze, because verdict code is not touched by this port. |
| **KV / metadata construction** (cache geometry, windows, record formats, slot mapping) | `cases_vllm.cache_geometry` / `cache_kv_format` / `alloc_cache`, `layer_capture.cache_geometry` / `window_blocks` | vLLM: `manager_sliding_window` (the window that a layer config keeps in its manager's params; cap `window_source` records which generation is installed), the slot-mapping rules above; the attention metadata: `COMMON_MD_DEFAULTS`, `common_metadata`, `single_cache_builder`, `cache_group` (one cache's `AttentionGroup` + builders), `share_builder_workspace`, `decode_group_metadata` (per-cache path), `single_cache_metadata` (`LayerEnv.metadata`, single-cache path). SGLang: `decode_forward_batch` (`ForwardBatch` of a decode batch), the request-row / token helpers `free_req_rows`, `take_req_row`, `give_req_rows`, `alloc_tokens` | vLLM KV view creation (`cases_vllm.alloc_cache` / `LayerEnv.bind`: `KVCacheTensor`, `create_kv_cache_views`, `compute_layout_strides`); SGLang byte-row seeding (`_layer_rows` / `_seed`) and `metadata` (`init_forward_metadata`) |

## 3. Capabilities

Each shim's module docstring has the full table, with the variants, what is inspected, and which function branch each
capability selects. In short:

- `fw_vllm.CAPS`: `kv_api`, `module_kv` (per object: the module being asked), `customize_config`, `customize_spec`
  (attn_utils first, the order the harness always used), `customize_spec_arg`, `group_specs`, `group_from_layers`,
  `global_groups_arg`, `resolve_layout_arg`, `builders_take_group`, `arg_parser`, `window_source` (recorded),
  `safe_path` (recorded).
- `fw_sglang.CAPS`: `eager_flags`, `server_args` (recorded), `eager_field`, `owed_all_reduce` (recorded),
  `safe_path` (recorded).

Values seen on the four images by the static probe of this tree (CPU-only containers):

| image | values |
|---|---|
| vLLM 0.32 (old) | `kv_api=spec`, `module_kv=spec`, `customize_spec=attn_utils`, `customize_spec_arg=backend_spec`, `group_specs=single_spec`, `global_groups_arg=kv_cache_specs`, `resolve_layout_arg=kv_cache_specs`, `builders_take_group=False`, `group_from_layers=absent`, `window_source=spec` |
| vLLM 0.34 (new) | `layer_configs`, `config`, `worker_utils`, `layer_name`, `specs_dict`, `layer_configs` x2, `True`, `from_layers`, `manager_params` |
| SGLang 20261115 (old) | `eager_flags=legacy`, `eager_field=legacy`, `server_args=struct` |
| SGLang 20261126 (new) | `eager_flags=per_phase`, `eager_field=legacy`, `server_args=struct` |

## 4. probe.json in the Freeze

- `freeze_layer` step `scaffold` runs `fw_probe.py static --framework <fw> --scripts <this scripts dir> --task <task>`
  right after vendoring. The result goes to `<task>/probe/probe.json`. This file is not pinned, is not in meta, and is
  not byte-checked.
- The step fails only on hard evidence that the Freeze cannot work: `verdict.missing` (framework names or imports the
  harness needs are absent) or `verdict.rejected_flags` (the launcher rejects a flag that the harness injects). The
  step detail then carries the probe's reasons. Everything else is a warning appended to the step detail: hazards,
  keyword mismatches, unknown interfaces, guarded imports, an inconclusive or failed probe. An `ok` probe leaves the
  detail unchanged. `freeze_layer.probe_gate` implements this rule. `MK_FW_PROBE=off` skips the probe (tooling).
- In rank processes (`MK_TASK_DIR` is set by mp_harness), each `ut_contract.variant` compares the live value of its
  capability with the one recorded in the task's probe.json. A difference raises `ut_contract.ProbeMismatch`: the task
  was probed in another image. These values are not compared:
  - capabilities the probe could not evaluate (`None`, e.g. an import that needs a visible GPU);
  - per-object capabilities (`module_kv`);
  - a probe of another framework.

  A refusal (`ProbeMismatch` / `UnknownInterface`) is never swallowed by a shim's deliberate silent fallback (the
  customisation try in `module_kv_spec` re-raises it); `layer_capture.kv_specs` records it per cache as `_error`,
  the same on the spec and the config path. The scaffold step removes an earlier `probe.json` before it probes, also
  when `MK_FW_PROBE=off` skips the probe, so a stale record of another image never refuses a run.

  This check adds no framework call to a rank process. `ut_contract.check_probe` evaluates all capabilities at once,
  for tools.
- `frameworks.shim_of(name)` returns the shim of a framework (`Framework.shim_module`). fw_probe records
  `detected.name` and the shim's `capabilities`.

## 4a. Decode-probe extras (`MK_FW_PROBE_DUMP`)

- `fw_probe_decode.py` runs its scratch capture with `MK_FW_PROBE_DUMP=<scratch>/probe`. In each rank, the capture's
  KV `extra` callback (`layer_capture.kv_window_extra`, `layer_capture_sglang.kv_window_extra`) hands the first
  recorded decode call of the target layer to the shim's `dump_decode_extra`, which writes
  `<dir>/decode_extra.rank<r>.json` once per process (`ut_contract.dump_decode_extra`, schema
  `mk.probe.decode_extra/1`; `<r>` is the capture's own rank, `layer_capture._rank()`: `RANK` / `LOCAL_RANK` /
  `SLURM_PROCID`, else `torch.distributed.get_rank()`, because `vllm serve` / SGLang TP workers set no `RANK`):
  - both: `layer` (class, `forward` signature, the call's binding: argument -> shape / stride / dtype / device, or
    its type; `ut_contract.describe` never records an address or values), `tp` (group class, world size, rank,
    device-group backend);
  - vLLM: `context` (forward context class, `attn_metadata` per KV layer name -> metadata class + field names, the
    slot mappings), `kv` (per KV layer: path, module class, `kv_cache` shape / stride / dtype);
  - SGLang: `forward_batch` (class, fields, `forward_mode`, `residual_stream` type), `req_to_token` (pool class,
    tensor shape / stride / dtype), `kv` (pool class, attention submodule, K / V buffer shape / stride / dtype).
- Record only: each section's failure is its `{"error": ...}`, a shim failure is swallowed by the caller, the
  capture record is never touched. Unset: the callers check the variable first; no shim load, no framework call, no
  file. `fw_probe_decode` merges the files into `probe.json["decode"]["extra"]` as `{"rank<r>": record}`.

## 5. Loading and vendoring

- Tasks vendor flat files, and rank processes load them by path (mp_harness keeps the task dir off sys.path). So:
  - `layer_capture`, `cases_sglang`, `frameworks`, `fw_vllm` and `fw_sglang` reach `ut_contract.py` and the shims
    next to their own file. A few-line bootstrap loads `ut_contract.py` by path, and `ut_contract.load_sibling(name,
    __file__)` loads the shim.
  - A module is cached per path and process: every bootstrap and `load_sibling` register it under the
    path-qualified key `sys.modules["<name>@<realpath>"]` (`ut_contract.alias`) and look that key up first, so a
    process that imported the scripts dir's copy and then loads a task's vendored files still has ONE `ut_contract`
    instance per file (one `_RAN` / `_PROBED`, one `ProbeMismatch` / `UnknownInterface` class).
    `sys.modules[name]` is reused only when it is that file, and is set only when absent.
  - `layer_capture` loads its shim lazily, at the first KV call, so an overlay that installs only `layer_capture.py`
    still imports.
- `frameworks.SHIM_FILES = ("ut_contract.py", "fw_vllm.py", "fw_sglang.py")` is in both frameworks' `own_files`
  (SGLang tasks use `cases_vllm` / `layer_capture` too). They are therefore vendored by `task_scaffold.vendor`, pinned
  (`task_scaffold.PINNED`), and byte-checked by `verify_freeze.canonical`.
- The shims are also in:
  - `synth_ref.GENERATOR_FILES` (the reference cache key, so cache file names change once);
  - `freeze_layer.oracle_fingerprint`;
  - `stage_scaffold.NATIVE_LIBS` (`frameworks.py` / `layer_capture.py` load them next to themselves in `R/_native`).

## 6. Still framework-specific outside the shims

### Not yet moved (phase 2 left them, on purpose)

Each of these writes or shapes a Freeze output (reference tensors, KV bytes, capture records) and has no interface
variant to decide. Moving them without the GPU byte-identity check on both image generations risks a byte change of
the Freeze outputs for no branching gain, so they stay where they are:

- **vLLM layer construction and weights:** the rest of `cases_vllm.LayerEnv.build` (vehicle weights, layer class,
  `restore_layer_weights`, `init_caches`'s spec / layout planning), `_replay_framework_state` (IR op priorities from
  the capture), `_profile_if_streams` / `profile_run`, `teardown`.
- **vLLM KV views:** `cases_vllm.alloc_cache` / `bind_cache` / `LayerEnv.bind` / `decode_kv` / `fresh_kv`
  (`KVCacheTensor`, `create_kv_cache_views`, `compute_layout_strides`, `current_platform`): they decide the bytes the
  replay reads.
- **vLLM prefix vehicles:** `prefix_live.build_vehicle` / `Engine` (model runner, its own `AttentionGroup` and
  `CommonAttentionMetadata`, `set_forward_context`), `prefix_live.weights_for`. Only `runtime_init` moved.
- **SGLang layer call:** `cases_sglang.LayerEnv.context` (`ForwardContext` / `forward_context`), `stream_in`
  (`ResidualStream`, `UnreducedOutput`, `PLAIN_ADD`), `forward`, `metadata` (`init_forward_metadata`), the byte-row
  seeding (`_layer_rows` / `_seed`), `_build_layer` / `factories`, `teardown`; `prefix_live_sglang`.
- **Capture:** `layer_capture.kv_window_extra` / `_cache_record` / `framework_state` and `layer_capture_sglang`
  (they write the capture records; only the `MK_FW_PROBE_DUMP` hook was added, section 4a).
- **Verify templates:** `verify_freeze` control templates (`CONTROL_TEMPLATE_SGLANG`) and `kv_replay_layout`. These are
  verdict code, which is untouched.
- **Contract / Fuse side:** `contract_draft`, `contract_aliases`, `contract_fit`, `backend_table`, `handback`,
  `fuse_gate`. These hold framework source paths and tables, not harness calls.
### Kept-unrecorded silent fallbacks (phase 2)

The phase-2 blocks moved verbatim from 6ad22dfb with the old-API / new-API fallbacks they already had. They are
interface variants, but they are decided by the old try/except / `getattr` / `hasattr` code, not by a `CAPS`
detector, and nothing records which side ran (`ut_contract.note` is not called). This is deliberate for now: it keeps
the framework calls, the `shim_variants` / `ran.rank<R>.json` records and `meta` byte-identical to 6ad22dfb.
Routing them through `CAPS` (with a recorded variant) is left to a later step that is checked on the GPU on both
image generations.

- `fw_vllm.ir_defaults`: `import vllm.ir` ImportError -> return (no IR op priorities).
- `fw_vllm.worker_numerics`: batch-invariance import ImportError -> skipped.
- `fw_vllm.init_workspace`: workspace module missing, or no `init_workspace_manager` /
  `is_workspace_manager_initialized` -> skipped.
- `fw_vllm.cache_group`: `AttentionSpec` ImportError -> `()` (no spec-type check).
- `fw_vllm.share_builder_workspace`: `hasattr` `_get_workspace_buffer` / `set_workspace_buffer` -> skipped.
- `fw_sglang.free_req_rows` / `take_req_row` / `give_req_rows`: `getattr(r2t, "free_slots")` absent -> rows
  `1 .. n_rows - 1`, pool not synced.

`tests/test_fw_shims_b2.py` exercises both sides (fake old-API and new-API module trees) against the verbatim
pre-move code.

- **READS declarations:** the capability alternatives of the shim branches stay declared at the delegating names
  (`layer_capture.VLLM_READS_KV`, `freeze_layer.VLLM_READS`, `frameworks.SGLANG_READS_EAGER`,
  `cases_sglang.SGLANG_READS_SERVER_ARGS`, plus the other `*_READS*` dicts of the older files). Since the ver-robust
  U3.1 merge the shims are `framework_reads.READERS` too: `fw_vllm.VLLM_READS_*` / `fw_sglang.SGLANG_READS*` declare
  what each shim imports (next to the code), so the per-file undeclared-import rule covers them, and
  `tests/test_capability_probes.py::ShimReadsTest` checks that every shim import, guarded ones included, is in the
  inventory. The U3.1 no-version-branch audit scans the shims as every `scripts/*.py` (`cap safe_path` probes
  `sys.flags.safe_path`).
