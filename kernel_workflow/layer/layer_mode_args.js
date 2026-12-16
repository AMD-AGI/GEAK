'use strict';
// mode=layer argument shaping (DESIGN_nested_layer.md §2.2-2.3): the ONE place that turns a caller's args into the args
// of a nested layer_author.js run (nested: true, route=direct, no Optimize, the direct speed refines at their defaults).
//
// Two callers, both at nesting level 0, both calling layer/layer_author.js at level 1:
//   * kernel_workflow.js mode=layer (the dispatcher; layer_mode -> layer_author's own mode)
//   * e2e_workflow.js mode=layer (calls layer_author.js directly: through the dispatcher it would be level 2)
// Workflow scripts get no import()/require() in the native runtime, so each caller INLINES the region between the
// sentinels below byte for byte (the same pattern as routing/tier_map.js). This file is the reviewable, unit-tested
// source of truth; kernel_workflow/layer/tests/test_layer_mode_args.js fails when an inlined copy differs from it.
// Pure: no globals, no I/O, no runtime hooks.
// <<LAYER-MODE-ARGS-START>>
// layer_author.js args mode=layer forwards (all it reads but workflow_dir/mode/nested, set below); others stay.
const LAYER_MODE_FORWARD = ['task_dir', 'gpu_ids', 'eval_dir', 'route', 'direct_minutes', 'direct_fixes',
  'direct_speed_refines', 'direct_speed_target', 'direct_speed_minutes', 'direct_fallback', 'direct_resume',
  'probe_steps', 'probe_repeats', 'contract_draft', 'fit_params', 'fit_params_hints', 'fit_params_ar_probe',
  'reuse_refs', 'fresh_contract', 'stage_budget', 'stage_refines', 'stage_parallel', 'stage_ids', 'gate_lock_retries',
  'fuse_gate_fixes', 'budget', 'optimize_walkback', 'candidate_floor', 'progress_delta', 'deep_cost',
  'workload_spec_path', 'expected_gfx', 'use_learned_kb', 'llm_stats', 'agent_timeout_ms', 'agent_retries',
  'agent_stall_ms', 'prune_cache', 'exec_wrap', 'run_tag', 'framework_src', 'start_from', 'stop_after', 'task', 'exp_root',
  'old_kernel_src', 'old_task_dir', 'old_contract'];
// kernel-lane args: mode=layer nests no kernel_lane
const LAYER_MODE_REFUSED = ['optimizer', 'backends', 'gpus_per_job', 'job_gpu_ids', 'kernel_lane_script'];
const LAYER_MODE_SPEED_DEFAULTS = { direct_speed_refines: 3, direct_speed_target: 1.0, direct_speed_minutes: 60 };
const layerModeGiven = (v) => v != null && v !== '' && !(Array.isArray(v) && !v.length);
// The args of workflow(<kernelWfDir>/layer/layer_author.js) for the caller's args `src`; throws on a conflict.
function layerModeArgs(src, kernelWfDir) {
  const a = src || {};
  const kdir = String(kernelWfDir || '').replace(/\/+$/, '');
  if (!kdir) throw new Error('mode=layer: the kernel_workflow dir is required');
  const bad = LAYER_MODE_REFUSED.filter((k) => layerModeGiven(a[k]));
  if (bad.length) throw new Error(`mode=layer does not take args.${bad.join(', args.')} (it nests no kernel_lane)`);
  if (layerModeGiven(a.budget) && Number(a.budget) !== 0) {
    throw new Error(`mode=layer runs no Optimize (args.budget must be 0 or absent, got '${a.budget}'): ` +
      'the KF flow runs it later (top-level layer_author.js start_from=optimize)');
  }
  if (!layerModeGiven(a.task_dir)) throw new Error('mode=layer needs args.task_dir (a frozen layer task)');
  if (!layerModeGiven(a.gpu_ids)) throw new Error('mode=layer needs args.gpu_ids (frozen TP groups of the task)');
  const lm = String(layerModeGiven(a.layer_mode) ? a.layer_mode : 'author').trim().toLowerCase();
  if (lm !== 'author' && lm !== 'requalify') throw new Error(`args.layer_mode must be author or requalify, got '${a.layer_mode}'`);
  const out = {};
  for (const k of LAYER_MODE_FORWARD) if (layerModeGiven(a[k])) out[k] = a[k];
  for (const [k, v] of Object.entries(LAYER_MODE_SPEED_DEFAULTS)) if (out[k] == null) out[k] = v;
  if (out.route == null) out.route = 'direct';
  if (out.direct_fallback == null) out.direct_fallback = 'none';
  return Object.assign(out, { budget: 0, mode: lm, workflow_dir: kdir, nested: true });
}
// <<LAYER-MODE-ARGS-END>>

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { LAYER_MODE_FORWARD, LAYER_MODE_REFUSED, LAYER_MODE_SPEED_DEFAULTS, layerModeGiven, layerModeArgs };
}
