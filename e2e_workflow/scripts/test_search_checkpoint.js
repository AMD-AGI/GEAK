// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Run the whole workflow with no agents, GPU, filesystem writes or timers.
'use strict';
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');

const source = fs.readFileSync(path.join(__dirname, '..', 'e2e_workflow.js'), 'utf8');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const execute = new AsyncFunction('args', 'agent', 'workflow', 'parallel', 'phase', 'log',
  'process', 'setTimeout', 'saveSearchCheckpoint', source.replace('export const meta', 'const meta'));
const args = {
  model_path: '/model', workflow_dir: '/wf', eval_dir: '/eval', expected_gfx: 'gfx942',
  expected_target: 'mi300x', tp: 1, gpu_ids: '3', head_budget: 3, budget: 6,
  min_kernel_tasks: 1, warm_start: 'reference', kb_defer_to_interface: true, ab_finish_retries: 0,
};
const kernel = short_name => ({ short_name, pct_gpu_time: 20 });
const win = (base, next) => ({
  gate: 'accepted', ab_complete: true, output_parity: 'pass', parity_kind: 'accuracy',
  ref_med: base, cand_med: next, e2e_throughput_tok_s: next, accepted_overlay: `/overlay/${next}`,
  e2e_delta_pct: (next / base - 1) * 100,
});
function answer(label) {
  if (label === 'director:setup') return {
    eval_dir: '/eval', baseline_throughput_tok_s: 100, gfx: 'gfx942',
    device_target: 'mi300x', physical_cu_count: 304,
  };
  if (label === 'warm_start:resolve') return { match_tier: 'exact', read_plane: 'local', candidates: [] };
  if (label.startsWith('profiler:')) return {
    profile_topN_json: `/${label}`, profile_workload_json: '/workload', shift_note: label, top_kernels: [],
  };
  if (label === 'architect:strategize') return {
    config_directions: [{ axis: 'batch' }], head_candidates: [], kernel_candidates: [],
  };
  if (label === 'config_tuner:sweep') return { best_throughput_tok_s: 110, accepted_flags: '--batch 8' };
  if (label === 'architect:re-strategize') return {
    head_candidates: ['bad', 'live', 'empty', 'overBudget'].map(device_kernel => ({
      device_kernel, entity_kind: 'gpu_kernel', op_kind: 'gemm', pct_gpu_time: 40,
    })),
    kernel_candidates: [kernel('won')],
  };
  if (label === 'tuning_specialist:tune') return { gate: 'no_win', summary: 'no change' };
  if (label === 'extract_op gemm0') return { smoke: 'fail' };
  if (label.startsWith('extract_op ')) {
    const device_kernel = label.endsWith('1') ? 'live' : 'empty';
    const target_callable = 'pkg:fn';
    return {
      task_dir: '/op', smoke: 'pass', baseline_frozen: true, op_kind: 'gemm', target_callable,
      seam_candidates: [{ target_callable, device_kernels: [device_kernel], role: 'op_seam', depth: 1 }],
      selection_validation: {
        contract: 'kernel_selection', ok: true, deepest_verified: true, target_callable, device_kernel,
        total_calls_observed: 1, target_marker_calls: 1, matched_kernel_calls: 1,
        candidate_targets_tested: [target_callable],
      },
    };
  }
  if (label === 'bakeoff gemm1') return {
    gate: 'have_winner', isolated_speedup: 2, winner_kind: 'env', apply_env: 'WIN=1', winner_backend: 'light',
  };
  if (label === 'bakeoff gemm2') return { gate: 'author_recommended', author_plan: [] };
  if (label === 'integrate gemm1:light') return win(110, 112);
  if (label === 'architect:plan m2') return { kernel_candidates: [kernel('pending')] };
  if (label === 'architect:plan m3') return { kernel_candidates: [kernel('failed')] };
  if (label === 'extract failed') return { editable: false };
  if (label.startsWith('extract ')) return { task_dir: label, unittest_smoke: 'pass', baseline_frozen: true };
  if (label === 'integrate won') return win(112, 114);
  if (label === 'integrate pending') return { gate: 'incomplete', ab_complete: false };
  if (label === 'finish-integrate pending') return win(114, 116);
  if (label.startsWith('persist-e2e-checkpoint:')) return { written: true, checkpoint_sha256: label };
  return {};
}

const json = value => JSON.parse(JSON.stringify(value));
const phases = ['config', 'tune', 'head', 'kernel', 'final', 'profile'];
async function run(options, enabled = true, clock = undefined) {
  const calls = [], snapshots = [], lanes = [];
  const record = (label, payload) => calls.push([label, createHash('sha256').update(payload).digest('hex')]);
  const agent = async (prompt, { label }) => {
    record(label, prompt);
    if (label === 'clock' && clock !== undefined) return clock;
    return answer(label);
  };
  const lane = async (ref, input) => {
    record('lane', JSON.stringify(input));
    lanes.push(json(input));
    return { final_geomean: 2, final_patch: '/candidate', warm_start: { slug: 'prior' } };
  };
  const save = (next, state) => snapshots.push({ next, state: json(state), offset: calls.length });
  const noop = () => {};
  const result = await execute(json(options), agent, lane, jobs => Promise.all(jobs.map(job => job())),
    noop, noop, { env: { GEAK_LIVE_TRACE: '0' } }, undefined, enabled ? save : undefined);
  return { result: json(result), snapshots, calls, lanes };
}

async function verify(options) {
  const full = await run(options);
  const off = await run(options, false);
  assert.deepEqual(off.calls, full.calls, 'checkpoints add no agent calls and change no prompts');
  assert.deepEqual(off.result, full.result);
  assert.ok(!('search_progress' in full.result.state));
  for (const { next, state, offset } of full.snapshots) {
    assert.equal(state.eval_dir, '/eval');
    assert.ok(Array.isArray(state.history.ledger));
    for (const key of ['headQueue', 'kernelQueue', 'accepted_heads', 'accepted_kernels', 'pending_integrations'])
      assert.ok(Array.isArray(state[key]), key);
    const resumed = await run({ ...options, state, phases: phases.slice(phases.indexOf(next)).join(',') });
    assert.deepEqual(resumed.calls, full.calls.slice(offset), `dispatch and prompts after ${next} at ${offset}`);
    assert.deepEqual(resumed.result, full.result, `result after ${next} at ${offset}`);
  }
  return full;
}

(async () => {
  const { result, snapshots } = await verify(args);
  assert.deepEqual(snapshots.map(s => s.next),
    ['config', 'tune', 'head', 'head', 'head', 'head', 'kernel', 'kernel', 'kernel', 'kernel', 'final']);
  assert.equal(result.head_used, 3);
  assert.deepEqual(result.accepted_heads.map(h => h.short_name), ['gemm1']);
  assert.equal(result.budget_used, 3, 'two no-improvement rounds stop before the budget');
  assert.equal(result.milestones, 3);
  assert.deepEqual(result.accepted_kernels.map(k => k.short_name), ['won', 'pending']);
  assert.equal(snapshots.at(-1).state.pending_integrations[0].inputs.KERNEL_RESULT.final_patch, '/candidate');
  assert.equal(result.kb_recall.kernel.length, 2);
  assert.equal(result.kb_warm_start.read_plane, 'local');
  // A 2h campaign reserves 24min for the final phase + 12min of in-grant slack.
  // After 55min the original dispatch cutoff (60% of 84min) is already past,
  // even though a fresh 65min run would still schedule more head work.
  const timed = { ...args, time_budget_s: 7200, search_budget_s: 7200 };
  const first = await run(timed);
  const reserve = first.result.ablation.budgets_ms.validation_reserve;
  assert.equal(reserve, 36 * 60000);
  const head = first.snapshots.find(s => s.next === 'head');
  const resume = seconds => run({ ...timed, state: head.state, phases: 'head,kernel,final,profile',
    time_budget_s: seconds });
  const early = await resume(6600);
  assert.ok(early.calls.some(([label]) => label.startsWith('extract_op ')));
  for (const seconds of [3900, 1800]) {
    const late = await resume(seconds);
    assert.equal(late.result.ablation.budgets_ms.validation_reserve, reserve);
    assert.equal(late.result.ablation.budgets_ms.total_time_budget, seconds * 1000);
    assert.ok(!late.calls.some(([label]) => label.startsWith('extract') || label === 'lane'));
    assert.ok(late.calls.some(([label]) => label.toLowerCase().includes('finalize')));
  }
  assert.equal((await run(timed, false)).result.ablation.budgets_ms.validation_reserve, 24 * 60000);
  // Non-AgentX budgeted runs and checkpoint resumes pass deadline_epoch honoring the pinned reserve.
  const timedWithClock = await run(timed, true, { epoch: 1800000000 });
  assert.ok(timedWithClock.lanes.length > 0);
  for (const input of timedWithClock.lanes) {
    assert.equal(input.deadline_epoch, 1800000000 + 5040);
    assert.equal(input.round_tail_s, 0);
    assert.equal(input.no_stop_s, 5040 + 86400);
  }
  const resumedWithClock = await run({ ...timed, state: head.state, phases: 'head,kernel,final,profile',
    time_budget_s: 6600 }, true, { epoch: 1800000000 });
  assert.ok(resumedWithClock.lanes.length > 0);
  for (const input of resumedWithClock.lanes) {
    assert.equal(input.deadline_epoch, 1800000000 + 4440);
    assert.equal(input.round_tail_s, 0);
    assert.equal(input.no_stop_s, 4440 + 86400);
  }
  const unbudgeted = await run(args, true, { epoch: 1800000000 });
  assert.ok(unbudgeted.lanes.length > 0);
  assert.ok(!unbudgeted.calls.some(([label]) => label === 'clock'));
  assert.ok(unbudgeted.lanes.every(input => !('deadline_epoch' in input)));
  const subset = await verify({ ...args, phases: 'setup,config,kernel,final' });
  assert.ok(!subset.calls.some(([label]) => label.startsWith('extract_op ') || label === 'tuning_specialist:tune'));
  const disabled = await verify({ ...args, config_tune: false, tuning_skillset: false });
  assert.ok(!disabled.calls.some(([label]) => label === 'config_tuner:sweep' || label === 'tuning_specialist:tune'));
  for (const variant of [{ deep_mode: true }, { fast_mode: true }, { gpu_ids: '0,1' },
    { tp: 2 }, { serving_gpu: '0,1' }, { ablation_arm: 'B5' }, { workload_kind: 'agentx_trace_replay' }]) {
    const unsupported = await run({ ...args, ...variant, phases: 'final', state: { eval_dir: '/eval' } });
    assert.deepEqual(unsupported.snapshots, [], JSON.stringify(variant));
  }
  console.log('PASS: every serial search boundary resumes the exact remaining work.');
})().catch(error => { console.error(error); process.exitCode = 1; });
