// mode=mega end to end with scripted agents (no GPU, no LLM): a two-launch candidate is authored, scored by
// Verify, re-tested as a finalist and delivered; a slower or uncalibrated run delivers nothing; a faster
// unfused candidate is delivered unless the run requires fusion; with the experience store on, a stored
// implementation seeds a lane, cited cards are joined to their result, and the delivered win is written back.
//   node kernel_workflow/tests/test_mega_flow.mjs
import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const SCRIPT = resolve(HERE, '..', 'kernel_lane.js');
const E = '/x/eval';
const GUARDS = { target: 't64', regression: 'r8192' };
const pairs = (s) => [...Array(6).keys()].flatMap((i) => [
  { guard: GUARDS.target, base: 1 + i * 0.001, cand: (1 + i * 0.001) / s },
  { guard: GUARDS.regression, base: 2, cand: 2 },
]);
const perCase = (s) => [{ name: GUARDS.target, baseline_ms: 1, optimized_ms: 1 / s, speedup: s },
  { name: GUARDS.regression, baseline_ms: 2, optimized_ms: 2, speedup: 1 }];

function scripted(opts) {
  const speed = opts.speed;
  const n = opts.launches || 2;
  let epoch = 1800000000;
  let verifies = 0;
  const pc = { ran: true, claim_complete: true, attempt_id: 'pc1', evidence_manifest: 'm', switch_present: true,
    measured_pct: opts.controlPct, passed: true, control_pairs_pct: [-6, -6, -6, -6, -6],
    null_pairs_pct: [0.2, -0.3, 0.1, 0.2, -0.1, 0.3, -0.2, 0.1] };
  const verify = { status: 'verified', correctness: 'pass', verified_geomean: speed, claim_complete: true,
    attempt_id: 'a', evidence_manifest: 'ev', candidate_head: 'abc1234', per_case: perCase(speed),
    accuracy_results: [{ metric: 'relL2', value: 0.05, threshold: 0.1, guard: GUARDS.target }],
    launch_shape: { launches_base: 4, launches_cand: n }, reps: 6, null_arm_pct: 0.3, paired_readings: pairs(speed),
    liveness: 'pass', replay_count: 30, graph_safe: 'pass', activation_confirmed: 'yes', activation_on_hardware: 'yes',
    artifact_hash_base: 'h0', artifact_hash_candidate: 'h1', touched_files: ['k.py'] };
  return [
    [/^director:setup$/, () => ({ eval_dir: E, workspace: `${E}/workspace`, baseline_dir: `${E}/baseline`, kernel_name: 'moe',
      baseline_frozen: true, mega_workspace_from_original: true, workflow_revision: 'rev', device_gfx: 'gfx950' })],
    // Wall clock: each read advances opts.tick seconds (default 60); clock:false = unreadable.
    [/^mega clock /, () => (opts.clock === false ? {} : { epoch: (epoch += opts.tick || 60) })],
    [/^warm_start:resolve$/, () => ({ read_reason: 'read', slug: 'moe__mega__gfx950', canonical_id: 'geak:kernel:moe',
      candidates: [{ rank: 1, slug: 'moe__mega__gfx950', speedup: 1.2, direction: 'xcd-local', patch_path: '/kb/p.diff',
        exp_dir: '/kb/e1' }] })],
    [/^tech_lead:analyze$/, () => ({ kernel_type: 'moe', roadmap_summary: 'fuse', modifiable_files: ['k.py'],
      candidate_directions: [{ id: 'D1', title: 'two launches', prompt: 'fuse', launch_count: 2 }] })],
    [/^benchmark_engineer$/, () => ({ commandment_path: `${E}/COMMANDMENT.md`, baseline_geomean_ms: 1.4,
      baseline_per_case: [{ name: GUARDS.target, baseline_ms: 1 }, { name: GUARDS.regression, baseline_ms: 2 }],
      positive_control: pc })],
    [/^mega recalibration/, () => ({ positive_control: pc })],
    [/^mega:plan r1$/, () => ({ stop: false, reasoning: 'r', directions: [{ id: 'd1', title: 'fuse', prompt: 'p',
      candidate_id: 'fused', base_candidate_id: 'frozen_baseline', launch_count: n,
      ...(opts.kb ? { kb_seed: 'kb_1', learned_refs: ['card-a'] } : {}) }] })],
    // A plan that names a new lane while 'fused' is unfinished still continues 'fused'.
    [/^mega:plan r2$/, () => (opts.failFirst ? { stop: false, reasoning: 'r', directions: [{ id: 'd2', title: 'fix',
      prompt: 'p', candidate_id: 'other', base_candidate_id: 'frozen_baseline', launch_count: 2 }] }
      : { stop: true, reasoning: 'done', directions: [] })],
    [/^mega:plan r\d+$/, () => ({ stop: true, reasoning: 'done', directions: [] })],
    [/^mega:search:fused$/, () => ({ candidate_id: 'fused', candidate_status: 'runnable', claim_complete: true,
      head: 'abc1234', launch_count: n, build: true, gpu_executed: true, activation: { switch_name: 'FUSE' } })],
    [/^mega:verify:fused$/, () => (opts.failFirst && verifies++ === 0
      ? { ...verify, status: 'correctness_failed', correctness: 'fail' } : verify)],
    [/^mega (candidate state|state verify)/, (p) => {
      const seq = Number((p.match(/STATE_SEQUENCE: (\d+)/) || [])[1]);
      const gen = (p.match(/STATE_GENERATION: (\S+)/) || [])[1];
      return { state_written: true, state_sequence: seq, state_generation: gen };
    }],
    [/^director:mega-finalist-1$/, () => ({ claim_complete: true, attempt_id: 'f', evidence_manifest: 'fe',
      selected_candidate_id: 'fused', selected_tree: `${E}/mega_selected`, selected_head: 'sel1234',
      materialized_from_head: 'abc1234', selected_score: speed, candidates: [{ candidate_id: 'fused',
        tree: '/x/state/candidates/fused/tree', head: 'abc1234', score: speed, status: 'verified', claim_complete: true,
        correctness: 'pass', accuracy_metric: 'relL2', accuracy_value: 0.05, guards_pass: true, path_marker: 'MEGA',
        path_marker_count: 8, launches: n, launches_base: 4, graph_safe: 'pass', liveness_replays: 256,
        artifact_distinct: 'yes', artifact_hash_base: 'h0', artifact_hash_candidate: 'h1',
        replay_results: [GUARDS.target, GUARDS.regression].map((g) => ({ guard: g, count: 256, status: 'pass', graph_safe: 'pass' })),
        paired_readings: pairs(speed), null_arm_pct: 0.3, per_case: perCase(speed) }] })],
    [/^director:mega-identity-1$/, () => ({ passed: true, selected_candidate_id: 'fused', source_head: 'abc1234',
      materialized_head: 'sel1234' })],
    [/^tech_lead:report$/, () => ({ final_speedup_geomean: speed, report_path: `${E}/report.md`,
      final_patch: `${E}/final_patch.diff`, rounds: 2 })],
    [/^director:validate$/, () => ({ director_verified_speedup_geomean: speed, validation_status: 'accepted',
      correctness: 'pass', materialization_matches: true, final_patch_verified: true, selected_source_head: 'abc1234',
      selected_materialized_head: 'sel1234', per_case: perCase(speed) })],
    [/^kb:write$/, () => ({ written: true, slug: 'moe__mega__gfx950' })],
    [/^(storage:reclaim|update_experience|kb:)/, () => ({ ok: true, filed: 1, card_path: 'c.md' })],
  ];
}

async function run(opts) {
  const answers = scripted(opts);
  const calls = [];
  const prompts = {};
  const agent = async (prompt, o = {}) => {
    calls.push(o.label);
    prompts[o.label] = String(prompt);
    for (const [re, f] of answers) if (re.test(String(o.label || ''))) return f(prompt);
    throw new Error(`unscripted agent ${o.label}`);
  };
  const parallel = (ts) => Promise.all(ts.map((t) => Promise.resolve().then(t).catch(() => null)));
  const pipeline = async (items, ...stages) => Promise.all((items || []).map(async (it, i) => {
    let prev = it;
    for (const st of stages) prev = await st(prev, it, i);
    return prev;
  }));
  const args = { mode: 'mega', kernel_path: '/k/task', workflow_dir: '/wf', exp_root: '/x/exp', state_dir: '/x/state',
    budget: 4, gpu_ids: '0,1,2,3,4,5,6,7', gpus_per_job: 8, agent_timeout_ms: 0, update_experience: 'off',
    use_learned_kb: 'false', warm_start: 'off', target_guards: [GUARDS.target], regression_guards: [GUARDS.regression],
    required_pairs: 5, required_replays: 256, baseline_launch_count: 4, launch_target: 2,
    mega_candidate_timeout_s: 7200, mega_stop_on_deliverable: 'false',
    positive_control: { name: 'delay', expected_pct_lo: -9, expected_pct_hi: -4, magnitude: 'constructed' },
    ...(opts.args || {}) };
  const src = (await readFile(SCRIPT, 'utf8')).replace(/^[ \t]*export\s+(?=(const|let|var|function|class|async|default)\b)/gm, '');
  const fn = new (Object.getPrototypeOf(async function () {}).constructor)(
    'agent', 'parallel', 'pipeline', 'phase', 'log', 'workflow', 'args', 'budget', src);
  const result = await fn(agent, parallel, pipeline, () => {}, () => {}, async () => null, args, {});
  return { result, calls, prompts };
}

let failures = 0;
const ok = (cond, msg) => { console.log(`  ${cond ? 'ok' : 'FAIL'}: ${msg}`); if (!cond) failures++; };

const good = await run({ speed: 1.12, controlPct: -6 });
ok(good.result.mega_deliverable === true && Math.abs(good.result.final_speedup - 1.12) < 1e-6,
  `a scored two-launch candidate is re-tested and delivered (${good.result.mega_note})`);
ok(good.calls.includes('mega:search:fused') && good.calls.includes('mega:verify:fused') &&
  good.calls.includes('director:mega-finalist-1') && good.calls.includes('director:validate'),
  'the round runs plan -> engineer -> Verify, then the finalist re-test and validation');
ok(!good.calls.some((l) => /^(commit|integrate|tech_lead:memory) r/.test(l)),
  'mode=mega never merges or commits into CANONICAL');

const retry = await run({ speed: 1.12, controlPct: -6, failFirst: true });
ok(retry.result.mega_deliverable === true && retry.calls.filter((l) => l === 'mega:search:fused').length === 2 &&
  !retry.calls.includes('mega:search:other'), 'a candidate that failed Verify is continued in the next round, not replaced');

const slow = await run({ speed: 0.97, controlPct: -6 });
ok(slow.result.mega_deliverable === false && !slow.calls.includes('director:mega-finalist-1'),
  'a candidate slower than the frozen baseline is never a finalist');

const blind = await run({ speed: 1.12, controlPct: -0.4 });
ok(blind.result.mega_deliverable === false && blind.calls.filter((l) => /^mega recalibration/.test(l)).length === 2,
  'a positive control that misses its band blocks delivery after two fresh re-measurements');

const unfused = await run({ speed: 1.08, controlPct: -6, launches: 4 });
ok(unfused.result.mega_deliverable === true && Math.abs(unfused.result.final_speedup - 1.08) < 1e-6,
  'the fastest verified candidate is delivered even when it keeps the baseline\'s launches');
const mustFuse = await run({ speed: 1.08, controlPct: -6, launches: 4, args: { mega_launch_gate: 'true' } });
ok(mustFuse.result.mega_deliverable === false && !mustFuse.calls.includes('mega:search:fused'),
  'with mega_launch_gate=true an unfused direction is refused before authoring');

// A 3 h budget keeps a 1.5 h final reserve: charged at its allocated time, one turn spends the window; at the
// time it really took (minutes here), the failed first turn is continued in round 2.
const tight = { mega_time_budget_s: 10800, mega_final_reserve_s: 5400 };
const wall = await run({ speed: 1.12, controlPct: -6, failFirst: true, args: tight });
const modeled = await run({ speed: 1.12, controlPct: -6, failFirst: true, clock: false, args: tight });
ok(wall.calls.filter((l) => l === 'mega:search:fused').length === 2 &&
  modeled.calls.filter((l) => l === 'mega:search:fused').length === 1,
  'rounds are charged the wall time they took; an unreadable clock falls back to the allocated time');

const kb = await run({ speed: 1.12, controlPct: -6, kb: true,
  args: { warm_start: 'on', use_learned_kb: 'true', update_experience: 'on' } });
ok(kb.result.mega_deliverable === true && /KB_STARTING_POINTS/.test(kb.prompts['mega:plan r1']) &&
  /KB_SEED_PATCH[\s\S]*\/kb\/p\.diff/.test(kb.prompts['mega:search:fused']),
  'a stored implementation is offered to the planner and seeds the new lane');
ok(kb.result.learned_citations.length === 1 && kb.result.learned_citations[0].became_winner === true &&
  kb.calls.includes('kb:cite'), 'a cited card is joined to the measured result of its direction');
ok(kb.calls.includes('update_experience') && /--parent "\/kb\/e1"/.test(kb.prompts['kb:write'] || ''),
  'the delivered win is written back with the stored entry it descends from');

console.log(failures ? `FAILED: ${failures}` : 'PASS: mode=mega flow');
process.exit(failures ? 1 : 0);
