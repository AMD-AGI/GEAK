#!/usr/bin/env node
// Regression guard for layer_author.js (no GPU, no agent, no network).
//
// The Workflow runtime globals (args/phase/log/workflow/agent/parallel/pipeline/budget) are stubbed and
// the REAL script body is run the way the runtime runs it (wrapped in an async function, which is why a
// top-level `return` is legal). Each test decides what every agent-run script / role returns and what
// every kernel_lane call returns, then checks routing, gating and the arguments handed to kernel_lane.
//
// Run:  node kernel_workflow/layer/tests/test_layer_author.js
'use strict';
const fs = require('fs');
const path = require('path');

const LAYER_DIR = path.resolve(__dirname, '..');
const KWF = path.resolve(LAYER_DIR, '..');
const SRC = fs.readFileSync(path.join(LAYER_DIR, 'layer_author.js'), 'utf8');
const BODY = SRC.replace(/^export const meta/m, 'const meta');

let failures = 0;
const ok = (cond, msg, detail) => {
  if (!cond) { console.error('  FAIL:', msg, detail !== undefined ? '->  ' + JSON.stringify(detail).slice(0, 1500) : ''); failures++; }
  else console.log('  ok:', msg);
};
// A prompt with its shell single-quote escapes ('\'') undone, so the command inside reads as written.
const unq = (p) => String(p || '').replace(/'\\''/g, "'");

function build(argsObj, stubs) {
  const s = stubs || {};
  const trace = { phases: [], logs: [], lanes: [], labels: [], prompts: {} };
  const g = {
    args: argsObj,
    phase: (t) => trace.phases.push(t),
    log: (m) => trace.logs.push(m),
    workflow: async (ref, a) => {
      trace.lanes.push({ scriptPath: ref.scriptPath, args: a });
      if (s.lane) return s.lane(a);
      return a.mode === 'optimize'
        ? { validation_status: 'accepted', final_speedup: 2.5, eval_dir: '/e/optimize', final_patch: '/e/optimize/p.diff', rounds: 3 }
        : { authored: true, validation_status: 'accepted', final_speedup: 1.0, eval_dir: '/e/author' };
    },
    agent: async (p, o) => {
      const label = (o && o.label) || '';
      trace.labels.push(label);
      trace.prompts[label] = p;
      return s.agent ? s.agent(label, p) : null;
    },
    parallel: async (thunks) => Promise.all(thunks.map((t) => t().catch(() => null))),
    pipeline: async (items) => items,
    budget: { total: null, spent: () => 0, remaining: () => Infinity },
  };
  const fn = new Function(...Object.keys(g), `return (async () => { ${BODY} })();`);
  return { run: () => fn(...Object.values(g)), trace };
}

const TASK = '/eval/layers/moe_swa_task';
// DEFAULT = no args.route (route=direct); BASE pins route=stages for the stage-path tests.
const DEFAULT = { workflow_dir: KWF, task_dir: TASK, gpu_ids: '2+3+4+5,6+7+0+1', llm_stats: 'false' };
const BASE = { ...DEFAULT, route: 'stages' };

const STAGES = [
  { id: 'attn_in', task_dir: '/st/attn_in', tp: 1, op_spec: { op: 'rmsnorm_qkv' } },
  { id: 'o_proj_ar', task_dir: '/st/o_proj_ar', tp: 4, op_spec: { op: 'gemm_allreduce' } },
];
const finishStage = (s) => ({ id: s.id, task_dir: `/gen/${s.id}`, tp: s.tp,
  op_spec: { op_kind: 'mk_stage', stage: s.id, tp: s.tp, device_function: `kernel_src/stage_${s.id}.py:stage_${s.id}`,
    rules: ['Read the authoring file first; it is the task statement.'] } });

// Results keyed by label prefix; `over` replaces any of them (a value, or a function of the label).
function roles(over) {
  const o = over || {};
  const table = {
    task_info: { ok: true, problems: [], task_dir: TASK, eval_dir: '/eval', layer_kind: 'moe_swa', framework: 'vllm',
      tp: 4, required_gpu_count: 4, level: 'L4', return_status: 'frozen', ut_mode: 'lite', model_path: '/models/m', widths: [1],
      tp_groups: [['2', '3', '4', '5'], ['6', '7', '0', '1']], siblings: [] },
    'freeze_loader:collect': { eval_dir: '/eval', device_gfx: 'gfx942', device_target: 'mi300x',
      device_name: 'AMD Instinct MI300X', physical_cu_count: 304, framework: { name: 'vllm' }, smoke: 'pass', notes: '',
      layers: [{ layer_kind: 'moe_swa', task_dir: TASK, smoke: 'pass', widths: [1], op_spec: { kind: 'layer', cuda_graph_safe: false } }] },
    'contract_draft:': { ok: true, out_dir: '/eval/contracts/moe_swa', n_stages: 2, recipes: ['attn_qkv_paged'] },
    'layer_architect:contract': { ok: true, stages: STAGES, widths_feasible: [1], numerics: { out: 0.02 },
      cu_plan: {}, refusals: [{ what: 'ep', reason: 'EP is not built', fallback: 'native' }], stages_json: '/eval/contracts/moe_swa/stages.json' },
    'contract_finish:': { ok: true, problems: [], stages: STAGES.map(finishStage),
      refusals: [{ what: 'ep', reason: 'expert parallel not built', fallback: 'native' }] },
    'stage_refresh:': { ok: true, stale: [], rebuilt: [], problems: [] },
    'stage_gate:': { ok: true, problems: [], warnings: [], speedup: 0.4 },
    'layer_architect:split': { ok: true, stages: [{ id: 'o_proj', task_dir: '/st/o_proj', tp: 1 },
      { id: 'ar', task_dir: '/st/ar', tp: 4 }] },
    'fuse_prepare:fuse': { ok: true, workspace: '/eval/fuse/moe_swa/workspace', problems: [] },
    'fusion_engineer:fuse': { fused: true, milestone: 'persistent', correctness: 'PASS on 4 ranks', speedup: 0.9, launches_per_layer: 1 },
    'fuse_prepare:direct': { ok: true, workspace: '/eval/direct/moe_swa/workspace', problems: [],
      template_fills: [{ stage: 'attn_in', ok: true }, { stage: 'o_proj_ar', ok: false }] },
    'fusion_engineer:direct': { fused: true, milestone: 'D3', correctness: 'pass', speedup: 0.3 },
    'fuse_extract:direct': { ok: true, stages: [], problems: [] },
    'fuse_gate:': { ok: true, problems: [], warnings: [], speedup: 0.37, launches_per_layer: 1, native_launches_per_layer: 18 },
    'fuse_install:': { ok: true, problems: [] },
    'fuse_keep:': null,   // nothing kept: no direct speed refine unless a test sets it
    'fuse_tree:': null,   // kernel_src hash not read: a contract-category gate is followed by the usual gate unless a test sets it
    'resume_tree:': null,   // direct_resume: the workspace's git status not read (= no uncommitted change) unless a test sets it
    'timeout_tree:': null,  // a timed-out direct author: its workspace's commits not read unless a test sets it
    'optimize_task:': { ok: true, task: '/eval/optimize/moe_swa/task', seed_sha256: 'feed',
      perf_baseline: { kind: 'kernel_src', dir: 'seed_src' } },
    'optimize_accept:': { ok: true, walked_back: 0, reached_seed: false,
      winner: { label: 'worktree', speedup: 0.95, gate: '/eval/optimize/moe_swa/accept/wb0/gate.json', warnings: [] },
      tried: [{ label: 'worktree', ok: true, speedup: 0.95 }] },
    'handback_pack:': { ok: true, problems: [] },
    'handback_check:': { ok: true, problems: [], refusals_added: [] },
    'reporter:report': { report_path: '/eval/final_report.md' },
  };
  return (label) => {
    const key = Object.keys(table).find(k => label.startsWith(k));
    if (!key) return null;
    if (Object.prototype.hasOwnProperty.call(o, key)) {
      const v = o[key];
      return typeof v === 'function' ? v(label) : v;
    }
    return table[key];
  };
}

const authorLanes = (t) => t.lanes.filter(l => l.args.mode === 'author');
const optLanes = (t) => t.lanes.filter(l => l.args.mode === 'optimize');
const uniq = (xs) => xs.filter((x, i, a) => a.indexOf(x) === i);
const SKEL_FLAG = new RegExp('--' + 'skel' + 'eton\\b');

// Runs fn with the hung-agent guard's timer (agent_timeout_ms, hours) cut to a few ms; an agent stubbed with
// HANG never returns, so the guard resolves it to null as it does for an author that ran out of time.
const HANG = () => new Promise(() => {});
async function fastGuard(fn) {
  const real = global.setTimeout;
  global.setTimeout = (f, ms, ...rest) => real(f, ms >= 60000 ? 5 : ms, ...rest);
  try { return await fn(); } finally { global.setTimeout = real; }
}

async function throws(a, stubs) {
  try { await build(a, stubs || { agent: roles() }).run(); } catch (e) { return String(e.message || e); }
  return '';
}

(async () => {
  console.log('A) argument validation');
  for (const [bad, why] of [
    [{ ...BASE, workflow_dir: '' }, 'workflow_dir is required'],
    [{ ...BASE, task_dir: '' }, 'task_dir is required'],
    [{ ...BASE, task_dir: 'eval/layers/t' }, 'absolute path'],
    [{ ...BASE, gpu_ids: '' }, 'gpu_ids is required'],
    [{ ...BASE, gpu_ids: '0+1+2+3,3+4+5+6' }, 'twice'],
    [{ ...BASE, gpu_ids: '0,a' }, 'non-numeric'],
    [{ ...BASE, model_path: '/m' }, 'args.model_path is not an argument'],
    [{ ...BASE, stage_min_speedup: 0.2 }, 'args.stage_min_speedup is not an argument'],
    [{ ...BASE, stage_perf_budget: 5 }, 'args.stage_perf_budget is not an argument'],
    [{ ...BASE, tp: 4 }, 'args.tp is not an argument'],
    [{ ...BASE, route: 'fast' }, 'route must be stages or direct'],
    [{ ...BASE, start_from: 'freeze' }, 'start_from must be one of contract, stageauthor, fuse, optimize'],
    [{ ...BASE, stop_after: 'harden' }, 'stop_after must be one of'],
    [{ ...BASE, start_from: 'fuse', stop_after: 'contract' }, 'does nothing'],
    [{ ...BASE, stage_ids: 'attn_in' }, 'needs stop_after=stageauthor'],
    [{ ...BASE, eval_dir: '/other' }, 'is not the eval dir of args.task_dir'],
    [{ ...BASE, start_from: 'stageauthor', fresh_contract: 'true' }, 'fresh_contract undoes the Contract'],
    [{ ...BASE, reuse_refs: 'true', fresh_contract: 'false' }, 'reuse_refs needs fresh_contract'],
    [{ ...BASE, route: 'direct', direct_fallback: 'hybrid' }, 'direct_fallback must be none or stages'],
    [{ ...BASE, route: 'direct', stop_after: 'stageauthor' }, 'route=direct has no stageauthor'],
    [{ ...BASE, route: 'direct', direct_minutes: 240 }, 'leaves the route=direct author no time'],
    [{ ...BASE, stage_budget: '{"attn_in": -1}' }, 'not a whole number'],
    [{ ...BASE, route: 'direct', direct_fallback: 'stages', start_from: 'optimize' }, 'start_from=optimize with route=direct needs direct_fallback=none'],
  ]) {
    const err = await throws(bad);
    ok(err.includes(why), `rejects: ${why}`, err);
  }
  {
    const b = build({ ...BASE, model_path: '/m' }, { agent: roles() });
    try { await b.run(); } catch (e) { /* expected */ }
    ok(b.trace.labels.length === 0 && b.trace.lanes.length === 0, 'an argument error runs nothing', b.trace.labels);
  }
  ok((await throws({ ...BASE, eval_dir: '/eval/' })) === '', 'args.eval_dir naming the task\'s eval dir is accepted');
  ok((await throws({ ...BASE, task_dir: TASK.replace('/layers/', '//layers/./') })) === '',
    'a task_dir with // and /./ is normalized and still matches its collect row');
  ok((await throws({ ...BASE, task_dir: TASK.replace('/layers/', '/x/../layers/') })).includes("must not contain '..'"),
    'a task_dir with .. is refused');
  {
    const b = build({ ...BASE }, { agent: roles() });
    await b.run();
    const key = Object.keys(b.trace.prompts).find(k => k.startsWith('contract_finish:'));
    const p = unq(key ? b.trace.prompts[key] : '');
    ok(/\{ python3 [^\n]*contract_stage\.py finish[^\n]*\| python3 -c [\s\S]*?; \}/.test(p),
      'the finish | cu_plan merge pipeline is brace-grouped so the runner captures finish\'s stderr');
  }
  {
    // TP=1: every card is its own group; the Optimize lane keeps the leaders as a pool (no fixed group pin)
    const tp1 = roles({ task_info: { ok: true, problems: [], task_dir: TASK, eval_dir: '/eval', layer_kind: 'moe_swa',
      framework: 'vllm', tp: 1, required_gpu_count: 1, level: 'L4', return_status: 'frozen', ut_mode: 'lite',
      model_path: '/models/m', widths: [1] } });
    const b = build({ ...BASE, gpu_ids: '2,3,4,5' }, { agent: tp1 });
    try { await b.run(); } catch (e) { /* the TP=4 stage fixtures may not fit; only the lane args matter here */ }
    const ol = optLanes(b.trace);
    ok(ol.length === 1 && ol[0].args.gpu_ids === '2,3,4,5' && ol[0].args.job_gpu_ids === undefined,
      'TP=1: the Optimize lane gets the leaders as a pool, no job_gpu_ids', ol.map(l => [l.args.gpu_ids, l.args.job_gpu_ids]));
  }
  // after Load: the task's TP decides the groups
  ok((await throws({ ...BASE, gpu_ids: '0+1,2+3' })).includes('has 2 GPUs but the task\'s TP is 4'), 'TP group size vs the task\'s TP');
  ok((await throws({ ...BASE, gpu_ids: '0,1,2,3,4,5' })).includes('do not split into TP groups of 4'), 'plain ids must split into TP groups');
  ok((await throws({ ...BASE, expected_gfx: 'gfx950' })).includes('GPU architecture mismatch'), 'expected_gfx vs the frozen identity');
  {
    const sgl = () => roles({ task_info: { ...roles()('task_info'), framework: 'sglang' } });
    const b = build(DEFAULT, { agent: sgl() });
    const r = await b.run();
    ok(r.status === 'delivered' && r.route === 'direct' && authorLanes(b.trace).length === 0,
      'no args.route: an SGLang task takes route=direct (the default)', [r.status, r.route]);
    const dp = b.trace.prompts['fusion_engineer:direct:moe_swa'] || '';
    ok(dp.includes('PHASE=direct') && /BACKEND_TABLES: \S*knowledge\/backends\/sglang/.test(dp),
      'an SGLang task: the direct author gets BACKEND_TABLES (knowledge/backends/sglang)');
    const e = build({ ...BASE, route: 'direct' }, { agent: sgl() });
    const re = await e.run();
    ok(re.status === 'delivered' && re.route === 'direct', 'route=direct runs on an SGLang task', [re.status, re.route]);
    const s = build({ ...DEFAULT, stop_after: 'contract' }, { agent: sgl() });
    const rs = await s.run();
    ok(rs.status === 'stopped_after_contract' && !s.trace.logs.some(l => l.includes('route: stages (no args.route')),
      'no args.route + stop_after=contract on SGLang: no fallback to stages', rs.status);
  }

  console.log('B) Load: the frozen task is read by an agent-run command, then freeze_layer collect');
  {
    const { run, trace } = build(BASE, { agent: roles({ task_info: { ok: false, problems: ['run/RETURN.json status is failed, not frozen'] } }) });
    const r = await run();
    ok(r.status === 'load_failed' && /not frozen/.test(r.reason), 'a task that is not frozen: load_failed', r);
    ok(trace.lanes.length === 0 && trace.labels.join() === 'task_info', 'nothing after the task read runs', trace.labels);
    const p = unq(trace.prompts.task_info);
    ok(/python3 -c /.test(p) && p.includes(`'${TASK}'`) && p.includes('run/requested_kernel.json') && p.includes('required_gpu_count')
      && p.includes('run/RETURN.json') && p.includes('/eval/layer_author/task_info.json'), 'task_info reads meta / requested_kernel / RETURN', p.slice(0, 400));
  }
  {
    const { run, trace } = build(BASE, { agent: roles({ 'freeze_loader:collect': { eval_dir: '/eval', layers: [], smoke: 'fail', notes: '/eval/plan_draft.json has no device identity' } }) });
    const r = await run();
    ok(r.status === 'load_failed' && /plan_draft/.test(r.reason) && trace.lanes.length === 0, 'collect failure: load_failed', r);
  }
  {
    const { run, trace } = build({ ...BASE, stop_after: 'contract' }, { agent: roles() });
    await run();
    const c = unq(trace.prompts['freeze_loader:collect']);
    ok(/freeze_layer\.py collect --eval-dir '\/eval' --kinds 'moe_swa' --verify-static --fresh-contract --framework vllm/.test(c),
      'collect: the task\'s eval dir and kind, --fresh-contract by default', c.slice(c.indexOf('python3'), c.indexOf('python3') + 200));
    const b = build({ ...BASE, stop_after: 'contract', reuse_refs: 'true' }, { agent: roles() });
    await b.run();
    ok(/--fresh-contract --reuse-refs/.test(unq(b.trace.prompts['freeze_loader:collect'])), 'reuse_refs: --reuse-refs');
    const c2 = build({ ...BASE, stop_after: 'contract', fresh_contract: 'false' }, { agent: roles() });
    await c2.run();
    ok(!/--fresh-contract/.test(unq(c2.trace.prompts['freeze_loader:collect'])), 'fresh_contract=false: no --fresh-contract');
  }
  {
    // plain ids are cut into TP groups in order; the TP comes from required_gpu_count
    const { run, trace } = build({ ...BASE, gpu_ids: '6,7,0,1', stop_after: 'stageauthor' }, { agent: roles() });
    const r = await run();
    ok(r.tp === 4 && r.tp_groups === '6+7+0+1', 'gpu_ids 6,7,0,1 with TP 4: one group', [r.tp, r.tp_groups]);
    const g = unq(trace.prompts['stage_gate:moe_swa:attn_in'] || '');
    ok(/GPU_POOL=6 MK_TP_GROUPS=6\+7\+0\+1 python3 .*stage_gate\.py check/.test(g), 'gates queue on the run\'s TP groups', g.slice(0, 300));
  }

  console.log('C) route=stages: Contract -> StageAuthor -> Fuse -> Optimize (D6) -> walkback -> handback');
  {
    const { run, trace } = build({ ...BASE, budget: 5, stage_budget: 1 }, { agent: roles() });
    const r = await run();
    ok(r.status === 'delivered' && r.validation_status === 'delivered', 'delivered', r.status);
    ok(JSON.stringify(uniq(trace.phases)) === JSON.stringify(['Load', 'Contract', 'StageAuthor', 'Fuse', 'Optimize', 'Handback', 'Report']),
      'phases in order', trace.phases);
    ok(trace.lanes.every(l => l.scriptPath === path.join(KWF, 'kernel_lane.js')), 'every nested workflow is the unchanged kernel_lane.js');
    ok(trace.lanes.every(l => l.args.workflow_dir === KWF), 'lane workflow_dir is kernel_workflow');
    const al = authorLanes(trace);
    ok(al.length === 2, 'one author lane per stage', al.length);
    ok(al.every(l => l.args.target_language === 'flydsl' && l.args.budget === 1 && l.args.apply_to_original === 'false'),
      'author lanes: flydsl, stage_budget, apply_to_original false');
    ok(al.every(l => !('target_speedup' in l.args) && !('seed_speedup' in l.args) && !('max_no_improve' in l.args)),
      'author lanes: no target_speedup / seed_speedup (stage perf pass removed)', al.map(l => Object.keys(l.args)));
    const byPath = Object.fromEntries(al.map(l => [l.args.kernel_path, l.args]));
    ok(byPath['/gen/attn_in'] && byPath['/gen/attn_in'].op_spec.op_kind === 'mk_stage'
      && byPath['/gen/attn_in'].op_spec.device_function === 'kernel_src/stage_attn_in.py:stage_attn_in',
    'op_spec = the stage dir\'s op_spec.json as finish returned it', byPath['/gen/attn_in'] && byPath['/gen/attn_in'].op_spec);
    ok(byPath['/gen/attn_in'].gpu_ids === '2,6' && !('job_gpu_ids' in byPath['/gen/attn_in']) && !('gpus_per_job' in byPath['/gen/attn_in']),
      'a stage without all-reduce: one card of a group (the leaders), no group lease', byPath['/gen/attn_in']);
    ok(byPath['/gen/o_proj_ar'].gpu_ids === '2,3,4,5' && byPath['/gen/o_proj_ar'].job_gpu_ids === '2,3,4,5',
      'an all-reduce stage (tp 4): the whole group, pinned with job_gpu_ids (kernel_lane leases group:2,3,4,5)',
      [byPath['/gen/o_proj_ar'].gpu_ids, byPath['/gen/o_proj_ar'].job_gpu_ids]);
    ok(al.every(l => l.args.expected_gfx === 'gfx942' && l.args.expected_physical_cu_count === 304 && l.args.frozen_oracle === 'true'),
      'device identity comes from collect');
    ok(al.every(l => l.args.exp_root.startsWith('/eval/stages/moe_swa/')), 'stage lanes under <eval>/stages/<kind>/', al.map(l => l.args.exp_root));

    // Fuse
    const prep = unq(trace.prompts['fuse_prepare:fuse:moe_swa']);
    ok(/fuse_gate\.py prepare --task '\/eval\/layers\/moe_swa_task' --out '\/eval\/fuse\/moe_swa' --force --stages /.test(prep)
      && prep.includes('"workspace":"/e/author/workspace"'), 'fuse_gate prepare with the authored stages', prep.slice(prep.indexOf('python3'), prep.indexOf('python3') + 300));
    const fg = unq(trace.prompts['fuse_gate:fuse:moe_swa']);
    ok(/fuse_gate\.py check --task '\/eval\/layers\/moe_swa_task' --workspace '\/eval\/fuse\/moe_swa\/workspace' --stages .* --phase fuse --out '\/eval\/fuse\/moe_swa\/gate\.json'/.test(fg)
      && !SKEL_FLAG.test(fg), 'fuse_gate check --phase fuse, no skeleton flag', fg.slice(fg.indexOf('python3'), fg.indexOf('python3') + 500));
    ok(/fuse_gate\.py install --task '\/eval\/layers\/moe_swa_task' --workspace '\/eval\/fuse\/moe_swa\/workspace' --gate '\/eval\/fuse\/moe_swa\/gate\.json'/.test(unq(trace.prompts['fuse_install:fuse:moe_swa'])),
      'install after the gate');
    ok(r.fuse.seed_speedup === 0.37 && r.fuse.agent_speedup === 0.9, 'seed speedup is the gate\'s, not the agent\'s', r.fuse);

    // Optimize (D6)
    const ot = unq(trace.prompts['optimize_task:moe_swa']);
    ok(/fuse_gate\.py optimize-task --task '\/eval\/layers\/moe_swa_task' --out '\/eval\/optimize\/moe_swa\/task'/.test(ot),
      'optimize-task builds <eval>/optimize/<kind>/task from the frozen task', ot.slice(ot.indexOf('python3'), ot.indexOf('python3') + 200));
    const ol = optLanes(trace);
    ok(ol.length === 1, 'one optimize lane', ol.length);
    const o = ol[0].args;
    ok(o.kernel_path === '/eval/optimize/moe_swa/task', 'the lane optimizes the optimize-task dir, not the frozen task', o.kernel_path);
    ok(o.budget === 5 && o.apply_to_original === 'false' && Number(o.candidate_floor) === 0.5
      && Number(o.progress_delta) === -0.02 && Number(o.deep_cost) === 2, 'budget, apply_to_original false, floor 0.5 (vs seed), progress_delta, deep_cost', o);
    ok(!('seed_speedup' in o) && !('target_speedup' in o), 'no seed_speedup / target_speedup on the optimize lane', Object.keys(o));
    ok(o.op_spec.op_kind === 'mk_layer' && o.op_spec.cuda_graph_safe === true, 'op_spec mk_layer, cuda_graph_safe', o.op_spec);
    ok(o.harness_addendum === path.join(LAYER_DIR, 'knowledge', 'monokernel_optimize_addendum.md'), 'the monokernel addendum', o.harness_addendum);
    ok(o.gpu_ids === '2,3,4,5' && o.job_gpu_ids === '2,3,4,5' && !('gpus_per_job' in o)
      && o.exp_root === '/eval/optimize/moe_swa' && 'workload_spec_path' in o,
      'gpu_ids = job_gpu_ids = ONE TP group (lease group:2,3,4,5), exp_root, workload_spec_path', [o.gpu_ids, o.job_gpu_ids, o.exp_root]);
    {
      // kernel_lane's own resolveGpuRequest turns these args into the per-command lease spec.
      const LANE = fs.readFileSync(path.join(KWF, 'kernel_lane.js'), 'utf8');
      const m = LANE.match(/function resolveGpuRequest\(A, gpuList, detected\) \{[\s\S]*?\n\}\n/);
      const resolve = m ? new Function(`${m[0]}; return resolveGpuRequest;`)() : null;
      const spec = (a) => (resolve ? resolve(a, String(a.gpu_ids).split(','), null).jobSpec : 'n/a');
      ok(spec(o) === 'group:2,3,4,5', 'kernel_lane leases group:2,3,4,5 for the Optimize lane', spec(o));
      ok(spec(byPath['/gen/o_proj_ar']) === 'group:2,3,4,5' && spec(byPath['/gen/attn_in']) === '',
        'kernel_lane: the all-reduce stage leases its group, a tp-1 stage one leader', [spec(byPath['/gen/o_proj_ar']), spec(byPath['/gen/attn_in'])]);
    }

    // walkback on the ORIGINAL task
    const wb = unq(trace.prompts['optimize_accept:moe_swa']);
    ok(/fuse_gate\.py walkback --task '\/eval\/layers\/moe_swa_task' --lane-workspace '\/e\/optimize\/workspace' --stages .* --max 4 --out '\/eval\/optimize\/moe_swa\/accept' --install/.test(wb),
      'walkback --install against the original frozen task', wb.slice(wb.indexOf('python3'), wb.indexOf('python3') + 600));
    ok(r.optimize.status === 'accepted' && r.optimize.final_speedup === 0.95 && r.optimize.lane_speedup === 2.5
      && r.optimize.seed_speedup === 0.37 && r.optimize.perf_baseline.dir === 'seed_src' && r.optimize.task === '/eval/optimize/moe_swa/task',
    'optimize: final_speedup (walkback, vs native), lane_speedup (vs seed), seed_speedup (fuse gate)', r.optimize);

    // handback
    const hp = unq(trace.prompts['handback_pack:moe_swa']);
    ok(/handback\.py pack --task '\/eval\/layers\/moe_swa_task' --eval-dir '\/eval' --accept '\/eval\/optimize\/moe_swa\/accept' --out '\/eval\/deliverables\/moe_swa\/handback'/.test(hp),
      'handback pack: task, eval dir, the accept report, deliverables/<kind>/handback', hp.slice(hp.indexOf('python3'), hp.indexOf('python3') + 300));
    const hc = unq(trace.prompts['handback_check:moe_swa']);
    ok(/GPU_POOL=2,6 MK_TP_GROUPS=2\+3\+4\+5,6\+7\+0\+1 python3 .*handback\.py check --handback '\/eval\/deliverables\/moe_swa\/handback' --task '\/eval\/layers\/moe_swa_task' --gpu/.test(hc),
      'handback check --gpu on the TP groups', hc.slice(0, 400));
    ok(r.handback.status === 'ok' && r.handback.dir === '/eval/deliverables/moe_swa/handback' && r.handback.check.ok === true,
      'handback {status, dir, check}', r.handback);
    ok(r.handback.required_gpu_count === 4, 'handback.required_gpu_count = the task TP (support.json required_gpu_count)',
      r.handback);
    ok(trace.labels.indexOf('optimize_accept:moe_swa') < trace.labels.indexOf('handback_pack:moe_swa')
      && trace.labels.indexOf('handback_pack:moe_swa') < trace.labels.indexOf('handback_check:moe_swa')
      && trace.labels.indexOf('handback_check:moe_swa') < trace.labels.indexOf('reporter:report'), 'walkback -> pack -> check -> report', trace.labels);
    ok(r.contract.refusals.length === 1 && r.contract.refusals[0].what === 'ep' && r.contract.refusals_json === '/eval/contracts/moe_swa/refusals.json',
      'refusals come from finish (contract/refusals.json)', r.contract);
    ok(r.report_path === '/eval/final_report.md' && r.identity.gfx === 'gfx942', 'report path and identity in the return');
    const lp = trace.prompts['layer_architect:contract:moe_swa'];
    ok(lp.includes('PHASE=contract') && lp.includes(`${LAYER_DIR}/roles/layer_architect.md`) && lp.includes('REFUSALS: /eval/contracts/moe_swa/refusals.json')
      && lp.includes('LAYER_TASK_DIR: /eval/layers/moe_swa_task') && lp.includes('CONTRACT_DIR: /eval/contracts/moe_swa'),
    'the Contract agent: K/layer role file, task, contract dir, refusals path');
    const draft = unq(trace.prompts['contract_draft:moe_swa']);
    ok(/contract_stage\.py draft --task '\/eval\/layers\/moe_swa_task' --out '\/eval\/contracts\/moe_swa' --check-refs --json-only/.test(draft), 'contract draft first');
    ok(/contract_stage\.py finish --task '\/eval\/layers\/moe_swa_task' --contract '\/eval\/contracts\/moe_swa' --stage-root '\/eval\/stage_tasks\/moe_swa' --brief/.test(unq(trace.prompts['contract_finish:moe_swa'])),
      'contract finish decides');
  }
  {
    const { run, trace } = build({ ...BASE, contract_draft: 'false', stop_after: 'contract' }, { agent: roles() });
    await run();
    ok(!trace.labels.some(l => l.startsWith('contract_draft:')), 'contract_draft=false: no draft');
  }
  {
    // refusals (design §7.3 #1): the agent's returned `what`s must equal those of contract/refusals.json (finish)
    const arch = roles()('layer_architect:contract:moe_swa');
    const withRefusals = (rs) => roles({ 'layer_architect:contract': Object.assign({}, arch, { refusals: rs }) });
    const same = build({ ...BASE, stop_after: 'contract' }, { agent: withRefusals([
      { what: 'ep', reason: 'a different reason', fallback: 'native' }, 'ep'] ) });
    const r1 = await same.run();
    ok(r1.status === 'stopped_after_contract' && r1.contract.refusals.length === 1
      && r1.contract.refusals[0].reason === 'expert parallel not built',
    'refusals: same what set (reason may differ) -> the Contract passes with the file\'s list', r1);
    const none = build({ ...BASE, stop_after: 'contract' }, { agent: roles({ 'layer_architect:contract':
      Object.fromEntries(Object.entries(arch).filter(([k]) => k !== 'refusals')) }) });
    const r0 = await none.run();
    ok(r0.status === 'stopped_after_contract' && r0.contract.refusals[0].what === 'ep',
      'refusals: the agent returned none -> the file\'s list, no comparison', r0.status);
    for (const [rs, claimed] of [[[], ''], [[{ what: 'ep' }, { what: 'tp8' }], 'ep, tp8'], [[{ what: 'sp' }], 'sp']]) {
      const b = build({ ...BASE }, { agent: withRefusals(rs) });
      const r = await b.run();
      ok(r.status === 'contract_failed' && r.reason.includes(`returned [${claimed}]`)
        && r.reason.includes('/eval/contracts/moe_swa/refusals.json (finish) lists [ep]')
        && authorLanes(b.trace).length === 0 && !b.trace.labels.some(l => l.startsWith('fuse')),
      `refusals: the agent returned [${claimed}], the file lists [ep] -> contract_failed naming both`, r);
    }
  }
  {
    // exp_root moves the lane run dirs only
    const b = build({ ...BASE, exp_root: '/x' }, { agent: roles() });
    await b.run();
    ok(b.trace.lanes.every(l => l.args.exp_root.startsWith('/x/')), 'exp_root: lane run dirs', b.trace.lanes.map(l => l.args.exp_root));
    ok(/--out '\/eval\/optimize\/moe_swa\/task'/.test(unq(b.trace.prompts['optimize_task:moe_swa'])), 'the optimize task stays in the eval dir');
  }

  console.log('D) stage refine + split; a stage that still fails is reported, the others stay authored');
  {
    let n = 0;
    const gate = (label) => (label.startsWith('stage_gate:moe_swa:o_proj_ar')
      ? { ok: false, problems: [`run: CORRECTNESS FAIL ${++n}`] } : { ok: true, speedup: 0.5 });
    const prompts = [];
    const { run, trace } = build({ ...BASE, stage_refines: 1 }, { agent: (label, p) => { prompts.push([label, p]); return roles({ 'stage_gate:': gate })(label); } });
    const r = await run();
    const ops = authorLanes(trace).filter(l => l.args.kernel_path === '/gen/o_proj_ar');
    ok(ops.length === 2 && /REFINE 1\/1/.test(ops[1].args.task) && ops[1].args.task.includes('/e/author/workspace/kernel_src/'),
      'one refine from the failed code', ops.map(l => l.args.task.slice(0, 120)));
    ok(trace.labels.includes('layer_architect:split:moe_swa:o_proj_ar'), 'then a split');
    ok(authorLanes(trace).some(l => l.args.kernel_path === '/st/o_proj') && authorLanes(trace).some(l => l.args.kernel_path === '/st/ar'),
      'the split parts are authored');
    ok(r.status === 'delivered' && r.stages.map(s => s.id).join() === 'attn_in,o_proj,ar', 'split parts take the stage\'s place', r.stages && r.stages.map(s => s.id));
    const ar = authorLanes(trace).find(l => l.args.kernel_path === '/st/ar');
    ok(ar && ar.args.gpu_ids.split(',').length === 4 && ar.args.job_gpu_ids === ar.args.gpu_ids,
      'a split part with tp 4 gets a whole group, pinned', ar && [ar.args.gpu_ids, ar.args.job_gpu_ids]);
  }
  {
    const gate = (label) => (/o_proj_ar|:ar/.test(label) ? { ok: false, problems: ['run: wrong'] } : { ok: true, speedup: 0.5 });
    const { run, trace } = build({ ...BASE, stage_refines: 0 }, { agent: roles({ 'stage_gate:': gate }) });
    const r = await run();
    ok(r.status === 'stage_author_partial' && r.failed_stages.length === 1 && r.failed_stages[0].id === 'o_proj_ar'
      && /still failing after one split/.test(r.failed_stages[0].reason), 'a split that still fails: stage_author_partial', r.failed_stages);
    ok(optLanes(trace).length === 0 && !trace.labels.some(l => l.startsWith('fuse_prepare')), 'nothing after StageAuthor runs');
  }
  {
    const nv = { ok: false, no_verdict: true, problems: ['no_verdict: GPU lock not acquired'] };
    const gate = (label) => (label.startsWith('stage_gate:moe_swa:o_proj_ar') ? nv : { ok: true, speedup: 0.5 });
    const { run, trace } = build({ ...BASE, gate_lock_retries: 1 }, { agent: roles({ 'stage_gate:': gate }) });
    const r = await run();
    ok(trace.labels.includes('stage_gate:moe_swa:o_proj_ar:lock1') && !trace.labels.some(l => l.startsWith('layer_architect:split'))
      && r.status === 'stage_author_partial' && r.failed_stages[0].no_verdict === true, 'no verdict: rerun on the lock, not refined or split', trace.labels);
  }
  {
    const { run, trace } = build({ ...BASE, stage_ids: 'attn_in', stop_after: 'stageauthor' }, { agent: roles() });
    const r = await run();
    ok(r.status === 'stopped_after_stageauthor' && authorLanes(trace).map(l => l.args.kernel_path).join() === '/gen/attn_in', 'stage_ids pilot', r.status);
    const b = build({ ...BASE, stage_ids: 'nope', stop_after: 'stageauthor' }, { agent: roles() });
    const r2 = await b.run();
    ok(r2.status === 'stage_author_failed' && /not in the contract: nope/.test(r2.reason), 'unknown stage_ids', r2.reason);
  }
  {
    // an accepted lane whose stage_gate fails is not accepted
    const gate = (label) => (label === 'stage_gate:moe_swa:attn_in' ? { ok: false, problems: ['hollow: still passes'] } : { ok: true, speedup: 0.5 });
    const { run, trace } = build({ ...BASE, stage_refines: 1, stop_after: 'stageauthor' }, { agent: roles({ 'stage_gate:': gate }) });
    await run();
    ok(authorLanes(trace).filter(l => l.args.kernel_path === '/gen/attn_in').length === 2, 'stage_gate is the verdict: refined');
  }

  console.log('E) Fuse failure; fix round');
  {
    let n = 0;
    const fg = () => (n++ ? { ok: true, speedup: 0.4, launches_per_layer: 1 } : { ok: false, problems: ['L1: CORRECTNESS FAIL'] });
    const { run, trace } = build(BASE, { agent: roles({ 'fuse_gate:': fg }) });
    const r = await run();
    ok(trace.labels.includes('fusion_engineer:fuse:moe_swa:fix1') && /L1: CORRECTNESS FAIL/.test(trace.prompts['fusion_engineer:fuse:moe_swa:fix1'])
      && r.status === 'delivered' && r.fuse.gate === '/eval/fuse/moe_swa/gate_r1.json', 'a failing gate goes back once, with its feedback', trace.labels);
  }
  {
    const { run, trace } = build({ ...BASE, fuse_gate_fixes: 0 }, { agent: roles({ 'fuse_gate:': { ok: false, problems: ['census: 3 launches'] } }) });
    const r = await run();
    ok(r.status === 'fuse_failed' && /census/.test(r.reason) && optLanes(trace).length === 0
      && !trace.labels.some(l => l.startsWith('fuse_install') || l.startsWith('handback')), 'fuse_failed: no install, no Optimize, no handback', r);
    ok(trace.labels.includes('reporter:report'), 'a failed run still gets its report');
  }

  console.log('F) route=direct; direct_resume; hybrid fallback');
  const dRun = (extra, over) => build({ ...BASE, route: 'direct', ...extra }, { agent: roles(over) });
  {
    const { run, trace } = build(DEFAULT, { agent: roles() });
    const r = await run();
    ok(r.status === 'delivered' && r.route === 'direct' && authorLanes(trace).length === 0, 'no args.route: route=direct is the default', [r.status, r.route]);
    const s = build({ ...DEFAULT, stop_after: 'stageauthor' }, { agent: roles() });
    const rs = await s.run();
    ok(rs.status === 'stopped_after_stageauthor' && authorLanes(s.trace).length > 0, 'no args.route + stop_after=stageauthor: route=stages', rs.status);
  }
  {
    const { run, trace } = dRun({});
    const r = await run();
    ok(r.status === 'delivered' && r.route === 'direct' && authorLanes(trace).length === 0, 'route=direct: no stage lane', [r.status, r.route]);
    ok(JSON.stringify(uniq(trace.phases)) === JSON.stringify(['Load', 'Contract', 'Direct', 'Optimize', 'Handback', 'Report']), 'phases', trace.phases);
    const pp = unq(trace.prompts['fuse_prepare:direct:moe_swa']);
    ok(/prepare --task '\/eval\/layers\/moe_swa_task' --out '\/eval\/direct\/moe_swa' --force --direct --contract '\/eval\/contracts\/moe_swa' --stage-root '\/eval\/stage_tasks\/moe_swa'/.test(pp),
      'prepare --direct', pp.slice(pp.indexOf('python3'), pp.indexOf('python3') + 300));
    const g = unq(trace.prompts['fuse_gate:direct:moe_swa']);
    ok(/check --task '\/eval\/layers\/moe_swa_task' --workspace '\/eval\/direct\/moe_swa\/workspace' --phase direct --contract '\/eval\/contracts\/moe_swa' --probe-steps 4 --probe-repeats 3 --out/.test(g),
      'gate --phase direct with the probe settings', g.slice(g.indexOf('python3'), g.indexOf('python3') + 400));
    const dp = trace.prompts['fusion_engineer:direct:moe_swa'];
    ok(dp.includes('PHASE=direct') && dp.includes('DIRECT_MINUTES: 120') && dp.includes('MODEL_CONFIG: /models/m/config.json'), 'the direct author inputs');
    ok(!dp.includes('BACKEND_TABLES'), 'a vLLM task: no BACKEND_TABLES for the direct author');
    const wb = unq(trace.prompts['optimize_accept:moe_swa']);
    ok(wb.includes(`--stages '{"stages":[]}'`), 'walkback: no stage rows for route=direct', wb.slice(wb.indexOf('walkback'), wb.indexOf('walkback') + 300));
    ok(r.fuse.route === 'direct' && r.fuse.seed_speedup === 0.37 && r.optimize.seed_speedup === 0.37, 'seed speedup from the direct gate', r.fuse);
    ok(/--accept '\/eval\/optimize\/moe_swa\/accept'/.test(unq(trace.prompts['handback_pack:moe_swa'])), 'route=direct with a walkback winner: --accept = the walkback dir');
  }
  {
    const rej = { ok: false, winner: null, walked_back: null, reached_seed: false,
      tried: [{ label: 'worktree', ok: false, problems: ['census: 2 launches'] }], problems: [] };
    for (const [extra, over, what] of [[{ budget: 0 }, {}, 'budget 0'], [{}, { 'optimize_accept:': rej }, 'a rejected walkback']]) {
      const { run, trace } = dRun(extra, over);
      const r = await run();
      const hp = unq(trace.prompts['handback_pack:moe_swa']);
      ok(r.status === 'delivered' && /--accept '\/eval\/direct\/moe_swa' --out/.test(hp),
        `route=direct, ${what}: --accept = the direct gate dir (its install.json)`, hp.slice(hp.indexOf('handback.py'), hp.indexOf('handback.py') + 300));
    }
  }
  {
    const { run, trace } = dRun({ direct_resume: 'true', stop_after: 'fuse' });
    const r = await run();
    ok(r.status === 'stopped_after_fuse' && r.direct.resumed === true
      && !trace.labels.some(l => l.startsWith('fuse_prepare:') || l.startsWith('fusion_engineer:'))
      && /--workspace '\/eval\/direct\/moe_swa\/workspace' --phase direct/.test(unq(trace.prompts['fuse_gate:direct:moe_swa'])),
    'direct_resume: no prepare, no author turn, the existing workspace is gated', trace.labels);
    let n = 0;
    const b = dRun({ direct_resume: 'true', direct_fixes: 1, stop_after: 'fuse' },
      { 'fuse_gate:': () => (n++ ? { ok: true, speedup: 0.5, launches_per_layer: 1 } : { ok: false, category: 'oracle', problems: ['L1 fail'] }) });
    const r2 = await b.run();
    ok(r2.status === 'stopped_after_fuse' && b.trace.labels.includes('fusion_engineer:direct:moe_swa:fix1'),
      'a resumed workspace that fails gets a normal fix round', b.trace.labels);
  }
  {
    const failing = { ok: false, category: 'stage', feedback: ['category: stage', 'first failing stage: attn_in'],
      first_failure: { stage: 'attn_in', check: 'local' }, problems: ['probe: attn_in local FAIL'],
      probe: { stages: { attn_in: { local: { ok: false } }, o_proj_ar: { local: { ok: true } } } } };
    const extracted = { ok: true, stages: [{ id: 'o_proj_ar', ok: true, workspace: '/eval/direct/moe_swa/extract/o_proj_ar/workspace' }] };
    const { run, trace } = dRun({ direct_fallback: 'stages', direct_fixes: 0, stop_after: 'fuse' },
      { 'fuse_gate:': (label) => (label.startsWith('fuse_gate:direct') ? failing : { ok: true, speedup: 0.4 }), 'fuse_extract:direct': extracted });
    const r = await run();
    ok(r.status === 'stopped_after_fuse' && r.route === 'hybrid' && r.direct.fallback.reused.join() === 'o_proj_ar'
      && authorLanes(trace).map(l => l.args.kernel_path).join() === '/gen/attn_in', 'hybrid: the failing stage is authored, the other reused', r.direct && r.direct.fallback);
    const fp = unq(trace.prompts['fuse_prepare:fuse:moe_swa']);
    ok(fp.indexOf('"id":"attn_in"') < fp.indexOf('"id":"o_proj_ar"') && fp.includes('/eval/direct/moe_swa/extract/o_proj_ar/workspace'),
      'Fuse imports both, in contract order');
    const b = dRun({ direct_fixes: 0 }, { 'fuse_gate:': failing });
    const r2 = await b.run();
    ok(r2.status === 'direct_failed' && b.trace.lanes.length === 0, 'direct_fallback=none: direct_failed', r2.status);
  }

  console.log('F1) route=direct: category contract and a fix turn that left kernel_src unchanged is not gated again');
  {
    const CON = { ok: false, category: 'contract', kernel_src_sha: 'k1',
      feedback: ['category: contract', 'stage indexer: the reference raised RuntimeError on probed data'],
      first_failure: { stage: 'indexer', check: 'contract' }, problems: ['probe: indexer reference raised'] };
    const PASS = { ok: true, problems: [], warnings: [], speedup: 1.2, launches_per_layer: 1, native_launches_per_layer: 18,
      kernel_src_sha: 'k2' };
    const NOTE = 'the kernel is not changed: ref_stages.indexer raises at positions 0..2 (no complete block); fix the Contract';
    const turn = (label) => (label.includes(':fix')
      ? { fused: true, milestone: 'D3', correctness: 'pass', notes: NOTE }
      : { fused: true, milestone: 'D3', correctness: 'pass', speedup: 0.3 });
    const gates = (t) => t.labels.filter(l => l.startsWith('fuse_gate:'));
    const turns = (t) => t.labels.filter(l => l.startsWith('fusion_engineer:'));
    const trees = (t) => t.labels.filter(l => l.startsWith('fuse_tree:'));
    const sha = (v) => ({ ok: true, kernel_src_sha: v, problems: [] });
    // resumed workspace (the Qwen3.8 QSA runs): first gate contract, the turn changes nothing -> one gate only
    {
      const { run, trace } = dRun({ direct_resume: 'true', direct_fixes: 2, stop_after: 'fuse' },
        { 'fuse_gate:': CON, 'fusion_engineer:direct': turn, 'fuse_tree:': sha('k1') });
      const r = await run();
      ok(r.status === 'direct_failed' && r.contract_problem === true, 'contract + unchanged kernel_src: direct_failed with contract_problem', [r.status, r.contract_problem]);
      ok(turns(trace).join() === 'fusion_engineer:direct:moe_swa:fix1', 'the fix turn after the contract gate still runs, once', turns(trace));
      ok(gates(trace).join() === 'fuse_gate:direct:moe_swa', 'the unchanged kernel is not gated a second time', gates(trace));
      ok(trees(trace).join() === 'fuse_tree:direct:moe_swa:fix1', 'kernel_src is hashed once, after the fix turn', trees(trace));
      const tp = unq(trace.prompts['fuse_tree:direct:moe_swa:fix1']);
      ok(tp.includes('fuse_gate.tree_sha(') && tp.includes("'/eval/direct/moe_swa/workspace'") && tp.includes(`'${KWF}/layer/scripts'`)
        && !/fuse_gate\.py (check|keep|install)/.test(tp) && !tp.includes('GPU_LOCK='),
      'the hash is fuse_gate.tree_sha of the workspace (no gate, no keep, no GPU lock)', tp.slice(tp.indexOf('python3'), tp.indexOf('python3') + 400));
      ok(r.contract_notes === NOTE && r.direct.agent.notes === NOTE, 'the fix turn\'s notes are returned', [r.contract_notes, r.direct.agent]);
      ok(r.reason === 'fuse_gate --phase direct: ' + CON.feedback.concat(CON.problems).join('; '), 'reason: the gate feedback, format unchanged', r.reason);
      ok(r.direct.fix_rounds === 1 && r.direct.gates.length === 1 && r.direct.gates[0].category === 'contract'
        && r.direct.contract_problem === true && r.direct.categories.join() === 'contract', 'summary: one gate, one fix round', r.direct);
      ok(!trace.labels.some(l => l.startsWith('fuse_install:') || l.startsWith('fuse_keep:')), 'nothing installed', trace.labels);
    }
    // a from-scratch run: the same after the author's own first gate
    {
      const { run, trace } = dRun({ direct_fixes: 2 }, { 'fuse_gate:': CON, 'fusion_engineer:direct': turn, 'fuse_tree:': sha('k1') });
      const r = await run();
      ok(r.status === 'direct_failed' && r.contract_problem === true && gates(trace).length === 1
        && turns(trace).join() === 'fusion_engineer:direct:moe_swa,fusion_engineer:direct:moe_swa:fix1',
      'from scratch: author, gate (contract), one fix turn, no second gate', [r.status, trace.labels]);
    }
    // the turn changed kernel_src (a kernel-side cause, e.g. a port shape): gated again as before
    {
      const { run, trace } = dRun({ direct_resume: 'true', direct_fixes: 2, stop_after: 'fuse' },
        { 'fuse_gate:': (l) => (l.includes(':fix1') ? PASS : CON), 'fusion_engineer:direct': turn, 'fuse_tree:': sha('k2') });
      const r = await run();
      ok(r.status === 'stopped_after_fuse' && r.contract_problem === undefined && r.direct.contract_problem === undefined
        && gates(trace).join() === 'fuse_gate:direct:moe_swa,fuse_gate:direct:moe_swa:fix1',
      'contract + a changed kernel_src: the second gate runs (and passes here)', [r.status, gates(trace)]);
    }
    // changed every time, contract every time: all fix rounds as before, a hash per fix turn
    {
      let n = 0;
      const { run, trace } = dRun({ direct_resume: 'true', direct_fixes: 2 },
        { 'fuse_gate:': (l) => ({ ...CON, kernel_src_sha: `g${(l.match(/:fix(\d)/) || [])[1] || 0}` }),
          'fusion_engineer:direct': turn, 'fuse_tree:': () => sha(`t${n++}`) });
      const r = await run();
      ok(r.status === 'direct_failed' && r.contract_problem === undefined && gates(trace).length === 3 && trees(trace).length === 2
        && turns(trace).length === 2, 'a kernel that changes each turn keeps its fix rounds and gates', [r.status, trace.labels]);
    }
    // the hash cannot be read (nothing / ok false / no hash in the gate): not "unchanged", the gate runs
    for (const [what, over] of [['the hash reader returned nothing', { 'fuse_tree:': null }],
      ['the hash reader failed', { 'fuse_tree:': { ok: false, problems: [], notes: 'Traceback' } }],
      ['the gate recorded no kernel_src_sha', { 'fuse_gate:': { ...CON, kernel_src_sha: undefined }, 'fuse_tree:': sha('k1') }]]) {
      const { run, trace } = dRun({ direct_resume: 'true', direct_fixes: 1 },
        { 'fuse_gate:': CON, 'fusion_engineer:direct': turn, ...over });
      const r = await run();
      ok(r.status === 'direct_failed' && r.contract_problem === undefined && gates(trace).length === 2,
        `${what}: gated again as before`, [r.status, trace.labels]);
    }
    // another category: no hash, the usual fix rounds
    {
      const { run, trace } = dRun({ direct_resume: 'true', direct_fixes: 1 },
        { 'fuse_gate:': { ...CON, category: 'probe_ports' }, 'fusion_engineer:direct': turn, 'fuse_tree:': sha('k1') });
      const r = await run();
      ok(r.status === 'direct_failed' && r.contract_problem === undefined && trees(trace).length === 0 && gates(trace).length === 2,
        'category probe_ports with an unchanged kernel: no hash, gated again', [r.status, trace.labels]);
    }
    // a turn that gives up (fused false) ends the run as before, with no hash
    {
      const { run, trace } = dRun({ direct_resume: 'true', direct_fixes: 2 },
        { 'fuse_gate:': CON, 'fusion_engineer:direct': { fused: false, correctness: 'fail', notes: 'gave up' }, 'fuse_tree:': sha('k1') });
      const r = await run();
      ok(r.status === 'direct_failed' && r.contract_problem === undefined && trees(trace).length === 0 && gates(trace).length === 1
        && r.reason === 'fusion_engineer PHASE=direct: gave up', 'contract + a turn that returns fused:false: unchanged behaviour', [r.status, r.reason]);
    }
    // direct_fallback=stages: a Contract problem is not handed to StageAuthor
    {
      const { run, trace } = dRun({ direct_resume: 'true', direct_fallback: 'stages', direct_fixes: 2, stop_after: 'fuse' },
        { 'fuse_gate:': CON, 'fusion_engineer:direct': turn, 'fuse_tree:': sha('k1') });
      const r = await run();
      ok(r.status === 'direct_failed' && r.contract_problem === true && r.route === 'direct' && trace.lanes.length === 0
        && !trace.labels.some(l => l.startsWith('fuse_extract:')) && r.direct.fallback === undefined,
      'direct_fallback=stages + contract_problem: no hybrid fallback', [r.status, r.route, trace.labels]);
      // ... while a contract gate with no fix round left (no unchanged-kernel finding) falls back as before
      const b = dRun({ direct_resume: 'true', direct_fallback: 'stages', direct_fixes: 0, stop_after: 'fuse' },
        { 'fuse_gate:': (l) => (l.startsWith('fuse_gate:direct') ? CON : { ok: true, speedup: 0.4 }), 'fuse_tree:': sha('k1') });
      const r2 = await b.run();
      ok(r2.contract_problem === undefined && r2.direct.fallback !== undefined && trees(b.trace).length === 0,
        'direct_fixes=0: no fix turn, no hash, the fallback decides as before', [r2.status, r2.direct.fallback]);
    }
  }

  console.log('F1b) direct_resume: uncommitted changes of the resumed workspace are named, never dropped');
  {
    const FAIL = { ok: false, category: 'compile', feedback: ['category: compile'], problems: ['kernel_src/mk_adapter.py: torch.save in the hot path'] };
    const PASS = { ok: true, problems: [], warnings: [], speedup: 1.2, launches_per_layer: 1, native_launches_per_layer: 18 };
    const DIRTY = { ok: true, dirty: ['M kernel_src/mk_adapter.py', '?? kernel_src/dbg.py'], problems: [] };
    const SAID = 'already had uncommitted changes (git status: M kernel_src/mk_adapter.py, ?? kernel_src/dbg.py)';
    const gateSeq = (l) => (l.includes(':fix') ? PASS : FAIL);
    const FIX = 'fusion_engineer:direct:moe_swa:fix1';
    // dirty + the first gate fails: the fix turn's feedback says so, the summary records the files
    {
      const { run, trace } = dRun({ direct_resume: 'true', direct_fixes: 1, stop_after: 'fuse' }, { 'fuse_gate:': gateSeq, 'resume_tree:': DIRTY });
      const r = await run();
      const at = (l) => trace.labels.indexOf(l);
      ok(r.status === 'stopped_after_fuse' && at('resume_tree:direct:moe_swa') >= 0
        && at('resume_tree:direct:moe_swa') < at('fuse_gate:direct:moe_swa')
        && trace.labels.filter(l => l.startsWith('resume_tree:')).length === 1,
      'direct_resume: git status of the workspace is read once, before the first gate', trace.labels);
      const sp = unq(trace.prompts['resume_tree:direct:moe_swa']);
      ok(sp.includes('"status","--porcelain"') && sp.includes('["git","--no-optional-locks","-C",ws]') && !sp.includes('["git","-C"')
        && sp.includes("'/eval/direct/moe_swa/workspace'") && sp.includes('/eval/direct/moe_swa/resume_tree_run')
        && !/git[", ]+(stash|checkout|reset|clean|add|commit)/.test(sp) && !sp.includes('GPU_LOCK=') && !/fuse_gate\.py/.test(sp),
      'the read is git status only (nothing reverted, stashed or committed; no gate, no GPU lock)', sp.slice(sp.indexOf('python3'), sp.indexOf('python3') + 300));
      const fp = trace.prompts[FIX] || '';
      ok(fp.includes(SAID) && fp.includes('interrupted') && fp.includes('git checkout -- <file>') && fp.includes('category: compile'),
        'dirty + a failing first gate: the first fix turn is told which files were uncommitted, after the gate feedback', fp.slice(fp.indexOf('GATE_FEEDBACK'), fp.indexOf('GATE_FEEDBACK') + 900));
      ok(JSON.stringify(r.direct.resume_dirty) === JSON.stringify(DIRTY.dirty), 'summary.resume_dirty lists them', r.direct.resume_dirty);
      ok(trace.logs.some(l => l.includes('direct_resume:') && l.includes('2 uncommitted change(s)') && l.includes('M kernel_src/mk_adapter.py')),
        'the log names the uncommitted files', trace.logs.filter(l => l.includes('direct_resume')));
    }
    // dirty, two failing gates: only the first fix turn carries the note (the second gate ran on that turn's work)
    {
      const { run, trace } = dRun({ direct_resume: 'true', direct_fixes: 2 }, { 'fuse_gate:': FAIL, 'resume_tree:': DIRTY });
      const r = await run();
      ok(r.status === 'direct_failed' && (trace.prompts[FIX] || '').includes(SAID)
        && !(trace.prompts['fusion_engineer:direct:moe_swa:fix2'] || '').includes('uncommitted')
        && r.reason === 'fuse_gate --phase direct: ' + FAIL.feedback.concat(FAIL.problems).join('; '),
      'the note is in the first fix turn only; the final reason is the last gate\'s', r.reason);
    }
    // dirty + the first gate passes: recorded, nothing else changes
    {
      const { run, trace } = dRun({ direct_resume: 'true', stop_after: 'fuse' }, { 'resume_tree:': DIRTY });
      const r = await run();
      ok(r.status === 'stopped_after_fuse' && r.direct.resume_dirty.length === 2 && !trace.labels.some(l => l.startsWith('fusion_engineer:')),
        'dirty + a passing first gate: recorded in the summary, no fix turn', [r.status, trace.labels]);
    }
    // clean, not a git repo, failed read, no answer: as before
    const base = dRun({ direct_resume: 'true', direct_fixes: 1, stop_after: 'fuse' }, { 'fuse_gate:': gateSeq });
    const rb = await base.run();
    for (const [what, st] of [['a clean workspace', { ok: true, dirty: [], problems: [] }],
      ['a workspace that is not a git repo', { ok: false, dirty: [], problems: ['not the top of a git repo: /w'] }],
      ['a failed read that still lists files', { ok: false, dirty: ['M kernel_src/x.py'], problems: [], notes: 'Traceback' }],
      ['no answer', null]]) {
      const { run, trace } = dRun({ direct_resume: 'true', direct_fixes: 1, stop_after: 'fuse' }, { 'fuse_gate:': gateSeq, 'resume_tree:': st });
      const r = await run();
      ok(r.status === rb.status && r.direct.resume_dirty === undefined && trace.prompts[FIX] === base.trace.prompts[FIX]
        && JSON.stringify(r.direct) === JSON.stringify(rb.direct) && !trace.logs.some(l => l.includes('uncommitted')),
      `${what}: same fix prompt and summary as with no status, no resume_dirty`, [r.status, r.direct]);
    }
    // not a resume: no status read at all
    {
      const { run, trace } = dRun({ direct_fixes: 1, stop_after: 'fuse' }, { 'fuse_gate:': gateSeq, 'resume_tree:': DIRTY });
      const r = await run();
      ok(r.status === 'stopped_after_fuse' && !trace.labels.some(l => l.startsWith('resume_tree:')) && r.direct.resume_dirty === undefined
        && !(trace.prompts[FIX] || '').includes('uncommitted'), 'no direct_resume: git status is not read, nothing is added', trace.labels);
    }
  }

  console.log('F1c) a direct author that never returns (hung-agent guard): the reason says what its workspace holds');
  {
    const AUTHOR = 'fusion_engineer:direct:moe_swa';
    const TREE = { ok: true, commits: 3, kernel_changed: true, head: 'abc1234', subject: 'D2 resources',
      dirty: ['M kernel_src/mk_adapter.py'], problems: [] };
    const hangOn = (label) => (l) => (l === label ? HANG() : { fused: true, milestone: 'D3', correctness: 'pass', speedup: 0.3 });
    const OLD = 'fusion_engineer PHASE=direct: returned nothing';
    // timed out, commits in the workspace
    {
      const { run, trace } = dRun({}, { 'fusion_engineer:direct': hangOn(AUTHOR), 'timeout_tree:': TREE });
      const r = await fastGuard(run);
      const at = (l) => trace.labels.indexOf(l);
      ok(r.status === 'direct_failed' && at('timeout_tree:direct:moe_swa') > at(AUTHOR)
        && trace.labels.filter(l => l.startsWith('timeout_tree:')).length === 1
        && !trace.labels.some(l => l.startsWith('fuse_gate:') || l.startsWith('fuse_install:')),
      'timed out: the workspace is read once after the author; no gate, no install (the author may still be editing it)', trace.labels);
      ok(r.reason.startsWith(OLD + ' (') && r.reason.includes('did not return within 240 min') && r.reason.includes('nothing it wrote was gated')
        && r.reason.includes('/eval/direct/moe_swa/workspace holds 3 commit(s) after prepare (last: abc1234 D2 resources) and 1 uncommitted change(s)')
        && r.reason.includes('direct_resume: true'), 'the reason names the timeout, the commits and direct_resume', r.reason);
      ok(JSON.stringify(r.direct.author_timeout) === JSON.stringify({ round: 0, minutes: 240, workspace: '/eval/direct/moe_swa/workspace',
        commits: 3, kernel_changed: true, head: 'abc1234', dirty: ['M kernel_src/mk_adapter.py'], resumable: true }),
      'summary.author_timeout records it', r.direct.author_timeout);
      ok(trace.logs.some(l => l.includes('timed out') && l.includes('3 commit(s)') && l.includes('direct_resume: true'))
        && trace.logs.some(l => l.includes('[hung-agent guard] ' + AUTHOR)), 'the log says so', trace.logs.slice(-3));
      const sp = unq(trace.prompts['timeout_tree:direct:moe_swa']);
      ok(sp.includes('"rev-list","--count","HEAD"') && sp.includes('["git","--no-optional-locks","-C",ws]') && !sp.includes('["git","-C"')
        && sp.includes("'/eval/direct/moe_swa/workspace'") && sp.includes('/eval/direct/moe_swa/timeout_tree_run')
        && !/"(stash|checkout|reset|clean|add|commit|archive|clone)"/.test(sp) && !sp.includes('GPU_LOCK=') && !/fuse_gate\.py/.test(sp),
      'the read is git rev-list / log / diff / status only (nothing changed; no gate, no GPU lock)', sp.slice(sp.indexOf('python3'), sp.indexOf('python3') + 300));
    }
    // timed out, nothing committed / kernel_src as prepared / unreadable: fails as before, the reason says which
    for (const [what, tree, says, resumable] of [
      ['no commit', { ok: true, commits: 0, kernel_changed: false, head: 'p0', subject: 'layer task', dirty: ['M kernel_src/mk_moe_swa.py'], problems: [] },
        'has no commit after prepare, only 1 uncommitted change(s): no committed kernel to gate', false],
      ['commits that leave kernel_src as prepared', { ok: true, commits: 2, kernel_changed: false, head: 'p2', subject: 'notes', dirty: [], problems: [] },
        'has no kernel_src change after prepare: no committed kernel to gate', false],
      ['a workspace that is not a git repo', { ok: false, problems: ['not the top of a git repo: /w'] }, 'could not be read', false],
      ['no answer of the reader', null, 'could not be read', false]]) {
      const { run, trace } = dRun({ direct_fallback: 'stages' }, { 'fusion_engineer:direct': hangOn(AUTHOR), 'timeout_tree:': tree });
      const r = await fastGuard(run);
      ok(r.status === 'direct_failed' && r.reason.startsWith(OLD + ' (') && r.reason.includes(says)
        && (says === 'could not be read') === r.reason.includes('direct_resume: true')
        && r.direct.author_timeout.resumable === resumable && !trace.labels.some(l => l.startsWith('fuse_gate:') || l.startsWith('fuse_extract:')),
      `timed out, ${what}: direct_failed, no gate, no fallback; the reason says so`, r.reason);
    }
    // a fix turn that times out: the earlier gate stays the last gate. The commits in the workspace may all be ones
    // that gate (or an earlier one) judged, so the reason goes by kernel_src's hash now against the gate's, and says
    // "nothing it wrote was gated" in no case
    {
      const GATED = 'aaaaaaaaaaaa1111';
      const FAILG = { ok: false, category: 'compile', feedback: ['category: compile'], problems: ['x'], kernel_src_sha: GATED };
      const SHA_LABEL = 'fuse_tree:direct:moe_swa:fix1:timeout';
      const WS = '/eval/direct/moe_swa/workspace';
      for (const [what, gateRes, shaRes, says, not, changed, shaRead] of [
        ['kernel_src changed after the last gate', FAILG, { ok: true, kernel_src_sha: 'bbbbbbbbbbbb2222', problems: [] },
          [`kernel_src in FUSE_WORKSPACE ${WS} is no longer the tree that gate judged (kernel_src_sha bbbbbbbbbbbb, gated aaaaaaaaaaaa; ` +
            'the workspace holds 3 commit(s) after prepare (last: abc1234 D2 resources) and 1 uncommitted change(s))', 'direct_resume: true'],
          ['gate the same kernel again', 'could not be read'], true, true],
        ['kernel_src as the last gate judged it', FAILG, { ok: true, kernel_src_sha: GATED, problems: [] },
          [`kernel_src in FUSE_WORKSPACE ${WS} is still the tree that gate judged (kernel_src_sha aaaaaaaaaaaa`,
            'none of which changes it', 'this turn left no kernel that has not been gated', 'a direct_resume run would gate the same kernel again'],
          ['direct_resume: true', 'could not be read'], false, true],
        ['a hash that cannot be read', FAILG, null,
          [`whether kernel_src in FUSE_WORKSPACE ${WS} changed after that gate could not be read`,
            'they may all be from turns whose kernel a gate already judged', 'if it did, a new run with direct_resume: true'],
          ['no longer the tree', 'still the tree'], null, true],
        ['a reader that fails', FAILG, { ok: false, problems: ['import failed'] },
          ['changed after that gate could not be read', 'if it did, a new run with direct_resume: true'], ['no longer the tree', 'still the tree'], null, true],
        ['a last gate without kernel_src_sha', { ...FAILG, kernel_src_sha: undefined }, { ok: true, kernel_src_sha: 'bbbbbbbbbbbb2222', problems: [] },
          ['changed after that gate could not be read', 'if it did, a new run with direct_resume: true'], ['no longer the tree', 'still the tree'], null, false]]) {
        const { run, trace } = dRun({ direct_fixes: 2 }, { 'fusion_engineer:direct': hangOn(AUTHOR + ':fix1'), 'fuse_gate:': gateRes,
          'timeout_tree:': TREE, 'fuse_tree:': shaRes });
        const r = await fastGuard(run);
        const t = r.direct.author_timeout || {};
        ok(r.status === 'direct_failed' && r.reason.startsWith(OLD + ' (') && r.reason.includes('did not return within 240 min (agent_timeout_ms) in fix turn 1')
          && r.reason.includes('the last gate (/eval/direct/moe_swa/gate.json, category compile) judged the kernel as it was before this turn and failed')
          && !r.reason.includes('nothing it wrote was gated')
          && says.every(x => r.reason.includes(x)) && !not.some(x => r.reason.includes(x)),
        `a fix turn that times out, ${what}: the reason says what the last gate judged and what is known since`, r.reason);
        ok(t.round === 1 && t.commits === 3 && t.last_gate === '/eval/direct/moe_swa/gate.json' && t.changed_since_gate === changed && t.resumable === changed,
          `a fix turn that times out, ${what}: author_timeout.changed_since_gate / resumable = ${changed}`, t);
        ok(trace.labels.includes('timeout_tree:direct:moe_swa:fix1') && trace.labels.includes(SHA_LABEL) === shaRead
          && trace.labels.filter(l => l.startsWith('fuse_gate:')).length === 1
          && unq(trace.prompts['timeout_tree:direct:moe_swa:fix1']).includes('/eval/direct/moe_swa/timeout_tree_r1_run')
          && (!shaRead || (unq(trace.prompts[SHA_LABEL]).includes('fuse_gate.tree_sha') && unq(trace.prompts[SHA_LABEL]).includes('/eval/direct/moe_swa/timeout_sha_r1_run')
            && !unq(trace.prompts[SHA_LABEL]).includes('GPU_LOCK=') && !/fuse_gate\.py/.test(unq(trace.prompts[SHA_LABEL])))),
        `a fix turn that times out, ${what}: no second gate; kernel_src's hash is read ${shaRead ? 'once (no gate, no GPU lock)' : 'not at all'}`, trace.labels);
      }
      // the workspace itself unreadable: the hash still decides
      const { run } = dRun({ direct_fixes: 2 }, { 'fusion_engineer:direct': hangOn(AUTHOR + ':fix1'), 'fuse_gate:': FAILG,
        'timeout_tree:': null, 'fuse_tree:': { ok: true, kernel_src_sha: 'bbbbbbbbbbbb2222', problems: [] } });
      const r = await fastGuard(run);
      ok(r.reason.includes('is no longer the tree that gate judged (kernel_src_sha bbbbbbbbbbbb, gated aaaaaaaaaaaa)') && !r.reason.includes('commit(s)')
        && r.direct.author_timeout.resumable === true && r.direct.author_timeout.commits === null,
      'a fix turn that times out, git unreadable: the hash decides, no commit count is given', r.reason);
    }
    // not a timeout: an author that returns nothing (API fault), fused:false, or a normal return -> exactly as before
    {
      const none = dRun({}, { 'fusion_engineer:direct': null, 'timeout_tree:': TREE });
      const rn = await fastGuard(none.run);
      ok(rn.status === 'direct_failed' && rn.reason === OLD && rn.direct.author_timeout === undefined
        && !none.trace.labels.some(l => l.startsWith('timeout_tree:')), 'null without a timeout: the old reason, nothing read', rn.reason);
      const ff = dRun({}, { 'fusion_engineer:direct': { fused: false, notes: 'D1 not reached' }, 'timeout_tree:': TREE });
      const rf = await fastGuard(ff.run);
      ok(rf.status === 'direct_failed' && rf.reason === 'fusion_engineer PHASE=direct: D1 not reached'
        && !ff.trace.labels.some(l => l.startsWith('timeout_tree:')), 'fused:false: the old reason, nothing read', rf.reason);
      const good = dRun({ stop_after: 'fuse' }, { 'timeout_tree:': TREE });
      const rg = await fastGuard(good.run);
      const plain = dRun({ stop_after: 'fuse' });
      const rp = await plain.run();
      ok(rg.status === 'stopped_after_fuse' && JSON.stringify(rg) === JSON.stringify(rp)
        && JSON.stringify(good.trace.labels) === JSON.stringify(plain.trace.labels), 'an author that returns: same run, same result', rg.status);
    }
  }

  console.log('F2) route=direct speed refines (below direct_speed_target: the author again, each round gated)');
  {
    // gate per label: the first direct gate, then speed rounds by their label suffix
    const gateBy = (m) => (label) => {
      const k = (label.match(/:speed(\d+)/) || [])[1] || '0';
      const v = m[k];
      return typeof v === 'function' ? v() : v;
    };
    const pass = (sp, sha) => ({ ok: true, problems: [], warnings: [], speedup: sp, launches_per_layer: 1,
      native_launches_per_layer: 18, kernel_src_sha: sha });
    const keepOk = (label) => ({ ok: true, commit: `c_${label.split(':').pop()}`, kernel_src_sha: 's', problems: [] });
    const speedLabels = (t) => t.labels.filter(l => /:speed\d/.test(l));
    const instGate = (t) => (unq(t.prompts['fuse_install:direct:moe_swa']).match(/--gate '([^']+)'/) || [])[1];

    // kept, failed (reverted), kept above target: the round-3 gate is installed
    const failing = { ok: false, category: 'handoff_race', problems: ['L1 FAIL'], feedback: ['category: handoff_race'] };
    const a = dRun({ stop_after: 'fuse' }, { 'fuse_gate:': gateBy({ 0: pass(0.5, 'sha0'), 1: pass(0.7, 'sha1'), 2: failing, 3: pass(1.2, 'sha3') }),
      'fuse_keep:': keepOk });
    const ra = await a.run();
    const sa = ra.direct && ra.direct.speed;
    ok(ra.status === 'stopped_after_fuse' && instGate(a.trace) === '/eval/direct/moe_swa/gate_speed3.json' && ra.fuse.seed_speedup === 1.2,
      'speed refines: the fastest passing round (3, 1.2x) is installed', [ra.status, instGate(a.trace), ra.fuse && ra.fuse.seed_speedup]);
    ok(sa && sa.start_speedup === 0.5 && sa.final_speedup === 1.2 && sa.kept_round === 3
      && sa.rounds.map(x => `${x.round}:${x.ok}:${x.kept}`).join() === '1:true:true,2:false:false,3:true:true',
      'speed refines: the per-round record', sa);
    ok(a.trace.labels.includes('fuse_keep:direct:moe_swa:keep0') && a.trace.labels.includes('fuse_keep:direct:moe_swa:restore2')
      && !a.trace.labels.includes('fuse_keep:direct:moe_swa:restore1') && !a.trace.labels.includes('fuse_keep:direct:moe_swa:restore3'),
      'speed refines: keep after the first gate and after a faster round, restore only after the failing round', a.trace.labels);
    const k0 = unq(a.trace.prompts['fuse_keep:direct:moe_swa:keep0']);
    const r2p = unq(a.trace.prompts['fuse_keep:direct:moe_swa:restore2']);
    ok(/keep --workspace '\/eval\/direct\/moe_swa\/workspace' --sha 'sha0'/.test(k0) && /--sha 'sha1' --restore 'c_keep1'/.test(r2p),
      'speed refines: keep checks the gate\'s kernel_src_sha; restore goes back to the best round\'s commit', [k0.slice(k0.indexOf('keep --'), k0.indexOf('keep --') + 120), r2p.slice(r2p.indexOf('keep --'), r2p.indexOf('keep --') + 160)]);
    const p1 = a.trace.prompts['fusion_engineer:direct:moe_swa:speed1'] || '';
    const p3 = a.trace.prompts['fusion_engineer:direct:moe_swa:speed3'] || '';
    ok(p1.includes('PHASE=direct') && p1.includes('Speed round') && p1.includes('SPEED_ROUND: 1/3') && p1.includes('SPEED_TARGET: 1')
      && p1.includes('BEST_SPEEDUP: 0.5000') && p1.includes('DIRECT_MINUTES: 60') && p1.includes('BEST_GATE: /eval/direct/moe_swa/gate.json')
      && !p1.includes('LAST_SPEED_ROUND'),
      'speed round 1: the author\'s inputs (60 minutes, the best gate)');
    ok(p3.includes('BEST_SPEEDUP: 0.7000') && p3.includes('BEST_GATE: /eval/direct/moe_swa/gate_speed1.json')
      && /LAST_SPEED_ROUND: round 2: gate FAILED \(handoff_race\).*reverted to the best kernel \(0\.7000x, commit c_keep1\)/.test(p3),
      'speed round 3: the previous round\'s failure and the revert in its inputs');
    ok(a.trace.lanes.length === 0, 'speed refines are not Optimize (no kernel_lane)', a.trace.lanes.length);

    // the target is reached in round 1: no further rounds
    const b = dRun({ stop_after: 'fuse' }, { 'fuse_gate:': gateBy({ 0: pass(0.8, 'sha0'), 1: pass(1.05, 'sha1') }), 'fuse_keep:': keepOk });
    await b.run();
    ok(speedLabels(b.trace).join() === 'fusion_engineer:direct:moe_swa:speed1,fuse_gate:direct:moe_swa:speed1'
      && instGate(b.trace) === '/eval/direct/moe_swa/gate_speed1.json',
      'speed refines stop once a round reaches the target', speedLabels(b.trace));

    // never faster: every round reverted, the first gate installed
    const c = dRun({ stop_after: 'fuse' }, { 'fuse_gate:': gateBy({ 0: pass(0.6, 'sha0'), 1: pass(0.55, 'x'), 2: pass(0.6, 'y'), 3: pass(0.4, 'z') }),
      'fuse_keep:': keepOk });
    const rc = await c.run();
    ok(instGate(c.trace) === '/eval/direct/moe_swa/gate.json' && rc.fuse.seed_speedup === 0.6 && rc.direct.speed.rounds.length === 3
      && ['restore1', 'restore2', 'restore3'].every(t => c.trace.labels.includes(`fuse_keep:direct:moe_swa:${t}`)),
      'no faster round: 3 rounds, each reverted, the first gate is installed', [instGate(c.trace), rc.direct.speed]);

    // an author turn that is not fused costs a round and is reverted without a gate
    const d = dRun({ stop_after: 'fuse', direct_speed_refines: 1 }, { 'fuse_gate:': gateBy({ 0: pass(0.6, 'sha0') }), 'fuse_keep:': keepOk,
      'fusion_engineer:direct': (label) => (label.endsWith(':speed1') ? { fused: false, correctness: 'fail: L1' }
        : { fused: true, milestone: 'D3', correctness: 'pass', speedup: 0.6 }) });
    const rd = await d.run();
    ok(rd.status === 'stopped_after_fuse' && !d.trace.labels.includes('fuse_gate:direct:moe_swa:speed1')
      && d.trace.labels.includes('fuse_keep:direct:moe_swa:restore1') && instGate(d.trace) === '/eval/direct/moe_swa/gate.json',
      'an unfused speed round: no gate, reverted, the first gate installed', d.trace.labels);

    // a failed restore after a failing round: direct_failed (the workspace is no gated tree)
    const e = dRun({ stop_after: 'fuse', direct_speed_refines: 1 }, { 'fuse_gate:': gateBy({ 0: pass(0.6, 'sha0'), 1: failing }),
      'fuse_keep:': (label) => (label.endsWith(':restore1') ? { ok: false, problems: ['not the gated tree'] } : keepOk(label)) });
    const re = await e.run();
    ok(re.status === 'direct_failed' && /speed refine: round 1: fuse_gate keep --restore/.test(re.reason) && !e.trace.labels.includes('fuse_install:direct:moe_swa'),
      'a failed restore after a failing round: direct_failed, no install', [re.status, re.reason]);

    // off, already fast, or keep impossible: no speed round
    for (const [extra, over, what] of [
      [{ direct_speed_refines: 0 }, { 'fuse_keep:': keepOk }, 'direct_speed_refines=0'],
      [{}, { 'fuse_gate:': pass(1.3, 'sha0'), 'fuse_keep:': keepOk }, 'a first gate at 1.3x'],
      [{ direct_speed_target: 1.5 }, { 'fuse_gate:': pass(1.6, 'sha0'), 'fuse_keep:': keepOk }, 'direct_speed_target=1.5 and 1.6x'],
      [{}, {}, 'keep returns nothing']]) {
      const t = dRun({ stop_after: 'fuse', ...extra }, over);
      const rt = await t.run();
      ok(rt.status === 'stopped_after_fuse' && speedLabels(t.trace).length === 0 && instGate(t.trace) === '/eval/direct/moe_swa/gate.json',
        `${what}: no speed round, the first gate installed`, speedLabels(t.trace));
    }
    const f = dRun({ stop_after: 'fuse', direct_speed_target: 2 }, { 'fuse_gate:': pass(1.6, 'sha0'), 'fuse_keep:': keepOk });
    await f.run();
    ok(f.trace.labels.includes('fusion_engineer:direct:moe_swa:speed1'), 'direct_speed_target=2: 1.6x gets speed rounds');
  }
  for (const [bad, why] of [
    [{ ...BASE, route: 'direct', direct_speed_target: 'fast' }, 'direct_speed_target must be a number > 0'],
    [{ ...BASE, route: 'direct', direct_speed_target: 0 }, 'direct_speed_target must be a number > 0'],
    [{ ...BASE, route: 'direct', direct_speed_minutes: 300 }, 'leaves a speed round no time'],
  ]) {
    const m = await throws(bad);
    ok(m.includes(why), `rejects ${JSON.stringify(bad).slice(-60)}`, m);
  }
  {
    const m = await throws({ ...BASE, route: 'direct', direct_speed_minutes: 300, direct_speed_refines: 0 });
    ok(!m.includes('speed round'), 'direct_speed_refines=0: direct_speed_minutes is not checked', m);
  }

  console.log('G) start_from / stop_after');
  for (const [stop, status, last] of [
    ['contract', 'stopped_after_contract', 'contract_finish:moe_swa'],
    ['stageauthor', 'stopped_after_stageauthor', null],
    ['fuse', 'stopped_after_fuse', 'fuse_install:fuse:moe_swa'],
    ['optimize', 'stopped_after_optimize', 'optimize_accept:moe_swa'],
  ]) {
    const { run, trace } = build({ ...BASE, stop_after: stop }, { agent: roles() });
    const r = await run();
    ok(r.status === status && r.validation_status === status, `stop_after=${stop}: ${status}`, r.status);
    ok(!trace.labels.some(l => l.startsWith('handback') || l.startsWith('reporter')), `stop_after=${stop}: no handback, no report`, trace.labels);
    if (last) ok(trace.labels[trace.labels.length - 1] === last, `stop_after=${stop}: ${last} is the last call`, trace.labels.slice(-3));
  }
  {
    const { run, trace } = build({ ...BASE, start_from: 'stageauthor', stop_after: 'stageauthor' }, { agent: roles() });
    const r = await run();
    ok(r.status === 'stopped_after_stageauthor' && r.resumed_contract === true
      && !trace.labels.some(l => l.startsWith('layer_architect') || l.startsWith('contract_draft'))
      && trace.labels.includes('stage_refresh:moe_swa') && trace.labels.includes('contract_finish:moe_swa'),
    'start_from=stageauthor: refresh + finish, no Contract agent', trace.labels);
    const rf = unq(trace.prompts['stage_refresh:moe_swa']);
    ok(rf.includes("stage_scaffold.py refresh --root '/eval/stage_tasks/moe_swa' >"), 'refresh of the stage root, no extra flags', rf.slice(rf.indexOf('python3'), rf.indexOf('python3') + 200));
    ok(!/--fresh-contract/.test(unq(trace.prompts['freeze_loader:collect'])), 'start_from=stageauthor: collect without --fresh-contract');
  }
  {
    const { run, trace } = build({ ...BASE, start_from: 'fuse' }, { agent: roles() });
    const r = await run();
    ok(r.status === 'delivered' && authorLanes(trace).length === 0 && !trace.labels.some(l => l.startsWith('fuse_prepare'))
      && !trace.labels.includes('fusion_engineer:fuse:moe_swa'), 'start_from=fuse: no stage lane, no prepare, no first author turn', trace.labels);
    const g = unq(trace.prompts['fuse_gate:fuse:moe_swa']);
    ok(/--workspace '\/eval\/fuse\/moe_swa\/workspace' --stages '\/eval\/fuse\/moe_swa\/prepare\.json' --phase fuse/.test(g), 'the prepared workspace is gated, its prepare.json gives the stages', g.slice(g.indexOf('check'), g.indexOf('check') + 300));
    ok(/--stages '\/eval\/fuse\/moe_swa\/prepare\.json'/.test(unq(trace.prompts['optimize_accept:moe_swa'])), 'walkback reuses those stage rows');
    ok(r.fuse.resumed === true, 'fuse marked resumed');
    let n = 0;
    const b = build({ ...BASE, start_from: 'fuse', stop_after: 'fuse' }, { agent: roles({ 'fuse_gate:': () => (n++ ? { ok: true, speedup: 0.4 } : { ok: false, problems: ['L1'] }) }) });
    await b.run();
    ok(b.trace.labels.includes('fusion_engineer:fuse:moe_swa:fix1'), 'start_from=fuse: a failing gate gets a fix round');
  }
  {
    const { run, trace } = build({ ...BASE, start_from: 'optimize' }, { agent: roles() });
    const r = await run();
    ok(r.status === 'delivered' && !trace.labels.some(l => /^(contract|layer_architect|stage_|fuse_prepare|fusion_engineer|fuse_gate)/.test(l)),
      'start_from=optimize: no Contract, no StageAuthor, no Fuse', trace.labels);
    ok(JSON.stringify(uniq(trace.phases)) === JSON.stringify(['Load', 'Optimize', 'Handback', 'Report']), 'phases', trace.phases);
    const wb = unq(trace.prompts['optimize_accept:moe_swa']);
    ok(/--stages '\/eval\/fuse\/moe_swa\/prepare\.json' --max/.test(wb), 'start_from=optimize (route=stages): walkback gets the prepare.json stage rows (L0 regression runs)',
      wb.slice(wb.indexOf('walkback'), wb.indexOf('walkback') + 300));
    ok(r.optimize.seed_speedup === null && r.optimize.final_speedup === 0.95, 'seed speedup unknown, final from walkback', r.optimize);
    const b = build({ ...BASE, start_from: 'optimize', route: 'direct' }, { agent: roles() });
    await b.run();
    const wb2 = unq(b.trace.prompts['optimize_accept:moe_swa']);
    ok(wb2.includes(`--stages '{"stages":[]}' --max`), 'start_from=optimize (route=direct): walkback gets the empty stage list, as a fresh direct run',
      wb2.slice(wb2.indexOf('walkback'), wb2.indexOf('walkback') + 300));
    for (const [route, dir] of [['stages', 'fuse'], ['direct', 'direct']]) {
      const c = build({ ...BASE, start_from: 'optimize', route, budget: 0 }, { agent: roles() });
      await c.run();
      ok(new RegExp(`--accept '/eval/${dir}/moe_swa' --out`).test(unq(c.trace.prompts['handback_pack:moe_swa'])),
        `start_from=optimize route=${route}, budget 0: --accept = /eval/${dir}/moe_swa`);
    }
  }

  console.log('H) Optimize: optimize-task failure, budget 0, walkback rejection, lane failure');
  {
    const { run, trace } = build(BASE, { agent: roles({ 'optimize_task:': { ok: false, problems: ['kernel_src is the stub adapter'] } }) });
    const r = await run();
    ok(r.optimize.status === 'optimize_task_failed' && optLanes(trace).length === 0 && r.optimize.final_speedup === 0.37,
      'optimize-task failure: no lane, the seed stays', r.optimize);
    ok(r.status === 'delivered' && /--accept '\/eval\/fuse\/moe_swa' --out/.test(unq(trace.prompts['handback_pack:moe_swa'])),
      'the handback packs the installed seed (--accept = its fuse gate dir, where install.json is)');
  }
  {
    const { run, trace } = build({ ...BASE, budget: 0 }, { agent: roles() });
    const r = await run();
    ok(r.optimize.status === 'skipped' && optLanes(trace).length === 0 && !trace.labels.some(l => l.startsWith('optimize_'))
      && r.status === 'delivered', 'budget 0: no optimize-task, no lane, handback of the seed', r.optimize);
    ok(/--accept '\/eval\/fuse\/moe_swa' --out/.test(unq(trace.prompts['handback_pack:moe_swa'])), 'budget 0: --accept = the fuse gate dir');
  }
  {
    const rej = { ok: false, winner: null, walked_back: null, reached_seed: false,
      tried: [{ label: 'worktree', ok: false, problems: ['census: 2 launches'] }], problems: [] };
    const { run, trace } = build(BASE, { agent: roles({ 'optimize_accept:': rej }) });
    const r = await run();
    ok(/--accept '\/eval\/fuse\/moe_swa' --out/.test(unq(trace.prompts['handback_pack:moe_swa'])), 'rejected: --accept = the fuse gate dir, not the walkback dir');
    ok(r.optimize.status === 'rejected' && r.optimize.final_speedup === 0.37 && r.optimize.rejected[0].label === 'worktree'
      && r.status === 'delivered', 'no lane state passes: rejected, final = seed (vs native)', r.optimize);
  }
  {
    const seed = { ok: false, winner: null, reached_seed: true, tried: [] };
    const { run, trace } = build(BASE, { agent: roles({ 'optimize_accept:': seed }) });
    const r = await run();
    ok(r.optimize.status === 'unchanged', 'the lane never left the seed: unchanged', r.optimize.status);
    ok(/--accept '\/eval\/fuse\/moe_swa' --out/.test(unq(trace.prompts['handback_pack:moe_swa'])), 'unchanged: --accept = the fuse gate dir');
  }
  {
    const { run, trace } = build(BASE, { agent: roles(), lane: (a) => (a.mode === 'optimize' ? { validation_status: 'error' }
      : { authored: true, validation_status: 'accepted', eval_dir: '/e/author' }) });
    const r = await run();
    ok(r.optimize.status === 'lane_failed' && !trace.labels.some(l => l.startsWith('optimize_accept')), 'a lane without eval_dir: lane_failed, no walkback', r.optimize.status);
    ok(/--accept '\/eval\/fuse\/moe_swa' --out/.test(unq(trace.prompts['handback_pack:moe_swa'])), 'lane_failed: --accept = the fuse gate dir');
  }
  {
    const nv = { ok: false, no_verdict: true, problems: ['no_verdict: lock'], tried: [] };
    const { run, trace } = build({ ...BASE, gate_lock_retries: 1 }, { agent: roles({ 'optimize_accept:': nv }) });
    const r = await run();
    ok(r.optimize.status === 'no_verdict' && trace.labels.includes('optimize_accept:moe_swa:lock1'), 'walkback without a verdict runs again', r.optimize.status);
    ok(/--accept '\/eval\/fuse\/moe_swa' --out/.test(unq(trace.prompts['handback_pack:moe_swa'])), 'no_verdict: --accept = the fuse gate dir');
  }

  console.log('I) handback: ok, check failure, pack failure');
  {
    const bad = { ok: false, problems: ['support.json: case w2 is out of range but ran the MonoKernel'], refusals_added: ['kv_layout: LHBNC'] };
    const { run, trace } = build(BASE, { agent: roles({ 'handback_check:': bad }) });
    const r = await run();
    ok(r.status === 'handback_failed' && r.handback.status === 'failed' && r.handback.check.ok === false
      && r.handback.check.refusals_added[0] === 'kv_layout: LHBNC' && /support\.json/.test(r.reason)
      && r.handback.required_gpu_count === 4, 'check fails: handback_failed', r.handback);
    ok(r.optimize.status === 'accepted' && trace.labels.includes('reporter:report'), 'every artifact kept: optimize result and report stay');
  }
  {
    const { run, trace } = build(BASE, { agent: roles({ 'handback_pack:': { ok: false, problems: ['no kernel_src installed'] } }) });
    const r = await run();
    ok(r.status === 'handback_failed' && r.handback.status === 'pack_failed' && !trace.labels.some(l => l.startsWith('handback_check')),
      'pack fails: handback_failed, no check', r.handback);
    ok(r.handback.required_gpu_count === 4, 'pack fails: handback.required_gpu_count = the task TP', r.handback);
  }


  console.log('K) cross-check fixes: frozen TP groups, collect selection, MK_PRUNE_CACHE, draft env, lane args');
  {
    // a run group that is not a frozen group is refused (the lanes' unittests lease only frozen groups)
    for (const gpus of ['0+1+2+3', '0,1,2,3', '2+3+4+5,0+1+6+9']) {
      const err = await throws({ ...BASE, gpu_ids: gpus });
      ok(err.includes('not among the task\'s frozen tp_groups 2+3+4+5,6+7+0+1'), `gpu_ids ${gpus}: refused, the frozen groups named`, err);
    }
    const b = build({ ...BASE, gpu_ids: '3+2+5+4', stop_after: 'contract' }, { agent: roles() });
    const r = await b.run();
    ok(r.status === 'stopped_after_contract', 'a frozen group in another member order is accepted', r.status);
    const nog = roles({ task_info: { ...roles()('task_info'), tp_groups: [] } });
    const c = build({ ...BASE, gpu_ids: '0+1+2+3', stop_after: 'contract' }, { agent: nog });
    ok((await c.run()).status === 'stopped_after_contract' && c.trace.logs.some(l => /records no frozen tp_groups/.test(l)),
      'no frozen tp_groups recorded: not checked, logged');
    const tp1 = roles({ task_info: { ...roles()('task_info'), tp: 1, required_gpu_count: 1, tp_groups: [['0']] } });
    const d = build({ ...BASE, gpu_ids: '5', stop_after: 'contract' }, { agent: tp1 });
    ok((await d.run()).status === 'stopped_after_contract', 'TP 1: any card (tp_group_lock never widens)');
    const e = build({ ...BASE, stop_after: 'contract' }, { agent: roles() });
    await e.run();
    const ti = unq(e.trace.prompts.task_info);
    ok(ti.includes('freeze_spec.json') && ti.includes('"tp_groups":tg') && ti.includes('another task of layer kind')
      && ti.includes('pruned_model(m,build=False)') && ti.includes('MK_PRUNE_CACHE') && ti.includes(`'${LAYER_DIR}/scripts'`),
    'task_info reads the frozen tp_groups, refuses a same-kind sibling, resolves the pruned checkpoint', ti.slice(0, 300));
  }
  {
    // collect: the layer whose task_dir is the task; another task of the kind refuses the run
    const two = { ...roles()('freeze_loader:collect'), layers: [
      { layer_kind: 'moe_swa', task_dir: '/eval/layers/moe_swa_tp8_task', smoke: 'pass', widths: [8], op_spec: { kind: 'other' } },
      { layer_kind: 'moe_swa', task_dir: TASK, smoke: 'pass', widths: [1], op_spec: { kind: 'layer' } }] };
    const { run, trace } = build(BASE, { agent: roles({ 'freeze_loader:collect': two }) });
    const r = await run();
    ok(r.status === 'load_failed' && r.reason.includes('/eval/layers/moe_swa_tp8_task') && trace.lanes.length === 0
      && !trace.labels.some(l => l.startsWith('contract')), 'a sibling task of the same kind: load_failed, nothing runs', r);
    const other = { ...roles()('freeze_loader:collect'), layers: [{ layer_kind: 'dense', task_dir: '/eval/layers/dense_task', smoke: 'pass' },
      { layer_kind: 'moe_swa', task_dir: `${TASK}/`, smoke: 'pass', widths: [1, 2], op_spec: { kind: 'layer' } }] };
    const b = build({ ...BASE, stop_after: 'contract' }, { agent: roles({ 'freeze_loader:collect': other }) });
    const r2 = await b.run();
    ok(r2.status === 'stopped_after_contract' && r2.widths.join() === '1,2', 'the run\'s layer is the one at task_dir', r2.widths);
    const wrong = { ...roles()('freeze_loader:collect'), layers: [] };
    const c = build(BASE, { agent: roles({ 'freeze_loader:collect': { ...wrong, smoke: 'pass' } }) });
    ok((await c.run()).status === 'load_failed', 'collect without the task: load_failed');
  }
  {
    // MK_PRUNE_CACHE: unset = inherited (no export); given = exported to every command this script builds
    const { run, trace } = build({ ...BASE, budget: 1 }, { agent: roles() });
    await run();
    ok(!Object.values(trace.prompts).some(p => unq(p).includes("MK_PRUNE_CACHE='")), 'prune_cache unset: MK_PRUNE_CACHE is inherited, not exported');
    const b = build({ ...BASE, budget: 1, prune_cache: '/cache/pruned', start_from: 'stageauthor' }, { agent: roles() });
    await b.run();
    const P = b.trace.prompts;
    for (const label of ['task_info', 'freeze_loader:collect', 'stage_refresh:moe_swa', 'stage_gate:moe_swa:attn_in', 'fuse_gate:fuse:moe_swa', 'handback_check:moe_swa']) {
      ok(unq(P[label] || '').includes("MK_PRUNE_CACHE='/cache/pruned' "), `prune_cache: exported in ${label}`, unq(P[label] || '').slice(0, 300));
    }
    const c = build({ ...BASE, prune_cache: '/cache/pruned', stop_after: 'contract' }, { agent: roles() });
    await c.run();
    const dr = unq(c.trace.prompts['contract_draft:moe_swa']);
    ok(dr.includes("MK_PRUNE_CACHE='/cache/pruned' GEAK_GPU_ALLOWED="), 'prune_cache: exported in the draft', dr.slice(dr.indexOf('else'), dr.indexOf('else') + 300));
    ok(c.trace.prompts['layer_architect:contract:moe_swa'].includes('MK_PRUNE_CACHE: /cache/pruned'), 'prune_cache: named to the Contract agent');
  }
  {
    // draft: on the run's GPUs (GPU_ENV + GEAK_GPU_ALLOWED = every run GPU)
    const { run, trace } = build({ ...BASE, stop_after: 'contract' }, { agent: roles() });
    await run();
    const dr = unq(trace.prompts['contract_draft:moe_swa']);
    ok(/else GPU_LOCK='[^']*gpu_lock\.sh' GPU_POOL=2,6 MK_TP_GROUPS=2\+3\+4\+5,6\+7\+0\+1 GEAK_GPU_ALLOWED=2,3,4,5,6,7,0,1 python3 .*contract_stage\.py draft/.test(dr),
      'draft --check-refs runs on the run\'s TP groups (GPU_ENV + GEAK_GPU_ALLOWED)', dr.slice(dr.indexOf('else'), dr.indexOf('else') + 300));
  }
  {
    // agent_stall_ms: this script's agents only; kernel_lane never gets it
    const { run, trace } = build({ ...BASE, agent_stall_ms: 900000 }, { agent: roles() });
    await run();
    ok(trace.lanes.length > 0 && trace.lanes.every(l => !('agent_stall_ms' in l.args)), 'agent_stall_ms is not passed to kernel_lane');
    // Optimize lane: flydsl, no warm start
    const o = optLanes(trace)[0].args;
    ok(o.target_language === 'flydsl' && o.warm_start === 'off', 'Optimize lane: target_language flydsl, warm_start off', [o.target_language, o.warm_start]);
  }
  {
    // runOnce: the bounded wait form, never a leading sleep
    const { run, trace } = build(BASE, { agent: roles() });
    await run();
    const runners = Object.entries(trace.prompts).filter(([, p]) => p.includes('Start this one command exactly once'));
    ok(runners.length > 5 && runners.every(([, p]) => /timeout 540 bash -c 'until \[ -e .*\.exit'\\''? \]; do sleep 20; done'; ls /.test(p)
      && !/`sleep \d+;/.test(p)), 'runners wait with timeout 540 bash -c \'until [ -e <out>.exit ] ...\', no leading sleep',
    runners.length && runners[0][1].slice(runners[0][1].indexOf('Then wait'), runners[0][1].indexOf('Then wait') + 300));
  }

  console.log('L) cross-check fixes: draft status, FRAMEWORK_SRC, cu_plan, refine via OP_SPEC, split op_spec');
  {
    const withProblems = { ok: false, n_stages: 3, recipes: ['attn_qkv_paged'], problems: ['facts/attn_backend.json missing'] };
    const { run, trace } = build({ ...BASE, stop_after: 'contract' }, { agent: roles({ 'contract_draft:': withProblems }) });
    await run();
    const lp = trace.prompts['layer_architect:contract:moe_swa'];
    ok(/DRAFT_STATUS: contract_stage\.py draft already ran WITH PROBLEMS/.test(lp) && lp.includes('facts/attn_backend.json missing')
      && lp.includes('Its files are kept') && !lp.includes('author from scratch')
      && lp.includes('DRAFT_REPORT: /eval/contracts/moe_swa/draft_report.json'), 'draft ok:false with stages: ran with problems, files kept, DRAFT_REPORT', lp.slice(lp.indexOf('DRAFT_STATUS'), lp.indexOf('DRAFT_STATUS') + 400));
    const none = { ok: false, n_stages: 0, problems: ['no recipe matched'] };
    const b = build({ ...BASE, stop_after: 'contract' }, { agent: roles({ 'contract_draft:': none }) });
    await b.run();
    ok(/found no usable recipe .*author from scratch/.test(b.trace.prompts['layer_architect:contract:moe_swa']), 'draft with no stages: author from scratch');
    const skip = { ok: true, skipped: 'stages.json exists' };
    const c = build({ ...BASE, stop_after: 'contract', fresh_contract: 'false' }, { agent: roles({ 'contract_draft:': skip }) });
    await c.run();
    const sp = c.trace.prompts['layer_architect:contract:moe_swa'];
    ok(/DRAFT_STATUS: resumed contract: .*stages\.json exists/.test(sp) && sp.includes('Do NOT run contract_stage.py draft')
      && sp.includes('DRAFT_REPORT: /eval/contracts/moe_swa/draft_report.json'), 'draft skipped (stages.json exists): resumed contract, do not run draft', sp.slice(sp.indexOf('DRAFT_STATUS'), sp.indexOf('DRAFT_STATUS') + 300));
  }
  {
    // FRAMEWORK_SRC to the Contract and the split; ORACLE_FREEZER_ROLE gone
    const { run, trace } = build({ ...BASE, stop_after: 'contract' }, { agent: roles() });
    await run();
    const lp = trace.prompts['layer_architect:contract:moe_swa'];
    ok(/\n- FRAMEWORK_SRC: \n/.test(lp) && !lp.includes('ORACLE_FREEZER_ROLE'), 'FRAMEWORK_SRC empty when absent; no ORACLE_FREEZER_ROLE');
    const b = build({ ...BASE, stop_after: 'contract', framework_src: '/src/vllm/' }, { agent: roles() });
    await b.run();
    ok(b.trace.prompts['layer_architect:contract:moe_swa'].includes('- FRAMEWORK_SRC: /src/vllm\n'), 'args.framework_src -> FRAMEWORK_SRC');
    const role = fs.readFileSync(path.join(LAYER_DIR, 'roles', 'layer_architect.md'), 'utf8');
    ok(role.includes('`BACKEND_TABLES`') && !role.includes('ORACLE_FREEZER_ROLE') && role.includes('CONTRACT_DIR/cu_plan.json'),
      'layer_architect.md: BACKEND_TABLES listed, ORACLE_FREEZER_ROLE dropped, cu_plan.json written in step 5');
    ok(/When `CU_PLAN` is empty/.test(fs.readFileSync(path.join(LAYER_DIR, 'roles', 'fusion_engineer.md'), 'utf8')), 'fusion_engineer.md: empty CU_PLAN is derived');
  }
  {
    // cu_plan: the finish runner merges CONTRACT_DIR/cu_plan.json; a resumed run's Fuse gets it
    const fin = { ...roles()('contract_finish:'), cu_plan: { xcd: [0, 1], cus: { attn_in: 152 } } };
    const { run, trace } = build({ ...BASE, start_from: 'fuse', stop_after: 'fuse' }, { agent: roles({ 'contract_finish:': fin }) });
    await run();
    ok(/contract_stage\.py finish .* --brief \| python3 -c [\s\S]*cu_plan\.json/.test(unq(trace.prompts['contract_finish:moe_swa'])),
      'the finish runner merges cu_plan.json');
    ok(!trace.labels.includes('fusion_engineer:fuse:moe_swa'), 'start_from=fuse gates first (no author turn)', trace.labels);
    let n = 0;
    const b = build({ ...BASE, start_from: 'fuse', stop_after: 'fuse' }, { agent: roles({ 'contract_finish:': fin,
      'fuse_gate:': () => (n++ ? { ok: true, speedup: 0.4 } : { ok: false, problems: ['L1'] }) }) });
    await b.run();
    ok(/CU_PLAN: \{"xcd":\[0,1\],"cus":\{"attn_in":152\}\}/.test(b.trace.prompts['fusion_engineer:fuse:moe_swa:fix1'] || ''),
      'resumed Contract: fusion_engineer gets CU_PLAN from cu_plan.json', (b.trace.prompts['fusion_engineer:fuse:moe_swa:fix1'] || '').match(/CU_PLAN: .*/));
    const c = build({ ...BASE, stop_after: 'contract' }, { agent: roles({ 'contract_finish:': fin }) });
    const r = await c.run();
    ok(JSON.stringify(r.contract.cu_plan) === JSON.stringify(fin.cu_plan), 'the agent returned an empty cu_plan: the one on disk is kept', r.contract.cu_plan);
  }
  {
    // refine: the context reaches author_engineer through OP_SPEC (op_spec.refine + a self-explanatory rule)
    const gate = (label) => (label.startsWith('stage_gate:moe_swa:o_proj_ar') ? { ok: false, problems: ['run: CORRECTNESS FAIL'] } : { ok: true, speedup: 0.5 });
    const { run, trace } = build({ ...BASE, stage_refines: 1, stop_after: 'stageauthor' }, { agent: roles({ 'stage_gate:': gate }) });
    await run();
    const ops = authorLanes(trace).filter(l => l.args.kernel_path === '/gen/o_proj_ar');
    const s0 = ops[0].args.op_spec;
    const s1 = ops[1] && ops[1].args.op_spec;
    ok(s0.refine === undefined && s1 && s1.refine && s1.refine.previous_workspace === '/e/author/workspace'
      && s1.refine.gate_report === '/eval/stages/moe_swa/o_proj_ar/gate.json' && /CORRECTNESS FAIL/.test(s1.refine.failure)
      && s1.refine.attempt === '1/1', 'refine: op_spec.refine = {previous_workspace, gate_report, failure}', s1 && s1.refine);
    const rule = s1 && s1.rules[s1.rules.length - 1];
    ok(s1 && s1.rules.length === s0.rules.length + 1 && /^REFINE: op_spec\.refine is set/.test(rule)
      && rule.includes('copy refine.previous_workspace/kernel_src/ into WORKSPACE/kernel_src/') && rule.includes('refine.gate_report'),
    'refine: a rules entry explains op_spec.refine', rule);
    ok(s1 && s1.device_function === s0.device_function && s1.op_kind === 'mk_stage', 'refine: the rest of the op_spec unchanged');
  }
  {
    // reference templates: the hint reaches the author as a rule
    const refFin = { ...roles()('contract_finish:'), stages: STAGES.map(finishStage).map(x => (x.id === 'attn_in'
      ? { ...x, op_spec: { ...x.op_spec, reference_templates: ['rmsnorm'] } } : x)) };
    const { run, trace } = build({ ...BASE, stop_after: 'stageauthor' }, { agent: roles({ 'contract_finish:': refFin }) });
    await run();
    const a = authorLanes(trace).find(l => l.args.kernel_path === '/gen/attn_in').args.op_spec;
    ok(a.rules.some(x => x.startsWith('No op template fits this stage') && x.includes(`${LAYER_DIR}/knowledge/op_templates/rmsnorm/`)),
      'reference_templates: the op template hint is a rules entry of OP_SPEC', a.rules);
  }
  {
    // split: the new stages' op_spec comes from finish --brief (re-run after the split)
    const gate = (label) => (label.startsWith('stage_gate:moe_swa:o_proj_ar') ? { ok: false, problems: ['run: wrong'] } : { ok: true, speedup: 0.5 });
    const builtSpec = (id, tp) => ({ op_kind: 'mk_stage', stage: id, tp, description: 'BUILT ' + id,
      device_function: `kernel_src/stage_${id}.py:stage_${id}`, rules: ['Read the authoring file first; it is the task statement.'] });
    const fin = (label) => (label.includes(':split:')
      ? { ok: false, problems: ['ref_stages.py / stages.json changed after calibrate --write'], stages: [
        ...STAGES.map(finishStage), { id: 'o_proj', task_dir: '/gen/o_proj', tp: 1, op_spec: builtSpec('o_proj', 1) },
        { id: 'ar', task_dir: '/gen/ar', tp: 4, op_spec: builtSpec('ar', 4) }] }
      : roles()('contract_finish:'));
    const { run, trace } = build({ ...BASE, stage_refines: 0 }, { agent: roles({ 'stage_gate:': gate, 'contract_finish:': fin }) });
    const r = await run();
    ok(trace.labels.includes('contract_finish:moe_swa:split:o_proj_ar')
      && trace.labels.indexOf('layer_architect:split:moe_swa:o_proj_ar') < trace.labels.indexOf('contract_finish:moe_swa:split:o_proj_ar'),
    'after the split, finish --brief runs again', trace.labels);
    ok(/--brief/.test(unq(trace.prompts['contract_finish:moe_swa:split:o_proj_ar'])) && /finish_split_o_proj_ar_run/.test(trace.prompts['contract_finish:moe_swa:split:o_proj_ar']),
      'the split finish has its own run files');
    const op = authorLanes(trace).find(l => l.args.kernel_path === '/gen/o_proj');
    const ar = authorLanes(trace).find(l => l.args.kernel_path === '/gen/ar');
    ok(op && ar && op.args.op_spec.description === 'BUILT o_proj' && ar.args.op_spec.description === 'BUILT ar' && ar.args.job_gpu_ids,
      'split stages: op_spec and task_dir from finish (the built op_spec.json)', authorLanes(trace).map(l => l.args.kernel_path));
    ok(r.status === 'delivered' && r.stages.find(s => s.id === 'ar').device_function === 'kernel_src/stage_ar.py:stage_ar', 'split stages reach Fuse with their device_function');
    const sp = trace.prompts['layer_architect:split:moe_swa:o_proj_ar'];
    ok(sp.includes('- STAGE_BOUNDARIES: []') && sp.includes('- WIDTHS: [1]') && sp.includes('- DEVICE_GFX: gfx942')
      && sp.includes('- PHYSICAL_CU_COUNT: 304') && /\n- FRAMEWORK_SRC: \n/.test(sp), 'split inputs: STAGE_BOUNDARIES, WIDTHS, DEVICE_GFX, PHYSICAL_CU_COUNT, FRAMEWORK_SRC', sp.slice(sp.indexOf('## Inputs')));
  }
  {
    // split, finish has no row: the fallback op_spec carries the efficiency description and the device function
    const gate = (label) => (label.startsWith('stage_gate:moe_swa:o_proj_ar') ? { ok: false, problems: ['run: wrong'] } : { ok: true, speedup: 0.5 });
    const { run, trace } = build({ ...BASE, stage_refines: 0 }, { agent: roles({ 'stage_gate:': gate }) });
    const r = await run();
    const op = authorLanes(trace).find(l => l.args.kernel_path === '/st/o_proj').args.op_spec;
    const SS = fs.readFileSync(path.join(LAYER_DIR, 'scripts', 'stage_scaffold.py'), 'utf8');
    const m = SS.match(/EFFICIENCY_DESCRIPTION = \(\n([\s\S]*?)\)\n/);
    const pyDesc = m ? m[1].split('\n').map(l => l.trim()).filter(Boolean).map(l => JSON.parse(l)).join('') : null;
    ok(op.op_kind === 'mk_stage' && pyDesc && op.description === pyDesc, 'fallback op_spec: stage_scaffold.EFFICIENCY_DESCRIPTION', [op.description && op.description.slice(0, 80), pyDesc && pyDesc.slice(0, 80)]);
    ok(op.device_function === 'kernel_src/stage_o_proj.py:stage_o_proj' && op.rules.some(x => /Correct and efficient/.test(x)),
      'fallback op_spec: device_function and the efficiency rule', op);
    ok(r.stages.find(s => s.id === 'o_proj').device_function === 'kernel_src/stage_o_proj.py:stage_o_proj'
      && unq(trace.prompts['fuse_prepare:fuse:moe_swa']).includes('"device_function":"kernel_src/stage_ar.py:stage_ar"'),
    'asStage: device_function derived, so fuse_gate checks the split stages', r.stages.map(s => s.device_function));
  }

  console.log('M) fit-params / version mismatch (V1 signal, V2 wiring)');
  {
    ok(/fit_params must be auto, all or off, got 'yes'/.test(await throws({ ...BASE, fit_params: 'yes' })), 'fit_params=yes is refused, naming the 3 values');
    ok(await throws({ ...BASE, fit_params: 'off', stop_after: 'contract' }) === ''
      && await throws({ ...BASE, fit_params: 'AUTO', stop_after: 'contract' }) === ''
      && await throws({ ...BASE, fit_params: 'All', stop_after: 'contract' }) === '', 'fit_params off / AUTO / All accepted');
    // U3.4: fit_params_hints (opt-in): an absolute dir, not with fit_params=off, never under knowledge/
    ok(/fit_params_hints must be an absolute dir/.test(await throws({ ...BASE, fit_params_hints: 'rel/hints' })), 'fit_params_hints: relative refused');
    ok(/fit_params_hints needs fit_params auto or all/.test(await throws({ ...BASE, fit_params: 'off', fit_params_hints: '/h' })),
      'fit_params_hints with fit_params=off refused');
    ok(/fit_params_hints must not be under/.test(await throws({ ...BASE, fit_params_hints: `${LAYER_DIR}/knowledge/hints` })),
      'fit_params_hints under knowledge/ refused');
    ok(await throws({ ...BASE, fit_params: 'all', fit_params_hints: '/h', stop_after: 'contract' }) === '', 'fit_params=all + hints accepted');
    // W8 review fix: fit_params_ar_probe (opt-in): absolute probe JSON paths, not with fit_params=off
    ok(/fit_params_ar_probe must be absolute probe JSON paths/.test(await throws({ ...BASE, fit_params_ar_probe: 'rel/p.json' })),
      'fit_params_ar_probe: relative refused');
    ok(/fit_params_ar_probe must be absolute probe JSON paths/.test(await throws({ ...BASE, fit_params_ar_probe: '/a.json,b.json' })),
      'fit_params_ar_probe: one relative path of several refused');
    ok(/fit_params_ar_probe needs fit_params auto or all/.test(await throws({ ...BASE, fit_params: 'off', fit_params_ar_probe: '/p.json' })),
      'fit_params_ar_probe with fit_params=off refused');
    ok(await throws({ ...BASE, fit_params_ar_probe: '/p/a.json, /p/b.json', stop_after: 'contract' }) === '', 'fit_params_ar_probe accepted');
    const wtu = SRC.slice(SRC.indexOf('whenToUse:'), SRC.indexOf('  phases:'));
    ok(/args\.fit_params \(auto = default:[^)]*only the template stages whose check-refs check fails/.test(wtu)
      && wtu.includes('all = every template stage is re-fitted, not only those of a version-mismatched table (fit-params --all, the V2 behaviour)')
      && wtu.includes('off = never') && wtu.includes('args.fit_params_hints (opt-in, default off'),
    'meta.whenToUse: fit_params auto | all | off and fit_params_hints');
    ok(wtu.includes('args.fit_params_ar_probe (W8, opt-in, default off'), 'meta.whenToUse: fit_params_ar_probe');
    const { run, trace } = build({ ...BASE, stop_after: 'contract' }, { agent: roles() });
    const r = await run();
    const lp = trace.prompts['layer_architect:contract:moe_swa'];
    ok(lp.includes('- FIT_PARAMS: auto\n') && lp.includes('- FIT_PARAMS_OUT: /eval/contracts/moe_swa/fit_params.json\n'),
      'default: FIT_PARAMS auto and FIT_PARAMS_OUT to the Contract');
    // aligned (no version_mismatch): the draft note is today's, no VERSION MISMATCH, nothing in the result
    ok(!lp.includes('VERSION MISMATCH') && /DRAFT_STATUS: contract_stage\.py draft already ran \(recipes attn_qkv_paged, 2 stage\(s\)\): CONTRACT_DIR holds[^\n]*one call\.\n/.test(lp)
      && r.version_mismatch === undefined, 'aligned: draft note unchanged, no version_mismatch in the result',
    lp.slice(lp.indexOf('DRAFT_STATUS'), lp.indexOf('DRAFT_STATUS') + 200));
    ok(r.contract.fit_params === null, 'finish without fit_params: contract.fit_params null', r.contract);
    const off = build({ ...BASE, stop_after: 'contract', fit_params: 'off' }, { agent: roles() });
    await off.run();
    ok(off.trace.prompts['layer_architect:contract:moe_swa'].includes('- FIT_PARAMS: off\n'), 'fit_params=off reaches the architect');
    ok(!lp.includes('FIT_PARAMS_HINTS'), 'hints off (default): no FIT_PARAMS_HINTS input');
    const all = build({ ...BASE, stop_after: 'contract', fit_params: 'all', fit_params_hints: '/h/dir' }, { agent: roles() });
    await all.run();
    const ap = all.trace.prompts['layer_architect:contract:moe_swa'];
    ok(ap.includes('- FIT_PARAMS: all\n') && ap.includes('- FIT_PARAMS_HINTS: /h/dir\n'), 'fit_params=all and FIT_PARAMS_HINTS reach the architect');
    // the prompt differs from the default one only by those two input lines
    ok(ap.replace('- FIT_PARAMS: all\n', '- FIT_PARAMS: auto\n').replace('- FIT_PARAMS_HINTS: /h/dir\n', '') === lp,
      'all + hints: no other prompt change');
    ok(!lp.includes('AR_PROBE_JSON'), 'ar probe off (default): no AR_PROBE_JSON input');
    const pr = build({ ...BASE, stop_after: 'contract', fit_params_ar_probe: '/p/a.json, /p/b.json' }, { agent: roles() });
    await pr.run();
    const pp = pr.trace.prompts['layer_architect:contract:moe_swa'];
    ok(pp.includes('- AR_PROBE_JSON: /p/a.json,/p/b.json\n'), 'AR_PROBE_JSON reaches the architect (trimmed, comma-joined)');
    ok(pp.replace('- AR_PROBE_JSON: /p/a.json,/p/b.json\n', '') === lp, 'ar probe: no other prompt change');
  }
  {
    const vm = [{ table: 'sglang/sgl_triton_decode', op: 'decode_attention', stages: ['attn_in'] },
      { table: 'sglang/sgl_triton_decode', op: 'rope_kv', stages: ['attn_in'] }];
    const draft = { ok: true, n_stages: 2, recipes: ['attn_qkv_paged'], version_mismatch: vm };
    const { run, trace } = build({ ...BASE, stop_after: 'contract' }, { agent: roles({ 'contract_draft:': draft }) });
    const r = await run();
    const lp = trace.prompts['layer_architect:contract:moe_swa'];
    ok(/DRAFT_STATUS: .*VERSION MISMATCH: backend table\(s\) sglang\/sgl_triton_decode were read/.test(lp)
      && lp.includes('Run fit-params (role step 3a)') && !lp.includes('sgl_triton_decode, sglang/sgl_triton_decode'),
    'version_mismatch: the draft note names the table once and asks for fit-params', lp.slice(lp.indexOf('VERSION MISMATCH'), lp.indexOf('VERSION MISMATCH') + 300));
    ok(Array.isArray(r.version_mismatch) && r.version_mismatch.length === 2 && r.version_mismatch[0].table === 'sglang/sgl_triton_decode',
      'version_mismatch is in the run result', r.version_mismatch);
    const off = build({ ...BASE, stop_after: 'contract', fit_params: 'off' }, { agent: roles({ 'contract_draft:': draft }) });
    await off.run();
    const op = off.trace.prompts['layer_architect:contract:moe_swa'];
    ok(op.includes('VERSION MISMATCH') && op.includes('fit_params=off') && !op.includes('Run fit-params'),
      'fit_params=off: the mismatch is named, the architect checks the source itself');
    ok(lp.includes('check-refs first; fit-params fits only the template stages whose check fails') && lp.includes('skipped_refs_pass')
      && !lp.includes('fit-params --all'), 'fit_params=auto: the note asks for check-refs first and a fit of the failing stages only');
    const all = build({ ...BASE, stop_after: 'contract', fit_params: 'all' }, { agent: roles({ 'contract_draft:': draft }) });
    await all.run();
    const alp = all.trace.prompts['layer_architect:contract:moe_swa'];
    ok(alp.includes('VERSION MISMATCH') && alp.includes('fit_params=all: run fit-params --all (role step 3a) on every template stage (not only those of these tables)')
      && !alp.includes('skipped_refs_pass'), 'fit_params=all: the note asks for fit-params --all on every template stage');
    const withProblems = { ok: false, n_stages: 3, recipes: ['attn_qkv_paged'], problems: ['facts/attn_backend.json missing'], version_mismatch: vm };
    const b = build({ ...BASE, stop_after: 'contract' }, { agent: roles({ 'contract_draft:': withProblems }) });
    await b.run();
    const bp = b.trace.prompts['layer_architect:contract:moe_swa'];
    ok(/WITH PROBLEMS/.test(bp) && bp.includes('VERSION MISMATCH: backend table(s) sglang/sgl_triton_decode'),
      'the mismatch sentence follows every draft branch (ok:false with stages)');
  }
  {
    // W2: table_unresolved -> identify + re-draft into the same CONTRACT_DIR, before the architect
    const tu = [{ stage: 'router', op: 'router_topk', expected: '$moe_backend_path', candidates: ['triton_unfused_mxfp4_moe'], why: 'log' },
      { stage: 'experts_ar', op: 'moe_experts', expected: '$moe_backend_path', candidates: ['triton_unfused_mxfp4_moe'], why: 'log' }];
    const first = { ok: true, n_stages: 4, recipes: ['moe_routed'], table_unresolved: tu };
    // roles() only overrides its own label prefixes: the identify runner's result is routed here
    const withId = (idRes) => { const base = roles({ 'contract_draft:': first });
      return (label) => (label.startsWith('contract_identify:') ? idRes : base(label)); };
    const clean = { ok: true, n_stages: 4, recipes: ['moe_routed'] };
    const { run, trace } = build({ ...BASE, stop_after: 'contract', framework_src: '/src/vllm-new/' },
      { agent: withId(clean) });
    const r = await run();
    const ip = unq(trace.prompts['contract_identify:moe_swa']);
    ok(!!ip && /MK_VLLM_SRC=\$\{MK_VLLM_SRC:-'\/src\/vllm-new'\} GPU_LOCK=.*contract_stage\.py identify --task '\/eval\/layers\/moe_swa_task' --contract '\/eval\/contracts\/moe_swa' --framework-src '\/src\/vllm-new' > '\/eval\/contracts\/moe_swa\/identify_run\.out'/.test(ip)
      && /; MK_VLLM_SRC=\$\{MK_VLLM_SRC:-'\/src\/vllm-new'\} GPU_LOCK=.*contract_stage\.py draft --task '\/eval\/layers\/moe_swa_task' --out '\/eval\/contracts\/moe_swa' --check-refs --json-only/.test(ip)
      && ip.includes('/eval/contracts/moe_swa/redraft_run.json'),
    'table_unresolved: identify (with FRAMEWORK_SRC, and MK_VLLM_SRC defaulting to it) then the draft again into the same CONTRACT_DIR', ip.slice(0, 900));
    ok(!/MK_VLLM_SRC|MK_SGLANG_SRC/.test(unq(trace.prompts['contract_draft:moe_swa'])),
      'the first draft runs as before (no model-source variable added)');
    ok(SRC.includes("`MK_SGLANG_SRC=\\${MK_SGLANG_SRC:-$(if [ -f ${shq(`${FRAMEWORK_SRC}/python/sglang/__init__.py`)} ]"),
      'SGLang: MK_SGLANG_SRC defaults to the checkout\'s python/ dir');
    ok(trace.labels.indexOf('contract_draft:moe_swa') < trace.labels.indexOf('contract_identify:moe_swa')
      && trace.labels.indexOf('contract_identify:moe_swa') < trace.labels.indexOf('layer_architect:contract:moe_swa'),
    'identify + re-draft run after the draft and before the architect', trace.labels);
    const lp = trace.prompts['layer_architect:contract:moe_swa'];
    ok(/DRAFT_STATUS: contract_stage\.py draft already ran[^\n]*TABLE UNRESOLVED: the first draft could not map router:router_topk \(log\), experts_ar:moe_experts \(log\)/.test(lp)
      && lp.includes('run-local CONTRACT_DIR/run_aliases.json, never knowledge/') && lp.includes('The re-draft mapped every one of them'),
    'architect note: what was unresolved, identify ran, the re-draft mapped them', lp.slice(lp.indexOf('TABLE UNRESOLVED'), lp.indexOf('TABLE UNRESOLVED') + 500));
    ok(Array.isArray(r.table_unresolved) && r.table_unresolved.length === 2 && r.identify && r.identify.ran === true
      && r.identify.redrafted === true && r.identify.remaining.length === 0 && r.draft.table_unresolved === undefined
      && r.draft_first && r.draft_first.table_unresolved.length === 2,
    'result: the first draft\'s table_unresolved, identify ran, nothing remains; draft is the re-draft', { tu: r.table_unresolved, id: r.identify });
    // still unresolved after the re-draft (and no framework_src: no --framework-src)
    const left = { ok: true, n_stages: 4, recipes: ['moe_routed'], table_unresolved: [tu[1]] };
    const b = build({ ...BASE, stop_after: 'contract' }, { agent: withId(left) });
    const rb = await b.run();
    const bp = b.trace.prompts['layer_architect:contract:moe_swa'];
    ok(bp.includes('Still unmapped: experts_ar:moe_experts (log)') && !bp.includes('mapped every one')
      && !unq(b.trace.prompts['contract_identify:moe_swa']).includes('--framework-src')
      && !unq(b.trace.prompts['contract_identify:moe_swa']).includes('MK_VLLM_SRC')
      && rb.identify.remaining.length === 1, 'remaining entries are named for the architect; no --framework-src without args.framework_src',
    bp.slice(bp.indexOf('TABLE UNRESOLVED'), bp.indexOf('TABLE UNRESOLVED') + 700));
    // the re-draft returned nothing usable: the first draft stays, the architect is told
    const c = build({ ...BASE, stop_after: 'contract' }, { agent: withId(null) });
    const rc = await c.run();
    const cp = c.trace.prompts['layer_architect:contract:moe_swa'];
    ok(cp.includes('the re-draft returned nothing usable') && cp.includes('may hold a mix of first-draft and partial re-draft files')
      && !cp.includes('files are kept') && rc.identify.redrafted === false && rc.draft.table_unresolved.length === 2,
      're-draft failed: the architect is told the files may be mixed and run_aliases.json is still read', rc.identify);
    // no table_unresolved, or a skipped (resumed) draft: no identify step, prompt as before
    const n = build({ ...BASE, stop_after: 'contract' }, { agent: roles() });
    const rn = await n.run();
    const sk = build({ ...BASE, stop_after: 'contract' }, { agent: roles({ 'contract_draft:': { ok: true, skipped: 'stages.json exists', table_unresolved: tu } }) });
    await sk.run();
    ok(!n.trace.labels.includes('contract_identify:moe_swa') && !sk.trace.labels.includes('contract_identify:moe_swa')
      && !n.trace.prompts['layer_architect:contract:moe_swa'].includes('TABLE UNRESOLVED') && rn.table_unresolved === undefined && rn.identify === undefined,
    'no table_unresolved / skipped draft: no identify, no note');
    ok(SRC.includes('version_mismatch: arrAny, table_unresolved: arrAny'), 'DRAFT_SCHEMA carries table_unresolved');
    const arole = fs.readFileSync(path.join(LAYER_DIR, 'roles', 'layer_architect.md'), 'utf8');
    ok(/\*\*Unmapped tables \(`table_unresolved`\)\.\*\*/.test(arole) && arole.includes('$CONTRACT_STAGE identify --task $LAYER_TASK_DIR --contract $CONTRACT_DIR')
      && arole.indexOf('**Unmapped tables') > arole.indexOf('Otherwise, before writing `stages.json`')
      && arole.indexOf('Otherwise, before writing `stages.json`') === arole.indexOf('cut the stage.\nOtherwise, before') + 'cut the stage.\n'.length
      && arole.includes('do not run identify or the draft again') && arole.includes('Only when you ran\nthe draft yourself (no `DRAFT_STATUS`)')
      && arole.includes('run-local `CONTRACT_DIR/run_aliases.json`') && arole.includes('Never\ncopy an alias into `knowledge/`'),
    'layer_architect.md: the table_unresolved / identify / run_aliases step after the Otherwise block (run-local, never knowledge/; not again under DRAFT_STATUS)');
  }
  {
    const fp = { ran: true, file: '/eval/contracts/moe_swa/fit_params.json', stages: { attn_in: { status: 'changed', changed: { segments: [16, 8] } } },
      consistent: true, warnings: [] };
    const fin = { ...roles()('contract_finish:'), fit_params: fp };
    const { run } = build({ ...BASE, stop_after: 'contract' }, { agent: roles({ 'contract_finish:': fin }) });
    const r = await run();
    ok(r.contract.fit_params && r.contract.fit_params.stages.attn_in.status === 'changed' && r.contract.fit_params.consistent === true,
      'finish fit_params recorded as contract.fit_params', r.contract.fit_params);
  }
  {
    let n = 0;
    const gate = (label) => (label.startsWith('stage_gate:moe_swa:o_proj_ar')
      ? { ok: false, problems: [`run: CORRECTNESS FAIL ${++n}`] } : { ok: true, speedup: 0.5 });
    const { run, trace } = build({ ...BASE, stage_refines: 0, fit_params: 'off' }, { agent: roles({ 'stage_gate:': gate }) });
    await run();
    const sp = trace.prompts['layer_architect:split:moe_swa:o_proj_ar'] || '';
    ok(sp.includes('- FIT_PARAMS: off\n') && sp.includes('- FIT_PARAMS_OUT: /eval/contracts/moe_swa/fit_params.json\n')
      && !sp.includes('FIT_PARAMS_HINTS'), 'the split gets FIT_PARAMS and FIT_PARAMS_OUT (no hints input when off)');
    let m = 0;
    const gate2 = (label) => (label.startsWith('stage_gate:moe_swa:o_proj_ar')
      ? { ok: false, problems: [`run: CORRECTNESS FAIL ${++m}`] } : { ok: true, speedup: 0.5 });
    const h = build({ ...BASE, stage_refines: 0, fit_params_hints: '/h/dir' }, { agent: roles({ 'stage_gate:': gate2 }) });
    await h.run();
    const hp = h.trace.prompts['layer_architect:split:moe_swa:o_proj_ar'] || '';
    ok(hp.includes('- FIT_PARAMS: auto\n') && hp.includes('- FIT_PARAMS_HINTS: /h/dir\n'), 'the split gets FIT_PARAMS_HINTS when set');
    ok(!hp.includes('AR_PROBE_JSON') && !sp.includes('AR_PROBE_JSON'), 'the split gets no AR_PROBE_JSON when off');
    let m2 = 0;
    const gate3 = (label) => (label.startsWith('stage_gate:moe_swa:o_proj_ar')
      ? { ok: false, problems: [`run: CORRECTNESS FAIL ${++m2}`] } : { ok: true, speedup: 0.5 });
    const pr = build({ ...BASE, stage_refines: 0, fit_params_ar_probe: '/p/a.json' }, { agent: roles({ 'stage_gate:': gate3 }) });
    await pr.run();
    ok((pr.trace.prompts['layer_architect:split:moe_swa:o_proj_ar'] || '').includes('- AR_PROBE_JSON: /p/a.json\n'),
      'the split gets AR_PROBE_JSON when set');
  }
  {
    const role = fs.readFileSync(path.join(LAYER_DIR, 'roles', 'layer_architect.md'), 'utf8');
    ok(role.includes('### 3a. fit-params') && role.includes('`FIT_PARAMS`') && role.includes('L.TemplateParams(_STAGES)')
      && role.includes('"fit fails: <what the template cannot express>"'),
    'layer_architect.md: binding rule (step 3), step 3a, FIT_PARAMS, fit fails');
    ok(role.indexOf('fit-params --task') > 0
      && role.indexOf('fit-params --task') < role.indexOf('calibrate --task $LAYER_TASK_DIR --contract $CONTRACT_DIR --write'),
    'fit-params is documented before the locking calibrate --write');
    ok(/never\s+widen\s+a\s+tol/i.test(role.slice(role.indexOf('### 3a'))), 'step 3a: an uncovered stage never widens a tol');
    const s3a = role.slice(role.indexOf('### 3a'), role.indexOf('### 4.'));
    ok(s3a.includes('`FIT_PARAMS=auto`') && s3a.includes('`FIT_PARAMS=all`') && s3a.includes('--all') && s3a.includes('skipped_refs_pass')
      && s3a.includes('FIT_PARAMS_HINTS') && s3a.includes('--hints'), 'step 3a: auto (check-refs first, failing stages only) / all (--all) / hints');
    ok(s3a.includes('--ar-probe $AR_PROBE_JSON') && !s3a.includes('$R/') && role.includes('`AR_PROBE_JSON`\n(only when the run sets it'),
      'step 3a / inputs: AR_PROBE_JSON (no scratch path)');
  }

  console.log('R) mode=requalify (docs/requalify.md)');
  {
    const RQ = { ...DEFAULT, mode: 'requalify', old_kernel_src: '/old/eval/layers/moe_swa_task/kernel_src',
      old_task_dir: '/old/eval/layers/moe_swa_task', old_contract: '/old/eval/contracts/moe_swa' };
    for (const [bad, why] of [
      [{ ...DEFAULT, mode: 'repair' }, 'args.mode must be author or requalify'],
      [{ ...DEFAULT, old_kernel_src: '/old/ks' }, 'only mode=requalify reads it'],
      [{ ...DEFAULT, old_task_dir: '/old/t', old_contract: '/old/c' }, 'only mode=requalify reads them'],
      [{ ...RQ, route: 'stages' }, 'needs route=direct'],
      [{ ...RQ, start_from: 'fuse' }, 'starts from the Contract'],
      [{ ...RQ, direct_fallback: 'stages' }, 'needs direct_fallback=none'],
      [{ ...RQ, route: 'direct', stage_ids: 'attn_in' }, 'stage_ids'],
      [{ ...RQ, direct_resume: 'true' }, 'direct_resume'],
      [{ ...RQ, old_kernel_src: '' }, 'needs args.old_kernel_src'],
      [{ ...RQ, old_task_dir: '' }, 'needs args.old_task_dir'],
      [{ ...RQ, old_kernel_src: 'old/ks' }, 'old_kernel_src must be an absolute path'],
      [{ ...RQ, old_contract: '/old/../c' }, "old_contract must not contain '..'"],
      [{ ...RQ, old_task_dir: TASK }, 'old_task_dir is args.task_dir'],
      [{ ...RQ, old_kernel_src: `${TASK}/kernel_src` }, 'lies inside args.task_dir'],
      [{ ...RQ, old_contract: '/eval/contracts/moe_swa' }, 'overlaps this eval dir\'s Contract dir'],
      [{ ...RQ, old_contract: '/eval/contracts/moe_swa/old' }, 'overlaps this eval dir\'s Contract dir'],
      [{ ...RQ, old_contract: '', old_task_dir: '/eval/layers/other_task' }, 'overlaps this eval dir\'s Contract dir'],
      [{ ...RQ, stop_after: 'optimize' }, 'mode=requalify has no Optimize'],
    ]) {
      const m = await throws(bad);
      ok(m.includes(why), `requalify args refused: ${why}`, m);
    }
    ok((await throws({ ...RQ, route: 'direct', old_contract: '' })) === '', 'requalify args accepted (old_contract optional)');

    const PRE = { ok: true, verdict: 'repair_needed', reasons: ['weight path w13|x is not in the new task'],
      framework: { same: false, diffs: [{ key: 'version', old: '0.32', new: '0.34' }] }, layout: { same: true, diffs: [] },
      weights: { missing: ['experts|w13_weight.storage.data'], renames: { 'experts|w13_weight.storage.data': ['experts|w13_weight_triton.storage.data'] } },
      bind: { same: true, diffs: [] }, probe: { present: false } };
    const SEED = { ok: true, workspace: '/eval/direct/moe_swa/workspace', seed_commit: 'abc123seed', old_tree_sha: 'oldsha',
      kept: ['mk_guard.json', 'mk_runtime'], overlaid: ['mk_adapter.py', 'mk_moe_swa.py'], removed: [], problems: [] };
    const PASS = { ok: true, problems: [], warnings: [], speedup: 1.6, launches_per_layer: 1, native_launches_per_layer: 79,
      kernel_src_sha: 'newsha', guard: { runtime: [{ leg: 'l1', rank: 0, admitted: true }] } };
    const FAIL = { ok: false, category: 'compile', feedback: ['category: compile', 'no layer tensor w13'], problems: ['L1: RuntimeError'] };
    const rqAgent = (rqOver, over) => {
      const base = roles(over);
      const t = Object.assign({ 'requalify_precheck:': PRE, 'requalify_contract:': { ok: true, copied: true, moved: ['ref_check.json'] },
        'requalify_seed:': SEED }, rqOver || {});
      return (label, p) => {
        const k = Object.keys(t).find(x => label.startsWith(x));
        if (k) return typeof t[k] === 'function' ? t[k](label, p) : t[k];
        return base(label);
      };
    };
    const gateBy = (m) => (label) => { const k = (label.match(/:fix(\d+)/) || [])[1] || '0'; return m[k]; };
    const rqRun = (extra, rqOver, over) => build({ ...RQ, ...extra }, { agent: rqAgent(rqOver, over) });

    // the seed passes: requalified, no author turn
    {
      const { run, trace } = rqRun({ stop_after: 'fuse' }, {}, { 'fuse_gate:': PASS, 'fuse_install:': { ok: true, kernel_src_sha: 'newsha', problems: [] } });
      const r = await run();
      const L = trace.labels;
      ok(r.status === 'requalified' && r.requalify.status === 'requalified' && r.mode === 'requalify', 'seed gate PASS -> requalified', [r.status, r.requalify]);
      ok(!L.some(l => l.startsWith('fusion_engineer:')), 'requalified: no fusion_engineer turn', L);
      const at = (x) => L.findIndex(l => l.startsWith(x));
      ok(at('task_info') < at('requalify_precheck:moe_swa') && at('requalify_precheck:moe_swa') < at('requalify_contract:moe_swa')
        && at('requalify_contract:moe_swa') < at('layer_architect:contract:moe_swa') && at('fuse_prepare:direct:moe_swa') < at('requalify_seed:moe_swa')
        && at('requalify_seed:moe_swa') < at('fuse_gate:direct:moe_swa') && at('fuse_gate:direct:moe_swa') < at('fuse_install:direct:moe_swa'),
      'order: precheck -> contract copy -> architect -> prepare -> seed -> gate -> install', L);
      ok(r.requalify.kernel_src_sha_old === 'oldsha' && r.requalify.kernel_src_sha_new === 'newsha' && r.requalify.seed.seed_commit === 'abc123seed'
        && r.requalify.gates.length === 1 && r.requalify.gates[0].ok === true && r.requalify.gates[0].guard_decisions === 1
        && r.requalify.precheck.verdict === 'repair_needed',
      'out.requalify: shas, seed, gates, precheck', r.requalify);
      const pc = unq(trace.prompts['requalify_precheck:moe_swa']);
      ok(/requalify\.py precheck --old-kernel-src '\/old\/eval\/layers\/moe_swa_task\/kernel_src' --old-task '\/old\/eval\/layers\/moe_swa_task' --new-task '\/eval\/layers\/moe_swa_task' --old-contract '\/old\/eval\/contracts\/moe_swa' --out '\/eval\/layer_author\/requalify\/precheck\.json'/.test(pc),
        'precheck command', pc.slice(pc.indexOf('python3'), pc.indexOf('python3') + 400));
      ok(/contract-copy --old-contract '\/old\/eval\/contracts\/moe_swa' --contract '\/eval\/contracts\/moe_swa'/.test(unq(trace.prompts['requalify_contract:moe_swa'])), 'contract-copy command');
      ok(/requalify\.py seed --new-task '\/eval\/layers\/moe_swa_task' --old-kernel-src '\/old\/eval\/layers\/moe_swa_task\/kernel_src' --workspace '\/eval\/direct\/moe_swa\/workspace'/.test(unq(trace.prompts['requalify_seed:moe_swa'])), 'seed command');
      const g = unq(trace.prompts['fuse_gate:direct:moe_swa']);
      ok(/env -u MK_ALLOW_FRAMEWORK_MISMATCH GPU_LOCK=/.test(g) && /check --task '\/eval\/layers\/moe_swa_task' --workspace '\/eval\/direct\/moe_swa\/workspace' --phase direct --contract '\/eval\/contracts\/moe_swa'/.test(g)
        && !/MK_ALLOW_FRAMEWORK_MISMATCH=/.test(g), 'the seed gate: the existing direct gate, MK_ALLOW_FRAMEWORK_MISMATCH unset, never set', g.slice(0, 200));
      ok(!/--fresh-contract/.test(unq(trace.prompts['freeze_loader:collect'])), 'requalify: collect keeps an existing Contract (no --fresh-contract by default)');
      const ap = trace.prompts['layer_architect:contract:moe_swa'];
      ok(ap.includes('REQUALIFY_PRECHECK: /eval/layer_author/requalify/precheck.json') && ap.includes('w13_weight_triton')
        && ap.includes('OLD_CONTRACT: /old/eval/contracts/moe_swa') && /never widen a tol/.test(ap), 'the architect gets the precheck and the renames');
      ok(!Object.values(trace.prompts).some(p => /MK_ALLOW_FRAMEWORK_MISMATCH=1/.test(p)), 'no prompt sets MK_ALLOW_FRAMEWORK_MISMATCH');
    }
    {
      const { run, trace } = rqRun({}, {}, { 'fuse_gate:': PASS });
      const r = await run();
      ok(r.status === 'requalified' && optLanes(trace).length === 0 && r.optimize.status === 'skipped'
        && trace.labels.includes('handback_check:moe_swa') && r.handback.status === 'ok', 'full run: no Optimize, handback, status requalified', [r.status, r.optimize]);
      const hb = await rqRun({}, {}, { 'fuse_gate:': PASS, 'handback_check:': { ok: false, problems: ['init failed'] } }).run();
      ok(hb.status === 'handback_failed' && hb.requalify.status === 'requalify_failed' && hb.requalify.category === 'handback'
        && hb.requalify.gated_status === 'requalified', 'a failing handback: handback_failed, requalify_failed (handback), gated_status kept', [hb.status, hb.requalify]);
    }
    // the seed fails, a repair turn fixes it: repaired
    {
      const { run, trace } = rqRun({ stop_after: 'fuse', direct_fixes: 2 }, {}, { 'fuse_gate:': gateBy({ 0: FAIL, 1: PASS }) });
      const r = await run();
      const fe = trace.labels.filter(l => l.startsWith('fusion_engineer:'));
      ok(r.status === 'repaired' && r.requalify.status === 'repaired' && r.requalify.fix_rounds === 1 && fe.join() === 'fusion_engineer:direct:moe_swa:fix1',
        'seed FAIL then one repair turn PASS -> repaired', [r.status, fe]);
      const fp = trace.prompts['fusion_engineer:direct:moe_swa:fix1'];
      ok(fp.includes('PHASE=direct') && fp.includes('REQUALIFY:') && fp.includes('abc123seed') && fp.includes('w13_weight_triton')
        && fp.includes('GATE_FEEDBACK') && fp.includes('REQUALIFY_PRECHECK: /eval/layer_author/requalify/precheck.json')
        && /Do not rewrite it from scratch/.test(fp), 'the repair turn: REQUALIFY inputs, seed commit, renames, gate feedback');
      ok(r.requalify.gates.map(g => g.ok).join() === 'false,true' && r.requalify.gates[0].category === 'compile', 'gates recorded', r.requalify.gates);
      ok(!trace.labels.some(l => l.startsWith('fuse_keep:')), 'requalify: no speed refines', trace.labels);
    }
    // category contract in mode=requalify: every repair turn is gated, kernel_src is never hashed to skip a gate
    {
      const CON = { ok: false, category: 'contract', kernel_src_sha: 'k1', feedback: ['category: contract'], problems: ['probe: reference raised'] };
      const { run, trace } = rqRun({ stop_after: 'fuse', direct_fixes: 2 }, { 'fuse_tree:': { ok: true, kernel_src_sha: 'k1', problems: [] } },
        { 'fuse_gate:': CON });
      const r = await run();
      ok(r.status === 'requalify_failed' && r.contract_problem === undefined && r.requalify.fix_rounds === 2
        && trace.labels.filter(l => l.startsWith('fuse_gate:')).length === 3 && !trace.labels.some(l => l.startsWith('fuse_tree:')),
      'requalify + category contract + unchanged kernel: all repair turns gated (no contract short-cut)', [r.status, trace.labels]);
    }
    // mode=requalify (no direct_resume): a repair turn that times out ends as before, its workspace is not read
    {
      const hang = (l) => (l.endsWith(':fix1') ? HANG() : { fused: true, correctness: 'pass' });
      const { run, trace } = rqRun({ stop_after: 'fuse', direct_fixes: 2 }, {},
        { 'fuse_gate:': FAIL, 'fusion_engineer:direct': hang, 'timeout_tree:': { ok: true, commits: 3, kernel_changed: true, head: 'h', subject: 's', dirty: [], problems: [] } });
      const r = await fastGuard(run);
      ok(r.status === 'requalify_failed' && r.reason === 'fusion_engineer PHASE=direct: returned nothing'
        && !trace.labels.some(l => l.startsWith('timeout_tree:')) && r.direct.author_timeout === undefined,
      'requalify: a timed-out repair turn keeps the old reason, no workspace read', [r.status, r.reason]);
    }
    // every round fails: requalify_failed with the gate category
    {
      const fails = { 0: FAIL, 1: FAIL, 2: { ok: false, category: 'error_accumulation', feedback: ['category: error_accumulation'], problems: ['L1 chain error'] } };
      const { run, trace } = rqRun({ stop_after: 'fuse', direct_fixes: 2 }, {}, { 'fuse_gate:': gateBy(fails) });
      const r = await run();
      ok(r.status === 'requalify_failed' && r.requalify.category === 'error_accumulation' && r.requalify.fix_rounds === 2
        && !trace.labels.some(l => l.startsWith('fuse_install:')), 'all rounds fail -> requalify_failed with the last gate category', [r.status, r.requalify.category]);
      const nv = await rqRun({ stop_after: 'fuse', direct_fixes: 2, gate_lock_retries: 0 }, {},
        { 'fuse_gate:': { ok: false, no_verdict: true, problems: ['no_verdict: lock'] } }).run();
      ok(nv.status === 'requalify_failed' && nv.no_verdict === true && nv.requalify.category === 'no_verdict', 'no verdict -> requalify_failed (no_verdict)', nv.requalify);
    }
    // engagement proof: a PASS whose guard.runtime refused a call is not a pass
    {
      const refusedPass = { ...PASS, guard: { runtime: [{ leg: 'census', rank: 0, admitted: false, problems: ['installed vllm 0.34, built for 0.32'] },
        { leg: 'l1', rank: 1, admitted: true }] } };
      const { run, trace } = rqRun({ stop_after: 'fuse', direct_fixes: 0 }, {}, { 'fuse_gate:': refusedPass });
      const r = await run();
      ok(r.status === 'requalify_failed' && r.requalify.category === 'guard_refused' && r.requalify.gates[0].guard_refused === 1
        && !trace.labels.some(l => l.startsWith('fuse_install:')), 'PASS with guard admitted:false -> refused, nothing installed', [r.status, r.requalify]);
      const b = rqRun({ stop_after: 'fuse', direct_fixes: 1 }, {}, { 'fuse_gate:': gateBy({ 0: refusedPass, 1: PASS }) });
      const r2 = await b.run();
      ok(r2.status === 'repaired' && /guard_refused/.test(b.trace.prompts['fusion_engineer:direct:moe_swa:fix1']), 'a guard refusal goes to a repair turn as gate feedback', r2.status);
      const authorRefused = await build({ ...DEFAULT, stop_after: 'fuse' }, { agent: roles({ 'fuse_gate:': refusedPass }) }).run();
      ok(authorRefused.status === 'stopped_after_fuse', 'author mode: the gate verdict alone (no engagement check)', authorRefused.status);
    }
    // precheck / contract copy / seed failures
    {
      const ref = rqRun({}, { 'requalify_precheck:': { ok: true, verdict: 'refuse', reasons: ['layer_class changed'] } });
      const r = await ref.run();
      ok(r.status === 'requalify_failed' && r.requalify.category === 'precheck' && !ref.trace.labels.some(l => l.startsWith('layer_architect:')),
        'precheck refuse -> requalify_failed (precheck), no Contract', r.requalify);
      const miss = await rqRun({}, { 'requalify_precheck:': { ok: false, problems: ['old kernel_src /old/ks is not a directory'] } }).run();
      ok(miss.status === 'requalify_failed' && /not a directory/.test(miss.reason), 'precheck ok:false (missing path) -> requalify_failed', miss.reason);
      const none = await rqRun({}, { 'requalify_precheck:': null }).run();
      ok(none.status === 'requalify_failed' && none.requalify.category === 'precheck', 'precheck returned nothing -> requalify_failed');
      const cc = rqRun({}, { 'requalify_contract:': { ok: false, problems: ['stages.json missing'] } });
      const r2 = await cc.run();
      ok(r2.status === 'requalify_failed' && r2.requalify.category === 'contract' && !cc.trace.labels.some(l => l.startsWith('layer_architect:')),
        'contract-copy failure -> requalify_failed (contract)', r2.requalify);
      const fin = await rqRun({}, {}, { 'contract_finish:': { ok: false, problems: ['check-refs did not pass'] } }).run();
      ok(fin.status === 'requalify_failed' && fin.requalify.category === 'contract' && /check-refs/.test(fin.reason), 'Contract finish FAIL -> requalify_failed (contract)', fin.reason);
      const sd = rqRun({}, { 'requalify_seed:': { ok: false, problems: ['workspace missing'] } });
      const r3 = await sd.run();
      ok(r3.status === 'requalify_failed' && r3.requalify.category === 'seed' && !sd.trace.labels.some(l => l.startsWith('fuse_gate:')),
        'seed failure -> requalify_failed (seed), no gate', r3.requalify);
      const sc = await rqRun({ stop_after: 'contract' }).run();
      ok(sc.status === 'stopped_after_contract' && sc.requalify.status === 'stopped_after_contract', 'stop_after=contract', sc.status);
    }
    // review fixes: failure categories, a kept Contract, the seed's KV layout diff
    {
      const pf = rqRun({ stop_after: 'fuse' }, {}, { 'fuse_prepare:direct': { ok: false, problems: ['prepare: contract missing'] } });
      const r = await pf.run();
      ok(r.status === 'requalify_failed' && r.requalify.category === 'prepare' && !pf.trace.labels.some(l => l.startsWith('requalify_seed:')),
        'prepare --direct failure -> requalify_failed (prepare)', r.requalify);
      for (const turn of [null, { fused: false, correctness: 'fail', notes: 'gave up' }]) {
        const ag = await rqRun({ stop_after: 'fuse', direct_fixes: 2 }, {}, { 'fuse_gate:': FAIL, 'fusion_engineer:direct': turn }).run();
        ok(ag.status === 'requalify_failed' && ag.requalify.category === 'agent' && ag.requalify.last_gate_category === 'compile',
          `repair turn ${turn ? 'fused:false' : 'null'} -> requalify_failed (agent), last gate category kept`, ag.requalify);
      }
      const kept = rqRun({ stop_after: 'contract' }, { 'requalify_contract:': { ok: true, copied: false, kept: true,
        skipped: '/eval/contracts/moe_swa/stages.json exists with the old Contract\'s stage ids' } });
      await kept.run();
      const kp = kept.trace.prompts['layer_architect:contract:moe_swa'];
      ok(kp.includes('KEPT Contract') && !kp.includes('copied from OLD_CONTRACT'), 'a kept Contract is named as kept, not as the copy', kp.slice(0, 200));
      const copied = rqRun({ stop_after: 'contract' });
      await copied.run();
      ok(copied.trace.prompts['layer_architect:contract:moe_swa'].includes('copied from OLD_CONTRACT'), 'a copied Contract is named as the copy');
      const kvSeed = { ...SEED, kv_layout: { old_present: true, same: false, diffs: [{ key: 'kv_strides.page', old: 192, new: 256 }] },
        warnings: ['kv_layout: the Contract\'s KV layout moved since the old kernel was built (kv_strides.page 192 -> 256)'] };
      const kv = rqRun({ stop_after: 'fuse', direct_fixes: 1 }, { 'requalify_seed:': kvSeed }, { 'fuse_gate:': gateBy({ 0: FAIL, 1: PASS }) });
      const rk = await kv.run();
      const kfp = kv.trace.prompts['fusion_engineer:direct:moe_swa:fix1'];
      ok(rk.status === 'repaired' && rk.requalify.seed.kv_layout.same === false && /kv_layout_diffs/.test(kfp) && kfp.includes('kv_strides.page'),
        'the seed\'s KV layout diff reaches out.requalify.seed and the repair turn', rk.requalify.seed);
    }
    // W6: framework numerics -> the repair follows the new native numerics; no match -> regenerate from scratch
    {
      const VAL = { ok: false, category: 'handoff_race', feedback: ['category: handoff_race', 'evidence: l1 kv_write swa_cache fresh97'],
        problems: ['l1: the layer kernel is not correct'], guard: { runtime: [{ leg: 'l1', rank: 0, admitted: true }] } };
      const EV = (r) => `/eval/direct/moe_swa/requalify_numerics/round${r}.json`;
      const CL = (fc, extra) => (label) => ({ ok: true, gate_class: 'numerics_suspect', agent_class: fc === 'numerics_suspect' ? null : 'numerics',
        failure_class: fc, recommendation: fc === 'numerics' ? 'regenerate from scratch' : null,
        evidence: { ok: fc === 'numerics', verdict: fc === 'numerics' ? 'not_matched' : null, problems: fc === 'numerics' ? [] : ['no evidence file'] },
        reasons: [`stub ${label}`], ...(extra || {}) });
      const numTurn = { fused: false, correctness: 'fail: kv_write fresh97', failure_class: 'numerics', notes: 'no candidate matched' };
      // d_r1 shape: seed compile (weights) -> fix1 value mismatch -> fix2 still -> requalify_failed + regenerate
      {
        const b = rqRun({ stop_after: 'fuse', direct_fixes: 2 }, { 'requalify_classify:': CL('numerics') },
          { 'fuse_gate:': gateBy({ 0: FAIL, 1: VAL, 2: VAL }), 'fusion_engineer:direct': { fused: true, correctness: 'pass', failure_class: 'numerics', numerics_evidence: EV(1) } });
        const r = await b.run();
        const L = b.trace.labels;
        ok(r.status === 'requalify_failed' && r.requalify.category === 'handoff_race' && r.requalify.fix_rounds === 2
          && r.requalify.failure_class === 'numerics' && r.requalify.recommendation === 'regenerate from scratch',
        'W6: value mismatch left after every turn, classified numerics -> requalify_failed + regenerate from scratch', r.requalify);
        ok(/regenerate from scratch/.test(r.reason) && /round1\.json/.test(r.reason) && /round2\.json/.test(r.reason),
          'W6: the reason carries the recommendation and the evidence', r.reason);
        ok(JSON.stringify(r.requalify.numerics_evidence) === JSON.stringify([EV(1), EV(2)]) && r.requalify.numerics_rounds.length === 2
          && r.requalify.gates.map(g => g.failure_class || '-').join() === '-,numerics,numerics',
        'W6: numerics_rounds / evidence / per-gate failure_class recorded (none for the compile gate)', [r.requalify.numerics_rounds, r.requalify.gates]);
        ok(!L.includes('requalify_classify:moe_swa:r0') && L.includes('requalify_classify:moe_swa:r1') && L.includes('requalify_classify:moe_swa:r2'),
          'W6: classify runs only after the value-mismatch gates', L.filter(l => l.startsWith('requalify_classify')));
        const c1 = unq(b.trace.prompts['requalify_classify:moe_swa:r1']);
        ok(/requalify\.py classify --gate '\/eval\/direct\/moe_swa\/gate_r1\.json' --evidence '\/eval\/direct\/moe_swa\/requalify_numerics\/round1\.json' --agent-class 'numerics' --out '\/eval\/direct\/moe_swa\/requalify_numerics\/classify_r1\.json'/.test(c1),
          'W6: classify command (gate, round evidence, the turn class)', c1.slice(c1.indexOf('python3'), c1.indexOf('python3') + 400));
        const f1 = b.trace.prompts['fusion_engineer:direct:moe_swa:fix1'];
        const f2 = b.trace.prompts['fusion_engineer:direct:moe_swa:fix2'];
        ok(f1.includes(`NUMERICS_EVIDENCE: ${EV(1)}`) && !f1.includes('PREVIOUS_NUMERICS_EVIDENCE') && !f1.includes('REQUALIFY numerics')
          && !f1.includes('- REQUALIFY_FAILURE_CLASS:') && /a diagnosis alone is not a repair/.test(f1) && f1.includes('framework_src'),
        'W6: fix1 (after a compile gate): evidence path, the numerics rule in the intro, no numerics note');
        ok(f2.includes(`NUMERICS_EVIDENCE: ${EV(2)}`) && f2.includes(`PREVIOUS_NUMERICS_EVIDENCE: ${EV(1)}`) && f2.includes('- REQUALIFY_FAILURE_CLASS:')
          && f2.includes('REQUALIFY numerics') && /repair is the KERNEL/.test(f2) && /never a tolerance/.test(f2),
        'W6: fix2 (after a numerics gate): the classification, both evidence paths, the KERNEL repair note');
        ok(!Object.values(b.trace.prompts).some(p => /widen|loosen the tol|direct_fixes: 3/.test(p.slice(p.indexOf('REQUALIFY numerics')))),
          'W6: no prompt offers a tolerance / budget change');
      }
      // review fixes: a fused:true turn with evidence and NO failure_class, last gate a value failure -> the evidence
      // goes to classify (no --agent-class), classified numerics -> requalify_failed + regenerate; feedback order
      {
        const b = rqRun({ stop_after: 'fuse', direct_fixes: 1 }, { 'requalify_classify:': (l) => (l.endsWith(':r1')
          ? { ...CL('numerics')(l), agent_class: null } : CL('numerics_suspect')(l)) },
          { 'fuse_gate:': VAL, 'fusion_engineer:direct': { fused: true, correctness: 'pass', numerics_evidence: EV(1) } });
        const r = await b.run();
        const c1 = unq(b.trace.prompts['requalify_classify:moe_swa:r1']);
        ok(/--evidence '\/eval\/direct\/moe_swa\/requalify_numerics\/round1\.json'/.test(c1) && !/--agent-class/.test(c1),
          'review: fused:true + evidence, empty class: classify gets the evidence, no agent class', c1.slice(c1.indexOf('python3'), c1.indexOf('python3') + 300));
        ok(r.status === 'requalify_failed' && r.requalify.category === 'handoff_race' && r.requalify.failure_class === 'numerics'
          && r.requalify.recommendation === 'regenerate from scratch' && r.requalify.numerics_evidence.includes(EV(1)),
        'review: fused:true + valid evidence + last gate fails -> requalify_failed + regenerate from scratch', r.requalify);
        const f1 = b.trace.prompts['fusion_engineer:direct:moe_swa:fix1'];
        const iCat = f1.indexOf('category: handoff_race'); const iNote = f1.indexOf('REQUALIFY numerics');
        ok(iCat >= 0 && iNote > iCat, 'review: a numerics_suspect note follows the gate\'s own feedback (category first)', [iCat, iNote]);
        const b2 = rqRun({ stop_after: 'fuse', direct_fixes: 1 }, { 'requalify_classify:': CL('numerics') }, { 'fuse_gate:': VAL });
        await b2.run();
        const g1 = b2.trace.prompts['fusion_engineer:direct:moe_swa:fix1'];
        ok(g1.indexOf('REQUALIFY numerics') >= 0 && g1.indexOf('REQUALIFY numerics') < g1.indexOf('category: handoff_race'),
          'review: a numerics note leads the feedback');
      }
      // a turn that returns fused:false + numerics with rounds left -> the next turn repairs; a PASS -> repaired
      {
        const turns = { 1: numTurn, 2: { fused: true, correctness: 'pass', failure_class: 'numerics', numerics_evidence: EV(2) } };
        const b = rqRun({ stop_after: 'fuse', direct_fixes: 2 },
          { 'requalify_classify:': (l) => (l.endsWith(':agent') ? CL('numerics_unproven')(l) : CL('numerics_suspect')(l)) },
          { 'fuse_gate:': gateBy({ 0: VAL, 1: VAL, 2: PASS }), 'fusion_engineer:direct': (l) => turns[(l.match(/:fix(\d+)/) || [])[1]] });
        const r = await b.run();
        const L = b.trace.labels;
        ok(r.status === 'repaired' && r.requalify.fix_rounds === 2 && r.requalify.numerics_repair === true
          && L.filter(l => l.startsWith('fusion_engineer:')).join() === 'fusion_engineer:direct:moe_swa:fix1,fusion_engineer:direct:moe_swa:fix2'
          && L.includes('requalify_classify:moe_swa:r0') && L.includes('requalify_classify:moe_swa:r1:agent'),
        'W6: fused:false + numerics with a turn left -> next turn (budget unchanged) -> gate PASS -> repaired', [r.status, L]);
        // after the first d_r1-copy GPU run: the claimed turn's kernel is gated (official gate_r1) and classified on
        // THAT gate, never on the gate before the turn
        ok(L.some(l => /fuse_gate:direct:moe_swa:fix1/.test(l)) && r.requalify.gates.length === 3
          && r.requalify.gates[1].path === '/eval/direct/moe_swa/gate_r1.json',
          'W6: the fused:false numerics turn IS gated (gate_r1) before it is classified', r.requalify.gates);
        const c1 = unq(b.trace.prompts['requalify_classify:moe_swa:r1:agent']);
        ok(/--gate '\/eval\/direct\/moe_swa\/gate_r1\.json'/.test(c1) && /--agent-class 'numerics'/.test(c1),
          'W6: the claim is classified against the repaired kernel\'s gate (gate_r1)', c1.slice(c1.indexOf('python3'), c1.indexOf('python3') + 300));
        const f2 = b.trace.prompts['fusion_engineer:direct:moe_swa:fix2'];
        ok(/no valid evidence/.test(f2) && /returned fused:false/.test(f2) && f2.includes(`PREVIOUS_NUMERICS_EVIDENCE: ${EV(1)}`),
          'W6: the next turn hears its numerics claim had no evidence');
        ok(r.requalify.numerics_rounds.map(x => x.failure_class).join() === 'numerics_suspect,numerics_unproven', 'W6: rounds recorded', r.requalify.numerics_rounds);
      }
      // fused:false + numerics on the last turn: ends (agent) with the recommendation when classified numerics
      {
        const b = rqRun({ stop_after: 'fuse', direct_fixes: 1 }, { 'requalify_classify:': CL('numerics') },
          { 'fuse_gate:': VAL, 'fusion_engineer:direct': numTurn });
        const r = await b.run();
        ok(r.status === 'requalify_failed' && r.requalify.category === 'handoff_race' && r.requalify.gates.length === 2
          && r.requalify.recommendation === 'regenerate from scratch' && r.requalify.failure_class === 'numerics'
          && r.requalify.numerics_evidence.includes(EV(1)), 'W6: last turn fused:false numerics -> its kernel gated (value mismatch) -> requalify_failed + regenerate', r.requalify);
        const u = await rqRun({ stop_after: 'fuse', direct_fixes: 1 }, { 'requalify_classify:': CL('numerics_unproven') },
          { 'fuse_gate:': VAL, 'fusion_engineer:direct': numTurn }).run();
        ok(u.status === 'requalify_failed' && u.requalify.category === 'handoff_race' && u.requalify.failure_class === 'numerics_unproven'
          && u.requalify.recommendation === undefined, 'W6: an unproven numerics claim ends without the recommendation', u.requalify);
        // the claimed turn's own gate passes: a PASS through the unchanged gate is a repair, whatever the turn said
        const p = await rqRun({ stop_after: 'fuse', direct_fixes: 1 }, { 'requalify_classify:': CL('numerics') },
          { 'fuse_gate:': gateBy({ 0: VAL, 1: PASS }), 'fusion_engineer:direct': numTurn }).run();
        ok(p.status === 'repaired', 'W6: a fused:false numerics turn whose official gate passes -> repaired', p.requalify);
      }
      // a numerics claim never overrides a structural gate class: old flow (ends agent, no extra turn)
      {
        const b = rqRun({ stop_after: 'fuse', direct_fixes: 2 },
          { 'requalify_classify:': { ok: true, gate_class: 'weights', agent_class: 'numerics', failure_class: 'weights', recommendation: null, reasons: [] } },
          { 'fuse_gate:': FAIL, 'fusion_engineer:direct': numTurn });
        const r = await b.run();
        ok(r.status === 'requalify_failed' && r.requalify.category === 'compile'
          && r.requalify.failure_class === 'weights' && r.requalify.recommendation === undefined
          && b.trace.labels.filter(l => l.startsWith('fusion_engineer:')).length === 2
          && b.trace.labels.filter(l => l.startsWith('fuse_gate:')).length === 3,
        'W6: numerics claims whose repaired kernels still fail compile (weights) -> every claim gated, structural class kept, no recommendation', r.requalify);
      }
      // review fixes (final review): a turn that gives up after a numerics-classified gate keeps the recommendation;
      // a 'numerics ...' class wording reaches classify as the exact word
      {
        const g = await rqRun({ stop_after: 'fuse', direct_fixes: 2 }, { 'requalify_classify:': CL('numerics') },
          { 'fuse_gate:': VAL, 'fusion_engineer:direct': (l) => (/:fix1/.test(l) ? { fused: true, correctness: 'pass' } : null) }).run();
        ok(g.status === 'requalify_failed' && g.requalify.category === 'agent' && g.requalify.failure_class === 'numerics'
          && g.requalify.recommendation === 'regenerate from scratch',
          'review: a give-up turn after a numerics-classified gate -> requalify_failed (agent) + regenerate', g.requalify);
        const b = rqRun({ stop_after: 'fuse', direct_fixes: 1 }, { 'requalify_classify:': CL('numerics') },
          { 'fuse_gate:': VAL, 'fusion_engineer:direct': { ...numTurn, failure_class: 'numerics (split-K mix order)' } });
        await b.run();
        const ca = unq(b.trace.prompts['requalify_classify:moe_swa:r1:agent'] || '');
        ok(/--agent-class 'numerics' /.test(ca), 'review: a numerics class wording is passed to classify as the exact word', ca.slice(ca.indexOf('python3'), ca.indexOf('python3') + 300));
      }
      // the classifier returns nothing: the gate category alone
      {
        const s = await rqRun({ stop_after: 'fuse', direct_fixes: 0 }, {}, { 'fuse_gate:': VAL }).run();
        ok(s.status === 'requalify_failed' && s.requalify.category === 'handoff_race' && s.requalify.failure_class === 'numerics_suspect'
          && s.requalify.recommendation === undefined && s.requalify.classification.source === 'fallback', 'W6: fallback handoff_race -> numerics_suspect, no recommendation', s.requalify);
        const e = await rqRun({ stop_after: 'fuse', direct_fixes: 0 }, {}, { 'fuse_gate:': { ...VAL, category: 'error_accumulation' } }).run();
        ok(e.requalify.category === 'error_accumulation' && e.requalify.failure_class === 'numerics' && e.requalify.recommendation === 'regenerate from scratch',
          'W6: fallback error_accumulation -> numerics + regenerate', e.requalify);
      }
      // old behaviour where the failure is not numerics: no classify step, no new fields
      {
        const fails = { 0: FAIL, 1: FAIL, 2: FAIL };
        const b = rqRun({ stop_after: 'fuse', direct_fixes: 2 }, {}, { 'fuse_gate:': gateBy(fails) });
        const r = await b.run();
        ok(r.status === 'requalify_failed' && r.requalify.category === 'compile' && !b.trace.labels.some(l => l.startsWith('requalify_classify'))
          && r.requalify.failure_class === undefined && r.requalify.recommendation === undefined && r.requalify.numerics_rounds.length === 0
          && r.requalify.gates.every(g => !('failure_class' in g))
          && !/REQUALIFY numerics/.test(b.trace.prompts['fusion_engineer:direct:moe_swa:fix2']), 'W6: compile failures: the old flow, no classify, no new fields', r.requalify);
        const ag = rqRun({ stop_after: 'fuse', direct_fixes: 2 }, {}, { 'fuse_gate:': VAL, 'fusion_engineer:direct': { fused: false, correctness: 'fail', notes: 'gave up' } });
        const ra = await ag.run();
        ok(ra.requalify.category === 'agent' && ag.trace.labels.filter(l => l.startsWith('fusion_engineer:')).length === 1
          && !ag.trace.labels.some(l => l.endsWith(':agent')) && ra.requalify.recommendation === undefined,
        'W6: fused:false without a numerics class still ends the run on that turn', ra.requalify);
        const hb = rqRun({}, {}, { 'fuse_gate:': gateBy({ 0: FAIL, 1: PASS }) });
        const rh = await hb.run();
        ok(rh.status === 'repaired' && rh.requalify.numerics_repair === undefined, 'W6: a non-numerics repair is not a numerics repair', rh.requalify);
        ok(/regenerate from scratch/.test(hb.trace.prompts['reporter:report']) && /numerics_evidence/.test(hb.trace.prompts['reporter:report']),
          'W6: the requalify reporter is told to quote the recommendation and evidence');
      }
      // author mode: a value-mismatch gate classifies nothing and the reporter has no requalify text
      {
        const a = build({ ...DEFAULT, direct_fixes: 1 }, { agent: roles({ 'fuse_gate:': VAL }) });
        await a.run();
        ok(!a.trace.labels.some(l => l.startsWith('requalify_')) && !/regenerate from scratch/.test(a.trace.prompts['reporter:report'] || '')
          && !/NUMERICS_EVIDENCE/.test(a.trace.prompts['fusion_engineer:direct:moe_swa:fix1'] || ''), 'W6: author mode untouched', a.trace.labels);
      }
      {
        const role = fs.readFileSync(path.join(LAYER_DIR, 'roles', 'fusion_engineer.md'), 'utf8');
        const sec = role.slice(role.indexOf('#### Framework numerics changed'));
        ok(role.includes('#### Framework numerics changed') && sec.includes('mk.requalify_numerics/1') && /regenerate from scratch/.test(sec)
          && /bit for bit/.test(sec) && /never a tolerance, band,\s+budget/.test(sec) && /`failure_class`/.test(role)
          && /Once you wrote `NUMERICS_EVIDENCE`, return `failure_class: "numerics"`/.test(sec)
          && /do not\s+rewrite it from scratch unless the gate category says the old design cannot pass/.test(role),
        'fusion_engineer.md: the W6 numerics repair text');
        const doc = fs.readFileSync(path.join(LAYER_DIR, 'docs', 'requalify.md'), 'utf8');
        ok(doc.includes('## Framework numerics (W6)') && doc.includes('requalify.py classify') && /"regenerate from scratch"/.test(doc), 'docs/requalify.md: the W6 section');
      }
    }
    // author mode is untouched
    {
      const { run, trace } = build({ ...DEFAULT, stop_after: 'fuse' }, { agent: roles() });
      const r = await run();
      ok(r.status === 'stopped_after_fuse' && r.requalify === undefined && !trace.labels.some(l => l.startsWith('requalify_'))
        && !/env -u MK_ALLOW_FRAMEWORK_MISMATCH/.test(trace.prompts['fuse_gate:direct:moe_swa'])
        && !trace.prompts['layer_architect:contract:moe_swa'].includes('REQUALIFY')
        && /--fresh-contract/.test(unq(trace.prompts['freeze_loader:collect'])), 'author mode: no requalify step, input or env', trace.labels);
    }
    {
      const role = fs.readFileSync(path.join(LAYER_DIR, 'roles', 'fusion_engineer.md'), 'utf8');
      const arch = fs.readFileSync(path.join(LAYER_DIR, 'roles', 'layer_architect.md'), 'utf8');
      ok(/### Requalify/.test(role) && /seed commit/.test(role), 'fusion_engineer.md: the Requalify paragraph');
      ok(/### Requalify/.test(arch) && /never\s+widen\s+a\s+tol/i.test(arch.slice(arch.indexOf('### Requalify'))), 'layer_architect.md: the Requalify paragraph');
    }
  }

  console.log('N) nested=true (mode=layer, DESIGN_nested_layer.md §2.1): direct only, no Optimize, never workflow()');
  {
    const NST = { ...DEFAULT, nested: true };
    // every forbidden combination is refused with a nested-specific message
    for (const [extra, why] of [
      [{ route: 'stages' }, 'only route=direct'],
      [{ route: ' Stages ' }, 'only route=direct'],
      [{ direct_fallback: 'stages' }, 'only direct_fallback=none'],
      [{ budget: 2 }, 'a nested run has no Optimize'],
      [{ budget: '8' }, 'a nested run has no Optimize'],
      [{ start_from: 'stageauthor' }, 'args.start_from=stageauthor with nested=true'],
      [{ start_from: 'optimize' }, 'args.start_from=optimize with nested=true'],
      [{ stop_after: 'stageauthor' }, 'args.stop_after=stageauthor with nested=true'],
      [{ stop_after: 'optimize' }, 'args.stop_after=optimize with nested=true'],
      [{ route: 'stages', stop_after: 'stageauthor' }, 'with nested=true'],
      [{ stage_ids: 'attn_in' }, 'a nested run has no StageAuthor'],
      [{ stage_ids: ['attn_in'] }, 'a nested run has no StageAuthor'],
      [{ nested: 'true', budget: 1 }, 'a nested run has no Optimize'],
    ]) {
      const m = await throws({ ...NST, ...extra });
      ok(m.includes(why), `nested refuses ${JSON.stringify(extra)}`, m);
    }
    // what a nested run keeps
    for (const extra of [{}, { budget: 0 }, { budget: '0' }, { budget: '' }, { route: 'direct' }, { route: 'DIRECT' },
      { direct_fallback: 'none' }, { stage_ids: '' }, { stage_ids: [] }, { start_from: 'contract', stop_after: 'contract' },
      { start_from: 'fuse' }, { stop_after: 'fuse' }, { direct_speed_refines: 1, direct_speed_target: 1.2, direct_speed_minutes: 30 },
      { direct_fixes: 1, fit_params: 'off' }]) {
      ok((await throws({ ...NST, ...extra })) === '', `nested accepts ${JSON.stringify(extra)}`);
    }
    // not nested: nested=false / 'false' / absent are the top-level script (Optimize runs at budget 8)
    for (const nv of [false, 'false', '0', undefined]) {
      const a = { ...DEFAULT };
      if (nv !== undefined) a.nested = nv;
      const { run, trace } = build(a, { agent: roles() });
      const r = await run();
      ok(r.status === 'delivered' && !('nested' in r) && optLanes(trace).length === 1 && optLanes(trace)[0].args.budget === 8,
        `nested=${JSON.stringify(nv)}: the top-level run (Optimize lane, budget 8, no nested field)`, [r.status, r.nested, trace.lanes.length]);
    }
    ok((await throws({ ...DEFAULT, nested: false, route: 'stages', stop_after: 'stageauthor', stage_ids: 'attn_in' })) === '',
      'not nested: route=stages + stage_ids still accepted');

    // a full nested run: workflow() never called, delivered, nested: true, optimize skipped (budget-0 shape)
    const lt = { llm_stats: 'true' };
    const n = build({ ...NST, ...lt }, { agent: roles(), lane: () => { throw new Error('workflow() called in a nested run'); } });
    const rn = await n.run();
    ok(n.trace.lanes.length === 0, 'nested: workflow() is never called', n.trace.lanes);
    ok(rn.status === 'delivered' && rn.validation_status === 'delivered' && rn.nested === true && rn.route === 'direct',
      'nested: delivered, nested: true, route direct', [rn.status, rn.nested, rn.route]);
    ok(rn.optimize && rn.optimize.status === 'skipped' && rn.optimize.final_speedup === 0.37 && rn.optimize.lane_speedup === null,
      'nested: optimize is the budget-0 shape (skipped, final = seed speedup)', rn.optimize);
    ok(rn.handback && rn.handback.status === 'ok' && rn.handback.check.ok === true, 'nested: handback packed and checked', rn.handback);
    ok(!n.trace.phases.includes('StageAuthor') && !n.trace.phases.includes('Fuse')
      && n.trace.phases.join() === 'Load,Contract,Direct,Optimize,Handback,Report', 'nested: phases (Optimize only records skipped)', n.trace.phases);
    ok(!n.trace.labels.some(l => l.startsWith('optimize_task:') || l.startsWith('optimize_accept:')), 'nested: no Optimize step at all', n.trace.labels);
    ok(n.trace.labels.includes('reporter:report') && !n.trace.labels.includes('file_writer:persist_llm_stats')
      && rn.llm_timeline && Array.isArray(rn.llm_timeline.events) && rn.llm_timeline.events.length > 0 && rn.llm_timeline.workflow === 'layer_author',
      'nested: final_report.md written, no run report of its own; llm_timeline returned for level 0', n.trace.labels.slice(-3));
    // the same task at top level with budget=0: the same return value, plus nested (llm_timeline differs by the run report's agent)
    const t0 = build({ ...DEFAULT, ...lt, budget: 0 }, { agent: roles() });
    const r0 = await t0.run();
    ok(t0.trace.labels.includes('file_writer:persist_llm_stats'), 'top-level budget=0 writes its own run report');
    const strip = (r) => { const c = { ...r }; delete c.nested; delete c.llm_timeline; return c; };
    ok(JSON.stringify(Object.keys(rn).sort()) === JSON.stringify(Object.keys(r0).concat(['nested']).sort()),
      'nested return keys = top-level budget=0 keys + nested', [Object.keys(rn).sort(), Object.keys(r0).sort()]);
    ok(JSON.stringify(strip(rn)) === JSON.stringify(strip(r0)), 'nested return value = top-level budget=0 return value (minus nested, llm_timeline)',
      [strip(rn), strip(r0)]);
    ok(t0.trace.lanes.length === 0 && JSON.stringify(n.trace.labels) === JSON.stringify(t0.trace.labels.filter(l => l !== 'file_writer:persist_llm_stats')),
      'nested runs exactly the agents of the top-level budget=0 run except the run report', [n.trace.labels, t0.trace.labels]);

    // the direct speed refines run unchanged under nested (speedup < target -> up to 3 rounds, each gated)
    const pass = (sp, sha) => ({ ok: true, problems: [], warnings: [], speedup: sp, launches_per_layer: 1, native_launches_per_layer: 18, kernel_src_sha: sha });
    const gateBy = (m) => (label) => m[(label.match(/:speed(\d+)/) || [])[1] || '0'];
    const keepOk = (label) => ({ ok: true, commit: `c_${label.split(':').pop()}`, kernel_src_sha: 's', problems: [] });
    const sr = build({ ...NST }, { agent: roles({ 'fuse_gate:': gateBy({ 0: pass(0.5, 'a'), 1: pass(0.6, 'b'), 2: pass(0.7, 'c'), 3: pass(0.8, 'd') }),
      'fuse_keep:': keepOk }), lane: () => { throw new Error('workflow() called in a nested run'); } });
    const rs = await sr.run();
    const sp = rs.direct && rs.direct.speed;
    ok(rs.status === 'delivered' && rs.nested === true && sp && sp.rounds.length === 3 && sp.start_speedup === 0.5 && sp.final_speedup === 0.8
      && rs.fuse.seed_speedup === 0.8 && rs.optimize.final_speedup === 0.8 && sr.trace.lanes.length === 0,
      'nested: 3 speed refines below the target, the fastest installed, no workflow()', [rs.status, sp, rs.fuse]);
    ok(['1', '2', '3'].every(k => sr.trace.labels.includes(`fusion_engineer:direct:moe_swa:speed${k}`) && sr.trace.labels.includes(`fuse_gate:direct:moe_swa:speed${k}`)),
      'nested: each speed round is an author turn + a full gate', sr.trace.labels.filter(l => /speed/.test(l)));
    const s1 = build({ ...NST, direct_speed_refines: 1 }, { agent: roles({ 'fuse_gate:': gateBy({ 0: pass(0.5, 'a'), 1: pass(0.6, 'b') }),
      'fuse_keep:': keepOk }) });
    const rs1 = await s1.run();
    ok(rs1.direct.speed.rounds.length === 1 && s1.trace.lanes.length === 0, 'nested: direct_speed_refines is honoured', rs1.direct.speed);
    const fast = build({ ...NST }, { agent: roles({ 'fuse_gate:': pass(1.4, 'a'), 'fuse_keep:': keepOk }) });
    const rf = await fast.run();
    ok(!fast.trace.labels.some(l => /:speed\d/.test(l)) && rf.fuse.seed_speedup === 1.4, 'nested: at/above the target no speed round', fast.trace.labels.filter(l => /speed/.test(l)));

    // every return path carries nested: true
    const lf = await build({ ...NST }, { agent: roles({ task_info: { ok: false, problems: ['run/RETURN.json missing'] } }) }).run();
    ok(lf.status === 'load_failed' && lf.nested === true, 'nested: load_failed carries nested: true', lf);
    const sf = await build({ ...NST, stop_after: 'fuse' }, { agent: roles() }).run();
    ok(sf.status === 'stopped_after_fuse' && sf.nested === true && !('optimize' in sf), 'nested: stop_after=fuse carries nested: true', sf.status);
    const df = await build({ ...NST, direct_fixes: 0 }, { agent: roles({ 'fuse_gate:': { ok: false, category: 'oracle', problems: ['L1 FAIL'] } }) }).run();
    ok(df.status === 'direct_failed' && df.nested === true, 'nested: direct_failed carries nested: true (no fallback)', [df.status, df.reason]);
    // nested + mode=requalify (layer_mode=requalify): accepted, no workflow()
    const RQN = { ...NST, mode: 'requalify', old_kernel_src: '/old/eval/layers/moe_swa_task/kernel_src', old_task_dir: '/old/eval/layers/moe_swa_task' };
    ok((await throws(RQN)) === '', 'nested + mode=requalify accepted');
    const rq = build(RQN, { agent: (label, p) => {
      if (label.startsWith('requalify_precheck:')) return { ok: true, verdict: 'requalified_expected', reasons: [] };
      if (label.startsWith('requalify_contract:')) return { ok: true, copied: true, moved: [] };
      if (label.startsWith('requalify_seed:')) return { ok: true, workspace: '/eval/direct/moe_swa/workspace', seed_commit: 's', old_tree_sha: 'o', problems: [] };
      return roles({ 'fuse_gate:': { ok: true, problems: [], warnings: [], speedup: 1.6, launches_per_layer: 1, kernel_src_sha: 'n',
        guard: { runtime: [{ leg: 'l1', rank: 0, admitted: true }] } } })(label, p);
    }, lane: () => { throw new Error('workflow() called in a nested run'); } });
    const rrq = await rq.run();
    ok(rrq.status === 'requalified' && rrq.nested === true && rrq.optimize.status === 'skipped' && rq.trace.lanes.length === 0,
      'nested + requalify: requalified, nested: true, no Optimize, no workflow()', [rrq.status, rrq.nested, rrq.requalify && rrq.requalify.status]);

    // the args kernel_workflow.js / e2e_workflow.js mode=layer forward (layer_mode_args.js) run this script nested
    {
      const { layerModeArgs } = require(path.join(LAYER_DIR, 'layer_mode_args.js'));
      for (const [src, want] of [[{ task_dir: TASK, gpu_ids: '2+3+4+5', llm_stats: 'false' }, 'delivered'],
        [{ task_dir: TASK, gpu_ids: '2+3+4+5', llm_stats: 'false', layer_mode: 'requalify', old_kernel_src: '/old/eval/layers/moe_swa_task/kernel_src',
          old_task_dir: '/old/eval/layers/moe_swa_task' }, 'requalified']]) {
        const la = layerModeArgs(src, KWF);
        const b = build(la, { agent: (label, p) => {
          if (label.startsWith('requalify_precheck:')) return { ok: true, verdict: 'requalified_expected', reasons: [] };
          if (label.startsWith('requalify_contract:')) return { ok: true, copied: true, moved: [] };
          if (label.startsWith('requalify_seed:')) return { ok: true, workspace: '/eval/direct/moe_swa/workspace', seed_commit: 's', old_tree_sha: 'o', problems: [] };
          return roles(src.layer_mode ? { 'fuse_gate:': { ok: true, problems: [], warnings: [], speedup: 1.6, launches_per_layer: 1, kernel_src_sha: 'n',
            guard: { runtime: [{ leg: 'l1', rank: 0, admitted: true }] } } } : {})(label, p);
        }, lane: () => { throw new Error('workflow() called in a nested run'); } });
        const r = await b.run();
        ok(r.status === want && r.nested === true && b.trace.lanes.length === 0 && r.optimize.status === 'skipped',
          `layerModeArgs(${src.layer_mode || 'author'}) runs layer_author nested: ${want}, no workflow()`, [r.status, r.nested, b.trace.lanes.length]);
      }
    }
    // top-level regression (§5.4): the default top-level run keeps its phase order and its one Optimize lane
    const top = build({ ...DEFAULT }, { agent: roles() });
    const rt = await top.run();
    ok(top.trace.phases.join() === 'Load,Contract,Direct,Optimize,Handback,Report' && optLanes(top.trace).length === 1 && rt.optimize.status === 'accepted'
      && !('nested' in rt), 'top level (no nested): phase order and the Optimize lane unchanged', [top.trace.phases, rt.optimize.status]);
  }

  console.log('J) prompts and the script itself');
  {
    const { run, trace } = build(BASE, { agent: roles() });
    await run();
    ok(Object.values(trace.prompts).every(p => p.startsWith('## PROCESS SAFETY')), 'every agent prompt carries the process-safety rules');
    ok(Object.values(trace.prompts).every(p => !SKEL_FLAG.test(unq(p))), 'no prompt carries a skeleton flag');
    ok(trace.lanes.every(l => l.scriptPath === path.join(KWF, 'kernel_lane.js')), 'only kernel_lane is nested');
  }
  {
    const code = SRC.replace(/\/\*[\s\S]*?\*\//g, '').split('\n').map(l => (/['"`][^'"`]*\/\//.test(l) ? l : l.split('//')[0])).join('\n');
    for (const [name, re] of [['Date.now', /\bDate\.now\b/], ['Math.random', /\bMath\.random\b/], ['new Date', /\bnew\s+Date\b/],
      ['process.', /\bprocess\./], ['require(', /\brequire\s*\(/], ['import(', /\bimport\s*\(/]]) {
      ok(!re.test(code), `no ${name}`);
    }
    // the runtime's workflow() is called in ONE place, laneWorkflow(), which throws when nested; every nesting goes through it
    const raw = [...code.matchAll(/(^|[^A-Za-z0-9_.])workflow\s*\(/g)];
    // every code use of the runtime's workflow identifier (a call, an alias `= workflow;`, globalThis./this.workflow, .call,
    // an argument `(workflow,`), not prose in strings or object keys / other names: exactly one, the call in laneWorkflow()
    const refs = [...code.matchAll(/(^|[^A-Za-z0-9_$])workflow(?=\s*\(|\.[A-Za-z_$]|\s*[;,)\]])/g)].map(m => code.slice(m.index, m.index + 40).trim());
    ok(refs.length === 1 && /^\s*return workflow\(ref, a\);/m.test(code) && refs[0].startsWith('workflow(ref, a)'),
      'the runtime workflow identifier is referenced exactly once (no alias / member / indirect call)', refs);
    ok(!/\bglobalThis\b|\bReflect\.apply\b/.test(code), 'no globalThis / Reflect.apply (indirect workflow access)');
    const lwBody = (code.match(/function laneWorkflow\(ref, a\) \{([\s\S]*?)\n\}/) || [])[1] || '';
    ok(raw.length === 1 && /return workflow\(ref, a\);/.test(lwBody), 'the only workflow( call is the one inside laneWorkflow()', raw.length);
    ok(/^\s*if \(NESTED\) \{\s*throw new Error/.test(lwBody), 'laneWorkflow() throws when nested, before workflow()', lwBody.slice(0, 120));
    const nested = [...code.matchAll(/laneWorkflow\(\s*\{\s*scriptPath:\s*([A-Za-z_.]+)/g)].map(m => m[1]);
    ok(nested.length === 2 && nested.every(n => n === 'KERNEL_LANE'), 'laneWorkflow() only on KERNEL_LANE (StageAuthor, Optimize)', nested);
    ok(/const KERNEL_LANE = `\$\{K_DIR\}\/kernel_lane\.js`;/.test(code), 'KERNEL_LANE is kernel_workflow/kernel_lane.js');
    ok(!/\bparallel\(|\bpipeline\(/.test(code), 'no parallel()/pipeline() (Promise.all + semaphores)');
  }

  console.log(failures ? `\n${failures} FAILURE(S)` : '\nALL PASS');
  process.exit(failures ? 1 : 0);
})();
