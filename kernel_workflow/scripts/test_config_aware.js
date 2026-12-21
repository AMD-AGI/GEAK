#!/usr/bin/env node
// Regression guard for the config_aware (operator family, shared search) path of kernel_workflow.js.
// No GPU, no network: the Workflow runtime globals are stubbed and the REAL dispatcher body is executed,
// the same way test_mode_dispatch.js does it. The family_step agent is answered by running the REAL
// scripts/family_search.py on the state the workflow wrote, so every scenario checks both halves.
// docs/config_aware_shared_strategies.md is the design this checks; the pure family math is covered
// by scripts/tests/test_family_search.py.
//
//   A) the flag: only "true"/"on" take the family path; everything else keeps today's dispatcher
//   C) family_spec validation happens before any lane is started
//   D) partitions, representatives, lane arguments (freeze vs generation), planner validation
//   E) export: artifact checks, generality verdicts, dedupe
//   F) replay: waves, binding/oracle checks, preconditions, budget, per-config serialization
//   G) selection, gap filling, guarded composition
//   H) the dispatch manifest, prior_manifest reuse and revision, written files
//   I) the family eval dir: pinned, created by the setup agent, or refused
//
// Run:  node kernel_workflow/scripts/test_config_aware.js
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { spawnSync } = require('child_process');

const ROOT = path.resolve(__dirname, '..', '..');
const WF_DIR = path.join(ROOT, 'kernel_workflow');
const SRC = fs.readFileSync(path.join(WF_DIR, 'kernel_workflow.js'), 'utf8').replace(/\r\n/g, '\n');
const BODY = SRC.replace(/^export const meta/m, 'const meta');
const SEARCH = path.join(WF_DIR, 'scripts', 'family_search.py');
const PY = process.env.GEAK_TEST_PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
const TMP = fs.mkdtempSync(path.join(require('os').tmpdir(), 'geak-family-'));
const OUT = path.join(TMP, 'out');

let failures = 0;
const ok = (cond, msg, detail) => {
  if (!cond) { console.error('  FAIL:', msg, detail ? '->  ' + detail : ''); failures++; }
  else console.log('  ok:', msg);
};
const sha = (s) => crypto.createHash('sha256').update(s).digest('hex');

// stubs.agent(label, prompt) answers agent calls; stubs.lane(args) answers (or throws for) lane calls.
function build(argsObj, stubs) {
  const s = stubs || {};
  const trace = { phases: [], logs: [], workflowCalls: [], agentCalls: [], inFlight: 0, maxInFlight: 0 };
  const g = {
    args: argsObj,
    phase: (t) => trace.phases.push(t),
    log: (m) => trace.logs.push(m),
    workflow: async (ref, a) => {
      trace.workflowCalls.push({ scriptPath: ref.scriptPath, args: a });
      trace.inFlight++;
      trace.maxInFlight = Math.max(trace.maxInFlight, trace.inFlight);
      try {
        return s.lane ? await s.lane(a) : { validation_status: 'accepted', final_speedup: 1.0 };
      } finally { trace.inFlight--; }
    },
    agent: async (p, o) => {
      const label = (o && o.label) || '';
      trace.agentCalls.push({ label, prompt: p });
      return s.agent ? s.agent(label, p) : null;
    },
    parallel: async (thunks) => Promise.all(thunks.map((t) => t().catch(() => null))),
    pipeline: async (items, ...stages) => Promise.all(items.map(async (it, i) => {
      let v = it;
      for (const st of stages) v = await st(v, it, i);
      return v;
    })),
    budget: { total: null, spent: () => 0, remaining: () => Infinity },
  };
  const fn = new Function(...Object.keys(g), `return (async () => { ${BODY} })();`);
  return { run: () => fn(...Object.values(g)), trace };
}
const throwsOf = async (args, stubs) => {
  const b = build(args, stubs || {});
  try { await b.run(); return { msg: null, trace: b.trace }; } catch (e) { return { msg: e.message, trace: b.trace }; }
};

// The family_step agent: write the state, run family_search.py, return what it printed.
const familyStep = (prompt) => {
  const m = prompt.match(/````json\n([\s\S]*?)\n````/);
  const target = JSON.parse(m[1]).family_dir;
  const out = target.startsWith(TMP.replace(/\\/g, '/') + '/') ? target : OUT;
  fs.mkdirSync(out, {recursive:true});
  const statePath = path.join(out, 'family_state.json');
  fs.writeFileSync(statePath, m[1]);
  const r = spawnSync(PY, ['-B', SEARCH, 'step', '--state', statePath, '--out-dir', out], {
    encoding: 'utf8', env: {...process.env, XDG_DATA_HOME: TMP, GEAK_STRATEGY_REGISTRY_DIR: ''},
  });
  if (r.error) throw r.error;
  if (r.status !== 0 && !r.stdout) throw new Error(`family_search.py exited ${r.status}: ${r.stderr}`);
  return JSON.parse(r.stdout);
};
const outFile = (name) => (fs.existsSync(path.join(OUT, name)) ? fs.readFileSync(path.join(OUT, name), 'utf8') : null);
const outJson = (name) => { const t = outFile(name); return t == null ? null : JSON.parse(t); };

// ---- fixtures ---------------------------------------------------------------------------------
const FAM_DIR = OUT.replace(/\\/g, '/');
const MS = [1, 2, 4, 8, 16];
const cfg = (id, extra = {}) => ({ id, kernel_path: `/tasks/${id}`,
  op_spec: { op_kind: 'gemm', dtype: 'bf16', abi: 'gemm(A,B)', layout: 'row_major' }, ...extra,
  contract: { semantics: {}, graph: {}, ...extra.contract } });
const mcfg = (m, extra) => cfg(`m${m}`, { signature: [m, 2048, 1024], ...(extra || {}) });
const spec = (extra) => ({
  family_id: 'gemm_n2048_k1024', operator: 'gemm',
  deployment: { signature_axes: ['M', 'N', 'K'] },
  defaults: { mode: 'optimize', target_language: 'triton', budget: 4 },
  configs: MS.map((m) => mcfg(m)),
  ...(extra || {}),
});
const famArgs = (extra) => ({
  config_aware: 'true', workflow_dir: WF_DIR, eval_dir: FAM_DIR, gpu_ids: '0,1,2',
  family_spec: spec(), strategy_registry_dir: null, ...(extra || {}),
});
// `- KEY: value` lines of a roleAgent prompt.
const inp = (prompt, key) => {
  const m = prompt.match(new RegExp(`^- ${key}: (.*)$`, 'm'));
  if (!m) return undefined;
  return /^[[{]/.test(m[1]) ? JSON.parse(m[1]) : m[1];
};
const idOfLane = (a) => a.eval_dir.split('/').slice(-2)[0];
const CASES = ['c0'];
const frozenFields = (id, lane = {}) => ({
  workspace: `/ws/${id}`, commandment_path: `/ws/${id}/COMMANDMENT.md`, eval_dir: `/e/${id}`,
  baseline_per_case: CASES.map((c) => ({ name: c, latency_ms: 1, signature:lane.family_config?.signature || [Number(id.slice(1)), 2048, 1024] })), baseline_geomean_ms: 1,
  baseline_repeats: CASES.map((c) => ({ case_id: c, ms: Array.from({length:lane.family_repeats || 3}, () => 1) })),
  family_signature: lane.family_config?.signature || [Number(id.slice(1)), 2048, 1024],
  signature_axes: ['M', 'N', 'K'], oracle_digest: sha('oracle:' + id), timing_basis: 'device_event',
  harness_identity: {oracle_digest: sha('oracle:' + id), harness_digest: sha('harness:' + id),
    protocol_digest: sha('protocol'), hardware: {gfx: 'gfx942'}, runtime: {torch: '2.7'}},
});
// lane(o): o.gen(id, a) overrides a generation lane result; o.freeze(id) a freeze result.
const laneStub = (o) => async (a) => {
  const id = idOfLane(a);
  if (a.stop_after === 'benchmark') return (o && o.freeze && o.freeze(id)) || { validation_status: 'frozen', ...frozenFields(id, a) };
  const base = { validation_status: 'accepted', final_speedup: 1.5, final_patch: `/e/${id}/final_patch.diff`,
    final_patch_base: 'a'.repeat(40), workload_aligned: false, ...frozenFields(id, a), per_case_candidates: [] };
  const result = (o && o.gen) ? o.gen(id, a, base) : base;
  if (result?.per_case_candidates) result.per_case_candidates = result.per_case_candidates.map(p => ({base_commit:'b'.repeat(40), ...p}));
  return result;
};
// agents(o): o.speed(candidate_id, config_id) -> speedup or a full replay answer; o.export(cand, dir, prompt);
// o.compose(prompt); o.plan; o.step(prompt) overrides the family_step agent.
const exportOk = (cand, dir) => {
  const source = 'def gemm(x):\n    return x\n# ' + cand + '\n';
  fs.mkdirSync(dir, {recursive:true});
  fs.writeFileSync(dir + '/gemm.py', source);
  return {exported: true, artifact: {file: dir + '/gemm.py', source_path: 'gemm.py', entrypoint: 'gemm',
    source_digest: sha(source), build_identity: {language:'triton'}}, preconditions: []};
};
const writeExecutionReceipts = (dir, artifact, repeats) => {
  fs.mkdirSync(dir, {recursive:true});
  const receipt = {entrypoint:artifact.entrypoint, executed_source_sha256:artifact.source_digest};
  fs.writeFileSync(path.join(dir,'correctness.json'), JSON.stringify(receipt));
  for (let i = 1; i <= repeats; ++i) {
    fs.writeFileSync(path.join(dir,'timing_' + i + '.json'), JSON.stringify({...receipt, callsite:'unittest.py:measure'}));
  }
};
const writeBranchReceipts = (dir, artifact, composition, caseIds, result) => {
  const branches = path.join(dir, 'branches');
  fs.mkdirSync(branches, {recursive:true});
  const names = composition.guards.map((_, i) => '_geak_strategy_' + i);
  const fallback = '_geak_strategy_default';
  const targets = [...names, fallback].sort();
  const write = (label, i, row) => {
    const index = composition.guards.findIndex(g => g.strategy === row.branch);
    const observed = row.kind === 'boundary' && row.matched ? names[row.guard_index]
      : row.branch === composition.default_strategy ? fallback : names[index];
    fs.writeFileSync(path.join(branches, label + '_' + i + '.json'), JSON.stringify({
      entrypoint:artifact.entrypoint, executed_source_sha256:artifact.source_digest,
      probe_id:label + '_' + i, observed_targets:targets, observed:[observed],
    }));
  };
  caseIds.forEach((id, i) => write('case', i, result.per_case.find(row => row.case_id === id)));
  result.guard_checks.forEach((row, i) => write('check', i, row));
};
const agents = (o) => async (label, prompt) => {
  if (label === 'file_writer:family_step') return o && o.step ? o.step(prompt) : familyStep(prompt);
  if (label === 'operator_family_preparer:prepare') return o?.discovered;
  if (label === 'file_writer:persist_llm_stats') return { written: true, ok: true };
  if (label === 'operator_family_planner:plan') return o && o.plan !== undefined ? o.plan : null;
  if (label.startsWith('family_exporter:')) {
    if (prompt.includes('PHASE=generality.')) {
      const C = inp(prompt, 'CONFIG'), A = inp(prompt, 'ARTIFACT');
      const dir = inp(prompt,'EVIDENCE_DIR');
      writeExecutionReceipts(dir, A, 0);
      if (o && o.afterReceipts) o.afterReceipts('generality', dir);
      return {status:'pass', config_id:C.config_id, executed_source_sha256:A.source_digest, oracle_digest:C.oracle_digest,
        ...(o && o.generality ? o.generality(A,C) : {})};
    }
    const cand = inp(prompt, 'CANDIDATE_ID');
    const dir = inp(prompt, 'ARTIFACT_DIR');
    return o && o.export ? o.export(cand, dir, prompt) : exportOk(cand, dir);
  }
  if (label.startsWith('family_replayer:')) {
    const A = inp(prompt, 'ARTIFACT');
    const C = inp(prompt, 'CONFIG');
    if (o && o.replayHook) await o.replayHook(A, C);
    const v = o && o.speed ? o.speed(A.candidate_id, C.config_id, A, C) : 1.5;
    const result = { status: 'pass', executed_source_sha256: A.source_digest, correctness_source_sha256: A.source_digest,
      timing_source_sha256: A.source_digest, harness_identity:C.harness_identity, oracle_digest:C.oracle_digest, timing_basis:C.timing_basis,
      per_case: CASES.map((c) => ({case_id:c, baseline_ms:1, candidate_ms:1 / v, repeats:Number(inp(prompt,'REPEATS')), candidate_cv:0.01})),
      ...(v && typeof v === 'object' ? v : {})};
    const dir = inp(prompt,'REPLAY_DIR');
    writeExecutionReceipts(dir, A, Number(inp(prompt,'REPEATS')));
    const composition = inp(prompt, 'COMPOSITION');
    if (Array.isArray(composition?.guards) && result.status === 'pass') {
      writeBranchReceipts(dir, A, composition, C.cases, result);
    }
    if (o && o.afterReceipts) o.afterReceipts('replay', dir);
    fs.writeFileSync(dir + '/result.json',JSON.stringify(result));
    return {status:result.status, result_path:dir + '/result.json'};
  }
  if (label.startsWith('strategy_composer:')) return o && o.compose ? o.compose(prompt) : { composed: false, reason: 'off' };
  return null;
};
// The returned object plus the files family_search.py wrote.
const runFam = async (extra, o) => {
  // Snapshots from earlier revisions remain available as inputs to the reuse tests below.
  const b = build(famArgs(extra), { agent: agents(o), lane: laneStub(o) });
  const r = await b.run();
  const results = outJson('family_results.json') || {};
  Object.assign(r, { plan: outJson('family_plan.json'), selection: outJson('family_selection.json'),
    manifest: outJson('dispatch_manifest.json'), configs: results.configs, inventory_diff: results.inventory_diff });
  return { r, trace: b.trace };
};
const sel = (r, id) => r.selection.selections.find((s) => s.config_id === id);
const replays = (trace) => trace.agentCalls.filter((c) => c.label.startsWith('family_replayer:')).map((c) => c.label.slice('family_replayer:'.length));
const laneCall = (trace, id, kind) => trace.workflowCalls.find((c) => c.args.eval_dir === `${FAM_DIR}/configs/${id}/${kind}`);

(async () => {
  console.log('\n# A. the config_aware flag');
  for (const v of [undefined, 'false', 'off', 'yes', '1', '', 'FALSE']) {
    const a = { kernel_path: '/tmp/k', workflow_dir: WF_DIR, family_spec: spec() };
    if (v !== undefined) a.config_aware = v;
    const { run, trace } = build(a, {});
    await run();
    const c = trace.workflowCalls[0];
    ok(trace.workflowCalls.length === 1 && c.args.kernel_path === '/tmp/k' && !c.args.eval_dir &&
      trace.agentCalls.length === 0 && !('strategy_registry_dir' in c.args),
      `config_aware=${JSON.stringify(v)} keeps the single-lane pass-through`, JSON.stringify(c && c.args.eval_dir));
  }
  for (const v of [undefined, 'false', 'off']) {
    const a = { workflow_dir: WF_DIR, family_spec: spec() };
    if (v !== undefined) a.config_aware = v;
    const { msg } = await throwsOf(a);
    ok(/kernel_path is required/.test(msg || ''), `config_aware=${JSON.stringify(v)} still requires kernel_path`, msg);
  }
  for (const v of ['true', 'on', 'TRUE', ' On ']) {
    const { r, trace } = await runFam({ config_aware: v });
    ok(r && r.mode === 'config_aware' && trace.workflowCalls.length === 5,
      `config_aware=${JSON.stringify(v)} starts one job per config without a parent kernel_path`, `n=${trace.workflowCalls.length}`);
  }

  console.log('\n# B. automatic task preparation and default persistent registry');
  {
    const registry = path.join(TMP, 'geak', 'strategy_registry');
    const task = (name) => {
      const root = path.join(TMP, name);
      fs.mkdirSync(root);
      fs.writeFileSync(path.join(root, 'meta.json'), JSON.stringify({
        ...cfg('task').op_spec, graph:{execution:'eager'}, backend:'triton',
        cases: MS.map(M => ({name:'c0', signature:{M, N:2048, K:1024}})),
      }));
      return root;
    };
    const coldPath = task('taskA');
    const short = (kernel_path) => ({kernel_path, workflow_dir: WF_DIR, config_aware: 'on', exp_root: TMP.replace(/\\/g, '/')});
    const run = async (kernel_path, name) => {
      const b = build(short(kernel_path), {
        agent: (label, p) => label === 'file_writer:family_setup'
          ? {eval_dir: p.match(/d="([^"]+)\$\(date/)[1] + name} : agents()(label, p), lane: laneStub(),
      });
      return {r: await b.run(), trace: b.trace};
    };
    const cold = await run(coldPath, 'cold');
    const warm = await run(task('taskB'), 'warm');
    const again = await run(coldPath, 'again');
    ok(cold.r.summary.selected === MS.length && cold.r.summary.lanes_started === 1 &&
      cold.r.family_spec_path.endsWith('/family_spec.json') && cold.r.family_id === 'gemm' &&
      cold.trace.workflowCalls.every(c => c.args.family_config.cases[0].case_id === 'c0') &&
      !cold.trace.agentCalls.some(a => a.label === 'operator_family_preparer:prepare'),
      'kernel_path + config_aware on discovers all task cases and starts shared search');
    ok(cold.r.workload_id !== warm.r.workload_id && warm.r.summary.registry_hits === MS.length &&
      warm.r.summary.lanes_started === 0 && fs.existsSync(path.join(registry, 'registry.sqlite3')) &&
      path.resolve(warm.r.strategy_registry_dir) === registry && cold.r.active_manifest_path !== warm.r.active_manifest_path,
      'new workload reuses the default registry and publishes its own snapshot');
    ok(cold.r.workload_id === again.r.workload_id && JSON.parse(fs.readFileSync(again.r.manifest_path)).revision === 2 &&
      JSON.parse(fs.readFileSync(warm.r.manifest_path)).revision === 1 &&
      path.resolve(JSON.parse(fs.readFileSync(again.r.state_path)).strategy_registry_dir) === registry,
      'rerunning the task advances only its own revision and records the resolved registry path');
    const manual = await runFam({kernel_path: '/absent', strategy_registry_dir: undefined});
    ok(path.resolve(manual.r.strategy_registry_dir) === registry && manual.r.family_id === spec().family_id &&
      !manual.r.family_spec_path, 'explicit family_spec bypasses preparation and uses the same default registry');
    const testsOnly = path.join(TMP, 'tests-only');
    fs.mkdirSync(testsOnly);
    fs.writeFileSync(path.join(testsOnly, 'test_gemm.py'), 'SHAPES = [(48,2048,1024),(256,2048,1024)]');
    const {r, trace} = await runFam({kernel_path:testsOnly, family_spec:undefined, budget:3, specialize_configs:'all'}, {
      discovered:{operator:'gemm', target_language:'triton', source:'test_gemm.py:SHAPES',
        signature_axes:['M','N','K'], cases:[{signature:[48,2048,1024]}, {signature:[256,2048,1024]}],
        op_spec:{...cfg('task').op_spec, graph:{execution:'eager'}}},
    });
    ok(r.summary.specialized_lanes === 2 && !r.active_manifest_path && trace.workflowCalls.every(c => c.args.budget === 3) &&
      trace.agentCalls.filter(a => a.label === 'operator_family_preparer:prepare').length === 1,
      'test-only task uses read-only discovery once, preserving budget, specialization and registry opt-out');
    const failed = await throwsOf({...short(testsOnly), eval_dir:FAM_DIR},
      {agent: agents({discovered: {source:'test_gemm.py', error:'symbolic only'}})});
    ok(/symbolic only/.test(failed.msg) && !failed.trace.workflowCalls.length, 'ambiguous inputs stop before launching lanes');
  }

  console.log('\n# C. validation happens before any lane');
  // [label, args, error, checked by the workflow itself (no agent at all)]
  const BAD = [
    ['family_spec missing', famArgs({ family_spec: undefined }), /already-parsed JSON object/, true],
    ['family_spec as a string', famArgs({ family_spec: JSON.stringify(spec()) }), /already-parsed JSON object/, true],
    ['empty family_id', famArgs({ family_spec: spec({ family_id: ' ' }) }), /family_id/, true],
    ['parent mode=bakeoff', famArgs({ mode: 'bakeoff' }), /does not support mode=bakeoff/, true],
    ['parent apply_to_original=true', famArgs({ apply_to_original: 'true' }), /apply_to_original must be "false"/, true],
    ['duplicate gpu id', famArgs({ gpu_ids: '0,0' }), /lists a GPU twice/, true],
    ['relative eval_dir', famArgs({ eval_dir: 'exp/x' }), /eval_dir must be an absolute path/, true],
    ['gpus_per_job=2', famArgs({ gpus_per_job: 2 }), /gpus_per_job > 1/, true],
    ['lane script is the dispatcher', famArgs({ kernel_lane_script: `${WF_DIR}/kernel_workflow.js`.replace(/\\/g, '/') }), /must run kernel_lane\.js/, true],
    ['missing operator', famArgs({ family_spec: spec({ operator: '' }) }), /operator must be/],
    ['empty configs', famArgs({ family_spec: spec({ configs: [] }) }), /configs must be a non-empty array/],
    ['duplicate config id', famArgs({ family_spec: spec({ configs: [cfg('a'), cfg('a')] }) }), /duplicate config id 'a'/],
    ['unsafe config id', famArgs({ family_spec: spec({ configs: [cfg('../x')] }) }), /configs\[0\]\.id/],
    ['relative kernel_path', famArgs({ family_spec: spec({ configs: [cfg('a', { kernel_path: 'tasks/a' })] }) }), /absolute path/],
    ['missing op_spec', famArgs({ family_spec: spec({ configs: [cfg('a', { op_spec: undefined })] }) }), /op_spec must be an object/],
    ['mode=bakeoff in a config', famArgs({ family_spec: spec({ configs: [cfg('a', { overrides: { mode: 'bakeoff' } })] }) }), /mode must be one of optimize\|author/],
    ['no target_language anywhere', famArgs({ family_spec: spec({ defaults: {}, configs: [cfg('a')] }) }), /target_language must resolve/],
    ['budget 0', famArgs({ family_spec: spec({ defaults: { target_language: 'hip', budget: 0 } }) }), /budget must be a positive integer/],
    ['unknown override field', famArgs({ family_spec: spec({ configs: [cfg('a', { overrides: { kernel_path: '/x' } })] }) }), /overrides\.kernel_path is not a supported field/],
    ['signature rank vs axes', famArgs({ family_spec: spec({ configs: [cfg('a', { signature: [1, 2] })] }) }), /signature rank 2 does not match deployment\.signature_axes/],
    ['non-integer signature', famArgs({ family_spec: spec({ configs: [cfg('a', { signature: [1, 2.5, 3] })] }) }), /signature.*non-negative integers/],
    ['signature outside its range', famArgs({ family_spec: spec({ configs: [cfg('a', { signature: [1, 2, 3], signature_ranges: { 0: [2, 8] } })] }) }), /outside signature_ranges/],
    ['negative workload_weight', famArgs({ family_spec: spec({ configs: [cfg('a', { workload_weight: -1 })] }) }), /workload_weight/],
    ['empty weight_source', famArgs({ family_spec: spec({ configs: [cfg('a', { weight_source: ' ' })] }) }), /weight_source/],
    ['initial_lanes 0', famArgs({ family_spec: spec({ initial_lanes: 0 }) }), /initial_lanes must be a positive integer/],
    ['max_lanes 1.5', famArgs({ family_spec: spec({ max_lanes: 1.5 }) }), /max_lanes must be a positive integer/],
    ['replay_budget -1', famArgs({ family_spec: spec({ replay_budget: -1 }) }), /replay_budget must be a positive integer/],
    ['initial lanes above max_lanes', famArgs({ family_spec: spec({ initial_lanes: 3, max_lanes: 2 }) }), /exceed max_lanes/],
    ['fallback without module:function', famArgs({ family_spec: spec({ fallback: { callable: 'gemm' } }) }), /fallback must be an object/],
    ['prior_manifest for another workload', famArgs({ prior_manifest: { workload_id: 'x', revision: 1, artifacts: [], entries: [] } }), /prior_manifest\.workload_id/],
    ['prior_manifest revision 0', famArgs({ prior_manifest: { workload_id: 'gemm_n2048_k1024', revision: 0, artifacts: [], entries: [] } }), /revision must be a positive integer/],
    ['non-object contract.graph', famArgs({ family_spec: spec({ configs: [cfg('a', { contract: { graph: 'x' } })] }) }), /contract\.graph must be an object/],
    ['conflicting GPU pins', famArgs({ expected_gfx: 'gfx942', expected_target: 'mi300x', family_spec: spec({ target: { expected_gfx: 'gfx950', expected_target: 'mi355x' } }) }), /conflict with family_spec\.target/],
  ];
  for (const [label, a, re, local] of BAD) {
    const { msg, trace } = await throwsOf(a, { agent: agents() });
    const agentsUsed = trace.agentCalls.map((c) => c.label);
    ok(re.test(msg || '') && trace.workflowCalls.length === 0 &&
      (local ? agentsUsed.length === 0 : agentsUsed.join() === 'file_writer:family_step'),
      `${label}: rejected before any lane${local ? ' or agent' : ' by the first family step'}`, msg || 'no throw');
  }
  {
    const { msg } = await throwsOf(famArgs({ family_spec: spec({ schema_version: 2, shared_search: true }) }), { agent: agents(), lane: laneStub() });
    ok(msg === null, 'there is no schema switch: unknown top-level keys do not select another mode', msg);
  }

  console.log('\n# D. partitions, representatives and lane arguments');
  {
    const { r, trace } = await runFam({ family_spec: spec({ specialize_configs: 'all', replay_budget: MS.length }) });
    ok(trace.workflowCalls.length === MS.length && trace.workflowCalls.every(({args}) =>
      args.family_config.specialize && !args.family_siblings && !args.task.includes('HARD REQUIREMENT')),
      'all requests one independent lane per signature');
    ok(r.summary.specialized_lanes === MS.length && r.manifest.entries.length === MS.length &&
      replays(trace).every(pair => pair.split('.')[0] === pair.split('@')[1]) &&
      r.manifest.artifacts.every(a => a.only_signature), 'exact lanes spend one replay on each own config');
  }
  {
    const root = path.join(TMP, 'registry');
    const first = await runFam({strategy_registry_dir: root, family_spec: spec({workload_id: 'A'})});
    const second = await runFam({strategy_registry_dir: root, family_spec: spec({workload_id: 'B', family_id: 'other_gemm',
      specialize_configs:['m2']})}, {speed: cand => cand === 'm2.final' ? 2 : 1.5});
    ok(first.r.active_manifest_path && second.r.manifest.workload_id === 'B' &&
      second.r.summary.registry_hits === MS.length && second.r.summary.specialized_lanes === 1 &&
      replays(second.trace).join() === 'm2.final@m2' && sel(second.r,'m2').selected === 'm2.final',
      'cross-workload hits skip optional lanes and preserve a requested independent search');
  }
  {
    const { r, trace } = await runFam({});
    const p = r.plan.partitions;
    ok(p.length === 1 && p[0].shared_search && p[0].adapter === 'kernel_package' && p[0].representatives.join() === 'm4',
      'one partition; default initial_lanes=1 picks the medoid m4', JSON.stringify(p.map((x) => x.representatives)));
    ok(p[0].boundary.join() === 'm1,m16', 'the boundary pair is recorded', JSON.stringify(p[0].boundary));
    const gen = laneCall(trace, 'm4', 'lane');
    ok(trace.workflowCalls.every(c => c.args.config_aware === 'true'), 'all shared lanes enable config-aware behavior');
    ok(gen && gen.args.family_siblings.map((x) => x.id).join() === 'm1,m2,m8,m16' &&
      JSON.stringify(gen.args.family_siblings[0].signature) === '[1,2048,1024]', 'the generation lane gets its 4 siblings with signatures');
    ok(gen && gen.args.family_repeats === 3 && !gen.args.stop_after && /HARD REQUIREMENT/.test(gen.args.task) &&
      /siblings that will replay/.test(gen.args.task), 'the generation lane task asks for a shape-generic callable');
    const fz = ['m1', 'm2', 'm8', 'm16'].map((id) => laneCall(trace, id, 'freeze'));
    ok(fz.every((c) => c && c.args.stop_after === 'benchmark' && c.args.family_repeats === 3 && !c.args.family_siblings),
      'every other config gets a freeze-only job (stop_after=benchmark)');
    ok(trace.workflowCalls.every((c) => /kernel_lane\.js$/.test(c.scriptPath) && c.args.apply_to_original === 'false' && /^\d$/.test(c.args.gpu_ids)),
      'every job runs kernel_lane.js on one GPU with apply_to_original=false');
    ok(trace.maxInFlight <= 3, 'lanes never exceed the GPU pool', `max ${trace.maxInFlight}`);
    ok(r.plan.budget.max_lanes === 2 && r.plan.budget.replay_budget === 15, 'defaults: max_lanes = 2 x initial lanes, replay_budget = 3 x configs',
      JSON.stringify(r.plan.budget));
    ok(r.plan.tolerance_policy.k === 2 && r.plan.tolerance_policy.repeats === 3 && r.plan.tolerance_policy.min_improve === 0.02, 'tolerance policy defaults');
  }
  {
    const { r, trace } = await runFam({ family_spec: spec({ initial_lanes: 2 }), noise_repeats: 5, max_rounds: 2 });
    ok(r.plan.partitions[0].representatives.join() === 'm1,m16' && laneCall(trace, 'm1', 'lane') && laneCall(trace, 'm16', 'lane'),
      'initial_lanes=2 runs the farthest pair');
    ok(trace.workflowCalls.every((c) => c.args.family_repeats === 5), 'noise_repeats reaches every lane');
    ok(trace.workflowCalls.every((c) => c.args.max_rounds === 2), 'parent lane knobs are forwarded to every lane');
  }
  {
    const s = spec({ configs: [mcfg(1), mcfg(2), mcfg(4, { contract: { semantics: { precision: 'fp8' } } }), cfg('nosig'),
      mcfg(8, { overrides: { target_language: 'hip' } })] });
    const { r, trace } = await runFam({ family_spec: s, gpu_ids: '0,1,2,3' });
    const parts = r.plan.partitions;
    ok(parts.length === 4, 'contract, missing signature and language each split a partition', JSON.stringify(parts.map((x) => x.config_ids)));
    ok(sel(r, 'nosig').status === 'lane_only' && sel(r, 'm8').status === 'selected' &&
      laneCall(trace, 'm8', 'lane').args.family_config.id === 'm8',
      'unresolved configs stay isolated while any backend can export a Python callable');
    ok(!replays(trace).some((x) => /@m4$/.test(x) && !/^m4\./.test(x)) && !replays(trace).some((x) => /^m4\./.test(x) && !/@m4$/.test(x)),
      'a candidate is never replayed across a partition', JSON.stringify(replays(trace)));
    const plain = laneCall(trace, 'nosig', 'lane');
    ok(plain.args.config_aware == null && !plain.args.family_config && !plain.args.family_siblings && !plain.args.stop_after && !/HARD REQUIREMENT/.test(plain.args.task),
      'a lane outside shared search gets no family arguments');
  }
  {
    const s = spec({ defaults: {mode:'author',target_language:'flydsl'}, configs:[16,48,512].map(m => mcfg(m)) });
    const {r, trace} = await runFam({family_spec:s});
    ok(r.plan.partitions.length === 1 && r.plan.partitions[0].shared_search &&
      trace.workflowCalls.filter(c => c.args.stop_after === 'benchmark').length === 2 &&
      r.summary.lanes_started === 1 && r.summary.manifest_entries === 3 && r.manifest.artifacts.length === 1,
      'one FlyDSL representative covers three exact signatures with one verified winner');
  }
  {
    const s = spec({ configs: [mcfg(1), mcfg(2), mcfg(4, { contract: { semantics: { precision: 'fp8' } } })] });
    const plan = { groups: [{ group_id: 'g', config_ids: ['m1', 'm2', 'm4'], strategy: 's' }] };
    const { r } = await runFam({ family_spec: s }, { plan });
    ok(r.plan.source === 'fallback' && /crosses a partition boundary/.test(r.plan.fallback_reason) &&
      r.plan.groups.length === 2, 'a planner group crossing partitions -> one group per partition', r.plan.fallback_reason);
    const good = { groups: [{ group_id: 'small', config_ids: ['m1', 'm2'], strategy: 'packed GEMV', config_hints: { m1: 'one wave' } },
      { group_id: 'q', config_ids: ['m4'], strategy: 'fp8 MFMA' }] };
    const { r: r2, trace } = await runFam({ family_spec: s }, { plan: good });
    ok(r2.plan.source === 'planner', 'a plan inside partitions is used');
    const pr = trace.agentCalls.find((c) => c.label === 'operator_family_planner:plan').prompt;
    ok(Array.isArray(inp(pr, 'PARTITIONS')) && inp(pr, 'PARTITIONS').length === 2, 'the planner receives the partitions');
    ok(/packed GEMV/.test(laneCall(trace, 'm1', 'lane').args.task) && /one wave/.test(laneCall(trace, 'm1', 'lane').args.task),
      'the group strategy and config hint reach the generation lane');
    good.groups.push({group_id:'small_alt',config_ids:['m1'],strategy:'split K'});
    const {r:r3,trace:t3} = await runFam({family_spec:s},{plan:good});
    ok(r3.plan.source === 'planner' && /split K/.test(laneCall(t3,'m1','lane').args.task),
      'overlapping hypotheses reach the same representative');
  }

  console.log('\n# E. export');
  {
    const { r, trace } = await runFam({});
    const ex = trace.agentCalls.find((c) => c.label === 'family_exporter:m4.final');
    const probe = trace.agentCalls.find((c) => c.prompt.includes('PHASE=generality.'));
    ok(probe && inp(probe.prompt, 'CONFIG').config_id === 'm1' && ex && inp(ex.prompt, 'PATCH') === '/e/m4/final_patch.diff' &&
      inp(ex.prompt, 'BASE_COMMIT') === 'a'.repeat(40) &&
      inp(ex.prompt, 'LANE_WORKSPACE') === '/ws/m4' && inp(ex.prompt, 'ARTIFACT_DIR') === `${FAM_DIR}/artifacts/m4.final`,
      'the exporter gets the lane patch, the artifact dir and the farthest frozen sibling (m1, ties by id)');
    const c = r.selection.candidates.find((x) => x.candidate_id === 'm4.final');
    ok(c.status === 'exported' && c.eligible.length === 5 && c.generality.status === 'pass' && !('workspace' in (c.source || {})),
      'an exported candidate is eligible on the whole partition');
  }
  {
    const { r, trace } = await runFam({ family_spec: spec({ max_lanes: 1 }) },
      { generality: () => ({status: 'fail', reason:'wrong on m1'}) });
    const c = r.selection.candidates.find((x) => x.candidate_id === 'm4.final');
    ok(c.status === 'shape_specialized' && c.eligible.join() === 'm4', 'a failed generality check keeps the artifact for its own config only');
    ok(sel(r, 'm4').status === 'selected' && sel(r, 'm1').status === 'no_candidate' && replays(trace).join() === 'm4.final@m4',
      'only the origin config replays and selects it');
  }
  {
    const { r } = await runFam({}, { generality: () => ({status:'skipped'}) });
    ok(r.selection.candidates.find((x) => x.candidate_id === 'm4.final').status === 'shape_specialized',
      'any generality verdict other than pass counts as a failure');
  }
  for (const [label, art, re] of [
    ['file outside ARTIFACT_DIR', { file: '/tmp/gemm.py' }, /must live under/],
    ['bad digest', { source_digest: 'abc' }, /sha256/],
    ['absolute source_path', { source_path: '/ws/gemm.py' }, /relative/],
    ['no entrypoint', { entrypoint: '' }, /entrypoint/],
    ['missing build identity', { build_identity: {} }, /build identity/],
  ]) {
    const { r } = await runFam({}, { export: (cand, dir) => { const e = exportOk(cand, dir); Object.assign(e.artifact, art); return e; } });
    const c = r.selection.candidates.find((x) => x.candidate_id === 'm4.final');
    ok(c.status === 'export_failed' && re.test(c.reason) && sel(r, 'm4').status !== 'selected', `export ${label} -> export_failed`, c.reason);
  }
  {
    const gen = (id, a, base) => ({ ...base, per_case_candidates: [{ id: 'r1.2', patch: `/e/${id}/r1/best_patch.diff`, round: 1, wins: ['c0'] },
      { id: 'bad', patch: 'relative.diff', round: 1, wins: ['c0'] }] });
    const { r, trace } = await runFam({}, { gen, export: (cand, dir) => exportOk('same', dir) });
    ok(trace.agentCalls.some((c) => c.label === 'family_exporter:m4.case1') && !trace.agentCalls.some((c) => c.label === 'family_exporter:m4.case2'),
      'per-case candidates with an absolute patch are exported; others are dropped');
    const c1 = r.selection.candidates.find((x) => x.candidate_id === 'm4.case1');
    ok(c1.status === 'duplicate' && /m4\.final/.test(c1.reason), 'identical bytes are deduplicated to the first artifact');
    const probes = trace.agentCalls.filter(c => c.label.startsWith('family_exporter:') && c.prompt.includes('PHASE=generality.'));
    ok(probes.length === 1 && probes[0].label === 'family_exporter:m4.final' && replays(trace).length === MS.length,
       'identical exports from one lane share the same sibling correctness probe and timed replays');
  }

  console.log('\n# F. replay');
  {
    const { r, trace } = await runFam({});
    const rp = replays(trace);
    ok(rp.length === 5 && new Set(rp).size === 5, 'one replay per frozen config', JSON.stringify(rp));
    ok(rp.slice(0, 3).sort().join() === ['m4.final@m1', 'm4.final@m16', 'm4.final@m4'].sort().join(),
      'wave 1 is the own config plus the boundary pair', JSON.stringify(rp.slice(0, 3)));
    const call = trace.agentCalls.find((c) => c.label === 'family_replayer:m4.final@m2');
    const C = inp(call.prompt, 'CONFIG');
    ok(C.workspace === '/ws/m2' && C.oracle_digest === sha('oracle:m2') && inp(call.prompt, 'REPEATS') === '3' &&
      inp(call.prompt, 'REPLAY_DIR') === `${FAM_DIR}/replay/m4.final/m2` && /family_tools\.py$/.test(inp(call.prompt, 'FAMILY_TOOLS')),
      'the replayer gets the frozen harness of the config and the family tools');
    ok(r.summary.replay_jobs === 5, 'replay_jobs counts every replay');
  }
  {
    const { r, trace } = await runFam({}, { speed: (cand, id) => (id === 'm4' ? 1.0 : 1.5) });
    ok(replays(trace).filter((x) => x.startsWith('m4.final@')).length === 5, 'a candidate that beats stock on a boundary config expands to the rest');
    const { trace: t2 } = await runFam({ family_spec: spec({ max_lanes: 1 }) }, { speed: () => 1.0 });
    ok(replays(t2).length === 3, 'a candidate that wins nowhere in wave 1 is not expanded', JSON.stringify(replays(t2)));
    ok(sel(r, 'm4').status === 'stock' && sel(r, 'm2').status === 'selected', 'each config judges its own measurement');
  }
  for (const [label, answer, want] of [
    ['executed digest mismatch', (A, C) => ({ status: 'pass', executed_source_sha256: sha('other'), oracle_digest: C.oracle_digest,
      per_case: [{ case_id: 'c0', baseline_ms: 1, candidate_ms: 0.5 }] }), /source binding mismatch/],
    ['oracle digest mismatch', (A) => ({ status: 'pass', executed_source_sha256: A.source_digest, oracle_digest: sha('x'),
      per_case: [{ case_id: 'c0', baseline_ms: 1, candidate_ms: 0.5 }] }), /different oracle/],
    ['pass without timings', (A, C) => ({ status: 'pass', executed_source_sha256: A.source_digest, oracle_digest: C.oracle_digest, per_case: [] }), /without positive per-case timings/],
    ['correctness failure', () => ({ status: 'fail_correctness', reason: 'max abs err 3' }), /max abs err/],
  ]) {
    const { r } = await runFam({ family_spec: spec({ max_lanes: 1 }) }, { speed: (c, id, A, C) => answer(A, C) });
    const row = r.selection.rows.find((x) => x.config_id === 'm4');
    ok(row && row.status !== 'pass' && want.test(row.reason) && sel(r, 'm4').status === 'no_correct_candidate',
      `replay ${label} -> not a pass, config falls back`, row && row.reason);
  }
  {
    const { r } = await runFam({ family_spec: spec({ max_lanes: 1 }) }, {
      afterReceipts: (phase, dir) => {
        if (phase === 'replay') fs.unlinkSync(path.join(dir, 'timing_2.json'));
      }
    });
    ok(r.manifest.entries.length === 0 && r.selection.rows.some(row => /timing_2/.test(row.reason)),
      'a passing replay summary cannot publish when one timing receipt is missing');
    const { r: specialized, trace } = await runFam({ family_spec: spec({ max_lanes: 1 }) }, {
      afterReceipts: (phase, dir) => {
        if (phase === 'generality') fs.unlinkSync(path.join(dir, 'correctness.json'));
      }
    });
    const cand = specialized.selection.candidates.find(x => x.candidate_id === 'm4.final');
    ok(cand.status === 'shape_specialized' && replays(trace).length === 1,
      'a sibling pass summary without a correctness receipt confines replay to its origin');
  }
  {
    const { r, trace } = await runFam({}, { export: (cand, dir) => ({ ...exportOk(cand, dir), preconditions: [{ axis: 'M', multiple_of: 4 }] }) });
    const probe = trace.agentCalls.find(c => c.prompt.includes('PHASE=generality.') && inp(c.prompt,'ARTIFACT').file.includes('m4.final'));
    ok(probe && inp(probe.prompt,'CONFIG').config_id === 'm16', 'generality tests the farthest eligible sibling');
    ok(!replays(trace).some((x) => /@m(1|2)$/.test(x)), 'configs that break a precondition are never replayed');
    ok(r.selection.rows.find((x) => x.config_id === 'm1').status === 'precondition_skip' &&
      sel(r, 'm1').status === 'no_correct_candidate' && sel(r, 'm16').status === 'selected', 'they are recorded as precondition_skip');
  }
  {
    const { r, trace } = await runFam({ family_spec: spec({ replay_budget: 2, max_lanes: 1 }) });
    ok(replays(trace).length === 2 && r.summary.replay_jobs === 2, 'replay_budget caps replay jobs', JSON.stringify(replays(trace)));
    ok(r.selection.untested.length === 3 && r.selection.untested.every((u) => /replay_budget/.test(u.reason)) &&
      r.selection.selections.filter((s) => s.status === 'untested').length === 3, 'cells past the budget are reported untested');
  }
  {
    const busy = {};
    let overlap = 0;
    const hook = async (A, C) => {
      busy[C.config_id] = (busy[C.config_id] || 0) + 1;
      if (busy[C.config_id] > 1) overlap++;
      await new Promise((res) => setTimeout(res, 3));
      busy[C.config_id]--;
    };
    const gen = (id, a, base) => ({ ...base, per_case_candidates: [{ patch: `/e/${id}/r1.diff`, round: 1, wins: ['c0'] }] });
    const { trace } = await runFam({ gpu_ids: '0,1,2,3' }, { gen, replayHook: hook });
    ok(replays(trace).length === 10 && overlap === 0, 'two candidates never replay on the same frozen workspace at once',
      `replays=${replays(trace).length} overlap=${overlap}`);
  }
  {
    const freeze = (id) => (id === 'm2' ? { validation_status: 'failed', reason: 'setup failed' } : null);
    const { r, trace } = await runFam({}, { freeze });
    ok(sel(r, 'm2').status === 'freeze_failed' && !replays(trace).some((x) => /@m2$/.test(x)), 'a config that did not freeze is never replayed');
    const gen = (id, a, base) => ({ ...base, workspace: undefined });
    const { r: r2, trace: t2 } = await runFam({}, { gen });
    ok(sel(r2, 'm4').status === 'freeze_failed' && !t2.agentCalls.some((c) => c.label.startsWith('family_exporter:')),
      'a generation lane that returned no harness leaves its config unfrozen and exports nothing');
  }

  console.log('\n# G. selection, gap filling, composition');
  {
    const plan = {groups: [
      {group_id:'small', config_ids:['m1','m2','m4'], strategy:'fused tiled kernel'},
      {group_id:'large', config_ids:['m8','m16'], strategy:'library fast path'},
    ]};
    const gen = (id, a, base) => id === 'm1' ? {validation_status:'flagged'} : base;
    const speed = (cand) => cand === 'm4.final' ? 2 : 1.5;
    const run = (cap) => runFam({family_spec:spec({initial_lanes:2, max_lanes:cap, replay_budget:20})},
                                {plan, gen, speed});
    const {r, trace} = await run(3);
    const lane = laneCall(trace, 'm4', 'lane');
    ok(r.summary.lanes_started === 3 && lane?.args.task.includes('recover unrepresented strategy small') &&
       lane.args.task.includes('current shared winner') && sel(r,'m8').selected === 'm4.final',
       'a stock win from the other group leaves room to recover and replay a failed strategy');
    const {r:capped} = await run(2);
    ok(capped.summary.lanes_started === 2 && sel(capped,'m4').selected === 'm16.final',
       'strategy recovery respects the generation cap');
    const {r:limited} = await runFam({
      family_spec:spec({initial_lanes:2, max_lanes:3, replay_budget:7})}, {plan, gen, speed});
    ok(limited.summary.lanes_started === 2 && limited.selection.gap_filling.some(g =>
       g.config_id === 'm4' && !g.opened && g.reason.includes('replay_budget')),
       'recovery requires budget to replay the challenger across the frozen siblings');
    const same = (id, dir) => exportOk(id === 'm4.final' ? id : 'library', dir);
    const {r:duplicates, trace:dupTrace} = await runFam({
      family_spec:spec({initial_lanes:2, max_lanes:3, replay_budget:20})}, {plan, export:same, speed});
    ok(laneCall(dupTrace,'m4','lane')?.args.task.includes('only one distinct implementation') &&
       duplicates.summary.lanes_started === 3 && sel(duplicates,'m8').selected === 'm4.final',
       'two identical representative kernels spend the reserve on a distinct interior challenger');
    const {r:covered} = await runFam({
      family_spec:spec({initial_lanes:2, max_lanes:3, replay_budget:20})}, {plan});
    ok(covered.summary.lanes_started === 2, 'two distinct shared kernels covering both strategies preserve the reserve');
  }
  {
    const { r } = await runFam({});
    ok(r.selection.selections.every((s) => s.status === 'selected' && s.selected === 'm4.final' && s.epsilon === 0.02),
      'one shared callable serves all five configs');
    ok(r.validation_status === 'ok' && r.summary.selected === 5 && r.summary.lanes_started === 1, 'summary');
  }
  {
    const s = spec({ configs: MS.map((m) => mcfg(m, m === 1 ? { incumbent: { source_file: 'old.py' } } : {})) });
    const { r } = await runFam({ family_spec: s });
    ok(sel(r, 'm1').status === 'retain_incumbent' && sel(r, 'm1').selected === 'incumbent',
      'an unsupported incumbent is retained');
    ok(!r.manifest.entries.some((e) => e.config_id === 'm1'), 'a retained incumbent gets no manifest entry');
  }
  {
    const { r } = await runFam({ family_spec: spec({ max_lanes: 1 }) }, { speed: () => 1.015 });
    ok(['m4', 'm1', 'm16'].every((id) => sel(r, id).status === 'stock') && ['m2', 'm8'].every((id) => sel(r, id).status === 'untested') &&
      r.validation_status === 'no_selected_config', 'a win inside the noise band is not a win, and it is not expanded');
    ok(r.summary.untested_cells === 2 && r.selection.untested.length === 2, 'unexpanded cells remain visible in the matrix');
  }
  {
    const s = spec({ configs: MS.map((m) => mcfg(m, m === 16 ? { priority: 1 } : m === 2 ? { priority: 2 } : {})) });
    const { r, trace } = await runFam({ family_spec: s }, { speed: (cand) => (cand.startsWith('m16.') ? 1.4 : 1.0) });
    ok(r.selection.gap_filling[0].config_id === 'm16' && r.selection.gap_filling[0].opened && !!laneCall(trace, 'm16', 'lane'),
      'gap filling opens the highest-priority uncovered config');
    ok(r.summary.lanes_started === 2 && r.summary.max_lanes === 2, 'gap filling stops at max_lanes');
    ok(sel(r, 'm16').selected === 'm16.final' && sel(r, 'm1').selected === 'm16.final', 'the gap lane candidate is replayed on its siblings');
  }
  {
    const { r } = await runFam({ family_spec: spec({ replay_budget: 6 }) }, { speed: () => 1.0 });
    ok(r.summary.lanes_started === 1 && r.selection.gap_filling.some((g) => !g.opened && /replay_budget/.test(g.reason)),
      'a gap lane whose replays the budget cannot cover is not opened');
  }
  {
    CASES.push('c1');
    const gen = (id, a, base) => ({ ...base, per_case_candidates: [{ patch: `/e/${id}/r1.diff`, round: 1, wins: ['c1'] }] });
    const ms = { 'm4.final': { c0: 0.5, c1: 1.0 }, 'm4.case1': { c0: 1.0, c1: 0.5 } };
    const speed = (compSpeed) => (cand, id, A, C) => ({ status: 'pass', executed_source_sha256: A.source_digest, oracle_digest: C.oracle_digest,
      guard_checks: [{kind:'boundary',guard_index:0,matched:true,branch:'m4.case1',correct:true},
        {kind:'boundary',guard_index:0,matched:false,branch:'m4.final',correct:true},
        {kind:'fallback',branch:'m4.final',correct:true}],
      per_case: CASES.map((c) => ({ case_id: c, baseline_ms: 1, candidate_ms: cand.endsWith('.composed') ? 1 / compSpeed : ms[cand][c],
        repeats: 3, candidate_cv:0.01, branch: c === 'c0' ? 'm4.final' : 'm4.case1' })) });
    const compose = (prompt) => {
      const dir = inp(prompt, 'ARTIFACT_DIR');
      const C = inp(prompt, 'CONFIG');
      return { composed: true, default_strategy: 'm4.final', guards: [{ condition: 'x.shape[0] > 4', strategy: 'm4.case1' }],
        artifact: exportOk('wrapper:' + C.config_id, dir).artifact };
    };
    const { r, trace } = await runFam({ family_spec: spec({ replay_budget: 40 }) }, { gen, speed: speed(2.0), compose });
    const cp = trace.agentCalls.find((c) => c.label === 'strategy_composer:m4');
    ok(cp && inp(cp.prompt, 'STRATEGIES').map((x) => x.candidate_id).sort().join() === 'm4.case1,m4.final',
      'complementary per-case winners are handed to the composer');
    ok(sel(r, 'm4').selected === 'm4.composed' && r.selection.compositions.find((x) => x.config_id === 'm4').status === 'composed',
      'a composition that beats every single strategy by the band is selected');
    for (const [name, file, corrupt] of [
      ['missing case witness', 'case_0.json', p => fs.unlinkSync(p)],
      ['incorrect fallback witness', 'check_2.json', p => {
        const recorded = JSON.parse(fs.readFileSync(p, 'utf8'));
        recorded.observed = ['_geak_strategy_0'];
        fs.writeFileSync(p, JSON.stringify(recorded));
      }],
    ]) {
      const { r: failed } = await runFam({family_spec:spec({replay_budget:40})}, {
        gen, speed:speed(2.0), compose,
        afterReceipts: (phase, dir) => {
          if (phase === 'replay' && dir.includes('m4.composed')) corrupt(path.join(dir, 'branches', file));
        },
      });
      ok(sel(failed, 'm4').selected !== 'm4.composed' && failed.selection.rows.some(row =>
        row.candidate_id === 'm4.composed' && row.status === 'error' && row.reason.includes(file)),
      'a faster composition with a ' + name + ' cannot publish');
    }
    const { r: r2 } = await runFam({ family_spec: spec({ replay_budget: 40 }) }, { gen, speed: speed(1.42), compose });
    ok(sel(r2, 'm4').selected !== 'm4.composed' && r2.selection.compositions.find((x) => x.config_id === 'm4').status === 'compose_rejected',
      'a composition inside the band of the best single strategy is rejected');
    const { r: r3 } = await runFam({ family_spec: spec({ replay_budget: 40 }) }, { gen, speed: speed(2.0),
      compose: (p) => ({ ...compose(p), guards: [{ condition: 'x', strategy: 'nope' }] }) });
    ok(r3.selection.compositions.find((x) => x.config_id === 'm4').status === 'compose_failed', 'a composition with no valid guard is refused');
    const withBalanced = (id, args, base) => ({...base, per_case_candidates: [
      {patch:'/tmp/alternating.diff', round:1}, {patch:'/tmp/balanced.diff', round:1}]});
    const profile = {'m4.final':[0.5,1.5], 'm4.case1':[1.5,0.5], 'm4.case2':[0.65,0.65]};
    const closeWrapper = (cand, id, A, C) => {
      const result = speed(1 / 0.64)(cand === 'm4.case2' ? 'm4.final' : cand, id, A, C);
      if (profile[cand]) result.per_case.forEach((row, i) => { row.candidate_ms = profile[cand][i]; });
      return result;
    };
    const {r:balanced} = await runFam({family_spec:spec({replay_budget:40})},
      {gen:withBalanced, speed:closeWrapper, compose});
    ok(sel(balanced,'m4').selected === 'm4.case2' &&
      balanced.selection.compositions.find(x => x.config_id === 'm4').status === 'compose_rejected',
      'a 0.64 ms wrapper fails the 2% replacement gate against a balanced 0.65 ms kernel that wins no individual case');
    CASES.pop();
  }

  console.log('\n# H. manifest, prior_manifest and written files');
  const base = await runFam({ family_spec: spec({ fallback: { callable: 'aiter.ops:gemm_a16w16', contract: {} } }) });
  const baseManifest = base.r.manifest;
  {
    const { r } = base;
    const m = r.manifest;
    ok(m.revision === 1 && m.workload_id === 'gemm_n2048_k1024' && m.entries.length === 5 && m.artifacts.length === 1,
      'revision 1: five exact entries share one artifact');
    const a = m.artifacts[0];
    ok(a.path === 'published/' + a.source_digest + '/gemm.py' && fs.existsSync(a.abs_path) && sha(fs.readFileSync(a.abs_path)) === a.source_digest,
      'the artifact path is relative to the manifest, with the absolute path and digest');
    const e = m.entries.find((x) => x.config_id === 'm2');
    ok(JSON.stringify(e.signature) === '[2,2048,1024]' && e.evidence.oracle_digest === sha('oracle:m2') && e.evidence.repeats === 3 &&
      e.evidence.per_case.length === 1 && e.contract.dtype === 'bf16' && e.target === 'gfx942', 'an entry carries its evidence');
    ok(m.fallback.callable === 'aiter.ops:gemm_a16w16' && m.inventory.length === 5, 'fallback and inventory');
    ok(r.manifest_errors.length === 0 && r.manifest_path === `${FAM_DIR}/dispatch_manifest.json`, 'the manifest validates');
    ok(r.plan_path === `${FAM_DIR}/family_plan.json` && r.selection_path === `${FAM_DIR}/family_selection.json` &&
      r.results_path === `${FAM_DIR}/family_results.json` && r.state_path === `${FAM_DIR}/family_state.json`, 'the returned paths name the family dir');
    ok(r.configs.length === 5 && r.configs.find((c) => c.config_id === 'm4').role === 'representative', 'family_results.json lists every config');
    ok(/^# Operator family report: gemm_n2048_k1024/.test(outFile('family_report.md') || ''), 'family_search.py renders the report');
  }
  {
    const { r, trace } = await runFam({ prior_manifest: baseManifest });
    ok(r.plan.partitions[0].prior_artifacts.join() === 'a1' && r.plan.partitions[0].representatives.length === 0 &&
      !trace.workflowCalls.some((c) => c.args.eval_dir.endsWith('/lane')), 'a covering prior artifact replaces the initial generation lanes');
    ok(replays(trace).length === 0 && r.selection.rows.every((x) => x.reused === 'prior_manifest'),
      'prior evidence on the same oracle digest and repeats is reused without a replay', JSON.stringify(replays(trace)));
    ok(r.manifest.revision === 2 && r.manifest.entries.length === 5 && r.selection.selections.every((s) => s.selected === 'prior.a1.p1'),
      'the next revision republishes the prior artifact');
  }
  {
    const prior = JSON.parse(JSON.stringify(baseManifest));
    prior.entries.forEach((e) => { e.evidence.oracle_digest = sha('stale'); });
    const s = spec({ configs: [...MS.map((m) => mcfg(m)), mcfg(32)] });
    const { r, trace } = await runFam({ prior_manifest: prior, family_spec: s });
    ok(replays(trace).length === 6, 'stale evidence (different oracle digest) is measured again', JSON.stringify(replays(trace)));
    ok(r.inventory_diff.added.join() === 'm32' && r.inventory_diff.prior_revision === 1, 'the inventory diff names the added config');
  }
  {
    const { r } = await runFam({ family_spec: spec({ max_lanes: 1 }) }, { speed: () => 1.0 });
    ok(r.manifest.entries.length === 0 && r.validation_status === 'no_selected_config', 'no winner: an empty manifest (fallback only) is still written');
  }
  {
    let n = 0;
    const step = (p) => (++n === 3 ? { errors: ['boom'], actions: [] } : familyStep(p));
    const { r } = await runFam({}, { step });
    ok(r.validation_status === 'family_search_failed' && r.eval_dir === FAM_DIR, 'a failing family step after lanes started is reported, not thrown');
  }
  {
    const tl = (id) => ({ schema: 'geak.agent_timeline/1', workflow: 'kernel_lane', events: [{ seq: 0, label: id }], nested: [] });
    const { r, trace } = await runFam({}, { gen: (id, a, b0) => ({ ...b0, llm_timeline: tl(id) }), freeze: (id) => ({ validation_status: 'frozen', ...frozenFields(id), llm_timeline: tl(id) }) });
    ok(r.llm_timeline.nested.length === 5 && r.llm_timeline.instance === FAM_DIR, 'the family timeline nests every lane');
    ok(trace.agentCalls.filter((c) => c.label === 'file_writer:persist_llm_stats').length === 1, 'one run report for the family');
    const st = JSON.parse(trace.agentCalls.filter((c) => c.label === 'file_writer:family_step').pop().prompt.match(/````json\n([\s\S]*?)\n````/)[1]);
    ok(st.lanes.length === 5 && st.lanes.every((l) => !('llm_timeline' in l)), 'the state keeps lane results without their timelines');
  }

  console.log('\n# I. family eval dir');
  {
    const expRoot = TMP.replace(/\\/g,'/');
    const made = expRoot + '/family_gemm_n2048_k1024_20261123T000000Z_42';
    fs.rmSync(OUT, { recursive: true, force: true });
    const b = build(famArgs({ eval_dir: undefined, exp_root: expRoot }), {
      agent: async (label, prompt) => (label === 'file_writer:family_setup' ? { eval_dir: made + '/' } : agents()(label, prompt)), lane: laneStub() });
    const r = await b.run();
    ok(b.trace.agentCalls[0].label === 'file_writer:family_setup', 'without eval_dir the setup agent runs first');
    ok(r.eval_dir === made && b.trace.workflowCalls.every((c) => c.args.eval_dir.startsWith(`${made}/configs/`)), 'jobs use the created family dir', r.eval_dir);
  }
  for (const [label, answer] of [['outside exp_root', { eval_dir: '/tmp/elsewhere' }], ['no answer', null],
    ['bare prefix', { eval_dir: '/root/exp/family_gemm_n2048_k1024_' }]]) {
    const b = build(famArgs({ eval_dir: undefined, exp_root: '/root/exp' }), { agent: (l) => (l === 'file_writer:family_setup' ? answer : null) });
    const r = await b.run();
    ok(r.validation_status === 'setup_failed' && b.trace.workflowCalls.length === 0, `setup ${label} -> setup_failed, no lane`);
  }

  fs.rmSync(TMP, { recursive: true, force: true });
  console.log(failures === 0
    ? '\nPASS: config_aware shared search behaves as specified.'
    : `\nFAILED: ${failures} assertion(s).`);
  process.exit(failures === 0 ? 0 : 1);
})().catch((e) => { console.error(e); fs.rmSync(TMP, { recursive: true, force: true }); process.exit(1); });
