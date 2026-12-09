// Runs e2e_workflow.js on GEAK's runtime with a scripted backend (agents answer by label, lanes stubbed).
//   node kernel_fusion_mockrun.mjs <scenario> [workflow script]   (KF_MOCK_STATE=<file>: args.state for on_resume)
// Prints one JSON line: {ok, error, result, calls: [{label, prompt}], lanes, logs}.
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRuntime } from '../../interface/runtime/engine/run_workflow.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WF_DIR = path.resolve(HERE, '..');
const [scenario = 'off', script = path.join(WF_DIR, 'e2e_workflow.js')] = process.argv.slice(2);
const EV = '/tmp/kf_mock/eval';
const KF_ON = scenario.startsWith('on');
const AGX = scenario.includes('agentx');
const HEAD = scenario.includes('head');
const calls = [], lanes = [], logs = [];

const C2_SEAM = 'pkg.norm:fused_norm_quant';
const CANDS = [
  { id: 'c1', rank: 1, level: 'L2', region: 'route epilogue + prep', kernels: ['moe_align_block_size_kernel', 'prep_kernel'],
    exclusive_with: ['c1s'], seam: { target_callable: 'pkg.moe:MoE.forward', source_file: 'pkg/moe.py' },
    region_pct_device_time: 4, bitwise_exact: true, est_gain_pct_expected: 2.7, phases: ['DECODE'] },
  { id: 'c2', rank: 2, level: 'L1', region: 'rmsnorm + quant', kernels: ['rms_norm_kernel', 'quant_kernel'],
    seam: { target_callable: C2_SEAM }, region_pct_device_time: 6, est_gain_pct_expected: 1.5, phases: ['DECODE', 'EXTEND'],
    fused_design: 'one pass: normalize in registers, quantize before the store' },
  { id: 'c1s', rank: 3, level: 'L1', region: 'prep only', kernels: ['prep_kernel'], exclusive_with: ['c1'],
    seam: { target_callable: 'pkg.moe:prep' }, region_pct_device_time: 1, est_gain_pct_expected: 0.4 },
  { id: 'c3', rank: 4, level: 'L3', region: 'moe stage', kernels: ['a', 'b'], seam: {}, est_gain_pct_expected: 9 },
];
const HOTSPOTS = scenario.includes('noest') ? [] : [
  { kernel: 'gemm_kernel', pct_gpu_time: 12, single_kernel_gain_pct_expected: 1.2, basis: 'untuned', x: 1 },
  { kernel: 'gemm_bf16_kernel', pct_gpu_time: 20,
    single_kernel_gain_pct_expected: scenario.includes('rulehi') ? 6 : scenario.includes('nowin') ? 5 : 2.5,
    basis: 'tuned lib' },
  ...(scenario.includes('deferred') ? [
    { kernel: 'idx_logits_kernel', pct_gpu_time: 11, single_kernel_gain_pct_expected: 6, basis: 'untuned gluon' },
    { kernel: 'nccl_kernel', pct_gpu_time: 19, single_kernel_gain_pct_expected: 7, basis: 'link floor' }] : [])];
const C4 = { id: 'c4', rank: 5, level: 'L2', region: 'gemm + bias + gelu', kernels: ['gemm_bf16_kernel', 'gelu_kernel'],
  seam: { target_callable: 'pkg.mlp:MLP.forward' }, region_pct_device_time: 22,
  est_gain_pct_expected: scenario.includes('rulehi') ? 5.5 : 3 };
const ROUTE = scenario.includes('route');
const MEGA = scenario.includes('mega');
const C5 = { id: 'c5', rank: 6, level: 'L3', region: 'row-parallel GEMM + all-reduce', mega: true, required_gpu_count: 2,
  comm: ['all_reduce'], kernels: ['gemm_ar_kernel', 'cross_device_reduce_kernel'], seam: { target_callable: 'pkg.tp:Row.forward' },
  region_pct_device_time: 8, est_gain_pct_expected: 4, phases: ['DECODE'] };
const C6 = { ...C5, id: 'c6', required_gpu_count: 4, est_gain_pct_expected: 5, seam: { target_callable: 'pkg.moe:Mega.forward' } };
const REGIONS = [...(HEAD ? [...CANDS, C4] : CANDS), ...(MEGA ? [C5, C6] : [])].map((c) => (ROUTE && c.id === 'c1'
  ? { ...c, route: 'single_kernel', single_kernel_gain_pct_expected: 3.5 }
  : scenario.includes('kfhigh') && c.id === 'c2' ? { ...c, est_gain_pct_expected: 9 } : c));
const ext = (id) => ({ short_name: id, editable: true, task_dir: `${EV}/tasks/${id}`, unittest_smoke: 'pass',
  baseline_frozen: true, target_callable: `pkg.${id}:f`, source_path_in_sglang: `pkg/${id}.py` });
const H_SEAM = { target_callable: 'pkg.gemm:gemm', role: 'inner_launcher', depth: 1, device_kernels: ['gemm_bf16_kernel'] };
const H_GEMM = { short_name: 'h_gemm', pct_gpu_time: 20, entity_kind: 'gpu_kernel', device_kernel: 'gemm_bf16_kernel',
  candidate_backends: ['triton'], seam_candidates: [H_SEAM] };
const H_EXT = { short_name: 'h_gemm', op_kind: 'gemm', editable: true, task_dir: `${EV}/tasks/h_gemm`, smoke: 'pass',
  target_callable: H_SEAM.target_callable, baseline_frozen: true, device_kernel: 'gemm_bf16_kernel', dtype: 'bf16',
  shapes: { N: 4096, K: 4096 }, seam_candidates: [H_SEAM], selection_validation: { contract: 'kernel_selection', ok: true,
    target_callable: H_SEAM.target_callable, device_kernel: 'gemm_bf16_kernel', total_calls_observed: 8,
    target_marker_calls: 8, matched_kernel_calls: 8, candidate_targets_tested: [H_SEAM.target_callable],
    live_candidate_targets: [H_SEAM.target_callable], deepest_verified: true } };
const AX_HEAD = { ...H_GEMM, op_kind: 'gemm', prepared_ut: { phase: 'extract_op', result: H_EXT } };
const prepared = (round, rows, heads = [], deferred = []) => ({ delivery_path: `${EV}/kernel_extraction/round_${round}/delivery.json`,
  prepared: { head_candidates: heads, kernel_candidates: rows.map(([n, pct, kind]) => ({ short_name: n, pct_gpu_time: pct,
    op_kind: kind, prepared_ut: { phase: 'extract', result: { ...ext(n), op_kind: kind } } })),
    ...(deferred.length ? { deferred_tasks: deferred } : {}) } });
const DEFERRED = scenario.includes('deferred') ? [
  { short_name: 'h_idx', identities: ['idx_logits_kernel'], state: 'deferred_budget', reason: 'not started within budget' },
  { short_name: 'coll_x', identities: ['nccl_kernel'], op_kind: 'collective', required_gpu_count: 2,
    state: 'deferred_budget', reason: 'multi-rank UT not authored' }] : [];
const IDX_EXT = { ...H_EXT, short_name: 'h_idx', op_kind: 'attn', task_dir: `${EV}/tasks/h_idx`, device_kernel: 'idx_logits_kernel',
  target_callable: 'pkg.idx:topk', selection_validation: { ...H_EXT.selection_validation, target_callable: 'pkg.idx:topk',
    device_kernel: 'idx_logits_kernel', candidate_targets_tested: ['pkg.idx:topk'], live_candidate_targets: ['pkg.idx:topk'] },
  seam_candidates: [{ target_callable: 'pkg.idx:topk', role: 'inner_launcher', depth: 1, device_kernels: ['idx_logits_kernel'] }] };
const AX_IDX = { short_name: 'h_idx', pct_gpu_time: 11, entity_kind: 'gpu_kernel', device_kernel: 'idx_logits_kernel',
  op_kind: 'attn', candidate_backends: ['triton'], seam_candidates: IDX_EXT.seam_candidates,
  prepared_ut: { phase: 'extract_op', result: IDX_EXT } };
const integ = (name, gate, d, extra = {}) => ({ short_name: name, gate, ab_complete: gate !== 'incomplete',
  e2e_throughput_tok_s: 100 + d, e2e_delta_pct: d, ref_med: 100, cand_med: 100 + d, output_parity: 'pass',
  parity_kind: 'byte_exact', accepted_overlay: ['accepted', 'stack'].includes(gate) ? `${EV}/overlay/cand_${name}` : '',
  reason: '', ...extra });
const fusedInteg = (name, d, extra = {}) => integ(name, 'accepted', d, { parity_kind: 'accuracy', ...extra });

const LIKE_OFF = ['off_kernels', 'on_error', 'on_config_error'].includes(scenario);
const MK_NORM = { short_name: 'mk_norm', pct_gpu_time: 10, device_kernel: 'rms_norm_kernel', candidate_backends: ['triton'] };
const MK_GEMM = { short_name: 'mk_gemm', pct_gpu_time: 12, device_kernel: 'gemm_kernel', candidate_backends: ['triton'] };
const KF_C2 = { short_name: 'kf_c2', fusion_id: 'c2', pct_gpu_time: 6, candidate_backends: ['triton'] };
const KF_C4 = { short_name: 'kf_c4', fusion_id: 'c4', pct_gpu_time: 22, candidate_backends: ['triton'] };
const routed = LIKE_OFF ? [MK_NORM, MK_GEMM] : {
  off: [], off_false: [], off_head: [MK_GEMM], off_head_nowin: [MK_GEMM], off_head_unrun: [MK_GEMM],
  on_unknown: [{ short_name: 'k_x', fusion_id: 'zz', classification: 'fusion', pct_gpu_time: 7, candidate_backends: ['triton'] }],
}[scenario] || (HEAD ? [KF_C4, KF_C2] : [KF_C2, MK_GEMM]);
const headInteg = (src, gate, d, extra = {}) => integ('h_gemm', gate, d,
  { accepted_overlay: gate === 'accepted' ? `${EV}/overlay/cand_h_gemm_${src}` : '', ...extra });

const answers = {
  'director:setup': () => ({ eval_dir: EV, model_name: 'mock-model', baseline_throughput_tok_s: 100, noise_band_pct: 0.5,
    gfx: 'gfx942', device_target: 'mi300x', physical_cu_count: 304 }),
  'profiler:baseline': () => ({ profile_topN_json: `${EV}/profile/round_0/profile_topN.json`,
    profile_workload_json: `${EV}/profile/round_0/profile_workload.json`, top_kernels: [] }),
  'profiler:reprofile m1': () => ({ profile_topN_json: `${EV}/profile/round_1/profile_topN.json`, top_kernels: [] }),
  'profiler:post-head': () => ({ profile_topN_json: `${EV}/profile/round_head/profile_topN.json`, top_kernels: [] }),
  'architect:strategize': () => ({ head_candidates: HEAD ? [H_GEMM] : [], config_directions: [], kernel_candidates: routed }),
  'extract_op h_gemm': () => (scenario.endsWith('_unrun') ? { op_kind: 'gemm', task_dir: '', smoke: 'fail',
    smoke_detail: 'capture failed' } : H_EXT),
  'bakeoff h_gemm': () => (scenario.endsWith('_nowin') ? { gate: 'no_win', isolated_speedup: 1.0, measured: true,
    reason: 'the library kernel is already at its floor', author_plan: [] }
    : { gate: 'have_winner', isolated_speedup: 1.2, measured: true, winner_backend: 'aiter',
      winner_kind: 'env', apply_env: 'AITER_TUNED=1', best_known_ms: 0.5, author_plan: [{ language: 'triton', route: 'author' }] }),
  'integrate h_gemm:kf_c4': () => ({
    on_head_loses: headInteg('kf_c4', 'accepted', 1, { parity_kind: 'accuracy' }),
    on_head_pending: headInteg('kf_c4', 'incomplete', 0, { reason: 'server never healthy' }),
    on_head_fix: headInteg('kf_c4', 'rejected', 0, { reason: 'cuda_graph_capture_unsafe: host sync on the hot path' }),
  }[scenario] || headInteg('kf_c4', 'accepted', 6, { parity_kind: 'accuracy' })),
  'integrate h_gemm:kf_c4 (on head)': () => headInteg('kf_c4', 'accepted', 4,
    { parity_kind: 'accuracy', ref_med: 103, cand_med: 107.12, e2e_throughput_tok_s: 107.12 }),
  'finish-integrate h_gemm': () => headInteg('kf_c4', 'accepted', 6, { parity_kind: 'accuracy', e2e_throughput_tok_s: 112 }),
  'integrate h_gemm corrective': () => headInteg('fix', 'accepted', 5, { parity_kind: 'accuracy' }),
  'integrate h_gemm:aiter': () => (['on_head_pending', 'on_head_fix'].includes(scenario)
    ? headInteg('aiter', 'rejected', 0, { reason: 'no e2e gain' }) : headInteg('aiter', 'accepted', 3)),
  'integrate h_gemm:triton': () => headInteg('triton', 'rejected', 0, { reason: 'no e2e gain' }),
  'overlay-check h_gemm': () => ({ ok: true, problems: [], manifest_sha256: 'd'.repeat(64), files: 2 }),
  'integrate kf_c4': () => fusedInteg('kf_c4', 3, { e2e_throughput_tok_s: 103 }),
  'overlay-check kf_c4': () => ({ ok: true, problems: [], manifest_sha256: 'e'.repeat(64), files: 2 }),
  'integrate mk_norm': () => integ('mk_norm', 'accepted', 10),
  'integrate mk_gemm': () => (LIKE_OFF ? integ('mk_gemm', 'incomplete', 0, { reason: 'server never healthy' })
    : integ('mk_gemm', 'accepted', 2, { e2e_throughput_tok_s: 104 })),
  'finish-integrate mk_gemm': () => integ('mk_gemm', 'accepted', 20),
  'integrate kf_c2': () => (scenario === 'on_pending' ? integ('kf_c2', 'incomplete', 0, { reason: 'server never healthy' })
    : fusedInteg('kf_c2', 2, HEAD || AGX ? { e2e_throughput_tok_s: 110 } : {})),
  'finish-integrate kf_c2': () => fusedInteg('kf_c2', 2, { e2e_throughput_tok_s: 106 }),
  'integrate k_x': () => integ('k_x', 'rejected', 0, { reason: 'no e2e gain' }),
  'overlay-check kf_c2': () => (scenario === 'on_bad_overlay'
    ? { ok: false, problems: ['_kf_c2.py does not compile: SyntaxError'], manifest_sha256: '', files: 3 }
    : { ok: true, problems: [], manifest_sha256: 'b'.repeat(64), files: 3 }),
  'scan-incomplete-ab': () => ({ incomplete: [] }),
  'e2e_integrator:finalize': () => ({ final_overlay: `${EV}/final/overlay`, final_throughput_tok_s: 100 }),
  'architect:report': () => ({ throughput_speedup: 1, report_path: `${EV}/architect_report.md` }),
  'director:validate': () => ({ director_verified_throughput_tok_s: 100, throughput_speedup: 1, validation_status: 'validated',
    output_parity: 'pass' }),
  clock: () => ({ epoch: 1700000000 }),
  'fusion_analyst:analyze': () => (scenario === 'on_error' ? null : { topk_json: `${EV}/kernel_fusion/analysis/topk.json`,
    report_path: `${EV}/kernel_fusion/analysis/REPORT.md`, report_md: '# report', candidates: REGIONS,
    recommended: [...(AGX ? ['c1', 'c2', 'c3'] : ['c1', 'c2']), ...(HEAD ? ['c4'] : []), ...(MEGA ? ['c5', 'c6'] : [])],
    hotspots: HOTSPOTS }),
  'kernel_extractor:prepare baseline': () => prepared('baseline', [['k_norm', 5, 'norm']], HEAD ? [AX_HEAD] : [], DEFERRED),
  'kernel_extractor:prepare deferred h_idx': () => prepared('deferred_h_idx', [], [AX_IDX]),
  'bakeoff h_idx': () => ({ gate: 'no_win', isolated_speedup: 1.0, measured: true, reason: 'mock: no faster backend',
    author_plan: [] }),
  'integrate kf_c5': () => fusedInteg('kf_c5', 0.5, { e2e_throughput_tok_s: 100.5 }),
  'overlay-check kf_c5': () => ({ ok: true, problems: [], manifest_sha256: 'f'.repeat(64), files: 2 }),
  'integrate k_norm': () => integ('k_norm', 'accepted', 2, { e2e_throughput_tok_s: 120 }),
  'integrate kf_c1': () => fusedInteg('kf_c1', 1, { e2e_throughput_tok_s: HEAD ? 108 : 101 }),
  'overlay-check kf_c1': () => ({ ok: true, problems: [], manifest_sha256: 'c'.repeat(64), files: 4 }),
};
for (const n of ['mk_norm', 'mk_gemm', 'kf_c2', 'kf_c4', 'k_x']) answers[`extract ${n}`] = () => ext(n);
for (const [n, pct] of [['kf_c1', 4], ['kf_c2', 6], ['kf_c4', 22], ['kf_c5', 8]]) {
  answers[`kernel_extractor:prepare ${n}`] = () => prepared(n, [[n, pct, 'fusion']]);
}
for (const i of [1, 2, 3]) {
  answers[`integrate h_gemm:kf_c4 (finish ${i})`] = () => headInteg('kf_c4', 'incomplete', 0);
  for (const n of ['mk_gemm', 'kf_c2']) answers[`integrate ${n} (finish ${i})`] = () => integ(n, 'incomplete', 0);
}

const backend = {
  name: 'claude',
  async runAgent({ prompt, label }) {
    calls.push({ label, prompt });
    if (String(label).startsWith('persist-e2e-checkpoint:')) {
      const target = (/at "([^"]+)"/.exec(prompt) || [])[1] || '';
      return { text: JSON.stringify({ written: true, path: target, checkpoint_sha256: 'a'.repeat(64) }) };
    }
    const hb = String(label).startsWith('handback ') ? () => ((scenario === 'on_bad_handback' && label === 'handback kf_c2')
      ? { ok: false, problems: ['support.json is missing or not a JSON object'], warnings: [] }
      : { ok: true, problems: [], warnings: [], handback: `${EV}/kernel_fusion/handback/${label.slice(9)}`, speedup: 1.3 }) : null;
    const a = answers[label] || answers[String(label).replace(/^integrate (kf_c\d):\1\b/, 'integrate $1')] || hb;
    return { text: JSON.stringify(a ? a(prompt) : null) };
  },
};
const rt = createRuntime({ backend, concurrency: 16, schemaRetries: 0, log: (m) => { logs.push(String(m)); } });
const workflow = async (ref, wfArgs) => {
  lanes.push({ script: (ref && ref.scriptPath) || '', ...wfArgs });
  const short = String(wfArgs.kernel_path || '').split('/').pop();
  const iso = { kf_c1: 1.4, kf_c2: 1.3, kf_c4: 1.5 }[short] || 1.1;
  return { eval_dir: `${EV}/kernels/_exp/${short}`, final_patch: `${EV}/kernels/_exp/${short}/final_patch.diff`,
    final_geomean: iso, final_weighted: iso, final_speedup: iso, validation_status: 'accepted', winner: { source: 'triton' },
    report_path: `${EV}/kernels/_exp/${short}/tech_lead_report.md`,
    // A mode=mega lane reports whether it selected a finalist; *_nodeliver: it did not. Its registry holds a scored
    // candidate (*_scored, *_unvouched) or none; only *_scored has the lane vouch for it as mega_provisional.
    ...(wfArgs.mode === 'mega' ? { mode: 'mega', mega_deliverable: !scenario.includes('nodeliver'),
      ...(scenario.includes('nodeliver') ? { final_speedup: 0, final_weighted: 0, final_geomean: 0,
        mega_candidate_registry: scenario.includes('scored') || scenario.includes('unvouched')
          ? [{ id: 'cand_a', status: 'scored', absolute_score: 1.2, patch: `${EV}/kernels/_exp/${short}/cand_a.diff` },
            { id: 'cand_b', status: 'runnable', absolute_score: 1.5, patch: `${EV}/kernels/_exp/${short}/cand_b.diff` }]
          : [],
        ...(scenario.includes('scored') ? { mega_provisional: { id: 'cand_a', patch: `${EV}/kernels/_exp/${short}/cand_a.diff`,
          head: 'abc1234', absolute_score: 1.2, reason: 'finalist re-test not run: time budget exhausted' } } : {}) } : {}) } : {}) };
};
const args = {
  workflow_dir: WF_DIR, kernel_workflow_dir: path.resolve(WF_DIR, '..', 'kernel_workflow'),
  model_path: '/models/mock', launch_script: '/models/launch.sh', gpu_ids: '0,1', expected_gfx: 'gfx942',
  expected_target: 'mi300x', backend: 'sglang', isl: 1024, osl: 256, conc: 16,
  ...(KF_ON ? { kernel_fusion: 'true' } : {}),
  ...(AGX ? { workload_kind: 'agentx_trace_replay' } : {}),
  ...(scenario === 'off_false' ? { kernel_fusion: 'false' } : {}),
  ...(scenario === 'on_fast' ? { fast_mode: 'true' } : {}),
  ...(scenario === 'on_deep' ? { deep_mode: 'true' } : {}),
  ...(scenario === 'on_config_error' ? { kf_config_errors: 'kf_trace_dir does not exist: /nope' } : {}),
  ...(scenario === 'on_topk' ? { kf_topk_json: '/data/topk.json', kf_topk: { recommended: ['c1', 'c2'], hotspots: HOTSPOTS,
    candidates: CANDS.map((c) => (c.id === 'c2' ? { ...c, seam: C2_SEAM } : c)) } } : {}),
  ...(scenario.includes('budget1') ? { head_budget: 1 } : {}),
  ...(scenario.includes('rule') ? {} : { head_multi_min_pct: 0, kf_stack_on_head: 'false' }),
  ...(scenario.includes('levels') ? { kf_implementable_levels: 'L1,L2' } : {}),
  ...(scenario.includes('megamode') ? { kf_mega_mode: 'true', kf_mega_args: { mega_candidate_timeout_s: 7200, gpu_ids: '9', budget: 99 } } : {}),
  ...(scenario === 'on_setup' ? { phases: 'setup' } : {}),
  ...(scenario === 'on_resume' ? { phases: 'kernel,final',
    state: JSON.parse(await readFile(process.env.KF_MOCK_STATE, 'utf8')) } : {}),
};

const body = (await readFile(script, 'utf8')).replace(/^\uFEFF/, '')
  .replace(/^[ \t]*export\s+(?=(const|let|var|function|class|async|default)\b)/gm, '');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
let result = null, error = '';
try {
  result = await new AsyncFunction('agent', 'parallel', 'pipeline', 'phase', 'log', 'workflow', 'args', 'budget', body)(
    rt.agent, rt.parallel, rt.pipeline, rt.phase, rt.log, workflow, args, rt.budget);
} catch (e) {
  error = String((e && e.stack) || e);
}
process.stdout.write(JSON.stringify({ ok: !error, error, result, calls, lanes, logs }) + '\n', () => process.exit(0));
