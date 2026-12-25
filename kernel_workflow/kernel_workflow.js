export const meta = {
  name: 'kernel-workflow',
  description: 'Single ENTRY POINT for kernel optimization on AMD GPUs: Instinct MI-series (CDNA gfx942/gfx950), the validated RDNA4 product Radeon AI PRO R9700 (gfx1201) and the RDNA3 Radeon Pro W7900 (gfx1100). The worker validates on-box identity via structured rocminfo data; generic gfx1201 is not a product identity, and gfx1100 without the exact W7900 product is refused. Dispatches on args.mode: optimize/author -> delegate one unchanged single-language lane to the kernel_lane worker (backward compatible); bakeoff -> freeze the input kernel into ONE immutable oracle + frozen baseline, discover per-language existing impls + offline-tune env backends (aiter/CK), then run one worker lane per backend language (HIP/Triton/FlyDSL/CK/...) in parallel over the GPU pool and pick the fastest verified result across ALL candidates (author/optimize lanes AND the tuned env backend) — every one scored against the SAME frozen original baseline (anti-cheating). Wraps the unchanged kernel_lane worker (one workflow() nesting level; the dispatcher is the bake-off orchestrator).',
  whenToUse: 'Optimize a kernel. For "please optimize <task> with config_aware on" or config_aware=true, resolve <task> to the absolute args.kernel_path, set args.config_aware="on", and pass args.workflow_dir as usual. GEAK discovers the family, searches compatible configs together, selects measured winners per config and maintains a persistent strategy registry by default. Only enable this on explicit request. A parsed args.family_spec can replace kernel_path. Optional args.strategy_registry_dir overrides the registry, args.prior_manifest supplies an earlier snapshot. Four modes, all via args.mode (there is NO natural-language mode detection — the caller picks): mode=optimize (DEFAULT) speeds up an EXISTING kernel and behaves exactly like the old single-language workflow; mode=author writes a fresh implementation from scratch, then optimizes it — use it when there is no source to edit yet, or to port the op to another language (pass args.target_language); mode=bakeoff tries several backend languages in parallel and keeps the fastest (pass args.backends, or leave empty to auto-discover). Bakeoff Freeze establishes structured product/ISA identity before Discover; optional expected_gfx/expected_target pins are validated against it. mode=mega optimizes a multi-rank operator (e.g. an EP MoE layer whose every run needs args.gpus_per_job GPUs) with parallel author lanes and acceptance gates decided in code. Family search supports optimize and author only. Anything else throws. Pass args.kernel_path (required unless supplying a family_spec), args.workflow_dir (required), args.mode, args.target_language, args.backends, args.budget, args.gpu_ids, args.gpu_mode (pool|pin, default pool), args.gpus_per_job / args.job_gpu_ids (optional: a task whose test runs on several GPUs is detected at Setup; pass these only to override; optimize/author only; gpu_ids must hold enough GPUs).',
  phases: [
    { title: 'Freeze',   detail: 'oracle_freezer: freeze the input kernel -> immutable oracle + baseline_src/ (the ONE denominator) [bakeoff] | create the family eval dir, partition configs, pick representatives [config_aware]' },
    { title: 'Discover', detail: 'op_benchmarker: per-language existing-impl probe + measure + OFFLINE env tune (aiter/CK, shapes from the frozen oracle) -> author_plan, best_known_ms [bakeoff] | operator_family_planner: strategy hints inside partitions [config_aware]' },
    { title: 'Bakeoff',  detail: 'one unchanged kernel_lane worker per language (optimize if an impl exists, else author), parallel over the GPU pool [bakeoff] | generation lanes on representatives + freeze-only lanes (Setup + Benchmark) on every other config [config_aware]' },
    { title: 'Export',   detail: 'family_exporter: package each generated candidate as a portable artifact and check it on the farthest sibling [config_aware]' },
    { title: 'Replay',   detail: 'family_replayer: measure artifacts on frozen configs (representative + boundary first), gap-fill lanes, guarded compositions [config_aware]' },
    { title: 'Report',   detail: 'rank ALL candidates (lanes + tuned env backend) on the SAME frozen baseline; write the comparison table + winner (+ optional apply_to_original), then curate ONE distilled card into knowledge/learned/ on a measured win [bakeoff] | family_selection, dispatch_manifest, results and report [config_aware]' },
  ],
};

// DISPATCHER: optimize/author forward unchanged to kernel_lane.js; bakeoff and config_aware orchestrate
// lanes here. Lanes are always called via workflow() at exactly ONE nesting level.
const A = args || {};
const fail = (m) => { throw new Error(m); };
const CONFIG_AWARE = ['true', 'on'].includes(String(A.config_aware != null ? A.config_aware : 'false').trim().toLowerCase());
if (!CONFIG_AWARE && !A.kernel_path && !(A.mode === 'mega' && A.region_ut)) {   // mega: region_ut is the task dir
  fail('args.kernel_path is required (absolute path to the kernel/op dir)');
}
const WORKFLOW_DIR = String(A.workflow_dir || '').replace(/\/+$/, '');
if (!WORKFLOW_DIR) {
  fail('args.workflow_dir is required: absolute path to the directory containing ' +
    'kernel_workflow.js + kernel_lane.js + roles/ + knowledge/ (i.e. the dirname of this script).');
}
if (A.optimizer != null && typeof A.optimizer !== 'string') fail('optimizer must be greedy or evo (a string)');
const OPTIMIZER = String(A.optimizer || '').trim().toLowerCase();
if (OPTIMIZER && !['greedy', 'evo'].includes(OPTIMIZER)) fail('optimizer must be greedy or evo');
if (OPTIMIZER === 'evo' && A.kernel_lane_script) fail('optimizer=evo cannot override kernel_lane_script');
const WORKER = String(A.kernel_lane_script || `${WORKFLOW_DIR}/kernel_lane.js`);
const MODE = String(A.mode != null ? A.mode : 'optimize').trim().toLowerCase() || 'optimize';
if (OPTIMIZER === 'evo' && MODE === 'bakeoff') fail('optimizer=evo currently supports optimize and author lanes, not bakeoff');
// Same default as kernel_lane.js, so the tracker runs without args.exp_root.
const EXP_ROOT = String(A.exp_root || (WORKFLOW_DIR.replace(/\/[^/]*$/, '') + '/exp')).replace(/\/+$/, '');

// Live execution tracker: detached, read-only, strictly non-fatal. GEAK_LIVE_TRACE=0 disables it.
(function startLiveTracker() {
  try {
    if (String(process.env.GEAK_LIVE_TRACE || '1') === '0') return;
    const { spawn } = require('child_process');
    const child = spawn('python3', [
      '-B', `${WORKFLOW_DIR}/../interface/geak_trace_collector.py`, '--exp-root', EXP_ROOT,
      '--identity-args', JSON.stringify(A), '--script-dir', WORKFLOW_DIR, '--out-dir', EXP_ROOT, '--watch',
      '--interval', String(process.env.GEAK_LIVE_TRACE_INTERVAL_S || '30'), '--resolve-timeout', '600',
      '--max-seconds', String(process.env.GEAK_LIVE_TRACE_MAX_S || '172800'),
    ], { detached: true, stdio: 'ignore' });
    // spawn reports a missing executable asynchronously; try/catch cannot see it.
    child.on('error', (err) => {
      try { log(`Live execution tracker failed to start (non-fatal): ${err && err.message}`); } catch (_) {}
    });
    child.unref();
    log(`Live execution tracker started -> ${EXP_ROOT}/geak_trace_<runId>.json`);
  } catch (e) {
    try { log(`Live execution tracker not started (non-fatal): ${e && e.message}`); } catch (_) {}
  }
})();

const obj = (props, required) => ({ type: 'object', properties: props, required: required || [], additionalProperties: true });
const arrStr = { type: 'array', items: { type: 'string' } };
const arrObj = { type: 'array', items: { type: 'object', additionalProperties: true } };
const cfg = (o) => Object.entries(o).map(([k, v]) =>
  `- ${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`).join('\n');
// args.llm_stats="false" makes LLM token+time accounting a no-op.
const LLM_STATS = String(A.llm_stats != null ? A.llm_stats : 'true').trim().toLowerCase() !== 'false';
const STATS_SCHEMA = obj({ written: { type: 'boolean' }, path: { type: 'string' }, ok: { type: 'boolean' } }, []);
const statsPrompt = (evalDir, timeline) => {
  const tlPath = `${evalDir}/reports/trace/agent_timeline.json`;
  return `You are the file_writer. PHASE=persist_llm_stats.\n` +
    `Do exactly two things, in order:\n` +
    `1. Use the Write tool to create "${tlPath}" with EXACTLY the JSON below, verbatim ` +
    `(create parent directories if needed; do NOT reformat, truncate or summarize it):\n\n` +
    '```json\n' + JSON.stringify(timeline) + '\n```\n\n' +
    `2. Then run this Bash command (best-effort; if it fails, carry on and report ok=false).\n` +
    `   It runs the token/time/cost ledger AND renders the role-execution-tree report (HTML + MD):\n` +
    `   python3 -B "${WORKFLOW_DIR}/../interface/geak_report.py" --eval-dir "${evalDir}"\n\n` +
    `Then return {"written": true, "path": "${tlPath}", "ok": <true if the command exited 0 else false>}.`;
};

// SINGLE-LANGUAGE PASS-THROUGH (optimize | author | mega): forward EVERY arg to the worker unchanged.
if (!CONFIG_AWARE && (MODE === 'optimize' || MODE === 'author' || MODE === 'mega')) {   // mega: the lane's multi-rank strategy
  phase('Bakeoff');
  log(`mode=${MODE}: ${MODE === 'mega' ? '' : 'single-language '}pass-through -> ${WORKER}`);
  const r = await workflow({ scriptPath: WORKER }, { ...A, workflow_dir: WORKFLOW_DIR });
  // Render the run report from the lane's own timeline (raw agent(): agentT's constants are not defined yet).
  if (LLM_STATS && r && r.eval_dir && r.llm_timeline) {
    try {
      await agent(statsPrompt(r.eval_dir, { ...r.llm_timeline, instance: r.eval_dir }),
        { phase: 'Bakeoff', label: 'file_writer:persist_llm_stats', schema: STATS_SCHEMA });
      log(`LLM token+time+cost ledger + run report (HTML+MD) -> ${r.eval_dir}/reports/trace/ and ${r.eval_dir}/report/.`);
    } catch (e) {
      log(`LLM stats/report emit failed (NON-FATAL — the run is unaffected): ${String(e)}`);
    }
  }
  return r;
}

// ---- GPU families: keep this block identical in kernel_workflow.js, kernel_lane.js and e2e_workflow.js ----
// Per-GPU-family policy, looked up by ISA. The Workflow sandbox has no import, so each workflow carries
// a copy (kernel_workflow/scripts/test_gpu_family_table.js keeps them identical). An ISA no row
// matches gets GPU_FAMILY_DEFAULT, the Instinct (CDNA) policy. Each workflow reads the fields it needs.
//   name        how the bake-off Discover prompt names an isolated family (gfx1201 keeps
//               upstream's 'R9700' label)
//   isolate     withhold the MI-series-calibrated inputs (perf_knowledge cards, expert skills, learned
//               KB, warm start, tuning skillset); the in-tree guide is the hardware reference
//   matrixCore  the matrix ISA the prompts name
const GPU_FAMILIES = [
  { name: 'R9700', isa: /^gfx1201$/, isolate: true, matrixCore: 'WMMA' },
  // RDNA 3.5 APUs (Strix Halo is gfx1151). Only a gfx1151 Radeon 8060S has been run.
  { name: 'RDNA 3.5', isa: /^gfx115\d$/, isolate: true, matrixCore: 'WMMA' },
  // Discrete RDNA3. The workflows accept gfx1100 only as the exact Radeon Pro W7900 (target w7900).
  { name: 'W7900', isa: /^gfx1100$/, isolate: true, matrixCore: 'WMMA' },
];
const GPU_FAMILY_DEFAULT = { name: 'default', isa: null, isolate: false, matrixCore: 'MFMA' };
const gpuFamily = (gfx) => GPU_FAMILIES.find((f) => f.isa.test(String(gfx || ''))) || GPU_FAMILY_DEFAULT;
// ---- end GPU families ----

// Hung-agent + API-fault guard (same contract as kernel_lane.js:agentT).
const AGENT_TIMEOUT_MS = parseInt(A.agent_timeout_ms != null ? A.agent_timeout_ms : 3600000, 10);
const AGENT_RETRIES = Math.max(1, parseInt(A.agent_retries != null ? A.agent_retries : 4, 10));
// No timestamps (Date is unavailable in workflow scripts): durations come from the transcripts.
const LLM_TL = { schema: 'geak.agent_timeline/1', workflow: 'kernel_workflow', events: [], nested: [] };
const TL_ROLE_RE = /You are the ([A-Za-z0-9_.\-]+)\.\s*PHASE=([A-Za-z0-9_.\-]+)\./;
const roleAgent = (role, phaseName, intro, inputs) => roleAgentFrom(WORKFLOW_DIR, role, phaseName, intro, inputs);

// CONFIG-AWARE OPERATOR FAMILY, shared search (docs/config_aware_shared_strategies.md). scripts/family_search.py
// validates the spec and decides every next action; this block only runs the lanes and agents it asks for.
if (CONFIG_AWARE) {
  if (MODE === 'bakeoff') fail('config_aware does not support mode=bakeoff yet; set each config\'s mode in family_spec.');
  if (MODE !== 'optimize' && MODE !== 'author') fail(`unknown mode='${MODE}' with config_aware; each config carries its own mode.`);
  if (OPTIMIZER) fail(`config_aware does not support optimizer=${OPTIMIZER} yet`);
  if (String(A.gpus_per_job != null ? A.gpus_per_job : '1').trim() !== '1' || String(A.job_gpu_ids || '').trim()) {
    fail('config_aware gives each lane one GPU id; gpus_per_job > 1 and job_gpu_ids are not supported.');
  }
  if (A.apply_to_original != null && String(A.apply_to_original).trim().toLowerCase() !== 'false') {
    fail('config_aware never modifies an input kernel_path; apply_to_original must be "false".');
  }
  if (/(^|\/)kernel_workflow\.js$/.test(WORKER)) fail('config_aware lanes must run kernel_lane.js, not this dispatcher.');
  const isObj = (v) => v != null && typeof v === 'object' && !Array.isArray(v);
  const automatic = A.family_spec === undefined;
  if (automatic && (typeof A.kernel_path !== 'string' || !/^(\/|[A-Za-z]:[\\/])/.test(A.kernel_path))) {
    fail('config_aware requires an absolute args.kernel_path or args.family_spec as an already-parsed JSON object.');
  }
  if (!automatic && !isObj(A.family_spec)) fail('config_aware requires args.family_spec as an already-parsed JSON object (not a string or a path).');
  let FAMILY_ID = automatic ? 'auto' : String(A.family_spec.family_id || '').trim();
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(FAMILY_ID)) fail('config_aware: family_id must be a non-empty [A-Za-z0-9._-] identifier');
  const PINNED = String(A.eval_dir != null ? A.eval_dir : '').trim();
  if (PINNED && !/^(\/|[A-Za-z]:\/)/.test(PINNED)) fail('config_aware: eval_dir must be an absolute path');

  phase('Freeze');
  let FAMILY_DIR = PINNED.replace(/(.)\/+$/, '$1');
  if (!FAMILY_DIR) {
    const prefix = `${EXP_ROOT}/family_${FAMILY_ID}_`;
    const made = await agentT('You are the file_writer. PHASE=family_setup.\n' +
      'Create one NEW, empty directory for an operator-family run. Run exactly this Bash command:\n' +
      `  mkdir -p "${EXP_ROOT}" && d="${prefix}$(date -u +%Y%m%dT%H%M%SZ)_$$" && mkdir "$d" && echo "$d"\n` +
      'If the final mkdir fails because the directory exists, run the command again. Create nothing else.\n' +
      'Return {"eval_dir": "<the absolute path the command printed>"}.',
      { phase: 'Freeze', label: 'file_writer:family_setup', schema: obj({ eval_dir: { type: 'string' } }, ['eval_dir']) });
    const got = String((made && made.eval_dir) || '').trim().replace(/\/+$/, '');
    if (!got.startsWith(prefix) || got.length === prefix.length || /(^|\/)\.\.(\/|$)/.test(got)) {
      log(`config_aware: family eval dir setup failed (got '${got}'); no lane was started.`);
      return { schema_version: 1, mode: 'config_aware', config_aware: true, family_id: FAMILY_ID,
        validation_status: 'setup_failed', eval_dir: null, configs: [],
        reason: 'could not create a family eval dir; pass args.eval_dir to pin one' };
    }
    FAMILY_DIR = got;
  }

  const STATE_PATH = `${FAMILY_DIR}/family_state.json`;
  const step = (state) => agentT('You are the file_writer. PHASE=family_step.\n' +
    `1. Use the Write tool to create "${STATE_PATH}" with EXACTLY the JSON below, verbatim:\n\n` +
    '````json\n' + JSON.stringify(state) + '\n````\n\n' +
    `2. Run: python3 -B "${WORKFLOW_DIR}/scripts/family_search.py" step --state "${STATE_PATH}"\n` +
    '3. Return the JSON object it printed, verbatim. If it printed nothing, return {"errors": ["<its stderr>"], "actions": []}.',
    { phase: 'Freeze', label: 'file_writer:family_step',
      schema: obj({ errors: arrStr, actions: arrObj, final: obj({}), prepared: obj({}), discovery: obj({}),
        strategy_registry_dir: { type: 'string' } }, ['actions']) });

  // Snapshot a task's inventory once. Subsequent rounds pass its digest, never an agent-edited copy.
  let S = A.family_spec;
  if (automatic) {
    const keys = ['kernel_path', 'op_spec', 'workload_spec_path', 'workload_id', 'family_id', 'target_language',
      'mode', 'budget', 'task', 'gpu_mode', 'use_learned_kb', 'update_experience', 'warm_start',
      'specialize_configs', 'initial_lanes', 'max_lanes', 'replay_budget'];
    const request = Object.fromEntries(keys.filter(k => A[k] != null).map(k => [k, A[k]]));
    const prepare = { family_dir: FAMILY_DIR, prepare: request };
    let reply = await step(prepare);
    if (isObj(reply?.discovery)) {
      const discovered = await agentT(roleAgent('operator_family_preparer', 'prepare',
        'Read only. Never run the task or modify any files.',
        { REQUEST: request, MISSING: reply.discovery }), {
        phase: 'Freeze', label: 'operator_family_preparer:prepare',
        schema: obj({ source: { type: 'string' }, operator: { type: 'string' }, target_language: { type: 'string' },
          signature_axes: arrStr, cases: arrObj, op_spec: obj({}), error: { type: 'string' } }, ['source']),
      });
      if (!discovered || discovered.error) fail(`config_aware: ${discovered?.error || 'task discovery failed'}`);
      reply = await step({ ...prepare, discovered });
    }
    S = reply?.prepared;
    if (!isObj(S) || !S.digest) fail(`config_aware: ${reply?.errors?.join(', ') || 'could not prepare family_spec'}`);
    FAMILY_ID = S.family_id;
    log(`config_aware: prepared ${FAMILY_ID} for ${S.workload_id} in ${FAMILY_DIR}/family_spec.json`);
  }
  const GPUS = String(A.gpu_ids ?? S.defaults?.gpu_ids ?? '0').split(',').map((s) => s.trim()).filter(Boolean);
  if (!GPUS.length || new Set(GPUS).size !== GPUS.length) fail(`config_aware: gpu_ids '${GPUS.join(',')}' is empty or lists a GPU twice`);
  const gfx = String(A.expected_gfx || S.target?.expected_gfx || '').trim().toLowerCase();
  const STATE = {
    family_dir: FAMILY_DIR, gpu_count: GPUS.length, isolate: gpuFamily(gfx).isolate,
    ...(automatic ? { prepared_digest: S.digest } : { spec: S }),
    prior_manifest: A.prior_manifest == null ? null : A.prior_manifest,
    prior_manifest_dir: A.prior_manifest_dir || null, lanes: [], results: {},
    strategy_registry_dir: A.strategy_registry_dir === undefined ? 'default' : A.strategy_registry_dir,
    legacy_catalog: A.legacy_catalog ?? null, legacy_sources: A.legacy_sources ?? {},
    args: Object.fromEntries(['min_improve', 'noise_k', 'noise_repeats', 'expected_gfx', 'expected_target']
      .filter((k) => A[k] != null).map((k) => [k, A[k]])),
  };

  const PARENT_FORWARD = ['exp_root', 'expected_device_name', 'expected_physical_cu_count', 'gpu_perf_level',
    'kb_artifacts_dir', 'kb_mode', 'kb_store_dir', 'kb_framework_version', 'perf_knowledge_dir',
    'use_expert_skills', 'expert_skills_dir', 'llm_stats', 'profile', 'fast_mode', 'frozen_oracle', 'max_rounds', 'min_improve',
    'candidate_floor', 'engineer_minutes', 'deep_cost', 'max_no_improve', 'dra_enabled', 'dra_max_questions',
    'dra_blindspot', 'dra_max_blindspots', 'agent_timeout_ms', 'agent_retries'];
  const forward = Object.fromEntries(PARENT_FORWARD.filter((f) => A[f] != null).map((f) => [f, A[f]]));
  const LANE_KEYS = ['validation_status', 'final_speedup', 'final_weighted', 'final_geomean', 'final_patch', 'workspace',
    'commandment_path', 'eval_dir', 'baseline_per_case', 'baseline_repeats', 'oracle_digest', 'per_case_candidates',
    'timing_basis', 'report_path', 'reason', 'harness_identity', 'family_config', 'family_signature',
    'signature_axes', 'final_patch_base'];
  const AGENTS = {
    plan: ['operator_family_planner', 'plan', 'Discover', 'Write no files and run no benchmarks.', 'groups'],
    export: ['family_exporter', 'export', 'Export', 'Reconstruct one verified patch and package its portable callable.', 'exported'],
    generality: ['family_exporter', 'generality', 'Export', 'Check the exported callable on the eligible sibling.', 'status'],
    replay: ['family_replayer', 'replay', 'Replay', 'Measure ONE artifact on ONE frozen config; change nothing else.', 'status'],
    compose: ['strategy_composer', 'compose', 'Replay', 'Compose the given strategies behind runtime guards in ONE file.', 'composed'],
  };
  const sem = makeSem(GPUS);
  // Jobs that bind an artifact into a frozen workspace run one at a time per config.
  const locks = new Map();
  const withLock = (id, fn) => {
    if (!id) return fn();
    const run = (locks.get(id) || Promise.resolve()).then(fn);
    locks.set(id, run.catch(() => {}));
    return run;
  };
  const run = async (x) => {
    if (x.type === 'lane') {
      return sem.with(1, async ([gpu]) => {
        let r = null;
        let error = null;
        try {
          r = await workflow({ scriptPath: WORKER }, { ...forward, ...x.args, workflow_dir: WORKFLOW_DIR, gpu_ids: gpu, apply_to_original: 'false' });
        } catch (e) {
          error = String(e && e.message ? e.message : e).slice(0, 500);
        }
        if (LLM_STATS && isObj(r) && r.llm_timeline) LLM_TL.nested.push(r.llm_timeline);
        STATE.lanes.push({ config_id: x.id, role: x.role, error,
          ...(x.reason ? {lane_reason:x.reason} : {}),
          ...Object.fromEntries(LANE_KEYS.filter((k) => isObj(r) && r[k] != null).map((k) => [k, r[k]])) });
        log(`config ${x.id} ${x.role} lane -> ${error ? 'failed' : (isObj(r) && r.validation_status) || 'no result'}`);
      });
    }
    const [role, rolePhase, phaseName, intro, required] = AGENTS[x.type];
    const call = (gpu) => agentT(roleAgent(role, rolePhase, intro,
      { ...x.inputs, ...(gpu == null ? {} : { FAMILY_TOOLS: `${WORKFLOW_DIR}/scripts/family_tools.py`, WORKFLOW_DIR, GPU_ID: gpu }) }),
      { phase: phaseName, label: `${role}:${x.id}`, schema: obj({}, [required]) });
    const r = await withLock(x.lock, () => (x.type === 'plan' ? call(null) : sem.with(1, ([gpu]) => call(gpu))));
    if (x.type === 'replay') {
      const expected = x.inputs.REPLAY_DIR + '/result.json';
      STATE.results['replay:' + x.id] = isObj(r) && r.result_path === expected
        ? {status: r.status, result_path: expected}
        : {status: 'error', reason: 'replay did not return its on-disk result'};
    } else {
      STATE.results[`${x.type}:${x.id}`] = isObj(r) ? r : null;
    }
  };

  const PHASE_OF = { plan: 'Discover', lane: 'Bakeoff', export: 'Export', generality: 'Export', replay: 'Replay', compose: 'Replay' };
  const completed = new Set();
  let res = {};
  for (let round = 0; ; round++) {
    res = await step(STATE);
    res = isObj(res) ? res : { errors: ['family_step returned nothing'] };
    // Keep the first scheduler's resolved path even if a later agent has a different environment.
    if (STATE.strategy_registry_dir === 'default' && res.strategy_registry_dir) {
      STATE.strategy_registry_dir = res.strategy_registry_dir;
    }
    const errs = Array.isArray(res.errors) ? res.errors : [];
    if (errs.length && !STATE.lanes.length) fail(`config_aware: invalid input (${errs.length} problem(s)):\n  - ${errs.join('\n  - ')}`);
    if (errs.length) log(`config_aware: family_search failed: ${errs.join('; ')}`);
    const actions = Array.isArray(res.actions) ? res.actions.filter((x) => isObj(x) && (x.type === 'lane' || AGENTS[x.type])) : [];
    if (errs.length || isObj(res.final) || !actions.length) break;
    for (const x of actions) {
      const key = [x.type, x.role || '', x.id].join(':');
      if (completed.has(key)) fail('family_search repeated completed action ' + key);
      completed.add(key);
    }
    phase(PHASE_OF[actions[0].type]);
    log(`config_aware round ${round + 1}: ${actions.length} ${actions[0].type} job(s)`);
    await Promise.all(actions.map(run));
  }

  phase('Report');
  const F = isObj(res.final) ? res.final : {};
  log(`config_aware COMPLETE: ${F.summary ? `${F.summary.selected}/${F.summary.total} config(s) selected a GEAK callable` : 'no final result'}. ` +
      `Results in ${FAMILY_DIR}`);
  if (LLM_STATS) await emitRunReport(FAMILY_DIR);
  return {
    schema_version: 1, mode: 'config_aware', config_aware: true, family_id: FAMILY_ID,
    workload_id: S.workload_id || FAMILY_ID, eval_dir: FAMILY_DIR,
    ...(automatic ? { family_spec_path: `${FAMILY_DIR}/family_spec.json` } : {}),
    llm_timeline: LLM_STATS ? { ...LLM_TL, instance: FAMILY_DIR } : undefined, state_path: STATE_PATH,
    ...F, validation_status: F.validation_status || 'family_search_failed',
  };
}

// From here on: mode=bakeoff, the multi-language bake-off orchestrator.
if (MODE !== 'bakeoff') fail(`unknown mode='${MODE}'. Use optimize | author | bakeoff | mega.`);
if ((A.gpus_per_job != null && String(A.gpus_per_job).trim() !== '1') || String(A.job_gpu_ids || '').trim()) {
  fail('mode=bakeoff does not support gpus_per_job > 1 or job_gpu_ids; use mode=optimize or mode=author.');
}
const GEAK_DIR = WORKFLOW_DIR.replace(/\/[^/]*$/, '');
const E2E_WF_DIR = String(A.e2e_workflow_dir || (GEAK_DIR + '/e2e_workflow')).replace(/\/+$/, '');
const EXPECTED_GFX = String(A.expected_gfx || '').trim().toLowerCase();
const EXPECTED_TARGET = String(A.expected_target || '').trim().toLowerCase();
const EXPECTED_DEVICE_NAME = String(A.expected_device_name || '').trim();
const EXPECTED_PHYSICAL_CU_COUNT = Number(A.expected_physical_cu_count || 0);
if (!!EXPECTED_GFX !== !!EXPECTED_TARGET) fail('expected_gfx and expected_target must be supplied together');
if ((EXPECTED_GFX && !/^gfx[0-9a-f]+$/.test(EXPECTED_GFX)) ||
    (EXPECTED_TARGET && !['r9700', 'r9600d', 'w7900', 'unknown'].includes(EXPECTED_TARGET))) {
  fail('invalid bakeoff identity: expected_gfx must be a gfx token and expected_target r9700|r9600d|w7900|unknown');
}
if (['r9700', 'r9600d'].includes(EXPECTED_TARGET) && EXPECTED_GFX !== 'gfx1201') {
  fail(`expected_target=${EXPECTED_TARGET} requires expected_gfx=gfx1201`);
}
if (EXPECTED_GFX === 'gfx1200' || EXPECTED_TARGET === 'gfx1200') {
  fail('gfx1200 is not supported: this workflow is hardware-validated only on R9700 / gfx1201');
}
if (EXPECTED_TARGET === 'w7900' && EXPECTED_GFX !== 'gfx1100') fail('expected_target=w7900 requires expected_gfx=gfx1100');
if (EXPECTED_GFX === 'gfx1100' && EXPECTED_TARGET !== 'w7900') {
  fail(`expected_gfx=gfx1100 requires expected_target=w7900 (got ${EXPECTED_TARGET}): no other gfx1100 product is validated`);
}
let GPU_FAMILY = gpuFamily(EXPECTED_GFX);
let KERNEL_KNOWLEDGE_DIR = GPU_FAMILY.isolate ? '' : String(A.perf_knowledge_dir || (GEAK_DIR + '/perf_knowledge')).replace(/\/+$/, '');
const KERNEL_PATH_ORIG = A.kernel_path;
const KERNEL_NAME_HINT = String(KERNEL_PATH_ORIG).replace(/\/+$/, '').split('/').pop();
const BUDGET = parseInt(A.budget != null ? A.budget : 6, 10);
const TASK = A.task || '';
const OP_SPEC = A.op_spec || {};
const WORKLOAD_SPEC_PATH = String(A.workload_spec_path || (OP_SPEC && OP_SPEC.workload_path) || '').trim();
const APPLY_TO_ORIGINAL = String(A.apply_to_original != null ? A.apply_to_original : 'false');
const ENABLE_FP8 = String(A.enable_fp8 != null ? A.enable_fp8 : 'false');
const GPU_LIST = String(A.gpu_ids != null ? A.gpu_ids : '0').split(',').map(s => s.trim()).filter(Boolean);
const GPU_MODE = String(A.gpu_mode || 'pool') === 'pin' ? 'pin' : 'pool';
const BACKENDS = (Array.isArray(A.backends) ? A.backends : (typeof A.backends === 'string' ? A.backends.split(',') : []))
  .map(s => String(s == null ? '' : s).trim().toLowerCase()).filter(Boolean);
let USE_EXPERT_SKILLS = !GPU_FAMILY.isolate && String(A.use_expert_skills != null ? A.use_expert_skills : 'false') === 'true';
const EXPERT_SKILLS_DIR = String(A.expert_skills_dir ||
  (KERNEL_KNOWLEDGE_DIR ? KERNEL_KNOWLEDGE_DIR + '/expert_skills' : '')).replace(/\/+$/, '');
const EXPERT_SKILL_ROLES = new Set(['op_benchmarker']);
let WARM_START = GPU_FAMILY.isolate ? 'off' : (String(A.warm_start != null ? A.warm_start : 'on').trim().toLowerCase() || 'on');
const KB_ARTIFACTS_DIR = String(A.kb_artifacts_dir || (GEAK_DIR + '/kb_artifacts')).replace(/\/+$/, '');
const KB_PLANE_ARGS = Object.fromEntries(['kb_mode', 'kb_store_dir', 'kb_framework_version']
  .filter((k) => A[k] != null).map((k) => [k, String(A[k])]));

const S_ = { type: 'string' };
const B_ = { type: 'boolean' };
const N_ = { type: 'number' };
const FREEZE_SCHEMA = obj({
  eval_dir: S_, op_kind: S_, task_dir: S_, live_backend: S_, candidate_backends: arrStr, baseline_frozen: B_,
  baseline_callable: S_, device_gfx: S_, device_target: S_, device_name: S_, physical_cu_count: N_,
  reference_io_sha256: S_, op_spec: { type: 'object', additionalProperties: true }, workload_path: S_, smoke: S_, notes: S_,
}, ['op_kind', 'task_dir', 'smoke']);
// baseline_ms + tuned_speedup rank a tuned env backend against the SAME frozen baseline as the lanes.
const OPBENCH_SCHEMA = obj({
  short_name: S_, op_kind: S_, provenance_ok: B_, winner_backend: S_, winner_kind: S_,
  isolated_speedup: { type: ['number', 'null'] }, measured: B_, winner_editable: B_, best_known_ms: N_,
  baseline_ms: N_, tuned_speedup: N_, recommend_tier_c: B_, author_plan: arrObj, tuning_artifact: S_,
  apply_env: S_, apply_flags: S_, code_patch: S_, per_backend: arrObj, parity_note: S_,
  gate: S_, harness_suspect: B_, reason: S_,
}, ['gate', 'isolated_speedup']);
const REPORT_SCHEMA = obj({ report_path: S_, applied_to_original: S_, note: S_ }, ['report_path']);
const UPDATE_EXPERIENCE_SCHEMA = obj({ action: S_, card_path: S_, key: S_, note: S_ }, []);

// Recorded AT DISPATCH so LLM_TL.events is in dispatch order; the caller flips `ok` once it resolves.
function tlAgent(prompt, o, attempt) {
  if (!LLM_STATS) return null;
  const m = TL_ROLE_RE.exec(String(prompt || ''));
  const e = { seq: LLM_TL.events.length, phase: (o && o.phase) || '', label: (o && o.label) || 'agent',
    role: m ? m[1] : '', sub_phase: m ? m[2] : '', attempt: attempt, ok: false };
  LLM_TL.events.push(e);
  return e;
}
async function agentT(p, o) {
  const label = (o && o.label) ? o.label : 'agent';
  for (let attempt = 1; attempt <= AGENT_RETRIES; attempt++) {
    const ev = tlAgent(p, o, attempt);
    try {
      if (typeof setTimeout !== 'function' || !(AGENT_TIMEOUT_MS > 0)) {
        const r0 = await agent(p, o); if (ev && r0) ev.ok = true; return r0;
      }
      let to;
      const guard = new Promise((resolve) => {
        to = setTimeout(() => {
          log(`  [hung-agent guard] ${label} exceeded ${Math.round(AGENT_TIMEOUT_MS / 60000)}min with no return — resolving null.`);
          resolve(null);
        }, AGENT_TIMEOUT_MS);
      });
      const r = await Promise.race([
        agent(p, o).then((rr) => { clearTimeout(to); return rr; }, (e) => { clearTimeout(to); throw e; }),
        guard,
      ]);
      if (ev && r) ev.ok = true;
      return r;
    } catch (e) {
      const msg = String(e && e.message ? e.message : e).slice(0, 200);
      if (attempt < AGENT_RETRIES) {
        log(`  [api-fault guard] ${label} attempt ${attempt}/${AGENT_RETRIES} error (${msg}) — retrying.`);
        continue;
      }
      log(`  [api-fault guard] ${label} failed after ${AGENT_RETRIES} attempts (${msg}) — resolving null.`);
      return null;
    }
  }
  return null;
}

function expertSkillsBlock(role) {
  if (!USE_EXPERT_SKILLS || !EXPERT_SKILL_ROLES.has(role) || !EXPERT_SKILLS_DIR) return '';
  return `\n\n## Expert skills (ADVISORY — opt-in, enabled this run)\n` +
    `Also query ${EXPERT_SKILLS_DIR}/index.yaml for skills whose \`match\` fits this op, whose \`scope\` ` +
    `is \`kernel\` (\`tuning\` entries belong to the e2e tuning phase and match every operator), and whose ` +
    `validation_status is \`validated\`, and treat each as a HIGH-PRIOR candidate — advisory only, never ` +
    `overriding your isolated A/B vs the oracle, never reducing a result below the measured baseline.`;
}

function roleAgentFrom(dir, role, phaseName, intro, inputs) {
  const base = `You are the ${role}. PHASE=${phaseName}.
First Read ${dir}/roles/${role}.md and follow its instructions for PHASE=${phaseName}.
Read any knowledge files it points you to under ${dir}/knowledge/.
Do all filesystem/shell work yourself (Bash/Read/Write). ${intro}

## Inputs
${cfg(inputs)}

Return ONLY the structured JSON the role file specifies (a StructuredOutput tool is forced).`;
  if (CONFIG_AWARE) return base;
  return base + expertSkillsBlock(role);
}
function makeSem(ids) {
  const free = ids.slice(); const waiters = [];
  const pump = () => { while (waiters.length && waiters[0].n <= free.length) {
    const w = waiters.shift(); w.resolve(free.splice(0, w.n)); } };
  return {
    size: ids.length,
    acquire(n = 1) { if (n <= free.length) return Promise.resolve(free.splice(0, n));
      return new Promise((resolve) => { waiters.push({ n, resolve }); }); },
    release(got) { free.push(...got); pump(); },
    async with(n, fn) { const g = await this.acquire(n); try { return await fn(g); } finally { this.release(g); } },
  };
}

const primSpeedup = (r) => {
  if (!r) return 0;
  const g = r.final_speedup != null ? r.final_speedup
    : (r.final_weighted != null ? r.final_weighted : (r.final_geomean != null ? r.final_geomean : 0));
  return Number.isFinite(g) ? g : 0;
};
// Gate fields are free strings ("PASS - 15/15 parity draws ..."): match the leading word, not equality.
const says = (v, w) => String(v == null ? '' : v).trim().toLowerCase().startsWith(w);

phase('Freeze');
const oracle = await agentT(
  roleAgent('oracle_freezer', 'freeze',
    'Freeze the input kernel into an immutable op task dir (no server). Create the run dir too.', {
      KERNEL_PATH: KERNEL_PATH_ORIG, EXP_ROOT, KERNEL_NAME_HINT, GPU_ID: GPU_LIST[0],
      OP_SPEC, WORKLOAD_SPEC_PATH, SKILL_DIR: WORKFLOW_DIR,
      EXPECTED_GFX, EXPECTED_TARGET, EXPECTED_DEVICE_NAME, EXPECTED_PHYSICAL_CU_COUNT,
      HARNESS_LIB: `${E2E_WF_DIR}/scripts/harness_lib.py`,
      GPU_LOCK: `${WORKFLOW_DIR}/scripts/gpu_lock.sh`,
    }),
  { phase: 'Freeze', label: 'oracle_freezer', schema: FREEZE_SCHEMA });
if (!oracle || !says(oracle.smoke, 'pass') || !oracle.task_dir || oracle.baseline_frozen === false) {
  log(`Freeze FAILED (${oracle ? oracle.notes || oracle.smoke : 'no result'}); aborting — no comparable baseline.`);
  return { mode: MODE, validation_status: 'freeze_failed', winner: null,
    reason: oracle ? oracle.notes || 'freeze smoke did not pass' : 'oracle_freezer returned nothing' };
}
const DETECTED_GFX = String(oracle.device_gfx || '').trim().toLowerCase();
const DETECTED_TARGET = String(oracle.device_target || '').trim().toLowerCase();
const DETECTED_DEVICE_NAME = String(oracle.device_name || '').trim();
const DETECTED_PHYSICAL_CU_COUNT = Number(oracle.physical_cu_count);
if (!DETECTED_GFX || !DETECTED_TARGET) fail('Freeze failed: oracle_freezer did not return structured device_gfx and device_target');
if (DETECTED_GFX === 'gfx1200') fail('Detected gfx1200, which is not validated by this workflow; refusing R9700 guidance');
if (EXPECTED_GFX && DETECTED_GFX !== EXPECTED_GFX) fail(`GPU architecture mismatch: expected ${EXPECTED_GFX}, detected ${DETECTED_GFX}`);
if (['r9700', 'r9600d'].includes(EXPECTED_TARGET) && DETECTED_TARGET !== EXPECTED_TARGET) {
  fail(`GPU product mismatch: expected ${EXPECTED_TARGET}, detected ${DETECTED_TARGET}`);
}
if (EXPECTED_TARGET === 'w7900' && DETECTED_TARGET !== 'w7900') fail(`GPU product mismatch: expected w7900, detected ${DETECTED_TARGET}`);
if (DETECTED_GFX === 'gfx1100' && DETECTED_TARGET !== 'w7900') {
  fail(`Detected gfx1100 with device_target=${DETECTED_TARGET}: only the exact Radeon Pro W7900 is ` +
    'validated on gfx1100; refusing RDNA3 guidance');
}
if (DETECTED_TARGET === 'w7900' && DETECTED_GFX !== 'gfx1100') {
  fail(`Freeze returned device_target=w7900 on ${DETECTED_GFX}: w7900 requires gfx1100`);
}
if (!Number.isFinite(DETECTED_PHYSICAL_CU_COUNT) || DETECTED_PHYSICAL_CU_COUNT <= 0) {
  fail('Freeze failed: oracle_freezer did not return a positive physical_cu_count');
}
if (EXPECTED_DEVICE_NAME && DETECTED_DEVICE_NAME !== EXPECTED_DEVICE_NAME) {
  fail(`GPU product name mismatch: expected ${EXPECTED_DEVICE_NAME}, detected ${DETECTED_DEVICE_NAME || 'unknown'}`);
}
if (EXPECTED_PHYSICAL_CU_COUNT > 0 && DETECTED_PHYSICAL_CU_COUNT !== EXPECTED_PHYSICAL_CU_COUNT) {
  fail(`GPU physical CU mismatch: expected ${EXPECTED_PHYSICAL_CU_COUNT}, detected ${DETECTED_PHYSICAL_CU_COUNT}`);
}
const LANE_GFX = EXPECTED_GFX || DETECTED_GFX;
const LANE_TARGET = EXPECTED_TARGET || DETECTED_TARGET;
const LANE_DEVICE_NAME = EXPECTED_DEVICE_NAME || DETECTED_DEVICE_NAME;
const LANE_PHYSICAL_CU_COUNT = EXPECTED_PHYSICAL_CU_COUNT || DETECTED_PHYSICAL_CU_COUNT;
if (gpuFamily(DETECTED_GFX).isolate) {
  GPU_FAMILY = gpuFamily(DETECTED_GFX);
  KERNEL_KNOWLEDGE_DIR = '';
  USE_EXPERT_SKILLS = false;
  WARM_START = 'off';
}
const EVAL_DIR = oracle.eval_dir || `${EXP_ROOT}/bakeoff_${KERNEL_NAME_HINT}`;
log(`Freeze done. op_kind=${oracle.op_kind}, task_dir=${oracle.task_dir}, live_backend=${oracle.live_backend || '?'}`);

phase('Discover');
// e2e's op_benchmarker role is reused unchanged; this intro redirects its Tier-B tune to run OFFLINE.
const DISCOVER_INTRO = GPU_FAMILY.isolate ? (
  'STANDALONE kernel bake-off — there is NO live server (do not try to launch or capture from one).\n' +
  `${GPU_FAMILY.name} / ${LANE_GFX} ISOLATION: do NOT consult learned KB, expert skills, AITER CDNA win cards, or CK/AITER offline tune.\n` +
  'Do NOT inject MFMA / FNUZ / Instinct guidance.' +
  (LANE_GFX === 'gfx1100' ? ' On gfx1100, plan lanes on wave32 WMMA with FP16, BF16 or INT8 inputs (INT4 is not validated).' : '') +
  ' Discover existing impls by measuring the frozen oracle only.\n' +
  '(1) Tier-A DISCOVER: bench candidate backends on the immutable oracle in OP_TASK_DIR (HIP/Triton/hipBLASLt).\n' +
  '(2) SKIP Tier-B AITER/CK env tune — those inputs are CDNA-calibrated.\n' +
  '(3) Fill `baseline_ms` = the FROZEN input kernel`s ms on the oracle.\n' +
  '(4) DECIDE the author_plan as usual without CDNA SOTA cards.\n' +
  '(5) DO NOT curate e2e_workflow/knowledge/learned/. WRITE NOTHING under e2e_workflow/.'
) : (
  'STANDALONE kernel bake-off — there is NO live server (do not try to launch or capture from one).\n' +
  '(1) Tier-A DISCOVER: bench every candidate backend on the immutable oracle in OP_TASK_DIR.\n' +
  '(2) Tier-B TUNE is STILL IN SCOPE — run it OFFLINE, not from a server capture. The step`s "capture ' +
  'shapes from a warm server" instruction is replaced here: take the tune shapes DIRECTLY from ' +
  'OP_TASK_DIR/meta.json (the frozen oracle carries the real M/N/K, the `bias` flag, and dtype — so you ' +
  'do NOT need a server and do NOT have to guess bias). Write them into the untuned CSV, run the gradlib ' +
  '(GEMM) / CK tuner as usual, deploy the tuned CSV (AITER_CONFIG_GEMM_BF16 / the CK env), then VERIFY ' +
  'engagement AND measure speed in the ISOLATED unittest/op_bench with AITER_LOG_TUNED_CONFIG=1 (look for ' +
  '"is tuned on cu_num" in THIS process`s output — NOT server.log). Return the best tuned backend as a ' +
  'winner_kind=env candidate with apply_env + tuning_artifact.\n' +
  '(3) Fill `baseline_ms` = the FROZEN input kernel`s ms on the oracle (baseline_src/ / meta.baseline_callable), ' +
  'and `tuned_speedup` = baseline_ms / (best tuned backend ms) — i.e. the tuned env win measured against ' +
  'the SAME frozen baseline the author lanes use, so it is directly comparable. If no tuned backend beats ' +
  'the baseline, set tuned_speedup=0.\n' +
  '(4) SKIP only pure server-flag levers (--attention-backend swap; serving-only fp8/MoE playbook probes ' +
  'that need a running server). (5) DECIDE the author_plan as usual.\n' +
  '(6) DO NOT run your step 6 (`CURATE SKILL_DIR/knowledge/learned/`). Your SKILL_DIR points at ' +
  'e2e_workflow, but this is a kernel_workflow run: e2e`s learned/ is e2e`s own memory (owned by its ' +
  'system_architect after an e2e A/B), and a kernel bake-off has no e2e-transfer evidence to put in it. ' +
  'This run`s learned sink is kernel_workflow/knowledge/learned/, curated by the TechLead`s ' +
  'update_experience step after Report. WRITE NOTHING under e2e_workflow/ — read it freely, but the ' +
  'only files you create or modify live under EVAL_DIR (plus the tuning artifacts you were asked for).'
);
const bake = await agentT(
  roleAgentFrom(E2E_WF_DIR, 'op_benchmarker', 'bakeoff', DISCOVER_INTRO, {
    EVAL_DIR, OP_TASK_DIR: oracle.task_dir, OP_KIND: oracle.op_kind,
    CANDIDATE_BACKENDS: (BACKENDS.length ? BACKENDS : (oracle.candidate_backends || [])),
    GPU_ID: GPU_LIST[0], ENABLE_FP8, LIVE_SERVER: 'false',
    KERNEL_WF_DIR: WORKFLOW_DIR, KERNEL_BUDGET: BUDGET, SKILL_DIR: E2E_WF_DIR,
  }),
  { phase: 'Discover', label: 'op_benchmarker:discover', schema: OPBENCH_SCHEMA }) || {};

// The incumbent language ALWAYS competes as an in-place optimize lane (the floor every rewrite must beat);
// args.backends only adds candidates. An author_plan entry with no language is attributed to the incumbent.
const liveLang = String(oracle.live_backend || '').toLowerCase();
const rawLang = (a) => String((a && (a.language || a.lang || a.backend || a.target_language)) || '').trim();
const langOf = (a) => rawLang(a).toLowerCase() || liveLang;
const unnamed = (bake.author_plan || []).filter(a => !rawLang(a)).length;
if (unnamed) log(`WARNING: ${unnamed} author_plan entr(y|ies) carried no language field; ` +
                 `attributed to the incumbent language '${liveLang || '(unknown)'}'. Check Discover output.`);
const modeOf = (a) => (a && a.route === 'rewrite') ? 'optimize' : 'author';
const planByLang = Object.fromEntries((bake.author_plan || []).map(a => [langOf(a), modeOf(a)]));
if (!liveLang) {
  log('WARNING: oracle.live_backend is empty — cannot guarantee the incumbent-language optimize lane; ' +
      'rewrites will still run but the original language is under-represented. Check oracle_freezer.');
}
// Deduped on lang+mode: optimizing an existing impl and authoring a fresh one are different candidates.
const wanted = [];
const seen = new Set();
const want = (lang, mode) => {
  if (lang && !seen.has(`${lang}:${mode}`)) { seen.add(`${lang}:${mode}`); wanted.push({ lang, mode }); }
};
want(liveLang, 'optimize');
if (BACKENDS.length) BACKENDS.forEach(l => want(l, l === liveLang ? 'optimize' : (planByLang[l] || 'author')));
else (bake.author_plan || []).forEach(a => want(langOf(a), modeOf(a)));
const laneCount = {};
wanted.forEach(w => { laneCount[w.lang] = (laneCount[w.lang] || 0) + 1; });
const lanes = wanted.map(w => ({ lang: w.lang, mode: w.mode, key: laneCount[w.lang] > 1 ? `${w.lang}_${w.mode}` : w.lang }));
if (!lanes.length) {
  log('Discover produced no viable lanes; aborting.');
  return { mode: MODE, task_dir: oracle.task_dir, validation_status: 'no_lanes', winner: null };
}
log(`baseline ${bake.best_known_ms != null ? bake.best_known_ms + ' ms' : '(unknown)'}; ` +
    `${lanes.length} lane(s) = ${lanes.map(l => `${l.lang}:${l.mode}`).join(', ')}; ` +
    `GPUs=${GPU_LIST.length} => concurrency ${Math.min(lanes.length, GPU_LIST.length)}; ` +
    `est cost ~${lanes.length}x a single ${BUDGET}-budget run.`);

// One kernel_lane per language over the GPU pool, all scored on the SAME frozen oracle. This arg object is
// explicit (not {...A}), so any knob omitted here silently reverts to the lane's default.
phase('Bakeoff');
const sem = makeSem(GPU_LIST);
const results = await Promise.all(lanes.map(l => sem.with(1, async ([gpu]) => {
  try {
    const r = await workflow({ scriptPath: WORKER }, {
      kernel_path: oracle.task_dir, workflow_dir: WORKFLOW_DIR, frozen_oracle: 'true',
      expected_gfx: LANE_GFX, expected_target: LANE_TARGET,
      expected_device_name: LANE_DEVICE_NAME, expected_physical_cu_count: LANE_PHYSICAL_CU_COUNT,
      ...(A.gpu_perf_level ? { gpu_perf_level: String(A.gpu_perf_level) } : {}),
      mode: l.mode, target_language: l.lang,
      op_spec: oracle.op_spec || OP_SPEC, workload_spec_path: oracle.workload_path || WORKLOAD_SPEC_PATH || '',
      budget: BUDGET, gpu_ids: gpu, gpu_mode: GPU_MODE, task: TASK, apply_to_original: 'false',
      exp_root: `${EVAL_DIR}/bakeoff/${l.key}`,
      use_expert_skills: USE_EXPERT_SKILLS ? 'true' : 'false', expert_skills_dir: EXPERT_SKILLS_DIR,
      perf_knowledge_dir: KERNEL_KNOWLEDGE_DIR,
      use_learned_kb: A.use_learned_kb != null ? String(A.use_learned_kb) : 'true',
      ...(A.llm_stats != null ? { llm_stats: String(A.llm_stats) } : {}),
      ...(A.routing != null ? { routing: String(A.routing) } : {}),
      ...Object.fromEntries(['route_conf_escalate', 'route_max_retries_per_lane', 'route_max_top_escalations',
        'route_max_output_tokens', 'route_floors', 'route_decider', 'route_eikos_tau', 'route_eikos_max_consults',
        'route_eikos_carrier_model', 'route_eikos_carrier_timeout_ms', 'route_eikos_probe_failed']
        .filter((k) => A[k] != null).map((k) => [k, typeof A[k] === 'object' ? JSON.stringify(A[k]) : String(A[k])])),
      update_experience: 'off', // bake-off curates centrally after Report
      warm_start: WARM_START, kb_artifacts_dir: KB_ARTIFACTS_DIR, ...KB_PLANE_ARGS,
    });
    if (LLM_STATS && r && r.llm_timeline) LLM_TL.nested.push(r.llm_timeline);
    const speedup = primSpeedup(r);
    log(`lane ${l.key}:${l.mode} -> ${speedup ? speedup.toFixed(2) + 'x' : 'no result'} (${r ? r.validation_status : 'null'})`);
    return { lane: l, r, speedup };
  } catch (e) {
    log(`lane ${l.key} failed: ${e && e.message ? e.message : e}`);
    return { lane: l, r: null, speedup: 0 };
  }
})));

phase('Report');
const cands = results.map(x => ({
  lang: x.lane.lang, mode: x.lane.mode, kind: 'lane', speedup: x.speedup,
  validation_status: x.r ? x.r.validation_status : 'failed',
  eval_dir: x.r ? x.r.eval_dir : '', patch: x.r ? x.r.final_patch : '', apply_env: '', tuning_artifact: '',
}));
// Candidates: every lane (a source patch) plus the tuned env backend from Discover (no patch).
const tunedSpeedup = Number(bake.tuned_speedup);
if (Number.isFinite(tunedSpeedup) && tunedSpeedup > 1.0 && bake.winner_backend && bake.winner_backend !== 'none') {
  cands.push({
    lang: bake.winner_backend, mode: 'env-tune', kind: 'env', speedup: tunedSpeedup,
    validation_status: 'env', eval_dir: EVAL_DIR, patch: '',
    apply_env: bake.apply_env || '', tuning_artifact: bake.tuning_artifact || '',
  });
  log(`tuned env backend ${bake.winner_backend} -> ${tunedSpeedup.toFixed(2)}x (vs frozen baseline)`);
}
// A candidate wins only if it beat the frozen baseline (> 1.0x) and, for a lane, the director accepted it.
const ACCEPTED = (c) => String(c.validation_status || '').toLowerCase() === 'accepted';
const ranked = cands.filter(c => c.speedup > 1.0 && (c.kind !== 'lane' || ACCEPTED(c)))
  .sort((a, b) => b.speedup - a.speedup);
const rejectedByGate = cands.filter(c => c.speedup > 1.0 && c.kind === 'lane' && !ACCEPTED(c));
if (rejectedByGate.length) {
  log(`bake-off: ${rejectedByGate.length} lane(s) beat the baseline but are NOT eligible to win ` +
      `(validation_status != accepted): ${rejectedByGate.map(c => `${c.lang}=${c.validation_status}`).join(', ')}`);
}
const winner = ranked[0] || null;
const laneRows = cands;
const bestSpeedup = cands.reduce((m, c) => Math.max(m, Number(c.speedup) || 0), 0);

const applyStep = (APPLY_TO_ORIGINAL !== 'true' || !winner)
  ? `Do NOT modify the original kernel (report only). Set applied_to_original to "".`
  : (winner.kind === 'env')
    ? `The winner is an ENV/CONFIG tune (backend ${winner.lang}), not a source patch. Do NOT edit kernel ` +
      `source. Record in the report the deploy: apply_env='${winner.apply_env}' and tuning_artifact=` +
      `'${winner.tuning_artifact}'. Set applied_to_original to "${winner.lang} (env: ${winner.apply_env})".`
    : (winner.patch
        ? `APPLY the winning lane patch: cd ${KERNEL_PATH_ORIG} && (git apply ${winner.patch} || git apply --3way ${winner.patch}); ` +
          `if it does not apply cleanly, apply it manually to match intent. Set applied_to_original to the winning language. Do NOT delete anything.`
        : `The winner has no patch file; report only and set applied_to_original to "".`);

const rep = await agentT(
  `You are the bake-off reporter. Write a concise markdown comparison report and, if requested, apply the winner.

## Task
1. Write ${EVAL_DIR}/bakeoff_report.md containing:
   - The op: ${oracle.op_kind} from ${KERNEL_PATH_ORIG} (task_dir ${oracle.task_dir}).
   - The FROZEN baseline (the ONE denominator every candidate shares): the input kernel itself
     (baseline_ms = ${bake.baseline_ms != null ? bake.baseline_ms : 'unknown'} ms; op_bench best_known_ms = ${bake.best_known_ms != null ? bake.best_known_ms : 'unknown'} ms).
   - A candidate table sorted fastest-first with columns: language | mode | kind (lane|env) | speedup vs frozen baseline | validation_status | eval_dir | patch/env.
   - The WINNER (fastest verified) and a one-paragraph rationale. All speedups are directly comparable
     because every candidate — the input-language optimize lane, each authored language, AND the tuned
     env backend — was scored against the SAME frozen input kernel.
     NOTE: WINNER may be null — this means NO candidate beat the frozen baseline (every speedup <= 1.0x,
     e.g. all lanes failed or were slower than the original). In that case state clearly that no
     candidate beat the baseline and the ORIGINAL kernel is RETAINED (do not present a slower-than-1.0x
     candidate as a "winner by default"); still list every candidate in the table for transparency.
2. ${applyStep}

## Inputs
${cfg({
    OP_KIND: oracle.op_kind, KERNEL_PATH: KERNEL_PATH_ORIG, TASK_DIR: oracle.task_dir,
    BASELINE_MS: bake.baseline_ms != null ? bake.baseline_ms : '',
    BEST_KNOWN_MS: bake.best_known_ms != null ? bake.best_known_ms : '',
    CANDIDATES: laneRows,
    WINNER: winner,
    APPLY_TO_ORIGINAL,
  })}

Return ONLY {report_path, applied_to_original, note} as StructuredOutput.`,
  { phase: 'Report', label: 'bakeoff:report', schema: REPORT_SCHEMA });

log(winner
  ? `Bake-off COMPLETE. winner=${winner.lang}:${winner.mode} ${winner.speedup.toFixed(2)}x. Results in ${EVAL_DIR}`
  : `Bake-off COMPLETE. NO candidate beat the frozen baseline (best ${bestSpeedup.toFixed(2)}x <= 1.0x across ${cands.length} candidate(s)) — keeping the ORIGINAL kernel. Results in ${EVAL_DIR}`);

// Bake-off curates CENTRALLY into this workflow's knowledge/learned/ (lanes run update_experience=off).
if (winner && winner.speedup > 1.0) {
  const LEARNED_DIR = `${WORKFLOW_DIR}/knowledge/learned`;
  try {
    const ue = await agentT(
      roleAgent('update_experience', 'Report',
        'Curate one distilled learned card from this bake-off win (ADD-only, measured evidence, ' +
        'ratios not wall-clock; record the pitfalls hit).', {
          SCOPE: 'bakeoff', LEARNED_DIR, SKILL_DIR: WORKFLOW_DIR, EVAL_DIR,
          PERF_KNOWLEDGE_DIR: KERNEL_KNOWLEDGE_DIR,
          CURATION_ISOLATE: GPU_FAMILY.isolate ? 'true' : 'false',
          REQUIRED_PLATFORMS: GPU_FAMILY.isolate ? [LANE_GFX] : [],
          WINNER: winner, CANDIDATES: laneRows,
          REPORT_PATH: rep ? rep.report_path : `${EVAL_DIR}/bakeoff_report.md`,
          OP_SPEC,
        }),
      { phase: 'Report', label: 'update_experience', schema: UPDATE_EXPERIENCE_SCHEMA });
    if (ue && ue.card_path) log(`[kb] learned card ${ue.action || 'written'}: ${ue.card_path}`);
  } catch (e) {
    log(`[kb] update_experience skipped: ${e && e.message ? e.message : e}`);
  }
}

if (EVAL_DIR && LLM_STATS) await emitRunReport(EVAL_DIR);

// Best-effort: accounting must never fail a run that produced a real speedup.
async function emitRunReport(EVAL_DIR) {
  try {
    await agentT(statsPrompt(EVAL_DIR, { ...LLM_TL, instance: EVAL_DIR }),
      { phase: 'Report', label: 'file_writer:persist_llm_stats', schema: STATS_SCHEMA });
    const nestedNote = LLM_TL.nested.length ? ' plus ' + LLM_TL.nested.length + ' nested lane(s)' : '';
    log(`LLM token+time+cost ledger -> ${EVAL_DIR}/reports/trace/ and run report (HTML+MD) -> ` +
        `${EVAL_DIR}/report/. ${LLM_TL.events.length} agent attempts recorded${nestedNote}.`);
  } catch (e) {
    log(`LLM stats/report emit failed (NON-FATAL — the run is unaffected): ${String(e)}`);
  }
}

return {
  mode: MODE,
  llm_timeline: LLM_STATS ? { ...LLM_TL, instance: EVAL_DIR } : undefined,
  task_dir: oracle.task_dir,
  eval_dir: EVAL_DIR,
  baseline_ms: bake.baseline_ms != null ? bake.baseline_ms : (bake.best_known_ms != null ? bake.best_known_ms : null),
  candidates: laneRows,
  winner: winner && {
    lang: winner.lang, mode: winner.mode, kind: winner.kind, speedup: winner.speedup, eval_dir: winner.eval_dir,
    final_patch: winner.patch, apply_env: winner.apply_env, tuning_artifact: winner.tuning_artifact,
    validation_status: winner.validation_status,
  },
  report_path: rep ? rep.report_path : `${EVAL_DIR}/bakeoff_report.md`,
  applied_to_original: rep ? rep.applied_to_original : '',
  validation_status: winner ? 'ok' : 'no_winner',
};
