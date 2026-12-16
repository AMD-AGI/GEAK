export const meta = {
  name: 'layer-author',
  description: 'Author, from scratch, a FlyDSL persistent monokernel that runs ONE decoder layer of a vLLM/SGLang model per decode step in a single launch (in-kernel TP all-reduce included) and replaces that layer\'s forward. Starts from a layer task frozen beforehand by the kernel-ut skill (references/layer-ut.md: native layer = oracle + timing denominator, multi-rank, graph replay), decomposes it into stages with float64 references, authors each stage with the unchanged kernel_lane worker (mode=author, flydsl) or the whole layer at once (route=direct), fuses them into one persistent kernel on the shared mk_runtime, optimizes the fused kernel with kernel_lane (mode=optimize, timed against the fused seed), installs the newest lane state that passes fuse_gate against the native layer, and packs the KF handback.',
  whenToUse: 'Build a decode monokernel for one frozen layer task. Run it at TOP level (all features; it nests kernel_lane, one level), or called ONE level down with args.nested=true (kernel_workflow.js / e2e_workflow.js mode=layer): direct only (route=direct, direct_fallback=none, the direct speed refines), no stages, no Optimize (budget 0; the KF flow runs Optimize later at top level with start_from=optimize), never nests a workflow. Pass args.workflow_dir (the kernel_workflow dir), args.task_dir (a frozen layer task at <eval dir>/layers/<task>; its TP is run/requested_kernel.json required_gpu_count, its framework meta.json\'s), args.gpu_ids (TP groups "0+1+2+3,4+5+6+7", or plain ids that are cut into groups of TP in order; with TP > 1 every group must be one of the task\'s frozen tp_groups), optionally args.route (direct = default: one fusion_engineer PHASE=direct writes the whole layer, vLLM or SGLang -- without args.route stop_after=stageauthor takes stages; stages = one kernel_lane mode=author per stage, a failing stage refined stage_refines times then split once; direct_minutes, direct_fixes, direct_speed_refines (default 3: a kernel that passes the direct gate below direct_speed_target, default 1.0x native, goes back to its author for that many speed rounds of direct_speed_minutes, default 60, each fully gated; the fastest passing one is installed; not Optimize), direct_fallback none|stages (hybrid), direct_resume, probe_steps, probe_repeats), args.contract_draft, args.fit_params (auto = default: the Contract architect runs check-refs first and contract_stage.py fit-params fits only the template stages whose check-refs check fails -- a version mismatch alone fits nothing, stages that pass keep their op_params (skipped_refs_pass, one finish warning); it also runs when check-refs\' ar_evidence has a stage with differs: true, then fitting only that stage\'s @allreduce.round; all = every template stage is re-fitted, not only those of a version-mismatched table (fit-params --all, the V2 behaviour); off = never; never writes knowledge/), args.fit_params_hints (opt-in, default off: an absolute dir; fit-params --hints reads the table deltas of earlier runs there as extra candidates -- same image digest, else same framework version -- and copies the table_delta.json of this run there after a PASS; never skips the fit, never writes knowledge/), args.fit_params_ar_probe (W8, opt-in, default off: absolute all-reduce probe JSON paths, comma-separated; fit-params --ar-probe lets a matching probe of this image decide @allreduce.order where the capture cannot observe it), args.reuse_refs, args.fresh_contract, args.stage_budget (a number or {"default": n, "<stage id>": n}), args.stage_refines, args.stage_parallel, args.stage_ids (needs stop_after=stageauthor), args.gate_lock_retries, args.fuse_gate_fixes, args.budget (Optimize kernel_lane rounds, 0 = no Optimize), args.optimize_walkback, args.candidate_floor (relative to the fused seed, default 0.5), args.progress_delta, args.deep_cost, args.expected_gfx, args.use_learned_kb, args.llm_stats, args.agent_timeout_ms, args.agent_retries, args.agent_stall_ms (this script\'s own agents; kernel_lane\'s keep the runtime default), args.prune_cache (the MK_PRUNE_CACHE the task was frozen with; default: inherited), args.framework_src (the framework checkout for the Contract), args.eval_dir (must be the task\'s <eval dir>), args.start_from (contract|stageauthor|fuse|optimize), args.stop_after (contract|stageauthor|fuse|optimize), args.task (free text for the agents), args.exp_root (lane run dirs, default the eval dir), args.mode (author = default; requalify = re-gate an installed kernel on a task refrozen on a new framework image, docs/requalify.md: args.old_kernel_src, args.old_task_dir, args.old_contract, absolute paths; route=direct only).',
  phases: [
    { title: 'Load',        detail: 'the frozen layer task: meta.json, run/requested_kernel.json (TP = required_gpu_count), run/RETURN.json (frozen), framework; freeze_layer.py collect (device identity, static re-verification, fresh_contract / reuse_refs)' },
    { title: 'Contract',    detail: 'contract_stage.py draft -> layer_architect: stages.json, ref_stages.py (float64), derived numerics, CU/LDS plan, refusals.json, one op task dir per stage -> contract_stage.py finish' },
    { title: 'StageAuthor', detail: 'route=stages: one unchanged kernel_lane (mode=author, flydsl) per stage, judged by stage_gate.py; a failing stage is refined, then split once and re-authored' },
    { title: 'Direct',      detail: 'route=direct only (docs/direct_layer.md): fuse_gate prepare --direct -> fusion_engineer PHASE=direct -> fuse_gate check --phase direct (stage_probe leg; direct_fixes fix rounds) -> below direct_speed_target: direct_speed_refines speed rounds (each gated; the fastest passing kernel kept) -> install; direct_fallback=stages hands the failing stages to StageAuthor (hybrid)' },
    { title: 'Fuse',        detail: 'fuse_gate prepare (a copy with the stages imported) -> fusion_engineer (chained, then one persistent kernel on mk_runtime) -> fuse_gate check (oracle, shape, static, L1, hollow, launch census, L0; fix rounds) -> install; any speed' },
    { title: 'Optimize',    detail: 'fuse_gate.py optimize-task (symlinks to the frozen task + seed_src/ + meta perf_baseline: lane timing vs the fused seed) -> kernel_lane mode=optimize -> fuse_gate walkback --install on the ORIGINAL frozen task (vs native: the reported number)' },
    { title: 'Handback',    detail: 'handback.py pack (KF template: kernel_src/, support.json, init.py, ut_result.json, notes.md, handback.json) -> handback.py check' },
    { title: 'Report',      detail: 'final_report.md, run ledger' },
  ],
};

// ---------------------------------------------------------------------------
// Args (design v3 §6.1)
// ---------------------------------------------------------------------------
const A = args || {};
// An integer arg: its default when absent or not a number (parseInt's NaN would stall a semaphore), else >= lo.
const intArg = (v, d, lo) => { const n = parseInt(v != null && v !== '' ? v : d, 10); return Number.isFinite(n) ? Math.max(lo, n) : d; };
const flag = (v, dflt) => (v == null ? dflt : !/^(false|0|no|)$/i.test(String(v).trim()));
const shq = (s) => `'${String(s).replace(/'/g, `'\\''`)}'`;
const slug = (s) => String(s || '').replace(/[^A-Za-z0-9_.-]+/g, '_');
const dirOf = (p) => String(p).replace(/\/[^/]*$/, '');

// Arguments of monokernel_workflow.js that have no meaning here: refuse them rather than ignore them.
const REMOVED_ARGS = {
  model_path: 'the layer is frozen beforehand (kernel-ut skill, references/layer-ut.md); pass args.task_dir',
  framework: 'it is the frozen task\'s (meta.json)',
  tp: 'it is the frozen task\'s (run/requested_kernel.json required_gpu_count)',
  widths: 'they are the frozen task\'s', layer_kinds: 'one frozen task is one layer kind',
  ut_mode: 'Freeze is the kernel-ut skill\'s', input_source: 'Freeze is the kernel-ut skill\'s',
  verify_freeze: 'Freeze is the kernel-ut skill\'s',
  stage_min_speedup: 'the per-stage perf pass is removed: the whole layer is optimized after Fuse',
  stage_perf_budget: 'the per-stage perf pass is removed: the whole layer is optimized after Fuse',
  skeleton: 'the skeleton phases stay in the development tree',
  parallel_kinds: 'one layer kind per run', contract_parallel: 'one layer kind per run',
};
for (const [k, why] of Object.entries(REMOVED_ARGS)) {
  if (A[k] != null && A[k] !== '') throw new Error(`args.${k} is not an argument of layer_author.js: ${why}`);
}

const K_DIR = String(A.workflow_dir || '').replace(/\/+$/, '');
if (!K_DIR) throw new Error('args.workflow_dir is required: absolute path of the kernel_workflow dir');
const TASK_DIR = String(A.task_dir || '').trim().replace(/\/{2,}/g, '/').replace(/\/(\.\/)+/g, '/').replace(/\/\.$/, '')
  .replace(/\/+$/, '');   // normalized like os.path.abspath, so it matches the task_dir collect reports
if (/(^|\/)\.\.(\/|$)/.test(TASK_DIR)) throw new Error(`args.task_dir must not contain '..', got '${A.task_dir}'`);
if (!TASK_DIR) throw new Error('args.task_dir is required: a frozen layer task (kernel-ut references/layer-ut.md) at <eval dir>/layers/<task>');
if (!TASK_DIR.startsWith('/')) throw new Error(`args.task_dir must be an absolute path, got '${A.task_dir}'`);
// fuse_gate / contract_stage / freeze_layer collect find contracts/ and stage_tasks/ next to layers/: the run's
// eval dir is the task's, so args.eval_dir can only name it.
const EVAL_DIR = dirOf(dirOf(TASK_DIR));
if (A.eval_dir && String(A.eval_dir).trim().replace(/\/+$/, '') !== EVAL_DIR) {
  throw new Error(`args.eval_dir=${A.eval_dir} is not the eval dir of args.task_dir (${EVAL_DIR}): ` +
    'the Contract, the stages and the gates live next to the task\'s layers/ dir');
}

// gpu_ids: TP groups ("2+3,4+5") or plain ids; cut into TP groups once the task's TP is read.
const GPU_SPEC = String(A.gpu_ids != null ? A.gpu_ids : '').trim();
if (!GPU_SPEC) throw new Error('args.gpu_ids is required: TP groups ("0+1+2+3,4+5+6+7") or GPU ids');
const GPU_RAW = GPU_SPEC.split(',').map(s => s.trim()).filter(Boolean)
  .map(g => g.split('+').map(x => x.trim()).filter(Boolean));
const GPU_FLAT = [].concat(...GPU_RAW);
if (!GPU_FLAT.length) throw new Error('args.gpu_ids is empty');
if (GPU_FLAT.some(x => !/^\d+$/.test(x))) throw new Error(`args.gpu_ids holds a non-numeric GPU id: ${GPU_SPEC}`);
if (new Set(GPU_FLAT).size !== GPU_FLAT.length) throw new Error(`args.gpu_ids lists a GPU twice: ${GPU_SPEC}`);

// nested (DESIGN_nested_layer.md §2.1): this run is level 1 under kernel_workflow.js / e2e_workflow.js mode=layer, so it
// must never call workflow() (the runtime nests one level only): route=direct + direct_fallback=none, no StageAuthor,
// no Optimize (budget 0: the KF flow runs Optimize later at top level, start_from=optimize). The checks below refuse
// every argument that would reach a workflow() call; laneWorkflow() throws as a second guard.
const NESTED = flag(A.nested, false);
const NESTED_TAG = NESTED ? { nested: true } : {};
if (NESTED && A.budget != null && A.budget !== '' && intArg(A.budget, 0, 0) > 0) {
  throw new Error(`args.budget=${A.budget} with nested=true (mode=layer): a nested run has no Optimize (budget 0); ` +
    'Optimize is run separately by the KF flow (top-level layer_author.js, start_from=optimize, budget=N)');
}
const BUDGET = NESTED ? 0 : intArg(A.budget, 8, 0);
// kernel_lane rounds after a stage lane's first correct kernel (0 = that kernel only): one number for
// every stage, or {"default": n, "<stage id>": n} (a JSON string too); a split part takes its parent's.
const STAGE_BUDGETS = (() => {
  let v = A.stage_budget != null && A.stage_budget !== '' ? A.stage_budget : 0;
  if (typeof v === 'string' && v.trim().startsWith('{')) v = JSON.parse(v);
  const o = (v && typeof v === 'object') ? v : { default: v };
  const out = {};
  for (const [k, n] of Object.entries(o)) {
    const i = parseInt(n, 10);
    if (!Number.isFinite(i) || i < 0 || String(i) !== String(n).trim()) {
      throw new Error(`stage_budget: ${k} = ${JSON.stringify(n)} is not a whole number >= 0`);
    }
    out[k] = i;
  }
  if (out.default == null) out.default = 0;
  return out;
})();
const stageBudget = (st) => [st.id, st.budget_parent, 'default'].map(k => STAGE_BUDGETS[k]).find(n => n != null);
const STAGE_PARALLEL = intArg(A.stage_parallel, 4, 1);
const TASK = String(A.task || '');
const WORKLOAD_SPEC_PATH = String(A.workload_spec_path || '');
const EXP_ROOT = String(A.exp_root || EVAL_DIR).replace(/\/+$/, '');
// framework_src: the framework checkout (its csrc/ holds the C++/HIP kernels the installed wheel lacks); '' = none.
const FRAMEWORK_SRC = String(A.framework_src != null ? A.framework_src : '').trim().replace(/\/+$/, '');
// prune_cache: the MK_PRUNE_CACHE the task was frozen with (every leg resolves its pruned checkpoint there).
// Unset = inherit the process environment. When given it is exported to every command this script builds
// (task_info, collect, draft, refresh, gates, handback); kernel_lane has no env argument, so its lanes inherit
// the process environment, which must then carry the same value.
const PRUNE_CACHE = String(A.prune_cache != null ? A.prune_cache : '').trim();
const PRUNE_ENV = PRUNE_CACHE ? `MK_PRUNE_CACHE=${shq(PRUNE_CACHE)}` : '';
const withPrune = (cmd) => (PRUNE_ENV ? `${PRUNE_ENV} ${cmd}` : cmd);
// exec_wrap: an optional command prefix every command this script starts runs under (e.g. a `docker exec` wrapper when
// the Workflow host has no GPU Python stack and the framework lives in a container that mounts the same paths). The
// wrapped command still runs in the agent's working directory with the same files; '' (default) = run directly.
const EXEC_WRAP = String(A.exec_wrap != null ? A.exec_wrap : '').trim();
const withWrap = (cmd) => (EXEC_WRAP ? `${EXEC_WRAP} ${cmd}` : cmd);

// start_from: contract (default) = the frozen task's oracle, an earlier Contract undone first unless
// fresh_contract=false; stageauthor = the finished Contract on disk (stage dirs refreshed, finish must pass);
// fuse = also the prepared Fuse dir (route=stages: its workspace is gated first; route=direct: like stageauthor);
// optimize = the kernel_src installed in the task is the seed. stop_after=<phase> returns once it is done.
const PHASES = ['contract', 'stageauthor', 'fuse', 'optimize'];
const START_FROM = String(A.start_from || 'contract').trim().toLowerCase();
const STOP_AFTER = String(A.stop_after || '').trim().toLowerCase();
if (PHASES.indexOf(START_FROM) < 0) throw new Error(`args.start_from must be one of ${PHASES.join(', ')}, got '${A.start_from}'`);
if (STOP_AFTER && PHASES.indexOf(STOP_AFTER) < 0) {
  throw new Error(`args.stop_after must be one of ${PHASES.join(', ')}, got '${A.stop_after}'`);
}
if (STOP_AFTER && PHASES.indexOf(STOP_AFTER) < PHASES.indexOf(START_FROM)) {
  throw new Error(`args.stop_after=${STOP_AFTER} with start_from=${START_FROM} does nothing`);
}
if (NESTED) {
  for (const [k, v] of [['start_from', START_FROM], ['stop_after', STOP_AFTER]]) {
    if (v === 'stageauthor' || v === 'optimize') {
      throw new Error(`args.${k}=${v} with nested=true (mode=layer): a nested run is direct only, with no StageAuthor ` +
        'and no Optimize (run those with a top-level layer_author.js)');
    }
  }
  if (A.route != null && A.route !== '' && String(A.route).trim().toLowerCase() !== 'direct') {
    throw new Error(`args.route=${A.route} with nested=true (mode=layer): only route=direct (route=stages nests ` +
      'kernel_lane, which a nested run cannot)');
  }
  if (A.direct_fallback != null && A.direct_fallback !== '' && String(A.direct_fallback).trim().toLowerCase() !== 'none') {
    throw new Error(`args.direct_fallback=${A.direct_fallback} with nested=true (mode=layer): only direct_fallback=none ` +
      '(the stages fallback nests kernel_lane, which a nested run cannot)');
  }
  const sids = Array.isArray(A.stage_ids) ? A.stage_ids : String(A.stage_ids == null ? '' : A.stage_ids).split(',');
  if (sids.some(s => String(s).trim())) {
    throw new Error('args.stage_ids with nested=true (mode=layer): a nested run has no StageAuthor');
  }
}
const REUSES_CONTRACT = START_FROM !== 'contract';
// stage_ids: author only these stages (a pilot); Fuse needs them all, so it stops there.
const STAGE_IDS = (Array.isArray(A.stage_ids) ? A.stage_ids : String(A.stage_ids || '').split(','))
  .map(s => String(s).trim()).filter(Boolean);
if (STAGE_IDS.length && STOP_AFTER !== 'stageauthor') {
  throw new Error('args.stage_ids authors a subset of the stages: it needs stop_after=stageauthor');
}
// stage_refines: after a failed attempt, the author gets that code and why it failed this many times more.
const STAGE_REFINES = intArg(A.stage_refines, 2, 0);
// gate_lock_retries: a gate that never got its GPU lock, or hit a GPU IPC fault (no_verdict), runs again this many
// times; it is not a verdict on the candidate, so it never costs a refine, a split or a fix round.
const GATE_LOCK_RETRIES = intArg(A.gate_lock_retries, 2, 0);
// route (docs/direct_layer.md): direct (default: one agent writes the whole layer kernel after Contract) or stages.
// Without args.route, a run that direct cannot do takes stages: stop_after=stageauthor.
const ROUTE_GIVEN = A.route != null && A.route !== '';
let ROUTE = String(ROUTE_GIVEN ? A.route : (STOP_AFTER === 'stageauthor' ? 'stages' : 'direct')).trim().toLowerCase();
if (ROUTE !== 'stages' && ROUTE !== 'direct') throw new Error(`args.route must be stages or direct, got '${A.route}'`);
const DIRECT_MINUTES = intArg(A.direct_minutes, 120, 1);
const DIRECT_FIXES = intArg(A.direct_fixes, 2, 0);
// direct speed refines: a layer kernel that passed the direct gate below direct_speed_target x native goes back to
// its author for up to direct_speed_refines speed rounds (direct_speed_minutes each), each gated in full; the
// fastest passing kernel is installed. Not Optimize (no kernel_lane): the same fusion_engineer, workspace and gate.
const DIRECT_SPEED_REFINES = intArg(A.direct_speed_refines, 3, 0);
const DIRECT_SPEED_TARGET = A.direct_speed_target != null && A.direct_speed_target !== '' ? Number(A.direct_speed_target) : 1.0;
if (!Number.isFinite(DIRECT_SPEED_TARGET) || DIRECT_SPEED_TARGET <= 0) {
  throw new Error(`args.direct_speed_target must be a number > 0 (x native), got '${A.direct_speed_target}'`);
}
const DIRECT_SPEED_MINUTES = intArg(A.direct_speed_minutes, 60, 1);
const DIRECT_FALLBACK = String(A.direct_fallback != null && A.direct_fallback !== '' ? A.direct_fallback : 'none').trim().toLowerCase();
const PROBE_STEPS = intArg(A.probe_steps, 4, 1);
const PROBE_REPEATS = intArg(A.probe_repeats, 3, 1);
const DIRECT_RESUME = flag(A.direct_resume, false);
if (ROUTE === 'direct') {
  if (DIRECT_FALLBACK !== 'none' && DIRECT_FALLBACK !== 'stages') {
    throw new Error(`args.direct_fallback must be none or stages, got '${A.direct_fallback}'`);
  }
  if (STOP_AFTER === 'stageauthor') throw new Error('args.stop_after=stageauthor: route=direct has no stageauthor phase');
}
// mode (docs/requalify.md, fw_port D): author (default) writes a new kernel; requalify re-gates an installed kernel
// (old_kernel_src, built for old_task_dir against old_contract) on this task refrozen on a new framework image:
// requalify.py precheck -> the old Contract copied and re-checked by the unchanged Contract path -> the old kernel as the
// direct seed, gated BEFORE any author turn -> direct_fixes repair rounds from it. route=direct only, no Optimize.
const MODE = String(A.mode != null && A.mode !== '' ? A.mode : 'author').trim().toLowerCase();
if (MODE !== 'author' && MODE !== 'requalify') throw new Error(`args.mode must be author or requalify, got '${A.mode}'`);
const REQUALIFY = MODE === 'requalify';
const RQ_PATH_ARGS = ['old_kernel_src', 'old_task_dir', 'old_contract'];
const absPathArg = (k) => {
  const v = String(A[k] != null ? A[k] : '').trim().replace(/\/{2,}/g, '/').replace(/\/+$/, '');
  if (!v) return '';
  if (!v.startsWith('/')) throw new Error(`args.${k} must be an absolute path, got '${A[k]}'`);
  if (/(^|\/)\.\.(\/|$)/.test(v)) throw new Error(`args.${k} must not contain '..', got '${A[k]}'`);
  return v;
};
if (!REQUALIFY) {
  const given = RQ_PATH_ARGS.filter(k => A[k] != null && A[k] !== '');
  if (given.length) throw new Error(`args.${given.join(', args.')}: only mode=requalify reads ${given.length > 1 ? 'them' : 'it'}`);
}
const OLD_KERNEL_SRC = REQUALIFY ? absPathArg('old_kernel_src') : '';
const OLD_TASK_DIR = REQUALIFY ? absPathArg('old_task_dir') : '';
const OLD_CONTRACT_ARG = REQUALIFY ? absPathArg('old_contract') : '';
if (REQUALIFY) {
  if (ROUTE !== 'direct') throw new Error(`args.mode=requalify needs route=direct (the old kernel is the direct seed), got route=${ROUTE}`);
  if (START_FROM !== 'contract') throw new Error(`args.mode=requalify starts from the Contract (the old one is copied and re-checked), got start_from=${START_FROM}`);
  if (DIRECT_FALLBACK !== 'none') throw new Error('args.mode=requalify needs direct_fallback=none (a requalify repairs the old kernel, it does not re-author stages)');
  if (STAGE_IDS.length) throw new Error('args.stage_ids: mode=requalify has no stage authoring');
  if (DIRECT_RESUME) throw new Error('args.direct_resume: mode=requalify always seeds a fresh prepare --direct workspace with the old kernel');
  if (STOP_AFTER === 'optimize') throw new Error('args.stop_after=optimize: mode=requalify has no Optimize (stop_after contract or fuse)');
  if (!OLD_KERNEL_SRC) throw new Error('args.mode=requalify needs args.old_kernel_src: the installed kernel_src dir to requalify');
  if (!OLD_TASK_DIR) throw new Error('args.mode=requalify needs args.old_task_dir: the frozen task the old kernel was built and gated on');
  if (OLD_TASK_DIR === TASK_DIR) throw new Error('args.old_task_dir is args.task_dir: requalify compares the old task with the refrozen one');
  if (OLD_KERNEL_SRC === TASK_DIR || OLD_KERNEL_SRC.startsWith(`${TASK_DIR}/`)) {
    throw new Error(`args.old_kernel_src lies inside args.task_dir (${TASK_DIR}): install replaces that kernel_src; pass a copy outside it`);
  }
}
// A run that fell back to hybrid installed its seed through Fuse (stage rows in fuse/<kind>/prepare.json). The
// script cannot see which happened, so a resume at Optimize names the route the seed came from: route=stages for a
// hybrid seed (walkback then gets the fuse stage rows), route=direct + direct_fallback=none for a direct seed.
if (START_FROM === 'optimize' && ROUTE === 'direct' && DIRECT_FALLBACK === 'stages') {
  throw new Error('args.start_from=optimize with route=direct needs direct_fallback=none (a seed installed by the hybrid ' +
    'fallback resumes with route=stages, so walkback gets the fuse stage rows)');
}
if (REUSES_CONTRACT && flag(A.fresh_contract, false)) {
  throw new Error(`args.fresh_contract undoes the Contract that start_from=${START_FROM} continues from`);
}
// mode=requalify keeps a Contract already in contracts/<kind> (a resumed requalify) unless fresh_contract is given.
const FRESH_CONTRACT = !REUSES_CONTRACT && flag(A.fresh_contract, !REQUALIFY);
const CONTRACT_DRAFT = flag(A.contract_draft, true);
// fit_params (V2, U4): auto (default) = the Contract architect runs check-refs first and contract_stage.py fit-params
// fits only the template stages a covering check fails on (roles/layer_architect.md step 3a; the others keep their
// op_params, recorded skipped_refs_pass; W4.3: the architect also runs it when ref_check.json ar_evidence has a stage
// with differs: true, and then only @allreduce.round of that stage is fitted); all = every template stage is re-fitted, whether or not its table is
// version-mismatched (fit-params --all, the V2 behaviour); off = it never runs (aligned-version regression runs). fit-params writes
// only the run's Contract, never knowledge/.
const FIT_PARAMS = String(A.fit_params != null && A.fit_params !== '' ? A.fit_params : 'auto').trim().toLowerCase();
if (!['auto', 'all', 'off'].includes(FIT_PARAMS)) throw new Error(`args.fit_params must be auto, all or off, got '${A.fit_params}'`);
// fit_params_hints (U3.4, opt-in; empty = off): fit-params --hints <dir>: earlier runs' table deltas as EXTRA
// candidates (same image digest first, else same framework version), judged like every other candidate; this run's
// table_delta.json is copied there after a PASS. Only reaches the architect when set (default prompts unchanged).
const FIT_PARAMS_HINTS = String(A.fit_params_hints == null ? '' : A.fit_params_hints).trim();
if (FIT_PARAMS_HINTS) {
  if (!FIT_PARAMS_HINTS.startsWith('/')) throw new Error(`args.fit_params_hints must be an absolute dir, got '${FIT_PARAMS_HINTS}'`);
  if (FIT_PARAMS === 'off') throw new Error('args.fit_params_hints needs fit_params auto or all (fit_params=off never runs fit-params)');
}
// fit_params_ar_probe (W8, opt-in; empty = off): fit-params --ar-probe <file>[,<file>]: run-local all-reduce probe
// JSONs (w4.probe_ar_round/1) that decide @allreduce.order of a stage whose capture cannot observe it, used only
// when the probe's image digest / aiter version / world / arch / AR env / dispatch mode match the task. Only
// reaches the architect when set (AR_PROBE_JSON; default prompts unchanged).
const FIT_PARAMS_AR_PROBE = String(A.fit_params_ar_probe == null ? '' : A.fit_params_ar_probe).trim();
if (FIT_PARAMS_AR_PROBE) {
  const bad = FIT_PARAMS_AR_PROBE.split(',').map((x) => x.trim()).filter((x) => !x.startsWith('/') || /\s/.test(x));
  if (bad.length) throw new Error(`args.fit_params_ar_probe must be absolute probe JSON paths, comma-separated, got '${FIT_PARAMS_AR_PROBE}'`);
  if (FIT_PARAMS === 'off') throw new Error('args.fit_params_ar_probe needs fit_params auto or all (fit_params=off never runs fit-params)');
}
const REUSE_REFS = flag(A.reuse_refs, false);
if (REUSE_REFS && !FRESH_CONTRACT) throw new Error('args.reuse_refs needs fresh_contract (without it the earlier contract stays in place)');
const FUSE_GATE_FIXES = intArg(A.fuse_gate_fixes, 1, 0);
const OPT_WALKBACK = intArg(A.optimize_walkback, 4, 1);
// The lane's baseline is the fused seed (meta.perf_baseline, D6), so the candidate floor is relative to the seed.
const CANDIDATE_FLOOR = A.candidate_floor != null && A.candidate_floor !== '' ? A.candidate_floor : 0.5;
const PROGRESS_DELTA = A.progress_delta != null && A.progress_delta !== '' ? A.progress_delta : -0.02;
const DEEP_COST = A.deep_cost != null && A.deep_cost !== '' ? A.deep_cost : 2;

const AGENT_TIMEOUT_MS = intArg(A.agent_timeout_ms, 3600000 * 4, 0);
// route=direct: the author works DIRECT_MINUTES, then runs its own gate and returns, all inside one agent call
// bounded by AGENT_TIMEOUT_MS. Without that room the hung-agent guard resolves the author to null just as it
// should return. Refuse the combination up front.
const DIRECT_RETURN_MIN = 60;
if (ROUTE === 'direct' && AGENT_TIMEOUT_MS > 0 && (DIRECT_MINUTES + DIRECT_RETURN_MIN) * 60000 > AGENT_TIMEOUT_MS) {
  throw new Error(`args.direct_minutes=${DIRECT_MINUTES} leaves the route=direct author no time to run its gate and return ` +
    `within args.agent_timeout_ms=${AGENT_TIMEOUT_MS}: give agent_timeout_ms at least ${(DIRECT_MINUTES + DIRECT_RETURN_MIN) * 60000} ` +
    `(direct_minutes + ${DIRECT_RETURN_MIN} min) or lower direct_minutes`);
}
if (ROUTE === 'direct' && DIRECT_SPEED_REFINES > 0 && AGENT_TIMEOUT_MS > 0
    && (DIRECT_SPEED_MINUTES + DIRECT_RETURN_MIN) * 60000 > AGENT_TIMEOUT_MS) {
  throw new Error(`args.direct_speed_minutes=${DIRECT_SPEED_MINUTES} leaves a speed round no time to run its gate and return ` +
    `within args.agent_timeout_ms=${AGENT_TIMEOUT_MS}: lower direct_speed_minutes or set direct_speed_refines=0`);
}
const AGENT_RETRIES = intArg(A.agent_retries, 3, 1);
// The Workflow runtime restarts an agent from scratch after stallMs (default 180 s) without a finished
// tool call; writing a large ref_stages.py or kernel in one turn takes longer than that. It applies to this
// script's own agents only: kernel_lane reads no stall argument, so its agents keep the runtime default.
const AGENT_STALL_MS = intArg(A.agent_stall_ms, 600000, 0);
const LLM_STATS = String(A.llm_stats != null ? A.llm_stats : 'true').trim().toLowerCase() !== 'false';

const GEAK_ROOT = dirOf(K_DIR);
const MK_WF_DIR = `${K_DIR}/layer`;
const E2E_WF_DIR = `${GEAK_ROOT}/e2e_workflow`;
const KERNEL_LANE = `${K_DIR}/kernel_lane.js`;
const RUNTIME_DIR = `${MK_WF_DIR}/runtime/mk_runtime`;
const MK_SCRIPTS = `${MK_WF_DIR}/scripts`;
const KNOW = `${MK_WF_DIR}/knowledge`;
const FIT_HINTS_IN = {
  ...(FIT_PARAMS_HINTS ? { FIT_PARAMS_HINTS } : {}),
  ...(FIT_PARAMS_AR_PROBE ? { AR_PROBE_JSON: FIT_PARAMS_AR_PROBE.split(',').map((x) => x.trim()).join(',') } : {}),
};
if (FIT_PARAMS_HINTS && (FIT_PARAMS_HINTS.replace(/\/+$/, '') === KNOW || FIT_PARAMS_HINTS.startsWith(`${KNOW}/`))) {
  throw new Error(`args.fit_params_hints must not be under ${KNOW} (knowledge/ is never written by a run)`);
}
const GPU_LOCK = `${K_DIR}/scripts/gpu_lock.sh`;
// run_tag: optional suffix for this run's eval-dir-level files (RUN_DIR, final_report, timeline), so two layer_author runs
// on different kinds of one eval dir (kind-scoped dirs contracts/<kind>, direct/<kind>, ... never collide) can run at
// once without overwriting each other's task_info / collect results. '' (default) = the unsuffixed names as before.
const RUN_TAG = slug(String(A.run_tag != null ? A.run_tag : '').trim());
const TAGSFX = RUN_TAG ? `_${RUN_TAG}` : '';
const RUN_DIR = `${EVAL_DIR}/layer_author${TAGSFX}`;

// ---------------------------------------------------------------------------
// Schemas
// ---------------------------------------------------------------------------
const obj = (props, required) => ({ type: 'object', properties: props, required: required || [], additionalProperties: true });
const arrStr = { type: 'array', items: { type: 'string' } };
const arrObj = { type: 'array', items: { type: 'object', additionalProperties: true } };
const arrAny = { type: 'array' };

const TASK_INFO_SCHEMA = obj({
  ok: { type: 'boolean' }, problems: arrStr, task_dir: { type: 'string' }, eval_dir: { type: 'string' },
  layer_kind: { type: 'string' }, framework: { type: 'string' }, tp: { type: ['number', 'null'] },
  required_gpu_count: { type: ['number', 'null'] }, level: {}, op_kind: {}, target_callable: {},
  return_status: {}, ut_mode: {}, model_path: { type: 'string' }, widths: arrAny, notes: { type: 'string' },
  tp_groups: arrAny, siblings: arrStr, pruned_checkpoint: {}, prune_cache: {},
}, ['ok']);

// freeze_layer.py collect: the Freeze result of the eval dir (one kind).
const FREEZE_SCHEMA = obj({
  eval_dir: { type: 'string' },
  device_gfx: { type: 'string' }, device_target: { type: 'string' },
  device_name: { type: 'string' }, physical_cu_count: { type: 'number' },
  framework: { type: 'object', additionalProperties: true },
  layers: arrObj, smoke: { type: 'string' }, notes: { type: 'string' },
}, ['eval_dir', 'layers', 'smoke']);

const CONTRACT_SCHEMA = obj({
  ok: { type: 'boolean' },
  stages: arrObj,          // [{id, task_dir, tp, op_spec, native_op, inputs, outputs}]
  stages_json: { type: 'string' }, ref_stages: { type: 'string' },
  numerics: { type: 'object', additionalProperties: true },
  cu_plan: { type: 'object', additionalProperties: true },
  widths_feasible: { type: 'array', items: { type: 'number' } },
  refusals: arrAny,        // also on disk: CONTRACT_DIR/refusals.json (finish checks it)
  notes: { type: 'string' },
}, ['ok', 'stages']);

const FINISH_SCHEMA = obj({
  ok: { type: 'boolean' },
  problems: arrStr,
  stages: arrObj,          // [{id, task_dir, tp, op_spec, native_op}] built + smoked by stage_scaffold.py
  contract: { type: 'object', additionalProperties: true },   // {stages_json, ref_stages, widths, numerics} on disk
  refusals: arrAny,        // contract/refusals.json (mk_refusals/1)
  cu_plan: {},             // contract/cu_plan.json (layer_architect step 5), null when absent: merged in by the runner
  notes: { type: 'string' },
}, ['ok']);

const GATE_SCHEMA = obj({
  ok: { type: 'boolean' },
  problems: arrStr,
  warnings: arrStr,
  speedup: { type: ['number', 'null'] },
  checks: { type: 'object', additionalProperties: true },
  no_verdict: { type: 'boolean' },
  notes: { type: 'string' },
}, ['ok']);
// A gate / walkback that never judged its candidate (GPU lock, IPC fault). The script's own
// "no_verdict:" problems count too: a runOnce agent's structured output can drop a field.
const noVerdictOf = (g) => {
  if (!g) return false;
  const nv = (ps) => (ps || []).some(p => String(p).startsWith('no_verdict:'));
  const last = (g.tried || [])[(g.tried || []).length - 1];
  return g.no_verdict === true || nv(g.problems) || !!(last && (last.no_verdict === true || nv(last.problems)));
};
const REFRESH_SCHEMA = obj({
  ok: { type: 'boolean' }, stale: arrStr, rebuilt: arrStr, problems: arrStr, notes: { type: 'string' },
}, ['ok']);
const DRAFT_SCHEMA = obj({
  ok: { type: 'boolean' }, skipped: { type: 'string' }, out_dir: { type: 'string' }, n_stages: { type: 'number' },
  recipes: arrStr, check_refs: {}, problems: {}, notes: {}, version_mismatch: arrAny, table_unresolved: arrAny,
}, ['ok']);

// fuse_gate.py prepare / install / walkback / optimize-task print one JSON object each (ok false + problems on refusal).
const FUSE_PREP_SCHEMA = obj({
  ok: { type: 'boolean' }, workspace: { type: 'string' }, commit: { type: 'string' },
  stages: arrObj, problems: arrStr, notes: { type: 'string' },
}, ['ok']);
const INSTALL_SCHEMA = obj({
  ok: { type: 'boolean' }, previous_kernel_src: { type: 'string' }, kernel_src_sha: { type: 'string' },
  speedup: { type: ['number', 'null'] }, problems: arrStr, notes: { type: 'string' },
}, ['ok']);
const WALKBACK_SCHEMA = obj({
  ok: { type: 'boolean' },
  winner: { type: ['object', 'null'], additionalProperties: true },   // {label, commit, speedup, gate, warnings}
  walked_back: { type: ['number', 'null'] }, reached_seed: { type: 'boolean' },
  tried: arrObj, installed: { type: ['object', 'null'], additionalProperties: true },
  no_verdict: { type: 'boolean' }, problems: arrStr, notes: { type: 'string' },
}, ['ok']);
const OPT_TASK_SCHEMA = obj({
  ok: { type: 'boolean' }, task: { type: 'string' }, seed_sha256: { type: 'string' },
  perf_baseline: { type: 'object', additionalProperties: true }, problems: arrStr, notes: { type: 'string' },
}, ['ok']);
const HANDBACK_SCHEMA = obj({
  ok: { type: 'boolean' }, problems: arrStr, refusals_added: arrAny, warnings: arrStr, notes: { type: 'string' },
}, ['ok']);

const FUSE_SCHEMA = obj({
  fused: { type: 'boolean' },
  milestone: { type: 'string' },         // chained | persistent (only persistent goes to the gate)
  correctness: { type: 'string' },       // "pass" = the layer unittest's CORRECTNESS: PASS on every rank
  seed_commit: { type: 'string' },
  baseline_ms: { type: ['number', 'null'] }, seed_ms: { type: ['number', 'null'] },
  speedup: { type: ['number', 'null'] },
  launches_per_layer: { type: ['number', 'null'] },
  stage_regression: { type: 'string' },  // "pass" = every stage's L0 test still passes against the fused build
  gate: { type: 'string' },              // the agent's own last fuse_gate run (advisory; the workflow re-runs it)
  notes: { type: 'string' },
  // mode=requalify (W6, docs/requalify.md "Framework numerics"): the class of the failure left (numerics | weights |
  // layout | harness | kernel | guard | other) and the numerics evidence written (mk.requalify_numerics/1)
  failure_class: { type: 'string' },
  numerics_evidence: { type: 'string' },
}, ['fused', 'correctness']);

const REPORT_SCHEMA = obj({ report_path: { type: 'string' }, note: { type: 'string' } }, ['report_path']);

// ---------------------------------------------------------------------------
// Agent helpers (same contract as kernel_workflow.js)
// ---------------------------------------------------------------------------
const cfg = (o) => Object.entries(o).map(([k, v]) =>
  `- ${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`).join('\n');

const LLM_TL = { schema: 'geak.agent_timeline/1', workflow: 'layer_author', events: [], nested: [] };
const TL_ROLE_RE = /You are the ([A-Za-z0-9_.\-]+)\.\s*PHASE=([A-Za-z0-9_.\-]+)\./;
function tlAgent(prompt, o, attempt) {
  if (!LLM_STATS) return null;
  const m = TL_ROLE_RE.exec(String(prompt || ''));
  const e = {
    seq: LLM_TL.events.length, phase: (o && o.phase) || '', label: (o && o.label) || 'agent',
    role: m ? m[1] : '', sub_phase: m ? m[2] : '', attempt: attempt, ok: false,
  };
  LLM_TL.events.push(e);
  return e;
}
// Prepended to every agent prompt at this single agent() funnel, so inline prompts inherit it too.
// A role agent's turn ending IS its return: a job it left running in the background is orphaned
// and its result is never seen. The wait rule never starts a command with `sleep`.
const PROCESS_SAFETY = `## PROCESS SAFETY AND LONG COMMANDS
This container may run other users' jobs and the caller's orchestrator. NEVER run pattern-matched
process cleanup: no \`pkill -f\`, \`pgrep -f ... | xargs kill\`, \`killall\`, \`ps ... | grep | xargs kill\`,
and never \`kill -- -PGID\` for a group you did not create; that applies inside scripts you write too.
Stop ONLY processes you started, by the pid (or the pgid of a \`setsid\` you ran) captured at launch.

Your Bash tool caps one foreground call at BASH_MAX_TIMEOUT_MS (10 min by default), while a multi-rank
unittest or a gate can take longer. Do NOT use the tool's \`run_in_background\` mode for long jobs.
Launch long jobs orphaned to init and wait on what they produce:
    setsid nohup bash <script>.sh > <script>.out 2>&1 < /dev/null &  echo $! > <script>.pid
then wait in SEPARATE foreground calls, each a bounded loop that checks BEFORE it sleeps:
    timeout 540 bash -c 'until [ -e <done-marker> ] || ! kill -0 $(cat <script>.pid) 2>/dev/null; do sleep 20; done'; tail -5 <script>.out
Repeat until the job's output exists or the job is provably dead. NEVER wait by ending your turn and
never return while a job of yours is still running: your turn ending is your return, and you cannot
resume. Before returning, make sure every job you started has exited.
Your turn may take hours. Long jobs that your role requires are the work itself: start them and wait
them out. Never skip, defer or "hand off" a required step because it is slow or the GPUs are shared;
a result that did not attempt a required step is a failure. There is still a hard ceiling (several
hours) after which your result is discarded, so spend GPU time on required steps, not on extra
diagnostic runs: debug on the smallest input that reproduces the issue.

`;
// The guard only stops waiting: the timed-out agent and its detached jobs keep running.
const timedOut = new Set();
async function agentT(p, o, timeoutMs) {
  p = typeof p === 'string' ? PROCESS_SAFETY + p : p;
  if (AGENT_STALL_MS > 0 && !(o && o.stallMs != null)) o = Object.assign({}, o, { stallMs: AGENT_STALL_MS });
  const label = (o && o.label) ? o.label : 'agent';
  const limit = timeoutMs != null ? timeoutMs : AGENT_TIMEOUT_MS;
  for (let attempt = 1; attempt <= AGENT_RETRIES; attempt++) {
    const ev = tlAgent(p, o, attempt);
    try {
      if (typeof setTimeout !== 'function' || !(limit > 0)) {
        const r0 = await agent(p, o); if (ev && r0) ev.ok = true; return r0;
      }
      let to;
      const guard = new Promise((resolve) => {
        to = setTimeout(() => {
          log(`  [hung-agent guard] ${label} exceeded ${Math.round(limit / 60000)}min with no return — resolving null.`);
          timedOut.add(label);
          resolve(null);
        }, limit);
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

function roleAgent(role, phaseName, intro, inputs) {
  return `You are the ${role}. PHASE=${phaseName}.
First Read ${MK_WF_DIR}/roles/${role}.md and follow its instructions for PHASE=${phaseName}.
Read any knowledge files it points you to under ${MK_WF_DIR}/knowledge/.
Do all filesystem/shell work yourself (Bash/Read/Write). ${intro}

## Inputs
${cfg(inputs)}

Return ONLY the structured JSON the role file specifies (a StructuredOutput tool is forced).`;
}

function makeSem(n) {
  let free = n; const waiters = [];
  return {
    async with(fn) {
      if (free > 0) free--; else await new Promise((resolve) => waiters.push(resolve));
      try { return await fn(); } finally { if (waiters.length) waiters.shift()(); else free++; }
    },
  };
}

const says = (v, w) => String(v == null ? '' : v).trim().toLowerCase().startsWith(w);
const primSpeedup = (r) => {
  if (!r) return 0;
  const g = r.final_speedup != null ? r.final_speedup
          : (r.final_weighted != null ? r.final_weighted : (r.final_geomean != null ? r.final_geomean : 0));
  return Number.isFinite(g) ? g : 0;
};
const absorb = (r) => { if (LLM_STATS && r && r.llm_timeline) LLM_TL.nested.push(r.llm_timeline); };
// The ONLY workflow() call of this script (StageAuthor's stage lanes and Optimize, both kernel_lane; a static test keeps
// it so). A nested run (args.nested, mode=layer) is already level 1 of the runtime's one-level nesting: the argument
// checks keep it off both paths, and this throws should any path still reach here.
function laneWorkflow(ref, a) {
  if (NESTED) {
    throw new Error(`layer_author.js nested=true (mode=layer) must not nest ${ref && ref.scriptPath}: ` +
      'the runtime nests one level only (route=direct, no StageAuthor, no Optimize)');
  }
  return workflow(ref, a);
}

// The prompt of an agent that only runs one script, detached so a Bash tool timeout cannot kill it
// and the agent cannot start it twice; it returns the script's JSON as is. ``out`` is a path prefix the
// script's stdout / stderr / exit code go to; ``fallback`` the JSON (with a "notes" field) returned when
// the script printed none.
const runOnce = (cmd, out, fallback) => `Start this one command exactly once, detached, with this Bash call:
    mkdir -p ${shq(dirOf(out) || '.')}; rm -f ${shq(out + '.json')} ${shq(out + '.err')} ${shq(out + '.exit')}; nohup ${withWrap('bash')} -c ${shq(`${cmd} > ${shq(out + '.json')} 2> ${shq(out + '.err')}; echo $? > ${shq(out + '.exit')}`)} >/dev/null 2>&1 &
Then wait until ${out}.exit exists, in separate foreground Bash calls of this bounded form (it checks
before it sleeps; repeat it until ls finds the file, which can take several minutes):
    timeout 540 bash -c ${shq(`until [ -e ${shq(out + '.exit')} ]; do sleep 20; done`)}; ls ${shq(out + '.exit')}
Then Read ${out}.json. It holds one JSON object. Return that object verbatim as
StructuredOutput: do not edit, fix, rerun or summarize anything, and return it as written even when
the exit code is non-zero. Never start the command a second time; if ${out}.json is empty or not JSON,
return ${JSON.stringify(fallback)} with "notes" set to the last 40 lines of ${out}.err.`;
const runScript = (who, label, phaseName, cmd, out, schema) => agentT(`You are the ${who}.
${runOnce(cmd, out, { ok: false, problems: [], notes: '' })}`, { phase: phaseName, label, schema });
const problemsOf = (r, what) => (r ? (r.problems || []).concat(r.notes ? [r.notes] : []) : [`${what} returned nothing`]);

// ``run(k)`` runs a gate (k = 0, then the lock retries); its result once it has a verdict, or the last one.
async function untilVerdict(what, run) {
  let g = await run(0);
  for (let k = 1; noVerdictOf(g) && k <= GATE_LOCK_RETRIES; k++) {
    log(`${what}: the gate got no verdict (GPU lock not acquired, or a GPU IPC fault); running it again (${k}/${GATE_LOCK_RETRIES}).`);
    g = await run(k);
  }
  return g;
}

// ===========================================================================
// PHASE: Load — the frozen layer task (kernel-ut references/layer-ut.md) and its eval dir
// ===========================================================================
phase('Load');
// A small Python program (no shell state; argv: the task, MK_SCRIPTS): the task's records as JSON, ok false +
// problems when it is not a frozen L4 lite task at <eval dir>/layers/<task>, when another task of the same kind
// sits under <eval dir>/layers (contracts/<kind> and stage_tasks/<kind> would be shared, and freeze_layer collect
// --fresh-contract would undo that task's Contract too), or when the task's pruned checkpoint does not resolve
// under the effective MK_PRUNE_CACHE. Also the frozen tp_groups (meta.json, else freeze_spec.json).
const TASK_INFO_PY = [
  'import json,os,sys',
  't=os.path.abspath(sys.argv[1])',
  'L=lambda r,d=t:(json.load(open(os.path.join(d,r))) if os.path.isfile(os.path.join(d,r)) else None)',
  'm=L("meta.json") or {}',
  'rk=L("run/requested_kernel.json") or {}',
  'rt=L("run/RETURN.json") or {}',
  'fr=L("freeze_result.json") or {}',
  'fs=L("freeze_spec.json") or {}',
  'fw=m.get("framework")',
  'fwn=str((fw.get("name") if isinstance(fw,dict) else fw) or (m.get("regime") or {}).get("framework") or "vllm").strip().lower()',
  'need=["meta.json","run/requested_kernel.json","run/RETURN.json","freeze_result.json"]',
  'p=(["not a directory: "+t] if not os.path.isdir(t) else [n+" missing" for n in need if not os.path.isfile(os.path.join(t,n))])',
  'n=rk.get("required_gpu_count")',
  'tp=int(m.get("tp") or 0)',
  'p+=(["run/RETURN.json status is "+str(rt.get("status"))+", not frozen"] if rt and rt.get("status")!="frozen" else [])',
  'p+=(["run/requested_kernel.json level is "+str(rk.get("level"))+", not L4"] if rk and rk.get("level")!="L4" else [])',
  'p+=(["meta.json ut_mode is "+str(m.get("ut_mode"))+", not lite"] if m and m.get("ut_mode")!="lite" else [])',
  'p+=(["run/requested_kernel.json required_gpu_count "+str(n)+" != meta.json tp "+str(tp)] if n and tp and int(n)!=tp else [])',
  'p+=(["the task is not at <eval dir>/layers/<task>: "+t] if os.path.basename(os.path.dirname(t))!="layers" else [])',
  'kinds=lambda d:{x for x in [(L("meta.json",d) or {}).get("layer_kind"),(L("run/requested_kernel.json",d) or {}).get("layer_kind")]+[(y or {}).get("layer_kind") for y in ((L("freeze_result.json",d) or {}).get("layers") or [])] if x}',
  'k=m.get("layer_kind") or rk.get("layer_kind") or ((fr.get("layers") or [{}])[0] or {}).get("layer_kind") or ""',
  'p+=([] if k else ["no layer_kind in meta.json / freeze_result.json"])',
  'up=os.path.dirname(t)',
  'sib=[os.path.join(up,d) for d in (sorted(os.listdir(up)) if k and os.path.isdir(up) else []) if os.path.join(up,d)!=t and os.path.isdir(os.path.join(up,d)) and k in kinds(os.path.join(up,d))]',
  'p+=(["another task of layer kind "+k+" is under "+up+": "+", ".join(sib)+" (one task per kind per eval dir: contracts/"+k+" and stage_tasks/"+k+" would be shared; move it to another eval dir)"] if sib else [])',
  'tg=m.get("tp_groups") or fs.get("tp_groups") or []',
  'tg=[[str(int(x)) for x in g.split("+") if x.strip()] for g in tg.split(",") if g.strip()] if isinstance(tg,str) else [[str(int(x)) for x in g] for g in tg]',
  'pc=None',
  'if not p and m.get("model_path"):\n'
    + '    import importlib.util as iu\n'
    + '    try:\n'
    + '        sp=iu.spec_from_file_location("_mk_prefix_live",os.path.join(sys.argv[2],"prefix_live.py"))\n'
    + '        pl=iu.module_from_spec(sp)\n'
    + '        sp.loader.exec_module(pl)\n'
    + '        pc=pl.pruned_model(m,build=False)[0]\n'
    + '    except Exception as e:\n'
    + '        p.append("the pruned checkpoint does not resolve under the effective MK_PRUNE_CACHE="+(os.environ.get("MK_PRUNE_CACHE") or "~/.cache/mk_pruned (unset)")+" (pass args.prune_cache = the MK_PRUNE_CACHE the task was frozen with): "+type(e).__name__+": "+str(e))',
  'print(json.dumps({"ok":not p,"problems":p,"task_dir":t,"eval_dir":os.path.dirname(os.path.dirname(t)),"layer_kind":k,'
    + '"framework":fwn,"tp":tp,"required_gpu_count":n,"level":rk.get("level"),"op_kind":rk.get("op_kind"),'
    + '"target_callable":rk.get("target_callable"),"return_status":rt.get("status"),"ut_mode":m.get("ut_mode"),'
    + '"model_path":m.get("model_path") or "","widths":m.get("widths") or [],"tp_groups":tg,"siblings":sib,'
    + '"pruned_checkpoint":pc,"prune_cache":os.environ.get("MK_PRUNE_CACHE") or ""}))',
  'sys.exit(0 if not p else 1)',
].join('\n');

const loadFail = (why) => {
  log(`Load FAILED: ${String(why).slice(0, 1500)}`);
  return { status: 'load_failed', validation_status: 'load_failed', task_dir: TASK_DIR, eval_dir: EVAL_DIR, reason: why, ...NESTED_TAG };
};
const info = await runScript('task_loader', 'task_info', 'Load',
  withPrune(`python3 -c ${shq(TASK_INFO_PY)} ${shq(TASK_DIR)} ${shq(MK_SCRIPTS)}`), `${RUN_DIR}/task_info`, TASK_INFO_SCHEMA);
if (!info || info.ok !== true) {
  return loadFail(`${TASK_DIR} is not a usable frozen layer task: ${problemsOf(info, 'task_info').join('; ')}`);
}
const KIND = String(info.layer_kind);
if (REQUALIFY) {
  // before collect (fresh_contract retires contracts/<kind>): the old Contract is read only, requalify works on a copy
  const cd = `${EVAL_DIR}/contracts/${slug(KIND)}`;
  const oc = OLD_CONTRACT_ARG || `${dirOf(dirOf(OLD_TASK_DIR))}/contracts/${slug(KIND)}`;
  if (oc === cd || oc.startsWith(`${cd}/`) || cd.startsWith(`${oc}/`)) {
    throw new Error(`args.old_contract (${oc}) overlaps this eval dir's Contract dir ${cd}: requalify copies the old ` +
      'Contract there and repairs the copy; pass the old eval dir\'s Contract (read only)');
  }
}
const FRAMEWORK = String(info.framework || 'vllm').trim().toLowerCase();
if (FRAMEWORK !== 'vllm' && FRAMEWORK !== 'sglang') return loadFail(`the task's framework is ${FRAMEWORK}, not vllm or sglang`);
const TP = intArg(info.required_gpu_count != null ? info.required_gpu_count : info.tp, 1, 1);

// TP groups. kernel_lane's stage lanes see only the LEADERS ("2,4") as their pool unless the stage all-reduces:
// gpu_lock.sh leases a leader, and the task's unittest (mp_harness) leases the leader's remaining members through
// tp_group_lock.py. Plain ids are cut into groups of TP in order.
const GROUPS = (() => {
  const grouped = GPU_RAW.some(g => g.length > 1);
  if (grouped || TP === 1) return GPU_RAW;
  if (GPU_FLAT.length % TP) {
    throw new Error(`args.gpu_ids=${GPU_SPEC}: ${GPU_FLAT.length} GPU(s) do not split into TP groups of ${TP} (run/requested_kernel.json)`);
  }
  const out = [];
  for (let i = 0; i < GPU_FLAT.length; i += TP) out.push(GPU_FLAT.slice(i, i + TP));
  return out;
})();
GROUPS.forEach((g) => {
  if (g.length !== TP) throw new Error(`TP group ${g.join('+')} has ${g.length} GPUs but the task's TP is ${TP}`);
});
// The lanes' unittests (mp_harness -> tp_group_lock) widen with the task's FROZEN meta.tp_groups: kernel_lane takes
// no environment, so MK_TP_GROUPS reaches only the commands this script builds. A run group that is not a frozen
// group would make every lane unittest fail with GPU_GROUP: FAIL while the gates pass: refuse it up front.
// (TP 1: tp_group_lock never widens, any card works.)
const FROZEN_GROUPS = (Array.isArray(info.tp_groups) ? info.tp_groups : [])
  .map(g => (Array.isArray(g) ? g : String(g).split('+')).map(x => String(x).trim()).filter(Boolean)).filter(g => g.length);
const groupKey = (g) => g.map(Number).sort((a, b) => a - b).join('+');
if (TP > 1 && FROZEN_GROUPS.length) {
  const frozenKeys = new Set(FROZEN_GROUPS.map(groupKey));
  const stray = GROUPS.filter(g => !frozenKeys.has(groupKey(g)));
  if (stray.length) {
    throw new Error(`args.gpu_ids=${GPU_SPEC}: TP group(s) ${stray.map(g => g.join('+')).join(', ')} are not among the task's ` +
      `frozen tp_groups ${FROZEN_GROUPS.map(g => g.join('+')).join(',')} (meta.json / freeze_spec.json): the lanes' unittests ` +
      'lease only frozen groups; pass gpu_ids as frozen groups (e.g. "' + FROZEN_GROUPS.map(g => g.join('+')).join(',') + '") or re-freeze');
  }
} else if (TP > 1) {
  log(`Load: the task records no frozen tp_groups; the run's groups ${GROUPS.map(g => g.join('+')).join(',')} are not checked against them.`);
}
const LEADERS = GROUPS.map(g => g[0]).join(',');
const TP_GROUPS = GROUPS.map(g => g.join('+')).join(',');
const GPU_ENV = `GPU_LOCK=${shq(GPU_LOCK)} GPU_POOL=${LEADERS} MK_TP_GROUPS=${TP_GROUPS}${PRUNE_ENV ? ` ${PRUNE_ENV}` : ''}`;
const SHARED = {
  MK_WF_DIR, KERNEL_WF_DIR: K_DIR, E2E_WF_DIR, RUNTIME_DIR, MK_SCRIPTS, GPU_LOCK,
  TP_GROUP_LOCK: `${MK_SCRIPTS}/tp_group_lock.py`, TASK_SCAFFOLD: `${MK_SCRIPTS}/task_scaffold.py`,
  TP: String(TP), TP_GROUPS, GPU_POOL: LEADERS, FRAMEWORK,
  ...(PRUNE_CACHE ? { MK_PRUNE_CACHE: PRUNE_CACHE } : {}),
  // agents run their own GPU / Python commands under the same prefix (see exec_wrap)
  ...(EXEC_WRAP ? { EXEC_WRAP } : {}),
};

// freeze_layer.py collect: the device identity (plan_draft.json, else the task metas), every freeze step ok, verify_freeze
// --static-only again, and (fresh_contract, start_from=contract) an earlier Contract of this kind undone.
const collectCmd = [withPrune(`python3 ${MK_SCRIPTS}/freeze_layer.py collect`) + ` --eval-dir ${shq(EVAL_DIR)} --kinds ${shq(KIND)} --verify-static`,
  ...(FRESH_CONTRACT ? ['--fresh-contract'] : []),
  ...(REUSE_REFS ? ['--reuse-refs'] : []),
  `--framework ${FRAMEWORK}`].join(' ');
const frozen = await agentT(`You are the freeze_loader. PHASE=collect.
${runOnce(collectCmd, `${RUN_DIR}/collect`, { eval_dir: EVAL_DIR, layers: [], smoke: 'fail', notes: '' })}`,
{ phase: 'Load', label: 'freeze_loader:collect', schema: FREEZE_SCHEMA });
// collect reads every layers/*/freeze_result.json of the kind: the run's layer is the one whose task_dir is
// TASK_DIR. Another task of the kind (task_info refuses it before collect; this is the guard on collect's
// answer) would share contracts/<kind> and stage_tasks/<kind>.
const normDir = (d) => String(d || '').trim().replace(/\/+$/, '');
const sameKind = frozen ? (frozen.layers || []).filter(l => l && l.layer_kind === KIND) : [];
const frozenLayer = sameKind.find(l => normDir(l.task_dir) === TASK_DIR) || null;
const otherTasks = sameKind.filter(l => normDir(l.task_dir) !== TASK_DIR).map(l => normDir(l.task_dir) || '?');
if (otherTasks.length) {
  return loadFail(`freeze_layer.py collect found another ${KIND} task under ${EVAL_DIR}/layers: ${otherTasks.join(', ')} ` +
    `(one task per layer kind per eval dir: contracts/${slug(KIND)} and stage_tasks/${slug(KIND)} would be shared; move it to another eval dir)`);
}
if (!frozen || !says(frozen.smoke, 'pass') || !frozenLayer) {
  return loadFail(`freeze_layer.py collect: ${frozen ? frozen.notes || `no frozen ${KIND} task at ${TASK_DIR}` : 'freeze_loader returned nothing'}`);
}
const IDENTITY = {
  gfx: String(frozen.device_gfx || '').trim().toLowerCase(),
  target: String(frozen.device_target || '').trim().toLowerCase(),
  name: String(frozen.device_name || '').trim(),
  cus: Number(frozen.physical_cu_count) || 0,
};
if (!IDENTITY.gfx) return loadFail(`freeze_layer.py collect reported no device_gfx (${EVAL_DIR}/plan_draft.json, task meta.gfx)`);
if (A.expected_gfx && IDENTITY.gfx !== String(A.expected_gfx).trim().toLowerCase()) {
  throw new Error(`GPU architecture mismatch: expected ${A.expected_gfx}, the task was frozen on ${IDENTITY.gfx}`);
}
const LAYER = {
  layer_kind: KIND, task_dir: TASK_DIR,
  widths: frozenLayer.widths || info.widths || [], op_spec: frozenLayer.op_spec || {},
  stage_boundaries_captured: frozenLayer.stage_boundaries_captured || [],
};
const WIDTHS = LAYER.widths;
log(`Load: ${KIND} (${FRAMEWORK}, TP ${TP}, groups ${TP_GROUPS}) on ${IDENTITY.gfx} (${IDENTITY.cus} CUs); eval dir ${EVAL_DIR}` +
  `${frozen.notes ? `; collect: ${String(frozen.notes).slice(0, 400)}` : ''}`);

// Arguments every kernel_lane call shares.
const laneCommon = () => ({
  workflow_dir: K_DIR,
  frozen_oracle: 'true',
  expected_gfx: IDENTITY.gfx, expected_target: IDENTITY.target,
  expected_device_name: IDENTITY.name, expected_physical_cu_count: IDENTITY.cus,
  update_experience: 'off',
  // The lanes' experience KB stays with this run. kernel_lane's default is <GEAK root>/kb_artifacts + kb_store_local
  // (the code checkout) plus the shared KB service when credentials exist (permanent records); stage kernels are
  // named mk_stage_<id> with no model or layer in the name, so a shared KB would file every model's `attn` stage under
  // one canonical id and warm-start one model's stage from another's.
  kb_remote: 'off',
  kb_artifacts_dir: `${EXP_ROOT}/kb_artifacts`,
  kb_store_dir: `${EXP_ROOT}/kb_store_local`,
  ...(A.llm_stats != null ? { llm_stats: String(A.llm_stats) } : {}),
  ...(A.use_learned_kb != null ? { use_learned_kb: String(A.use_learned_kb) } : {}),
  ...(A.agent_timeout_ms != null ? { agent_timeout_ms: A.agent_timeout_ms } : {}),
  ...(A.agent_retries != null ? { agent_retries: A.agent_retries } : {}),
  // no agent_stall_ms: kernel_lane does not read it (its agents use the runtime's default stall timeout)
});

const CONTRACT_DIR = `${EVAL_DIR}/contracts/${slug(KIND)}`;
const STAGE_ROOT = `${EVAL_DIR}/stage_tasks/${slug(KIND)}`;
// mode=requalify never lets an inherited MK_ALLOW_FRAMEWORK_MISMATCH reach a gate: the re-stamped mk_guard.json is the
// requalify claim and the gate decides (docs/requalify.md).
const FUSE_GATE = `${REQUALIFY ? 'env -u MK_ALLOW_FRAMEWORK_MISMATCH ' : ''}${GPU_ENV} python3 ${MK_SCRIPTS}/fuse_gate.py`;
const REQUALIFY_PY = `${MK_SCRIPTS}/requalify.py`;
const RQ_DIR = `${RUN_DIR}/requalify`;
const OLD_CONTRACT = REQUALIFY ? (OLD_CONTRACT_ARG || `${dirOf(dirOf(OLD_TASK_DIR))}/contracts/${slug(KIND)}`) : '';

// ===========================================================================
// Contract
// ===========================================================================
// ``extra``: more architect inputs (mode=requalify: the precheck and the old Contract); none in author mode.
async function contractLayer(layer, extra) {
  const kind = layer.layer_kind;
  const out = { layer_kind: kind, task_dir: layer.task_dir, eval_dir: EVAL_DIR, status: 'running' };
  let draftNote = '';
  if (CONTRACT_DRAFT) {
    // Recipes + backend tables write a seed stages.json / ref_stages.py before the agent starts; an
    // existing stages.json (a Contract resumed in place) is left alone.
    const draftCmd = `if [ -f ${shq(`${CONTRACT_DIR}/stages.json`)} ]; then echo '{"ok": true, "skipped": "stages.json exists"}'; ` +
      `else ${GPU_ENV} GEAK_GPU_ALLOWED=${GPU_FLAT.join(',')} python3 ${MK_SCRIPTS}/contract_stage.py draft --task ${shq(layer.task_dir)} --out ${shq(CONTRACT_DIR)} --check-refs --json-only; fi`;
    let d = await runScript(`contract_draft runner for ${kind}`, `contract_draft:${kind}`, 'Contract',
      draftCmd, `${CONTRACT_DIR}/draft_run`, DRAFT_SCHEMA);
    // W2: a stage that wanted a knowledge table and ended without a usable one (C/table_unresolved.json). Before the
    // architect, identify re-identifies it from the weight index and the framework source into the run-local
    // C/run_aliases.json (never knowledge/) and the draft runs again into the same CONTRACT_DIR, reading it.
    const tu = d && !d.skipped && Array.isArray(d.table_unresolved) ? d.table_unresolved : [];
    let tuNote = '';
    if (tu.length) {
      out.table_unresolved = tu;
      const fwSrc = FRAMEWORK_SRC ? ` --framework-src ${shq(FRAMEWORK_SRC)}` : '';
      // the model source the identify trials and the re-draft read their facts from (scoring, routed_scaling_factor,
      // ...): the same framework_src tree the capability probe reads; a variable already set in the environment wins
      // (SGLang: the checkout's python/ dir when it holds the package). The first draft above is left as it was.
      const srcEnv = !FRAMEWORK_SRC ? '' : FRAMEWORK === 'sglang'
        ? `MK_SGLANG_SRC=\${MK_SGLANG_SRC:-$(if [ -f ${shq(`${FRAMEWORK_SRC}/python/sglang/__init__.py`)} ]; then ` +
          `printf %s ${shq(`${FRAMEWORK_SRC}/python`)}; else printf %s ${shq(FRAMEWORK_SRC)}; fi)} `
        : `MK_VLLM_SRC=\${MK_VLLM_SRC:-${shq(FRAMEWORK_SRC)}} `;
      const idCmd = `${srcEnv}${GPU_ENV} GEAK_GPU_ALLOWED=${GPU_FLAT.join(',')} python3 ${MK_SCRIPTS}/contract_stage.py identify ` +
        `--task ${shq(layer.task_dir)} --contract ${shq(CONTRACT_DIR)}${fwSrc} > ${shq(`${CONTRACT_DIR}/identify_run.out`)} ` +
        `2> ${shq(`${CONTRACT_DIR}/identify_run.log`)}; ${srcEnv}${GPU_ENV} GEAK_GPU_ALLOWED=${GPU_FLAT.join(',')} python3 ` +
        `${MK_SCRIPTS}/contract_stage.py draft --task ${shq(layer.task_dir)} --out ${shq(CONTRACT_DIR)} --check-refs --json-only`;
      const d2 = await runScript(`contract_identify runner for ${kind}`, `contract_identify:${kind}`, 'Contract',
        idCmd, `${CONTRACT_DIR}/redraft_run`, DRAFT_SCHEMA);
      const left = d2 && Array.isArray(d2.table_unresolved) ? d2.table_unresolved : [];
      const redrafted = !!(d2 && (d2.ok === true || Number(d2.n_stages) > 0));
      out.identify = { ran: true, redrafted, remaining: redrafted ? left : tu };
      const which = (xs) => xs.map(x => `${(x && x.stage) || '?'}:${(x && x.op) || '?'} (${(x && x.why) || '?'})`).join(', ');
      tuNote = ` TABLE UNRESOLVED: the first draft could not map ${which(tu)} to a knowledge table; the workflow ran ` +
        `contract_stage.py identify (CONTRACT_DIR/identify_report.json; run-local CONTRACT_DIR/run_aliases.json, never ` +
        `knowledge/) and ${redrafted ? 're-ran the draft with it (the files above are the re-draft\'s)' : 'the re-draft returned nothing usable: ' +
          'CONTRACT_DIR may hold a mix of first-draft and partial re-draft files, and CONTRACT_DIR/run_aliases.json (if identify ' +
          'wrote one) is read by every later draft and finish; check stages.json against DRAFT_REPORT, or move ' +
          'run_aliases.json aside and draft again'}. ` +
        (redrafted && !left.length ? 'The re-draft mapped every one of them: keep run_aliases.json as it is.'
          : `Still unmapped: ${which(redrafted ? left : tu)} (CONTRACT_DIR/table_unresolved.json): map them by hand (role ` +
            'step 0: stage note + op_params override with the evidence) or keep the request with a checkable template_skip.');
      if (redrafted) { out.draft_first = d || null; d = d2; }
    }
    out.draft = d || null;
    const nDraft = d ? Number(d.n_stages) || 0 : 0;
    if (d && d.skipped) {
      draftNote = `resumed contract: ${CONTRACT_DIR}/stages.json exists (an earlier Contract kept in place, the draft was ` +
        'skipped). Do NOT run contract_stage.py draft: it would overwrite stages.json, ref_stages.py and draft_stages.json. ' +
        'Continue from the files in CONTRACT_DIR (DRAFT_REPORT, if that file exists, is the earlier draft\'s report).';
    } else if (d && d.ok === true) {
      draftNote = `contract_stage.py draft already ran (recipes ${(d.recipes || []).join(', ') || '?'}, ` +
        `${d.n_stages || 0} stage(s)): CONTRACT_DIR holds its stages.json / ref_stages.py / native_sources.json / ` +
        'draft_report.json. Do not run draft again; start at its report and edit what check-refs or finish rejects. ' +
        'Keep the draft\'s stages and their template requests: check-refs and finish re-check every template_skip by ' +
        'script (a "derive rejects:" must really be rejected, "no template:" is refused where the draft\'s request ' +
        'derives) and refuse a draft stage merged into another whose template derives -- a backend that runs two ' +
        'stages in one call (the monolithic aiter w4a16 MoE: router + experts) is not a reason, its table maps ' +
        'router_topk and moe_experts onto that one call.';
    } else if (d && nDraft > 0) {
      // ok false with stages: the draft wrote stages.json / draft_stages.json / ref_stages.py but reported problems
      // (e.g. a lite task's missing facts files); finish still enforces its template requests against draft_stages.json.
      draftNote = `contract_stage.py draft already ran WITH PROBLEMS (recipes ${(d.recipes || []).join(', ') || '?'}, ` +
        `${nDraft} stage(s)): ${problemsOf(d, 'contract_draft').join('; ').slice(0, 1500)}. Its files are kept in CONTRACT_DIR ` +
        '(stages.json / draft_stages.json / ref_stages.py / native_sources.json / draft_report.json). Do not run draft again ' +
        'and do not start over from scratch: start at its report, fix what the problems name and what check-refs or finish ' +
        'rejects, and keep the draft\'s stages and their template requests (finish re-checks them against draft_stages.json).';
    } else if (d && d.ok !== true) {
      draftNote = `contract_stage.py draft found no usable recipe (${problemsOf(d, 'contract_draft').join('; ').slice(0, 400)}); author from scratch.`;
    }
    // V1: a backend table read at another framework / package version than the task was frozen on
    const vm = d && Array.isArray(d.version_mismatch) ? d.version_mismatch : [];
    if (vm.length && draftNote) {
      draftNote += ` VERSION MISMATCH: backend table(s) ${vm.map(x => (x && x.table) || '?').filter((t, i, a) => a.indexOf(t) === i).join(', ')} ` +
        'were read at another framework / package version than the task was frozen on (DRAFT_REPORT version_mismatch); ' +
        'every op_param they derive is unverified (version_mismatch). ' + (FIT_PARAMS === 'auto'
        ? 'Run fit-params (role step 3a) on their template stages before calibrate --write: check-refs first; fit-params ' +
          'fits only the template stages whose check fails, the others keep their op_params (skipped_refs_pass).'
        : FIT_PARAMS === 'all'
          ? 'fit_params=all: run fit-params --all (role step 3a) on every template stage (not only those of these tables) before calibrate --write.'
          : 'fit_params=off: check those op_params against the framework source yourself (role step 2 override, reason in note).');
    }
    if (vm.length) out.version_mismatch = vm;
    if (tuNote && draftNote) draftNote += tuNote;
    if (draftNote) log(`Contract ${kind}: ${draftNote.slice(0, 300)}`);
  }
  let contract = await agentT(
    roleAgent('layer_architect', 'contract',
      'Decompose the layer into stages and turn each into a testable op task dir.', {
        ...SHARED, EVAL_DIR, LAYER_TASK_DIR: layer.task_dir, LAYER_KIND: kind,
        WIDTHS: layer.widths || WIDTHS, DEVICE_GFX: IDENTITY.gfx, PHYSICAL_CU_COUNT: IDENTITY.cus,
        STAGE_DIR_ROOT: STAGE_ROOT, CONTRACT_DIR, PRIOR_REFS: REUSE_REFS ? `${CONTRACT_DIR}/prior_refs` : '',
        REFUSALS: `${CONTRACT_DIR}/refusals.json`,
        CONTRACT_STAGE: `${MK_SCRIPTS}/contract_stage.py`, STAGE_SCAFFOLD: `${MK_SCRIPTS}/stage_scaffold.py`,
        REF_STAGE_LIB: `${MK_SCRIPTS}/ref_stage_lib.py`, REF_NOTES: `${KNOW}/contract_reference_notes.md`,
        STAGE_TEMPLATES: `${MK_SCRIPTS}/stage_templates.py`, BACKEND_TABLE: `${MK_SCRIPTS}/backend_table.py`,
        ...(FRAMEWORK !== 'vllm' ? { BACKEND_TABLES: `${KNOW}/backends/${FRAMEWORK}` } : {}),
        FRAMEWORK_SRC, FIT_PARAMS, FIT_PARAMS_OUT: `${CONTRACT_DIR}/fit_params.json`, ...FIT_HINTS_IN,
        STAGE_BOUNDARIES: layer.stage_boundaries_captured || [],
        ...(TASK ? { TASK } : {}),
        ...(draftNote ? { DRAFT_STATUS: draftNote, DRAFT_REPORT: `${CONTRACT_DIR}/draft_report.json` } : {}),
        ...(extra || {}),
      }),
    { phase: 'Contract', label: `layer_architect:contract:${kind}`, schema: CONTRACT_SCHEMA });
  // An explicit ok:false is the agent's verdict; no result at all (hung guard, stalls exhausted) is not:
  // finish below decides from disk, since the agent may have finished just before it was cut off.
  const returned = !!(contract && contract.ok && (contract.stages || []).length);
  if (contract && !returned) {
    return Object.assign(out, { status: 'contract_failed', reason: contract.notes || 'agent returned no stages' });
  }
  const fin = await contractFinish(layer);
  out.finish = fin || null;
  if (!fin || fin.ok !== true) {
    const why = finishWhy(fin);
    if (!returned) return Object.assign(out, { status: 'contract_failed', reason: `no result; finish: ${why}` });
    log(`Contract ${kind}: the agent reported ok but contract_stage.py finish FAILED: ${String(why).slice(0, 1500)}`);
    return Object.assign(out, { status: 'contract_failed', reason: `finish: ${why}` });
  }
  if (!returned) {
    if (!(fin.stages || []).length) {
      return Object.assign(out, { status: 'contract_failed', reason: 'no result; finish passed but lists no stages' });
    }
    log(`Contract ${kind}: the agent returned nothing, but contract_stage.py finish passed on disk; continuing from disk.`);
    out.recovered_from_disk = true;
    contract = contractFromDisk(layer, fin, 'recovered from disk: the Contract agent returned no result; finish passed');
  }
  return contractResult(out, contract, fin);
}

// The agent's ok is not the verdict: contract_stage.py finish re-reads what the scripts wrote
// (calibration written, refs unchanged since, check-refs passed, stage dirs built and smoked, refusals.json).
// stdin: finish's JSON; argv[1]: the contract dir. Anything that is not JSON passes through unchanged.
const CU_PLAN_MERGE_PY = [
  'import json,os,sys',
  's=sys.stdin.read()',
  'try:\n    r=json.loads(s)\nexcept ValueError:\n    sys.stdout.write(s)\n    sys.exit(1)',
  'f=os.path.join(sys.argv[1],"cu_plan.json")',
  'try:\n    r["cu_plan"]=json.load(open(f)) if os.path.isfile(f) else None\n'
    + 'except ValueError as e:\n    r["cu_plan"]=None\n    r.setdefault("warnings",[]).append("cu_plan.json is not JSON: "+str(e))',
  'print(json.dumps(r,indent=1,default=str))',
  'sys.exit(0 if r.get("ok") else 1)',
].join('\n');
function contractFinish(layer, tag) {
  const kind = layer.layer_kind;
  const t = tag ? `_${slug(tag)}` : '';
  // --brief: the runner hands back a small summary (the full object is CONTRACT_DIR/finish.json).
  // CU_PLAN_MERGE_PY adds CONTRACT_DIR/cu_plan.json as "cu_plan", so a resumed run's Fuse gets the plan too.
  // { ...; } so the runner's > out.json 2> out.err cover finish too (its traceback / CONTRACT_FINISH line), not only the merge
  const finishCmd = `{ python3 ${MK_SCRIPTS}/contract_stage.py finish --task ${shq(layer.task_dir)} ` +
    `--contract ${shq(CONTRACT_DIR)} --stage-root ${shq(STAGE_ROOT)} --brief | python3 -c ${shq(CU_PLAN_MERGE_PY)} ${shq(CONTRACT_DIR)}; }`;
  return agentT(`You are the contract_finish checker for ${kind}.
${runOnce(finishCmd, `${CONTRACT_DIR}/finish${t}_run`, { ok: false, problems: [], notes: '' })}`,
  { phase: tag ? 'StageAuthor' : 'Contract', label: `contract_finish:${kind}${tag ? `:${tag}` : ''}`, schema: FINISH_SCHEMA });
}
const finishWhy = (fin) => (fin ? (fin.problems || []).join('; ') || fin.notes || 'finish failed' : 'contract_finish returned nothing');

// CONTRACT_DIR/cu_plan.json as the finish runner merged it (an object), else null.
const cuPlanOf = (fin) => (fin && fin.cu_plan && typeof fin.cu_plan === 'object' && !Array.isArray(fin.cu_plan) ? fin.cu_plan : null);
// The contract as finish reads it from disk (stages.json order, the calibrated numerics, cu_plan.json).
function contractFromDisk(layer, fin, notes) {
  const disk = fin.contract || {};
  return { ok: true, stages: (fin.stages || []).map(s => Object.assign({}, s)),
    stages_json: disk.stages_json || `${CONTRACT_DIR}/stages.json`, ref_stages: disk.ref_stages || `${CONTRACT_DIR}/ref_stages.py`,
    numerics: disk.numerics || {}, widths_feasible: Array.isArray(disk.widths) && disk.widths.length ? disk.widths : (layer.widths || WIDTHS),
    cu_plan: cuPlanOf(fin) || {}, refusals: fin.refusals || [], notes };
}

// start_from=stageauthor|fuse: no layer_architect. A stage root built by an older checkout is rebuilt and
// smoked first (stage_scaffold.py refresh), so StageAuthor tests against this checkout's harness;
// then finish must pass on disk, exactly as at the end of a Contract.
async function resumeContract(layer) {
  const kind = layer.layer_kind;
  const out = { layer_kind: kind, task_dir: layer.task_dir, eval_dir: EVAL_DIR, status: 'running', resumed_contract: true };
  const ref = await runScript(`stage_refresh runner for ${kind}`, `stage_refresh:${kind}`, 'Contract',
    `${GPU_ENV} python3 ${MK_SCRIPTS}/stage_scaffold.py refresh --root ${shq(STAGE_ROOT)}`,
    `${STAGE_ROOT}/refresh`, REFRESH_SCHEMA);
  out.refresh = ref || null;
  if (!ref || ref.ok !== true) {
    return Object.assign(out, { status: 'contract_failed', reason: `stage refresh: ${problemsOf(ref, 'stage_refresh').join('; ')}` });
  }
  if ((ref.rebuilt || []).length) log(`[${kind}] stage dirs rebuilt for this checkout: ${(ref.stale || []).slice(0, 6).join(', ')}`);
  const fin = await contractFinish(layer);
  out.finish = fin || null;
  if (!fin || fin.ok !== true) return Object.assign(out, { status: 'contract_failed', reason: `finish: ${finishWhy(fin)}` });
  if (!(fin.stages || []).length) return Object.assign(out, { status: 'contract_failed', reason: 'finish passed but lists no stages' });
  log(`[${kind}] start_from=${START_FROM}: continuing from the finished Contract (${fin.stages.length} stage(s)).`);
  return contractResult(out, contractFromDisk(layer, fin, `start_from=${START_FROM}: the Contract on disk; finish passed`), fin);
}

function contractResult(out, contract, fin) {
  // The stage task dirs are stage_scaffold.py's (finish checked they were built + smoked), not the agent's.
  const built = new Map((fin.stages || []).map(s => [s.id, s]));
  const unbuilt = contract.stages.filter(s => !built.has(s.id)).map(s => s.id);
  if (unbuilt.length) {
    return Object.assign(out, { status: 'contract_failed', reason: `finish: no smoked stage dir for ${unbuilt.join(', ')}` });
  }
  // finish passed on every stage of stages.json: a stage the agent left out of its return is still part
  // of the contract (else StageAuthor never writes it), so the list is finish's, in stages.json order.
  const listed = new Map(contract.stages.map(s => [s.id, s]));
  const unlisted = (fin.stages || []).filter(s => !listed.has(s.id)).map(s => s.id);
  if (unlisted.length) {
    log(`[${out.layer_kind}] the Contract agent did not return stage(s) ${unlisted.join(', ')} that finish built and smoked; taking the stage list from finish (stages.json order).`);
    contract.stages = (fin.stages || []).map(s => listed.get(s.id) || Object.assign({}, s));
  }
  contract.stages = contract.stages.map(s => Object.assign({}, s, { task_dir: built.get(s.id).task_dir,
    tp: built.get(s.id).tp != null ? built.get(s.id).tp : s.tp, op_spec: built.get(s.id).op_spec || {} }));
  // cu_plan: the agent's return, else CONTRACT_DIR/cu_plan.json (role step 5 writes both).
  if (!(contract.cu_plan && Object.keys(contract.cu_plan).length) && cuPlanOf(fin)) contract.cu_plan = cuPlanOf(fin);
  // refusals: contract/refusals.json as finish read it (design §7.3 #1), else the agent's return. The file is
  // what the handback uses, the agent's list is its claim: when both exist their `what` sets must agree.
  if (Array.isArray(fin.refusals) && Array.isArray(contract.refusals)) {
    const whats = (rs) => rs.map(r => String(r && typeof r === 'object' ? r.what : r))
      .filter((w, i, a) => a.indexOf(w) === i).sort();
    const claimed = whats(contract.refusals);
    const onDisk = whats(fin.refusals);
    if (JSON.stringify(claimed) !== JSON.stringify(onDisk)) {
      return Object.assign(out, { status: 'contract_failed',
        reason: `refusals: the Contract agent returned [${claimed.join(', ')}] but ${CONTRACT_DIR}/refusals.json (finish) lists [${onDisk.join(', ')}]` });
    }
  }
  const refusals = Array.isArray(fin.refusals) ? fin.refusals : (contract.refusals || []);
  out.contract = { stages: contract.stages.map(s => s.id), widths_feasible: contract.widths_feasible,
    refusals, refusals_json: `${CONTRACT_DIR}/refusals.json`, stages_json: contract.stages_json || '',
    ref_stages: contract.ref_stages || '', numerics: contract.numerics || {}, cu_plan: contract.cu_plan || {}, notes: contract.notes || '',
    // V2: finish's record of fit-params (C/fit_params.json, C/table_delta.json); null when finish has none
    fit_params: fin.fit_params || null };
  if (Array.isArray(contract.widths_feasible) && !contract.widths_feasible.length) {
    return Object.assign(out, { status: 'no_feasible_width', reason: contract.notes || '' });
  }
  if (STOP_AFTER === 'contract') return Object.assign(out, { status: 'stopped_after_contract' });
  return Object.assign(out, { status: 'contracted', _contract: contract });
}

// ===========================================================================
// StageAuthor (route=stages, and the hybrid fallback of route=direct)
// ===========================================================================
// The author only sees OP_SPEC and the task dir, so the stage dir's own op_spec.json (stage_scaffold.py,
// returned by finish) is what it gets; a split stage that finish never saw points at its AUTHORING.md.
// stage_scaffold.device_fn: the stage's device function name (stage_<id>, non-word characters as _).
const deviceFn = (id) => `stage_${String(id).replace(/[^A-Za-z0-9_]/g, '_')}`;
// stage_scaffold.EFFICIENCY_DESCRIPTION / EFFICIENCY_RULE (design v3 §6.2), for the fallback op_spec only.
const EFFICIENCY_DESCRIPTION = 'One stage of a whole-layer (L4) decode monokernel. Write a correct AND efficient FlyDSL kernel, not the ' +
  'simplest correct baseline: no stage performance pass follows, the kernel you hand in is what Fuse inlines ' +
  'into the persistent layer kernel and what the whole-layer Optimize starts from. The speed denominator is the ' +
  'stage\'s native framework op sequence (GEAK_GEOMEAN_SPEEDUP = native time / your time). Before writing, read ' +
  'the native kernels (native_sources; AUTHORING.md \'How the framework computes it\'): their data layout, how they ' +
  'split the work over threads, waves and workgroups (a K split, a KV-sequence split and its softmax combine, the ' +
  'reduction across ranks), the vector widths of their loads, where they use matrix cores; port that method to ' +
  'FlyDSL (read only: importing or calling them fails the gate). One thread per output row or byte-at-a-time ' +
  'loads are far off the native time. Decode widths dominate: judge your time on the unittest\'s case lines ' +
  '(CUDA-graph replay of the launcher, cache flushed between samples), over the decode widths. Efficiency never ' +
  'relaxes correctness (float64 reference, err / tol <= 1 per output) or the shape rules of AUTHORING.md.';
const EFFICIENCY_RULE = 'Correct and efficient (op_spec description, AUTHORING.md \'Efficiency\'): no stage performance pass follows.';
function stageOpSpec(stage) {
  const s = stage.op_spec || {};
  if (s.op_kind === 'mk_stage') return s;
  const fn = deviceFn(stage.id);
  return { op_kind: 'mk_stage', stage: stage.id, tp: stage.tp, authoring: `${stage.task_dir}/AUTHORING.md`,
    entry: 'kernel_src/mk_stage.py:run', device_function: `kernel_src/${fn}.py:${fn}`,
    target_language: 'flydsl', cuda_graph_safe: true, description: EFFICIENCY_DESCRIPTION,
    rules: ['Read the authoring file first; it is the task statement.',
      `Write kernel_src/${fn}.py (device function ${fn} + launcher) and kernel_src/mk_stage.py (run).`,
      'Run `python3 unittest.py` inside WORKSPACE, never TASK_DIR/unittest.py (its kernel_src is a stub).',
      EFFICIENCY_RULE] };
}

// A refine reaches author_engineer only through OP_SPEC (kernel_lane hands it OP_SPEC and the task dir, not the
// lane's task text): op_spec.refine = {previous_workspace, gate_report, failure} plus a rules entry that says
// what to do with it, so the rule reads on its own.
const REFINE_RULE = 'REFINE: op_spec.refine is set, so this stage was attempted before and FAILED. If ' +
  'refine.previous_workspace is not empty, first copy refine.previous_workspace/kernel_src/ into WORKSPACE/kernel_src/ ' +
  '(the lane did not put it there) and start from that code: read refine.failure and refine.gate_report (the ' +
  'stage_gate verdict, a JSON file), keep what passed, find and fix the cause of the failure. If it is empty the ' +
  'previous attempt left no code: author the stage again and avoid refine.failure. Never loosen a check, tolerance ' +
  'or case to make it pass. Run `python3 unittest.py` inside WORKSPACE before you return.';
function refineSpec(spec, prev, refine) {
  const ws = prev.r && prev.r.eval_dir ? `${prev.r.eval_dir}/workspace` : '';
  return Object.assign({}, spec, {
    refine: { attempt: `${refine}/${STAGE_REFINES}`, previous_workspace: ws,
      gate_report: prev.gated && prev.exp_root ? `${prev.exp_root}/gate.json` : '',
      failure: String(stageWhy(prev)).slice(0, 4000) },
    rules: (spec.rules || []).concat([REFINE_RULE]),
  });
}

// GPU args of a stage lane (design §6.2): one card of a group (the group leaders as the pool, as in the source;
// the stage unittest leases the rest of the group itself through tp_group_lock), or, for a stage with an
// all-reduce (tp > 1), one whole group pinned with job_gpu_ids, so kernel_lane leases group:<ids> per command
// (stage tasks declare no required_gpu_count) and tp_group_lock passes that group through.
let AR_NEXT = 0;
function stageGpus(stage) {
  const tp = Number(stage.tp != null ? stage.tp : (stageOpSpec(stage).tp || 1));
  if (!(tp > 1)) return { gpu_ids: LEADERS };
  const g = GROUPS[AR_NEXT % GROUPS.length].join(',');
  AR_NEXT += 1;
  return { gpu_ids: g, job_gpu_ids: g };
}

// The lane's own verdict is not the verdict: stage_gate.py re-reads its workspace and re-runs it (hollowed
// device function, grid sizes). ``prev`` (a refine): the failed attempt before this one; its workspace and
// why it failed go into the lane's task, so the author fixes that code instead of starting over.
async function authorStage(layer, stage, attempt, refine, prev) {
  const tag = `${attempt ? '_split' + attempt : ''}${refine ? '_refine' + refine : ''}`;
  const expRoot = `${EXP_ROOT}/stages/${slug(layer.layer_kind)}/${slug(stage.id)}${tag}`;
  const spec0 = stageOpSpec(stage);
  const refTpl = spec0.template && spec0.template.ok ? [] : (spec0.reference_templates || []);
  const spec1 = refTpl.length && !(spec0.rules || []).some(x => String(x).startsWith('No op template fits'))
    ? Object.assign({}, spec0, { rules: (spec0.rules || []).concat([`No op template fits this stage: read ` +
      `${refTpl.map(op => `${KNOW}/op_templates/${op}/`).join(', ')} as a reference (AUTHORING.md "Op template" section ` +
      'says what carries over) and write the stage yourself.']) })
    : spec0;
  const spec = prev ? refineSpec(spec1, prev, refine) : spec1;
  const r = await laneWorkflow({ scriptPath: KERNEL_LANE }, {
    ...laneCommon(),
    kernel_path: stage.task_dir, mode: 'author', target_language: 'flydsl',
    budget: stageBudget(stage),
    op_spec: spec,
    ...stageGpus(stage),
    harness_addendum: `${KNOW}/stage_author_addendum.md`,
    exp_root: expRoot,
    task: [TASK, `Stage ${stage.id} of the ${layer.layer_kind} monokernel: write it as a correct and efficient FlyDSL ` +
      `device function plus a thin launcher, as ${stage.task_dir}/AUTHORING.md states.`,
    spec.template && spec.template.ok ? '' : (spec.reference_templates || []).length
      ? `No op template fits this stage; read ${spec.reference_templates.map(op => `${KNOW}/op_templates/${op}/`).join(', ')} ` +
        'as a reference (AUTHORING.md "Op template" section says what carries over) and write the stage yourself.'
      : '',
    prev ? refineNote(prev, refine) : ''].filter(Boolean).join('\n'),
    apply_to_original: 'false',
  });
  absorb(r);
  if (!(r && r.authored !== false && r.eval_dir && !says(r.validation_status, 'author_failed'))) {
    return { stage, r, ok: false, gate: null, exp_root: expRoot };
  }
  const gateCmd = `${GPU_ENV} python3 ${MK_SCRIPTS}/stage_gate.py check --task ${shq(stage.task_dir)} ` +
    `--workspace ${shq(`${r.eval_dir}/workspace`)} --out ${shq(`${expRoot}/gate.json`)}`;
  const label = `stage_gate:${slug(layer.layer_kind)}:${slug(stage.id)}${tag.replace(/_/g, ':')}`;
  const gate = await untilVerdict(`[${layer.layer_kind}] stage ${stage.id}${tag}`, (k) => agentT(
    `You are the stage_gate checker for stage ${stage.id} of ${layer.layer_kind}.
${runOnce(gateCmd, `${expRoot}/gate_run${k ? `_lock${k}` : ''}`, { ok: false, problems: [], notes: '' })}`,
    { phase: 'StageAuthor', label: `${label}${k ? `:lock${k}` : ''}`, schema: GATE_SCHEMA }));
  const noVerdict = noVerdictOf(gate);
  if (!gate || gate.ok !== true) {
    log(`[${layer.layer_kind}] stage ${stage.id}${tag}: kernel_lane says ${r.validation_status || '?'} but stage_gate.py ` +
      `${noVerdict ? 'got NO VERDICT (GPU lock / IPC fault)' : 'FAILED'}: ${String(stageWhy({ r, gate, gated: true })).slice(0, 1500)}`);
  }
  return { stage, r, ok: !!(gate && gate.ok === true), gate: gate || null, gated: true, exp_root: expRoot,
    ...(noVerdict ? { no_verdict: true } : {}) };
}

const stageWhy = (x) => (x.err ? `crashed: ${x.err}`
  : !x.r ? 'kernel_lane returned nothing'
    : x.gated && !x.gate ? 'stage_gate returned nothing'
      : !x.gate ? `kernel_lane: ${x.r.validation_status || 'not authored'}${x.r.notes ? ` (${String(x.r.notes).slice(0, 800)})` : ''}`
        : `stage_gate: ${(x.gate.problems || []).join('; ') || x.gate.notes || 'failed'}`);

function refineNote(prev, refine) {
  const ws = prev.r && prev.r.eval_dir ? `${prev.r.eval_dir}/workspace` : '';
  return [`REFINE ${refine}/${STAGE_REFINES}: the previous attempt at this stage FAILED: ${String(stageWhy(prev)).slice(0, 4000)}`,
    ws ? `Its code is in ${ws}/kernel_src/ and its stage_gate report in ${prev.exp_root}/gate.json. Start from that code: ` +
      'keep what passed, find and fix the cause of the failure, and run the stage unittest before you return.'
      : 'It left no workspace; author the stage again, and run the stage unittest before you return.',
    'Do not loosen any check, tolerance or case to make it pass.'].join('\n');
}

// One stage: an author attempt, then up to stage_refines refines that each start from the failed code.
async function authorWithRefines(layer, stage, attempt) {
  let x = null;
  for (let i = 0; i <= STAGE_REFINES; i++) {
    if (i) log(`[${layer.layer_kind}] stage ${stage.id}${attempt ? ` (split ${attempt})` : ''}: refine ${i}/${STAGE_REFINES} after: ${String(stageWhy(x)).slice(0, 300)}`);
    try {
      x = await authorStage(layer, stage, attempt, i, x);
    } catch (e) {
      x = { stage, r: null, ok: false, gate: null, err: String(e) };
    }
    x.tries = i + 1;
    x.attempt = attempt;
    if (x.ok) break;
    if (x.no_verdict) {
      log(`[${layer.layer_kind}] stage ${stage.id}: no verdict after ${GATE_LOCK_RETRIES + 1} gate run(s); not refined (its code was never judged).`);
      break;
    }
  }
  return x;
}

const stagesArg = (stages) => JSON.stringify({ stages: (stages || []).map(s => ({
  id: s.id, task_dir: s.task_dir, workspace: s.workspace, device_function: s.device_function || '',
  speedup: s.speedup })) });

// Fuse writes in a copy of the layer task (fuse_gate.py prepare), and only a passing full fuse_gate check
// installs the copy's kernel_src/ back into the layer task. The agent's own verdict never installs anything;
// a failing gate goes back to it fuse_gate_fixes times. ``resume`` (start_from=fuse): the prepared FUSE_DIR
// of an earlier run is gated first (no prepare, no first author turn; its stages are its prepare.json).
async function fuseInCopy(layer, contract, STAGES, resume) {
  const kind = layer.layer_kind;
  const task = layer.task_dir;
  const FUSE_DIR = `${EVAL_DIR}/fuse/${slug(kind)}`;
  const sArg = resume ? `${FUSE_DIR}/prepare.json` : stagesArg(STAGES);
  const prep = resume ? { ok: true, workspace: `${FUSE_DIR}/workspace`, resumed: true }
    : await runScript(`fuse_prepare runner for ${kind}`, `fuse_prepare:fuse:${kind}`, 'Fuse',
      `${FUSE_GATE} prepare --task ${shq(task)} --out ${shq(FUSE_DIR)} --force --stages ${shq(sArg)}`,
      `${FUSE_DIR}/prepare_run`, FUSE_PREP_SCHEMA);
  if (!prep || prep.ok !== true || !prep.workspace) {
    return { ok: false, reason: `fuse_gate prepare: ${problemsOf(prep, 'fuse_prepare').join('; ')}` };
  }
  const inputs = {
    ...SHARED, EVAL_DIR, LAYER_TASK_DIR: task, LAYER_KIND: kind, STAGES,
    STAGES_JSON: contract.stages_json || `${CONTRACT_DIR}/stages.json`, NUMERICS: contract.numerics || {},
    CU_PLAN: contract.cu_plan || {}, WIDTHS: contract.widths_feasible || layer.widths || WIDTHS,
    DEVICE_GFX: IDENTITY.gfx, PHYSICAL_CU_COUNT: IDENTITY.cus,
    PRIMITIVES: `${KNOW}/persistent_kernel_primitives.md`, MK_SKILLS: `${KNOW}/mk_skills/INDEX.md`,
    FUSE_DIR, FUSE_WORKSPACE: prep.workspace, PREPARE_JSON: `${FUSE_DIR}/prepare.json`,
    FUSE_GATE, GATE_PHASE: 'fuse',
  };
  let fuse = null; let gate = null; let gatePath = ''; let feedback = null;
  for (let i = 0; i <= FUSE_GATE_FIXES; i++) {
    const sfx = i ? `:fix${i}` : '';
    fuse = resume && i === 0
      ? { fused: true, correctness: 'pass', milestone: 'resumed', notes: 'start_from=fuse: the existing FUSE_DIR workspace' }
      : await agentT(
        roleAgent('fusion_engineer', 'fuse', feedback
          ? 'The gate failed: fix what GATE_FEEDBACK names in FUSE_WORKSPACE/kernel_src/, from your last commit, without loosening any check.'
          : 'Fuse the authored stages into one persistent monokernel in FUSE_WORKSPACE/kernel_src/.',
        feedback ? { ...inputs, GATE_FEEDBACK: feedback, PREVIOUS_GATE: gatePath } : inputs),
        { phase: 'Fuse', label: `fusion_engineer:fuse:${kind}${sfx}`, schema: FUSE_SCHEMA });
    if (!fuse || !fuse.fused || !says(fuse.correctness, 'pass')) {
      return { ok: false, fuse, gate, reason: fuse ? fuse.notes || fuse.correctness : 'fusion_engineer returned nothing' };
    }
    gatePath = `${FUSE_DIR}/gate${i ? '_r' + i : ''}.json`;
    const gp = gatePath;
    gate = await untilVerdict(`[${kind}] fuse_gate`, (k) => runScript(`fuse_gate checker for ${kind}`,
      `fuse_gate:fuse:${kind}${sfx}${k ? `:lock${k}` : ''}`, 'Fuse',
      `${FUSE_GATE} check --task ${shq(task)} --workspace ${shq(prep.workspace)} --stages ${shq(sArg)} ` +
        `--phase fuse --out ${shq(gp)}`,
      gp.replace(/\.json$/, k ? `_run_lock${k}` : '_run'), GATE_SCHEMA));
    if (gate && gate.ok === true) break;
    feedback = problemsOf(gate, 'fuse_gate');
    if (noVerdictOf(gate)) {
      log(`[${kind}] fuse: fuse_gate got NO VERDICT (GPU lock / IPC fault); not a fix round for fusion_engineer: ${feedback.join('; ').slice(0, 800)}`);
      break;
    }
    log(`[${kind}] fuse: fuse_gate FAILED: ${feedback.join('; ').slice(0, 1500)}`);
  }
  if (!gate || gate.ok !== true) {
    return { ok: false, fuse, gate, reason: `fuse_gate: ${(feedback || []).join('; ')}`,
      ...(noVerdictOf(gate) ? { no_verdict: true } : {}) };
  }
  const inst = await runScript(`fuse_install runner for ${kind}`, `fuse_install:fuse:${kind}`, 'Fuse',
    `${FUSE_GATE} install --task ${shq(task)} --workspace ${shq(prep.workspace)} --gate ${shq(gatePath)}`,
    `${FUSE_DIR}/install_run`, INSTALL_SCHEMA);
  if (!inst || inst.ok !== true) {
    return { ok: false, fuse, gate, reason: `fuse_gate install: ${problemsOf(inst, 'fuse_install').join('; ')}` };
  }
  return { ok: true, fuse, gate, gatePath, install: inst, stagesArg: sArg };
}

// route=direct (docs/direct_layer.md): fuse_gate.py prepare --direct (the layer task copy, every stage with a
// derived op template filled in as kernel_src/stage_<id>.py, TEMPLATE_FILLS) -> fusion_engineer PHASE=direct
// writes the whole layer kernel (D1 correct, D2 resources, D3 seed within DIRECT_MINUTES) -> fuse_gate check
// --phase direct (stage_probe leg; category-first feedback) -> direct_fixes fix rounds from the last commit ->
// install. A gate without a verdict runs again (untilVerdict) and costs no fix round.
const DIRECT_GATE_SCHEMA = obj({
  ok: { type: 'boolean' }, problems: arrStr, warnings: arrStr, speedup: { type: ['number', 'null'] },
  launches_per_layer: { type: ['number', 'null'] }, native_launches_per_layer: { type: ['number', 'null'] },
  category: { type: ['string', 'null'] }, feedback: arrStr,
  first_failure: { type: ['object', 'null'], additionalProperties: true },
  probe: { type: ['object', 'null'], additionalProperties: true },
  template_drift: { type: ['object', 'null'], additionalProperties: true },
  checks: { type: 'object', additionalProperties: true }, no_verdict: { type: 'boolean' }, notes: { type: 'string' },
  kernel_src_sha: { type: 'string' },
}, ['ok']);
const KEEP_SCHEMA = obj({ ok: { type: 'boolean' }, commit: { type: ['string', 'null'] }, kernel_src_sha: { type: 'string' },
  problems: arrStr, notes: { type: 'string' } }, ['ok']);
// A small Python program (argv: the workspace, MK_SCRIPTS): fuse_gate.py's own tree_sha of WS/kernel_src, i.e. what
// a gate of the workspace as it is now would record as kernel_src_sha. Reads only; no GPU, no lock.
const KERNEL_SHA_PY = [
  'import json,os,sys',
  'sys.path.insert(0,sys.argv[2])',
  'import fuse_gate',
  'print(json.dumps({"ok":True,"kernel_src_sha":fuse_gate.tree_sha(os.path.join(os.path.abspath(sys.argv[1]),"kernel_src")),"problems":[]}))',
].join('\n');
const KERNEL_SHA_SCHEMA = obj({ ok: { type: 'boolean' }, kernel_src_sha: { type: 'string' }, problems: arrStr,
  notes: { type: 'string' } }, ['ok']);
// direct_resume: the uncommitted changes of the resumed workspace (a git repo fuse_gate prepare made; kernel_src/ is
// inside it), read only: `git status --porcelain` of FUSE_WORKSPACE, as ["<XY> <path>", ...]. ok false when the
// workspace is not the top of its own git repo or git fails; then nothing is reported and the run is as before.
// Every git call of this script and of TIMEOUT_TREE_PY is `git --no-optional-locks` (git >= 2.15): a plain
// `git status` refreshes .git/index when it can (it takes .git/index.lock and rewrites the file), which is a write
// to the workspace and can make a `git add` / `git commit` running there at that moment fail on the lock.
// rev-parse, rev-list, log and a diff of two commits never touch the index; they take the option all the same.
// tests/test_layer_author_git_read_only.py runs both scripts on a real repo.
const RESUME_DIRTY_PY = [
  'import json,os,subprocess,sys',
  'ws=os.path.abspath(sys.argv[1])',
  'def git(*a):',
  '    return subprocess.run(["git","--no-optional-locks","-C",ws]+list(a),capture_output=True,text=True)',
  'out={"ok":False,"dirty":[],"problems":[]}',
  'try:',
  '    top=git("rev-parse","--show-toplevel")',
  '    st=git("status","--porcelain","--untracked-files=all")',
  '    if top.returncode or os.path.realpath(top.stdout.strip())!=os.path.realpath(ws):',
  '        out["problems"].append("not the top of a git repo: "+ws)',
  '    elif st.returncode:',
  '        out["problems"].append("git status failed: "+st.stderr.strip()[-300:])',
  '    else:',
  '        out["ok"]=True',
  '        out["dirty"]=[(l[:2].strip()+" "+l[3:]).strip() for l in st.stdout.splitlines() if l.strip()][:200]',
  'except Exception as e:',
  '    out["problems"].append(repr(e)[:300])',
  'print(json.dumps(out))',
].join('\n');
const RESUME_DIRTY_SCHEMA = obj({ ok: { type: 'boolean' }, dirty: arrStr, problems: arrStr, notes: { type: 'string' } }, ['ok']);
// The author did not return before the hung-agent guard stopped waiting (timedOut): what its workspace holds, read
// only (git rev-list / log / diff --quiet / status of FUSE_WORKSPACE; no gate, no GPU lock). commits = the commits
// after the first one (fuse_gate prepare's); kernel_changed = kernel_src/ of HEAD differs from prepare's. The author
// may still be running and editing that workspace (the guard only stops waiting), so nothing here gates it: the
// numbers go into the failure reason, which names direct_resume as the way to have that kernel gated. In a fix
// turn the commits may all be from turns a gate already judged: there the reason goes by kernel_src's hash now
// against the last gate's kernel_src_sha (changed / unchanged / not known), not by the number of commits.
const TIMEOUT_TREE_PY = [
  'import json,os,subprocess,sys',
  'ws=os.path.abspath(sys.argv[1])',
  'def git(*a):',
  '    return subprocess.run(["git","--no-optional-locks","-C",ws]+list(a),capture_output=True,text=True)',
  'out={"ok":False,"commits":0,"kernel_changed":False,"head":"","subject":"","dirty":[],"problems":[]}',
  'try:',
  '    top=git("rev-parse","--show-toplevel")',
  '    if top.returncode or os.path.realpath(top.stdout.strip())!=os.path.realpath(ws):',
  '        out["problems"].append("not the top of a git repo: "+ws)',
  '    else:',
  '        n=git("rev-list","--count","HEAD")',
  '        root=git("rev-list","--max-parents=0","HEAD")',
  '        head=git("log","-1","--format=%h %s")',
  '        st=git("status","--porcelain","--untracked-files=all")',
  '        if n.returncode or root.returncode or head.returncode or not root.stdout.split():',
  '            out["problems"].append("git failed: "+(n.stderr+root.stderr+head.stderr).strip()[-300:])',
  '        else:',
  '            out["ok"]=True',
  '            out["commits"]=max(0,int(n.stdout.strip())-1)',
  '            out["kernel_changed"]=git("diff","--quiet",root.stdout.split()[-1],"HEAD","--","kernel_src").returncode==1',
  '            out["head"],_,out["subject"]=head.stdout.strip().partition(" ")',
  '            out["subject"]=out["subject"][:120]',
  '            if not st.returncode:',
  '                out["dirty"]=[(l[:2].strip()+" "+l[3:]).strip() for l in st.stdout.splitlines() if l.strip()][:200]',
  'except Exception as e:',
  '    out["ok"]=False',
  '    out["problems"].append(repr(e)[:300])',
  'print(json.dumps(out))',
].join('\n');
const TIMEOUT_TREE_SCHEMA = obj({ ok: { type: 'boolean' }, commits: { type: 'number' }, kernel_changed: { type: 'boolean' },
  head: { type: 'string' }, subject: { type: 'string' }, dirty: arrStr, problems: arrStr, notes: { type: 'string' } }, ['ok']);
const speedOf = (g) => (g && g.speedup != null && Number.isFinite(Number(g.speedup)) ? Number(g.speedup) : null);

// direct speed refines (docs/direct_layer.md): `first` passed the direct gate below DIRECT_SPEED_TARGET. Each round
// the author speeds the kernel up from the best gated commit and the full direct gate re-checks it; a passing,
// faster kernel becomes the best (fuse_gate keep commits it), anything else is reverted to the best (keep
// --restore). Returns the best {gate, gatePath, fuse}, or {failed, reason} when the workspace could not be put
// back to a gated tree.
async function directSpeedRefines(kind, task, ws, fuseDir, inputs, gateArgs, first, summary) {
  const sp0 = speedOf(first.gate);
  const rec = { target: DIRECT_SPEED_TARGET, start_speedup: sp0, final_speedup: sp0, rounds: [], kept_round: 0 };
  summary.speed = rec;
  if (DIRECT_SPEED_REFINES === 0 || sp0 == null || sp0 >= DIRECT_SPEED_TARGET) return first;
  const keep = (sha, restore, tag) => runScript(`fuse_keep runner for ${kind}`, `fuse_keep:direct:${kind}:${tag}`, 'Direct',
    `${FUSE_GATE} keep --workspace ${shq(ws)} --sha ${shq(sha || '')}${restore ? ` --restore ${shq(restore)}` : ''}`,
    `${fuseDir}/speed/${tag}`, KEEP_SCHEMA);
  const k0 = await keep(first.gate.kernel_src_sha, '', 'keep0');
  if (!k0 || k0.ok !== true || !k0.commit) {
    rec.skipped = `fuse_gate keep: ${problemsOf(k0, 'fuse_keep').join('; ')}`.slice(0, 800);
    log(`[${kind}] direct: ${sp0.toFixed(4)}x is below ${DIRECT_SPEED_TARGET}x, but the gated kernel_src could not be kept ` +
      `(${rec.skipped}); no speed refines.`);
    return first;
  }
  let best = { ...first, commit: k0.commit, sha: first.gate.kernel_src_sha, speedup: sp0 };
  let last = '';
  for (let r = 1; r <= DIRECT_SPEED_REFINES && best.speedup < DIRECT_SPEED_TARGET; r++) {
    log(`[${kind}] direct speed refine ${r}/${DIRECT_SPEED_REFINES}: best ${best.speedup.toFixed(4)}x vs native, target ${DIRECT_SPEED_TARGET}x.`);
    const row = { round: r, ok: false, speedup: null, kept: false, category: null, gate: null };
    rec.rounds.push(row);
    const fz = await agentT(roleAgent('fusion_engineer', 'direct',
      `The layer kernel passed the gate below the speed target: speed round ${SPEED_ROUND_TXT(r)} ("Speed round" in PHASE=direct). ` +
      'Make it faster from your last commit in FUSE_WORKSPACE, keep every gate check passing, run the gate yourself and return.',
      { ...inputs, DIRECT_MINUTES: String(DIRECT_SPEED_MINUTES), SPEED_ROUND: SPEED_ROUND_TXT(r),
        SPEED_TARGET: String(DIRECT_SPEED_TARGET), BEST_SPEEDUP: best.speedup.toFixed(4), BEST_GATE: best.gatePath,
        ...(last ? { LAST_SPEED_ROUND: last } : {}) }),
      { phase: 'Direct', label: `fusion_engineer:direct:${kind}:speed${r}`, schema: FUSE_SCHEMA });
    const gp = `${fuseDir}/gate_speed${r}.json`;
    let g = null;
    if (fz && fz.fused && says(fz.correctness, 'pass')) {
      g = await untilVerdict(`[${kind}] direct speed ${r} fuse_gate`, (k) => runScript(`fuse_gate checker for ${kind}`,
        `fuse_gate:direct:${kind}:speed${r}${k ? `:lock${k}` : ''}`, 'Direct',
        `${FUSE_GATE} check --task ${shq(task)} --workspace ${shq(ws)} ${gateArgs} --out ${shq(gp)}`,
        gp.replace(/\.json$/, k ? `_run_lock${k}` : '_run'), DIRECT_GATE_SCHEMA));
      Object.assign(row, { gate: gp, ok: !!(g && g.ok === true), speedup: speedOf(g), category: (g && g.category) || null });
    } else {
      row.notes = `the author returned ${fz ? fz.notes || fz.correctness || 'fused false' : 'nothing'}`.slice(0, 500);
    }
    if (row.ok && row.speedup != null && row.speedup > best.speedup) {
      const k = await keep(g.kernel_src_sha, '', `keep${r}`);
      if (k && k.ok === true && k.commit) {
        best = { gate: g, gatePath: gp, fuse: fz, commit: k.commit, sha: g.kernel_src_sha, speedup: row.speedup };
        row.kept = true;
        rec.kept_round = r;
        last = `round ${r}: gate PASS at ${row.speedup.toFixed(4)}x, kept as the best (commit ${k.commit.slice(0, 12)}).`;
        log(`[${kind}] direct speed refine ${r}: ${row.speedup.toFixed(4)}x, kept.`);
        continue;
      }
      row.notes = `fuse_gate keep: ${problemsOf(k, 'fuse_keep').join('; ')}`.slice(0, 500);
    }
    const why = row.ok ? `gate PASS at ${row.speedup != null ? row.speedup.toFixed(4) + 'x' : 'speed n/a'}, not faster than the best`
      : g ? `gate FAILED (${row.category || 'no category'}): ${problemsOf(g, 'fuse_gate').concat(g.feedback || []).slice(0, 4).join('; ')}`
        : row.notes;
    const rs = await keep(best.sha, best.commit, `restore${r}`);
    if (!rs || rs.ok !== true) {
      rec.restore_failed = `round ${r}: fuse_gate keep --restore ${best.commit.slice(0, 12)}: ${problemsOf(rs, 'fuse_keep').join('; ')}`.slice(0, 800);
      log(`[${kind}] direct speed refine ${r}: ${why}; restoring the best kernel failed (${rec.restore_failed}).`);
      if (row.ok) {
        // the workspace still holds what this round's passing gate checked
        best = { gate: g, gatePath: gp, fuse: fz, commit: '', sha: g.kernel_src_sha, speedup: row.speedup };
        break;
      }
      rec.final_speedup = null;
      return { failed: true, reason: `direct speed refine: ${rec.restore_failed}` };
    }
    last = `round ${r}: ${why}; reverted to the best kernel (${best.speedup.toFixed(4)}x, commit ${best.commit.slice(0, 12)}).`.slice(0, 1500);
    log(`[${kind}] direct speed refine ${r}: ${why}; reverted to the best (${best.speedup.toFixed(4)}x).`);
  }
  rec.final_speedup = best.speedup;
  return best;
}
const SPEED_ROUND_TXT = (r) => `${r}/${DIRECT_SPEED_REFINES}`;

// mode=requalify (docs/requalify.md): `rq` is the run's requalify record. requalify.py seed overlays the old kernel on
// the prepared workspace (keeping prepare's mk_guard.json + mk_runtime/), the seed is gated before any author turn, a
// failing seed gets direct_fixes repair turns from the seed commit, a PASS with a guard refusal counts as a failure.
const RQ_SEED_SCHEMA = obj({ ok: { type: 'boolean' }, workspace: { type: 'string' }, seed_commit: { type: ['string', 'null'] },
  old_tree_sha: { type: ['string', 'null'] }, kept: arrStr, overlaid: arrStr, removed: arrStr, problems: arrStr,
  notes: { type: 'string' } }, ['ok']);
// gate.json guard.runtime (fuse_gate.guard_runtime): every admit decision the ranks recorded; admitted:false = the
// layer ran native there, so a PASS proves nothing about the kernel (engagement proof).
const guardRefusals = (g) => ((((g && g.guard) || {}).runtime) || []).filter(x => x && x.admitted === false);
// W6 (docs/requalify.md "Framework numerics"): a failing gate of a value-mismatch category (or a repair turn that
// names numerics) is classified by requalify.py classify (gate class + the turn's failure_class + its evidence). A
// changed framework numerics path is repaired in the KERNEL (follow the new native order / rounding, evidence =
// bit-exact comparison against captured native outputs), passes only through the unchanged gate, and when no round
// matches it the run ends requalify_failed with the recommendation RQ_REGENERATE. Budget (direct_fixes), tolerances,
// bands and cases are unchanged; other failure classes keep the flow above.
const RQ_VALUE_CATS = ['handoff_race', 'state_write', 'stage_numerics', 'error_accumulation'];
const RQ_REGENERATE = 'regenerate from scratch';
const RQ_CLASSIFY_SCHEMA = obj({ ok: { type: 'boolean' }, gate_class: { type: ['string', 'null'] },
  agent_class: { type: ['string', 'null'] }, failure_class: { type: ['string', 'null'] },
  recommendation: { type: ['string', 'null'] }, evidence: { type: ['object', 'null'], additionalProperties: true },
  reasons: arrStr, problems: arrStr, notes: { type: 'string' } }, ['ok']);
const rqNumerics = (fc) => fc === 'numerics' || fc === 'numerics_unproven' || fc === 'numerics_suspect';
async function rqClassify(kind, fuseDir, gatePath, gate, round, fuse, tag) {
  const ev = round > 0 ? `${fuseDir}/requalify_numerics/round${round}.json` : '';
  // the turn's class, normalised: any 'numerics ...' wording is the numerics claim (classify accepts the exact word)
  const ac0 = round > 0 && fuse && fuse.failure_class ? String(fuse.failure_class).trim() : '';
  const ac = ac0 && says(ac0, 'numerics') ? 'numerics' : ac0;
  const base = `${fuseDir}/requalify_numerics/classify_r${round}${tag ? '_' + tag : ''}`;
  const cl = await runScript(`requalify classify runner for ${kind}`, `requalify_classify:${kind}:r${round}${tag ? ':' + tag : ''}`, 'Direct',
    `python3 ${REQUALIFY_PY} classify --gate ${shq(gatePath)}${ev ? ` --evidence ${shq(ev)}` : ''}` +
      `${ac ? ` --agent-class ${shq(ac)}` : ''} --out ${shq(base + '.json')}`,
    `${base}_run`, RQ_CLASSIFY_SCHEMA);
  if (cl && cl.failure_class) return Object.assign({ round, path: `${base}.json`, evidence_path: ev || null }, cl);
  // the classifier returned nothing: the gate's own category only (error_accumulation names numerics by itself)
  const cat = (gate && gate.category) || null;
  const fc = cat === 'error_accumulation' ? 'numerics' : (RQ_VALUE_CATS.includes(cat) ? 'numerics_suspect' : null);
  return { ok: false, round, path: null, evidence_path: ev || null, gate_class: fc, agent_class: ac || null, failure_class: fc,
    recommendation: fc === 'numerics' ? RQ_REGENERATE : null, evidence: null, source: 'fallback',
    reasons: [`requalify.py classify returned nothing; from the gate category ${cat || 'none'} only`], problems: problemsOf(cl, 'requalify_classify') };
}
const rqNumericsNote = (cl) => `REQUALIFY numerics (requalify.py classify round ${cl.round}: failure_class ${cl.failure_class}, ` +
  `gate class ${cl.gate_class || 'none'}${cl.agent_class ? `, your class ${cl.agent_class}` : ''}): ` +
  (cl.failure_class === 'numerics_suspect'
    ? 'a value mismatch of a kernel that builds, runs and is admitted. If the cause is a changed framework numerics path: '
    : cl.failure_class === 'numerics_unproven'
    ? `your numerics claim has no valid evidence (${(((cl.evidence || {}).problems) || []).slice(0, 4).join('; ') || 'no evidence file'}). `
    : 'the framework numerics path changed. ') +
  'the repair is the KERNEL: read the new native code (REQUALIFY.framework_src, the libraries installed in this image), ' +
  'reproduce what native does now bit-exactly against the captured native outputs, change the kernel to follow that ' +
  'order / rounding and write the evidence to NUMERICS_EVIDENCE (roles/fusion_engineer.md "Framework numerics changed"). ' +
  'Only the unchanged gate decides; never a tolerance, band, case or check.';
async function directInCopy(layer, contract, rq) {
  const kind = layer.layer_kind;
  const task = layer.task_dir;
  const FUSE_DIR = `${EVAL_DIR}/direct/${slug(kind)}`;
  const summary = { fuse_dir: FUSE_DIR, fix_rounds: 0, gates: [], categories: [], template_fills: null,
    template_drift: null, probe: null, agent: null };
  // direct_resume: gate the workspace an earlier run left in FUSE_DIR (no prepare, no first author turn)
  const prep = DIRECT_RESUME ? { ok: true, workspace: `${FUSE_DIR}/workspace`, template_fills: [], resumed: true }
    : await runScript(`fuse_prepare runner for ${kind}`, `fuse_prepare:direct:${kind}`, 'Direct',
      `${FUSE_GATE} prepare --task ${shq(task)} --out ${shq(FUSE_DIR)} --force --direct --contract ${shq(CONTRACT_DIR)} ` +
        `--stage-root ${shq(STAGE_ROOT)}`,
      `${FUSE_DIR}/prepare_run`, FUSE_PREP_SCHEMA);
  summary.resumed = !!DIRECT_RESUME;
  if (!prep || prep.ok !== true || !prep.workspace) {
    return { ok: false, summary, ...(REQUALIFY ? { rqCategory: 'prepare' } : {}),
      reason: `fuse_gate prepare --direct: ${problemsOf(prep, 'fuse_prepare').join('; ')}` };
  }
  // direct_resume gates the workspace files AS THEY ARE, also changes an interrupted run never committed (e.g. an
  // author stopped by its timeout mid-edit: a half-made change, a debug torch.save). They are the author's work and
  // are neither dropped nor stashed here; they are named in the log, in summary.resume_dirty and, when the first
  // gate fails, in the first fix turn's GATE_FEEDBACK, so that failure is not read as the committed kernel's.
  let resumeDirty = [];
  if (DIRECT_RESUME) {
    const st = await runScript(`resumed workspace status reader for ${kind}`, `resume_tree:direct:${kind}`, 'Direct',
      `python3 -c ${shq(RESUME_DIRTY_PY)} ${shq(prep.workspace)}`, `${FUSE_DIR}/resume_tree_run`, RESUME_DIRTY_SCHEMA);
    resumeDirty = st && st.ok === true && Array.isArray(st.dirty)
      ? st.dirty.filter(x => typeof x === 'string' && x.trim()).slice(0, 50) : [];
    if (resumeDirty.length) {
      summary.resume_dirty = resumeDirty;
      log(`[${kind}] direct_resume: ${prep.workspace} has ${resumeDirty.length} uncommitted change(s) an earlier run left ` +
        `(git status: ${resumeDirty.join(', ').slice(0, 1200)}). They are gated as they are (nothing is reverted or stashed); ` +
        `a failure of the first gate may come from them, not from the last commit.`);
    }
  }
  const resumeDirtyNote = () => `direct_resume: when this run started, FUSE_WORKSPACE already had uncommitted changes ` +
    `(git status: ${resumeDirty.slice(0, 20).join(', ')}${resumeDirty.length > 20 ? `, ... ${resumeDirty.length} in all` : ''}). ` +
    `An earlier run that was interrupted left them and the gate above ran on them; they may be half-made (e.g. a debug ` +
    `torch.save). Look at them first (git status, git diff): keep and finish what is useful, or go back to the last ` +
    `commit (git checkout -- <file>, git stash).`;
  let seed = null;
  if (REQUALIFY) {
    seed = await runScript(`requalify seed runner for ${kind}`, `requalify_seed:${kind}`, 'Direct',
      `python3 ${REQUALIFY_PY} seed --new-task ${shq(task)} --old-kernel-src ${shq(OLD_KERNEL_SRC)} --workspace ${shq(prep.workspace)}`,
      `${FUSE_DIR}/requalify_seed_run`, RQ_SEED_SCHEMA);
    rq.seed = seed ? { ok: seed.ok === true, seed_commit: seed.seed_commit || null, old_tree_sha: seed.old_tree_sha || null,
      kept: seed.kept || [], overlaid: seed.overlaid || [], removed: seed.removed || [],
      kv_layout: seed.kv_layout || null, warnings: seed.warnings || [],
      guard_warnings: seed.guard_warnings || [], problems: seed.problems || [] } : null;
    rq.kernel_src_sha_old = seed && seed.old_tree_sha ? seed.old_tree_sha : null;
    rq.gates = summary.gates;
    if (!seed || seed.ok !== true || !seed.seed_commit) {
      return { ok: false, summary, rqCategory: 'seed', reason: `requalify.py seed: ${problemsOf(seed, 'requalify_seed').join('; ')}` };
    }
    log(`[${kind}] requalify: the old kernel (tree ${String(seed.old_tree_sha).slice(0, 12)}) seeded ${prep.workspace} ` +
      `(commit ${String(seed.seed_commit).slice(0, 12)}); gating it before any author turn.`);
  }
  const fills = prep.template_fills || [];
  summary.template_fills = { filled: fills.filter(x => x && x.ok).map(x => x.stage),
    not_filled: fills.filter(x => x && !x.ok).map(x => x.stage) };
  const gateArgs = `--phase direct --contract ${shq(CONTRACT_DIR)} --probe-steps ${PROBE_STEPS} --probe-repeats ${PROBE_REPEATS}`;
  const inputs = {
    ...SHARED, EVAL_DIR, LAYER_TASK_DIR: task, LAYER_KIND: kind,
    STAGES_JSON: contract.stages_json || `${CONTRACT_DIR}/stages.json`, NUMERICS: contract.numerics || {},
    CU_PLAN: contract.cu_plan || {}, WIDTHS: contract.widths_feasible || layer.widths || WIDTHS,
    DEVICE_GFX: IDENTITY.gfx, PHYSICAL_CU_COUNT: IDENTITY.cus,
    PRIMITIVES: `${KNOW}/persistent_kernel_primitives.md`, MK_SKILLS: `${KNOW}/mk_skills/INDEX.md`,
    STAGE_TIMELINE: `${KNOW}/mk_skills/stage_timeline.md`,
    CONTRACT_DIR, REF_STAGES: `${CONTRACT_DIR}/ref_stages.py`, NATIVE_SOURCES: `${CONTRACT_DIR}/native_sources.json`,
    STAGE_TASKS: STAGE_ROOT, TEMPLATE_FILLS: `${FUSE_DIR}/template_fills.json`,
    REFERENCE_FILTER: `${MK_SCRIPTS}/reference_filter.py`,
    MODEL_CONFIG: info.model_path ? `${String(info.model_path).replace(/\/+$/, '')}/config.json` : '',
    ISA_RESOURCES: `${MK_SCRIPTS}/isa_resources.py`,
    ...(FRAMEWORK !== 'vllm' ? { BACKEND_TABLES: `${KNOW}/backends/${FRAMEWORK}` } : {}),
    PROBE: `${GPU_ENV} python3 ${MK_SCRIPTS}/stage_probe.py`, PROBE_STEPS: String(PROBE_STEPS), PROBE_REPEATS: String(PROBE_REPEATS),
    DIRECT_MINUTES: String(DIRECT_MINUTES),
    FUSE_DIR, FUSE_WORKSPACE: prep.workspace, PREPARE_JSON: `${FUSE_DIR}/prepare.json`,
    FUSE_GATE, GATE_PHASE: 'direct', GATE_ARGS: gateArgs,
    ...(REQUALIFY ? {
      REQUALIFY: { old_kernel_src: OLD_KERNEL_SRC, old_task_dir: OLD_TASK_DIR, old_contract: OLD_CONTRACT,
        seed_commit: seed.seed_commit, old_tree_sha: seed.old_tree_sha, precheck: rq.precheck_path,
        verdict: (rq.precheck || {}).verdict || null, weight_renames: (rq.precheck || {}).renames || {},
        layout_diffs: (rq.precheck || {}).layout_diffs || [],
        // the old kernel's mk_kv_layout.json vs prepare's (kept: the Contract's layout, mk_guard.json's record)
        kv_layout_diffs: ((seed.kv_layout || {}).diffs) || [], seed_warnings: seed.warnings || [],
        // W6: the new native source to follow when the failure left is changed framework numerics
        framework_src: FRAMEWORK_SRC || null, numerics_evidence_dir: `${FUSE_DIR}/requalify_numerics` },
      REQUALIFY_PRECHECK: rq.precheck_path,
    } : {}),
  };
  let fuse = null; let gate = null; let gatePath = ''; let feedback = null;
  let lastCl = null;   // W6: the classification of the last failing gate (value-mismatch categories only)
  let contractProblem = false;   // the last gate said category contract and the fix turn left kernel_src as gated
  if (REQUALIFY) summary.numerics = [];
  const rqRound = (i) => (REQUALIFY && i > 0 ? {
    NUMERICS_EVIDENCE: `${FUSE_DIR}/requalify_numerics/round${i}.json`,
    ...(i > 1 ? { PREVIOUS_NUMERICS_EVIDENCE: `${FUSE_DIR}/requalify_numerics/round${i - 1}.json` } : {}),
    ...(lastCl ? { REQUALIFY_FAILURE_CLASS: { failure_class: lastCl.failure_class, gate_class: lastCl.gate_class,
      reasons: (lastCl.reasons || []).slice(0, 6), classify: lastCl.path } } : {}),
  } : {});
  const numRec = (cl) => ({ round: cl.round, gate_class: cl.gate_class || null, agent_class: cl.agent_class || null,
    failure_class: cl.failure_class || null, evidence: cl.evidence_path || null,
    evidence_ok: !!(cl.evidence && cl.evidence.ok), verdict: (cl.evidence && cl.evidence.verdict) || null,
    classify: cl.path || null, ...(cl.source ? { source: cl.source } : {}) });
  for (let i = 0; i <= DIRECT_FIXES; i++) {
    const sfx = i ? `:fix${i}` : '';
    summary.fix_rounds = i;
    fuse = REQUALIFY && i === 0
      ? { fused: true, correctness: 'pass', milestone: 'requalify_seed', notes: 'mode=requalify: the old kernel as seeded' }
      : DIRECT_RESUME && i === 0
      ? { fused: true, correctness: 'pass', milestone: 'resumed', notes: 'direct_resume: the existing FUSE_DIR workspace' }
      : await agentT(
      roleAgent('fusion_engineer', 'direct', feedback
        ? (REQUALIFY
          ? 'REQUALIFY: the old kernel seeded in FUSE_WORKSPACE (or your last repair of it) failed the gate on the refrozen task: ' +
            'repair it from your last commit (the seed commit on the first fix turn), fixing what GATE_FEEDBACK names first ' +
            '(its category, then its first failing stage); start from REQUALIFY (precheck: weight renames, layout diffs). ' +
            'Do not rewrite it from scratch unless the category says the old design cannot pass. When the failure left is a ' +
            'changed framework numerics path (REQUALIFY_FAILURE_CLASS; roles/fusion_engineer.md "Framework numerics changed"), ' +
            'the repair is the KERNEL: follow the new native order / rounding, with the evidence in NUMERICS_EVIDENCE; ' +
            'a diagnosis alone is not a repair.'
          : 'The gate failed: fix the failure GATE_FEEDBACK names first (its category, then its first failing stage), from your last commit in FUSE_WORKSPACE.')
        : 'Write the whole layer as one persistent kernel in FUSE_WORKSPACE/kernel_src/ (route=direct): one stage_<id> device function per stage, milestones D1 -> D2 -> D3.',
      feedback ? { ...inputs, GATE_FEEDBACK: feedback, PREVIOUS_GATE: gatePath, ...rqRound(i) } : inputs),
      { phase: 'Direct', label: `fusion_engineer:direct:${kind}${sfx}`, schema: FUSE_SCHEMA });
    summary.agent = fuse ? { fused: !!fuse.fused, milestone: fuse.milestone || '', correctness: fuse.correctness || '',
      speedup: fuse.speedup != null ? fuse.speedup : null, notes: String(fuse.notes || '').slice(0, 2000) } : null;
    // W6 (fix after the first d_r1-copy run): a repair turn that returns fused:false naming numerics is judged on an
    // OFFICIAL gate of the kernel AS REPAIRED (its last commit in FUSE_WORKSPACE), never on the gate before the turn --
    // that gate saw the unrepaired kernel (e.g. category compile on the seed), so its class would hide the numerics
    // failure the turn reports. The gate below runs as for a fused:true turn; a PASS is a PASS (only through the
    // unchanged gate); a value-mismatch failure is classified with this round's evidence + the turn's class, and while
    // rounds remain the next turn repairs the kernel (direct_fixes unchanged), else the run ends requalify_failed with
    // the recommendation when the class is numerics.
    const rqClaim = !!(REQUALIFY && fuse && (!fuse.fused || !says(fuse.correctness, 'pass')) &&
      says(fuse.failure_class, 'numerics') && gate);
    if (rqClaim) {
      log(`[${kind}] requalify: repair turn ${i} returned fused:false naming numerics: gating the repaired kernel ` +
        `(official gate) before classifying.`);
    }
    if (!rqClaim && (!fuse || !fuse.fused || !says(fuse.correctness, 'pass'))) {
      // The author did not return and the hung-agent guard stopped waiting: its commits in FUSE_WORKSPACE are not
      // gated here (it may still be running and editing that workspace; a gate of files that change under it proves
      // nothing). The run fails as before; the reason and summary.author_timeout say what the workspace holds and
      // that direct_resume gates it. Not in mode=requalify (it has no direct_resume).
      let timeoutNote = '';
      const authorLabel = `fusion_engineer:direct:${kind}${sfx}`;
      if (!fuse && !REQUALIFY && timedOut.has(authorLabel)) {
        const mins = Math.round(AGENT_TIMEOUT_MS / 60000);
        const tt = await runScript(`timed-out author workspace reader for ${kind}`, `timeout_tree:direct:${kind}${sfx}`, 'Direct',
          `python3 -c ${shq(TIMEOUT_TREE_PY)} ${shq(prep.workspace)}`, `${FUSE_DIR}/timeout_tree${i ? '_r' + i : ''}_run`, TIMEOUT_TREE_SCHEMA);
        const read = !!(tt && tt.ok === true);
        const commits = read && Number.isFinite(Number(tt.commits)) ? Number(tt.commits) : null;
        const dirty = read && Array.isArray(tt.dirty) ? tt.dirty.filter(x => typeof x === 'string' && x.trim()).slice(0, 50) : [];
        const has = read && commits > 0 && tt.kernel_changed === true;
        summary.author_timeout = { round: i, minutes: mins, workspace: prep.workspace, commits,
          kernel_changed: read ? tt.kernel_changed === true : null, head: read ? String(tt.head || '') : '', dirty, resumable: has };
        const resume = `a new run with direct_resume: true gates that workspace as it is (docs/direct_layer.md), ` +
          `once this run and the author it stopped waiting for have ended`;
        const holds = read
          ? `${commits} commit(s) after prepare${commits ? ` (last: ${tt.head} ${String(tt.subject || '').slice(0, 120)})` : ''}` +
            `${dirty.length ? ` and ${dirty.length} uncommitted change(s)` : ''}`
          : '';
        if (i === 0) {
          timeoutNote = ` (the author did not return within ${mins} min (agent_timeout_ms) and the run stopped waiting; ` +
            `nothing it wrote was gated. ` + (has
            ? `FUSE_WORKSPACE ${prep.workspace} holds ${holds}: ${resume})`
            : read
            ? `FUSE_WORKSPACE ${prep.workspace} has ${commits ? 'no kernel_src change' : 'no commit'} after prepare` +
              `${dirty.length ? `, only ${dirty.length} uncommitted change(s)` : ''}: no committed kernel to gate)`
            : `what FUSE_WORKSPACE ${prep.workspace} holds could not be read (git -C <it> log shows the author's commits); ` +
              `if it has any, ${resume})`);
        } else {
          // A fix turn: the commits in the workspace may all be ones earlier gates judged and failed, so their
          // number says nothing about this turn. What a direct_resume run would gate is kernel_src as it stands
          // (committed or not); the last gate recorded the tree it judged (kernel_src_sha), so the same hash of
          // the tree now (KERNEL_SHA_PY, as for a contract-category gate) says whether there is anything it has
          // not judged. No hash on either side: not known, and the reason does not say either way.
          const gated = gate && gate.kernel_src_sha ? String(gate.kernel_src_sha) : '';
          const now = gated ? await runScript(`kernel_src hash reader for ${kind} (timed-out fix turn)`,
            `fuse_tree:direct:${kind}${sfx}:timeout`, 'Direct',
            `python3 -c ${shq(KERNEL_SHA_PY)} ${shq(prep.workspace)} ${shq(MK_SCRIPTS)}`,
            `${FUSE_DIR}/timeout_sha_r${i}_run`, KERNEL_SHA_SCHEMA) : null;
          const sha = now && now.ok === true && now.kernel_src_sha ? String(now.kernel_src_sha) : '';
          const changed = gated && sha ? sha !== gated : null;
          Object.assign(summary.author_timeout, { last_gate: gatePath, changed_since_gate: changed, resumable: changed });
          const cat = gate && gate.category ? `, category ${gate.category}` : '';
          timeoutNote = ` (the author did not return within ${mins} min (agent_timeout_ms) in fix turn ${i} and the run stopped ` +
            `waiting; the last gate (${gatePath}${cat}) judged the kernel as it was before this turn and failed, and nothing was ` +
            `gated after it. ` + (changed === true
            ? `kernel_src in FUSE_WORKSPACE ${prep.workspace} is no longer the tree that gate judged (kernel_src_sha ` +
              `${sha.slice(0, 12)}, gated ${gated.slice(0, 12)}${holds ? `; the workspace holds ${holds}` : ''}): ${resume})`
            : changed === false
            ? `kernel_src in FUSE_WORKSPACE ${prep.workspace} is still the tree that gate judged (kernel_src_sha ` +
              `${gated.slice(0, 12)}${holds ? `; the workspace holds ${holds}, none of which changes it` : ''}): this turn left ` +
              `no kernel that has not been gated, and a direct_resume run would gate the same kernel again)`
            : `whether kernel_src in FUSE_WORKSPACE ${prep.workspace} changed after that gate could not be read` +
              `${holds ? ` (the workspace holds ${holds}; they may all be from turns whose kernel a gate already judged)` : ''}: ` +
              `if it did, ${resume})`);
        }
        log(`[${kind}] direct: fusion_engineer${sfx} timed out${timeoutNote}`);
      }
      // no gate this round; a fallback (direct_fallback=stages) uses the stages the previous round's gate named
      return { ok: false, summary, fuse, gate, ...(gate ? { workspace: prep.workspace, fuseDir: FUSE_DIR } : {}),
        // mode=requalify: the run ends on the repair turn, not on the gate before it (kept as last_gate_category);
        // the last gate's numerics classification still applies (a turn that gives up after a numerics-classified
        // gate ends with the recommendation when that class is numerics)
        ...(REQUALIFY ? { rqCategory: 'agent', lastGateCategory: (gate && gate.category) || null,
          ...(lastCl ? { numerics: lastCl } : {}) } : {}),
        reason: `fusion_engineer PHASE=direct: ${fuse ? fuse.notes || fuse.correctness || 'fused false' : 'returned nothing'}${timeoutNote}` };
    }
    // Category contract = a stage reference raised on probed data. The fix turn above still ran: a kernel-side cause
    // (e.g. an exported port of the wrong shape) is repaired there, and for a Contract defect its notes say what to
    // change in the Contract. When that turn left kernel_src exactly as the failing gate saw it (same
    // kernel_src_sha), gating it again gives the same verdict: the run ends here with that gate, its feedback and
    // the turn's notes, and no fix round is left to burn on it. Not in mode=requalify (its fix turns repair the old
    // kernel and every repair is judged on an official gate). A hash that cannot be read is not "unchanged": the
    // gate runs as before.
    if (!REQUALIFY && i > 0 && gate && gate.category === 'contract' && gate.kernel_src_sha) {
      const now = await runScript(`kernel_src hash reader for ${kind}`, `fuse_tree:direct:${kind}${sfx}`, 'Direct',
        `python3 -c ${shq(KERNEL_SHA_PY)} ${shq(prep.workspace)} ${shq(MK_SCRIPTS)}`,
        `${FUSE_DIR}/tree_r${i}_run`, KERNEL_SHA_SCHEMA);
      if (now && now.ok === true && now.kernel_src_sha && now.kernel_src_sha === gate.kernel_src_sha) {
        contractProblem = true;
        summary.contract_problem = true;
        log(`[${kind}] direct: the last gate (${gatePath}) failed with category contract and fix turn ${i} left kernel_src ` +
          `unchanged (kernel_src_sha ${String(gate.kernel_src_sha).slice(0, 12)}): not gated again. The Contract needs the ` +
          `repair: ${String(fuse.notes || '').slice(0, 800)}`);
        break;
      }
    }
    gatePath = `${FUSE_DIR}/gate${i ? '_r' + i : ''}.json`;
    const gp = gatePath;
    gate = await untilVerdict(`[${kind}] direct fuse_gate`, (k) => runScript(`fuse_gate checker for ${kind}`,
      `fuse_gate:direct:${kind}${sfx}${k ? `:lock${k}` : ''}`, 'Direct',
      `${FUSE_GATE} check --task ${shq(task)} --workspace ${shq(prep.workspace)} ${gateArgs} --out ${shq(gp)}`,
      gp.replace(/\.json$/, k ? `_run_lock${k}` : '_run'), DIRECT_GATE_SCHEMA));
    const refused = REQUALIFY && gate && gate.ok === true ? guardRefusals(gate) : [];
    if (refused.length) {
      const where = refused.slice(0, 4).map(x => `${x.leg || '?'} rank ${x.rank != null ? x.rank : '?'}: ${(x.problems || []).join('; ') || 'refused'}`);
      const msg = `guard_refused: the gate passed but mk_runtime.guard refused ${refused.length} call(s) (guard.runtime admitted:false; ` +
        `the layer ran native there, so the PASS proves nothing about the kernel): ${where.join(' | ')}`;
      log(`[${kind}] requalify: ${msg.slice(0, 800)}`);
      gate = Object.assign({}, gate, { ok: false, category: 'guard_refused', guard_refused: refused.length,
        feedback: [msg].concat(gate.feedback || []), problems: [msg].concat(gate.problems || []) });
    }
    lastCl = null;
    if (REQUALIFY && gate && gate.ok !== true && !noVerdictOf(gate) && (RQ_VALUE_CATS.includes(gate.category) || rqClaim)) {
      lastCl = await rqClassify(kind, FUSE_DIR, gp, gate, i, fuse, rqClaim ? 'agent' : '');
      summary.numerics.push(numRec(lastCl));
    }
    summary.gates.push({ path: gp, ok: !!(gate && gate.ok === true), category: (gate && gate.category) || null,
      first_failure: (gate && gate.first_failure) || null, no_verdict: noVerdictOf(gate),
      ...(lastCl ? { failure_class: lastCl.failure_class || null } : {}),
      ...(REQUALIFY ? { kernel_src_sha: (gate && gate.kernel_src_sha) || null, guard_refused: refused.length,
        // admit decisions recorded at all (0: the adapter never called guard.admit, no engagement proof either way)
        guard_decisions: ((((gate && gate.guard) || {}).runtime) || []).length } : {}) });
    if (gate && gate.category) summary.categories.push(gate.category);
    summary.probe = gate && gate.probe ? gate.probe : summary.probe;
    summary.template_drift = gate && gate.template_drift ? gate.template_drift : summary.template_drift;
    if (gate && gate.ok === true) break;
    const fb = gate && (gate.feedback || []).length ? gate.feedback.slice() : [];
    feedback = fb.concat(problemsOf(gate, 'fuse_gate').filter(p => fb.indexOf(p) < 0));
    // a proven / claimed numerics class leads the feedback; numerics_suspect (a value mismatch with no claim: a race
    // or kernel bug is as likely) follows the gate's own feedback, so its category stays first
    if (lastCl && rqNumerics(lastCl.failure_class)) {
      feedback = lastCl.failure_class === 'numerics_suspect' ? feedback.concat([rqNumericsNote(lastCl)])
        : [rqNumericsNote(lastCl)].concat(feedback);
    }
    if (rqClaim) {       // W6: what the repair turn itself reported (its gate above is the official one)
      feedback = feedback.concat([`repair turn ${i} returned fused:false naming numerics ` +
        `(${String(fuse.notes || fuse.correctness || '').slice(0, 600)})`]);
    }
    // the resumed workspace's first gate ran on uncommitted changes: the first fix turn is told so
    if (i === 0 && resumeDirty.length) feedback = feedback.concat([resumeDirtyNote()]);
    if (noVerdictOf(gate)) {
      log(`[${kind}] direct: fuse_gate got NO VERDICT (GPU lock / IPC fault); not a fix round: ${feedback.join('; ').slice(0, 800)}`);
      break;
    }
    log(`[${kind}] direct: fuse_gate FAILED (${(gate && gate.category) || 'no category'}): ${feedback.join('; ').slice(0, 1500)}`);
  }
  if (!gate || gate.ok !== true) {
    return { ok: false, summary, fuse, gate, workspace: prep.workspace, fuseDir: FUSE_DIR,
      ...(lastCl ? { numerics: lastCl } : {}),
      // the fix turn's notes: what it found about the Contract (the reason keeps the gate's own feedback)
      ...(contractProblem ? { contract_problem: true, contract_notes: String((fuse && fuse.notes) || '').slice(0, 4000) } : {}),
      reason: `fuse_gate --phase direct: ${(feedback || []).join('; ')}`, ...(noVerdictOf(gate) ? { no_verdict: true } : {}) };
  }
  // mode=requalify: no speed refines (the requalified kernel is the old one, or its repair)
  const sp = REQUALIFY ? { gate, gatePath, fuse }
    : await directSpeedRefines(kind, task, prep.workspace, FUSE_DIR, inputs, gateArgs, { gate, gatePath, fuse }, summary);
  if (sp.failed) return { ok: false, summary, fuse, gate, reason: sp.reason };
  ({ gate, gatePath, fuse } = sp);
  const inst = await runScript(`fuse_install runner for ${kind}`, `fuse_install:direct:${kind}`, 'Direct',
    `${FUSE_GATE} install --task ${shq(task)} --workspace ${shq(prep.workspace)} --gate ${shq(gatePath)}`,
    `${FUSE_DIR}/install_run`, INSTALL_SCHEMA);
  if (!inst || inst.ok !== true) {
    return { ok: false, summary, fuse, gate, reason: `fuse_gate install: ${problemsOf(inst, 'fuse_install').join('; ')}` };
  }
  return { ok: true, summary, fuse, gate, gatePath, install: inst };
}

// direct_fallback=stages (hybrid, docs/direct_layer.md): the stages the failing direct gate names (its first
// failure, every stage whose probe local check failed) go to StageAuthor; every other stage_<id> of the layer
// kernel is extracted into a stage workspace (fuse_gate.py extract) and kept as authored once its own stage_gate
// passes (else it is authored too). Then the route=stages path continues: Fuse.
const EXTRACT_SCHEMA = obj({ ok: { type: 'boolean' }, stages: arrObj, extracted: arrStr, not_extracted: arrStr,
  problems: arrStr, notes: { type: 'string' } }, ['ok']);
async function directFallback(layer, contract, dz) {
  const kind = layer.layer_kind;
  const g = dz.gate || {};
  const named = new Set();
  if (g.first_failure && g.first_failure.stage) named.add(g.first_failure.stage);
  Object.entries(((g.probe || {}).stages) || {}).forEach(([sid, v]) => { if (v && v.local && v.local.ok === false) named.add(sid); });
  const ids = contract.stages.map(s => s.id);
  const failing = ids.filter(id => named.has(id));
  const summary = { failing, category: g.category || null, extracted: [], reused: [], authored: [] };
  if (!failing.length) {
    return { ok: false, summary, reason: `the direct gate names no failing stage (category ${g.category || 'none'}): ` +
      'nothing to hand to StageAuthor' };
  }
  const keep = ids.filter(id => !named.has(id));
  const only = new Set(failing);
  const reuse = new Map();
  const ex = keep.length ? await runScript(`fuse_extract runner for ${kind}`, `fuse_extract:direct:${kind}`, 'Direct',
    `${FUSE_GATE} extract --workspace ${shq(dz.workspace)} --contract ${shq(CONTRACT_DIR)} ` +
      `--stage-root ${shq(STAGE_ROOT)} --out ${shq(`${dz.fuseDir}/extract`)} --ids ${shq(keep.join(','))}`,
    `${dz.fuseDir}/extract_run`, EXTRACT_SCHEMA) : { ok: true, stages: [] };
  const rows = (ex && ex.stages) || [];
  for (const id of keep) {
    const stage = contract.stages.find(s => s.id === id);
    const row = rows.find(r => r && r.id === id);
    if (!row || !row.ok || !row.workspace) { only.add(id); continue; }
    summary.extracted.push(id);
    const dir = String(row.workspace).replace(/\/workspace\/?$/, '');
    const gp = `${dir}/gate.json`;
    const gate = await untilVerdict(`[${kind}] reused stage ${id}`, (k) => agentT(
      `You are the stage_gate checker for stage ${id} of ${kind} (extracted from the route=direct layer kernel).
${runOnce(`${GPU_ENV} python3 ${MK_SCRIPTS}/stage_gate.py check ` +
        `--task ${shq(stage.task_dir)} --workspace ${shq(row.workspace)} --out ${shq(gp)}`,
      `${dir}/gate_run${k ? `_lock${k}` : ''}`, { ok: false, problems: [], notes: '' })}`,
      { phase: 'Direct', label: `stage_gate:${slug(kind)}:${slug(id)}:reuse${k ? `:lock${k}` : ''}`, schema: GATE_SCHEMA }));
    if (gate && gate.ok === true) {
      reuse.set(id, { ok: true, stage, r: { eval_dir: dir, final_patch: '', validation_status: 'reused_from_direct' },
        gate, tries: 0, reused: true });
      summary.reused.push(id);
    } else {
      only.add(id);
      log(`[${kind}] hybrid: extracted stage ${id} fails its stage_gate (${problemsOf(gate, 'stage_gate').join('; ').slice(0, 400)}); it goes to StageAuthor too.`);
    }
  }
  summary.authored = ids.filter(id => only.has(id));
  log(`[${kind}] hybrid fallback: StageAuthor for ${summary.authored.join(', ')}; reused from the layer kernel: ${summary.reused.join(', ') || 'none'}.`);
  return { ok: true, summary, reuse, only };
}

// ===========================================================================
// The layer: Contract -> stages | direct -> Fuse -> Optimize -> walkback -> handback
// ===========================================================================
async function runLayer(layer) {
  const kind = layer.layer_kind;
  // start_from=optimize: the kernel_src installed in the task (an earlier Fuse) is the seed; nothing before it runs.
  if (START_FROM === 'optimize') {
    // The seed's gate dir (its install.json) and walkback's L0 rows are what a fresh run of ROUTE would have.
    const seedDir = `${EVAL_DIR}/${ROUTE === 'direct' ? 'direct' : 'fuse'}/${slug(kind)}`;
    const out = { layer_kind: kind, task_dir: layer.task_dir, eval_dir: EVAL_DIR, status: 'running', route: ROUTE,
      fuse: { seed_speedup: null, resumed: true, seed_dir: seedDir, notes: 'start_from=optimize: the installed kernel_src is the seed' } };
    return afterSeed(layer, out, ROUTE === 'direct' ? stagesArg([]) : `${seedDir}/prepare.json`);
  }
  if (REQUALIFY) return requalifyLayer(layer);
  phase('Contract');
  const out = await (REUSES_CONTRACT ? resumeContract(layer) : contractLayer(layer));
  if (out.status !== 'contracted') return out;
  const contract = out._contract;
  delete out._contract;
  out.status = 'running';
  out.route = ROUTE;

  // ---- route=direct: one author writes the whole layer kernel; then the same Optimize. With
  // direct_fallback=stages a failing layer continues below as route=stages for the stages the gate names.
  let fallback = null;
  if (ROUTE === 'direct') {
    phase('Direct');
    const dz = await directInCopy(layer, contract);
    out.direct = dz.summary;
    // contract_problem: the Contract itself is what failed, so re-authoring its stages (the hybrid fallback) cannot pass
    if (!dz.ok && DIRECT_FALLBACK === 'stages' && !dz.no_verdict && dz.workspace && !dz.contract_problem) {
      const fb = await directFallback(layer, contract, dz);
      out.direct.fallback = fb.summary;
      if (fb.ok) {
        fallback = fb;
        out.route = 'hybrid';
      } else {
        return Object.assign(out, { status: 'direct_failed', reason: `${dz.reason}; fallback: ${fb.reason}` });
      }
    } else if (!dz.ok) {
      return Object.assign(out, { status: 'direct_failed', reason: dz.reason, ...(dz.no_verdict ? { no_verdict: true } : {}),
        ...(dz.contract_problem ? { contract_problem: true, contract_notes: dz.contract_notes } : {}) });
    } else {
      out.fuse = { route: 'direct', seed_speedup: dz.gate.speedup, launches_per_layer: dz.gate.launches_per_layer,
        native_launches_per_layer: dz.gate.native_launches_per_layer, gate: dz.gatePath,
        gate_warnings: dz.gate.warnings || [], agent_speedup: dz.fuse.speedup, milestone: dz.fuse.milestone || '' };
      log(`[${kind}] route=direct: the layer kernel passed fuse_gate --phase direct and is installed ` +
        `(${dz.gate.speedup != null ? Number(dz.gate.speedup).toFixed(4) + 'x' : 'speed n/a'}, ${dz.summary.fix_rounds} fix round(s)` +
        `${dz.summary.speed && dz.summary.speed.rounds.length ? `, ${dz.summary.speed.rounds.length} speed refine(s) from ` +
          `${Number(dz.summary.speed.start_speedup).toFixed(4)}x` : ''}).`);
      if (STOP_AFTER === 'fuse') return Object.assign(out, { status: 'stopped_after_fuse' });
      return afterSeed(layer, out, stagesArg([]));
    }
  }

  // ---- start_from=fuse (route=stages): no StageAuthor; the prepared FUSE_DIR is gated first.
  let fz;
  if (START_FROM === 'fuse' && !fallback) {
    phase('Fuse');
    fz = await fuseInCopy(layer, contract, [], true);
  } else {
    // ---- StageAuthor (parallel lanes; a failing stage is refined stage_refines times, then split once;
    // a stage that still fails is reported, the others stay authored)
    phase('StageAuthor');
    const sem = makeSem(STAGE_PARALLEL);
    let todo = contract.stages;
    if (fallback) todo = todo.filter(s => fallback.only.has(s.id));   // hybrid: only what the direct gate named
    if (STAGE_IDS.length) {
      const have = new Set(todo.map(s => s.id));
      const unknown = STAGE_IDS.filter(id => !have.has(id));
      if (unknown.length) {
        return Object.assign(out, { status: 'stage_author_failed',
          reason: `args.stage_ids not in the contract: ${unknown.join(', ')} (stages: ${[...have].join(', ')})` });
      }
      todo = todo.filter(s => STAGE_IDS.indexOf(s.id) >= 0);
    }
    const first = await Promise.all(todo.map(s => sem.with(() => authorWithRefines(layer, s, 0))));
    const failed = [];
    const splitLock = makeSem(1);   // a split changes stages.json: one at a time
    const splitOf = async (f) => {
      log(`[${kind}] stage ${f.stage.id} not authored after ${f.tries} attempt(s) (${String(stageWhy(f)).slice(0, 300)}); splitting once.`);
      const split = await splitLock.with(() => agentT(
        roleAgent('layer_architect', 'split', 'Split one stage that could not be authored into smaller stages.', {
          ...SHARED, EVAL_DIR, LAYER_TASK_DIR: layer.task_dir, LAYER_KIND: kind,
          FAILED_STAGE: f.stage, FAILED_EVAL_DIR: f.r ? f.r.eval_dir : '',
          FAILED_GATE: f.gate ? (f.gate.problems || []).slice(0, 10) : [],
          STAGES_JSON: contract.stages_json || '', REF_STAGE_LIB: `${MK_SCRIPTS}/ref_stage_lib.py`,
          REF_NOTES: `${KNOW}/contract_reference_notes.md`, STAGE_DIR_ROOT: STAGE_ROOT,
          CONTRACT_DIR, STAGE_SCAFFOLD: `${MK_SCRIPTS}/stage_scaffold.py`,
          CONTRACT_STAGE: `${MK_SCRIPTS}/contract_stage.py`,
          STAGE_TEMPLATES: `${MK_SCRIPTS}/stage_templates.py`, BACKEND_TABLE: `${MK_SCRIPTS}/backend_table.py`,
          ...(FRAMEWORK !== 'vllm' ? { BACKEND_TABLES: `${KNOW}/backends/${FRAMEWORK}` } : {}),
          FRAMEWORK_SRC, FIT_PARAMS, FIT_PARAMS_OUT: `${CONTRACT_DIR}/fit_params.json`, ...FIT_HINTS_IN,
          STAGE_BOUNDARIES: layer.stage_boundaries_captured || [],
          WIDTHS: layer.widths || WIDTHS, DEVICE_GFX: IDENTITY.gfx, PHYSICAL_CU_COUNT: IDENTITY.cus,
        }),
        { phase: 'StageAuthor', label: `layer_architect:split:${kind}:${f.stage.id}`, schema: CONTRACT_SCHEMA }));
      if (!split || !split.ok || !(split.stages || []).length) {
        failed.push({ id: f.stage.id, tries: f.tries, reason: `${stageWhy(f)}; split: ${split ? split.notes || 'no stages' : 'returned nothing'}`,
          exp_root: f.exp_root || '' });
        return [];
      }
      // Each new stage's op_spec is its built op_spec.json (description, device_function, ports, template), as
      // finish --brief returns it, exactly as for the Contract's stages; the agent's own copy only if finish has none.
      const sfin = await splitLock.with(() => contractFinish(layer, `split:${f.stage.id}`));
      const rows = new Map(((sfin && sfin.stages) || []).map(x => [x.id, x]));
      const missing = split.stages.filter(s => !(rows.get(s.id) && (rows.get(s.id).op_spec || {}).op_kind === 'mk_stage')).map(s => s.id);
      if (missing.length) {
        log(`[${kind}] split of ${f.stage.id}: contract_stage.py finish lists no built op_spec for ${missing.join(', ')}` +
          `${sfin && sfin.ok !== true ? ` (finish: ${finishWhy(sfin).slice(0, 400)})` : ''}; those stages get the agent's op_spec or the fallback.`);
      }
      const newStages = split.stages.map((s) => {
        const row = rows.get(s.id);
        if (!row || (row.op_spec || {}).op_kind !== 'mk_stage') return s;
        return Object.assign({}, s, { task_dir: row.task_dir || s.task_dir, tp: row.tp != null ? row.tp : s.tp, op_spec: row.op_spec });
      });
      const second = await Promise.all(newStages.map(s => sem.with(() =>
        authorWithRefines(layer, { ...s, budget_parent: f.stage.budget_parent || f.stage.id }, 1))));
      const bad = second.filter(x => !x.ok);
      if (bad.length) {
        failed.push({ id: f.stage.id, tries: f.tries, split_into: split.stages.map(s => s.id),
          reason: `still failing after one split: ${bad.map(x => `${x.stage.id}: ${String(stageWhy(x)).slice(0, 600)}`).join(' | ')}`,
          split_authored: second.filter(x => x.ok).map(x => x.stage.id) });
        return [];
      }
      return second;
    };
    // A stage whose gate never got its GPUs is not split: failed_stages, and a resume authors it again.
    const unjudged = (f) => {
      failed.push({ id: f.stage.id, tries: f.tries, no_verdict: true, exp_root: f.exp_root || '',
        reason: `no verdict: stage_gate never got a usable TP group (GPU lock / IPC fault, ${GATE_LOCK_RETRIES + 1} run(s)); ${String(stageWhy(f)).slice(0, 600)}` });
      return [];
    };
    // Contract order: a split stage's parts take its place.
    const parts = await Promise.all(first.map(x => (x.ok ? [x] : x.no_verdict ? unjudged(x) : splitOf(x))));
    let authored = [].concat(...parts);
    if (fallback) {
      // hybrid: the stages extracted from the direct layer kernel (their stage_gate passed) join, in contract order
      const pos = new Map(contract.stages.map((s, k) => [s.id, k]));
      const at = (x) => (pos.has(x.stage.budget_parent || x.stage.id) ? pos.get(x.stage.budget_parent || x.stage.id) : 1e9);
      authored = authored.concat([...fallback.reuse.values()]).sort((a, b) => at(a) - at(b));
    }
    const asStage = (x) => ({
      id: x.stage.id, task_dir: x.stage.task_dir, eval_dir: x.r.eval_dir,
      workspace: `${x.r.eval_dir}/workspace`, final_patch: x.r.final_patch, validation_status: x.r.validation_status,
      speedup: x.gate && x.gate.speedup != null ? x.gate.speedup : primSpeedup(x.r),
      entry: 'kernel_src/mk_stage.py:run',
      device_function: (stageOpSpec(x.stage).device_function) || `kernel_src/${deviceFn(x.stage.id)}.py:${deviceFn(x.stage.id)}`,
      gate_warnings: (x.gate && x.gate.warnings) || [],
      tries: x.tries || 1,
    });
    const STAGES = authored.map(asStage);
    out.stages = STAGES;
    out.failed_stages = failed;
    log(`[${kind}] ${STAGES.length} stage(s) authored${failed.length ? `; NOT authored: ${failed.map(f => f.id).join(', ')}` : ''}.`);
    // Fuse needs every stage; the authored ones stay on disk (out.stages) for a rerun of the rest.
    if (failed.length) {
      return Object.assign(out, { status: 'stage_author_partial',
        reason: failed.map(f => `${f.id}: ${String(f.reason).slice(0, 600)}`).join(' || ') });
    }
    if (STOP_AFTER === 'stageauthor') return Object.assign(out, { status: 'stopped_after_stageauthor' });

    // ---- Fuse
    phase('Fuse');
    fz = await fuseInCopy(layer, contract, STAGES, false);
  }
  const fuse = fz.fuse;
  if (!fz.ok) {
    out.fuse = fz.gate ? { gate_problems: fz.gate.problems || [], milestone: fuse && fuse.milestone } : null;
    return Object.assign(out, { status: 'fuse_failed', reason: fz.reason, ...(fz.no_verdict ? { no_verdict: true } : {}) });
  }
  // Speed and launch count are the gate's, never the agent's.
  out.fuse = { seed_speedup: fz.gate.speedup, launches_per_layer: fz.gate.launches_per_layer,
    native_launches_per_layer: fz.gate.native_launches_per_layer, gate: fz.gatePath,
    gate_warnings: fz.gate.warnings || [], agent_speedup: fuse.speedup, milestone: fuse.milestone || '',
    ...(START_FROM === 'fuse' && !fallback ? { resumed: true } : {}) };
  log(`[${kind}] fused seed passed fuse_gate and is installed (${fz.gate.speedup != null ? Number(fz.gate.speedup).toFixed(2) + 'x' : 'speed n/a'}).`);
  if (STOP_AFTER === 'fuse') return Object.assign(out, { status: 'stopped_after_fuse' });
  return afterSeed(layer, out, fz.stagesArg);
}

// ===========================================================================
// mode=requalify (docs/requalify.md, fw_port D): precheck -> the old Contract (copied, re-checked by the unchanged
// Contract path) -> the old kernel as the direct seed, gated before any author turn -> direct_fixes repair turns ->
// install -> Handback. out.requalify = {status: requalified | repaired | requalify_failed, category, precheck, seed,
// gates, kernel_src_sha_old, kernel_src_sha_new}.
// ===========================================================================
const RQ_PRECHECK_SCHEMA = obj({ ok: { type: 'boolean' }, verdict: { type: 'string' }, reasons: arrStr, problems: arrStr,
  framework: {}, layout: {}, weights: {}, bind: {}, probe: {}, notes: { type: 'string' } }, ['ok']);
const RQ_COPY_SCHEMA = obj({ ok: { type: 'boolean' }, copied: { type: 'boolean' }, skipped: { type: 'string' },
  moved: arrStr, problems: arrStr, notes: { type: 'string' } }, ['ok']);
async function requalifyLayer(layer) {
  const kind = layer.layer_kind;
  const rq = { status: 'running', category: null, old_kernel_src: OLD_KERNEL_SRC, old_task_dir: OLD_TASK_DIR,
    old_contract: OLD_CONTRACT, precheck_path: `${RQ_DIR}/precheck.json`, precheck: null, contract_copy: null, seed: null,
    gates: [], fix_rounds: 0, kernel_src_sha_old: null, kernel_src_sha_new: null };
  const out = { layer_kind: kind, task_dir: layer.task_dir, eval_dir: EVAL_DIR, status: 'running', route: 'direct',
    mode: 'requalify', requalify: rq };
  const fail = (category, reason, more) => {
    Object.assign(rq, { status: 'requalify_failed', category, reason: String(reason).slice(0, 3000) });
    log(`[${kind}] requalify FAILED (${category}): ${String(reason).slice(0, 1500)}`);
    return Object.assign(out, { status: 'requalify_failed', reason: String(reason) }, more || {});
  };

  // ---- precheck (CPU, seconds): what moved between the old task and the refrozen one
  const pc = await runScript(`requalify precheck runner for ${kind}`, `requalify_precheck:${kind}`, 'Load',
    `python3 ${REQUALIFY_PY} precheck --old-kernel-src ${shq(OLD_KERNEL_SRC)} --old-task ${shq(OLD_TASK_DIR)} ` +
      `--new-task ${shq(layer.task_dir)} --old-contract ${shq(OLD_CONTRACT)} --out ${shq(rq.precheck_path)}`,
    `${RQ_DIR}/precheck_run`, RQ_PRECHECK_SCHEMA);
  const w = (pc && pc.weights) || {};
  rq.precheck = pc ? { ok: pc.ok === true, verdict: pc.verdict || null, reasons: (pc.reasons || []).slice(0, 40),
    framework_same: !!(pc.framework && pc.framework.same), layout_same: !!(pc.layout && pc.layout.same),
    layout_diffs: ((pc.layout && pc.layout.diffs) || []).slice(0, 40), weights_missing: w.missing || [],
    renames: w.renames || {}, bind_same: !!(pc.bind && pc.bind.same), probe: pc.probe || null } : null;
  if (!pc || pc.ok !== true) {
    return fail('precheck', `requalify.py precheck: ${problemsOf(pc, 'requalify_precheck').concat((pc && pc.reasons) || []).join('; ')}`);
  }
  if (pc.verdict === 'refuse') return fail('precheck', `requalify.py precheck refuses: ${(pc.reasons || []).join('; ')}`);
  log(`[${kind}] requalify precheck: ${pc.verdict}${(pc.reasons || []).length ? ` (${pc.reasons.slice(0, 6).join('; ').slice(0, 1200)})` : ''}.`);

  // ---- Contract: the old Contract copied in (unless contracts/<kind> already holds one), then the normal Contract
  // path (check-refs / calibrate / finish rules unchanged); the architect repairs it from the precheck.
  phase('Contract');
  const cc = await runScript(`requalify contract runner for ${kind}`, `requalify_contract:${kind}`, 'Contract',
    `python3 ${REQUALIFY_PY} contract-copy --old-contract ${shq(OLD_CONTRACT)} --contract ${shq(CONTRACT_DIR)}`,
    `${RQ_DIR}/contract_copy_run`, RQ_COPY_SCHEMA);
  rq.contract_copy = cc || null;
  if (!cc || cc.ok !== true) return fail('contract', `requalify.py contract-copy: ${problemsOf(cc, 'requalify_contract').join('; ')}`);
  const co = await contractLayer(layer, {
    REQUALIFY: (cc.copied
      ? 'mode=requalify: CONTRACT_DIR holds the Contract of the installed kernel OLD_KERNEL_SRC (copied from OLD_CONTRACT; ' +
        'its old ref_check.json / calibration.json / finish.json are in CONTRACT_DIR/requalify_old/), '
      : 'mode=requalify: CONTRACT_DIR is a KEPT Contract (a resumed requalify: it was there before this run, with the ' +
        'stage ids of OLD_CONTRACT, the Contract of the installed kernel OLD_KERNEL_SRC; it was not re-copied, so it may ' +
        'already hold an earlier repair: diff it against OLD_CONTRACT first), ') +
      'built on OLD_TASK_DIR before this task was refrozen on a new framework image. Repair it for LAYER_TASK_DIR ' +
      '("Requalify" in PHASE=contract): REQUALIFY_PRECHECK names what moved (weight paths with rename candidates in ' +
      'REQUALIFY_RENAMES, KV layout, framework stamp). Keep the stage ids and cut (the old kernel has one stage_<id> per ' +
      'stage), never widen a tol, drop a case or a check; check-refs, calibrate and finish run under their usual rules.',
    REQUALIFY_PRECHECK: rq.precheck_path, REQUALIFY_RENAMES: rq.precheck.renames,
    OLD_CONTRACT, OLD_KERNEL_SRC, OLD_TASK_DIR,
  });
  Object.assign(out, co, { requalify: rq, mode: 'requalify', route: 'direct' });
  if (co.status === 'stopped_after_contract') {
    rq.status = 'stopped_after_contract';
    return out;
  }
  if (co.status !== 'contracted') return fail('contract', `${co.status}: ${co.reason || ''}`);
  const contract = co._contract;
  delete out._contract;
  out.status = 'running';

  // ---- Direct: prepare -> seed (the old kernel) -> gate it first -> repair turns -> install
  phase('Direct');
  const dz = await directInCopy(layer, contract, rq);
  out.direct = dz.summary;
  rq.fix_rounds = dz.summary ? dz.summary.fix_rounds : 0;
  rq.numerics_rounds = (dz.summary && dz.summary.numerics) || [];
  if (!dz.ok) {
    if (dz.lastGateCategory !== undefined) rq.last_gate_category = dz.lastGateCategory;
    let reason = dz.reason;
    if (dz.numerics) {
      // W6: the class of the failure left; changed framework numerics that no round matched -> regenerate
      const cl = dz.numerics;
      rq.failure_class = cl.failure_class || null;
      rq.classification = { path: cl.path || null, gate_class: cl.gate_class || null, agent_class: cl.agent_class || null,
        reasons: (cl.reasons || []).slice(0, 12), ...(cl.source ? { source: cl.source } : {}) };
      rq.numerics_evidence = rq.numerics_rounds.map(x => x.evidence).filter((x, j, a) => x && a.indexOf(x) === j);
      if (cl.failure_class === 'numerics') {
        rq.recommendation = RQ_REGENERATE;
        reason = `framework numerics changed and no repair round matched the new native order / rounding through the gate ` +
          `(failure_class numerics; evidence: ${rq.numerics_evidence.join(', ') || 'none written'}); recommendation: ` +
          `${RQ_REGENERATE}. Last: ${dz.reason}`;
      }
    }
    return fail(dz.rqCategory || (dz.gate && dz.gate.category) || (dz.no_verdict ? 'no_verdict' : 'gate'), reason,
      dz.no_verdict ? { no_verdict: true } : {});
  }
  rq.status = rq.fix_rounds === 0 ? 'requalified' : 'repaired';
  // W6: a PASS after a numerics repair (the kernel follows the new native numerics; the evidence of each round)
  if (rq.numerics_rounds.some(x => rqNumerics(x.failure_class))) {
    rq.numerics_repair = true;
    rq.numerics_evidence = rq.numerics_rounds.map(x => x.evidence).filter((x, j, a) => x && a.indexOf(x) === j);
  }
  rq.kernel_src_sha_new = (dz.install && dz.install.kernel_src_sha) || dz.gate.kernel_src_sha || null;
  out.fuse = { route: 'direct', seed_speedup: dz.gate.speedup, launches_per_layer: dz.gate.launches_per_layer,
    native_launches_per_layer: dz.gate.native_launches_per_layer, gate: dz.gatePath,
    gate_warnings: dz.gate.warnings || [], agent_speedup: dz.fuse.speedup != null ? dz.fuse.speedup : null,
    milestone: dz.fuse.milestone || '' };
  log(`[${kind}] requalify: ${rq.status} (${rq.fix_rounds} repair turn(s)); installed at ` +
    `${dz.gate.speedup != null ? Number(dz.gate.speedup).toFixed(4) + 'x' : 'speed n/a'} vs native.`);
  if (STOP_AFTER === 'fuse') return Object.assign(out, { status: rq.status, stopped_after: 'fuse' });
  const res = await afterSeed(layer, out, stagesArg([]));
  if (res.status === 'delivered') {
    res.status = rq.status;
  } else {
    // installed and gated, but not delivered (handback pack / check failed): not requalified
    rq.gated_status = rq.status;
    Object.assign(rq, { status: 'requalify_failed', category: 'handback', reason: String(res.reason || res.status).slice(0, 3000) });
  }
  return res;
}

// Optimize -> walkback -> handback of the installed seed. ``stagesFlag``: walkback's L0 rows (route=stages: the
// fused stages, inline JSON or the prepare.json path; route=direct: none; '' = no --stages).
async function afterSeed(layer, out, stagesFlag) {
  const kind = layer.layer_kind;
  const task = layer.task_dir;

  // ---- Optimize (D6, design §6.3): the unchanged kernel_lane on an Optimize task dir whose timing baseline is
  // the fused seed (fuse_gate.py optimize-task: symlinks to the frozen task + seed_src/ + meta perf_baseline).
  // Its result reaches the frozen task only through fuse_gate.py walkback --install, which checks the newest
  // lane states against the ORIGINAL frozen task (baseline native): the only absolute number reported.
  phase('Optimize');
  const OPT_DIR = `${EVAL_DIR}/optimize/${slug(kind)}`;
  const OPT_TASK = `${OPT_DIR}/task`;
  const seedSp = out.fuse && out.fuse.seed_speedup != null && Number.isFinite(Number(out.fuse.seed_speedup))
    ? Number(out.fuse.seed_speedup) : null;
  out.optimize = { status: 'skipped', final_speedup: seedSp, lane_speedup: null, seed_speedup: seedSp,
    accepted: null, walked_back: null, gate: null, gate_warnings: [], rejected: [] };
  let accDir = '';
  let win = null;
  // mode=requalify: no Optimize (requalify re-gates the old kernel; a later author run with start_from=optimize can)
  if (REQUALIFY) out.optimize.reason = 'mode=requalify: no Optimize';
  if (BUDGET > 0 && !REQUALIFY) {
    const ot = await runScript(`optimize_task runner for ${kind}`, `optimize_task:${kind}`, 'Optimize',
      `python3 ${MK_SCRIPTS}/fuse_gate.py optimize-task --task ${shq(task)} --out ${shq(OPT_TASK)}`,
      `${OPT_DIR}/task_run`, OPT_TASK_SCHEMA);
    if (!ot || ot.ok !== true || !ot.task) {
      const why = `fuse_gate optimize-task: ${problemsOf(ot, 'optimize_task').join('; ')}`;
      log(`[${kind}] Optimize: ${why.slice(0, 800)} — the fused seed stays installed.`);
      Object.assign(out.optimize, { status: 'optimize_task_failed', reason: why });
    } else {
      let opt = null;
      try {
        opt = await laneWorkflow({ scriptPath: KERNEL_LANE }, {
          ...laneCommon(),
          kernel_path: ot.task, mode: 'optimize', budget: BUDGET,
          // a FlyDSL monokernel; no warm start (the KB is keyed by language and kernel_path basename, here 'task')
          target_language: 'flydsl', warm_start: 'off',
          candidate_floor: CANDIDATE_FLOOR,
          progress_delta: PROGRESS_DELTA,
          deep_cost: DEEP_COST,
          // design §6.4: the lane leases ONE whole TP group per command (job_gpu_ids -> gpu_lock group:<ids>),
          // which tp_group_lock passes through; a pool lease over several groups could straddle two of them.
          // TP=1: every card is its own group, so the leaders stay a pool (as the source had it).
          ...(TP > 1 ? { gpu_ids: GROUPS[0].join(','), job_gpu_ids: GROUPS[0].join(',') } : { gpu_ids: LEADERS }),
          op_spec: Object.assign({}, layer.op_spec || {}, { op_kind: 'mk_layer', cuda_graph_safe: true }),
          workload_spec_path: WORKLOAD_SPEC_PATH,
          harness_addendum: `${KNOW}/monokernel_optimize_addendum.md`,
          exp_root: `${EXP_ROOT}/optimize/${slug(kind)}`,
          apply_to_original: 'false',
          task: [TASK, `Optimize the fused ${kind} monokernel in kernel_src/. It is ONE persistent FlyDSL ` +
            'kernel per decode step. The timing baseline is the fused seed (seed_src/, meta.json perf_baseline): ' +
            'a speedup above 1 is faster than the seed. HARNESS_ADDENDUM has the hard gates (with the fuse_gate ' +
            'command that checks them) and the monokernel skills (mk_skills/INDEX.md next to it); read both before planning.']
            .filter(Boolean).join('\n'),
        });
        absorb(opt);
      } catch (e) {
        log(`[${kind}] Optimize lane failed: ${e && e.message ? e.message : e} — keeping the fused seed.`);
      }
      let acc = null;
      if (opt && opt.eval_dir) {
        accDir = `${OPT_DIR}/accept`;
        acc = await untilVerdict(`[${kind}] Optimize walkback`, (k) => runScript(`optimize acceptance runner for ${kind}`,
          `optimize_accept:${kind}${k ? `:lock${k}` : ''}`, 'Optimize',
          `${FUSE_GATE} walkback --task ${shq(task)} --lane-workspace ${shq(`${opt.eval_dir}/workspace`)} ` +
            `${stagesFlag ? `--stages ${shq(stagesFlag)} ` : ''}--max ${OPT_WALKBACK} --out ${shq(accDir)} --install`,
          `${OPT_DIR}/accept_run${k ? `_lock${k}` : ''}`, WALKBACK_SCHEMA));
      }
      win = acc && acc.ok === true && acc.winner ? acc.winner : null;
      const status = win ? 'accepted'
        : !opt || !opt.eval_dir ? 'lane_failed'
        : noVerdictOf(acc) ? 'no_verdict'
        : acc && acc.reached_seed && !(acc.tried || []).length ? 'unchanged' : 'rejected';
      const laneSp = opt ? primSpeedup(opt) : null;
      out.optimize = {
        status, final_speedup: win ? win.speedup : seedSp, lane_speedup: laneSp, seed_speedup: seedSp,
        accepted: win ? win.label : null, walked_back: win ? acc.walked_back : null, gate: win ? win.gate : null,
        gate_warnings: win ? win.warnings || [] : [],
        rejected: acc ? (acc.tried || []).filter(t => !t.ok).map(t => ({ label: t.label, problems: (t.problems || []).slice(0, 5) })) : [],
        task: ot.task, perf_baseline: ot.perf_baseline || null, seed_sha256: ot.seed_sha256 || null,
        accept_dir: accDir || null,
        validation_status: opt ? opt.validation_status : null, eval_dir: opt ? opt.eval_dir || null : null,
        final_patch: opt ? opt.final_patch : null, rounds: opt ? opt.rounds : null,
      };
      if (status === 'rejected') {
        log(`[${kind}] Optimize: no lane state passed fuse_gate (${problemsOf(acc, 'optimize_accept').slice(0, 3).join('; ').slice(0, 800)}); the fused seed stays installed.`);
      } else if (win) {
        log(`[${kind}] Optimize: installed ${win.label} (${Number(win.speedup).toFixed(2)}x vs native, walked back ${acc.walked_back}; ` +
          `the lane reported ${Number(laneSp || 0).toFixed(2)}x vs the seed${seedSp ? `, seed ${seedSp.toFixed(2)}x vs native` : ''}).`);
      }
    }
  }
  if (STOP_AFTER === 'optimize') return Object.assign(out, { status: 'stopped_after_optimize' });

  // ---- Handback (design §7): the KF template dir of the installed state, then its check. A failing check
  // keeps every artifact and returns handback_failed.
  phase('Handback');
  const HB_ROOT = `${EVAL_DIR}/deliverables/${slug(kind)}`;
  const HB = `${HB_ROOT}/handback`;
  // The accept report of the installed state: walkback's out dir when it installed a winner; otherwise (budget 0,
  // optimize-task / lane failed, rejected, unchanged, no_verdict) the dir of the seed's fuse/direct gate, where
  // fuse_gate install wrote install.json.
  const seedDir = out.fuse ? (out.fuse.gate ? dirOf(out.fuse.gate) : out.fuse.seed_dir || '') : '';
  const accept = (win ? accDir : '') || seedDir || `${OPT_DIR}/accept`;
  const pack = await runScript(`handback_pack runner for ${kind}`, `handback_pack:${kind}`, 'Handback',
    `python3 ${MK_SCRIPTS}/handback.py pack --task ${shq(task)} --eval-dir ${shq(EVAL_DIR)} --accept ${shq(accept)} --out ${shq(HB)}`,
    `${HB_ROOT}/pack_run`, HANDBACK_SCHEMA);
  if (!pack || pack.ok !== true) {
    const why = `handback.py pack: ${problemsOf(pack, 'handback_pack').join('; ')}`;
    out.handback = { status: 'pack_failed', dir: HB, accept, required_gpu_count: TP, check: null,
      problems: problemsOf(pack, 'handback_pack') };
    log(`[${kind}] ${why.slice(0, 1500)}`);
    return Object.assign(out, { status: 'handback_failed', reason: why });
  }
  const chk = await untilVerdict(`[${kind}] handback check`, (k) => runScript(`handback_check runner for ${kind}`,
    `handback_check:${kind}${k ? `:lock${k}` : ''}`, 'Handback',
    `${GPU_ENV} python3 ${MK_SCRIPTS}/handback.py check --handback ${shq(HB)} --task ${shq(task)} --gpu`,
    `${HB_ROOT}/check_run${k ? `_lock${k}` : ''}`, HANDBACK_SCHEMA));
  const ok = !!(chk && chk.ok === true);
  // required_gpu_count: the TP group size (support.json required_gpu_count, handback.py world_size); taken from
  // the task, not from the agent's pack reply (HANDBACK_SCHEMA does not carry support)
  out.handback = { status: ok ? 'ok' : 'failed', dir: HB, accept, required_gpu_count: TP,
    check: chk ? { ok, problems: chk.problems || [], refusals_added: chk.refusals_added || [],
      ...(chk.notes ? { notes: chk.notes } : {}) } : null };
  if (!ok) {
    const why = `handback.py check: ${problemsOf(chk, 'handback_check').join('; ')}`;
    log(`[${kind}] ${why.slice(0, 1500)}; every artifact is kept (${HB}).`);
    return Object.assign(out, { status: 'handback_failed', reason: why });
  }
  log(`[${kind}] handback packed and checked: ${HB}` +
    `${(chk.refusals_added || []).length ? ` (refusals added: ${chk.refusals_added.length})` : ''}.`);
  return Object.assign(out, { status: 'delivered' });
}

let result;
try {
  result = await runLayer(LAYER);
} catch (e) {
  log(`[${KIND}] crashed: ${e && e.message ? e.message : e}`);
  result = { layer_kind: KIND, task_dir: TASK_DIR, eval_dir: EVAL_DIR, status: 'crashed', reason: String(e) };
}
log(`[${KIND}] -> ${result.status}${result.optimize && result.optimize.final_speedup != null
  ? ` (final ${Number(result.optimize.final_speedup).toFixed(2)}x vs native)` : ''}`);
const RUN = { identity: IDENTITY, framework: FRAMEWORK, tp: TP, tp_groups: TP_GROUPS, widths: WIDTHS };

// A stopped run is a test of the phases it ran: no report.
if (STOP_AFTER) {
  return { ...result, validation_status: result.status, ...RUN, ...NESTED_TAG };
}

// ===========================================================================
// PHASE: Report
// ===========================================================================
phase('Report');
const rep = await agentT(
  `You are the monokernel reporter. PHASE=report.
Write ${EVAL_DIR}/final_report${TAGSFX}.md for this layer_author run, then return {report_path, note}.

The report contains: the status (and reason if not delivered); the stage table (id, authored speedup vs
its native op, validation_status) or the route=direct summary; the fused-seed speedup and launches per
layer (both measured by fuse_gate against the native layer); the Optimize status (accepted / unchanged /
rejected / lane_failed / skipped), the installed lane state and optimize.final_speedup, the speedup vs the
frozen native layer measured by fuse_gate walkback; the handback dir and its check (problems, refusals).
The official numbers are fuse_gate's (fuse.seed_speedup, optimize.final_speedup). optimize.lane_speedup is
the lane's own number and is relative to the fused SEED (its timing baseline, meta perf_baseline), not to
native: report it only next to them and say so. Every speedup is device time under graph replay — say so
once. Do not round a sub-1.0x result up or call it a win. Read the files referenced below; do not invent
numbers that are not in them.${REQUALIFY ? `

mode=requalify: report RESULT.requalify.status, its category and last_gate_category, the repair rounds
(fix_rounds, every gate with its category and failure_class) and RESULT.requalify.failure_class. When
RESULT.requalify.recommendation is set, say it verbatim ("${RQ_REGENERATE}") in the status section, with
the reason (framework numerics changed and no repair round matched the new native order / rounding through the
unchanged gate) and the evidence of each round (RESULT.requalify.numerics_evidence, numerics_rounds): the native
source read, the hypotheses with their bit-exact counts as bit_exact/total (and how many elements were compared:
say plainly when a comparison is small), the verdict. A PASS after a numerics repair
(numerics_repair) says which native order / rounding the kernel now follows. Never present a tolerance or budget
change as a way forward: none is made.` : ''}

## Inputs
${cfg({ EVAL_DIR, TASK_DIR, FRAMEWORK, TP, TP_GROUPS, WIDTHS, DEVICE: IDENTITY, RESULT: result })}

Return ONLY {report_path, note} as StructuredOutput.`,
  { phase: 'Report', label: 'reporter:report', schema: REPORT_SCHEMA });

// The run report (agent_timeline.json + geak_report.py) is the top level's: a nested run returns llm_timeline and the
// level-0 caller renders it (as kernel_workflow.js does for its pass-through lanes).
if (LLM_STATS && !NESTED) {
  try {
    const tlJson = JSON.stringify({ ...LLM_TL, instance: EVAL_DIR });
    const tlPath = `${EVAL_DIR}/reports/trace/agent_timeline.json`;
    await agentT(
      `You are the file_writer. PHASE=persist_llm_stats.\n` +
      `Do exactly two things, in order:\n` +
      `1. Use the Write tool to create "${tlPath}" with EXACTLY the JSON below, verbatim ` +
      `(create parent directories if needed; do NOT reformat, truncate or summarize it):\n\n` +
      '```json\n' + tlJson + '\n```\n\n' +
      `2. Then run this Bash command (best-effort; if it fails, carry on and report ok=false):\n` +
      `   python3 -B "${GEAK_ROOT}/interface/geak_report.py" --eval-dir "${EVAL_DIR}"\n\n` +
      `Then return {"written": true, "path": "${tlPath}", "ok": <true if the command exited 0 else false>}.`,
      { phase: 'Report', label: 'file_writer:persist_llm_stats',
        schema: obj({ written: { type: 'boolean' }, path: { type: 'string' }, ok: { type: 'boolean' } }, []) });
  } catch (e) {
    log(`LLM stats/report emit failed (non-fatal): ${String(e)}`);
  }
}

return {
  ...result,
  validation_status: result.status,
  ...RUN,
  report_path: rep ? rep.report_path : `${EVAL_DIR}/final_report${TAGSFX}.md`,
  llm_timeline: LLM_STATS ? { ...LLM_TL, instance: EVAL_DIR } : undefined,
  ...NESTED_TAG,
};
