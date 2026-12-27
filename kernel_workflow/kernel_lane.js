export const meta = {
  name: 'kernel-lane',
  description: 'SINGLE-LANGUAGE kernel optimization worker (Director/TechLead/specialist Engineers) with budget-controlled rounds, independent verification, and integration. Optimizes ONE kernel in ONE language (mode=optimize) or authors a fresh seed then optimizes it (mode=author); mode=mega optimizes a multi-rank operator (e.g. an EP MoE layer) with parallel author lanes that persist across rounds, a shared board, and acceptance gates decided in code. This is the worker invoked per lane by the kernel-workflow dispatcher (kernel_workflow.js) and by e2e_workflow; prefer calling kernel-workflow directly unless you specifically want one unchanged lane. Target: AMD Instinct MI-series (CDNA gfx942/gfx950) and the validated RDNA4 product Radeon AI PRO R9700 (gfx1201) — auto-detected on-box; on R9700 use knowledge/amd_rdna4.md (wave32, WMMA). Generic gfx1201 without R9700 identity is not a calibrated target.',
  whenToUse: 'Internal single-language worker. Prefer the kernel-workflow dispatcher (kernel_workflow.js) as the entry point; invoke this directly only to run one unchanged lane. Pass args.kernel_path (required), args.mode, args.target_language, args.budget, args.gpu_ids, args.gpu_mode, args.gpus_per_job, args.job_gpu_ids, args.task; mode=mega also takes target_guards, regression_floor_by_guard and its mega_* args (see README "Mega mode").',
  phases: [
    { title: 'Setup', detail: 'director builds the isolated eval dir + canonical workspace' },
    { title: 'Author', detail: 'author_engineer writes a fresh optimize-loop seed (only when mode=author); speedup denominator stays the frozen online kernel' },
    { title: 'Analyze', detail: 'tech_lead analyzes kernel + writes roadmap' },
    { title: 'Benchmark', detail: 'benchmark_engineer builds the COMMANDMENT + baseline' },
    { title: 'Profile', detail: 'profile_engineer classifies the bottleneck (only with args.profile=on; off by default)' },
    { title: 'Research', detail: 'OPT-IN (args.dra_enabled): researcher fans research questions out in parallel via native WebSearch/WebFetch, writes a ranked-directions brief the planner seeds from' },
    { title: 'WarmStart', detail: 'search the experience KB by canonical id (geak:kernel:*) — the shared service when credentialed, else the on-disk store, brought level with kb_artifacts/ first — for the best curated patch per optimization direction for this (kernel,language,gfx), validate each through the verify gate, adopt the first that passes [warm_start!=off]' },
    { title: 'Optimize', detail: 'budget loop: tech_lead plans, specialist OR deep_explore engineers optimize, reprofile; mode=mega: tech_lead assigns lanes, deep_engineers advance them in parallel, verify measures, the lane gates' },
    { title: 'Verify', detail: 'each candidate patch independently re-benchmarked' },
    { title: 'Merge', detail: 'integrator combines the round winners' },
    { title: 'Report', detail: 'tech_lead writes the final report + patch' },
    { title: 'Validate', detail: 'director independently validates vs the true baseline, then the TechLead curates ONE distilled card into knowledge/learned/ on a measured win [update_experience!=off]' },
  ],
};

// ---------------------------------------------------------------------------
// Args + defaults. (The script cannot touch the filesystem or read its own
// path; agents do all FS work, and every path is supplied/derived from args —
// nothing about the install location is hard-coded.)
// ---------------------------------------------------------------------------
const A = args || {};
if (A.optimizer != null && typeof A.optimizer !== 'string') {
  throw new Error('optimizer must be greedy or evo (a string)');
}
const OPTIMIZER = String(A.optimizer || '').trim().toLowerCase();
if (OPTIMIZER && !['greedy', 'evo'].includes(OPTIMIZER)) {
  throw new Error('optimizer must be greedy or evo');
}
if (!A.kernel_path) throw new Error('args.kernel_path is required (absolute path to the kernel/model directory)');

// WORKFLOW_DIR = the directory that holds this script + roles/ + knowledge/ + scripts/.
// A JS workflow script can't read its own path, so the caller passes it (it is just the
// dirname of the scriptPath used to launch the workflow).
const WORKFLOW_DIR = String(A.workflow_dir || '').replace(/\/+$/, '');
if (!WORKFLOW_DIR) {
  throw new Error('args.workflow_dir is required: absolute path to the directory containing ' +
    'kernel_workflow.js, roles/, knowledge/, scripts/ (i.e. the dirname of this script).');
}
// EXP_ROOT = where timestamped run dirs are written. Default: a sibling "exp/" next to the
// kernel_workflow dir (…/<parent>/kernel_workflow -> …/<parent>/exp). Override with args.exp_root.
const EXP_ROOT = String(A.exp_root || (WORKFLOW_DIR.replace(/\/[^/]*$/, '') + '/exp')).replace(/\/+$/, '');

let EVO = OPTIMIZER === 'evo' ? createEvolution() : null;
let EVO_FALLBACK = null;   // set when EVO could not start; the lane then runs as the ordinary lane
const KERNEL_PATH_ORIG = A.kernel_path || A.region_ut;   // region_ut: a caller's UT task dir (mode=mega)
const EXPECTED_GFX = String(A.expected_gfx || '').trim().toLowerCase();
const EXPECTED_TARGET = String(A.expected_target || '').trim().toLowerCase();
const EXPECTED_DEVICE_NAME = String(A.expected_device_name || '').trim();
const EXPECTED_PHYSICAL_CU_COUNT = Number(A.expected_physical_cu_count || 0);
if (['r9700', 'r9600d'].includes(EXPECTED_TARGET) && EXPECTED_GFX !== 'gfx1201') {
  throw new Error(`expected_target=${EXPECTED_TARGET} requires expected_gfx=gfx1201`);
}
if (EXPECTED_GFX === 'gfx1200' || EXPECTED_TARGET === 'gfx1200') {
  throw new Error('gfx1200 is not supported: this workflow is hardware-validated only on R9700 / gfx1201');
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
if (EXPECTED_TARGET === 'w7900' && EXPECTED_GFX !== 'gfx1100') {
  throw new Error('expected_target=w7900 requires expected_gfx=gfx1100');
}
if (EXPECTED_GFX === 'gfx1100' && EXPECTED_TARGET !== 'w7900') {
  throw new Error(
    `expected_gfx=gfx1100 requires expected_target=w7900 (got ${EXPECTED_TARGET || 'none'}): ` +
    'no other gfx1100 product is validated');
}
const BUDGET = parseInt(A.budget != null ? A.budget : 6, 10);
// Optional hard cap on optimization rounds (0 / absent = no cap, i.e. unchanged behaviour). Budget
// alone does not bound the round count: the TechLead may spend a budget of 2 as one round of two
// directions or as two rounds of one, which roughly doubles the wall time.
const MAX_ROUNDS = (() => {
  const v = parseInt(A.max_rounds != null ? A.max_rounds : 0, 10);
  return Number.isFinite(v) && v > 0 ? v : Infinity;
})();
// fast_mode (opt-in, for time-boxed runs such as workshops; absent/false = unchanged behaviour):
//  - after the FINAL round, skip the re-profile and the cross-round memory update; their output
//    only feeds a next round that will not happen;
//  - give optimize engineers a wall-clock time box (engineer_minutes, default 6). Engineers stop on
//    stalled STEPS (role + self_monitoring), not on time, and in practice reach most of their gain
//    early: on an fp32 GEMM they had ~95% of their final speedup after ~5 min and spent the next
//    ~20 min on <1%. A workflow script has no clock, so the box is enforced by the engineer reading
//    `date +%s` -- a firm instruction, not a hard kill.
const FAST_MODE = String(A.fast_mode != null ? A.fast_mode : 'false').trim().toLowerCase() === 'true';
const ENGINEER_MINUTES = Math.max(1, parseFloat(A.engineer_minutes != null ? A.engineer_minutes : 6));
function fastModeEngineerBlock(outDir) {
  if (!FAST_MODE) return '';
  const secs = Math.round(ENGINEER_MINUTES * 60);
  return `

## FAST MODE -- HARD TIME BOX (overrides the "Iterate" step and the self-monitoring stop rules)
1. Your FIRST command: \`date +%s > ${outDir}/.t0\`
2. Keep your current best kernel IN KERNEL_PATH (the workspace source file), never only in /tmp or a
   scratch copy, and re-save best_patch.diff the moment your best improves.
3. Before starting EACH new experiment run \`echo $(( $(date +%s) - $(cat ${outDir}/.t0) ))\`.
   If it prints >= ${secs} (${ENGINEER_MINUTES} min), STOP experimenting.
4. Also STOP when your last 3 benchmarked attempts together improved your best by < 3%, or after
   3 consecutive attempts that failed correctness or were slower.
5. Iterate with the quick BENCHMARK command; run FULL_BENCHMARK once, on your final best only.
6. On STOP: workspace holds the best kernel, CORRECTNESS passes, best_patch.diff is saved AND non-empty
   (check \`wc -c ${outDir}/best_patch.diff\`; an empty patch is DISCARDED by verify) -> return
   the worker_result immediately. A correct result on time beats a marginally faster one delivered late.`;
}
// Minimum verified geomean improvement over the cumulative best for a round winner to be COMMITTED
// (default 2%); best verified win promotes at exit.
const MIN_IMPROVE = (() => {
  const v = parseFloat(A.min_improve != null ? A.min_improve : 0.02);
  return Number.isFinite(v) && v >= 0 ? v : 0.02;
})();
// Minimum verified speedup for a candidate to enter the round's candidate list (default 1.0 = only a
// candidate that beats the baseline is worth looking at). A knob for the same reason MIN_IMPROVE is:
// a transcription (plain Triton -> Gluon/TileLang/HIP) lands BELOW the comparator by construction, and
// at 1.0 its recovery phase is invisible -- no patch saved, no verify, `winner` null every round. The
// COMMIT gate is separate and still requires beating `cumulative` by MIN_IMPROVE, so a sub-baseline
// candidate can be TRACKED but never BANKED.
const CANDIDATE_FLOOR = (() => {
  const v = parseFloat(A.candidate_floor != null ? A.candidate_floor : 1.0);
  return Number.isFinite(v) && v > 0 ? v : 1.0;
})();
// Rendered into the Optimize prompt, where `${1.0}` would stringify to "1" and silently reword a
// prompt that has always said "geomean>1.0". Keeps the default run byte-identical.
const CANDIDATE_FLOOR_TXT = Number.isInteger(CANDIDATE_FLOOR)
  ? CANDIDATE_FLOOR.toFixed(1) : String(CANDIDATE_FLOOR);
// Relative gain over bestSeen (or cumulative on r1 when >=0) resetting noImprove (default min(MIN_IMPROVE, 0.001)).
const PROGRESS_DELTA = (() => {
  const def = Math.min(MIN_IMPROVE, 0.001);
  const v = parseFloat(A.progress_delta != null ? A.progress_delta : def);
  return Number.isFinite(v) && v > -1 ? v : def;
})();
// Budget cost of ONE `deep_explore` direction. The deep-explore engineer does far more than a single
// specialist — broad rewrite authority, its own multi-iteration measure→profile→rewrite loop — so it
// is charged more than 1 against the direction budget (default 2). It also always runs in a DEDICATED
// round (no other directions that round), enforced below.
const DEEP_COST = (() => {
  const v = parseInt(A.deep_cost != null ? A.deep_cost : 2, 10);
  return Number.isFinite(v) && v >= 1 ? v : 2;
})();
// PD gpu_ids `decode:3`: every GPU_ID passed on names the engine again.
const GPU_IDS_ARG = String(A.gpu_ids != null ? A.gpu_ids : '0').trim();
const GPU_ENGINE = (/^([\w.-]+):(?=\d)/.exec(GPU_IDS_ARG) || [])[1] || '';
const onEngine = spec => (GPU_ENGINE && spec ? `${GPU_ENGINE}:${spec}` : spec);
const GPU_IDS = GPU_ENGINE ? GPU_IDS_ARG.slice(GPU_ENGINE.length + 1) : GPU_IDS_ARG;
const GPU_LIST = GPU_IDS.split(',').map(s => s.trim()).filter(Boolean);
// Every GPU consumer gets the WHOLE pool rather than a pinned lane. gpu_lock.sh
// resolves a comma spec by flocking whichever lane is free AND idle at acquire
// time, so placement follows what work actually costs instead of an index fixed
// before the cost is known. Measured task costs span 23x on campaign20, and a
// pinned round ends with the slowest LANE, not the slowest task -- at 4-way that
// idles ~43% of lane time. Pinning is also fragile on a shared box: GPU_LIST[0]
// has no fallback when lane 0 has a foreign tenant.
// gpu_mode='pin' restores the pre-scheduler behavior (direction i pinned to GPU_LIST[i % n]).
// It exists ONLY so the scheduler can be A/B'd as a single-variable change against the arm it
// replaced; leaving it out would make the "before" arm unreachable and force the comparison to be
// made across two different scripts, where any other drift would be indistinguishable from the
// scheduler's effect. Default 'pool'.
const GPU_MODE = String(A.gpu_mode || 'pool') === 'pin' ? 'pin' : 'pool';
// Multi-GPU jobs (multi-rank ops). gpus_per_job > 1 leases any N GPUs of gpu_ids per command
// (gpu_lock.sh pool:N:<ids>); job_gpu_ids pins one fixed group (group:<ids>). Either may also come
// from op_spec.resource. Without any of them the count is what Setup found in the task's own
// test/benchmark (`detected`, see scripts/detect_gpu_requirement.py). Every GPU consumer then gets
// that one spec, so each command holds the whole group. One GPU per job leaves everything unchanged.
// Setup's finding is a static hint: one that cannot run in gpu_ids (unknown, no usable count, more
// GPUs than the pool) keeps the lane single-GPU with a warning. Only an explicit request throws.
function resolveGpuRequest(A, gpuList, detected) {
  const resource = (A.op_spec && A.op_spec.resource) || {};
  const parseIds = (name, value) => {
    const parts = String(value).split(',').map(s => s.trim()).filter(Boolean);
    if (!parts.length) throw new Error(`${name} must contain at least one GPU id`);
    if (parts.some(id => !/^\d+$/.test(id))) throw new Error(`${name} contains a non-numeric GPU id`);
    const ids = parts.map(id => String(Number(id)));
    if (new Set(ids).size !== ids.length) throw new Error(`${name} contains duplicate GPU ids`);
    return ids;
  };
  const pool = parseIds('gpu_ids', gpuList.join(','));
  const fixedValue = String(A.job_gpu_ids || '').trim() || resource.job_gpu_ids;
  const fixedIds = String(fixedValue || '').trim() ? parseIds('job_gpu_ids', fixedValue) : [];
  const explicit = A.gpus_per_job != null || resource.gpus_per_job != null || fixedIds.length > 0;
  const found = (!explicit && detected) || {};
  let foundCount = found.kind === 'scalable' ? pool.length : 1;
  let problem = '';
  if (found.kind === 'unknown') {
    problem = 'Setup found multi-GPU code in this task but could not tell how many GPUs one run needs';
  } else if (found.kind === 'fixed') {
    const n = Number(found.gpus_per_job);
    if (!Number.isSafeInteger(n) || n < 1) {
      problem = `Setup reported no usable GPU count (${found.gpus_per_job})`;
    } else if (n > pool.length) {
      problem = `Setup found ${n} GPUs per run but gpu_ids holds ${pool.length}`;
    } else {
      foundCount = n;
    }
  }
  const warning = problem ? `${problem} (${found.evidence || 'no evidence'}); running single-GPU. ` +
    'Pass gpus_per_job=<N> (or job_gpu_ids) with enough gpu_ids to run it on N GPUs.' : '';
  const countValue = A.gpus_per_job != null ? A.gpus_per_job
    : (resource.gpus_per_job != null ? resource.gpus_per_job : (fixedIds.length || foundCount));
  const countText = String(countValue).trim();
  if (!/^[1-9]\d*$/.test(countText)) throw new Error('gpus_per_job must be a positive integer');
  const gpusPerJob = Number(countText);
  if (!Number.isSafeInteger(gpusPerJob)) throw new Error('gpus_per_job is too large');
  if (fixedIds.length && fixedIds.length !== gpusPerJob) {
    throw new Error(`gpus_per_job=${gpusPerJob} does not match job_gpu_ids size ${fixedIds.length}`);
  }
  if (!fixedIds.length && gpusPerJob > pool.length) {
    throw new Error(`gpus_per_job=${gpusPerJob} exceeds gpu_ids pool size ${pool.length}; ` +
      `pass gpu_ids with at least ${gpusPerJob} GPUs`);
  }
  if (fixedIds.some(id => !pool.includes(id))) throw new Error('job_gpu_ids must be a subset of gpu_ids');
  const jobSpec = fixedIds.length ? `group:${fixedIds.join(',')}`
    : (gpusPerJob > 1 ? `pool:${gpusPerJob}:${pool.join(',')}` : '');
  return { gpusPerJob, fixedIds, jobSpec, explicit, warning };
}
// Validated now so a bad request fails before Setup; re-resolved from Setup's finding when implicit.
let GPU_RESOURCE = null;
let GPU_JOB = '';
let GPU_POOL = '';
let GPU_SINGLE = '';
function applyGpuResource(r) {
  GPU_RESOURCE = r;
  GPU_JOB = onEngine(r.jobSpec);
  GPU_POOL = GPU_JOB || onEngine(GPU_MODE === 'pin' ? GPU_LIST[0] : GPU_LIST.join(','));
  GPU_SINGLE = GPU_JOB || onEngine(GPU_LIST[0]);
}
applyGpuResource(resolveGpuRequest(A, GPU_LIST));
// A multi-GPU task delivered by the UT module (A22): set after Setup, once the GPU count is final,
// when that count is above 1 AND the task's own declaration (Setup's task_declaration) says more than
// one GPU. Only such a job gets the multi-rank prompts, receipts, lease and agent time limits; every
// other job, single- or multi-GPU, runs exactly as before. UT_TOTAL_S is its whole-UT time limit (s).
let UT_MR = false;
let UT_TOTAL_S = 0;
let TASK = A.task || '';   // mode=mega with region_ut: the UT's own description is added
const EVAL_DIR_OVERRIDE = A.eval_dir || '';
const APPLY_TO_ORIGINAL = String(A.apply_to_original != null ? A.apply_to_original : 'false');
const KERNEL_NAME_HINT = KERNEL_PATH_ORIG.replace(/\/+$/, '').split('/').pop();

// --- author mode: when there is NO existing source, write a fresh from-scratch SEED first, then optimize it.
// mode=optimize (default) keeps the exact original behavior (backward compatible). mode=author seeds
// the workspace from an op task dir (immutable oracle + frozen online kernel in baseline_src/), the
// author_engineer writes a passing seed, then the SAME optimize loop runs — always timing against the
// frozen online kernel, never against the seed's own language. KERNEL_KNOWLEDGE_DIR is the AMD authoring
// knowledge base — REFERENCE ONLY (facts/how-to, never decisions; the author always measures regardless). Default:
// sibling perf_knowledge/ so standalone runs use it too; empty if WORKFLOW_DIR is unset (no behavior change).
const MODE = String(A.mode != null ? A.mode : 'optimize').trim() || 'optimize';
const MEGA = MODE === 'mega';   // multi-rank operator: MEGA_STRATEGY below (docs/mega/LEAN.md)
const TARGET_LANGUAGE = String(A.target_language != null ? A.target_language
  : (MODE === 'mega' ? 'mega' : 'triton')).trim() || 'triton';   // the experience store keys mega entries apart
const OP_SPEC = A.op_spec || {};
// When the op will run on the CUDA/HIP-graph-captured decode path (e2e sets op_spec.cuda_graph_safe=true),
// the isolated oracle alone CANNOT catch a kernel that passes iso but host-syncs or lazily-compiles under
// graph capture — the "wins isolated, crashes serving" class (cuda_graph_capture_unsafe / NO_BINARY_FOR_GPU).
// This turns on an OPTIONAL capture+replay smoke in the verify step so that failure is caught at the cheap
// isolated stage. Unset (standalone single-kernel runs / non-graph ops) => byte-identical to before.
const REQUIRE_GRAPH_CAPTURE = !!(OP_SPEC && OP_SPEC.cuda_graph_safe === true);
// WORKLOAD ALIGNMENT (optional). When the caller supplies the real-workload shape/dtype case
// distribution, the benchmark harness benchmarks EXACTLY those (shape, dtype) cases, weights each
// by its total time contribution in the workload (weight = count * baseline_latency), and the
// optimization target becomes the time-weighted ratio-of-sums instead of an unweighted geomean.
//   workload_spec_path : path to a workload-v1 json (produced by parse_profile.py --workload-out,
//                        or hand-written). The benchmark_engineer reads it (JS can't touch FS).
//   op_spec.workload   : inline cases, same shape as a workload-v1 "kernels[].cases" list (or the
//                        full object). Takes precedence; weight_source becomes "caller".
// Both unset => unweighted behavior, byte-identical to before. Correctness ALWAYS stays on the
// frozen immutable oracle (parity vs baseline_src/, + a recorded reference_io.pt where the task dir
// came from e2e's kernel_extractor); this only shapes the PERFORMANCE measurement.
const WORKLOAD_SPEC_PATH = String(A.workload_spec_path || (OP_SPEC && OP_SPEC.workload_path) || '').trim();
const WORKLOAD_SPEC = (OP_SPEC && OP_SPEC.workload) || A.workload || null;
const HAS_WORKLOAD = !!(WORKLOAD_SPEC_PATH ||
  (Array.isArray(WORKLOAD_SPEC) && WORKLOAD_SPEC.length) ||
  (WORKLOAD_SPEC && Array.isArray(WORKLOAD_SPEC.kernels) && WORKLOAD_SPEC.kernels.length));
// PRIMARY-metric selector: prefer the time-weighted number when a workload spec is in play and the
// agent reported one; otherwise fall back to the geomean (unweighted runs => unchanged behavior).
const primSpeedup = (o) => {
  if (!o) return 0;
  const w = o.verified_weighted != null ? o.verified_weighted
          : (o.speedup_weighted != null ? o.speedup_weighted : null);
  if (HAS_WORKLOAD && Number.isFinite(w)) return w;
  const g = o.verified_geomean != null ? o.verified_geomean : o.speedup_geomean;
  return Number.isFinite(g) ? g : 0;
};
// Gate fields like `correctness` / `status` are free strings in the schemas, so an agent legitimately
// answers "PASS - 15/15 draws" and a `=== 'pass'` test silently drops a genuinely verified candidate.
// Match the leading word instead: "PASS - ..." / "passed" gate open, "FAIL"/"did not pass" stay shut.
const says = (v, w) => String(v == null ? '' : v).trim().toLowerCase().startsWith(w);
let KERNEL_KNOWLEDGE_DIR = String(A.perf_knowledge_dir ||
  (WORKFLOW_DIR ? WORKFLOW_DIR.replace(/\/[^/]*$/, '') + '/perf_knowledge' : '')).replace(/\/+$/, '');
// Expert skills = human-authored, validated kernel recipes (perf_knowledge/expert_skills/). ADVISORY
// priors only: a matched `validated` skill is a HIGH-PRIOR author/optimize candidate the planning/author
// roles reproduce, then gate by the isolated A/B vs the oracle — it NEVER overrides measurement. Default
// OFF (opt-in: pass use_expert_skills="true"). When OFF (the default) NOTHING is injected -> byte-identical
// to a build without this feature. When invoked by the e2e layer the flag + dir are passed down.
const USE_EXPERT_SKILLS_REQUESTED = String(A.use_expert_skills != null ? A.use_expert_skills : 'false') === 'true';
let USE_EXPERT_SKILLS = USE_EXPERT_SKILLS_REQUESTED;
const EXPERT_SKILLS_DIR = String(A.expert_skills_dir ||
  (KERNEL_KNOWLEDGE_DIR ? KERNEL_KNOWLEDGE_DIR + '/expert_skills' : '')).replace(/\/+$/, '');
// Only planning + authoring roles consult skills; every other role gets no injection.
const EXPERT_SKILL_ROLES = new Set(['tech_lead', 'author_engineer', 'engineer', 'deep_engineer']);
// Expected-identity isolation must apply before Setup (no CDNA skills/KB on a declared isolated run).
// Detected identity is OR'd in after director setup — do not read GFX here (TDZ).
let SKILLS_ISOLATE = gpuFamily(EXPECTED_GFX).isolate;

// --- Deep Research Agent (DRA) -------------------------------------------------------------------
// OPT-IN: a v4-native research phase that runs AFTER Profile and BEFORE the optimize loop (so the
// COMMANDMENT + baseline profile + analysis exist). The `researcher` persona extracts facts and a
// ranked set of research QUESTIONS; the script fans those out in PARALLEL (each question = one
// hang-guarded agent using native WebSearch/WebFetch), then a synthesis pass writes a ranked
// directions portfolio (deep_search.md / deep_search_brief.md / deep_search.json) into EVAL_DIR that
// the TechLead's plan_round seeds from. DEFAULT OFF: when dra_enabled is not "true" NOTHING runs and
// behavior is byte-identical to a build without this feature (existing runs unchanged).
const DRA_ENABLED = String(A.dra_enabled != null ? A.dra_enabled : 'false') === 'true';
const DRA_MAX_QUESTIONS = (() => {
  const v = parseInt(A.dra_max_questions != null ? A.dra_max_questions : 8, 10);
  return Number.isFinite(v) && v >= 1 ? v : 8;
})();
// Optional Stage 5/6 blindspot-critique pass (one more parallel research wave). Default OFF (budget).
const DRA_BLINDSPOT = String(A.dra_blindspot != null ? A.dra_blindspot : 'false') === 'true';
const DRA_MAX_BLINDSPOTS = (() => {
  const v = parseInt(A.dra_max_blindspots != null ? A.dra_max_blindspots : 4, 10);
  return Number.isFinite(v) && v >= 1 ? v : 4;
})();

// ---------------------------------------------------------------------------
// LEARNED-KNOWLEDGE SINK. Derived from WORKFLOW_DIR and nothing else, so a lane spawned by
// e2e_workflow still curates into kernel_workflow/knowledge/learned/ — e2e's learned/ is a
// separate memory owned by its own system_architect step.
//   update_experience = on (default) | off | false | none
// The bake-off dispatcher passes `off` and curates once centrally instead (N parallel lanes would
// file N near-duplicate cards for one op).
const LEARNED_DIR = `${WORKFLOW_DIR}/knowledge/learned`;
// How much of ONE round the learned KB may steer. Measured, not guessed: an arm whose planner was
// handed at most 3 matched cards and could KB-seed at most one direction reached 4.45x geomean on 16
// kernels; the same 16 under a planner that reads the whole 84-line index and picks freely reached
// 3.44x — a 22.7% regression, with the losses concentrated on kernels where the bounded arm had found
// an unusual win (one went 25.77x -> 2.15x). Both arms averaged ~3 rounds, so it was not lost rounds.
// The index-reading design is better at RECALL; what it lost was the profile-driven direction that
// nothing from the KB had touched — the per-round control. `knowledge/learned/README.md` says the KB
// must be "an accelerant, NOT a cage", and this is the line that keeps that true.
//   KB_DIR_CAP        directions per round that may draw on cards (default 1)
//   KB_COLD_DIRECTION at least one direction per round must be profile-only (default on)
// Whether the planner is being pointed at the learned KB at all. Defined HERE because this lane is
// where it is USED: the constant of this name lives in the dispatcher, and referencing it from the
// lane threw `USE_LEARNED_READ is not defined` at the first plan step of every kernel — 13 of them
// before the run was stopped. A parse test cannot catch that: the file compiles, and the reference
// only resolves when the line runs. Default ON, matching this branch's design where the tech_lead
// role reads INDEX.md unconditionally; `use_learned_kb=false` turns the budget block off with it.
let USE_LEARNED_READ = String(A.use_learned_kb != null ? A.use_learned_kb : 'true') === 'true';
const KB_DIR_CAP = Math.max(0, parseInt(A.kb_dir_cap != null ? A.kb_dir_cap : 1, 10));
const KB_COLD_DIRECTION = String(A.kb_cold_direction != null ? A.kb_cold_direction : 'true') === 'true';
let kbCapBound = 0;      // rounds where the cap actually had to strip something
const UPDATE_EXPERIENCE = String(A.update_experience != null ? A.update_experience : 'on').trim().toLowerCase() || 'on';
const UPDATE_EXPERIENCE_ON = UPDATE_EXPERIENCE !== 'off' && UPDATE_EXPERIENCE !== 'false' && UPDATE_EXPERIENCE !== 'none';
// Did the CALLER freeze this kernel through oracle_freezer? Only the bake-off dispatcher does, so this
// tells director whether a GEAK_TIMING_RECEIPT is producible at all before it gates on one. Must be an
// ARG: this file never runs Freeze itself, and a workflow script has no filesystem access to go looking.
const FROZEN_ORACLE = String(A.frozen_oracle != null ? A.frozen_oracle : 'false') === 'true';

// ---------------------------------------------------------------------------
// WARM-START (the experience KB). Before the optimize loop, search the machine-produced KB —
// addressed by canonical id on both planes — for the top-3 best patches for THIS (kernel, language,
// gfx), validate each through the SAME verify_engineer gate, and adopt the first that passes; after
// write this run's own win back.
//   on (default)      | read + validate top-3, ADOPT the first that passes.
//   reference         | read top-3 as prose only, never auto-apply.
//   return_after_read | adopt then RETURN before the optimize loop.
//   off/false/none, a STATE_DIR resume, or no arch => cold start (byte-identical to pre-feature).
const WARM_START = String(A.warm_start != null ? A.warm_start : 'on').trim().toLowerCase() || 'on';
let WARM_START_ON = WARM_START !== 'off' && WARM_START !== 'false' && WARM_START !== 'none';
if (SKILLS_ISOLATE) {
  KERNEL_KNOWLEDGE_DIR = '';
  USE_LEARNED_READ = false;
  WARM_START_ON = false;
  USE_EXPERT_SKILLS = false;
}
const WARM_START_REF_ONLY = WARM_START === 'reference';
const WARM_START_RETURN_AFTER = WARM_START === 'return_after_read';
const KB_ARTIFACTS_DIR = String(A.kb_artifacts_dir ||
  (WORKFLOW_DIR ? WORKFLOW_DIR.replace(/\/[^/]*$/, '') + '/kb_artifacts' : '')).replace(/\/+$/, '');
const EXPERIENCE_STORE = `${WORKFLOW_DIR}/scripts/experience_store.py`;
// Every candidate costs a full on-box verify to reject, so a recorded near-tie is not worth reading.
const WARM_START_MIN_SPEEDUP = Number.isFinite(parseFloat(A.warm_start_min_speedup))
  ? parseFloat(A.warm_start_min_speedup) : 1.05;
// How hard the resolver may work to map this run's kernel name onto a stored page. The name is
// layout-derived (`fused_moe_kernel` standalone, `fused_moe_kernel_task` from an e2e head extraction),
// so `exact` alone would make the head path miss its own history; `fuzzy` also accepts an op_kind.
const WARM_START_MATCH = ['exact', 'normalized', 'fuzzy'].includes(String(A.warm_start_match || '').trim())
  ? String(A.warm_start_match).trim() : 'fuzzy';
// Which PLANE the experience is READ from. Same phases, same schemas, same verify gate either way
// — only the command string differs, because the store subcommands were built to print the same
// JSON as the directory ones.
//   store (default)  a KB Store on disk, in the shape the service uses, keyed by canonical id.
//   local            the kb_artifacts/ tree, keyed by slug. The original scheme, kept as an escape
//                    hatch for a box whose store is unusable.
//
// `store` is the default because it is the SAME addressing the service uses. Two schemes side by
// side drifted — `resolve` and `resolve-remote` assembled their filter chains separately, which is
// how the keyed read lost the `--include-retired` the slug read always had. Nothing moves: the tree
// is still written (`write-remote --plane both`) and `sync-local` carries the backlog across before
// each read; the tree stays the assembly buffer and the surface a curation pass edits.
const KB_MODE = String(A.kb_mode || 'store').trim().toLowerCase() === 'local' ? 'local' : 'store';
const KB_STORE_DIR = String(A.kb_store_dir ||
  (KB_ARTIFACTS_DIR ? KB_ARTIFACTS_DIR.replace(/\/[^/]*$/, '') + '/kb_store_local' : '')).replace(/\/+$/, '');
// The key carries a rocm <major>.<minor>; on a box without /opt/rocm the measured stack is empty and
// every record would file under `unspecified`, which splits one kernel's history across two keys.
const KB_FRAMEWORK_VERSION = String(A.kb_framework_version || '').trim();
const KB_VERSION_FLAG = KB_FRAMEWORK_VERSION ? ` --framework-version ${JSON.stringify(KB_FRAMEWORK_VERSION)}` : '';
const KB_ROOT_OK = KB_MODE === 'store' ? !!KB_STORE_DIR : !!KB_ARTIFACTS_DIR;
// Whether this run may also talk to the KB Store SERVICE, on top of whichever local plane KB_MODE
// selected. `auto` (default) uses it when credentials are present and silently does not when they
// are not; `off` restores the directory-only behaviour byte for byte.
const KB_REMOTE = String(A.kb_remote || 'auto').trim().toLowerCase() === 'off' ? 'off' : 'auto';
// The credentials are NOT visible from this process. They live in the user's profile, and the
// shells these commands run in are non-interactive, so `process.env.KB_STORE_TOKEN` is empty here
// even on a box where the service is configured. Deciding the plane in JS would therefore mean
// deciding it wrong. Instead every emitted command exports its own credentials from the profile's
// two sources and then branches on what it actually got — the test happens where the answer is
// knowable. The token is read from a 0600 file into a variable, never passed in argv, because
// `ps` is world-readable on this box.
// The gateway's internal AMD CA is not in a stock container trust store, so a KB command run inside
// one fails TLS (the old workaround was `curl -k`). DETECT then heal: only when the caller has NOT
// already established trust (SSL_CERT_FILE unset) do we point urllib/requests/curl/node at the first
// readable AMD-root bundle we find. Most callers here run OUTSIDE the warm-start launcher (which sets
// these at `docker run`), so this self-heal is what keeps their KB reachable. Path-only, no CA
// content; overridable with KB_CA_BUNDLE; a no-op when SSL_CERT_FILE is already set or no bundle is
// readable (so CI and already-trusting images are byte-identical). DNS (the host has none
// in-container) is a launch concern, handled with `docker run --add-host`.
// GEAK_KB_STORE_* wins over the bare KB_STORE_* (so a host that also runs Hyperloom, which carries
// its own KB_STORE_*, can point GEAK at a distinct store); re-exported under the bare names every
// downstream reader here branches on.
const KB_ENV_PRELUDE =
  'export KB_STORE_URL="${GEAK_KB_STORE_URL:-${KB_STORE_URL:-https://global.primus-safe.amd.com/knowledge-base}}"; ' +
  'export KB_STORE_TOKEN="${GEAK_KB_STORE_TOKEN:-${KB_STORE_TOKEN:-$(cat ~/.geak_kb_token 2>/dev/null)}}"; ' +
  'if [ -z "${SSL_CERT_FILE:-}" ]; then for _ca in "${KB_CA_BUNDLE:-}" ' +
  '/shared_nfs/hyperloom/ca/amd-ca-combined.pem "$HOME/amd-extra-ca-bundle.pem"; do ' +
  '[ -n "$_ca" ] && [ -r "$_ca" ] && { export SSL_CERT_FILE="$_ca" REQUESTS_CA_BUNDLE="$_ca" ' +
  'CURL_CA_BUNDLE="$_ca" NODE_EXTRA_CA_CERTS="$_ca"; break; }; done; fi; ';
// Writing in store mode records BOTH planes in one call, so it needs both roots: the directory tree
// stays the source of truth a curation pass edits, and the store is derived from it.
const KB_WRITE_OK = KB_ROOT_OK && !!KB_ARTIFACTS_DIR;
const kebab = s => String(s || '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60);

// ---------------------------------------------------------------------------
// DEEP-MODE continuation + cross-backend / e2e-feedback hooks. ALL OPTIONAL.
// When none are passed (every normal/fast e2e run, and every standalone run) these are '' / the
// current defaults and are NEVER threaded into a prompt — so behavior is byte-identical to the
// pre-feature build. They are set ONLY by e2e_workflow's deep_mode head scheduler.
//   STATE_DIR        a STABLE dir for THIS (kernel,backend) ACROSS deep waves. When set the run
//                    RESUMES: director seeds the canonical from STATE_DIR/best (the cumulative-best
//                    code) and returns prior_state (cumulative + history) so re-invocation CONTINUES
//                    instead of restarting (no lost experience, no re-explored directions). The frozen
//                    oracle baseline (immutable unittest.py/meta.json) stays the reference, so speedups
//                    remain comparable to the TRUE baseline across waves. update_memory writes STATE.json
//                    + syncs best/ each round.
//   SHARED_KB        cross-backend blackboard file (read by plan+engineers, appended by update_memory).
//   GLOBAL_KB        run-global cross-KERNEL technique blackboard (deep): techniques that generalize
//                    across head ops/backends. Optional; unset (default/fast) => byte-identical prompts.
//   E2E_FEEDBACK     path to the latest end-to-end A/B result + problems from e2e_workflow (engaged?,
//                    cudagraph behavior, mem footprint, decode regression, e2e delta) — steers planning.
//   HARNESS_ADDENDUM path to an e2e-refined harness addendum (timing-weight / cudagraph-capture / hard
//                    constraint gates). The IMMUTABLE oracle is NEVER touched; this only refines what the
//                    perf bench emphasizes so the isolated target aligns with e2e.
//   MAX_NO_IMPROVE   consecutive non-improving rounds before stopping (default 2 = current behavior).
const STATE_DIR = String(A.state_dir || '').replace(/\/+$/, '');
const SHARED_KB = String(A.shared_kb || '').trim();
const GLOBAL_KB = String(A.global_kb || '').trim();   // run-global cross-KERNEL technique blackboard (deep)
const E2E_FEEDBACK = String(A.e2e_feedback || '').trim();
const HARNESS_ADDENDUM = String(A.harness_addendum || '').trim();
// P2 (deep continuation): on a RESUMED wave (STATE_DIR holds prior work) the cold re-derivation of
// Analyze + baseline Profile is largely redundant. INCREMENTAL_RESUME tells those two ADVISORY agents to
// load the prior roadmap/profile and return it with only delta updates instead of re-deriving from
// scratch, so each burst spends its budget on optimization ROUNDS, not re-analysis. Benchmark is NEVER
// incremental (it re-pins a fresh in-window baseline every wave \u2014 the matched-A/B correctness rail).
// Unset (default/fast / first deep burst) => spreading {} adds nothing => byte-identical prompts.
const INCREMENTAL = !!STATE_DIR && String(A.incremental_analyze || '') === 'true';
const RESUME_INPUT = INCREMENTAL ? { INCREMENTAL_RESUME: '1' } : {};
const MAX_NO_IMPROVE = Math.max(1, parseInt(A.max_no_improve != null ? A.max_no_improve : 2, 10));
// Conditional inputs: spreading {} adds NOTHING to a prompt (byte-identical) when a hook is unset.
const KB_INPUTS = {
  ...(SHARED_KB ? { SHARED_KB } : {}),
  ...(GLOBAL_KB ? { GLOBAL_KB } : {}),
  ...(E2E_FEEDBACK ? { E2E_FEEDBACK } : {}),
  ...(HARNESS_ADDENDUM ? { HARNESS_ADDENDUM } : {}),
};

// ---------------------------------------------------------------------------
// Reusable JSON-schema fragments.
// ---------------------------------------------------------------------------
const perCase = {
  type: 'array',
  items: {
    type: 'object',
    properties: {
      name: { type: 'string' },
      baseline_ms: { type: 'number' },
      optimized_ms: { type: 'number' },
      speedup: { type: 'number' },
      // Workload-alignment fields (present only when a WORKLOAD_SPEC drives the harness; absent
      // on a normal unweighted run). weight = this case's baseline time SHARE in the real workload;
      // it is the coefficient of the time-weighted metric Σweight / Σ(weight/speedup). count is
      // optional/informational (regime-attributed cases have no per-call count).
      weight: { type: 'number' },
      count: { type: 'number' },
      dims: { type: 'array', items: { type: 'array', items: { type: 'number' } } },
      dtypes: { type: 'array', items: { type: 'string' } },
      weight_source: { type: 'string' }, // trace | regime | regime_floor | prior | caller
    },
    required: ['name', 'speedup'],
  },
};
const obj = (props, required) => ({ type: 'object', properties: props, required: required || [], additionalProperties: true });

const SETUP_SCHEMA = obj({
  eval_dir: { type: 'string' }, workspace: { type: 'string' }, baseline_dir: { type: 'string' },
  kernel_name: { type: 'string' },
  device_gfx: { type: 'string' },
  device_target: { type: 'string' },
  device_name: { type: 'string' },
  physical_cu_count: { type: 'number' },
  source_files: { type: 'array', items: { type: 'string' } }, notes: { type: 'string' },
  // Frozen-baseline verdict (BOTH modes). The unittest's timing + random-value parity baseline MUST be
  // the real online kernel — the immutable baseline_src/ dir OR an importable meta.baseline_callable —
  // never kernel_src/ (the candidate's own scaffold). The director sets baseline_frozen=true after it
  // copies baseline_src/ + confirms meta.baseline_callable; the script aborts the run if neither holds.
  baseline_frozen: { type: 'boolean' }, baseline_callable: { type: 'string' },
  // GPUs one run of the task's test/benchmark needs (roles/director.md "GPU requirement").
  gpu_requirement: obj({
    kind: { type: 'string', enum: ['single', 'fixed', 'scalable', 'unknown'] },
    gpus_per_job: { type: 'number' }, evidence: { type: 'string' },
  }, ['kind']),
  // What the task itself declares, verbatim from `detect_gpu_requirement.py --declaration <task dir>`
  // (always run, also when the GPU count is explicit): its GPU count (null = none) and whole-UT limit.
  task_declaration: obj({
    required_gpu_count: { type: ['number', 'null'] }, ut_total_s: { type: 'number' },
    evidence: { type: 'array', items: { type: 'string' } },
  }, ['required_gpu_count', 'ut_total_s', 'evidence']),
  // DEEP-MODE resume only: populated by the director ONLY when STATE_DIR was provided AND a prior best
  // exists there. Lets a continued wave restore its cumulative speedup + insight/ledger history so it
  // does not re-explore dead directions. Absent (undefined) on a fresh run -> no behavior change.
  resumed: { type: 'boolean' },
  prior_state: obj({
    cumulative: { type: 'number' }, insights: { type: 'array', items: { type: 'string' } },
    ledger: { type: 'array', items: { type: 'object', additionalProperties: true } },
    bottleneck_now: { type: 'string' }, best_per_case: perCase, state_generation: { type: 'number' },
  }, []),
}, ['eval_dir', 'workspace', 'kernel_name', 'device_gfx', 'device_target', 'physical_cu_count', 'task_declaration']);

const AUTHOR_SCHEMA = obj({
  authored: { type: 'boolean' }, target_language: { type: 'string' }, correctness: { type: 'string' },
  baseline_ms: { type: 'number' }, kernel_src_path: { type: 'string' }, entry_point: { type: 'string' },
  build: { type: 'boolean' }, notes: { type: 'string' },
}, ['authored', 'correctness']);

const ANALYZE_SCHEMA = obj({
  kernel_type: { type: 'string' }, kernel_file: { type: 'string' }, entry_point: { type: 'string' },
  modifiable_files: { type: 'array', items: { type: 'string' } },
  bottleneck_guess: { type: 'string' }, roadmap_summary: { type: 'string' },
  candidate_directions: { type: 'array', items: { type: 'object', additionalProperties: true } },
  // perf_knowledge resolution (REFERENCE ONLY): the operator/language this kernel maps to in the
  // AMD perf_knowledge base, plus the most relevant card paths, so engineers read focused context
  // instead of re-navigating the whole base. Empty string / [] / null when no card applies.
  kk_operator: { type: ['string', 'null'] }, kk_language: { type: ['string', 'null'] },
  kk_refs: { type: 'array', items: { type: 'string' } },
}, ['kernel_type', 'roadmap_summary']);

const BENCH_SCHEMA = obj({
  commandment_path: { type: 'string' }, correctness_cmd: { type: 'string' },
  benchmark_cmd: { type: 'string' }, profile_cmd: { type: 'string' }, parse_hint: { type: 'string' },
  baseline_per_case: { type: 'array', items: { type: 'object', additionalProperties: true } },
  baseline_geomean_ms: { type: 'number' }, num_test_cases: { type: 'number' },
  // Workload-aligned outputs: present when a WORKLOAD_SPEC drove case selection + weights.
  // baseline_weighted_total_ms = the baseline time the weights represent (Σ weight_i in time units).
  // The metric is Σ weight_i / Σ (weight_i/speedup_i). workload_aligned flags weights are real (not 1).
  workload_aligned: { type: 'boolean' },
  baseline_weighted_total_ms: { type: 'number' },
  weights_provenance: { type: 'string' }, // e.g. "trace" | "regime" | "regime_floor" | "prior" | "caller" | "mixed"
  reliable: { type: 'boolean' }, notes: { type: 'string' },
}, ['commandment_path', 'baseline_per_case', 'baseline_geomean_ms']);

const PROFILE_SCHEMA = obj({
  bottleneck: { type: 'string' }, profiler_used: { type: 'string' }, dispatch_count: { type: 'number' },
  // The accelerator detected on-box (e.g. "MI300X / gfx942 / CDNA3, 304 CU, ~5.3 TB/s"), so the
  // roofline ceiling + grid-sizing advice downstream use the real card instead of an assumed MI300X.
  device: { type: 'string' },
  key_metrics: { type: 'object', additionalProperties: true },
  top_kernels: { type: 'array', items: { type: 'object', additionalProperties: true } },
  top_opportunities: { type: 'array', items: { type: 'string' } },
  summary_path: { type: 'string' }, shift_note: { type: 'string' },
}, ['bottleneck', 'top_opportunities']);

// --- Deep Research Agent (DRA) schemas (opt-in via args.dra_enabled) -------
// Stage 0+1/2: the researcher extracts facts and returns a ranked set of research QUESTIONS the
// script then fans out in parallel. Stages 3/4: one answer per question (run concurrently). Stage 5:
// optional blindspot critique. Stage 7: the ranked-directions portfolio + brief the planner consumes.
const RESEARCH_PLAN_SCHEMA = obj({
  facts: { type: 'object', additionalProperties: true },
  questions: {
    type: 'array',
    items: obj({
      id: { type: 'string' }, question: { type: 'string' },
      search_queries: { type: 'array', items: { type: 'string' } },
      rationale: { type: 'string' }, tests_hypothesis: { type: 'string' },
      mode: { type: 'string', enum: ['bottleneck', 'design_space'] },
      rank_score: { type: 'number' },
    }, ['question']),
  },
  notes: { type: 'string' },
}, ['questions']);

const RESEARCH_QUESTION_SCHEMA = obj({
  question_id: { type: 'string' }, question: { type: 'string' },
  mode: { type: 'string' }, tests_hypothesis: { type: 'string' },
  answer: { type: 'string' },
  status: { type: 'string', enum: ['prefer', 'deprioritize', 'reject', 'open'] },
  affected: { type: 'array', items: { type: 'string' } },
  evidence: { type: 'array', items: { type: 'object', additionalProperties: true } },
  taskgen_implications: { type: 'string' }, notes: { type: 'string' },
}, ['answer', 'status']);

const RESEARCH_BLINDSPOT_SCHEMA = obj({
  blindspots: {
    type: 'array',
    items: obj({
      description: { type: 'string' }, why_it_matters: { type: 'string' },
      follow_up_question: { type: 'string' },
    }, ['description']),
  },
}, ['blindspots']);

// Stage 7 final portfolio. `directions` is kept COMPACT here (mirrors deep_search_brief.md): the
// planner reads the brief on disk, so this structured echo is just for logging/validation.
const RESEARCH_SCHEMA = obj({
  num_questions: { type: 'number' }, num_directions: { type: 'number' },
  brief_path: { type: 'string' }, full_path: { type: 'string' }, json_path: { type: 'string' },
  directions: {
    type: 'array',
    items: obj({
      id: { type: 'string' }, title: { type: 'string' },
      specialty: { type: 'string', enum: ['algorithm', 'memory', 'compute', 'host_runtime', 'deep_explore'] },
      mechanism: { type: 'string' }, expected_upside: { type: 'string' },
      confidence: { type: 'string', enum: ['high', 'medium', 'low'] },
      rank_score: { type: 'number' },
    }, ['title']),
  },
  notes: { type: 'string' },
}, ['num_directions', 'brief_path']);

const PLAN_SCHEMA = obj({
  stop: { type: 'boolean' }, reasoning: { type: 'string' },
  directions: {
    type: 'array',
    items: obj({
      id: { type: 'string' }, title: { type: 'string' },
      specialty: { type: 'string', enum: ['algorithm', 'memory', 'compute', 'host_runtime', 'deep_explore'] },
      focus_files: { type: 'array', items: { type: 'string' } },
      expected_speedup: { type: 'number' }, prompt: { type: 'string' },
      kk_refs: { type: 'array', items: { type: 'string' } }, // optional: perf_knowledge card paths for THIS direction (REFERENCE ONLY)
      // Learned cards that SEEDED this direction, by filename. Structural attribution: the planner
      // declares what it opened, the script joins that against what the VERIFIER independently
      // measured. Declared here rather than inferred because the read path is semantic — the planner
      // reads INDEX.md and judges by meaning, so nothing downstream can reconstruct which card it
      // acted on. A citation is not a causal claim (the planner saw the profile too, and one run
      // holds no counterfactual); it is the only way a card can ever LOSE standing.
      learned_refs: { type: 'array', items: { type: 'string' } },
    }, ['id', 'title', 'specialty', 'prompt']),
  },
}, ['stop', 'directions']);

if (EVO) {
  PLAN_SCHEMA.properties.directions.items.properties.parent_id = { type: 'string' };
  PLAN_SCHEMA.properties.directions.items.properties.donor_ids = { type: 'array', items: { type: 'string' } };
}

const ENG_SCHEMA = obj({
  engineer_id: { type: 'string' }, specialty: { type: 'string' }, task: { type: 'string' },
  strategy: { type: 'string' }, speedup_geomean: { type: 'number' }, speedup_arithmetic: { type: 'number' },
  // Time-weighted ratio-of-sums vs the TRUE baseline (PRIMARY metric when workload_aligned).
  // = Σ weight_i / Σ (weight_i / speedup_i). Omitted on unweighted runs.
  speedup_weighted: { type: 'number' },
  per_case: perCase, status: { type: 'string' }, patch_file: { type: 'string' },
  measurement_valid: { type: 'boolean' },
  strategies_tried: { type: 'array', items: { type: 'string' } }, notes: { type: 'string' },
}, ['status', 'speedup_geomean', 'measurement_valid']);

const VERIFY_SCHEMA = obj({
  status: { type: 'string' }, correctness: { type: 'string' },
  verified_geomean: { type: 'number' }, verified_arithmetic: { type: 'number' },
  verified_weighted: { type: 'number' }, // time-weighted ratio-of-sums (PRIMARY when workload_aligned)
  per_case: perCase, variance_note: { type: 'string' }, notes: { type: 'string' },
  graph_safe: { type: 'string' },
}, ['status', 'verified_geomean']);

const INTEGRATE_SCHEMA = obj({
  attempted: { type: 'boolean' },
  combos_tried: { type: 'array', items: { type: 'object', additionalProperties: true } },
  best: { type: 'object', additionalProperties: true },
  improved_over_best_individual: { type: 'boolean' },
  conclusion: { type: 'string' }, notes: { type: 'string' },
}, ['attempted', 'conclusion']);

const MEMORY_SCHEMA = obj({
  insights: { type: 'array', items: { type: 'string' } },
  ledger: { type: 'array', items: { type: 'object', additionalProperties: true } },
  bottleneck_now: { type: 'string' }, suggest_next: { type: 'string' },
  state_persisted: { type: 'boolean' }, state_generation: { type: 'number' }, state_persist_note: { type: 'string' },
}, ['insights']);

const COMMIT_SCHEMA = obj({
  committed: { type: 'boolean' }, current_best_diff: { type: 'string' }, head_sha: { type: 'string' },
  preflight_failed: { type: 'boolean' }, failure_phase: { type: 'string', enum: ['preflight', 'post_apply', 'none'] },
  rollback_proven: { type: 'boolean' }, diff_export_failed: { type: 'boolean' }, note: { type: 'string' },
}, ['committed']);

// eikos v2 E1 (R4 round-4 / Astra re-review #4): the round-3 PRECOMMIT_SCHEMA + RECOVERY_SCHEMA were
// removed with the restore-and-continue recovery they served. ABORT-AND-QUARANTINE neither snapshots a
// pre-attempt reference nor dispatches a restore, so no schema is needed for the failed-commit path.

// eikos v2 E1 (R9 / Astra re-review #10, Finding 2 — SHORTEST ROUTE): the round-7/8 host-side deterministic
// commit fallback (its fixed-script dispatch, its result schema, and its observed-postcondition acceptance
// predicate) have been REMOVED. Astra reproduced that a host-side install can only ever be accepted on
// AGENT-REPORTED evidence: a patch that merely APPLIES does not prove identity with the verified candidate;
// the committed-tree equivalence was computed from the CURRENT HEAD, not a pinned verified baseline; and the
// acceptance predicate consumed the returned flags/strings — she obtained acceptance with an empty reported
// post-HEAD. Rather than build a full install proof we take her explicit shortest route: there is NO host-side
// apply/commit path anymore. An unconfirmed commit is QUARANTINED + RETAINED (the verified winner stays
// recoverable) and is never installed from self-reported evidence, so no commit-fallback schema is needed.

const REPORT_SCHEMA = obj({
  final_speedup_geomean: { type: 'number' }, final_speedup_arithmetic: { type: 'number' },
  final_speedup_weighted: { type: 'number' }, // time-weighted ratio-of-sums (PRIMARY when workload_aligned)
  rounds: { type: 'number' }, budget_used: { type: 'number' },
  report_path: { type: 'string' }, final_patch: { type: 'string' }, per_case: perCase,
  final_patch_bytes: { type: 'number' }, has_material_diff: { type: 'boolean' },
}, ['final_speedup_geomean', 'report_path', 'final_patch']);

const UPDATE_EXPERIENCE_SCHEMA = obj({
  action: { type: 'string' },      // created | merged | skipped
  card_path: { type: 'string' },   // path under knowledge/learned/, or "" if nothing distilled
  key: { type: 'string' }, note: { type: 'string' },
}, []);

const VALIDATE_SCHEMA = obj({
  kernel_name: { type: 'string' },
  director_verified_speedup_geomean: { type: 'number' },
  director_verified_speedup_arithmetic: { type: 'number' },
  director_verified_speedup_weighted: { type: 'number' }, // PRIMARY when workload_aligned
  tech_lead_reported_speedup_geomean: { type: 'number' },
  validation_status: { type: 'string' }, correctness: { type: 'string' },
  // clean | host_bound | unprimed | unknown | not_applicable. Declared so the relaying agent has no
  // reason to drop it -- the gate calls it REQUIRED so a speedup never travels downstream unlabelled.
  timing_basis: { type: 'string' },
  per_case: perCase, applied_to_original: { type: 'string' },
  arbitration_note: { type: 'string' }, final_patch: { type: 'string' },
  final_patch_bytes: { type: 'number' }, has_material_diff: { type: 'boolean' },
}, ['director_verified_speedup_geomean', 'validation_status']);

// ---------------------------------------------------------------------------
// Multi-rank receipts (A01). In a UT-module multi-GPU task (UT_MR) every rank of the UT times the
// case, and one merged number hides how the ranks were aligned and which rank set the pace. These
// variants replace BENCH/REPORT/VALIDATE_SCHEMA only in such a job; any other call still passes
// the objects above, unchanged. The receipt has the shape of the UT's own GEAK_TIMING_RECEIPT
// (geak_timing_receipt/v2): {world_size, alignment, cases: {<sig>: {baseline: {ms, rank_ms},
// current: {ms, rank_ms}}}}; an older multi-rank UT's per_rank_us/step_us/alignment map onto it.
// ---------------------------------------------------------------------------
const rankArr = { type: 'array', items: { type: 'number' } };
// One leg of one case: the merged time (per sample the slowest rank, then the median) + each rank's
// when the UT reports them (null when it reports only the merged time).
const rankLeg = obj({ ms: { type: 'number' }, rank_ms: { type: ['array', 'null'], items: { type: 'number' } } }, ['ms']);
const timingReceipt = {
  type: ['object', 'null'],
  properties: {
    version: { type: 'string' }, world_size: { type: 'number' }, source: { type: 'string' },
    alignment: { type: ['object', 'null'], additionalProperties: true },
    cases: { type: 'object', additionalProperties: obj({ baseline: rankLeg, current: rankLeg }, ['baseline']) },
  },
  required: ['world_size', 'cases'],
  additionalProperties: true,
};
const perCaseMR = {
  ...perCase,
  items: {
    ...perCase.items,
    properties: {
      ...perCase.items.properties,
      // Each rank's time for this case (ms, rank order) and how the ranks were aligned before every
      // sample and merged into baseline_ms / optimized_ms.
      baseline_rank_ms: rankArr, optimized_rank_ms: rankArr,
      alignment: { type: 'object', additionalProperties: true },
    },
  },
};
const BENCH_SCHEMA_MR = obj({
  ...BENCH_SCHEMA.properties,
  // rank_ms / alignment are REQUIRED but nullable: null says the UT gave no per-rank time or no
  // alignment method for the case (then reliable=false), instead of one merged time copied per rank.
  baseline_per_case: { type: 'array', items: obj({
    name: { type: 'string' }, latency_ms: { type: 'number' },
    rank_ms: { type: ['array', 'null'], items: { type: 'number' } },
    alignment: { type: ['object', 'null'], additionalProperties: true },
  }, ['name', 'latency_ms', 'rank_ms', 'alignment']) },
  rank_timing_source: { type: 'string' },
}, [...BENCH_SCHEMA.required, 'reliable']);
const REPORT_SCHEMA_MR = obj({ ...REPORT_SCHEMA.properties, per_case: perCaseMR, timing_receipt: timingReceipt },
  REPORT_SCHEMA.required);
const VALIDATE_SCHEMA_MR = obj({ ...VALIDATE_SCHEMA.properties, per_case: perCaseMR, timing_receipt: timingReceipt },
  [...VALIDATE_SCHEMA.required, 'timing_receipt']);
// The consumer check for all three places (Benchmark record, director receipt, lane return). A merged
// time on every timed case is required; each rank's time and the alignment method are recorded when
// the UT reports them, and their absence is a note, not a failure (a hand-written UT may report only
// the merged, slowest-rank time). benchRankGap / receiptGap return the hard gap ('' when none);
// benchRankNote / receiptNote name what per-rank detail is missing ('' when complete).
const timeOk = (x) => typeof x === 'number' && Number.isFinite(x) && x > 0;
const rankTimesOk = (a, ranks) => Array.isArray(a) && a.length === ranks && a.every(timeOk);
const alignmentOk = (a) => !!a && typeof a === 'object' && !Array.isArray(a) && Object.keys(a).length > 0;
const legGap = (leg, ranks, what) => !leg || !rankTimesOk(leg.rank_ms, ranks) ? `no per-rank ${what} times`
  : !timeOk(leg.ms) ? `no merged ${what} time (ms)` : '';
function benchRankGap(cases) {
  if (!Array.isArray(cases) || !cases.length) return 'no baseline case was recorded';
  for (const c of cases) {
    const name = c && c.name != null ? c.name : '?';
    if (!c || !timeOk(c.latency_ms)) return `baseline case ${name} has no merged time (latency_ms)`;
  }
  return '';
}
function benchRankNote(cases, ranks) {
  const noRanks = [], noAlign = [];
  for (const c of Array.isArray(cases) ? cases : []) {
    const name = c && c.name != null ? c.name : '?';
    if (!c || !rankTimesOk(c.rank_ms, ranks)) noRanks.push(name);
    if (!c || !alignmentOk(c.alignment)) noAlign.push(name);
  }
  return [noRanks.length ? `no per-rank times (rank_ms of ${ranks}) for case(s) ${noRanks.join(', ')}` : '',
    noAlign.length ? `no alignment method for case(s) ${noAlign.join(', ')}` : ''].filter(Boolean).join('; ');
}
function receiptGap(receipt, ranks, needCurrent) {
  if (!receipt || typeof receipt !== 'object') return 'no timing_receipt';
  if (Number(receipt.world_size) !== ranks) return `timing_receipt world_size is ${receipt.world_size}, not ${ranks}`;
  const cases = receipt.cases && typeof receipt.cases === 'object' ? Object.entries(receipt.cases) : [];
  if (!cases.length) return 'timing_receipt has no timed case';
  for (const [sig, c] of cases) {
    if (!c || !c.baseline || !timeOk(c.baseline.ms)) return `case ${sig} has no merged baseline time (ms)`;
    const cur = c.current || c.candidate;
    if (needCurrent && (!cur || !timeOk(cur.ms))) return `case ${sig} has no merged candidate time (ms)`;
  }
  return '';
}
function receiptNote(receipt, ranks, needCurrent) {
  if (!receipt || typeof receipt !== 'object') return '';
  const notes = alignmentOk(receipt.alignment) ? [] : ['no alignment method'];
  const cases = receipt.cases && typeof receipt.cases === 'object' ? Object.entries(receipt.cases) : [];
  for (const [sig, c] of cases) {
    if (legGap(c && c.baseline, ranks, 'baseline')) notes.push(`case ${sig}: no per-rank baseline times`);
    if (needCurrent && legGap(c && (c.current || c.candidate), ranks, 'candidate'))
      notes.push(`case ${sig}: no per-rank candidate times`);
  }
  return notes.join('; ');
}
// The Benchmark's complete baseline record in receipt shape: what the lane returns when the director's
// own receipt is missing or incomplete, so the baseline receipt survives a failed validation.
function benchReceipt(cases, ranks, source) {
  return {
    world_size: ranks,
    source: `Benchmark baseline_per_case${source ? ` (${source})` : ''}`,
    alignment: cases[0].alignment ?? null,
    cases: Object.fromEntries(cases.map((c) => [String(c.name),
      { baseline: { ms: c.latency_ms, rank_ms: c.rank_ms ?? null } }])),
  };
}

// Warm-start resolver output = experience_store.py `resolve` JSON, verbatim.
const WARMSTART_RESOLVE_SCHEMA = obj({
  read_reason: { type: 'string' }, slug: { type: 'string' },
  // What this run's name derived to vs the page actually served, so a surprising match is visible.
  requested_slug: { type: 'string' }, match_tier: { type: 'string' },
  // store mode only: the key the candidates came from. Declared rather than left to
  // additionalProperties so the agent relaying this JSON has no reason to drop it.
  canonical_id: { type: 'string' },
  // Which of the keyed read's planes answered ("remote" | "local"). Both are addressed by canonical
  // id, so this is the ONLY field telling them apart — and the attest step picks its flags from it.
  read_plane: { type: 'string' },
  // Same kernel, another language: the wrong target_language was passed, not an empty store.
  other_language_pages: { type: 'array', items: { type: 'string' } },
  filtered: obj({
    total: { type: 'number' }, retired: { type: 'number' }, below_min_speedup: { type: 'number' },
    same_direction_collapsed: { type: 'number' }, demoted_by_hint: { type: 'number' },
    // The caveat on every number above: the service pages `--scan` rows, so a saturated read
    // describes a prefix of the page and reads identically to a thin page.
    scanned: { type: 'number' }, scan_saturated: { type: 'boolean' },
  }),
  candidates: {
    type: 'array',
    items: obj({
      rank: { type: 'number' }, slug: { type: 'string' }, speedup: { type: 'number' },
      exp_dir: { type: 'string' }, arch: { type: 'string' },
      // Declared for the same reason canonical_id is: without it the attest step below has no
      // address to write this run's verdict back to.
      session_id: { type: 'string' },
      patch_path: { type: 'string' }, prose_path: { type: 'string' },
      strategy: { type: 'string' }, status: { type: 'string' },
      // direction = the IDEA (one rank each). comparable=false: recorded on a different bench key
      // than rank 1's, so the order between them is a prior only.
      direction: { type: 'string' }, bench_key: { type: 'string' }, comparable: { type: 'boolean' },
    }, ['rank', 'patch_path']),
  },
}, ['read_reason']);
// Warm-start writer output = experience_store.py `write` JSON, verbatim. written=false with reason
// "duplicate_impl" is a success: the store already held this code and counted a reproduction.
const WARMSTART_WRITE_SCHEMA = obj({
  written: { type: 'boolean' }, reason: { type: 'string' }, slug: { type: 'string' },
  dir: { type: 'string' }, speedup: { type: 'number' },
  reproduced: { type: 'string' }, reproductions: { type: 'number' },
  // store mode only: where the same result landed on the KB plane. `replaced` says which of the
  // two outcomes it was — a new candidate under the key, or this patch's own one measured again.
  remote: obj({
    written: { type: 'boolean' }, reason: { type: 'string' }, canonical_id: { type: 'string' },
    session_id: { type: 'string' }, champion: { type: 'boolean' }, replaced: { type: 'boolean' },
  }),
}, ['written']);

// ---------------------------------------------------------------------------
// Prompt helpers. Every agent reads its role file from WORKFLOW_DIR and the
// relevant knowledge files itself; the script only passes paths + JSON inputs.
// ---------------------------------------------------------------------------
const cfg = (o) => Object.entries(o).map(([k, v]) =>
  `- ${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`).join('\n');

// --- Hung-agent guard ------------------------------------------------------
// An agent LLM call that HANGS (no response, no terminal error) blocks a
// parallel()/pipeline() round-barrier forever (observed: engineer agents frozen
// mid-turn wedged the whole optimize round for >30min). The harness resolves
// terminal API errors to null but NOT an indefinite hang. So bound every agent()
// call: if it has not returned after AGENT_TIMEOUT_MS, resolve it to null (which
// every .filter(Boolean)/null-check downstream already tolerates) and let the
// round proceed. VERY generous default (3h): a true hang never returns, so this only fires on a
// hang, NEVER on a legitimately-long agent. Inner agents include benchmark/profile/verify that build
// (hipcc/ninja) and run benches, plus the LLM-heavy optimize engineers (the ones observed hanging).
// On a prepared extract UT one full run takes 20-40 min, so a MOE verify (one run + patch/build/
// correctness) plus a wait for another lane's GPU lock is ~95 min; a non-weighted UT still runs 3x
// in benchmark setup (~135 min). 60min killed every such lane (GEAK #606). Keep it under the
// standalone runtime's 4h spawn backstop (run_workflow.mjs), which must stay the longer of the two.
// Cache keys (prompt, opts) are unchanged so resume still works. Falls back to raw agent() if
// setTimeout is unavailable. args.agent_timeout_ms=0 disables.
// API-FAULT TOLERANCE: a transient API failure (gateway 4xx/5xx, rate-limit, dropped connection, the
// model API going down mid-run) must NOT crash the whole workflow. agentT retries the call up to
// AGENT_RETRIES times on a thrown API/agent error, then resolves to null (every .filter(Boolean)/
// null-check downstream — incl. the Director validate + final report — already degrades on null rather
// than exiting). A timeout (hang) resolves null immediately and is NOT retried (a real hang would just
// burn another full timeout window). args.agent_retries tunes the count. If the failure is PERSISTENT
// (e.g. an auth/header requirement the client doesn't send), retries are exhausted then the run
// degrades — re-run with Workflow({resumeFromRunId}) once the client/API is fixed; cached agent results
// make resume cheap.
const AGENT_TIMEOUT_MS = parseInt(A.agent_timeout_ms != null ? A.agent_timeout_ms : 10800000, 10);
// The wait limit agentT applies: AGENT_TIMEOUT_MS, widened after Setup only for a UT-module multi-GPU
// task (UT_MR) so that an agent's up to 3 full UT runs + 2 fit (Benchmark runs an unweighted UT 3
// times, a weighted oracle once); 0 (off) stays off. For such a task the limit can exceed the
// standalone runtime's 4h spawn backstop named above; the backstop then ends the agent first, so
// start that runtime with --agent-timeout-ms at or above the wait limit the lane logs.
let AGENT_WAIT_MS = AGENT_TIMEOUT_MS;
const AGENT_RETRIES = Math.max(1, parseInt(A.agent_retries != null ? A.agent_retries : 4, 10));
// Labels whose agent the guard gave up on. The agent is still running; stopAfterTimeout() reads this.
const TIMED_OUT_LABELS = new Set();
// GEAK-ABLATION-ARMS-v1 (B6): registered mechanical dispatches are folded into the NEXT
// agent instead of getting an agent of their own. In the historical Qwen3 run the
// storage-reclaim agent -- whose whole job is to run one fixed bash command -- cost
// 152 calls across 8 agents ($13.90), because every one of them paid the full
// bootstrap floor and then held a conversation. Folding removes the dispatch; the
// command still runs, verbatim, as the next agent's first action.
const ABLATION_ARM = String(A.ablation_arm || '').trim().toUpperCase();
const ABL_B6 = ABLATION_ARM === 'B6';
const ABL_PENDING = [];
const ABL_DRAINED = [];
function ablDrainPrelude() {
  if (!ABL_PENDING.length) return '';
  const cmds = ABL_PENDING.splice(0, ABL_PENDING.length);
  for (const c of cmds) ABL_DRAINED.push(c);
  return '## FIRST, run these registered maintenance commands EXACTLY as written, then continue with your task.\n' +
    cmds.map((c) => '```bash\n' + c + '\n```').join('\n') + '\n\n';
}

// LLM token+time accounting (PURELY ADDITIVE; args.llm_stats="false" makes it a no-op).
// DELIBERATELY NO TIMESTAMPS: Date.now()/new Date() are unavailable in workflow scripts. Every
// duration in the report comes from the transcripts (scripts/llm_ledger.py); this records only the
// role/phase/attempt identity of each agent call so the ledger attributes tokens to the right agent.
const LLM_STATS = String(A.llm_stats != null ? A.llm_stats : 'true').trim().toLowerCase() !== 'false';
const LLM_TL = { schema: 'geak.agent_timeline/1', workflow: 'kernel_lane', events: [], nested: [] };
const TL_ROLE_RE = /You are the ([A-Za-z0-9_.\-]+)\.\s*PHASE=([A-Za-z0-9_.\-]+)\./;
// Called AT DISPATCH (before the await) so LLM_TL.events is in dispatch order, not completion order.
// Returns the event so the caller flips `ok` once the attempt resolves (null when off).
function tlAgent(prompt, o, attempt, dispatchId) {
  if (!LLM_STATS) return null;
  const m = TL_ROLE_RE.exec(String(prompt || ''));
  const e = {
    seq: LLM_TL.events.length,
    phase: (o && o.phase) || '',
    label: (o && o.label) || 'agent',
    role: m ? m[1] : '',
    sub_phase: m ? m[2] : '',
    attempt: attempt,
    ok: false,
  };
  // NIT (Astra re-review #6): thread the router's host dispatch id into the timeline event so the
  // abort receipt_ref (keyed on dispatch_id) is reachable END-TO-END — a post-mortem can match
  // commit_failure.receipt_ref.dispatch_id to THIS event's dispatch_id in the persisted agent_timeline/
  // ledger geak_report.py renders, closing "reachable by dispatch id". Set ONLY when a routed dispatch id
  // is present: a non-routed call (routing=false, or a router's own carrier) passes none, so the event
  // stays BYTE-IDENTICAL to before — routing-off timeline parity preserved; __routeReduce untouched.
  if (dispatchId != null) e.dispatch_id = dispatchId;
  LLM_TL.events.push(e);
  return e;
}

// --- Expt-3 cost ladder: route EVERY agent scope to the lowest sufficient model.
// The POLICY is e2e_workflow/routing/SKILL.md; this region is what ENFORCES it. OFF unless A.routing is
// truthy (or GEAK_ROUTING=1 for a harness) -> agentT() never consults it -> the run is BYTE-IDENTICAL to
// a non-routing build. Reversible via git on expt/3-routing.
//   brain    director:* / tech_lead:*         -> Opus 5.5, fixed (planning, decomposition, adjudication)
//   helper   the fixed-script scopes below    -> Haiku 4.5, fixed (their schema is the check)
//   decider  route:* (the classifier itself)  -> Sonnet 5.5, fixed, never itself classified (no recursion)
//   worker   every other scope                -> classified once by the decider, then moved UP the ladder
//            only on a DETERMINISTIC failure: Haiku 4.5 -> Sonnet 5.5 -> Opus 5.5. Opus 4.6 is not a lane: it
//            costs more than Opus 5.5 on every price bucket (input, cache write, cache read, output).
// Keys = `${phase}` + U+0000 + labelPrefix (everything before the first space), so dynamic round/tag
// suffixes collapse to one stable scope identity.
// <<ROUTING-INLINE-START>>
const ROUTE_LANES = ['claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5'];
const ROUTE_LANE_OF = { small: 0, medium: 1, high: 2, escalate: 2 };
const ROUTE_TOP = ROUTE_LANES.length - 1;
const ROUTE_MODEL_BRAIN = ROUTE_LANES[ROUTE_TOP];
const ROUTE_MODEL_DECIDER = ROUTE_LANES[1];
const ROUTE_MODEL_CHEAP = ROUTE_LANES[0];
const ROUTE_BRAIN_ROLES = ['director', 'tech_lead'];
const ROUTE_SEP = String.fromCharCode(0);   // scope-key separator: textual in source, U+0000 at runtime
const ROUTE_TIER_MAP = (function () {
  const m = {};
  // Deterministic fixed-script helpers in the light knn lane (schema-forced, low reasoning):
  m['Optimize' + ROUTE_SEP + 'clock'] = ROUTE_MODEL_CHEAP;            // clock ${tag} (effort:'low', CLOCK_SCHEMA)
  m['Optimize' + ROUTE_SEP + 'storage:reclaim'] = ROUTE_MODEL_CHEAP; // storage:reclaim r${round}
  m['WarmStart' + ROUTE_SEP + 'warm_start:resolve'] = ROUTE_MODEL_CHEAP; // warm_start:resolve
  return m;
})();
const ROUTING_ON = (function () {
  // kernel_lane runs ONLY as a native-Workflow child lane (no `process`); A.routing is forwarded in from
  // the parent (e2e_workflow.js / kernel_workflow.js), so it is the single enable source here. The
  // GEAK_ROUTING env fallback for a standalone harness lives on the top-level e2e_workflow.js copy;
  // reading process.env here would be dead on the native host AND a native-forbidden construct the
  // conformance guard rejects (evo/tests/test_dispatch.py::test_lane_script_uses_no_native_forbidden_constructs).
  const a = String(A.routing != null ? A.routing : '').trim().toLowerCase();
  return a === 'true' || a === '1' || a === 'on';   // anything else (incl. unset) stays OFF — default-OFF
})();
// Thresholds and caps. CODE owns them: the decider never sees or moves them. Each is a per-run arg so an
// operator-approved proposal from route_review.py applies without a code change.
function __routeNum(v, d) { const x = Number(v); return v != null && v !== '' && Number.isFinite(x) ? x : d; }
const ROUTE_CONF_ESCALATE = __routeNum(A.route_conf_escalate, 0.70);
const ROUTE_MAX_FAILS_PER_LANE = Math.max(1, __routeNum(A.route_max_retries_per_lane, 3));
// Worker dispatches on the top lane (Opus 5.5) per run: no cap unless route_max_top_escalations is set
// (null = none). With a cap, a capped dispatch runs one lane down. Never compare null numerically.
const ROUTE_MAX_TOP_DISPATCHES = (function () {
  const x = __routeNum(A.route_max_top_escalations, null);
  return x == null ? null : Math.max(0, x);
})();
const ROUTE_MAX_OUTPUT_TOKENS = Math.max(0, __routeNum(A.route_max_output_tokens, 1000000));
// Per-scope starting floors, {scope: lane 0..2} — the ONLY thing route_review.py proposes changing.
const ROUTE_FLOORS = (function () {
  let f = A.route_floors;
  if (typeof f === 'string') { try { f = JSON.parse(f); } catch (e) { f = null; } }
  return (f && typeof f === 'object') ? f : {};
})();
// Decider backend. 'sonnet' is the only one wired here. 'jev' is a reserved slot: the Jev router lives on
// feat/geak-jev and, as of 2026-09-28, the gateway refuses every Jev request, so asking for it falls back.
const ROUTE_DECIDER = String(A.route_decider || 'sonnet').trim().toLowerCase();
const ROUTE_DECISION_SCHEMA = {
  type: 'object',
  properties: {
    complexity: { type: 'string', enum: ['small', 'medium', 'high', 'escalate'] },
    action: { type: 'string', enum: ['continue', 'retry', 'verify', 'escalate', 'complete'] },
    scope_drift: { type: 'boolean' },
    confidence: { type: 'number', minimum: 0, maximum: 1 },
    risk_flag: { type: 'string', enum: ['none', 'security', 'data_loss'] },
  },
  required: ['complexity', 'action', 'scope_drift', 'confidence', 'risk_flag'],
  additionalProperties: false,
};
const __routeLadder = {};   // scope -> { lane, fails, pending, evidence, why, decision }
const __routeAudit = [];    // every decision, dispatch, failure and skip, in order
let __routeTopUsed = 0;
let __routeKilled = false;
let __routeJevWarned = false;

function __routeLabelPrefix(label) {
  const s = String(label == null ? '' : label);
  const sp = s.indexOf(' ');                // colon is part of static identity; a space starts dynamic text
  return sp >= 0 ? s.slice(0, sp) : s;
}
// Ladder identity. Coarser than the dispatch label, finer than its prefix: `eng d3:memory` and
// `eng d7:memory` share one ladder ('eng:memory'), `eng d3:compute` gets its own.
function __routeScope(label) {
  const parts = String(label == null ? '' : label).split(' ');
  const rest = parts[1] || '';
  const c = rest.indexOf(':');
  return c >= 0 ? parts[0] + ':' + rest.slice(c + 1) : parts[0];
}
// Static part. A model for brain / helper / decider scopes; undefined for a worker (which __routePick
// classifies). OFF -> undefined everywhere.
function __routeModel(opts) {
  if (!ROUTING_ON) return undefined;
  const pfx = __routeLabelPrefix(opts && opts.label);
  if (pfx.indexOf('route:') === 0) return ROUTE_MODEL_DECIDER;
  if (ROUTE_BRAIN_ROLES.indexOf(pfx.split(':')[0]) >= 0) return ROUTE_MODEL_BRAIN;
  return ROUTE_TIER_MAP[((opts && opts.phase) || '') + ROUTE_SEP + pfx];
}
function __routeValid(d) {
  return !!d && typeof d === 'object' && ROUTE_LANE_OF[d.complexity] != null &&
    typeof d.confidence === 'number' && d.confidence >= 0 && d.confidence <= 1 &&
    ['none', 'security', 'data_loss'].indexOf(d.risk_flag) >= 0 &&
    ['continue', 'retry', 'verify', 'escalate', 'complete'].indexOf(d.action) >= 0 &&
    typeof d.scope_drift === 'boolean';
}
// Pure: (previous ladder state, decider answer) -> next state. `confidence` is always the decider's
// estimate that the CURRENT lane finishes the task correctly (Haiku for a scope not yet tried), so one
// gate serves both moments:
//   first sight    stay on SMALL unless confidence < gate, then take the classified lane. The task has
//                  to prove it deserves more; an invalid answer proves nothing -> SMALL.
//   after failure  move up ONE lane if confidence < gate, or this lane has failed MAX times, or a
//                  risk_flag is raised. Otherwise retry on the same lane.
function __routeStep(st, d, scope) {
  const ok = __routeValid(d);
  const floor = Math.max(0, Math.min(ROUTE_TOP, __routeNum(ROUTE_FLOORS[scope], 0)));
  if (!st) {
    const want = ok && d.confidence < ROUTE_CONF_ESCALATE ? ROUTE_LANE_OF[d.complexity] : 0;
    const lane = Math.max(floor, want);
    const why = !ok ? 'decider gave no valid answer -> default SMALL'
      : want ? `classified ${d.complexity}; small-lane confidence ${d.confidence} < ${ROUTE_CONF_ESCALATE}`
      : `classified ${d.complexity}; small-lane confidence ${d.confidence} >= ${ROUTE_CONF_ESCALATE} -> SMALL`;
    return { lane, fails: 0, pending: false, evidence: '', decision: ok ? d : null,
             why: floor > want ? `${why}; raised to floor ${floor}` : why };
  }
  const reasons = [];
  if (st.fails >= ROUTE_MAX_FAILS_PER_LANE) reasons.push(`${st.fails} failures on this lane`);
  if (ok && d.confidence < ROUTE_CONF_ESCALATE) reasons.push(`confidence ${d.confidence} < ${ROUTE_CONF_ESCALATE}`);
  if (ok && d.risk_flag !== 'none') reasons.push(`risk_flag=${d.risk_flag}`);
  const up = reasons.length > 0 && st.lane < ROUTE_TOP;
  return { lane: up ? st.lane + 1 : st.lane, fails: up ? 0 : st.fails, pending: false,
           evidence: st.evidence, decision: ok ? d : null,
           why: up ? 'escalate: ' + reasons.join('; ')
             : (ok ? 'retry on the same lane' : 'decider gave no valid answer -> retry on the same lane') };
}
function __routeSessionSpent() {
  try { return (typeof budget !== 'undefined' && budget && typeof budget.spent === 'function') ? budget.spent() : null; }
  catch (e) { return null; }
}
// budget.spent() is the whole SESSION's running output-token total, not this run's: a probe on
// 2026-09-28 read 4,727,204 before the lane began, and an absolute cap tripped on the first worker.
// So the cap applies to growth since this lane started. Anything else the session spends meanwhile
// (the launching conversation, another workflow) still counts: the switch can trip early, never late.
const ROUTE_SPENT_AT_START = __routeSessionSpent();
function __routeSpent() {
  const now = __routeSessionSpent();
  return now == null ? null : now - (ROUTE_SPENT_AT_START || 0);
}
// Kill switch. The only spend a workflow script can see is output tokens (budget.spent()); dollars are
// settled afterwards by the ledger. Once tripped it stays tripped: no new round, no new worker dispatch.
// Brain dispatches still run so the report and Director validation are not lost.
function __routeOverBudget() {
  if (__routeKilled) return true;
  if (!ROUTE_MAX_OUTPUT_TOKENS) return false;
  const s = __routeSpent();
  if (s != null && s >= ROUTE_MAX_OUTPUT_TOKENS) {
    __routeKilled = true;
    __routeAudit.push({ event: 'kill_switch', spent_output_tokens: s, cap: ROUTE_MAX_OUTPUT_TOKENS });
    log(`  [route] KILL SWITCH: ${s} output tokens since this lane started >= cap ${ROUTE_MAX_OUTPUT_TOKENS} — no new rounds or worker dispatches.`);
  }
  return __routeKilled;
}
async function __routeClassify(p, o, scope, st) {
  if (ROUTE_DECIDER !== 'sonnet' && !__routeJevWarned) {
    __routeJevWarned = true;
    log(`  [route] decider '${ROUTE_DECIDER}' is not wired on this branch — using Sonnet 5.5.`);
  }
  const cur = st ? st.lane : 0;
  const ph = String((o && o.phase) || 'Route').replace(/[^A-Za-z0-9_.-]/g, '') || 'Route';
  const ev = st && st.evidence ? `\nLAST ATTEMPT on ${ROUTE_LANES[cur]} FAILED its deterministic check: ${st.evidence}\n` : '';
  const q = `You are the route_classifier. PHASE=${ph}.
Do not use any tools and do not open any file. Answer only from the text below, as StructuredOutput.
Decide how capable a model this task needs. Most tasks are smaller than they look.
- complexity: small = scripted, mechanical or schema-shaped; medium = bounded work with a clear check;
  high = open-ended engineering or debugging; escalate = only a frontier model can do it.
- confidence: 0..1, how likely ${ROUTE_LANES[cur]} is to finish this task correctly on its next attempt.
- action: what should happen next (continue | retry | verify | escalate | complete).
- scope_drift: true if the task, or the failed attempt, has wandered outside what was asked.
- risk_flag: security or data_loss if the work touches either, else none.

SCOPE: ${scope}
${ev}TASK (first 1500 characters):
${String(p == null ? '' : p).slice(0, 1500)}`;
  const run = typeof agentT === 'function' ? agentT : agent;
  try {
    return await run(q, { phase: (o && o.phase) || '', label: `route:classify ${scope}`, effort: 'low',
                          schema: ROUTE_DECISION_SCHEMA });
  } catch (e) { return null; }
}
// The whole decision for one dispatch. Returns { model } to override, {} to leave the pinned model,
// or { skip: true } when the kill switch has tripped.
async function __routePick(p, o) {
  const fixed = __routeModel(o);
  if (fixed) return { model: fixed };
  const scope = __routeScope(o && o.label);
  if (__routeOverBudget()) {
    __routeAudit.push({ event: 'skip', scope, label: (o && o.label) || '' });
    return { skip: true, scope };
  }
  if (ROUTE_EIKOS_ON) return __routeEikosPick(p, o, scope);
  if (ROUTE_P1_ON) return __p1Pick(p, o, scope);   // eikos v2 E1: gated, OFF by default (route_decider=p1 only)
  let st = __routeLadder[scope];
  if (!st || st.pending) {                   // classify once; RE-classify only after a failed cycle
    const d = await __routeClassify(p, o, scope, st);
    st = __routeStep(st, d, scope);
    __routeLadder[scope] = st;
    __routeAudit.push({ event: 'decide', scope, lane: st.lane, why: st.why, decision: st.decision });
  }
  let lane = st.lane, capped = false;
  // eikos v2 E1 (bug 4): snapshot the top-lane quota BEFORE the live dispatch consumes it, so the P1
  // shadow reduces on the SAME pre-dispatch state the live pick saw (reading it afterwards manufactures
  // a `live=Opus / shadow=defer` disagreement when the live pick took the last unit).
  const __p1TopUsedPre = __routeTopUsed;
  if (lane === ROUTE_TOP) {
    if (ROUTE_MAX_TOP_DISPATCHES != null && __routeTopUsed >= ROUTE_MAX_TOP_DISPATCHES) { lane = ROUTE_TOP - 1; capped = true; }
    else __routeTopUsed++;
  }
  __routeAudit.push({ event: 'dispatch', scope, label: (o && o.label) || '', phase: (o && o.phase) || '',
                      model: ROUTE_LANES[lane], capped });
  // eikos v2 E1 (bugs 3,4): pass the model ACTUALLY dispatched (ROUTE_LANES[lane], post quota-downgrade)
  // and the pre-dispatch quota snapshot; __p1Shadow records the dispatched model for the outcome hook.
  // eikos v2 E1 (R1): issue an IMMUTABLE per-dispatch shadow record for THIS sonnet dispatch, keyed by a
  // host-issued dispatch id, and return the id so the outcome path binds back to the model ACTUALLY
  // dispatched here (not a later same-scope dispatch's mutable last_dispatch_model). This mirrors the
  // eikos/live-P1 per-dispatch binding; it is P1-shadow observability and never alters the legacy ladder
  // (`__routeLadder[scope]` still keys only on scope, exactly as before) or the live pick above.
  // eikos v2 E1 (R8 / Astra re-review #9 item 5): CREATE the per-dispatch id so the Sonnet-carrier
  // dispatch record binds to the model ACTUALLY dispatched here. Pure telemetry — it does NOT change the
  // live pick or the reduction.
  const __p1Did = `d${++__routeDispatchSeq}`;
  const __p1Rec = { id: __p1Did, label: (o && o.label) || '', scope, seq: __routeDispatchSeq, model: ROUTE_LANES[lane],
                    outcome: null, p1Outcome: null, decider: 'sonnet' };
  __routeDispatchById[__p1Did] = __p1Rec;
  (__routeDispatches[(o && o.label) || ''] = __routeDispatches[(o && o.label) || ''] || []).push(__p1Rec);
  __p1Shadow('sonnet', scope, (o && o.label) || '', ROUTE_LANES[lane], __p1TopUsedPre);   // never changes the pick above
  return { model: ROUTE_LANES[lane], scope, dispatch_id: __p1Did };
}
// Deterministic outcome of one cycle for a worker scope. ok=false queues a re-classification before the
// scope's next dispatch. `evidence` must be compact: status words and numbers, never a log.
// `kind` names the failure: work_product, non_improvement, invalid_measurement or no_result. The Sonnet
// decider counts every failure as before and only records the kind; the Eikos decider treats them apart.
// `p1Kind` (optional) is a shadow-ONLY re-classification of `kind` for P1; the LIVE sonnet/eikos state
// below always uses `kind`, so the default path stays byte-identical (see bug 5).
function __routeOutcome(scope, ok, evidence, kind, source, label, dispatchId, p1Kind) {
  // When P1 is the LIVE decider there is no legacy decider to keep identical, so P1 gets the corrected kind.
  if (ROUTE_P1_ON) return __p1OutcomeLive(scope, ok, evidence, (p1Kind || kind) || 'work_product', source, label, dispatchId);  // gated; OFF by default
  const st = __routeLadder[scope];
  if (!st) return;
  if (st.decider === 'eikos') return __routeEikosOutcome(st, scope, ok, evidence, kind || 'work_product', source, label, dispatchId, p1Kind);
  // eikos v2 E1 shadow (bug 3 / R1): attribute to the model ACTUALLY dispatched. R1 binds to the IMMUTABLE
  // per-dispatch record issued at dispatch (keyed by dispatchId) so two overlapping same-scope dispatches
  // (A=Opus, B quota-downgraded to Sonnet) each book their OWN model — A's failure is no longer mis-booked
  // on Sonnet because B overwrote a single mutable value. The record is also VALIDATED (scope+label) and
  // DEDUPLICATED (a replayed outcome must not double-count and promote the floor). When no dispatch id
  // flowed we fall back to the per-scope last_dispatch_model, then ROUTE_LANES[st.lane] (legacy-safe).
  // (bug 5): use the corrected shadow kind when supplied. Writes ONLY __p1Ladder — the legacy ladder below
  // is byte-identical.
  const __p1st = __p1Ladder[scope];
  const __p1d = dispatchId != null ? __routeDispatchById[dispatchId] : null;
  let __p1skip = false;
  // eikos v2 E1 (R1 residual / Astra re-review #3 finding 3): VALIDATE whenever an id was supplied
  // (dispatchId != null), not only when it RESOLVES (the pre-fix `if (__p1d)` let a NON-NULL but UNKNOWN id
  // bypass validation and silently bump the shadow floor via last_dispatch_model, with no ignored-outcome
  // event). A non-null unknown id is now REJECTED (ignored + audited), matching the __p1WorkerOutcome shadow
  // guard below AND the Python DispatchBook.resolve replica (both already reject unknown ids) — resolving
  // the JS/Python replica mismatch. A NULL id still falls through to the legacy-safe fallback (unchanged).
  if (dispatchId != null) {
    const __p1why = !__p1d ? 'unknown dispatch id'
      : (__p1d.scope !== scope || __p1d.label !== String(label || '')) ? 'dispatch id issued for another label or scope'
      : __p1d.p1Outcome != null ? `duplicate: p1 outcome already recorded (${__p1d.p1Outcome})` : '';
    if (__p1why) {
      __routeAudit.push({ event: 'p1_outcome_ignored', decider: 'sonnet', scope, label: label || '',
        dispatch_id: dispatchId, ok: !!ok, kind: kind || 'work_product', why: __p1why });
      __p1skip = true;
    }
  }
  if (!__p1skip) {
    const __p1Model = __p1d ? __p1d.model
      : (__p1st && __p1st.last_dispatch_model != null ? __p1st.last_dispatch_model : ROUTE_LANES[st.lane]);
    __p1Observe(scope, __p1Model, ok, (p1Kind || kind) || 'work_product');
    if (__p1d) __p1d.p1Outcome = ok ? 'ok' : ((p1Kind || kind) || 'work_product');
  }
  if (ok) { st.fails = 0; return; }
  st.fails++;
  st.pending = true;
  st.evidence = String(evidence == null ? '' : evidence).slice(0, 300);
  __routeAudit.push({ event: 'fail', scope, model: ROUTE_LANES[st.lane], fails: st.fails, evidence: st.evidence,
                      kind: kind || 'work_product' });
}
function __routeReport() {
  // eikos v2 E1 (bug 2): report the TRUE live decider. Under route_decider=p1 the top-level decider is
  // 'p1' (was mislabelled claude-sonnet-5-5); the P1 ladder + per-dispatch terminal outcomes are exposed
  // below so the report is not an empty legacy __routeLadder with a zero-event shadow summary.
  return { lanes: ROUTE_LANES, decider: ROUTE_P1_ON ? 'p1' : ROUTE_EIKOS_ON ? 'eikos' : ROUTE_MODEL_DECIDER,
           thresholds: { conf_escalate: ROUTE_CONF_ESCALATE, max_retries_per_lane: ROUTE_MAX_FAILS_PER_LANE,
                         max_top_escalations: ROUTE_MAX_TOP_DISPATCHES, max_output_tokens: ROUTE_MAX_OUTPUT_TOKENS,
                         floors: ROUTE_FLOORS },
           top_dispatches: __routeTopUsed, killed: __routeKilled, spent_output_tokens: __routeSpent(),
           session_output_tokens_at_start: ROUTE_SPENT_AT_START,
           ladder: __routeLadder, audit: __routeAudit,
           config_errors: __routeConfigErrors,   // arguments the lane could not use, and what it used instead
           // eikos v2 (E1): P1 measured-signal router. Shadow summary even when OFF; `live` is true only under route_decider=p1.
           p1: { reducer: P1_REDUCER_VERSION, live: ROUTE_P1_ON, shadow: __p1ShadowSummary(),
                 // eikos v2 E1 (bug 2): expose P1's OWN state separately from the legacy ladder, and the
                 // per-dispatch terminal outcomes (incl. successes) that otherwise lived only in memory.
                 ladder: __p1Ladder, dispatches: __routeDispatchById,
                 // eikos v2 E1 (R2): the measured P1 policy is SCOPED to the roles with a terminal
                 // success/work_product signal. Other routed roles contribute only `no_result` (infra, via
                 // agentT's null-return path), which moves nothing — reported here so the scope is explicit.
                 coverage: {
                   roles_with_terminal_feedback: ['eng/deep (engineer cycle outcome)', 'commit (committed=true/false)', 'verify (usable measurement = success; invalid/empty = infra)'],
                   roles_without_terminal_feedback: ['plan/replan (tech_lead)', 'profile/reprofile', 'tech_lead:memory', 'integrate', 'condense', 'route:classify', 'storage reclaim'],
                   note: 'roles_without_terminal_feedback still report no_result on a null return (moves nothing); their success/work_product is not yet distinguished at the host layer.' } },
           // route_decider=eikos only: its settings, all reported as unvalidated experimental values.
           eikos: ROUTE_EIKOS_ON ? { question: ROUTE_EIKOS_QUESTION_VERSION, policy: ROUTE_EIKOS_POLICY_VERSION,
             reducer: ROUTE_REDUCER_VERSION, tau: ROUTE_EIKOS_TAU, tau_status: 'unvalidated_experimental',
             policy_rank: ROUTE_LANES, price_order: ROUTE_PRICE_ORDER, price_order_is: 'list-price proxy, not predicted task cost',
             class_floor_rank: ROUTE_CLASS_FLOOR, class_max_fails: ROUTE_CLASS_MAX_FAILS,
             carrier_model: ROUTE_EIKOS_CARRIER_MODEL, carrier_timeout_ms: ROUTE_EIKOS_CARRIER_TIMEOUT_MS,
             consults: __routeConsults, max_consults: ROUTE_EIKOS_MAX_CONSULTS, choices: __routeChoiceCounts(),
             eligible_scopes: 'engineers with a registered direction; every other scope is routed by host policy',
             units: 'consultation = one carrier call; dispatch = one agentT call (its transport retries included); occurrence = one frozen card' } : undefined };
}
// --- Eikos decider (route_decider=eikos; OFF unless chosen) --------------------------------------
// Contract: research/eikos_ladder_routing_proposal_20261009.md rev 2, section 7, plus Astra's S0 plan
// review (2026-10-12). Eikos never picks a lane: through a transport-only carrier it returns one
// independent estimate per lane that the next attempt on that lane meets the task's acceptance event
// (for an engineer: verify finds the patch applies, is correct and beats the candidate floor).
// __routeReduce, pure host code, applies every rule and picks the lane. Thresholds, classes and floors
// are UNVALIDATED EXPERIMENTAL settings and the report says so.
//
// Units. A consultation is one carrier call (no carrier retries). A dispatch is one agentT() call; the
// transport retries inside agentTCore are part of that dispatch, not new attempts. A decision
// occurrence is one frozen card (`seq`); replaying it reuses it, and a new attempt after a completed one
// is a new occurrence. Only a host-verified work-product failure counts against a lane.
const ROUTE_EIKOS_ON = ROUTE_DECIDER === 'eikos';
// iraj465 (CHANGES_REQUESTED) Fix 1 (bug 1): run_e2e.py probes the Eikos carrier ONCE at startup; if it
// is down it sets the route_eikos_probe_failed workflow ARG (and, for the standalone top-level only, also
// exports GEAK_EIKOS_PROBE_FAILED=1). This lane reads ONLY the ARG, exactly as ROUTING_ON reads A.routing:
// kernel_lane runs on the native Workflow host (no `process`), and the arg is threaded through the
// workflow args and forwarded parent->child (e2e_workflow.js / kernel_workflow.js) the same way routing
// is, so the failed-probe state is seen here on the native runtime. (Reading process.env here would be
// dead AND a native-forbidden construct the conformance guard rejects.) When down, the live eikos:route
// carrier is SKIPPED per decision; the pick falls back to the static control ladder via __routeReduce's
// estimates-null path.
const ROUTE_EIKOS_PROBE_DOWN = (function () {
  const a = String(A.route_eikos_probe_failed != null ? A.route_eikos_probe_failed : '').trim().toLowerCase();
  return a === '1' || a === 'true' || a === 'on';   // anything else (incl. unset) stays OFF
})();
// eikos v2 (E1): P1 is the DETERMINISTIC measured-signal host router (no model, no d3). OFF by default:
// route_decider stays 'sonnet'/'eikos' and P1 only runs in SHADOW (a 'p1_shadow' audit beside the live
// pick). Selecting route_decider=p1 (a later E1 canary; separate go) flips the gated __p1Pick live. With
// it unselected (ROUTE_P1_ON=false) the default path is byte-identical to today.
const ROUTE_P1_ON = ROUTE_DECIDER === 'p1';
const ROUTE_EIKOS_QUESTION = 'lane_sufficiency';
const ROUTE_EIKOS_QUESTION_VERSION = 'lane_sufficiency.v3';
const ROUTE_EIKOS_POLICY_VERSION = 'lane_sufficiency.policy.v1';
const ROUTE_REDUCER_VERSION = 'lane_reduce.v2';
const __routeConfigErrors = [];
if (['sonnet', 'eikos', 'jev', 'p1'].indexOf(ROUTE_DECIDER) < 0) {
  __routeConfigErrors.push(`route_decider=${JSON.stringify(ROUTE_DECIDER)} is unknown; the Sonnet decider is used`);
}
// The existing knobs keep their reviewed parsing; a value it would coerce is recorded, not hidden.
['route_max_top_escalations', 'route_max_retries_per_lane', 'route_max_output_tokens'].forEach((k) => {
  const v = A[k];
  if (v != null && v !== '' && !(typeof v === 'number' ? Number.isInteger(v) && v >= 0 : /^\s*\d+\s*$/.test(String(v)))) {
    __routeConfigErrors.push(`${k}=${JSON.stringify(v)} is not a nonnegative integer; it was coerced as before (see thresholds)`);
  }
});
if (A.route_conf_escalate != null && A.route_conf_escalate !== '' &&
    !(Number.isFinite(Number(A.route_conf_escalate)) && Number(A.route_conf_escalate) >= 0 && Number(A.route_conf_escalate) <= 1)) {
  __routeConfigErrors.push(`route_conf_escalate=${JSON.stringify(A.route_conf_escalate)} is not a number in [0, 1]`);
}
Object.keys(ROUTE_FLOORS).forEach((k) => {
  const v = ROUTE_FLOORS[k];
  if (!(Number.isInteger(Number(v)) && Number(v) >= 0 && Number(v) <= ROUTE_TOP)) {
    __routeConfigErrors.push(`route_floors.${k}=${JSON.stringify(v)} is not a lane number 0..${ROUTE_TOP}; it was clamped`);
  }
});
(function () {
  let f = A.route_floors;
  if (f == null || f === '') return;
  if (typeof f === 'string') { try { f = JSON.parse(f); } catch (e) { f = null; } }
  if (!f || typeof f !== 'object' || Array.isArray(f)) {
    __routeConfigErrors.push('route_floors is not a JSON object of {scope: lane}; no floors are used');
  }
})();
function __routeIntArg(name, dflt) {
  const v = A[name];
  if (v == null || v === '') return dflt;
  const x = typeof v === 'number' ? v : (/^\s*\d+\s*$/.test(String(v)) ? Number(v) : NaN);
  if (Number.isInteger(x) && x >= 0) return x;
  __routeConfigErrors.push(`${name}=${JSON.stringify(v)} is not a nonnegative integer; ${dflt} is used`);
  return dflt;
}
const ROUTE_EIKOS_TAU = (function () {
  const out = { paperwork: 0.70, evidence: 0.80, code_change: 0.90 };
  let t = A.route_eikos_tau;
  if (t == null || t === '') return out;
  if (typeof t === 'string') { try { t = JSON.parse(t); } catch (e) { t = null; } }
  if (!t || typeof t !== 'object' || Array.isArray(t)) {
    __routeConfigErrors.push('route_eikos_tau is not a JSON object; the built-in values are used');
    return out;
  }
  Object.keys(t).forEach((k) => {
    const v = t[k];
    if (!(k in out)) __routeConfigErrors.push(`route_eikos_tau has an unknown class ${JSON.stringify(k)}; ignored`);
    else if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) {
      __routeConfigErrors.push(`route_eikos_tau.${k}=${JSON.stringify(v)} is not a number in [0, 1]; ${out[k]} is used`);
    } else out[k] = v;
  });
  return out;
})();
const ROUTE_EIKOS_MAX_CONSULTS = __routeIntArg('route_eikos_max_consults', 40);
const ROUTE_EIKOS_CARRIER_MODEL = (typeof A.route_eikos_carrier_model === 'string' && A.route_eikos_carrier_model.trim())
  ? A.route_eikos_carrier_model.trim() : 'claude-sonnet-5-5';
const ROUTE_EIKOS_CARRIER_TIMEOUT_MS = Math.max(10000, __routeIntArg('route_eikos_carrier_timeout_ms', 180000));
// Episode-vs-promotion identity (eikos v2). OFF by default == current behavior: a scope's
// highest *dispatched* lane (effective_rank) stays a persistent floor. ON drops effective_rank
// as a floor so a corrected estimator can route a scope back down; the FAILURE-earned floor
// (scope_floor_rank / floor_rank) still pins legitimately climbed scopes.
const ROUTE_EPISODE_IDENTITY = (A.route_episode_identity === true
  || A.route_episode_identity === 1 || A.route_episode_identity === '1');
// Host POLICY rank for floors and escalation: the existing lane numbering (ROUTE_LANES), so a numeric
// operator floor keeps its meaning. A host policy, not a claim that capability rises with it.
function __routeRank(m) { return ROUTE_LANES.indexOf(m); }
// List-price proxy (output $ per million: 5, 10, 20), used ONLY to choose among lanes already
// allowed and feasible. Not predicted task cost: tokenizer, cache, retries and quota differ per lane.
const ROUTE_PRICE_ORDER = ['claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5'];
const ROUTE_CLASS_FLOOR = { paperwork: 0, evidence: 1, code_change: 1 };        // policy rank
// Work-product failures a lane may take in one scope before every lane at or below its rank is out:
// a code change escalates at once; other classes get one retry. Counts never reset (finite policy).
const ROUTE_CLASS_MAX_FAILS = { paperwork: 2, evidence: 2, code_change: 1 };
const ROUTE_EIKOS_RUNTIME = 'claude-code workflow agent (Bash, Read, Write, Edit)';
const __routeTasks = {};       // engineer dispatch label -> its direction, registered at the dispatch site
const __routeSkipped = {};     // dispatch labels the router skipped (kill switch, deferral)
const __routeDispatches = {};  // dispatch label -> its dispatch records, for display
const __routeDispatchById = {}; // host-issued dispatch id -> { id, label, scope, task_key, seq, model, outcome }
const __routeLocks = {};       // scope -> tail of its decision chain (one decision at a time per scope)
let __routeClock = null;       // { left_s } as the round loop last measured it
let __routeConsults = 0;
let __routeDispatchSeq = 0;

function __routeScopeClass(scope) {
  const s = String(scope || '');
  const head = s.split(':')[0];
  if (['eng', 'deep', 'integrate', 'author'].indexOf(head) >= 0) return 'code_change';
  if (head === 'commit' || s === 'kb:cite') return 'paperwork';
  if (['benchmark_engineer', 'profile_engineer', 'reprofile', 'verify', 'warm_start', 'researcher', 'kb',
       'update_experience'].indexOf(head) >= 0) return 'evidence';
  return 'code_change';        // unknown: the strictest class
}
// A task is what the next attempt is asked to do: its direction (or label), the whole dispatch prompt and
// the requested effort. A change in any of them is a different attempt with its own occurrence, even
// under the same direction ID.
function __routeTaskKey(label, p, o) {
  const t = __routeTasks[label];
  const who = t ? 'direction:' + t.id : 'label:' + String(label || '');
  return who + ':' + eikosSha256(JSON.stringify([t || null, String(p == null ? '' : p), (o && o.effort) || null])).slice(0, 16);
}
function __routeRoundOf(label) {
  const m = /\br(\d+)(?:_d\d+)?\b/.exec(String(label || ''));
  return m ? parseInt(m[1], 10) : 0;
}
function __routeOpFloorRank(scope) {
  const f = ROUTE_FLOORS[scope];
  return f == null ? 0 : Math.max(0, Math.min(ROUTE_TOP, __routeNum(f, 0)));
}
// Card size caps, mirrored by eikos_decide.py (MAX_DIRECTION_PROMPT_CHARS, MAX_STATE_CHARS). A direction
// prompt over the cap is condensed by the carrier model (__routeCondense) rather than refused; the
// engineer itself always receives the full text.
const ROUTE_CARD_PROMPT_CHARS = 8000;
const ROUTE_CARD_STATE_CHARS = 12000;
const ROUTE_CONDENSE_TARGET_CHARS = 6000;
// The frozen card for one occurrence. S0 has an explicit task projection only for engineers with a
// registered direction: the direction object goes in verbatim (bounded, never cut) unless it had to be
// condensed (`fit`, which the card then says), the WHOLE dispatch prompt only as its digest and length,
// which says nothing about its meaning. Every other scope is ineligible and routed by host policy. The
// card never holds a routing answer or an outcome of itself.
function __routeCard(p, o, scope, cls, occ, fit) {
  const label = String((o && o.label) || '');
  const d = (fit && fit.direction) || __routeTasks[label];
  if (!d) return { card: null, ineligible: 'no task projection for this scope (S0 asks only for engineers with a registered direction)' };
  const floor = typeof CANDIDATE_FLOOR !== 'undefined' ? CANDIDATE_FLOOR : 'configured';
  const prompt = String(p == null ? '' : p);
  const hasDeadline = typeof DEADLINE_EPOCH !== 'undefined' && !!DEADLINE_EPOCH;
  const clk = __routeClock && Number.isFinite(__routeClock.left_s) ? __routeClock : null;
  const card = {
    card_version: 1, scope, scope_class: cls, role: label.split(/[ :]/)[0] || 'agent',
    phase: String((o && o.phase) || ''), round: __routeRoundOf(label), occurrence: occ,
    task: {
      goal: 'Change the kernel source along this direction to make it faster, measure it, and leave best_patch.diff.',
      goal_source: 'direction',
      acceptance: `An independent verify step finds that the patch applies, the correctness check passes, and the measured speedup is above the candidate floor (${floor}). A correct patch that does not beat the floor does not meet this event.`,
      constraints: ['Work only in the private workspace the dispatch names.', 'Use the GPU only through gpu_lock.sh.',
                    'The engineer\'s own numbers are not accepted; verify re-measures.'].concat(fit
        ? [`The direction prompt here was condensed from ${fit.from_chars} to ${d.prompt.length} characters; the engineer gets the full text.`]
        : []),
      direction: d, dispatch_prompt_sha256: eikosSha256(prompt), dispatch_prompt_chars: prompt.length },
    budget: { directions_used: typeof dispatched !== 'undefined' ? dispatched : 0,
              directions_budget: typeof BUDGET !== 'undefined' ? BUDGET : 1,
              minutes_left: hasDeadline && clk ? Math.max(0, Math.round(clk.left_s / 60)) : 'unknown',
              minutes_left_source: !hasDeadline ? 'no_deadline' : (clk ? 'round_clock' : 'not_recorded') },
    config: { lanes: ROUTE_LANES.slice(), effort: (o && o.effort) || null, runtime: ROUTE_EIKOS_RUNTIME,
              attempt_timeout_s: (typeof AGENT_TIMEOUT_MS !== 'undefined' && AGENT_TIMEOUT_MS > 0) ? Math.round(AGENT_TIMEOUT_MS / 1000) : 'unknown',
              transport_retries: typeof AGENT_RETRIES !== 'undefined' ? AGENT_RETRIES : 0 },
  };
  const why = d.prompt.length > ROUTE_CARD_PROMPT_CHARS || d.title.length > 300 || String(d.id).length > 40 ||
    d.focus_files.length > 20 || d.focus_files.some((f) => f.length > 200 || !f.length) ? 'the direction does not fit the card'
    : (scope.length > 160 || card.phase.length > 40) ? 'scope or phase too long'
    : JSON.stringify(card).length > ROUTE_CARD_STATE_CHARS ? `card over ${ROUTE_CARD_STATE_CHARS} characters` : '';
  return { card, ineligible: why };
}
// The reduction's inputs, frozen before the consultation and persisted with it (--host-json).
function __routeHostInput(scope, cls) {
  const st = __routeLadder[scope];
  const fails = st ? st.fails_by_lane : {};
  return { reducer_version: ROUTE_REDUCER_VERSION, scope_class: cls, tau: ROUTE_EIKOS_TAU[cls],
           policy_rank: ROUTE_LANES.slice(), price_order: ROUTE_PRICE_ORDER.slice(),
           class_floor_rank: ROUTE_CLASS_FLOOR[cls], operator_floor_rank: __routeOpFloorRank(scope),
           scope_floor_rank: st ? st.floor_rank : ROUTE_CLASS_FLOOR[cls],
           effective_rank: st ? st.effective_rank : -1,
           episode_identity: ROUTE_EPISODE_IDENTITY,        // eikos v2 knob; default-off == current behavior
           excluded: ROUTE_LANES.filter((m) => (fails[m] || 0) >= ROUTE_CLASS_MAX_FAILS[cls]),
           top_quota_left: ROUTE_MAX_TOP_DISPATCHES == null ? null : Math.max(0, ROUTE_MAX_TOP_DISPATCHES - __routeTopUsed),
           available: ROUTE_LANES.slice() };
}
// Python's repr of a probability: '0.31', '1.0', '5e-05', '1.5e-07'. No sign, no prefix parsing.
const ROUTE_PROB_RE = /^(?:[01]\.[0-9]+|[0-9](?:\.[0-9]+)?e-[0-9]+)$/;
function __routeParseEstimates(s) {
  if (typeof s !== 'string') return null;
  const parts = s.split(';');
  if (parts.length !== ROUTE_LANES.length) return null;
  const out = {};
  for (let i = 0; i < parts.length; i++) {
    const kv = parts[i].split('=');
    if (kv.length !== 2 || kv[0] !== ROUTE_LANES[i] || !ROUTE_PROB_RE.test(kv[1])) return null;
    const v = Number(kv[1]);
    if (!Number.isFinite(v) || v < 0 || v > 1) return null;
    out[kv[0]] = v;
  }
  return out;
}
// One condensation: the carrier model rewrites a direction prompt that is over the card cap, so Eikos can
// still be asked about it. Called with agent() directly (journaled, so a replay reuses it), never routed,
// one attempt under the carrier's wait bound. Returns the shortened direction, or null -- the card then
// stays ineligible, as before.
const ROUTE_CONDENSE_SCHEMA = { type: 'object', properties: { prompt: { type: 'string' } },
                                required: ['prompt'], additionalProperties: false };
async function __routeCondense(d, scope, phase) {
  const prompt = `You are the route_condenser. PHASE=${String(phase || 'Route').replace(/[^A-Za-z0-9_.-]/g, '') || 'Route'}.
Below is the direction an engineer will receive (${d.prompt.length} characters). Rewrite it in at most ${ROUTE_CONDENSE_TARGET_CHARS} characters for a model that only estimates how hard the task is. Keep every concrete element: the bottleneck it targets, the code changes it asks for, the files and functions, the numbers, the expected gain and the risks. Drop repetition, background and step-by-step procedure. Add nothing that is not in the text. Do not run any tool and do not modify any file.
Return {"prompt": "<the condensed direction>"} as StructuredOutput.

DIRECTION TITLE: ${d.title}
DIRECTION:
${d.prompt}`;
  const opts = { phase, label: `eikos:condense ${scope}`, model: ROUTE_EIKOS_CARRIER_MODEL, schema: ROUTE_CONDENSE_SCHEMA };
  const ev = (typeof tlAgent === 'function') ? tlAgent(prompt, opts, 1) : null;
  let to;
  const guard = new Promise((resolve) => { to = setTimeout(() => resolve(null), ROUTE_EIKOS_CARRIER_TIMEOUT_MS); });
  const call = Promise.resolve().then(() => agent(prompt, opts)).then(
    (r) => { clearTimeout(to); return r; }, () => { clearTimeout(to); return null; });
  const r = await Promise.race([call, guard]);
  const s = r && typeof r.prompt === 'string' ? r.prompt.trim() : '';
  if (!s || s.length > ROUTE_CARD_PROMPT_CHARS) return null;
  if (ev) ev.ok = true;
  return Object.assign({}, d, { prompt: s });
}
// One consultation: the carrier runs ONE fixed command built here and relays its JSON. It is called with
// agent() directly, so it is never routed. One attempt, its own wait bound, no retries; the lane caps
// consultations. Everything the host acts on is checked against digests and the expected versions.
async function __routeEikosConsult(card, host) {
  if (__routeConsults >= ROUTE_EIKOS_MAX_CONSULTS) return { status: 'consult_budget_exhausted' };
  __routeConsults++;
  const stateJson = JSON.stringify(card);
  const hostJson = JSON.stringify(host);
  const cmd = `python3 -B ${eikosShellQuote(WORKFLOW_DIR + '/../e2e_workflow/scripts/eikos_decide.py')} ` +
    `--decision ${ROUTE_EIKOS_QUESTION} --scope ${eikosShellQuote(EVAL_DIR)} --round ${card.round} ` +
    `--timeout-s ${EIKOS_CLI_TIMEOUT_S} --state-json ${eikosShellQuote(stateJson)} --host-json ${eikosShellQuote(hostJson)}`;
  const ph = String(card.phase || 'Route').replace(/[^A-Za-z0-9_.-]/g, '') || 'Route';
  const prompt = `You are the route_carrier. PHASE=${ph}.
Run EXACTLY this command and nothing else:
\`\`\`bash
${cmd}
\`\`\`
It prints one JSON object. Return that object unchanged as StructuredOutput. Do NOT edit the command, do NOT modify any file, and do NOT run anything else.`;
  const opts = { phase: card.phase, label: `eikos:route ${card.scope}`, model: ROUTE_EIKOS_CARRIER_MODEL,
                 schema: EIKOS_ENVELOPE_SCHEMA };
  const ev = (typeof tlAgent === 'function') ? tlAgent(prompt, opts, 1) : null;
  let to;
  const guard = new Promise((resolve) => { to = setTimeout(() => resolve({ __timeout: true }), ROUTE_EIKOS_CARRIER_TIMEOUT_MS); });
  const call = Promise.resolve().then(() => agent(prompt, opts)).then(
    (r) => { clearTimeout(to); return r; },
    (e) => { clearTimeout(to); return { __error: String((e && e.message) || e).slice(0, 200) }; });
  const env = await Promise.race([call, guard]);
  if (!env) return { status: 'no_result' };
  if (env.__timeout) return { status: 'timeout' };
  if (env.__error) return { status: 'error', error: env.__error };
  if (ev) ev.ok = true;
  const dec = {};
  EIKOS_DECISION_FIELDS.concat(['estimates', 'questions_version', 'policy_version', 'decision_host_sha256'])
    .forEach((k) => { dec[k] = env[k] === undefined ? null : env[k]; });
  const res = { envelope: env, relay_ok: env.state_sha256 === eikosSha256(stateJson),
                host_relay_ok: env.host_sha256 === eikosSha256(hostJson),
                decision_ok: env.decision_sha256 === eikosSha256(eikosCanonical(dec)), receipt_ok: env.receipt === 'written' };
  if (!res.relay_ok || !res.host_relay_ok) return Object.assign(res, { status: 'relay_mismatch' });
  if (!res.decision_ok) return Object.assign(res, { status: 'decision_altered' });
  if (env.status !== 'ok') return Object.assign(res, { status: String(env.status || 'malformed').slice(0, 40) });
  // Not replay-safe unless the decision is persisted AND its attempt receipted: otherwise a resume could
  // draw new estimates for the same occurrence. Unusable, like any other missing answer.
  if (env.persisted !== true || env.receipt !== 'written') return Object.assign(res, { status: 'not_persisted' });
  if (env.questions_version !== ROUTE_EIKOS_QUESTION_VERSION || env.policy_version !== ROUTE_EIKOS_POLICY_VERSION) {
    return Object.assign(res, { status: 'question_mismatch' });
  }
  const est = __routeParseEstimates(env.estimates);
  if (!est) return Object.assign(res, { status: 'malformed' });
  // Reused under a different host input (a resume after state moved on): the estimates stand, the
  // reduction runs on the CURRENT constraints, and the change is recorded as a host intervention.
  res.host_changed = env.decision_host_sha256 !== env.host_sha256;
  return Object.assign(res, { status: 'ok', estimates: est });
}
// Pure: every rule for one occurrence. x is __routeHostInput() plus { backend, estimates }. Floors and
// escalation use the policy rank. The scope's current effective lane (the highest lane it has actually
// dispatched) is a floor too: a new task gets new estimates but never silently moves the scope down.
// Availability and quota are removed before any choice; the list-price proxy orders only what remains. A missing or unusable estimate is unknown -- never zero and never a
// threshold miss -- and still passes every hard constraint. No I/O, no clock, no shared state.
function __routeReduce(x) {
  const top = x.policy_rank[x.policy_rank.length - 1];
  const lo = Math.max(x.class_floor_rank, x.operator_floor_rank, x.scope_floor_rank,
                      x.episode_identity ? -1 : x.effective_rank);
  const allowed = x.policy_rank.filter((m, r) => r >= lo && x.excluded.indexOf(m) < 0);
  const filtered = [];
  const feasible = x.price_order.filter((m) => allowed.indexOf(m) >= 0).filter((m) => {
    const why = x.available.indexOf(m) < 0 ? 'unavailable'
      : (m === top && x.top_quota_left != null && !(x.top_quota_left > 0)) ? 'top-lane quota used' : null;   // null quota: no cap
    if (why) filtered.push({ model: m, why });
    return !why;
  });
  const base = { reducer_version: x.reducer_version, lower_rank: lo, allowed, feasible, filtered, excluded: x.excluded,
                 tau: x.tau, threshold_met: null, chosen_estimate: null, max_estimate: null, override: null };
  if (!feasible.length) {
    return Object.assign(base, { model: null, reason: `no feasible lane at policy rank >= ${lo}: the worker is deferred` });
  }
  if (x.backend !== 'ok' || !x.estimates) {
    return Object.assign(base, { model: feasible[0], reason: `no usable estimate (${x.backend}): cheapest feasible allowed lane` });
  }
  const est = (m) => x.estimates[m];
  const maxEst = Math.max.apply(null, feasible.map(est));
  const qualifying = feasible.filter((m) => est(m) >= x.tau);
  if (qualifying.length) {
    return Object.assign(base, { model: qualifying[0], threshold_met: true, chosen_estimate: est(qualifying[0]),
                                 max_estimate: maxEst, reason: `cheapest feasible lane with estimate >= ${x.tau}` });
  }
  let pick = feasible[0];
  feasible.forEach((m) => { if (est(m) > est(pick)) pick = m; });   // ties keep the cheaper lane
  return Object.assign(base, { model: pick, threshold_met: false, chosen_estimate: est(pick), max_estimate: maxEst,
    reason: `no feasible lane reached ${x.tau}: host policy override to the highest estimate`,
    override: { kind: 'no_lane_qualified', policy: 'highest_estimate', tau: x.tau, chosen_estimate: est(pick), max_estimate: maxEst } });
}
// How each decision was reached: an Eikos estimate met tau, a recorded host override, a host fallback with
// no usable estimate, or a deferral.
function __routeChoiceCounts() {
  const c = { eikos_qualified: 0, override_no_lane_qualified: 0, fallback_no_estimate: 0, deferred: 0 };
  __routeAudit.forEach((e) => {
    if (e.event !== 'decide' || e.decider !== 'eikos') return;
    if (!e.decided) c.deferred++;
    else if (e.threshold_met === true) c.eikos_qualified++;
    else if (e.threshold_met === false) c.override_no_lane_qualified++;
    else c.fallback_no_estimate++;
  });
  return c;
}
function __routeSerial(scope, fn) {
  const prev = __routeLocks[scope] || Promise.resolve();
  const next = prev.then(fn, fn);
  __routeLocks[scope] = next.then(() => {}, () => {});
  return next;
}
function __routeEikosPick(p, o, scope) {
  return __routeSerial(scope, async () => {
    const label = String((o && o.label) || '');
    const cls = __routeScopeClass(scope);
    const key = __routeTaskKey(label, p, o);
    const st = __routeLadder[scope] || (__routeLadder[scope] = {
      decider: 'eikos', scope_class: cls, occurrences: 0, floor_rank: ROUTE_CLASS_FLOOR[cls], effective_rank: -1, fails_by_lane: {},
      history: [], tasks: {}, model: null, lane: -1, why: '' });
    let tk = st.tasks[key];
    // eikos v2 E1 (bug 4): pre-dispatch top-lane quota snapshot for the P1 shadow (updated just before
    // this occurrence reserves a unit). The shadow is emitted once per DISPATCH below (not per fresh
    // decision), so repeated dispatches are covered and deferrals (no dispatch) are not counted.
    let __p1TopUsedPre = __routeTopUsed;
    const fresh = !tk || tk.pending;
    if (fresh) {
      st.occurrences++;
      const occ = { seq: st.occurrences,
                    trigger: tk ? (tk.last_kind === 'work_product' ? 'work_product_failure' : 'non_improvement')
                      : (st.occurrences > 1 ? 'changed_task' : 'first_sight'),
                    prior: st.history.slice(-6) };
      const host = __routeHostInput(scope, cls);
      // Nothing to ask when no lane could be dispatched whatever the answer.
      const none = !__routeReduce(Object.assign({}, host, { backend: 'not_asked', estimates: null })).model;
      // A registered direction too long for the card is condensed first, and only when Eikos will be asked.
      const reg = __routeTasks[label];
      let fit = null;
      // iraj465 (CHANGES_REQUESTED) Fix 1 (bug 2): the failed-probe gate runs BEFORE every carrier --
      // both the eikos:condense condensation here AND the eikos:route consultation below. Condensation
      // was itself a carrier dispatch, so an overlong card under a down probe used to still call one;
      // now a probe-down run makes ZERO carrier calls. Condensation runs only when Eikos will actually
      // be asked: a feasible lane exists AND the probe is up.
      if (!none && !ROUTE_EIKOS_PROBE_DOWN && reg && reg.prompt.length > ROUTE_CARD_PROMPT_CHARS) {
        const short = await __routeCondense(reg, scope, (o && o.phase) || '');
        if (short) fit = { direction: short, from_chars: reg.prompt.length };
      }
      const c = __routeCard(p, o, scope, cls, occ, fit);
      // A failed startup probe is a no-answer: the pick falls back to the static control ladder
      // (__routeReduce estimates-null path; __routeReduce byte-identical), dispatching NO eikos:route
      // carrier. Gated ahead of BOTH the ineligible check and the consultation so a probe-down run is
      // recorded as 'probe_down' (or 'not_asked_no_feasible_lane' when no lane is feasible at all),
      // never a carrier status. With the probe UP this chain is byte-identical to before.
      const res = ROUTE_EIKOS_PROBE_DOWN ? (none ? { status: 'not_asked_no_feasible_lane' } : { status: 'probe_down' })
        : c.ineligible ? { status: 'ineligible' } : none ? { status: 'not_asked_no_feasible_lane' }
        : await __routeEikosConsult(c.card, host);
      // Other scopes may have reserved the top lane while this one waited: reduce on the current inputs.
      const now = __routeHostInput(scope, cls);
      const red = __routeReduce(Object.assign({}, now, { backend: res.status, estimates: res.estimates || null }));
      // observability only (eikos v2 shadow): what the episode-identity policy WOULD choose; never changes live `red`.
      const __redShadow = __routeReduce(Object.assign({}, now, { backend: res.status, estimates: res.estimates || null, episode_identity: true }));
      __routeAudit.push({ event: 'shadow_identity', scope, label,
                          live_model: red.model, episode_model: __redShadow.model,
                          differ: red.model !== __redShadow.model,
                          effective_rank: now.effective_rank, lo_live: red.lower_rank, lo_episode: __redShadow.lower_rank });
      const interventions = [];
      if (res.host_changed) interventions.push('decision reused from a different host input; reduced on the current one');
      if (JSON.stringify(now) !== JSON.stringify(host)) interventions.push('host input changed during the consultation; reduced on the current one');
      // eikos v2 E1 (bug 4): the P1 shadow pick is emitted once per dispatch (below), on this same
      // pre-reservation quota the live `red` saw — not after the reservation consumes a top-lane unit.
      __p1TopUsedPre = __routeTopUsed;
      const reserved = red.model === ROUTE_MODEL_BRAIN;
      if (reserved) __routeTopUsed++;                       // reserved at decision time, released if not dispatched
      tk = st.tasks[key] = { key, seq: occ.seq, model: red.model, estimates: res.estimates || null,
                             backend: res.status, pending: false, last_kind: null, reserved };
      st.model = red.model; st.lane = red.model ? __routeRank(red.model) : -1; st.why = red.reason;
      __routeAudit.push({ event: 'decide', decider: 'eikos', scope, label, scope_class: cls, task_key: key, seq: occ.seq,
        trigger: occ.trigger, card_sha256: c.card ? eikosSha256(JSON.stringify(c.card)) : null, ineligible: c.ineligible || null,
        condensed: fit ? { from_chars: fit.from_chars, to_chars: fit.direction.prompt.length, model: ROUTE_EIKOS_CARRIER_MODEL } : null,
        backend: res.status, logical_key: res.envelope ? res.envelope.logical_key || null : null,
        relay_ok: res.relay_ok == null ? null : res.relay_ok, decision_ok: res.decision_ok == null ? null : res.decision_ok,
        receipt_ok: res.receipt_ok == null ? null : res.receipt_ok,
        persisted: res.envelope ? res.envelope.persisted === true : null, estimates: res.estimates || null,
        decided: red.model, threshold_met: red.threshold_met, chosen_estimate: red.chosen_estimate,
        max_estimate: red.max_estimate, override: red.override, interventions, reduce: red, why: red.reason });
    } else if (tk.model) {
      // A repeated dispatch of a decided occurrence passes the CURRENT hard constraints too: a failure
      // elsewhere in the scope may have excluded its lane, or the top-lane quota may be used. If its lane
      // is no longer feasible, the rules run again on the occurrence's own estimates, never below its
      // decided lane; with nothing feasible it is deferred. Recorded either way.
      const now = __routeHostInput(scope, cls);
      const feasible = __routeReduce(Object.assign({}, now, { backend: 'check', estimates: null })).feasible;
      if (feasible.indexOf(tk.model) < 0) {
        now.scope_floor_rank = Math.max(now.scope_floor_rank, __routeRank(tk.model));
        const red = __routeReduce(Object.assign(now, { backend: tk.estimates ? 'ok' : tk.backend, estimates: tk.estimates }));
        __routeAudit.push({ event: 'override', scope, label, seq: tk.seq, kind: 'decided_lane_no_longer_feasible',
                            from: tk.model, to: red.model, threshold_met: red.threshold_met, why: red.reason });
        tk.model = red.model;
      }
      __p1TopUsedPre = __routeTopUsed;   // eikos v2 E1 (bug 4): pre-reservation quota for this repeat dispatch's shadow
      if (tk.model === ROUTE_MODEL_BRAIN) { tk.reserved = true; __routeTopUsed++; }   // feasible: a unit is left
    }
    const release = () => { if (tk.reserved) { tk.reserved = false; __routeTopUsed = Math.max(0, __routeTopUsed - 1); } };
    if (!tk.model) {
      __routeAudit.push({ event: 'skip', scope, label, seq: tk.seq, why: 'deferred: no feasible lane' });
      return { skip: true, deferred: true, scope, reason: 'no feasible lane (deferred)' };
    }
    if (__routeOverBudget()) {                               // the consultation itself may have spent the rest
      release();
      __routeAudit.push({ event: 'skip', scope, label, seq: tk.seq, why: 'kill switch tripped before the worker' });
      return { skip: true, scope, reason: 'output-token cap reached' };
    }
    tk.reserved = false;                                     // the reservation is now this dispatch
    const id = `d${++__routeDispatchSeq}`;
    const rec = { id, label, scope, task_key: key, seq: tk.seq, model: tk.model, outcome: null };
    __routeDispatchById[id] = rec;
    (__routeDispatches[label] = __routeDispatches[label] || []).push(rec);
    st.effective_rank = Math.max(st.effective_rank, __routeRank(tk.model));   // only a lane actually dispatched
    __routeAudit.push({ event: 'dispatch', scope, label, dispatch_id: id, seq: tk.seq, phase: (o && o.phase) || '',
                        model: tk.model, served_model: 'unverified', capped: false });
    // eikos v2 E1 (bug 4): ONE shadow event per actual dispatch (fresh or repeat), on the dispatched
    // model and the pre-reservation quota snapshot — a faithful dispatch-level disagreement rate.
    __p1Shadow('eikos', scope, label, tk.model, __p1TopUsedPre);   // never changes the live pick/dispatch above
    return { model: tk.model, scope, dispatch_id: id };
  });
}
// One dispatch's outcome, bound by the host-issued dispatch id that the dispatch site carried through
// engineer, verify and result (never by label order, never by a worker-supplied id). An outcome with no
// id, an unknown id, an id issued for another label or scope, or an id whose outcome is already in, is
// recorded and changes nothing. A late outcome (its occurrence already superseded) still counts against
// its own lane, but schedules nothing.
function __routeEikosOutcome(st, scope, ok, evidence, kind, source, label, dispatchId, p1Kind) {
  const d = dispatchId != null ? __routeDispatchById[dispatchId] : null;
  const why = dispatchId == null ? 'no dispatch id' : !d ? 'unknown dispatch id'
    : (d.label !== String(label || '') || d.scope !== scope) ? 'dispatch id issued for another label or scope'
    : d.outcome != null ? `duplicate: outcome already recorded (${d.outcome})` : '';
  if (why) {
    __routeAudit.push({ event: 'outcome_ignored', scope, label: label || '', dispatch_id: dispatchId == null ? null : dispatchId,
                        ok, kind, why });
    return;
  }
  d.outcome = ok ? 'ok' : kind;
  __p1Observe(scope, d.model, ok, p1Kind || kind);   // eikos v2 E1 shadow (bug 5): corrected kind for P1 ONLY; live eikos below keeps `kind`
  if (ok) return;
  const ev = String(evidence == null ? '' : evidence).slice(0, 300);
  st.history = st.history.concat([{ lane: d.model, outcome: kind, evidence: ev, source: String(source || 'host').slice(0, 80) }]).slice(-6);
  if (kind === 'work_product') {
    st.fails_by_lane[d.model] = (st.fails_by_lane[d.model] || 0) + 1;
    if (st.fails_by_lane[d.model] >= ROUTE_CLASS_MAX_FAILS[st.scope_class]) st.floor_rank = Math.max(st.floor_rank, __routeRank(d.model) + 1);
  }
  const tk = st.tasks[d.task_key];
  const current = !!tk && tk.seq === d.seq;
  if (current && (kind === 'work_product' || kind === 'non_improvement')) { tk.pending = true; tk.last_kind = kind; }
  __routeAudit.push({ event: 'fail', decider: 'eikos', scope, label: label || '', dispatch_id: d.id, seq: d.seq, model: d.model,
    kind, evidence: ev, source: source || 'host', late: !current, fails_on_lane: st.fails_by_lane[d.model] || 0,
    scope_floor_rank: st.floor_rank, reconsult_next_attempt: current && (kind === 'work_product' || kind === 'non_improvement') });
}

// <<P1-ROUTER-START>>  (eikos v2 — E1: the P1 deterministic measured-signal host router)
// P1 reduces over MEASURED host signals ONLY — class/operator/scope floors, per-lane work_product failure
// counts and the corrected episode identity (effective_rank is a measured fact, NEVER a floor). It makes
// NO model call and NO d3 consultation. A scope climbs toward Opus ONLY when an objective, worker-
// attributable work_product failure has raised its EARNED floor; a non_improvement feeds a SEPARATE
// stagnation counter and never climbs; invalid_measurement / no_result (infra) move nothing. P1 never
// reaches for a dearer lane speculatively — with no estimate it always takes the cheapest feasible lane at
// or above the earned floor.
//
// FIRST LANDING = SHADOW ONLY. P1 keeps its OWN state (__p1Ladder, new keys) and its OWN reducer
// (__p1Reduce); it never mutates any legacy task_key / effective_rank / quota / persisted decision, never
// touches the eikos cards or history, and makes no synchronous model call. At each live pick __p1Shadow
// records {live_pick, p1_pick, differ, signals} as a 'p1_shadow' audit event WITHOUT changing the live
// pick. The gated __p1Pick / __p1OutcomeLive live path is reached only under route_decider=p1 (ROUTE_P1_ON),
// a later E1 canary that needs separate go.
const P1_REDUCER_VERSION = 'p1_measured.v1';
const __p1Ladder = {};   // scope -> P1's OWN measured-signal state, kept apart from __routeLadder
// A fresh P1 scope. floor_rank starts at the class floor and is the ONLY thing a work_product failure
// raises; effective_rank is the highest lane that actually ran (measured), reported but never a floor;
// stagnation counts non_improvement outcomes apart from any lane escalation.
function __p1NewState(cls) {
  return { scope_class: cls, fails_by_lane: {}, floor_rank: ROUTE_CLASS_FLOOR[cls], effective_rank: -1,
           stagnation: 0, occurrences: 0,
           // eikos v2 E1 (bug 3): the model ACTUALLY dispatched for this scope's last pick, captured at
           // dispatch; the sonnet outcome hook attributes the failure to this, not the (possibly higher)
           // ladder lane, so a quota-downgraded Sonnet failure is not booked as an Opus failure.
           last_dispatch_model: null };
}
// The MEASURED reduction inputs for a scope, read from __p1Ladder. No estimates, no model, no d3. The
// top-lane quota is READ from the live counter so P1 honours the same budget, but shadow never consumes it.
// `topUsedSnapshot` (optional, eikos v2 E1 bug 4): the top-lane used-count as it was BEFORE the live
// dispatch consumed its unit, so the shadow reduces on the same quota the live pick saw. Omitted -> the
// current live counter (unchanged default behavior).
function __p1HostInput(scope, cls, topUsedSnapshot) {
  const st = __p1Ladder[scope];
  const fails = st ? st.fails_by_lane : {};
  const used = topUsedSnapshot == null ? __routeTopUsed : topUsedSnapshot;
  return { reducer_version: P1_REDUCER_VERSION, scope_class: cls,
           policy_rank: ROUTE_LANES.slice(), price_order: ROUTE_PRICE_ORDER.slice(),
           class_floor_rank: ROUTE_CLASS_FLOOR[cls], operator_floor_rank: __routeOpFloorRank(scope),
           scope_floor_rank: st ? st.floor_rank : ROUTE_CLASS_FLOOR[cls],
           effective_rank: st ? st.effective_rank : -1,            // measured only; NOT a floor
           stagnation: st ? st.stagnation : 0,
           excluded: ROUTE_LANES.filter((m) => (fails[m] || 0) >= ROUTE_CLASS_MAX_FAILS[cls]),
           top_quota_left: ROUTE_MAX_TOP_DISPATCHES == null ? null : Math.max(0, ROUTE_MAX_TOP_DISPATCHES - used),
           available: ROUTE_LANES.slice() };
}
// Pure: the P1 signal->lane decision tree. x is __p1HostInput(). The floor is the MAX of the class,
// operator and EARNED scope floors — effective_rank is deliberately NOT a floor (corrected episode
// identity). Excluded and unavailable lanes and a used-up top-lane quota are removed; with nothing left the
// worker is deferred. Otherwise P1 takes the CHEAPEST feasible lane at or above the earned floor — with no
// estimate and no speculation. No I/O, no clock, no shared state. The legacy __routeReduce is UNCHANGED;
// this is a separate, simpler reducer (same floor/feasibility shape, minus the estimate/tau selection).
function __p1Reduce(x) {
  const top = x.policy_rank[x.policy_rank.length - 1];
  const lo = Math.max(x.class_floor_rank, x.operator_floor_rank, x.scope_floor_rank);  // effective_rank NOT a floor
  const allowed = x.policy_rank.filter((m, r) => r >= lo && x.excluded.indexOf(m) < 0);
  const filtered = [];
  const feasible = x.price_order.filter((m) => allowed.indexOf(m) >= 0).filter((m) => {
    const why = x.available.indexOf(m) < 0 ? 'unavailable'
      : (m === top && x.top_quota_left != null && !(x.top_quota_left > 0)) ? 'top-lane quota used' : null;   // null quota: no cap
    if (why) filtered.push({ model: m, why });
    return !why;
  });
  const base = { reducer_version: x.reducer_version, lower_rank: lo, allowed, feasible, filtered,
                 excluded: x.excluded, effective_rank: x.effective_rank, stagnation: x.stagnation,
                 scope_floor_rank: x.scope_floor_rank };
  if (!feasible.length) {
    return Object.assign(base, { model: null, reason: `no feasible lane at policy rank >= ${lo}: the worker is deferred` });
  }
  return Object.assign(base, { model: feasible[0],
    reason: `cheapest feasible lane at or above the earned floor ${lo} (deterministic; no model/d3 consult)` });
}
// Update P1's OWN measured state from a dispatch outcome. `liveModel` is the lane that actually ran (the
// live decider's pick in shadow mode, or P1's own pick when it is live). Only a work_product failure earns
// the next lane up (mirrors the legacy earned floor); a non_improvement bumps the stagnation counter apart;
// invalid_measurement / no_result (infra) move nothing. Writes ONLY __p1Ladder — never any legacy state.
function __p1Observe(scope, liveModel, ok, kind) {
  const st = __p1Ladder[scope];
  if (!st) return;                                   // only scopes P1 has shadowed/decided
  if (liveModel != null && __routeRank(liveModel) >= 0) {
    st.effective_rank = Math.max(st.effective_rank, __routeRank(liveModel));   // measured fact, not a floor
  }
  if (ok) { st.stagnation = 0; return; }
  if (kind === 'work_product' && liveModel != null && __routeRank(liveModel) >= 0) {
    st.fails_by_lane[liveModel] = (st.fails_by_lane[liveModel] || 0) + 1;
    if (st.fails_by_lane[liveModel] >= ROUTE_CLASS_MAX_FAILS[st.scope_class]) {
      st.floor_rank = Math.max(st.floor_rank, __routeRank(liveModel) + 1);   // earn the next lane up
    }
  } else if (kind === 'non_improvement') {
    st.stagnation += 1;                              // SEPARATE stagnation counter; never climbs the ladder
  }
  // invalid_measurement / no_result: not worker-attributable — neither excludes a lane nor stagnates.
}
// eikos v2 E1: the durable P1-shadow telemetry sink (a best-effort append-only mirror of each p1_shadow
// verdict to <EVAL_DIR>/reports/trace/p1_shadow.jsonl) was REMOVED. It needed require('fs') and a
// new Date() timestamp — both native-forbidden on the Workflow host (no fs, no clock) and rejected by the
// merged-in conformance guard (evo/tests/test_dispatch.py::test_lane_script_uses_no_native_forbidden_constructs).
// It was ADDITIVE insurance only: the in-memory __routeAudit -> __routeReport() -> run_result.json path is
// and always was the PRIMARY source of the p1_shadow events and is UNCHANGED, so removing the mirror
// NEVER affects a routing decision or the live pick.
// Shadow emission (observability only). Ensures P1's scope state exists, computes P1's would-be pick on the
// CURRENT measured signals and records {live_pick, p1_pick, differ, signals} as a 'p1_shadow' audit event
// WITHOUT changing the live pick. Returns the P1 reduction.
function __p1Shadow(decider, scope, label, liveModel, topUsedSnapshot) {
  if (!__p1Ladder[scope]) __p1Ladder[scope] = __p1NewState(__routeScopeClass(scope));
  const st = __p1Ladder[scope];
  const cls = st.scope_class;
  // eikos v2 E1 (bug 3): remember the model actually dispatched so the outcome hook attributes the
  // failure to it (not the ladder lane). Only on an actual dispatch (a non-null live model).
  if (liveModel != null) st.last_dispatch_model = liveModel;
  // eikos v2 E1 (bug 4): reduce on the pre-dispatch quota the live pick saw, when supplied.
  const x = __p1HostInput(scope, cls, topUsedSnapshot);
  const red = __p1Reduce(x);
  const lp = liveModel == null ? null : liveModel;
  __routeAudit.push({ event: 'p1_shadow', decider, scope, label: label || '', scope_class: cls,
    live_pick: lp, p1_pick: red.model, differ: lp !== red.model,
    signals: { class_floor_rank: x.class_floor_rank, operator_floor_rank: x.operator_floor_rank,
               scope_floor_rank: x.scope_floor_rank, lower_rank: red.lower_rank, effective_rank: x.effective_rank,
               fails_by_lane: Object.assign({}, st.fails_by_lane), stagnation: x.stagnation,
               excluded: red.excluded, top_quota_left: x.top_quota_left, allowed: red.allowed, feasible: red.feasible },
    p1_reason: red.reason });
  return red;
}
// GATED LIVE path (route_decider=p1). NOT the default and NOT reached unless explicitly selected; a later
// E1 canary flips it on (separate go). Reuses the shadow state and the pure P1 reducer, issues a host
// dispatch id, and honours the kill switch and the top-lane quota exactly like the other deciders.
function __p1Pick(p, o, scope) {
  return __routeSerial(scope, async () => {
    const label = String((o && o.label) || '');
    const cls = __routeScopeClass(scope);
    if (!__p1Ladder[scope]) __p1Ladder[scope] = __p1NewState(cls);
    const st = __p1Ladder[scope];
    st.occurrences++;
    const x = __p1HostInput(scope, cls);
    const red = __p1Reduce(x);
    st.model = red.model; st.lane = red.model ? __routeRank(red.model) : -1; st.why = red.reason;
    __routeAudit.push({ event: 'decide', decider: 'p1', scope, label, scope_class: cls, seq: st.occurrences,
      decided: red.model, lower_rank: red.lower_rank, allowed: red.allowed, feasible: red.feasible,
      scope_floor_rank: x.scope_floor_rank, effective_rank: x.effective_rank, stagnation: x.stagnation,
      excluded: red.excluded, reduce: red, why: red.reason });
    if (!red.model) {
      __routeAudit.push({ event: 'skip', decider: 'p1', scope, label, seq: st.occurrences, why: 'deferred: no feasible lane' });
      return { skip: true, deferred: true, scope, reason: 'no feasible lane (deferred)' };
    }
    if (__routeOverBudget()) {
      __routeAudit.push({ event: 'skip', decider: 'p1', scope, label, seq: st.occurrences, why: 'kill switch tripped before the worker' });
      return { skip: true, scope, reason: 'output-token cap reached' };
    }
    if (red.model === ROUTE_MODEL_BRAIN) __routeTopUsed++;        // consume a top-lane unit, like the other deciders
    const id = `d${++__routeDispatchSeq}`;
    st.effective_rank = Math.max(st.effective_rank, __routeRank(red.model));
    const rec = { id, label, scope, seq: st.occurrences, model: red.model, outcome: null, decider: 'p1' };
    __routeDispatchById[id] = rec;
    (__routeDispatches[label] = __routeDispatches[label] || []).push(rec);
    __routeAudit.push({ event: 'dispatch', decider: 'p1', scope, label, dispatch_id: id, seq: st.occurrences,
                        phase: (o && o.phase) || '', model: red.model, capped: false });
    return { model: red.model, scope, dispatch_id: id };
  });
}
// GATED LIVE outcome handler (route_decider=p1). Binds by the host-issued dispatch id like the eikos path,
// then updates P1's measured state via __p1Observe. Reached only when ROUTE_P1_ON.
function __p1OutcomeLive(scope, ok, evidence, kind, source, label, dispatchId) {
  const d = dispatchId != null ? __routeDispatchById[dispatchId] : null;
  const why = dispatchId == null ? 'no dispatch id' : !d ? 'unknown dispatch id'
    : (d.label !== String(label || '') || d.scope !== scope) ? 'dispatch id issued for another label or scope'
    : d.outcome != null ? `duplicate: outcome already recorded (${d.outcome})` : '';
  if (why) {
    __routeAudit.push({ event: 'outcome_ignored', decider: 'p1', scope, label: label || '',
                        dispatch_id: dispatchId == null ? null : dispatchId, ok, kind, why });
    return;
  }
  d.outcome = ok ? 'ok' : (kind || 'work_product');
  __p1Observe(scope, d.model, ok, kind || 'work_product');
  const ev = String(evidence == null ? '' : evidence).slice(0, 300);
  const st = __p1Ladder[scope];
  // eikos v2 E1 (bug 2): emit ONE terminal outcome per completed dispatch — INCLUDING successes, which
  // previously returned here without any audit event (their status lived only in __routeDispatchById).
  if (ok) {
    __routeAudit.push({ event: 'outcome', decider: 'p1', scope, label: label || '', dispatch_id: d.id, seq: d.seq,
      model: d.model, ok: true, kind: 'ok', evidence: ev, source: source || 'host',
      effective_rank: st ? st.effective_rank : null, scope_floor_rank: st ? st.floor_rank : null,
      stagnation: st ? st.stagnation : null });
    return;
  }
  __routeAudit.push({ event: 'fail', decider: 'p1', scope, label: label || '', dispatch_id: d.id, seq: d.seq,
    model: d.model, kind: kind || 'work_product', evidence: ev, source: source || 'host',
    fails_on_lane: st ? (st.fails_by_lane[d.model] || 0) : 0, scope_floor_rank: st ? st.floor_rank : null,
    stagnation: st ? st.stagnation : null });
}
// eikos v2 E1 (bug 1): route a NON-ENGINEER worker's attributable terminal outcome to P1 ONLY — the
// gated live-P1 handler under route_decider=p1, else P1's SHADOW state. It NEVER touches the legacy
// sonnet/eikos ladder, so wiring these signals (e.g. the committer's {committed:false}) leaves the
// default sonnet/eikos run byte-identical while giving P1's observer the work_product/success signal it
// was being starved of. The dispatched model is resolved from the host dispatch id when present (eikos /
// live-P1), else from the scope's shadow last_dispatch_model (sonnet). agentT's null-return path already
// reports `no_result` for these workers; this adds the non-null success/failure signal it cannot see.
function __p1WorkerOutcome(scope, ok, evidence, kind, source, label, dispatchId) {
  if (!ROUTING_ON || !scope) return;
  if (ROUTE_P1_ON) { __p1OutcomeLive(scope, ok, evidence, kind || 'work_product', source, label, dispatchId); return; }
  // SHADOW path (sonnet/eikos live). eikos v2 E1 (R1 hardening): when a host dispatch id is present, bind to
  // its IMMUTABLE record, VALIDATE scope+label and DEDUPLICATE — replaying one commit/verify outcome twice
  // must NOT double-count and promote the shadow floor. The model is the one ACTUALLY dispatched (d.model),
  // not the scope's mutable last_dispatch_model, so overlapping same-scope dispatches attribute correctly.
  const d = dispatchId != null ? __routeDispatchById[dispatchId] : null;
  if (dispatchId != null) {
    const why = !d ? 'unknown dispatch id'
      : (d.scope !== scope || d.label !== String(label || '')) ? 'dispatch id issued for another label or scope'
      : d.p1Outcome != null ? `duplicate: p1 outcome already recorded (${d.p1Outcome})` : '';
    if (why) {
      __routeAudit.push({ event: 'p1_worker_outcome_ignored', decider: ROUTE_EIKOS_ON ? 'eikos' : 'sonnet',
        scope, label: label || '', dispatch_id: dispatchId, ok: !!ok, kind: kind || 'work_product', why });
      return;
    }
  }
  const model = d ? d.model : (__p1Ladder[scope] ? __p1Ladder[scope].last_dispatch_model : null);
  __p1Observe(scope, model, ok, kind || 'work_product');   // shadow state only
  if (d) d.p1Outcome = ok ? 'ok' : (kind || 'work_product');
  const st = __p1Ladder[scope];
  __routeAudit.push({ event: 'p1_worker_outcome', decider: ROUTE_EIKOS_ON ? 'eikos' : 'sonnet', scope,
    label: label || '', ok: !!ok, kind: kind || 'work_product', model: model || null,
    evidence: String(evidence == null ? '' : evidence).slice(0, 300),
    fails_by_lane: st ? Object.assign({}, st.fails_by_lane) : {},
    scope_floor_rank: st ? st.floor_rank : null, stagnation: st ? st.stagnation : null });
}
// eikos v2 E1 (R8 / Astra re-review #9 BUG 3): the ONE verdict table for a dispatched commit attempt
// (initial / retry). It routes EVERY attempt's correctly-bound terminal outcome to P1 via
// __p1WorkerOutcome (shadow by default): committed===true -> success (work_product ok); committed===false
// EXPLICIT -> a real work_product failure; a null receipt OR a non-null receipt WITHOUT an explicit
// committed verdict -> infrastructure/AMBIGUOUS (kind no_result, which moves nothing) — NEVER mis-booked as
// a work_product failure. (A null was already reported no_result by agentT; __p1WorkerOutcome DEDUPLICATES
// by dispatch id, so this is idempotent.) Routed-only — routing=false never reaches the commit salvage.
const isPfNote = (n) => {
  const r = String(n || '');
  if (/(?:^|[\n;:=`'">]|\bstatus\b[^\n]{0,120}?)\s*\?\?\s+\S/i.test(r) ||
      /(?:^|\n|; )(?:[MADRCUT]{2}| [MADRCUT]|[MADRCUT] ) \S/.test(r) ||
      /(?:[Ss]tatus|--porcelain)[^;\n]*?(?:[:=>] *|\b(?:returned|output|showed|printed)\b +)(?:(?:(?: +|[`'"]) [MADRCUT]|[`'"]?(?:[MADRCUT]{2}|[MADRCUT] |[MDRCUT])) \S|[`'"]?A \S+[./\\]\S*)/.test(r)) return true;
  const s = r
    .replace(/--[a-z0-9-]+(?:=[^\s,;:'":]+)?/gi, ' ')
    .replace(/\s+/g, ' ')
    .replace(/\b(?:no|zero|without|0)\s+(?:untracked|dirty)\b|\bclean\s*(?:\(\s*|,\s*)including\s+untracked(?:\s+files?)?(?=\s*(?:[).,;]|$))\s*\)?|\bpreflight(?:\s+checks?)?\s+(?:passed|ok|succeeded|clean)\b/gi, 'clean');
  return /(?:^|[^a-z0-9])(?:preflight|dirty|not[\s_-]*clean|unclean|untracked|status[\s_:=-]+(?:fail\w*|err\w*|non[\s_-]*zero|(?:exit(?:ed)?|return(?:ed)?|rc|code)[\s_:=-]+(?:(?:with|code|status|exit)[\s_:=-]+){0,2}(?:0*[1-9]\d*|non[\s_-]*zero))|head[\s_-]+(?:moved|mismatch\w*|changed|drift\w*)|missing[\s_-]+(?:expected|pre|head|pin)|write[\s_-]+pre[\s_-]*head|pre[\s_-]*head[\s_-]+(?:fail\w*|miss\w*|mismatch\w*)|rev-parse[\s_-]+(?:head[\s_-]+)?fail\w*|cd[\s_-]+fail\w*)/i.test(s);
};
function classifyCommitReceipt(res) {
  if (res == null || typeof res !== 'object') return 'no_result';
  const hasPf = res.preflight_failed === true || res.failure_phase === 'preflight' || isPfNote(res.note);
  const badPhase = typeof res.failure_phase === 'string' && res.failure_phase !== '' && res.failure_phase !== 'none';
  const hasFail = hasPf || badPhase || res.rollback_proven === true;
  if (res.committed === true) return hasFail ? 'contradictory_success' : 'confirmed';
  if (hasPf) return 'preflight_fail';
  if (res.committed === false) return (res.failure_phase === 'post_apply' && res.rollback_proven === true) ? 'clean_rollback' : 'unproven_rollback';
  return hasFail ? 'contradictory_fail' : 'no_verdict';
}
function __commitAttemptOutcome(receipt, route, scopeLabel) {
  if (!ROUTING_ON) return;
  const did = (route && route.dispatch_id) || null;
  const sc = __routeScope(scopeLabel);
  const cls = classifyCommitReceipt(receipt);
  if (cls === 'confirmed') {
    __p1WorkerOutcome(sc, true, 'committed=true', 'work_product', 'host', scopeLabel, did);
  } else if (cls !== 'no_result' && cls !== 'no_verdict') {
    __p1WorkerOutcome(sc, false, receipt.committed === false ? 'committed=false' : `commit_${cls}`, 'work_product', 'host', scopeLabel, did);
  } else {
    __p1WorkerOutcome(sc, false,
      receipt == null ? 'no_result: no transcript/ambiguous (writer termination unconfirmed)'
                      : 'no_result: receipt without an explicit committed verdict (ambiguous, not a work_product failure)',
      'no_result', 'host', scopeLabel, did);
  }
}
// Report summary: how often P1 would have differed from the live pick, and the direction of each difference.
function __p1ShadowSummary() {
  const ev = __routeAudit.filter((e) => e.event === 'p1_shadow');
  const differ = ev.filter((e) => e.differ === true);
  const byDir = {};
  differ.forEach((e) => {
    const k = `${e.live_pick || 'defer'}->${e.p1_pick || 'defer'}`;
    byDir[k] = (byDir[k] || 0) + 1;
  });
  const cheaperOrEqual = differ.filter((e) => e.p1_pick && e.live_pick &&
    __routeRank(e.p1_pick) <= __routeRank(e.live_pick)).length;
  return { shadow_events: ev.length, differ: differ.length, p1_cheaper_or_equal: cheaperOrEqual, transitions: byDir };
}
// <<P1-ROUTER-END>>
// <<ROUTING-INLINE-END>>

// `route`, when given, is a host-owned object the caller keeps with its pipeline context: agentT writes
// the dispatch id the router issued (null if nothing was dispatched), and the caller passes it back with
// the outcome.
async function agentT(p, o, route) {
  if (!ROUTING_ON) return agentTCore(p, o);
  const pick = await __routePick(p, o);
  if (route) route.dispatch_id = pick.skip ? null : (pick.dispatch_id || null);
  if (pick.skip) {
    __routeSkipped[(o && o.label) || ''] = true;
    log(`  [route] ${(o && o.label) || 'agent'} skipped — ${pick.reason || 'output-token cap reached'}.`);
    return null;
  }
  if (pick.model) {                         // clone opts, don't mutate
    o = Object.assign({}, o, { model: pick.model });
    try { log(`  [route] ${(o && o.label) || 'agent'} @${(o && o.phase) || ''} -> ${pick.model}`); } catch (e) {}
  }
  // eikos v2 E1 (Astra re-review #6 — NIT): thread the host dispatch id the router just issued (the SAME
  // id written to `route.dispatch_id` above, and the one the abort `receipt_ref` keys on) into the agent
  // timeline event, so the commit's execution evidence is reachable BY DISPATCH ID end-to-end. Routed
  // calls only; routing=false never reaches here (it returned agentTCore(p, o) above with no id).
  const r = await agentTCore(p, o, pick.dispatch_id || null);
  // An engineer's cycle is judged by the oracle after verify (see the Optimize round), not here. For
  // every other worker the one deterministic failure visible at this layer is no result at all.
  if (pick.scope && !/^(eng|deep):/.test(pick.scope) && r == null) {
    __routeOutcome(pick.scope, false, 'no result (timeout, API fault or lost StructuredOutput)', 'no_result',
                   (o && o.label) || '', (o && o.label) || '', pick.dispatch_id);
  }
  return r;
}

// Per-call options (stripped before the agent call): timeout_ms overrides AGENT_TIMEOUT_MS, max_retries
// overrides AGENT_RETRIES, and timeout_marker makes a timeout return {__agent_timed_out, label} instead of
// null, for callers that must tell a hang from an empty answer.
async function agentTCore(p, o) {
  // eikos v2 E1 (Astra re-review #6 — NIT): the router's host dispatch id is threaded as an OPTIONAL 3rd
  // argument and read via `arguments` so this function's declared signature stays two-arg — the in-repo
  // routing test (scripts/test_eikos_route.js) slices the agentT region using this function's two-arg
  // declaration as its end sentinel, so a signature change would break that slice. null/absent when
  // non-routed (routing=false calls it with no id), so the recorded timeline event stays byte-identical.
  const dispatchId = arguments.length > 2 ? arguments[2] : null;
  const label = (o && o.label) ? o.label : 'agent';
  const timeoutMs = Number(o && o.timeout_ms) > 0 ? Number(o.timeout_ms) : AGENT_WAIT_MS;
  const timeoutMarker = !!(o && o.timeout_marker);
  const retries = Number(o && o.max_retries) > 0 ? Math.max(1, Number(o.max_retries)) : AGENT_RETRIES;
  if (o && ('timeout_ms' in o || 'timeout_marker' in o || 'max_retries' in o)) {
    o = Object.fromEntries(Object.entries(o).filter(([k]) => !['timeout_ms', 'timeout_marker', 'max_retries'].includes(k)));
  }
  if (ABL_B6 && typeof p === 'string') { const pre = ablDrainPrelude(); if (pre) p = pre + p; }
  for (let attempt = 1; attempt <= retries; attempt++) {
    const ev = tlAgent(p, o, attempt, dispatchId);   // record AT DISPATCH; ok=false until it resolves (dispatch id threaded for receipt-by-id — Astra re-review #6)
    try {
      if (typeof setTimeout !== 'function' || !(timeoutMs > 0)) {
        const r0 = await agent(p, o); if (ev && r0) ev.ok = true; return r0;
      }
      let to;
      const guard = new Promise((resolve) => {
        to = setTimeout(() => {
          log(`  [hung-agent guard] ${label} exceeded ${Math.round(timeoutMs / 60000)}min with no return — ` +
            `${timeoutMarker ? 'returning a timeout marker' : 'resolving null so the round proceeds'}.`);
          if (!timeoutMarker) TIMED_OUT_LABELS.add(label);
          resolve(timeoutMarker ? { __agent_timed_out: true, label } : null);
        }, timeoutMs);
      });
      // A timeout resolves null (returned as-is, no retry). An API/agent error rejects -> caught below.
      const r = await Promise.race([
        agent(p, o).then((rr) => { clearTimeout(to); return rr; }, (e) => { clearTimeout(to); throw e; }),
        guard,
      ]);
      if (ev && r) ev.ok = true;
      return r;
    } catch (e) {
      const msg = String(e && e.message ? e.message : e).slice(0, 200);
      if (attempt < retries) {
        log(`  [api-fault guard] ${label} attempt ${attempt}/${retries} hit an API/agent error (${msg}) — retrying so a transient outage doesn't kill the run.`);
        continue;
      }
      log(`  [api-fault guard] ${label} still failing after ${retries} attempts (${msg}) — resolving null so the workflow degrades gracefully instead of exiting.`);
      return null;
    }
  }
  return null;
}

// eikos v2 E1 (R4 round-4 / Astra re-review #4): the round-3 `agentGuaranteed` helper was removed with the
// restore-and-continue recovery it served (its only two call sites — the pre-attempt snapshot and the
// recovery dispatch — are gone under ABORT-AND-QUARANTINE). Nothing else needs a non-routed guaranteed
// dispatch, so the helper would be dead code.

// LANE STOP. A null from agentT does not stop the agent: a timed-out benchmark_engineer kept its UT
// runs on the GPU for 2+ hours after its lane had failed, and the retried lane timed out waiting for
// that GPU (GEAK #606). So before the lane ENDS on an agent that returned nothing, it stops everything
// still running under its EVAL_DIR and blocks gpu_lock.sh there (scripts/stop_lane_work.py). Only on
// lane-ending paths: the stop file blocks every later GPU command under EVAL_DIR. Non-fatal.
// The standalone runtime exposes a host hook that bypasses the saturated agent queue. Native
// Workflow hosts without that capability retain the best-effort, one-command agent fallback.
const STOP_LANE_SCHEMA = obj({ ok: { type: 'boolean' }, blocked: { type: 'boolean' },
  stopped: { type: 'array', items: { type: 'object', additionalProperties: true } },
  survivors: { type: 'array', items: { type: 'object', additionalProperties: true } } },
  ['ok', 'blocked', 'stopped', 'survivors']);
async function stopLaneWork(evalDir, reason, phaseName) {
  if (!evalDir) return null;
  let r;
  if (typeof agent.stopLaneWork === 'function') {
    try {
      r = await agent.stopLaneWork(evalDir, reason);
    } catch (e) {
      log(`  [lane-stop] ${reason}: host cleanup failed (${String(e)}; NON-FATAL).`);
      return null; // Do not fall back into the queue we are trying to unblock.
    }
  } else {
    const q = (s) => `'${String(s).replace(/'/g, `'\\''`)}'`;
    const cmd = `python3 ${q(`${WORKFLOW_DIR}/scripts/stop_lane_work.py`)} --eval-dir ${q(evalDir)} --block --reason ${q(reason)}`;
    r = await agentT(
      'You are the kernel lane\'s GPU release step. Run EXACTLY this command, once, and return its JSON ' +
      'stdout verbatim as StructuredOutput. It stops only processes inside this lane\'s EVAL_DIR and never ' +
      'signals your own shell or its ancestors. Do not edit it, retry it, or act on what it reports; a ' +
      'non-zero exit is a valid answer, so return what it printed.\n```bash\n' + cmd + '\n```',
      { phase: phaseName, label: 'stop:lane', schema: STOP_LANE_SCHEMA });
  }
  if (!r) { log(`  [lane-stop] ${reason}: the stop step returned nothing (NON-FATAL).`); return null; }
  const n = Array.isArray(r.stopped) ? r.stopped.length : 0;
  const left = Array.isArray(r.survivors) ? r.survivors.length : 0;
  log(`  [lane-stop] ${reason}: stopped ${n} process(es) under ${evalDir}${left ? `, ${left} still up` : ''}; gpu_lock.sh ${r.blocked ? 'blocked' : 'NOT blocked'} there.`);
  return r;
}

// The same release when the lane carries on without a timed-out agent (engineer, verify, integrate):
// stop and block only that agent's own dir, so the next round does not queue behind its GPU work.
// `dir` must be where the agent runs gpu_lock.sh, and nothing the lane still needs may run under it.
async function stopAfterTimeout(r, label, dir, phaseName) {
  if (r == null && TIMED_OUT_LABELS.delete(label)) await stopLaneWork(dir, `${label} timed out`, phaseName);
  return r;
}

// ---------------------------------------------------------------------------
// WALL-CLOCK DEADLINE (opt-in; absent => byte-identical to a build without it).
//   DEADLINE_EPOCH  unix seconds after which NO new optimization round may start.
//   NO_STOP_S       while more than this many seconds remain, the TechLead may not end the run on
//                   its own convergence gates; it gets exactly one forced re-plan.
//   ROUND_TAIL_S    seconds a round in flight at the deadline may run past it before the caller
//                   needs the lane back. Set, a round starts only if the longest finished round
//                   would end within it. Absent, any round may start before the deadline.
// In CODE and not in the caller's prose because the prose version was measured: a "fixed 4h window
// per kernel" comparison whose window had no implementation anywhere realised 1.55h to 15.22h, a
// 9.81x spread, and the comparison it existed to make was void. The loop below is
// `while (dispatched < BUDGET && noImprove < MAX_NO_IMPROVE)` — no time term. Emphatic prompt text
// is not a constraint, it is one more input to a judgement call.
// A workflow script has no clock (Date.now() is unavailable — it would break resume), so the time is
// read by a tiny low-effort agent. If that read FAILS the run is NOT killed: an unreadable clock
// returns Infinity, degrading to the old budget-only behaviour rather than truncating a healthy run.
const DEADLINE_EPOCH = (() => {
  const v = parseInt(A.deadline_epoch != null ? A.deadline_epoch : 0, 10);
  return Number.isFinite(v) && v > 0 ? v : 0;
})();
const NO_STOP_S = Math.max(0, parseInt(A.no_stop_s != null ? A.no_stop_s : 900, 10));
// Run-level cap on how many TechLead stops may be refused (forcedReplans is not reset per round).
// Not 1: the refusal must scale with the window, or a long budget is handed back early.
// Not unbounded: a role that truly cannot name a direction would spend the window planning.
const MAX_FORCED_REPLANS = Math.max(1, parseInt(A.max_forced_replans != null ? A.max_forced_replans : 6, 10));
const ROUND_TAIL_S = (() => {
  const v = parseInt(A.round_tail_s != null ? A.round_tail_s : -1, 10);
  return Number.isFinite(v) && v >= 0 ? v : null;
})();
let longestRoundS = 0;
let preRoundLeftS = null;
// Takes each pre-round clock read: the gap between two reads is the round between them. True when a
// round started now would outlast ROUND_TAIL_S past the deadline at the longest finished round's pace.
function roundWouldOutlastTail(leftS) {
  if (Number.isFinite(leftS) && preRoundLeftS != null) longestRoundS = Math.max(longestRoundS, preRoundLeftS - leftS);
  preRoundLeftS = Number.isFinite(leftS) ? leftS : null;
  return ROUND_TAIL_S != null && Number.isFinite(leftS) && leftS + ROUND_TAIL_S < longestRoundS;
}
const CLOCK_SCHEMA = { type: 'object', properties: { epoch: { type: 'number' } },
                       required: ['epoch'], additionalProperties: true };
let deadlineHit = false;
let forcedReplans = 0;

async function secondsLeft(tag) {
  if (!DEADLINE_EPOCH) return Infinity;
  const r = await agentT(
    `Run EXACTLY this command and nothing else:
\`\`\`bash
date +%s
\`\`\`
Return {"epoch": <the integer it printed>}. Do NOT modify any file and do NOT run anything else.`,
    { phase: 'Optimize', label: `clock ${tag}`, effort: 'low', schema: CLOCK_SCHEMA });
  if (!r || !Number.isFinite(r.epoch)) {
    log(`  [deadline] clock read failed at ${tag} — treating time as unlimited for this check.`);
    return Infinity;
  }
  return DEADLINE_EPOCH - r.epoch;
}

// --- Eikos shadow pilot (OFF unless eikos_shadow=round_continue) -----------------------------
// Plumbing pilot for research/eikos_decision_audit_20261001.md sec 5. At the round's effective
// continue/stop point it asks local Eikos the same question through ONE fixed command, records the
// answer, and NEVER lets it control the branch. When OFF nothing here runs and the lane is unchanged.
//   - State is frozen in code before the planning attempt it describes, and never contains the
//     TechLead's answer. Fields the lane does not track (noise_band) are "unknown", not estimated.
//   - Eikos is asked only where the host would itself permit a stop (the exact refusal predicate).
//     A fixed-window round, or an unreadable clock, is recorded as skipped with zero Eikos calls.
//   - A native workflow cannot write files or call HTTP, so the state travels inside one
//     shell-quoted command that a carrier agent runs verbatim; eikos_decide.py validates, asks,
//     and persists the first decision per logical key. The carrier relays the script's JSON, which
//     carries the state's SHA-256 rather than the state: a carrier was observed to parse a relayed
//     JSON string into an object, so the lane checks a hex digest it computes itself.
//   - The carrier gets ONE attempt and its own wait bound. Promise.race only stops the wait: the
//     agent is not cancelled and may finish later, but the script's first-persisted rule means a
//     late finish cannot change the recorded decision.
// <<EIKOS-SHADOW-START>>
const EIKOS_SHADOW_ON = String(A.eikos_shadow || '').split(',').map((x) => x.trim()).indexOf('round_continue') >= 0;
const EIKOS_CARRIER_MODEL = String(A.eikos_carrier_model || 'claude-sonnet-5-5');
const EIKOS_CARRIER_TIMEOUT_MS = Math.max(10000, parseInt(A.eikos_carrier_timeout_ms != null ? A.eikos_carrier_timeout_ms : 180000, 10));
const EIKOS_CLI_TIMEOUT_S = 30;
const EIKOS_SHADOW_LOG = [];
const EIKOS_ENVELOPE_SCHEMA = { type: 'object', properties: { status: { type: 'string' } },
                                required: ['status'], additionalProperties: true };
const eikosSpecialties = new Set();
let eikosLastOutcome = 'none';     // set from measurements at the end of each round

function eikosShellQuote(x) { return "'" + String(x).replace(/'/g, "'\\''") + "'"; }

// SHA-256 of a string's UTF-8 bytes, hex. Pure JS: the workflow sandbox has no crypto or
// TextEncoder, but has encodeURIComponent/unescape, which yield the UTF-8 bytes. The relay check
// compares this to the script's state_sha256 — a hex digest a carrier has no reason to reinterpret.
function eikosSha256(str) {
  const b = unescape(encodeURIComponent(String(str)));
  const K = [0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2];
  const H = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
  const bytes = [];
  for (let i = 0; i < b.length; i++) bytes.push(b.charCodeAt(i) & 0xff);
  const bitLen = bytes.length * 8;
  bytes.push(0x80);
  while (bytes.length % 64 !== 56) bytes.push(0);
  for (let i = 7; i >= 0; i--) bytes.push(i >= 4 ? 0 : (bitLen >>> (i * 8)) & 0xff);
  const rotr = (x, n) => (x >>> n) | (x << (32 - n));
  const W = new Array(64);
  for (let off = 0; off < bytes.length; off += 64) {
    for (let t = 0; t < 16; t++) {
      W[t] = (bytes[off + 4 * t] << 24) | (bytes[off + 4 * t + 1] << 16) | (bytes[off + 4 * t + 2] << 8) | bytes[off + 4 * t + 3];
    }
    for (let t = 16; t < 64; t++) {
      const s0 = rotr(W[t - 15], 7) ^ rotr(W[t - 15], 18) ^ (W[t - 15] >>> 3);
      const s1 = rotr(W[t - 2], 17) ^ rotr(W[t - 2], 19) ^ (W[t - 2] >>> 10);
      W[t] = (W[t - 16] + s0 + W[t - 7] + s1) | 0;
    }
    let [a, bb, c, d, e, f, g, h] = H;
    for (let t = 0; t < 64; t++) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const t1 = (h + S1 + ((e & f) ^ (~e & g)) + K[t] + W[t]) | 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const t2 = (S0 + ((a & bb) ^ (a & c) ^ (bb & c))) | 0;
      h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = bb; bb = a; a = (t1 + t2) | 0;
    }
    H[0] = (H[0] + a) | 0; H[1] = (H[1] + bb) | 0; H[2] = (H[2] + c) | 0; H[3] = (H[3] + d) | 0;
    H[4] = (H[4] + e) | 0; H[5] = (H[5] + f) | 0; H[6] = (H[6] + g) | 0; H[7] = (H[7] + h) | 0;
  }
  return H.map((x) => ('00000000' + (x >>> 0).toString(16)).slice(-8)).join('');
}

// The frozen state. Every field names its source; see the audit's provenance table.
function eikosSnapshot(roundNo, leftS, leftSource) {
  return {
    round: roundNo,
    directions_used: dispatched,                 // direction engineers dispatched (not $ or tokens)
    directions_budget: BUDGET,
    tracked_incumbent_speedup: cumulative,       // the lane's tracked best; commit NOT independently confirmed
    best_seen_speedup: bestSeen,                 // best verified candidate, committed or not
    rounds_without_improvement: noImprove,
    rounds_without_improvement_limit: MAX_NO_IMPROVE,
    last_round_outcome: eikosLastOutcome,
    specialties_dispatched: Array.from(eikosSpecialties).sort(),
    minutes_left: (DEADLINE_EPOCH && Number.isFinite(leftS)) ? Math.round(leftS / 60) : 'unknown',
    minutes_left_source: DEADLINE_EPOCH ? leftSource : 'no_deadline',
    noise_band: 'unknown',                       // not tracked by the lane; never estimated
    min_improve: MIN_IMPROVE,                    // configured threshold, not a noise measurement
    progress_delta: PROGRESS_DELTA,              // configured threshold, not a noise measurement
  };
}

// The host's own refusal predicate (the forced re-plan loop guard), evaluated on the same values.
function eikosStopPermitted(leftS) {
  if (DEADLINE_EPOCH && !Number.isFinite(leftS)) return { permitted: false, reason: 'clock_unavailable' };
  if (DEADLINE_EPOCH && leftS > NO_STOP_S && forcedReplans < MAX_FORCED_REPLANS) {
    return { permitted: false, reason: 'fixed_window' };
  }
  return { permitted: true, reason: null };
}

// Python json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False), for the decision digest.
// The digested fields are strings, booleans and null only (eikos_decide.py's wire contract): number
// formatting differs between the languages (Python 1.0, JavaScript 1), so no number is ever hashed.
function eikosCanonical(v) {
  if (v === null || typeof v !== 'object') return JSON.stringify(v === undefined ? null : v);
  if (Array.isArray(v)) return '[' + v.map(eikosCanonical).join(',') + ']';
  return '{' + Object.keys(v).sort().map((k) => JSON.stringify(k) + ':' + eikosCanonical(v[k])).join(',') + '}';
}
const EIKOS_DECISION_FIELDS = ['attempt_id', 'decision_attempt_id', 'logical_key', 'status', 'choice',
  'confidence', 'would_be_action', 'reused', 'persisted', 'receipt'];

function eikosRawChoice(p) {
  if (!p) return 'no_plan';
  if (p.stop) return 'stop';
  return (p.directions && p.directions.length) ? 'continue' : 'empty_directions';
}

function eikosCommand(stateJson, roundNo) {
  return `python3 -B ${eikosShellQuote(WORKFLOW_DIR + '/../e2e_workflow/scripts/eikos_decide.py')} ` +
    `--decision round_continue --scope ${eikosShellQuote(EVAL_DIR)} --round ${roundNo} ` +
    `--timeout-s ${EIKOS_CLI_TIMEOUT_S} --state-json ${eikosShellQuote(stateJson)}`;
}

// One attempt, own wait bound, no retries. Returns the envelope, or {__timeout} / {__error}.
async function eikosCarrier(stateJson, roundNo) {
  const prompt = `Run EXACTLY this command and nothing else:
\`\`\`bash
${eikosCommand(stateJson, roundNo)}
\`\`\`
It prints one JSON object. Return that object unchanged as StructuredOutput. Do NOT edit the command, do NOT modify any file, and do NOT run anything else.`;
  const opts = { phase: 'Optimize', label: `eikos:round_continue r${roundNo}`,
                 model: EIKOS_CARRIER_MODEL, schema: EIKOS_ENVELOPE_SCHEMA };
  const ev = (typeof tlAgent === 'function') ? tlAgent(prompt, opts, 1) : null;
  let to;
  const guard = new Promise((resolve) => { to = setTimeout(() => resolve({ __timeout: true }), EIKOS_CARRIER_TIMEOUT_MS); });
  const call = Promise.resolve().then(() => agent(prompt, opts)).then(
    (r) => { clearTimeout(to); return r; },
    (e) => { clearTimeout(to); return { __error: String((e && e.message) || e).slice(0, 200) }; });
  const r = await Promise.race([call, guard]);
  if (ev && r && !r.__timeout && !r.__error) ev.ok = true;
  return r;
}

// The shadow call at the effective decision point. The TechLead's decision is already final here.
// rawFinal / hostReason: when the harness itself changes the plan after the model answered (e.g. the
// unknown-peaks filter empties it), the model's own final choice is read BEFORE that change and the
// host's own stop reason is recorded, so a harness stop is never filed as the model's choice.
async function eikosShadowRound(roundNo, snap, firstChoice, finalPlan, forcedThisRound, leftS,
                                rawFinal, hostReason) {
  const finalChoice = eikosRawChoice(finalPlan);          // what the host acts on
  const effective = finalChoice === 'continue' ? 'continue' : 'stop';
  const exhausted = DEADLINE_EPOCH && Number.isFinite(leftS) && leftS > NO_STOP_S && forcedReplans >= MAX_FORCED_REPLANS;
  const rec = {
    decision: 'round_continue', round: roundNo,
    raw_model_choice: { first: firstChoice, final: rawFinal != null ? rawFinal : finalChoice },
    forced_replans_this_round: forcedThisRound,
    effective_baseline_action: effective,
    host_stop_reason: effective === 'stop'
      ? (hostReason || (exhausted ? 'forced_window_exhausted' : 'tech_lead_stop')) : 'none',
    state: snap, eligibility: eikosStopPermitted(leftS),
    carrier: null, envelope: null, relay_ok: null, decision_ok: null, receipt_ok: null,
    outcome: effective === 'stop' ? { next_round: 'not_observed' } : null,
  };
  EIKOS_SHADOW_LOG.push(rec);
  if (!rec.eligibility.permitted) { rec.carrier = { status: 'skipped', eikos_calls: 0 }; return rec; }
  const stateJson = JSON.stringify(snap);
  const env = await eikosCarrier(stateJson, roundNo);
  if (!env) {
    rec.carrier = { status: 'no_result' };
  } else if (env.__timeout) {
    rec.carrier = { status: 'timeout', wait_ms: EIKOS_CARRIER_TIMEOUT_MS,
                    note: 'wait ended; the carrier is not cancelled and may still finish; a late finish cannot change the first persisted decision' };
  } else if (env.__error) {
    rec.carrier = { status: 'error', error: env.__error };
  } else {
    // Did the script receive exactly the frozen state, and did its decision come back unaltered?
    // Both compared on digests computed here; a carrier that edits either is detected, not trusted.
    rec.relay_ok = env.state_sha256 === eikosSha256(stateJson);
    const dec = {};
    EIKOS_DECISION_FIELDS.forEach((k) => { dec[k] = env[k] === undefined ? null : env[k]; });
    rec.decision_ok = env.decision_sha256 === eikosSha256(eikosCanonical(dec));
    // A decision whose attempt receipt was not written is a collection failure, even when valid.
    rec.receipt_ok = env.receipt === 'written';
    rec.envelope = env;
    rec.carrier = { status: 'returned' };
  }
  try { log(`  [eikos-shadow] r${roundNo}: baseline=${effective}, eikos=${rec.envelope ? rec.envelope.choice + '/' + rec.envelope.would_be_action + ' (' + rec.envelope.status + ')' : rec.carrier.status}` +
            `${rec.relay_ok === false ? ', STATE RELAY MISMATCH' : ''}${rec.decision_ok === false ? ', DECISION ALTERED IN RELAY' : ''}` +
            `${rec.receipt_ok === false ? ', RECEIPT NOT WRITTEN' : ''}`); } catch (e) {}
  return rec;
}
// <<EIKOS-SHADOW-END>>

// Expert-skills injection. PURELY ADDITIVE: '' when OFF or the role is not a skills consumer, so both
// call sites (roleAgent, and the inline Optimize prompt) are byte-identical to the pre-feature build in
// those cases. When ON, appends an advisory pointer telling the agent to Read the fragment + query the
// skills index (scripts have no fs access).
function expertSkillsBlock(role) {
  if (!USE_EXPERT_SKILLS || !EXPERT_SKILL_ROLES.has(role) || !EXPERT_SKILLS_DIR) return '';
  return `\n\n## Expert skills (ADVISORY — opt-in, enabled this run)\n` +
    `Also Read ${WORKFLOW_DIR}/roles/_fragments/expert_skills.md and follow it: query ` +
    `${EXPERT_SKILLS_DIR}/index.yaml for skills whose \`match\` fits this op (operator/dtype/regime, and ` +
    `from_backend->to_backend for migration skills), whose \`scope\` is \`kernel\` (\`tuning\` entries ` +
    `belong to the e2e tuning phase and match every operator), and whose validation_status is ` +
    `\`validated\`, and ` +
    `treat each as a HIGH-PRIOR candidate to reproduce — advisory only, never overriding your isolated ` +
    `A/B vs the oracle, never reducing a result below the measured baseline.`;
}

// Appended to every role prompt only for multi-GPU jobs, so single-GPU prompts are unchanged. A
// UT-module multi-GPU task (UT_MR, known after Setup) gets the UT's own rules and its whole-UT limit
// as the lease run timeout; every other multi-GPU job, and Setup itself, gets the original text.
// The UT block does not repeat the original's "never background a lease": the roles start a long UT
// run in the background and poll it (one Bash call is killed after 10 min), so it says where the
// lease call goes in that recipe. A background command line that names a launcher (torchrun) matches
// gpu_lease.py's leaked-worker signature once its shell is gone, hence the script file for that case.
function multiGpuBlock(role) {
  if (!GPU_JOB) return '';
  const n = GPU_RESOURCE.gpusPerJob;
  if (!UT_MR) {
    return `\n\n## Multi-GPU job (GPUS_PER_JOB=${n})\n` +
      `Every GPU command of this op needs ${n} GPUs. \`GPU_ID\` is the group spec \`${GPU_JOB}\`: one ` +
      `\`gpu_lock.sh $GPU_ID <cmd>\` holds the whole group for the whole command and sets ` +
      `HIP_VISIBLE_DEVICES to the leased ids, so start every rank inside that one call (e.g. ` +
      `\`torchrun --nproc_per_node=${n} ...\`). Never call gpu_lock.sh from inside a leased command (it is ` +
      `rejected) and never background a lease (\`&\`, nohup). A leased command is killed after ` +
      `GEAK_GPU_RUN_TIMEOUT seconds (default 900); export a larger value for long runs such as a cold ` +
      `JIT build. Leases on the same GPUs serialize, so put the arms you compare into one run.`;
  }
  return `\n\n## Multi-GPU job (GPUS_PER_JOB=${n})\n` +
    `Every GPU command of this op needs ${n} GPUs. \`GPU_ID\` is the group spec \`${GPU_JOB}\`: one ` +
    `\`gpu_lock.sh $GPU_ID <cmd>\` holds the whole group for the whole command and sets ` +
    `HIP_VISIBLE_DEVICES to the leased ids, so start every rank inside that one call. This UT starts ` +
    `its own rank processes: run python3 unittest.py directly; do not wrap it in torchrun or another ` +
    `multi-process launcher. (Only a test whose own documented command is a launcher, e.g. ` +
    `\`torchrun --nproc_per_node=${n} ...\` in its config, keeps that command.) Never call gpu_lock.sh ` +
    `from inside a leased command (it is rejected) and never background anything inside one: the lease ends ` +
    `with its command. When a role step tells you to start a long UT run in the background and poll, put the ` +
    `whole \`gpu_lock.sh $GPU_ID <cmd>\` call inside that \`nohup bash -c '...'\` and wait for its \`UT_EXIT=\` ` +
    `line before the next GPU command and before you return. (For a launcher command, write the call into a ` +
    `script file and background that file: a background command line that names torchrun is reaped as a ` +
    `leaked worker.) A leased command is killed after GEAK_GPU_RUN_TIMEOUT seconds, and this job's limit is the ` +
    `UT's whole-run limit, ${UT_TOTAL_S} s: prefix every \`gpu_lock.sh\` and \`profile_kernel.sh\` ` +
    `call with \`GEAK_GPU_RUN_TIMEOUT=${UT_TOTAL_S}\` (the COMMANDMENT's GPU commands carry the same ` +
    `prefix). Leases on the same GPUs serialize, so put the arms you compare into one run.`;
}

// mode=mega reads a role file, then its short mode=mega fragment (each section replaces the same-named one).
const MEGA_ROLES = new Set(['tech_lead', 'deep_engineer', 'verify_engineer', 'benchmark_engineer',
  'update_experience']);
function roleAgent(role, phase, intro, inputs) {
  const file = `${WORKFLOW_DIR}/roles/${role}.md` + (MEGA && MEGA_ROLES.has(role)
    ? `, then ${WORKFLOW_DIR}/roles/_fragments/${role}_mega.md (its sections replace the same-named ones)` : '');
  const base = `You are the ${role}. PHASE=${phase}.
First Read ${file} and follow its instructions for PHASE=${phase}.
Read any knowledge files it points you to under ${WORKFLOW_DIR}/knowledge/.
Do all filesystem/shell work yourself (Bash/Read/Write). ${intro}

## Inputs
${cfg(inputs)}

Return ONLY the structured JSON the role file specifies (a StructuredOutput tool is forced).`;
  return base + expertSkillsBlock(role) + multiGpuBlock(role);
}

// ===========================================================================
// mode=mega (docs/mega/LEAN.md). The model does the work; the lane keeps what a single session cannot keep
// for itself: lanes that persist across rounds (a registry + STATE), a shared board, independent measurement,
// and acceptance gates decided here in code. Phases are the lane's own multi-GPU (UT_MR) path.
// ===========================================================================
const STR = { type: 'string' };
const NUM_N = { type: ['number', 'null'] };
const BOOL = { type: 'boolean' };
const STRS = { type: 'array', items: STR };
const ROWS = { type: 'array', items: { type: 'object', additionalProperties: true } };
const argList = (v) => (Array.isArray(v) ? v : String(v || '').split(','))
  .map((s) => String(s).trim()).filter(Boolean);
const TARGET_GUARDS = argList(A.target_guards);
const MEGA_FLOORS = A.regression_floor_by_guard && typeof A.regression_floor_by_guard === 'object'
  ? { ...A.regression_floor_by_guard } : {};   // region_ut may fill it (below the block)
// Width: independent full trajectories (one Claude session each on the whole operator), sized to what the 8-GPU
// measurement can carry; they share a board and may take each other's code. The framework never decomposes the task.
const MEGA_K = Math.max(1, parseInt(A.mega_directions || 2, 10) || 1);               // lanes per round
// Investment floor; a deadline_epoch run passes a large budget and lets time end it.
const MEGA_MIN_ATTEMPTS = Math.max(0,
  parseInt(A.mega_lane_min_attempts != null ? A.mega_lane_min_attempts : 6, 10) || 0);
const MEGA_TURN_S = Math.max(600, Number(A.mega_turn_s || 10800));                    // round window: one long session
// Round 1 may be wider and shorter (several different designs, then the evidence picks): MoE runs drew
// 1.52/1.43/1.39x one-launch results from two lanes each; Together's ensembles beat single trajectories.
const MEGA_K1 = Math.max(1, parseInt(A.mega_directions_r1 || 0, 10) || MEGA_K);
const MEGA_TURN_S1 = Math.max(600, Number(A.mega_turn_s_r1 || MEGA_TURN_S));
const megaTurn = (r) => (r === 1 ? MEGA_TURN_S1 : MEGA_TURN_S);
const MEGA_RESERVE_S = Math.max(600, Number(A.mega_final_reserve_s || 2700));
const MEGA_PAIRS = Math.max(4, parseInt(A.mega_pairs || 4, 10) || 4);
const MEGA_CONTROL = A.positive_control && typeof A.positive_control === 'object' ? A.positive_control
  : { how: 'a calibrated device-side delay inside the measured span on every rank',
    expected_pct_lo: -9, expected_pct_hi: -4 };
// lane: {id, parent*, tree, head, attempts, author_score, sent, score, verified_head, note, next, closed, seed}
// ladder: launches -> the best valid {lane, head, score, beats, per_case}
let stopReason = null, megaLanes = [], megaBest = null, megaLadder = {};
let megaBaseLaunches = {};
const megaBoard = () => `${EVAL_DIR}/board.md`;
const megaGpus = () => GPU_JOB || GPU_SINGLE;
const megaNum = (x) => (Number.isFinite(Number(x)) && Number(x) > 0 ? Number(x) : null);
const megaLaunch = (x) => megaNum((String(x ?? '').match(/\d+/) || [])[0]);   // verify may write "7 (+1 memcpy)"
// The deliverable = the editable paths (Analyze's modifiable_files, globs and placeholders such as
// "pkg/<new modules>" cut to their directory) plus files a head adds beside an editable file (a new kernel
// module; attn 12-10: all three finalists failed the final import without theirs); dev files elsewhere are
// not judged or shipped. mega_ab.py --only applies the same rule.
const megaEditable = () => [...new Set(((analysis && analysis.modifiable_files) || [])
  .map((x) => String(x).split(/\s/)[0])
  .map((x) => (/[*?[<{]/.test(x) ? x.slice(0, x.search(/[*?[<{]/)).replace(/[^/]*$/, '') : x).replace(/\/+$/, ''))
  .filter((x) => x && !/^\.*$/.test(x) && !x.startsWith('/') && !x.includes('..')))];
const megaNear = () => [...new Set(megaEditable().map((x) => x.replace(/\/?[^/]*$/, '')).filter(Boolean))];
// Shell: the deliverable diff a..b (editable paths, then files added beside them).
const megaDelivDiff = (git, a, b) => { const ed = megaEditable().map(shq).join(' ');
  const near = megaNear().map(shq).join(' '), ex = megaEditable().map((x) => shq(`:(exclude)${x}`)).join(' ');
  return `{ ${git} diff --no-renames --binary ${a} ${b} -- ${ed}; ${near ? `${git} diff --no-renames --binary ` +
    `--diff-filter=A ${a} ${b} -- ${near} ${ex}; ` : ''}}`; };
const megaMedian = (v) => {
  const s = [...v].sort((a, b) => a - b), m = s.length >> 1;
  return s.length ? (s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2) : null;
};
const megaTable = () => megaLanes.map(({ id, parent, tree, head, attempts, author_score, score, launches, closed,
  note, next, valid, valid_n }) => ({ lane_id: id, parent, tree, head, attempts, author_score,
  verified_score: score, launches, closed: !!closed, note, next,
  best_valid: valid ? { score: valid, launches: valid_n } : null }));
// Memory is the lane's experience store (WarmStart read, update_experience + experience write at the end):
// stored versions of this operator become seed lanes verified here like any head, so a repeated task starts at
// its best known version; the learned cards and the multi-GPU fusion method cards are optional reading.
let megaKbSeeds = [], megaSeedChecks = [], megaDelivered = {};
// Headroom: the lead's lower bound for the target case (bytes / bandwidth or compute, with its basis); every
// verified speedup is reported as the share of that floor it reaches, so a run shows whether more work can pay.
let megaFloor = null;
const megaFloorPct = (score) => {
  const c = megaFloor && (BASELINE_PER_CASE || []).find((r) => r && r.name === megaFloor.case);
  return c && c.latency_ms > 0 && score > 0 ? Math.round((100 * megaFloor.us * score) / (1000 * c.latency_ms)) : null;
};
const megaFloorNote = (score) => { const p = megaFloorPct(score);
  return p == null ? '' : ` ${p}% of the floor (${megaFloor.us} us on ${megaFloor.case}: ${megaFloor.basis}).`; };
// Without deadline_epoch mega keeps its own deadline (set at round 1); the lane's DEADLINE_EPOCH is not touched.
const MEGA_BUDGET_S = Math.max(3600, parseInt(A.mega_time_budget_s || 28800, 10) || 28800);
let megaDeadline = DEADLINE_EPOCH;
const megaEpoch = async (tag) => Number(String(((await megaRun('date +%s', tag)) || {}).out || '').trim()) || 0;
const megaLeft = async (tag) => {
  if (DEADLINE_EPOCH) return secondsLeft(tag);
  const t = megaDeadline ? await megaEpoch(`clock ${tag}`) : 0;
  return t ? megaDeadline - t : Infinity;
};
// Knowledge = this operator's own stored versions only (seed lanes, verified in the run, so they cannot lower the
// delivery); prose cards showed no measured gain across four cases on two GPUs and are not given.
// The store groups entries by direction; mode=mega labels them by launch count, one best entry per rung.
const megaDirection = (n) => (n ? `mega-${n}-launch` : '');
// The fewest launches with a verified stone.
const megaFrontier = () => Math.min(Infinity, ...Object.keys(megaLadder).map(Number));

// Noise for gate and calibration: 3x the median null deviation; one odd 8-rank run (MoE 2026-12: 54%, 8.2%)
// decides nothing.
const megaNoise = (devs) => 3 * (megaMedian(devs.map(Math.abs)) || 0);
// The measurement sees a known change: the control's median is in its band and at least 3 in 4 control pairs lie
// below the null arm's lower quartile (a rank separation). The 3x-noise bar is the gate's, not this check's: on a
// busy 8-rank box (MoE v10k, 12-09) a clean -5.2% control (12/12 below every null quartile) failed it and the run
// stopped with 1.4-1.5x one-launch heads unverified.
function megaCalibrated(pc) {
  const ctrl = (pc && pc.control_pairs_pct || []).map(Number).filter(Number.isFinite);
  const nul = (pc && pc.null_pairs_pct || []).map(Number).filter(Number.isFinite).sort((a, b) => a - b);
  const med = megaMedian(ctrl), q1 = nul[Math.floor((nul.length - 1) / 4)];
  const inBand = med >= Number(MEGA_CONTROL.expected_pct_lo) && med <= Number(MEGA_CONTROL.expected_pct_hi);
  return ctrl.length >= 4 && nul.length >= 4 && inBand && ctrl.filter((x) => x < q1).length >= 0.75 * ctrl.length;
}

// Precision in code, from errors the script read (mega_ab.py --err): per case and output the candidate's error may
// exceed the baseline's by mega_error_ratio or 5% of the task's tolerance, the wider (agents judged it both ways).
const MEGA_ERR_RATIO = Math.max(1, Number(A.mega_error_ratio || 1.25));
const megaErrArgs = () => Object.entries((bench && bench.ab_err) || {}).map(([k, v]) => ` --err ${shq(`${k}=${v}`)}`)
  .join('');
function megaAccuracyFail(rows) {
  if (!megaErrArgs()) return '';   // the UT reports no per-arm error: its own tolerance is the rule
  const ok = (rows || []).filter((x) => Number.isFinite(Number(x.base)) && Number.isFinite(Number(x.cand)));
  const lim = (b) => Math.max(b * MEGA_ERR_RATIO, b + (Number(bench.ab_err_tol) > 0 ? 0.05 * bench.ab_err_tol : 1e-4));
  const bad = ok.find((x) => Number(x.cand) > lim(Number(x.base)));
  return !ok.length ? 'no error rows' : bad ? `${bad.case} ${bad.output} ${bad.cand}/${bad.base}` : '';
}

// Acceptance (evidence in, verdict out): correctness, rules, precision, graph replay, a target win beyond the noise,
// floors, launches.
function megaGate(ver, pairsNeeded) {
  if (!ver) return { pass: false, why: 'no verify result' };
  if (says(ver.constraints, 'fail')) return { pass: false, why: 'task rule broken' };
  if (!says(ver.correctness, 'pass')) return { pass: false, why: 'correctness' };
  if (megaAccuracyFail(ver.accuracy)) return { pass: false, why: `precision ${megaAccuracyFail(ver.accuracy)}` };
  if (says(ver.graph_replay, 'fail')) return { pass: false, why: 'graph replay' };
  const pairs = Array.isArray(ver.pairs) ? ver.pairs : [];
  const cases = [...new Set(pairs.map((p) => String(p.case)))];
  const target = TARGET_GUARDS[0] || cases[0];
  const ratios = (c) => pairs.filter((p) => String(p.case) === c && megaNum(p.base_ms) && megaNum(p.cand_ms))
    .map((p) => p.base_ms / p.cand_ms);
  const noise = megaNoise((ver.null_pairs || []).filter((p) => megaNum(p.a_ms) && megaNum(p.b_ms))
    .map((p) => p.a_ms / p.b_ms - 1));
  if (!(ver.null_pairs || []).length) return { pass: false, why: 'no null pairs' };
  for (const l of ver.launches || []) {
    const base = megaLaunch(megaBaseLaunches[l.case]) || megaLaunch(l.base) || Infinity;
    if (base < megaLaunch(l.cand)) return { pass: false, why: `${l.case}: ${l.cand} launches` };
  }
  const t = ratios(target);
  const per_case = cases.map((c) => ({ name: c, speedup: megaMedian(ratios(c)), pairs: ratios(c).length }));
  const score = megaMedian(t);
  if (t.length < pairsNeeded) return { pass: false, why: `${t.length}/${pairsNeeded} target pairs`, score, per_case };
  const won = t.filter((r) => r > 1).length, v = { valid: true, score, per_case };   // valid: correct, any speed
  if (!(score > 1 + noise) || won < t.length - Math.floor(t.length / 5)) {   // one pair in 5 may lose
    return { ...v, pass: false, why: `target ${won}/${t.length} won, median vs 1+${noise.toFixed(4)}` };
  }
  for (const [c, f] of Object.entries(MEGA_FLOORS)) {
    if ((megaMedian(ratios(c)) ?? Infinity) < Number(f)) return { ...v, pass: false, why: `${c} below floor ${f}` };
  }
  return { ...v, pass: true, why: '', noise };
}

const MEGA_PLAN_SCHEMA = obj({ lanes: { type: 'array', items: obj({ lane_id: STR, parent: STR, from_rung: NUM_N,
  goal: STR, rewind_to: STR }, ['lane_id', 'goal']) }, close: STRS, stop: BOOL, reasoning: STR,
  floor: obj({ case: STR, memory_us: NUM_N, compute_us: NUM_N, comm_us: NUM_N, basis: STR }) }, ['lanes']);
const MEGA_AUTHOR_SCHEMA = obj({ lane_id: STR, tree: STR, head: STR, correctness: STR, author_score: NUM_N,
  per_case: ROWS, launches: NUM_N, note: STR, next: STR }, ['lane_id', 'tree', 'head', 'correctness']);
const MEGA_VERIFY_SCHEMA = obj({ correctness: STR, constraints: STR, pairs: ROWS, null_pairs: ROWS, launches: ROWS,
  graph_replay: STR, error_check_out: STR, notes: STR }, ['correctness', 'pairs']);
const megaState = () => ({ lanes: megaLanes, best: megaBest && megaBest.id, base_launches: megaBaseLaunches,
  ladder: megaLadder, floor: megaFloor });
// The positive control runs beside round 1 (25 of 34 min before the first author on MoE); a failed one accepts
// nothing.
let megaCal = null;
const megaCalOk = async () => !!megaCal && megaCalibrated(((await megaCal) || {}).positive_control);

// Independent measurement of one head; the gate decides. A later, lower result never replaces a higher one.
async function megaCheck(l, head, round) {
  if (!(await megaCalOk())) return;
  const out = `${EVAL_DIR}/round_${round}/${l.id}/verify_${head.slice(0, 7)}`;
  let ver, ab = megaScripted() ? await megaScript(l, head, out, MEGA_PAIRS, `mega:ab r${round} ${l.id}`) : undefined;
  if (megaUnread(ab)) ab = undefined;
  if (ab !== undefined) {   // the script measures the deliverable; verify adds launches, replay, rules
    const v = ab && ab.correctness === 'pass' &&
      await megaVerify(l, head, out, 0, `mega:verify r${round} ${l.id}`, true);
    ver = ab && { ...(v || {}), correctness: v ? ab.correctness : 'fail', pairs: ab.pairs, null_pairs: ab.null_pairs,
      accuracy: ab.accuracy };
  } else {
    ver = await megaVerify(l, head, out, MEGA_PAIRS, `mega:verify r${round} ${l.id}`);
    if (ver && megaErrArgs()) ver.accuracy = ((await megaChecked(ver.error_check_out, `${out}/err.out`, l.id)) || {})
      .accuracy;
  }
  const g = megaGate(ver, MEGA_PAIRS);
  if (g.pass && megaScripted()) megaAb[head] = ver;   // the final tops it up
  log(`Mega r${round}: ${l.id} ${head.slice(0, 7)} author ${l.sent}x, ` +
    `verify ${g.score ? g.score.toFixed(4) : '-'}x ${g.pass ? 'PASS' : `fail (${g.why})`}.`);
  // launches per call per rank
  const n = Math.max(0, ...(ver && ver.launches || []).map((x) => megaLaunch(x.cand) || 0)) || null;
  if (g.valid && n && !(megaLadder[n] && megaLadder[n].score >= g.score)) {
    megaLadder[n] = { lane: l.id, head, score: g.score, beats: g.pass, per_case: g.per_case };
  }
  if (g.pass && !(l.score >= g.score)) Object.assign(l, { score: g.score, per_case: g.per_case, verified_head: head });
  if (g.valid && n && (!l.valid_n || n < l.valid_n || (n === l.valid_n && g.score > l.valid))) {   // lowest rung
    Object.assign(l, { valid: g.score, valid_n: n });
  }
}
const megaOnly = () => (megaEditable().length   // the deliverable: base + the head's changes under the editable paths
  ? ` --base-rev $(git -C ${CANONICAL} rev-parse HEAD) --only ${shq(megaEditable().join(','))}` : '');
// Correctness on both trees with every output's error read by the script (verify runs it as its correctness step).
const megaErrCmd = (l, head, out) => `mkdir -p ${out} && cd ${EVAL_DIR}/baseline && bash ${WORKFLOW_DIR}/scripts/` +
  `gpu_lock.sh ${megaGpus()} python3 ${WORKFLOW_DIR}/scripts/mega_ab.py --cand-tree ${l.tree} --cand-head ${head} ` +
  `--perf true --correct ${shq(bench.ab_correct_cmd)} --pairs 0 --nulls 0 --scratch ${out}/err${megaOnly()}` +
  `${megaErrArgs()} | tee ${out}/err.out`;
function megaVerify(lane, head, outDir, pairs, label, timed = false) {
  return agentT(roleAgent('verify_engineer', 'verify', `Measure lane ${lane.id} at ${head}.`, {
    ...(timed ? { TIMED_BY_SCRIPT: 'true' } : megaErrArgs() ? { ERROR_CHECK: megaErrCmd(lane, head, outDir) } : {}),
    TASK, CAND_TREE: lane.tree, CAND_HEAD: head, BASELINE_TREE: `${EVAL_DIR}/baseline`, PAIRS: pairs,
    OUTPUT_DIR: outDir, TARGET_GUARDS, BASELINE_PER_CASE, GPU_ID: megaGpus(),
    GPUS_PER_JOB: String(GPU_RESOURCE.gpusPerJob), SKILL_DIR: WORKFLOW_DIR, COMMANDMENT, EDITABLE: megaEditable(),
  }), { phase: 'Verify', label, schema: MEGA_VERIFY_SCHEMA, timeout_ms: 2 * MEGA_TURN_S * 1000,
    timeout_marker: true });
}

// Timing comes from a fixed script running the task's own UT on the deliverable in one lease (scripts/mega_ab.py),
// not an agent's report; a checksum guards the transcription. A head verified this way gets only its verify's pairs
// again at the final, pooled with them (MoE 12-10: a full 2x re-measure took 1 h); a fresh half still checks the
// pick (the best of many verifies is biased high). Without the script the final is an agent verify, 2x the pairs.
const shq = (x) => `'${String(x).replace(/'/g, "'\\''")}'`;
const megaAb = {};   // head -> its passing verify, timed by the script
let megaNoAb = false;   // the script read no timing from the UT (MoE 12-10: no ab_regex, 1 h for 0 pairs)
const megaScripted = () => !!(bench && bench.ab_perf_cmd) && !megaNoAb;
const megaUnread = (j) => { if (!j || j.correctness !== 'pass' || (j.pairs || []).length) return false;
  log('Mega: the A/B script read no timing lines from the UT (ab_regex?); verify measures instead.');
  return (megaNoAb = true); };
async function megaScript(l, head, out, pairs, label) {
  const r = await megaRun(`mkdir -p ${out} && cd ${EVAL_DIR}/baseline && GEAK_GPU_RUN_TIMEOUT=7200 ` +
    `bash ${WORKFLOW_DIR}/scripts/gpu_lock.sh ${megaGpus()} python3 ${WORKFLOW_DIR}/scripts/mega_ab.py ` +
    `--cand-tree ${l.tree} --cand-head ${head} --perf ${shq(bench.ab_perf_cmd)} ` +
    `--correct ${shq(bench.ab_correct_cmd || '')} --pairs ${pairs} --scratch ${out}/ab${megaOnly()}` +
    `${bench.ab_regex ? ` --regex ${shq(bench.ab_regex)}` : ''}` +
    `${megaErrArgs()} | tee ${out}/ab.out`, label);
  return megaChecked(r && r.out, `${out}/ab.out`, l.id);
}
async function megaFinalGate(l, head, out = `${EVAL_DIR}/final/${l.id}_${head.slice(0, 7)}`) {
  if (!megaScripted()) {
    return megaGate(await megaVerify(l, head, out, 2 * MEGA_PAIRS, `mega:final ${l.id}`), 2 * MEGA_PAIRS);
  }
  const v = megaAb[head], j = await megaScript(l, head, out, (v ? 1 : 2) * MEGA_PAIRS, `mega:final ${l.id}`);
  if (megaUnread(j)) return megaFinalGate(l, head, out);
  const both = v && j && { ...v, ...j, pairs: [...v.pairs, ...j.pairs], null_pairs: [...v.null_pairs, ...j.null_pairs],
    launches: v.launches, graph_replay: v.graph_replay };
  return megaGate(v ? both : j && { ...j, constraints: 'pass' }, 2 * MEGA_PAIRS);
}
// The script's JSON line against its checksum; a failing relay is read again from the file (MoE 12-06 lost a 1.40x).
async function megaChecked(o, file, id) {
  const sum = (j) => [...j].reduce((a, c) => (a + c.charCodeAt(0)) % 1000000007, 0);
  for (let i = 0; i < 3; i++, o = ((await megaRun(`tail -n 2 ${file}`, `mega:reread ${id}`)) || {}).out) {
    const [j, s] = String(o || '').trim().split('\n').slice(-2);
    if (j && Number(String(s).split(' ')[1]) === sum(j)) return JSON.parse(j);
  }
  return null;
}
// One small agent turn that does exactly one command (state file I/O, installing the winner).
const megaRun = (cmd, label) => agentT(`Run EXACTLY this and nothing else:\n\`\`\`bash\n${cmd}\n\`\`\`\n` +
  'Return {"ok": true, "out": "<stdout>"} if it exits 0, else {"ok": false, "out": "<output>"}.',
{ phase: 'Optimize', label, effort: 'low', schema: obj({ ok: BOOL, out: STR }, ['ok']) });

const MEGA_STRATEGY = {
  beforeRound: async (round) => {
    if (round === 1 && !megaDeadline) {   // no deadline from the caller: the default budget from now
      const t = await megaEpoch('mega:clock');
      if (t > 0) megaDeadline = t + MEGA_BUDGET_S;
      log(`Mega WARNING: no deadline_epoch; ` +
        (megaDeadline ? `using mega_time_budget_s=${MEGA_BUDGET_S} from now.` : 'clock unreadable, rounds only.'));
    }
    if (round === 1 && STATE_DIR && String(A.mega_resume_state) === 'true') {
      const r = await megaRun(`cat ${STATE_DIR}/mega_state.json`, 'mega:resume');
      try {
        const s = JSON.parse(r.out);
        megaLanes = s.lanes || []; megaBaseLaunches = s.base_launches || megaBaseLaunches; megaLadder = s.ladder || {};
        megaFloor = s.floor || null;
        megaBest = megaLanes.find((l) => l.id === s.best) || null;
        log(`Mega: resumed ${megaLanes.length} lane(s).`);
      } catch (e) { log('Mega: no state to resume.'); }
    }
    // Up to 3 calibration leases, pairs pooled: 4 null pairs on 8 ranks can set the noise alone (MoE v7, 12-05).
    megaCal = megaCal || (async () => {
      const pool = { control_pairs_pct: [], null_pairs_pct: [] };
      for (let i = 1; i <= 3 && !(i > 1 && megaCalibrated(pool)); i++) {
        const r = await agentT(roleAgent('benchmark_engineer', 'calibrate', 'Prove the measurement sees a change.', {
          WORKSPACE: `${EVAL_DIR}/baseline`, EVAL_DIR, SKILL_DIR: WORKFLOW_DIR, GPU_ID: megaGpus(),
          POSITIVE_CONTROL: MEGA_CONTROL, TARGET_GUARDS, COMMANDMENT, ...(i > 1 ? { POOLED_SO_FAR: pool } : {}),
        }), { phase: 'Benchmark', label: i > 1 ? `mega:calibrate ${i}` : 'mega:calibrate',
          schema: obj({ positive_control: { type: 'object' } }, ['positive_control']) });
        for (const k of Object.keys(pool)) pool[k].push(...((r && r.positive_control && r.positive_control[k]) || []));
        if (!megaCalibrated(pool)) {
          log(`Mega: calibration ${i}: control median ${megaMedian(pool.control_pairs_pct.map(Number))}%, ` +
            `noise ${megaNoise(pool.null_pairs_pct.map(Number))}%; pooling another lease.`);
        }
      }
      return { positive_control: pool };
    })();
    if (round === 1 && megaKbSeeds.length && !megaLanes.some((l) => l.seed)) {   // stored versions, verified here
      const ed = shq(megaEditable().join(','));
      for (const k of megaKbSeeds) {
        const tree = `${EVAL_DIR}/lanes/${k.id}`;
        const r = await megaRun(`rm -rf ${tree} && git clone -q ${CANONICAL} ${tree} && ` +
          `python3 ${EXPERIENCE_STORE} remap --patch ${shq(k.patch)} --out ${tree}.diff --editable ${ed} ` +
          `--workspace ${tree} >/dev/null; cd ${tree} && ` +
          `{ git apply ${tree}.diff 2>/dev/null || git apply ${shq(k.patch)}; } && git add -A && ` +
          `git -c user.name=mega -c user.email=mega@local commit -qm 'kb seed ${k.direction || k.id}' && ` +
          'git rev-parse HEAD', `mega:seed ${k.id}`);
        const head = String((r && r.ok && r.out) || '').trim().split('\n').pop();
        if (!/^[0-9a-f]{40}$/.test(head)) { log(`Mega: seed ${k.id} did not apply.`); continue; }
        const l = { id: k.id, parent: 'experience store', parent_tree: CANONICAL, parent_head: '', tree, head,
          seed: k.exp_dir, attempts: MEGA_MIN_ATTEMPTS, score: null,
          note: `stored ${k.direction || 'version'}, ${k.speedup}x in an earlier run` };
        megaLanes.push(l); l.sent_key = head; megaSeedChecks.push(megaCheck(l, head, 1));
      }
    }
    if (round > 1 && !(await megaCalOk())) {
      stopReason = 'the positive control did not separate from the null arm';
      return { stop: true };
    }
    const left = await megaLeft(`mega-r${round}`);
    if (left < MEGA_RESERVE_S + 600) {
      stopReason = `${Math.round(left / 60)} min left, kept for the final verify`;
      return { stop: true };
    }
    return { left };
  },
  plan: async (round, remaining, pre) => {
    // The fusion target keeps two structures while their verified heads on the lowest rung are within 15% of each
    // other: first drafts do not rank structures (attn TP4 12-10: 0.490x vs 0.498x, the dropped one was the
    // structure a bare session took to 1.2x). One extra slot holds the second.
    const fr = megaFrontier(), rivals = megaLanes.filter((l) => round > 1 && !l.closed && l.valid_n === fr)
      .sort((a, b) => b.valid - a.valid);
    // Correction: a leader still below the baseline that gained under 3% since the last plan has stalled; the
    // best parked rival on that rung gets its slot back (TP4: flags 0.94x -> 0.947x while barrier waited 6 h).
    const lead = rivals[0];
    const stalled = lead && lead.valid < 1 && lead.valid_at_plan && lead.valid < lead.valid_at_plan * 1.03;
    for (const l of megaLanes) l.valid_at_plan = l.valid;
    const pair = rivals.length > 1 && (rivals[1].valid >= 0.85 * lead.valid || stalled) ? rivals.slice(0, 2) : [];
    const slots = Math.min((round === 1 ? MEGA_K1 : MEGA_K) + (pair.length ? 1 : 0), remaining);
    const reply = await agentT(roleAgent('tech_lead', 'plan_round', `Round ${round}: assign up to ${slots} lanes.`, {
      EVAL_DIR, BOARD: megaBoard(), ROUND: round, SLOTS: slots, LANES: megaTable(), LADDER: megaLadder,
      TURN_S: megaTurn(round),
      BEST: megaBest && { lane_id: megaBest.id, score: megaBest.score, per_case: megaBest.per_case },
      FLOOR: megaFloor && { ...megaFloor, best_pct: megaBest ? megaFloorPct(megaBest.score) : null },
      BASELINE_PER_CASE, TARGET_GUARDS, REGRESSION_FLOORS: MEGA_FLOORS, LANE_MIN_ATTEMPTS: MEGA_MIN_ATTEMPTS,
      MINUTES_LEFT: Number.isFinite(pre.left) ? Math.round(pre.left / 60) : null, COMMANDMENT,
      SKILL_DIR: WORKFLOW_DIR,
    }), { phase: 'Optimize', label: `mega:plan r${round}`, schema: MEGA_PLAN_SCHEMA });
    // The floor is the largest of the lead's bounds (they overlap in one kernel, so never their sum).
    const f = reply && reply.floor, fc = f && (BASELINE_PER_CASE || []).find((r) => r && r.name === f.case);
    const terms = f ? ['memory_us', 'compute_us', 'comm_us'].map((k) => +f[k] || 0) : [];
    f && (f.us = Math.max(0, ...terms));
    if (fc && f.us > 0 && f.us < fc.latency_ms * 1000) {
      megaFloor = { case: f.case, us: +f.us.toFixed(1), memory_us: terms[0], compute_us: terms[1], comm_us: terms[2],
        basis: String(f.basis || '').slice(0, 300) };
      log(`Mega r${round}: floor ${f.us} us on ${f.case} (${megaFloor.basis}).` +
        (megaBest ? ` Best:${megaFloorNote(megaBest.score)}` : ''));
    }
    const live = (id) => megaLanes.find((l) => l.id === id && !l.closed);
    for (const id of (reply && reply.close) || []) {
      const l = live(id);
      if (l && l.attempts >= MEGA_MIN_ATTEMPTS) { l.closed = true; log(`Mega r${round}: closed ${id}.`); }
      else if (l) log(`Mega r${round}: close of ${id} refused (${l.attempts}/${MEGA_MIN_ATTEMPTS} attempts).`);
    }
    const picked = [], ids = new Set(((reply && reply.lanes) || []).map((a) => a.lane_id));
    const held = pair.filter((l) => !ids.has(l.id)).length;   // slots kept for rivals the lead did not plan
    const take = (l, goal, rewind, cap = slots) => {
      if (picked.length >= cap || l.idle_until === round || picked.some((d) => d.lane === l)) return;
      l.rewind_to = /^[0-9a-f]{7,40}$/.test(String(rewind || '')) ? rewind : '';
      picked.push({ id: `r${round}_${l.id}`, lane: l, goal: String(goal || l.next || 'continue'), specialty: 'mega' });
    };
    for (const a of (reply && reply.lanes) || []) {
      if (live(a.lane_id)) take(live(a.lane_id), a.goal, a.rewind_to, slots - held);
      else if (/^[a-z0-9_]{1,40}$/.test(String(a.lane_id || '')) && !megaLanes.some((l) => l.id === a.lane_id)) {
        // A new lane starts from the baseline, another lane's head, or a rung's stone.
        const r = megaLadder[a.from_rung], p = megaLanes.find((l) => l.id === (r ? r.lane : a.parent) && l.head);
        const lane = { id: a.lane_id, parent: p ? p.id : 'baseline', parent_tree: p ? p.tree : CANONICAL,
          parent_head: p ? (r ? r.head : p.head) : '', tree: `${EVAL_DIR}/lanes/${a.lane_id}`, head: '',
          attempts: 0, score: null, seed: p ? p.seed : '' };
        if (picked.length < slots - held) { megaLanes.push(lane); take(lane, a.goal); }
      }
    }
    for (const l of pair) take(l, l.next);
    for (const l of megaLanes) if (!l.closed && l.attempts < MEGA_MIN_ATTEMPTS) take(l, l.next);   // investment floor
    if (!picked.length && megaLanes.some((l) => !l.closed && l.idle_until === round)) return { skip: true };
    if (!picked.length) { stopReason = (reply && reply.reasoning) || 'no lane planned'; return { stop: true }; }
    return { directions: picked };
  },
  // Persistence: a lane owns the round window (MEGA_TURN_S); an author that stops early takes another turn from its
  // own notes while 30 min remain, and a quick turn (<10 min) that commits nothing ends it. A head its author
  // measured above the best is verified at once, beside the next turn; the window waits only for the last verify.
  author: async (round, d) => {
    const l = d.lane;
    const now = () => megaLeft(`mega-a${round}-${l.id}`);
    const left0 = await now();
    let eng = null, turnLeft = left0, empty = false;
    const checks = [];
    for (let left = left0; ; left = await now()) {
      const windowS = Math.min(megaTurn(round) - (left0 - left), left - MEGA_RESERVE_S);
      if (eng && (!(Number.isFinite(left) && windowS > 1800) || (empty && turnLeft - left < 600))) break;
      turnLeft = left; const head0 = l.head;
      l.attempts += 1;
      const turnS = Math.round(Math.max(600, Math.min(megaTurn(round), windowS)));
      const peers = megaTable().filter((x) => x.lane_id !== l.id && !x.closed);
      eng = await agentT(roleAgent('deep_engineer', 'optimize', `Advance lane ${l.id} only.`, {
        LANE_ID: l.id, PEERS: peers, LANE_TREE: l.tree, LANE_HEAD: l.head, PARENT_TREE: l.parent_tree,
        PARENT_HEAD: l.parent_head, REWIND_TO: l.rewind_to || '', GOAL: d.goal, LAST_NOTE: l.note || '',
        BOARD: megaBoard(), TURN_S: turnS,
        BEST: megaBest && { lane_id: megaBest.id, score: megaBest.score }, LADDER: megaLadder, TARGET_GUARDS,
        REGRESSION_FLOORS: MEGA_FLOORS, GPU_ID: megaGpus(), GPUS_PER_JOB: String(GPU_RESOURCE.gpusPerJob),
        SKILL_DIR: WORKFLOW_DIR, COMMANDMENT, BASELINE_PER_CASE, OUTPUT_DIR: `${EVAL_DIR}/round_${round}/${l.id}`,
        codebase_context: `${EVAL_DIR}/codebase_context.md`,
      }), { phase: 'Optimize', label: `mega:author r${round} ${l.id}`, schema: MEGA_AUTHOR_SCHEMA,
        timeout_ms: (turnS + 900) * 1000, timeout_marker: true, max_retries: 1 });
      if (!eng || eng.__agent_timed_out) {   // the agent may still be writing: the lane sits out next round
        l.idle_until = round + 1;
        log(`Mega r${round}: ${l.id} returned nothing; it sits out round ${round + 1}.`);
        break;
      }
      l.rewind_to = '';
      Object.assign(l, { tree: eng.tree || l.tree, head: eng.head || l.head, author_score: megaNum(eng.author_score),
        launches: megaLaunch(eng.launches), note: String(eng.note || ''), next: String(eng.next || '') });
      // Verify a new best, a new lowest rung at any speed, or a faster stone on the lowest rung.
      const fr = megaFrontier(), key = `${l.head}`;
      const best = Math.max(megaBest ? megaBest.score : 1, l.score || 0, l.sent || 0);
      const rung = l.launches
        && (l.launches < fr || (l.launches === fr && l.author_score > megaLadder[fr].score * 1.02));
      if (says(eng.correctness, 'pass') && key !== l.sent_key && (l.author_score > best * 1.005 || rung)) {
        l.sent_key = key;
        l.sent = Math.max(l.sent || 0, l.author_score);
        checks.push(megaCheck(l, l.head, round));
      }
      empty = (!!l.head && !!head0 && (l.head.startsWith(head0) || head0.startsWith(l.head))) || (!head0 && !l.head);
      if (!megaDeadline) break;
    }
    await Promise.all(checks);
    return { d, eng };
  },
  verify: async (round, prev) => prev,   // done inside the window (megaCheck)
  closeRound: (results) => ({ done: results.filter(Boolean), stopped: null }),
  select: () => megaLanes.filter((l) => l.score).sort((a, b) => b.score - a.score)[0] || null,
  winnerOf: (l) => ({ id: l.id, source: `lane ${l.id}`, geomean: l.score, per_case: l.per_case || [] }),
  recordWinner: (w, improved) => {
    if (!w || !(improved || !finalWinner)) return;
    megaBest = megaLanes.find((l) => l.id === w.id);
    cumulative = Math.max(cumulative, w.geomean);
    finalWinner = w;
  },
  roundCounters: (turns, improved) => { noImprove = improved ? 0 : noImprove + 1; },
  memory: async (round) => {
    history.rounds.push({ round, lanes: megaTable(), best: megaBest && megaBest.id });
    if (STATE_DIR) await megaRun(`mkdir -p ${STATE_DIR} && cat > ${STATE_DIR}/mega_state.json <<'MEGA_EOF'\n` +
      `${JSON.stringify(megaState())}\nMEGA_EOF`, `mega:state r${round}`);
    return '';
  },
  stop: () => megaLanes.length > 0 && megaLanes.every((l) => l.closed),
  // Finalist: the best verified heads are measured again with twice the pairs; the first that passes the
  // same gate is fast-forwarded into CANONICAL, and the lane's own Report and Validate run on it.
  afterLoop: async () => {
    await Promise.all(megaSeedChecks);
    const out = await MEGA_STRATEGY.deliver();
    const w = megaDelivered.fast && megaDelivered.fast.l;   // write-back parent: the stored entry it grew from
    if (w && w.seed) Object.assign(warm_start, { exp_dir: w.seed, direction: '' });
    return out;
  },
  deliver: async () => {
    if (!(await megaCalOk())) {
      cumulative = 1.0; finalWinner = null;
      log('Mega final: calibration failed; nothing installed.');
      return null;
    }
    // Delivery: the fastest verified head is installed; the most fused rung that beats the baseline, if another
    // head, ships beside it as final_fused_patch.diff (measured by the same fixed script first, same base). A fused
    // rung within its noise of the fastest is the main deliverable itself (attn 12-10: 1 launch 1.420x vs 6, 1.418x).
    const rungs = Object.entries(megaLadder)
      .map(([n, r]) => ({ ...r, n: +n, l: megaLanes.find((x) => x.id === r.lane) }))
      .filter((r) => r.beats && r.l).sort((a, b) => a.n - b.n || b.score - a.score);
    const fast = megaLanes.filter((x) => x.score).sort((a, b) => b.score - a.score)
      .map((x) => ({ l: x, head: x.verified_head, score: x.score }));
    const fu = rungs[0], ed = megaEditable().map(shq).join(' ');
    let pre = null;   // the fused rung's final measurement, when it is the main deliverable
    if (fu && !(fast[0] && fast[0].head === fu.head)) {
      const g = await megaFinalGate(fu.l, fu.head);
      if (g.pass && fast[0] && g.score >= fast[0].score * (1 - (g.noise || 0))) pre = { head: fu.head, g };
      const fp = `${EVAL_DIR}/final_fused_patch.diff`;
      const w = g.pass && !pre && await megaRun(ed ? `${megaDelivDiff(`git -C ${fu.l.tree}`,
        `$(git -C ${CANONICAL} rev-parse HEAD)`, fu.head)} > ${fp}` : `git -C ${fu.l.tree} diff --binary ` +
        `$(git -C ${CANONICAL} rev-parse HEAD) ${fu.head} > ${fp}`, 'mega:fused');
      if (w && w.ok) megaDelivered.fused = { n: fu.n, score: g.score, patch: fp };
      log(`Mega final: most fused ${fu.l.id} ${fu.head.slice(0, 7)} (${fu.n} launches) ` +
        (pre ? `holds at ${g.score.toFixed(4)}x, the fastest within noise: the main deliverable.`
          : w && w.ok ? `holds at ${g.score.toFixed(4)}x; ${fp}.` : `not shipped (${g.why || 'patch'}).`));
    }
    const cands = [...(pre ? [fu] : []), ...fast, ...rungs]
      .filter((c, i, a) => a.findIndex((d) => d.head === c.head) === i);
    for (const { l, head } of cands.slice(0, 3)) {
      if (megaDeadline && (await megaLeft('mega-final')) < 600) break;
      const g = pre && head === pre.head ? pre.g : await megaFinalGate(l, head);
      if (!g.pass) { log(`Mega final: ${l.id} ${head.slice(0, 7)} fails (${g.why}).`); continue; }
      // Authors may return short shas; only the deliverable (the editable paths) is shipped.
      // (no `git apply --allow-empty`: git < 2.35 rejects the flag, so an empty diff is skipped instead)
      const ship = ed ? `D=$(mktemp) && ${megaDelivDiff(`git -C ${CANONICAL}`, 'HEAD', '"$H"')} > $D && ` +
        `{ [ ! -s $D ] || git -C ${CANONICAL} apply --index $D; } && ` +
        `git -C ${CANONICAL} commit -q --allow-empty -m "mega: ${l.id} $H (editable paths)"`
        : `git -C ${CANONICAL} merge -q --ff-only "$H"`;
      const r = await megaRun(`H=$(git -C ${l.tree} rev-parse --verify ${head}^{commit}) && ` +
        `git -C ${CANONICAL} fetch -q ${l.tree} '+refs/heads/*:refs/mega/${l.id}/*' && ${ship} && ` +
        `git -C ${CANONICAL} rev-parse HEAD`, `mega:install ${l.id}`);
      if (!r || !r.ok) { log(`Mega final: installing ${l.id} failed: ${r && r.out}`); continue; }
      cumulative = g.score; bestPerCase = g.per_case;
      finalWinner = { id: l.id, source: `lane ${l.id}`, geomean: g.score, per_case: g.per_case };
      const rung = Object.entries(megaLadder).find(([, x]) => x.head === head);
      megaDelivered.fast = { l, n: +((rung || [])[0] || l.launches || 0) };
      finalWinner.floor = megaFloor && { ...megaFloor, pct: megaFloorPct(g.score) };
      log(`Mega final: ${l.id} ${head.slice(0, 7)} holds at ${g.score.toFixed(4)}x; installed.` +
        `${megaFloorNote(g.score)} ` +
        `Ladder: ${JSON.stringify(megaLadder)}. Fastest: ${fast[0] ? fast[0].score : '-'}x.`);
      return null;
    }
    cumulative = 1.0; finalWinner = null;
    log('Mega final: no lane holds against the frozen baseline.');
    return null;
  },
};
// region_ut: a caller (KernelFusion, the e2e kernel track) hands over its fixed UT task dir as it is. One agent reads
// it once and returns what the caller did not pass: the task text (how to run it, editable files, cases,
// tolerances) and the target and floor cases. The UT is never changed; Benchmark then proves it on the baseline.
const REGION_UT = MEGA ? String(A.region_ut || '').trim() : '';
if (REGION_UT) {
  const ut = (await agentT(roleAgent('benchmark_engineer', 'region_ut',
    `Read the region UT at ${REGION_UT} and describe the task it fixes, following GUIDE.`,
    { REGION_UT, GUIDE: `${WORKFLOW_DIR}/knowledge/mega/mega_region_ut.md`, SKILL_DIR: WORKFLOW_DIR }),
  { phase: 'Setup', label: 'mega:region_ut', schema: obj({ task: STR, target_guards: STRS,
    regression_floor_by_guard: { type: 'object', additionalProperties: { type: 'number' } } }, ['task', 'target_guards']) })) || {};
  if (ut.task) TASK = `${ut.task}${TASK ? `\n${TASK}` : ''}`;
  if (!TARGET_GUARDS.length) TARGET_GUARDS.push(...argList(ut.target_guards));
  if (!Object.keys(MEGA_FLOORS).length) Object.assign(MEGA_FLOORS, ut.regression_floor_by_guard || {});
  log(`Mega: region UT ${REGION_UT}: target ${TARGET_GUARDS.join(',') || '-'}, floors ${JSON.stringify(MEGA_FLOORS)}.`);
}

// ===========================================================================
// PHASE: Setup
// ===========================================================================
phase('Setup');
const setup = await agentT(
  roleAgent('director', 'setup', 'Build the isolated evaluation environment.', {
    KERNEL_PATH_ORIG, EXP_ROOT, EVAL_DIR_OVERRIDE, KERNEL_NAME_HINT, TASK,
    WORKFLOW_DIR, SKILL_DIR: WORKFLOW_DIR,
    MODE, TARGET_LANGUAGE, OP_SPEC, EXPECTED_GFX, EXPECTED_TARGET,
    EXPECTED_DEVICE_NAME, EXPECTED_PHYSICAL_CU_COUNT,
    ...(STATE_DIR ? { STATE_DIR } : {}),
  }),
  { phase: 'Setup', label: 'director:setup', schema: SETUP_SCHEMA });
if (!setup || !setup.eval_dir) throw new Error('Setup failed: director did not return an eval_dir');
const EVAL_DIR = setup.eval_dir;
const CANONICAL = setup.workspace;       // canonical current-best workspace (advances each round)
const GFX = String(setup.device_gfx || '').trim().toLowerCase();
const DEVICE_TARGET = String(setup.device_target || '').trim().toLowerCase();
const SETUP_DEVICE_NAME = String(setup.device_name || '').trim();
const SETUP_PHYSICAL_CU_COUNT = Number(setup.physical_cu_count);
if (!GFX) {
  throw new Error('Setup failed: director did not return device_gfx (required; refuse CDNA knowledge without an ISA)');
}
if (!DEVICE_TARGET) {
  throw new Error('Setup failed: director did not return device_target (r9700 | r9600d | w7900 | unknown)');
}
if ((!Number.isFinite(SETUP_PHYSICAL_CU_COUNT) || SETUP_PHYSICAL_CU_COUNT <= 0)) {
  throw new Error('Setup failed: director did not return a positive physical_cu_count');
}
if (GFX === 'gfx1200') {
  throw new Error('Detected gfx1200, which is not validated by this workflow; refusing R9700 guidance');
}
if (GFX === 'gfx1100' && DEVICE_TARGET !== 'w7900') {
  throw new Error(
    `Detected gfx1100 with device_target=${DEVICE_TARGET}: only the exact Radeon Pro W7900 is ` +
    'validated on gfx1100; refusing RDNA3 guidance');
}
if (DEVICE_TARGET === 'w7900' && GFX !== 'gfx1100') {
  throw new Error(`Setup returned device_target=w7900 on ${GFX}: w7900 requires gfx1100`);
}
if (EXPECTED_GFX && GFX !== EXPECTED_GFX) {
  throw new Error(`GPU architecture mismatch: expected ${EXPECTED_GFX}, detected ${GFX || 'unknown'}`);
}
if (EXPECTED_TARGET && DEVICE_TARGET !== EXPECTED_TARGET) {
  throw new Error(`GPU product mismatch: expected ${EXPECTED_TARGET}, detected ${DEVICE_TARGET || 'unknown'}`);
}
const normalizeDeviceName = (name) => String(name || '').trim().replace(/\s+/g, ' ').toLowerCase();
if (EXPECTED_DEVICE_NAME &&
    normalizeDeviceName(SETUP_DEVICE_NAME) !== normalizeDeviceName(EXPECTED_DEVICE_NAME)) {
  log(`Setup identity telemetry differs from the deterministic probe: device_name expected ` +
      `${EXPECTED_DEVICE_NAME}, Director returned ${SETUP_DEVICE_NAME || 'unknown'}; using expected value.`);
}
if (EXPECTED_PHYSICAL_CU_COUNT > 0 &&
    SETUP_PHYSICAL_CU_COUNT !== EXPECTED_PHYSICAL_CU_COUNT) {
  log(`Setup identity telemetry differs from the deterministic probe: physical_cu_count expected ` +
      `${EXPECTED_PHYSICAL_CU_COUNT}, Director returned ${SETUP_PHYSICAL_CU_COUNT}; using expected value.`);
}
const DEVICE_NAME = EXPECTED_DEVICE_NAME || SETUP_DEVICE_NAME;
const PHYSICAL_CU_COUNT = EXPECTED_PHYSICAL_CU_COUNT > 0
  ? EXPECTED_PHYSICAL_CU_COUNT : SETUP_PHYSICAL_CU_COUNT;
// Products with a `product:` section in e2e_workflow/knowledge/analysis_skills/roofline/peaks.md.
// The W7900's section holds AMD's published peaks, with no BF16, FP8 or INT4 entry; the roles say
// which axes that leaves.
const CALIBRATED_PRODUCTS = ['r9700', 'r9600d'];
// ISA rows of peaks.md that hold only at the CU count they were measured on: the 8050S / 8040S share
// gfx1151 with the 40-CU 8060S. Any other part of an isolated family is a hard unknown, as
// roofline_tools.resolve_peaks(gfx, cu=...) also returns.
const TABULATED_CU = { gfx1151: 40 };
const GPU_FAMILY = gpuFamily(GFX);
const ROOFLINE_STATUS = (CALIBRATED_PRODUCTS.includes(DEVICE_TARGET) && GFX === 'gfx1201')
  ? `calibrated-${DEVICE_TARGET}`
  : (DEVICE_TARGET === 'w7900' && GFX === 'gfx1100') ? 'calibrated-w7900'
  : /^gfx120/.test(GFX) ? 'unknown-device-not-r9700'
  : TABULATED_CU[GFX] === Number(PHYSICAL_CU_COUNT) ? `tabulated-${GFX}`
  : GPU_FAMILY.isolate ? `unknown-${GFX}-not-tabulated`
  : 'non-rdna';
// PROFILING is OFF by default; args.profile='on' restores it. Off: no baseline profile, no reprofile
// after a commit or a warm-start adopt, and neither the benchmark engineer nor the engineers run the
// profiler. On a prepared extract UT one profiled run costs 20-40 min, and on the AgentX stacks
// rocprofv3 aborts outright (LLVM option clash with FlyDSL), so every profile agent spent 10-30 min
// on the fault ladder before falling back (GEAK #606). Every consumer already tolerates a null summary.
const PROFILE_ON = String(A.profile != null ? A.profile : 'off').trim().toLowerCase() === 'on';
// gfx1100 counters are valid only at the profile_standard level, which the operator sets and declares
// in gpu_perf_level (Hyperloom records it as stable_std; amd-smi prints AMDSMI_DEV_PERF_LEVEL_STABLE_STD).
// With profiling off no agent collects counters, so the safe set also needs PROFILE_ON.
// The key is sent only on the W7900, so every other prompt stays byte-identical.
const GPU_PERF_LEVEL = String(A.gpu_perf_level || '').trim().toLowerCase().replace(/^amdsmi_dev_perf_level_/, '');
const AT_PROFILE_STANDARD = GPU_PERF_LEVEL === 'profile_standard' || GPU_PERF_LEVEL === 'stable_std';
const COUNTER_INPUTS = DEVICE_TARGET === 'w7900'
  ? { COUNTER_GUIDANCE: PROFILE_ON && AT_PROFILE_STANDARD ? 'gfx1100-safe-set' : 'unavailable' } : {};
if (GPU_FAMILY.isolate) {
  // Until the perf/learned stores implement metadata-enforced gens filtering, fail closed:
  // an isolating family (GPU_FAMILIES) gets the dedicated in-tree hardware guide but no CDNA-biased cards.
  USE_EXPERT_SKILLS = false;
  KERNEL_KNOWLEDGE_DIR = '';
  USE_LEARNED_READ = false;
  WARM_START_ON = false;
}
if (!GPU_RESOURCE.explicit && setup.gpu_requirement) {
  applyGpuResource(resolveGpuRequest(A, GPU_LIST, setup.gpu_requirement));
  if (GPU_RESOURCE.warning) log(`GPU requirement WARNING: ${GPU_RESOURCE.warning}`);
  if (GPU_JOB) {
    log(`GPU requirement: ${GPU_RESOURCE.gpusPerJob} GPUs per job (${setup.gpu_requirement.kind}: ` +
      `${setup.gpu_requirement.evidence || 'no evidence'}) -> ${GPU_JOB}`);
  }
}
// The GPU count is final from here. A UT-module multi-GPU task (UT_MR: more than one GPU, and the task
// itself declares more than one) owes each rank's time and the alignment method for every timed case
// (A01): Benchmark, Report and Validate switch to the *_MR schemas and get GPUS_PER_JOB. After Setup
// every GPU command carries the UT's whole-run limit as GEAK_GPU_RUN_TIMEOUT, and the agent wait limit
// covers up to 3 full UT runs + 2 (A22; see AGENT_WAIT_MS). Any other job adds nothing: prompts, schemas, limits
// and the return are unchanged.
const RANKS = GPU_RESOURCE.gpusPerJob;
const DECLARATION = setup.task_declaration && typeof setup.task_declaration === 'object' ? setup.task_declaration : {};
const DECLARED_GPUS = Number.isInteger(DECLARATION.required_gpu_count) ? DECLARATION.required_gpu_count : 0;
UT_MR = RANKS > 1 && DECLARED_GPUS > 1;
if (UT_MR) {
  const total = DECLARATION.ut_total_s;
  const usable = typeof total === 'number' && Number.isFinite(total) && total > 0;
  UT_TOTAL_S = usable ? total : 3600;
  if (AGENT_TIMEOUT_MS > 0) AGENT_WAIT_MS = Math.max(AGENT_TIMEOUT_MS, (3 + 2) * UT_TOTAL_S * 1000);
  const evidence = Array.isArray(DECLARATION.evidence) ? DECLARATION.evidence.join('; ') : '';
  const limitNote = usable ? ''
    : ` (task_declaration.ut_total_s ${JSON.stringify(total)} is not a positive number: multi-rank default)`;
  const waitNote = AGENT_WAIT_MS > 0
    ? `${AGENT_WAIT_MS} ms = max(agent_timeout_ms ${AGENT_TIMEOUT_MS}, (3 + 2) x ${UT_TOTAL_S} s)`
    : `off (agent_timeout_ms ${AGENT_TIMEOUT_MS})`;
  log(`UT-module multi-GPU task: ${RANKS} GPUs per job; the task declares ${DECLARED_GPUS} ` +
    `(${evidence || 'no evidence'}). Whole-UT limit ${UT_TOTAL_S} s${limitNote} -> ` +
    `GEAK_GPU_RUN_TIMEOUT=${UT_TOTAL_S} on every GPU command; agent wait limit ${waitNote}.`);
}
const MR_INPUTS = UT_MR ? { GPUS_PER_JOB: RANKS } : {};
// `_task` is the e2e head's DIRECTORY suffix, and the director returns the basename verbatim, so it
// would otherwise ride into the session id and the stored record. The canonical id is folded store-
// side (experience_store.remote_identity); this keeps the rest of the run calling it one name.
// A note the Director appends ("<name> (triton, author mode; ...)") is dropped the same way.
const KERNEL_NAME = String(setup.kernel_name || '').trim().split(/[\s(;]/)[0]
  .replace(/_task$/, '') || setup.kernel_name;
const COMMANDMENT = `${EVAL_DIR}/COMMANDMENT.md`;
log(`Setup done. EVAL_DIR=${EVAL_DIR}`);

// ---------------------------------------------------------------------------
// Enforce a FROZEN REAL-ONLINE BASELINE in BOTH modes (author AND same-language
// optimize). The immutable unittest times + parity-checks the candidate against
// baseline_src/ / meta.baseline_callable (the live online kernel); if neither
// exists it would silently fall back to timing kernel_src/ against itself — the
// "optimized-HIP vs naive-HIP = fake 15.7×" bug this harness exists to prevent.
// The script has no FS access, so we trust the director's structured verdict
// (it copied baseline_src/ + confirmed the callable). Missing -> abort/re-extract.
// ---------------------------------------------------------------------------
const hasBaseline = setup.baseline_frozen === true ||
  (typeof setup.baseline_callable === 'string' && setup.baseline_callable.trim().length > 0);
if (!hasBaseline) {
  const reason = `no frozen baseline (baseline_src/ or meta.baseline_callable) for ${KERNEL_NAME} — ` +
    `re-extract; refusing to time the candidate against kernel_src/ (fake-win risk)`;
  log(`Setup ABORT: ${reason}`);
  return {
    mode: MODE, authored: false, target_language: TARGET_LANGUAGE,
    eval_dir: EVAL_DIR, kernel_name: KERNEL_NAME,
    final_geomean: 0, final_patch: '', validation_status: 'no_baseline', reason,
  };
}

// ===========================================================================
// PHASE: Author (mode=author only) — write a fresh from-scratch impl as the
// optimize loop's CODE SEED. On success, HEAD of CANONICAL becomes that seed
// (what the optimize loop diffs its edits against) and the rest of the pipeline
// (Analyze/Benchmark/Profile/optimize loop) runs UNCHANGED on it. The SPEEDUP
// denominator is NEVER the seed — it is the frozen REAL ONLINE kernel in
// baseline_src/ (meta.baseline_callable), regardless of TARGET_LANGUAGE.
// On failure (no correct seed), abort early with a structured result so the
// e2e caller drops this language.
// ===========================================================================
if (MODE === 'author') {
  phase('Author');
  const authored = await agentT(
    roleAgent('author_engineer', 'author', 'Write the simplest correct baseline in the target language.', {
      TARGET_LANGUAGE, OP_SPEC, WORKSPACE: CANONICAL, TASK_DIR: KERNEL_PATH_ORIG,
      GPU_ID: GPU_POOL, SKILL_DIR: WORKFLOW_DIR, COMMANDMENT, KERNEL_KNOWLEDGE_DIR,
      // The author engineer reads the learned index too, so the switch has to reach it. It is the
      // second reader; a switch that covers one of two readers is not a switch.
      LEARNED_KB: USE_LEARNED_READ ? 'on' : 'off',
    }),
    { phase: 'Author', label: `author:${TARGET_LANGUAGE}`, schema: AUTHOR_SCHEMA });
  if (!authored || !authored.authored || !says(authored.correctness, 'pass')) {
    log(`Author mode FAILED for ${TARGET_LANGUAGE}: ${authored ? authored.notes || authored.correctness : 'no result'}. Aborting (no seed to optimize).`);
    if (!authored) await stopLaneWork(EVAL_DIR, `author:${TARGET_LANGUAGE} returned nothing`, 'Author');
    return {
      mode: 'author', authored: false, target_language: TARGET_LANGUAGE,
      eval_dir: EVAL_DIR, kernel_name: KERNEL_NAME,
      final_geomean: 0, final_patch: '', validation_status: 'author_failed',
      reason: authored ? authored.notes || 'author produced no correct baseline' : 'author returned nothing',
    };
  }
  log(`Author mode: ${TARGET_LANGUAGE} seed written (correct, seed ${authored.baseline_ms || '?'} ms; denominator = frozen online kernel). Optimizing it now.`);
}

// ===========================================================================
// PHASE: Analyze + Roadmap (TechLead)
// ===========================================================================
phase('Analyze');
let analysis = await agentT(
  roleAgent('tech_lead', 'analyze', 'Analyze the kernel and write the roadmap.', {
    WORKSPACE: CANONICAL, EVAL_DIR, TASK, SKILL_DIR: WORKFLOW_DIR,
    KERNEL_KNOWLEDGE_DIR, GFX, DEVICE_TARGET, PHYSICAL_CU_COUNT, ROOFLINE_STATUS,
    ...COUNTER_INPUTS,
    ...RESUME_INPUT,
  }),
  { phase: 'Analyze', label: 'tech_lead:analyze', schema: ANALYZE_SCHEMA });
log(`Analyze done. kernel_type=${analysis ? analysis.kernel_type : '?'}`);

// perf_knowledge pointers resolved by the TechLead in analyze (REFERENCE ONLY; threaded to the
// planner + engineers so they read focused op/language cards instead of the whole base). Empty when
// no operator card applies (e.g. point-cloud HIP ops) or KERNEL_KNOWLEDGE_DIR is unset → no change.
const KK_OPERATOR = (analysis && analysis.kk_operator) || '';
const KK_LANGUAGE = (analysis && analysis.kk_language) || '';
const KK_REFS = (analysis && Array.isArray(analysis.kk_refs)) ? analysis.kk_refs : [];

// ===========================================================================
// PHASE: Benchmark setup (Benchmark Engineer)
// ===========================================================================
phase('Benchmark');
let bench = await agentT(
  roleAgent('benchmark_engineer', 'setup', 'Build the COMMANDMENT and record a reliable baseline.', {
    WORKSPACE: CANONICAL, EVAL_DIR, SKILL_DIR: WORKFLOW_DIR, GPU_ID: GPU_POOL,
    ANALYSIS: analysis, PROFILING: PROFILE_ON ? 'on' : 'off',
    ...(HARNESS_ADDENDUM ? { HARNESS_ADDENDUM } : {}),
    ...(WORKLOAD_SPEC_PATH ? { WORKLOAD_SPEC_PATH } : {}),
    ...(WORKLOAD_SPEC ? { WORKLOAD_SPEC } : {}),
    ...MR_INPUTS,
    ...(MEGA ? { TARGET_GUARDS } : {}),
  }),
  { phase: 'Benchmark', label: 'benchmark_engineer', schema: UT_MR ? BENCH_SCHEMA_MR : BENCH_SCHEMA });
if (MEGA && bench) for (const r of bench.baseline_launches || []) megaBaseLaunches[r.case] = r.launches;
if (!bench || !bench.baseline_per_case) {
  await stopLaneWork(EVAL_DIR, 'benchmark_engineer returned no baseline', 'Benchmark');
  throw new Error('Benchmark setup failed: no baseline recorded');
}
const BASELINE_PER_CASE = bench.baseline_per_case;
const BASELINE_GEOMEAN_MS = bench.baseline_geomean_ms;
// A multi-rank baseline needs a merged time per case; each rank's time and the alignment method are
// kept when the UT reports them, and their absence is only noted (the merged time is the baseline).
const BENCH_RANK_GAP = UT_MR ? benchRankGap(BASELINE_PER_CASE) : '';
const BENCH_RANK_NOTE = UT_MR && !BENCH_RANK_GAP ? benchRankNote(BASELINE_PER_CASE, RANKS) : '';
if (BENCH_RANK_GAP) {
  bench.reliable = false;
  bench.notes = `${bench.notes ? `${bench.notes} ` : ''}[lane] multi-GPU baseline without a merged time: ` +
    `${BENCH_RANK_GAP}.`;
  log(`Benchmark WARNING: ${RANKS}-GPU job but ${BENCH_RANK_GAP}; baseline marked unreliable.`);
} else if (BENCH_RANK_NOTE) {
  bench.notes = `${bench.notes ? `${bench.notes} ` : ''}[lane] multi-GPU baseline uses the merged time; ` +
    `${BENCH_RANK_NOTE}.`;
  log(`Benchmark note: ${RANKS}-GPU job, ${BENCH_RANK_NOTE}; merged times used.`);
}
log(`Benchmark done. ${bench.num_test_cases || BASELINE_PER_CASE.length} cases, baseline geomean ${BASELINE_GEOMEAN_MS} ms, reliable=${bench.reliable}`);

// ===========================================================================
// PHASE: Baseline profile (Profile Engineer) — only with args.profile='on' (see PROFILE_ON).
// ===========================================================================
phase('Profile');
let profileSummary = null;
const baselineProfile = !PROFILE_ON ? null : await agentT(
  roleAgent('profile_engineer', 'baseline', 'Profile the baseline and classify the bottleneck.', {
    WORKSPACE: CANONICAL, EVAL_DIR, SKILL_DIR: WORKFLOW_DIR, GPU_ID: GPU_POOL, ROUND: 0,
    COMMANDMENT, GFX, DEVICE_TARGET, PHYSICAL_CU_COUNT, ROOFLINE_STATUS,
    ...COUNTER_INPUTS,
    ...RESUME_INPUT,
  }),
  { phase: 'Profile', label: 'profile_engineer:baseline', schema: PROFILE_SCHEMA });
profileSummary = baselineProfile;
log(PROFILE_ON
  ? `Baseline bottleneck: ${profileSummary ? profileSummary.bottleneck : '?'} (dispatch_count=${profileSummary ? profileSummary.dispatch_count : '?'})`
  : 'Profile: skipped (args.profile is off).');

// ===========================================================================
// PHASE: Research (Deep Research Agent — OPT-IN via args.dra_enabled)
// Runs AFTER Profile / BEFORE the optimize loop: profile + COMMANDMENT + analysis exist by now, so
// the researcher has the facts it needs. It produces EVAL_DIR/deep_search_brief.md (compact, ranked
// directions) which the TechLead's plan_round seeds directions from. The per-question research is
// fanned out with parallel() and EVERY research agent is wrapped in the agentT() hang-guard, so a
// hung research agent resolves to null and the parallel round-barrier still proceeds (it never wedges
// the run — the known v4 failure mode the hang-guard was built for). DEFAULT OFF → no behavior change.
// ===========================================================================
let researchBriefPath = '';   // EVAL_DIR/deep_search_brief.md when the DRA produced one; '' otherwise
if (DRA_ENABLED && !MEGA) {
  phase('Research');
  const RESEARCH_DIR = `${EVAL_DIR}/research`;

  // --- Stage 0 + 1/2: extract facts, generate + rank research questions (one agent) -------------
  const plan = await agentT(
    roleAgent('researcher', 'research_plan', 'Extract facts and propose ranked research questions.', {
      WORKSPACE: CANONICAL, EVAL_DIR, RESEARCH_DIR, COMMANDMENT, SKILL_DIR: WORKFLOW_DIR,
      ANALYSIS_JSON: `${EVAL_DIR}/analysis.json`, CODEBASE_CONTEXT: `${EVAL_DIR}/codebase_context.md`,
      PROFILING_SUMMARY: profileSummary ? profileSummary.summary_path : '',
      BOTTLENECK: profileSummary ? profileSummary.bottleneck : 'unknown',
      BASELINE_PER_CASE, MAX_QUESTIONS: DRA_MAX_QUESTIONS, TASK,
      KERNEL_KNOWLEDGE_DIR, KK_OPERATOR, KK_LANGUAGE, KK_REFS,
    }),
    { phase: 'Research', label: 'researcher:plan', schema: RESEARCH_PLAN_SCHEMA });

  const facts = (plan && plan.facts) || {};
  let questions = (plan && Array.isArray(plan.questions) ? plan.questions : [])
    .slice(0, DRA_MAX_QUESTIONS)
    .map((q, i) => ({ ...q, id: q.id || `q${i}` }));
  log(`Research: ${questions.length} question(s) planned, bottleneck=${facts.bottleneck_type || '?'}`);

  // --- Stages 3/4: research each question IN PARALLEL (native WebSearch/WebFetch), hang-guarded ---
  // parallel() takes an array of zero-arg async thunks and runs them concurrently; each thunk's
  // agentT() bounds the research agent so a hang resolves null instead of blocking the barrier.
  const researchQuestion = (q, stageLabel) => agentT(
    roleAgent('researcher', 'research_question',
      'Research THIS ONE question on the live web and synthesize one judgment.', {
        QUESTION: q, FACTS: facts, RESEARCH_DIR, WORKSPACE: CANONICAL, SKILL_DIR: WORKFLOW_DIR,
        ANSWER_OUT: `${RESEARCH_DIR}/answers/${q.id}.json`,
        CODEBASE_CONTEXT: `${EVAL_DIR}/codebase_context.md`,
        PROFILING_SUMMARY: profileSummary ? profileSummary.summary_path : '',
        KERNEL_KNOWLEDGE_DIR, KK_OPERATOR, KK_LANGUAGE, KK_REFS,
      }),
    { phase: 'Research', label: `researcher:q ${q.id}${stageLabel ? ' ' + stageLabel : ''}`, schema: RESEARCH_QUESTION_SCHEMA });

  let answers = (await parallel(questions.map((q) => () => researchQuestion(q))))
    .filter(Boolean);
  log(`Research: ${answers.length}/${questions.length} first-pass answers returned`);

  // --- Stages 5/6 (optional): blindspot critique + a second parallel research wave --------------
  if (DRA_BLINDSPOT && answers.length) {
    const crit = await agentT(
      roleAgent('researcher', 'research_blindspot', 'Critique the research and surface new blindspots.', {
        FACTS: facts, RESEARCH_DIR, ANSWERS: answers, MAX_BLINDSPOTS: DRA_MAX_BLINDSPOTS,
        SKILL_DIR: WORKFLOW_DIR,
      }),
      { phase: 'Research', label: 'researcher:blindspot', schema: RESEARCH_BLINDSPOT_SCHEMA });
    const followups = (crit && Array.isArray(crit.blindspots) ? crit.blindspots : [])
      .filter(b => b && b.follow_up_question)
      .slice(0, DRA_MAX_BLINDSPOTS)
      .map((b, i) => ({ id: `b${i}`, question: b.follow_up_question, mode: 'bottleneck',
        tests_hypothesis: '', search_queries: [] }));
    if (followups.length) {
      const more = (await parallel(followups.map((q) => () => researchQuestion(q, 'blindspot'))))
        .filter(Boolean);
      answers = answers.concat(more);
      log(`Research: blindspot pass added ${more.length} answer(s) from ${followups.length} follow-up(s)`);
    }
  }

  // --- Stage 7: synthesize the ranked-directions portfolio + the compact planner brief -----------
  const synth = await agentT(
    roleAgent('researcher', 'research_synthesize',
      'Synthesize the ranked portfolio of optimization directions and the compact brief.', {
        FACTS: facts, RESEARCH_DIR, EVAL_DIR, SKILL_DIR: WORKFLOW_DIR,
        BRIEF_OUT: `${EVAL_DIR}/deep_search_brief.md`, FULL_OUT: `${EVAL_DIR}/deep_search.md`,
        JSON_OUT: `${EVAL_DIR}/deep_search.json`,
      }),
    { phase: 'Research', label: 'researcher:synthesize', schema: RESEARCH_SCHEMA });

  if (synth && synth.brief_path) {
    researchBriefPath = synth.brief_path;
    log(`Research done. ${synth.num_directions || (synth.directions ? synth.directions.length : 0)} ranked direction(s) → ${researchBriefPath}`);
  } else {
    log('Research produced no brief (degraded) — plan_round proceeds without a DRA brief.');
  }
}

// ===========================================================================
// PHASE: Optimization loop (budget-controlled)
// ===========================================================================
let dispatched = 0;          // counts ONLY optimization-direction engineers (the budget)
let round = 0;
let cumulative = 1.0;        // best verified geomean speedup vs the TRUE baseline
let bestSeen = 0;            // best verified geomean of any candidate, committed or not
let bestSeenCandidate = null; // best verified candidate object seen in any round, committed or not
let bestDiagnosticCandidate = null; // best verified correct >1.0 candidate below CANDIDATE_FLOOR > 1.0
let waveBestCandidate = null; // best verified candidate with usable patch in this wave (even if <= prior cumulative)
let searchedRounds = 0; // non-strategy rounds searched in this invocation (guards round-1 negative progress_delta)
let confirmedStateGen = (setup.resumed && setup.prior_state &&
  Number.isSafeInteger(setup.prior_state.state_generation) &&
  setup.prior_state.state_generation > 0) ? setup.prior_state.state_generation : 0;
let unresolvedStateWriter = null;
let expectedCanonicalHead = (setup && typeof setup.canonical_head === 'string' &&
  /^[0-9a-f]{7,40}$/i.test(setup.canonical_head.trim())) ? setup.canonical_head.trim() : '';
const needsShq = (s) => !/^[A-Za-z0-9_./:-]+$/.test(String(s || ''));
let noImprove = 0;
let bestPerCase = BASELINE_PER_CASE;
let finalWinner = null;      // {geomean, arithmetic, per_case, patch, source} — also set by a warm-start adopt
let roundsCommitted = 0;     // rounds this run actually landed; a warm-start adopt is NOT one of them
const history = { insights: [], ledger: [], rounds: [], bottleneck_now: profileSummary ? profileSummary.bottleneck : 'unknown', suggest_next: '' };
// What the canonical workspace ACTUALLY holds. A round winner below the MIN_IMPROVE gate is verified
// but never committed, yet free-text insights have called such a winner "the new canonical"; a
// direction then told its engineer to start from that patch, the engineer committed it as its own
// base, and the round's patch no longer applied to the real canonical. This is the fact to plan from.
const committedRounds = [];
function canonicalState() {
  return {
    committed_rounds: committedRounds.slice(),
    cumulative_speedup: cumulative,
    rule: `The canonical workspace (${CANONICAL}) is the baseline plus ONLY the committed_rounds winners. ` +
      `A verified winner whose round is not listed (committed=false in HISTORY) is NOT in it, whatever ` +
      `an insight calls it. Never describe such a patch as canonical. A direction that should build on ` +
      `it must say so explicitly; the engineer applies it after pinning .canonical_base, so it ships ` +
      `inside that engineer's best_patch.diff.`,
  };
}
const pendingCanonicalBest = () => (!STRATEGY && bestSeenCandidate && !bestSeenCandidate.committed &&
  bestSeenCandidate.patch && bestSeenCandidate.geomean > cumulative && bestSeenCandidate.geomean > 1.0 &&
  bestSeenCandidate.canonical_rounds_committed === roundsCommitted)
  ? { round: bestSeenCandidate.round, id: bestSeenCandidate.id, source: bestSeenCandidate.source,
      geomean: bestSeenCandidate.geomean, patch: bestSeenCandidate.patch } : null;
const uncommittedBest = () => (EVO ? null : pendingCanonicalBest());
const buildCommitPrompt = (heading, commitMsg, patchPath, preHeadFile) =>
  `${heading}\n\`\`\`bash\nset -euo pipefail\nexport GIT_PAGER=cat GIT_TERMINAL_PROMPT=0 GIT_EDITOR=true\n` +
  `pf() { echo "$1" >&2; echo "FAILURE_PHASE=preflight"; echo "PREFLIGHT_FAILED=true"; echo "ROLLBACK_PROVEN=false"; exit 1; }\n` +
  `cd ${shq(CANONICAL)} || pf 'commit: cd failed'\n` +
  `PRE_HEAD="$(git rev-parse --verify HEAD)" || pf 'commit: rev-parse HEAD failed'\n` +
  `S="$(git status --porcelain --untracked-files=all)" || pf 'commit: git status failed'\n` +
  `[ -z "$S" ] || pf 'commit: canonical workspace not clean'\n` +
  `printf '%s\\n' "$PRE_HEAD" > ${shq(preHeadFile)} || pf 'commit: write pre-head failed'\n` +
  `rb() {\n  git merge --abort 2>/dev/null || true\n  git reset --hard "$PRE_HEAD" >/dev/null 2>&1 || true\n` +
  `  git clean -fd >/dev/null 2>&1 || true\n  local h s\n  echo "FAILURE_PHASE=post_apply"\n` +
  `  h="$(git rev-parse --verify HEAD 2>/dev/null || true)"\n` +
  `  s="$(git status --porcelain --untracked-files=all 2>/dev/null)" || { echo "ROLLBACK_PROVEN=false"; exit 1; }\n` +
  `  if [ "$h" = "$PRE_HEAD" ] && [ -z "$s" ]; then echo "ROLLBACK_PROVEN=true"; else echo "ROLLBACK_PROVEN=false"; fi\n  exit 1\n}\n` +
  `if ! ( git apply ${shq(patchPath)} || git apply --3way ${shq(patchPath)} ); then rb; fi\n` +
  `if ! git -c user.email=team@workflow -c user.name=team add -A; then rb; fi\n` +
  `if ! git -c user.email=team@workflow -c user.name=team commit -q -m ${shq(commitMsg)}; then rb; fi\n` +
  `POST_HEAD="$(git rev-parse --verify HEAD)"\necho "COMMITTED_HEAD=$POST_HEAD"\n` +
  `if ! git --no-pager diff "$(git rev-list --max-parents=0 HEAD | tail -n 1)..HEAD" > ${shq(`${EVAL_DIR}/current_best.diff`)}; then\n  echo "DIFF_EXPORT_FAILED=true" >&2\nfi\n\`\`\`\n` +
  `If COMMITTED_HEAD=<sha> printed, return committed:true, failure_phase:"none", head_sha (diff_export_failed:true if DIFF_EXPORT_FAILED=true). Else do NOT hand-merge; return committed:false with failure_phase:"preflight", preflight_failed:true, rollback_proven:false if PREFLIGHT_FAILED=true, or failure_phase:"post_apply", preflight_failed:false, rollback_proven:true ONLY if FAILURE_PHASE=post_apply and ROLLBACK_PROVEN=true printed. Return JSON {committed, current_best_diff, head_sha, preflight_failed, failure_phase, rollback_proven, diff_export_failed, note}.`;
async function commitCandidateToCanonical(candidate, opts) {
  const { label, roundNum, prompt, isFinal, preHeadFile } = opts;
  const pf = preHeadFile || `${EVAL_DIR}/.commit_pre_head_${isFinal ? 'final' : `r${roundNum}`}`;
  const did = (r) => (r && r.dispatch_id) || null;
  const recordHead = (res) => { const h = res && typeof res.head_sha === 'string' ? res.head_sha.trim() : ''; expectedCanonicalHead = /^[0-9a-f]{7,40}$/i.test(h) ? h : ''; };
  delete __routeSkipped[label]; TIMED_OUT_LABELS.delete(label);
  const commitRoute = {};
  const commitRes = await agentT(prompt, { phase: 'Merge', label, schema: COMMIT_SCHEMA, max_retries: 1 }, commitRoute);
  const cls = classifyCommitReceipt(commitRes);
  const committed = cls === 'confirmed';
  const auditBase = { round: roundNum, ...(isFinal ? { stage: 'final', improved: false, promoted: true } : { improved: true }), source: candidate.source, geomean: candidate.geomean };
  const isSkipped = (lbl, r, res) => ROUTING_ON && !!__routeSkipped[lbl] && !did(r) && res == null;
  if (isSkipped(label, commitRoute, commitRes)) {
    __routeAudit.push({ event: 'commit_skipped', ...auditBase, label });
    log(`Round ${roundNum}: '${label}' skipped by router — no writer ran; canonical untouched.`);
    return { committed: false, skipped: true, note: 'commit_skipped_by_router' };
  }
  __routeAudit.push({ event: 'commit_outcome', ...auditBase, committed });
  __commitAttemptOutcome(commitRes, commitRoute, label);
  const abort = (stoppedBy, failure, recovery) => ({
    mode: MODE, llm_timeline: LLM_STATS ? { ...LLM_TL, instance: EVAL_DIR } : undefined,
    eval_dir: EVAL_DIR, kernel_name: KERNEL_NAME, validation_status: 'failed', status: 'failed',
    stopped_by: stoppedBy, commit_failure: failure, ...(recovery ? { retained_candidate: recovery } : {}),
    cumulative_at_failure: cumulative, rounds: round, budget_used: dispatched, budget_total: BUDGET,
    routing: ROUTING_ON ? __routeReport() : undefined,
  });
  const ref = (scope, r) => ({ dispatch_id: did(r), scope, timeline: `${EVAL_DIR}/reports/trace/agent_timeline.json`, ledger: `${EVAL_DIR}/reports/trace/llm_calls.jsonl` });
  const rec = (stage, note) => ({ retained: true, stage, workspace: CANONICAL, round: roundNum, verified_patch: candidate.patch, source: candidate.source, geomean: candidate.geomean, integrate_dir: `${EVAL_DIR}/round_${roundNum}/integrate`, note });
  const qb = (r, res, reason, extra) => ({ reason, quarantined: true, workspace: CANONICAL, round: roundNum, ...(isFinal ? { stage: 'final' } : {}), source: candidate.source, geomean: candidate.geomean, committed: false, dispatch_id: did(r), receipt: res || null, ...extra });
  const retainQ = (stage, atR, atRes, o = {}) => {
    const reason = o.reason || 'commit_ambiguous_unconfirmed_termination', why = o.why || 'unconfirmed writer stop';
    const recovery = rec(stage, o.note || 'verified winner RETAINED — ambiguous commit; no second writer launched');
    __routeAudit.push({ event: 'commit_retain', ...auditBase, quarantined: true, reason, stage, dispatch_id: did(atR), receipt: atRes || null, recovery, workspace: CANONICAL });
    log(`Round ${roundNum}: commit UNCONFIRMED at '${stage}' (${why}). NOT launching a second writer; QUARANTINE + RETAIN (${candidate.source} ${candidate.geomean.toFixed(3)}x, patch ${candidate.patch}). Incumbent stays ${cumulative.toFixed(3)}x; STOPPING AS FAILED.`);
    return { committed: false, abortResult: abort('commit_ambiguous_quarantine', qb(atR, atRes, reason, { ambiguous: true, retained_candidate: recovery, receipt_ref: ref(o.receiptScope || stage, atR) }), recovery) };
  };
  const failQ = (tR, tRes, scope) => {
    const ambiguous = tRes == null, recovery = isFinal ? rec(scope, 'verified winner RETAINED — routed commit failed') : null;
    const initial_attempt = { dispatch_id: did(commitRoute), receipt: commitRes || null }, receipt_ref = ref(scope, tR);
    __routeAudit.push({ event: 'commit_failed', ...auditBase, ...qb(tR, tRes, 'commit_failed', { ambiguous, receipt_ref, initial_attempt }) });
    log(`Round ${roundNum}: commit ${ambiguous ? 'AMBIGUOUS' : 'FAILED'} at '${scope}' under routing — ABORT-AND-QUARANTINE (canonical left AS-IS); incumbent stays ${cumulative.toFixed(3)}x; STOPPING AS FAILED.`);
    return { committed: false, abortResult: abort('commit_failed', qb(tR, tRes, 'commit_failed', { ambiguous, ...(recovery ? { retained_candidate: recovery } : {}), receipt_ref, initial_attempt }), recovery) };
  };
  if (cls === 'confirmed') {
    recordHead(commitRes);
    if (commitRes.diff_export_failed) log(`Round ${roundNum}: '${label}' committed; current_best.diff export failed.`);
    return { committed: true };
  }
  if (commitRes == null) return retainQ(label, commitRoute, commitRes, { why: TIMED_OUT_LABELS.has(label) ? 'timed out' : 'no receipt' });
  if (cls !== 'no_verdict') {
    if (ROUTING_ON) return failQ(commitRoute, commitRes, label);
    if (cls === 'clean_rollback') return { committed: false, explicitFail: true, note: commitRes.note ? String(commitRes.note) : 'commit_returned_false' };
    const rMap = {
      preflight_fail: ['commit_preflight_failed', 'commit preflight failed'],
      unproven_rollback: ['commit_failed_unproven_rollback', 'unproven post-apply rollback'],
      no_result: ['commit_unconfirmed_no_verdict', 'non-object commit receipt'],
    };
    const [reason, why] = rMap[cls] || ['commit_contradictory_receipt', 'contradictory commit receipt'];
    return retainQ(label, commitRoute, commitRes, { reason, why, note: `verified winner RETAINED — ${why}` });
  }
  if (ROUTING_ON) {
    const rLbl = `${label} retry`, rR = {};
    delete __routeSkipped[rLbl]; TIMED_OUT_LABELS.delete(rLbl);
    const guard = `EXPECTED_HEAD="$(cat ${shq(pf)} 2>/dev/null || true)"\nif [ -z "$EXPECTED_HEAD" ]; then EXPECTED_HEAD=${shq(expectedCanonicalHead)}; fi\n` +
      `[ -n "$EXPECTED_HEAD" ] || pf 'commit_retry: missing expected pre-attempt HEAD pin'\n` +
      `CUR_HEAD="$(git rev-parse --verify HEAD)" || pf 'commit_retry: rev-parse HEAD failed'\n` +
      `[ "$CUR_HEAD" = "$EXPECTED_HEAD" ] || pf "commit_retry: HEAD moved ($CUR_HEAD != $EXPECTED_HEAD)"\n` +
      `STATUS="$(git status --porcelain --untracked-files=all)" || pf 'commit_retry: git status failed'\n` +
      `[ -z "$STATUS" ] || pf 'commit_retry: canonical workspace is not clean'`;
    const rBody = prompt.replace(`printf '%s\\n' "$PRE_HEAD" > ${shq(pf)} || pf 'commit: write pre-head failed'\n`, '').replace(`cd ${shq(CANONICAL)} || pf 'commit: cd failed'\n`, `cd ${shq(CANONICAL)} || pf 'commit: cd failed'\n${guard}\n`);
    const rRes = await agentT(`Retry check after unconfirmed commit receipt. If the guard below exits non-zero, do NOT modify the repo — return \`{"committed": false, "preflight_failed": true, "failure_phase": "preflight", "rollback_proven": false, "note": "canonical_not_clean"}\`.\n\n${rBody}`,
      { phase: 'Merge', label: rLbl, schema: COMMIT_SCHEMA, max_retries: 1 }, rR);
    if (isSkipped(rLbl, rR, rRes)) {
      __routeAudit.push({ event: 'commit_retry_skipped', ...auditBase, label: rLbl, initial_dispatch_id: did(commitRoute) });
      return retainQ(rLbl, commitRoute, commitRes, { reason: 'commit_retry_skipped', why: 'retry skipped', note: 'verified winner RETAINED — retry skipped', receiptScope: label });
    }
    const rCls = classifyCommitReceipt(rRes), rOk = rCls === 'confirmed', rFail = rCls !== 'confirmed' && rCls !== 'no_result' && rCls !== 'no_verdict';
    __routeAudit.push({ event: 'commit_retry', ...auditBase, committed: rOk, explicit_fail: rFail, ambiguous: rRes == null, dispatch_id: did(rR), receipt: rRes || null });
    __commitAttemptOutcome(rRes, rR, rLbl);
    if (rOk) { recordHead(rRes); log(`Round ${roundNum}: '${label}' was unconfirmed; one-shot retry confirmed committed=true.`); return { committed: true }; }
    if (rFail) return failQ(rR, rRes, rLbl);
    if (rRes == null) return retainQ(rLbl, rR, rRes, { why: TIMED_OUT_LABELS.has(rLbl) ? 'retry timed out' : 'retry no receipt' });
    return retainQ(rLbl, rR, rRes, { reason: 'commit_unconfirmed_no_verdict', why: 'retry had no verdict', note: 'verified winner RETAINED — no committed verdict' });
  }
  return retainQ(label, commitRoute, commitRes, { reason: 'commit_unconfirmed_no_verdict', why: 'no committed verdict', note: 'verified winner RETAINED — workspace state uncertain' });
}
// One row per KB-seeded direction, joined against what the verifier measured (see the push site in
// the round loop). Fed to update_experience and returned to the caller: a driver aggregating these
// is how anyone notices the KB has been cited fifty times and never once carried a round.
const citations = [];

// DEEP-MODE resume: restore cumulative speedup + insight/ledger history from the prior wave so this
// continuation builds ON the cumulative best (canonical was already seeded from STATE_DIR/best by the
// director) and does not re-explore dead directions. No-op on a fresh run (prior_state undefined).
if (setup.resumed && (!setup.prior_state || !Number.isFinite(setup.prior_state.cumulative) || !(setup.prior_state.cumulative > 0))) {
  const msg = 'setup returned resumed=true with missing or invalid prior_state.cumulative — failing closed instead of treating resumed workspace as fresh';
  log(`ERROR: ${msg}`);
  return {
    mode: MODE,
    llm_timeline: LLM_STATS ? { ...LLM_TL, instance: EVAL_DIR } : undefined,
    eval_dir: EVAL_DIR, kernel_name: KERNEL_NAME,
    validation_status: 'failed', status: 'failed',
    stopped_by: 'resumed_missing_prior_state', reason: msg,
    final_patch: '', cumulative_at_failure: cumulative,
    rounds: 0, budget_used: 0, budget_total: BUDGET,
    routing: ROUTING_ON ? __routeReport() : undefined,
  };
}
if (setup.resumed && setup.prior_state) {
  const ps = setup.prior_state;
  if (Number.isFinite(ps.cumulative) && ps.cumulative > cumulative) cumulative = ps.cumulative;
  if (cumulative > 1.0 && bestSeen < cumulative) bestSeen = cumulative;
  if (Array.isArray(ps.insights)) history.insights = ps.insights;
  if (Array.isArray(ps.ledger)) history.ledger = ps.ledger;
  if (ps.bottleneck_now) history.bottleneck_now = ps.bottleneck_now;
  if (Array.isArray(ps.best_per_case) && ps.best_per_case.length) bestPerCase = ps.best_per_case;
  log(`RESUMED from STATE_DIR: cumulative=${cumulative.toFixed(3)}x, ${history.insights.length} insights, ${history.ledger.length} ledger entries carried forward.`);
}

// ===========================================================================
// PHASE: WarmStart. The recorded speedup only RANKS; adoption is decided by a fresh
// measurement through the verify gate here. gfx comes from the baseline profile's
// on-box `device` string (no extra probe).
// ===========================================================================
// One benched candidate -> one of kb/attest.py's four outcomes. `inapplicable` is a verdict on the
// PAIRING, excluded from the retire arithmetic — both "this workspace lacks those files" and "it
// won but could not be committed here" belong there. A patch that ran and gave a WRONG ANSWER is
// `failed`: it applied, it ran, and it did not deliver what the record promised.
const kbVerdict = (ver, sp) => {
  if (!ver) return 'not_reproduced';
  if (says(ver.correctness, 'fail')) return 'failed';
  if (says(ver.status, 'apply_failed')) {
    return /outside_editable_set/i.test(String(ver.notes || '')) ? 'inapplicable' : 'not_reproduced';
  }
  if (!says(ver.status, 'verified')) return 'not_reproduced';
  if (!(sp > 1.0)) return 'failed';              // applied, ran, correct, just did not go faster
  return says(ver.correctness, 'pass') ? 'inapplicable' : 'not_reproduced';   // fast but never adopted
};
let warm_start = { adopted: false, read_reason: WARM_START_ON ? 'read' : 'disabled', candidates: [] };
let skipLoop = false;
if (WARM_START_ON && !setup.resumed && KB_ROOT_OK) {
  phase('WarmStart');
  if (!GFX) {
    warm_start.read_reason = 'missing_arch';
    log('[kb] warm-start skipped: no gfx detected from the baseline profile device string.');
  } else {
    // The two planes take a different root flag and a different name→page rule (the store addresses
    // by canonical id, so there is nothing to match fuzzily), and print the same JSON.
    const localResolveCmd = KB_MODE === 'store'
      ? `resolve-remote --plane local --store ${JSON.stringify(KB_STORE_DIR)}${KB_VERSION_FLAG}`
      : `resolve --root ${JSON.stringify(KB_ARTIFACTS_DIR)} --match ${WARM_START_MATCH}`;
    // Bring the local store level with the tree before reading it, scoped to this kernel and arch
    // so it costs a stat walk over one page. Writes file both schemes, so this is usually a no-op;
    // what it catches is the backlog and anything a curation pass imported by hand — without it,
    // reading by key looks like a cold start on the kernels with the longest history. Idempotent
    // and non-destructive (cmd_sync_local): the session id is a digest of the patch, and the write
    // carries the store's ledger, retraction and reproduction count forward.
    //
    // `|| true`: a sync that cannot run must degrade to a thinner page, never a failed warm start.
    // Its summary goes to a file rather than /dev/null because its failures are otherwise
    // indistinguishable from an empty KB — `skipped.unreadable` above all, which is what a tree
    // written by a root container looks like to everyone else.
    const syncCmd = KB_MODE === 'store' && KB_ARTIFACTS_DIR
      ? `python3 ${JSON.stringify(EXPERIENCE_STORE)} sync-local --root ${JSON.stringify(KB_ARTIFACTS_DIR)} \\
  --store ${JSON.stringify(KB_STORE_DIR)} --kernel-name ${JSON.stringify(KERNEL_NAME)} --gfx ${GFX} \\
  > ${JSON.stringify(EVAL_DIR + '/kb_sync.json')} 2>&1 || true\n`
      : '';
    const commonArgs =
      `--kernel-name ${JSON.stringify(KERNEL_NAME)} --language ${JSON.stringify(TARGET_LANGUAGE)} \\\n` +
      `  --gfx ${GFX} --top-n 3 --min-speedup ${WARM_START_MIN_SPEEDUP} \\\n` +
      `  --refs-dir ${JSON.stringify(EVAL_DIR + '/kb_references')}`;
    // Deliberately NO `--precision` on the read, though the write below states it. The filter earns
    // its keep on the tuned lane, where a table's destination filename encodes its dtype and a
    // mismatched one is simply unusable. A PATCH is source: a Triton kernel proven at bf16 is
    // usually the same code that helps at fp8, so narrowing here would turn a thin page into an
    // empty one and cost a cold start — the exact hours this read exists to avoid. Recording the
    // dtype without filtering on it keeps that call reversible once the pages are thick enough to
    // show whether cross-dtype patches actually carry.
    // Remote first, local curated tree as the fallback. The service is the shared plane and should
    // win when it has an answer, but it is still filling up, while `kb_artifacts/` holds a hand-
    // curated history (retired entries, one entry per direction) that a thin remote page must not
    // shadow. An empty remote answer is indistinguishable from a 404 on this scheme, so "no
    // candidates" — not "no error" — is what triggers the second read. Both reads are seconds and
    // no GPU; the thing they protect against is a cold start that costs hours.
    //
    // The e2e lane pushed this branch into cmd_resolve via `read_planes`; this one stays in bash
    // because its fallback is a DIFFERENT SUBCOMMAND — off the store scheme `localResolveCmd` reads
    // the curated tree, not a second plane of the same store, and no plane list expresses that.
    const resolveScript = KB_REMOTE === 'off'
      ? `${syncCmd}python3 ${JSON.stringify(EXPERIENCE_STORE)} ${localResolveCmd} \\\n  ${commonArgs}`
      : `${syncCmd}${KB_ENV_PRELUDE}
REMOTE_OUT=''
if [ -n "$KB_STORE_TOKEN" ]; then
  REMOTE_OUT=$(python3 ${JSON.stringify(EXPERIENCE_STORE)} resolve-remote --plane remote${KB_VERSION_FLAG} \\
  ${commonArgs} 2>/dev/null || true)
  if printf '%s' "$REMOTE_OUT" | python3 -c 'import json,sys; sys.exit(0 if (json.load(sys.stdin).get("candidates") or []) else 1)' 2>/dev/null; then
    printf '%s\\n' "$REMOTE_OUT"; exit 0
  fi
fi
python3 ${JSON.stringify(EXPERIENCE_STORE)} ${localResolveCmd} \\
  ${commonArgs}`;
    const resolved = await agentT(
      `You are the warm-start resolver. Run EXACTLY this ` +
      `${KB_REMOTE === 'off' && !syncCmd ? 'command' : 'script'} ` +
      `and return its single-line JSON stdout verbatim as StructuredOutput — do not add, drop, reorder, ` +
      `or reinterpret any field. ` +
      // Saying the sync line is not the answer keeps the agent from relaying its summary, or from
      // treating its `|| true` as an error worth retrying.
      (syncCmd ? `Its first line brings the on-disk knowledge base up to date and prints nothing ` +
        `(its summary is redirected to a file); the JSON you return is the LAST command's. ` : '') +
      (KB_REMOTE === 'off' ? '' :
        `It tries the shared KB Store service first and falls back to the on-disk knowledge base by ` +
        `itself; run it as one script, do not split it into separate commands. `) +
      `An empty candidate list is a VALID answer meaning "nothing recorded for this kernel yet". Do not ` +
      `retry with different flags and do not invent candidates:
\`\`\`bash
${resolveScript}
\`\`\``,
      { phase: 'WarmStart', label: 'warm_start:resolve', schema: WARMSTART_RESOLVE_SCHEMA }) || {};
    warm_start.read_reason = resolved.read_reason || 'read';
    warm_start.slug = resolved.slug || '';
    warm_start.match_tier = resolved.match_tier || '';
    warm_start.filtered = resolved.filtered || null;
    const cands = Array.isArray(resolved.candidates) ? resolved.candidates : [];
    warm_start.candidates = cands.map(c => ({
      rank: c.rank, slug: c.slug, speedup: c.speedup, direction: c.direction || '', status: 'read',
      session_id: c.session_id || '', exp_dir: c.exp_dir || '',
    }));
    const f = resolved.filtered || {};
    // Which plane answered — read off the answer, not inferred from the mode. Both keyed reads
    // emit `canonical_id`, so only `read_plane` (kb/plane.py:read_planes) separates service from
    // disk. Not cosmetic: it picks the flags the attest step files this run's verdict with. No
    // canonical id means neither keyed read answered — on `store` mode that is an empty page
    // (`none`), since the tree is only consulted under `--kb_mode local`.
    warm_start.plane = resolved.read_plane === 'remote' ? 'remote'
      : resolved.canonical_id ? 'store'
        : KB_MODE === 'store' ? 'none' : 'local';
    if (resolved.canonical_id) log(`[kb] plane=${warm_start.plane} key=${resolved.canonical_id}`);
    else if (KB_REMOTE !== 'off') log(`[kb] plane=${warm_start.plane} (service had no candidates, ` +
      `or no credentials)`);
    log(`[kb] experience read: slug=${resolved.slug || '?'} (${resolved.match_tier || 'exact'} match of ` +
      `${resolved.requested_slug || KERNEL_NAME}) reason=${warm_start.read_reason} ` +
      `candidates=${cands.length}${f.total ? ` of ${f.total} recorded [${f.retired || 0} retired, ` +
      `${f.below_min_speedup || 0} below ${WARM_START_MIN_SPEEDUP}x, ` +
      `${f.same_direction_collapsed || 0} same-direction]` : ''}` +
      // Every count on this line is over the rows FETCHED; a saturated scan means the page held
      // more.
      `${f.scan_saturated ? ` (SCAN SATURATED at ${f.scanned} — the page holds more)` : ''}`);
    const otherLangs = Array.isArray(resolved.other_language_pages) ? resolved.other_language_pages : [];
    if (!cands.length && otherLangs.length) {   // wrong target_language, not an empty store
      log(`[kb] NOTE: no ${TARGET_LANGUAGE} page, but the store holds ${otherLangs.join(', ')} — ` +
        `check the target_language this lane was invoked with.`);
    }
    // mode=mega: stored versions become seed lanes (verified in the run like any head), never adopted here.
    if (MEGA) {
      megaKbSeeds = cands.filter((c) => c.patch_path).map((c) => ({ id: `kb_${c.rank}`, patch: c.patch_path,
        speedup: c.speedup, direction: c.direction || '', exp_dir: c.exp_dir || '' }));
    // reference-only: prose is already mirrored to EVAL_DIR/kb_references by the resolver; do not apply.
    } else if (!WARM_START_REF_ONLY) {
      const editableCsv = ((analysis && analysis.modifiable_files) || []).join(',');
      for (const c of cands) {                              // already rank-ordered (fastest first)
        const rec = warm_start.candidates.find(x => x.rank === c.rank);
        const remapOut = `${EVAL_DIR}/warm_start/cand_${c.rank}/remapped.diff`;
        const ver = await agentT(
          roleAgent('verify_engineer', 'verify',
            'Validate a HISTORICAL warm-start patch — the SAME gate as any round candidate. The patch was ' +
            'won in the workspace that produced it, whose paths need not exist here, so FIRST run EXACTLY:\n' +
            '```bash\n' +
            `mkdir -p ${JSON.stringify(`${EVAL_DIR}/warm_start/cand_${c.rank}`)}\n` +
            `python3 ${JSON.stringify(EXPERIENCE_STORE)} remap --patch ${JSON.stringify(c.patch_path)} \\\n` +
            `  --out ${JSON.stringify(remapOut)} --editable ${JSON.stringify(editableCsv)} \\\n` +
            `  --workspace ${JSON.stringify(CANONICAL)}\n` +
            '```\n' +
            'It prints one line of JSON. remapped=true: apply the REMAPPED patch (its paths were rewritten ' +
            'onto this workspace). reason "no_change_needed": apply the original PATCH. Any other reason ' +
            '(notably "unmapped_paths" — the patch touches files this workspace does not have): return ' +
            'status:"apply_failed", notes "patch_outside_editable_set", and DO NOT apply or benchmark. ' +
            'Apply with `git apply "$P" || git apply --3way "$P"`. On ANY failure restore the working copy ' +
            'fully (git checkout -- . and delete untracked files) before returning so the next candidate ' +
            'starts from a clean tree.', {
            CANONICAL, PATCH: c.patch_path, REMAP_OUT: remapOut,
            VERIFY_DIR: `${EVAL_DIR}/warm_start/cand_${c.rank}`,
            EDITABLE_SET: (analysis && analysis.modifiable_files) || [],
            GPU_ID: GPU_SINGLE, SKILL_DIR: WORKFLOW_DIR, COMMANDMENT, BASELINE_PER_CASE,
            ...(HARNESS_ADDENDUM ? { HARNESS_ADDENDUM } : {}),
            ...(REQUIRE_GRAPH_CAPTURE ? { REQUIRE_GRAPH_CAPTURE: '1' } : {}),
          }),
          { phase: 'WarmStart', label: `warm_start:verify c${c.rank}`, schema: VERIFY_SCHEMA });
        const sp = primSpeedup(ver);
        if (ver && says(ver.status, 'verified') && says(ver.correctness, 'pass') && sp > 1.0) {
          const adopt = await agentT(
            `You are the TechLead adopting a validated warm-start patch into the canonical workspace.
\`\`\`bash
export GIT_PAGER=cat GIT_TERMINAL_PROMPT=0 GIT_EDITOR=true
cd ${CANONICAL}
git checkout -- .
# the remapped patch when verify produced one (its paths fit THIS workspace), else the stored one
P=${JSON.stringify(remapOut)}; [ -f "$P" ] || P=${JSON.stringify(c.patch_path)}
git apply "$P" || git apply --3way "$P"
git -c user.email=team@workflow -c user.name=team add -A
git -c user.email=team@workflow -c user.name=team commit -q -m "warm-start adopt: ${c.slug} (${sp.toFixed(2)}x)"
git --no-pager diff "$(git rev-list --max-parents=0 HEAD)..HEAD" > ${EVAL_DIR}/current_best.diff
\`\`\`
If BOTH applies fail, apply manually to match intent, then add -A + commit and RE-RUN the COMMANDMENT
correctness check; only report committed=true if it still passes. Return JSON {committed, current_best_diff, note}.`,
            { phase: 'WarmStart', label: `warm_start:adopt c${c.rank}`, schema: COMMIT_SCHEMA });
          if (adopt && adopt.committed) {
            // The optimize loop now builds ON this patch: cumulative starts at the adopted Nx, so this
            // run's own rounds only earn the delta above it (split out as incremental_speedup below).
            cumulative = sp;
            bestPerCase = (ver.per_case && ver.per_case.length) ? ver.per_case : bestPerCase;
            finalWinner = { source: `warm_start:${c.slug}`, geomean: sp,
              arithmetic: ver.verified_arithmetic || sp, per_case: bestPerCase, patch: c.patch_path };
            if (bestSeen < sp) { bestSeen = sp; bestSeenCandidate = null; }
            warm_start.adopted = true;
            warm_start.adopted_speedup = sp;
            warm_start.slug = c.slug;
            // Carried into the write-back: the idea this run started from, and the entry it
            // descends from — lineage a later curation pass cannot recover from the diff alone.
            warm_start.direction = c.direction || '';
            warm_start.exp_dir = c.exp_dir || '';
            if (rec) { rec.status = 'adopted'; rec.outcome = 'validated'; rec.verified_speedup = sp; }
            log(`[kb] warm-start ADOPTED ${c.slug} @ ${sp.toFixed(2)}x — optimizing from the patched state.`);
            if (PROFILE_ON) {
              profileSummary = await agentT(
                roleAgent('profile_engineer', 'reprofile',
                  'Re-profile the adopted warm-start state and classify the new bottleneck.', {
                  WORKSPACE: CANONICAL, EVAL_DIR, SKILL_DIR: WORKFLOW_DIR, GPU_ID: GPU_SINGLE, ROUND: 0,
                  COMMANDMENT, PREVIOUS_METRICS: profileSummary, ...COUNTER_INPUTS,
                }),
                { phase: 'WarmStart', label: 'warm_start:reprofile', schema: PROFILE_SCHEMA }) || profileSummary;
              if (history) history.bottleneck_now = profileSummary ? profileSummary.bottleneck : history.bottleneck_now;
            }
            if (WARM_START_RETURN_AFTER) { skipLoop = true; warm_start.returned_after_read_kb = true; }
            break;
          }
        }
        if (rec && rec.status !== 'adopted') {
          rec.status = (ver && ver.status) ? `rejected:${ver.status}` : 'rejected:apply_failed';
          rec.outcome = kbVerdict(ver, sp);
          rec.verified_speedup = sp || 0;
        }
        log(`[kb] warm-start candidate c${c.rank} ${rec ? rec.status : 'rejected'} (${sp ? sp.toFixed(2) + 'x' : 'no measure'}).`);
      }
      // Record what THIS box saw, so the next one reads a ledger and not just a speedup. Only
      // candidates carrying an `outcome` reached the GPU — the loop breaks after adopting, and
      // counting an unbenched record would enter an attempt that never happened.
      const benched = warm_start.candidates.filter(x => x.outcome && (x.session_id || x.exp_dir));
      if (benched.length) {
        const planeFlags = warm_start.plane === 'remote' ? '--plane remote'
          : warm_start.plane === 'store' ? `--plane local --store ${JSON.stringify(KB_STORE_DIR)}` : '';
        const cmds = benched.map(x =>
          `python3 ${JSON.stringify(EXPERIENCE_STORE)} attest ${planeFlags} ` +
          (x.exp_dir ? `--exp-dir ${JSON.stringify(x.exp_dir)} ` : '') +
          (planeFlags && x.session_id ? `--session-id ${JSON.stringify(x.session_id)} ` : '') +
          `--kernel-name ${JSON.stringify(KERNEL_NAME)} --language ${JSON.stringify(TARGET_LANGUAGE)} ` +
          `--gfx ${GFX}${KB_VERSION_FLAG} --outcome ${x.outcome} ` +
          `--measured-speedup ${Number(x.verified_speedup) || 0} ` +
          `--note ${JSON.stringify(`kernel_lane warm-start c${x.rank}: ${x.status}`.slice(0, 200))} ` +
          `--measured-by ${JSON.stringify('kernel_lane:' + GFX)} --apply || true`);
        await agentT(
          `You are the kernel knowledge-base attestor. Run EXACTLY these commands in order and ` +
          `return {"ran": <how many you ran>, "note": "<anything that failed>"}. Each records what ` +
          `this box saw when it benched a stored patch. Do NOT edit them, do NOT add or drop any, ` +
          `and do NOT retry a failure — a repeat would double-count the attempt.\n` +
          '```bash\n' + KB_ENV_PRELUDE + cmds.join('\n') + '\n```',
          { phase: 'WarmStart', label: 'kb:attest',
            schema: obj({ ran: { type: 'number' }, note: { type: 'string' } }, []) });
        log(`[kb] attested ${benched.length} benched candidate(s): ` +
          benched.map(x => `c${x.rank}=${x.outcome}`).join(' '));
      }
    }
  }
}

if (EVO && !(await EVO.initialize())) {
  EVO_FALLBACK = EVO.result();
  EVO = null;
  // The ordinary lane plans with the ordinary schema: drop the EVO-only lineage fields added above.
  delete PLAN_SCHEMA.properties.directions.items.properties.parent_id;
  delete PLAN_SCHEMA.properties.directions.items.properties.donor_ids;
}

let plannerStopReason = '';
// The round loop is shared by every mode. STRATEGY is the mode's search strategy: null runs the greedy
// patch search below (plan -> engineers -> verify -> integrate -> commit the round winner into CANONICAL);
// mode=mega supplies MEGA_STRATEGY, whose hooks replace the steps it owns. A strategy ends on the budget or
// its own stop rule, not on no-improve rounds.
const STRATEGY = MEGA ? MEGA_STRATEGY : null;
while (!skipLoop && dispatched < BUDGET && (STRATEGY || noImprove < MAX_NO_IMPROVE) && round < MAX_ROUNDS) {
  // --- (0) HARD STOP: no new round may START past the deadline ----------
  // Checked BEFORE round++ so an expired check does not inflate the round count. The in-flight round
  // is never interrupted — a killed round leaves a half-verified patch and no report.
  let left = await secondsLeft(`pre-r${round + 1}`);
  __routeClock = { left_s: left };
  if (left <= 0) {
    deadlineHit = true;
    log(`WALL-CLOCK DEADLINE reached after ${round} round(s) (budget used ${dispatched}/${BUDGET}) — ` +
        `starting no further rounds; going straight to report + validation.`);
    break;
  }
  if (roundWouldOutlastTail(left)) {
    deadlineHit = true;
    log(`WALL-CLOCK DEADLINE: ${(left / 60).toFixed(0)} min left plus the ${(ROUND_TAIL_S / 60).toFixed(0)} min tail ` +
        `is under the longest round (${(longestRoundS / 60).toFixed(0)} min) after ${round} round(s) — ` +
        `starting no further rounds; going straight to report + validation.`);
    break;
  }
  if (DEADLINE_EPOCH) log(`[deadline] ${(left / 60).toFixed(0)} min remain before the hard stop.`);
  if (ROUTING_ON && __routeOverBudget()) {
    log(`ROUTING OUTPUT-TOKEN CAP reached after ${round} round(s) — starting no further rounds; going straight to report + validation.`);
    break;
  }

  round++;
  const remaining = BUDGET - dispatched;
  phase('Optimize');
  const pre = STRATEGY ? await STRATEGY.beforeRound(round) : null;
  if (pre && pre.stop) break;

  // --- (a) Plan the round (TechLead) ------------------------------------
  const planInputs = (forbidStop) => ({
    ...(EVO ? { EVOLUTION: EVO.plannerInput() } : {}),
    EVAL_DIR, ROUND: round, BUDGET_REMAINING: remaining, CUMULATIVE_SPEEDUP: cumulative,
    BASELINE_GEOMEAN_MS, SKILL_DIR: WORKFLOW_DIR, PROFILE_SUMMARY: profileSummary,
    CURRENT_BEST_PER_CASE: bestPerCase, HISTORY: history,
    ...(STRATEGY ? {} : { CANONICAL_STATE: canonicalState() }),
    ...(uncommittedBest() ? { RETAINED_BEST: uncommittedBest() } : {}),
    KERNEL_KNOWLEDGE_DIR, KK_OPERATOR, KK_LANGUAGE, KK_REFS,
    GFX, DEVICE_TARGET, PHYSICAL_CU_COUNT, ROOFLINE_STATUS,
    ...COUNTER_INPUTS,
    ...KB_INPUTS,
    // DRA brief (REFERENCE), from main. plan_round reads it and seeds directions[] from the ranked
    // DRA directions — see tech_lead.md plan_round. Spread conditionally, so when dra_enabled was off
    // (or the research degraded) the key is absent and the prompt is byte-identical to a build
    // without the feature. Threaded through `planInputs` rather than the call site so the forced
    // re-plan below gets it too: a replan that silently loses the research brief would plan against
    // a different input set than the round it is replacing.
    ...(researchBriefPath ? { DEEP_SEARCH_BRIEF: researchBriefPath } : {}),
    // Stated UNCONDITIONALLY, in both directions. `use_learned_kb=false` used to omit the budget and
    // nothing else, while roles/tech_lead.md still listed knowledge/learned/INDEX.md among the files
    // to read — so the off switch removed the budget that CONSTRAINS the KB and left the instruction
    // that USES it, i.e. the arm it exists to produce (a clean KB-off control) was never clean. The
    // role now gates on this value, so it has to be present whichever way it points.
    LEARNED_KB: USE_LEARNED_READ ? 'on' : 'off',
    ...(USE_LEARNED_READ ? { LEARNED_KB_BUDGET:
      `At most ${KB_DIR_CAP} of this round's directions may draw on learned cards, and you must cite ` +
      `the cards you used in that direction's \`learned_refs\`. ` +
      (KB_COLD_DIRECTION ? `At least ONE direction must be planned from the profile alone, with an ` +
        `empty \`learned_refs\` — it is this round's control, and without it a round cannot tell you ` +
        `whether the cards helped or merely crowded out what you would have tried anyway. ` : '') +
      `Read as much of the index as you like; the budget is on how much of the ROUND the KB steers, ` +
      `not on what you may look at.` } : {}),
    // Both keys absent unless a deadline was passed => byte-identical prompt when OFF.
    ...(DEADLINE_EPOCH ? { MINUTES_REMAINING: Math.round(left / 60) } : {}),
    ...(forbidStop ? { STOP_NOT_PERMITTED:
      `You returned stop=true with ${Math.round(left / 60)} min of the wall-clock window still ` +
      `unspent. This run is a FIXED-WINDOW measurement: ending early is an invalid data point no ` +
      `matter how good the number or how well argued the rationale, and your role's own convergence ` +
      `gates (launch floor closed, gain under the promotion bar, roofline %, "only a different tech ` +
      `stack is left") do NOT authorise stopping here. Plan at least one direction. Switch lever ` +
      `rather than re-running an exhausted one — algorithm / memory / compute / host_runtime, or a ` +
      `dedicated deep_explore ground-up rewrite. If every direction really is exhausted, spend the ` +
      `round RE-MEASURING the committed best to tighten its error bars and say so. Sizing: keep the ` +
      `round finishable inside the remaining ${Math.round(left / 60)} min.` } : {}),
  });

  const evoPlannerRole = EVO
    ? `\n\nAlso Read ${WORKFLOW_DIR}/../evo/roles/planner.md for the opt-in archive tools and selection policy.` : '';
  // Eikos shadow: freeze the state the planning attempt sees, before that attempt.
  let eikosSnap = EIKOS_SHADOW_ON ? eikosSnapshot(round, left, 'pre_plan_clock') : null;
  const forcedBeforeRound = forcedReplans;
  // A strategy's plan returns {directions}, {skip} (re-plan next round) or {stop}.
  let plan = STRATEGY ? await STRATEGY.plan(round, remaining, pre) : await agentT(
    roleAgent('tech_lead', 'plan_round', 'Decide this round\'s orthogonal directions (or stop).',
      planInputs(false)) + evoPlannerRole,
    { phase: 'Optimize', label: `tech_lead:plan r${round}`, schema: PLAN_SCHEMA });
  if (STRATEGY && plan.stop) break;
  if (STRATEGY && plan.skip) continue;
  const eikosFirstChoice = EIKOS_SHADOW_ON ? eikosRawChoice(plan) : null;

  // NO EARLY STOP: keep refusing while the window is materially unspent. This used to refuse ONCE,
  // on the reasoning that a role repeating "stop" has run out of ideas. Measured at a 2h budget that
  // cost ~3 min (write_req_to_token_pool_triton stopped at 1.95h/2.00h) and looked harmless; the cost
  // is proportional to the budget, so at 8h the same one-shot escape hands back hours. The caller's
  // rule is "must keep optimizing until the budget is spent", so the refusal has to be as long-lived
  // as the window. Bounded by MAX_FORCED_REPLANS so a role that cannot produce a direction at all
  // degrades to stopping instead of spinning the window away on planning.
  while (DEADLINE_EPOCH && left > NO_STOP_S && forcedReplans < MAX_FORCED_REPLANS &&
         (!plan || plan.stop || !plan.directions || plan.directions.length === 0)) {
    forcedReplans++;
    log(`Round ${round}: stop=true with ${(left / 60).toFixed(0)} min left — refusing (#${forcedReplans}), re-planning.`);
    if (EIKOS_SHADOW_ON) eikosSnap = eikosSnapshot(round, left, 'pre_replan_clock');
    plan = await agentT(
      roleAgent('tech_lead', 'plan_round', 'Your stop was refused: plan at least one direction.',
        planInputs(true)) + evoPlannerRole,
      { phase: 'Optimize', label: `tech_lead:replan r${round}#${forcedReplans}`, schema: PLAN_SCHEMA });
    left = await secondsLeft(`replan-r${round}`);
    __routeClock = { left_s: left };
  }

  // Eikos shadow: the model's own final choice, read before the harness filter below can change it.
  const eikosFinalRaw = EIKOS_SHADOW_ON ? eikosRawChoice(plan) : null;
  if (!STRATEGY && plan && Array.isArray(plan.directions) && ROOFLINE_STATUS.startsWith('unknown')) {
    const before = plan.directions.length;
    plan.directions = plan.directions.filter((d) =>
      !/roofline|peak\s*(?:flops|bandwidth)|%\s*of\s*peak/i.test(
        `${d && d.title || ''} ${d && d.prompt || ''} ${d && d.why || ''}`));
    if (plan.directions.length !== before) {
      log(`Round ${round}: removed ${before - plan.directions.length} direction(s) that relied on unknown peaks.`);
    }
    if (before > 0 && plan.directions.length === 0) {
      plannerStopReason = 'all_directions_filtered_unknown_peaks';
    }
  }
  const eikosRec = EIKOS_SHADOW_ON
    ? await eikosShadowRound(round, eikosSnap, eikosFirstChoice, plan, forcedReplans - forcedBeforeRound, left,
                             eikosFinalRaw, plannerStopReason)
    : null;

  if (!plan || plan.stop || !plan.directions || plan.directions.length === 0) {
    if (plannerStopReason === 'all_directions_filtered_unknown_peaks') {
      log(`Round ${round}: harness stopped after all directions were filtered because calibrated peaks are unknown.`);
    } else {
      log(`Round ${round}: TechLead chose to stop. ${plan ? plan.reasoning || '' : ''}`);
    }
    break;
  }

  // A strategy's directions are already bound to their lanes.
  let directions = STRATEGY ? plan.directions : plan.directions.slice(0, remaining).map((d, i) => ({
    ...d,
    idx: i,
    id: d.id || `r${round}_d${i}`,
    gpu_id: GPU_MODE === 'pin' && !GPU_JOB ? onEngine(GPU_LIST[i % GPU_LIST.length]) : GPU_POOL,
    out_dir: `${EVAL_DIR}/round_${round}/engineer_${i}`,
  }));
  // deep_explore is a DEDICATED-ROUND, heavyweight mandate: if the plan includes one, run ONLY it this
  // round (its broad ground-up rewrite touches many files and can't be merged with specialist patches),
  // and charge DEEP_COST against the budget. Otherwise each specialist direction costs 1.
  const deepDir = !STRATEGY && directions.find(d => d.specialty === 'deep_explore');
  if (deepDir) directions = [deepDir];
  const roundCost = directions.reduce((s, d) => s + (d.specialty === 'deep_explore' ? DEEP_COST : 1), 0);
  dispatched += roundCost;
  if (EIKOS_SHADOW_ON) directions.forEach((d) => eikosSpecialties.add(d.specialty));
  log(`Round ${round}: ${directions.length} direction(s) [${directions.map(d => d.specialty).join(', ')}], cost ${roundCost}, budget ${dispatched}/${BUDGET}`);

  // --- (b,c) Optimize -> Verify, pipelined per direction ----------------
  const retainedSeed = uncommittedBest();
  const results = await pipeline(
    directions,
    async (d) => {
      if (STRATEGY) return STRATEGY.author(round, d);
      if (EVO) {
        try {
          d.evo_prepared = await EVO.prepare(d);
        } catch (error) {
          EVO.result().errors.push({ round, operation: 'prepare', id: d.id,
            message: String(error && error.message || error) });
          return { d, eng: null, evo_prepare_failed: true };
        }
      }
      const isDeep = d.specialty === 'deep_explore';
      // deep_explore reads its own role (broad authority + own iteration loop); specialists read engineer.md.
      const readLine = isDeep
        ? `Then Read ${WORKFLOW_DIR}/roles/deep_engineer.md and the knowledge files under ${WORKFLOW_DIR}/knowledge/ ` +
          (USE_LEARNED_READ ? '' : `— EXCLUDING knowledge/learned/, which is off for this run: do not open ` +
            `INDEX.md or any card there. `) +
          `(you have broad authority — combine algorithm + memory + compute + host_runtime levers in one ` +
          `coherent rewrite), and follow them. You MAY edit ANY modifiable source (kernel + Python wrapper ` +
          `+ C++ binding), not just focus_files. Run your OWN multi-iteration measure→(self-)profile→rewrite ` +
          `loop and push to the TARGET; keep the best correct version.`
        : `Then Read ${WORKFLOW_DIR}/roles/engineer.md and ${WORKFLOW_DIR}/knowledge/self_monitoring.md and the ` +
          `knowledge files for your specialty, and follow them.`;
      const route = ROUTING_ON ? {} : null;   // receives this dispatch's host-issued id (agentT)
      if (ROUTING_ON) {                       // the Eikos decider's card reads the direction, never the prompt
        const xs = Number(d.expected_speedup);
        __routeTasks[`${isDeep ? 'deep' : 'eng'} ${d.id}:${d.specialty}`] = {
          id: String(d.id), title: String(d.title || ''), specialty: d.specialty,
          expected_speedup: Number.isFinite(xs) && xs > 0 ? xs : null,
          focus_files: (d.focus_files || []).map(String), prompt: String(d.prompt || '') };
      }
      const saveWsPath = `${d.out_dir}/workspace`;
      const savePinPath = `${d.out_dir}/.canonical_base`;
      const saveDiffPath = `${d.out_dir}/best_patch.diff`;
      const saveDirExpr = needsShq(saveWsPath) ? shq(saveWsPath) : '<KERNEL_PATH>';
      const savePinExpr = `$(cat ${needsShq(savePinPath) ? shq(savePinPath) : savePinPath} 2>/dev/null)`;
      const saveDiffExpr = needsShq(saveDiffPath) ? shq(saveDiffPath) : saveDiffPath;
      const saveMetricLabel = HAS_WORKLOAD ? 'primary speedup (speedup_weighted)' : 'geomean';
      return agentT(
      `You are Engineer ${d.id} (specialty=${d.specialty}) for round ${round}.
${EVO ? 'Your selected-parent workspace is already prepared. Do not recreate it.\n' : `First create YOUR private workspace, then optimize.
\`\`\`bash
${!retainedSeed ? `# Issue #429: ALWAYS use materialize_workspace.sh — do NOT inline tar/cp. Agents that omitted
# --exclude='*.so' previously copied multi-GiB aiter/jit/*.so into every engineer/verify clone.
# The script excludes nested *.so/*.o and aiter/jit, preserves symlinks (never -h), and may
# share an immutable aiter tree via --link-aiter under EVAL_DIR/_shared. Candidate builds still
# use per-workspace .torch_ext via gpu_lock.sh (isolation unchanged).
mkdir -p ${d.out_dir}
bash ${WORKFLOW_DIR}/scripts/materialize_workspace.sh \\
  --src ${CANONICAL} --dst ${d.out_dir}/workspace \\
  --shared-root ${EVAL_DIR}/_shared --link-aiter
# Pin the diff base to the canonical you were just given, BEFORE any edit. best_patch.diff is applied
# to the canonical at commit time, so it must hold EVERYTHING you changed relative to it -- including
# any earlier round's patch your direction tells you to start from (apply that AFTER this pin).
cd ${d.out_dir}/workspace && git init -q && git add -A && \\
  git -c user.email=team@workflow -c user.name=team commit -q -m "canonical r${round}" && \\
  git rev-parse HEAD > ${d.out_dir}/.canonical_base` : `set -euo pipefail
export GIT_PAGER=cat GIT_TERMINAL_PROMPT=0 GIT_EDITOR=true
mkdir -p ${shq(d.out_dir)}
bash ${shq(`${WORKFLOW_DIR}/scripts/materialize_workspace.sh`)} \\
  --src ${shq(CANONICAL)} --dst ${shq(`${d.out_dir}/workspace`)} \\
  --shared-root ${shq(`${EVAL_DIR}/_shared`)} --link-aiter
cd ${shq(`${d.out_dir}/workspace`)}
# Pin the diff base to the canonical inside this private clone BEFORE applying RETAINED_BEST.
git init -q
git add -A
git -c user.email=team@workflow -c user.name=team commit -q -m ${shq(`canonical r${round}`)}
PIN_HEAD="$(git rev-parse --verify HEAD)"
[ -n "$PIN_HEAD" ]
printf '%s\\n' "$PIN_HEAD" > ${shq(`${d.out_dir}/.canonical_base`)}
[ -s ${shq(`${d.out_dir}/.canonical_base`)} ]
[ "$(cat ${shq(`${d.out_dir}/.canonical_base`)})" = "$PIN_HEAD" ]
# Seed with retained uncommitted winner (r${retainedSeed.round}, ${retainedSeed.geomean.toFixed(3)}x) after pinning .canonical_base.
if git apply ${shq(retainedSeed.patch)} || git apply --3way ${shq(retainedSeed.patch)}; then
  git -c user.email=team@workflow -c user.name=team add -A
  git -c user.email=team@workflow -c user.name=team commit -q -m ${shq(`seed retained r${retainedSeed.round} (${retainedSeed.geomean.toFixed(3)}x)`)}
else
  git merge --abort 2>/dev/null || true
  git reset --hard "$PIN_HEAD"
fi`}
\`\`\`
You may commit inside your workspace as you go; the patch is always taken against .canonical_base.
`}${readLine} If KK_OPERATOR is non-empty, also consult the operator/language SOTA cards under
KERNEL_KNOWLEDGE_DIR per your role's "operator/language SOTA knowledge (REFERENCE ONLY)" section
(facts/how-to only; measure everything; never go below baseline).
Save best_patch.diff via \`cd ${saveDirExpr} && git diff ${savePinExpr} > ${saveDiffExpr}\` when ${saveMetricLabel}>${CANDIDATE_FLOOR_TXT}.

## Inputs
${cfg({
        ...(EVO ? { EVOLUTION: EVO.engineerInput(d) } : {}),
        SPECIALTY: d.specialty,
        DIRECTION: { id: d.id, title: d.title, focus_files: d.focus_files || [], expected_speedup: d.expected_speedup, prompt: d.prompt },
        ...(isDeep ? { TARGET: d.expected_speedup ? `reach ${d.expected_speedup}x (or ~90% of the roofline ceiling), whichever is the harder bar` : 'reach ~90% of the roofline ceiling' } : {}),
        KERNEL_PATH: `${d.out_dir}/workspace`,
        OUTPUT_DIR: d.out_dir,
        CANONICAL, GPU_ID: d.gpu_id, SKILL_DIR: WORKFLOW_DIR, COMMANDMENT,
        codebase_context: `${EVAL_DIR}/codebase_context.md`,
        profiling_summary: profileSummary ? profileSummary.summary_path : '',
        PROFILING: PROFILE_ON ? 'on' : 'off',
        baseline_per_case: BASELINE_PER_CASE,
        INSIGHTS: history.insights,
        ...(STRATEGY || EVO ? {} : { CANONICAL_STATE: canonicalState() }),
        ...(retainedSeed ? { RETAINED_BEST: retainedSeed } : {}),
        ...(CANDIDATE_FLOOR !== 1.0 ? { CANDIDATE_FLOOR: CANDIDATE_FLOOR_TXT } : {}),
        KERNEL_KNOWLEDGE_DIR, KK_OPERATOR, KK_LANGUAGE,
        KK_REFS: (d.kk_refs && d.kk_refs.length ? d.kk_refs : KK_REFS),
        GFX, DEVICE_TARGET, PHYSICAL_CU_COUNT, ROOFLINE_STATUS,
        ...KB_INPUTS,
      })}

Return ONLY the worker_result.json structure as StructuredOutput.` +
      // Built inline, not via roleAgent(), so the injection has to be appended here too (and, for a
      // UT-module multi-GPU task only, the multi-GPU block).
      expertSkillsBlock(isDeep ? 'deep_engineer' : 'engineer') +
      (UT_MR ? multiGpuBlock(isDeep ? 'deep_engineer' : 'engineer') : '') +
      (EVO ? `\n\nAlso Read ${WORKFLOW_DIR}/../evo/roles/engineer.md for the selected-parent and donor contract.` : '') +
      fastModeEngineerBlock(d.out_dir),
      { phase: 'Optimize', label: `${isDeep ? 'deep' : 'eng'} ${d.id}:${d.specialty}`, schema: ENG_SCHEMA }, route
    ).then((eng) => ({ d, eng, route }));
    },

    async (prev) => {
      if (STRATEGY) return STRATEGY.verify(round, prev);
      const { d, eng, route } = prev;
      // Engineers run gpu_lock.sh from KERNEL_PATH; verify works in out_dir/verify, so it is not blocked.
      await stopAfterTimeout(eng, `${d.specialty === 'deep_explore' ? 'deep' : 'eng'} ${d.id}:${d.specialty}`,
        `${d.out_dir}/workspace`, 'Optimize');
      if (EVO && prev.evo_prepare_failed) return { d, eng, ver: null };
      let patch = `${d.out_dir}/best_patch.diff`;
      // Harvest is MEASUREMENT-anchored, not return-value-anchored. An engineer only writes
      // best_patch.diff when it beat the floor (the Optimize prompt: "Save best_patch.diff ... when
      // geomean>CANDIDATE_FLOOR"), so a lost/failed StructuredOutput does NOT imply there is no winning patch: an
      // engineer that died, timed out, or mis-returned can still have left an applies-clean above-floor diff
      // on disk (observed in a bake-off: a 1.56x Triton patch was silently dropped because its
      // worker_result.json/StructuredOutput never came back). The only return we can TRUST to suppress
      // a patch is a clean below-floor one — the engineer ran, measured, honestly reported <=the floor, and
      // therefore wrote no patch. In every other case (null/failed return, OR a claimed above-floor one) a patch
      // MIGHT be on disk, so we hand the path to verify and let the oracle be the source of truth. We
      // cannot stat the file from the workflow sandbox, so the "is there actually a patch" decision is
      // delegated to verify, which returns apply_failed on an absent/empty patch — dropped by the
      // `verified` filter below, i.e. the same outcome as skipping, but with no false loss.
      // An invalid/missing source verdict must reach Verify, even after an empty-patch return.
      const trustworthyBelowBaseline = eng && eng.status !== 'failed' && !(primSpeedup(eng) > CANDIDATE_FLOOR) &&
        eng.status !== 'invalid_measurement' && eng.measurement_valid === true;
      if (trustworthyBelowBaseline) {
        return { d, eng, ver: null, route };
      }
      if (EVO) {
        const custody = await EVO.checkPatch(d, patch);
        if (!custody) return { d, eng, ver: null };
        patch = custody.patch_object_path;
      }
      const recovered = !eng || eng.status === 'failed';
      if (recovered) log(`Round ${round} dir ${d.id}: engineer return ${eng ? 'failed' : 'missing'} — ` +
        `sending best_patch.diff to verify anyway (oracle decides).`);
      // eikos v2 E1 (R2): carry a host dispatch id for the verifier too, so its OWN terminal outcome can
      // reach P1's shadow (coverage beyond the engineer cycle + committer).
      const vlabel = `verify ${d.id}${recovered ? ' (recovered)' : ''}`;
      const vroute = ROUTING_ON ? {} : null;
      return agentT(
        roleAgent('verify_engineer', 'verify', 'Independently re-measure this candidate patch.', {
          CANONICAL, PATCH: patch, VERIFY_DIR: `${d.out_dir}/verify`,
          ENGINEER_WORKSPACE: `${d.out_dir}/workspace`,
          EVAL_DIR, WORKFLOW_DIR, GPU_ID: d.gpu_id, SKILL_DIR: WORKFLOW_DIR, COMMANDMENT, BASELINE_PER_CASE,
          ...(HARNESS_ADDENDUM ? { HARNESS_ADDENDUM } : {}),
          ...(REQUIRE_GRAPH_CAPTURE ? { REQUIRE_GRAPH_CAPTURE: '1' } : {}),
          ...(CANDIDATE_FLOOR !== 1.0 ? { CANDIDATE_FLOOR: CANDIDATE_FLOOR_TXT } : {}),
        }),
        { phase: 'Verify', label: vlabel, schema: VERIFY_SCHEMA }, vroute
      ).then((ver) => stopAfterTimeout(ver, vlabel, `${d.out_dir}/verify`, 'Verify')).then((ver) => {
        // eikos v2 E1 (R2): feed the verifier's own terminal outcome to P1 (shadow by default). A verifier
        // that produced a USABLE measurement did its job — SUCCESS — even if it found a bad kernel; an
        // `invalid_measurement` is INFRA (not the verifier's fault) and moves nothing; a null return is
        // already reported as `no_result` by agentT (so it is skipped here). This never touches the legacy
        // sonnet/eikos ladder, so routing stays byte-identical; it only feeds P1's shadow. (A worker-fault
        // climb for the verifier is NOT inferred — the host has no clean self-malfunction signal here.)
        if (ROUTING_ON && ver != null) {
          // eikos v2 E1 (R2 residual / Astra re-review #3 finding 4): "not invalid_measurement" was too
          // broad — VERIFY_SCHEMA permits ANY status string, so a non-null status:'failed' (or any unknown
          // status) was booked as SUCCESS. Require a RECOGNIZED, adequately-evidenced terminal verdict for
          // success: `verified` (a usable good-kernel measurement) OR `correctness_failed` (the verifier
          // established the kernel is wrong — still a usable measurement; the verifier did its job). An
          // `invalid_measurement` is INFRA (moves nothing). ANY other/unknown/incomplete status (incl.
          // 'failed', 'apply_failed', or an arbitrary schema string) is NOT an established measurement: it
          // is recorded as `no_result` (moves nothing) — NOT success, and NOT a verifier work-product fault
          // (the host has no clean verifier self-malfunction signal here). Shadow-only; routing byte-identical.
          const vUsable = says(ver.status, 'verified') || says(ver.status, 'correctness_failed');
          const vInvalid = says(ver.status, 'invalid_measurement');
          __p1WorkerOutcome(__routeScope(vlabel), vUsable,
            `verify status=${ver.status || ''} correctness=${ver.correctness || ''}`,
            vUsable ? 'work_product' : (vInvalid ? 'invalid_measurement' : 'no_result'),
            'host', vlabel, vroute ? vroute.dispatch_id : null);
        }
        return { d, eng, ver, patch, route };
      });
    }
  );

  const clean = results.filter(Boolean);
  // A strategy closes its own turns; one that stopped with nothing done ends the run here.
  const turns = STRATEGY ? STRATEGY.closeRound(results) : null;
  if (turns && turns.stopped && !turns.done.length) {
    stopReason = turns.stopped.reason;
    break;
  }
  if (EVO) await EVO.recordBatch(clean);
  // A strategy selects from its own candidates below; nothing is merged.
  const verified = STRATEGY ? [] : clean.filter(r => r.ver && says(r.ver.status, 'verified') &&
    says(r.ver.correctness, 'pass') && primSpeedup(r.ver) > CANDIDATE_FLOOR);
  if (!STRATEGY && CANDIDATE_FLOOR > 1.0) {
    for (const r of clean) {
      if (!r.ver || !says(r.ver.status, 'verified') || !says(r.ver.correctness, 'pass') || !r.patch) continue;
      const sp = primSpeedup(r.ver);
      if (sp > 1.0 && sp <= CANDIDATE_FLOOR && (!bestDiagnosticCandidate || sp > bestDiagnosticCandidate.geomean)) {
        bestDiagnosticCandidate = {
          round, id: r.d.id, source: `engineer ${r.d.id}`, geomean: sp,
          geomean_unweighted: r.ver.verified_geomean,
          weighted: r.ver.verified_weighted != null ? r.ver.verified_weighted : null,
          patch: r.patch, below_candidate_floor: true,
        };
      }
    }
  }
  // Routing: a direction that did not produce a verified, correct, above-floor patch is a failed cycle
  // for its lane. Honest below-floor counts too — the task was the speedup, not a clean return.
  if (ROUTING_ON) for (const r of clean) {
    const kindTag = r.d.specialty === 'deep_explore' ? 'deep' : 'eng';
    const sc = `${kindTag}:${r.d.specialty}`;
    const ev = !r.eng ? 'engineer returned nothing'
      : !r.ver ? `engineer reported ${primSpeedup(r.eng)}x <= floor ${CANDIDATE_FLOOR}`
      : `verify status=${r.ver.status} correctness=${r.ver.correctness} speedup=${primSpeedup(r.ver)}x floor=${CANDIDATE_FLOOR}`;
    // What kind of failure, for the Eikos decider: only a wrong or unusable work product says anything
    // about the lane. A skipped or silent engineer is no result; an invalid measurement is not the
    // patch's fault; a correct patch that did not beat the floor is a non-improvement.
    const kind = __routeSkipped[`${kindTag} ${r.d.id}:${r.d.specialty}`] ? 'no_result'
      : !r.ver ? 'non_improvement'
      : says(r.ver.status, 'invalid_measurement') ? 'invalid_measurement'
      : says(r.ver.status, 'apply_failed') && !r.eng ? 'no_result'
      : (says(r.ver.status, 'apply_failed') || says(r.ver.status, 'correctness_failed') ||
         says(r.ver.correctness, 'fail')) ? 'work_product'
      : 'non_improvement';
    // eikos v2 E1 (bug 5): the `!r.ver -> non_improvement` branch conflates a DELIBERATELY skipped
    // verification after a valid below-floor measurement (`trustBelow`, a true non_improvement) with a
    // verifier that was asked and returned NOTHING (ver==null from the recovered verify path — a
    // no_result that must move nothing). `kind` (hence the LIVE sonnet/eikos state) is UNCHANGED; only
    // P1's shadow receives the corrected `p1Kind`, so the default path stays byte-identical.
    const trustBelow = r.eng && r.eng.status !== 'failed' && !(primSpeedup(r.eng) > CANDIDATE_FLOOR) &&
      r.eng.status !== 'invalid_measurement' && r.eng.measurement_valid === true;
    const p1Kind = (kind === 'non_improvement' && !r.ver && !trustBelow) ? 'no_result' : kind;
    __routeOutcome(sc, verified.indexOf(r) >= 0, ev, kind, `${r.ver ? 'verify' : 'engineer'} ${r.d.id}`,
                   `${kindTag} ${r.d.id}:${r.d.specialty}`, r.route ? r.route.dispatch_id : null, p1Kind);
  }

  // --- (d) Build candidate list; integrate if >=2 verified --------------
  // `geomean` here is the PRIMARY metric used for sorting/gating/cumulative: the time-weighted
  // ratio-of-sums when a workload spec is active, else the unweighted geomean (unchanged behavior).
  // The raw unweighted geomean is retained separately for the report.
  let candidates = verified.map(r => ({
    source: `engineer ${r.d.id}`, id: r.d.id, title: r.d.title, specialty: r.d.specialty,
    geomean: primSpeedup(r.ver), geomean_unweighted: r.ver.verified_geomean,
    weighted: r.ver.verified_weighted != null ? r.ver.verified_weighted : null,
    arithmetic: r.ver.verified_arithmetic || r.ver.verified_geomean,
    per_case: r.ver.per_case || [], patch: r.patch,
  }));

  let integrate = null;
  if (verified.length >= 2) {
    phase('Merge');
    integrate = await agentT(
      roleAgent('integrator', 'integrate', 'Combine this round\'s verified patches into one best implementation.', {
        CANONICAL, INTEGRATE_DIR: `${EVAL_DIR}/round_${round}/integrate`,
        EVAL_DIR, WORKFLOW_DIR, GPU_ID: GPU_POOL, SKILL_DIR: WORKFLOW_DIR, COMMANDMENT, BASELINE_PER_CASE,
        BEST_INDIVIDUAL: Math.max(...candidates.map(c => c.geomean)),
        PATCHES: verified.map(r => ({ id: r.d.id, specialty: r.d.specialty, title: r.d.title,
          strategy: r.eng ? r.eng.strategy : '', verified_geomean: r.ver.verified_geomean,
          files: r.d.focus_files || [], patch: r.patch })),
        INSIGHTS: history.insights,
      }),
      { phase: 'Merge', label: `integrate r${round}`, schema: INTEGRATE_SCHEMA });
    await stopAfterTimeout(integrate, `integrate r${round}`, `${EVAL_DIR}/round_${round}/integrate`, 'Merge');
    const integrateCustody = EVO && integrate && integrate.best && integrate.best.patch_file
      ? await EVO.checkPatch({ id: `r${round}_integrated` }, integrate.best.patch_file) : null;
    const integPrim = integrate && integrate.best ? primSpeedup({
      verified_weighted: integrate.best.weighted, verified_geomean: integrate.best.geomean,
    }) : 0;
    const integPatch = EVO
      ? (integrateCustody ? integrateCustody.patch_object_path : '')
      : (integrate && integrate.best && typeof integrate.best.patch_file === 'string'
          ? integrate.best.patch_file.trim() : '');
    if (integrate && (!EVO || integrateCustody) && integrate.conclusion === 'improved' && integrate.best &&
      integPatch && integPrim > Math.max(...candidates.map(c => c.geomean))) {
      candidates.push({
        source: 'integrated', id: `r${round}_integrated`, title: 'integrated', specialty: 'integrate',
        geomean: integPrim, geomean_unweighted: integrate.best.geomean,
        weighted: integrate.best.weighted != null ? integrate.best.weighted : null,
        arithmetic: integrate.best.arithmetic || integrate.best.geomean,
        per_case: integrate.best.per_case || [], patch: integPatch,
      });
    } else if (integrate && integrate.conclusion === 'improved' && integrate.best && !integPatch &&
      integPrim > Math.max(...candidates.map(c => c.geomean))) {
      log(`Round ${round}: integrate claimed improved (${integPrim.toFixed(3)}x) without a usable patch_file — keeping verified individual candidate.`);
    }
  }

  candidates.sort((a, b) => b.geomean - a.geomean);
  const selected = STRATEGY ? STRATEGY.select() : null;
  const winner = STRATEGY ? selected && STRATEGY.winnerOf(selected) : candidates[0] || null;
  const improved = !!(winner && winner.geomean > cumulative * (1 + MIN_IMPROVE));
  // Progress vs bestSeen (r1: cumulative if >=0), decoupled from MIN_IMPROVE.
  // A round with NO candidate is never progress, so a dead round still counts against MAX_NO_IMPROVE.
  const madeProgress = !!(winner && (
    searchedRounds > 0 && bestSeen > 0
      ? winner.geomean > bestSeen * (1 + PROGRESS_DELTA)
      : (PROGRESS_DELTA >= 0
          ? winner.geomean > cumulative * (1 + PROGRESS_DELTA)
          : winner.geomean > cumulative)
  ));
  const strictAdvance = !!(winner && winner.geomean > Math.max(cumulative, bestSeen, 1.0));
  // eikos v2 E1 (R3): did the winner ACTUALLY get installed into the canonical workspace this round? This
  // is the only thing that may reset the stagnation stop below besides genuine new search progress. A
  // rediscovered-but-uninstalled candidate (improved, yet the commit failed) must NOT reset it.
  let installed = false;

  // --- (e) Commit the winner into the canonical workspace ---------------
  // A strategy records its winner instead (a mega candidate tree is the artifact; nothing is applied).
  const higherRetained = pendingCanonicalBest();
  const deferredByHigherRetained = !!(improved && higherRetained && winner && winner.geomean <= higherRetained.geomean);
  if (STRATEGY) {
    STRATEGY.recordWinner(winner, improved);
  } else if (deferredByHigherRetained) {
    log(`Round ${round}: deferring weaker mid-loop install (${winner.source} ${winner.geomean.toFixed(3)}x <= retained uncommitted ${higherRetained.source} ${higherRetained.geomean.toFixed(3)}x) so the stronger patch keeps its canonical base for final promotion.`);
  } else if (improved) {
    // ABORT-AND-QUARANTINE: ambiguous commits quarantine; non-routed clean rollback leaves cumulative unchanged.
    const midPreHeadFile = `${EVAL_DIR}/.commit_pre_head_r${round}`;
    const commitPrompt = buildCommitPrompt(
      `You are the TechLead committing round ${round}'s winning patch into the canonical workspace.`,
      `round ${round} winner: ${winner.source} (${winner.geomean.toFixed(2)}x)`,
      winner.patch, midPreHeadFile);
    const commitOutcome = await commitCandidateToCanonical(winner, {
      label: `commit r${round}`, roundNum: round, prompt: commitPrompt, isFinal: false, preHeadFile: midPreHeadFile,
    });
    if (commitOutcome.abortResult) return commitOutcome.abortResult;
    if (commitOutcome.committed) {
      cumulative = winner.geomean;
      bestPerCase = winner.per_case && winner.per_case.length ? winner.per_case : bestPerCase;
      finalWinner = winner;
      roundsCommitted += 1;
      installed = true;        // the winner is now the installed incumbent artifact
      committedRounds.push({ round, source: winner.source, geomean: winner.geomean });

      // --- (f) Re-profile the new best (only with args.profile='on') -------
      if (PROFILE_ON) {
        if (FAST_MODE && (dispatched >= BUDGET || round >= MAX_ROUNDS)) {
          log(`  [fast_mode] last round (${round}) -- skipping the re-profile.`);
        } else {
          profileSummary = await agentT(
            roleAgent('profile_engineer', 'reprofile', 'Re-profile the new best and explain the bottleneck shift.', {
              WORKSPACE: CANONICAL, EVAL_DIR, SKILL_DIR: WORKFLOW_DIR, GPU_ID: GPU_POOL, ROUND: round,
              COMMANDMENT, PREVIOUS_METRICS: profileSummary, ...COUNTER_INPUTS,
            }),
            { phase: 'Optimize', label: `reprofile r${round}`, schema: PROFILE_SCHEMA });
        }
      }
    }
  }

  if (winner && winner.geomean > bestSeen) {
    bestSeen = winner.geomean;
    if (!STRATEGY && winner.patch && typeof winner.patch === 'string' && winner.patch.trim()) {
      bestSeenCandidate = {
        ...winner,
        round,
        committed: installed,
        canonical_rounds_committed: roundsCommitted,
      };
    }
  }
  if (!STRATEGY && winner && winner.patch && typeof winner.patch === 'string' && winner.patch.trim()) {
    if (!waveBestCandidate || winner.geomean > waveBestCandidate.geomean) {
      waveBestCandidate = {
        ...winner,
        round,
        committed: installed,
        canonical_rounds_committed: roundsCommitted,
      };
    }
  }
  if (!STRATEGY) searchedRounds++;
  // Reset stagnation only on search progress or real install (failed commit leaves installed=false).
  if (STRATEGY) STRATEGY.roundCounters(turns, improved);
  else if (madeProgress || installed) { noImprove = 0; } else { noImprove++; }
  if (EIKOS_SHADOW_ON) {
    // Measured facts only. The commit agent's own return is not captured by the lane, so a commit is
    // recorded as "not_captured", never inferred from the tracked incumbent value.
    const o = { verified_candidates: verified.length, winner_speedup: winner ? winner.geomean : null,
                improved: improved, made_progress: madeProgress, installed: installed, commit_reported: 'not_captured',
                tracked_incumbent_after: cumulative };
    if (eikosRec) eikosRec.outcome = o;
    eikosLastOutcome = o;
  }

  // --- update cross-round memory (insight blackboard + hypothesis ledger)
  // A strategy persists its own round and candidate state; a non-empty return is the reason to stop.
  const strategyStop = STRATEGY ? await STRATEGY.memory(round, turns, selected, improved) : '';
  if (strategyStop) {
    stopReason = strategyStop;
    break;
  }
  const memLabel = `tech_lead:memory r${round}`;
  const memDispatched = !STRATEGY && !(FAST_MODE && (dispatched >= BUDGET || round >= MAX_ROUNDS)) && !(STATE_DIR && unresolvedStateWriter);
  let memRoute = null, memGen = null, memExpGen = null;
  if (STATE_DIR && memDispatched) {
    delete __routeSkipped[memLabel];
    TIMED_OUT_LABELS.delete(memLabel);
    memRoute = {};
    memExpGen = confirmedStateGen;
    memGen = confirmedStateGen + 1;
  }
  const mem = !memDispatched ? null : await agentT(
    roleAgent('tech_lead', 'update_memory', 'Distill durable insights + update the hypothesis ledger.', {
      EVAL_DIR, ROUND: round, SKILL_DIR: WORKFLOW_DIR,
      ROUND_RESULTS: clean.map(r => ({ id: r.d.id, title: r.d.title, specialty: r.d.specialty,
        expected: r.d.expected_speedup, claimed: r.eng ? r.eng.speedup_geomean : 0,
        verified: r.ver ? r.ver.verified_geomean : 0, status: r.ver ? r.ver.status : (r.eng ? r.eng.status : 'none'),
        notes: r.eng ? r.eng.notes : '' })),
      INTEGRATE: integrate, WINNER: winner ? { source: winner.source, geomean: winner.geomean } : null,
      IMPROVED: improved, COMMITTED: installed, CANONICAL_STATE: canonicalState(),
      REPROFILE_SHIFT: profileSummary ? profileSummary.shift_note : '',
      PRIOR_HISTORY: history,
      ...(STATE_DIR ? { STATE_DIR, CANONICAL, CUMULATIVE_SPEEDUP: cumulative, BEST_PER_CASE: bestPerCase,
        EXPECTED_STATE_GENERATION: memExpGen, STATE_GENERATION: memGen } : {}),
      ...(SHARED_KB ? { SHARED_KB, TARGET_LANGUAGE } : {}),
    }),
    { phase: 'Optimize', label: memLabel, schema: MEMORY_SCHEMA, ...(STATE_DIR ? { max_retries: 1 } : {}) }, memRoute || undefined);
  if (STATE_DIR && memDispatched) {
    const memSkipped = ROUTING_ON && !!__routeSkipped[memLabel] && !(memRoute && memRoute.dispatch_id) && mem == null;
    if (!memSkipped) {
      const memTo = TIMED_OUT_LABELS.has(memLabel);
      const memAck = !!(mem && !memTo && mem.ok !== false && mem.state_persisted === true && mem.state_generation === memGen);
      if (memAck) confirmedStateGen = memGen;
      else {
        const reason = memTo ? 'timeout' : mem == null ? 'no_result'
          : (mem.ok === false || mem.state_persisted === false) ? String(mem.state_persist_note || mem.note || 'memory_persist_failed')
          : mem.state_persisted === true ? 'memory_persist_generation_mismatch'
          : 'memory_persist_unacknowledged';
        unresolvedStateWriter = { label: memLabel, round, generation: memGen, expected_generation: memExpGen,
          reason, dispatch_id: (memRoute && memRoute.dispatch_id) || null };
        log(`WARNING: ${memLabel} persistence unconfirmed (${reason}); halting further mutations.`);
      }
    }
  }
  if (mem) {
    if (mem.insights) history.insights = mem.insights;
    if (mem.ledger) history.ledger = history.ledger.concat(mem.ledger);
    if (mem.bottleneck_now) history.bottleneck_now = mem.bottleneck_now;
    if (mem.suggest_next) history.suggest_next = mem.suggest_next;
  }
  // Enforce the round's KB budget. Honest about what this can and cannot do: stripping a citation
  // does NOT un-influence a direction that was already planned with a card in mind — only the prompt
  // above can do that. What the strip buys is OBSERVABILITY: `kbCapBound` counts the rounds where the
  // planner overran its budget, so "the KB quietly took over planning" becomes a number in the run's
  // return value instead of something you infer from a speedup that got worse.
  if (USE_LEARNED_READ) {
    let seeded = 0; const stripped = [];
    for (const d of directions) {
      if (!d.learned_refs || !d.learned_refs.length) continue;
      if (seeded < KB_DIR_CAP) { seeded++; continue; }
      stripped.push(d.id); d.learned_refs = [];
    }
    // A round where EVERY direction is KB-seeded has no control in it at all.
    if (KB_COLD_DIRECTION && directions.length && directions.every(d => (d.learned_refs || []).length)) {
      const last = directions[directions.length - 1];
      stripped.push(`${last.id}(forced cold)`); last.learned_refs = [];
    }
    if (stripped.length) {
      kbCapBound++;
      log(`Round ${round}: KB budget ${KB_DIR_CAP} exceeded — un-cited ${stripped.join(', ')} ` +
          `(the directions still run). Rounds where the cap bound so far: ${kbCapBound}.`);
    }
  }

  // Join the planner's declared citations against what the verifier independently measured. Derived
  // here rather than self-reported: the planner said which card seeded which direction, the verifier
  // re-measured that direction without knowing, and their join is a fact neither one could fake.
  // `became_winner` and not `verified > 1.0` is the standing test — verified_geomean is measured
  // against the FROZEN baseline, so once a kernel sits at 2.5x cumulative every non-regressing
  // direction clears 1.0 and a card would accrue credit for advancing nothing.
  for (const r of clean) {
    for (const cardRef of (r.d.learned_refs || [])) {
      citations.push({
        card: cardRef, round, direction: r.d.id, specialty: r.d.specialty,
        // null, NOT 0, when the verifier produced nothing. `kb.py` scores <=1.0 as a real loss, so
        // encoding "no evidence" as 0 charged a card for a verifier that crashed or timed out.
        cited_then_verified: r.ver && Number.isFinite(r.ver.verified_geomean)
          ? r.ver.verified_geomean : null,
        // Strict credit: won and beat pre-round incumbent, bestSeen, and 1.0.
        became_winner: !!(winner && winner.id === r.d.id && strictAdvance),
      });
    }
  }
  if (!STRATEGY) history.rounds.push({
    round,
    directions: directions.map(d => ({ id: d.id, title: d.title, specialty: d.specialty,
      learned_refs: d.learned_refs || [] })),
    results: clean.map(r => ({ id: r.d.id, claimed: r.eng ? r.eng.speedup_geomean : 0,
      verified: r.ver ? r.ver.verified_geomean : 0, status: r.ver ? r.ver.status : (r.eng ? r.eng.status : 'none') })),
    integrate: integrate ? { conclusion: integrate.conclusion, geomean: integrate.best ? integrate.best.geomean : 0 } : null,
    winner: winner ? { source: winner.source, geomean: winner.geomean } : null,
    improved, committed: installed, cumulative,
  });
  log(`Round ${round} done. winner=${winner ? winner.source + ' ' + winner.geomean.toFixed(3) + 'x' : 'none'}, cumulative=${cumulative.toFixed(3)}x${bestSeen > cumulative ? `, bestSeen=${bestSeen.toFixed(3)}x` : ''}, noImprove=${noImprove}`);
  if (!STRATEGY && STATE_DIR && unresolvedStateWriter) break;
  // A strategy keeps every round's artifacts (its candidates' Verify evidence) and ends on its stop rule.
  if (STRATEGY) {
    if (STRATEGY.stop(round, turns, selected)) break;
    continue;
  }

  // Issue #429: reclaim superseded heavy copies after each round, then CONTINUE optimizing.
  // Disk pressure must never abort the loop — reclaim (and under pressure, --force-heavy) only.
  // Agents (not this JS runtime) execute the bash; the prompt below is also mirrored into the
  // next round's tech_lead context via STORAGE_NOTE so it is not dropped on a dry orchestrator.
  const reclaimCmd =
    `bash ${WORKFLOW_DIR}/scripts/reclaim_eval_artifacts.sh --eval-dir ${EVAL_DIR} --keep-round ${round}` +
    `; bytes=$(du -sb ${EVAL_DIR} 2>/dev/null | awk '{print $1}');` +
    ` soft=\${GEAK_EVAL_SOFT_BYTES:-34359738368}; hard=\${GEAK_EVAL_HARD_BYTES:-68719476736};` +
    ` if [ -n "$bytes" ] && [ "$bytes" -gt "$hard" ]; then` +
    `   bash ${WORKFLOW_DIR}/scripts/reclaim_eval_artifacts.sh --eval-dir ${EVAL_DIR} --keep-round ${round} --force-heavy;` +
    ` elif [ -n "$bytes" ] && [ "$bytes" -gt "$soft" ]; then` +
    `   bash ${WORKFLOW_DIR}/scripts/reclaim_eval_artifacts.sh --eval-dir ${EVAL_DIR} --keep-round ${round};` +
    ` fi` +
    `; echo STORAGE_RECLAIM_DONE round=${round}`;
  if (ABL_B6) {
    ABL_PENDING.push(reclaimCmd);
    log(`  [B6] storage reclaim r${round} folded into the next agent — no dedicated dispatch.`);
  } else
  await agentT(
    `Storage reclaim after round ${round} (issue #429). Run EXACTLY this bash, then return ` +
    `{ok:true, note:"reclaimed"}. Do NOT stop optimizing — reclaim frees disk so later rounds can run.\n` +
    `\`\`\`bash\n${reclaimCmd}\n\`\`\``,
    { phase: 'Optimize', label: `storage:reclaim r${round}`,
      schema: { type: 'object', additionalProperties: true,
        properties: { ok: { type: 'boolean' }, note: { type: 'string' } },
        required: ['ok'] } });
}

if (STRATEGY) {
  const r = await STRATEGY.afterLoop();
  if (r) return r.exit;
}

// Promote best uncommitted verified candidate beating incumbent at exit.
let finalPromotionFailed = false;
let finalPromotionError = '';
let statePersist = null;
const hasUnbankedBetter = !!pendingCanonicalBest() && !(STATE_DIR && unresolvedStateWriter);
if (hasUnbankedBetter) {
  phase('Merge');
  log(`Post-loop promotion: best verified candidate ${bestSeenCandidate.source} ` +
      `(round ${bestSeenCandidate.round}, ${bestSeenCandidate.geomean.toFixed(3)}x) beats incumbent ` +
      `${cumulative.toFixed(3)}x (missed MIN_IMPROVE=${MIN_IMPROVE} mid-loop) — promoting into canonical.`);
  const finalPreHeadFile = `${EVAL_DIR}/.commit_pre_head_final`;
  const promoPrompt = buildCommitPrompt(
    `You are the TechLead promoting the run's best verified candidate (round ${bestSeenCandidate.round}, ` +
    `${bestSeenCandidate.source}, ${bestSeenCandidate.geomean.toFixed(3)}x vs incumbent ${cumulative.toFixed(3)}x) ` +
    `into the canonical workspace before final report and validation.`,
    `promote best verified winner: round ${bestSeenCandidate.round} ${bestSeenCandidate.source} (${bestSeenCandidate.geomean.toFixed(3)}x)`,
    bestSeenCandidate.patch, finalPreHeadFile);
  const promoOutcome = await commitCandidateToCanonical(bestSeenCandidate, {
    label: 'commit final', roundNum: bestSeenCandidate.round, prompt: promoPrompt, isFinal: true, preHeadFile: finalPreHeadFile,
  });
  if (promoOutcome.abortResult) return promoOutcome.abortResult;
  if (promoOutcome.committed) {
    cumulative = bestSeenCandidate.geomean;
    bestPerCase = bestSeenCandidate.per_case && bestSeenCandidate.per_case.length
      ? bestSeenCandidate.per_case : bestPerCase;
    finalWinner = bestSeenCandidate;
    roundsCommitted += 1;
    bestSeenCandidate.committed = true;
    committedRounds.push({
      round: bestSeenCandidate.round,
      source: bestSeenCandidate.source,
      geomean: bestSeenCandidate.geomean,
      promoted_at_end: true,
    });
    const promoRound = history.rounds.find(r => r.round === bestSeenCandidate.round);
    if (promoRound) { promoRound.promoted_at_end = true; promoRound.committed = true; }
    log(`Post-loop promotion committed: canonical now at ${cumulative.toFixed(3)}x (${bestSeenCandidate.source}).`);
    if (STATE_DIR) {
      const lastCompletedRound = history.rounds.length
        ? history.rounds[history.rounds.length - 1].round : bestSeenCandidate.round;
      const persistExpGen = confirmedStateGen;
      const persistGen = confirmedStateGen + 1;
      const stateJson = JSON.stringify({
        cumulative, insights: history.insights, ledger: history.ledger,
        bottleneck_now: history.bottleneck_now, best_per_case: bestPerCase,
        last_round: lastCompletedRound, state_generation: persistGen,
      });
      const persistLabel = 'state:persist final';
      delete __routeSkipped[persistLabel];
      TIMED_OUT_LABELS.delete(persistLabel);
      const persistRoute = {};
      const persistRes = await agentT(
        `Persist promoted canonical and STATE.json (gen ${persistGen}).\n` +
        `\`\`\`bash\nset -euo pipefail\nmkdir -p ${shq(STATE_DIR)}\n` +
        `TMP_JSON="$(mktemp ${shq(`${STATE_DIR}/.state_final.XXXXXX`)})"\ntrap 'rm -f "$TMP_JSON"' EXIT\n` +
        `cat <<'GEAK_STATE_JSON_EOF' > "$TMP_JSON"\n${stateJson}\nGEAK_STATE_JSON_EOF\n` +
        `bash ${shq(`${WORKFLOW_DIR}/scripts/publish_state.sh`)} --state-dir ${shq(STATE_DIR)} --canonical ${shq(CANONICAL)} --eval-dir ${shq(EVAL_DIR)} --workflow-dir ${shq(WORKFLOW_DIR)} --expected-gen ${persistExpGen} --generation ${persistGen} --state-json-file "$TMP_JSON"\n\`\`\`\n` +
        `Return {"ok":false,"state_dir":${JSON.stringify(STATE_DIR)},"note":"<reason>"} on non-zero exit, else {"ok":true,"state_dir":${JSON.stringify(STATE_DIR)}}.\n\n## Inputs\n${cfg({ STATE_DIR, CANONICAL, CUMULATIVE_SPEEDUP: cumulative, BEST_PER_CASE: bestPerCase, EXPECTED_STATE_GENERATION: persistExpGen, STATE_GENERATION: persistGen })}`,
        { phase: 'Merge', label: persistLabel,
          schema: obj({ ok: { type: 'boolean' }, state_dir: { type: 'string' }, note: { type: 'string' } }, ['ok']),
          max_retries: 1 }, persistRoute);
      const persistSkipped = ROUTING_ON && !!__routeSkipped[persistLabel] && !(persistRoute && persistRoute.dispatch_id) && persistRes == null;
      const persistOk = !!(persistRes && persistRes.ok === true);
      if (persistOk) confirmedStateGen = persistGen;
      const persistReason = persistOk ? null : persistSkipped ? 'skipped_by_router'
        : TIMED_OUT_LABELS.has(persistLabel) ? 'timeout' : persistRes == null ? 'no_result'
        : (persistRes.note ? String(persistRes.note) : 'persist_returned_false');
      statePersist = {
        ok: persistOk, state_dir: STATE_DIR, last_round: lastCompletedRound, cumulative, state_generation: persistGen,
        expected_generation: persistExpGen,
        ...(persistReason ? { reason: persistReason } : {}),
        ...(persistRoute && persistRoute.dispatch_id ? { dispatch_id: persistRoute.dispatch_id } : {}),
      };
      if (!persistOk) log(`WARNING: ${persistLabel} failed (${persistReason}) — continuation state at ${STATE_DIR} may be stale.`);
    }
  } else {
    finalPromotionFailed = true;
    finalPromotionError = promoOutcome.note || 'final_commit_failed';
    log(`Post-loop promotion NOT committed (${finalPromotionError}); keeping canonical at ${cumulative.toFixed(3)}x ` +
        `and recording un-banked artifact ${bestSeenCandidate.patch}.`);
  }
}
if (STATE_DIR && unresolvedStateWriter && !statePersist) {
  statePersist = {
    ok: false, state_dir: STATE_DIR,
    last_round: history.rounds.length ? history.rounds[history.rounds.length - 1].round : round,
    cumulative, reason: `unresolved_predecessor_writer:${unresolvedStateWriter.label}`,
    unresolved_writer: unresolvedStateWriter,
  };
}
const candSnap = (c, extra) => ({
  round: c.round, id: c.id, source: c.source, geomean: c.geomean,
  geomean_unweighted: c.geomean_unweighted != null ? c.geomean_unweighted : c.geomean,
  weighted: c.weighted != null ? c.weighted : null, patch: c.patch || '',
  ...(c.geomean <= 1.0 ? { below_baseline: true } : {}), ...extra,
});
const promotableUnbanked = (!STRATEGY && bestSeenCandidate && !bestSeenCandidate.committed)
  ? candSnap(bestSeenCandidate, finalPromotionFailed ? { promotion_error: finalPromotionError || 'final_commit_failed' } : {}) : null;
const isResumedWave = !!(setup.resumed && setup.prior_state);
const bestWaveCandidate = (!STRATEGY && !promotableUnbanked && roundsCommitted === 0 &&
  waveBestCandidate && !waveBestCandidate.committed && isResumedWave)
  ? candSnap(waveBestCandidate, waveBestCandidate.geomean <= cumulative ? { below_prior_best: true } : {}) : null;

const bestUnbanked = promotableUnbanked ||
  (!STRATEGY && !bestWaveCandidate && roundsCommitted === 0 && bestDiagnosticCandidate ? bestDiagnosticCandidate : null);
const belowFloorDiagnostic = (!STRATEGY && bestWaveCandidate && roundsCommitted === 0 && bestDiagnosticCandidate)
  ? bestDiagnosticCandidate : null;

// ===========================================================================
// PHASE: Final report (TechLead)
// ===========================================================================
phase('Report');
const report = await agentT(
  roleAgent('tech_lead', 'report', 'Write the final report and the cumulative final patch.' +
    (isResumedWave ? ' Resumed deep-mode wave: require valid .original_base and .wave_base pins, write the task-relative cumulative patch verified with git apply --check against KERNEL_PATH_ORIG to final_patch.diff (empty if pins missing or check fails), and keep the wave-local diff in wave_delta.diff.' : '') +
    (UT_MR ? ' Multi-GPU job: copy each case\'s per-rank baseline times and alignment from ' +
      'BASELINE_PER_CASE (rank_ms, alignment) into its per_case row (baseline_rank_ms, alignment) when ' +
      'they are there; a case with only the merged time keeps it.' : ''), {
    EVAL_DIR, WORKSPACE: CANONICAL, SKILL_DIR: WORKFLOW_DIR,
    HISTORY: history, FINAL_WINNER: finalWinner, BASELINE_PER_CASE,
    BASELINE_GEOMEAN_MS, CUMULATIVE_SPEEDUP: cumulative,
    ...(isResumedWave ? { KERNEL_PATH_ORIG, RESUMED_WAVE: 'true' } : {}),
    ...((bestUnbanked || bestWaveCandidate) ? { BEST_UNBANKED_CANDIDATE: bestUnbanked || bestWaveCandidate } : {}),
    ...MR_INPUTS,
  }),
  { phase: 'Report', label: 'tech_lead:report', schema: UT_MR ? REPORT_SCHEMA_MR : REPORT_SCHEMA });

// ===========================================================================
// PHASE: Director validation + arbitration
// ===========================================================================
// mode=mega: the deliverable is what the code installed in CANONICAL, written by code (empty when nothing held at
// the final re-measure); the report agent does not pick a patch (MoE 12-06: a report shipped an unverified lane head).
if (MEGA && report) {
  const fp = `${EVAL_DIR}/final_patch.diff`, ed = megaEditable().map(shq).join(' ');
  const root = `$(git -C ${CANONICAL} rev-list --max-parents=0 HEAD | tail -n 1)`;
  await megaRun(`${ed ? megaDelivDiff(`git -C ${CANONICAL}`, root, 'HEAD') : `git -C ${CANONICAL} diff --binary ${root} HEAD`} > ${fp}`,
    'mega:patch');
  Object.assign(report, { final_patch: fp, final_speedup_geomean: cumulative });
}
phase('Validate');
const validation = await agentT(
  roleAgent('director', 'validate', 'Independently validate the final patch vs the TRUE baseline.', {
    KERNEL_PATH_ORIG, EVAL_DIR, WORKSPACE: CANONICAL, SKILL_DIR: WORKFLOW_DIR, GPU_ID: GPU_POOL,
    APPLY_TO_ORIGINAL, COMMANDMENT, FROZEN_ORACLE: FROZEN_ORACLE ? 'true' : 'false',
    FINAL_PATCH: report ? report.final_patch : `${EVAL_DIR}/final_patch.diff`,
    TECH_LEAD_REPORTED_GEOMEAN: report ? report.final_speedup_geomean : cumulative,
    ...(HAS_WORKLOAD && report && report.final_speedup_weighted != null
        ? { TECH_LEAD_REPORTED_WEIGHTED: report.final_speedup_weighted } : {}),
    BASELINE_TIMING: BASELINE_PER_CASE,
    ...(bestUnbanked ? { BEST_UNBANKED_CANDIDATE: bestUnbanked } : {}),
    ...MR_INPUTS,
  }),
  { phase: 'Validate', label: 'director:validate', schema: UT_MR ? VALIDATE_SCHEMA_MR : VALIDATE_SCHEMA });

// Multi-rank receipt (A01). The director reports the merged time of every timed case (the baseline
// leg always, the candidate leg once a candidate was produced), plus each rank's time and the
// alignment method when the UT reports them. Neither an incomplete receipt nor missing per-rank detail
// changes validation_status: what is missing goes into arbitration_note and timing_receipt_gap. The
// lane returns the director's receipt when it has the merged times, else the Benchmark's baseline
// record, else null.
let TIMING_RECEIPT = null;
let RECEIPT_GAP = '';
if (UT_MR) {
  RECEIPT_GAP = validation ? receiptGap(validation.timing_receipt, RANKS, !!finalWinner)
    : 'the director returned no validation';
  const note = validation && !RECEIPT_GAP ? receiptNote(validation.timing_receipt, RANKS, !!finalWinner) : '';
  const missing = [RECEIPT_GAP, note].filter(Boolean).join('; ');
  if (validation && missing) {
    validation.arbitration_note = `${validation.arbitration_note ? `${validation.arbitration_note} ` : ''}` +
      `[lane] ${RANKS}-GPU job, per-rank receipt incomplete: ${missing}; merged times used.`;
    log(`Validate note: ${RANKS}-GPU job, ${missing}; validation_status unchanged.`);
  }
  if (!RECEIPT_GAP && note) RECEIPT_GAP = note;
  TIMING_RECEIPT = validation && !receiptGap(validation.timing_receipt, RANKS, !!finalWinner)
    ? validation.timing_receipt
    : (!BENCH_RANK_GAP ? benchReceipt(BASELINE_PER_CASE, RANKS, bench.rank_timing_source) : null);
}

const finalGeomean = validation ? validation.director_verified_speedup_geomean : cumulative;
// PRIMARY headline: the time-weighted speedup when workload-aligned, else the geomean (unchanged).
const finalWeighted = validation && validation.director_verified_speedup_weighted != null
  ? validation.director_verified_speedup_weighted : null;
const finalPrimary = HAS_WORKLOAD && Number.isFinite(finalWeighted) ? finalWeighted : finalGeomean;
const readDiffEv = (o, source) => {
  if (!o || typeof o !== 'object') return null;
  const bytes = Number.isFinite(o.final_patch_bytes) && o.final_patch_bytes >= 0 ? o.final_patch_bytes : null;
  const flag = typeof o.has_material_diff === 'boolean' ? o.has_material_diff : null;
  return bytes == null && flag == null ? null : { hasMaterial: flag != null && bytes != null ? flag && bytes > 0 : (flag != null ? flag : bytes > 0), bytes, flag, source };
};
const reconcileDiffEvidence = (repObj, valObj) => {
  const r = readDiffEv(repObj, 'tech_lead:report'), v = readDiffEv(valObj, 'director:validate');
  if (!r || !v) return (r || v) ? { hasMaterial: (r || v).hasMaterial, bytes: (r || v).bytes, source: (r || v).source } : null;
  if (v.bytes != null) return { hasMaterial: v.bytes > 0 && v.flag !== false, bytes: v.bytes, source: 'director:validate' };
  if (r.bytes === 0) return { hasMaterial: false, bytes: 0, source: 'tech_lead:report+director:validate' };
  if (v.flag === false || r.hasMaterial === false) return { hasMaterial: false, bytes: r.bytes, source: 'tech_lead:report+director:validate' };
  return { hasMaterial: true, bytes: r.bytes, source: 'director:validate' };
};
const measuredDiffEvidence = reconcileDiffEvidence(report, validation);
const canonicalHasMaterialCommit = roundsCommitted > 0 || !!warm_start.adopted || MODE === 'author';
const deliverableEmpty = measuredDiffEvidence != null
  ? !measuredDiffEvidence.hasMaterial
  : !canonicalHasMaterialCommit;
const rawFinalPatch = report ? report.final_patch : `${EVAL_DIR}/final_patch.diff`;
const hasUsableFinalPatch = typeof rawFinalPatch === 'string' && rawFinalPatch.trim().length > 0;
const waveLocalEmptyDelta = isResumedWave && roundsCommitted === 0 && deliverableEmpty;
const bankedNothingWithVerified = !STRATEGY && deliverableEmpty && !!(bestUnbanked || bestWaveCandidate);
const knownEmptyDeliverable = !STRATEGY && (bankedNothingWithVerified || waveLocalEmptyDelta || !hasUsableFinalPatch || (measuredDiffEvidence != null && !measuredDiffEvidence.hasMaterial));
const statePersistFailed = !!(statePersist && !statePersist.ok);
const rawValidationStatus = validation ? validation.validation_status : 'unknown';
const effectiveValidationStatus = (statePersistFailed && String(rawValidationStatus || '').toLowerCase() === 'accepted') ? 'state_persist_failed'
  : (bankedNothingWithVerified && String(rawValidationStatus || '').toLowerCase() === 'accepted') ? 'no_patch_banked' : rawValidationStatus;
if (bankedNothingWithVerified) {
  const diagCand = promotableUnbanked || bestWaveCandidate || bestUnbanked;
  log(`WARNING: ${waveLocalEmptyDelta ? 'resumed wave-local diff' : 'final_patch.diff'} is empty (rounds_committed=${roundsCommitted}), ` +
      `but a verified un-banked candidate exists: ${diagCand.source} (round ${diagCand.round}, ` +
      `${diagCand.geomean.toFixed(3)}x, patch=${diagCand.patch}). ` +
      `Reporting validation_status='${effectiveValidationStatus}' (raw director status='${rawValidationStatus}').`);
}
log(`COMPLETE. ${KERNEL_NAME}: verified ${HAS_WORKLOAD ? 'time-weighted' : 'geomean'} ${finalPrimary ? finalPrimary.toFixed(3) : '?'}x` +
    `${HAS_WORKLOAD && Number.isFinite(finalGeomean) ? ` (unweighted geomean ${finalGeomean.toFixed(3)}x)` : ''}` +
    ` (status ${effectiveValidationStatus}). Results in ${EVAL_DIR}`);

// ===========================================================================
// PHASE: UpdateExperience — distill ONE reusable card into this workflow's knowledge/learned/
// (see knowledge/learned/README.md). Runs ONCE, at the very end: never per round, because only
// the final director-verified speedup is evidence a card may cite. `validation` is required for
// the same reason — without it `finalPrimary` falls back to the TechLead's own unverified
// `cumulative`. ADD-only, so a skipped or failing step leaves the run byte-neutral.
// ===========================================================================
let learned_card = null;
// Two runs must never become a card, and neither is a failure. A run that shared its GPU measured
// contention, not the kernel. A run on a HELD-OUT kernel is the instrument for measuring whether the
// KB helps at all — distil it and the next A/B over that kernel reads back its own answer and looks
// spectacular. Defaults are permissive, so the CALLER is the one who has to declare a busy box.
const BOX_QUIET = String(A.box_quiet != null ? A.box_quiet : 'true') === 'true';
const HELD_OUT = String(A.held_out != null ? A.held_out : 'false') === 'true';
const kbGate = !BOX_QUIET ? 'the box was contended — the number measured neighbours, not the kernel'
  : HELD_OUT ? 'this kernel is in the held-out split and is the measuring instrument'
  : '';
if (kbGate) log(`[kb] not distilling: ${kbGate}.`);
// `validation.validation_status === 'accepted'` and not merely "a validation object exists": a
// `flagged` result means the director found a reason not to believe the number (patch install
// no-op, correctness fail, contended box), and curating from it teaches the next run a lesson this
// run did not earn. Reported in review of #411.
const kbAccepted = String(effectiveValidationStatus || '').toLowerCase() === 'accepted';
if (!kbGate && UPDATE_EXPERIENCE_ON && kbAccepted && !knownEmptyDeliverable && !(deliverableEmpty && BUDGET > 0) && Number.isFinite(finalPrimary) && finalPrimary > 1.0) {
  try {
    learned_card = await agentT(
      roleAgent('update_experience', 'Validate',
        'Curate one distilled learned card from this lane\'s verified win (ADD-only, measured evidence, ' +
        'ratios not wall-clock; record the pitfalls hit; total-then-per-direction for a stacked win).', {
          SCOPE: MEGA ? 'mega' : 'lane', LEARNED_DIR, SKILL_DIR: WORKFLOW_DIR, EVAL_DIR,
          ...(MEGA ? { LADDER: megaLadder, BOARD: `${EVAL_DIR}/board.md` } : {}),
          PERF_KNOWLEDGE_DIR: KERNEL_KNOWLEDGE_DIR,
          CURATION_ISOLATE: GPU_FAMILY.isolate ? 'true' : 'false',
          REQUIRED_PLATFORMS: GPU_FAMILY.isolate ? [GFX] : [],
          WINNER: {
            kernel: KERNEL_NAME, language: TARGET_LANGUAGE, mode: MODE, gfx: GFX,
            device_target: DEVICE_TARGET, physical_cu_count: PHYSICAL_CU_COUNT,
            kernel_class: (analysis && analysis.kernel_type) || '',
            speedup: finalPrimary, validation_status: validation ? validation.validation_status : '',
            bottleneck: profileSummary ? profileSummary.bottleneck : '',
          },
          // `rounds[]` (per-round directions + per-candidate claimed/verified/status + running
          // `cumulative`) is what makes the card's `stack:` attribution and `pitfall:` lines derivable.
          HISTORY: history,
          // What this run's plan cited and what the verifier then measured. CONTEXT ONLY — the
          // counters are applied by `kb.py drain` from the ledger filed below, never by this agent.
          // The comment that used to sit here said the curator merges them, which stopped being
          // true when that arithmetic moved into code.
          CITATIONS: citations,
          PROFILE: profileSummary,
          REPORT_PATH: report && report.report_path ? report.report_path : `${EVAL_DIR}/tech_lead_report.md`,
        }),
      { phase: 'Validate', label: 'update_experience', schema: UPDATE_EXPERIENCE_SCHEMA });
    if (learned_card && learned_card.card_path) {
      log(`[kb] learned card ${learned_card.action || 'written'}: ${learned_card.card_path}`);
    }
  } catch (e) {
    log(`[kb] update_experience skipped: ${e && e.message ? e.message : e}`);
  }
}

// FILE THE CITATION LEDGER — OUTSIDE the curation gate, and deliberately so.
// This is the loss half of the loop. It first shipped INSIDE the `finalPrimary > 1.0` branch above,
// which is the exact bias it exists to remove: the runs that produce losses are the ones that did
// not beat the baseline, were flagged, or ran on a contended box, and every one of them was
// filtered out before it could file anything. Selecting successful runs into the feedback data is
// worse than no feedback, because the resulting counters look earned. Reported in review of #411.
// Curation (writing a NEW card) still requires a verified win — a run with nothing to teach must
// not teach — but the ledger of what the cards ALREADY in the tree did is owed for every run.
// `held_out` is the one exception: that split is the measuring instrument, so it neither writes
// cards nor votes on them.
// A workflow script has no filesystem, hence the one-line agent; the JSON is assembled by
// `kb.py cite` rather than by the agent, because a proposal hand-written by a model is one more
// place for the schema to drift.
if (citations.length && !HELD_OUT) {
  try {
    await agentT(
      `Run EXACTLY this command and nothing else. Do NOT edit any file.
\`\`\`bash
cat <<'CITEJSON' | python3 ${WORKFLOW_DIR}/scripts/kb.py --kb-dir ${LEARNED_DIR} cite \\
--run-id ${JSON.stringify(KERNEL_NAME)} \\
--kernel ${JSON.stringify(KERNEL_NAME)} --citations -
${JSON.stringify(citations)}
CITEJSON
\`\`\`
Return {"filed": <the "citations" number the command printed, or 0>}.`,
      { phase: 'Validate', label: 'kb:cite', effort: 'low',
        schema: { type: 'object', properties: { filed: { type: 'number' } },
                  required: ['filed'], additionalProperties: true } });
    log(`[kb] citation ledger filed: ${citations.length} row(s) for the next drain`);
  } catch (e) {
    log(`[kb] citation ledger NOT filed: ${e && e.message ? e.message : e}`);
  }
}

// ===========================================================================
// Write this run's outcome back — the producer half of the loop. One call files all three: the
// kb_artifacts/ tree (which the remote payload is derived FROM, and which a curation pass edits),
// the on-disk store the read addresses by key, and the service when credentialed.
// The script applies its own gate and never fails the run; the `finalPrimary > 1.0`
// pre-check just avoids spending an agent on a run that cannot pass the gate anyway.
// ===========================================================================
let kb_written = null;
const kbWriteAllowed = MEGA || (kbAccepted && !knownEmptyDeliverable);
if (KB_WRITE_OK && kbWriteAllowed && GFX && Number.isFinite(finalPrimary) && finalPrimary > 1.0) {
  const kernelClass = (analysis && analysis.kernel_type) || 'unknown';
  const finalPatch = report ? report.final_patch : `${EVAL_DIR}/final_patch.diff`;
  const reportPath = report && report.report_path ? report.report_path : `${EVAL_DIR}/tech_lead_report.md`;
  // What the store cannot infer from a diff but needs to curate this entry later. `direction` is the
  // IDEA, and only a warm start supplies a real one: a round title is free-form per run, so kebabbing
  // it would mint a unique label every time and group nothing. Unlabeled is honest — resolve treats
  // such an entry as its own direction, and a curation pass assigns the shared label later.
  const winnerDirection = MEGA ? megaDirection(megaDelivered.fast && megaDelivered.fast.n)
    : kebab(warm_start.direction || '');
  const metricKind = HAS_WORKLOAD ? 'time_weighted' : 'geomean';
  // Commas separate the list, so a case name may not contain one.
  const caseNames = (bestPerCase || []).map(c => c && String(c.name || '').replace(/,/g, ';'))
    .filter(Boolean).join(',');
  // write-remote runs the directory write first and files the same entry in the store, so the two
  // planes cannot drift; its extra `remote` field rides along under the schema's open object.
  // `--plane both` extends that ordering one hop further: directory tree, then local store, then the
  // service. Unlike the read there is no branch on credentials here, because `_open_plane` already
  // makes the right call — a `both` without them degrades to the local planes and reports
  // `remote_unavailable` rather than failing, which is the behaviour we would have written by hand.
  const remoteWriteOn = KB_REMOTE !== 'off' && !!KB_STORE_DIR;
  const writeCmd = remoteWriteOn
    ? `write-remote --plane both --store ${JSON.stringify(KB_STORE_DIR)}${KB_VERSION_FLAG}`
    : KB_MODE === 'store'
      ? `write-remote --plane local --store ${JSON.stringify(KB_STORE_DIR)}${KB_VERSION_FLAG}`
      : 'write';
  const kbWrite = (finalPatch, finalPrimary, winnerDirection) => agentT(
    `You are the experience writer. Run EXACTLY this command (it applies its own gates and prints a ` +
    `single-line JSON) and return that JSON verbatim as StructuredOutput. If the command errors, return ` +
    `{"written": false, "reason": "io_error"}` +
    (remoteWriteOn
      ? ` — do NOT retry it and do NOT adjust its arguments. It may reach the shared KB Store service, ` +
        `and every write that service accepts is PERMANENT (it exposes no delete), so a second attempt ` +
        `creates a second permanent record instead of fixing the first.`
      : `.`) + `
\`\`\`bash
${remoteWriteOn ? KB_ENV_PRELUDE + '\n' : ''}python3 ${JSON.stringify(EXPERIENCE_STORE)} ${writeCmd} --root ${JSON.stringify(KB_ARTIFACTS_DIR)} \\
  --kernel-name ${JSON.stringify(KERNEL_NAME)} --language ${JSON.stringify(TARGET_LANGUAGE)} \\
  --gfx ${GFX} --kernel-class ${JSON.stringify(kernelClass)} \\
  --speedup ${finalPrimary} --baseline-wall-ms ${BASELINE_GEOMEAN_MS} \\
  --patch ${JSON.stringify(finalPatch)} --eval-dir ${JSON.stringify(EVAL_DIR)} \\
  --report ${JSON.stringify(reportPath)} --metric-kind ${metricKind} \\
  --direction ${JSON.stringify(winnerDirection)} --case-names ${JSON.stringify(caseNames)}\
${OP_SPEC.dtype ? ` \\\n  --precision ${JSON.stringify(String(OP_SPEC.dtype))}` : ''}\
${warm_start.exp_dir ? ` \\\n  --parent ${JSON.stringify(warm_start.exp_dir)}` : ''}
\`\`\``,
    { phase: 'Validate', label: 'kb:write', schema: WARMSTART_WRITE_SCHEMA });
  kb_written = await kbWrite(finalPatch, finalPrimary, winnerDirection);
  const fz = MEGA && megaDelivered.fused;   // mode=mega: the most fused version that beats the baseline, its own entry
  if (fz && fz.score > 1.0) {
    log(`[kb] fused entry: ${JSON.stringify(await kbWrite(fz.patch, fz.score, megaDirection(fz.n)))}`);
  }
  const remoteWrite = (kb_written && kb_written.remote) || null;
  if (remoteWrite) {
    log(remoteWrite.written
      // `replaced` distinguishes the two write outcomes the store has: a NEW patch appends a session
      // under the same key, the SAME patch remeasured lands back on its own content-addressed one.
      ? `[kb] plane=store ${remoteWrite.replaced ? 'updated' : 'appended'} ` +
        `${remoteWrite.canonical_id}/${remoteWrite.session_id}${remoteWrite.champion ? ' (champion)' : ''}`
      : `[kb] plane=store not written: ${remoteWrite.reason || 'unknown'}`);
  }
  log(kb_written && kb_written.written
    ? `[kb] experience written: ${kb_written.slug} (speedup ${finalPrimary.toFixed(2)}, direction ` +
      `${winnerDirection || 'unlabeled'})`
    : kb_written && kb_written.reason === 'duplicate_impl'
      // Not a failure — the expected outcome of adopting a warm start and not beating it.
      ? `[kb] experience already known — counted as reproduction #${kb_written.reproductions || '?'} of ` +
        `${kb_written.reproduced || kb_written.dir}`
      : `[kb] experience not written: ${kb_written ? kb_written.reason : 'writer returned nothing'}`);
}

// finalPrimary is the total vs the pristine baseline; when a warm-start patch was adopted, split out
// the delta ABOVE it so a KB-derived gain is never reported as this run's own work.
//
// With no round committed after the adopt, the workspace still holds exactly the adopted code, and
// the two numbers are two measurements of the SAME thing taken at different times — the ratio is
// bench noise (~2% on this box; `_gemm_a16_w16_kernel` reported 0.98 and read as a regression).
// Report 1.0 and say why, rather than dressing the noise up as a delta.
const noRoundsAfterAdopt = !!(warm_start.adopted && roundsCommitted === 0);
const incrementalSpeedup = warm_start.adopted && warm_start.adopted_speedup
  ? (noRoundsAfterAdopt ? 1.0
     : Number.isFinite(finalPrimary) ? finalPrimary / warm_start.adopted_speedup : null)
  : finalPrimary;

return {
  ...(EVO ? { evolution: EVO.result() } : EVO_FALLBACK ? { evolution: EVO_FALLBACK } : {}),
  mode: MODE,
  // `instance` = this lane's eval dir: a stable identity so the parser dedupes a timeline reached
  // twice (parent-merge + glob) without collapsing two distinct lanes that share a shape.
  llm_timeline: LLM_STATS ? { ...LLM_TL, instance: EVAL_DIR } : undefined,
  target_language: MODE === 'author' ? TARGET_LANGUAGE : undefined,
  authored: MODE === 'author' ? true : undefined,
  eval_dir: EVAL_DIR,
  kernel_name: KERNEL_NAME,
  workload_aligned: HAS_WORKLOAD,
  final_speedup: finalPrimary,                 // PRIMARY metric (weighted when workload-aligned)
  final_weighted: finalWeighted,
  final_geomean: finalGeomean,
  final_arithmetic: validation ? validation.director_verified_speedup_arithmetic : null,
  tech_lead_reported_geomean: report ? report.final_speedup_geomean : cumulative,
  validation_status: effectiveValidationStatus,
  ...((bankedNothingWithVerified || statePersistFailed) ? { raw_validation_status: rawValidationStatus } : {}),
  ...(statePersist ? { state_persist: statePersist } : {}),
  ...(bestUnbanked ? { best_unbanked_candidate: bestUnbanked } : {}),
  ...(bestWaveCandidate ? { best_wave_candidate: bestWaveCandidate } : {}),
  ...(belowFloorDiagnostic ? { below_floor_diagnostic_candidate: belowFloorDiagnostic } : {}),
  ...(waveLocalEmptyDelta && knownEmptyDeliverable ? { wave_local_empty_delta: true } : {}),
  ...(measuredDiffEvidence != null
    ? { final_patch_diff_evidence: { status: measuredDiffEvidence.hasMaterial ? 'material' : 'empty',
        bytes: measuredDiffEvidence.bytes, source: measuredDiffEvidence.source } }
    : (knownEmptyDeliverable || bestUnbanked || bestWaveCandidate)
      ? { final_patch_diff_evidence: { status: 'unreported', inferred_empty: deliverableEmpty,
          ...(waveLocalEmptyDelta ? { wave_local_empty_delta: true } : {}) } }
      : {}),
  // What KIND of number `final_speedup` is, so bake-off ranking and campaign summaries don't read a
  // host_bound/unprimed float as a clean device-time win. 'not_applicable' = this lane's own baseline
  // ratio, no frozen-oracle receipt behind it.
  timing_basis: validation ? validation.timing_basis || 'unknown' : 'unknown',
  // UT-module multi-GPU tasks only (UT_MR; any other return has none of these keys): the per-rank
  // timing receipt (A01) and, when the director's was missing or incomplete, why ('' when complete).
  ...(UT_MR ? { gpus_per_job: RANKS, timing_receipt: TIMING_RECEIPT, timing_receipt_gap: RECEIPT_GAP } : {}),
  rounds: report ? report.rounds : round,
  budget_used: dispatched,
  budget_total: BUDGET,
  report_path: report ? report.report_path : `${EVAL_DIR}/tech_lead_report.md`,
  final_patch: knownEmptyDeliverable ? '' : rawFinalPatch,
  ...(knownEmptyDeliverable ? { diagnostic_final_patch: rawFinalPatch } : {}),
  // mode=mega: whether code installed a version that held at the final re-measure, and the most fused one beside it.
  ...(MEGA ? { mega_deliverable: !!finalWinner,
    ...(megaDelivered.fused ? { final_fused_patch: megaDelivered.fused.patch } : {}) } : {}),
  // null when the step was off, or the run earned nothing worth a card.
  // Which condition actually ended the loop. RECORDED, not inferred: on the previous campaign this
  // existed only in the driver's return value, which the caller sees after ALL its kernels finish —
  // so a parent-process death erased it for every kernel already done, and the realised window had
  // to be reconstructed from queue timestamps. It is the whole point of an enforced window that you
  // can tell a run that used its budget from one that gave up.
  stopped_by: deadlineHit ? 'deadline'
    : (ROUTING_ON && __routeKilled) ? 'route_output_cap'
    : (STATE_DIR && unresolvedStateWriter) ? 'state_persist_failed'
    : (dispatched >= BUDGET) ? 'budget'
    : (noImprove >= MAX_NO_IMPROVE) ? 'no_improve'
    : (plannerStopReason || 'tech_lead_stop'),
  deadline_hit: deadlineHit,
  // Eikos shadow pilot: one record per reached decision point, plus why the loop ended. Absent when OFF.
  eikos_shadow: EIKOS_SHADOW_ON ? {
    decision: 'round_continue', carrier_model: EIKOS_CARRIER_MODEL, carrier_timeout_ms: EIKOS_CARRIER_TIMEOUT_MS,
    controls_branch: false, records: EIKOS_SHADOW_LOG,
    loop_end_reason: deadlineHit ? 'deadline' : (dispatched >= BUDGET) ? 'budget'
      : (noImprove >= MAX_NO_IMPROVE) ? 'no_improve' : 'tech_lead_stop',
  } : undefined,
  // Expt-3 cost ladder: lanes, thresholds, every decision/dispatch/failure. Absent when routing is OFF.
  routing: ROUTING_ON ? __routeReport() : undefined,
  forced_replans: forcedReplans,
  // What the plan cited and whether it carried its round. Returned ALWAYS, including when nothing was
  // cited (an empty array is the finding: the KB was read and nothing in it was worth acting on).
  learned_citations: citations,
  // Rounds where the planner overran the KB budget. A KB that binds every round is one that has taken
  // over planning, which is the regression this budget exists to catch.
  kb_cap_bound_rounds: kbCapBound,
  // The monoculture canary, and it costs no GPU time: how many DISTINCT (specialty, focus_files)
  // directions this run explored vs how many it issued. A KB that helps raises the verified speedup;
  // a KB that cages lowers this without raising that. Reported on KB-less runs too — those are the
  // baseline it has to be read against.
  direction_entropy: (() => {
    const seen = new Set(); let n = 0;
    for (const r of history.rounds) for (const d of (r.directions || [])) {
      n++; seen.add(`${d.specialty}|${(d.focus_files || []).slice().sort().join(',')}`);
    }
    return n ? { distinct: seen.size, issued: n, ratio: +(seen.size / n).toFixed(3) } : null;
  })(),
  learned_card: learned_card && learned_card.card_path
    ? { action: learned_card.action || '', card_path: learned_card.card_path, key: learned_card.key || '' }
    : null,
  // Warm-start (local experience KB) outcome. adopted=false + read_reason on a cold start.
  warm_start: {
    adopted: warm_start.adopted,
    read_reason: warm_start.read_reason,
    slug: warm_start.slug || '',
    // How the store was reached and what it filtered out: tells a genuine cold start from a
    // name/language mismatch that only looks like an empty KB.
    match_tier: warm_start.match_tier || '',
    filtered: warm_start.filtered || null,
    adopted_speedup: warm_start.adopted ? warm_start.adopted_speedup : null,
    total_speedup: Number.isFinite(finalPrimary) ? finalPrimary : null,
    incremental_speedup: incrementalSpeedup,
    // true = the run adopted a stored patch and never improved on it; incremental is 1.0 by
    // definition, not by measurement.
    no_rounds_after_adopt: noRoundsAfterAdopt,
    rounds_committed: roundsCommitted,
    incremental_improved: !!(warm_start.adopted && Number.isFinite(incrementalSpeedup) && incrementalSpeedup > 1 + MIN_IMPROVE),
    returned_after_read_kb: !!warm_start.returned_after_read_kb,
    candidates: warm_start.candidates,
  },
  kb_written: kb_written && kb_written.written ? { slug: kb_written.slug, dir: kb_written.dir } : null,
};

function createEvolution() {
  let sourcePaths = A.evolution_source_paths == null ? [] : A.evolution_source_paths;
  if (A.kernel_lane_script) throw new Error('optimizer=evo cannot override kernel_lane_script');
  if (!['optimize', 'author'].includes(String(A.mode || 'optimize').trim().toLowerCase() || 'optimize')) {
    throw new Error('optimizer=evo currently supports optimize and author lanes, not bakeoff');
  }
  function validateSourcePaths(paths) {
    if (!Array.isArray(paths) || paths.length > 256 ||
      new Set(paths).size !== paths.length ||
      paths.some(sourcePath => typeof sourcePath !== 'string' || !sourcePath ||
        sourcePath.length > 1024 || sourcePath.includes('\\') || sourcePath.startsWith('/') ||
        sourcePath.split('/').some(part => !part || part === '.' || part === '..' || part.toLowerCase() === '.git') ||
        /[^\x20-\x7e]/.test(sourcePath) || paths.some(other => sourcePath.startsWith(other + '/')))) {
      throw new Error('EVO analyzed/supplemental evolution_source_paths must list safe relative source files, not directories');
    }
    return paths;
  }
  const helper = `${WORKFLOW_DIR}/../evo/archive.py`;
  const errors = [];
  let archive = '';
  const quote = value => "'" + String(value).replace(/'/g, "'\"'\"'") + "'";
  const command = (operation, values) => ['python3', helper, operation, '--archive', archive, ...values]
    .map(quote).join(' ');

  async function run(operation, values, prelude = '') {
    const result = await agentT(
      'Execute the following deterministic archive command with Bash exactly as supplied. ' +
      'Do not edit source, repair failures, rerun a successful command, or invent output. ' +
      'This operation is source bookkeeping, not correctness or performance verification. ' +
      'Return its actual exit_code and the complete stdout as a string; put diagnostics in stderr.\n' +
      '```bash\nset -euo pipefail\n' + prelude + command(operation, values) + '\n```',
      { phase: 'Optimize', label: `evo:${operation}`,
        schema: obj({ exit_code: { type: 'number' }, stdout: { type: 'string' }, stderr: { type: 'string' } },
          ['exit_code', 'stdout']) });
    if (!result || result.exit_code !== 0 || typeof result.stdout !== 'string') {
      let diagnostic = result ? result.stderr || 'command failed' : 'no return';
      if (result && typeof result.stdout === 'string') {
        let receipt;
        try { receipt = JSON.parse(result.stdout); } catch {}
        if (receipt && receipt.ok === false && receipt.error &&
            typeof receipt.error.code === 'string' && typeof receipt.error.message === 'string') {
          diagnostic = `${receipt.error.code}: ${receipt.error.message}`;
        }
      }
      throw new Error(`EVO ${operation} did not complete: ${diagnostic}`);
    }
    let receipt;
    try { receipt = JSON.parse(result.stdout); } catch { receipt = null; }
    if (!receipt || typeof receipt !== 'object' || Array.isArray(receipt) ||
        receipt.ok !== true || receipt.command !== operation || receipt.archive !== archive) {
      throw new Error(`EVO ${operation} returned an invalid receipt`);
    }
    return receipt;
  }

  // Returns the init receipt, or null when EVO cannot start (unusable source list or a failed/invalid
  // init receipt). The caller then runs the ordinary lane; the reason is kept in result().errors.
  async function initialize() {
    try {
      const editable = analysis && analysis.modifiable_files != null ? analysis.modifiable_files : [];
      validateSourcePaths(editable);
      validateSourcePaths(sourcePaths);
      sourcePaths = validateSourcePaths([...new Set([...editable, ...sourcePaths])].sort());
      if (!sourcePaths.length) {
        throw new Error('optimizer=evo requires source files from Analyze modifiable_files or evolution_source_paths');
      }
      archive = `${String(EVAL_DIR).replace(/\/+$/, '')}/evolution_archive`;
      return await run('init', ['--canonical', CANONICAL,
        ...sourcePaths.flatMap(sourcePath => ['--source-path', sourcePath])]);
    } catch (error) {
      const message = String(error && error.message || error);
      errors.push({ operation: 'init', message, fallback: 'ordinary_lane' });
      log(`EVO could not start; continuing as the ordinary lane: ${message}`);
      return null;
    }
  }

  function plannerInput() {
    return { archive, query_command: command('query', []), source_paths: sourcePaths };
  }

  async function prepare(direction) {
    const workspace = `${direction.out_dir}/workspace`;
    const prelude = `mkdir -p ${quote(direction.out_dir)}\n` +
      ['bash', `${WORKFLOW_DIR}/scripts/materialize_workspace.sh`, '--src', CANONICAL,
        '--dst', workspace, '--shared-root', `${EVAL_DIR}/_shared`, '--link-aiter'].map(quote).join(' ') +
        ` > ${quote(`${direction.out_dir}/materialize.json`)}\n`;
    const donorIds = direction.donor_ids == null ? [] : direction.donor_ids;
    if (!Array.isArray(donorIds) || donorIds.some(donorId => typeof donorId !== 'string')) {
      throw new Error('donor_ids must be a list of archive entry IDs');
    }
    if (direction.parent_id != null && typeof direction.parent_id !== 'string') {
      throw new Error('parent_id must be an archive entry ID');
    }
    const parentId = direction.parent_id || 'INCUMBENT';
    const prepared = await run('prepare', ['--workspace', workspace, '--canonical', CANONICAL,
      '--initialize-index', '--parent', parentId,
      ...donorIds.flatMap(donorId => ['--donor', donorId])], prelude);
    if (!prepared.receipt || prepared.receipt.workspace !== workspace ||
        !/^[a-f0-9]{64}$/.test(prepared.receipt.materialized_canonical_source_id) ||
        prepared.receipt.requested_parent_id !== parentId || !Array.isArray(prepared.receipt.donors) ||
        JSON.stringify(prepared.receipt.donors.map(donor => donor.id)) !== JSON.stringify(donorIds)) {
      throw new Error('prepare receipt does not match the selected workspace, parent and donors');
    }
    return prepared;
  }

  function engineerInput(direction) {
    return { ...plannerInput(), parent_id: direction.parent_id || 'INCUMBENT',
      donor_ids: direction.donor_ids || [], prepared: direction.evo_prepared };
  }

  async function recordBatch(clean) {
    const reports = clean.map(result => ({
      id: `r${round}_d${result.d.idx}`,
      parent_id: result.d.parent_id || 'INCUMBENT', donor_ids: result.d.donor_ids || [],
      title: result.d.title, workspace: `${result.d.out_dir}/workspace`,
      patch: result.patch || `${result.d.out_dir}/best_patch.diff`, engineer: result.eng, verifier: result.ver,
    }));
    try {
      const reportJson = JSON.stringify(reports);
      const receipt = await run('record-batch', ['--canonical', CANONICAL, '--report-json', reportJson,
        '--report-sha256', sha256Hex(reportJson)]);
      if (receipt.has_failures) errors.push({ round, operation: 'record-batch', results: receipt.results });
      return receipt;
    } catch (error) {
      const message = String(error && error.message || error);
      errors.push({ round, operation: 'record-batch', message });
      log(message);
      return null;
    }
  }

  async function checkPatch(direction, patch) {
    try {
      const receipt = await run('check-patch', ['--canonical', CANONICAL, '--patch', patch]);
      if (typeof receipt.patch_object_path !== 'string' || !/^[a-f0-9]{64}$/.test(receipt.patch_sha256) ||
          receipt.patch_object_path !== `${archive}/objects/${receipt.patch_sha256}`) {
        throw new Error('check-patch did not return a bound immutable patch');
      }
      return receipt;
    } catch (error) {
      const message = String(error && error.message || error);
      errors.push({ round, operation: 'check-patch', id: direction.id, message });
      log(message);
      return null;
    }
  }

  return { initialize, plannerInput, prepare, engineerInput, recordBatch, checkPatch, run,
    result: () => ({ archive, errors }) };
}

// SHA-256 of a string's UTF-8 bytes (FIPS 180-4). The workflow sandbox has no crypto module; record-batch
// passes this digest so archive.py can refuse report JSON that changed while an agent retyped the command.
function sha256Hex(text) {
  const bytes = [];
  for (const character of unescape(encodeURIComponent(text))) bytes.push(character.charCodeAt(0));
  const K = [];
  for (let candidate = 2, found = 0; found < 64; candidate++) {
    let prime = true;
    for (let divisor = 2; divisor * divisor <= candidate; divisor++) if (candidate % divisor === 0) { prime = false; break; }
    if (prime) { K.push((Math.cbrt(candidate) % 1) * 2 ** 32 >>> 0); found++; }
  }
  const H = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
  const bitLength = bytes.length * 8;
  bytes.push(0x80);
  while (bytes.length % 64 !== 56) bytes.push(0);
  for (let shift = 56; shift >= 0; shift -= 8) bytes.push(Math.floor(bitLength / 2 ** shift) & 0xff);
  const rotate = (value, count) => (value >>> count) | (value << (32 - count));
  const W = new Array(64);
  for (let offset = 0; offset < bytes.length; offset += 64) {
    for (let i = 0; i < 16; i++) {
      W[i] = (bytes[offset + 4 * i] << 24) | (bytes[offset + 4 * i + 1] << 16) |
        (bytes[offset + 4 * i + 2] << 8) | bytes[offset + 4 * i + 3];
    }
    for (let i = 16; i < 64; i++) {
      const s0 = rotate(W[i - 15], 7) ^ rotate(W[i - 15], 18) ^ (W[i - 15] >>> 3);
      const s1 = rotate(W[i - 2], 17) ^ rotate(W[i - 2], 19) ^ (W[i - 2] >>> 10);
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) | 0;
    }
    let [a, b, c, d, e, f, g, h] = H;
    for (let i = 0; i < 64; i++) {
      const t1 = (h + (rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + W[i]) | 0;
      const t2 = ((rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
    }
    [a, b, c, d, e, f, g, h].forEach((value, index) => { H[index] = (H[index] + value) | 0; });
  }
  return H.map(value => (value >>> 0).toString(16).padStart(8, '0')).join('');
}
