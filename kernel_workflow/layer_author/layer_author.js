export const meta = {
  name: 'mk-layer-author',
  description: 'scratch-to-monokernel for ONE decoder layer kind of a served vLLM/SGLang model (route=direct only): optional layer UT (kernel-ut, cold verdict) -> Contract (float64 references, probe points, derived bound, calibrated layer tol) -> Direct (one persistent FlyDSL kernel per layer call, direct gate incl. probe) -> Optimize (unchanged kernel_lane + walkback on the original frozen task) -> Handback. Every stage ends with judge/cold_verify.py (fresh process, locked inputs); only verdict files decide.',
  whenToUse: 'Pass args.workflow_dir (= this file\'s dir, kernel_workflow/layer_author), args.gpu_ids (one TP group), and args.task_dir (a frozen layer task with verdict/ut.json ok) or args.freeze_spec (scratch). Optional: eval_dir, start_from, stop_after (ut|contract|direct|optimize|handback), budget, optimize_walkback, candidate_floor, progress_delta, deep_cost, direct_minutes, direct_fixes, direct_speed_refines, direct_speed_target, direct_speed_minutes, ut_attempts, contract_attempts, fit_params, framework_src, physical_cu_count, prune_cache, exp_root, task, nested, agent_timeout_ms, agent_retries, agent_stall_ms, gate_lock_retries, gate_run_timeout_s, llm_stats, expected_gfx, run_tag, exec_prefix (e.g. a docker-exec wrapper: prepended to every command), legacy_fields (DEPRECATED: prepare_direct --legacy-fields, a task frozen before its hooks declared mk_fields), exec_mode (auto|native|runner: how tools/mk_exec.py is spawned; runner = LLM agent whose answer counts only with the wrapper receipt digest), exec_dir (receipt root, default <eval_dir>/mk/.exec), run_nonce (driver-unique session prefix). nested=true (kernel_workflow.js mode=layer): no Optimize (budget 0), never nests a workflow.',
  phases: [
    { title: 'Load', detail: 'selfcheck both judges; resolve task / freeze spec, TP group, start state from verdict files' },
    { title: 'UT', detail: 'freeze_spec only: agent on kernel-ut SKILL §5 -> mkut.py lock/verify ut' },
    { title: 'Contract', detail: 'architect PHASE=contract -> cold_verify lock/verify contract (check-refs + calibrate + finish)' },
    { title: 'Direct', detail: 'prepare_direct -> fusion_engineer PHASE=direct (fix rounds, speed rounds) -> cold_verify direct' },
    { title: 'Optimize', detail: 'optimize_task -> kernel_lane.js (v4.3.0, unchanged) -> cold_verify optimize (walkback)' },
    { title: 'Handback', detail: 'pack_handback -> cold_verify final' },
    { title: 'Report', detail: 'final_report.md + return object from verdict files only' },
  ],
};

// ---- args ---------------------------------------------------------------------------------------------------------
const A = args || {};
const given = (v) => v != null && v !== '' && !(Array.isArray(v) && !v.length);
const REFUSED = ['route', 'direct_fallback', 'stage_ids', 'stage_budget', 'stage_refines', 'stage_parallel',
  'fuse_gate_fixes', 'probe_steps', 'probe_repeats', 'mode', 'freeze', 'contract_opt_in', 'smoke_incremental',
  'contract_smoke_grace', 'budget_hint', 'budget_refuse', 'contract_guard_wait_ms', 'contract_doctor', 't0fix_profile',
  'reuse_refs', 'fresh_contract', 'direct_resume', 'kernel_path'];
const bad = REFUSED.filter((k) => given(A[k]));
if (bad.length) {
  throw new Error(`layer_author: args.${bad.join(', args.')} not supported (route=direct only; probe settings are ` +
    'judge constants; defenses replaced by cold verify; resume = verdict files)');
}
const req = (k) => { if (!given(A[k])) throw new Error(`layer_author: args.${k} is required`); return String(A[k]); };
const dirOf = (p) => String(p).replace(/\/+$/, '').replace(/\/[^/]*$/, '');
const flag = (v, d) => (v == null || v === '' ? d : !['false', '0', 'no', 'off'].includes(String(v).trim().toLowerCase()));
function intArg(v, d, lo) {
  if (!given(v)) return d;
  const n = Number(v);
  if (!Number.isInteger(n) || n < lo) throw new Error(`layer_author: integer >= ${lo} expected, got '${v}'`);
  return n;
}
function numArg(v, d) {
  if (!given(v)) return d;
  const n = Number(v);
  if (!Number.isFinite(n)) throw new Error(`layer_author: number expected, got '${v}'`);
  return n;
}
const STAGES = ['ut', 'contract', 'direct', 'optimize', 'handback'];
function oneOf(v, list, d) {
  if (!given(v)) return d;
  const s = String(v).trim().toLowerCase();
  if (!list.includes(s)) throw new Error(`layer_author: '${v}' not one of ${list.join('|')}`);
  return s;
}
const LA = req('workflow_dir').replace(/\/+$/, '');
const KWF = dirOf(LA);
const GEAK = dirOf(KWF);
const KUT = `${GEAK}/e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut`;
const NESTED = flag(A.nested, false);
if (NESTED && given(A.budget) && intArg(A.budget, 0, 0) > 0) {
  throw new Error('layer_author: nested=true runs no Optimize (budget must be 0): run layer_author.js at top level ' +
    'with start_from=optimize');
}
const STOP_AFTER = oneOf(A.stop_after, STAGES, NESTED ? 'direct' : 'handback');
if (NESTED && STAGES.indexOf(STOP_AFTER) > 2) throw new Error('layer_author: nested=true allows stop_after <= direct');
const BUDGET = NESTED ? 0 : intArg(A.budget, 8, 0);
const OPT_WALKBACK = intArg(A.optimize_walkback, 4, 1);
const CANDIDATE_FLOOR = numArg(A.candidate_floor, 0.5);
const PROGRESS_DELTA = numArg(A.progress_delta, -0.02);
const DEEP_COST = intArg(A.deep_cost, 2, 0);
const DIRECT_MINUTES = intArg(A.direct_minutes, 120, 1);
const DIRECT_FIXES = intArg(A.direct_fixes, 2, 0);
const SPEED_REFINES = intArg(A.direct_speed_refines, 3, 0);
const SPEED_TARGET = numArg(A.direct_speed_target, 1.0);
if (!(SPEED_TARGET > 0)) throw new Error('layer_author: direct_speed_target must be > 0');
const SPEED_MINUTES = intArg(A.direct_speed_minutes, 60, 1);
const UT_ATTEMPTS = intArg(A.ut_attempts, 2, 1);
const CONTRACT_ATTEMPTS = intArg(A.contract_attempts, 2, 1);
const FIT_PARAMS = oneOf(A.fit_params, ['auto', 'all', 'off'], 'auto');
const AGENT_TIMEOUT_MS = intArg(A.agent_timeout_ms, 14400000, 0);
const AGENT_RETRIES = intArg(A.agent_retries, 3, 1);
const AGENT_STALL_MS = intArg(A.agent_stall_ms, 600000, 0);
const GATE_LOCK_RETRIES = intArg(A.gate_lock_retries, 2, 0);
// gpu_lock.sh group: kills the leased command after GEAK_GPU_RUN_TIMEOUT (its default 900 s would cut every gate);
// the exec of a GPU command (run(): lim) waits for the lease (GEAK_GPU_POOL_WAIT default 1200 s) + the run + a margin
const GATE_RUN_S = intArg(A.gate_run_timeout_s, 21600, 60);
const LLM_STATS = flag(A.llm_stats, true);
const LEGACY_FIELDS = flag(A.legacy_fields, false);   // DEPRECATED shim (layer-direct references/op_templates.md 'Roles')
const RUN_TAG = given(A.run_tag) ? String(A.run_tag).replace(/[^A-Za-z0-9_.-]/g, '_') : '';
for (const [k, m] of [['direct_minutes', DIRECT_MINUTES], ['direct_speed_minutes', SPEED_MINUTES]]) {
  if (AGENT_TIMEOUT_MS > 0 && AGENT_TIMEOUT_MS < (m + 60) * 60000) {
    throw new Error(`layer_author: agent_timeout_ms ${AGENT_TIMEOUT_MS} < (${k} + 60) min: the guard would cut a turn`);
  }
}
if (!!given(A.task_dir) === !!given(A.freeze_spec)) throw new Error('layer_author: give exactly one of args.task_dir / args.freeze_spec');
const IDS = String(req('gpu_ids')).split(/[,+]/).map((s) => s.trim()).filter(Boolean);
if (!IDS.length || IDS.some((s) => !/^\d+$/.test(s)) || new Set(IDS).size !== IDS.length) {
  throw new Error(`layer_author: args.gpu_ids '${A.gpu_ids}' must be ONE TP group of distinct GPU ids ("0,1" or "0+1")`);
}
const GROUP = `group:${IDS.join(',')}`;
const EXEC = given(A.exec_prefix) ? `${String(A.exec_prefix).trim()} ` : '';
const START_FROM = given(A.start_from) ? oneOf(A.start_from, STAGES, null) : null;
if (START_FROM && STAGES.indexOf(START_FROM) > STAGES.indexOf(STOP_AFTER)) {
  throw new Error(`layer_author: start_from=${START_FROM} is after stop_after=${STOP_AFTER} (nothing would run)`);
}

const GPU_LOCK = `${KWF}/scripts/gpu_lock.sh`;
const CV = `python3 -B ${LA}/judge/cold_verify.py`;
const MKUT = `python3 -B ${KUT}/layer/mkut.py`;
const TOOLS = { contract: `${LA}/skills/layer-contract/tools`, direct: `${LA}/skills/layer-direct/tools`,
  optimize: `${LA}/skills/layer-optimize/tools` };
const slug = (s) => String(s || 'layer').replace(/[^A-Za-z0-9_.-]/g, '_');
const q = (s) => `'${String(s).replace(/'/g, `'\\''`)}'`;
const num = (v) => (v == null || v === '' || !Number.isFinite(Number(v)) ? null : Number(v));
const says = (v, w) => String(v == null ? '' : v).trim().toLowerCase().startsWith(w);

// ---- helpers --------------------------------------------------------------------------------------------------
const PROCESS_SAFETY = 'PROCESS SAFETY: never pkill / killall / pattern-matched kill; stop only processes you ' +
  'started, by the pid captured at launch. Long commands (> 9 min): `setsid nohup bash -c "<cmd>" > <out> 2>&1 ' +
  '< /dev/null & echo $! > <pidfile>`, then wait in bounded foreground loops (`timeout 540 bash -c \'until ! kill -0 ' +
  '$(cat <pidfile>) 2>/dev/null; do sleep 20; done\'`) until it exited; never return while a job of yours runs.\n\n';
const obj = (properties, required) => ({ type: 'object', properties, required: required || [], additionalProperties: true });
const RUN_SCHEMA = obj({ session: { type: 'string' }, id: { type: 'string' }, exit: { type: 'integer' },
  json: { type: ['object', 'null'] }, tail: { type: 'string' }, tail_sha: { type: 'string' }, digest: { type: 'string' } },
['session', 'id', 'exit', 'digest']);
const SESSION_SCHEMA = obj({ session: { type: 'string' }, digest: { type: 'string' } }, ['session', 'digest']);
const UT_SCHEMA = obj({ ok: { type: 'boolean' }, task_dir: { type: 'string' }, family: { type: 'string' },
  notes: { type: 'string' }, judge_bug: { type: 'string' } }, ['ok']);
const CONTRACT_SCHEMA = obj({ ok: { type: 'boolean' }, stages_json: { type: 'string' }, ref_stages: { type: 'string' },
  cu_plan: { type: 'object' }, widths_feasible: { type: 'array' }, cases_feasible: { type: 'array' },
  refusals: { type: 'array' }, probe_points: { type: 'integer' }, notes: { type: 'string' },
  judge_bug: { type: 'string' } }, ['ok']);
const FUSE_SCHEMA = obj({ fused: { type: 'boolean' }, milestone: { type: 'string' }, correctness: { type: 'string' },
  seed_commit: { type: 'string' }, speedup: { type: ['number', 'null'] }, launches_per_layer: { type: ['number', 'null'] },
  dry_gate: { type: 'string' }, notes: { type: 'string' }, judge_bug: { type: 'string' } }, ['fused', 'correctness']);
const judgeBugs = [];
const timeline = [];
const hung = [];   // labels whose turn hit the hung-agent guard: that agent may still be running (no cancel)
let agentsRun = 0;

async function agentT(p, o, timeoutMs) {
  const label = (o && o.label) || 'agent';
  const opts = AGENT_STALL_MS > 0 ? Object.assign({}, o, { stallMs: AGENT_STALL_MS }) : o;
  const limit = timeoutMs != null ? timeoutMs : AGENT_TIMEOUT_MS;
  for (let attempt = 1; attempt <= AGENT_RETRIES; attempt++) {
    agentsRun++;
    if (LLM_STATS) timeline.push({ label, attempt });
    try {
      if (typeof setTimeout !== 'function' || !(limit > 0)) return await agent(PROCESS_SAFETY + p, opts);
      let to;
      const guard = new Promise((resolve) => { to = setTimeout(() => {
        hung.push(label);
        log(`  [hung-agent guard] ${label} exceeded ${Math.round(limit / 60000)} min — resolving null`); resolve(null); }, limit); });
      return await Promise.race([agent(PROCESS_SAFETY + p, opts).then((r) => { clearTimeout(to); return r; },
        (e) => { clearTimeout(to); throw e; }), guard]);
    } catch (e) {   // tool / API fault only; a returned result is never retried
      log(`  [api-fault guard] ${label} attempt ${attempt}/${AGENT_RETRIES}: ${String(e && e.message || e).slice(0, 200)}`);
    }
  }
  return null;
}

function roleAgent(role, PHASE, intro, inputs) {
  return `You are the ${role}. PHASE=${PHASE}.\nFirst Read ${LA}/roles/${role}.md and follow it for PHASE=${PHASE} ` +
    `(it points you to ${LA}/skills/ and ${LA}/knowledge/). Do all filesystem / shell work yourself. ${intro}\n\n` +
    (EXEC ? `Run every python / GPU command through the prefix \`${EXEC.trim()}\` (the framework lives there).\n` : '') +
    '## Inputs\n```json\n' + JSON.stringify(inputs, null, 1) + '\n```\n' + (A.task ? `\nTASK: ${A.task}\n` : '') +
    '\nReturn ONLY the structured JSON the role file specifies.';
}

// ---- exec (MKRUN-1): every shell command runs once per id through tools/mk_exec.py, which signs a receipt
// (session, id, sha(cmd), exit, sha(canonical json), sha(tail)). Native child_process when the runtime has it; else an
// LLM runner whose answer counts only if the digest recomputed here matches (MKE2E T07 "supersede exit 5", T11 rerun).
const MKEXEC = `python3 -B ${LA}/tools/mk_exec.py`;
const EXEC_MODE = oneOf(A.exec_mode, ['auto', 'native', 'runner'], 'auto');
let NODE_CP = EXEC_MODE === 'runner' ? null : (() => {
  try { const cp = typeof require === 'function' ? require('child_process') : null; return cp && typeof cp.spawn === 'function' ? cp : null; } catch (e) { return null; }
})();
if (EXEC_MODE === 'native' && !NODE_CP) throw new Error('layer_author: exec_mode=native but this runtime has no child_process');
const EXEC_ROOT = (given(A.exec_dir) ? String(A.exec_dir) : `${given(A.eval_dir) ? A.eval_dir : given(A.task_dir) ?
  dirOf(dirOf(String(A.task_dir).replace(/\/+$/, ''))) : dirOf(A.freeze_spec)}`.replace(/\/+$/, '') + '/mk/.exec').replace(/\/+$/, '');
const EXEC_PRE = slug(given(A.run_nonce) ? A.run_nonce : (RUN_TAG || 'la')).slice(0, 60);
const execStats = { transport: NODE_CP ? 'native' : 'runner', runs: 0, rejected: 0 };
let SESSION = null, execSeq = 0;
// mkexec:begin (tests load this block and check it against python mk_exec.py / node crypto)
function sha256Hex(str) {
  const b = [];
  for (let i = 0; i < str.length; i++) {
    let c = str.charCodeAt(i);
    if (c >= 0xd800 && c < 0xdc00 && i + 1 < str.length) {
      const d = str.charCodeAt(i + 1);
      if (d >= 0xdc00 && d < 0xe000) { c = 0x10000 + ((c - 0xd800) << 10) + (d - 0xdc00); i++; }
    }
    if (c >= 0xd800 && c < 0xe000) c = 0xfffd;
    if (c < 0x80) b.push(c);
    else if (c < 0x800) b.push(0xc0 | c >> 6, 0x80 | c & 63);
    else if (c < 0x10000) b.push(0xe0 | c >> 12, 0x80 | c >> 6 & 63, 0x80 | c & 63);
    else b.push(0xf0 | c >> 18, 0x80 | c >> 12 & 63, 0x80 | c >> 6 & 63, 0x80 | c & 63);
  }
  const bits = b.length * 8;
  b.push(0x80); while (b.length % 64 !== 56) b.push(0);
  for (let i = 7; i >= 0; i--) b.push(Math.floor(bits / 2 ** (8 * i)) % 256);
  const H = [], K = [], w = [];
  for (let p = 2; K.length < 64; p++) {
    let pr = true; for (let d = 2; d * d <= p; d++) if (p % d === 0) { pr = false; break; }
    if (pr) { if (H.length < 8) H.push((Math.sqrt(p) % 1) * 2 ** 32 | 0); K.push((Math.cbrt(p) % 1) * 2 ** 32 | 0); }
  }
  const ror = (x, n) => x >>> n | x << (32 - n);
  for (let o = 0; o < b.length; o += 64) {
    for (let i = 0; i < 16; i++) w[i] = b[o + 4 * i] << 24 | b[o + 4 * i + 1] << 16 | b[o + 4 * i + 2] << 8 | b[o + 4 * i + 3];
    for (let i = 16; i < 64; i++) {
      const x = w[i - 15], y = w[i - 2];
      w[i] = w[i - 16] + (ror(x, 7) ^ ror(x, 18) ^ x >>> 3) + w[i - 7] + (ror(y, 17) ^ ror(y, 19) ^ y >>> 10) | 0;
    }
    const v = H.slice();
    for (let i = 0; i < 64; i++) {
      const [a, bb, c, d, e, f, g, h] = v;
      const t1 = h + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + (e & f ^ ~e & g) + K[i] + w[i] | 0;
      const t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + (a & bb ^ a & c ^ bb & c) | 0;
      v.splice(0, 8, t1 + t2 | 0, a, bb, c, d + t1 | 0, e, f, g);
    }
    for (let i = 0; i < 8; i++) H[i] = H[i] + v[i] | 0;
  }
  return H.map((x) => (x >>> 0).toString(16).padStart(8, '0')).join('');
}
function canon(v) {   // = mk_exec.canon: sorted keys, ECMAScript number / string text
  if (v === null || v === undefined) return 'null';
  if (typeof v === 'number') return Number.isFinite(v) ? JSON.stringify(v) : 'null';
  if (typeof v === 'boolean' || typeof v === 'string') return JSON.stringify(v);
  if (Array.isArray(v)) return '[' + v.map(canon).join(',') + ']';
  return '{' + Object.keys(v).sort().map((k) => JSON.stringify(k) + ':' + canon(v[k])).join(',') + '}';
}
function receiptProblem(r, session, id, cmd) {
  if (!r || typeof r !== 'object') return 'no receipt';
  if (r.session !== session || r.id !== id) return `receipt is for ${r.session} / ${r.id}, not ${session} / ${id}`;
  if (!Number.isInteger(r.exit)) return 'receipt exit is not an integer';
  const want = sha256Hex(['mk.exec_receipt/1', session, id, sha256Hex(cmd), String(r.exit),
    r.json == null ? 'null' : sha256Hex(canon(r.json)), String(r.tail_sha || '')].join('\n') + '\n');
  return r.digest === want ? null : 'receipt digest mismatch: exit / json / command differ from what mk_exec.py ran';
}
// mkexec:end
function lastTagged(out, tag) {
  const ls = String(out || '').split('\n').filter((l) => l.startsWith(tag + ' '));
  try { return ls.length ? JSON.parse(ls[ls.length - 1].slice(tag.length + 1)) : null; } catch (e) { return null; }
}
function spawnOut(cmdline, limitMs) {   // native transport: the driver's own child (stopped by its pid only)
  return new Promise((resolve) => {
    let out = '', to = null, ch = null;
    const done = (code) => { if (to) clearTimeout(to); resolve({ code, out }); };
    try { ch = NODE_CP.spawn('bash', ['-c', cmdline], { stdio: ['ignore', 'pipe', 'pipe'] }); } catch (e) { done(-1); return; }
    const add = (d) => { out = (out + d).slice(-1000000); };
    ch.stdout.on('data', add); ch.stderr.on('data', add);
    ch.on('error', (e) => { add(`\n${e}`); done(-1); });
    ch.on('close', (code) => done(code));
    if (typeof setTimeout === 'function' && limitMs > 0) to = setTimeout(() => { try { ch.kill('SIGTERM'); } catch (e) { /* exited */ } }, limitMs);
  });
}
const RUNNER = (wcmd, id) => 'You are the command runner. Do not change, fix, retry or interpret anything; run no other command.\n' +
  '1. Run exactly this one command with Bash, byte for byte (long-running: use the setsid pattern above and wait until ' +
  `it exited):\n    ${wcmd}\n2. Its last output line is "MK_EXEC_RECEIPT {...}". If you lost it, run \`${MKEXEC} show ` +
  `--session ${q(SESSION)} --id ${id}\` (same line; running step 1 again is also safe: it replays, never re-runs).\n` +
  '3. Return the fields session, id, exit, json, tail, tail_sha, digest of that JSON object exactly as printed (never ' +
  'compute, guess or edit them).';

async function execSession() {
  const cmd = `${MKEXEC} session --root ${q(EXEC_ROOT)} --prefix ${EXEC_PRE}`;
  const good = (s) => s && typeof s.session === 'string' && !/[\n'"]/.test(s.session) &&
    s.session.split('/').pop().startsWith(`${EXEC_PRE}_`) && s.digest === sha256Hex(`mk.exec_session/1\n${s.session}\n`);
  for (let a = 1; a <= 2; a++) {
    const s = NODE_CP ? lastTagged((await spawnOut(cmd, 120000)).out, 'MK_EXEC_SESSION')
      : await agentT('You are the command runner. Run exactly this one command with Bash and nothing else:\n    ' + cmd +
        '\nReturn the fields session and digest of the JSON object on its "MK_EXEC_SESSION {...}" line exactly as printed.',
      { label: 'exec:session', schema: SESSION_SCHEMA, phase: 'Load' }, 600000);
    if (good(s)) return s.session;
    log(`  [exec] session attempt ${a} (${NODE_CP ? 'native' : 'runner'}): no valid MK_EXEC_SESSION line`);
    if (NODE_CP && a === 2 && EXEC_MODE === 'auto') { NODE_CP = null; execStats.transport = 'runner'; a = 0; log('  [exec] native spawn unusable here: receipt runner'); }
  }
  return null;
}

async function run(what, cmd, outJson, gpu, phaseName) {
  const full = EXEC + (gpu ? `env GEAK_GPU_RUN_TIMEOUT=${GATE_RUN_S} bash ${GPU_LOCK} ${GROUP} -- ${cmd}` : cmd);
  const id = `${String(++execSeq).padStart(4, '0')}_${slug(what)}`.slice(0, 150);
  const lim = gpu ? GATE_RUN_S + 1200 + 900 : 1800;   // pool wait 1200 s + gate run + margin (B1)
  const wcmd = `${MKEXEC} run --session ${q(SESSION)} --id ${id} --timeout ${lim}${outJson ? ' --json ' + q(outJson) : ''} --cmd ${q(full)}`;
  let why = 'no answer';
  execStats.runs++;
  for (let a = 1; a <= 2; a++) {   // a second ask replays the same receipt (mk_exec never re-runs an id)
    let r = null;
    if (NODE_CP) {
      const o = await spawnOut(wcmd, (lim + 300) * 1000);
      r = lastTagged(o.out, 'MK_EXEC_RECEIPT');
      if (!r) why = `mk_exec printed no receipt (rc ${o.code}): ${o.out.slice(-400)}`;
    } else {
      r = await agentT(RUNNER(wcmd, id), { label: `runner:${what}${a > 1 ? ':re' : ''}`, schema: RUN_SCHEMA,
        phase: phaseName || PH }, (lim + 900) * 1000);
    }
    const bad = r ? receiptProblem(r, SESSION, id, full) : null;
    if (r && !bad) {
      const tail = String(r.tail || '');
      return { exit: r.exit, json: r.json == null ? null : r.json, id,
        tail: sha256Hex(tail) === r.tail_sha ? tail : `[tail not verified] ${tail}` };
    }
    why = bad || why;
    execStats.rejected++;
    log(`  [exec] ${what} (${id}) answer ${a} rejected: ${why}`);
  }
  return { exit: -1, json: null, tail: `exec unverified: ${why}`, lost: true, unverified: true };
}

class Stop { constructor(label, stage, reason) { this.label = label; this.stage = stage; this.reason = reason; } }
const stop = (label, stage, reason) => new Stop(label, stage,
  Array.isArray(reason) ? reason.slice(0, 8).join('; ') : String(reason || ''));
function must0(r, label, stage, reason) {
  if (r.exit === 4) throw stop('failed', stage, 'judge_tampered');
  if (r.exit !== 0) throw stop(label, stage, `${reason}: exit ${r.exit}: ${String(r.tail || '').slice(-600)}`);
  return r;
}

let PH = 'Load';
let T = null, W = null, EVAL_DIR = null, KIND = null, INFO = null, CSNAP = null;
const verdicts = {};
const result = { direct: { fix_rounds: 0, speed: { start: null, final: null, rounds: [] }, categories: [] },
  optimize: { status: 'skipped' } };

// lock + verify with the exit-code policy: 3 -> rerun <= GATE_LOCK_RETRIES (never a fix round); 4 -> stop;
// 5 -> re-lock once, then verify; 1 / 0 -> the verdict decides.
async function coldVerify(stage, lockArgs, tag, lockCmdOverride) {
  const t = tag ? ` --tag ${tag}` : '';
  const lockCmd = lockCmdOverride || `${CV} lock ${stage} --work ${q(W)} --task ${q(T)} --gpu-ids ${IDS.join(',')}${lockArgs || ''}${t}`;
  let r = await run(`lock:${stage}${tag ? ':' + tag : ''}`, lockCmd, null, false);
  if (r.exit === 4) throw stop('failed', stage, 'judge_tampered');
  if (r.exit === 5) return { ok: false, upstream_changed: true, problems: [`lock ${stage}: upstream missing / not ok / changed: ${r.tail}`] };
  if (r.lost) return { ok: false, no_verdict: true, runner_lost: true, problems: [`lock ${stage}: ${r.tail}`] };   // exec, not the gate
  if (r.exit !== 0) return { ok: false, problems: [`lock ${stage}: exit ${r.exit}: ${String(r.tail).slice(-600)}`] };
  const out = `${W}/verdict/${stage}${tag ? '.' + tag : ''}.json`;
  let relocked = false;
  for (let k = 0; ; k++) {
    r = await run(`verify:${stage}${tag ? ':' + tag : ''}`, `${CV} verify ${stage} --work ${q(W)}${t}`, out, true);
    if (r.exit === 4) throw stop('failed', stage, 'judge_tampered');
    if (r.exit === 3 && k < GATE_LOCK_RETRIES) continue;
    if (r.exit === 5 && !relocked) { relocked = true; await run(`relock:${stage}`, lockCmd, null, false); k--; continue; }
    const v = Object.assign({ ok: false }, r.json || {}, { exit: r.exit, path: out });
    if (r.exit === 3) v.no_verdict = true;
    if (r.lost) { v.no_verdict = true; v.runner_lost = true; v.problems = [`verify ${stage}: the runner returned nothing (the verify may still be running): ${r.tail}`]; }   // an unverified exec answer is never a fix round
    if (r.exit === 5) { v.ok = false; v.upstream_changed = true; v.problems = (v.problems || []).concat([`verify ${stage}: inputs / upstream changed twice`]); }
    if (r.exit !== 0) v.ok = false;
    return v;
  }
}

async function checkOnly(stage) {
  const s = stage === 'handback' ? 'final' : stage;
  if (stage === 'ut') return (await run('check:ut', `${CV} verify ut-upstream --task ${q(T)}`, null, false)).exit === 0;
  return (await run(`check:${s}`, `${CV} verify ${s} --work ${q(W)} --check-only`, null, false)).exit === 0;
}

async function readJson(what, path) {
  const r = await run(`read:${what}`, `test -f ${q(path)} && echo present`, path, false);
  return r.json || null;
}

async function taskInfo() {
  const out = `${EVAL_DIR}/mk/.taskinfo_${slug(T.replace(/\/+$/, '').split('/').pop())}.json`;
  const py = 'import json,sys;t=sys.argv[1];m=json.load(open(t+"/meta.json"));' +
    'rk=json.load(open(t+"/run/requested_kernel.json")) if __import__("os").path.isfile(t+"/run/requested_kernel.json") else {};' +
    'json.dump({"layer_kind":m.get("layer_kind"),"tp":m.get("tp"),"gfx":m.get("gfx"),"phases":m.get("phases"),' +
    '"widths":m.get("widths"),"tp_groups":m.get("tp_groups"),"model_path":m.get("model_path"),' +
    '"required_gpu_count":rk.get("required_gpu_count") or m.get("tp")},open(sys.argv[2],"w"))';
  const r = await run('taskinfo', `mkdir -p ${q(EVAL_DIR + '/mk')} && python3 -B -c ${q(py)} ${q(T)} ${q(out)}`, out, false);
  if (r.exit !== 0 || !r.json) throw stop('failed', 'load', `cannot read ${T}/meta.json: ${r.tail}`);
  return r.json;
}

function setTask(info) {
  INFO = info;
  KIND = info.layer_kind || 'layer';
  W = `${EVAL_DIR}/mk/${slug(KIND)}${RUN_TAG ? '_' + RUN_TAG : ''}`;
  CSNAP = `${W}/verdict/contract.snapshot/contract`;   // the judged Contract bytes: what Direct / Handback consume
  if (given(A.expected_gfx) && info.gfx && String(info.gfx) !== String(A.expected_gfx)) {
    throw new Error(`layer_author: task gfx ${info.gfx} != expected_gfx ${A.expected_gfx}`);
  }
  const need = Number(info.required_gpu_count || info.tp || 1);
  if (IDS.length !== need) throw new Error(`layer_author: gpu_ids has ${IDS.length} GPUs, the task needs one TP group of ${need}`);
}

const at = (s) => START !== 'report' && STAGES.indexOf(s) >= STAGES.indexOf(START) &&
  STAGES.indexOf(s) <= STAGES.indexOf(STOP_AFTER);
let START = 'ut';

// ---- main -----------------------------------------------------------------------------------------------------
async function main() {
  phase('Load'); PH = 'Load';
  SESSION = await execSession();
  if (!SESSION) throw stop('failed', 'load', `exec session under ${EXEC_ROOT}: no valid MK_EXEC_SESSION (mk_exec.py)`);
  must0(await run('selfcheck:la', `${CV} selfcheck`, null, false), 'failed', 'load', 'layer_author judge selfcheck');
  must0(await run('selfcheck:kut', `${MKUT} selfcheck`, null, false), 'failed', 'load', 'kernel-ut judge selfcheck');
  let spec = null;
  if (given(A.freeze_spec)) {
    spec = await readJson('freeze_spec', A.freeze_spec);
    if (!spec || !spec.task_dir) throw stop('failed', 'load', `freeze_spec ${A.freeze_spec}: unreadable or no task_dir`);
    T = String(spec.task_dir).replace(/\/+$/, '');
  } else T = String(A.task_dir).replace(/\/+$/, '');
  EVAL_DIR = given(A.eval_dir) ? String(A.eval_dir).replace(/\/+$/, '') : dirOf(dirOf(T));
  const utOk = await checkOnly('ut');
  if (!utOk && !spec) throw stop('failed', 'ut', `${T}: verdict/ut.json missing / not ok / not accepted (verify ut-upstream)`);
  if (utOk) setTask(await taskInfo());
  // resume: the first stage whose verdict is missing / not ok / changed (check-only); start_from forces a re-run
  if (START_FROM) START = START_FROM;
  else if (!utOk) START = 'ut';
  else {
    START = 'handback';
    for (const s of ['contract', 'direct', 'optimize', 'handback']) {
      if (s === 'optimize' && (BUDGET === 0 || NESTED)) continue;
      if (!(await checkOnly(s))) { START = s; break; }
      if (s === 'handback') START = 'report';
    }
  }
  if (START_FROM && W) {   // stages before start_from are not re-run: their verdicts must still hold
    for (const s of ['contract', 'direct']) {
      if (STAGES.indexOf(s) < STAGES.indexOf(START) && !(await checkOnly(s))) {
        throw stop('failed', s, `start_from=${START_FROM}: verdict/${s}.json missing / not ok / changed (check-only)`);
      }
    }
  }
  // (re-)running a stage supersedes it and everything downstream, on resume too: a stale optimize / final verdict of
  // an earlier chain must never be packed or reported (e.g. resume at contract with budget 0 / a failed lane)
  if (W && START !== 'ut' && START !== 'report') {
    const from = START === 'handback' ? 'final' : START;
    must0(await run('supersede', `${CV} supersede --work ${q(W)} --from ${from}`, null, false), 'failed', 'load', 'supersede');
  }
  log(`layer_author: task ${T}; start ${START}; stop_after ${STOP_AFTER}; group ${GROUP}; nested ${NESTED}`);

  // ---- UT ----
  if (at('ut') && !utOk) {
    phase('UT'); PH = 'UT';
    if (!spec) throw stop('failed', 'ut', 'start_from=ut needs args.freeze_spec');
    let v = null;
    for (let a = 1; a <= UT_ATTEMPTS && !(v && v.ok); a++) {
      const h0 = hung.length;
      const r = await agentT(utPrompt(a, v, spec), { label: `ut:${slug(spec.layer_kind)}:a${a}`, schema: UT_SCHEMA, phase: 'UT' });
      if (r && r.judge_bug) judgeBugs.push(r.judge_bug);
      v = await mkutVerify();
      if (v.blocked) throw stop('blocked', 'ut', v.problems || 'blocked');
      if (v.tampered) throw stop('failed', 'ut', 'judge_tampered');
      if (!v.ok && hung.length > h0) throw stop('failed', 'ut', 'agent_timeout: the freeze agent may still be writing the task; no second agent on it');
    }
    if (!v || !v.ok) throw stop('failed', 'ut', (v && v.problems) || 'no verdict');
    if (!(await checkOnly('ut'))) throw stop('failed', 'ut', 'verify ut-upstream refused the frozen task');
    setTask(await taskInfo());
  }
  must0(await run('ut-upstream', `${CV} verify ut-upstream --task ${q(T)}`, null, false), 'failed', 'ut', 'ut_changed');
  verdicts.ut = { path: `${T}/verdict/ut.json`, ok: true };
  if (STOP_AFTER === 'ut') return;

  // ---- CONTRACT ----
  if (at('contract')) {
    phase('Contract'); PH = 'Contract';
    let v = null;
    for (let a = 1; a <= CONTRACT_ATTEMPTS && !(v && v.ok); a++) {
      const h0 = hung.length;
      const r = await agentT(roleAgent('architect', 'contract', a === 1
        ? 'Write the Contract for this frozen layer (skills/layer-contract/SKILL.md).'
        : 'The cold contract verdict failed: fix what CONTRACT_VERDICT names, from your files in CONTRACT_DIR.',
      Object.assign(contractInputs(), v ? { CONTRACT_VERDICT: v.path } : {})),
      { label: `architect:contract:${slug(KIND)}:a${a}`, schema: CONTRACT_SCHEMA, phase: 'Contract' });
      if (r && r.judge_bug) judgeBugs.push(r.judge_bug);
      v = await coldVerify('contract', '');
      if (v.ok) break;
      if (v.upstream_changed || v.no_verdict) break;
      if (v.weak_controls_only === true) throw stop('failed', 'contract', 'weak_controls: re-freeze with stronger controls (kernel-ut)');
      if (hung.length > h0) throw stop('failed', 'contract', 'agent_timeout: the architect may still be writing CONTRACT_DIR; no second agent on it');
    }
    if (!v.ok) throw stop('failed', 'contract', v.no_verdict ? 'no_verdict after reruns' : v.problems);
  }
  verdicts.contract = { path: `${W}/verdict/contract.json`, ok: true };
  if (STOP_AFTER === 'contract') return;

  // ---- DIRECT ----
  if (at('direct')) {
    phase('Direct'); PH = 'Direct';
    const prep = await run('prepare_direct', `python3 -B ${TOOLS.direct}/prepare_direct.py --task-snapshot ` +
      `${q(T + '/verdict/ut.snapshot')} --contract-verdict ${q(W + '/verdict/contract.json')} --contract ` +
      `${q(CSNAP)} --runtime ${q(LA + '/runtime/mk_runtime')} --out ${q(W + '/direct')} --force` +
      (LEGACY_FIELDS ? ' --legacy-fields' : ''),
    `${W}/direct/prepare.json`, false);
    if (prep.exit !== 0) throw stop('failed', 'direct', `prepare: ${prep.tail}`);
    const inputs = directInputs(prep.json || {});
    const lockWs = ` --workspace ${q(inputs.FUSE_WORKSPACE)}`;
    let v = null, feedback = null, best = null;
    for (let i = 0; i <= DIRECT_FIXES; i++) {
      const tag = i ? `fix${i}` : 'r0';
      const f = await agentT(roleAgent('fusion_engineer', 'direct', i
        ? 'The direct verdict failed: fix what GATE_FEEDBACK names first (its category, then its first failing stage), from your last commit.'
        : 'Write the whole layer as one persistent kernel in FUSE_WORKSPACE/kernel_src/ (milestones D1 -> D2 -> D3).',
      i ? Object.assign({}, inputs, { GATE_FEEDBACK: feedback, PREVIOUS_VERDICT: v.path }) : inputs),
      { label: `fusion_engineer:direct:${slug(KIND)}${i ? ':fix' + i : ''}`, schema: FUSE_SCHEMA, phase: 'Direct' });
      if (f && f.judge_bug) judgeBugs.push(f.judge_bug);
      if (i) result.direct.fix_rounds = i;
      if (!f || !f.fused || !says(f.correctness, 'pass')) {   // OLD rule (LAJS:3089): no gate on an unfinished turn
        if (!v) throw stop('failed', 'direct', `fusion_engineer: ${f ? f.notes || 'not fused / correctness not pass' : 'returned nothing (agent_timeout / fault)'}`);
        break;
      }
      v = await coldVerify('direct', lockWs, tag);
      if (v.category) result.direct.categories.push(v.category);
      if (v.blocked) throw stop('blocked', 'direct', v.problems || 'blocked');
      if (v.ok) { best = { tag, v, speedup: num(v.speedup) }; break; }
      if (v.no_verdict || v.upstream_changed) break;
      feedback = [v.category, v.first_failure].filter(Boolean).concat(v.feedback || [], v.problems || []);
    }
    if (!best) throw stop('failed', 'direct', v ? (v.no_verdict ? 'no_verdict after reruns' : v.problems) : 'no verdict');
    result.direct.speed.start = best.speedup;
    // the deliverable is always the judged snapshot of the best tag (accept direct copies it), never the workspace;
    // keep / restore only give the next speed round the best tree to start from
    const keep = (sha, restore, what) => run(`keep:${what}`, `python3 -B ${TOOLS.direct}/prepare_direct.py keep ` +
      `--workspace ${q(inputs.FUSE_WORKSPACE)} --sha ${sha}${restore ? ' --restore ' + restore : ''}`, null, false);
    let speedOk = SPEED_REFINES > 0 && best.speedup != null && best.speedup < SPEED_TARGET && !!best.v.kernel_src_sha;
    if (speedOk) {
      const k0 = await keep(best.v.kernel_src_sha, '', 'keep0');
      best.commit = (k0.json && k0.json.commit) || '';
      if (k0.exit !== 0 || !best.commit) { speedOk = false; result.direct.speed.skipped = 'keep failed: the workspace is not the gated tree'; }
    }
    let lastSpeed = null;
    for (let r = 1; speedOk && r <= SPEED_REFINES && best.speedup < SPEED_TARGET; r++) {
      const h0 = hung.length;
      const f = await agentT(roleAgent('fusion_engineer', 'direct', `Speed round ${r}/${SPEED_REFINES} ("Speed round").`,
        Object.assign({}, inputs, { DIRECT_MINUTES: String(SPEED_MINUTES), SPEED_ROUND: `${r}/${SPEED_REFINES}`,
          SPEED_TARGET: String(SPEED_TARGET), BEST_SPEEDUP: best.speedup.toFixed(4), BEST_VERDICT: best.v.path },
        lastSpeed ? { LAST_SPEED_ROUND: lastSpeed } : {})),
      { label: `fusion_engineer:direct:${slug(KIND)}:speed${r}`, schema: FUSE_SCHEMA, phase: 'Direct' }, (SPEED_MINUTES + 60) * 60000);
      if (hung.length > h0) {   // the agent may still edit the workspace: no restore, no further round on it
        result.direct.speed.rounds.push({ round: r, ok: false, speedup: null, kept: false, agent_timeout: true });
        break;
      }
      let g = null;
      if (f && f.fused && says(f.correctness, 'pass')) g = await coldVerify('direct', lockWs, `speed${r}`);
      const faster = g && g.ok && num(g.speedup) != null && num(g.speedup) > best.speedup;
      result.direct.speed.rounds.push({ round: r, ok: !!(g && g.ok), speedup: g ? num(g.speedup) : null, kept: !!faster });
      if (faster) {
        best = { tag: `speed${r}`, v: g, speedup: num(g.speedup) };
        const kr = await keep(g.kernel_src_sha, '', `keep${r}`);
        best.commit = (kr.json && kr.json.commit) || best.commit;
        lastSpeed = `round ${r}: PASS ${best.speedup}x kept`;
        continue;
      }
      const rs = await keep(best.v.kernel_src_sha, best.commit, `restore${r}`);
      if (rs.exit !== 0) {   // the best tag's snapshot is still the deliverable: stop refining, never take a slower one
        result.direct.speed.skipped = `restore failed after round ${r}`;
        break;
      }
      lastSpeed = `round ${r}: ${g ? (g.ok ? 'PASS, not faster' : 'FAIL ' + (g.category || '')) : 'no gate'}; reverted`;
    }
    result.direct.speed.final = best.speedup;
    must0(await run('accept:direct', `${CV} accept direct --work ${q(W)} --tag ${best.tag}`, null, false), 'failed', 'direct', 'accept');
  }
  verdicts.direct = { path: `${W}/verdict/direct.json`, ok: true };
  if (STOP_AFTER === 'direct') return;

  // ---- OPTIMIZE (top level only; the direct seed stays the deliverable on any failure) ----
  if (at('optimize') && BUDGET > 0 && !NESTED) {
    phase('Optimize'); PH = 'Optimize';
    const ot = await run('optimize_task', `python3 -B ${TOOLS.optimize}/optimize_task.py --task-snapshot ` +
      `${q(T + '/verdict/ut.snapshot')} --seed ${q(W + '/direct/installed/kernel_src')} --meta-patch ` +
      `${q(W + '/verdict/contract.json')} --out ${q(W + '/optimize/task')}`, null, false);
    if (ot.exit !== 0) result.optimize.status = 'optimize_task_failed';
    else {
      let lane = null;
      try {
        lane = await workflow({ scriptPath: `${KWF}/kernel_lane.js` }, laneArgs(`${W}/optimize/task`));
      } catch (e) { log(`Optimize lane failed: ${String(e).slice(0, 300)}`); }
      if (!lane || !lane.eval_dir) result.optimize.status = 'lane_failed';
      else {
        const v = await coldVerify('optimize', ` --lane-ws ${q(lane.eval_dir + '/workspace')} --max ${OPT_WALKBACK}`);
        result.optimize = { status: v.status || (v.no_verdict ? 'no_verdict' : 'rejected'), lane_eval_dir: lane.eval_dir,
          lane_speedup: num(lane.final_speedup), seed_speedup: result.direct.speed.final,
          final_speedup: v.winner ? num(v.winner.speedup) : result.direct.speed.final };
        verdicts.optimize = { path: `${W}/verdict/optimize.json`, ok: !!v.ok };
      }
    }
  }
  if (STOP_AFTER === 'optimize') return;

  // ---- HANDBACK ----
  if (at('handback')) {
    phase('Handback'); PH = 'Handback';
    must0(await run('pack', `python3 -B ${TOOLS.optimize}/pack_handback.py --task-snapshot ${q(T + '/verdict/ut.snapshot')} ` +
      `--work ${q(W)} --out ${q(W + '/handback')}`, null, false), 'failed', 'handback', 'pack');
    const v = await coldVerify('final', '');
    if (!v.ok) throw stop('failed', 'handback', v.no_verdict ? 'no_verdict after reruns' : v.problems);
  }
  verdicts.final = { path: `${W}/verdict/final.json`, ok: true };
}

function utPrompt(a, v, spec) {
  return `You freeze ONE decoder layer into a layer UT task. Follow ${KUT}/SKILL.md §5 and ` +
    `${KUT}/references/layer-ut.md exactly (method is yours; the judge is mkut.py). Do NOT lock or verify: the ` +
    'driver runs `mkut.py lock ut` and `mkut.py verify ut` after you return.\n\n## Inputs\n```json\n' +
    JSON.stringify({ FREEZE_SPEC: A.freeze_spec, SPEC: spec, TASK_DIR: T, EVAL_DIR, GPU_IDS: IDS.join(','),
      GPU_LOCK, MKUT, PRUNE_CACHE: A.prune_cache || '', FRAMEWORK_SRC: A.framework_src || '',
      EXEC_PREFIX: EXEC.trim(), ...(v ? { UT_VERDICT: `${T}/verdict/ut.json`, UT_PROBLEMS: (v.problems || []).slice(0, 20) } : {}) }, null, 1) +
    '\n```\n' + (a > 1 ? 'The last cold verdict failed: fix its problems (re-freeze per layer-ut.md: remove verdict/ ' +
    'and chmod -R u+w inside the container) and return.\n' : '') + (A.task ? `\nTASK: ${A.task}\n` : '') +
    'Return {ok, task_dir, family, notes, judge_bug?}.';
}

async function mkutVerify() {
  if (await checkOnly('ut')) return { ok: true };
  const out = `${T}/verdict/ut.json`;
  let r = await run('lock:ut', `${MKUT} lock ut --task ${q(T)} --gpu-ids ${IDS.join(',')}`, null, false);
  if (r.exit === 4) return { tampered: true };
  if (r.exit !== 0 && r.exit !== 5) return { ok: false, problems: [`lock ut: exit ${r.exit}: ${String(r.tail).slice(-600)}`] };
  for (let k = 0; ; k++) {
    r = await run('verify:ut', `${MKUT} verify ut --task ${q(T)} --gpu-ids ${IDS.join(',')}`, out, true);
    if (r.exit === 4) return { tampered: true };
    if (r.exit === 3 && k < GATE_LOCK_RETRIES) continue;
    return Object.assign({ ok: false }, r.json || {}, { exit: r.exit, ok: r.exit === 0 && !!(r.json && r.json.ok) });
  }
}

function contractInputs() {
  return { LAYER_TASK_DIR: T, TASK_SNAPSHOT: `${T}/verdict/ut.snapshot`, CONTRACT_DIR: `${W}/contract`,
    FAMILY: `${T}/run/family.json`, LAYER_IFACE: `${T}/run/layer_iface.json`, KNOW: `${LA}/knowledge`,
    RECIPES: `${LA}/knowledge/contract_recipes`, BACKEND_TABLES: `${LA}/knowledge/backends`,
    CONTRACT_TOOLS: TOOLS.contract, CV: `${CV}`, DEVICE_GFX: INFO.gfx || '', PHYSICAL_CU_COUNT: A.physical_cu_count || '',
    WIDTHS: INFO.widths || [], PHASES: INFO.phases || [], CASES: `${T}/cases.json`, FIT_PARAMS,
    FRAMEWORK_SRC: A.framework_src || '', GPU_IDS: IDS.join(','), GPU_LOCK, WORK_DIR: W, W, LA, TASK: T };
}

function directInputs(prep) {
  const D = `${W}/direct`;
  const ws = prep.workspace || `${D}/workspace`;
  return { LAYER_TASK_DIR: T, TASK_SNAPSHOT: `${T}/verdict/ut.snapshot`, CONTRACT_DIR: CSNAP,
    STAGES_JSON: `${CSNAP}/stages.json`, REF_STAGES: `${CSNAP}/ref_stages.py`,
    NATIVE_SOURCES: `${CSNAP}/native_sources.json`, NUMERICS: `${W}/verdict/contract.json`,
    LAYER_TOL: `${W}/verdict/contract.json (layer_tol)`, CU_PLAN: `${CSNAP}/cu_plan.json`,
    WIDTHS: INFO.widths || [], PHASES: INFO.phases || [], CASES: `${T}/cases.json`, FUSE_DIR: D,
    FUSE_WORKSPACE: ws, PREPARE_JSON: `${D}/prepare.json`,
    TEMPLATE_FILLS: `${D}/template_fills.json`, GUARD_JSON: `${ws}/${prep.guard_file || 'kernel_src/mk_guard.json'}`, RUNTIME_DIR: `${LA}/runtime/mk_runtime`,
    PRIMITIVES: `${LA}/knowledge/persistent_kernel_primitives.md`, MK_SKILLS: `${LA}/knowledge/mk_skills`,
    STAGE_TIMELINE: `${LA}/knowledge/mk_skills/stage_timeline.md`, BACKEND_TABLES: `${LA}/knowledge/backends`,
    REFERENCE_FILTER: `${TOOLS.direct}/reference_filter.py`, MODEL_CONFIG: `${INFO.model_path || ''}/config.json`,
    ISA_RESOURCES: `${TOOLS.direct}/isa_resources.py`, CV: `${CV}`, DEVICE_GFX: INFO.gfx || '',
    PHYSICAL_CU_COUNT: A.physical_cu_count || '', DIRECT_MINUTES: String(DIRECT_MINUTES), GPU_IDS: IDS.join(','),
    GPU_LOCK, WORK_DIR: W, W, LA, TASK: T };
}

function laneArgs(optTask) {
  return { workflow_dir: KWF, kernel_path: optTask, mode: 'optimize', budget: BUDGET, target_language: 'flydsl',
    warm_start: 'off', candidate_floor: CANDIDATE_FLOOR, progress_delta: PROGRESS_DELTA, deep_cost: DEEP_COST,
    gpu_ids: IDS.join(','), job_gpu_ids: IDS.join(','), op_spec: { op_kind: 'mk_layer', cuda_graph_safe: true },
    harness_addendum: `${LA}/roles/optimize.md`, exp_root: `${A.exp_root || EVAL_DIR}/optimize/${slug(KIND)}`,
    apply_to_original: 'false', ...(given(A.expected_gfx) ? { expected_gfx: A.expected_gfx } : {}),
    llm_stats: LLM_STATS ? 'true' : 'false',
    task: [A.task, `Optimize the persistent ${KIND} monokernel in kernel_src/ (one kernel launch per layer call). The ` +
      'timing baseline is the seed (seed_src/, meta.json perf_baseline). HARNESS_ADDENDUM has the hard gates and the ' +
      `dry-gate command: ${CV} dry optimize-candidate --work ${W} --kernel-src <ws>/kernel_src --out <json> ` +
      `--gpu-ids ${IDS.join(',')}.`, EXEC ? `EXECUTION: every command that runs the task, its harness or the GPU ` +
      `(python on the task, unittest, benchmarks, profilers, gpu_lock.sh, cold_verify dry) runs inside the task's ` +
      `container: prefix it with \`${EXEC.trim()}\` (on the host the framework is missing; MKE2E T15).` : '']
      .filter(Boolean).join('\n') };
}

// ---- report: verdict files only ---------------------------------------------------------------------------------
async function report(label, stage, reason) {
  phase('Report'); PH = 'Report';
  let fr = null;
  if (W && SESSION) {
    const r = await run('final_report', `python3 -B ${TOOLS.optimize}/final_report.py --work ${q(W)} --task ${q(T)} ` +
      `--out ${q(W + '/final_report.md')} --label ${label} --stage ${stage} --reason ${q(String(reason || '').slice(0, 1500))}`,
    `${W}/final_report.json`, false);
    fr = r.json;
  }
  // 'ok' only when the verdict files confirm it (final_report.py re-runs the judge's check-only for the stage the
  // driver reached): a wrong runner report can never turn into an ok result
  if (label === 'ok') {
    const c = fr && fr.confirmed;
    if (!c || c.ok !== true || c.stage !== stage) {
      label = 'failed';
      reason = `unconfirmed: the verdict files do not confirm ok at ${stage} (${c ? c.detail || c.stage : 'no final_report confirmation'})`;
    }
  }
  const v = (fr && fr.verdicts) || verdicts;
  return { schema: 'mk.layer_author_result/1', label, stage, reason: reason || '', layer_kind: KIND, task_dir: T,
    work_dir: W, eval_dir: EVAL_DIR, gpu_ids: IDS.map(Number), verdicts: v,
    layer_tol: fr ? fr.layer_tol : null, kernel_src_sha: fr ? fr.kernel_src_sha : null,
    installed: W ? `${W}/direct/installed/kernel_src` : null, direct: result.direct, optimize: result.optimize,
    handback: W ? `${W}/handback` : null, final_report: W ? `${W}/final_report.md` : null, judge_bugs: judgeBugs,
    costs: { agents: agentsRun, exec: execStats }, llm_timeline: LLM_STATS ? { schema: 'geak.agent_timeline/1', calls: timeline } : null };
}

try {
  await main();
  const last = { ut: 'ut', contract: 'contract', direct: 'direct', optimize: 'optimize', handback: 'handback' }[STOP_AFTER];
  return await report('ok', last, '');
} catch (e) {
  if (e instanceof Stop) {
    log(`layer_author: ${e.label} at ${e.stage}: ${e.reason}`);
    return await report(e.label, e.stage, e.reason);
  }
  throw e;
}
