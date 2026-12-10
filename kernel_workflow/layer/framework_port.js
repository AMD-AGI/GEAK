export const meta = {
  name: 'framework-port',
  description: 'Port a Freeze harness, bounded and automatically, to a new vLLM / SGLang build (fw_port C, docs/framework_port.md). From a run-local git snapshot of the harness (git archive <rev> kernel_workflow e2e_workflow/scripts), it probes the installed framework, freezes + verify_freezes the preset layer task with the snapshot, classifies the result (rules first, an agent only for "unknown"), and while the class is harness_drift and the round / wall budget lasts, lets a harness_porter agent edit the allowed harness files of the snapshot; a deterministic diff guard rejects any change to tolerances, bands, cases, controls, verify_freeze or the gates, then it re-probes, re-freezes and re-verifies. Ends ported (Freeze + verify PASS with the snapshot; the snapshot\'s kernel_workflow is then layer_author\'s workflow_dir) or port_failed with a structured report; never anything else.',
  whenToUse: 'Freeze (or fw_probe) fails on a new framework image because the harness no longer matches the framework, or a facts drift against a frozen task of an older image is suspected. A TOP-level workflow (it nests nothing). Run it in the framework image (the scripts import the framework). Args: workflow_dir (the TOOL kernel_workflow dir: its layer/scripts/framework_port.py, fw_probe.py and port_guard.py drive the run), run_dir (absolute, new), repo + rev (the git repo and revision of the harness to port), framework (vllm|sglang), preset (a ut_freeze .args preset, @GL@ @TPG@ @POOL@ substituted), gpus (one TP group, e.g. 0+1+2+3), optionally max_rounds (default 3), wall_hours (default 8), facts_ref (a frozen task of the same kind from an older image: the silent facts-drift check), framework_src (the new framework checkout the porter reads), scope (harness = framework-facing harness files, default; shim = fw_*.py shims only), cache_root (a fresh framework cache, e.g. a cold VLLM_CACHE_ROOT), prune_cache (MK_PRUNE_CACHE), exec_prefix (when the orchestrator is outside the image: an absolute wrapper + plain tokens prepended to every python3 command, e.g. a docker exec wrapper), freeze_timeout_s (default 10800), agent_timeout_ms, agent_retries, agent_stall_ms.',
  phases: [
    { title: 'Init',     detail: 'framework_port.py init: snapshot (git, commit 0), state.json (rounds, deadline), preset with the run\'s lock / group' },
    { title: 'Probe',    detail: 'fw_probe.py static (the TOOL tree) against the snapshot\'s scripts -> probe/probe_<n>.json' },
    { title: 'Freeze',   detail: 'freeze_layer init/run + verify_freeze with the snapshot\'s scripts (ut_freeze.sh in Python: timing-only smoke reruns, step timeout, own process group) -> attempt_<n>/outcome.json' },
    { title: 'Classify', detail: 'rules (pass | harness_drift | not_port | unknown); unknown -> classifier agent with source reading -> still unknown = port_failed' },
    { title: 'Port',     detail: 'harness_porter (PHASE=port) edits the allowed files of the snapshot, keeps the old-API branch; port_guard.py rejects protected files / tokens and commits the round' },
    { title: 'Finish',   detail: 'framework_port.py finish -> port_result.json: ported (snapshot, task, verify report, diff) or port_failed (reason, traceback, READS, source locations, diffs tried)' },
  ],
};

// ---------------------------------------------------------------------------
// Args
// ---------------------------------------------------------------------------
const A = args || {};
const intArg = (v, d, lo) => { const n = parseInt(v != null && v !== '' ? v : d, 10); return Number.isFinite(n) ? Math.max(lo, n) : d; };
const shq = (s) => `'${String(s).replace(/'/g, `'\\''`)}'`;
const dirOf = (p) => String(p).replace(/\/[^/]*$/, '');
const str = (v) => String(v != null ? v : '').trim();
const absPath = (v, what) => {
  const p = str(v).replace(/\/+$/, '');
  if (!p) throw new Error(`args.${what} is required`);
  if (!p.startsWith('/')) throw new Error(`args.${what} must be an absolute path, got '${v}'`);
  if (/(^|\/)\.\.(\/|$)/.test(p)) throw new Error(`args.${what} must not contain '..', got '${v}'`);
  return p;
};

const K_DIR = absPath(A.workflow_dir, 'workflow_dir');
const RUN = absPath(A.run_dir, 'run_dir');
const REPO = absPath(A.repo, 'repo');
const REV = str(A.rev);
if (!REV) throw new Error('args.rev is required: the revision of args.repo whose harness is ported');
if (/\s/.test(REV)) throw new Error(`args.rev must be one revision, got '${A.rev}'`);
const FRAMEWORK = str(A.framework).toLowerCase();
if (FRAMEWORK !== 'vllm' && FRAMEWORK !== 'sglang') throw new Error(`args.framework must be vllm or sglang, got '${A.framework}'`);
const PRESET = absPath(A.preset, 'preset');
const GPUS = str(A.gpus);
if (!/^\d+(\+\d+)*$/.test(GPUS)) throw new Error(`args.gpus must be one TP group like 0+1+2+3, got '${A.gpus}'`);
if (new Set(GPUS.split('+')).size !== GPUS.split('+').length) throw new Error(`args.gpus lists a GPU twice: ${GPUS}`);
const MAX_ROUNDS = intArg(A.max_rounds, 3, 0);
const WALL_HOURS = A.wall_hours != null && A.wall_hours !== '' ? Number(A.wall_hours) : 8;
if (!Number.isFinite(WALL_HOURS) || WALL_HOURS <= 0) throw new Error(`args.wall_hours must be a number > 0, got '${A.wall_hours}'`);
const FACTS_REF = str(A.facts_ref) ? absPath(A.facts_ref, 'facts_ref') : '';
const FRAMEWORK_SRC = str(A.framework_src) ? absPath(A.framework_src, 'framework_src') : '';
const SCOPE = str(A.scope || 'harness').toLowerCase();
if (SCOPE !== 'harness' && SCOPE !== 'shim') throw new Error(`args.scope must be harness or shim, got '${A.scope}'`);
const CACHE_ROOT = str(A.cache_root) ? absPath(A.cache_root, 'cache_root') : '';
const PRUNE_CACHE = str(A.prune_cache);
const FREEZE_TIMEOUT_S = intArg(A.freeze_timeout_s, 3 * 3600, 60);
const AGENT_TIMEOUT_MS = intArg(A.agent_timeout_ms, 3600000 * 3, 0);
const AGENT_RETRIES = intArg(A.agent_retries, 2, 1);
const AGENT_STALL_MS = intArg(A.agent_stall_ms, 600000, 0);
// Optional: the orchestrator is not inside the framework image. Every driver command (and the porter's python3 /
// pytest commands) runs as `<exec_prefix> python3 ...`: an absolute executable plus plain tokens, e.g. a wrapper that
// `docker exec`s into the framework container. Empty = run directly (the workflow runs in the image).
const EXEC_PREFIX = str(A.exec_prefix);
if (EXEC_PREFIX && !/^\/[A-Za-z0-9_.\/-]+( [A-Za-z0-9_.:=+,\/-]+)*$/.test(EXEC_PREFIX)) {
  throw new Error(`args.exec_prefix must be an absolute executable followed by plain tokens (no quotes, no shell syntax), got '${A.exec_prefix}'`);
}
const PY = `${EXEC_PREFIX ? `${EXEC_PREFIX} ` : ''}python3`;

const MK_WF_DIR = `${K_DIR}/layer`;
const TOOL = `${MK_WF_DIR}/scripts`;
const FP = `${PY} ${shq(`${TOOL}/framework_port.py`)}`;
const SNAP = `${RUN}/snap`;
const SNAP_SCRIPTS = `${SNAP}/kernel_workflow/layer/scripts`;
const WF = `${RUN}/wf`;     // the runScript outputs (one .json / .err / .exit per step)
const RESULT_PATH = `${RUN}/port_result.json`;

// ---------------------------------------------------------------------------
// Schemas
// ---------------------------------------------------------------------------
const obj = (props, required) => ({ type: 'object', properties: props, required: required || [], additionalProperties: true });
const arrStr = { type: 'array', items: { type: 'string' } };
const arrAny = { type: 'array' };
const SCRIPT_SCHEMA = obj({
  ok: { type: 'boolean' }, command: { type: 'string' }, crashed: { type: 'boolean' }, error: { type: 'string' },
  notes: { type: 'string' },
}, ['ok']);
const PORTER_SCHEMA = obj({
  changed_files: arrStr, notes: { type: 'string' }, confidence: {}, drift_explained: { type: 'boolean' },
}, ['changed_files']);
const CLASSIFIER_SCHEMA = obj({
  class: { type: 'string' }, rule: { type: 'string' }, evidence: arrStr, suspects: { type: 'object', additionalProperties: true },
  written: { type: 'string' },
}, ['class', 'evidence']);

// ---------------------------------------------------------------------------
// Agent helpers (layer_author.js contract: hung-agent guard, retries, detached one-command runner)
// ---------------------------------------------------------------------------
const cfg = (o) => Object.entries(o).map(([k, v]) => `- ${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`).join('\n');

const PROCESS_SAFETY = `## PROCESS SAFETY AND LONG COMMANDS
This container may run other users' jobs and the caller's orchestrator. NEVER run pattern-matched
process cleanup: no \`pkill -f\`, \`pgrep -f ... | xargs kill\`, \`killall\`, \`ps ... | grep | xargs kill\`,
and never \`kill -- -PGID\` for a group you did not create; that applies inside scripts you write too.
Stop ONLY processes you started, by the pid (or the pgid of a \`setsid\` you ran) captured at launch.

Your Bash tool caps one foreground call at BASH_MAX_TIMEOUT_MS (10 min by default). Do NOT use the
tool's \`run_in_background\` mode for long jobs. Launch long jobs orphaned to init and wait on what they produce:
    setsid nohup bash <script>.sh > <script>.out 2>&1 < /dev/null &  echo $! > <script>.pid
then wait in SEPARATE foreground calls, each a bounded loop that checks BEFORE it sleeps:
    timeout 540 bash -c 'until [ -e <done-marker> ] || ! kill -0 $(cat <script>.pid) 2>/dev/null; do sleep 20; done'; tail -5 <script>.out
Never return while a job of yours is still running: your turn ending is your return.
Never use a GPU yourself in this workflow: the workflow runs every Freeze; you read, edit and run CPU tests.

`;
// The guard only stops waiting: the timed-out agent and its detached jobs keep running.
async function agentT(p, o, timeoutMs, retries) {
  p = typeof p === 'string' ? PROCESS_SAFETY + p : p;
  if (AGENT_STALL_MS > 0 && !(o && o.stallMs != null)) o = Object.assign({}, o, { stallMs: AGENT_STALL_MS });
  const label = (o && o.label) ? o.label : 'agent';
  const limit = timeoutMs != null ? timeoutMs : AGENT_TIMEOUT_MS;
  const tries = retries != null ? retries : AGENT_RETRIES;
  for (let attempt = 1; attempt <= tries; attempt++) {
    try {
      if (typeof setTimeout !== 'function' || !(limit > 0)) return await agent(p, o);
      let to;
      const guard = new Promise((resolve) => {
        to = setTimeout(() => {
          log(`  [hung-agent guard] ${label} exceeded ${Math.round(limit / 60000)}min with no return — resolving null.`);
          resolve(null);
        }, limit);
      });
      return await Promise.race([
        agent(p, o).then((rr) => { clearTimeout(to); return rr; }, (e) => { clearTimeout(to); throw e; }),
        guard,
      ]);
    } catch (e) {
      const msg = String(e && e.message ? e.message : e).slice(0, 200);
      if (attempt < tries) { log(`  [api-fault guard] ${label} attempt ${attempt}/${tries} error (${msg}) — retrying.`); continue; }
      log(`  [api-fault guard] ${label} failed after ${tries} attempts (${msg}) — resolving null.`);
      return null;
    }
  }
  return null;
}

// One command, started exactly once and detached; the agent returns the script's JSON verbatim.
const runOnce = (cmd, out, fallback) => `Start this one command exactly once, detached, with this Bash call:
    mkdir -p ${shq(dirOf(out) || '.')}; rm -f ${shq(out + '.json')} ${shq(out + '.err')} ${shq(out + '.exit')}; nohup bash -c ${shq(`${cmd} > ${shq(out + '.json')} 2> ${shq(out + '.err')}; echo $? > ${shq(out + '.exit')}`)} >/dev/null 2>&1 &
Then wait until ${out}.exit exists, in separate foreground Bash calls of this bounded form (it checks
before it sleeps; repeat it until ls finds the file, which can take hours for a Freeze):
    timeout 540 bash -c ${shq(`until [ -e ${shq(out + '.exit')} ]; do sleep 20; done`)}; ls ${shq(out + '.exit')}
Then Read ${out}.json. It holds one JSON object. Return that object verbatim as
StructuredOutput: do not edit, fix, rerun or summarize anything, and return it as written even when
the exit code is non-zero. Never start the command a second time; if ${out}.json is empty or not JSON,
return ${JSON.stringify(fallback)} with "notes" set to the last 40 lines of ${out}.err.`;
// ``timeoutMs``: the hung-agent bound of a step that may legitimately run long (a freeze: its own timeout + slack).
const runScript = (label, phaseName, cmd, timeoutMs) => agentT(`You are the port_step_runner.
${runOnce(cmd, `${WF}/${label}`, { ok: false, crashed: true, error: 'no JSON from the script', notes: '' })}`,
{ phase: phaseName, label, schema: SCRIPT_SCHEMA }, timeoutMs);

// A script result that did its job (it may still report ok false, e.g. a failed freeze).
const ran = (r, command) => !!(r && typeof r === 'object' && !r.crashed && !r.tampered && r.command === command);
// The driver found the run dir disagreeing with what this workflow holds (seal, accepted tree, outcome / probe hashes).
const tampered = (r) => !!(r && typeof r === 'object' && r.tampered === true);
const stepErr = (r, what) => ({ error: `${what}: ${why(r, what)}`, reason: tampered(r) ? 'guard' : 'error' });

// Held here, outside the run dir the porter can write: the init seal, the accepted tree, per index the outcome /
// probe hashes the driver returned. Every later step passes them; the driver refuses (tampered) on a mismatch.
const HELD = { seal: '', tree: '', outcome: {}, probe: {} };
const sealArg = () => (HELD.seal ? ` --seal ${shq(HELD.seal)}` : '');
const treeArg = () => (HELD.tree ? ` --tree ${shq(HELD.tree)}` : '');
const why = (r, what) => (r ? str(r.error || r.notes || JSON.stringify(r).slice(0, 600)) : `${what} returned nothing`);

// ---------------------------------------------------------------------------
// Flow
// ---------------------------------------------------------------------------
let FINAL = null;
async function finish(status, reason, detail, at) {
  if (FINAL) return FINAL;
  phase('Finish');
  let r = null;
  try {
    // ported: the driver re-derives the pass from the recorded attempt ``at`` ({n, attempt}) and its held hashes
    const pin = at ? ` --n ${at.n} --attempt ${at.attempt}` + (HELD.outcome[at.attempt] ? ` --outcome-sha ${shq(HELD.outcome[at.attempt])}` : '') +
      (HELD.probe[at.attempt] ? ` --probe-sha ${shq(HELD.probe[at.attempt])}` : '') : '';
    r = await runScript('finish', 'Finish', `${FP} finish --run ${shq(RUN)} --status ${status}` +
      (status === 'port_failed' ? ` --reason ${reason}` : '') + sealArg() + treeArg() + pin +
      (detail ? ` --why ${shq(String(detail).slice(0, 1500))}` : ''));
  } catch (e) {
    r = null;
    detail = `${detail || ''}; finish threw: ${String(e && e.message ? e.message : e).slice(0, 300)}`;
  }
  if (ran(r, 'finish') && (r.status === 'ported' || r.status === 'port_failed')) {
    FINAL = { status: r.status, port_result: r.port_result || RESULT_PATH, reason: r.reason || '',
      review_required: !!r.review_required, workflow_dir: r.workflow_dir || '', task_dir: r.task_dir || '',
      why: r.why || detail || '' };
  } else {
    FINAL = { status: 'port_failed', port_result: RESULT_PATH, reason: 'error',
      why: `finish did not complete (${why(r, 'finish')}); requested ${status}${reason ? ` (${reason})` : ''}: ${detail || ''}`,
      review_required: false, workflow_dir: '', task_dir: '' };
  }
  log(`framework_port: ${FINAL.status}${FINAL.reason ? ` (${FINAL.reason})` : ''}${FINAL.why ? `: ${String(FINAL.why).slice(0, 600)}` : ''}`);
  return FINAL;
}
const fail = (reason, detail) => finish('port_failed', reason, detail);
const failStep = (x) => fail(x.reason || 'error', x.error);

async function probe(n) {
  phase('Probe');
  const r = await runScript(`probe_${n}`, 'Probe', `${FP} probe --run ${shq(RUN)} --n ${n}` + sealArg() + treeArg());
  // a probe that checked nothing (fw_probe crashed / wrote no verdict) never counts as a clean probe
  if (!ran(r, 'probe') || r.ok !== true) return stepErr(r, `probe ${n}`);
  if (r.probe_sha) HELD.probe[n] = r.probe_sha;
  log(`probe ${n}: ${r.status}${(r.reasons || []).length ? ` (${r.reasons.join('; ').slice(0, 400)})` : ''}`);
  return r;
}

async function freeze(n) {
  phase('Freeze');
  const r = await runScript(`freeze_${n}`, 'Freeze', `${FP} freeze --run ${shq(RUN)} --n ${n} --timeout-s ${FREEZE_TIMEOUT_S}` + sealArg() + treeArg(),
    AGENT_TIMEOUT_MS > 0 ? Math.max(AGENT_TIMEOUT_MS, (FREEZE_TIMEOUT_S + 1800) * 1000) : 0);
  if (!ran(r, 'freeze') || r.ran !== true) return stepErr(r, `freeze ${n}`);
  if (r.failing_step === 'tampered') return { error: `freeze ${n}: ${r.error || 'the snapshot changed during the freeze'}`, reason: 'guard' };
  if (r.outcome_sha) HELD.outcome[n] = r.outcome_sha;
  log(`freeze ${n}: ${r.ok ? 'PASS' : `FAIL at ${r.failing_step || '?'}`} (FREEZE_EXIT ${r.freeze_exit}, ${r.verify_line || 'no verify'})` +
    (r.facts_drift ? `; facts drift ${r.facts_drift}` : ''));
  return r;
}

async function classifyAt(n, attempt, agentJson) {
  phase('Classify');
  const r = await runScript(`classify_${n}${agentJson ? '_agent' : ''}`, 'Classify',
    `${FP} classify --run ${shq(RUN)} --n ${n} --attempt ${attempt}` + sealArg() +
    (HELD.outcome[attempt] ? ` --outcome-sha ${shq(HELD.outcome[attempt])}` : '') +
    (HELD.probe[attempt] ? ` --probe-sha ${shq(HELD.probe[attempt])}` : '') +
    `${agentJson ? ` --agent-json ${shq(agentJson)}` : ''}`);
  if (!ran(r, 'classify') || CLASSES.indexOf(r.class) < 0) return stepErr(r, `classify ${n}`);
  r.n = n; r.attempt = attempt;
  log(`classify ${n}: ${r.class} (${r.rule}): ${(r.evidence || []).join(' | ').slice(0, 600)}`);
  return r;
}
const CLASSES = ['pass', 'harness_drift', 'not_port', 'unknown'];

const roleAgent = (phaseName, intro, inputs) => `You are the harness_porter. PHASE=${phaseName}.
First Read ${MK_WF_DIR}/roles/harness_porter.md and follow its instructions for PHASE=${phaseName}.
Do all filesystem/shell work yourself (Bash/Read/Write). ${intro}

## Inputs
${cfg(inputs)}

Return ONLY the structured JSON the role file specifies (a StructuredOutput tool is forced).`;

// An agent's hung-agent bound and retries within the seconds the wall budget has left.
const wallBound = (b) => {
  const left = Math.max(60000, Math.floor(Number(b && b.seconds_left) || 0) * 1000);
  const limit = AGENT_TIMEOUT_MS > 0 ? Math.min(AGENT_TIMEOUT_MS, left) : left;
  return { limit, retries: left >= 2 * limit ? AGENT_RETRIES : 1 };
};

async function budget(label) {
  const b = await runScript(label, 'Port', `${FP} budget --run ${shq(RUN)}` + sealArg());
  if (!ran(b, 'budget')) return stepErr(b, 'budget');
  return b;
}

async function classifierAgent(n, cls, bound) {
  const out = `${RUN}/round_${n}/agent_classification.json`;
  const r = await agentT(roleAgent('classify',
    'The rules could not classify this Freeze failure; decide from the logs and the framework source whether it is a harness / API drift (port) or not a port (framework cannot run the model, backend bug, numerics, infrastructure).',
    { RUN_DIR: RUN, CLASSIFICATION: cls.classification || `${RUN}/round_${n}/classification.json`,
      OUTCOME: cls.outcome || '', PROBE: cls.probe || '', SNAPSHOT_SCRIPTS: SNAP_SCRIPTS,
      FRAMEWORK: FRAMEWORK, FRAMEWORK_SRC: FRAMEWORK_SRC || '(none given: read the installed package)',
      AGENT_CLASSIFICATION_OUT: out }),
  { phase: 'Classify', label: `harness_porter:classify:${n}`, schema: CLASSIFIER_SCHEMA }, bound.limit, bound.retries);
  return r ? { r, out } : null;
}

async function main() {
  phase('Init');
  const ini = await runScript('init', 'Init', `${FP} init --run ${shq(RUN)} --repo ${shq(REPO)} --rev ${shq(REV)} ` +
    `--framework ${FRAMEWORK} --preset ${shq(PRESET)} --gpus ${GPUS} --max-rounds ${MAX_ROUNDS} --wall-hours ${WALL_HOURS} ` +
    `--scope ${SCOPE} --tool-scripts ${shq(TOOL)}` + (FACTS_REF ? ` --facts-ref ${shq(FACTS_REF)}` : '') +
    (FRAMEWORK_SRC ? ` --framework-src ${shq(FRAMEWORK_SRC)}` : '') + (CACHE_ROOT ? ` --cache-root ${shq(CACHE_ROOT)}` : '') +
    (PRUNE_CACHE ? ` --prune-cache ${shq(PRUNE_CACHE)}` : ''));
  if (ini && ini.already_initialised === true) {
    // never touch an existing run (it may hold a finished, handed-off port_result.json)
    FINAL = { status: 'port_failed', port_result: '', reason: 'error', review_required: false, workflow_dir: '', task_dir: '',
      why: `run_dir ${RUN} is already initialised; use a new run_dir (the existing run and its port_result.json are left untouched)` };
    log(`framework_port: port_failed (error): ${FINAL.why}`);
    return FINAL;
  }
  if (!ran(ini, 'init') || ini.ok !== true) return fail('error', `init: ${why(ini, 'init')}`);
  if (!ini.seal || !ini.tree) return fail('error', 'init returned no seal / accepted tree');
  HELD.seal = ini.seal;
  HELD.tree = ini.tree;
  const ALLOWED = ini.allowed_files || [];
  log(`init: snapshot ${ini.snapshot} @ ${String(ini.rev_sha || '').slice(0, 12)} (${SCOPE}); task ${ini.task_name}; ` +
    `max ${MAX_ROUNDS} round(s), ${WALL_HOURS} h`);

  let p = await probe(0);
  if (p.error) return failStep(p);
  let f = await freeze(0);
  if (f.error) return failStep(f);
  if (f.wall_exhausted) return fail('wall', 'the wall budget ran out during / before the first freeze');
  let lastN = 0;          // the last freeze index (the attempt every later classification of an empty round reads)
  let cls = await classifyAt(0, lastN);
  if (cls.error) return failStep(cls);
  let rounds = 0;         // porter rounds started (the driver's rounds_used is the authority; this is a second bound)
  let lastGuard = '';
  for (;;) {
    if (cls.class === 'unknown') {
      const b0 = await budget(`budget_classify_${cls.n}`);
      if (b0.error) return failStep(b0);
      if (!b0.ok && b0.why === 'wall') return fail('wall', `unclassified (${cls.rule}) and the wall budget is spent`);
      const ag = await classifierAgent(cls.n, cls, wallBound(b0));
      if (!ag) return fail('error', `the classifier agent returned nothing for round ${cls.n}`);
      const c2 = await classifyAt(cls.n, cls.attempt, ag.out);
      if (c2.error) return failStep(c2);
      cls = c2;
      if (cls.class === 'unknown') return fail('unknown', `unclassified after the classifier agent (${cls.rule}): ${(cls.evidence || []).join(' | ').slice(0, 800)}`);
    }
    if (cls.class === 'pass') return finish('ported', '', '', { n: cls.n, attempt: cls.attempt });
    if (cls.class === 'not_port') return fail('not_port', `${cls.rule}: ${(cls.evidence || []).join(' | ').slice(0, 800)}`);
    if (cls.class !== 'harness_drift') return fail('unknown', `class ${cls.class}`);

    const b = await budget(`budget_${rounds + 1}`);
    if (b.error) return failStep(b);
    if (!b.ok || rounds >= MAX_ROUNDS) {
      const reason = b.why === 'wall' ? 'wall' : 'rounds';
      return fail(reason, `harness drift not ported within the budget (${b.rounds_used}/${b.max_rounds} rounds, ${b.seconds_left} s left)`);
    }
    rounds += 1;
    const n = Math.max(rounds, intArg(b.rounds_used, 0, 0) + 1);
    phase('Port');
    const bound = wallBound(b);
    const porter = await agentT(roleAgent('port',
      `Round ${n} of at most ${MAX_ROUNDS}. Make the snapshot's harness meet the installed framework (classification ${cls.class}, rule ${cls.rule}).`,
      { RUN_DIR: RUN, ROUND: n, SNAPSHOT: SNAP, SNAPSHOT_SCRIPTS: SNAP_SCRIPTS, SCOPE: SCOPE, ALLOWED_FILES: ALLOWED,
        CLASSIFICATION: cls.classification || '', PROBE: cls.probe || '', OUTCOME: cls.outcome || '',
        PREVIOUS_GUARD: lastGuard || '(none)', FRAMEWORK: FRAMEWORK,
        FRAMEWORK_SRC: FRAMEWORK_SRC || '(none given: read the installed package source)',
        FACTS_REF: FACTS_REF || '(none)', NOTES: `${RUN}/round_${n}/notes.md`,
        DRIFT_EXPLAINED_OUT: `${RUN}/round_${n}/drift_explained.json`,
        GUARD_CHECK: `${PY} ${TOOL}/framework_port.py guard --run ${RUN} --round ${n} --dry-run`,
        EXEC_PREFIX: EXEC_PREFIX || '(none: run python3 / pytest directly)',
        TIME_LEFT_S: Math.floor(bound.limit / 1000),
        TOOL_SCRIPTS: TOOL }),
    { phase: 'Port', label: `harness_porter:port:${n}`, schema: PORTER_SCHEMA }, bound.limit, bound.retries);
    if (!porter) return fail('error', `the harness_porter returned nothing in round ${n}`);
    log(`port ${n}: ${(porter.changed_files || []).length} file(s) changed (confidence ${porter.confidence != null ? porter.confidence : '?'}): ` +
      `${str(porter.notes).slice(0, 400)}`);

    const g = await runScript(`guard_${n}`, 'Port', `${FP} guard --run ${shq(RUN)} --round ${n}` + sealArg() + treeArg());
    if (!ran(g, 'guard')) return failStep(stepErr(g, `guard ${n}`));
    lastGuard = `${RUN}/round_${n}/guard.json`;
    if (!g.accepted) {
      log(`guard ${n}: REJECTED (${(g.violations || []).map(v => `${v.rule} ${v.path}`).join('; ').slice(0, 600)}); the snapshot is restored; the round is spent.`);
      continue;
    }
    if (g.action === 'committed') {
      if (!g.tree) return fail('error', `guard ${n} accepted a change but returned no tree`);
      HELD.tree = g.tree;
    }
    if (g.action === 'empty' && !g.drift_explained) {
      log(`guard ${n}: the porter changed nothing and explained nothing; the round is spent.`);
      continue;
    }
    if (g.action !== 'empty') {
      p = await probe(n);
      if (p.error) return failStep(p);
      f = await freeze(n);
      if (f.error) return failStep(f);
      if (f.wall_exhausted) return fail('wall', `the wall budget ran out during / before the freeze of round ${n}`);
      lastN = n;
    }
    // an explanation-only round re-reads the last recorded attempt (an unfixed drift ends port_failed, never ported)
    const c = await classifyAt(n, lastN);
    if (c.error) return failStep(c);
    cls = c;
  }
}

let OUT;
try {
  OUT = await main();
} catch (e) {
  OUT = await fail('error', `framework_port.js threw: ${String(e && e.stack ? e.stack : e).slice(0, 1200)}`);
}
if (!OUT || (OUT.status !== 'ported' && OUT.status !== 'port_failed')) {
  OUT = { status: 'port_failed', port_result: RESULT_PATH, reason: 'error', why: 'no final status', review_required: false };
}
return {
  ...OUT,
  run_dir: RUN,
  snapshot: SNAP,
  validation_status: OUT.status,
};
