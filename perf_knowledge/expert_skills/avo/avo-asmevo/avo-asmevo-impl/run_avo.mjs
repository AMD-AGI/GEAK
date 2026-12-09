// ===========================================================================
// run_avo.mjs — standalone runtime shim for PerfSkills Workflows.
//
// **Canonical copy:** lives next to `avo_workflow.js` under
// `PerfSkills/avo-workflow/` (versioned with the engine). A thin forwarder may
// exist at the monorepo root (`avo_projects/run_avo.mjs`) for legacy launch scripts.
//
// PerfSkills' avo_workflow.js / team_workflow.js are NOT plain Node scripts:
// they rely on runtime-injected globals (args, agent, phase, log, pipeline)
// that the IDE "Workflow tool" normally provides. This shim supplies those
// primitives so the UNMODIFIED workflow runs from a normal terminal, with the
// agent() backend wired to the local headless Claude Code CLI (`claude -p`).
//
// Usage:
//   node run_avo.mjs <config.json>
// where config.json = { "scriptPath": "<abs avo_workflow.js>", "args": { ... } }
//
// Everything the workflow writes is governed by args.exp_root (logs land OUTSIDE
// PerfSkills). Per-agent raw transcripts are saved under <exp_root>/_shim_logs/.
// ===========================================================================

import fs from 'fs';
import { spawn, execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import path from 'node:path';

import {
  AGENT_TAG_VAR, agentLabelDefersReap, pidsWithTag, reapTagged,
  waitForTaggedIdle,
} from './lib/agent_reaper.mjs';
import {
  isAgentTimeout, isTransportFailure, transportBackoffMs,
} from './lib/agent_failure.mjs';
import {
  AGENT_DISALLOWED_TOOLS, agentBashTimeoutEnv, agentHeadlessEnv,
} from './lib/agent_env.mjs';
import { createLiveness, livenessIntervalMs, mergeHeartbeat } from './lib/liveness.mjs';
import { selectBestStructuredResult } from './lib/result_selection.mjs';
import { seedIgnoredWorkspaceArtifacts } from './lib/worktree_seed.mjs';

const { readFileSync, writeFileSync, appendFileSync, mkdirSync, rmSync, existsSync } = fs;

const NODE_MAJOR = Number(String(process.versions.node || '0').split('.')[0]);
if (!Number.isFinite(NODE_MAJOR) || NODE_MAJOR < 18) {
  console.error(`run_avo.mjs requires Node.js >= 18 (found ${process.versions.node || 'unknown'})`);
  process.exit(2);
}

// --- config ----------------------------------------------------------------
const cfgPath = process.argv[2];
const VALIDATE_ONLY = process.argv.includes('--validate-only');
if (!cfgPath) {
  console.error('usage: node run_avo.mjs <config.json> [--validate-only]');
  process.exit(2);
}
const CFG = JSON.parse(readFileSync(cfgPath, 'utf8'));
if (!CFG.scriptPath || !CFG.args) { console.error('config needs {scriptPath, args}'); process.exit(2); }
for (const [name, value] of [
  ['scriptPath', CFG.scriptPath],
  ['args.kernel_path', CFG.args.kernel_path],
  ['args.workflow_dir', CFG.args.workflow_dir],
]) {
  if (!value || !path.isAbsolute(String(value)) || !existsSync(String(value))) {
    console.error(`${name} must be an existing absolute path`);
    process.exit(2);
  }
}

// AsmEvo language gate (inverse of avo-source): binary (K0 code object) / asm only.
const TARGET_LANGUAGE = String(
  CFG.args.target_language || CFG.args.kernel_language || '').trim().toLowerCase();
const ASMEVO_TARGETS = new Set(['binary', 'asm', 'amdgcn', 'gcn']);
const IR_FLAG = ['ir_mode', 'ir_feedback']
  .some((key) => String(CFG.args[key] ?? '').toLowerCase() === 'true');
if (!ASMEVO_TARGETS.has(TARGET_LANGUAGE) || IR_FLAG) {
  console.error(`avo-asmevo supports target_language binary|asm only (got ${
    JSON.stringify(TARGET_LANGUAGE)}); use avo-source for source-level kernels`);
  process.exit(2);
}
const CAPTURE_DIR = String(CFG.args.capture_dir || CFG.args.geak_capture_dir || '');
if (!CAPTURE_DIR || !path.isAbsolute(CAPTURE_DIR)
    || !existsSync(path.join(CAPTURE_DIR, 'capture_complete'))) {
  console.error(`args.capture_dir must be an absolute, complete kerncap capture (got ${
    JSON.stringify(CAPTURE_DIR)}); AsmEvo has no synthetic-input fallback`);
  process.exit(2);
}

// <GEAK>/perf_knowledge/expert_skills/avo/avo-asmevo/avo-asmevo-impl -> <GEAK>
const DEFAULT_ROOT = path.resolve(path.dirname(CFG.scriptPath), '../../../../..');
const CLAUDE_HOME = CFG.claude_home || process.env.HOME || DEFAULT_ROOT;
const CLAUDE_BIN = CFG.claude_bin || 'claude';
const CLAUDE_MODEL = CFG.model || '';                       // '' = user's configured default
const AGENT_TIMEOUT_MS = parseInt(CFG.agent_timeout_ms || 2400000, 10); // 40 min/agent
const AGENT_RETRIES = parseInt(CFG.agent_retries != null ? CFG.agent_retries : 1, 10);
// An unreachable backend gets its own retry budget and backs off, so a transient API
// blip costs minutes instead of the whole run. Classification lives in lib so it can
// be unit-tested; see lib/agent_failure.mjs for why only some channels are consulted.
const AGENT_TRANSPORT_RETRIES = parseInt(
  CFG.agent_transport_retries != null ? CFG.agent_transport_retries : 6, 10);
const AGENT_TRANSPORT_BACKOFF_MS = parseInt(
  CFG.agent_transport_backoff_ms != null ? CFG.agent_transport_backoff_ms : 20000, 10);
const AGENT_TRANSPORT_BACKOFF_CAP_MS = parseInt(
  CFG.agent_transport_backoff_cap_ms != null ? CFG.agent_transport_backoff_cap_ms : 300000, 10);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// Default to this checkout instead of a site-specific mount. Set root_dir when
// the kernel/capture intentionally lives outside the GEAK repository.
const ROOT_DIR = CFG.root_dir || CFG.args.root_dir || DEFAULT_ROOT; // cwd + --add-dir scope

const EXP_ROOT = String(CFG.args.exp_root || `${DEFAULT_ROOT}-runs/avo-asmevo`).replace(/\/+$/, '');
if (VALIDATE_ONLY) {
  console.log(JSON.stringify({
    status: 'ok',
    entrypoint: 'run_avo.mjs',
    engine: 'avo-asmevo',
    scriptPath: CFG.scriptPath,
    kernel_path: CFG.args.kernel_path,
    capture_dir: CAPTURE_DIR,
    target_language: TARGET_LANGUAGE,
    workflow_dir: CFG.args.workflow_dir,
    asm_workflow_dir: CFG.args.asm_workflow_dir || '',
    exp_root: EXP_ROOT,
    operator: CFG.args.operator || 'team',
    start_policy: CFG.args.start_policy || 'diverse',
    launched: false,
  }, null, 2));
  process.exit(0);
}
const SHIM_LOGS = `${EXP_ROOT}/_shim_logs`;
mkdirSync(SHIM_LOGS, { recursive: true });

const startedAt = Date.now();
const ts = () => new Date().toISOString().replace(/[:.]/g, '-');
const slug = (s) => String(s || 'agent').replace(/[^a-zA-Z0-9_.-]+/g, '_').slice(0, 80);

// --- injected primitives ----------------------------------------------------
globalThis.args = CFG.args;
const LIVENESS = createLiveness({
  intervalMs: livenessIntervalMs({ env: process.env, config: CFG }),
});
LIVENESS.start();

globalThis.log = (m) => console.log(`[avo +${((Date.now() - startedAt) / 1000).toFixed(0)}s] ${m}`);
globalThis.phase = (n) => {
  console.log(`\n========== PHASE: ${n} ==========`);
  LIVENESS.setPhase(n);
};
// registerAvoHeartbeatDir(stateDir): lets the workflow name avo_state before
// the first loop-boundary sync so Setup/Benchmark/Seed are covered too.
globalThis.registerAvoHeartbeatDir = (stateDir) => {
  LIVENESS.setStateDir(stateDir);
  return true;
};
// Why the last agent(label) call returned null, so the workflow can tell a dead
// backend from a rig that cannot measure. Keyed by label because the Evolve fan-out
// runs several agents concurrently and a single global would race between them.
const AGENT_FAILURES = new Map();
globalThis.agentFailure = (label) => AGENT_FAILURES.get(label) || null;

// pipeline(items, ...stages): run each item's stages sequentially, all items
// concurrently (GPU contention is serialized by the roles' gpu_lock.sh).
// Every item is awaited to completion even when one rejects: the caller's step
// teardown prunes ALL non-main worktrees, so returning while siblings are still
// building would delete the directories they are working in.
globalThis.pipeline = async (items, ...stages) => {
  const settled = await Promise.allSettled((items || []).map((it) =>
    stages.reduce((p, fn) => p.then((v) => fn(v)), Promise.resolve(it))));
  const failed = settled.find((r) => r.status === 'rejected');
  if (failed) throw failed.reason;
  return settled.map((r) => r.value);
};

// recordAttempt(stateDir, rec): DETERMINISTIC backstop for the AVO attempt ledger.
// The workflow records EVERY attempt (incl. failures) here so the full search
// trajectory is durable WITHOUT depending on an LLM role running a shell command.
// The workflow guards every call with `typeof recordAttempt === 'function'`, so it
// is inert under a Workflow runtime that does not provide this primitive (there the
// variation_engineer role self-records instead). Best-effort: never throws.
globalThis.recordAttempt = (stateDir, rec) => {
  try {
    if (!stateDir) return false;
    mkdirSync(stateDir, { recursive: true });
    const line = JSON.stringify({ ts: Date.now() / 1000, source: 'runtime', ...(rec || {}) });
    appendFileSync(path.join(stateDir, 'attempts.jsonl'), line + '\n');
    return true;
  } catch { return false; }
};

// recordSupervision(stateDir, directive): DETERMINISTIC supervisor audit log. The
// orchestrator owns this append so the `ts` is a REAL wall-clock stamp (the LLM-self-
// appended variant sometimes emitted a hallucinated epoch — observed a 2026-06-09 line
// inside a 2026-06-17 run). Same {ts, directive} shape avo_lineage.py resume expects.
// Best-effort: never throws. Inert when absent (then the supervisor role self-appends).
globalThis.recordSupervision = (stateDir, directive) => {
  try {
    if (!stateDir) return false;
    mkdirSync(stateDir, { recursive: true });
    const line = JSON.stringify({ ts: Date.now() / 1000, source: 'runtime', directive: directive || {} });
    appendFileSync(path.join(stateDir, 'supervisor_log.jsonl'), line + '\n');
    return true;
  } catch { return false; }
};

// syncAvoHeartbeat(stateDir, fields): DETERMINISTIC merge into avo_state/heartbeat.json.
// The orchestrator calls this at the end of each Evolve loop iteration (and on supervisor
// / escalate) so `step` matches the JS loop counter — authoritative vs per-role bash
// heartbeat that could fire mid-step or use a mismatched step index. Inert when absent.
globalThis.syncAvoHeartbeat = (stateDir, fields) => {
  if (!stateDir || !fields || typeof fields !== 'object') return false;
  LIVENESS.setStateDir(stateDir);
  const at = Date.now();
  return mergeHeartbeat(stateDir, {
    ...LIVENESS.snapshot(),
    ...fields,
    ts: at / 1000,
    iso: new Date(at).toISOString(),
    last_progress_ts: at / 1000,
  });
};

// pruneWorktrees(avoRepo, under, opts): DETERMINISTIC per-step worktree teardown. The
// orchestrator owns the worktree lifecycle here, so a step's scratch worktrees are
// reclaimed even when an LLM role forgot to (or errored before) removing its own —
// without depending on the LLM running a shell command. The main avo_repo is NEVER
// touched. Two modes:
//   • opts.all === true  → remove EVERY registered worktree except the main repo. Safe
//     because the evolve loop is strictly sequential (team fan-out is awaited within one
//     iteration), so at a step's teardown every non-main worktree is this-step garbage —
//     INCLUDING ones an LLM mis-created at the wrong path (git registers them by absolute
//     path, so they are caught no matter where they landed).
//   • otherwise          → remove only worktrees registered under the `under` prefix(es).
// Best-effort: never throws. Returns the count of worktrees removed; when
// opts.removedPaths is an array, each removed path is appended to it.
const FALLBACK_WORKTREES = new Set();
globalThis.pruneWorktrees = (avoRepo, under, opts = {}) => {
  let removed = 0;
  const removedPaths = Array.isArray(opts && opts.removedPaths) ? opts.removedPaths : null;
  try {
    if (!avoRepo) return 0;
    const all = !!(opts && opts.all);
    const prefixes = (Array.isArray(under) ? under : [under]).filter(Boolean).map(String);
    if (!all && !prefixes.length) return 0;
    const git = (a) => execFileSync(
      'git', ['-c', `safe.directory=${avoRepo}`, '-C', avoRepo, ...a],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
    try { git(['worktree', 'prune']); } catch { /* */ }
    let list = '';
    try { list = git(['worktree', 'list', '--porcelain']); } catch { /* */ }
    for (const line of list.split('\n')) {
      if (!line.startsWith('worktree ')) continue;
      const wt = line.slice('worktree '.length).trim();
      if (!wt || wt === avoRepo) continue;                       // never remove the main repo
      if (!all && !prefixes.some((p) => wt === p || wt.startsWith(p))) continue;
      try { git(['worktree', 'remove', '--force', wt]); } catch { /* */ }
      try { rmSync(wt, { recursive: true, force: true }); } catch { /* */ }
      removed++;
      if (removedPaths) removedPaths.push(wt);
    }
    for (const wt of [...FALLBACK_WORKTREES]) {
      if (!all && !prefixes.some((p) => wt === p || wt.startsWith(p))) continue;
      try { rmSync(wt, { recursive: true, force: true }); } catch { continue; }
      FALLBACK_WORKTREES.delete(wt);
      removed++;
      if (removedPaths) removedPaths.push(wt);
    }
    try { git(['worktree', 'prune']); } catch { /* */ }
  } catch { /* best-effort */ }
  return removed;
};

// addWorktree(avoRepo, wsPath, ref): DETERMINISTIC workspace creation (Layer 3). The
// orchestrator pre-creates each step's primary workspace at a FIXED absolute path and
// the ROLE just `cd`s in — so the LLM never runs `git worktree add` for the primary
// workspace and can no longer mis-place it (the wrong-path failure mode). Clears any
// stale dir first, falls back to a plain copy+checkout if `worktree add` fails (e.g.
// shared object-store quirks), and strips ephemeral build dirs. Best-effort: returns
// the absolute workspace path on success, or null (then the role self-creates).
globalThis.addWorktree = (avoRepo, wsPath, ref) => {
  let git = null;
  try {
    if (!avoRepo || !wsPath || !ref) return null;
    git = (a) => execFileSync('git', ['-C', avoRepo, ...a], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
    try { git(['worktree', 'remove', '--force', wsPath]); } catch { /* */ }
    try { rmSync(wsPath, { recursive: true, force: true }); } catch { /* */ }
    FALLBACK_WORKTREES.delete(wsPath);
    mkdirSync(path.dirname(wsPath), { recursive: true });
    try {
      git(['worktree', 'add', '-f', '--detach', wsPath, ref]);
    } catch {
      mkdirSync(wsPath, { recursive: true });
      execFileSync('cp', ['-r', `${avoRepo}/.`, wsPath], { stdio: 'ignore' });
      execFileSync('git', ['-C', wsPath, 'checkout', '-f', ref], { stdio: 'ignore' });
      FALLBACK_WORKTREES.add(wsPath);
    }
    for (const d of ['build', '__pycache__', '.torch_ext']) {
      try { rmSync(path.join(wsPath, d), { recursive: true, force: true }); } catch { /* */ }
    }
    seedIgnoredWorkspaceArtifacts(avoRepo, wsPath);
    return wsPath;
  } catch {
    if (git) {
      try { git(['worktree', 'remove', '--force', wsPath]); } catch { /* */ }
    }
    try { rmSync(wsPath, { recursive: true, force: true }); } catch { /* */ }
    FALLBACK_WORKTREES.delete(wsPath);
    return null;
  }
};

// --- JSON extraction from a possibly-chatty final message -------------------
function extractJson(text) {
  if (text == null) return null;
  const s = String(text).trim();
  try { return JSON.parse(s); } catch { /* fall through */ }
  // strip ```json fences
  const fence = s.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fence) { try { return JSON.parse(fence[1].trim()); } catch { /* */ } }
  // balanced-brace scan for the last top-level {...}
  let depth = 0, start = -1, inStr = false, esc = false, best = null;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (inStr) { if (esc) esc = false; else if (c === '\\') esc = true; else if (c === '"') inStr = false; continue; }
    if (c === '"') inStr = true;
    else if (c === '{') { if (depth === 0) start = i; depth++; }
    else if (c === '}') { depth--; if (depth === 0 && start >= 0) { const cand = s.slice(start, i + 1); try { best = JSON.parse(cand); } catch { /* */ } } }
  }
  return best;
}

// One-line summary of a tool_use event (fine-grained progress without the noise).
function fmtToolUse(name, input) {
  try {
    if (name === 'Bash' && input && input.command) {
      const c = String(input.command).replace(/\s+/g, ' ').trim();
      return `Bash: ${c.slice(0, 90)}${c.length > 90 ? '…' : ''}`;
    }
    if (input && input.file_path) return `${name}: …/${String(input.file_path).split('/').slice(-2).join('/')}`;
    if (name === 'Grep' && input && input.pattern) return `Grep: ${String(input.pattern).slice(0, 60)}`;
    return name || 'tool';
  } catch { return name || 'tool'; }
}

// Agents run in their own process groups (see `detached` below), so they no longer
// inherit the terminal's Ctrl-C. Track them and tear the groups down ourselves.
const LIVE_AGENT_PGIDS = new Set();
const LIVE_AGENT_TAGS = new Set();
let agentTagSeq = 0;
let shuttingDown = false;
const shutdownAgents = (signal) => {
  if (shuttingDown) return;
  shuttingDown = true;
  for (const pgid of LIVE_AGENT_PGIDS) {
    try { process.kill(-pgid, signal); } catch { /* already gone */ }
  }
  // Ctrl-C must not leave a worker's background loop holding a GPU. This runs
  // inside an 'exit' handler too, so it signals once rather than escalating later.
  for (const tag of LIVE_AGENT_TAGS) {
    for (const pid of pidsWithTag(tag)) {
      try { process.kill(pid, signal); } catch { /* already gone */ }
    }
  }
};
for (const sig of ['SIGINT', 'SIGTERM', 'SIGHUP']) {
  process.on(sig, () => { shutdownAgents('SIGKILL'); process.exit(130); });
}
process.on('exit', () => shutdownAgents('SIGKILL'));

// Streaming spawn: parse the NDJSON event stream so the round shows EACH tool call
// live + a periodic liveness ticker (instead of one line per finished agent). Falls
// back gracefully: if no `result` event arrives, the raw stream is still captured.
function spawnClaude(prompt, label, timeoutMs = AGENT_TIMEOUT_MS, extraEnv = {}) {
  const release = LIVENESS.agentStarted(label);
  return spawnClaudeProcess(prompt, label, timeoutMs, extraEnv).finally(release);
}

function spawnClaudeProcess(prompt, label, timeoutMs, extraEnv = {}) {
  return new Promise((resolve) => {
    const a = ['--print', '--output-format', 'stream-json', '--verbose',
      '--dangerously-skip-permissions', '--add-dir', ROOT_DIR, '--add-dir', '/tmp',
      '--disallowedTools', ...AGENT_DISALLOWED_TOOLS];
    if (CLAUDE_MODEL) a.push('--model', CLAUDE_MODEL);
    const tag = `${process.pid}-${++agentTagSeq}-${Math.random().toString(36).slice(2, 10)}`;
    LIVE_AGENT_TAGS.add(tag);
    const effectiveTimeoutMs = Math.max(1, Math.min(
      AGENT_TIMEOUT_MS, Number(timeoutMs) || AGENT_TIMEOUT_MS));
    const child = spawn(CLAUDE_BIN, a, {
      cwd: ROOT_DIR,
      // IS_SANDBOX=1 lets --dangerously-skip-permissions run as root (this dev box).
      env: {
        ...process.env,
        ...agentBashTimeoutEnv(effectiveTimeoutMs, {
          env: process.env, config: CFG, formal: agentLabelDefersReap(label),
        }),
        ...agentHeadlessEnv(),
        // AsmEvo: formal paired-ABBA evidence is produced only by the orchestrator
        // (lib/formal_control.runFormalRetest, which sets this to 0 for its own
        // child). No agent may start asm_formal_retest.sh / asm_verify.sh --formal.
        GEAK_FORMAL_RETEST_FORBIDDEN: '1',
        ...extraEnv,
        HOME: CLAUDE_HOME, IS_SANDBOX: '1', [AGENT_TAG_VAR]: tag,
      },
      stdio: ['pipe', 'pipe', 'pipe'],
      // Own process group: on timeout the agent's GPU grandchildren (benchmark
      // binaries, rocprof) must die with it, or they contaminate every later
      // measurement and keep holding the GPU lock.
      detached: true,
    });
    LIVE_AGENT_PGIDS.add(child.pid);
    const t0 = Date.now();
    let raw = '', err = '', buf = '';
    let resultText = null, costUsd = null, isError = false, nTools = 0, done = false;
    const resultTexts = [];
    let childExited = false;
    const el = () => ((Date.now() - startedAt) / 1000).toFixed(0);
    const since = () => ((Date.now() - t0) / 1000).toFixed(0);
    const prog = (m) => console.log(`[avo +${el()}s]   · ${label}: ${m}`);

    const handleEvent = (ev) => {
      if (!ev || typeof ev !== 'object') return;
      if (ev.type === 'assistant' && ev.message && Array.isArray(ev.message.content)) {
        for (const b of ev.message.content) {
          if (b.type === 'tool_use') { nTools++; prog(`⛏ ${fmtToolUse(b.name, b.input)}`); }
          else if (b.type === 'text' && b.text && b.text.trim()) {
            const t = b.text.replace(/\s+/g, ' ').trim();
            prog(`💭 ${t.slice(0, 120)}${t.length > 120 ? '…' : ''}`);
          }
        }
      } else if (ev.type === 'result') {
        if (typeof ev.result === 'string') {
          resultText = ev.result;
          resultTexts.push(ev.result);
        }
        if (typeof ev.total_cost_usd === 'number') costUsd = ev.total_cost_usd;
        isError = !!ev.is_error;
      }
    };

    child.stdout.on('data', (d) => {
      raw += d; buf += d;
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (line) { try { handleEvent(JSON.parse(line)); } catch { /* partial/non-json */ } }
      }
    });
    child.stderr.on('data', (d) => { err += d; });

    const ticker = setInterval(() => prog(`… running (${since()}s, ${nTools} tool calls)`), 60000);
    const deferReap = agentLabelDefersReap(label);
    const finish = (res) => {
      if (done) return;
      done = true;
      clearInterval(ticker); clearTimeout(timer);
      LIVE_AGENT_PGIDS.delete(child.pid);
      const finalize = async () => {
        // Director formal retests are often backgrounded; wait for tagged
        // descendants before reap so we do not SIGTERM a live paired-ABBA
        // session (exit -15 → infrastructure_unhealthy / ENOENT ingest).
        if (deferReap) {
          const idle = await waitForTaggedIdle(tag, {
            deadlineMs: Date.now() + Math.max(5_000, effectiveTimeoutMs),
            pollMs: 2000,
          });
          if (!idle.idle) {
            prog(`⚠ formal descendants still running after wait `
              + `(${idle.remaining} pid(s)); reaping`);
          } else if (idle.waitedMs > 2000) {
            prog(`formal descendants settled after `
              + `${Math.round(idle.waitedMs / 1000)}s`);
          }
        }
        const escaped = reapTagged(tag);
        LIVE_AGENT_TAGS.delete(tag);
        if (escaped) {
          prog(`⚠ reaped ${escaped} background process(es) the agent left running`);
        }
        resolve({ ...res, resultTexts: resultTexts.slice() });
      };
      finalize().catch((error) => {
        try { reapTagged(tag); } catch { /* best-effort */ }
        LIVE_AGENT_TAGS.delete(tag);
        resolve({
          ...res,
          resultTexts: resultTexts.slice(),
          ok: false,
          err: `${res.err || ''}\n[shim] deferred-reap failed: ${error}`,
        });
      });
    };
    // Only ever signal the group while the child is known to be alive: once Node
    // reaps it the pid (== pgid) can be recycled by an unrelated process.
    const killTree = (signal) => {
      if (childExited) return;
      try { process.kill(-child.pid, signal); } catch { /* group already gone */ }
    };
    const timer = setTimeout(() => {
      killTree('SIGTERM');
      setTimeout(() => killTree('SIGKILL'), 5000).unref();
      finish({ ok: false, raw, err: err + '\n[shim] TIMEOUT', resultText, costUsd, nTools });
    }, effectiveTimeoutMs);
    child.on('exit', () => { childExited = true; });
    child.on('error', (e) => finish({ ok: false, raw, err: String(e), resultText, costUsd, nTools }));
    child.on('close', (code) => finish({ ok: code === 0 && !isError, code, raw, err, resultText, costUsd, nTools }));
    child.stdin.write(prompt); child.stdin.end();
  });
}

// agent(prompt, {phase, label, schema}) -> parsed JSON object (or null).
globalThis.agent = async (prompt, opts = {}) => {
  const label = opts.label || opts.phase || 'agent';
  const required = (opts.schema && Array.isArray(opts.schema.required)) ? opts.schema.required : [];
  const contract = `

## OUTPUT CONTRACT (headless automation — read carefully)
You are running UNATTENDED in an automated workflow. Perform ALL work described
above yourself using your Bash / Read / Write / Edit tools (build, run on GPU,
measure, write files). Do not ask for confirmation.
When completely finished, your FINAL message MUST be EXACTLY ONE JSON object and
NOTHING else: no markdown code fences, no prose, no explanation before or after.
${required.length ? `It MUST include at least these keys: ${required.join(', ')}.` : ''}
Conform to the JSON shape the role file specifies.`;

  let contractAttempts = 0;   // reachable agent, but the output contract was broken
  let outageAttempts = 0;     // the agent CLI never reached the backend
  const hardDeadlineMs = Number(opts.deadline_ms || 0);
  for (let attempt = 0; ; attempt++) {
    if (hardDeadlineMs > 0 && Date.now() >= hardDeadlineMs) {
      globalThis.log(`✗ ${label} — absolute workflow deadline exhausted`);
      return null;
    }
    const t0 = Date.now();
    const fullPrompt = prompt + contract + (contractAttempts > 0
      ? `\n\n[RETRY ${contractAttempts}] Your previous output was not a single valid JSON object with the required keys. Output ONLY the JSON object now.`
      : '');
    const remainingMs = hardDeadlineMs > 0
      ? Math.max(1, hardDeadlineMs - Date.now())
      : Number(opts.timeout_ms || AGENT_TIMEOUT_MS);
    const r = await spawnClaude(fullPrompt, label, remainingMs, opts.env || {});
    const dt = ((Date.now() - t0) / 1000).toFixed(0);

    // A late task notification may trigger an abbreviated second result after a
    // complete contract. Select the most schema-complete result instead of
    // blindly trusting the last event.
    const resultCandidates = Array.isArray(r.resultTexts) && r.resultTexts.length
      ? r.resultTexts
      : [r.resultText != null ? r.resultText : r.raw];
    const selected = selectBestStructuredResult(
      resultCandidates, opts.schema || {}, extractJson);
    const resultText = selected
      ? selected.text
      : (r.resultText != null ? r.resultText : r.raw);
    const parsed = selected ? selected.parsed : extractJson(resultText);

    const logFile = `${SHIM_LOGS}/${ts()}__${slug(label)}__try${attempt}.json`;
    try {
      writeFileSync(logFile, JSON.stringify({
        label, attempt, ok: r.ok, code: r.code, seconds: Number(dt),
        cost_usd: r.costUsd, tool_calls: r.nTools, parsed_ok: !!parsed,
        result_event_count: resultCandidates.length,
        selected_result_index: selected ? selected.index : null,
        result_text: resultText, raw_tail: (r.raw || '').slice(-4000),
        stderr_tail: (r.err || '').slice(-2000),
      }, null, 2));
    } catch { /* */ }

    const missing = required.filter((k) => !parsed || !(k in parsed));
    if (parsed && missing.length === 0) {
      globalThis.log(`✓ ${label} (${dt}s, ${r.nTools} tools${typeof r.costUsd === 'number' ? `, $${r.costUsd.toFixed(3)}` : ''})`);
      AGENT_FAILURES.delete(label);
      return parsed;
    }
    const why = !parsed ? 'no JSON parsed' : `missing keys: ${missing.join(',')}`;
    const outage = isTransportFailure(r, parsed);
    const timeout = isAgentTimeout(r);
    // Director precommit/final/validate: formal harness was awaited before reap.
    // Do not contract-retry (that relaunches another formal), including on agent
    // wall-clock timeout — disk ingest recovers once the report lands.
    if (!outage && agentLabelDefersReap(label)) {
      globalThis.log(`✗ ${label} (${dt}s, ${r.nTools} tools) — ${
        timeout ? 'agent wall-clock timeout / ' : ''}${why}; `
        + `deferring to on-disk formal report (see ${logFile})`);
      AGENT_FAILURES.set(label, {
        kind: timeout ? 'timeout' : 'contract',
        detail: `${timeout ? 'timeout; ' : ''}${why}; formal report ingest may still succeed`,
        at: Date.now(),
      });
      return null;
    }
    if (outage && outageAttempts < AGENT_TRANSPORT_RETRIES) {
      outageAttempts++;
      const wait = transportBackoffMs(
        outageAttempts, AGENT_TRANSPORT_BACKOFF_MS, AGENT_TRANSPORT_BACKOFF_CAP_MS);
      const boundedWait = hardDeadlineMs > 0
        ? Math.min(wait, Math.max(0, hardDeadlineMs - Date.now()))
        : wait;
      globalThis.log(`✗ ${label} (${dt}s, ${r.nTools} tools) — agent backend unreachable; `
        + `waiting ${Math.round(boundedWait / 1000)}s then retry ${outageAttempts}/${AGENT_TRANSPORT_RETRIES} (see ${logFile})`);
      if (boundedWait > 0) await sleep(boundedWait);
      continue;
    }
    if (!outage && contractAttempts < AGENT_RETRIES) {
      contractAttempts++;
      globalThis.log(`✗ ${label} (${dt}s, ${r.nTools} tools) — ${
        timeout ? 'agent wall-clock timeout' : why}; retrying (see ${logFile})`);
      continue;
    }
    globalThis.log(`✗ ${label} (${dt}s, ${r.nTools} tools) — ${
      timeout ? 'agent wall-clock timeout' : why}; giving up`
      + `${outage ? ` after ${outageAttempts} backoff retries (agent backend unreachable)` : ''} (see ${logFile})`);
    AGENT_FAILURES.set(label, {
      kind: outage ? 'transport' : (timeout ? 'timeout' : 'contract'),
      detail: timeout ? `agent exceeded ${AGENT_TIMEOUT_MS}ms` : why,
      at: Date.now(),
    });
    return null;
  }
};

// --- transform the workflow source into an injectable async-function body ---
// The PerfSkills Workflow runtime wraps the script body in an async function with
// (args, agent, phase, log, pipeline) as params — that is why the file legally has
// BOTH top-level `import`/`export` AND a top-level `return`. We reproduce that: turn
// the 4 relative `import { ... } from './lib/x'` into `const { ... } = await
// import('file://abs/lib/x')`, strip `export `, then run the rest in an AsyncFunction.
function transformWorkflow(src, scriptPath) {
  const scriptDir = path.dirname(scriptPath);
  let s = src.replace(
    /^[ \t]*import\s+\{([^}]*)\}\s+from\s+['"](\.[^'"]+)['"];?[ \t]*$/gm,
    (_m, names, spec) => {
      const destructure = names.replace(/\bas\b/g, ':');          // `x as y` -> `x : y`
      const url = pathToFileURL(path.resolve(scriptDir, spec)).href;
      return `const {${destructure}} = await import(${JSON.stringify(url)});`;
    });
  // Native Workflow metadata is first, so newer workflow
  // sources load their sibling helpers with dynamic import() after meta. Make
  // those specifiers absolute before injecting the source into AsyncFunction.
  s = s.replace(
    /import\(\s*(['"])(\.[^'"]+)\1\s*\)/g,
    (_m, _quote, spec) => `import(${JSON.stringify(
      pathToFileURL(path.resolve(scriptDir, spec)).href)})`);
  s = s.replace(/^([ \t]*)export\s+/gm, '$1');                     // `export const meta` -> `const meta`
  return s;
}

async function runWorkflow() {
  console.log(`[shim] launching ${CFG.scriptPath}`);
  console.log(`[shim] exp_root=${EXP_ROOT}  shim_logs=${SHIM_LOGS}`);
  console.log(`[shim] claude=${CLAUDE_BIN} HOME=${CLAUDE_HOME} model=${CLAUDE_MODEL || '(default)'}`);
  try {
    const src = readFileSync(CFG.scriptPath, 'utf8');
    const body = transformWorkflow(src, CFG.scriptPath);
    const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
    const fn = new AsyncFunction('args', 'agent', 'phase', 'log', 'pipeline', body);
    const result = await fn(globalThis.args, globalThis.agent, globalThis.phase, globalThis.log, globalThis.pipeline);
    const summaryPath = `${SHIM_LOGS}/result.json`;
    const persistedResult = {
      ...(result && typeof result === 'object' ? result : {}),
      _shim_run_id: CFG.run_id || '',
    };
    try { writeFileSync(summaryPath, JSON.stringify(persistedResult, null, 2)); } catch { /* */ }
    console.log('\n[shim] workflow finished. Result contract:');
    console.log(JSON.stringify(persistedResult, null, 2));
    console.log(`[shim] (also saved to ${summaryPath})`);
  } catch (e) {
    console.error(`\n[shim] workflow threw: ${e && e.stack ? e.stack : e}`);
    const summaryPath = `${SHIM_LOGS}/result.json`;
    const failure = {
      engine: 'avo-asmevo',
      validation_status: 'workflow_error',
      error: String(e && e.stack ? e.stack : e),
      failed_at: new Date().toISOString(),
      _shim_run_id: CFG.run_id || '',
    };
    try { writeFileSync(summaryPath, JSON.stringify(failure, null, 2)); } catch { /* */ }
    process.exitCode = 1;
  }
}
runWorkflow();
