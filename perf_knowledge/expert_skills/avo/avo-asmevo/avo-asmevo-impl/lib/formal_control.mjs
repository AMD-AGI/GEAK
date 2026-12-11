import { spawn, spawnSync } from 'node:child_process';
import {
  cpSync, existsSync, readFileSync, realpathSync, renameSync, rmSync, statSync,
  writeFileSync,
} from 'node:fs';
import {
  basename, dirname, isAbsolute, join, relative, resolve, sep,
} from 'node:path';

const SUCCESS_STATUSES = new Set([
  'accepted', 'no_significant_gain', 'unstable',
]);

// ASM/IR formal sessions are run only by the orchestrator: a director agent's
// Bash call is bounded by its own timeout and would be killed mid-replay by a
// long multi-GPU failover. Director agents get this variable; the retest and
// verify scripts refuse paired-ABBA sessions while it is set.
export const FORMAL_RETEST_FORBIDDEN_VAR = 'GEAK_FORMAL_RETEST_FORBIDDEN';

// Source formal reports written by scripts/source_paired_formal.py. When the
// orchestrator owns Source formal, a report without this producer is never
// commit evidence, whoever wrote it.
export const SOURCE_FORMAL_PRODUCER = 'avo_source_paired_formal_v1';
const SOURCE_TERMINAL_STATUSES = new Set([...SUCCESS_STATUSES, 'correctness_failed']);

/**
 * Source formal is orchestrator-owned only when a GEAK task contract was
 * resolved; without one the Director's COMMANDMENT harness remains the runner.
 */
export function orchestratorOwnsFormal(formalEvidenceMode, languageMode, sourceContract = null) {
  if (!formalEvidenceMode) return false;
  const mode = String(languageMode || '').toLowerCase();
  if (mode === 'source') return !!sourceContract;
  return ['asm', 'ir', 'hip', 'triton'].includes(mode);
}

/** Flat GEAK config.yaml keys: `key: scalar` and `key:` followed by `- item`. */
export function parseGeakTaskConfig(text) {
  const out = {};
  let key = null;
  for (const raw of String(text || '').split(/\r?\n/)) {
    const line = raw.replace(/\s+$/, '');
    if (!line.trim() || line.trimStart().startsWith('#')) continue;
    if (!/^[\s-]/.test(line)) {
      const index = line.indexOf(':');
      key = (index < 0 ? line : line.slice(0, index)).trim();
      const value = index < 0 ? '' : line.slice(index + 1).trim();
      out[key] = value ? value.replace(/^(['"])(.*)\1$/, '$2') : [];
    } else if (line.startsWith('- ') && Array.isArray(out[key])) {
      out[key].push(line.slice(2).trim().replace(/^(['"])(.*)\1$/, '$2'));
    }
  }
  return out;
}

const isWithinPath = (root, path) => {
  const rel = relative(root, path);
  return rel === '' || (rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel));
};

const readTaskContract = (taskDir) => {
  const configPath = join(taskDir, 'config.yaml');
  if (!existsSync(configPath)) return null;
  const config = parseGeakTaskConfig(readFileSync(configPath, 'utf8'));
  const list = (name) => {
    const value = config[name];
    return (Array.isArray(value) ? value : (value ? [value] : []))
      .map((item) => String(item).trim()).filter(Boolean);
  };
  const sources = list('source_file_path');
  if (sources.length !== 1 || isAbsolute(sources[0])
      || sources[0].split(/[\\/]/).includes('..')) {
    throw new Error(`${configPath} must name exactly one task-relative source_file_path`);
  }
  if (list('correctness_command').length !== 1 || list('performance_command').length !== 1) {
    throw new Error(`${configPath} must have one correctness and one performance command`);
  }
  return { taskDir: realpathSync(taskDir), sourceFilePath: sources[0] };
};

const COMMANDMENT_ISOLATION_MARKER = '<!-- avo-task-isolation -->';
const AGENT_TASK_COPY_IGNORED = new Set([
  'build', '__pycache__', '.git', '.torch_ext', '.rocprofv3',
]);

/**
 * Private copy of the GEAK task for agent measurements.
 * COMMANDMENTs install candidates into the task's editable source file; in the
 * shared task that file is the campaign's true original, so agents get this
 * copy (and an env script mapped into it) instead.
 */
export function prepareAgentTaskCopy({ taskDir, evalDir, envScript = '' }) {
  const shared = resolve(String(taskDir));
  const copy = join(resolve(String(evalDir)), 'geak_task');
  if (!existsSync(join(copy, 'config.yaml'))) {
    const staging = `${copy}.staging-${process.pid}`;
    rmSync(staging, { recursive: true, force: true });
    cpSync(shared, staging, {
      recursive: true,
      filter: (src) => resolve(src) === shared || !AGENT_TASK_COPY_IGNORED.has(basename(src)),
    });
    rmSync(copy, { recursive: true, force: true });
    renameSync(staging, copy);
  }
  const script = String(envScript || '').trim();
  const mapped = script && isWithinPath(shared, resolve(script))
    ? join(copy, relative(shared, resolve(script))) : script;
  return { taskDir: copy, envScript: mapped };
}

/**
 * Point every shared-task path in the COMMANDMENT at the private task copy.
 * The COMMANDMENT is agent-written (and survives resume), so the instruction to
 * use the copy is enforced here rather than trusted. Returns the rewrite count.
 */
export function rebindCommandmentTaskDir(commandmentPath, sharedTaskDir, agentTaskDir) {
  if (isWithinPath(resolve(String(sharedTaskDir)), resolve(String(agentTaskDir)))) {
    throw new Error('task isolation: the private task copy must live outside the shared task dir');
  }
  if (!existsSync(commandmentPath)) return 0;
  const text = readFileSync(commandmentPath, 'utf8');
  const given = resolve(String(sharedTaskDir));
  const aliases = [...new Set([given, existsSync(given) ? realpathSync(given) : given])]
    .sort((a, b) => b.length - a.length)
    .map((path) => path.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  let count = 0;
  let rebound = text.replace(
    new RegExp(`(?:${aliases.join('|')})(?=[/\\s'"\`)\\]:;,]|$)`, 'gm'),
    () => { count += 1; return String(agentTaskDir); });
  if (!rebound.includes(COMMANDMENT_ISOLATION_MARKER)) {
    // No shared path here, so a resumed rebind leaves the note untouched.
    rebound += `\n\n${COMMANDMENT_ISOLATION_MARKER}\n## Task isolation (orchestrator)\n`
      + `Every task path above was bound to this run's private GEAK task copy \`${
        agentTaskDir}\`. Run all correctness/benchmark/profile commands there; the `
      + 'shared GEAK task directory holds the campaign\'s true original and must never '
      + 'be written.\n';
  }
  if (rebound !== text) {
    const staging = `${commandmentPath}.rebind-${process.pid}`;
    writeFileSync(staging, rebound);
    renameSync(staging, commandmentPath);
  }
  return count;
}

/**
 * Resolve the GEAK task contract and the true-original baseline file for an
 * orchestrator-owned Source formal session. An explicit `taskDir` must hold
 * config.yaml; otherwise kernelPathOrig and up to two parents are searched.
 * Returns { contract } or { contract: null, reason }.
 */
export function resolveSourceFormalContract({
  taskDir = '', kernelPathOrig = '', entrypointRelative = '',
}) {
  try {
    let contract = null;
    if (String(taskDir || '').trim()) {
      contract = readTaskContract(resolve(String(taskDir)));
      if (!contract) return { contract: null, reason: `no config.yaml in source_task_dir ${taskDir}` };
    } else if (kernelPathOrig) {
      let probe = resolve(String(kernelPathOrig));
      for (let depth = 0; depth < 3 && !contract; depth++) {
        contract = readTaskContract(probe);
        probe = dirname(probe);
      }
      if (!contract) return { contract: null, reason: 'no GEAK task config.yaml near the kernel path' };
    } else {
      return { contract: null, reason: 'no kernel path' };
    }
    const original = resolve(String(kernelPathOrig || ''));
    if (!kernelPathOrig || !existsSync(original) || !statSync(original).isDirectory()) {
      return { contract: null, reason: `kernel path is not a directory: ${kernelPathOrig}` };
    }
    let entrypoint = String(entrypointRelative || '').trim();
    if (!entrypoint) {
      const candidates = [contract.sourceFilePath, basename(contract.sourceFilePath)];
      entrypoint = candidates.find((rel) => existsSync(join(original, rel))) || '';
    }
    const baselineFile = resolve(original, entrypoint);
    if (!entrypoint || isAbsolute(entrypoint) || !isWithinPath(original, baselineFile)
        || !existsSync(baselineFile) || !statSync(baselineFile).isFile()) {
      return { contract: null, reason: `no baseline source file for entrypoint '${entrypoint}'` };
    }
    return {
      contract: { ...contract, entrypoint, baselineFile },
      reason: '',
    };
  } catch (error) {
    return { contract: null, reason: String(error?.message || error) };
  }
}

/** Rerun unless this session's orchestrator report already reached a verdict. */
export function sourceFormalReportRequiresRun(reportPath, sessionId) {
  if (!reportPath || !existsSync(reportPath)) return true;
  try {
    const report = JSON.parse(readFileSync(reportPath, 'utf8'));
    return report.producer !== SOURCE_FORMAL_PRODUCER
      || !sessionId || String(report.formal_session_id || '') !== String(sessionId)
      || !SOURCE_TERMINAL_STATUSES.has(String(report.formal_status || '').toLowerCase());
  } catch {
    return true;
  }
}

/**
 * Deterministic check that the original kernel still matches the setup-time
 * integrity manifest. Anything other than a clean check is reported, so a
 * missing or unreadable manifest fails closed.
 */
export function checkOriginalIntegrity({
  workflowDir, original, manifest, run = spawnSync,
}) {
  const script = join(resolve(workflowDir), 'scripts', 'orig_manifest.py');
  const result = run('python3', [script, 'check', original, manifest], {
    encoding: 'utf8', timeout: 300_000,
  });
  const detail = `${result.stdout || ''}${result.stderr || ''}`.trim()
    || String(result.error || '');
  if (result.status === 0) return { status: 'intact', detail };
  return { status: result.status === 1 ? 'drift' : 'unavailable', detail };
}

export function formalReportRequiresRun(reportPath, sessionId) {
  if (!reportPath || !existsSync(reportPath)) return true;
  try {
    const report = JSON.parse(readFileSync(reportPath, 'utf8'));
    if (sessionId && String(report.session_id || '') !== String(sessionId)) {
      return true;
    }
    if (SUCCESS_STATUSES.has(String(report.status || '').toLowerCase())) {
      return false;
    }
    const reason = String(report.reason || '');
    return /(?:exited\s+-15|sigterm|terminated)/i.test(reason);
  } catch {
    return true;
  }
}

/**
 * Limited delayed retries for formal sessions the rig spoiled: infrastructure_unhealthy
 * (phantom live_busy) and unstable with unstable_cause=environment (fclk/mclk left
 * the A/A-calibrated level and the in-session remeasure budget ran out). Verdicts
 * about the candidate (accepted / no_significant_gain / correctness_failed, and
 * unstable for bimodal / aa_calibration / contaminated_samples) stay terminal.
 *
 * Defaults: 2 extra attempts (3 total), 60s delay. Caps: retries 0..5, delay 0..600s.
 * Handoff/env: formal_infra_retries / GEAK_FORMAL_INFRA_RETRIES,
 * formal_infra_retry_delay_s / GEAK_FORMAL_INFRA_RETRY_DELAY_S.
 */
export function formalInfraRetryPolicy({
  infraRetries,
  infraRetryDelayS,
  env = process.env,
} = {}) {
  const rawRetries = infraRetries != null
    ? infraRetries
    : (env.GEAK_FORMAL_INFRA_RETRIES ?? 2);
  const rawDelay = infraRetryDelayS != null
    ? infraRetryDelayS
    : (env.GEAK_FORMAL_INFRA_RETRY_DELAY_S ?? 60);
  const retries = Number.parseInt(String(rawRetries), 10);
  const delayS = Number.parseInt(String(rawDelay), 10);
  if (!Number.isFinite(retries) || retries < 0) {
    throw new Error(`formal_infra_retries must be a non-negative integer (got ${rawRetries})`);
  }
  if (!Number.isFinite(delayS) || delayS < 0) {
    throw new Error(
      `formal_infra_retry_delay_s must be a non-negative integer (got ${rawDelay})`);
  }
  return {
    maxExtraAttempts: Math.min(5, retries),
    delayMs: Math.min(600, delayS) * 1000,
  };
}

export function isRetryableFormalInfraFailure(
  status, { returncode = null, unstableCause = '' } = {},
) {
  const normalized = String(status || '').toLowerCase();
  if (normalized === 'infrastructure_unhealthy') return true;
  if (normalized === 'unstable'
      && String(unstableCause || '').toLowerCase() === 'environment') return true;
  // Harness crashed before writing a status; treat as infra when non-zero.
  if ((status == null || status === '') && returncode != null && Number(returncode) !== 0) {
    return true;
  }
  return false;
}

export function readFormalRetestStatus(workspace, { languageMode = 'asm' } = {}) {
  const mode = String(languageMode || '').toLowerCase();
  const name = mode === 'source' ? 'paired_result.json' : 'realcap_paired_result.json';
  const reportPath = join(resolve(workspace), name);
  if (!existsSync(reportPath)) {
    return { status: '', reportPath, reason: 'missing', unstableCause: '' };
  }
  try {
    const report = JSON.parse(readFileSync(reportPath, 'utf8'));
    const status = String(
      report.status || report.formal_status || '',
    ).toLowerCase();
    const unstableCause = String(report.statistics?.unstable_cause || '');
    return {
      status,
      reportPath,
      reason: String(report.reason || (report.health && report.health.reason) || '')
        || (unstableCause ? `unstable_cause=${unstableCause}` : ''),
      unstableCause,
    };
  } catch (error) {
    return {
      status: '',
      reportPath,
      reason: `unreadable:${error?.message || error}`,
      unstableCause: '',
    };
  }
}

export function formalRetestCommand({
  languageMode,
  asmWorkflowDir,
  irWorkflowDir,
  sourceWorkflowDir = '',
  gpuCandidates,
  workspace,
  sessionId,
}) {
  const mode = String(languageMode || '').toLowerCase();
  let script = '';
  if (['ir', 'triton', 'hip'].includes(mode)) {
    script = join(resolve(irWorkflowDir), 'scripts', 'ir_formal_retest.sh');
  } else if (mode === 'asm') {
    script = join(resolve(asmWorkflowDir), 'scripts', 'asm_formal_retest.sh');
  } else if (mode !== 'source' || !sourceWorkflowDir) {
    return null;
  }
  const candidates = String(gpuCandidates || '').trim();
  if (!candidates) throw new Error('formal JS control requires GPU candidates');
  if (mode === 'source') {
    return [
      'python3', join(resolve(sourceWorkflowDir), 'scripts', 'source_paired_formal.py'),
      '--workspace', resolve(workspace), '--session-id', String(sessionId || ''),
      '--gpu-candidates', candidates,
    ];
  }
  return [
    'bash', script, candidates, resolve(workspace), String(sessionId || ''),
  ];
}

async function runFormalRetestOnce({
  languageMode,
  asmWorkflowDir,
  irWorkflowDir,
  sourceWorkflowDir = '',
  sourceContract = null,
  gpuCandidates,
  workspace,
  sessionId,
  performanceBaselineHsaco = '',
  pairedBlocks = '',
  kernelEnvScript = '',
  captureDir = '',
  deadlineMs = Number.POSITIVE_INFINITY,
  baseEnv = process.env,
  spawnProcess = spawn,
}) {
  const sourceMode = String(languageMode || '').toLowerCase() === 'source';
  if (sourceMode && !sourceContract) {
    throw new Error('Source formal JS control requires a resolved GEAK task contract');
  }
  const command = formalRetestCommand({
    languageMode,
    asmWorkflowDir,
    irWorkflowDir,
    sourceWorkflowDir,
    gpuCandidates,
    workspace,
    sessionId,
  });
  if (!command) return { skipped: true, returncode: null, stdout: '', stderr: '' };
  if (!existsSync(workspace)) {
    throw new Error(`formal validation workspace is unavailable: ${workspace}`);
  }
  const remainingMs = Number.isFinite(deadlineMs)
    ? Math.max(1, deadlineMs - Date.now())
    : 24 * 60 * 60 * 1000;
  const env = {
    ...baseEnv,
    [FORMAL_RETEST_FORBIDDEN_VAR]: '0',
    GEAK_FORMAL_GPU_CANDIDATES: String(gpuCandidates),
    GEAK_FORMAL_SESSION_ID: String(sessionId || ''),
    GEAK_FORMAL_BASELINE_HSACO: String(performanceBaselineHsaco || ''),
  };
  if (pairedBlocks !== '') env.GEAK_REALCAP_PAIRED_BLOCKS = String(pairedBlocks);
  if (kernelEnvScript) env.KERNEL_ENV_SCRIPT = String(kernelEnvScript);
  if (captureDir) env.GEAK_CAPTURE_DIR = String(captureDir);
  if (sourceMode) {
    env.GEAK_SOURCE_TASK_DIR = String(sourceContract.taskDir);
    env.GEAK_SOURCE_BASELINE_FILE = String(sourceContract.baselineFile);
    env.GEAK_SOURCE_ENTRYPOINT = String(sourceContract.entrypoint);
  }

  return new Promise((resolvePromise, reject) => {
    const child = spawnProcess(command[0], command.slice(1), {
      detached: true,
      env,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    let done = false;
    let timedOut = false;
    let killTimer = null;
    const finish = (result) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      if (killTimer) clearTimeout(killTimer);
      resolvePromise({ skipped: false, stdout, stderr, ...result });
    };
    child.stdout?.on('data', (chunk) => { stdout += String(chunk); });
    child.stderr?.on('data', (chunk) => { stderr += String(chunk); });
    child.on('error', (error) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      reject(error);
    });
    child.on('close', (returncode, signal) => finish({
      returncode: timedOut ? 124 : returncode,
      signal: signal || '',
      timedOut,
    }));
    const timer = setTimeout(() => {
      timedOut = true;
      try { process.kill(-child.pid, 'SIGTERM'); } catch { /* already exited */ }
      killTimer = setTimeout(() => {
        try { process.kill(-child.pid, 'SIGKILL'); } catch { /* already exited */ }
      }, 5000);
    }, remainingMs);
  });
}



export async function runFormalRetest({
  languageMode,
  asmWorkflowDir,
  irWorkflowDir,
  sourceWorkflowDir = '',
  sourceContract = null,
  gpuCandidates,
  workspace,
  sessionId,
  performanceBaselineHsaco = '',
  pairedBlocks = '',
  kernelEnvScript = '',
  captureDir = '',
  deadlineMs = Number.POSITIVE_INFINITY,
  baseEnv = process.env,
  spawnProcess = spawn,
  infraRetries,
  infraRetryDelayS,
  sleep = (ms) => new Promise((resolveSleep) => { setTimeout(resolveSleep, ms); }),
  log = (msg) => { console.error(msg); },
}) {
  const policy = formalInfraRetryPolicy({ infraRetries, infraRetryDelayS, env: baseEnv });
  const onceArgs = {
    languageMode, asmWorkflowDir, irWorkflowDir, sourceWorkflowDir, sourceContract,
    gpuCandidates, workspace, sessionId, performanceBaselineHsaco, pairedBlocks,
    kernelEnvScript, captureDir, deadlineMs, baseEnv, spawnProcess,
  };
  let last = null;
  const totalAttempts = policy.maxExtraAttempts + 1;
  for (let attempt = 1; attempt <= totalAttempts; attempt++) {
    if (Number.isFinite(deadlineMs) && Date.now() >= deadlineMs) {
      return {
        ...(last || {
          skipped: false, returncode: 124, stdout: '', stderr: '',
          signal: '', timedOut: true,
        }),
        attempts: Math.max(0, attempt - 1),
        infra_retries_exhausted: true,
        infra_retry_stopped: 'deadline',
      };
    }
    onceArgs.deadlineMs = deadlineMs;
    last = await runFormalRetestOnce(onceArgs);
    if (last.skipped) return { ...last, attempts: attempt };
    const { status, reason, unstableCause } = readFormalRetestStatus(
      workspace, { languageMode });
    const retryable = isRetryableFormalInfraFailure(status, {
      returncode: last.returncode, unstableCause,
    });
    const label = status || 'no_report';
    if (!retryable || attempt >= totalAttempts) {
      return {
        ...last,
        attempts: attempt,
        formal_status: status || undefined,
        infra_retried: attempt > 1,
      };
    }
    const waitMs = policy.delayMs;
    if (Number.isFinite(deadlineMs) && Date.now() + waitMs >= deadlineMs) {
      log(`formal retest: ${label}`
        + `${reason ? ` (${String(reason).slice(0, 120)})` : ''}; `
        + `no time left for delayed retry ${attempt}/${policy.maxExtraAttempts}`);
      return {
        ...last,
        attempts: attempt,
        formal_status: status || undefined,
        infra_retried: attempt > 1,
        infra_retry_stopped: 'deadline_before_delay',
      };
    }
    log(`formal retest: ${label}`
      + `${reason ? ` (${String(reason).slice(0, 120)})` : ''}; `
      + `delayed retry ${attempt}/${policy.maxExtraAttempts} in ${Math.round(waitMs / 1000)}s`);
    await sleep(waitMs);
  }
  return { ...last, attempts: totalAttempts, infra_retried: true };
}

const CAPTURE_BINDING_KEYS = ['capture_identity', 'capture_identity_sha256', 'capture_quality'];

/**
 * The formal retest refuses a workspace whose meta.json lacks the capture
 * identity recorded at setup. Copy that binding from the setup meta when the
 * workspace uses the same capture and has no identity of its own; a workspace
 * pointing at a different capture is left untouched so the retest still fails.
 */
export function bindWorkspaceCapture({ setupMeta, workspace }) {
  const target = join(workspace, 'meta.json');
  let source;
  let meta;
  try {
    source = JSON.parse(readFileSync(setupMeta, 'utf8'));
    meta = JSON.parse(readFileSync(target, 'utf8'));
  } catch {
    return { bound: false, reason: 'meta unavailable' };
  }
  if (meta.capture_identity_sha256) return { bound: false, reason: 'already bound' };
  if (!source.capture_identity_sha256) return { bound: false, reason: 'setup has no identity' };
  if (!meta.capture || resolve(String(meta.capture)) !== resolve(String(source.capture || ''))) {
    return { bound: false, reason: 'capture differs from setup' };
  }
  for (const key of CAPTURE_BINDING_KEYS) {
    if (key in source) meta[key] = source[key];
  }
  const tmp = `${target}.bind.tmp`;
  writeFileSync(tmp, `${JSON.stringify(meta, null, 2)}\n`, 'utf8');
  renameSync(tmp, target);
  return { bound: true, reason: '' };
}

export function canonicalFormalWorkspace(evalDir, label = '') {
  return resolve(evalDir, `validation_workspace${label ? `_${label}` : ''}`);
}
