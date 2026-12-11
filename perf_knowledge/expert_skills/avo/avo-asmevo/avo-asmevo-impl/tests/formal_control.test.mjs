import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { EventEmitter } from 'node:events';
import {
  mkdirSync, mkdtempSync, readFileSync, realpathSync, symlinkSync, writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { PassThrough } from 'node:stream';
import test from 'node:test';

import {
  FORMAL_RETEST_FORBIDDEN_VAR, SOURCE_FORMAL_PRODUCER, bindWorkspaceCapture,
  checkOriginalIntegrity, formalInfraRetryPolicy, formalReportRequiresRun,
  formalRetestCommand, isRetryableFormalInfraFailure, orchestratorOwnsFormal,
  parseGeakTaskConfig, prepareAgentTaskCopy, rebindCommandmentTaskDir,
  resolveSourceFormalContract, runFormalRetest, sourceFormalReportRequiresRun,
} from '../lib/formal_control.mjs';

const WORKFLOW_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..');

test('formal report reruns only missing, stale-session, or terminated evidence', () => {
  const root = mkdtempSync(join(tmpdir(), 'formal-control-'));
  const report = join(root, 'realcap_paired_result.json');
  assert.equal(formalReportRequiresRun(report, 's1'), true);
  writeFileSync(report, JSON.stringify({ session_id: 'old', status: 'accepted' }));
  assert.equal(formalReportRequiresRun(report, 's1'), true);
  writeFileSync(report, JSON.stringify({
    session_id: 's1',
    status: 'infrastructure_unhealthy',
    reason: 'generated persistent harness exited -15',
  }));
  assert.equal(formalReportRequiresRun(report, 's1'), true);
  writeFileSync(report, JSON.stringify({
    session_id: 's1',
    status: 'infrastructure_unhealthy',
    reason: 'GPU 6 not clean',
  }));
  assert.equal(formalReportRequiresRun(report, 's1'), false);
  writeFileSync(report, JSON.stringify({ session_id: 's1', status: 'accepted' }));
  assert.equal(formalReportRequiresRun(report, 's1'), false);
});

test('formal retest command selects deterministic language script', () => {
  assert.deepEqual(formalRetestCommand({
    languageMode: 'triton',
    irWorkflowDir: '/repo/ir-workflow',
    asmWorkflowDir: '/repo/asm-workflow',
    gpuCandidates: '5,7',
    workspace: '/tmp/work',
    sessionId: 'final_1',
  }), [
    'bash', '/repo/ir-workflow/scripts/ir_formal_retest.sh',
    '5,7', '/tmp/work', 'final_1',
  ]);
});

test('JS formal control owns child completion and propagates execution env', async () => {
  const workspace = mkdtempSync(join(tmpdir(), 'formal-work-'));
  const child = new EventEmitter();
  child.pid = 123456;
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  let invocation = null;
  const resultPromise = runFormalRetest({
    languageMode: 'asm',
    irWorkflowDir: '/repo/ir-workflow',
    asmWorkflowDir: '/repo/asm-workflow',
    gpuCandidates: '5,7',
    workspace,
    sessionId: 'precommit_v1',
    performanceBaselineHsaco: '/tmp/parent.co',
    pairedBlocks: 7,
    deadlineMs: Date.now() + 10_000,
    baseEnv: { PATH: '/usr/bin', [FORMAL_RETEST_FORBIDDEN_VAR]: '1' },
    spawnProcess: (command, args, options) => {
      invocation = { command, args, options };
      return child;
    },
  });
  let settled = false;
  resultPromise.then(() => { settled = true; });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(settled, false, 'JS controller must await the formal child');
  child.stdout.write('formal output');
  child.stderr.write('formal diagnostics');
  child.emit('close', 0, null);
  const result = await resultPromise;
  assert.equal(result.returncode, 0);
  assert.equal(result.stdout, 'formal output');
  assert.equal(result.stderr, 'formal diagnostics');
  assert.equal(invocation.command, 'bash');
  assert.equal(invocation.options.detached, true);
  assert.equal(invocation.options.env.GEAK_FORMAL_GPU_CANDIDATES, '5,7');
  assert.equal(invocation.options.env.GEAK_FORMAL_SESSION_ID, 'precommit_v1');
  assert.equal(invocation.options.env.GEAK_FORMAL_BASELINE_HSACO, '/tmp/parent.co');
  assert.equal(invocation.options.env.GEAK_REALCAP_PAIRED_BLOCKS, '7');
  assert.equal(invocation.options.env[FORMAL_RETEST_FORBIDDEN_VAR], '0',
    'the orchestrator-run retest must not inherit a director refusal');
});

test('ASM/IR formal sessions are owned by the orchestrator; source needs a task contract', () => {
  for (const mode of ['asm', 'ir', 'hip', 'triton']) {
    assert.equal(orchestratorOwnsFormal(true, mode), true, mode);
    assert.equal(orchestratorOwnsFormal(false, mode), false, mode);
  }
  assert.equal(orchestratorOwnsFormal(true, 'source'), false);
  assert.equal(orchestratorOwnsFormal(true, 'source', { taskDir: '/t' }), true);
  assert.equal(orchestratorOwnsFormal(false, 'source', { taskDir: '/t' }), false);
  assert.equal(orchestratorOwnsFormal(true, ''), false);
  assert.equal(orchestratorOwnsFormal(true, '', { taskDir: '/t' }), false);
});

const GEAK_CONFIG = [
  'source_file_path:', '- source/triton_k.py', 'target_kernel_functions:', '- k',
  'correctness_command:', '- python3 scripts/task_runner.py correctness',
  'performance_command:', '- python3 scripts/task_runner.py performance',
  'prompt:', '  source_code: null', "  instructions: 'nested'", '',
].join('\n');

const geakFixture = () => {
  const root = mkdtempSync(join(tmpdir(), 'source-contract-'));
  const task = join(root, 'task');
  mkdirSync(join(task, 'source'), { recursive: true });
  writeFileSync(join(task, 'config.yaml'), GEAK_CONFIG);
  writeFileSync(join(task, 'source', 'triton_k.py'), 'x = 1\n');
  const seeded = join(root, 'seeded_source');
  mkdirSync(seeded);
  writeFileSync(join(seeded, 'kernel.py'), 'x = 2\n');
  return { root, task, seeded };
};

test('GEAK task config parser reads flat lists and ignores nested mappings', () => {
  const parsed = parseGeakTaskConfig(GEAK_CONFIG);
  assert.deepEqual(parsed.source_file_path, ['source/triton_k.py']);
  assert.deepEqual(parsed.performance_command, ['python3 scripts/task_runner.py performance']);
  assert.deepEqual(parsed.prompt, []);
  assert.equal(parseGeakTaskConfig("task_type: 'triton2triton'\n").task_type, 'triton2triton');
});

test('source formal contract resolves an explicit task dir and the seeded baseline', () => {
  const { task, seeded } = geakFixture();
  const { contract, reason } = resolveSourceFormalContract({
    taskDir: task, kernelPathOrig: seeded, entrypointRelative: 'kernel.py',
  });
  assert.equal(reason, '');
  assert.equal(contract.taskDir, realpathSync(task));
  assert.equal(contract.sourceFilePath, 'source/triton_k.py');
  assert.equal(contract.entrypoint, 'kernel.py');
  assert.equal(contract.baselineFile, join(seeded, 'kernel.py'));
});

test('source formal contract is discovered from a standalone task kernel path', () => {
  const { task } = geakFixture();
  const fromTask = resolveSourceFormalContract({ kernelPathOrig: task });
  assert.equal(fromTask.contract.entrypoint, 'source/triton_k.py');
  const fromSourceDir = resolveSourceFormalContract({ kernelPathOrig: join(task, 'source') });
  assert.equal(fromSourceDir.contract.taskDir, realpathSync(task));
  assert.equal(fromSourceDir.contract.entrypoint, 'triton_k.py');
});

test('source formal contract fails closed to the Director runner', () => {
  const { root, task, seeded } = geakFixture();
  const reasonFor = (options) => {
    const resolved = resolveSourceFormalContract(options);
    assert.equal(resolved.contract, null);
    return resolved.reason;
  };
  assert.match(reasonFor({ taskDir: seeded, kernelPathOrig: seeded,
    entrypointRelative: 'kernel.py' }), /no config\.yaml/);
  assert.match(reasonFor({ kernelPathOrig: seeded, entrypointRelative: 'kernel.py' }),
    /no GEAK task config/);
  assert.match(reasonFor({ taskDir: task, kernelPathOrig: seeded }), /no baseline source file/);
  assert.match(reasonFor({ taskDir: task, kernelPathOrig: seeded,
    entrypointRelative: '../task/source/triton_k.py' }), /no baseline source file/);
  assert.match(reasonFor({ taskDir: task, kernelPathOrig: join(seeded, 'kernel.py'),
    entrypointRelative: 'kernel.py' }), /not a directory/);
  writeFileSync(join(task, 'config.yaml'),
    GEAK_CONFIG.replace('- source/triton_k.py', '- source/a.py\n- source/b.py'));
  assert.match(reasonFor({ taskDir: task, kernelPathOrig: seeded,
    entrypointRelative: 'kernel.py' }), /exactly one/);
  writeFileSync(join(task, 'config.yaml'), 'source_file_path:\n- source/a.py\n');
  assert.match(reasonFor({ taskDir: task, kernelPathOrig: seeded,
    entrypointRelative: 'kernel.py' }), /one correctness and one performance/);
  assert.ok(root);
});

test('source formal reruns unless this session already has an orchestrator verdict', () => {
  const root = mkdtempSync(join(tmpdir(), 'source-rerun-'));
  const report = join(root, 'paired_result.json');
  const write = (fields) => writeFileSync(report, JSON.stringify(fields));
  assert.equal(sourceFormalReportRequiresRun(report, 's1'), true);
  write({ formal_session_id: 's1', formal_status: 'accepted' });
  assert.equal(sourceFormalReportRequiresRun(report, 's1'), true, 'Director-written report');
  const ours = { producer: SOURCE_FORMAL_PRODUCER, formal_session_id: 's1' };
  for (const status of ['accepted', 'no_significant_gain', 'unstable', 'correctness_failed']) {
    write({ ...ours, formal_status: status });
    assert.equal(sourceFormalReportRequiresRun(report, 's1'), false, status);
  }
  write({ ...ours, formal_status: 'infrastructure_unhealthy' });
  assert.equal(sourceFormalReportRequiresRun(report, 's1'), true);
  write({ ...ours, formal_status: 'accepted' });
  assert.equal(sourceFormalReportRequiresRun(report, 's2'), true);
  assert.equal(sourceFormalReportRequiresRun(report, ''), true);
  writeFileSync(report, '{');
  assert.equal(sourceFormalReportRequiresRun(report, 's1'), true);
});

test('source formal retest command and environment come from the task contract', async () => {
  assert.equal(formalRetestCommand({
    languageMode: 'source', gpuCandidates: '4', workspace: '/w', sessionId: 's',
  }), null, 'no source workflow dir, no command');
  assert.deepEqual(formalRetestCommand({
    languageMode: 'source', sourceWorkflowDir: '/repo/avo-workflow',
    gpuCandidates: '4,5', workspace: '/tmp/w', sessionId: 'final_1',
  }), [
    'python3', '/repo/avo-workflow/scripts/source_paired_formal.py',
    '--workspace', '/tmp/w', '--session-id', 'final_1', '--gpu-candidates', '4,5',
  ]);
  const workspace = mkdtempSync(join(tmpdir(), 'source-formal-work-'));
  await assert.rejects(runFormalRetest({
    languageMode: 'source', sourceWorkflowDir: '/repo/avo-workflow',
    gpuCandidates: '4', workspace, sessionId: 's',
  }), /requires a resolved GEAK task contract/);
  const child = new EventEmitter();
  child.pid = 123457;
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  let invocation = null;
  const pending = runFormalRetest({
    languageMode: 'source', sourceWorkflowDir: '/repo/avo-workflow',
    sourceContract: { taskDir: '/task', baselineFile: '/seed/kernel.py', entrypoint: 'kernel.py' },
    gpuCandidates: '4', workspace, sessionId: 'precommit_v2', pairedBlocks: 5,
    baseEnv: { PATH: '/usr/bin', [FORMAL_RETEST_FORBIDDEN_VAR]: '1' },
    spawnProcess: (command, args, options) => {
      invocation = { command, args, options };
      return child;
    },
  });
  await new Promise((resolve) => setImmediate(resolve));
  child.emit('close', 0, null);
  assert.equal((await pending).returncode, 0);
  assert.equal(invocation.command, 'python3');
  assert.equal(invocation.options.env.GEAK_SOURCE_TASK_DIR, '/task');
  assert.equal(invocation.options.env.GEAK_SOURCE_BASELINE_FILE, '/seed/kernel.py');
  assert.equal(invocation.options.env.GEAK_SOURCE_ENTRYPOINT, 'kernel.py');
  assert.equal(invocation.options.env.GEAK_REALCAP_PAIRED_BLOCKS, '5');
  assert.equal(invocation.options.env[FORMAL_RETEST_FORBIDDEN_VAR], '0');
});

test('original integrity check is deterministic and fails closed', () => {
  const root = mkdtempSync(join(tmpdir(), 'formal-integrity-'));
  const original = join(root, 'kernel');
  mkdirSync(original);
  writeFileSync(join(original, 'kernel.py'), 'v0\n');
  const manifest = join(root, 'orig_manifest.sha256');
  const check = () => checkOriginalIntegrity({
    workflowDir: WORKFLOW_DIR, original, manifest,
  });

  assert.equal(check().status, 'unavailable', 'missing manifest must not pass');
  const write = spawnSync('python3', [
    join(WORKFLOW_DIR, 'scripts', 'orig_manifest.py'), 'write', original, manifest]);
  assert.equal(write.status, 0, String(write.stderr));
  assert.equal(check().status, 'intact');
  writeFileSync(join(original, 'kernel.py'), 'v1\n');
  const drift = check();
  assert.equal(drift.status, 'drift');
  assert.match(drift.detail, /integrity drift: kernel\.py/);
});

test('integrity check reports a failed interpreter as unavailable', () => {
  const result = checkOriginalIntegrity({
    workflowDir: '/repo', original: '/k', manifest: '/m',
    run: () => ({ status: null, stdout: '', stderr: '', error: new Error('ENOENT python3') }),
  });
  assert.deepEqual(result, { status: 'unavailable', detail: 'Error: ENOENT python3' });
});

test('agents measure in a private task copy, never the shared original', () => {
  const root = mkdtempSync(join(tmpdir(), 'agent-task-'));
  const shared = join(root, 'baseline');
  for (const dir of ['source', 'scripts', 'build', '.rocprofv3', '__pycache__']) {
    mkdirSync(join(shared, dir), { recursive: true });
  }
  writeFileSync(join(shared, 'config.yaml'), 'source_file_path:\n- source/kern.py\n');
  writeFileSync(join(shared, 'campaign_env.sh'), 'export X=1\n');
  writeFileSync(join(shared, 'source', 'kern.py'), 'ORIGINAL\n');
  writeFileSync(join(shared, 'scripts', 'task_runner.py'), 'print(1)\n');
  writeFileSync(join(shared, '.rocprofv3', 'trace.db'), 'big');
  writeFileSync(join(shared, 'build', 'performance_report.json'), '{}');
  const evalDir = join(root, 'eval');
  mkdirSync(evalDir);
  const outside = join(root, 'other_env.sh');

  const copy = prepareAgentTaskCopy({
    taskDir: shared, evalDir, envScript: join(shared, 'campaign_env.sh'),
  });
  assert.equal(copy.taskDir, join(evalDir, 'geak_task'));
  assert.equal(copy.envScript, join(evalDir, 'geak_task', 'campaign_env.sh'));
  assert.equal(readFileSync(join(copy.taskDir, 'source', 'kern.py'), 'utf8'), 'ORIGINAL\n');
  assert.equal(readFileSync(join(copy.taskDir, 'scripts', 'task_runner.py'), 'utf8'), 'print(1)\n');
  for (const dir of ['build', '.rocprofv3', '__pycache__']) {
    assert.equal(spawnSync('test', ['-e', join(copy.taskDir, dir)]).status, 1, dir);
  }

  writeFileSync(join(copy.taskDir, 'source', 'kern.py'), 'CANDIDATE\n');
  assert.equal(readFileSync(join(shared, 'source', 'kern.py'), 'utf8'), 'ORIGINAL\n');
  const resumed = prepareAgentTaskCopy({ taskDir: shared, evalDir, envScript: outside });
  assert.equal(resumed.envScript, outside);
  assert.equal(
    readFileSync(join(resumed.taskDir, 'source', 'kern.py'), 'utf8'), 'CANDIDATE\n');
  assert.equal(prepareAgentTaskCopy({ taskDir: shared, evalDir }).envScript, '');
});

test('COMMANDMENT task paths are rebound to the private copy, idempotently', () => {
  const root = mkdtempSync(join(tmpdir(), 'rebind-'));
  const real = join(root, 'real_baseline');
  mkdirSync(real);
  const shared = join(root, 'baseline');
  symlinkSync(real, shared);
  const copy = join(root, 'eval', 'geak_task');
  const commandment = join(root, 'COMMANDMENT.md');
  writeFileSync(commandment, [
    `TASK_DIR=${shared}`,
    `cp cand.py "${shared}/source/kern.py"`,
    `python ${real}/scripts/task_runner.py`,
    `(cd ${shared}) ; ls ${shared}, x`,
    `keep ${shared}_old and ${shared}2/source`,
  ].join('\n'));

  assert.equal(rebindCommandmentTaskDir(commandment, shared, copy), 5);
  const text = readFileSync(commandment, 'utf8');
  assert.ok(text.startsWith([
    `TASK_DIR=${copy}`,
    `cp cand.py "${copy}/source/kern.py"`,
    `python ${copy}/scripts/task_runner.py`,
    `(cd ${copy}) ; ls ${copy}, x`,
    `keep ${shared}_old and ${shared}2/source`,
  ].join('\n')), text);
  assert.match(text, /## Task isolation \(orchestrator\)/);
  assert.ok(text.includes(`\`${copy}\``));

  assert.equal(rebindCommandmentTaskDir(commandment, shared, copy), 0);
  assert.equal(readFileSync(commandment, 'utf8'), text);
  assert.equal(rebindCommandmentTaskDir(join(root, 'missing.md'), shared, copy), 0);
  assert.throws(() => rebindCommandmentTaskDir(commandment, shared, join(shared, 'copy')),
    /outside the shared task dir/);
});

test('formal workspace inherits the setup capture identity for the same capture', () => {
  const root = mkdtempSync(join(tmpdir(), 'formal-bind-'));
  const setupMeta = join(root, 'setup_meta.json');
  const workspace = join(root, 'ws');
  mkdirSync(workspace);
  const capture = join(root, 'capture');
  writeFileSync(setupMeta, JSON.stringify({
    capture, capture_identity_sha256: 'abc', capture_identity: { sha256: 'abc' },
    capture_quality: { ok: true },
  }));
  const wsMeta = join(workspace, 'meta.json');
  writeFileSync(wsMeta, JSON.stringify({ capture, oracle: 'kerncap' }));

  assert.deepEqual(bindWorkspaceCapture({ setupMeta, workspace }), { bound: true, reason: '' });
  const bound = JSON.parse(readFileSync(wsMeta, 'utf8'));
  assert.equal(bound.capture_identity_sha256, 'abc');
  assert.deepEqual(bound.capture_quality, { ok: true });
  assert.equal(bound.oracle, 'kerncap');
  assert.equal(bindWorkspaceCapture({ setupMeta, workspace }).reason, 'already bound');
});

test('formal workspace binding refuses a different capture or missing metadata', () => {
  const root = mkdtempSync(join(tmpdir(), 'formal-bind-'));
  const setupMeta = join(root, 'setup_meta.json');
  const workspace = join(root, 'ws');
  mkdirSync(workspace);
  const wsMeta = join(workspace, 'meta.json');
  assert.equal(bindWorkspaceCapture({ setupMeta, workspace }).reason, 'meta unavailable');
  writeFileSync(setupMeta, JSON.stringify({ capture: '/cap/a', capture_identity_sha256: 'abc' }));
  writeFileSync(wsMeta, JSON.stringify({ capture: '/cap/b' }));
  assert.equal(bindWorkspaceCapture({ setupMeta, workspace }).reason, 'capture differs from setup');
  assert.equal(JSON.parse(readFileSync(wsMeta, 'utf8')).capture_identity_sha256, undefined);
  writeFileSync(setupMeta, JSON.stringify({ capture: '/cap/b' }));
  assert.equal(bindWorkspaceCapture({ setupMeta, workspace }).reason, 'setup has no identity');
});


test('formal infra retry policy defaults and caps', () => {
  assert.deepEqual(formalInfraRetryPolicy({}), { maxExtraAttempts: 2, delayMs: 60_000 });
  assert.deepEqual(formalInfraRetryPolicy({ infraRetries: 0, infraRetryDelayS: 0 }), {
    maxExtraAttempts: 0, delayMs: 0,
  });
  assert.deepEqual(formalInfraRetryPolicy({ infraRetries: 99, infraRetryDelayS: 999 }), {
    maxExtraAttempts: 5, delayMs: 600_000,
  });
  assert.deepEqual(formalInfraRetryPolicy({
    env: { GEAK_FORMAL_INFRA_RETRIES: '1', GEAK_FORMAL_INFRA_RETRY_DELAY_S: '30' },
  }), { maxExtraAttempts: 1, delayMs: 30_000 });
  assert.equal(isRetryableFormalInfraFailure('infrastructure_unhealthy'), true);
  assert.equal(isRetryableFormalInfraFailure('unstable'), false);
  assert.equal(isRetryableFormalInfraFailure('unstable', { unstableCause: 'environment' }), true);
  assert.equal(isRetryableFormalInfraFailure('unstable', { unstableCause: 'bimodal' }), false);
  assert.equal(isRetryableFormalInfraFailure('unstable', { unstableCause: 'aa_calibration' }), false);
  assert.equal(isRetryableFormalInfraFailure('accepted'), false);
  assert.equal(isRetryableFormalInfraFailure('', { returncode: 70 }), true);
  assert.equal(isRetryableFormalInfraFailure('', { returncode: 0 }), false);
});

test('infra unhealthy retries with delay; unstable does not', async () => {
  const workspace = mkdtempSync(join(tmpdir(), 'formal-infra-retry-'));
  const report = join(workspace, 'realcap_paired_result.json');
  let calls = 0;
  const sleeps = [];
  const logs = [];
  const spawnProcess = () => {
    const child = new EventEmitter();
    child.pid = 900000 + calls;
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    const n = ++calls;
    queueMicrotask(() => {
      if (n < 3) {
        writeFileSync(report, JSON.stringify({
          session_id: 's1',
          status: 'infrastructure_unhealthy',
          reason: `GPU 2 not clean attempt ${n}`,
        }));
      } else {
        writeFileSync(report, JSON.stringify({
          session_id: 's1', status: 'accepted', reason: 'ok',
        }));
      }
      child.emit('close', n < 3 ? 70 : 0, null);
    });
    return child;
  };
  const result = await runFormalRetest({
    languageMode: 'asm',
    irWorkflowDir: '/repo/ir-workflow',
    asmWorkflowDir: '/repo/asm-workflow',
    gpuCandidates: '2',
    workspace,
    sessionId: 's1',
    deadlineMs: Date.now() + 60_000,
    infraRetries: 2,
    infraRetryDelayS: 1,
    sleep: async (ms) => { sleeps.push(ms); },
    log: (msg) => logs.push(msg),
    spawnProcess,
  });
  assert.equal(calls, 3);
  assert.deepEqual(sleeps, [1000, 1000]);
  assert.equal(result.returncode, 0);
  assert.equal(result.attempts, 3);
  assert.equal(result.infra_retried, true);
  assert.equal(result.formal_status, 'accepted');
  assert.equal(logs.length, 2);
  assert.match(logs[0], /delayed retry 1\/2/);

  // unstable is terminal — no retry
  calls = 0;
  writeFileSync(report, JSON.stringify({ session_id: 's2', status: 'unstable' }));
  const unstable = await runFormalRetest({
    languageMode: 'asm',
    irWorkflowDir: '/repo/ir-workflow',
    asmWorkflowDir: '/repo/asm-workflow',
    gpuCandidates: '2',
    workspace,
    sessionId: 's2',
    deadlineMs: Date.now() + 60_000,
    infraRetries: 2,
    infraRetryDelayS: 1,
    sleep: async () => { throw new Error('must not sleep on unstable'); },
    spawnProcess: () => {
      const child = new EventEmitter();
      child.pid = 800000;
      child.stdout = new PassThrough();
      child.stderr = new PassThrough();
      calls += 1;
      queueMicrotask(() => {
        writeFileSync(report, JSON.stringify({
          session_id: 's2', status: 'unstable', reason: 'clock',
        }));
        child.emit('close', 0, null);
      });
      return child;
    },
  });
  assert.equal(calls, 1);
  assert.equal(unstable.attempts, 1);
  assert.equal(unstable.infra_retried, false);
  assert.equal(unstable.formal_status, 'unstable');
});


test('environment-unstable formal retries; bimodal unstable does not', async () => {
  const workspace = mkdtempSync(join(tmpdir(), 'formal-env-retry-'));
  const report = join(workspace, 'realcap_paired_result.json');
  const run = async (sequence) => {
    let calls = 0;
    const sleeps = [];
    const result = await runFormalRetest({
      languageMode: 'asm',
      irWorkflowDir: '/repo/ir-workflow',
      asmWorkflowDir: '/repo/asm-workflow',
      gpuCandidates: '4',
      workspace,
      sessionId: 's1',
      deadlineMs: Date.now() + 60_000,
      infraRetries: 2,
      infraRetryDelayS: 1,
      sleep: async (ms) => { sleeps.push(ms); },
      log: () => {},
      spawnProcess: () => {
        const child = new EventEmitter();
        child.pid = 700000 + calls;
        child.stdout = new PassThrough();
        child.stderr = new PassThrough();
        const body = sequence[Math.min(calls, sequence.length - 1)];
        calls += 1;
        queueMicrotask(() => {
          writeFileSync(report, JSON.stringify({ session_id: 's1', ...body }));
          child.emit('close', 0, null);
        });
        return child;
      },
    });
    return { result, calls, sleeps };
  };
  const env = { status: 'unstable', statistics: { unstable_cause: 'environment' } };
  const ok = await run([env, { status: 'accepted', statistics: {} }]);
  assert.equal(ok.calls, 2);
  assert.deepEqual(ok.sleeps, [1000]);
  assert.equal(ok.result.formal_status, 'accepted');

  const bimodal = await run([{ status: 'unstable', statistics: { unstable_cause: 'bimodal' } }]);
  assert.equal(bimodal.calls, 1);
  assert.equal(bimodal.result.formal_status, 'unstable');

  const exhausted = await run([env]);
  assert.equal(exhausted.calls, 3);
  assert.equal(exhausted.result.formal_status, 'unstable');
});
