// Time an agent spends queued on the GPU lock behind other agents is not charged to
// its wall-clock limit. Unit tests of lib/lock_wait.mjs, then the real shim with
// the fake `claude`, then the real gpu_lock.sh (own lock directory, no GPU needed).
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import {
  chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { lockWaitMs, parseUseLog } from '../lib/lock_wait.mjs';

const HERE = path.dirname(new URL(import.meta.url).pathname);
const WORKFLOW_DIR = path.resolve(HERE, '..');
const SHIM = path.join(WORKFLOW_DIR, 'run_avo.mjs');
const FAKE = path.join(HERE, 'fixtures', 'fake_claude.mjs');
const SCRIPT = path.join(HERE, 'fixtures', 'one_agent_workflow.js');
const GPU_LOCK = path.join(WORKFLOW_DIR, 'kernel_base', 'scripts', 'gpu_lock.sh');
const ANSWER = { status: 'ok', probe: 'a' };

test('an empty or damaged log gives no credit', () => {
  assert.deepEqual(parseUseLog(''), []);
  assert.deepEqual(parseUseLog('{"t":10,"wait_'), []);
  assert.deepEqual(parseUseLog('not json\n{"t":"x","wait_s":1}\n'), []);
  assert.equal(lockWaitMs([]), 0);
});

test('waits behind other agents add up', () => {
  const own = parseUseLog('{"t":130,"wait_s":30,"gpu":3}\n{"t":250,"wait_s":50}\n');
  assert.equal(lockWaitMs(own, [{ t: 90, wait_s: 0 }, { t: 195, wait_s: 0 }]), 80000);
});

test('overlapping waits of two own commands count once', () => {
  const own = [{ t: 140, wait_s: 40 }, { t: 140, wait_s: 30 }];
  assert.equal(lockWaitMs(own, [{ t: 95, wait_s: 0 }]), 40000);
});

test('waiting behind an own command earns nothing', () => {
  // Two own loops that take turns on the lock: each waits only for the other.
  const loops = [{ t: 0, wait_s: 0 }, { t: 10, wait_s: 9 }, { t: 20, wait_s: 10 },
    { t: 30, wait_s: 10 }];
  assert.equal(lockWaitMs(loops), 0);
  // An own command holds 100-110, another agent 110-130: only the second part counts.
  assert.equal(
    lockWaitMs([{ t: 100, wait_s: 0 }, { t: 130, wait_s: 28 }], [{ t: 110, wait_s: 8 }]), 20000);
});

test('each GPU has its own lock', () => {
  // The agent waits 90 s on GPU 0 behind its own job; another agent wins GPU 1 meanwhile.
  assert.equal(lockWaitMs(
    [{ t: 0, wait_s: 0, gpu: 0 }, { t: 100, wait_s: 90, gpu: 0 }],
    [{ t: 20, wait_s: 0, gpu: 1 }]), 0);
  // Its own job runs on GPU 1; on GPU 0 it waits 100 s behind another agent.
  assert.equal(lockWaitMs(
    [{ t: 50, wait_s: 0, gpu: 1 }, { t: 100, wait_s: 100, gpu: 0 }],
    [{ t: 0, wait_s: 0, gpu: 0 }]), 100000);
  // Waiting on two GPUs at the same time counts once.
  assert.equal(lockWaitMs(
    [{ t: 100, wait_s: 60, gpu: 0 }, { t: 110, wait_s: 60, gpu: 1 }],
    [{ t: 30, wait_s: 0, gpu: 0 }, { t: 30, wait_s: 0, gpu: 1 }]), 70000);
});

// Environment for the tests that drive the real gpu_lock.sh: a lock directory of
// their own, no reaping of other processes, and none of the caller's GEAK
// allocation / multinode / lease settings, so the host cannot change the result.
function lockEnv(root, log) {
  const env = {
    ...process.env, GEAK_GPU_USE_LOG: path.join(root, log),
    GEAK_GPU_REQUIRE_IDLE: '0', KERNEL_ENV_KEEP_ARCH: '1',
    KERNEL_EXTRACT_LOCK_DIR: root, KERNEL_ENV_SKIP_ENUM_REAP: '1',
  };
  for (const k of ['GEAK_GPU_ALLOWED', 'GEAK_MN_STATE', 'GEAK_GPU_LEASE_ACTIVE']) delete env[k];
  return env;
}

// Runs the shim once with the fake claude driven by `plan`.
async function runShim(plan, { timeoutMs, ownTimeoutMs, runLog = false } = {}) {
  const root = mkdtempSync(path.join(tmpdir(), 'avo-lockwait-'));
  const kernel = path.join(root, 'kernel');
  mkdirSync(kernel);
  const planFile = path.join(root, 'plan.json');
  writeFileSync(planFile, JSON.stringify(plan));
  const bin = path.join(root, 'claude');
  writeFileSync(bin, `#!/bin/sh\nexec "${process.execPath}" "${FAKE}" "$@"\n`);
  chmodSync(bin, 0o755);
  const config = path.join(root, 'config.json');
  writeFileSync(config, JSON.stringify({
    scriptPath: SCRIPT, claude_bin: bin, claude_home: root, root_dir: root,
    agent_retries: 0,
    ...(timeoutMs ? { agent_timeout_ms: timeoutMs } : {}),
    args: {
      kernel_path: kernel, workflow_dir: WORKFLOW_DIR, exp_root: path.join(root, 'exp'),
      probe_required: Object.keys(ANSWER),
      ...(ownTimeoutMs ? { probe_timeout_ms: ownTimeoutMs } : {}),
    },
  }));
  const runLogFile = path.join(root, 'run_gpu_use.log');
  const env = { ...process.env, FAKE_CLAUDE_PLAN: planFile };
  delete env.GEAK_GPU_USE_LOG;
  if (runLog) env.GEAK_GPU_USE_LOG = runLogFile;
  let stdout = '';
  const child = spawn(process.execPath, [SHIM, config], { env, stdio: ['ignore', 'pipe', 'pipe'] });
  child.stdout.on('data', (d) => { stdout += d; });
  child.stderr.on('data', (d) => { stdout += d; });
  await new Promise((done) => { child.on('close', done); });
  try {
    const logs = path.join(root, 'exp', '_shim_logs');
    return {
      result: JSON.parse(readFileSync(path.join(logs, 'result.json'), 'utf8')),
      stdout,
      waitDir: existsSync(path.join(logs, 'gpu_wait')),
      runLog: existsSync(runLogFile) ? readFileSync(runLogFile, 'utf8') : '',
    };
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

test('an agent that waited for the lock gets that time back', async () => {
  const { result, stdout } = await runShim({
    lock_waits: [{ t: 0.5, wait_s: 3 }],
    events: [{ t: 4, result: JSON.stringify(ANSWER) }], exit_at: 4.2,
  }, { timeoutMs: 2000 });
  assert.deepEqual(result.answer, ANSWER);
  assert.match(stdout, /limit extended by \d+s/);
  assert.doesNotMatch(stdout, /agent wall-clock timeout/);
});

test('an agent that did not wait still ends at its limit', async () => {
  const { result, stdout, waitDir } = await runShim({
    events: [{ t: 4, result: JSON.stringify(ANSWER) }], exit_at: 4.2,
  }, { timeoutMs: 2000 });
  assert.equal(result.answer, null);
  assert.match(stdout, /agent wall-clock timeout/);
  assert.doesNotMatch(stdout, /limit extended/);
  assert.ok(waitDir, 'the per-agent log directory exists before any agent starts');
  assert.ok(result.seconds < 3.5, `ended at the limit, took ${result.seconds}s`);
});

test('a limit set by the caller is not extended', async () => {
  const { result, stdout } = await runShim({
    lock_waits: [{ t: 0.5, wait_s: 3 }],
    events: [{ t: 4, result: JSON.stringify(ANSWER) }], exit_at: 4.2,
  }, { ownTimeoutMs: 2000 });
  assert.equal(result.answer, null);
  assert.match(stdout, /agent wall-clock timeout/);
  assert.doesNotMatch(stdout, /limit extended/);
});

test('the run-level use log the launcher asked for still gets the lines', async () => {
  const { result, runLog } = await runShim({
    lock_waits: [{ t: 0.3, wait_s: 7 }],
    events: [{ t: 0.8, result: JSON.stringify(ANSWER) }], exit_at: 1,
  }, { runLog: true });
  assert.deepEqual(result.answer, ANSWER);
  assert.deepEqual(parseUseLog(runLog).map((r) => r.wait_s), [7]);
});

test('the real gpu_lock.sh records a wait that turns into credit', { skip: !existsSync(GPU_LOCK) },
  async () => {
    const root = mkdtempSync(path.join(tmpdir(), 'avo-lockreal-'));
    const run = (log, cmd) => new Promise((done) => {
      const p = spawn('bash', [GPU_LOCK, '96', ...cmd], {
        cwd: root, stdio: 'ignore', env: lockEnv(root, log),
      });
      p.on('close', done);
    });
    try {
      const first = run('a.jsonl', ['sleep', '2']);
      await new Promise((r) => setTimeout(r, 700));
      await Promise.all([first, run('b.jsonl', ['true'])]);
      const a = parseUseLog(readFileSync(path.join(root, 'a.jsonl'), 'utf8'));
      const b = parseUseLog(readFileSync(path.join(root, 'b.jsonl'), 'utf8'));
      assert.equal(a.length, 1);
      assert.equal(b.length, 1);
      assert.ok(b[0].wait_s >= 1, `second command waited ${b[0].wait_s}s`);
      assert.ok(lockWaitMs(b, a) >= 1000, 'behind another agent: credited');
      assert.equal(lockWaitMs([...a, ...b]), 0, 'behind an own command: not credited');
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

test('a command that takes a GPU from a pool records its wait too', { skip: !existsSync(GPU_LOCK) },
  async () => {
    const root = mkdtempSync(path.join(tmpdir(), 'avo-lockpool-'));
    const run = (log, spec, cmd) => new Promise((done) => {
      const p = spawn('bash', [GPU_LOCK, spec, ...cmd], {
        cwd: root, stdio: 'ignore', env: lockEnv(root, log),
      });
      p.on('close', done);
    });
    try {
      // Both cards of the pool are held by other agents; the pool caller must wait.
      const holders = [run('a.jsonl', '94', ['sleep', '2']), run('c.jsonl', '95', ['sleep', '2'])];
      await new Promise((r) => setTimeout(r, 700));
      await Promise.all([...holders, run('b.jsonl', '94,95', ['true'])]);
      const raw = JSON.parse(readFileSync(path.join(root, 'b.jsonl'), 'utf8').trim());
      assert.equal(raw.mode, 'pool');
      assert.ok([94, 95].includes(raw.gpu));
      const b = parseUseLog(readFileSync(path.join(root, 'b.jsonl'), 'utf8'));
      const others = ['a.jsonl', 'c.jsonl'].flatMap(
        (f) => parseUseLog(readFileSync(path.join(root, f), 'utf8')));
      assert.ok(b[0].wait_s >= 1, `pool caller waited ${b[0].wait_s}s`);
      assert.ok(lockWaitMs(b, others) >= 1000);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
