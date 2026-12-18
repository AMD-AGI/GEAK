import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import {
  AGENT_TAG_VAR, agentLabelDefersReap, pidsWithTag, reapTagged,
  waitForTaggedIdle,
} from '../lib/agent_reaper.mjs';

// A fake /proc, so the scanning rules can be asserted without racing real processes.
function fakeProc(processes) {
  const root = mkdtempSync(join(tmpdir(), 'avo-proc-'));
  for (const [pid, environ] of Object.entries(processes)) {
    mkdirSync(join(root, pid), { recursive: true });
    if (environ !== null) {
      writeFileSync(join(root, pid, 'environ'), `${environ.join('\0')}\0`);
    }
  }
  mkdirSync(join(root, 'self'), { recursive: true });
  writeFileSync(join(root, 'sys'), '');
  return root;
}

const sleep = (ms) => new Promise((done) => { setTimeout(done, ms); });
const alive = (pid) => {
  try { process.kill(pid, 0); return true; } catch { return false; }
};

/** True only while `pid` is still our escapee (guards against PID reuse). */
function isEscapee(pid, marker) {
  if (!alive(pid)) return false;
  try {
    const cmdline = readFileSync(`/proc/${pid}/cmdline`, 'utf8');
    return cmdline.includes(marker);
  } catch {
    return false;
  }
}

test('director precommit labels defer reap so formal harnesses can finish', () => {
  assert.equal(agentLabelDefersReap('director:precommit avo-v1'), true);
  assert.equal(agentLabelDefersReap('director:final'), true);
  assert.equal(agentLabelDefersReap('benchmark_engineer'), false);
});

test('waitForTaggedIdle returns once tagged pids drain', async () => {
  let remaining = [1, 2];
  const result = await waitForTaggedIdle('t', {
    deadlineMs: Date.now() + 5_000,
    pollMs: 1,
    sleep: async () => { remaining = []; },
    listPids: () => remaining,
  });
  assert.equal(result.idle, true);
  assert.equal(result.remaining, 0);
  assert.ok(result.waitedMs >= 0);
});

test('waitForTaggedIdle reports leftovers when the deadline expires', async () => {
  let now = 1000;
  const result = await waitForTaggedIdle('t', {
    deadlineMs: 1030,
    pollMs: 10,
    now: () => now,
    sleep: async () => { now += 20; },
    listPids: () => [9],
  });
  assert.equal(result.idle, false);
  assert.equal(result.remaining, 1);
});

test('the tag finds descendants and ignores everything else', () => {
  const proc = fakeProc({
    100: [`${AGENT_TAG_VAR}=abc`, 'PATH=/usr/bin'],
    101: ['PATH=/usr/bin'],
    102: [`${AGENT_TAG_VAR}=other`],
    // A substring of the tag must not match: tags are compared whole.
    103: [`${AGENT_TAG_VAR}=abcdef`],
    // Another user's process, unreadable rather than absent.
    104: null,
    105: [`${AGENT_TAG_VAR}=abc`],
  });
  assert.deepEqual(pidsWithTag('abc', { proc, self: 0 }).sort((a, b) => a - b), [100, 105]);
  assert.deepEqual(pidsWithTag('', { proc, self: 0 }), []);
  assert.deepEqual(pidsWithTag('abc', { proc, self: 100 }), [105]);
});

test('a missing /proc yields no victims rather than throwing', () => {
  assert.deepEqual(pidsWithTag('abc', { proc: join(tmpdir(), 'avo-no-such-proc') }), []);
});

test('reaping escalates to SIGKILL only for what survived the grace period', () => {
  const proc = fakeProc({ 200: [`${AGENT_TAG_VAR}=t`], 201: [`${AGENT_TAG_VAR}=t`] });
  const signals = [];
  let escalate = null;
  const count = reapTagged('t', {
    proc,
    self: 0,
    kill: (pid, signal) => signals.push([pid, signal]),
    schedule: (fn) => { escalate = fn; return { unref() {} }; },
  });
  assert.equal(count, 2);
  // Group-leader kill may add -pid companion signals; require at least the
  // direct SIGTERMs and then the escalated SIGKILLs.
  assert.deepEqual(
    signals.filter(([pid]) => pid > 0).sort((a, b) => a[0] - b[0]),
    [[200, 'SIGTERM'], [201, 'SIGTERM']],
  );
  escalate();
  assert.deepEqual(
    signals.filter(([pid]) => pid > 0).slice(2).sort((a, b) => a[0] - b[0]),
    [[200, 'SIGKILL'], [201, 'SIGKILL']],
  );
});

test('nothing tagged means no signals and no escalation is scheduled', () => {
  const proc = fakeProc({ 300: ['PATH=/usr/bin'] });
  let scheduled = false;
  const count = reapTagged('t', {
    proc,
    self: 0,
    kill: () => assert.fail('signalled an untagged process'),
    schedule: () => { scheduled = true; return { unref() {} }; },
  });
  assert.equal(count, 0);
  assert.equal(scheduled, false);
});

test('a background loop that escapes the agent process group is still reaped', async () => {
  // The real failure: a worker wrote its own driver script and launched it with
  // setsid, so it left the agent's process group. Killing that group could not
  // reach it, and it relaunched a benchmark after the run had been torn down.
  const tag = `test-${process.pid}-${Date.now()}`;
  const dir = mkdtempSync(join(tmpdir(), 'avo-escape-'));
  const marker = `loop-${process.pid}-${Date.now()}.sh`;
  const script = join(dir, marker);
  const pidFile = `${script}.pid`;
  // Escapee records its own pid: `setsid -f` exits immediately, so shell $!
  // is not the lasting process.
  writeFileSync(script, `echo $$ > '${pidFile}'\nwhile true; do sleep 0.2; done\n`);

  // The escapee's own stdio goes to /dev/null: inheriting the pipe would hold it
  // open and the agent would never look finished. `setsid -f` is required when
  // the launcher is already a session leader (detached spawn).
  const agent = spawn('/bin/sh', [
    '-c',
    `setsid -f /bin/sh '${script}' >/dev/null 2>&1; exit 0`,
  ], {
    env: { ...process.env, [AGENT_TAG_VAR]: tag },
    stdio: 'ignore',
    detached: true,
  });
  await new Promise((done) => agent.on('exit', done));

  let escapee = 0;
  for (let i = 0; i < 40 && !existsSync(pidFile); i += 1) await sleep(50);
  assert.equal(existsSync(pidFile), true, 'escapee never wrote its pid');
  escapee = Number(readFileSync(pidFile, 'utf8').trim());
  assert.ok(escapee > 0, `bad escapee pid (${escapee})`);
  assert.equal(
    isEscapee(escapee, marker), true,
    'the escapee should outlive its agent');

  // /proc/<pid>/stat field 5 = pgrp (after comm); setsid makes escapee its own leader.
  const stat = readFileSync(`/proc/${escapee}/stat`, 'utf8');
  const pgrp = Number(stat.slice(stat.lastIndexOf(')') + 2).split(' ')[2]);
  assert.equal(pgrp, escapee, 'setsid escapee should lead its own process group');
  assert.notEqual(pgrp, agent.pid, 'setsid should have left the agent process group');

  assert.ok(pidsWithTag(tag).includes(escapee), 'the tag should still find it');
  const graceMs = 500;
  // Keep the escalate timer referenced so parallel suites cannot drop SIGKILL.
  assert.equal(reapTagged(tag, {
    graceMs,
    schedule: (fn, ms) => setTimeout(fn, ms),
  }) >= 1, true);

  // Wait past the SIGKILL escalation, then poll; identity-check the pid so a
  // recycled PID cannot look like a surviving escapee.
  await sleep(graceMs + 100);
  for (let waited = 0; waited < 60 && isEscapee(escapee, marker); waited += 1) {
    await sleep(50);
  }
  assert.equal(
    isEscapee(escapee, marker), false,
    'the escaped loop should have been reaped');
});
