import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';

import {
  DEFAULT_LIVENESS_INTERVAL_MS, createLiveness, livenessIntervalMs, mergeHeartbeat,
} from '../lib/liveness.mjs';

const stateDir = () => mkdtempSync(path.join(tmpdir(), 'avo-liveness-'));
const readBeat = (dir) => JSON.parse(readFileSync(path.join(dir, 'heartbeat.json'), 'utf8'));

function manualClock(start = 1_800_000_000_000) {
  let now = start;
  let tick = null;
  return {
    now: () => now,
    advance(ms) { now += ms; },
    setIntervalFn(fn) { tick = fn; return { unref() {} }; },
    clearIntervalFn() { tick = null; },
    fire() { if (tick) tick(); },
  };
}

test('interval comes from env, then config, and 0 disables the pulse', () => {
  assert.equal(livenessIntervalMs(), DEFAULT_LIVENESS_INTERVAL_MS);
  assert.equal(livenessIntervalMs({ config: { heartbeat_interval_s: 45 } }), 45_000);
  assert.equal(livenessIntervalMs({
    env: { GEAK_HEARTBEAT_INTERVAL_S: '10' }, config: { heartbeat_interval_s: 45 },
  }), 10_000);
  assert.equal(livenessIntervalMs({ env: { GEAK_HEARTBEAT_INTERVAL_S: '0' } }), 0);
  assert.equal(livenessIntervalMs({ env: { GEAK_HEARTBEAT_INTERVAL_S: '0.01' } }), 1000);
});

test('pulse names running agents during a long phase without touching loop progress', () => {
  const dir = stateDir();
  writeFileSync(path.join(dir, 'heartbeat.json'), JSON.stringify({
    phase: 'evolve', step: 4, commits: 1, ts: 100, iso: 'loop',
  }));
  const clock = manualClock();
  const live = createLiveness({
    intervalMs: 30_000, hostname: 'node-a', pid: 42, ...clock,
  });
  live.setStateDir(dir);
  live.start();
  live.setPhase('Evolve');
  const doneScreen = live.agentStarted('verify_screen:variation_0004_3');
  clock.advance(5_000);
  live.agentStarted('director:precommit avo-v1');
  clock.advance(60_000);
  clock.fire();

  const beat = readBeat(dir);
  assert.equal(beat.step, 4);
  assert.equal(beat.commits, 1);
  assert.equal(beat.ts, 100);
  assert.equal(beat.hostname, 'node-a');
  assert.equal(beat.pid, 42);
  assert.equal(beat.runtime_phase, 'Evolve');
  assert.equal(beat.sub_phase, 'verify_screen:variation_0004_3, director:precommit avo-v1');
  assert.deepEqual(beat.active_agents.map((a) => a.running_s), [65, 60]);
  assert.equal(beat.alive_ts, clock.now() / 1000);

  doneScreen();
  assert.equal(readBeat(dir).sub_phase, 'director:precommit avo-v1');
  live.stop();
});

test('no state dir yet means no write; registering it flushes immediately', () => {
  const dir = stateDir();
  const clock = manualClock();
  const live = createLiveness({ intervalMs: 30_000, hostname: 'h', pid: 1, ...clock });
  live.agentStarted('benchmark_engineer');
  assert.equal(live.pulse(), false);
  live.setStateDir(dir);
  assert.equal(readBeat(dir).sub_phase, 'benchmark_engineer');
});

test('a torn heartbeat file is left alone instead of being clobbered', () => {
  const dir = stateDir();
  const file = path.join(dir, 'heartbeat.json');
  writeFileSync(file, '{"step": 4, "comm');
  assert.equal(mergeHeartbeat(dir, { alive_ts: 1 }), false);
  assert.equal(readFileSync(file, 'utf8'), '{"step": 4, "comm');
});

test('disabled interval never schedules a timer', () => {
  let scheduled = false;
  const live = createLiveness({
    intervalMs: 0,
    setIntervalFn: () => { scheduled = true; return {}; },
  });
  live.start();
  assert.equal(scheduled, false);
});
