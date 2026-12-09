import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const guard = fileURLToPath(new URL(
  '../../workflows/scripts/formal_session_guard.sh', import.meta.url));
let passed = 0;
function test(name, fn) {
  try { fn(); passed++; console.log(`ok   - ${name}`); }
  catch (error) {
    console.error(`FAIL - ${name}\n      ${error.message}`);
    process.exitCode = 1;
  }
}
function run(work, expected, requested) {
  const env = { ...process.env };
  if (requested == null) delete env.GEAK_FORMAL_SESSION_ID;
  else env.GEAK_FORMAL_SESSION_ID = requested;
  return execFileSync('bash', [guard, work, expected], { encoding: 'utf8', env }).trim();
}
function rejected(work, expected, requested) {
  return spawnSync('bash', [guard, work, expected], {
    encoding: 'utf8', env: { ...process.env, GEAK_FORMAL_SESSION_ID: requested },
  });
}

const work = mkdtempSync(join(tmpdir(), 'formal-session-'));
try {
  test('pins the orchestrator session to the workspace', () => {
    assert.equal(run(work, 'final_123', 'final_123'), 'final_123');
    assert.equal(readFileSync(join(work, '.geak_formal_session_id'), 'utf8').trim(), 'final_123');
  });
  test('allows a transient retry with the identical session', () => {
    assert.equal(run(work, 'final_123', 'final_123'), 'final_123');
  });
  test('legacy two-argument retries reuse the pinned workspace session', () => {
    assert.equal(run(work, '', null), 'final_123');
  });
  test('rejects an environment retry suffix before measurement', () => {
    const result = rejected(work, 'final_123', 'final_123_r2');
    assert.notEqual(result.status, 0);
    assert.match(result.stderr, /does not match expected session/);
  });
  test('rejects changing both requested and expected IDs in a pinned workspace', () => {
    const result = rejected(work, 'final_123_r2', 'final_123_r2');
    assert.notEqual(result.status, 0);
    assert.match(result.stderr, /session identity is immutable/);
  });
} finally {
  rmSync(work, { recursive: true, force: true });
}

if (!process.exitCode) console.log(`\n${passed} formal session guard tests passed.`);
