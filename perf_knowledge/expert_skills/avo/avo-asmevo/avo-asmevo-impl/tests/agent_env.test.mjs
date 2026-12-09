import assert from 'node:assert/strict';
import test from 'node:test';

import { readFileSync } from 'node:fs';

import {
  AGENT_DISALLOWED_TOOLS, DEFAULT_AGENT_BASH_TIMEOUT_MS,
  agentBashTimeoutEnv, agentHeadlessEnv,
} from '../lib/agent_env.mjs';

const minutes = (value) => Number(value) / 60000;

test('headless agents cannot background work the CLI kills at turn end', () => {
  // A director backgrounded its formal paired-ABBA session, ended the turn to
  // wait, and the CLI killed the session mid-replay on exit.
  assert.equal(agentHeadlessEnv().CLAUDE_CODE_DISABLE_BACKGROUND_TASKS, '1');
  assert.deepEqual([...AGENT_DISALLOWED_TOOLS].sort(), ['Monitor', 'ScheduleWakeup']);
  assert.throws(() => { AGENT_DISALLOWED_TOOLS.push('Bash'); });
});

test('director formal gates default every Bash call to the foreground ceiling', () => {
  const env = agentBashTimeoutEnv(40 * 60 * 1000, {
    config: { agent_bash_default_timeout_ms: 5 * 60 * 1000 }, formal: true,
  });
  assert.equal(env.BASH_DEFAULT_TIMEOUT_MS, env.BASH_MAX_TIMEOUT_MS);
  assert.equal(minutes(env.BASH_MAX_TIMEOUT_MS), 38);
  const regular = agentBashTimeoutEnv(40 * 60 * 1000);
  assert.equal(Number(regular.BASH_DEFAULT_TIMEOUT_MS), DEFAULT_AGENT_BASH_TIMEOUT_MS);
});

test('run_avo spawns every agent with the headless environment and tool denylist', () => {
  const src = readFileSync(new URL('../run_avo.mjs', import.meta.url), 'utf8');
  const spawnFn = src.slice(src.indexOf('function spawnClaudeProcess'));
  assert.match(spawnFn, /'--disallowedTools', \.\.\.AGENT_DISALLOWED_TOOLS\]/);
  assert.match(spawnFn, /\.\.\.agentHeadlessEnv\(\)/);
  assert.match(spawnFn, /formal: agentLabelDefersReap\(label\)/);
  assert.equal((src.match(/spawn\(CLAUDE_BIN/g) || []).length, 1);
});

test('per-call agent env reaches the spawned CLI', () => {
  const src = readFileSync(new URL('../run_avo.mjs', import.meta.url), 'utf8');
  assert.match(src, /spawnClaude\(fullPrompt, label, remainingMs, opts\.env \|\| \{\}\)/);
  assert.match(src, /spawnClaudeProcess\(prompt, label, timeoutMs, extraEnv\)/);
  const spawnFn = src.slice(src.indexOf('function spawnClaudeProcess'));
  // AsmEvo inserts GEAK_FORMAL_RETEST_FORBIDDEN=1 between the headless env and the
  // per-call env; per-call env (e.g. the orchestrator's) still wins.
  assert.match(spawnFn,
    /\.\.\.agentHeadlessEnv\(\),[\s\S]*?GEAK_FORMAL_RETEST_FORBIDDEN: '1',\s*\.\.\.extraEnv,/);
});

test('agent Bash tool outlives multi-minute benchmarks by default', () => {
  // Claude Code's 2 min default SIGTERMed >= 4 min generated-persistent runs,
  // which the harness reported as `exited -15` infrastructure_unhealthy.
  const env = agentBashTimeoutEnv(40 * 60 * 1000);
  assert.equal(Number(env.BASH_DEFAULT_TIMEOUT_MS), DEFAULT_AGENT_BASH_TIMEOUT_MS);
  assert.ok(minutes(env.BASH_DEFAULT_TIMEOUT_MS) >= 10);
  assert.equal(minutes(env.BASH_MAX_TIMEOUT_MS), 38);
});

test('agent Bash timeouts stay below the agent deadline', () => {
  for (const agentMs of [5 * 60 * 1000, 10 * 60 * 1000, 20 * 60 * 1000]) {
    const env = agentBashTimeoutEnv(agentMs);
    assert.ok(Number(env.BASH_MAX_TIMEOUT_MS) < agentMs);
    assert.ok(Number(env.BASH_DEFAULT_TIMEOUT_MS) <= Number(env.BASH_MAX_TIMEOUT_MS));
  }
});

test('explicit configuration wins and is still bounded by the agent deadline', () => {
  const configured = agentBashTimeoutEnv(60 * 60 * 1000, {
    config: { agent_bash_default_timeout_ms: 15 * 60 * 1000 },
    env: { BASH_DEFAULT_TIMEOUT_MS: '120000', BASH_MAX_TIMEOUT_MS: '3000000' },
  });
  assert.equal(minutes(configured.BASH_DEFAULT_TIMEOUT_MS), 15);
  assert.equal(minutes(configured.BASH_MAX_TIMEOUT_MS), 50);

  const inherited = agentBashTimeoutEnv(60 * 60 * 1000, {
    env: { BASH_DEFAULT_TIMEOUT_MS: '120000' },
  });
  assert.equal(minutes(inherited.BASH_DEFAULT_TIMEOUT_MS), 2);

  const oversized = agentBashTimeoutEnv(20 * 60 * 1000, {
    config: { agent_bash_max_timeout_ms: 5 * 60 * 60 * 1000 },
  });
  assert.equal(minutes(oversized.BASH_MAX_TIMEOUT_MS), 18);
});
