// AsmEvo-specific gate tests (no GPU, no agent): the language guard, and the rule
// that screening evidence can never enter the lineage — only an accepted formal
// paired-ABBA result can. Mirrors the option wiring in avo_workflow.js with
// ASM_MODE=true / FORMAL_EVIDENCE_MODE=true.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';

import {
  formalPrecommitEnabled, gateOptionsFromArgs, passesCommitGate,
} from '../lib/commit_gate.mjs';
import {
  asmDirectionViolation, constrainLanguageDirections, validateLanguagePatchScope,
} from '../lib/language_guard.mjs';
import { orchestratorOwnsFormal, formalRetestCommand } from '../lib/formal_control.mjs';

const HERE = path.dirname(new URL(import.meta.url).pathname);
const WORKFLOW = readFileSync(path.join(HERE, '..', 'avo_workflow.js'), 'utf8');

const GATE_OPTS = gateOptionsFromArgs({}, true);
const FORMAL_GATE_OPTS = { ...GATE_OPTS, minCommitSpeedup: 1.0, significanceMargin: 0,
  requireFormalEvidence: true };

const formal = (overrides = {}) => ({
  status: 'ok', correctness: 'pass', verified_geomean: 1.01, cv: 0.002,
  protocol: 'paired_abba', formal_status: 'accepted', infrastructure_status: 'healthy',
  screening_only: false, ci_lower: 1.006, ci_upper: 1.014,
  positive_block_fraction: 1.0, calibrated_margin: 0.003,
  aa_calibration_passed: true, bimodal: false, ...overrides,
});
const screening = (overrides = {}) => ({
  status: 'ok', correctness: 'pass', verified_geomean: 1.25, cv: 0.001,
  protocol: 'generated_persistent_reciprocal_role_swap', screening_only: true,
  infrastructure_status: 'healthy', ...overrides,
});

test('formal pre-commit cannot be disabled for AsmEvo', () => {
  assert.equal(formalPrecommitEnabled(true, false), true);
  assert.equal(orchestratorOwnsFormal(true, 'asm'), true);
  assert.match(WORKFLOW, /PRECOMMIT_DIRECTOR_VALIDATE = formalPrecommitEnabled\(/);
  assert.match(WORKFLOW, /let FORMAL_EVIDENCE_MODE = ASM_MODE/);
});

test('the orchestrator formal entry point is asm_formal_retest.sh', () => {
  const cmd = formalRetestCommand({
    languageMode: 'asm', asmWorkflowDir: '/x/asm_layer', irWorkflowDir: '',
    gpuCandidates: '0,1', workspace: '/w', sessionId: 's1',
  });
  assert.deepEqual(cmd, ['bash', '/x/asm_layer/scripts/asm_formal_retest.sh', '0,1', '/w', 's1']);
});

test('a screening win alone never passes the formal commit gate', () => {
  // Even a huge, low-noise screening speedup is not commit evidence.
  assert.equal(passesCommitGate(screening(), 1.0, FORMAL_GATE_OPTS), false);
  assert.equal(passesCommitGate(screening({ verified_geomean: 2.0 }), 1.0, FORMAL_GATE_OPTS), false);
  assert.equal(passesCommitGate(formal({ screening_only: true }), 1.0, FORMAL_GATE_OPTS), false);
  assert.equal(passesCommitGate(formal({ protocol: 'screening' }), 1.0, FORMAL_GATE_OPTS), false);
});

test('an accepted formal paired result passes; any other formal status does not', () => {
  assert.equal(passesCommitGate(formal(), 1.0, FORMAL_GATE_OPTS), true);
  for (const status of ['no_significant_gain', 'unstable', 'infrastructure_unhealthy',
    'correctness_failed', 'artifact_mismatch', 'pending']) {
    assert.equal(passesCommitGate(formal({ formal_status: status }), 1.0, FORMAL_GATE_OPTS),
      false, status);
  }
  assert.equal(passesCommitGate(formal({ correctness: 'fail' }), 1.0, FORMAL_GATE_OPTS), false);
  assert.equal(passesCommitGate(formal({ aa_calibration_passed: false }), 1.0, FORMAL_GATE_OPTS), false);
});

test('a nop-only candidate (paired CI straddles 1.0) is not committed', () => {
  // The harness labels it no_significant_gain; even if mislabeled accepted, the CI
  // lower bound below 1 + calibrated margin must keep it out.
  const nop = formal({ verified_geomean: 1.0002, ci_lower: 0.9991, ci_upper: 1.0013,
    formal_status: 'no_significant_gain', positive_block_fraction: 0.6 });
  assert.equal(passesCommitGate(nop, 1.0, FORMAL_GATE_OPTS), false);
  assert.equal(passesCommitGate({ ...nop, formal_status: 'accepted' }, 1.0, FORMAL_GATE_OPTS), false);
});

test('language guard keeps ASM workers inside kernel.s/window.s', () => {
  const ok = 'diff --git a/kernel.s b/kernel.s\n--- a/kernel.s\n+++ b/kernel.s\n@@ -1 +1 @@\n-a\n+b\n';
  assert.equal(validateLanguagePatchScope(ok, 'asm').ok, true);
  for (const file of ['kernel.py', 'meta.json', 'ref.co', 'launcher.cpp']) {
    const bad = `diff --git a/${file} b/${file}\n--- a/${file}\n+++ b/${file}\n@@ -1 +1 @@\n-a\n+b\n`;
    assert.equal(validateLanguagePatchScope(bad, 'asm').ok, false, file);
  }
  assert.ok(asmDirectionViolation({ title: 'Use HIP graph replay in the host launcher',
    specialty: 'host_runtime', prompt: 'wrap the launch in a hipGraph' }));
  const guarded = constrainLanguageDirections([
    { title: 'host graph capture', specialty: 'host_runtime', prompt: 'hipGraph the launcher',
      focus_files: ['launcher.cpp'] },
  ], { languageMode: 'asm', count: 1, step: 1, failed: [] });
  assert.equal(guarded.directions.length, 1);
  assert.notEqual(guarded.directions[0].specialty, 'host_runtime');
});

test('every formal session keeps its own intake directory (rejected evidence is not overwritten)', () => {
  assert.match(WORKFLOW, /formal_intake\/\$\{label\s*\n?\s*\? `\$\{label\}\$\{sessionId \? `__\$\{sessionId\}` : ''\}`/);
});
