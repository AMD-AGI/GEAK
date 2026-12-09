// Unit tests for the deterministic AVO commit gate.
// Run on the rig (node not required locally):  node tests/commit_gate.test.mjs
// Exit code 0 = all pass; non-zero = failure (CI-friendly).

import assert from 'node:assert/strict';
import { join } from 'node:path';
import {
  authoritativeFormalValidation, authoritativeSourcePairedValidation,
  classifyFinalValidation, clearsFinalGate, filterFormalPerCase, finalGateNominationFloor,
  FORMAL_EVIDENCE_REJECTED, measuredFinalGeomean, noCandidateFinalValidation,
  plausiblyClearsFinalGate, projectParentRelativeVerify,
  formalPrecommitEnabled, gateOptionsFromArgs, geomean, geomeanPerCase, isRetryableFormalArtifactError,
  normalizeDirectorValidation,
  normalizeFormalShapeCases, normalizeMissingFormalReport,
  normalizeSourcePairedReport, passesCommitGate,
  resolveFormalDirectorReportPath, waitForFormalDirectorReportPath,
} from '../lib/commit_gate.mjs';

let passed = 0;
const pending = [];
function test(name, fn) {
  try {
    const result = fn();
    if (result && typeof result.then === 'function') {
      pending.push(result.then(() => {
        passed++;
        console.log(`ok   - ${name}`);
      }).catch((e) => {
        console.error(`FAIL - ${name}\n      ${e.message}`);
        process.exitCode = 1;
      }));
      return;
    }
    passed++;
    console.log(`ok   - ${name}`);
  } catch (e) {
    console.error(`FAIL - ${name}\n      ${e.message}`);
    process.exitCode = 1;
  }
}
const approx = (a, b, eps = 1e-6) => Math.abs(a - b) <= eps;

// --- geomean -------------------------------------------------------------
test('geomean of [1.6,1.4] ~= 1.4967', () => {
  assert.ok(approx(geomean([1.6, 1.4]), Math.sqrt(1.6 * 1.4)));
});
test('geomean ignores non-positive / non-finite', () => {
  assert.ok(approx(geomean([2.0, 0, -1, NaN, 2.0]), 2.0));
});
test('geomean of empty -> 0', () => assert.equal(geomean([]), 0));
test('geomeanPerCase reads .speedup', () => {
  assert.ok(approx(geomeanPerCase([{ speedup: 4 }, { speedup: 1 }]), 2.0));
});

test('missing formal report preserves zero-candidate no-significant-gain', () => {
  const value = normalizeMissingFormalReport({
    validation_status: 'no_significant_gain', correctness: 'pass',
    infrastructure_status: 'healthy', aa_calibration_passed: false,
  }, '/missing/realcap_paired_result.json', true);
  assert.equal(value.validation_status, 'no_significant_gain');
  assert.equal(value.formal_status, 'not_run');
  assert.equal(value.infrastructure_status, 'healthy');
  assert.equal(value.aa_calibration_passed, null);
  assert.equal(
    classifyFinalValidation(value, true).status, 'no_significant_gain');
});

test('missing formal report still fails closed for a promoted candidate', () => {
  assert.equal(normalizeMissingFormalReport({
    validation_status: 'no_significant_gain', correctness: 'pass',
  }, '/missing/report.json', false), null);
});

test('resolveFormalDirectorReportPath prefers in-eval benchmark_report', () => {
  const evalDir = '/tmp/avo-eval-dir';
  const declared = join(
    evalDir, 'director_precommit', 'precommit_v1', 'paired_result.json');
  const canonical = join(
    evalDir, 'validation_workspace_precommit_v1', 'paired_result.json');
  const existing = new Set([declared]);
  const resolved = resolveFormalDirectorReportPath({
    evalDir,
    label: 'precommit_v1',
    sourcePaired: true,
    validation: {
      validation_status: 'accepted',
      benchmark_report: declared,
    },
    existsSync: (path) => existing.has(path),
  });
  assert.equal(resolved.reportPath, declared);
  assert.equal(resolved.source, 'validation.benchmark_report');
  assert.equal(resolved.preferredPath, canonical);
});

test('resolveFormalDirectorReportPath falls back to director_precommit', () => {
  const evalDir = '/tmp/avo-eval-dir';
  const preDir = join(
    evalDir, 'director_precommit', 'precommit_v1', 'paired_result.json');
  const existing = new Set([preDir]);
  const resolved = resolveFormalDirectorReportPath({
    evalDir,
    label: 'precommit_v1',
    sourcePaired: true,
    validation: { validation_status: 'accepted' },
    existsSync: (path) => existing.has(path),
  });
  assert.equal(resolved.reportPath, preDir);
  assert.equal(resolved.source, 'director_precommit_label');
});

test('resolveFormalDirectorReportPath uses canonical validation_workspace', () => {
  const evalDir = '/tmp/avo-eval-dir';
  const canonical = join(
    evalDir, 'validation_workspace_precommit_v1', 'paired_result.json');
  const existing = new Set([canonical]);
  const resolved = resolveFormalDirectorReportPath({
    evalDir,
    label: 'precommit_v1',
    sourcePaired: true,
    validation: null,
    existsSync: (path) => existing.has(path),
  });
  assert.equal(resolved.reportPath, canonical);
  assert.equal(resolved.source, 'canonical_validation_workspace');
});

test('resolveFormalDirectorReportPath ignores paths outside evalDir', () => {
  const evalDir = '/tmp/avo-eval-dir';
  const outside = '/tmp/other/paired_result.json';
  const existing = new Set([outside]);
  const resolved = resolveFormalDirectorReportPath({
    evalDir,
    label: 'precommit_v1',
    sourcePaired: true,
    validation: { benchmark_report: outside },
    existsSync: (path) => existing.has(path),
  });
  assert.equal(resolved.reportPath, null);
  assert.ok(resolved.preferredPath.endsWith(
    join('validation_workspace_precommit_v1', 'paired_result.json')));
});

test('resolveFormalDirectorReportPath skips a lexical in-tree symlink escape', () => {
  const evalDir = '/tmp/avo-eval-dir';
  const escaped = join(evalDir, 'declared', 'paired_result.json');
  const canonical = join(
    evalDir, 'validation_workspace_precommit_v1', 'paired_result.json');
  const existing = new Set([escaped, canonical]);
  const realpaths = new Map([
    [evalDir, '/real/eval'],
    [escaped, '/real/outside/paired_result.json'],
    [canonical, '/real/eval/validation_workspace_precommit_v1/paired_result.json'],
  ]);
  const resolved = resolveFormalDirectorReportPath({
    evalDir,
    label: 'precommit_v1',
    sourcePaired: true,
    validation: { benchmark_report: escaped },
    existsSync: (path) => existing.has(path),
    realpathSync: (path) => realpaths.get(path) || path,
  });
  assert.equal(resolved.reportPath, canonical);
  assert.equal(resolved.source, 'canonical_validation_workspace');
});

test('resolveFormalDirectorReportPath rejects unknown Source report layouts', () => {
  const evalDir = '/tmp/avo-eval-dir';
  const unknown = join(evalDir, 'ad_hoc', 'paired_result.json');
  const resolved = resolveFormalDirectorReportPath({
    evalDir,
    label: 'precommit_v1',
    sourcePaired: true,
    validation: { benchmark_report: unknown },
    existsSync: (path) => path === unknown,
  });
  assert.equal(resolved.reportPath, null);
});

test('resolveFormalDirectorReportPath rejects wrong report basename', () => {
  const evalDir = '/tmp/avo-eval-dir';
  const wrong = join(
    evalDir, 'director_precommit', 'precommit_v1', 'notes.json');
  const existing = new Set([wrong]);
  const resolved = resolveFormalDirectorReportPath({
    evalDir,
    label: 'precommit_v1',
    sourcePaired: true,
    validation: { benchmark_report: wrong },
    existsSync: (path) => existing.has(path),
  });
  assert.equal(resolved.reportPath, null);
});

test('waitForFormalDirectorReportPath polls until the IR report appears', async () => {
  const evalDir = '/tmp/avo-eval-ir-precommit';
  const report = join(
    evalDir, 'validation_workspace_precommit_v1', 'realcap_paired_result.json');
  const existing = new Set();
  let ticks = 0;
  const resolved = await waitForFormalDirectorReportPath({
    evalDir,
    label: 'precommit_v1',
    sourcePaired: false,
    validation: null,
    existsSync: (path) => existing.has(path),
    timeoutMs: 5_000,
    pollMs: 1,
    sleep: async () => {
      ticks += 1;
      if (ticks >= 2) existing.add(report);
    },
  });
  assert.equal(resolved.reportPath, report);
  assert.equal(resolved.source, 'canonical_validation_workspace');
  assert.ok(resolved.waitedMs >= 0);
  assert.ok(ticks >= 2);
});

test('formal artifact retry recognizes publication races only', () => {
  assert.equal(isRetryableFormalArtifactError(
    new Error('source canonical correctness report is unreadable (ENOENT)')), true);
  assert.equal(isRetryableFormalArtifactError(
    new Error('source paired baseline /tmp/x is invalid (ENOENT)')), true);
  assert.equal(isRetryableFormalArtifactError(
    new Error("ENOENT: no such file or directory, open '/x/paired_result.json'")),
  true);
  assert.equal(isRetryableFormalArtifactError(
    new Error('source paired baseline has no matching file')), false);
  assert.equal(isRetryableFormalArtifactError(
    new Error('source paired report session identity mismatch')), false);
});

test('waitForFormalDirectorReportPath times out without inventing a path', async () => {
  const evalDir = '/tmp/avo-eval-ir-missing';
  const resolved = await waitForFormalDirectorReportPath({
    evalDir,
    label: 'precommit_v1',
    sourcePaired: false,
    validation: null,
    existsSync: () => false,
    timeoutMs: 20,
    pollMs: 5,
    sleep: async () => {},
    now: (() => {
      let t = 0;
      return () => {
        t += 10;
        return t;
      };
    })(),
  });
  assert.equal(resolved.reportPath, null);
  assert.ok(resolved.preferredPath.includes('realcap_paired_result.json'));
});

// --- gate: defaults (epsilon=0.001, floor=1.0, margin=0.01) ---------------
const ok = (g) => ({ status: 'ok', correctness: 'pass', verified_geomean: g });

test('commits when clearly above best + margin', () => {
  assert.equal(passesCommitGate(ok(1.20), 1.0), true);
});
test('rejects when correctness fails', () => {
  assert.equal(passesCommitGate({ status: 'ok', correctness: 'fail', verified_geomean: 2.0 }, 1.0), false);
});
test('rejects failed status', () => {
  assert.equal(passesCommitGate({ status: 'failed', correctness: 'pass', verified_geomean: 2.0 }, 1.0), false);
});
test('rejects lazy ~1.0x rewrite (anti-lazy floor)', () => {
  assert.equal(passesCommitGate(ok(1.0), 1.0), false);
  assert.equal(passesCommitGate(ok(1.0005), 1.0), false); // below 1+margin over baseline
});
test('rejects within-noise tie vs best (significance margin)', () => {
  // best=1.50, candidate=1.505 (<1%) must NOT commit with margin=0.01
  assert.equal(passesCommitGate(ok(1.505), 1.50), false);
});
test('commits when it clears best by > margin', () => {
  assert.equal(passesCommitGate(ok(1.52), 1.50), true); // 1.52 >= 1.50*1.01=1.515
});
test('rejects non-positive / missing geomean', () => {
  assert.equal(passesCommitGate(ok(0), 1.0), false);
  assert.equal(passesCommitGate({ status: 'ok', correctness: 'pass' }, 1.0), false);
  assert.equal(passesCommitGate(null, 1.0), false);
});

// --- gate: custom opts ---------------------------------------------------
test('higher anti-lazy floor blocks small gains', () => {
  assert.equal(passesCommitGate(ok(1.03), 1.0, { minCommitSpeedup: 1.05 }), false);
  assert.equal(passesCommitGate(ok(1.06), 1.0, { minCommitSpeedup: 1.05 }), true);
});
test('zero margin reverts to epsilon-tolerant tie', () => {
  assert.equal(passesCommitGate(ok(1.50), 1.50, { significanceMargin: 0 }), true);
});
test('ASM-tuned margin (0.3%) commits a clean sub-0.5% micro-gain the default (0.5%) floors out', () => {
  // ASM instruction-level wins are sub-1%; with a clean measurement (cv~0) a +0.4%
  // gain should commit under the ASM default but NOT under the HIP/Triton default.
  const v = (g, cv) => ({ status: 'ok', correctness: 'pass', verified_geomean: g, cv });
  const asm = { significanceMargin: 0.003, noiseK: 0.85 };
  const def = { significanceMargin: 0.005, noiseK: 0.85 };
  assert.equal(passesCommitGate(v(1.004, 0.0), 1.0, asm), true);
  assert.equal(passesCommitGate(v(1.004, 0.0), 1.0, def), false);
  // Still variance-aware: a +0.4% "win" with 1% noise is rejected even for ASM.
  assert.equal(passesCommitGate(v(1.004, 0.01), 1.0, asm), false);
});

// --- gate: variance-aware margin (C1) ------------------------------------
const okv = (g, cv) => ({ status: 'ok', correctness: 'pass', verified_geomean: g, cv });

test('high measured noise widens the required margin', () => {
  // best=1.50, cand=1.55 (+3.3%). cv=5% -> need >5% over best (>=1.575) -> reject.
  assert.equal(passesCommitGate(okv(1.55, 0.05), 1.50), false);
  // a clearly-above-noise gain commits.
  assert.equal(passesCommitGate(okv(1.60, 0.05), 1.50), true);   // 1.60 >= 1.50*1.05=1.575
});
test('low noise falls back to the fixed significance margin', () => {
  // cv=0.2% < margin 1% -> margin stays 1% -> 1.52 vs 1.50 commits as before.
  assert.equal(passesCommitGate(okv(1.52, 0.002), 1.50), true);
});
test('noiseK scales the noise band', () => {
  // cv=2%, noiseK=2 -> margin 4% -> 1.55 (+3.3%) rejected; default noiseK=1 would pass.
  assert.equal(passesCommitGate(okv(1.55, 0.02), 1.50, { noiseK: 2 }), false);
  assert.equal(passesCommitGate(okv(1.55, 0.02), 1.50), true);
});
test('absent cv -> identical to legacy fixed-margin gate', () => {
  assert.equal(passesCommitGate(ok(1.52), 1.50), true);
  assert.equal(passesCommitGate(ok(1.505), 1.50), false);
});

test('requires CV for micro-gain when configured', () => {
  const opts = { significanceMargin: 0.002, noiseK: 0.2, minCommitSpeedup: 1.0, requireCvForMicroGain: true, microGainCeiling: 1.02 };
  assert.equal(passesCommitGate(ok(1.01), 1.0, opts), false);
  assert.equal(passesCommitGate(okv(1.01, 0.0), 1.0, opts), true);
  assert.equal(passesCommitGate(ok(1.03), 1.0, opts), true);
});

// --- formal paired evidence ------------------------------------------------
const formal = (overrides = {}) => ({
  status: 'ok',
  correctness: 'pass',
  verified_geomean: 1.10,
  cv: 0.005,
  protocol: 'paired_abba',
  formal_status: 'accepted',
  infrastructure_status: 'healthy',
  screening_only: false,
  ci_lower: 1.08,
  ci_upper: 1.12,
  positive_block_fraction: 0.9,
  calibrated_margin: 0.01,
  aa_calibration_passed: true,
  bimodal: false,
  ...overrides,
});
const formalOpts = { requireFormalEvidence: true, significanceMargin: 0.002, noiseK: 0.85 };
const harnessReport = (overrides = {}) => ({
  schema_version: 2,
  session_id: 'test-session',
  protocol: 'paired_abba',
  status: 'accepted',
  transient_failures: 0,
  correctness: {
    status: 'pass',
    backend: 'generated-persistent',
    method: 'private_capture_view_baseline_candidate',
    regions_identical: 12,
    regions_equivalent: 12,
    regions_total: 12,
    capture_identity_sha256: 'c'.repeat(64),
    reference_output_sha256: 'd'.repeat(64),
    candidate_output_sha256: 'd'.repeat(64),
    validation_policy_sha256: '',
  },
  health: { status: 'healthy' },
  artifact: {
    baseline_sha256: 'a'.repeat(64),
    candidate_sha256: 'b'.repeat(64),
    capture_identity_sha256: 'c'.repeat(64),
    disk_verified: true,
  },
  device: {
    physical_gpu_uuid: '0x1234',
    physical_gpu_bdf: '0000:01:00.0',
  },
  measurement_contract: {
    health_scope: 'per block',
    timing_scope: 'hip_event_launch_to_complete',
    backend_protocol: 'hip_abi_persistent_reciprocal_role_swap',
    performance_backend: 'generated-persistent',
    correctness_backend: 'generated-persistent',
    correctness_method: 'private_capture_view_baseline_candidate',
  },
  blocks: Array.from({ length: 5 }, () => ({})),
  aa_blocks: Array.from({ length: 3 }, () => ({})),
  block_health: [
    ...Array.from({ length: 3 }, (_, index) => ({
      phase: 'aa_slot_calibration', index,
      before: { formal_checks: {} }, after: { formal_checks: {} },
    })),
    ...Array.from({ length: 5 }, (_, index) => ({
      phase: 'ab_reciprocal', index,
      before: { formal_checks: {} }, after: { formal_checks: {} },
    })),
  ],
  statistics: {
    speedup_estimate: 1.10,
    speedup_ci95: [1.08, 1.12],
    speedup_cv: 0.005,
    positive_block_fraction: 1.0,
    calibrated_margin: 0.01,
    baseline_us_median: 100.0,
    candidate_us_median: 90.909,
    aa_calibration_passed: true,
    bimodal: false,
  },
  ...overrides,
});

const sourcePairedReport = (overrides = {}) => ({
  schema: 'director_source_paired_v1',
  formal_session_id: 'source-session',
  protocol: 'paired_abba',
  validation_status: 'accepted',
  formal_status: 'accepted',
  infrastructure_status: 'healthy',
  evidence_scope: 'formal',
  screening_only: false,
  calibrated_margin: 0.03,
  aa_calibration_passed: true,
  bimodal: false,
  baseline_is_true_original: true,
  grants: 2,
  pairs_per_grant: 3,
  total_pairs: 6,
  regime: { stable: true },
  per_case: [
    { name: 'c32', baseline_ms: 12, optimized_ms: 10, speedup: 1.2 },
    { name: 'c64', baseline_ms: 24, optimized_ms: 20, speedup: 1.2 },
  ],
  primary_geomean: 1.2,
  stats: {
    geomean: {
      ci_low: 1.10,
      ci_high: 1.25,
      cv: 0.02,
      n: 6,
      pairs_favoring_candidate: 6,
    },
  },
  pairs: Array.from({ length: 6 }, () => ({ ratio: { geomean: 1.2 } })),
  ...overrides,
});
const sourceValidation = (overrides = {}) => ({
  correctness: 'pass',
  validation_status: 'accepted',
  infrastructure_status: 'healthy',
  screening_only: false,
  aa_calibration_passed: true,
  calibrated_margin: 0.03,
  bimodal: false,
  benchmark_report: '/expected/paired_result.json',
  ...overrides,
});
const sourceArtifact = (overrides = {}) => ({
  disk_verified: true,
  original_baseline_path: '/expected/kernel.py',
  ...overrides,
});

test('formal_shape_cases filters diagnostic c2 out of commit geomean', () => {
  assert.deepEqual(normalizeFormalShapeCases('c32, c64'), ['c32', 'c64']);
  const rows = [
    { name: 'c2', baseline_ms: 0.2, optimized_ms: 0.3, speedup: 0.67 },
    { name: 'c32', baseline_ms: 12, optimized_ms: 8.5, speedup: 1.41 },
    { name: 'c64', baseline_ms: 24, optimized_ms: 17, speedup: 1.41 },
  ];
  const gated = filterFormalPerCase(rows, ['c32', 'c64']);
  assert.equal(gated.length, 2);
  assert.ok(approx(geomeanPerCase(gated), 1.41));
  const value = authoritativeSourcePairedValidation(
    sourceValidation({
      director_verified_speedup_geomean: 99,
      formal_shape_cases: ['c32', 'c64'],
    }),
    sourcePairedReport({
      per_case: rows,
      // Ungated primary would be dragged by c2; gate must ignore it.
      primary_geomean: geomeanPerCase(rows),
      formal_shape_cases: ['c32', 'c64'],
      formal_pairs: {
        scope_cases: ['c32', 'c64'],
        pairs: Array.from(
          { length: 4 }, () => ({ ratio: { geomean: 1.41 } })),
      },
      formal_stats: {
        scope_cases: ['c32', 'c64'],
        primary_geomean: 1.41,
        ci_low: 1.35,
        ci_high: 1.47,
        cv: 0.03,
        n: 4,
        pairs_favoring_candidate: 4,
      },
    }),
    '/expected/paired_result.json',
    'source-session',
    sourceArtifact(),
  );
  assert.ok(approx(value.director_verified_speedup_geomean, 1.41));
  assert.deepEqual(
    value.per_case.map((item) => item.name), ['c32', 'c64']);
  assert.equal(value.diagnostic_per_case.length, 3);
  assert.equal(value.ci_lower, 1.35);
  assert.equal(value.cv, 0.03);
  assert.equal(value.positive_block_fraction, 1);
});

test('shape-gated Source evidence fails closed without matching scoped aggregates', () => {
  const gated = {
    formal_shape_cases: ['c32', 'c64'],
    per_case: [
      { name: 'c2', baseline_ms: 0.2, optimized_ms: 0.3, speedup: 0.67 },
      ...sourcePairedReport().per_case,
    ],
  };
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation({ formal_shape_cases: ['c32', 'c64'] }),
    sourcePairedReport(gated),
    '/expected/paired_result.json', 'source-session',
    sourceArtifact(),
  ), /scoped formal_stats\/formal_pairs/);

  const scoped = {
    ...gated,
    formal_pairs: {
      scope_cases: ['c32'],
      pairs: Array.from(
        { length: 3 }, () => ({ ratio: { geomean: 1.2 } })),
    },
    formal_stats: {
      scope_cases: ['c32'],
      primary_geomean: 1.2,
      ci_low: 1.1,
      ci_high: 1.3,
      cv: 0.02,
      n: 3,
      pairs_favoring_candidate: 3,
    },
  };
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation({ formal_shape_cases: ['c32', 'c64'] }),
    sourcePairedReport(scoped),
    '/expected/paired_result.json', 'source-session',
    sourceArtifact(),
  ), /scoped evidence cases do not match/);
});

test('allowlist naming every reported case uses the whole-report aggregate', () => {
  const allCases = ['c2', 'c32', 'c64'];
  const report = sourcePairedReport({
    per_case: [
      { name: 'c2', baseline_ms: 0.2, optimized_ms: 0.17, speedup: 1.18 },
      { name: 'c32', baseline_ms: 12, optimized_ms: 10.17, speedup: 1.18 },
      { name: 'c64', baseline_ms: 24, optimized_ms: 20.34, speedup: 1.18 },
    ],
    primary_geomean: 1.18,
  });
  for (const validation of [
    sourceValidation({ formal_shape_cases: allCases }),
    sourceValidation({ formal_shape_cases: 'C64, c2, c32' }),
  ]) {
    const value = authoritativeSourcePairedValidation(
      validation, report, '/expected/paired_result.json', 'source-session',
      sourceArtifact(),
    );
    assert.ok(approx(value.director_verified_speedup_geomean, 1.18));
    assert.equal(value.ci_lower, 1.10);
    assert.equal(value.per_case.length, 3);
  }
});

test('full-coverage allowlist still enforces whole-report consistency', () => {
  const validation = sourceValidation({ formal_shape_cases: ['c32', 'c64'] });
  const args = ['/expected/paired_result.json', 'source-session', sourceArtifact()];
  assert.throws(() => authoritativeSourcePairedValidation(
    validation,
    sourcePairedReport({ stats: { geomean: { ...sourcePairedReport().stats.geomean, n: 5 } } }),
    ...args,
  ), /aggregate statistics are inconsistent/);
  assert.throws(() => authoritativeSourcePairedValidation(
    validation,
    sourcePairedReport({ stats: { geomean: { ...sourcePairedReport().stats.geomean, ci_low: 1.3 } } }),
    ...args,
  ), /aggregate statistics are inconsistent/);
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation({ formal_shape_cases: ['c32', 'c64', 'c128'] }),
    sourcePairedReport(), ...args,
  ), /missing required case c128/);
});

test('an allowlist naming no case is ungated', () => {
  for (const empty of [[], '', ' , ', ['  '], ['', ' ']]) {
    assert.equal(normalizeFormalShapeCases(empty), null, JSON.stringify(empty));
  }
  const rows = sourcePairedReport().per_case;
  assert.deepEqual(filterFormalPerCase(rows, []), rows);
  assert.deepEqual(filterFormalPerCase(rows, ''), rows);
  assert.deepEqual(normalizeFormalShapeCases([' C32 ', '']), ['c32']);
});

test('a Director that returns formal_shape_cases [] keeps an ungated accepted step', () => {
  // gptq_awq precommit v4: accepted 1.3777x, Director JSON carried formal_shape_cases: [].
  const perCase = [
    { name: 'c2', baseline_ms: 0.8692, optimized_ms: 0.86918, speedup: 1.000023010193516 },
    { name: 'c32', baseline_ms: 12.7772, optimized_ms: 7.95514, speedup: 1.6061565227010461 },
    { name: 'c64', baseline_ms: 25.12702, optimized_ms: 15.43544, speedup: 1.6278784407830291 },
  ];
  const primary = geomeanPerCase(perCase);
  const report = sourcePairedReport({
    per_case: perCase, primary_geomean: primary, grants: 5, pairs_per_grant: 1,
    total_pairs: 5, calibrated_margin: 0.0006417835018670548,
    pairs: Array.from({ length: 5 }, () => ({ ratio: { geomean: primary } })),
    stats: { geomean: { ci_low: 1.3720323520156246, ci_high: 1.383328768192485,
      cv: 0.003303127770268707, n: 5, pairs_favoring_candidate: 5 } },
  });
  for (const declared of [[], '']) {
    const value = authoritativeSourcePairedValidation(
      sourceValidation({ formal_shape_cases: declared }), report,
      '/expected/paired_result.json', 'source-session', sourceArtifact());
    assert.equal(value.validation_status, 'accepted');
    assert.equal(value.per_case.length, 3);
    assert.ok(approx(value.director_verified_speedup_geomean, 1.3776689818073178, 1e-4));
    assert.equal(value.formal_shape_cases, null);
    assert.equal(passesCommitGate(normalizeDirectorValidation(value), 1.2992, formalOpts), true);
  }
});

test('an empty report allowlist defers to the Director allowlist', () => {
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation({ formal_shape_cases: ['c32'] }),
    sourcePairedReport({ formal_shape_cases: [] }),
    '/expected/paired_result.json', 'source-session', sourceArtifact(),
  ), /scoped formal_stats\/formal_pairs/);
});

// gptq_awq round 3 precommit: the Director harness labels a CI that misses the
// calibrated margin "rejected", with no correctness/health fields of its own.
function rejectedSourceReport(overrides = {}) {
  const perCase = [
    { name: 'c2', baseline_ms: 0.88916, optimized_ms: 0.8665, speedup: 1.0261511829197922 },
    { name: 'c32', baseline_ms: 7.8061, optimized_ms: 7.80872, speedup: 0.9996644776608714 },
    { name: 'c64', baseline_ms: 14.90358, optimized_ms: 14.49842, speedup: 1.0279451140193208 },
  ];
  const primary = geomeanPerCase(perCase);
  const report = sourcePairedReport({
    validation_status: null, formal_status: 'rejected', per_case: perCase,
    primary_geomean: primary, calibrated_margin: 0.0336, grants: 5, pairs_per_grant: 1,
    total_pairs: 5, pairs: [1.03, 1.02, 0.99, 1.04, 1.01].map((g) => ({ ratio: { geomean: g } })),
    stats: { geomean: { ci_low: 0.9980458743826084, ci_high: 1.0375666676777864,
      cv: 0.015636028844699966, n: 5, pairs_favoring_candidate: 4 } },
    ...overrides,
  });
  delete report.screening_only;
  delete report.evidence_scope;
  return report;
}

test('a Director harness "rejected" verdict is no_significant_gain, not unacceptable evidence', () => {
  for (const statuses of [
    { validation_status: null, formal_status: 'rejected' },
    { validation_status: 'no_significant_gain', formal_status: 'rejected' },
    { validation_status: 'REJECTED', formal_status: 'Rejected' },
  ]) {
    const report = rejectedSourceReport(statuses);
    const normalized = normalizeSourcePairedReport(report);
    assert.equal(normalized.formal_status, 'no_significant_gain');
    assert.equal(normalized.validation_status, 'no_significant_gain');
    assert.equal(normalized.screening_only, false);
    const value = authoritativeSourcePairedValidation(
      sourceValidation({ validation_status: 'no_significant_gain' }), report,
      '/expected/paired_result.json', 'source-session', sourceArtifact());
    assert.equal(value.validation_status, 'no_significant_gain', JSON.stringify(statuses));
    assert.equal(value.infrastructure_status, 'healthy');
    assert.equal(passesCommitGate(normalizeDirectorValidation(value), 1.0, formalOpts), false);
    assert.equal(classifyFinalValidation(value, true, formalOpts).status, 'no_significant_gain');
  }
});

test('a "rejected" Source report still fails closed without verified correctness or health', () => {
  const args = ['/expected/paired_result.json', 'source-session'];
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation(), rejectedSourceReport(), ...args, sourceArtifact({ disk_verified: false }),
  ), /artifact identity is not authoritative/);
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation(), rejectedSourceReport({ infrastructure_status: 'infrastructure_unhealthy' }),
    ...args, sourceArtifact(),
  ), /correctness\/health evidence is not acceptable/);
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation(), rejectedSourceReport({ formal_status: 'bogus' }), ...args, sourceArtifact(),
  ), /correctness\/health evidence is not acceptable/);
});

test('report and Director formal shape allowlists must agree exactly', () => {
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation({ formal_shape_cases: ['c32', 'c64'] }),
    sourcePairedReport({ formal_shape_cases: ['c32'] }),
    '/expected/paired_result.json', 'source-session',
    sourceArtifact(),
  ), /formal_shape_cases do not match/);
});

test('authoritative Source paired report overrides transcribed speedup', () => {
  const value = authoritativeSourcePairedValidation(
    sourceValidation({ director_verified_speedup_geomean: 99 }),
    sourcePairedReport(),
    '/expected/paired_result.json',
    'source-session',
    sourceArtifact(),
  );
  assert.equal(value.director_verified_speedup_geomean, 1.2);
  assert.equal(value.ci_lower, 1.10);
  assert.equal(value.positive_block_fraction, 1);
  assert.equal(value.artifact.disk_verified, true);
});

test('authoritative Source paired report survives an abbreviated Director result', () => {
  const value = authoritativeSourcePairedValidation(
    { validation_status: 'accepted' },
    sourcePairedReport(),
    '/expected/paired_result.json',
    'source-session',
    sourceArtifact(),
  );
  assert.equal(value.correctness, 'pass');
  assert.equal(value.validation_status, 'accepted');
  assert.equal(value.formal_status, 'accepted');
  assert.equal(value.infrastructure_status, 'healthy');
  assert.equal(value.screening_only, false);
  assert.equal(value.benchmark_report, '/expected/paired_result.json');
});

test('authoritative Source paired report rejects explicit screening evidence', () => {
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation(),
    sourcePairedReport({
      evidence_scope: 'screening',
      screening_only: true,
    }),
    '/expected/paired_result.json',
    'source-session',
    sourceArtifact(),
  ), /correctness\/health evidence/);
});

test('authoritative Source paired report fails closed on identity and samples', () => {
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation(), sourcePairedReport(), '/expected/paired_result.json',
    'other-session', sourceArtifact()), /session identity/);
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation(), sourcePairedReport(), '/expected/paired_result.json',
    'source-session', sourceArtifact({ disk_verified: false })), /artifact identity/);
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation(), sourcePairedReport(), '/expected/paired_result.json',
    'source-session', { disk_verified: true }), /artifact identity/);
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation(), sourcePairedReport({ pairs: [] }),
    '/expected/paired_result.json', 'source-session',
    sourceArtifact()), /insufficient paired samples/);
  assert.throws(() => authoritativeSourcePairedValidation(
    sourceValidation(),
    sourcePairedReport({ infrastructure_status: 'degraded' }),
    '/expected/paired_result.json', 'source-session',
    sourceArtifact()), /correctness\/health/);
});

// Legacy Director harness shape observed in live Source precommits:
// session_id / grant_count / stable_regime / top-level ci_* / block_geomean_ratios
// instead of formal_session_id / grants / regime / stats / pairs.
const legacySourcePairedReport = (overrides = {}) => ({
  schema: 'director_source_paired_v1',
  session_id: 'precommit_v1_legacy',
  protocol: 'paired_abba',
  baseline_is_true_original: true,
  baseline_path: '/tmp/baseline.py',
  candidate_path: '/tmp/candidate.py',
  baseline_md5: 'a'.repeat(32),
  candidate_md5: 'b'.repeat(32),
  grant_count: 5,
  pair_count: 15,
  paired_blocks: 5,
  stable_regime: true,
  per_case: [
    {
      name: 'c2', baseline_ms: 1.0, optimized_ms: 0.98, speedup: 1.0202685432735603,
      block_ratios: [1.0255, 1.0160, 1.0228, 1.0162, 1.0209],
    },
    {
      name: 'c32', baseline_ms: 10.0, optimized_ms: 9.57, speedup: 1.0445167891632998,
      block_ratios: [1.0456, 1.0422, 1.0480, 1.0430, 1.0438],
    },
    {
      name: 'c64', baseline_ms: 18.9, optimized_ms: 18.66, speedup: 1.0126262852394539,
      block_ratios: [1.0141, 1.0078, 1.0158, 1.0140, 1.0114],
    },
  ],
  block_geomean_ratios: [
    1.0283212504032022, 1.0218782225299439, 1.028807583207534,
    1.0244104705702757, 1.0251482357758037,
  ],
  director_verified_speedup_geomean: 1.0257099246929342,
  ci_low: 1.022141891609727,
  ci_high: 1.029284413384977,
  cv: 0.002804537125249881,
  positive_block_fraction: 1.0,
  calibrated_margin: 0.011051924885158826,
  aa_calibration_passed: true,
  bimodal: false,
  infra_status: 'healthy',
  formal_status: 'accepted',
  accepted: true,
  ...overrides,
});

test('normalizeSourcePairedReport maps legacy Director harness aliases', () => {
  const normalized = normalizeSourcePairedReport(legacySourcePairedReport());
  assert.equal(normalized.formal_session_id, 'precommit_v1_legacy');
  assert.equal(normalized.grants, 5);
  assert.equal(normalized.pairs_per_grant, 1);
  assert.equal(normalized.total_pairs, 5);
  assert.equal(normalized.regime.stable, true);
  assert.equal(normalized.pairs.length, 5);
  assert.equal(normalized.stats.geomean.n, 5);
  assert.equal(normalized.stats.geomean.ci_low, 1.022141891609727);
});

test('authoritative Source paired accepts legacy Director harness reports', () => {
  const report = legacySourcePairedReport();
  const value = authoritativeSourcePairedValidation(
    sourceValidation({
      director_verified_speedup_geomean: 99,
      calibrated_margin: 0.011051924885158826,
      aa_calibration_passed: true,
      bimodal: false,
      infrastructure_status: 'healthy',
      formal_status: 'accepted',
      validation_status: 'accepted',
    }),
    report,
    '/expected/paired_result.json',
    'precommit_v1_legacy',
    sourceArtifact(),
  );
  assert.ok(approx(value.director_verified_speedup_geomean, geomeanPerCase(report.per_case)));
  assert.equal(value.formal_status, 'accepted');
  assert.equal(value.ci_lower, 1.022141891609727);
  assert.equal(value.aa_calibration_passed, true);
  assert.equal(value.bimodal, false);
  assert.equal(
    passesCommitGate(normalizeDirectorValidation(value), 1.0, formalOpts),
    true);
});

test('healthy Source A/A null remains no_significant_gain, not infrastructure failure', () => {
  const value = authoritativeSourcePairedValidation(
    sourceValidation({
      validation_status: 'no_significant_gain',
      formal_status: 'no_significant_gain',
    }),
    sourcePairedReport({
      validation_status: 'no_significant_gain',
      formal_status: 'no_significant_gain',
      per_case: [
        { name: 'c32', baseline_ms: 10, optimized_ms: 10, speedup: 1 },
        { name: 'c64', baseline_ms: 20, optimized_ms: 20, speedup: 1 },
      ],
      primary_geomean: 1,
      stats: {
        geomean: {
          ci_low: 0.99, ci_high: 1.01, cv: 0.005,
          n: 6, pairs_favoring_candidate: 3,
        },
      },
    }),
    '/expected/paired_result.json',
    'source-session',
    sourceArtifact(),
  );
  assert.equal(value.validation_status, 'no_significant_gain');
  assert.equal(value.infrastructure_status, 'healthy');
  assert.equal(passesCommitGate(
    normalizeDirectorValidation(value), 1.0, formalOpts), false);
  assert.equal(
    classifyFinalValidation(value, true, formalOpts).status,
    'no_significant_gain');
});

test('empty-patch no-op stays no_significant_gain even if formal re-bench is unhealthy', () => {
  assert.equal(classifyFinalValidation({
    correctness: 'pass',
    validation_status: 'infrastructure_unhealthy',
    formal_status: 'infrastructure_unhealthy',
    infrastructure_status: 'infrastructure_unhealthy',
    empty_patch: true,
    candidate_identical_to_baseline: true,
    director_verified_speedup_geomean: 1.0,
    aa_calibration_passed: false,
    screening_only: true,
  }, false, formalOpts).status, 'no_significant_gain');
});

test('authoritativeFormalValidation accepts null LLM validation when report is complete', () => {
  const value = authoritativeFormalValidation(
    null,
    harnessReport({ session_id: 'precommit_v1_1' }),
    '/tmp/realcap_paired_result.json',
    'precommit_v1_1',
  );
  assert.equal(value.validation_status, 'accepted');
  assert.equal(value.formal_status, 'accepted');
  assert.equal(value.director_verified_speedup_geomean, 1.10);
  assert.equal(value.benchmark_report, '/tmp/realcap_paired_result.json');
});

test('authoritative report overrides Director-transcribed performance fields', () => {
  const value = authoritativeFormalValidation({
    correctness: 'fail',
    validation_status: 'unstable',
    director_verified_speedup_geomean: 99,
  }, harnessReport(), '/expected/realcap_paired_result.json', 'test-session');
  assert.equal(value.correctness, 'pass');
  assert.equal(value.validation_status, 'accepted');
  assert.equal(value.director_verified_speedup_geomean, 1.10);
  assert.equal(value.ci_lower, 1.08);
  assert.equal(value.benchmark_report, '/expected/realcap_paired_result.json');
});

test('authoritative report rejects incomplete identity or health evidence', () => {
  assert.throws(() => authoritativeFormalValidation(
    {}, harnessReport({ artifact: {} }), '', 'test-session'), /artifact identity/);
  assert.throws(() => authoritativeFormalValidation(
    {}, harnessReport({
      artifact: {
        baseline_sha256: 'a'.repeat(64),
        candidate_sha256: 'b'.repeat(64),
        capture_identity_sha256: 'c'.repeat(64),
      },
    }), '', 'test-session'), /not verified on disk/);
  assert.throws(() => authoritativeFormalValidation(
    {}, harnessReport({ block_health: [] }), '', 'test-session'), /insufficient blocks/);
  assert.throws(() => authoritativeFormalValidation(
    {}, harnessReport({ measurement_contract: {} }), '', 'test-session'),
  /persistent backend contract/);
  assert.throws(() => authoritativeFormalValidation(
    {}, harnessReport({
      measurement_contract: {
        health_scope: 'per block',
        backend_protocol: 'hip_abi_persistent_reciprocal_role_swap',
        performance_backend: 'hip-abi',
        correctness_backend: 'generated-persistent',
        correctness_method: 'private_capture_view_baseline_candidate',
      },
    }), '', 'test-session'), /persistent backend contract/);
  assert.throws(() => authoritativeFormalValidation(
    {}, harnessReport(), '', 'other-session'), /session identity/);
  assert.throws(() => authoritativeFormalValidation(
    {}, harnessReport({
      correctness: {
        status: 'pass', backend: 'kerncap-validate',
        method: 'shared_capture_output_legacy',
        regions_equivalent: 12, regions_total: 12,
        capture_identity_sha256: 'c'.repeat(64),
        reference_output_sha256: 'd'.repeat(64),
        candidate_output_sha256: 'd'.repeat(64),
      },
    }), '', 'test-session'), /correctness backend/);
});

test('authoritative report rejects phase-boundary-only health evidence', () => {
  const phases = ['aa_slot_calibration', 'ab_forward', 'ab_reverse'];
  const report = harnessReport({
    measurement_contract: {
      health_scope: 'phase boundaries',
      backend_protocol: 'hip_abi_persistent_reciprocal_role_swap',
      performance_backend: 'generated-persistent',
      correctness_backend: 'generated-persistent',
      correctness_method: 'private_capture_view_baseline_candidate',
    },
    block_health: phases.map((phase) => ({
      phase,
      before: { formal_checks: {} },
      after: { formal_checks: {} },
    })),
  });
  assert.throws(() => authoritativeFormalValidation(
    {}, report, '', 'test-session'), /persistent backend contract|phase-boundary health/);
});

test('authoritative report enforces persistent per-block health and contamination', () => {
  const report = harnessReport({
    measurement_contract: {
      health_scope: 'per block',
      timing_scope: 'hip_event_launch_to_complete',
      backend_protocol: 'hip_abi_persistent_reciprocal_role_swap',
      performance_backend: 'generated-persistent',
      correctness_backend: 'generated-persistent',
      correctness_method: 'private_capture_view_baseline_candidate',
    },
    block_health: [
      ...Array.from({ length: 3 }, (_, index) => ({
        phase: 'aa_slot_calibration', index,
        before: { formal_checks: {} }, after: { formal_checks: {} },
      })),
      ...Array.from({ length: 5 }, (_, index) => ({
        phase: 'ab_reciprocal', index,
        before: { formal_checks: {} }, after: { formal_checks: {} },
      })),
    ],
  });
  assert.equal(authoritativeFormalValidation(
    {}, report, '', 'test-session').validation_status, 'accepted');
  assert.throws(() => authoritativeFormalValidation(
    {}, { ...report, statistics: { ...report.statistics, contaminated: true } },
    '', 'test-session'), /contaminated/);
  assert.throws(() => authoritativeFormalValidation(
    {}, { ...report, block_health: report.block_health.slice(0, -1) },
    '', 'test-session'), /insufficient blocks|per-block/);
});

test('formal gate accepts healthy paired evidence', () => {
  assert.equal(passesCommitGate(formal(), 1.0, formalOpts), true);
});
test('formal gate rejects screening or missing paired protocol', () => {
  assert.equal(passesCommitGate(formal({ screening_only: true }), 1.0, formalOpts), false);
  assert.equal(passesCommitGate(formal({ protocol: 'screening' }), 1.0, formalOpts), false);
});
test('formal gate rejects unhealthy, unstable, or bimodal evidence', () => {
  assert.equal(passesCommitGate(formal({ infrastructure_status: 'infrastructure_unhealthy' }), 1.0, formalOpts), false);
  assert.equal(passesCommitGate(formal({ formal_status: 'unstable' }), 1.0, formalOpts), false);
  assert.equal(passesCommitGate(formal({ aa_calibration_passed: false }), 1.0, formalOpts), false);
  assert.equal(passesCommitGate(formal({ bimodal: true }), 1.0, formalOpts), false);
});
test('formal gate requires CI lower bound and positive blocks to clear current best', () => {
  assert.equal(passesCommitGate(formal({ ci_lower: 1.005 }), 1.0, formalOpts), false);
  assert.equal(passesCommitGate(formal({ positive_block_fraction: 0.7 }), 1.0, formalOpts), false);
  // Raised best: need ci_lower >= best*(1+significanceMargin)=1.07214, not best*(1+calibrated).
  assert.equal(passesCommitGate(formal({ ci_lower: 1.071, verified_geomean: 1.10 }), 1.07, formalOpts), false);
  assert.equal(passesCommitGate(formal({ ci_lower: 1.08, verified_geomean: 1.10 }), 1.07, formalOpts), true);
});

// Regression: aiter_fmoe_fp8_blockscale_subgu256 avo-v2 precommit (15 A/B blocks, all
// positive) was rejected because 0.85*cv demanded +0.88% while the CI lower bound —
// which already discounts that same noise — offered +0.71%.
const v2Base = 1.312152;
const v2 = formal({
  verified_geomean: 1.3282021420350438,
  cv: 0.0103684815166065,
  ci_lower: 1.3214186356451958,
  ci_upper: 1.3312790573316955,
  calibrated_margin: 0.0034681536320075868,
  positive_block_fraction: 1.0,
});
test('formal gate charges measurement noise once, via the A/A-calibrated floor', () => {
  assert.equal(passesCommitGate(v2, v2Base, formalOpts), true);
  // Raised-best incremental bar is significanceMargin (0.2%), not base*(1+calibrated).
  // threshold = max(1.00347, 1.312152*1.002) ≈ 1.31478.
  assert.equal(passesCommitGate({ ...v2, ci_lower: 1.314 }, v2Base, formalOpts), false);
  assert.equal(passesCommitGate({ ...v2, ci_lower: 1.315 }, v2Base, formalOpts), true);
});

// Regression: fused_moe headkernel avo-v2 — geomean 1.0879 / ci_lower 1.0761 vs best
// 1.0655 with calibrated_margin≈2.4%. Old gate used best*(1+calibrated)≈1.0914 and
// rejected a real step-up; absolute A/A floor must not be re-applied relatively.
test('formal gate does not restack A/A calibrated_margin on a raised lineage best', () => {
  const head = formal({
    verified_geomean: 1.08787,
    cv: 0.00872,
    ci_lower: 1.0761,
    ci_upper: 1.09964,
    calibrated_margin: 0.02427,
    positive_block_fraction: 1.0,
  });
  assert.equal(passesCommitGate(head, 1.0655, formalOpts), true);
  // Absolute A/A floor still binds for the first commit off the true original.
  assert.equal(passesCommitGate({
    ...head, verified_geomean: 1.02, ci_lower: 1.015,
  }, 1.0, formalOpts), false);
  assert.equal(passesCommitGate({
    ...head, verified_geomean: 1.03, ci_lower: 1.026,
  }, 1.0, formalOpts), true);
});
test('ASM formal gate relies on calibrated CI without a fixed 0.2% floor', () => {
  const micro = formal({
    verified_geomean: 1.0015,
    ci_lower: 1.0012,
    ci_upper: 1.0018,
    calibrated_margin: 0.0005,
    positive_block_fraction: 1.0,
  });
  assert.equal(passesCommitGate(micro, 1.0, {
    requireFormalEvidence: true,
    minCommitSpeedup: 1.0,
    significanceMargin: 0,
    noiseK: 0.85,
  }), true);
  assert.equal(passesCommitGate(micro, 1.0, formalOpts), false);
});
test('formal gate falls back to the cv band with no A/A-calibrated floor', () => {
  assert.equal(passesCommitGate({ ...v2, calibrated_margin: 0 }, v2Base, formalOpts), false);
});
test('screening gate keeps the cv band, having no CI to lean on', () => {
  assert.equal(passesCommitGate({ ...v2, verified_geomean: 1.320025 }, v2Base,
    { significanceMargin: 0.002, noiseK: 0.85 }), false);
});
test('ASM promotion can nominate a correct sub-0.2% screening gain', () => {
  assert.equal(passesCommitGate({
    status: 'ok', correctness: 'pass', verified_geomean: 1.0015,
    screening_only: true,
  }, 1.0, {
    minCommitSpeedup: 1.0,
    significanceMargin: 0,
    noiseK: 0,
    requireCvForMicroGain: false,
  }), true);
});

test('authoritative report accepts complete per-batch device-timing health', () => {
  const report = harnessReport({
    measurement_contract: {
      ...harnessReport().measurement_contract,
      health_scope: 'per batch',
      timing_scope: 'hip_event_launch_to_complete',
      measurement_batch_size: 2,
    },
    block_health: [
      ...Array.from({ length: 2 }, (_, index) => ({
        phase: 'aa_slot_calibration', index: index * 2,
        before: { formal_checks: {} }, after: { formal_checks: {} },
      })),
      ...Array.from({ length: 3 }, (_, index) => ({
        phase: 'ab_reciprocal', index: index * 2,
        before: { formal_checks: {} }, after: { formal_checks: {} },
      })),
    ],
  });
  assert.equal(authoritativeFormalValidation(
    {}, report, '', 'test-session').validation_status, 'accepted');
  assert.throws(() => authoritativeFormalValidation(
    {}, { ...report, block_health: report.block_health.slice(0, -1) },
    '', 'test-session'), /insufficient|per-batch/);
});

test('director normalization preserves canonical formal evidence', () => {
  const normalized = normalizeDirectorValidation({
    correctness: 'pass',
    validation_status: 'accepted',
    formal_status: 'accepted',
    director_verified_speedup_geomean: 1.10,
    protocol: 'paired_abba',
    infrastructure_status: 'healthy',
    screening_only: false,
    ci_lower: 1.08,
    ci_upper: 1.12,
    positive_block_fraction: 0.9,
    calibrated_margin: 0.01,
    aa_calibration_passed: true,
    bimodal: false,
  });
  assert.equal(normalized.status, 'ok');
  assert.equal(normalized.ci_lower, 1.08);
  assert.equal(passesCommitGate(normalized, 1.0, formalOpts), true);
});

test('director normalization treats non-ASM formal not_applicable as neutral', () => {
  const normalized = normalizeDirectorValidation({
    correctness: 'pass',
    validation_status: 'accepted',
    formal_status: 'not_applicable',
    director_verified_speedup_geomean: 1.08434,
    cv: 0.00272,
    protocol: 'repeated',
  });
  assert.equal(normalized.status, 'ok');
  assert.equal(passesCommitGate(normalized, 1.0, {
    minCommitSpeedup: 1.002,
    significanceMargin: 0.002,
    noiseK: 0.2,
  }), true);
  assert.equal(passesCommitGate(normalized, 1.0, formalOpts), false);
});

test('director normalization makes non-accepted status fail closed', () => {
  for (const status of ['unstable', 'no_significant_gain', 'infrastructure_unhealthy']) {
    const normalized = normalizeDirectorValidation({
      correctness: 'pass',
      validation_status: status,
      director_verified_speedup_geomean: 2.0,
    });
    assert.equal(normalized.status, 'failed');
    assert.equal(passesCommitGate(normalized, 1.0), false);
  }
});

test('director normalization rejects conflicting formal and validation statuses', () => {
  const normalized = normalizeDirectorValidation({
    correctness: 'pass',
    formal_status: 'accepted',
    validation_status: 'unstable',
    director_verified_speedup_geomean: 2.0,
  });
  assert.equal(normalized.status, 'failed');
});

test('ASM formal precommit cannot be disabled by configuration', () => {
  assert.equal(formalPrecommitEnabled(true, false), true);
  assert.equal(formalPrecommitEnabled(false, false), false);
});

test('final ASM decision rejects missing evidence and unhealthy results', () => {
  assert.equal(classifyFinalValidation({
    correctness: 'pass', validation_status: 'accepted',
    director_verified_speedup_geomean: 2.0,
  }, true, formalOpts).status, 'no_significant_gain');
  assert.equal(classifyFinalValidation({
    correctness: 'pass', validation_status: 'accepted',
    formal_status: 'accepted', infrastructure_status: 'infrastructure_unhealthy',
    director_verified_speedup_geomean: 2.0,
  }, true, formalOpts).status, 'infrastructure_unhealthy');
  assert.equal(classifyFinalValidation({
    correctness: 'pass', validation_status: 'accepted',
    formal_status: 'accepted', infrastructure_status: 'healthy',
    aa_calibration_passed: false,
    director_verified_speedup_geomean: 2.0,
  }, true, formalOpts).status, 'unstable');
});

test('final ASM decision accepts complete paired evidence', () => {
  const raw = {
    correctness: 'pass',
    validation_status: 'accepted',
    formal_status: 'accepted',
    director_verified_speedup_geomean: 1.10,
    cv: 0.005,
    protocol: 'paired_abba',
    infrastructure_status: 'healthy',
    screening_only: false,
    ci_lower: 1.08,
    ci_upper: 1.12,
    positive_block_fraction: 0.9,
    calibrated_margin: 0.01,
    aa_calibration_passed: true,
    bimodal: false,
  };
  assert.deepEqual(
    classifyFinalValidation(raw, true, formalOpts).status,
    'accepted');
  assert.deepEqual(
    classifyFinalValidation(raw, true, formalOpts, 1.20).status,
    'reproduction_mismatch');
});

test('gate options carry Source/IR and ASM defaults and honor overrides', () => {
  assert.deepEqual(gateOptionsFromArgs({}), {
    epsilon: 0.001, minCommitSpeedup: 1.002, significanceMargin: 0.002, noiseK: 0.2,
    requireCvForMicroGain: true, microGainCeiling: 1.02, finalReproductionTolerance: 0.03,
  });
  const asm = gateOptionsFromArgs({}, true);
  assert.equal(asm.minCommitSpeedup, 1.0);
  assert.equal(asm.noiseK, 0.85);
  const tuned = gateOptionsFromArgs({
    commit_epsilon: '0.002', min_commit_speedup: 1.01, commit_significance_margin: '0.004',
    commit_noise_k: 0.5, micro_gain_ceiling: '1.05', final_reproduction_tolerance: 0.05,
  }, true);
  assert.deepEqual(
    [tuned.epsilon, tuned.minCommitSpeedup, tuned.significanceMargin, tuned.noiseK,
      tuned.microGainCeiling, tuned.finalReproductionTolerance],
    [0.002, 1.01, 0.004, 0.5, 1.05, 0.05]);
});

function parentRelativeFormal(speedup, ciLower, ciUpper, extra = {}) {
  return {
    validation_status: 'accepted', formal_status: 'accepted', infrastructure_status: 'healthy',
    correctness: 'pass', protocol: 'paired_abba', screening_only: false,
    director_verified_speedup_geomean: speedup, ci_lower: ciLower, ci_upper: ciUpper,
    cv: 0.0003000488791827817, positive_block_fraction: 1,
    calibrated_margin: 2.2138956990011762e-05,
    aa_calibration_passed: true, bimodal: false, ...extra,
  };
}
const PARENT_RELATIVE_STEP_OPTS = {
  ...gateOptionsFromArgs({}), minCommitSpeedup: 1.0, significanceMargin: 0,
  requireFormalEvidence: true,
};

test('IR parent-relative micro step that final validation must reject is not committable', () => {
  const step = normalizeDirectorValidation(
    parentRelativeFormal(1.0007020857898317, 1.0000442101122742, 1.0009431549624865));
  const irFinal = gateOptionsFromArgs({}, false);
  assert.equal(passesCommitGate(step, 1.0, PARENT_RELATIVE_STEP_OPTS), true);
  assert.equal(clearsFinalGate(step, 1.0, irFinal), false);
  const final = parentRelativeFormal(1.0007914138165197, 1.0003738091316348, 1.0010411923105058,
    { cv: 0.0004166165179301056, calibrated_margin: 2.1745371592792475e-05 });
  assert.equal(classifyFinalValidation(final, true, irFinal, 1.0007).status, 'no_significant_gain');
  assert.equal(clearsFinalGate(step, 1.05, irFinal), true,
    'the same step on a lineage already past the final floor stays committable');
});

test('ASM parent-relative step must also clear the final significance margin', () => {
  const asmFinal = gateOptionsFromArgs({}, true);
  const step = normalizeDirectorValidation(parentRelativeFormal(1.001, 1.0005, 1.0015));
  assert.equal(passesCommitGate(step, 1.0, PARENT_RELATIVE_STEP_OPTS), true);
  assert.equal(clearsFinalGate(step, 1.0, asmFinal), false);
  assert.equal(clearsFinalGate(step, 1.01, asmFinal), true);
});

test('final-gate projection agrees with the final classifier across steps and parents', () => {
  for (const asmMode of [false, true]) {
    const opts = gateOptionsFromArgs({}, asmMode);
    for (const parent of [1.0, 1.001, 1.002, 1.01, 1.3]) {
      for (const local of [0.999, 1.0005, 1.001, 1.002, 1.003, 1.02]) {
        const raw = parentRelativeFormal(local, local - 0.0004, local + 0.0004);
        const projected = parentRelativeFormal(
          local * parent, (local - 0.0004) * parent, (local + 0.0004) * parent);
        assert.equal(
          clearsFinalGate(normalizeDirectorValidation(raw), parent, opts),
          classifyFinalValidation(projected, true, opts, 1.0).accepted,
          `asm=${asmMode} parent=${parent} local=${local}`);
      }
    }
  }
});

test('parent-relative projection scales point and interval only', () => {
  const ver = { verified_geomean: 1.01, ci_lower: 1.0, ci_upper: 1.02, cv: 0.01, calibrated_margin: 0.003 };
  const projected = projectParentRelativeVerify(ver, 1.2);
  assert.ok(Math.abs(projected.verified_geomean - 1.212) < 1e-12);
  assert.ok(Math.abs(projected.ci_lower - 1.2) < 1e-12);
  assert.ok(Math.abs(projected.ci_upper - 1.224) < 1e-12);
  assert.equal(projected.cv, 0.01);
  assert.equal(projected.calibrated_margin, 0.003);
  assert.equal(projectParentRelativeVerify(ver, 0).verified_geomean, 1.01);
  assert.equal(projectParentRelativeVerify({ verified_geomean: 1.01 }, 2).ci_lower, undefined);
  assert.equal(clearsFinalGate(null, 1.5, {}), false);
});

test('final-gate nomination floor sits a slack below the final threshold', () => {
  const irFinal = gateOptionsFromArgs({}, false);
  const asmFinal = gateOptionsFromArgs({}, true);
  assert.ok(Math.abs(finalGateNominationFloor(irFinal) - 1.001) < 1e-12);
  assert.ok(Math.abs(finalGateNominationFloor(asmFinal) - 1.001) < 1e-12);
  assert.ok(Math.abs(finalGateNominationFloor(irFinal, 0) - 1.002) < 1e-12);
  assert.ok(Math.abs(finalGateNominationFloor(irFinal, -1) - 1.002) < 1e-12);
  assert.ok(Math.abs(finalGateNominationFloor(irFinal, 'bad') - 1.002) < 1e-12);
  assert.ok(Math.abs(finalGateNominationFloor({ ...asmFinal, minCommitSpeedup: 1.01 }) - 1.009) < 1e-12);
  assert.ok(Math.abs(finalGateNominationFloor({}) - 1.009) < 1e-12);
});

test('screening nomination blocks only candidates that clearly cannot clear the final gate', () => {
  const irFinal = gateOptionsFromArgs({}, false);
  assert.equal(plausiblyClearsFinalGate(1.0008620474235335, 1.0, irFinal), false,
    'gptq_awq IR screening winner that formal later measured at 1.0007x');
  assert.equal(plausiblyClearsFinalGate(1.0011, 1.0, irFinal), true);
  assert.equal(plausiblyClearsFinalGate(1.0008620474235335, 1.05, irFinal), true,
    'the same micro step on a lineage already past the floor stays eligible');
  assert.equal(plausiblyClearsFinalGate(1.0008620474235335, 0, irFinal), false);
  assert.equal(plausiblyClearsFinalGate(1.0011, undefined, irFinal), true);
  for (const bad of [undefined, null, 'n/a', NaN]) {
    assert.equal(plausiblyClearsFinalGate(bad, 1.2, irFinal), false, String(bad));
  }
});

test('nomination floor never blocks a candidate the final gate would accept', () => {
  for (const asmMode of [false, true]) {
    const opts = gateOptionsFromArgs({}, asmMode);
    for (const parent of [0.99, 1.0, 1.0005, 1.002, 1.3]) {
      for (const local of [0.998, 1.0005, 1.001, 1.0015, 1.002, 1.003, 1.02]) {
        const formal = normalizeDirectorValidation(
          parentRelativeFormal(local, local - 0.0002, local + 0.0002));
        if (clearsFinalGate(formal, parent, opts)) {
          assert.equal(plausiblyClearsFinalGate(local, parent, opts), true,
            `asm=${asmMode} parent=${parent} local=${local}`);
        }
      }
    }
  }
});

test('measured final geomean is kept for non-promotable formal results only when measured', () => {
  const measured = (status, value, report = '/r.json') => measuredFinalGeomean({
    validation_status: status, benchmark_report: report, director_verified_speedup_geomean: value,
  });
  assert.equal(measured('no_significant_gain', 1.0007914138165197), 1.0007914138165197);
  assert.equal(measured('accepted', 1.3), 1.3);
  assert.equal(measured('reproduction_mismatch', 1.1), 1.1);
  assert.equal(measured('no_significant_gain', 1.2, ''), null);
  assert.equal(measured('no_significant_gain', 0), null);
  assert.equal(measured('no_significant_gain', 'n/a'), null);
  for (const untrusted of [FORMAL_EVIDENCE_REJECTED, 'revalidation_required',
    'infrastructure_unhealthy', 'unstable', 'flagged', 'unknown']) {
    assert.equal(measured(untrusted, 1.31), null, untrusted);
  }
  assert.equal(measuredFinalGeomean(null), null);
});

test('a run with no promoted candidate is a clean no_significant_gain in every mode', () => {
  const verdict = noCandidateFinalValidation('fixture');
  assert.equal(verdict.kernel_name, 'fixture');
  assert.equal(verdict.benchmark_report, '');
  assert.equal(measuredFinalGeomean(verdict), null);
  for (const asmMode of [true, false]) {
    const decision = classifyFinalValidation(verdict, asmMode, gateOptionsFromArgs({}, asmMode), 1.0);
    assert.equal(decision.accepted, false);
    assert.equal(decision.status, 'no_significant_gain');
  }
  assert.notEqual(noCandidateFinalValidation(), noCandidateFinalValidation(),
    'callers may mutate the verdict without sharing state');
});

test('a contract-rejected formal report keeps its own final status', () => {
  const rejected = {
    validation_status: FORMAL_EVIDENCE_REJECTED, formal_status: FORMAL_EVIDENCE_REJECTED,
    infrastructure_status: 'healthy', correctness: 'pass', protocol: 'paired_abba',
    screening_only: false, director_verified_speedup_geomean: 1.2, ci_lower: 1.15,
    ci_upper: 1.25, cv: 0.01, positive_block_fraction: 1, calibrated_margin: 0.01,
    aa_calibration_passed: true, bimodal: false,
  };
  for (const asmMode of [true, false]) {
    const decision = classifyFinalValidation(rejected, asmMode, {}, 1.2);
    assert.equal(decision.accepted, false);
    assert.equal(decision.status, FORMAL_EVIDENCE_REJECTED);
  }
});

test('final source decision must reproduce the committed lineage best', () => {
  const raw = {
    correctness: 'pass',
    validation_status: 'accepted',
    formal_status: 'not_applicable',
    infrastructure_status: 'healthy',
    director_verified_speedup_geomean: 1.10,
  };
  assert.equal(
    classifyFinalValidation(raw, false, formalOpts, 1.12).status,
    'accepted');
  assert.equal(
    classifyFinalValidation(raw, false, formalOpts, 1.20).status,
    'reproduction_mismatch');
});

await Promise.all(pending);
console.log(`\n${passed} passed${process.exitCode ? ' (with failures)' : ''}`);
