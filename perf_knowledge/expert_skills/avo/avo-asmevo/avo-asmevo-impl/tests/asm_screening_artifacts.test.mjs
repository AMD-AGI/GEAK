import assert from 'node:assert/strict';
import {
  chmodSync, copyFileSync, existsSync, mkdtempSync, mkdirSync, readFileSync,
  readdirSync, rmSync, writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import {
  authoritativeAsmVerification,
  authoritativeGeneratedPersistentVerification,
  ingestAsmScreeningReports,
  ingestGeneratedPersistentScreeningReports,
  recoverPersistentScreeningReports,
} from '../lib/asm_screening_artifacts.mjs';
import { captureIdentity, sha256File } from '../lib/formal_artifacts.mjs';

function fixture({ backend = 'generated-persistent', freeze = false } = {}) {
  const workspace = mkdtempSync(join(tmpdir(), 'avo-asm-screening-'));
  const capture = join(workspace, 'capture');
  mkdirSync(capture);
  const baseline = join(capture, 'kernel.hsaco');
  const candidate = join(workspace, 'candidate.co');
  writeFileSync(baseline, 'baseline-code-object');
  writeFileSync(candidate, 'candidate-code-object');
  // What geak_asm_harness.py::_freeze_measured_candidate writes: a
  // content-addressed copy of the measured bytes beside the report.
  const measured = freeze
    ? join(workspace, `.avo_measured_candidate_${sha256File(candidate)}.co`)
    : candidate;
  if (freeze) copyFileSync(candidate, measured);
  const sessionPrefix = 'screening-session';
  const reportPaths = [];
  const repeatedSpeedups = [[1.01, 0.99], [1.005, 0.995]];

  repeatedSpeedups.forEach((speedups, index) => {
    const estimate = Math.exp(
      (Math.log(speedups[0]) + Math.log(speedups[1])) / 2);
    const reportPath = join(workspace, `screening-r${index + 1}.json`);
    writeFileSync(reportPath, JSON.stringify({
      schema_version: 1,
      session_id: `${sessionPrefix}_r${index + 1}`,
      protocol: 'generated_persistent_reciprocal_role_swap',
      status: 'measured',
      screening_only: true,
      artifact: {
        baseline_sha256: sha256File(baseline),
        candidate_sha256: sha256File(measured),
        capture_identity_sha256: captureIdentity(capture),
        baseline_path: baseline,
        candidate_path: measured,
        capture_path: capture,
      },
      device: {
        physical_gpu_uuid: 'GPU-test',
        physical_gpu_bdf: '0000:01:00.0',
      },
      measurement_contract: { performance_backend: backend },
      blocks: speedups.map((speedup) => ({ speedup })),
      statistics: {
        speedup_estimate: estimate,
        speedup_cv: 0.01,
        baseline_us_median: 200,
        candidate_us_median: 200 / estimate,
        contaminated: false,
      },
    }));
    reportPaths.push(reportPath);
  });
  return { workspace, sessionPrefix, reportPaths, repeatedSpeedups, candidate };
}

const acceptedEvidence = (data) => authoritativeAsmVerification({
  status: 'ok', correctness: 'pass', benchmark_reports: data.reportPaths,
}, {
  sessionPrefix: data.sessionPrefix, expectedRepeats: 2, workspace: data.workspace,
});

test('a verifier outage preserves reports already written by the timed-out agent', () => {
  const data = fixture();
  data.reportPaths.forEach((source, index) => copyFileSync(
    source,
    join(data.workspace, `.avo_screening_${data.sessionPrefix}_r${index + 1}.json`)));
  const archiveDir = mkdtempSync(join(tmpdir(), 'avo-outage-evidence-'));

  assert.equal(recoverPersistentScreeningReports(
    data.workspace, data.sessionPrefix).length, 2);
  const result = authoritativeGeneratedPersistentVerification(null, {
    sessionPrefix: data.sessionPrefix,
    expectedRepeats: 7,
    workspace: data.workspace,
    archiveDir,
    languageMode: 'asm',
  });

  assert.equal(result.status, 'agent_outage');
  assert.equal(result.agent_outage, true);
  assert.equal(result.partial_report_count, 2);
  assert.equal(existsSync(join(result.screening_evidence_dir, 'report_r1.json')), true);
  const manifest = JSON.parse(readFileSync(
    join(result.screening_evidence_dir, 'manifest.json'), 'utf8'));
  assert.equal(manifest.status, 'agent_outage');
  assert.equal(manifest.recovered_repeats, 2);
});

test('a candidate rebuilt after the last report does not void the evidence', () => {
  // The verify workspace stays writable while the worker finishes up, and the
  // candidate is a build artifact that any later asm_verify.sh call regenerates.
  // When the reports pointed at that live file, one such rebuild invalidated the
  // whole repeat set: a production run rejected all 18 of its workers this way
  // and aborted with zero commits. The reports pin an immutable copy instead.
  const data = fixture({ freeze: true });
  writeFileSync(data.candidate, 'rebuilt after the measurement finished');
  const result = acceptedEvidence(data);
  assert.equal(result.status, 'ok');
  assert.equal(result.evidence_rejection, undefined);
  assert.ok(result.verified_geomean > 0);
});

test('a drifting capture is classified apart from a drifting candidate', () => {
  // The capture is shared by every worker, so callers need to tell "this worker
  // botched its candidate" from "the ground truth moved under the whole run"
  // without parsing the message.
  const data = fixture({ freeze: true });
  writeFileSync(join(data.workspace, 'capture', 'kernel.hsaco'), 'recaptured');
  const result = acceptedEvidence(data);
  assert.equal(result.status, 'failed');
  // The baseline lives inside the capture, so that is the first thing to move.
  assert.equal(result.evidence_rejection_component, 'baseline');

  const drifted = fixture({ freeze: true });
  writeFileSync(join(drifted.workspace, 'capture', 'stray-policy.json'), '{}');
  const captureResult = acceptedEvidence(drifted);
  assert.equal(captureResult.status, 'failed');
  assert.equal(captureResult.evidence_rejection_component, 'capture');
  assert.match(captureResult.evidence_rejection, /capture .* now hashes/);
});

test('a rejection names the artifact that disagreed and both digests', () => {
  // Evidence that really is unusable must still be refused, and the reason has to
  // be readable from the log alone.
  const data = fixture();
  writeFileSync(data.candidate, 'rebuilt after the measurement finished');
  const result = acceptedEvidence(data);
  assert.equal(result.status, 'failed');
  assert.match(result.evidence_rejection, /candidate .*candidate\.co now hashes/);
  assert.match(result.evidence_rejection, /but the report recorded [0-9a-f]{64}/);
});

test('ASM verification replaces historical-latency speedup with paired reports', () => {
  const data = fixture();
  const result = authoritativeAsmVerification({
    status: 'ok',
    correctness: 'pass',
    verified_geomean: 1.1777,
    cv: 0,
    benchmark_reports: data.reportPaths,
    notes: 'agent compared against historical BASELINE_PER_CASE',
  }, {
    sessionPrefix: data.sessionPrefix,
    expectedRepeats: 2,
    workspace: data.workspace,
  });
  const allSpeedups = data.repeatedSpeedups.flat().sort((a, b) => a - b);
  const expected = Math.exp(
    (Math.log(allSpeedups[1]) + Math.log(allSpeedups[2])) / 2);
  assert.equal(result.status, 'ok');
  assert.ok(Math.abs(result.verified_geomean - expected) < 1e-12);
  assert.notEqual(result.verified_geomean, 1.1777);
  assert.equal(result.screening_only, true);
  assert.equal(result.artifact.disk_verified, true);
});

function rewriteDevice(reportPath, device) {
  const report = JSON.parse(readFileSync(reportPath, 'utf8'));
  report.device = device;
  writeFileSync(reportPath, JSON.stringify(report));
}

test('screening accepts GPU failover between self-paired repeats', () => {
  // A verifier whose repeat hit a busy/failed GPU legitimately retries on the
  // next candidate GPU. Rejecting the whole set for that discarded hours of
  // healthy paired measurements in production.
  const data = fixture();
  rewriteDevice(data.reportPaths[1], {
    physical_gpu_uuid: 'GPU-other', physical_gpu_bdf: '0000:02:00.0',
  });
  const result = acceptedEvidence(data);
  assert.equal(result.status, 'ok');
  assert.equal(result.cross_device, true);
  assert.deepEqual(result.screening_devices.map((d) => d.physical_gpu_uuid),
    ['GPU-test', 'GPU-other']);

  const same = acceptedEvidence(fixture());
  assert.equal(same.cross_device, false);
  assert.equal(same.screening_devices.length, 1);
});

test('screening still rejects a repeat without physical device identity', () => {
  const data = fixture();
  rewriteDevice(data.reportPaths[1], { runtime_ordinal: '4' });
  const result = acceptedEvidence(data);
  assert.equal(result.status, 'failed');
  assert.match(result.evidence_rejection, /no physical device identity/);
});

test('ASM ingestion rejects non-generated performance evidence', () => {
  const data = fixture({ backend: 'hip-abi' });
  assert.throws(() => ingestAsmScreeningReports(data.reportPaths, {
    sessionPrefix: data.sessionPrefix,
    expectedRepeats: 2,
    workspace: data.workspace,
  }), /invalid generated-persistent/);
});

test('language-neutral ingestion authoritatively normalizes IR screening', () => {
  const data = fixture();
  const result = authoritativeGeneratedPersistentVerification({
    status: 'ok',
    correctness: 'pass',
    verified_geomean: 99,
    benchmark_reports: data.reportPaths,
  }, {
    sessionPrefix: data.sessionPrefix,
    expectedRepeats: 2,
    workspace: data.workspace,
    languageMode: 'hip',
  });
  assert.equal(result.status, 'ok');
  assert.equal(result.protocol, 'generated_persistent_reciprocal_role_swap');
  assert.equal(result.screening_only, true);
  assert.match(result.notes, /Authoritative HIP speedup ignores BASELINE_PER_CASE/);
  assert.notEqual(result.verified_geomean, 99);

  const direct = ingestGeneratedPersistentScreeningReports(data.reportPaths, {
    sessionPrefix: data.sessionPrefix,
    expectedRepeats: 2,
    workspace: data.workspace,
    languageMode: 'triton',
  });
  assert.equal(direct.artifact.disk_verified, true);
  assert.equal(ingestAsmScreeningReports, ingestGeneratedPersistentScreeningReports);
  assert.equal(authoritativeAsmVerification, authoritativeGeneratedPersistentVerification);
});

test('screening reports and rejection reason survive verify-workspace cleanup', () => {
  const data = fixture({ backend: 'hip-abi' });
  const archiveDir = join(data.workspace, 'durable-screening-evidence');
  const result = authoritativeGeneratedPersistentVerification({
    status: 'ok',
    correctness: 'pass',
    benchmark_reports: data.reportPaths,
  }, {
    sessionPrefix: data.sessionPrefix,
    expectedRepeats: 2,
    workspace: data.workspace,
    archiveDir,
    languageMode: 'asm',
  });
  assert.equal(result.status, 'failed');
  assert.match(result.evidence_rejection, /invalid generated-persistent/);
  assert.ok(result.screening_evidence_dir.startsWith(archiveDir));
  assert.equal(existsSync(join(result.screening_evidence_dir, 'report_r1.json')), true);
  const manifest = JSON.parse(readFileSync(
    join(result.screening_evidence_dir, 'manifest.json'), 'utf8'));
  assert.equal(manifest.status, 'rejected');
  assert.match(manifest.rejection_reason, /invalid generated-persistent/);
  assert.equal(manifest.archived_report_paths.length, 2);
});

test('the archive still proves the candidate after the workspace is deleted', () => {
  // Archiving only the report JSONs left the evidence pointing at a candidate that
  // the teardown removes, so nothing could be re-verified once the run was over.
  const data = fixture({ freeze: true });
  const archiveDir = mkdtempSync(join(tmpdir(), 'avo-durable-evidence-'));
  const result = authoritativeGeneratedPersistentVerification({
    status: 'ok', correctness: 'pass', benchmark_reports: data.reportPaths,
  }, {
    sessionPrefix: data.sessionPrefix,
    expectedRepeats: 2,
    workspace: data.workspace,
    archiveDir,
    languageMode: 'asm',
  });
  assert.equal(result.status, 'ok');
  const manifest = JSON.parse(readFileSync(
    join(result.screening_evidence_dir, 'manifest.json'), 'utf8'));
  // Every repeat measured one frozen artifact, so it is archived once.
  assert.equal(manifest.archived_candidates.length, 1);
  assert.deepEqual(manifest.candidate_copy_errors, []);

  rmSync(data.workspace, { recursive: true, force: true });

  const [archivedCandidate] = manifest.archived_candidates;
  assert.equal(existsSync(archivedCandidate.archived_path), true);
  const recorded = JSON.parse(readFileSync(
    join(result.screening_evidence_dir, 'report_r1.json'), 'utf8'));
  // The whole point: the surviving bytes can be checked against the digest the
  // report recorded, with the run's workspace long gone.
  assert.equal(sha256File(archivedCandidate.archived_path),
    recorded.artifact.candidate_sha256);
  assert.match(archivedCandidate.archived_path,
    new RegExp(`candidate_${recorded.artifact.candidate_sha256}\\.co$`));
});

test('the archiver refuses a candidate that points outside the workspace', () => {
  // candidate_path is agent-supplied and is archived before anything validates it,
  // so it must not become a way to copy arbitrary files into the evidence archive.
  const data = fixture();
  const outside = join(mkdtempSync(join(tmpdir(), 'avo-outside-')), 'secret.co');
  writeFileSync(outside, 'not part of any measurement');
  for (const reportPath of data.reportPaths) {
    const report = JSON.parse(readFileSync(reportPath, 'utf8'));
    report.artifact.candidate_path = outside;
    writeFileSync(reportPath, JSON.stringify(report));
  }
  const archiveDir = mkdtempSync(join(tmpdir(), 'avo-escape-evidence-'));
  const result = authoritativeGeneratedPersistentVerification({
    status: 'ok', correctness: 'pass', benchmark_reports: data.reportPaths,
  }, {
    sessionPrefix: data.sessionPrefix,
    expectedRepeats: 2,
    workspace: data.workspace,
    archiveDir,
    languageMode: 'asm',
  });
  assert.equal(result.status, 'failed');
  const manifest = JSON.parse(readFileSync(
    join(result.screening_evidence_dir, 'manifest.json'), 'utf8'));
  assert.deepEqual(manifest.archived_candidates, []);
  assert.equal(manifest.candidate_copy_errors.length, 1);
  assert.match(manifest.candidate_copy_errors[0].error, /outside its verify workspace/);
  assert.equal(readdirSync(result.screening_evidence_dir)
    .some((name) => name.startsWith('candidate_')), false);
});

test('partial reports are preserved when the verify agent reports failure', () => {
  const data = fixture();
  const archiveDir = join(data.workspace, 'failed-agent-evidence');
  const result = authoritativeGeneratedPersistentVerification({
    status: 'failed',
    correctness: 'pass',
    benchmark_reports: [data.reportPaths[0]],
  }, {
    sessionPrefix: data.sessionPrefix,
    expectedRepeats: 2,
    workspace: data.workspace,
    archiveDir,
    languageMode: 'asm',
  });
  assert.equal(result.status, 'failed');
  assert.equal(existsSync(join(result.screening_evidence_dir, 'report_r1.json')), true);
  const manifest = JSON.parse(readFileSync(
    join(result.screening_evidence_dir, 'manifest.json'), 'utf8'));
  assert.equal(manifest.status, 'agent_rejected');
  assert.equal(manifest.archived_report_paths.length, 1);
});

test('an unwritable evidence archive cannot turn valid evidence into a rejection', () => {
  const data = fixture();
  // The manifest is a diagnostic artifact; a read-only mount, a full disk or a
  // permissions mismatch must not decide whether a candidate is measurable.
  const archiveDir = join(data.workspace, 'readonly-evidence');
  mkdirSync(archiveDir, { recursive: true });
  const evidenceDir = join(archiveDir, data.sessionPrefix);
  mkdirSync(evidenceDir, { recursive: true });
  chmodSync(evidenceDir, 0o500);
  try {
    const result = authoritativeGeneratedPersistentVerification({
      status: 'ok',
      correctness: 'pass',
      benchmark_reports: data.reportPaths,
    }, {
      sessionPrefix: data.sessionPrefix,
      expectedRepeats: 2,
      workspace: data.workspace,
      archiveDir,
      languageMode: 'asm',
    });
    assert.equal(result.status, 'ok');
    assert.equal(result.evidence_rejection, undefined);
    assert.ok(result.verified_geomean > 0);
    // root ignores the mode bits, so only assert the write was blocked when it
    // actually could be.
    if (process.getuid && process.getuid() !== 0) {
      assert.equal(existsSync(join(evidenceDir, 'manifest.json')), false);
    }
  } finally {
    chmodSync(evidenceDir, 0o700);
  }
});
