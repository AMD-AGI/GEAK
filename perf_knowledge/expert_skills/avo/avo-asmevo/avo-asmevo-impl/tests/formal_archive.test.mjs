import assert from 'node:assert/strict';
import {
  existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync,
  writeFileSync,
} from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import {
  archiveFormalReport, archiveSourcePairedReport, preserveFormalEvidence,
  preserveSourcePairedEvidence,
} from '../lib/formal_archive.mjs';
import {
  captureIdentity, md5File, sha256File, verifyFormalArtifacts,
  verifySourcePairedArtifacts,
} from '../lib/formal_artifacts.mjs';

const root = mkdtempSync(join(tmpdir(), 'formal-archive-'));
try {
  const capture = join(root, 'capture');
  const workspace = join(root, 'validation_workspace');
  const archiveDir = join(root, 'avo_state', 'final_validation');
  mkdirSync(capture, { recursive: true });
  mkdirSync(workspace, { recursive: true });
  writeFileSync(join(capture, 'dispatch.json'), '{"grid":[1,1,1]}\n');
  const baseline = join(capture, 'kernel.hsaco');
  const candidate = join(workspace, 'candidate.co');
  writeFileSync(baseline, 'baseline');
  writeFileSync(candidate, 'candidate');

  const reportPath = join(workspace, 'realcap_paired_result.json');
  writeFileSync(reportPath, `${JSON.stringify({
    schema_version: 2,
    session_id: 'final_test',
    artifact: {
      baseline_path: baseline,
      candidate_path: candidate,
      capture_path: capture,
      baseline_sha256: sha256File(baseline),
      candidate_sha256: sha256File(candidate),
      capture_identity_sha256: captureIdentity(capture),
    },
  })}\n`);

  const formalIntake = preserveFormalEvidence(
    reportPath, join(root, 'avo_state', 'formal_intake'), root);
  const formalIntakeManifest = JSON.parse(
    readFileSync(formalIntake.manifestPath, 'utf8'));
  assert.equal(formalIntakeManifest.authoritative, false);
  assert.equal(formalIntakeManifest.candidate.preserved, true);
  assert.equal(
    readFileSync(formalIntakeManifest.candidate.archived_path, 'utf8'),
    'candidate');
  const archived = archiveFormalReport(reportPath, archiveDir);
  assert.equal(archived.reportPath, join(archiveDir, 'realcap_paired_result.json'));
  assert.equal(archived.report.artifact.disk_verified, true);
  assert.equal(archived.report.archive.source_report_path, reportPath);

  const archivedReportBeforeFailure = readFileSync(archived.reportPath, 'utf8');
  const archivedCandidatePath = archived.report.artifact.candidate_path;
  const archivedCandidateBeforeFailure = readFileSync(archivedCandidatePath, 'utf8');
  const invalidCandidate = join(workspace, 'invalid-candidate.co');
  writeFileSync(invalidCandidate, 'different candidate');
  const invalidReportPath = join(workspace, 'invalid-report.json');
  writeFileSync(invalidReportPath, `${JSON.stringify({
    ...JSON.parse(readFileSync(reportPath, 'utf8')),
    artifact: {
      ...JSON.parse(readFileSync(reportPath, 'utf8')).artifact,
      candidate_path: invalidCandidate,
    },
  })}\n`);
  assert.throws(
    () => archiveFormalReport(invalidReportPath, archiveDir),
    /artifact identity does not match/);
  assert.equal(readFileSync(archived.reportPath, 'utf8'), archivedReportBeforeFailure);
  assert.equal(
    readFileSync(archivedCandidatePath, 'utf8'), archivedCandidateBeforeFailure);

  const sourceWorkspace = join(root, 'source_validation_workspace');
  const sourceBaselineDir = join(root, 'source_baseline');
  mkdirSync(sourceWorkspace);
  mkdirSync(sourceBaselineDir);
  const sourceCandidate = join(sourceWorkspace, 'kernel.py');
  const sourceBaseline = join(sourceBaselineDir, 'kernel.py');
  writeFileSync(sourceCandidate, 'candidate source');
  writeFileSync(sourceBaseline, 'baseline source');
  const sourceCorrectness = join(
    sourceWorkspace, 'build', 'correctness_report.json');
  mkdirSync(join(sourceWorkspace, 'build'));
  writeFileSync(sourceCorrectness, `${JSON.stringify({ status: 'pass' })}\n`);
  const sourceReportPath = join(sourceWorkspace, 'paired_result.json');
  writeFileSync(sourceReportPath, `${JSON.stringify({
    schema: 'director_source_paired_v1',
    candidate_file: sourceCandidate,
    baseline_file: sourceBaseline,
  })}\n`);
  const sourceArchiveDir = join(root, 'avo_state', 'source_final_validation');
  const intake = preserveSourcePairedEvidence(
    sourceReportPath, sourceArchiveDir, sourceBaseline);
  const intakeManifest = JSON.parse(readFileSync(intake.manifestPath, 'utf8'));
  assert.equal(intakeManifest.authoritative, false);
  assert.equal(intakeManifest.artifacts.candidate.preserved, true);
  assert.equal(intakeManifest.artifacts.baseline.preserved, true);
  assert.equal(intakeManifest.artifacts.correctness.preserved, true);
  const escapedArchiveTarget = mkdtempSync(join(tmpdir(), 'formal-archive-escape-'));
  const escapedArchive = join(root, 'escaped-source-archive');
  symlinkSync(escapedArchiveTarget, escapedArchive, 'dir');
  assert.throws(() => preserveSourcePairedEvidence(
    sourceReportPath, escapedArchive, sourceBaseline),
  /archive escapes its evaluation directory/);
  rmSync(escapedArchiveTarget, { recursive: true, force: true });
  const sourceArchived = archiveSourcePairedReport(
    sourceReportPath, sourceArchiveDir, sourceBaseline);
  assert.equal(sourceArchived.reportPath, join(sourceArchiveDir, 'paired_result.json'));
  assert.equal(sourceArchived.report.artifact.disk_verified, true);
  assert.equal(
    sourceArchived.report.artifact.original_baseline_path, sourceBaseline);
  assert.equal(sourceArchived.report.candidate_md5, md5File(sourceCandidate));
  assert.equal(sourceArchived.report.baseline_md5, md5File(sourceBaseline));
  assert.equal(
    readFileSync(join(sourceArchiveDir, 'build', 'correctness_report.json'), 'utf8'),
    readFileSync(sourceCorrectness, 'utf8'));
  rmSync(sourceWorkspace, { recursive: true, force: true });
  const durableSourceReport = JSON.parse(
    readFileSync(sourceArchived.reportPath, 'utf8'));
  assert.equal(verifySourcePairedArtifacts(
    durableSourceReport, sourceArchived.reportPath).disk_verified, true);
  assert.equal(existsSync(intake.reportPath), true);
  assert.equal(
    readFileSync(intakeManifest.artifacts.candidate.archived_path, 'utf8'),
    'candidate source');

  // Intake happens before semantic verification. A provenance failure remains
  // diagnosable after cleanup, but the intake is explicitly non-authoritative.
  const rejectedWorkspace = join(root, 'rejected_validation_workspace');
  const rejectedBuild = join(rejectedWorkspace, 'build');
  mkdirSync(rejectedBuild, { recursive: true });
  const rejectedCandidate = join(rejectedWorkspace, 'candidate.py');
  const rejectedBaseline = join(rejectedWorkspace, 'baseline_kernel.py');
  const rejectedReportPath = join(rejectedWorkspace, 'paired_result.json');
  writeFileSync(rejectedCandidate, 'rejected candidate');
  writeFileSync(rejectedBaseline, 'renamed baseline');
  writeFileSync(
    join(rejectedBuild, 'correctness_report.json'),
    `${JSON.stringify({ status: 'pass' })}\n`);
  writeFileSync(rejectedReportPath, `${JSON.stringify({
    candidate_file: rejectedCandidate,
    baseline_file: rejectedBaseline,
  })}\n`);
  const rejectedArchive = join(root, 'avo_state', 'rejected_source_formal');
  const rejectedIntake = preserveSourcePairedEvidence(
    rejectedReportPath, rejectedArchive, sourceBaselineDir);
  assert.throws(() => archiveSourcePairedReport(
    rejectedReportPath, rejectedArchive, sourceBaselineDir),
  /no matching file/);
  rmSync(rejectedWorkspace, { recursive: true, force: true });
  assert.equal(existsSync(rejectedIntake.reportPath), true);
  const rejectedManifest = JSON.parse(
    readFileSync(rejectedIntake.manifestPath, 'utf8'));
  assert.equal(rejectedManifest.authoritative, false);
  assert.equal(rejectedManifest.artifacts.baseline.preserved, true);

  // Even malformed JSON is copied before parsing so cleanup cannot erase the
  // only evidence explaining a failed ingest.
  const malformedWorkspace = join(root, 'malformed_validation_workspace');
  mkdirSync(malformedWorkspace);
  const malformedReport = join(malformedWorkspace, 'paired_result.json');
  writeFileSync(malformedReport, '{"candidate_file":');
  const malformedIntake = preserveSourcePairedEvidence(
    malformedReport, join(root, 'avo_state', 'malformed_source_formal'));
  const malformedManifest = JSON.parse(
    readFileSync(malformedIntake.manifestPath, 'utf8'));
  assert.ok(malformedManifest.parse_error);
  assert.equal(
    readFileSync(malformedIntake.reportPath, 'utf8'), '{"candidate_file":');

  // A report cannot turn diagnostic preservation into an arbitrary-file
  // reader by naming an artifact outside the evaluation/original roots.
  const outsideRoot = mkdtempSync(join(tmpdir(), 'formal-intake-outside-'));
  const outsideFile = join(outsideRoot, 'secret.py');
  writeFileSync(outsideFile, 'must not be copied');
  const confinedWorkspace = join(root, 'confined_validation_workspace');
  mkdirSync(confinedWorkspace);
  const confinedBaseline = join(confinedWorkspace, 'baseline.py');
  writeFileSync(confinedBaseline, 'baseline');
  const confinedReport = join(confinedWorkspace, 'paired_result.json');
  writeFileSync(confinedReport, `${JSON.stringify({
    candidate_file: outsideFile,
    baseline_file: confinedBaseline,
  })}\n`);
  const confinedIntake = preserveSourcePairedEvidence(
    confinedReport, join(root, 'avo_state', 'confined_source_formal'));
  const confinedManifest = JSON.parse(
    readFileSync(confinedIntake.manifestPath, 'utf8'));
  assert.equal(confinedManifest.artifacts.candidate.preserved, false);
  assert.equal(confinedManifest.artifacts.baseline.preserved, true);
  rmSync(outsideRoot, { recursive: true, force: true });

  rmSync(workspace, { recursive: true, force: true });
  assert.equal(existsSync(reportPath), false);
  assert.equal(existsSync(archived.reportPath), true);
  assert.equal(existsSync(formalIntake.reportPath), true);
  const durableReport = JSON.parse(readFileSync(archived.reportPath, 'utf8'));
  assert.equal(
    verifyFormalArtifacts(durableReport.artifact, archived.reportPath).disk_verified,
    true);
  assert.equal(readFileSync(durableReport.artifact.candidate_path, 'utf8'), 'candidate');
  console.log('8 formal archive tests passed.');
} finally {
  rmSync(root, { recursive: true, force: true });
}
