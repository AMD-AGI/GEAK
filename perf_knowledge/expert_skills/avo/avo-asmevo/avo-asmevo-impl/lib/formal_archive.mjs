import {
  copyFileSync, existsSync, mkdirSync, readFileSync, realpathSync, renameSync,
  rmSync, statSync, writeFileSync,
} from 'node:fs';
import {
  dirname, extname, join, relative, resolve, sep,
} from 'node:path';
import {
  resolveSourcePairedWorkspaceRoots, sha256File, verifyFormalArtifacts,
  verifySourcePairedArtifacts,
} from './formal_artifacts.mjs';

const isWithin = (rootPath, filePath) => {
  const rel = relative(resolve(rootPath), resolve(filePath));
  return rel !== '..' && !rel.startsWith(`..${sep}`);
};

const atomicCopy = (source, target, nonce) => {
  const temp = `${target}.tmp-${nonce}`;
  try {
    copyFileSync(source, temp);
    renameSync(temp, target);
  } finally {
    rmSync(temp, { force: true });
  }
};

/**
 * Preserve raw Source formal evidence before semantic verification. This is a
 * diagnostic intake, never authoritative gate evidence. Only regular files
 * canonically contained by the evaluation tree or expected original are
 * copied, so a malformed report cannot use the archive as an arbitrary-file
 * reader. Verification may subsequently fail without cleanup erasing the
 * report and safely reachable identity carriers.
 */
export function preserveSourcePairedEvidence(
  reportPath, archiveDirectory, expectedBaselinePath = '',
) {
  const sourceReportPath = resolve(reportPath);
  const archiveDir = resolve(archiveDirectory);
  const intakeDir = join(archiveDir, 'intake');
  const {
    reportDirectory, evalDirectory,
  } = resolveSourcePairedWorkspaceRoots(sourceReportPath);
  const canonicalEval = realpathSync(evalDirectory);
  const canonicalReport = realpathSync(sourceReportPath);
  if (!isWithin(canonicalEval, canonicalReport)) {
    throw new Error('source paired report escapes its evaluation directory');
  }

  const allowedRoots = [canonicalEval];
  if (expectedBaselinePath && existsSync(expectedBaselinePath)) {
    allowedRoots.push(realpathSync(expectedBaselinePath));
  }
  mkdirSync(archiveDir, { recursive: true });
  if (!isWithin(canonicalEval, realpathSync(archiveDir))) {
    throw new Error('source paired intake archive escapes its evaluation directory');
  }
  mkdirSync(intakeDir, { recursive: true });
  const canonicalIntake = realpathSync(intakeDir);
  if (!isWithin(canonicalEval, canonicalIntake)) {
    throw new Error('source paired intake archive escapes its evaluation directory');
  }
  const nonce = `${process.pid}-${Date.now()}`;
  const intakeReportPath = join(intakeDir, 'paired_result.json');
  atomicCopy(canonicalReport, intakeReportPath, nonce);

  let report;
  let parseError = '';
  try {
    report = JSON.parse(readFileSync(canonicalReport, 'utf8'));
  } catch (error) {
    parseError = String(error.code || error.message);
    report = {};
  }
  const artifacts = {};
  const preserveFile = (name, rawPath) => {
    if (!rawPath) return;
    try {
      const canonical = realpathSync(resolve(String(rawPath)));
      const stat = statSync(canonical);
      if (!stat.isFile()
          || !allowedRoots.some((root) => isWithin(root, canonical))) {
        artifacts[name] = { source_path: String(rawPath), preserved: false };
        return;
      }
      const suffix = extname(canonical) || '.bin';
      const target = join(intakeDir, `${name}${suffix}`);
      atomicCopy(canonical, target, nonce);
      artifacts[name] = {
        source_path: canonical,
        archived_path: target,
        sha256: sha256File(target),
        preserved: true,
      };
    } catch (error) {
      artifacts[name] = {
        source_path: String(rawPath),
        preserved: false,
        error: String(error.code || error.message),
      };
    }
  };
  preserveFile(
    'candidate', report.candidate_file || report.candidate_path || '');
  preserveFile(
    'baseline', report.baseline_file || report.baseline_path || '');
  preserveFile(
    'correctness', join(reportDirectory, 'build', 'correctness_report.json'));

  const manifestPath = join(intakeDir, 'manifest.json');
  const manifestTemp = `${manifestPath}.tmp-${nonce}`;
  try {
    writeFileSync(manifestTemp, `${JSON.stringify({
      schema: 'source_formal_intake_v1',
      authoritative: false,
      source_report_path: sourceReportPath,
      archived_report_path: intakeReportPath,
      captured_at: new Date().toISOString(),
      parse_error: parseError || undefined,
      artifacts,
    }, null, 2)}\n`, 'utf8');
    renameSync(manifestTemp, manifestPath);
  } finally {
    rmSync(manifestTemp, { force: true });
  }
  return { reportPath: intakeReportPath, manifestPath, artifacts };
}

/**
 * Preserve a schema-v2 IR/ASM report and its workspace-local candidate before
 * verification. Baseline/capture inputs may be very large and intentionally
 * live outside the report workspace, so the diagnostic manifest records their
 * declared paths while copying only the confined candidate.
 */
export function preserveFormalEvidence(
  reportPath, archiveDirectory, evalDirectory,
) {
  const sourceReportPath = resolve(reportPath);
  const archiveDir = resolve(archiveDirectory);
  const intakeDir = join(archiveDir, 'intake');
  const canonicalEval = realpathSync(evalDirectory);
  const canonicalReport = realpathSync(sourceReportPath);
  const canonicalReportDirectory = realpathSync(dirname(sourceReportPath));
  if (!isWithin(canonicalEval, canonicalReport)) {
    throw new Error('formal report escapes its evaluation directory');
  }
  mkdirSync(archiveDir, { recursive: true });
  if (!isWithin(canonicalEval, realpathSync(archiveDir))) {
    throw new Error('formal intake archive escapes its evaluation directory');
  }
  mkdirSync(intakeDir, { recursive: true });
  if (!isWithin(canonicalEval, realpathSync(intakeDir))) {
    throw new Error('formal intake archive escapes its evaluation directory');
  }
  const nonce = `${process.pid}-${Date.now()}`;
  const intakeReportPath = join(intakeDir, 'realcap_paired_result.json');
  atomicCopy(canonicalReport, intakeReportPath, nonce);

  let report;
  let parseError = '';
  try {
    report = JSON.parse(readFileSync(canonicalReport, 'utf8'));
  } catch (error) {
    parseError = String(error.code || error.message);
    report = {};
  }
  const declaredArtifact = report.artifact || {};
  const candidate = {
    source_path: String(declaredArtifact.candidate_path || ''),
    preserved: false,
  };
  if (declaredArtifact.candidate_path) {
    try {
      const canonicalCandidate = realpathSync(
        resolve(String(declaredArtifact.candidate_path)));
      if (statSync(canonicalCandidate).isFile()
          && isWithin(canonicalReportDirectory, canonicalCandidate)) {
        const target = join(
          intakeDir, `candidate${extname(canonicalCandidate) || '.bin'}`);
        atomicCopy(canonicalCandidate, target, nonce);
        Object.assign(candidate, {
          source_path: canonicalCandidate,
          archived_path: target,
          sha256: sha256File(target),
          preserved: true,
        });
      }
    } catch (error) {
      candidate.error = String(error.code || error.message);
    }
  }
  const manifestPath = join(intakeDir, 'manifest.json');
  const manifestTemp = `${manifestPath}.tmp-${nonce}`;
  try {
    writeFileSync(manifestTemp, `${JSON.stringify({
      schema: 'formal_intake_v1',
      authoritative: false,
      source_report_path: sourceReportPath,
      archived_report_path: intakeReportPath,
      captured_at: new Date().toISOString(),
      parse_error: parseError || undefined,
      candidate,
      declared_baseline_path: declaredArtifact.baseline_path || '',
      declared_capture_path: declaredArtifact.capture_path || '',
    }, null, 2)}\n`, 'utf8');
    renameSync(manifestTemp, manifestPath);
  } finally {
    rmSync(manifestTemp, { force: true });
  }
  return { reportPath: intakeReportPath, manifestPath, candidate };
}

/**
 * Preserve the final formal report and its candidate outside the ephemeral
 * validation workspace. The archived copy remains independently verifiable
 * after cleanup removes validation_workspace/.
 */
export function archiveFormalReport(reportPath, archiveDirectory) {
  const sourceReportPath = resolve(reportPath);
  const archiveDir = resolve(archiveDirectory);
  const sourceReport = JSON.parse(readFileSync(sourceReportPath, 'utf8'));
  if (Number(sourceReport.schema_version) !== 2
      || !sourceReport.artifact || !sourceReport.artifact.candidate_path) {
    throw new Error('cannot archive incomplete formal report');
  }
  const policySha256 = sourceReport.correctness?.validation_policy_sha256 || '';
  const sourceArtifact = verifyFormalArtifacts(
    sourceReport.artifact, sourceReportPath, policySha256);

  mkdirSync(archiveDir, { recursive: true });
  const candidateSuffix = extname(sourceArtifact.candidate_path) || '.bin';
  const candidatePath = join(
    archiveDir, `candidate-${sourceArtifact.candidate_sha256}${candidateSuffix}`);
  const reportArchivePath = join(archiveDir, 'realcap_paired_result.json');
  const nonce = `${process.pid}-${Date.now()}`;
  const candidateTemp = `${candidatePath}.tmp-${nonce}`;
  const reportTemp = `${reportArchivePath}.tmp-${nonce}`;

  try {
    copyFileSync(sourceArtifact.candidate_path, candidateTemp);
    verifyFormalArtifacts({
      ...sourceArtifact,
      candidate_path: candidateTemp,
    }, '', policySha256);
    renameSync(candidateTemp, candidatePath);

    const artifact = verifyFormalArtifacts({
      ...sourceArtifact,
      candidate_path: candidatePath,
    }, reportArchivePath, policySha256);
    const archivedReport = {
      ...sourceReport,
      artifact,
      archive: {
        source_report_path: sourceReportPath,
        archived_at: new Date().toISOString(),
      },
    };
    writeFileSync(reportTemp, `${JSON.stringify(archivedReport, null, 2)}\n`, 'utf8');
    renameSync(reportTemp, reportArchivePath);
    return { reportPath: reportArchivePath, report: archivedReport };
  } finally {
    rmSync(candidateTemp, { force: true });
    rmSync(reportTemp, { force: true });
  }
}

export function archiveSourcePairedReport(
  reportPath, archiveDirectory, expectedBaselinePath = '',
) {
  const sourceReportPath = resolve(reportPath);
  const archiveDir = resolve(archiveDirectory);
  const { evalDirectory } = resolveSourcePairedWorkspaceRoots(sourceReportPath);
  const sourceReport = JSON.parse(readFileSync(sourceReportPath, 'utf8'));
  const sourceArtifact = verifySourcePairedArtifacts(
    sourceReport, sourceReportPath, expectedBaselinePath);

  mkdirSync(archiveDir, { recursive: true });
  if (!isWithin(realpathSync(evalDirectory), realpathSync(archiveDir))) {
    throw new Error('source paired archive escapes its evaluation directory');
  }
  const candidateSuffix = extname(sourceArtifact.candidate_path) || '.bin';
  const baselineSuffix = extname(sourceArtifact.baseline_path) || '.bin';
  const candidatePath = join(
    archiveDir, `candidate-${sourceArtifact.candidate_sha256}${candidateSuffix}`);
  const baselinePath = join(
    archiveDir, `baseline-${sourceArtifact.baseline_sha256}${baselineSuffix}`);
  const reportArchivePath = join(archiveDir, 'paired_result.json');
  const correctnessDirectory = join(archiveDir, 'build');
  const correctnessPath = join(correctnessDirectory, 'correctness_report.json');
  const nonce = `${process.pid}-${Date.now()}`;
  const candidateTemp = `${candidatePath}.tmp-${nonce}`;
  const baselineTemp = `${baselinePath}.tmp-${nonce}`;
  const correctnessTemp = `${correctnessPath}.tmp-${nonce}`;
  const reportTemp = `${reportArchivePath}.tmp-${nonce}`;

  try {
    copyFileSync(sourceArtifact.candidate_path, candidateTemp);
    copyFileSync(sourceArtifact.baseline_path, baselineTemp);
    mkdirSync(correctnessDirectory, { recursive: true });
    copyFileSync(sourceArtifact.correctness_report_path, correctnessTemp);
    renameSync(candidateTemp, candidatePath);
    renameSync(baselineTemp, baselinePath);
    renameSync(correctnessTemp, correctnessPath);
    const archivedReport = {
      ...sourceReport,
      candidate_file: candidatePath,
      candidate_md5: sourceArtifact.candidate_md5,
      baseline_file: baselinePath,
      baseline_md5: sourceArtifact.baseline_md5,
      archive: {
        source_report_path: sourceReportPath,
        archived_at: new Date().toISOString(),
      },
    };
    const artifact = verifySourcePairedArtifacts(
      archivedReport, reportArchivePath, expectedBaselinePath);
    archivedReport.artifact = artifact;
    writeFileSync(reportTemp, `${JSON.stringify(archivedReport, null, 2)}\n`, 'utf8');
    renameSync(reportTemp, reportArchivePath);
    return { reportPath: reportArchivePath, report: archivedReport };
  } finally {
    rmSync(candidateTemp, { force: true });
    rmSync(baselineTemp, { force: true });
    rmSync(correctnessTemp, { force: true });
    rmSync(reportTemp, { force: true });
  }
}
