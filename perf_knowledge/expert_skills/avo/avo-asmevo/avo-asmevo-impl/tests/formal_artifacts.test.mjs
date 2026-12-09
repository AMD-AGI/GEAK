import assert from 'node:assert/strict';
import {
  closeSync, mkdtempSync, mkdirSync, openSync, rmSync, statSync, utimesSync,
  readFileSync, symlinkSync, writeFileSync, writeSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import {
  captureIdentity, materializeSourceCorrectnessReport, md5File,
  resolveSourcePairedWorkspaceRoots, sha256File, verifyFormalArtifacts,
  verifySourcePairedArtifacts,
} from '../lib/formal_artifacts.mjs';

const root = mkdtempSync(join(tmpdir(), 'formal-artifacts-'));
const asmBackend = resolve(
  dirname(fileURLToPath(import.meta.url)), '../../asm-workflow/backend');
try {
  const capture = join(root, 'capture');
  mkdirSync(join(capture, 'memory'), { recursive: true });
  writeFileSync(join(capture, 'dispatch.json'), '{"grid":[1,1,1]}\n');
  const policyPath = join(capture, 'validation_policy.json');
  writeFileSync(policyPath, '{"schema_version":1,"regions":{}}\n');
  writeFileSync(join(capture, 'memory', 'region.bin'), Buffer.from([1, 2, 3]));
  const largeRegion = join(capture, 'memory', 'large-region.bin');
  writeFileSync(largeRegion, Buffer.alloc(9 * 1024 * 1024));
  mkdirSync(join(capture, 'output'));
  writeFileSync(join(capture, 'output', 'ignored.bin'), 'mutable');
  const baseline = join(root, 'ref.co');
  const candidate = join(root, 'candidate.co');
  writeFileSync(baseline, 'baseline');
  writeFileSync(candidate, 'candidate');

  const python = spawnSync('python3', ['-c', `
import sys
sys.path.insert(0, sys.argv[2])
from geak_asm_harness import _capture_identity
print(_capture_identity(sys.argv[1]))
`, capture, asmBackend], { encoding: 'utf8' });
  assert.equal(python.status, 0, python.stderr);
  assert.equal(captureIdentity(capture), python.stdout.trim());
  const dispatchPath = join(capture, 'dispatch.json');
  const dispatchStat = statSync(dispatchPath);
  const identityBeforeMtimeChange = captureIdentity(capture);
  utimesSync(
    dispatchPath, dispatchStat.atime,
    new Date(dispatchStat.mtime.getTime() + 1000));
  assert.equal(captureIdentity(capture), identityBeforeMtimeChange);
  const identityBeforeMiddleMutation = captureIdentity(capture);
  const largeStat = statSync(largeRegion);
  const largeFd = openSync(largeRegion, 'r+');
  try {
    writeSync(largeFd, Buffer.from([1]), 0, 1, 4 * 1024 * 1024);
  } finally {
    closeSync(largeFd);
  }
  utimesSync(largeRegion, largeStat.atime, largeStat.mtime);
  assert.notEqual(captureIdentity(capture), identityBeforeMiddleMutation);
  const restoreFd = openSync(largeRegion, 'r+');
  try {
    writeSync(restoreFd, Buffer.from([0]), 0, 1, 4 * 1024 * 1024);
  } finally {
    closeSync(restoreFd);
  }
  utimesSync(largeRegion, largeStat.atime, largeStat.mtime);

  const artifact = {
    baseline_path: baseline,
    candidate_path: candidate,
    capture_path: capture,
    baseline_sha256: sha256File(baseline),
    candidate_sha256: sha256File(candidate),
    capture_identity_sha256: captureIdentity(capture),
  };
  const reportPath = join(root, 'realcap_paired_result.json');
  assert.equal(verifyFormalArtifacts(artifact, reportPath).disk_verified, true);
  const outsideRoot = mkdtempSync(join(tmpdir(), 'formal-artifacts-outside-'));
  const outsideCandidate = join(outsideRoot, 'candidate.co');
  const escapedFormalCandidate = join(root, 'escaped-candidate.co');
  writeFileSync(outsideCandidate, 'outside candidate');
  symlinkSync(outsideCandidate, escapedFormalCandidate);
  assert.throws(() => verifyFormalArtifacts({
    ...artifact,
    candidate_path: escapedFormalCandidate,
    candidate_sha256: sha256File(outsideCandidate),
  }, reportPath), /canonically escapes/);
  rmSync(outsideRoot, { recursive: true, force: true });
  const sourceEval = join(root, 'source-eval');
  const sourceWorkspace = join(sourceEval, 'validation_workspace_precommit_v1');
  const sourceBaselineDir = join(sourceEval, 'baseline');
  mkdirSync(sourceWorkspace, { recursive: true });
  mkdirSync(sourceBaselineDir, { recursive: true });
  const sourceCandidate = join(sourceWorkspace, 'kernel.py');
  const sourceBaseline = join(sourceBaselineDir, 'kernel.py');
  const sourceReportPath = join(sourceWorkspace, 'paired_result.json');
  writeFileSync(sourceCandidate, 'candidate source');
  writeFileSync(sourceBaseline, 'baseline source');
  const sourceBuild = join(sourceWorkspace, 'build');
  mkdirSync(sourceBuild, { recursive: true });
  const sourceCorrectness = join(sourceBuild, 'correctness_report.json');
  writeFileSync(sourceCorrectness, JSON.stringify({ status: 'pass' }));
  const sourceReport = {
    candidate_file: sourceCandidate,
    candidate_md5: md5File(sourceCandidate),
    baseline_file: sourceBaseline,
    baseline_md5: md5File(sourceBaseline),
  };
  const sourceArtifact = verifySourcePairedArtifacts(
    sourceReport, sourceReportPath, sourceBaseline);
  assert.equal(sourceArtifact.disk_verified, true);
  assert.equal(sourceArtifact.candidate_sha256, sha256File(sourceCandidate));

  // COMMANDMENT harnesses may write correctness under the kernel tree. Ingest
  // deterministically materializes only a recent passing report into the
  // validation workspace, using an atomic temporary-file publication.
  const recoveryEval = join(root, 'recovery-eval');
  const recoveryWorkspace = join(recoveryEval, 'validation_workspace_precommit_v1');
  const recoveryReport = join(recoveryWorkspace, 'paired_result.json');
  const recoveryKernelRoot = join(root, 'recovery-kernel');
  const recoveryKernel = join(recoveryKernelRoot, 'source', 'kernel.py');
  const recoverySource = join(
    recoveryKernelRoot, 'build', 'correctness_report.json');
  mkdirSync(recoveryWorkspace, { recursive: true });
  mkdirSync(dirname(recoveryKernel), { recursive: true });
  mkdirSync(dirname(recoverySource), { recursive: true });
  writeFileSync(recoveryKernel, 'baseline');
  writeFileSync(recoverySource, JSON.stringify({ status: 'ok', error: null }));
  const recovered = materializeSourceCorrectnessReport(
    recoveryReport, recoveryKernel, { minMtimeMs: Date.now() - 1000 });
  const recoveryTarget = join(
    recoveryWorkspace, 'build', 'correctness_report.json');
  assert.equal(recovered.materialized, true);
  assert.deepEqual(
    JSON.parse(readFileSync(recoveryTarget, 'utf8')),
    { status: 'ok', error: null });
  assert.equal(
    materializeSourceCorrectnessReport(recoveryReport, recoveryKernel).materialized,
    false);
  const old = new Date(Date.now() - 60_000);
  utimesSync(recoveryTarget, old, old);
  assert.throws(() => materializeSourceCorrectnessReport(
    recoveryReport, recoveryKernel,
    { minMtimeMs: Date.now(), clockToleranceMs: 0 }),
  /canonical correctness report is stale/);
  rmSync(join(recoveryWorkspace, 'build'), { recursive: true });
  utimesSync(recoverySource, old, old);
  assert.throws(() => materializeSourceCorrectnessReport(
    recoveryReport, recoveryKernel,
    { minMtimeMs: Date.now(), clockToleranceMs: 0 }),
  /no eligible recent passing source correctness report.*stale/);

  const externalBaseline = join(root, 'original-kernel.py');
  writeFileSync(externalBaseline, 'baseline source');
  const aliasReport = {
    candidate_path: sourceCandidate,
    candidate_md5: md5File(sourceCandidate),
    baseline_path: externalBaseline,
    baseline_md5: md5File(externalBaseline),
  };
  assert.equal(verifySourcePairedArtifacts(
    aliasReport, sourceReportPath, externalBaseline).disk_verified, true);
  assert.throws(() => verifySourcePairedArtifacts(
    aliasReport, sourceReportPath, candidate),
  /baseline identity does not match|neither the original/);
  const originalTree = join(root, 'original-source-tree');
  const originalTreeKernel = join(originalTree, 'source', 'kernel.py');
  const nestedBaseline = join(sourceBaselineDir, 'source', 'kernel.py');
  mkdirSync(dirname(originalTreeKernel), { recursive: true });
  mkdirSync(dirname(nestedBaseline), { recursive: true });
  writeFileSync(originalTreeKernel, 'baseline source');
  writeFileSync(nestedBaseline, 'baseline source');
  const synthesizedArtifact = verifySourcePairedArtifacts({
    candidate_file: sourceCandidate,
    baseline_file: nestedBaseline,
  }, sourceReportPath, originalTree);
  assert.equal(synthesizedArtifact.identity_synthesized, true);
  assert.equal(synthesizedArtifact.original_baseline_path, originalTreeKernel);
  assert.equal(synthesizedArtifact.baseline_md5, md5File(nestedBaseline));
  // A formal harness may rename its measured copy. A unique content identity
  // still maps deterministically to the canonical original without relying on
  // the LLM-selected basename.
  const renamedBaseline = join(sourceBaselineDir, 'baseline_kernel.py');
  writeFileSync(renamedBaseline, 'baseline source');
  const renamedArtifact = verifySourcePairedArtifacts({
    candidate_file: sourceCandidate,
    baseline_file: renamedBaseline,
  }, sourceReportPath, originalTree);
  assert.equal(renamedArtifact.original_baseline_path, originalTreeKernel);
  // Hash-only provenance must fail closed when more than one canonical source
  // file has the same content.
  const duplicateCanonical = join(originalTree, 'source', 'duplicate.py');
  mkdirSync(dirname(duplicateCanonical), { recursive: true });
  writeFileSync(duplicateCanonical, 'baseline source');
  assert.throws(() => verifySourcePairedArtifacts({
    candidate_file: sourceCandidate,
    baseline_file: renamedBaseline,
  }, sourceReportPath, originalTree), /ambiguous content/);
  rmSync(duplicateCanonical);
  // A measurement mirror is not promoted to an original merely because no
  // canonical file remains.
  const mirrorOnlyTree = join(root, 'mirror-only-tree');
  const mirrorOnlyKernel = join(
    mirrorOnlyTree, 'source', 'source_golden', 'kernel.py');
  mkdirSync(dirname(mirrorOnlyKernel), { recursive: true });
  writeFileSync(mirrorOnlyKernel, 'baseline source');
  assert.throws(() => verifySourcePairedArtifacts({
    candidate_file: sourceCandidate,
    baseline_file: renamedBaseline,
  }, sourceReportPath, mirrorOnlyTree), /no matching file/);
  const duplicateOriginalKernel = join(
    originalTree, 'source', 'source_golden', 'kernel.py');
  const labeledBaseline = join(
    sourceEval, 'validation_baseline_precommit_v1', 'source', 'kernel.py');
  mkdirSync(dirname(duplicateOriginalKernel), { recursive: true });
  mkdirSync(dirname(labeledBaseline), { recursive: true });
  writeFileSync(duplicateOriginalKernel, 'baseline source');
  writeFileSync(labeledBaseline, 'baseline source');
  const labeledArtifact = verifySourcePairedArtifacts({
    candidate_file: sourceCandidate,
    baseline_file: labeledBaseline,
  }, sourceReportPath, originalTree);
  assert.equal(labeledArtifact.original_baseline_path, originalTreeKernel);
  const workspaceOriginal = join(
    originalTree, 'source', 'utils', 'gemm_config_utils.py');
  const baselineWorkspace = join(
    sourceEval, 'director_precommit', 'precommit_v1', 'baseline_ws');
  const baselineWorkspaceFile = join(
    baselineWorkspace, 'source', 'utils', 'gemm_config_utils.py');
  mkdirSync(dirname(workspaceOriginal), { recursive: true });
  mkdirSync(dirname(baselineWorkspaceFile), { recursive: true });
  writeFileSync(workspaceOriginal, 'baseline workspace source');
  writeFileSync(baselineWorkspaceFile, 'baseline workspace source');
  const workspaceArtifact = verifySourcePairedArtifacts({
    candidate_path: sourceWorkspace,
    candidate_md5: md5File(sourceCandidate),
    baseline_path: baselineWorkspace,
    baseline_md5: md5File(baselineWorkspaceFile),
  }, sourceReportPath, originalTree);
  assert.equal(workspaceArtifact.baseline_path, baselineWorkspaceFile);
  assert.equal(workspaceArtifact.candidate_path, sourceCandidate);
  assert.equal(workspaceArtifact.original_baseline_path, workspaceOriginal);
  assert.throws(() => verifySourcePairedArtifacts({
    candidate_path: sourceWorkspace,
    baseline_path: baselineWorkspace,
    baseline_md5: md5File(baselineWorkspaceFile),
  }, sourceReportPath, originalTree), /workspace requires an explicit MD5 identity/);
  const duplicateWorkspaceFile = join(sourceWorkspace, 'duplicate-kernel.py');
  writeFileSync(duplicateWorkspaceFile, 'candidate source');
  assert.throws(() => verifySourcePairedArtifacts({
    candidate_path: sourceWorkspace,
    candidate_md5: md5File(sourceCandidate),
    baseline_path: baselineWorkspace,
    baseline_md5: md5File(baselineWorkspaceFile),
  }, sourceReportPath, originalTree), /workspace MD5 matches multiple regular files/);
  rmSync(duplicateWorkspaceFile);
  assert.throws(() => verifySourcePairedArtifacts({
    ...sourceReport, candidate_md5: 'not-an-md5',
  }, sourceReportPath), /no valid candidate identity/);
  assert.throws(() => verifySourcePairedArtifacts(
    { ...sourceReport, candidate_md5: '0'.repeat(32) }, sourceReportPath),
  /candidate identity mismatch/);
  assert.throws(() => verifySourcePairedArtifacts({
    ...sourceReport,
    candidate_file: candidate,
    candidate_md5: md5File(candidate),
  }, sourceReportPath), /outside its validation workspace/);
  const escapedCandidate = join(sourceWorkspace, 'escaped-kernel.py');
  symlinkSync(candidate, escapedCandidate);
  assert.throws(() => verifySourcePairedArtifacts({
    ...sourceReport,
    candidate_file: escapedCandidate,
    candidate_md5: md5File(candidate),
  }, sourceReportPath), /outside its validation workspace/);
  const escapedBaseline = join(sourceBaselineDir, 'escaped-kernel.py');
  symlinkSync(externalBaseline, escapedBaseline);
  assert.throws(() => verifySourcePairedArtifacts({
    ...sourceReport,
    baseline_file: escapedBaseline,
    baseline_md5: md5File(externalBaseline),
  }, sourceReportPath), /neither the original nor inside the evaluation directory/);

  const wrongOriginalTree = join(root, 'wrong-original-tree');
  const wrongMappedBaseline = join(wrongOriginalTree, 'source', 'kernel.py');
  const matchingButWrongLocation = join(wrongOriginalTree, 'other', 'kernel.py');
  mkdirSync(dirname(wrongMappedBaseline), { recursive: true });
  mkdirSync(dirname(matchingButWrongLocation), { recursive: true });
  writeFileSync(wrongMappedBaseline, 'wrong same-name source');
  writeFileSync(matchingButWrongLocation, 'baseline source');
  assert.throws(() => verifySourcePairedArtifacts({
    candidate_file: sourceCandidate,
    baseline_file: nestedBaseline,
  }, sourceReportPath, wrongOriginalTree), /mapped original baseline .* does not match/);

  // director_precommit/<label>/paired_result.json is the layout Source evolve
  // actually writes. eval root is the parent of director_precommit, not the
  // precommit label directory.
  const seeded = join(root, 'seeded_source');
  const preDir = join(seeded, 'director_precommit', 'precommit_v1');
  const candidateWsFile = join(
    preDir, 'candidate_ws', 'source', 'triton_fused_moe_kernel.py');
  const baselineWsFile = join(
    preDir, 'baseline_ws', 'source', 'triton_fused_moe_kernel.py');
  const liveSource = join(seeded, 'source', 'triton_fused_moe_kernel.py');
  const goldenMirror = join(
    seeded, 'source', 'source_golden', 'triton_fused_moe_kernel.py');
  const frozenBaseline = join(
    seeded, 'baseline', 'source', 'triton_fused_moe_kernel.py');
  const avoRepoMirror = join(
    seeded, 'avo_repo', 'source', 'triton_fused_moe_kernel.py');
  const preReportPath = join(preDir, 'paired_result.json');
  const preBuild = join(preDir, 'build');
  mkdirSync(dirname(candidateWsFile), { recursive: true });
  mkdirSync(dirname(baselineWsFile), { recursive: true });
  mkdirSync(dirname(liveSource), { recursive: true });
  mkdirSync(dirname(goldenMirror), { recursive: true });
  mkdirSync(dirname(frozenBaseline), { recursive: true });
  mkdirSync(dirname(avoRepoMirror), { recursive: true });
  mkdirSync(preBuild, { recursive: true });
  const baselineWsGolden = join(
    preDir, 'baseline_ws', 'source', 'source_golden',
    'triton_fused_moe_kernel.py');
  const candidateWsGolden = join(
    preDir, 'candidate_ws', 'source', 'source_golden',
    'triton_fused_moe_kernel.py');
  mkdirSync(dirname(baselineWsGolden), { recursive: true });
  mkdirSync(dirname(candidateWsGolden), { recursive: true });
  writeFileSync(liveSource, 'baseline source kernel');
  writeFileSync(goldenMirror, 'baseline source kernel');
  writeFileSync(frozenBaseline, 'baseline source kernel');
  writeFileSync(avoRepoMirror, 'baseline source kernel');
  writeFileSync(baselineWsFile, 'baseline source kernel');
  writeFileSync(baselineWsGolden, 'baseline source kernel');
  writeFileSync(candidateWsFile, 'optimized source kernel');
  writeFileSync(candidateWsGolden, 'baseline source kernel');
  writeFileSync(join(preBuild, 'correctness_report.json'),
    JSON.stringify({ status: 'pass' }));
  const preRoots = resolveSourcePairedWorkspaceRoots(preReportPath);
  assert.equal(preRoots.workspaceKind, 'director_precommit');
  assert.equal(preRoots.workspaceLabel, 'precommit_v1');
  assert.equal(preRoots.evalDirectory, resolve(seeded));
  assert.equal(preRoots.reportDirectory, resolve(preDir));
  const preArtifact = verifySourcePairedArtifacts({
    candidate_path: candidateWsFile,
    candidate_md5: md5File(candidateWsFile),
    baseline_path: baselineWsFile,
    baseline_md5: md5File(baselineWsFile),
  }, preReportPath, seeded);
  assert.equal(preArtifact.disk_verified, true);
  assert.equal(preArtifact.original_baseline_path, resolve(liveSource));
  assert.equal(preArtifact.candidate_path, resolve(candidateWsFile));
  // Live-tree candidate paths (outside report dir, inside eval) must commit.
  const liveCandidateArtifact = verifySourcePairedArtifacts({
    candidate_file: liveSource,
    candidate_md5: md5File(liveSource),
    baseline_file: liveSource,
    baseline_md5: md5File(liveSource),
  }, preReportPath, seeded);
  assert.equal(liveCandidateArtifact.disk_verified, true);
  assert.equal(
    liveCandidateArtifact.original_baseline_path, resolve(liveSource));
  // Basename+content duplicates under seeded_source must resolve to the live
  // source file rather than failing commit with "ambiguous".
  const ambiguousReportBaseline = join(
    seeded, 'baseline', 'source', 'triton_fused_moe_kernel.py');
  const disambiguated = verifySourcePairedArtifacts({
    candidate_path: candidateWsFile,
    candidate_md5: md5File(candidateWsFile),
    baseline_path: ambiguousReportBaseline,
    baseline_md5: md5File(ambiguousReportBaseline),
  }, preReportPath, seeded);
  assert.equal(disambiguated.original_baseline_path, resolve(liveSource));
  // When live source/ was removed (common mid-campaign), fall back to the
  // frozen eval baseline/source copy instead of failing ambiguous.
  rmSync(liveSource);
  const frozenOnly = verifySourcePairedArtifacts({
    candidate_path: candidateWsFile,
    candidate_md5: md5File(candidateWsFile),
    baseline_path: baselineWsFile,
    baseline_md5: md5File(baselineWsFile),
  }, preReportPath, seeded);
  assert.equal(frozenOnly.original_baseline_path, resolve(frozenBaseline));
  writeFileSync(liveSource, 'baseline source kernel');

  writeFileSync(sourceCorrectness, JSON.stringify({
    status: 'fail',
    error: 'HIP out of memory',
  }));
  assert.throws(() => verifySourcePairedArtifacts(
    sourceReport, sourceReportPath, sourceBaseline),
  /canonical correctness report is not passing \(fail: HIP out of memory\)/);
  rmSync(sourceBuild, { recursive: true });
  assert.throws(() => verifySourcePairedArtifacts(
    sourceReport, sourceReportPath, sourceBaseline),
  /canonical correctness report is unreadable \(ENOENT\)/);
  const correctnessReference = join(root, 'capture-reference.co');
  writeFileSync(correctnessReference, 'original correctness oracle');
  const splitArtifact = {
    ...artifact,
    correctness_reference_path: correctnessReference,
    correctness_reference_sha256: sha256File(correctnessReference),
  };
  assert.equal(
    verifyFormalArtifacts(splitArtifact, reportPath).disk_verified, true);
  assert.throws(
    () => verifyFormalArtifacts({
      ...splitArtifact, correctness_reference_sha256: '0'.repeat(64),
    }, reportPath),
    /correctness_reference .* now hashes/);
  assert.throws(
    () => verifyFormalArtifacts({
      ...artifact, correctness_reference_path: correctnessReference,
    }, reportPath),
    /optional correctness reference identity is incomplete/);
  const policySha256 = sha256File(policyPath);
  assert.equal(
    verifyFormalArtifacts(
      artifact, reportPath, policySha256).validation_policy_sha256,
    policySha256);
  assert.throws(
    () => verifyFormalArtifacts(artifact, reportPath, '0'.repeat(64)),
    /validation policy identity/);
  assert.throws(
    () => verifyFormalArtifacts(
      artifact, join(root, 'other-workspace', 'realcap_paired_result.json')),
    /does not match workspace files/);
  writeFileSync(candidate, 'changed');
  assert.throws(
    () => verifyFormalArtifacts(artifact),
    /does not match workspace files/);

  // One generic message for every way verification can fail costs hours: a
  // rebuilt candidate and a capture that moved read identically in the log.
  // Each rejection must name the artifact that disagreed and both digests.
  writeFileSync(candidate, 'candidate');
  rmSync(candidate);
  let missing;
  try { verifyFormalArtifacts(artifact, reportPath); } catch (error) { missing = error; }
  assert.match(missing.message, /candidate .* is unreadable \(ENOENT\)/);
  assert.equal(missing.artifactComponent, 'candidate');

  writeFileSync(candidate, 'candidate');
  let moved;
  try {
    verifyFormalArtifacts(
      { ...artifact, capture_identity_sha256: '0'.repeat(64) }, reportPath);
  } catch (error) { moved = error; }
  assert.match(moved.message,
    /capture .* now hashes to [0-9a-f]{64}, but the report recorded 0{64}/);
  assert.equal(moved.artifactComponent, 'capture');

  console.log('7 passed');
} finally {
  rmSync(root, { recursive: true, force: true });
}
