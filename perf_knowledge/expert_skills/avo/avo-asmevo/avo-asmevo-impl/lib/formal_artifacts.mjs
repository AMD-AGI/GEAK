import {
  closeSync, copyFileSync, existsSync, mkdirSync, openSync, readFileSync,
  readSync, readdirSync, realpathSync, renameSync, rmSync, statSync,
} from 'node:fs';
import { createHash } from 'node:crypto';
import { basename, dirname, join, relative, resolve, sep } from 'node:path';

const lexical = (a, b) => (a < b ? -1 : (a > b ? 1 : 0));

export function sha256File(filePath) {
  return createHash('sha256').update(readFileSync(filePath)).digest('hex');
}

export function md5File(filePath) {
  return createHash('md5').update(readFileSync(filePath)).digest('hex');
}

const isWithin = (rootPath, filePath) => {
  const rel = relative(resolve(rootPath), resolve(filePath));
  return rel !== '..' && !rel.startsWith(`..${sep}`);
};

const canonicalPath = (path) => realpathSync(resolve(path));

const isWithinCanonical = (rootPath, filePath) => {
  const rel = relative(canonicalPath(rootPath), canonicalPath(filePath));
  return rel !== '..' && !rel.startsWith(`..${sep}`);
};

const resolveReportedArtifactFile = (name, reportedPath, recordedMd5) => {
  const canonical = canonicalPath(reportedPath);
  const stat = statSync(canonical);
  if (stat.isFile()) return canonical;
  if (!stat.isDirectory()) {
    throw new Error(`source paired ${name} is not a regular file or workspace`);
  }
  if (!recordedMd5) {
    throw new Error(
      `source paired ${name} workspace requires an explicit MD5 identity`);
  }

  // Backward compatibility for reports that named a workspace while recording
  // the MD5 of one source file. Normalize only when the digest identifies one
  // regular file unambiguously; a directory is never treated as a tree digest.
  const matches = [];
  const ignoredDirectories = new Set([
    '.git', '.torch_ext', '__pycache__', 'build', 'node_modules',
  ]);
  const walk = (directory) => {
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
      const path = join(directory, entry.name);
      if (!isWithinCanonical(canonical, path)) continue;
      if (entry.isDirectory()) {
        if (!ignoredDirectories.has(entry.name)) walk(path);
      } else if (entry.isFile() && md5File(path) === recordedMd5) {
        matches.push(canonicalPath(path));
      }
    }
  };
  walk(canonical);
  if (matches.length === 1) return matches[0];
  if (matches.length > 1) {
    throw new Error(
      `source paired ${name} workspace MD5 matches multiple regular files`);
  }
  throw new Error(
    `source paired ${name} workspace MD5 matches no regular file`);
};

/**
 * Source formal reports use two on-disk layouts:
 *   eval/validation_workspace[_label]/paired_result.json
 *   eval/director_precommit/<label>/paired_result.json
 * In the second layout, dirname(reportDir) is director_precommit — not EVAL_DIR.
 * Resolve the real eval root so candidate/baseline containment and baseline
 * mapping look at the seeded source tree rather than the precommit wrapper.
 */
export function resolveSourcePairedWorkspaceRoots(reportPath) {
  const reportDirectory = dirname(resolve(String(reportPath || '')));
  const parent = dirname(reportDirectory);
  const reportBase = basename(reportDirectory);
  if (/^validation_workspace(?:_.*)?$/.test(reportBase)) {
    return {
      reportDirectory,
      evalDirectory: parent,
      workspaceKind: 'validation_workspace',
      workspaceLabel: reportBase.replace(/^validation_workspace_?/, '') || '',
    };
  }
  if (basename(parent) === 'director_precommit') {
    return {
      reportDirectory,
      evalDirectory: dirname(parent),
      workspaceKind: 'director_precommit',
      workspaceLabel: reportBase,
    };
  }
  return {
    reportDirectory,
    evalDirectory: parent,
    workspaceKind: 'generic',
    workspaceLabel: '',
  };
}

/**
 * Recover a Source correctness artifact written by a COMMANDMENT harness to
 * the kernel tree instead of the validation workspace.
 *
 * Only a recent, parseable passing report from deterministic paths derived
 * from expectedBaselinePath is eligible. The copy is published atomically so
 * commit ingest never observes a partially-written JSON file.
 */
export function materializeSourceCorrectnessReport(
  reportPath, expectedBaselinePath, options = {},
) {
  const { reportDirectory } = resolveSourcePairedWorkspaceRoots(reportPath);
  const target = join(reportDirectory, 'build', 'correctness_report.json');
  if (existsSync(target)) {
    const minMtimeMs = Math.max(0, Number(options.minMtimeMs) || 0);
    const targetStat = statSync(target);
    const clockToleranceMs = Math.max(
      0, Number(options.clockToleranceMs == null ? 2000 : options.clockToleranceMs) || 0);
    if (!targetStat.isFile()
        || targetStat.mtimeMs + clockToleranceMs < minMtimeMs) {
      throw new Error(`source canonical correctness report is stale: ${target}`);
    }
    return { path: canonicalPath(target), materialized: false, source: target };
  }
  if (!expectedBaselinePath || !existsSync(expectedBaselinePath)) return null;

  const expected = resolve(expectedBaselinePath);
  const expectedStat = statSync(expected);
  const roots = [];
  const addRoot = (path) => {
    const resolved = resolve(path);
    if (!roots.includes(resolved)) roots.push(resolved);
  };
  if (expectedStat.isDirectory()) {
    addRoot(expected);
    addRoot(join(expected, 'baseline'));
  } else if (expectedStat.isFile()) {
    const parent = dirname(expected);
    addRoot(parent);
    addRoot(dirname(parent));
  } else {
    return null;
  }

  const minMtimeMs = Math.max(0, Number(options.minMtimeMs) || 0);
  const nowMs = Number(options.nowMs) || Date.now();
  const clockToleranceMs = Math.max(
    0, Number(options.clockToleranceMs == null ? 2000 : options.clockToleranceMs) || 0);
  const maxFutureSkewMs = Math.max(
    0, Number(options.maxFutureSkewMs == null ? 300000 : options.maxFutureSkewMs) || 0);
  const passing = new Set(['ok', 'pass', 'passed', 'success']);
  const rejected = [];

  for (const root of roots) {
    const source = join(root, 'build', 'correctness_report.json');
    if (!existsSync(source)) continue;
    let parsed;
    let sourceStat;
    try {
      sourceStat = statSync(source);
      if (!sourceStat.isFile()) continue;
      if (sourceStat.mtimeMs + clockToleranceMs < minMtimeMs) {
        rejected.push(`${source}: stale`);
        continue;
      }
      if (sourceStat.mtimeMs > nowMs + maxFutureSkewMs) {
        rejected.push(`${source}: future timestamp`);
        continue;
      }
      parsed = JSON.parse(readFileSync(source, 'utf8'));
    } catch (error) {
      rejected.push(`${source}: ${error.code || error.message}`);
      continue;
    }
    const status = String(parsed?.status || '').toLowerCase();
    if (!passing.has(status)) {
      rejected.push(`${source}: status=${status || 'missing'}`);
      continue;
    }

    mkdirSync(dirname(target), { recursive: true });
    if (!isWithinCanonical(reportDirectory, dirname(target))) {
      throw new Error('source canonical correctness directory escapes validation workspace');
    }
    const temp = `${target}.tmp-${process.pid}-${Date.now()}`;
    try {
      copyFileSync(source, temp);
      const copied = JSON.parse(readFileSync(temp, 'utf8'));
      if (!passing.has(String(copied?.status || '').toLowerCase())) {
        throw new Error('copied correctness report is not passing');
      }
      renameSync(temp, target);
    } finally {
      rmSync(temp, { force: true });
    }
    return {
      path: canonicalPath(target),
      materialized: true,
      source: canonicalPath(source),
    };
  }
  if (rejected.length) {
    throw new Error(
      `no eligible recent passing source correctness report (${rejected.join('; ')})`);
  }
  return null;
}

// Measurement / lineage mirrors — not the frozen original kernel. Note:
 // eval `baseline/source/...` is intentionally NOT ephemeral: when the live
 // `source/` tree was mutated or removed, that frozen copy is the original.
const EPHEMERAL_BASELINE_PATH_PARTS = new Set([
  'source_golden', 'baseline_ws', 'candidate_ws',
  'director_precommit', 'validation_workspace', 'validation_baseline',
  'avo_repo', 'avo_state',
]);

const isEphemeralBaselineRel = (relPath) => relPath.split(sep).some(
  (part) => EPHEMERAL_BASELINE_PATH_PARTS.has(part)
    || part.startsWith('validation_workspace')
    || part.startsWith('validation_baseline'));

const preferCanonicalBaselineMatches = (matches, expectedRoot) => {
  const ranked = matches.map((path) => {
    const rel = relative(expectedRoot, path);
    const parts = rel.split(sep);
    const ephemeral = isEphemeralBaselineRel(rel);
    const underSource = parts[0] === 'source';
    const underFrozenBaseline = parts[0] === 'baseline' && parts[1] === 'source';
    // Prefer live source/<file>, then frozen baseline/source/<file>, over
    // measurement copies under baseline_ws / avo_repo / source_golden / etc.
    return {
      path, rel, ephemeral, underSource, underFrozenBaseline, depth: parts.length,
    };
  });
  const primary = ranked.filter((entry) => !entry.ephemeral);
  // Measurement mirrors never become an original merely because cleanup
  // removed every canonical match. The caller must fail closed or use the
  // explicit frozen baseline/source mapping instead.
  if (primary.length === 0) return [];
  const pool = primary;
  const sourcePool = pool.filter((entry) => entry.underSource);
  const frozenPool = pool.filter((entry) => entry.underFrozenBaseline);
  const finalPool = sourcePool.length > 0
    ? sourcePool
    : (frozenPool.length > 0 ? frozenPool : pool);
  finalPool.sort((a, b) => a.depth - b.depth || lexical(a.rel, b.rel));
  const bestDepth = finalPool[0].depth;
  const tied = finalPool.filter((entry) => entry.depth === bestDepth);
  if (tied.length === 1) return [tied[0].path];
  const nonEphemeralTied = tied.filter((entry) => !entry.ephemeral);
  if (nonEphemeralTied.length === 1) return [nonEphemeralTied[0].path];
  return matches;
};

const resolveExpectedBaselineFile = (
  expectedPath, reportedBaselinePath, evalDirectory, reportDirectory,
  baselineSha256, workspaceKind = 'generic', workspaceLabel = '',
) => {
  const expected = canonicalPath(expectedPath);
  const expectedStat = statSync(expected);
  if (expectedStat.isFile()) return expected;
  if (!expectedStat.isDirectory()) {
    throw new Error(`source paired original baseline is not a file or directory: ${expected}`);
  }

  // Report already points at the live source/<...> file inside the original
  // tree: that is the authoritative original even when measurement mirrors
  // also exist. Ignore ephemeral mirrors and the frozen eval baseline/ copy
  // here so mapping can still prefer live source/ when both are present.
  if (isWithin(expected, reportedBaselinePath)
      && isWithinCanonical(expected, reportedBaselinePath)
      && existsSync(reportedBaselinePath)
      && statSync(reportedBaselinePath).isFile()
      && sha256File(reportedBaselinePath) === baselineSha256) {
    const reportedCanonical = canonicalPath(reportedBaselinePath);
    const reportedRel = relative(expected, reportedCanonical);
    if (!isEphemeralBaselineRel(reportedRel)
        && reportedRel.split(sep)[0] === 'source') {
      return reportedCanonical;
    }
  }

  // The evaluation baseline mirrors the original tree. Preserve that
  // relationship instead of guessing from an arbitrary path suffix.
  const mappingRoots = [join(evalDirectory, 'baseline')];
  const workspaceMatch = basename(reportDirectory)
    .match(/^validation_workspace(?:_(.+))?$/);
  if (workspaceMatch) {
    mappingRoots.push(join(
      evalDirectory,
      workspaceMatch[1]
        ? `validation_baseline_${workspaceMatch[1]}`
        : 'validation_baseline'));
  }
  if (workspaceKind === 'director_precommit') {
    mappingRoots.push(join(reportDirectory, 'baseline_ws'));
    if (workspaceLabel) {
      mappingRoots.push(join(
        evalDirectory, 'director_precommit', workspaceLabel, 'baseline_ws'));
    }
  }
  for (const evalBaseline of mappingRoots) {
    if (!existsSync(evalBaseline)
        || !isWithin(evalBaseline, reportedBaselinePath)
        || !isWithinCanonical(evalBaseline, reportedBaselinePath)) {
      continue;
    }
    const relFromMirror = relative(
      canonicalPath(evalBaseline), canonicalPath(reportedBaselinePath));
    // Prefer live <rel>, then frozen eval baseline/<rel> when the live file
    // was removed. If the live mapped path exists but content diverged, fail
    // closed rather than guessing another same-basename file.
    const primaryMapped = join(expected, relFromMirror);
    const frozenMapped = join(expected, 'baseline', relFromMirror);
    const usable = (mapped) => isWithin(expected, mapped) && existsSync(mapped)
      && isWithinCanonical(expected, mapped) && statSync(mapped).isFile();
    if (usable(primaryMapped)) {
      if (sha256File(primaryMapped) !== baselineSha256) {
        throw new Error(
          `mapped original baseline ${primaryMapped} does not match reported baseline content`);
      }
      return canonicalPath(primaryMapped);
    }
    if (usable(frozenMapped) && sha256File(frozenMapped) === baselineSha256) {
      return canonicalPath(frozenMapped);
    }
  }

  // Compatibility fallback for layouts that cannot be mapped. Directors and
  // harnesses historically renamed the measured copy (for example
  // baseline_kernel.py for an original kernel.py). Content identity may map
  // such a copy only when it identifies one canonical, non-ephemeral original
  // unambiguously. A same-name match remains preferred when available.
  const sameNameMatches = [];
  const contentMatches = [];
  const ignoredSearchDirectories = new Set([
    '.git', '.torch_ext', '__pycache__', 'build', 'node_modules',
  ]);
  const wantedName = basename(reportedBaselinePath);
  const walk = (directory, sameNameOnly) => {
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
      const path = join(directory, entry.name);
      if (!isWithinCanonical(expected, path)) continue;
      const rel = relative(expected, path);
      if (entry.isDirectory()) {
        if (ignoredSearchDirectories.has(entry.name)
            || isEphemeralBaselineRel(rel)) {
          continue;
        }
        walk(path, sameNameOnly);
      } else if (entry.isFile()) {
        if (sameNameOnly && entry.name !== wantedName) continue;
        let matchesIdentity = false;
        try {
          matchesIdentity = sha256File(path) === baselineSha256;
        } catch {
          // An unrelated unreadable file must not make an otherwise explicit,
          // unique baseline identity unavailable.
        }
        if (!matchesIdentity) continue;
        const canonical = canonicalPath(path);
        if (sameNameOnly) sameNameMatches.push(canonical);
        else contentMatches.push(canonical);
      }
    }
  };
  walk(expected, true);
  const sameNamePreferred = preferCanonicalBaselineMatches(
    sameNameMatches, expected);
  if (sameNamePreferred.length === 1) return sameNamePreferred[0];
  if (sameNamePreferred.length > 1 || sameNameMatches.length > 1) {
    throw new Error(
      `source paired baseline ${reportedBaselinePath} has ambiguous basename and content `
      + `matches under original source tree ${expected}`);
  }
  walk(expected, false);
  const contentPreferred = preferCanonicalBaselineMatches(contentMatches, expected);
  if (contentPreferred.length === 1) return contentPreferred[0];
  if (contentPreferred.length > 1 || contentMatches.length > 1) {
    throw new Error(
      `source paired baseline ${reportedBaselinePath} has ambiguous content `
      + `matches under original source tree ${expected}`);
  }
  throw new Error(
    `source paired baseline ${reportedBaselinePath} has no matching file `
    + `under original source tree ${expected}`);
};

export function verifySourcePairedArtifacts(
  report, reportPath, expectedBaselinePath = '',
) {
  if (!report || !reportPath) {
    throw new Error('source paired report artifact identity is incomplete');
  }
  const {
    reportDirectory, evalDirectory, workspaceKind, workspaceLabel,
  } = resolveSourcePairedWorkspaceRoots(reportPath);
  const reportedCandidatePath = String(
    report.candidate_file || report.candidate_path || '');
  const reportedBaselinePath = String(
    report.baseline_file || report.baseline_path || '');
  if (!reportedCandidatePath || !reportedBaselinePath) {
    throw new Error('source paired report artifact identity is incomplete');
  }
  let canonicalReportDirectory;
  let canonicalEvalDirectory;
  try {
    canonicalReportDirectory = canonicalPath(reportDirectory);
    canonicalEvalDirectory = canonicalPath(evalDirectory);
  } catch (error) {
    throw new Error(
      `source paired validation workspace is unreadable (${error.code || error.message})`);
  }
  // Candidates must stay inside the evaluation tree. For director_precommit
  // reports the measured file may live under candidate_ws (report dir) or the
  // live seeded source tree (eval root); both are valid measurement sandboxes.
  // Restricting to reportDirectory alone rejected live-tree candidates and
  // left Source commit-starved despite accepted paired geomeans.
  const candidateInReport = isWithin(reportDirectory, reportedCandidatePath)
    && isWithinCanonical(canonicalReportDirectory, reportedCandidatePath);
  const candidateInEval = isWithin(evalDirectory, reportedCandidatePath)
    && isWithinCanonical(canonicalEvalDirectory, reportedCandidatePath);
  if (!candidateInReport && !candidateInEval) {
    throw new Error('source paired candidate lies outside its validation workspace');
  }
  const verify = (name, path, expectedMd5) => {
    const recordedMd5 = String(expectedMd5 || '');
    if (recordedMd5 && !/^[0-9a-f]{32}$/i.test(recordedMd5)) {
      throw new Error(`source paired report has no valid ${name} identity`);
    }
    let resolvedPath;
    try {
      resolvedPath = resolveReportedArtifactFile(
        name, path, recordedMd5.toLowerCase());
    } catch (error) {
      throw new Error(
        `source paired ${name} ${path} is invalid (${error.code || error.message})`);
    }
    const actualMd5 = md5File(resolvedPath);
    if (recordedMd5 && actualMd5 !== recordedMd5.toLowerCase()) {
      throw new Error(
        `source paired ${name} identity mismatch: ${actualMd5} != ${recordedMd5}`);
    }
    return {
      path: resolvedPath,
      md5: actualMd5,
      sha256: sha256File(resolvedPath),
      identity_synthesized: !recordedMd5,
    };
  };
  const baseline = verify(
    'baseline', reportedBaselinePath, report.baseline_md5);
  const candidate = verify(
    'candidate', reportedCandidatePath, report.candidate_md5);
  let expectedBaselineFile = '';
  if (expectedBaselinePath) {
    try {
      expectedBaselineFile = resolveExpectedBaselineFile(
        expectedBaselinePath, baseline.path, canonicalEvalDirectory,
        canonicalReportDirectory, baseline.sha256, workspaceKind,
        workspaceLabel);
    } catch (error) {
      throw new Error(
        `source paired original baseline ${expectedBaselinePath} could not be resolved `
        + `(${error.code || error.message})`);
    }
  }
  const baselineIsExpected = expectedBaselineFile
    && baseline.path === expectedBaselineFile;
  const baselineLexicallyInEval = isWithin(evalDirectory, baseline.path);
  const baselineCanonicallyInEval = baselineLexicallyInEval
    && isWithinCanonical(canonicalEvalDirectory, baseline.path);
  if ((baselineLexicallyInEval && !baselineCanonicallyInEval)
      || (!baselineCanonicallyInEval && !baselineIsExpected)) {
    throw new Error(
      'source paired baseline is neither the original nor inside the evaluation directory');
  }
  if (expectedBaselineFile) {
    let expectedSha256;
    try {
      expectedSha256 = sha256File(expectedBaselineFile);
    } catch (error) {
      throw new Error(
        `source paired original baseline ${expectedBaselineFile} is unreadable `
        + `(${error.code || error.message})`);
    }
    if (baseline.sha256 !== expectedSha256) {
      throw new Error(
        'source paired baseline identity does not match the original kernel');
    }
  }
  const correctnessPath = join(reportDirectory, 'build', 'correctness_report.json');
  let correctness;
  try {
    if (!isWithinCanonical(canonicalReportDirectory, correctnessPath)) {
      throw new Error('correctness report escapes validation workspace');
    }
    correctness = JSON.parse(readFileSync(correctnessPath, 'utf8'));
  } catch (error) {
    throw new Error(
      `source canonical correctness report is unreadable (${error.code || error.message}); `
      + `expected ${correctnessPath} (copy/write after COMMANDMENT correctness; `
      + 'paired_result.json alone is not enough)');
  }
  const status = String(correctness.status || '').toLowerCase();
  if (!new Set(['ok', 'pass', 'passed', 'success']).has(status)) {
    const detail = String(correctness.error || correctness.reason || '').slice(0, 240);
    throw new Error(
      `source canonical correctness report is not passing (${status || 'missing status'}`
      + `${detail ? `: ${detail}` : ''})`);
  }
  return {
    baseline_path: baseline.path,
    baseline_md5: baseline.md5,
    baseline_sha256: baseline.sha256,
    original_baseline_path: expectedBaselineFile || undefined,
    candidate_path: candidate.path,
    candidate_md5: candidate.md5,
    candidate_sha256: candidate.sha256,
    identity_synthesized:
      baseline.identity_synthesized || candidate.identity_synthesized,
    correctness_report_path: canonicalPath(correctnessPath),
    correctness_report_sha256: sha256File(correctnessPath),
    disk_verified: true,
  };
}

/** Match asm-workflow/backend/geak_asm_harness.py::_capture_identity exactly. */
export function captureIdentity(rootPath) {
  const root = resolve(rootPath);
  const digest = createHash('sha256');
  const files = [];
  const walk = (directory) => {
    const entries = readdirSync(directory, { withFileTypes: true });
    const regularFiles = [];
    const directories = [];
    for (const entry of entries) {
      const path = join(directory, entry.name);
      const stat = statSync(path, { bigint: true });
      if (entry.isDirectory()) directories.push({ path, name: entry.name });
      else if (stat.isFile()) regularFiles.push({ path, stat, name: entry.name });
    }
    regularFiles.sort((a, b) => lexical(a.name, b.name));
    files.push(...regularFiles);
    directories.sort((a, b) => lexical(a.name, b.name));
    for (const entry of directories) walk(entry.path);
  };
  walk(root);
  // Sort on path *components*, not the flat string: Python's pathlib compares
  // component-wise, so `module_variables/a.bin` precedes `module_variables.json`
  // ('.'(0x2E) > '\0'). Sorting the joined strings would invert that pair and
  // yield a digest that never matches geak_asm_harness.py::_capture_identity.
  const sortKey = (p) => relative(root, p).split(sep).join('\0');
  files.sort((a, b) => lexical(sortKey(a.path), sortKey(b.path)));
  for (const { path, stat } of files) {
    const rel = relative(root, path);
    if (rel === 'output' || rel.startsWith('output/')) continue;
    digest.update(`${rel}\0${stat.size}\n`);
    const fd = openSync(path, 'r');
    try {
      const chunk = Buffer.alloc(1024 * 1024);
      let position = 0;
      while (position < Number(stat.size)) {
        const count = readSync(fd, chunk, 0, chunk.length, position);
        if (count === 0) break;
        digest.update(chunk.subarray(0, count));
        position += count;
      }
    } finally {
      closeSync(fd);
    }
  }
  return digest.digest('hex');
}

export function verifyFormalArtifacts(artifact, reportPath = '',
                                      expectedPolicySha256 = undefined) {
  const candidateRelative = reportPath && artifact && artifact.candidate_path
    ? relative(dirname(resolve(reportPath)), resolve(artifact.candidate_path))
    : '';
  // One generic message for every way this can fail costs hours: a rebuilt
  // candidate and a capture that moved read identically in the log. Name the
  // artifact that disagreed, and tag the error so the caller can tell a
  // per-worker problem from a capture that drifted under the whole run.
  const fail = (detail, component = '') => {
    const error = new Error(
      `formal report artifact identity does not match workspace files: ${detail}`);
    error.artifactComponent = component;
    throw error;
  };
  if (!artifact) fail('the report carries no artifact block');
  for (const key of ['baseline_path', 'candidate_path', 'capture_path']) {
    if (!artifact[key]) fail(`the artifact block has no ${key}`);
  }
  if (reportPath
      && (candidateRelative === '..' || candidateRelative.startsWith(`..${sep}`))) {
    fail(`candidate ${artifact.candidate_path} lies outside the report directory `
      + `${dirname(resolve(reportPath))}`, 'candidate');
  }
  if (reportPath) {
    try {
      const reportDirectory = canonicalPath(dirname(resolve(reportPath)));
      const candidatePath = canonicalPath(artifact.candidate_path);
      if (!isWithin(reportDirectory, candidatePath)) {
        fail(`candidate ${artifact.candidate_path} canonically escapes the report `
          + `directory ${dirname(resolve(reportPath))}`, 'candidate');
      }
    } catch (error) {
      if (error?.artifactComponent) throw error;
      fail(`candidate ${artifact.candidate_path} is unreadable `
        + `(${error.code || error.message})`, 'candidate');
    }
  }
  const components = [
    ['baseline', artifact.baseline_path, artifact.baseline_sha256,
      () => sha256File(artifact.baseline_path)],
    ['candidate', artifact.candidate_path, artifact.candidate_sha256,
      () => sha256File(artifact.candidate_path)],
    ['capture', artifact.capture_path, artifact.capture_identity_sha256,
      () => captureIdentity(artifact.capture_path)],
  ];
  if (artifact.correctness_reference_path || artifact.correctness_reference_sha256) {
    if (!artifact.correctness_reference_path || !artifact.correctness_reference_sha256) {
      fail('the optional correctness reference identity is incomplete',
        'correctness_reference');
    }
    components.push([
      'correctness_reference',
      artifact.correctness_reference_path,
      artifact.correctness_reference_sha256,
      () => sha256File(artifact.correctness_reference_path),
    ]);
  }
  for (const [name, path, expected, compute] of components) {
    let actual;
    try {
      actual = compute();
    } catch (error) {
      fail(`${name} ${path} is unreadable (${error.code || error.message})`, name);
    }
    if (actual !== expected) {
      fail(`${name} ${path} now hashes to ${actual}, but the report recorded `
        + `${expected}`, name);
    }
  }
  let validationPolicySha256 = '';
  if (expectedPolicySha256 !== undefined) {
    const policyPath = join(artifact.capture_path, 'validation_policy.json');
    validationPolicySha256 = existsSync(policyPath) ? sha256File(policyPath) : '';
    if (validationPolicySha256 !== String(expectedPolicySha256 || '')) {
      throw new Error(
        'formal report validation policy identity does not match capture');
    }
  }
  return {
    ...artifact,
    disk_verified: true,
    ...(expectedPolicySha256 !== undefined
      ? { validation_policy_sha256: validationPolicySha256 } : {}),
  };
}
