// Pure, testable AVO commit-gate logic (no I/O, no runtime globals).
//
// This is the single source of truth for the deterministic commit decision used
// by avo_workflow.js. Kept in its own module so it can be unit-tested with node
// (see tests/commit_gate.test.mjs) independently of the Workflow runtime.
//
// Port of GEAK LineageStore.maybe_commit's gate (paper §3.2 + anti-lazy floor +
// B1 significance margin).

import {
  basename, dirname, join, resolve, sep,
} from 'node:path';

/** Geometric mean of an array of per-case speedups (>0). 0 if none valid. */
export function geomean(speedups) {
  const xs = (speedups || []).map(Number).filter((s) => Number.isFinite(s) && s > 0);
  if (xs.length === 0) return 0;
  return Math.exp(xs.reduce((a, s) => a + Math.log(s), 0) / xs.length);
}

/** Geomean of a per-case array of {speedup}. */
export function geomeanPerCase(perCase) {
  return geomean((perCase || []).map((c) => (c ? c.speedup : NaN)));
}

/**
 * Normalize formal_shape_cases from a report/validation/env allowlist.
 * An allowlist naming no case is ungated (null): Directors fill the field from
 * a JSON template, and an empty list would otherwise discard every case.
 */
export function normalizeFormalShapeCases(raw) {
  if (raw == null || raw === false) return null;
  let cases;
  if (typeof raw === 'string') {
    cases = raw.split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);
  } else if (Array.isArray(raw)) {
    cases = raw.map((s) => String(s).trim().toLowerCase()).filter(Boolean);
  } else {
    throw new Error('formal_shape_cases must be a list or comma-separated string');
  }
  return cases.length ? cases : null;
}

function sameFormalCaseScope(left, right) {
  if (!Array.isArray(left) || !Array.isArray(right) || left.length !== right.length) {
    return false;
  }
  const sortedLeft = left.slice().sort();
  const sortedRight = right.slice().sort();
  return sortedLeft.every((value, index) => value === sortedRight[index]);
}

/**
 * Restrict per_case rows to the formal shape allowlist.
 * Diagnostic cases (e.g. gemm c2) may remain in the raw report but must not
 * enter the commit geomean / CI identity check.
 */
export function filterFormalPerCase(perCase, formalCases) {
  const allowed = normalizeFormalShapeCases(formalCases);
  if (allowed == null) return Array.isArray(perCase) ? perCase.slice() : [];
  const rows = Array.isArray(perCase) ? perCase : [];
  const filtered = rows.filter(
    (item) => item && allowed.includes(String(item.name || '').toLowerCase()));
  if (!filtered.length) {
    throw new Error('formal_shape_cases matched no per_case rows');
  }
  for (const name of allowed) {
    if (!filtered.some(
      (item) => String(item.name || '').toLowerCase() === name)) {
      throw new Error(`formal_shape_cases missing required case ${name}`);
    }
  }
  return filtered;
}

/** Normalize Director structured output into the commit-gate contract. */
export function normalizeDirectorValidation(validation) {
  if (!validation) return null;
  const correctness = String(validation.correctness || '').toLowerCase();
  const statuses = [validation.formal_status, validation.validation_status]
    .map((value) => String(value || '').toLowerCase())
    // Non-ASM repeated validation has no formal protocol. Its Director report
    // correctly emits formal_status=not_applicable, which is neutral rather
    // than a conflicting failure status. ASM still fails closed later because
    // requireFormalEvidence checks the preserved formal_status and protocol.
    .filter((status) => status && status !== 'not_applicable');
  const statusesAccepted = statuses.length > 0
    && statuses.every((status) => status === 'accepted');
  const speedup = Number(validation.director_verified_speedup_geomean);
  return {
    status: correctness === 'pass' && statusesAccepted ? 'ok' : 'failed',
    correctness: correctness === 'pass' ? 'pass' : 'fail',
    verified_geomean: speedup,
    verified_arithmetic: Number(
      validation.director_verified_speedup_arithmetic || speedup),
    per_case: validation.per_case || [],
    cv: Number(validation.cv),
    protocol: validation.protocol || '',
    formal_status: validation.formal_status || validation.validation_status || '',
    infrastructure_status: validation.infrastructure_status || '',
    screening_only: validation.screening_only === true,
    ci_lower: Number(validation.ci_lower),
    ci_upper: Number(validation.ci_upper),
    positive_block_fraction: Number(validation.positive_block_fraction),
    calibrated_margin: Number(validation.calibrated_margin),
    aa_calibration_passed: validation.aa_calibration_passed === true,
    bimodal: validation.bimodal === true,
    benchmark_report: validation.benchmark_report || '',
    notes: validation.notes || '',
    director_validation_status: validation.validation_status || 'unknown',
  };
}

/**
 * Final verdict when nothing was promoted: the empty final patch is the
 * original itself, so a formal session would only pair the kernel with itself.
 */
export function noCandidateFinalValidation(kernelName = '') {
  return {
    kernel_name: kernelName,
    validation_status: 'no_significant_gain',
    correctness: 'pass',
    formal_status: 'not_run',
    infrastructure_status: 'healthy',
    empty_patch: true,
    candidate_identical_to_baseline: true,
    benchmark_report: '',
    director_verified_speedup_geomean: 1.0,
    director_verified_speedup_arithmetic: 1.0,
    applied_to_original: 'false',
    notes: 'no promoted candidate; formal benchmark not run',
  };
}

export function normalizeMissingFormalReport(
  validation, reportPath = '', noCandidate = false,
) {
  const status = String(validation?.validation_status || '').toLowerCase();
  if (status === 'infrastructure_unhealthy') {
    return {
      ...validation,
      validation_status: 'infrastructure_unhealthy',
      formal_status: 'infrastructure_unhealthy',
      infrastructure_status: 'infrastructure_unhealthy',
      benchmark_report: '',
      notes: [
        validation?.notes || '',
        `formal infrastructure failure: missing report ${reportPath}`,
      ].filter(Boolean).join('\n'),
    };
  }
  if (noCandidate && status === 'no_significant_gain'
      && String(validation?.correctness || '').toLowerCase() === 'pass') {
    return {
      ...validation,
      validation_status: 'no_significant_gain',
      formal_status: 'not_run',
      infrastructure_status: 'healthy',
      benchmark_report: '',
      aa_calibration_passed: null,
      bimodal: false,
      notes: [
        validation?.notes || '',
        `formal benchmark skipped: no promoted candidate (${reportPath})`,
      ].filter(Boolean).join('\n'),
    };
  }
  return null;
}

/**
 * Resolve the on-disk formal paired report for Director ingest.
 *
 * Directors sometimes write under `director_precommit/<label>/` (PRE_DIR) while
 * the orchestrator historically only looked at
 * `validation_workspace[_<label>]/`. Prefer an in-eval
 * `validation.benchmark_report` when present, then the canonical workspace
 * path, then the PRE_DIR fallback. Paths outside `evalDir` are ignored.
 *
 * `existsSync` is injected so unit tests stay filesystem-free.
 *
 * @returns {{
 *   reportPath: string|null,
 *   preferredPath: string,
 *   source: string|null,
 *   candidates: Array<{path: string, reason: string}>,
 * }}
 */
export function resolveFormalDirectorReportPath({
  evalDir,
  label = '',
  sourcePaired = false,
  validation = null,
  existsSync,
  realpathSync = null,
}) {
  if (typeof existsSync !== 'function') {
    throw new Error('resolveFormalDirectorReportPath requires existsSync');
  }
  const reportName = sourcePaired
    ? 'paired_result.json'
    : 'realcap_paired_result.json';
  const suffix = label ? `_${label}` : '';
  const root = resolve(String(evalDir || ''));
  const candidates = [];

  const pushUnique = (rawPath, reason) => {
    if (!rawPath) return;
    const abs = resolve(String(rawPath));
    if (candidates.some((entry) => entry.path === abs)) return;
    candidates.push({ path: abs, reason });
  };

  const declared = String(validation?.benchmark_report || '').trim();
  if (declared) {
    pushUnique(declared, 'validation.benchmark_report');
  }
  pushUnique(
    join(root, `validation_workspace${suffix}`, reportName),
    'canonical_validation_workspace',
  );
  if (label) {
    pushUnique(
      join(root, 'director_precommit', label, reportName),
      'director_precommit_label',
    );
  }

  const underEval = (absPath) => {
    if (!(absPath === root || absPath.startsWith(`${root}${sep}`))) return false;
    if (typeof realpathSync !== 'function') return true;
    try {
      const canonicalRoot = realpathSync(root);
      const canonicalPath = realpathSync(absPath);
      return canonicalPath === canonicalRoot
        || canonicalPath.startsWith(`${canonicalRoot}${sep}`);
    } catch {
      return false;
    }
  };

  for (const candidate of candidates) {
    if (!underEval(candidate.path)) continue;
    if (basename(candidate.path) !== reportName) continue;
    if (sourcePaired) {
      const reportDirectory = dirname(candidate.path);
      const knownSourceLayout = /^validation_workspace(?:_.*)?$/.test(
        basename(reportDirectory))
        || basename(dirname(reportDirectory)) === 'director_precommit';
      if (!knownSourceLayout) continue;
    }
    if (existsSync(candidate.path)) {
      return {
        reportPath: candidate.path,
        preferredPath: join(root, `validation_workspace${suffix}`, reportName),
        source: candidate.reason,
        candidates,
      };
    }
  }

  return {
    reportPath: null,
    preferredPath: join(root, `validation_workspace${suffix}`, reportName),
    source: null,
    candidates,
  };
}

/**
 * Poll until a formal Director report appears on disk (or until timeout).
 *
 * Directors often background `*_formal_retest.sh` and return before writing
 * JSON; the orchestrator must wait for the harness artifact rather than
 * failing closed with ENOENT the instant the LLM message ends.
 */
export async function waitForFormalDirectorReportPath(options = {}) {
  const {
    timeoutMs = 120_000,
    pollMs = 1000,
    sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); }),
    now = Date.now,
  } = options;
  const started = now();
  let resolved = resolveFormalDirectorReportPath(options);
  if (resolved.reportPath) return { ...resolved, waitedMs: 0 };
  const deadline = started + Math.max(0, Number(timeoutMs) || 0);
  while (now() < deadline) {
    const slice = Math.max(50, Math.min(pollMs, deadline - now()));
    if (slice <= 0) break;
    await sleep(slice);
    resolved = resolveFormalDirectorReportPath(options);
    if (resolved.reportPath) {
      return { ...resolved, waitedMs: now() - started };
    }
  }
  return { ...resolved, waitedMs: now() - started };
}

/** Retry only transient publication races, never semantic/provenance rejects. */
export function isRetryableFormalArtifactError(error) {
  const text = String(error?.message || error || '');
  if (!/ENOENT/i.test(text)) return false;
  return /paired_result\.json|source canonical correctness report|source paired (?:baseline|candidate)|formal report artifact identity.*unreadable/i
    .test(text);
}

export function formalPrecommitEnabled(asmMode, requested) {
  return !!asmMode || !!requested;
}

/** Build gate input from the authoritative harness report, never LLM-transcribed numbers. */
export function authoritativeFormalValidation(validation, report, reportPath = '',
                                              expectedSessionId = '') {
  // LLM validation may be null when the Director backgrounded the formal
  // harness and returned prose; the on-disk report is still authoritative.
  if (!report || Number(report.schema_version) !== 2) {
    throw new Error('missing or unsupported formal benchmark report');
  }
  validation = (validation && typeof validation === 'object') ? validation : {};
  const protocol = String(report.protocol || '').toLowerCase().replace(/-/g, '_');
  const formalStatus = String(report.status || '').toLowerCase();
  const allowedStatus = new Set(['accepted', 'no_significant_gain', 'unstable']);
  const correctnessEvidence = report.correctness || {};
  const correctness = String(correctnessEvidence.status || '').toLowerCase();
  const health = String(report.health && report.health.status || '').toLowerCase();
  const stats = report.statistics || {};
  const blocks = Array.isArray(report.blocks) ? report.blocks : [];
  const aaBlocks = Array.isArray(report.aa_blocks) ? report.aa_blocks : [];
  const blockHealth = Array.isArray(report.block_health) ? report.block_health : [];
  const measurementContract = report.measurement_contract || {};
  const healthScope = String(measurementContract.health_scope || '')
    .toLowerCase().replace(/_/g, ' ');
  const phaseHealth = healthScope === 'phase boundaries';
  const perBlockHealth = healthScope === 'per block';
  const perBatchHealth = healthScope === 'per batch';
  const batchSize = Math.max(1, Number.parseInt(
    measurementContract.measurement_batch_size || 1, 10));
  const timingScope = String(measurementContract.timing_scope || '');
  const backendProtocol = String(measurementContract.backend_protocol || '');
  const performanceBackend = String(measurementContract.performance_backend || '');
  const device = report.device || {};
  const hashes = report.artifact || {};
  const hashValues = [
    hashes.baseline_sha256, hashes.candidate_sha256, hashes.capture_identity_sha256,
  ];
  if (protocol !== 'paired_abba' || !allowedStatus.has(formalStatus)) {
    throw new Error('invalid formal protocol/status');
  }
  if (!expectedSessionId || String(report.session_id || '') !== String(expectedSessionId)) {
    throw new Error('formal report session identity mismatch');
  }
  if (correctness !== 'pass' || health !== 'healthy') {
    throw new Error('formal correctness/health evidence is not healthy');
  }
  if (!device.physical_gpu_uuid || !device.physical_gpu_bdf) {
    throw new Error('formal report device identity is incomplete');
  }
  if (backendProtocol !== 'hip_abi_persistent_reciprocal_role_swap'
      || (!perBlockHealth && !perBatchHealth)
      || timingScope !== 'hip_event_launch_to_complete'
      || performanceBackend !== 'generated-persistent') {
    throw new Error('formal report persistent backend contract is invalid');
  }
  if (stats.contaminated === true) {
    throw new Error('formal report contains contaminated timing evidence');
  }
  if (Number(report.transient_failures || 0) !== 0) {
    throw new Error('formal report contains transient failures');
  }
  if (phaseHealth) {
    throw new Error('formal report phase-boundary health is insufficient');
  }
  const requiredHealth = perBatchHealth
    ? Math.ceil(blocks.length / batchSize) + Math.ceil(aaBlocks.length / batchSize)
    : blocks.length + aaBlocks.length;
  if (blocks.length < 5 || aaBlocks.length < 3
      || blockHealth.length < requiredHealth) {
    throw new Error('formal report has insufficient blocks/health evidence');
  }
  if (perBlockHealth) {
    const phaseCount = (phase) => blockHealth.filter(
      (item) => String(item && item.phase || '') === phase).length;
    if (phaseCount('aa_slot_calibration') < aaBlocks.length
        || phaseCount('ab_reciprocal') < blocks.length) {
      throw new Error('formal report missing per-block health evidence');
    }
  }
  if (perBatchHealth) {
    const phaseCount = (phase) => blockHealth.filter(
      (item) => String(item && item.phase || '') === phase).length;
    if (phaseCount('aa_slot_calibration') < Math.ceil(aaBlocks.length / batchSize)
        || phaseCount('ab_reciprocal') < Math.ceil(blocks.length / batchSize)) {
      throw new Error('formal report missing per-batch health evidence');
    }
  }
  if (!blockHealth.every((item) => item && item.before && item.after
      && item.before.formal_checks && item.after.formal_checks)) {
    throw new Error('formal report block health snapshots are incomplete');
  }
  if (!hashValues.every((value) => /^[0-9a-f]{64}$/i.test(String(value || '')))) {
    throw new Error('formal report artifact identity is incomplete');
  }
  if (hashes.disk_verified !== true) {
    throw new Error('formal report artifact identity was not verified on disk');
  }
  if (correctnessEvidence.backend !== 'generated-persistent'
      || correctnessEvidence.method
        !== 'private_capture_view_baseline_candidate'
      || Number(correctnessEvidence.regions_total) <= 0
      || Number(correctnessEvidence.regions_equivalent)
        !== Number(correctnessEvidence.regions_total)
      || correctnessEvidence.capture_identity_sha256
        !== hashes.capture_identity_sha256
      || !/^[0-9a-f]{64}$/i.test(
        String(correctnessEvidence.reference_output_sha256 || ''))
      || !/^[0-9a-f]{64}$/i.test(
        String(correctnessEvidence.candidate_output_sha256 || ''))
      || (correctnessEvidence.validation_policy_sha256
        && !/^[0-9a-f]{64}$/i.test(
          String(correctnessEvidence.validation_policy_sha256)))
      || String(correctnessEvidence.validation_policy_sha256 || '')
        !== String(hashes.validation_policy_sha256 || '')
      || measurementContract.correctness_backend !== 'generated-persistent'
      || measurementContract.correctness_method
        !== 'private_capture_view_baseline_candidate') {
    throw new Error('formal correctness backend/evidence contract is invalid');
  }
  const finite = (value) => Number.isFinite(Number(value));
  if (!finite(stats.speedup_estimate)
      || !Array.isArray(stats.speedup_ci95) || stats.speedup_ci95.length !== 2
      || !stats.speedup_ci95.every(finite)
      || !finite(stats.speedup_cv) || !finite(stats.positive_block_fraction)
      || !finite(stats.calibrated_margin)
      || !finite(stats.baseline_us_median) || !finite(stats.candidate_us_median)
      || typeof stats.aa_calibration_passed !== 'boolean'
      || typeof stats.bimodal !== 'boolean') {
    throw new Error('formal report statistics are incomplete');
  }
  return {
    ...validation,
    validation_status: formalStatus,
    formal_status: formalStatus,
    correctness,
    director_verified_speedup_geomean: Number(stats.speedup_estimate),
    director_verified_speedup_arithmetic: Number(stats.speedup_estimate),
    per_case: [{
      name: validation.per_case && validation.per_case[0]
        ? validation.per_case[0].name : 'realcap_capture',
      baseline_ms: Number(stats.baseline_us_median) / 1000.0,
      optimized_ms: Number(stats.candidate_us_median) / 1000.0,
      speedup: Number(stats.speedup_estimate),
    }],
    cv: Number(stats.speedup_cv),
    protocol,
    infrastructure_status: health,
    screening_only: false,
    ci_lower: Number(stats.speedup_ci95[0]),
    ci_upper: Number(stats.speedup_ci95[1]),
    positive_block_fraction: Number(stats.positive_block_fraction),
    calibrated_margin: Number(stats.calibrated_margin),
    aa_calibration_passed: stats.aa_calibration_passed,
    bimodal: stats.bimodal,
    benchmark_report: reportPath,
    artifact: hashes,
    device: report.device || {},
  };
}

/**
 * Normalize Source paired-ABBA reports into the canonical commit-gate shape.
 *
 * Director-written harnesses historically emitted aliases such as
 * `session_id` / `grant_count` / `stable_regime` / top-level `ci_low` instead of
 * the strict fields expected by authoritativeSourcePairedValidation. Accept both
 * so an accepted formal precommit is not dropped solely for field naming.
 */
export function normalizeSourcePairedReport(report) {
  if (!report || typeof report !== 'object') return report;
  const out = { ...report };

  if (!out.formal_session_id && out.session_id) {
    out.formal_session_id = out.session_id;
  }

  if (!out.regime || typeof out.regime !== 'object') {
    if (typeof out.stable_regime === 'boolean') {
      out.regime = { stable: out.stable_regime };
    } else if (out.stable_regime != null) {
      out.regime = {
        stable: String(out.stable_regime).toLowerCase() === 'true',
      };
    }
  }

  const perCase = Array.isArray(out.per_case) ? out.per_case : [];
  const blockGeomeans = Array.isArray(out.block_geomean_ratios)
    ? out.block_geomean_ratios.map(Number).filter((x) => Number.isFinite(x) && x > 0)
    : [];
  const pairGeomeans = Array.isArray(out.pair_geomeans)
    ? out.pair_geomeans.map(Number).filter((x) => Number.isFinite(x) && x > 0)
    : [];

  let pairs = Array.isArray(out.pairs) ? out.pairs.slice() : [];
  if (!pairs.length) {
    // Prefer explicit block-level geomeans (matches how Director harnesses
    // compute CI/CV). Fall back to flattened per-case block ratios, then
    // pair_geomeans.
    let ratios = blockGeomeans;
    if (!ratios.length) {
      const flat = [];
      for (const item of perCase) {
        const blocks = Array.isArray(item?.block_ratios) ? item.block_ratios : [];
        for (const ratio of blocks) {
          const value = Number(ratio);
          if (Number.isFinite(value) && value > 0) flat.push(value);
        }
      }
      ratios = flat;
    }
    if (!ratios.length) ratios = pairGeomeans;
    pairs = ratios.map((geomeanValue) => ({ ratio: { geomean: geomeanValue } }));
    out.pairs = pairs;
  }

  const totalPairs = Number.isFinite(Number(out.total_pairs))
    ? Number(out.total_pairs)
    : (Number.isFinite(Number(out.pair_count)) && Number(out.pair_count) === pairs.length
      ? Number(out.pair_count)
      : pairs.length);
  out.total_pairs = totalPairs;

  let grants = Number(out.grants);
  if (!Number.isInteger(grants) || grants <= 0) {
    grants = Number(out.grant_count);
  }
  if (!Number.isInteger(grants) || grants <= 0) {
    grants = Number(out.paired_blocks);
  }
  if (!Number.isInteger(grants) || grants <= 0) {
    grants = totalPairs;
  }
  out.grants = grants;

  let pairsPerGrant = Number(out.pairs_per_grant);
  if (!Number.isInteger(pairsPerGrant) || pairsPerGrant <= 0) {
    pairsPerGrant = grants > 0 && totalPairs % grants === 0
      ? totalPairs / grants
      : 1;
  }
  out.pairs_per_grant = pairsPerGrant;

  // Prefer recomputed per-case geomean so authoritative checks stay consistent
  // with geomeanPerCase(per_case). Fall back to harness-reported primaries.
  const recomputedPrimary = geomeanPerCase(perCase);
  const primary = Number.isFinite(recomputedPrimary) && recomputedPrimary > 0
    ? recomputedPrimary
    : (Number.isFinite(Number(out.primary_geomean))
      ? Number(out.primary_geomean)
      : Number(out.director_verified_speedup_geomean));
  out.primary_geomean = primary;

  const existingStats = (out.stats && typeof out.stats === 'object')
    ? out.stats
    : {};
  const existingGeomean = (existingStats.geomean
    && typeof existingStats.geomean === 'object')
    ? existingStats.geomean
    : {};
  const positiveFromPairs = pairs.reduce((count, item) => (
    Number(item?.ratio?.geomean) > 1 ? count + 1 : count
  ), 0);
  const positiveFraction = Number(out.positive_block_fraction);
  const positive = Number.isInteger(Number(existingGeomean.pairs_favoring_candidate))
    ? Number(existingGeomean.pairs_favoring_candidate)
    : (Number.isFinite(positiveFraction) && totalPairs > 0
      ? Math.round(positiveFraction * totalPairs)
      : positiveFromPairs);
  out.stats = {
    ...existingStats,
    geomean: {
      ci_low: existingGeomean.ci_low != null ? existingGeomean.ci_low : out.ci_low,
      ci_high: existingGeomean.ci_high != null ? existingGeomean.ci_high : out.ci_high,
      cv: existingGeomean.cv != null ? existingGeomean.cv : out.cv,
      n: existingGeomean.n != null ? existingGeomean.n : totalPairs,
      pairs_favoring_candidate: positive,
    },
  };

  // A Director Source paired report is formal evidence only when the report
  // itself says so. Normalize legacy v1 reports that predate evidence_scope /
  // screening_only but already carry a formal terminal status. This keeps the
  // commit decision independent of the agent's final chat message.
  // Director harnesses label a CI that misses the margin "rejected"; correctness
  // and health are gated separately, so this is the no_significant_gain verdict.
  for (const key of ['formal_status', 'validation_status']) {
    if (String(out[key] || '').toLowerCase() === 'rejected') {
      out[key] = 'no_significant_gain';
    }
  }
  const formalStatus = String(
    out.formal_status || out.validation_status || '').toLowerCase();
  if (!out.validation_status && formalStatus) {
    out.validation_status = formalStatus;
  }
  if (out.screening_only == null
      && out.schema === 'director_source_paired_v1'
      && String(out.protocol || '').toLowerCase().replace(/-/g, '_')
        === 'paired_abba'
      && ['accepted', 'no_significant_gain', 'unstable'].includes(formalStatus)) {
    out.screening_only = false;
  }
  if (!out.evidence_scope && out.screening_only === false) {
    out.evidence_scope = 'formal';
  }

  return out;
}

/** Build authoritative Source commit evidence from its paired-ABBA report. */
export function authoritativeSourcePairedValidation(
  validation, report, reportPath = '', expectedSessionId = '', artifact = {},
) {
  if (!report || report.schema !== 'director_source_paired_v1') {
    throw new Error('missing or unsupported source paired benchmark report');
  }
  validation = (validation && typeof validation === 'object') ? validation : {};
  report = normalizeSourcePairedReport(report);
  const protocol = String(report.protocol || '').toLowerCase().replace(/-/g, '_');
  if (protocol !== 'paired_abba') {
    throw new Error('invalid source paired protocol');
  }
  if (!expectedSessionId
      || String(report.formal_session_id || '') !== String(expectedSessionId)) {
    throw new Error('source paired report session identity mismatch');
  }
  if (validation.benchmark_report
      && String(validation.benchmark_report) !== String(reportPath)) {
    throw new Error('source paired report path identity mismatch');
  }
  if (report.baseline_is_true_original !== true
      || artifact.disk_verified !== true
      || !String(artifact.original_baseline_path || '').trim()) {
    throw new Error('source paired artifact identity is not authoritative');
  }
  const grants = Number(report.grants);
  const pairsPerGrant = Number(report.pairs_per_grant);
  const totalPairs = Number(report.total_pairs);
  const pairs = Array.isArray(report.pairs) ? report.pairs : [];
  // Require at least two independent paired samples. pairs_per_grant may be 1
  // when each grant/block contributes a single cross-case geomean ratio
  // (common Director harness shape).
  if (!Number.isInteger(grants) || grants < 2
      || !Number.isInteger(pairsPerGrant) || pairsPerGrant < 1
      || totalPairs !== grants * pairsPerGrant
      || pairs.length !== totalPairs
      || totalPairs < 2) {
    throw new Error('source paired report has insufficient paired samples');
  }
  if (report.regime?.stable !== true) {
    throw new Error('source paired report has unstable device regime');
  }
  const finitePositive = (value) => Number.isFinite(Number(value))
    && Number(value) > 0;
  const allPerCase = Array.isArray(report.per_case) ? report.per_case : [];
  if (!allPerCase.length || !allPerCase.every((item) => item
      && item.name && finitePositive(item.baseline_ms)
      && finitePositive(item.optimized_ms) && finitePositive(item.speedup))) {
    throw new Error('source paired report has incomplete per-case statistics');
  }
  if (!pairs.every((item) => finitePositive(item?.ratio?.geomean))) {
    throw new Error('source paired report has incomplete pair statistics');
  }
  // Shape-gated formal: the report and Director may independently declare the
  // allowlist, but two declarations must identify the same exact case set.
  const reportFormalCases = normalizeFormalShapeCases(report.formal_shape_cases);
  const validationFormalCases = normalizeFormalShapeCases(validation.formal_shape_cases);
  if (reportFormalCases != null && validationFormalCases != null
      && !sameFormalCaseScope(reportFormalCases, validationFormalCases)) {
    throw new Error('report and Director formal_shape_cases do not match');
  }
  const formalCases = reportFormalCases != null
    ? reportFormalCases : validationFormalCases;
  const perCase = filterFormalPerCase(allPerCase, formalCases);
  // An allowlist naming every reported case does not narrow anything, so the
  // whole-report aggregate is already correctly scoped.
  const narrowsScope = formalCases != null && !sameFormalCaseScope(
    allPerCase.map((item) => String(item.name).trim().toLowerCase()), formalCases);
  let evidencePairs = pairs;
  let stats = report.stats?.geomean || {};
  if (narrowsScope) {
    // Filtering per_case cannot scope block-derived CI/CV/positive fraction.
    // Require an independently computed aggregate and pair stream whose stated
    // case scope exactly matches the configured allowlist.
    const formalStats = report.formal_stats;
    const formalPairEvidence = report.formal_pairs;
    const formalPairs = formalPairEvidence?.pairs;
    if (!formalStats || typeof formalStats !== 'object'
        || !formalPairEvidence || typeof formalPairEvidence !== 'object'
        || !Array.isArray(formalPairs)) {
      throw new Error('shape-gated formal report lacks scoped formal_stats/formal_pairs');
    }
    const statsScopeCases = normalizeFormalShapeCases(formalStats.scope_cases);
    const pairsScopeCases = normalizeFormalShapeCases(formalPairEvidence.scope_cases);
    if (!sameFormalCaseScope(statsScopeCases, formalCases)
        || !sameFormalCaseScope(pairsScopeCases, formalCases)) {
      throw new Error('scoped evidence cases do not match formal_shape_cases');
    }
    if (formalPairs.length < 2
        || !formalPairs.every((item) => finitePositive(item?.ratio?.geomean))) {
      throw new Error('shape-gated formal report has invalid scoped formal_pairs');
    }
    evidencePairs = formalPairs;
    stats = formalStats;
  }
  const primary = geomeanPerCase(perCase);
  const reportedPrimary = Number(
    narrowsScope ? stats.primary_geomean : report.primary_geomean);
  const ciLower = Number(stats.ci_low);
  const ciUpper = Number(stats.ci_high);
  const cv = Number(stats.cv);
  const n = Number(stats.n);
  const positive = Number(stats.pairs_favoring_candidate);
  const observedPositive = evidencePairs.filter(
    (item) => Number(item?.ratio?.geomean) > 1).length;
  // Allow Director harnesses that report primary as the block-geomean mean
  // (may differ slightly from geomean(per_case)). Prefer per-case geomean as
  // the authoritative commit speedup; require reported primary to be finite
  // and within a small relative band of the recomputed value.
  const primaryTol = 1e-3 * Math.max(1, primary);
  const primaryMatchesReport = finitePositive(reportedPrimary)
    && Math.abs(primary - reportedPrimary) <= primaryTol;
  if (!finitePositive(primary)
      || !primaryMatchesReport
      || !finitePositive(ciLower) || !finitePositive(ciUpper)
      || ciLower > ciUpper || !Number.isFinite(cv) || cv < 0
      || n !== evidencePairs.length || !Number.isInteger(positive)
      || positive < 0 || positive > evidencePairs.length
      || (narrowsScope && positive !== observedPositive)) {
    throw new Error('source paired report aggregate statistics are inconsistent');
  }
  // verifySourcePairedArtifacts only returns disk_verified after parsing a
  // canonical passing correctness report. Do not let an abbreviated or stale
  // LLM response override that stronger on-disk evidence.
  const correctness = artifact.disk_verified === true
    ? 'pass' : String(validation.correctness || '').toLowerCase();
  const validationStatus = String(
    report.validation_status
      || report.formal_status
      || validation.validation_status
      || '').toLowerCase();
  const formalStatus = String(
    report.formal_status
      || validation.formal_status
      || validationStatus).toLowerCase();
  const allowedStatus = new Set([
    'accepted', 'no_significant_gain', 'unstable',
  ]);
  const infrastructure = String(
    report.infrastructure_status
      || report.infra_status
      || validation.infrastructure_status
      || validation.infra_status
      || '').toLowerCase();
  const screeningOnly = report.screening_only;
  if (correctness !== 'pass' || !allowedStatus.has(validationStatus)
      || !allowedStatus.has(formalStatus) || infrastructure !== 'healthy'
      || screeningOnly !== false) {
    throw new Error('source paired correctness/health evidence is not acceptable');
  }
  const calibratedMargin = Number(
    report.calibrated_margin != null
      ? report.calibrated_margin
      : validation.calibrated_margin);
  const aaCalibrationPassed = report.aa_calibration_passed != null
    ? report.aa_calibration_passed === true
    : validation.aa_calibration_passed === true;
  const bimodal = report.bimodal != null
    ? report.bimodal === true
    : validation.bimodal === true;
  if (!Number.isFinite(calibratedMargin) || calibratedMargin <= 0
      || typeof aaCalibrationPassed !== 'boolean'
      || typeof bimodal !== 'boolean') {
    throw new Error('source paired calibration evidence is incomplete');
  }
  return {
    ...validation,
    validation_status: validationStatus,
    formal_status: formalStatus,
    correctness: 'pass',
    director_verified_speedup_geomean: primary,
    director_verified_speedup_arithmetic:
      perCase.reduce((sum, item) => sum + Number(item.speedup), 0) / perCase.length,
    per_case: perCase,
    diagnostic_per_case: formalCases != null ? allPerCase : undefined,
    formal_shape_cases: formalCases,
    cv,
    protocol,
    infrastructure_status: 'healthy',
    screening_only: false,
    ci_lower: ciLower,
    ci_upper: ciUpper,
    positive_block_fraction: positive / evidencePairs.length,
    calibrated_margin: calibratedMargin,
    aa_calibration_passed: aaCalibrationPassed,
    bimodal,
    benchmark_report: reportPath,
    artifact,
  };
}

/** A formal report that exists but fails a deterministic contract check. */
export const FORMAL_EVIDENCE_REJECTED = 'formal_evidence_rejected';

/** Commit/final gate thresholds derived from run arguments. */
export function gateOptionsFromArgs(args = {}, asmMode = false) {
  const num = (key, fallback) => parseFloat(args[key] != null ? args[key] : fallback);
  return {
    epsilon: num('commit_epsilon', 0.001),
    // Source/IR floor exact ties and no-op patches; genuine ASM instruction-level
    // wins may be sub-0.2% under realcap.
    minCommitSpeedup: num('min_commit_speedup', asmMode ? 1.0 : 1.002),
    significanceMargin: num('commit_significance_margin', 0.002),
    // Source/IR relax the noise multiplier so stable 0.5-1% wins can commit after
    // robust re-measurement; realcap already reports true replay COV for ASM.
    noiseK: num('commit_noise_k', asmMode ? 0.85 : 0.2),
    requireCvForMicroGain: true,
    microGainCeiling: num('micro_gain_ceiling', 1.02),
    finalReproductionTolerance: num('final_reproduction_tolerance', 0.03),
  };
}

export function classifyFinalValidation(validation, asmMode, opts = {},
                                        expectedSpeedup = 1.0) {
  if (String(validation?.validation_status || '').toLowerCase()
      === FORMAL_EVIDENCE_REJECTED) {
    return { accepted: false, status: FORMAL_EVIDENCE_REJECTED, verify: null };
  }
  const ver = normalizeDirectorValidation(validation);
  let accepted = !!ver && (asmMode
    ? passesCommitGate(ver, 1.0, { ...opts, requireFormalEvidence: true })
    : ver.status === 'ok');
  if (accepted && Number(expectedSpeedup) > 1.0) {
    const tolerance = Number(opts.finalReproductionTolerance != null
      ? opts.finalReproductionTolerance : 0.03);
    const requiredUpper = Number(expectedSpeedup) * (1.0 - Math.max(0, tolerance));
    // Formal evidence may use the upper confidence bound; repeated/source
    // validation has no CI and must reproduce with its measured geomean.
    const reproduced = asmMode ? ver.ci_upper : ver.verified_geomean;
    if (!Number.isFinite(reproduced) || reproduced < requiredUpper) {
      return { accepted: false, status: 'reproduction_mismatch', verify: ver };
    }
  }
  if (accepted) return { accepted: true, status: 'accepted', verify: ver };
  // Empty / no-op candidates cannot be accepted. Prefer a clean
  // no_significant_gain over infrastructure_unhealthy when the deliverable is
  // byte-identical to baseline — a formal re-bench OOM is irrelevant because
  // there is nothing to promote.
  const emptyPatch = !!(validation && (
    validation.empty_patch === true
    || String(validation.empty_patch || '').toLowerCase() === 'true'
    || validation.candidate_identical_to_baseline === true
    || String(validation.candidate_identical_to_baseline || '')
      .toLowerCase() === 'true'
  ));
  const correctness = String(
    validation && validation.correctness || '').toLowerCase();
  if (emptyPatch && (!correctness || ['pass', 'passed', 'ok'].includes(correctness))) {
    return { accepted: false, status: 'no_significant_gain', verify: ver };
  }
  const infra = String(validation && validation.infrastructure_status || '').toLowerCase();
  const formal = String(validation && validation.formal_status || '').toLowerCase();
  const status = infra && infra !== 'healthy'
    ? 'infrastructure_unhealthy'
    : (formal === 'unstable'
      || (validation && (validation.bimodal === true
        || validation.aa_calibration_passed === false))
      ? 'unstable' : 'no_significant_gain');
  return { accepted: false, status, verify: ver };
}

/**
 * Decide whether a verified candidate should be committed to the lineage.
 *
 * The significance margin is **variance-aware** (C1): if the verifier reports the
 * candidate's measured noise level `ver.cv` (coefficient of variation of the repeated
 * latencies), the required improvement scales with it — `max(significanceMargin,
 * noiseK * cv)`. This stops a within-noise "win" from committing and seeding a false
 * best that the whole rest of the lineage then branches from. With no `cv` reported
 * the behavior is exactly the old fixed-margin gate (backward compatible).
 *
 * Under `requireFormalEvidence` the candidate is judged on its CI lower bound, which
 * already discounts sampling noise, so the cv band is dropped in favour of the
 * A/A-calibrated `ver.calibrated_margin` when the paired run measured one. Stacking
 * both would charge the same noise twice and reject real sub-1.35*cv wins.
 *
 * @param {object} ver        verify result: {status, correctness, verified_geomean, cv?}
 * @param {number} cumulative current best verified geomean speedup vs the TRUE baseline
 * @param {object} opts       {epsilon, minCommitSpeedup, significanceMargin, noiseK}
 * @returns {boolean}
 */
export function passesCommitGate(ver, cumulative, opts = {}) {
  const epsilon = opts.epsilon != null ? opts.epsilon : 0.001;
  const minCommitSpeedup = opts.minCommitSpeedup != null ? opts.minCommitSpeedup : 1.0;
  const significanceMargin = opts.significanceMargin != null ? opts.significanceMargin : 0.01;
  const noiseK = opts.noiseK != null ? opts.noiseK : 1.0;        // measured-noise multiplier

  if (!ver || ver.status === 'failed') return false;
  if (String(ver.correctness || '').toLowerCase() !== 'pass') return false;
  if (opts.requireFormalEvidence) {
    const protocol = String(ver.protocol || '').toLowerCase().replace(/-/g, '_');
    const infra = String(ver.infrastructure_status || ver.infra_status || '').toLowerCase();
    const formalStatus = String(ver.formal_status || ver.validation_status || '').toLowerCase();
    const screeningOnly = ver.screening_only === true || ver.screening_only === 1
      || String(ver.screening_only || '').toLowerCase() === 'true';
    const positiveFraction = Number(ver.positive_block_fraction);
    const ciLower = Number(ver.ci_lower);
    if (protocol !== 'paired_abba' || screeningOnly) return false;
    if (infra !== 'healthy') return false;
    if (formalStatus !== 'accepted') return false;
    if (ver.aa_calibration_passed !== true) return false;
    if (ver.bimodal === true || String(ver.bimodal || '').toLowerCase() === 'true') return false;
    if (!Number.isFinite(positiveFraction) || positiveFraction < 0.8) return false;
    if (!Number.isFinite(ciLower) || ciLower <= 0) return false;
  }
  const cand = Number(ver.verified_geomean);
  if (!(cand > 0)) return false;
  if (cand <= minCommitSpeedup) return false;                    // anti-lazy floor
  const base = Number.isFinite(cumulative) && cumulative > 0 ? cumulative : 1.0;
  const cv = Number(ver.cv != null ? ver.cv : ver.variance_cv);  // measured noise (optional)
  const hasCv = Number.isFinite(cv) && cv >= 0;
  const requireCvForMicroGain = !!opts.requireCvForMicroGain;
  const microGainCeiling = opts.microGainCeiling != null ? Number(opts.microGainCeiling) : 1.02;
  if (requireCvForMicroGain && !hasCv && cand < base * microGainCeiling) {
    return false;                                                 // no COV => no micro-gain commit
  }
  const calibratedMargin = Number(ver.calibrated_margin);
  const hasCalibratedMargin = Number.isFinite(calibratedMargin) && calibratedMargin > 0;
  // Formal evidence is judged on the CI lower bound below, which already discounts
  // sampling noise. Widening the margin by noiseK*cv on top of that charges the same
  // noise twice (effective bar ~1.35*cv), so the A/A-calibrated rig-bias floor — an
  // empirical measurement of the same quantity — replaces the cv band whenever the
  // paired run produced one. Without a calibrated floor we fail closed to cv.
  const cvBandApplies = hasCv && cv > 0
    && !(opts.requireFormalEvidence && hasCalibratedMargin);
  const margin = cvBandApplies
    ? Math.max(significanceMargin, noiseK * cv)                   // require beating the noise band
    : significanceMargin;
  // calibrated_margin is an absolute A/A floor vs the TRUE original baseline
  // (1 + calibrated), not a relative incremental tax. Multiplying it onto an
  // already-raised lineage best (base*(1+calibrated)) rejected real ~2% step-ups
  // when A/A noise was ~2.4% (fused_moe headkernel avo-v2: geomean 1.0879 /
  // ci_lower 1.0761 vs best 1.0655). Keep the absolute floor, and only ask the
  // raised best for significanceMargin — CI lower already covers sampling noise.
  let threshold;
  if (opts.requireFormalEvidence && hasCalibratedMargin) {
    const absoluteFloor = 1 + calibratedMargin;
    const incremental = base * Math.max(1 - epsilon, 1 + significanceMargin);
    threshold = Math.max(absoluteFloor, incremental);
  } else {
    const effectiveMargin = hasCalibratedMargin
      ? Math.max(margin, calibratedMargin) : margin;
    threshold = base * Math.max(1 - epsilon, 1 + effectiveMargin);
  }
  if (opts.requireFormalEvidence) {
    const ciLower = Number(ver.ci_lower);
    if (ciLower < threshold) return false;
  }
  return cand >= threshold;                                       // must beat best beyond noise
}

/** Re-express parent-relative formal evidence against the original baseline. */
export function projectParentRelativeVerify(ver, parentSpeedup) {
  const scale = Number(parentSpeedup) > 0 ? Number(parentSpeedup) : 1.0;
  const scaled = (value) => (value == null || !Number.isFinite(Number(value))
    ? value : Number(value) * scale);
  return {
    ...ver,
    verified_geomean: scaled(ver?.verified_geomean),
    ci_lower: scaled(ver?.ci_lower),
    ci_upper: scaled(ver?.ci_upper),
  };
}

/**
 * Parent-relative precommit judges one step against its parent, but final
 * validation judges the lineage against the original with `finalOpts`. A step
 * whose projected lineage cannot clear that gate is a guaranteed final reject.
 */
export function clearsFinalGate(ver, parentSpeedup, finalOpts = {}) {
  if (!ver) return false;
  return passesCommitGate(projectParentRelativeVerify(ver, parentSpeedup), 1.0,
    { ...finalOpts, requireFormalEvidence: true });
}

const TRUSTED_MEASUREMENT_STATUSES = new Set([
  'accepted', 'no_significant_gain', 'reproduction_mismatch', 'artifact_mismatch',
]);

/**
 * Lowest projected screening estimate worth a formal precommit. Screening is
 * noisier than formal replay, so `slack` keeps near-floor candidates eligible.
 */
export function finalGateNominationFloor(finalOpts = {}, slack = 0.001) {
  const epsilon = finalOpts.epsilon != null ? Number(finalOpts.epsilon) : 0.001;
  const margin = finalOpts.significanceMargin != null
    ? Number(finalOpts.significanceMargin) : 0.01;
  const minCommit = finalOpts.minCommitSpeedup != null
    ? Number(finalOpts.minCommitSpeedup) : 1.0;
  return Math.max(minCommit, 1 - epsilon, 1 + margin) - Math.max(0, Number(slack) || 0);
}

export function plausiblyClearsFinalGate(localSpeedup, parentSpeedup, finalOpts = {},
                                         slack = 0.001) {
  const scale = Number(parentSpeedup) > 0 ? Number(parentSpeedup) : 1.0;
  const projected = Number(localSpeedup) * scale;
  return Number.isFinite(projected)
    && projected >= finalGateNominationFloor(finalOpts, slack);
}

/** Formal point estimate of the final candidate, kept even when it is not promotable. */
export function measuredFinalGeomean(validation) {
  if (!validation || !validation.benchmark_report) return null;
  if (!TRUSTED_MEASUREMENT_STATUSES.has(
    String(validation.validation_status || '').toLowerCase())) return null;
  const value = Number(validation.director_verified_speedup_geomean);
  return Number.isFinite(value) && value > 0 ? value : null;
}
