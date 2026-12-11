function numeric(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n : 0;
}

export function remainingTargetCount(value) {
  if (value == null) return 0;
  if (typeof value === 'number' || typeof value === 'string') return numeric(value);
  if (Array.isArray(value)) return value.reduce(
    (sum, item) => sum + remainingTargetCount(item), 0);
  if (typeof value === 'object') return Object.values(value).reduce(
    (sum, item) => sum + remainingTargetCount(item), 0);
  return 0;
}

export function normalizeDirectionFailureEvent(name, reason = '', options = {}) {
  const evidence = options.evidence || {};
  const verdict = String(
    options.verdict ?? evidence.direction_verdict ?? evidence.verdict ?? '').toLowerCase();
  const remainingTargets = options.remaining_targets ?? options.remainingTargets
    ?? evidence.remaining_targets ?? evidence.remainingTargets;
  const attemptedTargets = options.attempted_targets ?? options.attemptedTargets
    ?? evidence.attempted_targets ?? evidence.attemptedTargets;
  const totalTargets = options.total_targets ?? options.totalTargets
    ?? evidence.total_targets ?? evidence.totalTargets;
  return {
    name: String(name || '').trim(),
    reason: String(reason || ''),
    step: options.step,
    worker: options.worker,
    source: options.source || '',
    hard: options.hard === true,
    globalDead: options.global_dead === true || options.globalDead === true
      || evidence.global_dead === true || evidence.globalDead === true,
    mayRetrySameDirection: options.may_retry_same_direction === true
      || options.mayRetrySameDirection === true
      || evidence.may_retry_same_direction === true
      || evidence.mayRetrySameDirection === true,
    verdict,
    scope: options.scope || evidence.scope || null,
    attemptedTargets,
    totalTargets,
    remainingTargets,
    remainingCount: remainingTargetCount(remainingTargets),
  };
}

export function directionFailureDisposition(event) {
  const verdict = String(event?.verdict || '').toLowerCase();
  const globalVerdicts = new Set([
    'global_dead', 'exhausted', 'structural_dead', 'unsupported',
    'resource_unreachable', 'no_reachable_target',
  ]);
  const partialVerdicts = new Set([
    'partial', 'partial_applied', 'partial_failed', 'subnoise',
    'below_commit_gate', 'local_dead',
  ]);
  const hasRemaining = Number(event?.remainingCount || 0) > 0;
  const partialEvidence = hasRemaining
    || event?.mayRetrySameDirection === true
    || partialVerdicts.has(verdict)
    || verdict.startsWith('partial_');
  const globalEvidence = event?.globalDead === true || globalVerdicts.has(verdict);
  if (partialEvidence && !globalEvidence) {
    return {
      retireGlobally: false,
      countGlobalFailure: false,
      ledgerKind: 'partial_direction_observation',
      reason: hasRemaining ? 'remaining_targets' : (verdict || 'may_retry_same_direction'),
    };
  }
  return {
    retireGlobally: globalEvidence || event?.hard === true,
    countGlobalFailure: true,
    ledgerKind: globalEvidence ? 'global_direction_failure' : 'direction_failure_observation',
    reason: globalEvidence ? (verdict || 'global_dead') : 'counted_failure',
  };
}
