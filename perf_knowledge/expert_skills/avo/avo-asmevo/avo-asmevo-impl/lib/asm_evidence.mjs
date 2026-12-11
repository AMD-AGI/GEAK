// Pure, testable ASM resource gate logic (no I/O or workflow globals).

const num = (value) => (Number.isFinite(Number(value)) ? Number(value) : 0);

/**
 * Return high-confidence reasons to skip expensive verification.
 *
 * A candidate that still uses scratch is not necessarily a regression: it may
 * have reduced an existing spill. Only a positive scratch delta is rejected.
 */
export function asmStaticGateReasons(rv) {
  if (!rv || rv.status !== 'ok') return [];
  const delta = rv.resource_delta || {};
  const model = rv.resource_model || {};
  const reasons = [];

  if (num(delta.scratch_bytes_per_workitem) > 0) {
    reasons.push('scratch/spill introduced or increased');
  }
  if (num(delta.resident_workgroups_per_cu) < 0) {
    reasons.push(
      `resident workgroups decreased (${num(delta.resident_workgroups_per_cu)})`);
  }
  if (num(delta.vgpr) > 0 && num(model.vgpr) >= 256) {
    reasons.push(
      `VGPR grew at/above 256 cliff (delta=${num(delta.vgpr)}, vgpr=${num(model.vgpr)})`);
  }
  return reasons;
}

export const _internals = { num };
