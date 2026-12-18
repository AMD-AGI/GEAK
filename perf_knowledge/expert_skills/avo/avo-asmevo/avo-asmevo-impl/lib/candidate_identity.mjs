import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const SHA256_RE = /^[a-f0-9]{64}$/;

/**
 * Pre-verification deduplication is keyed by the immutable patch input, never by
 * a mutable build product left in a worker workspace.
 */
export function patchCandidateIdentity(patchFile, reportedPatchHash = '') {
  if (patchFile) {
    try {
      const digest = createHash('sha256').update(readFileSync(patchFile)).digest('hex');
      return `patch-sha256:${digest}`;
    } catch {
      // Fall through to the agent's patch hash. A missing identity merely
      // disables deduplication; it must never prevent verification.
    }
  }
  const fallback = String(reportedPatchHash || '').trim().toLowerCase();
  return fallback ? `patch:${fallback}` : '';
}

/**
 * Once verification completes, bind the ledger to the exact immutable artifact
 * whose bytes are pinned by the accepted machine-generated report.
 */
export function verifiedCandidateIdentity(ver) {
  const digest = String(ver?.artifact?.candidate_sha256 || '').trim().toLowerCase();
  return SHA256_RE.test(digest) ? `sha256:${digest}` : '';
}
