import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import {
  patchCandidateIdentity, verifiedCandidateIdentity,
} from '../lib/candidate_identity.mjs';

test('preverify identity hashes the patch and ignores mutable candidate artifacts', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'avo-candidate-identity-'));
  try {
    const patch = path.join(dir, 'candidate.patch');
    writeFileSync(patch, 'one deterministic patch\n');
    const first = patchCandidateIdentity(patch, 'agent-hash');
    writeFileSync(path.join(dir, 'candidate.co'), 'stale compiled bytes');
    const second = patchCandidateIdentity(patch, 'different-agent-hash');
    assert.equal(first, second);
    assert.match(first, /^patch-sha256:[a-f0-9]{64}$/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('verified identity comes only from accepted artifact evidence', () => {
  const digest = 'a'.repeat(64);
  assert.equal(
    verifiedCandidateIdentity({ artifact: { candidate_sha256: digest } }),
    `sha256:${digest}`,
  );
  assert.equal(verifiedCandidateIdentity({ candidate_sha256: 'b'.repeat(64) }), '');
  assert.equal(verifiedCandidateIdentity({ artifact: { candidate_sha256: 'stale' } }), '');
});
