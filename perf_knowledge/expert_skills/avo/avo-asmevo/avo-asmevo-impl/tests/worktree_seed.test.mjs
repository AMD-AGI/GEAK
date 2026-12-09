import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { seedIgnoredWorkspaceArtifacts } from '../lib/worktree_seed.mjs';

const { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } = fs;

test('seeds immutable ASM oracle inputs but excludes worker build state', () => {
  const root = mkdtempSync(path.join(os.tmpdir(), 'avo-worktree-seed-'));
  const repo = path.join(root, 'repo');
  const workspace = path.join(root, 'workspace');
  const harness = path.join(repo, 'generated_persistent_harness');
  mkdirSync(path.join(harness, 'build'), { recursive: true });
  mkdirSync(path.join(harness, 'artifacts'), { recursive: true });
  writeFileSync(path.join(repo, 'ref.co'), 'oracle');
  writeFileSync(path.join(harness, 'run_harness.py'), 'source');
  writeFileSync(path.join(harness, 'build', 'verify_hsaco'), 'stale binary');
  writeFileSync(path.join(harness, 'artifacts', 'result.json'), 'stale evidence');

  try {
    const copied = seedIgnoredWorkspaceArtifacts(repo, workspace);
    assert.deepEqual(copied, ['ref.co', 'generated_persistent_harness']);
    assert.equal(readFileSync(path.join(workspace, 'ref.co'), 'utf8'), 'oracle');
    assert.equal(readFileSync(
      path.join(workspace, 'generated_persistent_harness', 'run_harness.py'), 'utf8'), 'source');
    assert.equal(existsSync(
      path.join(workspace, 'generated_persistent_harness', 'build')), false);
    assert.equal(existsSync(
      path.join(workspace, 'generated_persistent_harness', 'artifacts')), false);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('is a no-op when optional ASM oracle inputs do not exist', () => {
  const root = mkdtempSync(path.join(os.tmpdir(), 'avo-worktree-seed-empty-'));
  try {
    assert.deepEqual(seedIgnoredWorkspaceArtifacts(
      path.join(root, 'repo'), path.join(root, 'workspace')), []);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
