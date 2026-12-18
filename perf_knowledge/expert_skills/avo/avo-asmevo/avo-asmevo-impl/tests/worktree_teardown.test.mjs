import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import {
  splitReclaimedWorktrees, teardownLogLine, worktreeAliases,
} from '../lib/worktree_teardown.mjs';

test('aliases cover the given path and its real path through a symlink', () => {
  const root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'avo-teardown-')));
  try {
    const real = path.join(root, 'real', 'ws');
    fs.mkdirSync(real, { recursive: true });
    fs.symlinkSync(path.join(root, 'real'), path.join(root, 'link'));
    const viaLink = path.join(root, 'link', 'ws');
    assert.deepEqual(new Set(worktreeAliases(viaLink)), new Set([viaLink, real]));
    assert.deepEqual(worktreeAliases(path.join(root, 'absent')), [path.join(root, 'absent')]);
    assert.deepEqual(worktreeAliases(''), []);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('orchestrator workspaces are not reported as leaks', () => {
  const planned = ['/eval/variation_0003_0/ws', '/eval/variation_0003_1/ws'];
  const split = splitReclaimedWorktrees(
    ['/eval/variation_0003_0/ws', '/eval/variation_0003_1/ws/', '/tmp/role_scratch'],
    planned);
  assert.equal(split.provisioned, 2);
  assert.deepEqual(split.leaked, ['/tmp/role_scratch']);
  assert.deepEqual(splitReclaimedWorktrees([], planned), { provisioned: 0, leaked: [] });
  assert.deepEqual(splitReclaimedWorktrees(['/a'], undefined), { provisioned: 0, leaked: ['/a'] });
});

test('teardown log separates planned removal from leaks', () => {
  assert.equal(teardownLogLine(3, 0, { provisioned: 0, leaked: [] }), '');
  assert.equal(
    teardownLogLine(3, 7, { provisioned: 7, leaked: [] }),
    'Step 3: removed 7 orchestrator workspace(s) (deterministic teardown).');
  assert.equal(
    teardownLogLine(4, 3, { provisioned: 2, leaked: ['/tmp/x'] }),
    'Step 4: removed 2 orchestrator workspace(s); reclaimed 1 leaked worktree(s): /tmp/x '
      + '(deterministic teardown).');
  assert.equal(
    teardownLogLine(5, 6, { provisioned: 0, leaked: [] }),
    'Step 5: reclaimed 6 worktree(s) (deterministic teardown).',
    'a runtime that does not report removed paths must not claim leaks');
});
