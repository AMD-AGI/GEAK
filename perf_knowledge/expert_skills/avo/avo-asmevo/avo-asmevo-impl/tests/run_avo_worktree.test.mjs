import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import test from 'node:test';

const {
  chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync,
} = fs;
const RUN_AVO = path.resolve(
  path.dirname(new URL(import.meta.url).pathname), '../run_avo.mjs');

// AsmEvo's shim refuses to start without a complete kerncap capture.
function fakeCapture(root) {
  const capture = path.join(root, 'capture');
  mkdirSync(capture, { recursive: true });
  writeFileSync(path.join(capture, 'capture_complete'), '');
  return capture;
}

function run(command, args, options = {}) {
  const result = spawnSync(command, args, {
    encoding: 'utf8', ...options,
  });
  assert.equal(result.status, 0, `${command} ${args.join(' ')}\n${result.stderr}`);
  return result;
}

test('real shim cleans fallback workspaces and seeds immutable ASM inputs', () => {
  const git = spawnSync('which', ['git'], { encoding: 'utf8' }).stdout.trim();
  if (!git) return;
  const root = mkdtempSync(path.join(os.tmpdir(), 'avo-shim-worktree-'));
  const repo = path.join(root, 'repo');
  const workspace = path.join(root, 'scratch', 'workspace');
  const exp = path.join(root, 'exp');
  const fakeBin = path.join(root, 'bin');
  mkdirSync(repo, { recursive: true });
  mkdirSync(fakeBin, { recursive: true });
  try {
    run(git, ['init', repo]);
    writeFileSync(path.join(repo, 'kernel.s'), 's_endpgm\n');
    writeFileSync(path.join(repo, 'meta.json'), '{}\n');
    run(git, ['-C', repo, 'add', 'kernel.s', 'meta.json']);
    run(git, [
      '-C', repo, '-c', 'user.name=AVO Test', '-c', 'user.email=avo@test.invalid',
      'commit', '-m', 'seed',
    ], {
      env: {
        ...process.env,
        GIT_AUTHOR_DATE: '2000-01-01T00:00:00Z',
        GIT_COMMITTER_DATE: '2000-01-01T00:00:00Z',
      },
    });
    writeFileSync(path.join(repo, 'ref.co'), 'oracle');
    mkdirSync(path.join(repo, 'generated_persistent_harness', 'build'), {
      recursive: true,
    });
    writeFileSync(
      path.join(repo, 'generated_persistent_harness', 'run_harness.py'), 'source');
    writeFileSync(
      path.join(repo, 'generated_persistent_harness', 'build', 'stale'), 'binary');

    const fakeGit = path.join(fakeBin, 'git');
    writeFileSync(fakeGit, `#!/bin/bash
if [[ "$*" == *"worktree add"* ]]; then exit 1; fi
exec "${git}" "$@"
`);
    chmodSync(fakeGit, 0o755);

    const workflow = path.join(root, 'fallback_workflow.js');
    writeFileSync(workflow, `
const { existsSync } = await import('node:fs');
const workspace = addWorktree(args.repo, args.workspace, 'HEAD');
const seeded = existsSync(workspace + '/ref.co')
  && existsSync(workspace + '/generated_persistent_harness/run_harness.py')
  && !existsSync(workspace + '/generated_persistent_harness/build');
const pruned = pruneWorktrees(args.repo, args.workspace, { all: true });
return { workspace, seeded, pruned, remains: existsSync(args.workspace) };
`);
    const config = path.join(root, 'config.json');
    writeFileSync(config, JSON.stringify({
      scriptPath: workflow,
      args: {
        kernel_path: repo,
        target_language: 'asm',
        capture_dir: fakeCapture(root),
        workflow_dir: root,
        exp_root: exp,
        repo,
        workspace,
      },
    }));

    run(process.execPath, [RUN_AVO, config], {
      env: { ...process.env, PATH: `${fakeBin}:${process.env.PATH}` },
    });
    const result = JSON.parse(readFileSync(
      path.join(exp, '_shim_logs', 'result.json'), 'utf8'));
    assert.equal(result.seeded, true);
    assert.equal(result.pruned, 1);
    assert.equal(result.remains, false);
    assert.equal(existsSync(workspace), false);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('real shim reports every removed worktree path so teardown can tell leaks apart', () => {
  const git = spawnSync('which', ['git'], { encoding: 'utf8' }).stdout.trim();
  if (!git) return;
  const root = fs.realpathSync(mkdtempSync(path.join(os.tmpdir(), 'avo-shim-prune-')));
  const repo = path.join(root, 'repo');
  const provisioned = path.join(root, 'step', 'workspace');
  const stray = path.join(root, 'elsewhere', 'stray');
  const exp = path.join(root, 'exp');
  mkdirSync(repo, { recursive: true });
  try {
    run(git, ['init', repo]);
    writeFileSync(path.join(repo, 'kernel.py'), 'pass\n');
    run(git, ['-C', repo, 'add', 'kernel.py']);
    run(git, [
      '-C', repo, '-c', 'user.name=AVO Test', '-c', 'user.email=avo@test.invalid',
      'commit', '-m', 'seed',
    ]);
    run(git, ['-C', repo, 'worktree', 'add', '--detach', stray, 'HEAD']);

    const workflow = path.join(root, 'prune_workflow.js');
    writeFileSync(workflow, `
const workspace = addWorktree(args.repo, args.workspace, 'HEAD');
const removedPaths = [];
const pruned = pruneWorktrees(args.repo, null, { all: true, removedPaths });
const legacy = pruneWorktrees(args.repo, null, { all: true });
return { workspace, pruned, removedPaths, legacy };
`);
    const config = path.join(root, 'config.json');
    writeFileSync(config, JSON.stringify({
      scriptPath: workflow,
      args: {
        kernel_path: repo, target_language: 'asm', capture_dir: fakeCapture(root), workflow_dir: root, exp_root: exp, repo, workspace: provisioned,
      },
    }));
    run(process.execPath, [RUN_AVO, config]);
    const result = JSON.parse(readFileSync(
      path.join(exp, '_shim_logs', 'result.json'), 'utf8'));
    assert.equal(result.workspace, provisioned);
    assert.equal(result.pruned, 2);
    assert.deepEqual([...result.removedPaths].sort(), [provisioned, stray].sort());
    assert.equal(result.legacy, 0);
    assert.equal(existsSync(stray), false);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
