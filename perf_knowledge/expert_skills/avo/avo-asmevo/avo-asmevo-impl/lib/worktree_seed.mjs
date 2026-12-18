import fs from 'node:fs';
import path from 'node:path';

const { cpSync, existsSync, mkdirSync, rmSync } = fs;

const ASM_ORACLE_FILES = ['ref.co'];
const ASM_HARNESS_DIR = 'generated_persistent_harness';
const EPHEMERAL_HARNESS_DIRS = new Set(['artifacts', 'build', '__pycache__']);

function copyHarnessSource(src, dst) {
  rmSync(dst, { recursive: true, force: true });
  cpSync(src, dst, {
    recursive: true,
    force: true,
    filter: (entry) => {
      const relative = path.relative(src, entry);
      if (!relative) return true;
      return !EPHEMERAL_HARNESS_DIRS.has(relative.split(path.sep)[0]);
    },
  });
}

/**
 * Seed gitignored ASM oracle inputs after `git worktree add`.
 *
 * Worktrees contain tracked kernel.s/meta.json/harness.py, but not ref.co or the
 * generated-persistent harness cache. Missing ref.co makes every worker spend
 * agent time rediscovering and copying the same immutable oracle. Copy only
 * immutable/source inputs; build products and evidence archives stay per-worker.
 */
export function seedIgnoredWorkspaceArtifacts(repo, workspace) {
  const copied = [];
  if (!repo || !workspace) return copied;
  mkdirSync(workspace, { recursive: true });

  for (const name of ASM_ORACLE_FILES) {
    const src = path.join(repo, name);
    if (!existsSync(src)) continue;
    cpSync(src, path.join(workspace, name), { force: true });
    copied.push(name);
  }

  const harnessSrc = path.join(repo, ASM_HARNESS_DIR);
  if (existsSync(harnessSrc)) {
    copyHarnessSource(harnessSrc, path.join(workspace, ASM_HARNESS_DIR));
    copied.push(ASM_HARNESS_DIR);
  }
  return copied;
}
