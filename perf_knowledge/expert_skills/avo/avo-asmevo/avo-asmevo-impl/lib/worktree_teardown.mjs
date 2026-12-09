// Per-step worktree teardown accounting. The orchestrator pre-creates each
// role's workspace and owns its removal, so only worktrees it did not provision
// are leaks.
import path from 'node:path';
import { realpathSync } from 'node:fs';

/** Spellings of a live worktree path that `git worktree list` may report. */
export function worktreeAliases(wsPath) {
  if (!wsPath) return [];
  const aliases = new Set([path.resolve(String(wsPath))]);
  try { aliases.add(realpathSync(String(wsPath))); } catch { /* not created */ }
  return [...aliases];
}

/** Split removed worktree paths into orchestrator-provisioned ones and leaks. */
export function splitReclaimedWorktrees(removedPaths, provisionedAliases) {
  const planned = new Set(provisionedAliases || []);
  let provisioned = 0;
  const leaked = [];
  for (const wt of removedPaths || []) {
    if (planned.has(path.resolve(String(wt)))) provisioned++;
    else leaked.push(String(wt));
  }
  return { provisioned, leaked };
}

/** One log line for a step teardown, or '' when nothing was removed. */
export function teardownLogLine(step, removedCount, split) {
  if (!removedCount) return '';
  if (!split || split.provisioned + split.leaked.length !== removedCount) {
    return `Step ${step}: reclaimed ${removedCount} worktree(s) (deterministic teardown).`;
  }
  const parts = [];
  if (split.provisioned) parts.push(`removed ${split.provisioned} orchestrator workspace(s)`);
  if (split.leaked.length) {
    parts.push(`reclaimed ${split.leaked.length} leaked worktree(s): ${split.leaked.join(', ')}`);
  }
  return `Step ${step}: ${parts.join('; ')} (deterministic teardown).`;
}
