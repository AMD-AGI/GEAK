import { readFileSync, readdirSync } from 'node:fs';

// Killing an agent's process group is not enough to stop the agent's work. Every
// Bash tool call runs in a process group of its own, so anything a worker leaves
// running in the background (`nohup … &`, a self-written driver loop) sits in a
// group the orchestrator never learns about. One such loop outlived a full
// teardown and immediately relaunched a benchmark on a GPU the run had given up.
//
// The environment, unlike the process group, survives setsid and reparenting, so a
// tag planted on the agent is carried by every descendant however it detached.
export const AGENT_TAG_VAR = 'AVO_AGENT_TAG';

export function pidsWithTag(tag, { proc = '/proc', self = process.pid } = {}) {
  if (!tag) return [];
  const needle = `${AGENT_TAG_VAR}=${tag}`;
  const found = [];
  let entries;
  try { entries = readdirSync(proc); } catch { return found; }
  for (const entry of entries) {
    if (!/^\d+$/.test(entry)) continue;
    const pid = Number(entry);
    if (pid === self) continue;
    let environ;
    // A process can exit between the listing and the read, and another user's
    // environ is unreadable; neither means anything is wrong.
    try { environ = readFileSync(`${proc}/${entry}/environ`, 'latin1'); } catch { continue; }
    if (environ.split('\0').includes(needle)) found.push(pid);
  }
  return found;
}

function processGroupId(pid, proc = '/proc') {
  // /proc/<pid>/stat: field 5 is pgrp. Field 2 (comm) may contain spaces/parens,
  // so take the last ')' and split the remainder.
  try {
    const raw = readFileSync(`${proc}/${pid}/stat`, 'utf8');
    const afterComm = raw.slice(raw.lastIndexOf(')') + 2);
    const pgrp = Number(afterComm.split(' ')[2]);
    return Number.isFinite(pgrp) ? pgrp : null;
  } catch {
    return null;
  }
}

function signalTagged(tag, signal, options, kill) {
  const { proc = '/proc' } = options;
  const victims = pidsWithTag(tag, options);
  for (const pid of victims) {
    try { kill(pid, signal); } catch { /* already gone */ }
    // setsid escapees are their own process-group leaders; children (sleep,
    // benchmark helpers) may sit in that group. Kill the group once when the
    // tagged pid is the leader so SIGTERM/SIGKILL reach the whole tree.
    const pgid = processGroupId(pid, proc);
    if (pgid != null && pgid > 1 && pgid === pid) {
      try { kill(-pgid, signal); } catch { /* group already gone */ }
    }
  }
  return victims.length;
}

// Called once the agent has returned its verdict: whatever still carries its tag is
// unaccounted-for work that would contend for the GPU and skew later measurements.
// Returns how many stragglers were signalled, so the caller can surface it.
export function reapTagged(tag, options = {}) {
  const {
    kill = process.kill.bind(process),
    graceMs = 5000,
    schedule = setTimeout,
  } = options;
  const count = signalTagged(tag, 'SIGTERM', options, kill);
  if (count > 0) {
    const timer = schedule(() => {
      signalTagged(tag, 'SIGKILL', options, kill);
    }, graceMs);
    // Production: unref so reapTagged does not keep the orchestrator alive.
    // Tests that need the escalate to fire should pass a schedule that skips unref.
    if (timer && typeof timer.unref === 'function') timer.unref();
  }
  return count;
}

/** True for Director gates that intentionally leave a formal harness running. */
export function agentLabelDefersReap(label) {
  return /director:(precommit|final|validate)\b/i.test(String(label || ''));
}

/**
 * Wait until no live processes carry ``tag`` (or until ``deadlineMs``).
 *
 * Director formal retests are often backgrounded by the LLM; reaping them the
 * instant the agent returns JSON-less text kills the harness mid-session
 * (SIGTERM → exit -15 → infrastructure_unhealthy / ENOENT on ingest). Callers
 * should wait for tagged children to exit before reapTagged.
 */
export async function waitForTaggedIdle(tag, options = {}) {
  const {
    deadlineMs = Date.now() + 60_000,
    pollMs = 1000,
    sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); }),
    listPids = pidsWithTag,
    now = Date.now,
  } = options;
  if (!tag) return { idle: true, waitedMs: 0, remaining: 0 };
  const started = now();
  let remaining = 0;
  while (now() < deadlineMs) {
    remaining = listPids(tag, options).length;
    if (remaining === 0) {
      return { idle: true, waitedMs: now() - started, remaining: 0 };
    }
    const slice = Math.max(50, Math.min(pollMs, deadlineMs - now()));
    if (slice <= 0) break;
    await sleep(slice);
  }
  remaining = listPids(tag, options).length;
  return {
    idle: remaining === 0,
    waitedMs: now() - started,
    remaining,
  };
}
