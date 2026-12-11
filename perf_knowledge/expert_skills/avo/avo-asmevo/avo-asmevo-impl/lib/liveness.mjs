// Runtime liveness pulse for avo_state/heartbeat.json.
//
// The workflow only syncs heartbeat.json at evolve-loop boundaries, so a
// round spent in variation fan-out, verify_screen, rebuild, or director
// precommit/final left it frozen for an hour or more and the run looked dead
// from outside. The runtime owns a timer that refreshes `alive_*` fields and
// names the agents currently running, without touching the loop's
// authoritative `ts`/`step` progress stamp.

import {
  mkdirSync, readFileSync, renameSync, rmSync, writeFileSync,
} from 'node:fs';
import { hostname as osHostname } from 'node:os';
import path from 'node:path';

export const DEFAULT_LIVENESS_INTERVAL_MS = 30_000;
const MIN_LIVENESS_INTERVAL_MS = 1_000;

export function livenessIntervalMs({ env = {}, config = {} } = {}) {
  const raw = env.GEAK_HEARTBEAT_INTERVAL_S ?? config.heartbeat_interval_s;
  if (raw === undefined || raw === null || String(raw).trim() === '') {
    return DEFAULT_LIVENESS_INTERVAL_MS;
  }
  const seconds = Number(raw);
  if (!Number.isFinite(seconds) || seconds <= 0) return 0;
  return Math.max(MIN_LIVENESS_INTERVAL_MS, Math.round(seconds * 1000));
}

/** Read-merge-atomic-replace so concurrent readers never see a torn file. */
export function mergeHeartbeat(stateDir, fields) {
  if (!stateDir || !fields || typeof fields !== 'object') return false;
  try {
    mkdirSync(stateDir, { recursive: true });
    const target = path.join(stateDir, 'heartbeat.json');
    let current = {};
    let text = null;
    try {
      text = readFileSync(target, 'utf8');
    } catch (error) {
      if (!error || error.code !== 'ENOENT') return false;
    }
    if (text !== null) {
      // A torn or foreign write must not be replaced by our partial view,
      // which would drop the loop's step/commit fields.
      try {
        current = JSON.parse(text);
      } catch {
        return false;
      }
      if (!current || typeof current !== 'object' || Array.isArray(current)) return false;
    }
    const merged = { ...current, ...fields };
    const temporary = `${target}.tmp-${process.pid}-${Math.random().toString(36).slice(2)}`;
    try {
      writeFileSync(temporary, JSON.stringify(merged, null, 2), 'utf8');
      renameSync(temporary, target);
    } finally {
      try { rmSync(temporary, { force: true }); } catch { /* */ }
    }
    return true;
  } catch {
    return false;
  }
}

export function createLiveness({
  intervalMs = DEFAULT_LIVENESS_INTERVAL_MS,
  now = Date.now,
  pid = process.pid,
  hostname = osHostname(),
  setIntervalFn = setInterval,
  clearIntervalFn = clearInterval,
} = {}) {
  let stateDir = '';
  let runtimePhase = '';
  let timer = null;
  const active = new Map();
  let seq = 0;

  const snapshot = () => {
    const at = now();
    const agents = [...active.values()]
      .sort((a, b) => a.since - b.since)
      .map((item) => ({
        label: item.label,
        running_s: Math.max(0, Math.round((at - item.since) / 1000)),
      }));
    return {
      alive_ts: at / 1000,
      alive_iso: new Date(at).toISOString(),
      pid,
      hostname,
      runtime_phase: runtimePhase,
      sub_phase: agents.map((item) => item.label).join(', '),
      active_agents: agents,
      liveness_interval_s: intervalMs / 1000,
    };
  };

  const pulse = () => (stateDir ? mergeHeartbeat(stateDir, snapshot()) : false);

  return {
    snapshot,
    pulse,
    setStateDir(dir) {
      if (!dir || dir === stateDir) return;
      stateDir = String(dir);
      pulse();
    },
    setPhase(name) {
      runtimePhase = String(name || '');
      pulse();
    },
    agentStarted(label) {
      const key = ++seq;
      active.set(key, { label: String(label || 'agent'), since: now() });
      pulse();
      return () => {
        if (active.delete(key)) pulse();
      };
    },
    start() {
      if (timer || !(intervalMs > 0)) return;
      timer = setIntervalFn(pulse, intervalMs);
      if (timer && typeof timer.unref === 'function') timer.unref();
    },
    stop() {
      if (timer) clearIntervalFn(timer);
      timer = null;
    },
  };
}
