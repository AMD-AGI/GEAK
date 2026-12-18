// How long one agent was blocked on the GPU lock by OTHER agents.
//
// gpu_lock.sh appends one JSON line per acquisition to GEAK_GPU_USE_LOG:
// {"t": <epoch second the lock was won>, "wait_s": <seconds blocked>, ...}.
// run_avo.mjs gives every agent its own log file, so the owner of each line is
// known. A wait is the interval [t - wait_s, t]. There is one lock per GPU. While
// a command waits for a GPU, that GPU's lock is held by whoever won it last, so
// the acquisitions of all agents on that GPU, in time order, say who the agent
// was waiting for at every moment of the interval:
//   - time behind another agent's command counts;
//   - time behind one of the agent's own commands does not (it is waiting for
//     itself, e.g. a background loop it left running);
//   - overlapping waits of the agent's own commands count once.

// Lines of one agent's log -> [{t, wait_s, gpu}]. Partial or foreign lines are skipped.
export function parseUseLog(text) {
  const recs = [];
  for (const line of String(text || '').split('\n')) {
    if (!line.trim()) continue;
    try {
      const r = JSON.parse(line);
      if (Number.isFinite(r.t) && Number.isFinite(r.wait_s) && r.wait_s >= 0) {
        recs.push({ t: r.t, wait_s: r.wait_s, gpu: r.gpu });
      }
    } catch { /* partial line */ }
  }
  return recs;
}

// The parts of the agent's waits on ONE GPU that were spent behind another agent.
function creditedOnGpu(own, others) {
  // On a tie the agent's own acquisition is taken as the later one, so the
  // doubtful second is never credited.
  const won = [
    ...others.map((r) => ({ t: r.t, own: false })),
    ...own.map((r) => ({ t: r.t, own: true })),
  ].sort((a, b) => a.t - b.t || a.own - b.own);
  const waits = own.filter((r) => r.wait_s > 0)
    .map((r) => [r.t - r.wait_s, r.t]).sort((a, b) => a[0] - b[0]);
  const credited = [];
  let done = -Infinity;                         // waits before this are handled
  for (const [a, b] of waits) {
    let from = Math.max(a, done);
    if (from >= b) continue;
    done = b;
    // Holder at `from`: the last acquisition at or before it (none known -> not ours).
    let i = won.length - 1;
    while (i >= 0 && won[i].t > from) i--;
    let ownHolds = i >= 0 && won[i].own;
    for (i += 1; from < b; i++) {
      const next = i < won.length && won[i].t < b ? won[i].t : b;
      if (!ownHolds && next > from) credited.push([from, next]);
      from = next;
      if (i < won.length) ownHolds = won[i].own;
    }
  }
  return credited;
}

// own: this agent's records; others: every other agent's records. Returns ms.
// A command that took a GPU from a pool is attributed to the GPU it won.
export function lockWaitMs(own, others = []) {
  const gpus = new Map();
  const lane = (gpu) => {
    if (!gpus.has(gpu)) gpus.set(gpu, { own: [], others: [] });
    return gpus.get(gpu);
  };
  for (const r of own) lane(r.gpu).own.push(r);
  for (const r of others) lane(r.gpu).others.push(r);
  const credited = [];
  for (const g of gpus.values()) credited.push(...creditedOnGpu(g.own, g.others));
  // Waits on two GPUs at the same time count once.
  credited.sort((a, b) => a[0] - b[0]);
  let total = 0;
  let end = -Infinity;
  for (const [a, b] of credited) {
    if (b <= end) continue;
    total += b - Math.max(a, end);
    end = b;
  }
  return total * 1000;
}
