#!/usr/bin/env node
// A Planner lane whose own topology passes is not rebound to a WIP whose topology would be refused
// (an attention run stopped after 3 such refusals: a 2-launch enabling WIP vs a 1-launch terminal plan).
'use strict';
const fs = require('fs');
const path = require('path');
const src = fs.readFileSync(path.join(__dirname, '..', 'kernel_lane.js'), 'utf8');
let failed = 0;
const ok = (cond, msg) => { console.log(`  ${cond ? 'ok' : 'FAIL'}: ${msg}`); if (!cond) failed += 1; };
const region = (name) => {
  const m = src.match(new RegExp(`// <<REPLAY:${name}>>([\\s\\S]*?)// <</REPLAY:${name}>>`));
  if (!m) throw new Error(`missing ${name} replay region`);
  return m[1];
};
const park = src.match(/function megaParkWipForPlannerLane\(currentRound, raw, bound\) \{[\s\S]*?\n\}\n/)[0];
const make = new Function('target', `
  let megaCandidateRegistry = [{ id: 'wip', status: 'runnable', notes: '' }];
  const analysis = { mega_plan_ir: { target: { launch_count: target } } };
  const ALLOW_PARTIAL_FUSION = true;
  const normalizeMegaCandidate = (c) => c;
  const log = () => {};
  ${region('mega_topology_contract')}
  ${park}
  return { park: megaParkWipForPlannerLane, reg: () => megaCandidateRegistry };
`);
const wip = { candidate_id: 'wip', step_role: 'terminal',
  target_topology: { launch_count: 2, included_regions: ['wvc', 'push', 'combine'] } };
const plan = { candidate_id: 'one_launch', step_role: 'terminal',
  target_topology: { launch_count: 1, included_regions: ['attn', 'wvc', 'push', 'combine'] } };

console.log('# rebinding never turns a valid Planner lane into a refused one');
{
  const t = make(1);
  ok(t.park(2, plan, { ...plan, ...wip }) === true && t.reg()[0].status === 'parked',
    'a 1-launch Planner lane parks the 2-launch WIP instead of inheriting its refused topology');
}
{
  const t = make(2);
  ok(t.park(2, plan, { ...plan, ...wip }) === false && t.reg()[0].status === 'runnable',
    'a WIP whose topology passes is still continued in place');
}
{
  const t = make(1);
  ok(t.park(2, { ...plan, candidate_id: 'wip' }, { ...plan, ...wip }) === false &&
     t.park(2, { candidate_id: 'other', step_role: 'terminal' }, { ...plan, ...wip }) === false,
    'the same lane, or a Planner lane without its own topology, is never parked');
}

console.log('# a direction with no fewer launches than the baseline is refused before authoring');
{
  const gate = src.match(/function megaLaunchGateVerdict\(d\) \{[\s\S]*?\n\}\n/)[0];
  const mk = (on, base) => new Function(`
    const A = { baseline_launch_count: ${JSON.stringify(base)} };
    const MEGA_LAUNCH_GATE = ${on};
    const megaCandidateById = (id) => (id === 'chunked' ? { launches: 33 } : null);
    ${region('mega_topology_contract')}
    ${gate}
    return megaLaunchGateVerdict;`)();
  const d = (n) => ({ target_topology: { launch_count: n, included_regions: ['x'] } });
  ok(mk(true, 5)(d(33)).pass === false && mk(true, 5)(d(5)).pass === false,
    '33 and 5 launches against a 5-launch baseline are refused');
  ok(mk(true, 5)(d(2)) === null && mk(false, 5)(d(33)) === null && mk(true, undefined)(d(33)) === null,
    'fewer launches, the gate off, or no baseline count leave the direction to the topology contract');
  ok(mk(true, 5)({ ...d(2), candidate_id: 'chunked' }).pass === false,
    'a lane measured at 33 launches is refused even when the plan declares 2');
}
console.log(failed ? `\nFAIL: ${failed} assertion(s) failed.` : '\nall passed');
process.exit(failed ? 1 : 0);
