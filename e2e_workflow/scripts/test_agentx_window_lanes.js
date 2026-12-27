#!/usr/bin/env node
// Regression guard for AgentX window lanes (no GPU, no model).
//
// A lane batch with nothing queued behind it is the run's last search work: its lanes run rounds
// until the search window less one A/B per batch member and one round, with a direction budget that
// does not bind first. It still stops after window_max_no_improve (default 2) rounds without a new best
// and its TechLead may end it early (window_max_no_improve=0 restores the plateau cap = rounds that fit
// and TechLead stops refused until one round is left). Such a lane
// starts no round that its longest finished round says would outlast that one round past its
// deadline (kernel_lane.js round_tail_s). Any other lane keeps the ordinary deadline (one A/B and one
// round before the final reserve, stops allowed).
//
// Run:  node e2e_workflow/scripts/test_agentx_window_lanes.js
'use strict';
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..', '..'); // .../GEAK
const src = fs.readFileSync(path.join(ROOT, 'e2e_workflow', 'e2e_workflow.js'), 'utf8');

let failures = 0;
const ok = (cond, msg) => { if (!cond) { console.error('  FAIL:', msg); failures++; } else console.log('  ok:', msg); };

const start = src.indexOf('async function laneDeadlineArgs(');
const end = src.indexOf('\n}\n', start);
ok(start !== -1 && end > start, 'laneDeadlineArgs located in e2e_workflow.js');
const fnSrc = src.slice(start, end + 3);
ok(/\bfastBoundedWorkflow\(ref, wfArgs, label, windowAbs = 0\)/.test(src)
  && /laneDeadlineArgs\(label, 'HeadKernel', windowAbs\)/.test(src)
  && /\breserveBoundedWorkflow\(ref, wfArgs, label, windowAbs = 0\)/.test(src)
  && /laneDeadlineArgs\(label, 'Milestone', windowAbs\)/.test(src),
  'both lane wrappers hand their windowAbs to laneDeadlineArgs');

const H = 3600, MIN = 60000, NOW = 1700000000;
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
function make({ windowH, guards = true, budget = guards, clock = true, plateau = 2 }) {
  const logs = [];
  const f = new AsyncFunction('env', `
    const { agentxGuardsOn, budgetGuardsOn, searchWindowMs, nonAxWindowMs, agentxAbMs, agentxLaneTailMs,
            AGENTX_LANE_ROUND_S, epochNow, KERNEL_BUDGET, WINDOW_MAX_NO_IMPROVE, log } = env;
    ${fnSrc}
    return laneDeadlineArgs;`);
  const abMs = (legs) => legs * 30 * MIN;           // a 30min leg
  return f({
    agentxGuardsOn: () => guards, budgetGuardsOn: () => budget, searchWindowMs: () => windowH * H * 1000,
    nonAxWindowMs: () => windowH * H * 1000,
    agentxAbMs: abMs, agentxLaneTailMs: () => abMs(2) + H * 1000, AGENTX_LANE_ROUND_S: H,
    epochNow: async () => (clock ? NOW : null), KERNEL_BUDGET: 6, WINDOW_MAX_NO_IMPROVE: plateau,
    log: (m) => logs.push(m),
  }).then((fn) => ({ fn, logs }));
}

(async () => {
  let { fn, logs } = await make({ windowH: 10 });
  let r = await fn('h0:triton', 'HeadKernel', 0);
  ok(r.deadline_epoch === NOW + 8 * H && r.no_stop_s === 8 * H + 86400 && !('budget' in r) && !('max_no_improve' in r)
    && !('round_tail_s' in r),
    'an ordinary lane stops one A/B and one round before the reserve and may stop early');

  r = await fn('h0:triton', 'HeadKernel', 2);
  ok(r.deadline_epoch === NOW + 7 * H, 'a window lane owing 2 A/Bs runs until the window less 2 A/Bs and one round');
  ok(r.no_stop_s === 7 * H + 86400, 'its TechLead may end it early');
  ok(r.round_tail_s === H, 'its round in flight at the deadline is held to the one round kept for it');
  ok(r.budget === 7 * 6, 'its direction budget is sized to the rounds that fit');
  ok(r.max_no_improve === 2, 'it stops after 2 rounds without a new best, not after the 7 rounds that fit');
  ok(logs.some((m) => /window lane, rounds until ~420min \(2 A\/B\(s\).*stops after 2 round/.test(m)), 'the window lane and its plateau stop are logged');

  ({ fn } = await make({ windowH: 10, plateau: 0 }));
  r = await fn('h0:triton', 'HeadKernel', 2);
  ok(r.no_stop_s === H && r.max_no_improve === 7, 'window_max_no_improve=0 keeps the old search-to-the-deadline lane');

  ({ fn } = await make({ windowH: 4.5 }));
  r = await fn('m1', 'Milestone', 3);
  ok(r.deadline_epoch === NOW + 2.5 * H && !('budget' in r), 'under two rounds of window, a window lane is an ordinary lane');

  ({ fn } = await make({ windowH: 10, guards: false, budget: false }));
  ok(Object.keys(await fn('h0:triton', 'HeadKernel', 2)).length === 0, 'without a time budget, nothing is set');
  ({ fn } = await make({ windowH: 10, guards: false, budget: true }));
  r = await fn('h0:triton', 'HeadKernel', 2);
  ok(r.deadline_epoch === NOW + 10 * H && r.no_stop_s === 10 * H + 86400 && r.round_tail_s === 0
    && !('budget' in r) && !('max_no_improve' in r),
    'off AgentX with a time budget, windowAbs is ignored and the lane stops at the final reserve');
  ({ fn } = await make({ windowH: 10, guards: false, budget: true, clock: false }));
  ok((await fn('h0:triton', 'HeadKernel', 2)) === null,
    'off AgentX with a time budget, an unreadable clock pauses the lane instead of omitting the deadline');
  ({ fn } = await make({ windowH: 10, clock: false }));
  ok(Object.keys(await fn('h0:triton', 'HeadKernel', 2)).length === 0, 'an unreadable clock sets no deadline');

  const mile = src.indexOf('const mileWindowAbs = ');
  ok(mile !== -1 && src.slice(mile, src.indexOf('\n', mile)).includes('KERNEL_EXTRACT_ON && !kernelQueue.length ? cands.length : 0')
    && src.includes("String(c.short_name || ext.op_kind || 'milestone'), mileWindowAbs)"),
  'a milestone batch that empties the prepared queue runs window lanes owing one A/B per candidate');

  // kernel_lane.js side: each pre-round clock read is seconds left before the deadline.
  const laneSrc = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'kernel_lane.js'), 'utf8');
  const tailStart = laneSrc.indexOf('const ROUND_TAIL_S = ');
  const tailEnd = laneSrc.indexOf('\n}\n', laneSrc.indexOf('function roundWouldOutlastTail('));
  ok(tailStart !== -1 && tailEnd > tailStart, 'the round-tail guard is located in kernel_lane.js');
  const tailSrc = laneSrc.slice(tailStart, tailEnd + 3);
  const lane = (A) => new Function('A', `${tailSrc}
    return { check: roundWouldOutlastTail, longest: () => longestRoundS };`)(A);
  const M = 60;
  let g = lane({ round_tail_s: H });
  ok(!g.check(284 * M), 'the first round starts: none has finished');
  ok(!g.check(216 * M), 'after a 68 min round, a round starts with 216 min left');
  ok(!g.check(93 * M) && g.longest() === 123 * M,
    'after a 123 min round, a round starts with 93 min left: it would end within the hour past the deadline');
  ok(g.check(25 * M), 'with 25 min left, a 123 min round would run 98 min past the deadline: no round starts');
  g = lane({ round_tail_s: H });
  g.check(200 * M); g.check(Infinity);
  ok(!g.check(10 * M) && g.longest() === 0, 'an unreadable clock read neither stops a round nor counts as one');
  for (const A of [{}, { round_tail_s: 'x' }, { round_tail_s: -5 }]) {
    g = lane(A);
    g.check(300 * M); g.check(100 * M);
    ok(!g.check(1 * M), `without a valid round_tail_s (${JSON.stringify(A)}), any round may start before the deadline`);
  }
  const hard = laneSrc.indexOf('// --- (0) HARD STOP');
  const preRound = laneSrc.slice(hard, laneSrc.indexOf('round++;', hard));
  ok(hard !== -1 && /if \(left <= 0\) \{[\s\S]*?break;\s*\}\s*if \(roundWouldOutlastTail\(left\)\) \{[\s\S]*?deadlineHit = true;[\s\S]*?break;/.test(preRound),
    'the lane checks the tail after the deadline, before a round starts');

  console.log(failures === 0 ? '\nPASS: the last lanes spend the window without outlasting it, every other lane is unchanged.' : `\nFAILED: ${failures} assertion(s).`);
  process.exit(failures === 0 ? 0 : 1);
})();
