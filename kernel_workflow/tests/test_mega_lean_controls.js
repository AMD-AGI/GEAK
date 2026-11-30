#!/usr/bin/env node
// mode=mega efficiency controls: a lane gets an investment floor before the Planner may park it, a
// deadline_epoch run spends wall-clock time, a continuing lane's author keeps most of the turn, and the
// author's own slower-than-frozen construction checkpoint does not pay for a score Verify.
'use strict';
const fs = require('fs');
const path = require('path');
const src = fs.readFileSync(path.join(__dirname, '..', 'kernel_lane.js'), 'utf8');
const lead = fs.readFileSync(path.join(__dirname, '..', 'roles', '_fragments', 'tech_lead_mega.md'), 'utf8');
const eng = fs.readFileSync(path.join(__dirname, '..', 'roles', '_fragments', 'engineer_mega.md'), 'utf8');
let failed = 0;
const ok = (cond, msg) => { console.log(`  ${cond ? 'ok' : 'FAIL'}: ${msg}`); if (!cond) failed += 1; };

console.log('# investment floor');
const floorSrc = src.match(/const MEGA_LANE_MIN_ATTEMPTS = [\s\S]*?\nconst megaParkAllowed = [^\n]*\n/)[0];
const floor = (args, budget) => new Function('A', 'BUDGET', `${floorSrc}
  return { min: MEGA_LANE_MIN_ATTEMPTS, allowed: megaParkAllowed };`)(args, budget);
{
  const f = floor({}, 12);
  ok(f.min === 6, 'the default floor is half the direction budget (12 -> 6)');
  ok(f.allowed({ attempts: 4 }) === false, 'a lane with 4 of 6 attempts cannot be parked by the Planner');
  ok(f.allowed({ attempts: 6 }) === true, 'a lane that reached the floor can be parked');
  ok(f.allowed(null) === true, 'an unknown lane is not protected');
  ok(floor({ mega_lane_min_attempts: 0 }, 12).allowed({ attempts: 0 }) === true, 'mega_lane_min_attempts=0 turns it off');
}
ok(/megaParkAllowed\(parked\)/.test(src) && /park of \$\{parkId\} refused/.test(src),
  'the Planner park path checks the floor and logs a refusal');
ok(/LANE_MIN_ATTEMPTS: MEGA_LANE_MIN_ATTEMPTS/.test(src) && /`LANE_MIN_ATTEMPTS` is an investment floor/.test(lead),
  'the Planner is told the floor');
ok(/function megaParkWipForPlannerLane[\s\S]*?\n\}\n/.exec(src)[0].indexOf('megaParkAllowed') < 0,
  'a topology park (the WIP cannot reach the target structure) is not held by the floor');

console.log('# a work-deficit park needs the hardware floor, not the current implementation');
ok(/Never use the\s+lane's CURRENT component time as that floor/.test(lead) &&
   /implementation defect to keep fixing, not a work deficit/.test(lead), 'rule 10(b) names the hardware floor');

console.log('# wall-clock time');
ok(/const wallLeft = DEADLINE_EPOCH \? await secondsLeft\(/.test(src) &&
   /MEGA_CLOCK_MS = Math\.max\(0, \(MEGA_TIME_BUDGET_S - wallLeft\) \* 1000\)/.test(src),
  'with deadline_epoch the mega clock is set from the real remaining time every round');

console.log('# author time and Verify');
ok(/turnBudgetS \* \(existing && Number\(existing\.attempts\) > 0 \? 0\.85 : 0\.60\)/.test(src),
  'a continuing lane gives its author 85% of the turn');
const slow = src.match(/const slowWip = ([\s\S]*?);\n/)[1];
const isSlow = (e) => new Function('eng', `return ${slow};`)(e);
ok(isSlow({ gpu_executed: true, candidate_status: 'authoring', absolute_score: 0.66 }) === true,
  'a measured 0.66x construction checkpoint skips score Verify');
ok(isSlow({ gpu_executed: true, candidate_status: 'runnable', absolute_score: 1.05 }) === false,
  'a checkpoint the author measured faster than frozen is verified');
ok(isSlow({ gpu_executed: false, candidate_status: 'authoring', absolute_score: 0.5 }) === false &&
   isSlow({ gpu_executed: true, candidate_status: 'authoring' }) === false,
  'an unmeasured checkpoint is never skipped on the author\'s word');
ok(/const shouldVerify = !slowWip && /.test(src) && /claim_complete === true\) \|\| slowWip;/.test(src),
  'the skip removes the Verify call and still counts as runtime evidence for the stall counter');
ok(/Use the budget: keep the measure -> fix loop going/.test(eng), 'the engineer is told to use its budget');

console.log(failed ? `\nFAIL: ${failed}` : '\nall passed');
process.exit(failed ? 1 : 0);
