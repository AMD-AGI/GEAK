#!/usr/bin/env node
// Regression guard for the wall-clock budget -> final reserve contract (no GPU, no model needed).
//
// Hyperloom #1202 round 2: three 20260823 sessions burned their whole budget and shipped NO final
// report despite a configured reserve. Two defects, both pinned here:
//
//   1. ELAPSED_MS under-counted -- a self-rearming setTimeout chain compounds scheduler lateness, so
//      remainingMs() reported time the run did not have.
//   2. The Finalize-gate had no wall-clock bound: its drain loop boots a server and benches two legs
//      per iteration, unbounded. That loop is where all three runs were SIGKILLed.
//
// The clock is EXTRACTED from the real source and run against a virtual scheduler that injects
// lateness; a reimplementation here would pass while the shipped code drifted. The Finalize-gate is
// checked structurally (200 lines of async orchestration, not executable standalone).
//
// Run:  node e2e_workflow/scripts/test_time_budget_reserve.js
'use strict';
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..', '..'); // .../GEAK
const WORKFLOW = path.join(ROOT, 'e2e_workflow', 'e2e_workflow.js');

let failures = 0;
const ok = (cond, msg) => { if (!cond) { console.error('  FAIL:', msg); failures++; } else console.log('  ok:', msg); };

const src = fs.readFileSync(WORKFLOW, 'utf8');

// ---------------------------------------------------------------- virtual scheduler
// Fires timers in due order, each LATE by `lateness` ms. Timers armed inside a callback are relative
// to the (already late) virtual now -- which is precisely how a self-rearming chain accumulates drift.
function runVirtualClock(arm, { horizonMs, lateness }) {
  let now = 0, seq = 0;
  const pending = [];
  const setTimeout_ = (fn, delay) => {
    pending.push({ due: now + Math.max(0, delay | 0), seq: seq++, fn });
    return { unref() {} };
  };
  const elapsed = arm(setTimeout_);
  const samples = [];
  for (;;) {
    let best = -1;
    for (let i = 0; i < pending.length; i++) {
      if (best === -1 || pending[i].due < pending[best].due
        || (pending[i].due === pending[best].due && pending[i].seq < pending[best].seq)) best = i;
    }
    if (best === -1) break;
    const t = pending.splice(best, 1)[0];
    now = t.due + lateness;          // the callback runs LATE
    if (now > horizonMs) break;
    t.fn();
    samples.push({ wall: now, elapsed: elapsed() });
  }
  return { samples, finalWall: now, finalElapsed: elapsed() };
}

// The shipped ladder, lifted verbatim out of e2e_workflow.js.
const cStart = src.indexOf('let ELAPSED_MS = 0;');
const cEnd = src.indexOf('const remainingMs =');
ok(cStart !== -1 && cEnd !== -1 && cStart < cEnd, 'elapsed-clock block located in e2e_workflow.js');
if (failures) process.exit(1);
const clockSrc = src.slice(cStart, cEnd);
const armShipped = (TIME_BUDGET_MS) => (setTimeout) => new Function(
  'TIME_BUDGET_MS', 'setTimeout',
  `${clockSrc}\nreturn () => ELAPSED_MS;`)(TIME_BUDGET_MS, setTimeout);

// The PRE-FIX clock, kept only as the counter-example this test discriminates against.
const armChain = (TIME_BUDGET_MS) => (setTimeout) => {
  let ELAPSED_MS = 0;
  const CLOCK_TICK_MS = 60000;
  const arm = () => { const t = setTimeout(tick, CLOCK_TICK_MS); if (t && t.unref) t.unref(); };
  const tick = () => { ELAPSED_MS += CLOCK_TICK_MS; arm(); };
  if (TIME_BUDGET_MS != null) arm();
  return () => ELAPSED_MS;
};

const H = 12 * 3600 * 1000;          // 12h budget: the real Hyperloom KERNEL-phase shape
const LATE = 5000;                   // 5s of scheduler lag per rung on a saturated event loop

console.log('\n# the clock tracks real time under scheduler lateness');
const shipped = runVirtualClock(armShipped(H), { horizonMs: H, lateness: LATE });
const chain = runVirtualClock(armChain(H), { horizonMs: H, lateness: LATE });

const worst = (r) => r.samples.reduce((m, s) => Math.max(m, s.wall - s.elapsed), 0);
const shippedDrift = worst(shipped), chainDrift = worst(chain);
ok(shippedDrift <= 60000 + LATE + 1,
  `absolute ladder stays within one step+lag of real time (worst under-count ${Math.round(shippedDrift / 1000)}s)`);
ok(chainDrift > 30 * 60000,
  `the pre-fix chain compounds to >30min of under-count (${Math.round(chainDrift / 60000)}min) -- ` +
  'this is what spent the reserve');
ok(shippedDrift * 20 < chainDrift, 'ladder drift is more than an order of magnitude below the chain');

console.log('\n# the clock reaches the end of the budget');
// remainingMs() must actually be able to hit 0, or the deadline guards never trip.
const toEnd = runVirtualClock(armShipped(H), { horizonMs: H + 10 * 60000, lateness: LATE });
ok(toEnd.finalElapsed >= H, `ELAPSED_MS reaches the full budget (${Math.round(toEnd.finalElapsed / 60000)}min >= ${H / 60000}min)`);

console.log('\n# an absurd budget cannot flood the event loop with timers');
let armed = 0;
new Function('TIME_BUDGET_MS', 'setTimeout', `${clockSrc}\nreturn () => ELAPSED_MS;`)(
  400 * 24 * 3600 * 1000, () => { armed++; return { unref() {} }; });
ok(armed <= 2049, `a 400-day budget arms ${armed} rungs, not ${Math.round(400 * 24 * 60)}`);

console.log('\n# the default reserve is one hour');
// Pinned because it has already been moved twice (3600 -> 3000 -> 3600). Large models spend the final
// phase mostly waiting on server boots, and a p75-sized reserve is what left three of them with no report.
{
  const rStart = src.indexOf('const FINAL_RESERVE_CAP_FRAC');
  const rSrc = src.slice(rStart, src.indexOf('const TIME_BUDGET_EFFECTIVE_MS', rStart));
  const reserveFor = (TIME_BUDGET_MS, A) => new Function('TIME_BUDGET_MS', 'A',
    `${rSrc}\nreturn FINAL_RESERVE_MS;`)(TIME_BUDGET_MS, A);
  ok(reserveFor(12 * 3600 * 1000, {}) === 60 * 60000,
    'a 12h budget reserves the full 60min default (the 20% cap does not bind)');
  ok(reserveFor(3 * 3600 * 1000, {}) === Math.floor(0.2 * 3 * 3600 * 1000),
    'below a 5h budget the 20% cap binds instead of the default (3h -> 36min)');
  ok(reserveFor(12 * 3600 * 1000, { final_reserve_s: 5400 }) === 90 * 60000,
    'GEAK_FINAL_RESERVE_S still widens it, up to the same 20% cap');
  ok(reserveFor(12 * 3600 * 1000, { final_reserve_s: 19800 }) === Math.floor(0.2 * 12 * 3600 * 1000),
    'a reserve wider than 20% of the budget is still capped by default');
  ok(reserveFor(16 * 3600 * 1000, { final_reserve_s: 19800, final_reserve_cap_frac: 0.4 }) === 19800 * 1000,
    'GEAK_FINAL_RESERVE_CAP_FRAC raises the cap for a final phase that needs longer legs');
  ok(reserveFor(12 * 3600 * 1000, { final_reserve_s: 40000, final_reserve_cap_frac: 0.9 }) === 0.5 * 12 * 3600 * 1000,
    'the cap itself is clamped to half the budget, so the search keeps the other half');
  ok(reserveFor(3 * 3600 * 1000, { final_reserve_cap_frac: 'junk' }) === Math.floor(0.2 * 3 * 3600 * 1000),
    'a junk cap falls back to the 20% default');
}

console.log('\n# a trace replay reserves what its own final phase costs');
// Finalize benches one 900s search leg and Validate two canonical 3600s legs, each behind a boot and
// the replay's own warmup and drain: about four hours, against a one-hour default. The GLM-5.2 HL+GEAK
// run only had room for it because its operator set an 8h reserve by hand.
{
  const rStart = src.indexOf('const FINAL_RESERVE_CAP_FRAC');
  const rSrc = src.slice(rStart, src.indexOf('const TIME_BUDGET_EFFECTIVE_MS', rStart));
  const reserve = (TIME_BUDGET_MS, A) => new Function('TIME_BUDGET_MS', 'A',
    `${rSrc}\nreturn { FINAL_RESERVE_MS, AGENTX_FINAL_PHASE_MS, AGENTX_PRE_FINAL_MIN_MS, AGENTX_MIN_BUDGET_MS,
      RESERVE_IS_AGENTX };`)(TIME_BUDGET_MS, A);
  const HR = 3600 * 1000, MN = 60000;
  const AX = { workload_kind: 'agentx_trace_replay' };
  const ax12 = reserve(12 * HR, AX);
  ok(ax12.AGENTX_FINAL_PHASE_MS === 235 * MN && ax12.FINAL_RESERVE_MS === 235 * MN,
    'a 12h AgentX budget reserves 235min (one 900s and two 3600s legs at +20min each, plus 40min), not 60min');
  ok(reserve(70920 * 1000, { ...AX, final_reserve_s: 28800, final_reserve_cap_frac: 0.45 }).FINAL_RESERVE_MS === 28800 * 1000,
    'a wider reserve the operator configured is kept (GEAK_FINAL_RESERVE_S=28800 on a 19h42m budget)');
  // The run's minimum: Setup's baseline leg (+10min), one A/B on the search window (the KB warm start's)
  // and the final phase. Any budget that holds it gives the final phase its whole cost.
  ok(ax12.AGENTX_PRE_FINAL_MIN_MS === (600 + 4800 + 2 * 2100 + 600) * 1000 && ax12.AGENTX_MIN_BUDGET_MS === 405 * MN,
    "the minimum is Setup's leg (90min), one A/B (80min) and the final phase (235min): 405min, 6h45m");
  ok(reserve(405 * MN, AX).FINAL_RESERVE_MS === 235 * MN && reserve(7 * HR, AX).FINAL_RESERVE_MS === 235 * MN,
    'a budget at the minimum, or 7h, still reserves the whole final phase');
  ok(reserve(6 * HR, AX).FINAL_RESERVE_MS === 190 * MN,
    'under it, Setup and that A/B keep their 170min and the final phase gets the rest (6h -> 190min)');
  ok(reserve(3 * HR, AX).FINAL_RESERVE_MS === 36 * MN,
    'a budget that cannot even hold Setup and one A/B keeps the configured reserve (20% of 3h)');
  ok(/\(TIME_BUDGET_MS < AGENTX_MIN_BUDGET_MS\s*\? ' WARNING: the budget is under it, so this run may not return a validated gain/.test(src),
    'the startup log warns on a budget under the minimum');
  ok(reserve(12 * HR, { workload_spec: { kind: 'agentx_trace_replay', duration_s: 1800, geak_loop_duration_s: 600 } })
    .AGENTX_FINAL_PHASE_MS === (2400 + 1800 + 2 * 3000) * 1000, 'it follows the windows the run declares');
  ok(reserve(24 * HR, { ...AX, validation_measurement_mode: 'isolated_server', validation_replicas: 3 })
    .FINAL_RESERVE_MS === (2400 + 2100 + 6 * 4800) * 1000, 'isolated validation counts every fresh server: six legs');
  ok(reserve(12 * HR, { ...AX, agentx_leg_overhead_s: 600 }).AGENTX_FINAL_PHASE_MS === (2400 + 1500 + 2 * 4200) * 1000,
    'agentx_leg_overhead_s sizes the boot, warmup and drain of every leg');
  ok(reserve(null, AX).FINAL_RESERVE_MS === null, 'no time_budget_s => no reserve, as before');
  const SYNTHETIC = [{}, { workload_kind: 'synthetic' }, { workload_spec: { kind: 'synthetic' } },
    { workload_kind: 'synthetic', state: { workload_spec: { kind: 'agentx_trace_replay' } } }];
  ok(SYNTHETIC.every((A) => [3, 5, 12, 24].every((h) => {
    const r = reserve(h * HR, A);
    return !r.RESERVE_IS_AGENTX && r.AGENTX_FINAL_PHASE_MS === 0
      && r.FINAL_RESERVE_MS === Math.min(3600 * 1000, Math.floor(h * HR * 0.2));
  })), 'every other workload keeps exactly the reserve it had');

  // The declaration is evaluated after the reserve, so the reserve resolves AgentX from the raw args;
  // run the real declaration beside it so the two can never disagree about what this run is.
  const dStart = src.indexOf('const WORKLOAD_SPEC =');
  const dEnd = src.indexOf('\n', src.indexOf('const AGENTX = IS_AGENTX'));
  const declared = (A) => new Function('A', `${src.slice(dStart, dEnd)}\nreturn { IS_AGENTX, AGENTX };`)(A);
  const SHAPES = [...SYNTHETIC, AX, { workload_spec: { kind: 'agentx_trace_replay', duration_s: 1800 } },
    { state: { workload_spec: { kind: 'agentx_trace_replay', geak_loop_duration_s: 600 } } },
    { workload_kind: 'agentx_trace_replay', state: { workload_spec: { kind: 'agentx_trace_replay', duration_s: 1800 } } },
    { workload_kind: 'agentx_trace_replay', workload_spec: 'junk' }];
  const disagree = SHAPES.filter((A) => {
    const d = declared(A), r = reserve(12 * HR, A);
    if (d.IS_AGENTX !== r.RESERVE_IS_AGENTX) return true;
    return d.IS_AGENTX && (r.AGENTX_FINAL_PHASE_MS !==
      1000 * (2400 + (d.AGENTX.geak_loop_duration_s + 1200) + 2 * (d.AGENTX.duration_s + 1200))
      || r.AGENTX_PRE_FINAL_MIN_MS !==
      1000 * (600 + (d.AGENTX.duration_s + 1200) + 2 * (d.AGENTX.geak_loop_duration_s + 1200) + 600));
  });
  ok(disagree.length === 0,
    `the reserve resolves AgentX and its windows exactly as the declaration does (${JSON.stringify(disagree)})`);
}

console.log("\n# a trace replay's Finalize benches only the leg the reserve holds for it");
// Told nothing, the integrator of a 9h GLM-5.2 run also benched the bundle on the canonical window
// (+1h08m, past the reserve) so its claim could be held against Validate's canonical legs. The Director
// is told instead that a search-window claim is not comparable with its own legs.
{
  const nStart = src.indexOf('function agentxFinalizeNote()');
  const nEnd = src.indexOf('function correctnessEnvBlock(', nStart);
  ok(nStart !== -1 && nEnd > nStart, 'the final-phase notes are located');
  const dStart = src.indexOf('const WORKLOAD_SPEC =');
  const dEnd = src.indexOf('\n', src.indexOf('const AGENTX = IS_AGENTX'));
  const notes = (A) => {
    const d = new Function('A', `${src.slice(dStart, dEnd)}\nreturn { IS_AGENTX, AGENTX };`)(A);
    return new Function('IS_AGENTX', 'AGENTX',
      `${src.slice(nStart, nEnd)}\nreturn { agentxFinalizeNote, agentxClaimNote };`)(d.IS_AGENTX, d.AGENTX);
  };
  const ax = notes({ workload_kind: 'agentx_trace_replay' });
  const fin = ax.agentxFinalizeNote();
  ok(/ONE leg on the 900s search window/.test(fin) && /Do NOT also bench the bundle on the 3600s canonical window/.test(fin),
    'Finalize benches one 900s search leg and never the 3600s canonical window');
  ok(/Omit throughput_speedup/.test(fin), 'and leaves out a speedup taken against the canonical baseline');
  const claim = ax.agentxClaimNote(104.48, 113.325);
  ok(/comes from 900s search legs/.test(claim) && /than your 3600s legs/.test(claim) && /drop both claim conditions/.test(claim),
    'Validate is told a search-window claim is not comparable with its canonical legs');
  const director = fs.readFileSync(path.join(ROOT, 'e2e_workflow', 'roles', 'director.md'), 'utf8');
  ok(director.includes('within the noise band of the claim') && director.includes('lower than the claim by more than the band'),
    'the two claim conditions it drops are the ones roles/director.md step 4 states');
  ok(ax.agentxClaimNote(113.325, 113.325) === '' && ax.agentxClaimNote(0, 113.325) === ''
    && ax.agentxClaimNote(undefined, 113.325) === '',
  'a claim that is the canonical baseline itself, or no claim, keeps the usual checks');
  const declaredWindows = notes({ workload_spec: { kind: 'agentx_trace_replay', duration_s: 1800, geak_loop_duration_s: 600 } });
  ok(/ONE leg on the 600s search window/.test(declaredWindows.agentxFinalizeNote())
    && /than your 1800s legs/.test(declaredWindows.agentxClaimNote(90, 100)), 'both follow the windows the run declares');
  const fixed = notes({});
  ok(fixed.agentxFinalizeNote() === '' && fixed.agentxClaimNote(150, 100) === '',
    'a fixed-ISL/OSL run gets byte-identical Finalize and Validate prompts');
  const finalBlock = src.slice(src.indexOf("if (want('final')) {"));
  ok(finalBlock.includes("roleAgent('e2e_integrator', 'finalize', 'Assemble the final overlay + patch + launch script bundle.' + agentxFinalizeNote(),"),
    'the Finalize prompt carries its note');
  ok(/roleAgent\('director', 'validate', '[^']*' \+\s*agentxClaimNote\(finalTput, BASELINE_TPUT\)/.test(finalBlock),
    'and the Validate prompt carries the note on the claim it is handed');
}

console.log('\n# a trace replay skips only a Validate that has nothing to measure or no time to return a number');
// Validate benches the stock and the final bundle on the canonical window. A run that adopted nothing
// hands it the stock bundle twice, which Setup already measured there; with less time left than those
// two timed windows, the run is stopped before it can return a number. Every other Validate runs.
{
  const slice = (from, to) => src.slice(src.indexOf(from), src.indexOf(to, src.indexOf(from)));
  const helpersSrc = [
    slice('const FINAL_RESERVE_CAP_FRAC', 'const TIME_BUDGET_EFFECTIVE_MS'),
    src.slice(src.indexOf('const WORKLOAD_SPEC ='), src.indexOf('\n', src.indexOf('const AGENTX = IS_AGENTX'))),
    slice('function agentxFinalizeNote()', 'function correctnessEnvBlock('),
    'return { agentxAdoptedNothing, agentxValidateSkip, AGENTX_VALIDATE_WINDOWS_MS };',
  ].join('\n');
  const helpersFor = (A) => new Function('A', 'TIME_BUDGET_MS', helpersSrc)(A, 12 * 3600 * 1000);
  const MN = 60000;
  const AX = { workload_kind: 'agentx_trace_replay' };
  const ax = helpersFor(AX);
  const SETUP = { flags: '--max-num-seqs 64', env: 'VLLM_USE_V1=1', overlay: '' };
  const stock = { setup: SETUP, accepted: 0, tput: 113.325, baseline: 113.325, ...SETUP };
  ok(ax.agentxAdoptedNothing(stock), "nothing accepted, and the carried number and config still Setup's: the stock bundle");
  const adoptions = { accepted: 1, tput: 113.9, flags: '--max-num-seqs 128', env: 'VLLM_USE_V1=1 X=1', overlay: '/eval/overlay/kb' };
  const missed = Object.keys(adoptions).filter((k) => ax.agentxAdoptedNothing({ ...stock, [k]: adoptions[k] }));
  ok(missed.length === 0, `any single adoption makes it a changed bundle (missed: ${JSON.stringify(missed)})`);
  ok(!ax.agentxAdoptedNothing({ ...stock, setup: null }) && !ax.agentxAdoptedNothing({ ...stock, tput: 0, baseline: 0 }),
    'so does a run that did not run Setup itself, or got no baseline from it');
  ok(!helpersFor({}).agentxAdoptedNothing(stock), 'and a fixed-ISL/OSL run never takes this path');
  ok(ax.AGENTX_VALIDATE_WINDOWS_MS === 120 * MN, "Validate's two 3600s windows, with no boot at all, take 120min");
  ok(ax.agentxValidateSkip(true, 600 * MN) === 'final_is_baseline', 'the stock bundle is not re-measured, however much time is left');
  ok(ax.agentxValidateSkip(false, 121 * MN) === '' && ax.agentxValidateSkip(false, 119 * MN) === 'no_time',
    'a changed bundle is validated with 121min left; with 119min it is not started');
  ok(ax.agentxValidateSkip(false, Infinity) === '', 'without time_budget_s it is always attempted');
  const declared = helpersFor({ workload_spec: { kind: 'agentx_trace_replay', duration_s: 1800 } });
  ok(declared.agentxValidateSkip(false, 61 * MN) === '' && declared.agentxValidateSkip(false, 59 * MN) === 'no_time',
    'the bar follows the canonical window the run declares (1800s: 60min)');
  ok(helpersFor({ ...AX, validation_measurement_mode: 'isolated_server', validation_replicas: 3 })
    .AGENTX_VALIDATE_WINDOWS_MS === 360 * MN, 'an isolated validation counts every fresh server: six windows, 360min');
  const fixed = helpersFor({});
  ok(fixed.agentxValidateSkip(true, 0) === '' && fixed.agentxValidateSkip(false, 0) === '',
    'a fixed-ISL/OSL run always attempts Validate');

  // Wired where it decides: Setup records the config its baseline was measured on; the stock bundle's
  // number replaces Finalize's search leg before the final-pair gate and Report read it; and a skipped
  // Validate is neither fenced nor dispatched.
  const setupAt = src.indexOf('SETUP_CONFIG = {');
  ok((src.match(/^\s*SETUP_CONFIG = /mg) || []).length === 1
    && /curOverlay = INIT_BASE_OVERLAY;\s*SETUP_CONFIG = \{ flags: curFlags, env: curEnv, overlay: curOverlay \};/.test(src)
    && setupAt > src.indexOf("if (want('setup')) {") && setupAt < src.indexOf('// Load carried state from a prior phase invocation'),
  'SETUP_CONFIG is set in one place: the Setup branch, before any warm start or search');
  const fb = src.slice(src.indexOf("phase('Finalize');"));
  const at = (s) => fb.indexOf(s);
  ok(/agentxAdoptedNothing\(\{ setup: SETUP_CONFIG, accepted: allAccepted\.length, tput: curTput,\s*baseline: BASELINE_TPUT, flags: curFlags, env: curEnv, overlay: curOverlay \}\)/.test(fb)
    && at('finalTput = (finalize && finalize.final_throughput_tok_s) || curTput;') < at('if (adoptedNothing) finalTput = BASELINE_TPUT;')
    && at('if (adoptedNothing) finalTput = BASELINE_TPUT;') < at("requireE2EValidationCheckpoint('final/e2e_validation.json'")
    && at("requireE2EValidationCheckpoint('final/e2e_validation.json'") < at("phase('Report');"),
  "the stock bundle carries Setup's number into the final-pair gate, Report and Validate's claim");
  const vb = fb.slice(at("phase('Validate');"), at("label: 'director:validate'"));
  ok(/^phase\('Validate'\);\s*validateSkip = agentxValidateSkip\(adoptedNothing, remainingMs\(\)\);/.test(vb)
    && /\} else \{\s*await finalPhaseFence\('validate', 'Validate'\);\s*\}\s*validation = validateSkip \? null : await safeAgent\(\s*roleAgent\('director', 'validate', /.test(vb)
    && (src.match(/finalPhaseFence\('validate'/g) || []).length === 1,
  'a skipped Validate is neither fenced nor dispatched; one that runs gets the call it had');
  ok(/\n  finalFromAb = IS_AGENTX && !validatedOk && allAccepted\.length > 0;/.test(fb)
    && at('finalFromAb = ') > at('validatedOk = !!(validation'),
  'a trace replay that accepted a head or kernel and got no Validate number is marked once Validate is over');

  // The return, executed. With no Validate number, a trace replay whose A/B won hands run_e2e.py no
  // final and no speedup, so it publishes that A/B's own pair, never the search-over-canonical ratio;
  // its status keeps both KB writers from recording it.
  const rs = src.indexOf('  final_throughput_tok_s: validatedOk');
  const re = src.indexOf('  output_parity: validation ? validation.output_parity', rs);
  const vs = src.indexOf('function validationStatusOf() {');
  const ve = src.indexOf('\n}\n', vs) + 2;
  const ret = (b) => new Function('validatedOk', 'validation', 'finalFromAb', 'finalTput', 'finalSpeedup',
    'want', 'validateSkip', 'IS_AGENTX', `${src.slice(vs, ve)}\nreturn {\n${src.slice(rs, re)}};`)(
    !!b.validatedOk, b.validation || null, !!b.finalFromAb, b.finalTput, b.finalSpeedup,
    (p) => p !== 'final' || b.final !== false, b.validateSkip || '', !!b.agentx);
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  ok(rs !== -1 && re > rs && vs !== -1, "the return's final and status fields are located");
  ok(same(ret({ agentx: true, validateSkip: 'final_is_baseline', finalTput: 113.325, finalSpeedup: 1.0 }),
    { final_throughput_tok_s: 113.325, throughput_speedup: 1.0, validation_status: 'skipped_final_is_baseline' }),
  "the stock bundle returns Setup's number at 1.0x, so run_e2e.py reports no_gain");
  const noNumber = { final_throughput_tok_s: 0, throughput_speedup: 0, validation_status: 'flagged_no_number_used_carried_ab' };
  ok(same(ret({ agentx: true, validateSkip: 'no_time', finalFromAb: true, finalTput: 113.9, finalSpeedup: 1.005 }), noNumber)
    && same(ret({ agentx: true, finalFromAb: true, finalTput: 113.9, finalSpeedup: 1.005 }), noNumber),
  'a Validate skipped for time, or one that returned nothing, hands back no pair and a flagged status');
  ok(ret({ agentx: true, finalFromAb: true, finalTput: 113.9, finalSpeedup: 1.005,
    validation: { validation_status: 'final_bench_failed', director_verified_throughput_tok_s: 0 } })
    .validation_status === 'final_bench_failed_no_number_used_carried_ab',
  "a Director that answered without a number keeps its own word in the status, as before");
  ok(same(ret({ agentx: true, finalTput: 108.2, finalSpeedup: 0.955 }),
    { final_throughput_tok_s: 108.2, throughput_speedup: 0.955, validation_status: 'flagged_no_number_used_carried_ab' }),
  'a config-only run keeps the number it carried, flagged');
  const verified = { validation_status: 'validated_win', director_verified_throughput_tok_s: 119.0 };
  ok(same(ret({ agentx: true, validatedOk: true, validation: verified, finalTput: 113.9, finalSpeedup: 1.0024 }),
    { final_throughput_tok_s: 119.0, throughput_speedup: 1.0024, validation_status: 'validated_win' }),
  "a measured Validate is returned exactly as before");
  const before = (b) => ({
    final_throughput_tok_s: b.validatedOk ? b.validation.director_verified_throughput_tok_s : b.finalTput,
    throughput_speedup: b.finalSpeedup,
    validation_status: b.validatedOk ? b.validation.validation_status
      : (b.validation ? `${b.validation.validation_status || 'flagged'}_no_number_used_carried_ab`
        : (b.final !== false ? 'unknown' : 'phase_partial')),
  });
  const FIXED = [{ finalTput: 900, finalSpeedup: 1.1 }, { finalTput: 900, finalSpeedup: 1.1, final: false },
    { finalTput: 900, finalSpeedup: 1.1, validation: { validation_status: 'flagged', director_verified_throughput_tok_s: 0 } },
    { finalTput: 900, finalSpeedup: 1.1, validation: {} },
    { validatedOk: true, validation: { validation_status: 'validated_win', director_verified_throughput_tok_s: 950 },
      finalTput: 900, finalSpeedup: 1.15 }];
  ok(FIXED.every((b) => same(ret(b), before(b))), 'a fixed-ISL/OSL run returns exactly what it returned before');
  ok(/log\(`COMPLETE\.[^;]*, status \$\{validationStatusOf\(\)\}/.test(src),
    'the COMPLETE line prints the status the run returns, so a skipped Validate no longer reads "status ?"');
}

console.log("\n# a trace replay keeps a same-window win for Validate, whatever the canonical baseline reads");
// A trace replay's integrate A/B read +8.119% on the 900s window (ref 70.257, cand 75.962) while curTput
// was still Setup's 3600s 85.608. The absolute check dropped the win, so nothing was adopted and Validate
// was skipped as final_is_baseline: the canonical A/B that could judge the win never ran.
{
  const slice = (from, to) => src.slice(src.indexOf(from), src.indexOf(to, src.indexOf(from)));
  const helpersSrc = [
    slice('const FINAL_RESERVE_CAP_FRAC', 'const TIME_BUDGET_EFFECTIVE_MS'),
    src.slice(src.indexOf('const WORKLOAD_SPEC ='), src.indexOf('\n', src.indexOf('const AGENTX = IS_AGENTX'))),
    slice('function agentxFinalizeNote()', 'function correctnessEnvBlock('),
    'return { agentxAdoptedNothing, agentxValidateSkip, beatsCurTput };',
  ].join('\n');
  const helpersFor = (A) => new Function('A', 'TIME_BUDGET_MS', helpersSrc)(A, 12 * 3600 * 1000);
  const ax = helpersFor({ workload_kind: 'agentx_trace_replay' }), fixed = helpersFor({});
  const win = { gate: 'accepted', ab_complete: true, output_parity: 'pass',
    ref_med: 70.257, cand_med: 75.962, e2e_throughput_tok_s: 75.962, e2e_delta_pct: 8.119 };
  ok(ax.beatsCurTput(win, 85.608), 'an accepted same-window win is kept though its search-window number is below the canonical baseline');
  // A sub-threshold result on the same window: +0.4%, below the 0.5% band, so the integrator says `stack`.
  const stack = { ...win, gate: 'stack', ref_med: 75.1, cand_med: 75.4, e2e_throughput_tok_s: 75.4, e2e_delta_pct: 0.399 };
  ok(ax.beatsCurTput(stack, 85.608) && ax.beatsCurTput({ ...stack, cand_med: 75.1 }, 85.608),
    'a stack result that did not lose to its own same-window reference is kept, whatever the carried number');
  ok(!ax.beatsCurTput({ ...stack, cand_med: 75.0 }, 85.608)
    && !ax.beatsCurTput({ ...stack, ref_med: null, cand_med: null }, 85.608)
    && !ax.beatsCurTput({ gate: 'stack', e2e_throughput_tok_s: 85.7 }, 85.608),
    'and one that lost to that reference, or whose A/B has no medians, is not');
  ok(!fixed.beatsCurTput(win, 85.608) && fixed.beatsCurTput({ ...win, e2e_throughput_tok_s: 85.7 }, 85.608)
    && !fixed.beatsCurTput({ ...win, e2e_throughput_tok_s: 85.608 }, 85.608)
    && !fixed.beatsCurTput(stack, 85.608) && fixed.beatsCurTput({ ...stack, e2e_throughput_tok_s: 85.7 }, 85.608),
  'a fixed-ISL/OSL run keeps the absolute check exactly, for stack results too');
  const SETUP = { flags: '--max-running-requests 16', env: '', overlay: '' };
  const kept = { setup: SETUP, accepted: 1, tput: 75.962, baseline: 85.608, ...SETUP };
  ok(ax.agentxValidateSkip(ax.agentxAdoptedNothing(kept), 121 * 60000) === '',
    "so the kept win reaches Validate's canonical A/B");
  ok(ax.agentxValidateSkip(ax.agentxAdoptedNothing({ ...kept, accepted: 0, tput: 85.608 }), 600 * 60000) === 'final_is_baseline',
    'and a run that kept nothing still skips it');
  const sites = src.match(/integAccepted\([^;{]*&& beatsCurTput\(integ2?, curTput\)/g) || [];
  const outside = src.replace(/function beatsCurTput\([\s\S]*?\n\}\n/, '');
  ok(sites.length === 7 && !/e2e_throughput_tok_s > curTput/.test(outside),
    `all seven banking sites (incl. a region built on its head's winner) apply it after integAccepted, and none compares with curTput itself (${sites.length} found)`);
}

console.log('\n# the reserve boundary is armed and gates the Finalize-gate');
ok(/let TIME_FINAL_DEADLINE_HIT = false;/.test(src), 'TIME_FINAL_DEADLINE_HIT exists');
ok(/TIME_FINAL_DEADLINE_HIT = true;/.test(src) && /}, TIME_BUDGET_EFFECTIVE_MS\);/.test(src),
  'it is armed by an absolute timer at TIME_BUDGET_EFFECTIVE_MS (budget minus reserve)');

// The drain loop is the exact code that ran for 3-4h past the deadline in all three sessions. Its
// deadline check must come BEFORE the shift()/integrate work, every iteration -- not once on entry.
const gate = src.indexOf("if (want('final'))");
ok(gate !== -1, "Finalize-gate located");
const loop = src.indexOf('while (pendingIntegrations.length)', gate);
ok(loop !== -1 && loop > gate, 'pendingIntegrations drain loop located inside the gate');
const body = src.slice(loop, src.indexOf('runIntegrateBothLegs', loop));
ok(/TIME_FINAL_DEADLINE_HIT/.test(body) && /\bbreak;/.test(body),
  'the drain loop breaks on TIME_FINAL_DEADLINE_HIT before reaching runIntegrateBothLegs');
ok(src.slice(gate, loop).includes('TIME_FINAL_DEADLINE_HIT'),
  'the gate is also skipped wholesale when the reserve has already begun');
// Deferred, not discarded: the caller must still see the unfinished A/Bs.
ok(/pending_integrations/.test(src.slice(gate, loop + 4000)),
  'unfinished A/Bs are surfaced to the caller rather than dropped');

console.log('\n# the per-agent reserve cap is waived by POSITION, not by a self-reported label');
// The round-2 hole: agentTimeoutFor() exempted opts.phase in ['Finalize','Report','Validate'], and the
// Finalize-GATE tags its agents 'Finalize' too -- so optimization work inherited the exemption and ran
// unbounded. A self-reported label fails OPEN. Executed, not grepped: lifted from the real source.
const aStart = src.indexOf('let FINAL_PHASE_STARTED = false;');
const aEnd = src.indexOf('\n}', src.indexOf('function agentTimeoutFor')) + 2;
ok(aStart !== -1 && aEnd > aStart, 'agentTimeoutFor located');
const mk = (TIME_BUDGET_MS, ELAPSED_MS) => new Function(
  'TIME_BUDGET_MS', 'AGENT_TIMEOUT_MS', 'FINAL_RESERVE_MS', 'remainingMs',
  `${src.slice(aStart, aEnd)}
   return { agentTimeoutFor, enterFinalPhase: () => { FINAL_PHASE_STARTED = true; } };`)(
  TIME_BUDGET_MS, 2 * 3600 * 1000, 60 * 60000, () => Math.max(0, TIME_BUDGET_MS - ELAPSED_MS));

const RESERVE = 60 * 60000, AGENT_MAX = 2 * 3600 * 1000;
// 40min left of a 12h budget: less than the 60min reserve, so a capped agent floors at 2min.
const near = mk(H, H - 40 * 60000);
ok(near.agentTimeoutFor() === 120000,
  'before the final phase, an agent floors at 2min near the deadline — no caller can opt out');
near.enterFinalPhase();
ok(near.agentTimeoutFor() === AGENT_MAX,
  'once phase(\'Finalize\') has actually run, the cap lifts — the final phase owns the reserve');

// Mid-run the cap is the real remaining-minus-reserve, not the flat AGENT_TIMEOUT_MS.
const mid = mk(H, 10 * 3600 * 1000);
ok(mid.agentTimeoutFor() === AGENT_MAX - RESERVE,
  'with 2h left an agent gets 2h minus the 60min reserve, not a flat 2h');

// No budget => the feature is inert and every agent keeps the plain timeout.
const noBudget = new Function('TIME_BUDGET_MS', 'AGENT_TIMEOUT_MS', 'FINAL_RESERVE_MS', 'remainingMs',
  `${src.slice(aStart, aEnd)}\nreturn agentTimeoutFor;`)(null, AGENT_MAX, null, () => Infinity);
ok(noBudget() === AGENT_MAX, 'no time_budget_s => byte-identical to a build without the feature');

// The flag must be granted in exactly ONE place, and that place must be the final phase entry.
ok((src.match(/FINAL_PHASE_STARTED = true/g) || []).length === 1,
  'the exemption is granted in exactly one place');
const grant = src.indexOf('FINAL_PHASE_STARTED = true');
ok(src.slice(grant, grant + 200).includes("phase('Finalize')"),
  "it is granted immediately before phase('Finalize'), so position is what decides");
// Nothing may pass a phase/label to buy the exemption any more.
ok(/function agentTimeoutFor\(\)/.test(src) && !/FINAL_PHASE_LABELS/.test(src),
  'agentTimeoutFor takes no arguments — there is no label left to get wrong');
ok(src.slice(gate, grant).indexOf('FINAL_PHASE_STARTED = true') === -1,
  'the Finalize-gate runs entirely before the exemption is granted');

console.log('\n# nothing measured starts once a new agent would only get the 2min floor');
// The 20261011 GLM run: WarmStart's KB integrator was cut off at the boundary, three FINISH retries
// each got 2min and were abandoned too, then Profile dispatched — and that abandoned profiler held the
// GPUs for an hour while Finalize waited. Every one of those agents ran on after its promise was dropped.
const fStart = aStart;
const fEnd = src.indexOf('\n}', src.indexOf('function atReserveFloor')) + 2;
ok(fEnd > src.indexOf('function atReserveFloor') && src.indexOf('function atReserveFloor') > aEnd,
  'atReserveFloor located right after agentTimeoutFor');
const floorAt = (TIME_BUDGET_MS, leftMs) => new Function(
  'TIME_BUDGET_MS', 'AGENT_TIMEOUT_MS', 'FINAL_RESERVE_MS', 'remainingMs',
  `${src.slice(fStart, fEnd)}
   return { atReserveFloor, agentTimeoutFor, enterFinalPhase: () => { FINAL_PHASE_STARTED = true; } };`)(
  TIME_BUDGET_MS, AGENT_MAX, RESERVE, () => leftMs);
ok(!floorAt(H, RESERVE + 3 * 60000).atReserveFloor(), '3min before the boundary an agent still gets real time');
const edge = floorAt(H, RESERVE + 60000);
ok(edge.atReserveFloor() && edge.agentTimeoutFor() === 120000,
  'one rung of clock lag before the boundary already counts — that agent would get the floor');
const inside = floorAt(H, 40 * 60000);
ok(inside.atReserveFloor(), 'inside the reserve: true');
inside.enterFinalPhase();
ok(!inside.atReserveFloor(), 'never once the final phase has started — it owns the reserve');
ok(!new Function('TIME_BUDGET_MS', 'AGENT_TIMEOUT_MS', 'FINAL_RESERVE_MS', 'remainingMs',
  `${src.slice(fStart, fEnd)}\nreturn atReserveFloor;`)(null, AGENT_MAX, null, () => Infinity)(),
'no time_budget_s => never');

const scSrc = (src.match(/function searchClosed\(what\) \{[\s\S]*?\n\}/) || [])[0];
ok(!!scSrc, 'searchClosed(what) located');
const closedFor = (flags) => {
  const logs = [];
  const fn = new Function('FINAL_PHASE_STARTED', 'TIME_FINAL_DEADLINE_HIT', 'atReserveFloor', 'log',
    `${scSrc}\nreturn searchClosed;`)(flags.final, flags.hit, () => flags.floor, (m) => logs.push(m));
  return { closed: fn('Profile'), logs };
};
ok(!closedFor({ final: false, hit: false, floor: false }).closed, 'mid-search: open, and silent');
const byTimer = closedFor({ final: false, hit: true, floor: false });
ok(byTimer.closed && /Profile SKIPPED/.test(byTimer.logs.join('\n')),
  'closed by the drift-free boundary timer, and the skip is logged by name');
ok(closedFor({ final: false, hit: false, floor: true }).closed, 'closed by the floor rule just before it');
ok(!closedFor({ final: true, hit: true, floor: false }).closed, 'never closes anything in the final phase');

// Every dispatch ahead of the Finalize-gate that could straddle the boundary checks first.
for (const [gateArg, dispatch] of [
  ["'Profile and Strategize'", "phase('Profile');"],
  ["'ConfigSweep'", "phase('ConfigSweep');"],
  ["'post-config re-profile and re-strategize'", "label: 'profiler:post-config'"],
  ["'TuningSkillset'", "phase('TuningSkillset');"],
  ["'post-tuning re-profile and re-strategize'", "label: 'profiler:post-tuning'"],
  ["'post-head re-profile'", "label: 'profiler:post-head'"],
  ['`[kb] replay of config', 'const runValidation'],
  ['`[kb] repair of config', 'warm_start:repair:'],
  ['`[kb] replay of kernel', 'runIntegrateBothLegs('],
]) {
  const g = src.indexOf(`searchClosed(${gateArg}`);
  const d = g === -1 ? -1 : src.indexOf(dispatch, g);
  // Only the gated call itself may sit between the gate and its marker.
  const between = d > g ? src.slice(g, d) : '';
  const dispatches = (between.match(/\b(?:safeAgent|runIntegrateBothLegs|runValidation)\(/g) || []).length;
  ok(g !== -1 && d > g && dispatches <= 1 && d - g < 4000, `${dispatch} is gated by searchClosed(${gateArg}...)`);
}
ok(/if \(searchClosed\('Profile and Strategize'\) \|\| searchWindowShort\('[^']+'\)\) \{\s*kernelQueue = \[\];\s*headQueue = \[\];/.test(src),
  'skipping Strategize still leaves both queues arrays (they are declared without a value)');

console.log('\n# a trace replay starts no search work that would run into the reserve');
// The GLM-5.2 run again: a head's second author lane started 36min before the boundary and ran 4h08m
// past it, and an A/B was dispatched inside the reserve. The lane was already running when the boundary
// closed the search, so the checks above could not stop it; these decide before work starts.
const gStart = src.indexOf('// --- TRACE-REPLAY SEARCH vs THE RESERVE');
const gEnd = src.indexOf('// GPU semaphore (FAST MODE only', gStart);
ok(gStart !== -1 && gEnd > gStart, 'the trace-replay search guards located');
const lineOf = (needle) => src.slice(src.indexOf(needle), src.indexOf('\n', src.indexOf(needle)));
const guardHarnessSrc = [
  'let ELAPSED_MS = 0; let TIME_FINAL_DEADLINE_HIT = RESERVE_HIT;',
  'let _onReserve; const RESERVE_REACHED = TIME_BUDGET_MS != null ? new Promise((r) => { _onReserve = r; }) : null;',
  'if (RESERVE_HIT && _onReserve) _onReserve();',
  lineOf('const remainingMs ='), lineOf('const obj = '),
  lineOf('const AGENT_TIMEOUT_FLOOR_MS ='),
  src.slice(src.indexOf('const FINAL_RESERVE_CAP_FRAC'), src.indexOf('const TIME_BUDGET_EFFECTIVE_MS')),
  src.slice(src.indexOf('const WORKLOAD_SPEC ='), src.indexOf('\n', src.indexOf('const AGENTX = IS_AGENTX'))),
  src.slice(gStart, gEnd),
  'ELAPSED_MS = TIME_BUDGET_MS == null ? 0 : TIME_BUDGET_MS - FINAL_RESERVE_MS - WINDOW_MS;',
  'return { abWindowShort, laneWindowShort, searchWindowShort, laneDeadlineArgs, laneReserveCapMs, agentxAbMs,',
  '  agentxLaneTailMs, abLegs, validateDeadlineArgs, remainingMs, advance: (ms) => { ELAPSED_MS += ms; },',
  '  hitReserve: () => { TIME_FINAL_DEADLINE_HIT = true; if (_onReserve) _onReserve(); } };',
].join('\n');
const EPOCH = 1800000000;
const guardsFor = ({ A = { workload_kind: 'agentx_trace_replay' }, budgetMs = 12 * 3600 * 1000, windowMin = 0,
  finalStarted = false, clockStepMs = 0, reserveHit = false, clock = () => ({ epoch: EPOCH }) } = {}) => {
  const logs = [], reads = [];
  const api = new Function('A', 'TIME_BUDGET_MS', 'FINAL_PHASE_STARTED', 'WINDOW_MS', 'CLOCK_STEP_MS', 'RESERVE_HIT',
    'safeAgent', 'log', guardHarnessSrc)(A, budgetMs, finalStarted, windowMin * 60000, clockStepMs, reserveHit,
    async (prompt, opts, tries, timeoutFor) => {
      reads.push({ prompt, opts, tries, timeoutMs: timeoutFor() });
      return clock(reads.length, api);
    }, (m) => logs.push(String(m)));
  return Object.assign(api, { logs, reads });
};
{
  const g = guardsFor({ windowMin: 300 });
  ok(g.agentxAbMs(2) === 80 * 60000 && g.agentxAbMs(1) === 45 * 60000 && g.agentxLaneTailMs() === 140 * 60000,
    'an A/B is two 900s legs at +20min each plus 10min (80min), 45min with its reference reused; a lane tail is that plus a round');
  ok(g.abLegs({}) === 2 && g.abLegs(undefined) === 2 && g.abLegs({ REUSE_REF: true, SHARED_REF_MED: 1 }) === 1
    && g.abLegs({ RESUME_AB: true }) === 1, 'a shared or on-disk reference leg is not counted twice');
  const short = guardsFor({ windowMin: 79 });
  ok(short.abWindowShort(2, 'head k') && /head k DEFERRED — ~79min left/.test(short.logs.join('\n')),
    'an A/B with 79min left before the boundary is deferred, and says so by name');
  ok(!guardsFor({ windowMin: 81 }).abWindowShort(2, 'x'), 'with 81min left it runs');
  ok(!guardsFor({ windowMin: 50 }).abWindowShort(1, 'x') && guardsFor({ windowMin: 44 }).abWindowShort(1, 'x'),
    'a one-leg A/B needs 45min');
  ok(g.agentxAbMs(2, 2) === 150 * 60000,
    "a speedup review's confirmation (two fresh legs of two timed passes) is costed as four legs: 150min");
  const review = guardsFor({ windowMin: 120 });
  ok(review.abWindowShort(2, 'h1: speedup review', 2)
    && /h1: speedup review DEFERRED — ~120min left .* ~150min a 2-leg trace-replay A\/B with 2 timed passes a leg takes/
      .test(review.logs.join('\n')) && !guardsFor({ windowMin: 120 }).abWindowShort(2, 'x'),
  'with 120min left an ordinary A/B runs but a confirmation is deferred, and says so by name');
  const late = guardsFor({ windowMin: 199 });
  ok(late.laneWindowShort('author lane k:triton') && /author lane k:triton NOT STARTED/.test(late.logs.join('\n')),
    'a lane with 199min left is not started: one round plus its A/B tail would not fit');
  ok(!guardsFor({ windowMin: 201 }).laneWindowShort('x'), 'with 201min left it starts');
  // After the KB warm start: kernel extraction (70min) and one lane (200min) must both still fit, or
  // the run goes straight to Finalize and Validate.
  const kbOnly = guardsFor({ windowMin: 269 });
  ok(kbOnly.searchWindowShort('Profile, kernel extraction and the kernel search')
    && /kernel search SKIPPED — ~269min left .* ~270min kernel extraction plus one kernel lane/.test(kbOnly.logs.join('\n'))
    && /Going straight to Finalize and Validate/.test(kbOnly.logs.join('\n')),
  'with 269min left after the warm start the search is skipped, and the run says it goes straight to Validate');
  ok(!guardsFor({ windowMin: 271 }).searchWindowShort('x'), 'with 271min left the search runs');
  ok(guardsFor({ windowMin: 300 }).laneReserveCapMs() === 300 * 60000
    && guardsFor({ windowMin: 1 }).laneReserveCapMs() === 120000,
  'a running lane is never waited for past the boundary (floored at the 2min agent floor)');
  const synthShort = guardsFor({ A: {}, windowMin: 1 });
  ok(!synthShort.abWindowShort(2, 'x') && !synthShort.searchWindowShort('x')
    && synthShort.laneReserveCapMs() === 60000
    && guardsFor({ A: {}, windowMin: 1, reserveHit: true }).laneReserveCapMs() === 0,
  'synthetic run keeps A/B and search-skip checks AgentX-only, and caps lane wait at exact remaining search window (no 2min floor)');
  const off = [guardsFor({ budgetMs: null }), guardsFor({ windowMin: 1, finalStarted: true })];
  ok(off.every((o) => !o.abWindowShort(2, 'x') && !o.laneWindowShort('x') && !o.searchWindowShort('x')
    && o.laneReserveCapMs() === null && o.logs.length === 0),
  'inert, and silent, without time_budget_s and in the final phase');
}

// Where they are consulted. The integrate entry point covers every A/B site (head, milestone,
// Finalize-gate, disk-recovered) and the speedup review the confirmation it adds; the lane wrappers
// cover every lane the search starts.
{
  const ribSrc = src.slice(src.indexOf('async function runIntegrateBothLegs('),
    src.indexOf('if (integ && integ.short_name)', src.indexOf('async function runIntegrateBothLegs(')));
  ok(/^async function runIntegrateBothLegs\([^)]*\) \{\s*\/\/[^\n]*\n\s*if \(abWindowShort\(abLegs\(inputs\), label\)\) \{\s*return \{ gate: 'incomplete', ab_complete: false,/.test(ribSrc),
    'runIntegrateBothLegs defers an A/B that cannot finish before anything is dispatched, as incomplete (kept pending)');
  const rvSrc = src.slice(src.indexOf('async function reviewSpeedup('), src.indexOf('async function runIntegrateBothLegs('));
  const rvGate = rvSrc.indexOf('if (abWindowShort(abLegs(reviewInputs), `${label}: speedup review`, reviewInputs.REPLICAS)) {');
  ok(rvGate > rvSrc.indexOf('REPLICAS: Math.max(2,') && rvGate < rvSrc.indexOf('await safeAgent(')
    && /^\s*pending\.reason = 'speedup_review_inconclusive: deferred[^']*';\s*return pending;/.test(rvSrc.slice(rvSrc.indexOf('\n', rvGate))),
  'a speedup review checks its confirmation, counted with its timed passes, before dispatching it');
  const rx = (name) => new Function(`return ${src.match(new RegExp(`const ${name} = (/.*/[a-z]*);`))[1]};`)();
  const reason = (ribSrc.match(/reason: '(deferred: [^']+)'/) || [])[1] || '';
  ok(reason && !rx('FIXABLE_REJECT_RX').test(reason) && !rx('CORRECTNESS_REJECT_RX').test(reason),
    'its reason reads as neither a fixable nor a correctness reject, so no repair loop starts on a deferral');
  ok(/if \(searchClosed\(`\$\{label\}: FINISH retry`\)\) break;\s*if \(abWindowShort\(1, `\$\{label\}: FINISH retry`\)\) break;/.test(ribSrc),
    'nor does a one-leg FINISH retry that cannot finish');
  const fg = src.indexOf('while (pendingIntegrations.length)', src.indexOf("if (want('final'))"));
  const fgBody = src.slice(fg, src.indexOf('runIntegrateBothLegs', fg));
  ok(fgBody.indexOf('abWindowShort(abLegs(pendingIntegrations[0].inputs)') !== -1
    && fgBody.indexOf('abWindowShort(abLegs(pendingIntegrations[0].inputs)') < fgBody.indexOf('pendingIntegrations.shift()')
    && /abWindowShort\(abLegs\(pendingIntegrations\[0\]\.inputs\)[\s\S]*?\bbreak;/.test(fgBody),
  'the Finalize-gate stops, leaving the rest in pending_integrations, at the first A/B that cannot finish');
  const authorGate = src.indexOf('if (laneWindowShort(`author lane ${h.short_name}:${lang}`)) {');
  ok(authorGate > src.indexOf("const lang = ap.language || 'triton';") && authorGate < src.indexOf('const AUTHOR_TRIES', authorGate)
    && /verdict: 'paused'[\s\S]{0,200}return null;/.test(src.slice(authorGate, authorGate + 400))
    && /const r = await onCard\(h, \(gpu, group\) => authorLane\(ap, gpu, group\)\);\s*if \(!r\) break;/.test(src),
  "a head's next author language is not started without room for a lane, and is ledgered as paused");
  const ms = src.indexOf("phase('Milestone');");
  ok(src.indexOf('await reserveBoundedWorkflow({ scriptPath: KERNEL_WF_SCRIPT }', ms) > ms
    && src.indexOf('workflow({ scriptPath: KERNEL_WF_SCRIPT }', ms) === -1,
  'every Milestone lane goes through reserveBoundedWorkflow');
  for (const w of ['fastBoundedWorkflow', 'reserveBoundedWorkflow']) {
    const body = src.slice(src.indexOf(`async function ${w}(`), src.indexOf('\n}', src.indexOf(`async function ${w}(`)));
    ok(body.includes('if (laneWindowShort(') && body.includes('await laneDeadlineArgs(label, ')
      && body.includes('laneReserveCapMs()'), `${w} checks the start window, sets the round deadline and the backstop`);
  }
}

console.log('\n# a required checkpoint keeps its own bound at the reserve boundary');
// The 20261014 GLM run: the accepted-stack checkpoint was dispatched as the reserve began, got the 2min
// floor and was cut off mid-write. The throw that followed discarded a +36% stack with 6h of reserve left.
const kStart = src.indexOf('function checkpointTimeoutFor');
const kEnd = src.indexOf('\n}', kStart) + 2;
ok(kStart > fEnd, 'checkpointTimeoutFor located after atReserveFloor');
if (kStart === -1) process.exit(1);
const COMMIT = 30 * 60000;
const commitAt = (TIME_BUDGET_MS, leftMs, agentMax = AGENT_MAX) => new Function(
  'TIME_BUDGET_MS', 'AGENT_TIMEOUT_MS', 'FINAL_RESERVE_MS', 'remainingMs',
  `${src.slice(aStart, kEnd)}
   return { agentTimeoutFor, checkpointTimeoutFor, enterFinalPhase: () => { FINAL_PHASE_STARTED = true; } };`)(
  TIME_BUDGET_MS, agentMax, RESERVE, () => leftMs);
const kBoundary = commitAt(H, RESERVE);
ok(kBoundary.agentTimeoutFor() === 120000 && kBoundary.checkpointTimeoutFor() === COMMIT,
  'at the boundary an optimization agent still floors at 2min, and a required checkpoint gets 30min');
ok(commitAt(H, 10 * 60000).checkpointTimeoutFor() === COMMIT, 'deep inside the reserve it still gets 30min');
const kMid = commitAt(H, 2 * 3600 * 1000);
ok(kMid.checkpointTimeoutFor() === kMid.agentTimeoutFor() && kMid.agentTimeoutFor() === AGENT_MAX - RESERVE,
  'mid-run it keeps the ordinary bound, which is the longer one there');
const kFinal = commitAt(H, RESERVE);
kFinal.enterFinalPhase();
ok(kFinal.checkpointTimeoutFor() === AGENT_MAX, 'in the final phase it is the plain AGENT_TIMEOUT_MS, as before');
ok(commitAt(H, RESERVE, 10 * 60000).checkpointTimeoutFor() === 10 * 60000,
  'an agent_timeout_ms below 30min still caps it');
ok(new Function('TIME_BUDGET_MS', 'AGENT_TIMEOUT_MS', 'FINAL_RESERVE_MS', 'remainingMs',
  `${src.slice(aStart, kEnd)}\nreturn checkpointTimeoutFor;`)(null, AGENT_MAX, null, () => Infinity)() === AGENT_MAX,
'no time_budget_s => byte-identical');
// Granted where the commit happens, not by a label a caller sets, so the round-2 hole stays closed.
ok((src.match(/\bcheckpointTimeoutFor\b/g) || []).length === 2,
  'checkpointTimeoutFor is defined once and passed at exactly one call site');
ok(/async function requireE2EValidationCheckpoint\(relativePath, intent\) \{\s*const written = await persistE2EValidationCheckpoint\(relativePath, intent, checkpointTimeoutFor\);/.test(src),
  'that call site is requireE2EValidationCheckpoint, so candidate-local diagnostics keep the ordinary cap');

// The whole commit path, executed: requireE2EValidationCheckpoint -> persistE2EValidationCheckpoint ->
// safeAgent -> agentBounded. Time is scaled (1min -> 4ms) so the writer and the guard really race.
const persistSrc = src.slice(src.indexOf('let lastCommittedCheckpoint = null;'),
  src.indexOf('// Expert-skills prompt injection.'));
const dispatchSrc = src.slice(src.indexOf('function agentBounded('), src.indexOf('// --- FlyDSL provisioning gate'));
const offPathSrc =
  src.slice(src.indexOf('function routeOptsFor('), src.indexOf('\n}', src.indexOf('function routeOptsFor(')) + 2) + '\n' +
  src.slice(src.indexOf('function __agentGuarded('), src.indexOf('\n}', src.indexOf('function __agentGuarded(')) + 2);
ok(persistSrc.includes('async function requireE2EValidationCheckpoint(') &&
  dispatchSrc.includes('async function safeAgent('), 'checkpoint writer and dispatch loop located');
const SCALE = 15000;
const commitHarness = ({ leftMs = RESERVE, retry = false, writer }) => {
  const calls = [], logs = [];
  const api = new Function(
    'TIME_BUDGET_MS', 'AGENT_TIMEOUT_MS', 'FINAL_RESERVE_MS', 'remainingMs', 'AGENT_TIMEOUT_RETRY',
    'withProcessSafety', 'ablEffortFor', 'ablEvent', 'ABL', 'tlAgent', 'LLM_TL', 'log', 'agent',
    'EVAL_DIR', 'CHECKPOINT_WRITE_SCHEMA', 'setTimeout', 'ROUTING_ON',
    `${src.slice(aStart, kEnd)}\n${offPathSrc}\n${dispatchSrc}\n${persistSrc}
     return { persistE2EValidationCheckpoint, requireE2EValidationCheckpoint, ABANDONED_RUNS };`)(
    H, AGENT_MAX, RESERVE, () => leftMs, retry,
    (p) => p, () => null, () => {}, () => false, () => null, { nested: [] }, (m) => logs.push(m),
    (prompt, opts) => { calls.push(opts.label); return writer(calls.length); },
    '/eval', {}, (fn, ms) => setTimeout(fn, ms / SCALE), false);
  return { ...api, calls, logs };
};
const STACK = 'overlay/accepted_stack/e2e_validation.json';
const WRITTEN = { written: true, path: `/eval/${STACK}`, checkpoint_sha256: 'ab12' };
const eightMinWrite = () => new Promise((resolve) => setTimeout(() => resolve(WRITTEN), 8 * 60000 / SCALE));

console.log("\n# an integrator abandoned at the reserve boundary keeps its verdict");
const rib = src.slice(src.indexOf('async function runIntegrateBothLegs('),
  src.indexOf('if (integ && integ.short_name)', src.indexOf('async function runIntegrateBothLegs(')));
ok(/let integ = await adoptAbandonedVerdict\(await safeAgent\(/.test(rib),
  'the first integrate attempt goes through adoptAbandonedVerdict');
ok(/searchClosed\(`\$\{label\}: FINISH retry`\)\) break;/.test(rib) &&
  rib.indexOf('searchClosed(') < rib.indexOf('tries++'),
  'no FINISH retry starts inside the reserve (checked before each one)');
ok(/integ = await adoptAbandonedVerdict\(await safeAgent\([\s\S]*?label: finishLabel, [^}]*\}\), finishLabel\);/.test(rib),
  'a FINISH attempt abandoned at the boundary is adoptable too');

const adSrc = src.slice(src.indexOf('const LATE_VERDICT_RESERVE_FRAC'),
  src.indexOf('// Run ONE integrate A/B and GUARANTEE'));
ok(adSrc.includes('async function adoptAbandonedVerdict('), 'adoptAbandonedVerdict located');
const adoptHarness = ({ floor = true, leftMs = RESERVE, run, integ = null, reserve = RESERVE, finalPhase = 0 }) => {
  const waits = [];
  const runs = new Map(run ? [['warm_start integrate k', run]] : []);
  const fn = new Function('ABANDONED_RUNS', 'atReserveFloor', 'remainingMs', 'FINAL_RESERVE_MS',
    'AGENTX_FINAL_PHASE_MS', 'log', 'LLM_TL', 'setTimeout', `${adSrc}\nreturn adoptAbandonedVerdict;`)(
    runs, () => floor, () => leftMs, reserve, finalPhase, () => {}, { nested: [] },
    (cb, ms) => { waits.push(ms); if (run === NEVER) cb(); return 0; });
  return { adopt: () => fn(integ, 'warm_start integrate k'), waits, runs };
};
const NEVER = new Promise(() => {});
const verdict = { gate: 'accepted', ab_complete: true, e2e_delta_pct: 23.99 };

(async () => {
  const late = adoptHarness({ run: Promise.resolve(verdict) });
  ok(await late.adopt() === verdict, 'the late return of the abandoned attempt is the adopted verdict');
  ok(late.waits.length === 1 && late.waits[0] === RESERVE / 4,
    `the wait is bounded at the first quarter of the reserve (${late.waits[0] / 60000}min of ${RESERVE / 60000}min)`);
  ok(late.runs.size === 0, 'the entry is consumed, so a later A/B with the same label starts clean');

  const silent = adoptHarness({ run: NEVER });
  ok(await silent.adopt() === null, 'an attempt that never returns leaves the A/B incomplete, not stuck');

  const failed = adoptHarness({ run: Promise.reject(new Error('agent crashed')) });
  ok(await failed.adopt() === null, 'an attempt that throws is incomplete too');

  const early = adoptHarness({ floor: false, run: Promise.resolve(verdict) });
  ok(await early.adopt() === null && early.waits.length === 0,
    'mid-search nothing is awaited: FINISH retries proceed exactly as before');

  const spent = adoptHarness({ leftMs: RESERVE * 0.7, run: Promise.resolve(verdict) });
  ok(await spent.adopt() === null && spent.waits.length === 0,
    'past the first quarter of the reserve nothing is awaited — the rest belongs to Finalize/Validate');

  const got = { gate: 'rejected', ab_complete: true };
  const returned = adoptHarness({ integ: got, run: Promise.resolve(verdict) });
  ok(await returned.adopt() === got && returned.waits.length === 0, 'a verdict already in hand is never replaced');

  // A trace replay's wait stops where its final phase's own cost begins: past that, every minute
  // waited is a minute Validate's second canonical leg does not get.
  const AX_PHASE = 235 * 60000;
  const axTight = adoptHarness({ reserve: AX_PHASE, finalPhase: AX_PHASE, leftMs: AX_PHASE, run: Promise.resolve(verdict) });
  ok(await axTight.adopt() === null && axTight.waits.length === 0,
    'a trace replay whose reserve is exactly its final phase awaits nothing: the wait could only cut Validate');
  const axMid = adoptHarness({ reserve: 300 * 60000, finalPhase: AX_PHASE, leftMs: 300 * 60000, run: Promise.resolve(verdict) });
  ok(await axMid.adopt() === verdict && axMid.waits.length === 1 && axMid.waits[0] === 65 * 60000,
    `with a 300min reserve it waits ${axMid.waits[0] / 60000}min, not the quarter (75min): the rest is the final phase's`);
  const axWide = adoptHarness({ reserve: 480 * 60000, finalPhase: AX_PHASE, leftMs: 480 * 60000, run: Promise.resolve(verdict) });
  ok(await axWide.adopt() === verdict && axWide.waits[0] === 120 * 60000,
    'a reserve far wider than the final phase still waits its first quarter (120min of 480min)');

  console.log('\n# the accepted-stack commit at the boundary, end to end (agent_timeout_retry=false, as in the GLM run)');
  const cut = commitHarness({ writer: eightMinWrite });
  ok(await cut.persistE2EValidationCheckpoint(STACK, { phase: 'Overlay' }) === null &&
    cut.logs.some((m) => /exceeded 2min/.test(m)),
  'through the ordinary cap an 8min write at the boundary is cut off at 2min');
  const commit = commitHarness({ writer: eightMinWrite });
  const landed = await commit.requireE2EValidationCheckpoint(STACK, { phase: 'Overlay' }).catch((e) => e);
  ok(landed === WRITTEN && commit.calls.length === 1 && !commit.logs.some((m) => /hung-agent guard/.test(m)),
    'through requireE2EValidationCheckpoint the same write lands, in one dispatch');

  const stuck = commitHarness({ retry: true, writer: () => new Promise(() => {}) });
  let threw = '';
  try { await stuck.requireE2EValidationCheckpoint(STACK, { phase: 'Overlay' }); } catch (e) { threw = String(e); }
  ok(/checkpoint_write_failed/.test(threw) && stuck.logs.some((m) => /exceeded 30min/.test(m)),
    'a writer that never returns still fails the commit, after 30min');
  ok(stuck.calls.length === 1 && stuck.ABANDONED_RUNS.has(`persist-e2e-checkpoint:${STACK}`),
    'even with agent_timeout_retry on, it is not retried beside itself: one dispatch, the attempt kept');

  const flaky = commitHarness({ writer: (n) => Promise.resolve(n === 1 ? null : WRITTEN) });
  ok(await flaky.requireE2EValidationCheckpoint(STACK, { phase: 'Overlay' }).catch((e) => e) === WRITTEN &&
    flaky.calls.length === 2, 'a writer that returns empty inside the reserve is retried once, and the retry commits');

  console.log("\n# a trace-replay lane's round deadline, and the bound on waiting for it");
  const dl = guardsFor({ windowMin: 300 });
  const first = await dl.laneDeadlineArgs('lane k', 'HeadKernel');
  ok(first.deadline_epoch === EPOCH + 160 * 60 && first.no_stop_s === 160 * 60 + 86400,
    'with 300min left the lane starts no round after 160min: its last round and its A/B fit before the boundary');
  ok(dl.reads.length === 1 && /date \+%s/.test(dl.reads[0].prompt) && dl.reads[0].tries === 1
    && dl.reads[0].timeoutMs === 5 * 60000 && dl.reads[0].opts.phase === 'HeadKernel' && dl.reads[0].opts.label === 'clock',
  'the wall clock is one `date +%s` read, one try, bounded at 5min');
  dl.advance(30 * 60000);
  const second = await dl.laneDeadlineArgs('lane j', 'Milestone');
  ok(second.deadline_epoch === first.deadline_epoch && dl.reads.length === 1,
    'a lane started 30min later gets the same absolute stop, from the same read: the boundary does not move');
  const lateLane = guardsFor({ windowMin: 100 });
  ok(Object.keys(await lateLane.laneDeadlineArgs('x', 'HeadKernel')).length === 0 && lateLane.reads.length === 0,
    'no deadline (and no read) once no round fits: the start check refuses such a lane before it gets here');
  const blind = guardsFor({ windowMin: 300, clock: () => null });
  ok(Object.keys(await blind.laneDeadlineArgs('x', 'HeadKernel')).length === 0
    && /wall clock unreadable/.test(blind.logs.join('\n')),
  'an unreadable clock leaves the lane without a deadline (the backstop still bounds it), and says so');
  await blind.laneDeadlineArgs('y', 'HeadKernel');
  ok(blind.reads.length === 2, 'and a failed read is not cached: the next lane tries again');
  const synth = guardsFor({ A: {}, windowMin: 300 });
  const s1 = await synth.laneDeadlineArgs('lane k', 'HeadKernel');
  ok(s1.deadline_epoch === EPOCH + 300 * 60 && s1.no_stop_s === 300 * 60 + 86400 && s1.round_tail_s === 0
    && !('budget' in s1) && !('max_no_improve' in s1) && synth.reads.length === 1
    && /\(at the final reserve\)\./.test(synth.logs.join('\n')),
  'a fixed-ISL/OSL run with time_budget_s stops rounds at the final reserve with round_tail_s=0');
  const sWin = await synth.laneDeadlineArgs('lane w', 'HeadKernel', 2);
  ok(sWin.deadline_epoch === s1.deadline_epoch && !('budget' in sWin) && !('max_no_improve' in sWin)
    && synth.reads.length === 1,
  'a non-AgentX lane ignores windowAbs and reuses the single cached clock read');
  synth.advance(30 * 60000);
  const s2 = await synth.laneDeadlineArgs('lane j', 'Milestone');
  ok(s2.deadline_epoch === s1.deadline_epoch && synth.reads.length === 1,
    'a sequential non-AgentX lane 30min later gets the same absolute reserve deadline');
  const synthConc = guardsFor({ A: {}, windowMin: 300 });
  const [c1, c2] = await Promise.all([
    synthConc.laneDeadlineArgs('a', 'HeadKernel'),
    synthConc.laneDeadlineArgs('b', 'HeadKernel'),
  ]);
  ok(c1.deadline_epoch === EPOCH + 300 * 60 && c2.deadline_epoch === c1.deadline_epoch && synthConc.reads.length === 1,
    'concurrent non-AgentX lanes share one clock read and get identical deadline_epoch');
  const synthBlind = guardsFor({ A: {}, windowMin: 300, clock: () => null });
  ok((await synthBlind.laneDeadlineArgs('x', 'HeadKernel')) === null
    && synthBlind.reads.length === 2
    && /wall clock unreadable, pausing lane/.test(synthBlind.logs.join('\n')),
  'an unreadable clock retries once and pauses a non-AgentX lane instead of launching unguarded');
  const synthRetryOk = guardsFor({ A: {}, windowMin: 300, clock: (n) => (n === 1 ? null : { epoch: EPOCH }) });
  const retryOkRes = await synthRetryOk.laneDeadlineArgs('x', 'HeadKernel');
  ok(retryOkRes && retryOkRes.deadline_epoch === EPOCH + 300 * 60 && synthRetryOk.reads.length === 2,
    'a transient failed clock read followed by a valid read succeeds on the same lane');
  for (const badEp of [0, -1, 100, 1800000000000]) {
    const bad = guardsFor({ A: {}, windowMin: 300, clock: () => ({ epoch: badEp }) });
    ok((await bad.laneDeadlineArgs('x', 'HeadKernel')) === null && bad.reads.length === 2,
      `unusable epoch (${badEp}) is rejected and pauses the non-AgentX lane`);
  }
  const synthFinal = guardsFor({ A: {}, windowMin: 300, finalStarted: true });
  ok(Object.keys(await synthFinal.laneDeadlineArgs('x', 'HeadKernel')).length === 0 && synthFinal.reads.length === 0,
    'a non-AgentX call in the final phase reads no clock and sets no deadline');
  const insideSynth = guardsFor({ A: {}, windowMin: 0 });
  const negSynth = guardsFor({ A: {}, windowMin: -10 });
  const subSecSynth = guardsFor({ A: {}, windowMin: 0.5 / 60 });
  ok(insideSynth.laneWindowShort('author lane k:triton') && /NOT STARTED — the final reserve has begun/.test(insideSynth.logs.join('\n'))
    && negSynth.laneWindowShort('author lane k:triton') && subSecSynth.laneWindowShort('author lane k:triton'),
  'a non-AgentX lane is refused once under 1s remains before the final reserve');
  ok((await insideSynth.laneDeadlineArgs('x', 'HeadKernel')) === null
    && (await negSynth.laneDeadlineArgs('x', 'HeadKernel')) === null
    && (await subSecSynth.laneDeadlineArgs('x', 'HeadKernel')) === null
    && insideSynth.reads.length === 0 && negSynth.reads.length === 0 && subSecSynth.reads.length === 0,
  'inside the final reserve (or <1s left) no deadline or clock read is issued');
  const tickLagLate = guardsFor({ A: {}, budgetMs: 16787000, windowMin: 49.6 / 60, clockStepMs: 60000, reserveHit: true });
  ok(tickLagLate.laneWindowShort('won') && (await tickLagLate.laneDeadlineArgs('won', 'Milestone')) === null
    && tickLagLate.reads.length === 0,
  'TIME_FINAL_DEADLINE_HIT refuses a lane even when the 60s elapsed tick still lags (16787s budget)');
  const tickLagOk = guardsFor({ A: {}, budgetMs: 16787000, windowMin: 120 / 60, clockStepMs: 60000 });
  const tickOkRes = await tickLagOk.laneDeadlineArgs('won', 'Milestone');
  ok(!tickLagOk.laneWindowShort('won') && tickOkRes.deadline_epoch === EPOCH + 45,
    'before a non-minute boundary, the 60s tick plus 15s lateness margin is subtracted conservatively from deadline_epoch');
  const hostStart = guardsFor({ A: { run_start_epoch: EPOCH }, budgetMs: 3600000, windowMin: 2880 / 60, clockStepMs: 60000 });
  const hostRes = await hostStart.laneDeadlineArgs('won', 'HeadKernel');
  ok(hostRes.deadline_epoch === EPOCH + 2880 && hostStart.reads.length === 0,
    'valid host run_start_epoch derives exact reserve cutoff without a clock agent read or tick-lag penalty');
  const hostStr = guardsFor({ A: { run_start_epoch: String(EPOCH) }, budgetMs: 3600000, windowMin: 2880 / 60, clockStepMs: 60000 });
  ok((await hostStr.laneDeadlineArgs('won', 'HeadKernel')).deadline_epoch === EPOCH + 2880 && hostStr.reads.length === 0,
    'valid numeric string run_start_epoch also skips the clock agent');
  const hostBad = guardsFor({ A: { run_start_epoch: 123 }, budgetMs: 3600000, windowMin: 2880 / 60, clockStepMs: 60000 });
  ok((await hostBad.laneDeadlineArgs('won', 'HeadKernel')).deadline_epoch === EPOCH + 2805 && hostBad.reads.length === 1,
    'invalid run_start_epoch falls back to the clock agent with conservative margin');
  const straddle = guardsFor({ A: {}, windowMin: 2, clockStepMs: 60000,
    clock: (_, api) => { api.advance(130000); api.hitReserve(); return { epoch: EPOCH + 130 }; } });
  ok((await straddle.laneDeadlineArgs('won', 'Milestone')) === null && straddle.reads.length === 1
    && straddle.reads[0].timeoutMs === 2 * 60000,
  'a clock read straddling the reserve boundary returns null without retrying, with timeout bounded by search window');
  const msStart = src.indexOf('let r = await reserveBoundedWorkflow(');
  ok(msStart !== -1 && /\n      if \(r == null\) \{/.test(src.slice(msStart, msStart + 1200)),
    'Milestone handles null from reserveBoundedWorkflow in non-AgentX runs too');

  // Full shipped TIME_BUDGET_MS -> FINAL_RESERVE_MS -> laneWindowShort / laneDeadlineArgs pipeline
  const tbLine = lineOf('const TIME_BUDGET_MS =');
  const pipeSrc = [
    tbLine,
    'let ELAPSED_MS = 0; const CLOCK_STEP_MS = 0; const TIME_FINAL_DEADLINE_HIT = false; const RESERVE_REACHED = null;',
    lineOf('const remainingMs ='), lineOf('const obj = '),
    lineOf('const AGENT_TIMEOUT_FLOOR_MS ='),
    src.slice(src.indexOf('const FINAL_RESERVE_CAP_FRAC'), src.indexOf('const TIME_BUDGET_EFFECTIVE_MS')),
    src.slice(src.indexOf('const WORKLOAD_SPEC ='), src.indexOf('\n', src.indexOf('const AGENTX = IS_AGENTX'))),
    src.slice(gStart, gEnd),
    'return { TIME_BUDGET_MS, FINAL_RESERVE_MS, laneWindowShort, laneDeadlineArgs };',
  ].join('\n');
  const pipeFor = (A, clock = () => ({ epoch: EPOCH })) => {
    const reads = [], logs = [];
    const api = new Function('A', 'FINAL_PHASE_STARTED', 'safeAgent', 'log', pipeSrc)(
      A, false, async (p, opts) => { reads.push(opts); return clock(); }, (m) => logs.push(String(m)));
    return Object.assign(api, { reads, logs });
  };
  for (const bad of [{}, { time_budget_s: 0 }, { time_budget_s: '0' }, { time_budget_s: -60 },
    { time_budget_s: NaN }, { time_budget_s: 'abc' }, { time_budget_s: '' }, { time_budget_s: Infinity },
    { time_budget_s: '300x' }, { time_budget_s: '9'.repeat(309) }, { time_budget_s: '1'.repeat(307) },
    { time_budget_s: Number.MAX_SAFE_INTEGER }]) {
    const p = pipeFor(bad);
    const d = await p.laneDeadlineArgs('k', 'HeadKernel');
    ok(p.TIME_BUDGET_MS === null && !p.laneWindowShort('k') && Object.keys(d).length === 0 && p.reads.length === 0,
      `invalid/overflowing/unset time_budget_s (${String(bad.time_budget_s).slice(0, 12)}) disables deadline with no timers or clock read`);
  }
  const mi300 = pipeFor({ time_budget_s: 16787 });
  const mi300d = await mi300.laneDeadlineArgs('head', 'HeadKernel');
  ok(mi300.FINAL_RESERVE_MS === Math.floor(16787000 * 0.2)
    && mi300d.deadline_epoch === EPOCH + 13429 && mi300d.round_tail_s === 0 && mi300d.no_stop_s === 13429 + 86400,
  '#646 MI300X budget (16787s, 20% reserve cap 3357.4s) stops rounds at +13429s with round_tail_s=0');
  const clamp20 = pipeFor({ time_budget_s: 3600, final_reserve_s: 7200 });
  ok((await clamp20.laneDeadlineArgs('k', 'HeadKernel')).deadline_epoch === EPOCH + 2880,
    'final_reserve_s >= time_budget_s is clamped to 20% of budget (2880s left)');
  const clamp50 = pipeFor({ time_budget_s: 3600, final_reserve_s: 7200, final_reserve_cap_frac: 0.9 });
  ok((await clamp50.laneDeadlineArgs('k', 'HeadKernel')).deadline_epoch === EPOCH + 1800,
    'final_reserve_s >= time_budget_s with cap_frac=0.9 is clamped to 50% (1800s left)');
  for (const zr of [0, '0']) {
    const zeroRes = pipeFor({ time_budget_s: 3600, final_reserve_s: zr });
    ok((await zeroRes.laneDeadlineArgs('k', 'HeadKernel')).deadline_epoch === EPOCH + 3600,
      `explicit final_reserve_s=${JSON.stringify(zr)} leaves the full 3600s before stopping rounds`);
  }
  for (const fr of [undefined, -10, -0.5, '-0.5', 'junk', '300x', Infinity]) {
    const fb = pipeFor({ time_budget_s: 3600, final_reserve_s: fr });
    ok((await fb.laneDeadlineArgs('k', 'HeadKernel')).deadline_epoch === EPOCH + 2880,
      `missing/invalid final_reserve_s (${JSON.stringify(fr)}) falls back to 3600s capped at 20%`);
  }
  // Interaction with kernel_lane.js roundWouldOutlastTail on the #646 MI300X timeline (round_tail_s: 0)
  const laneSrc = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'kernel_lane.js'), 'utf8');
  const tailSrc = laneSrc.slice(laneSrc.indexOf('const ROUND_TAIL_S = '),
    laneSrc.indexOf('\n}\n', laneSrc.indexOf('function roundWouldOutlastTail(')) + 3);
  const mkTail = () => new Function('A', `${tailSrc}\nreturn roundWouldOutlastTail;`)({ round_tail_s: 0 });
  const slowR1 = mkTail();
  ok(!slowR1(54 * 60) && slowR1(6 * 60),
    'round_tail_s=0: after a 48min round 1, round 2 is blocked with 6min left before reserve');
  const fastR1 = mkTail();
  ok(!fastR1(54 * 60) && !fastR1(44 * 60),
    'round_tail_s=0: after a 10min round 1, round 2 starts with 44min left before reserve');

  // Full-workflow virtual-timer regressions for P1.1-P1.4 and P2.1
  console.log('\n# full workflow virtual-timer regressions (deep, mega, stalled lane, shared clock fail, KF pause)');
  const ckSrc = fs.readFileSync(path.join(ROOT, 'e2e_workflow', 'scripts', 'test_search_checkpoint.js'), 'utf8');
  const { args: wfArgsBase, answer: wfAnswer } = new Function('require', '__dirname',
    ckSrc.slice(0, ckSrc.indexOf('const json =')) + '\nreturn { args, answer };')(
    require, path.join(ROOT, 'e2e_workflow', 'scripts'));
  const AsyncFn = Object.getPrototypeOf(async function () {}).constructor;
  const execWf = new AsyncFn('args', 'agent', 'workflow', 'parallel', 'phase', 'log', 'process',
    'setTimeout', 'saveSearchCheckpoint', 'clearTimeout', src.replace('export const meta', 'const meta'));
  async function runWf(options, opt = {}) {
    let ms = 0, reads = 0, boundary = false, release;
    const timers = new Set(), lanes = [], labels = [], logs = [], events = [];
    const active = () => [...timers].filter((t) => !t.unreferenced).map((t) => t.at / 1000);
    const set = (fn, delay) => { const t = { fn, at: ms + delay + (opt.timerLagMs || 0), unref() { this.unreferenced = true; } }; timers.add(t); return t; };
    const advance = (toS) => {
      const target = toS * 1000;
      for (;;) {
        let first;
        for (const t of timers) if (t.at <= target && (!first || t.at < first.at)) first = t;
        if (!first) break;
        timers.delete(first); ms = first.at; first.fn();
      }
      ms = target;
    };
    const ctx = { advance, active, lanes, logs, events, labels, now: () => ms / 1000 };
    const agent = async (prompt, { label }) => {
      labels.push(label); events.push([ms / 1000, label, boundary]);
      await Promise.resolve();
      if (opt.hook) { const reply = opt.hook(label, advance, prompt); if (reply !== undefined) return reply; }
      if (label === 'clock') {
        reads++;
        return opt.clocks ? opt.clocks(reads, advance) : { epoch: EPOCH + Math.floor(ms / 1000) };
      }
      return wfAnswer(label);
    };
    const wf = async (ref, input) => {
      lanes.push({ at: ms / 1000, boundary, input: JSON.parse(JSON.stringify(input)) });
      if (opt.onLane) return opt.onLane(input, lanes.length, ctx);
      if (opt.hang) return new Promise((resolve) => { release = resolve; });
      return { final_geomean: 1, final_patch: '' };
    };
    const log = (m) => { logs.push(String(m)); if (String(m).includes('RESERVE BOUNDARY reached')) boundary = true; };
    const ck = typeof opt.checkpoint === 'function' ? opt.checkpoint : opt.checkpoint ? () => {} : undefined;
    const go = execWf(JSON.parse(JSON.stringify(options)), agent, wf,
      (jobs) => Promise.all(jobs.map((f) => f())), () => {}, log, { env: { GEAK_LIVE_TRACE: '0' } },
      set, ck, (t) => timers.delete(t));
    if (opt.drive) await opt.drive(ctx);
    if (opt.hang) {
      await new Promise(setImmediate);
      advance(opt.hangToS);
      await new Promise(setImmediate);
      if (release) release({ final_geomean: 1 });
    }
    const result = await go;
    return { result, lanes, labels, logs, reads, events, active, advance,
      finalize: labels.includes('e2e_integrator:finalize'),
      afterBoundary: events.filter((e) => e[2]).map((e) => e[1]),
      paused: (result.state?.history?.ledger || []).filter((l) => l.verdict === 'paused').map((l) => l.direction) };
  }
  const flush = () => new Promise(setImmediate);
  const driveTo = (at) => async (ctx) => { await flush(); ctx.advance(at); await flush(); };
  const deepRun = await runWf({ ...wfArgsBase, deep_mode: true, deep_converge_streak: 1, time_budget_s: 3600 });
  ok(deepRun.lanes.length === 1 && deepRun.reads === 1 && deepRun.finalize
    && deepRun.lanes[0].input.deadline_epoch === EPOCH + 2805
    && deepRun.lanes[0].input.round_tail_s === 0 && deepRun.lanes[0].input.budget === 3
    && !!deepRun.lanes[0].input.state_dir,
  'budgeted deep_mode burst receives deadline_epoch <= reserve (with 15s lateness margin), round_tail_s=0, keeps budget=3 and state_dir');
  const hangRun = await runWf({ ...wfArgsBase, phases: 'kernel,final', budget: 1, time_budget_s: 3650,
    state: { eval_dir: '/eval', baseline_throughput_tok_s: 100, kernelQueue: [{ short_name: 'won', pct_gpu_time: 20 }] } },
    { hang: true, hangToS: 2921 });
  ok(hangRun.finalize && hangRun.paused.includes('won') && hangRun.lanes.length === 1,
    'a stalled non-AgentX lane is abandoned at the reserve boundary, paused, and Finalize runs');
  const sharedFail = await runWf({ ...wfArgsBase, phases: 'kernel,final', budget: 2, gpu_ids: '0,1', time_budget_s: 3650,
    state: { eval_dir: '/eval', baseline_throughput_tok_s: 100,
      kernelQueue: [{ short_name: 'a', pct_gpu_time: 20 }, { short_name: 'b', pct_gpu_time: 20 }] } },
    { clocks: () => null });
  ok(sharedFail.lanes.length === 0 && sharedFail.finalize && sharedFail.paused.includes('a') && sharedFail.paused.includes('b'),
    'shared failed clock read pauses parallel non-AgentX lanes and reaches Finalize without launching unguarded');
  const kfPause = await runWf({ ...wfArgsBase, phases: 'head,final', budget: 1, kernel_fusion: true, time_budget_s: 3650,
    state: { eval_dir: '/eval', baseline_throughput_tok_s: 100,
      headQueue: [{ device_kernel: 'bad', short_name: 'gemm0', entity_kind: 'gpu_kernel', op_kind: 'gemm', pct_gpu_time: 40 }],
      kernelQueue: [{ short_name: 'kf_c2', pct_gpu_time: 20, fusion_id: 'c2' }],
      kernel_fusion: { status: 'profiled', recommended: ['c2'], candidates: [{ id: 'c2', level: 'L1', region: 'norm quant',
        kernels: ['norm', 'quant'], seam: { target_callable: 'pkg.norm:fused' }, region_pct_device_time: 8,
        est_gain_pct_expected: 1.5, phases: ['DECODE'] }] } } },
    { hook: (label, adv) => { if (label === 'extract_op gemm0') adv(35); if (label === 'extract kf_c2') adv(2940); } });
  ok(kfPause.lanes.length === 0 && kfPause.finalize && kfPause.paused.includes('kf_c2:kf_c2')
    && !kfPause.result.state.history.ledger.some((l) => l.direction === 'kf_c2:kf_c2' && l.verdict === 'dead_end')
    && kfPause.result.kernel_fusion.outcomes.some((o) => o.short_name === 'kf_c2:kf_c2' && o.verdict === 'paused')
    && kfPause.result.state.kernelQueue.some((q) => q.short_name === 'kf_c2'),
  'KernelFusion reserve skip logs paused (not dead_end), exposes it in outcomes, and restores kernelQueue');
  const mkTest = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'tests', 'test_mega.js'), 'utf8');
  const megaSandbox = new Function('require', '__dirname',
    mkTest.slice(mkTest.indexOf("'use strict'"), mkTest.indexOf('const pairs =')) + '\nreturn sandbox')(
    require, path.join(ROOT, 'kernel_workflow', 'tests'));
  for (const [tag, tbS, megaS, expectS, expectTurnS] of [
    ['mega < reserve', 25200, 3600, 3600, 900],
    ['default 8h mega < reserve', 86400, undefined, 28800, 10800],
    ['reserve < mega', 7200, 28800, 5685, 2985],
  ]) {
    const opt = { ...wfArgsBase, phases: 'kernel,final', budget: 1, gpu_ids: '0,1', kernel_fusion: true,
      kf_mega_mode: true, time_budget_s: tbS, kf_mega_args: megaS ? { mega_time_budget_s: megaS } : {},
      state: { eval_dir: '/eval', baseline_throughput_tok_s: 100,
        kernelQueue: [{ short_name: 'kf_c5', pct_gpu_time: 20, fusion_id: 'c5' }],
        kernel_fusion: { status: 'profiled', recommended: ['c5'], candidates: [{ id: 'c5', level: 'L3',
          region: 'GEMM + all-reduce', mega: true, required_gpu_count: 2, kernels: ['gemm', 'reduce'],
          seam: { target_callable: 'pkg.tp:Row.forward' }, region_pct_device_time: 8,
          est_gain_pct_expected: 4, phases: ['DECODE'] }] } } };
    const mr = await runWf(opt);
    const input = mr.lanes[0] && mr.lanes[0].input;
    const dlS = input ? input.deadline_epoch - EPOCH : -1;
    const sb = megaSandbox({ args: input, deadline: input.deadline_epoch, clock: [dlS, dlS, dlS], replies: {
      'mega:clock': { ok: true, out: String(EPOCH) }, 'clock mega-': { ok: true, out: String(EPOCH) },
      'mega:calibrate': { positive_control: { control_pairs_pct: [-6, -7, -5.5, -7.1], null_pairs_pct: [0.2, -0.5, 0.1, 0.4] } },
      'mega:plan r1': { lanes: [{ lane_id: 'a', goal: 'g' }] } } });
    const before = await sb.MEGA_STRATEGY.beforeRound(1);
    const plan = await sb.MEGA_STRATEGY.plan(1, 99, before);
    await sb.MEGA_STRATEGY.author(1, plan.directions[0]);
    const turnS = Number((/"TURN_S":\s*(\d+)/.exec(sb.calls.find((c) => c.label.startsWith('mega:author')).prompt) || [])[1]);
    ok(input.mode === 'mega' && input.budget === 99 && dlS === expectS && sb.deadline() - EPOCH === expectS && turnS === expectTurnS,
      `non-AgentX mega (${tag}): deadline=${dlS}s (expected ${expectS}s), turnS=${turnS}s (expected ${expectTurnS}s)`);
    if (tag === 'mega < reserve') {
      // P2.5: clamped mega budget starts at dispatch (360s setup leaves 3240s, below 2700+600 minimum).
      const sbSetup = megaSandbox({ args: input, deadline: input.deadline_epoch, clock: [3240, 3240, 3240], replies: {
        'mega:clock': { ok: true, out: String(EPOCH + 360) }, 'clock mega-': { ok: true, out: String(EPOCH + 360) } } });
      const bSetup = await sbSetup.MEGA_STRATEGY.beforeRound(1);
      ok(bSetup.stop === true && sbSetup.deadline() - (EPOCH + 360) === 3240,
        'non-AgentX mega starts its clamped budget at dispatch (360s setup leaves 3240s and stops before round 1)');
    }
  }

  // Round-2 regressions (P1.1-P1.4, P2.1-P2.3)
  console.log('\n# round-2 regressions (fence order, delayed/fractional clock, hung slot, no-budget fallback, deep refusal, late KB)');
  const hOpts = (extra = {}) => ({ ...wfArgsBase, phases: 'head,final', head_budget: 1,
    state: { eval_dir: '/eval', baseline_throughput_tok_s: 100, headQueue: [{
      device_kernel: 'live', short_name: 'gemm1', entity_kind: 'gpu_kernel', op_kind: 'gemm', pct_gpu_time: 40 }] }, ...extra });
  const plan2 = (label) => (label === 'bakeoff gemm1'
    ? { gate: 'author_recommended', author_plan: [{ language: 'triton', route: 'author' }, { language: 'hip', route: 'author' }] }
    : undefined);
  // P1.1a: waiting 2-GPU lease must not run extract b after reserve fires at +400.
  const qWait = await runWf({ ...wfArgsBase, phases: 'kernel,final', budget: 2, gpu_ids: '0,1', time_budget_s: 500,
    state: { eval_dir: '/eval', baseline_throughput_tok_s: 100,
      kernelQueue: [{ short_name: 'won', pct_gpu_time: 20, required_gpu_count: 2 }, { short_name: 'b', pct_gpu_time: 20 }] } },
    { onLane: () => NEVER, hook: (l) => (l === 'extract b' ? NEVER : undefined), drive: driveTo(400) });
  ok(qWait.finalize && !qWait.labels.includes('extract b') && qWait.afterBoundary[0] === 'fence:finalize'
    && qWait.active().length === 0 && qWait.paused.includes('won') && qWait.paused.includes('b'),
  'P1.1: waiting Milestone lease skips extract b after reserve and enters fence:finalize directly');
  // P1.1b + P2.3: winning sibling + stalled sibling -> fence first, winner stays pending, late loser cannot mutate kb_recall.kernel.
  let releaseSib;
  const sib = await runWf({ ...wfArgsBase, phases: 'kernel,final', budget: 2, gpu_ids: '0,1', time_budget_s: 3650,
    state: { eval_dir: '/eval', baseline_throughput_tok_s: 100,
      kernelQueue: [{ short_name: 'a', pct_gpu_time: 20 }, { short_name: 'b', pct_gpu_time: 20 }] } },
    { onLane: (_, n) => (n === 1 ? { final_geomean: 2, final_patch: '/won', warm_start: { slug: 'first' } }
      : new Promise((res) => { releaseSib = res; })), drive: driveTo(2920) });
  const sibSnap = JSON.stringify(sib.result);
  releaseSib({ final_geomean: 2, warm_start: { slug: 'late' }, llm_timeline: { events: ['late'] } });
  await flush();
  ok(sib.finalize && sib.afterBoundary[0] === 'fence:finalize' && !sib.labels.includes('integrate a')
    && !sib.labels.includes('profiler:reprofile m1') && !sib.labels.includes('architect:experience m1')
    && (sib.result.state?.pending_integrations || []).some((p) => p.short_name === 'a'),
  'P1.1: mixed Milestone bypasses integrate/reprofile/experience at reserve and keeps winner in pending_integrations');
  ok(JSON.stringify(sib.result) === sibSnap
    && (sib.result.kb_recall?.kernel || []).map((e) => e.slug).join(',') === 'first',
  'P2.3: late abandoned child resolving after return does not mutate kb_recall.kernel');
  // P1.1c: 300s timed search bypasses hung architect:experience m1 at +210 and preserves final checkpoint writes.
  const timedExp = await runWf({ ...wfArgsBase, time_budget_s: 300, search_budget_s: 300 },
    { onLane: () => NEVER, checkpoint: true, hook: (l) => (l === 'architect:experience m1' ? NEVER : undefined), drive: driveTo(210) });
  ok(timedExp.finalize && !timedExp.labels.includes('architect:experience m1')
    && timedExp.afterBoundary.includes('fence:finalize') && timedExp.afterBoundary.includes('persist-e2e-checkpoint:final/e2e_validation.json')
    && timedExp.active().length === 0,
  'P1.1: 300s timed search bypasses hung experience update and fences while preserving required checkpoints');
  // P1.1d: deep stalled with on-disk patch bypasses harvest/curate/integrate/feedback.
  const deepStall = await runWf(hOpts({ deep_mode: true, deep_backends: 'triton:optimize', time_budget_s: 3650 }),
    { onLane: () => NEVER, drive: driveTo(2920), hook: (l) => (l.startsWith('harvest ')
      ? { lanes: [{ uid: 'gemm1::triton', has_state: true, cumulative: 2, vs_live: 2, eval_dir: '/state/r1', patch: '/state/r1/patch.diff' }] }
      : undefined) });
  ok(deepStall.finalize && deepStall.afterBoundary[0] === 'fence:finalize' && !deepStall.labels.some((l) => /^(harvest|curate|integrate|feedback)/.test(l)),
    'P1.1: stalled deep mode with on-disk patch skips harvest/curate/integrate/feedback before fence:finalize');
  // P1.2: delayed +5s ticks stay <= reserve (+2880) and 48h fractional rungs share one cutoff.
  const late5 = await runWf({ ...wfArgsBase, time_budget_s: 3600 },
    { timerLagMs: 5000, clocks: (_, adv) => { adv(64); return { epoch: EPOCH + 64 }; } });
  ok(late5.lanes.length > 0 && late5.lanes.every((l) => l.input.deadline_epoch <= EPOCH + 2880),
    'P1.2: delayed +5s ticks still produce deadline_epoch <= reserve (+2880)');
  const h48 = await runWf({ ...wfArgsBase, time_budget_s: 172800 },
    { onLane: (_, n, ctx) => { if (n === 1) ctx.advance(168.75); return { final_geomean: 1 }; } });
  ok(h48.lanes.length === 2 && h48.lanes[0].input.deadline_epoch === h48.lanes[1].input.deadline_epoch
    && h48.lanes[0].input.deadline_epoch === EPOCH + 169100,
  'P1.2: 48h fractional rungs (84375ms) produce one identical cached deadline_epoch');
  // P2.2: inner clock timer is cleared immediately on reserve, with zero post-return logs.
  const stallClk = await runWf({ ...wfArgsBase, phases: 'kernel,final', budget: 1, time_budget_s: 3650,
    state: { eval_dir: '/eval', baseline_throughput_tok_s: 100, kernelQueue: [{ short_name: 'won', pct_gpu_time: 20 }] } },
    { hook: (l, adv) => { if (l === 'extract won') adv(2819); }, clocks: () => NEVER, drive: driveTo(2920) });
  const clkLogN = stallClk.logs.length;
  stallClk.advance(2979); await flush();
  ok(stallClk.finalize && stallClk.active().length === 0 && stallClk.logs.length === clkLogN,
    'P2.2: stalled clock clears its inner timeout timer at reserve with zero post-return logs');
  // P1.3: hung parent clock on concurrency=1 does not queue a second retry; run_start_epoch avoids the read entirely.
  const { createRuntime } = await import(path.resolve(ROOT, 'interface', 'runtime', 'engine', 'run_workflow.mjs'));
  {
    const timers = new Set(), queued = []; let now = 0;
    const rt = createRuntime({ backend: { name: 'claude', runAgent: async ({ label }) => (
      label === 'clock' ? NEVER : { text: JSON.stringify({ ...wfAnswer(label), editable: true }) }) },
    concurrency: 1, log: () => {}, schemaRetries: 0 });
    const set = (fn, d) => { const t = { fn, at: now + d / 1000, unref() {} }; timers.add(t); return t; };
    execWf(JSON.parse(JSON.stringify({ ...wfArgsBase, phases: 'kernel,final', budget: 1, time_budget_s: 3650,
      state: { eval_dir: '/eval', baseline_throughput_tok_s: 100, kernelQueue: [{ short_name: 'won', pct_gpu_time: 20 }] } })),
    async (p, o) => { queued.push([now, o.label]); return rt.agent(p, o); },
    async () => { throw new Error('unexpected lane'); }, rt.parallel, () => {}, () => {},
    { env: { GEAK_LIVE_TRACE: '0' } }, set, undefined, (t) => timers.delete(t));
    await flush();
    for (;;) {
      const t = [...timers].sort((a, b) => a.at - b.at)[0];
      if (!t || t.at > 600) break;
      timers.delete(t); now = t.at; t.fn(); await flush();
    }
    ok(queued.filter(([, l]) => l === 'clock').length === 1,
      'P1.3: hung parent clock on concurrency=1 queues only one clock call (no retry stacked behind hung slot)');
    const noClk = await runWf({ ...wfArgsBase, phases: 'kernel,final', budget: 1, time_budget_s: 3650, run_start_epoch: EPOCH,
      state: { eval_dir: '/eval', baseline_throughput_tok_s: 100, kernelQueue: [{ short_name: 'won', pct_gpu_time: 20 }] } });
    ok(noClk.reads === 0 && noClk.lanes.length === 1 && noClk.lanes[0].input.deadline_epoch === EPOCH + 2920,
      'P1.3: valid host run_start_epoch bypasses the clock agent entirely');
  }
  // P1.4: unbudgeted serial null child retries and tries next language; local fast cap still tries next language.
  const nbNull = await runWf(hOpts(), { hook: plan2, onLane: (_, n) => (n === 1 ? null : { final_geomean: 1 }) });
  ok(nbNull.lanes.map((l) => l.input.target_language).join(',') === 'triton,triton,hip'
    && nbNull.paused.length === 0 && nbNull.logs.some((m) => m.includes('died transiently')),
  'P1.4: unbudgeted serial genuine null child preserves transient retry and HIP fallback');
  const nbCap = await runWf(hOpts({ fast_mode: true, fast_head_workflow_ms: 3000 }),
    { hook: plan2, onLane: (_, n) => (n === 1 ? NEVER : { final_geomean: 1 }), drive: driveTo(4) });
  ok(nbCap.lanes.map((l) => l.input.target_language).join(',') === 'triton,hip' && nbCap.paused.length === 0,
    'P1.4: unbudgeted serial fast_head_workflow_ms cap preserves HIP fallback with no reserve pause');
  const bCap = await runWf(hOpts({ time_budget_s: 3650, fast_mode: true, fast_head_workflow_ms: 60000 }),
    { hook: plan2, onLane: () => NEVER, drive: async (ctx) => { await flush(); ctx.advance(60); await flush(); ctx.advance(120); await flush(); } });
  ok(bCap.lanes.map((l) => l.input.target_language).join(',') === 'triton,hip' && bCap.paused.length === 0 && bCap.finalize,
    'P1.4: budgeted shorter fast_head_workflow_ms cap still tries HIP instead of falsely pausing as reserve');
  // P2.1: deep refused wave never increments l.ran, harvest/curate, or convergence streak.
  for (const streak of [1, 2]) {
    const dr = await runWf(hOpts({ deep_mode: true, deep_backends: 'triton:optimize', time_budget_s: 3650, deep_converge_streak: streak }),
      { clocks: (i) => (i <= 2 ? null : { epoch: EPOCH }) });
    ok(dr.lanes.length === 0 && dr.finalize && dr.paused.includes('gemm1::triton')
      && !dr.labels.some((l) => /^(harvest|curate)/.test(l))
      && !dr.logs.some((m) => m.includes('CONVERGED')),
    `P2.1: deep refused wave (converge=${streak}) pauses without harvest/curate or false convergence`);
  }

  // Round-3 regressions (extraction/bakeoff retries, ordinary winners, deep harvest preserve, 2-slot hung clock, host lag, later mega)
  console.log('\n# round-3 regressions (retries, ordinary winners, deep preserve, 2-slot hung clock, host lag, later mega)');
  for (const type of ['baseline', 'null', 'reject']) {
    let first = true;
    const rx = await runWf({ ...wfArgsBase, phases: 'kernel,final', budget: 1, time_budget_s: 3650,
      state: { eval_dir: '/eval', baseline_throughput_tok_s: 100, kernelQueue: [] } },
    { hook: (l, a) => {
      if (l === 'architect:plan m1') { a(30); return { kernel_candidates: [{ short_name: 'won', pct_gpu_time: 20 }] }; }
      if (l === 'extract won' && first) {
        first = false; a(2921);
        if (type === 'reject') return Promise.reject(new Error('transient'));
        if (type === 'null') return null;
        return { ...wfAnswer(l), baseline_frozen: false };
      }
    } });
    ok(rx.labels.filter((l) => l === 'extract won').length === 1 && rx.paused.includes('won')
      && rx.afterBoundary[0] === 'fence:finalize',
    `R3 P1.1: extraction ${type} crossing reserve skips retry/recapture and pauses straight to fence:finalize`);
  }
  let firstEx = true;
  const t300 = await runWf({ ...wfArgsBase, time_budget_s: 300, search_budget_s: 300 },
    { checkpoint: true, hook: (l, a) => {
      if (l === 'architect:re-strategize') a(10);
      if (l === 'extract won') {
        if (!firstEx) return NEVER;
        firstEx = false; a(211); return { ...wfAnswer(l), baseline_frozen: false };
      }
    }, drive: driveTo(211) });
  ok(t300.labels.filter((l) => l === 'extract won').length === 1 && t300.afterBoundary.includes('fence:finalize')
    && t300.afterBoundary.includes('persist-e2e-checkpoint:final/e2e_validation.json') && t300.active().length === 0,
  'R3 P1.1: 300s timed search skips extraction recapture past reserve and fences cleanly');
  for (const kind of ['null', 'reject']) {
    const bk = await runWf(hOpts({ time_budget_s: 3650 }), { hook: (l, a) => {
      if (l === 'extract_op gemm1') a(30);
      if (l === 'bakeoff gemm1') { a(2921); return kind === 'null' ? null : Promise.reject(new Error('transient')); }
    } });
    ok(bk.labels.filter((l) => l === 'bakeoff gemm1').length === 1 && bk.afterBoundary[0] === 'fence:finalize',
      `R3 P1.1: head bakeoff ${kind} crossing reserve skips retry and fences cleanly`);
  }
  const kfOrd = await runWf({ ...wfArgsBase, phases: 'kernel,final', budget: 2, gpu_ids: '0,1',
    kernel_fusion: true, time_budget_s: 3650,
    state: { eval_dir: '/eval', baseline_throughput_tok_s: 100,
      kernelQueue: [{ short_name: 'won', pct_gpu_time: 20 }, { short_name: 'b', pct_gpu_time: 20 }] } },
  { onLane: (_, n) => (n === 1 ? { final_geomean: 2, final_patch: '/won' } : NEVER), drive: driveTo(2920) });
  ok((kfOrd.result.state?.pending_integrations || []).some((p) => p.short_name === 'won') && kfOrd.paused.includes('b'),
    'R3 P1.2: ordinary Milestone winner stays pending when sibling stalls even with kernel_fusion=true');
  const kfEarly = await runWf({ ...wfArgsBase, phases: 'kernel,final', budget: 2, gpu_ids: '0,1',
    kernel_fusion: true, time_budget_s: 3650,
    state: { eval_dir: '/eval', baseline_throughput_tok_s: 100,
      kernelQueue: [{ short_name: 'won', pct_gpu_time: 20 }, { short_name: 'b', pct_gpu_time: 20 }] } },
  { onLane: (_, n, ctx) => { if (n === 1) return { final_geomean: 2, final_patch: '/won' }; ctx.advance(2830); return { final_geomean: 1 }; } });
  ok((kfEarly.result.accepted_kernels || []).some((k) => k.short_name === 'won'),
    'R3 P1.2: ordinary Milestone winner 90s before reserve is still accepted with kernel_fusion=true');
  const serWin = await runWf(hOpts({ time_budget_s: 3650 }), { hook: (l, a) => {
    if (l === 'extract_op gemm1') a(330);
    if (l === 'bakeoff gemm1') { a(2921); return wfAnswer(l); }
  } });
  ok((serWin.result.state?.pending_integrations || []).some((p) => p.short_name === 'gemm1' && p.apply_env === 'WIN=1')
    && serWin.lanes.length === 0 && serWin.afterBoundary[0] === 'fence:finalize',
  'R3 P1.2: serial direct-light winner returning past reserve is preserved in pending_integrations');
  for (const at of [2830, 2921]) {
    const dp = await runWf(hOpts({ deep_mode: true, deep_backends: 'triton:optimize', time_budget_s: 3650, deep_converge_streak: 1 }),
      { hook: (l, a) => {
        if (l === 'extract_op gemm1') a(30);
        if (l.startsWith('harvest ')) {
          if (l === 'harvest gemm1 w1') a(at);
          return { lanes: [{ uid: 'gemm1::triton', has_state: true, cumulative: 2, vs_live: 2,
            eval_dir: '/state/r1', patch: '/state/r1/patch.diff' }] };
        }
      }, onLane: () => ({ authored: true, final_geomean: 2, final_patch: '/won', eval_dir: '/eval/winner' }) });
    ok(!dp.labels.includes('curate gemm1 w1')
      && (dp.result.state?.pending_integrations || []).some((p) => p.inputs?.KERNEL_RESULT?.code_patch === '/state/r1/patch.diff'),
    `R3 P1.3: deep harvest at +${at} skips curate and preserves patch in pending_integrations`);
  }
  {
    const deepOpt = hOpts({ gpu_ids: '0,1', serving_gpu: '0,1', tp: 2, deep_mode: true,
      deep_backends: 'triton:optimize,hip:author', time_budget_s: 3650, deep_converge_streak: 1 });
    const mkEntry = (lang, g) => ({ uid: `gemm1::${lang}`, has_state: true, vs_live: g, best_ms: 2 / g,
      cumulative: g, eval_dir: `/eval/gemm1/${lang}/1`, patch: `/eval/gemm1/${lang}/1/final_patch.diff` });
    const rejected = { gate: 'rejected', ab_complete: true, e2e_throughput_tok_s: 100, ref_med: 100, cand_med: 100,
      parity_kind: 'byte_exact', output_parity: 'fail', e2e_delta_pct: 0, reason: 'parity fail vs true baseline' };
    const accepted = { gate: 'accepted', ab_complete: true, output_parity: 'pass', parity_kind: 'accuracy',
      ref_med: 100, cand_med: 103, e2e_throughput_tok_s: 103, e2e_delta_pct: 3, accepted_overlay: '/overlay/h' };
    for (const at of [2921, 2830]) {
      let release;
      const r = await runWf(deepOpt, {
        hook: (l, a) => {
          if (l === 'extract_op gemm1') a(30);
          if (l === 'bakeoff gemm1') return { ...plan2(l), best_known_ms: 2 };
          if (l.startsWith('harvest ')) return { lanes: [mkEntry('triton', 2), mkEntry('hip', 1.8)] };
          if (l === 'integrate gemm1::triton g1') return new Promise((res) => { release = res; });
        },
        onLane: (input) => ({ authored: true, final_geomean: 2,
          eval_dir: mkEntry(input.target_language, 2).eval_dir, final_patch: mkEntry(input.target_language, 2).patch }),
        drive: async (ctx) => {
          await flush();
          if (!release) throw new Error('first deep gate not dispatched');
          if (at > 2920) { ctx.advance(2920); await flush(); }
          ctx.advance(at); release(rejected); await flush();
        },
      });
      const patches = (r.result.state?.pending_integrations || []).map((p) => p.inputs?.KERNEL_RESULT?.code_patch);
      ok(patches.length === 1 && patches[0] === '/eval/gemm1/hip/1/final_patch.diff',
        `R4 P1: deep completed Triton rejection at +${at} preserves untested HIP (not Triton) in pending_integrations`);
      const forward = [];
      const rr = await runWf({ ...deepOpt, phases: 'final', state: r.result.state }, {
        hook: (l, _, prompt) => {
          if (l.startsWith('finish-integrate')) {
            const hasTriton = prompt.includes('/eval/gemm1/triton/1/');
            const hasHip = prompt.includes('/eval/gemm1/hip/1/');
            forward.push([l, hasTriton, hasHip]);
            return hasHip ? accepted : rejected;
          }
        },
      });
      ok(forward.length === 1 && forward[0][0] === 'finish-integrate gemm1' && !forward[0][1] && forward[0][2]
        && (rr.result.accepted_heads || []).some((h) => h.backend === 'hip'),
      `R4 P1: final-only resume after +${at} forwards HIP (not Triton) and accepts hip`);
    }
    let releaseInc;
    const rInc = await runWf(deepOpt, {
      hook: (l, a) => {
        if (l === 'extract_op gemm1') a(30);
        if (l === 'bakeoff gemm1') return { ...plan2(l), best_known_ms: 2 };
        if (l.startsWith('harvest ')) return { lanes: [mkEntry('triton', 2), mkEntry('hip', 1.8)] };
        if (l === 'integrate gemm1::triton g1') return new Promise((res) => { releaseInc = res; });
      },
      onLane: (input) => ({ authored: true, final_geomean: 2,
        eval_dir: mkEntry(input.target_language, 2).eval_dir, final_patch: mkEntry(input.target_language, 2).patch }),
      drive: async (ctx) => {
        await flush();
        if (!releaseInc) throw new Error('first deep gate not dispatched');
        ctx.advance(2920); await flush();
        ctx.advance(2921); releaseInc({ gate: 'incomplete', ab_complete: false, reason: 'ab incomplete' }); await flush();
      },
    });
    const incPatches = (rInc.result.state?.pending_integrations || []).map((p) => p.inputs?.KERNEL_RESULT?.code_patch);
    ok(incPatches.length === 1 && incPatches[0] === '/eval/gemm1/triton/1/final_patch.diff',
      'R4 P1: incomplete Triton A/B at +2921 is still preserved in pending_integrations');
  }
  {
    const timers = new Set(), queued = [], backendCalls = []; let now = 0, complete = false;
    const set = (fn, d) => { const t = { fn, at: now + d / 1000, unref() {} }; timers.add(t); return t; };
    const rt = createRuntime({ backend: { name: 'claude', runAgent: async ({ label }) => {
      backendCalls.push([now, label]);
      if (label === 'clock') return NEVER;
      if (label === 'extract b') await new Promise((res) => set(res, 301000));
      return { text: JSON.stringify({ ...wfAnswer(label), editable: true }) };
    } }, concurrency: 2, log: () => {}, schemaRetries: 0 });
    const go = execWf(JSON.parse(JSON.stringify({ ...wfArgsBase, phases: 'kernel,final', budget: 2, gpu_ids: '0,1', time_budget_s: 3650,
      state: { eval_dir: '/eval', baseline_throughput_tok_s: 100,
        kernelQueue: [{ short_name: 'won', pct_gpu_time: 20 }, { short_name: 'b', pct_gpu_time: 20 }] } })),
    async (p, o) => { queued.push([now, o.label]); return rt.agent(p, o); },
    async () => { throw new Error('unexpected lane'); }, rt.parallel, () => {}, () => {},
    { env: { GEAK_LIVE_TRACE: '0' } }, set, undefined, (t) => timers.delete(t));
    go.then(() => { complete = true; });
    await flush();
    for (;;) {
      const t = [...timers].sort((a, b) => a.at - b.at)[0];
      if (!t || t.at > 4551) break;
      timers.delete(t); now = t.at; t.fn(); await flush();
    }
    ok(complete && backendCalls.filter(([, l]) => l === 'clock').length === 1
      && queued.filter(([, l]) => l === 'clock').length === 1,
    'R3 P1.4: hung clock on concurrency=2 stays latched across lanes and workflow finishes on slot 2');
  }
  const hostLag = await runWf({ ...wfArgsBase, phases: 'kernel,final', budget: 1, time_budget_s: 3650, run_start_epoch: EPOCH,
    state: { eval_dir: '/eval', baseline_throughput_tok_s: 100, kernelQueue: [] } },
  { timerLagMs: 5000, hook: (l, a) => {
    if (l === 'architect:plan m1') { a(30); return { kernel_candidates: [{ short_name: 'won', pct_gpu_time: 20 }] }; }
    if (l === 'extract won') a(2921);
  } });
  ok(hostLag.reads === 0 && hostLag.lanes.length === 0 && hostLag.paused.includes('won'),
    'R3 P1.5: valid host run_start_epoch still applies elapsed-ladder lag margin on parent admission');
  for (const [offset, second, host] of [[57, 60, false], [0, 59, false], [0, 59, true]]) {
    const o = { ...wfArgsBase, phases: 'kernel,final', budget: 2, gpu_ids: '0,1', kernel_fusion: true, kf_mega_mode: true,
      time_budget_s: 25200, kf_mega_args: { mega_time_budget_s: 3600 }, ...(host ? { run_start_epoch: EPOCH } : {}),
      state: { eval_dir: '/eval', baseline_throughput_tok_s: 100,
        kernelQueue: [{ short_name: 'won', pct_gpu_time: 60 }, { short_name: 'kf_c5', pct_gpu_time: 20, fusion_id: 'c5' }],
        kernel_fusion: { status: 'profiled', recommended: ['c5'], candidates: [{ id: 'c5', level: 'L3',
          region: 'GEMM + all-reduce', mega: true, required_gpu_count: 2, kernels: ['gemm', 'reduce'],
          seam: { target_callable: 'pkg.tp:Row.forward' }, region_pct_device_time: 8,
          est_gain_pct_expected: 4, phases: ['DECODE'] }] } } };
    const ml = await runWf(o, { clocks: (_, a) => { a(offset); return { epoch: EPOCH + offset }; },
      onLane: (_, n, ctx) => { if (n === 1) ctx.advance(second); return { final_geomean: 1 }; } });
    const fromDisp = ml.lanes[1].input.deadline_epoch - EPOCH - second;
    ok(ml.lanes[1].input.mode === 'mega' && fromDisp <= 3600 && fromDisp > 3000,
      `R3 P2.1: later mega dispatch (offset=${offset}, at=${second}, host=${host}) stays <= 3600s (${fromDisp}s)`);
  }

  console.log("\n# Validate's deadline: the Director starts no block that cannot finish");
  // The Kimi K3.1 run: the reserve held one canonical pair, the Director started a repeat pair with
  // 81min left, and the run was killed inside it, before the Director returned.
  const vd = guardsFor({ finalStarted: true });
  vd.advance(vd.remainingMs() - 200 * 60000);
  const v = await vd.validateDeadlineArgs();
  ok(v.VALIDATE_DEADLINE_EPOCH === EPOCH + 190 * 60 && v.VALIDATE_BLOCK_S === 4800,
    'with 200min left the Director must return within 190min (the workflow keeps 10min to return), and a ' +
    'block is one 3600s window plus 20min');
  ok(vd.reads.length === 1 && vd.reads[0].opts.phase === 'Validate' && vd.reads[0].opts.label === 'clock'
    && /the Director returns within ~190min/.test(vd.logs.join('\n')), 'one clock read, and the log says it');
  const cached = guardsFor({ windowMin: 300 });
  await cached.laneDeadlineArgs('lane k', 'HeadKernel');
  cached.advance((300 + 35) * 60000);
  const vc = await cached.validateDeadlineArgs();
  ok(cached.reads.length === 1 && vc.VALIDATE_DEADLINE_EPOCH === EPOCH + (335 + 190) * 60,
    "a clock read during the search is reused: the deadline is the run's end less 10min, wherever it was read");
  const iso = guardsFor({ A: { workload_kind: 'agentx_trace_replay', validation_measurement_mode: 'isolated_server',
    validation_replicas: 3 }, finalStarted: true });
  ok((await iso.validateDeadlineArgs()).VALIDATE_BLOCK_S === 3 * 4800,
    'under isolated_server a block is one fresh server per replica');
  const blindV = guardsFor({ finalStarted: true, clock: () => null });
  ok(Object.keys(await blindV.validateDeadlineArgs()).length === 0
    && /wall clock unreadable, so the Director gets no deadline/.test(blindV.logs.join('\n')),
  'an unreadable clock gives the Director no deadline, and says so');
  const fixed = guardsFor({ A: {}, finalStarted: true });
  const unbudgeted = guardsFor({ budgetMs: null, finalStarted: true });
  ok(Object.keys(await fixed.validateDeadlineArgs()).length === 0 && fixed.reads.length === 0
    && Object.keys(await unbudgeted.validateDeadlineArgs()).length === 0 && unbudgeted.reads.length === 0,
  'a synthetic or unbudgeted run reads no clock and adds nothing to the Director brief');
  const brief = src.slice(src.indexOf("roleAgent('director', 'validate', "), src.indexOf("label: 'director:validate'"));
  ok(/\n      \.\.\.\(await validateDeadlineArgs\(\)\),\n    \}\),\n    \{ phase: 'Validate', $/.test(brief),
    'the Director brief spreads the deadline into its inputs, last, so {} leaves the prompt unchanged');
  const directorRole = fs.readFileSync(path.join(ROOT, 'e2e_workflow', 'roles', 'director.md'), 'utf8');
  ok(/\*\*When `VALIDATE_DEADLINE_EPOCH` is in your inputs\*\*/.test(directorRole)
    && directorRole.includes('`VALIDATE_BLOCK_S` seconds'), 'roles/director.md says what both inputs are for');

  const rbwStart = src.indexOf('async function reserveBoundedWorkflow(');
  const rbwEnd = src.indexOf('\n}', src.indexOf('function logLaneAtReserve(')) + 2;
  ok(rbwStart !== -1 && rbwEnd > rbwStart, 'reserveBoundedWorkflow and its race located');
  const laneHarness = ({ short = false, deadline = {}, capMs = null, result }) => {
    const calls = [], logs = [];
    const fn = new Function('laneWindowShort', 'laneDeadlineArgs', 'workflow', 'laneArgs', 'noteKernelKB',
      'laneReserveCapMs', 'setTimeout', 'clearTimeout', 'log', 'megaLaneFit',
      `${src.slice(rbwStart, rbwEnd)}\nreturn reserveBoundedWorkflow;`)(
      () => short, async () => deadline, (ref, args) => { calls.push(args); return result; },
      (a) => ({ ...a, lane_defaults: true }), (r) => r, () => capMs,
      (cb) => { if (result === NEVER) cb(); return 1; }, () => {}, (m) => logs.push(String(m)),
      (a) => a);   // a non-mega lane's args pass megaLaneFit unchanged
    return { run: () => fn({ scriptPath: 'kernel_lane.js' }, { kernel_path: '/task' }, 'k'), calls, logs };
  };
  const LANE = { final_patch: 'p', final_geomean: 1.2 };
  const plain = laneHarness({ result: Promise.resolve(LANE) });
  ok(await plain.run() === LANE && plain.calls[0].lane_defaults && !('deadline_epoch' in plain.calls[0]),
    'guards off: the plain lane call, lane defaults injected and nothing added');
  const timed = laneHarness({ deadline: { deadline_epoch: 7, no_stop_s: 9 }, capMs: 60000, result: Promise.resolve(LANE) });
  ok(await timed.run() === LANE && timed.calls[0].deadline_epoch === 7 && timed.calls[0].no_stop_s === 9
    && timed.calls[0].lane_defaults, 'a trace replay hands the lane its round deadline beside the lane defaults');
  const hungLane = laneHarness({ capMs: 60000, result: NEVER });
  ok(await hungLane.run() === null && /still running at the final reserve/.test(hungLane.logs.join('\n')),
    'a lane still running at the boundary is abandoned (null) so Finalize starts on time');
  const refused = laneHarness({ short: true, result: Promise.resolve(LANE) });
  ok(await refused.run() === null && refused.calls.length === 0, 'a lane refused by the start check never runs');

  console.log(failures ? `\nFAILED (${failures})` : '\nPASS');
  process.exit(failures ? 1 : 0);
})();
