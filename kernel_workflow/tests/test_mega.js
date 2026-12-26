#!/usr/bin/env node
// mode=mega (docs/mega/LEAN.md): the gates decided in code, the calibration check, the lane plan (investment
// floor, slots, rewind), verify only above the best, the finalist install, and the role fragments.
'use strict';
const fs = require('fs');
const path = require('path');
const WF = path.join(__dirname, '..');
const src = fs.readFileSync(path.join(WF, 'kernel_lane.js'), 'utf8');
let failed = 0;
const ok = (c, m) => { console.log(`  ${c ? 'ok' : 'FAIL'}: ${m}`); if (!c) failed += 1; };

const start = src.indexOf('// mode=mega reads a role file');
const end = src.indexOf('\n};\n', src.indexOf('const MEGA_STRATEGY = {')) + 3;
const block = src.slice(start, end);

// A sandbox around the mega block: agents are scripted by label prefix.
function sandbox(opts = {}) {
  const calls = [];
  const replies = opts.replies || {};
  const agentT = async (prompt, o) => {
    calls.push({ label: o.label, prompt });
    const key = Object.keys(replies).find((k) => o.label.startsWith(k));
    const r = key ? replies[key] : o.label.startsWith('mega:stage') ? { ok: true, out: 'staged' } : null;
    return typeof r === 'function' ? r(prompt, o) : r;
  };
  const env = new Function('A', 'agentT', 'opts', `
    const MEGA = true, BUDGET = 12, WORKFLOW_DIR = '/wf', EVAL_DIR = '/e', CANONICAL = '/e/workspace', KERNEL_NAME_HINT = 'case';
    const COMMANDMENT = '/e/COMMANDMENT.md', TASK = 'task', BASELINE_PER_CASE = opts.base || [], STATE_DIR = '';
    const DEADLINE_EPOCH = opts.deadline || 0; const KERNEL_PATH_ORIG = opts.kpath || '';
    const USE_LEARNED_READ = !!A.learned, LEARNED_DIR = '/wf/knowledge/learned', KERNEL_KNOWLEDGE_DIR = A.pk || '';
    const EXPERIENCE_STORE = '/wf/scripts/experience_store.py', warm_start = {}, GFX = 'gfx942';
    const WARM_START_ON = !!A.ws, KB_ARTIFACTS_DIR = '/kb', KERNEL_NAME = 'case';
    const GPU_JOB = 'group:0,1', GPU_SINGLE = '0', GPU_LIST = ['0', '1'], GPU_RESOURCE = { gpusPerJob: 2 };
    let cumulative = 1, finalWinner = null, noImprove = 0, bestPerCase = [];
    const history = { rounds: [] };
    const says = (v, w) => String(v == null ? '' : v).trim().toLowerCase().startsWith(w);
    const obj = (p, r) => ({ type: 'object', properties: p, required: r || [] });
    const cfg = (o) => JSON.stringify(o), expertSkillsBlock = () => '', multiGpuBlock = () => '';
    const log = (m) => opts.logs.push(m);
    const secondsLeft = async () => (opts.clock && opts.clock.length ? opts.clock.shift() : Infinity);
    const bench = opts.bench || null, analysis = opts.analysis || null;
    ${block}
    return { MEGA_STRATEGY, warm_start, deadline: () => megaDeadline, setSeeds: (x) => { megaKbSeeds = x; }, megaClean, megaGate, megaEditable, megaDelivDiff, megaShip, megaCalibrated, megaFloorPct, setFloor: (x) => { megaFloor = x; }, roleAgent, lanes: () => megaLanes, ladder: () => megaLadder, setLadder: (x) => { megaLadder = x; },
      setBase: (b) => { megaBaseLaunches = b; }, state: () => ({ cumulative, finalWinner }) };
  `);
  const logs = [];
  return { ...env(opts.args || { target_guards: 't64', regression_floor_by_guard: { t32: 0.98 } }, agentT,
    { logs, deadline: opts.deadline, clock: opts.clock, bench: opts.bench, analysis: opts.analysis, base: opts.base, kpath: opts.kpath }),
    calls, logs };
}
const pairs = (c, base, cand, n = 4) => Array.from({ length: n }, () => ({ case: c, base_ms: base, cand_ms: cand }));
const good = () => ({ correctness: 'pass', graph_replay: 'pass',
  pairs: [...pairs('t64', 208, 180), ...pairs('t32', 170, 140)],
  null_pairs: [{ case: 't64', a_ms: 208, b_ms: 207 }], launches: [{ case: 't64', base: 8, cand: 3 }] });

(async () => {
  console.log('# acceptance gate');
  const s = sandbox();
  const g = s.megaGate(good(), 4);
  ok(g.pass && Math.abs(g.score - 208 / 180) < 1e-9, 'a correct, faster, fewer-launch head passes with the target score');
  ok(!s.megaGate({ ...good(), correctness: 'fail' }, 4).pass, 'failed correctness fails');
  ok(!s.megaGate({ ...good(), graph_replay: 'fail' }, 4).pass, 'a failed graph replay fails');
  ok(/task rule/.test(s.megaGate({ ...good(), constraints: 'fail: int8 combine where the task forbids a lower-precision combine' }, 4).why),
    'a broken task rule fails even when the UT passes (MoE v2.4 int8 combine)');
  ok(!s.megaGate(good(), 8).pass, 'fewer target pairs than required fails');
  ok(!s.megaGate({ ...good(), null_pairs: [] }, 4).pass, 'a verify without null pairs fails');
  const noisy = good(); noisy.null_pairs = [{ case: 't64', a_ms: 208, b_ms: 160 }];
  ok(!s.megaGate(noisy, 4).pass, 'a gain inside the null spread fails');
  const oneLoss = good(); oneLoss.pairs[1] = { case: 't64', base_ms: 208, cand_ms: 210 };
  ok(!s.megaGate(oneLoss, 4).pass, 'one losing target pair fails');
  const regress = good(); regress.pairs = [...pairs('t64', 208, 180), ...pairs('t32', 170, 180)];
  ok(/floor/.test(s.megaGate(regress, 4).why), 'a regression case below its floor fails');
  const more = good(); more.launches = [{ case: 't64', base: 8, cand: 9 }];
  ok(/launches/.test(s.megaGate(more, 4).why), 'more launches than the baseline fails');
  s.setBase({ t64: 2 });
  ok(/launches/.test(s.megaGate(good(), 4).why), 'the benchmark baseline launch count is the reference');
  const acc = (cand) => ({ ...good(), constraints: 'pass', accuracy: [{ case: 't64', output: 'logits', base: 0.0018, cand }] });
  const errBench = { ab_err: { logits: 'case=(?P<case>\\S+).*logits=(?P<err>[0-9.]+)' }, ab_err_tol: 0.01 };
  const se = sandbox({ bench: errBench });
  ok(/precision/.test(se.megaGate(acc(0.0035), 4).why),
    'an output error 1.9x the baseline\'s fails in code, whatever verify wrote (attention bf16 router, 12-10)');
  ok(se.megaGate(acc(0.0022), 4).pass, 'an error within the baseline\'s plus 5% of the tolerance passes');
  ok(/no error rows/.test(se.megaGate(good(), 4).why), 'an unreported error fails when the UT prints it');
  ok(sandbox().megaGate(acc(0.0035), 4).pass, 'without ab_err the UT\'s own tolerance is the precision rule');
  const loose = sandbox({ bench: errBench, args: { target_guards: 't64', regression_floor_by_guard: { t32: 0.98 },
    mega_error_ratio: 2 } });
  ok(loose.megaGate(acc(0.0035), 4).pass, 'mega_error_ratio=2 accepts it');

  const odd = (n) => ({ case: 't64', a_ms: 208, b_ms: 208 * (1 + n) });
  const r4 = { ...good(), pairs: [...[1.408, 1.447, 0.642, 1.376, 1.401, 1.388, 1.387].map((r) => ({ case: 't64', base_ms: 208, cand_ms: 208 / r })),
    ...pairs('t32', 170, 140)], null_pairs: [0.002, 0.015, 0.003, 0.030, 0.012, 0.004].map(odd) };
  const s2 = sandbox();
  ok(s2.megaGate(r4, 4).pass, 'one odd slow pair among seven wins passes (MoE r4, 2026-12-01)');
  const fin = { ...r4, null_pairs: [0.539, 0.083, 0.007, 0.019, 0.008, 0.004].map(odd) };
  ok(s2.megaGate(fin, 4).pass, 'one wild null pair does not set the noise (MoE final, 2026-12-01)');
  const two = { ...r4, pairs: [...[1.4, 0.6, 0.7, 1.4, 1.4, 1.4, 1.4].map((r) => ({ case: 't64', base_ms: 208, cand_ms: 208 / r })), ...pairs('t32', 170, 140)] };
  ok(!s2.megaGate(two, 4).pass, 'two losing pairs of seven fail');

  console.log('# calibration');
  const pc = { control_pairs_pct: [-6, -7, -5.5, -6.2, -7.1], null_pairs_pct: [0.2, -0.5, 0.8, -0.3, 0.1, 0.4, -0.2, 0.6] };
  ok(s.megaCalibrated(pc), 'a control inside its band, clear of the null spread, passes');
  ok(!s.megaCalibrated({ ...pc, control_pairs_pct: [-2, -3, -5.5, -2.2, -1] }), 'a control median outside the band fails');
  ok(!s.megaCalibrated({ ...pc, null_pairs_pct: [-7, -6, -6.5, 3, -5, 2, -8, 0] }), 'a control the null arm overlaps fails');
  ok(s.megaCalibrated({ control_pairs_pct: [-7.074, -4.25, -4.08, -6.67, -4.217, -4.427, -6.929, -5.694, -3.726, -7.849, -4.922, -5.381],
    null_pairs_pct: [-7.411, -0.343, -3.312, 2.126, 2.009, 0.829, -2.133, 0.189, -1.338, 0.141, 1.881, 4.966] }),
    'the busy-box MoE calibration (v10k, 12-09; median -5.2%, 3x noise 5.8%) passes: it separates from the null arm');
  ok(s.megaCalibrated({ control_pairs_pct: [-4.56, -8.89, -5.64, -5.71, -6.75], null_pairs_pct: [8.18, -0.76, -1.36, -3.12, -0.7, 0.88, -4.65, -0.5] }),
    'one warm-up null outlier does not fail a clean control (MoE v2.5, 2026-12-02)');
  ok(s.megaCalibrated({ control_pairs_pct: [-8.27, -8.35, -5.84, -1.03, -7.36], null_pairs_pct: [2.73, 2.21, -3.47, 2.69, 1.68, -4.29, 0.43, 1.01] }),
    'the noisier MoE calibration (2026-12-01) passes');
  ok(s.megaCalibrated({ control_pairs_pct: [-5.88, -7.75, -6.02, -6.96, -7.10], null_pairs_pct: [-0.17, -0.68, 0.89, -0.22, -0.33, -1.26, -0.53, -0.70] }),
    'the calibration measured on the MoE case (2026-11-30) passes');
  ok(!s.megaCalibrated({ control_pairs_pct: [-6, -6, -6], null_pairs_pct: [0, 0, 0, 0] }), 'fewer than 4 control or null pairs fail');
  ok(s.megaCalibrated({ control_pairs_pct: [-6, -5.5, -7, -6.2], null_pairs_pct: [0.4, -0.5, 0.8, -0.3] }), 'four of each, one lease, is enough');
  ok(!s.megaCalibrated(undefined), 'no control fails');

  console.log('# plan: slots, new lanes, investment floor, rewind');
  const k2 = sandbox({ replies: { 'mega:plan r1': { lanes: [{ lane_id: 'a', goal: 'g' }, { lane_id: 'b', goal: 'g' }, { lane_id: 'c', goal: 'g' }] },
    'mega:author': { lane_id: 'x', tree: '/t', head: 'h1', correctness: 'pass', author_score: 1.3 } } });
  const d2 = (await k2.MEGA_STRATEGY.plan(1, 12, { left: Infinity })).directions;
  ok(d2.length === 2 && d2.every((d) => d.lane.scope === undefined), 'two full lanes by default; the framework does not split the task');
  await k2.MEGA_STRATEGY.author(1, d2[1]);
  const pp = k2.calls[k2.calls.length - 1].prompt;
  ok(/"GPU_ID":"group:0,1"/.test(pp) && !/SCOPE|WHOLE_GPU_ID/.test(pp), 'every lane works on the whole operator with the whole GPU group');
  ok(/"PEERS":\[\{"lane_id":"a"/.test(pp), 'an author sees its peers');
  const fr = sandbox({ replies: { 'mega:plan r1': { lanes: [{ lane_id: 'down', from_rung: 1, goal: 'g' }] } } });
  fr.lanes().push({ id: 'a', tree: '/e/lanes/a', head: 'h9', attempts: 9 }); fr.setLadder({ 1: { lane: 'a', head: 'one', score: 0.97, beats: false } });
  const nd = (await fr.MEGA_STRATEGY.plan(1, 12, { left: Infinity })).directions.find((d) => d.lane.id === 'down');
  ok(nd && nd.lane.parent_tree === '/e/lanes/a' && nd.lane.parent_head === 'one', 'a lane can start from a rung\'s stone');
  const p = sandbox({ args: { target_guards: 't64', mega_lane_min_attempts: 3, mega_directions: 2 }, replies: {
    'mega:plan r1': { lanes: [{ lane_id: 'fuse', goal: 'one kernel' }, { lane_id: 'core', goal: 'gemm' },
      { lane_id: 'third', goal: 'x' }, { lane_id: 'Bad Id', goal: 'x' }] },
    'mega:plan r2': { lanes: [{ lane_id: 'core', goal: 'go', rewind_to: 'abc1234' }], close: ['fuse'] },
  } });
  const r1 = await p.MEGA_STRATEGY.plan(1, 12, { left: Infinity });
  ok(r1.directions.length === 2 && r1.directions.map((d) => d.lane.id).join() === 'fuse,core',
    'round 1 opens at most MEGA_K (2) lanes and ignores invalid ids');
  p.lanes().forEach((l) => { l.attempts = 1; });
  const r2 = await p.MEGA_STRATEGY.plan(2, 11, { left: Infinity });
  ok(p.lanes().find((l) => l.id === 'fuse').closed !== true, 'closing a lane under its floor is refused');
  ok(r2.directions.map((d) => d.lane.id).join() === 'core,fuse', 'an under-floor lane the plan skipped keeps its slot');
  ok(p.lanes().find((l) => l.id === 'core').rewind_to === 'abc1234', 'rewind_to reaches the lane');
  const idle = sandbox({ replies: { 'mega:plan r3': { lanes: [{ lane_id: 'x', goal: 'g' }] } } });
  idle.lanes().push({ id: 'x', attempts: 9, idle_until: 3 }, { id: 'y', attempts: 9 });
  const r3 = await idle.MEGA_STRATEGY.plan(3, 10, { left: Infinity });
  ok(r3.skip === true, 'a round whose only planned lane is sitting out is skipped, not the end of the run');
  idle.lanes()[1].attempts = 0;
  const r3b = await idle.MEGA_STRATEGY.plan(3, 10, { left: Infinity });
  ok(r3b.directions.map((d) => d.lane.id).join() === 'y', 'the idle lane is not dispatched while another can run');

  console.log('# calibration pools its leases');
  let calN = 0;
  const cp = sandbox({ replies: { 'mega:calibrate': () => (++calN === 1
    ? { positive_control: { control_pairs_pct: [-2.5, -3.4, -5.6, -9.9], null_pairs_pct: [-4, 3.6, -0.4, 5.2] } }
    : { positive_control: { control_pairs_pct: [-6, -6.5, -5.5, -6.2], null_pairs_pct: [0.3, -0.2, 0.4, -0.5] } }),
    'mega:verify': good() } });
  await cp.MEGA_STRATEGY.beforeRound(1);
  const cpr2 = await cp.MEGA_STRATEGY.beforeRound(2);
  ok(calN === 2 && !(cpr2 && cpr2.stop), 'a calibration that one lease cannot separate is pooled with a second lease and passes (MoE v7, 12-05)');

  let calM = 0;
  const cm = sandbox({ replies: { 'mega:calibrate': () => ([
    { positive_control: { control_pairs_pct: [7.67, -12.44, 3.44, 4.69], null_pairs_pct: [-16.4, 1.94, -2.6, -9.19] } },
    { positive_control: { control_pairs_pct: [0.66, -6.97, -8.28, -5.88], null_pairs_pct: [0.35, 0.04, -0.5, 0.23] } },
    { positive_control: { control_pairs_pct: [-5.82, -6.75, -5.61, -6.22], null_pairs_pct: [0.31, -0.42, -0.34, -0.53] } }][calM++]) } });
  await cm.MEGA_STRATEGY.beforeRound(1);
  const cm2 = await cm.MEGA_STRATEGY.beforeRound(2);
  ok(calM === 2 && !(cm2 && cm2.stop), 'a clean later lease passes although a noisy first lease sinks the pool (MoE EP4 12-11: lease 2 alone)');

  console.log('# calibration beside round 1; verify inside the window, only above the best');
  const CAL = { positive_control: pc };
  const auth = (scores) => () => { const x = scores.shift(); return { lane_id: 'a', tree: '/e/lanes/a', head: x[0], correctness: 'pass', author_score: x[1] }; };
  const v = sandbox({ deadline: 1, clock: [99999, 20000, 18000, 16000, 14000, 13000],
    args: { target_guards: 't64', mega_turn_s: 7000 },
    replies: { 'mega:calibrate': CAL, 'mega:verify': good(), 'mega:author': auth([['h1', 1.003], ['h2', 1.2], ['h2', 1.2]]) } });
  await v.MEGA_STRATEGY.beforeRound(1);
  ok(v.calls.some((c) => c.label === 'mega:calibrate'), 'the positive control starts with round 1, not before the first author');
  const lane = { id: 'a', tree: '/e/lanes/a', head: 'h0', attempts: 0 };
  await v.MEGA_STRATEGY.author(1, { lane, goal: 'g' });
  const vc = v.calls.filter((c) => c.label.startsWith('mega:verify'));
  ok(vc.length === 1 && lane.score > 1.15 && lane.verified_head === 'h2', 'only the head above the best is verified, once, and recorded');
  ok(v.ladder()[3] && v.ladder()[3].head === 'h2' && v.ladder()[3].beats, 'a verified head takes its rung of the fusion ladder');
  ok(v.calls.some((c) => c.label === 'mega:stage a' && /git clone -q \/e\/workspace \/e\/staged\/a_h2 && H=.*rev-parse --verify h2/.test(c.prompt)),
    'a passing head is staged at once with the final install command');
  const st = sandbox({ deadline: 1, clock: [99999, 20000, 18000, 16000, 14000, 13000], args: { target_guards: 't64', mega_turn_s: 7000 },
    replies: { 'mega:calibrate': CAL, 'mega:verify': good(), 'mega:stage': { ok: false, out: 'error: patch does not apply' },
      'mega:author': auth([['h1', 1.003], ['h2', 1.2], ['h2', 1.2]]) } });
  await st.MEGA_STRATEGY.beforeRound(1);
  const sl = { id: 'a', tree: '/e/lanes/a', head: 'h0', attempts: 0 };
  await st.MEGA_STRATEGY.author(1, { lane: sl, goal: 'g' });
  ok(!sl.score && !Object.keys(st.ladder()).length && st.logs.some((m) => /deliverable does not install/.test(m)),
    'a head whose deliverable does not install is no result, found at its first verify');
  const fz = sandbox({ deadline: 1, clock: [99999, 20000, 18000, 16000, 14000, 13000], args: { target_guards: 't64', mega_turn_s: 7000 },
    replies: { 'mega:calibrate': CAL, 'mega:verify': (prompt) => (/"CAND_HEAD":"f1"/.test(prompt)
      ? { ...good(), pairs: [...pairs('t64', 208, 219), ...pairs('t32', 170, 180)], launches: [{ case: 't64', base: 8, cand: 1 }] } : good()),
    'mega:author': (() => { const q = [['h2', 1.2, 3], ['f1', 0.95, 1], ['f1', 0.95, 1]];
      return () => { const x = q.shift(); return { lane_id: 'a', tree: '/t', head: x[0], correctness: 'pass', author_score: x[1], launches: x[2] }; }; })() } });
  await fz.MEGA_STRATEGY.beforeRound(1);
  const fl = { id: 'a', tree: '/t', head: 'h0', attempts: 0 };
  await fz.MEGA_STRATEGY.author(1, { lane: fl, goal: 'g' });
  ok(fl.verified_head === 'h2' && fl.score > 1.15 && fz.ladder()[1] && fz.ladder()[1].head === 'f1' && !fz.ladder()[1].beats,
    'a new lowest rung is verified even below the baseline and kept as a stone; the fastest head stays');
  ok(/roles\/verify_engineer\.md, then \/wf\/roles\/_fragments\/verify_engineer_mega\.md/.test(vc[0].prompt),
    'verify reuses the lane verify_engineer role with its mega fragment');
  const bad = sandbox({ deadline: 1, clock: [99999, 20000, 18000, 16000, 9999], args: { target_guards: 't64', mega_turn_s: 5000 },
    replies: { 'mega:calibrate': { positive_control: { control_pairs_pct: [-1], null_pairs_pct: [0] } }, 'mega:verify': good(),
      'mega:author': auth([['h1', 1.3], ['h1', 1.3]]) } });
  await bad.MEGA_STRATEGY.beforeRound(1);
  await bad.MEGA_STRATEGY.author(1, { lane: { id: 'a', tree: '/t', head: 'h0', attempts: 0 }, goal: 'g' });
  ok(!bad.calls.some((c) => c.label.startsWith('mega:verify')), 'a failed control accepts nothing');
  ok((await bad.MEGA_STRATEGY.beforeRound(2)).stop === true, 'a failed control stops the run at the next round');

  console.log('# a turn that commits nothing ends the window');
  const nocommit = sandbox({ deadline: 1, clock: [20000, 19900, 19800, 19700], args: { target_guards: 't64', mega_turn_s: 5400 },
    replies: { 'mega:author': () => ({ lane_id: 'a', tree: '/e/lanes/a', head: 'abc1234', correctness: 'pass', author_score: 1.1 }) } });
  const il = { id: 'a', tree: '/e/lanes/a', head: 'abc1234def', attempts: 0 };
  await nocommit.MEGA_STRATEGY.author(1, { lane: il, goal: 'g' });
  ok(nocommit.calls.filter((c) => c.label.startsWith('mega:author')).length === 1, 'a quick turn with an unchanged head (short or full sha) ends the window');
  const longEmpty = sandbox({ deadline: 1, clock: [20000, 18000, 17900], args: { target_guards: 't64', mega_turn_s: 10800 },
    replies: { 'mega:author': () => ({ lane_id: 'a', tree: '/e/lanes/a', head: 'abc1234', correctness: 'pass', author_score: 1.1 }) } });
  await longEmpty.MEGA_STRATEGY.author(1, { lane: { id: 'a', tree: '/e/lanes/a', head: 'abc1234', attempts: 0 }, goal: 'g' });
  ok(longEmpty.calls.filter((c) => c.label.startsWith('mega:author')).length === 2, 'a long turn without a commit (measuring) keeps the window');

  console.log('# a lane keeps its slot for the whole round window');
  const scores = [1.10, 1.25, 1.05];
  const w = sandbox({ deadline: 1, clock: [20000, 18000, 16500, 15000], args: { target_guards: 't64', mega_turn_s: 5400 },
    replies: { 'mega:author': () => ({ lane_id: 'a', tree: '/e/lanes/a', head: `h${scores.length}`, correctness: 'pass',
      author_score: scores.shift() }) } });
  const wl = { id: 'a', tree: '/e/lanes/a', head: '', attempts: 0 };
  await w.MEGA_STRATEGY.author(1, { lane: wl, goal: 'g' });
  ok(w.calls.length === 3 && wl.attempts === 3, 'an author that returns early takes more turns while 30 min of the window remain');
  const lost = sandbox({ deadline: 1, clock: [20000],
    replies: { 'mega:author': { lane_id: 'a', tree: '/t', head: 'h', correctness: 'pass', author_score: 1.1 } } });
  await lost.MEGA_STRATEGY.author(1, { lane: { id: 'a', attempts: 0 }, goal: 'g' });
  ok(lost.calls.length === 1, 'an unreadable clock (Infinity) ends the window after one turn');
  const one = sandbox({ replies: { 'mega:author': { lane_id: 'a', tree: '/t', head: 'h', correctness: 'pass', author_score: 1.1 } } });
  await one.MEGA_STRATEGY.author(1, { lane: { id: 'a', attempts: 0 }, goal: 'g' });
  ok(one.calls.length === 1, 'without a deadline a lane takes one turn per round');

  console.log('# finalist and install');
  const f = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:final a': { ...good(), pairs: [...pairs('t64', 208, 180, 8)] },
    'mega:final b': null, 'mega:install': { ok: true, out: 'deadbeef' } } });
  f.lanes().push({ id: 'b', tree: '/e/lanes/b', verified_head: 'hb', score: 1.3 },
    { id: 'a', tree: '/e/lanes/a', verified_head: 'ha', score: 1.2 });
  await f.MEGA_STRATEGY.beforeRound(1);
  await f.MEGA_STRATEGY.afterLoop();
  ok(f.state().finalWinner && f.state().finalWinner.id === 'a', 'a finalist that fails its re-measure falls to the next');
  ok(f.calls.some((c) => c.label === 'mega:install a' && /rev-parse --verify ha\^{commit}/.test(c.prompt) && /merge -q --ff-only "\$H"/.test(c.prompt) && /ha/.test(c.prompt)),
    'the holding head is fast-forwarded into the workspace');
  const none = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:final': null } });
  none.lanes().push({ id: 'b', tree: '/t', verified_head: 'h', score: 1.3 });
  await none.MEGA_STRATEGY.beforeRound(1);
  await none.MEGA_STRATEGY.afterLoop();
  ok(none.state().cumulative === 1 && none.state().finalWinner === null, 'no holding lane leaves the baseline');

  const lad = (ladder) => { const t = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:final': () => ({ ...good(), pairs: [...pairs('t64', 208, 180, 8)] }),
    'mega:install': { ok: true, out: 'x' }, 'mega:fused': { ok: true, out: '' } } });
    t.lanes().push({ id: 'a', tree: '/t', verified_head: 'fast', score: 1.30 }); t.setLadder(ladder); return t; };
  const t1 = lad({ 1: { lane: 'a', head: 'one', score: 1.15, beats: true }, 3: { lane: 'a', head: 'fast', score: 1.30, beats: true } });
  await t1.MEGA_STRATEGY.beforeRound(1); await t1.MEGA_STRATEGY.afterLoop();
  const finals = (t) => t.calls.filter((c) => c.label === 'mega:final a').map((c) => (c.prompt.match(/"CAND_HEAD":"(\w+)"/) || [])[1]);
  ok(finals(t1).join() === 'one,fast' && t1.state().finalWinner && Math.abs(t1.state().cumulative - 208 / 180) < 1e-9 &&
    t1.calls.some((c) => c.label === 'mega:fused' && /diff --binary \$\(git -C \/e\/workspace rev-parse HEAD\) one > \/e\/final_fused_patch\.diff/.test(c.prompt)),
    'the fastest head is delivered; the most fused rung that beats the baseline ships beside it as final_fused_patch.diff (user, 12-04)');
  const t3 = lad({ 1: { lane: 'a', head: 'one', score: 1.15, beats: true }, 3: { lane: 'a', head: 'fast', score: 1.16, beats: true } });
  t3.lanes()[0].score = 1.16;
  await t3.MEGA_STRATEGY.beforeRound(1); await t3.MEGA_STRATEGY.afterLoop();
  ok(finals(t3).join() === 'one' && t3.calls.some((c) => c.label === 'mega:install a' && /verify one\^/.test(c.prompt)) &&
    !t3.calls.some((c) => c.label === 'mega:fused'),
    'a fused rung as fast as the fastest within noise is installed as the main deliverable, measured once (attn 12-10)');
  const t2 = lad({ 1: { lane: 'a', head: 'one', score: 0.95, beats: false }, 3: { lane: 'a', head: 'fast', score: 1.30, beats: true } });
  await t2.MEGA_STRATEGY.beforeRound(1); await t2.MEGA_STRATEGY.afterLoop();
  ok(finals(t2)[0] === "fast", 'a fused stone slower than the baseline is not delivered; the fastest is');

  const abj = JSON.stringify({ correctness: 'pass', pairs: pairs('t64', 208, 150, 8).concat(pairs('t32', 170, 130, 8)),
    null_pairs: [{ case: 't64', a_ms: 208, b_ms: 207 }, { case: 't64', a_ms: 207, b_ms: 208 }], launches: [], graph_replay: 'none' });
  const sum = [...abj].reduce((a, c) => (a + c.charCodeAt(0)) % 1000000007, 0);
  const ab = sandbox({ bench: { ab_perf_cmd: "python3 scripts/task_runner.py performance", ab_correct_cmd: 'python3 scripts/task_runner.py correctness' },
    replies: { 'mega:calibrate': CAL, 'mega:final': { ok: true, out: `${abj}\nSUM ${sum}` }, 'mega:install': { ok: true, out: 'x' } } });
  ab.lanes().push({ id: 'a', tree: '/t', verified_head: 'h1abcdef', score: 1.35 });
  await ab.MEGA_STRATEGY.beforeRound(1);
  await ab.MEGA_STRATEGY.afterLoop();
  const fc = ab.calls.find((c) => c.label === 'mega:final a');
  ok(/scripts\/mega_ab\.py --cand-tree \/t --cand-head h1abcdef .*--perf 'python3 scripts\/task_runner\.py performance'/.test(fc.prompt) &&
    !ab.calls.some((c) => c.label.startsWith('mega:verify')) && ab.state().finalWinner && Math.abs(ab.state().cumulative - 208 / 150) < 1e-9,
    'the finalist is measured by the fixed script, not an agent report');
  const abv = sandbox({ deadline: 1, clock: [99999, 20000, 18000, 16000, 14000, 13000], args: { target_guards: 't64', mega_turn_s: 7000 },
    bench: { ab_perf_cmd: 'p', ab_correct_cmd: 'c' }, replies: { 'mega:calibrate': CAL, 'mega:ab': { ok: true, out: `${abj}\nSUM ${sum}` }, 'mega:final': { ok: true, out: `${abj}\nSUM ${sum}` },
      'mega:verify': { ...good(), pairs: [] }, 'mega:author': auth([['h1', 1.003], ['h2', 1.3], ['h2', 1.3], ['h2', 1.3]]), 'mega:install': { ok: true, out: 'x' } } });
  await abv.MEGA_STRATEGY.beforeRound(1);
  const al = { id: 'a', tree: '/t', head: 'h0', attempts: 0 };
  abv.lanes().push(al);
  await abv.MEGA_STRATEGY.author(1, { lane: al, goal: 'g' });
  const avc = abv.calls.find((c) => c.label.startsWith('mega:verify'));
  ok(al.verified_head === 'h2' && Math.abs(al.score - 208 / 150) < 1e-9 && /"TIMED_BY_SCRIPT":"true"/.test(avc.prompt) &&
    abv.calls.some((c) => c.label.startsWith('mega:ab') && /mega_ab\.py .*--pairs 4 /.test(c.prompt)),
    'with the fixed script, verify is timed by it on the deliverable; the agent adds launches, replay and rules');
  await abv.MEGA_STRATEGY.afterLoop();
  ok(abv.calls.some((c) => c.label.startsWith('mega:author') && /"AB_CMD":"[^"]*mega_ab\.py --cand-tree \/e\/lanes\/a --cand-head HEAD [^"]*--pairs 2 --nulls 0 --brief/.test(c.prompt)),
    'with the fixed script the author measures with it too (HEAD, 2 pairs, a short summary)');
  const lj = JSON.stringify({ ...JSON.parse(abj), launches: [{ case: '64', base: 13, cand: 2 }] });
  const ljs = [...lj].reduce((x, c) => (x + c.charCodeAt(0)) % 1000000007, 0);
  const lb = sandbox({ deadline: 1, clock: [99999, 20000, 18000, 16000, 14000, 13000], args: { target_guards: 't64', mega_turn_s: 7000 },
    bench: { ab_perf_cmd: 'p', ab_correct_cmd: 'c', ab_launch_cmd: 'bash scripts/count_kernels.sh' },
    replies: { 'mega:calibrate': CAL, 'mega:ab': { ok: true, out: `${lj}\nSUM ${ljs}` },
      'mega:verify': { ...good(), pairs: [], launches: [{ case: 't64', base: 13, cand: 1 }] },
      'mega:author': auth([['h1', 1.003], ['h2', 1.3], ['h2', 1.3], ['h2', 1.3]]) } });
  await lb.MEGA_STRATEGY.beforeRound(1);
  const ll = { id: 'a', tree: '/t', head: 'h0', attempts: 0 };
  lb.lanes().push(ll);
  await lb.MEGA_STRATEGY.author(1, { lane: ll, goal: 'g' });
  ok(lb.ladder()[2] && !lb.ladder()[1] && lb.calls.some((c) => c.label.startsWith('mega:ab') && /--launch 'bash scripts\/count_kernels\.sh'/.test(c.prompt)) &&
    /launches counted/.test(lb.calls.find((c) => c.label.startsWith('mega:verify')).prompt),
    'launches come from the script\'s count, not the verifier\'s report');
  const tool = (strictOut, devOut, verdict) => sandbox({ deadline: 1, clock: [99999, 20000, 18000, 16000, 14000, 13000],
    args: { target_guards: 't64', mega_turn_s: 7000 }, base: [{ name: 't64', latency_ms: 0.2 }],
    bench: { ab_perf_cmd: 'p', ab_correct_cmd: 'c', ab_strict_cmd: 'python3 h/strict.py', strict_mutant_tree: '/e/mut', dev_cmd: 'h/dev' },
    replies: { 'mega:calibrate': CAL, 'mega:tools strict': { ok: true, out: strictOut }, 'mega:tools dev': { ok: true, out: devOut },
      'mega:ab': { ok: true, out: `${verdict}\nSUM ${[...verdict].reduce((x, c) => (x + c.charCodeAt(0)) % 1000000007, 0)}` },
      'mega:verify': { ...good(), pairs: [] }, 'mega:author': auth([['h1', 1.003], ['h2', 1.3], ['h2', 1.3], ['h2', 1.3]]) } });
  const run1 = async (t) => { await t.MEGA_STRATEGY.beforeRound(1); const x = { id: 'a', tree: '/t', head: 'h0', attempts: 0 };
    t.lanes().push(x); await t.MEGA_STRATEGY.author(1, { lane: x, goal: 'g' }); return x; };
  const tok = tool('BASE_PASS\nMUTANT_FAIL', 'Perf: 0.201 ms (t64) /e/baseline\nPerf: 0.198 ms (t64) /e/baseline', abj);
  await run1(tok);
  const au = tok.calls.find((c) => c.label.startsWith('mega:author')).prompt;
  ok(tok.calls.some((c) => c.label.startsWith('mega:ab') && /--strict 'python3 h\/strict\.py'/.test(c.prompt)) && /"DEV_CMD":"h\/dev"/.test(au),
    'a strict check that passes the baseline and fails the planted mutant is used; a dev harness within 5% of the UT is handed out');
  const tno = tool('BASE_PASS', 'Perf: 0.25 ms (t64) /e/baseline\nPerf: 0.25 ms (t64) /e/baseline', abj);
  await run1(tno);
  ok(!tno.calls.some((c) => /--strict/.test(c.prompt)) && !/DEV_CMD/.test(tno.calls.find((c) => c.label.startsWith('mega:author')).prompt),
    'a strict check that misses the mutant, or a dev harness off the UT by 25%, is not used');
  const sj = JSON.stringify({ ...JSON.parse(abj), correctness: 'fail', strict: 'fail' });
  const sx = await run1(tool('BASE_PASS\nMUTANT_FAIL', '', sj));
  ok(!sx.score, 'a head that fails the strict check is no result');
  const afc = abv.calls.filter((c) => c.label.startsWith('mega:final'));
  ok(afc.length === 1 && /--pairs 4 /.test(afc[0].prompt) && abv.state().finalWinner && abv.state().finalWinner.id === 'a',
    'a head the script timed at verify gets only its pairs again at the final, pooled with them (MoE 12-10: 2x took 1 h)');
  const e0 = JSON.stringify({ correctness: 'pass', pairs: [], null_pairs: [] });
  const e0s = [...e0].reduce((a, c) => (a + c.charCodeAt(0)) % 1000000007, 0);
  const nr = sandbox({ deadline: 1, clock: [99999, 20000, 18000, 16000, 14000, 13000], args: { target_guards: 't64', mega_turn_s: 7000 },
    bench: { ab_perf_cmd: 'p', ab_correct_cmd: 'c', ab_regex: '^case (?P<case>\\S+): .*candidate_ms=(?P<ms>[0-9.]+)' },
    replies: { 'mega:calibrate': CAL, 'mega:ab': { ok: true, out: `${e0}\nSUM ${e0s}` }, 'mega:verify': good(),
      'mega:author': auth([['h1', 1.003], ['h2', 1.3], ['h2', 1.3], ['h2', 1.3]]) } });
  await nr.MEGA_STRATEGY.beforeRound(1);
  const nl = { id: 'a', tree: '/t', head: 'h0', attempts: 0 };
  nr.lanes().push(nl);
  await nr.MEGA_STRATEGY.author(1, { lane: nl, goal: 'g' });
  const nab = nr.calls.find((c) => c.label.startsWith('mega:ab')), nvc = nr.calls.find((c) => c.label.startsWith('mega:verify'));
  ok(/--regex '\^case/.test(nab.prompt) && nl.verified_head === 'h2' && !/TIMED_BY_SCRIPT/.test(nvc.prompt),
    'the UT\'s timing line is passed as ab_regex; a script that reads no timing hands the pairs back to verify (MoE 12-10)');
  const badsum = sandbox({ bench: { ab_perf_cmd: 'p' }, replies: { 'mega:calibrate': CAL, 'mega:final': { ok: true, out: `${abj}\nSUM ${sum + 1}` },
    'mega:install': { ok: true, out: 'x' } } });
  badsum.lanes().push({ id: 'a', tree: '/t', verified_head: 'h1abcdef', score: 1.35 });
  await badsum.MEGA_STRATEGY.beforeRound(1);
  await badsum.MEGA_STRATEGY.afterLoop();
  ok(badsum.state().finalWinner === null, 'a transcription that fails the checksum installs nothing');

  console.log('# the deliverable and launch counts (attn batch 12-04)');
  const ed = sandbox({ analysis: { modifiable_files: ['kernel_src/region.py', 'kernel_src/* (new helper .py / .hip may be added)'] },
    bench: { ab_perf_cmd: 'p' }, replies: { 'mega:calibrate': CAL, 'mega:final': { ok: true, out: `${abj}\nSUM ${sum}` }, 'mega:install': { ok: true, out: 'x' } } });
  ed.lanes().push({ id: 'a', tree: '/t', verified_head: 'h1abcdef', score: 1.35 });
  await ed.MEGA_STRATEGY.beforeRound(1); await ed.MEGA_STRATEGY.afterLoop();
  const efc = ed.calls.find((c) => c.label === 'mega:final a'), ein = ed.calls.find((c) => c.label === 'mega:install a');
  ok(/--base-rev \$\(git -C \/e\/workspace rev-parse HEAD\) --only 'kernel_src\/region\.py,kernel_src'/.test(efc.prompt),
    'the finalist is measured as the base plus its editable-path changes only (dev/ scripts in the lane tree do not count)');
  ok(/diff --no-renames --binary HEAD "\$H" -- 'kernel_src\/region\.py' 'kernel_src'; .*\} > \$D && \{ \[ ! -s \$D \] \|\| git -C \/e\/workspace apply --index \$D; \}/.test(ein.prompt) && !/--allow-empty &&/.test(ein.prompt) && !/merge -q --ff-only/.test(ein.prompt),
    'only the deliverable is installed, so the final patch carries no dev files');
  const ph = sandbox({ analysis: { modifiable_files: ['muse_attn/scratch.py', 'muse_attn/<new kernel modules: *.py / *.hip>', 'k/a.py'] } });
  ok(JSON.stringify(ph.megaEditable()) === '["muse_attn/scratch.py","muse_attn","k/a.py"]',
    'a placeholder entry ("pkg/<new modules>") is cut to its directory, not kept as a literal path (attn 12-10)');
  ok(/--diff-filter=A HEAD "\$H" -- 'muse_attn' 'k' ':\(exclude\)muse_attn\/scratch\.py'/.test(ph.megaDelivDiff('git', 'HEAD', '"$H"')),
    'files a head adds beside an editable file are part of the deliverable');
  const lc = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:verify': () => ({ ...good(), launches: [{ case: 't64', base: '13 kernels', cand: '6 kernels + 1 DtoD memcpy (both ranks)' }] }) } });
  ok(lc.megaGate({ ...good(), launches: [{ case: 't64', base: '8', cand: '9 (+1 memcpy)' }] }, 4).why === 't64: 9 (+1 memcpy) launches',
    'a launch count written as text is still read (first integer) and judged');
  ok(lc.megaGate({ ...good(), launches: [{ case: 't64', base: '8', cand: '7 (+1 memcpy)' }] }, 4).pass, 'a text launch count under the baseline passes');

  console.log('# final relay and candidates (MoE repeat 12-06)');
  const goodLine = abj, goodSum = sum;
  let reads = 0;
  const rr = sandbox({ bench: { ab_perf_cmd: 'p' }, replies: { 'mega:calibrate': CAL,
    'mega:final': { ok: true, out: `${goodLine.replace('150', '151')}\nSUM ${goodSum}` },
    'mega:reread': () => (++reads, { ok: true, out: `${goodLine}\nSUM ${goodSum}` }), 'mega:install': { ok: true, out: 'x' } } });
  rr.lanes().push({ id: 'a', tree: '/t', verified_head: 'h1abcdef', score: 1.35 });
  await rr.MEGA_STRATEGY.beforeRound(1); await rr.MEGA_STRATEGY.afterLoop();
  ok(reads === 1 && rr.state().finalWinner && /> \/e\/final\/a_h1abcde\/ab.out/.test(rr.calls.find((c) => c.label === 'mega:final a').prompt),
    'a relayed final line that fails its checksum is read again from the file, not re-measured');
  let waits = 0;
  const lw = sandbox({ bench: { ab_perf_cmd: 'p' }, replies: { 'mega:calibrate': CAL, 'mega:final a wait': () =>
    (++waits < 3 ? { ok: true, out: 'MEGA_AB_RUNNING' } : { ok: true, out: `${goodLine}\nSUM ${goodSum}` }),
  'mega:final': { ok: true, out: 'MEGA_AB_RUNNING' }, 'mega:install': { ok: true, out: 'x' } } });
  lw.lanes().push({ id: 'a', tree: '/t', verified_head: 'h1abcdef', score: 1.35 });
  await lw.MEGA_STRATEGY.beforeRound(1); await lw.MEGA_STRATEGY.afterLoop();
  const lws = lw.calls.find((c) => c.label === 'mega:final a').prompt;
  ok(waits === 3 && lw.state().finalWinner && /setsid nohup bash \/e\/final\/a_h1abcde\/ab\.sh/.test(lws) && /ab\.exit/.test(lws),
    'a long A/B runs detached and is waited on in short turns until it ends (no 10-min agent limit)');
  const c3 = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:final c': { ...good(), pairs: [...pairs('t64', 208, 180, 8)] },
    'mega:final': { ...good(), pairs: [...pairs('t64', 208, 220, 8)] }, 'mega:install': { ok: true, out: 'x' } } });
  c3.lanes().push({ id: 'a', tree: '/a', verified_head: 'ha', score: 1.4 }, { id: 'b', tree: '/b', verified_head: 'hb', score: 1.3 },
    { id: 'c', tree: '/c', verified_head: 'hc', score: 1.2 });
  await c3.MEGA_STRATEGY.beforeRound(1); await c3.MEGA_STRATEGY.afterLoop();
  ok(c3.state().finalWinner && c3.state().finalWinner.id === 'c', 'a third verified head is tried when the first two fail the final');

  console.log('# a wider, shorter first round (v9)');
  const wide = sandbox({ args: { target_guards: 't64', regression_floor_by_guard: { t32: 0.98 }, mega_directions_r1: 4, mega_turn_s_r1: 5400 },
    replies: { 'mega:calibrate': CAL, 'mega:plan': { lanes: [] } } });
  await wide.MEGA_STRATEGY.plan(1, 99, { left: 40000 }); await wide.MEGA_STRATEGY.plan(2, 99, { left: 30000 });
  const pl = wide.calls.filter((c) => c.label.startsWith('mega:plan'));
  ok(/"SLOTS":4/.test(pl[0].prompt) && /"TURN_S":5400/.test(pl[0].prompt) && /"SLOTS":2/.test(pl[1].prompt) && /"TURN_S":10800/.test(pl[1].prompt),
    'round 1 gets mega_directions_r1 slots and mega_turn_s_r1; later rounds the usual width and window');

  console.log('# experience store: seed lanes, knowledge, write-back parent (D44)');
  const head = 'a'.repeat(40);
  const kb = sandbox({ args: { target_guards: 't64', regression_floor_by_guard: { t32: 0.98 }, learned: true, pk: '/pk', ws: true },
    analysis: { modifiable_files: ['kernel_src/*'] },
    replies: { 'mega:calibrate': CAL, 'mega:seed kb_1': { ok: true, out: `${head}\n` }, 'mega:cards': { ok: true, out: '9' }, 'mega:seed kb_2': { ok: false, out: 'conflict' },
      'mega:verify r1 kb_1': { ...good(), launches: [{ case: 't64', base: 8, cand: 1 }] },
      'mega:final': () => ({ ...good(), pairs: [...pairs('t64', 208, 180, 8)] }), 'mega:install': { ok: true, out: 'x' },
      'mega:plan r1': { lanes: [{ lane_id: 'n', goal: 'g' }] } } });
  kb.setSeeds([{ id: 'kb_1', patch: '/kb/p1.diff', speedup: 1.5, direction: 'mega-1-launch', exp_dir: '/kb/e1' },
    { id: 'kb_2', patch: '/kb/p2.diff', speedup: 1.6, direction: 'mega-3-launch', exp_dir: '/kb/e2' }]);
  await kb.MEGA_STRATEGY.beforeRound(1);
  const sc = kb.calls.find((c) => c.label === 'mega:seed kb_1');
  ok(sc && /git clone -q \/e\/workspace \/e\/lanes\/kb_1 && python3 \/wf\/scripts\/experience_store\.py remap --patch '\/kb\/p1\.diff'/.test(sc.prompt) &&
    kb.lanes().map((l) => `${l.id}:${l.seed}`).join() === 'kb_1:/kb/e1', 'a stored version becomes a seed lane; one that does not apply is skipped');
  await kb.MEGA_STRATEGY.plan(1, 99, { left: 40000 });
  const kp = kb.calls.find((c) => c.label === 'mega:plan r1');
  ok(!kb.calls.some((c) => c.label === 'mega:cards') && !/KNOWLEDGE|CARDS|LEARNED_DIR/.test(kp.prompt),
    'no prose knowledge is offered: only this operator\'s stored versions, as seed lanes');
  await kb.MEGA_STRATEGY.afterLoop();
  ok(JSON.stringify(kb.ladder()).includes(`"head":"${head}"`) && kb.state().finalWinner && kb.state().finalWinner.id === 'kb_1' && kb.warm_start.exp_dir === '/kb/e1',
    'the seed is verified, can be delivered (a repeated task does not go back), and is the write-back parent');

  console.log('# the plan decides which structures continue; code adds no slot of its own');
  const rv = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:plan r2': { lanes: [{ lane_id: 'fast', goal: 'g' }] } } });
  await rv.MEGA_STRATEGY.beforeRound(1);
  rv.lanes().push({ id: 'flags', tree: '/t1', head: 'h1', attempts: 9, valid: 0.498, valid_n: 1 },
    { id: 'barrier', tree: '/t2', head: 'h2', attempts: 9, valid: 0.490, valid_n: 1 },
    { id: 'fast', tree: '/t3', head: 'h3', attempts: 9, valid: 1.1, valid_n: 7, score: 1.1 });
  const rp = await rv.MEGA_STRATEGY.plan(2, 99, { left: 40000 });
  const rprompt = rv.calls.find((c) => c.label === 'mega:plan r2').prompt;
  ok(rp.directions.map((d) => d.lane.id).join() === 'fast' && /"best_valid":\{"score":0.49,"launches":1\}/.test(rprompt),
    'the lead sees every lane\'s best verified head and its plan is followed');

  const df = sandbox({ args: { target_guards: 't64', learned: true, pk: '/pk', ws: true }, replies: { 'mega:calibrate': CAL, 'mega:plan r1': { lanes: [{ lane_id: 'x', goal: 'g' }] } } });
  await df.MEGA_STRATEGY.beforeRound(1); await df.MEGA_STRATEGY.plan(1, 99, { left: 40000 });
  ok(!df.calls.some((c) => c.label === 'mega:cards') && !/KNOWLEDGE|CARDS/.test(df.calls.find((c) => c.label === 'mega:plan r1').prompt),
    'only this operator\'s stored versions are used (seed lanes); no prose knowledge is passed');

  console.log('# delivery: the ship command on real git trees');
  {
    const { execSync } = require('child_process'), os = require('os');
    const T = fs.mkdtempSync(path.join(os.tmpdir(), 'mega-ship-')), sh = (c) => execSync(c, { cwd: T, shell: '/bin/bash' }).toString();
    const id = '-c user.name=t -c user.email=t@t';
    sh(`mkdir -p c/k && echo base > c/k/a.py && echo x > c/dev.txt && cd c && git init -q && git add -A && git ${id} commit -qm base`);
    sh(`git clone -q c lane && cd lane && echo fast > k/a.py && echo new > k/b.hip && echo dev > dev.txt && git add -A && git ${id} commit -qm lane`);
    const sp = sandbox({ analysis: { modifiable_files: ['k/a.py'] } });
    sh(`git clone -q c s && ${sp.megaShip(`${T}/s`, { id: 'a', tree: `${T}/lane` }, 'HEAD')}`);
    ok(sh('cat s/k/a.py s/k/b.hip s/dev.txt') === 'fast\nnew\nx\n', 'staging ships the editable file and a file added beside it, not dev files');
    fs.rmSync(T, { recursive: true, force: true });
  }

  console.log('# knowledge: stored versions from the experience store, parts and facts from the repo');
  const ex = sandbox({ kpath: '/case', replies: { 'mega:calibrate': CAL, 'mega:kb': { ok: true, out: 'PARTS\nFACTS' },
    'mega:seed': { ok: true, out: 'a'.repeat(40) },
    'mega:plan r1': { lanes: [{ lane_id: 'x', goal: 'g' }, { lane_id: 'y', parent: 'kb_1', goal: 'g' }] },
    'mega:author': { lane_id: 'x', tree: '/t', head: 'h1', correctness: 'pass', author_score: 0.9 } } });
  ex.setSeeds([{ id: 'kb_1', patch: '/kb/e1/patch.diff', speedup: 1.81, direction: 'mega-1-launch', exp_dir: '/kb/e1' }]);
  await ex.MEGA_STRATEGY.beforeRound(1);
  const kbc = ex.calls.find((c) => c.label === 'mega:kb');
  ok(kbc && /test -f '\/wf\/knowledge\/mega\/device_parts\/gfx942\/README\.md'.*test -f '\/wf\/knowledge\/mega\/facts\/gfx942\.md'/
    .test(kbc.prompt) && !/mega_kb\.py/.test(kbc.prompt) && ex.lanes().some((l) => l.id === 'kb_1'),
  'a stored version from the experience store becomes a seed lane; the repo only gives parts and facts (one store)');
  await ex.MEGA_STRATEGY.plan(1, 99, { left: 40000 });
  const exPlan = ex.calls.find((c) => c.label === 'mega:plan r1').prompt;
  ok(!/PARTS|FACTS|RELATED/.test(exPlan), 'the lead plans without the parts and facts');
  const lx = ex.lanes().find((l) => l.id === 'x'), ly = ex.lanes().find((l) => l.id === 'y');
  ok(lx.clean && !ly.clean && ly.parent === 'baseline', 'round 1: the first new lane gets no knowledge, new lanes start from the baseline, not a stored version');
  await ex.MEGA_STRATEGY.author(1, { lane: lx, goal: 'g' });
  const ax = ex.calls.filter((c) => c.label === 'mega:author r1 x').pop().prompt;
  ok(!/PARTS|FACTS/.test(ax) && /"PEERS":\[\]/.test(ax), 'the no-knowledge lane sees no parts, facts or peers in round 1');
  await ex.MEGA_STRATEGY.author(1, { lane: ly, goal: 'g' });
  const ay = ex.calls.filter((c) => c.label === 'mega:author r1 y').pop().prompt;
  ok(/"PARTS":"\/wf\/knowledge\/mega\/device_parts\/gfx942\/INDEX\.md"/.test(ay) && /"FACTS":"\/wf\/knowledge\/mega\/facts\/gfx942\.md"/.test(ay) &&
    !/"lane_id":"kb_1"/.test(ay) && /"lane_id":"x"/.test(ay), 'other authors get the parts index and facts to look up, and in round 1 do not see the stored version');
  const np = sandbox({ kpath: '/case', replies: { 'mega:calibrate': CAL, 'mega:kb': { ok: true, out: '' },
    'mega:plan r1': { lanes: [{ lane_id: 'x', goal: 'g' }, { lane_id: 'y', goal: 'g' }] },
    'mega:author': { lane_id: 'y', tree: '/t', head: 'h1', correctness: 'pass', author_score: 0.9 } } });
  await np.MEGA_STRATEGY.beforeRound(1); await np.MEGA_STRATEGY.plan(1, 99, { left: 40000 });
  await np.MEGA_STRATEGY.author(1, { lane: np.lanes().find((l) => l.id === 'y'), goal: 'g' });
  ok(!/PARTS|FACTS/.test(np.calls.filter((c) => c.label === 'mega:author r1 y').pop().prompt),
    'a GPU without parts or facts in the repo gets none');
  const off = sandbox({ kpath: '/case', args: { target_guards: 't64', mega_kb: 'off' }, replies: { 'mega:calibrate': CAL } });
  await off.MEGA_STRATEGY.beforeRound(1);
  ok(!off.calls.some((c) => c.label === 'mega:kb'), 'mega_kb=off reads nothing');
  const cl = sandbox({ kpath: '/case', replies: { 'mega:kb clean': { ok: true, out: '{"written":true,"reason":"ok"}' } } });
  ok(await cl.megaClean('/e/final_patch.diff') === '/e/final_patch.diff.clean' &&
    /mega_kb\.py clean --case '\/case' --gfx gfx942 --patch '\/e\/final_patch\.diff' --out '\/e\/final_patch\.diff\.clean'/
      .test(cl.calls.find((c) => c.label === 'mega:kb clean').prompt), 'a deliverable is stored with its dead-knob branches pruned');
  const cn = sandbox({ kpath: '/case', replies: { 'mega:kb clean': { ok: true, out: '{"written":false,"reason":"nothing_pruned"}' } } });
  ok(await cn.megaClean('/e/p.diff') === '/e/p.diff', 'with nothing to prune the patch is stored as it is');

  console.log('# headroom: share of the floor');
  const hr = sandbox({ base: [{ name: 'm64', latency_ms: 0.16 }] });
  ok(hr.megaFloorPct(1.4) === null, 'no floor given: no share reported');
  hr.setFloor({ case: 'm64', us: 73, basis: 'bytes / 4.3 TB/s' });
  ok(hr.megaFloorPct(1.4) === 64, 'a 1.4x head on a 160 us baseline reaches 64% of a 73 us floor');
  hr.setFloor({ case: 'm8', us: 73, basis: '' });
  const fp = sandbox({ base: [{ name: 'm64', latency_ms: 0.16 }], replies: { 'mega:plan r1': { lanes: [{ lane_id: 'a', goal: 'g' }],
    floor: { case: 'm64', memory_us: 73, compute_us: 9, comm_us: 21, basis: 'b' } } } });
  await fp.MEGA_STRATEGY.plan(1, 12, { left: Infinity });
  ok(fp.logs.some((m) => /floor 73 us on m64/.test(m)), 'the floor is the largest bound, not the sum of the bounds');
  const fx = sandbox({ base: [{ name: 'm64', latency_ms: 0.16 }], replies: { 'mega:plan r1': { lanes: [{ lane_id: 'a', goal: 'g' }],
    floor: { case: 'm64', memory_us: 170, basis: 'b' } } } });
  await fx.MEGA_STRATEGY.plan(1, 12, { left: Infinity });
  ok(!fx.logs.some((m) => /floor \d/.test(m)), 'a floor at or above the baseline time is refused');
  ok(hr.megaFloorPct(1.4) === null, 'a floor on a case without a baseline time reports nothing');

  console.log('# no deadline: the default budget, with a warning');
  const nodl = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:clock': { ok: true, out: '1000\n' } } });
  await nodl.MEGA_STRATEGY.beforeRound(1);
  ok(nodl.deadline() === 1000 + 28800 && nodl.logs.some((m) => /WARNING: no deadline_epoch/.test(m)), 'without deadline_epoch mega stops at mega_time_budget_s (8 h)');

  console.log('# region_ut: a caller hands over its fixed UT (KernelFusion, e2e)');
  const rs = src.indexOf('const REGION_UT'), re = src.indexOf('\n}\n', rs) + 3;
  const runUt = async (A, reply) => {
    const seen = [];
    const fn = new (Object.getPrototypeOf(async () => {}).constructor)('A', 'reply', 'seen', `
      const MEGA = true, WORKFLOW_DIR = '/wf', STR = {}, STRS = {}, log = () => {};
      const obj = (p, r) => ({ p, r }), roleAgent = (role, phase, intro, inputs) => ({ role, phase, inputs });
      const argList = (v) => (Array.isArray(v) ? v : String(v || '').split(',')).map((x) => String(x).trim()).filter(Boolean);
      const agentT = async (p, o) => { seen.push({ p, o }); return reply; };
      let TASK = A.task || '';
      const TARGET_GUARDS = argList(A.target_guards), MEGA_FLOORS = { ...(A.regression_floor_by_guard || {}) };
      ${src.slice(rs, re)}
      return { TASK, TARGET_GUARDS, MEGA_FLOORS };`);
    return { ...(await fn(A, reply, seen)), seen };
  };
  const ut = await runUt({ region_ut: '/t/ut' }, { task: 'run python3 unittest.py', target_guards: ['c64'],
    regression_floor_by_guard: { c8192: 0.98 } });
  ok(ut.seen.length === 1 && ut.seen[0].p.inputs.REGION_UT === '/t/ut' && /mega_region_ut\.md$/.test(ut.seen[0].p.inputs.GUIDE) &&
    ut.TASK === 'run python3 unittest.py' && ut.TARGET_GUARDS.join() === 'c64' && ut.MEGA_FLOORS.c8192 === 0.98,
    'a region UT is read once; its task text, target and floors fill what the caller did not pass');
  const ut2 = await runUt({ region_ut: '/t/ut', target_guards: 'm8', task: 'caller' }, { task: 'ut', target_guards: ['c64'] });
  ok(ut2.TARGET_GUARDS.join() === 'm8' && ut2.TASK === 'ut\ncaller', 'the caller\'s own target wins; its task text follows the UT\'s');
  ok((await runUt({}, null)).seen.length === 0, 'without region_ut nothing is read');
  ok(/const KERNEL_PATH_ORIG = A\.kernel_path \|\| A\.region_ut;/.test(src) && src.indexOf('const REGION_UT') < src.indexOf("phase('Setup')") &&
    /mega_deliverable: !!finalWinner/.test(src) && fs.existsSync(path.join(WF, 'knowledge', 'mega', 'mega_region_ut.md')),
    'region_ut is the task dir when kernel_path is not given, is read before Setup, and the result says mega_deliverable');

  console.log('# one loop, lane roles, small fragments');
  ok(/const STRATEGY = MEGA \? MEGA_STRATEGY : null;/.test(src), 'mode=mega is a strategy on the shared round loop');
  ok(!/megaAfter\w+|megaFinish|MEGA_SETUP_SCHEMA|MEGA_BENCH_SCHEMA/.test(src), 'no mega-only phase code remains');
  const frags = ['tech_lead', 'deep_engineer', 'verify_engineer', 'benchmark_engineer']
    .map((r) => path.join(WF, 'roles', '_fragments', `${r}_mega.md`));
  ok(frags.every((f) => fs.existsSync(f)), 'every mega role has its fragment');
  const lines = frags.concat(path.join(WF, 'knowledge', 'mega', 'measure.md'))
    .reduce((n, f) => n + fs.readFileSync(f, 'utf8').split('\n').length, 0);
  ok(lines < 150, `role fragments + measure skill stay small (${lines} lines)`);
  ok(block.split('\n').length < 600, `the mega block stays small (${block.split('\n').length} lines)`);
  ok(block.split('\n').every((l) => l.length <= 120), 'the mega block keeps lines within 120 characters');

  console.log(failed ? `\nFAIL: ${failed}` : '\nall passed');
  process.exit(failed ? 1 : 0);
})();
