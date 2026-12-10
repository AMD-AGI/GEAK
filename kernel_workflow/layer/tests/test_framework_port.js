#!/usr/bin/env node
// Regression guard for framework_port.js (no GPU, no agent, no network).
//
// The Workflow runtime globals (args/phase/log/agent) are stubbed and the REAL script body is run the way the
// runtime runs it (wrapped in an async function). Each scenario scripts what every framework_port.py step returns
// (by runScript label: init, probe_<n>, freeze_<n>, classify_<n>[_agent], budget_<k>, guard_<n>, finish) and what
// the harness_porter agents return, then checks the routing and the one invariant: the workflow always ends
// ported or port_failed, with a port_result path.
//
// Run:  node kernel_workflow/layer/tests/test_framework_port.js
'use strict';
const fs = require('fs');
const path = require('path');

const LAYER_DIR = path.resolve(__dirname, '..');
const KWF = path.resolve(LAYER_DIR, '..');
const SRC = fs.readFileSync(path.join(LAYER_DIR, 'framework_port.js'), 'utf8');
const BODY = SRC.replace(/^export const meta/m, 'const meta');

let failures = 0;
const ok = (cond, msg, detail) => {
  if (!cond) { console.error('  FAIL:', msg, detail !== undefined ? '->  ' + JSON.stringify(detail).slice(0, 1500) : ''); failures++; }
  else console.log('  ok:', msg);
};
const unq = (p) => String(p || '').replace(/'\\''/g, "'");

const RUN = '/runs/fp1';
const BASE = { workflow_dir: KWF, run_dir: RUN, repo: '/repo/geak', rev: 'fbe8bf15', framework: 'vllm',
  preset: '/presets/dsv4_csa_moe.args', gpus: '0+1+2+3', facts_ref: '/old/task', framework_src: '/src/vllm' };

// A scripted driver. ``classes``: the rule class of classify_<n> per freeze index n (a string or an object).
// ``guards``: per round the guard action (committed | rejected | empty | empty_explained).
function driver(sc) {
  const s = Object.assign({ classes: { 0: 'pass' }, guards: {}, maxRounds: 3, wall: false }, sc || {});
  const st = { roundsUsed: 0, calls: [] };
  const clsOf = (n) => {
    const c = s.classes[n] !== undefined ? s.classes[n] : 'harness_drift';
    return typeof c === 'object' ? c : { class: c, rule: c === 'pass' ? 'freeze_verify_pass' : 'r', evidence: ['e'] };
  };
  const scripts = {
    init: () => ({ ok: true, command: 'init', snapshot: `${RUN}/snap`, rev_sha: '0d7d116a00', task_name: 't_task',
      allowed_files: ['kernel_workflow/layer/scripts/frameworks.py'], seal: 'SEAL0', tree: 'TREE0' }),
    probe: (n) => ({ ok: true, command: 'probe', n, status: 'block', reasons: ['x'], probe_sha: `PSHA${n}`, tree: `TREE${n}` }),
    freeze: (n) => ({ ok: clsOf(n).class === 'pass', command: 'freeze', n, ran: true, freeze_exit: 0, verify_line: 'FREEZE_VERIFY: ...',
      outcome_sha: `OSHA${n}`, tree: `TREE${n}` }),
    classify: (n, agentRun) => Object.assign({ ok: true, command: 'classify', n,
      classification: `${RUN}/round_${n}/classification.json`, outcome: `${RUN}/attempt_${n}/outcome.json`,
      probe: `${RUN}/probe/probe_${n}.json` }, agentRun && s.agentClass ? { class: s.agentClass, rule: 'agent:x', evidence: ['a'] } : clsOf(n)),
    budget: () => {
      if (s.wall) return { ok: false, command: 'budget', why: 'wall', rounds_used: st.roundsUsed, max_rounds: s.maxRounds, seconds_left: 0 };
      const left = s.maxRounds - st.roundsUsed;
      return { ok: left > 0, command: 'budget', why: left > 0 ? '' : 'rounds', rounds_used: st.roundsUsed, max_rounds: s.maxRounds, rounds_left: left };
    },
    guard: (n) => {
      st.roundsUsed = Math.max(st.roundsUsed, n);
      const g = s.guards[n] || 'committed';
      return { ok: true, command: 'guard', round: n, action: g === 'empty_explained' ? 'empty' : g, accepted: g !== 'rejected',
        drift_explained: g === 'empty_explained', violations: g === 'rejected' ? [{ rule: 'token', path: 'p' }] : [],
        tree: g === 'committed' ? `TREE${n}` : 'TREE_BASE' };
    },
    finish: (p) => {
      const m = /--status (\S+)/.exec(p); const r = /--reason (\S+)/.exec(p);
      return { ok: true, command: 'finish', status: m[1], reason: r ? r[1] : '', port_result: `${RUN}/port_result.json`,
        review_required: !!s.review };
    },
  };
  return { s, st, scripts, clsOf };
}

function build(argsObj, sc, over) {
  const d = driver(sc);
  const o = over || {};
  const trace = { phases: [], logs: [], labels: [], prompts: {} };
  const g = {
    args: argsObj,
    phase: (t) => trace.phases.push(t),
    log: (m) => trace.logs.push(m),
    agent: async (p, opts) => {
      const label = (opts && opts.label) || '';
      trace.labels.push(label);
      trace.prompts[label] = p;
      if (Object.prototype.hasOwnProperty.call(o, label)) {
        const v = o[label];
        return typeof v === 'function' ? v(p) : v;
      }
      const m = /^([a-z]+)(?:_[a-z]+)?(?:_(\d+))?(_agent)?$/.exec(label);
      if (m && d.scripts[m[1]]) return d.scripts[m[1]](m[1] === 'finish' ? unq(p) : parseInt(m[2] || '0', 10), !!m[3]);
      if (label.startsWith('harness_porter:port:')) return { changed_files: ['kernel_workflow/layer/scripts/frameworks.py'], notes: 'n', confidence: 'high' };
      if (label.startsWith('harness_porter:classify:')) return { class: d.s.agentClass || 'unknown', evidence: ['why'], written: 'x' };
      return null;
    },
  };
  const fn = new Function(...Object.keys(g), `return (async () => { ${BODY} })();`);
  return { run: () => fn(...Object.values(g)), trace, d };
}

const porters = (t) => t.labels.filter(l => l.startsWith('harness_porter:port:'));
const has = (t, l) => t.labels.indexOf(l) >= 0;
const finishPrompt = (t) => unq(t.prompts.finish || '');

async function throws(a) {
  try { await build(a).run(); } catch (e) { return String(e.message || e); }
  return '';
}

(async () => {
  const results = [];
  const go = async (a, sc, over) => { const b = build(a, sc, over); const r = await b.run(); results.push(r); return { r, t: b.trace, d: b.d }; };

  console.log('A) argument validation');
  for (const [bad, want] of [
    [{ ...BASE, workflow_dir: '' }, 'workflow_dir is required'],
    [{ ...BASE, run_dir: 'rel/run' }, 'absolute path'],
    [{ ...BASE, repo: '' }, 'repo is required'],
    [{ ...BASE, rev: '' }, 'rev is required'],
    [{ ...BASE, framework: 'trt' }, 'framework must be vllm or sglang'],
    [{ ...BASE, preset: '' }, 'preset is required'],
    [{ ...BASE, gpus: '0,1' }, 'one TP group'],
    [{ ...BASE, gpus: '0+0' }, 'twice'],
    [{ ...BASE, scope: 'all' }, 'scope must be harness or shim'],
    [{ ...BASE, wall_hours: -1 }, 'wall_hours must be a number > 0'],
    [{ ...BASE, run_dir: '/runs/../x' }, "must not contain '..'"],
    [{ ...BASE, exec_prefix: 'docker exec ctr' }, 'exec_prefix must be an absolute executable'],
    [{ ...BASE, exec_prefix: '/bin/in_ctr.sh ctr; rm -rf /' }, 'exec_prefix must be an absolute executable'],
    [{ ...BASE, exec_prefix: "/bin/in_ctr.sh 'ctr'" }, 'exec_prefix must be an absolute executable'],
  ]) {
    const msg = await throws(bad);
    ok(msg.indexOf(want) >= 0, `refused: ${want}`, msg);
  }

  console.log('B) ported in 0 rounds');
  {
    const { r, t } = await go(BASE, { classes: { 0: 'pass' } });
    ok(r.status === 'ported' && r.port_result === `${RUN}/port_result.json`, 'ported with port_result', r);
    ok(porters(t).length === 0, 'no porter round');
    ok(['init', 'probe_0', 'freeze_0', 'classify_0', 'finish'].every(l => has(t, l)), 'init -> probe -> freeze -> classify -> finish', t.labels);
    ok(/--status ported/.test(finishPrompt(t)), 'finish --status ported');
    const init = unq(t.prompts.init);
    ok(/--max-rounds 3 /.test(init) && /--wall-hours 8 /.test(init) && /--scope harness /.test(init), 'defaults: 3 rounds, 8 h, scope harness', init);
    ok(init.indexOf("--facts-ref '/old/task'") >= 0 && init.indexOf("--framework-src '/src/vllm'") >= 0, 'facts_ref / framework_src passed', init);
    ok(init.indexOf(`--tool-scripts '${KWF}/layer/scripts'`) >= 0, 'the TOOL tree drives the run');
  }

  console.log('C) ported in 1 round');
  {
    const { r, t } = await go(BASE, { classes: { 0: 'harness_drift', 1: 'pass' } });
    ok(r.status === 'ported', 'ported', r);
    ok(porters(t).length === 1 && has(t, 'guard_1') && has(t, 'probe_1') && has(t, 'freeze_1') && has(t, 'classify_1'),
      'porter -> guard -> probe -> freeze -> classify', t.labels);
    const p = t.prompts['harness_porter:port:1'];
    ok(/PHASE=port/.test(p) && p.indexOf('roles/harness_porter.md') >= 0, 'porter reads its role, PHASE=port');
    ok(p.indexOf(`${RUN}/round_1/notes.md`) >= 0 && p.indexOf(`${RUN}/round_0/classification.json`) >= 0 && p.indexOf('ALLOWED_FILES') >= 0,
      'porter gets notes path, classification, allowed files');
    ok(p.startsWith('## PROCESS SAFETY'), 'process-safety rules prepended');
  }

  console.log('D) ported in 3 rounds (max_rounds 3)');
  {
    const { r, t } = await go(BASE, { classes: { 0: 'harness_drift', 1: 'harness_drift', 2: 'harness_drift', 3: 'pass' } });
    ok(r.status === 'ported', 'ported after 3 rounds', r);
    ok(porters(t).length === 3, '3 porter rounds', porters(t));
  }

  console.log('E) guard rejection consumes a round');
  {
    const { r, t } = await go(BASE, { classes: { 0: 'harness_drift', 2: 'pass' }, guards: { 1: 'rejected' } });
    ok(r.status === 'ported', 'ported in round 2', r);
    ok(!has(t, 'freeze_1') && has(t, 'freeze_2'), 'no freeze after a rejected diff', t.labels);
    ok(t.prompts['harness_porter:port:2'].indexOf(`${RUN}/round_1/guard.json`) >= 0, 'round 2 porter sees the rejected guard');
    const { r: r2, t: t2 } = await go({ ...BASE, max_rounds: 2 }, { classes: { 0: 'harness_drift' }, guards: { 1: 'rejected', 2: 'rejected' }, maxRounds: 2 });
    ok(r2.status === 'port_failed' && r2.reason === 'rounds', 'two rejections with max_rounds 2 -> port_failed rounds', r2);
    ok(porters(t2).length === 2, 'exactly 2 porter rounds', porters(t2));
  }

  console.log('F) budget exhausted');
  {
    const { r, t } = await go({ ...BASE, max_rounds: 2 }, { classes: {}, maxRounds: 2 });
    ok(r.status === 'port_failed' && r.reason === 'rounds', 'rounds exhausted -> port_failed rounds', r);
    ok(porters(t).length === 2, 'never more than max_rounds porters', porters(t));
    ok(/--reason rounds/.test(finishPrompt(t)), 'finish --reason rounds');
    const { r: r2, t: t2 } = await go(BASE, { classes: { 0: 'harness_drift' }, wall: true });
    ok(r2.status === 'port_failed' && r2.reason === 'wall' && porters(t2).length === 0, 'wall exhausted -> port_failed wall, no porter', r2);
    const { r: r3, t: t3 } = await go({ ...BASE, max_rounds: 0 }, { classes: { 0: 'harness_drift' }, maxRounds: 0 });
    ok(r3.status === 'port_failed' && r3.reason === 'rounds' && porters(t3).length === 0, 'max_rounds 0: classify only', r3);
    const { r: r4 } = await go(BASE, { classes: { 0: 'harness_drift' } }, { freeze_1: { ok: false, command: 'freeze', ran: true, timed_out: true, failing_step: 'timeout', wall_exhausted: true } });
    ok(r4.status === 'port_failed' && r4.reason === 'wall', 'freeze killed by the wall cap -> port_failed wall', r4);
    // the porter's hung-agent bound never exceeds the seconds the wall has left
    const { t: t5 } = await go(BASE, { classes: { 0: 'harness_drift', 1: 'pass' } },
      { budget_1: { ok: true, command: 'budget', why: '', rounds_used: 0, max_rounds: 3, rounds_left: 3, seconds_left: 1200 } });
    ok(/TIME_LEFT_S: 1200\b/.test(t5.prompts['harness_porter:port:1'] || ''), 'porter bound = min(agent timeout, wall left)', t5.prompts['harness_porter:port:1']);
  }

  console.log('G) not_port never ports');
  {
    const { r, t } = await go(BASE, { classes: { 0: { class: 'not_port', rule: 'timing', evidence: ['contended'] } } });
    ok(r.status === 'port_failed' && r.reason === 'not_port' && porters(t).length === 0, 'not_port -> port_failed not_port', r);
    const { r: r2, t: t2 } = await go(BASE, { classes: { 0: 'harness_drift', 1: { class: 'not_port', rule: 'numerics', evidence: ['x'] } } });
    ok(r2.status === 'port_failed' && r2.reason === 'not_port' && porters(t2).length === 1, 'not_port after a port round stops', r2);
  }

  console.log('H) unknown -> classifier agent');
  {
    const { r, t } = await go(BASE, { classes: { 0: 'unknown' } });
    ok(has(t, 'harness_porter:classify:0') && has(t, 'classify_0_agent'), 'classifier agent, then classify --agent-json', t.labels);
    ok(unq(t.prompts.classify_0_agent).indexOf(`--agent-json '${RUN}/round_0/agent_classification.json'`) >= 0, 'agent json path passed');
    ok(r.status === 'port_failed' && r.reason === 'unknown' && porters(t).length === 0, 'still unknown -> port_failed unknown', r);
    const { r: r2, t: t2 } = await go(BASE, { classes: { 0: 'unknown', 1: 'pass' }, agentClass: 'harness_drift' });
    ok(r2.status === 'ported' && porters(t2).length === 1, 'agent says harness_drift -> ported after a round', r2);
    const { r: r3 } = await go(BASE, { classes: { 0: 'unknown' }, agentClass: 'not_port' });
    ok(r3.status === 'port_failed' && r3.reason === 'not_port', 'agent says not_port -> port_failed not_port', r3);
    const { r: rw, t: tw } = await go(BASE, { classes: { 0: 'unknown' }, wall: true });
    ok(rw.status === 'port_failed' && rw.reason === 'wall' && !has(tw, 'harness_porter:classify:0'), 'unknown with the wall spent -> port_failed wall, no classifier', rw);
    const { r: r4 } = await go(BASE, { classes: { 0: 'unknown' } }, { 'harness_porter:classify:0': null });
    ok(r4.status === 'port_failed' && r4.reason === 'error', 'classifier agent null -> port_failed error', r4);
  }

  console.log('I) agent null / script crash / non-JSON');
  {
    const { r } = await go(BASE, { classes: { 0: 'harness_drift' } }, { 'harness_porter:port:1': null });
    ok(r.status === 'port_failed' && r.reason === 'error', 'porter null -> port_failed error', r);
    const { r: r2, t: t2 } = await go(BASE, {}, { init: { ok: false, crashed: true, error: 'no JSON from the script', notes: 'Traceback ...' } });
    ok(r2.status === 'port_failed' && r2.reason === 'error' && !has(t2, 'freeze_0'), 'init non-JSON -> port_failed error, nothing else runs', r2);
    const { r: r3 } = await go(BASE, {}, { freeze_0: null });
    ok(r3.status === 'port_failed' && r3.reason === 'error', 'freeze runner null -> port_failed error', r3);
    const { r: r4 } = await go(BASE, {}, { classify_0: { ok: false, crashed: true, command: 'classify', error: 'KeyError' } });
    ok(r4.status === 'port_failed' && r4.reason === 'error', 'classify crash -> port_failed error', r4);
    const { r: r5 } = await go(BASE, { classes: { 0: 'harness_drift' } }, { guard_1: 'not json' });
    ok(r5.status === 'port_failed' && r5.reason === 'error', 'guard garbage -> port_failed error', r5);
    const { r: r6 } = await go(BASE, {}, { probe_0: () => { throw new Error('api down'); } });
    ok(r6.status === 'port_failed' && r6.reason === 'error', 'agent throwing on every retry -> port_failed error', r6);
    const { r: r7 } = await go(BASE, {}, { finish: null });
    ok(r7.status === 'port_failed' && r7.port_result === `${RUN}/port_result.json` && r7.reason === 'error',
      'finish runner null: still port_failed with the port_result path', r7);
    const { r: r8 } = await go(BASE, { classes: { 0: 'pass' } }, { finish: { ok: true, command: 'finish', status: 'port_failed', reason: 'error', port_result: `${RUN}/port_result.json`, why: 'refused' } });
    ok(r8.status === 'port_failed', 'a finish that refuses ported is reported as port_failed', r8);
    const { r: r9 } = await go(BASE, {}, { classify_0: { ok: true, command: 'classify', class: 'weird' } });
    ok(r9.status === 'port_failed' && r9.reason === 'error', 'an unknown class string -> port_failed error', r9);
  }

  console.log('J) empty rounds and drift explanation');
  {
    const { r, t } = await go({ ...BASE, max_rounds: 2 }, { classes: { 0: 'harness_drift' }, guards: { 1: 'empty', 2: 'empty' }, maxRounds: 2 });
    ok(r.status === 'port_failed' && r.reason === 'rounds' && !has(t, 'freeze_1'), 'empty rounds are spent without a freeze', r);
    const { r: r2, t: t2 } = await go(BASE, { classes: { 0: { class: 'harness_drift', rule: 'facts_drift', evidence: ['d'] },
      1: { class: 'not_port', rule: 'drift_explained', evidence: ['3 explained'], review_required: true } },
      guards: { 1: 'empty_explained' }, review: true });
    ok(r2.status === 'port_failed' && r2.reason === 'not_port', 'explained but unfixed drift -> port_failed not_port', r2);
    ok(!has(t2, 'freeze_1') && has(t2, 'classify_1'), 'explained drift: reclassified, no refreeze', t2.labels);
    ok(/--n 1 --attempt 0 /.test(unq(t2.prompts.classify_1)), 'the explanation-only round reads the recorded attempt 0', unq(t2.prompts.classify_1));
  }

  console.log('L) held seal / tree / hashes; tampering; probes that checked nothing; reruns');
  {
    const { r, t } = await go(BASE, { classes: { 0: 'harness_drift', 1: 'pass' } });
    ok(r.status === 'ported', 'ported', r);
    ok(/--seal 'SEAL0'/.test(unq(t.prompts.budget_1)) && /--seal 'SEAL0' --tree 'TREE0'/.test(unq(t.prompts.probe_0)) &&
      /--seal 'SEAL0' --tree 'TREE0'/.test(unq(t.prompts.guard_1)), 'seal + accepted tree passed to the driver', unq(t.prompts.guard_1));
    ok(/--tree 'TREE1'/.test(unq(t.prompts.freeze_1)), 'the tree the guard accepted is the one held next', unq(t.prompts.freeze_1));
    ok(/--n 1 --attempt 1 --seal 'SEAL0' --outcome-sha 'OSHA1' --probe-sha 'PSHA1'/.test(unq(t.prompts.classify_1)), 'classify pins the recorded attempt + hashes', unq(t.prompts.classify_1));
    ok(/--status ported .*--n 1 --attempt 1 --outcome-sha 'OSHA1' --probe-sha 'PSHA1'/.test(finishPrompt(t)), 'finish ported re-derives from the held attempt', finishPrompt(t));
    ok(/framework_port\.py guard --run \/runs\/fp1 --round 1 --dry-run/.test(t.prompts['harness_porter:port:1']), 'porter pre-check = guard --dry-run');
    const { r: r2 } = await go(BASE, {}, { probe_0: { ok: false, command: 'probe', status: 'error', error: 'fw_probe wrote no probe.json' } });
    ok(r2.status === 'port_failed' && r2.reason === 'error', 'a probe that checked nothing -> port_failed error', r2);
    const { r: r3 } = await go(BASE, { classes: { 0: 'harness_drift' } }, { freeze_1: { ok: false, command: 'freeze', tampered: true, error: 'tampered: preset' } });
    ok(r3.status === 'port_failed' && r3.reason === 'guard', 'a tampered run -> port_failed guard', r3);
    const { r: r4 } = await go(BASE, { classes: { 0: 'harness_drift' } }, { budget_1: { ok: false, command: 'budget', tampered: true, error: 'tampered' } });
    ok(r4.status === 'port_failed' && r4.reason === 'guard', 'tampered budget -> port_failed guard', r4);
    const { r: r5 } = await go(BASE, {}, { freeze_0: { ok: false, command: 'freeze', ran: true, failing_step: 'tampered', error: 'snapshot changed' } });
    ok(r5.status === 'port_failed' && r5.reason === 'guard', 'snapshot changed during a freeze -> port_failed guard', r5);
    const { r: r6, t: t6 } = await go(BASE, {}, { init: { ok: false, command: 'init', already_initialised: true, error: 'already initialised' } });
    ok(r6.status === 'port_failed' && !has(t6, 'finish') && r6.port_result === '', 'an existing run_dir: port_failed, finish never runs', { r6, labels: t6.labels });
    const { r: r7 } = await go(BASE, {}, { init: { ok: true, command: 'init', task_name: 't' } });
    ok(r7.status === 'port_failed' && r7.reason === 'error', 'init without seal / tree -> port_failed error', r7);
  }

  console.log('L) exec_prefix (orchestrator outside the framework image)');
  {
    const pre = '/abs/bin/in_ctr.sh fp-vllm-new /runs/fp1';
    const { r, t } = await go({ ...BASE, exec_prefix: pre }, { classes: { 0: 'harness_drift', 1: 'pass' } });
    ok(r.status === 'ported', 'ported with exec_prefix', r);
    const steps = ['init', 'probe_0', 'freeze_0', 'classify_0', 'guard_1', 'probe_1', 'freeze_1', 'classify_1', 'finish'];
    ok(steps.every(l => has(t, l) && unq(t.prompts[l]).indexOf(`${pre} python3 '${KWF}/layer/scripts/framework_port.py'`) >= 0),
      'every driver step runs behind the prefix', steps.filter(l => !(has(t, l) && unq(t.prompts[l]).indexOf(pre) >= 0)));
    const port = t.prompts['harness_porter:port:1'] || '';
    ok(port.indexOf(`GUARD_CHECK: ${pre} python3 ${KWF}/layer/scripts/framework_port.py guard`) >= 0 &&
      port.indexOf(`EXEC_PREFIX: ${pre}`) >= 0, 'the porter gets GUARD_CHECK and EXEC_PREFIX with the prefix', port.slice(-1500));
    const b = build(BASE, { classes: { 0: 'harness_drift', 1: 'pass' } }); await b.run();
    ok(unq(b.trace.prompts.init).indexOf(`python3 '${KWF}/layer/scripts/framework_port.py' init`) >= 0 &&
      unq(b.trace.prompts.init).indexOf('in_ctr') < 0 &&
      (b.trace.prompts['harness_porter:port:1'] || '').indexOf('EXEC_PREFIX: (none') >= 0, 'no prefix by default');
  }

  console.log('K) invariant + script hygiene');
  ok(results.length > 0 && results.every(x => x && (x.status === 'ported' || x.status === 'port_failed') &&
    (x.port_result || /already initialised/.test(x.why || ''))),
    `every scenario (${results.length}) ends ported|port_failed with a port_result`, results.map(x => x && x.status));
  {
    const code = SRC.replace(/\/\*[\s\S]*?\*\//g, '').split('\n').map(l => (/['"`][^'"`]*\/\//.test(l) ? l : l.split('//')[0])).join('\n');
    for (const [name, re] of [['Date.now', /\bDate\.now\b/], ['Math.random', /\bMath\.random\b/], ['new Date', /\bnew\s+Date\b/],
      ['process.', /\bprocess\./], ['require(', /\brequire\s*\(/], ['import(', /\bimport\s*\(/]]) {
      ok(!re.test(code), `no ${name}`);
    }
    ok(!/\bparallel\(|\bpipeline\(|\bworkflow\(/.test(code), 'sequential: no parallel()/pipeline()/workflow()');
    const role = fs.readFileSync(path.join(LAYER_DIR, 'roles', 'harness_porter.md'), 'utf8');
    ok(/PHASE=port/.test(role) && /PHASE=classify/.test(role), 'role covers PHASE=port and PHASE=classify');
    ok(/drift_explained/i.test(role) && /review_required/.test(role) && /never accepted/.test(role), 'role: drift explanation is review_required, never ported');
    ok(/version[- ]string/i.test(role) && /old branch/i.test(role), 'role: feature detection, keep the old branch');
    ok(/EXEC_PREFIX python3/.test(role), 'role: framework commands run behind EXEC_PREFIX');
  }

  console.log(failures ? `\n${failures} FAILURE(S)` : '\nALL PASS');
  process.exit(failures ? 1 : 0);
})();
