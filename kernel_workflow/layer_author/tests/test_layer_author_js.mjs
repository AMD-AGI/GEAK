#!/usr/bin/env node
// layer_author.js state machine (layer_author_js.md §10), CPU only: the Workflow runtime globals are stubbed; the
// "runner" agent is answered from an in-memory script of exit codes / verdict JSON keyed by the command it was given.
// Run: node kernel_workflow/layer_author/tests/test_layer_author_js.mjs
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import crypto from 'crypto';
import os from 'os';
import { createRequire } from 'module';
import { spawnSync } from 'child_process';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const LA = path.resolve(HERE, '..');
const SRC = fs.readFileSync(path.join(LA, 'layer_author.js'), 'utf8');
const BODY = SRC.replace(/^export const meta/m, 'const meta');
const TASK = '/eval/layers/m_full_tp2_task';
const W = '/eval/mk/full';
const SESSION = '/eval/mk/.exec/la_t1';
const nsha = (x) => crypto.createHash('sha256').update(x, 'utf8').digest('hex');
// independent of layer_author.js: canonical JSON (sorted keys) + node crypto sha256
const ncanon = (v) => (v === null || v === undefined ? 'null' : Array.isArray(v) ? '[' + v.map(ncanon).join(',') + ']'
  : typeof v === 'object' ? '{' + Object.keys(v).sort().map((k) => JSON.stringify(k) + ':' + ncanon(v[k])).join(',') + '}'
    : typeof v === 'number' && !Number.isFinite(v) ? 'null' : JSON.stringify(v));
const unq = (s) => s.slice(1, -1).replace(/'\\''/g, "'");
function signed(session, id, cmd, res) {
  const tail = String(res.tail || ''), tsha = nsha(tail), json = res.json == null ? null : res.json;
  const digest = nsha(['mk.exec_receipt/1', session, id, nsha(cmd), String(res.exit), json === null ? 'null' : nsha(ncanon(json)), tsha].join('\n') + '\n');
  return { session, id, exit: res.exit, json, tail, tail_sha: tsha, digest };
}
let failures = 0;
const ok = (c, m, d) => { if (!c) { console.error('  FAIL:', m, d !== undefined ? '-> ' + JSON.stringify(d) : ''); failures++; } else console.log('  ok:', m); };

// scenario: {checkOnly:{contract:0,...}, utOk, lock:{stage:[exits]}, verify:{'direct.r0':[{exit,json}]}, agents:{prefix:fn}}
function build(argsObj, sc = {}) {
  const trace = { cmds: [], wrapped: [], forged: [], agents: [], workflow: [], phases: [], logs: [] };
  const queues = JSON.parse(JSON.stringify(sc.verify || {}));
  const lockQ = JSON.parse(JSON.stringify(sc.lock || {}));
  const cmdOf = (p) => { const m = p.match(/\n {4}(.+)\n/); return m ? m[1] : ''; };
  // sc.forge: [{ match: <substring of the inner command>, answer: {...fields an LLM runner made up} }] (consumed once)
  const forge = JSON.parse(JSON.stringify(sc.forge || []));
  const hit = (x, c) => (x.re ? new RegExp(x.re).test(c) : c.includes(x.match));
  const done = {};   // mk_exec: an id runs once; asking again replays its receipt
  const wrapped = (wcmd) => {
    const m = wcmd.match(/ run --session '([^']*)' --id (\S+) --timeout \d+(?: --json '[^']*')? --cmd ('.*')$/);
    if (!m) {   // pre-MKRUN driver (runs the command line itself, trusts {exit, json, tail}): forgeries pass through
      const res = runner(wcmd), f = forge.findIndex((x) => hit(x, wcmd));
      if (f >= 0) { trace.forged.push(wcmd); return Object.assign(res, forge.splice(f, 1)[0].answer); }
      return res;
    }
    const inner = unq(m[3]);
    trace.wrapped.push(wcmd);
    if (!(m[2] in done)) { const res = runner(inner); done[m[2]] = res === null ? null : signed(m[1], m[2], inner, res); }
    if (done[m[2]] === null) return null;   // scenario {lost: true}: the LLM runner returns nothing (every ask)
    const f = forge.findIndex((x) => hit(x, inner));
    if (f >= 0) { const a = forge.splice(f, 1)[0].answer; trace.forged.push(inner); return Object.assign({}, done[m[2]], a); }
    return done[m[2]];
  };
  const runner = (cmd) => {
    trace.cmds.push(cmd);
    const has = (s) => cmd.includes(s);
    if (has('cold_verify.py selfcheck')) return { exit: sc.selfcheck != null ? sc.selfcheck : 0, json: null, tail: '' };
    if (has('mkut.py selfcheck')) return { exit: 0, json: null, tail: '' };
    if (has('verify ut-upstream')) return { exit: sc.utOk === false ? 5 : 0, json: null, tail: '' };
    if (has('python3 -B -c')) return { exit: 0, json: { layer_kind: 'full', tp: 2, gfx: 'gfx942', phases: ['decode'], widths: [1], required_gpu_count: 2 }, tail: '' };
    let m = cmd.match(/cold_verify\.py verify (\w+) --work \S+ --check-only/);
    if (m) return { exit: (sc.checkOnly || {})[m[1]] === 0 ? 0 : 1, json: null, tail: '' };
    if (has(' supersede ')) return { exit: 0, json: null, tail: '' };
    m = cmd.match(/cold_verify\.py lock (\w+) .*?(?:--tag (\S+))?$/);
    if (m && has('cold_verify.py lock')) {
      const k = m[1] + (m[2] ? '.' + m[2] : '');
      const qq = lockQ[k] || lockQ[m[1]];
      return { exit: qq && qq.length ? qq.shift() : 0, json: null, tail: 'locked' };
    }
    m = cmd.match(/cold_verify\.py verify (\w+) --work \S+(?: --tag (\S+))?/);
    if (m) {
      const k = m[1] + (m[2] ? '.' + m[2] : '');
      const qq = queues[k] || queues[m[1]];
      const r = qq && qq.length ? qq.shift() : { exit: 0, json: { ok: true, speedup: 1.5, kernel_src_sha: 'sha', status: 'accepted', layer_tol: 0.01 } };
      if (r.lost) return null;
      return { exit: r.exit, json: r.json || null, tail: '' };
    }
    if (has('mkut.py lock ut')) return { exit: 0, json: null, tail: '' };
    if (has('mkut.py verify ut')) return { exit: 0, json: { ok: true }, tail: '' };
    if (has('prepare_direct.py keep')) return { exit: (sc.keepExit != null && has('--restore')) ? sc.keepExit : 0, json: { commit: 'c1' }, tail: '' };
    if (has('prepare_direct.py')) return { exit: 0, json: { workspace: W + '/direct/workspace' }, tail: '' };
    if (has('final_report.py')) {
      const st = (cmd.match(/--stage (\S+)/) || [, ''])[1];
      return { exit: 0, json: { verdicts: {}, confirmed: { stage: st, ok: sc.confirm !== false, detail: 'stub' } }, tail: '' };
    }
    if (has('test -f')) return { exit: 0, json: sc.spec || null, tail: '' };
    return { exit: 0, json: null, tail: '' };
  };
  const g = {
    args: argsObj,
    phase: (t) => trace.phases.push(t),
    log: (m) => trace.logs.push(m),
    workflow: async (ref, a) => { trace.workflow.push({ ref, a }); if (sc.laneThrows) throw new Error('lane crash'); return { eval_dir: '/eval/lane', final_speedup: 1.1 }; },
    agent: async (p, o) => {
      const label = (o && o.label) || '';
      if (label === 'exec:session') return sc.badSession ? { session: SESSION, digest: 'f'.repeat(64) } : { session: SESSION, digest: nsha(`mk.exec_session/1\n${SESSION}\n`) };
      if (label.startsWith('runner:')) return wrapped(cmdOf(p));
      trace.agents.push(label);
      if (sc.hang && label.startsWith(sc.hang)) return new Promise(() => {});   // never returns (hung turn)
      for (const [pre, fn] of Object.entries(sc.agents || {})) if (label.startsWith(pre)) return fn(label, p);
      if (label.startsWith('fusion_engineer')) return { fused: true, correctness: 'pass' };
      return { ok: true };
    },
    setTimeout: sc.hang ? ((f) => setTimeout(f, 5)) : undefined,
    require: sc.require,
  };
  const fn = new Function(...Object.keys(g), `return (async () => { ${BODY} })();`);
  return { run: () => fn(...Object.values(g)), trace };
}

const BASE = { workflow_dir: LA, task_dir: TASK, gpu_ids: '0,1' };
const verifies = (t, stage) => t.cmds.filter((c) => new RegExp(`cold_verify\\.py verify ${stage} --work \\S+(?! --check-only)`).test(c) && !c.includes('--check-only'));
async function go(a, sc) { const b = build(a, sc); let r = null, err = null; try { r = await b.run(); } catch (e) { err = e; } return { r, err, t: b.trace }; }

(async () => {
  console.log('# refused args');
  for (const k of ['route', 'stage_ids', 'probe_steps', 'probe_repeats', 'mode', 'freeze', 'contract_doctor', 'direct_resume', 'kernel_path']) {
    const { err } = await go({ ...BASE, [k]: 'x' });
    ok(err && err.message.includes(`args.${k}`), `refused ${k}`, err && err.message);
  }
  console.log('# nested rules');
  let o = await go({ ...BASE, nested: true, budget: 3 });
  ok(o.err && /runs no Optimize/.test(o.err.message), 'nested budget>0 throws');
  o = await go({ ...BASE, nested: true });
  ok(o.r && o.r.label === 'ok' && o.r.stage === 'direct' && o.t.workflow.length === 0, 'nested default stop_after=direct, no workflow()', o.r);
  o = await go({ ...BASE, nested: true, stop_after: 'handback' });
  ok(o.err && /stop_after <= direct/.test(o.err.message), 'nested stop_after handback throws');
  o = await go({ ...BASE, task_dir: TASK, freeze_spec: '/s.json' });
  ok(o.err && /exactly one/.test(o.err.message), 'task_dir xor freeze_spec');

  console.log('# happy path (top level, budget 2)');
  o = await go({ ...BASE, budget: 2 });
  ok(o.r && o.r.label === 'ok' && o.r.stage === 'handback', 'label ok at handback', o.r && [o.r.label, o.r.stage, o.r.reason]);
  ok(o.t.workflow.length === 1 && o.t.workflow[0].ref.scriptPath.endsWith('/kernel_lane.js'), 'one kernel_lane workflow()');
  const la = o.t.workflow[0] && o.t.workflow[0].a;
  ok(la && la.candidate_floor === 0.5 && la.job_gpu_ids === '0,1' && la.apply_to_original === 'false' && la.mode === 'optimize', 'kernel_lane args', la);
  ok(o.t.cmds.some((c) => c.includes('accept direct') && c.includes('--tag r0')), 'accept direct --tag r0');
  ok(o.t.cmds.filter((c) => c.includes('cold_verify.py verify') && !c.includes('--check-only') && !c.includes('ut-upstream')).every((c) => c.startsWith('env GEAK_GPU_RUN_TIMEOUT=21600 bash ') && c.includes('group:0,1 --')), 'every verify under gpu_lock group:0,1');

  console.log('# exit 3: rerun <= gate_lock_retries, not a fix round');
  o = await go({ ...BASE, budget: 0, stop_after: 'direct' }, { verify: { 'direct.r0': [{ exit: 3 }, { exit: 3 }, { exit: 0, json: { ok: true, speedup: 1.2, kernel_src_sha: 's' } }] } });
  ok(o.r && o.r.label === 'ok', 'direct ok after two no_verdicts', o.r && o.r.reason);
  ok(verifies(o.t, 'direct').length === 3 && o.t.agents.filter((l) => l.startsWith('fusion_engineer')).length === 1, '3 verify calls, 1 fusion turn');
  o = await go({ ...BASE, budget: 0, stop_after: 'direct' }, { verify: { 'direct.r0': [{ exit: 3 }, { exit: 3 }, { exit: 3 }] } });
  ok(o.r && o.r.label === 'failed' && /no_verdict/.test(o.r.reason) && o.t.agents.filter((l) => l.startsWith('fusion_engineer')).length === 1, 'exit 3 x3 -> failed, no fix round', o.r);

  console.log('# exit 4: stop');
  o = await go({ ...BASE, budget: 0 }, { verify: { contract: [{ exit: 4 }] } });
  ok(o.r && o.r.label === 'failed' && o.r.reason === 'judge_tampered' && !o.t.agents.some((l) => l.startsWith('fusion_engineer')), 'verify 4 -> failed judge_tampered, no further agent', o.r);
  o = await go({ ...BASE }, { selfcheck: 4 });
  ok(o.r && o.r.label === 'failed' && o.r.reason === 'judge_tampered' && o.t.agents.length === 0, 'selfcheck 4 -> nothing runs', o.r);

  console.log('# exit 5: one re-lock');
  o = await go({ ...BASE, stop_after: 'contract' }, { verify: { contract: [{ exit: 5 }, { exit: 0, json: { ok: true } }] } });
  ok(o.r && o.r.label === 'ok' && o.t.cmds.filter((c) => c.includes('cold_verify.py lock contract')).length === 2, '5 then 0 -> relock once, ok', o.r);
  o = await go({ ...BASE, stop_after: 'contract', contract_attempts: 1 }, { verify: { contract: [{ exit: 5 }, { exit: 5 }] } });
  ok(o.r && o.r.label === 'failed' && o.r.stage === 'contract', 'second 5 -> failed', o.r);

  console.log('# contract attempts / weak controls');
  o = await go({ ...BASE, stop_after: 'contract' }, { verify: { contract: [{ exit: 1, json: { ok: false, problems: ['F3 not all steps'] } }, { exit: 0, json: { ok: true } }] } });
  ok(o.r && o.r.label === 'ok' && o.t.agents.filter((l) => l.startsWith('architect')).length === 2, 'second architect attempt passes');
  o = await go({ ...BASE, stop_after: 'contract' }, { verify: { contract: [{ exit: 1, json: { ok: false, weak_controls_only: true, problems: ['calibrate: control c1: no check catches it at 3 x layer_tol'] } }] } });
  ok(o.r && o.r.label === 'failed' && /weak_controls/.test(o.r.reason) && o.t.agents.filter((l) => l.startsWith('architect')).length === 1, 'weak controls end the Contract (S-19)', o.r);

  console.log('# direct fix rounds');
  const fail = { exit: 1, json: { ok: false, category: 'handoff_race', problems: ['probe: x'] } };
  o = await go({ ...BASE, stop_after: 'direct', direct_fixes: 2 }, { verify: { 'direct.r0': [fail], 'direct.fix1': [fail], 'direct.fix2': [fail] } });
  ok(o.r && o.r.label === 'failed' && o.t.agents.filter((l) => l.startsWith('fusion_engineer:direct')).length === 3, 'direct_fixes=2 -> 3 turns then failed', o.r);
  // MKE2E (T13 on GPU): every real verdict carries `upstream` = {stage: sha} (cold_verify.py); it must not read as
  // "upstream changed" (that is exit 5 only)
  const up = { ut: 'a'.repeat(64), contract: 'b'.repeat(64) };
  const failUp = { exit: 1, json: { ok: false, category: 'compile', problems: ['l1: x'], upstream: up } };
  o = await go({ ...BASE, stop_after: 'direct', direct_fixes: 2, direct_speed_refines: 0 }, { verify: { 'direct.r0': [failUp], 'direct.fix1': [failUp], 'direct.fix2': [{ exit: 0, json: { ok: true, speedup: 0.5, kernel_src_sha: 's', upstream: up } }] } });
  ok(o.r && o.r.label === 'ok' && o.t.agents.filter((l) => l.startsWith('fusion_engineer:direct')).length === 3, 'verdict.upstream (sha map) on a failed gate -> fix rounds still run', o.r);
  o = await go({ ...BASE, stop_after: 'contract', contract_attempts: 2 }, { verify: { contract: [{ exit: 1, json: { ok: false, problems: ['tol: x'], upstream: { ut: 'a'.repeat(64) } } }] } });
  ok(o.r && o.r.label === 'ok' && o.t.agents.filter((l) => l.startsWith('architect')).length === 2, 'verdict.upstream (sha map) on a failed contract -> attempt 2 runs', o.r);
  o = await go({ ...BASE, stop_after: 'direct' }, { agents: { 'fusion_engineer': () => ({ fused: false, correctness: 'fail', notes: 'D1 not reached' }) } });
  ok(o.r && o.r.label === 'failed' && verifies(o.t, 'direct').length === 0, 'unfinished turn -> no verify direct', o.r);
  o = await go({ ...BASE, stop_after: 'direct' }, { verify: { 'direct.r0': [{ exit: 1, json: { ok: false, blocked: true, problems: ['blocked: no probe sequences for decode'] } }] } });
  ok(o.r && o.r.label === 'blocked' && o.r.stage === 'direct', 'blocked verdict -> blocked: direct', o.r);

  console.log('# speed rounds');
  o = await go({ ...BASE, stop_after: 'direct', direct_speed_refines: 2 }, { verify: {
    'direct.r0': [{ exit: 0, json: { ok: true, speedup: 0.8, kernel_src_sha: 'a' } }],
    'direct.speed1': [{ exit: 0, json: { ok: true, speedup: 0.9, kernel_src_sha: 'b' } }],
    'direct.speed2': [{ exit: 0, json: { ok: true, speedup: 0.85, kernel_src_sha: 'c' } }] } });
  ok(o.r && o.r.direct.speed.final === 0.9 && o.r.direct.speed.rounds[0].kept && !o.r.direct.speed.rounds[1].kept, 'faster kept, slower reverted', o.r && o.r.direct);
  ok(o.t.cmds.some((c) => c.includes('--restore c1')) && o.t.cmds.some((c) => c.includes('accept direct') && c.includes('--tag speed1')), 'restore called; best tag accepted');
  o = await go({ ...BASE, stop_after: 'direct', direct_speed_refines: 1 }, { verify: {
    'direct.r0': [{ exit: 0, json: { ok: true, speedup: 0.8, kernel_src_sha: 'a' } }],
    'direct.speed1': [{ exit: 1, json: { ok: false, category: 'hang' } }] } });
  ok(o.r && o.r.label === 'ok' && o.t.cmds.some((c) => c.includes('--tag r0') && c.includes('accept')), 'FAIL speed round -> restore, r0 accepted');

  console.log('# optimize failure keeps the seed');
  o = await go({ ...BASE, budget: 2 }, { laneThrows: true });
  ok(o.r && o.r.label === 'ok' && o.r.optimize.status === 'lane_failed' && o.t.cmds.some((c) => c.includes('pack_handback.py')), 'lane throws -> lane_failed, handback runs', o.r && o.r.optimize);
  o = await go({ ...BASE, budget: 2 }, { verify: { optimize: [{ exit: 1, json: { ok: false, status: 'rejected' } }] } });
  ok(o.r && o.r.label === 'ok' && o.r.optimize.status === 'rejected', 'rejected optimize -> seed stays, ok');

  console.log('# optimize lane runs in the container');
  o = await go({ ...BASE, budget: 2, exec_prefix: '/r/bin/e2e_cx w3-x' });
  ok(o.t.workflow[0] && /prefix it with `\/r\/bin\/e2e_cx w3-x`/.test(o.t.workflow[0].a.task), 'lane task names exec_prefix (MKE2E T15: lane ran on host, gpu_lock EACCES)', o.t.workflow[0] && o.t.workflow[0].a.task);
  o = await go({ ...BASE, budget: 2 });
  ok(o.t.workflow[0] && !/EXECUTION:/.test(o.t.workflow[0].a.task), 'no exec_prefix -> no EXECUTION line');

  console.log('# direct inputs');
  let fp = '';
  o = await go({ ...BASE, budget: 0, stop_after: 'direct' }, { agents: { fusion_engineer: (l, p) => { fp = p; return { fused: true, correctness: 'pass' }; } } });
  ok(/"GUARD_JSON": "[^"]*\/direct\/workspace\/kernel_src\/mk_guard\.json"/.test(fp), 'GUARD_JSON = the workspace guard prepare_direct writes (MKE2E T11: was direct/mk_guard.json)', (fp.match(/"GUARD_JSON": "[^"]*"/) || [])[0]);

  console.log('# resume from verdict files');
  o = await go({ ...BASE, budget: 2 }, { checkOnly: { contract: 0, direct: 0 } });
  ok(o.r && o.r.label === 'ok' && !o.t.agents.some((l) => l.startsWith('architect') || l.startsWith('fusion_engineer')) && o.t.workflow.length === 1, 'contract+direct ok -> resume at optimize', o.t.agents);
  o = await go({ ...BASE, budget: 0 }, { checkOnly: { contract: 0 } });
  ok(o.r && !o.t.agents.some((l) => l.startsWith('architect')) && o.t.agents.some((l) => l.startsWith('fusion_engineer')), 'contract ok -> resume at direct');
  o = await go({ ...BASE, budget: 0 }, { checkOnly: { contract: 0, direct: 0, handback: 0, final: 0 } });
  ok(o.r && o.r.label === 'ok' && o.t.agents.length === 0, 'all ok -> report only', o.t.agents);
  o = await go({ ...BASE, budget: 0, start_from: 'contract' }, { checkOnly: { contract: 0, direct: 0 } });
  ok(o.r && o.t.agents.some((l) => l.startsWith('architect')) && o.t.cmds.some((c) => c.includes('supersede') && c.includes('--from contract')), 'start_from forces re-run + supersede');
  o = await go({ ...BASE }, { utOk: false });
  ok(o.r && o.r.label === 'failed' && o.r.stage === 'ut', 'task without accepted UT verdict -> failed: ut', o.r);

  console.log('# freeze_spec -> UT stage');
  o = await go({ workflow_dir: LA, freeze_spec: '/spec.json', gpu_ids: '0+1', stop_after: 'ut' }, { utOk: false, spec: { task_dir: TASK, layer_kind: 'full' } });
  ok(o.t.agents.some((l) => l.startsWith('ut:full')) && o.t.cmds.some((c) => c.includes('mkut.py lock ut')) && o.t.cmds.some((c) => c.includes('mkut.py verify ut') && c.includes('group:0,1')), 'UT agent then mkut lock + verify under the lease');

  console.log('# MKREV: process control');
  o = await go({ ...BASE, budget: 0, stop_after: 'direct' }, { confirm: false });
  ok(o.r && o.r.label === 'failed' && /unconfirmed/.test(o.r.reason), 'driver ok but verdict files not confirmed -> failed', o.r && [o.r.label, o.r.reason]);
  o = await go({ ...BASE, start_from: 'handback', stop_after: 'direct' });
  ok(o.err && /after stop_after/.test(o.err.message), 'start_from after stop_after throws', o.err && o.err.message);
  o = await go({ ...BASE, budget: 0 }, { checkOnly: { contract: 0 } });
  ok(o.t.cmds.some((c) => c.includes(' supersede ') && c.includes('--from direct')), 'resume at direct supersedes direct and downstream (stale optimize / final)');
  o = await go({ ...BASE, budget: 0, start_from: 'direct' }, { checkOnly: {} });
  ok(o.r && o.r.label === 'failed' && o.r.stage === 'contract' && !o.t.agents.some((l) => l.startsWith('fusion_engineer')), 'start_from=direct without an ok contract -> failed: contract, no agent', o.r);
  o = await go({ ...BASE, stop_after: 'contract' }, { verify: { contract: [{ exit: 1, json: { ok: false, weak_controls_only: true, problems: ['calibrate: control c1: x'] } }] } });
  ok(o.r && o.r.label === 'failed' && /weak_controls/.test(o.r.reason) && o.t.agents.filter((l) => l.startsWith('architect')).length === 1, 'weak_controls_only verdict field ends the Contract', o.r);
  o = await go({ ...BASE, stop_after: 'contract' }, { verify: { contract: [{ exit: 1, json: { ok: false, problems: ['stage s1: weak bound'] } }, { exit: 0, json: { ok: true } }] } });
  ok(o.r && o.r.label === 'ok' && o.t.agents.filter((l) => l.startsWith('architect')).length === 2, 'the word "weak" in a problem is not routing (verdict field only)', o.r);
  o = await go({ ...BASE, stop_after: 'contract' }, { hang: 'architect', verify: { contract: [{ exit: 1, json: { ok: false, problems: ['x'] } }] } });
  ok(o.r && o.r.label === 'failed' && /agent_timeout/.test(o.r.reason) && o.t.agents.filter((l) => l.startsWith('architect')).length === 1, 'hung architect: lock/verify once, no second agent on the same dir', o.r);
  o = await go({ ...BASE, stop_after: 'direct', direct_speed_refines: 3 }, { hang: 'fusion_engineer:direct:full:speed', verify: { 'direct.r0': [{ exit: 0, json: { ok: true, speedup: 0.8, kernel_src_sha: 'a' } }] } });
  ok(o.r && o.r.label === 'ok' && o.t.agents.filter((l) => l.includes(':speed')).length === 1 && !o.t.cmds.some((c) => c.includes('--restore')) && o.t.cmds.some((c) => c.includes('accept direct') && c.includes('--tag r0')), 'hung speed agent: no restore, no further round, r0 accepted', o.r && o.r.direct);
  o = await go({ ...BASE, stop_after: 'direct', direct_speed_refines: 2 }, { keepExit: 1, verify: {
    'direct.r0': [{ exit: 0, json: { ok: true, speedup: 0.8, kernel_src_sha: 'a' } }],
    'direct.speed1': [{ exit: 0, json: { ok: true, speedup: 0.7, kernel_src_sha: 'b' } }] } });
  ok(o.r && o.r.label === 'ok' && o.r.direct.speed.final === 0.8 && o.t.cmds.some((c) => c.includes('accept direct') && c.includes('--tag r0')) && o.t.agents.filter((l) => l.includes(':speed')).length === 1, 'restore failure: keep the faster r0 snapshot, stop refining', o.r && o.r.direct);
  o = await go({ ...BASE, stop_after: 'direct', direct_speed_refines: 2 }, { verify: { 'direct.r0': [{ exit: 0, json: { ok: true, speedup: 0.8 } }] } });
  ok(o.r && o.r.label === 'ok' && !o.t.agents.some((l) => l.includes(':speed')) && !o.t.cmds.some((c) => c.includes('--sha none')), 'no kernel_src_sha -> no speed rounds (no restore point)', o.r && o.r.direct);
  o = await go({ ...BASE, stop_after: 'direct' }, { verify: { 'direct.r0': [{ lost: true }] } });
  ok(o.r && o.r.label === 'failed' && o.t.agents.filter((l) => l.startsWith('fusion_engineer')).length === 1, 'runner lost on verify -> no fix round on an unknown verdict', o.r);
  o = await go({ ...BASE, budget: 2 });
  ok(o.t.cmds.filter((c) => c.includes('gpu_lock.sh')).every((c) => c.startsWith('env GEAK_GPU_RUN_TIMEOUT=21600 bash ')), 'GPU commands carry GEAK_GPU_RUN_TIMEOUT (gpu_lock.sh group default kills at 900 s)');
  ok(o.t.cmds.some((c) => c.includes('prepare_direct.py --task-snapshot') && c.includes('/verdict/contract.snapshot/contract')), 'prepare_direct reads the judged Contract snapshot');
  ok(!o.t.cmds.some((c) => c.includes('--legacy-fields')), 'no --legacy-fields unless args.legacy_fields (MKSLIM3-T1)');
  o = await go({ ...BASE, stop_after: 'direct', legacy_fields: true }, { verify: { 'direct.r0': [{ exit: 0, json: { ok: true } }] } });
  ok(o.t.cmds.some((c) => c.includes('prepare_direct.py --task-snapshot') && c.endsWith(' --force --legacy-fields')), 'args.legacy_fields -> prepare_direct --legacy-fields (deprecated shim)');

  console.log('# MKRUN-1: an LLM runner answer counts only with the mk_exec receipt');
  const T07 = 'LA_ERROR: INPUTS_CHANGED: the judge manifest changed since the lock (re-lock)';
  o = await go({ ...BASE, budget: 0, start_from: 'contract', stop_after: 'contract' }, { forge: [{ match: ' supersede ', answer: { exit: 5, tail: T07 } }] });
  ok(o.r && o.r.label === 'ok' && o.r.stage === 'contract', 'T07: runner claims supersede exit 5 (rc 0 really) -> rejected, re-asked, contract runs', o.r && [o.r.label, o.r.stage, o.r.reason]);
  ok(o.t.cmds.filter((c) => c.includes(' supersede ')).length === 1 && o.t.forged.length === 1 && o.t.logs.some((l) => /digest mismatch/.test(l)), 'supersede executed once (the re-ask replays), mismatch logged');
  o = await go({ ...BASE, budget: 0, start_from: 'contract' }, { forge: [{ match: ' supersede ', answer: { exit: 5, tail: T07 } }, { match: ' supersede ', answer: { exit: 5, tail: T07 } }] });
  ok(o.r && o.r.label === 'failed' && o.r.stage === 'load' && /exec unverified/.test(o.r.reason) && !/exit 5/.test(o.r.reason) && !o.t.agents.some((l) => l.startsWith('architect')), 'runner lies twice -> failed: exec unverified (never "exit 5")', o.r && o.r.reason);
  o = await go({ ...BASE, budget: 0, stop_after: 'direct' }, { checkOnly: { contract: 0 }, forge: [{ match: 'prepare_direct.py --task-snapshot', answer: { exit: 1, json: null, tail: "FileExistsError: [Errno 17] File exists: '/eval/mk/full/direct/workspace'" } }] });
  ok(o.r && o.r.label === 'ok' && o.r.stage === 'direct' && o.t.cmds.filter((c) => c.includes('prepare_direct.py --task-snapshot')).length === 1, 'T11: runner reports FileExistsError for a prepare that succeeded -> rejected; prepare ran once; direct ok', o.r && [o.r.label, o.r.reason]);
  o = await go({ ...BASE, stop_after: 'contract', contract_attempts: 1 }, { verify: { contract: [{ exit: 1, json: { ok: false, problems: ['tol: x'] } }] }, forge: [{ re: "-- python3 .*verify contract --work '[^']+'$", answer: { exit: 0, json: { ok: true, layer_tol: 0.01 } } }] });
  ok(o.t.forged.length === 1 && /-- python3 .*verify contract/.test(o.t.forged[0]), 'the forged answer was the gate verify (not a check-only)', o.t.forged);
  ok(o.r && o.r.label === 'failed' && o.r.stage === 'contract' && /tol: x/.test(o.r.reason), 'runner turns a failed verdict into ok -> rejected; the real verdict (FAIL) decides', o.r && o.r.reason);
  o = await go({ ...BASE, budget: 0, stop_after: 'contract' }, { forge: [{ match: 'cold_verify.py lock contract', answer: { id: '0001_selfcheck_la' } }] });
  ok(o.r && o.r.label === 'ok' && o.t.logs.some((l) => /receipt is for/.test(l)), 'a receipt of another id (replayed old answer) is rejected', o.t.logs.filter((l) => /exec/.test(l)));
  o = await go({ ...BASE, budget: 0 }, { badSession: true });
  ok(o.r && o.r.label === 'failed' && o.r.stage === 'load' && o.t.cmds.length === 0 && /exec session/.test(o.r.reason), 'no signed exec session -> failed at load, no command runs', o.r && o.r.reason);
  o = await go({ ...BASE, budget: 2 });
  ok(o.t.wrapped.length > 10 && o.t.wrapped.every((w) => w.startsWith(`python3 -B ${LA}/tools/mk_exec.py run --session '${SESSION}' --id `)), 'every command goes through tools/mk_exec.py run');
  ok(new Set(o.t.wrapped.map((w) => w.split(' --id ')[1].split(' ')[0])).size === o.t.wrapped.length, 'one id per command');
  ok(o.r && o.r.costs.exec && o.r.costs.exec.transport === 'runner' && o.r.costs.exec.rejected === 0, 'costs.exec reported', o.r && o.r.costs);
  o = await go({ ...BASE, exec_mode: 'native' });
  ok(o.err && /exec_mode=native/.test(o.err.message), 'exec_mode=native without child_process throws');

  console.log('# MKRUN-1: the exec block = node crypto / python mk_exec.py');
  const blk = SRC.slice(SRC.indexOf('// mkexec:begin'), SRC.indexOf('// mkexec:end'));
  const X = new Function(`${blk}\nreturn { sha256Hex, canon, receiptProblem };`)();
  const strs = ['', 'abc', 'a'.repeat(55), 'a'.repeat(56), 'a'.repeat(64), '中文 € 😀   \ud800 x', 'z'.repeat(200001)];
  ok(strs.every((x) => X.sha256Hex(x) === nsha(x)), 'sha256Hex = node crypto (block boundaries, UTF-8, astral, lone surrogate, 200 kB)');
  const MKX = path.join(LA, 'tools', 'mk_exec.py');
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'mkrun_js_'));
  const py = (...a) => spawnSync('python3', ['-B', MKX, ...a], { encoding: 'utf8' });
  const sess = JSON.parse(py('session', '--root', tmp, '--prefix', 'jst').stdout.trim().split('\n').pop().replace(/^MK_EXEC_SESSION /, ''));
  ok(sess.session.startsWith(tmp + '/jst_') && sess.digest === X.sha256Hex(`mk.exec_session/1\n${sess.session}\n`), 'session line signed', sess);
  const vj = { a: 1e-5, b: 0.425078, c: 1.0, d: [1e21, -0.0, 123456789012345678901234, 1e-7, 5e-324, 1.7976931348623157e308], e: '中   " \\ \u0001 😀', f: { z: 1, a: [true, false, null] }, g: 0.1 + 0.2 };
  const jf = path.join(tmp, 'v.json');
  const cmd = `printf '%s' ${JSON.stringify(JSON.stringify(vj)).replace(/\$/g, '\\$')} > ${jf}; echo "line ü"; exit 7`;
  const rr = py('run', '--session', sess.session, '--id', '0001_x', '--json', jf, '--cmd', cmd);
  const rec = JSON.parse(rr.stdout.trim().split('\n').pop().replace(/^MK_EXEC_RECEIPT /, ''));
  ok(rr.status === 7 && rec.exit === 7 && X.receiptProblem(rec, sess.session, '0001_x', cmd) === null, 'python receipt verifies in JS (floats / unicode / big ints / nested)', [rr.status, rr.stderr, X.receiptProblem(rec, sess.session, '0001_x', cmd)]);
  ok(X.canon(rec.json) === spawnSync('python3', ['-B', '-c', `import sys,json;sys.path.insert(0,${JSON.stringify(path.dirname(MKX))});import mk_exec;print(mk_exec.canon(json.load(open(${JSON.stringify(jf)}))))`], { encoding: 'utf8' }).stdout.replace(/\n$/, ''), 'canon(js) = canon(python) on the same file');
  ok(X.receiptProblem({ ...rec, exit: 5 }, sess.session, '0001_x', cmd) !== null && X.receiptProblem({ ...rec, json: { ...rec.json, a: 2 } }, sess.session, '0001_x', cmd) !== null
    && X.receiptProblem(rec, sess.session, '0001_x', cmd + ' ') !== null && X.receiptProblem(rec, sess.session, '0002_x', cmd) !== null, 'changed exit / json / command / id -> rejected');
  ok(X.sha256Hex(rec.tail) === rec.tail_sha, 'tail_sha verifies (UTF-8 tail)');

  console.log('# MKRUN-1: native transport (child_process) end to end through mk_exec.py');
  const nreq = createRequire(import.meta.url);
  const mkNative = (rules) => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mkrun_nat_'));
    const task = path.join(root, 'eval', 'layers', 'm_full_tp2_task'), Wn = path.join(root, 'eval', 'mk', 'full');
    fs.mkdirSync(task, { recursive: true });
    fs.writeFileSync(path.join(task, 'meta.json'), JSON.stringify({ layer_kind: 'full', tp: 2, gfx: 'gfx942', phases: ['decode'], widths: [1] }));
    const scen = path.join(root, 'scenario.json'), lg = path.join(root, 'cmds.log');
    fs.writeFileSync(scen, JSON.stringify({ log: lg, rules: rules(Wn) }));
    return { root, task, Wn, lg, prefix: `python3 -B ${path.join(HERE, 'la_fake_exec.py')} --scenario ${scen}` };
  };
  const baseRules = (Wn) => [
    { match: '--check-only', exit: 1, out: 'CHECK: not ok' },
    { match: 'verify contract --work', exit: 0, json: { ok: true, layer_tol: 0.0123, problems: [] } },
    { match: 'final_report.py', exit: 0, json: { verdicts: { contract: { ok: true } }, layer_tol: 0.0123, confirmed: { stage: 'contract', ok: true, detail: 'stub' } }, json_to: path.join(Wn, 'final_report.json') }];
  let N = mkNative(baseRules);
  o = await go({ workflow_dir: LA, task_dir: N.task, gpu_ids: '0,1', budget: 0, stop_after: 'contract', exec_prefix: N.prefix }, { require: nreq });
  const nl = fs.existsSync(N.lg) ? fs.readFileSync(N.lg, 'utf8').trim().split('\n') : [];
  ok(o.r && o.r.label === 'ok' && o.r.stage === 'contract' && o.r.layer_tol === 0.0123, 'native: real processes, verdict read from the file the command wrote', o.r ? [o.r.label, o.r.stage, o.r.reason, o.r.layer_tol] : o.err && String(o.err));
  ok(o.r && o.r.costs.exec.transport === 'native' && o.t.agents.every((l) => !l.startsWith('runner:') && l !== 'exec:session') && o.t.agents.some((l) => l.startsWith('architect')), 'native: no LLM runner / session agent; architect still an agent', o.t.agents);
  ok(nl.some((c) => /gpu_lock/.test(c)) === false && nl.filter((c) => c.includes('verify contract --work') && !c.includes('--check-only')).length === 1 && nl.some((c) => c.includes('selfcheck')), 'native: each command ran once (gpu_lock unwrapped by the fake prefix)', nl);
  ok(fs.readdirSync(path.join(N.root, 'eval', 'mk', '.exec')).length === 1, 'native: one exec session under <eval_dir>/mk/.exec');
  N = mkNative((Wn) => [{ match: ' supersede ', exit: 5, out: T07 }].concat(baseRules(Wn)));
  o = await go({ workflow_dir: LA, task_dir: N.task, gpu_ids: '0,1', budget: 0, start_from: 'contract', exec_prefix: N.prefix }, { require: nreq });
  ok(o.r && o.r.label === 'failed' && o.r.stage === 'load' && /supersede: exit 5: .*INPUTS_CHANGED/.test(o.r.reason), 'native: a real exit 5 is reported as exit 5 (truth passes through)', o.r && o.r.reason);
  o = await go({ workflow_dir: LA, task_dir: N.task, gpu_ids: '0,1', exec_mode: 'runner', budget: 0, stop_after: 'contract' }, { require: nreq });
  ok(o.r && o.r.costs.exec.transport === 'runner' && o.t.agents.length > 0, 'exec_mode=runner forces the receipt runner even with child_process');

  o = await go({ ...BASE, budget: 0, stop_after: 'direct', direct_fixes: 2 }, { checkOnly: { contract: 0 }, forge: [{ match: "full' --tag r0", answer: { exit: 1, json: { ok: false, category: 'compile' } } }, { match: "full' --tag r0", answer: { exit: 1, json: { ok: false, category: 'compile' } } }] });
  ok(o.r && o.r.label === 'failed' && /no_verdict/.test(o.r.reason) && o.t.agents.filter((l) => l.startsWith('fusion_engineer')).length === 1, 'unverifiable verify answer -> no_verdict, no fix round spent', o.r && [o.r.reason, o.t.agents]);
  const blocked = () => ({ spawn: () => { throw new Error('EPERM: spawn blocked'); } });
  o = await go({ ...BASE, budget: 0, stop_after: 'contract' }, { require: blocked });
  ok(o.r && o.r.label === 'ok' && o.r.costs.exec.transport === 'runner' && o.t.logs.some((l) => /native spawn unusable/.test(l)), 'auto: require present but spawn blocked -> receipt runner', o.r && [o.r.label, o.r.reason, o.r.costs]);
  o = await go({ ...BASE, budget: 0, exec_mode: 'native' }, { require: blocked });
  ok(o.r && o.r.label === 'failed' && o.r.stage === 'load' && o.t.cmds.length === 0, 'exec_mode=native + spawn blocked -> failed at load (no silent runner)', o.r && o.r.reason);

  console.log('# arg drift + size');
  const hook = fs.readFileSync(path.resolve(LA, '..', 'kernel_workflow.js'), 'utf8');
  const fw = (hook.match(/const LAYER_FORWARD = \[([^\]]+)\]/) || [, ''])[1].match(/'([a-z_]+)'/g) || [];
  const when = (SRC.match(/whenToUse: ([\s\S]*?)\n {2}phases/) || [, ''])[1];
  ok(fw.length > 0 && fw.every((k) => when.includes(k.replace(/'/g, ''))), 'every LAYER_FORWARD key is in meta.whenToUse', fw.filter((k) => !when.includes(k.replace(/'/g, ''))));
  const metaSrc = SRC.slice(SRC.indexOf('export const meta = {'), SRC.indexOf('\n};\n') + 3);
  ok(!/'\s*\+|\+\s*'|`/.test(metaSrc), 'meta is a pure literal (Workflow tool refuses BinaryExpression / templates in meta; MKE2E)');
  const lines = SRC.split('\n').length;
  ok(lines <= 716, `layer_author.js ${lines} lines <= 716 (merged MKREV / MKSLIM3 driver 566 + the inline exec primitive, MKRUN-1 / MKRUN-3: no imports in a Workflow script; MKMERGE)`);

  console.log(failures ? `\n${failures} FAILED` : '\nALL PASS');
  process.exit(failures ? 1 : 0);
})();
