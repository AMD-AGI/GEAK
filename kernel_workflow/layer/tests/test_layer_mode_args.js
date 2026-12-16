#!/usr/bin/env node
// layer_mode_args.js: the mode=layer argument shaping shared by kernel_workflow.js and e2e_workflow.js
// (DESIGN_nested_layer.md §2.2-2.3, §4). No GPU, no agent, no network.
//
//   A) layerModeArgs itself: required args, refused args, budget, layer_mode, defaults, the forward whitelist.
//   B) drift: the region between the LAYER-MODE-ARGS sentinels is byte-identical in the module, kernel_workflow.js
//      and e2e_workflow.js (workflow scripts cannot import, so both inline it).
//   C) the whitelist and defaults match layer_author.js (every argument it reads is forwarded; same speed defaults).
//   D) the REAL kernel_workflow.js (mode=layer) and the REAL e2e_workflow.js (mode=layer) issue exactly one workflow()
//      each, on the same layer/layer_author.js, with identical args; they refuse the same conflicts; the existing e2e
//      paths are unchanged.
//
// Run:  node kernel_workflow/layer/tests/test_layer_mode_args.js
'use strict';
const fs = require('fs');
const path = require('path');

const LAYER_DIR = path.resolve(__dirname, '..');
const KWF = path.resolve(LAYER_DIR, '..');
const ROOT = path.resolve(KWF, '..');
const E2E_DIR = path.join(ROOT, 'e2e_workflow');
const MOD_PATH = path.join(LAYER_DIR, 'layer_mode_args.js');
const M = require(MOD_PATH);
const START = '// <<LAYER-MODE-ARGS-START>>';
const END = '// <<LAYER-MODE-ARGS-END>>';
const LAYER_AUTHOR = path.join(LAYER_DIR, 'layer_author.js');

let failures = 0;
const ok = (cond, msg, detail) => {
  if (!cond) { console.error('  FAIL:', msg, detail !== undefined ? '->  ' + JSON.stringify(detail).slice(0, 1500) : ''); failures++; }
  else console.log('  ok:', msg);
};
const errOf = (fn) => { try { fn(); } catch (e) { return String(e.message || e); } return ''; };
process.env.GEAK_LIVE_TRACE = '0';   // the scripts' live tracker never starts here (it also needs require(), absent below)

// Run a workflow script body the way the runtime does (async wrapper, stubbed globals); records workflow() / agent().
function runScript(file, argsObj, workflowResult) {
  const body = fs.readFileSync(file, 'utf8').replace(/^export const meta/m, 'const meta');
  const t = { workflow: [], agents: [], logs: [], phases: [] };
  const g = {
    args: argsObj,
    phase: (x) => t.phases.push(x), log: (m) => t.logs.push(m),
    workflow: async (ref, a) => { t.workflow.push({ scriptPath: ref.scriptPath, args: a }); return workflowResult; },
    agent: async (p, o) => { t.agents.push((o && o.label) || ''); return null; },
    parallel: async (th) => Promise.all(th.map((x) => x().catch(() => null))),
    pipeline: async (items) => items,
    budget: { total: null, spent: () => 0, remaining: () => Infinity },
  };
  const fn = new Function(...Object.keys(g), `return (async () => { ${body} })();`);
  return fn(...Object.values(g)).then((r) => ({ r, t, err: '' }), (e) => ({ r: null, t, err: String(e.message || e) }));
}

(async () => {
  const T = '/ev/layers/dsv4_attn_task';
  console.log('A) layerModeArgs');
  {
    const o = M.layerModeArgs({ task_dir: T, gpu_ids: '0+1+2+3' }, KWF + '/');
    ok(JSON.stringify(o) === JSON.stringify({ task_dir: T, gpu_ids: '0+1+2+3', direct_speed_refines: 3, direct_speed_target: 1.0,
      direct_speed_minutes: 60, route: 'direct', direct_fallback: 'none', budget: 0, mode: 'author', workflow_dir: KWF, nested: true }),
    'minimal: nested, author, direct, no fallback, budget 0, speed defaults, workflow_dir without a trailing slash', o);
    const src = { task_dir: T, gpu_ids: '4+5+6+7', layer_mode: ' REQUALIFY ', old_kernel_src: '/o/ks', old_task_dir: '/o/t',
      old_contract: '/o/c', direct_speed_refines: 1, direct_speed_target: '1.2', direct_speed_minutes: 30, direct_fixes: 0,
      llm_stats: 'false', expected_gfx: 'gfx950', mode: 'layer', workflow_dir: '/elsewhere', nested: false, kernel_path: '/k',
      model_path: '/m', expected_target: 'unknown', gpu_mode: 'pin', backend: 'vllm', tp: 4, unknown_arg: 1, budget: '0' };
    const o2 = M.layerModeArgs(src, KWF);
    ok(o2.mode === 'requalify' && o2.old_kernel_src === '/o/ks' && o2.old_task_dir === '/o/t' && o2.old_contract === '/o/c',
      'layer_mode requalify (trimmed, any case) -> mode requalify, old_* forwarded', o2);
    ok(o2.direct_speed_refines === 1 && o2.direct_speed_target === '1.2' && o2.direct_speed_minutes === 30 && o2.direct_fixes === 0
      && o2.llm_stats === 'false' && o2.expected_gfx === 'gfx950' && o2.budget === 0, 'given layer_author values win over the defaults', o2);
    ok(o2.workflow_dir === KWF && o2.nested === true, 'the caller\'s workflow_dir / mode / nested never pass through', o2);
    ok(['kernel_path', 'model_path', 'expected_target', 'gpu_mode', 'backend', 'tp', 'unknown_arg', 'layer_mode']
      .every((k) => !(k in o2)), 'non-layer_author args stay with the caller', Object.keys(o2));
    ok(Object.keys(o2).every((k) => M.LAYER_MODE_FORWARD.includes(k) || ['mode', 'workflow_dir', 'nested'].includes(k)),
      'every output key is a forwarded layer_author arg or set by layerModeArgs', Object.keys(o2));
    const o3 = M.layerModeArgs({ task_dir: T, gpu_ids: '0', route: 'stages', direct_fallback: 'stages', stage_ids: ['a'], start_from: 'optimize' }, KWF);
    ok(o3.route === 'stages' && o3.direct_fallback === 'stages' && o3.stage_ids[0] === 'a' && o3.start_from === 'optimize',
      'route / direct_fallback / stage_ids / start_from are forwarded as given (layer_author nested refuses them)', o3);
    const o4 = M.layerModeArgs({ task_dir: T, gpu_ids: '0', route: '', direct_fallback: null, exp_root: '', backends: [] }, KWF);
    ok(o4.route === 'direct' && o4.direct_fallback === 'none' && !('exp_root' in o4), 'empty values are absent (defaults apply, nothing forwarded)', o4);
    ok(M.layerModeArgs(src, KWF) !== M.layerModeArgs(src, KWF) && JSON.stringify(M.layerModeArgs(src, KWF)) === JSON.stringify(o2),
      'pure: a fresh object each call, same value');
    ok(JSON.stringify(src.layer_mode) === '" REQUALIFY "' && src.mode === 'layer', 'the caller\'s args are not modified');
    for (const [a, re] of [
      [{ gpu_ids: '0' }, /needs args\.task_dir/], [{ task_dir: '', gpu_ids: '0' }, /needs args\.task_dir/],
      [{ task_dir: T }, /needs args\.gpu_ids/], [{ task_dir: T, gpu_ids: '' }, /needs args\.gpu_ids/],
      [{ task_dir: T, gpu_ids: '0', budget: 1 }, /runs no Optimize \(args\.budget must be 0 or absent, got '1'\)/],
      [{ task_dir: T, gpu_ids: '0', budget: '8' }, /runs no Optimize/], [{ task_dir: T, gpu_ids: '0', budget: 'x' }, /runs no Optimize/],
      [{ task_dir: T, gpu_ids: '0', optimizer: 'evo' }, /does not take args\.optimizer/],
      [{ task_dir: T, gpu_ids: '0', backends: ['hip'] }, /does not take args\.backends/],
      [{ task_dir: T, gpu_ids: '0', gpus_per_job: 1 }, /does not take args\.gpus_per_job/],
      [{ task_dir: T, gpu_ids: '0', job_gpu_ids: '0' }, /does not take args\.job_gpu_ids/],
      [{ task_dir: T, gpu_ids: '0', kernel_lane_script: '/l.js' }, /does not take args\.kernel_lane_script/],
      [{ task_dir: T, gpu_ids: '0', optimizer: 'greedy', backends: ['ck'] }, /args\.optimizer, args\.backends/],
      [{ task_dir: T, gpu_ids: '0', layer_mode: 'stages' }, /layer_mode must be author or requalify/],
    ]) {
      const m = errOf(() => M.layerModeArgs(a, KWF));
      ok(re.test(m), `refuses ${JSON.stringify(a)}`, m);
    }
    ok(/kernel_workflow dir is required/.test(errOf(() => M.layerModeArgs({ task_dir: T, gpu_ids: '0' }, ''))), 'needs the kernel_workflow dir');
    ok(errOf(() => M.layerModeArgs({ task_dir: T, gpu_ids: '0', budget: 0 }, KWF)) === ''
      && errOf(() => M.layerModeArgs({ task_dir: T, gpu_ids: '0', budget: '0' }, KWF)) === ''
      && errOf(() => M.layerModeArgs({ task_dir: T, gpu_ids: '0', optimizer: '', backends: [] }, KWF)) === '',
    'budget 0 / "0" and empty refused args are accepted');
  }

  console.log('B) drift: one region, three byte-identical copies');
  const regionOf = (file) => {
    const s = fs.readFileSync(file, 'utf8');
    const i = s.indexOf(START), j = s.indexOf(END);
    if (i < 0 || j < 0 || s.indexOf(START, i + 1) >= 0 || s.indexOf(END, j + 1) >= 0) return null;
    return s.slice(i, j + END.length);
  };
  const canon = regionOf(MOD_PATH);
  ok(!!canon && canon.includes('function layerModeArgs('), 'layer_mode_args.js has one sentinel region with layerModeArgs');
  for (const f of [path.join(KWF, 'kernel_workflow.js'), path.join(E2E_DIR, 'e2e_workflow.js')]) {
    ok(regionOf(f) === canon, `${path.relative(ROOT, f)} inlines the region byte for byte`);
  }
  ok(!/\b(require|import)\s*\(|\bprocess\.|\bDate\.now\b|\bMath\.random\b|\bnew\s+Date\b/.test(canon),
    'the region is pure (no require/import/process/Date/Math.random): legal in a workflow script');

  console.log('C) the whitelist and defaults match layer_author.js');
  {
    const la = fs.readFileSync(LAYER_AUTHOR, 'utf8');
    const read = new Set([...la.matchAll(/\bA\.([a-z_]+)\b/g)].map((m) => m[1]));
    const rq = la.match(/const RQ_PATH_ARGS = \[([^\]]*)\]/);
    (rq ? rq[1].match(/'([a-z_]+)'/g) || [] : []).forEach((x) => read.add(x.replace(/'/g, '')));
    const removed = new Set();
    const rm = la.slice(la.indexOf('const REMOVED_ARGS = {'), la.indexOf('};', la.indexOf('const REMOVED_ARGS = {')));
    for (const m of rm.matchAll(/^\s+([a-z_]+):/gm)) removed.add(m[1]);
    for (const m of rm.matchAll(/,\s*([a-z_]+):/g)) removed.add(m[1]);
    ok(rq && removed.has('model_path') && removed.has('contract_parallel'), 'layer_author.js arguments located', [...removed]);
    const expect = [...read].filter((k) => !['workflow_dir', 'mode', 'nested'].includes(k) && !removed.has(k)).sort();
    const fwd = [...M.LAYER_MODE_FORWARD].sort();
    ok(JSON.stringify(fwd) === JSON.stringify(expect), 'LAYER_MODE_FORWARD = every argument layer_author.js reads (minus workflow_dir/mode/nested)',
      { missing: expect.filter((k) => !fwd.includes(k)), stale: fwd.filter((k) => !expect.includes(k)) });
    ok(new Set(M.LAYER_MODE_FORWARD).size === M.LAYER_MODE_FORWARD.length, 'no key twice');
    ok(/const DIRECT_SPEED_REFINES = intArg\(A\.direct_speed_refines, 3, 0\);/.test(la) && M.LAYER_MODE_SPEED_DEFAULTS.direct_speed_refines === 3
      && /A\.direct_speed_target\) : 1\.0;/.test(la) && M.LAYER_MODE_SPEED_DEFAULTS.direct_speed_target === 1.0
      && /const DIRECT_SPEED_MINUTES = intArg\(A\.direct_speed_minutes, 60, 1\);/.test(la) && M.LAYER_MODE_SPEED_DEFAULTS.direct_speed_minutes === 60,
    'speed defaults = layer_author.js defaults (3 rounds, 1.0x, 60 min)', M.LAYER_MODE_SPEED_DEFAULTS);
    ok(M.LAYER_MODE_REFUSED.every((k) => !M.LAYER_MODE_FORWARD.includes(k)), 'refused args are never forwarded');
  }

  console.log('D) kernel_workflow.js mode=layer vs e2e_workflow.js mode=layer (the real scripts)');
  const LR = { status: 'delivered', validation_status: 'delivered', nested: true, eval_dir: '/ev',
    fuse: { seed_speedup: 0.81, gate: '/ev/direct/attn/gate_speed2.json', gate_warnings: ['w'] },
    optimize: { status: 'skipped', final_speedup: 0.81 }, direct: { speed: { rounds: [1, 2], start_speedup: 0.6, final_speedup: 0.81 } },
    handback: { status: 'ok', dir: '/ev/deliverables/attn/handback', required_gpu_count: 4, check: { ok: true, problems: [] } } };
  const LA_PATH = path.join(KWF, 'layer', 'layer_author.js');
  const INPUTS = [
    { task_dir: T, gpu_ids: '0+1+2+3' },
    { task_dir: T, gpu_ids: '4+5+6+7', layer_mode: 'requalify', old_kernel_src: '/o/ks', old_task_dir: '/o/t', direct_fixes: 3,
      direct_speed_refines: 2, llm_stats: 'false', prune_cache: '/pc', expected_gfx: 'gfx950', budget: 0, task: 'note' },
    { task_dir: T, gpu_ids: '0+1+2+3', start_from: 'fuse', direct_resume: 'true', direct_speed_target: 1.3, exp_root: '/x' },
  ];
  for (const [i, inp] of INPUTS.entries()) {
    const kw = await runScript(path.join(KWF, 'kernel_workflow.js'), { ...inp, mode: 'layer', workflow_dir: KWF }, LR);
    const e2 = await runScript(path.join(E2E_DIR, 'e2e_workflow.js'), { ...inp, mode: 'layer', workflow_dir: E2E_DIR }, LR);
    ok(!kw.err && !e2.err, `input ${i}: both scripts run`, [kw.err, e2.err]);
    ok(kw.t.workflow.length === 1 && e2.t.workflow.length === 1, `input ${i}: exactly one workflow() each`, [kw.t.workflow.length, e2.t.workflow.length]);
    const a = kw.t.workflow[0] || {}, b = e2.t.workflow[0] || {};
    ok(path.resolve(a.scriptPath || '') === LA_PATH && path.resolve(b.scriptPath || '') === LA_PATH,
      `input ${i}: both call layer/layer_author.js (e2e directly, not the dispatcher)`, [a.scriptPath, b.scriptPath]);
    ok(JSON.stringify(a.args) === JSON.stringify(b.args) && JSON.stringify(a.args) === JSON.stringify(M.layerModeArgs(inp, KWF)),
      `input ${i}: identical args = layerModeArgs(input)`, [a.args, b.args]);
    ok(e2.t.agents.length === 0, `input ${i}: e2e spawns no agent on the layer pass-through`, e2.t.agents);
    ok(kw.r === LR, `input ${i}: the dispatcher returns the layer_author result as is`);
  }
  {
    const e2 = await runScript(path.join(E2E_DIR, 'e2e_workflow.js'), { ...INPUTS[0], mode: ' Layer ', workflow_dir: E2E_DIR }, LR);
    const r = e2.r || {};
    ok(r.mode === 'layer' && r.status === 'delivered' && r.validation_status === 'delivered' && r.adopted === true && r.fallback === null
      && r.speedup === 0.81 && r.direct_speed.final_speedup === 0.81 && r.guard.gate === '/ev/direct/attn/gate_speed2.json'
      && r.handback.check.ok === true && r.handback.dir === '/ev/deliverables/attn/handback' && r.layer_result === LR && r.layer_mode === 'author',
    'e2e output: validation_status, speedup (+ direct.speed), guard gate record, handback dir + check, adopted', r);
    for (const [lr, what] of [[{ ...LR, status: 'direct_failed', validation_status: 'direct_failed', handback: undefined, reason: 'gate' }, 'direct_failed'],
      [{ ...LR, status: 'handback_failed', handback: { status: 'failed', check: { ok: false } } }, 'handback_failed'],
      [{ ...LR, status: 'delivered', handback: { status: 'failed' } }, 'delivered without a checked handback'], [null, 'no result']]) {
      const x = await runScript(path.join(E2E_DIR, 'e2e_workflow.js'), { ...INPUTS[0], mode: 'layer', workflow_dir: E2E_DIR }, lr);
      ok(x.r && x.r.adopted === false && x.r.fallback === 'native', `e2e: ${what} -> fallback native`, x.r && [x.r.status, x.r.adopted]);
      if (lr && lr.handback) ok(x.r.handback.required_gpu_count === null, `e2e: ${what}: no required_gpu_count -> null`, x.r.handback);
      else ok(x.r.handback === null, `e2e: ${what}: no handback -> null`, x.r && x.r.handback);
    }
    ok(r.handback.required_gpu_count === 4 && Object.keys(r.handback).join() === 'status,dir,required_gpu_count,check',
      'e2e passes handback.required_gpu_count through (from the layer result only)', r.handback);
    // the run report the nested run leaves to level 0: e2e renders it like the dispatcher (llm_stats on, a timeline)
    const TLR = { ...LR, llm_timeline: { schema: 'geak.agent_timeline/1', workflow: 'layer_author', events: [{ seq: 0 }], nested: [] } };
    const rr = await runScript(path.join(E2E_DIR, 'e2e_workflow.js'), { ...INPUTS[0], mode: 'layer', workflow_dir: E2E_DIR }, TLR);
    ok(rr.t.agents.join() === 'file_writer:persist_llm_stats' && rr.r.adopted === true, 'e2e: one run-report agent for a nested timeline', rr.t.agents);
    const kr = await runScript(path.join(KWF, 'kernel_workflow.js'), { ...INPUTS[0], mode: 'layer', workflow_dir: KWF }, TLR);
    ok(kr.t.agents.join() === 'file_writer:persist_llm_stats', 'dispatcher: the same run-report agent', kr.t.agents);
    const off = await runScript(path.join(E2E_DIR, 'e2e_workflow.js'), { ...INPUTS[0], llm_stats: 'false', mode: 'layer', workflow_dir: E2E_DIR }, TLR);
    ok(off.t.agents.length === 0, 'e2e: llm_stats=false -> no run report', off.t.agents);
    const rq = await runScript(path.join(E2E_DIR, 'e2e_workflow.js'), { ...INPUTS[1], mode: 'layer', workflow_dir: E2E_DIR },
      { ...LR, status: 'repaired', validation_status: 'repaired' });
    ok(rq.r && rq.r.adopted === true && rq.r.layer_mode === 'requalify', 'e2e: a repaired requalify with a checked handback is adopted', rq.r && rq.r.status);
  }
  // the same conflicts are refused by both, before any workflow()
  for (const extra of [{ budget: 2 }, { optimizer: 'evo' }, { backends: ['hip'] }, { gpus_per_job: 4 }, { job_gpu_ids: '0' },
    { kernel_lane_script: '/l.js' }, { task_dir: '' }, { gpu_ids: '' }, { layer_mode: 'x' }]) {
    const inp = { ...INPUTS[0], ...extra };
    const kw = await runScript(path.join(KWF, 'kernel_workflow.js'), { ...inp, mode: 'layer', workflow_dir: KWF }, LR);
    const e2 = await runScript(path.join(E2E_DIR, 'e2e_workflow.js'), { ...inp, mode: 'layer', workflow_dir: E2E_DIR }, LR);
    const m = errOf(() => M.layerModeArgs(inp, KWF));
    ok(!!m && kw.err === m && e2.err === m && !kw.t.workflow.length && !e2.t.workflow.length,
      `both refuse ${JSON.stringify(extra)} with the module's message`, [kw.err, e2.err]);
  }
  {
    // e2e: mode=layer takes no model_path / kernel_path; other paths unchanged
    for (const extra of [{ kernel_path: '/k' }, { model_path: '/m', expected_gfx: 'gfx950', expected_target: 'unknown' }]) {
      const e2 = await runScript(path.join(E2E_DIR, 'e2e_workflow.js'), { ...INPUTS[0], ...extra, mode: 'layer', workflow_dir: E2E_DIR }, LR);
      ok(/mode=layer takes a frozen layer task/.test(e2.err) && !e2.t.workflow.length, `e2e mode=layer refuses ${Object.keys(extra)[0]}`, e2.err);
    }
    const none = await runScript(path.join(E2E_DIR, 'e2e_workflow.js'), { workflow_dir: E2E_DIR, task_dir: T, gpu_ids: '0' }, LR);
    ok(/Provide args\.model_path .* OR args\.mode=layer \+ args\.task_dir/.test(none.err), 'e2e without a mode / path still throws, naming mode=layer', none.err);
    for (const mode of [undefined, 'whatever']) {
      const a = { workflow_dir: E2E_DIR, kernel_path: '/k', gpu_ids: '0' };
      if (mode) a.mode = mode;
      const kp = await runScript(path.join(E2E_DIR, 'e2e_workflow.js'), a, { eval_dir: '/e', final_geomean: 1.2, validation_status: 'accepted' });
      ok(!kp.err && kp.t.workflow.length === 1 && kp.t.workflow[0].scriptPath === `${KWF}/kernel_lane.js` && kp.r.mode === 'single_kernel',
        `e2e kernel_path pass-through unchanged (mode=${mode}) -> kernel_lane.js`, [kp.err, kp.t.workflow.map((c) => c.scriptPath)]);
    }
  }

  console.log(failures ? `\n${failures} FAILURE(S)` : '\nALL PASS');
  process.exit(failures ? 1 : 0);
})();
