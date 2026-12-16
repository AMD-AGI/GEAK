#!/usr/bin/env node
// Regression guard for the kernel_workflow.js DISPATCHER (no GPU, no agent, no network).
//
// Three invariants under test, all exercised against the REAL kernel_workflow.js source:
//   A-D) mode dispatch — args.mode routes to the single-language worker (optimize|author) or to the
//        multi-language bake-off (bakeoff); it normalizes case/whitespace, defaults to optimize, throws
//        on anything else (never silently downgrades), and forwards every arg to the worker untouched.
//   E-J) bake-off LANE ROUTING — the live language optimizes its existing impl, other languages follow
//        Discover's author_plan.route (rewrite -> optimize, author -> author), explicit args.backends
//        overrides auto-discovery, and the winner is picked by speedup on the one frozen baseline.
//   L-N) bake-off IDENTITY — expected/detected identity reaches every lane, gfx1201 (L) and gfx115x
//        (N) isolate CDNA knowledge, and an unvalidated ISA (gfx1200) is refused before Discover.
//
// The Workflow runtime globals (args/phase/log/workflow/agent/parallel/pipeline/budget) are stubbed, so
// this runs in milliseconds and spawns nothing. The runtime wraps a workflow script body in an async
// function — that is why top-level `return` is legal in the script and why we rebuild it the same way.
//
// Run:  node kernel_workflow/scripts/test_mode_dispatch.js
'use strict';
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..', '..'); // .../GEAK
const WF_DIR = path.join(ROOT, 'kernel_workflow');
const DISPATCHER = path.join(WF_DIR, 'kernel_workflow.js');
const BODY = fs.readFileSync(DISPATCHER, 'utf8').replace(/^export const meta/m, 'const meta');

let failures = 0;
const ok = (cond, msg, detail) => {
  if (!cond) { console.error('  FAIL:', msg, detail ? '->  ' + detail : ''); failures++; }
  else console.log('  ok:', msg);
};

// Rebuild the script body with stubbed runtime globals. `stubs.agent` decides what each phase's agent
// returns; `stubs.lane` maps a lane's target_language to its final_speedup.
function build(argsObj, stubs) {
  const s = stubs || {};
  const trace = { phases: [], logs: [], lanes: [], workflowCalls: [], agentLabels: [], prompts: [] };
  const g = {
    args: argsObj,
    phase: (t) => trace.phases.push(t),
    log: (m) => trace.logs.push(m),
    workflow: async (ref, a) => {
      trace.workflowCalls.push({ scriptPath: ref.scriptPath, args: a });
      trace.lanes.push({ lang: a.target_language, mode: a.mode, gpus: a.gpu_ids });
      const sp = s.lane && s.lane[a.target_language] !== undefined ? s.lane[a.target_language] : 1.0;
      return { validation_status: 'accepted', final_speedup: sp };
    },
    agent: async (p, o) => {
      const label = (o && o.label) || '';
      trace.agentLabels.push(label);
      trace.prompts.push({ label, prompt: p });
      return s.agent ? s.agent(label) : null;
    },
    parallel: async (thunks) => Promise.all(thunks.map((t) => t().catch(() => null))),
    pipeline: async (items, ...stages) => Promise.all(items.map(async (it, i) => {
      let v = it;
      for (const st of stages) v = await st(v, it, i);
      return v;
    })),
    budget: { total: null, spent: () => 0, remaining: () => Infinity },
  };
  const fn = new Function(...Object.keys(g), `return (async () => { ${BODY} })();`);
  return { run: () => fn(...Object.values(g)), trace };
}

const BASE = {
  kernel_path: '/tmp/k', workflow_dir: WF_DIR,
  expected_gfx: 'gfx950', expected_target: 'unknown',
};

// Freeze that reports a failed smoke: enough to prove bake-off was ENTERED (phase 'Freeze' ran) without
// paying for Discover/Bakeoff/Report. Used by the routing table below.
const freezeFails = (label) =>
  label.startsWith('oracle_freezer') ? { op_kind: 'gemm', task_dir: '/tmp/o', smoke: 'fail' } : null;

// A healthy freeze + a Discover result, parameterized by live backend and author_plan.
const healthy = (liveBackend, authorPlan, identity = {
  device_gfx: 'gfx950', device_target: 'unknown',
  device_name: 'AMD Instinct MI355X', physical_cu_count: 256,
}) => (label) => {
  if (label.startsWith('oracle_freezer')) return {
    op_kind: 'gemm', task_dir: '/tmp/oracle', smoke: 'pass', baseline_frozen: true,
    eval_dir: '/tmp/eval', live_backend: liveBackend, candidate_backends: [],
    ...identity,
  };
  if (label.startsWith('op_benchmarker')) return {
    gate: 'pass', isolated_speedup: 1.0, best_known_ms: 1.0, baseline_ms: 1.0,
    tuned_speedup: 0, author_plan: authorPlan,
  };
  if (label.startsWith('bakeoff:report')) return { report_path: '/tmp/eval/bakeoff_report.md' };
  return null;
};

const lanesOf = (trace) => trace.lanes.map((l) => `${l.lang}:${l.mode}`).sort().join(', ');

(async () => {
  // -------------------------------------------------------------------------
  console.log('\n# A. mode -> route (worker pass-through vs bake-off)');
  const ROUTES = [
    ['mode absent (default)', undefined, 'lane'],
    ['mode=optimize', 'optimize', 'lane'],
    ['mode=author', 'author', 'lane'],
    ['mode=bakeoff', 'bakeoff', 'bakeoff'],
    ['mode="  BaKeOff  " (trim + lowercase)', '  BaKeOff  ', 'bakeoff'],
    ['mode="OPTIMIZE" (uppercase)', 'OPTIMIZE', 'lane'],
    ['mode="" (empty string)', '', 'lane'],
    ['mode=null', null, 'lane'],
  ];
  for (const [label, mode, expect] of ROUTES) {
    const a = { ...BASE };
    if (mode !== undefined) a.mode = mode;
    const { run, trace } = build(a, { agent: freezeFails });
    let err = null;
    try { await run(); } catch (e) { err = e; }
    const toLane = trace.workflowCalls.some((c) => String(c.scriptPath).endsWith('kernel_lane.js'));
    const got = err ? `throw(${err.message})` : (toLane ? 'lane' : (trace.phases.includes('Freeze') ? 'bakeoff' : 'none'));
    ok(got === expect, `${label} -> ${expect}`, got);
  }

  // -------------------------------------------------------------------------
  console.log('\n# B. an unknown mode must THROW (never silently downgrade)');
  // 'auto' is listed deliberately: the multi-language fan-out is spelled `bakeoff` and ONLY `bakeoff`.
  // There is no `auto` alias and no auto-detection of intent — this assertion keeps it that way.
  for (const bad of ['auto', 'bake-off', 'bakoff', 'tune', 'BAKEOFF2']) {
    const { run } = build({ ...BASE, mode: bad }, { agent: freezeFails });
    let msg = null;
    try { await run(); } catch (e) { msg = e.message; }
    ok(!!msg && /unknown mode/.test(msg), `mode='${bad}' throws`, msg || 'no throw');
  }

  // -------------------------------------------------------------------------
  console.log('\n# C. pass-through forwards every arg to the worker unchanged');
  {
    const a = { ...BASE, mode: 'author', target_language: 'triton', budget: 3,
                gpu_ids: '2,3', task: 'make it fast', backends: ['hip', 'ck'] };
    const { run, trace } = build(a, {});
    await run();
    const c = trace.workflowCalls[0];
    ok(trace.workflowCalls.length === 1, 'exactly one workflow() call', `n=${trace.workflowCalls.length}`);
    ok(String(c.scriptPath).endsWith(path.sep + 'kernel_lane.js'), 'scriptPath = kernel_lane.js', c.scriptPath);
    for (const k of ['mode', 'target_language', 'budget', 'gpu_ids', 'task', 'kernel_path']) {
      ok(JSON.stringify(c.args[k]) === JSON.stringify(a[k]), `forwards ${k}`, JSON.stringify(c.args[k]));
    }
    ok(trace.agentLabels.length === 0, 'no agent spawned on pass-through', `n=${trace.agentLabels.length}`);
  }

  // -------------------------------------------------------------------------
  console.log('\n# D. required args');
  {
    let m1 = null, m2 = null, m3 = null;
    try { await build({ workflow_dir: WF_DIR }, {}).run(); } catch (e) { m1 = e.message; }
    try { await build({ kernel_path: '/tmp/k' }, {}).run(); } catch (e) { m2 = e.message; }
    try {
      await build(
        { kernel_path: '/tmp/k', workflow_dir: WF_DIR, mode: 'bakeoff' },
        { agent: healthy('hip', [], {}) },
      ).run();
    } catch (e) { m3 = e.message; }
    ok(/kernel_path is required/.test(m1 || ''), 'missing kernel_path throws', m1);
    ok(/workflow_dir is required/.test(m2 || ''), 'missing workflow_dir throws', m2);
    ok(/did not return structured device_gfx and device_target/.test(m3 || ''),
      'bakeoff refuses to Discover when Freeze cannot establish identity', m3);
  }

  // -------------------------------------------------------------------------
  console.log('\n# E. auto-discovery: live language optimizes, others follow author_plan.route');
  {
    const { run, trace } = build({ ...BASE, mode: 'bakeoff', gpu_ids: '0,1,2,3' }, {
      agent: healthy('triton', [{ language: 'hip', route: 'author' },
                                { language: 'ck', route: 'rewrite' },
                                { language: 'flydsl', route: 'author' }]),
    });
    await run();
    ok(trace.lanes.length === 4, 'opens 4 lanes', lanesOf(trace));
    ok(trace.lanes.some((l) => l.lang === 'triton' && l.mode === 'optimize'), 'live triton -> optimize', lanesOf(trace));
    ok(trace.lanes.some((l) => l.lang === 'hip' && l.mode === 'author'), 'route=author -> hip:author', lanesOf(trace));
    ok(trace.lanes.some((l) => l.lang === 'ck' && l.mode === 'optimize'), 'route=rewrite -> ck:optimize', lanesOf(trace));
    ok(trace.lanes.some((l) => l.lang === 'flydsl' && l.mode === 'author'), 'flydsl:author', lanesOf(trace));
  }

  // -------------------------------------------------------------------------
  console.log('\n# F. explicit args.backends ADD rewrites but can NEVER drop the incumbent language');
  {
    // input is triton; user asks ONLY for hip+ck rewrites. The incumbent triton:optimize lane MUST still
    // run — a bake-off must always be able to win by simply optimizing what we already have, not only by
    // rewriting into another language. args.backends is additive over the incumbent, not a replacement.
    const { run, trace } = build({ ...BASE, mode: 'bakeoff', backends: ['hip', 'ck'] }, {
      agent: healthy('triton', [{ language: 'ck', route: 'author' }]),
    });
    await run();
    ok(trace.lanes.some((l) => l.lang === 'triton' && l.mode === 'optimize'),
      'incumbent triton:optimize force-included even though backends omitted it', lanesOf(trace));
    ok(lanesOf(trace) === 'ck:author, hip:author, triton:optimize',
      'lanes = incumbent optimize + the 2 requested rewrites', lanesOf(trace));
  }
  {
    // when the incumbent IS listed in backends it collapses to a single optimize lane (no duplicate).
    const { run, trace } = build({ ...BASE, mode: 'bakeoff', backends: ['hip', 'triton'] }, {
      agent: healthy('triton', [{ language: 'ck', route: 'author' }]), // ck planned but not requested
    });
    await run();
    ok(trace.lanes.length === 2, 'listed incumbent does not duplicate (hip + triton only)', lanesOf(trace));
    ok(trace.lanes.some((l) => l.lang === 'triton' && l.mode === 'optimize'), 'triton stays optimize (= live)', lanesOf(trace));
  }

  // -------------------------------------------------------------------------
  console.log('\n# G. explicit backend NOT in author_plan falls back to author (documented behavior)');
  {
    const { run, trace } = build({ ...BASE, mode: 'bakeoff', backends: ['hip'] }, {
      agent: healthy('triton', [{ language: 'hip', route: 'rewrite' }]),
    });
    await run();
    ok(trace.lanes.some((l) => l.lang === 'hip' && l.mode === 'optimize'),
      'hip honors route=rewrite -> optimize', lanesOf(trace));
  }
  {
    const { run, trace } = build({ ...BASE, mode: 'bakeoff', backends: ['hip'] }, {
      agent: healthy('triton', []), // Discover never mentioned hip
    });
    await run();
    // kernel_workflow.js: `planByLang[lang] || 'author'` — an explicitly requested backend that Discover
    // did not plan gets AUTHORED even if an editable impl exists on the box. Leave backends empty to let
    // Discover decide the route.
    ok(trace.lanes.some((l) => l.lang === 'hip' && l.mode === 'author'),
      'hip absent from plan -> author fallback', lanesOf(trace));
  }

  // -------------------------------------------------------------------------
  console.log('\n# H. backends accepts a comma string and normalizes case/whitespace');
  {
    const { run, trace } = build({ ...BASE, mode: 'bakeoff', backends: ' HIP , Triton ,ck ' }, {
      agent: healthy('triton', []),
    });
    await run();
    ok(lanesOf(trace) === 'ck:author, hip:author, triton:optimize', 'parsed to 3 lowercase lanes', lanesOf(trace));
  }

  // -------------------------------------------------------------------------
  console.log('\n# I. no viable lane -> clean abort, nothing spawned');
  {
    const { run, trace } = build({ ...BASE, mode: 'bakeoff' }, { agent: healthy('', []) });
    const r = await run();
    ok(r && r.validation_status === 'no_lanes', 'validation_status=no_lanes', JSON.stringify(r));
    ok(trace.lanes.length === 0, 'no lane opened', `n=${trace.lanes.length}`);
  }

  // -------------------------------------------------------------------------
  console.log('\n# J. winner is the fastest lane on the one frozen baseline');
  {
    const { run } = build({ ...BASE, mode: 'bakeoff', gpu_ids: '0,1,2' }, {
      agent: healthy('triton', [{ language: 'hip', route: 'author' }, { language: 'ck', route: 'author' }]),
      lane: { triton: 1.10, hip: 1.85, ck: 1.42 },
    });
    const r = await run();
    const w = r && r.winner;
    ok(w && w.lang === 'hip' && Math.abs(w.speedup - 1.85) < 1e-9, 'winner = hip @1.85x', JSON.stringify(w));
    ok(w && w.mode === 'author', 'winner.mode = author', JSON.stringify(w));
  }

  // -------------------------------------------------------------------------
  console.log('\n# K. no candidate beats the frozen baseline (all <= 1.0x) -> winner:null / no_winner');
  {
    // Every lane is slower-than-or-equal-to the frozen baseline. A lane that merely "did not fail" must
    // NOT win by default — the winner filter is `speedup > 1.0`, mirroring the env-tune guard. This is the
    // wvSplitK case: the only non-failed lane came in at ~0.17x and the original HIP kernel is kept.
    const { run } = build({ ...BASE, mode: 'bakeoff', gpu_ids: '0,1,2' }, {
      agent: healthy('triton', [{ language: 'hip', route: 'author' }, { language: 'ck', route: 'author' }]),
      lane: { triton: 0.17, hip: 1.0, ck: 0.93 },
    });
    const r = await run();
    ok(r && r.winner == null, 'winner is null when no candidate > 1.0x', JSON.stringify(r && r.winner));
    ok(r && r.validation_status === 'no_winner', 'validation_status=no_winner', r && r.validation_status);
    ok(Array.isArray(r && r.candidates) && r.candidates.length === 3,
      'all 3 candidates still reported for transparency', JSON.stringify(r && (r.candidates || []).length));
  }

  console.log('\n# L. bakeoff forwards expected identity and fail-closes R9700 knowledge before Discover');
  {
    const { run, trace } = build({
      ...BASE, mode: 'bakeoff', expected_gfx: 'gfx1201', expected_target: 'r9700',
      backends: ['hip'], gpu_ids: '0', use_expert_skills: 'true',
    }, { agent: healthy('hip', [], {
      device_gfx: 'gfx1201', device_target: 'r9700',
      device_name: 'AMD Radeon AI PRO R9700', physical_cu_count: 64,
    }) });
    await run();
    const lane = trace.workflowCalls[0];
    ok(lane && lane.args.expected_gfx === 'gfx1201', 'lane expected_gfx', JSON.stringify(lane && lane.args));
    ok(lane && lane.args.expected_target === 'r9700', 'lane expected_target');
    ok(lane && lane.args.expected_physical_cu_count === 64, 'lane physical CU count');
    ok(lane && lane.args.warm_start === 'off', 'R9700 bakeoff warm_start=off', lane && lane.args.warm_start);
    ok(lane && lane.args.perf_knowledge_dir === '', 'R9700 bakeoff empty perf_knowledge_dir',
      lane && lane.args.perf_knowledge_dir);
    ok(lane && lane.args.use_expert_skills === 'false', 'R9700 bakeoff expert skills off',
      lane && lane.args.use_expert_skills);
  }
  {
    const { run, trace } = build({
      ...BASE, mode: 'bakeoff', expected_gfx: 'gfx1201', expected_target: 'unknown',
      backends: ['hip'], gpu_ids: '0', use_expert_skills: 'true',
    }, { agent: healthy('hip', [], {
      device_gfx: 'gfx1201', device_target: 'unknown',
      device_name: 'Another gfx1201 Product', physical_cu_count: 64,
    }) });
    await run();
    const lane = trace.workflowCalls[0];
    ok(lane && lane.args.expected_target === 'unknown',
      'unknown gfx1201 product is forwarded without R9700 synthesis');
    ok(lane && lane.args.warm_start === 'off',
      'unknown gfx1201 still isolates from CDNA warm-start');
    ok(lane && lane.args.perf_knowledge_dir === '',
      'unknown gfx1201 still isolates from CDNA performance knowledge');
  }
  {
    const { run, trace } = build({
      ...BASE, mode: 'bakeoff', expected_gfx: 'gfx1201', expected_target: 'r9600d',
      backends: ['hip'], gpu_ids: '0', use_expert_skills: 'true',
    }, { agent: healthy('hip', [], {
      device_gfx: 'gfx1201', device_target: 'r9600d',
      device_name: 'AMD Radeon AI PRO R9600D', physical_cu_count: 48,
    }) });
    await run();
    const lane = trace.workflowCalls[0];
    ok(lane && lane.args.expected_target === 'r9600d',
      'R9600D is forwarded as its own product');
    ok(lane && lane.args.warm_start === 'off',
      'R9600D isolates from CDNA warm-start');
    ok(lane && lane.args.perf_knowledge_dir === '',
      'R9600D isolates from CDNA performance knowledge');
  }
  {
    const { run, trace } = build({
      ...BASE, mode: 'bakeoff', expected_gfx: 'gfx950', expected_target: 'r9600d',
    }, { agent: healthy('hip', []) });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(/expected_target=r9600d requires expected_gfx=gfx1201/.test(msg),
      'R9600D on a non-gfx1201 ISA is rejected', msg || 'no throw');
    ok(trace.agentLabels.length === 0, 'rejected R9600D spawns no agent',
      JSON.stringify(trace.agentLabels));
  }
  {
    const { run } = build({
      ...BASE, mode: 'bakeoff', expected_gfx: 'gfx1201', expected_target: 'r9600d',
      backends: ['hip'], gpu_ids: '0',
    }, { agent: healthy('hip', [], {
      device_gfx: 'gfx1201', device_target: 'unknown',
      device_name: 'Another gfx1201 Product', physical_cu_count: 64,
    }) });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(/GPU product mismatch: expected r9600d, detected unknown/.test(msg),
      'expected R9600D vs detected unknown product is rejected', msg || 'no throw');
  }
  {
    const { run, trace } = build({
      kernel_path: '/tmp/k', workflow_dir: WF_DIR, mode: 'bakeoff',
      backends: ['hip'], gpu_ids: '0', use_expert_skills: 'true',
    }, { agent: healthy('hip', [], {
      device_gfx: 'gfx1201', device_target: 'r9700',
      device_name: 'AMD Radeon AI PRO R9700', physical_cu_count: 64,
    }) });
    await run();
    const lane = trace.workflowCalls[0];
    ok(lane && lane.args.expected_gfx === 'gfx1201',
      'auto-detected bakeoff forwards the detected ISA');
    ok(lane && lane.args.expected_target === 'r9700',
      'auto-detected bakeoff forwards exact structured product identity');
    ok(lane && lane.args.use_expert_skills === 'false',
      'auto-detected gfx1201 isolates before Discover and lane dispatch');
    const discover = trace.prompts.find((e) => e.label === 'op_benchmarker:discover');
    ok(discover && discover.prompt.includes('R9700 / gfx1201 ISOLATION:'), 'Discover names the gfx1201 isolation');
  }

  console.log('\n# M. an unvalidated ISA (gfx1200) is rejected before Discover');
  {
    const { run, trace } = build({
      kernel_path: '/tmp/k', workflow_dir: WF_DIR, mode: 'bakeoff',
      backends: ['hip'], gpu_ids: '0',
    }, { agent: healthy('hip', [], {
      device_gfx: 'gfx1200', device_target: 'unknown',
      device_name: 'AMD Radeon Graphics', physical_cu_count: 56,
    }) });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(/gfx1200/.test(msg), 'Freeze-detected gfx1200 throws', msg || 'no throw');
    ok(!trace.phases.includes('Discover'), 'detected gfx1200 never reaches Discover',
      JSON.stringify(trace.phases));
    ok(!trace.agentLabels.some((l) => l.startsWith('op_benchmarker')),
      'no op_benchmarker agent spawned', JSON.stringify(trace.agentLabels));
    ok(trace.lanes.length === 0, 'no lane opened', lanesOf(trace));
  }
  {
    const { run, trace } = build({
      ...BASE, mode: 'bakeoff', expected_gfx: 'gfx1200', expected_target: 'unknown',
    }, { agent: healthy('hip', []) });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(/gfx1200 is not supported/.test(msg), 'expected gfx1200 throws', msg || 'no throw');
    ok(trace.agentLabels.length === 0, 'expected gfx1200 spawns no agent, not even Freeze',
      JSON.stringify(trace.agentLabels));
  }

  console.log('\n# N. gfx115x: detection alone isolates; a winning card is filed under the detected ISA');
  for (const [gfx, cu, label] of [
    ['gfx1151', 40, 'RDNA 3.5 / gfx1151'], ['gfx1150', 16, 'RDNA 3.5 / gfx1150'],
    ['gfx1201', 64, 'R9700 / gfx1201'], ['gfx950', 256, null],
  ]) {
    const { run, trace } = build({
      kernel_path: '/tmp/k', workflow_dir: WF_DIR, mode: 'bakeoff',
      backends: ['hip'], gpu_ids: '0', use_expert_skills: 'true',
    }, { agent: healthy('hip', [], {
      device_gfx: gfx, device_target: 'unknown', device_name: '', physical_cu_count: cu,
    }), lane: { hip: 1.5 } });
    await run();
    const a = (trace.workflowCalls[0] || {}).args || {};
    const prompt = (l) => (trace.prompts.find((e) => e.label === l) || {}).prompt || '';
    const iso = label !== null;
    ok(iso ? prompt('op_benchmarker:discover').includes(`${label} ISOLATION:`)
      : !prompt('op_benchmarker:discover').includes('ISOLATION'), `${gfx}: Discover isolation ${iso}`);
    const off = [a.perf_knowledge_dir === '', a.warm_start === 'off', a.use_expert_skills === 'false'];
    ok(off.every((x) => x === iso), `${gfx}: lane CDNA inputs ${iso ? 'off' : 'on'}`, JSON.stringify(a));
    const card = prompt('update_experience');
    ok(card.includes(`- CURATION_ISOLATE: ${iso}`) &&
      card.includes(`- REQUIRED_PLATFORMS: ${iso ? `["${gfx}"]` : '[]'}`), `${gfx}: card platform`);
  }
  {
    // A DECLARED gfx1151 is isolated before Freeze, so the expert-skills dir is never derived.
    const { run, trace } = build({
      kernel_path: '/tmp/k', workflow_dir: WF_DIR, mode: 'bakeoff', expected_gfx: 'gfx1151',
      expected_target: 'unknown', backends: ['hip'], gpu_ids: '0', use_expert_skills: 'true',
    }, { agent: healthy('hip', [], {
      device_gfx: 'gfx1151', device_target: 'unknown', device_name: '', physical_cu_count: 40,
    }) });
    await run();
    const a = (trace.workflowCalls[0] || {}).args || {};
    ok(a.expert_skills_dir === '', 'declared gfx1151 derives no expert_skills_dir', a.expert_skills_dir);
  }

  // -------------------------------------------------------------------------
  console.log('\n# Z. mode=layer: ONE nested layer/layer_author.js (nested=true, direct, no Optimize)');
  {
    const LMA = require(path.join(WF_DIR, 'layer', 'layer_mode_args.js'));
    const LBASE = { workflow_dir: WF_DIR, mode: 'layer', task_dir: '/ev/layers/dsv4_attn_task', gpu_ids: '0+1+2+3' };
    // a build() whose workflow() returns a layer_author-shaped result
    const buildL = (a, lr) => {
      const t = build(a, {}).trace;
      return { trace: t, run: () => {
        const fnBody = BODY;
        const g = {
          args: a, phase: (x) => t.phases.push(x), log: (m) => t.logs.push(m),
          workflow: async (ref, wa) => { t.workflowCalls.push({ scriptPath: ref.scriptPath, args: wa }); return lr; },
          agent: async (pr, o) => { const label = (o && o.label) || ''; t.agentLabels.push(label); t.prompts.push({ label, prompt: pr }); return { written: true, ok: true }; },
          parallel: async (th) => Promise.all(th.map((x) => x().catch(() => null))),
          pipeline: async (items) => items,
          budget: { total: null, spent: () => 0, remaining: () => Infinity },
        };
        return new Function(...Object.keys(g), `return (async () => { ${fnBody} })();`)(...Object.values(g));
      } };
    };
    const LR = { status: 'delivered', validation_status: 'delivered', nested: true, eval_dir: '/ev',
      llm_timeline: { schema: 'geak.agent_timeline/1', workflow: 'layer_author', events: [{ seq: 0 }], nested: [] } };
    {
      const { run, trace } = buildL({ ...LBASE }, LR);
      const r = await run();
      const c = trace.workflowCalls;
      ok(c.length === 1, 'mode=layer: exactly one workflow() call', c.length);
      ok(c[0] && c[0].scriptPath === `${WF_DIR}/layer/layer_author.js`, 'mode=layer: scriptPath = layer/layer_author.js', c[0] && c[0].scriptPath);
      const la = (c[0] || {}).args || {};
      ok(la.nested === true && la.mode === 'author' && la.route === 'direct' && la.direct_fallback === 'none' && la.budget === 0
        && la.workflow_dir === WF_DIR && la.task_dir === LBASE.task_dir && la.gpu_ids === '0+1+2+3',
        'mode=layer: nested, layer_mode author -> mode author, direct, no fallback, budget 0, workflow_dir, task_dir, gpu_ids', JSON.stringify(la));
      ok(la.direct_speed_refines === 3 && la.direct_speed_target === 1.0 && la.direct_speed_minutes === 60,
        'mode=layer: the direct speed refines at their defaults (3 rounds below 1.0x, 60 min)', JSON.stringify(la));
      ok(!('layer_mode' in la) && !('kernel_path' in la), 'mode=layer: no dispatcher-only arg reaches layer_author', Object.keys(la).join(','));
      ok(r === LR, 'mode=layer: returns the layer_author result as is (nested: true)', JSON.stringify(r));
      ok(trace.phases.join() === 'Layer', 'mode=layer: phase Layer only (no Freeze / Discover / Bakeoff)', trace.phases.join());
      ok(trace.agentLabels.join() === 'file_writer:persist_llm_stats', 'mode=layer: the dispatcher renders the run report from llm_timeline', trace.agentLabels.join());
      const rp = (trace.prompts[0] || {}).prompt || '';
      ok(rp.includes('/ev/reports/trace/agent_timeline.json') && rp.includes('geak_report.py" --eval-dir "/ev"') && rp.includes('"workflow":"layer_author"'),
        'mode=layer: run report = the pass-through writer on the layer eval dir', rp.slice(0, 200));
      ok(JSON.stringify(la) === JSON.stringify(LMA.layerModeArgs(LBASE, WF_DIR)), 'mode=layer: forwards exactly layerModeArgs(args)');
    }
    {
      // kernel_path not required; MODE normalized; layer_mode=requalify -> layer_author mode=requalify; speed knobs pass through
      const a = { ...LBASE, mode: '  LAYER ', layer_mode: 'Requalify', old_kernel_src: '/old/ks', old_task_dir: '/old/t',
        direct_speed_refines: 1, direct_speed_target: 1.2, direct_fixes: 1, llm_stats: 'false', expected_gfx: 'gfx950',
        expected_target: 'unknown', gpu_mode: 'pin', task: 'free text' };
      const { run, trace } = buildL(a, { status: 'requalified', nested: true });
      await run();
      const la = (trace.workflowCalls[0] || {}).args || {};
      ok(la.mode === 'requalify' && la.old_kernel_src === '/old/ks' && la.old_task_dir === '/old/t', 'layer_mode=Requalify -> mode=requalify (+ old_* args)', JSON.stringify(la));
      ok(la.direct_speed_refines === 1 && la.direct_speed_target === 1.2 && la.direct_speed_minutes === 60 && la.direct_fixes === 1
        && la.llm_stats === 'false' && la.expected_gfx === 'gfx950' && la.task === 'free text',
        'layer_author arguments pass through; unset speed knobs get their defaults', JSON.stringify(la));
      ok(!('expected_target' in la) && !('gpu_mode' in la), 'dispatcher-only args (expected_target, gpu_mode) are not forwarded', JSON.stringify(la));
      ok(trace.agentLabels.length === 0, 'llm_stats=false: no run report agent');
    }
    {
      // no run report without a timeline (e.g. load_failed), and a kernel_path is ignored (logged)
      const { run, trace } = buildL({ ...LBASE, kernel_path: '/tmp/k' }, { status: 'load_failed', nested: true, eval_dir: '/ev' });
      const r = await run();
      ok(r.status === 'load_failed' && trace.agentLabels.length === 0, 'mode=layer: no llm_timeline -> no run report', trace.agentLabels.join());
      ok(trace.logs.some((m) => /mode=layer: .*\(kernel_path unused\)/.test(m)), 'mode=layer: a kernel_path is logged as unused');
      ok(!('kernel_path' in trace.workflowCalls[0].args), 'mode=layer: kernel_path is not forwarded');
    }
    // conflicts and required args: refused before any workflow() call
    for (const [extra, re] of [
      [{ optimizer: 'evo' }, /does not take args\.optimizer/],
      [{ optimizer: 'greedy' }, /does not take args\.optimizer/],
      [{ backends: ['hip'] }, /does not take args\.backends/],
      [{ gpus_per_job: 4 }, /does not take args\.gpus_per_job/],
      [{ gpus_per_job: '1' }, /does not take args\.gpus_per_job/],
      [{ job_gpu_ids: '0,1' }, /does not take args\.job_gpu_ids/],
      [{ kernel_lane_script: '/x/lane.js' }, /does not take args\.kernel_lane_script/],
      [{ budget: 3 }, /runs no Optimize/],
      [{ budget: '6' }, /runs no Optimize/],
      [{ task_dir: '' }, /needs args\.task_dir/],
      [{ task_dir: undefined }, /needs args\.task_dir/],
      [{ gpu_ids: '' }, /needs args\.gpu_ids/],
      [{ gpu_ids: undefined }, /needs args\.gpu_ids/],
      [{ layer_mode: 'optimize' }, /layer_mode must be author or requalify/],
    ]) {
      const a = { ...LBASE, ...extra };
      for (const k of Object.keys(extra)) if (extra[k] === undefined) delete a[k];
      const { run, trace } = buildL(a, LR);
      let m = null;
      try { await run(); } catch (e) { m = e.message; }
      ok(!!m && re.test(m) && trace.workflowCalls.length === 0, `mode=layer refuses ${JSON.stringify(extra)}`, m);
    }
    for (const extra of [{ budget: 0 }, { budget: '0' }, { backends: [] }, { optimizer: '' }]) {
      const { run, trace } = buildL({ ...LBASE, ...extra }, LR);
      let m = null;
      try { await run(); } catch (e) { m = e.message; }
      ok(!m && trace.workflowCalls.length === 1 && trace.workflowCalls[0].args.budget === 0, `mode=layer accepts ${JSON.stringify(extra)}`, m);
    }
    {
      // route / direct_fallback / stage_ids are forwarded as given: layer_author (nested) refuses them itself
      const { run, trace } = buildL({ ...LBASE, route: 'stages', direct_fallback: 'stages', stage_ids: 'a' }, LR);
      await run();
      const la = trace.workflowCalls[0].args;
      ok(la.route === 'stages' && la.direct_fallback === 'stages' && la.stage_ids === 'a' && la.nested === true,
        'mode=layer forwards route / direct_fallback / stage_ids as given (the nested layer_author refuses them)', JSON.stringify(la));
    }
    {
      // the other modes still need kernel_path; the unknown-mode message names layer
      let m = null;
      try { await build({ workflow_dir: WF_DIR, mode: 'author' }, {}).run(); } catch (e) { m = e.message; }
      ok(/kernel_path is required/.test(m || ''), 'mode=author still needs kernel_path', m);
      m = null;
      try { await build({ ...BASE, mode: 'layers' }, {}).run(); } catch (e) { m = e.message; }
      ok(/unknown mode='layers'\. Use optimize \| author \| bakeoff \| layer\./.test(m || ''), 'unknown mode lists layer', m);
    }
    {
      // the dispatcher meta names mode=layer and its Layer phase
      const src = fs.readFileSync(DISPATCHER, 'utf8');
      ok(/mode=layer/.test(src.slice(0, src.indexOf('phases:'))) && /title: 'Layer'/.test(src), 'meta: description / whenToUse name mode=layer; a Layer phase');
    }
  }

  console.log(failures === 0
    ? '\nPASS: mode dispatch + bake-off lane routing behave as specified.'
    : `\nFAILED: ${failures} assertion(s).`);
  process.exit(failures === 0 ? 0 : 1);
})();
