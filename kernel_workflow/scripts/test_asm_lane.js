#!/usr/bin/env node
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Regression guard for the ASM / binary lane (kernel_workflow/docs/asm_binary_lane_design.md §3.1, §4.1).
// No GPU, no model: the whole kernel_lane.js body runs with stubbed runtime globals.
//
//   A) target_language other than asm|binary: every prompt and the return value are byte-identical to the
//      lane before the ASM change (git ref GEAK_ASM_BASELINE_REF, default `git merge-base HEAD main`).
//   B) patch stall (noImprove >= asm_patch_stall) escalates once to rebuild, with ASM_ROUTE=auto after.
//   C) a TechLead stop in the patch route escalates instead of ending the run; a stop in auto ends it.
//   D) asm_rebuild_capable=false never escalates.
//   G) the IR change (kernel_workflow/docs/ir_lane_design.md §4.1) leaves asm|binary and every other language
//      byte-identical to the last kernel_lane.js without it (GEAK_IR_BASELINE_REF overrides).
//   H) target_language=ir gets the roles/ir overlays, no ASM_ROUTE, no escalation, and returns ir_lang.
//
// Run:  node kernel_workflow/scripts/test_asm_lane.js
'use strict';
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const wfDir = path.resolve(__dirname, '..');
const geakRoot = path.resolve(wfDir, '..');
const strip = (s) => s.replace(/^export const meta/m, 'const meta');
const current = strip(fs.readFileSync(path.join(wfDir, 'kernel_lane.js'), 'utf8'));

let failures = 0;
const ok = (cond, msg, detail) => {
  if (!cond) { console.error('  FAIL:', msg, detail ? `-> ${detail}` : ''); failures++; } else console.log('  ok:', msg);
};

function preIrSource() {
  const git = (...a) => execFileSync('git', a, { cwd: geakRoot, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
  try {
    const refs = process.env.GEAK_IR_BASELINE_REF ? [process.env.GEAK_IR_BASELINE_REF]
      : git('log', '--format=%H', '--', 'kernel_workflow/kernel_lane.js').split('\n');
    for (const ref of refs) {
      const src = strip(git('show', `${ref}:kernel_workflow/kernel_lane.js`));
      if (!src.includes('const IR_MODE')) return { ref, src };
    }
  } catch (e) { /* fall through */ }
  return { ref: null, src: null };
}

function baselineSource() {
  const git = (...a) => execFileSync('git', a, { cwd: geakRoot, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
  try {
    const ref = process.env.GEAK_ASM_BASELINE_REF || git('merge-base', 'HEAD', 'main');
    return { ref, src: strip(git('show', `${ref}:kernel_workflow/kernel_lane.js`)) };
  } catch (e) {
    return { ref: null, src: null };
  }
}

// scenario: { plan(round, prompt) -> plan, verify(prompt) -> verdict, rebuildCapable }
async function run(body, argsExtra, scenario = {}) {
  const prompts = [];
  const logs = [];
  const args = {
    kernel_path: '/tmp/kernel', workflow_dir: wfDir, budget: 4, gpu_ids: '0',
    expected_gfx: '', expected_target: '', ...argsExtra,
  };
  const plan = scenario.plan || ((r) => ({ stop: false, reasoning: 'r',
    directions: [{ id: `r${r}_d0`, title: 't', specialty: 'compute', focus_files: ['k'], prompt: 'p' }] }));
  const verify = scenario.verify || (() => ({ status: 'regression', correctness: 'pass', verified_geomean: 0.999,
    per_case: [{ name: 'k', baseline_ms: 1, optimized_ms: 1.001, speedup: 0.999 }] }));
  const globals = {
    args,
    phase: () => {},
    log: (m) => logs.push(String(m)),
    workflow: async () => null,
    parallel: async (thunks) => Promise.all(thunks.map((t) => t())),
    pipeline: async (items, ...stages) => Promise.all(items.map(async (it, i) => {
      let v = it;
      for (const st of stages) v = await st(v, it, i);
      return v;
    })),
    budget: { total: null, spent: () => 0, remaining: () => Infinity },
    agent: async (prompt, options) => {
      const label = options.label;
      prompts.push({ label, prompt });
      if (label === 'director:setup') {
        const s = { eval_dir: '/tmp/eval', workspace: '/tmp/eval/workspace', baseline_dir: '/tmp/eval/baseline',
          kernel_name: 'k', device_gfx: 'gfx942', device_target: 'unknown', device_name: 'MI300X',
          physical_cu_count: 304, baseline_frozen: true, source_files: ['kernel.s'],
          task_declaration: { required_gpu_count: null, ut_total_s: 600, evidence: [] } };
        if (scenario.rebuildCapable !== undefined) s.asm_rebuild_capable = scenario.rebuildCapable;
        return Object.assign(s, scenario.setupExtra || {});
      }
      if (label === 'tech_lead:analyze') return { kernel_type: 'k', roadmap_summary: 'r', modifiable_files: ['k'] };
      if (label === 'benchmark_engineer') {
        return { commandment_path: '/tmp/eval/COMMANDMENT.md', baseline_per_case: [{ name: 'k', latency_ms: 1 }],
          baseline_geomean_ms: 1, reliable: true };
      }
      if (label.startsWith('tech_lead:plan') || label.startsWith('tech_lead:replan')) {
        return plan(Number((label.match(/ r(\d+)/) || [])[1]), prompt);
      }
      if (label.startsWith('eng ')) {
        return { status: 'success', speedup_geomean: 1.001, measurement_valid: true, patch_file: 'best_patch.diff',
          per_case: [{ name: 'k', baseline_ms: 1, optimized_ms: 0.999, speedup: 1.001 }] };
      }
      if (label.startsWith('verify ')) return verify(prompt);
      if (label === 'update_experience') return { action: 'skipped', card_path: '', key: '', note: 'test' };
      return null;
    },
  };
  const fn = new Function(...Object.keys(globals), `return (async () => { ${body} })();`);
  const result = await fn(...Object.values(globals));
  return { result, prompts, logs };
}

const planPrompts = (r) => r.prompts.filter((p) => /^tech_lead:(re)?plan/.test(p.label));
const routeOf = (prompt) => (prompt.match(/ASM_ROUTE=(\w+)/) || [])[1];

(async () => {
  console.log('\n# A) non-ASM languages: prompts and return byte-identical to the pre-ASM lane');
  const base = baselineSource();
  if (!base.src) {
    ok(false, 'baseline kernel_lane.js available from git (set GEAK_ASM_BASELINE_REF)');
  } else if (base.src === current) {
    console.log(`  skip: kernel_lane.js at ${base.ref.slice(0, 12)} already contains the ASM change`);
  } else {
    for (const lang of [undefined, 'triton', 'hip']) {
      const extra = lang ? { target_language: lang } : {};
      const before = await run(base.src, extra);
      const after = await run(current, extra);
      ok(before.prompts.length > 8 && before.prompts.some((p) => p.label.startsWith('eng ')),
        `${lang || 'default'}: the stub run reaches the optimize loop (${before.prompts.length} prompts)`);
      ok(JSON.stringify(before.prompts) === JSON.stringify(after.prompts),
        `${lang || 'default'}: all ${after.prompts.length} prompts byte-identical`);
      ok(JSON.stringify(before.result) === JSON.stringify(after.result), `${lang || 'default'}: return identical`);
      ok(!after.prompts.some((p) => p.prompt.includes('roles/asm/')), `${lang || 'default'}: no ASM overlay`);
    }
  }

  console.log('\n# B) patch stall escalates once');
  const stall = await run(current, { target_language: 'binary', asm_patch_stall: 1, max_no_improve: 2, min_improve: 0.003 },
    { rebuildCapable: true });
  const sp = planPrompts(stall);
  ok(sp.map((p) => routeOf(p.prompt)).join(',') === 'patch,auto,auto', 'plan routes patch,auto,auto',
    sp.map((p) => routeOf(p.prompt)).join(','));
  ok(stall.result.asm_route_final === 'rebuild' && stall.result.asm_escalated_at_round === 1,
    'returns asm_route_final=rebuild, asm_escalated_at_round=1', JSON.stringify(stall.result.asm_escalated_at_round));
  ok(stall.logs.filter((l) => l.includes('escalating build route')).length === 1, 'exactly one escalation');
  ok(stall.result.stopped_by === 'no_improve', 'rebuild phase still ends on max_no_improve', stall.result.stopped_by);
  const engRoutes = stall.prompts.filter((p) => p.label.startsWith('eng ')).map((p) => routeOf(p.prompt)).join(',');
  const verRoutes = stall.prompts.filter((p) => p.label.startsWith('verify ')).map((p) => routeOf(p.prompt)).join(',');
  ok(engRoutes === 'patch,auto,auto' && verRoutes === 'patch,auto,auto', 'engineer + verify see the same route',
    `${engRoutes} / ${verRoutes}`);
  const setupP = stall.prompts.find((p) => p.label === 'director:setup').prompt;
  ok(setupP.includes('roles/asm/asm_reconstructor.md'), 'director gets the asm_reconstructor overlay');
  ok(stall.prompts.find((p) => p.label === 'benchmark_engineer').prompt.includes('roles/asm/asm_benchmark.md'),
    'benchmark engineer gets the asm_benchmark overlay');
  ok(stall.prompts.find((p) => p.label.startsWith('eng ')).prompt.includes('roles/asm/asm_engineer.md'),
    'inline engineer prompt gets the asm_engineer overlay');

  console.log('\n# C) TechLead stop in patch escalates; stop in auto ends the run');
  const stopRun = await run(current, { target_language: 'asm', max_no_improve: 2 }, {
    rebuildCapable: true,
    plan: (r, prompt) => (routeOf(prompt) === 'patch' || r >= 3 ? { stop: true, reasoning: 'done', directions: [] }
      : { stop: false, directions: [{ id: `r${r}_d0`, title: 't', specialty: 'compute', focus_files: ['k'], prompt: 'p' }] }),
  });
  const cp = planPrompts(stopRun);
  ok(cp.map((p) => routeOf(p.prompt)).join(',') === 'patch,auto,auto', 'plan routes patch,auto,auto',
    cp.map((p) => routeOf(p.prompt)).join(','));
  ok(stopRun.result.asm_escalated_at_round === 1 && stopRun.result.asm_route_final === 'rebuild', 'escalated at round 1');
  ok(stopRun.result.stopped_by === 'tech_lead_stop', 'stop in auto ends the run', stopRun.result.stopped_by);
  ok(stopRun.logs.filter((l) => l.includes('escalating build route')).length === 1, 'exactly one escalation');

  console.log('\n# D) asm_rebuild_capable=false never escalates');
  const noStop = await run(current, { target_language: 'binary', max_no_improve: 2 }, {
    rebuildCapable: false, plan: () => ({ stop: true, reasoning: 'done', directions: [] }),
  });
  ok(planPrompts(noStop).length === 1 && noStop.result.stopped_by === 'tech_lead_stop', 'patch stop ends the run');
  ok(noStop.result.asm_route_final === 'patch' && noStop.result.asm_escalated_at_round === null, 'route stays patch');
  ok(noStop.logs.some((l) => l.includes('rebuild_unavailable')), 'logs rebuild_unavailable');
  const noStall = await run(current, { target_language: 'binary', asm_patch_stall: 1, max_no_improve: 2 },
    { rebuildCapable: false });
  ok(planPrompts(noStall).map((p) => routeOf(p.prompt)).join(',') === 'patch,patch', 'stall keeps patch for 2 rounds');
  ok(noStall.result.stopped_by === 'no_improve' && noStall.result.asm_escalated_at_round === null, 'ends on no_improve');
  ok(noStall.logs.filter((l) => l.includes('rebuild_unavailable')).length === 1, 'rebuild_unavailable logged once');

  console.log('\n# E) no escalation once the budget is spent');
  const spent = await run(current, { target_language: 'binary', asm_patch_stall: 1, max_no_improve: 2, budget: 1 },
    { rebuildCapable: true });
  ok(planPrompts(spent).map((p) => routeOf(p.prompt)).join(',') === 'patch', 'one patch round',
    planPrompts(spent).map((p) => routeOf(p.prompt)).join(','));
  ok(spent.result.stopped_by === 'budget', 'ends on budget', spent.result.stopped_by);
  ok(spent.result.asm_route_final === 'patch' && spent.result.asm_escalated_at_round === null,
    'route stays patch when no rebuild round can run', `${spent.result.asm_route_final}@${spent.result.asm_escalated_at_round}`);
  ok(!spent.logs.some((l) => l.includes('escalating build route')), 'no escalation logged');

  console.log('\n# F) asm_patch_stall above max_no_improve is capped');
  const capped = await run(current, { target_language: 'binary', asm_patch_stall: 5, max_no_improve: 2, budget: 4 },
    { rebuildCapable: true });
  ok(planPrompts(capped).map((p) => routeOf(p.prompt)).join(',') === 'patch,patch,auto,auto',
    'escalates after max_no_improve patch rounds', planPrompts(capped).map((p) => routeOf(p.prompt)).join(','));
  ok(capped.result.asm_escalated_at_round === 2, 'escalated at round 2', String(capped.result.asm_escalated_at_round));

  console.log('\n# G) asm|binary and other languages byte-identical to the pre-IR lane');
  const preIr = preIrSource();
  if (!preIr.src) {
    ok(false, 'pre-IR kernel_lane.js available from git (set GEAK_IR_BASELINE_REF)');
  } else {
    const cases = [
      ['default', {}, {}], ['triton', { target_language: 'triton' }, {}], ['hip', { target_language: 'hip' }, {}],
      ['binary stall', { target_language: 'binary', asm_patch_stall: 1, max_no_improve: 2 }, { rebuildCapable: true }],
      ['asm stop', { target_language: 'asm', max_no_improve: 2 }, { rebuildCapable: true,
        plan: (r, prompt) => (routeOf(prompt) === 'patch' || r >= 3 ? { stop: true, reasoning: 'done', directions: [] }
          : { stop: false, directions: [{ id: `r${r}_d0`, title: 't', specialty: 'compute', focus_files: ['k'], prompt: 'p' }] }) }],
      ['binary no-rebuild', { target_language: 'binary', asm_patch_stall: 1, max_no_improve: 2 }, { rebuildCapable: false }],
    ];
    for (const [name, extra, scen] of cases) {
      const before = await run(preIr.src, extra, scen);
      const after = await run(current, extra, scen);
      ok(JSON.stringify(before.prompts) === JSON.stringify(after.prompts) && before.prompts.length > 8,
        `${name}: all ${after.prompts.length} prompts byte-identical to ${preIr.ref.slice(0, 12)}`);
      ok(JSON.stringify(before.result) === JSON.stringify(after.result), `${name}: return identical`);
      ok(JSON.stringify(before.logs) === JSON.stringify(after.logs), `${name}: logs identical`);
      ok(!after.prompts.some((p) => p.prompt.includes('roles/ir/')), `${name}: no IR overlay`);
    }
  }

  console.log('\n# H) target_language=ir: roles/ir overlay, no ASM_ROUTE, no escalation');
  const irRoles = { 'director:': 'ir_lowerer', 'benchmark_engineer': 'ir_benchmark', 'eng ': 'ir_engineer',
    'verify ': 'ir_verify', 'tech_lead:': 'ir_tech_lead', 'profile_engineer': 'ir_profile', 'integrator': 'ir_integrator' };
  const irSetup = { setupExtra: { ir_lang: 'triton', specialization_status: 'aligned', source_files: ['kernel.ir'] } };
  const ir = await run(current, { target_language: 'ir', max_no_improve: 2, min_improve: 0.003,
    capture_dir: '/tmp/cap', asm_patch_stall: 1 }, irSetup);
  ok(ir.prompts.length > 8 && ir.prompts.some((p) => p.label.startsWith('eng ')), `ir: reaches the optimize loop (${ir.prompts.length} prompts)`);
  for (const [prefix, file] of Object.entries(irRoles)) {
    const ps = ir.prompts.filter((p) => p.label.startsWith(prefix));
    if (!ps.length) continue;
    ok(ps.every((p) => p.prompt.includes(`roles/ir/${file}.md`)), `ir: ${prefix.trim()} prompts (${ps.length}) carry roles/ir/${file}.md`);
  }
  ok(!ir.prompts.some((p) => /ASM_ROUTE|roles\/asm\//.test(p.prompt)), 'ir: no ASM_ROUTE / roles/asm in any prompt');
  ok(ir.prompts.find((p) => p.label === 'director:setup').prompt.includes('CAPTURE_DIR=/tmp/cap.'), 'ir: director gets CAPTURE_DIR');
  ok(!ir.prompts.filter((p) => !p.label.startsWith('director:')).some((p) => p.prompt.includes('CAPTURE_DIR=')),
    'ir: CAPTURE_DIR only in director prompts');
  ok(!ir.logs.some((l) => /escalat|rebuild_unavailable/.test(l)), 'ir: no escalation logged (asm_patch_stall ignored)');
  ok(ir.result.stopped_by === 'no_improve', 'ir: ends on max_no_improve', ir.result.stopped_by);
  ok(ir.result.ir_lang === 'triton' && ir.result.specialization_status === 'aligned', 'ir: returns ir_lang + specialization_status');
  ok(!('asm_route_final' in ir.result) && !('asm_escalated_at_round' in ir.result), 'ir: no asm_* return keys');
  const irStop = await run(current, { target_language: 'ir', max_no_improve: 3 },
    { ...irSetup, plan: () => ({ stop: true, reasoning: 'done', directions: [] }) });
  ok(planPrompts(irStop).length === 1 && irStop.result.stopped_by === 'tech_lead_stop', 'ir: a TechLead stop ends the run');
  ok(!ir.prompts.some((p) => p.prompt.includes('IR_LANG=')), 'ir: no IR_LANG without args.ir_lang');
  const irLang = await run(current, { target_language: 'ir', max_no_improve: 1, ir_lang: 'hip' }, irSetup);
  ok(irLang.prompts.filter((p) => p.label.startsWith('director:')).every((p) => p.prompt.includes('IR_LANG=hip.')),
    'ir: args.ir_lang -> IR_LANG in every director prompt');
  ok(!irLang.prompts.filter((p) => !p.label.startsWith('director:')).some((p) => p.prompt.includes('IR_LANG=')),
    'ir: IR_LANG only in director prompts');
  const asmLang = await run(current, { target_language: 'asm', max_no_improve: 1, ir_lang: 'hip' }, {});
  ok(!asmLang.prompts.some((p) => p.prompt.includes('IR_LANG=')), 'asm: args.ir_lang is ignored outside IR_MODE');
  const triton = await run(current, { target_language: 'triton', max_no_improve: 2 }, irSetup);
  ok(!triton.prompts.some((p) => p.prompt.includes('IR_LANG=')), 'triton: no IR_LANG');
  ok(!('ir_lang' in triton.result), 'triton: no ir_* return keys even if setup reports them');

  console.log(failures ? `\nFAILED: ${failures}` : '\nPASS: ASM lane overlay is gated and escalates exactly once; IR overlay is gated.');
  process.exit(failures ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(1); });
