#!/usr/bin/env node
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Operator-family arguments of kernel_lane.js (docs/config_aware_shared_strategies.md), exercised
// against the REAL lane source with the Workflow runtime globals stubbed (no GPU, no agent).
//
//   A) stop_after='benchmark' freezes the config: Setup + Benchmark + repeat baseline, no Author,
//      no Analyze, no optimize loop; the frozen harness is returned
//   B) family_siblings: a generation lane also re-times the baseline and returns its harness
//   C) without family arguments nothing changes: no repeat step, no family fields, same prompts
//   D) per-case retention and the engineer instruction are gated on family_siblings
//
// Run:  node kernel_workflow/scripts/test_family_lane.js
'use strict';

const fs = require('fs');
const path = require('path');

const wfDir = path.resolve(__dirname, '..');
const SRC = fs.readFileSync(path.join(wfDir, 'kernel_lane.js'), 'utf8').replace(/\r\n/g, '\n');
const laneBody = SRC.replace(/^export const meta/m, 'const meta');

let failures = 0;
const ok = (cond, msg, detail) => {
  if (!cond) { console.error('  FAIL:', msg, detail ? '->  ' + detail : ''); failures++; }
  else console.log('  ok:', msg);
};
const HEX = 'a'.repeat(64);
const BASE_COMMIT = 'b'.repeat(40);
const FAMILY = { id: 'm4', signature_axes: ['M'], signature: [4] };
const IDENTITY = { oracle_digest: HEX, harness_digest: HEX, protocol_digest: HEX, hardware: { gfx: 'gfx942' }, runtime: { torch: '2.7' } };

async function runLane(extraArgs, o) {
  const opt = o || {};
  const calls = [];
  const globals = {
    args: { kernel_path: '/tmp/kernel', workflow_dir: wfDir, budget: 0, ...extraArgs },
    phase: () => {},
    log: () => {},
    workflow: async () => null,
    parallel: async (items) => Promise.all(items.map((item) => item())),
    pipeline: async (items, ...stages) => Promise.all(items.map(async item => {
      for (const stage of stages) item = await stage(item);
      return item;
    })),
    budget: { total: null, spent: () => 0, remaining: () => 100 },
    agent: async (prompt, options) => {
      const label = options.label;
      calls.push({ label, prompt });
      if (opt.answer) {
        const r = opt.answer(label, prompt);
        if (r !== undefined) return r;
      }
      if (label === 'director:setup') {
        return { eval_dir: '/tmp/eval', workspace: '/tmp/eval/workspace', baseline_dir: '/tmp/eval/baseline',
          kernel_name: 'kernel', device_name: 'fixture', baseline_frozen: true, source_files: ['kernel.py'],
          device_gfx: 'gfx942', device_target: 'mi300x', physical_cu_count: 304 };
      }
      if (label === 'tech_lead:analyze') return { kernel_type: 'triton', modifiable_files: ['kernel.py'], kk_operator: '', kk_language: 'triton', kk_refs: [] };
      if (label === 'benchmark_engineer') {
        const rows = (opt.names || ['x']).map(name => ({ name, latency_ms: 1, signature: [4], count: 1 }));
        return { commandment_path: '/tmp/eval/COMMANDMENT.md', baseline_per_case: rows, correctness_cases: rows,
          signature_axes: ['M'], baseline_geomean_ms: 1, reliable: true, harness_files: ['bench.py'], ...opt.bench };
      }
      if (label === 'benchmark_engineer:repeat_baseline') {
        const n = Number((prompt.match(/^- REPEATS: (\d+)/m) || [0, 3])[1]);
        return opt.repeat !== undefined ? opt.repeat : { repeats: (opt.names || ['x']).map(case_id => ({ case_id, ms: Array(n).fill(1) })),
          harness_identity: IDENTITY, timing_basis: 'device_event', final_patch_base: BASE_COMMIT };
      }
      if (label === 'author_engineer:author' || label.startsWith('author:')) return { authored: true, correctness: 'pass', baseline_ms: 1 };
      if (label.startsWith('tech_lead:plan')) return { stop: true, directions: [] };
      return null;
    },
  };
  const fn = new Function(...Object.keys(globals), `return (async () => { ${laneBody} })();`);
  let result = null;
  let error = null;
  try { result = await fn(...Object.values(globals)); } catch (e) { error = String(e && e.message); }
  return { result, error, calls, labels: calls.map((c) => c.label) };
}

const runFamilyLane = (args, options) => runLane({ config_aware: 'true', ...args }, options);

(async () => {
  console.log('\n# A. stop_after=benchmark freezes the config');
  {
    const r = await runFamilyLane({ stop_after: 'benchmark', family_config: FAMILY, family_repeats: 4, gpu_ids: 'decode:3', task: 'freeze m2' });
    ok(!r.error, 'the freeze-only lane runs', r.error);
    ok(r.labels.includes('director:setup') && r.labels.includes('benchmark_engineer'), 'Setup and Benchmark run');
    ok(!r.labels.includes('tech_lead:analyze') && !r.labels.some((l) => l.startsWith('tech_lead:plan')) &&
      !r.labels.some((l) => /^(eng|deep|verify) /.test(l)), 'no Analyze, no planning, no engineers', r.labels.join(', '));
    const rep = r.calls.find((c) => c.label === 'benchmark_engineer:repeat_baseline');
    ok(rep && /PHASE=repeat_baseline/.test(rep.prompt) && /- REPEATS: 4/.test(rep.prompt) &&
      /- FAMILY_TOOLS: .*scripts\/family_tools\.py/.test(rep.prompt) && /- COMMANDMENT: \/tmp\/eval\/COMMANDMENT\.md/.test(rep.prompt),
      'the repeat-baseline step gets REPEATS, the COMMANDMENT and family_tools.py');
    ok(rep && /- GPU_ID: decode:3\s/.test(rep.prompt) && /- PHYSICAL_GPU_ID: 3\s/.test(rep.prompt),
      'family timing keeps the engine prefix for the GPU lease and passes the physical ID for hardware identity');
    const R = r.result || {};
    ok(R.validation_status === 'frozen' && R.workspace === '/tmp/eval/workspace' && R.commandment_path === '/tmp/eval/COMMANDMENT.md' &&
      R.eval_dir === '/tmp/eval' && R.baseline_per_case.length === 1 && R.oracle_digest === HEX && R.reliable === true &&
      R.harness_identity.hardware.gfx === 'gfx942' && R.timing_basis === 'device_event' && R.final_patch_base === BASE_COMMIT &&
      R.family_signature[0] === 4 && R.signature_axes[0] === 'M',
      'the frozen harness is returned', JSON.stringify(R));
    ok(Array.isArray(R.baseline_repeats) && R.baseline_repeats.some((x) => x.case_id === 'x'),
      'the repeat rows are returned for family_search.py to check');
    const bench = r.calls.find((c) => c.label === 'benchmark_engineer');
    ok(/freeze-only family config; task: freeze m2/.test(bench.prompt), 'the benchmark engineer still sees the task');
    ok([r.calls[0], bench, rep].every(c => c.prompt.includes(JSON.stringify(FAMILY))), 'setup, benchmark and repeat receive the exact config');
  }
  {
    const r = await runFamilyLane({ stop_after: 'benchmark', mode: 'author', target_language: 'triton' });
    ok(!r.error && /- MODE: optimize/.test(r.calls[0].prompt) && !r.labels.some((l) => /^author/.test(l)) && r.result.validation_status === 'frozen',
      'an author-mode config is frozen without writing a seed', r.labels.join(', '));
  }
  {
    const r = await runFamilyLane({ stop_after: 'benchmark' }, { repeat: null });
    ok(/Family freeze failed/.test(r.error), 'incomplete baseline evidence cannot yield a frozen harness');
    const r2 = await runFamilyLane({ stop_after: 'benchmark', family_repeats: 1 });
    ok(/- REPEATS: 3/.test(r2.calls.find((c) => c.label === 'benchmark_engineer:repeat_baseline').prompt),
      'family_repeats below two falls back to 3');
  }
  {
    const r = await runFamilyLane({ stop_after: 'optimize' });
    ok(/stop_after='optimize' is not supported/.test(r.error || '') && r.calls.length === 0, 'an unknown stop_after throws before any agent', r.error);
  }

  console.log('\n# B. family_siblings: a generation lane returns its harness too');
  {
    const siblings = [{id:'m8', signature:[8]}];
    const r = await runFamilyLane({ mode:'author', target_language:'flydsl', family_config:FAMILY,
      family_siblings:siblings, task:'Keep M dynamic' });
    const prompt = r.calls.find(c => c.label === 'author:flydsl')?.prompt || '';
    ok(!r.error && prompt.includes(JSON.stringify(FAMILY)) && prompt.includes(JSON.stringify(siblings)) &&
      prompt.includes('Keep M dynamic'), 'the author sees the shared signatures before writing the seed', r.error);
  }
  {
    const r = await runFamilyLane({ family_siblings: [{ id: 'm1', signature: [1, 2048, 1024] }] });
    ok(!r.error, 'the generation lane runs', r.error);
    ok(r.labels.includes('tech_lead:analyze') && r.labels.includes('benchmark_engineer:repeat_baseline'), 'Analyze and the repeat step both run');
    const R = r.result || {};
    ok(R.workspace === '/tmp/eval/workspace' && R.commandment_path === '/tmp/eval/COMMANDMENT.md' && R.oracle_digest === HEX &&
      Array.isArray(R.per_case_candidates) && R.per_case_candidates.length === 0 && R.validation_status !== 'frozen',
      'the final result carries the harness and per-case candidates', JSON.stringify({ ws: R.workspace, vs: R.validation_status }));
  }

  console.log('\n# C. without family arguments nothing changes');
  {
    const r = await runLane({});
    ok(!r.error, 'a standalone lane runs', r.error);
    ok(!r.labels.includes('benchmark_engineer:repeat_baseline'), 'no repeat step');
    const R = r.result || {};
    ok(!('workspace' in R) && !('per_case_candidates' in R) && !('oracle_digest' in R) && !('baseline_repeats' in R), 'no family fields in the result');
    const f = await runFamilyLane({ family_siblings: [{ id: 'm1' }] });
    const strip = (calls) => calls.filter((c) => c.label !== 'benchmark_engineer:repeat_baseline').map((c) => `${c.label}\n${c.prompt}`);
    ok(JSON.stringify(strip(r.calls).slice(0, 3)) === JSON.stringify(strip(f.calls).slice(0, 3)),
      'family_siblings does not change the Setup/Analyze/Benchmark prompts');
    const empty = await runFamilyLane({ family_siblings: [] });
    ok(empty.labels.includes('benchmark_engineer:repeat_baseline') && empty.result.workspace === '/tmp/eval/workspace',
      'a representative with no siblings returns a frozen harness');
  }

  for (const mode of ['optimize', 'author']) {
    const args = { mode, target_language: 'triton' };
    const clean = await runLane(args);
    for (const flag of [{}, { config_aware: false }, { config_aware: 'off' }]) {
      const got = await runLane({ ...args, ...flag, family_config: FAMILY, family_siblings: [], family_repeats: 5,
        stop_after: flag.config_aware === false ? 'unknown' : 'benchmark' });
      ok(!clean.error && !got.error && JSON.stringify(got.calls) === JSON.stringify(clean.calls) &&
        JSON.stringify(got.result) === JSON.stringify(clean.result),
        `${mode} ignores family options with config_aware=${flag.config_aware ?? 'unset'}`, got.error);
    }
  }

  console.log('\n# D. exact case binding and retention');
  {
    for (const bench of [
      { baseline_per_case: [{ name: 'x', latency_ms: 1, signature: [8] }] },
      { correctness_cases: [{ name: 'other', signature: [4] }] },
      { correctness_cases: [{ name: 'x', signature: [8] }] },
      { signature_axes: ['N'] },
    ]) {
      const r = await runFamilyLane({ stop_after: 'benchmark', family_config: FAMILY }, { bench });
      ok(/same exact signature and cases/.test(r.error || '') && !r.labels.includes('benchmark_engineer:repeat_baseline'),
        'a different observed shape, axis or correctness case fails before freeze');
    }
    const variants = { a: [2, 1], b: [1, 2], c: [1.04, 0.5], d: [0.5, 1.04] };
    function answer(label) {
      if (label.startsWith('tech_lead:plan')) return { directions: Object.keys(variants)
        .map(id => ({ id, title: id, specialty: 'memory', prompt: 'Optimize', focus_files: ['kernel.py'] })) };
      const match = /^(eng|verify) ([abcd])/.exec(label);
      if (!match) return undefined;
      const [, role, id] = match;
      const speeds = variants[id];
      const per_case = ['x', 'y'].map((name, i) => ({ name, speedup: speeds[i], optimized_ms: 1 / speeds[i] }));
      const aggregate = Math.sqrt(speeds[0] * speeds[1]);
      return role === 'eng' ? { status: 'ok', geomean: aggregate, measurement_valid: true, per_case } :
        { status: 'verified', correctness: 'pass', verified_geomean: aggregate, base_commit: BASE_COMMIT, per_case };
    }
    const r = await runFamilyLane({ family_config: FAMILY, family_siblings: [], task: 'measure the missing tiled strategy',
      budget: 4, max_rounds: 1,
      warm_start: 'off', update_experience: 'off', routing: 'off' }, { answer, names: ['x', 'y'] });
    const kept = (r.result && r.result.per_case_candidates) || [];
    ok(!r.error && kept.length === 2 && kept.some(c => c.id === 'r1.a') && kept.some(c => c.id === 'r1.b') &&
      kept.every(c => c.base_commit === BASE_COMMIT), 'both above-floor complementary winners keep their verified patch bases',
      JSON.stringify({ error: r.error, kept, labels: r.labels }));
    ok(r.calls.some(c => c.label.startsWith('eng ') && /ANY case/.test(c.prompt)) &&
      r.calls.some(c => c.label.startsWith('verify ') && /- FAMILY_RETENTION: true/.test(c.prompt)),
      'engineer and verifier both receive family retention rules');
    ok(r.calls.some(c => c.label.startsWith('eng ') && c.prompt.includes('git diff $(cat ') &&
      c.prompt.includes('/.canonical_base') && !c.prompt.includes('git clone --quiet --bare --shared')),
      'the family engineer saves patches against the pinned base without replacing the workspace Git index');
    ok(r.calls.some(c => c.label.startsWith('eng ') && c.prompt.includes('measure the missing tiled strategy')),
      'the executing engineer receives the family strategy task');
    const exact = await runFamilyLane({ family_config: { ...FAMILY, specialize: true }, task: 'tune m4 alone',
      budget: 4, max_rounds: 1, warm_start: 'off', update_experience: 'off', routing: 'off' }, { answer, names: ['x', 'y'] });
    ok(!exact.error && exact.result.per_case_candidates.length === 2 &&
      exact.calls.some(c => c.label.startsWith('eng ') && c.prompt.includes('tune m4 alone') &&
        c.prompt.includes('Shape-specific constants are allowed') && !c.prompt.includes('FAMILY_SIBLINGS')),
      'independent optimization permits shape constants and retains per-case candidates', exact.error);
  }

  console.log(failures === 0 ? '\nPASS: family lane arguments behave as specified.' : `\nFAILED: ${failures} assertion(s).`);
  process.exit(failures === 0 ? 0 : 1);
})();
