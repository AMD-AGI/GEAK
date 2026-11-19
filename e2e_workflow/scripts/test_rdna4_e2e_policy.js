#!/usr/bin/env node
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// R9700 / gfx1201 policy at the E2E layer, exercised against the REAL e2e_workflow.js source
// (no GPU, no server, no model — the Workflow runtime globals are stubbed).
//
// Why this file exists: the kernel layer's isolation is worthless if the layer ABOVE it hands the
// lane a CDNA knowledge base anyway. e2e_workflow.js funnels every lane invocation through one
// `laneArgs()` helper, so that helper is the whole contract — and it had never been executed by a
// test, only string-matched. Two invariants:
//
//   A) laneArgs() ISOLATION. On a declared R9700 run every lane gets use_learned_kb=false,
//      use_expert_skills=false, perf_knowledge_dir='', warm_start=off and the expected identity
//      forwarded. A CDNA run of the same shape keeps all of it (the negative control — without it
//      these assertions would also pass on a build that isolates unconditionally).
//   B) SERVING BACKEND policy. R9700 serves vLLM or SGLang, so an explicit backend=sglang passes,
//      backend=atom must fail closed and the default must be vllm. An
//      unvalidated ISA (gfx1200) must be rejected before any backend/knowledge policy is chosen.
//
// The single-kernel pass-through is the entry point used for (A): it reaches `laneArgs()` after only
// pure config, with no agent or server call in between.
//
// Run:  node e2e_workflow/scripts/test_rdna4_e2e_policy.js
'use strict';

const fs = require('fs');
const path = require('path');

const E2E_DIR = path.resolve(__dirname, '..');
const GEAK_ROOT = path.resolve(E2E_DIR, '..');
const BODY = fs.readFileSync(path.join(E2E_DIR, 'e2e_workflow.js'), 'utf8')
  .replace(/^export const meta/m, 'const meta');

// Thrown from the `phase` stub to stop a model_path run the moment config has been resolved.
// Reaching it means every top-level guard above it accepted the args.
const PROBE_STOP = 'E2E_PROBE_STOP';

let failures = 0;
const ok = (cond, msg, detail) => {
  if (!cond) { console.error('  FAIL:', msg, detail ? '->  ' + detail : ''); failures++; }
  else console.log('  ok:', msg);
};

function build(argsObj, opts) {
  const o = opts || {};
  const trace = { workflowCalls: [], phases: [], logs: [], agentPrompts: [] };
  const g = {
    args: { workflow_dir: E2E_DIR, ...argsObj },
    phase: (t) => {
      trace.phases.push(t);
      if (o.stopAtFirstPhase) throw new Error(PROBE_STOP);
      if (o.stopAtPhase && trace.phases.length >= o.stopAtPhase) {
        throw new Error(PROBE_STOP);
      }
    },
    log: (m) => trace.logs.push(m),
    workflow: async (ref, a) => {
      trace.workflowCalls.push({ scriptPath: ref.scriptPath, args: a });
      return {
        eval_dir: '/tmp/eval', final_geomean: 1.2, final_patch: '/tmp/p.diff',
        validation_status: 'accepted',
      };
    },
    agent: async (prompt, options) => {
      trace.agentPrompts.push({ label: options && options.label, prompt });
      if (options && options.label === 'director:setup' && o.setupIdentity) {
        return {
          eval_dir: '/tmp/eval',
          model_name: 'fixture',
          baseline_throughput_tok_s: 100,
          noise_band_pct: 0.5,
          gfx: o.setupIdentity.gfx,
          device_target: o.setupIdentity.target,
          device_name: o.setupIdentity.name,
          physical_cu_count: o.setupIdentity.cu,
        };
      }
      return null;
    },
    parallel: async (thunks) => Promise.all(thunks.map((t) => t())),
    pipeline: async (items) => items,
    budget: { total: null, spent: () => 0, remaining: () => Infinity },
  };
  const fn = new Function(...Object.keys(g), `return (async () => { ${o.body || BODY} })();`);
  return { run: () => fn(...Object.values(g)), trace };
}

const R9700 = {
  expected_gfx: 'gfx1201',
  expected_target: 'r9700',
  expected_device_name: 'AMD Radeon AI PRO R9700',
  expected_physical_cu_count: 64,
};

(async () => {
  console.log('\n# A. laneArgs() isolation on a declared R9700 run');
  {
    const { run, trace } = build({ kernel_path: '/tmp/k', ...R9700 });
    await run();
    const call = trace.workflowCalls[0];
    ok(!!call, 'the pass-through reached the kernel layer', JSON.stringify(trace.phases));
    const a = (call && call.args) || {};
    ok(String(call && call.scriptPath).endsWith('kernel_lane.js'), 'delegates to kernel_lane.js',
      call && call.scriptPath);
    ok(a.use_learned_kb === 'false', 'use_learned_kb=false', JSON.stringify(a.use_learned_kb));
    ok(a.use_expert_skills === 'false', 'use_expert_skills=false', JSON.stringify(a.use_expert_skills));
    ok(a.perf_knowledge_dir === '', "perf_knowledge_dir=''", JSON.stringify(a.perf_knowledge_dir));
    ok(a.warm_start === 'off', 'warm_start=off', JSON.stringify(a.warm_start));
    ok(a.expected_gfx === 'gfx1201', 'expected_gfx forwarded', JSON.stringify(a.expected_gfx));
    ok(a.expected_target === 'r9700', 'expected_target forwarded', JSON.stringify(a.expected_target));
    ok(a.expected_device_name === 'AMD Radeon AI PRO R9700', 'expected_device_name forwarded');
    ok(a.expected_physical_cu_count === 64, 'expected_physical_cu_count forwarded');
  }

  console.log('\n# B. the same run on CDNA keeps every knowledge input (negative control)');
  {
    const { run, trace } = build({ kernel_path: '/tmp/k' });
    await run();
    const a = (trace.workflowCalls[0] || {}).args || {};
    ok(a.warm_start !== 'off', 'warm_start NOT forced off', JSON.stringify(a.warm_start));
    ok(a.perf_knowledge_dir !== '', 'perf_knowledge_dir NOT blanked', JSON.stringify(a.perf_knowledge_dir));
    ok(a.expected_target === undefined, 'no R9700 identity invented', JSON.stringify(a.expected_target));
  }

  console.log('\n# C. gfx1201 alone isolates ISA knowledge but never manufactures R9700');
  {
    // The lane guard keys on either half; a caller that passes only the ISA must not silently get
    // the CDNA corpus.
    const { run, trace } = build({ kernel_path: '/tmp/k', expected_gfx: 'gfx1201' });
    await run();
    const a = (trace.workflowCalls[0] || {}).args || {};
    ok(a.use_learned_kb === 'false', 'use_learned_kb=false', JSON.stringify(a.use_learned_kb));
    ok(a.perf_knowledge_dir === '', "perf_knowledge_dir=''", JSON.stringify(a.perf_knowledge_dir));
    ok(a.expected_target === undefined, 'expected_target is not synthesized', JSON.stringify(a.expected_target));
  }

  {
    // R9600D is a calibrated product like R9700: model mode enters the serving phase, default vllm.
    const { run } = build({
      model_path: '/models/m', expected_gfx: 'gfx1201', expected_target: 'r9600d',
      expected_device_name: 'AMD Radeon AI PRO R9600D', expected_physical_cu_count: 48,
    }, { stopAtFirstPhase: true });
    let msg = '';
    try { await run(); } catch (error) { msg = error.message; }
    ok(msg === PROBE_STOP, 'R9600D model mode is accepted with the vllm default', msg || 'no throw');
  }
  {
    const { run } = build({
      model_path: '/models/m', backend: 'sglang', expected_gfx: 'gfx1201', expected_target: 'r9600d',
      expected_device_name: 'AMD Radeon AI PRO R9600D', expected_physical_cu_count: 48,
    }, { stopAtFirstPhase: true });
    let msg = '';
    try { await run(); } catch (error) { msg = error.message; }
    ok(msg === PROBE_STOP, 'R9600D explicit backend=sglang is accepted', msg || 'no throw');
  }
  {
    const { run } = build({
      model_path: '/models/m', backend: 'atom', expected_gfx: 'gfx1201', expected_target: 'r9600d',
      expected_device_name: 'AMD Radeon AI PRO R9600D', expected_physical_cu_count: 48,
    }, { stopAtFirstPhase: true });
    let msg = '';
    try { await run(); } catch (error) { msg = error.message; }
    ok(/R9600D E2E is vLLM or SGLang only \(got backend=atom\)/.test(msg),
      'R9600D explicit backend=atom fails closed', msg || 'no throw');
  }
  {
    const { run } = build({ kernel_path: '/tmp/k', expected_gfx: 'gfx950', expected_target: 'r9600d' });
    let msg = '';
    try { await run(); } catch (error) { msg = error.message; }
    ok(/expected_target=r9600d requires expected_gfx=gfx1201/.test(msg), 'R9600D wrong ISA is rejected', msg);
  }

  {
    const { run, trace } = build({
      kernel_path: '/tmp/k', expected_gfx: 'gfx1201', expected_target: 'r9600d',
      expected_device_name: 'AMD Radeon AI PRO R9600D', expected_physical_cu_count: 48,
    });
    await run();
    const forwarded = (trace.workflowCalls[0] || {}).args || {};
    ok(forwarded.expected_target === 'r9600d', 'R9600D kernel handoff preserves product');
    ok(forwarded.expected_gfx === 'gfx1201', 'R9600D kernel handoff preserves ISA');
    ok(forwarded.expected_device_name === 'AMD Radeon AI PRO R9600D', 'R9600D kernel handoff preserves name');
    ok(forwarded.expected_physical_cu_count === 48, 'R9600D kernel handoff preserves 48 CUs');
    ok(forwarded.use_learned_kb === 'false' && forwarded.use_expert_skills === 'false', 'R9600D kernel handoff isolates CDNA knowledge');
    ok(forwarded.perf_knowledge_dir === '' && forwarded.warm_start === 'off', 'R9600D kernel handoff disables CDNA knowledge and warm start');
  }

  console.log('\n# D. serving backend policy (R9700 serves vLLM or SGLang, nothing else)');
  {
    // SGLang runs on R9700 through Magpie's sglang_gfx12.sh; reaching the probe stop proves the guard let it pass.
    const { run } = build({ model_path: '/models/m', backend: 'sglang', ...R9700 },
      { stopAtFirstPhase: true });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(msg === PROBE_STOP, 'explicit backend=sglang is allowed on R9700', msg || 'no throw');
  }
  {
    // ATOM is an Instinct-only backend; the guard must reject every backend but vllm and sglang.
    const { run } = build({ model_path: '/models/m', backend: 'atom', ...R9700 },
      { stopAtFirstPhase: true });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(/R9700 E2E is vLLM or SGLang only \(got backend=atom\)/.test(msg), 'explicit backend=atom fails closed',
      msg || 'no throw');
  }
  {
    // No backend passed: the default must be vllm, NOT the global sglang default. If it defaulted to
    // sglang the guard above would fire; reaching the probe stop proves it did not.
    const { run } = build({ model_path: '/models/m', ...R9700 }, { stopAtFirstPhase: true });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(msg === PROBE_STOP, 'R9700 default backend is vllm, not sglang', msg || 'no throw');
  }
  {
    // CDNA is unaffected: sglang remains the default and is allowed.
    const { run } = build({
      model_path: '/models/m', expected_gfx: 'gfx950', expected_target: 'unknown',
    }, { stopAtFirstPhase: true });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(msg === PROBE_STOP, 'CDNA sglang default still accepted', msg || 'no throw');
  }
  {
    const { run } = build({
      model_path: '/models/m', expected_gfx: 'gfx1201', expected_target: 'unknown',
    }, { stopAtFirstPhase: true });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(/not confirmed as one of r9700\/r9600d/.test(msg),
      'unknown gfx1201 product fails before serving policy', msg || 'no throw');
  }
  {
    // gfx1200 is rejected by the CI image selector and kernel_lane.js; without the same guard here
    // it would be accepted as a CDNA-shaped run (SGLang, learned KB, tuning skillset).
    const { run, trace } = build({
      model_path: '/models/m', expected_gfx: 'gfx1200', expected_target: 'unknown',
    }, { stopAtFirstPhase: true });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(/gfx1200 is not supported/.test(msg),
      'gfx1200 E2E fails before backend/knowledge policy', msg || 'no throw');
    ok(trace.phases.length === 0, 'gfx1200 E2E enters no phase', JSON.stringify(trace.phases));
  }
  {
    const { run, trace } = build({
      kernel_path: '/tmp/k', expected_gfx: 'gfx1200', expected_target: 'unknown',
    });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(/gfx1200 is not supported/.test(msg), 'gfx1200 pass-through is rejected', msg || 'no throw');
    ok(trace.workflowCalls.length === 0, 'gfx1200 pass-through never reaches the kernel layer',
      `n=${trace.workflowCalls.length}`);
  }
  {
    const { run } = build({ model_path: '/models/m' }, { stopAtFirstPhase: true });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(/requires structured GPU identity/.test(msg),
      'model-mode direct entry fails without early identity', msg || 'no throw');
  }

  console.log('\n# E. the advertised target matches what the code enforces');
  {
    const meta = BODY.slice(0, BODY.indexOf('};'));
    ok(/Radeon AI PRO R9700/.test(meta), 'meta names the validated product, not bare gfx1201');
    ok(/vLLM or SGLang only/i.test(meta), 'meta states the R9700 backend constraint');
    const kernelLane = fs.readFileSync(path.join(GEAK_ROOT, 'kernel_workflow/kernel_lane.js'), 'utf8');
    ok(/expected_gfx/.test(kernelLane), 'the lane worker accepts the identity e2e forwards');
  }

  console.log('\n# F. effective role inputs isolate E2E learned knowledge and matrix-core guidance');
  {
    const { run, trace } = build(
      { model_path: '/models/m', ...R9700 },
      {
        stopAtPhase: 2,
        setupIdentity: {
          gfx: 'gfx1201', target: 'r9700',
          name: 'AMD Radeon AI PRO R9700', cu: 64,
        },
      },
    );
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(msg === PROBE_STOP, 'R9700 setup reached the next phase', msg || 'no throw');
    const directorPrompt = (trace.agentPrompts.find((p) => p.label === 'director:setup') || {}).prompt || '';
    ok(/E2E_LEARNED_KB: off/.test(directorPrompt),
      'effective R9700 role inputs disable the E2E learned KB', directorPrompt.slice(-500));
  }
  {
    const { run, trace } = build(
      {
        model_path: '/models/m', backend: 'sglang',
        expected_gfx: 'gfx950', expected_target: 'unknown',
      },
      {
        stopAtPhase: 2,
        setupIdentity: {
          gfx: 'gfx950', target: 'unknown',
          name: 'AMD Instinct MI355X', cu: 256,
        },
      },
    );
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(msg === PROBE_STOP, 'CDNA setup reached the next phase', msg || 'no throw');
    const directorPrompt = (trace.agentPrompts.find((p) => p.label === 'director:setup') || {}).prompt || '';
    ok(/E2E_LEARNED_KB: on/.test(directorPrompt),
      'effective CDNA role inputs preserve the E2E learned KB', directorPrompt.slice(-500));
  }
  {
    ok(!/one fp8 MFMA/.test(BODY), 'R9700-reachable graph/head prompts have no hard-coded fp8 MFMA');
    ok(/MATRIX_CORE_NAME = GPU_FAMILY\.matrixCore/.test(BODY),
      'matrix-core guidance is architecture-aware');
    for (const role of ['op_benchmarker.md', 'system_architect.md', 'config_tuner.md']) {
      const text = fs.readFileSync(path.join(E2E_DIR, 'roles', role), 'utf8');
      ok(/E2E_LEARNED_KB=off/.test(text), `${role} honors the learned-KB off switch`);
    }
    for (const knowledge of ['backend_playbook.md', 'gemm_attention_backends.md']) {
      const text = fs.readFileSync(path.join(E2E_DIR, 'knowledge', knowledge), 'utf8');
      ok(/E2E_LEARNED_KB=off/.test(text),
        `${knowledge} does not bypass the learned-KB off switch`);
    }
  }

  console.log('\n# G. RDNA 3.5 (gfx115x), from the ISA alone: isolation, vLLM, fp8 wording, ARCH_CONSTRAINTS');
  {
    // gfx1151 has no product key (it ships as the 8060S, 8050S and 8040S); rocminfo gives it an
    // empty marketing name. A bare gfx1150 must isolate too, without an invented product.
    const HALO = {
      expected_gfx: 'gfx1151', expected_target: 'unknown',
      expected_device_name: '', expected_physical_cu_count: 40,
    };
    // A kernel pass-through starts no server, so its backend is not checked.
    for (const identity of [HALO, { expected_gfx: 'gfx1150' }]) {
      const { run, trace } = build({ kernel_path: '/tmp/k', backend: 'sglang', ...identity });
      await run();
      const a = (trace.workflowCalls[0] || {}).args || {};
      ok(a.use_learned_kb === 'false' && a.use_expert_skills === 'false' && a.perf_knowledge_dir === ''
        && a.warm_start === 'off', `${identity.expected_gfx} lane isolated`, JSON.stringify(a));
      ok(a.expected_target === identity.expected_target, `${identity.expected_gfx} product forwarded as given`,
        JSON.stringify(a.expected_target));
    }
    const { run, trace } = build({ model_path: '/models/m', ...HALO }, {
      stopAtPhase: 2, setupIdentity: { gfx: 'gfx1151', target: 'unknown', name: '', cu: 40 },
    });
    let msg = '';
    try { await run(); } catch (e) { msg = e.message; }
    ok(msg === PROBE_STOP, 'gfx1151 setup reached the next phase', msg || 'no throw');
    const directorPrompt = (trace.agentPrompts.find((p) => p.label === 'director:setup') || {}).prompt || '';
    ok(/E2E_LEARNED_KB: off/.test(directorPrompt), 'gfx1151 role inputs disable the E2E learned KB');
    ok(/BACKEND=vllm/.test(directorPrompt), 'gfx1151 defaults to vllm');
    const refused = build({ model_path: '/models/m', backend: 'sglang', ...HALO }, { stopAtFirstPhase: true });
    let refusal = '';
    try { await refused.run(); } catch (e) { refusal = e.message; }
    ok(/gfx1151 E2E is vllm\/hip_ep-only \(got backend=sglang\)/.test(refusal), 'gfx1151 refuses sglang', refusal || 'no throw');
    // hip-ep is the second serving backend validated on this family (scripts/adapters/hip_ep.sh):
    // an ONNX Runtime EP that runs a batch benchmark, so it joins the allowlist and nothing else does.
    {
      const { run: runHipEp, trace: t } = build({ model_path: '/models/m', backend: 'hip_ep', ...HALO }, {
        stopAtPhase: 2, setupIdentity: { gfx: 'gfx1151', target: 'unknown', name: '', cu: 40 },
      });
      let m = '';
      try { await runHipEp(); } catch (e) { m = e.message; }
      ok(m === PROBE_STOP, 'gfx1151 accepts backend=hip_ep', m || 'no throw');
      const prompt = (t.agentPrompts.find((q) => q.label === 'director:setup') || {}).prompt || '';
      ok(/BACKEND=hip_ep/.test(prompt), 'the hip-ep backend reaches the director');
      ok(/roles\/_fragments\/hip_ep\.md/.test(prompt), 'a hip-ep run points the director at the fragment');
      const other = build({ model_path: '/models/m', backend: 'atom', ...HALO }, { stopAtFirstPhase: true });
      let m2 = '';
      try { await other.run(); } catch (e) { m2 = e.message; }
      ok(/gfx1151 E2E is vllm\/hip_ep-only \(got backend=atom\)/.test(m2), 'gfx1151 still refuses atom', m2 || 'no throw');
    }
    // The fused-fp8 prompts, rendered: gfx115x has no fp8 matrix instruction; every other family
    // keeps its words. fp8 meets the core name only in FP8_MMA, so a new site cannot skip it.
    const probe = BODY.replace(/(\nconst GRAPH_REQ = [\s\S]*?\n\) : '';\n)/, '$1return { GRAPH_REQ, FP8_MMA };\n');
    for (const [identity, words] of [[HALO, 'fp8-weight (upcast in registers)'], [R9700, 'fp8 WMMA'],
      [{ expected_gfx: 'gfx950', expected_target: 'unknown' }, 'fp8 MFMA']]) {
      const r = await build({ model_path: '/models/m', backend: 'vllm', ...identity }, { body: probe }).run();
      ok(r && r.FP8_MMA === words && r.GRAPH_REQ.includes(`fused quant (one ${words}, kill the dequant)`),
        `${identity.expected_gfx} fused-fp8 prompts say "${words}"`, r && r.FP8_MMA);
    }
    ok((BODY.match(/fp8 \$\{MATRIX_CORE_NAME\}/g) || []).length === 1, 'fp8 meets the core name only in FP8_MMA');
    // Every E2E role prompt on gfx115x carries ARCH_CONSTRAINTS (so do the three hand-built DEEP
    // prompts); R9700 and Instinct prompts get none.
    const rolePrompts = async (identity) => {
      const { run, trace } = build({ model_path: '/models/m', ...identity }, { setupIdentity: {
        gfx: identity.expected_gfx, target: identity.expected_target,
        name: identity.expected_device_name, cu: identity.expected_physical_cu_count,
      } });
      try { await run(); } catch (e) { /* the stubbed flow ends wherever it ends */ }
      return trace.agentPrompts.filter((p) => /E2E_LEARNED_KB: (on|off)/.test(p.prompt || ''));
    };
    const halo = await rolePrompts(HALO);
    const roles = new Set(halo.map((p) => p.label)).size;
    ok(roles >= 5 && halo.every((p) => p.prompt.includes('ARCH_CONSTRAINTS: gfx1151: WMMA and wave32')),
      `every gfx1151 role prompt carries ARCH_CONSTRAINTS (${halo.length} prompts, ${roles} roles)`);
    ok((BODY.match(/\$\{DEEP_ARCH_NOTE\}/g) || []).length === 3, 'the three DEEP prompts splice in the note');
    for (const identity of [R9700, { expected_gfx: 'gfx950', expected_target: 'unknown',
      expected_device_name: 'AMD Instinct MI355X', expected_physical_cu_count: 256 }]) {
      const ps = await rolePrompts(identity);
      ok(ps.length > 0 && ps.every((p) => !p.prompt.includes('ARCH_CONSTRAINTS')),
        `no ${identity.expected_gfx} role prompt carries ARCH_CONSTRAINTS (${ps.length} prompts)`);
    }
  }

  console.log(failures === 0
    ? '\nPASS: E2E isolates R9700 lanes, leaves CDNA untouched, and fails closed on backends other than vLLM and SGLang.'
    : `\nFAILED: ${failures} assertion(s).`);
  process.exit(failures === 0 ? 0 : 1);
})();
