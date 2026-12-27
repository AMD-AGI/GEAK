#!/usr/bin/env node
// Copyright (c) [2026] Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// 0-GPU regression suite for AMD-AGI/GEAK#679 and Stage 3 review fixes:
//   - Sub-MIN_IMPROVE verified winners are retained in RETAINED_BEST, seeded into subsequent rounds
//     after .canonical_base is pinned, and promoted cleanly at loop exit.
//   - Shared commitCandidateToCanonical handles mid-loop and final commits uniformly: routed
//     timeouts, explicit false, and unconfirmed verdicts quarantine without running report/validate/KB.
//   - Final commit shell block guards cd/apply/--3way before staging/committing.
//   - Deep continuation persists STATE_DIR/best and STATE.json after final promotion without
//     duplicating insights/ledger, and resume restores bestSeen = cumulative.
//   - Deliverable emptiness uses measured final_patch_bytes/has_material_diff when reported; empty
//     deliverables return validation_status='no_patch_banked' (preserving 'flagged'), final_patch='',
//     and skip KB curation/write and E2E integration (even at noisy 1.01x).
//   - kb:write requires kbAccepted on greedy runs (preserving kb:cite and mega policy).
//   - KB citation became_winner credits strict advances only (independent of progress_delta).
//   - Integrator results lacking a usable patch_file cannot displace verified individuals.
//   - Bakeoff forwards explicit min_improve/progress_delta/candidate_floor/max_no_improve.
//   - 3-decimal progress and completion logs; CANDIDATE_FLOOR threaded to verify_engineer.
//
// Run:  node kernel_workflow/tests/test_min_improve_retention.js
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execSync, execFileSync, spawn, spawnSync } = require('child_process');

const ROOT = path.resolve(__dirname, '..', '..');
const LANE_PATH = path.join(ROOT, 'kernel_workflow', 'kernel_lane.js');
const DISP_PATH = path.join(ROOT, 'kernel_workflow', 'kernel_workflow.js');
const E2E_PATH = path.join(ROOT, 'e2e_workflow', 'e2e_workflow.js');
const stripExport = (s) => s.replace(/^[ \t]*export\s+(?=(const|let|var|function|class|async|default)\b)/gm, '');
const SRC = stripExport(fs.readFileSync(LANE_PATH, 'utf8'));
const DISP_SRC = stripExport(fs.readFileSync(DISP_PATH, 'utf8'));
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;

let failures = 0;
let passed = 0;
const ok = (cond, msg, detail) => {
  if (!cond) {
    console.error(`  FAIL: ${msg}${detail !== undefined ? ` -- ${detail}` : ''}`);
    failures++;
  } else {
    console.log(`  ok: ${msg}`);
    passed++;
  }
};

const E = '/x/eval';
const perCase = (s) => [
  { name: 'c1', baseline_ms: 1.0, optimized_ms: 1.0 / s, speedup: s },
  { name: 'c2', baseline_ms: 2.0, optimized_ms: 2.0 / s, speedup: s },
];

function extractInputJson(prompt, key) {
  const re = new RegExp(`^- ${key}: (.*)$`, 'm');
  const m = String(prompt || '').match(re);
  return m ? JSON.parse(m[1]) : undefined;
}

async function runScenario({
  args = {}, setup = {}, rounds = [],
  commitMid = { committed: true, current_best_diff: `${E}/best.diff` },
  commitFinal = { committed: true, current_best_diff: `${E}/best.diff` },
  commitRetry = null,
  persistFinal = undefined,
  routerBudget = undefined,
  onLabel = null,
  weight = undefined,
  integrate = null,
  verifyStatus = 'verified',
  engClaim = null,
  engModel = null,
  memory = null,
  validation = {},
  report = {},
  routeClassify = null,
  warmStartResolve = null,
}) {
  const calls = [];
  const logs = [];
  const phases = [];
  const speedById = new Map();
  for (const r of rounds) for (const d of (r.directions || [])) speedById.set(d.id, d.speedup);

  const handlers = [
    [/^director:setup$/, () => ({
      eval_dir: E, workspace: `${E}/workspace`, baseline_dir: `${E}/baseline`,
      kernel_name: 'k679', device_gfx: 'gfx950', device_target: 'mi355x', device_name: 'MI355X',
      physical_cu_count: 256, baseline_frozen: true, baseline_callable: 'm:f',
      gpu_requirement: { kind: 'single' },
      task_declaration: { required_gpu_count: null, ut_total_s: 0, evidence: [] },
      ...setup,
    })],
    [/^author:/, () => ({ authored: true, correctness: 'pass', baseline_ms: 1.0 })],
    [/^tech_lead:analyze$/, () => ({
      kernel_type: 'gemm', roadmap_summary: 'opt', candidate_directions: [],
      kk_operator: null, kk_language: null, kk_refs: [],
    })],
    [/^benchmark_engineer$/, () => ({
      commandment_path: `${E}/COMMANDMENT.md`, correctness_cmd: 'c', benchmark_cmd: 'b',
      baseline_per_case: [{ name: 'c1', baseline_ms: 1.0 }, { name: 'c2', baseline_ms: 2.0 }],
      baseline_geomean_ms: 1.4142, num_test_cases: 2, reliable: true,
    })],
    [/^route:classify /, (p, _m) => (typeof routeClassify === 'function' ? routeClassify(p)
      : { complexity: 'small', confidence: 1, scope_drift: false, risk_flag: 'none', action: 'continue' })],
    [/^warm_start:resolve$/, () => (warmStartResolve || { read_reason: 'empty', candidates: [] })],
    [/^warm_start:verify/, () => ({ status: 'verified', correctness: 'pass', verified_geomean: 1.1, per_case: perCase(1.1) })],
    [/^warm_start:adopt/, () => ({ committed: true, current_best_diff: `${E}/best.diff` })],
    [/^tech_lead:(re)?plan r(\d+)/, (_p, m) => {
      const spec = rounds[Number(m[2]) - 1];
      if (!spec || spec.stop || !spec.directions || !spec.directions.length) {
        return { stop: true, reasoning: 'done', directions: [] };
      }
      return {
        stop: false,
        reasoning: spec.reasoning || 'try lever',
        directions: spec.directions.map((d) => ({
          id: d.id, title: d.title || d.id, specialty: d.specialty || 'memory', prompt: d.prompt || 'p',
          ...(d.learned_refs ? { learned_refs: d.learned_refs } : {}),
        })),
      };
    }],
    [/^(eng|deep) ([^:]+):/, (p, m) => {
      const sp = engModel ? engModel(p, m[2]) : (engClaim != null ? engClaim : (speedById.get(m[2]) ?? 0));
      if (engModel) speedById.set(m[2], sp);
      return {
        engineer_id: m[2], status: 'ok', speedup_geomean: sp, speedup_arithmetic: sp,
        per_case: sp > 0 ? perCase(sp) : [], patch_file: `${E}/patches/${m[2]}.diff`,
        measurement_valid: true,
      };
    }],
    [/^verify (\S+)/, (p, m) => {
      const sp = speedById.get(m[1]) ?? 0;
      const st = typeof verifyStatus === 'function' ? verifyStatus(p, m[1], sp) : verifyStatus;
      return {
        status: st, correctness: 'pass', verified_geomean: sp,
        ...(weight !== undefined ? { verified_weighted: weight } : {}),
        verified_arithmetic: sp, per_case: sp > 0 ? perCase(sp) : [], graph_safe: 'yes',
      };
    }],
    [/^integrate r(\d+)$/, (p, m) => (typeof integrate === 'function' ? integrate(Number(m[1]), p)
      : (integrate || { attempted: false, conclusion: 'one winner', combos_tried: [] }))],
    [/^commit final retry$/, () => (typeof commitRetry === 'function' ? commitRetry('final')
      : (commitRetry || { committed: false, note: 'retry_failed' }))],
    [/^commit r(\d+) retry$/, (_p, m) => (typeof commitRetry === 'function' ? commitRetry(Number(m[1]))
      : (commitRetry || { committed: false, note: 'retry_failed' }))],
    [/^commit final$/, () => (typeof commitFinal === 'function' ? commitFinal() : commitFinal)],
    [/^commit r(\d+)$/, (_p, m) => (typeof commitMid === 'function' ? commitMid(Number(m[1])) : commitMid)],
    [/^state:persist final$/, (p) => (typeof persistFinal === 'function' ? persistFinal(p)
      : (persistFinal !== undefined ? persistFinal : { ok: true, state_dir: args.state_dir || '' }))],
    [/^tech_lead:memory r(\d+)$/, (p, m) => (typeof memory === 'function' ? memory(Number(m[1]), p)
      : (memory || (args.state_dir
          ? { insights: [], ledger: [], bottleneck_now: 'compute', state_persisted: true, state_generation: extractInputJson(p, 'STATE_GENERATION') }
          : { insights: [], ledger: [], bottleneck_now: 'compute' })))],
    [/^storage:reclaim/, () => ({ ok: true })],
    [/^tech_lead:report$/, () => ({
      final_speedup_geomean: 1.0, final_speedup_arithmetic: 1.0, rounds: rounds.length,
      budget_used: 0, report_path: `${E}/report.md`, final_patch: `${E}/final_patch.diff`,
      per_case: perCase(1.0),
      ...report,
    })],
    [/^director:validate$/, () => (validation === null ? null : {
      kernel_name: 'k679',
      director_verified_speedup_geomean: validation.geomean ?? 1.0,
      director_verified_speedup_arithmetic: validation.geomean ?? 1.0,
      validation_status: validation.status ?? 'accepted',
      correctness: validation.correctness ?? 'pass',
      timing_basis: 'clean',
      per_case: perCase(validation.geomean ?? 1.0),
      final_patch: `${E}/final_patch.diff`,
      ...(validation.final_patch_bytes !== undefined ? { final_patch_bytes: validation.final_patch_bytes } : {}),
      ...(validation.has_material_diff !== undefined ? { has_material_diff: validation.has_material_diff } : {}),
    })],
    [/^update_experience$/, () => ({ action: 'created', card_path: `${E}/card.md`, key: 'k679' })],
    [/^kb:cite$/, () => ({ filed: 1 })],
    [/^kb:write$/, () => ({ written: true, slug: 'k679' })],
  ];

  const agent = async (prompt, opts = {}) => {
    if (onLabel) onLabel(opts.label, opts);
    calls.push({ label: opts.label, phase: opts.phase, prompt });
    for (const [re, handler] of handlers) {
      const m = String(opts.label || '').match(re);
      if (m) return handler(prompt, m);
    }
    throw new Error(`unscripted agent: ${opts.label}`);
  };
  const parallel = (ts) => Promise.all(ts.map((t) => Promise.resolve().then(t).catch(() => null)));
  const pipeline = async (items, ...stages) => Promise.all((items || []).map(async (it, i) => {
    let prev = it;
    for (const st of stages) prev = await st(prev, it, i);
    return prev;
  }));
  const workflow = async () => null;
  const fullArgs = {
    kernel_path: '/k/task', workflow_dir: '/wf', exp_root: '/x/exp', budget: 12, gpu_ids: '0',
    agent_timeout_ms: 0, update_experience: 'off', use_learned_kb: 'false', warm_start: 'off',
    mode: 'optimize', ...args,
  };
  const fn = new AsyncFunction('agent', 'parallel', 'pipeline', 'phase', 'log', 'workflow', 'args', 'budget', SRC);
  const result = await fn(agent, parallel, pipeline, (p) => phases.push(p), (m) => logs.push(String(m)), workflow, fullArgs, routerBudget || {});
  const call = (label) => calls.find((c) => c.label === label);
  const labels = calls.map((c) => c.label);
  return { result, calls, labels, logs, phases, call };
}

(async () => {
  console.log('\n# 1. Occurrence 1: sub-2% gains stay alive, seed later rounds, promote at exit, 3-decimal logs');
  {
    const run = await runScenario({
      rounds: [
        { directions: [{ id: 'r1_d0', speedup: 1.0303 }] },
        { directions: [{ id: 'r2_d1', speedup: 1.0375 }] },
        { directions: [{ id: 'r3_d0', speedup: 1.0377 }] },
        { directions: [{ id: 'r4_d0', speedup: 1.0450 }] },
        { stop: true },
      ],
      validation: { geomean: 1.045, status: 'accepted' },
    });
    const reportCall = run.call('tech_lead:report');
    const finalWinner = extractInputJson(reportCall.prompt, 'FINAL_WINNER');
    ok(run.labels.includes('tech_lead:plan r4') && run.labels.includes('tech_lead:plan r5') &&
       run.labels.includes('verify r4_d0'),
      'search dispatches plan r4, verify r4_d0, and plan r5', run.labels.filter((l) => /plan|verify/.test(l)).join(', '));
    ok(run.labels.includes('commit r1') && !run.labels.includes('commit r2') && !run.labels.includes('commit r4'),
      'mid-loop commit respects MIN_IMPROVE');
    ok(run.call('commit final')?.prompt.includes(`${E}/round_4/engineer_0/best_patch.diff`),
      'post-loop commit final promotes r4_d0');
    ok(finalWinner?.id === 'r4_d0' && finalWinner.geomean === 1.045 &&
       extractInputJson(reportCall.prompt, 'CUMULATIVE_SPEEDUP') === 1.045,
      'report receives r4_d0 as FINAL_WINNER and CUMULATIVE_SPEEDUP=1.045');
    ok(run.result.warm_start.rounds_committed === 2 && run.result.validation_status === 'accepted' &&
       run.result.best_unbanked_candidate === undefined && run.result.final_patch === `${E}/final_patch.diff`,
      'promoted run reports accepted, rounds_committed=2, deployable final_patch');
    ok(run.logs.includes('Round 1 done. winner=engineer r1_d0 1.030x, cumulative=1.030x, noImprove=0') &&
       run.logs.includes('Round 2 done. winner=engineer r2_d1 1.038x, cumulative=1.030x, bestSeen=1.038x, noImprove=0') &&
       run.logs.some((l) => l.startsWith('COMPLETE. k679: verified geomean 1.045x (status accepted)')),
      'progress and COMPLETE logs use exact 3-decimal formatting');
  }

  console.log('\n# 2. P0 Finding #1: routed final and mid-loop commit quarantine across all receipt classes');
  {
    const mkTimeout = () => () => new Promise(() => {});
    const receiptCases = [
      ['ok', { committed: true, current_best_diff: `${E}/best.diff` }, null, 'accepted', false],
      ['explicit_false', { committed: false, note: 'conflict' }, null, 'failed', true],
      ['no_verdict', {}, {}, 'failed', true],
      ['timeout', mkTimeout(), null, 'failed', true],
    ];
    for (const [name, receipt, retry, expectStatus, expectQuarantine] of receiptCases) {
      for (const series of [[1.019], [1.0303, 1.0375]]) {
        const s = await runScenario({
          args: { routing: true, agent_timeout_ms: 30, update_experience: 'on' },
          rounds: series.map((sp, i) => ({ directions: [{ id: `d${i + 1}`, speedup: sp }] })),
          commitMid: series.length === 1 ? receipt : { committed: true, current_best_diff: `${E}/best.diff` },
          commitFinal: receipt,
          commitRetry: retry,
          validation: { geomean: series.length > 1 ? 1.0303 : 1.01 },
        });
        const tag = `${name} [${series.join(',')}]`;
        const auditEvents = s.result.routing.audit.filter((e) => e.event.startsWith('commit_')).map((e) => e.event);
        ok(s.result.validation_status === expectStatus && !!s.result.commit_failure?.quarantined === expectQuarantine,
          `routed final ${tag}: status=${expectStatus} quarantined=${expectQuarantine}`,
          JSON.stringify({ vs: s.result.validation_status, stop: s.result.stopped_by, auditEvents }));
        if (expectQuarantine) {
          ok(!s.call('tech_lead:report') && !s.call('director:validate') && !s.call('update_experience') && !s.call('kb:write'),
            `routed final ${tag}: NEVER dispatches report/validate/KB on quarantined workspace`,
            s.labels.filter((l) => /report|validate|update_experience|kb:write/.test(l)).join(','));
          ok(!!s.result.commit_failure?.dispatch_id && !!s.result.retained_candidate?.verified_patch &&
             auditEvents.includes('commit_outcome') &&
             (name === 'explicit_false' ? auditEvents.includes('commit_failed') : auditEvents.includes('commit_retain')),
            `routed final ${tag}: records actual dispatch_id, retained_candidate, and commit audit`);
          if (name === 'timeout') {
            ok(!s.labels.includes('commit final retry'), `routed final ${tag}: timeout launches NO second writer`);
          }
          if (name === 'no_verdict') {
            ok(s.labels.includes('commit final retry') && auditEvents.includes('commit_retry') &&
               s.call('commit final retry').prompt.includes('status --porcelain'),
              `routed final ${tag}: terminated no-verdict retries once with cleanliness gate before quarantining`);
          }
        }
      }
    }
    // Router-skipped initial commit and skipped retry under both sonnet and p1 deciders (Finding #9).
    for (const decider of ['sonnet', 'p1']) {
      let spentSkip = 0;
      const skipRes = await runScenario({
        args: { routing: true, route_decider: decider, route_max_output_tokens: 10, update_experience: 'on' },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
        routerBudget: { spent: () => spentSkip },
        onLabel: (l) => { if (l.startsWith('verify ')) spentSkip = 100; },
        validation: { geomean: 1.01 },
      });
      const skipAudit = skipRes.result.routing.audit.filter((e) => e.scope === 'commit' || e.event === 'commit_skipped');
      ok(skipRes.result.validation_status === 'no_patch_banked' && !skipRes.result.commit_failure &&
         skipRes.result.best_unbanked_candidate?.promotion_error === 'commit_skipped_by_router' &&
         !skipRes.labels.includes('commit final') &&
         skipAudit.some((e) => e.event === 'commit_skipped') &&
         !skipAudit.some((e) => /outcome/.test(e.event)),
        `router-skipped final commit (${decider}): clean skip audit with zero fake outcome events`,
        JSON.stringify({ vs: skipRes.result.validation_status, skipAudit }));

      let spentRetry = 0;
      const skipRetry = await runScenario({
        args: { routing: true, route_decider: decider, route_max_output_tokens: 10, update_experience: 'on' },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
        commitFinal: {},
        routerBudget: { spent: () => spentRetry },
        onLabel: (l) => { if (l === 'commit final') spentRetry = 100; },
      });
      const srAudit = skipRetry.result.routing.audit.filter((e) => e.label === 'commit final retry' || e.event === 'commit_retry_skipped');
      const initDid = skipRetry.result.llm_timeline.events.find((e) => e.label === 'commit final')?.dispatch_id;
      ok(skipRetry.result.stopped_by === 'commit_ambiguous_quarantine' &&
         skipRetry.result.commit_failure?.reason === 'commit_retry_skipped' &&
         !!initDid && skipRetry.result.commit_failure?.dispatch_id === initDid &&
         skipRetry.result.commit_failure?.receipt_ref?.scope === 'commit final' &&
         srAudit.some((e) => e.event === 'commit_retry_skipped') &&
         !srAudit.some((e) => /outcome/.test(e.event)),
        `skipped retry (${decider}): binds commit_failure.dispatch_id to initial writer with no fake outcome`,
        JSON.stringify({ cf: skipRetry.result.commit_failure, initDid, srAudit }));
    }
    // Transport rejections MUST NOT retry below commitCandidateToCanonical or launch overlapping writers (P0 #2).
    for (const routing of [true, false]) {
      for (const [tag, sp] of [['mid-loop', 1.03], ['final', 1.019]]) {
        for (const mode of ['reject_once', 'reject_always']) {
          let attempted = 0, live = 0, overlap = false, settle;
          const delayed = new Promise((r) => { settle = r; });
          const thrower = () => {
            attempted++;
            if (mode === 'reject_always' || attempted === 1) {
              live++;
              delayed.then(() => { live--; });
              throw new Error('lost transport');
            }
            if (live > 0) overlap = true;
            return { committed: true, current_best_diff: `${E}/best.diff` };
          };
          const s = await runScenario({
            args: { routing, agent_timeout_ms: 25, update_experience: 'on' },
            rounds: [{ directions: [{ id: 'd1', speedup: sp }] }],
            commitMid: thrower,
            commitFinal: thrower,
          });
          settle();
          ok(attempted === 1 && !overlap &&
             s.result.stopped_by === 'commit_ambiguous_quarantine' &&
             !s.call('tech_lead:report') && !s.call('director:validate') &&
             !s.call('update_experience') && !s.call('kb:write'),
            `transport ${mode} (${tag}, routing=${routing}): 1 attempt, zero overlap, immediate quarantine`,
            JSON.stringify({ attempted, overlap, stop: s.result.stopped_by, labels: s.labels }));
        }
      }
    }
    // Mid-loop routed timeout via shared helper also quarantines cleanly:
    const midTo = await runScenario({
      args: { routing: true, agent_timeout_ms: 30 },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.03 }] }],
      commitMid: () => new Promise(() => {}),
    });
    ok(midTo.result.stopped_by === 'commit_ambiguous_quarantine' && !midTo.call('tech_lead:report'),
      'shared helper preserves mid-loop routed timeout quarantine');
  }

  console.log('\n# 3. P1 Finding #2: final commit shell block guards cd and both applies + non-routed commit safety');
  {
    const s = await runScenario({ rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }] });
    const block = s.call('commit final').prompt.split('```bash\n')[1].split('\n```')[0];
    const tmpPre = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-cf-'));
    try {
      const stubApplyFail = block
        .replace(`cd '${E}/workspace'`, ':')
        .replace(`'${E}/.commit_pre_head_final'`, `'${tmpPre}/.commit_pre_head_final'`)
        .replace(new RegExp(`> '${E}/current_best\\.diff'`, 'g'), '> /dev/null')
        .replace(/\bgit\b/g, 'simulate_git');
      const procApply = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c',
        'PATH=/nonexistent; simulate_git() { printf "%s\\n" "$*" >&2; if [ "$1" = rev-parse ]; then echo deadbeef; return 0; fi; if [ "$1" = apply ]; then return 1; fi; return 0; }\n' + stubApplyFail],
        { encoding: 'utf8', env: {} });
      const calledApply = procApply.stderr.trim().split('\n');
      ok(procApply.status !== 0 && !calledApply.some((l) => /^(?:-c .* )?(add -A|commit -q|--no-pager diff)/.test(l)) &&
         procApply.stdout.includes('ROLLBACK_PROVEN=true'),
        'failing both applies exits non-zero, never stages/commits, resets to PRE_HEAD',
        JSON.stringify({ status: procApply.status, stdout: procApply.stdout, calledApply }));
    } finally { fs.rmSync(tmpPre, { recursive: true, force: true }); }
    const stubCdFail = block
      .replace(`cd '${E}/workspace'`, 'cd /nonexistent/dir/for_test')
      .replace(/\bgit\b/g, 'simulate_git');
    const procCd = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c',
      'simulate_git() { printf "GIT:%s\\n" "$*" >&2; return 0; }\n' + stubCdFail],
      { encoding: 'utf8', env: {} });
    ok(procCd.status !== 0 && !procCd.stderr.includes('GIT:'),
      'failing cd exits non-zero before running any git command',
      JSON.stringify({ status: procCd.status, stderr: procCd.stderr }));
    // Non-routed mid-loop explicit false MUST NOT advance cumulative or rounds_committed.
    const nrMidFail = await runScenario({
      rounds: [{ directions: [{ id: 'd1', speedup: 1.03 }] }],
      commitMid: { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'conflict' },
      commitFinal: { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'still_conflict' },
      validation: { geomean: 1.0, status: 'accepted' },
    });
    ok(nrMidFail.result.warm_start.rounds_committed === 0 &&
       nrMidFail.result.validation_status === 'no_patch_banked' &&
       nrMidFail.result.final_patch === '',
      'non-routed explicit failed mid-loop commit does not advance incumbent',
      JSON.stringify({ rc: nrMidFail.result.warm_start.rounds_committed, vs: nrMidFail.result.validation_status }));
    // Non-routed mid-loop AND final missing verdict quarantine instead of falling through (P0 #2).
    const nrMidNoVerdict = await runScenario({
      rounds: [{ directions: [{ id: 'd1', speedup: 1.03 }] }],
      commitMid: {},
    });
    ok(nrMidNoVerdict.result.stopped_by === 'commit_ambiguous_quarantine' &&
       !nrMidNoVerdict.call('commit final') && !nrMidNoVerdict.call('director:validate'),
      'non-routed mid-loop commit without verdict quarantines without launching commit final');
    const nrFinalNoVerdict = await runScenario({
      rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
      commitFinal: {},
    });
    ok(nrFinalNoVerdict.result.stopped_by === 'commit_ambiguous_quarantine' && !nrFinalNoVerdict.call('director:validate'),
      'non-routed final commit without verdict quarantines instead of validating uncertain tree');
  }

  console.log('\n# 4. P0 Finding #1 & P1 Finding #3: rendered RETAINED_BEST seed bash block + compounding');
  {
    const bases = [];
    const run = await runScenario({
      rounds: [0, 1, 2, 3, 4].map((i) => ({ directions: [{ id: `d${i + 1}`, speedup: 0 }] })),
      engModel: (prompt, id) => {
        const cs = extractInputJson(prompt, 'CANONICAL_STATE');
        const rb = extractInputJson(prompt, 'RETAINED_BEST');
        bases.push({ id, cum: cs.cumulative_speedup, rb: rb ? { round: rb.round, geomean: rb.geomean, patch: rb.patch } : null });
        if (id === 'd1') return 1.0303;
        const base = rb ? rb.geomean : cs.cumulative_speedup;
        return +(base + 0.0072).toFixed(4);
      },
      validation: { geomean: 1.0591, status: 'accepted' },
    });
    ok(bases[2].rb?.round === 2 && bases[2].rb.geomean === 1.0375 &&
       run.call('eng d3:memory').prompt.includes(`if git apply '${E}/round_2/engineer_0/best_patch.diff'`),
      'R3 receives RETAINED_BEST from R2 and seeds workspace after pinning .canonical_base',
      JSON.stringify(bases));
    ok(run.labels.includes('commit r4') && run.call('commit final')?.prompt.includes(`${E}/round_5/engineer_0/best_patch.diff`) &&
       extractInputJson(run.call('tech_lead:report').prompt, 'CUMULATIVE_SPEEDUP') === 1.0591,
      'compounding across uncommitted small wins reaches R4 mid-loop commit and R5 1.0591x exit promotion',
      JSON.stringify({ labels: run.labels.filter((l) => l.startsWith('commit')), bases }));

    // Execute the ACTUAL rendered retained-seed bash block under controlled setup failures.
    const seedBlock = run.call('eng d3:memory').prompt.split('```bash\n')[1].split('\n```')[0];
    for (const failAt of ['materialize', 'cd', 'init', 'rev-parse']) {
      const stub = seedBlock
        .replace(new RegExp(`> '${E}/round_3/engineer_0/\\.canonical_base'`, 'g'), '> /dev/null')
        .replace(/\bgit\b/g, 'simulate_git');
      const funcs = `PATH=/nonexistent
mkdir(){ :; }
bash(){ [ "$fail" != materialize ]; }
cd(){ [ "$fail" != cd ]; }
cat(){ echo PIN; }
simulate_git(){ printf "GIT:%s\\n" "$*" >&2; if [ "$fail" = "$1" ]; then return 1; fi; if [ "$1" = rev-parse ]; then echo PIN; fi; return 0; }
`;
      const r = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', funcs + stub],
        { env: { fail: failAt }, encoding: 'utf8' });
      const gitCalls = r.stderr.split('\n').filter((l) => l.startsWith('GIT:'));
      ok(r.status !== 0 && !gitCalls.some((l) => /^GIT:(apply|reset)/.test(l) || l.includes('seed retained')),
        `rendered seed block aborts on failed ${failAt} before apply/add/commit/reset`,
        JSON.stringify({ status: r.status, gitCalls }));
    }

    // Apostrophe path syntax check on both rendered eng seed and commit final blocks.
    const weird = await runScenario({
      setup: { eval_dir: "/x/Joe's cases", workspace: "/x/Joe's cases/workspace" },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }, { directions: [{ id: 'd2', speedup: 1.0195 }] }],
    });
    for (const lbl of ['eng d2:memory', 'commit final']) {
      const snippet = weird.call(lbl).prompt.split('```bash\n')[1].split('\n```')[0];
      const r = spawnSync('/bin/bash', ['--noprofile', '--norc', '-n'], { input: snippet, encoding: 'utf8', env: {} });
      ok(r.status === 0, `apostrophe paths parse cleanly under bash -n in ${lbl}`, r.stderr);
    }

    // Real-git happy + rollback checks executing the ACTUAL rendered seed bash block (no hand-written clone).
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-seed-'));
    try {
      const sh = (cmd, cwd) => execSync(cmd, { cwd, stdio: ['ignore', 'pipe', 'pipe'], env: {
        ...process.env, GIT_CONFIG_GLOBAL: '/dev/null', GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t',
        GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@t' } }).toString();
      const wfDir = path.join(tmp, 'wf');
      fs.mkdirSync(path.join(wfDir, 'scripts'), { recursive: true });
      fs.writeFileSync(path.join(wfDir, 'scripts', 'materialize_workspace.sh'),
        '#!/usr/bin/env bash\nset -euo pipefail\nsrc="" dst=""\nwhile [ $# -gt 0 ]; do case "$1" in --src) src="$2"; shift 2;; --dst) dst="$2"; shift 2;; --shared-root) shift 2;; *) shift 1;; esac; done\nmkdir -p "$dst"\ncp -r "$src"/. "$dst"/\nchmod -R u+w "$dst"\nrm -rf "$dst/.git"\n');
      fs.chmodSync(path.join(wfDir, 'scripts', 'materialize_workspace.sh'), 0o755);

      const ev = path.join(tmp, 'eval');
      const canon = path.join(ev, 'workspace');
      fs.mkdirSync(canon, { recursive: true });
      fs.writeFileSync(path.join(canon, 'k.py'), 'def f():\n    return 1\n');
      sh('git init -q && git add -A && git commit -qm r1', canon);

      const mkPatch = (name, content) => {
        const ws = path.join(tmp, name);
        fs.mkdirSync(ws, { recursive: true });
        fs.copyFileSync(path.join(canon, 'k.py'), path.join(ws, 'k.py'));
        sh('git init -q && git add -A && git commit -qm b', ws);
        fs.writeFileSync(path.join(ws, 'k.py'), content);
        const p = path.join(ev, 'round_1', 'engineer_0', 'best_patch.diff');
        fs.mkdirSync(path.dirname(p), { recursive: true });
        fs.writeFileSync(p, sh('git diff', ws));
      };

      mkPatch('r1p', 'def f():\n    x = 2  # r2\n    return x\n');
      const realRun = await runScenario({
        args: { workflow_dir: wfDir },
        setup: { eval_dir: ev, workspace: canon },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }, { directions: [{ id: 'd2', speedup: 1.020 }] }],
      });
      const realSeed = realRun.call('eng d2:memory').prompt.split('```bash\n')[1].split('\n```')[0];
      const execOk = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', realSeed], { encoding: 'utf8' });
      const d2Ws = path.join(ev, 'round_2', 'engineer_0', 'workspace');
      const d2Base = path.join(ev, 'round_2', 'engineer_0', '.canonical_base');
      ok(execOk.status === 0 && sh('git log -1 --format=%s', d2Ws).includes('seed retained r1') &&
         fs.readFileSync(path.join(d2Ws, 'k.py'), 'utf8').includes('x = 2  # r2'),
        'real rendered seed block commits retained r1 patch after pinning .canonical_base',
        JSON.stringify({ status: execOk.status, stderr: execOk.stderr }));
      fs.writeFileSync(path.join(d2Ws, 'k.py'), 'def f():\n    x = 3  # r2+r3\n    return x\n');
      const r3Patch = path.join(tmp, 'r3.diff');
      fs.writeFileSync(r3Patch, sh(`git diff "$(cat '${d2Base}')"`, d2Ws));
      sh(`git apply '${r3Patch}'`, canon);
      ok(fs.readFileSync(path.join(canon, 'k.py'), 'utf8').includes('x = 3  # r2+r3'),
        'base-dependent patch from real rendered seed block applies cleanly to R1 canonical');

      // Conflicting retained patch rolls back cleanly to PIN_HEAD.
      const evBad = path.join(tmp, 'eval_bad');
      const canonBad = path.join(evBad, 'workspace');
      fs.mkdirSync(canonBad, { recursive: true });
      fs.writeFileSync(path.join(canonBad, 'k.py'), 'def f():\n    return 999  # diverged\n');
      sh('git init -q && git add -A && git commit -qm r1', canonBad);
      const badPatch = path.join(evBad, 'round_1', 'engineer_0', 'best_patch.diff');
      fs.mkdirSync(path.dirname(badPatch), { recursive: true });
      fs.copyFileSync(path.join(ev, 'round_1', 'engineer_0', 'best_patch.diff'), badPatch);
      const badRun = await runScenario({
        args: { workflow_dir: wfDir },
        setup: { eval_dir: evBad, workspace: canonBad },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }, { directions: [{ id: 'd2', speedup: 1.020 }] }],
      });
      const badSeed = badRun.call('eng d2:memory').prompt.split('```bash\n')[1].split('\n```')[0];
      const execBad = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', badSeed], { encoding: 'utf8' });
      const badWs = path.join(evBad, 'round_2', 'engineer_0', 'workspace');
      const badBase = fs.readFileSync(path.join(evBad, 'round_2', 'engineer_0', '.canonical_base'), 'utf8').trim();
      ok(execBad.status === 0 && sh('git rev-parse HEAD', badWs).trim() === badBase &&
         sh('git status --porcelain', badWs).trim() === '' &&
         fs.readFileSync(path.join(badWs, 'k.py'), 'utf8').includes('return 999  # diverged'),
        'real rendered seed block rolls back cleanly to PIN_HEAD when retained apply conflicts',
        JSON.stringify({ status: execBad.status, stderr: execBad.stderr }));
      // Dirty-tree rollback check: simulate a --3way conflict that leaves conflict markers before failing.
      fs.rmSync(badWs, { recursive: true, force: true });
      const dirtySeed = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c',
        'git(){ if [ "$1" = apply ] && [ "${2:-}" = --3way ]; then printf "<<<<<<< ours\\n" >> k.py; return 1; fi; command git "$@"; }\n' + badSeed],
        { encoding: 'utf8' });
      ok(dirtySeed.status === 0 && sh('git status --porcelain', badWs).trim() === '' &&
         !fs.readFileSync(path.join(badWs, 'k.py'), 'utf8').includes('<<<<<<< ours'),
        'real rendered seed block resets dirty conflict markers back to PIN_HEAD',
        JSON.stringify({ status: dirtySeed.status, stderr: dirtySeed.stderr }));
    } finally { fs.rmSync(tmp, { recursive: true, force: true }); }
  }

  console.log('\n# 5. P1 Findings #3, #4, #8: state:persist final, resume waves, cross-record evidence, replay');
  {
    for (const [label, extra] of [['normal', {}], ['fast_mode', { fast_mode: true, budget: 1 }]]) {
      const w1 = await runScenario({
        args: { state_dir: '/state', ...extra },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
        memory: { insights: ['i1'], ledger: [{ direction: 'd1', verdict: 'partial' }], state_persisted: true, state_generation: 1 },
        validation: { geomean: 1.019, status: 'accepted', final_patch_bytes: 120, has_material_diff: true },
      });
      const persist = w1.call('state:persist final');
      ok(!!persist && persist.prompt.includes('"cumulative":1.019') &&
         persist.prompt.includes('publish_state.sh') && persist.prompt.includes("--state-dir '/state'"),
        `deep ${label}: state:persist final writes promoted 1.019x state via publish_state.sh`);
      if (label === 'normal') {
        const jsonLine = persist.prompt.match(/GEAK_STATE_JSON_EOF\n?|\n([^\n]+)\nGEAK_STATE_JSON_EOF/)?.[1] ||
          persist.prompt.match(/GEAK_STATE_JSON_EOF' > "[^"]+"\n([^\n]+)\nGEAK_STATE_JSON_EOF/)[1];
        const saved = JSON.parse(jsonLine);
        ok(saved.insights.length === 1 && saved.ledger.length === 1 && saved.best_per_case.length === 2 &&
           saved.last_round === 1 && saved.state_generation >= 1 && w1.result.state_persist?.ok === true,
          'state:persist final saves last_round=1 and state_generation without duplicating insights or ledger entries', jsonLine);
      }
    }
    // Execute the REAL rendered state:persist final bash block via publish_state.sh (happy, failed mv,
    // stale-generation race, STATE.json directory rejection, and raw tech_lead.md block).
    const tmpSt = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-state-'));
    try {
      const wfDir = path.join(tmpSt, 'wf'), ev = path.join(tmpSt, 'eval'), stDir = path.join(tmpSt, 'state');
      const canon = path.join(ev, 'workspace');
      fs.mkdirSync(path.join(wfDir, 'scripts'), { recursive: true });
      fs.mkdirSync(canon, { recursive: true });
      fs.mkdirSync(path.join(stDir, 'best'), { recursive: true });
      fs.copyFileSync(path.join(ROOT, 'kernel_workflow', 'scripts', 'publish_state.sh'),
        path.join(wfDir, 'scripts', 'publish_state.sh'));
      fs.chmodSync(path.join(wfDir, 'scripts', 'publish_state.sh'), 0o755);
      fs.writeFileSync(path.join(wfDir, 'scripts', 'materialize_workspace.sh'),
        '#!/usr/bin/env bash\nset -euo pipefail\nsrc="" dst=""\nwhile [ $# -gt 0 ]; do case "$1" in --src) src="$2"; shift 2;; --dst) dst="$2"; shift 2;; --shared-root) shift 2;; *) shift 1;; esac; done\nmkdir -p "$dst"\ncp -r "$src"/. "$dst"/\n');
      fs.chmodSync(path.join(wfDir, 'scripts', 'materialize_workspace.sh'), 0o755);
      fs.writeFileSync(path.join(wfDir, 'scripts', 'reclaim_eval_artifacts.sh'), '#!/usr/bin/env bash\nexit 0\n');
      fs.chmodSync(path.join(wfDir, 'scripts', 'reclaim_eval_artifacts.sh'), 0o755);
      fs.writeFileSync(path.join(stDir, 'best', 'k.py'), 'v0\n');
      fs.writeFileSync(path.join(stDir, 'STATE.json'), JSON.stringify({ cumulative: 1.0 }));
      fs.writeFileSync(path.join(canon, 'k.py'), 'v1_promoted\n');

      const w1Real = await runScenario({
        args: { workflow_dir: wfDir, state_dir: stDir, fast_mode: true, budget: 1 },
        setup: { eval_dir: ev, workspace: canon },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
        validation: { geomean: 1.019, status: 'accepted', final_patch_bytes: 64, has_material_diff: true },
      });
      const persistBlock = w1Real.call('state:persist final').prompt.split('```bash\n')[1].split('\n```')[0];
      // Failing os.rename(best, old) must fail closed without nesting, leaving stale marker, or updating STATE.json.
      const scDir = path.join(tmpSt, 'sc_fail_rename');
      fs.mkdirSync(scDir, { recursive: true });
      fs.writeFileSync(path.join(scDir, 'sitecustomize.py'),
        'import os\n_orig = os.rename\n' +
        'def _rn(s, d):\n' +
        '    if s == os.environ.get("FAIL_RENAME_SRC"): raise OSError("forced rename failure")\n' +
        '    return _orig(s, d)\n' +
        'os.rename = _rn\n');
      const failMv = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', persistBlock],
        { encoding: 'utf8', env: { ...process.env, PYTHONPATH: scDir, FAIL_RENAME_SRC: path.join(stDir, 'best') } });
      ok(failMv.status !== 0 && fs.readFileSync(path.join(stDir, 'best', 'k.py'), 'utf8') === 'v0\n' &&
         JSON.parse(fs.readFileSync(path.join(stDir, 'STATE.json'), 'utf8')).cumulative === 1.0 &&
         !fs.existsSync(path.join(stDir, '.legacy_best_backup')) &&
         !fs.readdirSync(path.join(stDir, 'best')).some((f) => f.startsWith('best.tmp_')),
        'real state:persist block fails closed on failed rename without nesting, marker, or advancing STATE.json',
        JSON.stringify({ status: failMv.status, stderr: failMv.stderr }));
      // Happy path replaces best/ and writes STATE.json atomically through current symlink.
      const okMv = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', persistBlock], { encoding: 'utf8' });
      const diskState = JSON.parse(fs.readFileSync(path.join(stDir, 'STATE.json'), 'utf8'));
      ok(okMv.status === 0 && fs.lstatSync(path.join(stDir, 'current')).isSymbolicLink() &&
         fs.lstatSync(path.join(stDir, 'best')).isSymbolicLink() &&
         fs.lstatSync(path.join(stDir, 'STATE.json')).isSymbolicLink() &&
         fs.readFileSync(path.join(stDir, 'best', 'k.py'), 'utf8') === 'v1_promoted\n' &&
         diskState.cumulative === 1.019 && diskState.last_round === 1 && diskState.state_generation >= 1,
        'real state:persist block swaps best/ and STATE.json atomically via current symlink',
        JSON.stringify({ status: okMv.status, diskState, stderr: okMv.stderr }));
      // Delayed older writer (generation 1 <= 2) must be rejected without touching current/best/STATE.json.
      const stale = spawnSync('/bin/bash', [path.join(wfDir, 'scripts', 'publish_state.sh'),
        '--state-dir', stDir, '--canonical', canon, '--eval-dir', ev, '--workflow-dir', wfDir,
        '--generation', '1'], { input: JSON.stringify({ cumulative: 1.0, state_generation: 1 }), encoding: 'utf8' });
      ok(stale.status !== 0 && JSON.parse(fs.readFileSync(path.join(stDir, 'STATE.json'), 'utf8')).cumulative === 1.019,
        'publish_state.sh rejects delayed stale generation without overwriting promoted checkpoint',
        JSON.stringify({ status: stale.status, stderr: stale.stderr }));
      // Directory at STATE.json destination must be rejected without nesting.
      const dirDest = path.join(tmpSt, 'dir_dest');
      fs.mkdirSync(path.join(dirDest, 'STATE.json'), { recursive: true });
      const dirRun = spawnSync('/bin/bash', [path.join(wfDir, 'scripts', 'publish_state.sh'),
        '--state-dir', dirDest, '--canonical', canon, '--eval-dir', ev, '--workflow-dir', wfDir,
        '--generation', '1'], { input: JSON.stringify({ cumulative: 1.02, state_generation: 1 }), encoding: 'utf8' });
      ok(dirRun.status !== 0 && fs.readdirSync(path.join(dirDest, 'STATE.json')).length === 0,
        'publish_state.sh rejects directory destination at STATE.json without nesting',
        JSON.stringify({ status: dirRun.status, stderr: dirRun.stderr }));
      // Raw fenced block from roles/tech_lead.md (un-dedented) executes cleanly (Finding #9).
      const tlMd = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'tech_lead.md'), 'utf8');
      const rawMemBlock = tlMd.match(/shared atomic publisher[\s\S]*?```bash\n([\s\S]*?)\n  ```/)[1]
        .replace('<STATE_JSON>', JSON.stringify({ cumulative: 1.025, state_generation: diskState.state_generation + 1 }));
      const rawMemRun = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', rawMemBlock], {
        encoding: 'utf8',
        env: { ...process.env, STATE_DIR: stDir, CANONICAL: canon, EVAL_DIR: ev,
               WORKFLOW_DIR: wfDir, SKILL_DIR: wfDir, STATE_GENERATION: String(diskState.state_generation + 1) },
      });
      ok(rawMemRun.status === 0 && JSON.parse(fs.readFileSync(path.join(stDir, 'STATE.json'), 'utf8')).cumulative === 1.025,
        'raw un-dedented roles/tech_lead.md update_memory block executes cleanly via publish_state.sh',
        JSON.stringify({ status: rawMemRun.status, stderr: rawMemRun.stderr }));
      const diskStateAfterRaw = JSON.parse(fs.readFileSync(path.join(stDir, 'STATE.json'), 'utf8'));
      const w2Read = await runScenario({
        args: { workflow_dir: wfDir, state_dir: stDir },
        setup: { eval_dir: ev, workspace: canon, resumed: true, prior_state: diskStateAfterRaw },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.028 }] }],
        validation: { geomean: 1.028, status: 'accepted', final_patch_bytes: 88, has_material_diff: true },
      });
      ok(extractInputJson(w2Read.call('eng d1:memory').prompt, 'CANONICAL_STATE').cumulative_speedup === 1.025 &&
         w2Read.result.state_persist?.ok === true &&
         w2Read.result.state_persist?.state_generation > diskStateAfterRaw.state_generation &&
         w2Read.result.state_persist?.cumulative === 1.028,
        'wave 2 reads on-disk STATE.json generation from wave 1 and promotes 1.028x with higher generation');
    } finally { fs.rmSync(tmpSt, { recursive: true, force: true }); }

    // state:persist final failure receipts ({ok:false}, null, timeout, router skip).
    for (const [kind, opts, expectReason] of [
      ['false', { persistFinal: { ok: false, note: 'disk_full' } }, 'disk_full'],
      ['null', { persistFinal: null }, 'no_result'],
      ['timeout', { args: { agent_timeout_ms: 25 }, persistFinal: () => new Promise(() => {}) }, 'timeout'],
    ]) {
      const s = await runScenario({
        args: { state_dir: '/state', update_experience: 'on', ...opts.args },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
        persistFinal: opts.persistFinal,
        validation: { geomean: 1.019, status: 'accepted', final_patch_bytes: 120, has_material_diff: true },
      });
      ok(s.result.validation_status === 'state_persist_failed' && s.result.raw_validation_status === 'accepted' &&
         s.result.state_persist?.ok === false && s.result.state_persist?.reason === expectReason &&
         !s.call('update_experience') && !s.call('kb:write'),
        `state:persist ${kind} surfaces state_persist_failed (${expectReason}) and suppresses KB`,
        JSON.stringify({ vs: s.result.validation_status, sp: s.result.state_persist }));
    }
    let spentPersist = 0;
    const pSkip = await runScenario({
      args: { state_dir: '/state', routing: true, route_max_output_tokens: 10, update_experience: 'on' },
      routerBudget: { spent: () => spentPersist },
      onLabel: (l) => { if (l === 'commit final') spentPersist = 100; },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
      validation: { geomean: 1.019, status: 'accepted', final_patch_bytes: 120, has_material_diff: true },
    });
    ok(pSkip.result.validation_status === 'state_persist_failed' &&
       pSkip.result.state_persist?.reason === 'skipped_by_router' &&
       !pSkip.call('update_experience') && !pSkip.call('kb:write'),
      'state:persist router skip surfaces state_persist_failed and suppresses KB',
      JSON.stringify({ vs: pSkip.result.validation_status, sp: pSkip.result.state_persist }));

    // Resumed wave whose candidates stay below prior cumulative tracks best_wave_candidate and stays empty.
    const w2Stall = await runScenario({
      args: { state_dir: '/state' },
      setup: { resumed: true, prior_state: { cumulative: 1.10 } },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.03 }] }, { directions: [{ id: 'd2', speedup: 1.04 }] }, { directions: [{ id: 'd3', speedup: 1.05 }] }],
      validation: { geomean: 1.10, status: 'accepted' },
    });
    ok(w2Stall.result.stopped_by === 'no_improve' && !w2Stall.labels.includes('tech_lead:plan r3') &&
       w2Stall.result.best_unbanked_candidate === undefined &&
       w2Stall.result.best_wave_candidate?.geomean === 1.04 &&
       w2Stall.result.wave_local_empty_delta === true &&
       w2Stall.result.final_patch === '',
      'deep resume tracks best_wave_candidate below prior best with empty wave-local delta',
      JSON.stringify({ stop: w2Stall.result.stopped_by, bwc: w2Stall.result.best_wave_candidate, fp: w2Stall.result.final_patch }));

    for (const [tag, val] of [
      ['measured_zero', { geomean: 1.01, status: 'accepted', final_patch_bytes: 0 }],
      ['missing_evidence', { geomean: 1.01, status: 'accepted' }],
    ]) {
      const rb = await runScenario({
        args: { state_dir: '/state', update_experience: 'on' },
        setup: { resumed: true, prior_state: { cumulative: 1.019 } },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.011 }] }],
        validation: val,
      });
      ok(rb.result.validation_status === 'no_patch_banked' && rb.result.final_patch === '' &&
         rb.result.wave_local_empty_delta === true && rb.result.best_unbanked_candidate === undefined &&
         rb.result.best_wave_candidate?.geomean === 1.011 && rb.result.best_wave_candidate?.below_prior_best === true &&
         !rb.call('kb:write') && !rb.call('update_experience'),
        `resume behind prior (${tag}): keeps diagnostic best_wave_candidate and skips KB`,
        JSON.stringify({ vs: rb.result.validation_status, bwc: rb.result.best_wave_candidate, fp: rb.result.final_patch }));
      ok(rb.call('tech_lead:report').prompt.includes('- RESUMED_WAVE: true') &&
         rb.call('tech_lead:report').prompt.includes('- KERNEL_PATH_ORIG:'),
        `resume behind prior (${tag}): tech_lead:report receives RESUMED_WAVE and KERNEL_PATH_ORIG`);
    }

    // Cross-record diff evidence reconciliation (Finding #4).
    const crossZeroWins = await runScenario({
      args: { update_experience: 'on' },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.015 }] }],
      commitFinal: { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'conflict' },
      report: { final_patch_bytes: 0 },
      validation: { geomean: 1.01, status: 'accepted', has_material_diff: true },
    });
    ok(crossZeroWins.result.validation_status === 'no_patch_banked' && crossZeroWins.result.final_patch === '' &&
       crossZeroWins.result.final_patch_diff_evidence?.status === 'empty' &&
       crossZeroWins.result.final_patch_diff_evidence?.bytes === 0 &&
       !crossZeroWins.call('kb:write') && !crossZeroWins.call('update_experience'),
      'report final_patch_bytes=0 cannot be overturned by boolean-only director has_material_diff=true',
      JSON.stringify(crossZeroWins.result.final_patch_diff_evidence));
    const crossBytesWin = await runScenario({
      args: { update_experience: 'on' },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.015 }] }],
      commitFinal: { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'conflict' },
      report: { final_patch_bytes: 0 },
      validation: { geomean: 1.019, status: 'accepted', final_patch_bytes: 120, has_material_diff: true },
    });
    ok(crossBytesWin.result.validation_status === 'accepted' &&
       crossBytesWin.result.final_patch === `${E}/final_patch.diff` &&
       crossBytesWin.result.final_patch_diff_evidence?.status === 'material' &&
       crossBytesWin.result.final_patch_diff_evidence?.bytes === 120,
      'director measured final_patch_bytes=120 overturns report zero bytes');

    const w2Fail = await runScenario({
      args: { state_dir: '/state', update_experience: 'on' },
      setup: { resumed: true, prior_state: { cumulative: 1.10 } },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.111 }] }],
      commitFinal: { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'conflict' },
      validation: { geomean: 1.01, status: 'accepted' },
    });
    ok(w2Fail.result.validation_status === 'no_patch_banked' && w2Fail.result.wave_local_empty_delta === true &&
       w2Fail.result.final_patch === '' && !w2Fail.call('kb:write') && !w2Fail.call('update_experience'),
      'resumed wave with 0 commits and failed promotion flags wave_local_empty_delta and skips KB',
      JSON.stringify(w2Fail.result));

    // Real-git two-wave replay (Finding #8): W2 edits a W1-introduced line; final_patch.diff replays onto orig.
    const tmpR = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-2wave-'));
    try {
      const sh = (cmd, cwd) => execSync(cmd, { cwd, stdio: ['ignore', 'pipe', 'pipe'], env: {
        ...process.env, GIT_CONFIG_GLOBAL: '/dev/null', GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t',
        GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@t' } }).toString();
      const orig = path.join(tmpR, 'orig'), stBest = path.join(tmpR, 'best'), w2Ws = path.join(tmpR, 'w2ws'), ev = path.join(tmpR, 'ev');
      fs.mkdirSync(orig); fs.mkdirSync(stBest); fs.mkdirSync(ev);
      fs.writeFileSync(path.join(orig, 'k.py'), 'def f():\n    return 1\n');
      fs.writeFileSync(path.join(stBest, 'k.py'), 'def f():\n    x = 2  # w1\n    return x\n');
      fs.cpSync(orig, w2Ws, { recursive: true });
      sh(`git init -q && git add -A && git commit -qm original_task_base && git rev-parse HEAD > '${ev}/.original_base'`, w2Ws);
      fs.cpSync(stBest, w2Ws, { recursive: true });
      sh(`git add -A && git commit -qm resumed_prior_best && git rev-parse HEAD > '${ev}/.wave_base'`, w2Ws);
      fs.writeFileSync(path.join(w2Ws, 'k.py'), 'def f():\n    x = 3  # w1+w2\n    return x\n');
      sh('git add -A && git commit -qm w2_edit', w2Ws);
      sh(`git --no-pager diff "$(git rev-list --max-parents=0 HEAD | tail -n 1)..HEAD" > '${ev}/final_patch.diff'`, w2Ws);
      sh(`git --no-pager diff "$(cat '${ev}/.wave_base')..HEAD" > '${ev}/wave_delta.diff'`, w2Ws);
      const valWs = path.join(tmpR, 'val');
      fs.cpSync(orig, valWs, { recursive: true });
      sh(`git init -q && git add -A && git commit -qm base && git apply '${ev}/final_patch.diff'`, valWs);
      const waveDelta = fs.readFileSync(path.join(ev, 'wave_delta.diff'), 'utf8');
      ok(fs.readFileSync(path.join(valWs, 'k.py'), 'utf8').includes('x = 3  # w1+w2') &&
         waveDelta.includes('-    x = 2  # w1') && waveDelta.includes('+    x = 3  # w1+w2'),
        'two-wave resume emits cumulative final_patch.diff that replays cleanly onto original task plus wave_delta.diff');
    } finally { fs.rmSync(tmpR, { recursive: true, force: true }); }
  }

  console.log('\n# 6. P1 Findings #5 & #6: material-diff evidence, author/warm-start, and E2E 1.01x noise gate');
  {
    const e2eSrc = fs.readFileSync(E2E_PATH, 'utf8');
    const gate = e2eSrc.match(/^    if \((!kl \|\| !kl\.ran \|\| .+?)\) \{$/m)[1];
    const wouldSkip = new Function('kl', `return ${gate}`);

    const noisy = await runScenario({
      args: { update_experience: 'on' },
      rounds: [{ directions: [{ id: 'r1_d1', speedup: 1.019 }] }],
      commitFinal: { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'patch conflict' },
      validation: { geomean: 1.01, status: 'accepted' },
    });
    const kl = { ran: true, isolated_speedup: noisy.result.final_geomean, final_patch: noisy.result.final_patch,
      validation_status: noisy.result.validation_status };
    ok(noisy.result.validation_status === 'no_patch_banked' && noisy.result.raw_validation_status === 'accepted' &&
       noisy.result.final_patch === '' && noisy.result.diagnostic_final_patch === `${E}/final_patch.diff` &&
       noisy.result.final_speedup === 1.01 && wouldSkip(kl) === true,
      'noisy 1.01x empty result returns final_patch="" and is skipped by E2E milestone gate',
      JSON.stringify({ vs: noisy.result.validation_status, fp: noisy.result.final_patch, sp: noisy.result.final_speedup }));
    ok(!noisy.call('update_experience') && !noisy.call('kb:write'),
      'no_patch_banked skips update_experience and kb:write');

    const authorSeed = await runScenario({
      args: { mode: 'author', target_language: 'triton', update_experience: 'on' },
      rounds: [{ directions: [{ id: 'r1_d1', speedup: 1.019 }] }],
      commitFinal: { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'conflict' },
      validation: { geomean: 1.015, status: 'accepted', final_patch_bytes: 256, has_material_diff: true },
    });
    ok(authorSeed.result.validation_status === 'accepted' && authorSeed.result.final_patch === `${E}/final_patch.diff` &&
       authorSeed.result.best_unbanked_candidate?.geomean === 1.019 &&
       authorSeed.result.final_patch_diff_evidence?.status === 'material',
      'author seed with material diff stays accepted and deployable while exposing un-banked candidate',
      JSON.stringify(authorSeed.result));

    const warm = await runScenario({
      args: { warm_start: 'on' },
      warmStartResolve: { read_reason: 'ok', candidates: [{ rank: 1, slug: 'seed', speedup: 1.1, patch_path: '/prior.diff' }] },
      rounds: [{ directions: [{ id: 'r1_d1', speedup: 1.11 }] }],
      commitFinal: { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'conflict' },
      validation: { geomean: 1.10, status: 'accepted' },
    });
    ok(warm.result.validation_status === 'accepted' && warm.result.final_patch === `${E}/final_patch.diff` &&
       warm.result.best_unbanked_candidate?.geomean === 1.11,
      'warm-start adopt keeps accepted deployable patch when later promotion fails');

    const zeroBytes = await runScenario({
      args: { update_experience: 'on' },
      rounds: [{ directions: [{ id: 'r1_d1', speedup: 1.019 }] }],
      commitFinal: { committed: true, current_best_diff: `${E}/best.diff` },
      validation: { geomean: 1.01, status: 'accepted', final_patch_bytes: 0, has_material_diff: false },
    });
    ok(zeroBytes.result.final_patch === '' && !zeroBytes.call('kb:write') && !zeroBytes.call('update_experience') &&
       zeroBytes.result.final_patch_diff_evidence?.status === 'empty',
      'measured final_patch_bytes=0 suppresses KB and clears deployable final_patch');

    const flaggedEmpty = await runScenario({
      rounds: [{ directions: [{ id: 'r1_d1', speedup: 1.019 }] }],
      commitFinal: { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'conflict' },
      validation: { geomean: 1.0, status: 'flagged' },
    });
    ok(flaggedEmpty.result.validation_status === 'flagged' && flaggedEmpty.result.raw_validation_status === 'flagged' &&
       flaggedEmpty.result.final_patch === '',
      'director flagged verdict is preserved and deployable final_patch is empty');
  }

  console.log('\n# 7. P1 Finding #7: strict KB citation credit and progress_delta round-1 rules');
  {
    const runKb = (args, xs) => runScenario({
      args: { use_learned_kb: true, kb_cold_direction: false, ...args },
      rounds: xs.map((sp, i) => ({ directions: [{ id: `d${i + 1}`, speedup: sp, learned_refs: [`c${i + 1}.md`] }] })),
      validation: { geomean: Math.max(...xs, 1.0), status: 'accepted' },
    });
    const neg = await runKb({ progress_delta: -0.05, max_no_improve: 1 }, [1.019, 1.010]);
    ok(JSON.stringify(neg.result.learned_citations.map((c) => c.became_winner)) === '[true,false]' &&
       neg.labels.includes('tech_lead:plan r2'),
      'progress_delta=-0.05 credits [true,false] and R1 does not stop at max_no_improve=1',
      JSON.stringify(neg.result.learned_citations));
    const negBelow = await runKb({ progress_delta: -0.05, candidate_floor: 0.5, max_no_improve: 1 }, [0.96, 1.05]);
    ok(!negBelow.labels.includes('tech_lead:plan r2') && negBelow.result.stopped_by === 'no_improve',
      'progress_delta=-0.05 does not treat below-baseline R1 as initial progress');
    const pos = await runKb({ progress_delta: 0.05 }, [1.019, 1.0195]);
    ok(JSON.stringify(pos.result.learned_citations.map((c) => c.became_winner)) === '[true,true]',
      'progress_delta=+0.05 credits strict advances [true,true]',
      JSON.stringify(pos.result.learned_citations));
    const flat = await runKb({}, [1.0300, 1.0305, 1.0308]);
    ok(JSON.stringify(flat.result.learned_citations.map((c) => c.became_winner)) === '[true,true,true]' &&
       flat.result.stopped_by === 'no_improve',
      'default flat sequence credits [true,true,true] and stops at R3 no_improve',
      JSON.stringify(flat.result.learned_citations));
    const mni1 = await runScenario({
      args: { max_no_improve: 1 },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }, { directions: [{ id: 'd2', speedup: 1.020 }] }],
      validation: { geomean: 1.020, status: 'accepted' },
    });
    ok(mni1.labels.includes('tech_lead:plan r2') && mni1.call('commit final')?.prompt.includes('/round_2/'),
      'max_no_improve=1 survives R1 1.019x win and promotes R2 1.020x');

    // Seeded Round 1 negative-delta guards (Round 2 P1 Finding #6).
    const resNegR1 = await runScenario({
      args: { state_dir: '/state', candidate_floor: 0.5, progress_delta: -0.05, max_no_improve: 1 },
      setup: { resumed: true, prior_state: { cumulative: 1.019 } },
      rounds: [{ directions: [{ id: 'd1', speedup: 0.990 }] }, { directions: [{ id: 'd2', speedup: 1.021 }] }],
      validation: { geomean: 1.019, status: 'accepted' },
    });
    ok(resNegR1.result.stopped_by === 'no_improve' && !resNegR1.labels.includes('tech_lead:plan r2'),
      'resumed R1 with negative progress_delta rejects sub-prior 0.990x as initial progress');
    const warmNegR1 = await runScenario({
      args: { warm_start: 'on', progress_delta: -0.05, max_no_improve: 1 },
      warmStartResolve: { read_reason: 'ok', candidates: [{ rank: 1, slug: 'seed', speedup: 1.10, patch_path: '/prior.diff' }] },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.080 }] }, { directions: [{ id: 'd2', speedup: 1.120 }] }],
      validation: { geomean: 1.10, status: 'accepted' },
    });
    ok(warmNegR1.result.stopped_by === 'no_improve' && !warmNegR1.labels.includes('tech_lead:plan r2'),
      'warm-start R1 with negative progress_delta rejects sub-adopted 1.080x as initial progress');
    const resNegOk = await runScenario({
      args: { state_dir: '/state', progress_delta: -0.05, max_no_improve: 1 },
      setup: { resumed: true, prior_state: { cumulative: 1.019 } },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.021 }] }, { directions: [{ id: 'd2', speedup: 1.010 }] }, { directions: [{ id: 'd3', speedup: 1.022 }] }],
      validation: { geomean: 1.022, status: 'accepted' },
    });
    ok(resNegOk.labels.includes('tech_lead:plan r2') && resNegOk.labels.includes('tech_lead:plan r3'),
      'resumed R1 beating prior 1.019x enables negative-delta tolerance on R2');
  }

  console.log('\n# 8. P1 Finding #8: kb:write requires director acceptance after promotion');
  {
    for (const [label, val, expectWrite] of [
      ['accepted', { geomean: 1.019, status: 'accepted' }, true],
      ['flagged', { geomean: 1.019, status: 'flagged' }, false],
      ['missing_validate', null, false],
    ]) {
      const s = await runScenario({
        args: { use_learned_kb: true, kb_cold_direction: false, update_experience: 'on' },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019, learned_refs: ['c1.md'] }] }],
        validation: val,
      });
      ok(!!s.call('kb:write') === expectWrite && !!s.call('update_experience') === expectWrite && !!s.call('kb:cite'),
        `promoted ${label}: kb:write=${expectWrite}, update_experience=${expectWrite}, kb:cite=always`,
        JSON.stringify({ vs: s.result.validation_status, labels: s.labels.filter((l) => /kb:|update_experience/.test(l)) }));
    }
  }

  console.log('\n# 9. P1 Finding #9: integrator missing patch_file cannot displace verified individual');
  {
    const noPath = await runScenario({
      rounds: [{ directions: [{ id: 'a', speedup: 1.015 }, { id: 'b', speedup: 1.010 }] }],
      integrate: { attempted: true, conclusion: 'improved', best: { geomean: 1.019 } },
      validation: { geomean: 1.015, status: 'accepted' },
    });
    ok(noPath.call('commit final')?.prompt.includes(`${E}/round_1/engineer_0/best_patch.diff`) &&
       extractInputJson(noPath.call('tech_lead:report').prompt, 'FINAL_WINNER')?.id === 'a',
      'missing integrated patch_file falls back to verified individual 1.015x');
    const wsPath = await runScenario({
      rounds: [{ directions: [{ id: 'a', speedup: 1.015 }, { id: 'b', speedup: 1.010 }] }],
      integrate: { attempted: true, conclusion: 'improved', best: { geomean: 1.019, patch_file: '   ' } },
      validation: { geomean: 1.015, status: 'accepted' },
    });
    ok(wsPath.call('commit final')?.prompt.includes(`${E}/round_1/engineer_0/best_patch.diff`) &&
       extractInputJson(wsPath.call('tech_lead:report').prompt, 'FINAL_WINNER')?.id === 'a',
      'whitespace-only integrated patch_file falls back to verified individual 1.015x');
    const withPath = await runScenario({
      rounds: [{ directions: [{ id: 'a', speedup: 1.015 }, { id: 'b', speedup: 1.010 }] }],
      integrate: { attempted: true, conclusion: 'improved', best: { geomean: 1.019, patch_file: `${E}/round_1/integrate/integrated_patch.diff` } },
      validation: { geomean: 1.019, status: 'accepted' },
    });
    ok(withPath.call('commit final')?.prompt.includes(`${E}/round_1/integrate/integrated_patch.diff`) &&
       extractInputJson(withPath.call('tech_lead:report').prompt, 'FINAL_WINNER')?.id === 'r1_integrated',
      'present integrated patch_file is selected and promoted');
  }

  console.log('\n# 10. P2 Finding #10 & P1 Finding #5: bakeoff knob forwarding and empty-patch winner gate');
  {
    const runBakeoff = async (laneResults, tune = {}, extraArgs = {}) => {
      const wfCalls = [];
      const agentLabels = [];
      let reportPrompt = '';
      const fn = new AsyncFunction('agent', 'parallel', 'pipeline', 'phase', 'log', 'workflow', 'args', 'budget', DISP_SRC);
      const res = await fn(
        async (p, o) => {
          agentLabels.push(o.label);
          if (o.label === 'bakeoff:report') reportPrompt = p;
          if (String(o.label).startsWith('oracle_freezer')) return {
            op_kind: 'gemm', task_dir: '/tmp/oracle', smoke: 'pass', baseline_frozen: true,
            eval_dir: '/tmp/eval', live_backend: 'triton', candidate_backends: [],
            device_gfx: 'gfx950', device_target: 'unknown', device_name: 'AMD Instinct MI355X', physical_cu_count: 256,
          };
          if (String(o.label).startsWith('op_benchmarker')) return {
            gate: 'pass', isolated_speedup: 1.0, best_known_ms: 1.0, baseline_ms: 1.0,
            tuned_speedup: 0, author_plan: laneResults.hip ? [{ language: 'hip', route: 'author' }] : [], ...tune,
          };
          return { report_path: '/r.md', applied_to_original: 'false' };
        },
        (ts) => Promise.all(ts.map((t) => t())),
        async (items) => items,
        () => {}, () => {},
        async (_ref, a) => { wfCalls.push(a); return laneResults[a.target_language]; },
        { kernel_path: '/k', workflow_dir: '/wf', mode: 'bakeoff', gpu_ids: '0,1', ...extraArgs },
        {},
      );
      return { res, wfCalls, agentLabels, reportPrompt };
    };
    for (const pd of [0, -0.05, 0.05]) {
      const { wfCalls } = await runBakeoff(
        { triton: { validation_status: 'accepted', final_speedup: 1.2, final_patch: '/p' },
          hip: { validation_status: 'accepted', final_speedup: 1.1, final_patch: '/q' } },
        {}, { min_improve: 0.005, progress_delta: pd, candidate_floor: 0.5, max_no_improve: 5 },
      );
      ok(wfCalls.length === 2 && wfCalls.every((a) => a.min_improve === 0.005 && a.progress_delta === pd &&
         a.candidate_floor === 0.5 && a.max_no_improve === 5),
        `bakeoff forwards knobs for progress_delta=${pd} to both optimize and author lanes`,
        JSON.stringify(wfCalls.map((a) => [a.mode, a.min_improve, a.progress_delta, a.candidate_floor, a.max_no_improve])));
    }
    const twoCand = await runBakeoff(
      { triton: { validation_status: 'accepted', final_speedup: 1.01, final_patch: '' },
        hip: { validation_status: 'accepted', final_speedup: 1.005, final_patch: '/hip/good.diff' } },
      {}, { apply_to_original: 'true' },
    );
    ok(twoCand.res.winner?.lang === 'hip' && twoCand.reportPrompt.includes('/hip/good.diff') &&
       twoCand.agentLabels.includes('update_experience'),
      'bakeoff selects material 1.005x HIP over empty accepted 1.01x Triton');
    const noneMat = await runBakeoff(
      { triton: { validation_status: 'accepted', final_speedup: 1.01, final_patch: '' } },
    );
    ok(noneMat.res.winner === null && noneMat.res.validation_status === 'no_winner' &&
       !noneMat.agentLabels.includes('update_experience'),
      'bakeoff with only empty accepted lane returns no_winner and skips update_experience');
    const envWin = await runBakeoff(
      { triton: { validation_status: 'accepted', final_speedup: 1.01, final_patch: '' } },
      { tuned_speedup: 1.15, winner_backend: 'aiter', apply_env: 'AITER=1', tuning_artifact: '/t.json' },
    );
    ok(envWin.res.winner?.kind === 'env' && envWin.res.winner?.lang === 'aiter',
      'bakeoff preserves env-tune winner exception when no source lane has a patch');
  }

  console.log('\n# 11. P1 Finding #7 (Round 2): role-faithful CANDIDATE_FLOOR verifier contract');
  {
    const roleVerify = (p, _id, sp) => {
      const floor = extractInputJson(p, 'CANDIDATE_FLOOR') ?? 1.0;
      return sp > Math.min(1.0, floor) ? 'verified' : 'regression';
    };
    const engLower = await runScenario({
      args: { candidate_floor: 0.5 },
      rounds: [{ directions: [{ id: 'd1', speedup: 0.60 }] }, { directions: [{ id: 'd2', speedup: 0.72 }] }, { directions: [{ id: 'd3', speedup: 0.85 }] }],
      verifyStatus: roleVerify,
      validation: { geomean: 1.0, status: 'accepted' },
    });
    ok(extractInputJson(engLower.call('eng d1:memory').prompt, 'CANDIDATE_FLOOR') === 0.5 &&
       extractInputJson(engLower.call('verify d1').prompt, 'CANDIDATE_FLOOR') === 0.5 &&
       !engLower.call('commit final') && engLower.result.validation_status === 'no_patch_banked' &&
       engLower.result.best_unbanked_candidate?.below_baseline === true &&
       engLower.result.best_unbanked_candidate.geomean === 0.85,
      'role-faithful verifier at floor=0.5 verifies and tracks 0.60/0.72/0.85x as below_baseline diagnostic');

    const regHard = await runScenario({
      args: { candidate_floor: 0.5 },
      engClaim: 0.60,
      rounds: [{ directions: [{ id: 'd1', speedup: 0.40 }] }, { directions: [{ id: 'd2', speedup: 0.45 }] }],
      verifyStatus: roleVerify,
      validation: { geomean: 1.0, status: 'accepted' },
    });
    ok(!!regHard.call('verify d1') && regHard.result.stopped_by === 'no_improve' &&
       regHard.result.best_unbanked_candidate === undefined,
      'role-faithful verifier regression verdict at <= min(1.0, floor) is never promoted or retained');

    const raised = await runScenario({
      args: { candidate_floor: 1.05 },
      engClaim: 1.06,
      rounds: [{ directions: [{ id: 'd1', speedup: 1.015 }] }],
      verifyStatus: roleVerify,
      validation: { geomean: 1.0, status: 'accepted' },
    });
    ok(!raised.call('commit final') && raised.result.validation_status === 'no_patch_banked' &&
       raised.result.final_patch === '' && raised.result.best_unbanked_candidate?.geomean === 1.015 &&
       raised.result.best_unbanked_candidate.below_candidate_floor === true,
      'role-faithful verifier at raised floor=1.05 returns verified 1.015x as below_candidate_floor diagnostic',
      JSON.stringify(raised.result));

    const raisedBelow = await runScenario({
      args: { candidate_floor: 1.05 },
      engClaim: 1.06,
      rounds: [{ directions: [{ id: 'd1', speedup: 0.98 }] }],
      verifyStatus: roleVerify,
      validation: { geomean: 1.0, status: 'accepted' },
    });
    ok(raisedBelow.result.best_unbanked_candidate === undefined,
      'role-faithful verifier at raised floor=1.05 rejects 0.98x regression with no diagnostic');
  }

  console.log('\n# 12. No-regression cases');
  {
    const dec = await runScenario({
      rounds: [{ directions: [{ id: 'd1', speedup: 1.30 }] }, { directions: [{ id: 'd2', speedup: 1.20 }] }, { directions: [{ id: 'd3', speedup: 1.10 }] }],
      validation: { geomean: 1.30, status: 'accepted' },
    });
    ok(dec.result.stopped_by === 'no_improve' && dec.labels.includes('tech_lead:plan r3') &&
       !dec.labels.includes('tech_lead:plan r4') && !dec.call('commit final') &&
       dec.result.warm_start.rounds_committed === 1 && dec.result.validation_status === 'accepted',
      'winner <= incumbent stops after r3 with no commit final');

    const low = await runScenario({
      args: { min_improve: 0.005 },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.010 }] }, { directions: [{ id: 'd2', speedup: 1.020 }] }],
      validation: { geomean: 1.020, status: 'accepted' },
    });
    ok(!!low.call('commit r1') && !!low.call('commit r2') && !low.call('commit final') &&
       low.result.warm_start.rounds_committed === 2,
      'explicit min_improve=0.005 commits both mid-loop');

    const high = await runScenario({
      args: { min_improve: 0.05 },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.030 }] }],
      validation: { geomean: 1.030, status: 'accepted' },
    });
    ok(!high.call('commit r1') && extractInputJson(high.call('tech_lead:memory r1').prompt, 'COMMITTED') === false &&
       !!high.call('commit final') && high.result.warm_start.rounds_committed === 1,
      'explicit min_improve=0.05 skips mid-loop commit and promotes at exit');

    const empty = await runScenario({ rounds: [{ stop: true }], validation: { geomean: 1.0, status: 'accepted' } });
    ok(empty.result.warm_start.rounds_committed === 0 && empty.result.validation_status === 'accepted' &&
       empty.result.best_unbanked_candidate === undefined && empty.result.final_patch === `${E}/final_patch.diff`,
      'zero verified candidates stays accepted with no best_unbanked_candidate');
  }

  console.log('\n# 13. Round 3 Stage 3 regressions (#1-#9)');
  {
    // #1: Unresolved per-round memory writer blocks final persist + KB (timeout & null); router skip does not.
    for (const [tag, opts] of [
      ['timeout', { args: { agent_timeout_ms: 25 }, memory: () => new Promise(() => {}) }],
      ['null', { memory: () => null }],
    ]) {
      const m = await runScenario({
        args: { state_dir: '/state', update_experience: 'on', ...opts.args },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
        memory: opts.memory,
        validation: { geomean: 1.019, status: 'accepted', final_patch_bytes: 100, has_material_diff: true },
      });
      ok(m.result.validation_status === 'state_persist_failed' && !m.call('state:persist final') &&
         !m.call('kb:write') && !m.call('update_experience') &&
         m.result.state_persist?.reason?.startsWith('unresolved_predecessor_writer:'),
        `unresolved tech_lead:memory r1 (${tag}) blocks state:persist final and KB`,
        JSON.stringify({ vs: m.result.validation_status, sp: m.result.state_persist }));
    }
    // #1: Unresolved per-round memory writer blocks final persist + KB (timeout & throw across routing modes, single attempt).
    for (const routing of [false, true]) {
      for (const signal of ['timeout', 'throw']) {
        let attempts = 0;
        const m = await runScenario({
          args: { routing, state_dir: '/state', agent_timeout_ms: 25, update_experience: 'on' },
          rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
          memory: () => {
            attempts++;
            if (signal === 'timeout') return new Promise(() => {});
            throw new Error('lost memory transport');
          },
          validation: { geomean: 1.019, status: 'accepted', final_patch_bytes: 100, has_material_diff: true },
        });
        ok(attempts === 1 && m.result.validation_status === 'state_persist_failed' && !m.call('state:persist final') &&
           !m.call('kb:write') && !m.call('update_experience') &&
           m.result.state_persist?.reason?.startsWith('unresolved_predecessor_writer:'),
          `unresolved tech_lead:memory r1 (routing=${routing}, ${signal}) runs once and blocks persist+KB`,
          JSON.stringify({ attempts, vs: m.result.validation_status, sp: m.result.state_persist }));
      }
    }
    const midOnlyMemFail = await runScenario({
      args: { state_dir: '/state', agent_timeout_ms: 25, update_experience: 'on' },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.05 }] }],
      memory: () => new Promise(() => {}),
      validation: { geomean: 1.05, status: 'accepted', final_patch_bytes: 100, has_material_diff: true },
    });
    ok(!midOnlyMemFail.call('commit final') && !midOnlyMemFail.call('state:persist final') &&
       midOnlyMemFail.result.validation_status === 'state_persist_failed' &&
       !midOnlyMemFail.call('kb:write') && !midOnlyMemFail.call('update_experience'),
      'unresolved tech_lead:memory r1 after mid-loop commit still surfaces state_persist_failed and suppresses KB');
    // #3b: Non-improving round (1.015x) after retained 1.019x does NOT log misleading deferral.
    const nonImpAfter = await runScenario({
      rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }, { directions: [{ id: 'd2', speedup: 1.015 }] }],
      validation: { geomean: 1.019, status: 'accepted', final_patch_bytes: 100, has_material_diff: true },
    });
    ok(!nonImpAfter.logs.some((l) => l.includes('deferring weaker mid-loop install')),
      'non-improving round after retained candidate does not log misleading mid-loop deferral');

    // #2: Raw roles/tech_lead.md PHASE=report block: two-wave add+delete+edit, unchanged prior wave, missing pin, fail-closed replay.
    const tlMd2 = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'tech_lead.md'), 'utf8');
    const rawReportBlock = tlMd2.match(/## PHASE=report[\s\S]*?```bash\n([\s\S]*?)\n   ```/)[1];
    const tmpRep = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-r3rep-'));
    try {
      const sh = (cmd, cwd) => execSync(cmd, { cwd, stdio: ['ignore', 'pipe', 'pipe'], env: {
        ...process.env, GIT_CONFIG_GLOBAL: '/dev/null', GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t',
        GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@t' } }).toString();
      const orig = path.join(tmpRep, 'orig'), best = path.join(tmpRep, 'best'), ws = path.join(tmpRep, 'ws'), ev = path.join(tmpRep, 'ev');
      fs.mkdirSync(orig); fs.mkdirSync(best); fs.mkdirSync(ev);
      fs.writeFileSync(path.join(orig, 'keep.py'), 'x = 1\n');
      fs.writeFileSync(path.join(orig, 'old.py'), 'remove me\n');
      // Prior wave deleted old.py, added new.py, modified keep.py.
      fs.writeFileSync(path.join(best, 'keep.py'), 'x = 2  # w1\n');
      fs.writeFileSync(path.join(best, 'new.py'), 'added w1\n');
      // Build Commit 1 from clean orig, mirror best cleanly (delete old.py), Commit 2.
      fs.cpSync(orig, ws, { recursive: true });
      sh(`git init -q && git add -A && git commit -qm original_task_base && git rev-parse HEAD > '${ev}/.original_base'`, ws);
      for (const f of fs.readdirSync(ws)) if (f !== '.git') fs.rmSync(path.join(ws, f), { recursive: true, force: true });
      fs.cpSync(best, ws, { recursive: true });
      sh(`git add -A && git commit --allow-empty -qm resumed_prior_best && git rev-parse HEAD > '${ev}/.wave_base'`, ws);
      fs.writeFileSync(path.join(ws, 'keep.py'), 'x = 3  # w1+w2\n');
      sh('git add -A && git commit -qm w2_edit', ws);
      const rOk = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', rawReportBlock], {
        encoding: 'utf8', env: { ...process.env, RESUMED_WAVE: 'true', WORKSPACE: ws, EVAL_DIR: ev, KERNEL_PATH_ORIG: orig },
      });
      const valDir = path.join(tmpRep, 'val');
      fs.cpSync(orig, valDir, { recursive: true });
      sh(`git apply '${ev}/final_patch.diff'`, valDir);
      ok(rOk.status === 0 && fs.existsSync(path.join(valDir, 'new.py')) && !fs.existsSync(path.join(valDir, 'old.py')) &&
         fs.readFileSync(path.join(valDir, 'keep.py'), 'utf8') === 'x = 3  # w1+w2\n' &&
         !fs.readFileSync(path.join(ev, 'final_patch.diff'), 'utf8').includes(tmpRep),
        'raw report block produces task-relative two-wave patch handling add/delete/edit cleanly',
        JSON.stringify({ status: rOk.status, stderr: rOk.stderr }));

      // Missing .wave_base fails closed to 0-byte final_patch.diff (never --no-index).
      fs.rmSync(path.join(ev, '.wave_base'));
      const rMiss = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', rawReportBlock], {
        encoding: 'utf8', env: { ...process.env, RESUMED_WAVE: 'true', WORKSPACE: ws, EVAL_DIR: ev, KERNEL_PATH_ORIG: orig },
      });
      ok(rMiss.status === 0 && fs.statSync(path.join(ev, 'final_patch.diff')).size === 0 &&
         fs.statSync(path.join(ev, 'wave_delta.diff')).size > 0,
        'raw report block fails closed to empty final_patch.diff when .wave_base is missing');

      // Drifted KERNEL_PATH_ORIG fails git apply --check and truncates final_patch.diff to 0 bytes.
      const ev2 = path.join(tmpRep, 'ev2'), badOrig = path.join(tmpRep, 'badOrig');
      fs.mkdirSync(ev2); fs.mkdirSync(badOrig);
      fs.writeFileSync(path.join(badOrig, 'keep.py'), 'DIFFERENT CONTENT\n');
      sh(`git rev-list --max-parents=0 HEAD | tail -n 1 > '${ev2}/.original_base' && git rev-parse HEAD~1 > '${ev2}/.wave_base'`, ws);
      const rBad = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', rawReportBlock], {
        encoding: 'utf8', env: { ...process.env, RESUMED_WAVE: 'true', WORKSPACE: ws, EVAL_DIR: ev2, KERNEL_PATH_ORIG: badOrig },
      });
      ok(rBad.status === 0 && fs.statSync(path.join(ev2, 'final_patch.diff')).size === 0,
        'raw report block truncates unapplicable final_patch.diff after git apply --check failure');

      // Unchanged prior wave (--allow-empty Commit 2).
      const wsE = path.join(tmpRep, 'wsE'), evE = path.join(tmpRep, 'evE');
      fs.mkdirSync(evE); fs.cpSync(orig, wsE, { recursive: true });
      sh(`git init -q && git add -A && git commit -qm original_task_base && git rev-parse HEAD > '${evE}/.original_base'`, wsE);
      sh(`git commit --allow-empty -qm resumed_prior_best && git rev-parse HEAD > '${evE}/.wave_base'`, wsE);
      const rUnch = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', rawReportBlock], {
        encoding: 'utf8', env: { ...process.env, RESUMED_WAVE: 'true', WORKSPACE: wsE, EVAL_DIR: evE, KERNEL_PATH_ORIG: orig },
      });
      ok(rUnch.status === 0 && fs.statSync(path.join(evE, 'final_patch.diff')).size === 0 &&
         fs.statSync(path.join(evE, 'wave_delta.diff')).size === 0,
        'raw report block handles unchanged prior wave cleanly with 0-byte diffs');
    } finally { fs.rmSync(tmpRep, { recursive: true, force: true }); }

    // #2: setup.resumed with missing/invalid prior_state fails closed instead of treating as fresh.
    const missPs = await runScenario({ setup: { resumed: true, prior_state: undefined }, rounds: [{ directions: [{ id: 'd1', speedup: 1.05 }] }] });
    ok(missPs.result.stopped_by === 'resumed_missing_prior_state' && missPs.result.validation_status === 'failed' &&
       missPs.result.final_patch === '' && !missPs.call('tech_lead:plan r1'),
      'setup.resumed=true with missing prior_state fails closed immediately');

    // #3: Weaker install after explicit committed:false is deferred so best patch is promoted at exit.
    const defer = await runScenario({
      rounds: [{ directions: [{ id: 'd1', speedup: 1.09 }] }, { directions: [{ id: 'd2', speedup: 1.03 }] }],
      commitMid: (r) => ({ committed: false, failure_phase: 'post_apply', rollback_proven: true, note: `fail_r${r}` }),
      commitFinal: { committed: true, current_best_diff: `${E}/best.diff` },
      validation: { geomean: 1.09, status: 'accepted', final_patch_bytes: 120, has_material_diff: true },
    });
    ok(!!defer.call('commit r1') && !defer.call('commit r2') && !!defer.call('commit final') &&
       defer.call('commit final').prompt.includes('1.090x') && defer.result.final_speedup === 1.09 &&
       defer.result.warm_start.rounds_committed === 1,
      'weaker mid-loop win (1.03x) after explicit false (1.09x) is deferred so 1.09x promotes at exit',
      JSON.stringify({ labels: defer.labels, fs: defer.result.final_speedup }));
    const overtake = await runScenario({
      rounds: [{ directions: [{ id: 'd1', speedup: 1.09 }] }, { directions: [{ id: 'd2', speedup: 1.12 }] }],
      commitMid: (r) => (r === 1 ? { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'fail_r1' } : { committed: true, current_best_diff: `${E}/best.diff` }),
      validation: { geomean: 1.12, status: 'accepted', final_patch_bytes: 120, has_material_diff: true },
    });
    ok(!!overtake.call('commit r2') && !overtake.call('commit final') && overtake.result.final_speedup === 1.12,
      'stronger round (1.12x > 1.09x) still commits mid-loop normally');

    // #4: Below-floor diagnostic never hides highest eligible wave candidate (both orders).
    for (const [ord, seq] of [['1.03_then_1.15', [1.03, 1.15]], ['1.15_then_1.03', [1.15, 1.03]]]) {
      const rw = await runScenario({
        args: { state_dir: '/state', candidate_floor: 1.05 },
        setup: { resumed: true, prior_state: { cumulative: 1.20 } },
        engClaim: 1.06,
        rounds: seq.map((sp, i) => ({ directions: [{ id: `d${i + 1}`, speedup: sp }] })),
        validation: { geomean: 1.01, status: 'accepted' },
      });
      ok(rw.result.best_wave_candidate?.geomean === 1.15 && rw.result.best_unbanked_candidate === undefined &&
         rw.result.below_floor_diagnostic_candidate?.geomean === 1.03 &&
         rw.logs.some((l) => l.includes('1.150x')) && rw.result.validation_status === 'no_patch_banked' &&
         rw.result.final_patch === '',
        `below-floor diagnostic does not hide 1.15x wave candidate (${ord})`,
        JSON.stringify({ bwc: rw.result.best_wave_candidate, bfd: rw.result.below_floor_diagnostic_candidate }));
    }

    // #5: Option B blank/whitespace patch + fresh 0-commit omit-evidence bakeoff gate.
    for (const [tag, fp] of [['empty_str', ''], ['whitespace', '   \t ']]) {
      const blank = await runScenario({
        args: { update_experience: 'on' },
        rounds: [{ stop: true }],
        report: { final_patch: fp },
        validation: { geomean: 1.01, status: 'accepted' },
      });
      ok(blank.result.final_patch === '' && !blank.call('kb:write') && !blank.call('update_experience'),
        `Option B: ${tag} final_patch clears deliverable and suppresses KB/experience`);
    }
    const freshOmit = await runScenario({
      args: { update_experience: 'on' },
      rounds: [{ stop: true }],
      validation: { geomean: 1.01, status: 'accepted' },
    });
    ok(!freshOmit.call('update_experience'),
      'Option B: fresh 0-commit omit-evidence optimize run suppresses update_experience in lane');
    const runBakeOptB = async (laneResults) => {
      const labels = [];
      const res = await (new AsyncFunction('agent', 'parallel', 'pipeline', 'phase', 'log', 'workflow', 'args', 'budget', DISP_SRC))(
        async (_p, o) => {
          labels.push(o.label);
          if (String(o.label).startsWith('oracle_freezer')) return {
            op_kind: 'gemm', task_dir: '/tmp/oracle', smoke: 'pass', baseline_frozen: true,
            eval_dir: '/tmp/eval', live_backend: 'triton', candidate_backends: [],
            device_gfx: 'gfx950', device_target: 'unknown', device_name: 'AMD Instinct MI355X', physical_cu_count: 256,
          };
          if (String(o.label).startsWith('op_benchmarker')) return { gate: 'pass', isolated_speedup: 1.0, best_known_ms: 1.0, baseline_ms: 1.0, tuned_speedup: 0, author_plan: laneResults.hip ? [{ language: 'hip', route: 'author' }] : [] };
          return { report_path: '/r.md', applied_to_original: 'false' };
        },
        (ts) => Promise.all(ts.map((t) => t())),
        async (items) => items,
        () => {}, () => {},
        async (_ref, a) => laneResults[a.target_language],
        { kernel_path: '/k', workflow_dir: '/wf', mode: 'bakeoff', gpu_ids: '0,1' }, {},
      );
      return { res, labels };
    };
    const omitVsMat = await runBakeOptB({
      triton: { validation_status: 'accepted', final_speedup: 1.01, final_patch: '/x/final_patch.diff', warm_start: { rounds_committed: 0, adopted: false } },
      hip: { validation_status: 'accepted', final_speedup: 1.005, final_patch: '/hip/good.diff', warm_start: { rounds_committed: 1, adopted: false } },
    });
    ok(omitVsMat.res.winner?.lang === 'hip',
      'Option B bakeoff: untouched 0-commit optimize lane with omitted evidence loses to material HIP');
    const omitAlone = await runBakeOptB({
      triton: { validation_status: 'accepted', final_speedup: 1.01, final_patch: '/x/final_patch.diff', warm_start: { rounds_committed: 0, adopted: false } },
    });
    ok(omitAlone.res.winner === null && omitAlone.res.validation_status === 'no_winner' &&
       !omitAlone.labels.includes('update_experience'),
      'Option B bakeoff: untouched 0-commit optimize lane alone yields no_winner and skips update_experience');

    // #6: Real rendered routed retry bash guard enforces pinned pre-attempt HEAD and clean tree.
    const tmpRt = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-retry-'));
    try {
      const sh = (cmd, cwd) => execSync(cmd, { cwd, stdio: ['ignore', 'pipe', 'pipe'], env: {
        ...process.env, GIT_CONFIG_GLOBAL: '/dev/null', GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t',
        GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@t' } }).toString().trim();
      const ws = path.join(tmpRt, 'ws'), ev = path.join(tmpRt, 'ev'), pFile = path.join(tmpRt, 'w.diff');
      fs.mkdirSync(ws); fs.mkdirSync(ev);
      fs.writeFileSync(path.join(ws, 'k.py'), 'base\n');
      sh('git init -q && git add -A && git commit -qm base', ws);
      const baseSha = sh('git rev-parse HEAD', ws);
      fs.writeFileSync(path.join(ws, 'k.py'), 'win\n');
      fs.writeFileSync(pFile, sh('git diff', ws) + '\n');
      sh('git checkout -- .', ws);
      const rtRun = await runScenario({
        args: { routing: true },
        setup: { eval_dir: ev, workspace: ws, canonical_head: baseSha },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
        commitFinal: {},
        commitRetry: { committed: false, note: 'probe' },
      });
      const retryBlock = rtRun.call('commit final retry').prompt.split('```bash\n')[1].split('\n```')[0];
      // Missing preHeadFile with no setup.canonical_head fails closed.
      const rtNoPin = await runScenario({
        args: { routing: true },
        setup: { eval_dir: ev, workspace: ws },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
        commitFinal: {},
        commitRetry: { committed: false, note: 'probe' },
      });
      const noPinBlock = rtNoPin.call('commit final retry').prompt.split('```bash\n')[1].split('\n```')[0];
      const npRes = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', noPinBlock], { encoding: 'utf8' });
      ok(npRes.status !== 0 && npRes.stderr.includes('missing expected pre-attempt HEAD pin'),
        'routed retry bash fails closed when pre-attempt HEAD pin is missing');
      // Dirty tree at baseSha aborts before mutation.
      fs.writeFileSync(path.join(ev, '.commit_pre_head_final'), baseSha + '\n');
      fs.writeFileSync(path.join(ws, 'dirty.txt'), 'x\n');
      const dRes = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', retryBlock], { encoding: 'utf8' });
      ok(dRes.status !== 0 && dRes.stderr.includes('not clean') && sh('git rev-parse HEAD', ws) === baseSha,
        'routed retry bash aborts on dirty workspace before any mutation');
      fs.rmSync(path.join(ws, 'dirty.txt'));
      // Moved HEAD (clean unexpected commit) aborts before mutation.
      fs.writeFileSync(path.join(ws, 'other.txt'), 'y\n');
      sh('git add -A && git commit -qm drift', ws);
      const driftSha = sh('git rev-parse HEAD', ws);
      const mRes = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', retryBlock], { encoding: 'utf8' });
      ok(mRes.status !== 0 && mRes.stderr.includes('HEAD moved') && sh('git rev-parse HEAD', ws) === driftSha,
        'routed retry bash aborts on moved HEAD before any mutation');
      // Clean repo at exact pinned baseSha succeeds.
      sh(`git reset --hard ${baseSha}`, ws);
      const okBlock = retryBlock.replace(/'[^']*best_patch\.diff'/g, `'${pFile}'`);
      const gRes = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', okBlock], { encoding: 'utf8' });
      ok(gRes.status === 0 && sh('git rev-parse HEAD', ws) !== baseSha,
        'routed retry bash proceeds cleanly when HEAD matches pin and tree is clean');
    } finally { fs.rmSync(tmpRt, { recursive: true, force: true }); }

    // #7: Primary weighted metric governs save prompt, verification, and floor (both straddles).
    for (const sp of ['memory', 'deep_explore']) {
      const wWin = await runScenario({
        args: { workload: [{ name: 'c1', weight: 1 }], candidate_floor: 1.05 },
        engModel: (p) => (p.includes('primary speedup (speedup_weighted)>1.05') ? 1.065 : 0),
        weight: 1.065,
        rounds: [{ directions: [{ id: 'd1', specialty: sp, speedup: 1.03 }] }],
        validation: { geomean: 1.03, status: 'accepted', final_patch_bytes: 100, has_material_diff: true },
      });
      ok(!!wWin.call('verify d1') && !!wWin.call('commit r1') && wWin.result.warm_start.rounds_committed === 1,
        `weighted primary 1.065 > floor 1.05 (geomean 1.03) saves, verifies, and promotes (${sp})`,
        JSON.stringify({ labels: wWin.labels, rc: wWin.result.warm_start.rounds_committed }));
    }
    const wLose = await runScenario({
      args: { workload: [{ name: 'c1', weight: 1 }], candidate_floor: 1.05 },
      engClaim: 1.065, weight: 1.03,
      rounds: [{ directions: [{ id: 'd1', speedup: 1.065 }] }],
      validation: { geomean: 1.0, status: 'accepted' },
    });
    ok(!wLose.call('commit final') && wLose.result.validation_status === 'no_patch_banked' &&
       wLose.result.best_unbanked_candidate?.weighted === 1.03,
      'reverse straddle (weighted 1.03 <= floor 1.05 < geomean 1.065) stays diagnostic only');
    for (const role of ['engineer.md', 'deep_engineer.md']) {
      const txt = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', role), 'utf8');
      ok(txt.includes('PRIMARY metric (`speedup_weighted` when workload-aligned, else `speedup_geomean`) > `CANDIDATE_FLOOR`') &&
         txt.includes('"$OUTPUT_DIR/.canonical_base"'),
        `roles/${role} uses PRIMARY metric and quotes .canonical_base`);
    }

    // #8: Space + apostrophe paths in save command and mid-loop commit r1 shell block.
    const trickyEv = "/tmp/Joe's eval dir";
    const trickyRun = await runScenario({
      setup: { eval_dir: trickyEv, workspace: `${trickyEv}/workspace` },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.05 }] }],
    });
    const saveLine = trickyRun.call('eng d1:memory').prompt.match(/Save best_patch\.diff via `([^`]+)`/)[1];
    const saveSyn = spawnSync('/bin/bash', ['-n', '-c', saveLine], { encoding: 'utf8' });
    ok(saveSyn.status === 0, 'save command with space+apostrophe paths passes bash -n', saveSyn.stderr);
    const midBlock = trickyRun.call('commit r1').prompt.split('```bash\n')[1].split('\n```')[0];
    const tmpMid = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-mid-'));
    try {
      const stubMidCd = midBlock.replace(/cd '[^']*'/, "cd '/nonexistent dir/Joe'\\''s'").replace(/\bgit\b/g, 'sim_git');
      const mc = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', 'sim_git(){ echo "GIT:$*" >&2; }\n' + stubMidCd], { encoding: 'utf8' });
      ok(mc.status !== 0 && !mc.stderr.includes('GIT:'), 'mid-loop commit r1 aborts on failed cd before git');
      const stubMidApply = midBlock
        .replace(/cd '(?:[^']|'\\'')*'/, ':')
        .replace(/'(?:[^']|'\\'')*\.commit_pre_head_r1'/, `'${tmpMid}/.pre'`)
        .replace(/'(?:[^']|'\\'')*current_best\.diff'/, "'/dev/null'")
        .replace(/\bgit\b/g, 'sim_git');
      const ma = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c',
        'sim_git(){ printf "%s\\n" "$*" >&2; if [ "$1" = rev-parse ]; then echo cafebabe; return 0; fi; if [ "$1" = apply ]; then return 1; fi; return 0; }\n' + stubMidApply],
        { encoding: 'utf8' });
      const lines = ma.stderr.trim().split('\n');
      ok(ma.status !== 0 && !lines.some((l) => /^(?:-c .* )?(add -A|commit -q|--no-pager diff)/.test(l)) &&
         ma.stdout.includes('ROLLBACK_PROVEN=true'),
        'mid-loop commit r1 aborts on failing applies, resets to PRE_HEAD, never stages/commits');
    } finally { fs.rmSync(tmpMid, { recursive: true, force: true }); }
  }

  console.log('\n# 14. Round 4 Stage 3 regressions (P1 A-F + legacy migration hygiene)');
  {
    // P1 A: timed-out memory writer halts post-loop promotion AND stops round 2 dispatches.
    const aTo = await runScenario({
      args: { state_dir: '/state', update_experience: 'on', agent_timeout_ms: 25 },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }, { directions: [{ id: 'd2', speedup: 1.08 }] }],
      memory: (r) => (r === 1 ? new Promise(() => {}) : { insights: [], ledger: [], state_persisted: true, state_generation: 2 }),
      validation: { geomean: 1.019, status: 'accepted', final_patch_bytes: 100, has_material_diff: true },
    });
    ok(aTo.result.validation_status === 'state_persist_failed' && aTo.result.stopped_by === 'state_persist_failed' &&
       !aTo.call('tech_lead:plan r2') && !aTo.call('tech_lead:memory r2') && !aTo.call('commit final') &&
       !aTo.call('state:persist final') && !aTo.call('kb:write') && !aTo.call('update_experience'),
      'P1 A: unresolved memory writer halts r2, post-loop commit final, persist, and KB',
      JSON.stringify({ vs: aTo.result.validation_status, stop: aTo.result.stopped_by, labels: aTo.labels }));

    // P1 A + B: publish_state.sh --expected-gen CAS + payload validation + legacy migration recovery.
    const tmpP = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-r4pub-'));
    try {
      const wf = path.join(tmpP, 'wf'), st = path.join(tmpP, 'st'), can = path.join(tmpP, 'can'), ev = path.join(tmpP, 'ev');
      fs.mkdirSync(path.join(wf, 'scripts'), { recursive: true });
      fs.mkdirSync(st, { recursive: true }); fs.mkdirSync(can, { recursive: true }); fs.mkdirSync(ev, { recursive: true });
      const pub = path.join(wf, 'scripts', 'publish_state.sh');
      fs.copyFileSync(path.join(ROOT, 'kernel_workflow', 'scripts', 'publish_state.sh'), pub);
      fs.chmodSync(pub, 0o755);
      fs.writeFileSync(path.join(wf, 'scripts', 'materialize_workspace.sh'),
        '#!/usr/bin/env bash\nset -euo pipefail\nsrc="" dst=""\nwhile [ $# -gt 0 ]; do case "$1" in --src) src="$2"; shift 2;; --dst) dst="$2"; shift 2;; --shared-root) shift 2;; *) shift 1;; esac; done\nmkdir -p "$dst"\ncp -r "$src"/. "$dst"/\n');
      fs.chmodSync(path.join(wf, 'scripts', 'materialize_workspace.sh'), 0o755);
      const runPub = (args, payload) => spawnSync('/bin/bash', [pub, '--state-dir', st, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, ...args],
        { input: JSON.stringify(payload), encoding: 'utf8' });
      fs.writeFileSync(path.join(can, 'k.py'), 'w1\n');
      ok(runPub(['--expected-gen', '0', '--generation', '1'], { cumulative: 1.05, state_generation: 1 }).status === 0,
        'P1 A: publish_state.sh accepts expected-gen=0 -> gen=1');
      fs.writeFileSync(path.join(can, 'k.py'), 'w2_better\n');
      ok(runPub(['--expected-gen', '1', '--generation', '2'], { cumulative: 1.21, state_generation: 2 }).status === 0,
        'P1 A: publish_state.sh accepts expected-gen=1 -> gen=2');
      fs.writeFileSync(path.join(can, 'k.py'), 'stale_wave\n');
      const casFail = runPub(['--expected-gen', '1', '--generation', '3'], { cumulative: 1.06, state_generation: 3 });
      ok(casFail.status !== 0 && casFail.stderr.includes('CAS mismatch') &&
         fs.readFileSync(path.join(st, 'best', 'k.py'), 'utf8') === 'w2_better\n' &&
         JSON.parse(fs.readFileSync(path.join(st, 'STATE.json'), 'utf8')).cumulative === 1.21,
        'P1 A: publish_state.sh rejects stale expected-gen=1 even with larger local generation 3');
      const stepFail = runPub(['--expected-gen', '2', '--generation', '4'], { cumulative: 1.3, state_generation: 4 });
      ok(stepFail.status !== 0 && stepFail.stderr.includes('expected_gen + 1'),
        'P1 A: publish_state.sh rejects non-contiguous generation jump 2 -> 4');
      // P1 B payload validation: {}, invalid cumulative (bool/0/neg/str), mismatched state_generation.
      for (const [tag, payload] of [
        ['empty_obj', {}], ['bool_cum', { cumulative: true, state_generation: 3 }],
        ['zero_cum', { cumulative: 0, state_generation: 3 }], ['neg_cum', { cumulative: -1, state_generation: 3 }],
        ['str_cum', { cumulative: '1.2', state_generation: 3 }], ['gen_mismatch', { cumulative: 1.3, state_generation: 1 }],
      ]) {
        const bad = runPub(['--expected-gen', '2', '--generation', '3'], payload);
        ok(bad.status !== 0 && JSON.parse(fs.readFileSync(path.join(st, 'STATE.json'), 'utf8')).cumulative === 1.21,
          `P1 B: publish_state.sh rejects invalid payload (${tag}) without modifying state`);
      }
      // Single-process publish_state.sh fault injection via sitecustomize.py (zero Bash parent / separate swap child).
      const mkHookDir = (name, code) => {
        const hd = path.join(tmpP, `hook_${name}`);
        fs.mkdirSync(hd, { recursive: true });
        fs.writeFileSync(path.join(hd, 'sitecustomize.py'), code);
        return hd;
      };
      const waitFile = (fp, ms = 6000) => new Promise((resolve, reject) => {
        const end = Date.now() + ms;
        const tick = () => {
          if (fs.existsSync(fp) && fs.readFileSync(fp, 'utf8').includes('lock-fds=')) return resolve(fs.readFileSync(fp, 'utf8'));
          if (Date.now() > end) return reject(new Error(`timeout waiting for ${fp}`));
          setTimeout(tick, 10);
        };
        tick();
      });

      // Ordinary failure before swap restores legacy best/ and clears .legacy_best_backup cleanly.
      const leg = path.join(tmpP, 'leg');
      fs.mkdirSync(path.join(leg, 'best'), { recursive: true });
      fs.writeFileSync(path.join(leg, 'best', 'k.py'), 'legacy_v0\n');
      fs.writeFileSync(path.join(leg, 'STATE.json'), JSON.stringify({ cumulative: 1.0 }));
      const failRenameHook = mkHookDir('rename_fail',
        'import os\n_rn=os.rename\ndef rn(s,d):\n if s == os.environ.get("FAIL_SRC"): raise OSError("forced rename")\n return _rn(s,d)\nos.rename=rn\n');
      const trapRes = spawnSync('/bin/bash', [pub, '--state-dir', leg, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.2, state_generation: 1 }), env: { ...process.env, PYTHONPATH: failRenameHook, FAIL_SRC: path.join(leg, 'best') }, encoding: 'utf8' });
      ok(trapRes.status !== 0 && fs.readFileSync(path.join(leg, 'best', 'k.py'), 'utf8') === 'legacy_v0\n' &&
         !fs.readdirSync(leg).some((f) => f.startsWith('best.old_') || f === '.legacy_best_backup'),
        'Hygiene: legacy rename failure leaves best/ intact with no stranded best.old_* or marker',
        JSON.stringify({ status: trapRes.status, entries: fs.readdirSync(leg) }));

      // Real subprocess SIGKILL BEFORE switching current: single Python process owns lock; OS releases flock on kill.
      const pauseHook = mkHookDir('pause',
        'import os, time, pathlib as pl\n' +
        'if os.environ.get("PAUSE_DIR"):\n' +
        '  p = pl.Path(os.environ["PAUSE_DIR"])\n' +
        '  _rep = os.replace\n' +
        '  def _wait():\n' +
        '    lk = os.stat(os.path.join(os.environ["PAUSE_STATE"], ".publish.lock"))\n' +
        '    fds = []\n' +
        '    for i in range(64):\n' +
        '      try:\n' +
        '        if os.path.samestat(os.fstat(i), lk): fds.append(i)\n' +
        '      except OSError: pass\n' +
        '    (p / "ready").write_text(f"{os.getpid()} lock-fds={fds}")\n' +
        '    end = time.monotonic() + 10\n' +
        '    while not (p / "resume").exists() and time.monotonic() < end: time.sleep(0.01)\n' +
        '  def _sw(s, d):\n' +
        '    if os.path.basename(d) == "current" and os.environ.get("PAUSE_POINT") == "before": _wait()\n' +
        '    _rep(s, d)\n' +
        '    if os.path.basename(d) == "current" and os.environ.get("PAUSE_POINT") == "after": _wait()\n' +
        '  os.replace = _sw\n');
      const runPaused = async (dir, gen, score, point, withLegacy) => {
        const pd = path.join(tmpP, `pd_${path.basename(dir)}`);
        fs.mkdirSync(pd, { recursive: true });
        if (withLegacy) {
          fs.mkdirSync(path.join(dir, 'best'), { recursive: true });
          fs.writeFileSync(path.join(dir, 'best', 'k.py'), 'legacy_v0\n');
          fs.writeFileSync(path.join(dir, 'STATE.json'), JSON.stringify({ cumulative: 1.04 }));
        }
        const child = spawn('/bin/bash', [pub, '--state-dir', dir, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf,
          '--expected-gen', String(gen - 1), '--generation', String(gen)],
          { env: { ...process.env, PYTHONPATH: pauseHook, PAUSE_DIR: pd, PAUSE_STATE: dir, PAUSE_POINT: point, GEAK_PUBLISH_LOCK_TRIES: '2' },
            stdio: ['pipe', 'ignore', 'pipe'] });
        child.stdin.write(JSON.stringify({ cumulative: score, state_generation: gen }));
        child.stdin.end();
        const ready = await waitFile(path.join(pd, 'ready'));
        return { child, pd, ready, pid: Number(ready.split(' ')[0]) };
      };

      const legRec = path.join(tmpP, 'leg_sigkill_pre');
      const pPre = await runPaused(legRec, 1, 1.25, 'before', true);
      ok(!pPre.ready.includes('lock-fds=[]'), 'R6 P1 #1: single-process writer directly holds .publish.lock FD');
      process.kill(pPre.pid, 'SIGKILL');
      await new Promise((r) => pPre.child.once('exit', r));
      ok(!fs.existsSync(path.join(legRec, 'best')) && !fs.existsSync(path.join(legRec, 'current')) &&
         fs.existsSync(path.join(legRec, '.legacy_best_backup')),
        'P1 #4: pre-current SIGKILL leaves interrupted legacy state without best/ or current');
      const recOnly = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', legRec], { encoding: 'utf8' });
      ok(recOnly.status === 0 && fs.readFileSync(path.join(legRec, 'best', 'k.py'), 'utf8') === 'legacy_v0\n' &&
         !fs.existsSync(path.join(legRec, '.legacy_best_backup')),
        'P1 #4: --reconcile recovers pre-current SIGKILL with zero manual lock cleanup',
        JSON.stringify({ status: recOnly.status, err: recOnly.stderr }));
      const recPub = spawnSync('/bin/bash', [pub, '--state-dir', legRec, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.25, state_generation: 1 }), encoding: 'utf8' });
      ok(recPub.status === 0 && fs.readFileSync(path.join(legRec, 'best', 'k.py'), 'utf8') === 'stale_wave\n',
        'P1 #4: publish gen 1 succeeds cleanly after pre-current reconcile');

      // R6 P1 #1: parent/launcher death while single-process writer paused before os.replace(current).
      const orphanDir = path.join(tmpP, 'r6_p1_orphan');
      fs.writeFileSync(path.join(can, 'k.py'), 'initial\n');
      ok(spawnSync('/bin/bash', [pub, '--state-dir', orphanDir, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.01, state_generation: 1 }), encoding: 'utf8' }).status === 0,
        'R6 P1 #1: seed gen 1 at 1.01x');
      fs.writeFileSync(path.join(can, 'k.py'), 'delayed\n');
      const pOrph = await runPaused(orphanDir, 2, 1.09, 'before', false);
      ok(!pOrph.ready.includes('lock-fds=[]'), 'R6 P1 #1: paused gen 2 writer owns lock FD (not closed)');
      process.kill(pOrph.pid, 'SIGKILL');
      await new Promise((r) => pOrph.child.once('exit', r));
      fs.writeFileSync(path.join(can, 'k.py'), 'newer\n');
      const pub2 = spawnSync('/bin/bash', [pub, '--state-dir', orphanDir, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '1', '--generation', '2'],
        { input: JSON.stringify({ cumulative: 1.22, state_generation: 2 }), encoding: 'utf8' });
      fs.writeFileSync(path.join(can, 'k.py'), 'newest\n');
      const pub3 = spawnSync('/bin/bash', [pub, '--state-dir', orphanDir, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '2', '--generation', '3'],
        { input: JSON.stringify({ cumulative: 1.33, state_generation: 3 }), encoding: 'utf8' });
      fs.writeFileSync(path.join(pOrph.pd, 'resume'), '1');
      await new Promise((r) => setTimeout(r, 150));
      ok(pub2.status === 0 && pub3.status === 0 &&
         fs.readFileSync(path.join(orphanDir, 'best', 'k.py'), 'utf8') === 'newest\n' &&
         JSON.parse(fs.readFileSync(path.join(orphanDir, 'STATE.json'), 'utf8')).state_generation === 3 &&
         JSON.parse(fs.readFileSync(path.join(orphanDir, 'STATE.json'), 'utf8')).cumulative === 1.33,
        'R6 P1 #1: killing paused 1->2 writer allows 1->2 (1.22x) and 2->3 (1.33x) with no orphan overwrite');

      // Separate launcher shell death cannot drop the writer's lock while paused (strictly serialized).
      const launchDir = path.join(tmpP, 'r6_p1_launcher');
      fs.mkdirSync(launchDir, { recursive: true });
      const lpd = path.join(tmpP, 'pd_launcher');
      fs.mkdirSync(lpd, { recursive: true });
      const lcan = path.join(tmpP, 'can_launch');
      fs.mkdirSync(lcan, { recursive: true });
      fs.writeFileSync(path.join(lcan, 'k.py'), 'gen1_delayed\n');
      const launcher = spawn('/bin/bash', ['-c',
        `printf '%s' '{"cumulative":1.09,"state_generation":1}' | bash '${pub}' --state-dir '${launchDir}' --canonical '${lcan}' --eval-dir '${ev}' --workflow-dir '${wf}' --expected-gen 0 --generation 1 & wait`],
        { env: { ...process.env, PYTHONPATH: pauseHook, PAUSE_DIR: lpd, PAUSE_STATE: launchDir, PAUSE_POINT: 'before', GEAK_PUBLISH_LOCK_TRIES: '2' }, stdio: 'ignore' });
      const lReady = await waitFile(path.join(lpd, 'ready'));
      launcher.kill('SIGKILL');
      await new Promise((r) => launcher.once('exit', r));
      const contenderWhileOrphan = spawnSync('/bin/bash', [pub, '--state-dir', launchDir, '--canonical', lcan, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.22, state_generation: 1 }), env: { ...process.env, GEAK_PUBLISH_LOCK_TRIES: '2' }, encoding: 'utf8' });
      ok(!lReady.includes('lock-fds=[]') && contenderWhileOrphan.status === 1 && contenderWhileOrphan.stderr.includes('could not acquire lock'),
        'R6 P1 #1: killing launcher shell keeps writer lock held so contenders stay serialized');
      fs.writeFileSync(path.join(lpd, 'resume'), '1');
      for (let i = 0; i < 60 && !fs.existsSync(path.join(launchDir, 'STATE.json')); i++) await new Promise((r) => setTimeout(r, 25));
      ok(JSON.parse(fs.readFileSync(path.join(launchDir, 'STATE.json'), 'utf8')).cumulative === 1.09,
        'R6 P1 #1: surviving serialized writer finishes gen 1 cleanly after launcher dies');
      fs.writeFileSync(path.join(lcan, 'k.py'), 'gen2_newer\n');
      const lGen2 = spawnSync('/bin/bash', [pub, '--state-dir', launchDir, '--canonical', lcan, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '1', '--generation', '2'],
        { input: JSON.stringify({ cumulative: 1.33, state_generation: 2 }), encoding: 'utf8' });
      ok(lGen2.status === 0 && JSON.parse(fs.readFileSync(path.join(launchDir, 'STATE.json'), 'utf8')).state_generation === 2,
        'R6 P1 #1: subsequent 1->2 succeeds cleanly after serialized writer exits');

      // R6 P1 #2: real SIGKILL immediately AFTER os.replace(current) (before linking best): zero EXIT trap corruption!
      const postRec = path.join(tmpP, 'leg_sigkill_post_cur');
      fs.writeFileSync(path.join(can, 'k.py'), 'stale_wave\n');
      const pPost = await runPaused(postRec, 1, 1.31, 'after', true);
      process.kill(pPost.pid, 'SIGKILL');
      await new Promise((r) => pPost.child.once('exit', r));
      ok(fs.lstatSync(path.join(postRec, 'current')).isSymbolicLink() &&
         !fs.existsSync(path.join(postRec, 'best')) && !fs.lstatSync(path.join(postRec, 'STATE.json')).isSymbolicLink() &&
         fs.existsSync(path.join(postRec, '.legacy_best_backup')),
        'R6 P1 #2: SIGKILL after current swap leaves NO restored real best/ alongside current symlink');
      const postRecRun = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', postRec], { encoding: 'utf8' });
      ok(postRecRun.status === 0 && fs.lstatSync(path.join(postRec, 'best')).isSymbolicLink() &&
         fs.lstatSync(path.join(postRec, 'STATE.json')).isSymbolicLink() &&
         fs.readFileSync(path.join(postRec, 'best', 'k.py'), 'utf8') === 'stale_wave\n' &&
         JSON.parse(fs.readFileSync(path.join(postRec, 'STATE.json'), 'utf8')).cumulative === 1.31 &&
         !fs.existsSync(path.join(postRec, '.legacy_best_backup')),
        'R6 P1 #2: --reconcile completes post-current SIGKILL migration cleanly with zero manual cleanup',
        JSON.stringify({ status: postRecRun.status, err: postRecRun.stderr }));
      const postStaleCas = spawnSync('/bin/bash', [pub, '--state-dir', postRec, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.1, state_generation: 1 }), encoding: 'utf8' });
      ok(postStaleCas.status !== 0 && postStaleCas.stderr.includes('CAS mismatch'),
        'P1 #4: stale retry expected-gen=0 rejected after post-current reconciliation');
      const postGen2 = spawnSync('/bin/bash', [pub, '--state-dir', postRec, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '1', '--generation', '2'],
        { input: JSON.stringify({ cumulative: 1.4, state_generation: 2 }), encoding: 'utf8' });
      ok(postGen2.status === 0 && JSON.parse(fs.readFileSync(path.join(postRec, 'STATE.json'), 'utf8')).state_generation === 2,
        'P1 #4: expected-gen=1 -> gen=2 succeeds after post-current reconciliation');

      // Injected os.replace failures at current, best, and STATE.json restore legacy best/ AND clear .legacy_best_backup.
      const faultHook = mkHookDir('replace_fault',
        'import os\n_rep=os.replace\ndef _r(s,d):\n if os.path.basename(d) == os.environ.get("FAULT"): raise OSError("forced " + d)\n return _rep(s,d)\nos.replace=_r\n');
      for (const fault of ['current', 'best', 'STATE.json']) {
        const fDir = path.join(tmpP, `leg_fault_${fault}`);
        fs.mkdirSync(path.join(fDir, 'best'), { recursive: true });
        fs.writeFileSync(path.join(fDir, 'best', 'k.py'), 'old\n');
        fs.writeFileSync(path.join(fDir, 'STATE.json'), JSON.stringify({ cumulative: 1.0 }));
        const fr = spawnSync('/bin/bash', [pub, '--state-dir', fDir, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
          { input: JSON.stringify({ cumulative: 1.2, state_generation: 1 }), env: { ...process.env, PYTHONPATH: faultHook, FAULT: fault }, encoding: 'utf8' });
        ok(fr.status === 1 && fs.readFileSync(path.join(fDir, 'best', 'k.py'), 'utf8') === 'old\n' &&
           JSON.parse(fs.readFileSync(path.join(fDir, 'STATE.json'), 'utf8')).cumulative === 1.0 &&
           !fs.existsSync(path.join(fDir, '.legacy_best_backup')) &&
           !fs.readdirSync(fDir).some((f) => f.startsWith('best.old_')),
          `P1 #4: injected replace failure at ${fault} restores legacy best/ and clears .legacy_best_backup`,
          JSON.stringify({ status: fr.status, entries: fs.readdirSync(fDir) }));
      }

      // Directory lock path fails closed.
      const dirLock = path.join(tmpP, 'dir_lock');
      fs.mkdirSync(path.join(dirLock, '.publish.lock'), { recursive: true });
      const dlRes = spawnSync('/bin/bash', [pub, '--state-dir', dirLock, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.2, state_generation: 1 }), encoding: 'utf8' });
      ok(dlRes.status === 1 && dlRes.stderr.includes('lock path is a directory'),
        'P1 #4: directory at .publish.lock fails closed');

      // Live OS lock contention: never breaks a live holder based on elapsed time.
      const lockDir = path.join(tmpP, 'live_lock');
      fs.mkdirSync(lockDir, { recursive: true });
      const lockFile = path.join(lockDir, '.publish.lock');
      const holder = spawn('python3', ['-c',
        'import fcntl, sys, time\nf = open(sys.argv[1], "a+")\nfcntl.flock(f.fileno(), fcntl.LOCK_EX)\n' +
        'sys.stdout.write("LOCKED\\n"); sys.stdout.flush()\ntime.sleep(0.8)\n', lockFile]);
      await new Promise((resolve) => holder.stdout.once('data', resolve));
      const blocked = spawnSync('/bin/bash', [pub, '--state-dir', lockDir, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.5, state_generation: 1 }), env: { ...process.env, GEAK_PUBLISH_LOCK_TRIES: '4' }, encoding: 'utf8' });
      ok(blocked.status === 1 && blocked.stderr.includes('could not acquire lock') && !fs.existsSync(path.join(lockDir, 'current')),
        'P1 #4: live OS flock is never broken by elapsed time');
      await new Promise((resolve) => holder.once('exit', resolve));
      const afterRelease = spawnSync('/bin/bash', [pub, '--state-dir', lockDir, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.5, state_generation: 1 }), encoding: 'utf8' });
      ok(afterRelease.status === 0 && JSON.parse(fs.readFileSync(path.join(lockDir, 'STATE.json'), 'utf8')).cumulative === 1.5,
        'P1 #4: publish succeeds immediately after live flock holder exits');
    } finally { fs.rmSync(tmpP, { recursive: true, force: true }); }

    // P1 B: explicit failure, unacknowledged receipt, and mismatched generation on per-round memory under STATE_DIR.
    for (const [tag, memObj, wantReason] of [
      ['ok_false', { insights: [], ok: false, note: 'disk' }, 'disk'],
      ['unack', { insights: [] }, 'memory_persist_unacknowledged'],
      ['gen_mismatch', { insights: [], state_persisted: true, state_generation: 99 }, 'memory_persist_generation_mismatch'],
    ]) {
      const mb = await runScenario({
        args: { state_dir: '/state', update_experience: 'on' },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }],
        memory: memObj,
        validation: { geomean: 1.12, status: 'accepted', final_patch_bytes: 100, has_material_diff: true },
      });
      ok(mb.result.validation_status === 'state_persist_failed' &&
         mb.result.state_persist?.unresolved_writer?.reason === wantReason &&
         !mb.call('update_experience') && !mb.call('kb:write'),
        `P1 B: memory receipt (${tag}) triggers state_persist_failed (${wantReason}) and suppresses KB`,
        JSON.stringify({ vs: mb.result.validation_status, sp: mb.result.state_persist }));
    }
    const dirMd = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'director.md'), 'utf8');
    ok(dirMd.includes('bottleneck_now, best_per_case, state_generation}') && dirMd.includes('$STATE_DIR/current/GENERATION'),
      'P1 B: roles/director.md documents state_generation derived from current/GENERATION');

    // P1 C: resumed report block inside an enclosing Git parent repo AND absent/unset KERNEL_PATH_ORIG.
    const tlMdR4 = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'tech_lead.md'), 'utf8');
    const rawRepR4 = tlMdR4.match(/## PHASE=report[\s\S]*?```bash\n([\s\S]*?)\n   ```/)[1].split('   mkdir -p "$EVAL_DIR/optimized"')[0];
    const tmpC = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-r4c-'));
    try {
      const sh = (cmd, cwd) => execSync(cmd, { cwd, stdio: ['ignore', 'pipe', 'pipe'], env: {
        ...process.env, GIT_CONFIG_GLOBAL: '/dev/null', GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t',
        GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@t' } }).toString();
      const parentRepo = path.join(tmpC, 'repo'), orig = path.join(tmpC, 'orig'), ev = path.join(parentRepo, 'exp'), ws = path.join(tmpC, 'ws');
      fs.mkdirSync(ev, { recursive: true }); fs.mkdirSync(orig, { recursive: true }); fs.mkdirSync(ws, { recursive: true });
      fs.writeFileSync(path.join(parentRepo, 'README.md'), 'outer\n');
      sh('git init -q && git add -A && git commit -qm outer', parentRepo);
      fs.writeFileSync(path.join(orig, 'k.py'), 'ORIGINAL\n');
      fs.writeFileSync(path.join(ws, 'k.py'), 'ORIGINAL\n');
      sh(`git init -q && git add -A && git commit -qm orig && git rev-parse HEAD > '${ev}/.original_base'`, ws);
      fs.writeFileSync(path.join(ws, 'k.py'), 'WAVE1\n');
      sh(`git add -A && git commit -qm w1 && git rev-parse HEAD > '${ev}/.wave_base'`, ws);
      fs.writeFileSync(path.join(ws, 'k.py'), 'WAVE2\n');
      sh('git add -A && git commit -qm w2', ws);
      // Mismatch original inside enclosing parent git repo MUST fail closed to 0 bytes.
      fs.writeFileSync(path.join(orig, 'k.py'), 'MISMATCHED\n');
      const cBad = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', rawRepR4], {
        encoding: 'utf8', env: { PATH: '/usr/bin:/bin', RESUMED_WAVE: 'true', WORKSPACE: ws, EVAL_DIR: ev, KERNEL_PATH_ORIG: orig },
      });
      ok(cBad.status === 0 && fs.statSync(path.join(ev, 'final_patch.diff')).size === 0,
        'P1 C: mismatched original inside enclosing Git worktree fails closed to 0-byte final_patch.diff',
        JSON.stringify({ status: cBad.status, stderr: cBad.stderr }));
      // Missing & unset KERNEL_PATH_ORIG MUST fail closed to 0 bytes.
      for (const [tag, kp] of [['missing', orig + '-gone'], ['unset', undefined]]) {
        const envC = { PATH: '/usr/bin:/bin', RESUMED_WAVE: 'true', WORKSPACE: ws, EVAL_DIR: ev };
        if (kp !== undefined) envC.KERNEL_PATH_ORIG = kp;
        const cr = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', rawRepR4], { encoding: 'utf8', env: envC });
        ok(cr.status === 0 && fs.statSync(path.join(ev, 'final_patch.diff')).size === 0,
          `P1 C: ${tag} KERNEL_PATH_ORIG fails closed to 0-byte final_patch.diff`);
      }
      // Valid original inside enclosing parent git repo succeeds and applies cleanly.
      fs.writeFileSync(path.join(orig, 'k.py'), 'ORIGINAL\n');
      const cOk = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', rawRepR4], {
        encoding: 'utf8', env: { PATH: '/usr/bin:/bin', RESUMED_WAVE: 'true', WORKSPACE: ws, EVAL_DIR: ev, KERNEL_PATH_ORIG: orig },
      });
      ok(cOk.status === 0 && fs.statSync(path.join(ev, 'final_patch.diff')).size > 0 &&
         spawnSync('git', ['apply', '--check', path.join(ev, 'final_patch.diff')], { cwd: orig }).status === 0,
        'P1 C: matching original inside enclosing Git worktree verifies and exposes final_patch.diff');
    } finally { fs.rmSync(tmpC, { recursive: true, force: true }); }

    // P1 D: EVO defers weaker 1.03x after explicit rollback-proven false on 1.09x; 1.12x overtakes normally.
    const evoSrc = fs.readFileSync(LANE_PATH, 'utf8');
    const evoPrefix = stripExport(evoSrc);
    const runEvo = async (seq) => {
      const calls = [], logs = [];
      const handlers = [
        [/^evo:(.+)$/, (p, m) => {
          const cmd = m[1], archive = `${E}/evolution_archive`, idx = p.includes('round_1') ? 1 : 2, h = String(idx).repeat(64);
          const rc = { ok: true, command: cmd, archive };
          if (cmd === 'prepare') rc.receipt = { workspace: `${E}/round_${idx}/engineer_0/workspace`, materialized_canonical_source_id: h, requested_parent_id: 'INCUMBENT', donors: [] };
          if (cmd === 'check-patch') { rc.patch_sha256 = h; rc.patch_object_path = `${archive}/objects/${h}`; }
          return { exit_code: 0, stdout: JSON.stringify(rc), stderr: '' };
        }],
        [/^director:setup$/, () => ({ eval_dir: E, workspace: `${E}/workspace`, baseline_dir: `${E}/baseline`, kernel_name: 'k', device_gfx: 'gfx950', device_target: 'mi355x', device_name: 'MI355X', physical_cu_count: 256, baseline_frozen: true, baseline_callable: 'm:f', gpu_requirement: { kind: 'single' }, task_declaration: { required_gpu_count: null, ut_total_s: 0, evidence: [] } })],
        [/^tech_lead:analyze$/, () => ({ kernel_type: 'gemm', roadmap_summary: 'opt', candidate_directions: [], kk_operator: null, kk_language: null, kk_refs: [] })],
        [/^benchmark_engineer$/, () => ({ commandment_path: `${E}/COMMANDMENT.md`, correctness_cmd: 'c', benchmark_cmd: 'b', baseline_per_case: [{ name: 'c1', baseline_ms: 1 }], baseline_geomean_ms: 1, num_test_cases: 1, reliable: true })],
        [/^tech_lead:(re)?plan r(\d+)/, (_p, m) => {
          const sp = seq[Number(m[2]) - 1];
          return sp ? { stop: false, reasoning: 't', directions: [{ id: `d${m[2]}`, title: `d${m[2]}`, specialty: 'memory', prompt: 'p' }] } : { stop: true, reasoning: 'done', directions: [] };
        }],
        [/^(eng|deep) ([^:]+):/, (_p, m) => { const sp = seq[Number(m[2].slice(1)) - 1]; return { engineer_id: m[2], status: 'ok', speedup_geomean: sp, speedup_arithmetic: sp, per_case: perCase(sp), patch_file: `${E}/p.diff`, measurement_valid: true }; }],
        [/^verify (\S+)/, (_p, m) => { const sp = seq[Number(m[1].slice(1)) - 1]; return { status: 'verified', correctness: 'pass', verified_geomean: sp, verified_arithmetic: sp, per_case: perCase(sp), graph_safe: 'yes' }; }],
        [/^commit r(\d+)$/, (_p, m) => (Number(m[1]) === 1 ? { committed: false, failure_phase: 'post_apply', rollback_proven: true, note: 'fail_r1' } : { committed: true, current_best_diff: `${E}/b.diff` })],
        [/^commit final$/, () => ({ committed: true, current_best_diff: `${E}/b.diff` })],
        [/^tech_lead:memory /, () => ({ insights: [], ledger: [], bottleneck_now: 'compute' })],
        [/^storage:reclaim/, () => ({ ok: true })],
        [/^tech_lead:report$/, () => ({ final_speedup_geomean: Math.max(...seq), final_speedup_arithmetic: Math.max(...seq), rounds: seq.length, budget_used: seq.length, report_path: `${E}/r.md`, final_patch: `${E}/f.diff`, per_case: perCase(Math.max(...seq)) })],
        [/^director:validate$/, () => ({ kernel_name: 'k', director_verified_speedup_geomean: Math.max(...seq), director_verified_speedup_arithmetic: Math.max(...seq), validation_status: 'accepted', correctness: 'pass', timing_basis: 'clean', per_case: perCase(Math.max(...seq)), final_patch: `${E}/f.diff`, final_patch_bytes: 200 })],
      ];
      const fn = new AsyncFunction('agent', 'parallel', 'pipeline', 'phase', 'log', 'workflow', 'args', 'budget', evoPrefix);
      const res = await fn(
        async (p, o = {}) => { calls.push({ label: o.label, prompt: p }); for (const [re, h] of handlers) { const m = String(o.label || '').match(re); if (m) return h(p, m); } throw new Error(`unscripted ${o.label}`); },
        (ts) => Promise.all(ts.map((t) => t())),
        async (items, ...sts) => Promise.all(items.map(async (it, i) => { let v = it; for (const st of sts) v = await st(v, it, i); return v; })),
        () => {}, (m) => logs.push(String(m)), async () => null,
        { kernel_path: '/k', workflow_dir: '/wf', exp_root: '/x/exp', budget: 12, gpu_ids: '0', agent_timeout_ms: 0, update_experience: 'off', use_learned_kb: 'false', warm_start: 'off', mode: 'optimize', optimizer: 'evo', evolution_source_paths: ['k.py'] }, {},
      );
      return { res, calls, logs, call: (l) => calls.find((c) => c.label === l) };
    };
    const evoDefer = await runEvo([1.09, 1.03]);
    ok(!evoDefer.call('commit r2') && !!evoDefer.call('commit final') && evoDefer.res.final_speedup === 1.09 &&
       extractInputJson(evoDefer.call('eng d2:memory').prompt, 'RETAINED_BEST') === undefined,
      'P1 D: EVO defers 1.03x after rollback-proven false 1.09x, promotes 1.09x, and never seeds RETAINED_BEST');
    const evoOver = await runEvo([1.09, 1.12]);
    ok(!!evoOver.call('commit r2') && !evoOver.call('commit final') && evoOver.res.final_speedup === 1.12,
      'P1 D: EVO allows stronger 1.12x round to overtake and install normally');

    // P1 E: retry guard checks git status exit code AND --untracked-files=all.
    const tmpE = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-r4e-'));
    try {
      const ws = path.join(tmpE, 'ws'), ev = path.join(tmpE, 'ev');
      fs.mkdirSync(ws); fs.mkdirSync(ev);
      const rE = await runScenario({ args: { routing: true }, setup: { eval_dir: ev, workspace: ws }, rounds: [{ directions: [{ id: 'd1', speedup: 1.03 }] }], commitMid: {}, commitRetry: { committed: false, note: 'probe' } });
      const retrySh = rE.call('commit r1 retry').prompt.split('```bash\n')[1].split('\n```')[0];
      fs.writeFileSync(path.join(ev, '.commit_pre_head_r1'), 'abc0123\n');
      const stErr = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c',
        'git(){ printf "%s\\n" "$*" >&2; case "$*" in *status*) return 128;; *rev-parse*) echo abc0123;; esac; return 0; }\n' + retrySh],
        { encoding: 'utf8', env: { PATH: '/usr/bin:/bin' } });
      ok(stErr.status !== 0 && !/apply |add -A|commit -q/.test(stErr.stderr),
        'P1 E: retry guard aborts before mutation when git status exits 128');
      const envG = { PATH: '/usr/bin:/bin', GIT_CONFIG_GLOBAL: '/dev/null', GIT_CONFIG_NOSYSTEM: '1', GIT_OPTIONAL_LOCKS: '0' };
      execFileSync('git', ['init', '-q'], { cwd: ws, env: envG });
      execFileSync('git', ['config', 'user.email', 't@t'], { cwd: ws, env: envG });
      execFileSync('git', ['config', 'user.name', 't'], { cwd: ws, env: envG });
      execFileSync('git', ['config', 'status.showUntrackedFiles', 'no'], { cwd: ws, env: envG });
      fs.writeFileSync(path.join(ws, 'k.py'), 'base\n');
      execFileSync('git', ['add', 'k.py'], { cwd: ws, env: envG });
      execFileSync('git', ['commit', '-qm', 'base'], { cwd: ws, env: envG });
      const sha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: ws, env: envG, encoding: 'utf8' }).trim();
      fs.writeFileSync(path.join(ev, '.commit_pre_head_r1'), sha + '\n');
      fs.writeFileSync(path.join(ws, 'sneaky.py'), 'untracked\n');
      const untr = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', retrySh], { cwd: ws, encoding: 'utf8', env: envG });
      ok(untr.status !== 0 && untr.stderr.includes('not clean') &&
         execFileSync('git', ['rev-parse', 'HEAD'], { cwd: ws, env: envG, encoding: 'utf8' }).trim() === sha,
        'P1 E: retry guard catches untracked file despite status.showUntrackedFiles=no');
    } finally { fs.rmSync(tmpE, { recursive: true, force: true }); }

    // P1 F: real-Git post-apply commit rejection rollback proof + unproven rollback quarantine + diff-export decoupling.
    const tmpF = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-r4f-'));
    try {
      const envF = { PATH: '/bin:/usr/bin', GIT_CONFIG_GLOBAL: '/dev/null', GIT_CONFIG_NOSYSTEM: '1', GIT_OPTIONAL_LOCKS: '0' };
      const ws = path.join(tmpF, 'ws'), pFile = path.join(tmpF, 'round_1', 'engineer_0', 'best_patch.diff');
      fs.mkdirSync(ws); fs.mkdirSync(path.dirname(pFile), { recursive: true });
      const gitF = (...a) => execFileSync('git', a, { cwd: ws, env: envF, encoding: 'utf8' });
      gitF('init', '-q'); gitF('config', 'user.email', 't@t'); gitF('config', 'user.name', 't');
      fs.writeFileSync(path.join(ws, 'k.py'), 'baseline\n'); gitF('add', 'k.py'); gitF('commit', '-qm', 'base');
      const preSha = gitF('rev-parse', 'HEAD').trim();
      fs.writeFileSync(path.join(ws, 'k.py'), 'candidate\n'); fs.writeFileSync(pFile, gitF('diff')); gitF('checkout', '--', '.');
      const sF = await runScenario({ setup: { eval_dir: tmpF, workspace: ws }, rounds: [{ directions: [{ id: 'd1', speedup: 1.09 }] }], commitMid: { committed: false, failure_phase: 'post_apply', rollback_proven: true }, commitFinal: { committed: false, failure_phase: 'post_apply', rollback_proven: true }, validation: { geomean: 1, final_patch_bytes: 0 } });
      const blkF = sF.call('commit r1').prompt.split('```bash\n')[1].split('\n```')[0];
      const rbOk = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c',
        'git(){ if [[ "$*" == *"commit -q"* ]]; then echo "commit rejected" >&2; return 1; fi; command git "$@"; }\n' + blkF],
        { cwd: ws, encoding: 'utf8', env: envF });
      ok(rbOk.status === 1 && rbOk.stdout.includes('ROLLBACK_PROVEN=true') &&
         fs.readFileSync(path.join(ws, 'k.py'), 'utf8') === 'baseline\n' && gitF('show', ':k.py') === 'baseline\n' &&
         gitF('rev-parse', 'HEAD').trim() === preSha,
        'P1 F: real-Git post-apply commit rejection restores worktree+index and prints ROLLBACK_PROVEN=true',
        JSON.stringify({ status: rbOk.status, out: rbOk.stdout, err: rbOk.stderr }));
      const rbFail = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c',
        'git(){ if [[ "$*" == *"commit -q"* ]] || [[ "$*" == *"reset --hard"* ]]; then return 1; fi; command git "$@"; }\n' + blkF],
        { cwd: ws, encoding: 'utf8', env: envF });
      ok(rbFail.status === 1 && rbFail.stdout.includes('ROLLBACK_PROVEN=false'),
        'P1 F: failed reset --hard prints ROLLBACK_PROVEN=false');
      gitF('reset', '--hard', preSha); gitF('clean', '-fd');
      // Diff-export failure after real git commit still exits 0 and prints COMMITTED_HEAD + DIFF_EXPORT_FAILED=true.
      const diffBlk = blkF.replace(/'[^']*current_best\.diff'/, "'/nonexistent_dir_r4f/current_best.diff'");
      const dfRes = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', diffBlk], { cwd: ws, encoding: 'utf8', env: envF });
      const postSha = gitF('rev-parse', 'HEAD').trim();
      ok(dfRes.status === 0 && postSha !== preSha && dfRes.stdout.includes(`COMMITTED_HEAD=${postSha}`) &&
         dfRes.stderr.includes('DIFF_EXPORT_FAILED=true'),
        'P1 F: diff-export failure after commit preserves COMMITTED_HEAD without reporting failed commit');
      // Non-routed {committed:false} without rollback_proven:true quarantines on both mid-loop and final commits.
      for (const [tag, opts] of [
        ['mid_unproven', { rounds: [{ directions: [{ id: 'd1', speedup: 1.09 }] }], commitMid: { committed: false, note: 'hook' } }],
        ['final_unproven', { rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }], commitFinal: { committed: false, rollback_proven: false, note: 'hook' } }],
        ['mid_false_explicit', { rounds: [{ directions: [{ id: 'd1', speedup: 1.09 }] }], commitMid: { committed: false, rollback_proven: false, note: 'hook' } }],
      ]) {
        const q = await runScenario(opts);
        ok(q.result.stopped_by === 'commit_ambiguous_quarantine' && q.result.commit_failure?.reason === 'commit_failed_unproven_rollback' &&
           !q.call('director:validate') && !q.call('tech_lead:report'),
          `P1 F: non-routed ${tag} quarantines instead of falling through`);
      }
      // Diff-export failure reported with committed:true advances roundsCommitted and avoids duplicate commit final.
      const dfLane = await runScenario({
        rounds: [{ directions: [{ id: 'd1', speedup: 1.09 }] }],
        commitMid: { committed: true, head_sha: postSha, current_best_diff: '', diff_export_failed: true },
        validation: { geomean: 1.09, status: 'accepted', final_patch_bytes: 100, has_material_diff: true },
      });
      ok(dfLane.result.warm_start.rounds_committed === 1 && !dfLane.call('commit final') &&
         dfLane.logs.some((l) => l.includes('current_best.diff export failed')),
        'P1 F: committed:true with diff_export_failed avoids duplicate promotion');
    } finally { fs.rmSync(tmpF, { recursive: true, force: true }); }
  }

  // Round 5 Stage 3 regression checks (P1 #1-#4).
  {
    const dirMdR5 = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'director.md'), 'utf8');
    const bmkMdR5 = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'benchmark_engineer.md'), 'utf8');
    const ignoreLines = dirMdR5.split('\n').filter((l) => l.includes('printf') && l.includes('> .gitignore'));
    ok(ignoreLines.length === 2 && ignoreLines.every((l) => l.includes("'/test_harness.py'")),
      'P1 #1: both director.md .gitignore lines exclude /test_harness.py');
    ok(dirMdR5.includes('publish_state.sh" --reconcile --state-dir "$STATE_DIR"'),
      'P1 #4: director.md runs publish_state.sh --reconcile before treating absent best/ as wave 1');
    const excBlock = bmkMdR5.match(/```bash\n(if \[ -d "\$WORKSPACE\/\.git" \][\s\S]*?)\n```/)?.[1];
    ok(!!excBlock && bmkMdR5.includes('.git/info/exclude'),
      'P1 #1: benchmark_engineer.md documents .git/info/exclude guard for untracked test_harness.py');

    // P1 #1 + #2 real-Git benchmark-to-commit test (generated test_harness.py + unrelated stray file + status.showUntrackedFiles=no).
    const tmpR5 = fs.mkdtempSync(path.join(os.tmpdir(), "GEAK Joe's r5-"));
    try {
      const ws = path.join(tmpR5, 'ws'), pFile = path.join(tmpR5, 'cand.patch');
      fs.mkdirSync(ws, { recursive: true });
      const envG = { ...process.env, GIT_CONFIG_GLOBAL: '/dev/null', GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t',
        GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@t' };
      const git = (...a) => execFileSync('git', a, { cwd: ws, env: envG, encoding: 'utf8' });
      fs.writeFileSync(path.join(ws, 'k.py'), 'base\n');
      git('init', '-q');
      spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', ignoreLines[1]], { cwd: ws, env: envG });
      git('add', '-A'); git('commit', '-qm', 'base');
      const preSha = git('rev-parse', 'HEAD').trim();
      git('config', 'status.showUntrackedFiles', 'no');
      fs.writeFileSync(path.join(ws, 'k.py'), 'opt\n');
      fs.writeFileSync(pFile, git('diff'));
      git('checkout', '--', '.');
      fs.writeFileSync(path.join(ws, 'test_harness.py'), 'print("bench")\n');
      spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', excBlock], { cwd: ws, env: { ...envG, WORKSPACE: ws } });
      const sMid = await runScenario({ setup: { eval_dir: tmpR5, workspace: ws }, rounds: [{ directions: [{ id: 'd1', speedup: 1.09 }] }],
        commitMid: { committed: false, preflight_failed: true, rollback_proven: false }, validation: { geomean: 1, final_patch_bytes: 0 } });
      const sRetry = await runScenario({ args: { routing: true }, setup: { eval_dir: tmpR5, workspace: ws },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.09 }] }],
        commitMid: { note: 'no_verdict' }, commitRetry: { committed: false, note: 'stop' },
        validation: { geomean: 1, final_patch_bytes: 0 } });
      const sFin = await runScenario({ setup: { eval_dir: tmpR5, workspace: ws }, rounds: [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
        commitFinal: { committed: false, preflight_failed: true, rollback_proven: false }, validation: { geomean: 1, final_patch_bytes: 0 } });
      const shqR5 = (s) => `'${String(s).replace(/'/g, "'\\''")}'`;
      const extractBlk = (prompt) => {
        const b = prompt.split('```bash\n')[1].split('\n```')[0];
        const m = b.match(/git apply ('(?:[^']|'\\'')*')/);
        return m ? b.split(m[1]).join(shqR5(pFile)) : b;
      };
      const blkMid = extractBlk(sMid.call('commit r1').prompt);
      const blkRetry = extractBlk(sRetry.call('commit r1 retry').prompt);
      const blkFin = extractBlk(sFin.call('commit final').prompt);
      fs.writeFileSync(path.join(tmpR5, '.commit_pre_head_r1'), preSha + '\n');
      ok(!sMid.call('commit r1').prompt.includes('preceded git apply') &&
         sMid.call('commit r1').prompt.includes('PREFLIGHT_FAILED=true'),
        'P1 #2: commit prompt removes pre-apply exception and documents PREFLIGHT_FAILED=true');

      // 1a. Generated test_harness.py present: all three blocks succeed without staging test_harness.py.
      for (const [tag, blk] of [['mid', blkMid], ['retry', blkRetry], ['final', blkFin]]) {
        git('reset', '--hard', preSha);
        const rr = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', blk], { cwd: ws, env: envG, encoding: 'utf8' });
        const committedFiles = git('show', '--name-only', '--pretty=format:', 'HEAD').trim();
        const diffText = fs.readFileSync(path.join(tmpR5, 'current_best.diff'), 'utf8');
        ok(rr.status === 0 && rr.stdout.includes('COMMITTED_HEAD=') &&
           committedFiles === 'k.py' && !diffText.includes('test_harness.py') &&
           fs.existsSync(path.join(ws, 'test_harness.py')),
          `P1 #1: ${tag} commit succeeds with generated test_harness.py excluded from diff`,
          JSON.stringify({ status: rr.status, err: rr.stderr, committedFiles }));
      }
      // 1b. Rollback preserves generated test_harness.py.
      git('reset', '--hard', preSha);
      const rbHarness = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c',
        'git(){ if [[ "$*" == *"commit -q"* ]]; then return 1; fi; command git "$@"; }\n' + blkMid],
        { cwd: ws, env: envG, encoding: 'utf8' });
      ok(rbHarness.status === 1 && rbHarness.stdout.includes('ROLLBACK_PROVEN=true') &&
         fs.readFileSync(path.join(ws, 'k.py'), 'utf8') === 'base\n' &&
         fs.existsSync(path.join(ws, 'test_harness.py')),
        'P1 #1: rollback preserves generated test_harness.py and prints ROLLBACK_PROVEN=true');
      // 1c. Unrelated untracked file alongside test_harness.py blocks all three BEFORE apply with PREFLIGHT_FAILED=true.
      fs.writeFileSync(path.join(ws, 'stray.py'), 'oops\n');
      for (const [tag, blk] of [['mid', blkMid], ['retry', blkRetry], ['final', blkFin]]) {
        const pfRes = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', blk], { cwd: ws, env: envG, encoding: 'utf8' });
        ok(pfRes.status === 1 && pfRes.stdout.includes('PREFLIGHT_FAILED=true') &&
           pfRes.stdout.includes('ROLLBACK_PROVEN=false') && !pfRes.stdout.includes('ROLLBACK_PROVEN=true') &&
           git('rev-parse', 'HEAD').trim() === preSha && fs.readFileSync(path.join(ws, 'k.py'), 'utf8') === 'base\n',
          `P1 #1/#2: unrelated stray.py fails ${tag} preflight with PREFLIGHT_FAILED=true and ROLLBACK_PROVEN=false`);
      }
      // 2a. git status exit 128 fails preflight with PREFLIGHT_FAILED=true and ROLLBACK_PROVEN=false.
      fs.unlinkSync(path.join(ws, 'stray.py'));
      const stFail = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c',
        'git(){ if [[ "$*" == *"status --porcelain"* ]]; then return 128; fi; command git "$@"; }\n' + blkMid],
        { cwd: ws, env: envG, encoding: 'utf8' });
      ok(stFail.status === 1 && stFail.stdout.includes('PREFLIGHT_FAILED=true') &&
         stFail.stdout.includes('ROLLBACK_PROVEN=false') && !stFail.stdout.includes('ROLLBACK_PROVEN=true'),
        'P1 #2: git status exit 128 prints PREFLIGHT_FAILED=true and ROLLBACK_PROVEN=false');
    } finally { fs.rmSync(tmpR5, { recursive: true, force: true }); }

    // P1 #2 host receipt quarantine tests (non-routed).
    for (const [tag, receipt] of [
      ['pf_false_rb', { committed: false, preflight_failed: true, rollback_proven: false, note: 'dirty' }],
      ['pf_conflicting_rb_true', { committed: false, preflight_failed: true, rollback_proven: true, note: 'conflict' }],
      ['note_not_clean', { committed: false, rollback_proven: true, note: 'commit: canonical workspace not clean' }],
      ['note_status_failed', { committed: false, rollback_proven: true, note: 'commit: git status failed' }],
    ]) {
      const q = await runScenario({
        args: { update_experience: 'on' },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }, { directions: [{ id: 'd2', speedup: 1.15 }] }],
        commitMid: receipt, commitFinal: receipt, validation: { geomean: 1.01, final_patch_bytes: 0 },
      });
      ok(q.result.validation_status === 'failed' && q.result.stopped_by === 'commit_ambiguous_quarantine' &&
         q.result.commit_failure?.quarantined === true && q.result.commit_failure?.reason === 'commit_preflight_failed' &&
         !q.call('commit r2') && !q.call('commit final') && !q.call('tech_lead:memory r1') &&
         !q.call('tech_lead:report') && !q.call('director:validate') && !q.call('update_experience') && !q.call('kb:write'),
        `P1 #2: non-routed ${tag} quarantines with commit_preflight_failed and halts all downstream work`,
        JSON.stringify({ vs: q.result.validation_status, stop: q.result.stopped_by, cf: q.result.commit_failure }));
    }

    // P1 #3: generic { ok: true } without state_persisted: true under STATE_DIR fails closed.
    for (const [tag, setupExtra, expGen] of [
      ['fresh', {}, 1],
      ['resumed', { resumed: true, prior_state: { cumulative: 1.01, state_generation: 1 } }, 2],
    ]) {
      const okOnly = await runScenario({
        args: { state_dir: '/state', update_experience: 'on' },
        setup: setupExtra,
        rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }, { directions: [{ id: 'd2', speedup: 1.15 }] }],
        memory: () => ({ insights: [], ok: true, state_generation: expGen }),
        validation: { geomean: 1.12, status: 'accepted', final_patch_bytes: 80, has_material_diff: true },
      });
      ok(okOnly.result.validation_status === 'state_persist_failed' && okOnly.result.stopped_by === 'state_persist_failed' &&
         okOnly.result.state_persist?.unresolved_writer?.reason === 'memory_persist_unacknowledged' &&
         !okOnly.call('tech_lead:plan r2') && !okOnly.call('tech_lead:memory r2') && !okOnly.call('commit final') &&
         !okOnly.call('state:persist final') && !okOnly.call('update_experience') && !okOnly.call('kb:write'),
        `P1 #3: ${tag} ok:true without state_persisted:true triggers state_persist_failed and stops all writes`,
        JSON.stringify({ vs: okOnly.result.validation_status, sp: okOnly.result.state_persist }));
    }
    const okWithFalse = await runScenario({
      args: { state_dir: '/state', update_experience: 'on' },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }],
      memory: () => ({ insights: [], ok: false, state_persisted: true, state_generation: 1, note: 'explicit_err' }),
      validation: { geomean: 1.12, status: 'accepted', final_patch_bytes: 80, has_material_diff: true },
    });
    ok(okWithFalse.result.validation_status === 'state_persist_failed' &&
       okWithFalse.result.state_persist?.unresolved_writer?.reason === 'explicit_err',
      'P1 #3: explicit ok:false overrides state_persisted:true and fails closed');
    const okWithBoth = await runScenario({
      args: { state_dir: '/state', update_experience: 'on' },
      setup: { resumed: true, prior_state: { cumulative: 1.01, state_generation: 1 } },
      rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }, { directions: [{ id: 'd2', speedup: 1.15 }] }],
      memory: (_r, p) => ({ insights: [], ok: true, state_persisted: true, state_generation: extractInputJson(p, 'STATE_GENERATION') }),
      validation: { geomean: 1.15, status: 'accepted', final_patch_bytes: 80, has_material_diff: true },
    });
    ok(okWithBoth.result.validation_status === 'accepted' &&
       extractInputJson(okWithBoth.call('tech_lead:memory r2').prompt, 'EXPECTED_STATE_GENERATION') === 2 &&
       extractInputJson(okWithBoth.call('tech_lead:memory r2').prompt, 'STATE_GENERATION') === 3,
      'P1 #3: state_persisted:true with matching generation succeeds and advances expected parent 2 -> 3');
  }

  // Round 6 Stage 3 regressions (P1 #3 end-to-end validation harness replay + P1 #4 failure_phase / contradictory notes).
  {
    const dirMdR6 = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'director.md'), 'utf8');
    const bmkMdR6 = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'benchmark_engineer.md'), 'utf8');
    const tlMdR6 = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'tech_lead.md'), 'utf8');
    const guardR6 = bmkMdR6.split('Keep the canonical Git tree clean')[1].split('```bash\n')[1].split('\n```')[0];
    const canonSetupR6 = dirMdR6.slice(dirMdR6.indexOf('   for d in baseline workspace; do')).split('```')[0];
    const reportR6 = tlMdR6.split('1. Write the cumulative final patch')[1].split('```bash\n')[1].split('   mkdir -p "$EVAL_DIR/optimized"')[0];
    const valR6 = dirMdR6.split('2. Build a fresh validation workspace from the ORIGINAL path:')[1].split('```bash\n')[1].split('\n   ```')[0];

    for (const hasOriginalRunner of [false, true]) {
      const tmpH = fs.mkdtempSync(path.join(os.tmpdir(), `geak679-r6hr-${hasOriginalRunner ? 'orig' : 'gen'}-`));
      try {
        const ev = path.join(tmpH, 'eval'), ws = path.join(ev, 'workspace'), vws = path.join(ev, 'validation_workspace');
        const orig = path.join(tmpH, 'orig'), wf = path.join(tmpH, 'wf'), patch = path.join(ev, 'round_1/engineer_0/best_patch.diff');
        for (const d of [ws, orig, path.join(wf, 'scripts'), path.dirname(patch)]) fs.mkdirSync(d, { recursive: true });
        fs.writeFileSync(path.join(wf, 'scripts/materialize_workspace.sh'), 'set -eu\nmkdir -p "$4"\ncp -R "$2/." "$4/"\n');
        fs.writeFileSync(path.join(wf, 'scripts/gpu_lock.sh'), 'set -eu\nshift\nexec "$@"\n');
        fs.writeFileSync(path.join(orig, 'k.py'), 'x=1\n');
        if (hasOriginalRunner) fs.writeFileSync(path.join(orig, 'test_harness.py'), 'import k,sys\nprint("ORIGINAL", sys.argv[1], k.x)\n');
        fs.writeFileSync(path.join(ev, 'original_kernel_path.txt'), orig + '\n');
        const envH = { PATH: '/usr/bin:/bin', HOME: tmpH, GIT_CONFIG_GLOBAL: '/dev/null', GIT_CONFIG_NOSYSTEM: '1',
          WORKSPACE: ws, SKILL_DIR: wf, EVAL_DIR: ev, KERNEL_PATH_ORIG: orig, PYTHONDONTWRITEBYTECODE: '1' };
        const shH = (cmd, cwd = ws) => spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', 'set -euo pipefail\n' + cmd], { cwd, env: envH, encoding: 'utf8' });
        ok(shH(canonSetupR6).status === 0, `R6 P1 #3 (${hasOriginalRunner ? 'orig' : 'gen'}): canonical setup succeeds`);
        if (!hasOriginalRunner) fs.writeFileSync(path.join(ws, 'test_harness.py'), 'import k,sys\nprint("GENERATED", sys.argv[1], k.x)\n');
        ok(shH(guardR6).status === 0, `R6 P1 #3 (${hasOriginalRunner ? 'orig' : 'gen'}): benchmark guard succeeds`);
        if (!hasOriginalRunner) {
          ok(fs.existsSync(path.join(ev, 'generated_test_harness.py')), 'R6 P1 #3 (gen): immutable generated_test_harness.py saved in EVAL_DIR');
        } else {
          ok(!fs.existsSync(path.join(ev, 'generated_test_harness.py')), 'R6 P1 #3 (orig): original runner does not create generated_test_harness.py');
        }
        fs.writeFileSync(path.join(ws, 'k.py'), 'x=2\n');
        fs.writeFileSync(patch, shH('git diff').stdout);
        shH('git checkout -- k.py');
        const sc = await runScenario({ setup: { workspace: ws, eval_dir: ev }, rounds: [{ directions: [{ id: 'd1', speedup: 1.09 }] }] });
        const cBlk = sc.call('commit r1').prompt.split('```bash\n')[1].split('\n```')[0];
        const m = cBlk.match(/git apply ('(?:[^']|'\\'')*')/);
        const cBlkUse = m ? cBlk.split(m[1]).join(`'${patch.replace(/'/g, "'\\''")}'`) : cBlk;
        ok(shH(cBlkUse).status === 0 && shH(reportR6).status === 0 &&
           !fs.readFileSync(path.join(ev, 'final_patch.diff'), 'utf8').includes('test_harness.py'),
          `R6 P1 #3 (${hasOriginalRunner ? 'orig' : 'gen'}): commit & final_patch.diff exclude test_harness.py`);
        const valRun = shH(valR6);
        ok(valRun.status === 0 && fs.readFileSync(path.join(vws, 'k.py'), 'utf8') === 'x=2\n' &&
           fs.existsSync(path.join(vws, 'test_harness.py')),
          `R6 P1 #3 (${hasOriginalRunner ? 'orig' : 'gen'}): fresh validation_workspace has optimized k.py and test_harness.py`,
          JSON.stringify({ status: valRun.status, err: valRun.stderr }));
        const cRun = shH('python3 test_harness.py --correctness', vws);
        const bRun = shH('python3 test_harness.py --full-benchmark', vws);
        const expectTag = hasOriginalRunner ? 'ORIGINAL' : 'GENERATED';
        ok(cRun.status === 0 && bRun.status === 0 &&
           cRun.stdout.includes(`${expectTag} --correctness 2`) && bRun.stdout.includes(`${expectTag} --full-benchmark 2`),
          `R6 P1 #3 (${hasOriginalRunner ? 'orig' : 'gen'}): --correctness and --full-benchmark both pass with ${expectTag} runner`,
          JSON.stringify({ c: [cRun.status, cRun.stdout, cRun.stderr], b: [bRun.status, bRun.stdout, bRun.stderr] }));
      } finally { fs.rmSync(tmpH, { recursive: true, force: true }); }
    }

    // R6 P1 #4: rendered FAILURE_PHASE markers + contradictory notes + missing failure_phase + routed malformed preflight + legitimate post_apply rollback.
    const tmpP4 = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-r6p4-'));
    try {
      const ws = path.join(tmpP4, 'ws'), pFile = path.join(tmpP4, 'cand.patch');
      fs.mkdirSync(ws, { recursive: true });
      const envG = { ...process.env, GIT_CONFIG_GLOBAL: '/dev/null', GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t', GIT_COMMITTER_NAME: 't', GIT_COMMITTER_EMAIL: 't@t' };
      fs.writeFileSync(path.join(ws, 'k.py'), 'base\n');
      execFileSync('git', ['init', '-q'], { cwd: ws, env: envG });
      execFileSync('git', ['add', '-A'], { cwd: ws, env: envG });
      execFileSync('git', ['commit', '-qm', 'base'], { cwd: ws, env: envG });
      fs.writeFileSync(path.join(ws, 'k.py'), 'opt\n');
      fs.writeFileSync(pFile, execFileSync('git', ['diff'], { cwd: ws, env: envG, encoding: 'utf8' }));
      execFileSync('git', ['checkout', '--', '.'], { cwd: ws, env: envG });
      const sBlk = await runScenario({ setup: { eval_dir: tmpP4, workspace: ws }, rounds: [{ directions: [{ id: 'd1', speedup: 1.09 }] }] });
      const rawBlk = sBlk.call('commit r1').prompt.split('```bash\n')[1].split('\n```')[0];
      const mm = rawBlk.match(/git apply ('(?:[^']|'\\'')*')/);
      const blk = mm ? rawBlk.split(mm[1]).join(`'${pFile.replace(/'/g, "'\\''")}'`) : rawBlk;
      fs.writeFileSync(path.join(ws, 'dirty.py'), 'x\n');
      const pfOut = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', blk], { cwd: ws, env: envG, encoding: 'utf8' });
      ok(pfOut.status === 1 && pfOut.stdout.includes('FAILURE_PHASE=preflight') && pfOut.stdout.includes('PREFLIGHT_FAILED=true') && pfOut.stdout.includes('ROLLBACK_PROVEN=false'),
        'R6 P1 #4: rendered commit emits FAILURE_PHASE=preflight on dirty workspace');
      fs.unlinkSync(path.join(ws, 'dirty.py'));
      const rbOut = spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', 'git(){ if [[ "$*" == *"commit -q"* ]]; then return 1; fi; command git "$@"; }\n' + blk], { cwd: ws, env: envG, encoding: 'utf8' });
      ok(rbOut.status === 1 && rbOut.stdout.includes('FAILURE_PHASE=post_apply') && rbOut.stdout.includes('ROLLBACK_PROVEN=true'),
        'R6 P1 #4: rendered commit emits FAILURE_PHASE=post_apply and ROLLBACK_PROVEN=true on post-apply rollback');
    } finally { fs.rmSync(tmpP4, { recursive: true, force: true }); }

    for (const note of ['dirty', 'canonical_not_clean', 'HEAD moved', 'git status exited 128']) {
      for (const phase of [undefined, 'post_apply']) {
        const receipt = { committed: false, rollback_proven: true, note, ...(phase ? { failure_phase: phase } : {}) };
        const q = await runScenario({
          args: { update_experience: 'on' },
          rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }, { directions: [{ id: 'd2', speedup: 1.15 }] }],
          commitMid: receipt, commitFinal: receipt, validation: { geomean: 1.01, final_patch_bytes: 0 },
        });
        ok(q.result.validation_status === 'failed' && q.result.stopped_by === 'commit_ambiguous_quarantine' &&
           q.result.commit_failure?.reason === 'commit_preflight_failed' && !q.call('commit r2') &&
           !q.call('tech_lead:memory r1') && !q.call('tech_lead:report') && !q.call('director:validate'),
          `R6 P1 #4: contradictory note "${note}" (phase=${phase || 'omit'}) quarantines as commit_preflight_failed`);
      }
    }
    for (const [tag, receipt] of [
      ['missing_phase', { committed: false, rollback_proven: true, note: 'conflict' }],
      ['none_phase', { committed: false, failure_phase: 'none', rollback_proven: true, note: 'conflict' }],
    ]) {
      const q = await runScenario({ rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }], commitMid: receipt });
      ok(q.result.validation_status === 'failed' && q.result.commit_failure?.reason === 'commit_failed_unproven_rollback',
        `R6 P1 #4: non-routed ${tag} quarantines as commit_failed_unproven_rollback`);
    }
    for (const stage of ['mid', 'final']) {
      for (const malformed of [{ preflight_failed: true, rollback_proven: true }, { failure_phase: 'preflight' }]) {
        const q = await runScenario({
          args: { routing: true, update_experience: 'on' },
          rounds: stage === 'mid' ? [{ directions: [{ id: 'd1', speedup: 1.12 }] }] : [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
          commitMid: malformed, commitFinal: malformed, commitRetry: { committed: true },
        });
        ok(q.result.validation_status === 'failed' && q.result.commit_failure?.quarantined === true &&
           !q.call('commit r1 retry') && !q.call('commit final retry') && !q.call('director:validate'),
          `R6 P1 #4: routed malformed ${JSON.stringify(malformed)} at ${stage} quarantines with ZERO retry`);
      }
    }
    const legitPost = await runScenario({
      rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }, { directions: [{ id: 'd2', speedup: 1.15 }] }],
      commitMid: (r) => (r === 1
        ? { committed: false, failure_phase: 'post_apply', preflight_failed: false, rollback_proven: true, note: 'git apply failed; rolled back cleanly' }
        : { committed: true, current_best_diff: `${E}/best.diff` }),
      validation: { geomean: 1.15, status: 'accepted', final_patch_bytes: 100, has_material_diff: true },
    });
    ok(legitPost.result.validation_status === 'accepted' && legitPost.result.final_speedup === 1.15 && !!legitPost.call('commit r2'),
      'R6 P1 #4: legitimate post_apply rollback continues cleanly to r2 install');
  }

  // Round 7 Stage 3 regressions (P1 #1-#4: successConflict, noteParity, rebind, double-fault rollback).
  {
    // R7 P1 #1: contradictory positive receipts quarantine across non-routed, routed initial, and routed retry.
    const conflictReceipts = [
      { committed: true, failure_phase: 'post_apply', rollback_proven: true, note: 'git apply failed; rolled back cleanly' },
      { committed: true, failure_phase: 'post_apply', rollback_proven: true, note: 'HEAD moved' },
      { committed: true, failure_phase: 'preflight', note: 'HEAD moved' },
    ];
    for (const mode of ['initial', 'routed', 'retry']) {
      for (const fail of conflictReceipts) {
        const s = await runScenario({
          args: { state_dir: '/temp-state', routing: mode !== 'initial', update_experience: 'on' },
          rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }],
          commitMid: mode === 'retry' ? {} : fail,
          commitRetry: fail,
          validation: { geomean: 1, final_patch_bytes: 0 },
        });
        const retryAud = (s.result.routing?.audit || []).filter((e) => e.event === 'commit_retry');
        ok(s.result.validation_status === 'failed' && s.result.commit_failure?.quarantined === true &&
           !s.call('tech_lead:memory r1') && !s.call('tech_lead:report') && !s.call('director:validate') &&
           (mode !== 'initial' || s.result.commit_failure?.reason === 'commit_contradictory_receipt' || s.result.commit_failure?.reason === 'commit_preflight_failed') &&
           (mode !== 'routed' || !s.call('commit r1 retry')) &&
           (mode !== 'retry' || (retryAud.length === 1 && retryAud[0].committed === false && retryAud[0].explicit_fail === true)),
          `R7 P1 #1 (${mode}): contradictory committed=true quarantines without memory dispatch`,
          JSON.stringify({ vs: s.result.validation_status, cf: s.result.commit_failure?.reason, retryAud }));
      }
      for (const good of [
        { committed: true },
        { committed: true, failure_phase: 'none', note: 'git status is clean' },
        { committed: true, failure_phase: 'none', preflight_failed: false, rollback_proven: false, note: 'commit complete' },
        { committed: true, diff_export_failed: true },
      ]) {
        const s = await runScenario({
          args: { state_dir: '/temp-state', routing: mode !== 'initial', update_experience: 'on' },
          rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }],
          commitMid: mode === 'retry' ? {} : good,
          commitRetry: good,
          validation: { geomean: 1.12, status: 'accepted', final_patch_bytes: 80, has_material_diff: true },
        });
        const retryAud = (s.result.routing?.audit || []).filter((e) => e.event === 'commit_retry');
        ok(s.result.validation_status === 'accepted' && s.result.warm_start.rounds_committed === 1 &&
           (mode !== 'retry' || (retryAud.length === 1 && retryAud[0].committed === true && retryAud[0].explicit_fail === false)),
          `R7 P1 #1 (${mode}): valid positive control (${JSON.stringify(good)}) confirms commit`);
      }
    }

    // R7 P1 #2: affirmative clean-tree rollback proof notes continue cleanly; negative notes stay quarantined.
    for (const note of [
      'git apply failed; git status is clean',
      'git apply failed; no untracked files remain',
      'git apply failed; zero untracked files',
      'git apply failed; reset to PRE_HEAD',
      'git apply failed; rollback restored PRE_HEAD; git status clean',
      'preflight passed, git apply failed; rolled back cleanly',
      'git apply failed; rolled back cleanly',
    ]) {
      const s = await runScenario({
        args: { update_experience: 'on' },
        rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }, { directions: [{ id: 'd2', speedup: 1.15 }] }],
        commitMid: (r) => (r === 1
          ? { committed: false, failure_phase: 'post_apply', preflight_failed: false, rollback_proven: true, note }
          : { committed: true, failure_phase: 'none' }),
        validation: { geomean: 1.15, status: 'accepted', final_patch_bytes: 100, has_material_diff: true },
      });
      ok(s.result.validation_status === 'accepted' && s.result.final_speedup === 1.15 && !!s.call('commit r2'),
        `R7 P1 #2: affirmative proof note continues to r2 (${note})`,
        JSON.stringify({ vs: s.result.validation_status, stop: s.result.stopped_by, reason: s.result.commit_failure?.reason }));
    }
    for (const note of [
      'dirty', 'canonical_not_clean', 'HEAD moved', 'git status exited 128',
      'commit: canonical workspace not clean', 'commit: git status failed',
      'untracked file stray.py', 'missing pin', 'HEAD moved during preflight',
      'no untracked files; HEAD moved',
    ]) {
      const q = await runScenario({
        rounds: [{ directions: [{ id: 'd1', speedup: 1.12 }] }, { directions: [{ id: 'd2', speedup: 1.15 }] }],
        commitMid: { committed: false, failure_phase: 'post_apply', preflight_failed: false, rollback_proven: true, note },
      });
      ok(q.result.validation_status === 'failed' && q.result.commit_failure?.reason === 'commit_preflight_failed' && !q.call('commit r2'),
        `R7 P1 #2: negative note stays quarantined (${note})`);
    }

    // R7 P1 #3: resumed wave runner provenance (original_kernel_path.txt, snapshot refresh without path file, ambiguous fail-closed, repo-owned untouched).
    const dirMdR7 = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'director.md'), 'utf8');
    const bmkMdR7 = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'roles', 'benchmark_engineer.md'), 'utf8');
    ok(dirMdR7.includes('printf \'%s\\n\' "$KERNEL_PATH_ORIG" > "$EVAL_DIR/original_kernel_path.txt"'),
      'R7 P1 #3: director.md DEEP-MODE resume writes original_kernel_path.txt');
    const guardR7 = bmkMdR7.split('Keep the canonical Git tree clean')[1].split('```bash\n')[1].split('\n```')[0];
    const valR7 = dirMdR7.split('2. Build a fresh validation workspace from the ORIGINAL path:')[1].split('```bash\n')[1].split('\n   ```')[0];
    for (const mode of ['with_path_file', 'missing_path_with_snapshot', 'ambiguous_fail_closed', 'original_repo_runner']) {
      const tmpR7 = fs.mkdtempSync(path.join(os.tmpdir(), `geak679-r7rb-${mode}-`));
      try {
        const ev = path.join(tmpR7, 'eval'), ws = path.join(ev, 'workspace'), bl = path.join(ev, 'baseline'), vws = path.join(ev, 'validation_workspace');
        const orig = path.join(tmpR7, 'orig'), wf = path.join(tmpR7, 'wf');
        for (const d of [ws, bl, orig, path.join(wf, 'scripts')]) fs.mkdirSync(d, { recursive: true });
        fs.writeFileSync(path.join(wf, 'scripts/materialize_workspace.sh'), 'set -eu\nmkdir -p "$4"\ncp -R "$2/." "$4/"\n');
        fs.writeFileSync(path.join(orig, 'k.py'), 'x=1\n');
        fs.writeFileSync(path.join(ws, 'k.py'), 'x=1\n');
        const envR7 = { PATH: '/usr/bin:/bin', HOME: tmpR7, GIT_CONFIG_GLOBAL: '/dev/null', GIT_CONFIG_NOSYSTEM: '1',
          WORKSPACE: ws, SKILL_DIR: wf, EVAL_DIR: ev, KERNEL_PATH_ORIG: orig, PYTHONDONTWRITEBYTECODE: '1' };
        const shR7 = (cmd, cwd = ws) => spawnSync('/bin/bash', ['--noprofile', '--norc', '-c', 'set -euo pipefail\n' + cmd], { cwd, env: envR7, encoding: 'utf8' });
        shR7('git init -q && git -c user.name=t -c user.email=t@t add -A && git -c user.name=t -c user.email=t@t commit -qm base');
        fs.writeFileSync(path.join(ws, 'k.py'), 'x=2\n');
        fs.writeFileSync(path.join(ev, 'final_patch.diff'), shR7('git diff').stdout);
        shR7('git checkout -- k.py');
        if (mode === 'with_path_file' || mode === 'original_repo_runner') {
          fs.writeFileSync(path.join(ev, 'original_kernel_path.txt'), orig + '\n');
        }
        if (mode === 'original_repo_runner') {
          fs.writeFileSync(path.join(orig, 'test_harness.py'), 'print("REPO_ORIG")\n');
          fs.writeFileSync(path.join(bl, 'test_harness.py'), 'print("REPO_ORIG")\n');
          fs.writeFileSync(path.join(ws, 'test_harness.py'), 'print("LOCAL_FIX")\n');
        } else {
          fs.writeFileSync(path.join(bl, 'test_harness.py'), 'import sys; sys.exit("obsolete prior workspace binding")\n');
          if (mode !== 'ambiguous_fail_closed') {
            fs.writeFileSync(path.join(ev, 'generated_test_harness.py'), 'import sys; sys.exit("obsolete prior workspace binding")\n');
            fs.chmodSync(path.join(ev, 'generated_test_harness.py'), 0o444);
          }
          fs.writeFileSync(path.join(ws, 'test_harness.py'), 'import sys, k; print("REBOUND", sys.argv[1], k.x)\n');
        }
        const gRes = shR7(guardR7);
        if (mode === 'ambiguous_fail_closed') {
          ok(gRes.status !== 0 && gRes.stderr.includes('ambiguous test_harness.py provenance'),
            'R7 P1 #3 (ambiguous): missing original_kernel_path.txt without snapshot fails closed');
        } else if (mode === 'original_repo_runner') {
          ok(gRes.status === 0 && !fs.existsSync(path.join(ev, 'generated_test_harness.py')) &&
             fs.readFileSync(path.join(orig, 'test_harness.py'), 'utf8').includes('REPO_ORIG'),
            'R7 P1 #3 (orig): repo-owned runner preserved untouched and no snapshot created');
        } else {
          const vRes = shR7(valR7);
          const cRes = shR7('python3 test_harness.py --correctness', vws);
          const bRes = shR7('python3 test_harness.py --full-benchmark', vws);
          ok(gRes.status === 0 && vRes.status === 0 && cRes.status === 0 && bRes.status === 0 &&
             cRes.stdout.includes('REBOUND --correctness 2') && bRes.stdout.includes('REBOUND --full-benchmark 2'),
            `R7 P1 #3 (${mode}): relocated runner refreshes snapshot and passes fresh validation`,
            JSON.stringify({ g: [gRes.status, gRes.stderr], v: [vRes.status, vRes.stderr], c: [cRes.status, cRes.stdout, cRes.stderr] }));
        }
      } finally { fs.rmSync(tmpR7, { recursive: true, force: true }); }
    }

    // R7 P1 #4: double-fault interrupted legacy rollback (dangling best -> current/best + absent current).
    const tmpR7P = fs.mkdtempSync(path.join(os.tmpdir(), 'geak679-r7df-'));
    try {
      const pub = path.join(ROOT, 'kernel_workflow', 'scripts', 'publish_state.sh');
      const wf = path.join(tmpR7P, 'wf'), can = path.join(tmpR7P, 'can'), ev = path.join(tmpR7P, 'ev');
      fs.mkdirSync(path.join(wf, 'scripts'), { recursive: true }); fs.mkdirSync(can, { recursive: true }); fs.mkdirSync(ev, { recursive: true });
      fs.writeFileSync(path.join(wf, 'scripts/materialize_workspace.sh'), 'set -eu\nmkdir -p "$4"\ncp "$2/k.py" "$4/k.py"\n');
      fs.writeFileSync(path.join(can, 'k.py'), 'replacement\n');

      // (a) Real kill strictly after os.unlink(best) and BEFORE os.unlink(current) during STATE.json replace failure rollback.
      const stA = path.join(tmpR7P, 'df_kill_best'), scA = path.join(tmpR7P, 'scA');
      fs.mkdirSync(path.join(stA, 'best'), { recursive: true }); fs.mkdirSync(scA, { recursive: true });
      fs.writeFileSync(path.join(stA, 'best/k.py'), 'legacy\n');
      fs.writeFileSync(path.join(stA, 'STATE.json'), JSON.stringify({ cumulative: 1.04 }));
      fs.writeFileSync(path.join(scA, 'sitecustomize.py'),
        'import os, signal\n_rep, _unl = os.replace, os.unlink\n' +
        'def rep(s, d):\n if os.path.basename(d) == "STATE.json": raise OSError("forced STATE.json")\n return _rep(s, d)\n' +
        'def unl(p):\n v = _unl(p)\n if os.path.basename(p) == "best": os.kill(os.getpid(), signal.SIGKILL)\n return v\n' +
        'os.replace, os.unlink = rep, unl\n');
      const kRes = spawnSync('/bin/bash', [pub, '--state-dir', stA, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.09, state_generation: 1 }), env: { ...process.env, PYTHONPATH: scA }, encoding: 'utf8' });
      const curExistsAfterKill = fs.existsSync(path.join(stA, 'current'));
      const bestExistsAfterKill = (() => { try { fs.lstatSync(path.join(stA, 'best')); return true; } catch { return false; } })();
      const rbMarkerAfterKill = fs.existsSync(path.join(stA, '.publish_rollback'));
      const recA1 = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stA], { encoding: 'utf8' });
      const recA2 = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stA], { encoding: 'utf8' });
      const legAfterRec = !fs.existsSync(path.join(stA, 'current')) &&
        !fs.lstatSync(path.join(stA, 'best')).isSymbolicLink() &&
        fs.readFileSync(path.join(stA, 'best/k.py'), 'utf8') === 'legacy\n' &&
        JSON.parse(fs.readFileSync(path.join(stA, 'STATE.json'), 'utf8')).cumulative === 1.04 &&
        !fs.existsSync(path.join(stA, '.legacy_best_backup')) &&
        !fs.existsSync(path.join(stA, '.publish_rollback'));
      const pubA = spawnSync('/bin/bash', [pub, '--state-dir', stA, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.15, state_generation: 1 }), encoding: 'utf8' });
      ok(kRes.signal === 'SIGKILL' && curExistsAfterKill && !bestExistsAfterKill && rbMarkerAfterKill &&
         recA1.status === 0 && recA2.status === 0 && legAfterRec && pubA.status === 0 &&
         fs.readFileSync(path.join(stA, 'best/k.py'), 'utf8') === 'replacement\n' &&
         JSON.parse(fs.readFileSync(path.join(stA, 'STATE.json'), 'utf8')).cumulative === 1.15,
        'R8 P1 #3 (kill after best unlink, before current unlink): reconcile restores legacy 1.04x and gen 1 succeeds',
        JSON.stringify({ sig: kRes.signal, curExistsAfterKill, bestExistsAfterKill, rbMarkerAfterKill, r1: recA1.status, r2: recA2.status, legAfterRec, pubA: [pubA.status, pubA.stderr] }));

      // (a2) Real kill after both rollback unlinks (os.unlink(current)) also restores legacy state.
      const stA2 = path.join(tmpR7P, 'df_kill_current'), scA2 = path.join(tmpR7P, 'scA2');
      fs.mkdirSync(path.join(stA2, 'best'), { recursive: true }); fs.mkdirSync(scA2, { recursive: true });
      fs.writeFileSync(path.join(stA2, 'best/k.py'), 'legacy\n');
      fs.writeFileSync(path.join(stA2, 'STATE.json'), JSON.stringify({ cumulative: 1.04 }));
      fs.writeFileSync(path.join(scA2, 'sitecustomize.py'),
        'import os, signal\n_rep, _unl = os.replace, os.unlink\n' +
        'def rep(s, d):\n if os.path.basename(d) == "STATE.json": raise OSError("forced STATE.json")\n return _rep(s, d)\n' +
        'def unl(p):\n v = _unl(p)\n if os.path.basename(p) == "current": os.kill(os.getpid(), signal.SIGKILL)\n return v\n' +
        'os.replace, os.unlink = rep, unl\n');
      const kRes2 = spawnSync('/bin/bash', [pub, '--state-dir', stA2, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.09, state_generation: 1 }), env: { ...process.env, PYTHONPATH: scA2 }, encoding: 'utf8' });
      const recA2a = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stA2], { encoding: 'utf8' });
      const pubA2 = spawnSync('/bin/bash', [pub, '--state-dir', stA2, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.15, state_generation: 1 }), encoding: 'utf8' });
      ok(kRes2.signal === 'SIGKILL' && recA2a.status === 0 && pubA2.status === 0 &&
         fs.readFileSync(path.join(stA2, 'best/k.py'), 'utf8') === 'replacement\n' &&
         JSON.parse(fs.readFileSync(path.join(stA2, 'STATE.json'), 'utf8')).cumulative === 1.15 &&
         !fs.existsSync(path.join(stA2, '.publish_rollback')),
        'R7 P1 #4 (kill after both unlinks): reconcile restores usable legacy state and gen 1 succeeds');

      // (a3) Normal post-switch crash (no .publish_rollback marker): valid gen 1 wins and stale 0->1 fails CAS.
      const stFwd = path.join(tmpR7P, 'df_fwd_switch'), scFwd = path.join(tmpR7P, 'scFwd');
      fs.mkdirSync(path.join(stFwd, 'best'), { recursive: true }); fs.mkdirSync(scFwd, { recursive: true });
      fs.writeFileSync(path.join(stFwd, 'best/k.py'), 'legacy\n');
      fs.writeFileSync(path.join(stFwd, 'STATE.json'), JSON.stringify({ cumulative: 1.04 }));
      fs.writeFileSync(path.join(scFwd, 'sitecustomize.py'),
        'import os, signal\n_rep = os.replace\n' +
        'def rep(s, d):\n v = _rep(s, d)\n if os.path.basename(d) == "current": os.kill(os.getpid(), signal.SIGKILL)\n return v\n' +
        'os.replace = rep\n');
      const kFwd = spawnSync('/bin/bash', [pub, '--state-dir', stFwd, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.09, state_generation: 1 }), env: { ...process.env, PYTHONPATH: scFwd }, encoding: 'utf8' });
      const recFwd = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stFwd], { encoding: 'utf8' });
      const staleFwd = spawnSync('/bin/bash', [pub, '--state-dir', stFwd, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.15, state_generation: 1 }), encoding: 'utf8' });
      ok(kFwd.signal === 'SIGKILL' && !fs.existsSync(path.join(stFwd, '.publish_rollback')) &&
         recFwd.status === 0 && JSON.parse(fs.readFileSync(path.join(stFwd, 'STATE.json'), 'utf8')).cumulative === 1.09 &&
         !fs.readdirSync(stFwd).some((n) => /^\.(?:publish_rollback\.staged|rb_cur|rb_best|rb_state)\.[0-9]+$/.test(n)) &&
         staleFwd.status === 1 && staleFwd.stderr.includes('generation CAS mismatch'),
        'R8 P1 #3 (normal post-switch kill without rollback marker): valid gen 1 wins, stale staged cleaned, and stale 0->1 fails CAS');

      // R9 P1 #1 (legacy persistent ENOSPC starting at .state.tmp_<pid>): pre-staged rollback restores legacy 1.04x immediately.
      const hasStagedFiles = (dir) => fs.readdirSync(dir).some((n) => /^\.(?:publish_rollback\.staged|rb_cur|rb_best|rb_state)\.[0-9]+$/.test(n));
      const stE1 = path.join(tmpR7P, 'enospc_legacy'), scE1 = path.join(tmpR7P, 'scE1');
      fs.mkdirSync(path.join(stE1, 'best'), { recursive: true }); fs.mkdirSync(scE1, { recursive: true });
      fs.writeFileSync(path.join(stE1, 'best/k.py'), 'legacy\n');
      fs.writeFileSync(path.join(stE1, 'STATE.json'), JSON.stringify({ cumulative: 1.04 }));
      fs.writeFileSync(path.join(scE1, 'sitecustomize.py'),
        'import builtins, errno, os\n' +
        '_sym, _open = os.symlink, builtins.open\nfull = False\n' +
        'def sym(s, d, *a, **kw):\n global full\n if os.path.basename(d).startswith(".state.tmp_"): full = True\n if full: raise OSError(errno.ENOSPC, "No free inodes", d)\n return _sym(s, d, *a, **kw)\n' +
        'def op(p, mode="r", *a, **kw):\n if full and "w" in mode and not os.path.exists(p): raise OSError(errno.ENOSPC, "No free inodes", p)\n return _open(p, mode, *a, **kw)\n' +
        'os.symlink, builtins.open = sym, op\n');
      const e1Res = spawnSync('/bin/bash', [pub, '--state-dir', stE1, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.09, state_generation: 1 }), env: { ...process.env, PYTHONPATH: scE1 }, encoding: 'utf8' });
      const e1ImmOk = e1Res.status === 1 && !fs.existsSync(path.join(stE1, 'current')) &&
        !fs.lstatSync(path.join(stE1, 'best')).isSymbolicLink() &&
        fs.readFileSync(path.join(stE1, 'best/k.py'), 'utf8') === 'legacy\n' &&
        JSON.parse(fs.readFileSync(path.join(stE1, 'STATE.json'), 'utf8')).cumulative === 1.04 &&
        !fs.existsSync(path.join(stE1, '.legacy_best_backup')) &&
        !fs.existsSync(path.join(stE1, '.publish_rollback')) &&
        !hasStagedFiles(stE1);
      const e1Rec1 = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stE1], { encoding: 'utf8' });
      const e1Rec2 = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stE1], { encoding: 'utf8' });
      const e1Pub = spawnSync('/bin/bash', [pub, '--state-dir', stE1, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.15, state_generation: 1 }), encoding: 'utf8' });
      ok(e1ImmOk && e1Rec1.status === 0 && e1Rec2.status === 0 && e1Pub.status === 0 &&
         fs.readFileSync(path.join(stE1, 'best/k.py'), 'utf8') === 'replacement\n' &&
         JSON.parse(fs.readFileSync(path.join(stE1, 'STATE.json'), 'utf8')).cumulative === 1.15 &&
         !hasStagedFiles(stE1),
        'R9 P1 #1 (legacy persistent ENOSPC): immediate rollback restores 1.04x gen 0 and retry 0->1 succeeds at 1.15x',
        JSON.stringify({ st: e1Res.status, e1ImmOk, r1: e1Rec1.status, r2: e1Rec2.status, pub: [e1Pub.status, e1Pub.stderr] }));

      // R9 P1 #1 (non-legacy persistent ENOSPC starting at .state.tmp_<pid> after STATE.json removed): pre-staged symlinks restore gen 1 immediately.
      const stE2 = path.join(tmpR7P, 'enospc_nonlegacy'), scE2 = path.join(tmpR7P, 'scE2');
      const canE2 = path.join(tmpR7P, 'canE2');
      fs.mkdirSync(canE2, { recursive: true }); fs.mkdirSync(scE2, { recursive: true });
      fs.writeFileSync(path.join(canE2, 'k.py'), 'gen1\n');
      const e2Seed = spawnSync('/bin/bash', [pub, '--state-dir', stE2, '--canonical', canE2, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.04, state_generation: 1 }), encoding: 'utf8' });
      fs.writeFileSync(path.join(canE2, 'k.py'), 'gen2\n');
      fs.writeFileSync(path.join(scE2, 'sitecustomize.py'),
        'import builtins, errno, os\n' +
        '_rep, _sym, _open = os.replace, os.symlink, builtins.open\nfull = False\n' +
        'def rep(s, d):\n v = _rep(s, d)\n if os.path.basename(d) == "current" and not full:\n  st = os.path.join(os.path.dirname(d), "STATE.json")\n  if os.path.lexists(st): os.unlink(st)\n return v\n' +
        'def sym(s, d, *a, **kw):\n global full\n if os.path.basename(d).startswith(".state.tmp_"): full = True\n if full: raise OSError(errno.ENOSPC, "No free inodes", d)\n return _sym(s, d, *a, **kw)\n' +
        'def op(p, mode="r", *a, **kw):\n if full and "w" in mode and not os.path.exists(p): raise OSError(errno.ENOSPC, "No free inodes", p)\n return _open(p, mode, *a, **kw)\n' +
        'os.replace, os.symlink, builtins.open = rep, sym, op\n');
      const e2Res = spawnSync('/bin/bash', [pub, '--state-dir', stE2, '--canonical', canE2, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '1', '--generation', '2'],
        { input: JSON.stringify({ cumulative: 1.09, state_generation: 2 }), env: { ...process.env, PYTHONPATH: scE2 }, encoding: 'utf8' });
      const e2ImmState = (() => { try { return JSON.parse(fs.readFileSync(path.join(stE2, 'STATE.json'), 'utf8')); } catch { return null; } })();
      const e2ImmOk = e2Res.status === 1 && e2ImmState && e2ImmState.cumulative === 1.04 && e2ImmState.state_generation === 1 &&
        fs.readFileSync(path.join(stE2, 'best/k.py'), 'utf8') === 'gen1\n' &&
        fs.readlinkSync(path.join(stE2, 'best')) === 'current/best' &&
        fs.readlinkSync(path.join(stE2, 'STATE.json')) === 'current/STATE.json' &&
        !fs.existsSync(path.join(stE2, '.publish_rollback')) && !hasStagedFiles(stE2);
      const e2Rec1 = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stE2], { encoding: 'utf8' });
      const e2Rec2 = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stE2], { encoding: 'utf8' });
      const e2Pub = spawnSync('/bin/bash', [pub, '--state-dir', stE2, '--canonical', canE2, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '1', '--generation', '2'],
        { input: JSON.stringify({ cumulative: 1.15, state_generation: 2 }), encoding: 'utf8' });
      ok(e2Seed.status === 0 && e2ImmOk && e2Rec1.status === 0 && e2Rec2.status === 0 && e2Pub.status === 0 &&
         fs.readFileSync(path.join(stE2, 'best/k.py'), 'utf8') === 'gen2\n' &&
         JSON.parse(fs.readFileSync(path.join(stE2, 'STATE.json'), 'utf8')).cumulative === 1.15 &&
         JSON.parse(fs.readFileSync(path.join(stE2, 'STATE.json'), 'utf8')).state_generation === 2 &&
         !hasStagedFiles(stE2),
        'R9 P1 #1 (non-legacy persistent ENOSPC): immediate rollback restores gen 1 (1.04x) and retry 1->2 succeeds at 1.15x',
        JSON.stringify({ seed: e2Seed.status, st: e2Res.status, e2ImmOk, e2ImmState, r1: e2Rec1.status, r2: e2Rec2.status, pub: [e2Pub.status, e2Pub.stderr] }));

      // R9 P1 #1 (early ENOSPC during rollback pre-staging): aborts with zero public mutations.
      const stE3 = path.join(tmpR7P, 'enospc_stage'), scE3 = path.join(tmpR7P, 'scE3');
      fs.mkdirSync(path.join(stE3, 'best'), { recursive: true }); fs.mkdirSync(scE3, { recursive: true });
      fs.writeFileSync(path.join(stE3, 'best/k.py'), 'legacy\n');
      fs.writeFileSync(path.join(stE3, 'STATE.json'), JSON.stringify({ cumulative: 1.04 }));
      fs.writeFileSync(path.join(scE3, 'sitecustomize.py'),
        'import builtins, errno, os\n_open = builtins.open\n' +
        'def op(p, mode="r", *a, **kw):\n if os.path.basename(str(p)).startswith(".publish_rollback.staged."): raise OSError(errno.ENOSPC, "No space", p)\n return _open(p, mode, *a, **kw)\n' +
        'builtins.open = op\n');
      const e3Res = spawnSync('/bin/bash', [pub, '--state-dir', stE3, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.09, state_generation: 1 }), env: { ...process.env, PYTHONPATH: scE3 }, encoding: 'utf8' });
      ok(e3Res.status === 1 && !fs.existsSync(path.join(stE3, 'current')) &&
         !fs.lstatSync(path.join(stE3, 'best')).isSymbolicLink() &&
         fs.readFileSync(path.join(stE3, 'best/k.py'), 'utf8') === 'legacy\n' &&
         !fs.existsSync(path.join(stE3, '.legacy_best_backup')) &&
         !fs.existsSync(path.join(stE3, '.publish_rollback')) && !hasStagedFiles(stE3),
        'R9 P1 #1 (early ENOSPC during pre-staging): aborts cleanly with zero public mutations');

      // (a4) Hygiene #2: symlink best.old_* backup target is rejected BEFORE unlinking dangling best symlink.
      const stSym = path.join(tmpR7P, 'df_sym_backup'), realTarget = path.join(tmpR7P, 'sym_target');
      fs.mkdirSync(stSym, { recursive: true }); fs.mkdirSync(realTarget, { recursive: true });
      fs.writeFileSync(path.join(realTarget, 'k.py'), 'outside\n');
      const symBak = path.join(stSym, 'best.old_g_1_1_1');
      fs.symlinkSync(realTarget, symBak);
      fs.symlinkSync('current/best', path.join(stSym, 'best'));
      fs.writeFileSync(path.join(stSym, '.legacy_best_backup'), symBak + '\n');
      const recSym = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stSym], { encoding: 'utf8' });
      ok(recSym.status === 1 && fs.lstatSync(path.join(stSym, 'best')).isSymbolicLink() &&
         fs.existsSync(path.join(stSym, '.legacy_best_backup')),
        'R8 Hygiene #2 (symlink best.old_* backup): reconcile fails closed before unlinking managed best symlink');

      // (b) Synthetic dangling best -> current/best with absent current, intact best.old_*, and .legacy_best_backup.
      const stB = path.join(tmpR7P, 'df_dangling');
      const oldB = path.join(stB, 'best.old_g_1_1_1');
      fs.mkdirSync(oldB, { recursive: true });
      fs.writeFileSync(path.join(oldB, 'k.py'), 'legacy_b\n');
      fs.writeFileSync(path.join(stB, 'STATE.json'), JSON.stringify({ cumulative: 1.04 }));
      fs.symlinkSync('current/best', path.join(stB, 'best'));
      fs.writeFileSync(path.join(stB, '.legacy_best_backup'), oldB + '\n');
      const recB = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stB], { encoding: 'utf8' });
      ok(recB.status === 0 && !fs.lstatSync(path.join(stB, 'best')).isSymbolicLink() &&
         fs.readFileSync(path.join(stB, 'best/k.py'), 'utf8') === 'legacy_b\n' &&
         !fs.existsSync(path.join(stB, '.legacy_best_backup')),
        'R7 P1 #4 (dangling best -> current/best): reconcile restores real best/ and clears marker',
        JSON.stringify({ status: recB.status, err: recB.stderr }));
      const pubB = spawnSync('/bin/bash', [pub, '--state-dir', stB, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.16, state_generation: 1 }), encoding: 'utf8' });
      ok(pubB.status === 0 && JSON.parse(fs.readFileSync(path.join(stB, 'STATE.json'), 'utf8')).cumulative === 1.16,
        'R7 P1 #4 (dangling best): subsequent gen-1 publish succeeds');

      // (c) Dangling best -> current/best with missing/invalid backup fails closed AND retains .legacy_best_backup.
      const stC = path.join(tmpR7P, 'df_bad_backup');
      fs.mkdirSync(stC, { recursive: true });
      fs.symlinkSync('current/best', path.join(stC, 'best'));
      fs.writeFileSync(path.join(stC, '.legacy_best_backup'), path.join(stC, 'best.old_missing') + '\n');
      const recC = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stC], { encoding: 'utf8' });
      ok(recC.status === 1 && fs.existsSync(path.join(stC, '.legacy_best_backup')),
        'R7 P1 #4 (invalid backup + dangling best): reconcile exits 1 and retains .legacy_best_backup');

      // R10 P1: when .publish_rollback activation fails (ENOSPC), legacy rollback unlinks current FIRST then best,
      // so SIGKILL after either unlink recovers legacy 1.04x across 2x --reconcile and permits 0->1 retry at 1.15x.
      for (const killTarget of ['current', 'best']) {
        const stR10 = path.join(tmpR7P, `r10_actfail_${killTarget}`);
        const scR10 = path.join(tmpR7P, `scR10_${killTarget}`);
        const traceR10 = path.join(tmpR7P, `trace_r10_${killTarget}.txt`);
        fs.mkdirSync(path.join(stR10, 'best'), { recursive: true }); fs.mkdirSync(scR10, { recursive: true });
        fs.writeFileSync(path.join(stR10, 'best/k.py'), 'legacy\n');
        fs.writeFileSync(path.join(stR10, 'STATE.json'), JSON.stringify({ cumulative: 1.04 }));
        fs.writeFileSync(traceR10, '');
        fs.writeFileSync(path.join(scR10, 'sitecustomize.py'),
          'import builtins, errno, os, signal\n' +
          '_rep, _sym, _unl, _open = os.replace, os.symlink, os.unlink, builtins.open\n' +
          'full = False\n' +
          `trace_p, kt = ${JSON.stringify(traceR10)}, ${JSON.stringify(killTarget)}\n` +
          'def sym(s, d, *a, **kw):\n global full\n if os.path.basename(d).startswith(".state.tmp_"): full = True\n if full: raise OSError(errno.ENOSPC, "No free inodes", d)\n return _sym(s, d, *a, **kw)\n' +
          'def op(p, mode="r", *a, **kw):\n if full and ("w" in mode or "a" in mode) and not os.path.lexists(p): raise OSError(errno.ENOSPC, "No free inodes", p)\n return _open(p, mode, *a, **kw)\n' +
          'def rep(s, d):\n if os.path.basename(d) == ".publish_rollback": raise OSError(errno.ENOSPC, "No free inodes", d)\n return _rep(s, d)\n' +
          'def unl(p):\n b = os.path.basename(p)\n with _open(trace_p, "a") as f: f.write(b + "\\n")\n v = _unl(p)\n if b == kt: os.kill(os.getpid(), signal.SIGKILL)\n return v\n' +
          'os.replace, os.symlink, os.unlink, builtins.open = rep, sym, unl, op\n');
        const kr = spawnSync('/bin/bash', [pub, '--state-dir', stR10, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
          { input: JSON.stringify({ cumulative: 1.09, state_generation: 1 }), env: { ...process.env, PYTHONPATH: scR10 }, encoding: 'utf8' });
        const unlinks = fs.readFileSync(traceR10, 'utf8').trim().split('\n').filter(Boolean);
        const wantUnlinks = killTarget === 'current' ? ['current'] : ['current', 'best'];
        const midOk = kr.signal === 'SIGKILL' &&
          JSON.stringify(unlinks) === JSON.stringify(wantUnlinks) &&
          !fs.existsSync(path.join(stR10, '.publish_rollback')) &&
          !fs.existsSync(path.join(stR10, 'current')) &&
          fs.existsSync(path.join(stR10, '.legacy_best_backup')) &&
          (killTarget === 'current'
            ? fs.lstatSync(path.join(stR10, 'best')).isSymbolicLink() && fs.readlinkSync(path.join(stR10, 'best')) === 'current/best'
            : !(() => { try { fs.lstatSync(path.join(stR10, 'best')); return true; } catch { return false; } })());
        const rec1 = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stR10], { encoding: 'utf8' });
        const rec2 = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stR10], { encoding: 'utf8' });
        const legOk = rec1.status === 0 && rec2.status === 0 &&
          !fs.existsSync(path.join(stR10, 'current')) &&
          !fs.lstatSync(path.join(stR10, 'best')).isSymbolicLink() &&
          fs.readFileSync(path.join(stR10, 'best/k.py'), 'utf8') === 'legacy\n' &&
          JSON.parse(fs.readFileSync(path.join(stR10, 'STATE.json'), 'utf8')).cumulative === 1.04 &&
          !fs.existsSync(path.join(stR10, '.legacy_best_backup')) &&
          !fs.existsSync(path.join(stR10, '.publish_rollback')) &&
          !hasStagedFiles(stR10);
        const pubOk = spawnSync('/bin/bash', [pub, '--state-dir', stR10, '--canonical', can, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
          { input: JSON.stringify({ cumulative: 1.15, state_generation: 1 }), encoding: 'utf8' });
        ok(midOk && legOk && pubOk.status === 0 &&
           fs.readFileSync(path.join(stR10, 'best/k.py'), 'utf8') === 'replacement\n' &&
           JSON.parse(fs.readFileSync(path.join(stR10, 'STATE.json'), 'utf8')).cumulative === 1.15,
          `R10 P1 (activation fail + kill after ${killTarget} unlink): recovers legacy 1.04x and retry 0->1 succeeds at 1.15x`,
          JSON.stringify({ sig: kr.signal, unlinks, midOk, legOk, pub: [pubOk.status, pubOk.stderr] }));
      }

      // R10 Polish #1: zero-allocation reconcile_rollback under continued persistent ENOSPC (reuse staged links + skip already-correct links).
      const scStrictFull = path.join(tmpR7P, 'scR10_strict_full');
      fs.mkdirSync(scStrictFull, { recursive: true });
      fs.writeFileSync(path.join(scStrictFull, 'sitecustomize.py'),
        'import builtins, errno, os\n_open = builtins.open\n' +
        'def sym(s, d, *a, **kw): raise OSError(errno.ENOSPC, "No free inodes", d)\n' +
        'def op(p, mode="r", *a, **kw):\n if ("w" in mode or "a" in mode) and not os.path.lexists(p): raise OSError(errno.ENOSPC, "No free inodes", p)\n return _open(p, mode, *a, **kw)\n' +
        'os.symlink, builtins.open = sym, op\n');
      for (const caseName of ['reuse_staged', 'skip_correct']) {
        const stP1 = path.join(tmpR7P, `r10_p1_${caseName}`), canP1 = path.join(tmpR7P, `canP1_${caseName}`), scP1 = path.join(tmpR7P, `scP1_${caseName}`);
        fs.mkdirSync(canP1, { recursive: true }); fs.mkdirSync(scP1, { recursive: true });
        fs.writeFileSync(path.join(canP1, 'k.py'), 'gen1\n');
        const s1 = spawnSync('/bin/bash', [pub, '--state-dir', stP1, '--canonical', canP1, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
          { input: JSON.stringify({ cumulative: 1.04, state_generation: 1 }), encoding: 'utf8' });
        const initLinks = {
          cur: fs.readlinkSync(path.join(stP1, 'current')),
          best: fs.readlinkSync(path.join(stP1, 'best')),
          state: fs.readlinkSync(path.join(stP1, 'STATE.json')),
        };
        fs.writeFileSync(path.join(canP1, 'k.py'), 'gen2\n');
        const trigger = caseName === 'reuse_staged' ? '.state.tmp_' : '.current.tmp_';
        fs.writeFileSync(path.join(scP1, 'sitecustomize.py'),
          'import builtins, errno, os, signal\n' +
          '_rep, _sym, _open = os.replace, os.symlink, builtins.open\nfull = False\n' +
          `trig, rm_st = ${JSON.stringify(trigger)}, ${caseName === 'reuse_staged' ? 'True' : 'False'}\n` +
          'def rep(s, d):\n v = _rep(s, d)\n if rm_st and os.path.basename(d) == "current" and not full:\n  st = os.path.join(os.path.dirname(d), "STATE.json")\n  if os.path.lexists(st): os.unlink(st)\n if os.path.basename(d) == ".publish_rollback": os.kill(os.getpid(), signal.SIGKILL)\n return v\n' +
          'def sym(s, d, *a, **kw):\n global full\n if os.path.basename(d).startswith(trig): full = True\n if full: raise OSError(errno.ENOSPC, "No free inodes", d)\n return _sym(s, d, *a, **kw)\n' +
          'def op(p, mode="r", *a, **kw):\n if full and ("w" in mode or "a" in mode) and not os.path.lexists(p): raise OSError(errno.ENOSPC, "No free inodes", p)\n return _open(p, mode, *a, **kw)\n' +
          'os.replace, os.symlink, builtins.open = rep, sym, op\n');
        const kp1 = spawnSync('/bin/bash', [pub, '--state-dir', stP1, '--canonical', canP1, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '1', '--generation', '2'],
          { input: JSON.stringify({ cumulative: 1.09, state_generation: 2 }), env: { ...process.env, PYTHONPATH: scP1 }, encoding: 'utf8' });
        const r1 = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stP1], { env: { ...process.env, PYTHONPATH: scStrictFull }, encoding: 'utf8' });
        const r2 = spawnSync('/bin/bash', [pub, '--reconcile', '--state-dir', stP1], { env: { ...process.env, PYTHONPATH: scStrictFull }, encoding: 'utf8' });
        const afterLinks = {
          cur: fs.readlinkSync(path.join(stP1, 'current')),
          best: fs.readlinkSync(path.join(stP1, 'best')),
          state: fs.readlinkSync(path.join(stP1, 'STATE.json')),
        };
        const pNext = spawnSync('/bin/bash', [pub, '--state-dir', stP1, '--canonical', canP1, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '1', '--generation', '2'],
          { input: JSON.stringify({ cumulative: 1.15, state_generation: 2 }), encoding: 'utf8' });
        ok(s1.status === 0 && kp1.signal === 'SIGKILL' && r1.status === 0 && r2.status === 0 &&
           JSON.stringify(afterLinks) === JSON.stringify(initLinks) &&
           !fs.existsSync(path.join(stP1, '.publish_rollback')) && !hasStagedFiles(stP1) &&
           pNext.status === 0 && JSON.parse(fs.readFileSync(path.join(stP1, 'STATE.json'), 'utf8')).cumulative === 1.15,
          `R10 Polish #1 (${caseName}): 2x --reconcile exits 0 under continued ENOSPC and restores gen 1`,
          JSON.stringify({ sig: kp1.signal, r1: [r1.status, r1.stderr], r2: [r2.status, r2.stderr], initLinks, afterLinks, pNext: pNext.status }));
      }

      // R10 Polish #2: fsync_dir(state_dir) runs after all staged entries and before legacy rename / first public replace.
      const stP2 = path.join(tmpR7P, 'r10_p2_fsync'), canP2 = path.join(tmpR7P, 'canP2'), scP2 = path.join(tmpR7P, 'scP2'), trP2 = path.join(tmpR7P, 'trace_p2.txt');
      fs.mkdirSync(path.join(stP2, 'best'), { recursive: true }); fs.mkdirSync(canP2, { recursive: true }); fs.mkdirSync(scP2, { recursive: true });
      fs.writeFileSync(path.join(stP2, 'best/k.py'), 'legacy\n');
      fs.writeFileSync(path.join(stP2, 'STATE.json'), JSON.stringify({ cumulative: 1.04 }));
      fs.writeFileSync(path.join(canP2, 'k.py'), 'gen1\n');
      fs.writeFileSync(path.join(scP2, 'sitecustomize.py'),
        'import os, stat\n' +
        '_sym, _rep, _ren, _fs = os.symlink, os.replace, os.rename, os.fsync\n' +
        `tp = ${JSON.stringify(trP2)}\n` +
        'def log(s):\n with open(tp, "a") as f: f.write(s + "\\n")\n' +
        'def sym(s, d, *a, **kw):\n log("symlink:" + os.path.basename(d)); return _sym(s, d, *a, **kw)\n' +
        'def rep(s, d):\n log("replace:" + os.path.basename(d)); return _rep(s, d)\n' +
        'def ren(s, d):\n log("rename:" + os.path.basename(s)); return _ren(s, d)\n' +
        'def fs(fd):\n if stat.S_ISDIR(os.fstat(fd).st_mode): log("sync:dir")\n return _fs(fd)\n' +
        'os.symlink, os.replace, os.rename, os.fsync = sym, rep, ren, fs\n');
      fs.writeFileSync(trP2, '');
      const fLeg = spawnSync('/bin/bash', [pub, '--state-dir', stP2, '--canonical', canP2, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '0', '--generation', '1'],
        { input: JSON.stringify({ cumulative: 1.09, state_generation: 1 }), env: { ...process.env, PYTHONPATH: scP2 }, encoding: 'utf8' });
      const legOps = fs.readFileSync(trP2, 'utf8').trim().split('\n');
      const iBak = legOps.indexOf('replace:.legacy_best_backup'), iDirL = legOps.indexOf('sync:dir'), iRen = legOps.indexOf('rename:best'), iCurL = legOps.indexOf('replace:current');
      fs.writeFileSync(trP2, '');
      fs.writeFileSync(path.join(canP2, 'k.py'), 'gen2\n');
      const fNon = spawnSync('/bin/bash', [pub, '--state-dir', stP2, '--canonical', canP2, '--eval-dir', ev, '--workflow-dir', wf, '--expected-gen', '1', '--generation', '2'],
        { input: JSON.stringify({ cumulative: 1.15, state_generation: 2 }), env: { ...process.env, PYTHONPATH: scP2 }, encoding: 'utf8' });
      const nonOps = fs.readFileSync(trP2, 'utf8').trim().split('\n');
      const iRbCur = nonOps.findIndex((x) => x.startsWith('symlink:.rb_cur.')),
            iRbBest = nonOps.findIndex((x) => x.startsWith('symlink:.rb_best.')),
            iRbState = nonOps.findIndex((x) => x.startsWith('symlink:.rb_state.')),
            iDirN = nonOps.indexOf('sync:dir'), iCurN = nonOps.indexOf('replace:current');
      ok(fLeg.status === 0 && iBak >= 0 && iDirL > iBak && iDirL < iRen && iDirL < iCurL &&
         fNon.status === 0 && iRbCur >= 0 && iRbBest >= 0 && iRbState >= 0 &&
         iDirN > Math.max(iRbCur, iRbBest, iRbState) && iDirN < iCurN,
        'R10 Polish #2 (fsync_dir ordering): directory fsync follows all staged entries and precedes legacy rename / public replace',
        JSON.stringify({ legOps, nonOps }));
    } finally { fs.rmSync(tmpR7P, { recursive: true, force: true }); }

    // R8 P1 #1 & #2: CLI switch stripping + nonzero git status exit/return phrasing across all receipt paths.
    const r8Notes = [
      ['git status is clean', true],
      ['git status --porcelain --untracked-files=all returned empty', true],
      ['git status clean (including untracked files)', true],
      ['preflight checks passed; commit completed', true],
      ['git status exited 128', false],
      ['git status exited with code 128', false],
      ['git status exited with status 128', false],
      ['git status returned 128', false],
      ['git status returned code 128', false],
      ['git status rc=128', false],
      ['git status failed', false],
      ['git status --porcelain --untracked-files=all: untracked file stray.py', false],
      ['git status is clean; dirty file remains', false],
      ['no untracked files; HEAD moved', false],
      ['PRE_HEAD unchanged, status clean', true],
      // R9 P1 #2: raw Git porcelain rows detected BEFORE stripping CLI flags; English prose controls stay clean.
      ['git status --porcelain --untracked-files=all: ?? stray.py', false],
      ['git status is clean; git status --porcelain --untracked-files=all: ?? stray.py', false],
      ['?? stray.py', false],
      ['git status --porcelain --untracked-files=all:  M k.py', false],
      ['git status --porcelain --untracked-files=all: M  k.py', false],
      ['git status --porcelain --untracked-files=all: M k.py', false],
      ['git status --porcelain --untracked-files=all: MM k.py', false],
      ['git status --porcelain --untracked-files=all: A  new.py', false],
      ['git status --porcelain --untracked-files=all:  A new.py', false],
      ['git status --porcelain --untracked-files=all: A new.py', false],
      ['git status --porcelain --untracked-files=all: AM new.py', false],
      ['git status --porcelain --untracked-files=all: D  old.py', false],
      ['git status --porcelain --untracked-files=all: R  a.py -> b.py', false],
      ['git status --porcelain --untracked-files=all: UU k.py', false],
      ['git status is clean; M  k.py', false],
      ['A clean rollback completed; git status is clean', true],
      ['git status is clean; A clean rollback completed', true],
      ['git status: A clean working tree', true],
      ['git status exited 0', true],
    ];
    for (const [note, clean] of r8Notes) {
      for (const stage of ['mid', 'final']) {
        for (const mode of ['off', 'routed', 'retry']) {
          for (const kind of ['success', 'post', 'missing']) {
            if (mode === 'retry' && kind === 'missing') continue;
            const rec = kind === 'success'
              ? { committed: true, failure_phase: 'none', preflight_failed: false, rollback_proven: false, note }
              : kind === 'post'
                ? { committed: false, failure_phase: 'post_apply', preflight_failed: false, rollback_proven: true, note }
                : { note };
            const s = await runScenario({
              args: { routing: mode !== 'off', update_experience: 'on' },
              rounds: stage === 'mid'
                ? [{ directions: [{ id: 'd1', speedup: 1.12 }] }, { directions: [{ id: 'd2', speedup: 1.15 }] }]
                : [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
              commitMid: mode === 'retry' ? {} : rec,
              commitFinal: mode === 'retry' ? {} : rec,
              commitRetry: rec,
              validation: { geomean: stage === 'mid' ? 1.15 : 1.019, status: 'accepted', final_patch_bytes: 80, has_material_diff: true },
            });
            const wantAcc = clean && (kind === 'success' || (kind === 'post' && mode === 'off'));
            const wantRetried = clean && kind === 'missing' && mode === 'routed';
            const okCase = wantAcc
              ? s.result.validation_status === 'accepted'
              : wantRetried
                ? !!s.call(stage === 'mid' ? 'commit r1 retry' : 'commit final retry')
                : s.result.validation_status === 'failed' && !!s.result.commit_failure?.quarantined;
            ok(okCase,
              `R8 P1 #1/#2 (${stage}/${mode}/${kind}): ${note}`,
              JSON.stringify({ vs: s.result.validation_status, reason: s.result.commit_failure?.reason, wantAcc, wantRetried }));
          }
        }
      }
    }

    // R8 Hygiene #1: exact verbatim upstream comment lines preserved in kernel_lane.js.
    const laneSrcR8 = fs.readFileSync(path.join(ROOT, 'kernel_workflow', 'kernel_lane.js'), 'utf8');
    ok(laneSrcR8.includes('// Minimum verified geomean improvement over the cumulative best for a round winner to be COMMITTED') &&
       laneSrcR8.includes('  // A round with NO candidate is never progress, so a dead round still counts against MAX_NO_IMPROVE.'),
      'R8 Hygiene #1: verbatim upstream comments at origin/GEAK_v4 lines 124 and 4210 preserved');

    // R8 Hygiene #3: raw primitive commit receipts quarantine cleanly instead of throwing TypeError.
    for (const stage of ['mid', 'final']) {
      for (const prim of ['commit failed', false, '', true, 1]) {
        const s = await runScenario({
          rounds: stage === 'mid' ? [{ directions: [{ id: 'd1', speedup: 1.12 }] }] : [{ directions: [{ id: 'd1', speedup: 1.019 }] }],
          commitMid: prim,
          commitFinal: prim,
        });
        ok(s.result.validation_status === 'failed' && s.result.commit_failure?.quarantined === true &&
           s.result.commit_failure?.reason === 'commit_unconfirmed_no_verdict',
          `R8 Hygiene #3 (${stage}): raw primitive ${JSON.stringify(prim)} quarantines cleanly`);
      }
    }
  }

  console.log(failures
    ? `\nFAIL: ${failures} check(s) failed (${passed} passed).`
    : `\nPASS: all ${passed} GEAK#679 regression checks passed.`);
  process.exit(failures ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(1); });
