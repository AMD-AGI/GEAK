// Unit tests for early rebind engagement pre-check before full A/B integration.
// Run: node --test e2e_workflow/scripts/test_early_engagement.js
const assert = require('node:assert/strict');
const { test } = require('node:test');
const fs = require('node:fs');
const path = require('node:path');

const src = fs.readFileSync(path.join(__dirname, '..', 'e2e_workflow.js'), 'utf8');
const coreSlice = src.slice(src.indexOf('const CORRECTNESS_REJECT_RX ='), src.indexOf('// ---- DEEP MODE'));
const wrapperSlice = src.slice(src.indexOf('const SPEEDUP_REVIEW_RESULTS ='), src.indexOf('// Lightweight SURGICAL FIX'));
const abDone = src.match(/^const abDone = .*;$/m)[0];
const abLegs = src.match(/^const abLegs = .*;$/m)[0];

function makeIntegrateHarness(agentHandler, A = {}) {
  const calls = [];
  const checkpoints = [];
  const safeAgent = async (request, opts) => {
    calls.push({ ...request, opts });
    return agentHandler(request, opts, calls.length);
  };
  const api = new Function('A', 'safeAgent', 'persistE2EValidationCheckpoint', 'searchClosed', 'abWindowShort', `
    const ACCURACY_GATE = 'none', FIXABLE_REJECT_RX = /no_engagement|no_rebind_seam|signature_mismatch/i;
    const SEARCH_REPLICAS = 1, ACCURACY_INPUTS = {}, MEASUREMENT_MODE = 'warm_server';
    const EVAL_DIR = '/eval', WORKLOAD = {}, INTEGRATE_SCHEMA = {}, profile = { profile_topN_json: '/profile.json' };
    const AB_FINISH_RETRIES = 1, log = () => {}, tuningIntegrateInputs = () => ({});
    const roleAgent = (role, phase, intro, inputs) => ({ role, phase, intro, inputs });
    const adoptAbandonedVerdict = async (r) => r;
    ${coreSlice}\n${abDone}\n${abLegs}\n${wrapperSlice}
    return { shouldRunEngagementPrecheck, runEngagementPrecheck, runIntegrateBothLegs, rejectClass };
  `)(A, safeAgent, async (p, v) => checkpoints.push({ path: p, ...v }), () => false, () => false);
  return { ...api, calls, checkpoints };
}

test('early engagement pre-check fast-rejects fallback rebinds before full A/B (Phi-4-mini case)', async () => {
  const h = makeIntegrateHarness((req) => {
    assert.equal(req.phase, 'engagement_check');
    return {
      engaged: false, rebind_applied: true, live_calls_observed: 0, fallback_detected: true,
      reason: 'no_engagement: delegated back to torch._C._nn.linear',
    };
  });
  const res = await h.runIntegrateBothLegs(
    'Apply candidate',
    {
      KERNEL_RESULT: { short_name: 'cijk_prefill', code_patch: '/tmp/p.diff', target_callable: 'vllm:linear', pct_gpu_time: 8.2, verified_isolated_speedup: 1.3 },
      CURRENT_OVERLAY: '',
    },
    'integrate cijk_prefill',
    'HeadKernel'
  );
  assert.equal(h.calls.length, 1);
  assert.equal(res.gate, 'rejected');
  assert.equal(res.engagement_verified, false);
  assert.equal(h.rejectClass(res.reason), 'integration');
});

test('passing engagement pre-check forwards cand_overlay_dir to A/B', async () => {
  const h = makeIntegrateHarness((req) => {
    if (req.phase === 'engagement_check') {
      return {
        engaged: true, rebind_applied: true, live_calls_observed: 128,
        fallback_detected: false, cand_overlay_dir: '/eval/overlay/cand_prechecked',
      };
    }
    return {
      short_name: 'paged_attn', gate: 'accepted', ab_complete: true, output_parity: 'pass',
      parity_kind: 'byte_exact', ref_med: 100, cand_med: 105, e2e_throughput_tok_s: 105, e2e_delta_pct: 5.0,
    };
  });
  const res = await h.runIntegrateBothLegs(
    'Apply candidate',
    {
      KERNEL_RESULT: { short_name: 'paged_attn', code_patch: '/tmp/p.diff', pct_gpu_time: 24.0, verified_isolated_speedup: 1.25 },
      CURRENT_OVERLAY: '',
    },
    'integrate paged_attn',
    'HeadKernel'
  );
  assert.equal(h.calls.length, 2);
  assert.equal(h.calls[0].phase, 'engagement_check');
  assert.equal(h.calls[1].phase, 'integrate');
  assert.equal(h.calls[1].inputs.CAND_OVERLAY_DIR, '/eval/overlay/cand_prechecked');
  assert.equal(h.calls[1].inputs.ENGAGEMENT_PRECHECK_PASSED, true);
  assert.equal(res.gate, 'accepted');
});

test('early engagement pre-check is skipped when disabled or on RESUME_AB', () => {
  const hOff = makeIntegrateHarness(() => null, { early_engagement_check: 'false' });
  assert.equal(hOff.shouldRunEngagementPrecheck({ KERNEL_RESULT: { code_patch: '/p.diff' } }), false);
  const hOn = makeIntegrateHarness(() => null);
  assert.equal(hOn.shouldRunEngagementPrecheck({ KERNEL_RESULT: { code_patch: '/p.diff' }, RESUME_AB: true }), false);
});
