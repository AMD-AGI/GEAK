// Unit tests for roofline saturation de-weighting in e2e_workflow.js.
// Run: node --test e2e_workflow/scripts/test_roofline_deweight.js
const assert = require('node:assert/strict');
const { test } = require('node:test');
const fs = require('node:fs');
const path = require('node:path');

const src = fs.readFileSync(path.join(__dirname, '..', 'e2e_workflow.js'), 'utf8');
const rooflineSlice = src.slice(
  src.indexOf('// ---- Roofline saturation de-weighting ----'),
  src.indexOf('// ---- End roofline saturation de-weighting ----')
);

function makeRooflineApi(A = {}) {
  return new Function('A', `
    ${rooflineSlice}
    return { ROOFLINE_DEWEIGHT_ENABLED, ROOFLINE_SAT_THRESHOLD_PCT, ROOFLINE_SAT_FLOOR,
      rooflineHeadWeight, enrichHeadsFromRoofline, rankHeadsByRoofline };
  `)(A);
}

test('roofline saturation de-weighting prioritizes underperforming prefill GEMM over 95%+ saturated wvSplitK without pruning', () => {
  const api = makeRooflineApi();
  const queue = [
    { short_name: 'wvSplitK_hf_sml_', pct_gpu_time: 65.7, roofline_pct: 95.6, headroom_class: 'saturated', roofline_confidence: 'high' },
    { short_name: 'wvSplitK_hf_big_', pct_gpu_time: 19.3, roofline_pct: 98.3, headroom_class: 'saturated', roofline_confidence: 'high' },
    { short_name: 'Cijk_prefill', pct_gpu_time: 15.7, roofline_pct: 68.8, headroom_class: 'underperforming', roofline_confidence: 'high' },
  ];
  const ranked = api.rankHeadsByRoofline(queue);
  assert.equal(ranked.length, 3);
  assert.equal(ranked[0].short_name, 'Cijk_prefill');
  assert.equal(ranked[0].roofline_deweighted, undefined);
  assert.equal(ranked[1].roofline_deweighted, true);
  assert.equal(ranked[2].roofline_deweighted, true);

  const raw = api.rankHeadsByRoofline(queue, { enabled: false });
  assert.deepEqual(raw.map((h) => h.short_name), ['wvSplitK_hf_sml_', 'wvSplitK_hf_big_', 'Cijk_prefill']);

  const noRoof = [
    { short_name: 'a', pct_gpu_time: 50 },
    { short_name: 'b', pct_gpu_time: 20 },
  ];
  assert.deepEqual(api.rankHeadsByRoofline(noRoof).map((h) => h.short_name), ['a', 'b']);

  // Real Stage A roofline output (0..1 fraction, confidence: 'low', expected_e2e_gain_pct):
  // compute-bound prefill GEMM (+3.42% expected) must sort ahead of 97.5% saturated wvSplitK.
  const stageA = [
    { short_name: 'wvSplitK_hf_sml_', pct_gpu_time: 47.98, roofline: { pct: 0.9748, confidence: 'low', expected_e2e_gain_pct: 0 } },
    { short_name: 'wvSplitK_hf_big_', pct_gpu_time: 17.58, roofline: { pct: 0.9801, confidence: 'low', expected_e2e_gain_pct: 0 } },
    { short_name: 'Cijk_prefill', pct_gpu_time: 14.94, roofline: { pct: 0.6937, confidence: 'low', expected_e2e_gain_pct: 3.42 } },
    { short_name: 'unmodelled_attn', pct_gpu_time: 20.0 },
  ];
  const rankedStageA = api.rankHeadsByRoofline(stageA);
  assert.deepEqual(
    rankedStageA.map((h) => h.short_name),
    ['Cijk_prefill', 'unmodelled_attn', 'wvSplitK_hf_sml_', 'wvSplitK_hf_big_'],
  );
  assert.equal(rankedStageA[2].roofline_deweighted, true);
  assert.equal(rankedStageA[3].roofline_deweighted, true);

  // When system_architect leaves roofline_pct/expected_e2e_gain_pct at 0,
  // enrichHeadsFromRoofline populates them from profile.roofline_entries before ranking.
  const zeroedQueue = [
    { short_name: 'wvSplitK_hf_sml_', pct_gpu_time: 52.87, roofline_pct: 0, expected_e2e_gain_pct: 0 },
    { short_name: 'wvSplitK_hf_big_', pct_gpu_time: 17.56, roofline_pct: 0, expected_e2e_gain_pct: 0 },
    { short_name: 'Cijk_Alik_Bljk_MT96x12', pct_gpu_time: 15.36, roofline_pct: 0, expected_e2e_gain_pct: 0 },
  ];
  const profileRoofline = [
    { short_name: 'wvSplitK_hf_sml_', pct_gpu_time: 52.87, roofline_pct: 0.9762, expected_e2e_gain_pct: 0, confidence: 'low' },
    { short_name: 'wvSplitK_hf_big_', pct_gpu_time: 17.56, roofline_pct: 0.9801, expected_e2e_gain_pct: 0, confidence: 'low' },
    { short_name: 'Cijk_Alik_Bljk_MT96x12', pct_gpu_time: 15.36, roofline_pct: 0.6905, expected_e2e_gain_pct: 3.57, confidence: 'low' },
  ];
  const enrichedRanked = api.rankHeadsByRoofline(api.enrichHeadsFromRoofline(zeroedQueue, profileRoofline));
  assert.deepEqual(
    enrichedRanked.map((h) => h.short_name),
    ['Cijk_Alik_Bljk_MT96x12', 'wvSplitK_hf_sml_', 'wvSplitK_hf_big_'],
  );
  assert.equal(enrichedRanked[1].roofline_deweighted, true);
});
