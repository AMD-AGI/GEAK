// Unit tests for final full-stack accuracy/parity bisect fallback.
// Run: node --test e2e_workflow/scripts/test_parity_bisect.js
const assert = require('node:assert/strict');
const { test } = require('node:test');
const fs = require('node:fs');
const path = require('node:path');

const src = fs.readFileSync(path.join(__dirname, '..', 'e2e_workflow.js'), 'utf8');
const bisectSlice = src.slice(
  src.indexOf('// ---- Final full-stack accuracy/parity bisect fallback ----'),
  src.indexOf('// ---- End parity bisect fallback ----')
);

function makeBisectApi(A = {}) {
  return new Function('A', `
    ${bisectSlice}
    return { PARITY_BISECT_ENABLED, PARITY_BISECT_MAX_PROBES, isFinalAccuracyOrParityFail,
      isValidationParityPass, patchKey, bisectAcceptedPatches };
  `)(A);
}

test('e2e_workflow.js remains syntactically valid in AsyncFunction wrapper', () => {
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  assert.doesNotThrow(() => new AsyncFunction(src.replace('export const meta', 'const meta')));
});

test('bisect recovers maximal passing subset on 3-head stack (Qwen2.5-0.5B case)', async () => {
  const api = makeBisectApi();
  assert.equal(api.isFinalAccuracyOrParityFail({ output_parity: 'fail', validation_status: 'accuracy_failed' }), true);
  assert.equal(api.isValidationParityPass({ output_parity: 'pass', validation_status: 'confirmed' }), true);

  const heads = [
    { short_name: 'kernel_paged_attention_2d', e2e_delta_pct: 19.38 },
    { short_name: 'wvSplitK_1', e2e_delta_pct: 1.2 },
    { short_name: 'wvSplitK_bad', e2e_delta_pct: 0.8 },
  ];
  const res = await api.bisectAcceptedPatches(heads, async (subset) => {
    const names = subset.map((p) => p.short_name);
    const hasBad = names.includes('wvSplitK_bad');
    const gain = subset.reduce((s, p) => s + p.e2e_delta_pct, 0);
    return {
      passed: !hasBad,
      throughput: 1000 * (1 + gain / 100),
      speedup: 1 + gain / 100,
      validation: { output_parity: hasBad ? 'fail' : 'pass', validation_status: hasBad ? 'accuracy_failed' : 'confirmed' },
      finalize: { final_overlay: `/ov/${names.join('_')}` },
    };
  });
  assert.equal(res.triggered, true);
  assert.equal(res.recovered, true);
  assert.equal(res.strategy, 'bisect_subset');
  assert.deepEqual(res.kept.map((p) => p.short_name), ['kernel_paged_attention_2d', 'wvSplitK_1']);
  assert.deepEqual(res.dropped.map((p) => p.short_name), ['wvSplitK_bad']);
  assert.equal(res.probes.length, 2);
});

test('bisect combines non-contiguous passing patches when middle patch fails', async () => {
  const api = makeBisectApi();
  const heads = [
    { short_name: 'h0_good', e2e_delta_pct: 12.0 },
    { short_name: 'h1_bad', e2e_delta_pct: 5.0 },
    { short_name: 'h2_good', e2e_delta_pct: 3.0 },
  ];
  const res = await api.bisectAcceptedPatches(heads, async (subset) => {
    const names = subset.map((p) => p.short_name);
    const ok = !names.includes('h1_bad');
    const tput = 1000 + subset.reduce((s, p) => s + p.e2e_delta_pct * 10, 0);
    return { passed: ok, throughput: tput, speedup: tput / 1000 };
  });
  assert.equal(res.recovered, true);
  assert.deepEqual(res.kept.map((p) => p.short_name), ['h0_good', 'h2_good']);
  assert.deepEqual(res.dropped.map((p) => p.short_name), ['h1_bad']);
});

test('bisect resolves pairwise interaction failure without re-probing full stack', async () => {
  const api = makeBisectApi();
  const heads = [
    { short_name: 'h0', e2e_delta_pct: 8.0 },
    { short_name: 'h1', e2e_delta_pct: 3.0 },
  ];
  const res = await api.bisectAcceptedPatches(heads, async (subset) => {
    assert.ok(subset.length < 2, 'must not re-probe full stack that already failed');
    const gain = subset[0].e2e_delta_pct;
    return { passed: true, throughput: 1000 + gain * 10, speedup: 1 + gain / 100 };
  });
  assert.equal(res.recovered, true);
  assert.equal(res.strategy, 'bisect_single');
  assert.deepEqual(res.kept.map((p) => p.short_name), ['h0']);
  assert.deepEqual(res.dropped.map((p) => p.short_name), ['h1']);
});

test('single-patch failure returns immediately with zero extra probes', async () => {
  const api = makeBisectApi();
  let calls = 0;
  const res = await api.bisectAcceptedPatches([{ short_name: 'only_one', e2e_delta_pct: 5.0 }], async () => {
    calls++;
    return { passed: true, throughput: 1050, speedup: 1.05 };
  });
  assert.equal(calls, 0);
  assert.equal(res.recovered, false);
  assert.equal(res.strategy, 'single_patch_failed');
});
