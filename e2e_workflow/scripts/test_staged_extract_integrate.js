// Unit tests for staged --phase extract / --phase integrate and SHARED_KB prior wiring.
// Run: node --test e2e_workflow/scripts/test_staged_extract_integrate.js
const assert = require('node:assert/strict');
const { test } = require('node:test');
const fs = require('node:fs');
const path = require('node:path');

const src = fs.readFileSync(path.join(__dirname, '..', 'e2e_workflow.js'), 'utf8');
const phaseSlice = src.slice(
  src.indexOf('const RAW_PHASES ='),
  src.indexOf('const ST = A.state || {};')
);

const evalPhases = (A) => new Function('A', `
  const FAST_MODE = false, DEEP_MODE = false, KERNEL_EXTRACT_ON = false;
  ${phaseSlice}
  return { PHASES, RUN_ALL, want, SHARED_KB_PRIOR, EXTERNAL_CANDIDATES, sharedKbPriorNote };
`)(A);

test('monolithic all mode does not implicitly run extract or integrate phases', () => {
  const all = evalPhases({});
  assert.equal(all.RUN_ALL, true);
  assert.equal(all.want('setup'), true);
  assert.equal(all.want('head'), true);
  assert.equal(all.want('final'), true);
  assert.equal(all.want('extract'), false);
  assert.equal(all.want('integrate'), false);
});

test('extract phase runs setup + extract only and propagates SHARED_KB prior', () => {
  const ext = evalPhases({ phases: 'extract', shared_kb_prior: '/tmp/prior.md' });
  assert.equal(ext.want('setup'), true);
  assert.equal(ext.want('extract'), true);
  assert.equal(ext.want('head'), false);
  assert.equal(ext.want('final'), false);
  assert.match(ext.sharedKbPriorNote(), /\/tmp\/prior\.md/);
});

test('integrate phase runs integrate + final only and loads external candidates', () => {
  const integ = evalPhases({ phases: 'integrate', external_candidates: [{ short_name: 'k0' }] });
  assert.equal(integ.want('setup'), false);
  assert.equal(integ.want('extract'), false);
  assert.equal(integ.want('head'), false);
  assert.equal(integ.want('integrate'), true);
  assert.equal(integ.want('final'), true);
  assert.equal(integ.EXTERNAL_CANDIDATES.length, 1);
});
