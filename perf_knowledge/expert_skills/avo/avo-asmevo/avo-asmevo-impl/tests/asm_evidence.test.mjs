import test from 'node:test';
import assert from 'node:assert/strict';

import { asmStaticGateReasons } from '../lib/asm_evidence.mjs';

test('ASM static gate allows reduced scratch that remains nonzero', () => {
  const reasons = asmStaticGateReasons({
    status: 'ok',
    resource_delta: { scratch_bytes_per_workitem: -8 },
    resource_model: { has_scratch_spill: true },
  });
  assert.deepEqual(reasons, []);
});

test('ASM static gate rejects introduced or increased scratch', () => {
  const reasons = asmStaticGateReasons({
    status: 'ok',
    resource_delta: { scratch_bytes_per_workitem: 8 },
    resource_model: { has_scratch_spill: true },
  });
  assert.deepEqual(reasons, ['scratch/spill introduced or increased']);
});

test('ASM static gate retains occupancy and VGPR cliff checks', () => {
  const reasons = asmStaticGateReasons({
    status: 'ok',
    resource_delta: { resident_workgroups_per_cu: -1, vgpr: 4 },
    resource_model: { vgpr: 256 },
  });
  assert.deepEqual(reasons, [
    'resident workgroups decreased (-1)',
    'VGPR grew at/above 256 cliff (delta=4, vgpr=256)',
  ]);
});
