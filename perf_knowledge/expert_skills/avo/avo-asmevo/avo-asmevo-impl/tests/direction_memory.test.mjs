import test from 'node:test';
import assert from 'node:assert/strict';
import {
  directionFailureDisposition,
  normalizeDirectionFailureEvent,
  remainingTargetCount,
} from '../lib/direction_memory.mjs';

test('counts nested remaining targets', () => {
  assert.equal(remainingTargetCount({ reads: 24, writes: '22' }), 46);
  assert.equal(remainingTargetCount([{ a: 2 }, 3, '4']), 9);
});

test('remaining targets prevent global retirement', () => {
  const event = normalizeDirectionFailureEvent('shared broadcast', 'candidate failed', {
    hard: true,
    remaining_targets: { shared_reads: 24, shared_writes: 22 },
    attempted_targets: 8,
  });
  const disposition = directionFailureDisposition(event);
  assert.equal(disposition.countGlobalFailure, false);
  assert.equal(disposition.ledgerKind, 'partial_direction_observation');
});

test('partial and subnoise verdicts stay scoped', () => {
  for (const verdict of ['partial_applied', 'partial_failed', 'subnoise', 'below_commit_gate']) {
    const event = normalizeDirectionFailureEvent('same tactic', 'not committed', {
      verdict,
      may_retry_same_direction: true,
    });
    assert.equal(directionFailureDisposition(event).countGlobalFailure, false);
  }
});

test('global-dead evidence retires immediately', () => {
  const event = normalizeDirectionFailureEvent('unsupported opcode', 'assembler rejects', {
    verdict: 'global_dead',
  });
  const disposition = directionFailureDisposition(event);
  assert.equal(disposition.countGlobalFailure, true);
  assert.equal(disposition.retireGlobally, true);
});

test('hard failure without partial evidence remains countable', () => {
  const event = normalizeDirectionFailureEvent('bad waitcnt', 'correctness failed', {
    hard: true,
  });
  const disposition = directionFailureDisposition(event);
  assert.equal(disposition.countGlobalFailure, true);
  assert.equal(disposition.retireGlobally, true);
});
