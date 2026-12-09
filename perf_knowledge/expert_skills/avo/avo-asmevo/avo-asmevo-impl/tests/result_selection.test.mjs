import assert from 'node:assert/strict';
import test from 'node:test';

import { selectBestStructuredResult } from '../lib/result_selection.mjs';

const schema = {
  properties: {
    validation_status: {},
    correctness: {},
    formal_status: {},
    infrastructure_status: {},
    screening_only: {},
    benchmark_report: {},
  },
  required: [
    'validation_status', 'correctness', 'formal_status',
    'infrastructure_status', 'screening_only', 'benchmark_report',
  ],
};

test('late abbreviated result cannot replace an earlier complete contract', () => {
  const complete = JSON.stringify({
    validation_status: 'accepted',
    correctness: 'pass',
    formal_status: 'accepted',
    infrastructure_status: 'healthy',
    screening_only: false,
    benchmark_report: '/tmp/paired_result.json',
  });
  const lateSummary = JSON.stringify({
    validation_status: 'accepted',
    correctness: 'pass',
    formal_status: 'accepted',
    infrastructure_status: 'healthy',
  });
  const selected = selectBestStructuredResult(
    [complete, lateSummary], schema, JSON.parse);
  assert.equal(selected.index, 0);
  assert.equal(selected.parsed.screening_only, false);
  assert.equal(selected.parsed.benchmark_report, '/tmp/paired_result.json');
});

test('recency breaks ties between equally complete contracts', () => {
  const first = JSON.stringify({
    validation_status: 'accepted',
    correctness: 'pass',
    formal_status: 'accepted',
    infrastructure_status: 'healthy',
    screening_only: false,
    benchmark_report: '/tmp/first.json',
  });
  const second = JSON.stringify({
    validation_status: 'accepted',
    correctness: 'pass',
    formal_status: 'accepted',
    infrastructure_status: 'healthy',
    screening_only: false,
    benchmark_report: '/tmp/second.json',
  });
  const selected = selectBestStructuredResult(
    [first, second], schema, JSON.parse);
  assert.equal(selected.index, 1);
  assert.equal(selected.parsed.benchmark_report, '/tmp/second.json');
});

test('selection ignores prose and scores partial contracts deterministically', () => {
  const selected = selectBestStructuredResult([
    'waiting for completion',
    JSON.stringify({ validation_status: 'accepted' }),
    JSON.stringify({
      validation_status: 'accepted',
      correctness: 'pass',
    }),
  ], schema, JSON.parse);
  assert.equal(selected.index, 2);
  assert.equal(selected.missing, 4);
});
