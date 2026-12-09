import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';

const SOURCE = readFileSync(path.resolve(
  path.dirname(new URL(import.meta.url).pathname), '../avo_workflow.js'), 'utf8');

function finalGateOptsArg() {
  const match = SOURCE.match(/classifyFinalValidation\(\s*validation,\s*FORMAL_EVIDENCE_MODE,\s*(\w+)/);
  assert.ok(match, 'final validation call not found');
  return match[1];
}

test('parent-relative precommit projects onto the exact options final validation uses', () => {
  const finalOpts = finalGateOptsArg();
  const helper = SOURCE.match(/const clearsLineageFinalGate = [\s\S]*?;\n/);
  assert.ok(helper, 'clearsLineageFinalGate helper missing');
  assert.match(helper[0], /PARENT_RELATIVE_MODE && FORMAL_EVIDENCE_MODE/);
  assert.match(helper[0], new RegExp(`clearsFinalGate\\(ver, lineageSpeedup\\(parentRef\\), ${finalOpts}\\)`));
});

test('the precommit Director gate rejects steps whose lineage cannot clear the final gate', () => {
  const gate = SOURCE.match(/async function precommitDirectorGate[\s\S]*?\n}\n/);
  assert.ok(gate, 'precommitDirectorGate not found');
  assert.match(gate[0], /if \(!stepPasses \|\| !clearsLineageFinalGate\(directorVer, parent\)\)/);
  assert.match(gate[0], /cannot clear the final gate/);
});
