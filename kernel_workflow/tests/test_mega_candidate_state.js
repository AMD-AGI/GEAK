#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const megaRole = require('./mega_roles');
const wf = path.resolve(__dirname, '..');
const src = require('./mega_source')();
const director = megaRole('director');
const lead = megaRole('tech_lead');

let failures = 0;
const ok = (value, message) => {
  if (value) console.log('  ok:', message);
  else { console.error('  FAIL:', message); failures++; }
};

console.log('\n# candidate registry is a first-class resume artifact');
ok(/candidate_registry: \{ type: 'array'/.test(src) &&
   /measurement_calibration: \{ type: 'object'/.test(src),
  'prior-state schema declares candidates and calibration');
ok(/Array\.isArray\(ps\.candidate_registry\)/.test(src) &&
   /for \(const c of ps\.candidate_registry\)/.test(src) &&
   /upsertMegaCandidate\(megaCandidateRegistry, \{/.test(src),
  'resume merges every prior candidate rather than replacing the registry');
ok(/const MEGA_RESUME_STATE = !!STATE_DIR &&/.test(src) &&
   /STATE_DIR, MEGA_RESUME_STATE/.test(require('./mega_source').full()) &&
   /MEGA_RESUME_STATE=true[\s\S]{0,320}MUST[\s\S]{0,180}prior_state/.test(director),
  'a machine-readable continuation flag outranks stale fresh-run task prose');
ok(/Calibration is intentionally NOT restored as authority/.test(src) &&
   !/megaMeasurementCalibration = \{ \.\.\.megaMeasurementCalibration, \.\.\.ps\.measurement_calibration \}/.test(src),
  'prior calibration is audit data and cannot authorize a new wave');
ok(/megaStateSequenceBase = Math\.max\(0, Number\(ps\.state_sequence\)\)/.test(src) &&
   /megaStateSequenceBase \+ Number\(currentRound\) \* 10/.test(src),
  'state sequence advances from the prior wave instead of resetting with round 1');
console.log('\n# each lane owns persistent source state');
ok(/STATE_DIR}\/candidates\/\$\{candidateId\}\/tree/.test(src),
  'candidate workspaces live under stable per-id state paths');
ok(/If `CANDIDATE_TREE\/\.git` does not exist[\s\S]*If the lane exists, continue from its HEAD; never recreate it/.test(megaRole('engineer')),
  'an existing lane is continued and never recreated');
ok(/candidate_registry: <CANDIDATE_REGISTRY>/.test(lead) &&
   /never collapse them into `\$STATE_DIR\/best`/.test(lead),
  'state writer preserves independent lineages instead of one mutable best tree');
ok(/Mega candidate-registry exception/.test(director) &&
   /resumed:true` plus `prior_state`/.test(director) &&
   /even when[\s\S]*`STATE_DIR\/best` is absent/.test(director),
  'Director restores candidate state without requiring a legacy global best');
ok(/MEGA STATE PERSIST FAILED/.test(src) &&
   /return false;/.test(src) &&
   /candidate state for round \$\{currentRound\} could not be persisted/.test(require('./mega_source').full()),
  'a round cannot advance without a confirmed monotonic state write');
ok(/working_snapshot: \{/.test(src) &&
   /activation: next\.activation/.test(src) &&
   /topology: next\.topology/.test(src) &&
   /contract_failures: next\.contract_failures/.test(src),
  'working progress persists its checkpoint, topology and contract failures');
ok(/megaEffectiveLaneCheckpoint/.test(src) &&
   /const effective = megaEffectiveLaneCheckpoint\(c\)/.test(src),
  'the Planner consumes the effective working checkpoint');
ok(/contract_failures: effective\.contract_failures \|\| \[\]/.test(src),
  'structured contract failures reach the planner through the candidate registry');
ok(/contract_failures: normalizeContractFailures\(eng && eng\.contract_failures\)/.test(src) &&
   /evidence_manifest: String\(eng && eng\.evidence_manifest/.test(src),
  'incomplete Engineer feedback enters the registry instead of being dropped before persistence');
ok(/verification_status: String\(v\.status/.test(src) &&
   /gpu_executed: String\(v\.activation_on_hardware/.test(src) &&
   /next_blocker: \(denomBad[\s\S]{0,900}\(verificationFailed/.test(src) &&
   /verificationFaulted \|\| eng/.test(src),
  'completed Verify failures persist as hardware evidence and fault the roadmap rung');
ok(/gpu_executed=true[\s\S]{0,180}runtime_verified=false/.test(lead) &&
   /candidates\/<id>\/candidate_result\.json/.test(lead),
  'state writer distinguishes on-card failure and mirrors the latest lane checkpoint');
ok(/const effectivePrior = existing \? megaEffectiveLaneCheckpoint\(existing\)/.test(src) &&
   /PRIOR_CANDIDATE: priorForAgent/.test(src),
  'Engineer handoff uses the effective working HEAD');
ok(/readyAuthoring/.test(src) &&
   /\|\| !sourceAdvancedThisTurn\)/.test(src) &&
   /\(postAuthoringVerify \|\|/.test(src),
  'an unchanged exact-head checkpoint reaches independent runtime Verify');

console.log(failures === 0
  ? '\nPASS: Mega candidate lanes and calibration resume independently.'
  : `\nFAIL: ${failures} assertion(s) failed.`);
process.exit(failures === 0 ? 0 : 1);
