#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const megaRole = require('./mega_roles');
const ROOT = path.resolve(__dirname, '..', '..');
const wf = require('./mega_source')();
const skill = fs.readFileSync(path.join(
  ROOT, 'perf_knowledge', 'expert_skills', 'skills',
  'megamoe_ep_mega_fusion', 'skill.md',
), 'utf8');
const skillDir = path.dirname(path.join(
  ROOT, 'perf_knowledge', 'expert_skills', 'skills',
    'megamoe_ep_mega_fusion', 'skill.md',
));
const playbook = skill;
const planner = fs.readFileSync(path.join(skillDir, 'planner_extension.yaml'), 'utf8');
const contract = fs.readFileSync(path.join(skillDir, 'contract.yaml'), 'utf8');
const validation = fs.readFileSync(path.join(skillDir, 'validation.yaml'), 'utf8');
const engineer = megaRole('engineer');
const verifier = megaRole('verify_engineer');
const director = megaRole('director');

let failures = 0;
const ok = (value, message) => {
  if (value) console.log('  ok:', message);
  else { console.error('  FAIL:', message); failures++; }
};

console.log('\n# the experimental transfer is explicit and workflow-owned');
ok(/role: experimental_authoring_prior/.test(skill) &&
   /does not create a reproduction mode/.test(skill),
  'skill declares explicitly pinned constraints inside the common Mega lifecycle');
ok(/planner_extension_file: planner_extension\.yaml/.test(skill) &&
   /contract_file: contract\.yaml/.test(skill) &&
   /runtime_validation_file: runtime_validation\.py/.test(skill) &&
   !/embedded_components:/.test(skill) &&
   fs.existsSync(path.join(skillDir, 'runtime_validation.py')),
  'skill points to independent planner, contract and runtime components');
ok(/normative: true/.test(playbook) &&
   /normative_scope: explicitly_pinned_authoring/.test(playbook) &&
   /does not create a reproduction mode,[\s\S]{0,120}reserved candidate source/.test(playbook),
  'normative implementation constraints do not create a reproduction sub-mode');
ok(/schema_version: expert-skill-contract-v1/.test(contract) &&
   /unified_semantic_loop/.test(contract) &&
   /direct_runtime_combine_item/.test(contract) &&
   /names_are_normative: false/.test(contract) &&
   /severity: advisory/.test(contract),
  'the generic checker receives semantic claims plus non-normative adapter hints');
ok(/schema_version: expert-skill-validation-v1/.test(validation) &&
   /status: experimental/.test(validation) &&
   /auto_apply: false/.test(validation),
  'reference evidence, transfer status, and auto-application are separate');
ok(/G1 and G2 are chosen inside the same loop[\s\S]*no grid barrier/i.test(skill),
  'expert knowledge carries the tile-pipeline mechanism, not merely launch fusion');

console.log('\n# a task skill is knowledge on the common lifecycle; Verify owns admission');
ok(/## MEGA TASK SKILL/.test(wf) &&
   /Independent Verify owns admission; the Skill is knowledge, not a gate/.test(wf),
  'an enabled skill is appended to the common planner/engineer prompt as knowledge');
ok(!/PINNED_MEGA_SKILL|STRUCTURAL_ONLY|verify_structure|candidate_validation|emit-bundle/.test(wf),
  'no pinned-skill validation, structural-only mode or structure-verify phase remains');
ok(/Candidate source remains search\/integrated/.test(wf),
  'expert guidance does not introduce a validated-skill candidate');
ok(!/role = source === 'validated_skill' \? 'mega_engineer'/.test(wf) &&
   /const role = 'engineer'/.test(wf),
  'a special Skill executor is absent from dispatch');
ok(!/id: MEGA_SKILL_CANDIDATE_ID, source: 'validated_skill'/.test(wf),
  'no reserved reproduction lane is registered');
ok(/earliest construction\/JIT\/small-correctness smoke/.test(engineer) &&
   /temporary compile-time[\s\S]*earns no correctness\/performance credit/.test(engineer) &&
   /A production fix does NOT revoke GPU access/.test(engineer) &&
   /AUTHOR_GPU_MODE: 'bounded_smoke'/.test(wf),
  'every Author turn may run bounded smokes; a production fix reruns the smoke');
ok(/postAuthoringVerify/.test(wf) && /priorLaneHead/.test(wf) && /postAuthoringVerify \|\|/.test(wf),
  'a new authoring HEAD reaches independent on-card Verify in the same turn');
ok(/CANDIDATE_IMPORT_MODULES/.test(wf) &&
   /CANDIDATE_PYTHONPATH/.test(wf) &&
   /every module in\s+`CANDIDATE_IMPORT_MODULES` resolves under `CANDIDATE_TREE`/.test(megaRole('engineer')),
  'the caller supplies a generic candidate import-identity contract');
ok(/IMPORT_IDENTITY_VOID/.test(engineer) &&
   /IMPORT_IDENTITY_VOID/.test(verifier) &&
   /IMPORT_IDENTITY_VOID/.test(director),
  'author, verifier and final arbiter reject installed/global module resolution');

console.log(failures === 0
  ? '\nPASS: a task skill is knowledge on the common Mega lifecycle.'
  : `\nFAIL: ${failures} assertion(s) failed.`);
process.exit(failures === 0 ? 0 : 1);
