#!/usr/bin/env node
// Regression guard: an engineer's best_patch.diff is taken against the canonical it was given.
//
// GLM-5.2 kf_MOE_ROUTER_STAGE: round 7's winner was under the MIN_IMPROVE gate and never committed, but
// the TechLead's insights called it "the new canonical". Round 9's engineer started from canonical +
// r7's patch, committed that as its own base, and saved `git diff` (against its latest commit), so the
// round's patch failed 7 hunks against the real canonical. The lane now pins .canonical_base before any
// edit and takes the patch against it, and tells the TechLead which rounds were actually committed.
//
// Run:  node kernel_workflow/scripts/test_canonical_base_pin.js
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execSync } = require('child_process');

const lane = fs.readFileSync(path.join(__dirname, '..', 'kernel_lane.js'), 'utf8');
let failures = 0;
const ok = (cond, msg) => { if (!cond) { console.error('  FAIL:', msg); failures++; } else console.log('  ok:', msg); };

// --- the lane source ---
const pin = lane.indexOf('# Pin the diff base to the canonical');
const mat = lane.indexOf('--src ${CANONICAL} --dst ${d.out_dir}/workspace');
ok(mat !== -1 && pin > mat && /git rev-parse HEAD > \$\{d\.out_dir\}\/\.canonical_base/.test(lane.slice(pin, pin + 800)),
  'the engineer pins .canonical_base right after materializing the canonical');
ok(lane.includes('git diff ${savePinExpr} > ${saveDiffExpr}') &&
  lane.includes('const savePinExpr = `$(cat ${needsShq(savePinPath) ? shq(savePinPath) : savePinPath} 2>/dev/null)`;'),
  'the engineer saves best_patch.diff against .canonical_base');
for (const role of ['engineer.md', 'deep_engineer.md']) {
  const r = fs.readFileSync(path.join(__dirname, '..', 'roles', role), 'utf8');
  ok(/git diff \$\(cat "?\$OUTPUT_DIR\/\.canonical_base"? 2>\/dev\/null\) > "?\$OUTPUT_DIR\/best_patch\.diff"?/.test(r),
    `roles/${role} saves the patch against .canonical_base`);
}
ok(/committedRounds\.push\(\{ round, source: winner\.source, geomean: winner\.geomean \}\)/.test(lane)
  && /installed = true;[^\n]*\n\s*committedRounds\.push/.test(lane), 'a round is listed as committed only when its winner is installed');
ok(/improved, committed: installed, cumulative,/.test(lane), 'HISTORY rounds say whether the winner was committed');
ok((lane.match(/CANONICAL_STATE: canonicalState\(\)/g) || []).length === 3,
  'the planner, the engineers and update_memory get CANONICAL_STATE');

// --- the round-9 scenario with real git ---
const sh = (cmd, cwd) => execSync(cmd, { cwd, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env,
  GIT_CONFIG_GLOBAL: '/dev/null', GIT_AUTHOR_NAME: 't', GIT_AUTHOR_EMAIL: 't@t', GIT_COMMITTER_NAME: 't',
  GIT_COMMITTER_EMAIL: 't@t' } }).toString();
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'canon-pin-'));
try {
  const canon = path.join(tmp, 'canonical'), ws = path.join(tmp, 'workspace'), out = path.join(tmp, 'out');
  fs.mkdirSync(canon); fs.mkdirSync(out);
  const lines = Array.from({ length: 40 }, (_, i) => `line ${i}`);
  fs.writeFileSync(path.join(canon, 'k.py'), lines.join('\n') + '\n');
  sh('git init -q && git add -A && git commit -qm base', canon);
  sh(`cp -r ${canon} ${ws} && rm -rf ${ws}/.git`);
  // the lane's pin
  sh(`git init -q && git add -A && git commit -qm "canonical r9" && git rev-parse HEAD > ${out}/.canonical_base`, ws);
  // r7's uncommitted winner, applied and committed by the engineer as its "base"
  const r7 = lines.map((l, i) => (i >= 10 && i < 20 ? `${l} r7` : l));
  fs.writeFileSync(path.join(ws, 'k.py'), r7.join('\n') + '\n');
  sh('git commit -qam canonical_r7', ws);
  // r9's own change, on the lines r7 touched, committed and then one more uncommitted edit
  const r9 = r7.map((l, i) => (i >= 12 && i < 16 ? `${l} r9` : l));
  fs.writeFileSync(path.join(ws, 'k.py'), r9.join('\n') + '\n');
  sh('git commit -qam v1', ws);
  fs.appendFileSync(path.join(ws, 'k.py'), 'tail r9\n');
  sh(`git diff > ${out}/old.diff`, ws);
  sh(`git diff $(cat ${out}/.canonical_base 2>/dev/null) > ${out}/new.diff`, ws);
  let oldApplies = true;
  try { sh(`git apply --check ${out}/old.diff`, canon); } catch (_) { oldApplies = false; }
  sh(`git apply ${out}/new.diff`, canon);
  ok(fs.readFileSync(path.join(canon, 'k.py'), 'utf8') === fs.readFileSync(path.join(ws, 'k.py'), 'utf8'),
    'the pinned patch applied to the canonical reproduces the engineer\'s kernel (r7 + r9)');
  const old = fs.readFileSync(path.join(out, 'old.diff'), 'utf8');
  ok(oldApplies && !old.includes('r7') && old.includes('+tail r9'),
    'the old `git diff` silently dropped the work committed before it (only the last edit survived)');
  // without a pin the command degrades to plain `git diff`
  fs.rmSync(path.join(out, '.canonical_base'));
  ok(sh(`git diff $(cat ${out}/.canonical_base 2>/dev/null)`, ws) === sh('git diff', ws),
    'without .canonical_base the save command is plain `git diff`');
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}

if (failures) { console.error(`FAIL: ${failures} check(s) failed.`); process.exit(1); }
console.log('PASS: best_patch.diff is taken against the canonical and the TechLead knows what was committed.');
