#!/usr/bin/env node
// Layer-2 GPU probe (manual; NOT part of run_tests.sh). Drives one candidate through
// the exact pre-commit evidence path AsmEvo uses, without any LLM agent:
//
//   asm_preprocess.sh (fresh workspace from the TRUE K0 + capture)
//   -> optional mutation of kernel.s (git-tracked, like a variation patch)
//   -> lib/formal_control.runFormalRetest  (asm_formal_retest.sh, orchestrator path)
//   -> lib/commit_gate.authoritativeFormalValidation + normalizeDirectorValidation
//   -> passesCommitGate with AsmEvo's FORMAL gate options
//
// Usage:
//   node tests/gpu/formal_gate_probe.mjs --object <K0.co> --capture <dir> --work <dir>
//        --gpus 0[,1] [--mutation none|nop|patch:<file>] [--paired-blocks N]
//
// --mutation none : formal A/A (rebuilt K0 vs K0); expect correctness pass, ~1.0x,
//                   no_significant_gain, committed=false.
// --mutation nop  : insert `s_nop 0` before the first s_endpgm (a no-op instruction);
//                   expect correctness pass and committed=false.
// Prints one JSON summary on stdout; writes it to <work>/probe_summary.json.
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync, mkdirSync, rmSync } from 'node:fs';
import path from 'node:path';
import { randomUUID } from 'node:crypto';

import { runFormalRetest } from '../../lib/formal_control.mjs';
import {
  authoritativeFormalValidation, gateOptionsFromArgs, normalizeDirectorValidation,
  passesCommitGate,
} from '../../lib/commit_gate.mjs';
import { verifyFormalArtifacts } from '../../lib/formal_artifacts.mjs';

const IMPL = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../..');
const ASM_LAYER = path.join(IMPL, 'asm_layer');
const GPU_LOCK = path.join(IMPL, 'kernel_base', 'scripts', 'gpu_lock.sh');

const argv = process.argv.slice(2);
const opt = (name, fallback = '') => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : fallback;
};
const object = path.resolve(opt('object'));
const capture = path.resolve(opt('capture'));
const work = path.resolve(opt('work'));
const gpus = opt('gpus', '0');
const mutation = opt('mutation', 'none');
const pairedBlocks = opt('paired-blocks', '');
if (!existsSync(object) || !existsSync(path.join(capture, 'capture_complete'))) {
  console.error('usage: formal_gate_probe.mjs --object K0 --capture DIR --work DIR --gpus 0 [--mutation none|nop|patch:FILE]');
  process.exit(2);
}

const t0 = Date.now();
const ws = path.join(work, 'validation_workspace');
rmSync(ws, { recursive: true, force: true });
mkdirSync(work, { recursive: true });
const firstGpu = gpus.split(',')[0].trim();
const pre = spawnSync('bash', [GPU_LOCK, firstGpu, 'bash',
  path.join(ASM_LAYER, 'scripts', 'asm_preprocess.sh'), object, ws, '--capture', capture],
{ encoding: 'utf8', maxBuffer: 64 << 20 });
writeFileSync(path.join(work, 'preprocess.log'), `${pre.stdout}\n----stderr----\n${pre.stderr}`);
if (pre.status !== 0 || !/GEAK_ASM_BASELINE_FROZEN=1/.test(pre.stdout)) {
  console.error(`asm_preprocess failed (rc=${pre.status}); see ${work}/preprocess.log`);
  process.exit(1);
}
const preprocessS = (Date.now() - t0) / 1000;
const kv = Object.fromEntries(pre.stdout.split('\n')
  .filter((l) => l.startsWith('GEAK_ASM_')).map((l) => l.split('=', 2)));

const git = (...a) => execFileSync('git', ['-C', ws, '-c', 'user.email=probe@asmevo',
  '-c', 'user.name=probe', ...a], { encoding: 'utf8' });
writeFileSync(path.join(ws, '.gitignore'), ['ref.co', '*.co', '*.hsaco', 'candidate.*',
  '__pycache__/', 'generated_persistent_harness/', 'build/', 'build_route.json',
  'realcap_*', '.avo_screening_*.json', '.geak_formal_session_id', '*.lock', ''].join('\n'));
git('init', '-q');
git('add', '-A');
git('commit', '-q', '-m', 'probe baseline');

let mutationNote = 'none (formal A/A)';
if (mutation === 'nop') {
  const ks = path.join(ws, 'kernel.s');
  const text = readFileSync(ks, 'utf8');
  const idx = text.search(/^\s*s_endpgm\b/m);
  if (idx < 0) throw new Error('no s_endpgm in kernel.s');
  writeFileSync(ks, `${text.slice(0, idx)}\ts_nop 0  // asmevo probe: deliberate no-op\n${text.slice(idx)}`);
  mutationNote = 'inserted `s_nop 0` before the first s_endpgm';
} else if (mutation.startsWith('patch:')) {
  execFileSync('git', ['-C', ws, 'apply', path.resolve(mutation.slice(6))]);
  mutationNote = `applied ${mutation.slice(6)}`;
}
const diff = git('diff', '--stat');

const sessionId = `probe_${Date.now()}_${randomUUID().slice(0, 8)}`;
const t1 = Date.now();
const run = await runFormalRetest({
  languageMode: 'asm', asmWorkflowDir: ASM_LAYER, irWorkflowDir: '',
  gpuCandidates: gpus, workspace: ws, sessionId,
  pairedBlocks, captureDir: capture,
});
const formalS = (Date.now() - t1) / 1000;
writeFileSync(path.join(work, 'formal.log'), `${run.stdout}\n----stderr----\n${run.stderr}`);
const reportPath = path.join(ws, 'realcap_paired_result.json');
const summary = {
  object, capture, gpus, mutation: mutationNote, diff_stat: diff.trim(),
  branch_mode: kv.GEAK_ASM_BRANCH_MODE, rebuild_capable: kv.GEAK_ASM_REBUILD_CAPABLE,
  k0_identical_to_capture: readFileSync(object).equals(readFileSync(path.join(capture, 'kernel.hsaco'))),
  ref_co_identical_to_capture: readFileSync(path.join(ws, 'ref.co')).equals(readFileSync(path.join(capture, 'kernel.hsaco'))),
  harness: kv.GEAK_ASM_HARNESS,
  preprocess_s: preprocessS, formal_s: formalS,
  formal_returncode: run.returncode, session_id: sessionId,
  report_path: existsSync(reportPath) ? reportPath : '',
};
if (existsSync(reportPath)) {
  const report = JSON.parse(readFileSync(reportPath, 'utf8'));
  const stats = report.statistics || {};
  Object.assign(summary, {
    report_status: report.status,
    correctness: report.correctness?.status,
    regions: `${report.correctness?.regions_identical}/${report.correctness?.regions_total}`,
    perf_backend: report.correctness?.backend,
    correctness_comparison: report.correctness?.comparison,
    speedup: stats.speedup_estimate,
    ci: stats.speedup_ci95,
    speedup_cv: stats.speedup_cv,
    positive_block_fraction: stats.positive_block_fraction,
    calibrated_margin: stats.calibrated_margin,
    aa_calibration_passed: stats.aa_calibration_passed,
    aa_noise_interval: stats.aa_noise_interval,
    baseline_us_median: stats.baseline_us_median,
    candidate_us_median: stats.candidate_us_median,
    candidate_sha256: report.artifact?.candidate_sha256,
    baseline_sha256: report.artifact?.baseline_sha256,
  });
  try {
    // Same order as avo_workflow.js ingest: re-hash the on-disk artifacts first.
    report.artifact = verifyFormalArtifacts(
      report.artifact, reportPath, report.correctness?.validation_policy_sha256 || '');
    const ver = normalizeDirectorValidation(
      authoritativeFormalValidation({}, report, reportPath, sessionId));
    const opts = { ...gateOptionsFromArgs({}, true), minCommitSpeedup: 1.0,
      significanceMargin: 0, requireFormalEvidence: true };
    summary.validation_status = ver.director_validation_status || ver.formal_status;
    summary.verify_status = ver.status;
    summary.committed = passesCommitGate(ver, 1.0, opts);
  } catch (error) {
    summary.ingest_error = String(error?.message || error);
    summary.committed = false;
  }
} else {
  summary.committed = false;
  summary.stderr_tail = String(run.stderr || '').slice(-2000);
}
writeFileSync(path.join(work, 'probe_summary.json'), `${JSON.stringify(summary, null, 2)}\n`);
console.log(JSON.stringify(summary, null, 2));
