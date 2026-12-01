#!/usr/bin/env node
// CPU-only preparation/preflight of extractor returns. The workflow remains the
// authority: compile its actual schemas, identity gate and evidence-file reader.
import * as fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { validate } from '../../interface/runtime/engine/schema.mjs';
import { verifySourceDelivery } from './kernel_source_delivery.mjs';

const workflowPath = fileURLToPath(new URL('../e2e_workflow.js', import.meta.url));
export async function loadContract(filename = workflowPath) {
  const source = await fs.readFile(filename, 'utf8');
  const block = (start, end) => {
    const a = source.indexOf(start), b = source.indexOf(end, a);
    if (a < 0 || b <= a) throw new Error(`workflow contract block unavailable: ${start}`);
    return source.slice(a, b);
  };
  const code = [
    block('const obj =', '// Result of the ensure_flydsl'),
    block('const SMOKE_STATUS =', 'const OPBENCH_SCHEMA ='),
    block('const EXTRACT_SCHEMA =', 'const KERNEL_LAYER_SCHEMA ='),
    block('const CALLABLE_SPEC_RX =', 'const PRE_FLAGGED_HEADS ='),
    block('const hasFrozenBaseline =', '// Why an extraction failed'),
  ].join('\n');
  // The schema block gates the PD fields on the run's IS_PD; the extractor schemas carry none.
  return new Function(`const IS_PD = false;\n${code}\nreturn {
    EXTRACT_SCHEMA, EXTRACT_OP_SCHEMA, kernelSelectionVerified, hasFrozenBaseline,
    guardUnhydratedVerdicts
  };`)();
}

// Opt-in transport: hydrate exact Python verdicts before the selection gate reads them. A file
// or hash error can NEVER fall back to an inline claim of PASS -- it becomes an explicit
// selection_evidence_error instead.
//
// This lives HERE rather than in e2e_workflow.js because reading and hashing a file needs the
// filesystem, and the workflow script runs in a sealed sandbox that has none (see the
// "RUNTIME SANDBOX CONTRACT" comment there). This file is ordinary Node, so it is the one place
// the check can actually run. The workflow carries only a pure guard that refuses an
// unhydrated ref.
export async function hydrateExtractionVerdicts(ext) {
  if (!ext || typeof ext !== 'object') return ext;
  const phases = Array.isArray(ext.phase_selection_validations) ? ext.phase_selection_validations : [];
  if (!ext.selection_validation_ref && !phases.some(p => p && p.selection_validation_ref)) return ext;
  const out = { ...ext };
  try {
    const task = await fs.realpath(ext.task_dir);
    const readVerdict = async (row) => {
      if (!row || !row.selection_validation_ref) return row;
      const ref = row.selection_validation_ref;
      if (typeof ref.path !== 'string' || !ref.path.trim() ||
          typeof ref.sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(ref.sha256))
        throw new Error('selection_validation_ref requires path and lowercase SHA-256');
      const file = await fs.realpath(path.resolve(task, ref.path));
      const relative = path.relative(task, file);
      if (!relative || relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative))
        throw new Error('selection verdict must be a file inside task_dir');
      const bytes = await fs.readFile(file);
      if (createHash('sha256').update(bytes).digest('hex') !== ref.sha256)
        throw new Error(`selection verdict SHA-256 mismatch: ${ref.path}`);
      const verdict = JSON.parse(bytes.toString('utf8'));
      if (!verdict || verdict.contract !== 'kernel_selection')
        throw new Error(`not a kernel_selection verdict: ${ref.path}`);
      return { ...row, selection_validation: verdict };
    };
    Object.assign(out, await readVerdict(out));
    if (Array.isArray(ext.phase_selection_validations)) {
      out.phase_selection_validations = [];
      for (const row of phases) out.phase_selection_validations.push(await readVerdict(row));
    }
  } catch (error) {
    out.selection_evidence_error = `selection evidence file invalid: ${error.message || error}`;
  }
  return out;
}

export async function checkDelivery(kernel, result, phase, contract = null) {
  if (!['extract', 'extract_op'].includes(phase)) throw new Error('phase must be extract or extract_op');
  contract ||= await loadContract();
  const schema = validate(result, phase === 'extract' ? contract.EXTRACT_SCHEMA : contract.EXTRACT_OP_SCHEMA);
  const hydrated = await hydrateExtractionVerdicts(result);
  let selection;
  try { selection = contract.kernelSelectionVerified(kernel, hydrated); }
  catch (e) { selection = { ok: false, why: `malformed selection evidence: ${e.message}` }; }
  const smoke = phase === 'extract' ? hydrated?.unittest_smoke : hydrated?.smoke;
  const checks = {
    schema, selection,
    baseline_declaration: { ok: contract.hasFrozenBaseline(hydrated) },
    task: { ok: !!hydrated?.task_dir && hydrated?.editable !== false },
    ut_status: { ok: smoke === 'pass', reported: smoke ?? null },
    source_delivery: await verifySourceDelivery(kernel, hydrated),
  };
  return { ok: Object.values(checks).every(c => c.ok), phase, checks,
    scope: 'delivery contract only; reads recorded evidence, does not run or independently certify GPU UTs' };
}

// The complete AgentX skill owns selection and its intermediate metadata.
// Handoff verifies the completed UT against its source/binding evidence; it
// does not reapply the legacy selection-only contract to a passing task.
export async function checkLiveBind(result, python = process.env.GEAK_PYTHON || 'python3') {
  let task, meta;
  try { task = await fs.realpath(result.task_dir); } catch { return { ok: false, why: 'task_dir is unreadable' }; }
  try { meta = JSON.parse(await fs.readFile(path.join(task, 'meta.json'), 'utf8')); }
  catch { return { ok: true, note: 'no meta.json' }; }
  const bind = meta?.candidate_bind;
  if (!bind || typeof bind !== 'object') return { ok: true, note: 'no candidate_bind' };
  const spec = bind.kind === 'rebind' ? String(bind.target || '') : String(bind.module || '');
  const module = bind.kind === 'rebind' ? spec.split(':')[0] : spec;
  const top = module.split('.')[0];
  if (!/^[A-Za-z_]\w*$/.test(top)) return { ok: false, bind: spec, why: 'candidate_bind names no importable module' };
  const live = meta.candidate_bind_live;
  if (live && typeof live === 'object' && (live.target || live.module) !== (bind.target || bind.module)) {
    return { ok: false, bind: spec, live: live.target || live.module,
      why: 'candidate_bind differs from candidate_bind_live: the integrator replays candidate_bind, so bind the live seam there' };
  }
  const inTask = (p) => { const r = path.relative(task, path.resolve(p || '.')); return !r.startsWith('..') && !path.isAbsolute(r); };
  const pythonPath = (process.env.PYTHONPATH || '').split(path.delimiter).filter(p => p && !inTask(p)).join(path.delimiter);
  const probe = spawnSync(python, ['-c',
    'import importlib.util, json, os, sys\n' +
    'task = os.path.realpath(sys.argv[2])\n' +
    'sys.path[:] = [p for p in sys.path if not os.path.realpath(p or ".").startswith(task + os.sep) and os.path.realpath(p or ".") != task]\n' +
    's = importlib.util.find_spec(sys.argv[1])\n' +
    'f = (s.origin or (list(s.submodule_search_locations or []) or [""])[0]) if s else ""\n' +
    'print(json.dumps({"found": bool(s), "file": f or ""}))', top, task],
    { cwd: '/', encoding: 'utf8', timeout: 60000, env: { ...process.env, PYTHONPATH: pythonPath } });
  let found;
  try { found = JSON.parse(String(probe.stdout || '').trim().split('\n').pop()); } catch { found = null; }
  if (!found) return { ok: false, bind: spec, why: `could not probe the serving environment for ${top}: ${String(probe.stderr || probe.error || '').slice(-300)}` };
  if (!found.found || (found.file && inTask(found.file))) {
    return { ok: false, bind: spec, module: top,
      why: `candidate_bind ${spec} names ${top}, which the serving environment does not import (it exists only in the task). ` +
        'Rebind the live seam instead, e.g. "<module>:<Class>.forward" -- the overlay rebinds class attributes.' };
  }
  return { ok: true, bind: spec, resolves: found.file };
}

export async function checkPreparedUT(kernel, result, phase, contract = null) {
  if (!['extract', 'extract_op'].includes(phase)) throw new Error('phase must be extract or extract_op');
  contract ||= await loadContract();
  const smoke = phase === 'extract' ? result?.unittest_smoke : result?.smoke;
  const selected = kernel.selected_device_kernels || [kernel.device_kernel];
  const phases = kernel.joint_ut?.phases || kernel.dispatch_ut?.phases || [];
  const declared = new Set(phases.flatMap(p => p.required_device_kernels || [p.device_kernel]));
  const checks = {
    baseline_declaration: { ok: contract.hasFrozenBaseline(result) },
    task: { ok: typeof result?.task_dir === 'string' && !!result.task_dir && result.editable !== false },
    ut_status: { ok: smoke === 'pass', reported: smoke ?? null },
    source_delivery: await verifySourceDelivery({ ...kernel, source_delivery_required: true }, result),
    live_bind: await checkLiveBind(result),
    boundary: { ok: Array.isArray(selected) && selected.length > 0 &&
      selected.every(k => typeof k === 'string' && k.trim()) &&
      (phases.length ? selected.every(k => declared.has(k)) : selected.length === 1) },
  };
  return { ok: Object.values(checks).every(check => check.ok), phase, checks,
    scope: 'completed UT/source evidence consistency; selection stays within the skill; does not rerun GPU tests' };
}

export async function attachVerdict(result, file, regime = null) {
  const out = structuredClone(result);
  const task = await fs.realpath(out.task_dir);
  const filename = await fs.realpath(path.resolve(task, file));
  const relative = path.relative(task, filename);
  if (!relative || relative === '..' || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative))
    throw new Error('selection verdict must be inside task_dir');
  const bytes = await fs.readFile(filename);
  const verdict = JSON.parse(bytes.toString('utf8'));
  if (verdict?.contract !== 'kernel_selection') throw new Error('expected raw kernel_selection.py JSON');
  const rows = regime === null ? [out] : (out.phase_selection_validations || []).filter(r => r.regime === regime);
  if (rows.length !== 1) throw new Error(`expected exactly one existing phase result for ${regime}`);
  const row = rows[0];
  row.selection_validation_ref = { path: relative, sha256: createHash('sha256').update(bytes).digest('hex') };
  delete row.selection_validation;
  return out;
}

async function main(argv) {
  const options = {}, phaseFiles = [];
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    if (flag === '--help') {
      console.log('node kernel_extraction_delivery.mjs --kernel KERNEL.json --result draft.json --phase extract|extract_op [--prepared] [--verdict task-relative.json] [--phase-verdict REGIME=task-relative.json ...] [--out RETURN.json]');
      return;
    }
    if (flag === '--prepared') { options.prepared = true; continue; }
    if (!['--kernel', '--result', '--phase', '--verdict', '--phase-verdict', '--out'].includes(flag) || !argv[i + 1])
      throw new Error(`unknown or incomplete option: ${flag}`);
    const value = argv[++i];
    if (flag === '--phase-verdict') phaseFiles.push(value);
    else options[flag.slice(2)] = value;
  }
  if (!options.kernel || !options.result || !options.phase)
    throw new Error('--kernel, --result and --phase are required; --kernel is the original KERNEL input');
  const kernel = JSON.parse(await fs.readFile(options.kernel, 'utf8'));
  if (kernel?.entity_kind !== 'gpu_kernel' || !kernel.device_kernel)
    throw new Error('--kernel must contain the original GPU KERNEL object, not a task meta or result');
  let result = JSON.parse(await fs.readFile(options.result, 'utf8'));
  if (options.verdict) result = await attachVerdict(result, options.verdict);
  for (const value of phaseFiles) {
    const split = value.indexOf('=');
    if (split <= 0 || split === value.length - 1) throw new Error('--phase-verdict requires REGIME=path');
    result = await attachVerdict(result, value.slice(split + 1), value.slice(0, split));
  }
  const report = await (options.prepared ? checkPreparedUT : checkDelivery)(kernel, result, options.phase);
  // Never replace a previous deliverable with a failed draft.
  if (report.ok && options.out) await fs.writeFile(options.out, JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(report, null, 2));
  process.exitCode = report.ok ? 0 : 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main(process.argv.slice(2)).catch(error => {
    console.error(JSON.stringify({ ok: false, error: error.message }));
    process.exitCode = 1;
  });
}
