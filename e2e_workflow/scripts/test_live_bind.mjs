// A prepared UT's candidate_bind must name code the live server imports (checkLiveBind). Run: node test_live_bind.mjs
import assert from 'node:assert/strict';
import * as fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { checkLiveBind, checkPreparedUT } from './kernel_extraction_delivery.mjs';

const root = await fs.mkdtemp(path.join(os.tmpdir(), 'live_bind_'));
async function task(name, meta, files = {}) {
  const dir = path.join(root, name);
  await fs.mkdir(dir, { recursive: true });
  if (meta) await fs.writeFile(path.join(dir, 'meta.json'), JSON.stringify(meta));
  for (const [rel, text] of Object.entries(files)) {
    await fs.mkdir(path.dirname(path.join(dir, rel)), { recursive: true });
    await fs.writeFile(path.join(dir, rel), text);
  }
  return { task_dir: dir };
}

try {
  for (const [name, bind] of [['live_module', { kind: 'module', module: 'json.decoder', file: 'kernel_src/decoder.py' }],
    ['live_method', { kind: 'rebind', target: 'json.decoder:JSONDecoder.decode', impl_module: 'seam', impl_attr: 'decode', file: 'kernel_src/seam.py' }]]) {
    const ok = await checkLiveBind(await task(name, { candidate_bind: bind }));
    assert.equal(ok.ok, true, JSON.stringify(ok));
  }
  let r = await checkLiveBind(await task('kernel_src_module',
    { candidate_bind: { kind: 'module', module: 'router_dispatch_prep_seam', file: 'kernel_src/router_dispatch_prep_seam.py' } },
    { 'kernel_src/router_dispatch_prep_seam.py': 'def region_forward(): pass\n' }));
  assert.match(r.ok === false && r.why, /does not import/);
  const t = await task('dispatch_module',
    { candidate_bind: { kind: 'rebind', target: 'kf_region_dispatch:region_forward', impl_module: 'seam', impl_attr: 'forward', file: 'kernel_src/seam.py' } },
    { 'baseline_overlay/kf_region_dispatch.py': 'region_forward = None\n', 'kf_region_dispatch.py': 'region_forward = None\n' });
  const saved = process.env.PYTHONPATH;
  process.env.PYTHONPATH = [t.task_dir, path.join(t.task_dir, 'baseline_overlay'), saved].filter(Boolean).join(path.delimiter);
  try { r = await checkLiveBind(t); } finally { if (saved === undefined) delete process.env.PYTHONPATH; else process.env.PYTHONPATH = saved; }
  assert.equal(r.ok, false, JSON.stringify(r));
  r = await checkLiveBind(await task('live_aside', {
    candidate_bind: { kind: 'rebind', target: 'json:loads', impl_module: 'seam', impl_attr: 'f', file: 'kernel_src/seam.py' },
    candidate_bind_live: { kind: 'rebind', target: 'json.decoder:JSONDecoder.decode' } }));
  assert.match(r.ok === false && r.why, /candidate_bind_live/);
  assert.equal((await checkLiveBind(await task('no_bind', { target_callable: 'pkg:op' }))).ok, true);
  assert.equal((await checkLiveBind(await task('no_meta', null))).ok, true);
  const bad = await task('prepared', { candidate_bind: { kind: 'module', module: 'only_here', file: 'kernel_src/only_here.py' } },
    { 'kernel_src/only_here.py': '' });
  const report = await checkPreparedUT({ device_kernel: 'k', selected_device_kernels: ['k'] }, { ...bad, smoke: 'pass' }, 'extract_op');
  assert.deepEqual([report.ok, report.checks.live_bind.ok], [false, false]);
  console.log('PASS test_live_bind');
} finally {
  await fs.rm(root, { recursive: true, force: true });
}
