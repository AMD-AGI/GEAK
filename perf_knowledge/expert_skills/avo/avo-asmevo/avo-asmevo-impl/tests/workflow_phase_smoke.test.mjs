import baseTest from 'node:test';

// AsmEvo runs only binary/asm. These upstream PerfSkills fixtures encode source- or
// IR-mode semantics (repeated protocol, source formal runner, IR baseline, source-shaped
// verify mocks that ASM's screening/formal gate correctly refuses). They are skipped here,
// not deleted, so a resync with PerfSkills shows exactly what diverged. Source-mode
// coverage lives in avo-source and in PerfSkills avo-workflow.
const NOT_APPLICABLE_TO_ASMEVO = new Set([
  "workflow phases complete with mocked single operator",
  "workflow phases complete with mocked team operator",
  "an original modified during the run flags final validation and skips apply",
  "invalid IR baseline stops before every evolution attempt",
  "a repeated-protocol run with no promoted candidate still asks the Director",
  "source final validation keeps the director as formal runner",
  "team operator honors TechLead stop once early_stop opts into it",
  "a confirmed TechLead stop cannot end the run while the budget still fits a round",
  "a refused stop is re-planned rather than forfeited to a generic escape probe",
  "a TechLead that will not re-plan still leaves the round an escape direction",
  "team operator refuses a lone TechLead stop and still spends the round",
  "a harness that cannot measure aborts quickly instead of burning the budget",
  "workers returning unusable evidence get a looser budget than a dead rig",
  "a capture that moves mid-run stops the single run at once",
  "a capture that moves mid-run stops the team run at once",
  "a team verifier outage is charged to the agent budget, not the rig",
  "ESCALATE applies the same capture-drift abort as a normal team round",
  "ESCALATE verifier outages consume the agent budget, not the rig budget",
  "a formal report failing its contract is not reported as an infrastructure fault",
  "Source final validation is measured by the orchestrator, not the Director",
  "Source formal reruns over a Director report that copies the runner markers",
  "Source formal ignores an inflated sidecar report built from a real run",
  "Source formal correctness failure comes from the orchestrator run",
  "Source formal infrastructure failure never falls back to the Director report",
  "Source precommit is measured by the orchestrator in the labelled workspace"
]);
const test = (name, ...rest) => (NOT_APPLICABLE_TO_ASMEVO.has(name)
  ? baseTest.skip(`${name} [source/IR fixture; not applicable to AsmEvo]`, ...rest)
  : baseTest(name, ...rest));
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, mkdirSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { captureIdentity } from '../lib/formal_artifacts.mjs';

const HERE = path.dirname(new URL(import.meta.url).pathname);
const WORKFLOW_DIR = path.resolve(HERE, '..');
const SCRIPT = path.join(WORKFLOW_DIR, 'avo_workflow.js');

function transformWorkflow(source) {
  const scriptDir = path.dirname(SCRIPT);
  let body = source.replace(
    /import\(\s*(['"])(\.[^'"]+)\1\s*\)/g,
    (_match, _quote, spec) => `import(${JSON.stringify(
      pathToFileURL(path.resolve(scriptDir, spec)).href)})`);
  body = body.replace(/^([ \t]*)export\s+/gm, '$1');
  return body;
}

async function runSmoke(operator, {
  techLeadStop = false, variation = null, verify = null, extraArgs = {},
  setupResult = null, seedState = null, directions = null, agentNull = null,
  techLeadReplanStops = false, benchmarkResult = null, onLabel = null,
  directorValidate = null, pruneWorktrees = null, precommit = null,
} = {}) {
  const root = mkdtempSync(path.join(tmpdir(), `avo-phase-${operator}-`));
  const kernel = path.join(root, 'kernel');
  const evalDir = path.join(root, 'eval');
  const repo = path.join(evalDir, 'avo_repo');
  mkdirSync(kernel, { recursive: true });
  mkdirSync(repo, { recursive: true });
  // What director setup records; final validation re-checks it deterministically.
  writeFileSync(path.join(kernel, 'kernel.py'), 'original\n');
  execFileSync('python3', [path.join(WORKFLOW_DIR, 'scripts', 'orig_manifest.py'),
    'write', kernel, path.join(evalDir, 'orig_manifest.sha256')]);
  // AsmEvo accepts only binary/asm: a fixture that names no language runs as an ASM
  // campaign with a valid recovered-kernel branch policy (tests that exercise the
  // gate itself pass an explicit target_language).
  if (!Object.prototype.hasOwnProperty.call(extraArgs, 'target_language')) {
    writeFileSync(path.join(repo, 'meta.json'), JSON.stringify({
      kernel: 'fixture', arch: 'gfx942',
      branch_safety: { mode: 'no_numeric_branches', baseline_roundtrip: { ok: true } },
    }));
  }
  if (seedState) seedState({ evalDir, repo, root });
  const phases = [];
  const labels = [];
  const prompts = [];
  const logs = [];

  const agent = async (prompt, options = {}) => {
    const label = options.label || '';
    labels.push(label);
    if (onLabel) onLabel(label, { evalDir });
    prompts.push({ label, prompt: String(prompt || ''), deadline_ms: options.deadline_ms,
      env: options.env });
    // Mirrors the shim contract: agent() resolves to null once it gives up, which
    // is how an unreachable backend reaches the workflow.
    if (agentNull && agentNull(label)) return null;
    if (label === 'director:setup') {
      if (setupResult) return setupResult({ evalDir, repo });
      return { resume: false, eval_dir: evalDir, avo_repo: repo,
        baseline_dir: path.join(evalDir, 'baseline'), kernel_name: 'fixture',
        source_files: [] };
    }
    if (label === 'benchmark_engineer') {
      if (benchmarkResult) return benchmarkResult;
      return { commandment_path: path.join(evalDir, 'COMMANDMENT.md'),
        correctness_cmd: 'true', benchmark_cmd: 'true', profile_cmd: 'true',
        baseline_per_case: [{ name: 'case', baseline_ms: 1, optimized_ms: 1, speedup: 1 }],
        baseline_geomean_ms: 1, num_test_cases: 1, reliable: true,
        correctness: 'pass', correctness_backend: 'generated-persistent',
        correctness_method: 'private_capture_view_baseline_candidate',
        baseline_roundtrip: true, capture_identity_match: true,
        correctness_evidence: '/tmp/fixture-correctness.json' };
    }
    if (label === 'lineage_engineer:seed') return { seeded: true, tag: 'avo-v0' };
    if (label.startsWith('tech_lead:replan')) {
      // The one re-prompt a refused stop earns. Default: TechLead complies and plans for
      // real; techLeadReplanStops models the one that keeps refusing.
      if (techLeadReplanStops) return { stop: true, reasoning: 'still exhausted', directions: [] };
      return { stop: false, reasoning: 'replanned under a refused stop', directions: [{
        id: 'r0', title: 'replanned direction', specialty: 'algorithm',
        focus_files: ['kernel.py'], expected_speedup: 1.02, prompt: 'replanned fixture probe',
      }] };
    }
    if (label.startsWith('tech_lead:plan')) {
      return { stop: techLeadStop, reasoning: techLeadStop ? 'search exhausted' : 'fixture',
        directions: techLeadStop ? [] : (directions || [{
        id: 'd0', title: 'fixture direction', specialty: 'algorithm',
        focus_files: ['kernel.py'], expected_speedup: 1.01, prompt: 'no-op fixture',
      }]) };
    }
    if (label.startsWith('supervisor c')) {
      return {
        diagnosis: 'fixture stall',
        mark_failed: [],
        new_directions: [{
          name: 'supervisor escape', expected: 'exercise ESCALATE health gates',
          prompt: 'run one deterministic rescue attempt',
        }],
        converge: false,
      };
    }
    if (label.startsWith('variation') || label.startsWith('escalate_')) {
      if (variation) return variation(label, String(prompt || ''));
      return { status: 'no_change', strategy: 'fixture', patch_file: '',
        patch_hash: '', self_speedup: 1, per_case: [], rationale: 'fixture' };
    }
    if (label.startsWith('verify') && verify) return verify(label, String(prompt || ''));
    if (label.startsWith('director:precommit') && precommit) {
      return precommit(label, String(prompt || ''), { evalDir });
    }
    if (label === 'tech_lead:report') {
      return { final_speedup_geomean: 1, final_speedup_arithmetic: 1,
        steps: 1, commits: 0, report_path: path.join(evalDir, 'report.md'),
        final_patch: path.join(evalDir, 'final_patch.diff'),
        per_case: [{ name: 'case', baseline_ms: 1, optimized_ms: 1, speedup: 1 }] };
    }
    if (label === 'director:validate') {
      if (directorValidate) return directorValidate({ evalDir, prompt: String(prompt || '') });
      return { kernel_name: 'fixture', director_verified_speedup_geomean: 1,
        director_verified_speedup_arithmetic: 1, reported_speedup_geomean: 1,
        validation_status: 'accepted', correctness: 'pass',
        formal_status: 'not_applicable', infrastructure_status: 'healthy',
        per_case: [{ name: 'case', baseline_ms: 1, optimized_ms: 1, speedup: 1 }],
        applied_to_original: 'false', final_patch: path.join(evalDir, 'final_patch.diff') };
    }
    if (label === 'director:cleanup') return { cleaned: true };
    throw new Error(`unexpected agent label: ${label}`);
  };

  const pipeline = async (items, ...stages) => {
    const settled = await Promise.allSettled(items.map((item) => stages.reduce(
      (promise, stage) => promise.then(stage), Promise.resolve(item))));
    const failed = settled.find((result) => result.status === 'rejected');
    if (failed) throw failed.reason;
    return settled.map((result) => result.value);
  };
  const resolvedExtraArgs = { ...extraArgs };
  if (resolvedExtraArgs.eval_dir === '$EVAL_DIR') {
    resolvedExtraArgs.eval_dir = evalDir;
  }
  const args = {
    kernel_path: kernel,
    workflow_dir: WORKFLOW_DIR,
    exp_root: path.join(root, 'exp'),
    budget_s: 60,
    max_steps: 1,
    min_commits: 0,
    use_profiling: 'false',
    // Formal-report wait/retry behavior is covered by commit_gate.test.mjs.
    // Smoke fixtures do not launch a real harness, so never spend production
    // wait budgets looking for an artifact they intentionally do not write.
    formal_report_wait_ms: 5,
    operator,
    operator_directions: 1,
    gpu_ids: '0',
    target_language: 'asm',
    ...resolvedExtraArgs,
  };

  // Mirror the real signature — addWorktree(avoRepo, wsPath, ref). Swapping the
  // last two made the mock mkdir the *ref* as a relative path, which littered the
  // checkout with empty avo-v{N} directories and handed roles a WORKSPACE of
  // "avo-v0" instead of a path, so a mis-wired workspace could not be caught here.
  const provisioned = [];
  globalThis.addWorktree = (_repo, wsPath, _ref) => {
    mkdirSync(wsPath, { recursive: true });
    provisioned.push(wsPath);
    return wsPath;
  };
  globalThis.pruneWorktrees = pruneWorktrees
    ? (repo, under, opts) => pruneWorktrees(opts, provisioned.splice(0))
    : () => 0;
  globalThis.recordAttempt = () => true;
  globalThis.syncAvoHeartbeat = () => true;

  try {
    const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
    const fn = new AsyncFunction('args', 'agent', 'phase', 'log', 'pipeline',
      transformWorkflow(readFileSync(SCRIPT, 'utf8')));
    const result = await fn(args, agent, (name) => phases.push(name),
      (msg) => logs.push(String(msg)), pipeline);
    return { result, phases, labels, prompts, logs };
  } finally {
    delete globalThis.addWorktree;
    delete globalThis.pruneWorktrees;
    delete globalThis.recordAttempt;
    delete globalThis.syncAvoHeartbeat;
    rmSync(root, { recursive: true, force: true });
  }
}

for (const operator of ['single', 'team']) {
  test(`workflow phases complete with mocked ${operator} operator`, async () => {
    const { result, phases, labels } = await runSmoke(operator);
    assert.deepEqual(phases, ['Setup', 'Benchmark', 'Seed', 'Evolve', 'Report', 'Validate', 'Cleanup']);
    assert.equal(result.validation_status, 'accepted');
    assert.equal(result.steps, 1);
    assert.ok(labels.some((label) => label.startsWith('variation')));
    if (operator === 'team') {
      assert.ok(labels.some((label) => label.startsWith('tech_lead:plan')));
    }
  });
}

test('an original modified during the run flags final validation and skips apply', async () => {
  let kernelFile = '';
  const { result, labels, logs } = await runSmoke('single', {
    seedState: ({ root }) => { kernelFile = path.join(root, 'kernel', 'kernel.py'); },
    onLabel: (label) => {
      if (label === 'director:validate') writeFileSync(kernelFile, 'tampered\n');
    },
  });
  assert.equal(result.validation_status, 'flagged');
  assert.ok(!labels.includes('director:apply'));
  assert.ok(logs.some((line) => /original integrity drift: integrity drift: kernel\.py/.test(line)),
    logs.join('\n'));
});

test('infra-unhealthy ASM baseline is not mislabeled baseline_invalid', async () => {
  await assert.rejects(
    runSmoke('single', {
      extraArgs: { target_language: 'asm', formal_gpu: '4,5,6,7' },
      onLabel: () => {},
      seedState: ({ repo }) => writeFileSync(
        path.join(repo, 'meta.json'),
        JSON.stringify({
          branch_safety: {
            mode: 'no_numeric_branches',
            numeric_branches_remaining: 0,
            baseline_roundtrip: { ok: true },
          },
        })),
      benchmarkResult: {
        commandment_path: '/tmp/COMMANDMENT.md',
        baseline_per_case: [{ name: 'case', latency_ms: null }],
        baseline_geomean_ms: null,
        reliable: false,
        correctness: 'pass',
        correctness_backend: 'generated-persistent',
        correctness_method: 'private_capture_view_baseline_candidate',
        baseline_roundtrip: true,
        capture_identity_match: true,
        infra_status: 'infrastructure_unhealthy',
        infra_detail: 'GPU 4 held by foreign KFD residue',
      },
    }),
    /infrastructure_unhealthy/,
  );
});

test('invalid ASM baseline stops before every evolution attempt', async () => {
  const labels = [];
  await assert.rejects(
    runSmoke('single', {
      extraArgs: { target_language: 'asm' },
      onLabel: (label) => labels.push(label),
      seedState: ({ repo }) => writeFileSync(
        path.join(repo, 'meta.json'),
        JSON.stringify({
          branch_safety: {
            mode: 'no_numeric_branches',
            numeric_branches_remaining: 0,
            baseline_roundtrip: { ok: true },
          },
        })),
      benchmarkResult: {
        commandment_path: '/tmp/COMMANDMENT.md',
        baseline_per_case: [{ name: 'case', baseline_ms: 1 }],
        baseline_geomean_ms: 1,
        reliable: true,
        correctness: 'fail',
        correctness_backend: 'generated-persistent',
        correctness_method: 'private_capture_view_baseline_candidate',
        baseline_roundtrip: true,
        capture_identity_match: true,
      },
    }),
    /baseline_invalid/,
  );
  assert.equal(labels.some(label => label.startsWith('variation')), false);
});

test('invalid IR baseline stops before every evolution attempt', async () => {
  const labels = [];
  await assert.rejects(
    runSmoke('single', {
      extraArgs: { target_language: 'triton' },
      onLabel: (label) => labels.push(label),
      seedState: ({ repo, root }) => {
        const capture = path.join(root, 'capture');
        mkdirSync(capture);
        writeFileSync(path.join(repo, 'meta.json'), JSON.stringify({
          oracle: 'kerncap',
          capture,
        }));
      },
      benchmarkResult: {
        commandment_path: '/tmp/COMMANDMENT.md',
        baseline_per_case: [{ name: 'case', baseline_ms: 1 }],
        baseline_geomean_ms: 1,
        reliable: true,
        correctness: 'fail',
        correctness_backend: 'generated-persistent',
        correctness_method: 'private_capture_view_baseline_candidate',
        capture_identity_match: true,
      },
    }),
    /baseline_invalid/,
  );
  assert.equal(labels.some(label => label.startsWith('variation')), false);
});

test('ASM variation defers redundant timing to orchestrator verification', async () => {
  const { prompts } = await runSmoke('single', {
    extraArgs: { target_language: 'asm' },
    seedState: ({ repo }) => writeFileSync(path.join(repo, 'meta.json'), JSON.stringify({
      branch_safety: {
        mode: 'no_numeric_branches',
        numeric_branches_remaining: 0,
        baseline_roundtrip: { ok: true },
      },
    })),
  });
  const worker = prompts.find((entry) => entry.label.startsWith('variation'));
  assert.ok(worker);
  assert.match(worker.prompt, /DEFER_PERFORMANCE_TO_ORCHESTRATOR[\s\S]*true/);
});

test('ASM final validation forbids a director-run formal session', async () => {
  let staleMarker = '';
  let staleSeenByDirector = null;
  const { prompts } = await runSmoke('single', {
    extraArgs: { target_language: 'asm', max_steps: 1 },
    setupResult: resumeAtV1,
    seedState: ({ repo, evalDir }) => {
      seedGitLineage({ repo, evalDir });
      writeFileSync(path.join(repo, 'meta.json'), JSON.stringify({
        branch_safety: {
          mode: 'no_numeric_branches',
          numeric_branches_remaining: 0,
          baseline_roundtrip: { ok: true },
        },
      }));
      mkdirSync(path.join(evalDir, 'validation_workspace'), { recursive: true });
      staleMarker = path.join(evalDir, 'validation_workspace', 'stale_candidate.s');
      writeFileSync(staleMarker, 'earlier candidate\n');
    },
    onLabel: (label) => {
      if (label === 'director:validate') staleSeenByDirector = existsSync(staleMarker);
    },
  });
  assert.equal(staleSeenByDirector, false, 'stale formal workspace must be cleared first');
  const validate = prompts.find((entry) => entry.label === 'director:validate');
  assert.ok(validate);
  assert.match(validate.prompt, /- FORMAL_RUNNER: orchestrator/);
  assert.deepEqual(validate.env, { GEAK_FORMAL_RETEST_FORBIDDEN: '1' });
});

for (const [language, extraArgs] of [
  ['source', { benchmark_protocol: 'paired-abba' }],
  ['asm', { target_language: 'asm' }],
]) {
  test(`a ${language} run with no promoted candidate skips the formal re-benchmark`, async () => {
    let persisted = null;
    const { result, labels, logs } = await runSmoke('single', {
      extraArgs,
      seedState: language === 'asm' ? ({ repo }) => {
        writeFileSync(path.join(repo, 'meta.json'), JSON.stringify({
          branch_safety: {
            mode: 'no_numeric_branches', numeric_branches_remaining: 0,
            baseline_roundtrip: { ok: true },
          },
        }));
      } : null,
      onLabel: (label, { evalDir }) => {
        if (label === 'director:cleanup') {
          persisted = JSON.parse(readFileSync(
            path.join(evalDir, 'director_validation.json'), 'utf8'));
        }
      },
    });
    assert.equal(result.num_commits, 0);
    assert.equal(labels.includes('director:validate'), false);
    assert.equal(result.validation_status, 'no_significant_gain');
    assert.equal(result.final_geomean, 0);
    assert.equal(result.measured_geomean, null);
    assert.equal(result.revalidation_required, false);
    assert.equal(persisted.validation_status, 'no_significant_gain');
    assert.equal(persisted.formal_status, 'not_run');
    assert.equal(persisted.infrastructure_status, 'healthy');
    assert.ok(logs.includes(
      'Validate: no promoted candidate; formal re-benchmark skipped (no_significant_gain).'));
    assert.ok(!logs.some((line) => line.startsWith('Formal JS control: running')));
    assert.ok(!logs.some((line) => line.includes('authoritative formal report rejected')));
  });
}

test('a repeated-protocol run with no promoted candidate still asks the Director', async () => {
  const { result, labels } = await runSmoke('single');
  assert.equal(result.num_commits, 0);
  assert.ok(labels.includes('director:validate'));
  assert.equal(result.validation_status, 'accepted');
});

test('source final validation keeps the director as formal runner', async () => {
  const { prompts } = await runSmoke('single');
  const validate = prompts.find((entry) => entry.label === 'director:validate');
  assert.ok(validate);
  assert.match(validate.prompt, /- FORMAL_RUNNER: director/);
  assert.deepEqual(validate.env, {});
});

test('ASM team reserves rebuild workers and raises quota after a plateau', async () => {
  const sha256 = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');
  const skillHash = sha256(path.resolve(WORKFLOW_DIR, 'asm_layer/SKILL.md'));
  const addendumHash = sha256(
    path.resolve(WORKFLOW_DIR, 'asm_layer/roles/asm_engineer_addendum.md'));
  const planned = Array.from({ length: 4 }, (_, i) => ({
    id: `p${i}`, title: `patch direction ${i}`, specialty: 'compute',
    focus_files: ['kernel.s'], expected_speedup: 1.01,
    prompt: `resource-neutral patch probe ${i}`, route_intent: 'patch',
  }));
  const pinnedRoutes = [];
  const { prompts, labels, logs } = await runSmoke('team', {
    directions: planned,
    variation: (_label, prompt) => {
      const workspace = prompt.match(/^- WORKSPACE: (.+)$/m)?.[1]?.trim();
      assert.ok(workspace, 'variation prompt carries a concrete workspace');
      const pinned = readFileSync(
        path.join(workspace, '.avo_route_intent'), 'utf8').trim();
      const requested = prompt.match(
        /"route_intent"\s*:\s*"(patch|rebuild|auto)"/)?.[1];
      if (_label.startsWith('variation_')) {
        assert.ok(requested, 'planned variation prompt carries route_intent');
        assert.equal(pinned, requested);
      }
      pinnedRoutes.push(pinned);
      return {
        status: 'no_change', strategy: 'fixture', patch_file: '', patch_hash: '',
        self_speedup: 1, per_case: [], rationale: 'fixture',
        build_route: pinned === 'rebuild' ? 'rebuild' : 'patch',
        build_route_requested: pinned, build_route_reason: 'fixture',
        build_impact: 'resource_neutral', resource_model: {}, resource_delta: {},
        failure_gate: '',
        language_skill_sha256: skillHash, language_addendum_sha256: addendumHash,
      };
    },
    extraArgs: {
      target_language: 'asm', operator_directions: 4, max_steps: 3,
      start_k: 4, stall_no_improve: 1,
    },
    seedState: ({ repo }) => writeFileSync(path.join(repo, 'meta.json'), JSON.stringify({
      branch_safety: {
        mode: 'no_numeric_branches',
        numeric_branches_remaining: 0,
        baseline_roundtrip: { ok: true },
      },
    })),
  });
  const firstRound = prompts.filter(p => p.label.startsWith('variation_0001'));
  const plateauRound = prompts.filter(p => p.label.startsWith('variation_0002'));
  const postRedirectRound = prompts.filter(p => p.label.startsWith('variation_0003'));
  const rebuilds = (entries) => entries.filter(
    p => /"route_intent":"rebuild"/.test(p.prompt));
  assert.equal(firstRound.length, 4);
  assert.ok(rebuilds(firstRound).length >= 1, 'normal exploration reserves at least 1/4');
  assert.equal(plateauRound.length, 4,
    `labels=${JSON.stringify(labels)} logs=${JSON.stringify(logs)}`);
  assert.ok(rebuilds(plateauRound).length >= 2, 'plateau exploration reserves at least 2/4');
  assert.ok(rebuilds(postRedirectRound).length >= 2,
    'rebuild quota remains at 2/4 after supervisor resets noImprove');
  assert.ok(pinnedRoutes.includes('patch'));
  assert.ok(pinnedRoutes.includes('rebuild'));
  for (const worker of rebuilds(plateauRound)) {
    assert.match(worker.prompt, /variant_count[\s\S]*2/);
    assert.match(worker.prompt, /joint|bounded_schedule/);
  }
});

test('numeric-byte-stable ASM policy hard-disables rebuild directions', async () => {
  const planned = Array.from({ length: 4 }, (_, i) => ({
    id: `r${i}`, title: `unsafe rebuild ${i}`, specialty: 'compute',
    focus_files: ['kernel.s'], expected_speedup: 1.01,
    prompt: 'attempt a structural rebuild', route_intent: 'rebuild',
    variant_count: 4, variant_family: 'joint_lds_vgpr_threshold',
  }));
  const { prompts } = await runSmoke('team', {
    directions: planned,
    extraArgs: {
      target_language: 'asm', operator_directions: 4, start_k: 4,
    },
    seedState: ({ repo }) => writeFileSync(path.join(repo, 'meta.json'), JSON.stringify({
      branch_safety: {
        mode: 'numeric_byte_stable',
        baseline_layout: { branches: [] },
        baseline_roundtrip: { ok: true },
      },
    })),
  });
  const workers = prompts.filter(p => p.label.startsWith('variation_0001'));
  assert.equal(workers.length, 4);
  for (const worker of workers) {
    assert.match(worker.prompt, /"route_intent":"patch"/);
    assert.doesNotMatch(worker.prompt, /"route_intent":"rebuild"/);
  }
});

test('single-operator ASM reserves rebuild rounds deterministically', async () => {
  const sha256 = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');
  const skillHash = sha256(path.resolve(WORKFLOW_DIR, 'asm_layer/SKILL.md'));
  const addendumHash = sha256(
    path.resolve(WORKFLOW_DIR, 'asm_layer/roles/asm_engineer_addendum.md'));
  const { prompts } = await runSmoke('single', {
    extraArgs: {
      target_language: 'asm', max_steps: 3, stall_no_improve: 99,
    },
    seedState: ({ repo }) => writeFileSync(path.join(repo, 'meta.json'), JSON.stringify({
      branch_safety: {
        mode: 'no_numeric_branches',
        numeric_branches_remaining: 0,
        baseline_roundtrip: { ok: true },
      },
    })),
    variation: (_label, prompt) => {
      const requested = prompt.match(
        /"route_intent"\s*:\s*"(patch|rebuild|auto)"/)?.[1] || 'auto';
      return {
        status: 'no_change', strategy: 'fixture', patch_file: '', patch_hash: '',
        self_speedup: 1, per_case: [], rationale: 'fixture',
        build_route: requested === 'rebuild' ? 'rebuild' : 'patch',
        build_route_requested: requested, build_route_reason: 'fixture',
        build_impact: 'resource_neutral', resource_model: {}, resource_delta: {},
        failure_gate: '', language_skill_sha256: skillHash,
        language_addendum_sha256: addendumHash,
      };
    },
  });
  const workers = prompts.filter(p => p.label.startsWith('variation s'));
  assert.equal(workers.length, 3);
  assert.match(workers[0].prompt, /"route_intent":"rebuild"/);
  assert.match(workers[1].prompt, /"route_intent":"patch"/);
  assert.match(workers[2].prompt, /"route_intent":"rebuild"/);
});

test('TechLead is told the wall-clock budget, not just the direction cap', async () => {
  // tech_lead.md rule 1 conditions its stop gate on whether budget remains, so the budget
  // has to reach the role. It used to receive only BUDGET_REMAINING, which carried the
  // per-round direction cap and no time at all — leaving the gate unevaluable and the stop
  // decided on the agent's confidence alone.
  const { prompts } = await runSmoke('team');
  const plan = prompts.find((p) => p.label.startsWith('tech_lead:plan'));
  assert.ok(plan, 'tech_lead:plan must run');
  for (const key of ['BUDGET_TOTAL_S', 'BUDGET_REMAINING_S', 'BUDGET_REMAINING_PCT',
    'ROUNDS_AFFORDABLE', 'AVG_ROUND_S', 'DIRECTION_CAP', 'MAX_STEPS']) {
    assert.ok(plan.prompt.includes(key), `plan prompt must carry ${key}`);
  }
  // The old name has to be gone, not merely supplemented: a direction count sitting under
  // a name that reads like a budget is exactly what misled the role.
  assert.equal(/\bBUDGET_REMAINING\b/.test(plan.prompt), false,
    'the ambiguous BUDGET_REMAINING must no longer be passed');
});

test('team operator honors TechLead stop once early_stop opts into it', async () => {
  const { result, labels } = await runSmoke('team', {
    techLeadStop: true, extraArgs: { early_stop: 'true' },
  });
  assert.equal(result.validation_status, 'accepted');
  assert.ok(labels.some((label) => label.startsWith('tech_lead:plan')));
  assert.equal(labels.some((label) => label.startsWith('variation')), false);
});

test('a confirmed TechLead stop cannot end the run while the budget still fits a round', async () => {
  // The regression this guards: with early_stop off the run is contracted to the full
  // budget, but a TechLead convinced it had converged re-issued the stop until the
  // confirmation streak was met, ending a 12h run at round 7 with ~10h unspent. Meeting
  // the streak must not be sufficient on its own — the budget has to be spent too.
  const { result, labels, logs } = await runSmoke('team', {
    techLeadStop: true, extraArgs: { team_stop_confirmations: 1 },
  });
  assert.equal(result.validation_status, 'accepted');
  assert.ok(labels.some((label) => label.startsWith('variation')));
  assert.ok(logs.some((line) => line.includes('REFUSED [budget_remains]')));
});

test('a refused stop is re-planned rather than forfeited to a generic escape probe', async () => {
  // Holding the budget only guarantees the round runs; this is what makes the round worth
  // running. Without the re-prompt a stopping TechLead returns no directions and the round
  // falls through to one unfocused team_escape probe.
  const { labels, prompts, logs } = await runSmoke('team', {
    techLeadStop: true, extraArgs: { team_stop_confirmations: 1 },
  });
  assert.ok(labels.some((label) => label.startsWith('tech_lead:replan')));
  assert.ok(logs.some((line) => line.includes('re-planning once')));
  // The re-prompt has to state the refusal and the budget behind it, and ask for a count
  // that reads correctly at this run's direction cap of 1.
  const replan = prompts.find((p) => p.label.startsWith('tech_lead:replan'));
  assert.ok(replan.prompt.includes('STOP_REFUSED'));
  assert.ok(replan.prompt.includes('a materially new direction'));
  const worker = prompts.find((p) => p.label.startsWith('variation'));
  assert.ok(worker, 'the round must still dispatch a worker');
  assert.ok(worker.prompt.includes('replanned fixture probe'));
  assert.equal(worker.prompt.includes('team_escape'), false);
});

test('a TechLead that will not re-plan still leaves the round an escape direction', async () => {
  const { labels, prompts } = await runSmoke('team', {
    techLeadStop: true, techLeadReplanStops: true,
    extraArgs: { team_stop_confirmations: 1 },
  });
  assert.ok(labels.some((label) => label.startsWith('tech_lead:replan')));
  const worker = prompts.find((p) => p.label.startsWith('variation'));
  assert.ok(worker, 'the round must still dispatch a worker');
  assert.ok(worker.prompt.includes('team_escape'));
});

test('a stop that will be honored is not re-planned', async () => {
  // early_stop on means the stop ends the run, so spending an extra planning call on it
  // would be pure waste.
  const { labels } = await runSmoke('team', {
    techLeadStop: true, extraArgs: { early_stop: 'true' },
  });
  assert.equal(labels.some((label) => label.startsWith('tech_lead:replan')), false);
});

test('team operator refuses a lone TechLead stop and still spends the round', async () => {
  // early_stop defaults off, which promises the full budget. One pessimistic
  // planning round must not end the run, and the refused round has to carry real
  // work rather than spin empty.
  const { result, labels, logs } = await runSmoke('team', { techLeadStop: true });
  assert.equal(result.validation_status, 'accepted');
  assert.ok(labels.some((label) => label.startsWith('variation')));
  assert.ok(logs.some((line) => line.includes('REFUSED [awaiting_confirmations]')));
});

const okVariation = () => ({
  status: 'ok', strategy: 'fixture', patch_file: 'patch.diff',
  patch_hash: 'abc', self_speedup: 1.2, per_case: [], rationale: 'fixture',
});

test('a harness that cannot measure aborts quickly instead of burning the budget', async () => {
  // The rig itself reports it could not measure. Retrying is pointless, so the
  // run must stop at the infra threshold rather than spend all 8 steps logging
  // "no improvement".
  const { labels } = await runSmoke('single', {
    extraArgs: { max_steps: 8, max_infra_failures: 2 },
    variation: okVariation,
    verify: () => ({
      status: 'failed', correctness: 'pass', verified_geomean: 0,
      verified_arithmetic: 0, infrastructure_status: 'infrastructure_unhealthy',
      per_case: [],
    }),
  });
  assert.equal(labels.filter((label) => label.startsWith('verify s')).length, 2);
});

test('workers returning unusable evidence get a looser budget than a dead rig', async () => {
  // A rejected report set is usually the worker's mistake (wrong session id,
  // wrong repeat count), not a broken harness, so the next worker can still
  // succeed. It must not trip the low infra threshold — but it is still bounded.
  const { labels } = await runSmoke('single', {
    extraArgs: { max_steps: 20, max_infra_failures: 2 },
    variation: okVariation,
    verify: () => ({
      status: 'failed', correctness: 'pass', verified_geomean: 0,
      verified_arithmetic: 0, infrastructure_status: 'infrastructure_unhealthy',
      reported_infrastructure_status: 'healthy',
      evidence_rejection: 'screening report missing', per_case: [],
    }),
  });
  const verifies = labels.filter((label) => label.startsWith('verify s')).length;
  assert.ok(verifies > 2, `expected more than the infra threshold, got ${verifies}`);
  assert.equal(verifies, 6);
});

for (const operator of ['single', 'team']) {
  test(`a capture that moves mid-run stops the ${operator} run at once`, async () => {
    // The capture is shared, so once it drifts every worker's evidence is void —
    // including evidence already banked. Charging that to the per-round evidence
    // budget spends six rounds and hours of GPU time to conclude "something moved".
    const { labels, logs } = await runSmoke(operator, {
      extraArgs: { max_steps: 20, max_infra_failures: 2 },
      variation: okVariation,
      verify: () => ({
        status: 'failed', correctness: 'pass', verified_geomean: 0,
        verified_arithmetic: 0, infrastructure_status: 'infrastructure_unhealthy',
        reported_infrastructure_status: 'healthy',
        evidence_rejection: 'formal report artifact identity does not match '
          + 'workspace files: capture /caps/c now hashes aaa but the report recorded bbb',
        evidence_rejection_component: 'capture',
        per_case: [],
      }),
    });
    assert.equal(labels.filter((label) => label.startsWith('verify')).length, 1,
      'the run kept dispatching workers after the capture moved');
    assert.ok(logs.some((line) => /capture changed during the run/.test(line)),
      `no capture-drift abort in ${JSON.stringify(logs.slice(-4))}`);
  });
}

test('a direction measured below the commit gate is not retired on first sight', async () => {
  // "Correct but not fast enough" is the normal outcome of most attempts.
  // Retiring on the first occurrence drains the TechLead's plan within a couple
  // of rounds and collapses every later round into one generic escape worker.
  const { prompts } = await runSmoke('team', {
    extraArgs: { max_steps: 2, max_infra_failures: 0 },
    variation: () => ({
      status: 'ok', strategy: 'fixture', patch_file: 'patch.diff',
      patch_hash: 'abc', self_speedup: 1.2, per_case: [], rationale: 'fixture',
    }),
    verify: () => ({
      status: 'ok', correctness: 'pass', verified_geomean: 1.0,
      verified_arithmetic: 1.0, infrastructure_status: 'healthy', per_case: [],
    }),
  });
  const worker = prompts.filter((entry) => entry.label.startsWith('variation'));
  assert.ok(worker.length >= 2);
  assert.equal(
    worker.every((entry) => !entry.prompt.includes('team_escape')), true);
});

test('one round cannot retire a direction just by handing it to several workers', async () => {
  // A round can aim several workers at one direction name — the planner repeats a
  // title, or more start points than directions make the pairing cycle the same
  // direction. That produces several "below the gate" reports for one name in a
  // single round. Retirement means "failed again in a LATER round", so the round
  // that first tried it must leave it alive.
  const { prompts } = await runSmoke('team', {
    extraArgs: { max_steps: 2, operator_directions: 2 },
    directions: [
      { id: 'd0', title: 'shared title', specialty: 'algorithm',
        focus_files: ['kernel.py'], expected_speedup: 1.01, prompt: 'worker a' },
      { id: 'd1', title: 'shared title', specialty: 'memory',
        focus_files: ['kernel.py'], expected_speedup: 1.01, prompt: 'worker b' },
    ],
    variation: okVariation,
    verify: () => ({
      status: 'ok', correctness: 'pass', verified_geomean: 1.0,
      verified_arithmetic: 1.0, infrastructure_status: 'healthy', per_case: [],
    }),
  });
  // Round 2's plan carries the failure memory built by round 1.
  const planned = prompts.filter((entry) => entry.label.startsWith('tech_lead:plan'));
  assert.ok(planned.length >= 2, `expected two planning rounds, got ${planned.length}`);
  const failedInRound2 = JSON.parse(planned[1].prompt.match(/"failed":\s*(\[[^\]]*\])/)[1]);
  assert.deepEqual(failedInRound2, [],
    'the direction was retired inside the round that first tried it');
});

test('resume recomputes the commit-gate base instead of trusting the Director', async () => {
  // Every field below is transcribed by the Director LLM from the same files
  // avo_lineage.py reads. A low `cumulative` would let a regression clear the
  // gate and be recorded as a new best, so the deterministic value must win.
  const { logs } = await runSmoke('single', {
    extraArgs: { max_steps: 1 },
    seedState: ({ evalDir }) => {
      const state = path.join(evalDir, 'avo_state');
      mkdirSync(state, { recursive: true });
      writeFileSync(path.join(state, 'lineage.json'), JSON.stringify({
        best_id: 'v3',
        committed: [
          { id: 'v0', git_ref: 'avo-v0', strategy: 'baseline', score: { speedup: 1.0 } },
          { id: 'v3', git_ref: 'avo-v3', strategy: 'tiling', score: { speedup: 1.42 } },
        ],
      }));
      writeFileSync(path.join(state, 'baseline.json'), JSON.stringify({
        per_case: [{ name: 'case', baseline_ms: 2, optimized_ms: 2, speedup: 1 }],
        geomean_ms: 2,
      }));
    },
    setupResult: ({ evalDir, repo }) => ({
      resume: true, eval_dir: evalDir, avo_repo: repo,
      baseline_dir: path.join(evalDir, 'baseline'), kernel_name: 'fixture',
      source_files: [],
      // The Director under-reports the standing best.
      cumulative: 1.05, best_version: 'avo-v1', commits: 1,
      baseline_per_case: [{ name: 'case', baseline_ms: 9, optimized_ms: 9, speedup: 1 }],
      baseline_geomean_ms: 9,
    }),
    variation: okVariation,
    verify: () => ({
      status: 'ok', correctness: 'pass', verified_geomean: 1.1,
      verified_arithmetic: 1.1, infrastructure_status: 'healthy', per_case: [],
    }),
  });
  const resumeLine = logs.find((line) => line.startsWith('RESUME: best='));
  assert.ok(resumeLine, `no RESUME line in ${JSON.stringify(logs.slice(0, 12))}`);
  assert.match(resumeLine, /best=avo-v3 \(1\.4200x\)/);
  assert.ok(logs.some((line) => /corrected cumulative 1\.05 -> 1\.42/.test(line)),
    'the Director/lineage disagreement was not reported');
});

test('resume setup uses the persisted original campaign deadline', async () => {
  const startedMs = Date.now() - 30_000;
  const { prompts } = await runSmoke('single', {
    extraArgs: { eval_dir: '$EVAL_DIR' },
    seedState: ({ evalDir }) => {
      const state = path.join(evalDir, 'avo_state');
      mkdirSync(state, { recursive: true });
      writeFileSync(path.join(state, 'campaign_budget.json'), JSON.stringify({
        started_ms: startedMs, budget_s: 60,
      }));
      writeFileSync(path.join(state, 'lineage.json'), JSON.stringify({
        best_id: 'v0', committed: [
          { id: 'v0', git_ref: 'avo-v0', strategy: 'baseline', score: { speedup: 1 } },
        ],
      }));
      writeFileSync(path.join(state, 'baseline.json'), JSON.stringify({
        per_case: [{ name: 'case', baseline_ms: 1, optimized_ms: 1, speedup: 1 }],
        geomean_ms: 1,
      }));
    },
    setupResult: ({ evalDir, repo }) => ({
      resume: true, eval_dir: evalDir, avo_repo: repo,
      baseline_dir: path.join(evalDir, 'baseline'), kernel_name: 'fixture',
      source_files: [], cumulative: 1, best_version: 'avo-v0', commits: 0,
      baseline_per_case: [{ name: 'case', baseline_ms: 1, optimized_ms: 1, speedup: 1 }],
      baseline_geomean_ms: 1,
    }),
  });
  const setup = prompts.find((entry) => entry.label === 'director:setup');
  assert.ok(setup);
  assert.equal(setup.deadline_ms, startedMs + 60_000);
});

test('resume rejects a changed wall-clock grant', async () => {
  await assert.rejects(() => runSmoke('single', {
    seedState: ({ evalDir }) => {
      const state = path.join(evalDir, 'avo_state');
      mkdirSync(state, { recursive: true });
      writeFileSync(path.join(state, 'campaign_budget.json'), JSON.stringify({
        started_ms: Date.now() - 1_000, budget_s: 120,
      }));
    },
    setupResult: ({ evalDir, repo }) => ({
      resume: true, eval_dir: evalDir, avo_repo: repo,
      baseline_dir: path.join(evalDir, 'baseline'), kernel_name: 'fixture',
      source_files: [], cumulative: 1, best_version: 'avo-v0', commits: 0,
      baseline_per_case: [{ name: 'case', baseline_ms: 1, optimized_ms: 1, speedup: 1 }],
      baseline_geomean_ms: 1,
    }),
  }), /budget_s changed from 120 to 60/);
});

test('expired resume without commits returns deadline_exhausted', async () => {
  const { result, labels } = await runSmoke('single', {
    seedState: ({ evalDir }) => {
      const state = path.join(evalDir, 'avo_state');
      mkdirSync(state, { recursive: true });
      writeFileSync(path.join(state, 'campaign_budget.json'), JSON.stringify({
        started_ms: Date.now() - 120_000, budget_s: 60,
      }));
      writeFileSync(path.join(state, 'lineage.json'), JSON.stringify({
        best_id: 'v0', committed: [
          { id: 'v0', git_ref: 'avo-v0', strategy: 'baseline', score: { speedup: 1 } },
        ],
      }));
      writeFileSync(path.join(state, 'baseline.json'), JSON.stringify({
        per_case: [{ name: 'case', baseline_ms: 1, optimized_ms: 1, speedup: 1 }],
        geomean_ms: 1,
      }));
    },
    setupResult: ({ evalDir, repo }) => ({
      resume: true, eval_dir: evalDir, avo_repo: repo,
      baseline_dir: path.join(evalDir, 'baseline'), kernel_name: 'fixture',
      source_files: [], cumulative: 1, best_version: 'avo-v0', commits: 0,
      baseline_per_case: [{ name: 'case', baseline_ms: 1, optimized_ms: 1, speedup: 1 }],
      baseline_geomean_ms: 1,
    }),
  });
  assert.equal(result.validation_status, 'deadline_exhausted');
  assert.equal(result.final_patch, '');
  assert.equal(labels.includes('tech_lead:report'), false);
  assert.equal(labels.includes('director:validate'), false);
});

test('post-setup agents receive the absolute campaign deadline', async () => {
  const { prompts } = await runSmoke('single');
  const benchmark = prompts.find((entry) => entry.label === 'benchmark_engineer');
  assert.ok(Number.isFinite(benchmark.deadline_ms));
  assert.ok(benchmark.deadline_ms > Date.now());
});

test('resume aborts when deterministic lineage state is unavailable', async () => {
  await assert.rejects(() => runSmoke('single', {
    seedState: ({ evalDir }) => {
      const state = path.join(evalDir, 'avo_state');
      mkdirSync(state, { recursive: true });
    },
    setupResult: ({ evalDir, repo }) => ({
      resume: true, eval_dir: evalDir, avo_repo: repo,
      baseline_dir: path.join(evalDir, 'baseline'), kernel_name: 'fixture',
      source_files: [], cumulative: 1.2, best_version: 'avo-v2', commits: 2,
      baseline_per_case: [{ name: 'case', baseline_ms: 1, optimized_ms: 1, speedup: 1 }],
      baseline_geomean_ms: 1,
    }),
  }), /Resume failed(?:: campaign wall-clock anchor is unavailable| closed)/);
});

// An unreachable agent backend is not a broken rig. Charging it to the rig budget
// ended a 19.5h run: one API blip returned four null workers, which read as "every
// worker hit a broken harness" and tripped the deliberately-low infra threshold.
test('a dead agent backend is not charged to the rig budget', async () => {
  const { logs } = await runSmoke('team', {
    extraArgs: { max_steps: 2, max_infra_failures: 2, max_agent_outages: 5 },
    agentNull: (label) => label.startsWith('variation'),
  });
  assert.ok(logs.some((line) => line.includes('AGENT OUTAGE')));
  assert.equal(logs.some((line) => line.includes('INFRA FAILURE')), false);
  assert.equal(logs.some((line) => line.includes('persistent infra failure')), false);
});

test('a dead agent backend still aborts once its own budget is spent', async () => {
  const { logs } = await runSmoke('team', {
    extraArgs: { max_steps: 6, max_agent_outages: 2 },
    agentNull: (label) => label.startsWith('variation'),
  });
  assert.ok(logs.some((line) => line.includes('AGENT OUTAGE (2/2)')));
  assert.ok(logs.some((line) => line.includes('agent backend stayed unreachable')));
});

test('a team verifier outage is charged to the agent budget, not the rig', async () => {
  const { logs } = await runSmoke('team', {
    extraArgs: { max_steps: 4, max_agent_outages: 2 },
    variation: okVariation,
    agentNull: (label) => label.startsWith('verify variation_'),
  });
  assert.ok(logs.some((line) => line.includes('AGENT OUTAGE (2/2)')));
  assert.ok(logs.some((line) => line.includes('agent backend stayed unreachable')));
  assert.equal(logs.some((line) => line.includes('INFRA FAILURE')), false);
});

test('ESCALATE applies the same capture-drift abort as a normal team round', async () => {
  const { labels, logs } = await runSmoke('single', {
    extraArgs: {
      max_steps: 8,
      stall_no_improve: 1,
      supervisor_cycles_to_escalate: 1,
      escalate_workers: 1,
    },
    variation: (label) => label.startsWith('escalate_')
      ? okVariation()
      : {
        status: 'no_change', strategy: 'fixture', patch_file: '',
        patch_hash: '', self_speedup: 1, per_case: [], rationale: 'force supervisor',
      },
    verify: (label) => label.startsWith('verify escalate_') ? ({
      status: 'failed', correctness: 'pass', verified_geomean: 0,
      verified_arithmetic: 0, infrastructure_status: 'infrastructure_unhealthy',
      reported_infrastructure_status: 'healthy',
      evidence_rejection: 'formal report artifact identity does not match '
        + 'workspace files: capture changed during ESCALATE',
      evidence_rejection_component: 'capture',
      per_case: [],
    }) : null,
  });
  assert.equal(
    labels.filter((label) => label.startsWith('verify escalate_')).length, 1);
  assert.ok(logs.some((line) => /capture changed during the run/.test(line)),
    `no ESCALATE capture-drift abort in ${JSON.stringify(logs.slice(-6))}`);
  assert.equal(
    labels.filter((label) => label.startsWith('variation s')).length, 1,
    'the run continued after ESCALATE detected shared capture drift');
});

test('ASM ESCALATE preserves plateau rebuild quota', async () => {
  const sha256 = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');
  const skillHash = sha256(path.resolve(WORKFLOW_DIR, 'asm_layer/SKILL.md'));
  const addendumHash = sha256(
    path.resolve(WORKFLOW_DIR, 'asm_layer/roles/asm_engineer_addendum.md'));
  const { prompts } = await runSmoke('team', {
    extraArgs: {
      target_language: 'asm', operator_directions: 4, start_k: 4,
      max_steps: 1, stall_no_improve: 1,
      supervisor_cycles_to_escalate: 1, escalate_workers: 4,
    },
    seedState: ({ repo }) => writeFileSync(path.join(repo, 'meta.json'), JSON.stringify({
      branch_safety: {
        mode: 'no_numeric_branches',
        numeric_branches_remaining: 0,
        baseline_roundtrip: { ok: true },
      },
    })),
    variation: () => ({
      status: 'no_change', strategy: 'fixture', patch_file: '', patch_hash: '',
      self_speedup: 1, per_case: [], rationale: 'force escalation',
      build_route: 'patch', build_route_requested: 'patch',
      build_route_reason: 'fixture', build_impact: 'resource_neutral',
      resource_model: {}, resource_delta: {}, failure_gate: '',
      language_skill_sha256: skillHash, language_addendum_sha256: addendumHash,
    }),
  });
  const escalated = prompts.filter(p => p.label.startsWith('escalate_'));
  assert.equal(escalated.length, 4);
  const rebuilds = escalated.filter(
    p => /"route_intent":"rebuild"/.test(p.prompt));
  assert.ok(rebuilds.length >= 2, JSON.stringify(escalated.map(
    p => p.prompt.match(/"route_intent":"[^"]+"/)?.[0] || 'missing')));
});

test('ESCALATE verifier outages consume the agent budget, not the rig budget', async () => {
  const { logs } = await runSmoke('single', {
    extraArgs: {
      max_steps: 8,
      stall_no_improve: 1,
      supervisor_cycles_to_escalate: 1,
      escalate_workers: 1,
      max_agent_outages: 1,
    },
    variation: (label) => label.startsWith('escalate_')
      ? okVariation()
      : {
        status: 'no_change', strategy: 'fixture', patch_file: '',
        patch_hash: '', self_speedup: 1, per_case: [], rationale: 'force supervisor',
      },
    agentNull: (label) => label.startsWith('verify escalate_'),
  });
  assert.ok(logs.some((line) => line.includes('AGENT OUTAGE (1/1)')));
  assert.ok(logs.some((line) => line.includes('agent backend stayed unreachable')));
  assert.equal(logs.some((line) => line.includes('INFRA FAILURE')), false);
});

// Seed a real two-tag lineage so avo-v0..avo-v1 is a genuine git diff.
const seedGitLineage = ({ evalDir, repo }) => {
  const git = (...a) => execFileSync('git', ['-C', repo, ...a], { encoding: 'utf8' });
  execFileSync('git', ['init', '-q', repo]);
  git('config', 'user.email', 'avo@test');
  git('config', 'user.name', 'avo');
  writeFileSync(path.join(repo, 'kernel.s'), 'v_mov_b32 v0, 0\n');
  git('add', '-A'); git('commit', '-qm', 'baseline'); git('tag', 'avo-v0');
  writeFileSync(path.join(repo, 'kernel.s'), 'v_mov_b32 v0, 0 nt\n');
  git('add', '-A'); git('commit', '-qm', 'avo-v1'); git('tag', 'avo-v1');
  const state = path.join(evalDir, 'avo_state');
  mkdirSync(state, { recursive: true });
  writeFileSync(path.join(state, 'lineage.json'), JSON.stringify({
    best_id: 'v1',
    committed: [
      { id: 'v0', git_ref: 'avo-v0', strategy: 'baseline', score: { speedup: 1.0 } },
      { id: 'v1', git_ref: 'avo-v1', strategy: 'nt', score: { speedup: 1.3122 } },
    ],
  }));
  writeFileSync(path.join(state, 'baseline.json'), JSON.stringify({
    per_case: [{ name: 'case', baseline_ms: 2, optimized_ms: 2, speedup: 1 }],
    geomean_ms: 2,
  }));
};
const resumeAtV1 = ({ evalDir, repo }) => ({
  resume: true, eval_dir: evalDir, avo_repo: repo,
  baseline_dir: path.join(evalDir, 'baseline'), kernel_name: 'fixture',
  source_files: [], cumulative: 1.3122, best_version: 'avo-v1', commits: 1,
  baseline_per_case: [{ name: 'case', baseline_ms: 2, optimized_ms: 2, speedup: 1 }],
  baseline_geomean_ms: 2,
});

// The cumulative patch is a diff between two lineage tags, so an unreachable
// reporter must not discard a run whose best is already committed and tagged.
test('zero-commit run survives an unreachable reporter with an empty patch', async () => {
  const { result } = await runSmoke('single', {
    agentNull: (label) => label === 'tech_lead:report',
    variation: () => ({
      status: 'no_change', strategy: 'fixture', patch_file: '',
      patch_hash: '', self_speedup: 1, per_case: [], rationale: 'flat',
    }),
  });
  assert.equal(result.num_commits, 0);
  assert.ok(result.final_patch.endsWith('/final_patch.diff'));
});

test('an unreachable reporter falls back to the deterministic lineage diff', async () => {
  const { result, logs } = await runSmoke('single', {
    extraArgs: { max_steps: 1 },
    seedState: seedGitLineage, setupResult: resumeAtV1,
    agentNull: (label) => label === 'tech_lead:report',
  });
  // The line is only logged after a non-empty avo-v0..avo-v1 diff was written, so it
  // also proves the synthesis ran (runSmoke removes the tmp tree before returning).
  const synthesized = logs.find((line) => line.includes('synthesized avo-v0..avo-v1'));
  assert.ok(synthesized, `no synthesis line in ${JSON.stringify(logs.slice(-8))}`);
  assert.ok(result.final_patch.endsWith('final_patch.diff'));
  assert.match(synthesized, /deterministically at .*final_patch\.diff/);
});

test('an unreachable Director reports the committed lineage as unvalidated', async () => {
  // Non-formal mode has no on-disk paired report to ingest. Formal mode instead
  // attempts ingestFormalDirectorReport before UNVALIDATED (see IR smoking gun
  // where realcap_paired_result.json landed accepted ~242ms before null JSON).
  const { result, logs } = await runSmoke('single', {
    extraArgs: { max_steps: 1 },
    seedState: seedGitLineage, setupResult: resumeAtV1,
    agentNull: (label) => label === 'director:validate',
  });
  assert.equal(result.validation_status, 'validation_unavailable');
  assert.equal(result.final_geomean, 0);
  // The durable facts of the run must survive the outage.
  assert.equal(result.best_version, 'avo-v1');
  assert.equal(result.num_commits, 1);
  assert.ok(result.final_patch);
  assert.ok(logs.some((line) => line.includes('UNVALIDATED')));
});

test('a formal report failing its contract is not reported as an infrastructure fault', async () => {
  let persisted = null;
  const { result, logs } = await runSmoke('single', {
    extraArgs: { max_steps: 1, benchmark_protocol: 'paired-abba' },
    seedState: seedGitLineage, setupResult: resumeAtV1,
    directorValidate: ({ evalDir }) => {
      const workspace = path.join(evalDir, 'validation_workspace');
      mkdirSync(workspace, { recursive: true });
      const report = path.join(workspace, 'paired_result.json');
      writeFileSync(report, JSON.stringify({ schema: 'director_source_paired_v1' }));
      return { kernel_name: 'fixture', director_verified_speedup_geomean: 1.31,
        director_verified_speedup_arithmetic: 1.31, reported_speedup_geomean: 1.3122,
        validation_status: 'accepted', formal_status: 'accepted', correctness: 'pass',
        infrastructure_status: 'healthy', protocol: 'paired_abba', screening_only: false,
        benchmark_report: report, applied_to_original: 'false' };
    },
    onLabel: (label, { evalDir }) => {
      if (label === 'director:cleanup') {
        persisted = JSON.parse(readFileSync(
          path.join(evalDir, 'director_validation.json'), 'utf8'));
      }
    },
  });
  assert.ok(logs.some((line) => line.startsWith('Validate: authoritative formal report rejected')));
  assert.equal(result.validation_status, 'revalidation_required');
  assert.equal(result.revalidation_required, true);
  assert.equal(result.final_geomean, 0);
  assert.equal(result.measured_geomean, null, 'a rejected report carries no trusted measurement');
  assert.equal(persisted.validation_status, 'revalidation_required');
  assert.equal(persisted.formal_status, 'formal_evidence_rejected');
  assert.equal(persisted.infrastructure_status, 'healthy');
  assert.ok(persisted.formal_rejection_reason.length > 0);
  assert.equal(persisted.applied_to_original, 'false');
});

// A GEAK task whose runner reads `SCALE = <x>` / `CORRECT = False` from the
// installed source; the original fixture kernel ("original\n") times as 1.0.
function sourceFormalTask(lockBody = '#!/bin/bash\nGPU="$1"; shift\nexec "$@"\n') {
  const root = mkdtempSync(path.join(tmpdir(), 'avo-source-task-'));
  const task = path.join(root, 'task');
  mkdirSync(path.join(task, 'scripts'), { recursive: true });
  mkdirSync(path.join(task, 'source'));
  writeFileSync(path.join(task, 'config.yaml'), [
    'source_file_path:', '- source/kern.py',
    'correctness_command:', '- python3 scripts/task_runner.py correctness',
    'performance_command:', '- python3 scripts/task_runner.py performance', '',
  ].join('\n'));
  writeFileSync(path.join(task, 'source', 'kern.py'), 'original\n');
  writeFileSync(path.join(task, 'scripts', 'task_runner.py'), [
    'import json, pathlib, re, sys',
    'root = pathlib.Path(__file__).resolve().parents[1]',
    'text = (root / "source" / "kern.py").read_text()',
    'm = re.search(r"SCALE = ([0-9.]+)", text)',
    'scale = float(m.group(1)) if m else 1.0',
    'build = root / "build"; build.mkdir(exist_ok=True)',
    'if sys.argv[1] == "correctness":',
    '    ok = "CORRECT = False" not in text',
    '    json.dump({"status": "ok" if ok else "fail", "error": None if ok else "mismatch"},',
    '              open(build / "correctness_report.json", "w"))',
    '    sys.exit(0 if ok else 1)',
    'json.dump({"test_cases": [{"test_case_id": "case", "execution_time_ms": 2.0 * scale}]},',
    '          open(build / "performance_report.json", "w"))', '',
  ].join('\n'));
  const lock = path.join(root, 'lock.sh');
  writeFileSync(lock, lockBody);
  return { root, task, lock };
}

async function runSourceFormalFinal(candidate, lockBody, forge = null,
  forgedName = 'paired_result.json') {
  const fixture = sourceFormalTask(lockBody);
  const previousLock = process.env.GEAK_SOURCE_GPU_LOCK;
  process.env.GEAK_SOURCE_GPU_LOCK = fixture.lock;
  let persisted = null;
  let forged = '';
  try {
    const run = await runSmoke('single', {
      extraArgs: {
        max_steps: 1, benchmark_protocol: 'paired-abba',
        source_task_dir: fixture.task, entrypoint_relative: 'kernel.py',
      },
      seedState: seedGitLineage, setupResult: resumeAtV1,
      directorValidate: ({ evalDir, prompt }) => {
        const workspace = path.join(evalDir, 'validation_workspace');
        mkdirSync(workspace, { recursive: true });
        writeFileSync(path.join(workspace, 'kernel.py'), candidate);
        // A Director that ignores the contract and forges an accepted report.
        forged = path.join(workspace, forgedName);
        writeFileSync(forged, JSON.stringify(forge ? forge(prompt, workspace, fixture) : {
          schema: 'director_source_paired_v1', formal_status: 'accepted',
          primary_geomean: 9.9 }));
        return { kernel_name: 'fixture', validation_status: 'pending_formal',
          formal_status: 'pending', infrastructure_status: 'pending',
          correctness: 'pending', screening_only: false,
          benchmark_report: forge ? forged : path.join(workspace, 'elsewhere.json'),
          applied_to_original: 'false' };
      },
      onLabel: (label, { evalDir }) => {
        if (label === 'director:cleanup') {
          persisted = JSON.parse(readFileSync(
            path.join(evalDir, 'director_validation.json'), 'utf8'));
        }
      },
    });
    return { ...run, persisted };
  } finally {
    if (previousLock == null) delete process.env.GEAK_SOURCE_GPU_LOCK;
    else process.env.GEAK_SOURCE_GPU_LOCK = previousLock;
    rmSync(fixture.root, { recursive: true, force: true });
  }
}

test('Source final validation is measured by the orchestrator, not the Director', async () => {
  const { result, logs, prompts, persisted } = await runSourceFormalFinal(
    `SCALE = ${1 / 1.3122}\n`);
  const validate = prompts.find((entry) => entry.label === 'director:validate');
  assert.match(validate.prompt, /- FORMAL_RUNNER: orchestrator/);
  assert.deepEqual(validate.env, { GEAK_FORMAL_RETEST_FORBIDDEN: '1' });
  assert.ok(logs.some((line) => line.startsWith(
    'Evidence policy: Source formal is orchestrator-run against GEAK task')), logs.join('\n'));
  assert.ok(logs.some((line) => line.startsWith('Formal JS control: running source retest')));
  assert.equal(result.validation_status, 'accepted', logs.slice(-10).join('\n'));
  assert.ok(Math.abs(result.measured_geomean - 1.3122) < 1e-6, String(result.measured_geomean));
  assert.equal(persisted.formal_status, 'accepted');
  assert.ok(persisted.benchmark_report.includes('final_validation'));
});

const forgeMarkedReport = (prompt, workspace) => ({
  schema: 'director_source_paired_v1', producer: 'avo_source_paired_formal_v1',
  formal_session_id: promptField(prompt, 'FORMAL_SESSION_ID'),
  formal_status: 'accepted', validation_status: 'accepted',
  infrastructure_status: 'healthy', correctness: 'pass', primary_geomean: 9.9,
  per_case: [{ name: 'case', baseline_ms: 2, optimized_ms: 0.2, speedup: 9.9 }],
  candidate_path: path.join(workspace, 'kernel.py'),
});

test('Source formal reruns over a Director report that copies the runner markers', async () => {
  const { result, persisted, logs } = await runSourceFormalFinal(
    'SCALE = 1.0\n', undefined, forgeMarkedReport);
  assert.ok(logs.some((line) => line.startsWith('Formal JS control: running source retest')),
    logs.join('\n'));
  assert.notEqual(result.validation_status, 'accepted', logs.slice(-10).join('\n'));
  assert.equal(persisted.formal_status, 'no_significant_gain');
  assert.ok(!(result.measured_geomean > 1.5), String(result.measured_geomean));
});

// A Director that runs the real runner itself, then inflates the verdict: every
// identity field is genuine, only the numbers and status are edited.
const forgeFromRealRun = (prompt, workspace, fixture) => {
  const session = promptField(prompt, 'FORMAL_SESSION_ID');
  const baseline = path.join(path.dirname(path.dirname(workspace)), 'kernel', 'kernel.py');
  const run = spawnSync('python3', [
    path.join(WORKFLOW_DIR, 'scripts', 'source_paired_formal.py'),
    '--workspace', workspace, '--session-id', session, '--gpu-candidates', '0',
    '--task-dir', fixture.task, '--baseline-file', baseline, '--entrypoint', 'kernel.py',
  ], { encoding: 'utf8', env: { ...process.env, GEAK_SOURCE_GPU_LOCK: fixture.lock } });
  assert.equal(run.status, 0, run.stderr);
  const real = path.join(workspace, 'paired_result.json');
  const report = JSON.parse(readFileSync(real, 'utf8'));
  rmSync(real);
  assert.equal(report.formal_status, 'no_significant_gain');
  const inflate = (value) => (typeof value === 'number' ? value * 9 : value);
  report.formal_status = report.validation_status = 'accepted';
  report.primary_geomean = inflate(report.primary_geomean);
  report.per_case = report.per_case.map((c) => ({ ...c, speedup: inflate(c.speedup) }));
  for (const key of ['estimate', 'ci_low', 'ci_high']) {
    report.stats.geomean[key] = inflate(report.stats.geomean[key]);
  }
  report.pairs = report.pairs.map((p) => ({ ...p, ratio: { geomean: inflate(p.ratio.geomean) } }));
  report.positive_block_fraction = 1;
  return report;
};

test('Source formal ignores an inflated sidecar report built from a real run', async () => {
  const { result, persisted, logs } = await runSourceFormalFinal(
    'SCALE = 1.0\n', undefined, forgeFromRealRun, 'my_paired_result.json');
  assert.ok(logs.some((line) => line.startsWith('Formal JS control: running source retest')));
  assert.notEqual(result.validation_status, 'accepted', logs.slice(-10).join('\n'));
  assert.equal(persisted.formal_status, 'no_significant_gain');
  assert.ok(!persisted.benchmark_report.includes('my_paired_result'), persisted.benchmark_report);
  assert.ok(!(result.measured_geomean > 1.5), String(result.measured_geomean));
});

test('Source formal correctness failure comes from the orchestrator run', async () => {
  const { result, persisted, logs } = await runSourceFormalFinal('SCALE = 0.5\nCORRECT = False\n');
  assert.notEqual(result.validation_status, 'accepted', logs.slice(-10).join('\n'));
  assert.equal(persisted.correctness, 'fail');
  assert.equal(persisted.formal_status, 'correctness_failed');
  assert.match(persisted.benchmark_report, /formal_intake/);
  assert.equal(result.final_geomean, 0);
  assert.ok(!logs.some((line) => line.startsWith('Validate: authoritative formal report rejected')));
});

test('Source formal infrastructure failure never falls back to the Director report', async () => {
  const { result, persisted, logs } = await runSourceFormalFinal(
    `SCALE = ${1 / 1.3122}\n`, '#!/bin/bash\necho "lock busy" >&2\nexit 1\n');
  assert.notEqual(result.validation_status, 'accepted', logs.slice(-10).join('\n'));
  assert.equal(persisted.infrastructure_status, 'infrastructure_unhealthy');
  assert.equal(persisted.formal_status, 'infrastructure_unhealthy');
  assert.match(persisted.notes, /lock busy/);
  assert.equal(result.final_geomean, 0);
});

test('Source precommit is measured by the orchestrator in the labelled workspace', async () => {
  const fixture = sourceFormalTask();
  const previousLock = process.env.GEAK_SOURCE_GPU_LOCK;
  process.env.GEAK_SOURCE_GPU_LOCK = fixture.lock;
  const seen = {};
  const sharedEnv = path.join(fixture.task, 'campaign_env.sh');
  writeFileSync(sharedEnv, 'export FIXTURE_ENV=1\n');
  try {
    const { logs, prompts } = await runSmoke('single', {
      extraArgs: {
        max_steps: 1, benchmark_protocol: 'paired-abba',
        source_task_dir: fixture.task, entrypoint_relative: 'kernel.py',
        kernel_env_script: sharedEnv,
      },
      variation: okVariation,
      onLabel: (label, { evalDir }) => {
        if (label !== 'benchmark_engineer') return;
        writeFileSync(path.join(evalDir, 'COMMANDMENT.md'),
          `TASK_DIR=${fixture.task}\ncp cand.py ${fixture.task}/source/kern.py\n`);
      },
      verify: () => ({
        status: 'ok', correctness: 'pass', infrastructure_status: 'healthy',
        verified_geomean: 1.25, verified_arithmetic: 1.25,
        per_case: [{ name: 'case', baseline_ms: 2, optimized_ms: 1.6, speedup: 1.25 }],
      }),
      precommit: (_label, prompt, { evalDir }) => {
        seen.evalDir = evalDir;
        seen.commandment = readFileSync(path.join(evalDir, 'COMMANDMENT.md'), 'utf8');
        seen.agentTaskRunner = existsSync(
          path.join(evalDir, 'geak_task', 'scripts', 'task_runner.py'));
        seen.label = promptField(prompt, 'VALIDATION_LABEL');
        seen.runner = promptField(prompt, 'FORMAL_RUNNER');
        const workspace = path.join(evalDir, `validation_workspace_${seen.label}`);
        mkdirSync(workspace, { recursive: true });
        writeFileSync(path.join(workspace, 'kernel.py'), 'SCALE = 0.8\n');
        return { validation_status: 'pending_formal', formal_status: 'pending',
          infrastructure_status: 'pending', correctness: 'pending', screening_only: false };
      },
    });
    assert.equal(seen.label, 'precommit_v1');
    assert.equal(seen.runner, 'orchestrator');
    const precommit = prompts.find((entry) => entry.label === 'director:precommit avo-v1');
    assert.deepEqual(precommit.env, { GEAK_FORMAL_RETEST_FORBIDDEN: '1' });
    assert.ok(logs.some((line) => line.startsWith(
      'Formal JS control: running source retest for session precommit_v1_')), logs.join('\n'));
    assert.ok(!logs.some((line) => line.startsWith('PRECOMMIT DIRECTOR')),
      logs.filter((line) => line.startsWith('PRECOMMIT')).join('\n'));
    assert.ok(logs.some((line) => line.includes('director_precommit_evidence/precommit_v1/intake/')));
    assert.ok(logs.some((line) => line.startsWith('commit avo-v1 ')),
      `an accepted precommit hands avo-v1 to the commit: ${logs.slice(-12).join('\n')}`);
    const agentTask = path.join(seen.evalDir, 'geak_task');
    const benchmark = prompts.find((entry) => entry.label === 'benchmark_engineer');
    assert.equal(promptField(benchmark.prompt, 'GEAK_TASK_DIR'), agentTask);
    assert.equal(promptField(benchmark.prompt, 'SHARED_TASK_DIR_READ_ONLY'), fixture.task);
    assert.match(benchmark.prompt, /Never write into SHARED_TASK_DIR_READ_ONLY/);
    for (const entry of prompts.filter((item) => /KERNEL_ENV_SCRIPT:/.test(item.prompt))) {
      assert.equal(promptField(entry.prompt, 'KERNEL_ENV_SCRIPT'),
        path.join(agentTask, 'campaign_env.sh'), entry.label);
    }
    assert.ok(seen.agentTaskRunner);
    assert.equal(readFileSync(path.join(fixture.task, 'source', 'kern.py'), 'utf8'), 'original\n');
    assert.ok(logs.some((line) => line.startsWith('Task isolation: agents measure in the private')));
    assert.ok(seen.commandment.startsWith(
      `TASK_DIR=${agentTask}\ncp cand.py ${agentTask}/source/kern.py\n`), seen.commandment);
    assert.ok(!seen.commandment.includes(fixture.task), seen.commandment);
    assert.ok(logs.some((line) => line.startsWith(
      'Task isolation: rebound 2 shared task path(s) in the COMMANDMENT')), logs.join('\n'));
  } finally {
    if (previousLock == null) delete process.env.GEAK_SOURCE_GPU_LOCK;
    else process.env.GEAK_SOURCE_GPU_LOCK = previousLock;
    rmSync(fixture.root, { recursive: true, force: true });
  }
});

test('step teardown reports only worktrees the orchestrator did not provision as leaks', async () => {
  let created = [];
  const { logs, result } = await runSmoke('team', {
    pruneWorktrees: (opts, provisioned) => {
      created = provisioned;
      opts.removedPaths.push(...provisioned, '/tmp/role-scratch-worktree');
      return provisioned.length + 1;
    },
  });
  assert.ok(created.length > 0, 'the team round provisions worker workspaces');
  const teardown = logs.filter((line) => line.includes('(deterministic teardown)'));
  assert.deepEqual(teardown, [`Step 1: removed ${created.length} orchestrator workspace(s); `
    + 'reclaimed 1 leaked worktree(s): /tmp/role-scratch-worktree (deterministic teardown).']);
  assert.equal(result.measured_geomean, null, 'non-formal validation has no formal measurement');
});

const sha256File = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');
const promptField = (prompt, key) => prompt.match(new RegExp(`^- ${key}: (.+)$`, 'm'))?.[1]?.trim();
const seedAsmBranchPolicy = ({ repo }) => writeFileSync(path.join(repo, 'meta.json'), JSON.stringify({
  branch_safety: {
    mode: 'no_numeric_branches', numeric_branches_remaining: 0,
    baseline_roundtrip: { ok: true },
  },
}));

function writeAsmArtifacts(directory) {
  const capture = path.join(directory, 'capture');
  mkdirSync(capture, { recursive: true });
  writeFileSync(path.join(capture, 'dispatch.bin'), 'captured dispatch\n');
  const baseline = path.join(directory, 'baseline.hsaco');
  const candidate = path.join(directory, 'candidate.hsaco');
  writeFileSync(baseline, 'parent code object\n');
  writeFileSync(candidate, 'candidate code object\n');
  return {
    baseline_path: baseline, candidate_path: candidate, capture_path: capture,
    baseline_sha256: sha256File(baseline), candidate_sha256: sha256File(candidate),
    capture_identity_sha256: captureIdentity(capture),
  };
}

function asmWorker(_label, prompt) {
  const patch = path.join(promptField(prompt, 'WORKSPACE'), 'candidate.diff');
  writeFileSync(patch,
    '--- a/kernel.s\n+++ b/kernel.s\n@@ -1 +1 @@\n-v_mov_b32 v0, 0\n+v_mov_b32 v0, 1\n');
  return {
    status: 'ok', strategy: 'asm fixture', patch_file: patch, patch_hash: 'abc',
    self_speedup: 1.01, per_case: [], rationale: 'fixture',
    build_route: 'patch', build_route_requested: 'auto', build_route_reason: 'fixture',
    build_impact: 'resource_neutral', resource_model: {}, resource_delta: {}, failure_gate: '',
    language_skill_sha256: sha256File(path.resolve(WORKFLOW_DIR, 'asm_layer/SKILL.md')),
    language_addendum_sha256: sha256File(
      path.resolve(WORKFLOW_DIR, 'asm_layer/roles/asm_engineer_addendum.md')),
  };
}

// Generated-persistent screening reports that pass the orchestrator's on-disk
// identity checks, so the nomination gate sees exactly `speedup`.
const asmScreening = (speedup) => (_label, prompt) => {
  const workspace = promptField(prompt, 'WORKSPACE');
  const session = promptField(prompt, 'ASM_SCREENING_SESSION_ID');
  const repeats = Number(promptField(prompt, 'VERIFY_REPEATS'));
  const artifact = writeAsmArtifacts(path.join(workspace, 'screening'));
  const reports = Array.from({ length: repeats }, (_, index) => {
    const report = path.join(workspace, `.avo_screening_${session}_r${index + 1}.json`);
    writeFileSync(report, JSON.stringify({
      schema_version: 1, session_id: `${session}_r${index + 1}`,
      protocol: 'generated_persistent_reciprocal_role_swap', screening_only: true,
      status: 'measured', measurement_contract: { performance_backend: 'generated-persistent' },
      statistics: { contaminated: false, speedup_estimate: speedup,
        baseline_us_median: 100, candidate_us_median: 100 / speedup },
      blocks: [{ speedup }, { speedup }], artifact,
      device: { physical_gpu_uuid: 'GPU-fixture', physical_gpu_bdf: '0000:01:00.0' },
    }));
    return report;
  });
  return { status: 'ok', correctness: 'pass', infrastructure_status: 'healthy',
    benchmark_reports: reports, per_case: [] };
};

// Orchestrator-owned paired-ABBA report in the canonical precommit workspace,
// bound to the session the workflow handed the Director.
const asmPrecommit = (speedup, ci95) => (_label, prompt, { evalDir }) => {
  const workspace = path.join(evalDir, `validation_workspace_${promptField(prompt, 'VALIDATION_LABEL')}`);
  mkdirSync(workspace, { recursive: true });
  const artifact = writeAsmArtifacts(workspace);
  writeFileSync(path.join(workspace, 'realcap_paired_result.json'), JSON.stringify({
    schema_version: 2, session_id: promptField(prompt, 'FORMAL_SESSION_ID'),
    protocol: 'paired_abba', status: 'accepted', transient_failures: 0,
    correctness: {
      status: 'pass', backend: 'generated-persistent',
      method: 'private_capture_view_baseline_candidate',
      regions_identical: 1, regions_equivalent: 1, regions_total: 1,
      capture_identity_sha256: artifact.capture_identity_sha256,
      reference_output_sha256: 'd'.repeat(64), candidate_output_sha256: 'd'.repeat(64),
      validation_policy_sha256: '',
    },
    health: { status: 'healthy' },
    artifact,
    device: { physical_gpu_uuid: 'GPU-fixture', physical_gpu_bdf: '0000:01:00.0' },
    measurement_contract: {
      health_scope: 'per block', timing_scope: 'hip_event_launch_to_complete',
      backend_protocol: 'hip_abi_persistent_reciprocal_role_swap',
      performance_backend: 'generated-persistent', correctness_backend: 'generated-persistent',
      correctness_method: 'private_capture_view_baseline_candidate',
    },
    blocks: Array.from({ length: 5 }, () => ({})),
    aa_blocks: Array.from({ length: 3 }, () => ({})),
    block_health: [
      ...Array.from({ length: 3 }, (_, index) => ({ phase: 'aa_slot_calibration', index,
        before: { formal_checks: {} }, after: { formal_checks: {} } })),
      ...Array.from({ length: 5 }, (_, index) => ({ phase: 'ab_reciprocal', index,
        before: { formal_checks: {} }, after: { formal_checks: {} } })),
    ],
    statistics: {
      speedup_estimate: speedup, speedup_ci95: ci95, speedup_cv: 0.0003000488791827817,
      positive_block_fraction: 1, calibrated_margin: 2.2138956990011762e-05,
      baseline_us_median: 100, candidate_us_median: 100 / speedup,
      aa_calibration_passed: true, bimodal: false,
    },
  }));
  return { validation_status: 'accepted', correctness: 'pass' };
};

const seedAsmGitBaseline = ({ repo }) => {
  const git = (...a) => execFileSync('git', ['-C', repo, ...a], { encoding: 'utf8' });
  execFileSync('git', ['init', '-q', repo]);
  git('config', 'user.email', 'avo@test');
  git('config', 'user.name', 'avo');
  writeFileSync(path.join(repo, 'kernel.s'), 'v_mov_b32 v0, 0\n');
  git('add', '-A'); git('commit', '-qm', 'baseline'); git('tag', 'avo-v0');
  seedAsmBranchPolicy({ repo });
};

function runAsmCandidate(screened, precommit = null) {
  return runSmoke('single', {
    extraArgs: { target_language: 'asm', max_steps: 1 },
    seedState: seedAsmGitBaseline,
    variation: asmWorker,
    verify: asmScreening(screened),
    precommit,
  });
}

test('ASM nomination skips a screening win that cannot reach the final gate', async () => {
  const { result, labels, logs } = await runAsmCandidate(1.0008620474235335);
  assert.ok(logs.includes('Nomination skipped: screened 1.0009x on avo-v0 projects to '
    + '1.0009x, below the final-gate floor 1.0010x'), JSON.stringify(logs.slice(-6)));
  assert.equal(labels.some((label) => label.startsWith('director:precommit')), false);
  assert.equal(result.num_commits, 0);
});

test('ASM nomination still sends a near-floor screening win to formal precommit', async () => {
  let precommitted = 0;
  const { logs } = await runAsmCandidate(1.0012, () => {
    precommitted++;
    return null;
  });
  assert.ok(precommitted >= 1, 'the candidate reached the formal Director gate');
  assert.ok(!logs.some((line) => line.startsWith('Nomination skipped')));
});

test('ASM precommit rejects a formal step whose lineage misses the final gate', async () => {
  const { result, labels, logs } = await runAsmCandidate(
    1.003, asmPrecommit(1.0015, [1.001, 1.002]));
  assert.ok(labels.includes('director:precommit avo-v1'));
  const rejected = logs.find((line) => line.startsWith('PRECOMMIT DIRECTOR REJECTED avo-v1'));
  assert.ok(rejected, JSON.stringify(logs.slice(-8)));
  assert.match(rejected, /director=1\.0015x .*status=accepted/);
  assert.match(rejected, /\(projected lineage 1\.0015x cannot clear the final gate\)$/);
  assert.equal(result.num_commits, 0);
});

test('ASM precommit admits a formal step that also clears the final gate', async () => {
  const { labels, logs } = await runAsmCandidate(
    1.003, asmPrecommit(1.004, [1.003, 1.005]));
  assert.ok(labels.includes('director:precommit avo-v1'));
  assert.ok(!logs.some((line) => line.startsWith('PRECOMMIT DIRECTOR')),
    JSON.stringify(logs.filter((line) => line.startsWith('PRECOMMIT'))));
  assert.ok(labels.some((label) => label.startsWith('lineage_engineer')),
    `precommit hands the candidate to the lineage commit: ${JSON.stringify(labels)}`);
});

test('ASM team nomination projects each worker onto its own start point', async () => {
  const { result, labels, logs } = await runSmoke('team', {
    extraArgs: { target_language: 'asm', max_steps: 1, operator_directions: 1 },
    directions: [{ id: 'p0', title: 'patch probe', specialty: 'compute',
      focus_files: ['kernel.s'], expected_speedup: 1.01, prompt: 'patch probe',
      route_intent: 'patch' }],
    seedState: seedAsmGitBaseline,
    variation: asmWorker,
    verify: asmScreening(1.0008620474235335),
  });
  assert.ok(logs.includes('Nomination skipped: screened 1.0009x on avo-v0 projects to '
    + '1.0009x, below the final-gate floor 1.0010x'), JSON.stringify(logs.slice(-8)));
  assert.equal(labels.some((label) => label.startsWith('director:precommit')), false);
  assert.equal(result.num_commits, 0);
});

test('ASM team nomination keeps a micro step on a lineage already past the floor', async () => {
  let precommitted = 0;
  const { logs } = await runSmoke('team', {
    extraArgs: { target_language: 'asm', max_steps: 1, operator_directions: 1 },
    directions: [{ id: 'p0', title: 'patch probe', specialty: 'compute',
      focus_files: ['kernel.s'], expected_speedup: 1.01, prompt: 'patch probe',
      route_intent: 'patch' }],
    setupResult: resumeAtV1,
    seedState: (context) => { seedGitLineage(context); seedAsmBranchPolicy(context); },
    variation: asmWorker,
    verify: asmScreening(1.0008620474235335),
    precommit: () => { precommitted++; return null; },
  });
  assert.ok(!logs.some((line) => line.startsWith('Nomination skipped')),
    JSON.stringify(logs.filter((line) => line.startsWith('Nomination'))));
  assert.ok(precommitted >= 1, 'the avo-v1 child reached the formal Director gate');
});
