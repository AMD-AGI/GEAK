# AsmEvo — binary/asm-level AVO (`avo-asmevo`)

AsmEvo is a long-horizon optimizer for AMDGCN code objects **without source**. It
takes a compiled kernel (`.co`/`.hsaco`, *K0*) or its `kernel.s`, recovers editable
assembly, and repeatedly proposes one assembly change. A candidate enters the
auditable `avo-vN` lineage only after a **formal paired-ABBA** measurement on a
real captured dispatch accepts it; screening measurements only nominate.

Use AsmEvo when only the binary exists (vendor/library `.co`, legacy kernels) and a
commit-gated campaign of hours to days is wanted. For source kernels use
[`avo-source`](../avo-source/README.md). The bounded multi-direction binary/asm
lane of `kernel_workflow` is a separate engine (it shares kerncap, see below).

## Where this lives

```text
perf_knowledge/expert_skills/avo/          AVO agents (one directory per agent)
  avo-source/                              source-level AVO
  avo-asmevo/                              this agent (AsmEvo)
    README.md                              this file
    examples/                              one portable example (capture kept outside git)
    avo-asmevo-impl/                       implementation
      run_geak_asmevo.py                   GEAK entry point
      run_avo.mjs, avo_workflow.js, lib/   headless runtime + orchestration
      roles/, knowledge/, scripts/         AVO roles, playbooks, lineage tools
      kernel_base/                         carried kernel roles + GEAK reuse (symlinks)
      asm_layer/                           minimal ASM language layer (scripts, backend,
                                           knowledge, role addenda, SKILL.md)
      tests/                               deterministic tests (+ tests/gpu manual probes)
perf_knowledge/expert_skills/kerncap/                             THE kerncap (shared with the binary/asm lane)
```

AsmEvo is standalone: nothing in `kernel_workflow/` or `e2e_workflow/` refers to it,
and it is not registered in `index.yaml`. Below, `<GEAK>` is the checkout root and
`<IMPL>` is `<GEAK>/perf_knowledge/expert_skills/avo/avo-asmevo/avo-asmevo-impl`.

### What it reuses from GEAK

| GEAK asset | How AsmEvo reaches it |
| --- | --- |
| `perf_knowledge/expert_skills/kerncap/` | the **only** kerncap: `asm_layer/scripts/_geak_env.sh` resolves `$GEAK_ROOT/perf_knowledge/expert_skills/kerncap` (`ensure_kerncap.sh`, private `.venv`). Same path as the `geak_ir_asm_binary` lane; there is no copy under `asm_layer/`. |
| `perf_knowledge/` | passed to the roles as `KERNEL_KNOWLEDGE_DIR` |
| `kernel_workflow/scripts/gpu_lock.sh` | `kernel_base/scripts/gpu_lock.sh` forwarder; every GPU command runs under it |
| ten files in `kernel_workflow/knowledge/` | `kernel_base/knowledge/` holds one relative symlink per file (no `learned/`) |

GPU serialization is two-level: GEAK's `gpu_lock.sh` (the flock every GEAK workflow
uses) wraps `asm_layer/backend/gpu_lock.py`, whose per-GPU UUID/BDF lock lives in
`<GEAK>/../.avo_gpu_locks` — the same directory the binary lane uses — and which adds
KFD preflight/drain and a command timeout.

Keep task inputs (K0, capture) and campaign output **outside** the GEAK checkout.
Output defaults to `<GEAK>-runs/avo-asmevo`.

## Scope

- `target_language: "binary"` — a K0 `.co`/`.hsaco`; Setup recovers `kernel.s`
  (symbolic CFG, S0 byte-exact round-trip gate).
- `target_language: "asm"` — a given `kernel.s` that must reassemble to the captured
  `kernel.hsaco`.

Everything else is rejected before an agent starts: source languages (Triton, HIP,
CK, FlyDSL, …) are pointed at `avo-source`; IR (`ir`, `llvm-ir`, `ttgir`) and
`ir_mode`/`ir_feedback` are refused; an empty language is refused.

Correctness is **capture-only**: one real dispatch captured with `kerncap extract`
is replayed through the generated-persistent harness; every captured output region
must match K0 byte-exact (tolerances only through a `validation_policy.json` in the
capture). There is no synthetic-input fallback — no capture, no run.

Workers edit only `kernel.s`/`window.s`. Host/launcher/source directions are
rejected by the language guard. Profiling in v1 is static (`asm_profile.sh`); no
rocprof/linex/metrix.

## Choose a launch method

```text
Claude Code natural language ─┐
portable example helper ──────┼─> run_geak_asmevo.py ─> run_avo.mjs ─> avo_workflow.js
handoff JSON ─────────────────┘
external runtime config ───────────────────────────────> run_avo.mjs ─> avo_workflow.js
```

### 1. Claude Code natural language

```text
Use <GEAK>/perf_knowledge/expert_skills/avo/avo-asmevo to optimize the code object in
/data/tasks/pa (capture in /data/tasks/pa/capture) for two hours on GPUs 0 and 1.
Validate first.
```

The agent resolves absolute paths, writes a handoff JSON (keeping explicit choices;
otherwise `operator: "team"`, `start_policy: "diverse"`, `apply_to_original:
"false"`), maps the language to `binary` (a `.co`/`.hsaco`) or `asm` (a `.s`), runs
`--dry-run`, launches only when asked, and reports `result.json` plus the campaign
directory. It never claims a speedup that `director_validation.json` /
`result.json` do not show. Do not run `avo_workflow.js` with the native Workflow
tool; it cannot load AsmEvo's Node modules.

### 2. GEAK handoff wrapper

`run_geak_asmevo.py` is the production API. Minimal `handoff.json`:

```json
{
  "kernel_path": "/abs/path/to/task_dir",
  "capture_dir": "/abs/path/to/task_dir/capture",
  "exp_root": "/abs/path/outside/geak/runs",
  "budget_s": 3600,
  "gpu_ids": "0",
  "target_language": "binary",
  "task": "AsmEvo: optimize <kernel> on gfx942 without changing its ABI.",
  "apply_to_original": "false",
  "operator": "team",
  "start_policy": "diverse"
}
```

Validate without agents or a GPU (checks layout, language, capture, K0 identity,
paths, and `ensure_kerncap.sh --check-only`):

```bash
python3 <IMPL>/run_geak_asmevo.py handoff.json result.json --dry-run
```

Launch (the wrapper first runs `ensure_kerncap.sh`, installing kerncap's private venv
if needed):

```bash
python3 <IMPL>/run_geak_asmevo.py handoff.json result.json
```

Rules: `kernel_path` is an absolute existing directory outside `<GEAK>`. The capture
comes from `capture_dir`, else `$GEAK_CAPTURE_DIR`, else `<kernel_path>/capture`. K0 is
the single `.co`/`.hsaco` in `kernel_path` (or `asm_object`), and must be
byte-identical to `capture/kernel.hsaco`. `root_dir` (the agents' working directory)
defaults to the common parent of `<GEAK>`, the task, the capture, and `exp_root`; set it
when that would be `/`. Optional knobs: `max_steps`, `min_commits`, `verify_repeats`,
`screening_repeats`, `precommit_paired_blocks` (default 5), `director_paired_blocks`
(default 10), `commit_significance_margin` (default 0.002), `commit_noise_k` (ASM
default 0.85), `asm_arch`, `asm_window_*`, `final_phase_reserve_s`, `eval_dir` (resume)., `formal_infra_retries` (default 2 extra attempts on `infrastructure_unhealthy`), `formal_infra_retry_delay_s` (default 60)

### 3. Portable example

```bash
cd <GEAK>/perf_knowledge/expert_skills/avo/avo-asmevo/examples
python3 run_example.py pa-a16w16-f16 --task-dir /path/to/pa_task --dry-run
```

The capture (hundreds of MB) is never committed; see `examples/README.md`.

### 4. Node shim

`run_avo.mjs <config.json> [--validate-only]` takes the fully expanded config that
`run_geak_asmevo.py --dry-run` prints. It re-checks the language gate and that
`args.capture_dir` is a complete capture. Use it only from an orchestrator that owns
that contract.

## Evidence model (screening ≠ formal)

| Tier | Who runs it | Command | Can enter the lineage? |
| --- | --- | --- | --- |
| build / correctness / screening benchmark | workers, verifiers | `asm_verify.sh --build-only / --correctness / --full-benchmark` | no — screening only nominates |
| paired screening vs parent | `avo_verify_asm` | `asm_verify.sh --full-benchmark` with `GEAK_SCREENING_*` | no |
| **formal** pre-commit / final | **orchestrator** (`lib/formal_control.mjs`) | `asm_formal_retest.sh` on a fresh workspace rebuilt from the TRUE K0 | **yes**, only `accepted` |

Agents run with `GEAK_FORMAL_RETEST_FORBIDDEN=1`; `asm_verify.sh --formal` refuses to
start outside `asm_formal_retest.sh`. The formal session checks correctness on the
capture, runs A/A calibration and paired ABBA blocks with block health and clock
gates, and accepts only when the bootstrap CI lower bound clears
`1 + calibrated_margin`. Final validation repeats this against the true K0
(`director_validation.json`), and `asm_finalize.sh` binds `optimized.co` to the sha256
of the accepted formal artifact.

## Operator choices and lineage

Same as avo-source: `operator=team` (default) proposes several orthogonal
directions per step; `start_policy=diverse` (default) starts workers from the best
and strategy-diverse committed versions; `operator=single` / `start_policy=best`
reproduce a linear chain. The committed lineage is a tree of globally accepted
champions (`avo-vN` tags, `parent_id` in `avo_state/lineage.json`); the final patch is
`git diff avo-v0 <best>` on `kernel.s`.

## Task contract

```text
<kernel_path>/                 outside <GEAK>
  <name>.co | <name>.hsaco     K0 (binary)   — or kernel.s (asm)
  <name>.kernels.txt           optional: kernel symbol (first non-comment line)
  capture/                     or capture_dir / GEAK_CAPTURE_DIR
    capture_complete dispatch.json kernarg.bin kernel.hsaco
    memory_regions.json memory/ [validation_policy.json]
```

Produce the capture once with kerncap from `<GEAK>/perf_knowledge/expert_skills/kerncap`, e.g.
`bash <GEAK>/kernel_workflow/scripts/gpu_lock.sh <g> kerncap extract <symbol> --cmd "<driver>" --language hip`.
Pick a deterministic shape: atomic-accumulating kernels must give identical outputs
across replays from the captured post-state, or correctness can never pass.

## Runtime requirements

- a complete GEAK checkout (above); ROCm (`hipcc`, `cmake`, `llvm-mc`, `ld.lld`,
  HSA headers, `librocprofiler-sdk`) for kerncap and the harness
- Python 3, Node.js ≥ 18, a working Claude CLI
- exclusive use of the campaign GPUs during formal sessions (formal fails closed as
  `infrastructure_unhealthy` on foreign work)

Overrides: `GEAK_NODE_BIN`, `GEAK_CLAUDE_BIN`, `GEAK_CLAUDE_HOME`, `GEAK_CLAUDE_MODEL`,
`GEAK_CAPTURE_DIR`, `KERNCAP_VENV`.

## Outputs

Under `<exp_root>/avo_<task>_<ts>/<task>/`:

- `avo_repo/` — git lineage of `kernel.s` with `avo-vN` tags (`ref.co`, harness and
  reports are ignored by git).
- `avo_state/lineage.json`, `attempts.jsonl`, `evolution_log/`, `supervisor_log.jsonl`.
- `avo_state/formal_intake/precommit_v<N>__<session>/` — the formal report of **every**
  nominated candidate (accepted or rejected); `avo_state/final_validation/` for the final one.
- `final_patch.diff` — `kernel.s` diff `avo-v0 → best`.
- `director_validation.json` — final formal validation against the true K0.
- `final_artifacts/optimized.s` + `optimized.co` — only when the final validation is
  `accepted` (the `.co` is bound to the formal artifact sha256).
- `trajectory.json`, `strategy_ledger.md`, `tech_lead_report.md`.

The wrapper writes the normalized `result.json` (`status` ok/no_gain/error,
`validation_status`, `final_speedup`, `best_version`, `num_commits`, `final_patch`,
`output_artifacts`, `director_validation_path`, …). A completed no-gain campaign is
not a process failure.

## Resume

Pass the same `eval_dir` (top level or under `args`) and the same `budget_s`; state is
rebuilt deterministically from the tags, `lineage.json`, and the setup-time capture.

## Tests

```bash
bash <IMPL>/run_tests.sh      # pytest + node; no GPU, no LLM (~75 s with backend tests)
```

GPU probes (formal A/A, nop candidate) and the campaign smoke are manual; see
`avo-asmevo-impl/TESTING.md`.

## Provenance

- Package shell: GEAK `avo-source` (`AsmEvo_geak` base `origin/main`).
- Orchestration: PerfSkills `avo-workflow` (`multi-level-avo@755bd79`), ASM path.
- ASM layer: GEAK `geak_ir_asm_binary:kernel_workflow/asm` backend + PerfSkills
  `asm-workflow` scripts. kerncap: `geak_ir_asm_binary:perf_knowledge/expert_skills/kerncap` (byte-identical).
