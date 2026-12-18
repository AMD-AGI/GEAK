<p align="center">
  <img src="examples/images/logo.png" alt="GEAK v4" width="300">
</p>

<p align="center">
  <a href="https://www.amd.com/en/developer/resources/technical-articles/2026/geak-v4.html"><b>📝 Blog</b></a>
  &nbsp;•&nbsp;
  <a href="https://rocm.docs.amd.com/projects/geak/en/latest/"><b>📚 Documentation</b></a>
  &nbsp;•&nbsp;
  <a href="https://amd-agi.github.io/GEAK/"><b>Upstream PR dashboard</b></a>
</p>

GEAK is an autonomous optimization agent that makes AMD GPUs run faster, automatically. Built as a
multi-agent system with an evolving knowledge base, it learns from every optimization run and continuously
improves its strategies over time. Point it at a single kernel or a live model-serving stack such as vLLM or
sglang, and GEAK runs the full optimization loop: it finds the bottlenecks, generates and tunes better kernels
across paths such as Triton, FlyDSL, TileLang, and HIP, and validates the speedup on the real system. What
normally takes weeks of expert kernel engineering becomes an automated, repeatable, and self-improving process.

GEAK targets AMD Instinct MI GPUs (CDNA, e.g. gfx942 / gfx950; the on-box card is auto-detected), and also runs
on RDNA3.5 client parts (gfx1151 / Radeon 8060S) and the validated RDNA4 product Radeon AI PRO R9700
(gfx1201). gfx1201 is an ISA shared by other products; it does not by itself select R9700 images,
calibrated peaks, or serving policy. The RDNA3 Radeon Pro W7900 (gfx1100, target `w7900`) is
supported fail-closed: vLLM or SGLang, published W7900 roofline peaks without BF16, FP8 or INT4, and any
other gfx1100 board is refused. It is driven by
Claude Code and orchestrated by deterministic JS Workflows. It ships two workflows, each for a different scenario:

| Workflow | Scope | What it optimizes |
| --- | --- | --- |
| [e2e_workflow](e2e_workflow/) | Whole-model serving | End-to-end sglang / vLLM throughput of a full LLM |
| [kernel_workflow](kernel_workflow/) | Single kernel | Latency / speedup of a single AMD GPU kernel (Triton, HIP, CK, FlyDSL, …) |

Use e2e_workflow to raise a whole model's serving throughput: it triages hot kernels, pulls the cheapest levers
first, and recursively calls kernel_workflow for the kernels worth fixing. Use kernel_workflow on its own to
optimize a single kernel.

---

## Architecture

<p align="center">
  <img src="docs/assets/GEAK_v4_framework.png" alt="GEAK v4 Optimization Pipeline" width="900">
</p>

---

## Getting started

### 1. Prerequisites

- An **AMD Instinct MI GPU** (CDNA, e.g. gfx942 / gfx950), an **RDNA3.5 part** (gfx1151), a **Radeon AI PRO R9700** (validated RDNA4/gfx1201 product), or a **Radeon Pro W7900** (RDNA3/gfx1100), **ROCm 6+**, a profiler (`rocprof-compute` /
  `rocprofv3` / `rocprof`; RDNA4 PMCs may be sparse — kernel-trace still counts), Python 3.8+.
- For E2E: a running-capable serving backend (`sglang`, `vllm`, or `atom`; R9700, R9600D and W7900 are vLLM or SGLang only, gfx115x is vLLM-only) and the model weights on disk.
- R9700, R9600D and W7900 + SGLang have no image in `ci/docker_setup/docker_default.json`. The CI resolver (`ci/lib.sh`, used by `ci/node/run_local.sh`) fails with `E_IMAGE_UNAVAILABLE` unless you pass a supplied SGLang image: `IMAGE=<sglang-image> ci/node/run_local.sh ...`.

> **⚠️ Build your kernel environment first.** GEAK does **not** install the toolchains your kernels
> need (e.g. PyTorch, Triton, FlyDSL, hipBLASLt) — these differ per kernel. Set up and verify the
> baseline builds/runs before starting a workflow.

### 2. Set up

Installing GEAK does three things: installs the `geak` Python package + deps, clones the GEAK repo, and installs
the Claude Code CLI. By default the repo lands in `./GEAK` under the directory you run the command from (override
the location with `GEAK_HOME`). Pick either method — both end up the same:

**A. One-liner** — run it in the directory where you want GEAK to live:

```bash
pip install "git+https://github.com/AMD-AGI/GEAK"
```

**B. Clone first** — if you'd rather have the checkout up front (e.g. to work on a branch):

```bash
git clone https://github.com/AMD-AGI/GEAK.git
cd GEAK
pip install .
```

### 3. Launch Claude Code in auto mode

**Set up PATH and API access**

You'll need to add `~/.local/bin` to your PATH and configure API access yourself — follow the installer's printed next-steps:

```bash
# Option 1: Anthropic API directly
export ANTHROPIC_API_KEY=sk-ant-...

# Option 2: Standard gateway (x-api-key / bearer)
export ANTHROPIC_BASE_URL=https://your-gateway
export ANTHROPIC_AUTH_TOKEN=your-token
```

> If your gateway authenticates with a **custom header** instead of `x-api-key` / a bearer token
> (e.g. `Ocp-Apim-Subscription-Key`), set it via `ANTHROPIC_CUSTOM_HEADERS`:
> ```bash
> export ANTHROPIC_BASE_URL=https://your-gateway
> export ANTHROPIC_CUSTOM_HEADERS="Your-Header-Name: <your-key>"
> ```

**Launch Claude Code**

The workflows spawn many sub-agents and run profiling / benchmark / build commands on the box, so run
Claude Code with permissions auto-approved (≥ 2.1.177 for the dynamic Workflow feature):

```bash
IS_SANDBOX=1 claude --dangerously-skip-permissions
```

Then just describe what you want in natural language (examples below). Claude Code resolves the paths and
invokes the `Workflow` tool for you.

When launching a native background workflow via `claude -p`, set
`CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0` first. Otherwise print mode can stop
the workflow after 600 seconds and still exit successfully. This setting
applies to the session hosting the workflow. GEAK's standalone
[`run_workflow.mjs`](interface/runtime/engine/README.md) hosts the workflow itself.

---

## e2e_workflow — whole-model serving throughput ⭐

`e2e_workflow/` raises the **sglang / vLLM serving throughput** of a whole LLM. It is a *system layer*
that wraps — and recursively calls — the single-kernel kernel_workflow:

1. **Preflight** the env (GPU arch, backend, model).
2. **Profile** a running server on your exact workload.
3. **Triage** hot kernels by **Amdahl** (`pct_gpu_time × achievable_speedup`).
4. **Pull levers cheapest-first** — config/backend sweep → head GEMM/attention bake-off (aiter per-shape
   tune + a kernel *authored* via the recursive kernel layer, FlyDSL-first for GEMM) → editable-kernel
   milestone loop.
5. **Overlay** each accepted change back **reversibly**, gated on a measured warm-server throughput delta
   (interleaved A/B, 0.5% band + engagement proof + output parity).

Every run writes a complete **`final_report.md`** (with a Phases tree + artifacts tree).

### Example

```
use path_to_GEAK/e2e_workflow to optimize inference for /models/Qwen3.5-27B-FP8, sglang, ISL/OSL=1024, conc=64, gpus 0,1,2,3
```

**Output** lands under `e2e_workflow/exp/e2e_<model>_<timestamp>/` — `final_report.md`,
`architect_report.md`, `final/` (overlay + patch + `final_launch.sh`), and per-stage artifacts.

### Example — AgentX trace replay

`ISL/OSL=…` above describes a synthetic sweep, where every request has the same shape. An AgentX
submission instead replays a recorded corpus: the client owns the request mix and the duration. A
standalone run is graded like a Hyperloom session, on **TTFT-inclusive P50 interactivity**
(`1 / P50(E2EL/OSL)` in tok/s/user), and a win may not drop the P90 tail, output tok/s or total
tok/s by more than 5%. Say so, and the workflow configures the whole run for it:

```
use path_to_GEAK/e2e_workflow to optimize inference for /models/Kimi-K3 on vllm, gpus 0-7 tp=8,
workload_kind=agentx_trace_replay (the canonical AgentX corpus, graded on P50 interactivity).
isl/osl 114000/819 are the average shape to OPTIMIZE for, not a benchmark to reproduce.
```

Check the box before starting — every AgentX prerequisite is otherwise invisible until a server has
already been launched and warmed:

```bash
MODEL=/models/Kimi-K3 bash e2e_workflow/scripts/agentx_smoke.sh
```

See [`e2e_workflow/README.md` → *Standalone AgentX*](e2e_workflow/README.md#standalone-agentx-trace-replay-no-orchestrator)
for the full arg spelling, what the declaration changes, and the two things that surprise people
(`isl`/`osl` are not a benchmark; search legs are non-canonical by design).

### Example — one server across machines

A TP group spanning machines, or a prefill/decode pair, is served as one GEAK server with the
single-host adapter, bench client and metric. Set `MULTI_NODE_STATE` for `run_e2e.py`, or start
Claude Code with `GEAK_MN_STATE=<shared_fs>/pins/<run>/mn_state.json` and name the machines in the
prompt; see [`e2e_workflow/docs/multi_node.md`](e2e_workflow/docs/multi_node.md).

---

## kernel_workflow — single kernel

`kernel_workflow/` optimizes a single AMD GPU kernel — Triton, HIP, CK, FlyDSL, or any AMD GPU source:
Director → TechLead → specialist engineers (algorithm / memory / compute / host_runtime), multi-round and
budget-controlled, with each patch independently verified before it's accepted.

### Example

```
use path_to_GEAK/kernel_workflow to optimize path_to_GEAK/examples/tasks/knn
```

```
use path_to_GEAK/kernel_workflow to optimize /path/to/silu, budget 8, focus on wrapper overhead
```

### Batch (many kernels at once)

Spawn one agent per kernel with isolated GPU assignments; GPU access is serialized via
`scripts/gpu_lock.sh` (flock-based), so kernels can safely share GPUs.

---

## GEAK-EVO — opt-in evolutionary search

GEAK-EVO lets a kernel lane start a new direction from any earlier candidate, not only from its current best.
It is **off by default**; without the option GEAK runs exactly as before.

- **Archive:** every candidate source of the lane is kept in a local archive, with its engineer and verifier
  reports.
- **Parent and donors:** for each new direction the TechLead chooses a parent, and optional donor sources, from
  that archive.
- **Same checks:** verification, the promotion gate and final validation are unchanged.

One argument turns it on, for a single kernel or for a whole-model (e2e) run:

```json
{ "optimizer": "evo" }
```

Usage examples, options, limits and tests: [`evo/README.md`](evo/README.md).

---

## Why Workflows

Control flow — the budget loop, fan-out, verification, and stop conditions — is **deterministic JS** in
`kernel_workflow.js` / `e2e_workflow.js`. LLM agents are called only for judgement (analysis, strategy,
optimization). This makes runs reliable and reproducible.

## Token-efficient model routing

Optional, and **off by default.** When enabled, GEAK routes each sub-agent dispatch across a cost ladder of
model lanes (Haiku → Sonnet → Opus) to cut token/$ cost at matches-or-beats quality, and records every
routing decision for audit in the run result. Routing **changes nothing unless you opt in** — a default run
is byte-identical to the pre-routing behaviour (no `route_*` args are added), and GEAK's own CI/CD runs never
enable it.

**Enable it** with a single explicit true value — the `GEAK_ROUTING` env var **or** the handoff `routing`
field — equal (case-insensitively) to `1` / `true` / `on`. Unset / `false` / `0` / `off` (or anything else)
stays off.

```bash
export GEAK_ROUTING=true        # env opt-in; equivalently, send the handoff field {"routing": true}
```

**Pick the decider** with `route_decider` (default `eikos`):

- **`eikos`** (default) — the Eikos ladder. A sufficiency *estimator* service at `GEAK_EIKOS_URL` scores each
  lane, and the host takes the cheapest lane whose estimate clears the per-class threshold. The URL is probed
  **once** at startup; if it does not answer, the consults are skipped and a static ladder decision is used
  for that run.
- **`p1`** (opt-in) — a deterministic host router that performs **no model/estimator consult**. It holds
  engineer `code_change` dispatches at the **Sonnet** class floor and escalates to **Opus** only on an
  attributable *work-product* failure (non-improvement and infrastructure errors do not escalate).

**Optional JSON knobs** (forwarded verbatim when present):

- `route_floors` — per-scope minimum lane, e.g. `{"eng:memory": 2}` (`0` = Haiku, `1` = Sonnet, `2` = Opus).
- `route_eikos_tau` — per-category sufficiency threshold for the `eikos` decider (`code_change` defaults to
  `0.90`), e.g. `{"code_change": 0.99}`.

## Results — single-kernel

12 HIP kernels, measured on AMD MI300X (gfx942) (excluding mla_decode; FAIL counted as 1.0x):

| Method | LLM | Geo Mean |
| ------ | --- | -------- |
| GEAK_v3 (baseline) | Opus 4.8 | 1.90x |
| **kernel_workflow** | Opus 4.8 | **3.68x** |

## Repository layout

```
GEAK/
├── e2e_workflow/        # ⭐ End-to-end LLM serving-throughput optimizer (wraps kernel_workflow/)
│   ├── e2e_workflow.js   # system-layer orchestration (config / head-GEMM / kernel tracks + e2e gate)
│   ├── roles/  knowledge/  scripts/   # adapters/{sglang,vllm,atom}.sh, op_bench.py, parse_profile.py, …
│   └── README.md / PLAN.md
├── kernel_workflow/     # Single-kernel optimizer
│   ├── kernel_workflow.js       # deterministic JS orchestration
│   ├── roles/  knowledge/  scripts/   # gpu_lock.sh, profile_kernel.sh
│   └── README.md
├── perf_knowledge/      # AMD operator × backend SOTA knowledge base (REFERENCE ONLY)
├── kb_artifacts/        # machine-produced best patches (code-carrying, gitignored, warm-start source)
├── examples/            # Example kernel tasks, benchmark comparisons, real e2e runs
└── exp/                 # Experiment outputs (timestamped per run)
```

## Running GEAK on the codex CLI

GEAK also runs on the **codex CLI**, with the same `.js` workflows unmodified.

### 1. Install

```bash
node -v                            # need Node.js v20+
npm i -g @openai/codex@0.146.1     # pin 0.146.1 -- 0.147 breaks with gateways
codex --version                    # expect 0.146.1
node interface/runtime/engine/selftest.mjs  # optional: runtime checks, needs no GPU and no key
```

### 2. Configure

One variable is the whole configuration: it **selects codex** *and* **configures its provider**.

```bash
export OPENAI_API_KEY=sk-...        # -> OpenAI official (api.openai.com)
# export GEAK_AMDKEY=<32hex>        # -> AMD gateway (llm-api.amd.com/Unified)
# export OPENAI_BASE_URL=...        # -> any other OpenAI-compatible endpoint; wins over both
```

### 3. Run

Natural-language launch is **not wired up for codex yet**, so drive it from the command line —
`run_e2e.py` for a whole model, `run_workflow.mjs` for a single kernel:

```bash
# e2e (whole-model serving throughput). A JSON says WHAT to optimize -- the same information the
# natural-language example above carries. Filename is yours -- it is just the first argument.
cat > run_spec.json <<'JSON'
{ "schema_version": 2,
  "model_path": "/models/Qwen3.5-27B-FP8",
  "framework": "sglang", "tp": 1, "gpu_ids": "0",
  "workload": { "isl": 1024, "osl": 1024, "conc": 64 },
  "exp_root": "/abs/work/geak" }
JSON
# required: model_path, exp_root (basename MUST be `geak`); rest has defaults -- interface/run_e2e.md
python interface/run_e2e.py run_spec.json result.json    # auto-routes to the codex runtime

# single kernel:
node interface/runtime/engine/run_workflow.mjs kernel_workflow/kernel_workflow.js --agent codex \
  --args '{"kernel_path":"/abs/kernel","workflow_dir":"'"$PWD"'/kernel_workflow","budget":6}'
```

Going further: [`interface/runtime/SETUP.md`](interface/runtime/SETUP.md),
[`interface/run_e2e.md`](interface/run_e2e.md).

## Approaches compared

How the workflows in this repo relate to the GEAK_v3 baseline:

|                        | GEAK v3 (baseline)                        | kernel_workflow                                                  | e2e_workflow                                                       |
| ---------------------- | ----------------------------------------- | --------------------------------------------------------------- | ----------------------------------------------------------------- |
| **Target**             | Single kernel                             | Single kernel                                                   | **Whole-model sglang/vLLM serving throughput**                    |
| **Agent backend**      | miniswe                                   | Claude                                                          | Claude                                                            |
| **Architecture**       | Orchestrator + parallel workers           | Hierarchical: Director → TechLead → Engineers → Merge           | e2e Director → System Architect → Profiler / Config Tuner / Kernel Extractor / e2e Integrator (wraps the kernel layer) |
| **Iteration**          | Multi-round                               | Multi-round, budget-controlled                                  | Multi-round, Amdahl-triaged, budget-controlled                    |
| **Orchestration**      | Python                                    | **Deterministic JS** — loop/parallelism/verification in code   | **Deterministic JS**                                              |
| **Verification**       | Orchestrator verifies                     | **Pipelined** — each patch verified by a separate agent        | **Warm-server interleaved A/B** — throughput delta + engagement proof + output parity |
| **Engineer types**     | Generic                                   | **Specialist**: algorithm, memory, compute, host_runtime       | System roles + the specialist kernel squad via the recursive layer |
| **Cross-round memory** | miniswe-memory control                    | **Explicit**: insight blackboard + hypothesis ledger           | **Explicit**: insight blackboard + per-backend knowledge          |
| **Best for**           | Programmatic kernel optimization          | Single-kernel gains with high reliability/reproducibility      | **Raising end-to-end serving throughput of a full model**         |

## License

GEAK is licensed under the Apache License 2.0 — see [LICENSE.md](LICENSE.md).
