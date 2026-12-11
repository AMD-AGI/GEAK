# AVO-ASM: separate correctness/performance backends and persistent HIP ABI timing

Date: 2026-07-30

Status: HIP ABI single-HSACO load/validate/perf and the dual-module persistent ABBA/BAAB
MVP are implemented; dual mapping of module variables, dirty-region restore and formal
calibration on an isolated GPU are still to do.

Related documents:

- `AVO_ASM_SPEEDUP_RELIABILITY_REPORT.md`
- `AVO_ASM_UNIFIED_TIMING_FIX_PLAN.md`
- `AVO_CAPTURE_SPECIFIC_HSACO_PAIR_HARNESS_DESIGN.md`

## 1. Background and conclusion

Source kernels (Triton, HIP, FlyDSL, ...) usually come with a stable host test program. It
builds the arguments, warms up and times repeatedly in one process, so AVO gains on them
are usually more stable than on a bare `.hsaco/.co`.

Today, once `GEAK_CAPTURE_DIR` is set, a `.hsaco/.co` hands both jobs to realcap:

- correctness: `kerncap validate <capture> --hsaco <candidate>`
- performance: `kerncap replay <capture> --hsaco <candidate> --iterations N --json`

realcap's restore of the real dispatch, the real kernarg and the real device-memory
snapshot suits correctness. But the current performance path restarts the replay process,
restores the address space and loads the code object again for the baseline and for the
candidate. For a short 5--20 us kernel, these cross-invocation state changes amplify
differences in GPU regime, initialization and memory restore.

So the jobs are split:

```text
Correctness backend: realcap validate
Performance backend: kerncap replay (default)
                     persistent HIP ABI harness (explicit opt-in)
```

Principles:

1. `kerncap replay` stays the default, keeping current behaviour and compatibility.
2. `hip-abi` is an optional extension for kernel performance; it does not change the
   correctness oracle.
3. The HIP ABI harness must be built automatically from the realcap capture; it must not
   rely on an LLM guessing the function signature.
4. Baseline and candidate must be measured paired: same process, same stream, same memory
   and the same GPU lock.
5. Every backend switch, downgrade or rebuild must appear in the JSON report; formal timing
   forbids silent fallback.

### 1.1 Current implementation status

Implemented:

- `kerncap replay ... --hip-abi`: restores the raw kernarg, VA memory, dispatch parameters
  and module variables from the capture, and loads the baseline or a replacement HSACO
  through the HIP Module API.
- Per-dispatch HIP event timing; the JSON records `launch_backend: hip-abi`.
- `kerncap validate ... --hsaco CANDIDATE --hip-abi`: baseline and candidate both run
  through the HIP ABI path, and the post-execution regions are compared byte-exact.
- `KERNCAP_REPLAY_PATH`: lets tests or deployments explicitly select a newly built replay
  binary.
- Fixed a mismatch between the HSA agent and the HIP device when only
  `HIP_VISIBLE_DEVICES` is set.

PA capture functional smoke:

- kernel: `aiter_pa_bf16_noquant_gqa16`
- baseline and candidate HSACO both load and dispatch through the HIP Module API.
- `avo-v1` candidate correctness: `79 of 79 regions identical`.
- the perf JSON reports HIP event timing.

Not yet implemented:

- ABBA/BAAB with the baseline and candidate modules resident in the same process.
- dirty-region restore and a long event window.
- routing from `asm_verify.sh --perf-backend hip-abi`.
- a hip-abi formal backend and an authoritative paired report.

During the smoke run the GPU had a foreign KFD process, so the timing only shows that the
perf path runs; it is not a conclusion about PA gain or stability.

## 2. Current call chain

Entry:

```text
asm-workflow/scripts/asm_verify.sh
  -> asm-workflow/backend/geak_asm_harness.py
       -> build_candidate()
       -> GEAK_CAPTURE_DIR exists:
            correctness -> kerncap validate
            performance -> kerncap replay
       -> no capture:
            correctness/performance -> synthetic diffverify
```

Key code:

- `asm-workflow/scripts/asm_verify.sh`
- `asm-workflow/backend/geak_asm_harness.py::_realcap_main`
- `asm-workflow/backend/geak_asm_harness.py::_realcap_timing_once`
- `asm-workflow/backend/geak_asm_harness.py::_paired_block`
- `asm-workflow/perf_knowledge/expert_skills/kerncap/kerncap/cli.py::replay`
- `asm-workflow/perf_knowledge/expert_skills/kerncap/kerncap/validator.py`
- `asm-workflow/perf_knowledge/expert_skills/kerncap/src/replay.cpp`

`kerncap replay --hip-launch` can already load the code object and the raw kernarg through
the HIP Module API, but it exists mainly for rocprofv3 compatibility: it calls
`hipDeviceSynchronize()` after every launch and does not write GPU event timing into
`raw_ns`, so it cannot be used directly as a formal perf backend.

## 3. Goals and non-goals

### 3.1 Goals

- Choose the correctness and performance backends independently.
- Correctness can always keep using the real captured outputs as the oracle.
- Performance is unchanged by default; users can explicitly choose `hip-abi`.
- `hip-abi` loads baseline and candidate together in one resident process.
- Use HIP events and a long measurement window to avoid quantizing single short dispatches.
- Support screening and formal paired ABBA/BAAB.
- The report contains the backend, the capture/candidate/baseline identity, raw timing and
  health status.

### 3.2 Non-goals

- Decompiling the capture into maintainable typed HIP source.
- Guessing the C++ function prototype from the symbol name.
- Removing the physical GPU lock, preflight, temperature/clock checks or A/A calibration.
- Mixing `hip-abi` and `replay` results in one lineage without marking them.

## 4. External interface

### 4.1 `asm_verify.sh`

New, independent backend options:

```bash
# current default, behaviour unchanged
bash asm_verify.sh WORK --correctness --full-benchmark \
  --correctness-backend realcap \
  --perf-backend replay

# correctness still on realcap, perf on the persistent HIP ABI harness
bash asm_verify.sh WORK --correctness --full-benchmark \
  --correctness-backend realcap \
  --perf-backend hip-abi
```

Proposed values:

```text
--correctness-backend auto|realcap|diffverify
--perf-backend        replay|hip-abi|diffverify
```

Defaults:

```text
capture exists:
  correctness_backend = realcap
  perf_backend        = replay

no capture:
  correctness_backend = diffverify
  perf_backend        = diffverify
```

Environment variables:

```bash
GEAK_ASM_CORRECTNESS_BACKEND=auto
GEAK_ASM_PERF_BACKEND=replay
```

Precedence:

```text
CLI > environment > meta.json > built-in default
```

### 4.2 kerncap kernel-perf extension

A separate `perf` command, so the correctness-oriented `validate` does not keep growing:

```bash
# default backend: delegates to the existing kerncap replay
kerncap perf CAPTURE \
  --candidate candidate.co \
  --backend replay \
  --iterations 300 \
  --json

# build and run the persistent HIP ABI harness from the realcap data
kerncap perf CAPTURE \
  --baseline baseline.co \
  --candidate candidate.co \
  --backend hip-abi \
  --protocol paired-abba \
  --window-iterations 1000 \
  --blocks 5 \
  --aa-blocks 3 \
  --json
```

An explicit build command can also be offered for debugging and reuse:

```bash
kerncap build-abi-harness CAPTURE --output abi_harness/
kerncap perf abi_harness/ --baseline A.co --candidate B.co --backend hip-abi
```

Formal workflows should prefer the all-in-one `kerncap perf`, so a generated directory is
not edited by mistake or reused as a stale artifact.

### 4.3 Fallback rules

- `--perf-backend replay`: replay only.
- `--perf-backend hip-abi`: a build or run failure fails closed; no silent switch back to
  replay.
- If `--perf-backend auto` is added later, screening may fall back to replay, but the
  report must record `requested_backend`, `effective_backend` and `fallback_reason`.
- formal / pre-commit / final forbid backend fallback.

## 5. Building the HIP ABI harness

### 5.1 Inputs

Read from the capture:

- `dispatch.json`: kernel symbol, grid, block, LDS, private segment.
- `metadata.json`: kernarg size, slot offset/type, architecture and code object identity.
- `kernarg_raw.bin`: the raw kernarg bytes.
- `memory_regions.json` and the memory blobs: the real device-memory snapshot.
- `module_variables.json`: global/module variable restore data.
- the baseline HSACO and the candidate HSACO.

Build manifest:

```json
{
  "schema_version": 1,
  "capture_sha256": "...",
  "dispatch_sha256": "...",
  "kernarg_sha256": "...",
  "baseline_sha256": "...",
  "candidate_sha256": "...",
  "gpu_arch": "gfx942",
  "kernel_symbol": "...",
  "kernarg_size": 256,
  "grid": [256, 128, 1],
  "block": [256, 1, 1],
  "group_segment_size": 65536
}
```

Any identity change must rebuild the harness.

### 5.2 Recovering the ABI

No typed kernel declaration is generated; the HIP Module API is used instead:

```text
hipModuleLoadData
hipModuleGetFunction
HIP_LAUNCH_PARAM_BUFFER_POINTER
HIP_LAUNCH_PARAM_BUFFER_SIZE
hipModuleLaunchKernel
```

The captured raw kernarg is reused as is, which keeps padding, scalar layout and ABI
alignment. Device pointers are still handled by kerncap's existing VA-faithful region
restore. Replacing only the top-level pointers with plain `hipMalloc` allocations could
break:

- pointers inside regions;
- aliasing;
- page/block tables;
- module/global variable pointers;
- arguments that point to an offset inside an allocation.

The first version should reuse the address-space restore and module-variable restore of
`replay.cpp` instead of writing a separate memory-graph inference.

### 5.3 Resident paired execution

Single-process lifecycle:

```text
initialize HSA/HIP and the physical GPU
  -> restore capture memory / module variables
  -> load baseline module A
  -> load candidate module B
  -> get the same kernel symbol
  -> correctness already done by a separate realcap validate
  -> warmup A/B
  -> A/B paired timing blocks
  -> write raw JSON
```

Rules for each observation:

1. Restore writable regions and module variables outside the timing window.
2. Warm up the kernel a fixed number of times.
3. HIP events bracket only `window_iterations` back-to-back launches.
4. No `hipDeviceSynchronize()`, memory restore or file I/O inside the window.
5. After the stop event, synchronize and compute `elapsed/window_iterations`.
6. ABBA and BAAB alternate; baseline and candidate share the stream and allocations.

The current `--hip-launch` "synchronize after every launch" implementation must not be
used as the main timer.

### 5.4 Mutable state

Before repeating execution, the harness must know which regions are written. In order of
preference:

1. output/write regions already marked in the capture;
2. dirty regions derived from the before/after snapshot difference of the correctness
   baseline;
3. when they cannot be classified reliably, restore every captured region.

The first version puts correctness first and may restore every region, but restore must
happen outside the timing window. Dirty-region restore is a later optimization.

## 6. Statistical protocol

### 6.1 Screening

- the backend may be `hip-abi`.
- at least 2 fresh paired blocks.
- used only to rank candidates; never written as a formal lineage speedup.
- if the backend fails to build, that candidate's screening fails; whether to retry with
  replay is decided explicitly by the caller.

### 6.2 Formal

- correctness must first pass `realcap validate`.
- the baseline/candidate/capture SHA must match the perf manifest.
- paired ABBA/BAAB runs in one process.
- A/A calibration must use the same HIP ABI harness.
- block health, GPU UUID/BDF, temperature and fclk/mclk checks stay in force.
- the status is `unstable` when the A/A CI does not cover 1.0, the distribution is bimodal,
  or the backend identity differs.

### 6.3 Cross-backend calibration

Before `hip-abi` becomes a formal backend, each kernel family must at least complete:

1. baseline A/A: replay and hip-abi each measure the null distribution.
2. several known candidates: compare the speedup ranking and confidence intervals.
3. the paired speedup CIs of the two backends should overlap.
4. any systematic bias must be explained as coming from the launch path, memory restore,
   cache state or the timer.
5. until calibration passes, `hip-abi` is for screening only and formal keeps using replay.

## 7. Output contract

Unified perf JSON:

```json
{
  "schema_version": 1,
  "requested_backend": "hip-abi",
  "effective_backend": "hip-abi",
  "protocol": "paired_abba",
  "screening_only": false,
  "capture_sha256": "...",
  "baseline_sha256": "...",
  "candidate_sha256": "...",
  "gpu_uuid": "...",
  "gpu_bdf": "...",
  "window_iterations": 1000,
  "blocks": [
    {
      "order": "ABBA",
      "observations": [
        {"label": "A", "elapsed_us": 6500.0, "per_launch_us": 6.5},
        {"label": "B", "elapsed_us": 6400.0, "per_launch_us": 6.4}
      ],
      "speedup": 1.015625
    }
  ],
  "aa_calibration": {},
  "speedup_estimate": 1.0,
  "ci_lower": 1.0,
  "ci_upper": 1.0,
  "infrastructure_status": "healthy"
}
```

The correctness JSON is stored separately and bound to perf through:

```text
capture_sha256
candidate_sha256
kernel_symbol
dispatch_sha256
session_id
```

The commit gate accepts only when the correctness and perf identities all match.

## 8. Code change plan

### Phase 1: decouple the backends, default behaviour unchanged

Status (2026-07-30):

- `geak_asm_harness.py` has `--perf-backend {kerncap-replay,hip-abi}`;
- correctness always goes through `kerncap validate`, whatever the perf backend;
- `asm_verify.sh` passes the option through; the default stays `kerncap-replay`;
- both the screening and the paired-abba formal paths can explicitly choose `hip-abi`;
- the formal HIP ABI report is written to `hip_abi_paired_result.json`, with A/A and A/B
  blocks, CI, CV, calibrated margin and the backend contract.

Changes:

- `asm-workflow/scripts/asm_verify.sh`
- `asm-workflow/backend/geak_asm_harness.py`

Content:

- parse correctness/perf backend arguments.
- split `_realcap_main` into correctness orchestration and perf orchestration.
- default `realcap + replay`.
- generalize the existing `--emit-realcap-cmd` to `--emit-perf-cmd`, keeping the
  "print one executable profile command" contract that Metrix/roofline need.
- add requested/effective backend to the report.

Tests:

- `asm-workflow/backend/tests/test_kerncap_runner.py`
- `asm-workflow/backend/tests/test_realcap.py`
- `asm-workflow/backend/tests/test_realcap_cache.py`
- `asm-workflow/backend/tests/test_realcap_paired.py`
- `asm-workflow/backend/tests/test_harness_route.py`
- `asm-workflow/backend/tests/test_scripts_smoke.py`

### Phase 2: kerncap persistent HIP ABI perf

Status (2026-07-30):

- `kerncap replay --paired-hsaco B --paired-blocks N --paired-warmup W` is implemented;
- the captured baseline A and candidate B are both `hipModuleLoadData`-ed in one process;
- block order alternates ABBA/BAAB;
- every captured region is restored before each timed launch, and HIP events bracket only
  the kernel;
- the kernarg size in the candidate's own AMDGPU metadata must match the capture;
- the JSON contains per-observation raw event samples, block speedups and the overall
  speedup;
- the Python CLI/API and the AVO screening/formal orchestration are wired in.

Current limits:

- all-region restore is implemented; dirty-region restore is not;
- a capture with a live module-variable snapshot fails closed in paired mode;
- A/A and A/B each run in their own persistent process, not yet one long-lived process;
- GPU health is checked at the A/A and A/B phase boundaries, not at every internal C++
  block boundary;
- the PA functional smoke passed, but the machine had a foreign KFD process, so the
  current speedup is not a formal result.

Changes:

- `asm-workflow/perf_knowledge/expert_skills/kerncap/kerncap/cli.py`
- `asm-workflow/perf_knowledge/expert_skills/kerncap/kerncap/__init__.py`
- `asm-workflow/perf_knowledge/expert_skills/kerncap/src/replay.cpp`
- `asm-workflow/perf_knowledge/expert_skills/kerncap/kerncap/reproducer.py`
- `asm-workflow/perf_knowledge/expert_skills/kerncap/kerncap/templates/hsaco_harness.hip.j2`

The existing `hsaco_harness.hip.j2` already provides a HIP Module API harness template and
can be the starting point of the generation layer, but memory and pointer restore must
still reuse the VA-faithful path of `replay.cpp`. To keep the ASM backend decoupled from
kerncap, a new `asm-workflow/backend/realcap/hip_harness.py` may handle only the build
cache, identity checks and command assembly, without re-implementing the low-level memory
restore.

Factor these capabilities of `replay.cpp` into reusable objects:

- capture parsing;
- VA-faithful memory restore;
- module-variable restore;
- module/function loading;
- raw kernarg launch;
- timing/reporting.

New capabilities:

- load the baseline and candidate modules together;
- HIP event window timing;
- persistent ABBA/BAAB;
- dirty/all-region block restore;
- machine-readable paired JSON.

Tests:

- `asm-workflow/perf_knowledge/expert_skills/kerncap/tests/unit/test_api.py`
- `asm-workflow/perf_knowledge/expert_skills/kerncap/tests/unit/test_validator.py`
- new `test_perf_cli.py`
- new dual-HSACO integration test.
- `asm-workflow/backend/tests/test_roofline_telemetry.py` checks that `--emit-perf-cmd`
  stays compatible with the profiler command.

### Phase 3: screening

- explicitly enabled with `--perf-backend hip-abi` or `GEAK_PERF_BACKEND=hip-abi`.
- the default stays `kerncap-replay`; existing callers are unchanged.
- the PA correctness + HIP ABI screening end-to-end functional smoke passed.

### Phase 4: optional formal

- paired-abba formal can opt in and writes its own backend/identity report.
- enabling it for real still requires cross-backend calibration of that capture/kernel
  family on an isolated GPU.
- final validation must use the same backend as pre-commit, or explicitly run a
  dual-backend review.

## 9. Risks and safeguards

| Risk | Safeguard |
|---|---|
| HIP launch semantics differ from the original HSA packet | manifest check of grid/block/LDS/kernarg, and calibration against replay |
| repeated execution changes input/output state | restore dirty/all regions before each observation |
| the pointer graph or aliasing is broken | reuse the VA-faithful restore; never guess a plain `hipMalloc` ABI |
| HIP events only measure the enqueue | record events on the same stream and synchronize on the stop event |
| baseline and candidate module state differ | same-process load, same stream, alternating order, symmetric warmup |
| silent fallback after explicitly choosing hip-abi | fail closed; formal forbids fallback |
| speedups from different backends mixed into a lineage | report the backend identity; the commit gate requires it to match |
| GPU contention/DVFS still causes drift | keep the physical lock, preflight, block health and A/A |

## 10. Acceptance criteria

Function:

- `.co/.hsaco` correctness can independently choose `realcap`.
- perf stays `replay` by default.
- `--perf-backend hip-abi` builds and runs automatically from the same capture.
- a hip-abi failure never produces a committable speedup.

Stability:

- on a clean GPU the baseline A/A CI covers 1.0.
- the cross-block CV of persistent hip-abi is no higher than replay; target at least 30%
  lower.
- swapping the baseline/candidate order does not change the direction of the gain.
- an unchanged A/A or a byte-identical code object must never report a significant gain.

Consistency:

- correctness and perf use the same capture/candidate identity.
- replay and hip-abi speedup CIs overlap on known candidates.
- the pre-commit and final backend configuration is traceable and never changes silently.

## 11. Recommended order

1. First decouple the backend arguments and the report schema, with default behaviour
   completely unchanged.
2. Add GPU event timing to the existing `replay.cpp --hip-launch`, but do not use it as a
   formal backend yet.
3. Add the dual-module, single-process paired mode.
4. Calibrate A/A and A/B on PA, FMHA BWD and one stable FMOE kernel.
5. Use hip-abi for screening first; allow formal opt-in only after stability and
   consistency meet their targets.

The end goal is not "replace realcap with a HIP harness", but:

> realcap guarantees functional equivalence on real inputs; the persistent HIP ABI harness
> provides low-noise, same-process, paired kernel performance measurement.
