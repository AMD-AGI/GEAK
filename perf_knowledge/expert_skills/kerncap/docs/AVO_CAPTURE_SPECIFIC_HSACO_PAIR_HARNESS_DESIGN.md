# Capture-specific HSACO pair harness: design

Date: 2026-07-30

Status: the Phase A MVP is implemented and passed functional acceptance on PA; A/A stability acceptance on an isolated GPU did not pass.

## 1. Goal

Given an ABI-compatible pair of reference/optimized `.co` files and a realcap capture,
generate a HIP/HSA project that can be compiled, run and reviewed on its own:

```text
hsaco_pair_harness/
├── CMakeLists.txt
├── Makefile
├── verify_hsaco.hip
├── kernarg_metadata.cpp
├── kernarg_metadata.hpp
├── kerncap_log.hpp
├── vendor/nlohmann/json.hpp
├── run_harness.py
├── capture/
├── ref.co
└── opt.co
```

The generated project does not depend on an installed `kerncap-replay`. The compiled
`verify_hsaco`:

- restores the realcap memory snapshot at fixed VAs;
- restores the raw kernarg;
- loads the `.co` through the HIP Module API;
- measures kernel-only time with HIP events;
- loads A and B in the same process and runs persistent ABBA/BAAB.

`run_harness.py`:

- runs the reference and the optimized correctness replay separately;
- byte-compares every captured region;
- runs paired performance once correctness passes;
- writes one JSON report and fails closed through the process exit code.

## 2. Why generate a harness

AVO IR/ASM optimizations usually gain a few tenths of a percent to a few percent. The old
perf path restarted the process for every A/B observation, re-initializing ROCr,
re-creating the VA mapping and reloading the code object; the cross-process regime drift
can be larger than the real gain.

The stability gain of a generated harness comes from the measurement lifecycle, not from
the file being `.hip`:

1. the A and B modules stay resident in one process;
2. the mapping, kernarg and events are set up once;
3. balanced warmup;
4. ABBA/BAAB cancels monotonic drift;
5. restore happens outside the timed events;
6. correctness and perf use the same capture identity.

Compared with the current generic persistent replay, a generated project mainly adds
reproducibility, reviewability and portability. Later, the dirty-region, output-region and
kernel-family policies can be fixed at generation time to further reduce restore cost and
measurement disturbance.

## 3. MVP scope

### 3.1 Input

```bash
kerncap generate-pair-harness CAPTURE \
  --reference ref.co \
  --optimized opt.co \
  --output hsaco_pair_harness
```

Constraints:

- the capture must contain `dispatch.json`, `kernarg.bin`, `kernel.hsaco`,
  `memory_regions.json` and `memory/`;
- the MVP requires `ref.co` to be byte-identical to `capture/kernel.hsaco`;
- the kernel symbol and kernarg segment size of the optimized HSACO are strictly checked
  at run time;
- if the capture has live module variables that need restoring, paired perf fails closed.

The reference must equal the captured baseline so that the correctness oracle, the
fixed-VA snapshot and A in the perf run are exactly the same. A later version may add a
separate `--paired-reference-hsaco`.

### 3.2 Correctness

Flow:

```text
restore capture → launch reference → copy all regions to host
restore capture → launch optimized → copy all regions to host
compare file set, size and bytes
```

The MVP requires byte-identical results. Floating-point tolerance, typed outputs and
comparing only output regions are later enhancements; without argument semantics, a
byte compare of every region is the most conservative fail-closed policy.

### 3.3 Performance

Flow:

```text
load A + B once
warmup A, B
ABBA
BAAB
...
```

Each observation:

- restores every captured region;
- records the start event;
- launches;
- records the stop event and synchronizes;
- stores the raw ns.

The report contains the per-observation raw samples, block speedups, overall speedup, and
min/max/average. AVO orchestration remains responsible for A/A calibration, bootstrap CI,
CV and the commit gate.

## 4. CLI and generated-project interface

Generate:

```bash
kerncap generate-pair-harness capture \
  --reference ref.co --optimized opt.co -o pair_harness
```

Build:

```bash
cd pair_harness
make
```

Run correctness + perf:

```bash
./run_harness.py --iterations 300 --blocks 5 --warmup 3 \
  --output result.json
```

Run one part only:

```bash
./run_harness.py --correctness-only
./run_harness.py --perf-only
```

## 5. Identity and report contract

`harness_manifest.json` is written at generation time with:

- the capture path and content identity;
- the captured/reference/optimized SHA256;
- the dispatch / kernel symbol;
- the generator version;
- the default benchmark parameters.

The run report must echo:

- the manifest identity;
- the physical GPU identity;
- the ROCm/HSA version;
- the correctness region count;
- backend=`generated-capture-harness`;
- the paired raw/block/statistics.

Any identity mismatch, ABI mismatch, missing file, region mismatch or launch error returns
non-zero.

## 6. Build dependencies

The generated project depends only on a ROCm development environment:

- HIP runtime;
- HSA runtime;
- amd_comgr;
- CMake 3.22+;
- Python 3.10+ (orchestration and JSON).

The core binary does not depend on the kerncap Python package or an installed
`kerncap-replay`.

## 7. Phased implementation

### Phase A: standalone-buildable MVP

- package the replay engine source;
- generator, CLI, Python API;
- CMake/Makefile;
- correctness orchestration;
- persistent paired perf;
- offline generation tests and a PA GPU smoke test.

### Phase B: stability

- A/A and A/B in a single process;
- GPU health at block boundaries;
- dirty-region restore;
- output-region manifest;
- long event window;
- dual baseline/candidate mapping of module variables.

### Phase C: AVO integration

- add a `generated-harness` perf backend;
- the cache key uses the capture/ref/opt/source hashes;
- pre-commit and final retest require the same backend identity;
- A/A comparison against generic replay and persistent replay on an isolated GPU;
- commit eligibility only after the A/A false-positive rate, CV and CI width meet their
  targets.

## 8. Acceptance criteria

MVP:

- the generated directory builds in an environment without kerncap installed;
- the PA baseline and optimized code objects both load;
- PA correctness is 79/79;
- the paired JSON contains ABBA/BAAB and raw samples;
- an ABI or reference identity mismatch fails closed;
- all offline tests pass.

Formal stability acceptance:

- same isolated GPU, same capture, same blocks/iterations;
- compare the A/A log-ratio standard deviation of the old replay and the generated
  harness;
- compare block-speedup CV, 95% CI width, and the median shift across sessions;
- the generated harness must not increase A/A false positives;
- until the quantitative thresholds are met, the backend may be used for screening only
  and must not drive AVO commits.

## 9. 2026-07-30 implementation and validation record

Implemented:

- the `kerncap generate-pair-harness` CLI;
- the `Kerncap.generate_pair_harness()` Python API;
- source assets installed with the wheel;
- standalone `CMakeLists.txt`, `Makefile`, `verify_hsaco.hip` and `run_harness.py`;
- baseline identity check at generation time;
- ref/opt/capture identity check at run time;
- byte-identical correctness;
- persistent HIP ABI ABBA/BAAB perf;
- per-observation raw HIP event samples and JSON.

Functional results on the PA capture:

- the generated project builds standalone with CMake;
- reference and optimized both load through the HIP Module API;
- correctness: 79/79 regions identical;
- a 2 blocks × 50 iterations functional smoke test completed;
- ABBA block speedup: 1.0203;
- BAAB block speedup: 1.0157;
- combined speedup: 1.0180.

These perf numbers come from a non-isolated GPU. They only show that the pipeline works
and are not evidence of an optimization gain.

## 10. Variance comparison on an isolated GPU

Date: 2026-07-30

Files:

- runner: `asm-workflow/backend/compare_hsaco_backend_variance.py`
- raw report: `pa_hsaco_pair_harness_mvp/variance_comparison.json`

Contract:

- physical GPU: GPU 4, healthy at preflight and at the end;
- 3 sessions;
- 15 ABBA/BAAB blocks per backend per test;
- 100 launches per observation;
- point estimator: average;
- backend order alternates by session;
- both A/A and A/B are measured.

### 10.1 A/A results

| Metric | kerncap replay | generated persistent |
|---|---:|---:|
| speedup estimate | 0.9961 | 0.9902 |
| 95% CI | [0.9868, 1.0080] | [0.9866, 0.9930] |
| block speedup CV | 1.264% | 0.570% |
| session speedup CV | 0.861% | 0.148% |
| absolute bias from 1 | 0.393% | 0.978% |
| CI contains 1 | yes | no |

On random variation, the persistent harness lowers block CV by about 55%, session CV by
about 83% and CI width by about 70%. But two identical HSACOs measure a stable 0.9902x,
which shows a systematic module-slot / load-order bias of about 1% in the dual-module
path.

### 10.2 A/B results

| Metric | kerncap replay | generated persistent |
|---|---:|---:|
| speedup estimate | 1.0166 | 0.9928 |
| 95% CI | [1.0038, 1.0196] | [0.9884, 0.9952] |
| block speedup CV | 1.460% | 0.661% |

The two backends reach opposite conclusions on the candidate. Together with the A/A
result, the raw persistent result cannot be used as evidence of a gain; lower variance is
not higher accuracy.

### 10.3 Gate decision

The current generated harness:

- may be used for correctness, diagnosis and collecting calibration data;
- may not be used for AVO commit / pre-commit / final acceptance;
- cannot be fixed just by widening the noise margin, because the bias has a stable
  direction.

The next implementation must add both reference-first and candidate-first module load
orders and combine the forward/reverse log-speedups symmetrically to cancel the slot
bias. The fixed A/A CI must contain 1.0 before commit eligibility is re-evaluated.
