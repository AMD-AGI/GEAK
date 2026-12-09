# kerncap

Kernel extraction and isolation tool for HIP and Triton applications on AMD GPUs.

kerncap profiles a running application, intercepts a target kernel dispatch, captures its complete runtime state (full device memory snapshot, kernarg buffer, HSACO), and generates a standalone reproducer that can replay the kernel in isolation using VA-faithful HSA dispatch.

> For full documentation, see [amdresearch.github.io/intellikit/tools/kerncap](https://amdresearch.github.io/intellikit/tools/kerncap/).

## How it works

```
1. Profile          rocprofv3 --kernel-trace --stats → rank kernels by duration
2. Capture          HIP:    LD_PRELOAD=libkerncap.so → intercept target dispatch,
                            snapshot all tracked device memory + kernarg buffer + HSACO
                    Triton: LD_PRELOAD capture with code-object metadata +
                            compile-shim name mapping
3. Find source      HIP: __global__ grep + #include tracing
                    Triton: @triton.jit AST match + import tracing (incl. relative imports)
4. Generate         Jinja2 templates → standalone .hip+Makefile or .py reproducer
5. Validate         Build, run reproducer, np.allclose against captured reference
```

## Install

Builds `libkerncap.so` from source against the host ROCm 7.0+ (requires `hipcc`, `cmake`, HSA headers, rocprofiler-sdk — all present in standard ROCm images). No PyTorch or Triton dependency. No network access needed during the C++ build (nlohmann/json is vendored).

```bash
# From local source
pip install .

# Editable install for development
pip install -e .[dev]
```

## Usage

Each operation is available as both a Python API and a CLI command.

### Profile

Rank kernels by total GPU execution time.

```bash
# Profile and print top kernels
kerncap profile -- ./my_app --args

# Save profile to JSON
kerncap profile --output profile.json -- ./my_app
```

```python
from kerncap import Kerncap

kc = Kerncap()
profile = kc.profile(["./my_app", "--args"])
for kernel in profile[:5]:
    print(f"{kernel.name}: {kernel.total_duration_ns / 1e6:.1f} ms ({kernel.percentage:.1f}%)")
```

### Extract

Capture a kernel's full runtime state and generate a standalone reproducer.

```bash
# HIP with source
kerncap extract mul_mat_q --cmd "..." --source-dir ./ggml/src -D GGML_USE_HIP

# Triton
kerncap extract flash_attn_fwd --cmd "..." --source-dir ./flash_attn

# Capture-only (no source)
kerncap extract mul_mat_q --cmd "..."

# Specific dispatch
kerncap extract gemm_kernel --cmd "..." --dispatch 2
```

```python
result = kc.extract(
    kernel_name="mul_mat_q",
    cmd=["./llama-bench", "-m", "model.gguf", "-p", "512"],
    source_dir="./ggml/src",
    output="./isolated/mul_mat_q",
    defines=["GGML_USE_HIP", "GGML_CUDA_FA_ALL_QUANTS"],
)
```

> **Language detection**: kerncap auto-detects whether a kernel is HIP or Triton from `--source-dir` contents. To override, pass `--language hip` or `--language triton` on the CLI (or `language="triton"` in the Python API).

> **Triton backend compatibility**: The `--triton-backend` flag is available for compatibility with the legacy Python capture backend. HSA is the new default, and the Python backend will soon be deprecated.

### Replay

Replay a captured kernel in isolation.

```bash
# Replay with captured HSACO
kerncap replay ./isolated/mul_mat_q

# Replay with a variant HSACO
kerncap replay ./isolated/mul_mat_q --hsaco optimized.hsaco

# Benchmark over multiple iterations
kerncap replay ./isolated/mul_mat_q --iterations 100

# Reconstruct the captured HIP ABI, load an HSACO, and benchmark with HIP events
kerncap replay ./isolated/mul_mat_q --hsaco optimized.hsaco \
  --hip-abi --iterations 100 --json

# Keep baseline and candidate modules resident in one process and alternate
# ABBA/BAAB blocks. Captured memory is restored before every timed launch.
kerncap replay ./isolated/mul_mat_q \
  --paired-hsaco optimized.hsaco --paired-blocks 5 \
  --paired-warmup 20 --iterations 100 --json
```

Captured-state restore before each launch is controlled by environment variables
(read by `kerncap-replay` and by generated `verify_hsaco` pair harnesses):

| Variable | Default | Meaning |
|---|---|---|
| `KERNCAP_RESTORE_MODE` | `device` | `device`: keep a pristine copy of every captured region in VRAM (same pool as the region) and restore device-to-device before each launch. `host`: legacy restore from the pageable host blob (H2D, ~4-8 GB/s, so per-launch cost grows with capture size). Any other value is rejected. |
| `KERNCAP_RESTORE_FLUSH_BYTES` | `512M` in device mode, `0` in host mode | After the restore and before the timed launch, fill an unrelated device scratch buffer of this many bytes (`K`/`M`/`G` suffixes accepted). This evicts the restored regions from L2/MALL, matching the cold-cache state the legacy H2D restore leaves behind. The fill is synchronous and outside the HIP-event timing window. |
| `KERNCAP_RESTORE_IDLE_US` | `2000` in device mode, `0` in host mode | Minimum host-side sleep after the restore (before the flush and the timed launch). The legacy H2D restore keeps the GPU idle for tens of ms per launch; back-to-back device restores otherwise put the GPU into a different power/clock state within about a second and shift measured speedups. |
| `KERNCAP_RESTORE_IDLE_RATIO` | `2.0` in device mode, `0` in host mode | Proportional idle: sleep at least this multiple of (previous kernel time + restore time), so long kernels keep the same low GPU busy fraction (a 4.2 ms kernel needs about 10 ms). The applied mean/max idle is reported. |

Both modes restore every byte of every region before every launch (outputs are
byte-identical). The device-mode flush/idle defaults were chosen so that paired
speedups match the legacy host mode on MI300X captures; set them to `0` to measure
the raw device-restore launch conditions. If the device snapshot cannot be allocated, replay falls back to
`host`, prints a warning, and reports it. The JSON `execution` block records
`restore_requested_mode`, `restore_mode` (effective), `restore_fallback_reason`,
`restore_flush_requested_bytes`, `restore_flush_bytes`,
`restore_flush_fallback_reason`, `restore_idle_us`, `restore_idle_ratio` and
`restore_idle_applied_us_mean` / `_max`.

```python
# Replay baseline vs variant and compare
baseline = kc.replay("./isolated/mul_mat_q")
variant = kc.replay("./isolated/mul_mat_q", hsaco="optimized.hsaco")
print(f"Speedup: {baseline.timing_us / variant.timing_us:.2f}x")

paired = kc.replay(
    "./isolated/mul_mat_q",
    paired_hsaco="optimized.hsaco",
    iterations=100,
    paired_blocks=5,
)
print(f"Persistent paired speedup: {paired.paired['speedup']:.2f}x")
```

> **HIP ABI mode**: Pass `--hip-abi` (alias: `--hip-launch`) to reconstruct the
> captured raw kernarg ABI and launch the captured or replacement HSACO through
> the HIP Module API. GPU event timing is reported by `replay`; captured memory
> and module variables are restored outside each timed launch.
>
> **Persistent paired mode**: `--paired-hsaco` implies HIP ABI launch, loads
> captured baseline A and candidate B together, alternates ABBA/BAAB blocks, and
> emits per-observation event samples plus paired speedup JSON. Captured
> module-variable blobs are resolved and restored independently in both resident
> HIP modules before each launch; a candidate that removes a required global
> fails closed as ABI-incompatible.
> Pass both `--hsaco A` and `--paired-hsaco B` to override both module slots.
> Formal measurements use this for reciprocal role swapping: measure ref→candidate
> and candidate→ref, then estimate speedup as `sqrt(forward / reverse)` to cancel
> stable module-slot and code-cache placement bias.

### Generate a standalone HSACO pair harness

Materialize the capture-backed replay engine, both code objects, capture assets,
build files, and a correctness/performance runner into one independently
buildable project:

```bash
kerncap generate-pair-harness ./capture \
  --reference ref.co \
  --optimized opt.co \
  --output ./hsaco_pair_harness

cd ./hsaco_pair_harness
make

# Byte-identical correctness, then persistent ABBA/BAAB HIP-event timing.
./run_harness.py --iterations 300 --blocks 5 --warmup 3

# Individual stages are also available.
./run_harness.py --correctness-only
./run_harness.py --perf-only
```

The generated `verify_hsaco.hip` compiles into its own executable and does not
invoke an installed `kerncap-replay`. It uses HIP Module API for launch and HSA
virtual-memory APIs to preserve captured pointer values. The MVP requires
`ref.co` to be byte-identical to `capture/kernel.hsaco`; this keeps the
correctness oracle, memory snapshot, and paired baseline tied to one identity.

### Validate

Check correctness of a reproducer or variant HSACO.

```bash
# Smoke test — confirm baseline replays without error
kerncap validate ./isolated/mul_mat_q

# Correctness check — compare variant against captured baseline
kerncap validate ./isolated/mul_mat_q --hsaco optimized.hsaco

# Run both baseline and variant through the reconstructed HIP ABI
kerncap validate ./isolated/mul_mat_q --hsaco optimized.hsaco --hip-abi

# Triton — compare with relaxed tolerance
kerncap validate ./isolated/flash_attn_fwd --tolerance 1e-3 --rtol 1e-2
```

```python
# Correctness check — compare variant against captured baseline
result = kc.validate("./isolated/mul_mat_q", hsaco="optimized.hsaco")
print("Passed:", result.passed)
```

> **Validation modes**: For VA-faithful captures, baseline `validate` is a smoke test only until a rebuilt HSACO is available. Pass `hsaco`, or let kerncap auto-detect `candidate.hsaco` / `optimized.hsaco`, to compare captured vs rebuilt execution byte-for-byte. Kernels with explicitly identified nondeterministic reductions may provide `capture/validation_policy.json`: only declared byte ranges receive typed `allclose` or cosine comparison, while all bytes outside those ranges remain exact.

`kerncap validate <dir>` auto-detects rebuilt HSACOs from the edit loop: `candidate.hsaco` from Triton `python3 reproducer.py`, or `optimized.hsaco` from HIP `make recompile`. In that case validation runs captured vs rebuilt HSACO and reports a byte-exact memory-region summary.

## Optimization workflow

When `source_dir` is provided, `extract` produces a self-contained project for a tight edit-recompile-validate loop:

```bash
cd ./isolated/mul_mat_q

make run            # replay baseline
# edit kernel_variant.cpp and/or deps/
make recompile      # recompile into optimized.hsaco
make run-variant    # replay variant
kerncap validate .   # auto-detects optimized.hsaco for correctness check
```

See [full documentation](https://amdresearch.github.io/intellikit/tools/kerncap/) for the complete Python API workflow and details on the generated project layout.

For Triton captures, edit `kernel_variant.py` (or the copied source file), rerun `python3 reproducer.py` to produce `candidate.hsaco`, then run `kerncap validate .`.

## Notes

- Source-not-found warnings now distinguish between a wrong `--source-dir`, a likely Triton kernel routed as HIP, and kernels with no source trail such as Tensile, hand-written assembly, JIT-generated binaries, or vendor HSACO blobs.
- Captures include module-variable snapshots for constant-memory style launches such as Kokkos `hip_parallel_launch_constant_memory`, and replay restores only module variables belonging to the captured executable.
- Large device-memory snapshots stream through a bounded staging buffer. Set `KERNCAP_SNAPSHOT_CHUNK_BYTES` to tune the chunk size when debugging very large captures.

## Project structure

```
src/kerncap.{hip,hpp}     HSA tool loaded via LD_PRELOAD (rocprofiler-sdk registration)
src/replay.cpp             VA-faithful HSA kernel replay binary (kerncap-replay)
src/kernarg_metadata.*     AMDGPU code-object kernarg metadata parser
kerncap/                   Python package (CLI, profiler, capturer, source finder,
                           reproducer generator, validator)
kerncap/templates/         Jinja2 templates for HIP and Triton reproducers
vendor/                    Vendored nlohmann/json headers
tests/                     Unit + integration tests (see tests/README.md)
```
