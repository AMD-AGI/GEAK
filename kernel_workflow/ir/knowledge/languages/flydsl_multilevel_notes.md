<!-- Ported from PerfSkills-avo@35193b4 kernel_knowledge/languages/flydsl/multilevel_notes.md for the GEAK
     IR lane (target_language=ir); multilevel-engine / deploy parts trimmed, commands adapted. -->
---
title: FlyDSL in the multi-level (Source/IR/ASM) AVO loop — contract, levels, measured facts
kind: language
gens: [gfx942]
status: measured
---

# FlyDSL in multi-level AVO

## Toolchain

- Task kernels from FlyDSL v0.2.x need `flydsl >= 0.2` (`fx.struct`, `PipelineConfig`). An older
  0.1.x install fails every correctness case with `module 'flydsl.expr' has no attribute 'struct'`.
  Install the PyPI wheel into a private dir (`pip install --no-deps --target DIR flydsl==0.2.2`) and
  put it on `PYTHONPATH` through the task's `ir_capture.json` `"env": {"PYTHONPATH": "/path/flydsl022:"}`
  (recorded as `meta.runtime_env`, re-injected by `ir_verify.sh`) — never pip-install into a shared venv.
  In this container `/opt/venv` has flydsl 0.1.5; `ir_preprocess.sh` aborts with
  "flydsl>=0.2 is required" when the private install is missing.
- FlyDSL bundles its own MLIR/LLVM, newer than ROCm's: the textual LLVM IR it prints
  (`*_llvm_ir.ll`) does not parse with `/opt/rocm/llvm/bin/opt|llc` (unknown attributes such as
  `nocreateundeforpoison`).

## Source contract

- Keep the kernel FlyDSL (`@flyc.kernel` + `@flyc.jit` launcher); no Triton/HIP fallback for the
  hot path.
- Keep `warmup(case)` working: it builds the launcher for the representative case and **launches it
  once** (FlyDSL compiles on first call). The IR level runs it with `FLYDSL_DUMP_IR=1`, and the kerncap
  driver (`flydsl_task_driver.py CASE KERNEL TASK`) calls it to capture the dispatch.
- The task harnesses time `launch_fn(...)` with CUDA events around the Python call. For small
  kernels the measured time is dominated by host dispatch: rmsnorm M=256,N=8192 runs ~16 µs on the
  GPU (kerncap replay) but measures ~98 µs per call in the harness. Host-side launcher cost
  (argument packing, cache lookup, stream handling) is therefore a first-class Source lever; the
  IR/ASM levels only see the 16 µs.

## Levels

- **IR** (`ir_preprocess.sh --lang flydsl`, `meta.ir_tier = llvm_mlir`): the editable artifact is the
  LLVM-dialect MLIR module right before `gpu-module-to-binary` (FlyDSL dump stage
  `NN_reconcile_unrealized_casts.mlir`, contains the `gpu.module` with `llvm.func` kernels, ROCDL
  intrinsics and the `#rocdl.target`). Rebuild = FlyDSL's own `PassManager` running the recorded
  `gpu-module-to-binary{...}` fragment under the recorded LLVM options; the unedited rebuild is
  ISA-identical (.text/.rodata/.note) to FlyDSL's embedded binary. Edit LLVM-dialect ops
  (`llvm.load/store`, `rocdl.*` intrinsics, `llvm.intr.*`), not Fly ops — the Fly→LLVM lowering has
  already run.
- **Capture**: kerncap intercepts the HIP dispatch FlyDSL's runtime issues; kernel names are
  `<kernel>_<n>` (e.g. `rmsnorm_kernel_0`) — match by the plain prefix.
- **ASM**: single-kernel code objects; disassembly round-trip PASSes, ASM edits are validated by
  kerncap replay like every other language.
- **LDS** (GEAK measured): rmsnorm uses static LDS (`__shared_alloc_*`, KD 32 B = dispatch 32 B);
  preshuffle_gemm_v2 uses dynamic LDS (`@__dynamic_shared_0`, KD fixed size 0, the launcher's
  `gpu.launch_func … dynamic_shared_memory_size` = 32768 = captured `group_segment_size`). The build
  rejects a candidate whose KD static + launcher dynamic size exceeds the captured size.
- **Caches**: FlyDSL caches compiled kernels (`FLYDSL_RUNTIME_CACHE_DIR`, default `~/.flydsl/cache`); a
  cache hit skips the IR dump, so `ir_preprocess.sh` points it at a fresh directory under the work dir.
- **Measurement**: rmsnorm m32n4096 runs ~13 µs in replay. The formal judges batch spread by median/p5
  calibrated on the session's A/A (median/min is dominated by a fixed ~5 µs launch fast-tail here), so
  identity ends `no_significant_gain` and real gains are certified (r2 candidate: `accepted` 1.046x,
  e2e 1.043x). The margin floor is ≈1.5 % for this kernel; smaller gains are not certifiable.
