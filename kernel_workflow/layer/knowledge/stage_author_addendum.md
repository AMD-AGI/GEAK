# Harness addendum — authoring one monokernel stage

This task is one **stage** of a persistent monokernel: a slice of one decoder layer (e.g. QKV projection
+ RoPE, o_proj + TP all-reduce, router top-k). A later fusion step inlines your code into one persistent
kernel together with the other stages. Write it so that it can be inlined.

The task statement for the stage is `AUTHORING.md` in the task dir (also `OP_SPEC.authoring`); it names
the files, the inputs and outputs, and the bounds. This addendum is the same contract in general terms,
for the roles that review or time the stage.

The goal is a kernel that is **correct and efficient**, not the simplest correct baseline: the stage is
authored by the unchanged `kernel_lane` (mode=author) and no stage performance pass follows; Fuse inlines
what is handed in and the whole-layer Optimize starts from the fused result. The requirement is written
into the task dir (`op_spec.json` `description`, the AUTHORING.md section "Efficiency").

## Oracle (unchanged, never edited)
`unittest.py` / `cases.py` / `stage_cases.py` / `meta.json` / `op_spec.json` / `AUTHORING.md` /
`baseline_overlay/` are pinned (`meta.integrity`), together with the contract's `ref_stages.py` and the
layer task's weights and captures, which are read by absolute path. Correctness is measured against a
**float64 reference** at a bound derived from the arithmetic, not against the native op, so matching the
native op's rounding is not the goal; being within the bound is. Errors are reported as err / tol per
output (pass <= 1). The speed denominator is the stage's native framework op sequence.

Run it from the workspace: `cd $WORKSPACE && bash $GPU_LOCK <leader> python3 unittest.py`. Never run
`TASK_DIR/unittest.py`: the harness tests the `kernel_src/` next to the `unittest.py` it runs, and the
task dir's own `kernel_src/mk_stage.py` is a stub that raises. Every stage runs on all ranks of the
layer's TP group; pass only the group **leader**, the unittest leases the rest (`MK_TP_GROUPS` /
`meta.tp_groups`).

## Shape of the code (hard gates: `stage_gate.py`)
1. **Device function + launcher.** `kernel_src/stage_<id>.py` holds `def stage_<id>(ctx, *, tid, bid,
   n_blocks, ...)`, a plain Python function that emits IR inside a `@flyc.kernel` and takes raw i64
   addresses of its inputs, outputs and weights, plus a thin `@flyc.kernel` + `@flyc.jit` launcher.
   `kernel_src/mk_stage.py:run(layer, **inputs)` is the entry the unittest binds: it reads the weight
   addresses, allocates the outputs, launches and returns the outputs in stages.json order.
2. **Grid-agnostic work split.** The device function must be correct for any `n_blocks` >= 1 and any
   subset of workgroup ids (`bid` in `[0, n_blocks)`), because fusion gives it a share of the CUs. Use
   grid-stride loops. A non-empty `MK_STAGE_BLOCKS` sets the workgroup count; the gate runs 1 and 7.
3. **No host-side control flow per call.** No `.item()`, no host syncs, no allocations that depend on
   data. The launcher must be CUDA-graph capturable (the unittest replays it).
4. **Static widths.** Every width (decode row count) is a compile-time constant of its own build. The
   launcher's `func.__name__` must be unique per configuration, because FlyDSL keys its compile cache on
   the launcher source and closure scalars, not on helper modules.
5. **Cross-GPU or cross-workgroup data uses `mk_runtime` only** (`OP_SPEC.runtime_dir`; see
   `persistent_kernel_primitives.md`). Author mode wipes `kernel_src/`, so copy it into
   `kernel_src/mk_runtime/` unchanged (the gate compares it file by file) and import it from there. Every
   wait carries a deadline. A hand-rolled spin loop fails review.
6. **Weights in place.** Read the framework's weight tensors as they are loaded. A one-time repacked
   copy is allowed only if it is created at first call, keyed by `data_ptr`, and its bytes are reported.
7. **No framework code.** On the candidate leg, calling the layer or any of its modules, `mk_stage_native`
   or the contract's native stage raises. The gate also rejects framework / contract imports, torch used
   for arithmetic, and a device function whose emptied body still passes (the outputs must come from it).

## Read the native kernels first
When `AUTHORING.md` has the section "How the framework computes it" (`OP_SPEC.native_sources`), read
those vLLM / SGLang / aiter / Triton sources before writing: how they lay the data out, how they split
the work over threads, waves and workgroups (a K split, a KV-sequence split and its softmax combine, the
reduction across ranks), the vector widths of their loads, where they use matrix cores. Port that method
to FlyDSL; a first kernel that keeps one thread per output row, or reads a byte at a time, is far off
the native time and each later round has to undo it. Read only: importing or calling them fails the gate.

## Performance view (benchmark_engineer)
Time under CUDA-graph replay of the launcher, with a cache flush between samples (the unittest's
`case ...` lines already do this). Decode widths dominate, so report a secondary geomean over the
decode widths only. Efficiency never relaxes correctness or the shape rules above; there is no
separate stage performance gate. Gates for verify: graph-safe, the derived bound holds, and the shape rules 1–7
above.
