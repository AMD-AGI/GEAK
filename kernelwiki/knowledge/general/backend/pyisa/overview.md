---
title: PyISA (ROCm Super Assembler, `superasm`) — overview and authoring
kind: language
gens: [gfx942, gfx950]
dtypes: [fp32, fp16, bf16, fp8_e4m3_fnuz, fp8_e4m3, int8]
regimes: [both]
status: emerging
updated: 2026-12-21
sources:
  - https://github.com/ROCm/superassembler (tag rel-v0.0.5; README, AGENTS.md, samples/, tests/)
  - GEAK PyISA_kernel_workflow knowledge cards and translator role (2026-11)
  - GEAK PyISA_kernel_workflow docs/multilang_to_pyisa_summary.md, docs/multilang_validation_report.md
---

# PyISA — overview and authoring

## TL;DR
"PyISA" is ROCm Super Assembler (distribution `rocm_superassembler`, import `superasm`, Python >= 3.12): an
AMDGPU ISA macro assembler embedded in Python. A Python builder emits typed CDNA3 (gfx942) or CDNA4 (gfx950)
instructions; `superasm` fills in the `.amdhsa_kernel` descriptor and the kernarg metadata, serializes LLVM AMDHSA
assembly, and `superasm.rtc` assembles it with hiprtc into a code object and launches it. You own every instruction:
`superasm` inserts **no** `s_waitcnt`, `s_barrier` or `s_nop` (CHANGELOG 0.0.5, known issues). Operand types and
encodings are checked when the instruction is emitted, but there is no encoding promotion: a VOPC with an SGPR
`vsrc1` is rejected, use the `_e64` form. Optimization is on [optimization.md](optimization.md), correctness and
debugging on [verification.md](verification.md).

| Use PyISA when | Reach elsewhere when |
|---|---|
| The last 10–50 % over a compiled kernel needs instruction-level control (waits, DPP, MFMA issue, register numbers) | A first correct kernel is enough: [Triton](../triton_amd/overview.md), [FlyDSL](../flydsl/overview.md), [HIP](../hip_cpp/overview.md) |
| Small bandwidth/latency-bound kernels (norms, quant, top-k, GEMV) where launch geometry and memory instructions dominate | Large tiled GEMM/attention with a tuned library path ([CK](../composable_kernel/ck_tile.md), AITER asm) |
| Porting a hand-written `.co` into maintainable, parameterised source | Hand `.s` editing ([raw_asm](../asm_mfma/raw_asm.md)) is shorter for a one-off patch |

## Install and the two runtime modes
Install from the SuperAssembler checkout (pin a release tag; APIs still change): `pip install "<checkout>[rtc]"`.
The `rtc` extra pulls `rocm-bindings-hip`; assembly generation itself needs no GPU.

- **(a) Task Python >= 3.12.** Install `superasm[rtc]` into the task interpreter, then build and launch in process with
  `superasm.rtc.build_utils.build_kernel_func` (returns `(Module, Function)`) or `launch_func`.
- **(b) Older task Python (torch/triton on 3.10 etc.).** Build the `.co` in a separate 3.12 interpreter whose path is
  named by an environment variable (the GEAK tasks use `PY312`), write the code object plus a JSON kernarg layout,
  and load it in the task process with `hipModuleLoadData` / `hipModuleGetFunction` / `hipModuleLaunchKernel` via
  ctypes, packing kernargs into one buffer passed with `HIP_LAUNCH_PARAM_BUFFER_POINTER` on the framework's current
  stream (so CUDA-graph capture works). Rebuild when the builder source is newer than the `.co`.

Either way, **the task's own `scripts/` (build and launch helpers) and its oracle are authoritative**: use them
instead of writing new ones, and use the arch, entry-point signature and stream they expect.

## Kernel skeleton (assembles for gfx942 with `superasm` 0.0.5)
```python
from superasm.gen.cdna3_isa import *            # gfx942; cdna4_isa / CDNA4 for gfx950
from superasm.std.gpr_allocator import sgpr_alloc, vgpr_alloc

WG = 256

@kernel(workgroup_size=WG, enable_tid=VGprWorkItemID.X, enable_bid=SGprWorkGroupID.X)
def scale_f32(func: Function):
    I = CDNA3(func)
    s, v = sgpr_alloc(), vgpr_alloc()
    kargptr = s.alloc(2, align=2); wg_id = s.alloc(); tid = v.alloc()   # ABI registers first
    x_srd, y_srd = s.alloc(4, align=4), s.alloc(4, align=4)
    alpha = s.alloc()
    func.ld_srsrc("x_srd", x_srd, kargptr)       # kernarg order = call order of ld_*/arg_*
    func.ld_srsrc("y_srd", y_srd, kargptr)
    func.ld_int32("alpha_bits", alpha, kargptr)
    I.s_waitcnt(lgkmcnt(0))
    base, off, val = s.alloc(), v.alloc(), v.alloc()
    I.s_mul_i32(base, wg_id, WG * 4)
    I.v_lshlrev_b32(off, 2, tid)
    I.buffer_load_dword(vdst=val, vaddr=off, srsrc=x_srd, soffset=base, offen=1)
    I.s_waitcnt(vmcnt(0))
    I.v_mul_f32(val, alpha, val)
    I.buffer_store_dword(vdata=val, vaddr=off, srsrc=y_srd, soffset=base, offen=1)
    I.s_endpgm()
```
Build without a GPU: `kf = scale_f32()` returns a `KernelFile`; `str(kf)` is the assembly;
`superasm.rtc.build_utils.compile(kf, "scale_f32", arch="gfx942")` returns a `Program` whose `write_code_object(path)`
writes the `.co`. `kf.kernels["scale_f32"].metadata` holds `kernarg_segment_size` and `args` (name/offset/size/kind)
for a ctypes launcher. Launch in process (mode a):
`module, fn = build_kernel_func(scale_f32, arch="gfx942", **build_params)` then
`fn(grid, block, mubuf_host(x_ptr, num_records=nbytes), mubuf_host(y_ptr, num_records=nbytes), ctypes.c_float(alpha), stream=...)`
(`mubuf_host` from `superasm.std.cdna3.mubuf`). Build parameters go as keywords: the positional slots after
the builder are `func_name`, `arch`, `optional_output`. Upstream samples: `samples/cdna3/vector_add_*.py`,
`hwreg.py` (`@kernel_ret`), `fmoe_block_scale_func.py` (large `@kernel`), `samples/cdna4/gemm_tile.py`.

## Rules that decide most first builds
- **ABI registers.** With `enable_bid=X` and `enable_tid=X`: `s[0:1]` = kernarg pointer, `s2` = workgroup id x,
  `v0` = thread id x. Allocate them first so the allocator does not hand them out. `blockDim`/`gridDim` are not in
  registers: bake them in at build time or pass them as kernargs.
- **Kernargs.** `arg_srsrc`/`ld_srsrc` = 16-byte buffer descriptor (V#) by value; `arg_ptr64`/`ld_ptr64` = 8-byte
  `global_buffer`; `ld_int32`/`ld_int64` = by value. Pointers must sit at 8-byte offsets (`padBytes=`). Kernarg names
  that YAML reads as booleans (`y`, `n`, `yes`, `on`, ...) make the assembler fail with "invalid HSA metadata" (reproduced
  with a kernarg named `n`): use `y_ptr`, `n_cols`.
- **Register budget.** Allocators default to 102 SGPR, 256 VGPR, 256 AGPR. The descriptor counts come from the
  **highest register index used**, not from what is live, so scattered hand-picked indices cost occupancy
  (see [occupancy_and_registers](../../optimization/occupancy_and_registers.md)). Free temporaries with `with v.alloc() as t:`.
- **LDS.** `@kernel(lds_size=...)` or `func.set_lds_size(lds.max_allocated)` with `superasm.std.lds_allocator.LdsAllocator`;
  64 KB per workgroup on gfx942, 160 KB on gfx950. The size must cover every phase (epilogue staging too). Any `ds_*`
  instruction, including `ds_swizzle_b32`/`ds_bpermute_b32` that touch no LDS memory, asserts at finalize when the
  kernel declares no LDS.
- **Register slices.** Generated register files slice inclusively (`v[4:5]` = two registers); a Python slice of an
  allocated array is exclusive. 64-bit operands need even-aligned tuples (`align=2`).
- **Float mode.** The descriptor's `amdhsa_float_denorm_mode_32` defaults to 0 (flush); Triton and hipcc code objects
  use 3. Set `func.codeobject["amdhsa_kernel"]["amdhsa_float_denorm_mode_32"] = 3` inside the builder when results
  must match bit for bit.
- **Wave64, workgroup size.** CDNA waves are 64 lanes; keep `workgroup_size` a multiple of 64 and 1-D unless the
  algorithm needs more. One wave per row is the default for rows up to a few thousand elements.

## Translating from HIP, Triton, FlyDSL, Gluon or a `.co`
Write the simplest correct kernel first, judged against the frozen source kernel through the task's oracle. Dump
the **source kernel's ISA** and copy its numeric recipe before optimizing:

| Source | Get its ISA | Watch for |
|---|---|---|
| HIP (torch extension) | `roc-obj -d` on the built extension `.so` | IEEE `/` and `sqrtf` are multi-instruction sequences, not bare `v_rcp_f32`/`v_sqrt_f32`; `-ffp-contract=fast` FMAs; null-stream launches |
| Triton / Gluon | the `.amdgcn` in the Triton cache, or `compiled.asm["amdgcn"]` | contraction to `v_fma_f32`, bf16 RNE conversion, masked loads; Gluon's `BlockedLayout` is the element-to-lane map to reproduce |
| FlyDSL | `FLYDSL_DUMP_IR=1` (cache off) final ISA | buffer loads with V# bounds (OOB reads 0), `exp2`/`rcp` map to `v_exp_f32`/`v_rcp_f32` |
| Hand-written `.co` | disassembly + host launch code | kernarg layout from the notes, descriptor float mode, tie rules of selections; write structured code, never copy instruction bytes |

Map `__shfl_*` to DPP / `ds_swizzle_b32` / `ds_bpermute_b32` (edge lanes differ, see [verification.md](verification.md)),
`__syncthreads()` to `s_waitcnt` then `s_barrier`, dynamic shared memory to a static LDS size with a host check, and
host-side shape dispatch to one builder (or build parameter set) per path plus the same dispatch in the wrapper,
raising for shapes not covered. Ops that allocate their output map to an entry point that writes the caller's buffer.

Evidence: in GEAK's multi-language validation (MI300X, gfx942; docs/multilang_to_pyisa_summary.md), workflow-authored
PyISA ports of 10 kernels from Triton, HIP, FlyDSL, Gluon and AITER `.co` all passed their oracles (6 bit-exact) and
were faster in device time than the frozen sources, ×1.17–×5.26 (n = 1 run each; GEAK measurement, not reproduced here).

## Related
[asm_mfma overview](../asm_mfma/overview.md) · [MFMA intrinsics](../asm_mfma/mfma_intrinsics.md) ·
[register allocation](../asm_mfma/register_alloc.md) · [CDNA4 ISA notes](../../hardware/cdna4_mi350/isa_notes.md) ·
[wavefront / VGPR / AGPR](../../hardware/shared/wavefront_simd_vgpr_agpr.md)
