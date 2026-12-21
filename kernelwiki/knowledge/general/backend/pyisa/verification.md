---
title: PyISA (`superasm`) — verification, static checks and debugging
kind: language
gens: [gfx942, gfx950]
regimes: [both]
status: emerging
updated: 2026-12-21
sources:
  - https://github.com/ROCm/superassembler (tag rel-v0.0.5; README, AGENTS.md, CHANGELOG.md, tests/test_hazards.py, samples/cdna4/hazard.py)
  - GEAK PyISA_kernel_workflow knowledge cards (verify, pitfalls, debugging, 2026-11)
---

# PyISA — verification and debugging

Authoring: [overview.md](overview.md). Speed: [optimization.md](optimization.md).

## Correctness contract
- The **task's oracle** decides, comparing outputs with the frozen source kernel on its cases. Never judge by
  `.s`/`.co` equality. Tolerances come from the task (fp32 often `allclose`, integer/index exact, some tasks bit-exact).
- Poison output buffers before each correctness run (NaN or a pattern) on both sides: zero-initialised outputs hide
  "the kernel wrote nothing". Repeat calls with mutated inputs must rewrite the outputs; graph replays must keep
  writing. No caching between calls, nothing that relies on regularities of the test data.
- Order: tiny shape with a known answer (e.g. `arange` input) → all oracle cases → random seeds → only then timing.
- Bit-exactness needs the source's recipe: same descriptor float mode (`amdhsa_float_denorm_mode_32`, round mode;
  read a `.co`'s with `llvm-readelf --notes`), same FMA contraction, same IEEE division/sqrt sequence, same hardware
  transcendental (`v_exp_f32`, `v_rcp_f32`), same tie rule in selections (`v_cmp_gt` keeps the earlier element,
  `v_cmp_ge` the later) and the same scan order.
- See also [correctness gates](../../expert_recipes/tuning/tuning-core/correctness_gates.md) and
  [engagement verification](../../profile_bottleneck/engagement_verification.md).

## Static checks without a GPU
1. **Build without `python -O`.** `superasm` validates operand types, register ownership, tuple alignment and LDS use
   with assertions; `-O` removes them. Switches (default `__debug__` unless noted):
   `SUPERASM_ENFORCE_GPR_TUPLE_ALIGNMENT` (default true), `SUPERASM_VALIDATE_KERNEL_ARGUMENTS` (launch arguments vs
   metadata), `SUPERASM_VALIDATE_LDS_ALLOCATED` (any `ds_*` or LDS buffer load with no LDS declared),
   `SUPERASM_ALLOCATION_TRACKER_VALIDATE_ACCESS` (`KernelTracker`).
2. **Assemble for the target arch.** `superasm.rtc.build_utils.compile(kf, name, arch="gfx942"|"gfx950")` runs hiprtc
   and raises `RuntimeError` with the assembler log. It catches what the Python layer lets through, e.g. a literal in
   a gfx942 VOP3 (`v_med3_f32 v1, v1, -224.0, 224.0` → "literal operands are not supported": put the constant in an
   SGPR/VGPR), two constant-bus reads in one instruction, kernarg names YAML reads as booleans ("invalid HSA metadata").
3. **Read what was built.** `llvm-objdump -d --mcpu=<arch>` on the `.co`, `llvm-readelf --notes` for kernarg
   offsets/sizes, `.vgpr_count`, `.sgpr_count`, LDS size. Compare the kernarg layout with what the launcher packs.
4. **Task checkers.** If the task's `scripts/` ships a static checker (hazards, waitcnt races, budgets), run it in its
   failing mode before committing and fix every error.

## Hazards: `superasm` inserts no `s_nop`
`s_nop N` gives N + 1 wait states. Requirements measured or taken from the spec/LLVM by upstream
`tests/test_hazards.py` (wait states needed between the two instructions):

| First instruction → second | gfx942 | gfx950 |
|---|---|---|
| VALU writes VGPR → `v_readlane`/`v_readfirstlane` reads it | 1 | 1 |
| VALU writes VGPR → DPP reads it as src0 | 2 | 2 |
| VALU writes EXEC → DPP | 5 | 5 |
| VALU writes SGPR (e.g. `v_readfirstlane`) → VMEM uses it as address/base | 5 | 5 |
| VALU writes VCC → `v_div_fmas` | 4 | 4 |
| `v_cmpx` → `v_readfirstlane` | 4 | 4 |
| Trans op (`v_rcp_f32`, `v_exp_f32`) → VALU reads result | 1 | 3 (samples/cdna4/hazard.py) |
| VALU writes VGPR → MFMA reads it | 2 | 2 |
| 4-pass XDL MFMA (e.g. 16x16x16 f16/bf16) → VALU, `v_accvgpr_read` or VMEM reads result | 7 | 8 |
| 2-pass XDL → same XDL reads exactly the same VGPRs as SrcC | 2 | 2 |
| `buffer/global_store_dwordx3/x4` → VALU overwrites the store data | 2 | 2 |

The table lists a subset; `tests/test_hazards.py` documents each case with its source ("spec", "LLVM", "assumed").
GEAK runs on MI300X saw the hazard as real data corruption: `v_readfirstlane` of a just-written VGPR returned
garbage, a VALU-written SGPR used as a load base read the old buffer or faulted, and a second accumulating MFMA
without wait states lost the first one's result in every lane.

## `s_waitcnt` rules
- Wait `lgkmcnt(0)` before using any SGPR filled by `s_load_*` (scalar loads can finish out of order), and before
  reading `ds_*` results unless you count exactly.
- `vmcnt(N)` counts loads and stores together, in issue order: waiting for a load also waits for older stores.
- LDS written by one wave and read by another needs `s_waitcnt lgkmcnt(0)` then `s_barrier`; a wait alone is not
  enough (samples/cdna4/hazard.py).
- A branch that skips issuing later loads changes the count; re-derive N on every path or drain with `vmcnt(0)`.

## Launch-side checks
With `SUPERASM_VALIDATE_KERNEL_ARGUMENTS` on, `superasm.rtc.program.Function.call` checks argument count, pointer vs
by-value kind, per-argument size, 8-byte pointer offsets and total kernarg size. Pass scalars as ctypes values
(`ctypes.c_uint32`, `ctypes.c_float`), descriptors from `mubuf_host(...)`, and `global_buffer` pointers as
`hip.hipDeviceptr_t(ptr)` (from `superasm.rtc.hip_utils`); a bare `int` or `ctypes.c_void_p` fails the pointer-kind
check. A wrong order or padding in a hand-written ctypes launcher (mode b) is invisible to this check: generate the
packing from the build's metadata.

## Symptom → first suspect
| Symptom | Check |
|---|---|
| Build fails in hiprtc | Assembler log: VOP3 literal, constant bus, arch mismatch, YAML kernarg name |
| `AssertionError` while building | Operand kind/alignment, freed register reused, `ds_*` with no LDS size |
| Stale or random values in some lanes | Missing wait states (table above) or a too-small `s_waitcnt` |
| Illegal memory access | VALU-written SGPR used as a base too early; a register no path writes (dropped in a refactor); an SGPR the descriptor does not initialise; raw `global_load` past a tail |
| Output untouched | Poisoned output still present: EXEC empty, grid/offset wrong, kernarg order |
| Last wave or epilogue corrupt | LDS size smaller than the epilogue staging area |
| Off by one ulp | Float mode, contraction, IEEE division/sqrt sequence, bf16 rounding |
| Hang | Missing `s_endpgm`, a barrier not reached by every wave, a wait that never completes |
| fp8 values wrong | FNUZ (gfx942) vs OCP (gfx950) formats; [dtype numerics](../../hardware/shared/dtype_numerics.md) |
| Translation differs at group edges | `__shfl_down(v, off, width)` keeps a lane's own value outside its group; DPP with `bound_ctrl` writes 0 and `row_shr` never crosses a 16-lane row |
| Sub-dword results clobbered | `v_cvt_pk_fp8_f32 ... op_sel`, `_d16` loads and similar write part of a register and keep the rest: both halves belong in one register |

## Debugging tools
- **Debug stores:** copy the builder to scratch, store intermediates to a debug buffer indexed by global thread id.
- **DWARF + ROCgdb:** `@kernel(dbg_options=DbgOptions.EmitDwarfDebugLineInfo)` maps each instruction to its Python
  line; upstream `debug.py` attaches debugpy and ROCgdb to the same process.
- **No hardware:** the upstream README runs launch scripts on ROCm's `mirage` emulator (`--profile mi300x` / `mi350x`,
  `--gdb`); launch only a few workgroups.
- **Ablation for bit-exactness:** change one recipe element at a time and confirm the oracle notices before trusting a
  pass.
- Cross-language ISA pitfalls: [asm_mfma pitfalls](../asm_mfma/pitfalls.md), [HIP pitfalls](../hip_cpp/pitfalls.md).
