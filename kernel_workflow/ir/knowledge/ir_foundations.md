# IR foundations — tiers, the round-trip, and why IR editing is coarser-but-safer

## The compilation tiers (where `kernel.ir` sits)

```
HIP:     .hip  --amdclang -emit-llvm-->  kernel.ll (LLVM IR)  --llc-->  .s (AMDGCN)  --llvm-mc+ld.lld-->  .co
                                          ^^^^^^^^^^ edit target (HIP)              ^^^^ asm lane edits here
Triton:  @jit  --frontend-->  ttir  --ttgir-->  kernel.ttgir  --make_llir-->  llir  --make_amdgcn-->  .s  --make_hsaco-->  .co (hsaco)
                                                ^^^^^^^^^^^^^ edit target (Triton)
```

- **LLVM IR (`kernel.ll`)** — typed SSA, target triple + datalayout, `amdgpu_kernel`
  functions. Arithmetic, vectorization, intrinsics, and loop metadata are explicit and
  editable; register allocation / scheduling / the kernel descriptor are still the
  backend's job (`llc`).
- **Triton GPU IR (`kernel.ttgir`)** — tensor ops carrying **layouts** (`#blocked`,
  `#mma`, …), `num-warps`/`num-stages` attributes, and `convert_layout` / `local_alloc`
  (LDS) ops. This is the tier where Triton's pipelining and layout decisions live.

## The recompile round-trip (what the harness does every run)

- **HIP**: `kernel.ir` (`.ll`) → `llc -mtriple=amdgcn-amd-amdhsa -mcpu=<arch> -O3
  -filetype=asm` → `candidate.s` → `llvm-mc` + `ld.lld -shared` → `candidate.co`. The
  `.s → .co` link step is the **same** `co2s.toolchain` the asm lane uses (`kernel_workflow/asm/backend`).
- **Triton**: `triton.compile(IRSource(kernel.ttgir), target=hip:<arch>)` continues the
  backend pipeline `make_llir → make_amdgcn → make_hsaco`, yielding a live
  `CompiledKernel` whose `asm['hsaco']` is `candidate.co` and `asm['amdgcn']` is
  `candidate.s`. `TRITON_ALWAYS_COMPILE=1` is pinned so an edited TTGIR is never served
  from a stale cache key.

## Why IR editing is coarser — but safer — than asm editing

- **Coarser**: you can't place a single instruction or hand-schedule `s_waitcnt`; you
  express *intent* (vectorize, contract, pipeline, pick a layout) and the backend
  realizes it. A one-line IR change can ripple across the whole emitted `.s`.
- **Safer**: because `llc` / Triton re-emit the kernel descriptor, register allocation,
  and waitcnts, you never desync VGPR/SGPR counts or drain counters by hand. An invalid
  edit fails the **build** (`build error: …`) instead of silently mis-executing — so the
  failure mode is loud, not a wrong-but-fast trap.

## The oracle (GEAK: kerncap only)

The only oracle is a real kerncap capture of one dispatch: `ir_verify.sh` replays K0
(`capture/kernel.hsaco`) and `candidate.co` on the captured kernarg + device memory through
the generated-persistent harness (shared with the ASM lane). The `triton_source` / `diff`
oracles are disabled; no capture means no verification.

> "Broken code is always fast": no benchmark number counts until the selected oracle says `OK`.
