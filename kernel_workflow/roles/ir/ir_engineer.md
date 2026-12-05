# IR overlay — Engineer / Deep Engineer (ir_engineer)

Applies when `TARGET_LANGUAGE` is `ir`. Where this conflicts with `engineer.md` / `deep_engineer.md`,
this file wins. `IR=$SKILL_DIR/ir`.

## Workspace
After creating your private workspace, give it a git baseline (the copy carries no `.git`; `.gitignore`
tracks only `kernel.ir` / `kernel.src`):
```bash
cd $KERNEL_PATH && export GIT_PAGER=cat GIT_TERMINAL_PROMPT=0 GIT_EDITOR=true
git init -q && git -c user.email=e@w -c user.name=e add -A && git -c user.email=e@w -c user.name=e commit -qm base
```
Edit only `kernel.ir` (its tier depends on `meta.json` `ir_lang`; see "Languages" below). Save the patch
with `git diff > $OUTPUT_DIR/best_patch.diff`.

## Read first
- `$IR/knowledge/ir_skill.md` — the IR loop, signal routing, generated-ASM evidence, architecture gates.
- `$IR/knowledge/ir_diagnostics.md` — IR signal → IR edit decision tree. Start here.
- `$IR/knowledge/ir_optimization.md` — the TTGIR lever playbook; `ir_foundations.md` — tiers and the
  re-lowering round trip.
- `$IR/knowledge/layout_pipeline_scheduling.md` and `gfx942_gfx950_gates.md` before changing shared
  layouts, prefetch or scheduling (gfx942: 32 LDS banks, 64 KiB LDS/CU; gfx950 recipes do not port).
- `$IR/knowledge/ir_static_feedback_playbook.md` + `ir_anti_patterns.yaml` — how to read
  `ir_static_feedback.json`; check them before repeating a failed direction.

Triton/Gluon: the input TTGIR is the output of the default Triton pipeline. SSA renaming, reordering independent ops
or attribute churn the backend re-canonicalizes is a no-op and is rejected by the static gate. Spend the
attempt on a transform the compiler did not make: remove `convert_layout` round trips, change MFMA /
dot-operand layouts (`kWidth`), shared-memory swizzle / `local_alloc` shape, global/local prefetch and
software-pipeline order, `amdg.buffer_load` cache modifiers / vector width, `rocdl.sched.barrier` /
`rocdl.s.setprio` scheduling hints.

## Hard constraints
- The kernel signature (`tt.func` arguments), symbol name and the module attributes
  `ttg.num-warps` / `ttg.threads-per-warp` / `ttg.target` are frozen: the candidate is launched with K0's
  captured kernarg buffer and grid (the build fails with `abi_mismatch` otherwise). Re-lowering always
  uses `meta.triton_options` (`num_warps`, `num_stages`, `waves_per_eu`, `matrix_instr_nonkdim`, `kpack`).
- LDS is dynamic in Triton: the capture grants exactly `group_segment_size` bytes (`capture/dispatch.json`).
  A candidate whose shared-memory need exceeds it fails the build. Deeper multi-buffering must fit.
- The edited TTGIR must pass the Triton verifier (a parse/verify error is a build failure, never a win).

## Loop (one logical transform at a time)
1. `bash $IR/scripts/ir_verify.sh . --build-only ./candidate.co` (no GPU). Then read
   `ir_static_feedback.json` and `candidate.s`. Before each non-trivial edit write down the expected
   lowering delta (`v_mfma`, `ds_read`/`ds_write` width, `buffer_load` count/width, `s_barrier`,
   `s_waitcnt`, VGPR, `; Occupancy:`, spills) and check it against the feedback. `static_reject`
   (`lowering_noop`) means the edit did not reach the machine code: treat that scope as dead, but do not
   mark the whole tactic exhausted if other targets remain (`direction_verdict=partial_failed|subnoise`,
   list `remaining_targets`).
2. CORRECTNESS via gpu_lock (COMMANDMENT). A large speedup from one edit is almost always dropped work:
   broken code is always fast.
3. FULL_BENCHMARK via gpu_lock (paired screening vs K0). Do not run `--formal`; Verify does.

## Return (engineer.md schema, plus)
`speedup_geomean` = `speedup_arithmetic` = the screening `GEAK_RESULT_SPEEDUP`; one `per_case` row
(`optimized_ms = baseline_ms / speedup`). Add `expected_lowering_delta`, `observed_lowering_delta`
(from `ir_static_feedback.json`: `isa.counts_delta`, `resources.delta`, `risk_flags`,
`known_pattern_flags`) and `static_gate` (allow/reject). Report which TTGIR region you changed and which
similar sites remain.

## Languages (`meta.json`: `ir_lang`, `lang`, `ir_tier`, `source_lang`)
- **Triton** (`ir_lang=triton`, `ir_tier=ttgir`): everything above.
- **Gluon** (`ir_lang=gluon`, `lang=triton`, `source_lang=gluon`): TTGIR produced from explicit Gluon
  layouts; edit it exactly like Triton TTGIR (same verifier, options, LDS budget). `num_stages` has no
  effect (the overlap is authored in the TTGIR); never add AMDGPU BlockPingpong scheduling.
  Notes: `$IR/knowledge/languages/gluon_multilevel_notes.md`.
- **HIP** (`ir_lang=hip`, `ir_tier=llvm`): `kernel.ir` is the device LLVM IR of the WHOLE translation unit
  (task build flags; ~12 MB / 300+ functions for wvSplitK). Only the captured kernel `meta.kernel` (mangled)
  is replayed and timed; `meta.kernel_ir_lines` = its `define … {` .. `}` lines and `kernel.focus.ll` is a
  read-only copy of it. Never `cat` / fully read `kernel.ir`: use `sed -n 'A,Bp'`, `grep -n`. Edit that
  function and only the helpers it calls (an edit elsewhere cannot change the timed kernel; the static gate
  rejects it as `lowering_noop`, because ISA feedback is scoped to `meta.kernel`). `uselistorder` lines
  only pin register-allocation tie-breaks: keep them, or delete the ones of the function you edit (the
  build falls back to dropping all of them if they no longer parse; the unedited baseline never needs that).
  Levers: `fast`/`contract`/`reassoc` flags on FP ops (only where the byte-exact oracle still holds),
  explicit vector loads/stores (`<8 x bfloat>`, `align`), `!llvm.loop` metadata (unroll counts),
  `amdgpu-waves-per-eu` / `amdgpu-flat-work-group-size` function attributes, LDS staging and
  `llvm.amdgcn.s.waitcnt`/`sched.barrier`/`s.setprio` intrinsics. The kernel signature and LDS declared in
  the KD are part of the ABI/launch: keep the signature. Notes: `$IR/knowledge/languages/hip_ir_notes.md`.
- **FlyDSL** (`ir_lang=flydsl`, `ir_tier=llvm_mlir`): `kernel.ir` is the LLVM-dialect MLIR module right
  before `gpu-module-to-binary` (`gpu.module` with the `llvm.func` kernel `<name>_<n>`, `rocdl.*` /
  `llvm.intr.*` ops) plus the host launcher. It is rebuilt with FlyDSL's own MLIR — ROCm `opt`/`llc`
  cannot parse FlyDSL's LLVM, so never validate with them; `ir_verify.sh --build-only` is the check.
  Edit LLVM-dialect ops (Fly-level ops are already lowered): `rocdl.raw.ptr.buffer.load/store` width,
  MFMA intrinsics, loop structure (`llvm.br`/`llvm.cond_br` blocks), vectorized `llvm.load/store`,
  `rocdl.sched.barrier`. Do not change the kernel signature or the launcher's `gpu.launch_func`;
  dynamic LDS (`@__dynamic_shared_*`, launcher `dynamic_shared_memory_size`) must stay ≤ the captured
  `group_segment_size` (the build fails otherwise). Notes: `$IR/knowledge/languages/flydsl_multilevel_notes.md`.

