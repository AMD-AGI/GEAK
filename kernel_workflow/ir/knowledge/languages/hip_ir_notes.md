---
title: HIP device LLVM IR in the GEAK IR lane — route, alignment, editing rules
kind: language
gens: [gfx942]
status: measured
---

# HIP LLVM IR (`ir_lang=hip`, `ir_tier=llvm`)

Sources: PerfSkills-avo@35193b4 `ir-workflow/backend/hip_task_build.py`, `roles/ir_engineer_addendum.md`
(538ca5b), GEAK design `ir_multilang_design.md` §3.1, measured on `wvSplitK` c2.

## Route
- Input: a GEAK torch-extension task (`config.yaml` `task_type: hip2hip`, `source_file_path[0]` = `.cu`).
  The task is copied (without `build/`) into a digest-keyed cache (`ML_HIP_TASK_CACHE`, default
  `<work>/../hip_task_cache/<task>-<sha16>`), built with the task's own `compile_command`, and the device
  compile command is read from `build/build.ninja` (`nvcc` + `cuda_cflags`). Re-running it with
  `--offload-device-only -emit-llvm -S -Xclang -emit-llvm-uselists` gives `kernel.ir`: the whole TU
  (wvSplitK: 12 MB, 342 functions; first build ~2 min, later Setups reuse the cache).
- The kerncap driver (`ir/drivers/hip_task_driver.py`) loads the extension from the same copy, so
  `__FILE__` strings in `.rodata` match.
- Rebuild: `llc -O3` → `llvm-mc` assemble → `ld.lld` (≈10 s for the whole TU). Use-list order directives
  make `llc` reproduce hipcc's ISA exactly; inline-asm ones never parse and are dropped. If an edit breaks
  the others, the build drops all of them (`candidate.co.asm.json` `uselistorder: all_stripped`) — allowed
  for edits, rejected for the unedited baseline (`rebuild_not_faithful`).
- Alignment: hipcc embeds a per-compile `__hip_cuid_*` symbol, so the rebuilt object never matches the
  capture byte for byte; `.text/.rodata/.note` equality is the criterion, after which the capture becomes
  `ref.co` (`specialization_status=realigned`). Different compile flags → `oracle_capture_mismatch`.
- Kernel binding: `kernel_name` in `ir_capture.json` is a demangled prefix (`wvSplitK_hf_`); kerncap's
  first matching dispatch decides the instantiation (c2 → `wvSplitK_hf_sml_<bf16,64,1,16,8,4,2>`), and
  `meta.kernel` becomes its mangled symbol, `meta.kernel_ir_lines` its `define … }` lines.

## Editing rules
- Read only `kernel.focus.ll` (read-only copy of the captured function) or `sed -n` ranges of `kernel.ir`.
- Edit the captured function and the helpers it calls. Static feedback is scoped to `meta.kernel`
  (ISA counts, VGPR/LDS of that kernel): editing another kernel is a `lowering_noop`.
- Keep the signature (kernarg ABI is checked) and the LDS layout within the KD's static size (the replay
  allocates the KD's `group_segment_fixed_size`; the dispatch packet size is taken as a floor).
- `next_free_vgpr` counts arch VGPRs + AGPRs (`accum_offset`): occupancy uses the total
  (wvSplitK_hf_sml: 68 + 29 = 97 → 4 waves/SIMD, 64 KiB LDS → 1 workgroup/CU).
- Levers: vector width / alignment of global loads, `!llvm.loop` unroll metadata, fast-math flags only where
  the byte-exact oracle can hold, function attributes (`amdgpu-waves-per-eu`), scheduling intrinsics
  (`llvm.amdgcn.sched.barrier`, `s.setprio`), LDS staging.
- The timed kernel is tiny (~17 µs). The formal certifies it (A/A-calibrated median/p5 spread check):
  measured `accepted` 1.115x and 1.036x; gains below the ≈1.1 % margin floor end `no_significant_gain`.
