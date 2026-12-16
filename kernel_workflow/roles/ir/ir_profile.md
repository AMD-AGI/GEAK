# IR overlay — Profile Engineer (ir_profile)

Applies when `TARGET_LANGUAGE` is `ir`; replaces steps 1–5 of `profile_engineer.md`.
Profiling is static: no GPU, no rocprof / metrix / linex. `IR=$SKILL_DIR/ir`, `ASM=$SKILL_DIR/asm`.

1. Build the current `kernel.ir` (no GPU): `cd $WORKSPACE && bash $IR/scripts/ir_verify.sh . --build-only
   /tmp/ir_profile_$$.co`. On the unedited baseline this leaves `candidate.s` = `ref.s`.
2. IR + lowered vector (Triton/Gluon; for HIP/FlyDSL use `ir_static_feedback.json` only — `ir_probe`
   has no parser for them):
   `PYTHONPATH=$IR/backend python3 $IR/backend/ir_probe.py combine --high kernel.ir --amdgcn candidate.s
   --lang triton --high-tier ttgir` (layouts, `convert_layout`, `num_warps`, MFMA use, VGPR/SGPR/spill).
   `ir_static_feedback.json` (written by the build) gives TTGIR op counts (`tt_dot`, `convert_layout`,
   `local_load/store/alloc`, `amdg_buffer_load/store`, barriers, `scf_for`), ISA counts and resources.
3. Machine-level view with the ASM lane's tool directly on the compiler assembly (it accepts the
   compiler-annotated kernel label `k: ; @k` and ends the kernel at `.Lfunc_end`/`.size`):
   ```bash
   PYTHONPATH=$ASM/backend python3 $ASM/backend/asm_static_profile.py candidate.s --meta meta.json \
     -o $EVAL_DIR/ir_static_profile[_rN].json
   ```
   `meta.kernel` selects the kernel inside a multi-kernel `.s` (HIP: the compiler `.s` of the whole TU,
   ~10 MB — the profile, the hot loop and the resources are those of the captured kernel only; never read
   the whole file). FlyDSL `candidate.s` is FlyDSL's own ISA serialization of the single kernel.
   Use its instruction classes and the innermost hot loop (lines, waitcnt density, MFMA spacing).
   Occupancy: valid for HIP (static LDS in the KD; VGPRs = `next_free_vgpr`, i.e. arch VGPR + AGPR).
   NOT valid where LDS is dynamic (Triton/Gluon always, FlyDSL when the KD fixed size is 0): take VGPRs
   from `ir_static_feedback.json`, occupancy from the `; Occupancy:` line (Triton) and LDS from
   `capture/dispatch.json` `group_segment_size`.
4. Map the findings to IR levers (Triton/Gluon: `$IR/knowledge/ir_diagnostics.md`, `ir_optimization.md`;
   HIP/FlyDSL: the language sections of `roles/ir/ir_engineer.md` and `$IR/knowledge/languages/`), and
   name the IR ops each lever edits (line numbers in `kernel.ir`; HIP: inside `meta.kernel_ir_lines`). Write `EVAL_DIR/profiling_summary.md`
   (reprofile: `round_N_shift_analysis.md` comparing with the previous JSON). The dispatch count is 1.

Return the `profile_engineer.md` JSON with `profiler_used:"ir_static"`, `bottleneck` = the family,
`dispatch_count: 1`, `key_metrics` = counts/resources/occupancy, and `top_opportunities` each naming the
IR region and the expected lowering delta.
