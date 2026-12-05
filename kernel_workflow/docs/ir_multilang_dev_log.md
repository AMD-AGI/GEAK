# IR multi-language (Triton / Gluon / HIP / FlyDSL) — dev log

Design: `ir_multilang_design.md`; implementation guide: `ir_multilang_dev_guide.md`.
Branch `geak_ir_asm_binary`. Container `avo-kernel-001` (root), ROCm 7.2, MI300X gfx942, Triton 3.6.0,
torch 2.9.1; `/opt/venv` has flydsl 0.1.5, the private flydsl 0.2.2 is used via `PYTHONPATH` only.
Upstream: `PerfSkills-avo@35193b4` (read-only). GPUs 0–3 only, through `gpu_lock.sh`.
Run dirs: `/home/liuji/GEAK_lowlevel_dev/ir_test_runs/<milestone>/`, tasks in `ir_test_tasks/`.

Notation: `G=GEAK`, `R=ir_test_runs`, `L=$G/kernel_workflow/scripts/gpu_lock.sh`,
`KPY=$G/tools/kerncap/.venv/bin/python3`.

## Step 0 — guide (DONE)
`ir_multilang_dev_guide.md` written from the design + upstream diffs + GEAK code; committed with the
design doc (`d9286dcf`). Finding while reading: GEAK `ir/backend` (except `geak_ir_harness.py`) and
`asm/backend/{geak_asm_harness,hotwindow}.py` are byte-identical to upstream base `5304212`, so the
upstream hunks apply mechanically; only `geak_ir_harness.py` needs a hand merge.

## M0 — upstream sync (DONE)

What was done (hunk by hunk, `git show <sha> -- <path> | patch -p3`):
- `asm/backend/geak_asm_harness.py`: `0d91d62` (`_elf_text`, `_baseline_capture_mismatch`; `main()` fails
  `rebuild_not_faithful`, rc 2, when `ref.co` `.text` ≠ capture `kernel.hsaco`), `7d1f19f` (sub-tolerance
  slot-bias drift charged at d/2).
- `asm/backend/hotwindow.py`: `29794ce` (`_kernel_span` accepts `k: ; @k`, ends at `.Lfunc_end`/`.size`).
  This is the `asm_static_profile.py` kernel-label fix: it resolves the span through `hotwindow`, so
  `asm_static_profile.py candidate.s` now works on raw Triton/compiler `.s` (checked on the phase-1 `ref.s`).
  `roles/ir/ir_profile.md`: the `sed` comment-strip workaround removed.
- `asm/backend/tests/test_realcap_paired.py` (port of `35193b4`, minus the one test that needs
  `compare_hsaco_backend_variance`, which GEAK does not ship) and `test_hotspot_kernel_regex.py`
  (`KernelSpanTest` + `BaselineCaptureGuardTest` only; `KernelRegexTest` tests `hotspot.py`, not in GEAK).
- `tools/kerncap/kerncap/pair_harness.py`: `377a8bb` only (deviation D1 below). kerncap reinstalled
  non-editable by `ensure_kerncap.sh` (stamp changed; installed `pair_harness.py` == source; `share/`
  assets unchanged — `pair_harness.py` is not one of them).
- `ir/backend/capture_provider.py`: `377a8bb`+`41651db` (`_link_or_copy` at module top, `copy_function`
  in `_copy_to_durable`), `d90ead2` (`_TTGIR_RELOWER_EXTRA`, `relower_extra_options`, used in
  `align_triton_specialization`).
- `ir/backend/geak_ir_preprocess.py`: `d90ead2` (`_relower_options` replays `schedule_hint`,
  `enable_fp_fusion`, `allow_flush_denorm`, `num_ctas`, `launch_cooperative_grid`).
- `ir/backend/geak_ir_harness.py`: `d90ead2` merged (`_rebuild_fidelity_error`; called after the GEAK
  ABI check, before the static gate → `rebuild_not_faithful`, rc 2). GEAK `_check_dynamic_lds`,
  `kernarg_abi`/`abi_mismatch` kept.
- `ir/backend/tests/test_relower_extra.py` (port) + GEAK `TestRebuildFidelity` in `test_build_route.py`.
- `ir/scripts/ir_verify.sh --build-only` (the Setup identity smoke) runs the same fidelity check.

Deviations
- **D1** upstream `41651db` moved `_link_or_copy` *into the generated runner template string* of
  `pair_harness.py`, so `generate_pair_harness(capture_mode="copy")` would raise `NameError`. GEAK keeps
  `377a8bb`'s module-level helper (as `41651db` did correctly for `capture_provider.py`).
- **D2** `d90ead2`'s `_rebuild_fidelity_error` imports `hip_isa_equal` from `capture_provider`, which upstream
  added earlier in `922452f` (HIP route). Without it the check silently passes (`except: return ""`), so
  `_HIP_ISA_SECTIONS` / `elf_sections` / `hip_isa_equal` (verbatim from `35193b4`) were ported in M0 already.

Commands / results (test S)
```
cd $G/kernel_workflow/asm/backend && $KPY -m pytest tests -q                                   # 29 passed
cd $G/kernel_workflow/ir/backend && PYTHONPATH=$PWD:$PWD/../../asm/backend $KPY -m pytest tests -q  # 66 passed
bash $G/tools/kerncap/ensure_kerncap.sh --check-only                                           # KERNCAP_READY=1
# ASM identity (patch route), same inputs as phase-1 T7
bash asm_preprocess.sh $S/asm_task/_gemm_a16_w16_kernel.co $R/m0/asm_ws --capture $S/capture_artifact/capture
cd $R/m0/asm_ws && ASM_ROUTE=patch bash $L 0 bash asm_verify.sh . --formal
# IR phase-1 identity
bash ir_preprocess.sh ir_test_tasks/_gemm_a16_w16_kernel $R/m0/ir_ws      # aligned, FROZEN=1
bash ir_verify.sh $R/m0/ir_ws --build-only /tmp/m0_ir_id.co               # OK (faithful)
cd $R/m0/ir_ws && bash $L <gpu> bash ir_verify.sh . --formal
```
| formal | GPU | correctness | status | speedup | CI95 | A/A noise | slot-bias drift → margin (d/2) |
|---|---|---|---|---|---|---|---|
| ASM patch identity | 0 | pass | no_significant_gain | 1.00013 | [0.99917, 1.00075] ∋ 1 | [0.99906, 1.00011] | 0.00029 → 0.00014 |
| IR phase-1 identity | 0 | pass | no_significant_gain | 1.00013 | [0.99956, 1.00092] ∋ 1 | [0.99863, 1.00043] | 0.00012 → 0.00006 |
A/A calibration passed in both. The stricter margin does not break identity. `GEAK_IR_TRITON_OPTIONS` now
also lists the extra post-TTGIR options (`schedule_hint: "none"`, `enable_fp_fusion: true`, …).
IR formal attempts on GPU 1 (`live_busy 6%`, then `fclk drift 500 MHz`) and GPU 2 (`fclk drift 250 MHz`)
failed closed in the GPU-health preflight (`infrastructure_unhealthy`, the phase-1 open issue); no gate was
relaxed. (A first IR run overlapped with M1 edits of the backend; the IR S result above was re-run on a
clean M0 tree.)
