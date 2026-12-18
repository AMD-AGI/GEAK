# AsmEvo — Setup addendum (Director)

Setup is fail-closed and deterministic (`asm_preprocess.sh`):

0. `<GEAK>/perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only` must print `KERNCAP_READY=1`
   (the one kerncap shared with the kernel_workflow binary/asm lane).
1. `binary`: recover `kernel.s` from K0 (`.co`/`.hsaco`) with a symbolic CFG and an S0
   byte-exact round-trip gate. `asm`: assemble the given `kernel.s`; it must round-trip
   to the captured `kernel.hsaco`.
2. The capture must be complete (`capture_complete`, `dispatch.json`, `kernarg.bin`,
   `kernel.hsaco`, `memory_regions.json`, `memory/`); `ref.co := capture/kernel.hsaco`,
   byte-identical to K0. No capture → abort. There is no synthetic-input fallback.
3. Materialize `generated_persistent_harness/` (cmake build, no GPU launch).

Stdout ends with `GEAK_ASM_*` records and `GEAK_ASM_BASELINE_FROZEN=1`; anything else is
a Setup failure. git tracks `kernel.s` (and `meta.json`) only; build products, the
harness, `ref.co`, and `realcap_*`/screening reports are ignored.
