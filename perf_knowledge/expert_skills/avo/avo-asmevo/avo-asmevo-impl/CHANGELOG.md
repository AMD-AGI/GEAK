# AsmEvo (`avo-asmevo`) changelog

## Initial migration (branch `AsmEvo_geak`)

- New standalone agent next to `avo-source`; entry `run_geak_asmevo.py` accepts only
  `target_language` `binary`/`asm` and requires a complete kerncap capture.
- Orchestration from PerfSkills `avo-workflow` (`multi-level-avo@755bd79`, ASM path)
  with avo-source's GEAK integration deltas; IR/source short-circuited.
- `asm_layer/`: lane backend (`geak_ir_asm_binary:kernel_workflow/asm`) + PerfSkills
  build/formal/screening/finalize scripts; kerncap only at `<GEAK>/tools/kerncap`.
- See `../MIGRATION_DESIGN.md` → *Deviations* for every departure from the design.
