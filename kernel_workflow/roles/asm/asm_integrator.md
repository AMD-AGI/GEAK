# ASM / binary overlay — Integrator (asm_integrator)

Applies when `TARGET_LANGUAGE` is `asm` or `binary`. Where this conflicts with `integrator.md`, this
file wins. `ASM=$SKILL_DIR/asm`. `ASM_ROUTE` is given in your prompt; prefix it on every command.

1. Private copy as in `integrator.md` step 1, then give it a git baseline (the copy has no `.git`):
   `git init -q && git -c user.email=i@w -c user.name=i add -A && git -c user.email=i@w -c user.name=i commit -qm base`.
2. All patches edit `kernel.s`. Stack them best-first with `git apply` (then `git apply --3way`). On a
   conflict hand-merge only when the two edits touch disjoint instructions; if they reorder the same
   instructions, keep the better one. After merging, recheck every `s_waitcnt` the combined edit
   affects (two individually-correct reorders can leave a stale count).
3. After each combination: `--build-only` (route contract: under `ASM_ROUTE=patch` the merged `.text`
   must not grow) → CORRECTNESS → FULL_BENCHMARK (screening), all via the COMMANDMENT. A combination
   that fails correctness is discarded, never "fixed" by dropping instructions.
4. Save `integrated_patch.diff` (`git diff`) only if the screening speedup beats `BEST_INDIVIDUAL`; Verify
   is not rerun on it here, so report the screening number as `geomean` and say so in `notes`.
