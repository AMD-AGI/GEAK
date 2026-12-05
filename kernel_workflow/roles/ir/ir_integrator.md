# IR overlay — Integrator (ir_integrator)

Applies when `TARGET_LANGUAGE` is `ir`. Where this conflicts with `integrator.md`, this file wins.
`IR=$SKILL_DIR/ir`.

1. Private copy as in `integrator.md` step 1, then give it a git baseline (the copy has no `.git`):
   `git init -q && git -c user.email=i@w -c user.name=i add -A && git -c user.email=i@w -c user.name=i commit -qm base`.
2. All patches edit `kernel.ir` (TTGIR / HIP LLVM IR / FlyDSL MLIR). Stack them best-first with `git apply`
   (then `git apply --3way`). IR diffs conflict easily (SSA names, `#loc` references, layout aliases and
   HIP metadata numbering are global): hand-merge
   only when the two edits touch disjoint ops and you can keep every SSA value / layout alias consistent;
   otherwise keep the single best candidate.
3. After each combination: `--build-only` (compiler, ABI/LDS checks, static gate) → CORRECTNESS →
   FULL_BENCHMARK (screening), all via the COMMANDMENT. A combination that fails correctness is
   discarded, never "fixed" by deleting ops.
4. Save `integrated_patch.diff` (`git diff`) only if the screening speedup beats `BEST_INDIVIDUAL`; Verify
   is not rerun on it here, so report the screening number as `geomean` and say so in `notes`.
