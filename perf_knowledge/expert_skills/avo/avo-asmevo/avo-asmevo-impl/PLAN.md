# AsmEvo (`avo-asmevo`) — plan

Done in the initial version: M1 package + gate + shared kerncap; M2 Setup/Benchmark
on a real capture (identity, generated-persistent, formal A/A); M3 screening→formal
commit gate (nop not committed); M4 team campaign through finalize + portable example;
M5 deterministic suite (`run_tests.sh`) and `TESTING.md`.

Open follow-ups:
- Physically prune the short-circuited IR/source branches from `avo_workflow.js` and
  `lib/` (they are dead under `IR_MODE=false`/`LANGUAGE_MODE='asm'` but still present
  so the file stays diffable against PerfSkills).
- Opt-in dynamic profiling (rocprofv3 / linex) for `asm_profile.sh`.
- Adaptive screening lineage, skills discovery, lane-orchestration merge.
