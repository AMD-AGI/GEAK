# AsmEvo — Verify addendum

AsmEvo verification has two tiers that must never be mixed:

1. **Screening** (agents, `roles/avo_verify_asm.md`): correctness on the kerncap capture
   plus generated-persistent paired *screening* runs of the candidate against its own
   parent (`GEAK_SCREENING_BASELINE_HSACO`). Output: `.avo_screening_<session>_r<i>.json`
   reports with `GEAK_RESULT_SCREENING_ONLY=1`. Screening only nominates a candidate.
2. **Formal** (orchestrator only): `asm_formal_retest.sh` on a fresh validation workspace
   built from the TRUE original — correctness + A/A calibration + paired ABBA with
   bootstrap CI → `realcap_paired_result.json`. Only an `accepted` formal report can put a
   candidate into the lineage or the final result.

Agents run with `GEAK_FORMAL_RETEST_FORBIDDEN=1`; `asm_verify.sh --formal` refuses to
start outside `asm_formal_retest.sh`. Never point a verify JSON at a report you did not
produce in this phase's workspace.
