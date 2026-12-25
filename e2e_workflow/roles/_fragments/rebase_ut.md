# Rebase a prepared UT onto the banked stack (AgentX, kernel_extractor PHASE=prepare)

Explicit user scope (overrides the default selection): REBASE exactly ONE existing task, `REBASE.task`
(`PRIOR_TASK_DIR`), onto the current serving stack. Its UT froze the baseline on stock code, but the win(s) in
`REBASE.banked_on_same_seam` change its seam's module and `CURRENT_OVERLAY` (carrying them) is what runs now.

1. Build a NEW task dir from `PRIOR_TASK_DIR` (never edit the old one).
2. Re-seed `baseline_overlay/` from `CURRENT_OVERLAY` and resolve the seam THROUGH it: the banked implementation is
   the baseline leg. If the banked code replaced the seam callable, bind the narrowest live callable still covering
   the target kernels and say so in the delivery notes.
3. Start `kernel_src/` from the banked implementation of the seam.
4. Re-record baseline outputs, timing and self-noise with the overlay active. Keep cases and weights; keep or
   re-derive the controls; re-run the self-check (for a fusion region also rule 10 of the fusion UT contract when
   `MEM_BUDGET_SCRIPT` is given).
5. Write only under `EVIDENCE_DIR` and the new task dir; use only `GPU_ID` (or the whole `GPU_GROUP`).

Pack with `agentx_kernel_preparation.mjs --emit-prepared` and return ONLY `{delivery_path, prepared}` (prepared =
that command's stdout VERBATIM). Do not optimize or integrate. If impossible, keep the task failed in the delivery
with its concrete blocker.
