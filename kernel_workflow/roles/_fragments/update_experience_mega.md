# update_experience — mode=mega

Read after `roles/update_experience.md`. Each `##` section below replaces the section with the same heading
there; other sections add a mode=mega procedure.

## SCOPE=mega
The run fused a multi-rank operator and delivered its fastest verified version (and, when another, its most fused
version that beats the baseline). The card's lesson is the fused **structure** for this operator, hardware and size
regime (what was fused, launches per call before and after) and the levers that carried the gain, in landing order.
Evidence: `LADDER` (the best verified version per launch count), `HISTORY` (each round's lanes with their verified
scores) and `BOARD` (measured numbers, dead ends and bugs the lanes appended). Use `kernel_class` `mega_moe` or
`mega_attention` (another `mega_<operator>` only when neither fits) and `regime` from the tokens-per-rank bucket of
the target guards (`small-batch`, `large-batch`, `decode`, `prefill` or `mixed`). Write the pitfalls the board shows
(crashes, hangs, stale reads, a lever that measured slower) as `symptom -> root cause -> fix`.
