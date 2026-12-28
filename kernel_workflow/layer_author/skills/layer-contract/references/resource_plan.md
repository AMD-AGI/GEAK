# Resource plan: `cu_plan`, `widths_feasible`, `cases_feasible` (layer-contract §6)

Folded from OLD `roles/layer_architect.md` §5 and the steps paragraph ("Steps the layer runs").

A step is `(phase, T, Q)`: `decode` (Q 1, T = R requests) or `target_verify` (R requests × Q query tokens, T = R × Q
token rows; chain verify, one static Q per task: the deployment's draft token count). Requests may have different
contexts (`_mix` cases). Without `CASES` the task is decode only and `WIDTHS` lists its T; with `CASES` every triple
is a case the kernel must compute and the direct gate judges.

From `DEVICE_GFX` and `PHYSICAL_CU_COUNT` (the device's LDS per workgroup and its CU / XCD layout; the per-kernel
resource limits the direct gate enforces are `DIRECT_LIMITS` in `judge/CONSTANTS.md`): draft one persistent workgroup
per CU, assign CUs to stages in proportion to each stage's bytes moved, keep stages that hand off to each other on the
same XCD where possible, and check per width (per `(phase, T, Q)`) that each stage's working set fits its LDS and
register budget. A verify case has T rows like a decode width T plus Q-token in-block attention per request.

Write:
- `cu_plan.json` (the same object as your return's `cu_plan`; a resumed run hands it to the fusion engineer);
- `widths_feasible` and `stages.json` `widths` (the decode T list, or the verify T list for a verify-only task; never
  `[]` while a triple of that phase is feasible);
- with `CASES`: `cases_feasible` = the feasible triples (a subset of `CASES`, same dicts) and `stages.json` `cases`.

The hand-back's `support.json` is narrowed by them; a phase whose cases all drop out is refused (native) in the
hand-back. The direct gate still judges **every frozen case of every declared phase** (L1, hollow per phase, census):
a case you drop is not exempt there. Drop a case only when it really cannot run, and say in `notes` that the gate will
fail on it.

**target_verify and the hand-back (M2-H3, closed by MKMTP).** A `support.json` with target_verify cases gets verify
legs in `verify final`, one variant task per Q: fallback = a Q outside support (max Q + 1, R 1) and per Q an R outside
it (a frozen R you dropped, else max R + 1) must reproduce native at the fallback tol (the adapter's `MK_CASES` /
`mk_step.admit` route them native); boundary = the smallest and largest supported R per Q at the smallest and largest
context through the quick gate, one launch a layer. Each variant's `facts/verify.json` is rewritten for its own grid and
must stay admissible (topk 1, static ragged, the captured algorithm / seq_lens semantics; vLLM tv1 builder rules);
a vLLM tv2 task's verify variant is refused. Keep in `cases` only the verify triples the kernel computes; dropping one
is a refusal (`what: "target_verify ..."`), it then runs native and the fallback leg checks exactly that.
