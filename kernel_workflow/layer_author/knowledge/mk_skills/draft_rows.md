# Skill: drafter rows (MTP / NextN draft layer: draft_extend R x Q, draft_decode R x 1)

Relevant when the task is a DRAFTER task: `meta.json` `mt.schema` = `mk.mt/2`, `PHASES` = `draft_extend` and / or
`draft_decode` (never mixed with `decode` / `target_verify`: a drafter is its own task), `facts/draft.json`.
Methods and checks only; every number (Q, chain, seed width, expert count, eps) comes from `facts/draft.json` and
`meta.mt.draft`, never from this card or from the target task.

## UT (kernel-ut freeze)
A SEPARATE task, never
mixed with decode / target_verify. Family `sglang_dsa_draft`; target = the draft model's entry class (it owns
enorm / hnorm / eh_proj and the draft decoder layer); `--phases draft_extend,draft_decode` with `--draft-num-reqs`,
`--draft-contexts` / `--draft-ctx-mix`, `--draft-accept-patterns all,one` and `--draft-seed reuse:<width>|none` (no
default: read the framework's seed width rule and the model config, e.g. SGLang `get_dsa_mtp_topk_width`); Q and the
chain come from the serve flags. Method checks before freezing: `facts/draft.json` is read from the live framework
objects (`examples/sglang/hooks/fw_sglang_draft.py` `draft_facts`, refusing what it cannot read), never written by
hand; contexts both below and above the seed width (the `seed_count` control is not informative otherwise); a case
with R >= 2 and distinct seed rows; enorm != hnorm. The vehicle: `tools/prune_checkpoint.py --draft-vehicle
--keep-layers P` (layers < P, the draft layer read from config + index and renamed to P, `num_hidden_layers = P`).
The capture harness (`examples/sglang/hooks/draft_capture_sglang.py`, `draft_harness_sglang.py`, shim
`examples/sglang_dsa_draft/sglang_draft`) writes `facts/draft.json` (with its `observed` block) and the steps evidence
from what the framework handed over; parts it cannot yet drive raise NotImplementedError with the reason (see
`DRAFT_RUNBOOK.md`): never filled in by hand. MKDRAFT4 (SGLang ca4, GPU): the generator is the framework's own
scheduler in the rank process with only the verify logits steered to the planned accept counts (KUT pitfalls U51-U54);
it ran the whole T07D plan (70 steps, both ranks identical). MKDRAFT5: the reference record and the replay (`examples/sglang/hooks/draft_replay_sglang.py`: structure from a re-run of the same scheduler driver, data from the record; the drafter indexer's top-k in canonical order at capture and replay) give native replay == record bit for bit on every T07D step, eager and CUDA graph (KUT pitfalls U56-U60); the seed is judged as the returned top-k (canonical sequence positions, `meta.compare.topk_out`); `plan_controls.py` renders every required drafter control. Chain order: vendor -> `deploy_meta.py` -> `checkpoint_fact.py` (the vehicle pin) -> capture -> `examples/tools/generate_meta.py` -> generate -> plan_controls (`--ref`, `--loaded facts/loaded_formats.rank0.json`) -> lint -> smoke -> controls -> static -> lock -> cold verify. NOT written: the probe's live pools (`probe_live`), `call_native`, `draft_carry` (the probe builds sub-steps the record does not hold) and the `extend_as_deployed` drive (the replay feeds decode steps the RECORDED extend's seed, never the candidate's). The judge's probe runs the drafter sequences (native sub-steps via
the hook's `call_native`, the extend's seed handed to each draft decode step); stages / ports that exist on one
draft phase only declare `"phases"` in the contract (the probe and check-refs judge them on those phases only).

## The callable and its boundary
- One launch = the entry + the draft decoder layer: `x = eh_proj(cat(enorm(e), hnorm(h)))` (order `facts.draft.entry
  .concat_order`; each norm with its OWN eps unless `entry.eps_shared`; a position-0 mask only if `entry.pos0_mask`),
  then the decoder layer (attention + indexer + MoE of the DRAFT module: its own `n_routed_experts` / `experts_per_tok`
  / `index_topk` / `swa_width`, `facts.draft.layer`). Outputs `(hidden, residual[, seed_out])` + the draft KV writes.
- Native, outside the launch: embedding, `shared_head.norm` / final norm, LM head, logits row select, sampling. On
  SGLang the tail runs INSIDE the entry class's forward (`complete_output` + `final_norm(shared_head.norm)`): an adapter
  that rebinds the forward calls those native after the kernel; the census never counts them.
- `eh_proj` placement: read `facts.draft.entry.eh_proj.tp` (replicated on every rank on SGLang quark: no all-reduce
  after it). Do not copy the target layer's TP split.
- LAYER starts from `(e, h, positions[, seed])`, never from `x_entry` (N-4).

## The rows
- `draft_extend`: T = R x Q rows, request-major (row i -> request i // Q). Every row writes its draft MLA latent row
  AND its index-K row (also rows that verify later rejects: they are read or overwritten later), runs the draft
  layer's own indexer, and produces the seed: the top-k of ONE row per request (`facts.draft.seed.row_map`, on SGLang
  ca4 the last ACCEPTED row `r*Q + accept_r - 1`, not row 0, not the last row). Compare all rows, not only the logits
  rows (`logits_rows` says which rows reach the LM head; it never narrows the comparison).
- `draft_decode`: T = R rows, one per request, `chain` steps per cycle; position `P_r + a_r - 1 + j`; h = the previous
  step's post-norm output (`hidden.recycle`). With `seed.reuse` EVERY chain step (step 0 included) consumes the
  extend's seed: no indexer, no index-K write, attend only the seed's valid entries (pad `seed.pad`); the key count is
  the seed's valid count, never `min(pos + 1, width)`.
- KV: the DRAFT pool (`facts.draft.kv`), separate from the target's; the drafter's own `mk_kv_layout.json`.

## Checks the drafter adds (the family `sglang_dsa_draft` requires them; a missed control ends the Contract)
| control | what it proves | needs (informativeness) |
|---|---|---|
| `swap_entry_norms` | each norm on its own input | enorm != hnorm weights |
| `seed_row0` | per-request seed row map | a case R >= 2 with distinct seed rows |
| `seed_count_by_position` | key count from the seed, not the position | a context < seed width (seed rows with pad) |
| `rope_shift_4096`, `rope_shift_1` | RoPE on the draft positions, off-by-one included | - |
| `hidden_off_by_one` | token row i paired with h row i | Q >= 2 or R >= 2 |
| `stale_seed` | seed refreshed every cycle (graph replay) | cycle_cached sequence |
| `corrupt_seed_out` | extend hands over exactly its top-k | extend in PHASES |
| `skip_draft_kv_write` | every row written, into the draft pool | - |
Plus the target family's `tp_allreduce`, `norm`, `router`, `kv_scale`. Tolerances are derived as usual (entry:
2 x rmsnorm bound + GEMM K = 2H, bf16 in, fp32 acc; seed: exact index set; chain: G-1). Upstream cosine / measured-x3
thresholds are NOT used.

## Probe sequences (J-P6), per frozen phase
`de_single`, `dd_after_de` (native extend, kernel decode chain), `cycle_cached` (>= 2 cycles, both kinds on the
kernel: seed refreshed, previous cycle's KV read), `cycle_fresh` (G-1 along the chain); accept patterns `all` (a = Q)
and `one` (a = 1: most rejected rows). The example builder is `examples/probe_sequences/` (drafter module).

## Runtime (adapter)
- Own runner state: kernel_src, `mk_guard.json` (eh_proj, enorm, hnorm, decoder weights of the draft layer), KV layout,
  PeerGroup / scratch / epoch per (phase, T); guard owner = the draft model instance.
- Admission before any graph capture (SGLang ca4 runs two eager warmups per captured shape; still wrap the capture):
  a first decision under capture is refused and logged, and the census reports `draft_not_engaged` (FAIL).
- Route only on static properties: mode, R / T vs the frozen set, seed present / int32 / 2-D / rows >= T / width ==
  frozen, greedy (rejection-sampled non-greedy batches native), attention backend == frozen. Everything else native,
  with the reason (default deny: tree drafts, other Q / chain / width, mixed / draft prefill, other algorithms,
  several MTP layers, PP / EP / DP-attention, other TP or framework version).
- The TARGET task's adapter keeps excluding draft layers by identity (layer index in `support.json` `layers` and
  `< num_hidden_layers`), never by "residual is None".

## Hand-back (`verify final`, `handback_check.gpu_draft_legs` / `gpu_check_draft`)
- Legs: BOUNDARY = the smallest and largest supported R of every supported phase x the smallest and largest supported
  context, on the kernel (gate quick: one launch per layer, the hollow leg failing per draft phase, guard engaged; a
  draft_decode consumes the seed of the candidate's own extend, as deployed). FALLBACK, native byte for byte AND each
  candidate phase routed native by the adapter (`[mk_step]` skipped records; no engaged guard): an R no supported
  case holds, Q + 1, chain + 1, context 2 x max_context, seed reuse switched, seed width + 1, the first call of each
  frozen shape under graph capture. Another Q / chain / context is a SERVER property: the adapter refuses every draft
  call of such a server (the example's `_static_refusal`), since a replayed draft decode cannot see them per call.
- A leg runs only when it can really run, else the hand-back is `refused` with the missing item (no GPU leg runs):
  the variant is an admissible drafter task on its own declaration (meta.mt.draft + facts/draft.json rewritten for
  it); kernel_src carries `mk_runtime/step_draft.py`; layer_hooks.py has every KUT-required hook entry and declares
  `DRAFT_HARNESS = {"schema": "mk.draft_harness/1", "drives": [...]}` with what the harness can drive
  (`handback_check.DRAFT_DRIVES`: `variant_grid`, `extend_as_deployed`, `num_reqs`, `q_per_req`, `chain`, `context`,
  `seed_reuse`, `seed_width`, `capture_first`). Declare only what the harness really does: a drive it ignores runs the
  frozen shape, which the evidence check (adapter records) or the comparison then fails.

## End-to-end acceptance (after hand-back, GPU)
The drafter is accepted only if the acceptance-length judge (`judge/draft_accept.py`, constants `DRAFT_ACCEPT_*` in
`judge/CONSTANTS.md`) says PASS for REF / REF2 / DRF at every protocol concurrency. A FAIL is not rerun; a no_verdict
(noisy A/A, drafter not engaged) may be, once, as the verdict says.
