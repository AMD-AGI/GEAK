# Skill: target_verify rows (T = R x Q) in the same layer kernel

Relevant when the task declares speculative verify: `CASES` has `target_verify` entries (`PHASES` lists it;
`meta.json` `mt.verify`, `facts/verify.json`). Deployments seen: DSpark Q 7 (DSv4-Pro), MTP Q 3, GLM-5.3 EAGLE Q 6.
Chain verify only (topk 1), one static Q per task. Correctness first: this card is about getting the rows right;
`multi_row_decode.md` is about making many rows fast, and applies unchanged to the T verify rows.

## The rows
A verify step of R requests with Q tokens each hands the layer **T = R x Q token rows**, request-major:

- row `i` belongs to request `r = i // Q`, draft token `j = i % Q`;
- its position is `P_r + j` (`P_r` = the request's prefix length before the step); take it from the step's
  `positions` `[T]`, never from `seq_lens`: SGLang TARGET_VERIFY passes `seq_lens` = the prefix (`facts/verify.json`
  `seq_lens_semantics` = `prefix_excl_q`; only `seq_lens_cpu` may be prefix + Q, on DFlash and on a DSpark backend
  without raw verify metadata: `seq_lens_cpu_includes_q`), vLLM passes prefix + Q;
- its KV slot is row `i` of `out_cache_loc` (SGLang) / `slot_mapping` (vLLM): Q written slots per request;
- its block-table / `req_to_token` row is request `r`'s: SGLang `req_pool_indices[r]`, vLLM `block_table[r]`
  (`req_pool_indices`, `seq_lens`, block tables have R rows; `positions`, `out_cache_loc`, hidden states have T);
- its attention length is `position + 1` (keys `[0, P_r + j]`; a sliding window of W: `[P_r + j - W + 1, P_r + j]`,
  so token 0 reaches back to `P_r - W + 1`). The captured window of a verify step always covers
  `[max(0, P_r - W + 1), P_r + Q)`: vLLM records exactly that, W + Q - 1 tokens
  (`prefix_live_mt.verify_window_override`); SGLang records one row more, `[max(0, P_r - W), P_r + Q)` (W + Q tokens,
  `layer_capture_sglang_mt.verify_window_first`), because SGLang's TARGET_VERIFY reads the prefix window `[P_r - W, P_r)`
  (`update_sliding_window_buffer` on seq_lens = P). Do not rely on row `P_r - W` being in a vLLM reference. (vLLM:
  verify references come from the vllm_tv harness, generation `tv1`: its judge requires the recorded window
  `w == W + Q - 1` against the decode window of `facts/kv.json`; GPU-validated by the vllm_tv freezes, e.g.
  DeepSeek-V4-Flash `csa_moe`'s SWA cache on vLLM 0.32.1rc1 and nightly 0.34.1rc1, `docs/model_support.md` section 4.)

Everything that is per token in decode stays per token: rope, q / k norms, the KV write, a DSA / indexer query and its
top-k (`[T, k]`, one set per token row), a compressor or index key whose group closes inside the block
(token j closes it at `P_r + j`, and tokens after j in the same request see it).

## In-block causality
Token j of request r attends to the rows tokens 0..j of the SAME step write. Two correct ways:
1. **Write, then read.** Every KV row (and compressed / index key) the step writes for request r is stored and
   made visible (fence + a mailbox per request or a grid barrier, `tile_handoff.md`, `flydsl_flag_handoff.md`)
   before any token row of r reads the cache. The `sparse_latent_attn` template does this by running the token
   rows one after another (each row's last barrier ends its writes), which is the same as Q decode steps in order
   (vLLM DSv4 layout only; CPU-tested: vLLM target_verify tasks freeze and verify on GPU through the vllm_tv
   harness, but no kernel from this template has been gated on one, and the template refuses SGLang's layout).
2. **Read the block from registers / LDS.** Keys / values of the in-block tokens come from the producer stage's
   output instead of the cache; the cache write still happens, at the framework's slots, in its format.
Never read a row of the cache that this step writes before it was written, and never let token j see token j+1.

## Kernel entries and builds
- Branch by **(phase, T, Q)**, never by T alone: decode R 12 and verify R 4 x Q 3 are both T 12 but different calls
  (`mk_runtime.step.key(st)` is the cache key; `step.tag(st)` -- "" for decode, `_tv_q{Q}` for verify -- the
  launcher-name suffix, so decode names stay as they were).
- Decode and verify may be **two kernel entries** (two `@flyc.kernel`s / launchers of `mk_<kind>.py`) or one entry
  with a compile-time branch. Each (phase, T, Q) is its own build. Each graph replay still launches exactly one
  kernel per layer per rank: the gate's census counts verify timing cases as well (`launches_by_regime`).
- The adapter decides per call, BEFORE `guard.admit` and before a desc shim's `describe` / `guard.relayout`, in the
  order of `knowledge/handback_template/examples/sglang_dsv4_5d9c956f8e/kernel_src/mk_adapter.py` (SGLang
  5d9c956f8e / ca4bedfffa example): a draft layer (`is_nextn` on the layer, its `mlp`
  or its `self_attn`) runs native first (SGLang DSpark / DFlash draft blocks are TARGET_VERIFY steps: only this
  check excludes them); then the `forward_mode` phase, only when `MK_CASES` lists it; then
  `view = view_of(forward_batch)` (vLLM: the attention metadata; `kernel_src/mk_step_view.py`, the adapted
  `knowledge/framework_views/<fw>_<version>/step_view.py`), `mk_step.draft_step(view)` -> native; then
  `st = mk_step.step_of(view)`, `ok, why = mk_step.admit(MK_CASES, st)`,
  the kernel only when ok and `st[0]` is the `forward_mode` phase;
  else `mk_step.skip_once(self, st, why)` and `super().forward(...)`. `MK_CASES` is a module-level literal of
  `mk_adapter.py` (`((phase, T, Q), ...)`) within `support.json` `cases` (handback check compares them).
  The reader records the step's problem and `admit` refuses it: a verify that is not positively a chain (another
  `spec_input_type`, `tree_topk` / `topk` missing or != 1, EAGLE `spec_steps` + 1 != Q), ragged verify (per-request
  Q), T != R x Q, any other phase, and a triple not in `MK_CASES`.
- Graph capture: Q is static, so a captured verify graph has a fixed T; padded requests (slot -1) return early.

## Refused (native), never approximated
Tree verify (`speculative-eagle-topk` > 1, custom masks), ragged / compact verify, a Q the task did not freeze, a
T not in `CASES`, draft / draft_extend / prefill / extend steps, the draft model's layers. On vLLM the freeze itself
refuses dynamic SD (`num_speculative_tokens_per_batch_size`), adaptive verification, parallel drafting and hybrid
(Mamba / GDN / KDA) models, so no vLLM `CASES` has such a step (vLLM 0.32 / nightly have no tree verify).

## Check
- L1 runs the verify cases (`tv_r{R}q{Q}_ctx{C}` sigs, `_mix` for per-request contexts): T output rows, the Q
  written KV slots per request, the per-token top-k sets.
- The gates judge every frozen case of every declared phase (not only `MK_CASES`): with the kernel emptied a case of
  each phase must fail (`hollow_phase_problems`), and the census needs one launch per replay on the verify cases
  too. Verify left native fails the gate.
- A request's rows must not depend on another request's (put requests of different contexts in one batch: a
  `_mix` case) nor on the row index they get.
- Compare verify T against decode at the same T: verify reads the same weights, so its time should be close to
  the decode width T's, plus the in-block attention.
