# Method note T07M (GLM-5.3 MoE layer 6, SGLang ca4bedfffa, TP2, gfx942): what the fixes taught that the skills did not say

Session t07m, 2026-12-24. Unpinned skill text (no judge file, no manifest). Row evidence:
`runs/draft/T07M` (REPORT.md, logs/, diag_census/DIAG.md), `$T/scratch/mkmtp/T07M_REPORT.md`, `PROGRESS_t07m.md`.
Items are numbered T07M-n so a later merge can map them onto pitfalls U-/D- numbers without a clash.

## UT (kernel-ut)

**T07M-1. A non-byte-identical prefix fails R9 even though the judge "accepts it in distribution".**
`verify ut` regenerates the reference twice. If the two generations differ, the judge only WARNS ("accepted as
reproducible in distribution", `REPRO_STAT_BAND`). But the native draw screen (router / indexer near-tie redraws,
`meta.numerics.baseline_noise.draw_screen`) is computed on the regenerated inputs and compared with the freeze's
EXACTLY (R9). Any layer with a router or a top-k boundary therefore fails R9 as soon as the prefix moves by one ulp
near a tie. In practice, for MoE / indexer layers, "in distribution" is not enough: require byte-identity.
- **What to do before lock:** prove two byte-identical generations of the reference on the task's GPU group. Use the
  task's `mk_ut/synth_ref.py repro`, or two forced builds compared per case / step / tensor (incl. KV / index-K
  windows). `preflight.py` skips MT grids (`{"skipped": ...}`), so on an MT task nothing in the freeze path does
  this for you.
- **Symptom to recognise:** R9 diff entries with `router_near_tie` / `indexer_topk_tie` on different seeds, plus the
  judge warning "two generations are not byte-identical".

**T07M-2. SGLang ROCm DSA top-k v2 breaks exact-zero ties in arrival order (U14 instance).**
`python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh:886` collects threshold-bin ties with `atomicAdd`.
`finish_ties` (`:943-955`) keeps the arrival-order subset when the threshold bin is the exact-zero bin and holds more
than `kMaxNumTie` (2048) entries. The single-block path does the same (`include/sgl_kernel/deepseek_v4/topk_impl.cuh:756,
766`). GLM-5.3's indexer scores (weighted ReLU sums) have many exact zeros, so the selected SET of a long-context prefill
(and of some decode steps) of every PREFIX layer with its own indexer is run-dependent.
- **The rule used (declared, recorded in `facts/capture_summary.json["prefix_rules"]`):** in prefix layers only, right
  before the deployed `DSATopKBackend.topk_transform`, entries equal to a row's k-th score beyond the k slots that
  "descending score, then ascending index" assigns are lowered by one ulp. The deployed kernel then returns the
  rule's set, in the same order as its own exact tie path (`handle_tie`).
- Layer L itself stays the deployed path: its own ties are the judge's `indexer_topk_tie` screen's business.
- Refuse a -inf k-th score, and refuse a rule that ran 0 calls while the prefix has own-indexer layers and ctx > k.
- The example `examples/sglang/hooks/prefix_live_sglang.py` has no such rule: every SGLang DSA task with an own-indexer
  prefix layer and ctx > index_topk needs it.

**T07M-3. The prefix's deterministic-MoE mode is silently inert on the gfx942 A16W4 path.**
`deterministic_moe` wraps `AiterRunnerCore.run`. With `SGLANG_W3_GFX942_A16W4_MOE=1`, the Quark MXFP4 MoE goes
`apply_weights -> w3_a16w4_forward` (`layers/moe/fused_moe_triton/w3_aiter_a16w4_moe.py`) and never reaches the runner,
so `prefix_moe_calls` stays 0 and nothing says so.
- On this build the A16W4 path happened to be deterministic: no fp atomics, `moe_gemm_a16w4` split_k 1,
  `reduce_grouped` sums in slot order. It was NOT the cause of the T07M R9 FAIL; the first guess, that the MoE was the
  cause, was refuted by per-module fingerprints.
- Still: wrap the A16W4 entry point too, and make "prefix MoE layers present but 0 deterministic calls" a PrefixError.
- **Diagnosis method that worked:** fingerprint every input / output of every module of layers 0..L in two builds. The
  first record whose outputs differ while its inputs are identical names the kernel.

**T07M-4. A fused shared expert needs its own control.**
SGLang ca4bedfffa fuses GLM-5.3's shared expert into the routed experts as expert id 256 (257 experts, weight 1.0,
`topk.py:2753-2775`). `layer/tools/plan_controls.py` plans router / wrong_experts controls, but nothing that drops the
shared expert. Hand control used: zero expert 256's w2 codes during forward (category
`param:mlp.experts.w2_weight`, checks eager / random / sequence / graph_replay); caught at 0.55. A drafter MoE (NextN
layer 78) has the same structure.

**T07M-5. Archiving a FAILED verdict instead of deleting it: break the hard links before editing.**
`lock ut` snapshots by hard-linking the live files. If `verdict/` is moved aside (to keep the FAIL evidence) instead
of `rm -r`, every live task file is still a hard link into the archived `ut.snapshot`. Editing in place would rewrite
the archived evidence. Copy + rename each file before changing it.

**T07M-6. Pass `MK_PRUNE_CACHE` explicitly to every container command.**
`runs/*/bin/e2e_cx` defaults `MK_PRUNE_CACHE` to `runs/ut8/prune_cache`. A row with its own cache (here
`runs/draft/prune_cache`, pruned to layers 0..7) fails its first correctness run with a missing vehicle unless the
caller exports it.

## Layer author (contract / direct / hand-back)

**T07M-7. Census "timed out after 1800s" on the native leg = a profiler abort, not a slow layer.**
Under `rocprofv3 --kernel-trace` with CLR graph packet capture on (ROCm 7.2 default), a graph replay in a census rank
aborts its queue: `Queue 0x... aborting with error : HSA_STATUS_ERROR_INVALID_PACKET_FORMAT`. rocprofv3's abort
handler then never exits; the other rank waits in the barrier. On T07M it hit the NATIVE leg's harness phase in 4/4
runs.
- First look at the rank log for that line: it appears seconds into the leg, about 30 min before the "timeout".
- This is the defect fixed on `mkcens1/census_abort` (MKCENS1: `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` on census ranks;
  fail fast, env_abort = no verdict). A row judged on a tree without that fix cannot pass census for an MoE layer of
  this image.
- The gate deletes its scratch, which is a 0700 root `mkdtemp` inside the container. To keep the logs, run the copier
  inside the container (`e2e_cx <c> bash copier.sh`); a host-side copier sees nothing.

**T07M-8. Router facts for the contract: GLM-5.3 on ca4 computes bf16 router logits and casts the correction bias to
bf16.** See `topk.py:2892-2901` (aiter `tgemm.mm` -> bf16; sigmoid; bias.to(bf16); the scale of 2.5 folded into the
top-k). The contract draft (recipe `moe_routed`) proposed the fp32-logit / fp8-MoE table. The architect had to
re-derive the router stage and pin it on the native. Note: with bf16 logits many 8th / 9th expert gaps are exact
ties; the frozen layer compare then skips the MoE output on those tokens (69 of 98 captured), and only the per-stage
MoE check covers them. Freeze with the router facts the served path really uses.

**T07M-9. gfx942 MXFP4 MoE op template (the drafter's `moe_routed` source).**
Accepted T07M deliverable: `runs/draft/T07M/eval/mk/moe/direct/installed/kernel_src/` (`mk_stage_experts.py`, template
`moe_experts`).
- Dequant as deployed: bf16 activations; e2m1 x 2^(e8m0-127) decoded to bf16 in software (no MX-scaled MFMA, no gfx950
  path); fp32 accumulation; gate/up interleaved; SwiGLU on the fp32 accumulator; bf16 intermediate; gamma applied on
  GEMM2's fp32 accumulator; fp32 sum of 8 routed + 1 fused shared pick; bf16 out.
- The phased form (GEMM1 + act | GEMM2 x gamma | combine, grid barriers, no atomics) is deterministic and about 4x
  faster than the filled template at w = 1. The dot products are fp32 FMAs, not MFMA: that is the first lever for
  speed.

**T07M-10. Driver (runs/*/bin/e2e_lane.py, not in this tree).**
`stage_direct` / `stage_contract` stop the loop on `v.get("upstream")`. Every cold verdict carries `upstream` (a sha
dict), so ANY failing Direct verdict ends the row without a fix turn. Use a separate flag for the lock's rc 5
(fixed in `runs/draft/bin` as `upstream_changed`).

**T07M-11. Tool bugs seen by the architect (layer-contract tools).**
- `contract_stage.py:2055-2066` `_save_pre_contract` writes into the locked `verdict/ut.snapshot`.
- `contract_stage.py:251-253` imports `tp_group_lock`, which is not in `tools/`, so weight reads need the GPU lock.
