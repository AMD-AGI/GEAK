# aiter8 binary-lane prep + 8 h optimize — log

Date: 2026-12-07 (UTC). Container `avo-kernel-001`, ROCm 7.2, 8x MI300X (gfx942, 304 CU).
GEAK branch `geak_ir_asm_binary`. aiter `/sgl-workspace/aiter` @ `a6bb49937` (read-only; nothing modified).

Paths:
- task dirs `aiter8_binary_tasks/<id>/` = `<name>.co` (copy of the library .co) + `<name>.kernels.txt` + `capture ->`
- captures `aiter8_binary_captures/<id>/capture` (fmha_bwd: symlink to the AsmEvo seed capture)
- drivers / logs / identity workspaces `aiter8_binary_prep/` (`drivers/`, `capture.sh`, `identity_gate.sh`,
  `<id>_capture.log`, `<id>_gate.log`, `<id>_ws/`)
- optimize runs `aiter8_binary_runs/<id>/`

kerncap: GEAK `perf_knowledge/expert_skills/kerncap` private venv only (`KERNCAP_READY=1` before every capture and gate).
Every capture ran via `gpu_lock.sh <g> kerncap extract <symbol> --cmd "<driver>" --language hip`.
Captures were serialized on GPU 1.

## Capture method per kernel

Every `capture/kernel.hsaco` is **byte-identical** (`cmp`) to the task `.co`. asm_preprocess also enforces this.
Every driver checks its result against a torch reference before capture.

| id | how the symbol is dispatched | shape | grid / kernarg | capture |
|---|---|---|---|---|
| bf16gemm_64x64 | `aiter.gemm_a16w16_asm(x, shuffle_weight(w), out_bf16, kernelName=<sym>, bpreshuffle=True)`; aiter's heuristic picks splitK=2 | M=128 N=4096 K=8192 | 64x2x2 WG / 352 B | 340 MB |
| i8gemm_64x128 | `aiter.gemm_a8w8_asm(..., kernelName=<sym>, bias, bpreshuffle=True)` (per-token i8, splitK=1) | M=256 N=4096 K=4096 | 32x4 WG / 208 B | 372 MB |
| fp8gemm_bs_64x128 | `aiter.gemm_a8w8_blockscale_bpreshuffle_asm(..., kernelName=<sym>)` (128x128 block scales) | M=256 N=4096 K=4096 | 32x4 WG / 256 B | 404 MB |
| fmha_fwd_hd128 | `aiter.fmha_v3_fwd(q,k,v, causal=True, how_v3_bf16_cvt=0)`; the CSV row (bf16, hd128, mask=2, batch mode, rtne) selects the .co (aiter logs `LoadKernel` with this .co) | B=2 S=2048 H=16 D=128 | 8x16x2 WG / 512 B | 91 MB |
| mla_a16w16 | `aiter.mla.mla_decode_fwd` non-persistent, bf16 q/kv, nhead=16, max_seqlen_q=4; selects the CSV row (Gqa16, ps0, qSeqLen4) | bs=16 ctx=2048 kv_lora 512 + rope 64 | 1x16x16 WG / 240 B | 115 MB |
| fmha_bwd_hd128 | reused the AsmEvo seed capture through a symlink (the library .co is byte-identical to the seed .co and to the seed `capture/kernel.hsaco`); it includes the seed's dQ `validation_policy.json` | seed | 1536x6 / seed | (seed, 67 MB) |
| pa_a16w16_f16 | **legacy**: current aiter host code no longer references `pa_a16w16_f16.co`. `drivers/pa_driver.py` reproduces the original launcher (aiter `a5922d1e8` `asm_pa.cpp`, a16w16 fp16 path: num_kv_heads=1, block_size=16, grid=(num_kv_heads, batch), 224 B packed kernarg matching the .co metadata) through `hipModuleLaunchKernel` (`drivers/hipmod.py`). GQA is hard-wired to 8 in the kernel (H=16 gives wrong results); H=8 err 2e-5 vs reference | B=64 ctx=2048 H=8 HKV=1 D=128 | 1x64 WG / 224 B | 219 MB |
| fmoe_fp8_192 | **legacy**: current aiter host code no longer dispatches the top-level `fmoe_fp8_g1u1_multix_subGU_192.co`; the only reference left is the stale cpp_itfs `asm_moe.py`. `drivers/fmoe_driver.py` reproduces the original flow (aiter `c88731454^`: `asm_moe` a8w8 smooth-quant branch → `fmoe_g1u1` → `multix_kernel_fp8_configs[192]`, `FMoeKernel::launch_kernel<uint8_t,uint16_t>`, 416 B kernarg, grid=(inter/192, max_num_m_blocks)). It uses current aiter helpers (`moe_sorting_ck`, `moe_smoothquant_fwd`, `shuffle_weight`, per-token fp8 weight quant). cos=0.99906 vs `torch_moe` (fp8 quant error; the old aiter test used atol=100) | M=16384 dim=4096 inter=192 E=32 topk=1 | 1x544 WG / 416 B | 726 MB |

### Deviations / issues found during prep

1. **Atomic-accumulating kernels vs a byte-exact K0-vs-K0 gate.** kerncap snapshots memory *after* the
   dispatch, so a replay re-runs the kernel on its own post-state.
   - bf16gemm (split-K "clean"): the first shape (M=64) made aiter pick splitK=4. Its four
     `global_atomic_pk_add_bf16` contributions per element are order-dependent: 1.4 M differing
     elements across 20 identical launches. I recaptured at M=128, where aiter picks splitK=2. Split 0
     zeroes the tile and two bf16 adds onto 0 commute, giving 0 diffs over 20 runs.
   - fmoe: `O` is accumulated with `global_atomic_pk_add_bf16`. The first capture (inter=1536 → 8
     inter tiles, topk=2) had ~70 % of outputs changing between runs. inter=192/topk=2 is deterministic
     from a zeroed O but not from the captured post-state. **Final: inter=192 (one inter tile;
     aiter's heuristic picks tile 192 for it) + topk=1**, so each element gets one atomic add per dispatch:
     0 diffs over 10 replays from the post-state. Rejected alternative: a loose allclose
     `validation_policy.json` (run-to-run diffs up to 32 abs would need a weak tolerance).
   - Superseded logs: `*_capture.v1.log`, `*_capture.v2.log`, `fmoe_fp8_192_gate.nondet{1,2}.log`.
2. **Harness probe hang (GEAK change, commit `d7e96976`).** The generated harness classifies output
   regions by filling each pointer region with 0xFF and re-running the reference. The bf16gemm kernel's
   split 0 spins until `sema[tile]==0`, so a poisoned semaphore hangs the probe. The probe then waited
   the full `--timeout` (1795 s) per probe, ~1 h per correctness call (`bf16gemm_64x64_gate.hung1.log`).
   `perf_knowledge/expert_skills/kerncap/kerncap/pair_harness.py` now bounds probe runs at `max(120 s, 4x base run + 30 s)`.
   A hung probe is handled exactly like a crashed probe already was (the region is not a pure output),
   so classification semantics are unchanged. kerncap unit tests pass (15/15) and the venv was reinstalled
   via `ensure_kerncap.sh`. Only bf16gemm has a semaphore; the other 7 gates are unaffected.
3. **pa formal `unstable` (environment)** on the first run: median/min spread 1.16 > 1.15 ceiling while
   other GPUs were busy with my captures and gates (`pa_a16w16_f16_gate.env_unstable1.log`). A rerun on
   the quiet machine gave `no_significant_gain`.
4. **fmoe formal run 1 CI [1.00014, 1.00097]** excluded 1.0 by 0.00014, which is below the calibrated
   margin (0.00047), so status was `no_significant_gain`. Reruns on the same workspace:
   run 2 CI [0.99983, 1.00065], run 3 CI [0.99898, 1.00231]. Both contain 1.0
   (`fmoe_fp8_192_formal_run{1,2,3}.*`). Treated as a tail sample of a ~0.4 ms kernel.

## Identity gate (asm_preprocess + `ASM_ROUTE=patch asm_verify.sh --formal`)

```
bash perf_knowledge/expert_skills/kerncap/ensure_kerncap.sh --check-only
HIP_VISIBLE_DEVICES=<g> bash kernel_workflow/scripts/gpu_lock.sh <g> \
  bash kernel_workflow/asm/scripts/asm_preprocess.sh <task>/<name>.co <prep>/<id>_ws --capture <task>/capture
cd <prep>/<id>_ws && ASM_ROUTE=patch bash .../gpu_lock.sh <g> bash .../asm_verify.sh . --formal
```
(`aiter8_binary_prep/identity_gate.sh <id> <gpu>`). Backend generated-persistent everywhere. Every kernel
recovered with branch mode `no_numeric_branches`, S0 round-trip PASS, `asm_rebuild_capable=1`.

| id | correctness | FORMAL_STATUS | K0 latency | speedup | 95 % CI | calibrated margin |
|---|---|---|---|---|---|---|
| bf16gemm_64x64 | pass | no_significant_gain | 141.6 us | 0.99989 | [0.99611, 1.00082] | 0.00141 |
| fmha_bwd_hd128 | pass | no_significant_gain | 380.2 us | 0.99999 | [0.99978, 1.00009] | 0.00053 |
| fmha_fwd_hd128 | pass | no_significant_gain | 290.9 us | 1.00002 | [0.99962, 1.00009] | 0.00069 |
| fmoe_fp8_192 | pass | no_significant_gain | 422.6 us | 1.00012 (run 2) | [0.99983, 1.00065] (run 2; run 1 [1.00014, 1.00097], run 3 [0.99898, 1.00231]) | 0.00048 |
| fp8gemm_bs_64x128 | pass | no_significant_gain | 85.3 us | 1.00012 | [0.99941, 1.00053] | 0.00234 |
| i8gemm_64x128 | pass | no_significant_gain | 69.3 us | 1.00001 | [0.99971, 1.00043] | 0.00288 |
| mla_a16w16 | pass | no_significant_gain | 89.9 us | 0.99994 | [0.99911, 1.00077] | 0.00222 |
| pa_a16w16_f16 | pass | no_significant_gain | 53.0 us | 0.99991 | [0.99934, 1.00019] | 0.00377 |

Note: for the short kernels (pa, i8gemm, fp8gemm, mla) the calibrated margin is 0.2–0.4 %, so the
lane can only certify gains above that floor (consistent with `min_improve=0.003`).

PREP: READY (8/8)

## Optimize launch

GPU map (sorted id order): bf16gemm_64x64→0, fmha_bwd_hd128→1, fmha_fwd_hd128→2, fmoe_fp8_192→3,
fp8gemm_bs_64x128→4, i8gemm_64x128→5, mla_a16w16→6, pa_a16w16_f16→7.

`aiter8_binary_runs/launch_all.sh` writes each `args.json` (binary, budget 48, min_improve 0.003,
asm_patch_stall 2, max_no_improve 3, agent_timeout_ms 10800000, warm_start/update_experience off,
use_learned_kb false, gpu_ids=<g>). It starts
`setsid nohup timeout -k 5m 8h node interface/runtime/engine/run_workflow.mjs kernel_workflow/kernel_workflow.js --args-file … --profile claude --result-file …`
with `HIP_VISIBLE_DEVICES=<g>`, staggered 45 s. The node process takes no extra gpu_lock; the lane's
own scripts lock per command. PIDs / start times: `aiter8_binary_runs/LAUNCH.md`.

| id | GPU | PID | start (UTC) | args |
|---|---|---|---|---|
| bf16gemm_64x64 | 0 | 201078 | 2026-12-07T04:00:54Z | /home/liuji/GEAK_lowlevel_dev/aiter8_binary_runs/bf16gemm_64x64/args.json |
| fmha_bwd_hd128 | 1 | 202035 | 2026-12-07T04:01:39Z | /home/liuji/GEAK_lowlevel_dev/aiter8_binary_runs/fmha_bwd_hd128/args.json |
| fmha_fwd_hd128 | 2 | 203177 | 2026-12-07T04:02:24Z | /home/liuji/GEAK_lowlevel_dev/aiter8_binary_runs/fmha_fwd_hd128/args.json |
| fmoe_fp8_192 | 3 | 204309 | 2026-12-07T04:03:09Z | /home/liuji/GEAK_lowlevel_dev/aiter8_binary_runs/fmoe_fp8_192/args.json |
| fp8gemm_bs_64x128 | 4 | 205401 | 2026-12-07T04:03:54Z | /home/liuji/GEAK_lowlevel_dev/aiter8_binary_runs/fp8gemm_bs_64x128/args.json |
| i8gemm_64x128 | 5 | 207326 | 2026-12-07T04:04:39Z | /home/liuji/GEAK_lowlevel_dev/aiter8_binary_runs/i8gemm_64x128/args.json |
| mla_a16w16 | 6 | 209648 | 2026-12-07T04:05:24Z | /home/liuji/GEAK_lowlevel_dev/aiter8_binary_runs/mla_a16w16/args.json |
| pa_a16w16_f16 | 7 | 212016 | 2026-12-07T04:06:09Z | /home/liuji/GEAK_lowlevel_dev/aiter8_binary_runs/pa_a16w16_f16/args.json |

All 8 processes were confirmed alive after the last launch; bf16gemm reached Analyze → Benchmark by 04:04 UTC.

OPTIMIZE: LAUNCHED
