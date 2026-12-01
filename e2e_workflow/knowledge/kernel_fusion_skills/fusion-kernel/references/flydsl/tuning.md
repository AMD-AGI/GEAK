# Tuning FlyDSL kernels (gfx942 / gfx950)

Tune only after correctness passes and a profile shows the bottleneck. Values from the FlyDSL tuning guide
(example `kernels/gemm/preshuffle_gemm.py`) unless marked.

## 1. Bottleneck

| Measure | How |
|---|---|
| Kernel time | `rocprofv3 --stats --kernel-trace -f csv -- <cmd>` |
| Allocated VGPR / AGPR / SGPR / LDS | rocprofv3 `rocpd_*`: `arch_vgpr_count`, `accum_vgpr_count`, `sgpr_count`, `lds_size` |
| Instruction stalls | ATT (`advanced_thread_trace`, `att_target_cu: 1`) + `FLYDSL_DEBUG_ENABLE_DEBUG_INFO=1`; `hotspot_analyzer.py --topk 15 --mode both` |
| Memory-bound | `pmc_l2_analyzer.py` |
| Roofline | `flops = 2*M*N*K`; MI300X/GCD ≈ 653 TFLOPS fp8/int8, 326 bf16; LDS 128 B/cycle (gfx942), 256 (gfx950) |

GEMM M ≤ 512 memory/latency-bound, M > 512 compute-bound. Decode fused elementwise/norm: bytes and launches.

| Stall | Fix |
|---|---|
| `vmcnt(0)` | Prefetch / larger `tile_k`, async copy |
| `lgkmcnt(0)` | Independent work between issue and use |
| `ds_*` | LDS swizzle or padding |
| `s_nop` | Scheduler hints |

## 2. Tiles (GEMM)

256 threads = 4 waves × 64; `m_repeat = tile_m // 16`, `n_per_wave = tile_n // 4`, `num_acc_n = n_per_wave // 16`;
`MFMA_per_tile = k_unroll × m_repeat × num_acc_n × 2`.

| M | tile_m / tile_n / tile_k |
|---|---|
| ≤ 32 (decode) | 16 / 64–128 / 256–512 |
| medium | 64 / 256 / 128 |
| ≥ 4096 | 128 / 256 / 128 |
| fp4 on gfx950 | 32–64 / 128–256 / 256 |

Constraints: `tile_m % 16 == 0`, `tile_n % 64 == 0`, `tile_k * elem_bytes % 64 == 0`, `tile_k` divides K, double-
buffered A `2 × tile_m × tile_k × elem_bytes` fits LDS (64 KB gfx942, 160 KB gfx950).

## 3. Occupancy and registers

- `occupancy = min(vgpr_limit, lds_limit, sgpr_limit, HW_MAX)`; arch + accum VGPRs share 512: ≤ 64 → 8 waves,
  ≤ 128 → 4, ≤ 170 → 3, ≤ 256 → 2, ≤ 512 → 1, above → spill.
- FP8 GEMM VGPRs ≈ `m_repeat × num_acc_n × 4` + `k_unroll × 2 × num_acc_n × 2` + 10–20.
- Steer with `waves_per_eu`; never force `accum_vgpr = 0` (`maxnreg` removed: ~4.5× slower). One-wave fused kernels
  often best at `waves_per_eu = 8`.

## 4. LDS

- `lds_stage = 2` default; `1` can help spill-bound tiles (`num_acc_n = 8`), hurts others.
- Banks 32 (gfx942) / 64 (gfx950), `bank = (byte_addr / 4) % num_banks`; 128 B stride = full conflict on gfx942,
  2-way on gfx950.
- XOR swizzle `col_bytes ^ ((row % k_blocks16) * 16)` applied **identically** on global→LDS write and LDS→VGPR read;
  or pad 1–4 elements/row. gfx950 has `DS_READ_*_TR_*` transpose reads.

## 5. Prefetch and async copy

- Runtime loop with `init=` and `fx.Int64` bounds carrying the next tile; LDS views at the kernel top.
- `use_async_copy=True` (`raw_ptr_buffer_load_lds`, bypasses VGPRs): best `tile_m ≥ 128`; DMA 16 B gfx950, 4 B
  gfx942. gfx1250 uses TDM.
- Skip prefetch on memory-bound loops or at 1-wave occupancy where it spills. Move next-phase loads into barrier
  waits.

## 6. Loads and stores

Coalesced `buffer_load_dwordx4` over 64 B lines (`BufferCopy128b`, `vec_width=4`); non-temporal loads past the LLC
(`rmsnorm_kernel.py`, `NT_MIN_WORKING_SET`); wave-uniform values via `s_buffer_load`; `xcd_swizzle` for HBM channel
imbalance.

## 7. MFMA scheduling

- `sched_mfma(N)`, `sched_dsrd(N)`, `sched_dswr(N)`, `sched_vmem(N)`, fence `sched_barrier(0)`; group 1 vmem → MFMAs →
  1 ds_read → MFMAs, LDS writes at the tail.
- `enable_scheduler=True` +8–10% on async fat tiles; off can win for f16/bf16 with `num_acc_n ≤ 2`. Measure both.
- FP8: K64 micro-step = 2 × K32 MFMA; gfx950 adds MFMA-scale.

## 8. Epilogue

Direct store default; CShuffle for `tile_n ≥ 128`. Fuse bias/activation/scale/quant here (`fusion-recipes.md` §4).

## 9. Autotune and measurement

`flydsl/autotune.py` (Triton-style; `kernels/norm/rmsnorm_autotune.py`, `softmax_autotune.py`). Compiled handle,
60–80 iterations, median of 7; `scripts/compare_benchmark.py`; `bisect-perf-regression` skill. Targets: MFMA ≥ 40%
of the hot loop, VGPRs ≤ 256, no spill, no LDS conflicts.

Deeper: ROCm/FlyDSL `.claude/skills/` (`flydsl` plugin): `gemm-optimization`, `lds-optimization`,
`prefetch-data-load`, `kernel-trace-analysis`, `capture-kernel-trace`, `isa-resource-diff`, `bisect-perf-regression`,
`oob-detection`.
