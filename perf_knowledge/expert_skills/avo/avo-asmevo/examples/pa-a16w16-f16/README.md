# Example: `pa-a16w16-f16`

aiter's legacy paged-attention kernel `pa_a16w16_f16.co` (`pa_kernel_func`, gfx942,
fp16 Q/KV, GQA 8, block size 16), ~53 µs on MI300X for the captured shape
B=64, ctx=2048, H=8, HKV=1, D=128 (grid 1×64, 224-byte kernarg).

Nothing binary is committed here. Provide a task directory that holds

```text
<task-dir>/pa_a16w16_f16.co        sha256 5e754a6a…7c3c (see handoff.json)
<task-dir>/capture/                kerncap capture of that dispatch (~219 MB)
```

The K0 is aiter's `hsa/gfx942/pa_a16w16_f16.co`. The capture was produced with
`kerncap extract pa_kernel_func --cmd "<pa_driver.py>" --language hip` from a driver
that reproduces aiter `a5922d1e8`'s `asm_pa.cpp` launcher through
`hipModuleLaunchKernel`; the output is deterministic across replays.

```bash
python3 ../run_example.py pa-a16w16-f16 --task-dir <task-dir> --dry-run
python3 ../run_example.py pa-a16w16-f16 --task-dir <task-dir> --gpu-ids 0 --budget-s 3600
```

`run_example.py` stages a copy of the `.co` (plus `pa_a16w16_f16.kernels.txt`) into
the output directory and references the capture in place (`capture_dir`), so neither
the GEAK checkout nor `<task-dir>` is written to.
