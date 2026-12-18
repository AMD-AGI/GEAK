# AsmEvo examples

Each case directory holds a `handoff.json` template and a README. Binary inputs and
kerncap captures are **not** committed (captures are hundreds of MB); pass a task
directory that holds the K0 code object and its `capture/`.

```bash
python3 run_example.py <case> --task-dir <dir-with-K0-and-capture> --dry-run
python3 run_example.py <case> --task-dir <dir> --gpu-ids 0,1 --budget-s 7200
```

`run_example.py`:

1. checks the K0 in `--task-dir` against the template's `k0_sha256`;
2. stages a copy of K0 (and a `<name>.kernels.txt` with the template's symbol) into
   `<output-root>/<case>/kernel/` — outside the GEAK checkout;
3. points `capture_dir` at `<task-dir>/capture` (read-only, never copied);
4. resolves `exp_root` under `<output-root>/<case>/` and delegates to
   `../avo-asmevo-impl/run_geak_asmevo.py`.

`<output-root>` defaults to `<GEAK>-runs/avo-asmevo-examples` (override with
`ASMEVO_EXAMPLE_RUNS_ROOT`). `--task-dir` may also come from `ASMEVO_EXAMPLE_TASK_DIR`.

| case | kernel | K0 | capture |
| --- | --- | --- | --- |
| `pa-a16w16-f16` | aiter paged attention a16w16 fp16, gfx942 | 18 KB `.co` | ~219 MB |
