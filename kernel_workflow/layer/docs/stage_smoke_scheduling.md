# Stage smoke scheduling: parallel stages (C) and shared layer weights (D)

`stage_scaffold.py smoke` judges every stage dir of a Contract with three to four unittest legs (native candidate
with up to two re-times, wrong candidate, native with the KV write skipped). Each leg opens three `RankPool`s
(native refs, native, candidate), and every rank of every pool used to build layer L itself. On a TP4 layer the
legs ran one after another, each under its own GPU lock. Two independent speed-ups change only *how* the legs are
scheduled and *where layer L's weights come from*; the legs, their checks, bands, negative controls and the verdict
rules (`smoke_stage` / `judge_stage`) are unchanged.

## Switches

| switch | default | off |
|---|---|---|
| `smoke --parallel N\|auto`, env `MK_SMOKE_PARALLEL` | `auto` | `--parallel 1` |
| `smoke --share-weights / --no-share-weights`, env `MK_SMOKE_SHARE_WEIGHTS` | on | `--no-share-weights` / `0` |
| `smoke --serial` | | both off: the smoke exactly as before (each leg its own `gpu_lock.sh`, stage after stage, no new env, no new smoke.json field) |
| `MK_SMOKE_RANK_THREADS` | 4 | `OMP_NUM_THREADS` of the legs of a parallel smoke, unless the caller set it |
| env `MK_STAGE_GATE_SHARE_WEIGHTS` (stage_gate.py) | on | `0`: the gate's legs build their weights per pool rank, as before |

`stage_gate.py` already runs its legs back to back under one lease of the TP group; on a live-prefix layer task
it now starts the same weights holder (D below) for them and writes its report to `gate_work/weights_share.json`.
The gate's legs, order and verdicts are unchanged.

`refresh` and the workflow call `smoke` without flags, so they get the defaults; the command lines in
`roles/layer_architect.md` are unchanged and still valid.

## Modes

* **serial** (`--serial`, or a TP=1 layer whose pool has one GPU): as before.
* **held** (a TP>1 layer, anything but `--serial`): one lease of the TP group for the whole smoke, taken the way
  `stage_gate.py` takes its legs' lease: `gpu_lock.sh <pool> tp_group_lock.py --task <layer> -- stage_scaffold.py
  smoke-legs ...` (leader first, then the other members in sorted order, as for every other user of the locks),
  retried `LOCK_TRIES` times; a lock / IPC fault of the lease is a `no_verdict` row for every stage. Inside it:
  * **C**, three phases. Every stage still runs on all ranks of the group (rank r replays rank r's shard of the TP
    layer, so a tp=1 stage cannot move to one GPU).
    * A: the correctness-only legs (native `--correctness`, wrong, skipped KV write) of up to N tp=1 stages at
      once (`auto` = the GPUs of the group, at most what fits in 85 % of the free VRAM at `MK_SMOKE_LEG_VRAM_GB`,
      default 50 GB per leg: one MiMo full_moe leg peaked at ~49 GB per GPU). Each concurrent leg has its own
      rendezvous port slice (`MK_PORT_RANGE`), work copies and logs; `OMP_NUM_THREADS` 4 unless set.
    * B: the native-vs-native timings of those stages, one after another with nothing else alive on the group:
      the first timing and the re-times (same rules, up to 3), each a `--benchmark` leg like the serial smoke's
      re-times (`<stage>.native.t0.log`, `.t1`, `.t2`). Measured: another leg's idle pools alone slow a ~20 us
      kernel by ~10 us and make the stub timing contended (back-offs, re-times), so a timing never shares the GPUs.
    * C: stages with tp > 1 (a cross-rank reduction), and a phase-A stage that failed with a GPU out-of-memory in
      its logs, whole and alone (the serial legs).

    An exception in one stage's legs fails that stage only. The verdict rules (`judge_stage`) are the serial ones;
    for the same leg outcomes phase A + B judge exactly as `smoke_stage` (tests/test_smoke_parallel.py).
  * **D** (a live-prefix layer task: `ut_mode lite`, `input_source prefix`): `weights_share.py serve` runs on every
    rank of the group (the pool ranks' own env), sets up the distributed runtime as `LayerEnv.build` does
    (`prefix_live.runtime_init`), calls `prefix_live.weights_for` once and keeps the payload in one `hipMalloc`
    buffer per rank. Pool ranks (`stage_cases.py` routes the layer task's `prefix_live.weights_for`
    through `weights_share.install`) compute the cache key, ask their rank's holder on an
    abstract unix socket, and on an equal key open the buffer (`hipIpcOpenMemHandle`), copy every storage into
    their own device tensors (same dtype, shape, stride, offset) and close it. Any miss is the vehicle, as before.
* **gpus** (a TP=1 layer with a multi-GPU pool): up to N stages at once, each leg through `gpu_lock.sh` on the pool
  (its own GPU, exclusively). No holder.

smoke.json keeps its rows, order and fields; held / gpus mode add `schedule` (top level: mode, parallel, VRAM cap,
which stages ran in parallel / alone / were re-run alone, the holder's report, wall time; per row: slot and the
correctness / timing windows). A stage timed in phase B also has `native.timing_logs`.

## Weights never on disk

The holder keeps the weights in GPU memory; the clients copy them device to device. No `.pt`, `npy`,
`safetensors`, `/dev/shm` / tmpfs file or task-dir cache is written; the socket lives in the abstract namespace. The
checkpoint stays the only source. The cache key (`weights_share.key_detail`): the pruned checkpoint's real path,
index / config sha256 and every shard's size + mtime, the task's checkpoint pin (`facts/checkpoint.json`), layer,
kept layers, TP size and rank, target class, the regime's engine args and env, the live `VLLM_ROCM_*` /
`VLLM_USE_*` / `AITER_*` env, the sha256 of the task's `prefix_live.py` / `layer_capture.py` /
`prune_checkpoint.py`, `prefix_live.VERSION`, torch / HIP / vLLM versions and the GPU arch. A different key is a
miss (the rank builds the vehicle). The holder takes its buffer's sha256 at publish and at exit (`schedule.share.
unchanged`); `MK_WEIGHTS_SHARE_AUDIT=1` makes every client also build the vehicle and compare the two payloads byte
for byte (evidence runs only; `schedule.share.clients.audit_identical`).

## Not done

A resident multi-stage `RankPool` (one set of rank processes serving every stage's legs) would also save the
imports / framework setup of every pool, but needs re-binding overlays, candidate fences and the cases module inside
a live process -- the legs' isolation the gate relies on. See `<dev>/contract_speedup/REPORT.md`.
