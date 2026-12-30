# GPU use

Every GPU lease on a node takes the host lock of each card it uses (`gpu_cards.py`).
Card N is the N-th GPU node of ROCm's KFD topology. Optimize slots, UT waves and
`gpu_run.py` use the same lock directory and card numbers, so their leases exclude one another.

```bash
python3 "$WORKLOAD_ROOT/stages/_shared/gpu_run.py" -n <cards> [--gpus <allowed cards>] -- <command...>
python3 "$WORKLOAD_ROOT/stages/_shared/gpu_run.py" status
```

The command sees only its cards, numbered from 0. The cards are returned after its whole
process tree has exited. Do not set `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` or
`CUDA_VISIBLE_DEVICES` yourself. Exit 75 means no cards came free within `--wait`; waiting
reserves nothing, so a wide request can wait behind narrow ones. Read `status` before
choosing a width.

| Work | Lease |
| --- | --- |
| Single-card kernel probe, UT or benchmark | `-n 1` per command |
| Multi-card kernel (monokernel, collective) | `-n <world>` for the full test; `-n 1` for single-rank probes |
| Serving profile or benchmark | `-n <TP x DP> -- bash <script>` that starts, measures and stops the server |
| Final A/B, baseline or cold verification | every card of the node, with no other lease in `status` |
| Optimize campaign / UT wave | Docker `scheduler.py` slots and `ut_wave.py gpu` lease cards themselves |

Run `gpu_run.py` where the cards are mounted; a container without GPUs has nothing to lease.
Every container that leases cards must mount the same host directory at the same path
(`KERNEL_EXTRACT_LOCK_DIR`, default `/tmp/team_gpu_locks`). Inside a lease
(`GEAK_GPU_LOCKED_SET`), `gpu_run.py` shares out that lease's cards only.
