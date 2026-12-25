# 07 — From a kernel gain to a serving gain

Source: Muse Spark attention/MoE mega kernels in sglang, MI355X TP4/EP4, DFLASH (8 draft tokens),
HiCache, InferenceX AgentX, images 1027 and 1106 (kernel numbers `05` §E-§F).

## 1. The chain a kernel gain has to survive

```
kernel speedup on a block        (UT: attn 1.07-1.34x, MoE 1.07-1.14x)
  x share of the forward the block is      -> per-step saving (verify 6-16% faster at batch 3-8)
  x share of steps the kernel covers       -> batch-size distribution of the recipe
  x share of GPU time in that forward type -> verify vs draft vs prefill
  -> GPU time saved (measured 0.2% .. 5.5%)
  -> throughput only if the server is the bottleneck, else interactivity / latency
```
Each factor can be zero alone; measure all before promising an e2e number.
The UT speedups on the first line are Muse mega kernels against already-tuned blocks. A single kernel far above
its roofline floor (generic path, fallback config, redundant reads) is priced from that gap instead
(`fusion-analysis` Step 5); on GLM-5.2 MI355X authored rewrites measured 1.9× (sparse MLA) and 3.7× (paged MQA
logits) where a 1.1–1.3× tuning prior had been assumed.

## 2. Predict, then confirm with a probe

- Log per-forward GPU time on rank 0 in serving (forward type, batch, tokens, seq lens, gpu_ms).
- Sweep the UT at the probe's batch sizes and KV lengths; predict saving = Σ count(bs) x saving(bs).
- Compare with the candidate server's probe. Muse: predicted vs probed verify saving 6.4/5.5% (c10),
  9.4/7.5% (c16), 8.3/5.1% (c24), 5.9/5.0% (c28), 0.4/0.3% (c36, 5% covered), 3.1/2.3% (c40); per
  batch c16 bs8 5.13 vs 5.05 ms. Judge the kernel by per-step probe time, the deployment by the
  official metric.

## 3. Coverage decides more than speedup
- Kernels covered verify batch <= 8 (M <= 64): c16 +7.9% throughput / +15.2% P90 interactivity; c36
  (5% covered) -1.3% / -0.1%.
- An unknown production path at <= 16 rows made both kernels fall back for batch 1-2 (53% of verify
  time at c10); only the serving probe found it.
- Plan the bucket range from the recipe's batch distribution before writing the kernel.

## 4. Throughput vs interactivity
AgentX replays traces at fixed concurrency (offered work set by the client): a faster step shows
first as interactivity at low concurrency; throughput rises only if requests queued or conversations
progress further in the fixed 3600 s. Compare only full-length (3600 s) runs.

## 5. Noise and alignment
- base vs base: throughput ±3%, P90 interactivity ±1.5%; 2-3% gains are unresolvable with one run/arm.
- A/B: base and candidate concurrently on two 4-GPU halves, swap halves per point; start the second
  server after the first is ready (concurrent init OOMed).
- Align the local base with official CI (image, recipe, client seed, metric script; Muse matched
  within ±1.5%). Drop points hitting a cliff local runs don't reach (c36 HiCache host-cache limit:
  prefix hit 0.86 -> 0.5, TTFT 300-700 s).
- Check for foreign GPU users before long runs (NCCL timeouts on both arms).

## 6. The recipe and image move under you (1027 -> 1106: no measurable gain, same kernels)
- c6/c10 moved to TP8 + monokernel, c16/c24 removed: the TP4 kernels' best points disappeared.
- c40 median running batch 9 -> 15: coverage 41% -> 8% (78%/92% of busy time above 8 requests at c36/c40).
- Page size 16 -> 128: the attention kernel indexed 16-token pages only.
- Production got ~38-47% faster per GPU: at c28 (same load) verify saving 6-16% -> 3-11%, e2e est.
  2-3%, inside noise.

Rules: re-measure against every new image's production path; re-derive coverage from the new
recipe (CI `num_running_reqs`, `num_queue_reqs`); state which §1 factor went to zero; read the queue
metric, don't infer queueing from step counts.

## 7. Serving constraints the UT does not show
- **Memory**: IPC buffers and per-layer state cut the KV pool 2.4-3.6%; 32-bit KV offsets needed a
  token cap until widened to 4 GiB pools.
- **Accuracy**: FP8 QKV at all M (production bf16 at M <= 32): relL2 3.3e-2 vs 3e-3; GSM8K 95.00 vs
  94.54% (p ~0.38). Run a task eval, not only relL2.
- **Distributed state**: faster kernels turned a DFLASH TP desync into an all-reduce deadlock; fix
  (broadcast draft tokens before verify, committed tokens after acceptance) went into both arms.
- **Graphs**: launches run back-to-back (~8 µs gap per replay only); launch reduction alone ~0.
