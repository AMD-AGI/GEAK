# 08 — Shipping a persistent cross-rank kernel as a library op

Review findings from upstreaming the Muse attention-block kernel (aiter PR #7870) and the MoE tail
all-gather; a happy-path UT misses all of them.

## 1. Placement
HIP kernels to the kernel library (aiter); model integration to the framework (sglang) as a separate
PR; independent kernels in separate PRs. Op is opt-in (nothing dispatches to it unless constructed).

## 2. Host-side checks
- Explicit exceptions (`ValueError`, `NotImplementedError`), never `assert` (stripped by `python -O`).
- Check every indexed tensor: device, shape, dtype, contiguity, layout (KV pool, block-table stride,
  scale views), finite positive scalars.
- **Per-call checks depend only on values identical on every TP rank**, so all ranks refuse together.
  Index value checks (pages, slots, positions) are collective and opt-in (`validate_indices=True`,
  all-gather of the verdict).
- Check the bound device (arch, CU count), not the current one; launch under `torch.cuda.device(self.device)`.
- Static softmax headroom: `max_log2_score < 126 - log2(max_keys) - log2(448)` for FP8 V, from
  q_scale / sm_scale (`02` G3).
- Capacity limits as named constants checked on host (`MAX_KV_STEPS`, `MAX_WINDOW`, `PID_MAX`), plus
  an optional host bound (`kv_tokens`) for eager callers.

## 3. Collective lifecycle
- Setup is collective: record per-rank failures (build, alloc, IPC open), all-gather, raise on every
  rank, release partial state (close peer mappings, barrier, free).
- `close()`: synchronize, barrier, close peer handles, barrier, free, unload.
- Document the NCCL-like residue: a rank failing after the checks leaves peers waiting until the spin bound.

## 4. In-kernel bounds
- Every spin bounded (600 s in production) and records site, epoch, observed value before trapping;
  record-only build (`FAIL_TRAP=0`, short bound) for diagnosis.
- Bound > per-rank start skew (`run_perftest` / `torch.profiler` skews starts).
- Invariant violations (out-of-range page id, steps above table size) trap with a code.
- Under a graph only the kernel's own bounds protect replays; say so in the docstring.

## 5. Tests (library UT standard)
- Library UT style: `@benchmark`, `run_perftest` with rotating weight/KV/input copies (cold L2),
  markdown summary, non-zero exit on failure, skip on other archs.
- Check every output (main, residual stream, KV written, FP8 copy + per-row scale); graph replays
  with alternating inputs.
- Edge profiles: lengths around page/window edges, a small window where one missing key moves the
  output (~10% at window 8; caught an off-by-one), max context (1M tokens x 8 requests), real-trace quantiles.
- Each bad input rejected on every rank, incl. a bad value on rank 0 only; another current device
  gives identical results.
- Run the full suite twice; report intermittent hangs as unresolved, not hidden.
- Target repo's pinned linters (ruff, black) before pushing.

## 6. PR description
Behavior and intent, exact validation command and result, explicit unverified scope (archs, TP/page
sizes, trap paths not injected, replays beyond capacity); e2e numbers with their noise floor and
where the gain does not apply, with the factor that went to zero (`07` §6).
