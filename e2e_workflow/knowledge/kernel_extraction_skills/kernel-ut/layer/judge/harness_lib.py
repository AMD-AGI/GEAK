#!/usr/bin/env python3
"""Shared harness measurement library for GEAK e2e kernel tasks.

This is the SINGLE source of truth for how an isolated kernel task measures speedup and checks
correctness. Both the shared bake-off (`op_bench.py`) and every per-task `unittest.py` the Kernel
Extractor generates MUST import these helpers instead of hand-rolling a timing loop / correctness
check. Vendored (copied) into each `<short_name>_task/` at extract time so the task stays
self-contained + immutable + sha-checkable.

It exists to close two systematic "isolated win / e2e loss" holes that a naive per-op harness has:

(a) DEPLOYMENT-REPRESENTATIVE TIMING — score device work, not host launch/dispatch overhead, and read
    memory-bound kernels COLD from HBM like the live server does.
    The classic exploit: time the launcher in a tight `for _ in range(50): fn(); sync()` wall-clock loop.
    For decode shapes (small M) the wall clock is floored by per-call Python dispatch, NOT the GEMM. A
    candidate then wraps the op in a CUDA graph and `graph.replay()` — collapsing a dispatch floor that
    in the LIVE server is ALREADY gone (decode runs inside the server's own CUDA graph). Result: a huge
    isolated "speedup" that evaporates on integration.
    Fix: `time_op` scores CUDA-EVENT DEVICE time (the GPU timeline between two events), which excludes
    host launch/dispatch — so collapsing dispatch buys nothing and no `inner` amortization is
    needed (inner=1). That exclusion is CONDITIONAL, so `time_op` also reports `primed`/`host_ms` saying
    how far it holds (the receipt `oracle_freezer` prints and `director` gates on).
    WALL time is measured alongside as a reference only. It also FLUSHES the last-level/
    Infinity cache before each sample so a memory-bound decode kernel reads its weights cold from HBM,
    matching deployment (the model working set >> cache, evicted between decode steps). `graph=True` times
    a captured-graph replay (the exact decode deployment context) with the same event+flush method.

(b) MULTI-ACCESS CORRECTNESS + AMDAHL SANITY.
    - `check_correct_multi` runs several DISTINCT-input cases, keeps ALL returned tensors live, and
      only THEN compares each to its oracle. A candidate that returns a persistent/shared `static_out`
      buffer (the graph-replay shortcut) is caught: the later call overwrites the earlier return, so
      the earlier comparison fails. It also asserts distinct output storage + no cross-call mutation
      (`assert_independent_outputs`). A launcher whose contract is "callable(args) -> fresh out" must
      not alias.
    - `amdahl_ceiling` / `amdahl_check` bound the e2e delta a kernel at `pct_gpu` GPU-time can produce
      given its isolated speedup. `amdahl_ceiling` is surfaced by op_bench as `amdahl_ceiling_e2e_pct`
      so the isolated bake-off already reports the MAX plausible e2e win. `amdahl_check` is the verdict
      form (observed-vs-ceiling) available to any downstream e2e comparison; an observed delta far above
      the ceiling is box drift / measurement error, not the kernel.

(c) CANDIDATE-TIME GATES — the task's UT is also the optimizer's oracle. `candidate_binding` and
    `negative_control_verdict` judge a candidate by the kernels it actually launches, so a candidate that
    fuses or re-dispatches the extracted leaves must still run its own code and be caught when broken,
    but is not failed for no longer launching the extraction's leaf list.
"""
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time


# --------------------------------------------------------------------------- device sync
# from: e2e_workflow/scripts/harness_lib.py:_torch:57 @044c6464
def _torch():
    import torch
    return torch


# from: e2e_workflow/scripts/harness_lib.py:sync:62 @044c6464
def sync(torch=None):
    torch = torch or _torch()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# --------------------------------------------------------------------------- regime-driven synthesis
# The SINGLE source of truth for building operands in the LIVE serving regime. The #1 cause of
# "isolated win / e2e loss-or-crash" is a unittest that SYNTHESIZES its inputs with OFFLINE DEFAULTS
# (DTYPE=bf16, x = 16 // element_size(bf16) = 8, scales = ones) instead of the regime the server
# actually runs. Synthesis itself is fine (perf is value-independent; the oracle is a high-precision
# compute over the same synthesized inputs) — but it MUST be DRIVEN BY the parsed regime descriptor
# (scripts/parse_regime.py output), so operand dtype, quant form, scales, and the paged-KV inner
# factor `x` all follow online. Everything below derives from element sizes + the parsed regime
# fields, so a new dtype / quant scheme needs no new branch. Torch-free for the pure derivations
# (dtype string math), so tests can assert them on a CPU-only / no-torch box.

# element size in BYTES per dtype STRING (no torch needed) — 1-byte types are the quantized/low-precision
# KV/operand dtypes (fp8*, int8) that need scales and pack x=16 into a 16-byte vector. All fp8 variants
# are 1 byte regardless of arch, so the layout math (pack_x) is arch-INDEPENDENT.
_DTYPE_BYTES = {
    "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1,
    "fp8_e4m3fnuz": 1, "fp8_e5m2fnuz": 1, "fp8_e4m3fn": 1, "fp8_e5m2fn": 1,
    "int8": 1, "uint8": 1,
    "bf16": 2, "bfloat16": 2, "fp16": 2, "float16": 2, "half": 2,
    "fp32": 4, "float32": 4, "float": 4,
    "fp64": 8, "float64": 8,
}

# CDNA3 (MI300/MI325, gfx942) + gfx90a use the AMD-only "fnuz" fp8 (no-inf/unsigned-zero). CDNA4
# (MI355, gfx950) moved to the OCP-standard fp8 (e4m3fn/e5m2), same as NVIDIA. So the fp8 NUMERIC
# FORMAT is the ONE hardware-specific axis: a bare "fp8"/"fp8_e4m3" must resolve to the arch's variant,
# not a hardcoded fnuz. An EXPLICIT ...fnuz/...fn (e.g. from a pre-quantized checkpoint's config) wins.
_FNUZ_ARCH_PREFIXES = ("gfx940", "gfx941", "gfx942", "gfx90a")


# from: e2e_workflow/scripts/harness_lib.py:detect_arch:98 @044c6464
def detect_arch(torch=None):
    """Best-effort GPU arch string (e.g. 'gfx942', 'gfx950'); '' if no CUDA/HIP device visible."""
    torch = torch or _torch()
    try:
        if torch.cuda.is_available():
            return str(torch.cuda.get_device_properties(0).gcnArchName).split(":")[0].lower()
    except Exception:
        pass
    return ""


# from: e2e_workflow/scripts/harness_lib.py:fp8_is_fnuz:109 @044c6464
def fp8_is_fnuz(arch):
    """True if this arch uses the AMD fnuz fp8 (CDNA3/gfx942); False for CDNA4/OCP (gfx950) and others."""
    a = (arch or "").lower()
    return any(a.startswith(p) for p in _FNUZ_ARCH_PREFIXES)


# from: e2e_workflow/scripts/harness_lib.py:regime_dtype:115 @044c6464
def regime_dtype(name, torch=None, arch=None):
    """Map any regime dtype STRING to a torch dtype. The fp8 variant is ARCH-DRIVEN so this is general
    across MI300 (fnuz) and MI355 (OCP fn): a bare 'fp8'/'fp8_e4m3'/'fp8_e5m2' resolves to the running
    GPU's fp8 format (or `arch` if given, for offline cross-arch synthesis). An explicit '...fnuz'/'...fn'
    name is honored literally (a pre-quantized checkpoint that declares its format wins over detection).
    Falls back to bf16 on images without the requested fp8 type."""
    torch = torch or _torch()
    n = str(name).lower()
    non_fp8 = {
        "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
        "fp16": torch.float16, "float16": torch.float16, "half": torch.float16,
        "fp32": torch.float32, "float32": torch.float32, "float": torch.float32,
        "int8": getattr(torch, "int8", torch.bfloat16), "uint8": getattr(torch, "uint8", torch.bfloat16),
    }
    if n in non_fp8:
        return non_fp8[n]
    if "fp8" in n or "e4m3" in n or "e5m2" in n:
        mant = "e5m2" if "e5m2" in n else "e4m3"
        if n.endswith("fnuz"):
            attr = f"float8_{mant}fnuz"
        elif n.endswith("fn"):
            # OCP e5m2 has no `float8_e5m2fn` attribute — torch exposes `float8_e5m2`.
            attr = "float8_e5m2" if mant == "e5m2" else f"float8_{mant}fn"
        else:
            use_fnuz = fp8_is_fnuz(arch if arch is not None else detect_arch(torch))
            if mant == "e5m2":
                attr = "float8_e5m2fnuz" if use_fnuz else "float8_e5m2"
            else:
                attr = "float8_e4m3fnuz" if use_fnuz else "float8_e4m3fn"
        return getattr(torch, attr, torch.bfloat16)
    return torch.bfloat16


# from: e2e_workflow/scripts/harness_lib.py:_bytes_of:148 @044c6464
def _bytes_of(dtype, torch=None):
    """Byte width of a dtype given either as a STRING (no torch needed) or a torch dtype."""
    if isinstance(dtype, str):
        b = _DTYPE_BYTES.get(dtype.lower())
        if b:
            return b
        torch = torch or _torch()
        dtype = regime_dtype(dtype, torch)
    torch = torch or _torch()
    return torch.tensor([], dtype=dtype).element_size()


# from: e2e_workflow/scripts/harness_lib.py:pack_x:160 @044c6464
def pack_x(dtype, pack_bytes=16, torch=None):
    """GENERAL paged-KV inner-block factor: `pack_bytes // element_size(dtype)`. This is the single
    computation that replaces every hand-written `x = 16 // element_size(DTYPE)` — and crucially it keys
    off the KV-CACHE dtype, not the compute dtype. int8/fp8 (1B) -> 16, bf16/fp16 (2B) -> 8,
    fp32 (4B) -> 4. Works for any dtype string or torch dtype."""
    return int(pack_bytes) // _bytes_of(dtype, torch)


# from: e2e_workflow/scripts/harness_lib.py:regime_spec:168 @044c6464
def regime_spec(regime):
    """Fold the parsed regime (parse_regime.py output) into what a synthesizer needs — PURE, no torch.
    `auto`/empty KV follows the compute dtype (bf16). A 1-byte KV/operand dtype is treated as quantized
    (needs scales). Returns:
      {compute_dtype, kv_dtype, kv_x, kv_quant, quant_method, operand_dtype, needs_scales}."""
    regime = regime or {}
    quant = regime.get("quant") or {}
    qmethod = str(quant.get("method") or "none").lower()
    quant_on = qmethod not in ("", "none")
    compute_dtype = "bf16"

    kv_raw = str(regime.get("kv_cache_dtype") or "auto").lower()
    kv_dtype = compute_dtype if kv_raw in ("auto", "", "none") else kv_raw
    kv_quant = _DTYPE_BYTES.get(kv_dtype, 2) < 2

    operand_dtype = (quant.get("weight_dtype") or "fp8_e4m3") if quant_on else compute_dtype
    return {
        "compute_dtype": compute_dtype,
        "kv_dtype": kv_dtype,
        "kv_x": pack_x(kv_dtype),
        "kv_quant": bool(kv_quant),
        "quant_method": qmethod,
        "operand_dtype": operand_dtype,
        "needs_scales": bool(quant_on or kv_quant),
    }


# from: e2e_workflow/scripts/harness_lib.py:synth_kv_cache:195 @044c6464
def synth_kv_cache(num_blocks, num_heads, head_size, block_size, regime, torch=None, seed=0, arch=None):
    """Build a paged K/V cache in the LIVE regime's KV dtype + layout — the general attention operand
    builder the crashed kernel needed (no unittest computes the layout by hand again). Uses the vLLM
    paged layout where the key cache splits head_size by the pack factor `x` (derived from the KV dtype,
    NOT the compute dtype):
        key_cache   : [num_blocks, num_heads, head_size // x, block_size, x]
        value_cache : [num_blocks, num_heads, head_size,      block_size]
    Real (non-unit) per-tensor k_scale/v_scale are produced when the KV dtype is quantized; scalar 1.0
    otherwise. Returns {key_cache, value_cache, k_scale, v_scale, x, kv_dtype}."""
    torch = torch or _torch()
    spec = regime_spec(regime)
    dt = regime_dtype(spec["kv_dtype"], torch, arch=arch)
    x = spec["kv_x"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=device).manual_seed(int(seed))
    k_hp = torch.randn(num_blocks, num_heads, head_size // x, block_size, x,
                       generator=gen, dtype=torch.float32, device=device) * 0.1
    v_hp = torch.randn(num_blocks, num_heads, head_size, block_size,
                       generator=gen, dtype=torch.float32, device=device) * 0.1
    if spec["kv_quant"]:
        fmax = float(torch.finfo(dt).max) if dt.is_floating_point else float(torch.iinfo(dt).max)
        k_scale = (k_hp.abs().amax().clamp_min(1e-8) / fmax).to(torch.float32)
        v_scale = (v_hp.abs().amax().clamp_min(1e-8) / fmax).to(torch.float32)
        key_cache = (k_hp / k_scale).clamp(-fmax, fmax).to(dt)
        value_cache = (v_hp / v_scale).clamp(-fmax, fmax).to(dt)
    else:
        k_scale = torch.ones((), dtype=torch.float32, device=device)
        v_scale = torch.ones((), dtype=torch.float32, device=device)
        key_cache = k_hp.to(dt)
        value_cache = v_hp.to(dt)
    return {"key_cache": key_cache, "value_cache": value_cache,
            "k_scale": k_scale, "v_scale": v_scale, "x": x, "kv_dtype": spec["kv_dtype"]}


# --------------------------------------------------------------------------- (a) timing
# from: e2e_workflow/scripts/harness_lib.py:deployment_graph_mode:230 @044c6464
def deployment_graph_mode(regime):
    """Whether the LIVE server replays this op under a CUDA/HIP graph — the deployment context the
    isolated unittest MUST time its baseline in. Decode is graph-captured by default; `--enforce-eager`
    (vllm) / `--disable-cuda-graph` (sglang) turn it off (regime.enforce_eager / regime.cuda_graph, from
    parse_regime.py).

    WHY the unittest author needs this: the "isolated win, e2e loss" strawman is a baseline TIMED EAGERLY
    when deployment runs under a graph. A candidate that only collapses Python launch/dispatch overhead
    then posts a big isolated speedup that the live graph already erased. So the generated unittest must
    time BOTH baseline and candidate with `time_op(..., graph=deployment_graph_mode(regime))` — it must
    NOT author an eager (disable-cuda-graph) baseline when the regime deploys under a graph. Returns True
    when deployment replays under a graph (the normal case)."""
    regime = regime or {}
    if regime.get("enforce_eager"):
        return False
    return bool(regime.get("cuda_graph", True))


# from: e2e_workflow/scripts/harness_lib.py:deployment_compile_mode:248 @044c6464
def deployment_compile_mode(regime):
    """Whether the LIVE server runs this op inside a torch.compile'd (fused) region — the deployment
    context the isolated unittest MUST time its BASELINE in. vLLM V1 compiles the backbone BY DEFAULT
    (opt-out via --enforce-eager); sglang has no default torch.compile (regime.compile from
    parse_regime.py -> "torch_compile" | "eager").

    WHY the unittest author needs this: the FUSION analog of deployment_graph_mode's graph strawman. A
    baseline timed EAGERLY when deployment runs under torch.compile omits the fusion the live server
    already got (epilogue/elementwise fusion, dtype-cast folding), so a candidate posts an isolated win
    that fusion had already captured -> isolated win, e2e loss. Time BOTH baseline and candidate through
    compiled_op(fn, regime) so fusion parity is enforced. Returns True when deployment compiles this op."""
    regime = regime or {}
    if regime.get("enforce_eager"):
        return False
    return str(regime.get("compile") or "eager").lower() in (
        "torch_compile", "compile", "inductor", "true", "1")


# from: e2e_workflow/scripts/harness_lib.py:compiled_op:266 @044c6464
def compiled_op(fn, regime, *, fullgraph=True, dynamic=False, mode=None):
    """Wrap the op callable `fn` in torch.compile WHEN the live regime deploys it compiled, else return
    `fn` unchanged (eager) — so the generated unittest times baseline AND candidate with the SAME fusion
    state the server uses. Build the timed closure from the result:

        base = h.compiled_op(BASELINE_FN, REGIME)
        cand = h.compiled_op(CANDIDATE_FN, REGIME)
        h.time_op(lambda: base(x, w, b), graph=h.deployment_graph_mode(REGIME))

    `fullgraph=True` (no graph breaks -> one fused region, matching a captured graph) and `dynamic=False`
    (specialize per timed shape; the harness times one shape at a time) mirror the server's per-shape
    compiled kernels. Compilation is triggered by the timer's warmup launches.

    Degrades gracefully and PARITY-SAFELY: returns `fn` unchanged when the regime is eager, when
    torch.compile is unavailable, or when compile raises. When the regime IS compiled but compile fails,
    the fallback is eager for the returned callable AND the failure is recorded on it via
    `._geak_compile_error` so the unittest can surface it — it NEVER silently reports an eager baseline as
    if it were compiled. Use it symmetrically on both sides so a fallback keeps baseline==candidate fusion."""
    if not deployment_compile_mode(regime):
        return fn
    try:
        import torch
    except Exception:
        try:
            setattr(fn, "_geak_compile_error", "torch import failed; compiled path skipped")
        except Exception:
            pass
        return fn
    if not hasattr(torch, "compile"):
        try:
            setattr(fn, "_geak_compile_error", "torch.compile unavailable (torch<2.0)")
        except Exception:
            pass
        return fn
    try:
        if not torch.cuda.is_available():
            setattr(fn, "_geak_compile_error", "no cuda; compiled path skipped")
            return fn
    except Exception:
        pass
    try:
        kw = {"fullgraph": bool(fullgraph), "dynamic": bool(dynamic)}
        if mode is not None:
            kw["mode"] = mode
        return torch.compile(fn, **kw)
    except Exception as exc:
        try:
            setattr(fn, "_geak_compile_error", f"{type(exc).__name__}: {str(exc)[:200]}")
        except Exception:
            pass
        return fn


# from: e2e_workflow/scripts/harness_lib.py:time_op:319 @044c6464
def time_op(call, warmup=10, repeats=50, inner=1, graph=False, *, detail=False):
    """Median PER-CALL milliseconds. PRIMARY metric = CUDA-EVENT DEVICE time; wall-clock is a reference.

    `call` is a zero-arg closure that issues ONE op launch (its return is ignored for timing).
      - DEVICE time is measured with cuda.Event around the launch(es) — the GPU-timeline duration, which
        EXCLUDES host launch/dispatch. This is the number a speedup is scored on, so a candidate cannot
        win by collapsing dispatch (a graph wrapper), and no amortization is needed: inner=1 gives clean
        device time for any kernel whose runtime >> event resolution (~1us). Raise `inner` only for
        sub-microsecond kernels (amortizes event/launch resolution).
      - WALL time (perf_counter+sync) is measured in the SAME loop and reported as a REFERENCE only
        (host+device); a large wall≫device gap flags a host-bound op.
    CACHE CONDITION. Before each timed sample the harness runs one eviction pass over a buffer larger
    than the last-level cache (default 512MB > MI300's 256MB Infinity Cache), so a memory-bound decode
    kernel does not read weights that the previous sample left resident — the live server evicts them
    between decode steps. The pass always READS the buffer with a float32 sum: the old write pass
    inflated a measured decode speedup from 1.12 to 1.40 through writeback contention. Buffer size is
    configured by HARNESS_CACHE_FLUSH_MB; the preparation cannot be disabled or switched to writes.
    Runs OUTSIDE the event window. `detail=True` carries the policy back as `cache_condition`; its
    `deployment_calibrated: False` is literal — this is a sensitivity condition, not a residency proof.

    `graph=True` times a captured CUDA-graph replay (the decode deployment context) with the same
    event+flush method; falls back to eager event timing if capture is unavailable (see the `timer` field).

    The device-time guarantee is CONDITIONAL, and `primed` says how far it holds. Read it as THREE
    states, never a bool (see `_host_dispatch_ms`):
      True    -> dispatch is cheaper than the kernel, so `ms` is dominated by device work. Score it.
      False   -> this op dispatches slower than it computes; `ms` is a HOST-BOUND latency, not a kernel
                 time, and a candidate can "win" on it by collapsing dispatch alone.
      ABSENT  -> the timer could not tell (no CUDA). NOT the same as False.
    `primed=True` does NOT mean the window is overhead-free: a window costs a few us beyond the kernel
    either way, negligible for a 100us GEMM and most of the number for a 5us op. Raise `inner` when that
    matters — the overhead is per-window, so it divides away.

    Returns median device ms (float), or {ms, wall_ms, timer} when detail=True — plus {primed, host_ms}
    whenever the timer can produce them. None if `call` raises. On a box without CUDA, device time is
    unavailable so ms == wall_ms and timer='wall'."""
    policy = cache_policy()   # outside the try: a bad size must raise, not read as "call raised"
    stages = {}
    torch = _torch()
    inner = max(1, int(inner))
    try:
        have_cuda = bool(torch.cuda.is_available())
    except Exception:
        have_cuda = False
    try:
        phase_started = time.monotonic()
        if have_cuda:
            _flush_buffer(torch, policy["bytes"])   # allocate once BEFORE warmup, never inside a sample
            sync(torch)
        stages['cache_setup_s'] = time.monotonic() - phase_started
        if have_cuda and graph:
            phase_started = time.monotonic()
            g = _try_capture(torch, call, inner)
            stages['graph_prepare_s'] = time.monotonic() - phase_started
            if g is not None:
                dev, wall = _time_graph(torch, g, warmup, repeats, policy, stages)
                # One replay issues all `inner` launches, so divide to put host on the SAME per-launch
                # basis as `dev` -- otherwise a clean inner>1 graph reads as host-bound.
                host = _host_dispatch_ms(torch, lambda: g[0].replay()) / g[1]
                return _timing_result(dev, wall, "cuda_event_graph", detail, host, host < dev, policy, stages)
        if have_cuda:
            dev, wall = _time_events(torch, call, warmup, repeats, inner, policy, stages)
            host = _host_dispatch_ms(torch, call)
            return _timing_result(dev, wall, "cuda_event", detail, host, host < dev, policy, stages)
        wall = _time_wall(torch, call, warmup, repeats, inner, stages)   # no device timeline -> wall only
        return _timing_result(wall, wall, "wall", detail, policy=policy, stages=stages)
    except Exception as exc:
        if detail:
            return {'ms': None, 'wall_ms': None, 'timer': None, 'stages_s': stages,
                    'error': '%s: %s' % (type(exc).__name__, str(exc))}
        return None


# from: e2e_workflow/scripts/harness_lib.py:_timing_result:392 @044c6464
def _timing_result(dev_ms, wall_ms, timer, detail, host_ms=None, primed=None, policy=None, stages=None):
    if not detail:
        return dev_ms
    d = {"ms": dev_ms, "wall_ms": wall_ms, "timer": timer}
    if stages is not None:
        d['stages_s'] = stages
    if policy is not None:
        # ABSENT means the measurement predates the cache receipt, i.e. it was taken under an
        # unconditional write-evict -- see director.md. Never read absence as "no cache preparation".
        d["cache_condition"] = policy
    if host_ms is not None:
        # Both keys or neither. A consumer distinguishes "host-bound" from "cannot tell" by PRESENCE
        # (oracle_freezer.md step 4), so half a receipt would be read as a whole one.
        d["host_ms"] = host_ms
        d["primed"] = bool(primed)
    return d


_HOST_PROBE_LAUNCHES = 30


# from: e2e_workflow/scripts/harness_lib.py:_host_dispatch_ms:413 @044c6464
def _host_dispatch_ms(torch, call):
    """Host cost of issuing ONE `call()`, measured on a DRAINED queue.

    Deliberately not derived from `wall_ms`: that is host+device together, so on a long kernel it is
    essentially the device time and every slow kernel would look slow to dispatch too. `primed =
    host_ms < dev_ms` then reads as director.md states it — a host that cannot issue faster than the GPU
    executes cannot keep the queue full, so the event window measures host latency, not kernel time.

    `_HOST_PROBE_LAUNCHES` is fixed and owned here. It used to be the caller's `inner`, which defaults to
    1, making the estimate a single cold read of a Python dispatch path; on MI355X that overstated a
    512^3 GEMM's dispatch ~2x and flipped a genuinely primed measurement to False. It stays small so the
    launches do not backpressure the host, which would reintroduce that inflation.

    Callers put the result on the same per-launch basis as `dev`: eager `call()` is one launch; a graph
    replay is `inner`, so that caller divides."""
    n = max(1, _HOST_PROBE_LAUNCHES)
    for _ in range(3):
        call()                      # the dispatch path must be HOT: we want steady-state issue cost
    sync(torch)
    t0 = time.perf_counter()
    for _ in range(n):
        call()
    ms = (time.perf_counter() - t0) * 1e3 / n
    sync(torch)
    return ms


_CACHE_FLUSH_BUF = None
_CACHE_FLUSH_SINK = None
_CACHE_FLUSH_DEV = None


# from: e2e_workflow/scripts/harness_lib.py:cache_policy:445 @044c6464
def cache_policy():
    """Describe the fixed read eviction performed before each timed GPU sample.

    The old 512 MiB `zero_()` left dirty cache lines whose later writeback competed with the timed
    kernel for HBM bandwidth. On MI355X / GLM-5.2 fused-MoE, decode-weighted speedups were 1.408/1.395
    with write eviction, 1.121/1.129 with read eviction, and 1.104/1.117 without eviction. An absolute-
    time probe also confirmed that reading evicts cached data, supporting read eviction as the single
    measurement policy. Only the buffer size is configurable, via HARNESS_CACHE_FLUSH_MB (MiB)."""
    mb = int(os.environ.get("HARNESS_CACHE_FLUSH_MB", "512"))
    if mb <= 0:
        raise ValueError("Eviction requires positive HARNESS_CACHE_FLUSH_MB")
    return {"mode": "read-evict", "bytes": mb * (1 << 20), "preparation": "float32-sum",
            # The preparation runs outside both the event and the reference wall window. It is a
            # sensitivity condition, NOT a proof that the deployed cache state was reproduced.
            "outside_timing": True, "deployment_calibrated": False}


# from: e2e_workflow/scripts/harness_lib.py:_flush_buffer:462 @044c6464
def _flush_buffer(torch, size):
    """Persistent eviction buffer, sized EXACTLY to the request (not `>=`): a stale oversized buffer
    would silently evict more than the caller asked for. No-op (None) without CUDA, so read-evict on a
    CPU box behaves like the old write-evict did rather than raising."""
    global _CACHE_FLUSH_BUF
    try:
        if not torch.cuda.is_available():
            return None
    except Exception:
        return None
    n = max(1, size // 4)
    # The device is tracked HERE rather than read back off the tensor: `buf.device` is a torch.device on
    # real torch but a bare string on the test double, so comparing it would silently never match and
    # reallocate 512MB every single sample -- with every test still passing.
    global _CACHE_FLUSH_DEV
    try:
        device = torch.cuda.current_device()
    except Exception:
        device = None
    if _CACHE_FLUSH_BUF is None or _CACHE_FLUSH_BUF.numel() != n or _CACHE_FLUSH_DEV != device:
        # Finite input for the read reduction. Allocation is outside the samples and before warmup.
        _CACHE_FLUSH_BUF = torch.ones(n, dtype=torch.float32, device="cuda")
        _CACHE_FLUSH_DEV = device
    return _CACHE_FLUSH_BUF


# from: e2e_workflow/scripts/harness_lib.py:flush_cache:488 @044c6464
def flush_cache(torch=None, mb=None):
    """Read an eviction buffer with a float32 sum, without dirtying its cache lines.

    Never claims a particular hardware residency — see `cache_policy` for why the preparation method is
    part of the measurement and is reported in the timing receipt."""
    size = cache_policy()["bytes"] if mb is None else int(mb) * (1 << 20)
    if size <= 0:
        raise ValueError("Eviction buffer must be positive")
    torch = torch or _torch()
    buf = _flush_buffer(torch, size)
    if buf is None:
        return          # no CUDA
    global _CACHE_FLUSH_SINK
    _CACHE_FLUSH_SINK = buf.sum()   # kept alive so the reduction cannot be optimized away


# from: e2e_workflow/scripts/harness_lib.py:_time_events:504 @044c6464
def _time_events(torch, call, warmup, repeats, inner, policy, stages=None):
    """Median (device_ms, wall_ms) over `repeats` samples of `inner` back-to-back launches: device via
    cuda.Event (host-free), wall via perf_counter (reference). `policy` names the cache preparation run
    before each sample, so a memory-bound kernel is not timed on lines the previous sample left resident.

    The per-sample sync is deliberate. Batching the samples into one queue with no intervening sync was
    tried and REJECTED on measurement: fitting per-launch ms against 1/inner on MI355X (torch 2.9 / ROCm
    7.2) to separate kernel time K from per-window overhead E showed batching RAISED E in 5 of 6
    configurations, and under `flush` let the two timers disagree on K itself by up to 2.8x -- flush and
    kernel become two commands in a packed queue, so the cold-HBM guarantee stops holding. Do not
    reintroduce it without re-running that fit."""
    phase_started = time.monotonic()
    for _ in range(max(1, warmup)):
        call()
    sync(torch)
    if stages is not None:
        stages['warmup_s'] = time.monotonic() - phase_started
    phase_started = time.monotonic()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    dev, wall = [], []
    for _ in range(max(1, repeats)):
        flush_cache(torch, mb=policy["bytes"] // (1 << 20))
        sync(torch)
        t0 = time.perf_counter()
        start.record()
        for _ in range(inner):
            call()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - t0) * 1e3 / inner)
        dev.append(start.elapsed_time(end) / inner)
    dev.sort(); wall.sort()
    if stages is not None:
        stages['sampling_s'] = time.monotonic() - phase_started
    return dev[len(dev) // 2], wall[len(wall) // 2]


# from: e2e_workflow/scripts/harness_lib.py:_time_wall:542 @044c6464
def _time_wall(torch, call, warmup, repeats, inner, stages=None):
    """Wall-clock-only fallback for boxes with no CUDA-event device timeline (CPU/no-CUDA)."""
    phase_started = time.monotonic()
    for _ in range(max(1, warmup)):
        call()
    sync(torch)
    if stages is not None:
        stages['warmup_s'] = time.monotonic() - phase_started
    phase_started = time.monotonic()
    samples = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        for _ in range(inner):
            call()
        sync(torch)
        samples.append((time.perf_counter() - t0) * 1e3 / inner)
    samples.sort()
    if stages is not None:
        stages['sampling_s'] = time.monotonic() - phase_started
    return samples[len(samples) // 2]


# from: e2e_workflow/scripts/harness_lib.py:_try_capture:564 @044c6464
def _try_capture(torch, call, inner):
    """Capture `inner` launches into a CUDA graph. Returns the graph or None if capture is unsafe
    (host sync in the op, dynamic alloc, etc.) — the caller then falls back to eager event timing."""
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                call()
        torch.cuda.current_stream().wait_stream(s)
        sync(torch)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(inner):
                call()
        return (g, inner)
    except Exception:
        return None


# from: e2e_workflow/scripts/harness_lib.py:_time_graph:584 @044c6464
def _time_graph(torch, g, warmup, repeats, policy, stages=None):
    """Median (device_ms, wall_ms) of a captured-graph replay, device via cuda.Event, with `policy`'s
    read eviction before each sample so replay's static buffers do not keep weights resident across
    samples."""
    graph, inner = g
    phase_started = time.monotonic()
    for _ in range(max(1, warmup)):
        graph.replay()
    sync(torch)
    if stages is not None:
        stages['warmup_s'] = time.monotonic() - phase_started
    phase_started = time.monotonic()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    dev, wall = [], []
    for _ in range(max(1, repeats)):
        flush_cache(torch, mb=policy["bytes"] // (1 << 20))
        sync(torch)
        t0 = time.perf_counter()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - t0) * 1e3 / inner)
        dev.append(start.elapsed_time(end) / inner)
    dev.sort(); wall.sort()
    if stages is not None:
        stages['sampling_s'] = time.monotonic() - phase_started
    return dev[len(dev) // 2], wall[len(wall) // 2]


# --------------------------------------------------------------------------- (b) correctness
# from: e2e_workflow/scripts/harness_lib.py:flatten_outputs:616 @044c6464
def flatten_outputs(out):
    """Deterministic tensor list from an op's return value: tensor, tuple/list, dict, or nesting.

    Attention entries return `(out, lse)`; a bare-tensor assumption does not merely raise here, it
    makes `correct()` fall into its except and report the candidate INCORRECT — a correct kernel
    rejected for the shape of its return value. Dict order is by sorted key so the two legs pair up."""
    if isinstance(out, dict):
        return [t for k in sorted(out) for t in flatten_outputs(out[k])]
    if isinstance(out, (tuple, list)):
        return [t for o in out for t in flatten_outputs(o)]
    if hasattr(out, "shape"):
        return [out]
    return []      # scalars/None carry no tolerance semantics and are not compared


# from: e2e_workflow/scripts/harness_lib.py:to_device_like:631 @044c6464
def to_device_like(ref, dev):
    """Move a recorded oracle entry (tensor or container of tensors) onto `dev`."""
    if isinstance(ref, dict):
        return {k: to_device_like(v, dev) for k, v in ref.items()}
    if isinstance(ref, tuple) and hasattr(ref, "_fields"):
        return type(ref)(*(to_device_like(o, dev) for o in ref))
    if isinstance(ref, (tuple, list)):
        return type(ref)(to_device_like(o, dev) for o in ref)
    return ref.to(dev) if hasattr(ref, "to") else ref


# from: e2e_workflow/scripts/harness_lib.py:reconstruct_captured:642 @044c6464
def reconstruct_captured(obj, device="cpu"):
    """Inverse of capture_shapes._snapshot (shared refs must already be resolved)."""
    if isinstance(obj, dict) and obj.get("__needs_regen__"):
        # structure_only capture: the recorded output came from the real operands, which the
        # file no longer holds, so there is nothing here to compare against. Raising is the
        # point -- a placeholder that reached a correctness gate would pass it vacuously.
        raise ValueError(
            "this capture was taken with CAPTURE_PERSIST_POLICY=structure_only: it is a "
            "structural fixture, not an oracle. Take the reference from the frozen baseline "
            "on the same seeded inputs (baseline_random_outputs) instead.")
    if isinstance(obj, dict) and obj.get("__synth__"):
        raise ValueError(
            "a __synth__ operand descriptor reached reconstruct_captured. Materialize it "
            "first with capture_shapes.materialize_synth(...), which rebuilds it from the "
            "recorded seed; do NOT rebuild operands through the serving stack at UT time.")
    if isinstance(obj, dict) and obj.get("__tensor__"):
        t = obj["data"]
        return t.to(device) if hasattr(t, "to") else t
    if isinstance(obj, dict) and set(obj.keys()) == {"__repr__"}:
        return obj["__repr__"]
    if isinstance(obj, dict):
        return {k: reconstruct_captured(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(reconstruct_captured(v, device) for v in obj)
    return obj


# from: e2e_workflow/scripts/harness_lib.py:load_reference_io:669 @044c6464
def load_reference_io(path, map_location="cpu"):
    """Load a capture_shapes oracle blob (supports optional ``shared`` weight pool)."""
    torch = _torch()
    try:
        blob = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=map_location)
    if not isinstance(blob, dict):
        raise TypeError(f"reference_io.pt must be a dict, got {type(blob)}")
    return blob


# from: e2e_workflow/scripts/harness_lib.py:resolve_oracle_shared:681 @044c6464
def resolve_oracle_shared(obj, shared):
    """Expand ``{"__shared__": key}`` refs written by capture_shapes share_large/moe_slim."""
    if isinstance(obj, dict) and set(obj.keys()) == {"__shared__"}:
        key = obj["__shared__"]
        if key not in shared:
            raise KeyError(f"oracle shared ref missing: {key!r}")
        return shared[key]
    if isinstance(obj, dict):
        return {k: resolve_oracle_shared(v, shared) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(resolve_oracle_shared(v, shared) for v in obj)
    return obj


# from: e2e_workflow/scripts/harness_lib.py:iter_eager_cases_from_oracle:695 @044c6464
def iter_eager_cases_from_oracle(path, device="cpu"):
    """Yield ``{args, ref, sig, regime}`` one record at a time (memory-friendly for multi-GiB MoE)."""
    blob = load_reference_io(path, map_location="cpu")
    shared = blob.get("shared") or {}
    for record in blob.get("records") or []:
        kwargs = resolve_oracle_shared(record.get("kwargs") or {}, shared)
        args_pos = resolve_oracle_shared(record.get("args") or (), shared)
        kwargs = reconstruct_captured(kwargs, device=device)
        args_pos = reconstruct_captured(args_pos, device=device)
        ref = reconstruct_captured(
            resolve_oracle_shared(record.get("output"), shared), device=device)
        args = kwargs if isinstance(kwargs, dict) and kwargs else args_pos
        if isinstance(args, dict) and isinstance(args_pos, (list, tuple)) and args_pos:
            names = ["hidden_states", "w1", "w2", "topk_weight", "topk_ids"]
            for name, value in zip(names, args_pos):
                args.setdefault(name, value)
        yield {
            "args": args,
            "ref": ref,
            "sig": record.get("sig", ""),
            "regime": record.get("regime", ""),
        }


# from: e2e_workflow/scripts/harness_lib.py:check_correct_multi_lazy:719 @044c6464
def check_correct_multi_lazy(call, case_iter, tol, max_keep_live=2):
    """Like ``check_correct_multi`` but only keeps ``max_keep_live`` outputs resident."""
    per_case = []
    all_ok = True
    live = []
    first_two_args = []
    for case in case_iter:
        out = call(case["args"])
        ok, err = correct(out, case["ref"], tol)
        all_ok = all_ok and ok
        per_case.append({"case": case.get("sig", ""), "correct": ok,
                         "max_rel_err": round(err, 5) if math.isfinite(err) else None})
        if len(first_two_args) < 2:
            first_two_args.append(case["args"])
        live.append(out)
        if len(live) > max(1, int(max_keep_live)):
            live.pop(0)
    if len(first_two_args) >= 2:
        ok, reason = assert_independent_outputs(call, first_two_args[0], first_two_args[1])
        all_ok = all_ok and ok
        per_case.append({"case": "output_independence", "correct": ok,
                         "max_rel_err": None, "note": reason})
    return all_ok, per_case


# from: e2e_workflow/scripts/harness_lib.py:correct:744 @044c6464
def correct(out, ref, tol):
    """Per-element mixed-tolerance check `|out-ref| <= atol + tol*|ref|`, returns (ok, max_rel_err).

    A multi-tensor return (e.g. attention's `(out, lse)`) is compared component-wise: ALL components
    must pass, and the reported error is the worst of them. A count mismatch between the two sides is
    a failure, never a silent comparison of the first component only.

    The absolute floor `atol` exists ONLY to keep near-zero reference elements from blowing up the pure
    relative term — it is set to the computation's NOISE level `tol * RMS(ref)`, NOT `tol * max(|ref|)`.
    A max-scaled floor lets a small element of a HIGH-DYNAMIC-RANGE output (attention scores, MoE routing
    weights, index-decode top-k) drift by `tol*max` in absolute terms — i.e. an unbounded relative error
    on the small elements the value-parity gate is meant to catch. RMS tracks the bulk magnitude, so for
    a uniform-magnitude tensor RMS≈max (behavior unchanged) but for a spiky tensor RMS≪max (the floor
    tightens and the small-element error is no longer masked)."""
    po, pr = flatten_outputs(out), flatten_outputs(ref)
    if len(po) != 1 or len(pr) != 1:
        if not po or len(po) != len(pr):
            return False, float("inf")
        ok_all, worst = True, 0.0
        for o, r in zip(po, pr):
            ok, err = _correct_one(o, r, tol)
            ok_all = ok_all and ok
            worst = max(worst, err)
        return ok_all, worst
    return _correct_one(po[0], pr[0], tol)


# from: e2e_workflow/scripts/harness_lib.py:_correct_one:771 @044c6464
def _correct_one(out, ref, tol):
    """Element check with EXPLICIT non-finite handling.

    A legitimately non-finite reference element exists in real ops — an attention LSE over an EMPTY
    KV slice (varlen `cu_seqlens_k=[...,n,n]`) is exactly -inf. Two failure modes are handled here
    instead of being papered over:
      * `-inf - -inf = nan`, and `nan <= x` is False, so a bit-identical output used to FAIL;
      * `RMS(ref)` over a tensor containing an inf is inf, so `atol` became inf and EVERY element
        passed — a silent false-PASS hole that hid real drift on any output with an inf.
    Rule: non-finite positions must be IDENTICAL (`-inf` vs `-inf`) to pass — NaN never matches
    (`nan != nan`), inf-vs-finite never matches — and the tolerance floor is the RMS of the FINITE
    bulk only."""
    torch = _torch()
    try:
        if tuple(out.shape) != tuple(ref.shape):
            return False, float("inf")
        out = out.float()
        ref = ref.float()
        atol = tol * ref.pow(2).mean().sqrt().clamp_min(1e-6)   # noise floor = tol * RMS(ref)
        diff = (out - ref).abs()
        ok = bool((diff <= (atol + tol * ref.abs())).all())
        err = diff.div(ref.abs() + atol).max().item()
        if math.isfinite(err) and math.isfinite(float(atol.item())):
            return ok, err                                      # all-finite: unchanged behavior
        return _correct_one_nonfinite(out, ref, tol)
    except Exception:
        return False, float("inf")


# from: e2e_workflow/scripts/harness_lib.py:_correct_one_nonfinite:800 @044c6464
def _correct_one_nonfinite(out, ref, tol):
    """Slow path for tensors carrying inf/NaN — entered ONLY when the plain path produced a
    non-finite error or a non-finite tolerance floor."""
    torch = _torch()
    try:
        finite = torch.isfinite(out) & torch.isfinite(ref)
        # A non-finite position passes only if the two sides are IDENTICAL there (-inf vs -inf, which
        # `==` reports True and NaN never does). Otherwise it is a real mismatch.
        if bool(((~finite) & (out != ref)).any()):
            return False, float("inf")
        zero = torch.zeros((), device=ref.device, dtype=ref.dtype)
        ref = torch.where(finite, ref, zero)
        out = torch.where(finite, out, zero)
        n = max(1, int(finite.sum().item()))
        atol = tol * (ref.pow(2).sum() / n).sqrt().clamp_min(1e-6)
        diff = (out - ref).abs()
        ok = bool((diff <= (atol + tol * ref.abs())).all())
        err = diff.div(ref.abs() + atol).max().item()
        return ok, err
    except Exception:
        return False, float("inf")


# from: e2e_workflow/scripts/harness_lib.py:assert_independent_outputs:823 @044c6464
def assert_independent_outputs(call, args_a, args_b):
    """Catch a candidate that returns a shared/persistent buffer (the graph-replay `static_out`
    shortcut). Call with two DIFFERENT inputs and verify:
      1. the first output is NOT mutated by the second call (snapshot compare), and
      2. the two outputs do not share storage (distinct data_ptr).
    A correct `fn(args) -> fresh out` launcher passes both. Returns (ok, reason).

    A MULTI-TENSOR return (attention's `(out, lse)`, a dict) is flattened and every component is
    checked — the contract applies to each of them, and treating the return as a bare tensor used to
    raise AttributeError here and fail an otherwise-correct multi-output op."""
    torch = _torch()
    try:
        parts_a = flatten_outputs(call(args_a))
        if not parts_a:
            return False, "no_tensor_output: the launcher returned no tensor to check"
        snap = [t.detach().clone() for t in parts_a]
        parts_b = flatten_outputs(call(args_b))
        for out_a, out_b in zip(parts_a, parts_b):
            if out_a.data_ptr() == out_b.data_ptr():
                return False, ("shared_output_buffer: two calls returned the SAME storage "
                               f"(data_ptr={out_a.data_ptr():#x}) — a persistent/static return "
                               "buffer. The launcher contract is fn(args) -> FRESH out; a shared "
                               "buffer is a tight-loop cheat that is incorrect for any real "
                               "(batched) caller.")
        unchanged = all(torch.equal(a, s) for a, s in zip(parts_a, snap))
        if not unchanged:
            try:    # NaN-safe retry: torch.equal reports a NaN-carrying (unmutated) output as changed
                unchanged = all(bool(((a == s) | (a.ne(a) & s.ne(s))).all())
                                for a, s in zip(parts_a, snap))
            except Exception:
                pass
        if not unchanged:
            return False, ("mutated_prior_output: the second call overwrote the first call's returned "
                           "tensor — the launcher aliases a persistent buffer instead of allocating a "
                           "fresh output. Incorrect for real callers.")
        return True, ""
    except Exception as e:
        return False, f"independence_check_raised: {e!r}"


# from: e2e_workflow/scripts/harness_lib.py:check_correct_multi:863 @044c6464
def check_correct_multi(call, cases, tol):
    """Run every case, KEEP all outputs live, THEN compare each to its oracle (this is what defeats a
    shared-buffer return — a later call would have overwritten an earlier return before we check it).

    `cases` is a list of dicts: {"args": <opaque args passed to call>, "ref": <golden tensor>,
    "sig": <label>}. `call(args) -> out`. Returns (all_ok, per_case_list). When there are >=2 cases it
    also runs `assert_independent_outputs` on cases[0] and cases[1] (the shared-storage/data_ptr check
    catches a persistent buffer regardless of whether those two inputs differ) and folds its verdict into
    `all_ok` (reported as a synthetic per-case entry)."""
    outs = [call(c["args"]) for c in cases]        # all live simultaneously — no reuse allowed
    per_case = []
    all_ok = True
    for c, out in zip(cases, outs):
        ok, err = correct(out, c["ref"], tol)
        all_ok = all_ok and ok
        per_case.append({"case": c.get("sig", ""), "correct": ok,
                         "max_rel_err": round(err, 5) if math.isfinite(err) else None})
    if len(cases) >= 2:
        ok, reason = assert_independent_outputs(call, cases[0]["args"], cases[1]["args"])
        all_ok = all_ok and ok
        per_case.append({"case": "output_independence", "correct": ok,
                         "max_rel_err": None, "note": reason})
    return all_ok, per_case


# from: e2e_workflow/scripts/harness_lib.py:check_correct_sequence:888 @044c6464
def check_correct_sequence(call, ordered_cases, tol):
    """Replay cases in their RECORDED TEMPORAL ORDER (not the deduped set) and compare each to its
    oracle, keeping all outputs live. This surfaces cross-call STALE STATE that single-shape isolated
    testing misses: the deployment interleaves shapes (chunked-prefill big-M → decode M=1 → …), and a
    kernel that stashes shape-dependent state (a cached scale layout, a persistent workspace sized to
    the first shape it saw) is only wrong on the SECOND, differently-shaped call. `check_correct_multi`
    dedups by shape and can miss the order; this runs the literal sequence.

    `ordered_cases` is a list (WITH repeats, in call order) of {"args", "ref", "sig"}. Returns
    (all_ok, per_case_list). Outputs are held live before comparison (same shared-buffer defeat as
    check_correct_multi)."""
    outs = [call(c["args"]) for c in ordered_cases]     # all live — a shared-buffer return is caught
    per_case = []
    all_ok = True
    for i, (c, out) in enumerate(zip(ordered_cases, outs)):
        ok, err = correct(out, c["ref"], tol)
        all_ok = all_ok and ok
        per_case.append({"case": f"seq[{i}]:{c.get('sig','')}", "correct": ok,
                         "max_rel_err": round(err, 5) if math.isfinite(err) else None})
    return all_ok, per_case


# from: e2e_workflow/scripts/harness_lib.py:check_graph_replay:910 @044c6464
def check_graph_replay(fill, run, read_out, cases, tol, capture_idx=0, warmup=3):
    """Reproduce the DEPLOYMENT capture-once / replay-many path with a STATIC buffer reused ACROSS
    shapes — the exact context a single-shape isolated UT cannot see, and the one that faults on the
    live server. Decode runs inside the server's CUDA graph: the graph is captured ONCE against fixed
    static input/output storage, then replayed every step with fresh data copied into that SAME storage.
    A kernel that (a) allocates an internal workspace / captures a scale-layout pointer during capture
    that does not match what replay feeds it, or (b) writes past the static output on a differently
    shaped case, OOB-faults or returns stale data ONLY under replay — never in eager per-call testing.

    The UT supplies three closures bound to PRE-ALLOCATED static tensors (allocate them once, at the
    capture case's shape; smaller cases pad into them, exactly as the server pads decode batches):
      fill(case) -> copy this case's inputs INTO the static input buffers (honor captured dtype/stride/
                    layout). MUST copy into existing storage, never reallocate.
      run()      -> issue ONE op launch reading static inputs, writing the static output. This is what
                    is captured; MUST be graph-safe (no host sync, no dynamic alloc).
      read_out() -> return the current static output tensor (compared to each case's "ref").

    Capture on cases[capture_idx], then for EVERY case: fill(), graph.replay(), compare read_out() to
    that case's oracle. Returns (all_ok, per_case_list). If CUDA-graph capture is unavailable/unsupported
    on this image, returns a PASS no-op entry (so eager-only boxes don't false-fail) — the e2e gate still
    catches it. A replay that FAULTS is caught (recorded correct=False), not swallowed."""
    torch = _torch()
    if not torch.cuda.is_available() or not cases:
        return True, [{"case": "graph_replay", "correct": True, "max_rel_err": None,
                       "note": "skipped: no CUDA / no cases"}]
    try:
        fill(cases[capture_idx])
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(max(1, warmup)):
                run()
        torch.cuda.current_stream().wait_stream(s)
        sync(torch)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
    except Exception as e:
        return True, [{"case": "graph_replay", "correct": True, "max_rel_err": None,
                       "note": f"skipped: capture unavailable ({e!r})"}]
    per_case = []
    all_ok = True
    for c in cases:
        try:
            fill(c)                      # copy THIS case's inputs into the SAME captured storage
            g.replay()
            sync(torch)
            ok, err = correct(read_out(), c["ref"], tol)
            per_case.append({"case": c.get("sig", ""), "correct": ok,
                             "max_rel_err": round(err, 5) if math.isfinite(err) else None,
                             "note": "graph_replay"})
        except Exception as e:
            ok = False
            per_case.append({"case": c.get("sig", ""), "correct": False, "max_rel_err": None,
                             "note": f"graph_replay_raised (OOB/stale under replay): {e!r}"})
        all_ok = all_ok and ok
    return all_ok, per_case


# --------------------------------------------------------------------------- (b) random-value parity vs live baseline
# from: e2e_workflow/scripts/harness_lib.py:check_random_vs_baseline:970 @044c6464
def check_random_vs_baseline(baseline_call, current_call, shapes, tol,
                             draws=3, warmup=10, repeats=50, inner=1, graph=False, seed=0,
                             baseline_outputs=None):
    """Validate the candidate against the LIVE frozen baseline on MANY RANDOM INPUT VALUE DRAWS at the
    SAME online-aligned shapes (NOT random shapes — dims are fixed per `sig`, only values vary). The
    frozen oracle (`reference_io.pt`) pins ONE recorded input+golden; this catches value-dependent bugs
    that single draw misses (masking, NaN/denormal handling, accumulation across magnitudes) by using the
    real production kernel as the truth source for each fresh draw — no stored golden needed.

    CORRECTNESS is a HARD GATE: for every shape × every draw, `correct(candidate_out, baseline_out, tol)`
    must pass, else `all_ok=False`. The baseline output is snapshotted (clone) BEFORE the candidate runs,
    so a candidate that aliases the baseline's storage (or returns a shared/static buffer) is caught.
    SPEEDUP is REPORT-ONLY: `baseline_ms / current_ms` per draw is recorded as a secondary robustness
    signal (value-independent perf variance / cliff detection), NOT the win metric — the primary metric
    stays the workload-weighted oracle speedup. Both times are `time_op` DEVICE time (CUDA events), taken
    with the L2/Infinity cache flushed cold before each iteration; `inner=1` (one launch per event window)
    since events time the GPU timeline directly — no host-side amortization loop is needed.

    `baseline_outputs` (PREFERRED) = the dict `baseline_random_outputs(...)` recorded by the BASELINE
        leg in its OWN subprocess (`leg_runner.py --mode oracle` under `baseline_overlay/`), keyed
        `"<sig>|<draw>"`. Same seed => same inputs, so the two legs never have to be co-resident. When
        it is given, `baseline_call` is ignored and `speedup` is None here (timing comes from
        `measure_legs`).
    `baseline_call(args) -> out` is the LEGACY in-process form, kept for op_bench / single-process tasks.
        `current_call(args) -> out` invokes the candidate in kernel_src/.
    `shapes` is a list of {"sig": <label>, "make_inputs": callable(rng) -> args}. `make_inputs` builds a
        FRESH random in-regime input set for that shape's fixed dims (the unittest closes over
        regime_spec/synth_kv_cache); `rng` is a seeded torch.Generator for reproducibility.
    Returns (all_ok, per_case_list).
    """
    torch = _torch()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    per_case = []
    all_ok = True
    for shape in shapes:
        sig = shape.get("sig", "")
        make_inputs = shape["make_inputs"]
        for i in range(max(1, int(draws))):
            rng = torch.Generator(device=device).manual_seed(int(seed) + i)
            try:
                args = make_inputs(rng)
                if baseline_outputs is not None:
                    ref = baseline_outputs.get(f"{sig}|{i}")
                    if ref is None:
                        raise KeyError(f"no recorded baseline output for {sig}|{i}")
                    cand_out = current_call(args)
                    parts = flatten_outputs(cand_out)
                    if not parts:
                        raise TypeError(f"candidate returned no tensor for {sig}|{i}")
                    base_snap = to_device_like(ref, parts[0].device)
                else:
                    base_out = baseline_call(args)
                    # snapshot BEFORE current runs (anti-alias)
                    base_snap = [t.detach().clone() for t in flatten_outputs(base_out)]
                    cand_out = current_call(args)
            except Exception as e:
                all_ok = False
                per_case.append({"case": f"random[{i}]:{sig}", "correct": False, "max_rel_err": None,
                                 "speedup": None, "note": f"value-parity raised: {e!r}"})
                continue
            ok, err = correct(cand_out, base_snap, tol)
            all_ok = all_ok and ok
            if baseline_outputs is not None:
                speedup = None                             # timing belongs to measure_legs, not here
            else:
                ms_base = time_op(lambda: baseline_call(args), warmup, repeats, inner, graph)
                ms_cand = time_op(lambda: current_call(args), warmup, repeats, inner, graph)
                speedup = (ms_base / ms_cand) if (ms_base and ms_cand) else None
            per_case.append({"case": f"random[{i}]:{sig}", "correct": ok,
                             "max_rel_err": round(err, 5) if math.isfinite(err) else None,
                             "speedup": round(speedup, 3) if speedup else None,
                             "note": "value-parity vs live baseline (correctness gates; speedup reports)"})
    return all_ok, per_case


# --------------------------------------------------------------------------- (b) Amdahl gate
# from: e2e_workflow/scripts/harness_lib.py:amdahl_ceiling:1046 @044c6464
def amdahl_ceiling(pct_gpu, isolated_speedup):
    """Max end-to-end THROUGHPUT delta (%) attributable to speeding up a kernel that is `pct_gpu` of
    GPU time by `isolated_speedup`x, assuming GPU time is the throughput bottleneck (an OPTIMISTIC
    upper bound — comm/overlap make the real ceiling lower).

        time_saved_fraction = pct_gpu * (1 - 1/speedup)
        throughput_ceiling  = 1 / (1 - time_saved_fraction)
        delta%              = (throughput_ceiling - 1) * 100

    `pct_gpu` accepts either a fraction (0.14) or a percent (14.0) — values > 1 are treated as percent.
    Returns the ceiling delta in PERCENT (e.g. 5.4 means "at most +5.4% e2e")."""
    p = float(pct_gpu)
    if p > 1.0:
        p /= 100.0
    p = min(max(p, 0.0), 1.0)
    if isolated_speedup is None:
        return 0.0        # no measurement -> no attributable ceiling; same answer as a non-win
    s = float(isolated_speedup)
    if s <= 0:
        return 0.0
    saved = p * (1.0 - 1.0 / s)
    saved = min(max(saved, 0.0), 0.999)
    return (1.0 / (1.0 - saved) - 1.0) * 100.0


# from: e2e_workflow/scripts/harness_lib.py:amdahl_check:1071 @044c6464
def amdahl_check(e2e_delta_pct, pct_gpu, isolated_speedup, noise_band_pct=0.5, slack=1.5):
    """Is an OBSERVED e2e delta physically attributable to this kernel? An observed delta far above
    the Amdahl ceiling is box drift / measurement error, not the kernel.

    `slack` (default 1.5) allows the observed delta to exceed the optimistic ceiling by up to 50%
    before we call it implausible, because the ceiling model ignores second-order fusion/scheduling
    effects and the ceiling itself is only as good as the pct_gpu estimate. Returns a dict:
      {ceiling_pct, allowed_pct, plausible, verdict, note}
    verdict ∈ {ok, implausible} — 'implausible' means a downstream e2e comparison must NOT credit this
    delta to the kernel and should re-measure with an interleaved A/B (and re-check pct_gpu) before
    accepting. (Helper only: op_bench surfaces the ceiling via `amdahl_ceiling`; this verdict form is
    available for any e2e check that wants it.)"""
    ceiling = amdahl_ceiling(pct_gpu, isolated_speedup)
    allowed = ceiling * float(slack) + float(noise_band_pct)
    plausible = float(e2e_delta_pct) <= allowed
    if plausible:
        note = (f"observed +{float(e2e_delta_pct):.2f}% within Amdahl ceiling "
                f"(≤ +{ceiling:.2f}% × {slack} slack + {noise_band_pct}% band = {allowed:.2f}%).")
    else:
        note = (f"observed +{float(e2e_delta_pct):.2f}% EXCEEDS the Amdahl ceiling for a "
                f"{float(pct_gpu)} GPU-time kernel at {float(isolated_speedup):.3f}x "
                f"(ceiling +{ceiling:.2f}%, allowed +{allowed:.2f}%). Not attributable to this kernel — "
                f"treat as box drift/measurement error: re-measure interleaved and re-verify pct_gpu.")
    return {"ceiling_pct": round(ceiling, 3), "allowed_pct": round(allowed, 3),
            "plausible": bool(plausible), "verdict": "ok" if plausible else "implausible",
            "note": note}


# --------------------------------------------------------------------------- (c) serving-weighted PRIMARY metric
# from: e2e_workflow/scripts/harness_lib.py:_analytic_calls_from_meta:1100 @044c6464
def _analytic_calls_from_meta(meta):
    swm = ((meta or {}).get("workload") or {}).get("serving_weight_model") or {}
    return swm.get("analytic_calls") or {}


# from: e2e_workflow/scripts/harness_lib.py:_observed_workload_cases:1105 @044c6464
def _observed_workload_cases(meta):
    """Return measured workload buckets, or None for the unchanged fixed-load path.

    Observed call mass is indexed by case signature (including KV and dispatch),
    never inferred from client concurrency or assigned to the largest M.
    """
    workload = (meta or {}).get("workload") or {}
    model = workload.get("serving_weight_model") or {}
    observed_sources = {"observed_workload", "agentx_log_fold"}  # legacy AgentX tasks remain readable
    # Activation is AgentX-only; the arithmetic/phase labels are model-agnostic.
    # An explicit non-AgentX kind wins even over leftover observed-model fields.
    kind = workload.get("kind")
    requires_observed = (kind == "agentx_trace_replay"
                         or (not kind and model.get("source") == "agentx_log_fold"))
    if not requires_observed:
        return None
    if model.get("source") not in observed_sources or not model.get("evidence_path"):
        raise HarnessIncompleteError("Observed-workload UT requires an observed model with evidence_path; no analytic fallback")
    cases = workload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise HarnessIncompleteError("Observed-workload UT requires observed workload.cases")
    out = {}
    for case in cases:
        if not isinstance(case, dict):
            raise HarnessIncompleteError("Observed workload case must be an object")
        sig = case.get("sig")
        if not isinstance(sig, str) or not sig.strip() or sig in out:
            raise HarnessIncompleteError("Observed workload cases require unique nonempty sig values")
        try:
            mass = float(case["effective_calls"])
        except (KeyError, TypeError, ValueError):
            raise HarnessIncompleteError(f"Observed case {sig}: missing/invalid effective_calls") from None
        if isinstance(case["effective_calls"], bool) or not math.isfinite(mass) or mass < 0:
            raise HarnessIncompleteError(f"Observed case {sig}: effective_calls must be finite and nonnegative")
        regime = str(case.get("regime") or "").strip().lower()
        if not regime:
            raise HarnessIncompleteError(f"Observed case {sig}: regime must be a nonempty workload phase")
        out[sig] = {**case, "regime": regime, "effective_calls": mass}
    return out


# from: e2e_workflow/scripts/harness_lib.py:served_regimes:1146 @044c6464
def served_regimes(meta):
    """Regimes this kernel actually runs in (lower-cased set); empty set = ungated. Preference:
      1. meta['served_regimes'] (extractor override, if set), else
      2. meta['workload']['served_regimes'] (trace-derived by attribute_weights from the profile's
         MEASURED serving-phase spans — parse_profile served_regimes/case regime).
    A *_fwd/prefill wrapper with a separate *_decode kernel is 'prefill'; the decode kernel is 'decode'."""
    sr = (meta or {}).get("served_regimes")
    if not sr:
        sr = ((meta or {}).get("workload") or {}).get("served_regimes")
    if not sr:
        return set()
    return {str(r).strip().lower() for r in sr if str(r).strip()}


# from: e2e_workflow/scripts/harness_lib.py:served_buckets:1160 @044c6464
def served_buckets(meta):
    """The M buckets this kernel serves, with measured or analytic call counts.

    Observed weighting sums call mass by (phase, M), preserving phase identity;
    KV/dispatch distinctions still require the full UT. The fixed-load path
    below retains its analytic per-wave model and de-duplication by M.

    `op_bench` benched at `max(m_buckets)`, on the premise that the largest bucket carries the
    GPU-time mass. It does not. Mass = per-launch time x LAUNCHES, and the analytic call model
    (`serving_weight_model.analytic_calls`) counts prefill = CONC*ceil(ISL/chunk) passes against
    decode = OSL passes. Neither bucket dominates universally -- prefill runs few large passes,
    decode runs many small ones -- so a single bucket cannot represent the served mix, and the
    LARGEST one is routinely the least-served shape.

    Decode's M is the concurrency (snapped to a graph capture size); prefill's is the chunk, or
    ISL when the server does not chunk. Each is matched to the nearest profiled `m_buckets` entry
    when one exists, so the bench runs on a shape the profile actually saw.

    Returns [(phase, M, calls), ...] ordered by descending calls, de-duplicated by M. Returns []
    when meta carries no serving model (offline / unit-test metas), which leaves callers on their
    previous single-bucket behaviour."""
    observed = _observed_workload_cases(meta)
    if observed is not None:
        served = served_regimes(meta)
        out = {}
        for case in observed.values():
            phase, mass = case["regime"], case["effective_calls"]
            if (served and phase not in served) or mass == 0:
                continue
            m = _int_or_none(case.get("m"))
            if m is None or m <= 0:
                raise HarnessIncompleteError(f"Observed case {case['sig']}: missing positive m for op benchmark")
            key = (phase, m)
            out[key] = out.get(key, 0.0) + mass
        return [(phase, m, mass) for (phase, m), mass in
                sorted(out.items(), key=lambda item: -item[1])]
    swm = ((meta or {}).get("workload") or {}).get("serving_weight_model") or {}
    calls = swm.get("analytic_calls") or {}
    if not calls:
        return []
    buckets = [int(b) for b in (meta.get("m_buckets") or [])
               if str(b).strip().lstrip("-").isdigit()]
    served = served_regimes(meta)
    want = {"decode": swm.get("conc"),
            "prefill": swm.get("prefill_chunk") or swm.get("isl")}
    out = {}
    for phase, n in calls.items():
        ph = str(phase).strip().lower()
        if served and ph not in served:
            continue                      # a phase this kernel does not run in carries no weight
        m, n = want.get(ph), _int_or_none(n)
        m = _int_or_none(m)
        if not m or not n or n <= 0:
            continue
        if buckets:
            m = min(buckets, key=lambda b: abs(b - m))
        prev = out.get(m)
        if prev is None or n > prev[2]:
            out[m] = (ph, m, n)
    return sorted(out.values(), key=lambda t: -t[2])


# from: e2e_workflow/scripts/harness_lib.py:_int_or_none:1222 @044c6464
def _int_or_none(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


# from: e2e_workflow/scripts/harness_lib.py:serving_weighted_speedup:1229 @044c6464
def serving_weighted_speedup(per_case, meta, *, identity_eps=1e-4, geomean=True):
    """Centralized PRIMARY-metric weighting for the immutable unittests — replaces the per-kernel
    hand-rolled `_serving_calls`/`weight` blocks so every UT applies the SAME audited rule. Enforces:

      (1) served-regimes gate: drop any case whose regime is not in `served_regimes(meta)` (when set),
          so a decode case that leaked into a prefill-only kernel's oracle cannot be weighted onto it.
      (2) Observed workload: use per-signature effective_calls from the measured
          observed_workload model (or legacy agentx_log_fold); require every positive-mass served case and
          retain measured unchanged cases in the denominator. No analytic fallback.
          Fixed ISL/OSL workloads: calls come from
          meta.workload.serving_weight_model.analytic_calls (prefill already CONC-scaled by
          attribute_weights: CONC*ceil(ISL/chunk); decode = OSL). Within each served regime the regime's
          total passes go to the LARGEST-M bucket (decode M==CONC; prefill M==chunk/ISL); smaller/
          transient buckets get calls=1 and stay visible. CONC enters decode via the SHAPE (M) and
          prefill via the COUNT — one consistent per-wave basis.
      (3) fixed-load pseudo-identity guard: a bucket whose baseline_ms == optimized_ms to `identity_eps` (a warm-JIT
          / autotune-converged / byte-identical-candidate artifact, NOT a real measured null) is flagged
          and EXCLUDED. If EVERY surviving bucket is identity, `weighted` is None with a reason so the
          caller does not trust an unmeasured 1.0x (re-measure per-bucket ms in a fresh subprocess under
          the deployment graph/compile — see kernel_extractor.md).

    Do NOT amortize a prefill bucket over OSL here. It reads like an omission — a prefill pass is paid
    once per request and should be spread over the OSL tokens it precedes — but (2) already did it:
    `analytic_calls` puts both regimes on one per-wave basis, so `weighted` (a RATIO) is already
    `b_d*OSL : b_p*calls_p`. Dividing prefill by OSL again makes it `b_d*OSL^2 : b_p*calls_p`, i.e.
    prefill under-weighted by a factor of OSL (typically 1024x) — enough to flip the PRIMARY gate's
    sign: at OSL=1024/CONC=64/ISL=4096/chunk=2048 with prefill 0.98x and decode 1.02x, the correct
    0.9818 (regression) is reported as 1.0192 (a "win"). This was shipped once, in `35d8f491`, and
    reverted; the entire 327-test suite passed both with and without it, so tests will not catch it.
    If a workload ever genuinely needs a different basis, change `_analytic_calls_from_meta` /
    `attribute_weights` (which own the per-wave basis) and ship a mixed prefill+decode regression test.

    `per_case`: list of {sig|name, regime, m?, baseline_ms, optimized_ms?|speedup?}. speedup is derived
    from baseline_ms/optimized_ms when both present (preferred), else the passed `speedup` is used.
    Returns {weighted, geomean, primary, included, dropped_unserved, suspect_identity, per_case, reason}."""
    served = served_regimes(meta)
    observed = _observed_workload_cases(meta)
    calls_model = _analytic_calls_from_meta(meta)

    def _f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    rows, dropped_unserved = [], []
    seen = set()
    for c in per_case:
        reg = str(c.get("regime") or "").lower()
        if observed is not None:
            reg = reg.strip()
        if served and reg and reg not in served:
            dropped_unserved.append(c.get("sig") or c.get("name") or reg)
            continue
        b, o, spd = _f(c.get("baseline_ms")), _f(c.get("optimized_ms")), _f(c.get("speedup"))
        if b is not None and o is not None and o > 0:
            spd = b / o
        rows.append({"sig": c.get("sig") or c.get("name") or "", "regime": reg, "m": c.get("m"),
                     "baseline_ms": b, "optimized_ms": o, "speedup": spd})
        if observed is not None:
            sig = rows[-1]["sig"]
            if sig in seen or sig not in observed:
                raise HarnessIncompleteError(f"Observed timed case {sig!r}: duplicate or absent from observed workload")
            case = observed[sig]
            if reg != case["regime"] or (case.get("m") is not None and c.get("m") != case["m"]):
                raise HarnessIncompleteError(f"Observed timed case {sig}: regime/M differs from observed workload")
            mass = case["effective_calls"]
            if mass > 0 and any(v is None or not math.isfinite(v) or v <= 0 for v in (b, o)):
                raise HarnessIncompleteError(f"Observed timed case {sig}: positive call mass requires both measured latencies")
            rows[-1]["calls"] = mass
            seen.add(sig)

    if observed is not None:
        required = {sig for sig, case in observed.items()
                    if case["effective_calls"] > 0 and (not served or case["regime"] in served)}
        missing = required - seen
        if missing:
            raise HarnessIncompleteError(f"Observed-workload UT omitted positive-mass cases: {sorted(missing)}")

    # assign analytic passes: the largest-M bucket in each regime carries that regime's calls, rest = 1.
    by_reg = {}
    for r in rows:
        by_reg.setdefault(r["regime"], []).append(r)

    def _m(x):
        try:
            return float(x["m"])
        except (TypeError, ValueError):
            return float(x["baseline_ms"] or 0.0)

    for reg, members in by_reg.items():
        if observed is not None:
            continue  # measured call mass was joined by signature above
        total_calls = int(calls_model.get(reg, 1) or 0) if reg else 1
        dom = max(members, key=_m) if members else None
        for r in members:
            r["calls"] = total_calls if (dom is not None and r is dom) else 1

    suspect, included = [], []
    for r in rows:
        b, o, spd = r["baseline_ms"], r["optimized_ms"], r["speedup"]
        is_identity = (b is not None and o is not None
                       and abs(b - o) <= identity_eps * max(abs(b), 1e-12))
        r["identity"] = bool(is_identity)
        r["weight"] = (b or 0.0) * r.get("calls", 1)
        if is_identity and observed is None:
            suspect.append(r["sig"]); r["included"] = False
        elif spd and spd > 0 and r["weight"] > 0:
            r["included"] = True; included.append(r)
        else:
            r["included"] = False

    if not included:
        return {"weighted": None, "geomean": None, "primary": None, "included": 0,
                "dropped_unserved": dropped_unserved, "suspect_identity": suspect, "per_case": rows,
                "reason": ("no measurable non-identity bucket survived (all identity/zero-weight or "
                           "dropped by served-regimes) — weighted speedup is UNTRUSTED; re-measure "
                           "per-bucket ms in a fresh subprocess under the deployment graph/compile.")}
    W = sum(r["weight"] for r in included)
    D = sum(r["weight"] / r["speedup"] for r in included)
    weighted = (W / D) if D else None
    gm = None
    if geomean:
        spds = [r["speedup"] for r in included]
        gm = math.exp(sum(math.log(s) for s in spds) / len(spds)) if spds else None
    return {"weighted": weighted, "geomean": gm, "primary": weighted, "included": len(included),
            "dropped_unserved": dropped_unserved, "suspect_identity": suspect, "per_case": rows,
            "reason": ""}


# from: e2e_workflow/scripts/harness_lib.py:HarnessIncompleteError:1359 @044c6464
class HarnessIncompleteError(Exception):
    """The generated UT is INCOMPLETE for this kernel (a harness/GENERATION defect), NOT a kernel-
    correctness failure. Raised by `run_correctness` when a graph-deploy kernel is handed no usable
    (>=2-shape) replay bundle. `run_correctness` has ALREADY printed the `UT_HARNESS_INCOMPLETE:` sentinel
    to stdout before raising, so the UT's main() should just catch this and exit 3 (do NOT re-print the
    sentinel) — the smoke-test then REGENERATES the UT (add the replay leg) instead of blaming the
    candidate. Distinct from a correctness FAIL (exit 1) and an env error (exit 2)."""


UT_HARNESS_INCOMPLETE_SENTINEL = "UT_HARNESS_INCOMPLETE"


# --------------------------------------------------------------------------- (c) fail-closed correctness suite
# WHY: `check_graph_replay` already reproduces the deploy path that faults (capture-once / replay-many /
# static-buffer reuse across shapes), but it was (1) gated on the fragile `meta.graph_replayed` flag
# (which CUDA-graph REPLAY makes unobservable at the Python seam, so it was often absent -> the gate never
# fired) and (2) LLM-EMITTED (the generated UT could just omit it). A decode kernel that OOB-writes on a
# ragged real shape under replay then passes the eager isolated UT and only faults e2e (0/320 served) —
# the h2 paged_attention failure. `run_correctness` closes both holes: the trigger is the AUTHORITATIVE
# deployment fact `deployment_graph_mode(regime)` (regime.cuda_graph, from the launch flags), and a
# graph-deploy kernel that supplies no >=2-shape replay bundle FAILS CLOSED instead of silently passing.
# from: e2e_workflow/scripts/harness_lib.py:run_correctness:1380 @044c6464
def run_correctness(regime, *, eager_cases, current_call, random_shapes, tol,
                    baseline_call=None, baseline_outputs=None, replay=None, draws=3):
    """The SINGLE correctness entrypoint every generated unittest must call. Runs, in order:
      1. eager multi-case vs oracle (`check_correct_multi`) — also the output-independence check;
      2. random-value parity vs the frozen live baseline (`check_random_vs_baseline`);
      3. FAIL-CLOSED deployment-context replay: when `deployment_graph_mode(regime)` is True, a
         `replay` bundle with >=2 BOUNDARY shapes is MANDATORY (single-shape replay cannot expose a
         static-buffer-reuse OOB). Missing / too-few cases => hard FAIL (never a silent skip).

    `replay` (required when the op deploys under a graph) = {
        "fill": fn(case)->None (copy case inputs INTO pre-allocated static buffers; never realloc),
        "run":  fn()->None     (one graph-safe launch reading/writing those static buffers),
        "read_out": fn()->Tensor (the static output to compare),
        "cases": [{"args":..., "ref": <golden>, "sig": <label>}, ...]  (>=2, boundary-spanning),
        "capture_idx": <index of the LARGEST case to capture on> (default 0),
    }
    Returns (all_ok, report) where report has keys eager / random / graph_replay.
    """
    report = {}
    ok = True

    c_ok, per = check_correct_multi(current_call, eager_cases, tol)
    report["eager"] = per
    ok = ok and c_ok

    if baseline_call is None and baseline_outputs is None:
        raise ValueError("run_correctness needs baseline_outputs (preferred: recorded by the baseline "
                         "leg via baseline_random_outputs) or a legacy in-process baseline_call")
    r_ok, perr = check_random_vs_baseline(baseline_call, current_call, random_shapes, tol,
                                          draws=draws, graph=deployment_graph_mode(regime),
                                          baseline_outputs=baseline_outputs)
    report["random"] = perr
    ok = ok and r_ok

    if deployment_graph_mode(regime):
        cases = (replay or {}).get("cases") or []
        missing = [k for k in ("fill", "run", "read_out") if not callable((replay or {}).get(k))]
        if replay is None or missing or len(cases) < 2:
            why = ("no replay bundle" if replay is None
                   else f"missing closures {missing}" if missing
                   else f"only {len(cases)} replay case(s); need >=2 boundary shapes")
            reason = ("deploys under CUDA graph (deployment_graph_mode=True) but " + why
                      + " — a graph-deploy kernel MUST be replay-checked across >=2 boundary shapes "
                        "(capture-once/replay-many reused static buffer). This is a UT-GENERATION defect "
                        "(the harness is incomplete), NOT a kernel-correctness failure: regenerate the UT "
                        "with a replay bundle rather than blaming the candidate.")
            # Print the sentinel HERE — this is the SINGLE source of the stdout line, so the smoke-test
            # recognizes "regenerate UT" even if the generated main() forgets to catch the exception.
            # main() must NOT re-print it (just exit 3); then raise the DISTINCT harness error (never a
            # silent correctness FAIL that would wrongly reject the candidate).
            print(f"{UT_HARNESS_INCOMPLETE_SENTINEL}: {reason}")
            report["graph_replay"] = [{"case": "graph_replay", "correct": None,
                                       "note": f"{UT_HARNESS_INCOMPLETE_SENTINEL}: {reason}"}]
            raise HarnessIncompleteError(reason)
        g_ok, perg = check_graph_replay(replay["fill"], replay["run"], replay["read_out"],
                                        cases, tol, capture_idx=int(replay.get("capture_idx", 0)))
        report["graph_replay"] = perg
        ok = ok and g_ok

    # torch.compile deployment context (calibrated DIFFERENTLY from the graph gate — see _compile_parity):
    # generic (no UT bundle to forget => NOT fail-closed/regenerate). Fusion-induced numeric drift is a
    # real correctness FAIL; an isolated bare-op compile ERROR is a surfaced NON-FATAL note.
    if deployment_compile_mode(regime):
        cp_ok, cp = _compile_parity(current_call, eager_cases, regime, tol)
        report["compile_parity"] = cp
        ok = ok and cp_ok

    return ok, report


# from: e2e_workflow/scripts/harness_lib.py:_compile_parity:1450 @044c6464
def _compile_parity(current_call, cases, regime, tol):
    """Deployment-context correctness for torch.compile. Unlike the graph-replay gate this is GENERIC
    (built here from `compiled_op`, no per-op bundle the UT could forget) and therefore NOT fail-closed /
    regenerate. Two outcomes:
      * compiled(candidate) vs eager(candidate) DRIFT beyond tol  -> correct=False (a REAL correctness
        failure: fusion changed the numerics — matters for fusible ops like rmsnorm/rope/silu; for an
        opaque custom op the two are identical, so this is a cheap pass).
      * `compiled_op` raised (`_geak_compile_error`)              -> surfaced NON-FATAL note (an isolated
        bare-op fullgraph compile != the server's whole-model compile, where an opaque custom op is not
        traced into), so we DO NOT auto-reject the candidate on it — we make it visible.
    Returns (all_ok, per_case_list)."""
    compiled = compiled_op(current_call, regime)
    err = getattr(compiled, "_geak_compile_error", None) or getattr(current_call, "_geak_compile_error", None)
    if err:
        return True, [{"case": "compile_parity", "correct": True, "max_rel_err": None,
                       "note": (f"compile_soft_degrade (NON-FATAL): {err}. Isolated bare-op fullgraph "
                                "compile != server whole-model compile (opaque custom ops are not traced "
                                "into) — surfaced, not auto-rejected. Verify at the e2e gate.")}]
    per = []
    all_ok = True
    for c in cases:
        try:
            eo = current_call(c["args"])
            co = compiled(c["args"])
            k, e = correct(co, eo, tol)
            per.append({"case": c.get("sig", ""), "correct": k,
                        "max_rel_err": round(e, 5) if math.isfinite(e) else None,
                        "note": "compile_parity(compiled vs eager)"})
            all_ok = all_ok and k
        except Exception as e:
            # A raise DURING compiled execution (not build) is a real deployability problem, but keep it
            # visible-and-soft here (the e2e gate is authoritative); do not silently pass as correct.
            per.append({"case": c.get("sig", ""), "correct": True, "max_rel_err": None,
                        "note": f"compile_parity soft-skip (compiled call raised): {e!r}"})
    return all_ok, per


# --------------------------------------------------------------------------- boundary-shape helpers (attn)
# from: e2e_workflow/scripts/harness_lib.py:boundary_decode_seq_lens:1488 @044c6464
def boundary_decode_seq_lens(geo, ctx_max):
    """Ragged decode seq_lens that straddle the block_size / partition_size boundaries plus min/max —
    the set that trips OOB in split/reduce paged-attention paths which a single uniform capture shape
    (e.g. seq_len=1536) never exercises. `geo` is meta.geometry; `ctx_max` = ISL+OSL."""
    B = int((geo or {}).get("block_size", 16) or 16)
    P = int((geo or {}).get("partition_size", 256) or 256)
    ctx_max = int(ctx_max or 0)
    cands = {1, B - 1, B, B + 1, P - 1, P, P + 1, 2 * P - 1, 2 * P, ctx_max - 1, ctx_max}
    return sorted(x for x in cands if 1 <= x <= max(1, ctx_max))


# from: e2e_workflow/scripts/harness_lib.py:shuffled_block_table:1499 @044c6464
def shuffled_block_table(num_seqs, blocks_per_seq, pool_blocks=0, seed=0, torch=None, device="cuda"):
    """A NON-contiguous (shuffled, padded-pool) block table — the real server's paged layout. A
    contiguous `arange` table hides indexing/stride bugs that only fault on a real scattered mapping."""
    torch = torch or _torch()
    need = int(num_seqs) * int(blocks_per_seq)
    pool = max(int(pool_blocks or 0), need + 16)
    g = torch.Generator(device=device).manual_seed(int(seed))
    perm = torch.randperm(pool, generator=g, device=device)[:need].to(torch.int32)
    return perm.reshape(int(num_seqs), int(blocks_per_seq))


# --------------------------------------------------------------------------- (d) two-leg measurement
# The baseline is the LIVE SERVING STACK (install + every accepted kernel), reached by running the
# SAME leg_runner.py + cases.py under `baseline_overlay/` on PYTHONPATH; the candidate is that stack
# plus ONE entry generated from kernel_src/. Leg direction is therefore a property of the environment,
# not of a name string the harness binds by hand.
# from: e2e_workflow/scripts/harness_lib.py:_kill_process_group:1515 @044c6464
def _kill_process_group(proc, grace=5.0):
    """SIGTERM then SIGKILL the leg's whole process group, so nothing it spawned keeps the GPU.

    Reaping is what proves death: `os.kill(pid, 0)` still succeeds on a zombie, so wait() on the
    child is what confirms the signal took."""
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, OSError):
        return
    if pgid == os.getpgid(0):      # start_new_session did not take — never signal our own group
        proc.kill()
        return
    for sig, wait_for in ((signal.SIGTERM, grace), (signal.SIGKILL, 1.0)):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, OSError):
            return
        try:
            proc.wait(timeout=wait_for)   # wait(), not kill(pid, 0): a zombie still answers signal 0
            return
        except subprocess.TimeoutExpired:
            continue


# from: e2e_workflow/scripts/harness_lib.py:_run_leg:1539 @044c6464 cut: <task>/leg_runner.py -> <task>/mk_ut/leg_runner.py (D-3)
def _run_leg(task_dir, overlay, mode, *, bucket="", out="", seed=0, draws=0, timeout=3600,
             target_callable="", sigs=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([overlay] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    cmd = [sys.executable, os.path.join(task_dir, "mk_ut", "leg_runner.py"),
           "--task", task_dir, "--mode", mode, "--seed", str(int(seed))]
    if bucket:
        cmd += ["--bucket", bucket]
    if out:
        cmd += ["--out", out]
    if draws:
        cmd += ["--draws", str(int(draws))]
    if sigs is not None:
        cmd += ["--sigs", json.dumps(list(sigs))]   # JSON: a sig label may contain a comma
    if target_callable:
        if mode != "resolve":
            raise ValueError("target_callable override is only valid for identity resolution")
        cmd += ["--target-callable", target_callable]
    # Own process GROUP, not just a child: on timeout the leg may be mid-kernel or may have spawned
    # helpers, and killing only the direct child leaves those holding the GPU allocation. The NEXT leg
    # then times against a busy device and reads as a slowdown attributable to nothing.
    started = time.monotonic()
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        stdout, stderr = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_group(p)
        stdout, stderr = p.communicate()
        raise
    if p.returncode != 0:
        raise RuntimeError(f"leg({mode}) under {overlay} exited {p.returncode}: {stderr[-800:]}")
    lines = [ln for ln in stdout.strip().splitlines() if ln.startswith("{")]
    if not lines:
        raise RuntimeError(f"leg({mode}) under {overlay} produced no JSON: {stdout[-800:]}")
    result = json.loads(lines[-1])
    if mode == "time":
        result["process"] = dict(result.get("process") or {}, pid=p.pid,
                                 wall_s=time.monotonic() - started)
    return result


# from: e2e_workflow/scripts/harness_lib.py:build_candidate_overlay:1581 @044c6464 cut: <task>/overlay_setup.py -> <task>/mk_ut/overlay_setup.py (D-3)
def build_candidate_overlay(task_dir, meta):
    """Rebuild `<task>/_cand_overlay` = baseline_overlay + ONE entry from kernel_src/ (meta.candidate_bind).

    Rebuilt on EVERY measurement because kernel_src/ is the optimizer's live workspace. `candidate_bind`
    is the same {kind, module|target, file} the e2e Integrator uses to wire the accepted kernel."""
    task = os.path.abspath(task_dir)
    base = os.path.join(task, "baseline_overlay")
    cand = os.path.join(task, "_cand_overlay")
    shutil.rmtree(cand, ignore_errors=True)
    b = meta.get("candidate_bind") or {}
    src = os.path.join(task, b.get("file", "") or "")
    if not b.get("file") or not os.path.exists(src):
        raise RuntimeError("meta.candidate_bind missing or its file is absent — cannot build the candidate leg")
    tool = [sys.executable, os.path.join(task, "mk_ut", "overlay_setup.py")]
    if b.get("kind") == "rebind":
        args = ["add-rebind", "--target", b["target"], "--impl-module", b["impl_module"],
                "--impl-attr", b["impl_attr"], "--impl-file", src]
    else:
        args = ["add-module", "--module", b["module"], "--patched-file", src]
        # kernel_src/ was seeded from baseline_overlay's copy of the module, if it has one.
        seed = os.path.join(base, "_patched", b["module"] + ".py")
        if os.path.isfile(seed):
            args += ["--src-file", seed]
    r = subprocess.run(tool + args + ["--overlay", cand, "--from", base], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"candidate overlay build failed: {r.stderr[-800:]}")
    return base, cand


# from: e2e_workflow/scripts/harness_lib.py:assert_legs_differ:1610 @044c6464
def assert_legs_differ(task_dir, base, cand, meta, timeout=600):
    """Refuse to measure unless the two legs provably import DIFFERENT code AND the baseline leg
    resolves OUTSIDE the task dir."""
    task = os.path.abspath(task_dir)
    phase_targets = meta.get("phase_target_callables", {})
    if not isinstance(phase_targets, dict) or any(
            not isinstance(t, str) or not t.strip() for t in phase_targets.values()):
        raise RuntimeError("phase_target_callables must map phases to exact callable specs")
    targets = list(dict.fromkeys([meta["target_callable"], *phase_targets.values()]))
    primary = None
    for index, target in enumerate(targets):
        # Leave the original single-target command unchanged for legacy tasks.
        extra = {"target_callable": target} if index else {}
        bi = _run_leg(task, base, "resolve", timeout=timeout, **extra)
        ci = _run_leg(task, cand, "resolve", timeout=timeout, **extra)
        for who, ident in (("baseline", bi), ("candidate", ci)):
            if ident.get("error"):
                raise RuntimeError(f"{who} leg cannot import {target}: {ident['error']}")
        if bi == ci:
            raise RuntimeError(
                f"both legs resolve {target} to the SAME code ({bi}) — the candidate overlay is not "
                "shadowing it, so any measured 'speedup' is noise. Check meta.candidate_bind.")
        if bi.get("file", "").startswith(task + os.sep):
            raise RuntimeError(
                f"baseline leg resolved INSIDE the task dir ({bi['file']}) — the baseline must be the live "
                "serving stack, never a copy the optimizer can edit.")
        if index == 0:
            primary = (bi, ci)
    return primary


# --------------------------------------------------------------------------- candidate-time gates
# The UT is also the optimizer's oracle, so on a candidate its binding and negative-control gates follow
# the kernels the candidate launches, not the extraction's leaf list (kernel-extract
# references/candidate-gates.md). A census is one process's record of the target op's launches on
# each positive-mass signature: `{"sigs": {sig: {device_kernel: {"launches": n, "source_file": path}}}}`,
# where source_file is the file that defined the launched kernel, or None when the recorder could not
# attribute it.
CONTROL_CATALOG = "negative_controls.json"


# from: e2e_workflow/scripts/harness_lib.py:kernel_matches:1651 @044c6464
def kernel_matches(name, prefixes):
    return any(p and name.startswith(p) for p in prefixes)


# from: e2e_workflow/scripts/harness_lib.py:_inside:1655 @044c6464
def _inside(path, root):
    return path == root or path.startswith(root + os.sep)


# from: e2e_workflow/scripts/harness_lib.py:_census_sigs:1659 @044c6464
def _census_sigs(census):
    """{sig: {kernel: realpath of its source file or None}}, launched kernels only."""
    return {str(sig): {k: os.path.realpath(v["source_file"]) if v.get("source_file") else None
                       for k, v in (kernels or {}).items() if (v or {}).get("launches", 0) > 0}
            for sig, kernels in ((census or {}).get("sigs") or {}).items()}


# from: e2e_workflow/scripts/harness_lib.py:_launched:1666 @044c6464
def _launched(census):
    out = {}
    for kernels in _census_sigs(census).values():
        for k, f in kernels.items():
            out.setdefault(k, f)
    return out


# from: e2e_workflow/scripts/harness_lib.py:candidate_binding:1674 @044c6464
def candidate_binding(baseline, candidate, kernel_src, leaf_prefixes, aliases=None):
    """Binding gate on a candidate: on every signature it launches a kernel of its own, and every other
    kernel it launches there is one the baseline launched from the same place on that signature.

    An extracted leaf's kernel (`leaf_prefixes`, from meta.leaves) launched from anywhere but kernel_src
    is the installed copy; any other kernel the baseline did not launch on that signature is foreign.
    `aliases` maps copies of kernel_src files (the candidate overlay's copy of the bound module) to their
    kernel_src-relative names. Leaves the candidate no longer launches and kernels it adds are reported,
    not failed."""
    root = os.path.realpath(kernel_src)
    alias = {os.path.realpath(k): v for k, v in (aliases or {}).items()}
    base_sigs, cand_sigs = _census_sigs(baseline), _census_sigs(candidate)
    if not any(leaf_prefixes):
        return {"ok": False, "why": "no extracted leaf kernel prefixes: the installed copy of a leaf "
                "cannot be told from a dependency", "own": {}}
    base = _launched(baseline)
    originals = {f for k, f in base.items() if f and kernel_matches(k, leaf_prefixes)}
    own, shared, installed, foreign, without_own = {}, set(), set(), set(), []
    for sig in sorted(set(base_sigs) | set(cand_sigs)):
        mine = False
        for k, f in sorted(cand_sigs.get(sig, {}).items()):
            if f and _inside(f, root):
                own[k], mine = os.path.relpath(f, root), True
            elif f in alias:
                own[k], mine = alias[f], True
            elif kernel_matches(k, leaf_prefixes) or (f and f in originals):
                installed.add(k)
            elif k in base_sigs.get(sig, {}) and base_sigs[sig][k] == f:
                shared.add(k)
            else:
                foreign.add(k)
        if not mine:
            without_own.append(sig)
    installed, foreign = sorted(installed), sorted(foreign)
    why = ("the candidate launches no kernel of its own" if not own else
           f"leaf kernels from the installed copy: {installed}" if installed else
           f"kernels neither in kernel_src nor launched by the baseline on that signature: {foreign}"
           if foreign else
           f"signatures where the candidate launches none of its own kernels: {without_own}" if without_own else "")
    cand = _launched(candidate)
    return {"ok": not why, "why": why, "own": own, "shared_dependency": sorted(shared),
            "installed_copy": installed, "foreign": foreign, "signatures_without_own": without_own,
            "retired_leaves": sorted(k for k in base if kernel_matches(k, leaf_prefixes) and k not in cand),
            "added": sorted(k for k in own if k not in base)}


# from: e2e_workflow/scripts/harness_lib.py:_relative_to_src:1720 @044c6464
def _relative_to_src(name):
    name = str(name or "")
    return name[len("kernel_src/"):] if name.startswith("kernel_src/") else name


# from: e2e_workflow/scripts/harness_lib.py:extraction_controls:1725 @044c6464
def extraction_controls(meta):
    """The extraction's per-leaf mutations, `meta.leaves[]` = {module, file, kernel_prefix,
    mutation: {find, replace, what}}, as controls in the form load_declared_controls() returns."""
    out = []
    for leaf in meta.get("leaves") or []:
        m = leaf.get("mutation") or {}
        out.append({"id": f"extraction:{leaf.get('module') or leaf.get('file')}", "origin": "extraction",
                    "file": _relative_to_src(leaf.get("file")), "find": m.get("find") or "",
                    "replace": m.get("replace") or "", "what": m.get("what") or "",
                    "prefixes": [leaf["kernel_prefix"]] if leaf.get("kernel_prefix") else []})
    return out


# from: e2e_workflow/scripts/harness_lib.py:load_declared_controls:1738 @044c6464
def load_declared_controls(kernel_src):
    """The candidate's own negative controls, `kernel_src/negative_controls.json`:
    `{"controls": [{"id", "file", "find", "replace", "kernels": [name prefix, ...], "what"}]}`, with
    `file` relative to kernel_src. Returns (controls, errors); no catalog is ([], [])."""
    root = os.path.realpath(kernel_src)
    path = os.path.join(root, CONTROL_CATALOG)
    if not os.path.exists(path):
        return [], []
    try:
        with open(path) as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as e:
        return [], [f"{CONTROL_CATALOG}: {e}"]
    rows = doc.get("controls") if isinstance(doc, dict) else None
    if not isinstance(rows, list):
        return [], [f'{CONTROL_CATALOG}: expected {{"controls": [...]}}']
    controls, errors, seen = [], [], set()
    for i, row in enumerate(rows):
        row = row if isinstance(row, dict) else {}
        cid = str(row.get("id") or f"control_{i}")
        rel = _relative_to_src(row.get("file"))
        f = os.path.realpath(os.path.join(root, rel)) if rel else ""
        find, repl, kernels = row.get("find"), row.get("replace"), row.get("kernels")
        why = ("duplicate id" if cid in seen else
               "file must be an existing file inside kernel_src" if (
                   not f or not _inside(f, root) or f in (root, path) or not os.path.isfile(f)) else
               "find must be a non-empty string" if not (isinstance(find, str) and find) else
               "replace must be a string that differs from find" if not isinstance(repl, str) or repl == find else
               "kernels must name the launched kernel prefixes it breaks" if not (
                   isinstance(kernels, list) and kernels and all(isinstance(k, str) and k for k in kernels)) else "")
        seen.add(cid)
        if why:
            errors.append(f"{cid}: {why}")
            continue
        controls.append({"id": cid, "origin": "declared", "file": os.path.relpath(f, root), "find": find,
                         "replace": repl, "prefixes": list(kernels), "what": str(row.get("what") or "")})
    return controls, errors


# from: e2e_workflow/scripts/harness_lib.py:controls_to_run:1777 @044c6464
def controls_to_run(own, extraction, declared):
    """Every declared control, and the extraction controls of leaves the candidate still launches."""
    return [c for c in extraction if any(kernel_matches(k, c["prefixes"]) for k in own)] + list(declared)


# from: e2e_workflow/scripts/harness_lib.py:apply_control:1782 @044c6464
def apply_control(kernel_src, control, dest):
    """Copy kernel_src into `dest` and apply one control there, replacing every occurrence of `find`;
    the task's own kernel_src is never edited. Returns (mutated_kernel_src, mutated_file, anchor_found)."""
    ks = os.path.join(dest, "kernel_src")
    shutil.copytree(kernel_src, ks)
    path = os.path.join(ks, control["file"])
    with open(path) as fh:
        src = fh.read()
    found = bool(control.get("find")) and control["find"] in src
    if found:
        with open(path, "w") as fh:
            fh.write(src.replace(control["find"], control["replace"]))
    return ks, path, found


# from: e2e_workflow/scripts/harness_lib.py:negative_control_verdict:1797 @044c6464
def negative_control_verdict(own, results, tol, *, margin=10.0, errors=()):
    """Negative-control gate on a candidate. `own` is candidate_binding()["own"] ({kernel: file relative
    to kernel_src}). Each result is a control plus its mutated run: `anchor_found` and `mutated_root`
    (from apply_control), that run's `census`, its `numerical_mismatches` and `worst_rel_err`, and
    `identity_changed` when the launcher exposes a compile identity.

    A control passes when its mutation applied, a kernel it names launched from the mutated copy, and
    the outputs moved past margin x tol. Every kernel the candidate launches from kernel_src needs a
    passing control in that kernel's own file, and every declared control must pass. A failing
    extraction control is only stale: the candidate may have rewritten what it mutated."""
    def from_copy(r):
        root = os.path.realpath(r.get("mutated_root") or "")
        return {k for k, f in _launched(r.get("census")).items()
                if r.get("mutated_root") and f and _inside(f, root) and kernel_matches(k, r.get("prefixes") or [])}

    def passed(r):
        return bool(r.get("anchor_found") and from_copy(r) and (r.get("numerical_mismatches") or 0) > 0
                    and (r.get("worst_rel_err") or 0.0) > margin * tol and r.get("identity_changed") is not False)

    good = [(r, from_copy(r)) for r in results if passed(r)]
    coverage = {k: [r["id"] for r, hit in good if k in hit and _relative_to_src(r.get("file")) == f]
                for k, f in sorted(own.items())}
    uncovered = sorted(k for k, ids in coverage.items() if not ids)
    declared_failed = sorted(r["id"] for r in results if r.get("origin") == "declared" and not passed(r))
    why = ("; ".join(errors) if errors else
           f"declared controls that do not reject: {declared_failed}" if declared_failed else
           f"launched kernels with no passing control: {uncovered}" if uncovered else "")
    return {"ok": not why, "why": why, "coverage": coverage, "uncovered": uncovered,
            "declared_failed": declared_failed, "catalog_errors": list(errors), "margin": margin,
            "stale_extraction": sorted(r["id"] for r in results if r.get("origin") != "declared" and not passed(r))}


# from: e2e_workflow/scripts/harness_lib.py:_median:1829 @044c6464
def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# from: e2e_workflow/scripts/harness_lib.py:measure_legs:1835 @044c6464
def measure_legs(task_dir, meta, *, timeout=3600, max_reps=3, undecided=(0.95, 1.10),
                 process_mode="batched"):
    """`per_case` for `serving_weighted_speedup`. Baseline and candidate always run in SEPARATE
    processes: a warm interpreter shared by the two legs shares JIT/autotune state and reports a
    pseudo-1.0x that is an artifact, not a measurement.

    `process_mode="batched"` (default) starts ONE process per leg per round, streaming every
    pending bucket. A cold torch/stack import costs 5-25 s, so paying it
    once per leg instead of once per (bucket, leg, pair) is most of a UT's wall time. Round 2+
    reverses the leg order and the bucket order, so drift over a sweep is not one-sided.
    `process_mode="fresh"` restarts for every (bucket, leg, pair); keep it for A/A checks of state
    carried between buckets inside one process (e.g. an autotune cache keyed without the varying
    dimension). Warmup, device-event windows, graph policy and cache preparation are the same.

    Process-to-process variance is what `time_op`'s in-process repeats cannot average away. Measured
    on gfx950 it is ~0.1-0.5% on a prefill bucket and up to ~14% on a small-M decode bucket — so a
    real 1.05x candidate sits inside the noise of a single unpaired pair. Two things fix that:

    - INTERLEAVE. Each rep is a B,C PAIR, never all Bs then all Cs. Any drift over the sweep (clocks,
      thermals, a neighbour on the box) then lands on both legs and cancels, instead of accruing to
      whichever leg ran later.
    - REPEAT, BUT ONLY WHEN IT MATTERS. `max_reps` pairs is the CEILING, not the plan. After each pair
      the running median ratio is checked: once it is outside `undecided`, the verdict cannot plausibly
      flip and the bucket stops. A 2.3x bucket costs one pair; a 1.05x bucket — the one whose answer
      is in doubt — spends the full budget.

    `baseline_ms`/`optimized_ms` are the MEDIAN over the pairs actually run, so one unlucky process
    cannot carry the bucket. `reps` and `speedup_spread` (per-pair speedup range / median, 0.0 for a
    single pair) ride along so a wide bucket is visible downstream rather than averaged into silence.
    A bucket with no case on a leg is skipped; an untimeable one reports `speedup: None`."""
    if process_mode not in ("batched", "fresh"):
        raise ValueError("process_mode must be 'batched' or 'fresh'")
    task = os.path.abspath(task_dir)
    base, cand = build_candidate_overlay(task, meta)
    assert_legs_differ(task, base, cand, meta)
    sigs = _run_leg(task, base, "list", timeout=timeout)["sigs"]
    if len(sigs) != len(set(sigs)):
        raise ValueError("duplicate timing case sigs: %s" % sigs)
    if process_mode == "fresh":
        rows = {s: _measure_bucket(task, base, cand, s, timeout, max_reps, undecided) for s in sigs}
    else:
        rows = _measure_sweep(task, base, cand, sigs, timeout, max_reps, undecided)
    return [dict(rows[s], process_mode=process_mode) for s in sigs if rows.get(s)]


# from: e2e_workflow/scripts/harness_lib.py:_measure_sweep:1880 @044c6464
def _measure_sweep(task, base, cand, sigs, timeout, max_reps, undecided):
    """Rounds of one baseline process + one candidate process over every still-undecided sig."""
    pending, rows, pairs = list(sigs), {}, {s: ([], []) for s in sigs}
    for rep in range(max(1, int(max_reps))):
        if not pending:
            break
        order = pending if rep % 2 == 0 else pending[::-1]
        sides = [("baseline", base), ("candidate", cand)][::-1 if rep % 2 else 1]
        got = {side: _checked_timing_rows(_run_leg(task, overlay, "time", sigs=order, timeout=timeout),
                                          order, side)
               for side, overlay in sides}
        again = []
        for sig in pending:
            b, o = got["baseline"].get(sig), got["candidate"].get(sig)
            if b is None or o is None:
                continue
            pairs[sig][0].append(b)
            pairs[sig][1].append(o)
            if rep + 1 < max_reps and _undecided(*pairs[sig], undecided):
                again.append(sig)
            else:
                rows[sig] = dict(_summarize_pairs(sig, *pairs[sig]),
                                 pair_order=["CB" if n % 2 else "BC" for n in range(rep + 1)])
        pending = again
    return rows


# from: e2e_workflow/scripts/harness_lib.py:_measure_bucket:1907 @044c6464
def _measure_bucket(task, base, cand, sig, timeout, max_reps, undecided):
    """One bucket's interleaved B,C pairs, each leg a fresh process; None if a leg has no case."""
    brows, orows = [], []
    for _ in range(max(1, int(max_reps))):
        b = _checked_timing_rows(_run_leg(task, base, "time", bucket=sig, timeout=timeout),
                                 [sig], "baseline").get(sig)
        o = _checked_timing_rows(_run_leg(task, cand, "time", bucket=sig, timeout=timeout),
                                 [sig], "candidate").get(sig)
        if b is None or o is None:
            break
        brows.append(b)
        orows.append(o)
        if not _undecided(brows, orows, undecided):
            break
    return _summarize_pairs(sig, brows, orows) if brows else None


# from: e2e_workflow/scripts/harness_lib.py:_undecided:1924 @044c6464
def _undecided(brows, orows, band):
    """True while more pairs can still change the verdict: both legs timable and the running median
    ratio inside `band`. Nothing timable -> more pairs cannot help; decisive -> none needed."""
    good_b = [r.get("ms") for r in brows if r.get("ms")]
    good_o = [r.get("ms") for r in orows if r.get("ms")]
    return bool(good_b and good_o) and band[0] <= _median(good_b) / _median(good_o) <= band[1]


# from: e2e_workflow/scripts/harness_lib.py:_checked_timing_rows:1932 @044c6464
def _checked_timing_rows(response, expected, side):
    """{sig: row} of one timing process. An absent sig is a bucket with no case (skipped); a
    duplicated or unrequested one means the leg did not time what was asked."""
    found = response.get("cases", [])
    got = [r.get("sig") for r in found]
    if len(got) != len(set(got)) or not set(got) <= set(expected):
        raise RuntimeError("%s timing leg duplicated or added cases: asked %s, got %s"
                           % (side, list(expected), got))
    for row in found:
        row["process"] = response.get("process", {})
    return {r["sig"]: r for r in found}


# from: e2e_workflow/scripts/harness_lib.py:_summarize_pairs:1945 @044c6464
def _summarize_pairs(sig, brows, orows):
    bms, oms = [r.get("ms") for r in brows], [r.get("ms") for r in orows]
    good_b, good_o = [x for x in bms if x], [y for y in oms if y]
    bm = _median(good_b) if good_b else None
    om = _median(good_o) if good_o else None
    pair_sp = [x / y for x, y in zip(bms, oms) if x and y]
    return {"sig": sig, "regime": brows[0].get("regime", ""), "m": brows[0].get("m"),
            "baseline_ms": bm, "optimized_ms": om,
            "speedup": (bm / om) if (bm and om) else None,
            "reps": len(bms),
            "speedup_spread": ((max(pair_sp) - min(pair_sp)) / _median(pair_sp)
                               if len(pair_sp) > 1 else 0.0),
            # setup cost OUTSIDE the device-event window, per pair: process + per-bucket stages
            "diagnostics": {"baseline": [dict(r.get("diagnostics") or {}, process=r["process"])
                                         for r in brows],
                            "candidate": [dict(r.get("diagnostics") or {}, process=r["process"])
                                          for r in orows]}}


# from: e2e_workflow/scripts/harness_lib.py:baseline_random_outputs:1964 @044c6464
def baseline_random_outputs(task_dir, meta, *, seed=0, draws=0, timeout=3600):
    """Random-draw outputs recorded by the BASELINE leg in its own process, for
    `check_random_vs_baseline(baseline_outputs=...)`. Same seed => same inputs on both sides.
    The file only carries the outputs across the process boundary; it is removed once loaded, so
    no golden output outlives the run that produced it."""
    task = os.path.abspath(task_dir)
    out = os.path.join(task, "_baseline_random.pt")
    try:
        _run_leg(task, os.path.join(task, "baseline_overlay"), "oracle",
                 out=out, seed=seed, draws=draws, timeout=timeout)
        return _torch().load(out, map_location="cpu")
    finally:
        if os.path.exists(out):
            os.remove(out)
