"""probe_seq.py -- the OLD direct-probe sequence builders, ready to copy into <task>/hooks/ (METHOD code, unpinned).

Module B's probe judge (kernel_workflow/layer_author/judge/probe.py) runs the sequences the frozen task's hook
returns from layer_hooks.probe_sequences(env, kind, phase, steps); OLD built them in the judge
(stage_probe.py @044c6464: build_sequences:1381, _build_sglang:1505, _build_sglang_verify:1590, _build_multi:1669,
fresh_offsets:1239 ...). The bodies below are those, unchanged, except: MT is the task's hooks/mt_cases.py,
verify_probe_supported is gone (the judge blocks a phase whose hook raises NotImplementedError: a vLLM
target_verify / SGLang DSv4 harness has no verify builder here, port one), and probe_sequences_for adapts them to
the hook entry. Works for the OLD DecoderCases harnesses (cases_vllm*, cases_sglang*, cases_*_mt): layer_hooks
must keep the DecoderCases at module level as _C (the examples do).

Wire it into layer_hooks.py::

    def probe_sequences(env, kind, phase, steps):
        return _hook_module("probe_seq").probe_sequences_for(sys.modules[__name__], env, kind, phase, steps)

Rules (judge contract, /scratch/mkdev2/probe_contract.md): never re-seed state per step, never poison slots here
(the judge does), build fresh caches on each repeat (the judge asks single, cached, fresh once per repeat).
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEQS = ("single", "cached", "fresh")
VERIFY_SEQS = ("tv_single", "tv_cached", "tv_fresh")
FRESH_STRIDE = 17       # fresh rows of an MT task: row offsets are multiples of this (crosses a 16-token block per row)


def _mt():
    m = sys.modules.get("_mkps_mt_cases")
    if m is None:
        spec = importlib.util.spec_from_file_location("_mkps_mt_cases", os.path.join(HERE, "mt_cases.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["_mkps_mt_cases"] = m
        spec.loader.exec_module(m)
    return m


class _LazyMT:
    def __getattr__(self, name):
        return getattr(_mt(), name)


MT = _LazyMT()


# ported from: kernel_workflow/layer/scripts/stage_probe.py:verify_q:138 @044c6464
def verify_q(meta):
    """The task's verify Q (``meta.mt.verify.q_per_req``) when it declares target_verify, else None (every task
    frozen before MT, a decode-only MT task: no verify sequence is built)."""
    if MT.VERIFY not in MT.phases_of(meta or {}):
        return None
    q = ((MT.mt_of(meta) or {}).get("verify") or {}).get("q_per_req")
    if q is None:
        raise ValueError("stage_probe: the task declares target_verify without meta.mt.verify.q_per_req")
    return int(q)


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_decoder:1217 @044c6464
def _decoder(cases):
    """The DecoderCases behind a generated cases.py (``_C``), when it has what the probe needs."""
    C = getattr(cases, "_C", None)
    if C is not None and hasattr(C, "env") and hasattr(C.env, "fresh_kv") and hasattr(C, "sigs"):
        return C
    return None


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_cases_vllm_of:1225 @044c6464
def _cases_vllm_of(C):
    """The cases_vllm module of a DecoderCases. A generated cases.py loads it by path without
    registering it in sys.modules, so take its module-level helpers from the class's globals."""
    import types
    m = sys.modules.get(type(C).__module__)
    if m is not None and hasattr(m, "compact_blocks") and hasattr(m, "consecutive_run"):
        return m
    return types.SimpleNamespace(**type(C).__init__.__globals__)


# ported from: kernel_workflow/layer/scripts/stage_probe.py:fresh_offsets:1239 @044c6464
def fresh_offsets(lens, steps, *, stride=FRESH_STRIDE, window=0, q=1):
    """Per-row start offsets ``d`` of the fresh sequence of a batch whose captured rows hold ``lens`` tokens: row j
    starts with ``d[j]`` seeded positions (0..d[j]-1) and its step t (1-based) writes positions
    ``d[j] + (t-1)*q .. d[j] + t*q - 1`` (decode: q = 1), so the rows of one call differ in seq_len, position and block
    crossing. Deterministic and derived from the capture: the rows ranked by captured length (ties: row order) get
    0, s, 2s, ... with s = ``stride``, lowered until every row stays inside its own captured context
    (``d[j] <= lens[j] - 1``: the seeded prefix, a DSA layer's index-K pages included, exists in the capture) and,
    with a sliding ``window`` > 1, ``d[j] + steps*q <= window - 1`` (the fresh window never slides). One row: [0].
    ValueError when no stride >= 1 keeps the rows apart (fail closed, never a silently uniform batch)."""
    w = len(lens)
    if w <= 1:
        return [0] * w
    order = sorted(range(w), key=lambda j: (int(lens[j]), j))
    rank = [0] * w
    for r, j in enumerate(order):
        rank[j] = r
    caps = [int(L) - 1 for L in lens]
    if int(window or 0) > 1:
        caps = [min(c, int(window) - 1 - int(steps) * int(q)) for c in caps]
    s = min([int(stride)] + [caps[j] // rank[j] for j in range(w) if rank[j]])
    if s < 1:
        raise ValueError(f"fresh sequence: no distinct per-row offsets for captured rows of lengths {list(lens)} "
                         f"(window {window}, {steps} steps of {q} tokens): every row would start at the same position")
    return [s * rank[j] for j in range(w)]


# ported from: kernel_workflow/layer/scripts/stage_probe.py:fresh_source:1265 @044c6464
def fresh_source(sigs, meta):
    """``(i0, mt)``: the captured step the fresh sequence takes its batch shape, args and seed pages from, and whether
    its rows get per-row offsets (``fresh_offsets``). A task frozen before MT (no ``meta.mt`` / MT harness): the first
    sig's first step and no offsets -- the fresh sequence it always had. An MT task (``mt_cases.is_mt``): the first
    mixed-context case (``_mix`` sig) when there is one, else the first sig; offsets on."""
    i0 = sigs[0][3][0]
    if not MT.is_mt(meta):
        return i0, False
    for sig, _, _, idxs in sigs:
        p = MT.parse_sig(sig)
        if p and p.get("mix") and idxs:
            return idxs[0], True
    return i0, True


# ported from: kernel_workflow/layer/scripts/stage_probe.py:cached_order:1280 @044c6464
def cached_order(sigs, meta):
    """The sigs in the order the cached sequence tries them for a run of consecutive captured steps: as given for a task
    frozen before MT; an MT task's mixed-context cases (``_mix``: rows of different lengths, each following its own
    +1 rule) first, the others after in their order."""
    if not MT.is_mt(meta):
        return sigs
    mix = [x for x in sigs if (MT.parse_sig(x[0]) or {}).get("mix")]
    return mix + [x for x in sigs if x not in mix]


# ported from: kernel_workflow/layer/scripts/stage_probe.py:fresh_layout:1290 @044c6464
def fresh_layout(d, t, q=1):
    """Step ``t`` (1-based) of a fresh sequence whose rows start at offsets ``d`` (``mt_cases.step_layout`` with the
    offsets as the rows' contexts): ``seq_lens`` per row, ``positions`` per token (request-major)."""
    return MT.step_layout([int(x) for x in d], int(q), int(t) - 1)


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_at_rows:1296 @044c6464
def _at_rows(x, pos):
    """``x`` with an integer tensor of one entry per token (``numel == len(pos)``) set to the tokens' positions
    ``pos``; all equal: ``full_like`` (exactly the scalar rewrite the fresh sequence always made). Anything else as is."""
    import torch
    if torch.is_tensor(x) and not x.is_floating_point() and x.numel() == len(pos):
        if len(set(pos)) == 1:
            return torch.full_like(x, pos[0])
        return torch.tensor(list(pos), dtype=x.dtype, device=x.device).reshape(x.shape)
    return x


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_positions_rows:1307 @044c6464
def _positions_rows(C, a, kw, pos, use_io):
    """(args, kwargs) of a fresh step with the per-token positions ``pos``. ``use_io`` and a decoder with ``meta.io``:
    only the args of role ``positions`` (``cases_vllm.DecoderCases._positions_at``, per token; token ids keep their
    captured values); else every integer tensor of one entry per token (``_at_rows``)."""
    import torch
    io = getattr(C, "io", None) if use_io else None
    if not io:
        return tuple(_at_rows(x, pos) for x in a), {k: _at_rows(v, pos) for k, v in kw.items()}
    if len(set(pos)) == 1:
        return C._positions_at(a, kw, pos[0])
    idx = {r["index"] for r in io["args"] if r.get("sub") == "positions"}
    names = {r["name"] for r in io["args"] if r.get("sub") == "positions"}

    def fill(x):
        if not torch.is_tensor(x):
            return x
        if x.numel() != len(pos):
            raise ValueError(f"fresh sequence: a positions arg of {x.numel()} entries for {len(pos)} tokens")
        return torch.tensor(list(pos), dtype=x.dtype, device=x.device).reshape(x.shape)

    return (tuple(fill(x) if j in idx else x for j, x in enumerate(a)),
            {k: fill(v) if k in names else v for k, v in kw.items()})


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_cycled:1375 @044c6464
def _cycled(pages, n):
    """The first ``n`` pages of ``pages``, cycled (the harness's fresh_sequence seeds its rows the same way)."""
    import torch
    return pages[torch.arange(int(n)) % pages.shape[0]]


# ported from: kernel_workflow/layer/scripts/stage_probe.py:build_sequences:1381 @044c6464
def build_sequences(cases, h, meta, steps, n_single):
    """{"single": [...], "cached": [...], "fresh": [...]}; each case {"args", "src", "window"}: ``src`` the
    captured step index its extra (scales, ...) comes from, ``window`` the KV window per sequence
    ({seq_len, first_block, base, n}). Built fresh on every call (new caches)."""
    import torch
    C = _decoder(cases)
    out = {"single": [], "cached": [], "fresh": []}
    vq = verify_q(meta)
    if vq is not None and (C is None or getattr(C, "_per_cache", False) or not _sgl_env(C)):
        # fail closed: a declared verify phase is never left unprobed (vLLM verify replay is not built: the freeze
        # refuses vLLM target_verify, cases_vllm_mt.stage_context_phase raises; a cases.py without a generated
        # DecoderCases has no verify replay at all)
        raise NotImplementedError("stage_probe: the task declares target_verify, but verify probe sequences are built on "
                           "the SGLang MT harness only (cases_sglang_mt: verify_kv / advance +Q); this harness "
                           f"({type(C).__name__ if C is not None else 'no DecoderCases'}) has none")
    if C is None:
        out["single"] = [{"args": c["args"], "src": None, "window": None}
                         for c in (cases.eager_cases(h, meta) if hasattr(cases, "eager_cases") else [])[:n_single]]
        out["cached"] = [{"args": c["args"], "src": None, "window": None}
                         for c in (cases.sequence_cases(h, meta) if hasattr(cases, "sequence_cases") else [])
                         if c.get("ref") is not None][:steps]
        return out
    if vq is not None:
        out.update({k: [] for k in VERIFY_SEQS})
    cv = _cases_vllm_of(C)
    S = C.steps
    if getattr(C, "_per_cache", False):
        return _build_multi(C, cv, S, steps, n_single, out, meta)

    def window_of(step):
        ex = step.get("extra") or {}
        kws = ex.get("kv_window") or []
        if not kws:
            return None
        bs = int(ex["block_size"])
        _, _, rows = cv.compact_blocks(kws, bs)
        return [{"seq_len": int(kw["seq_len"]), "first_block": int(kw["first_block"]), "base": int(base),
                 "n": int(last - first + 1)} for kw, (first, last, base) in zip(kws, rows)]

    if _sgl_env(C):
        return _build_sglang(C, cv, S, steps, n_single, out, window_of, meta)
    sigs = C.sigs()
    for sig, _, _, idxs in sigs[:max(0, n_single)]:
        i = idxs[0]
        out["single"].append({"args": C.args(S[i]), "src": i, "window": window_of(S[i]), "sig": sig})
    best = []
    for sig, _, _, idxs in cached_order(sigs, meta):
        bs = int(S[idxs[0]]["extra"]["block_size"])
        run = cv.consecutive_run(S, idxs, bs, steps)
        if len(run) >= steps:
            best = run
            break
        best = max(best, run, key=len)
    cache = None
    for i in best[:steps]:
        kv = C.kv(S[i], cache=cache, pages=cache is None)
        cache = kv.cache
        out["cached"].append({"args": C.args(S[i], kv), "src": i, "window": window_of(S[i])})
    i0, mt = fresh_source(sigs, meta)
    s = S[i0]
    ex = s.get("extra") or {}
    kws = ex.get("kv_window")
    if kws:
        bs, w = int(ex["block_size"]), len(kws)
        # per-row offsets (MT task): row j's step t at seq_len d[j] + t, its first d[j] positions seeded
        d = fresh_offsets([int(kw["seq_len"]) for kw in kws], steps, window=int(ex.get("window") or 0)) \
            if mt else [0] * w
        bps = (max(d) + steps - 1) // bs + 1
        page_shape = list(kws[0]["pages"].shape[1:])
        seed = [_cycled(kw["pages"], bps) for kw in kws] if any(d) else None
        g = torch.Generator(device=C.env.device).manual_seed(310)
        cache = None
        if seed is None:
            # no offsets: the empty cache in the captured pages' dtype (fresh_kv without a seed defaults to uint8,
            # right only for an fp8 cache); built exactly as LayerEnv.fresh_kv builds it. A seeded (MT) first call
            # starts from cache None so fresh_kv seeds it and takes the seed's dtype.
            dt = kws[0]["pages"].dtype
            n_blocks = w * bps + 1
            cache = (C.env.planned_cache(n_blocks, page_shape, dt) if getattr(C.env, "planned_kv", False)
                     else torch.zeros([n_blocks] + list(page_shape), dtype=dt, device=C.env.device))
        for t in range(1, steps + 1):
            lay = fresh_layout(d, t)
            if seed is None:        # no offsets: from an empty cache, exactly as before
                kv = C.env.fresh_kv(lay["seq_lens"], bs, page_shape, bps, cache=cache)
            else:                   # the first call seeds every row's blocks (its prefix); later calls carry them
                kv = C.env.fresh_kv(lay["seq_lens"], bs, page_shape, bps, cache=cache,
                                    seed=seed if cache is None else None)
            cache = kv.cache
            a, kw, _ = C.random_args(s, g, kv=kv)
            win = [{"seq_len": L, "first_block": 0, "base": j * bps, "n": (L - 1) // bs + 1}
                   for j, L in enumerate(lay["seq_lens"])]
            a, kw = _positions_rows(C, a, kw, lay["positions"], use_io=seed is not None)
            out["fresh"].append({"args": (a, kw, kv), "src": i0, "window": win})
    return out


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_sgl_env:1482 @044c6464
def _sgl_env(C):
    """The DecoderCases runs on SGLang's runtime (``cases_sglang.LayerEnv``): a token-row KV pool per layer (K and
    V in two buffers, page size 1, addressed through ``req_to_token``), decode batches made by ``decode_kv`` /
    ``advance``."""
    env = getattr(C, "env", None)
    return all(callable(getattr(env, a, None)) for a in ("decode_kv", "advance")) and \
        all(getattr(env, a, None) is not None for a in ("k_bytes", "v_bytes"))


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_sgl_free:1491 @044c6464
def _sgl_free(C):
    """Give back the pool tokens and request rows of the previous ``_build_sglang`` (each repeat builds its
    sequences anew); a runtime without the calls keeps them (the pool is sized for a few repeats)."""
    env = C.env
    for kv in getattr(C, "_probe_kvs", None) or []:
        try:
            for t in kv.token_ids:
                env.alloc.free(t)
            env.release_req_rows(kv.req_rows)
        except Exception:
            pass
    C._probe_kvs = []


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_build_sglang:1505 @044c6464
def _build_sglang(C, cv, S, steps, n_single, out, window_of, meta=None):
    """``build_sequences`` on SGLang (``_sgl_env``): the same three sequences, made as ``cases_sglang`` makes
    its own sequence run. single = a captured step on its memoized batch (``C.args``); cached = consecutive
    captured steps (the harness's ``_follows``: every sequence one token longer; page size 1 has no block
    boundary) on ONE ``decode_kv`` seeded from the first step's window with ``spare`` tokens, the later steps
    ``advance`` on the same rows, so each reads what the kernel wrote before; fresh = positions 0..steps-1 on
    one unseeded ``decode_kv(spare=)`` (every row attention reads was written by the kernel in this sequence); an
    MT task's rows start at their offsets d_j (``fresh_offsets``), positions 0..d_j-1 seeded from the captured
    row (K / V pages and, on a DSA layer, its index-K pages), the compact window bases a running sum.
    Windows: ``compact_blocks`` at block size 1 (one compact row per position of the window)."""
    import torch
    env = C.env
    _sgl_free(C)
    vq = verify_q(meta)
    allsigs = C.sigs()
    # a task with target_verify: the decode sequences over its decode cases, the tv_* ones over its verify cases
    sigs = allsigs if vq is None else [x for x in allsigs if _sig_phase(x[0]) == MT.DECODE]
    for sig, _, _, idxs in sigs[:max(0, n_single)]:
        i = idxs[0]
        out["single"].append({"args": C.args(S[i]), "src": i, "window": window_of(S[i]), "sig": sig})
    fol = getattr(C, "_follows", None)      # bound (the MT harness overrides the static rule with a method)
    best = []
    for sig, _, _, idxs in cached_order(sigs, meta):
        run = cv.consecutive_run(S, idxs, 1, steps, follow=fol)
        if len(run) >= steps:
            best = run
            break
        best = max(best, run, key=len)
    best = best[:steps]
    if best and (S[best[0]].get("extra") or {}).get("kv_window"):
        kv0 = env.decode_kv(S[best[0]]["extra"]["kv_window"], spare=len(best) - 1)
        C._probe_kvs.append(kv0)
        for j, i in enumerate(best):
            kv = kv0 if j == 0 else env.advance(kv0, j)
            out["cached"].append({"args": C.args(S[i], kv), "src": i, "window": window_of(S[i])})
    if vq is not None:
        _build_sglang_verify(C, cv, S, steps, n_single, out, window_of, meta, vq,
                             [x for x in allsigs if _sig_phase(x[0]) == MT.VERIFY])
    if not sigs:
        return out
    i0, mt = fresh_source(sigs, meta)
    s = S[i0]
    ex = s.get("extra") or {}
    kws = ex.get("kv_window")
    if kws and steps >= 1:
        w = len(kws)
        d = fresh_offsets([int(kw["seq_len"]) for kw in kws], steps, window=int(ex.get("window") or 0)) \
            if mt else [0] * w
        g = torch.Generator(device=env.device).manual_seed(310)
        wins = []
        for j, kw in enumerate(kws):
            wd = {"seq_len": d[j] + 1, "first_block": 0, "pages": None}
            if d[j]:
                # positions 0..d[j]-1 are read by every step and written by none: seeded from the captured row (and
                # its index-K pages on a DSA layer; decode_kv refuses a window without them); position d[j] is the
                # first step's own (the probe poisons it, the kernel writes it)
                wd["pages"] = _cycled(kw["pages"], d[j] + 1)
                if kw.get("index_k_pages") is not None:
                    wd["index_k_pages"] = kw["index_k_pages"]
            wins.append(wd)
        kvf = env.decode_kv(wins, spare=steps - 1)
        C._probe_kvs.append(kvf)
        # compact numbering of the window rows: row j's tokens after the earlier rows' (a running sum)
        base = [sum(d[:j]) + j * steps for j in range(w)]
        for t in range(1, steps + 1):
            kv = kvf if t == 1 else env.advance(kvf, t - 1)
            a, kw, _ = C.random_args(s, g, kv=kv)
            lay = fresh_layout(d, t)
            win = [{"seq_len": L, "first_block": 0, "base": base[j], "n": L} for j, L in enumerate(lay["seq_lens"])]
            a, kw = _positions_rows(C, a, kw, lay["positions"], use_io=False)
            out["fresh"].append({"args": (a, kw, kv), "src": i0, "window": win})
    return out


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_sig_phase:1579 @044c6464
def _sig_phase(sig):
    p = MT.parse_sig(sig)
    return p["phase"] if p else MT.DECODE


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_step_q:1584 @044c6464
def _step_q(step):
    """Q of a recorded verify step (``extra.verify.q_per_req``), None for a decode step."""
    v = ((step or {}).get("extra") or {}).get("verify")
    return int(v["q_per_req"]) if isinstance(v, dict) and v.get("q_per_req") is not None else None


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_build_sglang_verify:1590 @044c6464
def _build_sglang_verify(C, cv, S, steps, n_single, out, window_of, meta, q, vsigs):
    """The verify sequences of a task declaring target_verify (``verify_q``), on the MT SGLang harness
    (``cases_sglang_mt``: ``verify_kv`` / ``advance`` +Q per step / ``kv_for_step`` of a verify step):
      tv_single  the first ``n_single`` verify cases' first captured step on its memoized verify batch;
      tv_cached  consecutive captured verify steps (the harness's ``_follows``: every request +Q, same Q / R) on ONE
                 ``verify_kv`` seeded from the first step's windows with (n-1)*Q spare tokens, later steps
                 ``advance`` on the same rows (each reads the Q rows per request the kernel wrote before);
      tv_fresh   step t (1-based) of R requests at offsets d_j (``fresh_offsets(q=Q)``; [0] for one request):
                 prefix d_j + (t-1)*Q, writes positions d_j + (t-1)*Q .. d_j + t*Q - 1 (``fresh_layout(d, t, Q)``),
                 positions 0..d_j-1 seeded from the captured request (K / V pages, index-K pages); the [T]
                 positions arg per token; windows ``{seq_len: d_j + t*Q, first_block 0, base: running sum of
                 d_j + steps*Q, n: seq_len}``.
    Every step of a verify case is checked to be Q tokens per request (the case's sig and the record agree with
    meta.mt.verify.q_per_req); fail closed otherwise."""
    import torch
    env = C.env
    if not callable(getattr(env, "verify_kv", None)):
        raise RuntimeError("stage_probe: the task declares target_verify but its harness env has no verify_kv "
                           "(cases_sglang_mt): the verify probe sequences cannot be built")
    if not vsigs:
        raise RuntimeError("stage_probe: the task declares target_verify but its harness has no verify case")
    for sig, _, _, idxs in vsigs:
        sq = (MT.parse_sig(sig) or {}).get("Q")
        bad = [i for i in idxs if _step_q(S[i]) != q]
        if sq != q or bad:
            raise RuntimeError(f"stage_probe: verify case {sig}: Q {sq} / captured steps {bad[:4]} not Q={q} tokens "
                               "per request (meta.mt.verify.q_per_req)")
    for sig, _, _, idxs in vsigs[:max(0, n_single)]:
        i = idxs[0]
        out["tv_single"].append({"args": C.args(S[i]), "src": i, "window": window_of(S[i]), "sig": sig})
    fol = getattr(C, "_follows", None)      # bound: the MT harness's rule is an instance method (+Q per request)
    best = []
    for sig, _, _, idxs in cached_order(vsigs, meta):
        run = cv.consecutive_run(S, idxs, 1, steps, follow=fol)
        if len(run) >= steps:
            best = run
            break
        best = max(best, run, key=len)
    best = best[:steps]
    if best and (S[best[0]].get("extra") or {}).get("kv_window"):
        kv0 = env.verify_kv(S[best[0]]["extra"]["kv_window"], q, spare=(len(best) - 1) * q)
        C._probe_kvs.append(kv0)
        for j, i in enumerate(best):
            kv = kv0 if j == 0 else env.advance(kv0, j)
            out["tv_cached"].append({"args": C.args(S[i], kv), "src": i, "window": window_of(S[i])})
    i0, _ = fresh_source(vsigs, meta)
    s = S[i0]
    ex = s.get("extra") or {}
    kws = ex.get("kv_window")
    if not kws or steps < 1:
        return out
    R = len(kws)
    # offsets inside each request's captured context with room for its Q rows (the seeded prefix and its index-K
    # pages exist in the capture); a sliding window never slides within the fresh steps
    d = fresh_offsets([int(kw["seq_len"]) - q + 1 for kw in kws], steps, window=int(ex.get("window") or 0), q=q)
    g = torch.Generator(device=env.device).manual_seed(311)
    wins = []
    for j, kw in enumerate(kws):
        wd = {"seq_len": d[j] + q, "first_block": 0, "pages": None}
        if d[j]:
            # positions 0..d[j]-1 are read by every step and written by none: seeded from the captured request (its
            # index-K pages too); d[j]..d[j]+Q-1 are the first step's own rows (poisoned, written by the kernel)
            wd["pages"] = _cycled(kw["pages"], d[j] + q)
            if kw.get("index_k_pages") is not None:
                wd["index_k_pages"] = kw["index_k_pages"]
        wins.append(wd)
    kvf = env.verify_kv(wins, q, spare=(steps - 1) * q)
    C._probe_kvs.append(kvf)
    base = [sum(d[:j]) + j * steps * q for j in range(R)]
    for t in range(1, steps + 1):
        kv = kvf if t == 1 else env.advance(kvf, t - 1)
        a, kw_, _ = C.random_args(s, g, kv=kv)
        lay = fresh_layout(d, t, q)
        win = [{"seq_len": L, "first_block": 0, "base": base[j], "n": L} for j, L in enumerate(lay["seq_lens"])]
        a, kw_ = _positions_rows(C, a, kw_, lay["positions"], use_io=False)
        out["tv_fresh"].append({"args": (a, kw_, kv), "src": i0, "window": win})
    return out


# ported from: kernel_workflow/layer/scripts/stage_probe.py:_build_multi:1669 @044c6464
def _build_multi(C, cv, S, steps, n_single, out, meta=None):
    """``build_sequences`` of a per-cache layer (``cases_vllm.MultiKV``, one buffer per KV cache in its own block
    size), on the decoder's own builders: single = a captured step on its own pages (``run_kv``); cached =
    consecutive captured steps (``follows_caches``) on one plan seeded from the first (``run_kv``); fresh =
    positions 0..steps-1 on ONE ``fresh_multi_kv`` layout, the tables / slots rebuilt per step, so every step
    reads what the kernel wrote before (unwritten positions keep the seeded pages, never read); an MT task's rows
    start at their offsets d_j (``fresh_offsets``) on the same seeded layout. Each case's
    ``mwin`` = {cache: [{seq_len, first_block, n}] per sequence}: the logical window the reference reads."""
    import torch
    env = C.env

    def mwin(step):
        recs = env.cache_records(step.get("extra") or {})
        return {n: [{"seq_len": int(kw["seq_len"]), "first_block": int(kw["first_block"]),
                     "n": int(kw["pages"].shape[0])} for kw in (r.get("kv_window") or [])] for n, r in recs.items()}

    sigs = C.sigs()
    for sig, _, _, idxs in sigs[:max(0, n_single)]:
        i = idxs[0]
        out["single"].append({"args": C.args(S[i]), "src": i, "window": None, "mwin": mwin(S[i]), "sig": sig})
    recs = {}

    def rec(s):
        k = id(s)
        if k not in recs:
            recs[k] = env.cache_records(s.get("extra") or {})
        return recs[k]

    best = []
    for sig, _, _, idxs in cached_order(sigs, meta):
        run = cv.consecutive_run(S, idxs, None, steps, follow=lambda a, b: cv.follows_caches(rec(a), rec(b)))
        if len(run) >= steps:
            best = run
            break
        best = max(best, run, key=len)
    if best:
        kvs = env.run_kv([S[i].get("extra") or {} for i in best[:steps]])
        for i, kv in zip(best[:steps], kvs):
            out["cached"].append({"args": C.args(S[i], kv), "src": i, "window": None, "mwin": mwin(S[i])})
    i0, mt = fresh_source(sigs, meta)
    s = S[i0]
    r0 = env.cache_records(s.get("extra") or {})
    if not r0 or steps < 1:
        return out
    kws0 = next(iter(r0.values()))["kv_window"]
    w = len(kws0)
    # per-row offsets (MT task): every cache's row j at seq_len d[j] + t; fresh_multi_kv seeds every row's blocks
    # (the captured pages, cycled), so the prefix positions 0..d[j]-1 hold captured data
    wnd = [int(((getattr(c, "geom", None) or {}).get("window")) or 0) for c in env.caches]
    wnd = min([x for x in wnd if x > 1], default=0)
    d = fresh_offsets([int(kw["seq_len"]) for kw in kws0], steps, window=wnd) if mt else [0] * w
    n_max = max(d) + int(steps)
    kv0 = env.fresh_multi_kv([x + 1 for x in d], n_max, r0)
    g = torch.Generator(device=env.device).manual_seed(310)
    for t in range(1, steps + 1):
        lay = fresh_layout(d, t)
        lens = lay["seq_lens"]
        tables, slots, mw = {}, {}, {}
        for c in env.caches:
            bps = (n_max - 1) // c.block_size + 1
            # the layout fresh_multi_kv seeded (block 0 = vLLM's null block, unused; scratch after)
            rows = [(0, bps - 1, 1 + j * bps) for j in range(w)]
            tables[c.name], slots[c.name] = env._tables(c, rows, w * bps + 1, bps, lens)
            mw[c.name] = [{"seq_len": L, "first_block": 0, "n": (L - 1) // c.block_size + 1} for L in lens]
        kv = env._multi(kv0.bufs, tables, slots, lens)
        a, kw, _ = C.random_args(s, g, kv=kv)
        # only the positions arg with meta.io (token ids keep their captured values: hash routing)
        a, kw = _positions_rows(C, a, kw, lay["positions"], use_io=True)
        out["fresh"].append({"args": (a, kw, kv), "src": i0, "window": None, "mwin": mw})
    return out



_BUILT = {}


def probe_sequences_for(cases, env, kind, phase, steps):
    """One hook call of the judge: kind (single / cached / fresh) of phase (decode / target_verify).
    build_sequences builds every sequence of a repeat at once on fresh caches (an SGLang build frees the
    previous one's pool rows); the judge asks each (phase, kind) once per repeat, so a repeated request starts a
    new build. env.n_single / env.steps: the judge's single-case count and sequence length."""
    name = kind if phase == "decode" else f"tv_{kind}"
    st = _BUILT.setdefault(id(cases), {"seqs": None, "used": set()})
    if st["seqs"] is None or name in st["used"]:
        h, meta = getattr(env, "h", None), getattr(env, "meta", None)
        st["seqs"] = build_sequences(cases, h, meta, int(getattr(env, "steps", steps)),
                                     int(getattr(env, "n_single", steps)))
        st["used"] = set()
    st["used"].add(name)
    if name not in st["seqs"]:
        raise NotImplementedError(f"probe_seq: no {name} sequence on this harness (phase {phase})")
    return st["seqs"][name]
