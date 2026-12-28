"""probe_seq_vllm_tv.py -- vLLM target_verify probe sequences (tv_single / tv_cached / tv_fresh) of a task on the vLLM
MT harness with the tv1 verify generation (``meta.vllm_tv.generation == "tv1"``: hooks/cases_vllm_tv.py,
fw_vllm_tv.py, vllm_tv_guard.py, prefix_live_vllm_tv.py). METHOD code (unpinned): copy it into ``<task>/hooks/`` next to
``probe_seq.py`` (both are needed; this file loads ``probe_seq.py`` from its own directory).

LABEL: written for vLLM 0.32.1rc1.dev602 (5d35ce393) and the tv1 shim bytes of the proven example package
(tools/vendor_hooks.py PROVEN_REV 6b20dde5), session mktv1 2026-12-23 (DECISIONS MKTV-1). After a framework / shim
bump re-read the env methods listed in ``ENV_CALLS``; a missing one is a refusal (NotImplementedError: Module B blocks
the phase), never a guess.

There is no OLD builder to port: OLD's stage_probe refused a vLLM verify task (``verify_probe_supported`` ->
route=stages). The method is OLD's for the other harnesses (stage_probe.py @044c6464), on the tv1 shim's own replay:
  * ``_build_sglang_verify``:1590 -- the three verify sequences, Q tokens per request per step, every verify sig's Q
    and every captured step's ``extra.verify.q_per_req`` checked against meta.mt.verify.q_per_req, the fresh requests
    at ``fresh_offsets(lens - Q + 1, steps, q=Q)`` (each request's seeded prefix lies inside its captured prefix),
    ONE state object for the whole sequence (step t reads what the kernel wrote at steps < t);
  * ``_build_multi``:1669 -- a per-cache layer: the cached run planned once for the whole run, the fresh layout
    seeded with the captured pages, tables / slots rebuilt per step on the SAME buffers; windows ``mwin``;
  * fw_vllm_tv (tv1) -- ``verify_run_kv`` + ``advance`` (single cache, +Q per request), ``run_verify_kv`` (per
    cache), ``fresh_verify_kv`` / ``fresh_verify_multi_kv`` (captured pages cycled, never random bytes), the fresh
    positions written at ``extra.verify.positions_arg`` (``_fresh_verify`` / ``put_arg``), ``seq_lens`` = prefix + Q
    (``prefix_plus_q``, vLLM's semantics).
Differs from the harness's own ``_fresh_verify`` on purpose: that one builds a NEW cache per step (the UT sequence
check); the probe's fresh sequence must read its own earlier writes (judge J-P6), so step t is advanced on ONE cache.

Decode sequences of such a task: ``probe_seq.build_sequences`` (the OLD code, unchanged) over the decode cases only:
the harness's own switch ``TVDecoderCases._tv_decode_only`` (its ``sigs()`` then lists decode sigs only) and a
decode-only view of meta (so probe_seq's refusal of a vLLM verify phase does not fire for the decode half). A task
that declares no target_verify, or runs on another harness (SGLang MT: probe_seq's own verify builder), goes to
``probe_seq`` unchanged; a vLLM verify task without the tv1 env is refused (NotImplementedError).

Every verify step is checked before it is returned (fail closed, RuntimeError): Q per request; prefix P_r, seq_lens
P_r + Q, positions P_r + arange(Q), R x Q slots, each slot at its position's block and offset of the step's own
compact layout (re-derived here, not read back from the shim); +Q per request from one step to the next; every step
of a sequence on the same KV buffers. A state (recurrent) cache is refused: its verify columns / num_accepted are not
modelled here.

Wire it into layer_hooks.py (instead of probe_seq.probe_sequences_for)::

    def probe_sequences(env, kind, phase, steps):
        return _hook_module("probe_seq_vllm_tv").probe_sequences_for(_ProbeCases, env, kind, phase, steps)

Rules (judge contract): never re-seed state per step, never poison slots here (the judge does), build fresh caches on
each repeat (the judge asks single, cached, fresh once per repeat).

JUDGE GAPS MKTV-4 J1 / J2 (kernel_workflow/layer_author/judge/probe.py) were FIXED in MKDRAFT2 (re-pin pending):
  J1  the reference ``extra.verify`` (prefix_lens, positions, query_start_loc, out_cache_loc_rows, num_actual_tokens,
      and a top-level ``extra.positions``) of a vLLM verify call is the CALL's batch (``kv["verify_call"]``), not the
      source step's; the captured seq_lens_semantics stay. Before the fix tv_fresh got the stale source fields.
  J2  a single-cache vLLM verify call record carries ``slot_seq`` (row -> request) and ``slot_pos`` (row -> position),
      so ``chain_seq`` attributes written rows to their request (it never gets ``q_per_req``, which selects the SGLang
      record). Tests: tests/test_probe_seq_vllm_tv.py ``test_judge_j1_*`` / ``test_judge_j2_*``.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TV_META_KEY = "vllm_tv"           # == cases_vllm_tv.META_KEY
TV_GEN = "tv1"                    # == cases_vllm_tv.GEN
TV_MODULE = "_vtv_fw_vllm_tv"     # sys.modules key of the task's fw_vllm_tv (cases_vllm_tv.MODULE_KEYS)
FRESH_SEED = 311                  # == probe_seq._build_sglang_verify's generator seed
# the tv1 env methods the sequences are built with (fw_vllm_tv.TV_LAYER_ENV_METHODS subset + LayerEnv.cache_records)
ENV_CALLS = ("verify_kv", "verify_run_kv", "advance", "fresh_verify_kv", "fresh_verify_multi_kv", "run_verify_kv",
             "_verify_tables", "_verify_multi", "cache_records")
CASES_CALLS = ("verify_steps", "kv", "args", "random_args", "sigs")
PS_KEY = "_mkps_probe_seq"


class ProbeSeqError(RuntimeError):
    """A built verify step that is not what the declared verify batch says (fail closed)."""


def _ps():
    """The probe_seq module of this directory (the one layer_hooks loaded, when it did; else loaded here)."""
    path = os.path.realpath(os.path.join(HERE, "probe_seq.py"))
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and os.path.realpath(f) == path and callable(getattr(m, "build_sequences", None)):
            return m
    spec = importlib.util.spec_from_file_location(PS_KEY, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[PS_KEY] = m
    spec.loader.exec_module(m)
    return m


def declared(meta):
    """``meta.vllm_tv.generation == "tv1"``."""
    b = (meta or {}).get(TV_META_KEY)
    return isinstance(b, dict) and b.get("generation") == TV_GEN


def tv_env(C):
    """The DecoderCases runs the tv1 replay (its env has every ``ENV_CALLS``, the cases every ``CASES_CALLS``)."""
    env = getattr(C, "env", None)
    return env is not None and all(callable(getattr(env, a, None)) for a in ENV_CALLS) \
        and all(callable(getattr(C, a, None)) for a in CASES_CALLS)


def decode_meta(meta, MT):
    """``meta`` with target_verify taken out of ``meta.mt.phases`` (the decode half of a verify task)."""
    m = dict(meta or {})
    mt = dict(m.get("mt") or {})
    mt["phases"] = [p for p in (mt.get("phases") or []) if MT.phase_of(p) != MT.VERIFY] or [MT.DECODE]
    m["mt"] = mt
    return m


def _ints(x):
    if x is None:
        return []
    if hasattr(x, "reshape") and hasattr(x, "tolist"):
        return [int(v) for v in x.reshape(-1).tolist()]
    return [int(v) for v in x]


def _true_window(C, ex, q):
    """The smallest TRUE window (> 1) of the step's caches (``fw_vllm_tv.true_windows``: the generator widened a
    windowed cache of a verify step to W + Q - 1), 0 without one. RuntimeError when a cache is windowed and the task's
    fw_vllm_tv is not loaded (fail closed, never a window the fresh rows could slide in)."""
    env = C.env
    lc = getattr(env, "lc", None)
    ents = lc.kv_entries(ex) if lc is not None and hasattr(lc, "kv_entries") else list(env.cache_records(ex).values())
    if not isinstance(ex.get("kv_caches"), list) and ex.get("kv_window") and not ents:
        ents = [ex]
    ents = [e for e in ents if isinstance(e, dict) and e.get("status") != "no_cache"]
    if not any(int(e.get("window") or 0) > 1 for e in ents):
        return 0
    fv = None
    for cls in type(env).__mro__:
        if cls.__dict__.get("_mk_vtv_tv"):
            fv = sys.modules.get(cls.__module__)
            break
    fv = fv or sys.modules.get(TV_MODULE)
    if fv is None or not callable(getattr(fv, "true_windows", None)):
        raise ProbeSeqError("probe_seq_vllm_tv: a windowed cache and no fw_vllm_tv.true_windows loaded (the TRUE "
                            "window of a verify step is not the recorded one)")
    ws = [int(w) for w in fv.true_windows(ex, ents, q).values() if w and int(w) > 1]
    return min(ws) if ws else 0


def _put_positions(a, kw, parg, pos):
    """(args, kwargs) with the argument at ``parg`` (``extra.verify.positions_arg``: {name, index}) set to ``pos``
    (``fw_vllm_tv.put_arg``'s rule; the argument must hold one entry per token)."""
    import torch
    a, kw = list(a), dict(kw)
    i, name = (parg or {}).get("index"), (parg or {}).get("name")
    if i is not None and 0 <= int(i) < len(a):
        where, old = ("a", int(i)), a[int(i)]
    elif name is not None and name in kw:
        where, old = ("k", name), kw[name]
    else:
        raise ProbeSeqError(f"probe_seq_vllm_tv: positions argument {parg} is not among the call's {len(a)} args / "
                            f"kwargs {sorted(kw)}")
    if not torch.is_tensor(old) or old.is_floating_point() or int(old.numel()) != len(pos):
        raise ProbeSeqError(f"probe_seq_vllm_tv: positions argument {parg} is not an integer tensor of {len(pos)} "
                            f"entries ({type(old).__name__} {getattr(old, 'shape', None)})")
    new = torch.tensor(list(pos), dtype=old.dtype, device=old.device).reshape(old.shape)
    if where[0] == "a":
        a[where[1]] = new
    else:
        kw[where[1]] = new
    return tuple(a), kw


def _expect_slot(row, pos, bs):
    """The token-unit slot of position ``pos`` of a request on compact row ``(first, last, base)`` (the worker's
    slot mapping on a compact layout, re-derived: ``cases_vllm.token_slots`` of a sequence of length pos + 1)."""
    first, last, base = (int(x) for x in row)
    lb = int(pos) // int(bs)
    if not first <= lb <= last:
        raise ProbeSeqError(f"probe_seq_vllm_tv: position {pos} is in logical block {lb}, outside the planned blocks "
                            f"{first}..{last}")
    return (base + lb - first) * int(bs) + int(pos) % int(bs)


def check_step(env, kv, q, prefix, what):
    """Fail closed unless ``kv`` is the verify batch of requests at ``prefix`` with Q = ``q`` tokens each: kv.q, the
    prefixes, seq_lens = prefix + Q (prefix_plus_q), positions P_r + arange(Q) request-major, R x Q tokens and slots,
    each slot at its position's block / offset of the kv's own compact rows (per cache with a slot mapping)."""
    q, prefix = int(q), [int(p) for p in prefix]
    R, T = len(prefix), len(prefix) * q
    pos = [p + j for p in prefix for j in range(q)]
    got = {"q": int(getattr(kv, "q", 0) or 0), "prefix": _ints(getattr(kv, "prefix", None)),
           "seq_lens": _ints(getattr(kv, "seq_lens", None)), "positions": _ints(getattr(kv, "positions", None)),
           "num_tokens": int(getattr(kv, "num_tokens", -1))}
    want = {"q": q, "prefix": prefix, "seq_lens": [p + q for p in prefix], "positions": pos, "num_tokens": T}
    bad = {k: (got[k][:8] if isinstance(got[k], list) else got[k]) for k in want if got[k] != want[k]}
    if bad:
        raise ProbeSeqError(f"probe_seq_vllm_tv: {what}: the verify batch is not R={R} requests x Q={q} at prefixes "
                            f"{prefix[:8]} (got {bad})")
    if isinstance(getattr(kv, "bufs", None), dict):
        plans = getattr(kv, "plans", None) or {}
        for c in env.caches:
            sl = _ints(kv.slots[c.name])
            if len(sl) != T:
                raise ProbeSeqError(f"probe_seq_vllm_tv: {what}: cache {c.name}: {len(sl)} slots for {T} tokens")
            if not getattr(c, "uses_slot_mapping", True):
                continue
            if c.name not in plans:
                raise ProbeSeqError(f"probe_seq_vllm_tv: {what}: cache {c.name}: no compact plan on the verify batch")
            rows = plans[c.name][0]
            exp = [_expect_slot(rows[t // q], pos[t], c.block_size) for t in range(T)]
            if sl != exp:
                raise ProbeSeqError(f"probe_seq_vllm_tv: {what}: cache {c.name}: slots {sl[:8]} are not the tokens' "
                                    f"positions on the compact layout ({exp[:8]})")
        return
    rows, bs = getattr(kv, "rows", None), getattr(kv, "block_size", None)
    sl = _ints(getattr(kv, "slots", None))
    if rows is None or not bs or len(rows) != R:
        raise ProbeSeqError(f"probe_seq_vllm_tv: {what}: the single-cache verify batch carries no compact rows "
                            "(verify_kv / verify_run_kv / fresh_verify_kv lay them out)")
    exp = [_expect_slot(rows[t // q], pos[t], bs) for t in range(T)]
    if sl != exp:
        raise ProbeSeqError(f"probe_seq_vllm_tv: {what}: slots {sl[:8]} are not the tokens' positions on the compact "
                            f"layout ({exp[:8]})")


def _buffers(kv):
    if isinstance(getattr(kv, "bufs", None), dict):
        return {n: b[1] for n, b in kv.bufs.items()}
    return {"<single>": kv.cache}


def _same_buffers(kvs, what):
    """Every step of a sequence on the first step's KV buffers (the state carries; never re-seeded)."""
    if not kvs:
        return
    b0 = _buffers(kvs[0])
    for t, kv in enumerate(kvs[1:], 1):
        b = _buffers(kv)
        if set(b) != set(b0) or any(b[n] is not b0[n] for n in b0):
            raise ProbeSeqError(f"probe_seq_vllm_tv: {what}: step {t} is not on step 0's KV buffers (a re-seeded "
                                "state: the step would not read the kernel's earlier writes)")


def _single_window(kv):
    """``[{seq_len, first_block, base, n}]`` of a single-cache verify batch from ITS compact rows (the pages the
    kernel reads): n = the blocks up to its last token."""
    bs = int(kv.block_size)
    out = []
    for (first, last, base), L in zip(kv.rows, _ints(kv.seq_lens)):
        n = (int(L) - 1) // bs - int(first) + 1
        if n < 1 or int(first) + n - 1 > int(last):
            raise ProbeSeqError(f"probe_seq_vllm_tv: seq_len {L} outside the compact row {first}..{last}")
        out.append({"seq_len": int(L), "first_block": int(first), "base": int(base), "n": n})
    return out


def _mwin_captured(env, step):
    """OLD ``_build_multi`` mwin of a captured step: {cache: [{seq_len, first_block, n}]} from its records."""
    recs = env.cache_records(step.get("extra") or {})
    return {n: [{"seq_len": int(kw["seq_len"]), "first_block": int(kw["first_block"]),
                 "n": int(kw["pages"].shape[0])} for kw in (r.get("kv_window") or [])] for n, r in recs.items()}


def _captured_prefix(cv, step, q):
    return [L - int(q) for L in cv.step_seq_lens(step.get("extra"))]


def _follow_verify(q, multi, env):
    """``follow(prev, step)`` of ``consecutive_run`` for verify steps: the same requests, every one +Q tokens; the
    single cache keeps its first block (verify_run_kv plans the rows from the first step's windows); a per-cache
    layer's window never starts before its earlier start (``follows_caches``'s rule with +Q)."""
    q = int(q)
    if multi:
        def rec(s):
            return env.cache_records(s.get("extra") or {})

        def follow(a, b):
            ra, rb = rec(a), rec(b)
            if not ra or set(ra) != set(rb):
                return False
            for k in ra:
                x, y = ra[k].get("kv_window") or [], rb[k].get("kv_window") or []
                if not x or len(x) != len(y):
                    return False
                if any(int(v["seq_len"]) != int(u["seq_len"]) + q or int(v["first_block"]) < int(u["first_block"])
                       for u, v in zip(x, y)):
                    return False
            return True
        return follow

    def follow(a, b):
        x = (a.get("extra") or {}).get("kv_window") or []
        y = (b.get("extra") or {}).get("kv_window") or []
        if not x or len(x) != len(y):
            return False
        return all(int(v["seq_len"]) == int(u["seq_len"]) + q and int(v["first_block"]) == int(u["first_block"])
                   for u, v in zip(x, y))
    return follow


def _advance_multi(env, kv1, seq_lens, q):
    """A VerifyMultiKV on ``kv1``'s buffers for requests at ``seq_lens`` (P + Q): tables / slots rebuilt from kv1's
    plans (``fresh_verify_multi_kv``'s layout), exactly as fresh_verify_multi_kv builds its first step."""
    tables, slots = {}, {}
    for c in env.caches:
        rows, scratch, n_logical = kv1.plans[c.name]
        tables[c.name], slots[c.name] = env._verify_tables(c, rows, scratch, n_logical, seq_lens, q)
    kv = env._verify_multi(kv1.bufs, tables, slots, seq_lens, q)
    kv.plans, kv.fresh = dict(kv1.plans), True
    return kv


def build_verify(C, PS, steps, n_single, out, meta, q):
    """``out["tv_single" / "tv_cached" / "tv_fresh"]`` of a tv1 task (module doc)."""
    import torch
    MT = PS.MT
    env, S = C.env, C.steps
    cv = PS._cases_vllm_of(C)
    q = int(q)
    multi = bool(getattr(C, "_per_cache", False))
    if multi and any((getattr(c, "geom", None) or {}).get("state") for c in env.caches):
        raise NotImplementedError("probe_seq_vllm_tv: a state (recurrent) cache: its verify columns / num_accepted are "
                                  "not modelled by these sequences (port them first)")
    idx = C.verify_steps()
    vsigs = [x for x in C.sigs() if PS._sig_phase(x[0]) == MT.VERIFY]
    if not vsigs:
        raise ProbeSeqError("probe_seq_vllm_tv: the task declares target_verify but its harness has no verify case")
    for sig, _, _, idxs in vsigs:
        sq = (MT.parse_sig(sig) or {}).get("Q")
        bad = [i for i in idxs if PS._step_q(S[i]) != q or i not in idx]
        if sq != q or bad or not idxs:
            raise ProbeSeqError(f"probe_seq_vllm_tv: verify case {sig}: Q {sq} / captured steps {bad[:4]} not Q={q} "
                                "verify steps of the mk_cases index (meta.mt.verify.q_per_req)")

    def case(args, src, kv, step=None, sig=None, mwin=None):
        c = {"args": args, "src": src}
        if multi:
            c.update(window=None, mwin=mwin if mwin is not None else _mwin_captured(env, step))
        else:
            c["window"] = _single_window(kv)
        if sig is not None:
            c["sig"] = sig
        return c

    # tv_single: the first n_single verify cases' first captured step on its own verify batch
    for sig, _, _, idxs in vsigs[:max(0, n_single)]:
        i = idxs[0]
        kv = C.kv(S[i])
        check_step(env, kv, q, _captured_prefix(cv, S[i], q), f"tv_single {sig} step {i}")
        out["tv_single"].append(case(C.args(S[i], kv), i, kv, S[i], sig))

    # tv_cached: consecutive captured verify steps (+Q per request) on ONE plan seeded from the first step
    fol = _follow_verify(q, multi, env)
    best = []
    for sig, _, _, idxs in PS.cached_order(vsigs, meta):
        run = cv.consecutive_run(S, idxs, None, steps, follow=fol)
        if len(run) >= steps:
            best = run
            break
        best = max(best, run, key=len)
    best = best[:steps]
    if best:
        if multi:
            kvs = env.run_verify_kv([S[i].get("extra") or {} for i in best], q)
        else:
            ex = S[best[0]].get("extra") or {}
            kws = ex["kv_window"]
            kv0 = env.verify_run_kv(kws, q, len(best), int(ex["block_size"]), list(kws[0]["pages"].shape[1:]))
            kvs = [kv0] + [env.advance(kv0, j) for j in range(1, len(best))]
        p0 = _captured_prefix(cv, S[best[0]], q)
        for j, (i, kv) in enumerate(zip(best, kvs)):
            pre = _captured_prefix(cv, S[i], q)
            if pre != [p + j * q for p in p0]:
                raise ProbeSeqError(f"probe_seq_vllm_tv: tv_cached step {j} (captured step {i}): prefixes {pre[:8]} "
                                    f"are not step 0's {p0[:8]} + {j} x Q={q}")
            check_step(env, kv, q, pre, f"tv_cached step {j} (captured step {i})")
            out["tv_cached"].append(case(C.args(S[i], kv), i, kv, S[i]))
        _same_buffers(kvs, "tv_cached")

    # tv_fresh: R requests at offsets d_j, step t (1-based) at prefix d_j + (t-1)Q on ONE fresh state
    if steps < 1:
        return out
    i0, _ = PS.fresh_source(vsigs, meta)
    s = S[i0]
    ex = s.get("extra") or {}
    parg = (ex.get("verify") or {}).get("positions_arg")
    if not isinstance(parg, dict):
        raise ProbeSeqError(f"probe_seq_vllm_tv: captured verify step {i0} has no extra.verify.positions_arg (the "
                            "fresh verify steps write their positions there)")
    lens = cv.step_seq_lens(ex)
    if not lens:
        return out
    W = _true_window(C, ex, q)
    # every request's seeded prefix 0..d_j-1 inside its captured prefix (lens are P + Q: d_j <= P_j), and with a
    # window the fresh rows never slide (fresh_offsets: d_j + steps*Q <= W - 1)
    d = PS.fresh_offsets([int(L) - q + 1 for L in lens], steps, window=W, q=q)
    n_max = max(d) + int(steps) * q
    if multi:
        kv1 = env.fresh_verify_multi_kv(list(d), q, recs=env.cache_records(ex), n_max=n_max)
    else:
        kws = ex.get("kv_window") or []
        kv1 = env.fresh_verify_kv(list(d), q, pages=[kw["pages"] for kw in kws], n_max=n_max,
                                  bs=int(ex["block_size"]), page_shape=list(kws[0]["pages"].shape[1:]))
    g = torch.Generator(device=env.device).manual_seed(FRESH_SEED)
    kvs = []
    for t in range(1, int(steps) + 1):
        lay = PS.fresh_layout(d, t, q)
        if t == 1:
            kv = kv1
        elif multi:
            kv = _advance_multi(env, kv1, lay["seq_lens"], q)
        else:
            kv = env.advance(kv1, t - 1)
        check_step(env, kv, q, lay["prefix"], f"tv_fresh step {t}")
        kvs.append(kv)
        a, kw, _ = C.random_args(s, g, kv=kv)
        a, kw = _put_positions(a, kw, parg, lay["positions"])
        mw = ({c.name: [{"seq_len": L, "first_block": 0, "n": (L - 1) // c.block_size + 1} for L in lay["seq_lens"]]
               for c in env.caches} if multi else None)
        out["tv_fresh"].append(case((a, kw, kv), i0, kv, mwin=mw))
    _same_buffers(kvs, "tv_fresh")
    return out


def build_sequences(cases, h, meta, steps, n_single):
    """probe_seq.build_sequences for every task but a tv1 target_verify one; for that: the decode sequences over the
    decode cases (probe_seq, unchanged) plus ``build_verify``."""
    PS = _ps()
    q = PS.verify_q(meta)
    if q is None:
        return PS.build_sequences(cases, h, meta, steps, n_single)
    C = PS._decoder(cases)
    if C is not None and PS._sgl_env(C):
        return PS.build_sequences(cases, h, meta, steps, n_single)      # SGLang MT: OLD's own verify builder
    if C is None or not declared(meta) or not tv_env(C):
        raise NotImplementedError(
            "probe_seq_vllm_tv: the task declares target_verify, but this harness "
            f"({type(C).__name__ if C is not None else 'no DecoderCases'}) is not the vLLM MT harness with the "
            f"verify generation {TV_GEN} (meta.{TV_META_KEY}: {bool(declared(meta))}; env calls "
            f"{[a for a in ENV_CALLS if not callable(getattr(getattr(C, 'env', None), a, None))]} missing)")
    out = {k: [] for k in tuple(PS.SEQS) + tuple(PS.VERIFY_SEQS)}
    if PS.MT.DECODE not in PS.MT.phases_of(meta):
        # a verify-only task (mt_cases allows it; every hybrid tv1 task is one): no decode sequences to build
        build_verify(C, PS, int(steps), int(n_single), out, meta, q)
        return out
    had = "_tv_decode_only" in C.__dict__
    old = C.__dict__.get("_tv_decode_only")
    C._tv_decode_only = True
    try:
        dec = PS.build_sequences(cases, h, decode_meta(meta, PS.MT), steps, n_single)
    finally:
        if had:
            C._tv_decode_only = old
        else:
            C.__dict__.pop("_tv_decode_only", None)
    vidx = C.verify_steps()
    for k in PS.SEQS:
        out[k] = list(dec.get(k) or [])
        leak = [c.get("src") for c in out[k] if c.get("src") is not None and int(c["src"]) in vidx]
        if leak:
            raise ProbeSeqError(f"probe_seq_vllm_tv: the decode {k} sequence took verify steps {leak[:4]} (the "
                                "harness's decode-only switch did not hold)")
    build_verify(C, PS, int(steps), int(n_single), out, meta, q)
    return out


_BUILT = {}


def probe_sequences_for(cases, env, kind, phase, steps):
    """probe_seq.probe_sequences_for with this module's build_sequences (same caching: every (phase, kind) once per
    repeat; a repeated request starts a new build on fresh caches)."""
    name = kind if phase == "decode" else f"tv_{kind}"
    st = _BUILT.setdefault(id(cases), {"seqs": None, "used": set()})
    if st["seqs"] is None or name in st["used"]:
        h, meta = getattr(env, "h", None), getattr(env, "meta", None)
        st["seqs"] = build_sequences(cases, h, meta, int(getattr(env, "steps", steps)),
                                     int(getattr(env, "n_single", steps)))
        st["used"] = set()
    st["used"].add(name)
    if name not in st["seqs"]:
        raise NotImplementedError(f"probe_seq_vllm_tv: no {name} sequence on this harness (phase {phase})")
    return st["seqs"][name]
