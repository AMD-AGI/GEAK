"""Step view reader (``mk.step_view/1``, ``mk_runtime/step.py``) for an SGLang ``ForwardBatch``.

EXAMPLE, NOT A DEPENDENCY. Written for: SGLang v0.5.23 (images lmsysorg/sglang-rocm:v0.5.23-rocm720-mi30x-20261115
and -20261126; source commits 5d9c956f8e / ca4bedfffa). Fields read (all metadata, no host sync): ``forward_mode``
(``is_decode()`` / ``is_target_verify()`` / ``name``), ``out_cache_loc`` rows (T), ``seq_lens`` rows (R, never its
values), ``spec_info`` (``spec_input_type``, ``tree_topk`` / ``topk``, ``spec_steps``, ``draft_token_num``,
``num_tokens_per_req``, ``ragged_verify_layout``). Another SGLang version: re-read those names in the installed
source (``python/sglang/srt/model_executor/forward_batch_info.py``, ``python/sglang/srt/speculative/*_info.py``,
``spec_info.py``), adapt this file, then run its checks (``references/step_view.md``). Copy it to
``kernel_src/mk_step_view.py``; it imports nothing.
"""

# SpecInputType names of verify inputs that are a chain at topk 1 (EagleVerifyInput, FrozenKVMTPVerifyInput (an
# EagleVerifyInput), DFlashVerifyInput (DFlash / DSpark, linear)); NGRAM_VERIFY (token tree) and UNO_VERIFY are not.
CHAIN_SPEC_TYPES = ("EAGLE_VERIFY", "FROZEN_KV_MTP_VERIFY", "DFLASH_VERIFY")
# Every verify input type (SpecInput.is_verify_input()); a DECODE batch whose spec_info is anything else is a draft
# step (EAGLE_DRAFT / FROZEN_KV_MTP_DRAFT / DFLASH_DRAFT / UNO_DRAFT / UNO_STATE / PP_SPEC_RELAY / untyped): the draft
# workers / draft CUDA-graph runners run their draft forwards as DECODE with one.
VERIFY_SPEC_TYPES = CHAIN_SPEC_TYPES + ("NGRAM_VERIFY", "UNO_VERIFY")
CHAIN_TOPK = 1
SOURCE = "sglang"


def _rows(t):
    if t is None:
        return None
    shape = getattr(t, "shape", None)
    if shape is not None:
        try:
            return int(shape[0]) if len(shape) else 1
        except (TypeError, IndexError):
            return None
    try:
        return len(t)
    except TypeError:
        return None


def _int(v, default=None):
    if v is None or isinstance(v, bool):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _call(obj, name):
    fn = getattr(obj, name, None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:       # noqa: BLE001 -- a mode object without that predicate is "not that mode"
        return False


def _mode_name(fm):
    n = getattr(fm, "name", None)
    return str(n if n is not None else fm).split(".")[-1].lower() or "unknown"


def _spec_type(si):
    t = getattr(si, "spec_input_type", None)
    if t is None:
        return None
    n = getattr(t, "name", None)
    return str(n if n is not None else t).split(".")[-1].upper()


def _chain_problem(si, Q):
    """``(topk, problem)``: problem None only when the verify ``spec_info`` is POSITIVELY a chain: a known chain type
    (or untyped), ``tree_topk`` (else ``topk``) present and 1, and an EAGLE ``spec_steps`` + 1 == Q. ``custom_mask``
    values are never read (host sync)."""
    st = _spec_type(si)
    if st is not None and st not in CHAIN_SPEC_TYPES:
        return None, f"not a chain verify (spec_input_type {st}: only {' / '.join(CHAIN_SPEC_TYPES)} at topk 1)"
    tk = getattr(si, "tree_topk", None)
    if tk is None:
        tk = getattr(si, "topk", None)
    topk = _int(tk)
    if topk is None:
        return None, "not a chain verify (spec_info has no tree_topk / topk: branching unknown)"
    if topk != CHAIN_TOPK:
        what = (f"spec_info topk {topk} > {CHAIN_TOPK}" if topk > CHAIN_TOPK
                else f"spec_info tree_topk {topk}: irregular tree")
        return topk, f"tree verify ({what})"
    steps = _int(getattr(si, "spec_steps", None))
    if steps is not None and Q is not None and Q > 0 and steps + 1 != Q:
        return topk, f"not a chain verify (spec_steps {steps} + 1 != {Q} tokens per request)"
    return topk, None


def _view(mode, T, R, Q, problem=None, topk=CHAIN_TOPK, ragged=False, draft=None):
    return {"mode": mode, "T": T, "R": R, "Q": Q, "problem": problem, "draft": draft, "topk": topk,
            "ragged": bool(ragged), "source": SOURCE}


def view_of(forward_batch):
    """``mk.step_view/1`` of an SGLang ``ForwardBatch``."""
    fb = forward_batch
    fm = getattr(fb, "forward_mode", None)
    T = _rows(getattr(fb, "out_cache_loc", None))
    R = _rows(getattr(fb, "seq_lens", None))
    if fm is None:
        return _view("unknown", T, R, None, "no forward_mode")
    if _call(fm, "is_decode"):
        si = getattr(fb, "spec_info", None)
        if si is not None and _spec_type(si) not in VERIFY_SPEC_TYPES:
            why = (f"draft decode step (spec_info {_spec_type(si) or type(si).__name__} is not a verify input: a draft "
                   "model forward)")
            return _view("decode", T, R, 1, why, draft=why)
        if T is None or R is None:
            return _view("decode", T, R, 1, "decode batch without out_cache_loc / seq_lens")
        return _view("decode", T, R, 1)
    if not _call(fm, "is_target_verify"):
        return _view(_mode_name(fm), T, R, None)
    si = getattr(fb, "spec_info", None)
    if si is None:
        return _view("target_verify", T, R, None, "target_verify batch without spec_info")
    dtn = _int(getattr(si, "draft_token_num", None))
    ntp = _int(getattr(si, "num_tokens_per_req", None), -1)
    Q = ntp if ntp is not None and ntp > 0 else dtn
    topk, not_chain = _chain_problem(si, Q)
    ragged = getattr(si, "ragged_verify_layout", None) is not None
    if Q is None or Q < 1:
        return _view("target_verify", T, R, Q, "target_verify spec_info has no tokens per request", topk, ragged)
    if dtn is not None and ntp is not None and ntp > 0 and ntp != dtn:
        return _view("target_verify", T, R, Q, f"spec_info num_tokens_per_req {ntp} != draft_token_num {dtn}", topk,
                     ragged)
    if not_chain:
        return _view("target_verify", T, R, Q, not_chain, topk, ragged)
    if ragged:
        return _view("target_verify", T, R, Q, "ragged verify (spec_info.ragged_verify_layout: per-request Q)", topk,
                     ragged)
    if T is None or R is None:
        return _view("target_verify", T, R, Q, "target_verify batch without out_cache_loc / seq_lens", topk, ragged)
    return _view("target_verify", T, R, Q, None, topk, ragged)


# ---- context view (``mk.context_view/1``, ``mk_runtime/claims.py``; MKHAND1, definition MKCTX1) ------------------------
# The context of a step (MKCTX1) = the largest post-step ``seq_len`` of its requests (cached before + this step's tokens).
# Checked on SGLang 0.5.23.dev20261126+g512127045d and ca4bedfffa (mkctx1, $P/ctx1/facts/FW_OFFBYONE.md):
# ``ForwardBatch.seq_lens_cpu`` is a CPU tensor (forward_batch_info.py:551, set from the schedule batch :989-1043; under
# the spec-v2 overlap scheduler by ``resolve_seq_lens_cpu`` outside the forward): its max is a CPU op, never a GPU->CPU
# sync. DECODE: seq_lens include the new token (schedule_batch.py:3330-3331): ctx = max(seq_lens_cpu). TARGET_VERIFY:
# seq_lens are the prefix, the step writes Q more (eagle_utils.py:524-546): ctx = max(seq_lens_cpu) + Q (Q =
# out_cache_loc rows / requests; a ragged layout: the largest one request can have, T - R + 1). Bound: a server
# started with ``--context-length M`` and no speculative decoding never builds a decode step above M - 1 (s26; M - 3
# on ca4; the last token is sampled, never forwarded): ``ctx_bound`` = context_len - 1 for a decode batch, so
# ``--context-length N + 1`` serves a kernel whose max_context is N. With EAGLE / MTP a verify step runs PAST M (prefix + Q, no
# draft-count clamp; the overlap scheduler's one wasted verify: up to M + 2Q - 3 on s26, M + 2Q - 5 on ca4) -- the hard
# bound there is the request row width of ``req_to_token`` (context_len + the spec headroom, allocation_sizing.py
# :150-165): no position at or beyond it is ever written (allocation.py:866-877). So a verify batch's ``ctx_bound`` =
# that width (a CPU shape; None when the pool is not reachable: a capture then refuses). Under decode CUDA-graph
# capture seq_lens_cpu is a buffer filled with ``seq_len_fill_value`` (decode_cuda_graph_runner.py:1375-1382), and the
# python forward does not run at replay: the claims then use ``ctx_bound``. ``context_len`` is set on the model's hf
# config at load (configs/model_config.py:1553 ``hf_config.context_len``): the adapter reads it in ``__init__`` from
# the ``config`` argument (``context_len_of(config)``) and passes it.


def context_len_of(config):
    """The deployment's maximum context from a decoder layer's ``config`` argument (None when absent)."""
    for c in (config, getattr(config, "text_config", None)):
        v = _int(getattr(c, "context_len", None)) if c is not None else None
        if v is not None and v > 0:
            return v
    return None


def _row_width(fb):
    """The request row width of ``req_to_token`` (a CPU shape; None when not reachable)."""
    t = getattr(getattr(fb, "req_to_token_pool", None), "req_to_token", None)
    shape = getattr(t, "shape", None)
    try:
        w = int(shape[1]) if shape is not None and len(shape) == 2 else None
    except (TypeError, IndexError, ValueError):
        return None
    return w if w is not None and w > 0 else None


def context_of(forward_batch, context_len=None):
    """``mk.context_view/1`` of a DECODE (``ctx`` = max(seq_lens_cpu), ``ctx_bound`` = context_len - 1) or TARGET_VERIFY
    (``ctx`` = max(seq_lens_cpu) + Q, ``ctx_bound`` = the req_to_token row width) ``ForwardBatch``. Another mode:
    ``problem``."""
    fb = forward_batch
    fm = getattr(fb, "forward_mode", None)
    verify = fm is not None and _call(fm, "is_target_verify")
    bound = _row_width(fb) if verify else ((context_len - 1) if isinstance(context_len, int) and context_len > 0
                                           else None)
    if fm is None or not (_call(fm, "is_decode") or verify):
        return {"ctx": None, "ctx_bound": bound, "problem": "not a decode / target_verify batch", "source": SOURCE}
    sl = getattr(fb, "seq_lens_cpu", None)
    dev = str(getattr(sl, "device", "cpu"))
    if sl is None or not dev.startswith("cpu"):
        return {"ctx": None, "ctx_bound": bound, "problem": "no CPU seq_lens (seq_lens_cpu)", "source": SOURCE}
    try:
        n = int(sl.shape[0])
        m = int(sl.max()) if n else None
    except Exception as e:  # noqa: BLE001
        return {"ctx": None, "ctx_bound": bound, "problem": f"seq_lens_cpu unreadable ({type(e).__name__})",
                "source": SOURCE}
    if m is None or m < 1:
        return {"ctx": None, "ctx_bound": bound, "problem": f"seq_lens_cpu max {m}", "source": SOURCE}
    if not verify:
        return {"ctx": m, "ctx_bound": bound, "problem": None, "source": SOURCE}
    T = _rows(getattr(fb, "out_cache_loc", None))
    if T is None or T < n:
        return {"ctx": None, "ctx_bound": bound, "problem": f"verify tokens {T} for {n} requests", "source": SOURCE}
    ragged = bool(getattr(getattr(fb, "spec_info", None), "ragged_verify_layout", None))
    q = T // n if (T % n == 0 and not ragged) else T - n + 1
    return {"ctx": m + q, "ctx_bound": bound, "problem": None, "source": SOURCE}
