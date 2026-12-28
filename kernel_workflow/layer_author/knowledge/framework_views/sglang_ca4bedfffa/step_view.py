"""Step view reader (``mk.step_view/1``, ``mk_runtime/step.py``) and context reader (``mk.context_view/1``,
``mk_runtime/claims.py``) for an SGLang ``ForwardBatch`` of **SGLang ca4bedfffa** (``0.0.0+gca4bedfffa``; image of
container w3-glm53; source ``$T/../src/sglang_ca4bedfffa/python/sglang/srt``, read-only).

EXAMPLE, NOT A DEPENDENCY (MKCA4; the hand-back gate's reference reader for this version: the context functions of a
ca4 hand-back's ``kernel_src/mk_step_view.py`` must equal these, AST for AST). Step view: the same names as 0.5.23
(``../sglang_v0_5_23/step_view.py``; re-read in ca4: ``forward_mode`` predicates, ``out_cache_loc`` / ``seq_lens`` rows,
``spec_info.spec_input_type`` (speculative/spec_info.py SpecInputType: EAGLE_DRAFT .. PP_SPEC_RELAY, the same members),
``tree_topk`` / ``topk``, ``spec_steps``, ``draft_token_num``, ``num_tokens_per_req``, ``ragged_verify_layout``
(eagle_info.py:17-60, dflash_info.py:47-49)): those functions are byte for byte the 0.5.23 ones. Context view: see the
section below (ca4 has no ``ForwardBatch.req_to_token_pool``). Copy it to ``kernel_src/mk_step_view.py``; at import it
imports nothing (``context_of`` imports ca4's forward_context lazily, fail closed).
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


# ---- context view (``mk.context_view/1``, ``mk_runtime/claims.py``; MKCA4, definition MKCTX1) ---------------------------
# The context of a step (MKCTX1, $P/CTX1_REPORT.md section 1) = the largest post-step ``seq_len`` of its requests (cached
# before + this step's tokens). Read in SGLang ca4bedfffa (srt/ below; MKCA4 re-checked MKCTX1's ca4 facts,
# $P/ctx1/facts/FW_OFFBYONE.md "SGLang ca4"):
# - ``ForwardBatch.seq_lens_cpu`` (model_executor/forward_batch_info.py:597) is a CPU tensor (init_new :1008-1044, the
#   schedule batch's): max() is a CPU op, never a GPU->CPU sync. DECODE: the schedule batch adds the new token before
#   the forward (managers/schedule_batch.py:3810-3811): ctx = max(seq_lens_cpu). TARGET_VERIFY: seq_lens are the
#   prefix, the step writes Q more from start_offset = seq_lens (speculative/eagle_utils.py:356-362): ctx =
#   max(seq_lens_cpu) + Q (Q = out_cache_loc rows / requests; ragged: the largest one request can have, T - R + 1).
# - Bounds. ca4 clamps max_new_tokens to max_req_len - input_len - 1 (managers/scheduler.py:2684-2691): without
#   speculative decoding a decode step reaches at most M - 3 (M = --context-length = context_len). With EAGLE / MTP
#   a verify step runs PAST M (prefix + Q, no draft-count clamp; the overlap scheduler's one wasted verify: up to
#   M + 2Q - 5), and a request's prefix can then exceed M - 1 for any later step of it. The hard bound of every step
#   is the request row width of ``req_to_token`` = context_len + get_req_to_token_extra_context_len()
#   (mem_cache/allocation_sizing.py:96-116: 4 + Q, or max(4 + Q, the double-buffer reserve + page - 1) for page > 1
#   or UNO; kv_cache_configurator.py:1570, :1646): no position at or beyond it is ever written (the row is the
#   request's whole KV index). So: a DECODE batch whose ``spec_algorithm`` POSITIVELY says no speculative decoding
#   (forward_batch_info.py:573; set from the schedule batch :1085 and in decode capture
#   runner/decode_cuda_graph_runner.py:1221) has ``ctx_bound`` = context_len - 1; every other decode batch and every
#   TARGET_VERIFY batch has ``ctx_bound`` = that row width.
# - ca4's ForwardBatch has NO ``req_to_token_pool`` (0.5.23 s26's reader reads it there and would find no width): the
#   pools live on the attention backend of the published ForwardContext, ``forward_context.get_req_to_token_pool()``
#   (model_executor/forward_context.py:81-82), published for every forward (model_runner.py:1981-1987) and for decode
#   graph capture (decode_cuda_graph_runner.py:1391-1403). Not published / unreadable: no bound (a capture then
#   refuses; an eager call still has its own ctx).
# - Under decode CUDA-graph capture seq_lens_cpu is filled with ``seq_len_fill_value``
#   (decode_cuda_graph_runner.py:1282-1283) and python does not run at replay: the claims then use ``ctx_bound``.
# - ``context_len`` is set on the model's hf config at load (configs/model_config.py:1305 ``hf_config.context_len``):
#   the adapter reads it in ``__init__`` from the ``config`` argument (``context_len_of(config)``) and passes it.


def context_len_of(config):
    """The deployment's maximum context from a decoder layer's ``config`` argument (None when absent)."""
    for c in (config, getattr(config, "text_config", None)):
        v = _int(getattr(c, "context_len", None)) if c is not None else None
        if v is not None and v > 0:
            return v
    return None


def _row_width():
    """The request row width of the live ``req_to_token`` (ca4: the published forward context's pool; a CPU shape),
    None when no forward context is published or the pool is unreadable."""
    try:
        from sglang.srt.model_executor.forward_context import get_req_to_token_pool
        shape = getattr(getattr(get_req_to_token_pool(), "req_to_token", None), "shape", None)
        w = int(shape[1]) if shape is not None and len(shape) == 2 else None
    except Exception:       # noqa: BLE001 -- not published (ca4 asserts) / not importable / no shape: no bound
        return None
    return w if w is not None and w > 0 else None


def _no_spec(fb):
    """True only when the batch positively runs WITHOUT speculative decoding (``spec_algorithm.is_none()``)."""
    return _call(getattr(fb, "spec_algorithm", None), "is_none")


def context_of(forward_batch, context_len=None):
    """``mk.context_view/1`` of a DECODE (``ctx`` = max(seq_lens_cpu); ``ctx_bound`` = context_len - 1 without
    speculative decoding, else the req_to_token row width) or TARGET_VERIFY (``ctx`` = max(seq_lens_cpu) + Q,
    ``ctx_bound`` = the row width) ``ForwardBatch``. Another mode: ``problem``."""
    fb = forward_batch
    fm = getattr(fb, "forward_mode", None)
    verify = fm is not None and _call(fm, "is_target_verify")
    if not verify and _no_spec(fb):
        bound = (context_len - 1) if isinstance(context_len, int) and context_len > 0 else None
    else:
        bound = _row_width()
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
