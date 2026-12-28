"""Drafter step view reader (``mk.step_view/1`` with the draft modes, ``mk_runtime/step_draft.py``) for the SGLang
``ForwardBatch`` of a NextN / MTP DRAFT model forward. EXAMPLE, NOT A DEPENDENCY. WRITTEN FOR: SGLang ca4bedfffa
(ca4bedfffae1fb248bbb55aaf9177c37f95d7d19; container w3-glm53), EAGLE / NEXTN chain drafts (speculative_eagle_topk 1).

Fields read (all metadata: python attributes and tensor shapes / dtypes, no values, no host sync -- graph capture
safe): ``forward_mode`` (``is_draft_extend_v2()`` / ``is_decode()`` / ``name``), ``batch_size`` (R), ``input_ids``
rows (T), ``spec_info`` (``spec_input_type``, ``num_tokens_per_req``, ``dsa_topk_indices``,
``dsa_seed_topk_capture``), ``reuse_dsa_topk_indices``, ``sampling_info.is_all_greedy``. Source of each name in ca4
(``python/sglang/srt/``): model_executor/forward_batch_info.py (ForwardMode.DRAFT_EXTEND_V2, is_draft_extend_v2),
speculative/eagle_info.py (EagleDraftInput / EagleDraftExtendInput), speculative/eagle_worker_v2.py:1135-1233 (the draft
extend after a verify: R x speculative_num_draft_tokens rows, mode DRAFT_EXTEND_V2) and :803-821 (the draft decode
loop: DECODE with a draft spec_info, ``mtp_iteration`` sets ``reuse_dsa_topk_indices``),
layers/attention/index_topk_share.py (the seed names), sampling/sampling_batch_info.py (``is_all_greedy``).
The draft extend after a PREFILL runs as the prefill batch's mode (EXTEND, num_tokens_per_req 1): not a draft_extend
view (refused). Another SGLang version: re-read these names in the installed source, adapt this file, rerun its tests.
Copy it to ``kernel_src/mk_draft_view.py``; it imports nothing.
"""
# SpecInputType names of verify inputs (SpecInput.is_verify_input()): a DECODE batch carrying one is a target step
VERIFY_SPEC_TYPES = ("EAGLE_VERIFY", "FROZEN_KV_MTP_VERIFY", "DFLASH_VERIFY", "NGRAM_VERIFY", "UNO_VERIFY")
SOURCE = "sglang-draft"


def _rows(t):
    shape = getattr(t, "shape", None) if t is not None else None
    try:
        return int(shape[0]) if shape is not None and len(shape) else None
    except (TypeError, IndexError, ValueError):
        return None


def _int(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _call(obj, name):
    fn = getattr(obj, name, None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:       # noqa: BLE001 -- a mode object without that predicate is "not that mode"
        return False


def _spec_type(si):
    t = getattr(si, "spec_input_type", None)
    if t is None:
        return None
    n = getattr(t, "name", None)
    return str(n if n is not None else t).split(".")[-1].upper()


def _mode_name(fm):
    n = getattr(fm, "name", None)
    return str(n if n is not None else fm).split(".")[-1].lower() or "unknown"


def _view(mode, T, R, Q, problem=None, topk=1, drafter=None):
    return {"mode": mode, "T": T, "R": R, "Q": Q, "problem": problem, "draft": None, "topk": topk, "ragged": False,
            "source": SOURCE, "drafter": drafter}


def view_of(forward_batch, topk):
    """``mk.step_view/1`` of a draft-model ``ForwardBatch``; ``topk`` = the server's speculative_eagle_topk (a static
    server arg: a tree draft, topk > 1, is refused by ``mk_runtime.step_draft.admit``)."""
    fb = forward_batch
    fm = getattr(fb, "forward_mode", None)
    T, R = _rows(getattr(fb, "input_ids", None)), _int(getattr(fb, "batch_size", None))
    tk = _int(topk)
    if fm is None:
        return _view("unknown", T, R, None, "no forward_mode", tk)
    si = getattr(fb, "spec_info", None)
    if _call(fm, "is_draft_extend_v2"):
        if si is None:
            return _view("draft_extend", T, R, None, "draft extend without spec_info", tk)
        Q = T // R if T is not None and R and T % R == 0 else None
        ntp = _int(getattr(si, "num_tokens_per_req", None))
        if ntp is not None and ntp > 0 and Q is not None and ntp != Q:
            return _view("draft_extend", T, R, Q, f"spec_info num_tokens_per_req {ntp} != T {T} / R {R}", tk)
        return _view("draft_extend", T, R, Q, None, tk,
                     drafter=f"DRAFT_EXTEND_V2 ({type(si).__name__}): the draft extend after a verify")
    if _call(fm, "is_decode"):
        st = _spec_type(si) if si is not None else None
        if si is None or st in VERIFY_SPEC_TYPES:
            return _view("decode", T, R, 1, None, tk)       # a target decode (no drafter evidence): refused by admit
        return _view("draft_decode", T, R, 1, None, tk,
                     drafter=f"DECODE with draft spec_info {st or type(si).__name__}: a chain draft step")
    return _view(_mode_name(fm), T, R, None, None, tk)


def _meta(t):
    shape = getattr(t, "shape", None) if t is not None else None
    if shape is None:
        return None
    try:
        return {"dtype": str(getattr(t, "dtype", None)), "dim": len(shape), "rows": int(shape[0]) if len(shape) else 0,
                "width": int(shape[-1]) if len(shape) else None}
    except (TypeError, ValueError):
        return None


def call_of(forward_batch, rejection_sampling, attention_backend):
    """The static per-call properties ``mk_runtime.step_draft.draft_route`` / ``DraftGate`` read: the reuse flag, the
    reused seed (``spec_info.dsa_topk_indices`` when reused), the extend's seed capture buffer
    (``spec_info.dsa_seed_topk_capture``), the server's rejection sampling setting, the batch's ``is_all_greedy`` and
    the draft attention backend name. Unknown values stay None (refused)."""
    fb = forward_batch
    si = getattr(fb, "spec_info", None)
    reuse = getattr(fb, "reuse_dsa_topk_indices", None)
    reuse = reuse if isinstance(reuse, bool) else None
    info = getattr(fb, "sampling_info", None)
    greedy = getattr(info, "is_all_greedy", None) if info is not None else None
    return {"reuse": reuse,
            "seed": _meta(getattr(si, "dsa_topk_indices", None)) if reuse and si is not None else None,
            "seed_out": _meta(getattr(si, "dsa_seed_topk_capture", None)) if si is not None else None,
            "rejection_sampling": rejection_sampling if isinstance(rejection_sampling, bool) else None,
            "all_greedy": greedy if isinstance(greedy, bool) else None,
            "attention_backend": attention_backend}
