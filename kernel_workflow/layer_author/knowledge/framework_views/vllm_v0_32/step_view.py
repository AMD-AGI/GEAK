"""Step view reader (``mk.step_view/1``, ``mk_runtime/step.py``) for a vLLM attention metadata entry.

EXAMPLE, NOT A DEPENDENCY. Written for: vLLM 0.32.1rc1 (image vllm/vllm-openai-rocm:v0.32.1rc1-0c030ba9; checked on
the V1 backends' metadata classes, e.g. DeepseekSparseSWAMetadata, the ROCm attention metadata). Fields read (python
ints only): ``num_decodes``, ``num_decode_tokens``, ``num_prefills``, ``num_prefill_tokens``, ``max_query_len`` /
``max_decode_query_len``. vLLM classifies verify rows as decode rows when query_len <= 1 + num_speculative_tokens,
so Q = num_decode_tokens / num_decodes. The adapter passes ``forward_context.attn_metadata`` (an entry, or the dict of
entries keyed by layer name: the first entry with decode counts is read). Another vLLM version: re-read those names
in the installed ``vllm/v1/attention/backends/`` (``*Metadata`` dataclasses, ``split_decodes_and_prefills``), adapt
this file, then run its checks (``references/step_view.md``). Copy it to ``kernel_src/mk_step_view.py``.
"""

SOURCE = "vllm"


def _int(v, default=None):
    if v is None or isinstance(v, bool):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _entry(md):
    if isinstance(md, dict):
        for v in md.values():
            if hasattr(v, "num_decode_tokens") or hasattr(v, "num_decodes"):
                return v
        return None
    return md


def _view(mode, T, R, Q, problem=None, ragged=False):
    return {"mode": mode, "T": T, "R": R, "Q": Q, "problem": problem, "draft": None, "topk": 1,
            "ragged": bool(ragged), "source": SOURCE}


def view_of(attn_metadata):
    """``mk.step_view/1`` of a vLLM attention metadata entry (or a dict of them)."""
    md = _entry(attn_metadata)
    if md is None:
        return _view("unknown", None, None, None, "no attention metadata with decode counts")
    np_, npt = _int(getattr(md, "num_prefills", 0), 0), _int(getattr(md, "num_prefill_tokens", 0), 0)
    R, T = _int(getattr(md, "num_decodes", None)), _int(getattr(md, "num_decode_tokens", None))
    if np_ or npt:
        return _view("prefill", T, R, None)
    if R is None or T is None:
        return _view("unknown", T, R, None, "attention metadata without num_decodes / num_decode_tokens")
    if R < 1 or T < 1:
        return _view("idle", T, R, None)
    mq = _int(getattr(md, "max_query_len", None))
    if mq is None:
        mq = _int(getattr(md, "max_decode_query_len", None))
    if T % R:
        return _view("target_verify", T, R, None, f"ragged verify ({T} decode tokens over {R} requests)", True)
    Q = T // R
    mode = "decode" if Q == 1 else "target_verify"
    if mq is not None and mq != Q:
        return _view(mode, T, R, Q, f"ragged verify (max query len {mq} != {T} / {R})", True)
    return _view(mode, T, R, Q)


# ---- context view (``mk.context_view/1``, ``mk_runtime/claims.py``; MKHAND1, definition MKCTX1) ------------------------
# The context of a step (MKCTX1) = the largest post-step ``seq_len`` of its requests: tokens in the KV once this step's
# tokens are written (cached before + 1 decode / + Q verify). Checked on vLLM 0.32.1rc1.dev602 and 0.34.1rc1.dev173
# (mkctx1, $P/ctx1/facts/FW_OFFBYONE.md): every attention metadata entry the runner builds carries ``max_seq_len`` = the
# max over requests of num_computed + num_scheduled, i.e. exactly that (a python int computed from a CPU tensor:
# gpu_model_runner.py:2041-2050, :2290 / model_runner.py:1553-1561 -- no GPU->CPU sync; an upper bound under async spec
# decode), for any batch (uniform or mixed Q). Under FULL cudagraph capture ``max_seq_len`` is ``max_model_len``
# (default.py:194-199 / :245-249). The scheduler caps every running request at max_model_len - num_computed - 1
# (scheduler.py:839-846 / :848-855): a TARGET decode / verify step reaches at most M - 1 (the last token is sampled,
# never forwarded), so the deployment bound of a target layer is ``max_model_len - 1`` and ``--max-model-len N + 1``
# serves a kernel whose max_context is N. A DRAFT step reaches M (clamped; 0.32's V1 parallel drafting -- PARD /
# DFlash -- even M - 1 + N unclamped): a drafter adapter needs its own reader (bound M), not this one.
# A GDN / mamba entry has no max_seq_len (gdn_attn.py:89-131): the first entry of the dict that has one is read.
# ``max_model_len`` is not reachable at forward time (get_current_vllm_config() works only during construction,
# 0.32 config/vllm.py:3621, 0.34 :3992): the adapter reads it in ``__init__`` (``max_model_len_of(
# get_current_vllm_config())``, kept as ``self._mk_deploy_max``) and passes it.


def _ctx_entry(md):
    if isinstance(md, dict):
        for v in md.values():
            if isinstance(_int(getattr(v, "max_seq_len", None)), int):
                return v
        return None
    return md


def max_model_len_of(vllm_config):
    """The deployment's maximum model length from a ``VllmConfig`` (the adapter passes
    ``vllm.config.get_current_vllm_config()`` from its ``__init__``: the config is reachable only during construction,
    config/vllm.py:3621); None when unknown (the claims then refuse every capture: fail closed). Imports nothing."""
    return _int(getattr(getattr(vllm_config, "model_config", None), "max_model_len", None))


def context_of(attn_metadata, max_model_len=None):
    """``mk.context_view/1``: ``ctx`` = ``max_seq_len`` (the largest post-step seq_len of the step, any batch);
    ``ctx_bound`` = ``max_model_len - 1`` (no target decode / verify step of the deployment exceeds it)."""
    md = _ctx_entry(attn_metadata)
    bound = (max_model_len - 1) if isinstance(max_model_len, int) and max_model_len > 0 else None
    if md is None:
        return {"ctx": None, "ctx_bound": bound, "problem": "no attention metadata entry with max_seq_len",
                "source": SOURCE}
    ms = _int(getattr(md, "max_seq_len", None))
    if ms is None or ms < 1:
        return {"ctx": None, "ctx_bound": bound, "problem": f"max_seq_len {ms} unusable", "source": SOURCE}
    return {"ctx": ms, "ctx_bound": bound, "problem": None, "source": SOURCE}
