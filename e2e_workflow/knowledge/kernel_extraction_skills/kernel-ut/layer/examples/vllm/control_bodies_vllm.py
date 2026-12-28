#!/usr/bin/env python3
"""EXAMPLE, NOT A DEPENDENCY (MKSLIM4-A): the vLLM control bodies of ``layer/tools/plan_controls.py``.

WRITTEN FOR vLLM 0.32.1rc1.dev602+g5d35ce393 (commit 5d35ce393; rows T13, T16, T19, T26) and vLLM
0.34.1rc1.dev173+g5aea30579 (commit 5aea30579; rows T11, T03); the bodies are OLD ``freeze_layer._CONTROL_BODIES``
(skip_all_reduce, kv_scale) and ``control_bodies_ext.py`` (VLLM_*) at 044c6464, moved verbatim out of the tool: the
rendered ``controls/<name>/mk_adapter.py`` of every vLLM task is byte for byte the one the tool wrote before.

What it encodes about vLLM (framework internals; adapt a copy for another build, see
``references/layer-framework.md`` §7 "Control bodies"):

* ``vllm.distributed.parallel_state.get_tp_group().all_reduce`` (the TP all-reduce a skip_all_reduce control
  replaces), ``vllm._aiter_ops.rocm_aiter_ops.get_aiter_allreduce().use_1stage_fused_ar_rms`` and any
  ``flashinfer_trtllm_fused_allreduce_norm`` module global (the fused AR + RMSNorm gates the control turns off),
  ``vllm.forward_context`` (``get_forward_context().attn_metadata``: whether the forward was a real step);
* the attention layer's ``_v_scale`` buffer / ``_v_scale_float`` (kv_scale) and ``impl.forward_mqa`` /
  ``impl.forward_mha`` + ``kv_cache`` + ``vllm.platforms.current_platform.fp8_dtype()`` (kv_read_scale);
* the cache record's ``spec.cache_dtype_str`` values of the platform fp8 format (``CACHE_DTYPES_FP8``).

Contract with the tool (``plan_controls.framework_controls``): module attributes ``WRITTEN_FOR``,
``V_SCALE_SUFFIXES``, ``CONTROL_BODIES`` (every task of this framework), ``PLAN_BODIES`` (merged by the
framework's plan step, here ``vllm_control_plan``), ``CACHE_DTYPES_FP8``, ``LATENT_EVIDENCE``. Pure data: importing
this file imports no framework (the bodies are source text run inside the task's control).
"""

WRITTEN_FOR = {"vllm": "0.32.1rc1.dev602+g5d35ce393, 0.34.1rc1.dev173+g5aea30579 (bodies: OLD 044c6464)"}

V_SCALE_SUFFIXES = ("._v_scale",)


# from: kernel-ut layer/tools/plan_controls.py:_CONTROL_BODIES[skip_all_reduce] @d677b07b (OLD freeze_layer.py:1164 @044c6464)
SKIP_ALL_REDUCE = '''    from vllm.distributed import parallel_state as ps
    g = ps.get_tp_group()
    had = "all_reduce" in g.__dict__
    orig = g.__dict__.get("all_reduce")
    g.all_reduce = lambda x, *a, **k: x
    try:
        yield
    finally:
        if had:
            g.all_reduce = orig
        else:
            del g.all_reduce
'''


# from: kernel-ut layer/tools/plan_controls.py:_CONTROL_BODIES[kv_scale] @d677b07b (OLD freeze_layer.py:1164 @044c6464)
KV_SCALE = '''    attn = _get(layer, PATH)
    t = attn._v_scale.data
    saved, saved_f = t.clone(), getattr(attn, "_v_scale_float", None)
    t.mul_(FACTOR)
    if saved_f is not None:
        attn._v_scale_float = saved_f * FACTOR
    try:
        yield
    finally:
        t.copy_(saved)
        if saved_f is not None:
            attn._v_scale_float = saved_f
'''


# from: kernel-ut layer/tools/plan_controls.py:CACHE_DTYPES_FP8 @d677b07b (OLD control_bodies_ext.py @044c6464)
CACHE_DTYPES_FP8 = ("fp8", "fp8_e4m3")      # vLLM cache_dtype_str of the platform fp8 format (not fp8_ds_mla / e5m2)


# from: kernel-ut layer/tools/plan_controls.py:VLLM_SKIP_ALL_REDUCE @d677b07b (OLD control_bodies_ext.py @044c6464)
VLLM_SKIP_ALL_REDUCE = '''    import sys as _sys
    from vllm.distributed import parallel_state as ps
    g = ps.get_tp_group()
    calls = [0]

    def _identity(x, *a, **k):
        calls[0] += 1
        return x
    undo = [(g, "all_reduce", "all_reduce" in vars(g), vars(g).get("all_reduce"))]
    g.all_reduce = _identity
    # the fused all-reduce + RMSNorm gates off: the fused helpers take their fallback through the patched all_reduce
    try:
        from vllm._aiter_ops import rocm_aiter_ops as _ops
        ar = _ops.get_aiter_allreduce() if hasattr(_ops, "get_aiter_allreduce") else None
    except Exception:  # noqa: BLE001  (no AITER / not ROCm: no such gate)
        ar = None
    if ar is not None and hasattr(ar, "use_1stage_fused_ar_rms"):
        undo.append((ar, "use_1stage_fused_ar_rms", "use_1stage_fused_ar_rms" in vars(ar),
                     vars(ar).get("use_1stage_fused_ar_rms")))
        ar.use_1stage_fused_ar_rms = lambda *a, **k: False
    for _n, _m in list(_sys.modules.items()):
        _d = getattr(_m, "__dict__", None) if (_n == "vllm" or _n.startswith("vllm.")) else None
        if isinstance(_d, dict) and _d.get("flashinfer_trtllm_fused_allreduce_norm") is not None:
            undo.append((_m, "flashinfer_trtllm_fused_allreduce_norm", True, _d["flashinfer_trtllm_fused_allreduce_norm"]))
            _m.flashinfer_trtllm_fused_allreduce_norm = None

    def _has_metadata():
        try:
            from vllm.forward_context import get_forward_context, is_forward_context_available
        except ImportError:
            return False
        return is_forward_context_available() and get_forward_context().attn_metadata is not None
    try:
        yield
        if not calls[0] and _has_metadata():
            raise RuntimeError("skip_all_reduce: no all-reduce reached the patched TP group during the forward "
                               "(fused / deferred all-reduce path not covered): the control's bug never ran")
    finally:
        for obj, name, had, orig in reversed(undo):
            if had:
                setattr(obj, name, orig)
            else:
                delattr(obj, name)
'''


# from: kernel-ut layer/tools/plan_controls.py:VLLM_KV_READ_SCALE @d677b07b (OLD control_bodies_ext.py @044c6464)
VLLM_KV_READ_SCALE = '''    attn = _get(layer, PATH)
    impl = attn.impl

    def _cache():
        kv = getattr(attn, "kv_cache", None)
        if isinstance(kv, (list, tuple)):
            kv = kv[0] if kv else None
        return kv if torch.is_tensor(kv) and kv.numel() else None

    def _scaled(a):
        if a.is_floating_point():
            f8 = a.dtype
        else:
            from vllm.platforms import current_platform
            f8 = current_platform.fp8_dtype()
        m = torch.finfo(f8).max
        return (a.view(f8).float() * FACTOR).clamp(-m, m).to(f8).view(a.dtype)

    def _wrap(fn):
        def run(*args, **kwargs):
            kv = _cache()
            if kv is not None:
                nb = kv.numel() * kv.element_size()

                def sub(a):
                    if torch.is_tensor(a) and a.element_size() == 1 and a.numel() * a.element_size() == nb \\
                            and a.data_ptr() == kv.data_ptr():
                        return _scaled(a)
                    return a
                args = tuple(sub(a) for a in args)
                kwargs = {k: sub(v) for k, v in kwargs.items()}
            return fn(*args, **kwargs)
        return run
    saved = []
    for name in ("forward_mqa", "forward_mha"):
        fn = getattr(impl, name, None)
        if callable(fn):
            saved.append((name, name in vars(impl), vars(impl).get(name)))
            setattr(impl, name, _wrap(fn))
    try:
        yield
    finally:
        for name, had, orig in reversed(saved):
            if had:
                setattr(impl, name, orig)
            else:
                delattr(impl, name)
'''


# from: kernel-ut layer/tools/plan_controls.py:LATENT_EVIDENCE @d677b07b (OLD control_bodies_ext.py @044c6464)
LATENT_EVIDENCE = ("vLLM MLA latent cache (V is a view of the K latent, fp8): the backend dequantizes it with _k_scale "
                   "(rocm_aiter_mla_sparse forward_mqa kv_scale=layer._k_scale), _v_scale is never read; replaced by "
                   "the read-scale control (control_bodies_ext.VLLM_KV_READ_SCALE)")


# the bodies every vLLM task renders with (over the tool's neutral bodies)
CONTROL_BODIES = {"skip_all_reduce": SKIP_ALL_REDUCE, "kv_scale": KV_SCALE}

# merged by vllm_control_plan (== OLD control_bodies_ext.VLLM_CONTROL_BODIES)
PLAN_BODIES = {"skip_all_reduce": VLLM_SKIP_ALL_REDUCE, "kv_read_scale": VLLM_KV_READ_SCALE}
