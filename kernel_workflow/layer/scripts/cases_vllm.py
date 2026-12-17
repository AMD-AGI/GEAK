"""Helpers for a vLLM decoder-layer ``cases.py`` (vendored into the task dir and pinned).

Everything here is the generic half of a layer task: rebuild the vLLM runtime of one TP worker,
build ONE layer and restore its captured tensors, rebuild the attention metadata of a decode
step with the backend's own builder on a compact KV cache, and run the layer inside the forward
context. The model-specific half (layer class, prefix, the call signature, which steps make the
cases) stays in ``cases.py``. A ``cases.py`` does not have to use this module; when it does, the
unittest still judges it exactly as before (smoke + ``verify_freeze``).

    import importlib.util, os
    _d = os.path.dirname(os.path.abspath(__file__))
    def _load(n):
        s = importlib.util.spec_from_file_location(n, os.path.join(_d, n + ".py"))
        m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
    cv = _load("cases_vllm")

    def setup(h, meta, rank, world):
        global env
        from vllm.model_executor.models.mimo_v2 import MiMoV2FlashDecoderLayer
        env = cv.LayerEnv.build(_d, meta, rank, world, MiMoV2FlashDecoderLayer,
                                prefix="model.layers.1", engine=dict(SERVE_FLAGS))

    def call(args):
        positions, hidden, residual, kv = args
        return env.forward(kv, positions, hidden, residual)

``kv`` is a ``DecodeKV`` (cache + metadata prepared outside any graph capture, so ``forward``
only launches GPU work and is capturable).

``DecoderCases`` goes one step further: every hook of a decode-layer task, built from the capture
alone (the layer's recorded args / kwargs, its KV windows and attention metadata). It is what
``freeze_layer.py generate`` writes ``cases.py`` around; a layer it does not fit gets a hand-written
``cases.py`` instead.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import json
import os
import sys


def _load(task_dir, name):
    spec = importlib.util.spec_from_file_location(f"_cv_{name}", os.path.join(task_dir, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The vLLM runtime head, attention metadata / builders and forward context are vLLM-interface code: they live in the
# vLLM shim fw_vllm.py (fw_port B phase 2), loaded lazily by path from this file's dir (a task vendors it,
# frameworks.SHIM_FILES); the names below stay as delegations.
_SHIMS = {}


def _fw():
    """``fw_vllm.py`` next to this file, by path, once (``ut_contract.load_sibling``)."""
    if "fw_vllm" not in _SHIMS:
        path = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ut_contract.py"))
        uc = sys.modules.get("ut_contract@" + path)   # one instance per file and process (ut_contract.alias)
        if uc is None:
            uc = sys.modules.get("ut_contract")
            if uc is None or os.path.realpath(getattr(uc, "__file__", "") or "") != path:
                spec = importlib.util.spec_from_file_location("ut_contract", path)
                uc = importlib.util.module_from_spec(spec)
                sys.modules["ut_contract@" + path] = uc
                try:
                    spec.loader.exec_module(uc)
                except BaseException:
                    sys.modules.pop("ut_contract@" + path, None)
                    raise
                sys.modules.setdefault("ut_contract", uc)
            sys.modules.setdefault("ut_contract@" + path, uc)
        _SHIMS["fw_vllm"] = uc.load_sibling("fw_vllm", __file__)
    return _SHIMS["fw_vllm"]


def __getattr__(name):
    # COMMON_MD_DEFAULTS moved to fw_vllm (loaded on first access, not at import)
    if name == "COMMON_MD_DEFAULTS":
        return _fw().COMMON_MD_DEFAULTS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _cache_entries(extra):
    """The per-cache records of a step (``extra["kv_caches"]``), allocated caches only."""
    return [e for e in (extra or {}).get("kv_caches") or [] if isinstance(e, dict) and e.get("status") != "no_cache"]


def multi_cache_problems(ref):
    """Why a multi-cache capture (``extra["kv_caches"]``) cannot be replayed per cache, [] when it can:
    a cache recorded with a capture error or without pages (nothing to seed it from), a cache whose
    block dim is not the first (``[nb, ...]`` pages), a cache recorded in other units than the per-cache
    replay plans (block_size != entries_per_block x tokens_per_entry), or a set of caches that changes
    between steps. A legacy (single-cache) capture has no problems here."""
    out, keys0 = [], None
    for i, s in enumerate(ref.get("steps") or []):
        ex = s.get("extra") or {}
        if not isinstance(ex.get("kv_caches"), list):
            continue
        ents = _cache_entries(ex)
        keys = [e.get("key") for e in ents]
        if keys0 is None:
            keys0 = keys
        elif keys != keys0:
            out.append(f"step {i}: KV caches {keys} != the first step's {keys0}")
        for e in ents:
            k = e.get("key")
            if e.get("_error"):
                out.append(f"step {i}: cache {k}: capture error {e['_error']}")
                continue
            if int(e.get("kv_block_dim") or 0) != 0:
                out.append(f"step {i}: cache {k}: kv_block_dim {e.get('kv_block_dim')} (the replay needs the block dim first)")
            kws = e.get("kv_window") or []
            if not kws or any(kw.get("pages") is None for kw in kws):
                out.append(f"step {i}: cache {k}: no KV pages to seed the compact cache from")
            bs, epb, tpe = e.get("block_size"), e.get("entries_per_block"), e.get("tokens_per_entry")
            if not bs or (epb and tpe and int(bs) != int(epb) * int(tpe)):
                out.append(f"step {i}: cache {k}: block_size {bs} tokens != entries_per_block {epb} x "
                           f"tokens_per_entry {tpe}")
    return out


def refuse_multi_cache(ref):
    """NotImplementedError when a multi-cache capture (``extra["kv_caches"]``) holds something the
    per-cache replay cannot rebuild (``multi_cache_problems``); a replayable one passes."""
    bad = multi_cache_problems(ref)
    if bad:
        keys = next(([e.get("key") for e in _cache_entries(s.get("extra"))] for s in ref.get("steps") or []
                     if isinstance((s.get("extra") or {}).get("kv_caches"), list)), [])
        raise NotImplementedError(
            f"multi-cache capture with KV caches {keys} cannot be replayed per cache: "
            + "; ".join(bad[:6]) + (f" (+{len(bad) - 6} more)" if len(bad) > 6 else ""))


def recorded_prefix(ref, index):
    """The layer prefix the recorded multi-cache keys carry (``freeze_layer.layer_prefix``: ``<...>layers.<index>``),
    None for a single-cache record or when the keys disagree."""
    import re
    if index is None or not (ref or {}).get("steps"):
        return None
    ex = ref["steps"][0].get("extra") or {}
    if not isinstance(ex.get("kv_caches"), list):
        return None
    pat = re.compile(rf"^(.*?\blayers\.{int(index)})(?:\.|$)")
    found = {m.group(1) for e in _cache_entries(ex) for m in [pat.match(str(e.get("key") or ""))] if m}
    return found.pop() if len(found) == 1 else None


def check_build_prefix(prefix, info, recorded=None):
    """Refuse to rebuild a single-cache layer under another prefix than the one the served model constructed it with
    (``info``: ``prefix_live``'s vehicle info, ``prefix`` = the constructor prefix its KV-cache registry names carry,
    ``prefix_registered``). vLLM keys the quantization ignore lists on that name: under another one a module the server
    keeps in bf16 is built quantized (or the reverse) and the replay is not the served layer. A multi-cache layer
    (``recorded``: its recorded cache keys' prefix) is rebuilt under the recorded one anyway. Raises ``ValueError``
    whose text starts with ``LAYER_PREFIX_UNRESOLVED:``."""
    info = info or {}
    served = info.get("prefix")
    if recorded or not served or info.get("prefix_registered") is False or served == prefix:
        return
    raise ValueError(f"LAYER_PREFIX_UNRESOLVED: the served model constructs layer {info.get('index')} as {served!r} "
                     f"(its KV cache registry names) but cases.py rebuilds it as {prefix!r}; rerun freeze_layer.py "
                     f"init / freeze_plan.py from-kf with --prefix {served}")


def step_seq_lens(extra):
    """[seq_len] of a step: the step's ``seq_lens`` with several caches, else the legacy kv_window's."""
    ex = extra or {}
    if isinstance(ex.get("kv_caches"), list):
        sl = ex.get("seq_lens")
        if sl is None:
            ents = _cache_entries(ex)
            return [int(kw["seq_len"]) for kw in (ents[0].get("kv_window") or [])] if ents else []
        return [int(x) for x in (sl.tolist() if hasattr(sl, "tolist") else sl)]
    return [int(kw["seq_len"]) for kw in ex.get("kv_window") or []]


def step_spec(extra):
    """The speculative-decode verify record of a step (``layer_capture.spec_record``: {q, num_accepted_tokens,
    num_decode_draft_tokens}, the state cache's), None for a decode step."""
    ex = extra or {}
    if isinstance(ex.get("kv_caches"), list):
        return next((e["spec_decode"] for e in _cache_entries(ex) if isinstance(e.get("spec_decode"), dict)), None)
    sp = ex.get("spec_decode")
    return sp if isinstance(sp, dict) else None


def step_q(extra):
    """Query tokens per sequence of a captured step: q of a verify step, else 1."""
    sp = step_spec(extra)
    return int(sp["q"]) if sp else 1


VERIFY_SLACK_STEPS = 16     # a verify case's steps start within this many q-token steps of its context bucket


def steps_near(ref, ctx, slack=8, width=1, q=1):
    """Indices of captured steps at context bucket ``ctx`` (seq_len within ``slack`` of ctx+1)
    and batch ``width``, in recorded order. ``q`` > 1: verify steps of ``width`` requests of q tokens each, whose
    start (seq_len - q) lies in [ctx, ctx + slack + VERIFY_SLACK_STEPS * q] (each step starts a_t + 1 <= q tokens
    after the previous one); a decode lookup (q 1) never takes a verify step."""
    refuse_multi_cache(ref)
    out = []

    def near(L):
        if q == 1:
            return abs(L - (ctx + 1)) <= slack
        return ctx <= L - q <= ctx + slack + VERIFY_SLACK_STEPS * q

    for i, s in enumerate(ref["steps"]):
        if step_q(s.get("extra")) != q:
            continue
        if isinstance((s.get("extra") or {}).get("kv_caches"), list):  # several caches: the step's seq_lens
            sl = step_seq_lens(s.get("extra"))
            if len(sl) == width and sl and near(sl[0]):
                out.append(i)
            continue
        kws = (s.get("extra") or {}).get("kv_window") or []
        if len(kws) == width and kws and near(int(kws[0]["seq_len"])):
            out.append(i)
    return out


def compact_blocks(kv_windows, block_size):
    """Plan a compact KV cache for a batch: every sequence's window blocks get consecutive compact
    ids, one extra block is the scratch for logical blocks outside every window (read, then masked
    by the sliding window, so its content is irrelevant). Returns (n_blocks, scratch, rows) with
    rows[i] = (first_logical, last_logical, first_compact)."""
    rows, nxt = [], 0
    for kw in kv_windows:
        seq_len = int(kw["seq_len"])
        first, last = int(kw["first_block"]), (seq_len - 1) // block_size
        rows.append((first, last, nxt))
        nxt += last - first + 1
    return nxt + 1, nxt, rows


def page_dtype(kv_windows, torch):
    """The dtype of the compact cache: the captured pages' (vLLM holds an fp8 cache as uint8 codes, a
    ``--kv-cache-dtype auto`` cache in the model dtype, e.g. bf16); uint8 when no window has pages."""
    for kw in kv_windows:
        p = kw.get("pages")
        if p is not None:
            return p.dtype
    return torch.uint8


def same_dtype(pages, cache):
    """``pages`` to copy into ``cache``: they must already be in the cache's dtype. A value cast (bf16
    -> uint8) would silently turn the KV entries into garbage, so a mismatch is refused."""
    if pages.dtype != cache.dtype:
        raise ValueError(f"KV pages are {pages.dtype} but the cache is {cache.dtype}: the captured cache "
                         "format and the compact cache must agree")
    return pages


def block_table(rows, scratch, n_logical, torch, device):
    bt = torch.full((len(rows), n_logical), scratch, dtype=torch.int32, device=device)
    for i, (first, last, base) in enumerate(rows):
        bt[i, first:last + 1] = torch.arange(base, base + last - first + 1, dtype=torch.int32, device=device)
    return bt


# vLLM internals read below ({module: [dotted names]}; a tuple = alternatives, newest API first, at least one
# must resolve). framework_reads.py collects every VLLM_READS* dict; tests/test_vllm_reads.py resolves them in the
# installed vLLM.
VLLM_READS_NUMERICS = {
    "vllm.ir": ["set_default_torch_wrap"],
    "vllm.ir.op": ["IrOp", "IrOp.registry"],
    "vllm.config": ["VllmConfig.kernel_config", "KernelConfig.ir_op_priority", "CompilationConfig.ir_enable_torch_wrap"],
    "vllm.platforms": ["current_platform"],
    "vllm.platforms.interface": ["Platform.import_ir_kernels", "Platform.fp8_dtype"],
    "vllm.envs": ["VLLM_FLOAT32_MATMUL_PRECISION"],
    # _worker_numerics: batch-invariant kernels where this vLLM has them (optional: a no-op with the default env)
    "vllm.model_executor.determinism.batch_invariant": [("init_batch_invariance", None)],
}


def _ir_defaults(vllm_config):
    """``fw_vllm.ir_defaults``: the platform's IR op priority and torch-wrap flag, as the vLLM worker sets them."""
    return _fw().ir_defaults(vllm_config)


def _replay_framework_state(state):
    """The capture server's IR op priorities and torch-wrap flag (``layer_capture.framework_state``).
    They depend on its compilation / CUDA-graph settings (the capture server runs eager, where ROCm
    picks vllm_c for RMSNorm; a config with CUDA graphs picks aiter), so the defaults derived from
    this task's engine args can pick other implementations than the ones that produced the golden."""
    if not state or not state.get("ir_op_priority"):
        return
    import vllm.ir
    from vllm.ir.op import IrOp
    from vllm.platforms import current_platform
    current_platform.import_ir_kernels()
    for name, prio in state["ir_op_priority"].items():
        if name not in IrOp.registry:
            raise RuntimeError(f"captured IR op {name!r} is not registered in this vLLM")
        missing = [p for p in prio if p not in IrOp.registry[name].impls]
        if missing:
            raise RuntimeError(f"IR op {name}: captured providers {missing} are not available here")
        IrOp.registry[name].set_default(list(prio))
    vllm.ir.set_default_torch_wrap(bool(state.get("ir_torch_wrap", True)))


def _worker_numerics(torch):
    """``fw_vllm.worker_numerics``: fp32 matmul precision and batch invariance, as the vLLM worker sets them."""
    return _fw().worker_numerics(torch)


# LayerEnv: the worker runtime, one layer, its caches and metadata (the KV-cache API through layer_capture's
# shims, declared in layer_capture.VLLM_READS_KV).
VLLM_READS_RUNTIME = {
    "vllm.config": ["set_current_vllm_config"],
    "vllm.distributed": ["init_distributed_environment", "initialize_model_parallel", "model_parallel_is_initialized",
                         "set_custom_all_reduce"],
    "vllm.distributed.parallel_state": ["graph_capture"],
    "vllm.engine.arg_utils": ["EngineArgs", "EngineArgs.create_engine_config"],
    "vllm.forward_context": ["set_forward_context(num_tokens)"],
    "vllm.v1.attention.backend": ["CommonAttentionMetadata", "AttentionBackend.get_builder_cls",
                                  "CommonAttentionMetadata._token_to_req_indices_cache"],
    "vllm.v1.kv_cache_interface": ["AttentionSpec", "AttentionSpec.page_size_bytes", "AttentionSpec.block_size",
                                   "KVCacheTensor", "create_kv_cache_views", "compute_layout_strides",
                                   ("AttentionSpec.get_block_stride_alignment", None)],
    "vllm.v1.worker.utils": ["AttentionGroup", "AttentionGroup.metadata_builders"],
    # optional probes (each degrades to what a vLLM without it does): init_workspace, the served block size,
    # bind_cache (the module's own binding, else a plain attribute), the planner's block-stride alignment
    "vllm.v1.worker.workspace": [("init_workspace_manager", None), ("is_workspace_manager_initialized", None)],
    "vllm.platforms.interface": [("Platform.update_block_size_for_backend", None)],
    "vllm.model_executor.layers.attention": [("Attention.bind_kv_cache", None)],
    # configure_quant_for_model: the loader's quant-config name mapping for the architecture class
    "vllm.model_executor.model_loader.utils": ["get_model_architecture"],
    "vllm.model_executor.layers.quantization.base_config": ["QuantizationConfig.apply_vllm_mapper"],
}


class DecodeKV:
    """A decode batch's compact KV cache and the metadata the backend built for it."""

    def __init__(self, cache, md, slots, seq_lens):
        self.cache, self.md, self.slots, self.seq_lens = cache, md, slots, seq_lens


def init_workspace(device):
    """``fw_vllm.init_workspace``: vLLM's per-worker WorkspaceManager, as ``GPUWorker`` initialises it (no-op without
    it or when initialised); True when it initialised it."""
    return _fw().init_workspace(device)


# -- several KV caches per layer ---------------------------------------------------------------
#
# A layer whose KV caches are not one ``Attention`` named by its ``layer_name`` (several cache modules,
# or one registered by prefix) is replayed per cache: every cache found in vLLM's registry
# (``static_forward_context``, the names its attention metadata and forward context use) gets its own
# spec (``get_kv_cache_spec``), metadata builder (an ``AttentionGroup`` of one layer, as the worker's
# ``init_attn_backend`` makes them), compact cache (vLLM's ``create_kv_cache_views`` + the module's
# ``bind_kv_cache``), block table and token slot mapping in its own block size (the worker's
# ``slot = block_table[pos // bs] * bs + pos % bs``; compressed caches derive their entry slots in
# their builders), seeded from its captured pages. Metadata is built per call: the builders write
# persistent buffers, so metadata built for one case is overwritten by building another.

PAD_SLOT_ID = -1


def layer_init_kwargs(layer_cls, *, vllm_config=None, prefix=None, extras=None):
    """Kwargs for ``layer_cls(...)`` filtered to what its ``__init__`` accepts.

    Passes ``vllm_config`` / ``prefix`` only when the signature has those names (or ``**kwargs``).
    ``extras`` (from ``ctor_kwargs``) are kept when named in the signature, or all kept under
    ``**kwargs``. No model names — covers layers that take ``(config, cache_config, ...)`` instead of
    ``(vllm_config, prefix)``.
    """
    import inspect
    extras = dict(extras or {})
    params = inspect.signature(layer_cls.__init__).parameters
    accepts_var = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    names = set(params) - {"self"}
    out = {}
    if vllm_config is not None and ("vllm_config" in names or accepts_var):
        out["vllm_config"] = vllm_config
    if prefix is not None and ("prefix" in names or accepts_var):
        out["prefix"] = prefix
    for k, v in extras.items():
        if accepts_var or k in names:
            out[k] = v
    return out


def ctor_kwargs(ctor, torch, device, stream=None, hf_config=None, lc=None, vllm_config=None):
    """The layer constructor's extra kwargs rebuilt from ``ctor.json`` ``extras``: literals (and lists
    of literals) as recorded, None, a tensor ``{shape, dtype, share_id}`` -> one zero tensor per share id
    on ``device`` (arguments that were the same tensor stay one), ``{"streams": n}`` -> n new streams
    (``stream()``, default ``torch.cuda.Stream``), ``{"hf_config": {"class", "model_type"}}`` via
    ``lc.find_hf_config``, ``{"vllm_config_attr": name}`` from ``vllm_config``. Anything else raises."""
    extras = (ctor or {}).get("extras") or {}
    if not isinstance(extras, dict):
        raise ValueError(f"layer_weights/ctor.json: extras is {type(extras).__name__}, not a dict")
    if "_error" in extras:
        raise RuntimeError(f"layer_weights/ctor.json: the capture could not record the layer's constructor "
                           f"arguments ({extras['_error']}); the layer cannot be rebuilt without them")
    stream = stream or (lambda: torch.cuda.Stream(device=device))
    shares, out = {}, {}
    for name, v in extras.items():
        if v is None or isinstance(v, (bool, int, float, str)):
            out[name] = v
        elif isinstance(v, list) and all(x is None or isinstance(x, (bool, int, float, str)) for x in v):
            out[name] = list(v)
        elif isinstance(v, dict) and {"shape", "dtype", "share_id"} <= set(v):
            dt = getattr(torch, str(v["dtype"]).replace("torch.", ""), None)
            if not isinstance(dt, torch.dtype):
                raise ValueError(f"layer_weights/ctor.json: argument {name!r}: unknown dtype {v['dtype']!r}")
            shape = [int(x) for x in v["shape"]]
            t = shares.get(v["share_id"])
            if t is None:
                t = shares[v["share_id"]] = torch.zeros(shape, dtype=dt, device=device)
            elif list(t.shape) != shape or t.dtype != dt:
                raise ValueError(f"layer_weights/ctor.json: share_id {v['share_id']} recorded as "
                                 f"{list(t.shape)}:{t.dtype} and as {shape}:{dt} (argument {name!r})")
            out[name] = t
        elif isinstance(v, dict) and set(v) == {"streams"}:
            out[name] = [stream() for _ in range(int(v["streams"]))]
        elif isinstance(v, dict) and set(v) == {"vllm_config_attr"} and vllm_config is not None:
            # a sub-config object of the vLLM config (cache_config, quant_config, ...): the rebuilt one's
            if not hasattr(vllm_config, str(v["vllm_config_attr"])):
                raise ValueError(f"layer_weights/ctor.json: argument {name!r}: the vLLM config has no "
                                 f"{v['vllm_config_attr']!r}")
            out[name] = getattr(vllm_config, str(v["vllm_config_attr"]))
        elif (isinstance(v, dict) and set(v) == {"hf_config"} and hf_config is not None and lc is not None
              and hasattr(lc, "find_hf_config")):
            # a (sub-)config of the model's HF config: the same object of the rebuilt vllm_config
            want = v["hf_config"] or {}
            got = lc.find_hf_config(hf_config, want.get("class", ""), want.get("model_type", ""))
            if got is None:
                raise ValueError(f"layer_weights/ctor.json: argument {name!r}: no {want} in the model's HF config")
            out[name] = got
        else:
            raise NotImplementedError(
                f"layer_weights/ctor.json: constructor argument {name!r} = {v!r} cannot be rebuilt (supported: "
                "literals, lists of literals, None, tensors by shape/dtype/share_id, lists of streams, "
                "hf_config {class,model_type}, vllm_config_attr)")
    return out


SORTED_MOE_TOPK_ENV = "MK_SORTED_MOE_TOPK"


def sorted_moe_topk(environ=None):
    """With ``MK_SORTED_MOE_TOPK=1`` (the task's regime env, so every leg -- generator, native,
    candidate -- gets it) vLLM's native grouped top-k router (``grouped_topk``, the path ROCm takes without the AITER
    fused MoE) selects its experts with ``torch.topk(sorted=True)``, exactly as vLLM's own deterministic
    (``VLLM_BATCH_INVARIANT``) mode does for this function -- and nothing else of that mode. With ``sorted=False``
    the order of the same expert set varies from call to call on ROCm, so the routed experts' outputs (and the
    renormalisation) are summed in a run-dependent order: a 1-ulp run-to-run flip in the layer output that alone
    exceeds the BASELINE_NOISE bar (tol / 10). Same expert set and weights; only the order becomes canonical
    (the index-set canonicalisation rule).

    The selection itself is made tie-deterministic too: ``torch.topk`` (sorted or not) on ROCm returns either index
    of an exact tie at the k-th place, run to run, and each TP rank routes on its own, so a token whose k-th and
    (k+1)-th biased scores are equal in float32 got a different expert on different ranks and calls, and the
    all-reduced MoE output was a run-dependent mix (GLM-5.3-Flash MTP verify draw, BASELINE_NOISE 0.81-1.11).
    The module's ``torch.topk`` becomes ``stable_topk`` (a stable descending sort: ties go to the lower expert id, as
    vLLM's fused topk_sigmoid kernel breaks them); without a tie its experts, order and weights are those of
    ``torch.topk(sorted=True)``. Returns True when applied."""
    env = os.environ if environ is None else environ
    if str(env.get(SORTED_MOE_TOPK_ENV) or "") != "1":
        return False
    try:
        import vllm.model_executor.layers.fused_moe.router.grouped_topk_router as G
    except ImportError:
        return False
    if getattr(G, "_mk_sorted_topk", False):
        return True
    real = G.envs

    class _SortedTopkEnvs:
        def __getattr__(self, name):
            if name == "VLLM_BATCH_INVARIANT":
                return True
            return getattr(real, name)
    G.envs = _SortedTopkEnvs()
    G.torch = stable_topk_torch(G.torch)
    G._mk_sorted_topk = True
    return True


def stable_topk(torch):
    """``torch.topk`` whose ties are broken towards the lower index, deterministically: the first ``k`` of a stable
    sort (descending for ``largest``). Always sorted (what ``sorted=True`` returns); ``out=`` goes to ``torch.topk``."""
    def topk(input, k, dim=-1, largest=True, sorted=True, *, out=None):
        if out is not None:
            return torch.topk(input, k, dim=dim, largest=largest, sorted=sorted, out=out)
        v, i = torch.sort(input, dim=dim, descending=largest, stable=True)
        return torch.return_types.topk((v.narrow(dim, 0, k).contiguous(), i.narrow(dim, 0, k).contiguous()))
    return topk


def stable_topk_torch(torch):
    """A module standing in for ``torch`` in a module's globals: every attribute is torch's own object (so
    torch.compile resolves them as before) except ``topk`` = ``stable_topk``."""
    import types
    mod = types.ModuleType(torch.__name__)
    mod.__dict__.update(torch.__dict__)
    mod.topk = stable_topk(torch)
    return mod


def configure_quant_for_model(vllm_config):
    """The quantization config's name mapping as vLLM's loader sets it before it builds the model
    (``initialize_model`` -> ``configure_quant_config`` / ``SupportsQuant._maybe_apply_model_mapping``): the
    architecture class's ``hf_to_vllm_mapper`` renames the checkpoint's ignore lists (``modules_to_not_convert``,
    e.g. GLM-5.3's ``model.layers.4.self_attn.q_proj``) to vLLM module names (``language_model.model.layers.4...``)
    and its ``packed_modules_mapping`` lets a fused module (``in_proj_qkvbfg_a``) match them. Without it a layer
    rebuilt under its served prefix quantizes modules the server keeps in bf16. Once per config object."""
    qc = getattr(vllm_config, "quant_config", None)
    if qc is None or getattr(qc, "_mk_model_mapping", False):
        return
    from vllm.model_executor.model_loader.utils import get_model_architecture
    mcls, _ = get_model_architecture(vllm_config.model_config)
    mapper = getattr(mcls, "hf_to_vllm_mapper", None)
    if mapper is not None:
        qc.apply_vllm_mapper(mapper.get_rename_mapper() if hasattr(mapper, "get_rename_mapper") else mapper)
    packed = getattr(mcls, "packed_modules_mapping", None)
    if packed:
        cur = getattr(qc, "packed_modules_mapping", None)
        if isinstance(cur, dict):
            cur.update(packed)
        else:
            qc.packed_modules_mapping = dict(packed)
    try:
        qc._mk_model_mapping = True
    except Exception:
        pass


def ctor_streams(ctor):
    """How many side streams the parent model supplied the layer's constructor (``ctor.json`` ``extras``
    entries ``{"streams": n}``, rebuilt by ``ctor_kwargs``); 0 without ``ctor.json``."""
    extras = (ctor or {}).get("extras") or {}
    if not isinstance(extras, dict):
        return 0
    return sum(int(v["streams"]) for v in extras.values() if isinstance(v, dict) and set(v) == {"streams"})


def step_num_tokens(step, torch):
    """Tokens of a captured decode step: one per sequence (``extra.seq_lens``; a verify step q per sequence), else
    the first tensor argument's leading dim, else 1."""
    sl = (step.get("extra") or {}).get("seq_lens")
    if sl is not None and len(sl):
        return len(sl) * step_q(step.get("extra"))
    for x in list(step.get("args") or []) + list((step.get("kwargs") or {}).values()):
        if torch.is_tensor(x) and x.dim():
            return int(x.shape[0])
    return 1


def index_set_hooks(layer, buffers, declaration, lc, log=None, unfired=None, state=None):
    """Replay side of the index-set rule (``layer_capture.index_set_declaration``): for each declared buffer
    (``buffers[name]``: the constructor-supplied tensor of this layer instance; else the buffer a submodule
    owns, ``layer.get_buffer(name)`` with ``name`` = "<module path>.<buffer>") a forward post-hook on its
    writer modules (by module name, else the innermost submodules holding the buffer) puts rows [:n] in
    canonical order (``lc.canonical_index_rows_``); n is the current layer call's token count
    (``lc.call_num_tokens``, stored by a layer pre-hook; static under a graph capture). Unconditional and
    sync-free: the same in eager calls, sequences, graph capture / replay, the profile run and timing.
    A declared buffer without a writer module in this instance (a candidate that fused the writer away, so it
    must emit the canonical order itself) gets no hook and one note on ``log`` (default stderr). A hooked
    writer that exists but does not run in a layer call with tokens (a candidate that keeps the module but
    bypasses it) gets one note per buffer and its name in ``unfired`` (a dict, when given: {name: [writers]}):
    the canonicalisation did not happen in that call. ``state`` (a dict, when given) holds the token count
    ``n`` the writer hooks use: a caller that runs a part of the layer without its forward (a stage of the
    layer contract) sets ``state["n"]`` for that call (``LayerEnv.forward_context``). Returns
    (handles, {name: [hooked module names]})."""
    import sys
    import torch
    out = log or sys.stderr
    handles, hooked = [], {}
    if not declaration:
        return handles, hooked
    state = {} if state is None else state
    state.update(n=0, fired=set(), noted=set())

    def pre(_mod, args, kwargs):
        n = lc.call_num_tokens(args, kwargs)
        state["n"] = 1 if n is None else n
        state["fired"] = set()

    def post_layer(_mod, _args, _kwargs, _out):
        # Plain Python bookkeeping (no tensor read): safe under graph capture, runs only when Python runs.
        if not state["n"]:
            return
        for name, ws in hooked.items():
            if name in state["fired"] or name in state["noted"]:
                continue
            state["noted"].add(name)
            if unfired is not None:
                unfired[name] = list(ws)
            (log or sys.stderr).write(
                f"[cases_vllm] index set {name!r}: declared writers {ws} exist but did not run in this layer call; "
                "the buffer was NOT canonicalised here (a layer that bypasses the writer must emit the "
                "canonical order itself)\n")

    mods = dict(layer.named_modules())
    for name, d in sorted(declaration.items()):
        buf = (buffers or {}).get(name)
        if buf is None:
            try:
                buf = layer.get_buffer(name)
            except AttributeError:
                buf = None
        if not torch.is_tensor(buf):
            out.write(f"[cases_vllm] index set {name!r}: not a constructor tensor of this layer; not canonicalised\n")
            continue
        writers = [w for w in (d or {}).get("writers") or [] if w and w in mods]
        how = "writer"
        if not writers:
            # innermost holders only: an outer holder (it contains another holder) is typically the consumer,
            # and a post-hook on it runs after the rows were already read.
            hs = lc.buffer_holders(layer, buf)
            writers = [h for h in hs if not any(o.startswith(h + ".") for o in hs)]
            how = "holder"
        if not writers:
            out.write(f"[cases_vllm] index set {name!r}: no writer module {d.get('writers')} and no submodule "
                      "holding it in this layer; NOT canonicalised (a layer that fuses the writer must emit "
                      "the canonical order itself)\n")
            continue
        if how == "holder":
            out.write(f"[cases_vllm] index set {name!r}: writers {d.get('writers')} not found; canonicalised "
                      f"after the innermost modules holding it {writers} (ineffective if such a module also "
                      "reads the buffer itself)\n")

        def post(_mod, _args, _kwargs, _out, buf=buf, name=name):
            lc.canonical_index_rows_(buf, state["n"])
            state["fired"].add(name)

        for w in writers:
            handles.append(mods[w].register_forward_hook(post, with_kwargs=True))
            # a writer whose per-platform forward its parent calls directly (vLLM CustomOp.forward_hip, ...):
            # the module hook above does not fire for it (layer_capture.hook_direct_forwards)
            hdf = getattr(lc, "hook_direct_forwards", None)
            direct = hdf(mods[w], None, post) if hdf is not None else None
            if direct is not None:
                handles.append(direct)
        hooked[name] = writers
    if hooked:
        handles.insert(0, layer.register_forward_pre_hook(pre, with_kwargs=True))
        handles.append(layer.register_forward_hook(post_layer, with_kwargs=True))
    return handles, hooked


def per_cache_mode(found):
    """True when ``found`` (``layer_capture.kv_cache_layers``: [(registry name, path, module)]) needs the
    per-cache replay: several caches, or one whose registry name is not its module's ``layer_name`` (a
    cache module registered by prefix). One ``Attention`` named by its ``layer_name`` keeps the
    single-cache replay (``DecodeKV``) unchanged."""
    if len(found) > 1:
        return True
    return len(found) == 1 and getattr(found[0][2], "layer_name", None) != found[0][0]


def cache_geometry(rec, spec, uses_slot_mapping=None):
    """Replay geometry of one cache from its captured record (``layer_capture.kv_entries``) and the rebuilt
    layer's spec: {block_size (tokens), window (tokens | None), tokens_per_entry, page_shape, page_dtype,
    uses_slot_mapping}. ValueError when the capture and the spec disagree on the block size (the server
    regrouped the cache: a compact replay of it would address other blocks) or no pages were recorded.
    ``uses_slot_mapping``: the cache's flag when the caller knows it (``layer_capture.kv_uses_slot_mapping``: also the
    manager's on a vLLM with layer configs), else the spec's."""
    key = rec.get("key")
    bs = int(rec.get("block_size") or 0)
    sbs = getattr(spec, "block_size", None)
    if not bs:
        raise ValueError(f"cache {key}: no block size recorded")
    if sbs is not None and int(sbs) != bs:
        raise ValueError(f"cache {key}: captured block size {bs} tokens != the rebuilt spec's {sbs}: the server "
                         "grouped this cache with another block size; its compact replay is not supported")
    if int(rec.get("kv_block_dim") or 0) != 0:
        raise ValueError(f"cache {key}: kv_block_dim {rec.get('kv_block_dim')}: the replay needs the block dim first")
    pages = next((kw["pages"] for kw in rec.get("kv_window") or [] if kw.get("pages") is not None), None)
    if pages is None:
        raise ValueError(f"cache {key}: no captured pages")
    w = rec.get("window")
    if getattr(spec, "shapes", None) and getattr(spec, "dtypes", None):
        # a Mamba-style state cache (one state per block): its "window" is the block it reads and
        # writes, not a token history; fresh sequences need no block-boundary run (fresh_len)
        return {"block_size": bs, "window": int(w) if w else None, "tokens_per_entry": 1,
                "page_shape": list(pages.shape[1:]), "page_dtype": pages.dtype, "state": True,
                "uses_slot_mapping": bool(getattr(spec, "uses_slot_mapping", True)) if uses_slot_mapping is None
                else bool(uses_slot_mapping)}
    return {"block_size": bs, "window": int(w) if w else None,
            "tokens_per_entry": int(rec.get("tokens_per_entry") or 1),
            "page_shape": list(pages.shape[1:]), "page_dtype": pages.dtype,
            "uses_slot_mapping": bool(getattr(spec, "uses_slot_mapping", True)) if uses_slot_mapping is None
            else bool(uses_slot_mapping)}


def plan_run(windows, block_size, span=None, *, circular=False):
    """Compact layout of ONE cache for a run of consecutive decode steps (one step: an eager case).

    ``windows``: per step the cache's ``kv_window`` (per sequence ``{seq_len, first_block, ...}``). Each
    sequence's compact blocks span its first step's window first block to the block of its last step's
    token, so a block-4 state cache may cross blocks inside a run; one extra scratch block takes the
    logical blocks before the window. ``span`` (a speculative-decode state cache: q = 1 + k): every sequence's row is
    ``span`` blocks from its first block (the state columns 0..k), followed by one unused (zero) block, so the rows are
    not one contiguous run of blocks (the server's block pool does not promise that either: a kernel that addresses
    request r's columns as ``indices[0, 0] + r * q + t`` instead of through the table fails). ``circular`` (a ring
    cache, e.g. the Qwen4Exp QSA raw-key cache): one page per sequence, every position in logical block 0.
    Returns (n_blocks, scratch, rows, n_logical), rows[i] = (first_logical, last_logical, first_compact)."""
    w = len(windows[0])
    if not w or any(len(x) != w for x in windows):
        raise ValueError(f"steps of a run have different batch widths {[len(x) for x in windows]}")
    # compact block 0 stays unused: vLLM never hands out block 0 (NULL_BLOCK_ID, the block pool's
    # reserved null block) and the Mamba-style state kernels skip a row whose state index is 0 (a null / padded row)
    if circular:
        if span is not None:
            raise ValueError("a ring cache in a speculative-decode verify run is not supported")
        return w + 2, w + 1, [(0, 0, i + 1) for i in range(w)], 1
    rows, nxt = [], 1
    for i in range(w):
        first = int(windows[0][i]["first_block"])
        bad = [int(x[i]["first_block"]) for x in windows if int(x[i]["first_block"]) < first]
        if bad:
            raise ValueError(f"sequence {i}: a later step's window starts at block {bad[0]}, before the first "
                             f"step's {first} (not a run of consecutive decode steps)")
        last = max((int(x[i]["seq_len"]) - 1) // block_size for x in windows)
        if span:
            last = max(last, first + int(span) - 1)
        rows.append((first, last, nxt))
        nxt += last - first + 1 + (1 if span else 0)    # a verify state row: one unused block after it (below)
    return nxt + 1, nxt, rows, max(r[1] for r in rows) + 1


def token_slots(rows, seq_lens, block_size, uses_slot_mapping=True, q=1, *, circular=False):
    """The worker's slot mapping of a decode batch (one token per sequence at position seq_len - 1; ``q`` > 1, a
    verify batch: q tokens per sequence at positions seq_len - q .. seq_len - 1) on a
    compact layout: ``compact block * block_size + pos % block_size`` in TOKEN units whatever the
    cache's entry unit (compressed caches derive their entry slots in their builders, e.g.
    ``get_compressed_slot_mapping``); PAD_SLOT_ID for a spec without slot mapping. ``circular`` (a ring cache,
    ``plan_run``): every position in logical block 0."""
    if circular and int(q) != 1:
        raise ValueError(f"a ring cache in a speculative-decode verify batch (q {q}) is not supported")
    out = []
    for (first, last, base), L in zip(rows, seq_lens):
        for pos in range(int(L) - int(q), int(L)):
            if not uses_slot_mapping:
                out.append(PAD_SLOT_ID)
                continue
            lb = 0 if circular else pos // block_size
            if not first <= lb <= last:
                raise ValueError(f"position {pos} is in logical block {lb}, outside the planned blocks {first}..{last}")
            out.append((base + lb - first) * block_size + pos % block_size)
    return out


def fresh_len(geoms):
    """Fresh-sequence length of a multi-cache layer: per cache two of its blocks + 2 (capped below its
    window, as the single-cache rule), or for a compressed cache one compression group + 2 (its first
    entry is written at position tokens_per_entry - 1); the longest of them."""
    n = []
    for g in geoms:
        if g.get("state"):          # a state cache starts from its zero state; a few steps
            n.append(4)
            continue
        if g["tokens_per_entry"] > 1:
            n.append(g["tokens_per_entry"] + 2)
            continue
        k = 2 * g["block_size"] + 2
        if (g["window"] or 0) > 1:
            k = min(k, g["window"] - 1)
        n.append(k)
    return max(n) if n else 0


VALUE_KV_FORMATS = {"bfloat16": "bf16", "float8_e4m3fnuz": "fp8_e4m3fnuz", "float8_e4m3fn": "fp8_e4m3fn",
                    "float32": "fp32"}

# cache_kv_format reads these spec fields with a default (optional probes: which ones a spec has depends on the spec
# class -- cache_dtype_str is an MLA-spec field -- so an absent one means "not this kind of cache", not an old vLLM).
VLLM_READS_KV_FORMAT = {
    "vllm.v1.kv_cache_interface": [("AttentionSpec.kv_quant_mode", None), ("AttentionSpec.state_content_bytes", None),
                                   ("MLAAttentionSpec.cache_dtype_str", None)],
}


def cache_kv_format(spec, page_dtype, platform_fp8=None):
    """The element format a cache's write is judged in, from its page dtype and spec: a value format
    (``bf16`` / ``fp8_e4m3fn[uz]`` / ``fp32`` state) or ``bytes:<cache dtype>`` for packed records (uint8
    pages holding several fields per token, e.g. ``fp8_ds_mla``: fp8 codes + bf16 rope + scales, or fp8 rows
    with a trailing scale). uint8 pages of a plain per-tensor fp8 cache are the platform's fp8 codes
    (``platform_fp8()`` -> ``fp8_e4m3fn[uz]``)."""
    name = str(page_dtype).replace("torch.", "")
    if name in VALUE_KV_FORMATS:
        return VALUE_KV_FORMATS[name]
    st = state_kv_format(spec)
    if st:
        return st
    cds = str(getattr(spec, "cache_dtype_str", None) or "")
    mode = getattr(spec, "kv_quant_mode", None)
    mode = getattr(mode, "name", None) or str(mode or "NONE").rsplit(".", 1)[-1]
    if (name == "uint8" and getattr(spec, "state_content_bytes", None) is None and cds in ("fp8", "fp8_e4m3")
            and mode in ("NONE", "FP8_PER_TENSOR") and platform_fp8 is not None):
        return platform_fp8()
    return f"bytes:{cds or name}"


def state_kv_format(spec):
    """The format of a Mamba-style state cache (a ``MambaSpec``: ``shapes`` / ``dtypes`` packed per
    block with ``state_alignment``): ``state:<dtype>@<byte offset>+<bytes>;...`` -- each state's values decoded from
    the raw page and judged like an fp32 state (in bf16 codes; a bf16 state is already its codes). The padding bytes
    are not compared. "" for any other spec."""
    shapes, dtypes = getattr(spec, "shapes", None), getattr(spec, "dtypes", None)
    if not shapes or not dtypes or len(shapes) != len(dtypes):
        return ""
    import math
    align = max(1, int(getattr(spec, "state_alignment", 1) or 1))
    out, off = [], 0
    for shp, dt in zip(shapes, dtypes):
        n = int(math.prod(shp)) * int(dt.itemsize)
        out.append(f"{str(dt).replace('torch.', '')}@{off}+{n}")
        off += -(-n // align) * align
    return "state:" + ";".join(out)


def state_values(cache, fmt, torch):
    """Float32 values of a state cache's raw pages ``[blocks, ..., C]`` (int8) in ``state:`` format:
    ``[blocks, sum of the states' elements]``."""
    pages = cache.contiguous().view(torch.uint8).reshape(cache.shape[0], -1)
    parts = []
    for item in fmt.split(":", 1)[1].split(";"):
        dt, rest = item.split("@")
        off, n = (int(x) for x in rest.split("+"))
        parts.append(pages[:, off:off + n].contiguous().view(getattr(torch, dt)).float())
    return torch.cat(parts, dim=1).clone()


def kv_values_of(cache, fmt, torch):
    """``cache`` as float32 values in ``fmt`` (bytes formats: each byte as a value 0..255)."""
    if fmt.startswith("state:"):
        return state_values(cache, fmt, torch)
    if fmt.startswith("bytes"):
        return cache.contiguous().view(torch.uint8).float().clone()
    if fmt == "fp32":
        return cache.float().clone()
    dt = {"bf16": torch.bfloat16, "fp8_e4m3fnuz": torch.float8_e4m3fnuz, "fp8_e4m3fn": torch.float8_e4m3fn}[fmt]
    return cache.contiguous().view(dt).float().clone()


# CommonAttentionMetadata fields the replay leaves at their defaults: ``fw_vllm.COMMON_MD_DEFAULTS`` (module attribute
# ``COMMON_MD_DEFAULTS`` here, through ``__getattr__``).

def common_metadata(cls, kwargs):
    """``fw_vllm.common_metadata``: ``cls(**kwargs)`` (vLLM's CommonAttentionMetadata) after checking ``kwargs``
    against its dataclass fields (``COMMON_MD_DEFAULTS``)."""
    return _fw().common_metadata(cls, kwargs)


def bind_cache(module, view):
    """Bind ``view`` to a cache module the way the worker does (``bind_kv_cache_to_layers``: the module's
    ``bind_kv_cache``, which may reshape it, e.g. squeeze the head dim); returns the bound tensor. The
    registry holds the module itself, so whatever reads ``static_forward_context[name].kv_cache`` sees it."""
    if hasattr(module, "bind_kv_cache"):
        module.bind_kv_cache(view)
        if (callable(getattr(module, "get_state_shape", None)) and isinstance(module.kv_cache, tuple)
                and getattr(view, "dim", None) is not None and view.numel()):
            # GLM-5.3: a Mamba-style state cache; keep the raw page view next to the state views
            module.kv_cache = StateTuple(module.kv_cache, view)
            return view
    else:
        module.kv_cache = view
    return module.kv_cache


class StateTuple(tuple):
    """GLM-5.3: the state views a Mamba-style module unpacked from its raw ``[B, 1, 1, C]`` int8
    page view (``MambaBase.bind_kv_cache``), plus that raw view as ``_mk_raw``: the kernels read the tuple, the harness
    records / restores / compares the raw pages (``layer_capture._kv_tensor``)."""

    def __new__(cls, states, raw):
        t = super().__new__(cls, tuple(states))
        t._mk_raw = raw
        return t


def alloc_cache(spec, module, n_blocks, layout, page_shape, page_dtype, torch, device, name=""):
    """A compact cache of ``n_blocks`` blocks for one cache module: a flat byte allocation viewed by vLLM's
    ``create_kv_cache_views`` (the spec's page size, padding and alignment, the resolved layout; one layer,
    ``block_stride`` = page), bound with ``bind_cache``. Without that API (or a layout): a plain
    ``[n_blocks, *page_shape]`` tensor of the page dtype. Returns (view, bound); ValueError when the
    bound cache's block shape or dtype is not the captured pages'."""
    view = None
    if layout is not None:
        try:
            from vllm.v1.kv_cache_interface import KVCacheTensor, create_kv_cache_views
        except ImportError:
            KVCacheTensor = create_kv_cache_views = None
        if create_kv_cache_views is not None:
            page = int(spec.page_size_bytes)
            raw = torch.zeros(n_blocks * page, dtype=torch.int8, device=device)
            t = KVCacheTensor(size=n_blocks * page, layers=[name], layer_stride=n_blocks * page, block_stride=page)
            view = create_kv_cache_views(raw, spec, n_blocks, layout, t)[0]
    if view is None:
        view = torch.zeros([n_blocks] + list(page_shape), dtype=page_dtype, device=device)
    bound = bind_cache(module, view)
    bound = getattr(bound, "_mk_raw", bound)    # a state cache's raw page view
    if list(bound.shape) != [n_blocks] + list(page_shape) or bound.dtype != page_dtype:
        raise ValueError(f"cache {name}: the bound compact cache is {list(bound.shape)}:{bound.dtype}, the captured "
                         f"pages are [n, {', '.join(map(str, page_shape))}]:{page_dtype}")
    return view, bound


class CacheSlot:
    """One KV cache of a per-cache layer: registry name, module path, module, spec, its one-layer
    ``AttentionGroup`` (metadata builder) and replay geometry (``cache_geometry``)."""

    def __init__(self, name, path, module, spec, group, geom, fmt=None, *, circular=False):
        self.name, self.path, self.module, self.spec, self.group = name, path, module, spec, group
        self.geom, self.fmt = geom, fmt
        for k, v in geom.items():
            setattr(self, k, v)
        self.circular = bool(circular)      # a ring cache (layer_capture.is_qsa_ring): one page per sequence


class MultiKV:
    """A decode batch's compact caches, one per KV cache of the layer (``bufs``: {name: (view, bound)},
    shared by the steps of a sequence), and per cache its block table and token slots. The metadata is
    built per call (``LayerEnv.forward``); ``md_graph`` is built once before a graph capture. A timing case
    (``reuse_md``) rebuilds only when another batch's build rewrote the builders' buffers since its own, so
    an eager timing window holds the layer, not the metadata builders (the server builds once per step)."""

    def __init__(self, bufs, tables, slots, seq_lens, positions, q=1, accepted=None):
        self.bufs, self.tables, self.slots = bufs, tables, slots
        self.seq_lens, self.positions = seq_lens, positions
        # a speculative-decode verify batch (fw_vllm.verify_group_metadata): q tokens per sequence and the previous
        # step's accepted count per sequence (``accepted``, int32 [n]); a decode batch: q 1, accepted None
        self.q, self.accepted = int(q), accepted
        self.md = self.md_graph = None
        self.reuse_md = False

    @property
    def num_tokens(self):
        return int(self.seq_lens.numel()) * self.q

    @property
    def caches(self):
        return {n: b[1] for n, b in self.bufs.items()}


# ut_mode dump and input_source capture live only in the development tree
DEV_TREE_HINT = "use the development tree (monokernel_workflow_ut-lite) for ut_mode dump / input_source capture tasks"


# R5: the KV layout a leg hands the layer. mp_harness._leg_env sets it to "contract" on a CANDIDATE leg whose kernel_src
# declares a Contract-built kernel (kernel_src/mk_kv_layout.json, written by fuse_gate prepare); it is never set on a
# native leg. A Contract-built kernel addresses the cache through the Contract's kv_write.layout.kv_strides (constants,
# block-outermost pages: contract_draft takes them from the contiguous captured page), not through the tensor's strides.
KV_LAYOUT_ENV = "MK_KV_LAYOUT"


def contract_kv_requested(environ=None):
    """This process is a candidate leg of a Contract-built kernel: its single cache must have the Contract's layout
    (the plain block-outermost tensor), whatever the native legs replay with (``planned_kv``)."""
    return str((os.environ if environ is None else environ).get(KV_LAYOUT_ENV) or "") == "contract"


class LayerEnv:
    """One TP worker's vLLM runtime around a single layer."""

    @classmethod
    def build(cls, task_dir, meta, rank, world, layer_cls, *, prefix, engine, model=None,
              default_dtype="bfloat16", custom_all_reduce=True, device=None):
        """``engine``: the EngineArgs kwargs of the deployed server (from ``meta.regime``); ``model``
        defaults to ``meta.model_path``. Restores layer L's checkpoint tensors (``prefix_live``) strict with the
        framework's own post-processing.

        With a constructor record (``prefix_live``) the layer gets the constructor arguments its parent model
        supplied (``ctor_kwargs``) and the restore skips them (``ctor_supplied``). A layer whose KV caches
        are not one ``Attention`` named by its ``layer_name`` is replayed per cache (``init_caches``,
        ``self.caches``); otherwise ``self.attn`` / ``self.layer_name`` / ``self.builder`` as before.
        ``device``: default the current CUDA device.

        UT-lite, input_source prefix only (``meta.ut_mode == "lite"``; anything else is refused): no ``reference_io``
        is read. The reference is the native layer's live prefix reference (``synth_ref``): its cache when one is
        valid; on a generator process (``synth_ref.build``) prefix_live records it; anywhere else a missing cache is
        an error."""
        import torch
        # the layer task's own mode (a stage task builds the layer with its own meta)
        try:
            with open(os.path.join(task_dir, "meta.json")) as fh:
                lmeta = json.load(fh)
        except (OSError, ValueError):
            lmeta = {}
        lmode = lmeta.get("ut_mode")
        if str(lmode or (meta or {}).get("ut_mode") or "dump") != "lite":
            raise NotImplementedError(f"{task_dir}: meta.ut_mode is {lmode or (meta or {}).get('ut_mode') or 'dump'}, "
                                      f"not lite: {DEV_TREE_HINT}")
        sr = _load(task_dir, "synth_ref")
        # input_source prefix (U10): layer L's weights come from the checkpoint (an in-process truncated model,
        # prefix_live), and a generator builds the reference with the model's own prefix layers
        if sr.input_source(task_dir) != "prefix":
            raise NotImplementedError(f"{task_dir}: UT-lite input_source is not prefix: {DEV_TREE_HINT}")
        ref, lite_gen = sr.load_for(task_dir, meta, rank)
        if ref is not None:
            refuse_multi_cache(ref)  # before anything is built: what the per-cache replay cannot rebuild
        import vllm  # noqa: F401  (before vllm.config submodules: trust-remote-code import order)
        sorted_moe_topk()       # no-op unless MK_SORTED_MOE_TOPK=1

        self = cls()
        self.task, self.rank, self.world = task_dir, rank, world
        self.lc = _load(task_dir, "layer_capture")
        # The worker runtime (fw_vllm.runtime): device, default dtype, the VllmConfig built --enforce-eager -O0 as the
        # golden's vehicle (prefix_live; vLLM picks GEMM, attention and norm kernels from the compilation / CUDA-graph
        # settings: MiMo full_dense 0.3% off otherwise; the harness captures its own graphs), set_current_vllm_config
        # kept open (initialize_model_parallel and the layer __init__ read it), IR defaults, worker numerics,
        # distributed init, custom all-reduce, model parallel, then the workspace (init_workspace) -- before the layer
        # is built (GPUWorker order). This module's names are passed as the hooks (patch points, as before the move).
        self.vllm_config, self._cfg, self.device = _fw().runtime(
            meta, rank, world, engine=engine, model=model, device=device, default_dtype=default_dtype,
            custom_all_reduce=custom_all_reduce, ir_defaults=_ir_defaults, worker_numerics=_worker_numerics,
            init_workspace=init_workspace)
        # the checkpoint's layer L (and, on the generator, the live reference): a vehicle built, read, freed --
        # before this leg's own layer exists (its vLLM config is the vehicle's own, no registry clash)
        pl = _load(task_dir, "prefix_live")
        if lite_gen:
            ref, pl_payload, pctor, self.prefix_info = pl.generate_for(task_dir, lmeta, rank, self.device)
        else:
            pl_payload, pctor, _index, self.prefix_info = pl.weights_for(lmeta, self.device, task=task_dir)
        refuse_multi_cache(ref)
        ctor = pctor
        # freeze_layer.layer_prefix's rule on the recorded cache keys: a multi-cache layer is replayed under the
        # prefix its caches are registered by (its keys must match the rebuilt layer's); a single cache keeps
        # cases.py's (the dump rule -- the rebuilt config's quantization ignore lists are keyed on it)
        recorded = recorded_prefix(ref, self.prefix_info.get("index"))
        check_build_prefix(prefix, self.prefix_info, recorded)
        prefix = recorded or prefix
        if ctor is None:
            self.ctor_extras = {}
        else:
            # Arguments the parent model supplies (shared buffers, side streams, HF/vLLM sub-configs),
            # as the capture recorded them.
            self.ctor_extras = ctor_kwargs(ctor, torch, self.device,
                                           hf_config=getattr(getattr(self.vllm_config, "model_config", None),
                                                             "hf_config", None), lc=self.lc,
                                           vllm_config=self.vllm_config)
        configure_quant_for_model(self.vllm_config)
        with torch.device(self.device):
            layer = layer_cls(**layer_init_kwargs(
                layer_cls, vllm_config=self.vllm_config, prefix=prefix, extras=self.ctor_extras))
        self.layer = layer.to(self.device).eval()
        # The served worker picks the KV block size its registered attention backends share once the model
        # is built (128 for some sparse backends instead of the default 16); the rebuilt specs must match.
        from vllm.platforms import current_platform
        if hasattr(current_platform, "update_block_size_for_backend"):
            current_platform.update_block_size_for_backend(self.vllm_config)
        # a hybrid model's served cache sizes (prefix_live.served_cache, recorded by the prefix vehicle
        # whose attention layers let vLLM align them); a lone state-cache layer cannot align them itself
        for k, v in ((ref or {}).get("served_cache") or {}).items():
            if v is not None and hasattr(self.vllm_config.cache_config, k):
                setattr(self.vllm_config.cache_config, k, v)
        wsrc = pl_payload       # the checkpoint's layer L (prefix_live)
        if ctor is None:
            self.restore = self.lc.restore_layer_weights(
                self.layer, wsrc, postprocess=self.lc.vllm_postprocess)
        else:
            self.restore = self.lc.restore_layer_weights(
                self.layer, wsrc, postprocess=self.lc.vllm_postprocess, ctor_supplied=True)
        del wsrc, pl_payload        # the vehicle's tensors: freed once copied into this leg's layer
        torch.cuda.empty_cache()
        # Unordered index sets the capture canonicalised (layer_capture.index_set_declaration): the same
        # canonical order after their writers on every leg. No declaration -> nothing registered.
        decl = sr.index_set_declaration(task_dir, meta)   # the declaration the capture made (facts)
        self.index_sets, self.index_set_hooked, self.index_set_unfired = decl, {}, {}
        self.index_set_state = {}
        if decl:
            self._index_set_handles, self.index_set_hooked = index_set_hooks(
                self.layer, getattr(self, "ctor_extras", None), decl, self.lc, unfired=self.index_set_unfired,
                state=self.index_set_state)
        specs, self.kv_configs = self.lc.vllm_kv_layer_configs(self.vllm_config)
        self.caches = None
        found = (self.lc.kv_cache_layers(self.layer, self.vllm_config.compilation_config.static_forward_context,
                                         names=set(specs)) if hasattr(self.lc, "kv_cache_layers") else [])
        if per_cache_mode(found):
            self.layer_name = self.attn = self.builder = None
            self.ref = ref
            self.init_caches(found, specs, self.kv_configs)
            _replay_framework_state(self.ref.get("framework"))
            self._profile_if_streams(ctor)
            return self
        if hasattr(self.lc, "find_kv_cache"):
            # The layer's KV cache by its registered name (static_forward_context: Attention.layer_name,
            # or the prefix of a cache module without one).
            self.layer_name, _, self.attn = self.lc.find_kv_cache(
                self.layer, self.vllm_config.compilation_config.static_forward_context, names=set(specs))
        else:  # a task pinned before the registry lookup
            _, self.attn = self.lc.find_attention(self.layer)
            self.layer_name = self.attn.layer_name if self.attn is not None else None
        self.builder = None
        # input_source prefix: the live reference was recorded with caches placed as the engine core places them
        # (prefix_live.Engine.alloc); this path's compact caches then follow the same layout (``planned_cache``).
        self.planned_kv = True
        # R5: a candidate leg of a Contract-built kernel (MK_KV_LAYOUT=contract) gets the Contract's layout: the plain
        # tensor, filled by logical block like any other (decode_kv / fresh_kv), so it holds the same KV; the native legs
        # (reference, native timing) keep the engine layout above.
        self.kv_contract = contract_kv_requested()
        if self.kv_contract:
            self.planned_kv = False
        if self.attn is not None:
            spec = specs[self.layer_name]
            self.builder = _fw().single_cache_builder(self.attn, spec, self.layer_name, self.vllm_config, self.device)
        self.ref = ref
        _replay_framework_state(self.ref.get("framework"))
        self._profile_if_streams(ctor)
        return self

    def _profile_if_streams(self, ctor):
        """``profile_run`` on the first captured step when the parent model supplied side streams."""
        if ctor_streams(ctor) and self.ref.get("steps"):
            self.profile_run(self.ref["steps"][0])

    def profile_run(self, step):
        """One eager call of the layer on ``step``'s captured args with NO attention metadata, as the worker's
        profile run (``_dummy_run(is_profile=True)``) makes before any CUDA-graph capture; nothing it computes
        is kept. A layer may fork onto its side streams only without dict metadata or inside a capture (ROCm
        ``enable_multi_stream_overlap``), so in the server the profile run is their first, eager use; without
        it the harness's first use of a side stream is inside its graph capture, where a library's lazy
        per-stream setup is not permitted (hipBLASLt: error 900 'operation not permitted when stream is
        capturing', then the capture hangs)."""
        import torch
        a = tree_map(list(step.get("args") or []), lambda t: t.to(self.device), torch)
        kw = tree_map(dict(step.get("kwargs") or {}), lambda t: t.to(self.device), torch)
        with torch.no_grad():
            with _fw().forward_context(None, self.vllm_config, num_tokens=step_num_tokens(step, torch)):
                self.layer(*a, **kw)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # -- several KV caches ----------------------------------------------------------------------

    def init_caches(self, found, specs, configs=None):
        """Per-cache replay state (``self.caches``: [CacheSlot]) for the layer's caches ``found`` (registry
        order), their specs and the capture's first-step records: one ``AttentionGroup`` + metadata builder
        per cache as the worker's ``init_attn_backend`` creates them, the KV-cache layout resolved as the
        engine core does. Refuses a cache the capture did not record, a captured cache the rebuilt layer
        lacks, and a backend that would split blocks into smaller kernel blocks. ``configs``: the layer configs of a
        vLLM that has them (``layer_capture.vllm_kv_layer_configs``)."""
        fw = _fw()
        recs = self.cache_records((self.ref["steps"][0].get("extra") or {}) if self.ref.get("steps") else {})
        names = [n for n, _, _ in found]
        if sorted(recs) != sorted(names):
            raise RuntimeError(f"KV caches of the rebuilt layer {names} != the captured ones {sorted(recs)}")
        self.kv_layout = self._kv_layout([m for _, _, m in found], [specs[n] for n in names],
                                         None if configs is None else [configs[n] for n in names])
        self.caches, workspace = [], None
        for gid, (name, path, m) in enumerate(found):
            spec = specs[name]
            cfg = None if configs is None else configs.get(name)
            geom = cache_geometry(recs[name], spec, self.lc.kv_uses_slot_mapping(spec, cfg))
            ring = self.lc.is_qsa_ring(m)
            if ring and not recs[name].get("circular"):
                raise ValueError(f"{name}: capture does not describe a QSA ring")
            group = fw.cache_group(m, name, spec, gid, self.vllm_config, self.device,
                                   create_builders=self.lc.create_group_builders,
                                   kv_cache_group_fn=lambda: self.lc.one_layer_kv_group(name, cfg))
            if getattr(group, "kernel_block_size", None) is not None:
                raise NotImplementedError(f"cache {name}: the backend splits its {spec.block_size}-token blocks into "
                                          f"{group.kernel_block_size}-token kernel blocks; not replayed per cache yet")
            workspace = fw.share_builder_workspace(group, workspace)   # one backend workspace between builders
            fmt = cache_kv_format(spec, geom["page_dtype"], self._platform_fp8)
            self.caches.append(CacheSlot(name, path, m, spec, group, geom, fmt, circular=ring))
        return self.caches

    @staticmethod
    def _platform_fp8():
        import torch
        from vllm.platforms import current_platform
        return "fp8_e4m3fnuz" if current_platform.fp8_dtype() == torch.float8_e4m3fnuz else "fp8_e4m3fn"

    def _kv_layout(self, modules, specs, configs=None):
        """The KV-cache layout the views use: the config's, else resolved as the engine core does from the
        layer's backends; None (plain tensors) on a vLLM without layouts (``layer_capture.vllm_resolve_kv_layout``)."""
        return self.lc.vllm_resolve_kv_layout(self.vllm_config, [m.get_attn_backend() for m in modules], specs,
                                              configs)

    def cache_records(self, extra):
        """{cache name: record} of a step (both capture formats, through ``layer_capture.kv_entries``)."""
        return {e.get("key"): e for e in self.lc.kv_entries(extra) if e.get("status") != "no_cache"}

    def _alloc(self, c, n_blocks):
        import torch
        return alloc_cache(c.spec, c.module, n_blocks, self.kv_layout, c.page_shape, c.page_dtype, torch,
                           self.device, c.name)

    def _tables(self, c, rows, scratch, n_logical, seq_lens, q=1):
        import torch
        bt = block_table(rows, scratch, n_logical, torch, self.device)
        slots = torch.tensor(token_slots(rows, seq_lens, c.block_size, c.uses_slot_mapping, q=q, circular=c.circular),
                             dtype=torch.int64, device=self.device)
        return bt, slots

    def _multi(self, bufs, tables, slots, seq_lens, q=1, accepted=None):
        import torch
        sl = torch.tensor([int(x) for x in seq_lens], dtype=torch.int32, device=self.device)
        if q == 1:
            return MultiKV(bufs, tables, slots, sl, (sl - 1).to(torch.int64))
        pos = torch.cat([torch.arange(int(L) - q, int(L), dtype=torch.int64) for L in seq_lens]).to(self.device)
        acc = torch.tensor([int(a) for a in accepted], dtype=torch.int32, device=self.device)
        return MultiKV(bufs, tables, slots, sl, pos, q=q, accepted=acc)

    @staticmethod
    def _spec_of(recs):
        return spec_of_records(recs)

    def run_kv(self, extras):
        """[MultiKV] for a run of consecutive captured decode steps (``extras``: their ``extra`` dicts; one
        step = an eager case): every cache planned once for the run (``plan_run``) in its own block size
        and seeded with the FIRST step's pages, so later steps read what the layer wrote in earlier ones."""
        recs = [self.cache_records(ex) for ex in extras]
        seqs = []
        for r in recs:
            per = {n: [int(kw["seq_len"]) for kw in r[n]["kv_window"]] for n in r}
            if len({tuple(v) for v in per.values()}) != 1:
                raise ValueError(f"caches of one step disagree on seq_lens: {per}")
            seqs.append(next(iter(per.values())))
        specs = [self._spec_of(r) for r in recs]     # (q, accepted) per step: a verify run, or (1, None)
        if len({q for q, _ in specs}) != 1:
            raise ValueError(f"a run mixes decode and verify steps (q {[q for q, _ in specs]})")
        q = specs[0][0]
        bufs, plans = {}, {}
        for c in self.caches:
            wins = [r[c.name]["kv_window"] for r in recs]
            if c.circular and q > 1:
                raise ValueError(f"{c.name}: a ring cache in a speculative-decode verify run (q {q}) is not supported")
            n_blocks, scratch, rows, n_logical = plan_run(wins, c.block_size,
                                                          span=q if q > 1 and c.geom.get("state") else None,
                                                          circular=c.circular)
            view, bound = self._alloc(c, n_blocks)
            for kw, (first, last, base) in zip(wins[0], rows):
                p = same_dtype(kw["pages"], bound).to(self.device)
                if c.circular and p.shape[0] != 1:
                    raise ValueError(f"{c.name}: expected exactly one captured ring page")
                bound[base:base + p.shape[0]].copy_(p)
            bufs[c.name], plans[c.name] = (view, bound), (rows, scratch, n_logical)
        out = []
        for sl, (q, acc) in zip(seqs, specs):
            tables, slots = {}, {}
            for c in self.caches:
                tables[c.name], slots[c.name] = self._tables(c, *plans[c.name], sl, q=q)
            out.append(self._multi(bufs, tables, slots, sl, q=q, accepted=acc))
        return out

    def fresh_multi_kv(self, seq_lens, n_max, recs, q=1, accepted=None):
        """A MultiKV laid out from position 0 for sequences that grow to ``n_max`` tokens: per cache,
        sequence i owns ``bps = ceil(n_max / block_size)`` compact blocks seeded with the first ``bps``
        pages (cycled) of the step records ``recs``'s window, a new cache per call (``fresh_kv``'s rule).
        ``q`` > 1: a verify batch (``accepted`` per sequence), a state cache's row the q = 1 + k state columns."""
        import torch
        bufs, tables, slots = {}, {}, {}
        for c in self.caches:
            if c.circular and q > 1:
                raise ValueError(f"{c.name}: a ring cache in a speculative-decode verify batch (q {q}) is not supported")
            bps = 1 if c.circular else (int(n_max) - 1) // c.block_size + 1
            stride = bps
            if q > 1 and c.geom.get("state"):
                bps = max(bps, int(q))
                stride = bps + 1        # one unused block after every verify state row (plan_run's span rule)
            w = len(seq_lens)
            # block 0 unused (vLLM's null block, see plan_run)
            rows = [(0, bps - 1, 1 + i * stride) for i in range(w)]
            view, bound = self._alloc(c, w * stride + 2)
            for i, kw in enumerate(recs[c.name]["kv_window"][:w]):
                p = kw["pages"]
                bound[1 + i * stride:1 + i * stride + bps].copy_(
                    same_dtype(p[torch.arange(bps) % p.shape[0]], bound).to(self.device))
            bufs[c.name] = (view, bound)
            tables[c.name], slots[c.name] = self._tables(c, rows, w * stride + 1, bps, seq_lens, q=q)
        return self._multi(bufs, tables, slots, seq_lens, q=q, accepted=accepted)

    def build_metadata(self, kv, graph=False):
        """{cache name: metadata} for ``kv``, one ``CommonAttentionMetadata`` per cache with what the worker
        passes for a decode batch (``attn_utils.build_attn_metadata``: positions, seq_lens_cpu_upper_bound,
        is_prefilling, req_idx, the token -> request map shared between caches), built by the cache's group
        (``build_metadata``, or ``build_metadata_for_cudagraph_capture`` when ``graph``): ``fw_vllm.decode_group_metadata``."""
        self._md_last = kv if not graph else None   # whose metadata the builders' persistent buffers hold
        return _fw().decode_group_metadata(self.caches, kv, self.device, graph=graph)

    def prepare_graph(self, kv):
        """Build ``kv``'s metadata the way the worker does before capturing a graph (once, outside the
        capture); a capturing ``forward`` uses it."""
        if isinstance(kv, MultiKV):
            kv.md_graph = self.build_metadata(kv, graph=True)
            if kv.q > 1:     # a verify batch: the capture build holds the placeholder (accepted q), the real values
                self.refresh_graph(kv)  # go into its tensors, as the server's FULL-graph buffers before a replay
        return kv

    def refresh_graph(self, kv):
        """Rewrite ``kv``'s captured metadata (``md_graph``) in place with a fresh build of ``kv`` as it is now (its
        ``accepted``, tables, seq_lens): what the server's builders copy into the persistent buffers the graph was
        captured on before each replay (``fw_vllm.copy_metadata``). A graph that read its metadata at capture instead
        of from those buffers replays stale values."""
        if kv.md_graph is None:
            raise RuntimeError("refresh_graph before prepare_graph")
        real = self.build_metadata(kv)
        _fw().copy_metadata(kv.md_graph, real)
        return kv

    def bind(self, kv):
        """Bind every cache of ``kv`` to its module (the registry holds the modules)."""
        for c in self.caches:
            bind_cache(c.module, kv.bufs[c.name][0])

    def forward_context(self, kv, num_tokens=None):
        """The forward context of one layer call on ``kv`` (DecodeKV, MultiKV or None): caches bound,
        metadata by registry name (a MultiKV's built now, outside a capture; its pre-capture build inside
        one), slot mappings by registry name; the call's token count for the index-set hooks (``call_tokens``:
        ``num_tokens``, else one per sequence)."""
        import torch
        fw = _fw()
        n = (kv.num_tokens if isinstance(kv, MultiKV) else int(kv.seq_lens.numel())) if kv is not None else 1
        self.call_tokens(num_tokens or n)
        if kv is None:
            return fw.forward_context(None, self.vllm_config, num_tokens=num_tokens or 1)
        if isinstance(kv, MultiKV):
            self.bind(kv)
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                md = kv.md_graph if kv.md_graph is not None else kv.md
                if md is None:
                    raise RuntimeError("multi-cache metadata must be built before a graph capture "
                                       "(LayerEnv.prepare_graph, or an eager warm-up call)")
            elif kv.reuse_md and kv.md is not None and getattr(self, "_md_last", None) is kv:
                md = kv.md          # a timing case, its build still the builders' last
            else:
                md = kv.md = self.build_metadata(kv)  # builders keep persistent buffers: rebuild per call
            return fw.forward_context(md, self.vllm_config, num_tokens=num_tokens or n, slot_mapping=dict(kv.slots))
        self.attn.kv_cache = kv.cache
        return fw.forward_context({self.layer_name: kv.md}, self.vllm_config, num_tokens=num_tokens or n,
                                  slot_mapping={self.layer_name: kv.slots})

    def call_tokens(self, n):
        """The token count of the next call for the index-set writer hooks (``index_set_hooks``). A layer
        call sets it itself (its pre-hook); a call of a part of the layer (a contract stage) does not run the
        layer's forward, so its forward context sets it here. Plain Python: safe under a graph capture."""
        st = getattr(self, "index_set_state", None)
        if st:
            st["n"] = max(1, int(n))
            st["fired"] = set()

    # -- attention metadata ------------------------------------------------------------------

    def metadata(self, seq_lens, bt, slots, max_seq_len=None):
        """The backend's metadata for a decode batch (one query token per sequence): ``fw_vllm.single_cache_metadata``."""
        return _fw().single_cache_metadata(self.builder, seq_lens, bt, slots, self.device, max_seq_len)

    def decode_kv(self, kv_windows, slot_offsets, block_size, page_shape, *, cache=None, pages=True):
        """A ``DecodeKV`` for one captured (or synthesized) decode batch.

        ``kv_windows``: per sequence ``{seq_len, first_block, block_ids, pages}`` as captured (pages
        may be None for a synthesized window); ``slot_offsets``: per sequence the write position
        inside its last block (``slot_mapping % block_size``); ``page_shape``: one block's shape
        after the block dim (e.g. ``[2, 16, 320]``). ``cache`` reuses a cache (sequence cases: seed
        once, later steps read what earlier steps wrote) and then ``pages=False``."""
        import torch
        n_blocks, scratch, rows = compact_blocks(kv_windows, block_size)
        if cache is None and getattr(self, "planned_kv", False):     # prefix (planned_cache)
            cache = self.planned_cache(n_blocks, page_shape, page_dtype(kv_windows, torch))
        if cache is None:
            cache = torch.zeros([n_blocks] + list(page_shape), dtype=page_dtype(kv_windows, torch),
                                device=self.device)
        if pages:
            for kw, (first, last, base) in zip(kv_windows, rows):
                if kw.get("pages") is not None:
                    p = same_dtype(kw["pages"], cache).to(self.device)
                    cache[base:base + p.shape[0]].copy_(p)
        seq_lens = torch.tensor([int(kw["seq_len"]) for kw in kv_windows], dtype=torch.int32, device=self.device)
        n_logical = max(last for _, last, _ in rows) + 1
        bt = block_table(rows, scratch, n_logical, torch, self.device)
        slots = torch.tensor([(base + last - first) * block_size + int(off)
                              for (first, last, base), off in zip(rows, slot_offsets)],
                             dtype=torch.int64, device=self.device)
        return DecodeKV(cache, self.metadata(seq_lens, bt, slots), slots, seq_lens)

    def _single_cache_plan(self):
        """(spec, layout) the server's engine core allocates this layer's cache with: the layer's spec after the
        model-wide KV-cache grouping (``get_global_kv_cache_groups``: e.g. ROCM_ATTN's ``customize_spec`` -- K and V
        as two head groups -- and a hybrid model's unified block size) and the layout resolved from the backend as
        the engine core resolves it. (None, None) on a vLLM without these APIs. Computed once."""
        if getattr(self, "_single_plan", None) is None:
            plan = (None, None)
            try:
                from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups  # noqa: F401
                from vllm.v1.kv_cache_interface import KVCacheTensor, compute_layout_strides, create_kv_cache_views  # noqa: F401
                importlib.import_module("vllm.v1.worker.gpu.attn_utils")   # vllm_kv_layer_configs' module
                have = True
            except ImportError:
                have = False
            if have and self.attn is not None:
                raw, configs = self.lc.vllm_kv_layer_configs(self.vllm_config)
                served = self.lc.vllm_served_kv(self.vllm_config, raw, configs) or {}
                spec = served[self.layer_name][0] if self.layer_name in served else None
                if spec is not None:
                    cfg = None
                    if configs is not None and self.layer_name in configs:
                        cfg = [dataclasses.replace(configs[self.layer_name], spec=spec)]
                    plan = (spec, self._kv_layout([self.attn], [spec], cfg))
            self._single_plan = plan
        return self._single_plan

    def planned_cache(self, n_blocks, page_shape, dtype):
        """A zeroed compact cache ``[n_blocks, *page_shape]`` of ``dtype`` for the single-cache path, placed as the
        server's engine core places a layer's cache (vLLM's ``create_kv_cache_views``: the served spec's page, the
        resolved layout; e.g. K/V-outermost for ROCM_ATTN), so the backend runs the kernel the server runs: a backend
        may pick its kernel by the cache's strides (ROCM_ATTN: the native HIP paged attention only for K/V-outermost
        blocks, ``has_native_kv_cache_layout``; a plain block-outermost tensor runs the Triton fallback, which rounds
        differently from the server's kernel -- the eager check then carries that kernel difference). Called only when
        ``planned_kv``: a live prefix reference (input_source prefix: recorded with the planned layout). A plain
        contiguous tensor when this vLLM has no layouts or the planned view is not the captured page shape / dtype."""
        import torch
        spec, layout = self._single_cache_plan()
        if spec is not None and layout is not None:
            # placed as the engine core's planner places one layer's tensor (prefix_live.Engine.alloc: the padded
            # page, the layout's layer / block strides)
            from vllm.v1.kv_cache_interface import KVCacheTensor, compute_layout_strides, create_kv_cache_views
            nb = int(n_blocks)
            page = int(spec.page_size_bytes)
            align = spec.get_block_stride_alignment() if hasattr(spec, "get_block_stride_alignment") else 1
            padded = -(-page // max(1, int(align))) * max(1, int(align))
            fixed_bs = padded if (layout.is_block_outermost or padded != page) else None
            lstride, bstride, *_ = compute_layout_strides(spec, nb, 1, layout,
                                                          fixed_strides=(None, fixed_bs, None, None, None))
            raw = torch.zeros(nb * padded, dtype=torch.int8, device=self.device)
            t = KVCacheTensor(size=nb * padded, layers=[self.layer_name], layer_stride=lstride, block_stride=bstride)
            view = create_kv_cache_views(raw, spec, nb, layout, t)[0]
            if list(view.shape) == [int(n_blocks)] + list(page_shape) and view.dtype == dtype:
                return view
        return torch.zeros([int(n_blocks)] + list(page_shape), dtype=dtype, device=self.device)

    def fresh_kv(self, seq_lens, block_size, page_shape, blocks_per_seq, *, cache=None, seed=None):
        """A ``DecodeKV`` laid out from position 0: sequence i owns compact blocks
        ``[i * blocks_per_seq, (i + 1) * blocks_per_seq)``. ``seed``: per sequence ``blocks_per_seq``
        pages copied into its blocks (a new cache); otherwise an empty cache, or ``cache`` reused so
        every entry the layer reads it wrote itself in an earlier step."""
        import torch
        w = len(seq_lens)
        if cache is None:
            dt = page_dtype([{"pages": p} for p in seed or []], torch)
            if getattr(self, "planned_kv", False):                   # prefix (planned_cache)
                cache = self.planned_cache(w * blocks_per_seq + 1, page_shape, dt)
            else:
                cache = torch.zeros([w * blocks_per_seq + 1] + list(page_shape), dtype=dt, device=self.device)
            for i, p in enumerate(seed or []):
                cache[i * blocks_per_seq:(i + 1) * blocks_per_seq].copy_(same_dtype(p, cache).to(self.device))
        bt = torch.arange(w * blocks_per_seq, dtype=torch.int32, device=self.device).view(w, blocks_per_seq)
        sl = torch.tensor([int(s) for s in seq_lens], dtype=torch.int32, device=self.device)
        slots = torch.tensor([(i * blocks_per_seq + (int(s) - 1) // block_size) * block_size + (int(s) - 1) % block_size
                              for i, s in enumerate(seq_lens)], dtype=torch.int64, device=self.device)
        return DecodeKV(cache, self.metadata(sl, bt, slots), slots, sl)

    # -- the call ----------------------------------------------------------------------------

    def forward(self, kv, *layer_args, **layer_kwargs):
        """One layer call inside the forward context.

        Eager calls get copies of the tensor arguments: vLLM decoder layers rewrite hidden/residual
        in place (fused add + RMSNorm) and return the residual buffer, so a case run twice, or a
        candidate that does not mutate its inputs the same way, would otherwise see different inputs
        than the native leg. Under CUDA-graph capture the static buffers are used as they are."""
        import torch
        if not torch.cuda.is_current_stream_capturing():
            layer_args = tuple(a.clone() if torch.is_tensor(a) else a for a in layer_args)
            layer_kwargs = {k: v.clone() if torch.is_tensor(v) else v for k, v in layer_kwargs.items()}
        if isinstance(kv, MultiKV):
            with torch.no_grad():
                with self.forward_context(kv):
                    return self.layer(*layer_args, **layer_kwargs)
        n = int(kv.seq_lens.numel()) if kv is not None else 1
        if kv is not None:
            self.attn.kv_cache = kv.cache
            md, slot = {self.layer_name: kv.md}, {self.layer_name: kv.slots}
        else:
            md, slot = None, None
        with torch.no_grad():
            with _fw().forward_context(md, self.vllm_config, num_tokens=n, slot_mapping=slot):
                return self.layer(*layer_args, **layer_kwargs)

    def capture_context(self):
        """The framework's graph-capture context, so the custom all-reduce registers its buffers
        as in the server. Return it from ``cases.capture_context()`` (``fw_vllm.graph_capture_context``)."""
        return _fw().graph_capture_context(self.device)

    def teardown(self):
        import torch.distributed as dist
        if dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
            dist.destroy_process_group()


# -- generic decoder-layer cases ---------------------------------------------------------------

def tree_map(x, fn, torch):
    """``fn`` on every tensor of a nested list / tuple / dict, the rest kept as is."""
    if torch.is_tensor(x):
        return fn(x)
    if isinstance(x, (list, tuple)):
        return type(x)(tree_map(v, fn, torch) for v in x)
    if isinstance(x, dict):
        return {k: tree_map(v, fn, torch) for k, v in x.items()}
    return x


def leaves(x, torch):
    """The tensors of a nested list / tuple / dict, in order."""
    out = []
    tree_map(x, out.append, torch)
    return out


FRESH_TOL_X = 4


def fresh_tol(meta):
    """The tol of the ``fresh_sequence`` steps: ``numerics.fresh_tol``, else
    ``min(derived, FRESH_TOL_X * layer_tol)``; None = the layer tol.

    A step a few tokens into a sequence reads a context of a few fp8 entries, so its output moves by
    whole fp8 codes where a long context averages them out: with the candidate's own K / V at the
    current position MiMo full_moe measured 0.01 - 0.046 at seq_len 1 - 66 against 0.013 on captured
    steps. A wrong write is ``kv_write_cases``'s to catch, in codes; this tol keeps the
    short-context read (masking, segments, block boundaries) from failing by noise alone."""
    n = (meta or {}).get("numerics") or {}
    if isinstance(n.get("fresh_tol"), (int, float)) and n["fresh_tol"] > 0:
        return float(n["fresh_tol"])
    # meta.tol is the tol every other case is judged at; numerics.layer_tol can be stale on a task
    # re-calibrated with --rerun-controls (contract_stage._margin_run writes meta.tol first).
    lt = (meta or {}).get("tol") or n.get("layer_tol")
    if not isinstance(lt, (int, float)) or lt <= 0:
        return None
    derived = (n.get("layer_tol_derivation") or {}).get("derived")
    t = FRESH_TOL_X * float(lt)
    return min(t, float(derived)) if isinstance(derived, (int, float)) and derived > 0 else t


def follows(prev, step, block_size):
    """``step`` is the decode step right after ``prev`` with the same compact KV layout: every
    sequence grew by one token, inside the same window blocks, so a cache seeded at ``prev`` is
    the cache of ``step`` once ``prev`` wrote its token."""
    a = (prev.get("extra") or {}).get("kv_window") or []
    b = (step.get("extra") or {}).get("kv_window") or []
    if not a or len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if int(y["seq_len"]) != int(x["seq_len"]) + 1 or int(y["first_block"]) != int(x["first_block"]):
            return False
        if (int(y["seq_len"]) - 1) // block_size != (int(x["seq_len"]) - 1) // block_size:
            return False
    return True


def spec_of_records(recs):
    """(q, accepted list) of a step's cache records (the state cache's ``spec_decode``), (1, None) for decode."""
    sp = next((r["spec_decode"] for r in recs.values() if isinstance(r, dict) and isinstance(r.get("spec_decode"), dict)),
              None)
    if sp is None:
        return 1, None
    acc = sp["num_accepted_tokens"]
    return int(sp["q"]), [int(a) for a in (acc.tolist() if hasattr(acc, "tolist") else acc)]


def fresh_accepted(t, reqs, q):
    """``num_accepted_tokens`` of fresh verify step t (1..) per request: request i reads state column
    (t - 1 + i) % q, so the steps cycle every column and the requests of one batch differ."""
    return [(int(t) - 1 + i) % int(q) + 1 for i in range(int(reqs))]


def replay_accepted(accs, chosen):
    """The accepted vectors the verify graph replay presents, the captured step's (``chosen``) first, then the other
    steps' distinct vectors (``accs``, in recorded order): every vector after the first differs from it."""
    out = [list(chosen)]
    for a in accs:
        if list(a) not in out:
            out.append(list(a))
    return out


def pick_replay_step(accs):
    """Index into ``accs`` (the accepted vectors of a sig's steps, recorded order) of the step a verify graph replay
    captures: the most distinct values across requests, then the fewest 1s (not the first step, whose rows all read
    column 0), then the earliest."""
    def key(i):
        a = list(accs[i])
        return (-len(set(a)), sum(1 for x in a if x == 1), i)
    return min(range(len(accs)), key=key)


def _rec_spec(recs):
    return next((r["spec_decode"] for r in recs.values() if isinstance(r.get("spec_decode"), dict)), None)


def follows_caches(prev, step):
    """``follows`` for a per-cache layer (``prev`` / ``step``: {cache name: record}): the same caches, every
    sequence grew by one token in every cache, and no cache's window starts before its earlier start.
    Block changes are fine: ``plan_run`` lays the compact blocks out for the whole run. Verify steps (a state cache's
    ``spec_decode``): both verify with the same q, and every sequence starts ``num_accepted`` tokens (the previous
    step's accepted drafts + its bonus token) after the previous step's start."""
    if not prev or set(prev) != set(step):
        return False
    sa, sb = _rec_spec(prev), _rec_spec(step)
    if (sa is None) != (sb is None) or (sa is not None and int(sa["q"]) != int(sb["q"])):
        return False
    acc = None
    if sb is not None:
        acc = sb["num_accepted_tokens"]
        acc = [int(x) for x in (acc.tolist() if hasattr(acc, "tolist") else acc)]
    for k in prev:
        a, b = prev[k].get("kv_window") or [], step[k].get("kv_window") or []
        if not a or len(a) != len(b):
            return False
        for i, (x, y) in enumerate(zip(a, b)):
            grow = 1 if acc is None else acc[i]
            if int(y["seq_len"]) != int(x["seq_len"]) + grow or int(y["first_block"]) < int(x["first_block"]):
                return False
    return True


def consecutive_run(steps, idxs, block_size, max_len, follow=None):
    """The first run of up to ``max_len`` steps among ``idxs`` that each follow the previous one
    (else the longest run). ``follow(prev_step, step)`` replaces ``follows`` (per-cache layers)."""
    best, cur = [], []
    for i in idxs:
        nxt = follow(steps[cur[-1]], steps[i]) if follow is not None and cur else \
            cur and follows(steps[cur[-1]], steps[i], block_size)
        cur = cur + [i] if cur and nxt else [i]
        if len(cur) > len(best):
            best = list(cur)
        if len(cur) >= max_len:
            break
    return best


class RouterTap:
    """Copies the router logits of the native layer into a persistent buffer (a forward hook on the gate
    module; under CUDA-graph capture the copy is recorded, so a replay refreshes it), for the
    k-th / (k+1)-th gap of ``layer_compare``. A layer whose gate is never called (a candidate kernel)
    leaves the buffer NaN. Off while timing, so the native graph has no extra copy.

    ``exchanged(rows, bnd)`` re-routes those tokens to their (k+1)-th choice instead of the k-th for the
    calls inside it (the alternative native output of a near tie): through the score-correction bias
    when the router has one (one token per call; the weights stay the un-biased scores), else by
    exchanging the two logits in the hook."""

    def __init__(self, layer, spec):
        self.spec, self.layer, self.buf, self.n, self.active = spec, layer, None, 0, False
        self.swap = None
        self.lc = _load(os.path.dirname(os.path.abspath(__file__)), "layer_compare")
        self.bias = layer.get_parameter(spec["bias"]) if spec.get("bias") else None
        self.grouped = bool(spec.get("n_group") and spec.get("topk_group")
                            and int(spec["topk_group"]) < int(spec["n_group"]))
        self.handle = layer.get_submodule(spec["module"]).register_forward_hook(self._hook)

    def _kw(self):
        s = self.spec
        return {"topk": int(s["topk"]), "scoring": s.get("scoring", "softmax"), "bias": self.bias,
                "n_group": int(s.get("n_group") or 0), "topk_group": int(s.get("topk_group") or 0)}

    def _hook(self, _mod, _inp, out):
        if self.swap is not None:
            rows, i_k, i_k1 = self.swap
            logits = out[0] if isinstance(out, (tuple, list)) else out
            x = self.lc.exchange_logits(logits.reshape(-1, logits.shape[-1]), rows, i_k, i_k1).view_as(logits)
            return (x,) + tuple(out[1:]) if isinstance(out, tuple) else [x] + list(out[1:]) \
                if isinstance(out, list) else x
        if not self.active:
            return
        import torch
        logits = out[0] if isinstance(out, (tuple, list)) else out
        logits = logits.reshape(-1, logits.shape[-1])
        if self.buf is None or self.buf.shape[0] < logits.shape[0] or self.buf.shape[1] != logits.shape[1]:
            self.buf = torch.full(tuple(logits.shape), float("nan"), dtype=torch.float32, device=logits.device)
        self.n = logits.shape[0]
        self.buf[:self.n].copy_(logits)

    def reset(self):
        if self.buf is not None:
            self.buf.fill_(float("nan"))

    def sync(self):
        """Every rank takes rank 0's logits: the near-tie decision (and the extra calls, which run the
        layer's collectives) must be the same on all of them."""
        import torch
        dist = torch.distributed
        if self.buf is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.broadcast(self.buf, src=0)

    def gaps(self, n, device):
        import torch
        if self.buf is None or self.n < n:
            return torch.full((n,), float("nan"), dtype=torch.float32, device=device)
        return self.lc.router_gaps(self.buf[:n], **self._kw()).to(device=device, dtype=torch.float32)

    def boundary(self, n):
        kw = self._kw()
        return self.lc.router_boundary(self.buf[:n], topk=kw.pop("topk"), **kw)

    @contextlib.contextmanager
    def exchanged(self, rows, bnd):
        import torch
        s_k, i_k, s_k1, i_k1 = bnd
        if self.bias is not None:
            (r,) = rows
            saved = self.bias.detach().clone()
            with torch.no_grad():
                self.bias.copy_(self.lc.exchange_bias(saved, s_k[r], i_k[r], s_k1[r], i_k1[r]))
            try:
                yield
            finally:
                with torch.no_grad():
                    self.bias.copy_(saved)
        else:
            self.swap = (rows, i_k, i_k1)
            try:
                yield
            finally:
                self.swap = None


class StreamTap:
    """Copies one output of the ``call``-th call of a submodule of the native layer into a persistent float32
    buffer (the stream a ``carried`` compare measures increments from: ``meta.compare.outputs[k].base``); under
    CUDA-graph capture the copy is recorded, so a replay refreshes it. ``fired`` is False when the call did not
    happen (a candidate that fused the submodule away): the caller then uses the paired input."""

    def __init__(self, layer, module, call, out):
        self.call, self.out = int(call), int(out)
        self.buf, self.calls, self.active, self.fired = None, 0, False, False
        self.handle = layer.get_submodule(module).register_forward_hook(self._hook)

    def _hook(self, _mod, _inp, out):
        if not self.active:
            return
        import torch
        n, self.calls = self.calls, self.calls + 1
        ts = leaves(out, torch)
        if n != self.call or self.out >= len(ts):
            return
        t = ts[self.out]
        if self.buf is None or tuple(self.buf.shape) != tuple(t.shape) or self.buf.device != t.device:
            self.buf = torch.empty(tuple(t.shape), dtype=torch.float32, device=t.device)
        self.buf.copy_(t)
        self.fired = True

    def start(self):
        self.calls, self.fired, self.active = 0, False, True

    def stop(self):
        self.active = False


def draw_carried(t, policy, rng, pool=None):
    """A fresh value for a carried float arg ``t`` under ``meta.io`` draw ``policy`` (freeze_layer.draw_policy):
    ``gauss``: N(0, 1) times ``t``'s RMS over its last dim (floor 1e-3); ``resample``: rows of ``pool`` (the
    captured values over all steps, rows = the leading dim) times exp(sigma N), renormalised along
    ``sum_dim`` to the rows' own sums. float32 on ``rng``'s device."""
    import torch
    dev = rng.device
    shape = tuple(t.shape)
    if policy.get("kind") == "resample" and pool is not None and t.dim() >= 1 and pool.shape[0]:
        idx = torch.randint(int(pool.shape[0]), (shape[0],), generator=rng, device=dev)
        rows = pool.to(dev)[idx]
        x = rows * torch.exp(float(policy.get("sigma", 0.1)) *
                             torch.randn(shape, generator=rng, device=dev, dtype=torch.float32))
        if policy.get("sum_dim") is not None:
            d = int(policy["sum_dim"])
            x = x / x.sum(d, keepdim=True).clamp_min(1e-30) * rows.sum(d, keepdim=True)
        return x
    x = torch.randn(shape, generator=rng, device=dev, dtype=torch.float32)
    tf = t.to(dev).float()
    prof = tf.pow(2).mean(-1, keepdim=True).sqrt() if tf.dim() >= 1 and tf.numel() else \
        torch.tensor(1.0, device=dev)
    return x * prof.clamp_min(1e-3)


# -- indexer top-k boundary ties ------------------------------------------------------------------
#
# A sparse-attention indexer picks, per query row, the k best of its scores with a per-row top-k kernel
# (vLLM ``torch.ops._C.top_k_per_row_decode`` / ``_prefill``, aiter ``top_k_per_row_decode`` / ``_prefill``).
# When the k-th and the (k+1)-th best score of a row are EQUAL, which of the tied entries the kernel keeps is
# decided by its run-time fill order, not by the inputs: the selected KV set -- and the layer output -- then
# differs from one process (or one call) to the next. A random / replay draw with such a row cannot judge any
# candidate (the native layer fails it against itself), so it is screened out like a router near tie
# (``DecoderCases.informative`` -> ``mp_harness._draw_picker`` redraws it at seed + k * 1000).
#
# The verdict is a function of the native scores alone and the scores are bitwise reproducible (the logits
# kernels reduce in a fixed order; checked run to run, REPORT), so it is decided once, deterministically, from
# the draw's own native call: no repeated runs. Threshold: exact equality (TOPK_TIE_REL = 0). Only an exact tie
# has a run-dependent outcome on the native side; a positive gap, however small, is ordered the same way by
# every run of the same kernel. ``topk_boundary`` takes a relative band for callers that want one.

TOPK_TIE_REL = 0.0
TOPK_NOTE_TIES = 8          # tie rows kept (with their scores) per draw for the seeds file / report

# (module, attribute, argument layout). ``decode``: (logits, next_n, seq_lens, out, rows, stride0, stride1, k);
# ``prefill``: (logits, row_starts, row_ends, out, rows, stride0, stride1, k); ``aiter_*``: aiter's, which adds
# ``values`` (prefill: 5th positional), ``stable`` and decode's ``row_starts``.
TOPK_OPS = (("torch.ops._C", "top_k_per_row_decode", "decode"),
            ("torch.ops._C", "top_k_per_row_prefill", "prefill"),
            ("aiter.ops.topk", "top_k_per_row_decode", "aiter_decode"),
            ("aiter.ops.topk", "top_k_per_row_prefill", "aiter_prefill"))

_TOPK = {"watch": None, "installed": {}}


def topk_boundary(scores, ends, k, starts=None, rel=TOPK_TIE_REL):
    """Per row of ``scores`` [rows, width] with valid columns [starts, ends) (``starts`` None: 0): the k-th and
    (k+1)-th best valid score and whether they tie. Returns a dict of [rows] tensors on ``scores``' device
    (no host sync): ``tie`` (bool), ``v_k``, ``v_k1`` (float32; NaN where the row has <= k valid entries),
    ``n`` (valid entries), ``n_above`` (> v_k), ``n_eq`` (== v_k), ``gap_ulps`` ((v_k - v_k1) in float32 ulps of
    v_k; inf for rows without a boundary). A row ties when it has more than k valid entries and
    ``v_k - v_k1 <= rel * max(|v_k|, |v_k1|)`` -- equality (including -inf == -inf: fewer than k finite scores,
    the kernel fills from the masked ones) for ``rel`` 0 -- or a valid score is NaN (no order at all)."""
    import torch
    x = scores.float()
    rows, width = x.shape
    dev = x.device
    ends = ends.reshape(-1).to(dev).long()[:rows]
    col = torch.arange(width, device=dev).unsqueeze(0)
    lo = starts.reshape(-1).to(dev).long()[:rows].unsqueeze(1) if starts is not None else torch.zeros_like(ends)[:, None]
    valid = (col >= lo) & (col < ends.unsqueeze(1))
    n = valid.sum(1)
    k = int(k)
    nan = torch.full((rows,), float("nan"), dtype=torch.float32, device=dev)
    if k <= 0 or k >= width or rows == 0:
        none = torch.zeros(rows, dtype=torch.bool, device=dev)
        return {"tie": none, "v_k": nan, "v_k1": nan.clone(), "n": n, "n_above": torch.zeros_like(n),
                "n_eq": torch.zeros_like(n), "gap_ulps": torch.full_like(nan, float("inf"))}
    has = n > k
    isnan = (valid & torch.isnan(x)).any(1)
    xm = torch.where(valid & ~torch.isnan(x), x, torch.tensor(float("-inf"), device=dev))
    top = xm.topk(k + 1, dim=1, sorted=True).values
    v_k, v_k1 = top[:, k - 1], top[:, k]
    eq = v_k1 == v_k
    if rel > 0:
        both = torch.isfinite(v_k) & torch.isfinite(v_k1)
        eq = eq | (both & ((v_k - v_k1) <= rel * torch.maximum(v_k.abs(), v_k1.abs())))
    tie = has & (eq | isnan)
    ulp = (torch.nextafter(v_k, torch.full_like(v_k, float("inf"))) - v_k)
    gap = torch.where(has & torch.isfinite(v_k) & torch.isfinite(v_k1), (v_k - v_k1) / ulp,
                      torch.where(has & eq, torch.zeros_like(v_k), torch.full_like(v_k, float("inf"))))
    n_above = (valid & (xm > v_k[:, None])).sum(1)
    n_eq = (valid & (xm == v_k[:, None])).sum(1)
    return {"tie": tie, "v_k": torch.where(has, v_k, nan), "v_k1": torch.where(has, v_k1, nan), "n": n,
            "n_above": n_above, "n_eq": n_eq, "gap_ulps": gap}


def _topk_args(layout, args, kwargs):
    """(logits [rows, width], starts | None, ends [rows], out, k, stable) of one top-k op call."""
    a = list(args)

    def get(i, name, default=None):
        return a[i] if i < len(a) else kwargs.get(name, default)

    logits, rows = get(0, "logits"), None
    if layout in ("decode", "aiter_decode"):
        next_n = int(get(1, "next_n", 1) or 1)
        seq_lens, out = get(2, "seqLens" if layout == "aiter_decode" else "seq_lens"), get(3, "indices")
        rows, k = int(get(4, "numRows", logits.shape[0])), get(7, "k", 2048)
        stable = bool(kwargs.get("stable", a[8] if layout == "aiter_decode" and len(a) > 8 else False))
        import torch
        r = torch.arange(rows, device=seq_lens.device)
        # row r of a request with next_n query rows sees its request's context up to its own position
        ends = seq_lens.reshape(-1).long()[r // next_n] - next_n + (r % next_n) + 1
        starts = kwargs.get("row_starts") if layout == "aiter_decode" else None
    else:
        starts, ends = get(1, "rowStarts"), get(2, "rowEnds")
        out = get(3, "indices")
        off = 1 if layout == "aiter_prefill" else 0        # aiter's ``values`` before numRows
        rows, k = int(get(4 + off, "numRows", logits.shape[0])), get(7 + off, "k", 2048)
        stable = bool(kwargs.get("stable", a[9] if layout == "aiter_prefill" and len(a) > 9 else False))
    return logits[:rows], starts, ends, out, int(k), stable


class TopkTieWatch:
    """Collects ``topk_boundary`` of every indexer top-k call made while it is the active watch (``watching``):
    small per-row tensors computed on the call's stream right after the kernel (no host sync inside the layer);
    ``note()`` syncs once and summarises. A ``stable`` call (aiter's smallest-index tie break: the selection is a
    function of the inputs) is counted but cannot tie. ``mismatch`` counts boundary rows where the kernel's own
    selection holds a score below v_k or an invalid column: the argument layout above is wrong for that op, and
    the note says so (its verdict is then not trusted to have seen the right row)."""

    def __init__(self, rel=TOPK_TIE_REL):
        self.rel = rel
        self.reset()

    def reset(self):
        self.calls, self.seconds = [], 0.0

    @contextlib.contextmanager
    def watching(self):
        prev, _TOPK["watch"] = _TOPK["watch"], self
        try:
            yield self
        finally:
            _TOPK["watch"] = prev

    def observe(self, name, layout, args, kwargs):
        import time
        import torch
        t0 = time.perf_counter()
        try:
            logits, starts, ends, out, k, stable = _topk_args(layout, args, kwargs)
            with torch.no_grad():
                b = topk_boundary(logits, ends, k, starts=starts, rel=self.rel)
                if stable:
                    b["tie"] = torch.zeros_like(b["tie"])
                b["mismatch"] = self._mismatch(logits, starts, ends, out, k, b)
        except Exception as exc:        # noqa: BLE001  an op whose arguments are not the layout above
            self.calls.append({"op": name, "error": f"{type(exc).__name__}: {exc}"[:200]})
            return
        self.calls.append({"op": name, "k": k, "stable": stable, "b": b})
        self.seconds += time.perf_counter() - t0

    @staticmethod
    def _mismatch(logits, starts, ends, out, k, b):
        """[rows] bool: a boundary row without a tie whose selection (``out[:, :k]``) is not exactly the k scores
        >= v_k among the valid columns (index -1 = none)."""
        import torch
        rows = logits.shape[0]
        if not torch.is_tensor(out) or out.dim() != 2 or out.shape[0] < rows or out.shape[1] < k:
            return torch.zeros(rows, dtype=torch.bool, device=logits.device)
        idx = out[:rows, :k].long().to(logits.device)
        lo = starts.reshape(-1)[:rows].to(logits.device).long() if starts is not None else None
        e = ends.reshape(-1)[:rows].to(logits.device).long()
        ok_idx = (idx >= 0) & (idx < logits.shape[1])
        if lo is not None:
            # prefill kernels may number the selection from the row start: accept either numbering
            rel_idx = idx + lo[:, None]
            in_abs = ok_idx & (idx >= lo[:, None]) & (idx < e[:, None])
            in_rel = (rel_idx >= lo[:, None]) & (rel_idx < e[:, None])
            idx = torch.where(in_abs.all(1, keepdim=True), idx, rel_idx)
            ok_idx = torch.where(in_abs.all(1, keepdim=True), in_abs, in_rel)
        else:
            ok_idx = ok_idx & (idx < e[:, None])
        vals = logits.float().gather(1, idx.clamp(0, logits.shape[1] - 1))
        good = ok_idx & (vals >= b["v_k"][:, None])
        boundary = (b["n"] > k) & ~b["tie"] & torch.isfinite(b["v_k"])
        return boundary & ~good.all(1)

    def note(self):
        """{calls, rows, ties: [{call, op, row, k, n, n_above, n_eq, v_k, v_k1}] (at most TOPK_NOTE_TIES),
        n_ties, min_gap_ulps (smallest boundary gap of the non-tie rows), mismatch_rows, errors, seconds}."""
        import time
        import torch
        t0 = time.perf_counter()
        ties, n_ties, rows, mism, gaps, errors = [], 0, 0, 0, [], []
        for i, c in enumerate(self.calls):
            if "error" in c:
                errors.append(c)
                continue
            b = {key: v.detach().cpu() for key, v in c["b"].items()}
            rows += int(b["tie"].numel())
            mism += int(b["mismatch"].sum())
            g = b["gap_ulps"][~b["tie"]]
            g = g[torch.isfinite(g)]
            if g.numel():
                gaps.append(float(g.min()))
            for r in b["tie"].nonzero().flatten().tolist():
                n_ties += 1
                if len(ties) < TOPK_NOTE_TIES:
                    ties.append({"call": i, "op": c["op"], "row": r, "k": c["k"], "n": int(b["n"][r]),
                                 "n_above": int(b["n_above"][r]), "n_eq": int(b["n_eq"][r]),
                                 "v_k": float(b["v_k"][r]), "v_k1": float(b["v_k1"][r])})
        seconds = self.seconds + time.perf_counter() - t0
        return {"calls": len(self.calls), "rows": rows, "n_ties": n_ties, "ties": ties,
                "min_gap_ulps": min(gaps) if gaps else None, "mismatch_rows": mism,
                "errors": errors[:4], "seconds": round(seconds, 6)}


def _topk_wrapper(orig, name, layout):
    def wrapper(*args, **kwargs):
        res = orig(*args, **kwargs)
        w = _TOPK["watch"]
        if w is not None:
            w.observe(name, layout, args, kwargs)
        return res
    wrapper._mk_topk_orig = orig
    wrapper.__name__ = getattr(orig, "__name__", name)
    wrapper.__doc__ = getattr(orig, "__doc__", None)
    return wrapper


def install_topk_hooks(ops=TOPK_OPS):
    """Wrap every top-k op of ``ops`` that this process has (module importable and attribute present) with a
    pass-through that reports to the active ``TopkTieWatch``. Idempotent; the wrappers stay for the life of
    the process (a getter that cached the op, e.g. vLLM's ``_aiter_topk``, may hold the wrapper: it only calls
    through when no watch is active). Returns the names wrapped."""
    import importlib
    done = []
    for mod_name, attr, layout in ops:
        name = f"{mod_name}.{attr}"
        try:
            if mod_name.startswith("torch.ops."):
                import torch
                mod = getattr(torch.ops, mod_name.split(".", 2)[2])
            else:
                mod = importlib.import_module(mod_name)
            orig = getattr(mod, attr)
        except Exception:               # noqa: BLE001  op / module absent in this build
            continue
        if getattr(orig, "_mk_topk_orig", None) is None:
            setattr(mod, attr, _topk_wrapper(orig, name, layout))
            _TOPK["installed"][name] = (mod, attr, orig)
        done.append(name)
    return done


def uninstall_topk_hooks():
    for name, (mod, attr, orig) in list(_TOPK["installed"].items()):
        try:
            setattr(mod, attr, orig)
        except Exception:               # noqa: BLE001
            pass
        _TOPK["installed"].pop(name, None)


SCREEN_REASONS = ("router_near_tie", "indexer_topk_tie")


class DecoderCases:
    """Every hook of a vLLM decode-layer task, from the capture alone.

    A case calls the layer with the args / kwargs it was recorded with (positions, hidden,
    residual or None, ...), on a compact KV cache seeded with the step's captured window pages and
    the backend's metadata for that batch. ``call`` takes ``(args, kwargs, kv)``.

    - eager: ``eager_per_sig`` captured steps per (width, context) sig, ``ref`` = captured output;
    - sequence: ``seq_steps`` consecutive captured steps with the same KV layout at the first sig
      that has them, the cache seeded once from the first step, so each later step reads the KV
      entries the layer itself wrote; then ``fresh_steps`` steps from an empty cache (positions
      0, 1, ..., fresh values, ``ref`` None), where every entry attention reads was written by the
      layer. On captured pages a wrong KV write touches one token of the context and stays below
      tol (MiMo: V written with a wrong value scale); here it is all of them;
    - timing: one case per sig;
    - random / independence: the floating-point args drawn fresh (same shape, dtype and RMS as the
      captured ones; integer args such as positions and ``None`` kept), on the captured pages;
    - replay: static buffers at the largest sig, ``replay_draws`` fresh-value draws, ``ref`` None
      (the candidate is judged against the native leg's recording).

    With ``meta.compare`` (form decoder_residual) the correctness checks call ``compare_call`` and the
    replay reads back the same extra outputs (``layer_compare``).

    With ``meta.io`` (freeze_layer.io_roles; the compare form ``carried``) the args have learned roles: only
    ``carried`` float args are redrawn, each by its draw policy (``draw_carried``), every other arg (token ids,
    positions, context floats) keeps its captured value, and ``fresh_sequence`` rewrites only the
    ``positions`` arg. Without ``meta.io`` (the classic decoder IO) all of this is as it always was.

    A layer replayed per cache (``LayerEnv.caches``: several KV caches, or one registered by prefix) gets
    the same hooks on ``MultiKV`` batches: every cache seeded from its own captured pages in its own block
    size, sequences over steps that follow in every cache (``follows_caches``, block changes allowed),
    ``fresh_len`` fresh steps, and the KV-write API per cache (``kv_format`` / ``kv_written`` /
    ``kv_values`` return {cache name: ...}; ``kv_caches`` lists the names).
    """

    def __init__(self, task_dir, *, target, prefix, contexts, widths, eager_per_sig=2, seq_steps=5,
                 min_seq_steps=4, fresh_steps=None, replay_draws=3, slack=8, verify=None):
        """``fresh_steps``: None = two block boundaries (2 * block_size + 2, below the sliding window);
        0 = none. ``verify`` ({k, reqs}: a task frozen with ``--spec-k``): target_verify sigs
        ``w{reqs * (k + 1)}_ctx{c}_q{k + 1}`` next to the decode ``widths`` (which may be empty)."""
        self.task, self.target, self.prefix = task_dir, target, prefix
        self.contexts, self.widths = [int(c) for c in contexts], [int(w) for w in widths]
        self.verify = dict(verify) if verify else None
        self.eager_per_sig, self.seq_steps, self.min_seq_steps = eager_per_sig, seq_steps, min_seq_steps
        self.fresh_steps = fresh_steps
        self.replay_draws, self.slack = replay_draws, slack
        self.draw_seeds = {}
        self.env = None
        self.compare = self.tap = self.io = None
        self.stream_taps = {}
        self.topk_watch = TopkTieWatch()
        self._screen = None         # (compare_call output, its TopkTieWatch.note) of the last compare_call
        self._screen_note = {}      # informative's verdict on it (screen_note)

    # -- runtime -------------------------------------------------------------------------------

    def setup(self, h, meta, rank, world):
        import importlib
        mod, cls = self.target.split(":")
        # Looked up at setup time: on the candidate leg the overlay has rebound the class.
        layer_cls = getattr(importlib.import_module(mod), cls)
        self.env = LayerEnv.build(self.task, meta, rank, world, layer_cls, prefix=self.prefix,
                                  engine=dict((meta.get("regime") or {}).get("engine") or {}))
        cmp = meta.get("compare") or {}
        self.compare = cmp if cmp.get("form") in ("decoder_residual", "carried") else None
        self.io = meta.get("io") if cmp.get("form") == "carried" else None
        self.tap = None
        if self.compare and self.compare.get("router"):
            try:
                self.tap = RouterTap(self.env.layer, self.compare["router"])
            except AttributeError:      # a candidate class without the native gate module
                self.tap = None
        self.stream_taps = self._stream_taps(self.env.layer)
        # indexer top-k boundary ties (TopkTieWatch): every top-k op this build has reports to the watch that
        # compare_call activates; a pass-through otherwise (timing, graph capture / replay, call)
        self.topk_ops = install_topk_hooks()

    def teardown(self):
        if self.env is not None:
            self.env.teardown()

    def call(self, args):
        a, kw, kv = args
        return self.env.forward(kv, *a, **kw)

    def _stream_in(self, a, kw):
        """float32 hidden + residual (residual None: hidden), before the call rewrites them."""
        c = self.compare
        def arg(i, name):
            return a[i] if i < len(a) else kw.get(name)
        hidden, residual = arg(int(c["hidden_arg"]), "hidden_states"), arg(int(c["residual_arg"]), "residual")
        return hidden.float() + residual.float() if residual is not None else hidden.float()

    @property
    def _carried(self):
        return bool(self.compare) and self.compare.get("form") == "carried"

    def _branch(self):
        """Index of the output the router's near-tie handling applies to (decoder_residual: 0)."""
        b = (self.compare or {}).get("branch")
        return int(b) if b is not None else 0

    def _inc_outputs(self):
        return [(k, o) for k, o in enumerate(self.compare["outputs"]) if o.get("rule") == "increment"]

    def _stream_taps(self, layer):
        """{output index: StreamTap} for the ``carried`` increment outputs whose base is a boundary output."""
        if not self._carried:
            return {}
        out = {}
        for k, o in self._inc_outputs():
            b = o.get("base") or {}
            if "module" in b:
                try:
                    out[k] = StreamTap(layer, b["module"], b.get("call", 0), b.get("out", 0))
                except AttributeError:      # the candidate has no such submodule: the paired input stands in
                    pass
        return out

    def _arg(self, a, kw, j):
        """Forward parameter ``j`` (``meta.io`` index) of a call's args / kwargs."""
        if j < len(a):
            return a[j]
        return kw.get(self.io["args"][j]["name"]) if self.io else None

    def _raw_bases(self, a, kw):
        """float32 copies of the paired inputs of the increment outputs, before the call rewrites them."""
        return {k: self._arg(a, kw, int(o["arg"])).float().clone() for k, o in self._inc_outputs()}

    def _bases(self, raw):
        """The base of every increment output, in order: the native fold's output where its tap fired, else the
        paired input."""
        return tuple(self.stream_taps[k].buf.clone() if k in self.stream_taps and self.stream_taps[k].fired
                     else raw[k] for k, _ in self._inc_outputs())

    def _gaps(self, s):
        import torch
        n = s.reshape(-1, s.shape[-1]).shape[0]
        if self.tap is None:
            return torch.full((n,), float("nan"), dtype=torch.float32, device=s.device)
        self.tap.sync()
        return self.tap.gaps(n, s.device)

    def _state_pages(self, kv):
        """{cache name: copy of the bound raw pages} of ``kv``'s state caches ({} without one). A state cache is
        not idempotent (a call applies its update to whatever state it reads), so a layer call that is not a
        step of the run must put the state back."""
        if not isinstance(kv, MultiKV):
            return {}
        return {c.name: kv.bufs[c.name][1].clone() for c in (getattr(self.env, "caches", None) or ())
                if c.geom.get("state") and c.name in kv.bufs}

    @staticmethod
    def _set_state_pages(kv, pages):
        for name, p in pages.items():
            kv.bufs[name][1].copy_(p)

    def _alt_branch(self, args, branch, gaps, pre=None):
        """The branch with each near-tie token routed to its (k+1)-th choice instead of the k-th (one
        extra call per token through the bias, one for all without); NaN rows elsewhere and where the
        exchange left the output unchanged (the backend did not see it). ``pre`` (``_state_pages`` before the
        step's own call): every extra call reads that state, as the step did; without it, the state the step
        left. Either way the state caches are left as the step's ONE call wrote them."""
        import torch
        n = gaps.numel()
        alt = torch.full_like(branch, float("nan")).reshape(n, -1)
        tie = float((self.compare.get("router") or {}).get("tie_rel") or 0.0)
        if self.tap is None or self.tap.grouped or tie <= 0 or self.tap.buf is None:
            return alt.view_as(branch)
        rows = (gaps < tie).nonzero().flatten().tolist()
        if not rows:
            return alt.view_as(branch)
        bnd = self.tap.boundary(n)
        kv = args[2] if len(args) > 2 else None
        post = self._state_pages(kv)        # the state after the step's one call
        for group in ([[r] for r in rows] if self.tap.bias is not None else [rows]):
            if post:
                self._set_state_pages(kv, pre if pre else post)
            try:
                with self.tap.exchanged(group, bnd):
                    o = leaves(self.call(args), torch)[self._branch()].reshape(n, -1)
            finally:
                if post:
                    self._set_state_pages(kv, post)
            alt[group] = o[group].to(alt.dtype)
        alt[(alt == branch.reshape(n, -1)).all(-1)] = float("nan")
        return alt.view_as(branch)

    def informative(self, out, with_alt=True):
        """False when this native ``compare_call`` output cannot judge a candidate: (a) the router's near-tie
        rule leaves every branch row uncompared (each row a near tie without a finite alternative branch): a
        draw that cannot see the branch at all; or (b) an indexer top-k call of that ``compare_call`` had a
        boundary tie (``TopkTieWatch``: k-th == (k+1)-th score in some row, so the selected KV set is not a
        function of the inputs). ``with_alt`` False: the comparison will have no alternative branch (graph
        replay), every near tie is skipped. The reasons go to ``screen_note``."""
        router_ok = self._router_informative(out, with_alt)
        topk = self._screen[1] if self._screen is not None and self._screen[0] is out else None
        reasons = ([] if router_ok else ["router_near_tie"]) + (["indexer_topk_tie"] if topk and topk["n_ties"] else [])
        self._screen_note = {"reasons": reasons, "topk": topk}
        return not reasons

    def screen_note(self):
        """The verdict of the last ``informative``: {reasons: [...] (``SCREEN_REASONS``), topk: the indexer
        top-k summary of that draw's native call (``TopkTieWatch.note``; None when no compare_call output was
        screened)}."""
        return dict(self._screen_note)

    def _router_informative(self, out, with_alt=True):
        """The router half of ``informative``. True without a router or a tie_rel."""
        import torch
        tie = float(((self.compare or {}).get("router") or {}).get("tie_rel") or 0.0)
        if tie <= 0:
            return True
        parts = leaves(out, torch)
        if self._carried:
            k = len(self.compare["outputs"]) + len(self._inc_outputs())
            if len(parts) < k + 2:
                return True
            branch, gap, alt = parts[self._branch()], parts[k], parts[k + 1]
        else:
            if len(parts) < 5:
                return True
            branch, gap, alt = parts[0], parts[3], parts[4]
        rows = gap.numel()
        if not rows or branch.numel() % rows:
            return True
        near = gap.float().reshape(-1) < tie
        fin = (alt.reshape(rows, -1).isfinite().all(-1) if with_alt and alt.numel() == branch.numel()
               else torch.zeros_like(near))
        return not bool((near & ~fin).all())

    def replay_draws_spec(self, h, meta):
        """The replay's fresh-value draws as eager inputs (same step, same seeds), for the native leg to
        screen with ``informative`` before the replay is built. ``with_alt``: the replay reads back an
        eager near-tie alternative branch (form decoder_residual; carried has none)."""
        sig, _, _, idxs = max(self.sigs(), key=lambda x: (x[1], x[2]))
        s = self.steps[idxs[0]]
        return {"sig": sig, "seeds": [200 + j for j in range(self.replay_draws)],
                "make_inputs": lambda rng, s=s: self.random_args(s, rng), "with_alt": not self._carried}

    def set_draw_seeds(self, replay=None):
        """{default replay seed: seed drawn instead} (the native leg's redraws); before ``replay``."""
        self.draw_seeds = {int(k): int(v) for k, v in (replay or {}).items()}

    def _replay_seed(self, j):
        return self.draw_seeds.get(200 + j, 200 + j)

    def compare_call(self, args):
        """``call`` for the correctness checks: with ``meta.compare`` the output gains the native side's
        ``stream_in``, router gaps and near-tie alternative branch (``layer_compare``). Timing and the
        independence check use ``call``. Every indexer top-k call made inside it is checked for a boundary tie
        (``TopkTieWatch``); ``informative`` reads the verdict for this output."""
        self.topk_watch.reset()
        with self.topk_watch.watching():
            out = self._compare_call(args)
        self._screen = (out, self.topk_watch.note())
        self.topk_watch.reset()
        return out

    def _compare_call(self, args):
        import torch
        if not self.compare:
            return self.call(args)
        if self._carried:
            return self._compare_call_carried(args)
        a, kw, kv = args
        s = self._stream_in(a, kw)
        pre = self._state_pages(kv)         # what this step reads (for the near-tie extra calls)
        if self.tap is not None:
            self.tap.reset()
            self.tap.active = True
        try:
            out = tuple(t.clone() for t in leaves(self.call(args), torch))
        finally:
            if self.tap is not None:
                self.tap.active = False
        gaps = self._gaps(s)
        return out + (s, gaps, self._alt_branch(args, out[0], gaps, **({"pre": pre} if pre else {})))

    def _compare_call_carried(self, args):
        """``compare_call`` of form ``carried``: outputs + the base of every increment output + (router gaps,
        near-tie alternative of the branch output) (``layer_compare.carried_err``)."""
        import torch
        a, kw, kv = args
        raw = self._raw_bases(a, kw)
        pre = self._state_pages(kv)         # what this step reads (for the near-tie extra calls)
        for t in self.stream_taps.values():
            t.start()
        if self.tap is not None:
            self.tap.reset()
            self.tap.active = True
        try:
            out = tuple(t.clone() for t in leaves(self.call(args), torch))
        finally:
            for t in self.stream_taps.values():
                t.stop()
            if self.tap is not None:
                self.tap.active = False
        bases = self._bases(raw)
        b = out[self._branch()]
        gaps = self._gaps(b)
        alt = self._alt_branch(args, b, gaps, **({"pre": pre} if pre else {})) if self.compare.get("router") else \
            torch.full_like(b, float("nan"))
        return out + bases + (gaps, alt)

    def capture_context(self):
        return self.env.capture_context()

    # -- captured steps ------------------------------------------------------------------------

    @property
    def _per_cache(self):
        """The layer is replayed per cache (``LayerEnv.caches``)."""
        return getattr(self.env, "caches", None) is not None

    @property
    def steps(self):
        return self.env.ref["steps"]

    def sigs(self):
        """[(sig, width, ctx, step indices)] for every width x context bucket; a verify task also every
        (requests, q) x context bucket, width = requests x q tokens, sig ``w{T}_ctx{c}_q{q}``."""
        out = []
        for w in self.widths:
            for c in self.contexts:
                idxs = steps_near(self.env.ref, c, slack=self.slack, width=w)
                if not idxs:
                    raise RuntimeError(f"no captured step at width {w}, context {c}")
                out.append((f"w{w}_ctx{c}", w, c, idxs))
        if self.verify:
            q = int(self.verify["k"]) + 1
            for r in self.verify.get("reqs") or []:
                for c in self.contexts:
                    idxs = steps_near(self.env.ref, c, slack=self.slack, width=int(r), q=q)
                    if not idxs:
                        raise RuntimeError(f"no captured verify step of {r} requests x q {q}, context {c}")
                    out.append((f"w{int(r) * q}_ctx{c}_q{q}", int(r) * q, c, idxs))
        return out

    def _run_sigs(self):
        """The sigs the sequence / fresh / kv_write checks take their run from, in order of preference: ``sigs()``;
        a verify task the verify sigs with the most requests first (then the smallest context), so the state writes
        of every request row r > 0 and per-request accepted counts are checked, not only a single-request batch."""
        sigs = self.sigs()
        if not self.verify:
            return sigs
        ver = sorted((x for x in sigs if self._sig_q(x[0]) > 1), key=lambda x: (-x[1], x[2]))
        return ver + [x for x in sigs if self._sig_q(x[0]) == 1]

    def _sig_q(self, sig):
        """q of a sig (``_q<Q>`` suffix of a verify sig), 1 for decode."""
        tail = str(sig).rsplit("_", 1)[-1]
        return int(tail[1:]) if self.verify and tail.startswith("q") and tail[1:].isdigit() else 1

    def _dev(self, x):
        import torch
        return tree_map(x, lambda t: t.to(self.env.device), torch)

    def kv(self, step, cache=None, pages=True):
        if self._per_cache:  # several caches: one MultiKV, seeded from the step's pages
            return self.env.run_kv([step.get("extra") or {}])[0]
        ex = step.get("extra") or {}
        kws = ex.get("kv_window")
        if not kws:
            return None
        if step_q(ex) > 1:
            raise NotImplementedError("a target_verify step of a single-cache layer: the verify replay is built for "
                                      "the per-cache path (LayerEnv.caches, e.g. a Mamba-style state cache) only")
        if int(ex.get("kv_block_dim", 0)) != 0:
            raise RuntimeError(f"kv_block_dim {ex.get('kv_block_dim')}: DecoderCases needs the block dim first")
        bs = int(ex["block_size"])
        slots = ex["slot_mapping"]
        offs = [int(slots[i]) % bs for i in range(len(kws))]
        return self.env.decode_kv(kws, offs, bs, list(kws[0]["pages"].shape[1:]), cache=cache, pages=pages)

    def args(self, step, kv=None):
        return (tuple(self._dev(list(step.get("args") or []))), self._dev(dict(step.get("kwargs") or {})),
                self.kv(step) if kv is None else kv)

    def random_args(self, step, rng, kv=None):
        """The step's args with every floating-point tensor redrawn from ``rng`` (with ``meta.io``: the carried
        float args only, ``_random_args_io``)."""
        import torch
        if self.io:
            return self._random_args_io(step, rng, kv)

        def draw(t):
            if not t.is_floating_point():
                return t.to(self.env.device)
            rms = float(t.float().pow(2).mean().sqrt()) if t.numel() else 1.0
            x = torch.randn(tuple(t.shape), generator=rng, device=rng.device, dtype=torch.float32)
            return (x * max(rms, 1e-3)).to(device=self.env.device, dtype=t.dtype)

        return (tuple(tree_map(list(step.get("args") or []), draw, torch)),
                tree_map(dict(step.get("kwargs") or {}), draw, torch),
                self.kv(step) if kv is None else kv)

    def _pool(self, j):
        """All captured values of carried arg ``j``, as rows of its leading dim (``resample`` draws)."""
        import torch
        cache = self.__dict__.setdefault("_pools", {})
        if j not in cache:
            name = self.io["args"][j]["name"]
            vals = []
            for s in self.steps:
                a = list(s.get("args") or [])
                t = a[j] if j < len(a) else (s.get("kwargs") or {}).get(name)
                if torch.is_tensor(t) and t.dim() >= 1:
                    vals.append(t.float().reshape(-1, *t.shape[1:]))
            shapes = {tuple(v.shape[1:]) for v in vals}
            cache[j] = torch.cat(vals) if vals and len(shapes) == 1 else None
        return cache[j]

    def _random_args_io(self, step, rng, kv):
        """``random_args`` under ``meta.io``: each carried float arg drawn by its policy (``draw_carried``),
        everything else as captured."""
        import torch
        roles = self.io["args"]
        a = list(step.get("args") or [])
        kw = dict(step.get("kwargs") or {})

        def draw(j, t):
            r = roles[j] if j < len(roles) else {}
            if not torch.is_tensor(t) or not t.is_floating_point() or r.get("role") != "carried":
                return tree_map(t, lambda x: x.to(self.env.device), torch)
            x = draw_carried(t, r.get("draw") or {}, rng, self._pool(j))
            return x.to(device=self.env.device, dtype=t.dtype)

        names = {r["name"]: r["index"] for r in roles}
        out_a = tuple(draw(j, t) for j, t in enumerate(a))
        out_kw = {k: draw(names[k], v) if k in names else tree_map(v, lambda x: x.to(self.env.device), torch)
                  for k, v in kw.items()}
        return out_a, out_kw, self.kv(step) if kv is None else kv

    def _positions_at(self, a, kw, pos):
        """(args, kwargs) with the ``positions`` arg (``meta.io``) set to ``pos``; every other arg as is."""
        import torch
        idx = {r["index"] for r in self.io["args"] if r.get("sub") == "positions"}
        names = {r["name"] for r in self.io["args"] if r.get("sub") == "positions"}
        fill = (lambda x: torch.full_like(x, pos) if torch.is_tensor(x) else x)
        return (tuple(fill(x) if j in idx else x for j, x in enumerate(a)),
                {k: fill(v) if k in names else v for k, v in kw.items()})

    def ref_out(self, step):
        return self._dev(step["out"])

    # -- hooks ---------------------------------------------------------------------------------

    def eager_cases(self, h, meta):
        out = []
        for sig, _, _, idxs in self.sigs():
            for i in idxs[:self.eager_per_sig]:
                s = self.steps[i]
                out.append({"sig": sig, "args": self.args(s), "ref": self.ref_out(s)})
        return out

    def _sequence_multi(self):
        """The captured run of a per-cache layer: consecutive steps (``follows_caches``), every cache planned
        for the whole run and seeded once from the first step."""
        recs = {}

        def rec(s):
            k = id(s)
            if k not in recs:
                recs[k] = self.env.cache_records(s.get("extra") or {})
            return recs[k]

        best = []
        for sig, _, _, idxs in self._run_sigs():
            run = consecutive_run(self.steps, idxs, None, self.seq_steps,
                                  follow=lambda a, b: follows_caches(rec(a), rec(b)))
            if len(run) >= self.min_seq_steps:
                best = run
                break
            best = max(best, run, key=len)
        if len(best) < self.min_seq_steps:
            raise RuntimeError(f"no {self.min_seq_steps} consecutive captured steps in every KV cache "
                               f"(longest {len(best)}); capture more --steps")
        kvs = self.env.run_kv([self.steps[i].get("extra") or {} for i in best])
        return [{"args": self.args(self.steps[i], kv), "ref": self.ref_out(self.steps[i])} for i, kv in zip(best, kvs)]

    def sequence_cases(self, h, meta):
        if self._per_cache:
            ftol = fresh_tol(meta)
            return self._sequence_multi() + [dict(c, tol=ftol) if ftol else c for c in self.fresh_sequence()]
        best = []
        for sig, _, _, idxs in self.sigs():
            bs = int(self.steps[idxs[0]]["extra"]["block_size"])
            run = consecutive_run(self.steps, idxs, bs, self.seq_steps)
            if len(run) >= self.min_seq_steps:
                best = run
                break
            best = max(best, run, key=len)
        if len(best) < self.min_seq_steps:
            raise RuntimeError(f"no {self.min_seq_steps} consecutive captured steps with one KV layout "
                               f"(longest {len(best)}); capture more --steps")
        out, cache = [], None
        for i in best:
            s = self.steps[i]
            kv = self.kv(s, cache=cache, pages=cache is None)
            cache = kv.cache
            out.append({"args": self.args(s, kv), "ref": self.ref_out(s)})
        ftol = fresh_tol(meta)
        return out + [dict(c, tol=ftol) if ftol else c for c in self.fresh_sequence()]

    def fresh_sequence(self, seed=300):
        """Decode steps 1..n at the start of a sequence (positions = seq_len - 1), fresh floating-point
        args. Each step gets its own cache whose blocks hold the captured window's first pages, so
        both legs read the same context and only the step's own token differs: an fp8 cache turns
        a bf16-level difference upstream of the write (another GEMM order) into whole-code flips,
        and a cache the candidate wrote at every position compounds them past tol. That the step
        writes its token right is ``kv_write_cases``'s check."""
        import torch
        idxs0 = self._run_sigs()[0][3]
        s = self.steps[idxs0[0]]
        if self._per_cache:
            if step_q(s.get("extra")) > 1 and len(idxs0) > 1:
                # a verify sig: its second step, whose pre-write state columns 0..k were all written by the first
                s = self.steps[idxs0[1]]
            return self._fresh_multi(s, seed)
        ex = s.get("extra") or {}
        kws = ex.get("kv_window")
        if not kws or self.fresh_steps == 0:
            return []
        bs, w = int(ex["block_size"]), len(kws)
        n = int(self.fresh_steps) if self.fresh_steps else 2 * bs + 2
        if int(ex.get("window") or 0) > 1:
            n = min(n, int(ex["window"]) - 1)
        bps = (n - 1) // bs + 1
        page_shape = list(kws[0]["pages"].shape[1:])
        pages = [kw["pages"][torch.arange(bps) % kw["pages"].shape[0]] for kw in kws]
        g = torch.Generator(device=self.env.device).manual_seed(seed)

        def at(x, pos):
            if torch.is_tensor(x) and not x.is_floating_point() and x.numel() == w:
                return torch.full_like(x, pos)
            return x

        out = []
        for t in range(1, n + 1):
            kv = self.env.fresh_kv([t] * w, bs, page_shape, bps, seed=pages)
            a, kw, _ = self.random_args(s, g, kv=kv)
            if self.io:
                a, kw = self._positions_at(a, kw, t - 1)
                out.append({"sig": f"fresh{t}", "args": (a, kw, kv), "ref": None})
                continue
            out.append({"sig": f"fresh{t}", "args": (tuple(at(x, t - 1) for x in a),
                                                     {k: at(v, t - 1) for k, v in kw.items()}, kv), "ref": None})
        return out

    def _fresh_multi(self, s, seed):
        """``fresh_sequence`` of a per-cache layer: every cache laid out from position 0 in its own block size
        (``fresh_multi_kv``), ``fresh_len`` steps unless ``fresh_steps`` says otherwise. A verify step ``s``: fresh
        verify steps (q tokens per sequence at positions t - 1 .. t + q - 2), ``num_accepted`` cycling 1 .. q, each
        on its own cache seeded from ``s``'s pre-write state columns."""
        import torch
        if self.fresh_steps == 0:
            return []
        recs = self.env.cache_records(s.get("extra") or {})
        w = len(next(iter(recs.values()))["kv_window"])
        n = int(self.fresh_steps) if self.fresh_steps else fresh_len([c.geom for c in self.env.caches])
        g = torch.Generator(device=self.env.device).manual_seed(seed)
        q, _ = spec_of_records(recs)
        if q > 1:
            return self._fresh_verify(s, recs, w, n, q, g)

        def at(x, pos):
            if torch.is_tensor(x) and not x.is_floating_point() and x.numel() == w:
                return torch.full_like(x, pos)
            return x

        out = []
        for t in range(1, n + 1):
            kv = self.env.fresh_multi_kv([t] * w, n, recs)
            a, kw, _ = self.random_args(s, g, kv=kv)
            if self.io:     # only the positions arg: token ids (hash routing) keep their captured values
                a, kw = self._positions_at(a, kw, t - 1)
                out.append({"sig": f"fresh{t}", "args": (a, kw, kv), "ref": None})
                continue
            out.append({"sig": f"fresh{t}", "args": (tuple(at(x, t - 1) for x in a),
                                                     {k: at(v, t - 1) for k, v in kw.items()}, kv), "ref": None})
        return out

    def _fresh_verify(self, s, recs, w, n, q, g):
        """The verify half of ``_fresh_multi``: step t (1..n) starts at position t - 1 (seq_len t - 1 + q), its
        positions arg per token, request i's accepted (t - 1 + i) % q + 1 (``fresh_accepted``: the steps read every
        state column and requests of one batch read different columns)."""
        import torch

        def at(x, start):
            if torch.is_tensor(x) and not x.is_floating_point() and x.numel() == w * q:
                return torch.arange(start, start + q, dtype=x.dtype, device=x.device).repeat(w).view_as(x)
            return x

        out = []
        for t in range(1, n + 1):
            acc = fresh_accepted(t, w, q)
            kv = self.env.fresh_multi_kv([t - 1 + q] * w, n + q, recs, q=q, accepted=acc)
            a, kw, _ = self.random_args(s, g, kv=kv)
            out.append({"sig": f"fresh{t}", "args": (tuple(at(x, t - 1) for x in a),
                                                     {k: at(v, t - 1) for k, v in kw.items()}, kv), "ref": None})
        return out

    def kv_caches(self):
        """The registry names of a per-cache layer's caches (None: one cache, the single-cache API)."""
        return [c.name for c in self.env.caches] if self._per_cache else None

    def kv_write_cases(self, h, meta):
        """The ``fresh_sequence`` steps again (own draws), for the KV-write check: after each call the
        whole cache is compared to the native leg's, entry by entry, in codes of the cache format."""
        out = self.fresh_sequence(seed=301)
        for c in out:
            c["seed"] = self.kv_values(c["args"][2])
        return out

    def kv_written(self, args, cache=None):
        """``(cache after the call, cache before it)`` as float32 values, for ``mp_harness.check_kv_write``. A
        per-cache layer: {cache name: values} (``cache``: that cache's only)."""
        v = self.kv_values(args[2])
        return v[cache] if cache is not None else v

    def kv_format(self):
        """The cache's element format for ``mp_harness.correct_kv_cache``: ``fp8_e4m3fnuz`` / ``fp8_e4m3fn`` / ``bf16``.
        A per-cache layer: {cache name: format} (``cache_kv_format``: also ``fp32`` and ``bytes:<dtype>``)."""
        import torch
        if self._per_cache:
            return {c.name: c.fmt for c in self.env.caches}
        dt = str(getattr(self.env.attn, "kv_cache_dtype", "auto"))
        if not dt.startswith("fp8"):
            return "bf16"
        from vllm.platforms import current_platform
        return "fp8_e4m3fnuz" if current_platform.fp8_dtype() == torch.float8_e4m3fnuz else "fp8_e4m3fn"

    def kv_values(self, kv):
        import torch
        if isinstance(kv, MultiKV):
            return {c.name: kv_values_of(kv.bufs[c.name][1], c.fmt, torch) for c in self.env.caches}
        fmt = self.kv_format()
        dt = {"bf16": torch.bfloat16, "fp8_e4m3fnuz": torch.float8_e4m3fnuz,
              "fp8_e4m3fn": torch.float8_e4m3fn}[fmt]
        return kv.cache.view(dt).float().clone()

    def timing_cases(self, h, meta):
        out = [{"sig": sig, "regime": "target_verify" if self._sig_q(sig) > 1 else "decode", "m": w,
                "args": self.args(self.steps[idxs[0]])} for sig, w, _, idxs in self.sigs()]
        if self._per_cache:  # a timing graph captures each case: its metadata built for that
            for c in out:
                self.env.prepare_graph(c["args"][2])
                c["args"][2].reuse_md = True   # eager timing: built at the first call, not in every sample
        return out

    def random_shapes(self, h, meta):
        return [{"sig": sig, "make_inputs": (lambda rng, s=self.steps[idxs[0]]: self.random_args(s, rng))}
                for sig, _, _, idxs in self.sigs()]

    def independence_pair(self, h, meta):
        import torch
        s = self.steps[self.sigs()[0][3][0]]
        draw = [self.random_args(s, torch.Generator(device=self.env.device).manual_seed(seed)) for seed in (11, 12)]
        return draw[0], draw[1]

    def replay(self, h, meta):
        """Capture once at the largest sig, replay fresh values through the same static buffers.
        The KV cache and its metadata stay those of the captured step (the backend metadata cannot be
        rebuilt between replays without re-tracing); only the floating-point args change."""
        import torch
        sig, _, _, idxs = max(self.sigs(), key=lambda x: (x[1], x[2]))
        accs = None
        if self._per_cache and self._sig_q(sig) > 1:
            # a verify sig: capture a step with mixed accepted counts (not the first, all 1), then replay it with the
            # accepted vectors of the sig's other steps rewritten into the captured metadata (refresh_graph), as the
            # server replays one graph for every step: a graph that froze the capture's values fails
            vecs = [spec_of_records(self.env.cache_records(self.steps[i].get("extra") or {}))[1] for i in idxs]
            j = pick_replay_step(vecs)
            idxs = [idxs[j]] + [i for n, i in enumerate(idxs) if n != j]
            accs = replay_accepted(vecs, vecs[j])
        s = self.steps[idxs[0]]
        s_args, s_kw, kv = self.args(s)
        if isinstance(kv, MultiKV):  # the metadata the graph replays, built once before its capture
            self.env.prepare_graph(kv)
        s_args, s_kw = tree_map(s_args, lambda t: t.clone(), torch), tree_map(s_kw, lambda t: t.clone(), torch)
        static_in = [t for t in leaves((s_args, s_kw), torch) if t.is_floating_point()]
        static_out = [torch.zeros_like(t) for t in leaves(self.ref_out(s), torch)]
        if self._carried:
            return self._replay_carried(sig, s, s_args, s_kw, kv, static_in, static_out, accs)
        stream = self._stream_in(s_args, s_kw).clone() if self.compare else None
        cur = {}

        def fill(case):
            cur["case"] = case
            self._set_replay_accepted(kv, case)     # a verify replay: this case's accepted counts
            cur["pre"] = self._state_pages(kv)      # the state this case's replay reads
            for dst, src in zip(static_in, case["_vals"]):
                dst.copy_(src)
            if self.tap is not None:
                self.tap.reset()

        def run():
            if stream is not None:
                stream.copy_(self._stream_in(s_args, s_kw))     # recorded before the layer rewrites them
            if self.tap is not None:
                self.tap.active = True
            try:
                outs = leaves(self.env.forward(kv, *s_args, **s_kw), torch)
            finally:
                if self.tap is not None:
                    self.tap.active = False
            if len(outs) != len(static_out):
                raise RuntimeError(f"layer returned {len(outs)} tensors, the capture {len(static_out)}")
            for dst, src in zip(static_out, outs):
                dst.copy_(src)

        def case_args():
            """The current case's args for an eager call (the replay rewrote the static inputs in place)."""
            a, kw = tree_map(s_args, lambda t: t.clone(), torch), tree_map(s_kw, lambda t: t.clone(), torch)
            for dst, src in zip([t for t in leaves((a, kw), torch) if t.is_floating_point()], cur["case"]["_vals"]):
                dst.copy_(src)
            return a, kw, kv

        def read_out():
            out = tuple(t.clone() for t in static_out)
            if stream is None:
                return out
            gaps = self._gaps(stream)
            pre = cur.get("pre")
            alt = self._alt_branch(case_args(), out[0], gaps, **({"pre": pre} if pre else {})) if "case" in cur else \
                torch.full_like(out[0], float("nan"))
            return out + (stream.clone(), gaps, alt)

        return {"fill": fill, "run": run, "read_out": read_out, "cases": self._replay_cases(s, sig, kv, accs),
                "capture_idx": 0}

    def _replay_cases(self, s, sig, kv, accs=None):
        """``replay_draws`` fresh draws of ``s``'s float args; a verify replay (``accs``: accepted vectors, the
        captured step's first) at least one case per vector, case j with ``accs[j % len]`` (``_acc``, sig suffix
        ``_acc<a0-a1-..>``)."""
        import torch
        cases = []
        for j in range(max(self.replay_draws, len(accs or []))):
            g = torch.Generator(device=self.env.device).manual_seed(self._replay_seed(j))
            a, kw, _ = self.random_args(s, g, kv=kv)
            acc = None if accs is None else accs[j % len(accs)]
            cases.append({"sig": sig if acc is None else f"{sig}_acc{'-'.join(map(str, acc))}",
                          "_vals": [t for t in leaves((a, kw), torch) if t.is_floating_point()], "ref": None,
                          **({} if acc is None else {"_acc": acc})})
        return cases

    def _set_replay_accepted(self, kv, case):
        """A verify replay case: ``kv``'s accepted counts := the case's, the captured metadata rewritten
        (``LayerEnv.refresh_graph``); nothing for any other case."""
        import torch
        if case.get("_acc") is not None:
            kv.accepted.copy_(torch.tensor(case["_acc"], dtype=kv.accepted.dtype, device=kv.accepted.device))
            self.env.refresh_graph(kv)

    def _replay_carried(self, sig, s, s_args, s_kw, kv, static_in, static_out, accs=None):
        """``replay`` of form ``carried``: the bases (paired inputs copied before the layer runs, fold outputs
        through their taps, both recorded in the graph) and the router gaps are read back with the outputs."""
        import torch
        raw = {k: t.clone() for k, t in self._raw_bases(s_args, s_kw).items()}

        def fill(case):
            self._set_replay_accepted(kv, case)
            for dst, src in zip(static_in, case["_vals"]):
                dst.copy_(src)
            if self.tap is not None:
                self.tap.reset()

        def run():
            for k, t in self._raw_bases(s_args, s_kw).items():
                raw[k].copy_(t)
            for t in self.stream_taps.values():
                t.start()
            if self.tap is not None:
                self.tap.active = True
            try:
                outs = leaves(self.env.forward(kv, *s_args, **s_kw), torch)
            finally:
                for t in self.stream_taps.values():
                    t.stop()
                if self.tap is not None:
                    self.tap.active = False
            if len(outs) != len(static_out):
                raise RuntimeError(f"layer returned {len(outs)} tensors, the capture {len(static_out)}")
            for dst, src in zip(static_out, outs):
                dst.copy_(src)

        def read_out():
            out = tuple(t.clone() for t in static_out)
            b = out[self._branch()]
            return out + self._bases(raw) + (self._gaps(b), torch.full_like(b, float("nan")))

        return {"fill": fill, "run": run, "read_out": read_out, "cases": self._replay_cases(s, sig, kv, accs),
                "capture_idx": 0}
