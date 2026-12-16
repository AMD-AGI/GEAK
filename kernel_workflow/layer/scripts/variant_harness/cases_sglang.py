"""Helpers for an SGLang decoder-layer ``cases.py`` (vendored into the task dir and pinned).

The SGLang counterpart of ``cases_vllm.py``, with the same external interface (``LayerEnv.build /
metadata / decode_kv / fresh_kv / forward / capture_context / teardown``, ``DecodeKV``, ``DecoderCases`` and
every hook of it), so ``freeze_layer.render_cases(cases_module="cases_sglang")`` writes the same thin
``cases.py`` and ``stage_cases.stage_cases_class("sglang")`` reuses the stage harness.

How one decode step of one layer is reproduced
----------------------------------------------
* The runtime is SGLang's own: ``publish`` the server args, ``init_parallel_runtime`` (distributed, TP
  groups, the aiter custom all-reduce), then a real ``TpModelWorker`` loading the task's pruned checkpoint
  (``load_format=auto``) on the model's config truncated to ``index + 2`` layers (``json_model_override_args``).
  The layer under test is ``model.model.layers[index]``; its successor exists so the layer's FFN all-reduce is
  deferred to the next layer exactly as in the deployed model (with ``index + 1`` layers the layer is the last
  one and SGLang completes the sum inside it). The KV pool, ``req_to_token``, the token allocator and the triton attention
  backend are the worker's (prefix-lite: ``prefix_live_sglang``).
* A step's call is recorded in the normalized form ``(positions, partial_in, residual_in) -> (branch_partial,
  residual_out)`` (``layer_capture_sglang``): ``forward`` wraps ``partial_in`` back into the
  ``OwedOutput`` the layer expects (``ResidualStream.from_handoff(UnreducedOutput(partial_in, tp_group),
  residual_in, PLAIN_ADD)``), so the layer itself runs the incoming all-reduce, and returns this rank's FFN
  partial and the residual stream after the layer.
* ``DecodeKV``: the step's tokens get rows from the worker's allocator and a ``req_to_token`` row; the
  captured K / V rows of the window are written into this layer's pool buffers; the decode ``ForwardBatch``
  is built as SGLang's decode graph runner builds it and its triton metadata (``init_forward_metadata``) is
  made once, outside any graph, and made self-contained (every tensor cloned: the backend's own index
  buffers are shared by every batch). ``forward`` installs it as ``backend.forward_metadata`` and only
  launches GPU work, so it is CUDA-graph capturable.

``compare_call`` (``meta.compare.form == decoder_residual``, layer_compare): the branch is this rank's FFN
partial; ``stream_in`` = all-reduce(partial_in) + residual_in, the residual stream the layer adds to, made with
one all-reduce on every rank of both legs.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import json
import os
import sys

_D = os.path.dirname(os.path.abspath(__file__))


def _load(task_dir, name):
    path = os.path.join(task_dir, f"{name}.py")
    key = f"_csg_{name}"
    if key in sys.modules and getattr(sys.modules[key], "__file__", None) == path:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


cv = _load(_D, "cases_vllm")          # generic helpers (steps_near, tree_map, leaves, fresh_tol, RouterTap)
lcs = _load(_D, "layer_capture_sglang")
steps_near, tree_map, leaves, fresh_tol, RouterTap = cv.steps_near, cv.tree_map, cv.leaves, cv.fresh_tol, cv.RouterTap

# Internal SGLang names read here (tests/test_frameworks_sglang_image.py asserts each exists).
SGLANG_READS = {
    "sglang.srt.server_args": ["ServerArgs"],
    "sglang.srt.runtime_context": ["publish", "SpawnRanks", "get_model"],
    "sglang.srt.distributed.bootstrap": ["init_parallel_runtime"],
    "sglang.srt.distributed": ["get_tp_group"],
    "sglang.srt.distributed.parallel_state": ["graph_capture", "GroupCoordinator.all_reduce"],
    "sglang.srt.managers.tp_worker": ["TpModelWorker.alloc_memory_pool", "TpModelWorker.init_attention_backends"],
    "sglang.srt.model_executor.model_runner": ["ModelRunner.account_preloaded_weights"],
    "sglang.srt.model_executor.forward_batch_info": ["ForwardBatch", "ForwardMode.DECODE"],
    "sglang.srt.model_executor.forward_context": ["ForwardContext", "forward_context"],
    "sglang.srt.layers.layer_boundary.residual.stream": ["ResidualStream.from_handoff"],
    "sglang.srt.layers.layer_boundary.output": ["UnreducedOutput"],
    "sglang.srt.layers.layer_boundary.residual.add_norm": ["PLAIN_ADD"],
    # the per-forward scratch a DSA decoder layer takes (DeepseekV2Model.forward builds it; optional probe: a layer
    # whose forward has no zero_allocator parameter never needs it)
    "sglang.srt.utils.common": [("BumpAllocator", None)],
    "sglang.srt.layers.layer_boundary.factories": ["layer_stack", "_handed_off"],
    "sglang.srt.model_loader.loader": ["_modules_with_quant_method"],
    "sglang.srt.layers.attention.triton_backend": ["TritonAttnBackend.init_forward_metadata",
                                                   "TritonAttnBackend.forward_decode"],
}


def _sibling(name):
    """``<name>.py`` next to this file, by path (tasks vendor flat files; ``ut_contract.load_sibling``)."""
    path = os.path.realpath(os.path.join(_D, "ut_contract.py"))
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
    return uc if name == "ut_contract" else uc.load_sibling(name, __file__)


# The harness worker's ServerArgs (eager switches, field set, deployed engine kwargs) is SGLang-interface code: it
# lives in the SGLang shim fw_sglang.py (fw_port B; cap ``eager_field``); the names below are delegations.
_fs = _sibling("fw_sglang")
# ServerArgs fields of the deployed engine that the harness sets itself.
_ENGINE_DROP = _fs.ENGINE_DROP
_SUBKEYS = ("text_config", "language_config", "llm_config")
HARNESS_REQ_ROWS = 256        # request slots of the harness worker (one per decode batch row it builds)


# ServerArgs as server_args_fields / eager_kwargs probe it (format: framework_reads.py; newest first, a trailing None =
# optional, a leading ... = the code prefers the oldest that resolves): the field set from a msgspec Struct or a
# dataclass (neither: nothing is filtered), and the eager switch (the global field while it exists, as before; the
# per-phase pair where it is gone).
SGLANG_READS_SERVER_ARGS = {
    "sglang.srt.server_args": [("ServerArgs.__struct_fields__", "ServerArgs.__dataclass_fields__", None),
                               (..., "ServerArgs.disable_decode_cuda_graph", "ServerArgs.disable_cuda_graph"),
                               (..., "ServerArgs.disable_prefill_cuda_graph", "ServerArgs.disable_cuda_graph")],
}


def server_args_fields(cls):
    """``fw_sglang.server_args_field_set``: the constructor field names of SGLang's ``ServerArgs`` (dataclass or
    msgspec Struct), or None when neither tells."""
    return _fs.server_args_field_set(cls)


def eager_kwargs(fields):
    """``fw_sglang.eager_kwargs`` (cap ``eager_field``): the ``ServerArgs`` kwargs of an eager worker."""
    return _fs.eager_kwargs(fields)


def server_args_kwargs(fields, engine, harness):
    """``fw_sglang.server_args_kwargs``: (kwargs, dropped) of the harness worker's ``ServerArgs``."""
    return _fs.server_args_kwargs(fields, engine, harness, drop=_ENGINE_DROP)


def truncated_config(cfg, k):
    """``json_model_override_args`` that cut ``cfg`` to ``k`` layers: ``num_hidden_layers = k`` and every
    per-layer list (length ``num_hidden_layers``) truncated, in the config and its text sub-config."""
    over = {}
    for key, d in [("", cfg)] + [(s, cfg[s]) for s in _SUBKEYS if isinstance(cfg.get(s), dict)]:
        n = d.get("num_hidden_layers")
        if not isinstance(n, int):
            continue
        if k > n:
            raise ValueError(f"cannot keep {k} > num_hidden_layers {n} layers")
        sub = {"num_hidden_layers": k}
        for name, v in d.items():
            if isinstance(v, list) and len(v) == n:
                sub[name] = v[:k]
        if key:
            over[key] = sub
        else:
            over.update(sub)
    return over


def _task_meta(task_dir):
    try:
        with open(os.path.join(task_dir, "meta.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _load_near(task_dir, name):
    """A module vendored in the task, else the one next to this file (development tools on a scripts dir)."""
    return _load(task_dir if os.path.isfile(os.path.join(task_dir, f"{name}.py")) else _D, name)


def target_of(meta):
    """``module:Class`` of the layer under test from ``meta`` (``candidate_bind.target`` / ``target_callable``)."""
    t = ((meta or {}).get("candidate_bind") or {}).get("target") or str((meta or {}).get("target_callable") or "")
    return t[:-len(".forward")] if t.endswith(".forward") else t


def native_class(target, layer_cls=None):
    """The NATIVE class of ``module:Class``: the class bound there, or -- under a candidate / control overlay that
    rebound it -- the class of that module and name in its MRO (or in ``layer_cls``'s); ``layer_cls`` itself
    when ``target`` names nothing importable (None without either)."""
    import importlib
    mod_name, _, cls_name = str(target or "").partition(":")
    cands = []
    if mod_name and cls_name:
        try:
            cands += list(getattr(getattr(importlib.import_module(mod_name), cls_name), "__mro__", ()))
        except (ImportError, AttributeError):
            pass
    cands += list(getattr(layer_cls, "__mro__", ()))
    for c in cands:
        if c.__module__ == mod_name and c.__qualname__ == cls_name:
            return c
    return layer_cls


# SGLang's KV-pool sizing refusal that is a full GPU (fw_sglang, fw_port B phase 2; delegations).
NO_KV_MEMORY = _fs.NO_KV_MEMORY


def alloc_memory_pool(worker, torch):
    """``fw_sglang.alloc_memory_pool``: ``worker.alloc_memory_pool()``, SGLang's "no GPU memory left for the KV cache"
    refusal re-raised as the CUDA out-of-memory error it is."""
    return _fs.alloc_memory_pool(worker, torch)


# SGLang's own indexer top-k ops for the tie screen (cases_vllm.TopkTieWatch; layouts in cases_vllm._topk_args). The DSA
# decode top-k (SGLANG_OPT_USE_TOPK_V2) is called by name inside DSATopKBackend.topk_transform: the module attribute is
# the hook point.
SGL_TOPK_OPS = (("sglang.srt.layers.attention.dsa.dsa_topk_backend", "_topk_transform_v2_paged", "sgl_paged_v2"),)

# The layout of SGL_TOPK_OPS, read by cases_vllm.TopkTieWatch through cases_vllm._topk_args: installed here as a
# wrapper of the vendored (pinned, unchanged) cases_vllm function, every other layout delegated to it.
_CV_TOPK_ARGS = cv._topk_args


def _sgl_topk_args(layout, args, kwargs):
    """``sgl_paged_v2``: (logits, lengths, topk, attn_metadata), a fused top-k + page-table transform: row r selects
    among logits[r, :lengths[r]]; its output holds physical KV slots (page-table transformed), not columns, so it is
    not returned for the selection check, and the kernel's tie break is not documented as index-stable."""
    if layout != "sgl_paged_v2":
        return _CV_TOPK_ARGS(layout, args, kwargs)
    a = list(args)

    def get(i, name, default=None):
        return a[i] if i < len(a) else kwargs.get(name, default)
    return get(0, "logits"), None, get(1, "lengths"), None, int(get(2, "topk", 2048)), False


def install_sgl_topk_hooks():
    """cases_vllm.install_topk_hooks over its TOPK_OPS plus SGL_TOPK_OPS, with the sgl layout understood."""
    cv._topk_args = _sgl_topk_args
    return cv.install_topk_hooks(cv.TOPK_OPS + SGL_TOPK_OPS)


def refuse_multi_kv(ref):
    """A reference whose capture refused a multi-KV-cache layer (``layer_capture_sglang.find_attention``'s error
    recorded in a step's ``extra._error``): refused here too, with the capture's reason."""
    for i, st in enumerate((ref or {}).get("steps") or []):
        err = str(((st or {}).get("extra") or {}).get("_error") or "")
        if lcs.MULTI_KV in err or lcs.INDEX_K in err:
            raise NotImplementedError(f"cases_sglang: captured step {i}: {err}")


def _own(obj, torch, depth=0):
    """A copy of a metadata object whose tensors are this object's own (cloned), recursively through
    dataclass / msgspec / plain objects, dicts, lists and tuples (depth 3)."""
    if torch.is_tensor(obj):
        return obj.clone()
    if depth > 3 or obj is None or isinstance(obj, (int, float, bool, str)):
        return obj
    if isinstance(obj, dict):
        return {k: _own(v, torch, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_own(v, torch, depth + 1) for v in obj)
    try:
        new = copy.copy(obj)
    except Exception:
        return obj
    fields = getattr(type(obj), "__struct_fields__", None) or list(getattr(obj, "__dict__", {}) or {})
    for f in list(fields) + [s for s in getattr(type(obj), "__slots__", ()) if s not in fields]:
        try:
            v = getattr(obj, f)
        except AttributeError:
            continue
        nv = _own(v, torch, depth + 1)
        if nv is not v:
            try:
                setattr(new, f, nv)
            except (AttributeError, TypeError):
                object.__setattr__(new, f, nv)
    return new


def sglang_postprocess(layer):
    """SGLang's post-load weight processing (``DefaultModelLoader.postprocess_weights``) on a freshly built
    layer, so the objects and formats it creates (e.g. MXFP4 experts dequantized to fp8 block 128 and
    re-registered, KV scale floats) exist before the captured tensors are restored into them. The fresh
    parameters hold uninitialized memory: scales are set to 1 and quantized payloads to 0 first, so the
    processing sees finite values (everything is overwritten by the restore)."""
    import torch
    from sglang.srt.model_loader.loader import _modules_with_quant_method
    with torch.no_grad():
        for n, p in layer.named_parameters():
            if p.dtype.is_floating_point:
                if "scale" in n and not n.endswith(("k_scale", "v_scale")):
                    p.fill_(1.0)
                elif p.element_size() == 1:
                    p.zero_()
            elif p.dtype in (torch.int8, torch.uint8):
                p.zero_()
    for module, qm in _modules_with_quant_method(layer):
        qm.process_weights_after_loading(module)


def _forward_extras(layer, runner):
    """{forward parameter: factory} of the per-forward scratch the model passes a decoder layer whose ``forward``
    takes it (capability probe on the signature): ``zero_allocator`` (``BumpAllocator(2 * num_layers, fp32)``, as
    ``DeepseekV2Model.forward`` builds it per forward; a new one per call -- under a graph capture its zero fill is
    captured, so every replay starts from zeros, as the served graph does) and ``gemm_output_zero_allocator``
    (the model's ``gemm_output_zero_allocator_size``, None when it has none, as the model passes)."""
    names = set(lcs.forward_param_names(type(layer)) or ())
    out = {}
    if "zero_allocator" not in names and "gemm_output_zero_allocator" not in names:
        return out
    import torch
    from sglang.srt.utils.common import BumpAllocator
    model = getattr(getattr(runner, "model", None), "model", None)
    cfg = runner.model_config.hf_config
    n = int(getattr(cfg, "num_hidden_layers", 1) or 1)
    dev = next(iter(layer.parameters())).device
    if "zero_allocator" in names:
        out["zero_allocator"] = lambda: BumpAllocator(buffer_size=2 * n, dtype=torch.float32, device=dev)
    if "gemm_output_zero_allocator" in names:
        size = int(getattr(model, "gemm_output_zero_allocator_size", 0) or 0)
        out["gemm_output_zero_allocator"] = ((lambda: BumpAllocator(buffer_size=size, dtype=torch.float32, device=dev))
                                             if size > 0 else (lambda: None))
    return out


class DecodeKV:
    """A decode batch on the worker's KV pool: its tokens' rows, the ``ForwardBatch`` and the backend
    metadata built for it.

    ``slots``: per row, the pool row this layer writes the current token to (``out_cache_loc``, translated
    for a sliding-window layer); ``kv_buffers``: this layer's K and V pool buffers as bytes (what a stage
    writes; ``stage_cases.KVSlotSplit``); ``k_cache`` / ``v_cache``: the same as the KV dtype;
    ``req_to_token`` / ``req_pool_indices`` / ``seq_lens`` / ``positions``: what a kernel addresses the
    context with; ``token_ids`` / ``rows``: per sequence the full-pool ids of positions ``0..seq_len-1``
    and this layer's rows of them; ``cache`` is None (there is no single packed cache)."""

    def __init__(self, env, fb, token_ids, rows, req_rows, seq_lens, slots):
        self.env, self.fb = env, fb
        self.token_ids, self.rows, self.req_rows = token_ids, rows, req_rows
        self.seq_lens, self.slots = seq_lens, slots
        self.md = None
        self.cache = None
        self.k_cache, self.v_cache = env.k_buffer, env.v_buffer
        self.kv_buffers = (env.k_bytes, env.v_bytes)
        self.req_to_token = env.r2t.req_to_token
        self.req_pool_indices = fb.req_pool_indices
        self.positions = fb.positions
        # int32 copies made once here (outside any graph), for kernels that index with 32-bit lengths / rows
        self.seq_lens_i32 = fb.seq_lens.to(__import__("torch").int32)
        self.req_pool_indices_i32 = fb.req_pool_indices.to(__import__("torch").int32)
        self.swa_mapping = env.swa_mapping if env.is_swa else None


# LayerEnv.teardown: SGLang's own model-parallel teardown where it has one (optional probe; else only
# torch.distributed's).
SGLANG_READS_TEARDOWN = {
    "sglang.srt.distributed.parallel_state": [("destroy_model_parallel", None),
                                              ("destroy_distributed_environment", None)],
}


class LayerEnv:
    """One TP worker's SGLang runtime around a single decoder layer."""

    @classmethod
    def build(cls, task_dir, meta, rank, world, layer_cls=None, *, prefix="", engine=None, model=None,
              default_dtype="bfloat16", index=None, max_total_tokens=None, generate=False,
              need_ref=True):
        """``engine``: the deployed server's ServerArgs kwargs (``meta.regime.engine``); ``model`` is not used
        (the task's pinned pruned checkpoint is loaded).

        UT-lite, ``input_source: prefix`` (U11, ``prefix_live_sglang``): no ``reference_io`` / ``layer_weights`` tensor
        is read. The worker loads the task's pruned CHECKPOINT (``load_format=auto``: SGLang's own loader and post-
        processing; the pin facts/checkpoint.json is checked first); the reference is synth_ref's cache, or -- on a
        generator process (``synth_ref build``, ``MK_UT_LITE_GENERATE=1``) -- generated here by the worker's own model
        (seeded tokens prefilled through layers 0..L, decode steps recorded on layer L) before any candidate layer
        exists; a candidate class gets the checkpoint layer's tensors in memory. Any other ``input_source`` is
        refused. ``generate``: the generator path without a cache (prefix_live_sglang's development tools);
        ``need_ref`` False: no reference at all (a weights-only build: ``prefix_live_sglang.fetch_weights``)."""
        import torch
        self = cls()
        self.task, self.rank, self.world = task_dir, rank, world
        self.lc = lcs.lc        # the layer_capture module layer_capture_sglang configured (deep-walk filter)
        self.lcs, self.cv = lcs, cv
        # the layer task's own meta (a stage task builds the layer with its own meta), as cases_vllm
        lmeta = _task_meta(task_dir) or dict(meta or {})
        gen, self.prefix_info = bool(generate), None
        lmode = lmeta.get("ut_mode") or (meta or {}).get("ut_mode") or "dump"
        if str(lmode) != "lite":
            raise NotImplementedError(
                f"{task_dir}: meta.ut_mode is {lmode}, not lite: freeze this layer with --ut-mode lite --input-source "
                "prefix (ut_mode dump: use the development tree, monokernel_workflow_ut-lite)")
        sr = _load(task_dir, "synth_ref")
        if sr.input_source(task_dir) != "prefix":
            raise NotImplementedError(
                "UT-lite input_source capture is not supported for SGLang layers: freeze this layer with "
                "--ut-mode lite --input-source prefix (capture: use the development tree, monokernel_workflow_ut-lite)")
        local = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local)
        self.device = torch.device("cuda", local)
        if not gen and need_ref:
            self.ref, gen = sr.load_for(task_dir, meta, rank)
        else:
            self.ref = None
        if self.ref is not None:
            refuse_multi_kv(self.ref)   # before anything is built: a capture that refused a multi-KV-cache layer
        self.index = int(index if index is not None else
                         lmeta.get("representative_index", meta.get("representative_index", (self.ref or {}).get("layer_index"))))
        pls = _load_near(task_dir, "prefix_live_sglang")
        model_dir, k = pls.pinned_model(dict(lmeta, representative_index=self.index), task_dir)
        model = model_dir
        self.prefix_info = {"model_dir": model_dir, "keep_layers": k, "generated": bool(gen)}
        with open(os.path.join(model, "config.json")) as fh:
            cfg = json.load(fh)
        keep = self.index + 2
        tokens = int(max_total_tokens or self._tokens_needed(lmeta))
        req_rows = self._req_rows_needed(lmeta)
        # the harness worker's ServerArgs, publish + init_parallel_runtime: SGLang-interface code (fw_sglang); this
        # module's server_args_fields / eager_kwargs / server_args_kwargs are passed (patch points, as before)
        self.server_args = _fs.harness_server_args(
            model, world, engine, lambda: json.dumps(truncated_config(cfg, keep)), tokens, req_rows,
            fields_of=server_args_fields, eager=eager_kwargs, kwargs_of=server_args_kwargs)
        port, get_model = _fs.publish_runtime(self.server_args, rank, local)
        # The native layer class records every construction's arguments before the worker builds the model
        # (layer_capture.wrap_init + the raw objects): the layer the model builds is compared with the capture's
        # ctor.json, and a candidate class is built with the very objects the model passed (_build_layer).
        native = native_class((self.ref or {}).get("layer") or target_of(lmeta) or target_of(meta), layer_cls)
        for c in (native, layer_cls):
            if c is not None:
                lcs.wrap_init_args(c)
        worker_cls = _fs.worker_class()      # imported before the worker_s clock starts (as at 6ad22dfb)
        t0 = __import__("time").time()
        w, mr = _fs.start_worker(self.server_args, local, port, torch, alloc_pool=alloc_memory_pool,
                                 worker_cls=worker_cls)
        self.worker, self.runner = w, mr
        self.prefix_info["worker_s"] = round(__import__("time").time() - t0, 2)
        if default_dtype:
            torch.set_default_dtype(getattr(torch, default_dtype))
        self.shared_experts = getattr(mr.model, "shared_experts_config", None)
        self.get_model = get_model
        self.layer = mr.model.model.layers[self.index]
        self.backend = mr.attn_backend
        self.pool, self.r2t, self.alloc = mr.token_to_kv_pool, mr.req_to_token_pool, mr.token_to_kv_pool_allocator
        self._free_req_rows = _fs.free_req_rows(self.r2t, req_rows)
        self.tp_group = _fs.tp_group()
        if gen:
            # the live reference, on the worker's own (native) model, before any candidate layer exists
            self.ref, info = pls.generate_for(self, task_dir, lmeta, rank, model_dir=self.prefix_info["model_dir"],
                                              k=self.prefix_info["keep_layers"])
            self.prefix_info.update({k: v for k, v in info.items() if k not in self.prefix_info})
        post, payload = None, None
        # the parent model's arguments of the checkpoint layer (no capture: nothing else to compare with)
        rec = self.lc._CTOR.get(id(self.layer)) or {}
        ctor = {"extras": rec["extras"]} if rec.get("extras") else None
        if layer_cls is not None and type(self.layer) is not layer_cls:
            # The model class binds its decoder-layer class as a default argument, so a rebind of the
            # module global (the candidate overlay) does not reach the model the worker built: build the
            # layer under test from the looked-up class (its __init__ runs, as the vLLM harness does),
            # bound into a layer stack the way make_layers binds it, and put it in the model.
            payload = pls.layer_payload(self.lc, self.layer)[0]   # the checkpoint's layer L, in memory
            self.layer = self._build_layer(layer_cls, mr, prefix or f"model.layers.{self.index}",
                                           native_layer=self.layer, ctor=ctor)
            mr.model.model.layers[self.index] = self.layer
            post = sglang_postprocess
        self.ctor_record = self.check_ctor(ctor)
        if payload is None:
            # the native layer IS the checkpoint's (load_format=auto + SGLang's post-processing): nothing to restore
            self.restore = {"source": "checkpoint", "model_dir": self.prefix_info["model_dir"], "replaced": 0}
        else:
            # ctor: the arguments the parent supplied; its tensors are not in the payload (ctor_skipped)
            self.restore = self.lc.restore_layer_weights(self.layer, payload, postprocess=post,
                                                         ctor_supplied=ctor is not None)
            del payload
            torch.cuda.empty_cache()
        if self.ref is not None:
            lcs.apply_layer_flags(self.layer, (self.ref.get("framework") or {}).get("layer_flags"))
        _, self.attn = lcs.find_attention(self.layer, self.pool)   # several distinct KV caches: refused
        if self.attn is None:
            raise RuntimeError(f"cases_sglang: layer {self.index} ({type(self.layer).__name__}) has no "
                               "RadixAttention-like KV attention submodule")
        self.layer_id = int(self.attn.layer_id)
        mapping = getattr(self.pool, "layers_mapping", None) or {}
        self.is_swa = bool(mapping.get(self.layer_id, (None, False))[1])
        self.swa_mapping = getattr(self.pool, "full_to_swa_index_mapping", None)
        self.k_buffer = self.pool.get_key_buffer(self.layer_id)
        self.v_buffer = self.pool.get_value_buffer(self.layer_id)
        self.k_bytes, self.v_bytes = self.k_buffer.view(torch.uint8), self.v_buffer.view(torch.uint8)
        self.qk_bytes = int(self.k_bytes.shape[-1])
        # a DSA indexer's own index-K cache (seeded from the capture's pages; layer_capture_sglang.index_k_buffer)
        ik = lcs.index_k_buffer(self.layer, self.pool)
        if isinstance(ik, str):
            raise RuntimeError(f"cases_sglang: {ik}")
        self.index_k = ik
        # the indexer's returned top-k in canonical order (the prefix generator's rule; a fused indexer emits it itself)
        self._ind_hooks = lcs.canonical_indexer_hooks(self.layer)
        self._fwd_extra = _forward_extras(self.layer, self.runner)
        steps = (self.ref or {}).get("steps") or []
        self.topk_passthrough = any(((st.get("extra") or {}).get("topk_out") == "passthrough") for st in steps)
        self._kv_by_step = {}
        self._dummy = {}
        # lite: the declaration the Freeze made (facts), not one inferred from the live reference (cases_vllm's rule)
        decl = sr.index_set_declaration(task_dir, lmeta)
        self.install_index_sets(decl)
        return self

    def release_req_rows(self, rows):
        """Give request rows (``_req_row``) back (the prefix generator frees its sequences per case):
        ``fw_sglang.give_req_rows``."""
        _fs.give_req_rows(self._free_req_rows, self.r2t, rows)

    def check_ctor(self, ctor):
        """The layer's constructor arguments against the capture's ``layer_weights/ctor.json``: the layer under
        test must have been built with what the parent model supplied at the capture (same names, tensors of the
        same shape / dtype / sharing, the same kinds of objects; ``layer_id`` = this layer's index). Returns the
        replay's record (``layer_capture._CTOR`` extras); raises with every differing argument named. A task
        frozen before ctor.json existed (None) is not checked."""
        rec = self.lc._CTOR.get(id(self.layer))
        if ctor is None:
            return (rec or {}).get("extras") or {}
        if rec is None:
            raise RuntimeError(f"cases_sglang: the capture recorded the constructor arguments of the layer "
                               f"(layer_weights/ctor.json: {sorted((ctor.get('extras') or {}))}) but layer "
                               f"{self.index} ({type(self.layer).__qualname__}) was not built under the recorder "
                               "(layer_capture.wrap_init): its arguments cannot be checked")
        got = dict(rec.get("extras") or {})
        want = dict(ctor.get("extras") or {})
        bad = []
        if "layer_id" in got and got["layer_id"] != self.index:
            bad.append(f"argument 'layer_id': {got['layer_id']!r} in the replay, not the layer's index {self.index}")
        if "layer_id" in want and "layer_id" in got:
            want["layer_id"] = got["layer_id"]      # the capture's layer and this one may differ by index only
        bad += lcs.ctor_problems(want, got)
        if bad:
            raise RuntimeError("cases_sglang: the layer's constructor arguments differ from the capture's "
                               "layer_weights/ctor.json: " + "; ".join(bad))
        return got

    def install_index_sets(self, decl):
        """Unordered index sets the capture canonicalised (``layer_capture.index_set_declaration``): the same
        canonical order after their writers on every leg (``cases_vllm.index_set_hooks``, reused), on this layer
        instance's constructor tensors of those names. A declared buffer this instance does not hold is an
        error (never a silently skipped canonicalisation)."""
        self.index_sets, self.index_set_hooked, self.index_set_unfired = dict(decl or {}), {}, {}
        self.index_set_state, self._index_set_handles = {}, []
        if not decl:
            return
        rec = self.lc._CTOR.get(id(self.layer)) or {}
        bufs = {k: v for k, v in (rec.get("tensors") or {}).items() if self.lc.is_index_buffer(v)}
        missing = sorted(n for n in decl if n not in bufs)
        if missing:
            why = ("the layer was not built under the constructor recorder (layer_capture.wrap_init)" if not rec
                   else f"its integer [rows, k] constructor tensors are {sorted(bufs)} "
                        f"(all constructor tensors: {sorted(rec.get('tensors') or {})})")
            raise RuntimeError(f"cases_sglang: the capture declared index set(s) {missing} (writers "
                               f"{[(decl[n] or {}).get('writers') for n in missing]}) but layer {self.index} has no "
                               f"such constructor buffer -- {why}; the replay cannot canonicalise their order")
        self._index_set_handles, self.index_set_hooked = cv.index_set_hooks(
            self.layer, bufs, decl, self.lc, unfired=self.index_set_unfired, state=self.index_set_state)

    def call_tokens(self, n):
        """The token count of the next call for the index-set writer hooks (``cases_vllm.LayerEnv.call_tokens``):
        a layer call sets it itself; a stage of the layer contract runs without the layer's forward."""
        st = getattr(self, "index_set_state", None)
        if st:
            st["n"] = max(1, int(n))
            st["fired"] = set()

    def _build_layer(self, layer_cls, mr, prefix, native_layer=None, ctor=None):
        """``layer_cls`` built with the constructor arguments the model passed its native layer ``index``
        (``layer_capture_sglang.ctor_args``: the same config, quant config, shared tensors, side stream objects;
        ``prefix`` the caller's, ``layer_id`` this index), inside a layer stack whose neighbours are the model's
        other layers on this rank (stage facts; ``factories._handed_off`` kept identity, as SGLang's own
        boundary fixture does: they are not another pipeline rank's). Without recorded arguments (the native
        layer not built through its ``__init__``): ``config / layer_id / quant_config / prefix`` from the
        model and a new side stream when the capture's ctor.json had one; any other argument is an error."""
        import functools
        import torch
        from unittest import mock
        from sglang.srt.layers.layer_boundary import factories
        cfg = mr.model_config.hf_config
        n = int(cfg.num_hidden_layers)
        facts = functools.partial(layer_cls.stage_facts, cfg)
        qc = getattr(mr.model, "quant_config", None)
        args = lcs.ctor_args(native_layer) if native_layer is not None else None
        if args is not None and "_error" not in args:
            kw = {k: v for k, v in args.items() if k != "prefix"}
            if "layer_id" in kw:
                kw["layer_id"] = self.index
            kw = cv.layer_init_kwargs(layer_cls, prefix=prefix, extras=kw)
            lost = sorted(set(args) - {"prefix"} - set(kw))
            if lost:
                raise RuntimeError(f"cases_sglang: {layer_cls.__qualname__}.__init__ does not accept the constructor "
                                   f"argument(s) {lost} the model passed its native layer {self.index}")
        else:
            extras = dict((ctor or {}).get("extras") or {})
            other = sorted(set(extras) - set(lcs.FALLBACK_CTOR_ARGS))
            if other or (args or {}).get("_error"):
                raise RuntimeError(f"cases_sglang: the native layer {self.index}'s constructor arguments were not "
                                   f"recorded ({(args or {}).get('_error') or 'not built through its __init__'}) and "
                                   f"the capture's ctor.json has argument(s) {other} the fallback cannot supply "
                                   f"(only {list(lcs.FALLBACK_CTOR_ARGS)})")
            kw = dict(config=cfg, layer_id=self.index, quant_config=qc, prefix=prefix)
            if extras.get("alt_stream") is not None:
                kw["alt_stream"] = torch.cuda.Stream(device=self.device)
        with mock.patch.object(factories, "_handed_off", lambda declaration: declaration), \
                factories.layer_stack(previous_layers=[functools.partial(facts, i) for i in reversed(range(self.index))],
                                      next_layers=[functools.partial(facts, i) for i in range(self.index + 1, n)]), \
                self.get_model().override(shared_experts=self.shared_experts), torch.device(self.device):
            layer = layer_cls(**kw)
        return layer.to(self.device).eval()

    @staticmethod
    def _tokens_needed(meta):
        """Pool tokens for every distinct captured step a task decodes (two per bucket and width), the
        sequence run and the fresh / KV-write steps, with margin."""
        ctx = [int(c) for c in meta.get("context_buckets") or [1024]]
        w = max(int(x) for x in (meta.get("widths") or [1]))
        return int(3 * w * sum(c + 64 for c in ctx) + 2 * 70 * 70 + 65536)

    @staticmethod
    def _req_rows_needed(meta):
        """Request rows of the harness worker: ``HARNESS_REQ_ROWS`` per row of the widest decode batch. Every decode
        batch takes one row per sequence and the cases never give theirs back, so a width-w task needs w times the
        rows of a width-1 task (handback check --gpu's fallback runs a width-2 copy of a width-1 task: 66 fresh steps
        x 2 rows and the other cases ran out of 256). Width 1: ``HARNESS_REQ_ROWS``, as before."""
        w = max([int(x) for x in (meta.get("widths") or [1])] + [1])
        return HARNESS_REQ_ROWS * w

    # -- KV ------------------------------------------------------------------------------------

    def _req_row(self):
        """``fw_sglang.take_req_row``: one request row of the worker's ``req_to_token`` pool."""
        return _fs.take_req_row(self._free_req_rows, self.r2t)

    def _alloc_tokens(self, n):
        """``fw_sglang.alloc_tokens``: ``n`` token rows of the worker's KV pool."""
        return _fs.alloc_tokens(self.alloc, n, self.device)

    def _layer_rows(self, ids):
        import torch
        if not self.is_swa:
            return ids.to(torch.int64)
        return self.swa_mapping[ids].to(torch.int64)

    def _seed(self, rows, pages):
        """Write captured pages ``[n, H, 1, qk + v]`` (bytes, K then V) into this layer's rows."""
        import torch
        p = pages.to(self.device).reshape(pages.shape[0], pages.shape[1], -1).to(torch.uint8)
        self.k_bytes.index_copy_(0, rows, p[..., :self.qk_bytes].reshape((-1,) + tuple(self.k_bytes.shape[1:])))
        self.v_bytes.index_copy_(0, rows, p[..., self.qk_bytes:].reshape((-1,) + tuple(self.v_bytes.shape[1:])))

    def _seed_index_k(self, ids, kw):
        """Write the capture's index-K pages of a sequence (``kv_window[i]["index_k_pages"]``) into the index pages
        of its new KV locations ``ids`` (positions 0..len-1, page-aligned). A layer with its own index-K cache and
        a window without those pages is an error (never replayed on an unseeded index-K cache)."""
        if getattr(self, "index_k", None) is None:
            return
        buf, ips, _ = self.index_k
        pages = kw.get("index_k_pages")
        if pages is None:
            raise RuntimeError(f"cases_sglang: {lcs.INDEX_K}: layer {self.index} writes an index-K cache but the "
                               "captured window has no index_k_pages (capture predates index-K recording): refused")
        idx = lcs.index_k_pages_of(ids, ips)
        if int(pages.shape[0]) < int(idx.shape[0]):
            raise RuntimeError(f"cases_sglang: {lcs.INDEX_K}: {int(pages.shape[0])} captured index pages for "
                               f"{int(idx.shape[0])} needed")
        buf.index_copy_(0, idx.to(buf.device), pages[:int(idx.shape[0])].to(device=buf.device, dtype=buf.dtype))

    def make_fb(self, req_rows, seq_lens, out_full):
        """``fw_sglang.decode_forward_batch``: the decode ``ForwardBatch`` of these rows."""
        return _fs.decode_forward_batch(self.runner, req_rows, seq_lens, out_full, self.device)

    def metadata(self, kv):
        """The backend's decode metadata for ``kv``, built eagerly (outside any graph) and owned by it."""
        import torch
        self.backend.init_forward_metadata(kv.fb)
        kv.md = _own(self.backend.forward_metadata, torch)
        return kv.md

    def _kv(self, token_ids, req_rows, seq_lens):
        import torch
        out_full = torch.stack([t[int(L) - 1] for t, L in zip(token_ids, seq_lens)])
        rows = [self._layer_rows(t) for t in token_ids]
        fb = self.make_fb(req_rows, seq_lens, out_full)
        slots = torch.stack([r[int(L) - 1] for r, L in zip(rows, seq_lens)])
        kv = DecodeKV(self, fb, token_ids, rows, req_rows, fb.seq_lens, slots)
        self.metadata(kv)
        return kv

    def _layout_ids(self, cap, n):
        """``n`` fresh token locations (positions 0..n-1) in the capture's PHYSICAL order, for a layer with its own
        index-K cache: ``cap`` are the locations the capture held positions 0..len(cap)-1 at (a window's
        ``block_ids``, page-aligned: ``layer_capture_sglang.index_k_pages_of``). Every index page of the sequence gets
        a fresh page; the pages are handed out in the ascending order of the captured pages (pages past ``cap``
        last) and each position keeps its offset in its page, so any two positions compare the same way here as in
        the capture.

        Why: the indexer's top-k is physical KV slots and its canonical order (``canonical_indexer_hooks``, on the
        live reference and on every replay) sorts them ascending, so the sparse attention sums in the order of the
        PHYSICAL layout. The live reference prefills each case on locations the earlier cases freed (the paged
        allocator hands back freed pages, not ascending), e.g. a row whose positions 0..1087 sit above its positions
        4352..5439; a replay on ascending fresh locations summed the same top-k set in another order and was
        ~0.3-0.9 % off (one bf16 ulp after the fp8 re-quant) on that row only -- handback's width-5 fallback at
        ctx 8192, while the same layout replayed exactly."""
        import torch
        ps = int(self.index_k[1])
        cap = torch.as_tensor(cap).to(device="cpu", dtype=torch.int64).reshape(-1)[:int(n)]
        cpages = lcs.index_k_pages_of(cap, ps).cpu()          # captured physical page of each logical page
        need = -(-int(n) // ps)
        fresh = self._alloc_tokens(need * ps)
        fpages = lcs.index_k_pages_of(fresh, ps).cpu()        # whole, aligned fresh pages (else ValueError)
        if int(fpages.shape[0]) != need:
            raise RuntimeError(f"cases_sglang: {need * ps} fresh tokens span {int(fpages.shape[0])} index pages, "
                               f"not {need} (index page size {ps})")
        big = int(cpages.max()) + 1 if cpages.numel() else 0
        key = torch.cat([cpages, big + torch.arange(need - int(cpages.shape[0]), dtype=torch.int64)])
        new = torch.empty(need, dtype=torch.int64)
        new[torch.argsort(key)] = torch.sort(fpages).values
        pos = torch.arange(int(n), dtype=torch.int64)
        return (new[pos // ps] * ps + pos % ps).to(device=fresh.device)

    def decode_kv(self, kv_windows, *, spare=0, layouts=None):
        """A ``DecodeKV`` for one captured decode batch: per sequence ``seq_len + spare`` fresh tokens (positions
        0..), the window's captured pages written into this layer's rows of positions
        ``first_block..seq_len-1``. ``spare`` tokens past the step let later steps of the same sequence
        (``advance``) read what this one wrote. A layer with its own index-K cache gets its fresh tokens in the
        physical order of the capture (``_layout_ids``) of the window's ``block_ids`` -- or of ``layouts[i]``, the
        same row's ``block_ids`` at a later captured step (covering the spare positions) -- when it has them."""
        token_ids, req_rows, lens = [], [], []
        for i, kw in enumerate(kv_windows):
            L, p0 = int(kw["seq_len"]), int(kw["first_block"])
            cap = layouts[i] if layouts is not None else kw.get("block_ids")
            if getattr(self, "index_k", None) is not None and cap is not None and p0 == 0:
                ids = self._layout_ids(cap, L + int(spare))
            else:
                ids = self._alloc_tokens(L + int(spare))
            row = self._req_row()
            self.r2t.req_to_token[row, :ids.shape[0]] = ids.to(self.r2t.req_to_token.dtype)
            if kw.get("pages") is not None:
                self._seed(self._layer_rows(ids[p0:L]), kw["pages"])
                self._seed_index_k(ids[:L], kw)
            token_ids.append(ids)
            req_rows.append(row)
            lens.append(L)
        return self._kv(token_ids, req_rows, lens)

    def advance(self, kv, k=1):
        """The decode step ``k`` tokens after ``kv`` on the same sequences and rows (``decode_kv(spare=)``)."""
        lens = [int(x) + int(k) for x in kv.seq_lens.tolist()]
        for t, L in zip(kv.token_ids, lens):
            if L > t.shape[0]:
                raise RuntimeError(f"advance past the allocated tokens ({L} > {t.shape[0]})")
        return self._kv(kv.token_ids, kv.req_rows, lens)

    def fresh_kv(self, seq_lens, seed=None, index_seed=None):
        """A ``DecodeKV`` from position 0: sequence i has ``seq_lens[i]`` new tokens; ``seed``: per sequence
        pages ``[>= seq_len, H, 1, qk + v]`` written into its rows first (else the rows hold whatever the
        pool had: the step under test writes position seq_len - 1 itself); ``index_seed``: per sequence the
        index-K pages of a layer with its own index-K cache (required with ``seed`` for such a layer)."""
        wins = []
        for i, L in enumerate(seq_lens):
            p = seed[i][:int(L)] if seed else None
            w = {"seq_len": int(L), "first_block": 0, "pages": p}
            if index_seed:
                w["index_k_pages"] = index_seed[i]
            wins.append(w)
        return self.decode_kv(wins)

    def kv_for_step(self, step):
        """The memoized ``DecodeKV`` of a captured step (seeded once; a call rewrites only the current
        token's row, before attention reads it, so every call reads the captured context)."""
        key = id(step)
        if key not in self._kv_by_step:
            kws = (step.get("extra") or {}).get("kv_window")
            self._kv_by_step[key] = self.decode_kv(kws) if kws else None
        return self._kv_by_step[key]

    def dummy_kv(self, rows):
        """A ``rows``-row decode batch of one token each: the forward context of a stage without KV."""
        if rows not in self._dummy:
            self._dummy[rows] = self.fresh_kv([1] * int(rows))
        return self._dummy[rows]

    # -- the call ------------------------------------------------------------------------------

    @contextlib.contextmanager
    def context(self, kv):
        """The forward context of a call on ``kv``: its metadata installed on the backend, SGLang's
        ``ForwardContext`` and the model's shared-experts override. Host work only (graph capturable)."""
        import torch
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
        self.backend.forward_metadata = kv.md
        with torch.no_grad(), self.get_model().override(shared_experts=self.shared_experts), \
                forward_context(ForwardContext(attn_backend=self.backend), forward_batch=kv.fb):
            yield

    def stage_context(self, kv, inputs):
        """``stage_cases``' forward context of a stage call (also without KV: the MoE runner reads it)."""
        import torch
        rows = next((int(v.shape[0]) for v in inputs.values() if torch.is_tensor(v) and v.dim()), 1)
        if kv is None:
            kv = self.dummy_kv(rows)
        self.call_tokens(rows)
        return self.context(kv)

    def stream_in(self, kv, partial_in, residual_in):
        """The layer's input handle: ``partial_in`` owed to the TP all-reduce, on a stream holding
        ``residual_in`` (None: a first layer, ``partial_in`` is the complete embedding)."""
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
        from sglang.srt.layers.layer_boundary.output import UnreducedOutput
        from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
        if residual_in is None:
            stream = ResidualStream()
            hidden = partial_in
        else:
            hidden, stream = ResidualStream.from_handoff(UnreducedOutput(partial_in, group=self.tp_group),
                                                         residual_in, PLAIN_ADD)
        kv.fb.residual_stream = stream
        return hidden, stream

    def forward(self, kv, positions, partial_in, residual_in=None, prev_topk_indices=None, **_kw):
        """One layer call; returns ``(branch_partial, residual_out)``. Eager calls get copies of the inputs
        and return fresh tensors; under capture the static buffers are used as they are.

        A DSA layer also gets the per-forward scratch its model passes (``zero_allocator`` /
        ``gemm_output_zero_allocator``, built per call as ``DeepseekV2Model.forward`` does, ``_forward_extras``)
        and ``prev_topk_indices``: the capture's sequence positions (``layer_capture_sglang.topk_to_positions``)
        mapped to this batch's KV locations. Its returned top-k must be None, or -- for a layer the capture saw
        hand the previous top-k on -- that same input tensor (anything else: RuntimeError, as at the capture)."""
        import torch
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            positions, partial_in = positions.clone(), partial_in.clone()
            residual_in = residual_in.clone() if residual_in is not None else None
        kw = {}
        for name, make in self._fwd_extra.items():
            kw[name] = make()
        prev = snap = None
        if prev_topk_indices is not None:
            prev = lcs.positions_to_topk(prev_topk_indices, kv.token_ids, kv.fb.seq_lens_cpu.tolist())
            snap = prev.clone()
            kw[lcs.PREV_TOPK_NAME] = prev
        with self.context(kv):
            hidden, stream = self.stream_in(kv, partial_in, residual_in)
            out = self.layer(positions, hidden, kv.fb, **kw)
        main, topk = lcs.split_out(out)
        if self.topk_passthrough or topk is not None:
            if not (prev is not None and topk is prev):
                raise RuntimeError(f"cases_sglang: layer {self.index} returned top-k "
                                   f"{None if topk is None else list(topk.shape)}; the capture's layer "
                                   + ("hands its prev_topk_indices input on unchanged" if self.topk_passthrough else
                                      "returns none") + " (the next layer reads it)")
        branch, _ = lcs.owed_partial(main)
        if prev is not None:
            # The shared top-k is read by the next layers, so its CONTENTS must come back unchanged (not only the
            # object). A change is reported as the wrong output it causes downstream: the branch doubled where the
            # top-k changed -- sync-free, so eager calls and graph replays fail the same compare.
            changed = (prev != snap).any()
            branch = branch * (1 + changed.to(branch.dtype))
        res = stream.residual
        if not capturing:
            branch, res = branch.clone(), res.clone()
        return branch, res

    def all_reduce(self, x):
        """Sum over the TP group (every rank, both legs: the same collective)."""
        return self.tp_group.all_reduce(x)

    def capture_context(self):
        return _fs.graph_capture_context()

    def teardown(self):
        import torch.distributed as dist
        try:
            from sglang.srt.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
        except ImportError:
            destroy_model_parallel = destroy_distributed_environment = None
        if dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        for fn in (destroy_model_parallel, destroy_distributed_environment):
            if fn is not None:
                try:
                    fn()
                except Exception:
                    pass
        if dist.is_initialized():
            dist.destroy_process_group()


class DecoderCases(cv.DecoderCases):
    """Every hook of an SGLang decode-layer task, from the capture alone (``cases_vllm.DecoderCases``'
    cases on SGLang's runtime; see that class for which steps make which case). Differences: the KV of a
    captured step is a ``DecodeKV`` on the worker's pool (memoized per step); a sequence run allocates its
    later steps' tokens up front (page size 1: one token per step); fresh sequences run ``fresh_steps``
    (default ``FRESH_STEPS``) steps; ``stream_in`` needs the TP all-reduce of the partial input."""

    FRESH_STEPS = 66      # the vLLM full layer's two 32-token block boundaries + 2

    def setup(self, h, meta, rank, world):
        import importlib
        mod, cls = self.target.split(":")
        layer_cls = getattr(importlib.import_module(mod), cls)
        self.env = LayerEnv.build(self.task, meta, rank, world, layer_cls, prefix=self.prefix,
                                  engine=dict((meta.get("regime") or {}).get("engine") or {}))
        cmp = meta.get("compare") or {}
        self.compare = cmp if cmp.get("form") == "decoder_residual" else None
        self.tap = None
        if self.compare and self.compare.get("router"):
            try:
                self.tap = RouterTap(self.env.layer, self.compare["router"])
            except AttributeError:
                self.tap = None
        # indexer top-k boundary ties (cases_vllm.TopkTieWatch): the ops of cv.TOPK_OPS this build has (an SGLang
        # sparse indexer that calls aiter's per-row top-k is covered; its own sgl_kernel top-k needs a TOPK_OPS row)
        self.topk_ops = install_sgl_topk_hooks()

    def _stream_in(self, a, kw):
        """float32 all-reduce(partial_in) + residual_in: the stream the layer adds to (before the call)."""
        c = self.compare
        hidden = a[int(c["hidden_arg"])] if int(c["hidden_arg"]) < len(a) else kw.get("hidden_states")
        residual = a[int(c["residual_arg"])] if int(c["residual_arg"]) < len(a) else kw.get("residual")
        s = self.env.all_reduce(hidden.float().contiguous())
        return s + residual.float() if residual is not None else s

    def kv(self, step, cache=None, pages=True):
        ex = step.get("extra") or {}
        if not ex.get("kv_window"):
            return None
        return self.env.kv_for_step(step)

    def sequence_cases(self, h, meta):
        """The first run of ``seq_steps`` consecutive captured steps (each one token past the previous,
        same batch) at the first sig that has ``min_seq_steps``: the first step's window is seeded once and
        every later step reads what the earlier ones wrote. Then the fresh sequence (``fresh_tol``).

        A layer with its own index-K cache (a DSA indexer) also gets the same run, per frozen width, at that width's
        largest context above the indexer's top-k (required: contexts up to its top-k select every position, so only
        above it can a step read -- and a check see -- the index keys the earlier steps wrote; widths > 1 cover rows
        past the first). Each such run must find ``min_seq_steps`` consecutive steps at exactly that sig."""
        out = self._seq_run(self.sigs())
        if getattr(self.env, "index_k", None) is not None:
            # every width at its largest context above the indexer's top-k (fail closed: no silent fallback to a
            # context where every position is selected); widths > 1 so rows > 0 read their own index keys too
            k = lcs.indexer_topk(self.env.layer)
            above = [x for x in self.sigs() if k is not None and x[2] > k]
            if not above:
                raise RuntimeError(f"cases_sglang: layer {self.env.index} owns an index-K cache but no frozen context "
                                   f"exceeds the indexer's top-k ({k}): no check could see the index keys it writes; "
                                   "freeze a context > top-k")
            for w in sorted({x[1] for x in above}):
                best = max((x for x in above if x[1] == w), key=lambda x: x[2])
                out += self._seq_run([best])
        ftol = fresh_tol(meta)
        return out + [dict(c, tol=ftol) if ftol else c for c in self.fresh_sequence()]

    def _seq_run(self, sigs):
        best = []
        for sig, _, _, idxs in sigs:
            run, prev = [], None
            for i in idxs:
                s = self.steps[i]
                if prev is not None and self._follows(prev, s):
                    run.append(i)
                else:
                    run = [i]
                if len(run) > len(best):
                    best = list(run)
                if len(run) >= self.seq_steps:
                    break
                prev = s
            if len(best) >= self.min_seq_steps:
                break
        if len(best) < self.min_seq_steps:
            raise RuntimeError(f"no {self.min_seq_steps} consecutive captured steps (longest {len(best)}); "
                               "capture more --steps")
        first, last = self.steps[best[0]], self.steps[best[-1]]
        # the rows' physical layout over the whole run (the last step's window covers the spare positions)
        lay = [w.get("block_ids") for w in last["extra"]["kv_window"]]
        kv0 = self.env.decode_kv(first["extra"]["kv_window"], spare=len(best) - 1,
                                 layouts=lay if all(x is not None for x in lay) else None)
        out = []
        for j, i in enumerate(best):
            s = self.steps[i]
            kv = kv0 if j == 0 else self.env.advance(kv0, j)
            out.append({"args": self.args(s, kv), "ref": self.ref_out(s)})
        return out

    @staticmethod
    def _follows(prev, step):
        a = (prev.get("extra") or {}).get("kv_window") or []
        b = (step.get("extra") or {}).get("kv_window") or []
        if not a or len(a) != len(b):
            return False
        return all(int(y["seq_len"]) == int(x["seq_len"]) + 1 for x, y in zip(a, b))

    def fresh_sequence(self, seed=300):
        """Decode steps 1..n at the start of a sequence (positions = seq_len - 1), fresh floating-point
        args, each on its own rows seeded with the captured window's first pages (both legs read the same
        context; only the step's own token differs, see cases_vllm.DecoderCases.fresh_sequence)."""
        import torch
        s = self.steps[self.sigs()[0][3][0]]
        ex = s.get("extra") or {}
        kws = ex.get("kv_window")
        if not kws or self.fresh_steps == 0:
            return []
        w = len(kws)
        n = int(self.fresh_steps) if self.fresh_steps else self.FRESH_STEPS
        if int(ex.get("window") or 0) > 1:
            n = min(n, int(ex["window"]) - 1)
        pages = [kw["pages"][torch.arange(n) % kw["pages"].shape[0]] for kw in kws]
        # a layer with its own index-K cache: the window's first index pages (positions 0..n-1 of the same context)
        ipages = [kw["index_k_pages"] for kw in kws] if self.env.index_k is not None else None
        g = torch.Generator(device=self.env.device).manual_seed(seed)

        def at(x, pos):
            if torch.is_tensor(x) and not x.is_floating_point() and x.numel() == w:
                return torch.full_like(x, pos)
            return x

        out = []
        for t in range(1, n + 1):
            kv = self.env.fresh_kv([t] * w, seed=pages, index_seed=ipages)
            a, kw, _ = self.random_args(s, g, kv=kv)
            out.append({"sig": f"fresh{t}", "args": (tuple(at(x, t - 1) for x in a),
                                                     {k: at(v, t - 1) for k, v in kw.items()}, kv), "ref": None})
        return out

    def kv_format(self):
        import torch
        dt = self.env.k_buffer.dtype
        if dt == torch.float8_e4m3fnuz:
            return "fp8_e4m3fnuz"
        if dt == torch.float8_e4m3fn:
            return "fp8_e4m3fn"
        return "bf16"

    def kv_values(self, kv):
        """This layer's K and V of every token of ``kv`` (all positions of every sequence) plus the
        reserved row 0, as float32 ``[rows, H, qk + v]``: a fixed layout, identical on both legs."""
        import torch
        dt = {"bf16": torch.bfloat16, "fp8_e4m3fnuz": torch.float8_e4m3fnuz,
              "fp8_e4m3fn": torch.float8_e4m3fn}[self.kv_format()]
        rows = torch.cat([torch.zeros(1, dtype=torch.int64, device=self.env.device)] + list(kv.rows))
        k = self.env.k_bytes.index_select(0, rows).view(dt).float()
        v = self.env.v_bytes.index_select(0, rows).view(dt).float()
        return torch.cat([k.reshape(k.shape[0], k.shape[1], -1), v.reshape(v.shape[0], v.shape[1], -1)], -1).clone()
