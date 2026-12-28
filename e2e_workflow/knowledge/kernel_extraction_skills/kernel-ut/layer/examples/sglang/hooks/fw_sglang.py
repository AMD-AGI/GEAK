#!/usr/bin/env python3
# ported from: kernel_workflow/layer/scripts/fw_sglang.py @044c6464; changes: cap_eager_flags' parse-only dummy --model-path '/nonexistent' -> 'mk_nonexistent_model' (U-L3 flags absolute path literals in hooks; parse_known_args never opens it). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""SGLang shim of the Freeze harness (fw_port B, DESIGN.md §2, docs/ut_contract.md): the code that knows SGLang's
internal interfaces, behind capability detectors (``CAPS``). Stdlib only at import time; every SGLang import happens
inside a function. Vendored into every task (``frameworks.SHIM_FILES``) and loaded BY PATH (``cases_sglang`` /
``frameworks`` through ``ut_contract.load_sibling``); the old public names stay in ``frameworks.py`` /
``cases_sglang.py`` as one-line delegations.

Every branch on SGLang's interface variant goes through ``_variant(cap, *objects)`` = ``ut_contract.variant``: the
detector inspects the very object the branch uses (the launcher's argument parser, the ServerArgs field set) and
returns a known variant or None (``ut_contract.UnknownInterface``); never a version string. Without arguments a
detector inspects the installed SGLang (what fw_probe records in ``probe.json.capabilities``).

| cap | variants | inspected | selects (function: branch) |
|---|---|---|---|
| ``eager_flags`` | ``legacy`` / ``per_phase`` | what the installed ``ServerArgs.add_cli_args`` parser accepts (``--disable-cuda-graph`` vs ``--disable-decode-cuda-graph --disable-prefill-cuda-graph``) | ``sglang_eager_flags`` -> the capture server's eager flags (``sglang_serve_command``) |
| ``server_args`` | ``dataclass`` / ``struct`` | ``dataclasses.fields(ServerArgs)`` / msgspec ``__struct_fields__`` | recorded (``server_args_field_set`` reads either) |
| ``eager_field`` | ``legacy`` / ``per_phase`` | ``disable_cuda_graph`` field, else both per-phase fields | ``eager_kwargs`` -> the harness worker's eager ServerArgs kwargs (``cases_sglang.LayerEnv.build``) |
| ``owed_all_reduce`` | ``residual_stream`` / ``none`` | ``sglang.srt.layers.layer_boundary.residual.stream.ResidualStream`` + ``OwedOutput`` (a layer owes its all-reduce) | recorded (the capture / replay protocol of cases_sglang / layer_capture_sglang assumes ``residual_stream``) |
| ``safe_path`` | ``env`` / ``none`` | ``PYTHONSAFEPATH`` support of this Python (>= 3.11) | recorded only |

Deliberate silent fallbacks of the pre-shim code are kept and recorded (``ut_contract.note``): no importable SGLang
(CPU tooling) -> the legacy eager flag; no ServerArgs field set (``fields`` None) -> the legacy eager field.
Exception: the phase-2 request-row helpers (no ``free_slots`` on the pool) keep their 6ad22dfb fallback verbatim and
UNRECORDED (docs/ut_contract.md section 6).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys

NAME = "sglang"
SHIM = "fw_sglang"


def _ut_contract():
    """``ut_contract.py`` next to this file, by path (tasks vendor flat files; ``ut_contract.load_sibling``)."""
    path = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ut_contract.py"))
    m = sys.modules.get("ut_contract@" + path)   # one instance per file and process (ut_contract.alias)
    if m is None:
        m = sys.modules.get("ut_contract")
        if m is None or os.path.realpath(getattr(m, "__file__", "") or "") != path:
            spec = importlib.util.spec_from_file_location("ut_contract", path)
            m = importlib.util.module_from_spec(spec)
            sys.modules["ut_contract@" + path] = m
            try:
                spec.loader.exec_module(m)
            except BaseException:
                sys.modules.pop("ut_contract@" + path, None)
                raise
            sys.modules.setdefault("ut_contract", m)
        sys.modules.setdefault("ut_contract@" + path, m)
    return m


UC = _ut_contract()

# The eager switches of an SGLang launch: the legacy global flag (deprecated, then removed from the CLI in
# SGLang 1.0 while the ``disable_cuda_graph`` field stayed) and the per-phase flags that replaced it.
LEGACY_EAGER = ("--disable-cuda-graph",)
PHASE_EAGER = ("--disable-decode-cuda-graph", "--disable-prefill-cuda-graph")
# Explicit per-phase graph selectors win over the off-switches (SGLang's cuda_graph_hook): a capture
# server drops them so it stays eager whatever the deployed flags select.
GRAPH_SELECTORS = ("--cuda-graph-backend-decode", "--cuda-graph-backend-prefill", "--cuda-graph-config")
# Capture / deployment flags that are not engine configuration (sglang_engine_kwargs).
PLAN_DROP = ("model_path", "served_model_name", "host", "port", "tokenizer_path")

# Internal SGLang names this shim reads (format: framework_reads.py; this file is one of its SGLang READERS since the
# shims took the code over). The capability alternatives of the branches stay declared where U3.1 put them, at the
# delegating names: frameworks.SGLANG_READS_EAGER (eager_flags, decode-eager keys) and
# cases_sglang.SGLANG_READS_SERVER_ARGS (server_args, eager_field); the lists here cover what this file imports.
SGLANG_READS = {
    "sglang.srt.server_args": ["ServerArgs", "ServerArgs.add_cli_args"],
    "sglang.srt.models.registry": ["ModelRegistry.resolve_model_cls"],
    # cap_owed_all_reduce: an optional probe here (no module -> "none", recorded); the capture protocol itself needs
    # the names, required in layer_capture_sglang.SGLANG_READS / cases_sglang.SGLANG_READS
    "sglang.srt.layers.layer_boundary.residual.stream": [("ResidualStream", None), ("OwedOutput", None)],
}


def _variant(cap, *objects, allowed=None):
    return UC.variant(SHIM, CAPS, cap, *objects, allowed=allowed, framework=NAME)


def _note(cap, value, evidence=""):
    return UC.note(SHIM, cap, value, evidence)


def _parser():
    import argparse
    from sglang.srt.server_args import ServerArgs
    p = argparse.ArgumentParser(add_help=False)
    ServerArgs.add_cli_args(p)
    return p


def accepts(parser, argv):
    """True when ``parser`` knows every flag of ``argv`` and parses it without an error (a flag SGLang removed
    is still registered, only to stop the launch with its replacement: argparse ``error`` -> SystemExit)."""
    import contextlib
    import io
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            _, unknown = parser.parse_known_args(list(argv))
    except (SystemExit, Exception):
        return False
    return not unknown


def server_args_fields(cls=None):
    """(kind, field names) of ServerArgs: ``dataclass`` / ``struct`` (msgspec), else (None, None)."""
    import dataclasses
    if cls is None:
        from sglang.srt.server_args import ServerArgs as cls
    if dataclasses.is_dataclass(cls):
        return "dataclass", [f.name for f in dataclasses.fields(cls)]
    fs = getattr(cls, "__struct_fields__", None)
    if fs is not None:
        return "struct", list(fs)
    return None, None


# ---------------------------------------------------------------------------------------------------------------
# capability detectors (no argument: the installed SGLang; with one: the object a branch is about to use)
# ---------------------------------------------------------------------------------------------------------------

def cap_eager_flags(parser=None):
    parser = parser if parser is not None else _parser()
    # PORT-NOTE: OLD "/nonexistent"; a relative dummy so the hook lint (U-L3, absolute paths) passes. Only
    # parse_known_args sees it (accepts); verify on GPU that the installed parser has no path-checking type=.
    base = ["--model-path", "mk_nonexistent_model"]
    if accepts(parser, base + list(LEGACY_EAGER)):
        return "legacy", "launcher accepts --disable-cuda-graph"
    if accepts(parser, base + list(PHASE_EAGER)):
        return "per_phase", "launcher rejects --disable-cuda-graph, accepts the per-phase pair"
    return None, ("the installed sglang.launch_server accepts neither --disable-cuda-graph nor "
                  "--disable-decode-cuda-graph --disable-prefill-cuda-graph: no eager capture server")


def cap_server_args():
    kind, fields = server_args_fields()
    return kind, f"{kind}: {len(fields or [])} fields"


_NO_FIELDS = object()


def cap_eager_field(fields=_NO_FIELDS):
    if fields is _NO_FIELDS:
        _kind, fields = server_args_fields()
        fields = set(fields or ())
    elif fields is None:
        return "legacy", "no ServerArgs field set (nothing tells): the legacy field, as before"
    if "disable_cuda_graph" in fields:
        return "legacy", "field disable_cuda_graph"
    if {"disable_decode_cuda_graph", "disable_prefill_cuda_graph"} <= set(fields):
        return "per_phase", "fields disable_{decode,prefill}_cuda_graph"
    return None, ("ServerArgs has neither disable_cuda_graph nor disable_{decode,prefill}_cuda_graph: "
                  "cannot build an eager harness worker")


def cap_owed_all_reduce():
    try:
        st = importlib.import_module("sglang.srt.layers.layer_boundary.residual.stream")
    except ImportError as exc:
        return "none", f"no residual stream module ({exc})"
    if hasattr(st, "ResidualStream") and hasattr(st, "OwedOutput"):
        return "residual_stream", "residual.stream.ResidualStream + OwedOutput"
    return None, "residual.stream without ResidualStream / OwedOutput"


def cap_safe_path():
    # PYTHONSAFEPATH is honoured where the interpreter has the flag (probed, not dated: U3.1)
    return ("env" if hasattr(sys.flags, "safe_path") else "none"), f"python {sys.version_info[0]}.{sys.version_info[1]}"


CAPS = {
    "eager_flags": cap_eager_flags,
    "server_args": cap_server_args,
    "eager_field": cap_eager_field,
    "owed_all_reduce": cap_owed_all_reduce,
    "safe_path": cap_safe_path,
}


def caps(task_dir=None, refresh=False):
    """The installed SGLang's capability values (once per process), checked against the task's probe.json."""
    return UC.caps(SHIM, CAPS, task_dir=task_dir, refresh=refresh, framework=NAME)


# ---------------------------------------------------------------------------------------------------------------
# serve flags, deployed regime, layer class, capture server command (moved from frameworks.py; frameworks keeps the
# names as delegations that pass its own hooks, so a test patching frameworks._sgl_parser / sglang_eager_flags /
# sglang_engine_kwargs is honoured)
# ---------------------------------------------------------------------------------------------------------------

def sglang_engine_kwargs(argv, model, parser=None):
    """``ServerArgs`` fields (by argparse dest) that differ from the defaults for an SGLang
    ``launch_server`` flag list, plus the flags argparse did not know. Parsed with ``add_cli_args``
    only: building ``ServerArgs`` runs its hardware probing post-init, which a plan must not do.
    ``parser``: an ``add_cli_args`` parser (default a fresh one)."""
    p = parser if parser is not None else _parser()
    ns, unknown = p.parse_known_args(["--model-path", model] + list(argv))
    d = vars(p.parse_args(["--model-path", model]))
    out = {}
    for k, v in vars(ns).items():
        if k in PLAN_DROP or v == d.get(k) or v is None or v == "":
            continue
        try:
            json.dumps(v)
        except TypeError:
            continue
        out[k] = v
    return out, [u for u in unknown if str(u).startswith("-")]


def sglang_eager_flags(parser=None, parser_factory=None):
    """The flags that make the installed ``sglang.launch_server`` eager (no decode / prefill CUDA graph), by
    capability ``eager_flags`` (what its own argument parser accepts, not its version string): ``--disable-cuda-graph``
    while the launcher accepts it (older SGLang: the capture command and its meta stay exactly as before), else the
    per-phase pair (SGLang 1.0 removed the global flag); neither -> ``UnknownInterface`` (a RuntimeError). No
    importable SGLang (CPU tooling) -> the legacy flag (recorded)."""
    if parser is None:
        try:
            parser = (parser_factory or _parser)()
        except Exception as exc:  # noqa: BLE001  (deliberate: CPU tooling without SGLang, as before)
            _note("eager_flags", "legacy", f"no importable SGLang ({type(exc).__name__}): the legacy flag")
            return list(LEGACY_EAGER)
    if _variant("eager_flags", parser) == "legacy":
        return list(LEGACY_EAGER)
    return list(PHASE_EAGER)


def _sgl_backend_name(value):
    """A decode backend selector as a lower-case name (a str, or an enum carrying its name in ``value``)."""
    if value is None:
        return None
    return str(getattr(value, "value", value)).lower()


def sglang_decode_eager(eng):
    """Whether parsed engine kwargs (``sglang_engine_kwargs``) run the decode step without a CUDA graph, by
    SGLang's own precedence (``arg_groups/cuda_graph_hook.parse_cuda_graph_config``): the legacy global switch
    and the decode off-switch select ``disabled``; the decode backend selector replaces that; the decode
    backend of an explicit ``cuda_graph_config`` (dict or JSON text) replaces everything."""
    eng = eng or {}
    backend = "disabled" if (eng.get("disable_cuda_graph") or eng.get("disable_decode_cuda_graph")) else None
    if eng.get("cuda_graph_backend_decode") is not None:
        backend = _sgl_backend_name(eng["cuda_graph_backend_decode"])
    cfg = eng.get("cuda_graph_config")
    if isinstance(cfg, str):
        try:
            cfg = json.loads(cfg)
        except ValueError:
            cfg = None
    if hasattr(cfg, "to_dict"):
        cfg = cfg.to_dict()
    if isinstance(cfg, dict):
        decode = cfg.get("decode")
        if isinstance(decode, dict) and "backend" in decode:
            backend = _sgl_backend_name(decode["backend"])
    return backend == "disabled"


def sglang_deployed_regime(serve_flags, env, model, tp, engine_kwargs=None, decode_eager=None):
    """``meta.regime`` of an SGLang deployment. ``engine_kwargs`` / ``decode_eager``: the parser / eager rule to use
    (default this module's)."""
    eng, _ = (engine_kwargs or sglang_engine_kwargs)(serve_flags, model)
    eager = (decode_eager or sglang_decode_eager)(eng)
    reg = {"framework": "sglang", "cuda_graph": not eager, "enforce_eager": eager,
           "kv_cache_dtype": str(eng.get("kv_cache_dtype") or "auto"),
           "env": dict(env), "serve_flags": list(serve_flags), "deployed_engine": eng}
    for k in ("attention_backend", "decode_attention_backend", "prefill_attention_backend", "moe_runner_backend"):
        if eng.get(k):
            reg[k] = eng[k]
    if not eager:
        reg["cuda_graph_mode"] = "FULL (one decode graph per padded batch size)"
    return reg


# Methods a model class overrides to build its own decoder stack while inheriting ``__init__`` (sglang_layer_class).
MODEL_BUILD_HOOKS = ("__init__", "_init_model", "_build_model", "init_model", "build_model")


def sglang_layer_class(architecture):
    """(``module:Class`` or None, candidates) of the SGLang decoder layer of an architecture: the
    ``*DecoderLayer`` nn.Module classes defined in the module that builds the model.

    The model is built by the first class of the registered model class's MRO that defines ``__init__`` or
    overrides a model-building hook (``MODEL_BUILD_HOOKS``; e.g. ``ministral3.Ministral3ForCausalLM(LlamaForCausalLM)``
    only overrides ``_init_model`` and builds ``Ministral3DecoderLayer``) -- its *home* module. A registered class may only subclass a model of another module and inherit its
    ``__init__`` (SGLang ``glm4_moe.GlmMoeDsaForCausalLM(DeepseekV2ForCausalLM)`` builds
    ``deepseek_v2.DeepseekV2DecoderLayer`` layers, while ``glm4_moe`` defines its own, unused here,
    ``Glm4MoeDecoderLayer``). When the home module differs from the registered class's module, only the
    home module's candidates can be the layer: a unique one there is returned, else None (the plan agent
    then picks by hand from every candidate listed)."""
    import torch
    from sglang.srt.models.registry import ModelRegistry
    try:
        model_cls, _ = ModelRegistry.resolve_model_cls([architecture])
    except Exception:
        return None, []
    home = next((k for k in model_cls.__mro__ if any(h in vars(k) for h in MODEL_BUILD_HOOKS)), model_cls).__module__
    by_mod = {}
    for mod_name in dict.fromkeys([home, model_cls.__module__]):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        by_mod[mod_name] = [f"{mod_name}:{n}" for n in sorted(
            n for n, c in vars(mod).items()
            if isinstance(c, type) and issubclass(c, torch.nn.Module) and c.__module__ == mod_name
            and n.endswith("DecoderLayer"))]
    cands = [c for cs in by_mod.values() for c in cs]
    own = by_mod.get(home, [])
    return (own[0] if len(own) == 1 else None), cands


def sglang_serve_command(model_dir, tp, port, serve_args, max_len, python="python3", eager_flags=None,
                         eager_flags_fn=None):
    """The capture server: the deployed flags, eager (``sglang_eager_flags``: ``--disable-cuda-graph``, or
    the per-phase pair where the launcher removed it; the recorder clones tensors, which a captured graph
    cannot do; the triton decode kernels and their metadata are the same with and without graphs), its own
    port / name, and a context long enough for the buckets. ``eager_flags``: given, else detected
    (``eager_flags_fn``, default ``sglang_eager_flags``)."""
    eager = list(eager_flags) if eager_flags is not None else (eager_flags_fn or sglang_eager_flags)()
    extra = [a for a in serve_args if a not in LEGACY_EAGER + PHASE_EAGER]
    extra = UC.strip_flag_values(extra, GRAPH_SELECTORS)
    cmd = [python, "-m", "sglang.launch_server", "--model-path", model_dir]
    if not UC.has_flag(extra, "--tp", "--tp-size", "--tensor-parallel-size"):
        cmd += ["--tp-size", str(tp)]
    cmd += ["--host", "127.0.0.1", "--port", str(port), "--served-model-name", "mk_capture"] + eager
    # The deployed flags may name the served model / port too; ours win (argparse keeps the last).
    extra = UC.strip_flag_values(extra, ("--host", "--port", "--served-model-name", "--model-path", "--model"))
    if not UC.has_flag(extra, "--context-length"):
        cmd += ["--context-length", str(max_len)]
    return cmd + extra


# ---------------------------------------------------------------------------------------------------------------
# negative-control bodies (freeze_layer.render_control) that differ for SGLang (moved from frameworks.py). Same
# semantics as the vLLM ones: skip_all_reduce = every tensor-parallel all-reduce inside the layer returns its input
# (each rank keeps its partial sum); kv_scale = the fp8 KV value (de)quant scale scaled by FACTOR.
# ---------------------------------------------------------------------------------------------------------------

SKIP_ALL_REDUCE = '''    from sglang.srt.distributed import parallel_state as ps
    groups = [ps.get_tp_group()]
    for name in ("get_attn_tp_group", "get_moe_tp_group"):
        fn = getattr(ps, name, None)
        try:
            g2 = fn() if fn is not None else None
        except Exception:
            g2 = None
        if g2 is not None and all(g2 is not g for g in groups):
            groups.append(g2)
    saved = []
    for g in groups:
        saved.append((g, "all_reduce" in g.__dict__, g.__dict__.get("all_reduce")))
        g.all_reduce = lambda x, *a, **k: x
    try:
        yield
    finally:
        for g, had, orig in saved:
            if had:
                g.all_reduce = orig
            else:
                del g.all_reduce
'''

SKIP_ALL_REDUCE_FUSED = '''    from sglang.srt.distributed import parallel_state as ps
    groups = [ps.get_tp_group()]
    for name in ("get_attn_tp_group", "get_moe_tp_group"):
        fn = getattr(ps, name, None)
        try:
            g2 = fn() if fn is not None else None
        except Exception:
            g2 = None
        if g2 is not None and all(g2 is not g for g in groups):
            groups.append(g2)
    saved = []
    # the plain all-reduce returns its input; the fused all-reduce + RMSNorm entry points (a deployment with the
    # custom all-reduce fusion reduces through them, not through all_reduce) return None, which SGLang documents as
    # "backend cannot service the request" and answers with its unfused fallback -- through the patched all_reduce
    patch = {"all_reduce": lambda x, *a, **k: x}
    for name in ("fused_allreduce_rmsnorm", "fused_allreduce_rmsnorm_quant_per_group"):
        patch[name] = lambda *a, **k: None
    for g in groups:
        for name, fn in patch.items():
            if name != "all_reduce" and not hasattr(g, name):
                continue
            saved.append((g, name, name in g.__dict__, g.__dict__.get(name)))
            setattr(g, name, fn)
    try:
        yield
    finally:
        for g, name, had, orig in saved:
            if had:
                setattr(g, name, orig)
            else:
                delattr(g, name)
'''

KV_SCALE = '''    attn = _get(layer, PATH)
    t = attn.v_scale.data if torch.is_tensor(getattr(attn, "v_scale", None)) else None
    saved = t.clone() if t is not None else None
    saved_f = getattr(attn, "v_scale_float", None)
    if t is not None:
        t.mul_(FACTOR)
    if saved_f is not None:
        attn.v_scale_float = saved_f * FACTOR
    try:
        yield
    finally:
        if t is not None:
            t.copy_(saved)
        if saved_f is not None:
            attn.v_scale_float = saved_f
'''

CONTROL_BODIES = {"skip_all_reduce": SKIP_ALL_REDUCE, "kv_scale": KV_SCALE}
# Additional control kinds (freeze_layer generate, SGLang): ``skip_all_reduce_fused`` = SKIP_ALL_REDUCE plus the fused
# all-reduce + RMSNorm entry points answering "cannot service" (None), so a deployment that reduces through them (the
# custom all-reduce fusion) falls back through the patched all_reduce. A superset: without those entry points it is
# SKIP_ALL_REDUCE.
# ``kv_read_scale`` (freeze_layer generate, an fp8 MLA latent cache whose V is a view of K): the layer's cache as the
# attention READS it (``token_to_kv_pool.get_key_buffer(<this layer>)``) scaled by FACTOR -- what a wrong fp8 KV dequant
# scale does on any backend, whether it multiplies by ``k_scale`` (aiter mla_decode), ``v_scale`` or by nothing (the
# Triton DSA decode reads the fp8 latent unscaled). Replaces ``wrong_v_scale`` there: V has no scale of its own.
KV_READ_SCALE = '''    from sglang.srt.model_executor import forward_context as _fc
    attn = _get(layer, PATH)
    pool = _fc.get_token_to_kv_pool()
    lid = int(attn.layer_id)
    orig = pool.get_key_buffer
    had = "get_key_buffer" in vars(pool)

    def _scaled(layer_id, *a, **k):
        buf = orig(layer_id, *a, **k)
        if int(layer_id) != lid:
            return buf
        return (buf.to(torch.float32) * FACTOR).to(buf.dtype)
    pool.get_key_buffer = _scaled
    try:
        yield
    finally:
        if had:
            pool.get_key_buffer = orig
        else:
            del pool.get_key_buffer
'''

EXTRA_CONTROL_BODIES = {"skip_all_reduce_fused": SKIP_ALL_REDUCE_FUSED, "kv_read_scale": KV_READ_SCALE}


# ---------------------------------------------------------------------------------------------------------------
# the harness worker's ServerArgs (moved from cases_sglang.py; cases_sglang keeps the names as delegations)
# ---------------------------------------------------------------------------------------------------------------

# ServerArgs fields of the deployed engine that the harness sets itself.
ENGINE_DROP = ("model_path", "served_model_name", "host", "port", "tokenizer_path", "load_format",
               "json_model_override_args", "max_total_tokens", "max_running_requests", "disable_cuda_graph",
               "skip_server_warmup", "cuda_graph_max_bs", "cuda_graph_bs", "enable_torch_compile",
               "base_gpu_id", "gpu_id_step", "dist_init_addr", "nccl_port", "swa_full_tokens_ratio",
               # the harness worker is eager: the per-phase graph switches / selectors of the capture command are
               # its own (an explicit backend selector would win over the off-switches)
               "disable_decode_cuda_graph", "disable_prefill_cuda_graph", "cuda_graph_backend_decode",
               "cuda_graph_backend_prefill", "cuda_graph_config")


def server_args_field_set(cls):
    """The constructor field names of SGLang's ``ServerArgs`` (a dataclass in older SGLang, a ``msgspec``
    Struct -- ``__struct_fields__`` -- in newer), or None when neither tells (``cases_sglang.server_args_fields``)."""
    import dataclasses
    if dataclasses.is_dataclass(cls):
        return {f.name for f in dataclasses.fields(cls)}
    names = getattr(cls, "__struct_fields__", None)
    return set(names) if names else None


def eager_kwargs(fields):
    """The ``ServerArgs`` kwargs of an eager worker (no decode / prefill CUDA graph), by capability ``eager_field``
    of ``fields``: the global ``disable_cuda_graph`` field while it exists (unchanged from before; also when
    ``fields`` is None), else the per-phase fields; neither -> ``UnknownInterface`` (a RuntimeError)."""
    if _variant("eager_field", fields) == "legacy":
        return {"disable_cuda_graph": True}
    return {k: True for k in ("disable_decode_cuda_graph", "disable_prefill_cuda_graph")}


def server_args_kwargs(fields, engine, harness, drop=ENGINE_DROP):
    """(kwargs, dropped): the deployed engine's kwargs minus the ones the harness sets itself (``ENGINE_DROP``),
    then the harness's own; keys that are not ``ServerArgs`` fields (argparse-only dests: SGLang's own
    ``from_cli_args`` skips them too) are dropped and returned. ``fields`` None: nothing is filtered."""
    kw = {k: v for k, v in dict(engine or {}).items() if k not in drop}
    kw.update(harness)
    if fields is None:
        return kw, []
    dropped = sorted(k for k in kw if k not in fields)
    missing = sorted(k for k in harness if k not in fields)
    if missing:
        raise RuntimeError(f"ServerArgs of the installed SGLang has no field(s) {missing} the harness sets")
    return {k: v for k, v in kw.items() if k in fields}, dropped


# ---------------------------------------------------------------------------------------------------------------
# harness worker runtime, ForwardBatch, decode-KV allocation (moved from cases_sglang.LayerEnv, fw_port B phase 2;
# cases_sglang keeps alloc_memory_pool and the LayerEnv methods as delegations)
# ---------------------------------------------------------------------------------------------------------------

# SGLang's KV-pool sizing refuses when the GPUs filled up while this worker loaded (another process's allocations between
# its pre-load memory reading and the pool's): a ValueError, not a CUDA OOM -- yet the same condition.
NO_KV_MEMORY = ("leave no GPU memory for the KV cache", "Not enough memory", "not enough memory")

# The harness worker runtime below (as cases_sglang.SGLANG_READS declares them for LayerEnv).
SGLANG_READS_RUNTIME = {
    "sglang.srt.runtime_context": ["publish", "SpawnRanks", "get_model"],
    "sglang.srt.distributed.bootstrap": ["init_parallel_runtime"],
    "sglang.srt.distributed": ["get_tp_group"],
    "sglang.srt.distributed.parallel_state": ["graph_capture"],
    "sglang.srt.managers.tp_worker": ["TpModelWorker.alloc_memory_pool", "TpModelWorker.init_attention_backends"],
    "sglang.srt.model_executor.model_runner": ["ModelRunner.account_preloaded_weights"],
    "sglang.srt.model_executor.forward_batch_info": ["ForwardBatch", "ForwardMode.DECODE"],
    # kv_index_owner: RunnerIds (newer SGLang) or the older KVIndexTranslator, newest first
    "sglang.srt.mem_cache.kv.alloc.runner_ids": [("RunnerIds.bind_runner_slots",
                                                  "sglang.srt.mem_cache.kv_index_translator:KVIndexTranslator.bind_runner_slots")],
}


def alloc_memory_pool(worker, torch):
    """``worker.alloc_memory_pool()``; SGLang's "no GPU memory left for the KV cache" refusal re-raised as the CUDA
    out-of-memory error it is (``torch.cuda.OutOfMemoryError``, "out of memory" in its text), so a caller's generic
    full-GPU handling applies to an SGLang leg as to a vLLM one (``mp_harness.is_oom``: verify retries the pool with fewer
    pools alive). Anything else propagates unchanged."""
    try:
        worker.alloc_memory_pool()
    except ValueError as exc:
        if not any(m in str(exc) for m in NO_KV_MEMORY):
            raise
        raise torch.cuda.OutOfMemoryError(f"out of memory (SGLang KV-pool sizing): {exc}") from exc


def harness_server_args(model, world, engine, override_args, tokens, req_rows, *, fields_of=None, eager=None,
                        kwargs_of=None):
    """The harness worker's ``ServerArgs``: the task's pruned checkpoint (``load_format=auto``), eager
    (``eager_kwargs``), no warmup, the model config truncated by ``override_args()`` (a JSON string), the pool sized
    for ``tokens`` and ``req_rows`` request rows, full SWA ratio; the deployed engine's other fields
    (``server_args_kwargs``). ``fields_of`` / ``eager`` / ``kwargs_of``: the caller's names (cases_sglang's
    delegations, patch points as before the move)."""
    from sglang.srt.server_args import ServerArgs
    import sglang.srt.runtime_context  # noqa: F401  (imported here, before the field set, as before the move)
    fields = (fields_of or server_args_field_set)(ServerArgs)
    harness = dict(model_path=model, tp_size=world, load_format="auto", **(eager or eager_kwargs)(fields))
    harness.update(skip_server_warmup=True, json_model_override_args=override_args(),
                   max_total_tokens=tokens, max_running_requests=req_rows, swa_full_tokens_ratio=1.0)
    kw, dropped = (kwargs_of or server_args_kwargs)(fields, engine, harness)
    if dropped:
        print(f"[cases_sglang] engine keys that are not ServerArgs fields, not passed: {dropped}", file=sys.stderr)
    return ServerArgs(**kw)


def publish_runtime(server_args, rank, local):
    """Publish the server args as this rank's scheduler (``runtime_context.publish`` + ``SpawnRanks``) and start the
    parallel runtime (``init_parallel_runtime``: distributed, TP groups, the custom all-reduce) on ``MASTER_PORT``.
    Returns ``(port, runtime_context.get_model)``."""
    from sglang.srt.runtime_context import publish, SpawnRanks, get_model
    publish(server_args, role="scheduler", ranks=SpawnRanks(world_rank=rank, dp_rank=None, gpu_id=local))
    from sglang.srt.distributed.bootstrap import init_parallel_runtime
    port = int(os.environ["MASTER_PORT"])
    init_parallel_runtime(server_args=server_args, device="cuda", dist_port=port)
    return port, get_model


def worker_class():
    """SGLang's ``TpModelWorker`` (imported by the caller before it starts its ``worker_s`` clock, as before the move)."""
    from sglang.srt.managers.tp_worker import TpModelWorker
    return TpModelWorker


def start_worker(server_args, local, port, torch, alloc_pool=None, worker_cls=None):
    """A real ``TpModelWorker`` (the model loaded from the checkpoint, preloaded weights accounted, the KV pool
    (``alloc_pool``: the caller's ``alloc_memory_pool``), the attention backends). Returns ``(worker, model_runner)``.
    ``worker_cls``: :func:`worker_class`, already imported (default: imported here)."""
    TpModelWorker = worker_cls or worker_class()
    w = TpModelWorker(server_args, gpu_id=local, nccl_port=port + 1)
    mr = w.model_runner
    mr.account_preloaded_weights(w.preloaded_weights_bytes)
    (alloc_pool or alloc_memory_pool)(w, torch)
    w.init_attention_backends()
    return w, mr


def tp_group():
    """This rank's SGLang TP group (``get_tp_group``)."""
    from sglang.srt.distributed import get_tp_group
    return get_tp_group()


def graph_capture_context():
    """SGLang's ``graph_capture()`` context."""
    from sglang.srt.distributed.parallel_state import graph_capture
    return graph_capture()


def kv_index_owner(runner):
    """The model runner's KV index owner, which binds a batch's KV locations: ``runner.runner_ids`` (``RunnerIds``,
    newer SGLang) or, on a build without it, ``runner.kv_index_translator`` (``KVIndexTranslator``). Both offer
    ``own_plan(fb)`` (whose plan ``.bind(fb, owner)``) and ``bind_runner_slots(fb)``. A capability probe (declared in
    ``SGLANG_READS_RUNTIME``), never a version check."""
    owner = getattr(runner, "runner_ids", None)
    if owner is None:
        owner = getattr(runner, "kv_index_translator", None)
    if owner is None:
        raise RuntimeError("SGLang ModelRunner has neither runner_ids nor kv_index_translator: cannot bind the "
                           "batch's KV locations (fw_sglang.kv_index_owner)")
    return owner


def decode_forward_batch(runner, req_rows, seq_lens, out_full, device):
    """A decode ``ForwardBatch`` as SGLang's decode graph runner builds it (one token per row: ``req_rows`` request
    rows, ``seq_lens`` lengths after this step, ``out_full`` the rows the step writes), its runner slots bound."""
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    n = len(seq_lens)
    sl = torch.tensor([int(s) for s in seq_lens], dtype=torch.int64, device=device)
    fb = ForwardBatch(
        forward_mode=ForwardMode.DECODE, batch_size=n,
        input_ids=torch.zeros(n, dtype=torch.int64, device=device),
        req_pool_indices=torch.tensor(req_rows, dtype=torch.int64, device=device),
        seq_lens=sl, seq_lens_cpu=sl.cpu(), orig_seq_lens=sl.to(torch.int32),
        out_cache_loc=out_full.to(torch.int64), seq_lens_sum=int(sum(int(s) for s in seq_lens)),
        return_logprob=False, positions=(sl - 1).clamp(min=0),
        spec_algorithm=runner.spec_algorithm, global_forward_mode=ForwardMode.DECODE)
    kv_index_owner(runner).bind_runner_slots(fb)
    return fb


def free_req_rows(r2t, n_rows):
    """The request rows the harness may hand out: the pool's ``free_slots`` (else rows 1 .. n_rows - 1)."""
    return list(getattr(r2t, "free_slots", range(1, n_rows)))


def take_req_row(free_rows, r2t):
    """One request row from ``free_rows`` (the harness's list), also taken out of the pool's ``free_slots``."""
    if not free_rows:
        raise RuntimeError("cases_sglang: out of request rows (HARNESS_REQ_ROWS)")
    row = free_rows.pop(0)
    fs = getattr(r2t, "free_slots", None)
    if isinstance(fs, list) and row in fs:
        fs.remove(row)
    return int(row)


def give_req_rows(free_rows, r2t, rows):
    """Request rows back to ``free_rows`` and to the pool's ``free_slots``."""
    fs = getattr(r2t, "free_slots", None)
    for r in rows:
        free_rows.append(int(r))
        if isinstance(fs, list) and int(r) not in fs:
            fs.append(int(r))


def alloc_tokens(alloc, n, device):
    """``n`` token rows from the worker's token-to-KV allocator (int64 on ``device``).

    A paged allocator (``page_size`` > 1, e.g. SGLang's DSA pool at 64) hands out whole pages and floors the request
    (``num_pages = need_size // page_size``), so ``n`` is rounded up to whole pages and the first ``n`` rows are
    returned; its ``free`` releases every page an index touches, so freeing these ``n`` rows frees the padding too."""
    n = int(n)
    ps = getattr(alloc, "page_size", 1)
    ps = ps if isinstance(ps, int) and ps > 0 else 1      # an allocator without an int page size: token-granular
    want = -(-n // ps) * ps
    ids = alloc.alloc(want)
    if ids is None:
        raise RuntimeError(f"cases_sglang: the KV pool has no {want} free tokens (max_total_tokens)")
    if want != n:
        if ids.numel() < n:
            raise RuntimeError(f"cases_sglang: the KV allocator returned {ids.numel()} rows for {want} requested "
                               f"(page_size {ps})")
        ids = ids[:n]
    return ids.to(device=device, dtype=__import__("torch").int64)


# ---------------------------------------------------------------------------------------------------------------
# decode-probe extras (MK_FW_PROBE_DUMP; layer_capture_sglang.kv_window_extra calls this only when the variable is set)
# ---------------------------------------------------------------------------------------------------------------

# Read only when MK_FW_PROBE_DUMP is set (a failure is recorded, never raised).
SGLANG_READS_PROBE = {
    "sglang.srt.model_executor.forward_context": ["get_token_to_kv_pool", "get_req_to_token_pool"],
    "sglang.srt.model_executor.forward_batch_info": [("ForwardBatch.residual_stream", None)],
}

def probe_forward_batch(fb):
    """The decode call's ``ForwardBatch``: class, field names, forward mode, the residual stream's type (the owed
    all-reduce protocol)."""
    fm = getattr(fb, "forward_mode", None)
    rs = getattr(fb, "residual_stream", None)
    return {"class": UC.type_name(fb), "fields": UC.field_names(fb),
            "forward_mode": getattr(fm, "name", None) or str(fm),
            "residual_stream": None if rs is None else UC.type_name(rs)}


def probe_req_to_token():
    from sglang.srt.model_executor import forward_context as F
    pool = F.get_req_to_token_pool()
    return {"pool": UC.type_name(pool), "req_to_token": UC.describe(getattr(pool, "req_to_token", None))}


def probe_kv(layer, find_attention):
    """This layer's K / V pool buffers (shape, stride, dtype) and the pool class (``find_attention(layer, pool)`` =
    ``layer_capture_sglang.find_attention``)."""
    from sglang.srt.model_executor import forward_context as F
    pool = F.get_token_to_kv_pool()
    out = {"pool": UC.type_name(pool)}
    name, attn = find_attention(layer, pool)
    if attn is None:
        out["error"] = "no RadixAttention-like submodule"
        return out
    lid = int(attn.layer_id)
    out.update(attn_module=name, attn_class=UC.type_name(attn), layer_id=lid,
               k_buffer=UC.describe(pool.get_key_buffer(lid)), v_buffer=UC.describe(pool.get_value_buffer(lid)))
    mapping = getattr(pool, "layers_mapping", None)
    if isinstance(mapping, dict) and lid in mapping:
        out["layers_mapping"] = UC.describe(mapping[lid])
    return out


def probe_tp():
    from sglang.srt.distributed import get_tp_group
    g = get_tp_group()
    out = {"class": UC.type_name(g), "world_size": getattr(g, "world_size", None),
           "rank_in_group": getattr(g, "rank_in_group", None), "rank": getattr(g, "rank", None),
           "unique_name": getattr(g, "unique_name", None)}
    try:
        import torch.distributed as dist
        out["device_group_backend"] = str(dist.get_backend(g.device_group))
    except Exception as exc:  # noqa: BLE001
        out["device_group_backend_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return out


def dump_decode_extra(layer, args, kwargs, fb=None, find_attention=None, out_dir=None, rank=None):
    """``ut_contract.dump_decode_extra`` with the SGLang sections (``forward_batch``, ``req_to_token``, ``kv``,
    ``tp``): once per process, ``$MK_FW_PROBE_DUMP/decode_extra.rank<r>.json``. Record only."""
    sections = {"forward_batch": lambda: probe_forward_batch(fb), "req_to_token": probe_req_to_token, "tp": probe_tp}
    if find_attention is not None:
        sections["kv"] = lambda: probe_kv(layer, find_attention)
    return UC.dump_decode_extra(SHIM, layer, args, kwargs, sections, out_dir=out_dir, rank=rank)
