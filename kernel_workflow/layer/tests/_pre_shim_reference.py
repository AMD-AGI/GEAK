"""Verbatim copies of the harness functions fw_port B moved into the framework shims (fw_vllm.py / fw_sglang.py), as
they were at the pre-move commit (fw-port-b HEAD 3a88ac94): the oracle tests/test_fw_shims.py compares the shims
against (same framework calls, same order, same arguments, same results on fake old- and new-API module trees).
Generated with ``git show 3a88ac94:<file>``; never edit by hand. Not a test module (no ``test_`` prefix)."""
# flake8: noqa
from __future__ import annotations

import importlib
import json
import os

# ---- layer_capture.py (vLLM KV-cache API compatibility) ----
def _vllm_mod(name):
    """``importlib.import_module(name)`` (honours a module a test placed in ``sys.modules``)."""
    return importlib.import_module(name)


def _accepts(fn, name):
    """Whether callable ``fn`` takes a parameter ``name`` (or ``**kwargs``)."""
    import inspect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def vllm_kv_layer_configs(vllm_config):
    """``({layer name: KVCacheSpec}, {layer name: KVCacheLayerConfig} | None)`` of every layer owning a KV cache, as
    the worker computes them (``get_kv_cache_layer_configs``; a vLLM without layer configs: ``get_kv_cache_spec`` and
    None)."""
    au = _vllm_mod("vllm.v1.worker.gpu.attn_utils")
    get_configs = getattr(au, "get_kv_cache_layer_configs", None)
    if get_configs is not None:
        configs = dict(get_configs(vllm_config))
        return {n: c.spec for n, c in configs.items()}, configs
    return dict(au.get_kv_cache_spec(vllm_config)), None


def module_kv_spec(module, vllm_config, layer_name=None):
    """``(spec | None, layer config | None)`` of one KV-cache module as the worker computes it: the module's
    ``get_kv_cache_config`` (else ``get_kv_cache_spec``), then its backend's customisation of an attention spec
    (``customize_layer_config`` / ``customize_attention_spec``). A customisation that fails leaves the module's own
    spec (as ``kv_specs`` always did)."""
    if hasattr(module, "get_kv_cache_config"):
        cfg = module.get_kv_cache_config(vllm_config)
        if cfg is None:
            return None, None
        try:
            wu = _vllm_mod("vllm.v1.worker.utils")
            cfg = wu.customize_layer_config(module.get_attn_backend(), cfg, layer_name)
        except Exception:
            pass
        return cfg.spec, cfg
    spec = module.get_kv_cache_spec(vllm_config)
    try:
        AttentionSpec = _vllm_mod("vllm.v1.kv_cache_interface").AttentionSpec
        if isinstance(spec, AttentionSpec):
            spec = _customize_attention_spec(module.get_attn_backend(), spec, layer_name)
    except Exception:
        pass
    return spec, None


def _customize_attention_spec(backend, spec, layer_name):
    fn = None
    for mod in ("vllm.v1.worker.gpu.attn_utils", "vllm.v1.worker.utils"):
        try:
            fn = getattr(_vllm_mod(mod), "customize_attention_spec", None)
        except ImportError:
            fn = None
        if fn is not None:
            break
    if fn is None:
        raise ImportError("no customize_attention_spec in this vLLM")
    if _accepts(fn, "layer_name"):
        return fn(backend, spec, layer_name)
    return fn(backend, spec)


def kv_group_specs(group):
    """{layer name: spec} of one engine-core KV-cache group (``kv_cache_specs``; older: the group's
    ``kv_cache_spec``, per layer when it is a ``UniformTypeKVCacheSpecs``)."""
    per = getattr(group, "kv_cache_specs", None)
    if isinstance(per, dict):
        return {n: per[n] for n in group.layer_names if n in per}
    gs = group.kv_cache_spec
    per = getattr(gs, "kv_cache_specs", None)
    return {n: per[n] if isinstance(per, dict) and n in per else gs for n in group.layer_names}


def vllm_served_kv(vllm_config, specs, configs=None):
    """{layer name: (spec, group)} as the engine core allocates them: the layers of the whole model grouped
    (``get_global_kv_cache_groups``: a hybrid model's unified block size, e.g. MiMo's full-attention layers in
    32-token blocks next to its sliding-window layers); None when this vLLM has no such API. ``configs``
    (``vllm_kv_layer_configs``) are required by a vLLM whose grouping takes layer configs."""
    try:
        planning = _vllm_mod("vllm.v1.core.kv_cache_planning")
    except ImportError:
        return None
    fn = getattr(planning, "get_global_kv_cache_groups", None)
    if fn is None:
        return None
    if _accepts(fn, "layer_configs"):
        if configs is None:
            raise RuntimeError("this vLLM groups KV caches by layer config (get_global_kv_cache_groups(layer_configs)) "
                               "but none were computed (vllm_kv_layer_configs)")
        groups = fn(vllm_config, [dict(configs)])
    else:
        groups = fn(vllm_config, [dict(specs)])
    out = {}
    for g in groups:
        for n, s in kv_group_specs(g).items():
            out[n] = (s, g)
    return out


def vllm_resolve_kv_layout(vllm_config, backends, specs, configs=None):
    """The KV-cache layout the engine core resolves for these backends and caches (the config's, else
    ``resolve_kv_cache_layout`` over ``get_supported_kv_cache_layouts``); None on a vLLM without layouts.
    ``specs`` / ``configs``: the caches, in the form this vLLM's resolver takes (``kv_cache_specs`` /
    ``layer_configs``)."""
    try:
        bu = _vllm_mod("vllm.v1.attention.backends.utils")
    except ImportError:
        return None
    supported = getattr(bu, "get_supported_kv_cache_layouts", None)
    resolve = getattr(bu, "resolve_kv_cache_layout", None)
    if supported is None or resolve is None:
        return None
    cc = vllm_config.cache_config
    if getattr(cc, "kv_cache_layout", None) is None:
        names = [lay.name for lay in supported(list(backends))]
        if _accepts(resolve, "layer_configs"):
            if configs is None:
                raise RuntimeError("this vLLM resolves the KV-cache layout from layer configs "
                                   "(resolve_kv_cache_layout(layer_configs)) but none were computed")
            resolve(vllm_config, [names], list(configs))
        else:
            resolve(vllm_config, [names], list(specs))
    return cc.get_resolved_kv_cache_layout()


def manager_sliding_window(layer_config):
    """The sliding window (tokens) of a layer config's allocation policy (``manager_config.params.sliding_window``,
    where a vLLM with layer configs keeps what an older vLLM's ``SlidingWindowSpec.sliding_window`` held); None
    without one."""
    params = getattr(getattr(layer_config, "manager_config", None), "params", None)
    w = getattr(params, "sliding_window", None)
    return int(w) if isinstance(w, int) and not isinstance(w, bool) and w > 0 else None


def kv_uses_slot_mapping(spec, layer_config=None):
    """Whether the worker writes a per-token slot mapping for this cache: the spec's ``uses_slot_mapping`` and, on a
    vLLM with layer configs, its manager's (``manager_cls.uses_slot_mapping``, e.g. a circular buffer has none)."""
    ok = bool(getattr(spec, "uses_slot_mapping", True))
    if layer_config is not None:
        mgr = getattr(getattr(layer_config, "manager_config", None), "manager_cls", None)
        ok = ok and bool(getattr(mgr, "uses_slot_mapping", True))
    return ok


def kv_served_uses_slot_mapping(spec, layer_config=None, group=None):
    """``kv_uses_slot_mapping`` of a cache whose engine-core group is known. A vLLM whose groups decide the slot
    mapping (``KVCacheGroup.uses_slot_mapping``: the manager's and ANY spec's of the group) writes one for every layer
    of the group; the harness decides per layer, so a group that disagrees with the layer's own flag (a
    self-addressed spec grouped with slot-mapped ones) raises ValueError instead of replaying another write.
    A group without the flag (an older vLLM decides per spec) or no group: the per-layer flag."""
    ok = kv_uses_slot_mapping(spec, layer_config)
    gflag = getattr(group, "uses_slot_mapping", None) if group is not None else None
    if isinstance(gflag, bool) and gflag != ok:
        raise ValueError(f"the cache's engine-core group {'writes' if gflag else 'has no'} slot mapping but its own "
                         f"spec / manager say {ok}: a group mixing slot-mapped and self-addressed caches is not "
                         "replayed")
    return ok


def one_layer_kv_group(name, layer_config):
    """The engine-core group of one layer (``KVCacheGroup.from_layers``) on a vLLM with layer configs, else None."""
    if layer_config is None:
        return None
    kvi = _vllm_mod("vllm.v1.kv_cache_interface")
    grp = getattr(kvi, "KVCacheGroup", None)
    if grp is None or not hasattr(grp, "from_layers"):
        return None
    return grp.from_layers({name: layer_config})


def create_group_builders(group, vllm_config, device, kernel_block_size=None, kv_cache_group=None):
    """``group.create_metadata_builders`` as ``init_attn_backend`` calls it (``kv_cache_group``: the group's
    engine-core KV-cache group, passed only to a vLLM that takes it)."""
    kw = {"kernel_block_size": kernel_block_size}
    if kv_cache_group is not None and _accepts(group.create_metadata_builders, "kv_cache_group"):
        kw["kv_cache_group"] = kv_cache_group
    group.create_metadata_builders(vllm_config, device, **kw)
    return group



# ---- frameworks.py (SGLang block) ----
# Capture / deployment flags that are not engine configuration.
_SGL_DROP = ("model_path", "served_model_name", "host", "port", "tokenizer_path")


def _sgl_parser():
    import argparse
    from sglang.srt.server_args import ServerArgs
    p = argparse.ArgumentParser(add_help=False)
    ServerArgs.add_cli_args(p)
    return p


def sglang_engine_kwargs(argv, model):
    """``ServerArgs`` fields (by argparse dest) that differ from the defaults for an SGLang
    ``launch_server`` flag list, plus the flags argparse did not know. Parsed with ``add_cli_args``
    only: building ``ServerArgs`` runs its hardware probing post-init, which a plan must not do."""
    p = _sgl_parser()
    ns, unknown = p.parse_known_args(["--model-path", model] + list(argv))
    d = vars(p.parse_args(["--model-path", model]))
    out = {}
    for k, v in vars(ns).items():
        if k in _SGL_DROP or v == d.get(k) or v is None or v == "":
            continue
        try:
            json.dumps(v)
        except TypeError:
            continue
        out[k] = v
    return out, [u for u in unknown if str(u).startswith("-")]


# The eager switches of an SGLang launch: the legacy global flag (deprecated, then removed from the CLI in
# SGLang 1.0 while the ``disable_cuda_graph`` field stayed) and the per-phase flags that replaced it.
SGL_LEGACY_EAGER = ("--disable-cuda-graph",)
SGL_PHASE_EAGER = ("--disable-decode-cuda-graph", "--disable-prefill-cuda-graph")
# Explicit per-phase graph selectors win over the off-switches (SGLang's cuda_graph_hook): a capture
# server drops them so it stays eager whatever the deployed flags select.
SGL_GRAPH_SELECTORS = ("--cuda-graph-backend-decode", "--cuda-graph-backend-prefill", "--cuda-graph-config")


def _sgl_accepts(parser, argv):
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


def sglang_eager_flags(parser=None):
    """The flags that make the installed ``sglang.launch_server`` eager (no decode / prefill CUDA graph),
    by feature detection on its own argument parser, not its version string: ``--disable-cuda-graph`` while
    the launcher accepts it (older SGLang: the capture command and its meta stay exactly as before), else the
    per-phase pair (SGLang 1.0 removed the global flag). No importable SGLang (CPU tooling) -> the legacy flag."""
    if parser is None:
        try:
            parser = _sgl_parser()
        except Exception:
            return list(SGL_LEGACY_EAGER)
    base = ["--model-path", "/nonexistent"]
    if _sgl_accepts(parser, base + list(SGL_LEGACY_EAGER)):
        return list(SGL_LEGACY_EAGER)
    if _sgl_accepts(parser, base + list(SGL_PHASE_EAGER)):
        return list(SGL_PHASE_EAGER)
    raise RuntimeError("the installed sglang.launch_server accepts neither --disable-cuda-graph nor "
                       "--disable-decode-cuda-graph --disable-prefill-cuda-graph: no eager capture server")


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
    import json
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


def sglang_deployed_regime(serve_flags, env, model, tp):
    eng, _ = sglang_engine_kwargs(serve_flags, model)
    eager = sglang_decode_eager(eng)
    reg = {"framework": "sglang", "cuda_graph": not eager, "enforce_eager": eager,
           "kv_cache_dtype": str(eng.get("kv_cache_dtype") or "auto"),
           "env": dict(env), "serve_flags": list(serve_flags), "deployed_engine": eng}
    for k in ("attention_backend", "decode_attention_backend", "prefill_attention_backend", "moe_runner_backend"):
        if eng.get(k):
            reg[k] = eng[k]
    if not eager:
        reg["cuda_graph_mode"] = "FULL (one decode graph per padded batch size)"
    return reg


def sglang_layer_class(architecture):
    """(``module:Class`` or None, candidates) of the SGLang decoder layer of an architecture: the
    ``*DecoderLayer`` nn.Module classes defined in the module of the registered model class."""
    import importlib
    import torch
    from sglang.srt.models.registry import ModelRegistry
    try:
        model_cls, _ = ModelRegistry.resolve_model_cls([architecture])
    except Exception:
        return None, []
    mod_name = model_cls.__module__
    mod = importlib.import_module(mod_name)
    cands = sorted(n for n, c in vars(mod).items()
                   if isinstance(c, type) and issubclass(c, torch.nn.Module) and c.__module__ == mod_name
                   and n.endswith("DecoderLayer"))
    cands = [f"{mod_name}:{n}" for n in cands]
    return (cands[0] if len(cands) == 1 else None), cands


def _has_flag(args, *names):
    return any(a == n or a.startswith(n + "=") for a in args for n in names)



# ---- frameworks.py (vLLM capture command) ----
_MM_CONFIG_KEYS = ("vision_config", "audio_config", "visual", "speech_config")


def is_multimodal(model_dir):
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        return False
    return any(isinstance(cfg.get(k), dict) for k in _MM_CONFIG_KEYS)


def serve_command(model_dir, tp, port, serve_args, max_model_len, text_only=False):
    cmd = ["vllm", "serve", model_dir, "--tensor-parallel-size", str(tp), "--port", str(port),
           "--served-model-name", "mk_capture", "--enforce-eager", "-O0"]
    extra = [a for a in serve_args if a not in ("--enforce-eager", "-O0")]
    if not _has_flag(extra, "--max-model-len"):
        cmd += ["--max-model-len", str(max_model_len)]
    # Encoders do not touch a decoder layer; skipping them skips minutes of encoder-cache profiling.
    if text_only and not _has_flag(extra, "--language-model-only", "--limit-mm-per-prompt"):
        cmd.append("--language-model-only")
    return cmd + extra


def sglang_serve_command(model_dir, tp, port, serve_args, max_len, python="python3", eager_flags=None):
    """The capture server: the deployed flags, eager (``sglang_eager_flags``: ``--disable-cuda-graph``, or
    the per-phase pair where the launcher removed it; the recorder clones tensors, which a captured graph
    cannot do; the triton decode kernels and their metadata are the same with and without graphs), its own
    port / name, and a context long enough for the buckets. ``eager_flags``: given, else detected."""
    eager = list(eager_flags) if eager_flags is not None else sglang_eager_flags()
    extra = [a for a in serve_args if a not in SGL_LEGACY_EAGER + SGL_PHASE_EAGER]
    extra = _strip_flag_values(extra, SGL_GRAPH_SELECTORS)
    cmd = [python, "-m", "sglang.launch_server", "--model-path", model_dir]
    if not _has_flag(extra, "--tp", "--tp-size", "--tensor-parallel-size"):
        cmd += ["--tp-size", str(tp)]
    cmd += ["--host", "127.0.0.1", "--port", str(port), "--served-model-name", "mk_capture"] + eager
    # The deployed flags may name the served model / port too; ours win (argparse keeps the last).
    extra = _strip_flag_values(extra, ("--host", "--port", "--served-model-name", "--model-path", "--model"))
    if not _has_flag(extra, "--context-length"):
        cmd += ["--context-length", str(max_len)]
    return cmd + extra


def _strip_flag_values(args, names):
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a in names:
            skip = True
            continue
        if any(a.startswith(n + "=") for n in names):
            continue
        out.append(a)
    return out



# ---- frameworks.py (control bodies) ----
SGL_SKIP_ALL_REDUCE = '''    from sglang.srt.distributed import parallel_state as ps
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

SGL_KV_SCALE = '''    attn = _get(layer, PATH)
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


# ---- freeze_layer.py (engine args / regime) ----
_DROP_ENGINE = ("model", "served_model_name")


def engine_kwargs(argv, model):
    """EngineArgs kwargs that differ from the defaults for a ``vllm serve`` flag list (unknown
    flags such as --port are ignored). JSON-serializable values only."""
    import dataclasses
    from vllm.engine.arg_utils import EngineArgs
    try:
        from vllm.utils.argparse_utils import FlexibleArgumentParser
    except ImportError:
        from vllm.utils import FlexibleArgumentParser
    p = FlexibleArgumentParser()
    p = EngineArgs.add_cli_args(p) or p
    ns, _ = p.parse_known_args(["--model", model] + list(argv))
    ea, d = EngineArgs.from_cli_args(ns), EngineArgs(model=model)
    out = {}
    for f in dataclasses.fields(EngineArgs):
        a = getattr(ea, f.name)
        if f.name in _DROP_ENGINE or a == getattr(d, f.name) or a is None or a == "":
            continue
        try:
            json.dumps(a)
        except TypeError:
            continue
        out[f.name] = a
    return out


def deployed_regime(serve_flags, env, model, tp):
    eng = engine_kwargs(serve_flags, model)
    eager = bool(eng.get("enforce_eager"))
    reg = {"framework": "vllm", "cuda_graph": not eager, "enforce_eager": eager,
           "kv_cache_dtype": str(eng.get("kv_cache_dtype") or "auto"),
           "env": dict(env), "serve_flags": list(serve_flags), "deployed_engine": eng}
    if eng.get("moe_backend"):
        reg["moe_backend"] = eng["moe_backend"]
    if not eager:
        reg["cuda_graph_mode"] = "FULL_AND_PIECEWISE"
        for i, f in enumerate(serve_flags):
            if f.startswith("--compilation-config") or f == "-cc":
                reg["cuda_graph_mode"] = "see serve_flags " + " ".join(serve_flags[i:i + 2])
    return reg



# ---- cases_sglang.py (harness worker ServerArgs) ----
# ServerArgs fields of the deployed engine that the harness sets itself.
_ENGINE_DROP = ("model_path", "served_model_name", "host", "port", "tokenizer_path", "load_format",
                "json_model_override_args", "max_total_tokens", "max_running_requests", "disable_cuda_graph",
                "skip_server_warmup", "cuda_graph_max_bs", "cuda_graph_bs", "enable_torch_compile",
                "base_gpu_id", "gpu_id_step", "dist_init_addr", "nccl_port", "swa_full_tokens_ratio",
                # the harness worker is eager: the per-phase graph switches / selectors of the capture command are
                # its own (an explicit backend selector would win over the off-switches)
                "disable_decode_cuda_graph", "disable_prefill_cuda_graph", "cuda_graph_backend_decode",
                "cuda_graph_backend_prefill", "cuda_graph_config")
_SUBKEYS = ("text_config", "language_config", "llm_config")
HARNESS_REQ_ROWS = 256        # request slots of the harness worker (one per decode batch row it builds)


def server_args_fields(cls):
    """The constructor field names of SGLang's ``ServerArgs`` (a dataclass in older SGLang, a ``msgspec``
    Struct -- ``__struct_fields__`` -- in newer), or None when neither tells."""
    import dataclasses
    if dataclasses.is_dataclass(cls):
        return {f.name for f in dataclasses.fields(cls)}
    names = getattr(cls, "__struct_fields__", None)
    return set(names) if names else None


def eager_kwargs(fields):
    """The ``ServerArgs`` kwargs of an eager worker (no decode / prefill CUDA graph): the global
    ``disable_cuda_graph`` field while it exists (unchanged from before), else the per-phase fields."""
    if fields is None or "disable_cuda_graph" in fields:
        return {"disable_cuda_graph": True}
    kw = {k: True for k in ("disable_decode_cuda_graph", "disable_prefill_cuda_graph") if k in fields}
    if len(kw) != 2:
        raise RuntimeError("ServerArgs has neither disable_cuda_graph nor disable_{decode,prefill}_cuda_graph: "
                           "cannot build an eager harness worker")
    return kw


def server_args_kwargs(fields, engine, harness):
    """(kwargs, dropped): the deployed engine's kwargs minus the ones the harness sets itself (``_ENGINE_DROP``),
    then the harness's own; keys that are not ``ServerArgs`` fields (argparse-only dests: SGLang's own
    ``from_cli_args`` skips them too) are dropped and returned. ``fields`` None: nothing is filtered."""
    kw = {k: v for k, v in dict(engine or {}).items() if k not in _ENGINE_DROP}
    kw.update(harness)
    if fields is None:
        return kw, []
    dropped = sorted(k for k in kw if k not in fields)
    missing = sorted(k for k in harness if k not in fields)
    if missing:
        raise RuntimeError(f"ServerArgs of the installed SGLang has no field(s) {missing} the harness sets")
    return {k: v for k, v in kw.items() if k in fields}, dropped


