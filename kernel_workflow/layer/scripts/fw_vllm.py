#!/usr/bin/env python3
"""vLLM shim of the Freeze harness (fw_port B, DESIGN.md §2, docs/ut_contract.md): the code that knows vLLM's
internal interfaces, behind capability detectors (``CAPS``). Stdlib only at import time; every vLLM import happens
inside a function. Vendored into every task (``frameworks.SHIM_FILES``) and loaded BY PATH from the vendored modules
(``layer_capture``) through ``ut_contract.load_sibling``; the old public names stay in their old modules as one-line
delegations (``layer_capture.vllm_kv_layer_configs`` ..., ``frameworks.serve_command`` ...,
``freeze_layer.engine_kwargs`` / ``deployed_regime``).

Every branch on vLLM's interface variant goes through ``_variant(cap, *objects)`` = ``ut_contract.variant``: the
detector inspects the very object the branch is about to call (a module, a function, a group, a KV-cache module) --
attributes / signatures / fields only, never a version string -- and returns a known variant or None (an unknown
interface: ``ut_contract.UnknownInterface``). Without arguments a detector inspects the installed vLLM (what
fw_probe records in ``probe.json.capabilities``).

| cap | variants | inspected | selects (function: branch) |
|---|---|---|---|
| ``kv_api`` | ``layer_configs`` / ``spec`` | ``attn_utils.get_kv_cache_layer_configs`` / ``get_kv_cache_spec`` | ``vllm_kv_layer_configs``: which worker function computes the caches (and whether layer configs exist) |
| ``module_kv`` | ``config`` / ``spec`` | the KV module's (default ``Attention``'s) ``get_kv_cache_config`` / ``get_kv_cache_spec`` | ``module_kv_spec``: config path (+ ``customize_layer_config``) or spec path (+ ``customize_attention_spec``) |
| ``customize_config`` | ``worker_utils`` / ``absent`` | ``vllm.v1.worker.utils.customize_layer_config`` | ``module_kv_spec`` (config path): customise or keep the module's config |
| ``customize_spec`` | ``attn_utils`` / ``worker_utils`` / ``absent`` | where ``customize_attention_spec`` lives (attn_utils first, as the harness always looked) | ``module_kv_spec`` (spec path): which function customises, or none |
| ``customize_spec_arg`` | ``layer_name`` / ``backend_spec`` | whether that function takes ``layer_name`` | ``_customize_attention_spec``: 3- or 2-argument call |
| ``group_specs`` | ``specs_dict`` / ``single_spec`` | a group's ``kv_cache_specs`` dict / ``kv_cache_spec`` (default: ``KVCacheGroup`` / ``KVCacheGroupSpec`` fields) | ``kv_group_specs``: per-layer dict or one spec per group |
| ``group_from_layers`` | ``from_layers`` / ``absent`` | ``kv_cache_interface.KVCacheGroup.from_layers`` | ``one_layer_kv_group``: a one-layer engine-core group or None |
| ``global_groups_arg`` | ``layer_configs`` / ``kv_cache_specs`` (/ ``absent``) | parameters of ``get_global_kv_cache_groups`` | ``vllm_served_kv``: grouping input (``absent``: no grouping API, None as before) |
| ``resolve_layout_arg`` | ``layer_configs`` / ``kv_cache_specs`` (/ ``absent``) | parameters of ``resolve_kv_cache_layout`` | ``vllm_resolve_kv_layout``: resolver input (``absent``: no layouts, None as before) |
| ``builders_take_group`` | ``True`` / ``False`` | ``AttentionGroup.create_metadata_builders(kv_cache_group=)`` | ``create_group_builders``: pass the engine-core group or not |
| ``arg_parser`` | ``argparse_utils`` / ``utils`` | where ``FlexibleArgumentParser`` lives | ``engine_kwargs``: the parser class EngineArgs fills |
| ``window_source`` | ``spec`` / ``manager_params`` | ``SlidingWindowSpec`` / ``SlidingWindowManager.Params.sliding_window`` | recorded only (P5): the window of a layer config comes with ``module_kv == config`` (``manager_sliding_window``) |
| ``safe_path`` | ``env`` / ``none`` | ``PYTHONSAFEPATH`` support of this Python (>= 3.11) | recorded only (``mp_harness._leg_env`` sets it for every framework) |

Deliberate silent fallbacks of the pre-shim code are kept and recorded (``ut_contract.note`` / ``ran``): the
customisation of a module's spec / config that fails keeps the module's own; a vLLM without the grouping /
layout API (guarded import) gives None. Exception: the phase-2 blocks (``ir_defaults``, ``worker_numerics``,
``init_workspace``, ``cache_group``, ``share_builder_workspace``) keep their 6ad22dfb fallbacks verbatim and
UNRECORDED, so the shim-ran records stay byte-identical (docs/ut_contract.md section 6).
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import os
import sys

NAME = "vllm"
SHIM = "fw_vllm"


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


def _mod(name):
    """``importlib.import_module(name)`` (framework_reads scans its literal arguments as imports)."""
    return importlib.import_module(name)


def _vllm_mod(name):
    """``importlib.import_module(name)`` (honours a module a test placed in ``sys.modules``; framework_reads scans
    its literal arguments as imports)."""
    return importlib.import_module(name)


def _params(fn):
    try:
        return list(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return []


def _accepts(fn, name):
    """Whether callable ``fn`` takes a parameter ``name`` (or ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _fields(cls):
    import dataclasses
    names = set()
    if dataclasses.is_dataclass(cls):
        names |= {f.name for f in dataclasses.fields(cls)}
    names |= set(getattr(cls, "__struct_fields__", ()) or ())
    names |= set(getattr(cls, "model_fields", {}) or {})
    for k in getattr(cls, "__mro__", ()):
        names |= set(getattr(k, "__annotations__", {}) or {})
    return names


def _variant(cap, *objects, allowed=None, per_object=False):
    return UC.variant(SHIM, CAPS, cap, *objects, allowed=allowed, framework=NAME, per_object=per_object)


def _note(cap, value, evidence=""):
    return UC.note(SHIM, cap, value, evidence)


# ---------------------------------------------------------------------------------------------------------------
# capability detectors (no argument: the installed vLLM; with one: the object a branch is about to use)
# ---------------------------------------------------------------------------------------------------------------

# Internal vLLM names this shim reads (format: framework_reads.py; this file is one of its vLLM READERS since the shims
# took the code over). The capability alternatives of the branches stay declared where N3a / U3.1 put them, at the
# delegating names (layer_capture.VLLM_READS_KV: kv_api, module_kv, customize_*, group_specs, global_groups_arg,
# resolve_layout_arg, builders_take_group, group_from_layers; freeze_layer.VLLM_READS: arg_parser); the lists in this
# file cover what it imports. The detectors below import:
VLLM_READS_CAPS = {
    "vllm.model_executor.layers.attention": ["Attention.get_attn_backend"],
    "vllm.v1.worker.utils": ["AttentionGroup"],
    "vllm.utils.argparse_utils": [("FlexibleArgumentParser", "vllm.utils:FlexibleArgumentParser")],
    # cap_window_source (recorded only, P5: neither alternative -> None, nothing fails): an optional probe
    "vllm.v1.kv_cache_interface": [("SlidingWindowSpec",
                                    "vllm.v1.core.single_type_kv_cache_manager:SlidingWindowManager.Params.sliding_window",
                                    None)],
}

def cap_kv_api(au=None):
    au = au if au is not None else _mod("vllm.v1.worker.gpu.attn_utils")
    if getattr(au, "get_kv_cache_layer_configs", None) is not None:
        return "layer_configs", "attn_utils.get_kv_cache_layer_configs"
    if hasattr(au, "get_kv_cache_spec"):
        return "spec", "attn_utils.get_kv_cache_spec"
    return None, "attn_utils has neither get_kv_cache_layer_configs nor get_kv_cache_spec"


def cap_module_kv(module=None):
    if module is None:
        from vllm.model_executor.layers.attention import Attention
        module, what = Attention, "Attention"
    else:
        what = type(module).__name__
    if hasattr(module, "get_kv_cache_config"):
        return "config", f"{what}.get_kv_cache_config"
    if hasattr(module, "get_kv_cache_spec"):
        return "spec", f"{what}.get_kv_cache_spec"
    return None, f"{what} has neither get_kv_cache_config nor get_kv_cache_spec"


def cap_customize_config():
    try:
        wu = _mod("vllm.v1.worker.utils")
    except Exception as exc:  # noqa: BLE001  (the pre-shim code kept the module's config on any failure here)
        return "absent", f"vllm.v1.worker.utils not importable ({type(exc).__name__})"
    if hasattr(wu, "customize_layer_config"):
        return "worker_utils", "vllm.v1.worker.utils.customize_layer_config"
    return "absent", "no customize_layer_config"


# where customize_attention_spec is looked up, in the harness's order (attn_utils first)
CUSTOMIZE_SPEC_MODULES = {"attn_utils": "vllm.v1.worker.gpu.attn_utils", "worker_utils": "vllm.v1.worker.utils"}


def cap_customize_spec():
    for variant, mod in CUSTOMIZE_SPEC_MODULES.items():
        try:
            m = _mod(mod)
        except ImportError:
            continue
        if getattr(m, "customize_attention_spec", None) is not None:
            return variant, f"{mod}.customize_attention_spec"
    return "absent", "no customize_attention_spec"


def cap_customize_spec_arg(fn=None):
    if fn is None:
        where = cap_customize_spec()[0]
        if where == "absent":
            return "absent", "no customize_attention_spec"
        fn = getattr(_mod(CUSTOMIZE_SPEC_MODULES[where]), "customize_attention_spec")
    if _accepts(fn, "layer_name"):
        return "layer_name", f"customize_attention_spec{tuple(_params(fn))}"
    return "backend_spec", f"customize_attention_spec{tuple(_params(fn))}"


def cap_group_specs(group=None):
    if group is not None:
        if isinstance(getattr(group, "kv_cache_specs", None), dict):
            return "specs_dict", f"{type(group).__name__}.kv_cache_specs"
        if hasattr(group, "kv_cache_spec"):
            return "single_spec", f"{type(group).__name__}.kv_cache_spec"
        return None, f"{type(group).__name__} has neither kv_cache_specs (dict) nor kv_cache_spec"
    ki = _mod("vllm.v1.kv_cache_interface")
    g = getattr(ki, "KVCacheGroup", None)
    if g is not None and "kv_cache_specs" in _fields(g):
        return "specs_dict", "KVCacheGroup.kv_cache_specs"
    gs = getattr(ki, "KVCacheGroupSpec", None)
    if gs is not None and "kv_cache_spec" in _fields(gs):
        return "single_spec", "KVCacheGroupSpec.kv_cache_spec"
    return None, "neither KVCacheGroup.kv_cache_specs nor KVCacheGroupSpec.kv_cache_spec"


def cap_group_from_layers(kvi=None):
    kvi = kvi if kvi is not None else _mod("vllm.v1.kv_cache_interface")
    grp = getattr(kvi, "KVCacheGroup", None)
    if grp is not None and hasattr(grp, "from_layers"):
        return "from_layers", "KVCacheGroup.from_layers"
    return "absent", "no KVCacheGroup.from_layers"


def _arg_variant(fn, what):
    if _accepts(fn, "layer_configs"):
        return "layer_configs", f"{what}{tuple(_params(fn))}"
    if _accepts(fn, "kv_cache_specs"):
        return "kv_cache_specs", f"{what}{tuple(_params(fn))}"
    return None, f"{what}{tuple(_params(fn))} takes neither layer_configs nor kv_cache_specs"


def cap_global_groups_arg(fn=None):
    if fn is None:
        try:
            fn = getattr(_mod("vllm.v1.core.kv_cache_planning"), "get_global_kv_cache_groups", None)
        except ImportError:
            return "absent", "no vllm.v1.core.kv_cache_planning"
        if fn is None:
            return "absent", "no get_global_kv_cache_groups"
    return _arg_variant(fn, "get_global_kv_cache_groups")


def cap_resolve_layout_arg(fn=None):
    if fn is None:
        try:
            bu = _mod("vllm.v1.attention.backends.utils")
        except ImportError:
            return "absent", "no vllm.v1.attention.backends.utils"
        fn = getattr(bu, "resolve_kv_cache_layout", None)
        if fn is None:
            return "absent", "no resolve_kv_cache_layout"
    return _arg_variant(fn, "resolve_kv_cache_layout")


def cap_builders_take_group(fn=None):
    if fn is None:
        from vllm.v1.worker.utils import AttentionGroup
        fn = AttentionGroup.create_metadata_builders
    return _accepts(fn, "kv_cache_group"), f"create_metadata_builders{tuple(_params(fn))}"


ARG_PARSER_MODULES = {"argparse_utils": "vllm.utils.argparse_utils", "utils": "vllm.utils"}


def cap_arg_parser():
    for variant, mod in ARG_PARSER_MODULES.items():
        try:
            m = _mod(mod)
        except ImportError:
            continue
        if hasattr(m, "FlexibleArgumentParser"):
            return variant, f"{mod}.FlexibleArgumentParser"
    return None, "FlexibleArgumentParser in neither vllm.utils.argparse_utils nor vllm.utils"


def cap_window_source():
    ki = _mod("vllm.v1.kv_cache_interface")
    if hasattr(ki, "SlidingWindowSpec"):
        return "spec", "kv_cache_interface.SlidingWindowSpec"
    try:
        m = _mod("vllm.v1.core.single_type_kv_cache_manager")
        params = getattr(getattr(m, "SlidingWindowManager", None), "Params", None)
        if params is not None and "sliding_window" in _fields(params):
            return "manager_params", "SlidingWindowManager.Params.sliding_window"
    except ImportError:
        pass
    return None, "no SlidingWindowSpec and no SlidingWindowManager.Params.sliding_window"


def cap_safe_path():
    # PYTHONSAFEPATH is honoured where the interpreter has the flag (probed, not dated: U3.1)
    return ("env" if hasattr(sys.flags, "safe_path") else "none"), f"python {sys.version_info[0]}.{sys.version_info[1]}"


CAPS = {
    "kv_api": cap_kv_api,
    "module_kv": cap_module_kv,
    "customize_config": cap_customize_config,
    "customize_spec": cap_customize_spec,
    "customize_spec_arg": cap_customize_spec_arg,
    "group_specs": cap_group_specs,
    "group_from_layers": cap_group_from_layers,
    "global_groups_arg": cap_global_groups_arg,
    "resolve_layout_arg": cap_resolve_layout_arg,
    "builders_take_group": cap_builders_take_group,
    "arg_parser": cap_arg_parser,
    "window_source": cap_window_source,
    "safe_path": cap_safe_path,
}


def caps(task_dir=None, refresh=False):
    """The installed vLLM's capability values (once per process), checked against the task's probe.json."""
    return UC.caps(SHIM, CAPS, task_dir=task_dir, refresh=refresh, framework=NAME)


# ---------------------------------------------------------------------------------------------------------------
# KV-cache API (moved from layer_capture.py; layer_capture keeps the names as delegations)
# ---------------------------------------------------------------------------------------------------------------
# The KV-cache functions below import (their capability alternatives: layer_capture.VLLM_READS_KV):
VLLM_READS_KV_SHIM = {
    "vllm.v1.worker.gpu.attn_utils": [("get_kv_cache_layer_configs", "get_kv_cache_spec")],
    "vllm.v1.kv_cache_interface": ["AttentionSpec"],
}

# vLLM (upstream 43c1db8c9, "Move KV cache allocation policy out of KVCacheSpecs", RFC #42449 part 2) describes a
# layer's KV cache by a ``KVCacheLayerConfig`` (``spec`` + the manager's allocation policy) instead of a bare
# ``KVCacheSpec``: ``attn_utils.get_kv_cache_spec`` -> ``get_kv_cache_layer_configs``, a module's
# ``get_kv_cache_spec`` -> ``get_kv_cache_config``, ``customize_attention_spec`` takes the layer name (and lives
# only in ``vllm.v1.worker.utils``), ``get_global_kv_cache_groups`` / ``resolve_kv_cache_layout`` take layer configs,
# a group holds ``kv_cache_specs`` (no ``kv_cache_spec``), ``AttentionGroup.create_metadata_builders`` takes the
# group (``kv_cache_group``) and a cache's slot mapping is also its manager's (``manager_cls.uses_slot_mapping``).
# Each function below takes the variant its capability detects and returns the same specs, groups and layouts the
# worker / engine core of that vLLM computes. The names read are declared in layer_capture.VLLM_READS_KV.

def vllm_kv_layer_configs(vllm_config):
    """``({layer name: KVCacheSpec}, {layer name: KVCacheLayerConfig} | None)`` of every layer owning a KV cache, as
    the worker computes them (``get_kv_cache_layer_configs``; a vLLM without layer configs: ``get_kv_cache_spec`` and
    None). Cap ``kv_api``."""
    au = _vllm_mod("vllm.v1.worker.gpu.attn_utils")
    if _variant("kv_api", au) == "layer_configs":
        configs = dict(au.get_kv_cache_layer_configs(vllm_config))
        return {n: c.spec for n, c in configs.items()}, configs
    return dict(au.get_kv_cache_spec(vllm_config)), None


def module_kv_spec(module, vllm_config, layer_name=None):
    """``(spec | None, layer config | None)`` of one KV-cache module as the worker computes it: the module's
    ``get_kv_cache_config`` (else ``get_kv_cache_spec``; cap ``module_kv``), then its backend's customisation of an
    attention spec (``customize_layer_config`` / ``customize_attention_spec``; caps ``customize_config`` /
    ``customize_spec``). A customisation that fails leaves the module's own spec (as ``kv_specs`` always did; recorded
    as ``customize_*: failed``)."""
    if _variant("module_kv", module, per_object=True) == "config":
        cfg = module.get_kv_cache_config(vllm_config)
        if cfg is None:
            return None, None
        if _variant("customize_config") == "worker_utils":
            try:
                wu = _vllm_mod("vllm.v1.worker.utils")
                cfg = wu.customize_layer_config(module.get_attn_backend(), cfg, layer_name)
            except Exception as exc:  # noqa: BLE001  (deliberate: the module's own config, as before)
                _note("customize_config", "failed", f"{type(exc).__name__}: {str(exc)[:200]}")
        return cfg.spec, cfg
    spec = module.get_kv_cache_spec(vllm_config)
    try:
        AttentionSpec = _vllm_mod("vllm.v1.kv_cache_interface").AttentionSpec
        if isinstance(spec, AttentionSpec):
            spec = _customize_attention_spec(module.get_attn_backend(), spec, layer_name)
    except (UC.ProbeMismatch, UC.UnknownInterface):
        raise                # a capability refusal is never the silent fallback (as on the config path)
    except Exception as exc:  # noqa: BLE001  (deliberate: the module's own spec, as before)
        _note("customize_spec", "failed", f"{type(exc).__name__}: {str(exc)[:200]}")
    return spec, None


def _customize_attention_spec(backend, spec, layer_name):
    where = _variant("customize_spec")
    if where == "absent":
        return spec          # no customisation in this vLLM: the module's own spec (as before)
    fn = getattr(_vllm_mod(CUSTOMIZE_SPEC_MODULES[where]), "customize_attention_spec")
    if _variant("customize_spec_arg", fn) == "layer_name":
        return fn(backend, spec, layer_name)
    return fn(backend, spec)


def kv_group_specs(group):
    """{layer name: spec} of one engine-core KV-cache group (``kv_cache_specs``; older: the group's
    ``kv_cache_spec``, per layer when it is a ``UniformTypeKVCacheSpecs``). Cap ``group_specs``."""
    if _variant("group_specs", group) == "specs_dict":
        per = group.kv_cache_specs
        return {n: per[n] for n in group.layer_names if n in per}
    gs = group.kv_cache_spec
    per = getattr(gs, "kv_cache_specs", None)
    return {n: per[n] if isinstance(per, dict) and n in per else gs for n in group.layer_names}


def vllm_served_kv(vllm_config, specs, configs=None):
    """{layer name: (spec, group)} as the engine core allocates them: the layers of the whole model grouped
    (``get_global_kv_cache_groups``: a hybrid model's unified block size, e.g. MiMo's full-attention layers in
    32-token blocks next to its sliding-window layers); None when this vLLM has no such API. ``configs``
    (``vllm_kv_layer_configs``) are required by a vLLM whose grouping takes layer configs. Cap ``global_groups_arg``."""
    try:
        planning = _vllm_mod("vllm.v1.core.kv_cache_planning")
    except ImportError:
        _note("global_groups_arg", "absent", "no vllm.v1.core.kv_cache_planning")
        return None
    fn = getattr(planning, "get_global_kv_cache_groups", None)
    if fn is None:
        _note("global_groups_arg", "absent", "no get_global_kv_cache_groups")
        return None
    if _variant("global_groups_arg", fn, allowed=("layer_configs", "kv_cache_specs")) == "layer_configs":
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
    ``layer_configs``; cap ``resolve_layout_arg``)."""
    try:
        bu = _vllm_mod("vllm.v1.attention.backends.utils")
    except ImportError:
        _note("resolve_layout_arg", "absent", "no vllm.v1.attention.backends.utils")
        return None
    supported = getattr(bu, "get_supported_kv_cache_layouts", None)
    resolve = getattr(bu, "resolve_kv_cache_layout", None)
    if supported is None or resolve is None:
        _note("resolve_layout_arg", "absent", "no resolve_kv_cache_layout / get_supported_kv_cache_layouts")
        return None
    cc = vllm_config.cache_config
    if getattr(cc, "kv_cache_layout", None) is None:
        names = [lay.name for lay in supported(list(backends))]
        if _variant("resolve_layout_arg", resolve, allowed=("layer_configs", "kv_cache_specs")) == "layer_configs":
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
    without one (no layer config: ``module_kv == spec``, the window is the spec's)."""
    params = getattr(getattr(layer_config, "manager_config", None), "params", None)
    w = getattr(params, "sliding_window", None)
    return int(w) if isinstance(w, int) and not isinstance(w, bool) and w > 0 else None


def kv_uses_slot_mapping(spec, layer_config=None):
    """Whether the worker writes a per-token slot mapping for this cache: the spec's ``uses_slot_mapping`` and, on a
    vLLM with layer configs (``kv_api == layer_configs``: a config is given), its manager's
    (``manager_cls.uses_slot_mapping``, e.g. a circular buffer has none)."""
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
    """The engine-core group of one layer (``KVCacheGroup.from_layers``) on a vLLM with layer configs, else None.
    Cap ``group_from_layers``."""
    if layer_config is None:
        return None
    kvi = _vllm_mod("vllm.v1.kv_cache_interface")
    if _variant("group_from_layers", kvi) == "absent":
        return None
    return kvi.KVCacheGroup.from_layers({name: layer_config})


def create_group_builders(group, vllm_config, device, kernel_block_size=None, kv_cache_group=None):
    """``group.create_metadata_builders`` as ``init_attn_backend`` calls it (``kv_cache_group``: the group's
    engine-core KV-cache group, passed only to a vLLM that takes it; cap ``builders_take_group``)."""
    kw = {"kernel_block_size": kernel_block_size}
    if kv_cache_group is not None and _variant("builders_take_group", group.create_metadata_builders):
        kw["kv_cache_group"] = kv_cache_group
    # the harness's config is --enforce-eager (no CUDA-graph capture sizes: max 0), but it captures
    # its own decode graphs; a builder that sizes its graph buffers by the capture sizes (GDN:
    # decode_cudagraph_max_bs = min(max_num_seqs, max_cudagraph_capture_size)) would refuse every graph build. Build
    # it as an uncapped server would (max_num_seqs); the setting is restored right after.
    cc = getattr(vllm_config, "compilation_config", None)
    old = getattr(cc, "max_cudagraph_capture_size", None)
    patched = cc is not None and old == 0
    if patched:
        try:
            cc.max_cudagraph_capture_size = None
        except Exception:
            patched = False
    try:
        group.create_metadata_builders(vllm_config, device, **kw)
    finally:
        if patched:
            cc.max_cudagraph_capture_size = old
    return group


# ---------------------------------------------------------------------------------------------------------------
# capture-server command and deployed regime (moved from frameworks.py / freeze_layer.py)
# ---------------------------------------------------------------------------------------------------------------

# engine_kwargs / deployed_regime (the parser module: VLLM_READS_CAPS arg_parser):
VLLM_READS_ENGINE_ARGS = {
    "vllm.engine.arg_utils": ["EngineArgs", "EngineArgs.create_engine_config"],
}

# The vLLM capture-server flags serve_command adds itself (framework_compat checks the installed parser accepts them).
CAPTURE_FLAGS = ("--tensor-parallel-size", "--enforce-eager", "-O0", "--max-model-len")
MM_CONFIG_KEYS = ("vision_config", "audio_config", "visual", "speech_config")


def is_multimodal(model_dir):
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        return False
    return any(isinstance(cfg.get(k), dict) for k in MM_CONFIG_KEYS)


def serve_command(model_dir, tp, port, serve_args, max_model_len, text_only=False):
    cmd = ["vllm", "serve", model_dir, "--tensor-parallel-size", str(tp), "--port", str(port),
           "--served-model-name", "mk_capture", "--enforce-eager", "-O0"]
    extra = [a for a in serve_args if a not in ("--enforce-eager", "-O0")]
    if not UC.has_flag(extra, "--max-model-len"):
        cmd += ["--max-model-len", str(max_model_len)]
    # Encoders do not touch a decoder layer; skipping them skips minutes of encoder-cache profiling.
    if text_only and not UC.has_flag(extra, "--language-model-only", "--limit-mm-per-prompt"):
        cmd.append("--language-model-only")
    return cmd + extra


DROP_ENGINE = ("model", "served_model_name")


def engine_kwargs(argv, model):
    """EngineArgs kwargs that differ from the defaults for a ``vllm serve`` flag list (unknown
    flags such as --port are ignored). JSON-serializable values only. Cap ``arg_parser``."""
    import dataclasses
    from vllm.engine.arg_utils import EngineArgs
    where = _variant("arg_parser")
    FlexibleArgumentParser = getattr(_vllm_mod(ARG_PARSER_MODULES[where]), "FlexibleArgumentParser")
    p = FlexibleArgumentParser()
    p = EngineArgs.add_cli_args(p) or p
    ns, _ = p.parse_known_args(["--model", model] + list(argv))
    ea, d = EngineArgs.from_cli_args(ns), EngineArgs(model=model)
    out = {}
    for f in dataclasses.fields(EngineArgs):
        a = getattr(ea, f.name)
        if f.name in DROP_ENGINE or a == getattr(d, f.name) or a is None or a == "":
            continue
        try:
            json.dumps(a)
        except TypeError:
            continue
        out[f.name] = a
    return out


def deployed_regime(serve_flags, env, model, tp, engine_kwargs=None):
    """``meta.regime`` of a vLLM deployment. ``engine_kwargs``: the parser to use (default this module's; the
    ``freeze_layer.deployed_regime`` delegation passes its own name so a test that patches it is honoured)."""
    eng = (engine_kwargs or globals()["engine_kwargs"])(serve_flags, model)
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


# ---------------------------------------------------------------------------------------------------------------
# worker runtime head (moved from cases_vllm.LayerEnv.build / prefix_live.runtime_init, fw_port B phase 2; the old
# names stay as delegations: cases_vllm._ir_defaults / _worker_numerics / init_workspace, prefix_live.runtime_init)
# ---------------------------------------------------------------------------------------------------------------

# The worker runtime head (as cases_vllm.VLLM_READS_NUMERICS / VLLM_READS_RUNTIME declare it for LayerEnv.build).
VLLM_READS_RUNTIME_HEAD = {
    "vllm.ir": ["set_default_torch_wrap"],
    "vllm.config": ["set_current_vllm_config", "KernelConfig.ir_op_priority", "CompilationConfig.ir_enable_torch_wrap"],
    "vllm.envs": ["VLLM_FLOAT32_MATMUL_PRECISION"],
    "vllm.model_executor.determinism.batch_invariant": [("init_batch_invariance", None)],
    "vllm.v1.worker.workspace": [("init_workspace_manager", None), ("is_workspace_manager_initialized", None)],
    "vllm.distributed": ["init_distributed_environment", "initialize_model_parallel", "model_parallel_is_initialized",
                         "set_custom_all_reduce"],
}

def ir_defaults(vllm_config):
    """What the vLLM worker sets at init: the platform's IR op priority (RMSNorm etc. on aiter on
    ROCm). Without it the IR ops fall back to the native torch implementation, which differs from
    the server in the last bits and breaks the eager check against the capture."""
    try:
        import vllm.ir
    except ImportError:
        return
    vllm_config.kernel_config.ir_op_priority.set_default()
    vllm.ir.set_default_torch_wrap(vllm_config.compilation_config.ir_enable_torch_wrap)


def worker_numerics(torch):
    """The rest of the worker's numerics state: fp32 matmul precision and, under
    VLLM_BATCH_INVARIANT=1, batch-invariant kernels. Both are no-ops with the default env."""
    import vllm.envs as envs
    torch.set_float32_matmul_precision(envs.VLLM_FLOAT32_MATMUL_PRECISION)
    try:
        from vllm.model_executor.determinism.batch_invariant import init_batch_invariance
    except ImportError:
        return
    init_batch_invariance()


def init_workspace(device):
    """vLLM's per-worker WorkspaceManager, as ``GPUWorker`` initialises it before building the model:
    modular MoE kernels (TRITON unquantized experts) and other ops take scratch from it and assert
    when it is missing. No-op on vLLM versions without it, or when it is already initialised."""
    try:
        from vllm.v1.worker import workspace as ws
    except ImportError:
        return False
    init = getattr(ws, "init_workspace_manager", None)
    if init is None:
        return False
    done = getattr(ws, "is_workspace_manager_initialized", None)
    if done is not None and done():
        return False
    init(device)
    return True


def runtime(meta, rank, world, *, engine=None, model=None, device=None, default_dtype="bfloat16",
            custom_all_reduce=True, set_device=False, init_distributed_always=False, ir_defaults=None,
            worker_numerics=None, init_workspace=None):
    """One TP worker's vLLM runtime before any layer is built: ``(vllm_config, the entered set_current_vllm_config
    context, device)``. The order is the worker's: (``set_device``: the rank's LOCAL_RANK device) the device, the torch
    default dtype (the server's model dtype), the VllmConfig of ``EngineArgs(model or meta.model_path, **engine)`` built
    ``--enforce-eager -O0`` (the golden's vehicle is built that way; vLLM picks GEMM / attention / norm kernels from
    the compilation and CUDA-graph settings), ``set_current_vllm_config`` kept open (``initialize_model_parallel`` and
    a layer ``__init__`` read it), the IR op defaults and worker numerics, the distributed runtime (``init_distributed_
    always``: also when torch.distributed is up already), the custom all-reduce, the model-parallel groups, the
    workspace.

    The two callers (``cases_vllm.LayerEnv.build``: the harness leg; ``prefix_live.runtime_init``: standalone tools and
    weights_share holders) differ exactly in ``set_device`` / ``init_distributed_always`` / ``engine`` (``None``: the
    task's ``meta.regime.engine``); each passes its own module's ``ir_defaults`` / ``worker_numerics`` /
    ``init_workspace`` names (patch points, as before the move)."""
    import torch
    import vllm  # noqa: F401  (before vllm.config submodules: trust-remote-code import order)
    import torch.distributed as dist
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (init_distributed_environment, initialize_model_parallel,
                                  model_parallel_is_initialized, set_custom_all_reduce)
    from vllm.engine.arg_utils import EngineArgs
    ir_defaults = ir_defaults or globals()["ir_defaults"]
    worker_numerics = worker_numerics or globals()["worker_numerics"]
    init_workspace = init_workspace or globals()["init_workspace"]
    if set_device:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if default_dtype:
        # The server runs the model with its dtype as the torch default; some kernels reject fp32.
        torch.set_default_dtype(getattr(torch, default_dtype))
    if engine is None:
        engine = (meta.get("regime") or {}).get("engine") or {}
    engine = {**engine, "enforce_eager": True, "optimization_level": 0}
    cfg = EngineArgs(model=model or meta["model_path"], **engine).create_engine_config()
    ctx = set_current_vllm_config(cfg)
    ctx.__enter__()
    ir_defaults(cfg)
    worker_numerics(torch)
    if init_distributed_always or not dist.is_initialized():
        init_distributed_environment(
            world_size=world, rank=rank, local_rank=int(os.environ.get("LOCAL_RANK", rank)),
            distributed_init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
            backend="nccl")
    set_custom_all_reduce(bool(custom_all_reduce))
    if not model_parallel_is_initialized():
        initialize_model_parallel(tensor_model_parallel_size=world)
    init_workspace(dev)
    return cfg, ctx, dev


# ---------------------------------------------------------------------------------------------------------------
# attention metadata, builders, forward context (moved from cases_vllm, fw_port B phase 2; cases_vllm keeps
# common_metadata / COMMON_MD_DEFAULTS and the LayerEnv methods as delegations)
# ---------------------------------------------------------------------------------------------------------------

# Metadata, builders and forward context (as cases_vllm.VLLM_READS_RUNTIME / prefix_live.VLLM_READS_ENGINE declare them).
VLLM_READS_METADATA = {
    "vllm.v1.worker.utils": ["AttentionGroup", "AttentionGroup.metadata_builders"],
    "vllm.v1.kv_cache_interface": ["AttentionSpec"],
    "vllm.v1.attention.backend": ["CommonAttentionMetadata", "CommonAttentionMetadata._token_to_req_indices_cache"],
    "vllm.forward_context": ["set_forward_context(num_tokens)"],
    "vllm.distributed.parallel_state": ["graph_capture"],
}

# CommonAttentionMetadata fields the replay leaves at their defaults (as the worker does for a plain
# decode batch: no DCP / PCP, no multimodal, no RSWA prefix, no fast-prefill logits). A field vLLM adds
# that is neither here nor passed raises, so a vLLM change cannot silently change the metadata.
COMMON_MD_DEFAULTS = frozenset((
    "logits_indices_padded", "num_logits_indices", "max_logits_per_req", "encoder_seq_lens",
    "encoder_seq_lens_cpu", "dcp_local_seq_lens", "dcp_local_seq_lens_cpu_upper_bound", "mm_req_doc_ranges",
    "rswa_prefix_lens", "replayssm_decode_base_cpu", "_num_computed_tokens_cache"))


def common_metadata(cls, kwargs):
    """``cls(**kwargs)`` (vLLM's CommonAttentionMetadata) after checking ``kwargs`` against its dataclass
    fields: a field passed that it lacks, or a field it has that is neither passed nor in
    ``COMMON_MD_DEFAULTS``, raises naming them."""
    import dataclasses
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(k for k in kwargs if k not in fields)
    unhandled = sorted(k for k in fields if k not in kwargs and k not in COMMON_MD_DEFAULTS)
    if unknown or unhandled:
        raise RuntimeError(f"vLLM's {cls.__name__} changed: fields {unknown} are gone, fields {unhandled} are new "
                           "or not set; cases_vllm builds it as the worker's attn_utils.build_attn_metadata does, "
                           "update COMMON_MD_DEFAULTS / LayerEnv.build_metadata")
    return cls(**kwargs)


def single_cache_builder(attn, spec, layer_name, vllm_config, device):
    """The metadata builder of a single-cache layer: its attention backend's builder class, built as the worker
    builds it for one layer (``builder_cls(spec, [layer_name], vllm_config, device)``)."""
    return attn.get_attn_backend().get_builder_cls()(spec, [layer_name], vllm_config, device)


def cache_group(module, name, spec, gid, vllm_config, device, kv_cache_group=None, create_builders=None,
                kv_cache_group_fn=None):
    """One cache's ``AttentionGroup`` (one layer, as the worker's ``init_attn_backend`` makes them) with its metadata
    builders created (``create_builders`` = the caller's ``layer_capture.create_group_builders``, default this
    module's; ``kernel_block_size`` = the spec's block size for an attention spec). ``kv_cache_group_fn``: computes
    the engine-core group AFTER the AttentionGroup exists (the pre-move call order), instead of ``kv_cache_group``."""
    from vllm.v1.worker.utils import AttentionGroup
    try:
        from vllm.v1.kv_cache_interface import AttentionSpec
    except ImportError:
        AttentionSpec = ()
    group = AttentionGroup(module.get_attn_backend(), [name], spec, gid)
    (create_builders or create_group_builders)(
        group, vllm_config, device, kernel_block_size=spec.block_size if isinstance(spec, AttentionSpec) else None,
        kv_cache_group=kv_cache_group_fn() if kv_cache_group_fn is not None else kv_cache_group)
    return group


def share_builder_workspace(group, workspace):
    """The worker shares one backend workspace between builders: the first builder's (``_get_workspace_buffer``), set
    on every later one (``set_workspace_buffer``). Returns the workspace (None until a builder has one)."""
    for b in group.metadata_builders:
        if workspace is None:
            if hasattr(b, "_get_workspace_buffer"):
                workspace = b._get_workspace_buffer()
        elif hasattr(b, "set_workspace_buffer"):
            b.set_workspace_buffer(workspace)
    return workspace


# Speculative-decode verify batches (target_verify): the worker hands the Mamba-style builders (GDN / Mamba2 /
# ShortConv) the per-request accepted-token count and draft count through its model state; the harness asks the same
# class which kwargs a builder gets (no copy of its builder list).
VLLM_READS_SPEC = {
    "vllm.v1.worker.gpu.model_states.mamba_hybrid": ["MambaHybridAttnMetadata",
                                                     "MambaHybridAttnMetadata.get_extra_attn_kwargs"],
}


def spec_builder_kwargs(group, n, num_accepted, num_draft_cpu, is_prefilling):
    """The extra ``build`` kwargs the worker passes ``group``'s metadata builder for a batch of ``n`` requests with
    drafts (``MambaHybridAttnMetadata.get_extra_attn_kwargs``: ``num_accepted_tokens`` [n] int32 on the device,
    ``num_decode_draft_tokens_cpu`` [n] int32, -1 for a row without drafts; {} for any other builder)."""
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata
    m = MambaHybridAttnMetadata(is_prefilling=is_prefilling, num_accepted_tokens=num_accepted,
                                num_decode_draft_tokens_cpu=num_draft_cpu)
    return m.get_extra_attn_kwargs(group.get_metadata_builder(0), int(n))


def verify_group_metadata(caches, kv, device, graph=False):
    """{cache name: metadata} of a speculative-decode verify batch ``kv`` (``q`` query tokens per request: the bonus
    token + k drafts; ``accepted`` [n] the previous step's accepted count per request; ``seq_lens`` after the step;
    per-token ``positions`` / ``slots``), as the worker builds it: ``query_start_loc`` = arange(n + 1) * q,
    ``max_query_len`` q, no row prefilling; a Mamba-style builder also gets ``num_accepted_tokens`` and
    ``num_decode_draft_tokens_cpu`` = q - 1 (``spec_builder_kwargs``). The metadata of a Mamba-style cache keeps the
    common metadata (``_mk_common``) and the spec inputs (``_mk_spec``) for the recorder. ``graph``: the CUDA-graph
    capture build, as the server's (``build_metadata_for_cudagraph_capture``: a GDN-style builder takes every row's
    accepted count as q, the placeholder); the server then rewrites the captured buffers with each step's real
    metadata before a replay, which the harness does with ``copy_metadata`` (``cases_vllm.LayerEnv.refresh_graph``)."""
    import numpy as np
    import torch
    from vllm.v1.attention.backend import CommonAttentionMetadata
    n, q = int(kv.seq_lens.numel()), int(kv.q)
    qsl = torch.arange(n + 1, dtype=torch.int32) * q
    sl_cpu = kv.seq_lens.detach().cpu()
    qsl_dev = qsl.to(device)
    acc = kv.accepted.to(device=device, dtype=torch.int32)
    drafts = torch.full((n,), q - 1, dtype=torch.int32)
    is_pref = torch.zeros(n, dtype=torch.bool)
    md, t2r = {}, None
    for c in caches:
        cm = common_metadata(CommonAttentionMetadata, dict(
            query_start_loc=qsl_dev, query_start_loc_cpu=qsl, seq_lens=kv.seq_lens,
            seq_lens_cpu_upper_bound=sl_cpu, num_reqs=n, num_actual_tokens=n * q, max_query_len=q,
            max_seq_len=int(sl_cpu.max()), block_table_tensor=kv.tables[c.name],
            slot_mapping=kv.slots[c.name], causal=True, positions=kv.positions,
            is_prefilling=is_pref, req_idx=np.arange(n, dtype=np.int32),
            _token_to_req_indices_cache=t2r))
        if graph:
            md[c.name] = c.group.build_metadata_for_cudagraph_capture(cm)
        else:
            kw = spec_builder_kwargs(c.group, n, acc, drafts, is_pref)
            md[c.name] = c.group.build_metadata(cm, **kw)
            if kw:
                mark_spec(md[c.name], cm, q, acc, drafts)
        t2r = getattr(cm, "_token_to_req_indices_cache", None)
    return md


def copy_metadata(dst, src, path="md"):
    """Rewrite the tensors of a captured metadata ``dst`` in place with the values of ``src`` (a fresh build of the
    batch the graph replays next), as the server's FULL-graph builders copy each step's metadata into the persistent
    buffers the graph was captured on (gdn_attn ``build``: spec_state_indices / spec_query_start_loc /
    num_accepted_tokens ...). Recurses into dicts and metadata objects; the harness's own ``_mk*`` records are
    skipped. ValueError when the replayed batch does not fit the capture (a tensor's shape / dtype or a host scalar
    differs: the graph cannot take it)."""
    import dataclasses
    import torch
    if torch.is_tensor(dst) or torch.is_tensor(src):
        if not (torch.is_tensor(dst) and torch.is_tensor(src)) or dst.shape != src.shape or dst.dtype != src.dtype:
            raise ValueError(f"{path}: the captured {_desc(dst)} cannot take {_desc(src)}")
        if dst.data_ptr() != src.data_ptr() or dst.device != src.device:
            dst.copy_(src)
        return
    if isinstance(dst, dict) and isinstance(src, dict):
        if set(dst) != set(src):
            raise ValueError(f"{path}: keys {sorted(map(str, dst))} != {sorted(map(str, src))}")
        for k in dst:
            copy_metadata(dst[k], src[k], f"{path}[{k!r}]")
        return
    if isinstance(dst, (list, tuple)) and isinstance(src, (list, tuple)):
        if len(dst) != len(src):
            raise ValueError(f"{path}: length {len(dst)} != {len(src)}")
        for i, (a, b) in enumerate(zip(dst, src)):
            copy_metadata(a, b, f"{path}[{i}]")
        return
    if dataclasses.is_dataclass(dst) and not isinstance(dst, type):
        if type(dst) is not type(src):
            raise ValueError(f"{path}: {type(dst).__name__} != {type(src).__name__}")
        for f in dataclasses.fields(dst):
            if not f.name.startswith("_"):
                copy_metadata(getattr(dst, f.name), getattr(src, f.name), f"{path}.{f.name}")
        return
    if dst is None or src is None or isinstance(dst, (bool, int, float, str)):
        if dst != src:
            raise ValueError(f"{path}: captured {dst!r} != {src!r}")
        return
    if type(dst) is not type(src):
        raise ValueError(f"{path}: {type(dst).__name__} != {type(src).__name__}")
    for k, v in vars(dst).items() if hasattr(dst, "__dict__") else ():
        if not k.startswith("_"):
            copy_metadata(v, getattr(src, k, None), f"{path}.{k}")


def _desc(x):
    import torch
    return f"tensor {tuple(x.shape)} {x.dtype}" if torch.is_tensor(x) else repr(x)


def mark_spec(md, cm, q, accepted, drafts):
    """Keep a verify step's inputs on a Mamba-style cache's metadata (``_mk_common``, ``_mk_spec``) for
    ``layer_capture``'s state record (its pre-write pages are the k + 1 state slots of every request)."""
    try:
        md._mk_common = cm
        md._mk_spec = {"q": int(q), "num_accepted_tokens": accepted.detach().cpu().clone(),
                       "num_decode_draft_tokens": drafts.detach().cpu().clone()}
    except Exception:  # noqa: BLE001  (a frozen metadata class: the recorder then reports the missing record)
        pass


def decode_group_metadata(caches, kv, device, graph=False):
    """{cache name: metadata} of a decode batch ``kv`` (``seq_lens``, per-cache ``tables`` / ``slots``, ``positions``),
    one ``CommonAttentionMetadata`` per cache with what the worker passes for a decode batch
    (``attn_utils.build_attn_metadata``: positions, seq_lens_cpu_upper_bound, is_prefilling, req_idx, the token ->
    request map shared between caches), built by the cache's group (``build_metadata``, or
    ``build_metadata_for_cudagraph_capture`` when ``graph``)."""
    import numpy as np
    import torch
    from vllm.v1.attention.backend import CommonAttentionMetadata
    if int(getattr(kv, "q", 1) or 1) > 1:       # a target_verify batch (the decode path below is unchanged)
        return verify_group_metadata(caches, kv, device, graph=graph)
    n = int(kv.seq_lens.numel())
    qsl = torch.arange(n + 1, dtype=torch.int32)
    sl_cpu = kv.seq_lens.detach().cpu()
    qsl_dev = qsl.to(device)
    md, t2r = {}, None
    for c in caches:
        cm = common_metadata(CommonAttentionMetadata, dict(
            query_start_loc=qsl_dev, query_start_loc_cpu=qsl, seq_lens=kv.seq_lens,
            seq_lens_cpu_upper_bound=sl_cpu, num_reqs=n, num_actual_tokens=n, max_query_len=1,
            max_seq_len=int(sl_cpu.max()), block_table_tensor=kv.tables[c.name],
            slot_mapping=kv.slots[c.name], causal=True, positions=kv.positions,
            is_prefilling=torch.zeros(n, dtype=torch.bool), req_idx=np.arange(n, dtype=np.int32),
            _token_to_req_indices_cache=t2r))
        md[c.name] = (c.group.build_metadata_for_cudagraph_capture(cm) if graph
                      else c.group.build_metadata(cm))
        t2r = getattr(cm, "_token_to_req_indices_cache", None)
    return md


def single_cache_metadata(builder, seq_lens, bt, slots, device, max_seq_len=None):
    """The backend's metadata for a decode batch (one query token per sequence) of a single-cache layer:
    ``CommonAttentionMetadata`` positional-built (``builder.build(0, common)``, as before the move)."""
    import torch
    from vllm.v1.attention.backend import CommonAttentionMetadata
    n = int(seq_lens.numel())
    common = CommonAttentionMetadata(
        query_start_loc=torch.arange(n + 1, dtype=torch.int32, device=device),
        query_start_loc_cpu=torch.arange(n + 1, dtype=torch.int32),
        seq_lens=seq_lens, num_reqs=n, num_actual_tokens=n, max_query_len=1,
        max_seq_len=int(max_seq_len or int(seq_lens.max())), block_table_tensor=bt,
        slot_mapping=slots, causal=True)
    return builder.build(0, common)


_NO_SLOTS = object()


def forward_context(attn_metadata, vllm_config, num_tokens, slot_mapping=_NO_SLOTS):
    """vLLM's ``set_forward_context(attn_metadata, vllm_config, num_tokens=...[, slot_mapping=...])`` (the slot
    mapping keyword only when given: a call without it is made without it, as before the move)."""
    from vllm.forward_context import set_forward_context
    if slot_mapping is _NO_SLOTS:
        return set_forward_context(attn_metadata, vllm_config, num_tokens=num_tokens)
    return set_forward_context(attn_metadata, vllm_config, num_tokens=num_tokens, slot_mapping=slot_mapping)


def graph_capture_context(device):
    """vLLM's ``graph_capture(device)`` (the custom all-reduce registers its buffers as in the server)."""
    from vllm.distributed.parallel_state import graph_capture
    return graph_capture(device)


# ---------------------------------------------------------------------------------------------------------------
# decode-probe extras (MK_FW_PROBE_DUMP; layer_capture.kv_window_extra calls this only when the variable is set)
# ---------------------------------------------------------------------------------------------------------------

# Read only when MK_FW_PROBE_DUMP is set (a failure is recorded, never raised).
VLLM_READS_PROBE = {
    "vllm.forward_context": ["get_forward_context", "ForwardContext.attn_metadata"],
    # optional probe: only probe_tp reads it, and its failure is recorded in the dump, never raised
    "vllm.distributed": [("get_tp_group", None)],
}

def _md_record(md):
    return {"class": UC.type_name(md), "fields": UC.field_names(md)}


def probe_context():
    """The live forward context: its type, ``attn_metadata`` per KV layer name (metadata class + field names; a list
    of dicts per micro-batch as vLLM keeps it), the slot mappings' tensor descriptions."""
    from vllm.forward_context import get_forward_context
    ctx = get_forward_context()
    am = ctx.attn_metadata
    out = {"class": UC.type_name(ctx), "attn_metadata_type": type(am).__name__}
    if isinstance(am, dict):
        out["attn_metadata"] = {str(k): _md_record(v) for k, v in am.items()}
    elif isinstance(am, (list, tuple)):
        out["attn_metadata"] = [{str(k): _md_record(v) for k, v in d.items()} if isinstance(d, dict) else _md_record(d)
                                for d in am]
    else:
        out["attn_metadata"] = None if am is None else _md_record(am)
    sm = getattr(ctx, "slot_mapping", None)
    if sm is not None:
        out["slot_mapping"] = UC.describe(sm)
    return out


def probe_kv(kv_layers):
    """{KV layer name: {path, module class, kv_cache description}} of the layer's caches (``kv_layers(registry)`` =
    ``layer_capture.kv_cache_layers``: (name, path, module) in registry order)."""
    from vllm.forward_context import get_forward_context
    reg = getattr(get_forward_context(), "no_compile_layers", None)
    out = {}
    for name, path, m in kv_layers(reg):
        out[str(name)] = {"path": path, "module": UC.type_name(m), "kv_cache": UC.describe(getattr(m, "kv_cache", None))}
    return out


def probe_tp():
    """The TP group of this rank: world size, rank (in the group and global), device group backend."""
    from vllm.distributed import get_tp_group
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


def dump_decode_extra(layer, args, kwargs, kv_layers=None, out_dir=None, rank=None):
    """``ut_contract.dump_decode_extra`` with the vLLM sections (``context``, ``kv``, ``tp``): once per process,
    ``$MK_FW_PROBE_DUMP/decode_extra.rank<r>.json``. Record only (each section's failure lands in its ``error``)."""
    sections = {"context": probe_context, "tp": probe_tp}
    if kv_layers is not None:
        sections["kv"] = lambda: probe_kv(kv_layers)
    return UC.dump_decode_extra(SHIM, layer, args, kwargs, sections, out_dir=out_dir, rank=rank)
