#!/usr/bin/env python3
# EXAMPLE (MKSLIM WP-D2b): framework internals of SGLang 5d9c956f8e (DeepSeek-V4 harness, MKE2E T05), moved out of
# the neutral tools (was tools/contract_sgl_dsv4.py, unchanged below except the registry loader `_registry`). Loaded by
# the draft through tools/fw_examples.py (role "dsv4", framework "sglang"); adapt a copy for another SGLang
# (references/framework_internals.md). tools/contract_sgl_dsv4.py executes this file (one copy).
"""SGLang DeepSeek-V4 (sglang 5d9c956f8e) support of the Contract draft (D2 / D4): the opt-in predicate, the facts
an SGLang DSv4 layer adds, the MoE table choice, the mHC boundary projection and the scope report of the
template-less knowledge tables.

Opt-in (DECISIONS_D 3): everything here applies only to a task whose facts say ``framework == "sglang"`` and that is
an SGLang DeepSeek-V4 layer by any of the readings D1 and SGLang use (:func:`opt_in`): the recorded attention backend
is ``dsv4``; the meta declares the D1 harness (``sgl_dsv4.declared``: ``layer_harness`` / ``meta.sgl_dsv4``); the
config ``model_type`` is in ``sgl_dsv4.MODEL_TYPES`` (D1's ``sgl_dsv4.applies``); or the config architecture is one
SGLang's model override forces onto the dsv4 backend (``arg_groups/model_overrides/deepseek_v4.py:18-24``: the
override declaration beats the raw flag, ``arg_groups/overrides.py:178-190``), so ``--attention-backend`` is optional
at deploy time. For every other task :func:`is_sgl_dsv4` is False (the D1 registry is not even imported) and
``contract_draft`` adds nothing (its drafts stay byte-identical).

Tables (``knowledge/backends/sglang``): ``sgl_dsv4_sparse_mla`` (attention + its fp8 linears), ``sgl_dsv4_compressor_indexer``
(compressor + C4 indexer), ``sgl_aiter_mhc`` (unfused aiter mHC), ``sgl_dsv4_mxfp4_moe`` (router_topk / moe_experts on
the W3 a16w4 path). Recipes (sglang-only siblings): ``hc_unfused_attn_sgl``, ``attn_sparse_latent_sgl``,
``hc_unfused_ffn_sgl``, ``hc_unfused_out_sgl`` (+ the shared ``moe_routed``).

mHC boundaries (RECONCILE_D R3): ``hc_pre`` / ``hc_post`` are decoder-layer methods, not submodules, so the DSv4
capture records them under the step key ``hc_calls`` (payload ``hc_calls = {"names", "steps"}``), never in
``boundaries``. :func:`hc_projection` turns that record into captured boundaries with their calls per step, read from
``facts/capture_summary.json`` key ``hc_calls`` (written by ``facts.py migrate`` for a DSv4 task,
``facts.hc_calls_summary``: ``calls_per_step``) or, for a dump task without it, from ``reference_io/rank0.pt``
(``contract_draft._hc_calls_capture``).

Stdlib only (backend_table is stdlib); nothing reads ``os.environ``: the deployment's env is the task's
``meta.regime.env``.
"""

from __future__ import annotations

import backend_table as BT

WRITTEN_FOR = {"sglang": "5d9c956f8e (0.0.0+g5d9c956f8e, DeepSeek-V4-Flash, gfx942; MKE2E T05)"}


def _registry():
    """The D1 harness registry ``sgl_dsv4`` (stdlib only): an importable one (a task's hooks dir on sys.path), else
    the kernel-ut example copy (``layer/examples/sglang/hooks/sgl_dsv4.py``; MKE2E TOOL_BUG: it is not in tools/),
    else (MKSLIM3 WP-T2: kernel-ut retired that file from the tree, MKSLIM2 WP-D1) its proven bytes
    (``layer/tools/vendor_hooks.py`` ``PROVEN_REV``, read from this checkout's git objects)."""
    import sys
    try:
        import sgl_dsv4
        return sgl_dsv4
    except ImportError:
        pass
    import importlib.util
    import os
    import types
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "e2e_workflow")):
        d = os.path.dirname(d)
    layer = os.path.join(d, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut", "layer")
    p = os.path.join(layer, "examples", "sglang", "hooks", "sgl_dsv4.py")
    if os.path.isfile(p):
        spec = importlib.util.spec_from_file_location("sgl_dsv4", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        vp = os.path.join(layer, "tools", "vendor_hooks.py")
        vspec = importlib.util.spec_from_file_location("_t2_vendor_hooks", vp)
        vh = importlib.util.module_from_spec(vspec)
        vspec.loader.exec_module(vh)
        src = (vh.PROVEN_REV, "examples/sglang/hooks/sgl_dsv4.py")
        mod = types.ModuleType("sgl_dsv4")
        mod.__file__ = f"{vp} --proven ({src[0][:8]}:{src[1]})"
        exec(compile(vh._bytes(src), mod.__file__, "exec", dont_inherit=True), mod.__dict__)
    sys.modules.setdefault("sgl_dsv4", mod)
    return mod


ATTN_ARG = "dsv4"
ATTN_TABLE = "sgl_dsv4_sparse_mla"
CI_TABLE = "sgl_dsv4_compressor_indexer"
MHC_TABLE = "sgl_aiter_mhc"
MOE_TABLE = "sgl_dsv4_mxfp4_moe"
DSV4_TABLES = (ATTN_TABLE, CI_TABLE, MHC_TABLE, MOE_TABLE)
RECIPES = ("hc_unfused_attn_sgl", "attn_sparse_latent_sgl", "hc_unfused_ffn_sgl", "hc_unfused_out_sgl")
HARNESS = "cases_sglang_dsv4_mt"          # the D1 layer harness (meta.layer_harness), recorded as a fact only
HC_NAMES = ("hc_pre", "hc_post")
HC_CALLS = 2                              # hc_pre / hc_post calls per step: attn + ffn (hc_unfused_*_sgl recipes)
FALLBACK_MOE_TABLE = "sgl_aiter_fp8_moe"  # contract_draft.SGLANG_TABLES["moe"] (the block-fp8 experts path)
# env / server args read by the scope check (recorded in the fact sgl_dsv4_scope_env)
SCOPE_ENV = ("SGLANG_USE_AITER", "SGLANG_HACK_FLASHMLA_BACKEND", "SGLANG_DSV4_UNIFIED_KV_FP8", "SGLANG_RAGGED_VERIFY_MODE",
             "SGLANG_DSV4_COMPRESS_STATE_DTYPE", "SGLANG_DSA_HIP_DISABLE_PRESHUFFLE", "SGLANG_W3_GFX942_A16W4_MOE",
             "SGLANG_DSV4_FP4_EXPERTS", "SGLANG_DSV4_FP4_DEQUANT", "SGLANG_MLA_HCA_KV_SPLITS",
             "SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "AITER_BF16_FP8_MOE_BOUND", "SGLANG_OPT_USE_FLASHINFER_MHC")
HCA_KV_SPLITS_DEFAULT = 4                 # sglang/srt/environ.py:1030


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


# architectures SGLang 5d9c's model override forces onto attention_backend "dsv4" (5d9c
# arg_groups/model_overrides/deepseek_v4.py:18-24, @_register_for("DeepseekV4ForCausalLM"))
OVERRIDE_ARCHS = ("DeepseekV4ForCausalLM",)
_OVERRIDE_SRC = ("sglang 5d9c model override arg_groups/model_overrides/deepseek_v4.py:18-24 forces attention_backend "
                 "'dsv4' for DeepseekV4ForCausalLM (a declaration beats the raw flag: arg_groups/overrides.py:178-190)")


def opt_in(facts: dict) -> str | None:
    """Why ``facts`` are an SGLang DeepSeek-V4 layer (a short reason), or None. ``framework == "sglang"`` and any of:
    the recorded attention backend is ``dsv4``; the meta declares the D1 harness (``sgl_dsv4.declared``); the config
    ``model_type`` is in ``sgl_dsv4.MODEL_TYPES``; the config architecture is in :data:`OVERRIDE_ARCHS`. The D1
    registry (``sgl_dsv4``) is imported only when a cheap pre-check could match (never for another model)."""
    f = facts or {}
    if f.get("framework") != "sglang":
        return None
    if str(f.get("attn_raw") or "") == ATTN_ARG:
        return "attention backend dsv4"
    meta = f.get("meta") if isinstance(f.get("meta"), dict) else {}
    cfg = f.get("cfg") if isinstance(f.get("cfg"), dict) else {}
    archs = cfg.get("architectures") if isinstance(cfg.get("architectures"), list) else []
    mt = str(cfg.get("model_type") or "")
    if not ("layer_harness" in meta or "sgl_dsv4" in meta or mt.startswith("deepseek_v4")
            or any(a in OVERRIDE_ARCHS for a in archs)):
        return None
    sgl_dsv4 = _registry()   # the D1 registry (stdlib only), loaded only for a possible DSv4 task
    if sgl_dsv4.declared(meta):
        return "meta declares the DSv4 harness (sgl_dsv4.declared)"
    if mt in sgl_dsv4.MODEL_TYPES:
        return f"config model_type {mt} (sgl_dsv4.MODEL_TYPES)"
    if any(a in OVERRIDE_ARCHS for a in archs):
        return "config architecture DeepseekV4ForCausalLM: " + _OVERRIDE_SRC
    return None


def is_sgl_dsv4(facts: dict) -> bool:
    """An SGLang DeepSeek-V4 layer task (:func:`opt_in`)."""
    return opt_in(facts) is not None


def _regime(facts):
    r = ((facts or {}).get("meta") or {}).get("regime")
    return r if isinstance(r, dict) else {}


def env_of(facts: dict) -> dict:
    """The deployment's env (``facts["env"]`` = meta.regime.env), str values; never ``os.environ``."""
    env = (facts or {}).get("env")
    if not isinstance(env, dict):
        env = _regime(facts).get("env")
    return {str(k): str(v) for k, v in (env or {}).items() if v is not None}


def engine_of(facts: dict) -> dict:
    """``meta.regime.engine`` (the recorded server args), {} when absent."""
    e = _regime(facts).get("engine")
    return e if isinstance(e, dict) else {}


def _flags(facts):
    return [str(x) for x in _regime(facts).get("serve_flags") or []]


def _flag_value(flags, *names):
    """The value of the first of ``names`` on the serve command line (``--x v`` or ``--x=v``), a str; None when
    absent."""
    for i, f in enumerate(flags):
        for name in names:
            if f == name and i + 1 < len(flags):
                return flags[i + 1]
            if f.startswith(name + "="):
                return f.split("=", 1)[1]
    return None


def _has_flag(flags, *names):
    return any(f == n or f.startswith(n + "=") for f in flags for n in names)


_UNREADABLE = object()


def _setting(eng, keys, flags, names):
    """A server arg as an int: the engine record (``meta.regime.engine``) first, else the serve flag (str parsed);
    None when neither records it, :data:`_UNREADABLE` when one records a value that is not an int."""
    for k in keys:
        if eng.get(k) is not None:
            v = _int_any(eng.get(k))
            return _UNREADABLE if v is None else v
    if _has_flag(flags, *names):
        v = _int_any(_flag_value(flags, *names))
        return _UNREADABLE if v is None else v
    return None


# server args whose absence has a source-backed value (else: missing input, fail closed)
EP_FLAGS = ("--ep-size", "--expert-parallel-size", "--ep")          # 5d9c arg_groups/fields/parallel.py:281-287
EP_KEYS = ("ep_size", "expert_parallel_size", "moe_ep_size")
EP_DEFAULT_SRC = "ServerArgs.ep_size default 1 (sglang 5d9c arg_groups/fields/parallel.py:281-287)"
PAGE_SIZE_SRC = "the DSv4 model override sets page_size 256 (sglang 5d9c arg_groups/model_overrides/deepseek_v4.py:51-61)"
TP_FLAGS = ("--tp-size", "--tensor-parallel-size")                  # 5d9c arg_groups/fields/parallel.py:45-51
TP_KEYS = ("tp_size", "tensor_parallel_size")
# r2-d2#1: the A2A backends whose post-process sets ep_size = tp_size (5d9c arg_groups/overrides.py:1579-1593,
# 1610-1621 _a2a_ep_size); enable_waterfill forces 'deepep' (overrides.py:1596-1607); dwdp_size > 1 declares
# ep_size = dwdp_size (== tp_size, asserted; parallel_hook.py:422-432, 474-478)
A2A_EP_SPANNING = frozenset({"megamoe", "deepep", "deepep_v2", "mooncake", "nixl", "ascend_fuseep", "flashinfer",
                             "flashinfer_megamoe", "mori", "pplx"})
A2A_FLAGS = ("--moe-a2a-backend",)
MEGAMOE_ALIAS_SRC = ("moe_runner_backend 'megamoe' is an alias that resolves moe_a2a_backend 'megamoe' "
                     "(sglang 5d9c arg_groups/mega_moe_hook.py:258-276)")
A2A_DEFAULT_SRC = "ServerArgs.moe_a2a_backend default 'none' (sglang 5d9c arg_groups/fields/exec_.py:798-831)"
WATERFILL_SRC = ("enable_waterfill overrides moe_a2a_backend to 'deepep' unless deepep / megamoe "
                 "(sglang 5d9c arg_groups/overrides.py:1596-1607)")
A2A_EP_SRC = ("an A2A MoE backend spanning EP sets ep_size = tp_size (sglang 5d9c arg_groups/overrides.py:1579-1593, "
              "1610-1621 _a2a_ep_size)")
DWDP_EP_SRC = ("dwdp_size > 1 declares ep_size = dwdp_size (== tp_size; sglang 5d9c arg_groups/parallel_hook.py:"
               "422-432, 474-478)")
DSPARK_TOPK_SRC = "DSpark forces speculative_eagle_topk 1 (sglang 5d9c arg_groups/speculative_hook.py:706-721)"
DSPARK_Q_SRC = ("DSpark verify window = gamma + 1 = speculative_dspark_block_size + 1 "
                "(sglang 5d9c arg_groups/speculative_hook.py:735-771)")


def speculative_algorithm(facts: dict) -> str:
    """The deployment's speculative algorithm (meta.mt.verify.algorithm, else the engine record, else the flag);
    '' when none is recorded."""
    f = facts or {}
    meta = f.get("meta") or {}
    mt = meta.get("mt") if isinstance(meta.get("mt"), dict) else {}
    ver = mt.get("verify") if isinstance(mt.get("verify"), dict) else {}
    return str(ver.get("algorithm") or engine_of(f).get("speculative_algorithm")
               or _flag_value(_flags(f), "--speculative-algorithm") or "")


def moe_a2a_backend(facts: dict) -> tuple:
    """``(backend, source)``: the MoE A2A backend the deployment resolves -- the recorded ``moe_a2a_backend`` (engine
    record, else ``--moe-a2a-backend``), 'deepep' when enable_waterfill is recorded without deepep / megamoe, else the
    ServerArgs default 'none' (fw_sglang drops engine values equal to the parser default, so an unrecorded value is
    the default)."""
    f = facts or {}
    eng = engine_of(f)
    flags = _flags(f)
    runner = eng.get("moe_runner_backend")
    runner = str(runner) if runner is not None else _flag_value(flags, "--moe-runner-backend")
    if runner == "megamoe":
        # --moe-runner-backend megamoe is an alias: it resolves moe_a2a_backend 'megamoe' over any other value
        return "megamoe", MEGAMOE_ALIAS_SRC
    rec = eng.get("moe_a2a_backend")
    rec = str(rec) if rec is not None else _flag_value(flags, *A2A_FLAGS)
    wf = eng.get("enable_waterfill")
    waterfill = _truthy(wf) if wf is not None else _has_flag(flags, "--enable-waterfill")
    if waterfill and rec not in ("deepep", "megamoe"):
        return "deepep", WATERFILL_SRC
    if rec:
        return rec, "recorded server arg"
    return "none", A2A_DEFAULT_SRC


def _tp_size(facts):
    """The tensor-parallel size: the recorded server arg, else the task's ``tp`` (meta.tp); None when unreadable."""
    f = facts or {}
    v = _setting(engine_of(f), TP_KEYS, _flags(f), TP_FLAGS)
    if v is _UNREADABLE:
        return None
    if v is not None:
        return v
    return _int(f.get("tp")) or _int((f.get("meta") or {}).get("tp"))


def _ep_resolved(facts):
    """``(ep_size, source)`` when a recorded A2A backend / waterfill / dwdp forces ep_size (the source's own
    resolution beats the recorded or default ep_size); None otherwise. A forced ep whose tp is unreadable is
    ``(None, why)`` (missing input: fail closed)."""
    f = facts or {}
    a2a, a2a_src = moe_a2a_backend(f)
    dwdp = _setting(engine_of(f), ("dwdp_size",), _flags(f), ("--dwdp-size",))
    if a2a in A2A_EP_SPANNING:
        src = A2A_EP_SRC + f" [moe_a2a_backend {a2a!r}: {a2a_src}]"
    elif dwdp is _UNREADABLE:
        return None, "recorded dwdp_size is not an int (dwdp_size > 1 forces ep_size)"
    elif isinstance(dwdp, int) and dwdp > 1:
        return dwdp, DWDP_EP_SRC
    else:
        return None
    tp = _tp_size(f)
    return (tp, src) if tp else (None, src + "; tp_size not readable")


def server_settings(facts: dict) -> dict:
    """``{name: (value, source)}`` of the server args the DSv4 facts and scope read: ``ep_size``, ``page_size``,
    ``eagle_topk``, ``num_draft_tokens``. A value is the recorded one (engine record, else the serve flag parsed as
    an int); when neither records it, the source-backed value SGLang 5d9c resolves for a DSv4 deployment (EP default
    1 -- but ep_size = tp_size whenever an EP-spanning A2A backend / waterfill / dwdp is recorded, :func:`_ep_resolved`
    --, the override's page_size 256, DSpark's topk 1 / gamma + 1, no speculation -> topk 0 / 0 draft tokens), else
    None (missing: the scope fails closed). An unparsable recorded value is None too."""
    f = facts or {}
    eng = engine_of(f)
    flags = _flags(f)
    algo = speculative_algorithm(f).upper()
    out = {}

    def put(name, v, src_rec, fallback):
        if v is _UNREADABLE:
            out[name] = (None, "recorded value is not an int")
        elif v is not None:
            out[name] = (v, src_rec)
        else:
            out[name] = fallback

    forced = _ep_resolved(f)
    if forced is not None:
        out["ep_size"] = forced
    else:
        put("ep_size", _setting(eng, EP_KEYS, flags, EP_FLAGS), "recorded server arg", (1, EP_DEFAULT_SRC))
    put("page_size", _setting(eng, ("page_size",), flags, ("--page-size",)), "recorded server arg",
        (256, PAGE_SIZE_SRC))
    if algo == "DSPARK":
        out["eagle_topk"] = (1, DSPARK_TOPK_SRC)
    else:
        put("eagle_topk", _setting(eng, ("speculative_eagle_topk",), flags, ("--speculative-eagle-topk",)),
            "recorded server arg", (0, "no speculative algorithm (None -> 0)") if not algo else
            (None, f"speculative algorithm {algo} without a recorded speculative_eagle_topk"))
    mt = (f.get("meta") or {}).get("mt")
    ver = mt.get("verify") if isinstance(mt, dict) and isinstance(mt.get("verify"), dict) else {}
    q = _int_any(ver.get("q_per_req"))
    if q:
        out["num_draft_tokens"] = (q, "meta.mt.verify.q_per_req")
    else:
        blk = _setting(eng, ("speculative_dspark_block_size",), flags, ("--speculative-dspark-block-size",))
        dspark = ((blk + 1, DSPARK_Q_SRC) if algo == "DSPARK" and isinstance(blk, int) and blk > 0 else
                  (None, "speculative algorithm DSPARK without a recorded draft-token count or block size"))
        put("num_draft_tokens", _setting(eng, ("speculative_num_draft_tokens",), flags,
                                         ("--speculative-num-draft-tokens",)), "recorded server arg",
            (0, "no speculative algorithm") if not algo else dspark if algo == "DSPARK" else
            (None, f"speculative algorithm {algo} without a recorded speculative_num_draft_tokens"))
    return out


def moe_table(facts: dict, fallback: str = FALLBACK_MOE_TABLE) -> str:
    """The MoE table of an SGLang DSv4 layer: :data:`MOE_TABLE` for MXFP4 experts (facts ``sgl_dsv4_fp4_experts``)
    without SGLANG_DSV4_FP4_DEQUANT, else ``fallback`` (block-fp8 experts)."""
    if (facts or {}).get("sgl_dsv4_fp4_experts") and not _truthy(env_of(facts).get("SGLANG_DSV4_FP4_DEQUANT", "0")):
        return MOE_TABLE
    return fallback


def _int(v):
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _int_any(v):
    """``_int`` that also parses an int written as a string (a serve flag value); None otherwise."""
    if isinstance(v, str):
        try:
            return int(v.strip())
        except ValueError:
            return None
    return _int(v)


def hc_projection(hc_summary, boundaries=None, boundary_calls=None):
    """RECONCILE_D R3: ``(boundaries, boundary_calls, names)`` with the capture's hc calls projected as captured
    boundaries. ``hc_summary``: ``{"names": [...], "calls_per_step": {name: n}}`` (facts.hc_calls_summary; a list value
    = the steps disagree: not projected). Names without a consistent count are left out of ``boundary_calls`` (the
    recipes then report the count as not recorded); ``boundaries`` gains every recorded name."""
    bnd = sorted(set(boundaries or []))
    calls = dict(boundary_calls) if isinstance(boundary_calls, dict) else None
    if not isinstance(hc_summary, dict):
        return bnd, calls, []
    names = [str(n) for n in hc_summary.get("names") or [] if str(n) in HC_NAMES]
    per = hc_summary.get("calls_per_step") if isinstance(hc_summary.get("calls_per_step"), dict) else {}
    got = []
    for n in names:
        if n not in bnd:
            bnd.append(n)
        c = per.get(n)
        if isinstance(c, int) and not isinstance(c, bool) and c >= 0:
            calls = dict(calls or {})
            calls[n] = c
            got.append(n)
    return sorted(bnd), calls, got


def hc_summary_of_payload(ref) -> dict | None:
    """``{"names", "calls_per_step"}`` of a DSv4 capture payload (``reference_io/rank0.pt`` read as a dict): the
    payload's ``hc_calls`` declaration names and, per name, the calls each step carrying ``hc_calls`` recorded (an int
    when every such step agrees, else the sorted list). None when the payload records no hc calls (every non-DSv4
    capture). The same reading as ``facts.hc_calls_summary`` (D1), restricted to what the projection needs."""
    if not isinstance(ref, dict):
        return None
    decl = ref.get("hc_calls")
    steps = [s.get("hc_calls") for s in ref.get("steps") or []
             if isinstance(s, dict) and isinstance(s.get("hc_calls"), dict) and s.get("hc_calls")]
    if not steps and not isinstance(decl, dict):
        return None
    decl = decl if isinstance(decl, dict) else {}
    names = [str(n) for n in decl.get("names") or []] or sorted({str(n) for h in steps for n in h})

    def n_calls(v):
        return len(v) if isinstance(v, (list, tuple)) else (1 if isinstance(v, dict) else 0)

    per = {}
    for n in names:
        c = sorted({n_calls(h.get(n)) for h in steps})
        per[n] = c[0] if len(c) == 1 else c
    return {"names": names, "calls_per_step": per}


def inherit_layer_attrs(msrc):
    """``model_src`` (model_source.read) with the decoder layer's INHERITED submodule classes added to ``attrs``
    (``self.input_layernorm = RMSNorm(...)`` lives in DeepseekV4DecoderLayerBase, a base of the deployed
    DeepseekV4PlatformDecoderLayer, sglang/srt/models/deepseek_v4.py:2971, 3536-3542): for every base class defined in
    the same module (recursively, MRO order of the class statement), each ``Base.attr`` the reader recorded and the
    layer class itself does not assign. None when nothing is added (no source, no base in the module)."""
    import ast
    import copy
    if not isinstance(msrc, dict) or not msrc.get("file") or not msrc.get("layer_class"):
        return None
    try:
        with open(msrc["file"]) as fh:
            tree = ast.parse(fh.read())
    except (OSError, SyntaxError):
        return None
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}

    def bases(name, seen):
        out = []
        for b in classes[name].bases if name in classes else []:
            bn = b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else None)
            if bn in classes and bn not in seen:
                seen.add(bn)
                out += [bn] + bases(bn, seen)
        return out

    attrs = msrc.get("attrs") or {}
    add = {}
    for b in bases(msrc["layer_class"], set()):
        for k, v in attrs.items():
            if k.startswith(b + ".") and "." not in k[len(b) + 1:]:
                a = k[len(b) + 1:]
                if a not in attrs and a not in add:
                    add[a] = v
    if not add:
        return None
    out = copy.deepcopy(msrc)
    out["attrs"] = dict(attrs, **add)
    out["inherited_attrs"] = sorted(add)
    return out


def dsv4_facts(facts: dict, cfg: dict, hc_summary=None) -> dict:
    """The facts an SGLang DSv4 layer adds to (or overrides in) ``contract_draft._sglang_facts`` -- called only when
    :func:`is_sgl_dsv4`. ``hc_summary``: the capture's hc calls (:func:`hc_projection`)."""
    f = facts or {}
    cfg = cfg or {}
    env = env_of(f)
    eng = engine_of(f)
    flags = _flags(f)
    meta = f.get("meta") or {}
    li = _int(f.get("layer_index"))
    ratios = cfg.get("compress_ratios")
    ratio = _int(ratios[li]) if isinstance(ratios, list) and li is not None and 0 <= li < len(ratios) else None
    n_hash = _int(cfg.get("num_hash_layers")) or 0
    is_hash = li is not None and li < n_hash
    gfx = str(f.get("gfx") or "")
    use_aiter = bool(f.get("sglang_use_aiter"))
    hc_unfused = not (use_aiter and gfx[:5] == "gfx95") and not bool(cfg.get("hc_pre_from_prev_sublayer", False))
    # model_config.py:654-668: SGLANG_DSV4_FP4_EXPERTS when set, else the checkpoint probe (config expert_dtype is the
    # CPU-readable stand-in for it), else the env default True (environ.py:1622)
    if "SGLANG_DSV4_FP4_EXPERTS" in env:
        fp4 = _truthy(env["SGLANG_DSV4_FP4_EXPERTS"])
        fp4_src = "env SGLANG_DSV4_FP4_EXPERTS"
    elif cfg.get("expert_dtype") is not None:
        fp4 = str(cfg.get("expert_dtype")).lower() == "fp4"
        fp4_src = "config expert_dtype (stand-in for the checkpoint probe try_detect_fp4_experts)"
    else:
        fp4, fp4_src = True, "SGLANG_DSV4_FP4_EXPERTS default True (environ.py:1622)"
    fusion = bool(eng.get("enforce_shared_experts_fusion")) or "--enforce-shared-experts-fusion" in flags
    srv = server_settings(f)
    ep = srv["ep_size"][0]
    # under EP SGLang scales the fused shared expert by 1 / ep_size (deepseek_v2.py:713-722): not this path
    fused_shared = 1 if fusion and (_int(cfg.get("n_shared_experts")) or 0) == 1 and ep == 1 else 0
    rsf = cfg.get("routed_scaling_factor")
    rsf = float(rsf) if isinstance(rsf, (int, float)) and not isinstance(rsf, bool) and rsf else None
    shared_score = (1.0 / rsf) if is_hash and rsf else 1.0
    determ = bool(eng.get("enable_deterministic_inference")) or "--enable-deterministic-inference" in flags \
        or _truthy(env.get("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "0"))
    algo = speculative_algorithm(f)
    q = srv["num_draft_tokens"][0]
    hca = env.get("SGLANG_MLA_HCA_KV_SPLITS")
    try:
        hca_splits = int(hca) if hca not in (None, "") else HCA_KV_SPLITS_DEFAULT
    except ValueError:
        hca_splits = None
    out = {
        "sgl_dsv4": True,
        "sgl_dsv4_harness": meta.get("layer_harness") == HARNESS,
        "sgl_dsv4_layer_ratio": ratio,
        "sgl_dsv4_hash_layer": is_hash,
        "sgl_dsv4_hc_unfused": hc_unfused,
        "sgl_dsv4_fp4_experts": fp4,
        "sgl_dsv4_fp4_experts_source": fp4_src,
        "sgl_dsv4_fused_shared": fused_shared,
        "sgl_dsv4_shared_score": shared_score,
        "router_logits_dtype": "fp32" if determ else "bf16",
        "router_logits_dtype_source": ("SGLang MoEGate on HIP: deterministic inference -> torch.mm fp32 "
                                       "(sglang/srt/models/deepseek_v2.py:567-570)" if determ else
                                       "SGLang MoEGate on HIP: aiter_dsv3_router_gemm (tgemm.mm otype bf16) / F.linear "
                                       "bf16; the tiny fp32 router GEMM is CUDA-only "
                                       "(sglang/srt/models/deepseek_v2.py:566-586)"),
        "has_post_layernorm": False,
        "sgl_dsv4_decode_deployed": algo.upper() != "DSPARK",
        "sgl_dsv4_num_draft_tokens": q,
        "hca_kv_splits": hca_splits,
        "use_aiter": use_aiter,
        "sgl_dsv4_scope_env": {k: env[k] for k in SCOPE_ENV if k in env},
        "sgl_dsv4_opt_in": opt_in(f),
        "sgl_dsv4_server_args": {k: {"value": v, "source": src} for k, (v, src) in srv.items()},
        "sgl_dsv4_ep_size": ep,
        "sgl_dsv4_moe_a2a_backend": moe_a2a_backend(f)[0],
        # batch-invariant mode (model_runner.py:827-832) swaps the aiter rmsnorm for rms_norm_batch_invariant (an rne
        # store, batch_invariant_ops.py:892-894; layernorm.py:671): the attention reference raises Gap on it
        "deterministic_inference": determ,
        # SGLang's EP flags (--ep-size / --expert-parallel-size / --ep, parallel.py:281-287) besides vLLM's
        # --enable-expert-parallel (the generic fact); an unreadable EP size counts as EP (fail closed)
        "expert_parallel": bool(f.get("expert_parallel")) or ep is None or ep > 1,
    }
    attn_raw = str(f.get("attn_raw") or "")
    if not attn_raw:
        # no attention backend recorded: SGLang's DSv4 model override forces dsv4
        out.update(attn_raw=ATTN_ARG, attn_raw_source=_OVERRIDE_SRC, attn_backend=ATTN_TABLE,
                   attn_backend_path=f"sglang/{ATTN_TABLE}",
                   backend_unresolved=[k for k in f.get("backend_unresolved") or [] if k != "attn"])
    elif attn_raw != ATTN_ARG:
        out["sgl_dsv4_attn_conflict"] = attn_raw
    t = moe_table(dict(f, **out))
    if f.get("is_moe"):
        out.update(moe_backend=t, moe_backend_path=f"sglang/{t}",
                   moe_backend_source=("framework sglang DSv4: MXFP4 experts (W3 a16w4 on gfx942; aiter fused_moe a8w4 "
                                       "on gfx95)" if t == MOE_TABLE else
                                       "framework sglang DSv4: block-fp8 experts (SGLANG_DSV4_FP4_DEQUANT / not fp4)"))
    msrc = inherit_layer_attrs(f.get("model_src"))
    if msrc is not None:
        out["model_src"] = msrc
    bnd, calls, got = hc_projection(hc_summary, f.get("boundaries"), f.get("boundary_calls"))
    out["sgl_dsv4_hc_projected"] = got
    if got or bnd != sorted(set(f.get("boundaries") or [])):
        out.update(boundaries=bnd, boundary_calls=calls)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the capture worker's facts (``facts/sgl_dsv4.json``, written by prefix_live_sglang_dsv4.dsv4_facts under
# MK_PREFIX_FACTS=1): what only the serving process could see. Read by the draft of an SGLang DSv4 task only.
# ---------------------------------------------------------------------------------------------------------------------

# the keys of the capture fact the draft keeps (fact ``capture_worker_fact``) and cross-checks
CAPTURE_FACT_KEYS = ("gfx", "cu_count", "model_type", "layer_id", "compress_ratio", "unified_kv_fp8", "swa_window",
                     "state_dtype", "index_k_preshuffle", "index_k_fp8", "hc_fused", "decode_deployed", "env",
                     "resolved_env", "max_model_len", "context_length_arg")
_USE_AITER = "SGLANG_USE_AITER"
_DETERM = "SGLANG_ENABLE_DETERMINISTIC_INFERENCE"


def capture_fact_name() -> str:
    """``facts/<name>`` of the capture worker's DSv4 facts (``sgl_dsv4.FACTS``)."""
    sgl_dsv4 = _registry()
    return f"facts/{sgl_dsv4.FACTS}"


def read_capture_fact(task: str):
    """``(fact, problem)``: the task's ``facts/sgl_dsv4.json`` (None when absent: nothing to ingest), or a problem
    when it exists but is not a JSON object."""
    import json
    import os
    name = capture_fact_name()
    p = os.path.join(task, *name.split("/"))
    if not os.path.isfile(p):
        return None, None
    try:
        with open(p) as fh:
            d = json.load(fh)
    except (OSError, ValueError) as e:
        return None, f"sgl_dsv4: {name} is not readable JSON ({e}): the capture worker's facts are not cross-checked"
    if not isinstance(d, dict):
        return None, f"sgl_dsv4: {name} is not a JSON object"
    return d, None


def _pos_int(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def capture_fill(facts: dict, fact, read_problem=None) -> dict:
    """The facts an SGLang DSv4 draft takes from the capture worker's ``facts/sgl_dsv4.json`` (``fact``, None when
    absent: {} -- no key changes). Fills only what the task does not otherwise record:

      * ``cu_count`` (the worker's ``multi_processor_count``) when neither meta.cu_count nor the plan's
        ``device.physical_cu_count`` records it (``facts["cu_count"]`` as contract_draft resolved it); both recorded
        and different: ``cu_count`` None + ``cu_count_conflict`` and a draft problem (no side is picked);
      * ``max_model_len`` (the worker's ``model_config.context_len``: the c128 decode's every-entry width
        max_model_len / compress_ratio, ``sgl_dsv4_sparse_mla`` extra_width) when the task does not record it; both
        recorded and different: ``max_model_len`` None + ``max_model_len_conflict`` and a draft problem;
      * ``sglang_use_aiter`` when ``meta.regime.env`` does not set SGLANG_USE_AITER: the worker's env (unset = SGLang's
        default off) replaces the drafting process's env (not a deployment record); a drafting env that says
        otherwise is a draft problem. A worker value that is not a canonical spelling (``1`` / ``true`` / ``0`` /
        ``false``, case-insensitive, unstripped: what both of SGLang's readers, ``EnvBool`` and
        ``get_bool_env_var``, agree on) is a draft problem and ``sglang_use_aiter`` None (no guessed value).

    A fact whose ``schema`` is not ``sgl_dsv4.SCHEMA`` fills nothing (no ``capture_worker_fact``): a draft problem only.
    Every other cross-check of the fact is :func:`capture_problems` (on the finished facts). The kept subset is the
    fact ``capture_worker_fact``; conflicts found here are ``capture_worker_conflicts``."""
    sgl_dsv4 = _registry()
    f = facts or {}
    if not isinstance(fact, dict):
        return {"capture_worker_conflicts": [read_problem]} if read_problem else {}
    name = capture_fact_name()
    if fact.get("schema") != sgl_dsv4.SCHEMA:
        return {"capture_worker_conflicts": [f"sgl_dsv4: {name} schema {fact.get('schema')!r} is not "
                                             f"{sgl_dsv4.SCHEMA!r}: the capture worker's facts are not ingested "
                                             f"(re-capture with this harness)"]}
    out = {"capture_worker_fact": {k: fact[k] for k in CAPTURE_FACT_KEYS if k in fact}}
    conflicts = []
    rec, got = _pos_int(f.get("cu_count")), _pos_int(fact.get("cu_count"))
    if rec is not None and got is not None and rec != got:
        conflicts.append(f"sgl_dsv4: the serving device's CU count disagrees: {rec} (meta.cu_count / the plan's "
                         f"device.physical_cu_count) vs {got} ({name} cu_count, the capture worker's device): the "
                         f"decode split count depends on it; fix the record")
        out.update(cu_count=None, cu_count_conflict={"recorded": rec, "capture": got})
    elif rec is None and got is not None:
        out.update(cu_count=got, cu_count_source=f"{name} cu_count (the capture worker's device properties)")
    elif fact.get("cu_count") is not None and got is None:
        conflicts.append(f"sgl_dsv4: {name} cu_count {fact.get('cu_count')!r} is not a positive integer")
    # the harness worker's model_config.context_len (the c128 every-entry width's max_model_len): filled only when
    # the task does not otherwise record max_model_len; both recorded and different: None + a problem
    rec, got = _pos_int(f.get("max_model_len")), _pos_int(fact.get("max_model_len"))
    if rec is not None and got is not None and rec != got:
        conflicts.append(f"sgl_dsv4: max_model_len disagrees: {rec} (the task's record) vs {got} ({name} "
                         f"max_model_len, the capture worker's model_config.context_len): fix the record")
        out.update(max_model_len=None, max_model_len_conflict={"recorded": rec, "capture": got})
    elif rec is None and got is not None:
        out.update(max_model_len=got, max_model_len_source=(
            f"{name} max_model_len ({fact.get('max_model_len_source') or 'the capture worker'})"))
    elif fact.get("max_model_len") is not None and got is None:
        conflicts.append(f"sgl_dsv4: {name} max_model_len {fact.get('max_model_len')!r} is not a positive integer")
    henv = fact.get("env") if isinstance(fact.get("env"), dict) else None
    if henv is not None and _USE_AITER in henv and _USE_AITER not in env_of(f):
        hv = henv[_USE_AITER]
        canon = hv is None or (isinstance(hv, str) and hv.lower() in ("1", "true", "0", "false"))
        val = hv.lower() in ("1", "true") if hv is not None and canon else False
        drafted = f.get("sglang_use_aiter")
        if not canon:
            conflicts.append(f"sgl_dsv4: {name} env SGLANG_USE_AITER={hv!r}: non-canonical SGLANG_USE_AITER spelling "
                             f"(not 1 / true / 0 / false; SGLang's EnvBool and get_bool_env_var readers disagree "
                             f"on it): the attention path is not inferred; record SGLANG_USE_AITER in "
                             f"meta.regime.env")
            out.update(sglang_use_aiter=None,
                       sglang_use_aiter_source=f"{name} env: non-canonical spelling {hv!r} (not inferred)")
        elif drafted is not None and bool(drafted) != val:
            conflicts.append(f"sgl_dsv4: SGLANG_USE_AITER: the drafting process's env reads {drafted} but the "
                             f"capture worker ran with {hv!r} ({name} env): meta.regime.env does not record it; "
                             f"record SGLANG_USE_AITER in meta.regime.env")
        if canon:
            out.update(sglang_use_aiter=val,
                       sglang_use_aiter_source=(f"{name} env (the capture worker's)" if hv is not None else
                                                f"{name} env: unset in the capture worker (SGLang's default off)"))
    if conflicts:
        out["capture_worker_conflicts"] = conflicts
    return out


def _base_gfx(g):
    return str(g or "").split(":")[0]


def capture_problems(facts: dict) -> list:
    """Draft problems from the capture worker's facts (``capture_worker_fact``, :func:`capture_fill`): its
    conflicts, and every recorded worker fact the draft reads otherwise that disagrees with it -- arch, model type,
    layer / ratio, unified-KV fp8 rows (the tables describe bf16 unified rows), the compressor state dtype, the
    index-K preshuffle (scope input ``preshuffle_disabled``), fused mHC, decode deployment, and the env (a name the
    deploy env sets that the worker ran with another value / unset; a scope env name the deploy env does not set but
    the worker ran with; the resolved deterministic-inference switch). [] without a capture fact."""
    f = facts or {}
    out = list(f.get("capture_worker_conflicts") or [])
    cf = f.get("capture_worker_fact")
    if not isinstance(cf, dict):
        return out
    name = capture_fact_name()
    env = env_of(f)
    sgl_dsv4 = _registry()

    def bad(what):
        out.append(f"sgl_dsv4: {name} {what}")

    if cf.get("gfx"):
        if not f.get("gfx"):
            bad(f"gfx {cf['gfx']!r} but meta.gfx is not recorded: the draft's arch-keyed facts are unresolved")
        elif _base_gfx(cf["gfx"]) != _base_gfx(f.get("gfx")):
            bad(f"gfx {cf['gfx']!r} != meta.gfx {f.get('gfx')!r}")
    cfg = f.get("cfg") if isinstance(f.get("cfg"), dict) else {}
    if cf.get("model_type") is not None and cfg.get("model_type") is not None \
            and str(cf["model_type"]) != str(cfg["model_type"]):
        bad(f"model_type {cf['model_type']!r} != config model_type {cfg['model_type']!r}")
    if cf.get("layer_id") is not None and _int(f.get("layer_index")) is not None \
            and _int(cf["layer_id"]) != _int(f.get("layer_index")):
        bad(f"layer_id {cf['layer_id']!r} != the task's layer_index {f.get('layer_index')!r}")
    if cf.get("compress_ratio") is not None and _int(cf["compress_ratio"]) != _int(f.get("sgl_dsv4_layer_ratio")):
        bad(f"compress_ratio {cf['compress_ratio']!r} != config compress_ratios[layer] "
            f"{f.get('sgl_dsv4_layer_ratio')!r}")
    if "unified_kv_fp8" in cf and cf["unified_kv_fp8"] is not False:
        bad(f"unified_kv_fp8 {cf['unified_kv_fp8']!r}: the pool's unified KV is not observed as bf16 rows, which the "
            f"DSv4 tables' kv_format ({ATTN_TABLE}) describe")
    sd = env.get("SGLANG_DSV4_COMPRESS_STATE_DTYPE", "float32")
    if cf.get("state_dtype") is not None and str(cf["state_dtype"]) != sd:
        bad(f"state_dtype {cf['state_dtype']!r} != the compressor state dtype the scope reads ({sd!r}, env "
            f"SGLANG_DSV4_COMPRESS_STATE_DTYPE)")
    if _int(f.get("sgl_dsv4_layer_ratio")) == 4 and "index_k_preshuffle" in cf:
        dis = _truthy(env.get("SGLANG_DSA_HIP_DISABLE_PRESHUFFLE", "0"))
        if not isinstance(cf["index_k_preshuffle"], bool) or cf["index_k_preshuffle"] == dis:
            bad(f"index_k_preshuffle {cf['index_k_preshuffle']!r} vs the scope input preshuffle_disabled {dis} "
                f"(env SGLANG_DSA_HIP_DISABLE_PRESHUFFLE)")
    if isinstance(cf.get("hc_fused"), bool) and "sgl_dsv4_hc_unfused" in f \
            and cf["hc_fused"] == bool(f["sgl_dsv4_hc_unfused"]):
        bad(f"hc_fused {cf['hc_fused']} vs the drafted sgl_dsv4_hc_unfused {f['sgl_dsv4_hc_unfused']}")
    if isinstance(cf.get("decode_deployed"), bool) and "sgl_dsv4_decode_deployed" in f \
            and cf["decode_deployed"] != bool(f["sgl_dsv4_decode_deployed"]):
        bad(f"decode_deployed {cf['decode_deployed']} vs the drafted sgl_dsv4_decode_deployed "
            f"{f['sgl_dsv4_decode_deployed']}")
    ectx = _pos_int(engine_of(f).get("context_length"))
    if ectx is not None and cf.get("max_model_len") is not None and _pos_int(cf["max_model_len"]) != ectx:
        bad(f"max_model_len {cf['max_model_len']!r} (model_config.context_len) != meta.regime.engine context_length "
            f"{ectx} (the harness worker's ServerArgs)")
    henv = cf.get("env") if isinstance(cf.get("env"), dict) else {}
    rv = cf.get("resolved_env") if isinstance(cf.get("resolved_env"), dict) else {}
    for k in sorted(henv):
        hv = rv[k] if rv.get(k) is not None else henv[k]
        if k in env:
            if hv is None or not sgl_dsv4.same_env_value(k, env[k], hv):
                bad(f"env {k}={hv!r} (the capture worker's) != meta.regime.env {k}={env[k]!r}")
        elif hv is not None and k in SCOPE_ENV and k != _USE_AITER:
            bad(f"env {k}={hv!r} (the capture worker's) is not in meta.regime.env: the draft judged the scope on "
                f"its default")
    for k in sorted(rv):
        if k in env and k not in henv and rv[k] is not None and not sgl_dsv4.same_env_value(k, env[k], rv[k]):
            bad(f"resolved_env {k}={rv[k]!r} != meta.regime.env {k}={env[k]!r}")
    if rv.get(_DETERM) is not None and _truthy(rv[_DETERM]) and not f.get("deterministic_inference"):
        bad(f"resolved_env {_DETERM}={rv[_DETERM]!r} but the draft reads deterministic_inference False")
    return out


def scope_deploy(facts: dict, table: str, op: str) -> dict:
    """The scope inputs of a knowledge op of the DSv4 tables, from the facts (only the op's own inputs). A server arg
    neither recorded nor source-resolved (:func:`server_settings`) is None: :func:`scope_report` reports it as a
    missing input (fail closed) instead of resolving the table's in-scope default."""
    f = facts or {}
    env = env_of(f)
    eng = engine_of(f)
    cfg = f.get("cfg") or {}
    rag = env.get("SGLANG_RAGGED_VERIFY_MODE")
    srv = server_settings(f)
    vals = {
        "gfx": str(f.get("gfx") or ""),
        "model_type": str(cfg.get("model_type") or ""),
        "flashmla_backend": env.get("SGLANG_HACK_FLASHMLA_BACKEND", "auto"),
        "unified_kv_fp8_env": _truthy(env.get("SGLANG_DSV4_UNIFIED_KV_FP8", "0")),
        "page_size": srv["page_size"][0],
        "eagle_topk": srv["eagle_topk"][0],
        "ragged_verify": rag not in (None, "", "static"),
        "compress_ratio": _int(f.get("sgl_dsv4_layer_ratio")) or 0,
        "state_dtype": env.get("SGLANG_DSV4_COMPRESS_STATE_DTYPE", "float32"),
        "online_c128": False,
        "fp4_indexer": bool(eng.get("enable_deepseek_v4_fp4_indexer"))
        or "--enable-deepseek-v4-fp4-indexer" in _flags(f),
        "use_aiter": bool(f.get("sglang_use_aiter")),
        "flashinfer_mhc": _truthy(env.get("SGLANG_OPT_USE_FLASHINFER_MHC", "0")),
        "preshuffle_disabled": _truthy(env.get("SGLANG_DSA_HIP_DISABLE_PRESHUFFLE", "0")),
        "hc_pre_from_prev_sublayer": bool(cfg.get("hc_pre_from_prev_sublayer", False)),
    }
    inputs = ((BT.load(table, "sglang").get("ops") or {}).get(op) or {}).get("inputs") or {}
    return {k: v for k, v in vals.items() if k in inputs}


# r2-d2#0: the attention / FFN input RMSNorms reach aiter's HIP module_rmsnorm_quant kernel, whose bf16 stores
# truncate on gfx942 in the deployed aiter: the rmsnorm template (sgl_aiter_rmsnorm, fact bf16_rne, read at aiter
# 285579b6 whose build default is RNE) has no output-rounding op_param, so the template does not model the norm
NORM_TABLE = "sgl_aiter_rmsnorm"
NORM_STAGES = ("attn_norm", "ffn_norm")
NORM_TRUNC_WHY = (
    "aiter 2bb549102 (the DSv4 deployment's aiter) builds module_rmsnorm_quant with "
    "-DOPUS_FP32_to_BF16_DEFAULT=${OPUS_FP32_to_BF16_DEFAULT:-2} (aiter/jit/optCompilerConfig.json:816-830; "
    "csrc/include/opus/opus.hpp:40-41 default 2 = truncate); without the gfx950 / gfx12 hardware conversion "
    "(opus.hpp:1208-1218) rm 2 stores bf16 as z >> 16, so the input_layernorm / post_attention_layernorm outputs "
    "(SGLang 5d9c RMSNorm.forward_aiter -> aiter rmsnorm2d_fwd -> _use_hip_common: bf16, 2-D, hidden <= 8192 -> "
    "module_rmsnorm_quant, aiter/ops/rmsnorm.py:388-435; layernorm.py:115-124, 650-760) are TRUNCATED to bf16, while "
    "sgl_aiter_rmsnorm (fact bf16_rne, read at aiter 285579b6 whose module default is 5 = RNE) and the rmsnorm "
    "template (no output-rounding op_param) round RNE; the build env's OPUS_FP32_to_BF16_DEFAULT is not recorded. "
    "Needs an rmsnorm template output-rounding op_param (REPORT)")


def norm_template_gaps(facts: dict, stages, report) -> list:
    """r2-d2#0 (SGLang DSv4 only): mark the attn_norm / ffn_norm templates resolved on :data:`NORM_TABLE` as not
    resolved (``resolve_ok`` False) with a ``(REPORT)`` resolve note -- a template gap like the score router's tie
    order, not a deployment scope problem -- when the kernel's bf16 store truncates (any arch but the gfx95* / gfx12*
    hardware-conversion targets). Returns ``[{"stage", "backend", "op", "why"}]`` of the marked stages."""
    gfx = str((facts or {}).get("gfx") or "")
    if gfx[:5] == "gfx95" or gfx[:4] == "gfx12":
        return []
    out = []
    path = f"sglang/{NORM_TABLE}"
    for st in stages or []:
        t = st.get("template")
        if st.get("id") not in NORM_STAGES or not isinstance(t, dict) or t.get("backend") != path \
                or t.get("op") != "rmsnorm" or t.get("resolve_ok") is not True:
            continue
        t["resolve_ok"] = False
        notes = report.setdefault("resolve_notes", [])
        note = next((n for n in notes if n.get("stage") == st.get("id") and n.get("backend") == path
                     and n.get("op") == "rmsnorm"), None)
        if note is None:
            note = {"stage": st.get("id"), "backend": path, "op": "rmsnorm", "missing": [], "out_of_scope": [],
                    "unverified": []}
            notes.append(note)
        note["out_of_scope"] = list(note.get("out_of_scope") or []) + [NORM_TRUNC_WHY]
        out.append({"stage": st.get("id"), "backend": path, "op": "rmsnorm", "why": NORM_TRUNC_WHY})
    return out


def commit_scope(facts: dict) -> tuple:
    """r2-d2#3: ``(out_of_scope, notes)`` of the task's SGLang commit against the commit the DSv4 tables were read
    at (their ``source.commit``): a recorded ``meta.framework.src_commit`` that is not that commit
    (``backend_table.same_commit``) is out of scope (the tables describe another source); an unrecorded one is a
    note (the tables are assumed to describe the task's source)."""
    fw = ((facts or {}).get("meta") or {}).get("framework")
    sc = str((fw if isinstance(fw, dict) else {}).get("src_commit") or "")
    commits = []
    for t in DSV4_TABLES:
        c = str(((BT.load(t, "sglang").get("source") or {}).get("commit")) or "")
        if c not in commits:
            commits.append(c)
    read_at = ", ".join(commits)
    if not sc:
        return [], [f"meta.framework.src_commit not recorded: the DSv4 tables (read at sglang {read_at}) are "
                    f"assumed to describe this task's SGLang source (not checked)"]
    bad = [c for c in commits if not BT.same_commit(c, sc)]
    if bad:
        return [f"DSv4 tables read at {read_at}: the task's meta.framework.src_commit {sc} is another SGLang "
                f"source"], []
    return [], []


MOE_OPS = ("router_topk", "moe_experts")
# a router_topk out_of_scope reason that is the router_topk TEMPLATE's own gap (the score layers' aiter lowest-lane
# tie order, sgl_dsv4_mxfp4_moe fact score_ties): a REPORT item, not a deployment scope problem
REPORT_MARK = "(REPORT)"


def scope_ops(facts: dict) -> list:
    """The (table, op) pairs the layer uses: attention + its linears always, the compressor for ratio 4 / 128, the
    indexer for ratio 4, mHC pre / post (knowledge ops), and for a MoE layer on the MXFP4 table its template ops
    router_topk / moe_experts (judged on the stages' resolved templates, :func:`scope_report`)."""
    f = facts or {}
    ratio = _int(f.get("sgl_dsv4_layer_ratio"))
    ops = [(ATTN_TABLE, "sparse_mla_decode"), (ATTN_TABLE, "proj_linear")]
    if ratio in (4, 128):
        ops.append((CI_TABLE, "compress"))
    if ratio == 4:
        ops.append((CI_TABLE, "index_topk"))
    ops += [(MHC_TABLE, "hc_pre"), (MHC_TABLE, "hc_post")]
    if f.get("is_moe") and f.get("moe_backend") == MOE_TABLE:
        ops += [(MOE_TABLE, op) for op in MOE_OPS]
    return ops


def _template_reasons(op, stages, notes):
    """The scope reasons of the MoE template op ``op`` from the drafted stages (their resolved template) and the
    draft's resolve notes; the router's REPORT reason is left out."""
    path = f"sglang/{MOE_TABLE}"
    sts = [s for s in stages or [] if isinstance(s.get("template"), dict)
           and s["template"].get("backend") == path and s["template"].get("op") == op]
    if not sts:
        return [f"no drafted stage resolves {MOE_TABLE}.{op} (template dropped or not requested)"]
    why = []
    for st in sts:
        if st["template"].get("resolve_ok"):
            continue
        got = []
        for n in notes or []:
            if n.get("stage") == st.get("id") and n.get("backend") == path and n.get("op") == op:
                got += [w for w in n.get("out_of_scope") or [] if not (op == "router_topk" and REPORT_MARK in w)]
                got += [f"missing input {m}" for m in n.get("missing") or []]
        rep_only = op == "router_topk" and any(
            REPORT_MARK in w for n in notes or [] if n.get("stage") == st.get("id")
            for w in n.get("out_of_scope") or [])
        if not got and not rep_only:
            got = [f"stage {st.get('id')}: template not resolved"]
        why += [w for w in got if w not in why]
    return why


def scope_report(facts: dict, stages=None, notes=None) -> dict:
    """``{"ops": [{"table", "op", "out_of_scope": [why...]}], "out_of_scope": [every why]}`` of the ops
    (:func:`scope_ops`) for this deployment: the knowledge ops by backend_table.resolve over :func:`scope_deploy` (an
    input that is None there = ``missing input``), the MoE template ops from the drafted ``stages`` and the draft's
    resolve ``notes`` (:func:`_template_reasons`; left out when ``stages`` is None)."""
    rows, flat = [], []
    for table, op in scope_ops(facts):
        if table == MOE_TABLE:
            if stages is None:
                continue          # judged on the drafted stages only (contract_draft.build_stages passes them)
            why = _template_reasons(op, stages, notes)
        else:
            dep = scope_deploy(facts, table, op)
            unknown = [k for k, v in dep.items() if v is None]
            res = BT.resolve(BT.load(table, "sglang"), op, {k: v for k, v in dep.items() if v is not None})
            why = list(res.get("out_of_scope") or []) + [f"missing input {m}" for m in
                                                          list(res.get("missing") or []) + unknown]
        rows.append({"table": table, "op": op, "out_of_scope": why})
        flat += [w for w in why if w not in flat]
    oos, cnotes = commit_scope(facts)
    if oos:
        rows.append({"table": "sgl_dsv4", "op": "src_commit", "out_of_scope": oos})
        flat += [w for w in oos if w not in flat]
    out = {"ops": rows, "out_of_scope": flat}
    if cnotes:
        out["notes"] = cnotes
    return out


def problems(facts: dict) -> list:
    """The draft problems of an SGLang DSv4 layer besides the table scope (:func:`scope_report`): an explicit
    non-dsv4 attention backend on a DSv4 task, an unfused-mHC layer whose capture records no hc_pre / hc_post calls
    or a count other than :data:`HC_CALLS`,
    a MoE layer drafted on the fallback (block-fp8) MoE table, a server arg the facts need but cannot read, and the
    capture worker's facts that disagree with the draft's (:func:`capture_problems`)."""
    f = facts or {}
    out = []
    if f.get("sgl_dsv4_attn_conflict"):
        out.append(f"sgl_dsv4: the task is an SGLang DeepSeek-V4 layer ({f.get('sgl_dsv4_opt_in')}) but the recorded "
                   f"attention backend is {f['sgl_dsv4_attn_conflict']!r}, not {ATTN_ARG!r}: the attention tables / "
                   f"recipe of the dsv4 backend are not selected")
    if f.get("sgl_dsv4_hc_unfused"):
        miss = [n for n in HC_NAMES if n not in (f.get("sgl_dsv4_hc_projected") or [])]
        if miss:
            out.append(f"sgl_dsv4: the capture records no consistent {' / '.join(miss)} calls (capture_summary / "
                       f"payload hc_calls); the unfused mHC stages and the RMSNorms between them cannot be drafted")
        # r2-d2#2: the hc_unfused_*_sgl recipes match only HC_CALLS calls per step (attn + ffn sub-block)
        calls = f.get("boundary_calls") if isinstance(f.get("boundary_calls"), dict) else {}
        odd = {n: calls.get(n) for n in HC_NAMES if n not in miss and calls.get(n) != HC_CALLS}
        if odd:
            out.append(f"sgl_dsv4: the capture records {odd} hc calls per step, not {HC_CALLS} each (attn + ffn "
                       f"sub-block, the hc_unfused_*_sgl recipes' require_boundary_calls); the unfused mHC stages "
                       f"and the RMSNorms between them are not drafted")
    if f.get("is_moe") and f.get("moe_backend") != MOE_TABLE:
        out.append(f"sgl_dsv4: the MoE is drafted on {f.get('moe_backend') or 'no table'!r}, not {MOE_TABLE} "
                   f"({f.get('moe_backend_source')}): that table describes another model's block-fp8 experts at "
                   f"another commit, not this DSv4 deployment")
    for k, v in (f.get("sgl_dsv4_server_args") or {}).items():
        if isinstance(v, dict) and v.get("value") is None and k in ("ep_size", "num_draft_tokens"):
            out.append(f"sgl_dsv4: server arg {k} not readable ({v.get('source')})")
    return out + capture_problems(f)
