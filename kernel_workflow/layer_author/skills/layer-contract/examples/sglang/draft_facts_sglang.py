#!/usr/bin/env python3
"""EXAMPLE (MKSLIM WP-D2b): the SGLang half of the Contract draft's facts, moved verbatim out of the neutral
``tools/contract_draft.py`` (``_sglang_facts`` and its readings; ``CD.<name>`` = the draft's neutral helpers).

Written for and verified on the SGLang builds of MKE2E: 0.5.23.dev20261126+g512127045d (T15, Qwen3-MoE, aiter fp8),
0.0.0+gca4bedfffa (T07, GLM-5.3 DSA dense_topk) and, with ``dsv4_sglang_5d9c956f8e.py``, 0.0.0+g5d9c956f8e (T05,
DeepSeek-V4). What it encodes about SGLang (adapt a copy for another build: ``references/framework_internals.md``):

* backend selection: server args ``decode_attention_backend`` / ``attention_backend`` -> attention table
  (``TABLES['attn']``), fp8 vs bf16 weights -> linear table, ``moe_runner_backend`` auto -> aiter fp8 MoE table, the
  TP all-reduce through the ``sgl_tp_all_reduce`` table (``disable_custom_all_reduce``);
* capture records of ``layer_capture_sglang`` (``facts/sglang_capture.json`` or ``reference_io/rank0.pt``): the
  residual-stream descriptors (``owed == "UnreducedOutput"``), ``self_attn.v_scale_folded``, the token pool K / V
  buffer shapes (page size 1, rows through ``req_to_token``), ``max_kv_splits``;
* RadixAttention's positional ``scaling`` (head_dim ** -0.5), ``TopK(routed_scaling_factor=)``, the MoE gate's
  ``out_dtype``; aiter's bf16 tuned GEMM csv (libtype per decode shape); the eager capture server (no cuda graph,
  no torch.compile); SGLang speculative server args -> Q per request (``mt_cases.speculative_of``).

Entry points (tools/contract_draft.py through tools/fw_examples.py, role ``draft_facts``): :func:`framework_facts`,
:func:`speculative`, :func:`report_stages`, :func:`report_coverage`, :data:`SYMBOLIC_BACKENDS`.
"""
from __future__ import annotations

import os
from copy import deepcopy

import backend_table as BT
import contract_aliases as CA
import fw_examples
import model_source as MS

WRITTEN_FOR = {"sglang": "0.5.23.dev20261126+g512127045d (T15), 0.0.0+gca4bedfffa (T07), 0.0.0+g5d9c956f8e (T05)"}
SD = fw_examples.load("sglang", "dsv4")       # the DeepSeek-V4 example (only applies to an SGLang DSv4 task)
CD = None                                     # tools/contract_draft (bound by every entry point)


def _bind(cd):
    global CD
    CD = cd


_SGL_SPEC_ARGS = ("speculative_algorithm", "speculative_num_draft_tokens", "speculative_num_steps",
                  "speculative_eagle_topk", "speculative_dspark_block_size", "speculative_dflash_block_size")


def _sglang_speculative(flags, engines, env):
    """``num_speculative_tokens`` (Q - 1, None when the args do not fix Q or disagree) of a deployment whose SGLang
    speculative server args (recorded server-arg keys, then the serve flags) enable speculative decoding; None when
    they enable none. Q as SGLang resolves it per algorithm (``mt_cases.speculative_of``: DSpark block size + 1,
    EAGLE / NEXTN chain num_steps + 1, an explicit num-draft-tokens, ...)."""
    import mt_cases as MC
    args = []
    for e in engines:
        for k in _SGL_SPEC_ARGS:
            v = e.get(k)
            if v is not None and not isinstance(v, (dict, list, bool)):
                args += [f"--{k.replace('_', '-')}", str(v)]
    args += [f for f in flags]
    if not any(str(a).startswith("--speculative-algorithm") for a in args):
        return None
    try:
        sp = MC.speculative_of(args, env)
    except MC.CaseError:
        return False
    if sp is None:
        return None
    q = sp.get("num_draft_tokens")
    return int(q) - 1 if isinstance(q, int) and q >= 1 else False


SGLANG_TABLES = {"attn": {"triton": "sgl_triton_decode", "dsv4": SD.ATTN_TABLE}, "linear_fp8": "sgl_fp8_block_linear",
                 "linear": "sgl_unquantized_linear", "norm": "sgl_aiter_rmsnorm", "moe": "sgl_aiter_fp8_moe",
                 "ar": "sgl_tp_all_reduce"}


def _sglang_capture(task, pt=None):
    """What an SGLang capture (layer_capture_sglang) recorded beyond tensors: the residual-stream
    descriptors of the first step, the layer flags and the first step's KV extra. {} when absent."""
    if pt is None:
        fs = CD._facts_json(task, "sglang_capture")  # UT-lite: the json fields of the same reading
        if isinstance(fs, dict):
            return deepcopy(fs)
    if isinstance(pt, dict):    # an in-memory reference (UT-lite prefix: the live reference, no reference_io .pt)
        d = pt
    else:
        p = pt or os.path.join(task, "reference_io", "rank0.pt")
        if not os.path.isfile(p):
            return {}
        try:
            import torch
            d = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
        except Exception:
            return {}
    steps = d.get("steps") or []
    s0 = steps[0] if steps else {}
    ex = {k: v for k, v in (s0.get("extra") or {}).items() if k != "kv_window"}
    return {"stream_in": s0.get("stream_in") or {}, "stream_out": s0.get("stream_out") or {},
            "layer_flags": (d.get("framework") or {}).get("layer_flags") or {}, "extra": ex}


def _gate_out_dtype(msrc):
    """The router logits' dtype from the model source: the ``out_dtype=torch.<dtype>`` of the GEMM in the
    class assigned to the MoE block's ``gate`` (e.g. SGLang MoEGate: torch.mm(..., out_dtype=torch.float32));
    None when the source does not say."""
    import ast as _ast
    f = msrc.get("file")
    if not f:
        return None
    calls = {c["call"] for k, v in (msrc.get("attr_calls") or {}).items() if k.endswith(".gate") for c in v}
    try:
        tree = _ast.parse(open(f).read())
    except (OSError, SyntaxError):
        return None
    for cls in (n for n in tree.body if isinstance(n, _ast.ClassDef) and n.name in calls):
        for node in _ast.walk(cls):
            if isinstance(node, _ast.Call):
                for k in node.keywords:
                    if k.arg == "out_dtype" and isinstance(k.value, _ast.Attribute):
                        return CD._fmt_name(k.value.attr)
    return None


TUNED_KEY = 1000003      # aiter_bf16_tuned_libtypes key: out_features * TUNED_KEY + in_features


def _aiter_bf16_tuned_libtypes(f):
    """For every bf16 2-D weight of the layer, the libtype aiter's merged bf16 tuned GEMM table holds for
    its decode shape on this device (``aiter/configs/bf16_tuned_gemm.csv`` + ``model_configs/*bf16_tuned_gemm*``,
    or ``$AITER_CONFIG_GEMM_BF16``; ``''`` = no row), keyed ``out * TUNED_KEY + in``; None when aiter is not
    importable here (draft outside the SGLang image) or the device is unknown."""
    import csv
    import glob
    import importlib.util
    try:
        spec = importlib.util.find_spec("aiter")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin or not f.get("gfx") or not f.get("cu_count"):
        return None
    cfg_dir = os.path.join(os.path.dirname(spec.origin), "configs")
    env = os.environ.get("AITER_CONFIG_GEMM_BF16")
    files = env.split(os.pathsep) if env else \
        [os.path.join(cfg_dir, "bf16_tuned_gemm.csv")] + sorted(glob.glob(os.path.join(cfg_dir, "model_configs", "*bf16_tuned_gemm*.csv")))
    rows = []
    for fn in files:
        try:
            with open(fn) as fh:
                rows += [r for r in csv.DictReader(fh)
                         if r.get("gfx") == f["gfx"] and str(r.get("cu_num")) == str(f["cu_count"])]
        except OSError:
            continue
    m = int(f.get("width") or 1)
    out = {}
    for name, e in (f.get("weight_index") or {}).items():
        if not name.endswith(".weight") or "bfloat16" not in str(CD._dtype_of(e) or "") or len(CD._shape_of(e) or []) != 2:
            continue
        n_out, k_in = (int(x) for x in CD._shape_of(e))
        hit = [r for r in rows if int(r["N"]) == n_out and int(r["K"]) == k_in and r.get("bias") == "False"
               and r.get("scaleAB") == "False" and r.get("bpreshuffle") == "False"
               and r.get("dtype") == "torch.bfloat16" and r.get("outdtype") == "torch.bfloat16" and int(r["M"]) >= m]
        hit.sort(key=lambda r: int(r["M"]))
        out[n_out * TUNED_KEY + k_in] = hit[0]["libtype"] if hit else ""
    return out


def _sglang_facts(facts, task, meta, cfg, reference_pt=None):
    """The SGLang half of :func:`collect_facts`: SGLang's backend tables (knowledge/backends/sglang)
    for the deployed server args, the residual-stream protocol, the KV geometry of SGLang's token pool
    and the folded value scale, from the capture (``layer_capture_sglang``)."""
    f = dict(facts)
    regime = meta.get("regime") or {}
    engine = regime.get("engine") or {}
    cap = _sglang_capture(task, reference_pt)
    ex = cap.get("extra") or {}
    flags = cap.get("layer_flags") or {}
    if f.get("has_sparse_mla_indexer") and ex.get("attn_backend") and CD._t0fix_contract_on():
        # Per-layer observation, distinct from the server-wide backend selection.
        f["captured_attn_backend"] = ex["attn_backend"]

    def path(t):
        return f"sglang/{t}" if t and CA.table_exists("sglang", t, CD.TABLES_ROOT) else ""

    attn_raw = (regime.get("decode_attention_backend") or engine.get("decode_attention_backend")
                or regime.get("attention_backend") or engine.get("attention_backend") or "")
    attn_t = SGLANG_TABLES["attn"].get(attn_raw)
    for key, dt in (("qkv", "qkv_dtype"), ("o_proj", "o_proj_dtype"), ("mlp_linear", "mlp_weight_dtype")):
        t = SGLANG_TABLES["linear_fp8"] if "fp8" in str(f.get(dt) or "") else SGLANG_TABLES["linear"]
        f[f"{key}_backend"], f[f"{key}_backend_path"] = t, path(t)
    if f.get("shared_weight_dtype"):
        t = SGLANG_TABLES["linear_fp8"] if "fp8" in str(f["shared_weight_dtype"]) else SGLANG_TABLES["linear"]
        f["shared_linear_backend"], f["shared_linear_backend_path"] = t, path(t)
    moe_t = SGLANG_TABLES["moe"] if f.get("is_moe") else None
    f.update(attn_backend=attn_t or attn_raw, attn_backend_path=path(attn_t), attn_raw=attn_raw,
             moe_backend=moe_t or "", moe_backend_path=path(moe_t), moe_raw=engine.get("moe_runner_backend") or "auto",
             moe_backend_source="framework sglang: MoeRunnerBackend auto (aiter) over fp8 block experts" if moe_t else None,
             norm_backend=SGLANG_TABLES["norm"], norm_backend_path=path(SGLANG_TABLES["norm"]),
             backend_unresolved=[k for k, v in (("attn", attn_raw and not attn_t),) if v])
    # the TP all-reduce: SGLang's table for the deployment (aiter custom all-reduce on gfx94x)
    ar_round, ar_be, src = f.get("ar_round"), f.get("ar_backend"), "default_rne_unknown_backend"
    try:
        dep = {"gfx": f.get("gfx"), "world_size": int(f.get("tp") or 1), "numel": max(int(f.get("hidden") or 1), 1),
               "dtype": "bf16", "disable_custom_all_reduce": bool(engine.get("disable_custom_all_reduce"))}
        ar = BT.resolve(BT.load(SGLANG_TABLES["ar"], "sglang"), "all_reduce", dep)
        if ar.get("ok"):
            ar_round = ar["op_params"].get("ar_round") or ar_round
            ar_be = ar["op_params"].get("backend") or ar_be
            src = "backend_table sglang/" + SGLANG_TABLES["ar"]
    except Exception as e:
        src = f"table_error:{e}"
    f.update(ar_round=ar_round, ar_backend=ar_be or "", ar_round_source=src, ar_backend_table=SGLANG_TABLES["ar"])
    # golden: the capture server ran eager (--disable-cuda-graph), no torch.compile
    f["golden"] = {"inductor": False, "cudagraph": False, "full_decode_cudagraph": False, "capture_sizes": [],
                   "custom_ops": None, "fuse_norm_quant": False, "source": "sglang capture: --disable-cuda-graph",
                   **{key: False for key in CD.GOLDEN_PASS_KEYS}}
    env = regime.get("env") or {}
    ua = env.get("SGLANG_USE_AITER", os.environ.get("SGLANG_USE_AITER"))
    f["sglang_use_aiter"] = str(ua).strip().lower() in ("1", "true") if ua is not None else None
    f["sglang_use_aiter_source"] = ("regime.env" if "SGLANG_USE_AITER" in env else
                                    "the drafting process's env (the SGLang image's)" if ua is not None else None)
    if f.get("softmax_scale") is None and f.get("hd"):
        # RadixAttention(num_heads, head_dim, scaling, ...) takes the scale positionally, which
        # model_source.attention_scale does not read; SGLang models pass head_dim ** -0.5 there
        f["softmax_scale"] = float(f["hd"]) ** -0.5
        f["softmax_scale_source"] = "head_dim ** -0.5 (RadixAttention's positional scaling; not parsed from the model source)"
    owed = lambda d: (d or {}).get("owed") == "UnreducedOutput"  # noqa: E731
    f["layer_input_owed"] = owed(cap.get("stream_in"))
    f["ffn_output_owed"] = owed(cap.get("stream_out"))
    folded = flags.get("self_attn.v_scale_folded")
    f["v_scale_folded"] = bool(folded)
    if folded:
        f["v_multiplier"] = 1.0
    # SGLang's token pool: K [rows, H, qk] and V [rows, H, v] in their own buffers, page size 1, rows
    # addressed through req_to_token (its row stride is the block table's)
    kshape, vshape = ex.get("k_buffer_shape"), ex.get("v_buffer_shape")
    if kshape and vshape:
        f["kv_cache_shape"] = [int(x) for x in kshape]
        f["kv_cache_stride"] = CD._contiguous_strides(kshape)
        f["v_cache_shape"] = [int(x) for x in vshape]
        f["v_cache_stride"] = CD._contiguous_strides(vshape)
        f["kv_cache_stride_source"] = "captured SGLang token pool K / V buffer shapes, contiguous"
    f["kv_block_size"] = int(ex.get("page_size") or 1)
    f["block_table_stride"] = ex.get("req_to_token_stride")
    f["max_kv_splits"] = ex.get("max_kv_splits")
    f["cu_count"] = f.get("cu_count") or f.get("device_cu_count") or CD._device_cu_count(task, meta)
    if SD.is_sgl_dsv4(f):
        # SGLang DSv4 only: the capture worker's facts/sgl_dsv4.json fills the CU count / SGLANG_USE_AITER the meta
        # does not record; a disagreement is a draft problem (contract_sgl_dsv4.capture_fill / capture_problems)
        f.update(SD.capture_fill(f, *SD.read_capture_fact(task)))
    # the MoE block's routing as SGLang builds it: TopK(...) keywords and the gate's logits dtype
    msrc = f.get("model_src") or {}
    rsf = MS.kw(msrc, ("TopK",), "routed_scaling_factor")
    if isinstance(rsf, (int, float)):
        f["moe_routed_scaling_factor"] = float(rsf)
    f["router_logits_dtype"] = f.get("router_logits_dtype") or _gate_out_dtype(msrc)
    f["aiter_bf16_tuned_libtypes"] = _aiter_bf16_tuned_libtypes(f)
    if SD.is_sgl_dsv4(f):
        # D2/D4: an SGLang DeepSeek-V4 layer (attention backend dsv4) only -- its own tables, MoE table, router logits
        # dtype, mHC boundary projection (RECONCILE_D R3); every other task gets no key from here
        f.update(SD.dsv4_facts(f, cfg, _hc_calls_capture(task, reference_pt)))
    return f


def _hc_calls_capture(task, reference_pt=None):
    """D4 (SGLang DSv4 only): the capture's hc_pre / hc_post calls (``{"names", "calls_per_step", ...}``): the
    ``hc_calls`` key of ``facts/capture_summary.json`` (written by facts.py for a DSv4 task), else read from the
    reference payload (``reference_io/rank0.pt``, or an in-memory reference) with
    :func:`contract_sgl_dsv4.hc_summary_of_payload`; None when neither records any."""
    if isinstance(reference_pt, dict):
        return SD.hc_summary_of_payload(reference_pt)
    hc = CD._capture_summary(task, reference_pt).get("hc_calls")
    if isinstance(hc, dict):
        return hc
    p = reference_pt or os.path.join(task, "reference_io", "rank0.pt")
    if not os.path.isfile(p):
        return None
    try:
        import torch
        d = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
    except Exception:
        return None
    return SD.hc_summary_of_payload(d)


def _report_sglang_dsa_gap(facts, stages, report):
    """A note (``coverage_gap``, never a problem) when the drafted stages of a captured SGLang DSA indexed MLA layer
    cover its MLP only. check-refs / finish judge LAYER against the whole captured layer for every layer_kind and
    take an MLP-only stage cut (the GLM-5.3 dense_topk and moe_shared tier-0 Contracts passed so)."""
    if (facts.get("framework") != "sglang" or facts.get("sgl_dsv4") or not stages
            or not facts.get("has_sparse_mla_indexer")
            or report["recipes"] not in (["dense_mlp"], ["moe_routed"])):
        return
    calls = facts.get("boundary_calls") or {}
    if any((CA.boundary_call_count(role, calls) or 0) <= 0 for role in ("self_attn", "mlp")):
        return  # registered hooks, model config or a server flag alone don't establish a whole-layer call
    backend = facts.get("captured_attn_backend")
    if backend and backend != "DeepseekSparseAttnBackend":
        return

    # has_sparse_mla_indexer uses prefix hits (even a scale alone can match). Require
    # concrete Q/K indexer and MLA weights under the same attention module.
    names = set(facts.get("all_names") or [])
    weights = {}
    required = ("index_q_proj", "index_k_proj", "kv_b_proj")
    for role in required + ("fused_qkv_a_proj", "q_a_layernorm", "kv_a_layernorm", "q_b_proj",
                            "index_k_norm", "indexer.weights_proj", "o_proj"):
        key = "self_attn." + role
        hits = [p + ".weight" for p in CA.WEIGHT_ALIASES.get(key, (key,))
                if p.startswith("self_attn.") and p + ".weight" in names]
        if len(hits) == 1:
            weights[key] = hits[0]
        elif role in required:
            return

    omitted = ["self_attn", "self_attn.indexer", *weights]
    if (CA.boundary_call_count("input_layernorm", calls) or 0) > 0:
        omitted.insert(0, "input_layernorm")
    message = ("Coverage note: the drafted stages cover the MLP only; no recipe drafts the captured SGLang DSA "
               "indexed MLA attention (self_attn and its indexer). LAYER is judged against the whole captured layer.")
    report["coverage_gap"] = {
        "kind": "sglang_indexed_mla", "complete": False, "omitted_roles": omitted,
        "drafted_stages": [s["id"] for s in stages],
        "evidence": {"boundary_calls": calls, "weights": weights, "captured_attn_backend": backend,
                     "norms_folded": facts.get("norms_folded") or [], "phases": facts.get("phases")},
        "message": message,
    }


# --- entry points ------------------------------------------------------------------------------------------------

TABLES = SGLANG_TABLES
# UT-lite (contract_draft.lite_facts_problems): the capture facts json an SGLang task must carry -> the problem
LITE_FACTS = {"sglang_capture": "UT-lite SGLang task without facts/sglang_capture.json"}
_SGL_LINEAR = ("sgl_fp8_block_linear", "sgl_unquantized_linear")
# the recipes' symbolic backends -> the SGLang tables framework_facts can resolve them to (knowledge/backends/sglang)
SYMBOLIC_BACKENDS = {"$qkv_backend_path": _SGL_LINEAR, "$o_proj_backend_path": _SGL_LINEAR,
                     "$mlp_linear_backend_path": _SGL_LINEAR, "$shared_linear_backend_path": _SGL_LINEAR,
                     "$moe_backend_path": ("sgl_aiter_fp8_moe", SD.MOE_TABLE), "$attn_backend_path": ("sgl_triton_decode",),
                     "$norm_backend_path": ("sgl_aiter_rmsnorm",)}


def framework_facts(cd, facts, task, meta, cfg, reference_pt=None):
    """``collect_facts``' SGLang half (:func:`_sglang_facts`)."""
    _bind(cd)
    return _sglang_facts(facts, task, meta, cfg, reference_pt)


def speculative(flags, engines, env):
    """:func:`_sglang_speculative` (SGLang speculative server args -> num_speculative_tokens)."""
    return _sglang_speculative(flags, engines, env)


def report_stages(cd, facts, stages, report):
    """After the recipes: the DSv4 scope report / template gaps / problems (an SGLang DSv4 task only)."""
    _bind(cd)
    if facts.get("sgl_dsv4"):
        # D2/D4 (SGLang DSv4 only): the scope of the template-less knowledge tables the layer's stages cite
        # (+ the MXFP4 MoE template ops, judged on the drafted stages) and the DSv4 draft problems
        gaps = SD.norm_template_gaps(facts, stages, report)
        rep = SD.scope_report(facts, stages, report.get("resolve_notes"))
        probs = SD.problems(facts)
        report["sgl_dsv4"] = {"tables": list(SD.DSV4_TABLES), **rep, "problems": probs}
        if gaps:
            # template gaps (REPORT items, not scope problems): the template does not model the native bf16 rounding
            report["sgl_dsv4"]["template_gaps"] = gaps
        report["problems"] += [f"sgl_dsv4 {e['table']}.{e['op']}: {w}" for e in rep["ops"] for w in e["out_of_scope"]]
        report["problems"] += probs


def report_coverage(cd, facts, stages, report):
    """The SGLang DSA coverage note (:func:`_report_sglang_dsa_gap`)."""
    _bind(cd)
    _report_sglang_dsa_gap(facts, stages, report)
