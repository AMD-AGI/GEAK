#!/usr/bin/env python3
"""Mechanical Contract draft from Freeze facts + ``knowledge/contract_recipes/``.

    contract_draft.py --task LAYER [--out CONTRACT_DIR] [--check-refs] [--framework vllm]

Reads the frozen layer task (meta, weights, captured boundaries, backend log, model config),
selects every matching recipe, fills shapes / template deploy / all-reduce rounding from the
deployment, and writes:

  stages.json          stage graph with template requests where an op template fits
  ref_stages.py        float64 draft calling ``ref_stage_lib`` (agent starts here)
  native_sources.json  files/symbols from ``knowledge/backends/`` for each stage
  draft_report.json    which recipes matched, resolve warnings, what still needs a human/agent

Does not skip check-refs / calibrate: with ``--check-refs`` it runs them and records the errors so
the architect edits the draft against a concrete report. No recipe match → empty stages and a
problem saying to author from scratch.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import tempfile
import textwrap
from copy import deepcopy
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
RECIPES = os.path.join(os.path.dirname(HERE), "knowledge", "contract_recipes")

import backend_table as BT  # noqa: E402
import contract_aliases as CA  # noqa: E402
import model_source as MS  # noqa: E402
import frameworks as FW  # noqa: E402
import contract_identify as CI  # noqa: E402
import ref_stage_lib as L  # noqa: E402

DEPLOY_MAP = os.path.join(RECIPES, "deploy_map.json")

TABLES_ROOT = os.path.join(os.path.dirname(HERE), "knowledge", "backends")
OP_TEMPLATES = os.path.join(os.path.dirname(HERE), "knowledge", "op_templates")


# O2: the untouched ref_stages.py of the draft (contract_stage.py finish records the architect's diff against it)
DRAFT_REF = "draft_ref_stages.py"


def _json(path, default=None):
    if not os.path.isfile(path):
        return default
    with open(path) as fh:
        return json.load(fh)


def _write(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        if isinstance(obj, str):
            fh.write(obj)
        else:
            json.dump(obj, fh, indent=2)
            fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def list_recipes():
    out = []
    for name in sorted(os.listdir(RECIPES)):
        if name.endswith(".json") and name != os.path.basename(DEPLOY_MAP):
            out.append(_json(os.path.join(RECIPES, name)))
    return out


def _fmt_name(dtype: str) -> str:
    d = (dtype or "").lower()
    if "float8_e4m3fnuz" in d or d == "fp8_e4m3fnuz":
        return "fp8_e4m3fnuz"
    if "float8" in d:
        return "fp8_e4m3fn"
    if "bfloat16" in d or d == "bf16":
        return "bf16"
    if "float16" in d or d == "fp16":
        return "fp16"
    if "float32" in d or d == "fp32":
        return "fp32"
    return d or "bf16"


def _shape_of(entry):
    if isinstance(entry, list) and entry and isinstance(entry[0], list):
        return entry[0]
    if isinstance(entry, dict):
        return entry.get("shape")
    return None


def _dtype_of(entry):
    if isinstance(entry, list) and len(entry) >= 2:
        return entry[1]
    if isinstance(entry, dict):
        return entry.get("dtype")
    return None


def _stride_of(entry):
    """The third element of a ``[shape, dtype, stride]`` index entry (``layer_capture`` since v2), else None."""
    if isinstance(entry, list) and len(entry) >= 3 and isinstance(entry[2], list):
        return [int(x) for x in entry[2]]
    if isinstance(entry, dict) and isinstance(entry.get("stride"), list):
        return [int(x) for x in entry["stride"]]
    return None


_PT_CACHE: dict = {}


def _pt_strides(pt_path):
    """``{name: stride}`` of every tensor in a ``dump_layer_weights`` payload, read memory-mapped
    (read-only; the file is never modified). ``None`` when the file is missing or unreadable."""
    if not pt_path or not os.path.isfile(pt_path):
        return None
    if pt_path in _PT_CACHE:
        return _PT_CACHE[pt_path]
    try:
        import torch
        payload = torch.load(pt_path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:  # an old pickle format, no torch, a truncated file: no stride facts
        _PT_CACHE[pt_path] = None
        return None
    out = {}
    for kind in ("params", "buffers", "attrs", "deep"):
        for n, v in (payload.get(kind) or {}).items():
            if hasattr(v, "stride"):
                out[n] = [int(x) for x in v.stride()]
    _PT_CACHE[pt_path] = out
    return out


def _facts_json(task, name):
    """UT-lite: ``<task>/facts/<name>.json`` (``facts.py``: what the capture recorded beyond tensors, kept as
    json so a task without ``reference_io/*.pt`` / ``layer_weights/*.pt`` drafts the same), or None."""
    if not task:
        return None
    p = os.path.join(task, "facts", f"{name}.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _facts_for_pt(pt_path, name):
    """The facts json next to a task's default ``<task>/<sub>/rank0.pt`` (None for any other path)."""
    if not pt_path:
        return None
    sub = os.path.dirname(os.path.abspath(pt_path))
    if os.path.basename(pt_path) != "rank0.pt" or os.path.basename(sub) not in ("layer_weights", "reference_io"):
        return None
    return _facts_json(os.path.dirname(sub), name)


def weight_strides(windex, pt_path):
    """``(strides, sources)`` for every tensor of the Freeze weight index: the stride from the index
    (``[shape, dtype, stride]``), else from the ``rank0.pt`` payload (UT-lite: its strides as kept in
    ``facts/weight_strides.json``, read first), else missing. ``sources[name]`` is ``"index"`` / ``"pt"`` /
    ``"missing"``. No stride is ever assumed contiguous."""
    entries = {}
    for kind in ("params", "buffers", "attrs", "deep"):
        entries.update(windex.get(kind) or {})
    strides, sources = {}, {}
    need_pt = []
    for n, e in entries.items():
        s = _stride_of(e)
        if s is not None:
            strides[n], sources[n] = s, "index"
        else:
            need_pt.append(n)
    if need_pt:
        # the dumped payload's strides: facts/weight_strides.json (facts.py migrate, the same values) first
        fs = _facts_for_pt(pt_path, "weight_strides")
        pt = (fs if isinstance(fs, dict) else _pt_strides(pt_path)) or {}
        for n in need_pt:
            if n in pt:
                strides[n], sources[n] = pt[n], "pt"
            else:
                sources[n] = "missing"
    return strides, sources


def weight_stride(facts, name):
    """``(stride, source)`` of tensor ``name`` (a weight-index key or an alias the index resolves):
    index -> pt -> missing. ``stride`` is None when missing."""
    strides = facts.get("weight_strides") or {}
    sources = facts.get("stride_source") or {}
    if name not in strides and name not in sources:
        hit = CA.resolve_weight(name[:-7] if name.endswith(".weight") else name,
                                list(strides) + list(sources))
        if hit and name.endswith(".weight") and not hit.endswith(".weight") and hit + ".weight" in sources:
            hit = hit + ".weight"
        name = hit or name
    return strides.get(name), sources.get(name, "missing")


def _server_log_text(task):
    """The capture server's log (``<eval>/capture/<task>/server.log``, else ``<task>/server.log``), or ''."""
    eval_dir = os.path.dirname(os.path.dirname(os.path.abspath(task)))
    for cand in (os.path.join(eval_dir, "capture", os.path.basename(os.path.abspath(task)), "server.log"),
                 os.path.join(task, "server.log")):
        if os.path.isfile(cand):
            with open(cand, errors="ignore") as fh:
                return fh.read()
    return ""


def _golden(regime, log_text):
    """Compilation state of the process that produced the golden capture.

    From the capture server's ``compilation_config={...}`` log line (the last one: the engine
    core's); without a log, an ``enforce_eager`` capture engine means no compile and no graphs.
    Unknown fields stay None."""
    g = {"inductor": None, "cudagraph": None, "full_decode_cudagraph": None, "capture_sizes": None,
         "custom_ops": None, "source": None}
    lines = [ln for ln in log_text.splitlines() if "compilation_config=" in ln]
    if lines:
        ln = lines[-1]
        mode = re.search(r"'mode':\s*<CompilationMode\.(\w+)", ln)
        backend = re.search(r"'backend':\s*'(\w*)'", ln)
        cg = re.search(r"'cudagraph_mode':\s*<CUDAGraphMode\.(\w+)", ln)
        sizes = re.search(r"'cudagraph_capture_sizes':\s*\[([^\]]*)\]", ln)
        ops = re.search(r"'custom_ops':\s*\[([^\]]*)\]", ln)
        if mode:
            g["inductor"] = mode.group(1) != "NONE" and bool(backend) and backend.group(1) == "inductor"
        if cg:
            g["cudagraph"] = cg.group(1) != "NONE"
            g["full_decode_cudagraph"] = cg.group(1) in ("FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
        if sizes:
            g["capture_sizes"] = [int(x) for x in re.findall(r"\d+", sizes.group(1))]
        if ops:
            g["custom_ops"] = re.findall(r"'([^']*)'", ops.group(1))
        # pass_config.fuse_norm_quant as logged; without Inductor no compile pass runs (False)
        fnq = re.search(r"'fuse_norm_quant':\s*(True|False)", ln)
        g["fuse_norm_quant"] = (fnq.group(1) == "True") if fnq else (False if g["inductor"] is False else None)
        # V6 (additive): the rope / qk-norm fusion passes of pass_config, the same way (logged value;
        # without Inductor no compile pass runs, so False)
        for key, field in _GOLDEN_ROPE_PASSES:
            m = re.search(rf"'{field}':\s*(True|False)", ln)
            g[key] = (m.group(1) == "True") if m else (False if g["inductor"] is False else None)
        g["source"] = "server.log compilation_config"
        return g
    engine = (regime or {}).get("engine") or {}
    if engine.get("enforce_eager") is True:
        g.update(inductor=False, cudagraph=False, full_decode_cudagraph=False, capture_sizes=[],
                 fuse_norm_quant=False, source="regime.engine.enforce_eager",
                 **{key: False for key, _ in _GOLDEN_ROPE_PASSES})
    return g


# golden key -> compilation_config.pass_config field (vllm/config/compilation.py PassConfig)
_GOLDEN_ROPE_PASSES = (("qk_norm_rope_fusion", "enable_qk_norm_rope_fusion"),
                       ("fuse_qk_norm_rope_kvcache", "fuse_qk_norm_rope_kvcache"),
                       ("fuse_rope_kvcache", "fuse_rope_kvcache"))


def _capture_summary(task, pt=None):
    """What the capture recorded beyond tensors (``reference_io/rank0.pt``, read memory-mapped): the
    process's IR op priorities and the first step's KV geometry (``kv_window_extra``). {} when absent."""
    if pt is None:
        # UT-lite: the same summary kept as json (facts.py migrate / capture --facts-only), the .pt only as the
        # fallback of a task that has none
        fs = _facts_json(task, "capture_summary")
        if isinstance(fs, dict):
            return deepcopy(fs)
    p = pt or os.path.join(task, "reference_io", "rank0.pt")
    if not os.path.isfile(p):
        return {}
    key = (os.path.abspath(p), os.path.getmtime(p), os.path.getsize(p))
    if key not in _CAP_CACHE:
        _CAP_CACHE.clear()
        _CAP_CACHE[key] = _capture_summary_read(p)
    return deepcopy(_CAP_CACHE[key])


_CAP_CACHE: dict = {}


def _capture_summary_read(p):
    if isinstance(p, dict):     # an in-memory reference (UT-lite prefix: the live reference, no reference_io .pt)
        d = p
    else:
        try:
            import torch
            d = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
        except Exception:
            return {}
    if not isinstance(d, dict):
        return {}
    out = {"ir_op_priority": (d.get("framework") or {}).get("ir_op_priority")}
    steps = d.get("steps") or []
    if steps:
        ents = _kv_entries((steps[0] or {}).get("extra"))       # one pass, two projections
        # T6c (additive): every KV cache the first step recorded, through layer_capture's normaliser
        # (several caches: extra["kv_caches"]; one cache: the legacy flat record as one entry)
        out["kv_caches"] = _kv_project(ents, KV_CACHE_KEYS)
        # I4 (additive): each cache's captured tensor shape and block-table row stride (the several-cache
        # record has no top-level kv_cache_shape / block_table)
        out["kv_geometry"] = _kv_project(ents, KV_GEOMETRY_KEYS)
        # O2 (additive): the first step's call arguments -- every captured boundary call and the layer call --
        # as descriptions (tensor: {shape, dtype}; scalars as recorded): the deployed call's constants
        # (eps, multipliers, iteration counts) and the port <-> argument layout a runnable draft is built on
        out["boundary_args"] = _call_args_summary(steps[0])
    for s in steps:
        ex = s.get("extra") or {}
        if not ex.get("kv_cache_shape"):
            continue
        bt = ex.get("block_table")
        out.update(kv_cache_shape=[int(x) for x in ex["kv_cache_shape"]],
                   kv_block_dim=int(ex.get("kv_block_dim", 0)),
                   block_size=int(ex["block_size"]) if ex.get("block_size") else None,
                   block_table_stride=int(bt.stride(0)) if hasattr(bt, "stride") and bt.dim() == 2 else None)
        break
    return out


def _arg_desc(x):
    """A captured call argument as JSON: {shape, dtype} for a tensor, the value of a scalar / None / str,
    a list for a list / tuple, a dict for a dict, else the type name."""
    try:
        import torch
        if torch.is_tensor(x):
            return {"shape": [int(d) for d in x.shape], "dtype": str(x.dtype).replace("torch.", "")}
    except Exception:  # noqa: BLE001
        pass
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, (list, tuple)):
        return [_arg_desc(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _arg_desc(v) for k, v in x.items()}
    return type(x).__name__


def _call_args_summary(step):
    """{"layer": {args, kwargs, out}, "boundaries": {name: [{args, kwargs, out} per call]}} of one captured
    step, described by :func:`_arg_desc`."""
    def one(c):
        c = c if isinstance(c, dict) else {}
        return {"args": [_arg_desc(a) for a in c.get("args") or []],
                "kwargs": {str(k): _arg_desc(v) for k, v in (c.get("kwargs") or {}).items()},
                "out": _arg_desc(c.get("out"))}
    step = step if isinstance(step, dict) else {}
    return {"layer": one(step),
            "boundaries": {str(n): [one(c) for c in calls or []]
                           for n, calls in (step.get("boundaries") or {}).items() if isinstance(calls, list)}}


# The two projections of a captured cache record. Their key ORDER is part of the output: ``kv_caches`` is written
# verbatim (repr) into ref_stages.py's KV_CACHES and the goldens.
KV_CACHE_KEYS = ("key", "path", "block_size", "tokens_per_entry", "window", "dtype", "record_fmt", "page_shape")
KV_GEOMETRY_KEYS = ("key", "path", "kv_cache_shape", "kv_block_dim", "block_size", "block_table_stride", "dtype")


def _kv_entries(extra):
    """Every KV cache a captured step recorded (``layer_capture.kv_entries``: the several-cache and the legacy
    format), one full record each -- the union of the ``kv_caches`` and ``kv_geometry`` fields, read once with one
    rule per field. dtype: the cache tensor's, else the spec's (a cache without an allocated tensor). None when the
    capture module is not importable here (no cache facts)."""
    try:
        import layer_capture as LC
    except Exception:
        return None
    out = []
    for e in LC.kv_entries(extra):
        if not isinstance(e, dict):
            continue
        spec = e.get("spec") if isinstance(e.get("spec"), dict) else {}
        shape = e.get("kv_cache_shape")
        bt = e.get("block_table")
        out.append({
            "key": e.get("key"), "path": e.get("path"),
            "block_size": int(e["block_size"]) if e.get("block_size") else None,
            "tokens_per_entry": int(e["tokens_per_entry"]) if e.get("tokens_per_entry") else None,
            "window": e.get("window"),
            "dtype": str(e.get("kv_cache_dtype") or spec.get("dtype") or "").replace("torch.", "") or None,
            # the record format the backend names (e.g. a packed latent record), when the spec says
            "record_fmt": spec.get("cache_dtype_str"),
            "page_shape": [int(x) for x in shape[1:]] if isinstance(shape, (list, tuple)) and len(shape) > 1 else None,
            "kv_cache_shape": [int(x) for x in shape] if isinstance(shape, (list, tuple)) else None,
            "kv_block_dim": int(e.get("kv_block_dim", 0) or 0),
            "block_table_stride": int(bt.stride(0)) if hasattr(bt, "stride") and bt.dim() == 2 else None,
        })
    return out


def _kv_project(entries, keys):
    """``entries`` (``_kv_entries``) cut to ``keys``, in that order; None stays None."""
    return None if entries is None else [{k: r[k] for k in keys} for r in entries]


def _kv_cache_summary(extra):
    """``[{key, path, block_size, tokens_per_entry, window, dtype, record_fmt, page_shape}]`` of the caches a
    captured step recorded (``layer_capture.kv_entries``: both the several-cache and the legacy format)."""
    return _kv_project(_kv_entries(extra), KV_CACHE_KEYS)


def _kv_geometry(extra):
    """I4: ``[{key, path, kv_cache_shape, kv_block_dim, block_size, block_table_stride, dtype}]`` of the caches a
    captured step recorded (``layer_capture.kv_entries``); None when the capture module is not importable."""
    return _kv_project(_kv_entries(extra), KV_GEOMETRY_KEYS)


def _kv_uniform(entries, field):
    """The value of ``field`` every cache record shares (all present and equal), else None."""
    vals = [e.get(field) for e in entries or [] if isinstance(e, dict)]
    return vals[0] if vals and vals[0] is not None and all(v == vals[0] for v in vals) else None


def _cache_rel(key, layer_index):
    """A registry key relative to its decoder layer (``model.layers.3.attn.swa_cache`` -> ``attn.swa_cache``)."""
    key = str(key or "")
    m = re.search(rf"(?:^|\.){int(layer_index)}\.(.+)$", key) if layer_index is not None else None
    return m.group(1) if m else key


def kv_cache_list(caches, layer_index):
    """One line naming every cache a layer's call writes, for a ``kv_write_skip`` reason: relative key,
    record format, entry unit. '(no cache recorded)' when the capture recorded none."""
    parts = []
    for c in caches or []:
        fmt = c.get("record_fmt") or c.get("dtype") or "?"
        tpe = c.get("tokens_per_entry") or 1
        unit = (f"one entry per {tpe} tokens, written when a group completes" if tpe > 1 else "one row per token")
        win = f", window {c['window']}" if c.get("window") else ""
        parts.append(f"{_cache_rel(c.get('key'), layer_index)} ({fmt}, page {c.get('page_shape')}, {unit}{win})")
    return "; ".join(parts) if parts else "(no cache recorded)"


def _reference_summary(task):
    """``reference_io/rank0.json`` (``layer_capture.summarize``), or {}."""
    return _json(os.path.join(task, "reference_io", "rank0.json"), {}) or {}


def boundary_calls_of(summary):
    """``{captured boundary: calls in the first step}`` from the capture summary, else None."""
    b = ((summary or {}).get("first_step") or {}).get("boundaries")
    if not isinstance(b, dict):
        return None
    return {str(n): len(c) for n, c in b.items() if isinstance(c, list)}


def _contiguous_strides(shape):
    out, acc = [], 1
    for s in reversed(shape):
        out.append(acc)
        acc *= int(s)
    return list(reversed(out))


def _device_cu_count(task, meta):
    """The serving device's CU count: ``meta.cu_count``, else the eval dir's ``plan_draft.json``
    ``device.physical_cu_count`` (the task lives at ``<eval_dir>/layers/<task>``); None when neither
    records a positive count."""
    for v in (meta.get("cu_count"),
              ((_json(os.path.join(task, "..", "..", "plan_draft.json"), {}) or {}).get("device") or {})
              .get("physical_cu_count")):
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


def _deploy_facts(task, meta, regime, cfg, msrc, log_text, router, rotary_dim, reference_pt=None):
    """Facts the backend tables' inputs read (``deploy_map.json``) that the shapes above do not cover.
    Each is None when Freeze did not record it."""
    env = regime.get("env") if isinstance(regime.get("env"), dict) else {}
    engine = regime.get("engine") if isinstance(regime.get("engine"), dict) else {}
    flags = [str(x) for x in regime.get("serve_flags") or []]
    widths = [int(w) for w in meta.get("widths") or []]
    dtype = None
    if "--dtype" in flags and flags.index("--dtype") + 1 < len(flags):
        dtype = flags[flags.index("--dtype") + 1]
    if not dtype or dtype == "auto":
        dtype = cfg.get("torch_dtype") or cfg.get("dtype")
    groups = re.search(r"kv cache group sizes \(([^)]*)\)", log_text)
    gsizes = sorted({int(x) for x in re.findall(r"\d+", groups.group(1))}) if groups else []
    layout = re.search(r"Using (\w+) KV cache layout", log_text)
    moe_calls = ("FusedMoE", "FusedMoEFactory", "SharedFusedMoE")

    def first(*vals):
        return next((v for v in vals if v is not None and not isinstance(v, dict)), None)

    rope_cfg = cfg.get("rope_scaling") or None
    rope_type = (rope_cfg or {}).get("rope_type", (rope_cfg or {}).get("type")) if rope_cfg else None
    cap = _capture_summary(task, reference_pt)
    kv_shape = cap.get("kv_cache_shape")
    # The capture records the cache's shape, not its strides: the stage harness (cases_vllm.decode_kv)
    # rebuilds the step's pages into a contiguous cache of that page shape, so these are the strides
    # the stage sees. The deployed cache may pad its pages (the attention tables' page_padding fact).
    kv_stride = _contiguous_strides(kv_shape) if kv_shape and cap.get("kv_block_dim") == 0 else None
    # Several KV caches (their record has no top-level kv_cache_shape / block_size / block_table: the flat fields
    # above are None): a layer-wide fact is filled only when EVERY cache records the same value (block size,
    # block-table row stride); the shape / strides differ per cache by nature and stay None (the per-cache facts
    # are indexer_* / sparse_attn_*). One cache keeps its flat captured fields unchanged.
    geo = cap.get("kv_geometry") if isinstance(cap.get("kv_geometry"), list) else []
    several = not kv_shape and len(geo) > 1
    return {
        "env": env,
        "golden": _golden(regime, log_text),
        "model_dtype": _fmt_name(dtype) if dtype else None,
        "width": widths[0] if len(widths) == 1 else None,
        "cu_count": meta.get("cu_count"),
        # the serving device's CU count (meta, else the plan's device identity); a device fact, not per arch
        "device_cu_count": _device_cu_count(task, meta),
        "kv_cache_dtype": regime.get("kv_cache_dtype") or engine.get("kv_cache_dtype"),
        # this layer's block size as captured; else the log's, when every KV-cache group has one size
        "kv_block_size": (cap.get("block_size") or (_kv_uniform(geo, "block_size") if several else None)
                          or (gsizes[0] if len(gsizes) == 1 else None)),
        "kv_block_sizes_logged": gsizes,
        "kv_cache_layout_logged": layout.group(1) if layout else None,
        "kv_cache_shape": kv_shape,
        "kv_cache_stride": kv_stride,
        "kv_cache_stride_source": "captured kv_cache_shape, contiguous (the stage harness's cache)" if kv_stride else None,
        "block_table_stride": _kv_uniform(geo, "block_table_stride") if several else cap.get("block_table_stride"),
        "expert_parallel": "--enable-expert-parallel" in flags or bool(engine.get("enable_expert_parallel")),
        "max_model_len": first(*(int(x["max_model_len"]) if x.get("max_model_len") else None for x in
                                 (regime.get("deployed_engine") or {}, engine)),
                               int(flags[flags.index("--max-model-len") + 1]) if "--max-model-len" in flags
                               and flags.index("--max-model-len") + 1 < len(flags) else None),
        "ir_op_priority": cap.get("ir_op_priority"),
        "router_scoring": first((router or {}).get("scoring"), MS.kw(msrc, moe_calls, "scoring_func"),
                                cfg.get("scoring_func")),
        "router_renormalize": first(MS.kw(msrc, moe_calls, "renormalize"), cfg.get("norm_topk_prob")),
        # FusedMoE without router_logits_dtype keeps the gate's own output: the model dtype (a GateLinear
        # without out_dtype on bf16 weights, Qwen3-MoE). A model that sets it (MiMo: gate.out_dtype) says so.
        "router_logits_dtype": first(MS.kw(msrc, moe_calls, "router_logits_dtype"),
                                     _fmt_name(dtype) if dtype and MS.kw(msrc, moe_calls, "router_logits_dtype",
                                                                         absent=True) is True else None),
        "n_group_cfg": first(MS.kw(msrc, moe_calls, "num_expert_group"), cfg.get("n_group")),
        "topk_group_cfg": first(MS.kw(msrc, moe_calls, "topk_group"), cfg.get("topk_group")),
        "rope_is_neox": first(MS.kw(msrc, ("get_rope",), "is_neox_style", absent=True)),
        "rope_kind": "plain" if rope_cfg is None or rope_type == "default" else None,
        "rotary_dim_or_none": rotary_dim or None,
    }


def _env_flag(env, key, default):
    """A boolean vLLM env var as vLLM parses it (``"1"`` / ``"true"``); ``default`` is vLLM's own."""
    raw = (env or {}).get(key)
    return default if raw in (None, "") else str(raw).strip().lower() in ("1", "true")


def _mla_gdn_facts(cfg, regime, msrc, lparams, all_names, dfacts, attn_table, tp, gfx):
    """Facts the mla_decode (TRITON_MLA / ROCM_AITER_MLA) and delta_rule_decode (gdn_decode) table
    inputs and the attn_mla / linear_attn_gdn recipes read. Each is None when Freeze did not record
    it (from config, the loaded weights, the model source or the capture; nothing is defaulted)."""
    env = regime.get("env") if isinstance(regime.get("env"), dict) else {}
    engines = [e for e in (regime.get("deployed_engine"), regime.get("engine")) if isinstance(e, dict)]
    flags = [str(x) for x in regime.get("serve_flags") or []]

    def flag(*names):
        for n in names:
            if n in flags and flags.index(n) + 1 < len(flags):
                return flags[flags.index(n) + 1]
        return None

    def shape(role):
        n = CA.resolve_weight(role, all_names)
        return _shape_of(lparams.get(n)) if n else None

    def cfg_int(key):
        return int(cfg[key]) if isinstance(cfg.get(key), (int, float)) and not isinstance(cfg.get(key), bool) else None

    # speculative decoding / decode context parallel of the deployment: engine args or serve flags.
    # Recorded engine args without the key mean the vLLM default (no speculative config, dcp 1).
    spec_cfg = next((e.get("speculative_config") for e in engines if e.get("speculative_config")), None)
    if spec_cfg is None and flag("--speculative-config"):
        try:
            spec_cfg = json.loads(flag("--speculative-config"))
        except ValueError:
            spec_cfg = {"unparsed": flag("--speculative-config")}
    recorded = bool(engines or flags)
    spec_decode = bool(spec_cfg) if (spec_cfg or recorded) else None
    n_spec = (int(spec_cfg["num_speculative_tokens"]) if isinstance(spec_cfg, dict)
              and isinstance(spec_cfg.get("num_speculative_tokens"), int) else None) if spec_cfg else (
        0 if recorded else None)
    dcp = next((e.get("decode_context_parallel_size") for e in engines
                if e.get("decode_context_parallel_size") is not None), None) \
        or flag("--decode-context-parallel-size", "-dcp")

    # --- MLA (config first; the loaded kv_b_proj [heads * (nope + v), kv_lora] / kv_a_proj
    # [kv_lora + rope, hidden] weights when the config does not say) ---
    kv_b, kv_a = shape("self_attn.kv_b_proj"), shape("self_attn.kv_a_proj")
    kv_lora = cfg_int("kv_lora_rank") or (int(kv_b[1]) if kv_b and len(kv_b) == 2 else None)
    rope = cfg_int("qk_rope_head_dim") or (int(kv_a[0]) - kv_lora if kv_a and kv_lora and kv_a[0] > kv_lora
                                           else None)
    nope, vdim = cfg_int("qk_nope_head_dim"), cfg_int("v_head_dim")
    # The scale the layer passes to its MLA attention module, read off the model source; None when it
    # is not one arithmetic assignment over the head dims (yarn-scaled MLA models multiply in
    # mscale^2 under a condition; a class picked through a variable is not attributed).
    mla_scale = MS.attention_scale(msrc, {"qk_head_dim": nope + rope, "qk_nope_head_dim": nope,
                                          "qk_rope_head_dim": rope, "v_head_dim": vdim or 0,
                                          "kv_lora_rank": kv_lora}, calls=MS.MLA_CALLS) \
        if nope and rope and kv_lora else None
    kv_shape = dfacts.get("kv_cache_shape")
    mla_table = attn_table if attn_table in CA.MLA_ATTN_TABLES else None

    # --- gated-delta-rule linear attention (per-rank shapes from the loaded weights) ---
    a_log, norm_w = shape("linear_attn.A_log"), shape("linear_attn.norm")
    qkvz, ba, out_w = shape("linear_attn.in_proj_qkvz"), shape("linear_attn.in_proj_ba"), shape("linear_attn.out_proj")
    conv = shape("linear_attn.conv1d")
    hv = int(a_log[0]) if a_log else None                       # A_log [Hv / tp] (fp32)
    dv = int(norm_w[0]) if norm_w else None                     # RMSNormGated(head_v_dim).weight [dv]
    dk = cfg_int("linear_key_head_dim")                         # not decidable from the weights alone
    # in_proj_qkvz rows = 2 Hk dk + 2 Hv dv (per rank, both the flat and the interleaved layout)
    rest = (int(qkvz[0]) - 2 * hv * dv) if qkvz and hv and dv else None
    hk = rest // (2 * dk) if rest and dk and rest > 0 and rest % (2 * dk) == 0 else None

    def lin_path(role):
        s = CA.resolve_weight(role, all_names)
        if not s or s not in lparams:
            return ""
        return "vllm/fp8_block_linear" if "fp8" in _fmt_name(_dtype_of(lparams[s])) else "vllm/unquantized_linear"

    has_la = CA.has_weight("linear_attn.A_log", all_names) and CA.has_weight("linear_attn.in_proj_qkvz", all_names)
    return {
        "spec_decode": spec_decode,
        "num_speculative_tokens": n_spec,
        "dcp_size": int(dcp) if dcp is not None else None,
        # rocm_aiter_ops.is_fp8bmm_enabled() or is_fp4bmm_enabled() (vllm/_aiter_ops.py:2580-2589, env
        # defaults vllm/envs.py:1271, 1373, 1378: all False; fp4 bmm needs CDNA 4 = gfx950)
        "aiter_mla_bmm": _env_flag(env, "VLLM_ROCM_USE_AITER", False) and (
            _env_flag(env, "VLLM_ROCM_USE_AITER_FP8BMM", False)
            or (_env_flag(env, "VLLM_ROCM_USE_AITER_FP4BMM", False) and gfx == "gfx950")),
        "mla_kv_lora_rank": kv_lora,
        "mla_rope_dim": rope,
        "mla_nope_dim": nope,
        "mla_v_dim": vdim,
        "mla_softmax_scale": mla_scale,
        # the latent cache is 3-D [blocks, block_size, kv_lora + rope]: a captured 3-D shape only
        "mla_kv_cache_stride": dfacts.get("kv_cache_stride") if kv_shape and len(kv_shape) == 3 else None,
        "mla_backend": mla_table or "",
        "mla_backend_path": f"vllm/{mla_table}" if mla_table else "",
        # Not recorded by Freeze (REPORT_N1 deploy_facts_needed): the ROCM_AITER_MLA _forward_mqa branch
        # and the asm kernel's measured tile / numerator rounding / split schedule.
        "aiter_mla_decode_kernel": None,
        "aiter_mla_asm_tile": None, "aiter_mla_asm_p_fmt": None,
        "aiter_mla_asm_splits_max": None, "aiter_mla_asm_split_work": None,
        "has_linear_attn": has_la,
        "gdn_hv": hv, "gdn_hk": hk, "gdn_dk": dk, "gdn_dv": dv,
        # the q scale of the decode kernel: head_k_dim ** -0.5 (qwen_gdn_linear_attn.py:570, the FLA default)
        "gdn_scale": dk ** -0.5 if dk else None,
        "gdn_out": hv * dv if hv and dv else None,
        "gdn_qkvz_out": int(qkvz[0]) if qkvz else None,
        "gdn_ba_out": int(ba[0]) if ba else None,
        "gdn_conv_dim": int(conv[0]) if conv else None,
        "gdn_out_proj_in": int(out_w[1]) if out_w and len(out_w) == 2 else None,
        **{f"gdn_{k}_backend{suf}": (p.split("/", 1)[1] if suf == "" and p else p)
           for k, role in (("qkvz", "linear_attn.in_proj_qkvz"), ("ba", "linear_attn.in_proj_ba"),
                           ("out", "linear_attn.out_proj"))
           for p in [lin_path(role) if has_la else ""] for suf in ("", "_path")},
        # Not recorded by Freeze (REPORT_N2 deploy_facts_needed): the recurrent state tensor's dtype and
        # strides (layer.kv_cache[1]) and the aiter GDN kernel import probe of the serving process.
        "linear_state_dtype": None, "linear_state_stride": None, "aiter_gdn_kernels": None,
    }


_MOE_CALLS = ("FusedMoE", "FusedMoEFactory", "SharedFusedMoE")


def _moe_structure_facts(cfg, msrc, lparams, all_names):
    """Facts of a MoE block's structure (M4): its shared expert (V9: merged gate | up + down projections,
    an optional output gate) and its finalize (V12 / V13: a post-expert norm handed to the runner, a
    deferred top-k finalize), plus the routed-scale keywords of its MoE constructor. Read from the
    loaded weights and the layer's model source (AST, imports followed); each is None when not
    readable -- nothing is defaulted and no model is named."""
    # --- shared expert (merged gate | up -> act-and-mul -> down), per rank ---
    gu_name = CA.resolve_weight("mlp.shared_experts.gate_up_proj", all_names)
    gu = _shape_of(lparams.get(gu_name)) if gu_name else None
    sh_dtype = _fmt_name(_dtype_of(lparams.get(gu_name))) if gu_name and lparams.get(gu_name) else None
    sh_path = ("vllm/fp8_block_linear" if "fp8" in sh_dtype else "vllm/unquantized_linear") if sh_dtype else ""

    # --- post-norm finalize: the module handed to the runner as runner_args['post_expert_norm'] and the
    # MoE config class whose should_defer_moe_finalize returns True for a one-token call ---
    post = MS.call_kw_module(msrc, _MOE_CALLS, "runner_args", item="post_expert_norm") if msrc.get("file") else None
    cfg_cls = MS.call_kw_name(msrc, _MOE_CALLS, "moe_config_cls") if msrc.get("file") else None
    deferred = None
    ret = MS.method_return(msrc, cfg_cls, "should_defer_moe_finalize") if cfg_cls else None
    if ret:
        try:
            deferred = bool(BT.evaluate(ret[1], {a: 1 for a in ret[0]}))
        except Exception:  # an expression over more than its arguments: not decided here
            deferred = None
    post_kw = {k: v for k, v in ((post or {}).get("kwargs") or {}).items() if not isinstance(v, dict)}
    structure = {"runner_post_expert_norm": bool(post) if msrc.get("file") else None,
                 "finalize_deferred": deferred}
    router = MS.call_kw_module(msrc, _MOE_CALLS, "router") if msrc.get("file") else None
    return {
        "has_shared_gate_up": bool(gu_name),
        "has_shared_expert_gate": CA.has_weight("mlp.shared_expert_gate", all_names),
        "shared_inter": int(gu[0]) // 2 if gu and len(gu) == 2 else None,
        "shared_weight_dtype": sh_dtype,
        "shared_linear_backend": sh_path.split("/", 1)[1] if sh_path else "",
        "shared_linear_backend_path": sh_path,
        # the routed-scale keywords of the MoE constructor (FusedMoE defaults: routed_scaling_factor 1.0,
        # apply_routed_scale_to_output False, vllm/model_executor/layers/fused_moe/layer.py:111, 136)
        "moe_routed_scaling_factor": MS.kw_resolved(msrc, _MOE_CALLS, "routed_scaling_factor", cfg, absent=1.0),
        "moe_apply_routed_scale_to_output": MS.kw(msrc, _MOE_CALLS, "apply_routed_scale_to_output", absent=False),
        # the same two keywords as one record whose values are None when not readable (a value decided at
        # run time, no model source): rules that must state "not known" explicitly read it (null_ok)
        "moe_routed_scale_kwargs": {
            "routed_scaling_factor": MS.kw_resolved(msrc, _MOE_CALLS, "routed_scaling_factor", cfg, absent=1.0),
            "apply_routed_scale_to_output": MS.kw(msrc, _MOE_CALLS, "apply_routed_scale_to_output", absent=False)},
        "moe_structure": structure,
        "moe_structural_backend": CA.structural_moe_backend(structure),
        "moe_post_expert_norm_attr": (post or {}).get("attr"),
        "moe_post_expert_norm_class": (post or {}).get("class"),
        # literal / config constructor keywords of that norm (eps, has_weight, zero_centered_gamma ...)
        "moe_post_expert_norm_kwargs": post_kw if post else None,
        # its class-level ``applies_weight_before_norm`` (the class or a base, imports followed)
        "moe_post_expert_norm_weight_first": MS.class_constant(msrc, post["class"], "applies_weight_before_norm")
        if post else None,
        # literal / config constructor keywords of the module handed to the MoE constructor as router=
        "moe_router_kwargs": {k: v for k, v in router["kwargs"].items() if not isinstance(v, dict)}
        if router else None,
        "moe_router_class": (router or {}).get("class"),
        # Not recorded by Freeze (REPORT_V10 / REPORT_V12V13V9 deploy_facts_needed): a norm module's gain
        # centre is a Python float its constructor computes (from a gain-centre type and a residual id);
        # the weight dump holds tensors only, and the constructor arithmetic is not evaluated here.
        "norm_gain_center": None,
        "moe_post_expert_norm_gain": None,
    }


def _stream_sparse_facts(task, cfg, msrc, lparams, buffers, all_names, layer_index, kv_caches, moe_raw):
    """T6c facts (additive) of a stream-mixing residual, a low-rank sparse attention with its caches and a
    hash-routed / clamped MoE. Read from the capture summary, the loaded weights, the config and the
    model source; each is None when not readable (nothing is defaulted, no model is named)."""
    summary = _reference_summary(task)
    calls = boundary_calls_of(summary)
    out_desc = (summary.get("first_step") or {}).get("out")

    def cfg_num(key):
        v = cfg.get(key)
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    # the attention module's own loaded tensors (params + buffers under its attribute; runtime attrs such
    # as cache placeholders and scratch buffers are not weights)
    attn_mod = next((a for a in _ATTN_ATTRS if any(n.startswith(a + ".") for n in list(lparams) + list(buffers))),
                    None)
    attn_w = sorted(n for n in list(lparams) + list(buffers) if attn_mod and n.startswith(attn_mod + "."))
    ratios = cfg.get("compress_ratios")
    ratio = ratios[layer_index] if isinstance(ratios, list) and 0 <= layer_index < len(ratios) else None

    # a shared expert whose fp8 gate | up weight lost its block scale to a post-load repack (the scale
    # then sits on the shared-expert module itself, e.g. a B-preshuffled GEMM's own scale tensor)
    gu = CA.resolve_weight("mlp.shared_experts.gate_up_proj", all_names)
    gu_mod = gu[:-7] if gu and gu.endswith(".weight") else gu
    gu_fp8 = bool(gu) and "fp8" in _fmt_name(_dtype_of(lparams.get(gu)))
    own_scale = any(f"{gu_mod}.{suf}" in all_names for suf in ("weight_scale_inv", "weight_scale")) if gu else None
    parent = gu_mod.rsplit(".", 1)[0] if gu_mod and "." in gu_mod else None
    moved = sorted(n for n in all_names if parent and n.startswith(parent + ".")
                   and "." not in n[len(parent) + 1:] and "scale" in n[len(parent) + 1:])
    limit = MS.kw_resolved(msrc, _MOE_CALLS, "swiglu_limit", cfg) if msrc.get("file") else None
    # the routed experts' loaded tensors (the experts role's module, framework-held tensors included)
    ex_alias = next((a for a in CA.WEIGHT_ALIASES["mlp.experts"] if CA._names_match_prefix(all_names, a)), None)
    experts_w = sorted(CA._names_match_prefix(all_names, ex_alias)) if ex_alias else []
    return {
        # {captured boundary: calls per step} of the first captured step (None: not recorded)
        "boundary_calls": calls,
        # the layer call's output arity (the capture's first step)
        "layer_out_arity": len(out_desc) if isinstance(out_desc, list) else (1 if out_desc else None),
        "hc_mult": cfg_num("hc_mult"),
        "hc_sinkhorn_iters": cfg_num("hc_sinkhorn_iters"),
        "hc_eps": cfg_num("hc_eps"),
        "has_hc_stream": (CA.boundary_call_count("hc_post_pre", calls) or 0) > 0
        and CA.has_weight("hc.attn_fn", all_names) and CA.has_weight("hc.ffn_fn", all_names),
        "has_compressor": CA.has_weight("self_attn.compressor", all_names),
        "has_indexer": CA.has_weight("self_attn.indexer", all_names),
        "has_hash_router": CA.has_weight("mlp.router_hash_table", all_names),
        "compress_ratio": ratio if isinstance(ratio, int) else None,
        "index_topk": cfg_num("index_topk"),
        "attn_module": attn_mod,
        "attn_weights": attn_w,
        "kv_caches": kv_caches,
        "kv_cache_count": len(kv_caches) if isinstance(kv_caches, list) else None,
        "kv_cache_list": kv_cache_list(kv_caches, layer_index),
        "moe_act_limit": limit if isinstance(limit, (int, float)) else cfg_num("swiglu_limit"),
        "experts_weights": experts_w or ["mlp.experts"],
        "moe_knowledge_backend": CA.MOE_BACKEND_TO_KNOWLEDGE_TABLE.get(str(moe_raw or "")) or "",
        "shared_gate_up_repacked": (gu_fp8 and not own_scale) if gu else None,
        "shared_gate_up_scale": (moved[0] if len(moved) == 1 else None) if gu and gu_fp8 and not own_scale
        else (f"{gu_mod}.weight_scale_inv" if gu and f"{gu_mod}.weight_scale_inv" in all_names else None),
    }


# I4: the arch's fp8 element format (the dtype a per-head fp8 index query has on this device)
_ARCH_FP8 = {"gfx942": "fp8_e4m3fnuz", "gfx950": "fp8_e4m3"}


def _sparse_indexed_facts(task, meta, cfg, msrc, lparams, windex, all_names, be, tp, gfx, cap, fw="vllm"):
    """I4 facts (additive keys) of a sparse-attention layer: the indexer / sparse-attention backend tables
    (server log / regime through contract_aliases.parse_sparse_backends, else the attention backend class the
    layer's attention module hard-wires in its constructor), the indexer's shapes (config, else the loaded
    projections), the per-cache geometry of the capture (indexer cache = the cache under the indexer module),
    the index set Freeze declared (meta.index_sets) and the absorbed-weight strides. Read mechanically from
    the Freeze products; each is None when not recorded (nothing is defaulted, no model is named)."""
    def cfg_int(key):
        v = cfg.get(key)
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    def shape(role):
        n = CA.resolve_weight(role, all_names)
        return _shape_of(lparams.get(n)) if n and lparams.get(n) else None

    def lin(role):
        n = CA.resolve_weight(role, all_names)
        if not n or n not in lparams:
            return ""
        return "fp8_block_linear" if "fp8" in _fmt_name(_dtype_of(lparams[n])) else "unquantized_linear"

    # --- backends: log / regime, else the attention class's attn_backend= keyword (model source) ---
    idx_t, att_t = be.get("indexer_table"), be.get("sparse_attn_table")
    att_raw, att_src = be.get("sparse_attn_raw"), ("regime / server.log" if att_t else None)
    if not att_t and msrc.get("file"):
        cls = MS.attr_class(msrc, "self_attn")
        bcls = MS.init_kw_name(msrc, cls, "attn_backend") if cls else None
        name = CA.SPARSE_ATTN_BACKEND_CLASSES.get(bcls or "")
        t = (CA.SPARSE_ATTN_TO_TABLE.get(fw) or {}).get(name) if name else None
        if t and CA.table_exists(fw, t, TABLES_ROOT):
            att_raw, att_t = name, t
            att_src = f"model source: {cls}.__init__ passes attn_backend={bcls}"

    def has_op(table, op):
        try:
            return bool(table) and op in (BT.load(table, fw).get("ops") or {})
        except Exception:
            return False

    # --- shapes ---
    ihd = cfg_int("index_head_dim")
    wq_b, kw = shape("self_attn.index_q_proj"), shape("self_attn.index_k_proj")
    inh = cfg_int("index_n_heads") or (int(wq_b[0]) // ihd if wq_b and ihd and wq_b[0] % ihd == 0 else None)
    qkv_a, q_b = shape("self_attn.fused_qkv_a_proj"), shape("self_attn.q_b_proj")
    qa_norm = shape("self_attn.q_a_layernorm")
    q_lora = cfg_int("q_lora_rank") or (int(qa_norm[0]) if qa_norm else None)
    nope, rope = cfg_int("qk_nope_head_dim"), cfg_int("qk_rope_head_dim")
    rp = cfg.get("rope_parameters") if isinstance(cfg.get("rope_parameters"), dict) else (cfg.get("rope_scaling") or {})
    rope_type = (rp or {}).get("rope_type", (rp or {}).get("type")) if isinstance(rp, dict) else None
    # vllm/models/deepseek_v32/attention.py:149-164: qk_head_dim ** -0.5, times mscale ** 2 only for a
    # non-default (yarn-style) RoPE, whose factor the Contract reads; a plain RoPE has no correction
    scale = (float(nope + rope) ** -0.5) if nope and rope and rope_type in (None, "default") else None

    # --- caches: the indexer's (under the indexer module) and the attention's (the other one) ---
    geo = cap.get("kv_geometry") if isinstance(cap.get("kv_geometry"), list) else []
    if not geo:
        # json-only task copies: the summary's cache list (block sizes, no shapes / strides)
        geo = [{"key": c.get("key"), "path": c.get("path") or _cache_rel(c.get("key"), None), "kv_cache_shape": None,
                "kv_block_dim": 0, "block_size": c.get("block_size"), "block_table_stride": None, "dtype": None}
               for c in (_reference_summary(task).get("kv_caches") or []) if isinstance(c, dict)]
    def under_indexer(e):
        # the indexer's cache is registered under the indexer module or as an index cache of the attention
        # (keys ``<attn>.indexer.k_cache`` / ``<attn>.index_cache``): its layer-relative key names an index
        return "index" in str(_cache_rel(e.get("key"), meta.get("representative_index")) or e.get("path") or "")
    icache = [e for e in geo if under_indexer(e)]
    acache = [e for e in geo if not under_indexer(e)]
    ic = icache[0] if len(icache) == 1 else None
    ac = acache[0] if len(acache) == 1 and ic is not None else None

    def strides(e):
        sh = (e or {}).get("kv_cache_shape")
        return _contiguous_strides(sh) if sh and (e or {}).get("kv_block_dim", 0) == 0 else None

    def rel(e):
        return _cache_rel((e or {}).get("key"), meta.get("representative_index")) if e else None

    # --- the index set Freeze declared for the indexer's top-k buffer ---
    sets = meta.get("index_sets") if isinstance(meta.get("index_sets"), dict) else {}
    pick = [k for k, v in sets.items() if any("index" in str(w) for w in (v or {}).get("writers") or [])]
    iset = pick[0] if len(pick) == 1 else (next(iter(sets)) if len(sets) == 1 else None)
    isd = sets.get(iset) or {}

    # --- absorbed MLA weights as the loaded layer holds them (process_weights_after_loading) ---
    def leaf(name):
        hits = [n for n in lparams if n.split(".")[-1] == name or n.endswith("|" + name)]
        return hits[0] if len(hits) == 1 else None
    wuk, wuv = leaf("W_UK_T"), leaf("W_UV")
    has_idx = CA.has_weight("self_attn.index_q_proj", all_names) and CA.has_weight("self_attn.index_k_proj", all_names)
    paths = {k: lin(r) for k, r in (("dsa_qkv_a", "self_attn.fused_qkv_a_proj"), ("dsa_q_b", "self_attn.q_b_proj"),
                                     ("dsa_index_q", "self_attn.index_q_proj"), ("dsa_index_kw", "self_attn.index_k_proj"))}
    return {
        "indexer_backend_raw": be.get("indexer_raw"),
        "indexer_backend_impl": be.get("indexer_impl"),
        "indexer_backend": idx_t or "",
        "indexer_backend_path": f"{fw}/{idx_t}" if idx_t else "",
        "sparse_attn_backend_raw": att_raw,
        "sparse_attn_backend_impl": be.get("sparse_attn_impl"),
        "sparse_attn_backend": att_t or "",
        "sparse_attn_backend_source": att_src,
        # the sparse attention table when its op is mla_decode (an MLA layer's index-list attention)
        "sparse_mla_backend": att_t if has_op(att_t, "mla_decode") else "",
        "sparse_mla_backend_path": f"{fw}/{att_t}" if has_op(att_t, "mla_decode") else "",
        "has_sparse_mla_indexer": bool(has_idx and CA.has_weight("self_attn.kv_b_proj", all_names)),
        "index_n_heads": inh,
        "index_head_dim": ihd,
        "index_q_fmt": _ARCH_FP8.get(gfx) if gfx else None,
        "q_lora_rank": q_lora,
        "dsa_qkv_a_out": int(qkv_a[0]) if qkv_a else None,
        "dsa_q_b_out": int(q_b[0]) if q_b else None,
        "dsa_index_q_out": int(wq_b[0]) if wq_b else None,
        "dsa_index_kw_out": int(kw[0]) if kw else None,
        **{f"{k}_backend": v for k, v in paths.items()},
        **{f"{k}_backend_path": (f"{fw}/{v}" if v and fw == "vllm" else "") for k, v in paths.items()},
        "dsa_softmax_scale": scale,
        "indexer_kv_cache_rel": rel(ic),
        "indexer_kv_block_size": (ic or {}).get("block_size"),
        "indexer_kv_cache_stride": strides(ic),
        "indexer_block_table_stride": (ic or {}).get("block_table_stride"),
        "sparse_attn_kv_cache_rel": rel(ac),
        "sparse_attn_kv_block_size": (ac or {}).get("block_size"),
        "sparse_attn_kv_cache_stride": strides(ac),
        "sparse_attn_block_table_stride": (ac or {}).get("block_table_stride"),
        "index_set_name": iset,
        "index_set_rule": isd.get("rule"),
        "index_set_width": isd.get("width"),
        "index_set_writers": isd.get("writers"),
        "mla_absorb_weights": [w for w in (wuk, wuv) if w] if wuk and wuv else None,
        "mla_w_uk_t_stride": _stride_of(lparams.get(wuk)) if wuk else None,
        "mla_w_uv_stride": _stride_of(lparams.get(wuv)) if wuv else None,
    }


_ATTN_ATTRS = ("self_attn", "attn", "self_attention", "attention")
# the shared q / k norm attribute some attention modules use for both q and k (one module, no weight
# pair): only a weightless one maps onto rope_kv's pre_norm (its q and k norms are then identical)
_QK_SHARED_ATTRS = ("qk_norm",)


def _module_calls(text):
    """``(calls, optional)`` of a ``self.<attr> = <expr>`` right-hand side: the constructor calls it can
    evaluate to, and whether it can also be None (``X(...) if c else None`` / ``None``)."""
    try:
        node = ast.parse(text or "", mode="eval").body
    except SyntaxError:
        return [], True
    if isinstance(node, ast.Constant) and node.value is None:
        return [], True
    if isinstance(node, ast.Call):
        return [node], False
    if isinstance(node, ast.IfExp):
        out, opt = [], False
        for b in (node.body, node.orelse):
            c, o = _module_calls(ast.unparse(b))
            out += c
            opt = opt or o
        return out, opt
    return [], True


def _kw_value(node, cfg, ctor_kwargs):
    """A constructor keyword's value: a literal, ``config.<f>``, ``getattr(config, '<f>', <literal>)``, or
    a bare name the decoder layer passes to the attention constructor as one of those (``ctor_kwargs``:
    {keyword: source text}). None otherwise."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "config":
        return (cfg or {}).get(node.attr)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
            and len(node.args) == 3 and isinstance(node.args[0], ast.Name) and node.args[0].id == "config"
            and isinstance(node.args[1], ast.Constant) and isinstance(node.args[2], ast.Constant)):
        return (cfg or {}).get(node.args[1].value, node.args[2].value)
    if isinstance(node, ast.Name) and ctor_kwargs and node.id in ctor_kwargs:
        try:
            return _kw_value(ast.parse(ctor_kwargs[node.id], mode="eval").body, cfg, None)
        except SyntaxError:
            return None
    return None


def _qk_norm_nope_facts(cfg, msrc, lparams, all_names, windex, hd):
    """V6 / V11 facts (additive): the attention module's per-head q / k RMSNorm ahead of the rope (rope_kv
    pre_norm), whether the layer has no rotary module (NoPE, rope_kv rotary_dim 0), and the torch.compile
    scope of the layer's code (decode_attention gate_compiled). Read from the Freeze weight index (roles
    self_attn.q_norm / self_attn.k_norm) and the layer's model source (AST); each is None when not
    readable -- nothing is defaulted and no model is named."""
    src = msrc or {}
    have_src = bool(src.get("file"))
    attn_attr = next((a for a in _ATTN_ATTRS if MS.attr_class(src, a)), None) if have_src else None
    attn_cls = MS.attr_class(src, attn_attr) if attn_attr else None
    exprs = ((src.get("self_exprs") or {}).get(attn_cls) or {}) if attn_cls else {}
    ctor_kw = MS.attr_kwargs(src, attn_attr) if attn_attr else {}
    lines = MS.self_call_lines(src, attn_cls) if attn_cls else {}
    widx = windex or {}

    # --- the q / k norm weights (rope_kv reads them from op_spec.weights) ---
    qn = CA.resolve_weight("self_attn.q_norm", all_names)
    kn = CA.resolve_weight("self_attn.k_norm", all_names)
    qmod = (qn[:-7] if qn and qn.endswith(".weight") else qn or "").rsplit(".", 1)[-1] or None
    kmod = (kn[:-7] if kn and kn.endswith(".weight") else kn or "").rsplit(".", 1)[-1] or None

    def module(attrs):
        """``(attr, call, optional)`` of the first of ``attrs`` the attention class assigns (a single
        assignment, a single constructor), ``(attr, None, True)`` when assigned otherwise, else None."""
        for a in attrs:
            texts = exprs.get(a)
            if not texts:
                continue
            calls, opt = [], len(texts) > 1
            for t in texts:
                c, o = _module_calls(t)
                calls += c
                opt = opt or o
            calls = {ast.unparse(c): c for c in calls}
            return (a, next(iter(calls.values())) if len(calls) == 1 else None, opt or len(calls) != 1)
        return None

    def per_head(call):
        """The module is built on head_dim (its first argument / hidden_size): True / False / None."""
        arg = call.args[0] if call.args else next((k.value for k in call.keywords
                                                     if k.arg in ("hidden_size", "dim", "normalized_shape")), None)
        if arg is None or not hd:
            return None
        try:
            return MS._arith(ast.unparse(arg), {"head_dim": hd, "head_size": hd, "head_dim_qk": hd}) == float(hd)
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
            return None

    def before_rope(attr):
        """The attention module calls ``self.<attr>`` before ``self.rotary_emb`` (pre-rope): True / False /
        None (not called as ``self.<attr>(...)``)."""
        if attr not in lines:
            return None
        return "rotary_emb" not in lines or lines[attr] < lines["rotary_emb"]

    qm = module((qmod,) if qmod else CA.Q_NORM_ATTRS) if attn_cls else None
    km = module((kmod,) if kmod else CA.K_NORM_ATTRS) if attn_cls else None
    shared = module(_QK_SHARED_ATTRS) if attn_cls and not (qn or kn) and not (qm or km) else None

    def kw(call, name):
        k = next((k.value for k in call.keywords if k.arg == name), None) if call is not None else None
        return _kw_value(k, cfg, ctor_kw) if k is not None else None

    cls_of = lambda m: ((m[1].func.id if isinstance(m[1].func, ast.Name) else m[1].func.attr  # noqa: E731
                         if isinstance(m[1].func, ast.Attribute) else None) if m and m[1] is not None else None)
    eps_of = lambda m: kw(m[1], "eps") if m else None  # noqa: E731
    weightless = None
    eps = None
    norm_class = None
    fmt = None
    if qn and kn:
        # a weighted pair: per head when each weight is [head_dim]; the plain vLLM RMSNorm
        # (x * rsqrt(mean(x^2) + eps) * w, vllm/model_executor/layers/layernorm.py) called before the rope
        weightless = False
        sq, sk = _shape_of(lparams.get(qn) or widx.get(qn)), _shape_of(lparams.get(kn) or widx.get(kn))
        dq = _fmt_name(_dtype_of(lparams.get(qn) or widx.get(qn)))
        dk = _fmt_name(_dtype_of(lparams.get(kn) or widx.get(kn)))
        cq, ck = cls_of(qm), cls_of(km)
        norm_class = cq if cq == ck else None
        imp = (src.get("imports") or {}).get(norm_class or "")
        plain = norm_class == "RMSNorm" and (imp is None or str(imp[0]).endswith("layernorm"))
        pre = before_rope(qm[0]) if qm else None
        pre = pre and (before_rope(km[0]) if km else None)
        if plain and pre and sq == [hd] and sk == [hd] and dq == dk and dq in ("bf16", "fp32"):
            fmt = dq
            e_q, e_k = eps_of(qm), eps_of(km)
            eps = float(e_q) if isinstance(e_q, (int, float)) and not isinstance(e_q, bool) and e_q == e_k else None
    elif not (qn or kn) and have_src and attn_cls:
        mods = [m for m in (qm, km) if m] or ([shared] if shared else [])
        if not mods:
            weightless = False          # no q / k norm module on the attention class
        else:
            ok = all(m[1] is not None and not m[2] for m in mods) and (len(mods) == 2 or mods == [shared])
            hw = [kw(m[1], "has_weight") for m in mods] if ok else []
            ph = [per_head(m[1]) for m in mods] if ok else []
            pre = [before_rope(m[0]) for m in mods] if ok else []
            if ok and all(h is False for h in hw) and all(ph) and all(pre):
                weightless, fmt = True, ""
                norm_class = cls_of(mods[0]) if len({cls_of(m) for m in mods}) == 1 else None
                es = {eps_of(m) for m in mods}
                e = es.pop() if len(es) == 1 else None
                eps = float(e) if isinstance(e, (int, float)) and not isinstance(e, bool) else None
            # a conditional / unreadable module (X(...) if c else None), one with weights in its
            # constructor but none in the index, or one called after the rope: not decided here (None)

    # --- NoPE: the attention module may hold no rotary module (``self.rotary_emb = ... if c else None``)
    # and this layer's Freeze index has no rotary buffer (cos_sin_cache / inv_freq) ---
    rope_buf = any(".rotary_emb." in n or n.endswith("cos_sin_cache") or n.endswith("inv_freq")
                   for n in list(all_names) + list(widx))
    rope_optional = any(_module_calls(t)[1] for t in exprs.get("rotary_emb") or []) if exprs else None
    is_nope = False if rope_buf else (True if rope_optional else None)
    return {
        "qk_norm_weights": [qn, kn] if qn and kn else ([] if not (qn or kn) else None),
        # either weight role present: the recipe's qk-norm variant lists both roles in qk_rope's weights
        # (a one-sided pair then reaches rope_kv, whose derive refuses it, rather than being dropped)
        "has_qk_norm_weights": bool(qn or kn),
        "qk_norm_weightless": weightless,
        "qk_norm_class": norm_class,
        "qk_norm_eps": eps,
        # rope_kv qk_norm_weight: 'bf16' / 'fp32' for a per-head plain RMSNorm pair called before the rope,
        # '' for a weightless one; None otherwise (another norm class, a whole-row norm, after the rope)
        "qk_norm_weight_fmt": fmt,
        "is_nope": is_nope,
        # decode_attention gate_compiled: whether vLLM's torch.compile covers the layer's code
        # (model_source.compile_scope: 'compiled' / 'ignored' / 'not_compiled' / None)
        "model_compile_scope": MS.compile_scope(src) if have_src else None,
    }


def collect_facts(task: str, *, weights_pt: str | None = None, reference_pt: str | None = None,
                  framework: str | None = None, run_aliases: dict | None = None) -> dict[str, Any]:
    """Freeze facts of a layer task. ``weights_pt``: the ``rank0.pt`` to read strides from when the
    weight index predates strides (default ``<task>/layer_weights/rank0.pt``); ``reference_pt``: the
    capture to read the KV geometry / IR priorities from (default ``<task>/reference_io/rank0.pt``).
    ``framework``: the task's (default ``meta.framework.name``, vLLM for a task without one); SGLang
    facts are adjusted by :func:`_sglang_facts`. ``run_aliases`` (W2, ``C/run_aliases.json`` of the
    contract being drafted, contract_identify): its ``moe_raw`` reaches ``parse_backends`` as the override,
    the facts get ``run_aliases`` (read by :func:`role_tensor`, the native sources and the MoE ref emitter)
    and its ``facts_override`` keys; None (the default) = exactly the facts as before."""
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    fw = FW.get(framework or FW.name_of(meta)).name
    windex = _json(os.path.join(task, "layer_weights", "rank0.json"), {}) or {}
    w_strides, stride_source = weight_strides(
        windex, weights_pt or os.path.join(task, "layer_weights", "rank0.pt"))
    params = (windex.get("params") or {})
    buffers = (windex.get("buffers") or {})
    deep = (windex.get("deep") or {})
    loaded = (meta.get("loaded_formats") or {})
    lparams = (loaded.get("params") or params)
    boundaries = set(meta.get("stage_boundaries_captured") or [])

    model_path = meta.get("model_path") or ""
    cfg = _json(os.path.join(model_path, "config.json"), {}) or {}
    for sub in ("text_config", "language_config", "llm_config"):
        if isinstance(cfg.get(sub), dict):
            for k, v in cfg[sub].items():
                cfg.setdefault(k, v)

    tp = int(meta.get("tp") or 1)
    gfx = meta.get("gfx") or ""
    all_names = list(lparams) + list(buffers) + list(deep)
    # layernorm weight via aliases
    ln_in = CA.resolve_weight("input_layernorm", all_names)
    ln_post = CA.resolve_weight("post_attention_layernorm", all_names)
    hidden = int(cfg.get("hidden_size") or (_shape_of(lparams.get(ln_in))[0] if ln_in and lparams.get(ln_in) else 0)
                 or ((_shape_of(lparams.get("input_layernorm.weight")) or [0])[0] or 0))
    n_heads = int(cfg.get("num_attention_heads") or 0)
    n_kv = int(cfg.get("num_key_value_heads") or 0)
    hd = int(cfg.get("head_dim") or 0)
    vhd = int(cfg.get("v_head_dim") or hd or 0)
    nh = n_heads // tp if n_heads and tp else 0
    nkv = max(1, n_kv // tp) if n_kv and tp else 0
    if not nh and "self_attn.attention_sink_bias" in lparams:
        nh = int(_shape_of(lparams["self_attn.attention_sink_bias"])[0])
    if not vhd and nh:
        o = _shape_of(lparams.get("self_attn.o_proj.weight"))
        if o and len(o) >= 2:
            vhd = o[1] // nh
    if not hd:
        # fallback: infer from qkv out
        qkv = _shape_of(lparams.get("self_attn.qkv_proj.weight"))
        if qkv and nh and nkv and vhd:
            # qkv_out = nh*hd + nkv*hd + nkv*vhd
            rem = qkv[0] - nkv * vhd
            hd = rem // (nh + nkv) if (nh + nkv) else 0
    # The loaded tensors decide the per-rank head counts when they disagree with the config: a
    # hybrid model's config describes one layer type (other types carry their own fields), and the
    # weights this layer holds are what its kernels see. o_proj is [hidden, nh * vhd]; the fused qkv
    # rows are nh * hd + nkv * (hd + vhd).
    heads_source = "config"
    _o = _shape_of(lparams.get(CA.resolve_weight("self_attn.o_proj", list(lparams)) or "")) or []
    _qkv = _shape_of(lparams.get(CA.resolve_weight("self_attn.qkv_proj", list(lparams)) or "")) or []
    if len(_o) == 2 and len(_qkv) == 2 and hd and vhd and _o[1] % vhd == 0:
        _nh = _o[1] // vhd
        _rest = _qkv[0] - _nh * hd
        if _nh and _rest > 0 and _rest % (hd + vhd) == 0 and (_nh, _rest // (hd + vhd)) != (nh, nkv):
            nh, nkv, heads_source = _nh, _rest // (hd + vhd), "weights"

    rotary_dim = 0
    cs = _shape_of(buffers.get("self_attn.rotary_emb.cos_sin_cache"))
    if cs and len(cs) >= 2:
        rotary_dim = int(cs[1])
    elif cfg.get("partial_rotary_factor") and hd:
        rotary_dim = int(hd * float(cfg["partial_rotary_factor"]))

    qkv_name = CA.resolve_weight("self_attn.qkv_proj", all_names)
    o_name = CA.resolve_weight("self_attn.o_proj", all_names)
    qkv_dtype = _fmt_name(_dtype_of(lparams.get(qkv_name))) if qkv_name else "bf16"
    o_dtype = _fmt_name(_dtype_of(lparams.get(o_name))) if o_name else "bf16"

    gate_up_name = CA.resolve_weight("mlp.gate_up_proj", all_names)
    gate_proj_name = CA.resolve_weight("mlp.gate_proj", all_names)
    up_proj_name = CA.resolve_weight("mlp.up_proj", all_names)
    down_name = CA.resolve_weight("mlp.down_proj", all_names)
    # dense fused vs split: gate_proj alone must not be the MoE router (mlp.gate.weight)
    is_split_mlp = bool(gate_proj_name and up_proj_name and down_name and not gate_up_name
                        and not (gate_proj_name.endswith("gate.weight") or gate_proj_name == "mlp.gate.weight"))
    # MoE router role
    router_w = CA.resolve_weight("mlp.router", all_names)
    # Prefer explicit mlp.gate.weight over gate_proj for MoE
    if router_w and is_split_mlp and router_w in (gate_proj_name, (gate_proj_name or "") + ".weight"):
        # Llama dense uses gate_proj — not MoE
        router_w = None
        for n in all_names:
            if n.endswith("gate.weight") or n.endswith("router.weight"):
                router_w = n
                break
    is_dense_fused = bool(gate_up_name and down_name)
    is_moe = bool(router_w or CA.has_weight("mlp.experts", all_names))
    has_shared = CA.has_weight("mlp.shared_experts", all_names)
    is_mla = bool(CA.has_weight("self_attn.kv_a_proj", all_names) or CA.has_weight("self_attn.q_a_proj", all_names)
                  or cfg.get("qk_nope_head_dim") or cfg.get("kv_lora_rank")
                  or "mla" in str(cfg.get("model_type") or "").lower())

    mlp_w_entry = lparams.get(gate_up_name) if gate_up_name else (
        lparams.get(gate_proj_name) if gate_proj_name else lparams.get(down_name))
    mlp_dtype = _fmt_name(_dtype_of(mlp_w_entry)) if mlp_w_entry else "bf16"

    gate_up = _shape_of(lparams.get(gate_up_name)) if gate_up_name else None
    inter = int(cfg.get("intermediate_size") or 0) // tp if cfg.get("intermediate_size") else 0
    if gate_up:
        inter = gate_up[0] // 2
    elif gate_proj_name and _shape_of(lparams.get(gate_proj_name)):
        inter = int(_shape_of(lparams.get(gate_proj_name))[0])

    moe_inter = int(cfg.get("moe_intermediate_size") or 0)
    moe_inter_per_rank = moe_inter // tp if moe_inter and tp else moe_inter
    n_experts = int(cfg.get("n_routed_experts") or cfg.get("num_experts") or 0)
    if not n_experts and router_w:
        sh = _shape_of(lparams.get(router_w) if router_w in lparams else None)
        if sh:
            n_experts = int(sh[0])
    topk = int((meta.get("compare") or {}).get("router", {}).get("topk")
               or cfg.get("num_experts_per_tok") or 0)
    router = (meta.get("compare") or {}).get("router") or {}

    # backend log (strict: no invented defaults)
    blog = {"lines": []}
    eval_dir = os.path.dirname(os.path.dirname(task))
    for cand in (
        os.path.join(eval_dir, "capture", os.path.basename(task), "server.log"),
        os.path.join(task, "server.log"),
    ):
        if os.path.isfile(cand):
            with open(cand, errors="ignore") as fh:
                _log = fh.readlines()
            # selection lines: "Using X ..." and vLLM ROCm's "... Overriding with X out of potential
            # backends" (the attention backend when incompatible ones are dropped, T2 Qwen3)
            blog["lines"] = [ln for ln in _log if "Using " in ln or "Overriding with " in ln][-40:]
            # I4: the sparse backends' selection lines (indexer / sparse attention), parsed apart
            blog["sparse"] = [ln for ln in _log if any(h in ln for h in CA.SPARSE_LOG_HINTS)][-20:]
            break
    be = CA.parse_backends(meta.get("regime") or {}, blog["lines"],
                           framework=fw, tables_root=TABLES_ROOT, sparse_lines=blog.get("sparse"),
                           **({"moe_raw_override": run_aliases.get("moe_raw"),
                               "prepare_finalize_override": run_aliases.get("moe_prepare_finalize")}
                              if run_aliases else {}))
    moe_be = be["moe_table"]  # may be None — never invent aiter_w4a16_moe
    attn_be = be["attn_table"] or be["attn_raw"]  # no silent TRITON default if both missing
    # AR: log lists dispatch *candidates*; size gates pick the real backend. Prefer regime, else table.
    ar_be = be.get("ar_regime")
    ar_round = "rne"
    ar_round_source = "default_rne_unknown_backend"
    if gfx:
        try:
            env = ((meta.get("regime") or {}).get("env") or {})
            qr = env.get("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION") or "NONE"
            qr_min = None
            if qr != "NONE":
                # default QuickReduce floor is large; env may lower it — unknown → leave None so qr_taken=false
                mb = env.get("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB")
                qr_min = int(float(mb) * 1024 * 1024) if mb not in (None, "") else 16 * 1024 * 1024
            deploy = {
                "gfx": gfx, "world_size": tp, "numel": max(hidden, 1), "dtype": "bf16",
                "use_aiter": be["use_aiter"], "qr_quant": qr, "qr_min_bytes": qr_min,
            }
            if ar_be:
                deploy["backend"] = ar_be  # only if Freeze recorded the chosen backend
            ar = BT.resolve(BT.load("tp_all_reduce"), "all_reduce", deploy)
            if not ar.get("ok") and ar_be:
                # forced backend out of scope (e.g. quick_reduce) → re-resolve without force
                deploy.pop("backend", None)
                ar = BT.resolve(BT.load("tp_all_reduce"), "all_reduce", deploy)
            if ar.get("ok"):
                if ar["op_params"].get("ar_round"):
                    ar_round = ar["op_params"]["ar_round"]
                    ar_round_source = "backend_table"
                if ar["op_params"].get("backend"):
                    ar_be = ar["op_params"]["backend"]
                    if not be.get("ar_regime"):
                        ar_round_source = "backend_table_derived"
        except Exception as e:
            ar_round_source = f"table_error:{e}"

    layer_index = int(meta.get("representative_index")
                      if meta.get("representative_index") is not None
                      else (meta.get("layer_indices") or [0])[0])
    hyb = cfg.get("hybrid_layer_pattern") or []
    window = None
    if hyb and layer_index < len(hyb) and hyb[layer_index]:
        window = int(cfg.get("sliding_window") or 0) or None
    # per-head attention sinks: a parameter of the attention module whose name says so (attention_sink_bias,
    # sinks, attn_sinks, ...), not one model's attribute name
    sink_params = sorted(n for n in lparams
                         if n.split(".")[0] in ("self_attn", "attn", "self_attention", "attention")
                         and "sink" in n.rsplit(".", 1)[-1])
    has_sinks = bool(sink_params)

    # residual on first forward: layer 0 often None → plain input norm
    input_norm_residual = layer_index > 0

    msrc = MS.read(meta.get("target_callable") or "",
                   (os.environ.get("MK_VLLM_SRC") or BT.SRC_DEFAULT) if fw == "vllm" else
                   # W2: read at call time like MK_VLLM_SRC (identify sets it for its trial drafts); unchanged
                   # value = BT.SGLANG_SRC_DEFAULT, which read the same variable at import
                   (os.environ.get("MK_SGLANG_SRC") or BT.src_for(fw)) if fw == "sglang" else BT.src_for(fw), cfg)
    # No eps default: the config field, else the literal the model passes to its RMSNorm layers.
    _eps = cfg.get("rms_norm_eps") or cfg.get("layer_norm_epsilon") or cfg.get("layernorm_epsilon") \
        or MS.kw(msrc, ("RMSNorm", "GemmaRMSNorm"), "eps")
    eps = float(_eps) if isinstance(_eps, (int, float)) else None
    v_scale = float(cfg.get("attention_value_scale") or 1.0)
    rope_theta = float(cfg.get("rope_theta") or 10000.0)

    # M4: a MoE path the layer's structure identifies (e.g. a post-expert-norm finalize) wins over a
    # logged backend line: that line names the experts class running inside the finalize
    mfacts = _moe_structure_facts(cfg, msrc, lparams, all_names)
    moe_backend_source = (("run-local C/run_aliases.json (contract_stage.py identify)"
                           if be.get("moe_source") == "run_aliases" else "regime / server.log") if moe_be else None)
    moe_table_logged = moe_be
    s_raw = mfacts["moe_structural_backend"]
    s_table = CA.MOE_BACKEND_TO_TABLE.get(s_raw) if s_raw else None
    if s_table and CA.table_exists("vllm", s_table, TABLES_ROOT):
        moe_be = s_table
        moe_backend_source = "model source structure (contract_aliases.MOE_STRUCTURAL_BACKENDS)"

    qkv_backend = "fp8_block_linear" if "fp8" in qkv_dtype else "unquantized_linear"
    o_backend = "fp8_block_linear" if "fp8" in o_dtype else "unquantized_linear"
    mlp_backend = "fp8_block_linear" if "fp8" in mlp_dtype else "unquantized_linear"

    # ensure boundary set includes weight-implied modules (canonical names; match uses aliases)
    if ln_in or CA.has_weight("input_layernorm", all_names):
        boundaries.add("input_layernorm")
    if ln_post or CA.has_weight("post_attention_layernorm", all_names):
        boundaries.add("post_attention_layernorm")
    if any(k.startswith("self_attn.") or k.startswith("attn.") or k.startswith("self_attention.")
           for k in all_names):
        boundaries.add("self_attn")
    if CA.has_weight("mlp.gate_up_proj", all_names) or CA.has_weight("mlp.down_proj", all_names) \
            or CA.has_weight("mlp.router", all_names) or CA.has_weight("mlp.experts", all_names) \
            or any(k.startswith("mlp.") or k.startswith("feed_forward.") for k in all_names):
        boundaries.add("mlp")

    moe_path = f"vllm/{moe_be}" if moe_be else ""
    attn_path = f"vllm/{be['attn_table']}" if be.get("attn_table") else ""

    log_text = _server_log_text(task)
    regime = meta.get("regime") if isinstance(meta.get("regime"), dict) else {}
    dfacts = _deploy_facts(task, meta, regime, cfg, msrc, log_text, router, rotary_dim, reference_pt)
    if any(k.startswith("linear_attn.") for k in all_names):
        boundaries.add("linear_attn")
    xfacts = _mla_gdn_facts(cfg, regime, msrc, lparams, all_names, dfacts, be.get("attn_table"), tp, gfx)
    windex_all = {n: e for k in ("deep", "attrs", "buffers", "params") for n, e in (windex.get(k) or {}).items()}
    vfacts = _qk_norm_nope_facts(cfg, msrc, lparams, all_names, windex_all, hd)
    sfacts = _stream_sparse_facts(task, cfg, msrc, lparams, buffers, all_names, layer_index,
                                  _capture_summary(task, reference_pt).get("kv_caches"), be.get("moe_raw"))
    # T6c (F16): a norm whose captured boundary ran 0 times in a step is folded into another op (e.g. a
    # fused stream-mix + RMSNorm kernel): the layer has no norm stage of its own. Norms that ran, and
    # captures without call counts, keep the weight-based fact.
    folded_in = CA.boundary_call_count("input_layernorm", sfacts["boundary_calls"]) == 0
    folded_post = CA.boundary_call_count("post_attention_layernorm", sfacts["boundary_calls"]) == 0
    if vfacts["is_nope"]:
        # V6: no rotary module on this layer (NoPE): rope_kv's rotary_dim is 0, not "not recorded"
        dfacts["rotary_dim_or_none"] = 0

    ifacts = _sparse_indexed_facts(task, meta, cfg, msrc, lparams, windex, all_names, be, tp, gfx,
                                   _capture_summary(task, reference_pt), fw)
    facts = {
        **ifacts,
        **dfacts,
        **xfacts,
        **mfacts,
        **vfacts,
        **sfacts,
        "norms_folded": [r for r, f in (("input_layernorm", folded_in), ("post_attention_layernorm", folded_post))
                         if f],
        "moe_backend_source": moe_backend_source,
        "moe_table_logged": moe_table_logged,
        "task": os.path.abspath(task),
        # O2: the first captured step's boundary calls and layer call, described (contract_ref_emit)
        "capture_args": (_capture_summary(task, reference_pt).get("boundary_args") or {}).get("boundaries") or {},
        "layer_call_args": (_capture_summary(task, reference_pt).get("boundary_args") or {}).get("layer") or {},
        "meta": meta,
        "cfg": cfg,
        "boundaries": sorted(boundaries),
        "params": lparams,
        "deep": deep,
        "buffers": buffers,
        "all_names": all_names,
        "weight_strides": w_strides,
        "stride_source": stride_source,
        # every tensor Freeze indexed, by name -> [shape, dtype(, stride)] (loaded formats first)
        "weight_index": {**{n: e for k in ("deep", "attrs", "buffers", "params") for n, e in
                            (windex.get(k) or {}).items()}, **lparams, **buffers, **deep},
        # OT-A1 R4 (written by Freeze only when non-empty; None for older frozen tasks and for layers with
        # nothing to record): the other names of a tensor the index lists once ({alias: indexed name}), and per
        # tensor attribute some tensor carries, the tensors that carry it ({attr: {indexed name: value}}; a
        # tensor not listed under a present attribute does not carry it)
        "weight_aliases": windex.get("aliases") if isinstance(windex.get("aliases"), dict) else None,
        "tensor_attrs": windex.get("tensor_attrs") if isinstance(windex.get("tensor_attrs"), dict) else None,
        "model_src": msrc,
        "tp": tp,
        "gfx": gfx,
        "hidden": hidden,
        "nh": nh, "nkv": nkv, "hd": hd, "vhd": vhd, "heads_source": heads_source,
        # the scale the layer passes to Attention, read off its model source (None when not a single
        # arithmetic assignment over the head dims, e.g. an mscale correction: the Contract supplies it)
        "softmax_scale": MS.attention_scale(msrc, {"head_dim": hd, "qk_head_dim": hd, "head_size": hd,
                                                   "v_head_dim": vhd}) if hd else None,
        "attn_out": nh * vhd if nh and vhd else 0,
        # the fused qkv projection's output columns on this rank, [q | k | v] as vLLM splits them
        "qkv_out": nh * hd + nkv * hd + nkv * vhd if nh and nkv and hd and vhd else 0,
        "rotary_dim": rotary_dim,
        "eps": eps,
        "v_scale": v_scale,
        # The constant the model multiplies v by between the qkv projection and the attention call
        # (rope_kv's v_mul when the rope stage carries it): 1.0 when the layer's attention module takes
        # no v_scale keyword; the config field when it does and the config has it; else not known.
        "v_multiplier": (1.0 if "v_scale" not in MS.attr_kwargs(msrc, "self_attn")
                         else (float(cfg["attention_value_scale"]) if cfg.get("attention_value_scale") is not None
                               else None)) if msrc.get("file") else None,
        "rope_theta": rope_theta,
        "attn_scale": (hd ** -0.5) if hd else 0.0,
        "qkv_dtype": qkv_dtype,
        "o_proj_dtype": o_dtype,
        "mlp_weight_dtype": mlp_dtype,
        "mlp_dynamic_act": "fp8" in mlp_dtype,
        "gate_up": (gate_up[0] if gate_up else (2 * inter)),
        "inter": inter,
        "moe_inter_per_rank": moe_inter_per_rank or (inter or 0),
        "n_experts": n_experts,
        "topk": topk,
        "router_scoring": router.get("scoring") or cfg.get("scoring_func") or "sigmoid",
        "norm_topk_prob": bool(cfg.get("norm_topk_prob", True)),
        "n_group": int(router.get("n_group") or cfg.get("n_group") or 0),
        "topk_group": int(router.get("topk_group") or cfg.get("topk_group") or 0),
        "router_bias": bool(router.get("bias") or any(n.endswith("e_score_correction_bias") for n in all_names)),
        "has_input_layernorm": (bool(ln_in) or CA.has_weight("input_layernorm", all_names)) and not folded_in,
        "has_post_layernorm": (bool(ln_post) or CA.has_weight("post_attention_layernorm", all_names))
        and not folded_post,
        "has_sinks": has_sinks,
        # the sink parameter's name (one per layer; several: ambiguous, the Contract names it)
        "sink_weight": sink_params[0] if len(sink_params) == 1 else None,
        "has_shared_expert": has_shared,
        "sliding_window": window,
        "sliding_window_or_0": window or 0,
        "input_norm_residual": input_norm_residual,
        "layer_index": layer_index,
        "layer_kind": meta.get("layer_kind") or "",
        "widths": meta.get("widths") or [1],
        "target": meta.get("target_callable") or "",
        "qkv_backend": qkv_backend,
        "qkv_backend_path": f"vllm/{qkv_backend}",
        "o_proj_backend": o_backend,
        "o_proj_backend_path": f"vllm/{o_backend}",
        "mlp_linear_backend": mlp_backend,
        "mlp_linear_backend_path": f"vllm/{mlp_backend}",
        "attn_backend": attn_be,
        "attn_backend_path": attn_path,
        "moe_backend": moe_be or "",
        "moe_backend_path": moe_path,
        "moe_raw": be.get("moe_raw"),
        # OT-A3: the modular MoE kernel's prepare / finalize class the server logged (None: not logged)
        "moe_prepare_finalize": be.get("moe_prepare_finalize"),
        "attn_raw": be.get("attn_raw"),
        "ar_backend": ar_be or "",
        "ar_log_first": be.get("ar_log_first"),
        "ar_round": ar_round,
        "ar_round_source": ar_round_source,
        "backend_unresolved": [u for u in be.get("unresolved") or []
                               if not (u == "moe" and moe_backend_source and moe_backend_source.startswith("model"))],
        "block": (128, 128),
        "is_dense_mlp": is_dense_fused,
        "is_split_mlp": is_split_mlp,
        "is_moe": is_moe and not is_dense_fused,
        "is_mla": is_mla,
        "kv_lora": int(cfg.get("kv_lora_rank") or 0),
        "rope_dim": int(cfg.get("qk_rope_head_dim") or rotary_dim or 0),
        "nope_dim": int(cfg.get("qk_nope_head_dim") or 0),
        "backend_lines": blog["lines"],
        "weight_resolved": {
            "input_layernorm": ln_in, "post_attention_layernorm": ln_post,
            "qkv": qkv_name, "o_proj": o_name, "gate_up": gate_up_name,
            "gate_proj": gate_proj_name, "up_proj": up_proj_name, "down": down_name,
            "router": router_w,
        },
        # the framework, the norm stages' backend and the residual-stream protocol (SGLang: the layer
        # input is the previous layer's un-reduced FFN partial and its own FFN output stays un-reduced)
        "framework": fw,
        "norm_backend": "ir_rms_norm",
        "norm_backend_path": "vllm/ir_rms_norm",
        "ar_backend_table": "tp_all_reduce",
        "layer_input_owed": False,
        "ffn_output_owed": False,
    }
    if fw == "sglang":
        facts = _sglang_facts(facts, task, meta, cfg, reference_pt)
    if run_aliases is not None:
        # W2: the run-local re-identification (contract_identify); the structure facts it overrides are recorded
        facts["run_aliases"] = run_aliases
        facts, applied, ignored = CI.apply_fact_overrides(facts, run_aliases)
        facts["run_aliases_applied"] = {"facts_override": applied, "ignored_keys": ignored,
                                        "moe_raw": be.get("moe_raw") if be.get("moe_source") == "run_aliases" else None}
    return facts


def _sglang_capture(task, pt=None):
    """What an SGLang capture (layer_capture_sglang) recorded beyond tensors: the residual-stream
    descriptors of the first step, the layer flags and the first step's KV extra. {} when absent."""
    if pt is None:
        fs = _facts_json(task, "sglang_capture")  # UT-lite: the json fields of the same reading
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


SGLANG_TABLES = {"attn": {"triton": "sgl_triton_decode"}, "linear_fp8": "sgl_fp8_block_linear",
                 "linear": "sgl_unquantized_linear", "norm": "sgl_aiter_rmsnorm", "moe": "sgl_aiter_fp8_moe",
                 "ar": "sgl_tp_all_reduce"}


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
                        return _fmt_name(k.value.attr)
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
        if not name.endswith(".weight") or "bfloat16" not in str(_dtype_of(e) or "") or len(_shape_of(e) or []) != 2:
            continue
        n_out, k_in = (int(x) for x in _shape_of(e))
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

    def path(t):
        return f"sglang/{t}" if t and CA.table_exists("sglang", t, TABLES_ROOT) else ""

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
                   **{key: False for key, _ in _GOLDEN_ROPE_PASSES}}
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
        f["kv_cache_stride"] = _contiguous_strides(kshape)
        f["v_cache_shape"] = [int(x) for x in vshape]
        f["v_cache_stride"] = _contiguous_strides(vshape)
        f["kv_cache_stride_source"] = "captured SGLang token pool K / V buffer shapes, contiguous"
    f["kv_block_size"] = int(ex.get("page_size") or 1)
    f["block_table_stride"] = ex.get("req_to_token_stride")
    f["max_kv_splits"] = ex.get("max_kv_splits")
    f["cu_count"] = f.get("cu_count") or f.get("device_cu_count") or _device_cu_count(task, meta)
    # the MoE block's routing as SGLang builds it: TopK(...) keywords and the gate's logits dtype
    msrc = f.get("model_src") or {}
    rsf = MS.kw(msrc, ("TopK",), "routed_scaling_factor")
    if isinstance(rsf, (int, float)):
        f["moe_routed_scaling_factor"] = float(rsf)
    f["router_logits_dtype"] = f.get("router_logits_dtype") or _gate_out_dtype(msrc)
    f["aiter_bf16_tuned_libtypes"] = _aiter_bf16_tuned_libtypes(f)
    return f


def _when(facts, when):
    """A recipe ``when``: a fact key, ``"!key"`` (negated), or a list of those that must all hold."""
    if isinstance(when, list):
        return all(_when(facts, w) for w in when)
    if isinstance(when, str) and when.startswith("!"):
        return not _truth(facts, when[1:])
    return _truth(facts, when)


def _truth(facts, key):
    if key in ("has_input_layernorm", "has_post_layernorm", "has_sinks", "input_norm_residual",
               "is_dense_mlp", "is_split_mlp", "is_moe", "is_mla", "has_shared_expert",
               "router_bias", "mlp_dynamic_act", "norm_topk_prob",
               # T6c
               "has_hc_stream", "has_compressor", "has_indexer", "has_hash_router",
               "shared_gate_up_repacked"):
        return bool(facts.get(key))
    if key == "sliding_window":
        return bool(facts.get("sliding_window"))
    if key == "has_moe_backend_table":
        return bool(facts.get("moe_backend"))
    if key == "has_attn_backend_table":
        return bool(facts.get("attn_backend_path"))
    return bool(facts.get(key))


def recipe_for_framework(recipe, framework) -> bool:
    """A recipe without ``frameworks`` serves every framework; one with it, only those named."""
    fws = recipe.get("frameworks")
    return not fws or (framework or "vllm") in fws


def recipe_matches(recipe, facts) -> bool:
    return recipe_skip_reason(recipe, facts) == ""


def _partly_matches(recipe, facts) -> bool:
    """A recipe with ``"skip_report": "partial"`` lists its skip in draft_report only when the layer partly
    looks like its block: one of its required weight roles is loaded, or one of its boundary-call roles was
    captured. Layers without the block then draft exactly as before the recipe shipped."""
    m = recipe.get("match") or {}
    names = facts.get("all_names") or (list(facts["params"]) + list(facts.get("deep") or []))
    return (any(CA.has_weight(r, names) for r in m.get("require_weight_roles") or [])
            or any(CA.boundary_hit(r, facts.get("boundaries") or []) for r in m.get("require_boundary_calls") or {}))


def recipe_skip_reason(recipe, facts) -> str:
    names = facts.get("all_names") or (list(facts["params"]) + list(facts.get("deep") or []))
    return CA.recipe_match_reason(recipe, boundaries=facts["boundaries"], names=names,
                                  boundary_calls=facts.get("boundary_calls"),
                                  when=lambda w: _when(facts, w))


def _subst(obj, facts):
    if isinstance(obj, str):
        if obj.startswith("$"):
            key = obj[1:]
            return facts.get(key, obj)
        def repl(m):
            k = m.group(1)
            v = facts.get(k, m.group(0))
            return str(v)
        return re.sub(r"\$(\w+)", repl, obj)
    if isinstance(obj, list):
        return [_subst(x, facts) for x in obj]
    if isinstance(obj, dict):
        return {k: _subst(v, facts) for k, v in obj.items()}
    return obj


def _fill_template(stage, facts, report):
    t = stage.get("template")
    if not t:
        return None
    t = _subst(deepcopy(t), facts)
    backend = t.get("backend") or ""
    # Unresolved $moe_backend / empty path → drop template rather than invent a table
    fw0 = facts.get("framework") or "vllm"
    if "$" in str(backend) or backend in ("vllm/", "vllm", f"{fw0}/", fw0):
        report.setdefault("resolve_notes", []).append({
            "stage": stage.get("id"), "backend": backend, "op": t.get("op"),
            "missing": ["backend_table"], "out_of_scope": [],
            "unverified": ["no Freeze-resolved backend table for this op"],
        })
        note = (stage.get("note") or "") + " draft: no backend table resolved; template omitted."
        stage["note"] = note.strip()
        return None
    if "/" in backend and backend.split("/", 1)[0] in FW.REGISTRY:
        fw, be = backend.split("/", 1)
        if not be:
            return None
    else:
        be, fw = backend, fw0
    if fw != fw0:
        report.setdefault("resolve_notes", []).append({
            "stage": stage.get("id"), "backend": backend, "op": t.get("op"),
            "missing": ["backend_table"], "out_of_scope": [],
            "unverified": [f"the recipe pins a {fw} table; this task's framework is {fw0}"],
        })
        stage["note"] = ((stage.get("note") or "") + " draft: no backend table resolved; template omitted.").strip()
        return None
    if not CA.table_exists(fw, be, TABLES_ROOT):
        report.setdefault("resolve_notes", []).append({
            "stage": stage.get("id"), "backend": backend, "op": t.get("op"),
            "missing": [f"table {fw}/{be}"], "out_of_scope": [], "unverified": [],
        })
        return None
    try:
        table = BT.load(be, fw)
    except Exception as e:
        report.setdefault("resolve_errors", []).append(f"{stage['id']}: {e}")
        t["op_params"], t["resolve_ok"] = {}, False
        return t
    op = t.get("op")
    inputs = ((table.get("ops") or {}).get(op) or {}).get("inputs") or {}
    # The recipe's explicit deploy: only the table's input keys (lint-recipes enforces it).
    explicit = dict(t.get("deploy") or {})
    stray = sorted(k for k in explicit if k not in inputs)
    if stray:
        report.setdefault("resolve_errors", []).append(
            f"{stage['id']}: recipe deploy keys {stray} are not inputs of {fw}/{be}'s {op} op (dropped)")
    deploy = {k: v for k, v in explicit.items() if k in inputs}
    sources = {k: "recipe" for k in deploy}
    why = {}
    must = []  # inputs whose "required" rule applied but yielded nothing (missing despite a table default)
    rules = ((load_deploy_map().get("tables") or {}).get(be) or {}).get(op) or {}
    absent = _absent_weight_tensors(rules, facts, t)
    if absent:
        # T6c (c1.8): the backend op reads tensors of the template's weight role that the loaded layer does
        # not hold (a post-load repack moved / renamed them): the table describes another weight format, so
        # the template is dropped like an unresolved backend (a kept request would never resolve)
        report.setdefault("resolve_notes", []).append({
            "stage": stage.get("id"), "backend": backend, "op": op,
            "missing": [f"weight tensor {a}" for a in absent], "out_of_scope": [],
            "unverified": ["weights not in the loaded format (post-load repack?)"]})
        stage["note"] = ((stage.get("note") or "") + f" draft: {fw}/{be}'s {op} reads {absent}, which the loaded "
                         f"layer does not hold (weights not in the loaded format: post-load repack?); "
                         f"template omitted.").strip()
        return None
    wl = rules.get("_weights")
    if wl:
        # the backend op's own tensors, in the template's order, replace the recipe's role list
        role = wl.get("role", "")
        role = t.get(role[1:]) if role.startswith("$") else role
        names = [role_tensor(facts, role, alts) if role else None for alts in wl.get("tensors") or []]
        if names and all(names):
            stage["weights"] = names
        else:
            report.setdefault("resolve_errors", []).append(
                f"{stage['id']}: {fw}/{be}'s {op} reads {wl.get('tensors')} of role {role!r}; "
                f"found {names} in the Freeze weight index")
    for name, spec in rules.items():
        if name.startswith("_") or name in deploy or name not in inputs:
            continue
        v, prob = deploy_value(spec, facts, t, deploy, stage)
        if v is _OMIT:
            if spec.get("note"):
                why[name] = spec["note"]
            continue
        if v is None and spec.get("null_ok") and prob is None:
            # the rule states None as the value (e.g. a parameter the layer does not have)
            deploy[name], sources[name] = None, spec.get("from")
            continue
        if v is None:
            # the rule's note says why Freeze does not yield it (e.g. a measured or unrecorded fact)
            why[name] = "; ".join(x for x in (prob, spec.get("note")) if x) or None
            if spec.get("required"):
                # the stage's structure says the input applies (e.g. an absorbed activation) but its value
                # was not read: the table's default would describe another layer -- report it missing
                must.append(name)
            continue
        deploy[name], sources[name] = v, spec.get("from")
    t["deploy"] = deploy
    t["deploy_sources"] = sources
    missing = [n for n, s in inputs.items() if n not in deploy and ("default" not in s or n in must)]
    try:
        res = BT.resolve(table, op, deploy)
    except Exception as e:
        report.setdefault("resolve_errors", []).append(f"{stage['id']}: {e}")
        t["op_params"], t["resolve_ok"] = {}, False
        return t
    if must:
        res = dict(res, missing=sorted(set(res.get("missing") or []) | set(must)))
    t["op_params"] = res.get("op_params") or {}
    t["resolve_ok"] = bool(res.get("ok")) and not res.get("missing")
    if res.get("missing") or res.get("out_of_scope") or res.get("unverified"):
        report.setdefault("resolve_notes", []).append({
            "stage": stage["id"], "backend": backend, "op": op,
            "missing": res.get("missing"), "out_of_scope": res.get("out_of_scope"),
            "unverified": list((res.get("unverified") or {})),
            # where each missing input is read, and why Freeze did not yield it
            "missing_how": {n: {"how": (inputs.get(n) or {}).get("how", ""),
                                "why": why.get(n) or "no deploy_map rule for this input"}
                            for n in missing},
        })
    return t


_OMIT = object()

# deploy_map rule sources that read one tensor of the template's weight role
_TENSOR_RULES = ("weight_shape", "weight_stride", "weight_contiguous")


def _absent_weight_tensors(rules, facts, tmpl):
    """T6c (c1.8): ``<role>:<tensor alternatives>`` the backend op reads that the Freeze weight index does not
    hold, for a template whose weight role is otherwise present: the ``_weights`` list, and every
    non-optional shape / stride rule over the template's own weight role. [] when all are present (or the
    role itself is absent: then the rules report it as before)."""
    out = []
    wl = rules.get("_weights") or {}
    specs = [(wl.get("role", ""), alts) for alts in wl.get("tensors") or []]
    specs += [(r.get("role", ""), r.get("tensor") or ["weight"]) for n, r in rules.items()
              if not n.startswith("_") and isinstance(r, dict) and r.get("from") in _TENSOR_RULES
              and not r.get("optional") and not r.get("name_fact")]   # name_fact: a fact names the tensor
    for role, alts in specs:
        role = (tmpl or {}).get(role[1:]) if str(role).startswith("$") else role
        if not role or not CA.has_weight(role, facts.get("all_names") or list(facts.get("weight_index") or {})):
            continue
        if role_tensor(facts, role, alts) is None:
            tag = f"{role}:{'|'.join(alts)}"
            if tag not in out:
                out.append(tag)
    return out

# Symbolic backends of the recipes -> the tables collect_facts can resolve them to.
_SYMBOLIC_BACKENDS = {
    "$qkv_backend_path": ("fp8_block_linear", "unquantized_linear"),
    "$o_proj_backend_path": ("fp8_block_linear", "unquantized_linear"),
    "$mlp_linear_backend_path": ("fp8_block_linear", "unquantized_linear"),
    "$moe_backend_path": tuple(sorted(set(CA.MOE_BACKEND_TO_TABLE.values()))),
    "$attn_backend_path": tuple(sorted(set(CA.ATTN_BACKEND_TO_TABLE.values()) - set(CA.MLA_ATTN_TABLES))),
    # an MLA layer's attention (collect_facts mla_backend_path: the attention table when it is an MLA one)
    "$mla_backend_path": tuple(sorted(CA.MLA_ATTN_TABLES)),
    # a gated-delta-rule layer's projections (collect_facts gdn_*_backend_path, by the weight's dtype)
    "$gdn_qkvz_backend_path": ("fp8_block_linear", "unquantized_linear"),
    "$gdn_ba_backend_path": ("fp8_block_linear", "unquantized_linear"),
    "$gdn_out_backend_path": ("fp8_block_linear", "unquantized_linear"),
    # a MoE block's shared expert projections (collect_facts shared_linear_backend_path, by the weight's dtype)
    "$shared_linear_backend_path": ("fp8_block_linear", "unquantized_linear"),
    # the norm stages (collect_facts norm_backend_path)
    "$norm_backend_path": ("ir_rms_norm",),
    # I4: a sparse MLA layer's projections (collect_facts dsa_*_backend_path, by the weight's dtype), its indexer
    # (collect_facts indexer_backend_path) and its index-list MLA decode (sparse_mla_backend_path)
    "$dsa_qkv_a_backend_path": ("fp8_block_linear", "unquantized_linear"),
    "$dsa_q_b_backend_path": ("fp8_block_linear", "unquantized_linear"),
    "$dsa_index_q_backend_path": ("fp8_block_linear", "unquantized_linear"),
    "$dsa_index_kw_backend_path": ("fp8_block_linear", "unquantized_linear"),
    "$indexer_backend_path": tuple(sorted(set(CA.SPARSE_INDEXER_TO_TABLE["vllm"].values()))),
    "$sparse_mla_backend_path": ("ROCM_AITER_MLA_SPARSE",),
}
# The same for SGLang (contract_draft._sglang_facts: knowledge/backends/sglang).
_SGL_LINEAR = ("sgl_fp8_block_linear", "sgl_unquantized_linear")
_SYMBOLIC_BACKENDS_FW = {
    "vllm": _SYMBOLIC_BACKENDS,
    "sglang": {"$qkv_backend_path": _SGL_LINEAR, "$o_proj_backend_path": _SGL_LINEAR,
               "$mlp_linear_backend_path": _SGL_LINEAR, "$shared_linear_backend_path": _SGL_LINEAR,
               "$moe_backend_path": ("sgl_aiter_fp8_moe",), "$attn_backend_path": ("sgl_triton_decode",),
               "$norm_backend_path": ("sgl_aiter_rmsnorm",)},
}


def lint_recipes(recipes=None, dmap=None, framework="vllm"):
    """Problems with the recipes' template requests (empty = clean): the op is in the table's ops,
    every explicit deploy key is a table input, ``deploy_map`` covers every table input without a
    default, and the weight roles the map's rules read are named on the template."""
    recipes = recipes if recipes is not None else list_recipes()
    dmap = dmap if dmap is not None else load_deploy_map()
    out = []
    symbolic = _SYMBOLIC_BACKENDS_FW.get(framework) or {}
    for r in recipes:
        if not recipe_for_framework(r, framework):
            continue
        for st in r.get("stages") or []:
            t = st.get("template")
            if not t:
                continue
            where = f"{r.get('id')}.{st.get('id')}"
            op, backend = t.get("op"), str(t.get("backend") or "")
            if not op:
                out.append(f"{where}: template names no op")
                continue
            if backend.startswith("$"):
                tables = symbolic.get(backend)
                if tables is None:
                    out.append(f"{where}: symbolic backend {backend} is not one lint knows")
                    continue
            else:
                other = backend.split("/", 1)[0]
                if other != framework and other in _SYMBOLIC_BACKENDS_FW:
                    # a stage of a shared recipe pinned to another framework's table: a draft under this
                    # framework that selects it cannot load the table and reports the request missing
                    continue
                tables = (backend.split("/", 1)[1] if backend.startswith(f"{framework}/") else backend,)
            for be in tables:
                try:
                    table = BT.load(be, framework)
                except (OSError, ValueError) as e:
                    out.append(f"{where}: backend table {be}: {e}")
                    continue
                o = (table.get("ops") or {}).get(op)
                if o is None:
                    out.append(f"{where}: table {be} has no op {op!r}")
                    continue
                inputs = o.get("inputs") or {}
                explicit = t.get("deploy") or {}
                for k in sorted(explicit):
                    if k not in inputs:
                        out.append(f"{where}: deploy key {k!r} is not an input of {be}.{op}")
                rules = ((dmap.get("tables") or {}).get(be) or {}).get(op) or {}
                for k in sorted(rules):
                    if not k.startswith("_") and k not in inputs:
                        out.append(f"deploy_map {be}.{op}.{k}: not an input of the table (stale rule)")
                gap = [k for k, s in inputs.items() if "default" not in s and k not in rules and k not in explicit]
                if gap:
                    out.append(f"{where}: deploy_map {be}.{op} has no rule for the table inputs {gap} "
                               f"(and the recipe does not give them)")
                need = set()
                for spec in list(rules.values()):
                    for s in [spec] + list((spec.get("bind") or {}).values()):
                        if str(s.get("role", "")).startswith("$"):
                            need.add(s["role"][1:])
                for k in sorted(need):
                    if not t.get(k):
                        out.append(f"{where}: deploy_map {be}.{op} reads the ${k} role, the template names none")
    return sorted(set(out))


def load_deploy_map(path=None):
    return _json(path or DEPLOY_MAP, {}) or {}


def _role_names(role):
    aliases = CA.WEIGHT_ALIASES.get(role, (role,))
    return [a[:-7] if a.endswith(".weight") else a for a in aliases]


def role_tensor(facts, role, suffixes):
    """The Freeze tensor name of weight role ``role`` with one of ``suffixes`` (``weight``,
    ``weight_scale_inv``, ``w13_weight.storage.data`` ...), or None. Plain modules join with ``.``;
    tensors held by framework objects (``deep``, ``mod|path``) match by suffix under the role. OT-A4: the
    empty suffix ``""`` is the role's own name, for a role that names a bare parameter (e.g. ``hc_attn_fn``)."""
    names = set(facts.get("weight_index") or {}) | set(facts.get("stride_source") or {}) \
        | set(facts.get("all_names") or [])
    if facts.get("run_aliases"):
        # W2: a run-local tensor rename (C/run_aliases.json weight_suffix) after the table's own suffix
        suffixes = CI.suffix_alternatives(suffixes, facts["run_aliases"])
    for suf in suffixes:
        if suf == "":
            hit = next((a for a in CA.WEIGHT_ALIASES.get(role, (role,)) if a in names), None)
            if hit:
                return hit
            continue
        for base in _role_names(role):
            if f"{base}.{suf}" in names:
                return f"{base}.{suf}"
        for base in _role_names(role):
            hits = sorted(n for n in names if "|" in n and (n.startswith(base + ".") or n.startswith(base + "|"))
                          and (n.endswith("|" + suf) or n.endswith("." + suf)))
            if len(hits) == 1:
                return hits[0]
    return None


def _contiguous(shape, stride):
    exp, acc = [], 1
    for s in reversed(shape):
        exp.append(acc)
        acc *= int(s)
    return list(reversed(exp)) == list(stride)


def _parse_env(raw, typ):
    if typ == "bool":
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    if typ == "int":
        return int(raw)
    return str(raw)


def _module_class(facts, role):
    """The class of a nested module named by a weight role (e.g. ``mlp.shared_experts``): the role's
    first alias the Freeze weight index has (the module path as the layer names it), walked from the
    decoder layer's attribute through ``<Class>.<attr>`` assignments of the model source. A decoder-layer
    attribute assigned several classes (e.g. a MoE block or a dense MLP by layer index) is narrowed to
    the one class that has the next attribute. None when the path does not resolve to one class."""
    path = _module_path(facts, role)
    return _path_class(facts, path) if path else None


def _module_path(facts, role):
    """The module path the layer names a weight role by (the role's first alias the Freeze index has)."""
    names = set(facts.get("weight_index") or {}) | set(facts.get("all_names") or [])
    return next((a for a in CA.WEIGHT_ALIASES.get(role, (role,)) if CA._names_match_prefix(names, a)), None)


def _path_class(facts, path):
    """The class of the module at ``path`` (``ffn.shared_experts``) under the decoder layer (see
    :func:`_module_class`), None when it does not resolve to one class."""
    src = facts.get("model_src") or {}
    parts = path.split(".")
    attrs = src.get("attrs") or {}
    cands = []
    for text in ((src.get("self_exprs") or {}).get(src.get("layer_class")) or {}).get(parts[0]) or []:
        try:
            node = ast.parse(text or "", mode="eval").body
        except SyntaxError:
            continue
        if isinstance(node, ast.Call):
            f = node.func
            cands.append(f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None)
    cands = [c for c in dict.fromkeys(cands) if c] or [attrs.get(parts[0])]
    if len(parts) > 1:
        cands = [c for c in cands if c and f"{c}.{parts[1]}" in attrs]
    if len(cands) != 1 or not cands[0]:
        return None
    cls = cands[0]
    for seg in parts[1:]:
        cls = attrs.get(f"{cls}.{seg}")
        if not cls:
            return None
    return cls


def _module_ctor_kw(spec, facts, sub):
    """Fix round (review F3) deploy source ``model_sub_ctor_kw``: the keyword ``kw`` the constructor call of the
    module named by weight role ``sub`` actually receives (``self.<attr> = <Class>(..., kw=<x>)`` in the parent
    module's class), resolved the way vLLM evaluates it: a literal; ``config.<f>`` /
    ``getattr(config, '<f>', <literal>)``; ``self.<y>`` assigned exactly once in that class as one of those.
    A keyword the call does not pass is ``spec["absent"]`` when given (the signature default), else not read.
    ``(value, problem)``; anything not of these forms is not read (never the config field by name)."""
    src = facts.get("model_src") or {}
    cfg = facts.get("cfg") or {}
    path = _module_path(facts, sub)
    if not path:
        return None, f"no module of role {sub!r} in the Freeze weight index"
    parent, _, attr = path.rpartition(".")
    owner = _path_class(facts, parent) if parent else src.get("layer_class")
    if not owner:
        return None, f"the class of {parent or 'the decoder layer'} is not readable from the model source"
    calls = (src.get("attr_calls") or {}).get(f"{owner}.{attr}") or []
    if len(calls) != 1:
        return None, f"{owner}.{attr} is assigned by {len(calls)} constructor calls (one is read)"
    kwargs, kw = calls[0].get("kwargs") or {}, spec["kw"]
    if kw not in kwargs:
        if calls[0].get("args"):
            return None, f"{owner}.{attr} = {calls[0].get('call')}(...) passes positional arguments; {kw!r} not read"
        if "absent" in spec:
            return spec["absent"], None
        return None, f"{owner}.{attr} = {calls[0].get('call')}(...) passes no {kw!r} keyword"
    v = kwargs[kw]
    if not isinstance(v, dict):
        return v, None

    def from_expr(text, depth=0):
        try:
            e = ast.parse(text or "", mode="eval").body
        except SyntaxError:
            return None, f"{text!r} does not parse"
        try:
            return ast.literal_eval(e), None
        except (ValueError, SyntaxError, TypeError):
            pass
        if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == "config":
            return (cfg[e.attr], None) if e.attr in cfg else (None, f"config has no field {e.attr!r}")
        if (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "getattr" and len(e.args) == 3
                and isinstance(e.args[0], ast.Name) and e.args[0].id == "config"
                and isinstance(e.args[1], ast.Constant) and isinstance(e.args[2], ast.Constant)):
            return cfg.get(e.args[1].value, e.args[2].value), None
        if (depth == 0 and isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name)
                and e.value.id == "self"):
            defs = ((src.get("self_exprs") or {}).get(owner) or {}).get(e.attr) or []
            if len(defs) != 1 or defs[0] is None:
                return None, f"self.{e.attr} of {owner} is assigned {len(defs)} times (one is read)"
            return from_expr(defs[0], 1)
        return None, f"{text!r} is not a literal, a config field or self.<attr> assigned from one"

    val, prob = from_expr(v.get("unresolved"))
    return (val, None) if prob is None else (None, f"{owner}.{attr}'s {kw}={v.get('unresolved')}: {prob}")


def _capture_arg(spec, facts):
    """OT-A4 deploy source ``capture_arg``: one argument of the captured boundary calls (``capture_args``,
    the first captured step), named by a backend table op's ``ref.call_args`` / ``ref.call_kwargs``
    (``names``: ``"<table>:<op>"``) -- the same read as the O2 ref emitter's. ``arg``: a positional
    parameter's name; ``kwarg``: a keyword's ref name (absent keyword: not passed). ``test: "is_tensor"``
    gives whether the argument is a tensor. ``call``: the call index, or ``"all"`` (default): every captured
    call must agree, else None (never one call's value for another's)."""
    table, _, op = str(spec.get("names") or "").partition(":")
    try:
        ref = ((BT.load(table, facts.get("framework") or "vllm").get("ops") or {}).get(op) or {}).get("ref") or {}
    except (OSError, ValueError) as e:
        return None, f"capture_arg names table {spec.get('names')!r}: {e}"
    val = lambda r: r.get("value") if isinstance(r, dict) and "value" in r else r  # noqa: E731
    bname = _captured_boundary(facts, spec["boundary"])
    calls = list((facts.get("capture_args") or {}).get(bname) or [])
    if not calls:
        return None, f"the capture records no call of boundary {bname!r}"
    k = spec.get("call", "all")
    if k != "all":
        if not isinstance(k, int) or not 0 <= k < len(calls):
            return None, f"the capture records no call {k!r} of boundary {bname!r}"
        calls = [calls[k]]
    got = []
    for c in calls:
        if "arg" in spec:
            names = list(val(ref.get("call_args")) or [])
            if spec["arg"] not in names:
                return None, f"{spec.get('names')} ref.call_args do not name {spec['arg']!r}"
            args = c.get("args") or []
            i = names.index(spec["arg"])
            if i >= len(args):
                return None, f"boundary {bname!r}: the call passes no positional argument {i} ({spec['arg']})"
            v = args[i]
        elif "kwarg" in spec:
            kw_of = {r: k for k, r in (val(ref.get("call_kwargs")) or {}).items()}   # ref name -> keyword
            v = (c.get("kwargs") or {}).get(kw_of.get(spec["kwarg"], spec["kwarg"]))
        else:
            return None, "capture_arg needs arg or kwarg"
        if spec.get("test") == "is_tensor":
            v = isinstance(v, dict) and "shape" in v
        elif isinstance(v, dict) or v is None:
            return None, f"boundary {bname!r}: {spec.get('arg') or spec.get('kwarg')} is not a recorded scalar ({v!r})"
        got.append(v)
    if len({repr(v) for v in got}) != 1:
        return None, f"boundary {bname!r}: the captured calls disagree on {spec.get('arg') or spec.get('kwarg')} ({got})"
    return got[0], None


# OT-A3 / A4: facts of the serving image that no Freeze record holds yet, read by running the framework's
# own probe in a child process (CPU only). Each: the code (it sets ``v``) and where vLLM decides with it.
IMAGE_PROBES = {
    # vllm/utils/import_utils.py:570-587 (the triton_kernels MoE-API generation UnfusedOAITritonExperts uses)
    "triton_kernels_version": "from vllm.utils.import_utils import get_triton_kernels_version as f\nv = f()",
    # vllm/model_executor/layers/mhc.py:34-41 _has_aiter_mhc_fused (its import half; the arch half,
    # is_aiter_found_and_supported's CDNA >= 3, is a deploy_map expression over the gfx fact)
    "aiter_mhc_fused_post_pre": ("try:\n    from aiter.ops.mhc import mhc_fused_post_pre\n"
                                 "    v = callable(mhc_fused_post_pre)\nexcept Exception:\n    v = False"),
    # vllm/model_executor/layers/mhc.py:44-59 _aiter_mhc_op_accepts_norm('mhc_fused_post_pre') (its import /
    # signature half; HAS_AITER_MHC_FUSED_NORM, mhc.py:73): aiter's fused op (or its _fake) takes norm_weight and
    # norm_eps. forward_hip runs the aiter fused kernel with a folded norm only when it holds (mhc.py:79-92, 839-842)
    "aiter_mhc_fused_post_pre_norm": (
        "import inspect\nv = False\ntry:\n    from aiter.ops import mhc as m\n"
        "    for n in ('mhc_fused_post_pre', 'mhc_fused_post_pre_fake'):\n"
        "        op = getattr(m, n, None)\n        if op is None:\n            continue\n"
        "        p = inspect.signature(op).parameters\n"
        "        if 'norm_weight' in p and 'norm_eps' in p:\n            v = True\n            break\n"
        "except (AttributeError, ImportError, TypeError, ValueError):\n    pass"),
}
# the packages (besides the framework) whose installed code each probe reads: a probe is read only when the
# drafting image IS the Freeze image (image digest), since these are versioned apart from vllm
IMAGE_PROBE_PACKAGES = {
    "triton_kernels_version": ("triton_kernels",),
    "aiter_mhc_fused_post_pre": ("aiter",),
    "aiter_mhc_fused_post_pre_norm": ("aiter",),
}
# where the workflow passes the image digest (roles/layer_extractor.md: IMAGE_DIGEST -> freeze_plan --image-digest
# -> meta.framework.image_digest); the drafting image reports its own the same way
IMAGE_DIGEST_ENV = "IMAGE_DIGEST"
_IMAGE_PROBE_CACHE = {}


def _installed_version(dist):
    try:
        from importlib import metadata
        return metadata.version(dist)
    except Exception:
        return None


def image_probe(key, facts):
    """``(value, problem)`` of the image probe ``key`` (:data:`IMAGE_PROBES`). Read only when the drafting
    image is the one Freeze captured with: installed ``vllm`` version == meta.framework.version AND the drafting
    image's digest (env ``IMAGE_DIGEST``) == meta.framework.image_digest -- the probed packages (aiter,
    triton_kernels: :data:`IMAGE_PROBE_PACKAGES`) are versioned apart from vllm, and Freeze records no version of
    them, so only the digest pins them. Otherwise None with the reason (the input is then reported missing) --
    never the drafting image's value for another image."""
    if key not in IMAGE_PROBES:
        return None, f"unknown image probe {key!r}"
    fw = ((facts.get("meta") or {}).get("framework") or {})
    want, have = fw.get("version"), _installed_version(fw.get("name") or "vllm")
    if not want or have != want:
        return None, (f"image probe {key}: the drafting image's {fw.get('name') or 'vllm'} {have!r} is not the "
                      f"Freeze image's {want!r}")
    dwant, dhave = fw.get("image_digest") or "", os.environ.get(IMAGE_DIGEST_ENV) or ""
    if not dwant or dhave != dwant:
        pk = ", ".join(IMAGE_PROBE_PACKAGES.get(key) or ()) or "its packages"
        return None, (f"image probe {key}: reads {pk}, which Freeze records no version of; the drafting image's "
                      f"digest ({IMAGE_DIGEST_ENV}={dhave or 'unset'}) is not the Freeze image's "
                      f"(meta.framework.image_digest={dwant or 'not recorded'})")
    if key not in _IMAGE_PROBE_CACHE:
        import subprocess
        code = IMAGE_PROBES[key] + "\nimport json\nprint('IMAGE_PROBE=' + json.dumps(v))\n"
        env = dict(os.environ, HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
        try:
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                               env=env, cwd=tempfile.gettempdir())
            line = [ln for ln in r.stdout.splitlines() if ln.startswith("IMAGE_PROBE=")]
            _IMAGE_PROBE_CACHE[key] = (json.loads(line[-1][len("IMAGE_PROBE="):]), None) if line else (
                None, f"image probe {key} printed no value (rc {r.returncode}: {r.stderr.strip()[-300:]})")
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            _IMAGE_PROBE_CACHE[key] = (None, f"image probe {key}: {e}")
    return _IMAGE_PROBE_CACHE[key]


def deploy_value(spec, facts, tmpl, deploy, stage=None):
    """``(value, problem)`` of one ``deploy_map`` rule. ``value`` is ``_OMIT`` when the fact is a
    framework default left to the table's own default, None (with the reason) when not recorded."""
    src = spec.get("from")
    if spec.get("name_fact"):
        # OT-A1: the Freeze index entry of the tensor a collect_facts key names (e.g. shared_gate_up_scale: a
        # block scale a post-load repack moved onto another module), not a suffix under a weight role
        name = facts.get(spec["name_fact"])
        if not name:
            return None, f"fact {spec['name_fact']!r} names no tensor"
        if src == "tensor_leaf":
            return str(name).rsplit(".", 1)[-1], None
        entry = (facts.get("weight_index") or {}).get(name)
        if entry is None:
            return None, f"{name} is not in the Freeze weight index"
        if src == "weight_shape":
            shape = _shape_of(entry)
            return (list(shape), None) if shape is not None else (None, f"{name} has no shape in the weight index")
        if src == "weight_dtype":
            return _fmt_name(_dtype_of(entry)), None
        if src == "weight_stride":
            stride, how = weight_stride(facts, name)
            return (stride, None) if stride is not None else (None, f"{name}: no stride (stride_source {how})")
        return None, f"name_fact with source {src!r} is not supported"
    if src == "tensor_leaf":
        return None, "tensor_leaf needs name_fact"
    if src == "weight_attr":
        # OT-A1 R4: an attribute the loaded tensor carries (e.g. aiter's is_shuffled), as Freeze recorded it
        attrs = facts.get("tensor_attrs")
        if not isinstance(attrs, dict) or spec["attr"] not in attrs:
            return None, (f"Freeze did not record the tensor attribute {spec['attr']!r} (the weight index "
                          f"predates tensor_attrs, or no tensor of the layer carries it)")
        role = spec.get("role", "")
        if role.startswith("$"):
            role = (tmpl or {}).get(role[1:])
        name = role_tensor(facts, role, spec.get("tensor") or ["weight"]) if role else None
        if not name:
            return None, f"no tensor {spec.get('tensor')} of role {role!r} in the Freeze weight index"
        return (attrs[spec["attr"]] or {}).get(name, spec.get("absent", False)), None
    if src == "capture_arg":
        return _capture_arg(spec, facts)
    if src == "image_probe":
        return image_probe(spec["key"], facts)
    if src == "stage":
        # the stage's own structure: n_inputs / n_outputs / input_names / output_names
        st = stage or {}
        v = {"n_inputs": len(st.get("inputs") or []), "n_outputs": len(st.get("outputs") or []),
             "input_names": [x.get("name") for x in st.get("inputs") or []],
             "output_names": [x.get("name") for x in st.get("outputs") or []],
             # M4: each port's op_spec role ('' when unmarked, e.g. "addend") and dtype
             "input_roles": [x.get("role") or "" for x in st.get("inputs") or []],
             "input_dtypes": [x.get("dtype") for x in st.get("inputs") or []],
             "input_ranks": [len([d for d in str(x.get("shape") or "").strip("[] ").split(",") if d.strip()])
                             for x in st.get("inputs") or []],
             "output_dtypes": [x.get("dtype") for x in st.get("outputs") or []],
             # V6: the stage's weight tensors and the weight role each one is (contract_aliases.role_of;
             # '' when no role names it)
             "weights": [str(w) for w in st.get("weights") or []],
             "weight_roles": [CA.role_of(str(w)) or "" for w in st.get("weights") or []]}.get(spec["key"])
        return (v, None) if v is not None else (None, f"unknown stage key {spec['key']!r}")
    if src == "fact":
        v = facts.get(spec["key"])
        return (v, None) if v is not None else (None, f"Freeze did not record fact {spec['key']!r}")
    if src == "golden":
        v = (facts.get("golden") or {}).get(spec["key"])
        return (v, None) if v is not None else (
            None, f"the golden capture's compilation state {spec['key']!r} is not recorded "
                  f"(no compilation_config line in the capture server.log, no regime.engine.enforce_eager)")
    if src == "env":
        env = facts.get("env") or {}
        if spec["key"] not in env:
            return _OMIT, None
        try:
            return _parse_env(env[spec["key"]], spec.get("type", "str")), None
        except (TypeError, ValueError):
            return None, f"env {spec['key']}={env[spec['key']]!r} is not a {spec.get('type')}"
    if src == "config":
        v = facts.get("cfg") or {}
        for part in spec["key"].split("."):
            if not isinstance(v, dict) or part not in v:
                # ``absent``: the value the model code uses when the field is missing (cited in
                # ``absent_source``), like model_kw's; ``null_ok`` rules state None for a missing field
                if "absent" in spec:
                    return spec["absent"], None
                return (None, None) if spec.get("null_ok") else (_OMIT, None)
            v = v[part]
        if "index" in spec:
            if not isinstance(v, list) or len(v) <= int(spec["index"]):
                return None, f"config {spec['key']} = {v!r} has no entry {spec['index']}"
            v = v[int(spec["index"])]
        return v, None
    if src == "deploy":
        return (deploy[spec["key"]], None) if spec["key"] in deploy else (_OMIT, None)
    if src in ("weight_shape", "weight_dtype", "weight_stride", "weight_present", "weight_contiguous",
               "model_attr_class"):
        role = spec.get("role", "")
        if role.startswith("$"):
            role = (tmpl or {}).get(role[1:])
        if not role:
            return None, f"the recipe template names no {spec.get('role')!r} weight role"
        if src == "model_attr_class":
            name = role_tensor(facts, role, ["weight"])
            attr = (name[:-7] if name and name.endswith(".weight") else role)
            v = MS.attr_class(facts.get("model_src"), attr)
            return (v, None) if v else (None, f"no `self.{attr} = <Class>(...)` in the layer's model source")
        name = role_tensor(facts, role, spec.get("tensor") or ["weight"])
        if src == "weight_present":
            return bool(name), None
        if not name:
            return (_OMIT, None) if spec.get("optional", src == "weight_dtype") else (
                None, f"no tensor {spec.get('tensor')} of role {role!r} in the Freeze weight index")
        entry = (facts.get("weight_index") or {}).get(name)
        if src == "weight_dtype":
            return _fmt_name(_dtype_of(entry)), None
        if src == "weight_shape":
            shape = _shape_of(entry)
            if shape is None:
                return None, f"{name} has no shape in the weight index"
            return (int(shape[int(spec["dim"])]) if "dim" in spec else list(shape)), None
        stride, how = weight_stride(facts, name)
        if stride is None:
            return None, (f"{name}: no stride in the weight index and none readable from rank0.pt "
                          f"(stride_source {how})")
        if src == "weight_contiguous":
            shape = _shape_of(entry)
            return (_contiguous(shape, stride) if shape else None), (None if shape else f"{name} has no shape")
        return stride, None
    if src == "model_sub_attr_class":
        # the class a decoder-layer submodule assigns to one of its attributes: e.g. the MLP's act_fn,
        # with the submodule named by a template field ($act = "mlp" -> mlp's class -> <Class>.act_fn)
        sub = spec.get("module", "")
        if sub.startswith("$"):
            sub = (tmpl or {}).get(sub[1:])
            if not sub:
                return _OMIT, None          # the stage does not carry that module (no epilogue)
        cls = _module_class(facts, sub) if "." in sub else MS.attr_class(facts.get("model_src"), sub)
        if spec.get("all"):
            # OT-A1 R5: every class the attribute is assigned (both arms of an if / else), as a list
            v = (MS.attr_classes(facts.get("model_src"), f"{cls}.{spec['attr']}") or None) if cls else None
            return (v, None) if v else (None, f"no `self.{spec['attr']} = <Class>(...)` in the layer's {sub} module source")
        v = ((facts.get("model_src") or {}).get("attrs") or {}).get(f"{cls}.{spec['attr']}") if cls else None
        return (v, None) if v else (None, f"no `self.{spec['attr']} = <Class>(...)` in the layer's {sub} module source")
    if src == "model_sub_ctor_kw":
        sub = spec.get("module", "")
        if sub.startswith("$"):
            sub = (tmpl or {}).get(sub[1:])
            if not sub:
                return _OMIT, None          # the stage does not carry that module (no epilogue)
        return _module_ctor_kw(spec, facts, sub)
    if src == "model_attr_kw":
        # M4: a constructor keyword of the module the decoder layer assigns to the attribute of `role`
        # (``self.<attr> = <Class>(..., kw=<literal | config.<field>>)``); anything else is not read
        role = spec.get("role", "")
        if role.startswith("$"):
            role = (tmpl or {}).get(role[1:])
        if not role:
            return None, f"the recipe template names no {spec.get('role')!r} weight role"
        name = role_tensor(facts, role, ["weight"])
        attr = name[:-7] if name and name.endswith(".weight") else role
        text = MS.attr_kwargs(facts.get("model_src"), attr).get(spec["kw"])
        if text is None:
            return None, f"`self.{attr} = <Class>(...)` passes no {spec['kw']!r} keyword in the layer's model source"
        try:
            return ast.literal_eval(text), None
        except (ValueError, SyntaxError):
            pass
        cfg = facts.get("cfg") or {}
        if text.startswith("config.") and text[7:].isidentifier() and text[7:] in cfg:
            return cfg[text[7:]], None
        return None, f"self.{attr}'s {spec['kw']}={text} is not a literal or a config field"
    if src == "model_kw":
        v = MS.kw(facts.get("model_src"), spec.get("call") or [], spec["kw"], absent=spec.get("absent"))
        return (v, None) if v is not None else (
            None, f"{spec['kw']!r} of {spec.get('call')} is not readable from the layer's model source")
    if src == "expr":
        env = {}
        for k, sub in (spec.get("bind") or {}).items():
            v, prob = deploy_value(sub, facts, tmpl, deploy, stage)
            if v is _OMIT:
                return _OMIT, None           # left to the table's default (e.g. no epilogue in this stage)
            if v is None and sub.get("null_ok"):
                env[k] = None                # V11: a bound fact the expression decides on when not recorded
                continue
            if v is None:
                return None, prob or f"{k} is not recorded"
            env[k] = v
        try:
            return BT.evaluate(spec["expr"], env), None
        except Exception as e:  # a rule that does not apply to these facts
            return None, f"{spec['expr']}: {e}"
    return None, f"unknown deploy_map source {src!r}"


def partial_resolve(table, op, deploy, want):
    """The op_params ``want`` of a table op that the given inputs already decide, even when other
    inputs are missing: defaults and derived rules evaluate as soon as what they read is known."""
    o = table["ops"][op]
    env = dict(deploy)
    rules = [(n, s["default"]) for n, s in (o.get("inputs") or {}).items() if n not in env and "default" in s]
    rules += list((o.get("derived") or {}).items())
    progress = True
    while progress:
        progress = False
        for n, r in list(rules):
            if BT.names(r) <= set(env):
                try:
                    env[n] = BT.evaluate(r, env)
                except Exception:
                    pass
                rules.remove((n, r))
                progress = True
    out = {}
    for n in want:
        spec = (o.get("op_params") or {}).get(n)
        if spec and BT.names(spec["expr"]) <= set(env):
            try:
                out[n] = BT.evaluate(spec["expr"], env)
            except Exception:
                pass
    return out


def mla_kv_write_decl(stage, facts, report):
    """``kv_write`` of an MLA attention stage (template mla_decode): the latent cache's format from the
    MLA table's rules over the Freeze facts and a numerics seed; ``layout`` stays null because
    stage_cases' slot layout ({page, head, pos, v_offset}, separate K / V) has no latent variant
    ([kv_lora | rope] per position, V = the latent prefix of K; REPORT_N1 requests). ``layout_hint``
    carries what the facts decide for the Contract."""
    # I4: the stage's own resolved template backend (e.g. a sparse MLA table), else the layer's MLA table
    st_t = stage.get("template") if isinstance(stage.get("template"), dict) else {}
    be_path = st_t.get("backend") or facts.get("mla_backend_path") or ""
    fw, _, be = be_path.rpartition("/")
    fw = fw or facts.get("framework") or "vllm"
    got = {}
    if be and CA.table_exists(fw, be, TABLES_ROOT):
        try:
            tmpl = {"op": "mla_decode", "backend": be_path,
                    "weight": ((stage.get("template") or {}).get("weight"))}
            rules = ((load_deploy_map().get("tables") or {}).get(be) or {}).get("mla_decode") or {}
            dep = {}
            for name, spec in rules.items():
                if name.startswith("_"):
                    continue
                v, _ = deploy_value(spec, facts, tmpl, dep, stage)
                if v is not _OMIT and v is not None:
                    dep[name] = v
            got = partial_resolve(BT.load(be, fw), "mla_decode", dep, ("kv_fmt", "kv_strides", "block_size"))
        except Exception as e:  # a table that cannot say: leave it to the Contract
            report.setdefault("resolve_errors", []).append(f"{stage.get('id')}: kv_write layout: {e}")
    fmt = got.get("kv_fmt") or ("fp8_e4m3fnuz" if str(facts.get("kv_cache_dtype") or "").startswith("fp8")
                                else "bf16")
    parts = [L.rounding(fmt, "latent / rope cache element")]
    if fmt.startswith("fp8"):
        parts.append(L.Bound(L.unit_roundoff("fp32"), ["kv_c / k_pe divided by the cache scale in fp32"]))
    hint = dict(got, latent=facts.get("mla_kv_lora_rank"), rope=facts.get("mla_rope_dim"))
    num = L.compose(*parts).as_tol(safety=2)
    st, lat, rope = got.get("kv_strides") or {}, hint.get("latent"), hint.get("rope")
    if (got.get("kv_fmt") and got.get("block_size") and isinstance(lat, int) and isinstance(rope, int)
            and all(isinstance(st.get(k), int) for k in ("page", "pos", "rope_offset")) and st["rope_offset"] == lat):
        # the current token's row is one contiguous [kv_lora | rope] run: stage_cases' slot layout with one
        # "head", K = latent | rope (qk = kv_lora + rope) and no separate V (v 0); STAGE_IO kv_ref returns
        # (cat(kv_c, k_pe) as [rows, 1, kv_lora + rope], None)
        lay = {"kv_strides": {"page": st["page"], "head": 0, "pos": st["pos"], "v_offset": 0},
               "kv_fmt": got["kv_fmt"], "kv_heads": 1, "qk": lat + rope, "v": 0, "block_size": int(got["block_size"])}
        return {"numerics": num, "layout": lay, "layout_hint": hint,
                "note": "MLA latent cache [blocks, block_size, kv_lora + rope]: K = latent | rope of the current token, no V"}
    report.setdefault("resolve_notes", []).append({
        "stage": stage.get("id"), "backend": be_path or facts.get("mla_backend_path"), "op": "kv_write",
        "missing": ["kv_write.layout"], "out_of_scope": [], "unverified": []})
    return {"numerics": num, "layout": None, "layout_hint": hint,
            "note": ("MLA latent cache: the facts do not give one contiguous [kv_lora | rope] row per position "
                     "(layout_hint); the Contract writes kv_write.layout")}


def state_write_decl(stage, facts, report):
    """``state_write`` of a recurrent-state stage (``kv: true`` with a ``state_write`` in the recipe):
    the state tensor's name from the recipe and a numerics seed from the state format when Freeze
    recorded it (the stored element's rounding); else a placeholder the Contract re-derives."""
    decl = dict(stage.get("state_write") or {})
    fmt = ((stage.get("template") or {}).get("op_params") or {}).get("state_fmt")
    if not fmt and facts.get("linear_state_dtype"):
        fmt = _fmt_name(facts["linear_state_dtype"])
    if fmt in ("fp32", "bf16"):
        decl.setdefault("numerics", L.compose(L.rounding(fmt, "recurrent state element stored")).as_tol(safety=2))
    else:
        decl.setdefault("numerics", {"tol": 0.5, "derivation": [
            "draft placeholder: the state dtype is not recorded by Freeze; re-derive from the template's "
            "state_tol (recurrence error + the state format's rounding)"]})
        report.setdefault("resolve_notes", []).append({
            "stage": stage.get("id"), "backend": (stage.get("template") or {}).get("backend"),
            "op": "state_write", "missing": ["state_write.numerics (state dtype)"], "out_of_scope": [],
            "unverified": []})
    return decl


def kv_write_decl(stage, facts, report, op=None):
    """``kv_write`` of a stage that writes the current token into the KV cache (``kv: true``): the
    cache layout from the attention backend table's own rules over the Freeze facts, and a numerics
    seed (the cache format's rounding of K / V and the fp32 scale divide). A layout the facts do not
    decide is left null and reported: the Contract fills it. ``op`` mla_decode: the latent cache
    (:func:`mla_kv_write_decl`)."""
    if op == "mla_decode":
        return mla_kv_write_decl(stage, facts, report)
    be = (facts.get("attn_backend_path") or "").split("/", 1)[-1]
    fwk = facts.get("framework") or "vllm"
    lay = None
    kv_fmt = None
    if be and CA.table_exists(fwk, be, TABLES_ROOT):
        try:
            table = BT.load(be, fwk)
            tmpl = {"op": "decode_attention", "backend": facts.get("attn_backend_path")}
            rules = ((load_deploy_map().get("tables") or {}).get(be) or {}).get("decode_attention") or {}
            dep = {}
            for name, spec in rules.items():
                if name.startswith("_"):
                    continue
                v, _ = deploy_value(spec, facts, tmpl, dep, stage)
                if v is not _OMIT and v is not None:
                    dep[name] = v
            got = partial_resolve(table, "decode_attention", dep, ("kv_fmt", "kv_strides", "block_size"))
            kv_fmt = got.get("kv_fmt")
            if all(k in got for k in ("kv_fmt", "kv_strides", "block_size")) and facts.get("nkv") \
                    and facts.get("hd") and facts.get("vhd"):
                st = dict(got["kv_strides"])
                # v_page marks V in its own allocation; without it v_pos is the x-packed layout's V stride
                vst = {k[2:]: st.pop(k) for k in ("v_page", "v_head", "v_pos") if k in st} if "v_page" in st else {}
                lay = {"kv_strides": st, "kv_fmt": got["kv_fmt"], "kv_heads": int(facts["nkv"]),
                       "qk": int(facts["hd"]), "v": int(facts["vhd"]), "block_size": int(got["block_size"])}
                if vst:     # V in its own buffer (SGLang's token pool): stage_cases.KVSlotSplit
                    lay["v_strides"] = vst
        except Exception as e:  # a table that cannot say: leave it to the Contract
            report.setdefault("resolve_errors", []).append(f"{stage.get('id')}: kv_write layout: {e}")
    fmt = kv_fmt or ("fp8_e4m3fnuz" if str(facts.get("kv_cache_dtype") or "").startswith("fp8") else "bf16")
    parts = [L.rounding(fmt, "K / V cache element")]
    if fmt.startswith("fp8"):
        parts.append(L.Bound(L.unit_roundoff("fp32"), ["k / v divided by the cache scale in fp32"]))
    decl = {"numerics": L.compose(*parts).as_tol(safety=2), "layout": lay}
    if lay is None:
        decl["note"] = ("layout not decided by the Freeze facts: fill kv_strides / kv_fmt / kv_heads / qk / v / "
                        "block_size from the backend table and the captured cache")
        report.setdefault("resolve_notes", []).append({
            "stage": stage.get("id"), "backend": facts.get("attn_backend_path"), "op": "kv_write",
            "missing": ["kv_write.layout"], "out_of_scope": [], "unverified": []})
    return decl


_PKG_ALIASES = {"amd-aiter": "aiter"}


def source_roots():
    """``{package: installed dir}`` of the framework and kernel libraries the backend tables cite."""
    import importlib.util as U
    roots = {}
    for pkg in ("vllm", "sglang", "aiter", "aiter_meta"):
        try:
            spec = U.find_spec(pkg)
        except (ImportError, ValueError):
            spec = None
        if spec is not None and spec.submodule_search_locations:
            roots[pkg] = list(spec.submodule_search_locations)[0]
    return roots


def native_source_entry(e, roots):
    """One backend-table ``native_sources`` entry as the contract's ``native_sources.json`` wants it
    (``contract_stage.native_sources_problems``, ``stage_scaffold.native_authoring``): ``{file, symbol,
    what}`` with ``file`` an existing absolute path in the installed packages (the code that runs). The
    table cites ``file`` relative to the framework checkout (``vllm/...``, ``csrc/...``) or
    ``external`` as ``"<package> <version>:<path>[:<lines>]"``, and says what the source does in
    ``role``. Returns ``(entry, None)`` or ``(None, why)`` for a source that is not installed (vLLM's
    ``csrc/`` is compiled into the wheel)."""
    what = str(e.get("what") or e.get("role") or "").strip()
    symbol = str(e.get("symbol") or "").strip()
    if e.get("external"):
        head, _, rest = str(e["external"]).partition(":")
        pkg = head.split()[0] if head.split() else ""
        pkg = _PKG_ALIASES.get(pkg, pkg)
        rel, _, lines = rest.partition(":")
        base = pkg[:-len("_meta")] if pkg.endswith("_meta") else pkg
        pkgs = [p for p in dict.fromkeys((pkg, base, base + "_meta")) if p in roots]
        # relative to the package dir (a wheel), else to its source checkout (an editable install: aiter/..., csrc/...)
        cands = [os.path.join(roots[p], rel) for p in pkgs] + [os.path.join(os.path.dirname(roots[p]), rel) for p in pkgs]
        if lines:
            what = f"{what} (lines {lines})" if what else f"lines {lines}"
        cited = str(e["external"])
    else:
        rel = cited = str(e.get("file") or "")
        top = rel.split("/")[0]
        cands = [os.path.join(os.path.dirname(roots[top]), rel)] if top in roots else []
    for c in cands:
        if os.path.isfile(c):
            out = {"file": os.path.abspath(c), "symbol": symbol or os.path.basename(c),
                   "what": what or f"cited by the backend table as {cited}", "cited": cited}
            return out, None
    return None, f"{cited}: not in the installed packages ({', '.join(cands) or 'no root for it'})"


def native_specs(stage, facts):
    """The resolved ``{backend, op}`` native specs of a recipe stage, in order: ``native`` (one spec or, T6c,
    a list of specs: a stage that runs several backend ops), then ``native_ar``. T6c: the stage's
    ``native_fallback`` (a template-less knowledge op of the backend: native_sources, facts and the ``ref``
    block the ref emitter reads) stands in for ``native`` whenever it resolves (``$moe_knowledge_backend``
    set), and ``native`` otherwise. OT-A2 / A3: a backend whose knowledge table also carries template-rule
    ops (router_topk / moe_experts) resolves both; its native ops stay the knowledge ones (before, such a
    backend never resolved ``native``, so the fallback was used whenever it resolved -- the same rule)."""
    out = []
    for key in ("native", "native_ar"):
        spec = stage.get(key)
        if not spec:
            continue
        got = []
        if key == "native" and stage.get("native_fallback"):
            sp = _subst(deepcopy(stage["native_fallback"]), facts)
            if sp.get("backend") and sp.get("op") and not str(sp["backend"]).startswith("$"):
                got.append((key, sp["backend"], sp["op"]))
        if not got:
            for sp in (spec if isinstance(spec, list) else [spec]):
                sp = _subst(deepcopy(sp), facts)
                be, op = sp.get("backend"), sp.get("op")
                if be and op and not str(be).startswith("$"):
                    got.append((key, be, op))
        out += got
    return out


def _native_entries(stage, facts, report, roots=None):
    roots = source_roots() if roots is None else roots
    out = []
    for key, be, op in native_specs(stage, facts):
        try:
            table = BT.load(be, facts.get("framework") or "vllm")
            raw = BT.native_sources(table, op)
        except Exception as e:
            report.setdefault("native_source_errors", []).append(f"{stage.get('id')}.{key}: {e}")
            continue
        for e in raw:
            entry, why = native_source_entry(e, roots)
            if entry is not None:
                if facts.get("run_aliases"):
                    # W2: a run-local symbol rename of this entry's cited file (C/run_aliases.json symbol)
                    sym, applied = CI.alias_symbol(entry["symbol"], facts["run_aliases"], cited=entry.get("cited"),
                                                   file=entry.get("file"))
                    if applied:
                        entry["symbol"], entry["symbol_alias"] = sym, applied
                entry.update(framework=e.get("framework"), commit=e.get("commit"))
                out.append(entry)
                if e.get("symbol"):
                    _symbol_unresolved(stage.get("id"), "%s/%s:%s" % (*_table_key(be, facts.get("framework") or "vllm"), op),
                                       entry, report)
            else:
                report.setdefault("native_source_dropped", []).append(f"{stage.get('id')}.{key}: {why}")
    return out


def _symbol_unresolved(sid, table_op, entry, report):
    """W2: a ``why: symbol`` table_unresolved entry when the native_sources entry's symbol does not occur in its
    installed file (contract_stage.symbol_in_source's rule; read-only, the entry is kept as it is)."""
    try:
        with open(entry["file"], errors="replace") as fh:
            text = fh.read()
    except OSError:
        return
    e = CI.symbol_entry(sid, table_op, entry, text)
    if e is not None:
        CI.add_unresolved(report, e)


# Facts collect_facts always sets that facts built elsewhere (tests, older callers) may lack: the vLLM values.
FACT_DEFAULTS = {"framework": "vllm", "norm_backend": "ir_rms_norm", "norm_backend_path": "vllm/ir_rms_norm",
                 "ar_backend_table": "tp_all_reduce", "layer_input_owed": False, "ffn_output_owed": False}


# --- V1 version alignment: the backend tables a draft used against the framework / packages the Freeze ran.
VERSION_ACTION = ("run contract_stage.py fit-params (V2) on these stages before editing op_params by hand: every "
                  "op_param this table derived is unverified for this task's versions")


def _image_package(pkg):
    """``{"dist", "version", "commit"}`` of ``pkg`` in the drafting image (None: not installed); ``hip``: the
    HIP runtime version (what the tables cite as ``rocm-sdk``)."""
    if pkg == "hip":
        v = FW.hip_version()
        return {"dist": "hip", "version": v, "commit": ""} if v else None
    return FW.installed_package(pkg)


def task_packages(facts, needed):
    """The task side of each canonical package in ``needed``: ``{pkg: {"version", "commit", "dist", "source"}}``
    or ``{pkg: {"unknown": why}}``. In order: ``meta.framework.packages[pkg]`` (``{dist, version, commit}``,
    recorded by new Freezes; commit may be ''); else the drafting image, read only when it IS the Freeze image
    (the :func:`image_probe` rule: installed framework version == meta.framework.version and env
    ``IMAGE_DIGEST`` == meta.framework.image_digest); else unknown with the reason."""
    fw = ((facts.get("meta") or {}).get("framework") or {})
    recorded = fw.get("packages") if isinstance(fw.get("packages"), dict) else {}
    out, gate = {}, None
    for pkg in needed:
        rec = recorded.get(pkg)
        if isinstance(rec, dict) and (rec.get("version") or rec.get("commit")):
            out[pkg] = {"version": str(rec.get("version") or ""), "commit": str(rec.get("commit") or ""),
                        "dist": rec.get("dist"), "source": "meta.framework.packages"}
            continue
        if gate is None:
            name = fw.get("name") or "vllm"
            want, have = fw.get("version"), _installed_version(name)
            dwant, dhave = fw.get("image_digest") or "", os.environ.get(IMAGE_DIGEST_ENV) or ""
            if not want or have != want:
                gate = (f"the drafting image's {name} {have!r} is not the Freeze image's {want!r}")
            elif not dwant or dhave != dwant:
                gate = (f"the drafting image's digest ({IMAGE_DIGEST_ENV}={dhave or 'unset'}) is not the Freeze "
                        f"image's (meta.framework.image_digest={dwant or 'not recorded'})")
            else:
                gate = ""
        if gate:
            out[pkg] = {"unknown": f"Freeze recorded no {pkg} version (meta.framework.packages) and {gate}"}
            continue
        got = _image_package(pkg)
        out[pkg] = ({"version": str(got.get("version") or ""), "commit": str(got.get("commit") or ""),
                     "dist": got.get("dist"), "source": f"image {fw.get('image_digest')}"} if got else
                    {"unknown": f"{pkg} is not installed in the drafting (= Freeze) image"})
    return out


def _table_key(backend, fw0):
    """``(framework, table)`` of a backend path (``sglang/sgl_triton_decode`` or a bare name)."""
    b = str(backend or "")
    if "/" in b and b.split("/", 1)[0] in FW.REGISTRY:
        fw, be = b.split("/", 1)
        return fw, be
    return fw0, b


def _op_param_names(t, table=None, fw=None, be=None):
    """The op_params a table derives for stage template ``t``: the template's own (resolved) keys, else -- when
    the draft could not resolve it (``op_params`` ``{}``) -- every op_param the table's ``t["op"]`` declares (the
    architect's deploy or a scaffold re-resolve derives them later from that same table)."""
    names = list(t.get("op_params") or {})
    if names:
        return names
    if table is None:
        try:
            table = BT.load(be, fw)
        except Exception:
            return []
    return list((((table.get("ops") or {}).get(t.get("op")) or {}).get("op_params")) or {})


def tables_used(stages, facts, report):
    """The (table, op) pairs a draft rests on, merged and sorted: ``[{"table": "<fw>/<name>", "op", "stages",
    "uses", "fields"}]``. ``uses``: ``op_params`` (a stage template's: fields = every op_param, the table's when the
    draft resolved none, :func:`_op_param_names`), ``native_sources``
    (the stage's native specs, from the build report's ``ref_specs``), ``ar_round`` (the all-reduce table behind
    ``backends.ar_round_source``: the stages with an ``allreduce`` rounding), ``kv_write`` (the attention table
    behind a ``kv_write``'s format / layout). Only tables that exist are listed."""
    facts = dict(FACT_DEFAULTS, **facts)
    fw0 = facts.get("framework") or "vllm"
    order = ("op_params", "native_sources", "ar_round", "kv_write")
    acc = {}

    def add(fw, be, op, sid, use, fields):
        if not be or not op or "$" in be or not CA.table_exists(fw, be, TABLES_ROOT):
            return
        e = acc.setdefault((f"{fw}/{be}", op), {"table": f"{fw}/{be}", "op": op, "stages": [], "uses": [],
                                                "fields": []})
        if sid and sid not in e["stages"]:
            e["stages"].append(sid)
        if use not in e["uses"]:
            e["uses"].append(use)
        e["fields"] += [f for f in fields if f not in e["fields"]]

    for st in stages:
        t = st.get("template")
        if isinstance(t, dict) and t.get("backend") and t.get("op"):
            fw, be = _table_key(t["backend"], fw0)
            if CA.table_exists(fw, be, TABLES_ROOT):
                add(fw, be, t["op"], st.get("id"), "op_params", _op_param_names(t, fw=fw, be=be))
    for sid, spec in sorted((report.get("ref_specs") or {}).items()):
        for b, o in spec.get("native") or []:
            fw, be = _table_key(b, fw0)
            add(fw, be, o, sid, "native_sources", [])
    src = str((report.get("backends") or {}).get("ar_round_source") or facts.get("ar_round_source") or "")
    if src.startswith("backend_table") and facts.get("ar_backend_table"):
        fields = ["ar_round"] + (["ar_backend"] if src == "backend_table_derived" else [])
        ar_stages = [s.get("id") for s in stages if isinstance(s.get("allreduce"), dict) and "round" in s["allreduce"]]
        for sid in ar_stages or [None]:
            add(fw0, facts["ar_backend_table"], "all_reduce", sid, "ar_round", fields)
    for st in stages:
        kw = st.get("kv_write")
        if not isinstance(kw, dict):
            continue
        if "layout_hint" in kw:     # mla_kv_write_decl: the stage's own MLA table, else the layer's
            t = st.get("template") if isinstance(st.get("template"), dict) else {}
            path, op = t.get("backend") or facts.get("mla_backend_path") or "", "mla_decode"
        else:                       # kv_write_decl: the layer's attention table
            path, op = facts.get("attn_backend_path") or "", "decode_attention"
        if path:
            fw, be = _table_key(path, fw0)
            add(fw, be, op, st.get("id"), "kv_write",
                ["kv_write.kv_fmt"] + (["kv_write.layout"] if kw.get("layout") else []))
    out = sorted(acc.values(), key=lambda e: (e["table"], e["op"]))
    for e in out:
        e["uses"] = [u for u in order if u in e["uses"]]
    return out


def version_check(facts, stages, report):
    """V1 post-pass of :func:`build_stages` (``draft`` calls it right after): compare every table the draft used
    (:func:`tables_used`) with the Freeze's ``meta.framework`` (:func:`backend_table.alignment`). Returns the
    ``version_mismatch`` list (empty when all are aligned). Only when it is not empty: ``report`` gets
    ``version_mismatch``, and the ``resolve_notes`` of the stages whose template that table derived list every
    op_param as unverified (existing ones first) with ``version_mismatch: <table>`` and ``unverified_reason``
    (``source_read`` | ``version_mismatch`` per key); a stage without a note gets one. ``stages`` (op_params,
    resolve_ok), refs and native sources are never touched: an aligned draft is byte-identical."""
    used = tables_used(stages, facts, report)
    fw = ((facts.get("meta") or {}).get("framework") or {})
    fw0 = dict(FACT_DEFAULTS, **facts).get("framework") or "vllm"
    loaded, needed = {}, []
    for u in used:
        f, _, be = u["table"].partition("/")
        try:
            loaded[u["table"]] = BT.load(be, f)
        except Exception as e:  # a table that cannot be read cannot be compared either
            report.setdefault("resolve_errors", []).append(f"version_check: {u['table']}: {e}")
            continue
        for p in BT.op_versions(loaded[u["table"]], u["op"])["packages"]:
            if p["kind"] != "framework" and p["package"] not in needed:
                needed.append(p["package"])
    have = task_packages(facts, sorted(needed)) if needed else {}
    vm = []
    for u in used:
        table = loaded.get(u["table"])
        if table is None:
            continue
        a = BT.alignment(table, u["op"], fw, have)
        if a["aligned"]:
            continue
        vm.append(dict(u, framework=a["framework"], packages=a["packages"], not_compared=a["not_compared"],
                       reason="version_mismatch", action=VERSION_ACTION))
    if not vm:
        print(f"[contract_draft] VERSION_CHECK aligned ({len(used)} tables)", file=sys.stderr)
        return vm
    report["version_mismatch"] = vm
    notes = report.setdefault("resolve_notes", [])
    by_stage = {s.get("id"): s for s in stages}
    for e in vm:
        if "op_params" not in e["uses"]:
            continue
        for sid in e["stages"]:
            t = (by_stage.get(sid) or {}).get("template") or {}
            if not isinstance(t, dict) or _table_key(t.get("backend"), fw0) != tuple(e["table"].split("/", 1)) \
                    or t.get("op") != e["op"]:
                continue
            note = next((n for n in notes if n.get("stage") == sid and n.get("op") == e["op"]
                         and _table_key(n.get("backend"), fw0) == tuple(e["table"].split("/", 1))), None)
            if note is None:
                note = {"stage": sid, "backend": t.get("backend"), "op": e["op"], "missing": [], "out_of_scope": [],
                        "unverified": [], "missing_how": {}}
                notes.append(note)
            had = list(note.get("unverified") or [])
            note["unverified"] = had + [k for k in _op_param_names(t, loaded[e["table"]]) if k not in had]
            note["version_mismatch"] = e["table"]
            note["unverified_reason"] = {k: ("source_read" if k in had else "version_mismatch")
                                         for k in note["unverified"]}
    print(f"[contract_draft] VERSION_CHECK mismatch: "
          + "; ".join(f"{e['table']}:{e['op']} ({e['framework']['verdict']}"
                      + "".join(f", {p['package']} {p['verdict']}" for p in e["packages"] if p["verdict"] != "aligned")
                      + ")" for e in vm), file=sys.stderr)
    return vm


def _moe_unresolved(st, facts, report):
    """W2: the MoE template a recipe stage requests is dropped (no MoE backend table): ``why`` ``alias`` when a
    backend name was recorded (regime / log) but maps to no table, else ``log`` (a UT-lite task records no
    regime.moe_backend and no server.log; a framework may also log the selection below INFO)."""
    fw = facts.get("framework") or "vllm"
    t = st.get("template") or {}
    sym = str(t.get("backend") or "")
    raw = facts.get("moe_raw")
    CI.add_unresolved(report, CI.entry(
        st.get("id"), t.get("op"), sym or "$moe_backend_path",
        (_SYMBOLIC_BACKENDS_FW.get(fw) or {}).get(sym or "$moe_backend_path", ()), "alias" if raw else "log",
        {"moe_raw": raw, "regime_moe_backend": ((facts.get("meta") or {}).get("regime") or {}).get("moe_backend"),
         "backend_lines": len(facts.get("backend_lines") or []), "moe_backend_source": facts.get("moe_backend_source"),
         "rule": ("a recorded MoE backend name maps to no table" if raw else
                  "no meta.regime.moe_backend and no MoE backend line in the task's server.log")}))


def _template_unresolved(recipe, st, filled, facts, report, n_notes):
    """W2: after :func:`_fill_template`, a table_unresolved entry for a template request that ended without a
    usable table: the symbolic backend resolved to nothing (``log`` / ``alias``), the table file is missing
    (``alias``), the table reads weight tensors the layer does not hold under the role (``tensor``), or a structure
    fact selected the recipe variant whose table does not resolve while the layer also carries the other variant's
    structure (``structure``, :data:`contract_identify.STRUCTURE_PROBES`). Only records; the stage is unchanged.
    A recipe that pins another framework's table is not drift."""
    fw = facts.get("framework") or "vllm"
    req = st.get("template") or {}
    sym = str(req.get("backend") or "")
    sid = filled.get("id")
    notes = [n for n in report["resolve_notes"][n_notes:] if n.get("stage") == sid]
    t = filled.get("template")
    if t is None:
        resolved = str(_subst(sym, facts) or "")
        if sym.startswith("$") and (not resolved or "$" in resolved or resolved in (f"{fw}/", fw)):
            # the symbolic backend resolved to no table name: nothing recorded (log) or a name no map knows (alias)
            if any("pins a" in str(u) for n in notes for u in n.get("unverified") or []):
                return
            key = sym[1:-len("_backend_path")] + "_raw" if sym.endswith("_backend_path") else None
            raw = facts.get(key) if key else None
            CI.add_unresolved(report, CI.entry(
                sid, req.get("op"), sym, (_SYMBOLIC_BACKENDS_FW.get(fw) or {}).get(sym, ()),
                "alias" if raw else "log", {"resolved_to": resolved, (key or "raw"): raw,
                                            "backend_lines": len(facts.get("backend_lines") or []),
                                            "rule": ("a recorded backend name maps to no table" if raw else
                                                     "no backend name recorded (regime / server.log)")}))
            return
        for n in notes:
            miss = [str(m) for m in n.get("missing") or []]
            if any(m.startswith("table ") for m in miss):
                CI.add_unresolved(report, CI.entry(sid, n.get("op"), n.get("backend"), [], "alias",
                                                   {"missing": miss, "rule": "the mapped table file does not exist"}))
            elif any(m.startswith("weight tensor ") for m in miss):
                ranked = {}
                for m in miss:
                    role, _, alts = m[len("weight tensor "):].partition(":")
                    alts = alts.split("|") if alts else []
                    if alts:
                        ranked[m] = CI.tensor_candidates(facts, role, alts[0])[:5]
                roles = {k: v for k, v in (t or _subst(deepcopy(req), facts) or {}).items()
                         if isinstance(v, str) and k not in ("op", "backend")}
                CI.add_unresolved(report, CI.entry(
                    sid, n.get("op"), n.get("backend"),
                    sorted({r["path"] for rows in ranked.values() for r in rows}), "tensor",
                    {"missing": miss, "ranked": ranked, "roles": roles,
                     "rule": "the table reads tensors the Freeze weight index does not hold under the role"}))
        return
    if t.get("resolve_ok") is True:
        return
    for key in CI.when_keys(st.get("when")):
        probe = CI.STRUCTURE_PROBES.get(key)
        got = probe(facts) if probe else None
        if not got:
            continue
        alt_facts = dict(facts, **got[0])
        sib = next((x for x in recipe.get("stages") or [] if x is not st and x.get("id") == st.get("id")
                    and x.get("template") and _when(alt_facts, x.get("when") or [])
                    and not (x.get("unless") and _when(alt_facts, x["unless"]))), None)
        if sib is None:
            continue
        sf = _subst(deepcopy(sib), alt_facts)
        scratch = {"resolve_notes": [], "resolve_errors": []}
        at = _fill_template(sf, alt_facts, scratch)
        if at is None:
            continue
        an = next((n for n in scratch["resolve_notes"] if n.get("stage") == sid), {})
        CI.add_unresolved(report, CI.entry(
            sid, t.get("op"), at.get("backend"), [t.get("backend"), at.get("backend")], "structure",
            {"fact": key, "value": facts.get(key), "probe": got[1], "override": got[0],
             "selected": {"backend": t.get("backend"), "resolve_ok": t.get("resolve_ok")},
             "alternative": {"backend": at.get("backend"), "resolve_ok": at.get("resolve_ok"),
                             "missing": an.get("missing"), "out_of_scope": an.get("out_of_scope")},
             "rule": "the structure fact selected a variant whose table does not resolve; the layer also carries "
                     "the other variant's structure"}))


def build_stages(facts) -> tuple[list, list, dict]:
    facts = dict(FACT_DEFAULTS, **facts)
    report = {"recipes": [], "skipped": [], "resolve_notes": [], "resolve_errors": [],
              "native_source_errors": [], "problems": [],
              "backends": {
                  "moe_raw": facts.get("moe_raw"), "moe_table": facts.get("moe_backend") or None,
                  "attn_raw": facts.get("attn_raw"), "attn_table": facts.get("attn_backend_path") or None,
                  "ar": facts.get("ar_backend") or None,
                  "ar_log_first": facts.get("ar_log_first"),
                  "ar_round": facts.get("ar_round"), "ar_round_source": facts.get("ar_round_source"),
                  "unresolved": facts.get("backend_unresolved") or [],
              }}
    stages, checks = [], []
    for recipe in sorted(list_recipes(), key=lambda r: r.get("order", 100)):
        if not recipe_for_framework(recipe, facts.get("framework") or "vllm"):
            report["skipped"].append({"id": recipe["id"],
                                      "reason": f"recipe is for {recipe.get('frameworks')}, not {facts.get('framework')}"})
            continue
        why = recipe_skip_reason(recipe, facts)
        if why:
            if recipe.get("skip_report") != "partial" or _partly_matches(recipe, facts):
                report["skipped"].append({"id": recipe["id"], "reason": why})
            continue
        rid = recipe["id"]
        # mutual exclusion among MLP / attention families
        if rid == "dense_mlp" and (facts.get("is_moe") or facts.get("is_split_mlp")):
            report["skipped"].append({"id": rid, "reason": "layer is MoE or split gate/up MLP"})
            continue
        if rid == "dense_mlp_split" and (facts.get("is_moe") or facts.get("is_dense_mlp")):
            report["skipped"].append({"id": rid, "reason": "layer is MoE or fused gate_up MLP"})
            continue
        if rid == "moe_routed" and (facts.get("is_dense_mlp") or facts.get("is_split_mlp")):
            report["skipped"].append({"id": rid, "reason": "layer is dense MLP"})
            continue
        if rid == "attn_qkv_paged" and facts.get("is_mla"):
            report["skipped"].append({"id": rid, "reason": "layer looks like MLA; use attn_mla"})
            continue
        if rid == "attn_mla" and not facts.get("is_mla"):
            report["skipped"].append({"id": rid, "reason": "not MLA"})
            continue
        report["recipes"].append(rid)
        for st in recipe.get("stages") or []:
            when = st.get("when")
            if when and not _when(facts, when):
                continue
            unless = st.get("unless")
            if unless and _when(facts, unless):
                continue
            # MoE template stages need a resolved backend table
            req, moe_dropped = (st.get("template") if isinstance(st.get("template"), dict) else None), False
            if st.get("template") and (st.get("template") or {}).get("op") in ("router_topk", "moe_experts"):
                if not facts.get("moe_backend"):
                    _moe_unresolved(st, facts, report)
                    moe_dropped = True
                    st = deepcopy(st)
                    st["template"] = None
                    st["note"] = ((st.get("note") or "") +
                                  " draft: moe_backend not mapped to a backends table; template omitted.").strip()
            filled = _subst(deepcopy(st), facts)
            filled["weights"] = CA.expand_weight_list(filled.get("weights") or [], facts.get("all_names") or [])
            n_notes = len(report["resolve_notes"])
            filled["template"] = _fill_template(filled, facts, report)
            if req and not moe_dropped:
                _template_unresolved(recipe, st, filled, facts, report, n_notes)
            _table_port_dtypes(filled, report)
            if filled.get("kv") and isinstance(filled.get("kv_write_skip"), str) and filled["kv_write_skip"].strip():
                # T6c: the recipe says why no kv_write form can declare this call's writes (several caches,
                # packed records, entry-unit caches); contract_stage keeps the reason (kv_write_keep_problems)
                pass
            elif filled.get("kv") and "state_write" in filled:
                # a recurrent-state stage writes its state in place (not a paged KV slot)
                filled["state_write"] = state_write_decl(filled, facts, report)
            elif filled.get("kv") and "kv_write" not in filled:
                # a stage on the KV cache writes the current token: judged on what it wrote (stage_cases)
                filled["kv_write"] = kv_write_decl(filled, facts, report,
                                                   op=(st.get("template") or {}).get("op"))
            if not filled["template"]:
                refs = list(filled.get("reference_templates") or [])
                nat = st.get("native")
                nop = (st.get("template") or {}).get("op") or (
                    (nat[0] if nat else {}) if isinstance(nat, list) else (nat or {})).get("op")
                if nop and nop not in refs and os.path.isdir(os.path.join(OP_TEMPLATES, nop)):
                    refs.insert(0, nop)
                if refs:
                    filled["reference_templates"] = refs
            if st.get("ref_helpers") is not None:
                # T6c: what the generic stub ref_stages.py says for this stage (draft_report only)
                report.setdefault("stub_notes", {})[filled["id"]] = {
                    "native": [f"{b}:{o}" for _, b, o in native_specs(st, facts)],
                    "helpers": list(st.get("ref_helpers") or []),
                    "ref_note": _subst(st.get("ref_note") or "", facts)}
            if filled.pop("drop_absent_scales", False):
                # I4: a stage listing its weight's block scale keeps it only when the loaded layer holds it
                # (an unquantised checkpoint has none); only recipes that ask for it (stage flag)
                have = set(facts.get("all_names") or [])
                filled["weights"] = [w for w in filled.get("weights") or []
                                     if "scale" not in str(w).rsplit(".", 1)[-1] or w in have]
            # O2: what contract_ref_emit reads per stage (draft pops it: not part of draft_report.json)
            report.setdefault("ref_specs", {})[filled["id"]] = {
                "recipe": rid, "native": [[b, o] for _, b, o in native_specs(st, facts)],
                "ref_weights": _subst(deepcopy(st.get("ref_weights") or {}), facts)}
            # drop internal draft keys from stages.json
            for k in ("when", "unless", "ref", "native", "native_ar", "native_fallback", "ref_helpers", "ref_note",
                      "ref_weights"):
                filled.pop(k, None)
            # drop empty scale weight if unquantized
            if filled.get("id") in ("qkv_proj", "gate_up", "gate_proj", "up_proj", "down_ar", "shared_experts"):
                w = filled.get("weights") or []
                if filled["id"] == "qkv_proj" and "fp8" not in facts["qkv_dtype"]:
                    filled["weights"] = [x for x in w if "scale" not in x]
                if filled["id"] in ("gate_up", "gate_proj", "up_proj", "down_ar", "shared_experts") \
                        and "fp8" not in facts["mlp_weight_dtype"]:
                    filled["weights"] = [x for x in w if "scale" not in x]
            if filled.get("id") in ("shared_gate_up", "shared_down") \
                    and "fp8" not in (facts.get("shared_weight_dtype") or ""):
                # the shared expert's own weight format (V9 linear stages)
                filled["weights"] = [x for x in filled.get("weights") or [] if "scale" not in x]
            # placeholder numerics — agent must re-derive; seed with a loose envelope
            filled.setdefault("numerics", {
                "tol": 0.5,
                "derivation": ["draft placeholder: re-derive with ref_stage_lib bounds before finish"],
            })
            stages.append(filled)
        for ch in recipe.get("checks") or []:
            when = ch.get("when")
            if when and not _when(facts, when):
                continue
            checks.append(_subst(deepcopy(ch), facts))
    if not stages:
        report["problems"].append("no recipe matched; author stages.json / ref_stages.py from scratch")
    _sync_port_dtypes(stages, report)
    return stages, checks, report


def _table_port_dtypes(stage, report):
    """Output dtypes the resolved backend table fixes: the router's routing weights come out of the
    backend in ``weight_out_fmt`` (vLLM's unquantized / aiter fp8 MoE: fp32 whatever the logits are;
    the aiter w4a16 monolithic call: the logits dtype), not necessarily in the recipe's placeholder."""
    t = stage.get("template") or {}
    if not isinstance(t, dict) or t.get("op") != "router_topk":
        return
    wo = (t.get("op_params") or {}).get("weight_out_fmt")
    if not isinstance(wo, str) or not wo:
        return
    for o in stage.get("outputs") or []:
        if o.get("name") == "topk_weights" and o.get("dtype") != wo:
            report.setdefault("dtype_notes", []).append(
                f"{stage.get('id')}.topk_weights: {o.get('dtype')} -> {wo} (backend table weight_out_fmt)")
            o["dtype"] = wo


def _sync_port_dtypes(stages, report):
    """An input reads the nearest earlier output of the same name (role step 2: port names are the data
    flow), so it has that output's dtype."""
    for i, st in enumerate(stages):
        for x in st.get("inputs") or []:
            prod = next((o for s in reversed(stages[:i]) for o in s.get("outputs") or []
                         if o.get("name") == x.get("name")), None)
            if prod is not None and prod.get("dtype") and x.get("dtype") != prod.get("dtype"):
                report.setdefault("dtype_notes", []).append(
                    f"{st.get('id')}.{x.get('name')}: {x.get('dtype')} -> {prod.get('dtype')} (its producer's dtype)")
                x["dtype"] = prod["dtype"]


def build_native_sources(stages, facts, report):
    # rebuild from recipes to keep native keys
    ns = {}
    facts = dict(FACT_DEFAULTS, **facts)
    roots = source_roots()
    # re-walk recipes for native specs
    for recipe in list_recipes():
        if recipe["id"] not in report.get("recipes", []):
            continue
        for st in recipe.get("stages") or []:
            when = st.get("when")
            if when and not _when(facts, when):
                continue
            unless = st.get("unless")
            if unless and _when(facts, unless):
                continue
            sid = _subst(st.get("id"), facts)
            entries = _native_entries(st, facts, report, roots)
            if entries:
                ns[sid] = entries
    return ns


def _bound_seed(kind, facts):
    """Loose but structured seed ``{tol, derivation}`` for stages.json numerics."""
    h = max(facts["hidden"], 1)
    if kind == "rmsnorm":
        return L.rmsnorm_bound(h, "bf16").as_tol(safety=2)
    if kind == "fp8_linear":
        return L.compose(L.gemm_bound(h, "fp8_e4m3fnuz", "bf16"),
                         L.rounding("fp8_e4m3fnuz", "act quant")).as_tol(safety=2)
    if kind == "bf16_linear":
        return L.gemm_bound(h, "bf16", "bf16").as_tol(safety=2)
    if kind == "attn":
        return L.compose(L.rounding("fp8_e4m3fnuz", "kv"),
                         L.rounding("bf16", "attn out")).as_tol(safety=2)
    if kind == "rope":
        return L.compose(L.rounding("bf16", "rope"), L.rounding("bf16", "rope"),
                         L.rounding("bf16", "rope")).as_tol(safety=2)
    return {"tol": 0.5, "derivation": ["draft placeholder"]}


def refine_numerics(stages, facts):
    for st in stages:
        sid = st["id"]
        if sid in ("input_norm", "post_norm", "input_layernorm", "post_attention_layernorm"):
            st["numerics"] = _bound_seed("rmsnorm", facts)
        elif sid in ("qkv_proj", "gate_up", "down_ar") and "fp8" in (
                facts["qkv_dtype"] if sid == "qkv_proj" else facts["mlp_weight_dtype"]):
            st["numerics"] = _bound_seed("fp8_linear", facts)
        elif sid in ("o_proj_ar", "gate_up", "down_ar", "qkv_proj"):
            st["numerics"] = _bound_seed("bf16_linear", facts)
        elif sid == "attn":
            st["numerics"] = _bound_seed("attn", facts)
        elif sid == "qk_rope":
            st["numerics"] = _bound_seed("rope", facts)
    return stages


def _captured_boundary(facts, role):
    """The captured boundary name of a recipe check's boundary role (its first alias that Freeze captured)."""
    captured = list((facts.get("meta") or {}).get("stage_boundaries_captured") or []) \
        + list(facts.get("boundary_calls") or {})
    want = [CA._norm(a) for a in CA.BOUNDARY_ALIASES.get(role, (role,))]
    for a in want:
        hit = next((b for b in captured if CA._norm(b) == a), None)
        if hit:
            return hit
    return role


def _layer_output_names(facts):
    """Names of the layer call's outputs: the Freeze io record's output args (``meta.io``), else out<k>."""
    io = (facts.get("meta") or {}).get("io") or {}
    args = {a.get("index"): a.get("name") for a in io.get("args") or [] if isinstance(a, dict)}
    names = [args.get(o.get("arg")) for o in io.get("outputs") or [] if isinstance(o, dict)]
    n = facts.get("layer_out_arity")
    if names and all(isinstance(x, str) and x for x in names) and (n is None or len(names) == n):
        return names
    return [f"out{k}" for k in range(n or 0)]


def _port(p):
    return f"{p.get('name')} {p.get('shape')} {p.get('dtype')}"


def _stub_index_sets(F) -> dict:
    """meta.index_sets of the task (layer_capture.index_set_declaration via freeze_layer): {} without."""
    task = F.get("task") or ""
    meta = _json(os.path.join(task, "meta.json"), {}) if task else {}
    isets = (meta or {}).get("index_sets") or {}
    return {k: v for k, v in sorted(isets.items()) if isinstance(v, dict)}


def _index_set_owners(isets, stages) -> dict:
    """{buffer: [stage ids]}: the stage(s) whose weights share the longest dotted module prefix with one of
    the buffer's writer modules (the stage that runs the writer)."""
    out = {}
    for name, d in isets.items():
        best, ids = 0, []
        for st in stages:
            for w in d.get("writers") or []:
                wp = str(w).split(".")
                for t in st.get("weights") or []:
                    tp = str(t).split(".")
                    k = 0
                    while k < min(len(wp), len(tp) - 1) and wp[k] == tp[k]:
                        k += 1
                    if k > best:
                        best, ids = k, [st["id"]]
                    elif k == best and k and st["id"] not in ids:
                        ids.append(st["id"])
        out[name] = ids if best else []
    return out


def emit_stub_ref_stages(facts, stages, checks, notes=None) -> str:
    """T6c (c1.9): the generic ref_stages.py of a cut the GQA / MoE seed does not describe (no ``qkv_proj``
    stage): constants from the facts, one ``def <stage>(<inputs>, W)`` per drafted stage that raises
    NotImplementedError naming its native op(s) and the ``ref_stage_lib`` helpers to compose, CHECKS from
    the recipes' checks (``S.boundary(r, i, <captured name>, call=<call>)``) and a LAYER over the captured
    output arity. Every function raises until the architect writes it: check-refs reports each one.

    O2: when ``facts["_ref_specs"]`` (the recipe specs ``draft`` passes) gives a stage a family emitter of
    ``contract_ref_emit`` with complete facts, that stage is drafted runnable (float64 function, STAGE_IO,
    derived numerics) and the rest of the file is assembled around it (``contract_ref_emit.emit``); stages
    without one stay the stubs below, their gap in the docstring and ``facts["_ref_emit_report"]``. With no
    runnable stage the text is the stub file exactly as before."""
    F = facts
    notes = notes or {}
    summary = _reference_summary(F.get("task") or "")
    bouts = ((summary.get("first_step") or {}).get("boundaries") or {})
    kv_ids = {s["id"] for s in stages if s.get("kv")}
    isets = _stub_index_sets(F)
    iset_owner = _index_set_owners(isets, stages)

    def header(runnable=None):
        L_ = []
        if runnable is None:
            L_.append('"""DRAFT ref_stages.py (stub) from contract_stage.py draft, recipes %s.' % (F.get("_recipes") or []))
            L_.append("")
            L_.append("No float64 seed describes this cut: every stage function below raises NotImplementedError and says")
            L_.append("which native op(s) to read (native_sources.json) and which ref_stage_lib helpers to compose. Write")
            L_.append("each stage in float64, then CHECKS and LAYER, until check-refs passes. Re-derive every numerics.")
        else:
            stubs = [s["id"] for s in stages if s["id"] not in runnable]
            L_.append('"""DRAFT ref_stages.py (runnable draft) from contract_stage.py draft, recipes %s.'
                      % (F.get("_recipes") or []))
            L_.append("")
            L_ += textwrap.wrap(
                f"Runnable float64 stages composed of ref_stage_lib helpers from the recipes, the facts and the "
                f"backend tables' ref parameters: {runnable}. Run check-refs first; a stage that passes is reviewed "
                f"(read its native sources, check every rounding point and the numerics derivation in stages.json), "
                f"a failing one is fixed. "
                + (f"Stubs that still raise NotImplementedError (write them, then CHECKS / LAYER around them): "
                   f"{stubs}." if stubs else "No stub left: CHECKS, LAYER and STAGE_IO are drafted too.")
                + " Report in the notes which stages you changed from this draft and why.", 104)
        L_.append('"""')
        L_ += ["from __future__ import annotations", "import json, os", "import torch", "import ref_stage_lib as L"]
        if kv_ids:
            L_.append("import layer_capture as LC  # kv_entries: a step's cache records, several-cache and legacy alike")
        L_.append("")
        consts = [("HIDDEN", F.get("hidden")), ("TP", F.get("tp")), ("EPS", F.get("eps")), ("AR_ROUND", F.get("ar_round")),
                  ("NH", F.get("nh")), ("HD", F.get("hd")), ("ROPE_DIM", F.get("rope_dim") or None),
                  ("HC_MULT", F.get("hc_mult")), ("HC_SINKHORN_ITERS", F.get("hc_sinkhorn_iters")),
                  ("HC_EPS", F.get("hc_eps")), ("COMPRESS_RATIO", F.get("compress_ratio")),
                  ("INDEX_TOPK", F.get("index_topk"))]
        if any(s["id"] in ("router", "experts_ar") for s in stages):
            consts += [("N_EXPERTS", F.get("n_experts")), ("TOPK", F.get("topk")), ("MOE_INTER", F.get("moe_inter_per_rank")),
                       ("ROUTER_SCORING", F.get("router_scoring")), ("NORM_TOPK_PROB", F.get("norm_topk_prob")),
                       ("ROUTED_SCALE", F.get("moe_routed_scaling_factor")), ("ACT_LIMIT", F.get("moe_act_limit"))]
        for k, v in consts:
            if v is not None:
                L_.append(f"{k} = {v!r}")
        L_.append(f"KV_CACHES = {(F.get('kv_caches') or [])!r}  # caches the captured call wrote (first step)")
        if isets:
            L_.append(f"INDEX_SETS = {isets!r}  # meta.index_sets: unordered index sets (Freeze canonicalised them)")
        L_.append("_STAGES = json.load(open(os.path.join(os.path.dirname(__file__), \"stages.json\")))")
        L_.append("")
        return L_

    def stage_lines(st, gap=None):
        sid = st["id"]
        n = notes.get(sid) or {}
        L_ = []
        ins = [x.get("name") for x in st.get("inputs") or []] + (["caches"] if sid in kv_ids else [])
        L_.append(f"def {sid}({', '.join(ins + ['W'])}):")
        L_.append(f'    """{st.get("native_op") or sid}')
        L_.append("")
        L_.append(f"    inputs : {'; '.join(_port(x) for x in st.get('inputs') or [])}")
        L_.append(f"    outputs: {'; '.join(_port(x) for x in st.get('outputs') or [])}")
        L_.append(f"    W      : {st.get('weights') or []}  (tensor name -> S.w(rank, name))")
        if sid in kv_ids:
            L_ += ["    caches : {e['path']: e for e in LC.kv_entries(S.extra(r, i))} -- the step's cache records",
                   "             (KV_CACHES lists them). Entry: key, path, block_size (tokens per block),",
                   "             tokens_per_entry, entries_per_block (page rows per block; NOT block_size for an",
                   "             entry-unit compressed cache), window, slot_mapping (entry units), kv_window[0]:",
                   "             pages [n_blocks, entries_per_block, row], block_ids, first_block, seq_len (tokens).",
                   "             Entry index of page row j of block b = (first_block + b) * entries_per_block + j;",
                   "             entries = seq_len // tokens_per_entry. Pages are captured AFTER this step's write."]
        for name in sorted(b for b, owners in iset_owner.items() if sid in owners):
            L_ += [f"    index set {name!r} (writers {isets[name].get('writers')}, width {isets[name].get('width')}):",
                   "             the selection the writer makes is an unordered SET; compare it, and anything",
                   "             gathered with it, as a set (Freeze sorted it, -1 padding last). Per step the",
                   f"             capture keeps the native rows: L.native_index_rows(S.extra(r, i), {name!r})",
                   "             ([n, width], None in steps without a set write). Rank with the float64 scores",
                   "             the kernel computes (model its NaN handling, e.g. L.indexer_scores(relu_nan=",
                   "             'maxnum') for a maxNum relu over keys whose fp8 bytes read as NaN: e4m3fn 0x80",
                   "             is NaN in e4m3fnuz), then L.topk_ties(..., tie_rel=, native_ids=<those rows>)",
                   "             adopts the kernel's choice ONLY for ties / NaN entries and counts it (report",
                   "             `adopted`); never return the native rows as the selection."]
        L_.append(f"    native : {', '.join(n.get('native') or []) or '(see native_sources.json)'}")
        if n.get("helpers"):
            L_.append(f"    helpers: {', '.join(n['helpers'])}")
        for ln in textwrap.wrap(str(n.get("ref_note") or ""), 104):
            L_.append(f"    {ln}")
        if gap:
            for ln in textwrap.wrap(f"draft gap (why no runnable draft): {gap}", 104):
                L_.append(f"    {ln}")
        L_.append('    """')
        msg = f"{sid}: write the float64 reference of {', '.join(n.get('native') or []) or 'the native op'}"
        if n.get("helpers"):
            msg += f"; ref_stage_lib helpers: {', '.join(n['helpers'])}"
        L_.append(f"    raise NotImplementedError({msg!r})")
        L_.append("")
        return L_

    def check_lines(ch, gap=None):
        name, ids = ch["name"], list(ch.get("stages") or [])
        cap = _captured_boundary(F, ch.get("boundary") or name)
        call = int(ch.get("call") or 0)
        fn = "_check_" + re.sub(r"\W", "_", name)
        seen = bouts.get(cap) or []
        desc = seen[call] if call < len(seen) else None
        L_ = [f"def {fn}(S, i):",
              f'    """Stages {ids} against captured boundary {cap!r} call {call} (first step out: {desc}).'
              + (f" Draft gap: {gap}" if gap else "") + '"""',
              "    out = []",
              "    for r in range(S.tp):",
              f"        b = S.boundary(r, i, {cap!r}, call={call})"]
        if kv_ids & set(ids):
            L_.append("        caches = {e[\"path\"]: e for e in LC.kv_entries(S.extra(r, i))}  # the kv stage's `caches`")
        L_.append("        # compose the stage references above on b['args'] / b['kwargs'] (weights: S.w(r, name)) and")
        L_.append("        # append (r, <output name>, ref, b['out'][k]) for every captured output")
        L_.append(f"        raise NotImplementedError({('check ' + name + ': compose ' + str(ids) + ' on boundary ' + repr(cap) + ' call ' + str(call))!r})")
        L_.append("    return out")
        L_.append("")
        return L_

    def layer_lines(gap=None):
        return ["def LAYER(S, i):",
                '    """Compose the stage references into the layer outputs: (rank, name, ref, S.step(rank, i)["out"][k])',
                '    for every name of LAYER_OUTPUTS on every rank.' + (f" Draft gap: {gap}" if gap else "") + '"""',
                f"    raise NotImplementedError({('LAYER: chain ' + str([s['id'] for s in stages]) + ' into ' + str(_layer_output_names(F)))!r})",
                ""]

    specs = F.get("_ref_specs")
    if specs is not None:
        import contract_ref_emit as RE
        F2 = dict(F, _captured_boundary=lambda role: _captured_boundary(F, role), _layer_outputs=_layer_output_names(F))
        text, rep, codes = RE.emit(
            F2, stages, checks, notes, specs=specs,
            header=header([s["id"] for s in stages if s["id"] in _runnable_ids(F2, stages, checks, specs)]),
            stub_stage=stage_lines, stub_check=check_lines, stub_layer=layer_lines)
        if isinstance(F.get("_ref_emit_report"), dict):
            F["_ref_emit_report"].update(rep)
            F["_ref_emit_report"]["_codes"] = codes
        if codes:
            return text

    L_ = header()
    for st in stages:
        L_ += stage_lines(st)
    L_.append("# ---- checks against captured boundaries ---------------------------------")
    fns = []
    for ch in checks:
        fn = "_check_" + re.sub(r"\W", "_", ch["name"])
        if fn in fns:
            continue
        fns.append(fn)
        L_ += check_lines(ch)
    outs = _layer_output_names(F)
    L_.append(f"LAYER_OUTPUTS = {outs!r}  # the layer call's outputs, step['out'][k] in this order")
    L_.append("")
    L_ += layer_lines()
    L_.append("CHECKS = {")
    done = set()
    for ch in checks:
        name = ch["name"]
        if name in done:
            continue
        done.add(name)
        fn = "_check_" + re.sub(r"\W", "_", name)
        L_.append(f"    {name!r}: {{\"stages\": {list(ch.get('stages') or [])!r}, \"run\": {fn}, \"numerics\": {{\"tol\": 0.5}}}},")
    L_.append("}")
    L_.append("")
    return "\n".join(L_) + "\n"


def _runnable_ids(F, stages, checks, specs):
    """Stage ids a family of contract_ref_emit drafts runnable (for the header; the emit itself decides)."""
    import contract_ref_emit as RE
    RE._load_families()
    ctx = RE.Ctx(F, stages, checks, specs, framework=F.get("framework") or "vllm")
    out = []
    for st in stages:
        try:
            RE.emit_stage(ctx, st["id"])
            out.append(st["id"])
        except RE.Gap:
            pass
    return out


def emit_ref_stages(facts, stages, checks, notes=None) -> str:
    """A runnable draft: constants + stage fns + CHECKS/LAYER wired to captured boundaries. The GQA / MoE
    seed below is for cuts built around a fused ``qkv_proj``; any other cut gets the generic stub
    (:func:`emit_stub_ref_stages`)."""
    if not any(s.get("id") == "qkv_proj" for s in stages):
        return emit_stub_ref_stages(facts, stages, checks, notes)
    if facts.get("_ref_specs") is not None:
        # O2-G: the runnable framework (contract_ref_emit families) drafts the cut when it can draft ALL of it
        # (every stage, check and LAYER); otherwise the seed below, exactly as before, and the gap is recorded.
        rep = {}
        text = emit_stub_ref_stages(dict(facts, _ref_emit_report=rep), stages, checks, notes)
        bad = sorted(rep.get("stubs") or {}) + sorted(c for c, v in (rep.get("checks") or {}).items()
                                                      if v != "runnable")
        if rep.get("_codes") and not bad and rep.get("layer") == "runnable":
            if isinstance(facts.get("_ref_emit_report"), dict):
                facts["_ref_emit_report"].update(rep)
            return text
        if isinstance(facts.get("_ref_emit_report"), dict):
            facts["_ref_emit_report"]["seed"] = {
                "why": "the GQA seed is kept: the runnable draft does not cover the whole layer",
                "stubs": rep.get("stubs") or {},
                "checks": {c: v for c, v in (rep.get("checks") or {}).items() if v != "runnable"},
                "layer": rep.get("layer")}
    F = facts
    has_input = any(s["id"] == "input_norm" for s in stages)
    has_post = any(s["id"] == "post_norm" for s in stages)
    is_moe = any(s["id"] in ("router", "experts_ar", "moe_ar") for s in stages)
    is_dense = any(s["id"] == "gate_up" for s in stages)
    fp8_qkv = "fp8" in F["qkv_dtype"]
    fp8_mlp = "fp8" in F["mlp_weight_dtype"]

    lines = []
    lines.append('"""DRAFT ref_stages.py from contract_stage.py draft. Re-derive numerics; fix anything check-refs flags."""')
    lines.append("from __future__ import annotations")
    lines.append("import json, os")
    lines.append("import torch")
    lines.append("import ref_stage_lib as L")
    lines.append("")
    lines.append(f"EPS = {F['eps']!r}")
    lines.append(f"HIDDEN = {F['hidden']}")
    lines.append(f"NH, NKV, HD, VHD = {F['nh']}, {F['nkv']}, {F['hd']}, {F['vhd']}")
    lines.append(f"Q_SIZE, K_SIZE, V_SIZE = NH * HD, NKV * HD, NKV * VHD")
    lines.append(f"ROTARY_DIM = {F['rotary_dim']}")
    lines.append(f"ATTN_SCALE = {F['attn_scale']!r}")
    lines.append(f"V_SCALE = {F['v_scale']!r}")
    lines.append(f"BLOCK = {F['block']!r}")
    lines.append(f"TP = {F['tp']}")
    lines.append(f"WINDOW = {F['sliding_window']!r}")
    lines.append(f"AR_ROUND = {F['ar_round']!r}")
    if is_moe:
        lines.append(f"N_EXPERTS, TOPK = {F['n_experts']}, {F['topk']}")
        lines.append(f"MOE_INTER = {F['moe_inter_per_rank']}")
    if is_dense:
        lines.append(f"INTER = {F['inter']}")
    lines.append("FP8_ACT = {\"scale_op\": \"div\", \"q_op\": \"div\", \"eps\": 1e-10}")
    lines.append("_STAGES = json.load(open(os.path.join(os.path.dirname(__file__), \"stages.json\")))")
    lines.append("")

    # stage functions
    if has_input:
        if F["input_norm_residual"]:
            lines.append("def input_norm(hidden, residual, weight):")
            lines.append("    return L.add_rmsnorm(hidden, residual, weight, EPS)")
        else:
            lines.append("def input_norm(hidden, weight):")
            lines.append("    return L.rmsnorm(hidden, weight, EPS)")
        lines.append("")

    lines.append("def qkv_proj(ln1_out, wq, wscale=None):")
    if fp8_qkv:
        lines.append("    qkv = L.fp8_block_linear(ln1_out, wq, wscale, BLOCK, **FP8_ACT)")
    else:
        lines.append("    qkv = L.linear(ln1_out, wq)")
    lines.append("    return qkv  # one packed [q | k | v] output (the recipe's standard cut)")
    lines.append("")

    # V6: the qk_rope variant the recipe drafted (a q / k norm in the stage, a NoPE layer)
    qr = next((s for s in stages if s["id"] == "qk_rope"), {})
    qk_names = {CA.role_of(str(w)): str(w) for w in qr.get("weights") or []}
    qk_norm = "self_attn.q_norm" in qk_names or "self_attn.k_norm" in qk_names or F.get("qk_norm_weightless")
    nope = bool(qr) and not any(x.get("name") == "positions" for x in qr.get("inputs") or [])
    if not qk_norm and not nope:
        lines.append("def qk_rope(qkv, positions, cos_sin_cache):")
        lines.append("    \"\"\"Split the packed qkv as the backend does, rotate q / k, pass v through.\"\"\"")
    else:
        lines.append(f"QK_NORM_EPS = {F.get('qk_norm_eps')!r}  # draft: the q / k norm module's eps (None: read it)")
        lines.append("def qk_rope(qkv, positions=None, cos_sin_cache=None, q_norm_w=None, k_norm_w=None):")
        lines.append("    \"\"\"Split the packed qkv, the per-head q / k RMSNorm (weightless when no weight), rotate q / k"
                     " (not on a NoPE layer), pass v through.\"\"\"")
    lines.append("    q, k, v = L.f64(qkv).split([Q_SIZE, K_SIZE, V_SIZE], dim=-1)")
    lines.append("    T = q.shape[0]")
    lines.append("    q, k, v = q.reshape(T, NH, HD), k.reshape(T, NKV, HD), v.reshape(T, NKV, VHD)")
    if qk_norm:
        lines.append("    ones = torch.ones(HD, dtype=torch.float64)")
        lines.append("    q = L.rmsnorm(q, ones if q_norm_w is None else q_norm_w, QK_NORM_EPS)  # draft: re-derive rounding")
        lines.append("    k = L.rmsnorm(k, ones if k_norm_w is None else k_norm_w, QK_NORM_EPS)")
    if nope:
        lines.append("    q_rot, k_rot = q, k  # NoPE: no rotary module on this layer")
    else:
        lines.append("    q_rot, k_rot = L.rope(q, k, positions, rotary_dim=ROTARY_DIM, is_neox=True, cos_sin_cache=cos_sin_cache)")
    lines.append("    return q_rot, k_rot, v")
    lines.append("")

    lines.append("def attn(q_rot, k_rot, v, extra):")
    lines.append("    \"\"\"Read captured fp8 KV pages; apply V_SCALE; decode_attention.\"\"\"")
    lines.append("    v = L.f64(v) * V_SCALE")
    lines.append("    # draft: prefer captured pages (context has no other source)")
    lines.append("    pages = (extra or {}).get(\"kv_window\") or []")
    lines.append("    # gather_paged_kv path — agent must align layout with the backend table")
    lines.append("    Ks, Vs = [], []")
    lines.append("    for seq in pages:")
    lines.append("        # fallback: just current token if pages unreadable in draft")
    lines.append("        pass")
    lines.append("    K = L.f64(k_rot)")
    lines.append("    V = L.f64(v)")
    lines.append("    sinks = None")
    if F["has_sinks"]:
        lines.append("    # sinks weight loaded in check runner via S.w")
        lines.append("    sinks = None  # filled in _attn_check")
    lines.append("    out = L.decode_attention(q_rot, [K], [V], scale=ATTN_SCALE, window=WINDOW, sinks=sinks)")
    lines.append("    T = out.shape[0]")
    lines.append("    return out.reshape(T, NH * VHD)")
    lines.append("")

    lines.append("def o_proj_ar(attn, wo, partials=None):")
    lines.append("    y = L.linear(attn, wo)")
    lines.append("    if partials is None:")
    lines.append("        return y")
    lines.append("    return L.allreduce(partials)  # AR_ROUND=%r applied in bounds" % F["ar_round"])
    lines.append("")

    if has_post:
        lines.append("def post_norm(attn_out, residual, weight):")
        lines.append("    return L.add_rmsnorm(attn_out, residual, weight, EPS)")
        lines.append("")

    if is_dense:
        # the gate_up stage absorbs the act-and-mul (dense_mlp recipe) unless a silu_mul stage follows it
        fused_act = not any(s["id"] == "silu_mul" for s in stages)
        lines.append("def silu_mul(gate_up_t):")
        lines.append("    g, u = gate_up_t.split(gate_up_t.shape[-1] // 2, dim=-1)")
        lines.append("    return torch.nn.functional.silu(L.f64(g)) * L.f64(u)")
        lines.append("")
        lines.append("def gate_up(ln2_out, w, wscale=None):")
        if fp8_mlp:
            lines.append("    gu = L.fp8_block_linear(ln2_out, w, wscale, BLOCK, **FP8_ACT)")
        else:
            lines.append("    gu = L.linear(ln2_out, w)")
        lines.append("    return silu_mul(gu)  # the stage's epilogue" if fused_act else "    return gu")
        lines.append("")
        lines.append("def down_ar(act, w, wscale=None, partials=None):")
        if fp8_mlp:
            lines.append("    y = L.fp8_block_linear(act, w, wscale, BLOCK, **FP8_ACT)")
        else:
            lines.append("    y = L.linear(act, w)")
        lines.append("    if partials is None:")
        lines.append("        return y")
        lines.append("    return L.allreduce(partials)")
        lines.append("")

    if is_moe:
        lines.append("def router(ln2_out, w_gate, bias=None):")
        lines.append("    logits = L.f64(ln2_out) @ L.f64(w_gate).t()")
        lines.append("    return L.topk_route(logits, TOPK, scoring=%r, bias=bias, renormalize=%r,"
                     % (F["router_scoring"], F["norm_topk_prob"]))
        lines.append("                       n_group=%d, topk_group=%d)" % (F["n_group"], F["topk_group"]))
        lines.append("")
        lines.append("def experts_ar(ln2_out, ids, weights, w13, w2, partials=None):")
        lines.append("    # w13/w2 already dequantized to float64 by the check (agent wires dequant_mxfp4)")
        lines.append("    y = L.moe(ln2_out, w13, w2, weights, ids, act=\"silu\", gate_up=\"concat\")")
        lines.append("    if partials is None:")
        lines.append("        return y")
        lines.append("    return L.allreduce(partials)")
        lines.append("")

    # CHECK helpers — composed to captured boundaries
    lines.append("# ---- checks against captured boundaries ---------------------------------")
    lines.append("def _w(S, r, name, default=None):")
    lines.append("    try:")
    lines.append("        return S.w(r, name)")
    lines.append("    except Exception:")
    lines.append("        return default")
    lines.append("")

    if has_input:
        lines.append("def _check_input_norm(S, i):")
        lines.append("    out = []")
        lines.append("    for r in range(S.tp):")
        lines.append("        step = S.step(r, i)")
        lines.append("        hidden = step[\"args\"][1] if len(step.get(\"args\") or []) > 1 else S.boundary(r, i, \"input_layernorm\")[\"args\"][0]")
        lines.append("        b = S.boundary(r, i, \"input_layernorm\")")
        lines.append("        capt = b[\"out\"]")
        lines.append("        w = _w(S, r, \"input_layernorm.weight\")")
        if F["input_norm_residual"]:
            lines.append("        residual = step[\"args\"][2]")
            lines.append("        ref, _ = input_norm(hidden, residual, w)")
        else:
            lines.append("        ref = input_norm(hidden, w)")
        lines.append("        out.append((r, \"normed\", ref, capt if not isinstance(capt, (list, tuple)) else capt[0]))")
        lines.append("    return out")
        lines.append("")

    lines.append("def _check_self_attn(S, i):")
    lines.append("    out = []")
    lines.append("    for r in range(S.tp):")
    lines.append("        b = S.boundary(r, i, \"self_attn\")")
    lines.append("        hs = b[\"kwargs\"].get(\"hidden_states\") if b.get(\"kwargs\") else None")
    lines.append("        if hs is None and b.get(\"args\"):")
    lines.append("            hs = b[\"args\"][0]")
    lines.append("        pos = (b.get(\"kwargs\") or {}).get(\"positions\")")
    lines.append("        wq = _w(S, r, \"self_attn.qkv_proj.weight\")")
    lines.append("        wqs = _w(S, r, \"self_attn.qkv_proj.weight_scale_inv\")")
    lines.append("        qkv = qkv_proj(hs, wq, wqs)")
    lines.append("        cache = _w(S, r, \"self_attn.rotary_emb.cos_sin_cache\")")
    if qk_names.get("self_attn.q_norm") or qk_names.get("self_attn.k_norm"):
        lines.append(f"        q_rot, k_rot, v = qk_rope(qkv, pos, cache, _w(S, r, {qk_names.get('self_attn.q_norm')!r}), "
                     f"_w(S, r, {qk_names.get('self_attn.k_norm')!r}))")
    else:
        lines.append("        q_rot, k_rot, v = qk_rope(qkv, pos, cache)")
    lines.append("        extra = S.extra(r, i)")
    lines.append("        attn_out = attn(q_rot, k_rot, v, extra)")
    lines.append("        wo = _w(S, r, \"self_attn.o_proj.weight\")")
    lines.append("        # draft: single-rank partial; LAYER/allreduce composition is agent work for TP")
    lines.append("        y = L.linear(attn_out, wo)")
    lines.append("        capt = b[\"out\"]")
    lines.append("        out.append((r, \"out\", y, capt if not isinstance(capt, (list, tuple)) else capt[0]))")
    lines.append("    return out")
    lines.append("")

    if has_post:
        lines.append("def _check_post_norm(S, i):")
        lines.append("    out = []")
        lines.append("    for r in range(S.tp):")
        lines.append("        b = S.boundary(r, i, \"post_attention_layernorm\")")
        lines.append("        args = b.get(\"args\") or []")
        lines.append("        x, residual = args[0], (args[1] if len(args) > 1 else args[0])")
        lines.append("        w = _w(S, r, \"post_attention_layernorm.weight\")")
        lines.append("        normed, new_res = post_norm(x, residual, w)")
        lines.append("        capt = b[\"out\"]")
        lines.append("        if isinstance(capt, (list, tuple)) and len(capt) >= 2:")
        lines.append("            out.append((r, \"normed\", normed, capt[0]))")
        lines.append("            out.append((r, \"residual\", new_res, capt[1]))")
        lines.append("        else:")
        lines.append("            out.append((r, \"normed\", normed, capt))")
        lines.append("    return out")
        lines.append("")

    if is_dense:
        lines.append("def _check_mlp(S, i):")
        lines.append("    out = []")
        lines.append("    for r in range(S.tp):")
        lines.append("        b = S.boundary(r, i, \"mlp\")")
        lines.append("        x = (b.get(\"args\") or [None])[0]")
        lines.append("        gu = gate_up(x, _w(S, r, \"mlp.gate_up_proj.weight\"), _w(S, r, \"mlp.gate_up_proj.weight_scale_inv\"))")
        lines.append("        act = gu" if fused_act else "        act = silu_mul(gu)")
        lines.append("        y = down_ar(act, _w(S, r, \"mlp.down_proj.weight\"), _w(S, r, \"mlp.down_proj.weight_scale_inv\"))")
        lines.append("        capt = b[\"out\"]")
        lines.append("        out.append((r, \"mlp_out\", y, capt if not isinstance(capt, (list, tuple)) else capt[0]))")
        lines.append("    return out")
        lines.append("")

    if is_moe:
        lines.append("def _check_mlp(S, i):")
        lines.append("    out = []")
        lines.append("    for r in range(S.tp):")
        lines.append("        b = S.boundary(r, i, \"mlp\")")
        lines.append("        x = (b.get(\"args\") or [None])[0]")
        lines.append("        ids, wt = router(x, _w(S, r, \"mlp.gate.weight\"), _w(S, r, \"mlp.gate.e_score_correction_bias\"))")
        lines.append("        # draft: expert weights from deep keys — agent must bind storage names")
        lines.append("        capt = b[\"out\"]")
        lines.append("        out.append((r, \"mlp_out\", L.f64(x) * 0, capt if not isinstance(capt, (list, tuple)) else capt[0]))")
        lines.append("    return out")
        lines.append("")

    lines.append("def LAYER(S, i):")
    lines.append("    \"\"\"Compose references into the layer outputs (decoder_residual). Draft: reuse boundary checks.\"\"\"")
    lines.append("    # Prefer the captured residual form; agent replaces with a full stage chain.")
    lines.append("    out = []")
    lines.append("    for r in range(S.tp):")
    lines.append("        step = S.step(r, i)")
    lines.append("        capt = step.get(\"out\")")
    lines.append("        if isinstance(capt, (list, tuple)) and len(capt) >= 2:")
    lines.append("            # placeholder zeros — forces check-refs to show the gap the agent must close")
    lines.append("            out.append((r, \"branch\", L.f64(capt[0]) * 0, capt[0]))")
    lines.append("            out.append((r, \"residual\", L.f64(capt[1]), capt[1]))")
    lines.append("    return out")
    lines.append("")

    # CHECKS dict
    lines.append("CHECKS = {")
    for ch in checks:
        name = ch["name"]
        st = ch["stages"]
        if name == "input_layernorm":
            fn = "_check_input_norm"
        elif name == "self_attn":
            fn = "_check_self_attn"
        elif name == "post_attention_layernorm":
            fn = "_check_post_norm"
        elif name == "mlp":
            fn = "_check_mlp"
        else:
            continue
        lines.append(f"    {name!r}: {{\"stages\": {st!r}, \"run\": {fn}, \"numerics\": {{\"tol\": 0.5}}}},")
    lines.append("}")
    lines.append("")
    return "\n".join(lines) + "\n"


TOPK_OUT_LAYER = '''

# ---- the layer's own returned top-k (facts/topk_out.json; U3) -----------------------------------------------------
# The layer returns (hidden_states, topk_indices); that top-k is prev_topk_indices of layers {layers}: an output of the
# layer, judged by the layer UT (per-row set equality in sequence-position space + the canonical order {rule}; a bad
# row fails with err 1 + bad/rows). LAYER also yields (0, "topk_out", reference positions [w, k], captured positions),
# and contract_stage.run_layer judges that reference against the capture by the same rule (check-refs / finish / fit).
# Draft: the reference is None, which run_layer refuses -- compose the indexer stages' top-k as sequence positions
# (canonical rows, -1 last); never the captured rows themselves (a reference sharing their storage is refused too).
TOPK_OUT = {decl!r}
_LAYER_BRANCH_RESIDUAL = LAYER


def LAYER(S, i):
    out = list(_LAYER_BRANCH_RESIDUAL(S, i))
    cap = ((S.step(0, i).get("extra") or {{}}).get("topk_out") or {{}}).get("positions")
    out.append((0, "topk_out", None, cap))
    return out
'''


def topk_handoff(task):
    """U3: ``(producer, consumer)`` of a task's top-k handoff. ``producer``: the declaration of a layer that returns its
    own top-k (``facts/topk_out.json``; None otherwise); ``consumer``: a note when the layer reads
    ``prev_topk_indices`` (``facts/layer.json`` call names; None otherwise)."""
    fact = _facts_json(task, "topk_out")
    producer = (fact or {}).get("declaration") if isinstance(fact, dict) else None
    names = (_facts_json(task, "layer") or {}).get("call_names") or []
    consumer = None
    if "prev_topk_indices" in names:
        consumer = ("prev_topk_indices is an INPUT of this layer: the producer layer's topk_out (its own indexer's top-k, "
                    "judged by the producer's UT); this layer's UT feeds the captured canonical top-k and checks it comes "
                    "back unchanged")
    return producer, consumer


def topk_consumer_problem(producer):
    """U3: the draft problem of a top-k producer whose declaration names no consumer layers (``consumer.layers`` not
    a list: the prev_topk_indices handoff the contract states would be "layers None"), else None."""
    layers = ((producer or {}).get("consumer") or {}).get("layers")
    if not producer or isinstance(layers, list):
        return None
    return ("the layer returns its own top-k but facts/topk_out.json names no consumer layers (consumer.layers "
            f"{layers!r}): the prev_topk_indices handoff is unresolved (re-run freeze_layer generate)")


def lite_facts_problems(task):
    """UT-lite (``meta.ut_mode == "lite"``): the facts json the draft reads instead of the dumped tensors
    (``facts/capture_summary.json``; ``facts/weight_strides.json`` when the weight index predates strides;
    ``facts/sglang_capture.json`` for SGLang) must be there. [] for a dump task."""
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    if str(meta.get("ut_mode") or "dump") != "lite":
        return []
    out = []
    if not isinstance(_facts_json(task, "capture_summary"), dict):
        out.append("UT-lite task without facts/capture_summary.json (facts.py migrate, or capture --facts-only)")
    windex = _json(os.path.join(task, "layer_weights", "rank0.json"), {}) or {}
    if any(_stride_of(e) is None for kind in ("params", "buffers", "attrs", "deep")
           for e in (windex.get(kind) or {}).values()) and not isinstance(_facts_json(task, "weight_strides"), dict):
        out.append("UT-lite task: the weight index has no strides and facts/weight_strides.json is missing")
    if FW.name_of(meta) == "sglang" and not isinstance(_facts_json(task, "sglang_capture"), dict):
        out.append("UT-lite SGLang task without facts/sglang_capture.json")
    return out


def draft(task, out_dir, *, framework="vllm", check_refs=False, steps=0):
    """Write the draft into ``out_dir`` (module docstring). W2: ``out_dir/run_aliases.json`` (contract_identify,
    run-local) is read only when it exists and was identified on this task's weight index (else a problem); a
    stage that wanted a table and ended without a usable one is reported in ``out_dir/table_unresolved.json`` (only
    when there is one; a stale one from an earlier draft is removed), one stderr line and the result's
    ``table_unresolved`` -- never in the six draft files."""
    ra, ra_problem = CI.load_run_aliases(out_dir)
    if ra is not None:
        ra_problem = CI.check_task(ra, task)
        ra = None if ra_problem else ra
    kw = {} if ra is None else {"run_aliases": ra}
    facts = collect_facts(task, **kw) if framework in (None, "", "vllm") else \
        collect_facts(task, framework=framework, **kw)
    stages, checks, report = build_stages(facts)
    if ra_problem:
        report["problems"].append(ra_problem)
    if ra is not None:
        applied = facts.get("run_aliases_applied") or {}
        report["run_aliases"] = {"file": os.path.join(os.path.abspath(out_dir), CI.RUN_ALIASES),
                                 "moe_raw": applied.get("moe_raw"), "weight_suffix": ra.get("weight_suffix") or {},
                                 "symbol": ra.get("symbol") or {}, "facts_override": applied.get("facts_override"),
                                 "ignored_keys": applied.get("ignored_keys") or []}
    # V1: the backend tables against the Freeze's framework / packages (report-only; nothing when aligned)
    vm = version_check(facts, stages, report)
    lite = lite_facts_problems(task)
    if lite:  # a UT-lite task has no .pt to fall back on: a missing fact would change the draft silently
        report["problems"] = list(report.get("problems") or []) + lite
    stages = refine_numerics(stages, facts)
    ns = build_native_sources(stages, facts, report)
    # W2: what the draft could not map (C/table_unresolved.json, never draft_report.json)
    unresolved = report.pop("table_unresolved", None) or []
    # the stub ref_stages.py's per-stage notes and the runnable emitter's recipe specs (not part of
    # draft_report.json)
    notes = report.pop("stub_notes", None)
    specs = report.pop("ref_specs", None)

    # composed numerics seeds
    numerics = {
        "layer_derived": 1.0,
        "layer_derivation": ["draft placeholder: compose stage bounds along the longest chain"],
    }
    for ch in checks:
        if len(ch.get("stages") or []) > 1:
            numerics[f"{ch['name']}_composed"] = {"tol": 0.5, "derivation": ["draft placeholder"]}

    stages_json = {
        "layer_kind": facts["layer_kind"],
        "layer": (facts["target"].rsplit(".", 1)[0] if facts["target"] else ""),
        "tp": facts["tp"],
        "widths": facts["widths"],
        "note": (f"DRAFT by contract_stage.py draft from recipes {report['recipes']}. "
                 f"gfx={facts['gfx']} ar_round={facts['ar_round']} attn={facts['attn_backend']} "
                 f"moe={facts['moe_backend']}. Re-derive numerics; fix ref_stages until check-refs passes."),
        "stages": stages,
        "numerics": numerics,
        "draft": {"recipes": report["recipes"], "facts": {
            "hidden": facts["hidden"], "nh": facts["nh"], "nkv": facts["nkv"], "hd": facts["hd"],
            "vhd": facts["vhd"], "rotary_dim": facts["rotary_dim"], "window": facts["sliding_window"],
            "has_sinks": facts["has_sinks"], "ar_round": facts["ar_round"],
        }},
    }

    producer, consumer = topk_handoff(task)
    if producer:
        layers = (producer.get("consumer") or {}).get("layers")
        stages_json["handoff"] = {"topk_out": {
            "to": f"prev_topk_indices of layers {layers}", "form": producer.get("form"), "rule": producer.get("rule"),
            "width": producer.get("width"),
            "judged": "UT: per-row set equality (sequence positions, -1 count included) + canonical order; a bad row "
                      "fails with err 1 + bad_rows / rows"}}
        stages_json["note"] += (f" Outputs (branch, residual, topk_out); topk_out is prev_topk_indices of layers "
                                f"{layers} and must be produced (canonical order) by any candidate.")
        report["topk_out"] = stages_json["handoff"]["topk_out"]
        unresolved = topk_consumer_problem(producer)
        if unresolved:
            report["problems"] = list(report.get("problems") or []) + [unresolved]
    if consumer:
        report["topk_in"] = consumer
    os.makedirs(out_dir, exist_ok=True)
    if stages:
        # O2: the runnable stages of the ref draft bring their derived numerics (stages.json and the composed
        # check / layer numerics), so the ref text comes first
        emitted = {}
        ref_text = emit_ref_stages(dict(facts, _recipes=report["recipes"], _ref_specs=specs, _ref_emit_report=emitted),
                                   stages, checks, notes)
        codes = emitted.pop("_codes", None)
        if emitted:
            report["ref_emit"] = emitted
        if producer and ((facts.get("meta") or {}).get("compare") or {}).get("form") == "decoder_residual":
            ref_text = ref_text.rstrip("\n") + "\n" + TOPK_OUT_LAYER.format(
                layers=(producer.get("consumer") or {}).get("layers"), rule=producer.get("rule"), decl=producer)
        if codes:
            import contract_ref_emit as RE
            numerics.update(RE.numerics_for(stages, checks, codes, facts))
        _write(os.path.join(out_dir, "stages.json"), stages_json)
        # The pristine draft: contract_stage.py finish / check-refs hold the edited stages.json against it
        # (template requests are kept, or skipped with a checkable reason).
        _write(os.path.join(out_dir, "draft_stages.json"), stages_json)
        _write(os.path.join(out_dir, "ref_stages.py"), ref_text)
        # O2: the pristine ref draft, which contract_stage.py finish diffs the final ref_stages.py against
        # (finish.json draft_diff: what the architect changed; a record, never a verdict)
        _write(os.path.join(out_dir, DRAFT_REF), ref_text)
    # No stage drafted: no stages.json / draft_stages.json / ref_stages.py. An empty stages.json would
    # read as a drafted contract (the workflow skips the draft when stages.json exists, so a resumed
    # Contract would lose the "author from scratch" note), and the GQA ref_stages draft would seed
    # a layer no recipe describes. draft_report.json says why.
    _write(os.path.join(out_dir, "native_sources.json"), ns)
    tu_path = os.path.join(out_dir, CI.TABLE_UNRESOLVED)
    if unresolved:
        _write(tu_path, {"schema": "mk.table_unresolved/1", "task": os.path.abspath(task),
                         "run_aliases": ra is not None, "entries": unresolved})
        print(CI.summary_line(unresolved), file=sys.stderr)
    elif os.path.isfile(tu_path):
        os.remove(tu_path)      # an earlier draft's (e.g. before identify): this draft mapped everything

    result = {
        "ok": not report["problems"],
        "out_dir": os.path.abspath(out_dir),
        "n_stages": len(stages),
        "recipes": report["recipes"],
        "report": report,
        "check_refs": None,
    }
    if vm:
        result["version_mismatch"] = [{"table": e["table"], "op": e["op"], "stages": e["stages"]} for e in vm]
    if unresolved:
        result["table_unresolved"] = [{k: e.get(k) for k in ("stage", "op", "expected", "candidates", "why")}
                                      for e in unresolved]
    if check_refs and stages:
        import contract_stage as CS
        r = CS.cmd_check_refs(task, out_dir, limit=steps)
        result["check_refs"] = {
            "ok": r.get("ok"),
            "problems": r.get("problems"),
            "layer_max_err": (r.get("layer") or {}).get("max_err"),
            "checks": {k: {"ok": v.get("ok"), "max_err": v.get("max_err")}
                       for k, v in (r.get("checks") or {}).items()},
        }
    report["check_refs"] = result["check_refs"]
    _write(os.path.join(out_dir, "draft_report.json"), report)
    return result


def main(argv=None):
    argv = list(argv if argv is not None else __import__("sys").argv[1:])
    if argv[:1] == ["lint-recipes"]:
        # contract_draft.py lint-recipes [--framework vllm]
        lp = argparse.ArgumentParser(prog="contract_draft.py lint-recipes")
        lp.add_argument("--framework", default="vllm")
        la = lp.parse_args(argv[1:])
        probs = lint_recipes(framework=la.framework)
        print(json.dumps({"ok": not probs, "problems": probs}, indent=2))
        print(f"LINT_RECIPES: {'PASS' if not probs else 'FAIL'}")
        return 0 if not probs else 1
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", default="", help="CONTRACT_DIR (default: <task>/../contracts/_draft_<kind>)")
    ap.add_argument("--framework", default="vllm")
    ap.add_argument("--check-refs", action="store_true")
    ap.add_argument("--steps", type=int, default=2, help="with --check-refs, first N steps (default 2)")
    ap.add_argument("--list", action="store_true", help="list recipes and exit")
    a = ap.parse_args(argv)
    if a.list:
        for r in list_recipes():
            print(f"{r['id']}: {r.get('about', '')}")
        return 0
    meta = _json(os.path.join(a.task, "meta.json"), {}) or {}
    kind = meta.get("layer_kind") or "layer"
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(a.task))),
                                "contracts", f"_draft_{kind}")
    r = draft(a.task, out, framework=a.framework, check_refs=a.check_refs, steps=a.steps)
    print(json.dumps({k: r[k] for k in ("ok", "out_dir", "n_stages", "recipes", "check_refs")}, indent=2))
    print(f"CONTRACT_DRAFT: {'PASS' if r['ok'] else 'FAIL'} out={r['out_dir']}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
