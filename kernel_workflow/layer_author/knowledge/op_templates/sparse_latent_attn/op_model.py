"""op template ``sparse_latent_attn`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage spec and
tolerance, a random layer (fp8 block-scaled projections, norms, sink, rotary table, compressor / indexer weights),
the step's paged caches (window records, compressed records, index keys, fp32 compressor state rows, all behind
shuffled block tables), the float64 reference (``ref_stage_lib``, the same helpers the Contract's
``ref_stages.attn`` composes) and ``native``, a torch fp32 implementation of the backend algorithm (the
baseline leg and the speed denominator).

The stage WRITES its caches (the window record of the current position, the compressor state rows and, at a
group end, the compressed entry and its index key) and then reads them back. The pristine caches hold valid
random records at those places too, so a stage that skips a write attends stale random rows and fails.
:func:`kv_reset` restores the pristine caches before every call; :func:`ref64` reads the PRISTINE caches and
recomputes every row the step writes (encode -> decode through the record format), as the Contract's
reference does with captured pages. The written cache bytes are not judged as an exact output (the fp32
stage and the float64 reference can round a record differently); the output judges them through the
attention.

The KV handle (:class:`KV`) is what ``mk_stage._cache`` reads: ``tables`` (cache name -> int32 block table
[1, n]; [R, n] for a width-R case, :class:`KVRows`: request r's pages behind row r) and ``bufs`` (cache name ->
(view, bound tensor)); the layer's cache modules carry the registry
name in ``prefix`` (and :func:`bind` sets their ``kv_cache``). Cache contents depend on the context only
(one state per context); a seed redraws the inputs.

A chain verify step (``q_per_req`` Q > 1, :class:`KVVerify`): R requests x Q token rows (request-major), request r
at context ``ctx_r`` (its last token's position + 1: tokens at ``ctx_r - Q .. ctx_r - 1``), its pages behind row r
of [R, n] tables, ``q_per_req`` on the handle (what ``mk_stage`` reads). :func:`ref64` runs the Q tokens of a
request as Q decode steps in order: token j reads the pristine caches plus the writes of tokens 0 .. j - 1 (each
step's window record, compressor state rows, closed compressed entry / index key, recomputed by the reference
and written into a working copy of the caches), never the stale bytes the step overwrites; the native does the
same through the backend algorithm (it writes the caches like the backend, token after token).

Nothing here is copied into a stage's ``kernel_src/``: it is the template's test bench.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# the layer-contract tools (ref_stage_lib, contract_ref_emit*): OLD kernel_workflow/layer/scripts
SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "skills", "layer-contract", "tools"))


def _by_path(name, path):
    """Import ``name`` from ``path`` without touching ``sys.path`` (this directory holds an ``mk_stage.py``
    and a ``stage_<op>.py`` that would shadow the stage task's own)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)     # never leave a half-loaded module behind
        raise
    return mod


def _lib():
    """``ref_stage_lib`` -- the copy already loaded (a task's pinned one) or this checkout's."""
    return _by_path("ref_stage_lib", os.path.join(SCRIPTS, "ref_stage_lib.py"))


def _params_mod():
    return _by_path("_sparse_latent_attn_params", os.path.join(HERE, "params.py"))


def _emit_attn():
    """``contract_ref_emit_attn`` (its ``derive_numerics`` is the Contract's tol derivation of this stage)."""
    _lib()
    _by_path("contract_ref_emit", os.path.join(SCRIPTS, "contract_ref_emit.py"))
    return _by_path("contract_ref_emit_attn", os.path.join(SCRIPTS, "contract_ref_emit_attn.py"))


FNUZ, OCP = "fp8_e4m3fnuz", "fp8_e4m3"
_ACT = {"group": 128, "fmt": FNUZ, "scale_op": "mul_recip", "q_op": "mul_recip", "eps": 1e-10}
_QQ = {"group": 128, "fmt": FNUZ, "scale_op": "mul_recip", "q_op": "mul_recip"}
_REC = {"nope": 448, "rope": 64, "quant_block": 64, "row_bytes": 584}


def _paths(style, sel):
    """(weights, caches) role -> attribute path maps. ``style`` "dsv4": the real layer's attribute names;
    "neutral": a generic ``self_attn`` tree."""
    if style == "dsv4":
        w = {"qkv": "attn.fused_wqa_wkv.weight", "qkv_scale": "attn.fused_wqa_wkv.weight_scale_inv",
             "q_norm": "attn.q_norm.weight", "kv_norm": "attn.kv_norm.weight", "q_b": "attn.wq_b.weight",
             "q_b_scale": "attn.wq_b.weight_scale_inv", "o_a": "attn.wo_a.weight",
             "o_a_scale": "attn.wo_a.weight_scale_inv", "o_b": "attn.wo_b.weight",
             "o_b_scale": "attn.wo_b.weight_scale_inv", "sink": "attn.attn_sink",
             "rotary": "attn.rotary_emb.cos_sin_cache",
             "compressor": "attn.compressor.fused_wkv_wgate.weight", "compressor_ape": "attn.compressor.ape",
             "compressor_norm": "attn.compressor.norm.weight",
             "index_compressor": "attn.indexer.compressor.fused_wkv_wgate.weight",
             "index_compressor_ape": "attn.indexer.compressor.ape",
             "index_compressor_norm": "attn.indexer.compressor.norm.weight",
             "index_q_b": "attn.indexer.wq_b.weight", "index_q_b_scale": "attn.indexer.wq_b.weight_scale_inv",
             "index_weights": "attn.indexer.weights_proj.weight"}
        c = {"window": "attn.swa_cache_layer", "compressed": "attn", "compressor_state": "attn.compressor.state_cache",
             "index_key": "attn.indexer.k_cache", "index_state": "attn.indexer.compressor.state_cache"}
    else:
        w = {"qkv": "self_attn.qkv_a.weight", "qkv_scale": "self_attn.qkv_a.weight_scale",
             "q_norm": "self_attn.q_norm.weight", "kv_norm": "self_attn.kv_norm.weight",
             "q_b": "self_attn.q_b.weight", "q_b_scale": "self_attn.q_b.weight_scale",
             "o_a": "self_attn.o_a.weight", "o_a_scale": "self_attn.o_a.weight_scale",
             "o_b": "self_attn.o_b.weight", "o_b_scale": "self_attn.o_b.weight_scale", "sink": "self_attn.sinks",
             "rotary": "self_attn.rotary.cos_sin_cache",
             "compressor": "self_attn.compressor.proj.weight", "compressor_ape": "self_attn.compressor.ape",
             "compressor_norm": "self_attn.compressor.norm.weight",
             "index_compressor": "self_attn.indexer.compressor.proj.weight",
             "index_compressor_ape": "self_attn.indexer.compressor.ape",
             "index_compressor_norm": "self_attn.indexer.compressor.norm.weight",
             "index_q_b": "self_attn.indexer.q_b.weight", "index_q_b_scale": "self_attn.indexer.q_b.weight_scale",
             "index_weights": "self_attn.indexer.head_weights.weight"}
        c = {"window": "self_attn.window_cache", "compressed": "self_attn.compressed_cache",
             "compressor_state": "self_attn.compressor.state_cache", "index_key": "self_attn.indexer.key_cache",
             "index_state": "self_attn.indexer.compressor.state_cache"}
    keep_w = {"qkv", "qkv_scale", "q_norm", "kv_norm", "q_b", "q_b_scale", "o_a", "o_a_scale", "o_b", "o_b_scale",
              "sink", "rotary"}
    keep_c = {"window"}
    if sel in ("all", "indexer"):
        keep_w |= {"compressor", "compressor_ape", "compressor_norm"}
        keep_c |= {"compressed", "compressor_state"}
    if sel == "indexer":
        keep_w |= {"index_compressor", "index_compressor_ape", "index_compressor_norm", "index_q_b",
                   "index_q_b_scale", "index_weights"}
        keep_c |= {"index_key", "index_state"}
    return {k: v for k, v in w.items() if k in keep_w}, {k: v for k, v in c.items() if k in keep_c}


def _op(sel, style, hidden, w_pad=None, **kw):
    """op_params of one shape: the backend facts params.derive consumes (no defaults there: every key here).
    ``w_pad``: {fp8 GEMM weight role: extra elements per row} (padded row strides, as a loader that pads rows
    leaves them; the Layer allocates [N, K + pad] and keeps the [:, :K] view)."""
    w, c = _paths(style, sel)
    g = {"select": sel, "n_heads": 16, "head_dim": 512, "rope_dim": 64, "q_lora_rank": 1024, "o_groups": 2,
         "o_lora_rank": 1024, "rms_eps": 1e-6, "window": 128, "record": dict(_REC), "swa_fmt": FNUZ,
         "swa_fp8_max": 224.0, "record_amax_floor": 1e-4, "swa_entries_per_page": 64, "w_fmt": FNUZ,
         "w_block": [128, 128], "qkv_layout": "bpreshuffle_16x16", "o_b_layout": "bpreshuffle_16x16",
         "act_quant": dict(_ACT), "q_quant": dict(_QQ), "o_a_weight_fmt": "bf16", "p_fmt": "bf16", "tile": 32,
         "heads_per_block": 16, "max_splits": 16, "split_wave_cost": 0.04, "cu_count": 304,
         "nan_keys_zero": True, "weights": w, "caches": c}
    if sel in ("all", "indexer"):
        g.update(compress_ratio=4, overlap=True, cmp_fmt=OCP, cmp_fp8_max=448.0, cmp_entries_per_page=64,
                 state_entries_per_page=4, proj_fmt="fp32")
        if sel == "all":
            g["max_model_len"] = 8192
    if sel == "indexer":
        g.update(index_heads=64, index_dim=128, index_topk=512, key_fmt=OCP, key_fp8_max=448.0, key_read_fmt=FNUZ,
                 key_scale="fp32", key_entries_per_page=64, iq_fmt=FNUZ, iq_fp8_max=224.0, iq_amax_floor=1e-4,
                 index_softmax_scale=128 ** -0.5, index_head_scale=64 ** -0.5, relu_nan="maxnum",
                 weights_fold_fmt="fp32")
    g.update(kw)
    kd = {"qkv": hidden, "q_b": g["q_lora_rank"], "o_a": g["n_heads"] * g["head_dim"] // g["o_groups"],
          "o_b": g["o_groups"] * g["o_lora_rank"]}
    if sel == "indexer":
        kd["index_q_b"] = g["q_lora_rank"]
    g["w_row_strides"] = {r: k + int((w_pad or {}).get(r, 0)) for r, k in kd.items()}
    return g


# Each entry is one verified configuration: ``hidden`` (the stage's port width), ``widths`` / ``contexts`` (the
# context = positions[0] + 1; a width-R case runs R requests at ``row_contexts(ctx, R)``), ``op_params`` (what
# the backend does; the params.py input) and the bench's own knobs: ``ports`` (positions / x / out port names),
# ``sink`` (mean / std of the fp32 per-head sink logits), ``bt_pad`` (extra block-table columns past the
# context's pages, pointing at a spare page), ``plant_nan`` (one stale window row gets a NaN bf16 rope value and
# an fp8 NaN code: the nan_keys_zero path), ``seed``.
SHAPES = {
    "dsv4_flash_tp4_indexer": {
        "why": "DeepSeek-V4-Flash csa_moe layer on vLLM ROCm (MI300X gfx942), one TP4 rank: 16 heads x 512 latent "
               "(rope 64), q-lora 1024, 2 local o groups x o-lora 1024, window 128 (fnuz records, max 224), the "
               "ratio-4 overlapped compressor (OCP records) and the indexer (64 heads x 128, top-512, OCP keys "
               "read as fnuz), B-preshuffled qkv / o_b, bf16 P, 16-way split heuristic on 304 CUs; run at TP 1 "
               "(the rank's partial is the output)",
        "from_test_model": True, "hidden": 4096, "widths": [1, 4], "contexts": [61, 100, 2052, 4099],
        "op_params": _op("indexer", "dsv4", 4096, w_pad={"q_b": 256, "o_a": 256, "index_q_b": 256}),
        "ports": {"pos": "positions", "x": "ln1_out", "out": "attn_out"},
        "sink": {"mean": 0.37, "std": 0.48}, "bt_pad": 4, "plant_nan": False, "seed": 11,
    },
    "window_ocp_h32_g4_pfp32": {
        "why": "a sliding-window-only latent attention (no compressor): 32 heads, window 64 on 32-entry pages, OCP "
               "e4m3 window records (max 448), q-lora 512, 4 o groups x 512, hidden 2048, row-major qkv, "
               "preshuffled o_b, an unrounded (fp32) P, larger sinks, one stale row with a NaN rope value and an "
               "fp8 NaN code (read as 0)",
        "from_test_model": False, "hidden": 2048, "widths": [1, 4], "contexts": [10, 64, 65, 1000],
        "op_params": _op("window", "neutral", 2048, w_pad={"qkv": 64, "q_b": 128}, n_heads=32, q_lora_rank=512, o_groups=4, o_lora_rank=512, window=64,
                         swa_fmt=OCP, swa_fp8_max=448.0, swa_entries_per_page=32, qkv_layout="row",
                         p_fmt="fp32"),
        "ports": {"pos": "pos", "x": "x", "out": "out"},
        "sink": {"mean": 2.0, "std": 0.5}, "bt_pad": 2, "plant_nan": True, "seed": 23,
    },
    "all_r8_noovl_fnuz_g1": {
        "why": "a compressor without an indexer (every compressed entry attended): ratio 8 without overlap "
               "(coff 1), fnuz compressed records (max 224) on 16-entry pages, 8-row state pages, 16 heads, "
               "q-lora 512, one o group x 512, window 128, hidden 1024, row-major o_b, max_model_len 4096",
        "from_test_model": False, "hidden": 1024, "widths": [1, 4], "contexts": [40, 129, 1000, 3001],
        "op_params": _op("all", "neutral", 1024, w_pad={"q_b": 256, "o_a": 128}, q_lora_rank=512, o_groups=1, o_lora_rank=512, compress_ratio=8,
                         overlap=False, cmp_fmt=FNUZ, cmp_fp8_max=224.0, cmp_entries_per_page=16,
                         state_entries_per_page=8, o_b_layout="row", max_model_len=4096),
        "ports": {"pos": "pos", "x": "x", "out": "out"},
        "sink": {"mean": 0.5, "std": 0.5}, "bt_pad": 3, "plant_nan": False, "seed": 37,
    },
    "indexer_h32_k256_w256": {
        "why": "an indexer variant: 32 index heads, top-256, fnuz index keys (max 224) read as fnuz, window 256 "
               "on 128-entry pages, q-lora 1536, 2 o groups x 512, hidden 3072, compressed records on 32-entry "
               "pages next to 64-entry index-key pages, 16-row state pages, CU count 120",
        "from_test_model": False, "hidden": 3072, "widths": [1, 4], "contexts": [200, 1028, 3003],
        "op_params": _op("indexer", "neutral", 3072, w_pad={"index_q_b": 512}, q_lora_rank=1536, o_lora_rank=512, window=256,
                         swa_entries_per_page=128, cmp_entries_per_page=32, state_entries_per_page=16,
                         index_heads=32, index_topk=256, key_fmt=FNUZ, key_fp8_max=224.0,
                         index_head_scale=32 ** -0.5, cu_count=120),
        "ports": {"pos": "pos", "x": "x", "out": "out"},
        "sink": {"mean": 1.0, "std": 0.5}, "bt_pad": 2, "plant_nan": False, "seed": 41,
    },
}

STAGE_ID = "sparse_attn"


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


def _cfg(name):
    s = SHAPES[name]
    return s, dict(s["op_params"])


def op_params(name):
    return dict(SHAPES[name]["op_params"])


def widths(name):
    return list(SHAPES[name]["widths"])


def contexts(name):
    return list(SHAPES[name]["contexts"])


# ---------------------------------------------------------------------------
# stage spec, derived parameters, tolerance
# ---------------------------------------------------------------------------

def _io(name, w):
    s = SHAPES[name]
    pn, H = s["ports"], s["hidden"]
    ins = [{"name": pn["pos"], "shape": f"[{w}]", "dtype": "int64", "layout": "row", "rank": "all (replicated)"},
           {"name": pn["x"], "shape": f"[{w}, {H}]", "dtype": "bf16", "layout": "row", "rank": "all (replicated)"}]
    outs = [{"name": pn["out"], "shape": f"[{w}, {H}]", "dtype": "bf16", "layout": "row", "rank": "own"}]
    return ins, outs


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads (TP 1: the rank's partial is the output)."""
    s, g = _cfg(name)
    w = int(width or s["widths"][0])
    ins, outs = _io(name, w)
    return {"stage": STAGE_ID, "layer_kind": f"template_{name}",
            "native_op": f"synthetic sparse latent attention ({s['why']})", "inputs": ins, "outputs": outs,
            "weights": sorted(set(g["weights"].values())), "widths": [w], "tp": 1, "dtype": "bf16",
            "regime": "decode"}


def derived(name, *, width=None, gfx="gfx942"):
    """``params.derive`` of this shape (raises when the template refuses it)."""
    d = _params_mod().derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)
    if not d["ok"]:
        raise ValueError(f"{name}: params.derive refuses: {d['reasons']}")
    return d


def estimate(name, *, gfx="gfx942", width=None):
    return _params_mod().derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


class _G:
    """The shape's sizes and switches in one place (from op_params + the derived split count)."""

    def __init__(self, name):
        s, g = _cfg(name)
        P = derived(name)["params"]
        self.name, self.s, self.g, self.P = name, s, g, P
        self.H, self.nh, self.hd, self.rope = s["hidden"], g["n_heads"], g["head_dim"], g["rope_dim"]
        self.nope = self.hd - self.rope
        self.ql, self.og, self.ol = g["q_lora_rank"], g["o_groups"], g["o_lora_rank"]
        self.oa_k = self.nh * self.hd // self.og
        self.sel = g["select"]
        self.has_cmp, self.has_idx = self.sel in ("all", "indexer"), self.sel == "indexer"
        self.window, self.eps = g["window"], float(g["rms_eps"])
        self.R = g.get("compress_ratio", 0) if self.has_cmp else 0
        self.coff = (2 if g.get("overlap") else 1) if self.has_cmp else 1
        self.overlap = bool(g.get("overlap")) if self.has_cmp else False
        self.ih = g.get("index_heads", 0) if self.has_idx else 0
        self.idim = g.get("index_dim", 0) if self.has_idx else 0
        self.topk = g.get("index_topk", 0) if self.has_idx else 0
        self.splits, self.tile = P["SPLITS"], g["tile"]
        self.scale = float(self.hd) ** -0.5
        self.act, self.qq = g["act_quant"], g["q_quant"]
        self.act_max = float(self.act.get("fp8_max", 240.0))
        self.floor = float(g["record_amax_floor"])
        self.epb = {"window": g["swa_entries_per_page"]}
        if self.has_cmp:
            self.epb.update(compressed=g["cmp_entries_per_page"], compressor_state=g["state_entries_per_page"])
        if self.has_idx:
            self.epb.update(index_key=g["key_entries_per_page"], index_state=g["state_entries_per_page"])
        self.max_pos = max(s["contexts"]) + 64


def tol(name):
    """The output's ``numerics`` entry: the Contract's derivation of this stage (``contract_ref_emit_attn.
    derive_numerics``, the one that gave the real task's 0.387) on this shape's constants -- the re-roundings
    inside the stage whose inputs differ between the fp32 kernel and the float64 reference (bf16 stores, fp8
    group quants, the P store), the sums that spread them, the recomputed own window row / compressed entry
    (one key of softmax weight <= 1 each), the max over the hidden outputs, the final bf16 store, x2 safety.
    The indexer selection is discrete (no term). TP 1 here: no all-reduce term, the output rounds RNE. The err
    is ``ref_stage_lib.max_rel_err``: max |out - ref| / (|ref| + RMS(ref)). It is an upper bound: it does not
    separate the decode's modelling choices (P format, split count, a dropped sink) on its own."""
    G = _G(name)
    g = G.g
    C = {"act": "bf16", "lin": {"act_fmt": G.act["fmt"]},
         "mats": {"qkv": {"out": "bf16"}, "q_b": {"out": "bf16"}, "o_b": {"out": "bf16"}},
         "q_lora": G.ql, "qq": {"fmt": G.qq["fmt"]}, "hd": G.hd, "win": {"fmt": g["swa_fmt"]},
         "ext": ({"main": {"ratio": G.R, "coff": G.coff, "proj_fmt": g["proj_fmt"], "d": G.hd,
                           "record_fmt": g["cmp_fmt"]}} if G.has_cmp else {}),
         "dec": {"p_fmt": g["p_fmt"], "o_fmt": "bf16"}, "nh": G.nh, "groups": G.og, "o_a": {"out_fmt": "bf16"},
         "o_b_k": G.og * G.ol, "ar_round": "rne"}
    if G.has_idx:
        extra = G.topk
    elif G.has_cmp:
        extra = -(-(g["max_model_len"] // G.R) // 128) * 128
    else:
        extra = 0
    return _emit_attn().derive_numerics(C, hidden=G.H, tp=1, n_keys=G.window + extra, out_fmt="bf16")


def stage_spec(name, *, width=None):
    """The synthetic ``stages.json`` entry: what the harness reads for shapes and numerics."""
    o = op_spec(name, width=width)
    t = tol(name)
    return {"id": STAGE_ID, "tp": 1, "native_op": o["native_op"], "inputs": o["inputs"],
            "outputs": [dict(o["outputs"][0], tol=t["tol"])], "weights": list(o["weights"]), "kv": True,
            "consumes": [x["name"] for x in o["inputs"]], "produces": [o["outputs"][0]["name"]], "numerics": t}


# ---------------------------------------------------------------------------
# the synthetic layer
# ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def _fp8(fmt):
    torch = _torch()
    return {FNUZ: torch.float8_e4m3fnuz, OCP: torch.float8_e4m3fn}[fmt]


def _fp8_block(N, K, sigma, gen):
    """(fnuz weight [N, K], fp32 power-of-two block scales [N/128, K/128]): W ~ N(0, sigma) quantised per
    128 x 128 block to a max of 224 (an e4m3fn checkpoint converted to fnuz)."""
    torch = _torch()
    w = torch.randn((N, K), generator=gen) * sigma
    blk = w.reshape(-(-N // 128), 128, K // 128, 128).abs().amax((1, 3)).clamp_min(1e-12)
    sc = torch.exp2(torch.ceil(torch.log2(blk / 224.0))).to(torch.float32)
    full = sc.repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)[:, :K]
    q = (w / full).clamp(-224.0, 224.0).to(torch.float8_e4m3fnuz)
    b = q.view(torch.uint8)
    b[b == 0x80] = 0                                 # no NaN code (fnuz has no -0)
    return q, sc


def _rotary(max_pos, rope):
    torch = _torch()
    inv = 1.0 / (10000.0 ** (torch.arange(0, rope, 2, dtype=torch.float64) / rope))
    ang = torch.arange(max_pos, dtype=torch.float64)[:, None] * inv[None]
    return torch.cat([ang.cos(), ang.sin()], -1).to(torch.float32)


CACHE_ROLES = ("window", "compressed", "compressor_state", "index_key", "index_state")


def _cache_name(role):
    """The registry name of a cache (the module's ``prefix``; the KV handle's key)."""
    return f"{STAGE_ID}.{role}"


def Layer(name, device):
    """Stands in for the framework layer: an ``nn.Module`` tree whose attribute paths are the shape's op_params
    ``weights`` / ``caches`` paths. Weights are buffers in the dtype / layout the backend keeps (fp8 e4m3fnuz with
    fp32 128 x 128 block scales, B-preshuffled (16, 16) where the layout says so; bf16 norms, compressor and
    head-weight projections; fp32 ape, sink and cos | sin table); magnitudes follow the DeepSeek-V4-Flash
    checkpoint's statistics (norm weight means, compressor weight scales, sinks)."""
    torch = _torch()
    L = _lib()
    G = _G(name)
    s, g = G.s, G.g
    gen = torch.Generator(device="cpu").manual_seed(1000 + int(s["seed"]))

    class _Mod(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic layer has no implementation")

    root = _Mod()

    def module(path):
        m = root
        for part in path.split(".") if path else []:
            if not hasattr(m, part) or getattr(m, part) is None:
                setattr(m, part, _Mod())
            m = getattr(m, part)
        return m

    def put(role, t):
        path = g["weights"][role]
        mp, _, attr = path.rpartition(".")
        module(mp).register_buffer(attr, t)

    def bf(t):
        return t.to(torch.bfloat16)

    def shuffled(q, layout_key):
        if g[layout_key] == "bpreshuffle_16x16":
            return L.shuffle_bpreshuffle(q.view(torch.uint8), (16, 16)).view(torch.float8_e4m3fnuz)
        return q

    H, hd, ql = G.H, G.hd, G.ql
    q, sc = _fp8_block(ql + hd, H, H ** -0.5, gen)
    put("qkv", shuffled(q, "qkv_layout").contiguous())
    put("qkv_scale", sc)
    put("q_norm", bf(0.03 + 0.002 * torch.randn(ql, generator=gen)))
    put("kv_norm", bf(0.36 + 0.17 * torch.randn(hd, generator=gen)))
    q, sc = _fp8_block(G.nh * hd, ql, ql ** -0.5, gen)
    put("q_b", q)
    put("q_b_scale", sc)
    q, sc = _fp8_block(G.og * G.ol, G.oa_k, G.oa_k ** -0.5, gen)
    put("o_a", q)
    put("o_a_scale", sc)
    q, sc = _fp8_block(H, G.og * G.ol, (G.og * G.ol) ** -0.5, gen)
    put("o_b", shuffled(q, "o_b_layout").contiguous())
    put("o_b_scale", sc)
    put("sink", (s["sink"]["mean"] + s["sink"]["std"] * torch.randn(G.nh, generator=gen)).to(torch.float32))
    put("rotary", _rotary(G.max_pos, G.rope))
    if G.has_cmp:
        cd = G.coff * hd
        put("compressor", bf(torch.cat([torch.randn(cd, H, generator=gen) * (1.6 * H ** -0.5),
                                        torch.randn(cd, H, generator=gen) * (2.6 * H ** -0.5)])))
        put("compressor_ape", (0.11 * torch.randn(G.R, cd, generator=gen)).to(torch.float32))
        put("compressor_norm", bf(0.62 + 0.18 * torch.randn(hd, generator=gen)))
    if G.has_idx:
        cd = G.coff * G.idim
        put("index_compressor", bf(torch.cat([torch.randn(cd, H, generator=gen) * (1.6 * H ** -0.5),
                                              torch.randn(cd, H, generator=gen) * (2.6 * H ** -0.5)])))
        put("index_compressor_ape", (0.17 * torch.randn(G.R, cd, generator=gen)).to(torch.float32))
        put("index_compressor_norm", bf(0.83 + 0.37 * torch.randn(G.idim, generator=gen)))
        q, sc = _fp8_block(G.ih * G.idim, ql, ql ** -0.5, gen)
        put("index_q_b", q)
        put("index_q_b_scale", sc)
        put("index_weights", bf(0.24 * torch.randn(G.ih, H, generator=gen)))
    for role, path in g["caches"].items():
        m = module(path)
        m.prefix = _cache_name(role)
        m.kv_cache = None
    root = root.to(device).eval()
    # padded row strides: [N, rs] storage on the device, the [:, :K] view registered (``.to`` would densify it)
    for role, rs in g["w_row_strides"].items():
        mp, _, attr = g["weights"][role].rpartition(".")
        m = root.get_submodule(mp)
        t = m._buffers[attr]
        if rs != t.shape[1]:
            st = torch.zeros((t.shape[0], rs), dtype=t.dtype, device=t.device)
            st.view(torch.uint8)[:, :t.shape[1]] = t.view(torch.uint8)
            m._buffers[attr] = st[:, :t.shape[1]]
    return root


def bind(layer, kv):
    """Point every cache module's ``kv_cache`` at the KV handle's bound tensor (what a framework layer holds)."""
    for role, path in SHAPES[kv.shape]["op_params"]["caches"].items():
        m = layer
        for part in path.split("."):
            m = getattr(m, part)
        m.kv_cache = kv.bufs[_cache_name(role)][1]
    return layer


# ---------------------------------------------------------------------------
# the paged caches
# ---------------------------------------------------------------------------

REC_DATA, REC_SC = 576, 8


def _rec_views(buf, epb):
    """(data [P, epb, 576], scale bytes [P, epb, 8]) views of a record cache page tensor uint8 [P, epb * 584]."""
    P = buf.shape[0]
    return (buf[:, :epb * REC_DATA].view(P, epb, REC_DATA),
            buf[:, epb * REC_DATA:epb * (REC_DATA + REC_SC)].view(P, epb, REC_SC))


def _key_views(buf, epb, dim):
    """(fp8 bytes [P, epb, dim], fp32 scales [P, epb]) of an index-key page tensor uint8 [P, epb * (dim + 4)]."""
    P = buf.shape[0]
    return buf[:, :epb * dim].view(P, epb, dim), buf[:, epb * dim:epb * (dim + 4)].view(_torch().float32)


class KV:
    """The step's caches as ``mk_stage`` reads them (``tables``, ``bufs``), their pristine copies (device and
    CPU), and host mirrors (context, position, block tables, entries per page) so nothing on the reference or
    native path reads device memory back."""

    def __init__(self, shape, ctx, bufs, tables_host, epb, device):
        torch = _torch()
        self.shape, self.ctx, self.p = shape, int(ctx), int(ctx) - 1
        self.epb = dict(epb)
        self.tables_host = {k: list(v) for k, v in tables_host.items()}
        self.tables = {k: torch.tensor([v], dtype=torch.int32, device=device) for k, v in tables_host.items()}
        self.bufs = {k: (t, t) for k, t in ((k, b.to(device)) for k, b in bufs.items())}
        self.pristine = {k: b[1].clone() for k, b in self.bufs.items()}
        self.cpu = {k: b.clone() for k, b in bufs.items()}
        self.device = device
        self._idx = {}

    def buf(self, role):
        return self.bufs[_cache_name(role)][1]

    def table(self, role):
        return self.tables_host[_cache_name(role)]


class _RowKV:
    """Decode row r of a :class:`KVRows`: what the width-1 reference / native read (``p``, ``ctx``, the row's
    host tables, the shared caches) -- the same interface as :class:`KV`."""

    def __init__(self, parent, r):
        self.shape, self.ctx, self.p = parent.shape, parent.ctx_list[r], parent.ctx_list[r] - 1
        self.epb, self.device = parent.epb, parent.device
        self.tables_host = parent.rows_host[r]
        self.bufs, self.pristine, self.cpu = parent.bufs, parent.pristine, parent.cpu
        self._idx = {}

    def buf(self, role):
        return self.bufs[_cache_name(role)][1]

    def table(self, role):
        return self.tables_host[_cache_name(role)]


class KVRows(KV):
    """The caches of R requests (decode rows): every cache holds the requests' pages one after the other (row r's
    pages offset by the pages of rows < r), ``tables`` [R, n] int32 (row r = request r's table, padded to the
    longest row with its own last page), ``ctx_list`` / ``p_list`` per row; ``ctx`` / ``p`` / ``table()`` are row
    0's, ``row(r)`` is row r's width-1 view."""

    def __init__(self, shape, ctx_list, per_row, device):
        torch = _torch()
        names = list(per_row[0][0])
        bufs, rows_host, offset = {}, [], {n: 0 for n in names}
        for host_bufs, host_tables in per_row:
            rows_host.append({n: [b + offset[n] for b in host_tables[n]] for n in names})
            for n in names:
                offset[n] += int(host_bufs[n].shape[0])
        for n in names:
            bufs[n] = torch.cat([hb[n] for hb, _ in per_row], 0)
        G = _G(shape)
        epbs = {_cache_name(r): v for r, v in G.epb.items()}
        super().__init__(shape, ctx_list[0], bufs, rows_host[0], epbs, device)
        self.ctx_list = [int(c) for c in ctx_list]
        self.p_list = [c - 1 for c in self.ctx_list]
        self.rows_host = rows_host
        self.tables = {}
        for n in names:
            m = max(len(t[n]) for t in rows_host)
            self.tables[n] = torch.tensor([t[n] + [t[n][-1]] * (m - len(t[n])) for t in rows_host],
                                          dtype=torch.int32, device=device)
        self._rows = [_RowKV(self, r) for r in range(len(self.ctx_list))]

    @property
    def width(self):
        return len(self.ctx_list)

    def row(self, r):
        return self._rows[r]


class _TokKV:
    """Token row ``i`` of a :class:`KVVerify` (token ``i % Q`` of request ``i // Q``): what the width-1 reference /
    native read -- its position ``p``, the request's host tables, the shared caches; ``cpu``: the caches the
    reference reads (default the pristine ones; the verify reference passes its working copy)."""

    def __init__(self, parent, i, cpu=None):
        r, j = divmod(int(i), parent.q_per_req)
        self.shape, self.p = parent.shape, parent.prefix_list[r] + j
        self.ctx = self.p + 1
        self.epb, self.device = parent.epb, parent.device
        self.tables_host = parent.rows_host[r]
        self.bufs, self.pristine = parent.bufs, parent.pristine
        self.cpu = parent.cpu if cpu is None else cpu
        self._idx = {}

    def buf(self, role):
        return self.bufs[_cache_name(role)][1]

    def table(self, role):
        return self.tables_host[_cache_name(role)]


class KVVerify(KVRows):
    """A chain verify step: R requests x ``q_per_req`` (Q) token rows. Request r holds ``ctx_list[r]`` positions
    after the step (its caches are a width-1 cache of that context: the step's Q positions hold stale valid
    records the step overwrites); ``prefix_list[r]`` = ctx_r - Q is its prefix, its tokens are at prefix ..
    ctx_r - 1. ``tables`` [R, n] (row r = request r), ``width`` = R * Q, ``token(i)`` token row i's view."""

    def __init__(self, shape, ctx_list, q, per_row, device):
        super().__init__(shape, ctx_list, per_row, device)
        self.q_per_req = int(q)
        self.prefix_list = [c - self.q_per_req for c in self.ctx_list]
        self.positions = [p + j for p in self.prefix_list for j in range(self.q_per_req)]

    @property
    def width(self):
        return len(self.ctx_list) * self.q_per_req

    @property
    def num_reqs(self):
        return len(self.ctx_list)

    def token(self, i, cpu=None):
        return _TokKV(self, i, cpu)


def _alloc_table(n_log, pad, gen):
    """(physical pages, table host list): a shuffled table over n_log + 2 pages (two spares), ``pad`` extra
    columns pointing at a spare page."""
    torch = _torch()
    n_phys = n_log + 2
    perm = torch.randperm(n_phys, generator=gen).tolist()
    table = perm[:n_log]
    spare = perm[n_log]
    return n_phys, table + [spare] * int(pad)


def _latent_rows(n, gen, norm_mean, hd):
    torch = _torch()
    w = norm_mean * (1.0 + 0.3 * torch.randn(hd, generator=gen))
    return (torch.randn((n, hd), generator=gen) * w).to(torch.bfloat16).to(torch.float64)


def _put_records(buf, table, epb, recs):
    """Records [n, 584] (token layout, entry e = row e) into the block layout behind ``table``."""
    torch = _torch()
    data, sc = _rec_views(buf, epb)
    n = recs.shape[0]
    e = torch.arange(n)
    blk = torch.tensor(table, dtype=torch.int64)[e // epb]
    data[blk, e % epb] = recs[:, :REC_DATA]
    sc[blk, e % epb] = recs[:, REC_DATA:REC_DATA + REC_SC]


def make_kv(name, ctx, width, device, seed=0, ctx_list=None, q_per_req=1):
    """The caches of a context (independent of ``seed``: one state per context): every window position
    0..ctx-1 holds a valid record of a random latent row (the current one too: stale bytes the stage must
    overwrite), every compressed entry 0..ctx//ratio-1 a record and an index key (fp8 + fp32 scale), every state
    page random fp32 kv | score rows; each cache behind its own shuffled block table.

    Width > 1 (or a ``ctx_list``): one request per decode row, row r at context ``ctx_list[r]`` (default
    :func:`row_contexts`), its own pages (drawn as a width-1 cache of that context; row 0's are exactly the
    width-1 cache of ``ctx``) behind row r of every block table: a :class:`KVRows`.

    ``q_per_req`` Q > 1: a chain verify step of ``width`` = R * Q token rows (:class:`KVVerify`); ``ctx_list`` (R
    contexts, default :func:`row_contexts` of ``ctx``) are the requests' contexts AFTER the step (each >= Q)."""
    q = int(q_per_req)
    if q > 1:
        if int(width) % q:
            raise ValueError(f"{name}: width {width} is not R requests x {q} tokens")
        R = int(width) // q
        rows = list(ctx_list) if ctx_list is not None else row_contexts(ctx, R)
        if len(rows) != R or any(int(c) < q for c in rows):
            raise ValueError(f"{name}: ctx_list {rows} must hold {R} contexts >= q_per_req {q}")
        return KVVerify(name, [int(c) for c in rows], q, [_caches_of(name, int(c), r) for r, c in enumerate(rows)],
                        device)
    if int(width) == 1 and ctx_list is None:
        bufs, tables = _caches_of(name, int(ctx), 0)
        G = _G(name)
        epbs = {_cache_name(r): v for r, v in G.epb.items()}
        return KV(name, ctx, bufs, tables, epbs, device)
    rows = list(ctx_list) if ctx_list is not None else row_contexts(ctx, width)
    if len(rows) != int(width) or any(int(c) < 1 for c in rows):
        raise ValueError(f"{name}: ctx_list {rows} must hold {width} contexts >= 1")
    return KVRows(name, [int(c) for c in rows], [_caches_of(name, int(c), r) for r, c in enumerate(rows)], device)


def row_contexts(ctx, width):
    """The bench's default per-row contexts of a width-``width`` case at ``ctx``: ``ctx - 13 r`` (at least 1) --
    different positions modulo every compress ratio, and (near ``index_topk * ratio``) rows on both sides of the
    indexer's selection threshold."""
    return [max(1, int(ctx) - 13 * r) for r in range(int(width))]


def _caches_of(name, ctx, row):
    """(host caches {name: pages}, host block tables {name: [page]}) of one request at context ``ctx``; ``row`` 0
    draws exactly the width-1 bench's caches, a later row its own."""
    torch = _torch()
    L = _lib()
    G = _G(name)
    s, g = G.s, G.g
    ctx = int(ctx)
    gen = torch.Generator(device="cpu").manual_seed(50021 + 7 * int(s["seed"]) + 13 * ctx + 100003 * int(row))
    pad = int(s.get("bt_pad", 0))
    bufs, tables = {}, {}
    rec = dict(nope=G.nope, rope=G.rope, quant_block=64)
    # window
    epb = G.epb["window"]
    n_log = -(-ctx // epb)
    n_phys, tab = _alloc_table(n_log, pad, gen)
    buf = torch.randint(0, 256, (n_phys, epb * (REC_DATA + REC_SC)), generator=gen, dtype=torch.int32).to(torch.uint8)
    rows = _latent_rows(ctx, gen, 0.36, G.hd)
    recs = L.ds_mla_encode(rows, fmt=g["swa_fmt"], fp8_max=g["swa_fp8_max"], amax_floor=G.floor,
                           quant_input_fmt="bf16", **rec)
    if s.get("plant_nan") and ctx >= 4:
        j = ctx - 3                                   # a stale row inside every window
        recs[j, G.nope + 2 * 5:G.nope + 2 * 5 + 2] = torch.tensor([0xC0, 0x7F], dtype=torch.uint8)   # bf16 NaN
        recs[j, 17] = 0x80 if g["swa_fmt"] == FNUZ else 0x7F                                       # fp8 NaN code
    _put_records(buf, tab, epb, recs)
    bufs[_cache_name("window")], tables[_cache_name("window")] = buf, tab
    if G.has_cmp:
        n_ent = ctx // G.R
        epb = G.epb["compressed"]
        n_log = max(1, -(-n_ent // epb))
        n_phys, tab = _alloc_table(n_log, pad, gen)
        buf = torch.randint(0, 256, (n_phys, epb * (REC_DATA + REC_SC)), generator=gen,
                            dtype=torch.int32).to(torch.uint8)
        if n_ent:
            rows = _latent_rows(n_ent, gen, 0.62, G.hd)
            _put_records(buf, tab, epb, L.ds_mla_encode(rows, fmt=g["cmp_fmt"], fp8_max=g["cmp_fp8_max"],
                                                        amax_floor=G.floor, quant_input_fmt="bf16", **rec))
        bufs[_cache_name("compressed")], tables[_cache_name("compressed")] = buf, tab
        for role, d in (("compressor_state", G.hd), ("index_state", G.idim)):
            if role == "index_state" and not G.has_idx:
                continue
            epb = G.epb[role]
            n_log = -(-ctx // epb)
            n_phys, tab = _alloc_table(n_log, pad, gen)
            W = 2 * G.coff * d
            st = torch.empty((n_phys, epb, W), dtype=torch.float32)
            st[..., :W // 2] = torch.randn((n_phys, epb, W // 2), generator=gen) * 1.6
            st[..., W // 2:] = torch.randn((n_phys, epb, W // 2), generator=gen) * 2.6
            bufs[_cache_name(role)], tables[_cache_name(role)] = st, tab
    if G.has_idx:
        n_ent = ctx // G.R
        epb = G.epb["index_key"]
        n_log = max(1, -(-n_ent // epb))
        n_phys, tab = _alloc_table(n_log, pad, gen)
        buf = torch.randint(0, 256, (n_phys, epb * (G.idim + 4)), generator=gen, dtype=torch.int32).to(torch.uint8)
        vals, scs = _key_views(buf, epb, G.idim)
        scs.copy_(torch.exp2(-torch.randint(3, 8, scs.shape, generator=gen).to(torch.float32)))
        if n_ent:
            k = _latent_rows(n_ent, gen, 0.83, G.idim)
            q, e = L.ue8m0_quant(k, g["key_fmt"], fp8_max=g["key_fp8_max"], amax_floor=G.floor)
            ent = torch.arange(n_ent)
            blk = torch.tensor(tab, dtype=torch.int64)[ent // epb]
            vals[blk, ent % epb] = q.to(torch.float32).to(_fp8(g["key_fmt"])).view(torch.uint8)
            scs[blk, ent % epb] = torch.exp2(e[:, 0].to(torch.float32))
        bufs[_cache_name("index_key")], tables[_cache_name("index_key")] = buf, tab
    return bufs, tables


def kv_reset(name, kv):
    """Put every cache back to its pristine contents (before every stage call: the stage writes them)."""
    for k, (_, t) in kv.bufs.items():
        t.copy_(kv.pristine[k])


def kv_readback(name, kv):
    """{cache name: the cache tensor} after a call (diagnostics; the caches are not an exact-judged output)."""
    return {k: t.clone() for k, (_, t) in kv.bufs.items()}


def make_inputs(name, ctx, width, device, seed=0, ctx_list=None, q_per_req=1):
    """``positions`` = ctx - 1 and the bf16 hidden row (redrawn per seed); width > 1 (or a ``ctx_list``): one
    position per decode row, ``ctx_list[r] - 1`` (default :func:`row_contexts`, as :func:`make_kv`); ``q_per_req``
    Q > 1 (a verify step, as :func:`make_kv`): request r's tokens at ``ctx_list[r] - Q .. ctx_list[r] - 1``,
    request-major."""
    torch = _torch()
    s = SHAPES[name]
    g = torch.Generator(device="cpu").manual_seed(70001 + 31 * int(seed) + int(ctx))
    pn = s["ports"]
    q = int(q_per_req)
    if q > 1:
        if int(width) % q:
            raise ValueError(f"{name}: width {width} is not R requests x {q} tokens")
        rows = list(ctx_list) if ctx_list is not None else row_contexts(ctx, int(width) // q)
        if len(rows) != int(width) // q or any(int(c) < q for c in rows):
            raise ValueError(f"{name}: ctx_list {rows} must hold {int(width) // q} contexts >= q_per_req {q}")
        pos = [int(c) - q + j for c in rows for j in range(q)]
    elif int(width) == 1 and ctx_list is None:
        pos = [int(ctx) - 1]
    else:
        pos = [int(c) - 1 for c in (ctx_list if ctx_list is not None else row_contexts(ctx, width))]
        if len(pos) != int(width):
            raise ValueError(f"{name}: ctx_list {ctx_list} must hold {width} contexts")
    return {pn["pos"]: torch.tensor(pos, dtype=torch.int64, device=device),
            pn["x"]: torch.randn((int(width), s["hidden"]), generator=g).to(torch.bfloat16).to(device)}


# ---------------------------------------------------------------------------
# the float64 reference (ref_stage_lib, as ref_stages._attn_rank_out composes it)
# ---------------------------------------------------------------------------

def _w(layer, name, role):
    t = layer
    for part in SHAPES[name]["op_params"]["weights"][role].split("."):
        t = getattr(t, part)
    return t


def _memo(layer, key, make):
    box = layer.__dict__.setdefault("_bench_memo", {})
    if key not in box:
        box[key] = make()
    return box[key]


def _wdq64(layer, name, mat):
    """Matrix ``mat`` as float64 (CPU): its fp8 block weight (unshuffled when B-preshuffled) x the scales."""
    L = _lib()
    torch = _torch()
    g = SHAPES[name]["op_params"]
    pre = {"qkv": g["qkv_layout"], "o_b": g["o_b_layout"]}.get(mat) == "bpreshuffle_16x16"

    def make():
        raw = _w(layer, name, mat).detach().cpu()
        if pre:
            raw = L.unshuffle_bpreshuffle(raw.view(torch.uint8), (16, 16)).view(raw.dtype)
        return L.dequant_block(raw, _w(layer, name, mat + "_scale").detach().cpu(), (128, 128))
    return _memo(layer, ("w64", name, mat), make)


def _record64(G, rows, write_fmt, read_fmt, fp8_max):
    L = _lib()
    dims = dict(nope=G.nope, rope=G.rope, quant_block=64)
    packed = L.ds_mla_encode(rows, fmt=write_fmt, fp8_max=fp8_max, amax_floor=G.floor, quant_input_fmt="bf16", **dims)
    return L.ds_mla_decode(packed, fmt=read_fmt, layout="token", **dims)


def _paged_records64(G, kv, role, fmt):
    """Every logical entry of a record cache (pristine), float64 [n_log * epb, hd]."""
    L = _lib()
    torch = _torch()
    epb = G.epb[role]
    buf = kv.cpu[_cache_name(role)]
    tab = kv.table(role)
    n_log = len(tab) - int(G.s.get("bt_pad", 0))
    pages = buf[torch.tensor(tab[:n_log], dtype=torch.int64)].view(n_log, epb, REC_DATA + REC_SC)
    got = L.ds_mla_decode(pages, nope=G.nope, rope=G.rope, quant_block=64, fmt=fmt)
    return got.reshape(-1, G.hd)


def _state_rows64(G, kv, role):
    torch = _torch()
    epb = G.epb[role]
    buf = kv.cpu[_cache_name(role)]
    tab = kv.table(role)
    n_log = len(tab) - int(G.s.get("bt_pad", 0))
    return buf[torch.tensor(tab[:n_log], dtype=torch.int64)].reshape(n_log * epb, -1).to(torch.float64)


def _closing64(G, layer, x, p, kv, cs, part):
    """The pooled row the compressor ``part`` emits at the group end p (ref_stages._attn_closing)."""
    L = _lib()
    torch = _torch()
    name = G.name
    if part == "main":
        d, wr, ar, nr, sr = G.hd, "compressor", "compressor_ape", "compressor_norm", "compressor_state"
    else:
        d, wr, ar, nr, sr = G.idim, "index_compressor", "index_compressor_ape", "index_compressor_norm", "index_state"
    R, h = G.R, G.coff
    proj = L.round_to(L.linear(x, _w(layer, name, wr).detach().cpu()), "fp32")[0]
    score = L.round_to(proj[h * d:] + L.f64(_w(layer, name, ar).detach().cpu())[p % R], "fp32")
    rows = _state_rows64(G, kv, sr)
    start = max(0, p - R * h + 1)
    group = torch.cat([rows[start:p], torch.cat([proj[:h * d], score])[None]])
    pooled = L.compress_pool(group[:, :h * d], group[:, h * d:], ratio=R, overlap=G.overlap)
    pooled = L.rmsnorm(pooled[None], _w(layer, name, nr).detach().cpu(), G.eps)
    first = torch.tensor([p - p % R], dtype=torch.int64)
    return L.round_to(L.rope_tail(pooled, first, cs, G.rope), "fp32")[0]


def _per_row(fn, name, layer, inputs, kv, trace, **kw):
    """A width-R call (``kv`` a :class:`KVRows`) as R width-1 calls of ``fn`` (row r: its x / position, its
    caches' view), outputs stacked; ``trace["rows"]`` gets the rows' traces."""
    torch = _torch()
    pn = SHAPES[name]["ports"]
    outs, traces = [], []
    for r in range(kv.width):
        tr = {}
        ins = dict(inputs, **{pn["x"]: inputs[pn["x"]][r:r + 1], pn["pos"]: inputs[pn["pos"]][r:r + 1]})
        if "kv" in inputs:
            ins["kv"] = kv.row(r)
        outs.append(fn(name, layer, ins, kv.row(r), trace=tr, **kw)[0])
        traces.append(tr)
    if trace is not None:
        trace["rows"] = traces
    return (torch.cat(outs, 0),)


def _ref_writes64(name, layer, x, kv, tr, g):
    """Write what the decode step of ``kv`` (a :class:`_TokKV` whose ``cpu`` is the verify reference's working
    copy) puts into its caches, as the reference computes it, into ``kv.cpu``: the window record of p (the
    reference's own kv row ``tr["KV"]``, encoded), the compressor state rows of p (fp32 kv | score + ape) and, at a
    group end, the compressed record and the index key (fp8 + fp32 scale) of the closing entry."""
    torch = _torch()
    L = _lib()
    G = _G(name)
    p = kv.p
    dims = dict(nope=G.nope, rope=G.rope, quant_block=64)

    def put_record(role, e, rec):
        epb = G.epb[role]
        data, sc = _rec_views(kv.cpu[_cache_name(role)], epb)
        blk, t = kv.table(role)[e // epb], e % epb
        data[blk, t] = rec[:REC_DATA]
        sc[blk, t] = rec[REC_DATA:REC_DATA + REC_SC]

    put_record("window", p, L.ds_mla_encode(tr["KV"][None], fmt=g["swa_fmt"], fp8_max=g["swa_fp8_max"],
                                            amax_floor=G.floor, quant_input_fmt="bf16", **dims)[0])
    if not G.has_cmp:
        return
    cs = _w(layer, name, "rotary").detach().cpu()
    gend = (p + 1) % G.R == 0
    parts = [("main", G.hd, "compressor", "compressor_ape", "compressor_state")]
    if G.has_idx:
        parts.append(("index", G.idim, "index_compressor", "index_compressor_ape", "index_state"))
    closing = {}
    for part, d, wr, ar, role in parts:
        if gend:                                 # the group's earlier rows (in-block ones: this step's writes)
            closing[part] = _closing64(G, layer, x, p, kv, cs, part)
        h = G.coff
        proj = L.round_to(L.linear(x, _w(layer, name, wr).detach().cpu()), "fp32")[0]
        score = L.round_to(proj[h * d:] + L.f64(_w(layer, name, ar).detach().cpu())[p % G.R], "fp32")
        epb = G.epb[role]
        kv.cpu[_cache_name(role)][kv.table(role)[p // epb], p % epb] = \
            torch.cat([proj[:h * d], score]).to(torch.float32)
    if not gend:
        return
    e = (p + 1) // G.R - 1
    put_record("compressed", e, L.ds_mla_encode(closing["main"][None], fmt=g["cmp_fmt"], fp8_max=g["cmp_fp8_max"],
                                                amax_floor=G.floor, quant_input_fmt="bf16", **dims)[0])
    if G.has_idx:
        v = L.round_to(closing["index"], "bf16")
        vals, ex = L.ue8m0_quant(v, g["key_fmt"], fp8_max=g["key_fp8_max"], amax_floor=G.floor)
        epb = G.epb["index_key"]
        kvals, ksc = _key_views(kv.cpu[_cache_name("index_key")], epb, G.idim)
        blk, t = kv.table("index_key")[e // epb], e % epb
        kvals[blk, t] = vals.to(torch.float32).to(_fp8(g["key_fmt"])).view(torch.uint8)
        ksc[blk, t] = torch.exp2(ex.to(torch.float64)).to(torch.float32).reshape(-1)[0]


def _per_token(fn, name, layer, inputs, kv, trace, writes=None):
    """A verify step (``kv`` a :class:`KVVerify`) as its T token rows in order (row i: token i % Q of request
    i // Q, its x / position, the request's tables): ``fn(name, layer, ins, tok, trace)`` per row, outputs stacked;
    ``writes`` (the reference): a working copy of the pristine caches each row reads and then gets the row's own
    writes (``_ref_writes64``) -- so token j reads tokens 0 .. j - 1's writes, exactly Q decode steps."""
    torch = _torch()
    pn = SHAPES[name]["ports"]
    work = {k: v.clone() for k, v in kv.cpu.items()} if writes is not None else None
    outs, traces = [], []
    for i in range(kv.width):
        tr = {}
        tok = kv.token(i, cpu=work)
        ins = dict(inputs, **{pn["x"]: inputs[pn["x"]][i:i + 1], pn["pos"]: inputs[pn["pos"]][i:i + 1]})
        if "kv" in inputs:
            ins["kv"] = tok
        outs.append(fn(name, layer, ins, tok, tr)[0])
        if writes is not None:
            writes(name, layer, ins[pn["x"]].detach().cpu(), tok, tr)
        traces.append(tr)
    if trace is not None:
        trace["rows"] = traces
        if work is not None:
            trace["caches"] = work
    return (torch.cat(outs, 0),)


def _ref64(name, layer, inputs, kv, over=None, trace=None):
    """``ref64`` with ``over`` replacing op_params entries (diagnostics: e.g. ``{"p_fmt": "fp32"}``) and
    ``trace`` (a dict) receiving the intermediates the stage keeps in its scratch. A :class:`KVRows` (width R):
    every row on its own (each request reads only its own pages), stacked. A :class:`KVVerify`: the token rows
    in order, each after the previous tokens' writes (:func:`_per_token`)."""
    if isinstance(kv, KVVerify):
        g = dict(_G(name).g, **(over or {}))
        return _per_token(lambda n, la, i, k, tr: _ref64(n, la, i, k, over=over, trace=tr), name, layer, inputs, kv,
                          trace, writes=lambda n, la, x, k, tr: _ref_writes64(n, la, x, k, tr, g))
    if isinstance(kv, KVRows):
        return _per_row(lambda n, la, i, k, trace, **kw: _ref64(n, la, i, k, over=over, trace=trace),
                        name, layer, inputs, kv, trace)
    torch = _torch()
    L = _lib()
    G = _G(name)
    g = dict(G.g, **(over or {}))
    s = G.s
    pn = s["ports"]
    x = inputs[pn["x"]].detach().cpu()
    p = kv.p
    at = torch.tensor([p], dtype=torch.int64)
    cs = _w(layer, name, "rotary").detach().cpu()
    tr = trace if trace is not None else {}

    def gemm(a, mat, quant):
        if quant:
            a = L.act_quant_fp8(a, 128, G.act["fmt"], scale_op=G.act["scale_op"], q_op=G.act["q_op"],
                                eps=G.act["eps"], fp8_max=G.act.get("fp8_max"))
        return L.round_to(a @ _wdq64(layer, name, mat).t(), "bf16")

    # projection
    qkv = gemm(x, "qkv", True)
    tr["QKV"] = qkv[0]
    q_lat, kv_lat = qkv.split([G.ql, G.hd], dim=-1)
    q8 = L.act_quant_fp8(L.rmsnorm(q_lat, _w(layer, name, "q_norm").detach().cpu(), G.eps), 128, G.qq["fmt"],
                         scale_op=G.qq["scale_op"], q_op=G.qq["q_op"], eps=G.qq.get("eps"),
                         fp8_max=G.qq.get("fp8_max"))
    tr["Q8DQ"] = q8[0]
    heads = gemm(q8, "q_b", False).reshape(-1, G.nh, G.hd)
    tr["HEADS"] = heads[0].reshape(-1)
    heads = L.rmsnorm(heads, torch.ones(G.hd, dtype=torch.float64), G.eps)
    heads = L.round_to(L.rope_tail(heads, at, cs, G.rope), "bf16")[0]
    tr["QF"] = heads.reshape(-1)
    kvr = L.round_to(L.rmsnorm(kv_lat, _w(layer, name, "kv_norm").detach().cpu(), G.eps), "bf16")
    kvr = L.round_to(L.rope_tail(kvr, at, cs, G.rope), "bf16")
    tr["KV"] = kvr[0]
    # window: the rows before p from the cache, then the step's own row through the record
    rows = _paged_records64(G, kv, "window", g["swa_fmt"])
    start = max(0, p - G.window + 1)
    mine = _record64(G, kvr, g["swa_fmt"], g["swa_fmt"], g["swa_fp8_max"])
    segments = [torch.cat([rows[start:p], mine])]
    # compressed entries (+ the step's own at a group end), indexer choice
    if G.has_cmp:
        n = (p + 1) // G.R
        crow = _paged_records64(G, kv, "compressed", g["cmp_fmt"])[:n].clone()
        fresh = None
        if n and (p + 1) % G.R == 0:
            crow[n - 1] = _record64(G, _closing64(G, layer, x, p, kv, cs, "main")[None], g["cmp_fmt"], g["cmp_fmt"],
                                    g["cmp_fp8_max"])[0]
            tr["ENTRY"] = crow[n - 1]
            if G.has_idx:
                v = L.round_to(_closing64(G, layer, x, p, kv, cs, "index"), "bf16")
                vals, e = L.ue8m0_quant(v, g["key_fmt"], fp8_max=g["key_fp8_max"], amax_floor=G.floor)
                raw = torch.cat([vals.to(torch.float32).to(_fp8(g["key_fmt"])).view(torch.uint8),
                                 torch.exp2(e.to(torch.float64)).to(torch.float32).reshape(1).view(torch.uint8)])
                fresh, _ = L.fp8_rows_decode(raw[None], dim=G.idim, fmt=g["key_read_fmt"], scale="fp32",
                                             layout="token")
                fresh = fresh[0]
        if G.has_idx:
            iq = gemm(q8, "index_q_b", False).reshape(-1, G.ih, G.idim)
            iq = L.round_to(L.rope_tail(iq, at, cs, G.rope), "bf16")[0]
            qv, qe = L.ue8m0_quant(iq, g["iq_fmt"], fp8_max=g["iq_fp8_max"], amax_floor=g["iq_amax_floor"])
            hw = L.round_to(L.linear(x, _w(layer, name, "index_weights").detach().cpu()), "bf16")[0]
            for f in (torch.exp2(qe[..., 0].to(torch.float64)), g["index_softmax_scale"], g["index_head_scale"]):
                hw = L.round_to(hw * f, "fp32")
            tr["IQV"], tr["HW"] = qv.reshape(-1), hw
        if G.has_idx and n > G.topk:
            epb = G.epb["index_key"]
            buf = kv.cpu[_cache_name("index_key")]
            tab = kv.table("index_key")
            n_log = len(tab) - int(s.get("bt_pad", 0))
            pages = buf[torch.tensor(tab[:n_log], dtype=torch.int64)].view(n_log, epb, G.idim + 4)
            keys = L.fp8_rows_decode(pages, dim=G.idim, fmt=g["key_read_fmt"], scale="fp32")[0]
            keys = keys.reshape(-1, G.idim)[:n].clone()
            if fresh is not None:
                keys[n - 1] = fresh
            score = L.indexer_scores(qv, keys, hw, relu_nan=g["relu_nan"])
            tr["SCORES"] = score
            ids, _ = L.topk_ties(score, G.topk, tie_rel=0.0)
            ids = torch.sort(ids.reshape(-1)).values
            tr["SEL"] = ids
            crow = crow[ids]
        segments.append(crow)
    tr["N_KEYS"] = [int(x_.shape[0]) for x_ in segments]
    sinks = _w(layer, name, "sink").detach().cpu()[:G.nh]
    att = L.split_decode_attention(heads, [(x_[:, None], x_[:, None]) for x_ in segments], scale=G.scale,
                                   sinks=sinks, p_fmt=(None if g["p_fmt"] == "fp32" else g["p_fmt"]),
                                   tile=g["tile"], splits=int(g.get("splits", G.splits)),
                                   nan_keys_zero=g["nan_keys_zero"])
    att = L.round_to(L.inverse_rope(att[None], at, cs, G.rope), "bf16")
    tr["ATT"] = att.reshape(-1)
    wa = _memo(layer, ("oa_bf16", name), lambda: L.round_to(_wdq64(layer, name, "o_a"), g["o_a_weight_fmt"]))
    z = L.round_to(L.grouped_linear(att.reshape(att.shape[0], -1), wa, G.og), "bf16")
    tr["Z"] = z[0]
    out = gemm(z, "o_b", True)
    return (out,)


def ref64(name, layer, inputs, kv):
    """The float64 reference of the stage output ``[width, hidden]`` (one per output: a 1-tuple). Reads the
    PRISTINE caches (``kv.cpu``) and recomputes every row the step writes (a verify step: token after token, each
    reading the previous tokens' recomputed writes)."""
    return _ref64(name, layer, inputs, kv)


# ---------------------------------------------------------------------------
# the native: the backend algorithm in torch fp32 (it writes the caches like the backend)
# ---------------------------------------------------------------------------

def _pow2_ceil_exp(t):
    """The exponent e of 2^ceil(log2 t) of positive fp32 ``t``, exactly (frexp: t = m 2^k, m in [0.5, 1))."""
    torch = _torch()
    m, k = torch.frexp(t)
    return torch.where(m == 0.5, k - 1, k)


def _aq32(x, mx, eps):
    """The backend's dynamic fp8 activation quant (group 128, e4m3fnuz, scale = amax * (1 / max), q = x *
    (1 / scale)), dequantised in fp32."""
    torch = _torch()
    xg = x.to(torch.float32).reshape(-1, 128)
    sa = xg.abs().amax(-1, keepdim=True).clamp_min(eps) * (1.0 / mx)
    q = (xg * (1.0 / sa)).clamp(-mx, mx).to(torch.float8_e4m3fnuz).to(torch.float32)
    return (q * sa).reshape(x.shape)


def _wdq32(layer, name, mat, variant=None):
    torch = _torch()
    L = _lib()
    g = SHAPES[name]["op_params"]
    pre = {"qkv": g["qkv_layout"], "o_b": g["o_b_layout"]}.get(mat) == "bpreshuffle_16x16"
    if variant == f"{mat}_layout_flip":
        pre = not pre

    def make():
        raw = _w(layer, name, mat).detach()
        if pre:
            raw = L.unshuffle_bpreshuffle(raw.view(torch.uint8), (16, 16)).view(raw.dtype)
        sc = _w(layer, name, mat + "_scale").detach()
        N, K = raw.shape
        full = sc.repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)[:, :K]
        return raw.to(torch.float32) * full
    return _memo(layer, ("w32", name, mat, pre), make)


def _rope32(x, pos, cs, rope, inverse=False):
    """GPT-J rotation of the trailing ``rope`` dims of x [..., D] (fp32) at the python int position ``pos``."""
    torch = _torch()
    half = rope // 2
    c, s_ = cs[pos, :half], cs[pos, half:rope]
    if inverse:
        s_ = -s_
    head, xr = x[..., :x.shape[-1] - rope], x[..., x.shape[-1] - rope:]
    a, b = xr[..., 0::2], xr[..., 1::2]
    return torch.cat([head, torch.stack([a * c - b * s_, b * c + a * s_], -1).flatten(-2)], -1)


def _rms32(x, w, eps):
    torch = _torch()
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * r * (w.to(torch.float32) if w is not None else 1.0)


def _bf(x):
    torch = _torch()
    return x.to(torch.bfloat16).to(torch.float32)


def _encode32(v, G, fmt, mx):
    """The packed record (uint8 [n, 584]) of bf16-exact fp32 rows v [n, hd], as the backend's writer stores it."""
    torch = _torch()
    n = v.shape[0]
    nope = v[:, :G.nope].reshape(n, G.nope // 64, 64)
    amax = nope.abs().amax(-1).clamp_min(G.floor)
    e = _pow2_ceil_exp(amax * (1.0 / mx))
    q = (nope * torch.ldexp(torch.ones_like(amax), -e)[..., None]).clamp(-mx, mx).to(_fp8(fmt)).view(torch.uint8)
    sc = torch.zeros((n, REC_SC), dtype=torch.uint8, device=v.device)
    sc[:, :G.nope // 64] = (e + 127).to(torch.uint8)
    rb = v[:, G.nope:].to(torch.bfloat16).contiguous().view(torch.uint8)
    return torch.cat([q.reshape(n, G.nope), rb, sc], -1)


def _decode32(data, scb, G, fmt, nan_zero):
    """Rows (fp32 [n, hd]) of record bytes: data [n, 576], scale bytes [n, 8], read in ``fmt``."""
    torch = _torch()
    n = data.shape[0]
    q = data[:, :G.nope].contiguous().view(_fp8(fmt)).to(torch.float32).reshape(n, G.nope // 64, 64)
    s = torch.ldexp(torch.ones((n, G.nope // 64), device=data.device),
                    scb[:, :G.nope // 64].to(torch.int32) - 127)
    r = data[:, G.nope:REC_DATA].contiguous().view(torch.bfloat16).to(torch.float32)
    out = torch.cat([(q * s[..., None]).reshape(n, G.nope), r], -1)
    return torch.nan_to_num(out, nan=0.0) if nan_zero else out


def _plan(G, kv, n_win, n_cmp, splits):
    """Host-side index plan of the native (built once per KV handle and split count; device tensors)."""
    torch = _torch()
    key = ("plan", n_win, n_cmp, splits)
    if key in kv._idx:
        return kv._idx[key]
    dev, p = kv.device, kv.p
    epb = G.epb["window"]
    tab = kv.table("window")
    pos = list(range(p - n_win + 1, p + 1))
    plan = {"win_blk": torch.tensor([tab[j // epb] for j in pos], dtype=torch.int64, device=dev),
            "win_t": torch.tensor([j % epb for j in pos], dtype=torch.int64, device=dev)}
    if G.has_cmp:
        n_ent = (p + 1) // G.R
        for role in ("compressed",) + (("index_key",) if G.has_idx else ()):
            e_, t_ = G.epb[role], kv.table(role)
            plan[role + "_tab"] = torch.tensor(t_, dtype=torch.int64, device=dev)
            plan[role + "_blk"] = torch.tensor([t_[j // e_] for j in range(n_ent)], dtype=torch.int64, device=dev)
            plan[role + "_t"] = torch.tensor([j % e_ for j in range(n_ent)], dtype=torch.int64, device=dev)
        span = G.R * G.coff
        for role in ("compressor_state",) + (("index_state",) if G.has_idx else ()):
            e_, t_ = G.epb[role], kv.table(role)
            ps = [max(0, p - span + 1 + t) for t in range(span)]
            plan[role + "_blk"] = torch.tensor([t_[j // e_] for j in ps], dtype=torch.int64, device=dev)
            plan[role + "_t"] = torch.tensor([j % e_ for j in ps], dtype=torch.int64, device=dev)
            plan[role + "_ok"] = torch.tensor([p - span + 1 + t >= 0 for t in range(span)], device=dev)
    # split-K walk: split s takes [s*c, min((s+1)*c, L)) of each segment, tiles of TILE keys from the slice start
    tiles, key_tile, key_split, split_tiles = 0, [0] * (n_win + n_cmp), [0] * (n_win + n_cmp), []
    for s_ in range(splits):
        t0 = tiles
        for off, n in ((0, n_win), (n_win, n_cmp)):
            c = -(-n // splits) if n else 0
            lo, hi = min(s_ * c, n), min((s_ + 1) * c, n)
            for a in range(lo, hi, G.tile):
                for j in range(a, min(a + G.tile, hi)):
                    key_tile[off + j], key_split[off + j] = tiles, s_
                tiles += 1
        split_tiles.append((t0, tiles))
    plan.update(key_tile=torch.tensor(key_tile, dtype=torch.int64, device=dev),
                key_split=torch.tensor(key_split, dtype=torch.int64, device=dev), n_tiles=tiles,
                split_tiles=split_tiles,
                split_keys=[torch.tensor([j for j in range(n_win + n_cmp) if key_split[j] == s_], dtype=torch.int64,
                                         device=dev) for s_ in range(splits)])
    kv._idx[key] = plan
    return plan


VARIANTS = ("p_fmt_flip", "sink_dropped", "nan_keys_zero_flip", "swa_fmt_flip", "cmp_fmt_flip", "splits_1",
            "stale_own_row", "index_first", "qkv_layout_flip", "o_b_layout_flip")


def variants(name):
    """The counter-proof variants of :func:`native` that apply to the shape."""
    G = _G(name)
    out = ["p_fmt_flip", "sink_dropped", "swa_fmt_flip", "splits_1", "stale_own_row", "qkv_layout_flip",
           "o_b_layout_flip"]
    if G.s.get("plant_nan"):
        out.append("nan_keys_zero_flip")
    if G.has_cmp:
        out.append("cmp_fmt_flip")
    if G.has_idx:
        out.append("index_first")
    return out


def _native(name, layer, inputs, variant=None, trace=None):
    if isinstance(inputs.get("kv"), KVVerify):
        return _per_token(lambda n, la, i, k, tr: _native(n, la, i, variant=variant, trace=tr),
                          name, layer, inputs, inputs["kv"], trace)
    if isinstance(inputs.get("kv"), KVRows):
        return _per_row(lambda n, la, i, k, trace: _native(n, la, i, variant=variant, trace=trace),
                        name, layer, inputs, inputs["kv"], trace)
    torch = _torch()
    G = _G(name)
    g, s = G.g, G.s
    pn = s["ports"]
    kv = inputs["kv"]
    x = inputs[pn["x"]].to(torch.float32).reshape(-1)
    p = kv.p
    dev = x.device
    tr = trace if trace is not None else {}
    other = {FNUZ: OCP, OCP: FNUZ}
    p_fmt = g["p_fmt"] if variant != "p_fmt_flip" else ("fp32" if g["p_fmt"] == "bf16" else "bf16")
    nan_zero = bool(g["nan_keys_zero"]) != (variant == "nan_keys_zero_flip")
    swa_read = g["swa_fmt"] if variant != "swa_fmt_flip" else other[g["swa_fmt"]]
    cmp_read = (g["cmp_fmt"] if variant != "cmp_fmt_flip" else other[g["cmp_fmt"]]) if G.has_cmp else None
    splits = 1 if variant == "splits_1" else G.splits
    cs = _w(layer, name, "rotary").detach()
    W = lambda r: _w(layer, name, r).detach()  # noqa: E731

    def gemm(a, mat, quant):
        if quant:
            a = _aq32(a, G.act_max, G.act["eps"])
        return _bf(a @ _wdq32(layer, name, mat, variant).t())

    # projections
    qkv = gemm(x, "qkv", True)
    q_lat, kv_lat = qkv[:G.ql], qkv[G.ql:]
    q8 = _aq32(_rms32(q_lat, W("q_norm"), G.eps), G.act_max, G.qq.get("eps", 1e-12))
    heads = gemm(q8, "q_b", False).reshape(G.nh, G.hd)
    heads = _bf(_rope32(_rms32(heads, None, G.eps), p, cs, G.rope))
    kvr = _bf(_rms32(kv_lat, W("kv_norm"), G.eps))
    kvr = _bf(_rope32(kvr, p, cs, G.rope))
    tr["QF"], tr["KV"] = heads.reshape(-1), kvr
    # window record of p
    n_win = min(p + 1, G.window)
    wbuf = kv.buf("window")
    wdata, wsc = _rec_views(wbuf, G.epb["window"])
    if variant != "stale_own_row":
        rec = _encode32(kvr[None], G, g["swa_fmt"], float(g["swa_fp8_max"]))[0]
        blk, t = kv.table("window")[p // G.epb["window"]], p % G.epb["window"]
        wdata[blk, t] = rec[:REC_DATA]
        wsc[blk, t] = rec[REC_DATA:]
    n_cmp = 0
    if G.has_cmp:
        n_ent = (p + 1) // G.R
        n_cmp = min(n_ent, G.topk) if G.has_idx else n_ent
    plan = _plan(G, kv, n_win, n_cmp, splits)
    keys = [_decode32(wdata[plan["win_blk"], plan["win_t"]], wsc[plan["win_blk"], plan["win_t"]], G, swa_read,
                      nan_zero)]
    if G.has_cmp:
        xb = inputs[pn["x"]].to(torch.float32).reshape(-1)
        gend = (p + 1) % G.R == 0

        def state(part):
            d, wr, ar, nr, role = ((G.hd, "compressor", "compressor_ape", "compressor_norm", "compressor_state")
                                   if part == "main" else
                                   (G.idim, "index_compressor", "index_compressor_ape", "index_compressor_norm",
                                    "index_state"))
            proj = W(wr).to(torch.float32) @ xb
            half = G.coff * d
            row = torch.cat([proj[:half], proj[half:] + W(ar)[p % G.R]])
            st = kv.buf(role)
            st[kv.table(role)[p // G.epb[role]], p % G.epb[role]] = row
            if not gend:
                return None
            rows = st[plan[role + "_blk"], plan[role + "_t"]]           # [span, 2 * coff * d]
            ok = plan[role + "_ok"][:, None]
            if G.overlap:
                kvp = torch.cat([rows[:G.R, :d], rows[G.R:, d:2 * d]])
                scp = torch.cat([rows[:G.R, half:half + d], rows[G.R:, half + d:half + 2 * d]])
            else:
                kvp, scp = rows[:, :d], rows[:, half:half + d]
            scp = torch.where(ok, scp, torch.full_like(scp, float("-inf")))
            pooled = (torch.softmax(scp, 0) * torch.where(ok, kvp, torch.zeros_like(kvp))).sum(0)
            v = _rms32(pooled, W(nr), G.eps)
            return _bf(_rope32(v, p - G.R + 1, cs, G.rope))

        ent = state("main")
        cbuf = kv.buf("compressed")
        cdata, csc = _rec_views(cbuf, G.epb["compressed"])
        if ent is not None:
            rec = _encode32(ent[None], G, g["cmp_fmt"], float(g["cmp_fp8_max"]))[0]
            e_ = n_ent - 1
            blk, t = kv.table("compressed")[e_ // G.epb["compressed"]], e_ % G.epb["compressed"]
            cdata[blk, t] = rec[:REC_DATA]
            csc[blk, t] = rec[REC_DATA:]
        sel_blk, sel_t = plan["compressed_blk"], plan["compressed_t"]
        if G.has_idx:
            ik = state("index")
            kbuf = kv.buf("index_key")
            kvals, ksc = _key_views(kbuf, G.epb["index_key"], G.idim)
            if ik is not None:
                mx = float(g["key_fp8_max"])
                e = _pow2_ceil_exp(ik.abs().amax().clamp_min(G.floor) * (1.0 / mx))
                q = (ik * torch.ldexp(torch.ones_like(ik[:1]), -e)).clamp(-mx, mx).to(_fp8(g["key_fmt"]))
                e_ = n_ent - 1
                blk, t = kv.table("index_key")[e_ // G.epb["index_key"]], e_ % G.epb["index_key"]
                kvals[blk, t] = q.view(torch.uint8)
                ksc[blk, t] = torch.ldexp(torch.ones_like(ik[0]), e)
            if n_ent > G.topk:
                iq = gemm(q8, "index_q_b", False).reshape(G.ih, G.idim)
                iq = _bf(_rope32(iq, p, cs, G.rope))
                mxq = float(g["iq_fp8_max"])
                e = _pow2_ceil_exp(iq.abs().amax(-1).clamp_min(float(g["iq_amax_floor"])) * (1.0 / mxq))
                qv = (iq * torch.ldexp(torch.ones_like(iq[:, :1]), -e[:, None])).clamp(-mxq, mxq).to(
                    torch.float8_e4m3fnuz).to(torch.float32)
                hw = _bf(W("index_weights").to(torch.float32) @ xb)
                hw = hw * torch.ldexp(torch.ones_like(hw), e)
                hw = hw * float(g["index_softmax_scale"])
                hw = hw * float(g["index_head_scale"])
                kb, kt = plan["index_key_blk"], plan["index_key_t"]
                kf = kvals[kb, kt].contiguous().view(_fp8(g["key_read_fmt"])).to(torch.float32)   # [n, dim]
                dots = (kf @ qv.t()) * ksc[kb, kt][:, None]                                     # [n, heads]
                score = torch.nan_to_num(dots, nan=0.0).clamp_min(0.0) @ hw
                tr["SCORES"] = score
                if variant == "index_first":
                    ids = torch.arange(G.topk, device=dev)
                else:
                    ids = torch.topk(score, G.topk).indices.sort().values
                tr["SEL"] = ids
                sel_blk = plan["compressed_tab"][ids // G.epb["compressed"]]
                sel_t = ids % G.epb["compressed"]
        keys.append(_decode32(cdata[sel_blk, sel_t], csc[sel_blk, sel_t], G, cmp_read, nan_zero))
    K = torch.cat(keys)                                                    # [n_win + n_cmp, hd]
    # split-K decode (the backend's walk), P rounded to p_fmt for P.V, the sink in the combine
    lg = (heads @ K.t()) * G.scale                                         # [nh, Lk]
    T = plan["n_tiles"]
    kt_ = plan["key_tile"][None].expand(G.nh, -1)
    tmax = torch.full((G.nh, T), float("-inf"), device=dev).scatter_reduce(1, kt_, lg, "amax")
    mrun = torch.empty_like(tmax)
    mfin = torch.full((G.nh, splits), float("-inf"), device=dev)
    for s_, (t0, t1) in enumerate(plan["split_tiles"]):
        if t1 > t0:
            mrun[:, t0:t1] = torch.cummax(tmax[:, t0:t1], 1).values
            mfin[:, s_] = mrun[:, t1 - 1]
    mk = torch.gather(mrun, 1, kt_)
    pk = torch.exp(lg - mk)
    pr = _bf(pk) if p_fmt == "bf16" else pk
    alpha = torch.exp(mk - torch.gather(mfin, 1, plan["key_split"][None].expand(G.nh, -1)))
    accs, ls = [], []
    for s_ in range(splits):
        ix = plan["split_keys"][s_]
        accs.append((alpha[:, ix] * pr[:, ix]) @ K[ix])
        ls.append((alpha[:, ix] * pk[:, ix]).sum(-1))
    acc, l_ = torch.stack(accs, 1), torch.stack(ls, 1)                     # [nh, S, hd], [nh, S]
    big = mfin.max(-1).values
    sink = None if variant == "sink_dropped" else W("sink")[:G.nh].to(torch.float32)
    if sink is not None:
        big = torch.maximum(big, sink)
    wgt = torch.where(mfin > float("-inf"), torch.exp(mfin - big[:, None]), torch.zeros_like(mfin))
    num = (wgt[..., None] * acc).sum(1)
    den = (wgt * l_).sum(1) + (torch.exp(sink - big) if sink is not None else 0.0)
    att = _bf(_rope32(num / den[:, None], p, cs, G.rope, inverse=True))     # [nh, hd]
    tr["ATT"] = att.reshape(-1)
    # o_a (grouped, bf16-rounded dequantised weight), o_b
    wa = _memo(layer, ("oa32", name), lambda: _bf(_wdq32(layer, name, "o_a")))
    z = _bf(torch.einsum("gk,grk->gr", att.reshape(G.og, G.oa_k), wa.reshape(G.og, G.ol, G.oa_k)).reshape(-1))
    tr["Z"] = z
    out = gemm(z, "o_b", True)
    return (out.to(torch.bfloat16).reshape(1, G.H),)


def native(name, variant=None):
    """``s_<id>(layer, **inputs)`` for the synthetic stage: the backend algorithm in torch fp32 (``inputs``
    holds the ports and ``kv``; it writes the caches like the backend). ``variant``: a counter-proof from
    :data:`VARIANTS` (``p_fmt_flip``, ``sink_dropped``, ``nan_keys_zero_flip``, ``swa_fmt_flip`` /
    ``cmp_fmt_flip`` (records read in the other fp8 flavour), ``splits_1``, ``stale_own_row`` (no window write:
    the stale row at p is attended), ``index_first`` (the first top-k entries instead of the indexer's),
    ``qkv_layout_flip`` / ``o_b_layout_flip``)."""
    def fn(layer, **inputs):
        return _native(name, layer, inputs, variant=variant)
    return fn


def flops(name, ctx, width, ctx_list=None, q_per_req=1):
    """Rough work per call: the projections' multiply-adds plus the attention over the attended keys (width > 1:
    the rows' sum at their contexts, :func:`row_contexts` by default; a verify step: every token at its own
    position)."""
    q = int(q_per_req)
    if q > 1:
        rows = ctx_list if ctx_list is not None else row_contexts(ctx, int(width) // q)
        return sum(flops(name, int(c) - q + j + 1, 1) for c in rows for j in range(q))
    if int(width) > 1 or ctx_list is not None:
        rows = ctx_list if ctx_list is not None else row_contexts(ctx, width)
        return sum(flops(name, c, 1) for c in rows)
    G = _G(name)
    n_keys = min(int(ctx), G.window)
    if G.has_cmp:
        n_ent = int(ctx) // G.R
        n_keys += min(n_ent, G.topk) if G.has_idx else n_ent
    mm = (G.ql + G.hd) * G.H + G.nh * G.hd * G.ql + G.og * G.ol * G.oa_k + G.H * G.og * G.ol
    if G.has_cmp:
        mm += 2 * G.coff * G.hd * G.H
    if G.has_idx:
        mm += 2 * G.coff * G.idim * G.H + G.ih * G.idim * G.ql + G.ih * G.H + (int(ctx) // G.R) * G.ih * G.idim
    return 2.0 * (mm + 2 * n_keys * G.nh * G.hd) * int(width)
