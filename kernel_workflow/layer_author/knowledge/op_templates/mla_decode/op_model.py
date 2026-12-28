"""op template ``mla_decode`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage
spec and tolerances, a stand-in layer holding ``W_UK`` / ``W_UV`` (as the strided views a backend
keeps of the dequantised ``kv_b_proj``) and the fp32 cache scale, a small paged latent cache of
random contents, the float64 reference (absorb, the backend's split tiled online softmax, the v
projection; plus the expected cache) and ``native``, a torch implementation of the same backend
algorithm that serves as the baseline leg and the speed denominator.

Index-list shapes (``op_params["kv_select"] = "index_list"``, sparse MLA) have one more input port,
``topk_indices`` int32 ``[rows, n_sel]``: a canonical selection (ascending positions, ``-1`` padding last)
drawn per seed (:func:`index_rows`); the reference and the native attend the row's first ``min(L, n_sel)``
entries, entries outside ``[0, L)`` skipped, splits / tiles over the entry sequence.

The stage writes the cache (the current token's latent + rope key, folded into the attention), so
the stage spec carries ``kv_write``: ``template_cases`` resets the cache before every call
(:func:`kv_reset`) and compares the whole cache after it (:func:`kv_readback`) against the
reference's; ``stage_gate`` adds the ``kv_skip`` leg (the write undone after each call must FAIL).

Nothing here is copied into a stage's ``kernel_src/``: it is the template's test bench. A real stage
gets its inputs and its reference from the layer contract instead.
"""

from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# the layer-contract tools (ref_stage_lib, contract_ref_emit*): OLD kernel_workflow/layer/scripts
SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "skills", "layer-contract", "tools"))


def _by_path(name, path):
    """Import ``name`` from ``path`` without touching ``sys.path`` (this directory holds an
    ``mk_stage.py`` and a ``stage_<op>.py`` that would shadow the stage task's own)."""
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


# Each entry is one verified configuration. Dims / widths / contexts shape the task, ``op_params`` is
# what the backend does (params.py input; the strides are added by op_params()), the rest builds the
# bench: the cache layout (``entry_gap`` elements between the latent and the rope part of a position,
# ``page_pad`` elements of padding per page), the weight layout (``kv_b_view``: W_UK / W_UV are the
# permuted views of one transposed [heads * (nope + v), latent] kv_b_proj weight, the way vLLM keeps
# them; ``contiguous``: two dense tensors), the cache scale, which rows are CUDA-graph padding
# (slot -1) and the absorb_out cut (the output's shape). Index-list shapes add ``n_sel`` (entries per
# row of the index list) and ``idx_short`` (rows r >= 1 select that many entries fewer than min(L,
# n_sel): -1 padding inside the walk). The DeepSeek / Kimi-style shapes are foreign; the GLM-5.1 sparse
# shape is the development model's (its numbers are from notes/i1_vllm_glm.md F).
SHAPES = {
    "dsv3_tp8_fp8_inkernel": {
        "why": "DeepSeek-V3-style MLA at TP8 (128/8 = 16 heads, kv_lora 512, rope 64, nope 128, v 128, "
               "yarn-scaled softmax scale): fp8 cache with a non-unit k_scale and the bf16 read-back of "
               "vLLM's Triton MLA, its eager split rule (next_pow2(max_seq_len // 512) splits), tiles of 16, "
               "bf16 numerator, W_UV applied in the kernel through vLLM's kv_b_proj views",
        "from_test_model": False,
        "n_heads": 16, "nope": 128, "rope": 64, "latent": 512, "v_dim": 128, "absorb_out": "in_kernel",
        "widths": [1], "contexts": [3, 700, 1600],
        "op_params": {"kv_write": "fold", "kv_fmt": "fp8_e4m3fnuz", "kv_scale": "div", "kv_read_fmt": "bf16",
                      "block_size": 16, "bt_stride": 128, "scale": (192 ** -0.5) * 1.8707,
                      "tile": 16, "splits_max": 608, "split_work": 512, "q_lat_fmt": "bf16", "q_fmt": "",
                      "p_fmt": "bf16", "o_lat_fmt": "bf16", "w_fmt": "bf16"},
        "entry_gap": 0, "page_pad": 0, "w_layout": "kv_b_view", "k_scale": 0.37, "pad_rows": [],
    },
    "kimi_tp8_bf16_separate_w2": {
        "why": "Kimi-K2-style MLA at TP8 (64/8 = 8 heads, kv_lora 512, rope 64, nope 128): bf16 cache in a "
               "padded layout (a gap between latent and rope, padded pages, 64-position pages), the "
               "CUDA-graph split rule (one split: captured at max_seq_len 1), W_UV left to a following "
               "linear stage (o_lat output), contiguous W_UK, two rows",
        "from_test_model": False,
        "n_heads": 8, "nope": 128, "rope": 64, "latent": 512, "v_dim": 128, "absorb_out": "separate",
        "widths": [2], "contexts": [1, 65, 1000],
        "op_params": {"kv_write": "fold", "kv_fmt": "bf16", "kv_scale": "", "kv_read_fmt": "bf16",
                      "block_size": 64, "bt_stride": 40, "scale": 192 ** -0.5,
                      "tile": 16, "splits_max": 1, "split_work": 0, "q_lat_fmt": "bf16", "q_fmt": "",
                      "p_fmt": "bf16", "o_lat_fmt": "bf16", "w_fmt": "bf16"},
        "entry_gap": 64, "page_pad": 128, "w_layout": "contiguous", "k_scale": 1.0, "pad_rows": [],
    },
    "dsv3_tp4_fp8_pfp8_w3": {
        "why": "DeepSeek-V3-style dims at TP4 (32 heads); a synthetic fp8-numerator backend model (no surveyed "
               "MLA backend is claimed to do this): fp8 numerator, tiles of 32, a fixed count of 4 splits, "
               "fp32 query / read-back / latent output, unit k_scale, W_UV in the kernel from contiguous "
               "weights, three rows of which the last is CUDA-graph padding (slot -1)",
        "from_test_model": False,
        "n_heads": 32, "nope": 128, "rope": 64, "latent": 512, "v_dim": 128, "absorb_out": "in_kernel",
        "widths": [3], "contexts": [2, 33, 900],
        "op_params": {"kv_write": "fold", "kv_fmt": "fp8_e4m3fnuz", "kv_scale": "div", "kv_read_fmt": "",
                      "block_size": 16, "bt_stride": 64, "scale": 0.1,
                      "tile": 32, "splits_max": 4, "split_work": 0, "q_lat_fmt": "", "q_fmt": "",
                      "p_fmt": "fp8_e4m3fnuz", "o_lat_fmt": "", "w_fmt": "bf16"},
        "entry_gap": 0, "page_pad": 0, "w_layout": "contiguous", "k_scale": 1.0, "pad_rows": [2],
    },
    "fp8raw_splits256_w1": {
        "why": "DeepSeek-V3-style dims at TP8 (16 heads); a synthetic backend model with a fixed count of 256 "
               "splits -- more than the template's attention chunks, so one chunk walks several splits, and "
               "at these contexts splits of 1-8 positions that end mid-tile -- an fp8 cache read without a "
               "scale and without a read-back rounding (the stored fp8 value), bf16 numerator and query, "
               "W_UV in the kernel through vLLM's kv_b_proj views, block size 32",
        "from_test_model": False,
        "n_heads": 16, "nope": 128, "rope": 64, "latent": 512, "v_dim": 128, "absorb_out": "in_kernel",
        "widths": [1], "contexts": [5, 300, 2000],
        "op_params": {"kv_write": "fold", "kv_fmt": "fp8_e4m3fnuz", "kv_scale": "", "kv_read_fmt": "",
                      "block_size": 32, "bt_stride": 72, "scale": 192 ** -0.5,
                      "tile": 16, "splits_max": 256, "split_work": 0, "q_lat_fmt": "bf16", "q_fmt": "",
                      "p_fmt": "bf16", "o_lat_fmt": "bf16", "w_fmt": "bf16"},
        "entry_gap": 0, "page_pad": 0, "w_layout": "kv_b_view", "k_scale": 1.0, "pad_rows": [],
    },
}

# version 3 (I3a, 2026-11-17): kv_select = "index_list" (sparse MLA)
SHAPES.update({
    "glm51_tp4_sparse_bf16": {
        "why": "GLM-5.1 (GlmMoeDsaForCausalLM) sparse MLA at TP4 on vLLM ROCm (ROCM_AITER_MLA_SPARSE -> aiter "
               "mla_decode_fwd, page size 1): 64/4 = 16 heads, nope 192, rope 64, kv_lora 512, v 256, bf16 cache "
               "[blocks, 16, 576], softmax scale 256^-0.5 = 0.0625 (no yarn), the indexer's top-2048 positions "
               "(min(L, 2048) entries per row), aiter's sparse split rule min(next_pow2(max(1, min(L, 2048) // "
               "128)), 304 CUs), W_UV in the kernel through vLLM's kv_b_proj views, block_table stride "
               "ceil(202752 / 16)",
        "from_test_model": True,
        "n_heads": 16, "nope": 192, "rope": 64, "latent": 512, "v_dim": 256, "absorb_out": "in_kernel",
        "widths": [1], "contexts": [1024, 20480, 131072],
        "op_params": {"kv_write": "fold", "kv_fmt": "bf16", "kv_scale": "", "kv_read_fmt": "bf16",
                      "block_size": 16, "bt_stride": 12672, "scale": 0.0625,
                      "tile": 16, "splits_max": 304, "split_work": 128, "q_lat_fmt": "bf16", "q_fmt": "",
                      "p_fmt": "bf16", "o_lat_fmt": "bf16", "w_fmt": "bf16", "kv_select": "index_list"},
        "entry_gap": 0, "page_pad": 0, "w_layout": "kv_b_view", "k_scale": 1.0, "pad_rows": [],
        "n_sel": 2048, "idx_short": 0,
    },
    "fp8_idx64_sep_w2": {
        "why": "DeepSeek-V3-style dims (32 heads = two head groups, nope 128, rope 64, kv_lora 512) on a synthetic "
               "sparse backend model: an fp8 cache with k_scale 0.37 and the bf16 read-back, padded 32-position "
               "pages, an index list of 64 entries (shorter than the row at ctx 700, longer at ctx 3 / 40), row 1 "
               "selecting 20 entries fewer than min(L, 64) (-1 padding inside the walk, a split of only -1 "
               "entries at ctx 700), tiles of 32, split rule next_pow2(n // 16) capped at 8, the o_lat output "
               "(W_UV left to a following stage), two rows",
        "from_test_model": False,
        "n_heads": 32, "nope": 128, "rope": 64, "latent": 512, "v_dim": 128, "absorb_out": "separate",
        "widths": [2], "contexts": [3, 40, 700],
        "op_params": {"kv_write": "fold", "kv_fmt": "fp8_e4m3fnuz", "kv_scale": "div", "kv_read_fmt": "bf16",
                      "block_size": 32, "bt_stride": 24, "scale": 192 ** -0.5,
                      "tile": 32, "splits_max": 8, "split_work": 16, "q_lat_fmt": "bf16", "q_fmt": "",
                      "p_fmt": "bf16", "o_lat_fmt": "bf16", "w_fmt": "bf16", "kv_select": "index_list"},
        "entry_gap": 0, "page_pad": 64, "w_layout": "contiguous", "k_scale": 0.37, "pad_rows": [],
        "n_sel": 64, "idx_short": 20,
    },
})

STAGE_ID = "mla_decode"
IDX_PORT = "topk_indices"       # the index-list port of an index_list shape
ROW_STEP = 5                    # row r holds ctx + ROW_STEP * r positions (the current token included)
PREFIX = "self_attn.mla_attn"   # where the stand-in layer keeps W_UK_T / W_UV / _k_scale


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


def _cfg(name):
    s = SHAPES[name]
    return s, dict(s["op_params"])


def _entry(s):
    return s["latent"] + s["entry_gap"] + s["rope"]


def kv_strides(name):
    """``op_params["kv_strides"]`` of a shape: its cache layout's element strides."""
    s, p = _cfg(name)
    pos = _entry(s)
    return {"page": int(p["block_size"]) * pos + s["page_pad"], "pos": pos,
            "rope_offset": s["latent"] + s["entry_gap"]}


def w_strides(name):
    """``(w_uk_strides, w_uv_strides)`` of a shape's weight layout (what ``Layer`` builds)."""
    s, _ = _cfg(name)
    P, V, L, H = s["nope"], s["v_dim"], s["latent"], s["n_heads"]
    if s["w_layout"] == "kv_b_view":
        # weight [H * (P + V), L] row-major, transposed and viewed as [L, H, P + V]:
        # W_UK_T = [..., :P].permute(1, 2, 0), W_UV = [..., P:].transpose(0, 1)
        return {"head": (P + V) * L, "nope": L, "lat": 1}, {"head": (P + V) * L, "lat": 1, "v": L}
    return {"head": P * L, "nope": L, "lat": 1}, {"head": L * V, "lat": V, "v": 1}


def op_params(name):
    s, p = _cfg(name)
    wk, wv = w_strides(name)
    p.update(kv_strides=kv_strides(name), w_uk_strides=wk)
    if s["absorb_out"] == "in_kernel":
        p["w_uv_strides"] = wv
    return p


def widths(name):
    return list(SHAPES[name]["widths"])


def contexts(name):
    return list(SHAPES[name]["contexts"])


def row_lens(name, ctx, width):
    return [int(ctx) + ROW_STEP * r for r in range(int(width))]


def is_index_list(name):
    return SHAPES[name]["op_params"].get("kv_select") == "index_list"


def walk_lens(name, lens):
    """Per row, the length of the attention walk: ``L`` positions, or ``min(L, n_sel)`` index-list entries."""
    if not is_index_list(name):
        return list(lens)
    return [min(int(n), int(SHAPES[name]["n_sel"])) for n in lens]


def index_rows(name, ctx, width, seed=0):
    """The index list of one step, int32 ``[width, n_sel]`` (CPU): per row a canonical selection --
    ascending logical positions, ``-1`` padding last -- of ``k = min(L, n_sel)`` positions (rows r >= 1:
    ``idx_short`` fewer, at least one), i.e. all positions when ``L <= n_sel`` (what a top-k of fewer
    candidates returns), else a random subset. The current token ``L - 1`` is in it unless ``seed % 4 ==
    3`` (then the stale cache slot must stay unread)."""
    torch = _torch()
    s, _ = _cfg(name)
    nsel = int(s["n_sel"])
    out = torch.full((int(width), nsel), -1, dtype=torch.int32)
    g = torch.Generator(device="cpu").manual_seed(7001 + 97 * int(seed) + int(ctx))
    for r, L in enumerate(row_lens(name, ctx, width)):
        k = max(1, min(L, nsel) - (int(s["idx_short"]) if r >= 1 else 0))
        if k >= L:
            sel = torch.arange(L)
        elif int(seed) % 4 != 3:
            sel = torch.cat([torch.randperm(L - 1, generator=g)[:k - 1], torch.tensor([L - 1])])
        else:
            sel = torch.randperm(L - 1, generator=g)[:k]
        sel = torch.sort(sel).values
        out[r, :sel.numel()] = sel.to(torch.int32)
    return out


def n_splits(p, lens):
    """The split count of one step: ``splits_max`` fixed, or ``min(next_pow2(max(1, max_len //
    split_work)), splits_max)`` (vLLM ``_compute_num_kv_splits``)."""
    if not int(p["split_work"]):
        return int(p["splits_max"])
    want = max(1, max(lens) // int(p["split_work"]))
    return min(1 << (want - 1).bit_length(), int(p["splits_max"]))


# ---------------------------------------------------------------------------
# tolerances
# ---------------------------------------------------------------------------

def tol(name, p=None):
    """The output's ``numerics`` entry, derived the way a Contract derives a stage tolerance.

    Only roundings whose inputs differ between the stage and the float64 reference are terms: the
    absorbed query (fp32 vs fp64 sum before the bf16 round), the numerator (an fp32 exp before the
    P_FMT round), the latent output before W_UV (fp32 vs fp64 softmax), the dots and the output
    store. The cache read-back rounding (``kv_read_fmt``) and the current token's cache rounding are
    NOT terms: both sides apply them to the same stored bytes (the reference mirrors the fp32
    products / quotients exactly), so they cancel."""
    L = _lib()
    s, q = _cfg(name)
    p = dict(q, **(p or {}))
    k = max(s["contexts"]) + ROW_STEP * max(s["widths"])
    if is_index_list(name):
        k = min(k, int(s["n_sel"]))     # the softmax accumulates at most n_sel entries
    parts = []
    if p["q_lat_fmt"]:
        parts.append(L.rounding(p["q_lat_fmt"], "absorbed query (fp32 vs fp64 sum before the round)"))
    parts.append(L.dot(s["nope"], "fp32", what="absorb through W_UK"))
    parts.append(L.dot(s["latent"] + s["rope"], "fp32", what="score"))
    if p["p_fmt"]:
        parts.append(L.rounding(p["p_fmt"], "softmax numerator on its p_fmt grid (an exp evaluated in fp32 "
                                            "instead of fp64 can cross a rounding boundary)"))
    parts.append(L.dot(k, "fp32", what="softmax accumulate"))
    if s["absorb_out"] == "in_kernel":
        if p["o_lat_fmt"]:
            parts.append(L.rounding(p["o_lat_fmt"], "latent output before W_UV"))
        parts.append(L.dot(s["latent"], "fp32", what="v projection through W_UV"))
    parts.append(L.rounding("bf16", "stage output"))
    return L.compose(*parts).as_tol()


def kv_tol(name):
    """The written cache's ``numerics`` entry, as rope_kv derives it: the fp32 scale divide and the
    cache format's rounding. The reference writes the stored value itself (the fp32 quotient through
    the cache format, :func:`_stored`), so a correct stage is normally bit-exact and the bound only
    covers a quotient that lands on the other side of a format boundary (a device divide that is not
    correctly rounded). Untouched cache elements must come back bit-identical."""
    L = _lib()
    _, p = _cfg(name)
    parts = []
    if p["kv_scale"]:
        parts.append(L.Bound(L.unit_roundoff("fp32"), ["divide by the cache scale in fp32"]))
    parts.append(L.rounding(p["kv_fmt"], "cache element"))
    return L.compose(*parts).as_tol()


# ---------------------------------------------------------------------------
# stage spec
# ---------------------------------------------------------------------------

def _ports(name, w):
    s, _ = _cfg(name)
    H = s["n_heads"]
    port = lambda n, shape, lay: {"name": n, "shape": shape, "dtype": "bf16", "layout": lay,  # noqa: E731
                                  "rank": "own"}
    ins = [port("q_nope", f"[{w}, {H}, {s['nope']}]", "heads"), port("q_pe", f"[{w}, {H}, {s['rope']}]", "heads"),
           port("kv_c", f"[{w}, {s['latent']}]", "rows"), port("k_pe", f"[{w}, {s['rope']}]", "rows")]
    if s["absorb_out"] == "in_kernel":
        outs = [port("out", f"[{w}, {H * s['v_dim']}]", "rows")]
    else:
        outs = [port("out", f"[{w}, {H}, {s['latent']}]", "heads")]
    if is_index_list(name):
        ins.append(dict(port(IDX_PORT, f"[{w}, {s['n_sel']}]", "rows"), dtype="int32"))
    return ins, outs


def weights(name):
    s, p = _cfg(name)
    out = [f"{PREFIX}.W_UK_T"]
    if s["absorb_out"] == "in_kernel":
        out.append(f"{PREFIX}.W_UV")
    if p["kv_scale"]:
        out.append(f"{PREFIX}._k_scale")
    return out


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads."""
    s, _ = _cfg(name)
    w = int(width or s["widths"][0])
    ins, outs = _ports(name, w)
    return {"stage": STAGE_ID, "layer_kind": f"template_{name}",
            "native_op": f"synthetic absorbed MLA decode + latent cache write ({s['why']})",
            "inputs": ins, "outputs": outs, "weights": weights(name), "widths": [w], "dtype": "bf16",
            "regime": "decode"}


def stage_spec(name, *, width=None):
    """The synthetic ``stages.json`` entry: what the harness reads for shapes and numerics."""
    o = op_spec(name, width=width)
    t = tol(name)
    outs = [dict(x, tol=t["tol"]) for x in o["outputs"]]
    return {"id": STAGE_ID, "tp": 1, "native_op": o["native_op"], "inputs": o["inputs"], "outputs": outs,
            "weights": o["weights"], "kv": True, "consumes": [x["name"] for x in o["inputs"]],
            "produces": [x["name"] for x in outs], "numerics": {x["name"]: t for x in outs},
            "kv_write": {"name": "kv_cache", "numerics": kv_tol(name)}}


# ---------------------------------------------------------------------------
# the synthetic layer, inputs and paged cache
# ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def _fp8(fmt):
    torch = _torch()
    return {"fp8_e4m3fnuz": torch.float8_e4m3fnuz, "fp8_e4m3": torch.float8_e4m3fn}[fmt]


def _cache_dtype(p):
    torch = _torch()
    return torch.bfloat16 if p["kv_fmt"] == "bf16" else _fp8(p["kv_fmt"])


def Layer(name, device):
    """Stands in for the framework layer: the stage may read tensors off it and nothing else.

    A real ``torch.nn.Module`` tree, so the candidate leg's fence (a forward pre-hook on every
    submodule) catches a candidate that tries to run it. The MLA attention module keeps ``W_UK_T``
    ([heads, nope, latent]), ``W_UV`` ([heads, latent, v]) and the fp32 ``_k_scale``, where vLLM's
    ``MLAAttention`` keeps them. Built directly on ``device`` so the views keep their strides.
    """
    torch = _torch()
    s, _ = _cfg(name)
    H, P, V, L = s["n_heads"], s["nope"], s["v_dim"], s["latent"]
    g = torch.Generator(device="cpu").manual_seed(31)

    class _Mod(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic layer has no implementation")

    layer, attn, mla = _Mod(), _Mod(), _Mod()
    if s["w_layout"] == "kv_b_view":
        w = torch.randn((H, P + V, L), generator=g, dtype=torch.float32)
        w[:, :P] *= P ** -0.5
        w[:, P:] *= L ** -0.5
        kvb = w.reshape(H * (P + V), L).to(torch.bfloat16).to(device)        # kv_b_proj.weight [out, in]
        wt = kvb.T.view(L, H, P + V)
        wk, wv = wt[..., :P].permute(1, 2, 0), wt[..., P:].transpose(0, 1)
    else:
        wk = (torch.randn((H, P, L), generator=g) * P ** -0.5).to(torch.bfloat16).to(device)
        wv = (torch.randn((H, L, V), generator=g) * L ** -0.5).to(torch.bfloat16).to(device)
    mla.register_buffer("W_UK_T", wk)
    mla.register_buffer("W_UV", wv if s["absorb_out"] == "in_kernel" else None)
    mla.register_buffer("_k_scale", torch.tensor(float(s["k_scale"]), dtype=torch.float32, device=device))
    attn.mla_attn = mla
    layer.self_attn = attn
    return layer.eval()


class KV:
    """A paged latent cache, its pristine copy, and the block table / lengths / slots of the step."""

    class _MD:
        def __init__(self, bt, seq, slots):
            self.block_table, self.seq_lens, self.slot_mapping = bt, seq, slots

    def __init__(self, cache, bt, seq, slots, lens, slot_host, bt_host):
        self.cache, self.pristine = cache, cache.clone()
        self.md = KV._MD(bt, seq, slots)
        self.seq_lens, self.slots = seq, slots
        # Host mirrors: nothing on the reference / native path reads device memory back, which a CUDA
        # graph capture would abort on (a backend knows these on the host at capture time too).
        self.lens = [int(x) for x in lens]
        self.slot_host = [int(x) for x in slot_host]
        self.bt_host = [list(r) for r in bt_host]


def make_kv(name, ctx, width, device, seed=0):
    """A cache of random contents and the block table mapping each row's positions into it.

    Rows take their pages back to front with a spare page in between, so a kernel that ignores the
    table or assumes consecutive pages fails here. The current token's slot (position ``len - 1``)
    holds stale random bytes like every other slot: the stage must write it and must not read it.
    """
    torch = _torch()
    s, p = _cfg(name)
    B = int(p["block_size"])
    lens = row_lens(name, ctx, width)
    per = [-(-n // B) for n in lens]
    n_pages = sum(per) + width + 1
    bt = torch.zeros((width, int(p["bt_stride"])), dtype=torch.int32)
    nxt, slots, rows = n_pages - 1, [], []
    for r in range(width):
        ids = list(range(nxt, nxt - per[r], -1))
        nxt -= per[r] + 1
        bt[r, :per[r]] = torch.tensor(ids, dtype=torch.int32)
        rows.append([int(x) for x in bt[r].tolist()])
        last = lens[r] - 1
        slots.append(-1 if r in s["pad_rows"] else ids[last // B] * B + last % B)
    page_elems = kv_strides(name)["page"]
    g = torch.Generator(device="cpu").manual_seed(1201 + seed)
    vals = torch.randn((n_pages, page_elems), generator=g, dtype=torch.float32)
    if p["kv_fmt"] == "bf16":
        cache = vals.to(torch.bfloat16).to(device)
    else:
        cache = vals.to(_fp8(p["kv_fmt"])).view(torch.uint8).to(device)
    return KV(cache, bt.to(device), torch.tensor(lens, dtype=torch.int32, device=device),
              torch.tensor(slots, dtype=torch.int64, device=device), lens, slots, rows)


def make_inputs(name, ctx, width, device, seed=0):
    """q_nope / q_pe of every head and the current token's kv_c / k_pe, redrawn per seed."""
    torch = _torch()
    s, _ = _cfg(name)
    g = torch.Generator(device="cpu").manual_seed(5501 + seed)
    H = s["n_heads"]
    t = lambda *shape: torch.randn(shape, generator=g, dtype=torch.float32).to(torch.bfloat16).to(device)  # noqa: E731
    out = {"q_nope": t(width, H, s["nope"]), "q_pe": t(width, H, s["rope"]),
           "kv_c": t(width, s["latent"]), "k_pe": t(width, s["rope"])}
    if is_index_list(name):
        out[IDX_PORT] = index_rows(name, ctx, width, seed).to(device)
    return out


def kv_reset(name, kv):
    """Put the cache back to its pristine contents (before every stage call)."""
    kv.cache.copy_(kv.pristine)


def _as_float(name, c, dtype):
    _, p = _cfg(name)
    if p["kv_fmt"] != "bf16":
        c = c.view(_fp8(p["kv_fmt"]))
    return c.to(_torch().float32).to(dtype)


def kv_readback(name, kv):
    """The whole cache, float32, in its physical shape."""
    return _as_float(name, kv.cache, _torch().float32)


def _pages(name, c):
    """``(latent [pages, B, L], rope [pages, B, R])`` views of a cache tensor (logical indexing, so the
    bench does not share the kernel's byte arithmetic)."""
    s, p = _cfg(name)
    B, st = int(p["block_size"]), kv_strides(name)
    flat = c.view(-1)
    # as_strided, not reshape: a padded page makes the slice non-contiguous and reshape would copy,
    # so writes through the view would be lost
    e = flat.as_strided((flat.numel() // st["page"], B, st["pos"]), (st["page"], st["pos"], 1),
                        flat.storage_offset())
    return e[..., :s["latent"]], e[..., st["rope_offset"]:st["rope_offset"] + s["rope"]]


def _round(t, fmt):
    """``t`` through ``fmt`` from fp32 (the device converts from fp32); ``""`` leaves it alone."""
    torch = _torch()
    if not fmt:
        return t
    to = torch.bfloat16 if fmt == "bf16" else _fp8(fmt)
    return t.to(torch.float32).to(to).to(t.dtype)


# ---------------------------------------------------------------------------
# the float64 reference
# ---------------------------------------------------------------------------

def _stored(p, x, ks):
    """The cache element a write of bf16 ``x`` stores, as float64: ``KV_FMT(fp32(x) [/ ks])`` -- the
    fp32 quotient mirrored exactly (one IEEE division), so the reference reads what the stage writes.
    ``p``: the op_params in force."""
    torch = _torch()
    v = x.to(torch.float32)
    if p["kv_scale"]:
        v = v / torch.tensor(ks, dtype=torch.float32)
    return v.to(_cache_dtype(p)).to(torch.float64)


def _read(p, stored, ks):
    """What reading stored cache elements yields: ``KV_READ_FMT(fp32(stored) [* ks])`` (one fp32
    product, mirrored exactly). ``p``: the op_params in force."""
    torch = _torch()
    v = stored.to(torch.float32)
    if p["kv_scale"]:
        v = v * torch.tensor(ks, dtype=torch.float32)
    return _round(v, p["kv_read_fmt"]).to(torch.float64)


def _softmax64(name, logits, C, n_split, p):
    """The backend's split tiled online softmax over one row, float64: ``logits`` [H, n], ``C``
    [n, latent] (V = the latent). Splits of ceil(n / n_split) positions, tiles of ``tile`` from each
    split's start, the numerator rounded to ``p_fmt`` (from fp32, as the kernel converts), the
    denominator not; each split normalised by its own max, combined at the end."""
    torch = _torch()
    n, tile = logits.shape[1], int(p["tile"])
    seg = max(1, -(-n // n_split))
    parts = []
    for a in range(0, n, seg):
        b = min(a + seg, n)
        m = torch.full((logits.shape[0], 1), float("-inf"), dtype=torch.float64)
        den = torch.zeros((logits.shape[0], 1), dtype=torch.float64)
        acc = torch.zeros((logits.shape[0], C.shape[1]), dtype=torch.float64)
        for t in range(a, b, tile):
            z = min(t + tile, b)
            st = logits[:, t:z]
            nm = torch.maximum(m, st.max(-1, keepdim=True).values)
            pr = (st - nm).exp()
            alpha = (m - nm).exp()
            acc = acc * alpha + _round(pr, p["p_fmt"]) @ C[t:z]
            den = den * alpha + pr.sum(-1, keepdim=True)
            m = nm
        parts.append((m, den, acc))
    om = parts[0][0]
    for m, _, _ in parts[1:]:
        om = torch.maximum(om, m)
    w = [(m - om).exp() for m, _, _ in parts]
    return sum(a * wi for wi, (_, _, a) in zip(w, parts)) / sum(d * wi for wi, (_, d, _) in zip(w, parts))


def _softmax64_masked(logits, C, n_split, p, valid):
    """:func:`_softmax64` over an entry sequence some of whose entries attend nothing (``valid`` False:
    an index-list entry outside [0, L)): splits and tiles are over the entries, a skipped entry has no
    score and no weight, a tile / split without any attended entry leaves its state empty."""
    torch = _torch()
    n, tile = logits.shape[1], int(p["tile"])
    seg = max(1, -(-n // n_split))
    parts = []
    for a in range(0, n, seg):
        b = min(a + seg, n)
        m = torch.full((logits.shape[0], 1), float("-inf"), dtype=torch.float64)
        den = torch.zeros((logits.shape[0], 1), dtype=torch.float64)
        acc = torch.zeros((logits.shape[0], C.shape[1]), dtype=torch.float64)
        for t in range(a, b, tile):
            z = min(t + tile, b)
            v = valid[t:z]
            if not bool(v.any()):
                continue
            st, ct = logits[:, t:z][:, v], C[t:z][v]
            nm = torch.maximum(m, st.max(-1, keepdim=True).values)
            pr = (st - nm).exp()
            alpha = (m - nm).exp()
            acc = acc * alpha + _round(pr, p["p_fmt"]) @ ct
            den = den * alpha + pr.sum(-1, keepdim=True)
            m = nm
        if torch.isfinite(m).all():
            parts.append((m, den, acc))
    om = parts[0][0]
    for m, _, _ in parts[1:]:
        om = torch.maximum(om, m)
    w = [(m - om).exp() for m, _, _ in parts]
    return sum(a * wi for wi, (_, _, a) in zip(w, parts)) / sum(d * wi for wi, (_, d, _) in zip(w, parts))


def _entries(name, inputs, r, L, device=None):
    """Row ``r``'s walk of an index-list shape: (attended mask, position clamped to 0 where not) of its first
    ``min(L, n_sel)`` entries."""
    torch = _torch()
    ent = inputs[IDX_PORT][r, :min(int(L), int(SHAPES[name]["n_sel"]))].to(torch.int64)
    if device is None:
        ent = ent.detach().cpu()
    valid = (ent >= 0) & (ent < int(L))
    return valid, torch.where(valid, ent, torch.zeros_like(ent))


def _ref64(name, layer, inputs, kv, over=None):
    """``ref64`` with ``over`` replacing op_params entries (the L1 check's counter-proofs) and two
    bench-only switches: ``fold=False`` (attend the stale cache at the current position) and
    ``weights`` = a ``(W_UK [H, P, L], W_UV [H, L, V])`` pair to use instead of the layer's."""
    torch = _torch()
    s, p = _cfg(name)
    over = dict(over or {})
    fold = over.pop("fold", True)
    wpair = over.pop("weights", None)
    p.update(over)
    f64 = lambda t: t.detach().cpu().to(torch.float64)  # noqa: E731
    mla = layer.self_attn.mla_attn
    ks = float(mla._k_scale) if p["kv_scale"] else 1.0
    wk = f64(wpair[0] if wpair else mla.W_UK_T)
    wv = f64(wpair[1] if wpair else mla.W_UV) if s["absorb_out"] == "in_kernel" else None
    B = int(p["block_size"])

    pristine = _as_float(name, kv.pristine.cpu(), torch.float64)        # stored values
    lat, rope = _pages(name, pristine)
    exp_cache = pristine.clone()
    elat, erope = _pages(name, exp_cache)
    qn, qp = f64(inputs["q_nope"]), f64(inputs["q_pe"])
    kvc, kpe = inputs["kv_c"].detach().cpu(), inputs["k_pe"].detach().cpu()
    n_split = n_splits(p, walk_lens(name, kv.lens))
    outs = []
    for r, n in enumerate(kv.lens):
        if is_index_list(name):
            outs.append(_ref64_index_row(name, p, r, n, inputs, kv, lat, rope, elat, erope, ks, wk, wv, qn, qp,
                                         kvc, kpe, n_split, fold))
            continue
        pos = torch.arange(n)
        pages = torch.tensor(kv.bt_host[r], dtype=torch.int64)[pos // B]
        C, K = lat[pages, pos % B].clone(), rope[pages, pos % B].clone()  # stored, [n, L] / [n, R]
        slot = kv.slot_host[r]
        if slot >= 0:
            sc, sp = _stored(p, kvc[r], ks), _stored(p, kpe[r], ks)
            if fold:
                C[n - 1], K[n - 1] = sc, sp
            elat[slot // B, slot % B], erope[slot // B, slot % B] = sc, sp
        C, K = _read(p, C, ks), _read(p, K, ks)
        q_lat = _round(torch.einsum("hp,hpl->hl", qn[r], wk), p["q_lat_fmt"])
        logits = (q_lat @ C.T + qp[r] @ K.T) * float(p["scale"])
        o = _softmax64(name, logits, C, n_split, p)                          # [H, L]
        if s["absorb_out"] == "in_kernel":
            outs.append(torch.einsum("hl,hlv->hv", _round(o, p["o_lat_fmt"]), wv).reshape(-1))
        else:
            outs.append(o)
    return (torch.stack(outs), exp_cache)


def _ref64_index_row(name, p, r, L, inputs, kv, lat, rope, elat, erope, ks, wk, wv, qn, qp, kvc, kpe, n_split,
                     fold):
    """One row of :func:`_ref64` for an index-list shape: the attended entries' stored values (the current
    token's as the cache stores them where an entry names L - 1 and the row writes), the masked split
    softmax over the entries, the v projection. Also writes the expected cache (``elat`` / ``erope``)."""
    torch = _torch()
    s, _ = _cfg(name)
    B = int(p["block_size"])
    valid, pos = _entries(name, inputs, r, L)
    pages = torch.tensor(kv.bt_host[r], dtype=torch.int64)[pos // B]
    C, K = lat[pages, pos % B].clone(), rope[pages, pos % B].clone()   # stored, [n, L] / [n, R]
    slot = kv.slot_host[r]
    if slot >= 0:
        sc, sp = _stored(p, kvc[r], ks), _stored(p, kpe[r], ks)
        if fold:
            cur = valid & (pos == L - 1)
            C[cur], K[cur] = sc, sp
        elat[slot // B, slot % B], erope[slot // B, slot % B] = sc, sp
    C, K = _read(p, C, ks), _read(p, K, ks)
    q_lat = _round(torch.einsum("hp,hpl->hl", qn[r], wk), p["q_lat_fmt"])
    logits = (q_lat @ C.T + qp[r] @ K.T) * float(p["scale"])
    o = _softmax64_masked(logits, C, n_split, p, valid)                 # [H, L]
    if s["absorb_out"] == "in_kernel":
        return torch.einsum("hl,hlv->hv", _round(o, p["o_lat_fmt"]), wv).reshape(-1)
    return o


def ref64(name, layer, inputs, kv):
    """The float64 reference: the output, then the expected cache (the pristine cache with the current
    token's latent / rope key at its slot, as the cache format stores them)."""
    return _ref64(name, layer, inputs, kv)


# ---------------------------------------------------------------------------
# the native: the same backend algorithm in torch fp32
# ---------------------------------------------------------------------------

def _row_native(logits, C, n_split, p):
    """One row of the split tiled online softmax in fp32, each split in one pass of tensor ops.

    Within a split the sequential recurrence telescopes: with running maxima ``m_j`` over its tiles,
    ``acc = sum_j round(P(S_j - m_j)) @ C_j * exp(m_j - m_last)`` and ``den = sum_j sum P(S_j - m_j) *
    exp(m_j - m_last)`` (the backend starts each split at e_max = -inf, e_sum = 0)."""
    torch = _torch()
    H, n = logits.shape
    tile = int(p["tile"])
    seg = max(1, -(-n // n_split))
    ms, dens, accs = [], [], []
    for a in range(0, n, seg):
        b = min(a + seg, n)
        nt = -(-(b - a) // tile)
        pad = nt * tile - (b - a)
        S, Cs = logits[:, a:b], C[a:b]
        if pad:
            S = torch.cat([S, S.new_full((H, pad), float("-inf"))], 1)
            Cs = torch.cat([Cs, Cs.new_zeros((pad, C.shape[1]))], 0)
        S = S.view(H, nt, tile)
        m = torch.cummax(S.amax(-1), dim=1).values                              # [H, nt]
        P = (S - m[..., None]).exp()
        w = (m - m[:, -1:]).exp()
        Pw = _round(P, p["p_fmt"]) * w[..., None]                               # [H, nt, tile]
        accs.append(Pw.reshape(H, -1) @ Cs)
        dens.append((P.sum(-1) * w).sum(1))
        ms.append(m[:, -1])
    M = torch.stack(ms)
    om = M.amax(0)
    sw = (M - om).exp()
    return (torch.stack(accs) * sw[..., None]).sum(0) / (torch.stack(dens) * sw).sum(0)[:, None]


def _row_native_masked(logits, C, n_split, p):
    """:func:`_row_native` where some entries attend nothing (their logits are -inf): a tile / split with
    no attended entry contributes nothing (the -inf maxima are kept out of every exp)."""
    torch = _torch()
    H, n = logits.shape
    tile = int(p["tile"])
    seg = max(1, -(-n // n_split))
    ms, dens, accs = [], [], []
    for a in range(0, n, seg):
        b = min(a + seg, n)
        nt = -(-(b - a) // tile)
        pad = nt * tile - (b - a)
        S, Cs = logits[:, a:b], C[a:b]
        if pad:
            S = torch.cat([S, S.new_full((H, pad), float("-inf"))], 1)
            Cs = torch.cat([Cs, Cs.new_zeros((pad, C.shape[1]))], 0)
        S = S.view(H, nt, tile)
        m = torch.cummax(S.amax(-1), dim=1).values                              # [H, nt], -inf = none yet
        safe = torch.where(torch.isneginf(m), torch.zeros_like(m), m)
        P = (S - safe[..., None]).exp()
        last = safe[:, -1:]
        w = torch.where(torch.isneginf(m), torch.zeros_like(m), (m - last).exp())
        Pw = _round(P, p["p_fmt"]) * w[..., None]
        accs.append(Pw.reshape(H, -1) @ Cs)
        dens.append((P.sum(-1) * w).sum(1))
        ms.append(m[:, -1])
    M = torch.stack(ms)
    om = M.amax(0)
    sw = torch.where(torch.isneginf(M), torch.zeros_like(M), (M - om).exp())
    return (torch.stack(accs) * sw[..., None]).sum(0) / (torch.stack(dens) * sw).sum(0)[:, None]


def native(name):
    """``s_<id>(layer, **inputs)`` for the synthetic stage: the backend algorithm in torch -- the cache
    write (concat_and_cache_mla), the bmm through W_UK_T, the split decode kernel reading the cache,
    the bmm through W_UV."""
    def fn(layer, **inputs):
        torch = _torch()
        s, p = _cfg(name)
        kv = inputs["kv"]
        mla = layer.self_attn.mla_attn
        B = int(p["block_size"])
        dt = _cache_dtype(p)
        lat, rope = _pages(name, kv.cache.view(dt))
        kvc, kpe = inputs["kv_c"].float(), inputs["k_pe"].float()
        if p["kv_scale"]:
            kvc, kpe = kvc / mla._k_scale, kpe / mla._k_scale
        for r, slot in enumerate(kv.slot_host):
            if slot >= 0:
                lat[slot // B, slot % B] = kvc[r].to(dt)
                rope[slot // B, slot % B] = kpe[r].to(dt)
        q_lat = _round(torch.bmm(inputs["q_nope"].float().transpose(0, 1), mla.W_UK_T.float()), p["q_lat_fmt"])
        q_lat = q_lat.transpose(0, 1)                                            # [w, H, L]
        qp = inputs["q_pe"].float()
        n_split = n_splits(p, walk_lens(name, kv.lens))
        o = []
        for r, n in enumerate(kv.lens):
            if is_index_list(name):
                # the sparse backend: the first min(L, n_sel) entries of the index list, -1 entries masked
                valid, pos = _entries(name, inputs, r, n, device=kv.cache.device)
                pages = kv.md.block_table[r].to(torch.int64)[pos // B]
                C, K = lat[pages, pos % B].float(), rope[pages, pos % B].float()
                if p["kv_scale"]:
                    C, K = C * mla._k_scale, K * mla._k_scale
                C, K = _round(C, p["kv_read_fmt"]), _round(K, p["kv_read_fmt"])
                logits = (q_lat[r] @ C.T + qp[r] @ K.T) * float(p["scale"])
                logits = logits.masked_fill(~valid[None, :], float("-inf"))
                o.append(_row_native_masked(logits, C, n_split, p))
                continue
            pos = torch.arange(n, device=kv.cache.device)
            pages = kv.md.block_table[r].to(torch.int64)[pos // B]
            C, K = lat[pages, pos % B].float(), rope[pages, pos % B].float()
            if p["kv_scale"]:
                C, K = C * mla._k_scale, K * mla._k_scale
            C, K = _round(C, p["kv_read_fmt"]), _round(K, p["kv_read_fmt"])
            logits = (q_lat[r] @ C.T + qp[r] @ K.T) * float(p["scale"])
            o.append(_row_native(logits, C, n_split, p))
        o = torch.stack(o)                                                       # [w, H, L]
        if s["absorb_out"] != "in_kernel":
            return (o.to(torch.bfloat16),)
        ov = torch.bmm(_round(o, p["o_lat_fmt"]).transpose(0, 1), mla.W_UV.float())    # [H, w, V]
        return (ov.transpose(0, 1).reshape(o.shape[0], -1).to(torch.bfloat16),)
    return fn


def estimate(name, *, gfx="gfx942", width=None):
    """``params.derive`` for this shape (what template_gate records next to the gate result)."""
    params = _by_path("params", os.path.join(HERE, "params.py"))
    return params.derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


def flops(name, ctx, width):
    """Rough work per call (absorb, scores, accumulate, v projection), for a cost-per-element read."""
    s, _ = _cfg(name)
    n = sum(walk_lens(name, row_lens(name, ctx, width)))
    per_head = 2.0 * s["nope"] * s["latent"] * width + 2.0 * n * (2 * s["latent"] + s["rope"])
    if s["absorb_out"] == "in_kernel":
        per_head += 2.0 * s["latent"] * s["v_dim"] * width
    return s["n_heads"] * per_head
