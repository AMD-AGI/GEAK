"""op template ``sparse_indexer`` -- the synthetic op this template is verified on.

``template_gate.py`` builds a stage task per entry of :data:`SHAPES` out of this module: the stage spec
and tolerances, a stand-in layer (the indexer reads no layer weight), a paged index-key cache of random
contents with exact ties planted in it (duplicated key rows / blocks), the float64 judgment reference
(every candidate's float64 score from the stored bytes, its band and its forced flag:
``ref_stage_lib.index_set_ref``; plus the expected cache with a folded write) and ``native``, a torch
implementation of the backend algorithm (fp32 logits, ``torch.topk``, canonicalised) that serves as the
baseline leg and the speed denominator.

The index output is an **index set** (task book I2.4): it is judged as a set against the float64 scores
(``ref_stage_lib.index_set_violations``), its scores output against the float64 scores of the selected
candidates (``index_set_scores_err``). ``template.md`` spells out the rule and the band derivation.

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


FNUZ = "fp8_e4m3fnuz"

# Each entry is one verified configuration: dims, widths, contexts (the length of row 0; row r holds
# ctx + ROW_STEP * r positions, the current token included), ``op_params`` (what the backend does; the
# params.py input) and the bench's own knobs: ``pad_rows`` (CUDA-graph padding rows, slot -1, with a fold),
# ``scores`` (the stage also outputs the selected places' scores), ``out3`` (the index output is
# [rows, heads, k]), ``k_new_fmt`` (the fold's input key format), ``page_pad`` (bytes / elements of padding
# per cache page).
SHAPES = {
    "glm_tp4_fp8_shuffle16": {
        "why": "GLM-5.1-FP8 DSA indexer on vLLM ROCm (rocm_aiter_sparse_attn_indexer, MI300X gfx942): 32 index heads "
               "replicated per TP4 rank, dim 128, token top-2048 of sum_h w_h relu(k_scale q_h . k) with fp8 e4m3fnuz "
               "q / k and an fp32 per-token scale, the 16-token shuffled cache page (2112 B: [1][8][16 tok][16 B] values "
               "then 16 fp32 scales), the current token's key quantised (ue8m0, FP8_MAX 224) and written by the stage "
               "(fold), fp32 logits, the selected scores output",
        "from_test_model": True,
        "n_heads": 32, "head_dim": 128, "widths": [1], "contexts": [1024, 20480, 131072],
        "op_params": {"granularity": "token", "block_size": 1, "score": "relu_weighted_sum", "topk": 2048,
                      "force_first": 0, "force_local": 0, "q_fmt": FNUZ, "k_fmt": FNUZ,
                      "k_scale": "fp32_per_token", "k_layout": "shuffle16", "cache_block": 16, "bt_stride": 8200,
                      "max_len": 131200, "kv_write": "fold", "k_quant": "ue8m0", "fp8_max": 224.0},
        "pad_rows": [], "scores": True, "out3": False, "k_new_fmt": "fp32", "page_pad": 0,
    },
    "minimax_tp4_blockmax_bf16": {
        "why": "MiniMax-M3 lightning indexer on vLLM AMD Path A (Triton minimax_m3_index_decode, MI300X): one index head "
               "per TP4 rank (4 heads sharded like the kv heads), dim 128, block-max scores over 128-token blocks, top-16 "
               "blocks with the local (current) block forced and no first block, a bf16 [pages][128][128] cache read "
               "with its row strides, the cache written before the stage (kv_write none)",
        "from_test_model": False,
        "n_heads": 1, "head_dim": 128, "widths": [1], "contexts": [1024, 20480, 131072],
        "op_params": {"granularity": "block", "block_size": 128, "score": "block_max", "topk": 16,
                      "force_first": 0, "force_local": 1, "q_fmt": "bf16", "k_fmt": "bf16", "k_scale": "",
                      "k_layout": "rows", "cache_block": 128, "bt_stride": 1025, "max_len": 131200,
                      "kv_write": "none"},
        "pad_rows": [], "scores": False, "out3": False, "k_new_fmt": "", "page_pad": 0,
    },
    "dsv4like_flat_fp8_w2": {
        "why": "a DeepSeek-V4-like token indexer (64 index heads x 128, top-512 of the relu-weighted sum) on a block-flat "
               "fp8 cache ([64 tok][128] values then 64 fp32 scales, a padded 64-token page), two rows, a context "
               "below top-k (all candidates + -1 padding), one above the filter span (the two-level selection), "
               "the cache already written (kv_write none), scores output",
        "from_test_model": False,
        "n_heads": 64, "head_dim": 128, "widths": [2], "contexts": [100, 700, 3000, 12000],
        "op_params": {"granularity": "token", "block_size": 1, "score": "relu_weighted_sum", "topk": 512,
                      "force_first": 0, "force_local": 0, "q_fmt": FNUZ, "k_fmt": FNUZ,
                      "k_scale": "fp32_per_token", "k_layout": "flat", "cache_block": 64, "bt_stride": 260,
                      "max_len": 16384, "kv_write": "none"},
        "pad_rows": [], "scores": True, "out3": False, "k_new_fmt": "", "page_pad": 64,
    },
    "blockmax_h4_first1_local2_w3": {
        "why": "a synthetic block-max indexer with 4 heads selecting independently ([rows, 4, 8] output), 64-token "
               "blocks, the first block and the last two forced, dim 64, a bf16 rows cache with padded positions and "
               "pages, three rows (one shorter than a block-count of top-k), scores output",
        "from_test_model": False,
        "n_heads": 4, "head_dim": 64, "widths": [3], "contexts": [60, 700, 2500],
        "op_params": {"granularity": "block", "block_size": 64, "score": "block_max", "topk": 8,
                      "force_first": 1, "force_local": 2, "q_fmt": "bf16", "k_fmt": "bf16", "k_scale": "",
                      "k_layout": "rows", "cache_block": 64, "bt_stride": 48, "max_len": 3000, "kv_write": "none"},
        "pad_rows": [], "scores": True, "out3": True, "k_new_fmt": "", "page_pad": 64, "pos_pad": 8,
    },
    "relu_bf16_rows_fold_block4_w2": {
        "why": "a synthetic relu-weighted-sum indexer on a bf16 rows cache (8 heads x 64, no scale) selecting top-64 "
               "blocks of 4 tokens (the block max of the token scores), the first two blocks forced, the current "
               "token's bf16 key cast into the cache by the stage (fold) and a CUDA-graph padding row (slot -1)",
        "from_test_model": False,
        "n_heads": 8, "head_dim": 64, "widths": [2], "contexts": [30, 300, 2000],
        "op_params": {"granularity": "block", "block_size": 4, "score": "relu_weighted_sum", "topk": 64,
                      "force_first": 2, "force_local": 0, "q_fmt": "bf16", "k_fmt": "bf16", "k_scale": "",
                      "k_layout": "rows", "cache_block": 32, "bt_stride": 70, "max_len": 2100,
                      "kv_write": "fold", "k_quant": "cast", "fp8_max": 0.0},
        "pad_rows": [1], "scores": False, "out3": False, "k_new_fmt": "bf16", "page_pad": 32,
    },
}

STAGE_ID = "sparse_indexer"
ROW_STEP = 5                    # row r holds ctx + ROW_STEP * r positions (the current token included)
U32 = 2.0 ** -24
DUP_EVERY = 48                  # one planted exact tie (a duplicated key row / block) per this many candidates


def shape_names(include_test_model=True):
    return [k for k, v in SHAPES.items() if include_test_model or not v["from_test_model"]]


def _cfg(name):
    s = SHAPES[name]
    return s, dict(s["op_params"])


def _block(p):
    return int(p["block_size"]) if p["granularity"] == "block" else 1


def k_strides(name):
    """``op_params["k_strides"]`` of a shape: page bytes (packed layouts) or {page, pos} elements (rows)."""
    s, p = _cfg(name)
    cb, D = int(p["cache_block"]), s["head_dim"]
    if p["k_layout"] in ("shuffle16", "flat"):
        return {"page": cb * (D + 4) + s["page_pad"]}
    pos = D + s.get("pos_pad", 0)
    return {"page": cb * pos + s["page_pad"], "pos": pos}


def op_params(name):
    _, p = _cfg(name)
    p["k_strides"] = k_strides(name)
    return p


def widths(name):
    return list(SHAPES[name]["widths"])


def contexts(name):
    return list(SHAPES[name]["contexts"])


def row_lens(name, ctx, width):
    return [int(ctx) + ROW_STEP * r for r in range(int(width))]


def n_cand(p, L):
    return -(-int(L) // _block(p))


# ---------------------------------------------------------------------------
# tolerances
# ---------------------------------------------------------------------------

def band_factor(name):
    """``c`` of the band ``b = c * u32 * A`` (template.md, "The judgment"): ``8 sqrt(D)`` covers the fp32 dot of D
    exact products in any summation order (the random-sum form of ref_stage_lib.dot, 8 standard deviations, on
    the L1 magnitude A -- itself an over-estimate of the L2 one), ``H`` the fp32 head sum (worst case), 2 the k
    scale and head weight multiplies."""
    s, p = _cfg(name)
    D, H = s["head_dim"], s["n_heads"]
    if p["score"] == "relu_weighted_sum":
        return 8.0 * math.sqrt(D) + H + 2.0
    return 8.0 * math.sqrt(D) + 2.0


def tol(name):
    """The scores output's ``numerics`` entry (its error: ``index_set_scores_err``, relative to |s| + RMS of
    the selected scores). Only roundings whose inputs differ between the stage and the float64 reference are
    terms: the fp32 dot (its products are exact: fp8 x fp8 and bf16 x bf16 fit an fp32), the k scale and the
    head weight multiplies and the fp32 head sum (relu_weighted_sum); the error is the worst over the selected
    places, so the dot's random-sum term carries the tail factor of a maximum. The stored key bytes are the same on
    both sides (the fold's quantised key included: the reference rebuilds the very bytes), so they are not
    terms; the block max of several candidates adds none."""
    L = _lib()
    s, p = _cfg(name)
    k = int(p["topk"]) * (s["n_heads"] if p["score"] == "block_max" else 1)
    tail = math.sqrt(2.0 * math.log(2.0 * k))
    parts = [L.dot(s["head_dim"], "fp32", what="q . k (exact products)").scaled(
        tail, f"the worst of the {k} selected places of a row: sqrt(2 ln(2k)) standard deviations of the "
              f"random-sum error")]
    if p["score"] == "relu_weighted_sum":
        parts.append(L.Bound(U32, ["k scale multiply in fp32"]))
        parts.append(L.Bound(U32, ["head weight multiply in fp32"]))
        parts.append(L.dot(s["n_heads"], "fp32", what="head sum"))
    return L.compose(*parts).as_tol()


def index_numerics(name):
    """The index output's ``numerics`` entry: the set judgment (ref_stage_lib.index_set_violations)."""
    _, p = _cfg(name)
    c = band_factor(name)
    mag = ("sum_h |w_h| * kscale_p * sum_d |q_hd k_pd|" if p["score"] == "relu_weighted_sum"
           else "sum_d |q_hd k_pd|")
    return {"index_set": {"rule": "sorted_rows_negative_last", "band": f"{c:.4g} * u32 * A_p",
                          "forced": {"first": p["force_first"], "local": p["force_local"]}},
            "tol": 1.0,
            "derivation": [
                "an index set: judged as a set (ref_stage_lib.index_set_violations), err = offending places, pass 0",
                f"candidate band b_p = c * u32 * A_p, A_p = {mag} (block candidates: the max over the block), "
                f"c = {c:.4g} = 8 sqrt(D) [fp32 dot of exact products, any order, 8 sigma of the sqrt(D) random-sum "
                f"form on the L1 magnitude]" + (" + H [fp32 head sum, worst case] + 2 [scale / weight multiplies]"
                                                 if p["score"] == "relu_weighted_sum" else " + 2"),
                "a swap is excused only between candidates whose scores are within their bands (a near tie) or "
                "equal (an exact tie, either order); forced candidates must be selected; canonical order "
                "(selected ascending, -1 padding last), count min(k, candidates)"]}


def kv_numerics(name):
    """The written cache's ``numerics``: exact. The reference rebuilds the stored bytes from the same fp32
    key with the same exact operations (an amax, one correctly rounded divide, a power-of-two ceiling, an
    exact scaling and the arch's fp8 round to nearest even; or the bf16 RNE cast)."""
    return _lib().exact("the current token's index key bytes (values + scale) at its slot, every other byte untouched")


# ---------------------------------------------------------------------------
# stage spec
# ---------------------------------------------------------------------------

def _ports(name, w):
    s, p = _cfg(name)
    H, D = s["n_heads"], s["head_dim"]
    port = lambda n, shape, dt, lay: {"name": n, "shape": shape, "dtype": dt, "layout": lay, "rank": "own"}  # noqa: E731
    ins = [port("q", f"[{w}, {H}, {D}]", p["q_fmt"], "heads")]
    if p["score"] == "relu_weighted_sum":
        ins.append(port("weights", f"[{w}, {H}]", "fp32", "rows"))
    if p["kv_write"] == "fold":
        ins.append(port("k_new", f"[{w}, {D}]", s["k_new_fmt"], "rows"))
    oshape = f"[{w}, {H}, {p['topk']}]" if s["out3"] else f"[{w}, {p['topk']}]"
    outs = [port("topk_indices", oshape, "int32", "rows")]
    if s["scores"]:
        outs.append(port("topk_scores", oshape, "fp32", "rows"))
    return ins, outs


def op_spec(name, *, width=None):
    """The part of a stage's ``op_spec.json`` ``params.derive`` reads."""
    s, _ = _cfg(name)
    w = int(width or s["widths"][0])
    ins, outs = _ports(name, w)
    return {"stage": STAGE_ID, "layer_kind": f"template_{name}",
            "native_op": f"synthetic sparse-attention indexer (score + top-k index set) ({s['why']})",
            "inputs": ins, "outputs": outs, "weights": [], "widths": [w], "dtype": "bf16", "regime": "decode"}


def stage_spec(name, *, width=None):
    """The synthetic ``stages.json`` entry: what the harness reads for shapes and numerics."""
    s, p = _cfg(name)
    o = op_spec(name, width=width)
    t = tol(name)
    idx = o["outputs"][0]["name"]
    num = {idx: index_numerics(name)}
    outs = [dict(o["outputs"][0], tol=1.0)]
    if s["scores"]:
        sc = o["outputs"][1]["name"]
        num[sc] = dict(t, index_set_scores={"of": idx})
        outs.append(dict(o["outputs"][1], tol=t["tol"]))
    spec = {"id": STAGE_ID, "tp": 1, "native_op": o["native_op"], "inputs": o["inputs"], "outputs": outs,
            "weights": [], "kv": True, "consumes": [x["name"] for x in o["inputs"]],
            "produces": [x["name"] for x in outs], "numerics": num}
    if p["kv_write"] == "fold":
        spec["kv_write"] = {"name": "index_k_cache", "numerics": kv_numerics(name)}
    return spec


# ---------------------------------------------------------------------------
# the synthetic layer, inputs and paged cache
# ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def _fp8(fmt):
    torch = _torch()
    return {"fp8_e4m3fnuz": torch.float8_e4m3fnuz, "fp8_e4m3": torch.float8_e4m3fn}[fmt]


def _qdtype(p):
    torch = _torch()
    return torch.bfloat16 if p["q_fmt"] == "bf16" else _fp8(p["q_fmt"])


def Layer(name, device):
    """Stands in for the framework layer: the indexer reads no layer tensor (its query, weights and key are
    projected by the stages before it). A real ``torch.nn.Module`` so the candidate leg's fence works."""
    torch = _torch()

    class _Mod(torch.nn.Module):
        def forward(self, *a, **k):
            raise RuntimeError("the synthetic layer has no implementation")

    layer = _Mod()
    layer.indexer = _Mod()
    return layer.eval()


class KV:
    """A paged index-key cache, its pristine copy, and the block table / lengths / slots of the step."""

    class _MD:
        def __init__(self, bt, seq, slots):
            self.block_table, self.seq_lens, self.slot_mapping = bt, seq, slots

    def __init__(self, cache, bt, seq, slots, lens, slot_host, bt_host):
        self.cache, self.pristine = cache, cache.clone()
        self.md = KV._MD(bt, seq, slots)
        self.seq_lens, self.slots = seq, slots
        # Host mirrors: nothing on the reference / native path reads device memory back (graph capture).
        self.lens = [int(x) for x in lens]
        self.slot_host = [int(x) for x in slot_host]
        self.bt_host = [list(r) for r in bt_host]


def _views(name, cache):
    """``(vals5_or_3, scales, tok)``: views of a cache tensor. Packed (uint8 [pages, page_bytes]): the fp8 value
    bytes as a writable view whose ``tok(page, t)`` index gives a token's D bytes in dim order, the fp32
    scales [pages, cb]; rows (bf16 [pages, page_elems]): [pages, cb, D] element view, no scales."""
    torch = _torch()
    s, p = _cfg(name)
    cb, D = int(p["cache_block"]), s["head_dim"]
    st = k_strides(name)
    if p["k_layout"] == "rows":
        flat = cache.view(-1)
        v = flat.as_strided((flat.numel() // st["page"], cb, D), (st["page"], st["pos"], 1), flat.storage_offset())
        return v, None, (lambda pg, t: (pg, t))
    P = cache.shape[0]
    vals = cache[:, :cb * D]
    if p["k_layout"] == "shuffle16":
        v = vals.unflatten(1, (cb // 16, D // 16, 16, 16)).permute(0, 1, 3, 2, 4)   # [P, cb/16, 16 tok, D/16, 16]
        tok = (lambda pg, t: (pg, t // 16, t % 16))
    else:
        v = vals.unflatten(1, (cb, D))
        tok = (lambda pg, t: (pg, t))
    sc = cache[:, cb * D:cb * D + 4 * cb].view(torch.float32)
    assert sc.shape == (P, cb)
    return v, sc, tok


def _tok_rows(name, cache_vals, pages):
    """Every token of ``pages`` (int64 [n]) as [n * cb, D] rows in dim order (a copy)."""
    s, p = _cfg(name)
    D = s["head_dim"]
    v = cache_vals[pages]
    return v.reshape(-1, D)


def make_kv(name, ctx, width, device, seed=0):
    """A cache of random contents with planted exact ties, and the block table mapping each row's positions
    into it.

    Rows take their pages back to front with a spare page in between, so a kernel that ignores the table or
    assumes consecutive pages fails here. Each row has duplicated key rows (token candidates) or blocks
    (block candidates): equal scores for every query, so exact ties are always on the bench. The current
    token's slot holds stale random bytes like every other: a folding stage must write it and must not read it."""
    torch = _torch()
    s, p = _cfg(name)
    cb, D = int(p["cache_block"]), s["head_dim"]
    B = _block(p)
    lens = row_lens(name, ctx, width)
    per = [-(-n // cb) for n in lens]
    n_pages = sum(per) + width + 1
    bt = torch.zeros((width, int(p["bt_stride"])), dtype=torch.int32)
    nxt, slots, rows = n_pages - 1, [], []
    for r in range(width):
        ids = list(range(nxt, nxt - per[r], -1))
        nxt -= per[r] + 1
        bt[r, :per[r]] = torch.tensor(ids, dtype=torch.int32)
        rows.append([int(x) for x in bt[r].tolist()])
        last = lens[r] - 1
        slots.append(-1 if r in s["pad_rows"] else ids[last // cb] * cb + last % cb)
    st = k_strides(name)
    g = torch.Generator(device="cpu").manual_seed(7001 + 13 * int(ctx) + seed)
    if p["k_layout"] == "rows":
        cache = (torch.randn((n_pages, st["page"]), generator=g) * 1.0).to(torch.bfloat16)
    else:
        cache = torch.randint(0, 256, (n_pages, st["page"]), generator=g, dtype=torch.int32).to(torch.uint8)
        vals, sc, _ = _views(name, cache)
        x = (torch.randn((n_pages, cb, D), generator=g) * 8.0).to(_fp8(p["k_fmt"])).view(torch.uint8)
        if p["k_layout"] == "shuffle16":
            vals.copy_(x.unflatten(1, (cb // 16, 16)).unflatten(3, (D // 16, 16)).permute(0, 1, 2, 3, 4))
        else:
            vals.copy_(x)
        e = torch.randint(3, 8, (n_pages, cb), generator=g)
        sc.copy_(torch.exp2(-e.to(torch.float32)))
    _plant_ties(name, cache, lens, rows, g)
    if p["kv_write"] == "fold":
        _poison_slots(name, cache, slots)
    return KV(cache.to(device), bt.to(device), torch.tensor(lens, dtype=torch.int32, device=device),
              torch.tensor(slots, dtype=torch.int64, device=device), lens, slots, rows)


def _poison_slots(name, cache, slots):
    """The stale bytes at a folding row's slot are NaN (scale 1): a stage that scores the current token from
    the cache instead of the key it writes gets a NaN score there (a padding row keeps random bytes: it does
    read the cache there)."""
    torch = _torch()
    s, p = _cfg(name)
    cb = int(p["cache_block"])
    vals, sc, tok = _views(name, cache)
    for slot in slots:
        if slot < 0:
            continue
        pg, t = slot // cb, slot % cb
        if p["k_layout"] == "rows":
            vals[pg, t] = float("nan")
        else:
            vals[tok(pg, t)] = 0x80 if p["k_fmt"] == "fp8_e4m3fnuz" else 0x7F
            sc[pg, t] = 1.0


def _plant_ties(name, cache, lens, rows, g):
    """Duplicate a key row (token candidates) or a whole block (block candidates) every ~DUP_EVERY
    candidates of each row, never onto the current token's position."""
    torch = _torch()
    s, p = _cfg(name)
    cb = int(p["cache_block"])
    B = _block(p)
    vals, sc, tok = _views(name, cache)
    for r, L in enumerate(lens):
        nb = (L - 1) // B                       # whole candidates strictly before the current token's
        if nb < 2:
            continue
        n_dup = max(1, nb // DUP_EVERY)
        src = torch.randint(0, nb, (n_dup,), generator=g).tolist()
        dst = torch.randint(0, nb, (n_dup,), generator=g).tolist()
        for a, b in zip(src, dst):
            if a == b:
                continue
            for j in range(B):
                pa, pb = a * B + j, b * B + j
                ia, ib = tok(rows[r][pa // cb], pa % cb), tok(rows[r][pb // cb], pb % cb)
                vals[ib] = vals[ia]
                if sc is not None:
                    sc[rows[r][pb // cb], pb % cb] = sc[rows[r][pa // cb], pa % cb]


def make_inputs(name, ctx, width, device, seed=0):
    """The index query of every head, the head weights and (fold) the current token's key, redrawn per seed."""
    torch = _torch()
    s, p = _cfg(name)
    g = torch.Generator(device="cpu").manual_seed(5501 + seed)
    H, D = s["n_heads"], s["head_dim"]
    gain = 8.0 if p["q_fmt"] != "bf16" else 1.0
    out = {"q": (torch.randn((width, H, D), generator=g) * gain).to(_qdtype(p)).to(device)}
    if p["score"] == "relu_weighted_sum":
        out["weights"] = (torch.randn((width, H), generator=g) * 0.1).to(device)
    if p["kv_write"] == "fold":
        dt = torch.float32 if s["k_new_fmt"] == "fp32" else torch.bfloat16
        out["k_new"] = (torch.randn((width, D), generator=g) * 2.0).to(dt).to(device)
    return out


def kv_reset(name, kv):
    """Put the cache back to its pristine contents (before every stage call)."""
    kv.cache.copy_(kv.pristine)


def kv_readback(name, kv):
    """The whole cache, float32: the bytes of a packed cache, the elements of a rows cache."""
    torch = _torch()
    return kv.cache.to(torch.float32)


# ---------------------------------------------------------------------------
# the current token's stored key (fold)
# ---------------------------------------------------------------------------

def pow2_ceil(s):
    """``2^ceil(log2(s))`` of positive fp32 ``s``, exactly (frexp: s = m 2^e, m in [0.5, 1))."""
    torch = _torch()
    m, e = torch.frexp(s)
    return torch.where(m == 0.5, s, torch.ldexp(torch.ones_like(s), e))


def quant_key(p, k):
    """``(values, scale)`` a fold stores for keys ``k`` [n, D] (fp32 / bf16): ``ue8m0``: per token
    ``s = 2^ceil(log2(max(amax, 1e-4) / FP8_MAX))`` (fp32 divide), ``fp8 = RNE(x / s)`` -> (fp8 tensor, fp32 s);
    ``cast``: (bf16(x), None)."""
    torch = _torch()
    x = k.to(torch.float32)
    if p["k_quant"] == "cast":
        return x.to(torch.bfloat16), None
    # python scalars, not host tensors: nothing here copies from the host (graph capture); an fp32 tensor op with
    # a python scalar runs in fp32 (1e-4 rounds to the fp32 1e-4 the backend's constant is; 224 is exact)
    amax = x.abs().amax(-1).clamp_min(1e-4)
    s = pow2_ceil(amax / float(p["fp8_max"]))
    return (x / s[:, None]).to(_fp8(p["k_fmt"])), s


def _write_token(name, cache, slot, vals, scale):
    """Store one token's key (``vals`` [D] of the cache element type, ``scale`` fp32 scalar tensor or None)
    at ``slot`` of ``cache`` in place."""
    torch = _torch()
    s, p = _cfg(name)
    cb = int(p["cache_block"])
    v, sc, tok = _views(name, cache)
    pg, t = slot // cb, slot % cb
    if p["k_layout"] == "rows":
        v[pg, t] = vals.to(v.dtype)
        return
    v[tok(pg, t)] = vals.view(torch.uint8).reshape(v[tok(pg, t)].shape)
    sc[pg, t] = scale


# ---------------------------------------------------------------------------
# the float64 reference
# ---------------------------------------------------------------------------

def _fp8_lut(fmt):
    torch = _torch()
    return torch.arange(256, dtype=torch.int32).to(torch.uint8).view(_fp8(fmt)).to(torch.float64)


def _row_keys64(name, cache_cpu, kv, r, p, k_new_cpu, *, fold=True, ignore_scale=False, layout=None):
    """Row ``r``'s stored keys as float64 ``(K [L, D], ks [L] or None)``: the cache bytes (the current token's
    replaced by the folded write unless the row is padding), decoded exactly."""
    torch = _torch()
    s, _ = _cfg(name)
    cb, D = int(p["cache_block"]), s["head_dim"]
    L = kv.lens[r]
    npg = -(-L // cb)
    pages = torch.tensor(kv.bt_host[r][:npg], dtype=torch.int64)
    if layout and layout != p["k_layout"]:
        # counter-proof: the bytes read with another packed layout's addressing
        alt = dict(p, k_layout=layout)
        vals, sc, _ = _views_p(name, cache_cpu, alt)
    else:
        vals, sc, _ = _views(name, cache_cpu)
    rowsv = vals[pages].reshape(-1, D)[:L]
    if p["k_fmt"] == "bf16":
        K = rowsv.to(torch.float64)
    else:
        K = _fp8_lut(p["k_fmt"])[rowsv.to(torch.int64)]
    ks = sc[pages].reshape(-1)[:L].to(torch.float64) if sc is not None and p["k_scale"] and not ignore_scale else None
    slot = kv.slot_host[r]
    if p["kv_write"] == "fold" and slot >= 0 and fold:
        q8, scale = quant_key(p, k_new_cpu[r:r + 1])
        K = K.clone()
        K[L - 1] = q8[0].to(torch.float64)
        if ks is not None:
            ks = ks.clone()
            ks[L - 1] = float(scale[0])
    return K, ks


def _views_p(name, cache, p):
    """``_views`` with explicit op_params (the layout counter-proof)."""
    torch = _torch()
    s, _ = _cfg(name)
    cb, D = int(p["cache_block"]), s["head_dim"]
    vals = cache[:, :cb * D]
    if p["k_layout"] == "shuffle16":
        v = vals.unflatten(1, (cb // 16, D // 16, 16, 16)).permute(0, 1, 3, 2, 4)
    else:
        v = vals.unflatten(1, (cb, D))
    sc = cache[:, cb * D:cb * D + 4 * cb].view(torch.float32)
    return v, sc, None


def _cand_scores64(name, p, K, ks, q, w, L, *, relu=True):
    """Float64 ``(scores [H_sel, N], band [H_sel, N])`` of one row's candidates."""
    torch = _torch()
    s, _ = _cfg(name)
    B = _block(p)
    c = band_factor(name)
    dots = K @ q.T                                          # [L, H]
    mag = K.abs() @ q.abs().T                               # [L, H]
    if ks is not None:
        dots, mag = dots * ks[:, None], mag * ks[:, None]
    if p["score"] == "relu_weighted_sum":
        tok = (torch.relu(dots) if relu else dots) @ w      # [L]
        tmag = mag @ w.abs()
        tok, tmag = tok[None], tmag[None]                   # [1, L]
    else:
        tok, tmag = dots.T, mag.T                           # [H, L]
    N = n_cand(p, L)
    if B > 1:
        pad = N * B - L
        tok = torch.cat([tok, tok.new_full((tok.shape[0], pad), float("-inf"))], 1).view(tok.shape[0], N, B).amax(-1)
        tmag = torch.cat([tmag, tmag.new_zeros((tmag.shape[0], pad))], 1).view(tmag.shape[0], N, B).amax(-1)
    return tok, c * U32 * tmag


def _forced(p, N, n_max):
    torch = _torch()
    f = torch.zeros(n_max, dtype=torch.bool)
    f[:min(int(p["force_first"]), N)] = True
    if int(p["force_local"]):
        f[max(0, N - int(p["force_local"])):N] = True
    return f


def _ref64(name, layer, inputs, kv, over=None):
    """``ref64`` with ``over`` replacing op_params entries and bench-only switches (the L1 check's
    counter-proofs): ``fold=False`` (the stale cache at the current position), ``ignore_scale``, ``relu=False``,
    ``layout`` (read the bytes with another packed layout)."""
    torch = _torch()
    s, p = _cfg(name)
    over = dict(over or {})
    fold = over.pop("fold", True)
    ignore_scale = over.pop("ignore_scale", False)
    relu = over.pop("relu", True)
    layout = over.pop("layout", None)
    p.update(over)
    L_ = _lib()
    cache_cpu = kv.pristine.detach().cpu()
    q = inputs["q"].detach().cpu().to(torch.float64)
    w = inputs["weights"].detach().cpu().to(torch.float64) if "weights" in inputs else None
    kn = inputs["k_new"].detach().cpu() if "k_new" in inputs else None
    H = s["n_heads"]
    h_sel = H if p["score"] == "block_max" else 1
    n_max = max(n_cand(p, L) for L in kv.lens)
    refs = []
    for r, L in enumerate(kv.lens):
        K, ks = _row_keys64(name, cache_cpu, kv, r, p, kn, fold=fold, ignore_scale=ignore_scale, layout=layout)
        sc, band = _cand_scores64(name, p, K, ks, q[r], None if w is None else w[r], L, relu=relu)
        N = sc.shape[1]
        full = torch.full((h_sel, n_max), float("-inf"), dtype=torch.float64)
        fb = torch.zeros((h_sel, n_max), dtype=torch.float64)
        full[:, :N], fb[:, :N] = sc, band
        forced = _forced(p, N, n_max)[None].expand(h_sel, n_max)
        refs.append(L_.index_set_ref(full, fb, forced))       # [h_sel, 3, n_max]
    ref = torch.stack(refs)                                    # [rows, h_sel, 3, n_max]
    if not s["out3"]:
        ref = ref[:, 0]
    outs = [ref]
    if s["scores"]:
        outs.append(ref.clone())
    if p["kv_write"] == "fold":
        exp_cache = cache_cpu.clone()
        for r, slot in enumerate(kv.slot_host):
            if slot >= 0:
                v, scale = quant_key(p, kn[r:r + 1])
                _write_token(name, exp_cache, slot, v[0], None if scale is None else scale[0])
        outs.append(exp_cache.to(torch.float32).to(torch.float64))
    return tuple(outs)


def ref64(name, layer, inputs, kv):
    """The float64 judgment references, one per output (the index set's [rows(, heads), 3, N]: scores, bands,
    forced flags; the scores output's the same), then the expected cache with a fold."""
    return _ref64(name, layer, inputs, kv)


# ---------------------------------------------------------------------------
# the native: the backend algorithm in torch fp32
# ---------------------------------------------------------------------------

def _native(name, layer, inputs, over=None):
    """The backend algorithm in torch: the fold's quantise + cache write, fp32 logits of every candidate from
    the cache (the exact fp8 / bf16 values, fp32 accumulation), forced candidates first, ``torch.topk``, the
    selection canonicalised (ascending, -1 padding). ``over``: counter-proof switches as in ``_ref64``
    (``ignore_scale``, ``relu=False``, ``drop_forced``)."""
    torch = _torch()
    s, p = _cfg(name)
    over = dict(over or {})
    ignore_scale = over.pop("ignore_scale", False)
    relu = over.pop("relu", True)
    drop_forced = over.pop("drop_forced", False)
    p.update(over)
    kv = inputs["kv"]
    dev = kv.cache.device
    H, D = s["n_heads"], s["head_dim"]
    cb, B, K = int(p["cache_block"]), _block(p), int(p["topk"])
    if p["kv_write"] == "fold":
        kn = inputs["k_new"]
        v, scale = quant_key(p, kn)
        for r, slot in enumerate(kv.slot_host):
            if slot >= 0:
                _write_token(name, kv.cache, slot, v[r], None if scale is None else scale[r])
    vals, sc, _ = _views(name, kv.cache)
    q = inputs["q"].to(torch.float32)
    w = inputs["weights"] if "weights" in inputs else None
    h_sel = H if p["score"] == "block_max" else 1
    idx_rows, sc_rows = [], []
    for r, L in enumerate(kv.lens):
        npg = -(-L // cb)
        pages = kv.md.block_table[r, :npg].to(torch.int64)
        Kr = vals[pages].reshape(-1, D)[:L]
        Kf = Kr.to(torch.float32) if p["k_fmt"] == "bf16" else Kr.view(_fp8(p["k_fmt"])).to(torch.float32)
        dots = Kf @ q[r].T                                         # [L, H] fp32
        if sc is not None and p["k_scale"] and not ignore_scale:
            dots = dots * sc[pages].reshape(-1)[:L, None]
        if p["score"] == "relu_weighted_sum":
            tok = ((torch.relu(dots) if relu else dots) * w[r][None]).sum(-1)[None]   # [1, L]
        else:
            tok = dots.T                                             # [H, L]
        N = n_cand(p, L)
        if B > 1:
            pad = N * B - L
            tok = torch.cat([tok, tok.new_full((tok.shape[0], pad), float("-inf"))], 1).view(-1, N, B).amax(-1)
        key = tok.clone()
        if not drop_forced:
            # python-int slices (a device bool mask would sync the host: no graph capture)
            key[:, :min(int(p["force_first"]), N)] = float("inf")
            if int(p["force_local"]):
                key[:, max(0, N - int(p["force_local"])):N] = float("inf")
        kk = min(K, N)
        top = torch.topk(key, kk, dim=-1).indices
        ids = top.sort(dim=-1).values
        got = torch.gather(tok, 1, ids)
        if kk < K:
            ids = torch.cat([ids, ids.new_full((h_sel, K - kk), -1)], 1)
            got = torch.cat([got, got.new_full((h_sel, K - kk), float("-inf"))], 1)
        idx_rows.append(ids.to(torch.int32))
        sc_rows.append(got)
    idx = torch.stack(idx_rows)                                    # [rows, h_sel, K]
    scr = torch.stack(sc_rows)
    if not s["out3"]:
        idx, scr = idx[:, 0], scr[:, 0]
    return (idx, scr.contiguous()) if s["scores"] else (idx,)


def native(name):
    """``s_<id>(layer, **inputs)`` for the synthetic stage: the backend algorithm in torch."""
    def fn(layer, **inputs):
        return _native(name, layer, inputs)
    return fn


def estimate(name, *, gfx="gfx942", width=None):
    """``params.derive`` for this shape (what template_gate records next to the gate result)."""
    params = _by_path("params", os.path.join(HERE, "params.py"))
    return params.derive(op_spec(name, width=width), op_params(name), gfx=gfx, width=width)


def flops(name, ctx, width):
    """Rough work per call: the q . k dots of every position and head."""
    s, _ = _cfg(name)
    n = sum(row_lens(name, ctx, width))
    return 2.0 * n * s["n_heads"] * s["head_dim"]
