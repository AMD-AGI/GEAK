#!/usr/bin/env python3
"""EXAMPLE (MKSLIM3 WP-T2): WRITTEN FOR SGLang 5d9c956f8e (0.0.0+g5d9c956f8e, DeepSeek-V4-Flash, gfx942; MKE2E T05).
The SGLang family of the sparse latent attention reference (recipe ``attn_sparse_latent_sgl``, stage ``attn``),
moved verbatim out of ``tools/contract_ref_emit_attn.py`` (whose vLLM family and shared helpers it imports). It encodes
how that SGLang build serves the layer's attention (cache layout, projection / compressor / indexer / decode / output
roundings, split rule; the comment block below, every point a ``ref`` parameter of the stage's native tables).

Loaded by ``tools/contract_ref_emit.py`` (``_load_families``) through ``tools/fw_examples.py`` (role ``ref_family``):
its ``@family`` registers the emitter. A missing / failing copy leaves the stage a stub with a ``Gap`` naming the
problem. For another SGLang build: copy it to ``W/contract/_work/fw/``, re-read the cited serving sources, adapt,
set ``WRITTEN_FOR`` and point ``MK_CONTRACT_FW_DIR`` at the copy (``references/framework_internals.md``).
"""
from __future__ import annotations

import math
from fractions import Fraction

from contract_ref_emit_attn import (FP8_FMTS, SCALE_BYTES, Gap, StageCode, _block_scale, _cdiv, _cu_count, _Err,
                                    _module, _num, _shape, _verify_q, call_widths, family, per_gfx)

WRITTEN_FOR = {"sglang": "5d9c956f8e (0.0.0+g5d9c956f8e, DeepSeek-V4-Flash, gfx942; MKE2E T05)"}

# ---------------------------------------------------------------------------
# SGLang family (recipe attn_sparse_latent_sgl, stage attn): the same layer attention as served by SGLang on gfx942.
#
# What differs from the vLLM family (tools/contract_ref_emit_attn.py; every point is a ``ref`` parameter of the
# stage's native tables, whose facts cite the serving source; nothing here names a model):
#   caches      bf16 latent rows (K = V, ``kv_format``): the window ring and the compressed entries are rows of one
#               unified tensor, recorded as two caches (``cache_paths``); no fp8 record encode / decode. Compressor
#               state rows hold the RAW projection (``state_holds``): the ape is added when pooling, in fp32, from
#               the layer's ape parameter in its load-time layout (``ape_layout``). Index keys are recorded as
#               logical rows (fp8 bytes then a 4-byte fp32 scale): the reference does not un-tile pages.
#   projection  the q latent is RMS-normed and STORED (``q_lora_store``), then the head GEMM quantises it itself (the
#               linear table's activation quant); heads: RMSNorm without weight, rope on the fp32 normed value
#               with the layer's bf16 cos / sin tables (``qk_rope_table`` / ``qk_rope_input``), one store.
#   compressor  projection stored ``proj_fmt`` (bf16 then fp32), pooling over the raw rows + ape, RMSNorm, rope at the
#               group start with the fp32 complex table, entry stored bf16; index key: Hadamard (natural order),
#               fp8 with a per-row fp32 scale max(floor, amax) / fp8_max (``index_key``).
#   indexer     index q: head GEMM of the stored q latent, rope (fp32 table), Hadamard, per-head fp8 with the scale
#               folded into the head weights in fp32 (``weight_fold``); logits sum_h w_h maxnum(q8_h . k_n, 0);
#               ``L.topk_ties`` (native rows only inside the tie band), walked ascending.
#   decode      ONE stream per query row (window rows in position order, then the compressed entries), split by
#               the kernel's tile partition: BLOCK_K tiles, ``tps = cdiv(n, S * BLOCK_K)`` tiles per split, empty
#               trailing splits skipped (``attend``; not ``L.split_decode_attention``'s per-segment slices); P
#               rounded for P.V only; the sink as a zero-value virtual key at the combine, the rank's slice of the
#               full sink vector (``sink_slice``). Split count: ``sgl_num_splits`` (fixed for the HCA ratio, else
#               the occupancy rule on the device CU count and the call's query rows T).
#   output      the decode output stored, inverse rope (fp32 table), stored; o_a with the weight as loaded (bf16,
#               no scale), o_b fp8 block GEMM, the partials all-reduced.
# Decode calls of T rows (T requests) and chain verify calls (R requests x Q tokens, in-block causal: token j's
# window rows, compressor groups and index keys of tokens 0 .. j recomputed in order, never read back) share one
# chain: a request block of Q tokens (Q = 1 for decode).
# ---------------------------------------------------------------------------

SGL_P_FMTS = ("bf16",)
# q_lora_store table value -> (store format, round_to mode). "bf16_trunc": the aiter rmsnorm (module_rmsnorm_quant)
# stores its bf16 output through opus fp32_to_bf16 with the build's OPUS_FP32_to_BF16_DEFAULT (2 = truncate on
# gfx94x); that kernel runs only for a bf16 q_norm weight (sglang RMSNorm.forward_aiter falls back to forward_native,
# an RNE store, when the weight dtype differs from the activation's), so the reference requires the bf16 weight.
SGL_Q_LORA_STORES = {"bf16": ("bf16", "rne"), "bf16_trunc": ("bf16", "trunc")}


def _next_pow2(n):
    n = max(1, int(n))
    return 1 << (n - 1).bit_length()


def _prev_pow2(n):
    n = int(n)
    return 1 if n < 1 else 1 << (n.bit_length() - 1)


def sgl_num_splits(T, heads, *, cu, ratio, hca_ratio, hca_splits, target_wg_per_cu=Fraction(3, 2), max_splits=16,
                   block_h_min=16, block_h_cap=64):
    """Split count of the SGLang paged decode for a call of ``T`` query rows of ``heads`` local heads (the table's
    split_rule): ``hca_splits`` (> 0) for the ``hca_ratio`` stream; else the occupancy rule
    block_h = max(block_h_min, next_pow2(min(heads, block_h_cap))), target = max(1, floor(target_wg_per_cu * cu)),
    base = T * ceil(heads / block_h); 1 when base >= target, else prev_pow2(min(target // base, max_splits)).
    ``target_wg_per_cu`` is evaluated exactly (a Fraction)."""
    if int(ratio) == int(hca_ratio) and int(hca_splits or 0) > 0:
        return int(hca_splits)
    block_h = max(int(block_h_min), _next_pow2(min(int(heads), int(block_h_cap))))
    target = max(1, math.floor(Fraction(target_wg_per_cu) * int(cu)))
    base = max(1, int(T) * max(1, _cdiv(heads, block_h)))
    if base >= target:
        return 1
    return _prev_pow2(min(max(1, target // base), int(max_splits)))


def verify_of_sgl(F, framework="sglang"):
    """Q of the stage's target_verify calls (None: decode only) for the SGLang family: ``verify_of``'s rules (phases,
    one static Q, chain topk 1, static rows) without the vLLM framework rule."""
    return _verify_q(F)


def call_widths_sgl(F):
    """``call_widths`` of an SGLang stage (Q through ``verify_of_sgl``)."""
    return call_widths(F, "sglang", verify=verify_of_sgl)


CODE_SGL = '''
@P@F8 = {"fp8_e4m3": torch.float8_e4m3fn, "fp8_e4m3fnuz": torch.float8_e4m3fnuz}
@P@TIES = {}


def @P@cached(S, tag, make):
    """Session-wide store of values that do not change between calls (weights, tables; a rank's partial for the
    same step and input bytes)."""
    try:
        box = S._ref_memo
    except AttributeError:
        box = S._ref_memo = {}
    key = ("@SID@",) + tuple(tag)
    if key not in box:
        box[key] = make()
    return box[key]


def @P@wdq(S, r, m):
    """fp8 block matrix m of the constants as float64 (unshuffled first when B-preshuffled) times its block scale."""
    M, G = @P@C["mats"][m], @P@C["lin"]

    def make():
        raw = S.w(r, M["w"])
        if M["pre"]:
            raw = L.unshuffle_bpreshuffle(raw, G["layout"])
        return L.dequant_block(raw, S.w(r, M["s"]), G["block"])
    return @P@cached(S, ("w", r, m), make)


def @P@gemm(S, r, a, m):
    """The fp8 block linear: the stored activation a quantised per the linear table, @ matrix m (float64 sums), stored
    in the matrix's output format."""
    G = @P@C["lin"]
    a = L.act_quant_fp8(a, G["act_group"], G["act_fmt"], scale_op=G["scale_op"], q_op=G["q_op"], eps=G["act_eps"],
                        fp8_max=G["act_fp8_max"])
    return L.round_to(a @ @P@wdq(S, r, m).t(), @P@C["mats"][m]["out"])


def @P@tables(S, r):
    """(cs_qk, cs_f32) [P, rope] float64 (cos half | sin half): the q / k rope table (the layer's bf16 cos / sin
    caches) and the compressor / indexer / inverse rope table (its fp32 complex table)."""
    nm = @P@C["names"]

    def make():
        cos, sin = L.f64(S.w(r, nm["cos"])), L.f64(S.w(r, nm["sin"]))
        n = cos.shape[0]
        f = S.w(r, nm["freqs"])
        f = torch.view_as_real(f) if f.is_complex() else f
        f = L.f64(f).reshape(f.shape[0], -1, 2)
        return (torch.cat([cos.reshape(n, -1), sin.reshape(n, -1)], -1), torch.cat([f[..., 0], f[..., 1]], -1))
    return @P@cached(S, ("tables", r), make)


def @P@hadamard(x):
    """Sylvester Hadamard (natural order, H[i, j] = (-1)^popcount(i & j)) over the last dim, times dim ** -0.5."""
    n = x.shape[-1]
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    if h.shape[0] != n:
        raise ValueError(f"Hadamard over {n} values: not a power of two")
    return (L.f64(x) @ h) * n ** -0.5


def @P@fp8_scaled(x, fmt, fp8_max, floor):
    """Per last-dim row fp8 quant in fp32 steps: scale = fp32(max(floor, amax) / fp8_max), values =
    fp8(clamp(x * fp32(1 / scale), +-fp8_max)) (round to nearest even). Returns (fp8 tensor, fp32 scale [..., 1])."""
    xf = L.f64(x).to(torch.float32)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(float(floor))
    scale = amax / torch.full_like(amax, float(fp8_max))
    q = (xf * (torch.ones_like(scale) / scale)).clamp(-float(fp8_max), float(fp8_max))
    return q.to(@P@F8[fmt]), scale


def @P@rows(cache, bf16):
    """A captured cache window as rows in entry order (bf16: uint8 pages read as bf16 rows) and the entry number of
    its first row."""
    win = cache["kv_window"][0]
    pg = win["pages"]
    if bf16:
        pg = pg.contiguous().view(torch.bfloat16)
    return L.f64(pg).reshape(-1, pg.shape[-1]), int(win["first_block"]) * int(cache["entries_per_block"])


def @P@project(S, r, x, at, cs):
    """(heads [nh, hd] stored, the stored q latent [1, q_lora], the stored kv row [hd]) of one token row."""
    C, nm = @P@C, @P@C["names"]
    q_lat, kv_lat = @P@gemm(S, r, x, "qkv").split([C["q_lora"], C["hd"]], dim=-1)
    q_lora = L.round_to(L.rmsnorm(q_lat, S.w(r, nm["q_norm"]), C["eps"]), C["q_lora_store"], C["q_lora_round"])
    heads = @P@gemm(S, r, q_lora, "q_b").reshape(-1, C["nh"], C["hd"])
    heads = L.rmsnorm(heads, torch.ones(C["hd"], dtype=torch.float64), C["eps"])
    heads = L.round_to(L.rope_tail(heads, at, cs, C["rope"]), C["act"])[0]
    kv = L.rmsnorm(kv_lat, S.w(r, nm["kv_norm"]), C["eps"])
    return heads, q_lora, L.round_to(L.rope_tail(kv, at, cs, C["rope"]), C["act"])[0]


def @P@ape(S, r, part):
    """Compressor ``part``'s ape [ratio, coff * d] in the original row layout (the load-time halves layout undone)."""
    K = @P@C["ext"][part]

    def make():
        a = L.f64(S.w(r, K["ape"]))
        if K["ape_layout"] == "halves_hotfix":
            h = a.reshape(2 * K["ratio"], -1)
            a = torch.cat([h[:K["ratio"]], h[K["ratio"]:]], -1)
        return a
    return @P@cached(S, ("ape", r, part), make)


def @P@state(S, r, xr, p0, k, part, own):
    """The raw state row compressor ``part`` writes for token k of the block (position p0 + k): its projection of the
    token's hidden row, stored ``proj_fmt``."""
    key = ("state", part, k)
    if key not in own:
        K = @P@C["ext"][part]
        own[key] = L.round_to(L.linear(xr[k:k + 1], S.w(r, K["proj"])), K["proj_fmt"])[0]
    return own[key]


def @P@pooled(S, r, xr, p0, c, bp, cs, part, own):
    """Compressor ``part``'s value at the group end c (fp32 math, unrounded): the raw state rows of the group span
    (captured before p0, the block's own from p0), score half + ape row of each position stored fp32, the softmax
    pooling, RMSNorm, rope at the group start."""
    key = ("pooled", part, c)
    if key not in own:
        K = @P@C["ext"][part]
        R, h, d = K["ratio"], K["coff"], K["d"]
        ts = list(range(max(0, c - R * h + 1), c + 1))
        cap, base = (None, 0) if ts[0] >= p0 else @P@rows(bp[K["state"]], False)
        got = []
        for t in ts:
            if t >= p0:
                got.append(@P@state(S, r, xr, p0, t - p0, part, own))
            elif t < base or t - base >= cap.shape[0]:
                raise ValueError(f"state cache {K['state']} holds positions {base} .. {base + cap.shape[0] - 1}, the "
                                 f"group of {c} needs {t}")
            else:
                got.append(cap[t - base])
        g = torch.stack(got)
        sc = L.round_to(g[:, h * d:] + @P@ape(S, r, part)[[t % R for t in ts]], "fp32")
        v = L.compress_pool(g[:, :h * d], sc, ratio=R, overlap=K["overlap"])
        v = L.rmsnorm(v[None], S.w(r, K["norm"]), @P@C["eps"])
        own[key] = L.rope_tail(v, torch.tensor([c - c % R], dtype=torch.int64), cs, @P@C["rope"])[0]
    return own[key]


def @P@key_record(S, r, xr, p0, c, bp, cs, own):
    """The index key written at the group end c: (fp8 bytes [dim] in the writer's format, fp32 scale [1])."""
    key = ("key", c)
    if key not in own:
        KF = @P@C["ext"]["index"]["key"]
        v = @P@pooled(S, r, xr, p0, c, bp, cs, "index", own)
        q, s = @P@fp8_scaled(@P@hadamard(v) if KF["hadamard"] else v, KF["fmt"], KF["fp8_max"], KF["amax_floor"])
        own[key] = (q.view(torch.uint8), s)
    return own[key]


def @P@key_value(rec):
    """A key record as the logits kernel reads it: the bytes in the reader's fp8 format times the scale."""
    b, s = rec
    return b.contiguous().view(@P@F8[@P@C["sel"]["key_read_fmt"]]).to(torch.float64) * s.to(torch.float64)


def @P@entry(S, r, xr, p0, c, bp, cs, own):
    """The compressed entry written at the group end c, stored in the record format."""
    return L.round_to(@P@pooled(S, r, xr, p0, c, bp, cs, "main", own), @P@C["ext"]["main"]["record_fmt"])


def @P@index_query(S, r, x, at, q_lora, cs):
    """(index q fp8 values [heads, dim] (unscaled), per-head weights with the softmax scales and the q scale folded
    in fp32: fp32(fp32(w * weight_scale) * q_scale))."""
    C, Sel = @P@C, @P@C["sel"]
    iq = @P@gemm(S, r, q_lora, "index_q_b").reshape(-1, Sel["heads"], Sel["dim"])
    iq = L.rope_tail(iq, at, cs, C["rope"])[0]
    if Sel["q_hadamard"]:
        iq = @P@hadamard(iq)
    q8, qs = @P@fp8_scaled(iq, Sel["q_fmt"], Sel["q_fp8_max"], Sel["q_amax_floor"])
    w = L.round_to(L.linear(x, S.w(r, Sel["weights"])), Sel["weights_fmt"])[0].to(torch.float32)
    hw = (w * torch.tensor(Sel["weight_scale"], dtype=torch.float32)) * qs.reshape(-1)
    return q8.to(torch.float64), hw.to(torch.float64)


def @P@native(extra, t):
    """Native top-k row t of the step (the table's native_rows path into the step record; None when absent): used
    only as topk_ties' native_ids (ties), never as the selection."""
    path = @P@C["sel"]["native_rows"]
    e = extra
    for k in path or []:
        e = e.get(k) if isinstance(e, dict) else None
    if not torch.is_tensor(e):
        return None
    e = e.reshape(-1, e.shape[-1])
    return e[t:t + 1] if e.shape[0] > t else None


def @P@choose(S, i, r, t, qv, hw, keys):
    """Ids (ascending) of the top-k entries the indexer keeps for token row t; ties at the cut go the kernel's way
    (counted in REPORT)."""
    Sel = @P@C["sel"]
    score = L.indexer_scores(qv, keys, hw, relu_nan=Sel["relu_nan"])
    ids, tied = L.topk_ties(score, @P@C["topk"], tie_rel=Sel["tie_rel"], native_ids=@P@native(S.extra(r, i), t))
    @P@TIES[(int(i), int(r), int(t))] = int(tied.sum())
    REPORT.setdefault("@SID@", {})[int(i)] = sum(c for (s, _, _), c in @P@TIES.items() if s == int(i))
    return torch.sort(ids.reshape(-1)).values


def @P@entries(S, i, r, xr, p0, q, at, q_lora, cs, bp, t, own):
    """The compressed segment of token q of the block (position p = p0 + q): the entries closed before p0 captured,
    those closed at p0 .. p recomputed in order (never read back); every entry, or the indexer's choice."""
    C, E = @P@C, @P@C["ext"]
    p, R = p0 + q, E["ratio"]
    n = (p + 1) // R
    if not n:
        return torch.zeros(0, C["hd"], dtype=torch.float64)
    n0 = min(n, p0 // R)
    rows, base = @P@rows(bp[E["path"]], True)
    if base or rows.shape[0] < n0:
        raise ValueError(f"compressed cache {E['path']}: rows {base} .. {base + rows.shape[0] - 1}, the token at {p} "
                         f"reads entries 0 .. {n0 - 1} from it")
    ents = torch.cat([rows[:n0]] + [@P@entry(S, r, xr, p0, (e + 1) * R - 1, bp, cs, own)[None] for e in range(n0, n)])
    if C["sel"] and n > C["topk"]:
        Sel = C["sel"]
        kc = bp[Sel["key_cache"]]
        win = kc["kv_window"][0]
        keys, _ = L.fp8_rows_decode(win["pages"], dim=Sel["dim"], fmt=Sel["key_read_fmt"], scale=Sel["key_scale"],
                                    layout="token")
        keys = keys.reshape(-1, Sel["dim"])
        if int(win["first_block"]) or keys.shape[0] < n0:
            raise ValueError(f"index key cache {Sel['key_cache']}: first block {win['first_block']}, "
                             f"{keys.shape[0]} keys, the token at {p} reads keys 0 .. {n0 - 1} from it")
        keys = torch.cat([keys[:n0]] + [@P@key_value(@P@key_record(S, r, xr, p0, (e + 1) * R - 1, bp, cs, own))[None]
                                        for e in range(n0, n)])
        qv, hw = @P@index_query(S, r, xr[q:q + 1], at, q_lora, cs)
        ents = ents[@P@choose(S, i, r, t, qv, hw, keys)]
    return ents


def @P@attend(q, kv, sink, splits, block_k, p_fmt, scale):
    """The paged decode of one query row over ONE key stream kv [n, hd] (K = V): split k walks the BLOCK_K tiles
    [k * tps, min((k + 1) * tps, cdiv(n, block_k))), tps = cdiv(n, splits * block_k), a split with no tile is skipped;
    per tile the online softmax (exact exp), P rounded to p_fmt for P.V only; the splits combined by their maxima,
    then the sink as a zero-value virtual key. Returns [heads, hd] float64."""
    q, kv = L.f64(q), L.f64(kv)
    n = kv.shape[0]
    s = (q @ kv.t()) * scale
    nt, tps = -(-n // block_k), -(-n // (splits * block_k))
    parts = []
    for k in range(int(splits)):
        if k * tps * block_k >= n:
            break
        m = l = acc = None
        for j in range(k * tps, min((k + 1) * tps, nt)):
            a, z = j * block_k, min((j + 1) * block_k, n)
            st = s[:, a:z]
            mx = st.max(-1, keepdim=True).values
            mn = mx if m is None else torch.maximum(m, mx)
            p = (st - mn).exp()
            pv = L.round_to(p, p_fmt) @ kv[a:z]
            if m is None:
                l, acc = p.sum(-1, keepdim=True), pv
            else:
                al = (m - mn).exp()
                l, acc = l * al + p.sum(-1, keepdim=True), acc * al + pv
            m = mn
        parts.append((m, l, acc))
    big = torch.stack([m for m, _, _ in parts]).max(0).values
    w = [(m - big).exp() for m, _, _ in parts]
    den = sum(wi * l for wi, (_, l, _) in zip(w, parts))
    num = sum(wi * a for wi, (_, _, a) in zip(w, parts))
    sk = L.f64(sink).reshape(-1, 1)
    fin = torch.maximum(big, sk)
    den = den * (big - fin).exp() + (sk - fin).exp()
    return num * (big - fin).exp() / den.clamp_min(1e-30)


def @P@out_proj(S, r, att, at, cs):
    """The decode output stored, inverse rope (fp32 table), stored; o_a per local group with the weight as loaded,
    stored; o_b: the partial [1, hidden]."""
    C, D = @P@C, @P@C["dec"]
    att = L.round_to(att, D["o_fmt"])
    att = L.round_to(L.inverse_rope(att[None], at, cs, C["rope"]), D["o_fmt"])
    wa = @P@cached(S, ("o_a", r), lambda: L.f64(S.w(r, C["o_a"]["w"])))
    z = L.round_to(L.grouped_linear(att.reshape(att.shape[0], -1), wa, C["groups"]), C["o_a"]["out_fmt"])
    return @P@gemm(S, r, z, "o_b")


def @P@sink(S, r):
    C = @P@C
    s = L.f64(S.w(r, C["names"]["sink"])).reshape(-1)
    return s[r * C["nh"]:(r + 1) * C["nh"]] if C["sink_slice"] == "rank" else s[:C["nh"]]


def @P@block(S, i, r, xr, p0, bp, t0, splits, tabs):
    """Partials [1, hidden] of the Q tokens of one request block (positions p0 .. p0 + Q - 1, token rows t0 ..): token
    q reads the captured rows before p0 and the rows tokens 0 .. q of the block write, recomputed in order."""
    C, D = @P@C, @P@C["dec"]
    cs_qk, cs = tabs
    W = C["win"]
    wrows, wbase = @P@rows(bp[W["path"]], True)
    own, mine, parts = {}, [], []
    for q in range(xr.shape[0]):
        p = p0 + q
        at = torch.tensor([p], dtype=torch.int64)
        heads, q_lora, kv = @P@project(S, r, xr[q:q + 1], at, cs_qk)
        mine.append(kv)
        start = max(0, p - W["len"] + 1)
        mid = max(start, p0)
        if start < mid and (start < wbase or mid - wbase > wrows.shape[0]):
            raise ValueError(f"window cache {W['path']} holds positions {wbase} .. {wbase + wrows.shape[0] - 1}, the "
                             f"token at {p} reads {start} .. {mid - 1} from it")
        seg = [wrows[start - wbase:mid - wbase] if start < mid else wrows[:0], torch.stack(mine[mid - p0:q + 1])]
        if C["ext"]:
            seg.append(@P@entries(S, i, r, xr, p0, q, at, q_lora, cs, bp, t0 + q, own))
        att = @P@attend(heads, torch.cat(seg), @P@sink(S, r), splits, D["block_k"], D["p_fmt"], C["scale"])
        parts.append(@P@out_proj(S, r, att, at, cs))
    return parts


def @P@block_writes(S, i, r, xr, p0, bp, tabs):
    """The rows the block's tokens write (what a later step reads): {"window": {pos: row}, "state": {part: {pos: raw
    row}}, "compressed": {entry: row}, "index_key": {entry: (fp8 bytes, fp32 scale)}}."""
    C = @P@C
    cs_qk, cs = tabs
    own, out = {}, {"window": {}, "state": {}, "compressed": {}, "index_key": {}}
    for q in range(xr.shape[0]):
        p = p0 + q
        out["window"][p] = @P@project(S, r, xr[q:q + 1], torch.tensor([p], dtype=torch.int64), cs_qk)[2]
        for part in [k for k in ("main", "index") if k in C["ext"]]:
            out["state"].setdefault(part, {})[p] = @P@state(S, r, xr, p0, q, part, own)
        if (p + 1) % C["ext"]["ratio"] == 0:
            e = (p + 1) // C["ext"]["ratio"] - 1
            out["compressed"][e] = @P@entry(S, r, xr, p0, p, bp, cs, own)
            if C["sel"]:
                out["index_key"][e] = @P@key_record(S, r, xr, p0, p, bp, cs, own)
    return out


def @P@reads():
    """Paths of the captured caches the chain reads (one kv_window per request each)."""
    C = @P@C
    out = [C["win"]["path"], C["ext"]["path"]] + [C["ext"][k]["state"] for k in ("main", "index") if k in C["ext"]]
    if C["sel"]:
        out.append(C["sel"]["key_cache"])
    return out


def @P@requests(S, i, r, by_path, pos, Q):
    """[(P_j, request j's cache records)] of a call of T = R x Q rows (Q = 1: a decode call of T requests). ValueError
    (a FAIL with its reason) when a read cache does not hold one window per request, the recorded query_start_loc /
    max_query_len are not Q rows per request, a request's positions are not P_j .. P_j + Q - 1, its window cache
    seq_len is not P_j + Q, or the step's verify record names another Q / prefix length."""
    T = int(pos.numel())
    R = T // Q
    for path in @P@reads():
        e = by_path.get(path)
        wins = e.get("kv_window") if isinstance(e, dict) else None
        if not isinstance(wins, list) or len(wins) != R:
            raise ValueError(f"cache {path}: {len(wins) if isinstance(wins, list) else 'no'} captured window(s) for a "
                             f"call of {R} request(s) x {Q} token(s)")
        qsl = e.get("query_start_loc")
        if torch.is_tensor(qsl) and (qsl.numel() < R + 1 or not torch.equal(
                qsl.reshape(-1)[:R + 1].to(torch.int64).cpu(), torch.arange(0, T + 1, Q, dtype=torch.int64))):
            raise ValueError(f"cache {path}: query_start_loc {qsl.reshape(-1).tolist()} is not {Q} query row(s) per "
                             f"request for {R} request(s)")
        mq = e.get("max_query_len")
        mq = int(mq.reshape(-1)[0]) if torch.is_tensor(mq) and mq.numel() else mq
        if isinstance(mq, int) and mq != Q:
            raise ValueError(f"cache {path}: max_query_len {mq} != {Q}")
    ver = S.extra(r, i).get("verify") if Q > 1 else None
    ver = ver if isinstance(ver, dict) else {}
    if ver.get("q_per_req") is not None and int(ver["q_per_req"]) != Q:
        raise ValueError(f"the step's verify record has q_per_req {ver['q_per_req']}, the call {Q}")
    pl = ver.get("prefix_lens")
    wins = by_path[@P@C["win"]["path"]]["kv_window"]
    out = []
    for j in range(R):
        p0 = int(pos[j * Q])
        if [int(v) for v in pos[j * Q:(j + 1) * Q]] != list(range(p0, p0 + Q)):
            raise ValueError(f"request {j}: positions {pos[j * Q:(j + 1) * Q].tolist()} are not {Q} consecutive "
                             f"positions (rows are request-major)")
        if int(wins[j]["seq_len"]) != p0 + Q:
            raise ValueError(f"request {j}: window cache seq_len {int(wins[j]['seq_len'])} != first position {p0} + "
                             f"{Q} (the step's own rows included)")
        if pl is not None and (len(pl) <= j or int(pl[j]) != p0):
            raise ValueError(f"request {j}: the verify record's prefix length {list(pl)[j:j + 1]} != {p0}")
        out.append((p0, dict((p, dict(by_path[p], kv_window=[by_path[p]["kv_window"][j]])) for p in @P@reads())))
    return out


def @P@rank_out(S, i, r, positions, x):
    """Rank r's partial of the attention call of step i: a verify call (the window cache holds T / Q request
    windows) is R request blocks of Q tokens, a decode call T blocks of one; the partials stacked [T, hidden]."""
    C, D = @P@C, @P@C["dec"]
    pos = positions.reshape(-1)
    T = int(pos.numel())
    if x.shape[0] != T:
        raise ValueError(f"{T} positions vs {x.shape[0]} hidden rows")
    splits = D["splits"].get(T)
    if splits is None:
        raise ValueError(f"a call of {T} rows: the reference holds split counts for {sorted(D['splits'])} rows")
    by_path = dict((e["path"], e) for e in LC.kv_entries(S.extra(r, i)))
    Q = int(D["q"] or 1)
    wins = (by_path.get(C["win"]["path"]) or {}).get("kv_window")
    Q = Q if Q > 1 and isinstance(wins, list) and len(wins) * Q == T else 1
    tabs = @P@tables(S, r)
    parts = []
    for j, (p0, bp) in enumerate(@P@requests(S, i, r, by_path, pos, Q)):
        parts += @P@block(S, i, r, x[j * Q:(j + 1) * Q], p0, bp, j * Q, splits, tabs)
    return torch.cat(parts)


def @SID@(S, i, X):
    """@DOC@"""
    C = @P@C

    def part(q):
        a, b = X[q]["@POS@"], X[q]["@HID@"]
        tag = ("rank", int(i), q, tuple(int(v) for v in a.reshape(-1).tolist()),
               b.detach().to(torch.float64).contiguous().numpy().tobytes())
        return @P@cached(S, tag, lambda: @P@rank_out(S, i, q, a, b))
    total = L.allreduce([part(q) for q in sorted(X)], partial_fmt=C["mats"]["o_b"]["out"])
    return (L.round_to(total, C["out_fmt"], C["ar_round"]),)
'''


def _sgl_wdtype(wi, name):
    """The recorded dtype of weight ``name`` (weight_index entry [shape, dtype, ...]), None when not recorded."""
    e = wi.get(name)
    return str(e[1]) if isinstance(e, (list, tuple)) and len(e) > 1 and e[1] is not None else None


def _sgl_value(P, key, want, what):
    """Gap unless the resolved table value ``P[key]`` is one of ``want`` (the forms this family models)."""
    if P[key] not in want:
        raise Gap(f"{what} {key} {P[key]!r}: only {list(want)} is modelled")
    return P[key]


def _sgl_cache(kvc, what, **want):
    """The one recorded cache whose fields equal ``want`` (path, record_fmt, dtype, page_shape, tokens_per_entry)."""
    hits = [c for c in kvc if all((list(c.get(k)) if k == "page_shape" and c.get(k) is not None else c.get(k)) == v
                                  for k, v in want.items())]
    if len(hits) != 1:
        raise Gap(f"{what}: no unique recorded cache with {want} among "
                  f"{[(c.get('path'), c.get('record_fmt'), c.get('dtype'), c.get('page_shape')) for c in kvc]}")
    return hits[0]


@family(("attn_sparse_latent_sgl", "attn"))
def attn_stage_sgl(ctx, sid):
    import torch
    import ref_stage_lib as L
    F = ctx.F
    if ctx.framework != "sglang":
        raise Gap(f"framework {ctx.framework}: the SGLang sparse latent family drafts SGLang stages only")
    st = ctx.by_id[sid]
    gfx = str(F.get("gfx") or "")
    if not gfx.startswith("gfx942"):
        raise Gap(f"gfx {gfx or '?'}: the SGLang reference is read for gfx942 (bf16 unified rows); other archs serve "
                  f"other kernels and cache formats")
    tp = int(st.get("tp") or 1) if str(st.get("tp") or 1).isdigit() else 0
    if tp < 1 or tp != int(F.get("tp") or 0):
        raise Gap(f"stage {sid}: tp {st.get('tp')} vs fact tp {F.get('tp')}")
    rows = call_widths_sgl(F)
    vq = verify_of_sgl(F)
    vq = vq if vq is not None and vq > 1 else None
    has_c, has_i = bool(F.get("has_compressor")), bool(F.get("has_indexer"))
    if not has_c:
        raise Gap("a layer without a compressor: window-only layers are draft layers here (not modelled)")
    ins = [x["name"] for x in st.get("inputs") or []]
    outs = [o["name"] for o in st.get("outputs") or []]
    if len(ins) != 2 or len(outs) != 1:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not (positions, hidden) -> out")
    out_fmt = st["outputs"][0].get("dtype")
    act = str(F.get("model_dtype") or "")
    if out_fmt != "bf16" or act != "bf16":
        raise Gap(f"stage {sid}: output {out_fmt} / model dtype {act}: the stores below are bf16 stores")
    if F.get("use_aiter") is not True:
        raise Gap(f"fact use_aiter {F.get('use_aiter')!r}: the tables describe the aiter paths (fp8 block linear, "
                  f"compressor projection, indexer logits)")

    # ---- backend tables (op names from the recipe's native list)
    D = ctx.ref_params(sid, "sparse_mla_decode")
    G = ctx.ref_params(sid, "proj_linear")
    P = ctx.ref_params(sid, "compress")
    ctx.need(D, "kv_format", "cache_paths", "q_lora_store", "q_b_out_fmt", "qk_rope_table", "qk_rope_input", "p_fmt",
             "block_k", "block_h", "split_rule", "sink", "sink_slice", "o_fmt", "inv_rope_table", "o_a",
             "extra_width", what=f"stage {sid}:")
    ctx.need(G, "w_layout", "block", "act_group", "act_fmt", "act_scale_op", "act_q_op", "act_eps", "out_fmt",
             "out_round", "bpreshuffle", what=f"stage {sid}:")
    ctx.need(P, "tensors", "proj_fmt", "state_format", "state_holds", "ape_layout", "overlap_ratios", "rope_at",
             "rope_table", "record_fmt", what=f"stage {sid}:")
    g = {k: per_gfx(v, gfx, f"{D['_table']}.{k}") for k, v in D.items() if not k.startswith("_")}
    lin = {k: per_gfx(v, gfx, f"{G['_table']}.{k}") for k, v in G.items() if not k.startswith("_")}
    pc = {k: per_gfx(v, gfx, f"{P['_table']}.{k}") for k, v in P.items() if not k.startswith("_")}
    tables = [D["_table"], G["_table"], P["_table"]]
    if lin["out_round"] != "rne" or lin["out_fmt"] != "bf16":
        raise Gap(f"{G['_table']}: out_fmt {lin['out_fmt']} / out_round {lin['out_round']}: a bf16 rne output only")
    for key, want in (("q_lora_store", tuple(SGL_Q_LORA_STORES)), ("q_b_out_fmt", ("bf16",)),
                      ("qk_rope_table", ("bf16_cos_sin",)), ("qk_rope_input", ("fp32_normed",)), ("p_fmt", SGL_P_FMTS),
                      ("sink", ("virtual_zero_value_key",)), ("sink_slice", ("rank", "first")), ("o_fmt", ("bf16",)),
                      ("inv_rope_table", ("fp32_freqs",))):
        _sgl_value(g, key, want, D["_table"])
    for key, want in (("state_holds", ("raw",)), ("rope_at", ("group_start",)), ("rope_table", ("fp32_freqs",)),
                      ("record_fmt", ("bf16",)), ("proj_fmt", ("bf16", "fp32"))):
        _sgl_value(pc, key, want, P["_table"])
    oa = g["o_a"] if isinstance(g["o_a"], dict) else {}
    if oa.get("weight_fmt") != "bf16_loaded" or oa.get("out_fmt") != "bf16":
        raise Gap(f"{D['_table']}: o_a {g['o_a']}: only a bf16 weight as loaded with a bf16 output is modelled")
    sr, bh = g["split_rule"], g["block_h"]
    try:
        twg = Fraction(str(sr["target_wg_per_cu"]))
        split_kw = dict(target_wg_per_cu=twg, max_splits=int(sr["max_splits"]), block_h_min=int(bh["min"]),
                        block_h_cap=int(bh["cap"]))
        hca_ratio, hca_fact = int(sr["hca_ratio"]), str(sr["hca_fact"])
        block_k = int(g["block_k"])
    except (KeyError, TypeError, ValueError) as e:
        raise Gap(f"{D['_table']}: split_rule {sr} / block_h {bh} / block_k {g['block_k']}: {e}") from e

    # ---- facts and shapes
    hidden, hd, rope, nh = (F.get(k) for k in ("hidden", "hd", "rope_dim", "nh"))
    eps, scale, ratio = F.get("eps"), F.get("attn_scale"), F.get("compress_ratio")
    if not all(_num(v) for v in (hidden, hd, rope, nh, eps, scale, ratio)):
        raise Gap(f"facts hidden / hd / rope_dim / nh / eps / attn_scale / compress_ratio not all recorded: "
                  f"{[hidden, hd, rope, nh, eps, scale, ratio]}")
    hidden, hd, rope, nh, ratio = int(hidden), int(hd), int(rope), int(nh), int(ratio)
    if ratio < 2:
        raise Gap(f"fact compress_ratio {ratio} for a compressor layer")
    if abs(float(scale) - hd ** -0.5) > 1e-12 * hd ** -0.5:
        raise Gap(f"attn_scale {scale} is not head_dim**-0.5 (fact numerics of {D['_table']})")
    names = {k: ctx.weight(sid, k) for k in ("q_norm", "kv_norm", "sink", "freqs", "cos", "sin")}
    blk = [int(b) for b in lin["block"]]
    pre = lin["bpreshuffle"]
    if not isinstance(pre, bool):
        raise Gap(f"{G['_table']}: bpreshuffle {pre!r} is not a boolean")
    layout = None              # the shuffle tile: read only for B-preshuffled weights
    if pre:
        try:
            layout = [int(v) for v in lin["w_layout"]]
        except (TypeError, ValueError) as e:
            raise Gap(f"{G['_table']}: B-preshuffled weights with w_layout {lin['w_layout']!r}: {e}") from e
    mats = {}
    for k, out in (("qkv", lin["out_fmt"]), ("q_b", g["q_b_out_fmt"]), ("o_b", lin["out_fmt"])):
        wn = ctx.weight(sid, k)
        mats[k] = {"w": wn, "s": _block_scale(ctx, sid, wn, blk), "pre": pre, "out": out}
    oa_w = ctx.weight(sid, "o_a")
    wi = F.get("weight_index") or {}
    q_lora = _shape(ctx, names["q_norm"])[0]
    oas = _shape(ctx, oa_w)[:2]
    groups = (nh * hd) // oas[1] if oas[1] and (nh * hd) % oas[1] == 0 else 0
    bad = []
    if not groups or oas[0] % groups:
        bad.append(f"{oa_w} {oas}: not [groups * rank, {nh} * {hd} / groups]")
    if str((wi.get(oa_w) or [None, None])[1]) != "bfloat16":
        bad.append(f"{oa_w} dtype {(wi.get(oa_w) or [None, None])[1]}: the table's o_a weight is bf16 as loaded")
    ql_fmt, ql_round = SGL_Q_LORA_STORES[g["q_lora_store"]]
    if ql_round == "trunc" and F.get("deterministic_inference"):
        raise Gap("deterministic inference (batch-invariant mode) runs the q_lora RMSNorm as a Triton rne store, "
                  f"not the table's q_lora store {g['q_lora_store']!r}: not modelled")
    if ql_round == "trunc" and _sgl_wdtype(wi, names["q_norm"]) != "bfloat16":
        bad.append(f"{names['q_norm']} dtype {_sgl_wdtype(wi, names['q_norm'])}: the table's q_lora "
                   f"store {g['q_lora_store']} is the aiter rmsnorm's (bf16 weight only; another weight dtype runs "
                   f"the native RMSNorm, an rne store)")
    if _shape(ctx, mats["qkv"]["w"])[:2] != [q_lora + hd, hidden]:
        bad.append(f"{mats['qkv']['w']} {_shape(ctx, mats['qkv']['w'])} != [{q_lora + hd}, {hidden}]")
    if _shape(ctx, names["kv_norm"])[0] != hd:
        bad.append(f"{names['kv_norm']} is not [{hd}]")
    if _shape(ctx, mats["q_b"]["w"])[:2] != [nh * hd, q_lora]:
        bad.append(f"{mats['q_b']['w']} {_shape(ctx, mats['q_b']['w'])} != [{nh * hd}, {q_lora}]")
    if _shape(ctx, mats["o_b"]["w"])[:2] != [hidden, oas[0]]:
        bad.append(f"{mats['o_b']['w']} {_shape(ctx, mats['o_b']['w'])} != [{hidden}, {oas[0]}]")
    sink_n = _shape(ctx, names["sink"])[0]
    if sink_n != (nh * tp if g["sink_slice"] == "rank" else sink_n) or sink_n < nh:
        bad.append(f"{names['sink']} [{sink_n}]: the {g['sink_slice']} slice of {nh} heads at tp {tp}")
    fs, cs_, ss = _shape(ctx, names["freqs"]), _shape(ctx, names["cos"]), _shape(ctx, names["sin"])
    fdt = str((wi.get(names["freqs"]) or [None, None])[1])
    if not ((fdt == "complex64" and fs[1:] == [rope // 2]) or (fdt == "float32" and fs[1:] == [rope // 2, 2])):
        bad.append(f"{names['freqs']} {fs} {fdt}: not complex64 [P, {rope // 2}] or float32 [P, {rope // 2}, 2]")
    for nm_, sh in ((names["cos"], cs_), (names["sin"], ss)):
        if sh[0] != fs[0] or math.prod(sh[1:]) != rope // 2:
            bad.append(f"{nm_} {sh}: not [{fs[0]}, .., {rope // 2}]")
    if hidden % int(lin["act_group"]) or q_lora % int(lin["act_group"]) or oas[0] % int(lin["act_group"]):
        bad.append("an fp8 group quant over a width that is not a multiple of its group")
    if bad:
        raise Gap(f"stage {sid}: weights disagree with the facts: {bad}")

    # ---- caches (the first captured step's records): matched by path, record format, dtype and row shape
    kvc = [c for c in F.get("kv_caches") or [] if isinstance(c, dict)]
    paths = g["cache_paths"] if isinstance(g["cache_paths"], dict) else {}
    if not paths.get("window") or not paths.get("compressed"):
        raise Gap(f"{D['_table']}: cache_paths {g['cache_paths']} name no window / compressed cache")
    fmt = g["kv_format"]
    swa = _sgl_cache(kvc, "window cache", path=paths["window"], record_fmt=fmt, dtype="uint8",
                     page_shape=[1, 2 * hd], tokens_per_entry=1)
    window = int(swa.get("window") or 0)
    if window < 1 or (_num(F.get("sliding_window")) and int(F["sliding_window"]) != window):
        raise Gap(f"window cache window {swa.get('window')} vs fact sliding_window {F.get('sliding_window')}")
    # the capture worker's own facts (fact capture_worker_fact, filled by the draft), when recorded
    cfact = F.get("capture_worker_fact") if isinstance(F.get("capture_worker_fact"), dict) else {}
    if "swa_window" in cfact and not (_num(cfact["swa_window"]) and int(cfact["swa_window"]) == window):
        raise Gap(f"window cache window {window} vs the capture worker's swa_window {cfact['swa_window']!r}")
    epb = [c for c in kvc if c.get("path") == paths["compressed"]]
    epb = (epb[0].get("page_shape") or [0])[0] if len(epb) == 1 else 0
    cmp_ = _sgl_cache(kvc, "compressed cache", path=paths["compressed"], record_fmt=fmt, dtype="uint8",
                      page_shape=[epb, 2 * hd], tokens_per_entry=ratio)
    ar_round = ((st.get("allreduce") or {}).get("round") or F.get("ar_round")) if tp > 1 else "rne"
    if ar_round not in ("rne", "trunc"):
        raise Gap(f"stage {sid}: all-reduce round {ar_round!r} not recorded")
    C = {"eps": float(eps), "scale": float(scale), "hd": hd, "rope": rope, "nh": nh, "q_lora": q_lora,
         "groups": groups, "o_b_k": oas[0], "act": act, "out_fmt": out_fmt, "ar_round": ar_round,
         "q_lora_store": ql_fmt, "q_lora_round": ql_round, "sink_slice": g["sink_slice"], "names": names,
         "mats": mats,
         "o_a": {"w": oa_w, "out_fmt": oa["out_fmt"]},
         "win": {"path": swa["path"], "len": window},
         "lin": {"layout": layout, "block": blk, "act_group": int(lin["act_group"]),
                 "act_fmt": lin["act_fmt"], "scale_op": lin["act_scale_op"], "q_op": lin["act_q_op"],
                 "act_eps": float(lin["act_eps"]),
                 "act_fp8_max": float(lin["act_fp8_max"]) if _num(lin.get("act_fp8_max")) else None,
                 "out_fmt": lin["out_fmt"]},
         "ext": None, "sel": None, "topk": 0}
    if C["lin"]["act_fmt"] not in FP8_FMTS:
        raise Gap(f"{G['_table']}: act_fmt {C['lin']['act_fmt']!r} is not an fp8 format")

    # ---- compressor(s) and indexer
    E = {"ratio": ratio, "path": cmp_["path"]}
    mods = {"main": _module(ctx, sid, "compressor")}
    pi = None
    if has_i:
        I = ctx.ref_params(sid, "index_topk")
        ctx.need(I, "tensors", "key_format", "key_page", "key_read_fmt", "key_scale", "weights_fmt", "q_hadamard",
                 "q_fmt", "q_fp8_max", "q_amax_floor", "weight_fold", "relu_nan", "tie_rel", "short_context",
                 "walk_order", what=f"stage {sid}:")
        ctx.need(P, "index_key", what=f"stage {sid}:")
        tables.append(I["_table"])
        pi = {k: per_gfx(v, gfx, f"{I['_table']}.{k}") for k, v in I.items() if not k.startswith("_")}
        for key, want in (("short_context", ("every_entry",)), ("walk_order", ("ascending",)), ("key_scale", ("fp32",)),
                          ("weight_fold", ("w_ws_qscale_fp32",)), ("q_fmt", FP8_FMTS), ("key_read_fmt", FP8_FMTS),
                          ("relu_nan", L.RELU_NAN), ("weights_fmt", ("bf16",)), ("q_hadamard", (True, False))):
            _sgl_value(pi, key, want, I["_table"])
        imod = _module(ctx, sid, "indexer")
        mods["index"] = f"{imod}.{pi['tensors']['compressor']}"
    t = pc["tensors"]
    overlap_r = [int(x) for x in pc["overlap_ratios"]]
    ape_l = (pc["ape_layout"] or {}).get(str(ratio)) if isinstance(pc["ape_layout"], dict) else None
    if ape_l not in ("halves_hotfix", "plain"):
        raise Gap(f"{P['_table']}: ape_layout {pc['ape_layout']} has no modelled layout for ratio {ratio}")
    for part, m in mods.items():
        K = {"proj": f"{m}.{t['proj']}", "ape": f"{m}.{t['ape']}", "norm": f"{m}.{t['norm']}",
             "state": f"{m}.{t['state']}", "ratio": ratio, "overlap": ratio in overlap_r, "proj_fmt": pc["proj_fmt"]}
        K["coff"] = 2 if K["overlap"] else 1
        K["ape_layout"] = ape_l if K["overlap"] else "plain"
        d = _shape(ctx, K["norm"])[0]
        K["d"] = d
        prob = []
        if _shape(ctx, K["proj"])[:2] != [2 * K["coff"] * d, hidden]:
            prob.append(f"{K['proj']} {_shape(ctx, K['proj'])} != [{2 * K['coff'] * d}, {hidden}]")
        if _shape(ctx, K["ape"])[:2] != [ratio, K["coff"] * d]:
            prob.append(f"{K['ape']} {_shape(ctx, K['ape'])} != [{ratio}, {K['coff'] * d}]")
        pdt = _sgl_wdtype(wi, K["proj"])
        if pdt != "bfloat16":
            prob.append(f"{K['proj']} dtype {pdt}: the projection is modelled as the bf16 weight's GEMM (the aiter "
                        f"bf16 route runs only for a bf16 weight; no block scale is applied)")
        if (d & (d - 1)) and part == "index":
            prob.append(f"index head {d} is not a power of two (Hadamard)")
        if prob:
            raise Gap(f"compressor {m}: {prob}")
        stc = _sgl_cache(kvc, f"compressor {m} state cache", path=K["state"], record_fmt=pc["state_format"],
                         dtype="float32", page_shape=[1, 2 * K["coff"] * d])
        if int(stc.get("window") or 0) < ratio * K["coff"]:
            raise Gap(f"state cache {K['state']} window {stc.get('window')} < the pooled span {ratio * K['coff']}")
        if part == "main":
            if d != hd:
                raise Gap(f"compressor {m}: head {d} != {hd}")
            K["record_fmt"] = pc["record_fmt"]
        else:
            kf = pc["index_key"] if isinstance(pc["index_key"], dict) else {}
            if (kf.get("fmt") not in FP8_FMTS or kf.get("scale") != pi["key_scale"] or not _num(kf.get("fp8_max"))
                    or not _num(kf.get("amax_floor")) or kf.get("scale_rule") != "amax_over_max"
                    or not isinstance(kf.get("hadamard"), bool)):
                raise Gap(f"{P['_table']}: index_key {pc['index_key']} (reader scale {pi['key_scale']}) not modelled")
            if "index_k_fp8" in cfact and not (cfact["index_k_fp8"] == kf["fmt"] == pi["key_read_fmt"]):
                raise Gap(f"the capture worker's index K format {cfact['index_k_fp8']!r} vs {P['_table']} index_key "
                          f"fmt {kf['fmt']!r} / {I['_table']} key_read_fmt {pi['key_read_fmt']!r}")
            K["key"] = {"hadamard": kf["hadamard"], "fmt": kf["fmt"], "fp8_max": float(kf["fp8_max"]),
                        "amax_floor": float(kf["amax_floor"])}
        E[part] = K
    C["ext"] = E
    if has_i:
        topk = F.get("index_topk")
        if not _num(topk) or int(topk) < 1:
            raise Gap(f"fact index_topk {topk}")
        topk = int(topk)
        ti = pi["tensors"]
        wts = f"{imod}.{ti['weights']}"
        ih, idim = _shape(ctx, wts)[0], E["index"]["d"]
        kp = pi["key_page"] if isinstance(pi["key_page"], dict) else {}
        Sel = {"weights": wts, "key_cache": f"{imod}.{ti['key_cache']}", "heads": ih, "dim": idim,
               "q_hadamard": bool(pi["q_hadamard"]), "q_fmt": pi["q_fmt"], "q_fp8_max": float(pi["q_fp8_max"]),
               "q_amax_floor": float(pi["q_amax_floor"]), "weights_fmt": pi["weights_fmt"],
               "weight_scale": float(torch.tensor(idim ** -0.5 * ih ** -0.5, dtype=torch.float32)),
               "key_read_fmt": pi["key_read_fmt"], "key_scale": pi["key_scale"], "relu_nan": pi["relu_nan"],
               "tie_rel": float(pi["tie_rel"]),
               "native_rows": [str(x) for x in pi["native_rows"]] if isinstance(pi.get("native_rows"), list) else None}
        mats["index_q_b"] = {"w": f"{imod}.{ti['q_b']}", "s": f"{imod}.{ti['q_b_scale']}", "pre": pre,
                             "out": g["q_b_out_fmt"]}
        prob = []
        if _shape(ctx, mats["index_q_b"]["w"])[:2] != [ih * idim, q_lora]:
            prob.append(f"{mats['index_q_b']['w']} {_shape(ctx, mats['index_q_b']['w'])} != [{ih} * {idim}, {q_lora}]")
        if _shape(ctx, wts)[:2] != [ih, hidden]:
            prob.append(f"{wts} {_shape(ctx, wts)} != [{ih}, {hidden}]")
        if _sgl_wdtype(wi, wts) != "bfloat16":
            prob.append(f"{wts} dtype {_sgl_wdtype(wi, wts)}: the head weights are modelled as the bf16 "
                        f"weight's GEMM (no block scale is applied)")
        if not _num(kp.get("entries")) or int(kp["entries"]) < 1:
            prob.append(f"key_page {pi['key_page']}: no entries per page")
        if prob:
            raise Gap(f"indexer {imod}: {prob}")
        _sgl_cache(kvc, f"index key cache of {imod}", path=Sel["key_cache"], record_fmt=pi["key_format"], dtype="uint8",
                   page_shape=[int(kp["entries"]), idim + SCALE_BYTES[pi["key_scale"]]], tokens_per_entry=ratio)
        C.update(sel=Sel, topk=topk)
        ew = (g["extra_width"] or {}).get("indexer") or {}
    else:
        ew = (g["extra_width"] or {}).get("every_entry") or {}
    base = F.get(ew.get("fact")) if ew.get("fact") else None
    if not _num(base):
        raise Gap(f"{D['_table']} extra_width {ew}: fact {ew.get('fact')!r} not recorded")
    extra_w = int(base)
    if ew.get("div"):
        dv = F.get(ew["div"])
        if not _num(dv) or int(dv) < 1:
            raise Gap(f"{D['_table']} extra_width {ew}: fact {ew['div']!r} not recorded")
        extra_w = _cdiv(extra_w, dv)

    # ---- split count per call width (the fixed HCA count, else the occupancy rule on the device CU count)
    hca = F.get(hca_fact)
    if ratio == hca_ratio and not (_num(hca) and int(hca) >= 0):
        raise Gap(f"fact {hca_fact} {hca!r} not recorded (the split count of the ratio-{hca_ratio} stream)")
    hca = int(hca) if _num(hca) else 0
    if ratio == hca_ratio and hca > 0:
        cu, cu_src = None, f"not used (fact {hca_fact} = {hca})"
    else:
        cu, cu_src = _cu_count(F)
    splits = {w: sgl_num_splits(w, nh, cu=cu, ratio=ratio, hca_ratio=hca_ratio, hca_splits=hca, **split_kw)
              for w in rows}
    C["dec"] = {"p_fmt": g["p_fmt"], "o_fmt": g["o_fmt"], "block_k": block_k, "splits": splits, "q": vq}

    numerics = derive_numerics_sgl(C, hidden=hidden, tp=tp, n_keys=window + extra_w, out_fmt=out_fmt)
    variant = "window + compressed entries selected by the indexer" if C["sel"] else "window + every compressed entry"
    doc = "\n".join([
        f"{st.get('native_op') or sid} (SGLang).",
        "",
        f"    Variant: {variant}. X = {{rank: {{{', '.join(ins)}}}}} of every rank; returns (all-reduced {outs[0]},).",
        f"    Per rank: _{sid}_rank_out: request blocks of Q tokens (Q = 1: a decode call of T requests; Q = {vq}: a "
        f"verify call whose window cache holds T / Q request windows); per token: projection (the q latent stored "
        f"{ql_fmt} ({ql_round}) before the head GEMM's own quant), window rows (captured before the block, the "
        f"block's own recomputed), compressed entries (closed before the block captured, inside it recomputed in "
        f"order), "
        + ("indexer top-k (L.topk_ties, tie_rel " + repr(C["sel"]["tie_rel"]) + ", native rows only for ties; "
           "adoptions in REPORT), " if C["sel"] else "")
        + f"one stream split by the kernel's tile partition (BLOCK_K {block_k}) with the split count of the call's "
          f"rows {splits}, the sink ({g['sink_slice']} slice) as a zero-value key, inverse rope, o_a, o_b; then "
          f"L.allreduce rounded {ar_round}.",
        f"    ValueError for a call width without a split count, a cache without one window per request, a window "
        f"seq_len that is not P + Q, positions that are not request-major consecutive, a verify record with another "
        f"Q / prefix length, or a needed row outside the captured window.",
        f"    Tables: {', '.join(tables)}.",
        f"    Splits: sgl_num_splits({nh} heads, ratio {ratio}; {hca_fact} {hca}; {cu} CUs from {cu_src}): {splits}.",
        f"    Tol {numerics['tol']:.4g} is a derived UPPER bound (stages.json derivation); it does not separate the "
        f"split count / P format / sink choices on its own (per-step errors do).",
        "    "])
    code = (CODE_SGL.replace("@P@", f"_{sid}_").replace("@SID@", sid).replace("@POS@", ins[0])
            .replace("@HID@", ins[1]).replace("@DOC@", doc))
    defs = f"_{sid}_C = {C!r}\n" + code
    report = {"native": "stub (the SGLang attention call takes the forward batch: the replay is the harness's layer "
                        "call)", "variant": variant, "splits": {str(w): n for w, n in splits.items()}, "widths": rows,
              "splits_graph": ("eager: the split counts are keyed by the captured call width (T = q.shape[0] of an "
                               "eager launch); under CUDA-graph replay the kernel's T is the capture bucket's padded "
                               "size, whose split count may differ (GPU item; fact splits of " + D["_table"] + ")"
                               if not (ratio == hca_ratio and hca > 0) else
                               f"fixed: {hca_fact} = {hca} for ratio {ratio}, independent of T (graph buckets "
                               f"included)"),
              "q_lora_store": f"{ql_fmt} {ql_round}",
              "q_per_req": vq, "cu_count": cu, "cu_count_source": cu_src, "tables": tables,
              "native_rows": C["sel"]["native_rows"] if C["sel"] else None,
              "tol_discrimination": "upper bound; does not separate sink / split count / P format choices on its own"}
    return StageCode(defs, f"{sid}(S, i, X)", numerics, native=None, report=report)


def _store_sgl(e, fmt, mode, what):
    """``_Err.store`` for an rne or a truncating store. Truncation keeps the grid of ``fmt`` (spacing 2u), so the
    crossing model is the same (an element whose two values differ by delta crosses with probability <= delta / u,
    off by one step <= 2u). With ``carried_rounding`` both sides truncate: their residues are uniform on [0, 2u) with
    the same mean, which cancels in the difference, so the quadrature term stays _Err.store's 2u^2 / 3."""
    if mode == "rne":
        return e.store(fmt, what)
    if mode != "trunc" or fmt != "bf16":
        raise ValueError(f"{what}: a {mode!r} store to {fmt}: rne, or trunc to bf16")
    return e.store(fmt, f"{what} (truncation: the bf16 grid; same crossing model and residue variance)")


def derive_numerics_sgl(C, *, hidden, tp, n_keys, out_fmt, carried_rounding=False):
    """The SGLang stage's tol, derived as ``derive_numerics`` (the same _Err model, assumptions and safety) over this
    chain's stores: the q latent stored before the head GEMM's activation quant (the q_lora store), the heads / kv
    rows stored once after the fp32 norm + rope (no record quant: bf16 rows), the compressor projection stored
    before pooling, the entry stored bf16, P stored for P.V, the decode output stored, inverse-roped and stored again,
    o_a with the bf16 weight, the o_b activation quant and partial. The index q / key fp8 quants change the selection
    only (discrete, adopted at exact ties): no term."""
    import ref_stage_lib as L
    u32 = L.unit_roundoff("fp32")
    act, lin, mats = C["act"], C["lin"], C["mats"]

    def ops(n, what):
        return L.Bound(n * u32, [f"{what}: {n} fp32 roundings / approximate ops = {n * u32:.3g}"])

    note = L.Bound(0.0, ["model assumptions: (a) the P store treats the relative q.k error as the absolute "
                         "logit error, i.e. |logit| = scale * |q . k| about 1; (b) per-element crossings only: a "
                         "block-scaled store whose block scale flips (fp8 group quants) is not modelled; (c) the "
                         "index q / key fp8 quants act on the selection only (discrete): no term"])
    qkv = _Err(carried_rounding=carried_rounding).add(note).add(L.dot(hidden, "fp32", what="fused q-lora | kv GEMM "
                                                                     "accumulate (its activation quant reads the "
                                                                     "stage input and is repeated exactly: no term)"))
    qkv = qkv.store(mats["qkv"]["out"], "qr | kv stored")
    q = qkv.add(L.dot(C["q_lora"], "fp32", what="q latent RMSNorm sum of squares")).add(ops(2, "rsqrt, weight multiply"))
    q = _store_sgl(q, C["q_lora_store"], C.get("q_lora_round", "rne"),
                   "q_lora store: the normed q latent stored before the head GEMM")
    q = q.store(lin["act_fmt"], "wq_b activation fp8 group quant of the stored q latent")
    q = q.sum(L.dot(C["q_lora"], "fp32", what="wq_b accumulate"), "wq_b")
    q = q.store(mats["q_b"]["out"], "wq_b output stored")
    q = q.add(L.dot(C["hd"], "fp32", what="per-head RMSNorm sum of squares")).add(ops(3, "rsqrt, rope fma"))
    q = q.store(act, "normed / roped q stored")
    k = qkv.add(L.dot(C["hd"], "fp32", what="kv RMSNorm sum of squares")).add(ops(4, "rsqrt, weight multiply, rope "
                                                                                       "fma"))
    k = k.store(act, "normed / roped kv row stored (the window row)")
    owns = [k.sum(L.Bound(0.0, []), "own window row in the q.k and P.V sums")]
    K = C["ext"]["main"]
    span = K["ratio"] * K["coff"]
    e = _Err(carried_rounding=carried_rounding).add(L.dot(hidden, "fp32", what="compressor projection accumulate"))
    e = e.store(K["proj_fmt"], "compressor projection stored before the fp32 state row")
    e = e.add(ops(1, "ape add (fp32)")).sum(L.dot(span, "fp32", what=f"softmax pooling over {span} rows"),
                                            "pooling").add(ops(2, "softmax exp, divide"))
    e = e.add(L.dot(K["d"], "fp32", what="entry RMSNorm sum of squares")).add(ops(4, "rsqrt, weight, rope fma"))
    e = e.store(K["record_fmt"], "compressed entry stored")
    owns.append(e.sum(L.Bound(0.0, []), "own compressed entry (group end) in the q.k and P.V sums"))
    lg = q.sum(L.dot(C["hd"], "fp32", what="q . k accumulate"), "q . k").add(ops(2, "scale multiply, exp2"))
    pb = lg.store(C["dec"]["p_fmt"], "softmax numerator P stored before the P.V dot (logit error = relative P "
                                     "error, assumption (a))")
    o = pb.sum(L.dot(n_keys, "fp32", what=f"P.V accumulate over <= {n_keys} keys"), "P.V").add(
        ops(3, "split combine, sink, 1 / l"))
    for b in owns:
        o = o.add(L.Bound(b.rms, b.why + [f"one recomputed key of softmax weight <= 1: its {b.rms:.3g} added to the "
                                          f"output unscaled (upper bound)"]))
    o = o.store(C["dec"]["o_fmt"], "attention output stored")
    o = o.add(ops(2, "inverse rope fma (fp32 table)")).store(C["dec"]["o_fmt"], "inverse-roped output stored")
    z = o.sum(L.dot(C["nh"] * C["hd"] // C["groups"], "fp32", what="o_a grouped einsum accumulate (the bf16 weight as "
                                                                    "loaded, the same on both sides)"), "o_a")
    z = z.store(C["o_a"]["out_fmt"], "o_a output z stored").store(lin["act_fmt"], "o_b activation fp8 group quant of z")
    part = z.sum(L.dot(C["o_b_k"], "fp32", what="o_b accumulate"), "o_b").store(
        mats["o_b"]["out"], "o_b partial stored (the reference rounds it too)")
    rms = L.Bound(part.rms, part.why)
    if tp > 1:
        rms = rms + L.allreduce_bound(tp, partial_fmt=None, out_fmt=None)
    mx = L.max_over(rms, hidden)
    last = 2 * L.unit_roundoff(out_fmt) if C["ar_round"] == "trunc" else L.unit_roundoff(out_fmt)
    mx = mx + L.Bound(last, [f"output stored {out_fmt} ({C['ar_round']}) on both sides (the reference repeats it): an "
                             f"element across a store boundary moves one ulp <= {last:.3g}"])
    out = mx.as_tol(2)
    if not carried_rounding:
        alt = derive_numerics_sgl(C, hidden=hidden, tp=tp, n_keys=n_keys, out_fmt=out_fmt, carried_rounding=True)["tol"]
        out["derivation"] = list(out["derivation"]) + [
            f"not added: the two sides' independent roundings at the stores that carry a dense error (RMS "
            f"sqrt(2/3) u each, in quadrature); with them the tol would be {alt:.4g} ({alt / out['tol'] - 1:.0%} "
            f"higher), inside the x2 safety factor applied above"]
    return out
