"""O2 family: the sparse latent attention stage (recipe attn_sparse_latent, stage attn).

The stage is one captured attention call (positions, hidden) -> out on every tensor-parallel rank: a rank's
partial, then the TP all-reduce. The facts ``has_compressor`` / ``has_indexer`` pick one of three variants:
window rows only; window rows plus every compressed entry; window rows plus the ``index_topk`` compressed
entries an indexer selects. The generated reference (float64, ``ref_stage_lib`` helpers only) of a rank:

  projection  the fused low-rank q | kv GEMM (B-preshuffled fp8 weight, the ``linear`` table's activation
              quant); the q latent is RMS-normed and fp8 group-quantised once (``q_quant``) and feeds the head
              GEMM (and the indexer's, when there is one) as is; heads: RMSNorm without weight, rope on the
              trailing rope dims (``L.rope_tail``), stored in the model dtype. kv: RMSNorm, rope, stored.
  window      the captured window cache rows before the current position (``L.ds_mla_decode``, the writer's
              fp8 flavour) and, for the current position, the row recomputed here and passed through the
              record format (encode -> decode). Cache pages are captured AFTER the step's own write, so every
              row the step writes is recomputed, never read back.
  entries     the compressed cache read in its reader's format; at a group end ((pos + 1) % ratio == 0) the
              closing entry is recomputed: the group's fp32 state rows (captured for the earlier positions,
              recomputed for pos), ``L.compress_pool``, RMSNorm, rope at the group's first position, record.
  selection   indexer only, once there are more entries than ``index_topk``: index q (head GEMM of the fp8 q
              latent, rope, per-head UE8M0 fp8), per-head weights, the keys as the READER decodes the bytes
              (``L.fp8_rows_decode``; at a group end the step's own key is recomputed), ``L.indexer_scores``
              with the kernel's NaN rule, ``L.topk_ties``: the captured native rows are consulted only inside
              the tie band and every adoption is counted in REPORT; the native rows are never the selection.
  decode      ``L.split_decode_attention`` over [window rows, entries] with the backend's P format, tile and
              split count (the backend heuristic on the CU count of the device and the index BUFFER widths),
              the sink only in the combine, then ``L.inverse_rope`` and the store.
  output      grouped low-rank o_a (dequantised weight in the table's format, ``L.grouped_linear``), o_b
              (B-preshuffled fp8), the partial stored, ``L.allreduce`` rounded per the stage's all-reduce.

Decode calls of T > 1 rows (several requests, each its own context; ``call_widths``) are T sequences of one query
row each: row t reads position t, hidden row t, the captured ``kv_window[t]`` of every cache and native index row t,
runs the one-row chain above with the split count of a T-row call (the heuristic's ``num_queries`` is the call's
query rows), and the rows' partials are stacked before the all-reduce (``CODE_ROWS``). A stage called with width 1
only emits ``CODE`` unchanged.

A task declaring target_verify (``verify_of``: meta.mt.verify / the facts' phases, q_per_req, cases; chain, static Q)
emits ``CODE_VERIFY``: a call of T = R x Q rows (the window cache holds R request windows) is R blocks of Q tokens; row
i = request i // Q, token j = i % Q at position P_r + j. Token j reads the captured rows before P_r and the rows
tokens 0 .. j of its block write, recomputed (the pages are post-write: never read back); the compressor groups and
index keys closed inside the block are recomputed per token in order, the indexer runs per token row (native index
row i), and the split count is the decode heuristic at num_queries = T (vLLM runs verify rows -- Q-token rows under a
speculative config -- through the same rocm sparse decode). So token j's row is the last row of j + 1 sequential
decode steps. Verify on another framework (the SGLang verify branches of this attention), tree / ragged verify: Gap.

Formats, rounding and split parameters are ``ref`` parameters of the stage's native backend tables
(``sparse_mla_decode``, ``compress``, ``index_topk``, ``linear``); sizes come from the weight shapes and the
normalised facts, cross-checked against each other; anything missing or contradictory raises Gap and the
stage keeps its stub. No model is named here.
"""

from __future__ import annotations

import math
from fractions import Fraction

from contract_ref_emit import Gap, StageCode, family

FP8_FMTS = ("fp8_e4m3", "fp8_e4m3fnuz")
SCALE_BYTES = {"fp32": 4}          # bytes of a per-row key scale of the named format (fp8_rows_decode 'fp32')


# ---------------------------------------------------------------------------
# small pure helpers (also used by the tests)
# ---------------------------------------------------------------------------

def per_gfx(v, gfx, what):
    """A table value keyed by gfx prefix (every key starts with 'gfx') resolved for ``gfx``; nested dicts are
    resolved member by member; anything else as is."""
    if isinstance(v, dict) and v and all(str(k).startswith("gfx") for k in v):
        hit = next((x for k, x in sorted(v.items(), key=lambda kv: -len(kv[0])) if gfx.startswith(k)), None)
        if hit is None:
            raise Gap(f"{what}: no value for {gfx or '?'} (the table lists {sorted(v)})")
        return hit
    if isinstance(v, dict):
        return {k: per_gfx(x, gfx, f"{what}.{k}") for k, x in v.items()}
    return v


def _cdiv(a, b):
    return -(-int(a) // int(b))


def decode_num_splits(num_queries, heads_blocks, main_len, extra_len, *, cu, block_k, max_splits, wave_cost):
    """Split count of the split-K sparse decode, written from vLLM
    ``vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`` (commit f09d5e30c) ``_decode_num_splits`` (3729-3794)
    and ``_decode_partial_iters`` (3710-3726), the backend table's fact split_heuristic.

    ``num_queries``: the call's query rows (the source's ``q.shape[0]``; T for a decode call of T sequences).
    ``work`` = num_queries * heads_blocks workgroups per split. A split count s costs
    waves(s) * (1 / s + wave_cost), waves(s) = ceil(work * s / cu); the cheapest s in 1 .. max_splits wins and
    an exact tie goes to the smaller s (the source compares with a 1e-9 margin; costs are compared exactly
    here). When the winner is > 1 and a segment is non-empty, the result is lowered to the smallest s with the
    same wave count and the same tile walk: the BLOCK_K tiles one workgroup walks, summed over the two
    segments, ceil(ceil(len / s) / block_k) each (0 for an empty segment)."""
    work = max(1, int(num_queries) * int(heads_blocks))
    units = max(1, int(cu))
    lens = [int(n) for n in (main_len, extra_len) if n > 0]

    def waves(s):
        return _cdiv(work * s, units)

    def walk(s):
        return sum(_cdiv(_cdiv(n, s), block_k) for n in lens)

    mu = Fraction(wave_cost)
    pick = min(range(1, int(max_splits) + 1), key=lambda s: (waves(s) * (Fraction(1, s) + mu), s))
    if pick == 1 or not lens:
        return pick
    same = [s for s in range(1, pick) if waves(s) == waves(pick) and walk(s) == walk(pick)]
    return same[0] if same else pick


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _shape(ctx, name):
    e = (ctx.F.get("weight_index") or {}).get(name)
    if not e:
        raise Gap(f"weight {name!r} has no recorded shape (weight_index)")
    return [int(x) for x in e[0]]


def _role(ctx, sid, key):
    role = ((ctx.specs.get(sid) or {}).get("ref_weights") or {}).get(key)
    if not role:
        raise Gap(f"recipe gives no ref_weights[{key!r}] for stage {sid}")
    return role


def _module(ctx, sid, key):
    """The module prefix (an alias of the recipe's ref_weights[key] role) holding some of the stage's weights."""
    import contract_aliases as CA
    role = _role(ctx, sid, key)
    ws = [str(w) for w in ctx.by_id[sid].get("weights") or []]
    for a in CA.WEIGHT_ALIASES.get(role, (role,)):
        if any(w.startswith(a + ".") for w in ws):
            return a
    raise Gap(f"stage {sid}: no module of role {role!r} among its weights")


def _buffer(ctx, sid, key):
    """The one stage tensor of the recipe's ref_weights[key] role resolved by the generic recipe item
    expansion (contract_aliases.expand_weight_list), e.g. a rotary cache item."""
    import contract_aliases as CA
    role = _role(ctx, sid, key)
    ws = [str(w) for w in ctx.by_id[sid].get("weights") or []]
    hits = sorted({h for h in CA.expand_weight_list([role], ws) if h in ws})
    if len(hits) != 1:
        raise Gap(f"stage {sid}: role {role!r} resolves to {hits}, not one tensor")
    return hits[0]


def _block_scale(ctx, sid, wname, block):
    """The block scale of an fp8 weight: ``<proj>.weight_scale_inv`` when present; else the one tensor directly
    under the owning module whose name holds 'scale' and whose shape is the weight's block-scale shape (a
    post-load repack moved it there, e.g. a B-preshuffled GEMM's own scale)."""
    ws = [str(w) for w in ctx.by_id[sid].get("weights") or []]
    mod = wname[:-len(".weight")] if wname.endswith(".weight") else wname
    if f"{mod}.weight_scale_inv" in ws:
        return f"{mod}.weight_scale_inv"
    n, k = _shape(ctx, wname)[:2]
    want = [_cdiv(n, block[0]), _cdiv(k, block[1])]
    parent = mod.rsplit(".", 1)[0] if "." in mod else ""
    hits = [w for w in ws if w.startswith(parent + ".") and "." not in w[len(parent) + 1:]
            and "scale" in w[len(parent) + 1:] and _shape(ctx, w)[:2] == want]
    if len(hits) != 1:
        raise Gap(f"weight {wname}: no unique block scale (weight_scale_inv or a {want} 'scale' tensor of "
                  f"{parent or 'the layer'}): {hits}")
    return hits[0]


def _check_of(ctx, sid):
    ch = [c for c in ctx.checks if sid in (c.get("stages") or [])]
    if len(ch) != 1 or list(ch[0].get("stages") or []) != [sid]:
        raise Gap(f"stage {sid} is not the only stage of exactly one check")
    return ch[0]


def _cu_count(F):
    """The serving device's CU count from the facts (meta.cu_count, else the plan's device identity) and where
    it came from; Gap when none is recorded (the count is a device property: no per-arch default)."""
    if isinstance(F.get("cu_count_conflict"), dict):
        raise Gap(f"the serving device's CU count is recorded twice, differently ({F['cu_count_conflict']}: "
                  f"meta / plan vs the capture worker's facts); the decode split count depends on it")
    for key in ("cu_count", "device_cu_count"):
        v = F.get(key)
        if _num(v) and int(v) >= 1:
            return int(v), (f"fact {key} ({F['cu_count_source']})" if key == "cu_count" and F.get("cu_count_source")
                            else f"fact {key}")
    raise Gap("the serving device's CU count is not recorded (facts cu_count / device_cu_count: meta.cu_count or "
              "the plan's device.physical_cu_count); the decode split count depends on it")


# ---------------------------------------------------------------------------
# the generated code (``@P@`` = private prefix of the stage, ``@SID@`` = the stage id,
# ``@POS@`` / ``@HID@`` = the stage's two input ports)
# ---------------------------------------------------------------------------

CODE = '''
@P@F8 = {"fp8_e4m3": torch.float8_e4m3fn, "fp8_e4m3fnuz": torch.float8_e4m3fnuz}
@P@TIES = {}


def @P@cached(S, tag, make):
    """Session-wide store of values that do not change between calls (dequantised weights; a rank's partial
    for the same step and input bytes)."""
    try:
        box = S._ref_memo
    except AttributeError:
        box = S._ref_memo = {}
    key = ("@SID@",) + tuple(tag)
    if key not in box:
        box[key] = make()
    return box[key]


def @P@wdq(S, r, m):
    """Matrix m of the constants as float64: its fp8 block weight (unshuffled first when B-preshuffled) times
    the expanded block scale."""
    M, G = @P@C["mats"][m], @P@C["lin"]

    def make():
        raw = S.w(r, M["w"])
        if M["pre"]:
            raw = L.unshuffle_bpreshuffle(raw, G["layout"])
        return L.dequant_block(raw, S.w(r, M["s"]), G["block"])
    return @P@cached(S, ("w", r, m), make)


def @P@gemm(S, r, a, m, quant):
    """a @ matrix_m^T summed in float64 (the native accumulates fp32), stored in the matrix's output format.
    quant: the linear table's dynamic fp8 activation quant of a first; else a already holds the fp8 values."""
    G = @P@C["lin"]
    if quant:
        a = L.act_quant_fp8(a, G["act_group"], G["act_fmt"], scale_op=G["scale_op"], q_op=G["q_op"],
                            eps=G["act_eps"])
    return L.round_to(a @ @P@wdq(S, r, m).t(), @P@C["mats"][m]["out"])


def @P@record(rows, write_fmt, read_fmt, fp8_max, floor):
    """rows [n, head] as the packed latent record stores them (writer's fp8 flavour) and the decode reads them."""
    R = @P@C["rec"]
    dims = {"nope": R["nope"], "rope": R["rope"], "quant_block": R["quant_block"]}
    packed = L.ds_mla_encode(rows, fmt=write_fmt, fp8_max=fp8_max, amax_floor=floor,
                             quant_input_fmt=@P@C["act"], **dims)
    return L.ds_mla_decode(packed, fmt=read_fmt, layout="token", **dims)


def @P@paged(cache, read):
    """A captured cache window decoded by read(pages): (rows [entries, width] in entry order, entry number of
    the first row)."""
    win = cache["kv_window"][0]
    got = read(win["pages"])
    return got.reshape(-1, got.shape[-1]), int(win["first_block"]) * int(cache["entries_per_block"])


def @P@latent_pages(fmt):
    R = @P@C["rec"]
    return lambda pg: L.ds_mla_decode(pg, nope=R["nope"], rope=R["rope"], quant_block=R["quant_block"], fmt=fmt)


def @P@project(S, r, x, at, cs):
    """(heads [nh, hd] normed / roped / stored, the fp8 q latent, the roped kv row [1, hd] stored)."""
    C, nm, QQ = @P@C, @P@C["names"], @P@C["qq"]
    q_lat, kv_lat = @P@gemm(S, r, x, "qkv", True).split([C["q_lora"], C["hd"]], dim=-1)
    q8 = L.act_quant_fp8(L.rmsnorm(q_lat, S.w(r, nm["q_norm"]), C["eps"]), QQ["group"], QQ["fmt"],
                         scale_op=QQ["scale_op"], q_op=QQ["q_op"])
    heads = @P@gemm(S, r, q8, "q_b", False).reshape(-1, C["nh"], C["hd"])
    heads = L.rmsnorm(heads, torch.ones(C["hd"], dtype=torch.float64), C["eps"])
    heads = L.round_to(L.rope_tail(heads, at, cs, C["rope"]), C["act"])[0]
    kv = L.round_to(L.rmsnorm(kv_lat, S.w(r, nm["kv_norm"]), C["eps"]), C["act"])
    return heads, q8, L.round_to(L.rope_tail(kv, at, cs, C["rope"]), C["act"])


def @P@window(by_path, p, kv):
    """The window segment: captured rows of the positions before p, then the step's own row through the record."""
    Wd = @P@C["win"]
    rows, base = @P@paged(by_path[Wd["path"]], @P@latent_pages(Wd["fmt"]))
    start = max(0, p - Wd["len"] + 1)
    if start < base:
        raise ValueError(f"window cache {Wd['path']} holds rows from {base}, the window starts at {start}")
    mine = @P@record(kv, Wd["fmt"], Wd["fmt"], Wd["fp8_max"], Wd["floor"])
    return torch.cat([rows[start - base:p - base], mine])


def @P@closing(S, r, x, p, by_path, cs, part):
    """The pooled row compressor ``part`` emits at the group end p: the group's fp32 state rows (captured for the
    earlier positions; position p's computed here: projection, its score half plus the ape row of p % ratio),
    softmax pooling, RMSNorm, rope at the group's first position."""
    K = @P@C["ext"][part]
    R, d, h = K["ratio"], K["d"], K["coff"]
    proj = L.round_to(L.linear(x, S.w(r, K["proj"])), K["proj_fmt"])[0]
    score = L.round_to(proj[h * d:] + L.f64(S.w(r, K["ape"]))[p % R], K["proj_fmt"])
    rows, base = @P@paged(by_path[K["state"]], L.f64)
    start = max(0, p - R * h + 1)
    if start < base:
        raise ValueError(f"state cache {K['state']} holds rows from {base}, the group starts at {start}")
    group = torch.cat([rows[start - base:p - base], torch.cat([proj[:h * d], score])[None]])
    pooled = L.compress_pool(group[:, :h * d], group[:, h * d:], ratio=R, overlap=K["overlap"])
    pooled = L.rmsnorm(pooled[None], S.w(r, K["norm"]), @P@C["eps"])
    first = torch.tensor([p - p % R], dtype=torch.int64)
    return L.round_to(L.rope_tail(pooled, first, cs, @P@C["rope"]), K["proj_fmt"])[0]


def @P@fresh_key(S, r, x, p, by_path, cs):
    """The index key the step writes at a group end, as bytes in the writer's flavour + its scale, then read back
    the way the logits kernel reads them."""
    Sel, K = @P@C["sel"], @P@C["ext"]["index"]
    KF = K["key"]
    v = L.round_to(@P@closing(S, r, x, p, by_path, cs, "index"), KF["quant_input_fmt"])
    vals, e = L.ue8m0_quant(v, KF["fmt"], fp8_max=KF["fp8_max"], amax_floor=K["amax_floor"])
    raw = torch.cat([vals.to(torch.float32).to(@P@F8[KF["fmt"]]).view(torch.uint8),
                     torch.exp2(e.to(torch.float64)).to(torch.float32).reshape(1).view(torch.uint8)])
    got, _ = L.fp8_rows_decode(raw[None], dim=Sel["dim"], fmt=Sel["key_read_fmt"], scale=Sel["key_scale"],
                               layout="token")
    return got[0]


def @P@index_query(S, r, x, at, q8, cs):
    """(index q fp8 values [heads, dim], per-head weights with the q scale and both softmax scales folded in)."""
    C, Sel = @P@C, @P@C["sel"]
    iq = @P@gemm(S, r, q8, "index_q_b", False).reshape(-1, Sel["heads"], Sel["dim"])
    iq = L.round_to(L.rope_tail(iq, at, cs, C["rope"]), C["act"])[0]
    qv, qe = L.ue8m0_quant(iq, Sel["q_fmt"], fp8_max=Sel["q_fp8_max"], amax_floor=Sel["q_amax_floor"])
    hw = L.round_to(L.linear(x, S.w(r, Sel["weights"])), Sel["weights_fmt"])[0]
    for f in (torch.exp2(qe[..., 0].to(torch.float64)), Sel["softmax_scale"], Sel["head_scale"]):
        hw = L.round_to(hw * f, Sel["weight_fold_fmt"])
    return qv, hw


def @P@choose(S, i, r, x, at, q8, cs, by_path, n, fresh):
    """Ids (ascending) of the index_topk entries of n the indexer keeps; ties at the cut go the kernel's way
    (counted in REPORT)."""
    Sel = @P@C["sel"]
    qv, hw = @P@index_query(S, r, x, at, q8, cs)
    keys, base = @P@paged(by_path[Sel["key_cache"]], lambda pg: L.fp8_rows_decode(
        pg, dim=Sel["dim"], fmt=Sel["key_read_fmt"], scale=Sel["key_scale"])[0])
    if base:
        raise ValueError(f"index key cache {Sel['key_cache']} starts at entry {base}, not 0")
    keys = keys[:n].clone()
    if fresh is not None:
        keys[n - 1] = fresh
    score = L.indexer_scores(qv, keys, hw, relu_nan=Sel["relu_nan"])
    kept = L.native_index_rows(S.extra(r, i), Sel["set"])
    if kept is not None:
        kept = kept.reshape(-1, kept.shape[-1])[:1]
    ids, tied = L.topk_ties(score, @P@C["topk"], tie_rel=Sel["tie_rel"], native_ids=kept)
    @P@TIES[(int(i), int(r))] = int(tied.sum())
    REPORT.setdefault("@SID@", {})[int(i)] = sum(c for (s, _), c in @P@TIES.items() if s == int(i))
    return torch.sort(ids.reshape(-1)).values


def @P@entries(S, i, r, x, at, q8, cs, by_path):
    """The compressed segment the decode walks: every entry so far, or the indexer's choice of them."""
    C, E = @P@C, @P@C["ext"]
    p, R = int(at[0]), E["ratio"]
    n = (p + 1) // R
    rows, base = @P@paged(by_path[E["path"]], @P@latent_pages(E["read_fmt"]))
    if base:
        raise ValueError(f"compressed cache {E['path']} starts at entry {base}, not 0")
    rows, fresh = rows[:n].clone(), None
    if n and (p + 1) % R == 0:
        M = E["main"]
        rows[n - 1] = @P@record(@P@closing(S, r, x, p, by_path, cs, "main")[None], M["record_fmt"], E["read_fmt"],
                                M["record_fp8_max"], M["amax_floor"])[0]
        if C["sel"]:
            fresh = @P@fresh_key(S, r, x, p, by_path, cs)
    if C["sel"] and n > C["topk"]:
        rows = rows[@P@choose(S, i, r, x, at, q8, cs, by_path, n, fresh)]
    return rows


def @P@out_proj(S, r, att):
    """o_a per local group (the dequantised weight stored in its table format), then o_b: the bf16 partial."""
    C, OA = @P@C, @P@C["o_a"]
    wa = @P@cached(S, ("o_a", r), lambda: L.round_to(@P@wdq(S, r, "o_a"), OA["weight_fmt"]))
    z = L.round_to(L.grouped_linear(att.reshape(att.shape[0], -1), wa, C["groups"]), OA["out_fmt"])
    return @P@gemm(S, r, z, "o_b", True)


def @P@rank_out(S, i, r, positions, x):
    """Rank r's partial of the attention call of step i."""
    C, D = @P@C, @P@C["dec"]
    at = torch.tensor([int(positions.reshape(-1)[0])], dtype=torch.int64)
    p = int(at[0])
    by_path = dict((e["path"], e) for e in LC.kv_entries(S.extra(r, i)))
    cs = S.w(r, C["names"]["rotary"])
    heads, q8, kv = @P@project(S, r, x, at, cs)
    segments = [@P@window(by_path, p, kv)]
    if C["ext"]:
        segments.append(@P@entries(S, i, r, x, at, q8, cs, by_path))
    att = L.split_decode_attention(heads, [(s[:, None], s[:, None]) for s in segments], scale=C["scale"],
                                   sinks=S.w(r, C["names"]["sink"])[:C["nh"]], p_fmt=D["p_fmt"], tile=D["tile"],
                                   splits=D["splits"], nan_keys_zero=D["nan_keys_zero"])
    att = L.round_to(L.inverse_rope(att[None], at, cs, C["rope"]), D["o_fmt"])
    return @P@out_proj(S, r, att)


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


# ---------------------------------------------------------------------------
# the multi-row decode code (a decode call of T > 1 rows: T sequences, one query row each). Emitted only when the
# stage is called with a width other than 1; a width-1-only stage keeps CODE byte for byte. Built from CODE by
# exact, counted replacements (every helper the two share stays one text): the row index t reaches the indexer
# (native index row t, tie bookkeeping per (step, rank, row)), and rank_out runs the one-row chain per row on that
# row's position / hidden row / captured kv_window[t] of every cache, then stacks the rows' partials.
# ---------------------------------------------------------------------------

_ROWS_RANK_OUT = '''
def @P@reads():
    """Paths of the captured caches the chain reads (one kv_window per sequence each)."""
    C = @P@C
    out = [C["win"]["path"]]
    if C["ext"]:
        E = C["ext"]
        out += [E["path"]] + [E[k]["state"] for k in ("main", "index") if k in E]
    if C["sel"]:
        out.append(C["sel"]["key_cache"])
    return out


def @P@rows_of(by_path, pos):
    """Per row t the cache records restricted to sequence t (kv_window [kv_window[t]]): a decode call of T rows is
    T sequences of one query row each. ValueError (a FAIL with its reason, never a silent row-0 read) when a read
    cache does not hold one window per row, when the recorded query_start_loc is not one row per sequence (a
    verify / ragged step: not modelled here), or when sequence t's recorded seq_len is not positions[t] + 1."""
    T = int(pos.numel())
    for path in @P@reads():
        e = by_path.get(path)
        wins = e.get("kv_window") if isinstance(e, dict) else None
        if not isinstance(wins, list) or len(wins) != T:
            raise ValueError(f"cache {path}: {len(wins) if isinstance(wins, list) else 'no'} captured sequence "
                             f"window(s) for a call of {T} decode rows (one sequence per row)")
        qsl = e.get("query_start_loc")
        if torch.is_tensor(qsl) and (qsl.numel() < T + 1 or not torch.equal(
                qsl.reshape(-1)[:T + 1].to(torch.int64).cpu(), torch.arange(T + 1, dtype=torch.int64))):
            raise ValueError(f"cache {path}: query_start_loc {qsl.reshape(-1).tolist()} is not one query row per "
                             f"sequence for {T} rows (verify / ragged steps are not modelled)")
    wins = by_path[@P@C["win"]["path"]]["kv_window"]
    for t in range(T):
        if int(wins[t]["seq_len"]) != int(pos[t]) + 1:
            raise ValueError(f"row {t}: window cache seq_len {int(wins[t]['seq_len'])} != position {int(pos[t])} + 1")
    return [dict((p, dict(by_path[p], kv_window=[by_path[p]["kv_window"][t]])) for p in @P@reads())
            for t in range(T)]


def @P@rank_out(S, i, r, positions, x):
    """Rank r's partial of the attention call of step i: T decode rows, row t = sequence t (position positions[t],
    hidden row x[t], the captured kv_window[t] of every cache, native index row t), each the one-row chain on its
    own inputs with the split count of a T-row call; the rows' partials stacked [T, hidden]."""
    C, D = @P@C, @P@C["dec"]
    pos = positions.reshape(-1)
    T = int(pos.numel())
    if x.shape[0] != T:
        raise ValueError(f"{T} positions vs {x.shape[0]} hidden rows")
    splits = D["splits"].get(T)
    if splits is None:
        raise ValueError(f"a call of {T} rows: the reference holds split counts for {sorted(D['splits'])} rows")
    seqs = @P@rows_of(dict((e["path"], e) for e in LC.kv_entries(S.extra(r, i))), pos)
    cs = S.w(r, C["names"]["rotary"])
    parts = []
    for t in range(T):
        at = torch.tensor([int(pos[t])], dtype=torch.int64)
        p, xt, by_path = int(at[0]), x[t:t + 1], seqs[t]
        heads, q8, kv = @P@project(S, r, xt, at, cs)
        segments = [@P@window(by_path, p, kv)]
        if C["ext"]:
            segments.append(@P@entries(S, i, r, xt, at, q8, cs, by_path, t))
        att = L.split_decode_attention(heads, [(s[:, None], s[:, None]) for s in segments], scale=C["scale"],
                                       sinks=S.w(r, C["names"]["sink"])[:C["nh"]], p_fmt=D["p_fmt"], tile=D["tile"],
                                       splits=splits, nan_keys_zero=D["nan_keys_zero"])
        att = L.round_to(L.inverse_rope(att[None], at, cs, C["rope"]), D["o_fmt"])
        parts.append(@P@out_proj(S, r, att))
    return torch.cat(parts)
'''


def _rows_code():
    """CODE for a T-row decode call (see the block comment above); each replacement must hit exactly once."""
    a = CODE.index("\ndef @P@rank_out(")
    b = CODE.index("\ndef @SID@(")
    code = CODE[:a] + _ROWS_RANK_OUT + CODE[b - 1:]
    for old, new in (
            ("def @P@choose(S, i, r, x, at, q8, cs, by_path, n, fresh):",
             "def @P@choose(S, i, r, x, at, q8, cs, by_path, n, fresh, t=0):"),
            ("        kept = kept.reshape(-1, kept.shape[-1])[:1]\n",
             "        kept = kept.reshape(-1, kept.shape[-1])\n"
             "        kept = kept[t:t + 1] if kept.shape[0] > t else None\n"),
            ("    @P@TIES[(int(i), int(r))] = int(tied.sum())\n",
             "    @P@TIES[(int(i), int(r), int(t))] = int(tied.sum())\n"),
            ("sum(c for (s, _), c in @P@TIES.items() if s == int(i))",
             "sum(c for (s, _, _), c in @P@TIES.items() if s == int(i))"),
            ("def @P@entries(S, i, r, x, at, q8, cs, by_path):", "def @P@entries(S, i, r, x, at, q8, cs, by_path, t=0):"),
            ("rows = rows[@P@choose(S, i, r, x, at, q8, cs, by_path, n, fresh)]",
             "rows = rows[@P@choose(S, i, r, x, at, q8, cs, by_path, n, fresh, t)]")):
        if code.count(old) != 1:
            raise AssertionError(f"multi-row code: {old!r} found {code.count(old)} times in CODE")
        code = code.replace(old, new)
    return code


CODE_ROWS = _rows_code()


# ---------------------------------------------------------------------------
# the verify code (a target_verify call: R requests x Q tokens = T rows, chain, static Q). Emitted only when the
# task declares target_verify with Q > 1 (``verify_of``): CODE_ROWS (its decode rows path renamed decode_rows) plus
# the in-block causal per-token chain below; rank_out dispatches on the captured window cache's sequence count (T
# windows: a decode call; T / Q: a verify call).
# ---------------------------------------------------------------------------

_VERIFY_CODE = '''
def @P@vseqs(by_path, pos, Q):
    \"\"\"(first positions P_j, per request j the cache records restricted to request j) of a verify call of T = R x Q
    rows, row i = request i // Q, token i % Q at position P_j + i % Q. ValueError (a FAIL with its reason) when a
    read cache does not hold one window per request, the recorded query_start_loc is not Q rows per request, the
    recorded max_query_len is not Q, a request's positions are not P_j .. P_j + Q - 1 or its window cache seq_len is
    not P_j + Q (vLLM: the step's own rows included).\"\"\"
    T = int(pos.numel())
    R = T // Q
    for path in @P@reads():
        e = by_path.get(path)
        wins = e.get("kv_window") if isinstance(e, dict) else None
        if not isinstance(wins, list) or len(wins) != R:
            raise ValueError(f"cache {path}: {len(wins) if isinstance(wins, list) else 'no'} captured sequence "
                             f"window(s) for a verify call of {R} requests x {Q} tokens")
        qsl = e.get("query_start_loc")
        if torch.is_tensor(qsl) and (qsl.numel() < R + 1 or not torch.equal(
                qsl.reshape(-1)[:R + 1].to(torch.int64).cpu(), torch.arange(0, T + 1, Q, dtype=torch.int64))):
            raise ValueError(f"cache {path}: query_start_loc {qsl.reshape(-1).tolist()} is not {Q} query rows per "
                             f"request for {R} requests")
        mq = e.get("max_query_len")
        mq = int(mq.reshape(-1)[0]) if torch.is_tensor(mq) and mq.numel() else mq
        if isinstance(mq, int) and mq != Q:
            raise ValueError(f"cache {path}: max_query_len {mq} != Q {Q}")
    wins = by_path[@P@C["win"]["path"]]["kv_window"]
    firsts = []
    for j in range(R):
        p0 = int(pos[j * Q])
        if [int(v) for v in pos[j * Q:(j + 1) * Q]] != list(range(p0, p0 + Q)):
            raise ValueError(f"request {j}: positions {pos[j * Q:(j + 1) * Q].tolist()} are not {Q} consecutive "
                             f"positions (rows are request-major)")
        if int(wins[j]["seq_len"]) != p0 + Q:
            raise ValueError(f"request {j}: window cache seq_len {int(wins[j]['seq_len'])} != first position {p0} "
                             f"+ Q {Q}")
        firsts.append(p0)
    return firsts, [dict((p, dict(by_path[p], kv_window=[by_path[p]["kv_window"][j]])) for p in @P@reads())
                    for j in range(R)]


def @P@vwindow(by_path, p0, p, mine):
    \"\"\"The window segment of the token at p of a block starting at p0: the captured rows of the positions before p0
    (never the step's own: its pages are post-write), then the block's rows p0 .. p recomputed (mine[k] = token k's
    row through the record).\"\"\"
    Wd = @P@C["win"]
    rows, base = @P@paged(by_path[Wd["path"]], @P@latent_pages(Wd["fmt"]))
    start = max(0, p - Wd["len"] + 1)
    mid = max(start, p0)
    if start < mid and start < base:
        raise ValueError(f"window cache {Wd['path']} holds rows from {base}, the window starts at {start}")
    return torch.cat([rows[start - base:mid - base]] + mine[mid - p0:p - p0 + 1])


def @P@vstate(S, r, xr, p0, k, part, own):
    \"\"\"The fp32 state row compressor ``part`` writes for token k of the block (position p0 + k): projection of the
    token's hidden row, its score half plus the ape row of the position.\"\"\"
    key = ("state", part, k)
    if key not in own:
        K = @P@C["ext"][part]
        R, d, h = K["ratio"], K["d"], K["coff"]
        proj = L.round_to(L.linear(xr[k:k + 1], S.w(r, K["proj"])), K["proj_fmt"])[0]
        score = L.round_to(proj[h * d:] + L.f64(S.w(r, K["ape"]))[(p0 + k) % R], K["proj_fmt"])
        own[key] = torch.cat([proj[:h * d], score])
    return own[key]


def @P@vclosing(S, r, xr, p0, c, by_path, cs, part, own):
    \"\"\"The pooled row compressor ``part`` emits at the group end c inside the block: the group's state rows of the
    positions before p0 captured, those of p0 .. c recomputed (vstate), then the pooling of closing.\"\"\"
    key = ("closing", part, c)
    if key not in own:
        K = @P@C["ext"][part]
        R, h = K["ratio"], K["coff"]
        rows, base = @P@paged(by_path[K["state"]], L.f64)
        start = max(0, c - R * h + 1)
        mid = max(start, p0)
        if start < mid and start < base:
            raise ValueError(f"state cache {K['state']} holds rows from {base}, the group starts at {start}")
        group = torch.cat([rows[start - base:mid - base],
                           torch.stack([@P@vstate(S, r, xr, p0, k, part, own) for k in range(mid - p0, c - p0 + 1)])])
        d = K["d"]
        pooled = L.compress_pool(group[:, :h * d], group[:, h * d:], ratio=R, overlap=K["overlap"])
        pooled = L.rmsnorm(pooled[None], S.w(r, K["norm"]), @P@C["eps"])
        first = torch.tensor([c - c % R], dtype=torch.int64)
        own[key] = L.round_to(L.rope_tail(pooled, first, cs, @P@C["rope"]), K["proj_fmt"])[0]
    return own[key]


def @P@vfresh_key(S, r, xr, p0, c, by_path, cs, own):
    \"\"\"The index key the step writes at the in-block group end c (bytes in the writer's flavour + scale), read back
    the way the logits kernel reads them.\"\"\"
    key = ("key", c)
    if key not in own:
        Sel, K = @P@C["sel"], @P@C["ext"]["index"]
        KF = K["key"]
        v = L.round_to(@P@vclosing(S, r, xr, p0, c, by_path, cs, "index", own), KF["quant_input_fmt"])
        vals, e = L.ue8m0_quant(v, KF["fmt"], fp8_max=KF["fp8_max"], amax_floor=K["amax_floor"])
        raw = torch.cat([vals.to(torch.float32).to(@P@F8[KF["fmt"]]).view(torch.uint8),
                         torch.exp2(e.to(torch.float64)).to(torch.float32).reshape(1).view(torch.uint8)])
        got, _ = L.fp8_rows_decode(raw[None], dim=Sel["dim"], fmt=Sel["key_read_fmt"], scale=Sel["key_scale"],
                                   layout="token")
        own[key] = got[0]
    return own[key]


def @P@vchoose(S, i, r, x, at, q8, cs, by_path, n, fresh, t):
    \"\"\"choose for token row t of a verify call: the keys closed inside the block (fresh {entry: key}) are the
    recomputed ones; native index row t is consulted only in the tie band.\"\"\"
    Sel = @P@C["sel"]
    qv, hw = @P@index_query(S, r, x, at, q8, cs)
    keys, base = @P@paged(by_path[Sel["key_cache"]], lambda pg: L.fp8_rows_decode(
        pg, dim=Sel["dim"], fmt=Sel["key_read_fmt"], scale=Sel["key_scale"])[0])
    if base:
        raise ValueError(f"index key cache {Sel['key_cache']} starts at entry {base}, not 0")
    keys = keys[:n].clone()
    for e, k in fresh.items():
        keys[e] = k
    score = L.indexer_scores(qv, keys, hw, relu_nan=Sel["relu_nan"])
    kept = L.native_index_rows(S.extra(r, i), Sel["set"])
    if kept is not None:
        kept = kept.reshape(-1, kept.shape[-1])
        kept = kept[t:t + 1] if kept.shape[0] > t else None
    ids, tied = L.topk_ties(score, @P@C["topk"], tie_rel=Sel["tie_rel"], native_ids=kept)
    @P@TIES[(int(i), int(r), int(t))] = int(tied.sum())
    REPORT.setdefault("@SID@", {})[int(i)] = sum(c for (s, _, _), c in @P@TIES.items() if s == int(i))
    return torch.sort(ids.reshape(-1)).values


def @P@ventries(S, i, r, xr, p0, q, at, q8, cs, by_path, t, own):
    \"\"\"The compressed segment of token q of the block (position p = p0 + q): every entry closed so far, the ones
    closed inside the block (group ends p0 .. p) recomputed in order, never read back; or the indexer's choice.\"\"\"
    C, E = @P@C, @P@C["ext"]
    p, R = p0 + q, E["ratio"]
    n = (p + 1) // R
    rows, base = @P@paged(by_path[E["path"]], @P@latent_pages(E["read_fmt"]))
    if base:
        raise ValueError(f"compressed cache {E['path']} starts at entry {base}, not 0")
    rows, fresh = rows[:n].clone(), {}
    M = E["main"]
    for e in range(n):
        c = (e + 1) * R - 1
        if c < p0:
            continue
        rows[e] = @P@record(@P@vclosing(S, r, xr, p0, c, by_path, cs, "main", own)[None], M["record_fmt"],
                            E["read_fmt"], M["record_fp8_max"], M["amax_floor"])[0]
        if C["sel"]:
            fresh[e] = @P@vfresh_key(S, r, xr, p0, c, by_path, cs, own)
    if C["sel"] and n > C["topk"]:
        rows = rows[@P@vchoose(S, i, r, xr[q:q + 1], at, q8, cs, by_path, n, fresh, t)]
    return rows


def @P@verify_rows(S, i, r, pos, x, by_path, Q):
    \"\"\"Rank r's partial of a verify call of T = R x Q rows: per request j, token q (row j * Q + q, position
    P_j + q) runs the one-row chain with the window rows / compressor groups / index keys of tokens 0 .. q of its own
    block recomputed (in-block causal: never a later token's), with the split count of a T-row call; the rows'
    partials stacked [T, hidden].\"\"\"
    C, D = @P@C, @P@C["dec"]
    T = int(pos.numel())
    if x.shape[0] != T:
        raise ValueError(f"{T} positions vs {x.shape[0]} hidden rows")
    splits = D["splits"].get(T)
    if splits is None:
        raise ValueError(f"a call of {T} rows: the reference holds split counts for {sorted(D['splits'])} rows")
    firsts, seqs = @P@vseqs(by_path, pos, Q)
    cs = S.w(r, C["names"]["rotary"])
    Wd = C["win"]
    parts = []
    for j, p0 in enumerate(firsts):
        xr, bp, own, mine = x[j * Q:(j + 1) * Q], seqs[j], {}, []
        for q in range(Q):
            t, p = j * Q + q, p0 + q
            at = torch.tensor([p], dtype=torch.int64)
            heads, q8, kv = @P@project(S, r, xr[q:q + 1], at, cs)
            mine.append(@P@record(kv, Wd["fmt"], Wd["fmt"], Wd["fp8_max"], Wd["floor"]))
            segments = [@P@vwindow(bp, p0, p, mine)]
            if C["ext"]:
                segments.append(@P@ventries(S, i, r, xr, p0, q, at, q8, cs, bp, t, own))
            att = L.split_decode_attention(heads, [(s[:, None], s[:, None]) for s in segments], scale=C["scale"],
                                           sinks=S.w(r, C["names"]["sink"])[:C["nh"]], p_fmt=D["p_fmt"],
                                           tile=D["tile"], splits=splits, nan_keys_zero=D["nan_keys_zero"])
            att = L.round_to(L.inverse_rope(att[None], at, cs, C["rope"]), D["o_fmt"])
            parts.append(@P@out_proj(S, r, att))
    return torch.cat(parts)


def @P@rank_out(S, i, r, positions, x):
    \"\"\"Rank r's partial of the attention call of step i: a verify call (the window cache holds T / Q request
    windows) or a decode call of T rows (decode_rows: T windows).\"\"\"
    pos = positions.reshape(-1)
    T, Q = int(pos.numel()), int(@P@C["dec"]["q"])
    by_path = dict((e["path"], e) for e in LC.kv_entries(S.extra(r, i)))
    wins = (by_path.get(@P@C["win"]["path"]) or {}).get("kv_window")
    if Q > 1 and isinstance(wins, list) and len(wins) * Q == T:
        return @P@verify_rows(S, i, r, pos, x, by_path, Q)
    return @P@decode_rows(S, i, r, positions, x)
'''


def _verify_code():
    """CODE for a stage with target_verify calls (see the block comment above)."""
    old = ("\ndef @P@rank_out(S, i, r, positions, x):\n"
           "    \"\"\"Rank r's partial of the attention call of step i: T decode rows")
    if CODE_ROWS.count(old) != 1:
        raise AssertionError("verify code: the multi-row rank_out is not found once in CODE_ROWS")
    code = CODE_ROWS.replace(old, old.replace("@P@rank_out(", "@P@decode_rows("))
    b = code.index("\ndef @SID@(")
    return code[:b] + _VERIFY_CODE + code[b - 1:]


CODE_VERIFY = _verify_code()


def _mt_facts(F):
    """True when the facts carry anything of the multi-batch / multi-token case model (``meta.mt`` or an MT
    harness, ``phases`` / ``cases`` / ``q_per_req``): the widths are then read through call_widths. False for
    every task without it (its emission is unchanged)."""
    import mt_cases as MC
    meta = F.get("meta") if isinstance(F.get("meta"), dict) else {}
    return MC.is_mt(meta) or any(F.get(k) is not None for k in ("phases", "cases", "q_per_req"))


def _verify_decl(F):
    """(phases named anywhere in the facts, the Q values declared for target_verify, the Q values given for decode
    cases / without a phase): ``meta.mt.phases`` / ``meta.mt.verify.q_per_req``, the facts ``phases`` /
    ``q_per_req`` (contract_draft writes them only for a task declaring verify) and ``cases[{phase, q_per_req}]``."""
    import mt_cases as MC
    meta = F.get("meta") if isinstance(F.get("meta"), dict) else {}
    cases = [c for c in F.get("cases") or [] if isinstance(c, dict)]
    phases = ([MC.phase_of(p) for p in (F.get("phases") or [])] + list(MC.phases_of(meta))
              + [MC.phase_of(c.get("phase")) for c in cases])
    vq, dq = [], []
    mt = MC.mt_of(meta) or {}
    if MC.VERIFY in MC.phases_of(meta) and isinstance(mt.get("verify"), dict):
        vq.append(mt["verify"].get("q_per_req"))
    for c in cases:
        (vq if MC.phase_of(c.get("phase")) == MC.VERIFY else dq).append(c.get("q_per_req"))
    if F.get("q_per_req") is not None:
        (vq if MC.VERIFY in phases else dq).append(F.get("q_per_req"))
    return phases, [v for v in vq if v is not None], [v for v in dq if v is not None]


def verify_of(F, framework="vllm"):
    """Q (tokens per request) of the stage's target_verify calls, or None when it has none (decode only). Gap for
    what the reference does not model: a phase other than decode / target_verify (draft, extend, prefill), a verify
    phase without one static Q >= 1 (none, several, not an integer), q_per_req != 1 on a decode case, a tree verify
    (``meta.mt.verify.topk`` > 1) or a ragged / compact one, and a verify on a framework other than vLLM (this family
    follows the vLLM sparse MLA path; SGLang stages are drafted by the recipe attn_sparse_latent_sgl, whose emitter
    ``attn_stage_sgl`` reads Q through ``verify_of_sgl``)."""
    q = _verify_q(F)
    if q is not None and framework != "vllm":
        raise Gap(f"target_verify on {framework}: the vLLM sparse latent family does not model it; SGLang stages are "
                  f"drafted by recipe attn_sparse_latent_sgl (attn_stage_sgl)")
    return q


def _verify_q(F):
    """verify_of without the framework rule (shared by the vLLM and the SGLang family)."""
    import mt_cases as MC
    phases, vq, dq = _verify_decl(F)
    bad = sorted({p for p in phases if p not in (MC.DECODE, MC.VERIFY)})
    if bad or any(not _num(v) or int(v) != 1 for v in dq):
        raise Gap(f"phases {sorted(set(phases))} / decode q_per_req {dq}: only decode calls (one query row per "
                  f"request) and declared target_verify calls are modelled ({bad or 'decode q_per_req != 1'})")
    if MC.VERIFY not in phases:
        return None
    qs = sorted({int(v) if _num(v) and int(v) == v else -1 for v in vq})
    if len(qs) != 1 or qs[0] < 1:
        raise Gap(f"target_verify declared with q_per_req {vq}: one static Q >= 1 (tokens per request) is modelled")
    mt = MC.mt_of(F.get("meta") if isinstance(F.get("meta"), dict) else {}) or {}
    v = mt.get("verify") if isinstance(mt.get("verify"), dict) else {}
    if (int(v.get("topk", MC.VERIFY_TOPK) or 0) != MC.VERIFY_TOPK
            or str(v.get("ragged", "static")) not in MC.RAGGED_MODES):
        raise Gap(f"target_verify topk {v.get('topk')} / ragged {v.get('ragged')}: only a chain (topk 1) verify with a "
                  f"static Q is modelled (tree / compact verify: other masks and row layouts)")
    return qs[0]


def call_widths(F, framework="vllm", *, verify=None):
    """The rows per call (T) the stage is called with: the facts' ``widths`` and, for a multi-batch / verify task
    (``meta.mt``), the cases of its grid (``mt_cases.grid_widths``: the per-request context mixes add their own row
    counts, a verify case R x Q rows) and the facts' verify ``cases``. Gap for what the reference does not model
    (``verify_of``, or the family's own ``verify(F, framework)``), no width or a width < 1."""
    import mt_cases as MC
    q = (verify or verify_of)(F, framework)
    widths = [int(w) for w in F.get("widths") or []]
    meta = F.get("meta") if isinstance(F.get("meta"), dict) else {}
    if MC.is_mt(meta):
        widths += MC.grid_widths(meta, MC.DECODE)
    if q is not None:
        widths += _verify_widths(F)
    widths = sorted(set(widths))
    if not widths or widths[0] < 1:
        raise Gap(f"widths {widths}: no decode width of one or more rows")
    if q is not None:
        vw = _verify_widths(F)
        if not vw or any(w % q for w in vw):
            raise Gap(f"target_verify with Q {q}: verify call widths {vw} (R x Q rows each) in the facts / "
                      f"meta.mt grid")
    return widths


def _verify_widths(F):
    """The T = R x Q of the declared verify cases (meta.mt grid and the facts' verify cases)."""
    import mt_cases as MC
    meta = F.get("meta") if isinstance(F.get("meta"), dict) else {}
    out = list(MC.grid_widths(meta, MC.VERIFY)) if MC.is_mt(meta) else []
    out += [int(c["width"]) for c in F.get("cases") or [] if isinstance(c, dict) and _num(c.get("width"))
            and MC.phase_of(c.get("phase")) == MC.VERIFY]
    return sorted(set(out))


# ---------------------------------------------------------------------------
# the family
# ---------------------------------------------------------------------------

@family(("attn_sparse_latent", "attn"))
def attn_stage(ctx, sid):
    import torch
    import ref_stage_lib as L
    F = ctx.F
    if ctx.framework != "vllm":
        raise Gap(f"framework {ctx.framework}: this family follows the vLLM sparse MLA path; recipe "
                  f"attn_sparse_latent_sgl drafts SGLang")
    st = ctx.by_id[sid]
    gfx = str(F.get("gfx") or "")
    tp = int(st.get("tp") or 1) if str(st.get("tp") or 1).isdigit() else 0
    if tp < 1 or tp != int(F.get("tp") or 0):
        raise Gap(f"stage {sid}: tp {st.get('tp')} vs fact tp {F.get('tp')}")
    widths = [int(w) for w in F.get("widths") or []]
    rows = None                    # None: width 1 only (CODE, unchanged); else the call widths (CODE_ROWS)
    vq = None                      # Q > 1: the stage also takes target_verify calls (CODE_VERIFY)
    if widths != [1] or _mt_facts(F):
        rows = call_widths(F, ctx.framework)
        vq = verify_of(F, ctx.framework)
        vq = vq if vq is not None and vq > 1 else None
        if rows == [1] and vq is None:
            rows = None
    has_c, has_i = bool(F.get("has_compressor")), bool(F.get("has_indexer"))
    if has_i and not has_c:
        raise Gap("an indexer without a compressor")
    ins = [x["name"] for x in st.get("inputs") or []]
    outs = [o["name"] for o in st.get("outputs") or []]
    if len(ins) != 2 or len(outs) != 1:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not (positions, hidden) -> out")
    out_fmt = st["outputs"][0].get("dtype")
    act = str(F.get("model_dtype") or "")
    if out_fmt != "bf16" or act != "bf16":
        raise Gap(f"stage {sid}: output {out_fmt} / model dtype {act}: the stores below are bf16 stores")

    # ---- backend tables
    D = ctx.ref_params(sid, "sparse_mla_decode")
    G = ctx.ref_params(sid, "linear")
    ctx.need(D, "record", "swa_fmt", "swa_fp8_max", "record_amax_floor", "extra_fmt", "nan_keys_zero", "q_quant",
             "q_b_out_fmt", "p_fmt", "o_fmt", "tile", "heads_per_block", "max_splits", "split_wave_cost",
             "main_width", "extra_width", "o_a", what=f"stage {sid}:")
    ctx.need(G, "w_layout", "block", "act_group", "act_fmt", "act_scale_op", "act_q_op", "act_eps", "out_fmt",
             "out_round", what=f"stage {sid}:")
    g = {k: per_gfx(v, gfx, f"{D['_table']}.{k}") for k, v in D.items() if not k.startswith("_")}
    lin = {k: per_gfx(v, gfx, f"{G['_table']}.{k}") for k, v in G.items() if not k.startswith("_")}
    if lin["out_round"] != "rne" or lin["out_fmt"] != "bf16":
        raise Gap(f"{G['_table']}: out_fmt {lin['out_fmt']} / out_round {lin['out_round']}: a bf16 rne output only")
    rec = g["record"]
    for k in ("swa_fmt", "extra_fmt"):
        if g[k] not in FP8_FMTS:
            raise Gap(f"{D['_table']}: {k} {g[k]!r} is not an fp8 format")
    qq = g["q_quant"]

    # ---- facts and shapes
    hidden, hd, rope, nh = (F.get(k) for k in ("hidden", "hd", "rope_dim", "nh"))
    eps, scale = F.get("eps"), F.get("attn_scale")
    if not all(_num(v) for v in (hidden, hd, rope, nh, eps, scale)):
        raise Gap(f"facts hidden / hd / rope_dim / nh / eps / attn_scale not all recorded: "
                  f"{[hidden, hd, rope, nh, eps, scale]}")
    hidden, hd, rope, nh = int(hidden), int(hd), int(rope), int(nh)
    if rec["nope"] + rec["rope"] != hd or rec["rope"] != rope:
        raise Gap(f"{D['_table']}: record {rec} vs head_dim {hd} / rope_dim {rope}")
    if abs(float(scale) - hd ** -0.5) > 1e-12 * hd ** -0.5:
        raise Gap(f"attn_scale {scale} is not head_dim**-0.5 (fact numerics of {D['_table']})")
    names = {k: ctx.weight(sid, k) for k in ("q_norm", "kv_norm", "sink")}
    names["rotary"] = _buffer(ctx, sid, "rotary")
    blk = [int(b) for b in lin["block"]]
    mats = {}
    for k, pre, out in (("qkv", True, lin["out_fmt"]), ("q_b", False, g["q_b_out_fmt"]),
                        ("o_a", False, None), ("o_b", True, lin["out_fmt"])):
        wn = ctx.weight(sid, k)
        mats[k] = {"w": wn, "s": _block_scale(ctx, sid, wn, blk), "pre": pre, "out": out}
    q_lora = _shape(ctx, names["q_norm"])[0]
    # the grouped output projection: o_a is [groups * rank_o, nh * hd / groups] per rank, o_b [hidden, groups * rank_o]
    oa = _shape(ctx, mats["o_a"]["w"])[:2]
    groups = (nh * hd) // oa[1] if oa[1] and (nh * hd) % oa[1] == 0 else 0
    bad = []
    if not groups or oa[0] % groups:
        bad.append(f"{mats['o_a']['w']} {oa}: not [groups * rank, {nh} * {hd} / groups]")
    if _shape(ctx, mats["qkv"]["w"])[:2] != [q_lora + hd, hidden]:
        bad.append(f"{mats['qkv']['w']} {_shape(ctx, mats['qkv']['w'])} != [{q_lora + hd}, {hidden}]")
    if _shape(ctx, names["kv_norm"])[0] != hd:
        bad.append(f"{names['kv_norm']} is not [{hd}]")
    if _shape(ctx, mats["q_b"]["w"])[:2] != [nh * hd, q_lora]:
        bad.append(f"{mats['q_b']['w']} {_shape(ctx, mats['q_b']['w'])} != [{nh * hd}, {q_lora}]")
    if _shape(ctx, mats["o_b"]["w"])[:2] != [hidden, oa[0]]:
        bad.append(f"{mats['o_b']['w']} {_shape(ctx, mats['o_b']['w'])} != [{hidden}, {oa[0]}]")
    if _shape(ctx, names["sink"])[0] < nh:
        bad.append(f"{names['sink']} has fewer than {nh} heads")
    if q_lora % int(qq["group"]) or hidden % int(lin["act_group"]) or oa[0] % int(lin["act_group"]):
        bad.append("an fp8 group quant over a width that is not a multiple of its group")
    if bad:
        raise Gap(f"stage {sid}: weights disagree with the facts: {bad}")

    # ---- caches (the first captured step's records)
    kvc = [c for c in F.get("kv_caches") or [] if isinstance(c, dict)]
    row_bytes = int(rec["row_bytes"])
    swa = [c for c in kvc if c.get("window") and int(c.get("tokens_per_entry") or 0) == 1
           and (c.get("page_shape") or [0])[-1] == row_bytes and c.get("dtype") == "uint8"]
    if len(swa) != 1:
        raise Gap(f"no unique window cache of {row_bytes}-byte records among {[c.get('path') for c in kvc]}")
    window = int(swa[0]["window"])
    if _num(F.get("sliding_window")) and int(F["sliding_window"]) != window:
        raise Gap(f"window cache window {window} vs fact sliding_window {F['sliding_window']}")
    ar_round = ((st.get("allreduce") or {}).get("round") or F.get("ar_round")) if tp > 1 else "rne"
    if ar_round not in ("rne", "trunc"):
        raise Gap(f"stage {sid}: all-reduce round {ar_round!r} not recorded")
    C = {"eps": float(eps), "scale": float(scale), "hd": hd, "rope": rope, "nh": nh, "q_lora": q_lora,
         "groups": groups, "o_b_k": oa[0], "act": act, "out_fmt": out_fmt, "ar_round": ar_round, "names": names, "mats": mats,
         "rec": {k: int(rec[k]) for k in ("nope", "rope", "quant_block")},
         "win": {"path": swa[0]["path"], "len": window, "fmt": g["swa_fmt"], "fp8_max": float(g["swa_fp8_max"]),
                 "floor": float(g["record_amax_floor"])},
         "lin": {"layout": [int(v) for v in lin["w_layout"]], "block": blk, "act_group": int(lin["act_group"]),
                 "act_fmt": lin["act_fmt"], "scale_op": lin["act_scale_op"], "q_op": lin["act_q_op"],
                 "act_eps": float(lin["act_eps"]), "out_fmt": lin["out_fmt"]},
         "qq": qq, "o_a": g["o_a"], "ext": None, "sel": None, "topk": 0}
    notes, extra_w, tables = [], 0, [D["_table"], G["_table"]]
    if has_c:
        ratio = F.get("compress_ratio")
        if not _num(ratio) or int(ratio) < 2:
            raise Gap(f"fact compress_ratio {ratio} for a compressor layer")
        ratio = int(ratio)
        P = ctx.ref_params(sid, "compress")
        ctx.need(P, "tensors", "proj_fmt", "overlap_ratios", "rope_at", "record_fmt", "record_fp8_max", "amax_floor",
                 "index_key", what=f"stage {sid}:")
        tables.append(P["_table"])
        pc = {k: per_gfx(v, gfx, f"{P['_table']}.{k}") for k, v in P.items() if not k.startswith("_")}
        if pc["rope_at"] != "group_start" or pc["record_fmt"] not in FP8_FMTS:
            raise Gap(f"{P['_table']}: rope_at {pc['rope_at']} / record_fmt {pc['record_fmt']}")
        if pc["record_fmt"] != g["extra_fmt"]:
            notes.append(f"compressed records written {pc['record_fmt']}, read {g['extra_fmt']}")
        cmp_ = [c for c in kvc if int(c.get("tokens_per_entry") or 0) == ratio
                and (c.get("page_shape") or [0])[-1] == row_bytes]
        if len(cmp_) != 1:
            raise Gap(f"no unique compressed cache ({ratio} tokens per {row_bytes}-byte entry) among "
                      f"{[c.get('path') for c in kvc]}")
        E = {"ratio": ratio, "path": cmp_[0]["path"], "read_fmt": g["extra_fmt"]}
        mods = {"main": _module(ctx, sid, "compressor")}
        if has_i:
            I = ctx.ref_params(sid, "index_topk")
            ctx.need(I, "tensors", "weights_fmt", "q_fmt", "q_fp8_max", "q_amax_floor", "key_read_fmt", "key_scale",
                     "relu_nan", "tie_rel", "short_context", "walk_order", what=f"stage {sid}:")
            tables.append(I["_table"])
            pi = {k: per_gfx(v, gfx, f"{I['_table']}.{k}") for k, v in I.items() if not k.startswith("_")}
            if pi["short_context"] != "every_entry" or pi["walk_order"] != "ascending" or pi["key_scale"] not in SCALE_BYTES:
                raise Gap(f"{I['_table']}: short_context {pi['short_context']} / walk_order {pi['walk_order']} / "
                          f"key_scale {pi['key_scale']} not modelled")
            imod = _module(ctx, sid, "indexer")
            mods["index"] = f"{imod}.{pi['tensors']['compressor']}"
        for part, m in mods.items():
            t = pc["tensors"]
            K = {"proj": f"{m}.{t['proj']}", "ape": f"{m}.{t['ape']}", "norm": f"{m}.{t['norm']}",
                 "state": f"{m}.{t['state']}", "ratio": ratio, "overlap": ratio in [int(x) for x in pc["overlap_ratios"]],
                 "proj_fmt": pc["proj_fmt"], "amax_floor": float(pc["amax_floor"])}
            K["coff"] = 2 if K["overlap"] else 1
            d = _shape(ctx, K["norm"])[0]
            K["d"] = d
            stc = [c for c in kvc if c.get("path") == K["state"]]
            prob = []
            if _shape(ctx, K["proj"])[:2] != [2 * K["coff"] * d, hidden]:
                prob.append(f"{K['proj']} {_shape(ctx, K['proj'])} != [{2 * K['coff'] * d}, {hidden}]")
            if _shape(ctx, K["ape"])[:2] != [ratio, K["coff"] * d]:
                prob.append(f"{K['ape']} {_shape(ctx, K['ape'])} != [{ratio}, {K['coff'] * d}]")
            if len(stc) != 1 or (stc[0].get("page_shape") or [0])[-1] != 2 * K["coff"] * d or stc[0].get("dtype") != "float32":
                prob.append(f"state cache {K['state']}: {stc}")
            elif int(stc[0].get("window") or 0) < ratio * K["coff"]:
                prob.append(f"state cache {K['state']} window {stc[0].get('window')} < the pooled span {ratio * K['coff']}")
            if prob:
                raise Gap(f"compressor {m}: {prob}")
            if part == "main":
                if d != hd:
                    raise Gap(f"compressor {m}: head {d} != {hd}")
                K.update(record_fmt=pc["record_fmt"], record_fp8_max=float(pc["record_fp8_max"]))
            else:
                K["key"] = pc["index_key"]
                if K["key"].get("fmt") not in FP8_FMTS or K["key"].get("scale") != pi["key_scale"]:
                    raise Gap(f"{P['_table']}: index_key {K['key']} (reader scale {pi['key_scale']})")
            E[part] = K
        C["ext"] = E
        if has_i:
            topk = F.get("index_topk")
            if not _num(topk):
                raise Gap(f"fact index_topk {topk}")
            topk = int(topk)
            t = pi["tensors"]
            wts = f"{imod}.{t['weights']}"
            ih, idim = _shape(ctx, wts)[0], E["index"]["d"]
            Sel = {"weights": wts, "key_cache": f"{imod}.{t['key_cache']}", "heads": ih, "dim": idim,
                   "q_fmt": pi["q_fmt"], "q_fp8_max": float(pi["q_fp8_max"]), "q_amax_floor": float(pi["q_amax_floor"]),
                   "weights_fmt": pi["weights_fmt"], "weight_fold_fmt": "fp32",
                   "key_read_fmt": pi["key_read_fmt"], "key_scale": pi["key_scale"], "relu_nan": pi["relu_nan"],
                   "tie_rel": float(pi["tie_rel"]),
                   "softmax_scale": float(torch.tensor(idim ** -0.5, dtype=torch.float32)),
                   "head_scale": float(torch.tensor(ih ** -0.5, dtype=torch.float32))}
            mats["index_q_b"] = {"w": f"{imod}.{t['q_b']}", "s": f"{imod}.{t['q_b_scale']}", "pre": False,
                                 "out": g["q_b_out_fmt"]}
            prob = []
            if _shape(ctx, mats["index_q_b"]["w"])[:2] != [ih * idim, q_lora]:
                prob.append(f"{mats['index_q_b']['w']} {_shape(ctx, mats['index_q_b']['w'])} != [{ih} * {idim}, {q_lora}]")
            if _shape(ctx, wts)[:2] != [ih, hidden]:
                prob.append(f"{wts} {_shape(ctx, wts)} != [{ih}, {hidden}]")
            kc = [c for c in kvc if c.get("path") == Sel["key_cache"]]
            key_row = idim + SCALE_BYTES[pi["key_scale"]]
            if len(kc) != 1 or (kc[0].get("page_shape") or [0])[-1] != key_row or int(kc[0].get("tokens_per_entry") or 0) != ratio:
                prob.append(f"index key cache {Sel['key_cache']} (rows of {key_row} bytes, {ratio} tokens each): {kc}")
            if Sel["q_fmt"] not in FP8_FMTS or Sel["key_read_fmt"] not in FP8_FMTS or Sel["relu_nan"] not in L.RELU_NAN:
                prob.append(f"q_fmt {Sel['q_fmt']} / key_read_fmt {Sel['key_read_fmt']} / relu_nan {Sel['relu_nan']}")
            isets = (F.get("meta") or {}).get("index_sets") or {}
            sets = [n for n, s in sorted(isets.items()) if isinstance(s, dict)
                    and any(str(x) == imod or str(x).startswith(imod + ".") for x in s.get("writers") or [])
                    and int(s.get("width") or 0) == topk]
            if len(sets) != 1:
                prob.append(f"no unique index set of width {topk} written by {imod} (meta.index_sets {sorted(isets)})")
            if prob:
                raise Gap(f"indexer {imod}: {prob}")
            Sel["set"] = sets[0]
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
        if ew.get("align"):
            extra_w = _cdiv(extra_w, ew["align"]) * int(ew["align"])

    # ---- split count (the backend heuristic on the index buffer widths and the device's CU count)
    if g["main_width"] != "window":
        raise Gap(f"{D['_table']}: main_width {g['main_width']!r} not modelled")
    cu, cu_src = _cu_count(F)
    hb = _cdiv(nh, g["heads_per_block"])
    if rows is None:
        splits = decode_num_splits(1, hb, window, extra_w, cu=cu, block_k=int(g["tile"]),
                                   max_splits=int(g["max_splits"]), wave_cost=float(g["split_wave_cost"]))
    else:   # vLLM's num_queries is q.shape[0]: the call's query rows (one per sequence in a decode call)
        splits = {w: decode_num_splits(w, hb, window, extra_w, cu=cu, block_k=int(g["tile"]),
                                       max_splits=int(g["max_splits"]), wave_cost=float(g["split_wave_cost"]))
                  for w in rows}
    C["dec"] = {"p_fmt": g["p_fmt"], "o_fmt": g["o_fmt"], "tile": int(g["tile"]), "splits": splits,
                "nan_keys_zero": bool(g["nan_keys_zero"])}
    if vq is not None:      # verify rows run the same decode kernel: num_queries = q.shape[0] = T = R x Q
        C["dec"]["q"] = vq

    # ---- the captured call (native replay)
    ch = _check_of(ctx, sid)
    bname = F["_captured_boundary"](ch.get("boundary") or ch["name"])
    k = int(ch.get("call") or 0)
    c = ctx.call(bname, k)
    args = list(c.get("args") or [])
    nat = []
    for j, a in enumerate(args):
        if j < len(ins):
            nat.append(ins[j])
        elif isinstance(a, dict) and "shape" in a:
            raise Gap(f"boundary {bname!r} arg {j}: a tensor the stage does not take")
        else:
            nat.append(repr(a))
    if c.get("kwargs"):
        raise Gap(f"boundary {bname!r} call {k}: keyword args {sorted(c['kwargs'])}")
    if len(args) < len(ins):
        raise Gap(f"boundary {bname!r} call {k}: {len(args)} args for inputs {ins}")

    numerics = derive_numerics(C, hidden=hidden, tp=tp, n_keys=window + extra_w, out_fmt=out_fmt)
    variant = ("window + compressed entries selected by the indexer" if C["sel"] else
               "window + every compressed entry" if C["ext"] else "window only")
    doc = "\n".join([
        f"{st.get('native_op') or sid}.",
        "",
        f"    Variant: {variant}. X = {{rank: {{{', '.join(ins)}}}}} of every rank; returns (all-reduced {outs[0]},).",
        f"    Per rank: _{sid}_rank_out (projection, window rows + the step's own row, "
        + ("compressed entries (the step's own entry at a group end), " if C["ext"] else "")
        + ("indexer top-k (L.topk_ties, tie_rel " + repr(C["sel"]["tie_rel"]) + ", the captured rows only for "
           "ties; adoptions in REPORT), " if C["sel"] else "")
        + (f"split-K decode with {splits} splits, " if rows is None else
           f"split-K decode with the split count of the call's row count T {splits}, ")
        + f"inverse rope, o_a, o_b), then L.allreduce rounded {ar_round}.",
    ] + ([] if rows is None else [
        f"    Rows: a call of T rows (T in {rows}) is T sequences of one decode row each: row t = sequence t "
        f"(positions[t], {ins[1]}[t], the captured kv_window[t] of every cache, native index row t, ties per (step, "
        f"rank, row)), the one-row chain per row, the partials stacked [T, hidden]; ValueError for another T, a "
        f"cache without one window per row, a query_start_loc that is not one row per sequence or a window seq_len "
        f"that is not positions[t] + 1.",
    ]) + ([] if vq is None else [
        f"    Verify: a call whose window cache holds T / {vq} request windows is a target_verify call of R = T / {vq} "
        f"requests x Q = {vq} tokens (chain): row i = request i // Q, token i % Q at position P_r + i % Q; its window = "
        f"the captured rows before P_r plus the rows tokens 0 .. i % Q of its block write (recomputed, never read "
        f"back), the compressor groups and index keys closed inside the block recomputed per token in order, the "
        f"indexer per token row (native index row i), the split count of a T-row call (the decode kernel runs the "
        f"verify rows: num_queries = T); ValueError for a capture that is not R windows (seq_len P_r + Q), Q rows "
        f"per request or consecutive positions.",
    ]) + [
        f"    Tables: {', '.join(tables)}.",
        (f"    Splits: decode_num_splits(1 query, {hb} head block(s), main {window}, extra {extra_w}; {cu} CUs from "
         f"{cu_src})." if rows is None else
         f"    Splits: decode_num_splits(T queries = the call's rows (vLLM num_queries = q.shape[0]), {hb} head "
         f"block(s), main {window}, extra {extra_w}; {cu} CUs from {cu_src}): {splits}."),
        f"    Tol {numerics['tol']:.4g} is a derived UPPER bound (stages.json derivation): it is several times the "
        f"effect of the decode's modelling choices (sink, split count, P format), so a PASS of this stage alone does "
        f"not tell those apart; compare the per-step errors (a correct model sits well below the tol on most steps).",
    ] + ([] if rows is None else [
        f"    Tol: the per-row chain and its error terms are the one-row ones (rows are independent sequences): the "
        f"derivation is unchanged."]) + ([] if vq is None else [
        f"    Tol (verify): a token row recomputes up to Q window keys and the entries / index keys closed in its "
        f"block; each key's error enters with its softmax weight and the weights of all keys sum to <= 1, so the "
        f"recomputed keys of one kind add at most the one-key term already counted: the derivation is unchanged."]) + (
        [f"    UNVALIDATED BRANCH: the group-end compression ((pos + 1) % {C['ext']['ratio']} == 0) is written from "
          f"the table facts but no captured step reaches a group end of this ratio (R3); no capture validates it."]
         if C["ext"] and not C["sel"] else [])
      + [f"    Note: {x}." for x in notes] + ["    "])
    code = ((CODE if rows is None else CODE_ROWS if vq is None else CODE_VERIFY).replace("@P@", f"_{sid}_").replace("@SID@", sid)
            .replace("@POS@", ins[0]).replace("@HID@", ins[1])
            .replace("@DOC@", doc))
    defs = f"_{sid}_C = {C!r}\n" + code
    ref = f"{sid}(S, i, X)"
    native = "\n".join([
        f"def _native_{sid}(layer, {', '.join(ins)}, kv=None):",
        f'    """Replay of the captured {bname} call {k} on the stage inputs (the layer\'s own caches and '
        f'metadata: the harness forward context); kv is not read."""',
        f"    return _attr(layer, {bname!r})({', '.join(nat)})", ""])
    report = {"native": f"replay of {bname} call {k}", "variant": variant, "splits": splits,
              "cu_count": cu, "cu_count_source": cu_src, "tables": tables,
              "tol_discrimination": "upper bound; does not separate sink / split count / P format "
                                    "choices on its own (per-step errors do)"}
    if rows is not None:    # JSON-safe: the split count per call width (str keys), and the widths
        report.update(splits={str(w): n for w, n in splits.items()}, widths=rows)
    if vq is not None:
        report.update(q_per_req=vq, verify_widths=_verify_widths(F))
    return StageCode(defs, ref, numerics, native=native, report=report)


# ---------------------------------------------------------------------------
# numerics
# ---------------------------------------------------------------------------

class _Err:
    """The native-vs-reference difference of one intermediate, as two parts: a SPARSE part (a fraction ``f`` of
    the elements off by one grid step ``s`` of an earlier store: crossings) and a DENSE part ``d`` (relative
    RMS on every element: accumulation order / precision, approximate fp32 functions, the spread of earlier
    crossings through a sum). ``why`` is the derivation. ``carried_rounding``: add the two sides' own roundings
    at a store that carries a dense error (see ``store``); off for the stage tol, which states their size."""

    def __init__(self, f=0.0, s=0.0, d=0.0, why=None, carried_rounding=False):
        self.f, self.s, self.d, self.why = f, s, d, list(why or [])
        self.cr = carried_rounding

    def _new(self, f, s, d, why):
        return _Err(f, s, d, why, self.cr)

    @property
    def rms(self):
        return math.sqrt(self.f) * self.s + self.d

    def add(self, b):
        """Fresh dense terms (a ref_stage_lib Bound) on every element."""
        return self._new(self.f, self.s, self.d + b.value, self.why + b.why)

    def sum(self, b, what):
        """A sum over many elements (GEMM / dot) spreads the sparse crossings to every output: relative RMS
        sqrt(f) * s (L.requant_flip_bound's 'next sum'), plus the sum's own accumulation term ``b``."""
        v = math.sqrt(self.f) * self.s
        return self._new(0.0, 0.0, self.d + v + b.value,
                    self.why + [f"{what}: the sparse crossings ({self.f:.3g} of the elements off by {self.s:.3g}) "
                                f"reach every output: sqrt(f)*s = {v:.3g}"] + b.why)

    def store(self, fmt, what):
        """A rounding to ``fmt`` both sides perform (L.requant_flip_bound): an element whose two values differ by
        delta crosses a grid boundary with probability <= min(1, delta / u) (the derivation of
        requant_flip_bound, per element) and then differs by one step <= 2u; elements already one step of the
        same or a finer grid apart cross with probability min(1, s / u). Once the dense part reaches u, every
        element may cross: the dense error is carried. The two sides then also round independently, each adding
        a rounding error of RMS u / sqrt(3) (uniform residue): with ``carried_rounding`` the store gives
        d' = sqrt(d^2 + 2 u^2 / 3); without it d' = d (the stage tol; derive_numerics states the difference).
        This model is per element: a block-scaled store (one scale per group / block: fp8 group quants, UE8M0
        blocks) whose scale flips when the group maximum crosses rescales the whole block, which is not
        modelled."""
        import ref_stage_lib as L
        u = L.unit_roundoff(fmt)
        if self.d >= u:
            if self.cr:
                d2 = math.sqrt(self.d ** 2 + 2.0 * u * u / 3.0)
                return self._new(self.f, self.s, d2, self.why + [
                    f"{what}: the dense error {self.d:.3g} >= u_{fmt} = {u:.3g}: carried, plus both sides' own "
                    f"rounding in quadrature: sqrt(d^2 + 2 u^2 / 3) = {d2:.3g}"])
            return self._new(self.f, self.s, self.d, self.why + [
                f"{what}: the dense error {self.d:.3g} >= u_{fmt} = {u:.3g}: carried (the two sides' own roundings "
                f"here, RMS sqrt(2/3) u = {math.sqrt(2.0 / 3.0) * u:.3g}, not added: see the closing note)"])
        p_old = self.f * min(1.0, self.s / u) if self.f else 0.0
        b = L.requant_flip_bound(L.Bound(self.d, []), fmt, what=what) if self.d > 0 else L.Bound(0.0, [])
        p_new = min(1.0, self.d / u)
        p = min(1.0, p_old + p_new)
        s = max(2 * u, self.s if p_old else 0.0)
        return self._new(p, s, 0.0, self.why + b.why + [
            f"{what}: crossing fraction p = {p_old:.3g} (earlier crossings, off by {self.s:.3g}) + {p_new:.3g} "
            f"(dense {self.d:.3g} / u) = {p:.3g}, each off by one step <= {s:.3g}"])


def derive_numerics(C, *, hidden, tp, n_keys, out_fmt, carried_rounding=False):
    """The stage's tol: the re-roundings INSIDE the stage (stores and quants both sides perform), each a
    crossing of the difference the native carries there (ref_stage_lib.requant_flip_bound's model per
    element, tracked as sparse crossings and a dense part, _Err), the sums that spread them (L.dot), the
    rows the reference recomputes from captured inputs (the current window row; at a group end the
    compressed entry), each entering the output as one key of softmax weight <= 1 (added unscaled: an upper
    bound). The indexer selection is discrete, not a rounding (the reference adopts the kernel's choice only
    at exact ties): no term. The RMS result is turned into a max over the compared elements (L.max_over),
    plus the final store's one-ulp crossing, x2 safety (Bound.as_tol). Assumptions stated in the derivation
    text: the softmax P store equates the relative q.k error with the absolute logit error (|logit| =
    scale * |q . k| about 1); block-scale flips of block-scaled stores are not modelled; the two sides' own
    roundings at stores that carry a dense error are not added (``carried_rounding=True`` adds them; the
    derivation states by how much that would raise the tol, which stays inside the x2 safety factor)."""
    import ref_stage_lib as L
    u32 = L.unit_roundoff("fp32")
    act, lin, mats = C["act"], C["lin"], C["mats"]

    def ops(n, what):
        return L.Bound(n * u32, [f"{what}: {n} fp32 roundings / approximate ops = {n * u32:.3g}"])

    note = L.Bound(0.0, ["model assumptions: (a) the P store treats the relative q.k error as the absolute "
                         "logit error, i.e. |logit| = scale * |q . k| about 1; (b) per-element crossings only: a "
                         "block-scaled store whose block scale flips (fp8 group quants, UE8M0 blocks) is not "
                         "modelled"])
    qkv = _Err(carried_rounding=carried_rounding).add(note).add(L.dot(hidden, "fp32", what="fused q-lora | kv GEMM accumulate (its activation quant "
                                                          "reads the stage input and is repeated exactly: no term)"))
    qkv = qkv.store(mats["qkv"]["out"], "qr | kv stored")
    q = qkv.add(L.dot(C["q_lora"], "fp32", what="q RMSNorm sum of squares")).add(
        ops(3, "rsqrt, weight multiply, quant-scale reciprocal"))
    q = q.store(C["qq"]["fmt"], "qr fp8 group quant from the fp32 normed value")
    q = q.sum(L.dot(C["q_lora"], "fp32", what="wq_b accumulate"), "wq_b")
    q = q.store(mats["q_b"]["out"], "wq_b output stored")
    q = q.add(L.dot(C["hd"], "fp32", what="per-head RMSNorm sum of squares")).add(ops(3, "rsqrt, rope fma"))
    q = q.store(act, "normed / roped q stored")
    owns = []
    k = qkv.add(L.dot(C["hd"], "fp32", what="kv RMSNorm sum of squares")).add(ops(2, "rsqrt, weight multiply"))
    k = k.store(act, "kv RMSNorm output stored").add(ops(2, "rope fma")).store(act, "roped kv stored")
    k = k.store(C["win"]["fmt"], "current window record fp8 quant (repeated by the reference)")
    owns.append(k.sum(L.Bound(0.0, []), "own window row in the q.k and P.V sums"))
    if C["ext"]:
        K = C["ext"]["main"]
        span = K["ratio"] * K["coff"]
        e = _Err(carried_rounding=carried_rounding).add(L.dot(hidden, "fp32", what="compressor projection accumulate"))
        e = e.store(K["proj_fmt"], "compressor state row stored fp32")
        e = e.sum(L.dot(span, "fp32", what=f"softmax pooling over {span} rows"), "pooling").add(
            ops(3, "softmax exp, divide, ape add"))
        e = e.add(L.dot(K["d"], "fp32", what="entry RMSNorm sum of squares")).add(ops(4, "rsqrt, weight, rope fma"))
        e = e.store(act, "entry nope stored before its quant").store(K["record_fmt"], "compressed record fp8 quant")
        owns.append(e.sum(L.Bound(0.0, []), "own compressed entry (group end) in the q.k and P.V sums"))
    lg = q.sum(L.dot(C["hd"], "fp32", what="q . k accumulate"), "q . k").add(ops(2, "scale multiply, exp"))
    pb = lg.store(C["dec"]["p_fmt"], "softmax numerator P stored before the P.V dot (logit error = relative P "
                                     "error, assumption (a))")
    o = pb.sum(L.dot(n_keys, "fp32", what=f"P.V accumulate over <= {n_keys} keys"), "P.V").add(
        ops(3, "split combine, 1 / l, inverse rope"))
    for b in owns:
        o = o.add(L.Bound(b.rms, b.why + [f"one recomputed key of softmax weight <= 1: its {b.rms:.3g} added to the "
                                          f"output unscaled (upper bound)"]))
    o = o.store(C["dec"]["o_fmt"], "attention output stored")
    z = o.sum(L.dot(C["nh"] * C["hd"] // C["groups"], "fp32", what="o_a grouped einsum accumulate (dequantised "
                                                                    "weight, the same rounding both sides)"), "o_a")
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
        alt = derive_numerics(C, hidden=hidden, tp=tp, n_keys=n_keys, out_fmt=out_fmt, carried_rounding=True)["tol"]
        out["derivation"] = list(out["derivation"]) + [
            f"not added: the two sides' independent roundings at the stores that carry a dense error (RMS "
            f"sqrt(2/3) u each, in quadrature); with them the tol would be {alt:.4g} ({alt / out['tol'] - 1:.0%} "
            f"higher), inside the x2 safety factor applied above"]
    return out


# The SGLang family (recipe attn_sparse_latent_sgl) is a labelled example (MKSLIM3 WP-T2):
# examples/sglang/ref_family_sglang_5d9c956f8e.py, registered by contract_ref_emit._load_families.
