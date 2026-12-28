"""Template parameters of ``sparse_indexer``, derived from a stage's ``op_spec.json``.

``derive(op_spec, op_params, gfx=...)`` returns ``{"ok", "params", "reasons", "estimate"}``:

- shapes and port names come from ``op_spec``: the index query ``q [rows, heads, dim]``, with
  ``score = relu_weighted_sum`` the fp32 head weights ``[rows, heads]``, with ``kv_write = fold`` the
  current token's pre-quantisation index key ``k_new [rows, dim]``; the int32 index output ``[rows, k]``
  (one selection per row) or ``[rows, heads, k]`` (``block_max``: one selection per head) and an optional
  fp32 scores output of the same shape (it exists iff op_spec lists it). Port kinds (hand-off or layer
  input / output) come from ``op_spec.skeleton``;
- the backend facts come from ``op_params``: what a candidate is (``granularity`` token / block of
  ``block_size``), the score (``relu_weighted_sum``: ``sum_h w_h relu(kscale_p q_h . k_p)``;
  ``block_max``: ``max_{p in b} q_h . k_p`` per head), ``topk``, the forced first / local candidates, the
  q / k element formats, the per-token k scale, the cache layout (``k_layout`` + ``cache_block``,
  ``bt_stride``, ``k_strides``), ``max_len`` (sizes the score workspace) and the current token's cache
  write (``kv_write`` and, folded, ``k_quant`` / ``fp8_max``). Every one of them changes which places are
  selected, so a missing one is a rejection, not a guess.

``ok`` false means the stage is outside the template (``reasons`` says why) and the author writes the
stage from scratch; nothing here falls back to an approximation.
"""

from __future__ import annotations

import ast
import os
import re

WAVE = 64
TILE_COLS = 16
LDS_LIMIT = 65536
CT_TARGET = 256                 # positions per score task aimed at (stage_sparse_indexer.CT_TARGET)
# cvt_pk_fp8_f32 / the fp8 MFMA are the arch's fp8: FNUZ on gfx942, OCP e4m3 on gfx950.
ARCH_FP8 = {"gfx942": "fp8_e4m3fnuz", "gfx950": "fp8_e4m3"}
GRANULARITIES = ("token", "block")
SCORES = ("relu_weighted_sum", "block_max")
K_SCALES = ("", "fp32_per_token")
# shuffle16: per cache page of cache_block tokens, fp8 values [cb/16][D/16][16 tok][16 B], then cb fp32 scales;
# flat: [cb][D] fp8 values, then cb fp32 scales; rows: [pages][cb][D] elements (k_strides page / pos), no scale.
K_LAYOUTS = ("shuffle16", "flat", "rows")
PACKED = ("shuffle16", "flat")
KV_WRITES = ("none", "fold")
K_QUANTS = ("ue8m0", "cast")
SCORE_FMTS = ("",)
# Candidates per selection at most: the select keeps a candidate index in an i32.
MAX_CANDIDATES = 1 << 30

REQUIRED = ("granularity", "block_size", "score", "topk", "force_first", "force_local", "q_fmt", "k_fmt",
            "k_scale", "k_layout", "cache_block", "bt_stride", "k_strides", "max_len", "kv_write")
# Keys a switch makes required: {switch: {value: [keys required when op_params[switch] == value]}}
# (backend_table.validate checks a table covers them for every value its rule can produce).
CONDITIONAL_REQUIRED = {"kv_write": {"fold": ["k_quant", "fp8_max"]}}
# ``score_fmt``: the logits' format ("" fp32; every backend read keeps fp32 logits).
OPTIONAL = ("score_fmt",)
# Render values that mean "off" (task book 7.2 regress_params).
OFF_VALUES = {"SCORE_FMT": [""]}

# Template argument -> parameter holding the stage's port name; ``fill`` renames the arguments.
PORT_ARGS = {"port_q": "Q_PORT", "port_w": "W_PORT", "port_k_new": "KN_PORT", "port_idx": "IDX_PORT",
             "port_scores": "SC_PORT"}
# Accepted input port names, in preference order (else the positional rule in _ports).
NAMES = {"q": ("q", "index_q", "q_idx", "q_index", "index_q_fp8", "q_fp8"),
         "w": ("weights", "index_weights", "head_weights", "w", "index_w"),
         "k_new": ("k_new", "index_k", "k_idx", "k_index", "k")}
# The stage's scratch buffers (docs/skeleton.md 3.1a): per-candidate fp32 scores and the score tasks' flags.
SCRATCH_KEYS = "idx_keys"
SCRATCH_FLAGS = "idx_flags"
SCRATCH_LKEYS = "idx_lkeys"
SCRATCH_LIDX = "idx_lidx"
FSPAN = 8192                    # candidates per filter group of a long row (stage_sparse_indexer.FSPAN)

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)
# io blocks fill drops when the stage has no such port (the gate wants every io call to name a real port)
W_IO_RE = re.compile(r"^[ \t]*# --- weights io ---.*?^[ \t]*# --- end of weights io ---\n", re.S | re.M)
KN_IO_RE = re.compile(r"^[ \t]*# --- k_new io ---.*?^[ \t]*# --- end of k_new io ---\n", re.S | re.M)
SC_IO_RE = re.compile(r"^[ \t]*# --- scores io ---.*?^[ \t]*# --- end of scores io ---\n", re.S | re.M)


def _dims(shape):
    """``"[w, 32, 128]"`` -> ``["w", 32, 128]``; unparseable entries stay strings."""
    out = []
    for p in str(shape).strip("[] ").split(","):
        p = p.strip()
        out.append(int(p) if re.fullmatch(r"\d+", p) else p)
    return out


def _named(xs, names):
    for n in names:
        for x in xs or []:
            if x.get("name") == n:
                return x
    return None


def _kind(op_spec, part, port):
    """``handoff`` / ``layer_input`` / ``layer_output`` of ``port``: the skeleton's word, else the op_spec
    port's own ``kind``, else hand-off (the stricter contract)."""
    sk = ((op_spec.get("skeleton") or {}).get(part) or {}).get(port["name"]) or {}
    return sk.get("kind") or port.get("kind") or "handoff"


def _int_dict(v, keys, positive=True):
    return isinstance(v, dict) and sorted(v) == sorted(keys) and all(
        isinstance(v[k], int) and not isinstance(v[k], bool) and (v[k] > 0 if positive else v[k] >= 0)
        for k in keys)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _reserved():
    """Identifiers of the template's code a port name must not shadow."""
    tree = ast.parse(template_source())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.keyword) and n.arg:
            out.add(n.arg)
        elif isinstance(n, ast.alias):
            out.add((n.asname or n.name).split(".")[0])
    return out - set(PORT_ARGS) - set(PORT_ARGS.values())


def esize(fmt):
    """Bytes of one q / k element."""
    return 2 if fmt == "bf16" else 1


def geometry(params, width=None):
    """The stage's derived layout (stage_sparse_indexer computes the same from its parameter block):
    the work segment ``seg`` (one block, at least 16 tokens), the chunk of ``ct`` tokens a score task
    scores, the score tasks per row ``nch``, the candidates per score row ``maxc`` (a whole number of
    chunks), the selections per row ``h_sel``, the filter groups per row ``nfg`` (``filter``: a long row is
    selected in two levels), the task count and the LDS / scratch sizes."""
    w = int(width if width is not None else params["WIDTH"])
    nw = max(1, int(params["THREADS"]) // WAVE)
    b = int(params["BLOCK_SIZE"]) if params["GRANULARITY"] == "block" else 1
    seg = max(16, b)
    ct = seg * nw * max(1, CT_TARGET // (seg * nw))
    nch = -(-int(params["MAX_LEN"]) // ct)
    maxc = nch * ct // b
    h_sel = int(params["N_HEADS"]) if params["SCORE"] == "block_max" else 1
    n_sel_tasks = w if h_sel == 1 else h_sel
    nfg = -(-maxc // FSPAN)
    filt = h_sel == 1 and nfg > 1 and 2 * int(params["TOPK"]) <= FSPAN
    nft = w * nfg if filt else 0
    e = esize(params["K_FMT"])
    cur = (int(params["HEAD_DIM"]) * e + 16) if params["KV_WRITE"] == "fold" else 0
    lds = 4 * 2048 + 4 * 2 * nw + 16 + cur + 4 * FSPAN      # ... + the keys of a selection staged in LDS
    return {"seg": seg, "ct": ct, "nch": nch, "maxc": maxc, "h_sel": h_sel, "nfg": nfg, "filter": filt,
            "score_tasks": w * nch, "filter_tasks": nft, "select_tasks": n_sel_tasks,
            "tasks": w * nch + nft + n_sel_tasks, "waves": nw, "lds_bytes": lds,
            "keys_elems": w * h_sel * maxc, "flags_elems": w * nch + nft,
            "list_elems": nft * int(params["TOPK"])}


def scratch_decl(params, width=None):
    """The stage scratch of ``width`` (docs/skeleton.md 3.1a): the select key of every candidate of every selection,
    one u64 completion flag per score / filter task, and (two-level selection) the filter tasks' top-k lists
    (keys and candidates)."""
    g = geometry(params, width)
    out = [{"name": SCRATCH_KEYS, "dtype": "u32", "elems": g["keys_elems"]},
           {"name": SCRATCH_FLAGS, "dtype": "u64", "elems": g["flags_elems"]}]
    if g["list_elems"]:
        out += [{"name": SCRATCH_LKEYS, "dtype": "u32", "elems": g["list_elems"]},
                {"name": SCRATCH_LIDX, "dtype": "i32", "elems": g["list_elems"]}]
    return out


def scratch_bytes(decls):
    return sum(-(-int(x["elems"]) * {"f32": 4, "u32": 4, "i32": 4, "u64": 8}[x["dtype"]] // 16) * 16 for x in decls)


def required_for(op_params):
    """Every key ``op_params`` must hold: :data:`REQUIRED` plus the keys its ``kv_write`` adds."""
    keys = list(REQUIRED)
    for switch, by_value in CONDITIONAL_REQUIRED.items():
        keys += [k for k in by_value.get((op_params or {}).get(switch), []) if k not in keys]
    return tuple(keys)


def _fail(reasons, p=None):
    return {"ok": False, "params": p or {}, "reasons": reasons, "estimate": {}}


def _ports(op_spec, reasons):
    """``{role: port}`` for q / w / k_new / idx / scores (absent roles None), or None with reasons.

    By name first (:data:`NAMES`); otherwise positional: the one ``[rows, heads, dim]`` input is q, a
    2-D fp32 input whose width is the head count is the weights, the remaining 2-D input k_new. The int32
    output is the index set, an fp32 output of the same shape its scores."""
    ins, outs = op_spec.get("inputs") or [], op_spec.get("outputs") or []
    got = {r: _named(ins, n) for r, n in NAMES.items()}
    if got["q"] is None:
        three = [x for x in ins if len(_dims(x.get("shape", ""))) == 3]
        if len(three) == 1:
            got["q"] = three[0]
    if got["q"] is None:
        reasons.append(f"inputs {[x.get('name') for x in ins]}: no index query q [rows, heads, dim] (by the names "
                       f"{NAMES['q']} or as the one 3-D input)")
        return None
    qd = _dims(got["q"].get("shape", ""))
    rest = [x for x in ins if x is not got["q"] and x is not got["w"] and x is not got["k_new"]]
    if got["w"] is None and len(qd) == 3:
        cand = [x for x in rest if len(_dims(x.get("shape", ""))) == 2 and _dims(x.get("shape", ""))[1] == qd[1]
                and (x.get("dtype") or "") == "fp32"]
        if len(cand) == 1:
            got["w"] = cand[0]
            rest.remove(cand[0])
    if got["k_new"] is None and len(qd) == 3:
        cand = [x for x in rest if len(_dims(x.get("shape", ""))) == 2 and _dims(x.get("shape", ""))[1] == qd[2]]
        if len(cand) == 1:
            got["k_new"] = cand[0]
            rest.remove(cand[0])
    if rest:
        reasons.append(f"inputs {[x.get('name') for x in rest]}: not the index query, the head weights or the "
                       f"current token's index key; this template reads nothing else")
    idx = [o for o in outs if (o.get("dtype") or "") == "int32"]
    sc = [o for o in outs if (o.get("dtype") or "") == "fp32"]
    if len(idx) != 1 or len(sc) > 1 or len(idx) + len(sc) != len(outs):
        reasons.append(f"outputs {[(o.get('name'), o.get('dtype')) for o in outs]} are not one int32 index output "
                       f"and at most one fp32 scores output")
        return None
    got["idx"] = idx[0]
    got["scores"] = sc[0] if sc else None
    return got


def verify_reasons(p, q_per_req):
    """Why a chain verify step of ``q_per_req`` (Q) query rows per request cannot run on the derived ``p`` ([] = it
    can). The launcher expands the step into T = R x Q independent rows (row i: request i // Q's block-table row,
    length P_r + i % Q + 1: candidates p < that length, the forced first / last ones of that length), which is
    exact only when the step's index keys are in the cache before the stage scores them (``kv_write`` "none")."""
    if q_per_req is None or q_per_req == 1 and not isinstance(q_per_req, bool):
        return []
    if isinstance(q_per_req, bool) or not isinstance(q_per_req, int) or q_per_req < 1:
        return [f"q_per_req {q_per_req!r}: query rows per request must be an int >= 1"]
    out = []
    if int(p.get("WIDTH", 1)) % q_per_req:
        out.append(f"q_per_req {q_per_req}: width {p.get('WIDTH')} is not R requests x {q_per_req} rows "
                   f"(width % q_per_req != 0)")
    if p.get("KV_WRITE") == "fold":
        out.append(f"q_per_req {q_per_req} with kv_write 'fold': verify row (r, j) scores the keys of positions "
                   f"P_r .. P_r + j - 1, which other rows' score tasks write into the cache in this launch with no "
                   f"ordering (the fold covers only a row's own last position, from LDS); a verify step needs "
                   f"kv_write 'none' (the step's index keys written before the indexer: the backend's fused store "
                   f"or an earlier stage)")
    return out


def derive(op_spec, op_params, *, gfx="gfx942", width=None, q_per_req=None):
    """``{"ok", "params", "reasons", "estimate"}``. ``q_per_req`` (Q, a chain verify step of ``width`` = R x Q
    rows): accepted where the launcher's per-token expansion is exact (:func:`verify_reasons`); Q is not a
    parameter (the decode and verify launches share one filled copy)."""
    d = _derive(op_spec, op_params, gfx=gfx, width=width)
    vr = verify_reasons(d["params"], q_per_req) if d["params"] else []
    if vr:
        d = dict(d, ok=False, reasons=list(d["reasons"]) + vr)
    return d


def _derive(op_spec, op_params, *, gfx="gfx942", width=None):
    reasons, p = [], {}
    ports = _ports(op_spec, reasons)
    if ports is None:
        return _fail(reasons)
    qd = _dims(ports["q"].get("shape", ""))
    od = _dims(ports["idx"].get("shape", ""))
    if len(qd) != 3 or not all(_is_int(z) for z in qd[1:]) or len(od) not in (2, 3) \
            or not all(_is_int(z) for z in od[1:]):
        return _fail(reasons + [f"q {ports['q'].get('shape')} -> {ports['idx'].get('shape')} is not "
                                "q [rows, heads, dim] -> [rows, k] or [rows, heads, k] with constant dims"])
    widths = [int(w) for w in op_spec.get("widths") or [1]]
    p["WIDTH"] = int(width if width is not None else widths[0])
    p["N_HEADS"], p["HEAD_DIM"] = qd[1], qd[2]
    p["TOPK"] = od[-1]
    p["IDX_3D"] = len(od) == 3

    missing = [k for k in required_for(op_params) if k not in op_params]
    if missing:
        reasons.append(f"op_params is missing {missing}: these are facts about the backend (read them off the "
                       f"kernels op_spec.native_sources names); each one changes which places are selected, so "
                       f"the template refuses to default them")
        return _fail(reasons, p)

    gran, score = op_params["granularity"], op_params["score"]
    if gran not in GRANULARITIES:
        reasons.append(f"granularity {gran!r} is not one of {GRANULARITIES}")
    if score not in SCORES:
        reasons.append(f"score {score!r} is not one of {SCORES}")
    p["GRANULARITY"], p["SCORE"] = gran, score
    b = op_params["block_size"]
    if not _is_int(b) or b < 1:
        reasons.append(f"block_size {b!r} is not a positive int")
        b = 1
    p["BLOCK_SIZE"] = int(b)
    if gran == "token" and b != 1:
        reasons.append(f"granularity 'token' with block_size {b}: a token candidate is one position (block_size 1)")
    if gran == "block":
        if score == "block_max" and (b < 16 or b % 16):
            reasons.append(f"block_max with block_size {b}: a block here is whole 16-token MFMA groups (a multiple "
                           f"of 16)")
        if score == "relu_weighted_sum" and not (b in (4, 8) or (b >= 16 and b % 16 == 0)):
            reasons.append(f"relu_weighted_sum blocks of {b}: a block is 4 or 8 tokens of one lane quarter or "
                           f"whole 16-token groups (4, 8 or a multiple of 16)")
    if gran == "block" and b >= 16 and b & (b - 1):
        reasons.append(f"block_size {b} is not a power of two: a block is a power-of-two number of 16-token groups")
    if score == "block_max" and gran != "block":
        reasons.append("block_max scores blocks: granularity must be 'block'")

    h_sel = p["N_HEADS"] if score == "block_max" else 1
    p["H_SEL"] = h_sel
    if h_sel > 1 and not (len(od) == 3 and od[1] == h_sel):
        reasons.append(f"block_max with {h_sel} heads selects per head: the index output must be [rows, {h_sel}, k], "
                       f"not {ports['idx'].get('shape')}")
    if h_sel == 1 and len(od) == 3 and od[1] != 1:
        reasons.append(f"one selection per row: the index output {ports['idx'].get('shape')} must be [rows, k] "
                       f"(or [rows, 1, k])")
    if ports["scores"] is not None and _dims(ports["scores"].get("shape", "")) != od:
        reasons.append(f"scores output {ports['scores'].get('shape')} is not the index output's shape "
                       f"{ports['idx'].get('shape')}")

    topk = op_params["topk"]
    if not _is_int(topk) or topk != p["TOPK"]:
        reasons.append(f"topk {topk!r} disagrees with the index output's last dim {p['TOPK']}")
    ff, fl = op_params["force_first"], op_params["force_local"]
    if not (_is_int(ff) and _is_int(fl) and ff >= 0 and fl >= 0):
        reasons.append(f"force_first {ff!r} / force_local {fl!r} are not non-negative ints")
        ff = fl = 0
    elif ff + fl > p["TOPK"]:
        reasons.append(f"force_first {ff} + force_local {fl} forced candidates do not fit top-{p['TOPK']}")
    p["FORCE_FIRST"], p["FORCE_LOCAL"] = int(ff), int(fl)
    if p["TOPK"] < 1:
        reasons.append(f"top-k {p['TOPK']} is not positive")

    fp8 = ARCH_FP8.get(gfx)
    qf, kf = op_params["q_fmt"] or "", op_params["k_fmt"] or ""
    for key, v in (("q_fmt", qf), ("k_fmt", kf)):
        if v not in ("bf16", fp8):
            reasons.append(f"{key} {v!r} is not bf16 or {gfx}'s fp8 ({fp8}): the MFMA this template emits "
                           f"reads those")
    if qf != kf:
        reasons.append(f"q_fmt {qf!r} != k_fmt {kf!r}: one MFMA type multiplies both")
    p["Q_FMT"], p["K_FMT"] = qf, kf
    if (ports["q"].get("dtype") or "") != qf:
        reasons.append(f"q port {ports['q'].get('name')} is {ports['q'].get('dtype')}, q_fmt is {qf!r}")
    ks = op_params["k_scale"] or ""
    if ks not in K_SCALES:
        reasons.append(f"k_scale {ks!r} is not one of {K_SCALES}")
    p["K_SCALE"] = ks
    lay = op_params["k_layout"]
    if lay not in K_LAYOUTS:
        reasons.append(f"k_layout {lay!r} is not one of {K_LAYOUTS}")
    p["K_LAYOUT"] = lay
    if lay in PACKED and (kf != fp8 or ks != "fp32_per_token"):
        reasons.append(f"k_layout {lay!r} packs fp8 values and an fp32 scale per token: k_fmt must be {fp8} and "
                       f"k_scale 'fp32_per_token' (have {kf!r} / {ks!r})")
    if lay == "rows" and (kf != "bf16" or ks):
        reasons.append(f"k_layout 'rows' is a plain bf16 element cache without a scale (have {kf!r} / {ks!r}); "
                       f"an fp8 row cache without a scale is not in this template")
    if score == "block_max" and ks:
        reasons.append("block_max with a per-token k scale: no backend read scales a block-max dot")
    sf = op_params.get("score_fmt") or ""
    if sf not in SCORE_FMTS:
        reasons.append(f"score_fmt {sf!r}: rounded logits are not in this template (every backend read keeps fp32)")
    p["SCORE_FMT"] = sf

    D, H = p["HEAD_DIM"], p["N_HEADS"]
    e = esize(kf)
    cb, bts = op_params["cache_block"], op_params["bt_stride"]
    if not (_is_int(cb) and _is_int(bts) and cb > 0 and bts > 0):
        reasons.append(f"cache_block {cb!r} / bt_stride {bts!r} are not positive ints")
        cb, bts = 16, 1
    p["CACHE_BLOCK"], p["BT_STRIDE"] = int(cb), int(bts)
    if cb % 16:
        reasons.append(f"cache_block {cb} is not a multiple of 16: a 16-token MFMA group must lie in one page")
    if D <= 0 or (D * e) % 64:
        reasons.append(f"head dim {D} x {e} B is not a positive multiple of 64 bytes: each lane quarter holds whole "
                       f"16-byte pieces of a key row")
    if H < 1:
        reasons.append(f"{H} heads")
    st = op_params["k_strides"]
    p["K_PAGE_BYTES"] = p["K_POS_BYTES"] = 0
    if lay in PACKED:
        if not _int_dict(st, ("page",)):
            reasons.append(f"k_strides {st!r} is not {{page}} (bytes between cache pages) for a packed layout")
        else:
            p["K_PAGE_BYTES"] = st["page"]
            if st["page"] < cb * (D + 4):
                reasons.append(f"k_strides page {st['page']} B is shorter than {cb} tokens x ({D} values + a 4-byte "
                               f"scale)")
            if st["page"] % 16:
                reasons.append(f"k_strides page {st['page']} B is not 16-byte aligned (the 16-byte key loads)")
    elif lay == "rows":
        if not _int_dict(st, ("page", "pos")):
            reasons.append(f"k_strides {st!r} is not {{page, pos}} (elements) for the rows layout")
        else:
            p["K_PAGE_BYTES"], p["K_POS_BYTES"] = st["page"] * e, st["pos"] * e
            if st["pos"] < D or st["page"] < cb * st["pos"]:
                reasons.append(f"k_strides {st} overlap: pos below the head dim {D} or page below {cb} positions")
            if (st["pos"] * e) % 16 or (st["page"] * e) % 16:
                reasons.append(f"k_strides {st} are not 16-byte multiples (the 16-byte key loads)")
    ml = op_params["max_len"]
    if not _is_int(ml) or ml < 1:
        reasons.append(f"max_len {ml!r} is not a positive int")
        ml = 1
    p["MAX_LEN"] = int(ml)

    kw = op_params["kv_write"]
    if kw not in KV_WRITES:
        reasons.append(f"kv_write {kw!r} is not one of {KV_WRITES}")
    p["KV_WRITE"] = kw
    p["K_QUANT"], p["FP8_MAX"] = "", 0.0
    if kw == "fold":
        kq = op_params["k_quant"]
        if kq not in K_QUANTS:
            reasons.append(f"k_quant {kq!r} is not one of {K_QUANTS}")
        elif kq == "ue8m0" and lay not in PACKED:
            reasons.append("k_quant 'ue8m0' writes fp8 values and a power-of-two fp32 scale: a packed k_layout")
        elif kq == "cast" and kf != "bf16":
            reasons.append("k_quant 'cast' (a plain cast, scale 1) of an fp8 cache: no backend read does that")
        p["K_QUANT"] = kq or ""
        try:
            p["FP8_MAX"] = float(op_params["fp8_max"] or 0.0)
        except (TypeError, ValueError):
            reasons.append(f"fp8_max {op_params['fp8_max']!r} is not a number")
        if kq == "ue8m0" and not p["FP8_MAX"] > 0:
            reasons.append(f"k_quant 'ue8m0' needs a positive fp8_max, not {op_params['fp8_max']!r}")
        if ports["k_new"] is None:
            reasons.append("kv_write 'fold' needs the current token's index key as an input (k_new [rows, dim])")
        else:
            kd = _dims(ports["k_new"].get("shape", ""))
            if len(kd) != 2 or kd[1] != D:
                reasons.append(f"k_new {ports['k_new'].get('shape')} is not [rows, {D}]")
            if (ports["k_new"].get("dtype") or "") not in ("fp32", "bf16"):
                reasons.append(f"k_new is {ports['k_new'].get('dtype')}: the fold quantises an fp32 or bf16 key")
        if D not in (WAVE, 2 * WAVE):
            reasons.append(f"head dim {D} with a fold: the fold's wave holds D / 64 (1 or 2) dims per lane")
    elif ports["k_new"] is not None:
        reasons.append(f"input {ports['k_new'].get('name')} (a current-token key) with kv_write 'none'")
    p["KN_FMT"] = (ports["k_new"].get("dtype") or "") if ports["k_new"] is not None and kw == "fold" else ""

    if score == "relu_weighted_sum":
        if ports["w"] is None:
            reasons.append("relu_weighted_sum needs the fp32 head weights [rows, heads] as an input")
        else:
            wd = _dims(ports["w"].get("shape", ""))
            if len(wd) != 2 or wd[1] != H or (ports["w"].get("dtype") or "") != "fp32":
                reasons.append(f"weights {ports['w'].get('shape')} {ports['w'].get('dtype')} are not fp32 [rows, {H}]")
    elif ports["w"] is not None:
        reasons.append(f"input {ports['w'].get('name')} (head weights) with score 'block_max', which has none")
    if int(op_spec.get("tp") or 1) > 1:
        reasons.append(f"a tp {op_spec.get('tp')} stage: the indexer is computed per rank (tp 1 stages)")

    p["Q_PORT"] = ports["q"]["name"]
    p["W_PORT"] = ports["w"]["name"] if ports["w"] is not None and score == "relu_weighted_sum" else ""
    p["KN_PORT"] = ports["k_new"]["name"] if ports["k_new"] is not None and kw == "fold" else ""
    p["IDX_PORT"] = ports["idx"]["name"]
    p["SC_PORT"] = ports["scores"]["name"] if ports["scores"] is not None else ""
    outs = op_spec.get("outputs") or []
    p["SCORES_FIRST"] = bool(p["SC_PORT"]) and outs.index(ports["scores"]) < outs.index(ports["idx"])
    p["Q_HANDOFF"] = _kind(op_spec, "inputs", ports["q"]) == "handoff"
    p["W_HANDOFF"] = bool(p["W_PORT"]) and _kind(op_spec, "inputs", ports["w"]) == "handoff"
    p["KN_HANDOFF"] = bool(p["KN_PORT"]) and _kind(op_spec, "inputs", ports["k_new"]) == "handoff"
    p["IDX_HANDOFF"] = _kind(op_spec, "outputs", ports["idx"]) == "handoff"
    p["SC_HANDOFF"] = bool(p["SC_PORT"]) and _kind(op_spec, "outputs", ports["scores"]) == "handoff"
    reserved = _reserved()
    for role in ("q", "w", "k_new", "idx", "scores"):
        if ports.get(role) is None:
            continue
        n = ports[role]["name"]
        if not str(n).isidentifier() or n in reserved:
            reasons.append(f"port name {n!r} is not an identifier or collides with a name in the template's code; "
                           "the device function takes its ports as keyword arguments")
    if op_spec.get("weights"):
        reasons.append(f"weights {op_spec.get('weights')}: the indexer reads no layer weight (its inputs are "
                       f"projected already)")
    # A layer with several KV caches names the indexer's (op_spec ``cache``: the registry name or its suffix).
    p["CACHE_KEY"] = str(op_spec.get("cache") or "")

    sk = op_spec.get("skeleton") or {}
    p["THREADS"] = int(sk.get("threads") or op_params.get("threads") or 256)
    if p["THREADS"] % WAVE or p["THREADS"] < WAVE or 2048 % p["THREADS"]:
        reasons.append(f"THREADS {p['THREADS']} is not a multiple of {WAVE} dividing 2048 (the select's 2048 "
                       f"histogram bins are shared out evenly)")
    if p["WIDTH"] < 1:
        reasons.append(f"width {p['WIDTH']} is not positive")
    if reasons:
        return _fail(reasons, p)

    g = geometry(p)
    if g["maxc"] > MAX_CANDIDATES:
        reasons.append(f"{g['maxc']} candidates per selection is over {MAX_CANDIDATES}")
    decl = scratch_decl(p)
    nb = -(-H // 16)
    est = {"vgpr": vgpr_estimate(p), "lds_bytes": g["lds_bytes"], "scratch": decl,
           "scratch_bytes": scratch_bytes(decl), "threads": p["THREADS"], "waves": g["waves"],
           # score tasks (row x chunk of ct tokens), filter tasks (row x FSPAN candidates; two-level selection
           # only), then the select tasks (per row, or per head over all rows)
           "tasks": g["tasks"], "score_tasks": g["score_tasks"], "filter_tasks": g["filter_tasks"],
           "select_tasks": g["select_tasks"],
           "chunk_tokens": g["ct"], "chunks_per_row": g["nch"], "head_blocks": nb}
    budget = sk.get("budget") or {}
    if budget.get("vgpr") and est["vgpr"] > int(budget["vgpr"]):
        reasons.append(f"estimated {est['vgpr']} VGPRs over the skeleton's budget {budget['vgpr']}")
    lds_cap = int(budget.get("lds_bytes") or LDS_LIMIT)
    if est["lds_bytes"] > lds_cap:
        reasons.append(f"{est['lds_bytes']} LDS bytes over {lds_cap}")
    return {"ok": not reasons, "params": p, "reasons": reasons, "estimate": est}


def vgpr_estimate(p):
    """An upper bound of the stage's VGPRs: the q operands of every 16-head block (one 8-byte operand per MFMA
    step), the accumulators, a 16-token group's key pieces and the select's per-thread histogram slice."""
    nb = -(-int(p["N_HEADS"]) // 16)
    steps = int(p["HEAD_DIM"]) * esize(p["K_FMT"]) // 32
    return min(512, 192 + nb * (2 * steps + 8))


def skeleton_ports(params):
    """The ports as a layer skeleton tiles them. Inputs: q ``[rows, heads, dim]`` one head (all rows) at a
    time; the weights ``[rows, heads]`` 16 columns (all of them as one tile below 16 or off 16); k_new
    ``[rows, dim]`` 16 columns -- every score task waits for all of them. Outputs: one selection per row:
    a row (``[rows, k]``, unit on the width dimension) published by that row's select task; one per head:
    a head (``[rows, heads, k]``) published by that head's select task, which selects every row."""
    w, H, D = int(params["WIDTH"]), int(params["N_HEADS"]), int(params["HEAD_DIM"])

    def kind(handoff, out):
        return "handoff" if handoff else ("layer_output" if out else "layer_input")

    ins = {params["Q_PORT"]: {"unit": {"dim": 1, "size": 1}, "tiles": H, "kind": kind(params["Q_HANDOFF"], False)}}
    if params["W_PORT"]:
        sz = TILE_COLS if H % TILE_COLS == 0 else H
        ins[params["W_PORT"]] = {"unit": {"dim": 1, "size": sz}, "tiles": H // sz,
                                 "kind": kind(params["W_HANDOFF"], False)}
    if params["KN_PORT"]:
        ins[params["KN_PORT"]] = {"unit": {"dim": 1, "size": TILE_COLS}, "tiles": D // TILE_COLS,
                                  "kind": kind(params["KN_HANDOFF"], False)}
    if int(params["H_SEL"]) == 1:
        unit, tiles = {"dim": 0, "size": 1}, w
    else:
        unit, tiles = {"dim": 1, "size": 1}, int(params["H_SEL"])
    outs = {params["IDX_PORT"]: {"unit": dict(unit), "tiles": tiles, "kind": kind(params["IDX_HANDOFF"], True)}}
    if params["SC_PORT"]:
        outs[params["SC_PORT"]] = {"unit": dict(unit), "tiles": tiles, "kind": kind(params["SC_HANDOFF"], True)}
    return {"inputs": ins, "outputs": outs, "tasks": geometry(params)["tasks"]}


ORDER = ("WIDTH", "N_HEADS", "HEAD_DIM", "TOPK", "H_SEL", "IDX_3D", "GRANULARITY", "BLOCK_SIZE", "SCORE",
         "FORCE_FIRST", "FORCE_LOCAL", "Q_FMT", "K_FMT", "K_SCALE", "K_LAYOUT", "CACHE_BLOCK", "BT_STRIDE",
         "K_PAGE_BYTES", "K_POS_BYTES", "MAX_LEN", "KV_WRITE", "K_QUANT", "FP8_MAX", "KN_FMT", "SCORE_FMT",
         "Q_PORT", "W_PORT", "KN_PORT", "IDX_PORT", "SC_PORT", "SCORES_FIRST", "Q_HANDOFF", "W_HANDOFF",
         "KN_HANDOFF", "IDX_HANDOFF", "SC_HANDOFF", "CACHE_KEY", "THREADS")
NOTES = {
    "WIDTH": "decode rows per call; one build per width",
    "N_HEADS": "index heads on this rank",
    "HEAD_DIM": "index head dim",
    "TOPK": "places per selection (the index output's last dim)",
    "H_SEL": "selections per row: 1, or N_HEADS (block_max selects per head)",
    "IDX_3D": "the index output is [rows, heads, k] (else [rows, k])",
    "GRANULARITY": '"token": a candidate is a position; "block": BLOCK_SIZE positions',
    "BLOCK_SIZE": "positions per candidate block (1 for token)",
    "SCORE": '"relu_weighted_sum": sum_h w_h relu(ks q_h.k); "block_max": max_p q_h.k per head',
    "FORCE_FIRST": "candidates 0 .. FORCE_FIRST - 1 are always selected",
    "FORCE_LOCAL": "the last FORCE_LOCAL candidates are always selected",
    "Q_FMT": "index query element format",
    "K_FMT": "index key cache element format",
    "K_SCALE": '"fp32_per_token": the dot times the token\'s cache scale; "" = none',
    "K_LAYOUT": '"shuffle16" / "flat" (fp8 values + fp32 scales per page) or "rows"',
    "CACHE_BLOCK": "tokens per cache page",
    "BT_STRIDE": "block_table row stride in int32 elements",
    "K_PAGE_BYTES": "bytes between cache pages",
    "K_POS_BYTES": 'bytes between positions of a page ("rows" only)',
    "MAX_LEN": "positions per row at most (sizes the score workspace)",
    "KV_WRITE": '"fold": the stage writes the current token\'s key at slot_mapping; "none"',
    "K_QUANT": '"ue8m0" (fp8 + power-of-two scale) or "cast" (bf16); "" without fold',
    "FP8_MAX": "the ue8m0 quantiser's fp8 maximum",
    "KN_FMT": 'element format of the k_new port ("" without fold)',
    "SCORE_FMT": '"" fp32 logits',
    "Q_PORT": "index query input port name",
    "W_PORT": 'head weights input port name ("" for block_max)',
    "KN_PORT": 'current-token key input port name ("" without fold)',
    "IDX_PORT": "index output port name (int32)",
    "SC_PORT": 'scores output port name ("" = none)',
    "SCORES_FIRST": "the stage lists SC_PORT before IDX_PORT: run() returns (scores, idx)",
    "Q_HANDOFF": "Q_PORT is a hand-off port (wait + sc1 loads)",
    "W_HANDOFF": "W_PORT is a hand-off port",
    "KN_HANDOFF": "KN_PORT is a hand-off port",
    "IDX_HANDOFF": "IDX_PORT is a hand-off port (sc1 stores + publish)",
    "SC_HANDOFF": "SC_PORT is a hand-off port",
    "CACHE_KEY": "the indexer cache's name (suffix) on a several-cache KV handle; \"\" = its only cache",
    "THREADS": "threads per block, from the skeleton",
}


def render(params):
    """The parameter block of ``stage_sparse_indexer.py`` for ``params``."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    for k in ORDER:
        lines.append(f"{k} = {params[k]!r}".ljust(32) + f"# {NOTES[k]}")
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def fill(src, params, *, device_fn=None):
    """``stage_sparse_indexer.py``'s source with the parameter block replaced, the io blocks of absent ports
    dropped, the ``port_*`` arguments and io port literals renamed to the stage's port names, and -- with
    ``device_fn`` -- the device function renamed to the stage's own name."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    if not params.get("W_PORT"):
        out = W_IO_RE.sub("", out)
    if not params.get("KN_PORT"):
        out = KN_IO_RE.sub("", out)
    if not params.get("SC_PORT"):
        out = SC_IO_RE.sub("", out)
    block = render(params)
    head, _, tail = out.partition(block)
    for arg, key in PORT_ARGS.items():
        if params.get(key):
            head = re.sub(rf"\b{arg}\b", params[key], head)
            tail = re.sub(rf"\b{arg}\b", params[key], tail)
    out = head + block + tail
    if device_fn and device_fn != "stage_sparse_indexer":
        out = re.sub(r"\bstage_sparse_indexer\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_sparse_indexer.py")) as fh:
        return fh.read()


# fit-params (V2, contract_stage.py fit-params): the values each numerics switch of this template may take,
# framework-agnostic -- only values the template implements (derive still decides per stage, and rejects e.g. an
# fp8 format of another arch). Keys are op_params keys; "@allreduce.round" is the stage's stages.json
# ``allreduce.round`` (op_spec.allreduce.round). Structural facts read off the deployment (strides, block sizes,
# head counts, weight / cache formats, eps, scales) are never candidates. A declaration only: nothing in this
# module reads it.
CANDIDATES = {
    "k_quant": K_QUANTS,
    "fp8_max": (224.0, 240.0, 448.0),          # the quant's finite max: 224 (vLLM C / Triton on FNUZ), 240, 448
    "score_fmt": SCORE_FMTS,
}
