"""Template parameters of ``hc_stream``, derived from a stage's ``op_spec.json``.

``derive(op_spec, op_params, gfx=...)`` returns ``{"ok", "params", "reasons", "estimate"}``:

- shapes, port names, port dtypes and the weights come from ``op_spec``, so they cannot drift from
  ``stages.json``. The stage is one fused stream-mix call: its inputs, in this order, are the branch output
  ``x [rows, H]`` (bf16), the streams ``[rows, n, H]`` (bf16), the post mix ``[rows, n, 1]`` and the comb
  ``[rows, n, n]`` (fp32); its outputs, in this order, the new streams ``[rows, n, H]``, the new post mix
  ``[rows, n, 1]``, the new comb ``[rows, n, n]`` and the (normed) collapsed row ``[rows, H]`` -- the order the
  framework call returns them in. The weights are the mixing projection ``fn [2n + n*n, n*H]``, ``base``
  and ``scale`` (named ``*fn`` / ``*base`` / ``*scale`` in their last component) and, with a folded norm,
  the norm weight (the remaining one). The port kinds come from ``op_spec.skeleton``.
- the numerics come from ``op_params``, a statement about the **backend** read off the kernel
  ``op_spec.native_sources`` names: the scalars of the call (eps of the mixes' RMS, of the pre mix, of
  Sinkhorn, the post multiplier, the Sinkhorn iterations), how the bf16 stores round (``store_round``),
  which stream the mixes read (``mix_from``), the mixing projection's format and strides, whether a norm is
  folded in (``fused_norm``) and, then, its eps, variance source, rounding point and weight format. Each
  moves the output by an ulp of bf16 or more, so none has a default: a missing one is a rejection.

``ok`` false means the stage is outside the template (``reasons`` says why) and the author writes the stage
from scratch; nothing here falls back to an approximation.
"""

from __future__ import annotations

import ast
import math
import os
import re

WAVE = 64
TILE_COLS = 16
MAX_HC = 8
MAX_WIDTH = 16
# An upper bound, not a model (template.md "Resources"): the per-lane accumulators of the M + 1 partial sums
# (column task and owner), their butterflies and the per-lane fn loads dominate. The bench shapes measured
# (ISA, gfx942) 90 VGPRs at n 2 up to 244 at n 4 (M + 1 = 25), width 3.
VGPR_BASE = 96
VGPR_PER_REC = 6
STORE_ROUNDS = ("rne", "trunc")
MIX_FROMS = ("unrounded", "stored")
NORM_VARS = ("exact", "rounded")
NORM_FMTS = ("", "bf16")
NORM_WEIGHT_FMTS = ("bf16", "fp32")
MIX_WEIGHT_FMTS = ("fp32",)
BF16_NAMES = ("bf16", "bfloat16", "torch.bfloat16")
F32_NAMES = ("fp32", "float32", "torch.float32")
SCRATCH_NAME = "mix_part"

REQUIRED = ("rms_eps", "pre_eps", "sinkhorn_eps", "post_mult", "sinkhorn_iters", "store_round", "mix_from",
            "mix_weight_fmt", "mix_weight_strides", "fused_norm")
# fused_norm True: the folded norm's eps, variance source ("exact" = the fp32 collapse, "rounded" = the stored
# one), rounding point of lay * inv before the weight ("" = none, "bf16" = to nearest) and weight format.
NORM_KEYS = ("norm_eps", "norm_var", "norm_fmt", "norm_weight_fmt")
CONDITIONAL_REQUIRED = {"fused_norm": {True: list(NORM_KEYS), False: []}}
# W8 (U3) reduction-order switches: OPTIONAL op_params keys (never required). Absent or "" = the order is not
# modelled: the device keeps the template v1 order and the CPU reference (ref_stage_lib.hc_post / hc_pre) computes
# in float64 as before, so every derive / render / Contract / draft that existed before W8 is unchanged. A non-empty
# value states the native kernel's fp32 order; the reference then emulates exactly that order in fp32
# (ref_stage_lib reads the key from stages.json through TemplateParams, so fit-params can vary it).
#   "post_order" -- the new stream new[j] = x * post[j] + sum_i comb[i, j] * res[i] in fp32:
#     "x_first":  rnd(x * post[j]), then fma(res[i], comb[i, j], acc) for i = 0 .. n-1 (template v1; what the device
#                 does when the key is absent or "")
#     "s0_first": fma(x, post[j], rnd(res[0] * comb[0, j])), then fma for i = 1 .. n-1 -- aiter mhc_fused_post_pre
#                 on gfx942 (aiter_meta/csrc/kernels/mhc_kernels.cu, mhc_fused_post_pre_gemm_sqrsum_kernel: the
#                 source :3041-3050 (aiter 0.1.26 and 0.1.29.post1, same lines) writes x * post then += res * comb;
#                 the compiler contracts it to v_pk_mul_f32 res0 * comb0, v_pk_fma_f32 x * post + that, v_pk_fma_f32
#                 for h >= 1 (gfx942 ISA of the prebuilt module_mhc.so, byte-identical in both aiter versions); the
#                 hand-written gfx1250 decode path :3000-3039 copies that order, "Match the existing compiler contraction")
POST_ORDERS = ("", "x_first", "s0_first")
#   "collapse_order" -- coll = sum_j pre[j] * s[j] (s the stored streams) in fp32:
#     "fma_seq":    rnd(pre[0] * s[0]), then fma(pre[j], s[j], acc) for j = 1 .. n-1 (template v1; the device order
#                   when the key is absent or "")
#     "aiter_dpp4": fma(s[0], pre[0], rnd(s[1] * pre[1])) + fma(s[2], pre[2], rnd(s[3] * pre[3])) -- aiter
#                   mhc_pre_big_fuse_rmsnorm_kernel (mhc_kernels.cu :2187-2188, ``v_res[k] * pre_mix_shared_v`` then
#                   ``multithread_reduce(.., sum_f, hc_mult)``, hip_reduce.h :321-336: DPP quad_perm [1,0,3,2] then
#                   [2,3,0,1]); gfx942 ISA: v_pk_mul_f32, DPP move, v_pk_fma_f32 (the first DPP add contracted with
#                   the own product), DPP move, v_pk_add_f32. n = 4 only (every aiter instance is hc_mult 4; another
#                   n is refused)
COLLAPSE_ORDERS = ("", "fma_seq", "aiter_dpp4")
# Scope of the aiter citations above: the gfx942 ISA was read for ONE instance of each kernel only -- K1
# mhc_fused_post_pre_gemm_sqrsum_kernel<bf16, 4, 4, 16, 16, 64, store_nt 0, bf16w 0, decode_direct 0, res_shuf 0>
# and K2 mhc_pre_big_fuse_rmsnorm_kernel<bf16, 5, 4, num_rows 1, 4096, 1024, 1024, 0> (H 4096, hc_mult 4: the
# DeepSeek-V4 decode dispatch). NOT checked: the other instances in module_mhc.so (bf16w 1 = bf16 mix weights,
# res_shuf 1, other tile sizes, num_rows 2, H 7168 / split 56), gfx950 (where vLLM may take the Triton seam) and
# other gfx. derive accepts the values anywhere (they are switches, the capture decides through fit-params), but for
# those instances "s0_first" / "aiter_dpp4" is a candidate, not a documented fact.
ORDER_KEYS = ("post_order", "collapse_order")
# Parameters rendered into the block only when on (a value whose device order differs from template v1), so no stage
# that existed before gains them; stage_hc_stream.py states their off values above its block.
SWITCH_ORDER = ("POST_ORDER", "COLLAPSE_ORDER")
# Values of keys added after v1 that mean "this variant is off" (the device builds the v1 order; not rendered).
OFF_VALUES = {"POST_ORDER": ("", "x_first"), "COLLAPSE_ORDER": ("", "fma_seq")}
# Template argument -> parameter holding the stage's port name; ``fill`` renames the arguments.
PORT_ARGS = {"port_x": "X_PORT", "port_residual": "RES_PORT", "port_post": "POST_PORT", "port_comb": "COMB_PORT",
             "port_new_residual": "RESOUT_PORT", "port_new_post": "POSTOUT_PORT",
             "port_new_comb": "COMBOUT_PORT", "port_out": "OUT_PORT"}
IN_KEYS = (("X_PORT", "X_HANDOFF"), ("RES_PORT", "RES_HANDOFF"), ("POST_PORT", "POST_HANDOFF"),
           ("COMB_PORT", "COMB_HANDOFF"))
OUT_KEYS = (("RESOUT_PORT", "RESOUT_HANDOFF"), ("POSTOUT_PORT", "POSTOUT_HANDOFF"),
            ("COMBOUT_PORT", "COMBOUT_HANDOFF"), ("OUT_PORT", "OUT_HANDOFF"))

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)


def _dims(shape):
    """``"[w, 2, 512]"`` -> ``["w", 2, 512]``; unparseable entries stay strings."""
    out = []
    for p in str(shape).strip("[] ").split(","):
        p = p.strip()
        out.append(int(p) if re.fullmatch(r"\d+", p) else p)
    return out


def _kind(op_spec, part, port):
    """``handoff`` / ``layer_input`` / ``layer_output`` of ``port``: the skeleton's word, else the op_spec
    port's own ``kind``, else hand-off (the stricter contract)."""
    sk = ((op_spec.get("skeleton") or {}).get(part) or {}).get(port["name"]) or {}
    return sk.get("kind") or port.get("kind") or "handoff"


def _reserved():
    """Identifiers of the template's code (not its docstrings) a port name must not shadow."""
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
    return out - set(PORT_ARGS)


def _number(v):
    """``float(v)`` for a finite real (not a bool), else None."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def required_for(op_params):
    """The op_params keys ``derive`` requires for this ``op_params`` (``fused_norm`` true adds the norm's)."""
    keys = list(REQUIRED)
    for switch, by_value in CONDITIONAL_REQUIRED.items():
        v = (op_params or {}).get(switch)
        keys += [k for k in by_value.get(v, []) if k not in keys] if isinstance(v, bool) else []
    return keys


def _last_word(name):
    """The last component of a weight name: ``hc_attn_fn`` / ``hc.attn_fn`` / ``hc.fn`` -> ``fn``."""
    return re.split(r"[._]", str(name))[-1]


def _fail(reasons, p=None):
    return {"ok": False, "params": p or {}, "estimate": {}, "reasons": reasons}


def derive(op_spec, op_params, *, gfx="gfx942", width=None):
    reasons, p = [], {}
    ins, outs = op_spec.get("inputs") or [], op_spec.get("outputs") or []
    if len(ins) != 4 or len(outs) != 4:
        return _fail([f"ports {[i.get('name') for i in ins]} -> {[o.get('name') for o in outs]} are not the "
                      "stream-mix call's 4 inputs (x [rows, H], streams [rows, n, H], post mix [rows, n, 1], comb "
                      "[rows, n, n]) -> 4 outputs (new streams, new post mix, new comb, the collapsed row), in "
                      "that order"])
    x, r, pm, cm = ins
    nr, npm, ncm, o = outs
    dx, dr, dpm, dcm = (_dims(q.get("shape", "")) for q in ins)
    dnr, dnpm, dncm, do = (_dims(q.get("shape", "")) for q in outs)
    ok_shape = (len(dx) == 2 and len(dr) == 3 and isinstance(dx[1], int) and isinstance(dr[1], int)
                and isinstance(dr[2], int))
    if not ok_shape:
        return _fail([f"x {x.get('shape')} / streams {r.get('shape')} are not [rows, H] / [rows, n, H] with "
                      "constant n and H"])
    H, n = dx[1], dr[1]
    want = {"x": [H], "streams": [n, H], "post mix": [n, 1], "comb": [n, n], "new streams": [n, H],
            "new post mix": [n, 1], "new comb": [n, n], "out": [H]}
    for (what, tail), dims, q in zip(want.items(), (dx, dr, dpm, dcm, dnr, dnpm, dncm, do),
                                     (x, r, pm, cm, nr, npm, ncm, o)):
        if dims[1:] != tail:
            reasons.append(f"{what} port {q.get('name')} is {q.get('shape')}, not [rows, {', '.join(map(str, tail))}] "
                           f"(n = {n} streams of H = {H})")
    for q, names, fmt in ((x, BF16_NAMES, "bf16"), (r, BF16_NAMES, "bf16"), (pm, F32_NAMES, "fp32"),
                          (cm, F32_NAMES, "fp32"), (nr, BF16_NAMES, "bf16"), (npm, F32_NAMES, "fp32"),
                          (ncm, F32_NAMES, "fp32"), (o, BF16_NAMES, "bf16")):
        if str(q.get("dtype") or "") not in names:
            reasons.append(f"port {q.get('name')} is {q.get('dtype')}: this template reads / writes it as {fmt}")
    if reasons:
        return _fail(reasons)

    widths = [int(w) for w in op_spec.get("widths") or [1]]
    p["WIDTH"] = int(width if width is not None else widths[0])
    p["HIDDEN"], p["HC"] = H, n
    if not 1 <= n <= MAX_HC:
        reasons.append(f"n = {n} streams is outside 1 .. {MAX_HC} (the per-lane mix accumulators, 2n + n*n of them, "
                       "and the n x n Sinkhorn matrix live in registers)")
    if H % TILE_COLS or H < TILE_COLS:
        reasons.append(f"H = {H} is not a positive multiple of {TILE_COLS} (the column tasks and the hand-off tiles)")
    if not 1 <= p["WIDTH"] <= MAX_WIDTH:
        reasons.append(f"width {p['WIDTH']} is outside 1 .. {MAX_WIDTH} (the owner task reduces the rows "
                       "one after another, so its serial time and its LDS / scratch records grow linearly with the "
                       "width; 16 bounds them for decode batches, and only widths 1 .. 4 were run on a GPU)")

    missing = [k for k in required_for(op_params) if k not in op_params]
    if missing:
        reasons.append(f"op_params is missing {missing}: these are facts about the backend (read them off the "
                       "kernels op_spec.native_sources names), and a wrong guess moves the outputs by an ulp of "
                       "bf16 or more, so the template refuses to default them")
        return _fail(reasons, p)

    for key, name, lo, strict in (("rms_eps", "RMS_EPS", 0.0, True), ("pre_eps", "PRE_EPS", 0.0, False),
                                  ("sinkhorn_eps", "SINK_EPS", 0.0, False), ("post_mult", "POST_MULT", None, False)):
        v = _number(op_params[key])
        if v is None or (lo is not None and (v <= lo if strict else v < lo)):
            reasons.append(f"{key} {op_params[key]!r} is not a {'positive' if strict else 'non-negative' if lo is not None else 'finite'} number")
        p[name] = v if v is not None else 0.0
    it = op_params["sinkhorn_iters"]
    if isinstance(it, bool) or not isinstance(it, int) or it < 1:
        reasons.append(f"sinkhorn_iters {it!r} is not an integer >= 1 (a call without Sinkhorn has no comb output: "
                       "not this template)")
    p["ITERS"] = it if isinstance(it, int) and not isinstance(it, bool) else 0
    p["STORE_ROUND"] = op_params["store_round"]
    if p["STORE_ROUND"] not in STORE_ROUNDS:
        reasons.append(f"store_round {p['STORE_ROUND']!r} is not one of {STORE_ROUNDS}")
    p["MIX_FROM"] = op_params["mix_from"]
    if p["MIX_FROM"] not in MIX_FROMS:
        reasons.append(f"mix_from {p['MIX_FROM']!r} is not one of {MIX_FROMS}")
    if op_params["mix_weight_fmt"] not in MIX_WEIGHT_FMTS:
        reasons.append(f"mix_weight_fmt {op_params['mix_weight_fmt']!r}: the template reads fn as {MIX_WEIGHT_FMTS} "
                       "(a packed / pre-shuffled bf16 hi-lo projection is not in this template)")
    st = op_params["mix_weight_strides"]
    good = (isinstance(st, (list, tuple)) and len(st) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in st))
    if not good or st[1] != 1 or st[0] < n * H:
        reasons.append(f"mix_weight_strides {st!r} are not [row stride >= n * H = {n * H}, 1] (elements; fn's columns "
                       "contiguous)")
    p["FN_ROW_STRIDE"] = int(st[0]) if good else 0
    fused = op_params["fused_norm"]
    if not isinstance(fused, bool):
        reasons.append(f"fused_norm {fused!r} is not a bool")
    p["FUSED_NORM"] = fused is True
    p.update(NORM_EPS=0.0, NORM_VAR="", NORM_FMT="", NORM_WEIGHT_FMT="")
    if p["FUSED_NORM"]:
        v = _number(op_params["norm_eps"])
        if v is None or v <= 0:
            reasons.append(f"norm_eps {op_params['norm_eps']!r} is not a positive number")
        p["NORM_EPS"] = v or 0.0
        p["NORM_VAR"] = op_params["norm_var"]
        if p["NORM_VAR"] not in NORM_VARS:
            reasons.append(f"norm_var {p['NORM_VAR']!r} is not one of {NORM_VARS}")
        p["NORM_FMT"] = op_params["norm_fmt"]
        if p["NORM_FMT"] not in NORM_FMTS:
            reasons.append(f"norm_fmt {p['NORM_FMT']!r} is not one of {NORM_FMTS}")
        p["NORM_WEIGHT_FMT"] = op_params["norm_weight_fmt"]
        if p["NORM_WEIGHT_FMT"] not in NORM_WEIGHT_FMTS:
            reasons.append(f"norm_weight_fmt {p['NORM_WEIGHT_FMT']!r} is not one of {NORM_WEIGHT_FMTS}")
        if p["NORM_FMT"] and (p["STORE_ROUND"] != "rne" or p["NORM_VAR"] != "rounded"):
            reasons.append("norm_fmt 'bf16' (a separate norm that casts lay * inv to the weight type) reads the stored "
                           "collapse and rounds to nearest: it needs norm_var 'rounded' and store_round 'rne' (no "
                           "modelled backend does otherwise)")

    # W8 order switches (optional; rendered only when on)
    for key, name, values in (("post_order", "POST_ORDER", POST_ORDERS), ("collapse_order", "COLLAPSE_ORDER",
                                                                         COLLAPSE_ORDERS)):
        v = op_params.get(key, "")
        if isinstance(v, bool) or v not in values:
            reasons.append(f"{key} {v!r} is not one of {values} (\"\" = the order is not modelled)")
        elif v not in OFF_VALUES[name]:
            p[name] = v
    if p.get("COLLAPSE_ORDER") == "aiter_dpp4" and n != 4:
        reasons.append(f"collapse_order 'aiter_dpp4' is aiter's 4-lane DPP collapse (hc_mult 4); n = {n} streams is "
                       "not that order (no native instance to read it off)")

    # weights: fn / base / scale by their last name component, the norm weight the remaining one
    weights = [str(w) for w in op_spec.get("weights") or []]
    by = {k: [w for w in weights if _last_word(w) == k] for k in ("fn", "base", "scale")}
    rest = [w for w in weights if _last_word(w) not in by]
    for k, ws in by.items():
        if len(ws) != 1:
            reasons.append(f"weights {weights}: need exactly one mixing {k} (a weight whose name ends in {k!r}), "
                           f"found {ws}")
    if len(rest) != int(p["FUSED_NORM"]):
        reasons.append(f"weights {weights}: fused_norm {p['FUSED_NORM']} needs {int(p['FUSED_NORM'])} norm weight(s) "
                       f"besides fn / base / scale, found {rest}")
    p["FN_PATH"] = (by["fn"] or [""])[0]
    p["BASE_PATH"] = (by["base"] or [""])[0]
    p["SCALE_PATH"] = (by["scale"] or [""])[0]
    p["NORM_PATH"] = rest[0] if p["FUSED_NORM"] and len(rest) == 1 else ""

    reserved = _reserved() | {SCRATCH_NAME, "mix_fn", "mix_base", "mix_scale", "norm_weight", "ctx", "io", "rank",
                              "n_ranks", "partial_only"}
    seen = set()
    for (pk, hk), q in zip(IN_KEYS, ins):
        p[pk], p[hk] = q["name"], _kind(op_spec, "inputs", q) == "handoff"
    for (pk, hk), q in zip(OUT_KEYS, outs):
        p[pk], p[hk] = q["name"], _kind(op_spec, "outputs", q) == "handoff"
    for q in ins + outs:
        nm = q.get("name")
        if not str(nm).isidentifier() or nm in reserved or nm in seen:
            reasons.append(f"port name {nm!r} is not an identifier, repeats, or collides with a name in the "
                           "template's code; the device function takes its ports as keyword arguments")
        seen.add(nm)

    sk = op_spec.get("skeleton") or {}
    p["THREADS"] = int(sk.get("threads") or op_params.get("threads") or 256)
    if p["THREADS"] % WAVE or p["THREADS"] < WAVE:
        reasons.append(f"THREADS {p['THREADS']} is not a positive multiple of {WAVE}")

    est = estimate(p)
    budget = (sk.get("budget") or {}).get("vgpr")
    if budget and est["vgpr"] > int(budget):
        reasons.append(f"estimated {est['vgpr']} VGPRs over the skeleton's budget {budget}")
    return {"ok": not reasons, "params": p, "reasons": reasons, "estimate": est}


def _mixes(p):
    return 2 * p["HC"] + p["HC"] * p["HC"]


def scratch_elems(p):
    """u32 of the stage scratch (stage_hc_stream.scratch_elems): the column tasks' M + 1 partials per row, the
    owner's n + 1 values per row, and one 8-byte flag per column task and for the owner."""
    nt, rec, w = p["HIDDEN"] // TILE_COLS, _mixes(p) + 1, p["WIDTH"]
    own = 4 * w * rec * nt + 4 * w * (p["HC"] + 1)
    return -(-own // 8) * 8 // 4 + 2 * (nt + 1)


def estimate(p):
    nt = max(1, p["HIDDEN"] // TILE_COLS)
    rec = _mixes(p) + 1
    nw = max(1, p.get("THREADS", 256) // WAVE)
    elems = scratch_elems(p) if p.get("HIDDEN") else 0
    return {"vgpr": VGPR_BASE + VGPR_PER_REC * rec,
            "lds_bytes": 4 * nw * (rec + 1) * p["WIDTH"], "scratch_bytes": 4 * elems, "threads": p.get("THREADS", 256),
            # NT column tasks, one owner, NT norm tasks (template.md "Structure")
            "tasks": 2 * nt + 1, "column_tasks": nt,
            "scratch": [{"name": SCRATCH_NAME, "dtype": "u32", "elems": elems}]}


def _tasks(params):
    return 2 * (int(params["HIDDEN"]) // TILE_COLS) + 1


def skeleton_ports(params):
    """The ports as a layer skeleton tiles them (skeleton_spec.default_unit for these shapes): a ``[rows, H]``
    port moves 16 columns (all rows) at a time; a ``[rows, n, *]`` port one stream (all rows). The owner task
    publishes every tile of the new streams / post mix / comb (once, after the column tasks' flags); norm
    task ``t`` publishes the 16-column tile ``t`` of the normed row. Column task ``t`` waits for x tile ``t``,
    the owner for all of x, every task for all of the streams and both input mixes."""
    H, n = int(params["HIDDEN"]), int(params["HC"])
    cols = {"dim": 1, "size": TILE_COLS}
    stream = {"dim": 1, "size": 1}

    def port(handoff, out, unit, tiles):
        return {"unit": unit, "tiles": tiles, "kind": "handoff" if handoff else ("layer_output" if out else "layer_input")}

    ins = {params["X_PORT"]: port(params["X_HANDOFF"], False, cols, H // TILE_COLS),
           params["RES_PORT"]: port(params["RES_HANDOFF"], False, stream, n),
           params["POST_PORT"]: port(params["POST_HANDOFF"], False, stream, n),
           params["COMB_PORT"]: port(params["COMB_HANDOFF"], False, stream, n)}
    outs = {params["RESOUT_PORT"]: port(params["RESOUT_HANDOFF"], True, stream, n),
            params["POSTOUT_PORT"]: port(params["POSTOUT_HANDOFF"], True, stream, n),
            params["COMBOUT_PORT"]: port(params["COMBOUT_HANDOFF"], True, stream, n),
            params["OUT_PORT"]: port(params["OUT_HANDOFF"], True, cols, H // TILE_COLS)}
    return {"inputs": ins, "outputs": outs, "tasks": _tasks(params)}


ORDER = ("WIDTH", "HIDDEN", "HC", "ITERS", "RMS_EPS", "PRE_EPS", "SINK_EPS", "POST_MULT", "STORE_ROUND",
         "MIX_FROM", "FUSED_NORM", "NORM_EPS", "NORM_VAR", "NORM_FMT", "NORM_WEIGHT_FMT", "FN_ROW_STRIDE",
         "X_PORT", "RES_PORT", "POST_PORT", "COMB_PORT", "RESOUT_PORT", "POSTOUT_PORT", "COMBOUT_PORT", "OUT_PORT",
         "X_HANDOFF", "RES_HANDOFF", "POST_HANDOFF", "COMB_HANDOFF", "RESOUT_HANDOFF", "POSTOUT_HANDOFF",
         "COMBOUT_HANDOFF", "OUT_HANDOFF", "FN_PATH", "BASE_PATH", "SCALE_PATH", "NORM_PATH", "THREADS")
NOTES = {
    "WIDTH": "rows per call; one build per width",
    "HIDDEN": "row length H of x, of every stream and of the normed row (a multiple of 16)",
    "HC": "streams n; mixes M = 2 n + n * n",
    "ITERS": "Sinkhorn iterations (>= 1)",
    "RMS_EPS": "eps of the mixes' RMS over the n * H stream values",
    "PRE_EPS": "added to sigmoid() of the pre mixes",
    "SINK_EPS": "Sinkhorn eps (after the softmax and in every normalisation)",
    "POST_MULT": "multiplier of sigmoid() of the post mixes",
    "STORE_ROUND": 'bf16 stores: "rne" (to nearest even) or "trunc" (toward zero)',
    "MIX_FROM": 'the mixes read the fp32 new stream ("unrounded") or the stored bf16 one ("stored")',
    "FUSED_NORM": "an RMSNorm of the collapsed row is folded into the stage",
    "NORM_EPS": "its variance epsilon (FUSED_NORM)",
    "NORM_VAR": 'its variance over the fp32 collapse ("exact") or the stored one ("rounded")',
    "NORM_FMT": '"bf16": round lay * inv to bf16 (to nearest) before the weight; "" = fp32',
    "NORM_WEIGHT_FMT": 'the norm weight\'s element type ("" without FUSED_NORM)',
    "FN_ROW_STRIDE": "elements between rows of the mixing projection fn [M, n * H] (columns contiguous)",
    "X_PORT": "branch output port name [rows, H] bf16",
    "RES_PORT": "streams input port name [rows, n, H] bf16",
    "POST_PORT": "post mix input port name [rows, n, 1] fp32",
    "COMB_PORT": "comb input port name [rows, n, n] fp32",
    "RESOUT_PORT": "new streams output port name [rows, n, H] bf16",
    "POSTOUT_PORT": "new post mix output port name [rows, n, 1] fp32",
    "COMBOUT_PORT": "new comb output port name [rows, n, n] fp32",
    "OUT_PORT": "normed (or collapsed) row output port name [rows, H] bf16",
    "X_HANDOFF": "X_PORT is a hand-off port (wait + sc1 loads)",
    "RES_HANDOFF": "RES_PORT is a hand-off port",
    "POST_HANDOFF": "POST_PORT is a hand-off port",
    "COMB_HANDOFF": "COMB_PORT is a hand-off port",
    "RESOUT_HANDOFF": "RESOUT_PORT is a hand-off port (sc1 stores + publish)",
    "POSTOUT_HANDOFF": "POSTOUT_PORT is a hand-off port",
    "COMBOUT_HANDOFF": "COMBOUT_PORT is a hand-off port",
    "OUT_HANDOFF": "OUT_PORT is a hand-off port",
    "FN_PATH": "attribute path of fn [M, n * H] fp32 on the framework layer",
    "BASE_PATH": "attribute path of base [M] fp32",
    "SCALE_PATH": "attribute path of scale [3] fp32",
    "NORM_PATH": 'attribute path of the norm weight [H] ("" without FUSED_NORM)',
    "THREADS": "threads per block, from the skeleton",
    "POST_ORDER": 'new stream fp32 order: "s0_first" = fma(x, post, rnd(res0 * comb0)), then fma (rendered only when on)',
    "COLLAPSE_ORDER": 'collapse fp32 order: "aiter_dpp4" = fma(s0,pre0,rnd(s1 pre1)) + fma(s2,pre2,rnd(s3 pre3)) (when on)',
}


def render(params):
    """The parameter block of ``stage_hc_stream.py`` for ``params``. The W8 order switches (:data:`SWITCH_ORDER`)
    follow only when they are in ``params`` (on): a stage without them renders the block it rendered before W8."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    for k in ORDER + tuple(k for k in SWITCH_ORDER if k in params):
        lines.append(f"{k} = {params[k]!r}".ljust(32) + f"# {NOTES[k]}")
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def fill(src, params, *, device_fn=None):
    """``stage_hc_stream.py``'s source with the parameter block replaced, the ``port_*`` arguments and io port
    literals renamed to the stage's port names (the fused kernel passes ports by name, and the gate wants
    every io call to name a real port), and -- with ``device_fn`` -- the device function renamed to the
    stage's own name."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    for arg, key in PORT_ARGS.items():
        if params.get(key):
            out = re.sub(rf"\b{arg}\b", params[key], out)
    if device_fn and device_fn != "stage_hc_stream":
        out = re.sub(r"\bstage_hc_stream\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_hc_stream.py")) as fh:
        return fh.read()


# fit-params (V2, contract_stage.py fit-params): the values each numerics switch of this template may take,
# framework-agnostic -- only values the template implements (derive still decides per stage, and rejects e.g. an
# fp8 format of another arch). Keys are op_params keys; "@allreduce.round" is the stage's stages.json
# ``allreduce.round`` (op_spec.allreduce.round). Structural facts read off the deployment (strides, block sizes,
# head counts, weight / cache formats, eps, scales) are never candidates. A declaration only: nothing in this
# module reads it.
CANDIDATES = {
    "store_round": STORE_ROUNDS,
    "mix_from": MIX_FROMS,
    "norm_var": NORM_VARS,
    "norm_fmt": NORM_FMTS,
    # W8 (U3): optional keys; fit-params varies a key only when the stage's op_params holds it ("" = not modelled,
    # the semantics of an absent key: a Contract opts in by stating "post_order": "" / "collapse_order": "").
    "post_order": POST_ORDERS,
    "collapse_order": COLLAPSE_ORDERS,
}
