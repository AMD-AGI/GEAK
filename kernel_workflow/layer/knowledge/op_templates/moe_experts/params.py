"""Template parameters of ``moe_experts``, derived from a stage's ``op_spec.json``.

``derive(op_spec, op_params, gfx=...)`` returns ``{"ok", "params", "reasons", "estimate"}``:

- shapes and port names come from ``op_spec``: a ``[rows, hidden]`` bf16 input (the normed rows), an
  int32 ``[rows, k]`` expert-id input and an fp32 or bf16 ``[rows, k]`` routing-weight input (told apart
  by dtype and shape), one ``[rows, hidden]`` output; the weights are ``op_spec.weights`` in the order
  w13, w13 scale, w2, w2 scale (bf16 weights: w13, w2; then the w13 and w2 biases with ``bias_fmt``);
  port kinds come from ``op_spec.skeleton``;
- the expert arithmetic comes from ``op_params``, a statement about the **backend** (the key names
  are those of ``knowledge/backends/vllm/aiter_w4a16_moe.json``, ``aiter_fp8_block_moe.json`` and
  ``unquantized_moe.json``): weight format (mxfp4, the arch's fp8 with block scales, or bf16), its
  group / block and scale format, the element strides of the weight tensors as the framework holds
  them and an optional tile shuffle, the gate / up row order, the activation (alpha, clamp limit,
  ``+1`` residual, and which of its inputs / outputs are rounded to bf16), whether the GEMM inputs
  are quantised to fp8 per token group, the expert biases, the formats the intermediate and the
  per-expert rows are stored in, where the routing weight is applied and the combine / output
  formats, plus the expert count and the per-rank intermediate size. Every one of them changes the
  output, so a missing one is a rejection, not a guess.

Which keys are required depends on the weight format (``CONDITIONAL_REQUIRED``, ``required_for``):
the scale keys only exist for quantised weights, the activation-quant keys only when ``act_q`` is on.

``ok`` false means the stage is outside the template (``reasons`` says why) and the author writes the
stage from scratch; nothing here falls back to an approximation.
"""

from __future__ import annotations

import ast
import os
import re

WAVE = 64
TILE_COLS = 16
W_GROUP = 32                    # k values per lane step: one mxfp4 scale group = one 16-byte load
LDS_LIMIT = 65536
MAX_TOPK = 64
# Upper bounds, not models (template.md): EXPERTS_PER_PASS accumulators, the weight words of one
# 32-value group per row slot (4 for mxfp4, 8 for fp8, 16 for bf16), the 32 x values and the decode
# temporaries per lane, plus addressing. Measured on the bench shapes' ISA (template.md, Resources).
VGPR_EST = {"mxfp4": 200, "fp8": 320, "bf16": 192}
# V13: the in-place pre-expert norm keeps its row pieces and norm weights live next to GEMM1's state:
# the bf16 bench shape with a pre norm (H 4096) measured 326 VGPRs on gfx942 vs 166 - 174 without.
PRE_NORM_VGPR = 160
# OT-B1: the W4A4 path's VGPRs on gfx942 (gate / probe ISA, <dev>/op_tpl_dev_v3/B1B4/isa_probe): plain strides with
# the activation quant 207 - 212; with the tiled weights / swizzled scales the allocation is erratic across
# switches (150 - 429, AGPR-assisted, no scratch), so the estimate is the largest measured.
VGPR_EST_MX_ACTQ = 224
VGPR_EST_MX_TILED = 432

# The arch's fp8 (what cvt_f32_fp8 decodes): FNUZ on gfx942, OCP e4m3 on gfx950.
ARCH_FP8 = {"gfx942": "fp8_e4m3fnuz", "gfx950": "fp8_e4m3"}
FP8_FMTS = ("fp8_e4m3fnuz", "fp8_e4m3")
W_FMTS = ("mxfp4",) + FP8_FMTS + ("bf16",)
SCALE_FMTS = ("e8m0", "fp32")
SCALE_SWIZZLES = ("",)
GATE_UPS = ("interleaved", "concat")
# situ (V14): vLLM's MoEActivation.SITU -- beta tanh(g / beta) sigmoid(g) times linear_beta tanh(u /
# linear_beta) (u when linear_beta is None), activation.py SituAndMul / csrc situ_and_mul.
ACTS = ("silu", "swigluoai", "situ")
ACCS = ("fp32",)
BIAS_FMTS = ("", "fp32")
INTER_FMTS = ("bf16", "")
GU_FMTS = ("", "bf16")
GATE_ACT_FMTS = ("", "bf16")
ACT_OPS = ("div", "mul_recip")
GAMMA_ATS = ("gemm2_out", "post_norm")
EXPERT_OUT_FMTS = ("bf16", "")
# V13 (2026-11-14): optional norms around the experts and (V9) an addend after the combine.
# pre_norm: the experts' input is RMSNorm(x) (one norm of the row, the same weight for every pick:
# a per-route expansion of it is a copy), rounded to bf16 before GEMM1.
# post_norm: each pick's expert row (rounded to EXPERT_OUT_FMT) is RMS-normalised on its own and the
# routing weight multiplies the normalised row (GAMMA_AT "post_norm"), then the k rows are summed in fp32.
NORMS = ("", "rms")
NORM_W_FMTS = ("bf16", "fp32")
NORM_KEYS = ("eps", "gain", "w_first", "w_fmt")
# addend: a [rows, hidden] bf16 input added to the output in bf16 after OUT_SCALE (vLLM's
# shared_output + fused_output in the model dtype).
ADDENDS = ("", "bf16")
# Optional switches: absent means the backend does not have the step (every table written before V13
# states that by omission); their render values when off are in OFF_VALUES (OUT_SCALE 1.0 = no scale).
OPTIONAL = ("pre_norm", "post_norm", "out_scale", "addend")
# OT-B1 / B4 optional switches (absent = off; see MX_ACT_Q / SHARED_FUSIONS): act_q for mxfp4 weights, and the
# fused shared experts. Their parameters (ORDER_B) are added to ``params`` only when the switch is on, and
# ``render`` writes only those present, so the derive and the parameter block of every shape without them are
# unchanged.
OPTIONAL_B = ("act_q", "shared_fusion")
ORDER_B = ("ACT_SCALE_ROUND", "SHARED", "SHARED_ID0", "SHARED_SCORE", "AR_ORDER")
OFF_VALUES = {"OUT_SCALE": [1.0], "AR": [False], "AR_ROUND": [""]}
# A tp > 1 stage with an in-kernel all-reduce (stages.json allreduce): how the deployed all-reduce rounds its fp32
# sum of the ranks' bf16 partials (the tp_all_reduce table's ar_round), as the linear template.
AR_ROUNDS = ("rne", "trunc")
# W8: the fp32 order of that sum (stages.json allreduce.order; absent = "exact", the float64 sum of the reference,
# built as rank_asc), as the linear template: "rank_asc" | "self_first" | "owner_first" or a size bucket resolved
# per build width. Rendered (AR_ORDER, ORDER_B) only when a non-exact order is stated.
AR_ORDER_KEY = "@allreduce.order"
AR_ORDERS = ("exact", "rank_asc", "self_first", "owner_first")
AR_PACK_BYTES = 16
# OT-A3 (2026-11-18): an addend at tp > 1. "partial": the addend is this rank's un-reduced partial (a
# row-parallel shared-expert output) added to the rank's bf16 routed partial before the TP all-reduce, so the
# all-reduce sums (routed + shared) once -- the only form one stage can compute. The key is required whenever
# a tp > 1 stage has an addend (derive refuses without it); it adds no parameter (AR and ADDEND together are
# that form), so a tp = 1 stage ignores it.
ADDEND_ATS = ("partial",)
# OT-A3: the roundings of the gate / up GEMM outputs and of silu(g) are backend facts for mxfp4 weights too
# ('' = kept in fp32, as a fused kernel does; 'bf16' = stored, as an unfused kernel's first GEMM does). Like
# the fp8 / bf16 formats, every mxfp4 table states them: a missing one is a refusal, never fp32 by omission
# (the gate cannot tell them apart: one bf16 ulp of the GEMM-1 output is far under the stage tol).
MX_ROUNDINGS = ("gu_fmt", "gate_act_fmt")
ADDEND_ONLY = "# addend-only"
COMBINE_FMTS = ("fp32", "bf16")
OUT_FMTS = ("bf16",)
# OT-B1 (2026-11-18): W4A4 -- mxfp4 weights with both GEMM inputs quantised to mxfp4 at run time (x before
# GEMM1, the intermediate before GEMM2): per 32 values one e8m0 scale (a power of two) from the group amax
# (floored at act_eps), then x / scale rounded to e2m1 (round to nearest even, saturating at +-6). The scale
# rule is a backend fact (act_scale_round): "rceil" = 2^ceil(log2(amax op 6)) (op: act_scale_op, "div" =
# amax / 6, "mul_recip" = amax * fp32(1/6)), "floor" = 2^floor(log2(amax / 4)) (values over 6 saturate).
# Optional for mxfp4 weights (absent = the activations stay bf16, w4a16: every mxfp4 table written before
# B1); with act_q "mxfp4" its keys (REQUIRED_ACT_Q_MX) are required. act_q_op: the quotient by a power-of-two
# scale is exact either way (both values are accepted and give the same codes); act_scale_op under "rceil":
# amax / 6 and amax * fp32(1/6) take the same power of two on every fp32 amax (checked exhaustively over whole
# binades, <dev>/op_tpl_dev_v3/B1B4/check_op_model.py), so both are accepted; "floor" multiplies by 1/4.
MX_ACT_Q = "mxfp4"
MX_ACT_GROUP = 32
FP4_MAX = 6.0
ACT_SCALE_ROUNDS = ("rceil", "floor")
# The mxfp4 weight tile shuffle (aiter shuffle_weight(layout=(16, 16)) on the packed bytes): w_tile {n, k} with
# k in BYTES (the mxfp4 strides are byte strides): tiles of n rows x 32 bytes, each tile's two 16-byte pieces
# (one 32-value scale group each) stored piece-major, the n rows' pieces one after the other.
MX_TILE_K = 32
# The e8m0 scale tile (aiter shuffle_scale / e8m0_shuffle): the scales of all experts as one [E * N, Kp] byte
# matrix (Kp = K / 32 padded to 8, the scale strides' n stride), stored in tiles of 32 rows x 8 groups,
# tile-row-major, each tile in the order (group % 4, row % 16, (group % 8) / 4, (row % 32) / 16).
MX_SCALE_TILE = {"n": 32, "k": 8}
# OT-B4 (2026-11-18): shared experts fused into the routed experts. shared_fusion "appended": the backend
# appends the shared expert(s) to the expert weight tensors (same format, same per-rank intermediate size) and
# routes every row to them as extra picks after its k routed picks, with a constant routing weight
# (shared_score): vLLM's AITER fused shared experts (VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS). They go
# through the same kernel and the same roundings as a routed pick and are added in the same top-k sum.
# Optional (absent = no shared expert in the stage); "" or "appended".
SHARED_FUSIONS = ("", "appended")
REQUIRED_SHARED = ("shared_experts", "shared_id0", "shared_score")
REQUIRED_ACT_Q_MX = ("act_group", "act_scale_op", "act_q_op", "act_eps", "act_scale_round", "w_tile")
STRIDE_KEYS = ("w13_strides", "w13_scale_strides", "w2_strides", "w2_scale_strides")
ESIZE = {"mxfp4": 0.5, "fp8_e4m3fnuz": 1, "fp8_e4m3": 1, "bf16": 2}

# Always required.
REQUIRED = ("n_experts", "inter", "w_fmt", "w13_strides", "w2_strides", "gate_up", "act", "act_alpha",
            "act_limit", "act_residual", "acc", "bias_fmt", "inter_fmt", "gamma_at", "expert_out_fmt",
            "combine_fmt", "out_fmt")
REQUIRED_MX = ("w_group", "scale_fmt", "scale_swizzle", "w13_scale_strides", "w2_scale_strides") + MX_ROUNDINGS
REQUIRED_FP8 = ("w_block", "scale_fmt", "w13_scale_strides", "w2_scale_strides", "w_tile", "act_q", "gu_fmt",
                "gate_act_fmt")
REQUIRED_BF16 = ("w_tile", "gu_fmt", "gate_act_fmt")
REQUIRED_ACT_Q = ("act_group", "act_scale_op", "act_q_op", "act_eps")
# {switch: {value: keys required when op_params[switch] == value}} (backend_table.validate reads it).
CONDITIONAL_REQUIRED = {
    "w_fmt": dict({"mxfp4": list(REQUIRED_MX), "bf16": list(REQUIRED_BF16)},
                  **{f: list(REQUIRED_FP8) for f in FP8_FMTS}),
    "act_q": dict({f: list(REQUIRED_ACT_Q) for f in FP8_FMTS}, **{MX_ACT_Q: list(REQUIRED_ACT_Q_MX)}),
    # OT-B4: the appended shared experts' count, first expert id and constant routing weight
    "shared_fusion": {"appended": list(REQUIRED_SHARED)},
    "pre_norm":{"rms": [f"pre_norm_{k}" for k in NORM_KEYS]},
    "post_norm": {"rms": [f"post_norm_{k}" for k in NORM_KEYS]},
    # V14: SiTU's beta and linear_beta (FusedMoEConfig activation_situ_beta / _linear_beta; the
    # linear beta may be None = up not clipped, but the key must be stated).
    "act": {"situ": ["act_beta", "act_linear_beta"]},
}
# Template argument -> parameter holding the stage's port name; ``fill`` renames the arguments.
PORT_ARGS = {"port_x": "X_PORT", "port_ids": "ID_PORT", "port_wts": "WT_PORT", "port_out": "OUT_PORT",
             "port_add": "ADD_PORT"}

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)


def required_for(op_params):
    """Every key ``op_params`` must hold: :data:`REQUIRED` plus the keys its switches make required."""
    keys = list(REQUIRED)
    changed = True
    while changed:
        changed = False
        for switch, by_value in CONDITIONAL_REQUIRED.items():
            for k in by_value.get((op_params or {}).get(switch) or "", []):
                if k not in keys:
                    keys.append(k)
                    changed = True
    return tuple(keys)


def _dims(shape):
    """``"[w, 4096]"`` -> ``["w", 4096]``; unparseable entries stay strings."""
    out = []
    for p in str(shape).strip("[] ").split(","):
        p = p.strip()
        out.append(int(p) if re.fullmatch(r"\d+", p) else p)
    return out


def _kind(op_spec, part, port):
    """``handoff`` / ``layer_input`` / ``layer_output`` of ``port``: the skeleton's word, else the
    op_spec port's own ``kind``, else hand-off (the stricter contract)."""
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


def lanes_per_row(groups):
    """Lanes that split one row's k: the smallest power of 2 covering its groups, at most a wave."""
    lk = 1
    while lk < min(int(groups), WAVE):
        lk *= 2
    return lk


def slice_of(p):
    """Intermediate columns one task owns: one 32-value group, or one activation-quant group (the
    second GEMM's input is quantised per group, so a task needs the whole group to scale it)."""
    return int(p["ACT_GROUP"]) if p.get("ACT_Q") else W_GROUP


def ar_order_of(value, nbytes, numel, rows):
    """The base order (AR_ORDERS) ``value`` -- a string or a size bucket ``{"bytes<=N" | "numel<=N" | "<=N" (rows):
    order, ..., "else": order}`` (one unit, thresholds strictly increasing, ``else`` required) -- gives an
    all-reduce of that size; ValueError when malformed. The same rules as ref_stage_lib.parse_order /
    resolve_order (the template does not import the scripts)."""
    if isinstance(value, str):
        if value not in AR_ORDERS:
            raise ValueError(f"{value!r} is not one of {AR_ORDERS}")
        return value
    if not isinstance(value, dict) or "else" not in value:
        raise ValueError(f"{value!r}: an order string or a size bucket with 'else'")
    unit, last, pick = None, None, None
    for k, v in value.items():
        if v not in AR_ORDERS:
            raise ValueError(f"bucket {k!r}: {v!r} is not one of {AR_ORDERS}")
        if k == "else":
            continue
        m = re.fullmatch(r"\s*(bytes|numel|rows)?\s*(<=|<)\s*(\d+)\s*", str(k))
        if not m:
            raise ValueError(f"bucket key {k!r}")
        u, inc, n = m.group(1) or "rows", m.group(2) == "<=", int(m.group(3))
        if unit is not None and u != unit:
            raise ValueError(f"bucket {value!r} mixes units")
        if last is not None and (n, inc) <= last:
            raise ValueError(f"bucket {value!r}: thresholds not strictly increasing")
        unit, last = u, (n, inc)
        size = {"bytes": nbytes, "numel": numel, "rows": rows}[u]
        if pick is None and (size < n or (inc and size == n)):
            pick = v
    if unit is None:
        raise ValueError(f"bucket {value!r} has only 'else'")
    return pick if pick is not None else value["else"]


def _ar_order(p, op_spec, tp, nbytes, reasons):
    """W8: ``p["AR_ORDER"]`` from op_spec ``allreduce.order`` for this build (one build per WIDTH, so a size bucket
    resolves here): absent or ``exact`` -> no AR_ORDER (the launcher's rank order, the block of every stage before
    W8 unchanged); a value the launcher cannot build -> a refusal (never a silent default)."""
    ar = op_spec.get("allreduce") if isinstance(op_spec.get("allreduce"), dict) else {}
    if "order" not in ar:
        return
    try:
        order = ar_order_of(ar["order"], nbytes, nbytes // 2, int(p["WIDTH"]))
    except ValueError as e:
        reasons.append(f"op_spec allreduce.order {ar['order']!r}: {e}")
        return
    if order == "exact":
        return
    if tp <= 1:
        reasons.append(f"op_spec allreduce.order {ar['order']!r} on a tp {tp} stage: there is no all-reduce")
        return
    if order == "owner_first" and (nbytes // 2) % (AR_PACK_BYTES // 2):
        reasons.append(f"allreduce.order 'owner_first' needs whole {AR_PACK_BYTES}-byte packs: {nbytes // 2} "
                       "elements are not a multiple of 8")
        return
    p["AR_ORDER"] = order


def lds_bytes(p):
    """x row (bf16) + one slice's fp32 intermediates + two flags (padded to 16), and with ``ACT_Q``
    the x row's group scales and the slice's scale (padded to 16) -- the stage module's
    ``LDS_BYTES``."""
    b = 2 * p["HIDDEN"] + 4 * slice_of(p) + 16
    if p.get("ACT_Q"):
        b += 4 * (p["HIDDEN"] // int(p["ACT_GROUP"])) + 16
    if p.get("PRE_NORM") or p.get("POST_NORM"):
        b += RED_BYTES
    return b


# A norm's block-wide sum of squares: one fp32 per wave (up to 16 waves).
RED_BYTES = 64


def picks(p):
    """Picks per row: the k routed ones, plus the appended shared experts (OT-B4)."""
    return p["TOPK"] + int(p.get("SHARED") or 0)


def tasks(p):
    """One task per (row, pick, slice of the intermediate)."""
    return p["WIDTH"] * picks(p) * (p["INTER"] // slice_of(p))


def _fail(reasons, p=None):
    return {"ok": False, "params": p or {}, "reasons": reasons, "estimate": {}}


def _strides(v, key, reasons):
    if not isinstance(v, dict) or set(v) != {"e", "k", "n"}:
        reasons.append(f"{key} {v!r} is not {{'e', 'k', 'n'}} element strides")
        return (0, 0, 0)
    try:
        s = tuple(int(v[c]) for c in "ekn")
    except (TypeError, ValueError):
        reasons.append(f"{key} {v!r} is not integer strides")
        return (0, 0, 0)
    if min(s) <= 0:
        reasons.append(f"{key} {v!r} has a non-positive stride")
    return s


def _int_dict(v, keys):
    return isinstance(v, dict) and set(v) == set(keys) and all(isinstance(v[k], int) for k in keys)


def derive(op_spec, op_params, *, gfx="gfx942", width=None):
    reasons, p = [], {}
    ins, outs = op_spec.get("inputs") or [], op_spec.get("outputs") or []
    ids = [i for i in ins if (i.get("dtype") or "") == "int32"]
    rows = [i for i in ins if (i.get("dtype") or "") == "bf16" and i not in ids]
    wts = [i for i in ins if (i.get("dtype") or "") in ("fp32", "bf16") and i not in ids]
    xs = [i for i in rows if len(ids) == 1 and _dims(i.get("shape")) != _dims(ids[0].get("shape"))]
    wts = [i for i in wts if i not in xs]
    addend = (op_params or {}).get("addend") or ""
    n_rows_in = 2 if addend else 1
    if len(ins) != 2 + n_rows_in or len(ids) != 1 or len(xs) != n_rows_in or len(wts) != 1 or len(outs) != 1:
        return _fail([f"ports {[(i.get('name'), i.get('dtype'), i.get('shape')) for i in ins]} -> "
                      f"{[o.get('name') for o in outs]} are not hidden rows + int32 expert ids + routing "
                      "weights" + (" + the [rows, hidden] bf16 addend" if addend else "") + " -> one output"])
    add = None
    if addend:
        # The addend is the input marked role "addend", else the second [rows, hidden] bf16 input.
        marked = [i for i in xs if i.get("role") == "addend"]
        add = marked[0] if len(marked) == 1 else xs[1]
        xs = [i for i in xs if i is not add]
    x, io_, wt, out = xs[0], ids[0], wts[0], outs[0]
    sx, si, sw, so = (_dims(q.get("shape", "")) for q in (x, io_, wt, out))
    if len(sx) != 2 or not isinstance(sx[1], int):
        return _fail([f"input shape {x.get('shape')} is not [rows, hidden] with a constant hidden"])
    if len(si) != 2 or not isinstance(si[1], int) or si != sw:
        return _fail([f"routing shapes {io_.get('shape')} / {wt.get('shape')} are not one [rows, k] "
                      "with a constant k"])
    if so != sx:
        return _fail([f"output shape {out.get('shape')} is not the input's {x.get('shape')}"])

    widths = [int(w) for w in op_spec.get("widths") or [1]]
    p["WIDTH"] = int(width if width is not None else widths[0])
    p["HIDDEN"], p["TOPK"] = sx[1], si[1]
    p["WT_FMT"] = wt["dtype"]

    missing = [k for k in required_for(op_params) if k not in op_params]
    if missing:
        reasons.append(f"op_params is missing {missing}: these are facts about the backend (read them "
                       "off the kernels op_spec.native_sources names, or knowledge/backends/); each one "
                       "changes the output, so the template refuses to default them")
        return _fail(reasons, p)

    wf = op_params["w_fmt"] or ""
    mx, fp8, bf16 = wf == "mxfp4", wf in FP8_FMTS, wf == "bf16"
    p["N_EXPERTS"], p["INTER"] = int(op_params["n_experts"]), int(op_params["inter"])
    for key, name, allowed in (("w_fmt", "W_FMT", W_FMTS), ("gate_up", "GATE_UP", GATE_UPS),
                               ("act", "ACT", ACTS), ("acc", "ACC", ACCS), ("bias_fmt", "BIAS_FMT", BIAS_FMTS),
                               ("inter_fmt", "INTER_FMT", INTER_FMTS), ("gamma_at", "GAMMA_AT", GAMMA_ATS),
                               ("expert_out_fmt", "EXPERT_OUT_FMT", EXPERT_OUT_FMTS),
                               ("combine_fmt", "COMBINE_FMT", COMBINE_FMTS), ("out_fmt", "OUT_FMT", OUT_FMTS)):
        v = op_params[key] or ""
        if v not in allowed:
            reasons.append(f"{key} {v!r} is not one of {allowed}")
        p[name] = v
    if fp8 and wf != ARCH_FP8.get(gfx):
        reasons.append(f"w_fmt {wf!r} is not {gfx}'s fp8 ({ARCH_FP8.get(gfx)}): the hardware convert this "
                       "template emits would decode it as the other format (on gfx942 the loaded format is "
                       "e4m3fnuz, not the checkpoint's e4m3fn)")

    # Scales: e8m0 per 32 k (mxfp4), fp32 per (n, k) block (fp8), none (bf16).
    p["SCALE_FMT"] = (op_params["scale_fmt"] or "") if not bf16 else ""
    p["SCALE_SWIZZLE"] = (op_params["scale_swizzle"] or "") if mx else ""
    if mx:
        if p["SCALE_FMT"] != "e8m0":
            reasons.append(f"scale_fmt {p['SCALE_FMT']!r} is not one of {('e8m0',)} for mxfp4 weights")
        if p["SCALE_SWIZZLE"] == MX_SCALE_TILE:
            # OT-B1: the e8m0 scale tile (32 rows x 8 groups), as (rows, groups)
            p["SCALE_SWIZZLE"] = (MX_SCALE_TILE["n"], MX_SCALE_TILE["k"])
        elif p["SCALE_SWIZZLE"] not in SCALE_SWIZZLES:
            reasons.append(f"scale_swizzle {p['SCALE_SWIZZLE']!r} is not one of {SCALE_SWIZZLES} or the e8m0 scale "
                           f"tile {MX_SCALE_TILE}")
        if int(op_params["w_group"] or 0) != W_GROUP:
            reasons.append(f"w_group {op_params['w_group']!r} is not {W_GROUP}: one scale per 16-byte load")
    elif fp8 and p["SCALE_FMT"] != "fp32":
        reasons.append(f"scale_fmt {p['SCALE_FMT']!r} is not one of {('fp32',)} for block-scaled fp8 weights")
    p["W_BLOCK_N"], p["W_BLOCK_K"] = 0, 0
    if fp8:
        blk = op_params["w_block"]
        if not _int_dict(blk, ("n", "k")) or blk["n"] <= 0 or blk["k"] <= 0:
            reasons.append(f"w_block {blk!r} is not {{n, k}} of positive ints")
        else:
            p["W_BLOCK_N"], p["W_BLOCK_K"] = int(blk["n"]), int(blk["k"])
            if p["W_BLOCK_K"] % W_GROUP:
                reasons.append(f"w_block k {p['W_BLOCK_K']} is not a multiple of {W_GROUP}: a lane's "
                               f"{W_GROUP}-value group must share one block scale")

    # Tile shuffle of fp8 / bf16 weights: {} (plain strides) or {n, k}: N in tiles of n rows, K in
    # tiles of k values, each tile stored as k / v vectors of v = 16 bytes / element, row-interleaved.
    p["W_TILE_N"] = 0
    if fp8 or bf16:
        tile = op_params["w_tile"]
        if tile in ({}, None):
            pass
        elif not _int_dict(tile, ("n", "k")):
            reasons.append(f"w_tile {tile!r} is not {{}} or {{n, k}} of ints")
        elif tile["k"] != W_GROUP or tile["n"] < 1 or tile["n"] & (tile["n"] - 1):
            reasons.append(f"w_tile {tile!r}: this template reads tiles of k = {W_GROUP} (one lane group) and "
                           "a power-of-two n")
        else:
            p["W_TILE_N"] = int(tile["n"])
    elif mx and op_params.get("w_tile") not in ({}, None):
        # OT-B1: mxfp4 bytes shuffled in (n x 32-byte) tiles (k in bytes: the mxfp4 strides are byte strides)
        tile = op_params["w_tile"]
        if not _int_dict(tile, ("n", "k")) or tile["k"] != MX_TILE_K or tile["n"] < 1 or tile["n"] & (tile["n"] - 1):
            reasons.append(f"w_tile {tile!r}: mxfp4 tiles are {{n, k}} with k = {MX_TILE_K} bytes (two 16-byte "
                           "scale groups) and a power-of-two n")
        else:
            p["W_TILE_N"] = int(tile["n"])

    # The activation and the roundings around it.
    # required for every weight format (REQUIRED_MX / _FP8 / _BF16): checked missing above
    p["GU_FMT"], p["GATE_ACT_FMT"] = op_params["gu_fmt"] or "", op_params["gate_act_fmt"] or ""
    for key, name, allowed in (("gu_fmt", "GU_FMT", GU_FMTS), ("gate_act_fmt", "GATE_ACT_FMT", GATE_ACT_FMTS)):
        if p[name] not in allowed:
            reasons.append(f"{key} {p[name]!r} is not one of {allowed}")
    p["ACT_ALPHA"] = float(op_params["act_alpha"])
    lim = op_params["act_limit"]
    p["ACT_LIMIT"] = None if lim is None else float(lim)
    p["ACT_RESIDUAL"] = bool(op_params["act_residual"])
    if p["ACT_ALPHA"] <= 0:
        reasons.append(f"act_alpha {p['ACT_ALPHA']} is not positive")
    if p["ACT_LIMIT"] is not None and p["ACT_LIMIT"] <= 0:
        reasons.append(f"act_limit {p['ACT_LIMIT']} is not positive")
    p["ACT_BETA"], p["ACT_LBETA"] = 0.0, 0.0
    if p["ACT"] == "situ":
        if p["ACT_ALPHA"] != 1.0 or p["ACT_LIMIT"] is not None or p["ACT_RESIDUAL"]:
            reasons.append("act 'situ' with act_alpha != 1, a clamp limit or a +1 residual: SiTU has none of them")
        b, lb = op_params["act_beta"], op_params["act_linear_beta"]
        if not isinstance(b, (int, float)) or isinstance(b, bool) or b <= 0:
            reasons.append(f"act_beta {b!r} is not a positive number (SiTU's beta divides the gate)")
        else:
            p["ACT_BETA"] = float(b)
        if lb is not None and (not isinstance(lb, (int, float)) or isinstance(lb, bool) or lb <= 0):
            reasons.append(f"act_linear_beta {lb!r} is not None or a positive number (None: up not clipped)")
        elif lb is not None:
            p["ACT_LBETA"] = float(lb)
    if p["GATE_ACT_FMT"] and (p["ACT"] != "silu" or p["ACT_LIMIT"] is not None or p["ACT_RESIDUAL"]):
        reasons.append("gate_act_fmt with a clamp limit or a +1 residual: only the plain silu(g) * u path "
                       "with a rounded silu(g) is read")
    if (out.get("dtype") or "") != p["OUT_FMT"]:
        reasons.append(f"output {out['name']} is {out.get('dtype')}, out_fmt is {p['OUT_FMT']!r}")

    # Activation quant of both GEMM inputs (fp8 weights only).
    p["ACT_Q"], p["ACT_GROUP"], p["ACT_SCALE_OP"], p["ACT_Q_OP"], p["ACT_EPS"] = "", 0, "", "", 0.0
    if fp8:
        aq = op_params["act_q"] or ""
        if aq and aq != ARCH_FP8.get(gfx):
            reasons.append(f"act_q {aq!r} is not '' or {gfx}'s fp8 ({ARCH_FP8.get(gfx)})")
        if aq:
            p["ACT_Q"] = aq
            p["ACT_GROUP"] = int(op_params["act_group"] or 0)
            p["ACT_SCALE_OP"], p["ACT_Q_OP"] = op_params["act_scale_op"] or "", op_params["act_q_op"] or ""
            p["ACT_EPS"] = float(op_params["act_eps"] or 0.0)
            for key in ("ACT_SCALE_OP", "ACT_Q_OP"):
                if p[key] not in ACT_OPS:
                    reasons.append(f"{key.lower()} {p[key]!r} is not one of {ACT_OPS}")
            g = p["ACT_GROUP"]
            if g < WAVE or g % WAVE or g > 8 * WAVE or (g // WAVE) & (g // WAVE - 1):
                reasons.append(f"act_group {g} is not 64 x 1, 2, 4 or 8: a wave quantises one group, "
                               "each lane a power of two of its values")
            elif p["HIDDEN"] % g or p["INTER"] % g:
                reasons.append(f"act_group {g} does not divide hidden {p['HIDDEN']} and inter {p['INTER']}")
            if p["ACT_EPS"] < 0:
                reasons.append(f"act_eps {p['ACT_EPS']} is negative")
    else:
        aq = (op_params or {}).get("act_q") or ""
        if aq and (not mx or aq != MX_ACT_Q):
            reasons.append(f"act_q {aq!r} with {wf!r} weights: only {MX_ACT_Q!r} (W4A4) is read for mxfp4 weights, "
                           "and bf16 weights take no activation quant")
        elif aq:
            # OT-B1: W4A4 -- x and the intermediate quantised to mxfp4 per 32 (REQUIRED_ACT_Q_MX checked above)
            p["ACT_Q"] = aq
            p["ACT_GROUP"] = int(op_params["act_group"] or 0)
            p["ACT_SCALE_OP"], p["ACT_Q_OP"] = op_params["act_scale_op"] or "", op_params["act_q_op"] or ""
            p["ACT_EPS"] = float(op_params["act_eps"] or 0.0)
            p["ACT_SCALE_ROUND"] = op_params["act_scale_round"] or ""
            for key in ("ACT_SCALE_OP", "ACT_Q_OP"):
                if p[key] not in ACT_OPS:
                    reasons.append(f"{key.lower()} {p[key]!r} is not one of {ACT_OPS}")
            if p["ACT_SCALE_ROUND"] not in ACT_SCALE_ROUNDS:
                reasons.append(f"act_scale_round {p['ACT_SCALE_ROUND']!r} is not one of {ACT_SCALE_ROUNDS}")
            if p["ACT_GROUP"] != MX_ACT_GROUP:
                reasons.append(f"act_group {p['ACT_GROUP']} is not {MX_ACT_GROUP}: an mxfp4 activation has one e8m0 "
                               "scale per 32 values")
            if not p["ACT_EPS"] > 0:
                reasons.append(f"act_eps {p['ACT_EPS']} is not positive: an all-zero group would take the scale 0 "
                               "(the e8m0 scale is a power of two of the floored amax)")

    # V13: the norms around the experts, the output scale and (V9) the addend.
    for side in ("pre", "post"):
        S = side.upper()
        v = op_params.get(f"{side}_norm") or ""
        p[f"{S}_NORM"] = v
        p[f"{S}_NORM_EPS"], p[f"{S}_NORM_GAIN"], p[f"{S}_NORM_W_FIRST"], p[f"{S}_NORM_W_FMT"] = 0.0, 0.0, False, ""
        if v not in NORMS:
            reasons.append(f"{side}_norm {v!r} is not one of {NORMS}")
            continue
        if not v:
            continue
        try:
            p[f"{S}_NORM_EPS"] = float(op_params[f"{side}_norm_eps"])
            p[f"{S}_NORM_GAIN"] = float(op_params[f"{side}_norm_gain"])
        except (TypeError, ValueError):
            reasons.append(f"{side}_norm_eps / {side}_norm_gain {op_params[f'{side}_norm_eps']!r} / "
                           f"{op_params[f'{side}_norm_gain']!r} are not numbers")
        if p[f"{S}_NORM_EPS"] < 0:
            reasons.append(f"{side}_norm_eps {p[f'{S}_NORM_EPS']} is negative")
        p[f"{S}_NORM_W_FIRST"] = bool(op_params[f"{side}_norm_w_first"])
        p[f"{S}_NORM_W_FMT"] = op_params[f"{side}_norm_w_fmt"] or ""
        if p[f"{S}_NORM_W_FMT"] not in NORM_W_FMTS:
            reasons.append(f"{side}_norm_w_fmt {p[f'{S}_NORM_W_FMT']!r} is not one of {NORM_W_FMTS} (a norm "
                           "without a weight is not read)")
    if p["POST_NORM"]:
        if p["GAMMA_AT"] != "post_norm":
            reasons.append(f"post_norm with gamma_at {p['GAMMA_AT']!r}: the routing weight multiplies the "
                           "normalised row (gamma_at 'post_norm')")
        if p["COMBINE_FMT"] != "fp32":
            reasons.append(f"post_norm with combine_fmt {p['COMBINE_FMT']!r}: the normalised, weighted rows are "
                           "summed in fp32")
    elif p["GAMMA_AT"] == "post_norm":
        reasons.append("gamma_at 'post_norm' without a post_norm")
    om = op_params.get("out_scale")
    try:
        p["OUT_SCALE"] = 1.0 if om is None else float(om)
    except (TypeError, ValueError):
        p["OUT_SCALE"] = 1.0
        reasons.append(f"out_scale {om!r} is not a number")
    if not (0.0 < p["OUT_SCALE"] < float("inf")):
        reasons.append(f"out_scale {p['OUT_SCALE']} is not a positive finite number")
    if p["OUT_SCALE"] != 1.0 and p["OUT_FMT"] != "bf16":
        reasons.append("out_scale is read only as an in-place multiply of the bf16 output")
    p["ADDEND"] = addend
    if addend not in ADDENDS:
        reasons.append(f"addend {addend!r} is not one of {ADDENDS}")
    p["ADD_PORT"], p["ADD_HANDOFF"] = "", False
    if add is not None:
        if _dims(add.get("shape")) != sx:
            reasons.append(f"addend {add['name']} shape {add.get('shape')} is not the input's {x.get('shape')}")
        p["ADD_PORT"] = add["name"]
        p["ADD_HANDOFF"] = _kind(op_spec, "inputs", add) == "handoff"

    # OT-B4: shared experts appended to the expert tensors, NS extra picks per row after the k routed ones
    sf = (op_params or {}).get("shared_fusion") or ""
    if sf not in SHARED_FUSIONS:
        reasons.append(f"shared_fusion {sf!r} is not one of {SHARED_FUSIONS} (shared experts held in tensors of "
                       "their own, or gated per token in the stage, are not read)")
    elif sf:
        ns, id0, sc = op_params["shared_experts"], op_params["shared_id0"], op_params["shared_score"]
        if not isinstance(ns, int) or isinstance(ns, bool) or ns < 1:
            reasons.append(f"shared_experts {ns!r} is not a positive int")
            ns = 0
        if not isinstance(id0, int) or isinstance(id0, bool) or id0 < 0 or id0 + ns > p["N_EXPERTS"]:
            reasons.append(f"shared_id0 {id0!r}: the appended experts id0 .. id0 + {ns} - 1 are not expert slots of "
                           f"the {p['N_EXPERTS']} the weight tensors hold")
            id0 = 0
        if not isinstance(sc, (int, float)) or isinstance(sc, bool) or not (0.0 < float(sc) < float("inf")):
            reasons.append(f"shared_score {sc!r} is not a positive finite number (a per-token shared gate is the "
                           "router's: it writes the shared picks into the routing ports)")
            sc = 1.0
        if p["POST_NORM"] or p["GAMMA_AT"] != "gemm2_out":
            reasons.append("shared_fusion with a post-expert norm / gamma_at other than gemm2_out: where an appended "
                           "shared expert sits relative to the norm is not read")
        if p["ADDEND"]:
            reasons.append("shared_fusion with an addend: the shared output would be added twice")
        p["SHARED"], p["SHARED_ID0"], p["SHARED_SCORE"] = int(ns), int(id0), float(sc)

    for key in STRIDE_KEYS:
        if bf16 and "scale" in key:
            p[key.upper()] = (0, 0, 0)
        else:
            p[key.upper()] = _strides(op_params.get(key), key, reasons)
    es = ESIZE.get(wf, 1)
    for key, n_rows, k_len in (("w13_strides", 2 * p["INTER"], p["HIDDEN"]), ("w2_strides", p["HIDDEN"], p["INTER"])):
        se, sk, sn = p[key.upper()]
        if sk != 1:
            reasons.append(f"{key} k stride {sk} is not 1: a lane reads one group's 16-byte pieces along k")
        if mx and p["W_TILE_N"]:
            # OT-B1: a tile-shuffled mxfp4 weight is a dense [E, N, K/2] byte storage the shuffle permutes inside
            tn, kb = p["W_TILE_N"], k_len // 2
            if (se, sk, sn) != (n_rows * kb, 1, kb):
                reasons.append(f"{key} {(se, sk, sn)}: a tile-shuffled mxfp4 weight must be a dense [E, N, K/2] byte "
                               f"storage (strides {(n_rows * kb, 1, kb)}), the shuffle permutes inside it")
            if n_rows % tn or kb % MX_TILE_K:
                reasons.append(f"{key}: N {n_rows} / K/2 {kb} bytes are not whole {tn} x {MX_TILE_K}-byte tiles")
        elif mx:
            if se % 16 or sn % 16:
                reasons.append(f"{key} expert / n strides {se} / {sn} are not multiples of 16 bytes")
        elif p["W_TILE_N"]:
            tn = p["W_TILE_N"]
            if (se, sk, sn) != (n_rows * k_len, 1, k_len):
                reasons.append(f"{key} {(se, sk, sn)}: a tile-shuffled weight must be a dense [E, N, K] storage "
                               f"(strides {(n_rows * k_len, 1, k_len)}), the shuffle permutes inside it")
            if n_rows % tn or k_len % W_GROUP:
                reasons.append(f"{key}: N {n_rows} / K {k_len} are not whole {tn} x {W_GROUP} tiles")
        elif (se * es) % 16 or (sn * es) % 16:
            reasons.append(f"{key} expert / n strides {se} / {sn} are not multiples of 16 bytes")
    if mx and isinstance(p["SCALE_SWIZZLE"], tuple):
        # OT-B1: swizzled e8m0 scales: the [E, N, Kp] byte storage (Kp = the n stride, K / 32 padded to a whole
        # tile of groups) is dense, and the experts' rows E * N fill whole 32-row tiles
        tr, tk = p["SCALE_SWIZZLE"]
        for key, n_rows, k_len in (("w13_scale_strides", 2 * p["INTER"], p["HIDDEN"]),
                                   ("w2_scale_strides", p["HIDDEN"], p["INTER"])):
            sse_, ssk_, ssn_ = p[key.upper()]
            if ssk_ != 1 or ssn_ % tk or ssn_ < k_len // W_GROUP or sse_ != n_rows * ssn_:
                reasons.append(f"{key} {(sse_, ssk_, ssn_)}: swizzled scales are a dense [E, N, Kp] byte storage "
                               f"(strides (N Kp, 1, Kp), Kp >= {k_len // W_GROUP} a multiple of {tk})")
            if (p["N_EXPERTS"] * n_rows) % tr:
                reasons.append(f"{key}: E * N = {p['N_EXPERTS'] * n_rows} scale rows are not whole {tr}-row tiles")

    p["X_PORT"], p["ID_PORT"], p["WT_PORT"], p["OUT_PORT"] = x["name"], io_["name"], wt["name"], out["name"]
    p["X_HANDOFF"] = _kind(op_spec, "inputs", x) == "handoff"
    p["ID_HANDOFF"] = _kind(op_spec, "inputs", io_) == "handoff"
    p["WT_HANDOFF"] = _kind(op_spec, "inputs", wt) == "handoff"
    p["OUT_HANDOFF"] = _kind(op_spec, "outputs", out) == "handoff"
    reserved = _reserved()
    for q in (x, io_, wt, out) + ((add,) if add is not None else ()):
        if not str(q["name"]).isidentifier() or q["name"] in reserved:
            reasons.append(f"port name {q['name']!r} is not an identifier or collides with a name in the "
                           "template's code; the device function takes its ports as keyword arguments")

    weights = [str(w) for w in op_spec.get("weights") or []]
    nw = 2 if bf16 else 4
    nb = 2 if p["BIAS_FMT"] else 0
    want = nw + nb + bool(p["PRE_NORM"]) + bool(p["POST_NORM"])
    if len(weights) != want:
        lst = "w13, w2" if bf16 else "w13, w13 scale, w2, w2 scale"
        reasons.append(f"weights {weights}: this template takes {lst}"
                       f"{' and the w13 / w2 biases' if p['BIAS_FMT'] else ''}"
                       f"{', the pre-expert norm weight' if p['PRE_NORM'] else ''}"
                       f"{', the post-expert norm weight' if p['POST_NORM'] else ''}, in that order")
    weights += [""] * (8 - len(weights))
    if bf16:
        p["W13_PATH"], p["W13S_PATH"], p["W2_PATH"], p["W2S_PATH"] = weights[0], "", weights[1], ""
    else:
        p["W13_PATH"], p["W13S_PATH"], p["W2_PATH"], p["W2S_PATH"] = weights[:4]
    p["B13_PATH"], p["B2_PATH"] = (weights[nw], weights[nw + 1]) if p["BIAS_FMT"] else ("", "")
    at = nw + nb
    p["PRE_NORM_PATH"] = weights[at] if p["PRE_NORM"] else ""
    p["POST_NORM_PATH"] = weights[at + bool(p["PRE_NORM"])] if p["POST_NORM"] else ""

    sk = op_spec.get("skeleton") or {}
    p["THREADS"] = int(sk.get("threads") or op_params.get("threads") or 256)

    # A tensor-parallel stage (tp > 1: every rank holds the experts' INTER / tp columns, then the TP all-reduce):
    # the device function computes this rank's bf16 partial; the standalone launcher sums the ranks' partials
    # with mk_runtime's all-reduce, rounding the fp32 sum as the deployed all-reduce does (op_spec
    # allreduce.round); in the fused kernel the skeleton's slot sums instead (partial_only). What the model
    # applies after the all-reduce (an addend, a post-norm, an output scale) is not this stage's partial.
    tp = int(op_spec.get("tp") or 1)
    p["AR"], p["AR_ROUND"] = tp > 1, ""
    if tp > 1:
        rnd = (op_spec.get("allreduce") or {}).get("round")
        if rnd not in AR_ROUNDS:
            reasons.append(f"tp {tp}: the stage all-reduces its partials, but op_spec allreduce.round is {rnd!r}, "
                           f"not one of {AR_ROUNDS} (how the deployed all-reduce rounds its fp32 sum: the "
                           "tp_all_reduce table's ar_round, stages.json allreduce.round)")
        else:
            p["AR_ROUND"] = rnd
        post = [k for k, off in (("ADDEND", ""), ("POST_NORM", ""), ("OUT_SCALE", 1.0)) if p.get(k) != off]
        if p.get("ADDEND"):
            # OT-A3: an addend that is this rank's partial goes into the partial, before the all-reduce
            at = (op_params or {}).get("addend_at")
            if at is None:
                reasons.append(f"tp {tp} with an addend: op_params is missing 'addend_at' (whether the addend is "
                               f"this rank's un-reduced partial, added before the all-reduce: one of {ADDEND_ATS}; "
                               "a backend fact: which output the model all-reduces), so the template refuses "
                               "to guess")
                post.remove("ADDEND")
            elif at in ADDEND_ATS:
                post.remove("ADDEND")
            else:
                reasons.append(f"addend_at {at!r} is not one of {ADDEND_ATS}")
        if post:
            reasons.append(f"tp {tp} with {post}: an op on the summed output cannot be applied to one rank's "
                           f"partial; cut it into the next stage")
    _ar_order(p, op_spec, tp, p["WIDTH"] * p["HIDDEN"] * 2, reasons)

    E, H, K, I = p["N_EXPERTS"], p["HIDDEN"], p["TOPK"], p["INTER"]
    if E < 1:
        reasons.append(f"n_experts {E} is not positive")
    if H < 2 * W_GROUP or H % W_GROUP:
        reasons.append(f"hidden {H} is not a multiple of {W_GROUP} (whole scale groups) of at least "
                       f"{2 * W_GROUP}: a gate row and its up row are two slots of one lane group")
    if I <= 0 or I % W_GROUP:
        reasons.append(f"inter {I} is not a positive multiple of {W_GROUP} (whole scale groups)")
    if K < 1 or K > min(E, MAX_TOPK):
        reasons.append(f"top-k {K} is outside 1..min(n_experts, {MAX_TOPK})")
    if p.get("SHARED") and K + p["SHARED"] > MAX_TOPK:
        reasons.append(f"top-k {K} + {p['SHARED']} shared picks is over {MAX_TOPK}")
    if p["THREADS"] % WAVE or p["THREADS"] < WAVE:
        reasons.append(f"THREADS {p['THREADS']} is not a positive multiple of {WAVE}")
    if p["WIDTH"] < 1:
        reasons.append(f"width {p['WIDTH']} is not positive")

    vg = VGPR_EST["mxfp4" if mx else ("fp8" if fp8 else "bf16")]
    if mx and (p["W_TILE_N"] or p["SCALE_SWIZZLE"]):
        vg = VGPR_EST_MX_TILED
    elif mx and p["ACT_Q"]:
        vg = VGPR_EST_MX_ACTQ
    est = {"vgpr": vg + (PRE_NORM_VGPR if p["PRE_NORM"] else 0),
           "lds_bytes": lds_bytes(p),
           "scratch_bytes": 0, "threads": p["THREADS"], "tasks": tasks(p) if I % slice_of(p) == 0 else 0}
    budget = sk.get("budget") or {}
    if budget.get("vgpr") and est["vgpr"] > int(budget["vgpr"]):
        reasons.append(f"estimated {est['vgpr']} VGPRs over the skeleton's budget {budget['vgpr']}")
    lds_cap = int(budget.get("lds_bytes") or LDS_LIMIT)
    if est["lds_bytes"] > lds_cap:
        reasons.append(f"{est['lds_bytes']} LDS bytes (the x row) over {lds_cap}")
    return {"ok": not reasons, "params": p, "reasons": reasons, "estimate": est}


def skeleton_ports(params):
    """The ports as a layer skeleton tiles them: the ``[rows, hidden]`` input moves 16 columns (all rows)
    at a time and is waited on whole; the routing inputs and the output move one **row** at a time,
    and whichever task finishes row ``r`` last publishes the output's tile ``r`` once."""
    w = int(params["WIDTH"])

    def kind(handoff, out):
        return "handoff" if handoff else ("layer_output" if out else "layer_input")

    row = {"dim": 0, "size": 1}
    ins = {params["X_PORT"]: {"unit": {"dim": 1, "size": TILE_COLS}, "tiles": int(params["HIDDEN"]) // TILE_COLS,
                              "kind": kind(params["X_HANDOFF"], False)},
           params["ID_PORT"]: {"unit": dict(row), "tiles": w, "kind": kind(params["ID_HANDOFF"], False)},
           params["WT_PORT"]: {"unit": dict(row), "tiles": w, "kind": kind(params["WT_HANDOFF"], False)}}
    if params.get("ADDEND"):
        # [rows, hidden] like x: 16 columns at a time, waited on whole.
        ins[params["ADD_PORT"]] = {"unit": {"dim": 1, "size": TILE_COLS}, "tiles": int(params["HIDDEN"]) // TILE_COLS,
                                   "kind": kind(params["ADD_HANDOFF"], False)}
    outs = {params["OUT_PORT"]: {"unit": dict(row), "tiles": w, "kind": kind(params["OUT_HANDOFF"], True)}}
    return {"inputs": ins, "outputs": outs, "tasks": tasks(params)}


ORDER = ("WIDTH", "HIDDEN", "INTER", "N_EXPERTS", "TOPK", "WT_FMT", "W_FMT", "SCALE_FMT", "SCALE_SWIZZLE",
         "W_BLOCK_N", "W_BLOCK_K", "W_TILE_N",
         "W13_STRIDES", "W13_SCALE_STRIDES", "W2_STRIDES", "W2_SCALE_STRIDES", "GATE_UP", "ACT", "ACT_ALPHA",
         "ACT_LIMIT", "ACT_RESIDUAL", "GU_FMT", "GATE_ACT_FMT", "ACC", "BIAS_FMT", "INTER_FMT",
         "ACT_Q", "ACT_GROUP", "ACT_SCALE_OP", "ACT_Q_OP", "ACT_EPS", "GAMMA_AT", "EXPERT_OUT_FMT",
         "COMBINE_FMT", "OUT_FMT", "X_PORT", "ID_PORT", "WT_PORT", "OUT_PORT", "X_HANDOFF", "ID_HANDOFF",
         "WT_HANDOFF", "OUT_HANDOFF", "W13_PATH", "W13S_PATH", "W2_PATH", "W2S_PATH", "B13_PATH", "B2_PATH",
         "THREADS", "PRE_NORM", "PRE_NORM_EPS", "PRE_NORM_GAIN", "PRE_NORM_W_FIRST", "PRE_NORM_W_FMT",
         "PRE_NORM_PATH", "POST_NORM", "POST_NORM_EPS", "POST_NORM_GAIN", "POST_NORM_W_FIRST", "POST_NORM_W_FMT",
         "POST_NORM_PATH", "OUT_SCALE", "ADDEND", "ADD_PORT", "ADD_HANDOFF", "ACT_BETA", "ACT_LBETA",
         "AR", "AR_ROUND")
NOTES = {
    "WIDTH": "rows per call; one build per width",
    "HIDDEN": "row length of x and of the output (GEMM1 k, GEMM2 n)",
    "INTER": "per-rank intermediate size I (GEMM1 n = 2I, GEMM2 k)",
    "N_EXPERTS": "experts held by this rank",
    "TOPK": "experts per row",
    "WT_FMT": 'routing-weight input type: "fp32" or "bf16"',
    "W_FMT": '"mxfp4" (e2m1 pairs, low nibble first), the arch fp8, or "bf16"',
    "SCALE_FMT": '"e8m0": 2^(s - 127) per 32 k; "fp32" per block; "" none',
    "SCALE_SWIZZLE": '"" = scales as plain strided bytes',
    "W_BLOCK_N": "fp8 scale block rows (0 = not fp8)",
    "W_BLOCK_K": "fp8 scale block k (0 = not fp8)",
    "W_TILE_N": "0 = plain strides; n = (n x 32)-tile shuffled [E, N, K]",
    "W13_STRIDES": "w13 strides (expert, k, n): mxfp4 bytes of [E, H/2, 2I]; else elements of [E, 2I, H]",
    "W13_SCALE_STRIDES": "w13 scale strides (expert, k group / block, n row / block)",
    "W2_STRIDES": "w2 strides (expert, k, n): mxfp4 bytes of [E, I/2, H]; else elements of [E, H, I]",
    "W2_SCALE_STRIDES": "w2 scale strides (expert, k group / block, n row / block)",
    "GATE_UP": '"interleaved" (g0, u0, g1, ...) or "concat" ([gate | up]) w13 rows',
    "ACT": '"silu": s * u; "swigluoai": with ACT_RESIDUAL s * (u + 1); "situ": ACT_BETA',
    "ACT_ALPHA": "s = g / (1 + exp(-ACT_ALPHA * g))",
    "ACT_LIMIT": "None, or g = min(g, L) and u = clamp(u, -L, L)",
    "ACT_RESIDUAL": "multiply by (u + 1) instead of u",
    "GU_FMT": 'GEMM1 outputs g, u rounded to this before the activation ("" = fp32)',
    "GATE_ACT_FMT": 's = silu(g) rounded to this before the multiply ("" = fp32)',
    "ACC": "GEMM accumulator type",
    "BIAS_FMT": 'expert biases on the accumulators ("" = none)',
    "INTER_FMT": 'activated intermediate stored as ("" = fp32)',
    "ACT_Q": 'GEMM inputs quantised per token group to this fp8 ("" = not)',
    "ACT_GROUP": "values per activation-quant group (0 = off)",
    "ACT_SCALE_OP": 'scale = amax / max ("div") or amax * (1 / max)',
    "ACT_Q_OP": 'q = x / scale ("div") or x * (1 / scale)',
    "ACT_EPS": "amax floor of the activation quant",
    "GAMMA_AT": "where the routing weight multiplies",
    "EXPERT_OUT_FMT": 'each weighted expert row stored as ("" = fp32) before the sum',
    "COMBINE_FMT": '"fp32": k-row sum in fp32; "bf16": running sum rounded per add',
    "OUT_FMT": "output type",
    "X_PORT": "hidden-rows input port name",
    "ID_PORT": "expert-id input port name (int32 [rows, TOPK])",
    "WT_PORT": "routing-weight input port name ([rows, TOPK] of WT_FMT)",
    "OUT_PORT": "output port name ([rows, HIDDEN] of OUT_FMT)",
    "X_HANDOFF": "X_PORT is a hand-off port (wait + sc1 loads)",
    "ID_HANDOFF": "ID_PORT is a hand-off port (wait + sc1 loads)",
    "WT_HANDOFF": "WT_PORT is a hand-off port (wait + sc1 loads)",
    "OUT_HANDOFF": "OUT_PORT is a hand-off port (sc1 stores + publish)",
    "W13_PATH": "w13 data's attribute path on the framework layer",
    "W13S_PATH": 'w13 scale\'s attribute path ("" for bf16 weights)',
    "W2_PATH": "w2 data's attribute path",
    "W2S_PATH": 'w2 scale\'s attribute path ("" for bf16 weights)',
    "B13_PATH": 'w13 bias attribute path ("" without BIAS_FMT), fp32 [E, 2I] in w13 row order',
    "B2_PATH": 'w2 bias attribute path ("" without BIAS_FMT), fp32 [E, H]',
    "THREADS": "threads per block, from the skeleton",
    "PRE_NORM": '"rms": the experts read bf16(RMSNorm(x)) ("" = x as is)',
    "PRE_NORM_EPS": "pre-norm: rsqrt(sum(v^2) * (1 / HIDDEN) + eps)",
    "PRE_NORM_GAIN": "pre-norm: weight + this in fp32 (zero-centred gamma)",
    "PRE_NORM_W_FIRST": "pre-norm: norm(x * w) instead of norm(x) * w",
    "PRE_NORM_W_FMT": 'pre-norm weight type ("bf16" / "fp32"; "" = off)',
    "PRE_NORM_PATH": 'pre-norm weight attribute path ("" = off), [HIDDEN]',
    "POST_NORM": '"rms": each expert row RMS-normalised, routing weight after ("" = off)',
    "POST_NORM_EPS": "post-norm: rsqrt(sum(v^2) / HIDDEN + eps)",
    "POST_NORM_GAIN": "post-norm: weight + this in fp32 (zero-centred gamma)",
    "POST_NORM_W_FIRST": "post-norm: norm(y * w) per row, else w times the k-row sum",
    "POST_NORM_W_FMT": 'post-norm weight type ("bf16" / "fp32"; "" = off)',
    "POST_NORM_PATH": 'post-norm weight attribute path ("" = off), [HIDDEN]',
    "OUT_SCALE": "bf16 output times this, rounded to bf16 again (1.0 = none)",
    "ADDEND": '"bf16": the ADD_PORT row added to the output in bf16 last ("" = none)',
    "ADD_PORT": 'addend input port name ([rows, HIDDEN] bf16; "" = none)',
    "ADD_HANDOFF": "ADD_PORT is a hand-off port (wait + sc1 loads)",
    "ACT_BETA": "situ: s = beta * tanh(g / beta) * sigmoid(g) (0.0 = not situ)",
    "ACT_LBETA": "situ: u = LBETA * tanh(u / LBETA); 0.0 = u as is",
    "AR": "tp > 1: the standalone launcher all-reduces the ranks' bf16 partials",
    "AR_ROUND": '"rne" | "trunc": how that all-reduce rounds its fp32 sum ("" without one)',
    "ACT_SCALE_ROUND": 'ACT_Q "mxfp4": "rceil" 2^ceil(log2(amax / 6)) or "floor" 2^floor(log2(amax / 4))',
    "SHARED": "appended shared experts: picks per row after the TOPK routed ones",
    "SHARED_ID0": "expert id of the first appended shared expert",
    "SHARED_SCORE": "routing weight of every shared pick",
    "AR_ORDER": 'the fp32 order of the all-reduce sum: "rank_asc" | "self_first" | "owner_first" (absent = rank_asc)',
}
# Lines of stage_moe_experts.py that exist only with / only without the appended shared experts (OT-B4).
SHARED_ONLY, SHARED_OFF = "# shared-only", "# shared-off"


def render(params):
    """The parameter block of ``stage_moe_experts.py`` for ``params`` (ORDER, then the OT-B keys present)."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    for k in ORDER + tuple(k for k in ORDER_B if k in params):
        lines.append(f"{k} = {params[k]!r}".ljust(32) + f"# {NOTES[k]}")
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def fill(src, params, *, device_fn=None):
    """``stage_moe_experts.py``'s source with the parameter block replaced, the ``port_*`` arguments and
    io port literals renamed to the stage's port names, and -- with ``device_fn`` -- the device function
    renamed to the stage's own name."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    if not params.get("ADDEND"):
        # The addend's io.wait_all names a port the stage does not have: drop the addend-only lines.
        out = "".join(ln for ln in out.splitlines(keepends=True) if not ln.rstrip().endswith(ADDEND_ONLY))
    # OT-B4: the shared-expert lines name parameters only a shared stage renders
    drop = SHARED_OFF if params.get("SHARED") else SHARED_ONLY
    out = "".join(ln for ln in out.splitlines(keepends=True) if not ln.rstrip().endswith(drop))
    for arg, key in PORT_ARGS.items():
        if params.get(key):
            out = re.sub(rf"\b{arg}\b", params[key], out)
    if device_fn and device_fn != "stage_moe_experts":
        out = re.sub(r"\bstage_moe_experts\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_moe_experts.py")) as fh:
        return fh.read()


# fit-params (V2, contract_stage.py fit-params): the values each numerics switch of this template may take,
# framework-agnostic -- only values the template implements (derive still decides per stage, and rejects e.g. an
# fp8 format of another arch). Keys are op_params keys; "@allreduce.round" is the stage's stages.json
# ``allreduce.round`` (op_spec.allreduce.round). Structural facts read off the deployment (strides, block sizes,
# head counts, weight / cache formats, eps, scales) are never candidates. A declaration only: nothing in this
# module reads it.
CANDIDATES = {
    "gu_fmt": GU_FMTS,
    "gate_act_fmt": GATE_ACT_FMTS,
    "inter_fmt": INTER_FMTS,
    "expert_out_fmt": EXPERT_OUT_FMTS,
    "combine_fmt": COMBINE_FMTS,
    "gamma_at": GAMMA_ATS,
    "act_scale_op": ACT_OPS,
    "act_q_op": ACT_OPS,
    "act_scale_round": ACT_SCALE_ROUNDS,
    "@allreduce.round": AR_ROUNDS,
    "@allreduce.order": AR_ORDERS,     # W8: stages.json allreduce.order (AR_ORDER_KEY); applies only when stated
}
