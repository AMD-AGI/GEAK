"""Template parameters of ``rmsnorm``, derived from a stage's ``op_spec.json``.

``derive(op_spec, op_params, gfx=...)`` returns ``{"ok", "params", "reasons", "estimate"}``:

- shapes, port names, port dtypes and the weights come from ``op_spec`` (the inputs and outputs,
  ``weights``), so they cannot drift from ``stages.json``; the port kinds (hand-off or layer input /
  output) come from ``op_spec.skeleton``. Port forms:

  * **rows**: ``[rows, hidden]`` in and out (bf16, or fp32 for ``x`` / the normed output), one weight
    of ``hidden`` or none (``weight_fmt ""``), optionally with a fused residual add: a residual input
    and a new-residual output (the ports named ``*resid*`` or ``*stream*``);
  * **per head**: ``[rows, heads, head_dim]`` in and out, each head normalised over its own
    ``head_dim`` with one weight of ``head_dim`` (or none) -- a q / k norm on the per-head view;
  * **rows with an fp8 output**: the normed output is the arch's fp8 and a ``*scale*`` output
    ``[rows, hidden / out_group]`` (fp32) carries one dynamic scale per row and group -- the fused
    RMSNorm + per-token-group fp8 quant a compile pass puts in front of an fp8 block-scaled linear;
  * **gated residual** (``residual_mode "gated"``): ``branch`` and ``stream`` in, the new stream
    ``alpha * stream + beta * norm(branch)`` out (``alpha`` / ``beta`` per-channel or one-element
    fp32 buffers on the layer, the weights whose attribute name is ``alpha`` / ``beta``; ``alpha`` may
    be a constant instead); with a normed output as well, that output is the **next** norm of the
    new stream (a whole residual boundary: post-norm, gated add, pre-norm in one stage);

- the numerics switches come from ``op_params``, which is a statement about the **backend**, read off
  the kernel ``op_spec.native_sources`` names. Where the backend rounds the sum and the normalised
  value, which side of the norm the weight is on, what it adds to the weight, and how it forms the
  quant scale is invisible in the op signature and moves the output, so there is no defensible
  default: a missing one is a rejection, not a guess. Which keys are required depends on the ports
  and on the switches (:func:`required_for`): an fp8 normed port adds :data:`QUANT_KEYS`; an
  ``out_fmt`` adds the rest of them, a ``residual_mode`` the gain / weight-side keys (and the gate
  keys when ``"gated"``: :data:`CONDITIONAL_REQUIRED`); a gated stage with a normed output adds the
  next norm's keys (:data:`NEXT_KEYS`). A table that does not state ``residual_mode`` describes a
  norm without those notions (no gain centre, the weight after the norm, a plain add).

``ok`` false means the stage is outside the template (``reasons`` says why) and the author writes
the stage from scratch; nothing here falls back to an approximation.
"""

from __future__ import annotations

import ast
import math
import os
import re

WAVE = 64
TILE_COLS = 16
# An upper bound, not a model: the bench shapes measured 25 to 67 VGPRs (the most at width 3 with an
# fp32 (1 + w) weight), because the unrolled per-row reductions are scheduled together.
VGPR_BASE = 32
VGPR_PER_ROW = 12
# The fp8 output adds a per-row group amax, scale and reciprocal and the group's weight reads.
VGPR_QUANT_BASE = 16
VGPR_QUANT_PER_ROW = 4
# The gated residual adds the stream, alpha / beta and the blend per element; the next norm a second
# row statistic and its weight.
VGPR_GATED_BASE = 16
VGPR_GATED_PER_ROW = 4
VGPR_NEXT_PER_ROW = 8
FMTS = ("", "bf16")
WEIGHT_FMTS = ("bf16", "fp32")
# Port element types the template reads / writes besides the arch's fp8.
PORT_FMTS = ("bf16", "fp32", "float32", "torch.float32", "torch.bfloat16")
F32_NAMES = ("fp32", "float32", "torch.float32")
# cvt_pk_fp8_f32 is the arch's fp8: FNUZ on gfx942, OCP e4m3 on gfx950. A format the arch does not have
# would silently round through the other one.
ARCH_FP8 = {"gfx942": "fp8_e4m3fnuz", "gfx950": "fp8_e4m3"}
OUT_FMTS = tuple(sorted(set(ARCH_FP8.values())))
# The largest finite value of each format: a backend may clamp / scale to less (vLLM's C kernels use
# 224 on FNUZ), never to more.
FP8_FINITE_MAX = {"fp8_e4m3fnuz": 240.0, "fp8_e4m3": 448.0}
OUT_SCALES = ("fp32", "ue8m0")
SCALE_DTYPES = ("fp32", "float32", "torch.float32")
RESIDUAL_MODES = ("add", "gated")
GATE_SHAPES = ("channel", "scalar")
GATE_NAMES = ("alpha", "beta")

REQUIRED = ("eps", "sum_fmt", "norm_fmt", "weight_fmt", "unit_offset")
# An fp8 normed port: the quant output's facts. out_fmt (the format), out_group (columns per scale),
# out_scale (fp32 amax / max, or that rounded up to a power of two), out_max (the max the scale divides
# by and the quotient is clamped to), out_eps (the amax floor), out_in_fmt (the normalised value is
# rounded to this before the quant: "" = the fp32 value).
QUANT_KEYS = ("out_fmt", "out_group", "out_scale", "out_max", "out_eps", "out_in_fmt")
# residual_mode (any value): gain_center (an fp32 constant added to the weight: w + gain_center; 0 = w)
# and input_scale (the weight multiplies the input before the statistic: norm(x * w), instead of
# norm(x) * w).
NORM_KEYS = ("gain_center", "input_scale")
# residual_mode "gated": gate_alpha ("buffer" = the layer's alpha tensor, else the constant), gate_shape
# ("channel" = alpha / beta of hidden elements, "scalar" = one element), gate_y_fmt (the normed branch
# is rounded to this before the blend: "" = the fp32 value).
GATE_KEYS = ("gate_alpha", "gate_shape", "gate_y_fmt")
# A gated stage with a normed output: the next norm of the new stream.
NEXT_KEYS = ("next_eps", "next_weight_fmt", "next_gain_center", "next_input_scale")
CONDITIONAL_REQUIRED = {
    "out_fmt": dict({f: list(QUANT_KEYS[1:]) for f in OUT_FMTS}, **{"": []}),
    "residual_mode": {"add": list(NORM_KEYS), "gated": list(NORM_KEYS + GATE_KEYS)},
}
# Values of the keys added after v1 that mean "this variant is off" (regress_params.py: a pre-existing
# shape derives every new key at an off value).
OFF_VALUES = {}
# Template argument -> parameter holding the stage's port name; ``fill`` renames the arguments.
PORT_ARGS = {"port_x": "X_PORT", "port_residual": "RES_PORT", "port_normed": "OUT_PORT",
             "port_new_residual": "RESOUT_PORT", "quant_scales": "SCALE_PORT"}
RESIDUAL_ONLY = "# residual-only"
QUANT_ONLY = "# quant-only"
NORMED_ONLY = "# normed-only"

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)


def _dims(shape):
    """``"[w, 4096]"`` -> ``["w", 4096]``; unparseable entries stay strings."""
    out = []
    for p in str(shape).strip("[] ").split(","):
        p = p.strip()
        out.append(int(p) if re.fullmatch(r"\d+", p) else p)
    return out


def _is_scale(port):
    return "scale" in str(port.get("name", "")).lower()


def _is_res(port):
    n = str(port.get("name", "")).lower()
    return ("resid" in n or "stream" in n) and not _is_scale(port)


def _is_f32(port):
    return str(port.get("dtype") or "bf16") in F32_NAMES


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


def _normed_ports(op_spec):
    return [o for o in op_spec.get("outputs") or [] if not _is_res(o) and not _is_scale(o)]


def _normed_is_fp8(op_spec):
    ns = _normed_ports(op_spec)
    return len(ns) == 1 and str(ns[0].get("dtype") or "") in OUT_FMTS


def required_for(op_params, op_spec=None):
    """The op_params keys ``derive`` requires for this ``op_params`` (an ``out_fmt`` switch adds the
    other quant keys, a ``residual_mode`` the gain / weight-side keys and, gated, the gate keys) and,
    with ``op_spec``, its ports (an fp8 normed output needs every quant key; a gated stage with a
    normed output the next norm's keys)."""
    op_params = op_params or {}
    keys = list(REQUIRED)
    for switch, by_value in CONDITIONAL_REQUIRED.items():
        keys += [k for k in by_value.get(op_params.get(switch), []) if k not in keys]
    if op_spec is not None and _normed_is_fp8(op_spec):
        keys += [k for k in QUANT_KEYS if k not in keys]
    if op_spec is not None and op_params.get("residual_mode") == "gated" and _normed_ports(op_spec):
        keys += [k for k in NEXT_KEYS if k not in keys]
    return keys


def _off_quant(p):
    p.update(OUT_FMT="", OUT_GROUP=0, OUT_SCALE="", OUT_MAX=0.0, OUT_EPS=0.0, OUT_IN_FMT="")


def _off_v10(p):
    p.update(X_F32=False, RES_F32=False, OUT_F32=False, GATED=False, GAIN_CENTER=0.0, INPUT_SCALE=False,
             ALPHA_BUF=False, ALPHA_CONST=0.0, GATE_CHANNEL=False, GATE_Y_FMT="", NEXT_NORM=False,
             NEXT_EPS=0.0, NEXT_WEIGHT_FMT="", NEXT_GAIN_CENTER=0.0, NEXT_INPUT_SCALE=False,
             NEXT_WEIGHT_PATH="", ALPHA_PATH="", BETA_PATH="")


def _number(v):
    """``float(v)`` for a finite real (not a bool), else None."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def derive(op_spec, op_params, *, gfx="gfx942", width=None):
    reasons, p = [], {}
    _off_v10(p)
    mode = op_params.get("residual_mode")
    gated = mode == "gated"
    if mode is not None and mode not in RESIDUAL_MODES:
        reasons.append(f"residual_mode {mode!r} is not one of {RESIDUAL_MODES}")
    ins, outs = op_spec.get("inputs") or [], op_spec.get("outputs") or []
    xs, rs = [i for i in ins if not _is_res(i)], [i for i in ins if _is_res(i)]
    ss = [o for o in outs if _is_scale(o)]
    ns = [o for o in outs if not _is_res(o) and not _is_scale(o)]
    nrs = [o for o in outs if _is_res(o)]
    # A gated stage may return only the new stream (no normed output).
    n_normed_ok = len(ns) in ((0, 1) if gated else (1,))
    if (len(xs) != 1 or len(rs) > 1 or not n_normed_ok or len(nrs) > 1 or len(rs) != len(nrs)
            or len(ss) > 1):
        return {"ok": False, "params": {}, "estimate": {},
                "reasons": [f"ports {[i.get('name') for i in ins]} -> {[o.get('name') for o in outs]} "
                            "are not one input (+ one residual input) -> one output (+ one new residual "
                            "output) (+ one quant scale output): residual ports are the ones named "
                            "*resid* / *stream*, the scale port the one named *scale*, and a fused add "
                            "returns the new residual (a gated residual may return only the new stream)"]}
    x = xs[0]
    n = ns[0] if ns else None
    r, nr = (rs[0], nrs[0]) if rs else (None, None)
    s = ss[0] if ss else None
    if gated and r is None:
        return {"ok": False, "params": {}, "estimate": {},
                "reasons": ["residual_mode 'gated' needs the stream: a residual input (named *resid* / "
                            "*stream*) and the new-stream output"]}
    order = ([n["name"]] if n else []) + ([nr["name"]] if nr else []) + ([s["name"]] if s else [])
    if [o.get("name") for o in outs] != order:
        reasons.append(f"outputs {[o.get('name') for o in outs]} are not in the order {order} (normed, "
                       "then the new residual, then the scale): the stage returns them in that order")
    ports = [q for q in (x, r, n, nr) if q is not None]
    shapes = [_dims(q.get("shape", "")) for q in ports]
    rows = all(len(d) == 2 and isinstance(d[1], int) for d in shapes) and len({d[1] for d in shapes}) == 1
    heads = (all(len(d) == 3 and isinstance(d[1], int) and isinstance(d[2], int) for d in shapes)
             and len({(d[1], d[2]) for d in shapes}) == 1)
    if not rows and not heads:
        return {"ok": False, "params": {}, "estimate": {},
                "reasons": [f"port shapes {[q.get('shape') for q in ports]} are not all [rows, hidden] with "
                            "one constant hidden, nor all [rows, heads, head_dim] with constant heads and "
                            "head_dim"]}
    quant = n is not None and str(n.get("dtype") or "") in OUT_FMTS
    for q in ports:
        if q is n and quant:
            continue
        if str(q.get("dtype") or "bf16") not in PORT_FMTS:
            reasons.append(f"port {q['name']} is {q.get('dtype')}: this template reads and writes bf16 rows "
                           f"(or fp32 ones; the normed output may instead be the arch's fp8, with a scale "
                           f"output)")
    p["X_F32"] = _is_f32(x)
    p["OUT_F32"] = bool(n is not None and _is_f32(n))
    p["RES_F32"] = bool(r is not None and _is_f32(r))
    if r is not None and _is_f32(r) != _is_f32(nr):
        reasons.append(f"residual ports {r['name']} ({r.get('dtype')}) and {nr['name']} ({nr.get('dtype')}) "
                       "differ in dtype: the new stream / residual is stored in the stream's own type")
    if r is not None and not gated and (p["RES_F32"] or p["X_F32"]):
        reasons.append("a fused add over fp32 rows (x or the residual fp32) is not in this template: the "
                       "modelled add backends add bf16 x and residual (only the gated residual takes an "
                       "fp32 stream)")

    widths = [int(w) for w in op_spec.get("widths") or [1]]
    p["WIDTH"] = int(width if width is not None else widths[0])
    p["PER_HEAD"] = bool(heads)
    if heads:
        p["HEADS"], p["HEAD_DIM"] = shapes[0][1], shapes[0][2]
        p["HIDDEN"] = p["HEADS"] * p["HEAD_DIM"]
    else:
        p["HEADS"], p["HEAD_DIM"] = 0, 0
        p["HIDDEN"] = shapes[0][1]

    missing = [k for k in required_for(op_params, op_spec) if k not in op_params]
    if missing:
        reasons.append(f"op_params is missing {missing}: these are facts about the backend "
                       f"(read them off the kernels op_spec.native_sources names), and a wrong "
                       f"guess moves the output by an ulp of bf16 (of fp8 for the quant keys), so the "
                       f"template refuses to default them")
        return {"ok": False, "params": p, "reasons": reasons, "estimate": {}}

    p["EPS"] = float(op_params["eps"])
    p["RESIDUAL"] = r is not None
    for key, name in (("sum_fmt", "SUM_FMT"), ("norm_fmt", "NORM_FMT")):
        v = op_params[key] or ""
        if v not in FMTS:
            reasons.append(f"{key} {v!r} is not one of {FMTS}")
        p[name] = v
    if not p["RESIDUAL"] or gated:
        p["SUM_FMT"] = ""
    p["WEIGHT_FMT"] = op_params["weight_fmt"] or ""
    if p["WEIGHT_FMT"] not in WEIGHT_FMTS and not (mode is not None and p["WEIGHT_FMT"] == ""):
        reasons.append(f"weight_fmt {p['WEIGHT_FMT']!r} is not one of {WEIGHT_FMTS}"
                       + (" (or '' for a weight-less norm, stated with a residual_mode)" if mode is None else ""))
    p["UNIT_OFFSET"] = bool(op_params["unit_offset"])

    # The V10 switches: gain centre, the weight's side, the gate and the next norm.
    if mode is not None:
        g = _number(op_params["gain_center"])
        if g is None:
            reasons.append(f"gain_center {op_params['gain_center']!r} is not a finite number")
        p["GAIN_CENTER"] = g or 0.0
        p["INPUT_SCALE"] = bool(op_params["input_scale"])
    if p["UNIT_OFFSET"] and p["GAIN_CENTER"]:
        reasons.append("unit_offset and a non-zero gain_center both add to the weight: state one "
                       "(unit_offset = gain_center 1.0)")
    if p["WEIGHT_FMT"] == "" and (p["UNIT_OFFSET"] or p["GAIN_CENTER"] or p["INPUT_SCALE"]):
        reasons.append("a weight-less norm (weight_fmt '') has no weight to offset (unit_offset / "
                       "gain_center) or to apply before the norm (input_scale)")
    if p["WEIGHT_FMT"] == "" and p["NORM_FMT"]:
        reasons.append("norm_fmt rounds the normalised value before the weight multiply; a weight-less "
                       "norm has none (no modelled backend rounds twice): norm_fmt must be ''")
    if p["INPUT_SCALE"] and p["NORM_FMT"]:
        reasons.append("input_scale (the weight before the norm) with a norm_fmt rounding before the weight "
                       "is not a modelled backend: norm_fmt must be ''")
    if gated:
        p["GATED"] = True
        a = op_params["gate_alpha"]
        if a == "buffer":
            p["ALPHA_BUF"] = True
        elif _number(a) is not None:
            p["ALPHA_CONST"] = _number(a)
        else:
            reasons.append(f"gate_alpha {a!r} is neither 'buffer' (the layer's alpha tensor) nor a number")
        if op_params["gate_shape"] not in GATE_SHAPES:
            reasons.append(f"gate_shape {op_params['gate_shape']!r} is not one of {GATE_SHAPES}")
        p["GATE_CHANNEL"] = op_params["gate_shape"] == "channel"
        p["GATE_Y_FMT"] = op_params["gate_y_fmt"] or ""
        if p["GATE_Y_FMT"] not in FMTS:
            reasons.append(f"gate_y_fmt {p['GATE_Y_FMT']!r} is not one of {FMTS}")
    if gated and n is not None:
        p["NEXT_NORM"] = True
        ne = _number(op_params["next_eps"])
        p["NEXT_EPS"] = ne if ne is not None else 0.0
        if p["NEXT_EPS"] <= 0:
            reasons.append(f"next_eps {op_params['next_eps']!r} is not positive")
        p["NEXT_WEIGHT_FMT"] = op_params["next_weight_fmt"] or ""
        if p["NEXT_WEIGHT_FMT"] not in WEIGHT_FMTS + ("",):
            reasons.append(f"next_weight_fmt {p['NEXT_WEIGHT_FMT']!r} is not one of {WEIGHT_FMTS + ('',)}")
        ng = _number(op_params["next_gain_center"])
        if ng is None:
            reasons.append(f"next_gain_center {op_params['next_gain_center']!r} is not a finite number")
        p["NEXT_GAIN_CENTER"] = ng or 0.0
        p["NEXT_INPUT_SCALE"] = bool(op_params["next_input_scale"])
        if p["NEXT_WEIGHT_FMT"] == "" and (p["NEXT_GAIN_CENTER"] or p["NEXT_INPUT_SCALE"]):
            reasons.append("a weight-less next norm has no weight to offset (next_gain_center) or to apply "
                           "before the norm (next_input_scale)")
    if gated and (quant or s is not None):
        reasons.append("a gated residual with an fp8 output is not in this template (no backend fuses them)")
    if (p["X_F32"] or p["OUT_F32"]) and (quant or s is not None):
        reasons.append("an fp8 output from fp32 rows is not in this template (the fused quant backends read "
                       "bf16 rows)")

    if heads and (r is not None or s is not None or quant):
        reasons.append("a per-head norm ([rows, heads, head_dim]) with a fused residual add or an fp8 "
                       "output is not in this template (no backend runs either on the per-head view)")
    if heads and (p["HEAD_DIM"] % TILE_COLS or p["HEAD_DIM"] <= 0):
        reasons.append(f"head_dim {p['HEAD_DIM']} is not a positive multiple of {TILE_COLS} (the vector "
                       "loads of the head statistic and the 16-column store tiles)")

    _off_quant(p)
    if quant:
        fmt = op_params["out_fmt"] or ""
        if fmt != n.get("dtype"):
            reasons.append(f"out_fmt {fmt!r} is not the normed port's dtype {n.get('dtype')!r}")
        if fmt and fmt != ARCH_FP8.get(gfx):
            reasons.append(f"out_fmt {fmt!r} is not {gfx}'s fp8 ({ARCH_FP8.get(gfx)}): the hardware convert "
                           "would round through the other format")
        p["OUT_FMT"] = fmt
        try:
            p["OUT_GROUP"] = int(op_params["out_group"])
            p["OUT_MAX"] = float(op_params["out_max"])
            p["OUT_EPS"] = float(op_params["out_eps"])
        except (TypeError, ValueError):
            reasons.append(f"out_group / out_max / out_eps {op_params['out_group']!r} / "
                           f"{op_params['out_max']!r} / {op_params['out_eps']!r} are not numbers")
            p["OUT_GROUP"] = p["OUT_GROUP"] or 0
        p["OUT_SCALE"] = op_params["out_scale"]
        p["OUT_IN_FMT"] = op_params["out_in_fmt"] or ""
        g = p["OUT_GROUP"]
        if g <= 0 or g % TILE_COLS or p["HIDDEN"] % max(g, 1):
            reasons.append(f"out_group {g} is not a positive multiple of {TILE_COLS} dividing hidden "
                           f"{p['HIDDEN']}: one task owns one quant group of whole store tiles")
        if p["OUT_SCALE"] not in OUT_SCALES:
            reasons.append(f"out_scale {p['OUT_SCALE']!r} is not one of {OUT_SCALES}")
        top = FP8_FINITE_MAX.get(fmt, 0.0)
        if not 0.0 < p["OUT_MAX"] <= top:
            reasons.append(f"out_max {p['OUT_MAX']} is not in (0, {top}] (the largest finite {fmt})")
        if p["OUT_EPS"] <= 0:
            reasons.append(f"out_eps {p['OUT_EPS']} is not positive")
        if p["OUT_IN_FMT"] not in FMTS:
            reasons.append(f"out_in_fmt {p['OUT_IN_FMT']!r} is not one of {FMTS}")
        if s is None:
            reasons.append("the normed output is fp8 but there is no scale output (named *scale*)")
        else:
            sd = _dims(s.get("shape", ""))
            want = p["HIDDEN"] // g if g > 0 and not p["HIDDEN"] % g else None
            if len(sd) != 2 or sd[1] != want or (shapes[0][0] != sd[0]):
                reasons.append(f"scale port {s['name']} is {s.get('shape')}, not [rows, hidden / out_group] "
                               f"= [{shapes[0][0]}, {want}] (one fp32 scale per row and group, row-major)")
            if str(s.get("dtype") or "") not in SCALE_DTYPES:
                reasons.append(f"scale port {s['name']} is {s.get('dtype')}: the template writes fp32 scales")
    else:
        if op_params.get("out_fmt"):
            reasons.append(f"op_params say the backend writes an {op_params['out_fmt']} normed output, but "
                           f"the stage's normed port {n['name'] if n else '(none)'} is "
                           f"{(n or {}).get('dtype') or 'bf16'}")
        if s is not None:
            reasons.append(f"scale output {s['name']} without an fp8 normed output")

    p["X_PORT"], p["OUT_PORT"] = x["name"], (n["name"] if n else "")
    p["RES_PORT"], p["RESOUT_PORT"] = (r["name"], nr["name"]) if r else ("", "")
    p["SCALE_PORT"] = s["name"] if (s is not None and quant) else ""
    p["X_HANDOFF"] = _kind(op_spec, "inputs", x) == "handoff"
    p["RES_HANDOFF"] = bool(r) and _kind(op_spec, "inputs", r) == "handoff"
    p["OUT_HANDOFF"] = bool(n) and _kind(op_spec, "outputs", n) == "handoff"
    p["RESOUT_HANDOFF"] = bool(nr) and _kind(op_spec, "outputs", nr) == "handoff"
    p["SCALE_HANDOFF"] = bool(p["SCALE_PORT"]) and _kind(op_spec, "outputs", s) == "handoff"
    reserved = _reserved()
    for q in ports + ([s] if s is not None else []):
        if not str(q["name"]).isidentifier() or q["name"] in reserved:
            reasons.append(f"port name {q['name']!r} is not an identifier or collides with a name in the "
                           "template's code; the device function takes its ports as keyword arguments")

    _weights(op_spec, p, reasons)

    sk = op_spec.get("skeleton") or {}
    p["THREADS"] = int(sk.get("threads") or op_params.get("threads") or 256)

    if p["HIDDEN"] % TILE_COLS or p["HIDDEN"] <= 0:
        reasons.append(f"hidden {p['HIDDEN']} is not a positive multiple of {TILE_COLS} (the hand-off tile)")
    if p["THREADS"] % WAVE or p["THREADS"] < WAVE:
        reasons.append(f"THREADS {p['THREADS']} is not a positive multiple of {WAVE}")
    if p["EPS"] <= 0:
        reasons.append(f"eps {p['EPS']} is not positive")
    if p["WIDTH"] < 1:
        reasons.append(f"width {p['WIDTH']} is not positive")

    est = {"vgpr": _vgpr(p), "lds_bytes": 0, "scratch_bytes": 0, "threads": p["THREADS"],
           # One task per tile unit of the ports: a 16-column tile of all rows, one head of all rows, or
           # one quant group (out_group columns) of all rows with its scale.
           "tasks": _tasks(p)}
    budget = (sk.get("budget") or {}).get("vgpr")
    if budget and est["vgpr"] > int(budget):
        reasons.append(f"estimated {est['vgpr']} VGPRs over the skeleton's budget {budget}")
    return {"ok": not reasons, "params": p, "reasons": reasons, "estimate": est}


def _weights(op_spec, p, reasons):
    """Split ``op_spec.weights`` into the gate tensors (attribute name ``alpha`` / ``beta``) and the
    norm weights (the norm's, then the next norm's), and check them against the switches."""
    weights = [str(w) for w in op_spec.get("weights") or []]
    gate = {w.rsplit(".", 1)[-1]: w for w in weights if w.rsplit(".", 1)[-1] in GATE_NAMES}
    norm = [w for w in weights if w.rsplit(".", 1)[-1] not in GATE_NAMES]
    want = int(p["WEIGHT_FMT"] != "") + int(p["NEXT_NORM"] and p["NEXT_WEIGHT_FMT"] != "")
    p["WEIGHT_PATH"] = ""
    if len(norm) != want:
        word = {0: "no", 1: "exactly one", 2: "exactly two"}[want]
        reasons.append(f"weights {weights}: this template takes {word} norm weight{'s' if want != 1 else ''} "
                       f"here (weight_fmt {p['WEIGHT_FMT']!r}"
                       + (f", next_weight_fmt {p['NEXT_WEIGHT_FMT']!r}" if p["NEXT_NORM"] else "")
                       + "; a weight-less norm states weight_fmt '' with a residual_mode)")
    else:
        it = iter(norm)
        if p["WEIGHT_FMT"]:
            p["WEIGHT_PATH"] = next(it)
        if p["NEXT_NORM"] and p["NEXT_WEIGHT_FMT"]:
            p["NEXT_WEIGHT_PATH"] = next(it)
    if p["GATED"]:
        if "beta" not in gate:
            reasons.append(f"weights {weights}: a gated residual reads the layer's beta tensor (a weight whose "
                           "attribute name is 'beta')")
        if p["ALPHA_BUF"] and "alpha" not in gate:
            reasons.append(f"weights {weights}: gate_alpha 'buffer' reads the layer's alpha tensor (a weight "
                           "whose attribute name is 'alpha')")
        if not p["ALPHA_BUF"] and "alpha" in gate:
            reasons.append(f"weights {weights}: gate_alpha is the constant {p['ALPHA_CONST']} but the stage "
                           "lists an alpha tensor")
        p["BETA_PATH"] = gate.get("beta", "")
        p["ALPHA_PATH"] = gate.get("alpha", "") if p["ALPHA_BUF"] else ""
    elif gate:
        reasons.append(f"weights {sorted(gate.values())}: gate tensors without residual_mode 'gated'")


def _vgpr(p):
    v = VGPR_BASE + VGPR_PER_ROW * p["WIDTH"]
    if p["OUT_FMT"]:
        v += VGPR_QUANT_BASE + VGPR_QUANT_PER_ROW * p["WIDTH"]
    if p.get("GATED"):
        v += VGPR_GATED_BASE + VGPR_GATED_PER_ROW * p["WIDTH"]
    if p.get("NEXT_NORM"):
        v += VGPR_NEXT_PER_ROW * p["WIDTH"]
    return v


def _tasks(p):
    if p.get("PER_HEAD"):
        return int(p["HEADS"])
    if p.get("OUT_FMT") and int(p.get("OUT_GROUP") or 0) > 0:
        return int(p["HIDDEN"]) // int(p["OUT_GROUP"])
    return int(p["HIDDEN"]) // TILE_COLS


def skeleton_ports(params):
    """The ports as a layer skeleton tiles them. A ``[rows, hidden]`` port moves 16 columns (all rows)
    at a time; a ``[rows, heads, head_dim]`` port one head (all rows); the ``[rows, hidden / group]``
    scale port one column (one group's scale of every row). One task owns one 16-column tile of every
    port, or one head, or (fp8 output) one quant group: its ``group / 16`` tiles of every row port and
    its scale column, so it publishes each of them once. A gated stage without a normed output has
    only the new-stream output."""
    if params.get("PER_HEAD"):
        unit, n = {"dim": 1, "size": 1}, int(params["HEADS"])
    else:
        unit, n = {"dim": 1, "size": TILE_COLS}, int(params["HIDDEN"]) // TILE_COLS

    def port(handoff, out, u=unit, t=n):
        return {"unit": u, "tiles": t,
                "kind": "handoff" if handoff else ("layer_output" if out else "layer_input")}

    ins = {params["X_PORT"]: port(params["X_HANDOFF"], False)}
    outs = {}
    if params["OUT_PORT"]:
        outs[params["OUT_PORT"]] = port(params["OUT_HANDOFF"], True)
    if params["RESIDUAL"]:
        ins[params["RES_PORT"]] = port(params["RES_HANDOFF"], False)
        outs[params["RESOUT_PORT"]] = port(params["RESOUT_HANDOFF"], True)
    if params.get("SCALE_PORT"):
        outs[params["SCALE_PORT"]] = port(params["SCALE_HANDOFF"], True, {"dim": 1, "size": 1},
                                          int(params["HIDDEN"]) // int(params["OUT_GROUP"]))
    return {"inputs": ins, "outputs": outs, "tasks": _tasks(params)}


ORDER = ("WIDTH", "HIDDEN", "EPS", "RESIDUAL", "SUM_FMT", "NORM_FMT", "WEIGHT_FMT", "UNIT_OFFSET",
         "PER_HEAD", "HEADS", "HEAD_DIM", "OUT_FMT", "OUT_GROUP", "OUT_SCALE", "OUT_MAX", "OUT_EPS",
         "OUT_IN_FMT", "X_F32", "RES_F32", "OUT_F32", "GAIN_CENTER", "INPUT_SCALE", "GATED", "ALPHA_BUF",
         "ALPHA_CONST", "GATE_CHANNEL", "GATE_Y_FMT", "NEXT_NORM", "NEXT_EPS", "NEXT_WEIGHT_FMT",
         "NEXT_GAIN_CENTER", "NEXT_INPUT_SCALE", "X_PORT", "RES_PORT", "OUT_PORT", "RESOUT_PORT",
         "SCALE_PORT", "X_HANDOFF", "RES_HANDOFF", "OUT_HANDOFF", "RESOUT_HANDOFF", "SCALE_HANDOFF",
         "WEIGHT_PATH", "NEXT_WEIGHT_PATH", "ALPHA_PATH", "BETA_PATH", "THREADS")
NOTES = {
    "WIDTH": "rows per call; one build per width",
    "HIDDEN": "row length (heads * head_dim per head), a multiple of 16",
    "EPS": "variance epsilon",
    "RESIDUAL": "residual input and new_residual output (a fused add, or the gated stream)",
    "SUM_FMT": 'round x + residual to this format before the variance; "" = fp32',
    "NORM_FMT": 'round h * inv to this format before the weight; "" = fp32',
    "WEIGHT_FMT": 'weight element type: "bf16" or "fp32"; "" = no weight',
    "UNIT_OFFSET": "multiply by (1 + w) instead of w",
    "PER_HEAD": "normalise each head of [rows, heads, head_dim] over head_dim",
    "HEADS": "heads per row (PER_HEAD; else 0)",
    "HEAD_DIM": "normalised length per head and weight length (PER_HEAD; else 0)",
    "OUT_FMT": 'normed output format: "" = bf16, else the arch\'s fp8 with a scale output',
    "OUT_GROUP": "columns per quant scale (OUT_FMT)",
    "OUT_SCALE": 'quant scale: "fp32" = max(amax, OUT_EPS) / OUT_MAX, "ue8m0" = power of two above it',
    "OUT_MAX": "the fp8 value the scale maps amax to, and the clamp",
    "OUT_EPS": "amax floor of the quant",
    "OUT_IN_FMT": 'round the normalised value to this before the quant; "" = fp32',
    "X_F32": "X_PORT holds fp32 (else bf16)",
    "RES_F32": "RES_PORT / RESOUT_PORT hold fp32 (else bf16)",
    "OUT_F32": "OUT_PORT holds fp32 (else bf16, or OUT_FMT)",
    "GAIN_CENTER": "fp32 constant added to the weight: w + GAIN_CENTER",
    "INPUT_SCALE": "the weight multiplies x before the statistic: norm(x * w)",
    "GATED": "RESOUT = alpha * residual + beta * norm(x) instead of the fused add",
    "ALPHA_BUF": "alpha is the layer's tensor at ALPHA_PATH (GATED)",
    "ALPHA_CONST": "alpha when not ALPHA_BUF (GATED)",
    "GATE_CHANNEL": "alpha / beta have HIDDEN elements (else one)",
    "GATE_Y_FMT": 'round norm(x) to this before the blend; "" = fp32',
    "NEXT_NORM": "OUT_PORT = the next norm of the stored new stream (GATED)",
    "NEXT_EPS": "the next norm's variance epsilon",
    "NEXT_WEIGHT_FMT": 'the next norm weight\'s element type; "" = no weight',
    "NEXT_GAIN_CENTER": "fp32 constant added to the next norm's weight",
    "NEXT_INPUT_SCALE": "the next norm applies its weight before the statistic",
    "X_PORT": "input port name",
    "RES_PORT": 'residual input port name ("" without RESIDUAL)',
    "OUT_PORT": 'normed output port name ("" for a gated stage returning only the stream)',
    "RESOUT_PORT": 'new residual output port name ("" without RESIDUAL)',
    "SCALE_PORT": 'quant scale output port name ("" without OUT_FMT)',
    "X_HANDOFF": "X_PORT is a hand-off port (wait + sc1 loads)",
    "RES_HANDOFF": "RES_PORT is a hand-off port",
    "OUT_HANDOFF": "OUT_PORT is a hand-off port (sc1 stores + publish)",
    "RESOUT_HANDOFF": "RESOUT_PORT is a hand-off port",
    "SCALE_HANDOFF": "SCALE_PORT is a hand-off port",
    "WEIGHT_PATH": 'the norm weight\'s attribute path on the framework layer ("" = none)',
    "NEXT_WEIGHT_PATH": "the next norm weight's attribute path",
    "ALPHA_PATH": "the gate's alpha tensor path (ALPHA_BUF)",
    "BETA_PATH": "the gate's beta tensor path (GATED)",
    "THREADS": "threads per block, from the skeleton",
}


def render(params):
    """The parameter block of ``stage_rmsnorm.py`` for ``params``."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    for k in ORDER:
        lines.append(f"{k} = {params[k]!r}".ljust(32) + f"# {NOTES[k]}")
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def fill(src, params, *, device_fn=None):
    """``stage_rmsnorm.py``'s source with the parameter block replaced, the ``port_*`` arguments and
    io port literals renamed to the stage's port names (the fused kernel passes ports by name, and
    the gate wants every io call to name a real port), the ``# residual-only`` lines dropped without
    ``RESIDUAL``, the ``# quant-only`` lines without ``OUT_FMT`` and the ``# normed-only`` lines without
    a normed output, and -- with ``device_fn`` -- the device function renamed to the stage's own name."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    if not params.get("RESIDUAL"):
        out = "".join(ln for ln in out.splitlines(keepends=True) if not ln.rstrip().endswith(RESIDUAL_ONLY))
    if not params.get("OUT_FMT"):
        out = "".join(ln for ln in out.splitlines(keepends=True) if not ln.rstrip().endswith(QUANT_ONLY))
    if not params.get("OUT_PORT"):
        out = "".join(ln for ln in out.splitlines(keepends=True) if not ln.rstrip().endswith(NORMED_ONLY))
    for arg, key in PORT_ARGS.items():
        if params.get(key):
            out = re.sub(rf"\b{arg}\b", params[key], out)
    if device_fn and device_fn != "stage_rmsnorm":
        out = re.sub(r"\bstage_rmsnorm\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_rmsnorm.py")) as fh:
        return fh.read()


# fit-params (V2, contract_stage.py fit-params): the values each numerics switch of this template may take,
# framework-agnostic -- only values the template implements (derive still decides per stage, and rejects e.g. an
# fp8 format of another arch). Keys are op_params keys; "@allreduce.round" is the stage's stages.json
# ``allreduce.round`` (op_spec.allreduce.round). Structural facts read off the deployment (strides, block sizes,
# head counts, weight / cache formats, eps, scales) are never candidates. A declaration only: nothing in this
# module reads it.
CANDIDATES = {
    "sum_fmt": FMTS,
    "norm_fmt": FMTS,
    "out_in_fmt": FMTS,
    "out_scale": OUT_SCALES,
    "out_max": tuple(sorted({224.0, *FP8_FINITE_MAX.values()})),   # 224 = vLLM C / Triton quant on FNUZ
    "gate_y_fmt": FMTS,
}
