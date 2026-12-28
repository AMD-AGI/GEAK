"""Template parameters of ``rope_kv``, derived from a stage's ``op_spec.json``.

``derive(op_spec, op_params, gfx=...)`` returns ``{"ok", "params", "reasons", "estimate"}``:

- shapes and port names come from ``op_spec`` (so they cannot drift from ``stages.json``). Two input
  forms: **separate** q / k (/ v) ports ``[rows, heads, dim]``, or one **packed** ``qkv [rows, N]`` port
  whose q / k / v column ranges follow, in that order, from the output shapes ``q_rot [rows, Hq, D]``,
  ``k_rot [rows, Hk, D]``, ``v [rows, Hk, Dv]`` (``N == Hq*D + Hk*D + Hk*Dv``, the backend's
  ``qkv.split([q_size, k_size, v_size])``);
- the numerics switches and the cache geometry come from ``op_params``, which is a statement about the
  **backend**, read off the kernels ``op_spec.native_sources`` names. They are invisible in the op
  signature, so there is no defensible default: a missing one is a rejection, not a guess.

Which keys are required depends on ``kv_write`` (:data:`CONDITIONAL_REQUIRED`): with ``"paged"`` the
stage writes the current token's K / V into the paged cache and the cache keys are required; with
``"none"`` (the cache write is another stage's, e.g. inside the attention call) they are not read.
A packed input additionally needs ``qkv_layout`` (the column order of the packed row). ``cos_sin_src``
(v5, optional, off value "") says the layer holds the cos / sin table in fp32 while the backend reads a
bf16 cast of it (SGLang); the kernel then rounds each element on load. ``pre_norm``
"rms_per_head" (a per-head q / k RMSNorm fused ahead of the rotation) requires its eps, weight format
and rounding points; its weights are ``op_spec.weights`` paths. ``rotary_dim`` 0 is a NoPE stage,
which needs no rope keys (:data:`ROPE_KEYS`) and no positions input.
:func:`required_for` lists the keys for one ``op_params`` (and ``op_spec``).

``ok`` false means the stage is outside the template (``reasons`` says why) and the author writes
the stage from scratch; nothing here falls back to an approximation.
"""

from __future__ import annotations

import ast
import keyword
import os
import re

# cvt_pk_fp8_f32 is the arch's fp8: FNUZ on gfx942, OCP e4m3 on gfx950. A format the arch does not
# have would silently round through the other one.
ARCH_FP8 = {"gfx942": "fp8_e4m3fnuz", "gfx950": "fp8_e4m3"}
KV_FMTS = ("bf16",) + tuple(sorted(set(ARCH_FP8.values())))
ROPE_STYLES = ("neox", "gptj")
COS_SIN_FMTS = ("bf16", "fp32")
# (v5) Where the table the kernel reads comes from, when the layer holds it in another dtype than
# cos_sin_fmt: "" = the layer's table already is cos_sin_fmt; "fp32" = the layer holds an fp32 table
# and the backend reads a bf16 cast of it (SGLang's RotaryEmbedding hands sgl_kernel
# cos_sin_cache_as(bf16), a memoised .to(bf16) copy of its fp32 cos_sin_cache): the kernel loads the
# fp32 element and rounds it to bf16 (RNE, bit-identical to the copy). Only with cos_sin_fmt "bf16";
# a value equal to cos_sin_fmt means the table is stored as read, i.e. "". Optional, off value "".
COS_SIN_SRCS = ("", "fp32")
ROPE_MATHS = ("fp32", "bf16_ops")
K_ROUNDS = ("", "bf16")
# How an fp8 cache element takes the per-tensor fp32 scale: "div" = fp8(x / scale) (an fp32 division
# per element); "mul_recip" = fp8(x * rcp) with rcp = fp32(1 / scale) computed once (v4). "" = no scale.
KV_SCALES = ("", "div", "mul_recip")
# (v4) What the fp8 convert of a "mul_recip" write does with a value past the format's range:
# "satfinite" clamps finite values to +-max (NaN / Inf pass through). Required with "mul_recip" only
# (CONDITIONAL_REQUIRED); the only behaviour this template emits, so anything else is refused.
KV_SATS = ("satfinite",)
FP8_MAX = {"fp8_e4m3fnuz": 240.0, "fp8_e4m3": 448.0}
KV_WRITES = ("paged", "none")
# A per-head RMSNorm of q and k ahead of the rotation (q_norm / k_norm modules over head_dim, or a
# fused qk-norm + rope kernel): "" = none.
PRE_NORMS = ("", "rms_per_head")
PRE_NORM_WEIGHTS = ("", "bf16", "fp32")   # the norm weights' format; "" = a weightless norm
PRE_NORM_FMTS = ("", "bf16")              # x * inv rounded to this before the weight multiply
PRE_NORM_ROUNDS = ("", "bf16")            # the norm's output rounded to this before the rotation
# op_spec weight attribute names (the module name before ".weight") of the q / k norm weights.
Q_NORM_NAMES = ("q_norm", "query_norm", "q_layernorm")
K_NORM_NAMES = ("k_norm", "key_norm", "k_layernorm")
# The packed row's column order the template reads: q heads, then k heads, then v heads, each head
# contiguous (vLLM's qkv.split([q_size, kv_size, kv_size])). A checkpoint-chunked K|V interleave is
# another layout and is refused.
QKV_LAYOUTS = ("q|k|v",)
# Columns per tile of a packed [rows, N] hand-off port: the skeleton's unit for a [w, hidden] port.
QKV_TILE = 16
# Per-thread live state is a handful of fp32 per rotation pair and nothing accumulates: the gate
# measured 22-43 VGPRs and no scratch on gfx942 over the bench shapes (widths 1-4, head dims 64-320,
# packed and separate inputs, with and without the cache write); 48 leaves a margin. The fused pre-norm
# (v3) keeps each row's 1 / rms and the weight loads live across the rotation: the gate measured 28-67
# on the four norm shapes (67: separate inputs, four rows, fp32 weights, the cache write), so 80.
VGPR_EST = 48
VGPR_EST_NORM = 80

# Always required, except that a NoPE stage (rotary_dim 0) has no rotation and so no ROPE_KEYS.
# kv_write "paged" adds the cache keys and pre_norm "rms_per_head" the norm's (CONDITIONAL_REQUIRED);
# a packed input adds qkv_layout (required_for(op_params, op_spec)).
REQUIRED = ("rotary_dim", "rope_style", "cos_sin_fmt", "rope_math", "kv_write", "v_mul", "pre_norm")
ROPE_KEYS = ("rope_style", "cos_sin_fmt", "rope_math")
CONDITIONAL_REQUIRED = {"kv_write": {"paged": ["k_round", "kv_fmt", "kv_scale", "block_size", "kv_strides"],
                                     "none": []},
                        "pre_norm": {"rms_per_head": ["pre_norm_eps", "pre_norm_weight", "pre_norm_fmt",
                                                      "pre_norm_round"],
                                     "": []},
                        # (v4) only read with kv_write "paged" (NESTED_IN)
                        "kv_scale": {"mul_recip": ["kv_sat"], "div": [], "": []}}
# A switch of CONDITIONAL_REQUIRED that is itself only read under another switch's value.
NESTED_IN = {"kv_scale": ("kv_write", "paged")}
REQUIRED_PACKED = ("qkv_layout",)
# The cache layout as element strides of the physical buffer, K at 0 and V at ``v_offset`` within
# one (page, head, position): the same four as decode_attention, which reads what this writes.
STRIDES = ("page", "head", "pos", "v_offset")

# New parameter keys whose "off" value (the behaviour before they existed) is not a falsy one: the
# cache write on, no v multiply, and the template's own port names (no rename).
OFF_VALUES = {"KV_WRITE": ("paged",), "V_MUL": (1.0,), "Q_PORT": ("q",), "K_PORT": ("k",),
              "V_PORT": ("v",), "POS_PORT": ("positions",), "QROT_PORT": ("q_rot",),
              "KROT_PORT": ("k_rot",)}

# op_spec port names the template recognises, per role.
Q_NAMES, K_NAMES, V_NAMES, QKV_NAMES = ("q", "query"), ("k", "key"), ("v", "value"), ("qkv",)
POS_NAMES = ("positions", "position_ids", "pos")
QROT_NAMES, KROT_NAMES = ("q_rot", "query_rot", "q_out"), ("k_rot", "key_rot", "k_out")
VOUT_NAMES = ("v", "value", "v_out", "v_scaled")
# The device function's placeholder argument per port parameter: params.fill renames each to the
# stage's port name and drops the io calls of ports the stage does not have.
PORT_ARGS = {"Q_PORT": "port_q", "K_PORT": "port_k", "V_PORT": "port_v", "QKV_PORT": "port_qkv",
             "POS_PORT": "port_positions", "QROT_PORT": "port_q_rot", "KROT_PORT": "port_k_rot",
             "VOUT_PORT": "port_v_out"}

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)
# The k_rot publish: a stage without a k_rot output must not name that port at all (the stage gate
# checks every io.publish against the stage's outputs), so fill drops the block instead of leaving
# it behind ``if K_OUT``.
K_OUT_RE = re.compile(r"^[ \t]*# --- k_rot hand-off .*?^[ \t]*# --- end of k_rot hand-off ---\n", re.S | re.M)


def _port_re(arg):
    """The io-call blocks of placeholder port ``arg`` (``# --- port <arg> ---`` .. ``# --- end port <arg> ---``)."""
    return re.compile(rf"^[ \t]*# --- port {arg} ---\n.*?^[ \t]*# --- end port {arg} ---\n", re.S | re.M)


def _dims(shape):
    """``"[w, 16, 192]"`` -> ``["w", 16, 192]``; unparseable entries stay strings."""
    out = []
    for p in str(shape).strip("[] ").split(","):
        p = p.strip()
        out.append(int(p) if re.fullmatch(r"\d+", p) else p)
    return out


def _named(xs, *names):
    for n in names:
        for x in xs or []:
            if x.get("name") == n:
                return x
    return None


def _heads(x, what, reasons):
    """``(heads, dim)`` of a ``[rows, heads, dim]`` port, or None with a reason."""
    if x is None:
        reasons.append(f"no {what}")
        return None
    dims = _dims(x.get("shape", ""))
    if len(dims) != 3 or not all(isinstance(z, int) for z in dims[1:]):
        reasons.append(f"{what} {x.get('name')} {x.get('shape')} is not [rows, heads, dim] with constant "
                       f"heads and dim: this template rotates one token per row")
        return None
    return dims[1], dims[2]


def _reserved():
    """Identifiers of the template's code a port name must not shadow once fill renames the
    placeholders (the device function takes its ports as keyword arguments)."""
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
    # the launcher's own address arguments: only read as values there, so a port may take their names
    return out - set(PORT_ARGS.values()) - set(LAUNCHER_ARGS)


LAUNCHER_ARGS = ("q", "k", "v", "qkv", "q_rot", "k_rot", "v_out", "positions")


def _nope(op_params):
    """``rotary_dim`` is given and 0: a NoPE stage (no rotation, no cos / sin table, no positions)."""
    rot = (op_params or {}).get("rotary_dim")
    return not isinstance(rot, bool) and isinstance(rot, (int, float)) and rot == 0


def required_for(op_params, op_spec=None):
    """The op_params keys ``derive`` requires for this ``op_params`` (its ``kv_write``, ``pre_norm``
    and ``rotary_dim``: a NoPE stage needs no rope keys) and, with ``op_spec``, its input form (a
    packed qkv input needs ``qkv_layout``)."""
    keys = [k for k in REQUIRED if not (_nope(op_params) and k in ROPE_KEYS)]
    for switch, by_value in CONDITIONAL_REQUIRED.items():
        outer = NESTED_IN.get(switch)
        if outer and (op_params or {}).get(outer[0]) != outer[1]:
            continue
        keys += [k for k in by_value.get((op_params or {}).get(switch), []) if k not in keys]
    if op_spec is not None and _named(op_spec.get("inputs") or [], *QKV_NAMES) is not None:
        keys += [k for k in REQUIRED_PACKED if k not in keys]
    return keys


def _ports(op_spec, reasons, p):
    """Shapes and port names into ``p``; False when the ports do not fit."""
    ins, outs = op_spec.get("inputs") or [], op_spec.get("outputs") or []
    qkv = _named(ins, *QKV_NAMES)
    p["PACKED"] = qkv is not None
    qo_x = _named(outs, *QROT_NAMES)
    ko_x = _named(outs, *KROT_NAMES)
    in_names = {x.get("name") for x in ins}
    vo_x = next((x for n in VOUT_NAMES for x in outs if x.get("name") == n and n not in in_names), None)
    pos = _named(ins, *POS_NAMES)
    # positions are read only to rotate: a NoPE stage may have none (derive checks it against rotary_dim)
    if pos is not None and pos.get("dtype") not in ("int64", "torch.int64", "i64"):
        reasons.append(f"positions is {pos.get('dtype')}; the template reads int64 positions")
    qo = _heads(qo_x, "rotated query output (named q_rot)", reasons)
    ko = _heads(ko_x, "rotated key output", reasons) if ko_x is not None else None
    vo = _heads(vo_x, "value output", reasons) if vo_x is not None else None
    known = [x for x in (qo_x, ko_x, vo_x) if x is not None]
    extra = [x.get("name") for x in outs if not any(x is y for y in known)]
    if extra:
        reasons.append(f"outputs {extra} are not q_rot / k_rot / v: the template produces nothing else")
    order = [x.get("name") for x in outs]
    want = [x.get("name") for x in known]
    if not extra and order != want:
        reasons.append(f"outputs are in the order {order}; the template returns them as {want}")
    if p["PACKED"]:
        if _named(ins, *(Q_NAMES + K_NAMES + V_NAMES)) is not None:
            reasons.append("both a packed qkv input and separate q / k / v inputs")
        dims = _dims(qkv.get("shape", ""))
        if len(dims) != 2 or not isinstance(dims[1], int):
            reasons.append(f"packed input {qkv.get('name')} {qkv.get('shape')} is not [rows, N] with a constant N")
        if ko is None or vo is None:
            reasons.append("a packed qkv input needs k_rot and v outputs: their shapes give the k and v "
                           "column ranges of the packed row (and the stage would otherwise drop k / v)")
        if reasons:
            return False
        p["N_Q_HEADS"], p["HEAD_DIM"] = qo
        p["N_KV_HEADS"], kdim = ko
        vh, p["V_DIM"] = vo
        p["QKV_N"] = dims[1]
        p["Q_OFF"], p["K_OFF"] = 0, p["N_Q_HEADS"] * p["HEAD_DIM"]
        p["V_OFF"] = p["K_OFF"] + p["N_KV_HEADS"] * p["HEAD_DIM"]
        if kdim != p["HEAD_DIM"]:
            reasons.append(f"k head dim {kdim} != q head dim {p['HEAD_DIM']}: the template rotates both with one "
                           f"rotary_dim")
        if vh != p["N_KV_HEADS"]:
            reasons.append(f"v has {vh} heads, k {p['N_KV_HEADS']}")
        need = p["V_OFF"] + p["N_KV_HEADS"] * p["V_DIM"]
        if p["QKV_N"] != need:
            reasons.append(f"packed input {qkv.get('name')} has {p['QKV_N']} columns, the outputs need "
                           f"{p['N_Q_HEADS']}x{p['HEAD_DIM']} + {p['N_KV_HEADS']}x{p['HEAD_DIM']} + "
                           f"{p['N_KV_HEADS']}x{p['V_DIM']} = {need}: a padded or chunk-interleaved K|V layout "
                           f"is not the q|k|v split this template reads")
        if p["QKV_N"] % QKV_TILE:
            reasons.append(f"packed input has {p['QKV_N']} columns, not a multiple of the skeleton's "
                           f"{QKV_TILE}-column tile")
        p["Q_PORT"] = p["K_PORT"] = p["V_PORT"] = ""
        p["QKV_PORT"] = qkv["name"]
    else:
        qh = _heads(_named(ins, *Q_NAMES), "query input (named q / query) or packed input (named qkv)", reasons)
        kh = _heads(_named(ins, *K_NAMES), "key input (named k / key)", reasons)
        v_x = _named(ins, *V_NAMES)
        vh = _heads(v_x, "value input", reasons) if v_x is not None else None
        if reasons:
            return False
        p["N_Q_HEADS"], p["HEAD_DIM"] = qh
        p["N_KV_HEADS"], kdim = kh
        p["V_DIM"] = vh[1] if vh else (vo[1] if vo else 0)
        p["QKV_N"] = p["Q_OFF"] = p["K_OFF"] = p["V_OFF"] = 0
        if vh is not None and vh[0] != p["N_KV_HEADS"]:
            reasons.append(f"v has {vh[0]} heads, k {p['N_KV_HEADS']}")
        if kdim != p["HEAD_DIM"]:
            reasons.append(f"k head dim {kdim} != q head dim {p['HEAD_DIM']}: the template rotates both with one "
                           f"rotary_dim and writes K with the q head dim")
        if qo != qh:
            reasons.append(f"q_rot is {qo}, q {qh}: rope keeps the shape")
        if vo is not None and vh is None:
            reasons.append("a v output needs a v input")
        elif vo is not None and vo != vh:
            reasons.append(f"v output is {vo}, v {vh}: the template passes v through")
        p["Q_PORT"] = _named(ins, *Q_NAMES)["name"]
        p["K_PORT"] = _named(ins, *K_NAMES)["name"]
        p["V_PORT"] = v_x["name"] if v_x is not None else ""
        p["QKV_PORT"] = ""
    p["K_OUT"] = ko is not None
    if ko is not None and ko != (p["N_KV_HEADS"], p["HEAD_DIM"]):
        reasons.append(f"k_rot is {ko}, k {(p['N_KV_HEADS'], p['HEAD_DIM'])}: rope keeps the shape")
    p["V_OUT"] = vo is not None
    if p["N_Q_HEADS"] % p["N_KV_HEADS"]:
        reasons.append(f"{p['N_Q_HEADS']} query heads do not divide into {p['N_KV_HEADS']} kv heads")
    p["POS_PORT"] = pos["name"] if pos is not None else ""
    p["QROT_PORT"] = qo_x["name"]
    p["KROT_PORT"] = ko_x["name"] if ko_x is not None else ""
    p["VOUT_PORT"] = vo_x["name"] if vo_x is not None else ""
    bad = sorted({p[k] for k in PORT_ARGS if p[k]} & _reserved()
                 | {p[k] for k in PORT_ARGS if p[k] and (not p[k].isidentifier() or keyword.iskeyword(p[k]))})
    if bad:
        reasons.append(f"port name(s) {bad} are not identifiers or clash with names in the template's code "
                       f"(the device function takes its ports as keyword arguments)")
    return True


def verify_reasons(p, q_per_req):
    """Why a chain verify step of ``q_per_req`` (Q) token rows per request cannot run ([] = it can). Every row is
    one token at its own position (``positions[i]``) with its own cache slot (``slot_mapping[i]``), independent of
    the other rows: a verify step's T = R x Q token rows are exactly T rows of this template (no expansion), so
    only Q must divide the width."""
    if q_per_req is None or q_per_req == 1 and not isinstance(q_per_req, bool):
        return []
    if isinstance(q_per_req, bool) or not isinstance(q_per_req, int) or q_per_req < 1:
        return [f"q_per_req {q_per_req!r}: query tokens per request must be an int >= 1"]
    if p and int(p.get("WIDTH", 1)) % q_per_req:
        return [f"q_per_req {q_per_req}: width {p.get('WIDTH')} is not R requests x {q_per_req} tokens "
                f"(width % q_per_req != 0)"]
    return []


def derive(op_spec, op_params, *, gfx="gfx942", width=None, q_per_req=None):
    """``{"ok", "params", "reasons", "estimate"}``. ``q_per_req`` (Q, a chain verify step of ``width`` = R x Q
    token rows): accepted when Q divides the width -- every row is one token at its own position and slot
    (:func:`verify_reasons`); Q is not a parameter."""
    d = _derive(op_spec, op_params, gfx=gfx, width=width)
    vr = verify_reasons(d["params"], q_per_req)
    if vr:
        d = dict(d, ok=False, reasons=list(d["reasons"]) + vr)
    return d


def _derive(op_spec, op_params, *, gfx="gfx942", width=None):
    reasons, p = [], {}
    if not _ports(op_spec, reasons, p) or reasons:
        return {"ok": False, "params": p if "N_Q_HEADS" in p else {}, "reasons": reasons, "estimate": {}}
    widths = [int(w) for w in op_spec.get("widths") or [1]]
    p["WIDTH"] = int(width if width is not None else widths[0])

    kvw = op_params.get("kv_write")
    if kvw is not None and kvw not in KV_WRITES:
        reasons.append(f"kv_write {kvw!r} is not one of {KV_WRITES}")
        kvw = None
    pn = (op_params["pre_norm"] or "") if "pre_norm" in op_params else None
    if pn is not None:
        if pn not in PRE_NORMS:
            reasons.append(f"pre_norm {pn!r} is not one of {PRE_NORMS}")
            pn = None
    sel = {"kv_write": kvw} if kvw else {}
    if pn is not None:
        sel["pre_norm"] = pn
    if "rotary_dim" in op_params:
        sel["rotary_dim"] = op_params["rotary_dim"]
    if kvw == "paged" and (op_params.get("kv_scale") or "") in KV_SCALES:
        sel["kv_scale"] = op_params.get("kv_scale") or ""
    missing = [k for k in required_for(sel, op_spec) if k not in op_params]
    if kvw is None and "kv_write" in op_params:
        missing = [k for k in missing if k != "kv_write"]
    if pn is None and "pre_norm" in op_params:
        missing = [k for k in missing if k != "pre_norm"]
    if missing:
        reasons.append(f"op_params is missing {missing}: these are facts about the backend "
                       f"(read them off the kernels op_spec.native_sources names), and a wrong "
                       f"guess is a wrong cache or a percent of error, so the template refuses to default them")
    if reasons:
        return {"ok": False, "params": p, "reasons": reasons, "estimate": {}}
    p["KV_WRITE"] = kvw
    write = kvw == "paged"
    if write and int(op_spec.get("tp") or 1) > 1:
        # U1: the multi-rank bench sums row-parallel partials; a cache write per rank is not modelled there
        return {"ok": False, "params": p, "estimate": {}, "reasons": [
            f"kv_write 'paged' on a tp {op_spec.get('tp')} stage: a cache write across ranks is not in the template "
            f"(the attention cut keeps it in a tp 1 stage per rank)"]}

    p["ROT_DIM"] = int(op_params["rotary_dim"])
    if not (0 <= p["ROT_DIM"] <= p["HEAD_DIM"]) or p["ROT_DIM"] % 2:
        reasons.append(f"rotary_dim {p['ROT_DIM']} is not an even number in [0, {p['HEAD_DIM']}] "
                       f"(0: a NoPE stage)")
    switches = []
    if p["ROT_DIM"]:
        style = op_params["rope_style"]
        if style not in ROPE_STYLES:
            reasons.append(f"rope_style {style!r} is not one of {ROPE_STYLES} (multi-section / interleaved mrope "
                           f"and a rotation offset are other templates)")
        p["NEOX"] = style == "neox"
        switches += [("cos_sin_fmt", "COS_SIN_FMT", COS_SIN_FMTS), ("rope_math", "ROPE_MATH", ROPE_MATHS)]
        _cos_sin_src(op_params, p, reasons)
        if not p["POS_PORT"]:
            reasons.append("no positions input (named positions / position_ids / pos): the rotation reads "
                           "the cos / sin row at each row's position")
    else:
        # NoPE: no rotation, so no table, no rope numerics and no positions are read; given ones are ignored
        p.update(NEOX=False, COS_SIN_FMT="", COS_SIN_SRC="", ROPE_MATH="")
    if write:
        switches += [("k_round", "K_ROUND", K_ROUNDS), ("kv_scale", "KV_SCALE", KV_SCALES)]
    else:
        # nothing is written: the cache parameters are not facts of this stage, and stay off
        p.update(K_ROUND="", KV_SCALE="", KV_FMT="", BLOCK_SIZE=0, KV_PAGE_STRIDE=0, KV_HEAD_STRIDE=0,
                 KV_POS_STRIDE=0, KV_V_OFFSET=0)
    for key, name, allowed in switches:
        val = op_params[key] or ""
        if val not in allowed:
            reasons.append(f"{key} {val!r} is not one of {allowed}")
        p[name] = val

    vm = op_params["v_mul"]
    if isinstance(vm, bool) or not isinstance(vm, (int, float)) or not vm == vm or vm in (float("inf"), float("-inf")):
        reasons.append(f"v_mul {vm!r} is not a finite number (1.0: v is not multiplied)")
        vm = 1.0
    p["V_MUL"] = float(vm)
    if p["V_MUL"] != 1.0 and not p["V_OUT"] and not write:
        reasons.append(f"v_mul {p['V_MUL']} but the stage neither hands v off nor writes it to the cache")
    if p["PACKED"]:
        lay = op_params["qkv_layout"]
        if lay not in QKV_LAYOUTS:
            reasons.append(f"qkv_layout {lay!r} is not one of {QKV_LAYOUTS}: the template reads q, k, v as "
                           f"three contiguous column ranges of the packed row")
    if write:
        if not p["V_DIM"]:
            reasons.append("kv_write 'paged' needs v: the stage writes the current token's V")
        kv = op_params["kv_fmt"] or ""
        if kv not in KV_FMTS:
            reasons.append(f"kv_fmt {kv!r} is not one of {KV_FMTS}")
        elif kv.startswith("fp8") and kv != ARCH_FP8.get(gfx):
            reasons.append(f"kv_fmt {kv!r} is not {gfx}'s fp8 ({ARCH_FP8.get(gfx)}): the hardware convert "
                           f"this template emits would round through the other format")
        p["KV_FMT"] = kv
        if kv == "bf16" and p["KV_SCALE"]:
            reasons.append("kv_scale is set on a bf16 cache: the backends read here scale only an fp8 cache")
        if p["KV_SCALE"] == "mul_recip":
            sat = op_params["kv_sat"]
            if sat not in KV_SATS:
                reasons.append(f"kv_sat {sat!r} is not one of {KV_SATS}: the template's 'mul_recip' write clamps "
                               f"finite values to the fp8 range before the convert (SATFINITE); a convert that "
                               f"overflows to NaN or wraps is another backend")
        elif op_params.get("kv_sat") not in (None, ""):
            reasons.append(f"kv_sat {op_params.get('kv_sat')!r} with kv_scale {p['KV_SCALE']!r}: the template "
                           f"clamps only its 'mul_recip' write; its '{p['KV_SCALE']}' write converts unclamped "
                           f"(an overflow becomes NaN), so a saturating backend of that write is another variant")
        p["BLOCK_SIZE"] = int(op_params["block_size"])
        if p["BLOCK_SIZE"] <= 0:
            reasons.append(f"block_size {p['BLOCK_SIZE']} must be positive")
        st = op_params["kv_strides"]
        if not isinstance(st, dict) or sorted(st) != sorted(STRIDES) or not all(
                isinstance(st[k], int) and st[k] >= 0 for k in STRIDES):
            reasons.append(f"kv_strides {st!r} is not {{{', '.join(STRIDES)}}} of non-negative ints: a "
                           f"layout this template cannot address (V in another allocation, an x-packed or "
                           f"shuffled page) has no such four strides and needs another template")
            st = dict.fromkeys(STRIDES, 0)
        p["KV_PAGE_STRIDE"], p["KV_HEAD_STRIDE"] = st["page"], st["head"]
        p["KV_POS_STRIDE"], p["KV_V_OFFSET"] = st["pos"], st["v_offset"]
        if p["KV_PAGE_STRIDE"] and p["KV_POS_STRIDE"]:
            if p["KV_V_OFFSET"] < p["HEAD_DIM"]:
                reasons.append(f"kv_strides put V at element {p['KV_V_OFFSET']}, inside K's "
                               f"{p['HEAD_DIM']} dims of the same position")
            if p["KV_PAGE_STRIDE"] < p["BLOCK_SIZE"] * p["KV_POS_STRIDE"]:
                reasons.append(f"kv_strides page {p['KV_PAGE_STRIDE']} is shorter than block_size "
                               f"{p['BLOCK_SIZE']} positions of stride {p['KV_POS_STRIDE']}")
        else:
            reasons.append("kv_strides page and pos must be positive")
    _pre_norm(op_spec, op_params, p, reasons, pn, write)
    sk = op_spec.get("skeleton") or {}
    p["THREADS"] = int(sk.get("threads") or op_params.get("threads") or 256)
    if p["THREADS"] % 64 or p["THREADS"] < 64:
        reasons.append(f"THREADS {p['THREADS']} is not a positive multiple of 64")

    kv_tasks = _kv_tasks(p)
    est = {"vgpr": VGPR_EST_NORM if p["PRE_NORM"] else VGPR_EST, "lds_bytes": 0, "scratch_bytes": 0, "threads": p["THREADS"],
           # One task per query head over all rows (the tile unit of a [rows, heads, dim] port); without
           # the cache write, one more per kv head for k_rot / v.
           "tasks": p["N_Q_HEADS"] + kv_tasks,
           # With the cache write each kv head's k rotation and write is repeated by its GROUP
           # query-head tasks; without it a kv head is one task.
           "k_redundancy": p["N_Q_HEADS"] // max(1, p["N_KV_HEADS"]) if write else 1}
    budget = (sk.get("budget") or {}).get("vgpr")
    if budget and est["vgpr"] > int(budget):
        reasons.append(f"estimated {est['vgpr']} VGPRs over the skeleton's budget {budget}")
    return {"ok": not reasons, "params": p, "reasons": reasons, "estimate": est}


def _cos_sin_src(op_params, p, reasons):
    """``COS_SIN_SRC`` (v5): the dtype of the layer's table when the kernel reads a cast of it.

    "" (absent, None or equal to ``cos_sin_fmt``: the table is stored as read) or "fp32" with
    ``cos_sin_fmt`` "bf16" (the layer's fp32 table, each element rounded to bf16 on load). Anything
    else -- a bf16 table read as fp32, another dtype -- is not a backend read here and is refused."""
    src = op_params.get("cos_sin_src") or ""
    fmt = op_params.get("cos_sin_fmt") or ""
    if src == fmt:
        src = ""
    if src not in COS_SIN_SRCS:
        reasons.append(f"cos_sin_src {src!r} is not one of {COS_SIN_SRCS} (or cos_sin_fmt {fmt!r} itself)")
        src = ""
    elif src == "fp32" and fmt != "bf16":
        reasons.append(f"cos_sin_src 'fp32' rounds the layer's fp32 table to bf16 on load; with cos_sin_fmt "
                       f"{fmt!r} the kernel would not read what the backend reads")
        src = ""
    p["COS_SIN_SRC"] = src


def _norm_module(path):
    """The module name of a weight attribute path: ``self_attn.q_norm.weight`` -> ``q_norm``."""
    parts = str(path).split(".")
    return parts[-2] if len(parts) > 1 and parts[-1] == "weight" else parts[-1]


def _pre_norm(op_spec, op_params, p, reasons, pn, write):
    """The fused per-head RMSNorm of q and k ahead of the rotation (``pre_norm``) and its weights.

    The norm's numerics are op_params (backend facts); its weights are op_spec weights (attribute
    paths on the layer) and must agree with ``pre_norm_weight``: a q / k norm weight in the op_spec
    with ``pre_norm`` "" would be a norm silently dropped, and is refused."""
    p["PRE_NORM"] = pn
    if pn:
        eps = op_params["pre_norm_eps"]
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not 0 < eps < float("inf"):
            reasons.append(f"pre_norm_eps {eps!r} is not a positive finite number (the norm module's "
                           f"variance_epsilon)")
            eps = 0.0
        p["PRE_NORM_EPS"] = float(eps)
        for key, name, allowed in (("pre_norm_weight", "PRE_NORM_W", PRE_NORM_WEIGHTS),
                                   ("pre_norm_fmt", "PRE_NORM_FMT", PRE_NORM_FMTS),
                                   ("pre_norm_round", "PRE_NORM_ROUND", PRE_NORM_ROUNDS)):
            val = op_params[key] or ""
            if val not in allowed:
                reasons.append(f"{key} {val!r} is not one of {allowed}")
            p[name] = val
        if not p["PRE_NORM_W"] and p["PRE_NORM_FMT"]:
            reasons.append("pre_norm_fmt rounds x * inv before the weight multiply; a weightless norm has "
                           "none (its one rounding is pre_norm_round or the store): pre_norm_fmt must be ''")
        if not p["PRE_NORM_ROUND"] and p["ROPE_MATH"] == "bf16_ops":
            reasons.append("pre_norm_round '' (the norm's fp32 output straight into the rotation, a fused "
                           "kernel) with rope_math 'bf16_ops' (a torch rope on bf16 tensors) is not a backend: "
                           "the torch rope reads the norm module's stored output")
    else:
        p.update(PRE_NORM_EPS=0.0, PRE_NORM_W="", PRE_NORM_FMT="", PRE_NORM_ROUND="")
    weights = [str(w) for w in op_spec.get("weights") or []]
    qw = [w for w in weights if _norm_module(w) in Q_NORM_NAMES]
    kw = [w for w in weights if _norm_module(w) in K_NORM_NAMES]
    # Other layer tensors a Contract lists (the rotary table, self_attn.rotary_emb.cos_sin_cache, which
    # mk_stage finds itself) are not this function's business.
    p["Q_NORM_PATH"] = p["K_NORM_PATH"] = ""
    if not pn:
        if qw or kw:
            reasons.append(f"op_spec lists the q / k norm weights {qw + kw} but pre_norm is '': the stage's cut "
                           f"includes a norm the backend facts do not describe (pre_norm 'rms_per_head')")
        return
    read_k = write or p["K_OUT"]
    if not p["PRE_NORM_W"]:
        if qw or kw:
            reasons.append(f"pre_norm_weight '' (a weightless norm) but op_spec lists the weights {qw + kw}")
        return
    if len(qw) != 1:
        reasons.append(f"pre_norm_weight {p['PRE_NORM_W']!r} needs exactly one q norm weight in op_spec.weights "
                       f"(a module named {Q_NORM_NAMES}); got {qw}")
    else:
        p["Q_NORM_PATH"] = qw[0]
    if read_k and len(kw) != 1:
        reasons.append(f"pre_norm_weight {p['PRE_NORM_W']!r} with k rotated needs exactly one k norm weight in "
                       f"op_spec.weights (a module named {K_NORM_NAMES}); got {kw}")
    elif not read_k and kw:
        reasons.append(f"op_spec lists the k norm weight {kw} but the stage neither hands k off nor writes it")
    elif kw:
        p["K_NORM_PATH"] = kw[0]


def _kv_tasks(params):
    """Tasks for k_rot / v beyond the query heads: one per kv head when nothing is written to the
    cache and the stage hands either off (with the cache write the query-head tasks do it)."""
    if params["KV_WRITE"] == "paged" or not (params["K_OUT"] or params["V_OUT"]):
        return 0
    return int(params["N_KV_HEADS"])


def skeleton_ports(params):
    """The ports as a layer skeleton tiles them: a ``[rows, heads, dim]`` port moves one head (all
    rows) at a time, a packed ``[rows, N]`` input 16 columns at a time; ``positions`` is a layer
    input, read whole. Task ``h < N_Q_HEADS`` owns query head ``h`` and publishes ``q_rot[h]`` once.
    With the cache write, ``k_rot`` / ``v`` tile ``g`` is published by the task of head ``g * GROUP``;
    without it, by task ``N_Q_HEADS + g``."""
    unit = {"dim": 1, "size": 1}
    nq, nk = int(params["N_Q_HEADS"]), int(params["N_KV_HEADS"])
    if params["PACKED"]:
        ins = {params["QKV_PORT"]: {"unit": {"dim": 1, "size": QKV_TILE},
                                    "tiles": int(params["QKV_N"]) // QKV_TILE, "kind": "handoff"}}
    else:
        ins = {params["Q_PORT"]: {"unit": unit, "tiles": nq, "kind": "handoff"},
               params["K_PORT"]: {"unit": unit, "tiles": nk, "kind": "handoff"}}
        if params["V_PORT"]:
            ins[params["V_PORT"]] = {"unit": unit, "tiles": nk, "kind": "handoff"}
    if params["POS_PORT"]:
        # (a NoPE stage may have no positions input)
        ins[params["POS_PORT"]] = {"unit": {"dim": 0, "size": int(params["WIDTH"])}, "tiles": 1,
                                   "kind": "layer_input"}
    outs = {params["QROT_PORT"]: {"unit": unit, "tiles": nq, "kind": "handoff"}}
    if params["K_OUT"]:
        outs[params["KROT_PORT"]] = {"unit": unit, "tiles": nk, "kind": "handoff"}
    if params["V_OUT"]:
        outs[params["VOUT_PORT"]] = {"unit": unit, "tiles": nk, "kind": "handoff"}
    return {"inputs": ins, "outputs": outs, "tasks": nq + _kv_tasks(params)}


ORDER = ("WIDTH", "N_Q_HEADS", "N_KV_HEADS", "HEAD_DIM", "V_DIM", "ROT_DIM", "NEOX", "COS_SIN_FMT",
         "COS_SIN_SRC", "ROPE_MATH", "K_ROUND", "K_OUT", "KV_FMT", "KV_SCALE", "BLOCK_SIZE",
         "KV_PAGE_STRIDE", "KV_HEAD_STRIDE", "KV_POS_STRIDE", "KV_V_OFFSET",
         "KV_WRITE", "V_MUL", "V_OUT", "PACKED", "QKV_N", "Q_OFF", "K_OFF", "V_OFF",
         "Q_PORT", "K_PORT", "V_PORT", "QKV_PORT", "POS_PORT", "QROT_PORT", "KROT_PORT", "VOUT_PORT",
         "PRE_NORM", "PRE_NORM_EPS", "PRE_NORM_W", "PRE_NORM_FMT", "PRE_NORM_ROUND", "Q_NORM_PATH",
         "K_NORM_PATH", "THREADS")
NOTES = {
    "WIDTH": "decode rows per call; one build per width",
    "N_Q_HEADS": "query heads on this rank",
    "N_KV_HEADS": "kv heads on this rank; GROUP = N_Q_HEADS // N_KV_HEADS",
    "HEAD_DIM": "q / k head dim",
    "V_DIM": "v head dim (0: the stage has no v)",
    "ROT_DIM": "leading dims rotated; the rest pass through",
    "NEOX": "True: halves (x[i], x[i + ROT_DIM/2]); False: GPT-J pairs (x[2i], x[2i+1])",
    "COS_SIN_FMT": "element format of the [max_pos, ROT_DIM] cos | sin table",
    "COS_SIN_SRC": '"fp32": the layer\'s table is fp32, each element rounded to COS_SIN_FMT on load; "" = stored as read',
    "ROPE_MATH": '"fp32": one rounding at the store; "bf16_ops": every op rounded to bf16',
    "K_ROUND": 'round k_rot to this before the cache quantisation; "" = keep fp32',
    "K_OUT": "also hand off k_rot",
    "KV_FMT": "KV cache element format",
    # (the note stays as v3 wrote it: the rendered block of every existing stage must not change; v4's
    # "mul_recip" = x * fp32(1 / scale), saturated, is documented at KV_SCALES and in template.md)
    "KV_SCALE": '"div": cache = x / scale (fp8 cache); "" = no scale',
    "BLOCK_SIZE": "KV positions per page",
    "KV_PAGE_STRIDE": "cache elements between consecutive pages",
    "KV_HEAD_STRIDE": "cache elements between kv heads of one position",
    "KV_POS_STRIDE": "cache elements between positions of one page",
    "KV_V_OFFSET": "cache elements from K[page, head, pos, 0] to V[page, head, pos, 0]",
    "KV_WRITE": '"paged": write the current K / V into the cache; "none": no cache access',
    "V_MUL": "v = bf16(fp32(v) * fp32(V_MUL)) before its hand-off / cache write; 1.0 = untouched",
    "V_OUT": "also hand off v",
    "PACKED": "q / k / v are column ranges of one [rows, QKV_N] input",
    "QKV_N": "columns of the packed input (0: separate inputs)",
    "Q_OFF": "first column of q in the packed row",
    "K_OFF": "first column of k in the packed row",
    "V_OFF": "first column of v in the packed row",
    "Q_PORT": "query input port",
    "K_PORT": "key input port",
    "V_PORT": 'value input port ("": none)',
    "QKV_PORT": 'packed input port ("": separate inputs)',
    "POS_PORT": "positions input port (layer input)",
    "QROT_PORT": "rotated query output port",
    "KROT_PORT": 'rotated key output port ("": none)',
    "VOUT_PORT": 'value output port ("": none)',
    "PRE_NORM": '"rms_per_head": RMSNorm each q / k head over HEAD_DIM before the rotation; "" = none',
    "PRE_NORM_EPS": "the norm's epsilon: inv = rsqrt(sum(x^2) / HEAD_DIM + eps)",
    "PRE_NORM_W": 'format of the q / k norm weights ("": a weightless norm)',
    "PRE_NORM_FMT": 'round x * inv to this before the weight multiply; "" = keep fp32',
    "PRE_NORM_ROUND": 'round the norm output to this before the rotation; "" = fp32 into the rotation',
    "Q_NORM_PATH": 'the q norm weight\'s attribute path on the layer ("": none)',
    "K_NORM_PATH": 'the k norm weight\'s attribute path on the layer ("": none)',
    "THREADS": "threads per block, from the skeleton",
}


def render(params):
    """The parameter block of ``stage_rope_kv.py`` for ``params``."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    for k in ORDER:
        lines.append(f"{k} = {params[k]!r}".ljust(32) + f"# {NOTES[k]}")
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def fill(src, params, *, device_fn=None):
    """``stage_rope_kv.py``'s source with the parameter block replaced, the io calls of ports the
    stage does not have removed (the stage gate checks every io call against the stage's ports;
    without ``K_OUT`` that includes the k_rot publish block), the placeholder port arguments and io
    port literals renamed to the stage's port names, and -- with ``device_fn`` -- the device function
    renamed to the stage's own name."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    if not K_OUT_RE.search(src):
        raise ValueError("the template source has no '# --- k_rot hand-off ... end of k_rot hand-off' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    if not params.get("K_OUT"):
        out = K_OUT_RE.sub("", out)
    for key, arg in PORT_ARGS.items():
        if not params[key]:
            out = _port_re(arg).sub("", out)
    for key, arg in PORT_ARGS.items():
        if params[key]:
            out = re.sub(rf"\b{arg}\b", params[key], out)
    if device_fn and device_fn != "stage_rope_kv":
        out = re.sub(r"\bstage_rope_kv\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_rope_kv.py")) as fh:
        return fh.read()


# fit-params (V2, contract_stage.py fit-params): the values each numerics switch of this template may take,
# framework-agnostic -- only values the template implements (derive still decides per stage, and rejects e.g. an
# fp8 format of another arch). Keys are op_params keys; "@allreduce.round" is the stage's stages.json
# ``allreduce.round`` (op_spec.allreduce.round). Structural facts read off the deployment (strides, block sizes,
# head counts, weight / cache formats, eps, scales) are never candidates. A declaration only: nothing in this
# module reads it.
CANDIDATES = {
    "cos_sin_fmt": COS_SIN_FMTS,
    "rope_math": ROPE_MATHS,
    "k_round": K_ROUNDS,
    "kv_scale": KV_SCALES,
    "pre_norm_fmt": PRE_NORM_FMTS,
    "pre_norm_round": PRE_NORM_ROUNDS,
}
