"""Template parameters of ``delta_rule_decode``, derived from a stage's ``op_spec.json``.

``derive(op_spec, op_params, gfx=...)`` returns ``{"ok", "params", "reasons", "estimate"}``:

- shapes and port names come from ``op_spec`` (so they cannot drift from ``stages.json``): the
  post-conv ``q`` / ``k`` ``[rows, Hk, dk]`` and ``v`` ``[rows, Hv, dv]`` inputs (separate ports), the
  raw decay gate ``a`` (``[rows, Hv]`` per head, ``[rows, Hv, dk]`` / ``[rows, Hv*dk]`` per channel), the
  raw write strength ``b`` ``[rows, Hv]``, the output gate ``z`` ``[rows, Hv, dv]`` (or flat) and one
  output ``[rows, Hv, dv]`` or ``[rows, Hv*dv]``;
- the numerics switches and the state geometry come from ``op_params``, a statement about the
  **backend** read off the kernels ``op_spec.native_sources`` names. They are invisible in the op
  signature, so there is no defensible default: a missing one is a rejection, not a guess.

Which keys are required depends on two switches (:data:`CONDITIONAL_REQUIRED`): ``gate_fn``
``"softplus"`` needs ``softplus_threshold``, ``"lower_bound_sigmoid"`` needs ``gate_lower_bound``;
``qk_norm`` ``"l2"`` needs ``l2norm_eps``. :func:`required_for` lists the keys for one ``op_params``.

The recurrent state is not a port: it is a per-sequence tensor indexed by the row's state slot
(``op_params["state_strides"]``: element strides ``slot / head / row / col`` of ``S[slot, h, i, j]``,
``i`` the v index and ``j`` the k index), read and written in place by the stage.

``ok`` false means the stage is outside the template (``reasons`` says why) and the author writes
the stage from scratch; nothing here falls back to an approximation.
"""

from __future__ import annotations

import ast
import keyword
import os
import re

WAVE = 64
# Columns per tile of a flat [rows, N] hand-off port: the skeleton's unit for a [w, hidden] port.
FLAT_TILE = 16
GATE_GRANULARITIES = ("head", "channel")
GATE_FNS = ("softplus", "lower_bound_sigmoid")
BETA_FNS = ("sigmoid", "none")
QK_NORMS = ("l2", "none")
STATE_FMTS = ("fp32", "bf16")
O_FMTS = ("", "bf16")
NORM_ACTS = ("silu", "sigmoid")
PARAM_FMTS = ("bf16", "fp32")
# Value head h reads k head h // (Hv / Hk) (FLA: ``i_h = i_hv // (HV // H)``). Another mapping would
# read the wrong k head and still look plausible, so it is a fact the table states.
HEAD_MAPS = ("block",)
# The causal conv1d short-conv update in this stage ("in_kernel") is not implemented: its state is a
# second recurrent tensor whose q / k channels are shared by GROUP value heads (one owner per channel
# would be needed). The template takes post-conv q / k / v ("separate").
CONVS = ("separate",)
# Largest dk (64 x MAX_KPL) and v rows per wave the row-blocked loop is written for.
MAX_KPL = 4
MAX_ROWS_PER_WAVE = 64
# Per-lane live VGPRs (v2 lane layout): per decode row whose loads are in flight together (min(width,
# ROW_AHEAD)), the lane's CPL state values, q, k and decays, the v element, offsets and the row dots;
# plus a base (addresses, the finisher's prefetched z / norm weight, loop state). Calibrated on the
# U5 ISA dumps (gfx942, 256 threads, CPL 8 / 4): measured 64 (CPL 8, head gate, 1 row), 96 (CPL 8, head
# gate, 2 rows), 96 (CPL 8, channel gate, 2 rows), 93 (CPL 4, channel gate, 2 rows, scalar state
# accesses); the formula gives 64, 96, 96, 96 (template.md "Resources"). Lanes with more than 8 columns
# (dk 256, or ROW_BLOCK 8 at dk 128) add VGPR_PER_EXTRA_COL per column and row -- not measured.
VGPR_BASE = 32
VGPR_PER_ROW = 32
VGPR_PER_EXTRA_COL = 4
LDS_LIMIT = 65536
# U5: a value head is split over VSPLIT blocks by state rows (v index). derive takes the largest power
# of two up to VSPLIT_MAX that leaves each wave VSPLIT_MIN_ROWS rows (measured: U5 REPORT).
VSPLIT_MAX = 16
VSPLIT_MIN_ROWS = 4
# v2 lane layout: a state row over 64 / ROW_BLOCK lanes, each with dk ROW_BLOCK / 64 contiguous columns.
MAX_COLS_PER_LANE = 16

REQUIRED = ("gate_granularity", "gate_fn", "beta_fn", "qk_norm", "scale", "state_fmt", "state_strides",
            "pad_index_max", "o_fmt", "norm_eps", "norm_act", "norm_weight_fmt", "dt_bias_fmt",
            "head_map", "conv")
CONDITIONAL_REQUIRED = {"gate_fn": {"softplus": ["softplus_threshold"],
                                    "lower_bound_sigmoid": ["gate_lower_bound"]},
                        "qk_norm": {"l2": ["l2norm_eps"], "none": []}}
# S[slot, h, i, j] at slot * slot + h * head + i * row + j * col elements (i: v index, j: k index).
STRIDES = ("slot", "head", "row", "col")

# op_spec port names the template recognises, per role.
Q_NAMES, K_NAMES, V_NAMES = ("q", "query"), ("k", "key"), ("v", "value")
A_NAMES = ("a", "g", "gate", "raw_g", "alpha", "decay")
B_NAMES = ("b", "beta", "raw_beta")
Z_NAMES = ("z", "out_gate", "g2", "o_gate", "gate_out")
# The device function's placeholder argument per port parameter: params.fill renames each to the
# stage's port name (the device function takes its ports as keyword arguments).
PORT_ARGS = {"Q_PORT": "port_q", "K_PORT": "port_k", "V_PORT": "port_v", "A_PORT": "port_a",
             "B_PORT": "port_b", "Z_PORT": "port_z", "OUT_PORT": "port_out"}
LAUNCHER_ARGS = ("q", "k", "v", "a", "b", "z", "out")

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)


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
    return out - set(PORT_ARGS.values()) - set(LAUNCHER_ARGS)


def required_for(op_params, op_spec=None):
    """The op_params keys ``derive`` requires for this ``op_params`` (its ``gate_fn`` / ``qk_norm``)."""
    keys = list(REQUIRED)
    for switch, by_value in CONDITIONAL_REQUIRED.items():
        keys += [k for k in by_value.get((op_params or {}).get(switch), []) if k not in keys]
    return keys


def _tile_cols(x, heads, per_head):
    """``(unit size, tiles)`` of port ``x`` as the skeleton tiles it, or None when its shape is not one
    of the two forms: ``[rows, heads, d]`` moves one head per tile (unit size 1, ``heads`` tiles);
    ``[rows, heads * d]`` moves 16 columns per tile (the whole row when that is not a multiple of 16)."""
    dims = _dims(x.get("shape", ""))
    if len(dims) == 3 and dims[1:] == [heads, per_head]:
        return 1, heads
    if len(dims) == 2 and dims[1] == heads * per_head:
        n = heads * per_head
        if n % FLAT_TILE == 0:
            return FLAT_TILE, n // FLAT_TILE
        return n, 1
    return None


def tile_cols(unit, per_head):
    """Columns of one tile in the flattened row: a head (``per_head``) for a head-unit port, else the
    unit's column count."""
    return per_head if int(unit) == 1 else int(unit)


def _ports(op_spec, reasons, p):
    """Shapes, port names and tile geometry into ``p``; False when the ports do not fit."""
    ins, outs = op_spec.get("inputs") or [], op_spec.get("outputs") or []
    xs = {}
    for role, names, what in (("q", Q_NAMES, "query input (named q / query)"),
                              ("k", K_NAMES, "key input (named k / key)"),
                              ("v", V_NAMES, "value input (named v / value)"),
                              ("a", A_NAMES, "decay gate input (named a / g / gate / raw_g)"),
                              ("b", B_NAMES, "write-strength input (named b / beta / raw_beta)"),
                              ("z", Z_NAMES, "output-gate input (named z / out_gate / g2)")):
        xs[role] = _named(ins, *names)
        if xs[role] is None:
            reasons.append(f"no {what}")
    if not outs:
        reasons.append("the stage has no output")
    elif len(outs) > 1:
        reasons.append(f"outputs {[o.get('name') for o in outs]}: the template produces one (the gated-norm "
                       f"output); a state is not an output, it is written in place")
    known = {id(x) for x in xs.values() if x is not None}
    extra = [x.get("name") for x in ins if id(x) not in known]
    if extra:
        reasons.append(f"inputs {extra} are not q / k / v / a / b / z: the template reads nothing else (a packed "
                       f"qkv row or an in-stage conv1d is not supported)")
    if reasons:
        return False
    for role in ("q", "k", "v"):
        d = _dims(xs[role].get("shape", ""))
        if len(d) != 3 or not all(isinstance(z, int) for z in d[1:]):
            reasons.append(f"{role} input {xs[role].get('name')} {xs[role].get('shape')} is not [rows, heads, dim] "
                           f"with constant heads and dim")
    if reasons:
        return False
    qd, kd, vd = (_dims(xs[r]["shape"]) for r in ("q", "k", "v"))
    p["N_K_HEADS"], p["K_DIM"] = kd[1], kd[2]
    p["N_V_HEADS"], p["V_DIM"] = vd[1], vd[2]
    if qd[1:] != kd[1:]:
        reasons.append(f"q is {qd[1:]}, k {kd[1:]}: q and k share heads and head dim")
    if p["N_V_HEADS"] % p["N_K_HEADS"]:
        reasons.append(f"{p['N_V_HEADS']} v heads do not divide into {p['N_K_HEADS']} k heads")
    for role, x in xs.items():
        if x.get("dtype") not in ("bf16", "torch.bfloat16"):
            reasons.append(f"{role} input {x.get('name')} is {x.get('dtype')}; the template reads bf16 hand-offs")
    o = outs[0]
    if o.get("dtype") not in ("bf16", "torch.bfloat16"):
        reasons.append(f"output {o.get('name')} is {o.get('dtype')}; the template writes bf16")
    hv, dk, dv = p["N_V_HEADS"], p["K_DIM"], p["V_DIM"]
    geo = {}
    for role, heads, per in (("q", p["N_K_HEADS"], dk), ("k", p["N_K_HEADS"], dk), ("v", hv, dv),
                             ("b", hv, 1), ("z", hv, dv)):
        geo[role] = _tile_cols(xs[role], heads, per)
        if geo[role] is None:
            reasons.append(f"{role} input {xs[role].get('name')} {xs[role].get('shape')} is not [rows, {heads}, {per}] "
                           f"or [rows, {heads * per}]")
    # the gate: one column per head (head-wise decay) or dk per head (channel-wise decay)
    a_heads = _tile_cols(xs["a"], hv, 1) if len(_dims(xs["a"].get("shape", ""))) == 2 else None
    a_chan = _tile_cols(xs["a"], hv, dk)
    p["A_COLS"] = 1 if a_heads is not None else (dk if a_chan is not None else 0)
    geo["a"] = a_heads or a_chan
    if geo["a"] is None:
        reasons.append(f"gate input {xs['a'].get('name')} {xs['a'].get('shape')} is neither [rows, {hv}] (a decay per "
                       f"head) nor [rows, {hv}, {dk}] / [rows, {hv * dk}] (a decay per k channel)")
    od = _dims(o.get("shape", ""))
    if len(od) == 3 and od[1:] == [hv, dv]:
        p["OUT_RANK"] = 3
        geo["out"] = (1, hv)
    elif len(od) == 2 and od[1] == hv * dv:
        p["OUT_RANK"] = 2
        geo["out"] = _tile_cols(o, hv, dv)
    else:
        reasons.append(f"output {o.get('name')} {o.get('shape')} is not [rows, {hv}, {dv}] or [rows, {hv * dv}]")
    if reasons:
        return False
    for role, per in (("q", dk), ("k", dk), ("v", dv), ("a", p["A_COLS"]), ("b", 1), ("z", dv)):
        tc = tile_cols(geo[role][0], per)
        if not (per % tc == 0 or tc % per == 0):
            reasons.append(f"{role} tiles of {tc} columns cut through a head's {per} columns")
    if dv % tile_cols(geo["out"][0], dv):
        reasons.append(f"output tiles of {geo['out'][0]} columns are not whole parts of a head's {dv}: a tile "
                       f"shared by two heads would be published by two tasks")
    for role in ("q", "k", "v", "a", "b", "z", "out"):
        p[f"{role.upper()}_UNIT"] = int(geo[role][0])
    p["_UNITS"] = {role: ({"dim": 1, "size": int(geo[role][0])}, int(geo[role][1])) for role in geo}
    for role in ("q", "k", "v", "a", "b", "z"):
        p[f"{role.upper()}_PORT"] = xs[role]["name"]
    p["OUT_PORT"] = o["name"]
    names = [p[k] for k in PORT_ARGS]
    if len(set(names)) != len(names):
        reasons.append(f"port names {names} are not distinct")
    bad = sorted({n for n in names if n in _reserved() or not n.isidentifier() or keyword.iskeyword(n)})
    if bad:
        reasons.append(f"port name(s) {bad} are not identifiers or clash with names in the template's code "
                       f"(the device function takes its ports as keyword arguments)")
    return True


def _num(v, what, reasons, *, positive=False, negative=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
        reasons.append(f"{what} {v!r} is not a finite number")
        return 0.0
    if positive and v <= 0:
        reasons.append(f"{what} {v!r} must be positive")
    if negative and v >= 0:
        reasons.append(f"{what} {v!r} must be negative")
    return float(v)


def _strides(st, p, reasons):
    if not isinstance(st, dict) or sorted(st) != sorted(STRIDES) or not all(
            isinstance(st[k], int) and not isinstance(st[k], bool) and st[k] > 0 for k in STRIDES):
        reasons.append(f"state_strides {st!r} is not {{{', '.join(STRIDES)}}} of positive ints: a state this "
                       f"template cannot address (blocked, swizzled, or split over allocations) needs another "
                       f"template")
        st = dict.fromkeys(STRIDES, 0)
    p["STATE_SLOT_STRIDE"], p["STATE_HEAD_STRIDE"] = st["slot"], st["head"]
    p["STATE_ROW_STRIDE"], p["STATE_COL_STRIDE"] = st["row"], st["col"]
    if not all(st[k] for k in STRIDES):
        return
    # [head, row, col] must not overlap (each stride covers the extent of the next smaller one), and a
    # slot must hold the whole [Hv, dv, dk] box.
    ext = {"head": p["N_V_HEADS"], "row": p["V_DIM"], "col": p["K_DIM"]}
    inner = sorted(("head", "row", "col"), key=lambda k: st[k])
    for small, big in zip(inner, inner[1:]):
        if st[big] < st[small] * ext[small]:
            reasons.append(f"state_strides {big} {st[big]} < {small} {st[small]} x {ext[small]}: the state "
                           f"elements of one slot overlap")
    span = sum((ext[k] - 1) * st[k] for k in ext) + 1
    if st["slot"] < span:
        reasons.append(f"state_strides slot {st['slot']} is shorter than one slot's [{ext['head']}, {ext['row']}, "
                       f"{ext['col']}] box ({span} elements)")


def _vsplit(dv, nwaves):
    """Blocks per value head: the largest power of two (up to VSPLIT_MAX) that leaves every wave at
    least VSPLIT_MIN_ROWS state rows (U5 measurement, template.md "Where the time goes"); 1 when dv
    does not split that far."""
    best = 1
    vs = 2
    while vs <= VSPLIT_MAX:
        if dv % (vs * nwaves) == 0 and dv // (vs * nwaves) >= VSPLIT_MIN_ROWS:
            best = vs
        vs *= 2
    return best


def _row_block(rpw, dk=128):
    """State rows a wave updates at once: a row is spread over 64 / ROW_BLOCK lanes, each holding
    dk ROW_BLOCK / 64 contiguous columns (kept <= MAX_COLS_PER_LANE)."""
    for rb in (8, 4, 2, 1):
        if rpw % rb == 0 and dk * rb // WAVE <= MAX_COLS_PER_LANE:
            return rb
    return 1


def _state_vec(p):
    """State elements per load / store: 16 bytes when a lane's columns are contiguous in memory and every
    stride keeps them 16-byte aligned (mk_stage checks the buffer's own alignment), else 1."""
    cpl = p["K_DIM"] * p["ROW_BLOCK"] // WAVE
    vec = 16 // (4 if p["STATE_FMT"] == "fp32" else 2)
    while vec > 1 and (cpl % vec or p["STATE_COL_STRIDE"] != 1 or any(
            p[k] % vec for k in ("STATE_SLOT_STRIDE", "STATE_HEAD_STRIDE", "STATE_ROW_STRIDE"))):
        vec //= 2
    return vec if p["STATE_COL_STRIDE"] == 1 else 1


def verify_reasons(p, q_per_req):
    """Why a chain verify step of ``q_per_req`` (Q) tokens per request cannot run on this template: always for
    Q > 1. The gated delta rule is a recurrence over the request's tokens (token j's state is token j - 1's state
    updated), with one state slot per row (rows must have distinct slots); a verify step needs the Q tokens of a
    request run in order on one state with an intermediate state written per draft token (the backend's
    multi-token verify kernels: num_accepted_tokens, 2-D state indices). Expanding into independent rows would
    give every token the pre-step state -- wrong for j > 0."""
    if q_per_req is None or q_per_req == 1 and not isinstance(q_per_req, bool):
        return []
    if isinstance(q_per_req, bool) or not isinstance(q_per_req, int) or q_per_req < 1:
        return [f"q_per_req {q_per_req!r}: query tokens per request must be an int >= 1"]
    return [f"q_per_req {q_per_req}: delta_rule_decode is a state recurrence (token j updates token j - 1's state, "
            f"one state slot per row): a verify step's Q tokens per request cannot run as independent rows, and the "
            f"template has no per-draft-token state write (the backend's multi-token verify kernels)"]


def derive(op_spec, op_params, *, gfx="gfx942", width=None, q_per_req=None):
    """``{"ok", "params", "reasons", "estimate"}``. ``q_per_req`` Q > 1 (a chain verify step) is refused: the
    state recurrence (:func:`verify_reasons`)."""
    d = _derive(op_spec, op_params, gfx=gfx, width=width)
    vr = verify_reasons(d["params"], q_per_req)
    if vr:
        d = dict(d, ok=False, reasons=list(d["reasons"]) + vr)
    return d


def _derive(op_spec, op_params, *, gfx="gfx942", width=None):
    reasons, p = [], {}
    if not _ports(op_spec, reasons, p) or reasons:
        p.pop("_UNITS", None)
        return {"ok": False, "params": p if "N_V_HEADS" in p else {}, "reasons": reasons, "estimate": {}}
    units = p.pop("_UNITS")
    widths = [int(w) for w in op_spec.get("widths") or [1]]
    p["WIDTH"] = int(width if width is not None else widths[0])

    op_params = op_params or {}
    if int(op_spec.get("tp") or 1) > 1:
        # U1: the multi-rank bench sums row-parallel partials; the recurrent state write per rank is not modelled
        reasons.append(f"a tp {op_spec.get('tp')} stage: the recurrent state write across ranks is not in the template "
                       f"(the linear-attention cut keeps it in a tp 1 stage per rank)")
    for sw, allowed in (("gate_fn", GATE_FNS), ("qk_norm", QK_NORMS)):
        if sw in op_params and op_params[sw] not in allowed:
            reasons.append(f"{sw} {op_params[sw]!r} is not one of {allowed}")
    missing = [k for k in required_for(op_params) if k not in op_params]
    if missing:
        reasons.append(f"op_params is missing {missing}: these are facts about the backend (read them off "
                       f"the kernels op_spec.native_sources names), and a wrong guess is a wrong state or a "
                       f"percent of error, so the template refuses to default them")
    if reasons:
        return {"ok": False, "params": p, "reasons": reasons, "estimate": {}}

    for key, allowed in (("gate_granularity", GATE_GRANULARITIES), ("beta_fn", BETA_FNS),
                         ("state_fmt", STATE_FMTS), ("o_fmt", O_FMTS), ("norm_act", NORM_ACTS),
                         ("norm_weight_fmt", PARAM_FMTS), ("dt_bias_fmt", PARAM_FMTS),
                         ("head_map", HEAD_MAPS), ("conv", CONVS)):
        val = op_params[key] if op_params[key] is not None else ""
        if val not in allowed:
            extra = ""
            if key == "conv" and val == "in_kernel":
                extra = (": the short-conv state update inside this stage is not implemented (its q / k "
                         "channels are shared by several value heads); cut the conv into its own stage")
            elif key == "head_map":
                extra = ": only the block mapping (value head h reads k head h // (Hv / Hk)) is implemented"
            reasons.append(f"{key} {val!r} is not one of {allowed}{extra}")
    gran = op_params["gate_granularity"]
    p["GATE_PER_CHANNEL"] = gran == "channel"
    if gran == "head" and p["A_COLS"] != 1:
        reasons.append(f"gate_granularity 'head' but the gate input has {p['A_COLS']} columns per head")
    if gran == "channel" and p["A_COLS"] != p["K_DIM"]:
        reasons.append(f"gate_granularity 'channel' but the gate input has {p['A_COLS']} columns per head, "
                       f"not dk {p['K_DIM']}")
    p["GATE_FN"] = op_params["gate_fn"]
    if p["GATE_FN"] == "softplus":
        p["SOFTPLUS_THRESHOLD"] = _num(op_params["softplus_threshold"], "softplus_threshold", reasons)
        p["GATE_LOWER_BOUND"] = 0.0
    else:
        p["SOFTPLUS_THRESHOLD"] = 0.0
        p["GATE_LOWER_BOUND"] = _num(op_params["gate_lower_bound"], "gate_lower_bound", reasons, negative=True)
    p["BETA_FN"] = op_params["beta_fn"]
    p["QK_NORM"] = op_params["qk_norm"]
    p["L2NORM_EPS"] = (_num(op_params["l2norm_eps"], "l2norm_eps", reasons)
                       if p["QK_NORM"] == "l2" else 0.0)
    if p["L2NORM_EPS"] < 0:
        reasons.append(f"l2norm_eps {p['L2NORM_EPS']} is negative")
    p["SCALE"] = _num(op_params["scale"], "scale", reasons, positive=True)
    p["STATE_FMT"] = op_params["state_fmt"]
    pim = op_params["pad_index_max"]
    if isinstance(pim, bool) or not isinstance(pim, int):
        reasons.append(f"pad_index_max {pim!r} is not an int (rows whose state index is <= it are padding)")
        pim = 0
    p["PAD_INDEX_MAX"] = int(pim)
    p["O_FMT"] = op_params["o_fmt"] or ""
    p["NORM_EPS"] = _num(op_params["norm_eps"], "norm_eps", reasons, positive=True)
    p["NORM_ACT"] = op_params["norm_act"]
    p["NORM_WEIGHT_FMT"] = op_params["norm_weight_fmt"]
    p["DT_BIAS_FMT"] = op_params["dt_bias_fmt"]
    _strides(op_params["state_strides"], p, reasons)

    sk = op_spec.get("skeleton") or {}
    p["THREADS"] = int(sk.get("threads") or op_params.get("threads") or 256)
    if p["THREADS"] % WAVE or p["THREADS"] < WAVE:
        reasons.append(f"THREADS {p['THREADS']} is not a positive multiple of {WAVE}")
        nw = 1
    else:
        nw = p["THREADS"] // WAVE
    if p["K_DIM"] % WAVE or not 0 < p["K_DIM"] // WAVE <= MAX_KPL:
        reasons.append(f"dk {p['K_DIM']} is not a multiple of {WAVE} up to {WAVE * MAX_KPL}: each lane holds dk / "
                       f"{WAVE} k dims of q, k and every state row")
    if p["V_DIM"] % nw:
        reasons.append(f"dv {p['V_DIM']} does not split over {nw} waves")
    p["VSPLIT"] = _vsplit(p["V_DIM"], nw)
    rpw = max(1, p["V_DIM"] // (nw * p["VSPLIT"]))
    if rpw > MAX_ROWS_PER_WAVE:
        reasons.append(f"{rpw} v rows per wave: a lane holds one row's output, so at most {MAX_ROWS_PER_WAVE} "
                       f"(more threads, or a template variant)")
    p["ROW_BLOCK"] = _row_block(rpw, p["K_DIM"])
    p["STATE_VEC"] = _state_vec(p)

    kpl = max(1, p["K_DIM"] // WAVE)
    rb = p["ROW_BLOCK"]
    cpl = p["K_DIM"] * rb // WAVE
    row_ahead = max(1, 32 // cpl) if rpw // rb == 1 else 1      # the stage's ROW_AHEAD
    live = min(p["WIDTH"], row_ahead)
    vgpr = VGPR_BASE + live * (VGPR_PER_ROW + VGPR_PER_EXTRA_COL * max(0, cpl - 8))
    vs = p["VSPLIT"]
    ws_words = (p["WIDTH"] * p["N_V_HEADS"] * (p["V_DIM"] + vs * nw) + p["N_V_HEADS"]) if vs > 1 else 4
    # stage lds_bytes(): the norm's partial sums (16-byte aligned) + per-channel shared decays
    lds = ((max(16, 4 * nw * p["WIDTH"]) + 15) // 16 * 16
           + (nw * row_ahead * p["K_DIM"] * 4 if p["GATE_PER_CHANNEL"] else 0))
    est = {"vgpr": vgpr, "lds_bytes": lds,
           "scratch_bytes": 0, "threads": p["THREADS"], "k_dims_per_lane": cpl, "rows_per_wave": rpw,
           "lanes_per_row": WAVE // rb, "rows_in_flight": live, "dk_over_64": kpl,
           # One task per (value head, v split) over all rows: it owns rows [j dv / VSPLIT, (j+1) dv /
           # VSPLIT) of S[slot, h] of every row; the head's last split to finish publishes its output
           # head (the tile unit of a [rows, heads, dim] port, or dv / 16 flat tiles) once.
           "tasks": p["N_V_HEADS"] * vs, "v_split": vs,
           # the workspace argument ws (o, partial sums of squares, arrival counters), zero before the
           # first call and left zero by every call
           "ws_bytes": (4 * ws_words + 15) // 16 * 16,
           # q / k of a k head are re-read (and re-normalised) by its GROUP x VSPLIT tasks.
           "qk_redundancy": p["N_V_HEADS"] // max(1, p["N_K_HEADS"]) * vs,
           "state_bytes_per_row": p["N_V_HEADS"] * p["V_DIM"] * p["K_DIM"] * (4 if p["STATE_FMT"] == "fp32" else 2)}
    budget = sk.get("budget") or {}
    if budget.get("vgpr") and est["vgpr"] > int(budget["vgpr"]):
        reasons.append(f"estimated {est['vgpr']} VGPRs over the skeleton's budget {budget['vgpr']}")
    lds_cap = int(budget.get("lds_bytes") or LDS_LIMIT)
    if est["lds_bytes"] > lds_cap:
        reasons.append(f"{est['lds_bytes']} LDS bytes over {lds_cap}")
    est["units"] = {r: u for r, (u, _) in units.items()}
    return {"ok": not reasons, "params": p, "reasons": reasons, "estimate": est}


def _port_unit(params, role, heads, per_head):
    """(unit, tiles) of a port from its rendered unit size: 1 is a head per tile, else columns."""
    u = int(params[f"{role}_UNIT"])
    return {"dim": 1, "size": u}, (heads if u == 1 else heads * per_head // u)


def skeleton_ports(params):
    """The hand-off ports as a layer skeleton tiles them: a ``[rows, heads, dim]`` port moves one head
    (all rows) at a time, a flat ``[rows, N]`` port 16 columns at a time (the whole row when N is not a
    multiple of 16). Task ``t`` owns split ``t % VSPLIT`` of value head ``h = t // VSPLIT``: it waits
    for the q / k tiles of k head ``h // GROUP`` and the v / a / b / z tiles of head ``h``; the head's
    last split to finish publishes the output tiles of head ``h`` (once)."""
    hk, hv = int(params["N_K_HEADS"]), int(params["N_V_HEADS"])
    dk, dv = int(params["K_DIM"]), int(params["V_DIM"])
    ins = {}
    for role, heads, per in (("Q", hk, dk), ("K", hk, dk), ("V", hv, dv), ("A", hv, int(params["A_COLS"])),
                             ("B", hv, 1), ("Z", hv, dv)):
        unit, tiles = _port_unit(params, role, heads, per)
        ins[params[f"{role}_PORT"]] = {"unit": unit, "tiles": tiles, "kind": "handoff"}
    ounit, otiles = _port_unit(params, "OUT", hv, dv)
    return {"inputs": ins, "outputs": {params["OUT_PORT"]: {"unit": ounit, "tiles": otiles, "kind": "handoff"}},
            "tasks": hv * int(params.get("VSPLIT", 1))}


ORDER = ("WIDTH", "N_K_HEADS", "N_V_HEADS", "K_DIM", "V_DIM", "GATE_PER_CHANNEL", "A_COLS", "GATE_FN",
         "SOFTPLUS_THRESHOLD", "GATE_LOWER_BOUND", "BETA_FN", "QK_NORM", "L2NORM_EPS", "SCALE",
         "STATE_FMT", "STATE_SLOT_STRIDE", "STATE_HEAD_STRIDE", "STATE_ROW_STRIDE", "STATE_COL_STRIDE",
         "PAD_INDEX_MAX", "O_FMT", "NORM_EPS", "NORM_ACT", "NORM_WEIGHT_FMT", "DT_BIAS_FMT", "OUT_RANK",
         "Q_UNIT", "K_UNIT", "V_UNIT", "A_UNIT", "B_UNIT", "Z_UNIT", "OUT_UNIT",
         "Q_PORT", "K_PORT", "V_PORT", "A_PORT", "B_PORT", "Z_PORT", "OUT_PORT",
         "VSPLIT", "ROW_BLOCK", "STATE_VEC", "THREADS")
NOTES = {
    "WIDTH": "decode rows per call; one build per width",
    "N_K_HEADS": "q / k heads on this rank",
    "N_V_HEADS": "v heads on this rank (one state per head); GROUP = N_V_HEADS // N_K_HEADS",
    "K_DIM": "q / k head dim (state columns), a multiple of 64",
    "V_DIM": "v head dim (state rows)",
    "GATE_PER_CHANNEL": "decay per k channel (True) or one per head (False)",
    "A_COLS": "gate input columns per head (1 or K_DIM)",
    "GATE_FN": '"softplus": g = -exp(A_log) * softplus(a + dt_bias); "lower_bound_sigmoid": '
               'g = LB * sigmoid(exp(A_log) * (a + dt_bias))',
    "SOFTPLUS_THRESHOLD": "softplus(x) = x above this, log(1 + exp(x)) at or below it",
    "GATE_LOWER_BOUND": "LB of the lower-bounded gate (negative)",
    "BETA_FN": '"sigmoid": beta = sigmoid(b); "none": beta = b',
    "QK_NORM": '"l2": q, k scaled by rsqrt(sum(x^2) + L2NORM_EPS) in fp32; "none"',
    "L2NORM_EPS": "epsilon inside the l2 norm's rsqrt",
    "SCALE": "q multiplier after the norm",
    "STATE_FMT": "recurrent state element format (read, updated in fp32, rounded on the store)",
    "STATE_SLOT_STRIDE": "state elements between consecutive slots",
    "STATE_HEAD_STRIDE": "state elements between value heads of one slot",
    "STATE_ROW_STRIDE": "state elements between v rows of one head",
    "STATE_COL_STRIDE": "state elements between k columns of one row",
    "PAD_INDEX_MAX": "a row whose state index is <= this is padding: no state access, output 0",
    "O_FMT": 'round the recurrent output to this before the gated norm; "" = keep fp32',
    "NORM_EPS": "gated RMSNorm epsilon",
    "NORM_ACT": "output gate activation: out = rmsnorm(o) * w * act(z)",
    "NORM_WEIGHT_FMT": "element format of the [V_DIM] norm weight",
    "DT_BIAS_FMT": "element format of dt_bias ([N_V_HEADS], or [N_V_HEADS * K_DIM] per channel)",
    "OUT_RANK": "3: output [rows, heads, V_DIM]; 2: flat [rows, heads * V_DIM]",
    "Q_UNIT": "q hand-off unit: 1 = one head per tile ([rows, heads, dim]), else columns per tile (flat)",
    "K_UNIT": "k hand-off unit (as Q_UNIT)",
    "V_UNIT": "v hand-off unit (as Q_UNIT)",
    "A_UNIT": "gate hand-off unit (as Q_UNIT)",
    "B_UNIT": "b hand-off unit (as Q_UNIT)",
    "Z_UNIT": "z hand-off unit (as Q_UNIT)",
    "OUT_UNIT": "output hand-off unit (as Q_UNIT)",
    "Q_PORT": "query input port",
    "K_PORT": "key input port",
    "V_PORT": "value input port",
    "A_PORT": "raw decay gate input port",
    "B_PORT": "raw write-strength input port",
    "Z_PORT": "output-gate input port",
    "OUT_PORT": "output port",
    "VSPLIT": "blocks per value head: the state rows (v index) split over VSPLIT tasks",
    "ROW_BLOCK": "v rows a wave updates at once (a row over 64 / ROW_BLOCK lanes)",
    "STATE_VEC": "state elements per load / store (1: scalar)",
    "THREADS": "threads per block, from the skeleton",
}


def render(params):
    """The parameter block of ``stage_delta_rule_decode.py`` for ``params``."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    for k in ORDER:
        lines.append(f"{k} = {params[k]!r}".ljust(32) + f"# {NOTES[k]}")
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def fill(src, params, *, device_fn=None):
    """``stage_delta_rule_decode.py``'s source with the parameter block replaced, the placeholder port
    arguments and io port literals renamed to the stage's port names, and -- with ``device_fn`` -- the
    device function renamed to the stage's own name."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    for key, arg in PORT_ARGS.items():
        out = re.sub(rf"\b{arg}\b", params[key], out)
    if device_fn and device_fn != "stage_delta_rule_decode":
        out = re.sub(r"\bstage_delta_rule_decode\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_delta_rule_decode.py")) as fh:
        return fh.read()


# fit-params (V2, contract_stage.py fit-params): the values each numerics switch of this template may take,
# framework-agnostic -- only values the template implements (derive still decides per stage, and rejects e.g. an
# fp8 format of another arch). Keys are op_params keys; "@allreduce.round" is the stage's stages.json
# ``allreduce.round`` (op_spec.allreduce.round). Structural facts read off the deployment (strides, block sizes,
# head counts, weight / cache formats, eps, scales) are never candidates. A declaration only: nothing in this
# module reads it.
CANDIDATES = {
    "o_fmt": O_FMTS,
}
