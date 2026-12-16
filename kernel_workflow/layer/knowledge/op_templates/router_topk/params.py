"""Template parameters of ``router_topk``, derived from a stage's ``op_spec.json``.

``derive(op_spec, op_params, gfx=...)`` returns ``{"ok", "params", "reasons", "estimate"}``:

- shapes and port names come from ``op_spec``: one ``[rows, hidden]`` bf16 input, an fp32 or bf16
  ``[rows, k]`` weights output and an int32 ``[rows, k]`` ids output (told apart by dtype); the gate weight and the
  optional score-correction bias are ``op_spec.weights`` (in that order); port kinds (hand-off or layer
  input / output) come from ``op_spec.skeleton``;
- the routing switches come from ``op_params``, which is a statement about the **backend**, read off
  the kernel ``op_spec.native_sources`` names: the expert count, softmax or sigmoid scoring, whether
  the logits are rounded to bf16 before scoring, the gate weight's and the bias's element type, the
  grouped top-k (groups, kept groups, group score), renormalisation (and its epsilon), the routed
  scaling factor, the tie-break, the order the k ids are written in, how the weight is recovered from
  a biased score, and the weights' storage format. Every one of them changes which experts are chosen or their weights, so a missing one is
  a rejection, not a guess.
- the selection (V-A2, optional key ``selection``): ``"topk"`` (absent: every table written before the
  key states it by omission -- each of them puts hash routing out of scope) picks the k best biased
  scores; ``"table"`` takes the k expert ids from an integer ``[vocab, k]`` table at the row's token id
  (a second, integer ``[rows]`` input port; the table is the second ``op_spec.weights`` entry) and
  weighs them by their elementwise scores: no ties, no bias, ids in the table's column order
  (``id_order "table"``). ``table_fmt`` (the table's element type) is then required.
- the renormalisation guard (V-A2 fix, key ``renorm_guard``): ``""`` divides by the picked weights' sum
  as it is (a zero sum gives NaN weights); ``"nonpos_one"`` divides by 1 when that sum is not > 0 (vLLM
  topk_softplus_sqrt: ``denom = sum > 0 ? sum : 1``), so a row whose picked scores are all 0 gets weights
  0. Required with the table selection or the sqrtsoftplus scoring (the paths whose backends were read
  for it); absent on the other paths means "" (what every table written before the key states by
  omission).

``ok`` false means the stage is outside the template (``reasons`` says why) and the author writes the
stage from scratch; nothing here falls back to an approximation.
"""

from __future__ import annotations

import ast
import os
import re

WAVE = 64
TILE_COLS = 16
MAX_EPL = 8                     # experts per lane in the selection: E <= 64 * MAX_EPL
LDS_LIMIT = 65536
# An upper bound, not a model, kept from v3: v4's slice GEMV keeps two steps of SLICE_EXPERTS x UNROLL
# 16-byte gate vectors live, the compiler unrolls further with the hidden size, and the selection adds
# EPL keys per lane. gfx942 ISA (v4, 256 threads): 70..178 over the gate's shapes, 272 (256 + 16 AGPRs)
# on the fp32-gate H 8192 one, where the cap is 512; at 512 threads all fit 256 with no scratch.
VGPR_BASE = 240
VGPR_PER_EPL = 4
SCORINGS = ("softmax", "sigmoid", "sqrtsoftplus")
# Elementwise scorings: a score needs only its own logit (the table selection weighs k ids by them).
# "sqrtsoftplus": sqrt(l) above l = 20, else sqrt(log(1 + exp(l))) in fp32 (template.md).
ELEMENTWISE = ("sigmoid", "sqrtsoftplus")
# "" fp32 logits; "bf16" rounded to bf16 before scoring; "bf16x3" an fp32-exact GEMM of an fp32 gate
# weight split into three bf16 planes (hi + mid + lo == the fp32 weight) with fp32 accumulation: the
# logits are fp32 dots on both sides, so the template computes them with fp32 FMAs (same code as "")
# and the tolerance carries only the fp32 dot term (op_model._numerics).
LOGITS_FMTS = ("", "bf16", "bf16x3")
WEIGHT_FMTS = ("bf16", "fp32")
BIAS_FMTS = ("", "fp32", "bf16")
GROUP_SCORES = ("top2_sum", "max")
TIE_BREAKS = ("lower_id", "higher_id")
# D4 (SGLang port, 2026-11-16): optional ``tie_order`` -- how equal biased scores are ordered when it is
# not an id order. "" (absent) = TIE_BREAK decides (every table written before D4 states that by
# omission). "aiter_lane_rank": aiter's register top-k (topk_reg_kernel, SGLang's biased_grouped_topk_hip
# at one group, 64 | experts) orders ties by legacy_topk_tie_rank(id) = lane_rank((id >> 2) & 63) << 5 |
# ((id >> 8) << 2 | (id & 3)), the lower rank first, for the choice and for the pick order alike
# (aiter csrc/kernels/topk_softmax_kernels_group.cu:310-339, 341-415). Plain top-k only.
TIE_ORDERS = ("", "aiter_lane_rank")
ID_ORDERS = ("score_desc", "expert_asc", "table")
SELECTIONS = ("topk", "table")
TABLE_FMTS = ("int32", "int64")
UNBIASES = ("", "fp32_sub")
W_OUT_FMTS = ("fp32", "bf16")

REQUIRED = ("n_experts", "scoring", "logits_fmt", "weight_fmt", "bias_fmt", "n_group", "topk_group",
            "group_score", "renormalize", "routed_scale", "tie_break", "id_order", "unbias", "renorm_eps",
            "weight_out_fmt")
# Optional switches (V12, 2026-11-14): absent means the backend does not have the step, which is what
# every table written before them states by omission. ``logit_mul``: the fp32 logits are multiplied by
# this before scoring (a router output multiplier the backend did not fold into the gate weight).
# ``selection`` (V-A2): absent is "topk", the selection every table written before the key reads (each of
# them puts hash routing out of scope); "table" makes the keys of CONDITIONAL_REQUIRED required.
OPTIONAL = ("logit_mul", "tie_order", "selection", "table_fmt", "renorm_guard")
# Render values that mean "off" for regress_params (task book 7.2): LOGIT_MUL 1.0 is no multiply;
# TIE_ORDER "" is TIE_BREAK's id order (D4).
OFF_VALUES = {"LOGIT_MUL": [1.0], "IDS_FIRST": [False], "TIE_ORDER": [""]}
# Keys a switch value makes required (backend_table.validate reads this): the table selection needs the
# table's element type.
CONDITIONAL_REQUIRED = {"selection": {"table": ["table_fmt", "renorm_guard"]}}
# ``renorm_guard`` is also required with the sqrtsoftplus scoring (:func:`required_for`, so derive refuses
# a stage without it). That one is not in CONDITIONAL_REQUIRED: backend_table.validate counts every value
# of a computed scoring rule (e.g. one passed through from a config), which would make the key required of
# tables whose scoring can never be sqrtsoftplus.
SCORING_REQUIRED = {"sqrtsoftplus": ["renorm_guard"]}
# "": divide by the sum as it is; "nonpos_one": a sum that is not > 0 divides by 1 instead.
RENORM_GUARDS = ("", "nonpos_one")
# Parameters that exist only with the table selection (rendered only then, so the parameter block of a
# top-k stage is the one before V-A2; stage_router_topk.py states their off values above its block).
TABLE_ORDER = ("SELECTION", "TABLE_FMT", "TID_FMT", "TID_PORT", "TID_HANDOFF", "TABLE_PATH")
# Parameters rendered only when on (V-A2 fix): RENORM_GUARD exists only with renorm_guard "nonpos_one", so
# no stage that existed before gains it (stage_router_topk.py states the off value above its block).
SWITCH_ORDER = ("RENORM_GUARD",)


def required_for(op_params):
    """Every key ``op_params`` must hold: :data:`REQUIRED`, plus ``table_fmt`` and ``renorm_guard`` with
    the table selection, and ``renorm_guard`` with the sqrtsoftplus scoring."""
    extra = [k for sw, by in CONDITIONAL_REQUIRED.items() for v, ks in by.items()
             if (op_params or {}).get(sw) == v for k in ks]
    extra += [k for k in SCORING_REQUIRED.get((op_params or {}).get("scoring"), []) if k not in extra]
    return tuple(REQUIRED) + tuple(extra)


# Template argument -> parameter holding the stage's port name; ``fill`` renames the arguments.
PORT_ARGS = {"port_x": "X_PORT", "port_topk_weights": "W_PORT", "port_topk_ids": "ID_PORT",
             "port_tid": "TID_PORT"}

BLOCK_RE = re.compile(r"^# --- parameters .*?^# --- end of parameters -+$", re.S | re.M)
# The token-id port's wait (table selection only): ``fill`` drops these lines for a top-k stage, which has no
# token-id port (the gate wants every io call to name a real port of the stage).
TID_WAIT_RE = re.compile(r"^[ \t]*# --- token-id port wait .*?^[ \t]*# --- end of token-id port wait -*\n",
                         re.S | re.M)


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


def vec(weight_fmt):
    """Gate-weight elements per lane per 16-byte load."""
    return 4 if weight_fmt == "fp32" else 8


def _template_const(name):
    """An integer constant assigned at module level in ``stage_router_topk.py`` (read from the source, so
    the task count here and the stage's cannot drift apart)."""
    for n in ast.parse(template_source()).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == name:
            return int(ast.literal_eval(n.value))
    raise KeyError(f"stage_router_topk.py assigns no {name}")


def slice_experts():
    """Experts per GEMV task (``SLICE_EXPERTS`` of the stage)."""
    return _template_const("SLICE_EXPERTS")


def table(p):
    """The table selection is on (V-A2)."""
    return p.get("SELECTION") == "table"


def nslot(p):
    """Logits a row needs: every expert's for the top-k, the k table experts' for the table selection."""
    return int(p["TOPK"]) if table(p) else int(p["N_EXPERTS"])


def slices(p):
    """GEMV tasks per row: the logits a row needs (:func:`nslot`) in slices of :func:`slice_experts` (v4:
    one row spreads over them)."""
    return -(-nslot(p) // slice_experts())


def tasks(p):
    """Tasks of a call: ``WIDTH * slices``; the last of a row's slices to finish routes the row."""
    return int(p["WIDTH"]) * slices(p)


def ws_bytes(p):
    """The stage's workspace: fp32 logits ``[WIDTH, nslot]`` and an i32 arrival counter per row."""
    return 4 * int(p["WIDTH"]) * (nslot(p) + 1)


def lds_bytes(p):
    """x row (bf16) + the wave partials of a slice (fp32) + biased scores for the group pass (fp32,
    GROUPED only); the logits are read from the workspace straight into registers."""
    nw = max(1, int(p["THREADS"]) // WAVE)
    epl = -(-max(int(p["N_EXPERTS"]), 1) // WAVE)
    return 2 * p["HIDDEN"] + 4 * nw * slice_experts() + (4 * WAVE * epl if p["GROUPED"] else 0)


def _ports_table(ins, outs):
    """The table selection's ports: (x, token ids, weights out, ids out) or a reason."""
    xs = [i for i in ins if (i.get("dtype") or "bf16") not in TABLE_FMTS]
    ts = [i for i in ins if (i.get("dtype") or "") in TABLE_FMTS]
    ws = [o for o in outs if (o.get("dtype") or "") in W_OUT_FMTS]
    ids = [o for o in outs if (o.get("dtype") or "") == "int32"]
    if len(ins) != 2 or len(xs) != 1 or len(ts) != 1 or len(outs) != 2 or len(ws) != 1 or len(ids) != 1:
        return None, (f"ports {[(i.get('name'), i.get('dtype')) for i in ins]} -> "
                      f"{[(o.get('name'), o.get('dtype')) for o in outs]} are not (rows, token ids int32 / "
                      "int64) -> an fp32 or bf16 weights output and an int32 ids output (selection 'table')")
    return (xs[0], ts[0], ws[0], ids[0]), None


def _fail(reasons, p=None):
    return {"ok": False, "params": p or {}, "reasons": reasons, "estimate": {}}


def derive(op_spec, op_params, *, gfx="gfx942", width=None):
    reasons, p = [], {}
    ins, outs = op_spec.get("inputs") or [], op_spec.get("outputs") or []
    # V-A2: absent selection is the top-k (every table written before the key reads only that one).
    sel = op_params.get("selection")
    sel = "topk" if sel is None else sel
    if sel not in SELECTIONS:
        return _fail([f"selection {sel!r} is not one of {SELECTIONS}"])
    tport = None
    if sel == "table":
        got, why = _ports_table(ins, outs)
        if why:
            return _fail([why])
        x, tport, wo, io_ = got
    else:
        ws = [o for o in outs if (o.get("dtype") or "") in W_OUT_FMTS]
        ids = [o for o in outs if (o.get("dtype") or "") == "int32"]
        if len(ins) != 1 or len(outs) != 2 or len(ws) != 1 or len(ids) != 1:
            return _fail([f"ports {[i.get('name') for i in ins]} -> "
                          f"{[(o.get('name'), o.get('dtype')) for o in outs]} are not one input -> an fp32 "
                          "or bf16 weights output and an int32 ids output"])
        x, wo, io_ = ins[0], ws[0], ids[0]
    sx, sw, si = (_dims(q.get("shape", "")) for q in (x, wo, io_))
    if len(sx) != 2 or not isinstance(sx[1], int):
        return _fail([f"input shape {x.get('shape')} is not [rows, hidden] with a constant hidden"])
    if len(sw) != 2 or not isinstance(sw[1], int) or sw != si:
        return _fail([f"output shapes {wo.get('shape')} / {io_.get('shape')} are not one [rows, k] "
                      "with a constant k"])
    if (x.get("dtype") or "bf16") != "bf16":
        reasons.append(f"input {x['name']} is {x.get('dtype')}: this template reads bf16 rows")
    if tport is not None:
        st = _dims(tport.get("shape", ""))
        if len(st) != 1 or st[0] != sx[0]:
            return _fail([f"token-id input {tport['name']} {tport.get('shape')} is not one id per row of "
                          f"{x['name']} {x.get('shape')}"])

    widths = [int(w) for w in op_spec.get("widths") or [1]]
    p["WIDTH"] = int(width if width is not None else widths[0])
    p["HIDDEN"], p["TOPK"] = sx[1], sw[1]

    missing = [k for k in required_for(op_params) if k not in op_params]
    if missing:
        reasons.append(f"op_params is missing {missing}: these are facts about the backend (read them "
                       "off the kernels op_spec.native_sources names); each one changes which experts "
                       "are chosen or their weights, so the template refuses to default them")
        return _fail(reasons, p)

    p["N_EXPERTS"] = int(op_params["n_experts"])
    for key, name, allowed in (("scoring", "SCORING", SCORINGS), ("logits_fmt", "LOGITS_FMT", LOGITS_FMTS),
                               ("weight_fmt", "WEIGHT_FMT", WEIGHT_FMTS), ("bias_fmt", "BIAS_FMT", BIAS_FMTS),
                               ("tie_break", "TIE_BREAK", TIE_BREAKS), ("id_order", "ID_ORDER", ID_ORDERS),
                               ("unbias", "UNBIAS", UNBIASES), ("weight_out_fmt", "W_OUT_FMT", W_OUT_FMTS)):
        v = op_params[key] or ""
        if v not in allowed:
            reasons.append(f"{key} {v!r} is not one of {allowed}")
        p[name] = v
    if p["W_OUT_FMT"] != wo.get("dtype"):
        reasons.append(f"weight_out_fmt {p['W_OUT_FMT']!r} but the weights output {wo['name']} is "
                       f"{wo.get('dtype')}")
    if p["UNBIAS"] and not p["BIAS_FMT"]:
        reasons.append(f"unbias {p['UNBIAS']!r} without a bias: there is nothing to subtract")
    if p["LOGITS_FMT"] == "bf16x3" and p["WEIGHT_FMT"] != "fp32":
        reasons.append(f"logits_fmt 'bf16x3' splits an fp32 gate weight into three bf16 planes; the gate "
                       f"weight is {p['WEIGHT_FMT']!r}")
    if sel == "table":
        # V-A2: ids = table[token id]; the weights are the elementwise scores of those k experts.
        p["SELECTION"] = "table"
        p["TABLE_FMT"] = op_params["table_fmt"] or ""
        if p["TABLE_FMT"] not in TABLE_FMTS:
            reasons.append(f"table_fmt {p['TABLE_FMT']!r} is not one of {TABLE_FMTS}")
        p["TID_FMT"] = tport.get("dtype")
        if p["SCORING"] not in ELEMENTWISE:
            reasons.append(f"selection 'table' weighs the table's k experts by their own scores; scoring "
                           f"{p['SCORING']!r} needs every expert's logit (no backend read does that)")
        if p["BIAS_FMT"]:
            reasons.append(f"selection 'table' picks no experts, so a selection bias (bias_fmt "
                           f"{p['BIAS_FMT']!r}) has nothing to do; the backends read take none there")
        if p["ID_ORDER"] != "table":
            reasons.append(f"selection 'table' writes the ids in the table's column order (id_order 'table'), "
                           f"not {p['ID_ORDER']!r}")
    elif p["ID_ORDER"] == "table":
        reasons.append("id_order 'table' is the column order of a token-id table; the selection is the top-k")
    lm = op_params.get("logit_mul")
    try:
        p["LOGIT_MUL"] = 1.0 if lm is None else float(lm)
    except (TypeError, ValueError):
        p["LOGIT_MUL"] = 1.0
        reasons.append(f"logit_mul {lm!r} is not a number")
    if not (p["LOGIT_MUL"] > 0.0 and p["LOGIT_MUL"] < float("inf")):
        reasons.append(f"logit_mul {p['LOGIT_MUL']} is not a positive finite number")
    if p["LOGIT_MUL"] != 1.0 and p["LOGITS_FMT"] == "bf16":
        reasons.append("logit_mul with bf16 logits: whether the product is rounded to bf16 again "
                       "depends on the backend (a bf16 tensor times a float vs an fp32 load in a "
                       "kernel) and is not read")
    # D4: the tie order of aiter's register top-k (an optional key; absent = TIE_BREAK's id order).
    p["TIE_ORDER"] = op_params.get("tie_order") or ""
    if p["TIE_ORDER"] not in TIE_ORDERS:
        reasons.append(f"tie_order {p['TIE_ORDER']!r} is not one of {TIE_ORDERS}")
    # RENORM_EPS is added to the sum (sum + eps), never max(sum, eps): every backend read adds it.
    p["RENORM_EPS"] = float(op_params["renorm_eps"] or 0.0)
    if p["RENORM_EPS"] < 0:
        reasons.append(f"renorm_eps {p['RENORM_EPS']} is negative")
    ng, tg = int(op_params["n_group"] or 0), int(op_params["topk_group"] or 0)
    # One group, or keeping every group, selects nothing: the plain top-k.
    p["GROUPED"] = ng > 1 and 0 < tg < ng
    p["N_GROUP"], p["TOPK_GROUP"] = (ng, tg) if p["GROUPED"] else (1, 1)
    p["GROUP_SCORE"] = (op_params["group_score"] or "") if p["GROUPED"] else ""
    if p["TIE_ORDER"] == "aiter_lane_rank":
        # aiter runs topk_reg_kernel only ungrouped (topk_grp == num_expert_group) on whole lanes of 64
        # experts; its rank is defined on expert ids, not on groups.
        if p["GROUPED"]:
            reasons.append("tie_order 'aiter_lane_rank' with grouped top-k: aiter's register top-k is the "
                           "ungrouped kernel; a grouped aiter router orders ties otherwise (not read)")
        if int(op_params["n_experts"]) % WAVE:
            reasons.append(f"tie_order 'aiter_lane_rank' with {op_params['n_experts']} experts: aiter's register "
                           f"top-k needs a multiple of {WAVE} (else another aiter kernel, not read)")
        if sel == "table":
            reasons.append("tie_order 'aiter_lane_rank' with selection 'table': the table picks the experts, "
                           "there is no top-k whose ties it orders")
    p["RENORMALIZE"] = bool(op_params["renormalize"])
    p["ROUTED_SCALE"] = float(op_params["routed_scale"])
    # V-A2 fix: the backend's zero-sum guard (sum > 0 ? sum : 1); a parameter only when on.
    rg = op_params.get("renorm_guard")
    rg = "" if rg is None else rg
    if rg not in RENORM_GUARDS:
        reasons.append(f"renorm_guard {rg!r} is not one of {RENORM_GUARDS}")
    elif rg == "nonpos_one":
        p["RENORM_GUARD"] = True
        if p["RENORM_EPS"]:
            reasons.append(f"renorm_guard 'nonpos_one' with renorm_eps {p['RENORM_EPS']}: whether the epsilon "
                           "is added before or after the guard is not read off any backend")

    p["X_PORT"], p["W_PORT"], p["ID_PORT"] = x["name"], wo["name"], io_["name"]
    # the stage's own output order: mk_stage.run returns (ids, weights) or (weights, ids) in it, since the
    # harness and the Contract's STAGE_IO pair outputs by position (a recipe may list topk_ids first)
    p["IDS_FIRST"] = outs.index(io_) < outs.index(wo)
    p["X_HANDOFF"] = _kind(op_spec, "inputs", x) == "handoff"
    p["W_HANDOFF"] = _kind(op_spec, "outputs", wo) == "handoff"
    p["ID_HANDOFF"] = _kind(op_spec, "outputs", io_) == "handoff"
    if tport is not None:
        p["TID_PORT"] = tport["name"]
        p["TID_HANDOFF"] = _kind(op_spec, "inputs", tport) == "handoff"
    reserved = _reserved()
    for q in (x, wo, io_) + ((tport,) if tport is not None else ()):
        if not str(q["name"]).isidentifier() or q["name"] in reserved:
            reasons.append(f"port name {q['name']!r} is not an identifier or collides with a name in the "
                           "template's code; the device function takes its ports as keyword arguments")

    weights = [str(w) for w in op_spec.get("weights") or []]
    if tport is not None:
        if len(weights) != 2:
            reasons.append(f"weights {weights}: with selection 'table' this template takes the gate weight "
                           "and the token-id table")
    else:
        want = 2 if p["BIAS_FMT"] else 1
        if len(weights) != want:
            reasons.append(f"weights {weights}: with bias_fmt {p['BIAS_FMT']!r} this template takes "
                           f"{'the gate weight and the score-correction bias' if want == 2 else 'the gate weight alone'}")
    p["GATE_PATH"] = weights[0] if weights else ""
    p["BIAS_PATH"] = weights[1] if len(weights) > 1 and p["BIAS_FMT"] and tport is None else ""
    if tport is not None:
        p["TABLE_PATH"] = weights[1] if len(weights) > 1 else ""

    sk = op_spec.get("skeleton") or {}
    p["THREADS"] = int(sk.get("threads") or op_params.get("threads") or 256)

    E, H, K = p["N_EXPERTS"], p["HIDDEN"], p["TOPK"]
    chunk = WAVE * vec(p["WEIGHT_FMT"])
    if H <= 0 or H % chunk:
        reasons.append(f"hidden {H} is not a positive multiple of {chunk} (64 lanes x one 16-byte "
                       f"{p['WEIGHT_FMT']} gate-weight load); a guarded tail is not in this template")
    if tport is not None:
        # the table selection holds slot j in lane j; it ranks nothing, so the expert count is not bounded
        # by the selection's lanes (a table may repeat an expert in a row)
        if E < 1:
            reasons.append(f"n_experts {E} is not positive")
        if K < 1 or K > WAVE:
            reasons.append(f"k {K} is outside 1..64: lane j holds table column j")
        if p["GROUPED"]:
            reasons.append(f"selection 'table' with grouped top-k (n_group {ng}, topk_group {tg}): the table "
                           "picks the experts, there is nothing to group")
    elif E < 1 or E > WAVE * MAX_EPL:
        reasons.append(f"n_experts {E} is outside 1..{WAVE * MAX_EPL}: the selection keeps "
                       f"at most {MAX_EPL} experts per lane of one wave")
    if tport is None and (K < 1 or K > min(E, WAVE)):
        reasons.append(f"top-k {K} is outside 1..min(n_experts, 64): lane j holds pick j")
    if p["GROUPED"] and tport is None:
        if E % ng:
            reasons.append(f"n_experts {E} is not a multiple of n_group {ng}")
        elif ng > WAVE:
            reasons.append(f"n_group {ng} is over 64: the kept-group mask is one 64-bit word")
        else:
            gs = E // ng
            if p["GROUP_SCORE"] not in GROUP_SCORES:
                reasons.append(f"group_score {p['GROUP_SCORE']!r} is not one of {GROUP_SCORES}")
            elif p["GROUP_SCORE"] == "top2_sum" and gs < 2:
                reasons.append(f"group_score top2_sum needs 2 experts per group, a group has {gs}")
            if K > tg * gs:
                reasons.append(f"top-k {K} is over the {tg} kept groups x {gs} experts")
    if p["ROUTED_SCALE"] <= 0:
        reasons.append(f"routed_scale {p['ROUTED_SCALE']} is not positive")
    if p["THREADS"] % WAVE or p["THREADS"] < WAVE:
        reasons.append(f"THREADS {p['THREADS']} is not a positive multiple of {WAVE}")
    if p["WIDTH"] < 1:
        reasons.append(f"width {p['WIDTH']} is not positive")

    # the table selection keeps one slot per lane (lane j: table column j)
    epl = 1 if tport is not None else -(-max(E, 1) // WAVE)
    est = {"vgpr": VGPR_BASE + VGPR_PER_EPL * epl, "lds_bytes": lds_bytes(p), "scratch_bytes": 0,
           "threads": p["THREADS"],
           # v4: a row's GEMV is split over `slices` tasks (expert slices); the last to finish routes it.
           "tasks": tasks(p), "slices": slices(p), "workspace_bytes": ws_bytes(p)}
    budget = sk.get("budget") or {}
    if budget.get("vgpr") and est["vgpr"] > int(budget["vgpr"]):
        reasons.append(f"estimated {est['vgpr']} VGPRs over the skeleton's budget {budget['vgpr']}")
    lds_cap = int(budget.get("lds_bytes") or LDS_LIMIT)
    if est["lds_bytes"] > lds_cap:
        reasons.append(f"{est['lds_bytes']} LDS bytes (x row + logits) over {lds_cap}")
    return {"ok": not reasons, "params": p, "reasons": reasons, "estimate": est}


def skeleton_ports(params):
    """The ports as a layer skeleton tiles them: the ``[rows, hidden]`` input moves 16 columns (all rows)
    at a time and is waited on whole; each output moves one **row** at a time (unit on the width
    dimension). A row is ``slices`` tasks (expert slices of its GEMV); the last of them to finish
    publishes tile ``r`` of both outputs, once. The table selection's token-id input (``[rows]``, an
    integer) moves one row at a time and is waited on whole."""
    w = int(params["WIDTH"])

    def kind(handoff, out):
        return "handoff" if handoff else ("layer_output" if out else "layer_input")

    row = {"dim": 0, "size": 1}
    ins = {params["X_PORT"]: {"unit": {"dim": 1, "size": TILE_COLS}, "tiles": int(params["HIDDEN"]) // TILE_COLS,
                              "kind": kind(params["X_HANDOFF"], False)}}
    if table(params):
        ins[params["TID_PORT"]] = {"unit": dict(row), "tiles": w, "kind": kind(params["TID_HANDOFF"], False)}
    outs = {params["W_PORT"]: {"unit": dict(row), "tiles": w, "kind": kind(params["W_HANDOFF"], True)},
            params["ID_PORT"]: {"unit": dict(row), "tiles": w, "kind": kind(params["ID_HANDOFF"], True)}}
    return {"inputs": ins, "outputs": outs, "tasks": tasks(params)}


ORDER = ("WIDTH", "HIDDEN", "N_EXPERTS", "TOPK", "SCORING", "LOGITS_FMT", "WEIGHT_FMT", "BIAS_FMT",
         "GROUPED", "N_GROUP", "TOPK_GROUP", "GROUP_SCORE", "RENORMALIZE", "RENORM_EPS", "ROUTED_SCALE",
         "TIE_BREAK", "ID_ORDER", "UNBIAS", "W_OUT_FMT", "X_PORT", "W_PORT", "ID_PORT", "X_HANDOFF", "W_HANDOFF", "ID_HANDOFF", "GATE_PATH", "BIAS_PATH",
         "THREADS", "LOGIT_MUL", "IDS_FIRST", "TIE_ORDER")
NOTES = {
    "WIDTH": "rows per call; one build per width",
    "HIDDEN": "row length of x and of a gate-weight row",
    "N_EXPERTS": "experts (gate-weight rows)",
    "TOPK": "experts picked per row",
    "SCORING": '"softmax" over experts or elementwise "sigmoid"',
    "LOGITS_FMT": 'round the fp32 logits to "bf16" before scoring; "" / "bf16x3" = fp32 (exact GEMM)',
    "LOGIT_MUL": "fp32 logits times this before scoring (1.0 = none)",
    "WEIGHT_FMT": 'gate weight element type: "bf16" or "fp32"',
    "BIAS_FMT": 'score-correction bias type ("" = none): picks experts, not weights',
    "GROUPED": "grouped top-k: keep TOPK_GROUP of N_GROUP groups first",
    "N_GROUP": "expert groups (1 without GROUPED)",
    "TOPK_GROUP": "groups kept (1 without GROUPED)",
    "GROUP_SCORE": '"top2_sum" or "max" of a group\'s biased scores',
    "RENORMALIZE": "divide the picked weights by their sum",
    "RENORM_EPS": "added to that sum before dividing",
    "ROUTED_SCALE": "multiply the weights by this (after RENORMALIZE)",
    "TIE_BREAK": 'equal scores: "lower_id" or "higher_id" wins',
    "ID_ORDER": '"score_desc" (pick order) or "expert_asc" (ids sorted)',
    "UNBIAS": '"" weight = score; "fp32_sub": fp32(score + bias) - bias',
    "W_OUT_FMT": 'weights output type: "fp32" or "bf16"',
    "X_PORT": "input port name",
    "W_PORT": "weights output port name ([rows, TOPK] of W_OUT_FMT)",
    "ID_PORT": "ids output port name (int32 [rows, TOPK])",
    "X_HANDOFF": "X_PORT is a hand-off port (wait + sc1 loads)",
    "W_HANDOFF": "W_PORT is a hand-off port (sc1 stores + publish)",
    "ID_HANDOFF": "ID_PORT is a hand-off port (sc1 stores + publish)",
    "GATE_PATH": "the gate weight's attribute path on the framework layer",
    "BIAS_PATH": 'the bias\'s attribute path ("" without BIAS_FMT)',
    "THREADS": "threads per block, from the skeleton",
    "IDS_FIRST": "the stage lists ID_PORT before W_PORT: run() returns (ids, weights) instead of (weights, ids)",
    "TIE_ORDER": 'equal scores: "" = TIE_BREAK; "aiter_lane_rank" = aiter topk_reg_kernel rank',
    "RENORM_GUARD": "a picked-weight sum that is not > 0 divides by 1 (rendered only when on)",
    # V-A2 (rendered only with the table selection; SCORING may also be "sqrtsoftplus", ID_ORDER "table")
    "SELECTION": '"table": ids = the token-id table at the row\'s token id (no top-k)',
    "TABLE_FMT": 'the table\'s element type: "int32" or "int64" ([vocab, TOPK], row-major)',
    "TID_FMT": 'the token-id input\'s element type: "int32" or "int64"',
    "TID_PORT": "token-id input port name ([rows] of TID_FMT)",
    "TID_HANDOFF": "TID_PORT is a hand-off port (wait + sc1 loads)",
    "TABLE_PATH": "the token-id table's attribute path on the framework layer",
}


def render(params):
    """The parameter block of ``stage_router_topk.py`` for ``params``. The table selection's parameters
    (:data:`TABLE_ORDER`) follow only when they are in ``params``: a top-k stage's block is unchanged."""
    lines = ["# --- parameters (params.py renders this block from op_spec.json) -------------"]
    for k in ORDER + tuple(k for k in TABLE_ORDER + SWITCH_ORDER if k in params):
        lines.append(f"{k} = {params[k]!r}".ljust(32) + f"# {NOTES[k]}")
    lines.append("# --- end of parameters -------------------------------------------------------")
    return "\n".join(lines)


def fill(src, params, *, device_fn=None):
    """``stage_router_topk.py``'s source with the parameter block replaced, the ``port_*`` arguments and
    io port literals renamed to the stage's port names (the fused kernel passes ports by name, and the
    gate wants every io call to name a real port), and -- with ``device_fn`` -- the device function
    renamed to the stage's own name. ``bias`` keeps its default: ``mk_stage.slot_args`` returns it with
    ``BIAS_FMT``, and a layer skeleton passes an optional stage argument when it does
    (``skeleton_fused.bind``); ``table`` likewise with the table selection. A top-k stage loses the
    token-id port's wait (it has no such port; its ``port_tid`` argument stays unused, defaulted)."""
    if not BLOCK_RE.search(src):
        raise ValueError("the template source has no '# --- parameters ... end of parameters' block")
    out = BLOCK_RE.sub(lambda _m: render(params), src)
    if not table(params):
        out = TID_WAIT_RE.sub("", out)
    for arg, key in PORT_ARGS.items():
        if params.get(key):
            out = re.sub(rf"\b{arg}\b", params[key], out)
    if device_fn and device_fn != "stage_router_topk":
        out = re.sub(r"\bstage_router_topk\b", device_fn, out)
    return out


def template_source():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_router_topk.py")) as fh:
        return fh.read()


# fit-params (V2, contract_stage.py fit-params): the values each numerics switch of this template may take,
# framework-agnostic -- only values the template implements (derive still decides per stage, and rejects e.g. an
# fp8 format of another arch). Keys are op_params keys; "@allreduce.round" is the stage's stages.json
# ``allreduce.round`` (op_spec.allreduce.round). Structural facts read off the deployment (strides, block sizes,
# head counts, weight / cache formats, eps, scales) are never candidates. A declaration only: nothing in this
# module reads it.
CANDIDATES = {
    "logits_fmt": LOGITS_FMTS,
    "tie_break": TIE_BREAKS,
    "tie_order": TIE_ORDERS,
    "id_order": ID_ORDERS,
    "weight_out_fmt": W_OUT_FMTS,
    "unbias": UNBIASES,
    "renorm_guard": RENORM_GUARDS,
}
