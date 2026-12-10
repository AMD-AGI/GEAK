"""O2-G family: the GQA / MoE cut (recipes attn_qkv_paged, dense_mlp, moe_routed) drafted runnable.

The stages of this cut carry a resolved op template (``stages.json`` ``template.op_params``: the backend
table's op parameters resolved for the deployment, ``resolve_ok``), so every rounding / format / layout
choice of the native op is read from there, never written here:

  input_norm / post_norm   rmsnorm op_params: eps, unit_offset, weight_fmt, sum_fmt (the fused add's store),
                           norm_fmt; ``template.deploy.residual`` = the residual port is there.
  qkv_proj / gate_up /     linear op_params: weight_fmt (bf16: ``L.linear``; fp8: ``L.fp8_block_linear`` with
  down_ar / o_proj_ar      block, act_fmt, act_group, act_scale_op, act_q_op, act_eps), acc, w_preshuffle,
                           bias_fmt; gate_up's act-and-mul epilogue (epilogue, gate_up_layout, epi_in_fmt =
                           the GEMM output store, epi_act_fmt = the activated gate's store); a tp > 1 stage:
                           every rank's partial stored in the port dtype, summed, rounded per the stage's
                           ``allreduce.round`` (= fact ar_round).
  qk_rope                  rope_kv op_params: qkv_layout, rotary_dim, rope_style, cos_sin_fmt, rope_math, v_mul,
                           pre_norm (rms_per_head: the q / k norm weights, pre_norm_eps, pre_norm_fmt,
                           pre_norm_round).
  attn                     decode_attention op_params: kv_fmt, kv_scale, kv_strides (the page layout,
                           ``L.gather_strided_kv``), block_size, n_kv_heads, scale, q_fmt, p_fmt, tile,
                           segments, window, sinks (+ sink_fmt), kv_write; the backend table's ``ref``
                           parameters kv_dequant (where an fp8 cache's scales apply) and q_q_op (the fp8
                           query quant's quotient). Context keys / values are the
                           step's captured pages (``LC.kv_entries``) before the current position; the current
                           token's row is this stage's own write (pages are captured after the write, so the
                           captured row is never read).
  router (score routing)   router_topk op_params: scoring, logits_fmt, n_group / topk_group / group_score,
                           renormalize, routed_scale, tie_break, id_order, unbias, renorm_eps, weight_out_fmt;
                           the correction bias when the deployment has one.
  experts_ar               moe_experts op_params: w_fmt (mxfp4 + e8m0 scales in the strided layout, or bf16
                           [E, 2I, H] / [E, H, I]), gate_up, act, gu_fmt, gate_act_fmt, inter_fmt, gamma_at,
                           expert_out_fmt, combine_fmt, out_fmt; then the TP all-reduce.

The router / experts_ar keys are shared with contract_ref_emit_moe (recipe moe_routed): that family is tried
first and this one only where it raises Gap (its message is kept when this one cannot draft the stage
either), so its drafts are unchanged. Only the whole variants in VALIDATED (tuples of op_params values the
identity fixtures pass on every step) are drafted; any other combination keeps the stage a stub (Gap), and
contract_draft then keeps the old GQA seed for the whole layer. Every weight is the recipe's ``ref_weights``
entry (a role or ``role|suffix``, read like contract_ref_emit_moe), except the unquantized experts: the stage's
weights, which are the deployed backend's experts tensors in the template's order (deploy_map ``_weights``).
A norm / sink weight is the stage's only weight. No model, backend or tensor name is written in code.
"""

from __future__ import annotations

import contract_ref_emit as RE
import contract_ref_emit_moe  # noqa: F401  (registers router / experts_ar first: this family goes after it)
from contract_ref_emit import PORT_TORCH, Gap, StageCode, family
from contract_ref_emit_moe import _weight as _rw   # the recipe's ref_weights[key]: a role, or role|suffix

# Invariant 4: the WHOLE variants the gold identity fixtures validate (every check and LAYER pass on every
# step), one tuple of op_params values per variant, in the field order of VARIANT_FIELDS. A mix of values that
# each occur on some fixture but never together is not validated (it keeps the stub).
VARIANT_FIELDS = {
    "norm": ("unit_offset", "sum_fmt", "norm_fmt", "weight_fmt"),
    "linear": ("stage", "weight_fmt", "act_scale_op", "act_q_op", "epilogue", "epi_in_fmt", "epi_act_fmt",
               "allreduce"),
    "rope": ("pre_norm", "pre_norm_fmt", "pre_norm_round", "rope_style", "qkv_layout", "cos_sin_fmt", "rope_math",
             "v_mul"),
    "attn": ("kv_fmt", "x_packed", "q_fmt", "p_fmt", "kv_scale", "kv_dequant", "q_q_op", "sinks", "window",
             "kv_write"),
    "router": ("scoring", "bias", "unbias", "tie_break", "id_order", "logits_fmt", "weight_out_fmt", "renormalize",
               "grouped"),
    "experts": ("w_fmt", "gate_up", "gu_fmt", "gate_act_fmt", "act", "inter_fmt", "gamma_at", "expert_out_fmt",
                "combine_fmt", "out_fmt", "addend", "allreduce"),
}
_F8 = "fp8_e4m3fnuz"
VALIDATED = {
    "norm": {(False, "bf16", "", "bf16")},
    "linear": {("qkv_proj", _F8, "mul_recip", "mul_recip", "", "", "", ""),
               ("qkv_proj", "bf16", "", "", "", "", "", ""),
               ("o_proj_ar", "bf16", "", "", "", "", "", "trunc"),
               ("o_proj_ar", "bf16", "", "", "", "", "", "rne"),
               ("gate_up", _F8, "mul_recip", "mul_recip", "silu_mul", "bf16", "bf16", ""),
               ("down_ar", _F8, "mul_recip", "mul_recip", "", "", "", "trunc")},
    # v_mul: "x" = a multiplier other than 1, "" = none
    "rope": {("", "", "", "neox", "q|k|v", "bf16", "fp32", "x"),
             ("rms_per_head", "", "bf16", "neox", "q|k|v", "bf16", "fp32", "")},
    # sinks / window: True when present
    "attn": {(_F8, False, _F8, _F8, "div", "descale", "mul_recip", False, False, "fold"),
             (_F8, False, _F8, _F8, "div", "descale", "mul_recip", True, True, "fold"),
             ("bf16", True, "", "bf16", "", "cast_scaled", "", False, False, "fold")},
    "router": {("sigmoid", True, "fp32_sub", "higher_id", "expert_asc", "", "fp32", True, False),
               ("softmax", False, "", "lower_id", "score_desc", "bf16", "fp32", True, False)},
    "experts": {("mxfp4", "interleaved", "", "", "silu", "bf16", "gemm2_out", "bf16", "fp32", "bf16", "", "trunc"),
                ("bf16", "concat", "bf16", "bf16", "silu", "bf16", "gemm2_out", "bf16", "fp32", "bf16", "", "rne")},
}


def _validated(sid, kind, **vals):
    fields = VARIANT_FIELDS[kind]
    if set(vals) != set(fields):
        raise ValueError(f"{kind}: fields {sorted(vals)} vs {fields}")
    got = tuple(vals[k] for k in fields)
    if got not in VALIDATED[kind]:
        near = min(VALIDATED[kind], key=lambda t: sum(a != b for a, b in zip(t, got)))
        diff = {k: v for k, v, w in zip(fields, got, near) if v != w}
        raise Gap(f"stage {sid}: variant not validated on gold: {dict(zip(fields, got))} (the nearest validated "
                  f"variant differs in {diff}; validated variants of {kind}: {sorted(VALIDATED[kind], key=str)})")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _ports(st, side):
    return [x.get("name") for x in st.get(side) or []]


def _fmt(st, name, side="inputs"):
    return next((x.get("dtype") for x in st.get(side) or [] if x.get("name") == name), None)


def _shape(st, name, side="outputs"):
    """The port shape '[w,16,192]' as [None, 16, 192] (None: the token width)."""
    s = next((x.get("shape") for x in st.get(side) or [] if x.get("name") == name), None)
    if not isinstance(s, str):
        raise Gap(f"stage {st['id']}: port {name} has no shape")
    out = []
    for t in s.strip("[]").split(","):
        t = t.strip()
        out.append(int(t) if t.isdigit() else None)
    return out


def _template(ctx, sid, op):
    t = ctx.by_id[sid].get("template") or {}
    if not isinstance(t, dict) or t.get("op") != op or not t.get("resolve_ok") or not isinstance(t.get("op_params"), dict):
        raise Gap(f"stage {sid}: no resolved {op!r} template (op_params) to read the deployment from")
    return t["op_params"], (t.get("deploy") or {}), f"{t.get('backend')} {op} op_params"


def _need(op, src, *keys):
    miss = [k for k in keys if k not in op]
    if miss:
        raise Gap(f"{src}: no {miss}")
    return [op[k] for k in keys]


def _windex(ctx, name):
    rec = (ctx.F.get("weight_index") or {}).get(name)
    if not rec:
        raise Gap(f"weight {name!r} not in the loaded weight index")
    return list(rec[0]), str(rec[1])


def _only_weight(ctx, sid, suffix=""):
    ws = [str(w) for w in ctx.by_id[sid].get("weights") or [] if str(w).endswith(suffix)]
    if len(ws) != 1:
        raise Gap(f"stage {sid}: {len(ws)} weights ending {suffix!r}: {ctx.by_id[sid].get('weights')}")
    return ws[0]


def _crossing(L, what, fmt="bf16"):
    u = L.unit_roundoff(fmt)
    return L.Bound(2 * u, [f"{what} stored {fmt} (to nearest) on both sides: an element whose value moved across a "
                           f"rounding boundary moves one ulp <= 2u|x| = {2 * u:.3g}"])


def _fp32_ops(L, n, what):
    u = L.unit_roundoff("fp32")
    return L.Bound(n * u, [f"{what}: {n} fp32 roundings / approximate ops of u32={u:.3g}"])


def _tp_ar(ctx, sid):
    """(tp, all-reduce round) of a row-parallel stage, cross-checked with the facts."""
    st = ctx.by_id[sid]
    tp = int(st.get("tp") or 1) if str(st.get("tp") or 1).isdigit() else 0
    if tp < 2 or tp != ctx.F.get("tp"):
        raise Gap(f"stage {sid}: tp {st.get('tp')!r} (fact tp {ctx.F.get('tp')!r}): only the TP all-reduce path is drafted")
    ar = (st.get("allreduce") or {}).get("round")
    if ar != ctx.F.get("ar_round"):
        raise Gap(f"stage {sid}: all-reduce round {ar!r} vs fact ar_round {ctx.F.get('ar_round')!r}")
    return tp, ar


def _cite(op, *keys):
    return ", ".join(f"{k}={op.get(k)!r}" for k in keys if k in op)


# ---------------------------------------------------------------------------
# RMSNorm (input_norm, post_norm)
# ---------------------------------------------------------------------------

@family(("attn_qkv_paged", "input_norm"), ("dense_mlp", "post_norm"), ("moe_routed", "post_norm"))
def norm_stage(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    op, dep, src = _template(ctx, sid, "rmsnorm")
    eps, unit, wfmt, sum_fmt, norm_fmt = _need(op, src, "eps", "unit_offset", "weight_fmt", "sum_fmt", "norm_fmt")
    resid = len(ins) == 2
    if len(ins) not in (1, 2) or len(outs) != len(ins) or bool(dep.get("residual")) != resid:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} (deploy residual {dep.get('residual')!r}) are not x -> normed "
                  f"or (x, residual) -> (normed, new residual)")
    _validated(sid, "norm", unit_offset=bool(unit), sum_fmt=sum_fmt if resid else "bf16", norm_fmt=norm_fmt or "",
               weight_fmt=wfmt)
    if not _num(eps) or eps != ctx.F.get("eps"):
        raise Gap(f"{src}: eps {eps!r} vs fact eps {ctx.F.get('eps')!r}")
    hidden = ctx.fact("hidden", kind=int)
    w = _only_weight(ctx, sid)
    wshape, wdt = _windex(ctx, w)
    if wshape != [hidden] or wdt != PORT_TORCH.get(wfmt):
        raise Gap(f"stage {sid}: weight {w} {wshape} {wdt} is not [{hidden}] {wfmt}")
    ofmt = [_fmt(st, o, "outputs") for o in outs]
    if any(f != "bf16" for f in ofmt):
        raise Gap(f"stage {sid}: output formats {ofmt} (only bf16 stores are drafted)")
    lines = [f"def {sid}({', '.join(ins)}, W):",
             f'    """{st.get("native_op") or sid}.',
             "",
             f"    {src} ({_cite(op, 'eps', 'unit_offset', 'sum_fmt', 'norm_fmt')}): "
             + (f"x + residual stored {sum_fmt} (the new residual, which the variance reads), " if resid else "")
             + "fp32 math, one rounding of the normalised output (the port's store).",
             '    """']
    if resid:
        lines += [f"    y, h = L.add_rmsnorm({ins[0]}, {ins[1]}, W({w!r}), {float(eps)!r}, sum_fmt={sum_fmt!r})",
                  "    return y, h"]
    else:
        lines += [f"    return (L.rmsnorm({ins[0]}, W({w!r}), {float(eps)!r}),)"]
    defs = "\n".join(lines) + "\n"
    ref = f"{sid}({', '.join(f'X[r][{n!r}]' for n in ins)}, _W(S, r))"
    numerics = {outs[0]: L.rmsnorm_bound(hidden, "bf16").as_tol(2)}
    if resid:
        b = L.rounding("bf16", f"new residual = {sum_fmt}(x + residual): the fp32 sum of two bf16 values is the exact "
                               f"sum the reference rounds (or, past a 16-bit exponent gap, rounds to the same "
                               f"neighbour); envelope one rounding")
        numerics[outs[1]] = b.as_tol(2)
    return StageCode(defs, ref, numerics, report={"table": src, "native": "stub"})


# ---------------------------------------------------------------------------
# linear stages
# ---------------------------------------------------------------------------

def _linear_expr(ctx, sid, op, src, x, k, n, what, ar=""):
    """(expression of the GEMM of input ``x`` in float64 before its store, its error Bound before the store,
    the weight-format note) from linear op_params; the weight and its block scale are the recipe's
    ref_weights ``weight`` / ``scale``. ``ar``: the stage's all-reduce round ("" = none)."""
    import ref_stage_lib as L
    wfmt, acc, pre, bias_fmt = _need(op, src, "weight_fmt", "acc", "w_preshuffle", "bias_fmt")
    if acc != "fp32" or pre or bias_fmt:
        raise Gap(f"{src}: acc {acc!r}, w_preshuffle {pre!r}, bias_fmt {bias_fmt!r}: only an fp32-accumulated, "
                  f"unshuffled, bias-free GEMM is drafted")
    fp8w = wfmt != "bf16"
    epi = op.get("epilogue") or ""
    _validated(sid, "linear", stage=sid, weight_fmt=wfmt, act_scale_op=(op.get("act_scale_op") or "") if fp8w else "",
               act_q_op=(op.get("act_q_op") or "") if fp8w else "", epilogue=epi,
               epi_in_fmt=(op.get("epi_in_fmt") or "") if epi else "",
               epi_act_fmt=(op.get("epi_act_fmt") or "") if epi else "", allreduce=ar)
    wname = _rw(ctx, sid, "weight")
    sname = _rw(ctx, sid, "scale") if fp8w else None
    wshape, wdt = _windex(ctx, wname)
    if wshape != [n, k] or wdt != PORT_TORCH.get(wfmt):
        raise Gap(f"stage {sid}: weight {wname} {wshape} {wdt} is not [{n}, {k}] {wfmt}")
    if wfmt == "bf16":
        return (f"L.linear({x}, W({wname!r}))", L.dot(k, "fp32", what=f"{what} K={k} (bf16 x bf16, fp32 acc)"),
                "bf16 weight")
    blk, afmt, grp, sop, qop, aeps = _need(op, src, "block", "act_fmt", "act_group", "act_scale_op", "act_q_op",
                                          "act_eps")
    block = [int(blk["n"]), int(blk["k"])] if isinstance(blk, dict) else [int(b) for b in blk]
    sshape, sdt = _windex(ctx, sname)
    nb = [-(-n // block[0]), -(-k // block[1])]
    if sshape != nb or sdt != "float32" or afmt not in L.FP8_MAX or k % int(grp):
        raise Gap(f"stage {sid}: scale {sname} {sshape} {sdt} (want fp32 {nb}), act {afmt} group {grp} on K={k}")
    expr = (f"L.fp8_block_linear({x}, W({wname!r}), W({sname!r}), {tuple(block)!r}, fmt={afmt!r}, "
            f"act_group={int(grp)}, scale_op={sop!r}, q_op={qop!r}, eps={float(aeps)!r})")
    b = L.dot(k, "fp32", what=f"{what} K={k} (the dynamic {afmt} act quant reads the stage input and is repeated "
                              f"with the backend's fp32 steps {sop} / {qop}: no term)") \
        + L.Bound(L.unit_roundoff("fp32"), [f"{wfmt} {block} block-scale dequant multiply in fp32"])
    return expr, b, f"{wfmt} weight, {block} fp32 block scale, act {afmt} per 1x{grp} ({sop} / {qop}, eps {aeps})"


@family(("attn_qkv_paged", "qkv_proj"))
def qkv_proj_stage(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    if len(ins) != 1 or len(outs) != 1:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not x -> one packed qkv")
    op, dep, src = _template(ctx, sid, "linear")
    if op.get("epilogue"):
        raise Gap(f"{src}: epilogue {op.get('epilogue')!r} on the qkv projection")
    k = ctx.fact("hidden", kind=int)
    n = _shape(st, outs[0])[-1]
    if _fmt(st, outs[0], "outputs") != "bf16" or dep.get("out_dtype", "bf16") != "bf16":
        raise Gap(f"stage {sid}: output {_fmt(st, outs[0], 'outputs')} (only a bf16 store is drafted)")
    expr, b, note = _linear_expr(ctx, sid, op, src, ins[0], k, n, "qkv GEMM")
    defs = "\n".join([f"def {sid}({ins[0]}, W):",
                      f'    """{st.get("native_op") or sid}.',
                      "",
                      f"    {src}: {note}; fp32 accumulation, one packed [q | k | v] output stored bf16 (the port).",
                      '    """',
                      f"    return ({expr},)"]) + "\n"
    num = L.compose(b, L.rounding("bf16", "qkv output")).as_tol(2)
    return StageCode(defs, f"{sid}(X[r][{ins[0]!r}], _W(S, r))", num, report={"table": src, "native": "stub"})


@family(("dense_mlp", "gate_up"))
def gate_up_stage(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    if ins != ["ln2_out"] or len(outs) != 1:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not ln2_out -> act")
    op, dep, src = _template(ctx, sid, "linear")
    epi, layout, ein, eact = _need(op, src, "epilogue", "gate_up_layout", "epi_in_fmt", "epi_act_fmt")
    if epi != "silu_mul" or layout != "concat" or ein != "bf16" or eact not in ("bf16", "") \
            or op.get("epi_alpha") not in (0, 0.0, None) or op.get("epi_limit") not in (0, 0.0, None) \
            or op.get("epi_beta") not in (0, 0.0, None) or op.get("epi_linear_beta") is not None:
        raise Gap(f"{src}: epilogue {_cite(op, 'epilogue', 'gate_up_layout', 'epi_in_fmt', 'epi_act_fmt', 'epi_alpha', 'epi_limit', 'epi_beta', 'epi_linear_beta')}: "
                  f"only silu(g) * u on a concat [g | u] stored bf16 is drafted")
    k = ctx.fact("hidden", kind=int)
    inter = _shape(st, outs[0])[-1]
    if _fmt(st, outs[0], "outputs") != "bf16":
        raise Gap(f"stage {sid}: output {_fmt(st, outs[0], 'outputs')} (only a bf16 store is drafted)")
    expr, b, note = _linear_expr(ctx, sid, op, src, "ln2_out", k, 2 * inter, "gate_up GEMM")
    inner = eact or None
    defs = "\n".join([f"def {sid}(ln2_out, W):",
                      f'    """{st.get("native_op") or sid}.',
                      "",
                      f"    {src}: {note}; fp32 accumulation, [gate | up] stored {ein} (epi_in_fmt); epilogue "
                      f"silu(gate) stored {eact or 'unrounded'} (epi_act_fmt) times up, stored bf16 (the port).",
                      '    """',
                      f"    gu = L.round_to({expr}, {ein!r})",
                      f"    return (L.gated_act(gu, act='silu', gate_up='concat', alpha=1.0, limit=None, residual=False, "
                      f"inner_round={inner!r}),)"]) + "\n"
    bb = L.requant_flip_bound(b, ein, what=f"gate_up output stored {ein}")
    bb = bb + _fp32_ops(L, 3, "silu (exp, add, divide)")
    if inner:
        bb = L.requant_flip_bound(bb, inner, what=f"silu(gate) stored {inner}")
    num = L.compose(bb, L.rounding("bf16", "act output")).as_tol(2)
    return StageCode(defs, f"{sid}(X[r]['ln2_out'], _W(S, r))", num, report={"table": src, "native": "stub"})


def _row_parallel(ctx, sid, what):
    """o_proj_ar / down_ar: per-rank GEMM, partial stored in the port dtype, all-reduced."""
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    if len(ins) != 1 or len(outs) != 1:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not x -> out")
    op, dep, src = _template(ctx, sid, "linear")
    if op.get("epilogue"):
        raise Gap(f"{src}: epilogue {op.get('epilogue')!r} on a row-parallel projection")
    tp, ar = _tp_ar(ctx, sid)
    k = _shape(st, ins[0], "inputs")[-1]
    n = ctx.fact("hidden", kind=int)
    out_fmt = _fmt(st, outs[0], "outputs")
    if out_fmt != "bf16" or _shape(st, outs[0])[-1] != n or not k:
        raise Gap(f"stage {sid}: output {out_fmt} {_shape(st, outs[0])} (only a bf16 [w, hidden] store is drafted)")
    x = ins[0]
    expr, b, note = _linear_expr(ctx, sid, op, src, f"X[q][{x!r}]", k, n, what, ar=ar)
    expr = expr.replace("W(", "Wr(q)(")
    defs = "\n".join([f"def {sid}(X, Wr):",
                      f'    """{st.get("native_op") or sid}.',
                      "",
                      f"    {src}: {note}; per rank (its {k}-wide input shard) fp32 accumulation, the partial stored "
                      f"{out_fmt}; the TP all-reduce over the {tp} ranks sums the partials and rounds {ar} to "
                      f"{out_fmt} (stage allreduce.round = fact ar_round). X = {{rank: {{port: tensor}}}} (all ranks).",
                      '    """',
                      f"    parts = [{expr} for q in sorted(X)]",
                      f"    return (L.round_to(L.allreduce(parts, partial_fmt={out_fmt!r}), {out_fmt!r}, {ar!r}),)"]) + "\n"
    bb = L.compose(L.requant_flip_bound(b, out_fmt, what=f"each rank's partial stored {out_fmt} (the reference "
                                                          f"stores it too: allreduce partial_fmt)"),
                   L.allreduce_bound(tp, None, out_fmt, out_round=ar))
    return StageCode(defs, f"{sid}(X, lambda q: _W(S, q))", bb.as_tol(2), report={"table": src, "native": "stub"})


@family(("attn_qkv_paged", "o_proj_ar"))
def o_proj_ar_stage(ctx, sid):
    return _row_parallel(ctx, sid, "o_proj GEMM")


@family(("dense_mlp", "down_ar"))
def down_ar_stage(ctx, sid):
    return _row_parallel(ctx, sid, "down GEMM")


# ---------------------------------------------------------------------------
# q / k (norm and) rope
# ---------------------------------------------------------------------------

@family(("attn_qkv_paged", "qk_rope"))
def qk_rope_stage(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    if ins != ["qkv", "positions"] or outs != ["q_rot", "k_rot", "v"]:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not (qkv, positions) -> (q_rot, k_rot, v) (a NoPE layer "
                  f"is not drafted)")
    op, dep, src = _template(ctx, sid, "rope_kv")
    rd, style, csf, math_, vmul, layout, pre = _need(op, src, "rotary_dim", "rope_style", "cos_sin_fmt", "rope_math",
                                                     "v_mul", "qkv_layout", "pre_norm")
    pfmt, pround = (_need(op, src, "pre_norm_fmt", "pre_norm_round") if pre
                    else (op.get("pre_norm_fmt") or "", op.get("pre_norm_round") or ""))
    if not _num(vmul) or vmul <= 0:
        raise Gap(f"{src}: v_mul {vmul!r}")
    # pre_norm_fmt: the native q / k norm's rounding of x * rsqrt(..) before the weight multiply (fact
    # qk_norm_native_rounding); only its absence ('') is validated on gold
    _validated(sid, "rope", pre_norm=pre or "", pre_norm_fmt=pfmt or "", pre_norm_round=pround or "",
               rope_style=style, qkv_layout=layout, cos_sin_fmt=csf, rope_math=math_,
               v_mul="x" if float(vmul) != 1.0 else "")
    if op.get("kv_write") not in ("none", "", None):
        raise Gap(f"{src}: kv_write {op.get('kv_write')!r} in the rope stage")
    nh, nkv, hd = (_shape(st, "q_rot")[1], _shape(st, "k_rot")[1], _shape(st, "q_rot")[2])
    vhd = _shape(st, "v")[2]
    if (nh, nkv, hd, vhd) != (ctx.F.get("nh"), ctx.F.get("nkv"), ctx.F.get("hd"), ctx.F.get("vhd")) \
            or _shape(st, "k_rot")[2] != hd or _shape(st, "v")[1] != nkv \
            or _shape(st, "qkv", "inputs")[-1] != nh * hd + nkv * hd + nkv * vhd:
        raise Gap(f"stage {sid}: port shapes q {nh}x{hd}, kv {nkv}x{hd}/{vhd} disagree with the facts or the packed qkv")
    if not _num(rd) or not 0 < int(rd) <= hd or int(rd) % 2 or rd != ctx.F.get("rotary_dim"):
        raise Gap(f"{src}: rotary_dim {rd!r} (fact {ctx.F.get('rotary_dim')!r}, head {hd})")
    cs = _rw(ctx, sid, "cos_sin")
    csh, csdt = _windex(ctx, cs)
    if len(csh) != 2 or csh[1] != int(rd) or csdt != PORT_TORCH.get(csf):
        raise Gap(f"stage {sid}: cos / sin table {cs} {csh} {csdt} is not [positions, {rd}] {csf}")
    if any(_fmt(st, o, "outputs") != "bf16" for o in outs):
        raise Gap(f"stage {sid}: outputs {[_fmt(st, o, 'outputs') for o in outs]} (only bf16 stores are drafted)")
    lines = [f"def {sid}(qkv, positions, W):",
             f'    """{st.get("native_op") or sid}.',
             "",
             f"    {src} ({_cite(op, 'qkv_layout', 'rotary_dim', 'rope_style', 'cos_sin_fmt', 'rope_math', 'v_mul', 'pre_norm', 'pre_norm_eps', 'pre_norm_fmt', 'pre_norm_round')}):"
             f" split the packed qkv into {nh} q heads, {nkv} k heads ({hd}) and {nkv} v heads ({vhd})"
             + (", RMS-norm q and k per head with their norm weights, stored as the norm kernel stores them" if pre else "")
             + f", rotate the first {rd} dims of q and k (neox halves) with the rows of the {csf} cos | sin table at "
               f"the positions, v times {vmul!r}. Outputs stored bf16 (the ports).",
             '    """',
             "    x = L.f64(qkv)",
             "    T = x.shape[0]",
             f"    q, k, v = x.split([{nh * hd}, {nkv * hd}, {nkv * vhd}], dim=-1)",
             f"    q, k, v = q.reshape(T, {nh}, {hd}), k.reshape(T, {nkv}, {hd}), v.reshape(T, {nkv}, {vhd})"]
    pre_b = None
    if pre:
        eps, wf = _need(op, src, "pre_norm_eps", "pre_norm_weight")
        if not _num(eps):
            raise Gap(f"{src}: pre_norm_eps {eps!r}")
        qn, kn = _rw(ctx, sid, "q_norm"), _rw(ctx, sid, "k_norm")
        for nm in (qn, kn):
            if _windex(ctx, nm) != ([hd], PORT_TORCH.get(wf)):
                raise Gap(f"stage {sid}: norm weight {nm} {_windex(ctx, nm)} is not [{hd}] {wf}")
        nf = f", norm_fmt={pfmt!r}" if pfmt else ""
        lines += [f"    q = L.round_to(L.rmsnorm(q, W({qn!r}), {float(eps)!r}{nf}), {pround or None!r})",
                  f"    k = L.round_to(L.rmsnorm(k, W({kn!r}), {float(eps)!r}{nf}), {pround or None!r})"]
        pre_b = L.compose(L.dot(hd, "fp32", what=f"per-head sum of squares of q / k (K={hd})"),
                          _fp32_ops(L, 2, "rsqrt + scale multiply"))
        if pround:
            pre_b = L.requant_flip_bound(pre_b, pround, what=f"normed q / k stored {pround} (pre_norm_round)")
    lines += ["    pos = positions.reshape(-1).long().cpu()",
              f"    q, k = L.rope(q, k, torch.arange(T), rotary_dim={int(rd)}, is_neox=True, cos_sin_cache=W({cs!r})[pos])",
              f"    return q, k, v" + (f" * {float(vmul)!r}" if float(vmul) != 1.0 else "")]
    defs = "\n".join(lines) + "\n"
    rot = L.compose(*([pre_b] if pre_b else []), _fp32_ops(L, 3, "rope x1*cos - x2*sin in fp32 on the stored cos / sin"),
                    L.rounding("bf16", "rotated output"))
    vb = L.compose(*([_fp32_ops(L, 1, f"v * {vmul} in fp32")] if float(vmul) != 1.0 else []),
                   L.rounding("bf16", "v output"))
    numerics = {"q_rot": rot.as_tol(2), "k_rot": rot.as_tol(2), "v": vb.as_tol(2)}
    return StageCode(defs, f"{sid}(X[r]['qkv'], X[r]['positions'], _W(S, r))", numerics,
                     report={"table": src, "native": "stub"})


# ---------------------------------------------------------------------------
# paged decode attention
# ---------------------------------------------------------------------------

@family(("attn_qkv_paged", "attn"))
def attn_stage(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    if ins != ["q_rot", "k_rot", "v"] or len(outs) != 1 or not st.get("kv"):
        raise Gap(f"stage {sid}: ports {ins} -> {outs} (kv {st.get('kv')!r}) are not (q_rot, k_rot, v) -> attn on the cache")
    op, dep, src = _template(ctx, sid, "decode_attention")
    keys = ("n_kv_heads", "kv_fmt", "block_size", "kv_strides", "scale", "tile", "segments", "window", "q_fmt",
            "p_fmt", "sinks", "kv_write", "kv_scale")
    v = dict(zip(keys, _need(op, src, *keys)))
    # the native table's ref parameters: where an fp8 cache's scales apply (kv_dequant) and the fp8 query
    # quant's quotient op (q_q_op), each citing the table's facts
    rp = ctx.ref_params(sid, "decode_attention")
    fp8 = v["kv_fmt"] in L.FP8_MAX
    if fp8 and rp.get("kv_dequant") != "descale":
        raise Gap(f"{rp.get('_table') or src}: kv_dequant {rp.get('kv_dequant')!r}: an fp8 cache is drafted only when "
                  f"the kernel reads K / V unscaled and descales the logits / output ('descale'); a kernel that "
                  f"rounds x * scale to the query dtype first ('cast_scaled') has no reference here")
    if v["q_fmt"] and rp.get("q_q_op") not in L.SCALE_OPS:
        raise Gap(f"{rp.get('_table') or src}: an {v['q_fmt']} query without the quant's q_q_op ref parameter")
    _validated(sid, "attn", kv_fmt=v["kv_fmt"], x_packed=bool((v["kv_strides"] or {}).get("x")),
               q_fmt=v["q_fmt"] or "", p_fmt=v["p_fmt"], kv_scale=v["kv_scale"] or "",
               kv_dequant=rp.get("kv_dequant") or "", q_q_op=(rp.get("q_q_op") or "") if v["q_fmt"] else "",
               sinks=bool(v["sinks"]), window=bool(v["window"]), kv_write=v["kv_write"])
    if op.get("o_gate") or op.get("o_norm"):
        raise Gap(f"{src}: o_gate {op.get('o_gate')!r} / o_norm {op.get('o_norm')!r} inside the attention stage")
    if (v["kv_scale"] == "div") != fp8 or (v["q_fmt"] and not fp8):
        raise Gap(f"{src}: kv_scale {v['kv_scale']!r} / q_fmt {v['q_fmt']!r} with a {v['kv_fmt']} cache")
    nh, hd = _shape(st, "q_rot", "inputs")[1:]
    nkv = _shape(st, "k_rot", "inputs")[1]
    vhd = _shape(st, "v", "inputs")[2]
    if int(v["n_kv_heads"]) != nkv or nh % nkv or _shape(st, outs[0])[-1] != nh * vhd \
            or _fmt(st, outs[0], "outputs") != "bf16":
        raise Gap(f"stage {sid}: heads q {nh} / kv {nkv} (op n_kv_heads {v['n_kv_heads']}), out {_shape(st, outs[0])}")
    # op_params scale = softmax_scale * (deploy q_scale) * (deploy k_scale) (the table folds them). Drafted only
    # when it equals the fact attn_scale (the deploy scales are 1: the table's out_of_scope already excludes
    # q_scale / v_scale != 1 with an fp8 query / cache): the step's own q / k / v scales are then applied at run
    # time (S.extra), never folded twice.
    scale = v["scale"]
    if not _num(scale) or abs(float(scale) - float(ctx.F.get("attn_scale") or 0)) > 1e-12 * abs(float(scale)):
        raise Gap(f"{src}: scale {scale!r} vs fact attn_scale {ctx.F.get('attn_scale')!r}: a deploy q / k scale "
                  f"folded into the op scale is not drafted")
    win = int(v["window"] or 0)
    if win != int(ctx.F.get("sliding_window") or 0):
        raise Gap(f"{src}: window {win} vs fact sliding_window {ctx.F.get('sliding_window')!r}")
    bs = int(v["block_size"])
    caches = ctx.F.get("kv_caches") or []
    if len(caches) != 1 or int(caches[0].get("block_size") or 0) != bs or int(caches[0].get("tokens_per_entry") or 1) != 1:
        raise Gap(f"stage {sid}: the capture records {len(caches)} caches {caches}: only one paged cache of block "
                  f"{bs} is drafted")
    lay = (st.get("kv_write") or {}).get("layout") or {}
    if lay.get("kv_strides") != v["kv_strides"] or lay.get("kv_fmt") != v["kv_fmt"] or int(lay.get("kv_heads") or 0) != nkv \
            or int(lay.get("qk") or 0) != hd or int(lay.get("v") or 0) != vhd:
        raise Gap(f"stage {sid}: the kv_write layout {lay} disagrees with {src}")
    strides = dict(v["kv_strides"])
    tile, seg = int(v["tile"]), int(v["segments"])
    if tile <= 0 or seg <= 0:
        raise Gap(f"{src}: tile {tile} / segments {seg}")
    sink = None
    if v["sinks"]:
        if not ctx.F.get("has_sinks"):
            raise Gap(f"{src}: sinks without the fact has_sinks")
        sink = _only_weight(ctx, sid)
        if _windex(ctx, sink) != ([nh], PORT_TORCH.get(op.get("sink_fmt") or "bf16")):
            raise Gap(f"stage {sid}: sink weight {sink} {_windex(ctx, sink)} is not [{nh}] {op.get('sink_fmt')}")
    elif st.get("weights"):
        raise Gap(f"stage {sid}: weights {st.get('weights')} without sinks")
    kvf, qf, pf = v["kv_fmt"], v["q_fmt"] or None, v["p_fmt"]
    kvh = f"_{sid}_kv"
    sc = f"_{sid}_scale"
    lines = [f"def {sc}(extra, name):",
             f'    """The step\'s {{q,k,v}}_scale (fp32 scalar), 1.0 when not recorded."""',
             "    t = (extra or {}).get(name)",
             "    return 1.0 if t is None else float(t)",
             "",
             "",
             f"def {kvh}(k_rot, v, extra):",
             f'    """What the step writes into the cache for its tokens, in cache units ({src}: kv_fmt {kvf!r}, '
             f'kv_scale {v["kv_scale"]!r}): (K [T, {nkv}, {hd}], V [T, {nkv}, {vhd}]) float64."""']
    if fp8:
        lines += [f"    ks = torch.tensor({sc}(extra, 'k_scale'), dtype=torch.float32)",
                  f"    vs = torch.tensor({sc}(extra, 'v_scale'), dtype=torch.float32)",
                  f"    return (L.round_to(L.f64(k_rot).to(torch.float32) / ks, {kvf!r}), "
                  f"L.round_to(L.f64(v).to(torch.float32) / vs, {kvf!r}))"]
    else:
        lines += [f"    return L.round_to(L.f64(k_rot), {kvf!r}), L.round_to(L.f64(v), {kvf!r})"]
    lines += ["", "",
              f"def {sid}(q_rot, k_rot, v, extra, W):",
              f'    """{st.get("native_op") or sid}.',
              "",
              f"    {src} ({_cite(op, 'kv_fmt', 'kv_scale', 'block_size', 'kv_strides', 'scale', 'q_fmt', 'p_fmt', 'tile', 'segments', 'window', 'sinks')}):",
              f"    one decode query per sequence; the sequence's keys / values before the current position from its "
              f"captured pages (LC.kv_entries: kv_window pages from first_block, read through kv_strides with "
              f"L.gather_strided_kv), the current position = this stage's own write ({kvh}). "
              + (f"The query quantised to {qf} ({_cite(rp, 'q_q_op')}: q * fp32(1 / q_scale) clamped to the "
                 f"format's range, {rp.get('_table')} ref); " if qf else "The query as given; ")
              + f"logits x scale{' * q_scale * k_scale' if fp8 else ''}, online softmax on {tile}-position tiles of "
                f"the absolute position grid in {seg} segment(s), P rounded to {pf} for the PV dot only"
              + (f", the sink logit seeding segment 0" if sink else "")
              + (f", the last {win} keys" if win else "") + (", output times v_scale" if fp8 else "")
              + "; stored bf16 (the port).",
              '    """',
              "    ents = LC.kv_entries(extra)",
              "    if len(ents) != 1:",
              "        raise ValueError(f'the step records {len(ents)} caches, the stage reads one')",
              "    wins = ents[0]['kv_window']",
              "    T = q_rot.shape[0]",
              "    if len(wins) != T:",
              "        raise ValueError(f'{T} query rows over {len(wins)} sequences: only one decode row per sequence')",
              f"    kw, vw = {kvh}(k_rot, v, extra)",
              "    q = L.f64(q_rot)"]
    if fp8:
        lines += [f"    qs, ks, vs = {sc}(extra, 'q_scale'), {sc}(extra, 'k_scale'), {sc}(extra, 'v_scale')"]
    if qf:
        qop = rp["q_q_op"]
        qexpr = ("q.to(torch.float32) * (1.0 / torch.tensor(qs, dtype=torch.float32))" if qop == "mul_recip"
                 else "q.to(torch.float32) / torch.tensor(qs, dtype=torch.float32)")
        lines += [f"    q = L.round_to(({qexpr}).clamp(-{L.FP8_MAX[qf]!r}, {L.FP8_MAX[qf]!r}), {qf!r})"]
    scale_expr = f"{float(scale)!r} * qs * ks" if fp8 else f"{float(scale)!r}"
    lines += ["    outs = []",
              "    for b, win in enumerate(wins):",
              "        sl, fb = int(win['seq_len']), int(win.get('first_block') or 0)",
              f"        K, V = L.gather_strided_kv(win['pages'], sl - 1, block_size={bs}, kv_heads={nkv}, k_dim={hd}, "
              f"v_dim={vhd}, strides={strides!r}, first_block=fb, fmt={kvf if fp8 else None!r})",
              "        K, V = torch.cat([K, kw[b:b + 1].cpu()], 0), torch.cat([V, vw[b:b + 1].cpu()], 0)",
              f"        o = L.decode_attention(q[b:b + 1], [K], [V], scale={scale_expr}, window={win or None!r}, "
              f"sinks={('L.f64(W(' + repr(sink) + '))') if sink else None}, p_fmt={pf!r}, p_tile={tile}, "
              f"p_segments={seg if seg > 1 else None!r}, first_pos=fb * {bs})",
              f"        outs.append(o.reshape(1, {nh * vhd})" + (" * vs)" if fp8 else ")"),
              "    return (torch.cat(outs, 0),)"]
    defs = "\n".join(lines) + "\n"
    ref = f"{sid}(X[r]['q_rot'], X[r]['k_rot'], X[r]['v'], S.extra(r, i), _W(S, r))"
    kv_ref = f"{kvh}(X[r]['k_rot'], X[r]['v'], S.extra(r, i))"
    ctxlen = int(ctx.F.get("max_model_len") or 0) or (win or 0)
    if not ctxlen:
        raise Gap("fact max_model_len not recorded (the context length of the PV / L sums)")
    if win:
        ctxlen = min(ctxlen, win)
    qterm = []
    if qf:
        qterm = [L.requant_flip_bound(_fp32_ops(L, 1, "the native's hardware reciprocal of q_scale (fact query_quant_op; "
                                                      "exact at a unit scale)"), qf,
                                      what=f"query quantised to {qf}")]
    b = L.compose(
        *qterm,
        L.dot(hd, "fp32", what=f"QK logits K={hd} in fp32 (the {'fp8 query and ' if qf else ''}cache values are "
                                f"the reference's own: no term)"),
        L.requant_flip_bound(L.Bound(1.0, ["the logit error of the native's fp32 QK dot and exp, relative to P, scales "
                                           "with |S| and is not bounded without it: taken at its cap (every P element "
                                           "may move)"]), pf, what=f"P numerator rounded to {pf} for the PV dot on the "
                                                                  f"same {tile}-tile / {seg}-segment grid"),
        L.dot(ctxlen, "fp32", what=f"PV and L accumulation over up to {ctxlen} keys"),
        _fp32_ops(L, 2, "acc / L and the segment combine"),
        L.rounding("bf16", "attention output"))
    numerics = {outs[0]: b.as_tol(2)}
    return StageCode(defs, ref, numerics, kv_ref=kv_ref,
                     report={"table": src, "native": "stub", "kv_ref": "own write (cache units)"})


# ---------------------------------------------------------------------------
# MoE: score router and experts (after contract_ref_emit_moe)
# ---------------------------------------------------------------------------

def _router_gqa(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    if ins != ["ln2_out"] or outs != ["topk_ids", "topk_weights"]:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not ln2_out -> (topk_ids, topk_weights)")
    op, dep, src = _template(ctx, sid, "router_topk")
    keys = ("n_experts", "scoring", "logits_fmt", "weight_fmt", "bias_fmt", "n_group", "topk_group", "group_score",
            "renormalize", "routed_scale", "tie_break", "id_order", "unbias", "renorm_eps", "weight_out_fmt")
    v = dict(zip(keys, _need(op, src, *keys)))
    grouped = bool(v["n_group"] and v["topk_group"]) and 0 < int(v["topk_group"]) < int(v["n_group"])
    k, n_exp, hidden = ctx.fact("topk", kind=int), ctx.fact("n_experts", kind=int), ctx.fact("hidden", kind=int)
    if int(v["n_experts"]) != n_exp or v["scoring"] != ctx.F.get("router_scoring") \
            or bool(v["renormalize"]) != bool(ctx.F.get("norm_topk_prob")) \
            or float(v["routed_scale"]) != float(ctx.F.get("moe_routed_scaling_factor") or 1.0) \
            or ctx.F.get("moe_apply_routed_scale_to_output"):
        raise Gap(f"{src}: n_experts / scoring / renormalize / routed_scale disagree with the facts")
    if _fmt(st, "topk_weights", "outputs") != v["weight_out_fmt"] or _fmt(st, "topk_ids", "outputs") != "int32":
        raise Gap(f"stage {sid}: output formats vs weight_out_fmt {v['weight_out_fmt']!r}")
    gate = _rw(ctx, sid, "gate")
    if _windex(ctx, gate) != ([n_exp, hidden], PORT_TORCH.get(v["weight_fmt"])):
        raise Gap(f"router weight {gate} {_windex(ctx, gate)} is not [{n_exp}, {hidden}] {v['weight_fmt']}")
    has_bias = bool(dep.get("correction_bias")) or bool(v["bias_fmt"])
    if has_bias != bool(ctx.F.get("router_bias")) or (v["unbias"] and not has_bias):
        raise Gap(f"{src}: correction bias {has_bias} vs fact router_bias {ctx.F.get('router_bias')!r}")
    _validated(sid, "router", scoring=v["scoring"], bias=has_bias, unbias=v["unbias"] or "", tie_break=v["tie_break"],
               id_order=v["id_order"], logits_fmt=v["logits_fmt"] or "", weight_out_fmt=v["weight_out_fmt"],
               renormalize=bool(v["renormalize"]), grouped=grouped)
    bias = None
    if has_bias:
        bias = _rw(ctx, sid, "bias")
        if _windex(ctx, bias) != ([n_exp], PORT_TORCH.get(v["bias_fmt"])):
            raise Gap(f"correction bias {bias} {_windex(ctx, bias)} is not [{n_exp}] {v['bias_fmt']}")
    lf = v["logits_fmt"] or None
    a = (f"L.topk_route(logits, {k}, scoring={v['scoring']!r}, renormalize={bool(v['renormalize'])!r}, "
         f"bias={('W(' + repr(bias) + ')') if bias else None}, routed_scale={float(v['routed_scale'])!r}, "
         f"tie={v['tie_break']!r}, unbias={v['unbias'] or ''!r}, renorm_eps={float(v['renorm_eps'])!r}, "
         f"id_order={v['id_order']!r})")
    lines = [f"def {sid}(ln2_out, W):",
             f'    """{st.get("native_op") or sid}.',
             "",
             f"    {src} ({_cite(op, 'scoring', 'logits_fmt', 'tie_break', 'id_order', 'unbias', 'renorm_eps', 'weight_out_fmt')}):",
             f"    logits x @ W^T {('stored ' + lf) if lf else 'unrounded (fp32 GEMM output)'}; {v['scoring']} scores; "
             + (f"top-{k} of score + correction bias, weights = the biased score in fp32 minus the bias; " if bias
                else f"top-{k} of the scores; ")
             + f"ties to the {v['tie_break']} expert; ids {v['id_order']}; renormalised {bool(v['renormalize'])}; weights "
               f"stored {v['weight_out_fmt']}. Returns (topk_ids as float64-valued ids, topk_weights): the reference's "
               f"own selection.",
             '    """',
             f"    logits = L.round_to(L.f64(ln2_out).reshape(-1, ln2_out.shape[-1]) @ L.f64(W({gate!r})).t(), {lf!r})",
             f"    w, ids = {a}",
             f"    return ids.to(F64), L.round_to(w, {v['weight_out_fmt']!r})"]
    defs = "\n".join(lines) + "\n"
    gemm = L.dot(hidden, "fp32", worst_case=True, what="gate logits GEMM (bf16 x bf16, fp32 acc), worst case")
    if lf:
        gemm = L.compose(gemm, _crossing(L, "the logits", lf))
    wb = L.compose(gemm.scaled(2, "a weight w_j = s_j / sum_k s_k moves with its own logit and the sum's: "
                                  "|d ln w_j| <= (1 + w_j) |dl| <= 2 |dl|, dl the ABSOLUTE logit error; the terms "
                                  "above are relative to |l| (to sum |x_i w_i| for the GEMM), so this is a bound "
                                  "only for logits |l| <= 1 and grows with |l| beyond: no fact records the logit "
                                  "magnitude (open numerics gap of the draft; the architect re-derives it)"),
                   _fp32_ops(L, 4 if bias else 3, "score, " + ("bias add / sub, " if bias else "") + "renormalising sum "
                                                  "and divide"),
                   L.rounding(v["weight_out_fmt"], "weights store"))
    ids_why = (f"ids = the reference's own top-{k} in float64 with the native's tie rule ({v['tie_break']}, "
               f"{v['id_order']}); a near tie may go the other way (LAYER's decoder compare excuses router ties)")
    return StageCode(defs, f"{sid}(X[r]['ln2_out'], _W(S, r))",
                     {"topk_ids": L.exact(ids_why), "topk_weights": wb.as_tol(2)},
                     report={"table": src, "native": "stub"})


def _experts_gqa(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    if ins != ["ln2_out", "topk_ids", "topk_weights"] or outs != ["mlp_out"]:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not (ln2_out, topk_ids, topk_weights) -> mlp_out")
    op, dep, src = _template(ctx, sid, "moe_experts")
    keys = ("w_fmt", "n_experts", "inter", "gate_up", "act", "act_alpha", "act_limit", "act_residual", "acc",
            "bias_fmt", "inter_fmt", "gamma_at", "expert_out_fmt", "combine_fmt", "out_fmt", "out_scale", "addend")
    v = dict(zip(keys, _need(op, src, *keys)))
    if float(v["act_alpha"]) != 1.0 or v["act_limit"] is not None or v["act_residual"] or v["acc"] != "fp32" \
            or v["bias_fmt"] or float(v["out_scale"]) != 1.0 or op.get("act_beta") not in (0, 0.0, None) \
            or op.get("act_linear_beta") is not None or dep.get("has_bias") or dep.get("expert_parallel") \
            or ctx.F.get("expert_parallel") is not False:
        raise Gap(f"{src}: {_cite(op, 'act_alpha', 'act_limit', 'act_residual', 'acc', 'bias_fmt', 'out_scale', 'act_beta')}"
                  f" / expert parallel: only plain silu * up, no bias, no scale, all experts on every rank is drafted")
    tp, ar = _tp_ar(ctx, sid)
    gu_fmt = op.get("gu_fmt") or None
    inner = op.get("gate_act_fmt") or None
    _validated(sid, "experts", w_fmt=v["w_fmt"], gate_up=v["gate_up"], gu_fmt=gu_fmt or "", gate_act_fmt=inner or "",
               act=v["act"], inter_fmt=v["inter_fmt"], gamma_at=v["gamma_at"], expert_out_fmt=v["expert_out_fmt"],
               combine_fmt=v["combine_fmt"], out_fmt=v["out_fmt"], addend=v["addend"] or "", allreduce=ar)
    hidden, inter = ctx.fact("hidden", kind=int), ctx.fact("moe_inter_per_rank", kind=int)
    n_exp, k = ctx.fact("n_experts", kind=int), ctx.fact("topk", kind=int)
    if int(v["n_experts"]) != n_exp or int(v["inter"]) != inter or _fmt(st, "mlp_out", "outputs") != v["out_fmt"]:
        raise Gap(f"{src}: n_experts {v['n_experts']} / inter {v['inter']} / out {v['out_fmt']} vs facts / port")
    if v["w_fmt"] == "mxfp4":
        g = op.get("w_group")
        # L.dequant_mxfp4 decodes one e8m0 scale per 32 K values: any other group keeps the stub
        if g != 32 or op.get("scale_fmt") != "e8m0" or op.get("scale_swizzle"):
            raise Gap(f"{src}: mxfp4 {_cite(op, 'w_group', 'scale_fmt', 'scale_swizzle')}: only unswizzled e8m0 "
                      f"scales per 32 (L.dequant_mxfp4) are drafted")
        g = int(g)
        names = {key: _rw(ctx, sid, key) for key in ("w13", "w13_scale", "w2", "w2_scale")}
        want = {"w13": [n_exp, hidden // 2, 2 * inter], "w13_scale": [n_exp, hidden // g, 2 * inter],
                "w2": [n_exp, inter // 2, hidden], "w2_scale": [n_exp, inter // g, hidden]}
        bad = [f"{key} {n} {_windex(ctx, n)}" for key, n in names.items() if _windex(ctx, n) != (want[key], "uint8")]
        if bad or hidden % g or inter % g:
            raise Gap(f"stage {sid}: mxfp4 storage is not the strided [E, K/2, N] / [E, K/32, N] uint8 layout: {bad}")
        w13 = f"lambda e: L.dequant_mxfp4(W({names['w13']!r}), W({names['w13_scale']!r}), e)"
        w2 = f"lambda e: L.dequant_mxfp4(W({names['w2']!r}), W({names['w2_scale']!r}), e)"
        wnote = "mxfp4 weights (e2m1 + e8m0 per 32, strided [E, K/2, N] storage) decoded"
    else:
        # the stage's weights are the deployed backend's experts tensors in the template's order (deploy_map
        # tables.<backend>.moe_experts._weights: w13, w2 for an unquantized backend); the shapes confirm it
        ws = [str(w) for w in st.get("weights") or []]
        if len(ws) != 2:
            raise Gap(f"stage {sid}: weights {ws} are not the backend's (w13, w2) experts tensors")
        names = {"w13": ws[0], "w2": ws[1]}
        want = {"w13": [n_exp, 2 * inter, hidden], "w2": [n_exp, hidden, inter]}
        bad = [f"{key} {n} {_windex(ctx, n)}" for key, n in names.items()
               if _windex(ctx, n) != (want[key], PORT_TORCH.get(v["w_fmt"]))]
        if bad:
            raise Gap(f"stage {sid}: expert weights are not [E, 2I, H] / [E, H, I] {v['w_fmt']}: {bad}")
        w13 = f"lambda e: W({names['w13']!r})[e]"
        w2 = f"lambda e: W({names['w2']!r})[e]"
        wnote = f"{v['w_fmt']} weights [E, 2I, H] / [E, H, I]"
    helper = f"_{sid}_routed"
    lines = [f"def {helper}(ln2_out, topk_ids, topk_weights, W):",
             f'    """Routed experts of one rank ({src}: {_cite(op, "w_fmt", "gate_up", "act", "gu_fmt", "gate_act_fmt", "inter_fmt", "gamma_at", "expert_out_fmt", "combine_fmt", "out_fmt")}): '
             f'{wnote}, all {n_exp} experts on the rank (its {inter}-wide shard). Per token and selected expert: '
             f'gu = x @ w13^T{(" stored " + gu_fmt) if gu_fmt else ""}; {v["gate_up"]} gate | up, silu(g)'
             f'{(" stored " + inner) if inner else ""} * u stored {v["inter_fmt"]}; the w2 GEMM times the router '
             f'weight stored {v["expert_out_fmt"]}; the {k} rows summed in {v["combine_fmt"]}, stored {v["out_fmt"]}."""',
             f"    y = L.moe(ln2_out, {w13}, {w2}, topk_weights.reshape(-1, {k}), topk_ids.reshape(-1, {k}).long(), "
             f"act='silu', gate_up={v['gate_up']!r}, gu_round={gu_fmt!r}, act_inner_round={inner!r}, "
             f"act_round={v['inter_fmt']!r}, out_round={v['expert_out_fmt']!r})",
             f"    return L.round_to(y, {v['out_fmt']!r})",
             "",
             "",
             f"def {sid}(X, Wr):",
             f'    """{st.get("native_op") or sid}.',
             "",
             f"    Every rank's routed experts ({helper}), then the TP all-reduce over the {tp} ranks rounded {ar} to "
             f"{v['out_fmt']} (stage allreduce.round = fact ar_round). X = {{rank: {{port: tensor}}}} (all ranks).",
             '    """',
             f"    parts = [{helper}(X[q]['ln2_out'], X[q]['topk_ids'], X[q]['topk_weights'], Wr(q)) for q in sorted(X)]",
             f"    return (L.round_to(L.allreduce(parts), {v['out_fmt']!r}, {ar!r}),)"]
    defs = "\n".join(lines) + "\n"
    b = L.dot(hidden, "fp32", what=f"w13 GEMM K={hidden} (fp32 acc)")
    if gu_fmt:
        b = L.requant_flip_bound(b, gu_fmt, what=f"w13 output stored {gu_fmt}")
    b = b + _fp32_ops(L, 3, "silu (exp, add, divide)")
    if inner:
        b = L.requant_flip_bound(b, inner, what=f"silu(g) stored {inner}")
    b = L.requant_flip_bound(b + _fp32_ops(L, 1, "silu(g) * u"), v["inter_fmt"],
                             what=f"activation stored {v['inter_fmt']}")
    b = b + L.dot(inter, "fp32", what=f"w2 GEMM K={inter} times the router weight (fp32)")
    b = L.max_over(b, hidden)
    b = L.compose(b, _crossing(L, "per-expert down row (x router weight)", v["expert_out_fmt"]),
                  L.dot(k, "fp32", what=f"{v['combine_fmt']} sum of the {k} expert rows"),
                  _crossing(L, "the rank's routed sum", v["out_fmt"]),
                  L.allreduce_bound(tp, None, v["out_fmt"], out_round=ar))
    b.why.append("the reference stores every rank's partial itself (allreduce_bound partial_fmt=None)")
    return StageCode(defs, f"{sid}(X, lambda q: _W(S, q))", {"mlp_out": b.as_tol(2)},
                     report={"table": src, "native": "stub"})


def _after(key, fn):
    """Register ``fn`` for ``key`` behind the family already registered there: that one first; this one only
    where it raises Gap, and its Gap message is kept when this one cannot draft the stage either."""
    prev = RE.FAMILIES.get(key)
    if getattr(prev, "_gqa_after", None) is fn:
        return

    def both(ctx, sid):
        if prev is None:
            return fn(ctx, sid)
        try:
            return prev(ctx, sid)
        except Gap as g:
            first = g
        try:
            return fn(ctx, sid)
        except Gap:
            raise first
    both._gqa_after = fn
    RE.FAMILIES[key] = both


_after(("moe_routed", "router"), _router_gqa)
_after(("moe_routed", "experts_ar"), _experts_gqa)


def gqa_cut(stages):
    """True for the GQA / MoE seed's cut (a packed qkv_proj stage): contract_draft drafts it runnable only when
    every stage, check and LAYER is."""
    return any(s.get("id") == "qkv_proj" for s in stages or [])


__all__ = ["VALIDATED", "gqa_cut", "norm_stage", "qkv_proj_stage", "qk_rope_stage", "attn_stage", "o_proj_ar_stage",
           "gate_up_stage", "down_ar_stage"]
