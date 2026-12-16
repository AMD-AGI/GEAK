"""O2 family: the routed-MoE stages (recipe moe_routed): router, shared_gate_up, shared_down, experts_ar.

Every rounding / format choice of a native op is a ``ref`` parameter of the backend table the stage's recipe
``native`` names (each citing the table's fact ids); the scalars come from the config facts and are
cross-checked with the stage's ports and the loaded weights (``weight_index``). Anything missing or
disagreeing keeps the stage a stub (``Gap``).

  router          table op ``router``: logits_fmt (the gate GEMM's output format), scoring, tie / unbias /
                  id_order (score routing: selection by score + correction bias, the bias removed from the
                  weights as the native does), hash_ids (hash routing: ids = table[input_ids]), weights_fmt,
                  routed_scale_on, requires_env (the deployment environment the path facts hold for),
                  softplus_threshold (the native's softplus switch: the logit magnitude of the score bound).
                  Score routing also reports per step the near-tie tokens at the top-k boundary (REPORT).
                  Facts: has_hash_router, router_scoring, router_bias, norm_topk_prob, topk,
                  moe_routed_scaling_factor, moe_apply_routed_scale_to_output, router_logits_dtype, env.
                  topk_ids are the reference's OWN selection (float64-valued ids), never the capture's.
  shared_gate_up  table op ``linear`` (B-preshuffled fp8 block GEMM): w_layout, w_fmt, block, act_group,
                  act_fmt, act_scale_op, act_q_op, act_eps, acc, out_fmt, out_round (call-site independent),
                  and this call site's gated epilogue epilogues[<stage id>] = {act, gate_up, clamp, inner_round,
                  out_fmt}. Limit = fact moe_act_limit.
  shared_down     the resolved template's op_params (stages.json): weight_fmt, w_preshuffle, block, act_fmt,
                  act_group, act_eps, act_scale_op, act_q_op, acc, epilogue; deploy out_dtype / bias.
  experts_ar      table op ``experts``: w_storage, experts_per_rank, gate_up, act, act_clamp, act_inner_round,
                  gu_fmt, act_fmt, gamma, down_fmt, sum_acc, sum_fmt, combine_fmt; the all-reduce rounding is
                  the stage's ``allreduce.round`` (= fact ar_round). Its reference reads every rank's inputs.

No model or backend is named in code: the branches are on recipe stage ids, ports, facts and parameters.
Only the variants in VALIDATED (the ones the gold fixtures pass) are drafted; any other keeps the stub.
"""

from __future__ import annotations

from contract_ref_emit import PORT_TORCH, Gap, StageCode, family

RECIPE = "moe_routed"

# Invariant 4: the variants the gold fixtures validate (each passes on every fixture and step). Any other value
# of a table parameter / fact / port shape keeps the stub, with the reason "variant not validated on gold";
# widen an entry only together with a fixture that validates it.
VALIDATED = {
    "router": {"logits_fmt": {"fp32"}, "scoring": {"sqrtsoftplus"}, "weights_fmt": {"fp32"}, "tie": {"lower_id"},
               "unbias": {"fp32_sub"}, "id_order": {"score_desc"}, "renormalize": {True},
               "score_routing_bias": {True}},
    "shared_gate_up": {"out_round": {"rne"}, "out_fmt": {"bf16"}, "act": {"silu"}, "gate_up": {"concat"},
                       "clamp": {"swiglu_limit"}, "inner_round": {"bf16"}, "epi_out_fmt": {"bf16"}},
    "shared_down": {"out_fmt": {"bf16"}, "act_scale_op": {"mul_recip"}, "act_q_op": {"mul_recip"}},
    "experts_ar": {"gate_up": {"concat"}, "act_clamp": {"swiglu_limit"}, "act_inner_round": {""},
                   "gu_fmt": {"bf16"}, "act_fmt": {"bf16"}, "down_fmt": {"bf16"}, "sum_fmt": {"bf16"},
                   "combine_fmt": {"bf16"}, "addends": {1}, "ar_round": {"trunc"}},
}


def _validated(sid, kind, **vals):
    """Gap unless every value is one the gold validates for stage kind ``kind`` (VALIDATED)."""
    bad = {k: v for k, v in vals.items() if v not in VALIDATED[kind][k]}
    if bad:
        raise Gap(f"stage {sid}: variant not validated on gold: {bad} (validated: "
                  f"{ {k: sorted(VALIDATED[kind][k], key=str) for k in bad} })")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _weight(ctx, sid, key):
    """The stage weight of the recipe's ``ref_weights[key]`` role. ``role|suffix``: the one weight of that role
    (contract_aliases) whose name ends with ``suffix`` (a tensor inside the role's module)."""
    import contract_aliases as CA
    role = ((ctx.specs.get(sid) or {}).get("ref_weights") or {}).get(key)
    if not role or str(role).startswith("$"):
        raise Gap(f"recipe gives no (resolved) ref_weights[{key!r}] for stage {sid}: {role!r}")
    if "|" not in role:
        return ctx.weight(sid, key)
    base, suffix = role.split("|", 1)
    ws = [str(w) for w in ctx.by_id[sid].get("weights") or []]
    hits = [w for w in CA.weight_hits(base, ws) if w.endswith(suffix)]
    if not hits and ctx.F.get("run_aliases"):
        # W2: the run-local tensor rename (C/run_aliases.json weight_suffix) when the table's own name is absent
        import contract_identify as CI
        for alt in CI.suffix_alternatives([suffix], ctx.F["run_aliases"])[1:]:
            hits = [w for w in CA.weight_hits(base, ws) if w.endswith(alt)]
            if hits:
                break
    if len(hits) != 1:
        raise Gap(f"stage {sid}: {len(hits)} weights of role {role!r} among {ws}")
    return hits[0]


def _windex(ctx, name):
    """(shape, dtype) of a loaded weight (facts weight_index)."""
    rec = (ctx.F.get("weight_index") or {}).get(name)
    if not rec:
        raise Gap(f"weight {name!r} not in the loaded weight index")
    return list(rec[0]), str(rec[1])


def _by_gfx(ctx, p, key):
    v = p.get(key)
    if isinstance(v, dict):
        gfx = str(ctx.F.get("gfx") or "")
        hit = next((val for k, val in sorted(v.items(), key=lambda kv: -len(kv[0])) if gfx and gfx.startswith(k)),
                   None)
        if hit is None:
            raise Gap(f"{p.get('_table')}: ref parameter {key} has no value for gfx {gfx or '?'}")
        return hit
    return v


def _cite(p, *keys):
    f = []
    for k in keys:
        for x in (p.get("_facts") or {}).get(k) or []:
            if x not in f:
                f.append(x)
    return f"{p.get('_table')} facts {', '.join(f) or '-'}"


def _ports(st, side):
    return [x.get("name") for x in st.get(side) or []]


def _fmt(st, name, side="inputs"):
    return next((x.get("dtype") for x in st.get(side) or [] if x.get("name") == name), None)


def _act_limit(ctx, clamp, table):
    if clamp in ("", None):
        return None
    if clamp != "swiglu_limit":
        raise Gap(f"{table}: clamp {clamp!r} is not 'swiglu_limit' or ''")
    lim = ctx.F.get("moe_act_limit")
    if not _num(lim) or lim <= 0:
        raise Gap(f"{table}: a clamped activation without a recorded fact moe_act_limit ({lim!r})")
    return float(lim)


def _crossing(L, what, fmt="bf16"):
    u = L.unit_roundoff(fmt)
    return L.Bound(2 * u, [f"{what} stored {fmt} (to nearest) on both sides: an element whose value moved across a "
                           f"rounding boundary moves one ulp <= 2u|x| = {2 * u:.3g} (max metric: one element suffices)"])


def _fp32_ops(L, n, what):
    u = L.unit_roundoff("fp32")
    return L.Bound(n * u, [f"{what}: {n} fp32 roundings / approximate ops of u32={u:.3g}"])


# ---------------------------------------------------------------------------
# router
# ---------------------------------------------------------------------------

@family((RECIPE, "router"))
def router_stage(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    hashed = "input_ids" in ins
    if outs != ["topk_ids", "topk_weights"] or ins[0:1] != ["ln2_out"] or ins not in (["ln2_out"], ["ln2_out", "input_ids"]):
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not (ln2_out[, input_ids]) -> (topk_ids, topk_weights)")
    if bool(ctx.F.get("has_hash_router")) != hashed:
        raise Gap(f"stage {sid}: input_ids port {hashed} disagrees with fact has_hash_router "
                  f"{ctx.F.get('has_hash_router')!r}")
    p = ctx.ref_params(sid, "router")
    env_need, logits_fmt, scoring, weights_fmt, scale_on = ctx.need(
        p, "requires_env", "logits_fmt", "scoring", "weights_fmt", "routed_scale_on", what=f"stage {sid}:")
    env = ctx.F.get("env") or {}
    bad = [f"{k}={env.get(k)!r} (needs {v!r})" for k, v in dict(env_need).items() if str(env.get(k)) != str(v)]
    if bad:
        raise Gap(f"{p['_table']}: the routing path facts hold for env {env_need}; deployed {bad}")
    if scoring != ctx.fact("router_scoring", kind=str):
        raise Gap(f"{p['_table']}: scoring {scoring!r} vs fact router_scoring {ctx.F.get('router_scoring')!r}")
    if logits_fmt != ctx.fact("router_logits_dtype", kind=str) or logits_fmt not in ("fp32", "bf16", "fp16"):
        raise Gap(f"{p['_table']}: logits_fmt {logits_fmt!r} vs fact router_logits_dtype "
                  f"{ctx.F.get('router_logits_dtype')!r}")
    if weights_fmt != _fmt(st, "topk_weights", "outputs") or weights_fmt not in ("fp32", "bf16", "fp16"):
        raise Gap(f"{p['_table']}: weights_fmt {weights_fmt!r} vs port topk_weights "
                  f"{_fmt(st, 'topk_weights', 'outputs')!r}")
    if scale_on != "weights" or ctx.F.get("moe_apply_routed_scale_to_output") is not False:
        raise Gap(f"{p['_table']}: routed scale on {scale_on!r}, fact moe_apply_routed_scale_to_output "
                  f"{ctx.F.get('moe_apply_routed_scale_to_output')!r}: only the scale applied once in the weights "
                  f"is drafted")
    k = ctx.fact("topk", kind=int)
    renorm = ctx.fact("norm_topk_prob", kind=bool)
    _validated(sid, "router", logits_fmt=logits_fmt, scoring=scoring, weights_fmt=weights_fmt, renormalize=renorm)
    (threshold,) = ctx.need(p, "softplus_threshold", what=f"stage {sid}:")
    if not _num(threshold) or threshold <= 0:
        raise Gap(f"{p['_table']}: softplus_threshold {threshold!r} is not a positive number")
    scale = ctx.fact("moe_routed_scaling_factor")
    if not _num(scale):
        raise Gap(f"fact moe_routed_scaling_factor {scale!r} is not a number")
    hidden, n_exp = ctx.fact("hidden", kind=int), ctx.fact("n_experts", kind=int)
    gate = _weight(ctx, sid, "gate")
    gshape, _ = _windex(ctx, gate)
    if gshape != [n_exp, hidden]:
        raise Gap(f"router weight {gate} {gshape} is not [n_experts {n_exp}, hidden {hidden}]")
    has_bias = ctx.F.get("router_bias")
    if not isinstance(has_bias, bool):
        raise Gap("fact router_bias not recorded")
    if hashed:
        (hash_ids,) = ctx.need(p, "hash_ids", what=f"stage {sid}:")
        if hash_ids != "table_at_input_ids" or has_bias:
            raise Gap(f"{p['_table']}: hash ids {hash_ids!r}, router_bias {has_bias}: only bias-free table[input_ids] "
                      f"routing is drafted")
        table = _weight(ctx, sid, "table")
        tshape, tdt = _windex(ctx, table)
        if len(tshape) != 2 or tshape[1] != k or not tdt.startswith("int"):
            raise Gap(f"hash table {table} {tshape} {tdt} is not an integer [vocab, topk={k}] table")
        tie = unbias = id_order = None
        bias = None
    else:
        tie, unbias, id_order = ctx.need(p, "tie", "unbias", "id_order", what=f"stage {sid}:")
        _validated(sid, "router", score_routing_bias=has_bias, tie=tie, unbias=unbias, id_order=id_order)
        bias = _weight(ctx, sid, "bias")
        if _windex(ctx, bias)[0] != [n_exp]:
            raise Gap(f"correction bias {bias} is not [n_experts {n_exp}]")

    # ---- numerics (relative bounds of one score s = sqrt(softplus(l)); every term derived, nothing fitted)
    import math
    M = float(threshold)
    u32 = L.unit_roundoff("fp32")
    gemm = L.dot(hidden, "fp32", what=f"router logits GEMM bf16 x bf16 -> {logits_fmt}").scaled(
        max(M / 2, 0.5), f"sqrt(softplus(l)) condition: d ln s / dl = sigmoid(l) / (2 softplus(l)) <= 1/2 per unit "
                         f"of absolute logit error (sigmoid <= softplus); the GEMM's relative error taken against a "
                         f"logit magnitude up to the native's softplus switch M={M:g} (fact score_routing; above it "
                         f"softplus = l and d ln s / d ln l = 1/2)")
    fast = L.Bound((M * math.log2(math.e) + 4) * u32, [
        f"native __expf / __logf (fact score_routing) for |l| <= M: exp2(l log2 e) moves by |l| log2(e) u <= "
        f"{M * math.log2(math.e):.3g}u through the rounded argument, + 1 ulp hardware exp2, + 1 ulp hardware log2 "
        f"and the ln 2 multiply, + the 1 + e^l add: {(M * math.log2(math.e) + 4) * u32:.3g} (a logit far below 0 "
        f"has a score below e^(l/2), which enters the RMS-floored comparison at that size)"])
    score = L.compose(gemm, fast, _fp32_ops(L, 1 if hashed else 3, "sqrt" + ("" if hashed else ", bias add / sub")))
    tie_rel = score.as_tol(2)["tol"]
    wb = L.compose(score.scaled(2, "renormalised w_i = s_i / sum_j s_j: the relative errors of s_i and of the sum "
                                   "add"),
                   L.dot(k, "fp32", what=f"sum of the {k} selected weights"),
                   _fp32_ops(L, 2, "renormalising divide, routed scale"),
                   L.rounding(weights_fmt, "weights store"))
    ids_why = ("ids = the table at input_ids: a lookup, identical on both sides" if hashed else
               f"ids = the reference's own top-{k} selection in float64 (ties to the {tie} expert, the native's "
               f"rule); the native ranks fp32 scores, so a near tie (gap <= {tie_rel:.3g} relative, the score bound) "
               f"may go the other way: LAYER's router_topk rule excuses it, the single-check (mlp) compare does not; "
               f"REPORT[{sid}][step] counts such tokens")
    numerics = {"topk_ids": L.exact(ids_why), "topk_weights": wb.as_tol(2)}

    # ---- code
    a = ", ".join(ins)
    logits_expr = (f"L.round_to(L.f64(ln2_out).reshape(-1, ln2_out.shape[-1]) @ L.f64(W({gate!r})).t(), "
                   f"{logits_fmt!r})")
    lines = [f"def {sid}({a}, W):",
             f'    """{st.get("native_op") or sid}.',
             "",
             f"    {p['_table']} ({_cite(p, 'logits_fmt', 'scoring', 'tie', 'unbias', 'hash_ids', 'weights_fmt', 'routed_scale_on')}):",
             f"    logits x @ W^T stored {logits_fmt}; scores {scoring}; renormalise {renorm} (norm_topk_prob); x {scale} "
             f"(moe_routed_scaling_factor) in the weights; weights stored {weights_fmt}.",
             ("    ids = the token-id -> expert-ids table at input_ids (table column order)." if hashed else
              f"    ids = the reference's own top-{k} of score + correction bias (ties to the {tie} expert, "
              f"{id_order}); weights = the biased score held in fp32 minus the bias at those ids."),
             "    Returns (topk_ids as float64-valued ids, topk_weights).",
             '    """',
             f"    logits = {logits_expr}"]
    if hashed:
        lines += [f"    ids = W({table!r})[input_ids.reshape(-1).long()]",
                  f"    w, ids = L.topk_route(logits, {k}, scoring={scoring!r}, renormalize={renorm!r}, "
                  f"routed_scale={float(scale)!r}, fixed_ids=ids)"]
    else:
        lines += [f"    w, ids = L.topk_route(logits, {k}, scoring={scoring!r}, renormalize={renorm!r}, bias=W({bias!r}), "
                  f"routed_scale={float(scale)!r}, tie={tie!r}, unbias={unbias!r}, id_order={id_order!r})"]
    lines.append(f"    return ids.to(F64), L.round_to(w, {weights_fmt!r})")
    call = f"{sid}({', '.join(f'X[r][{n!r}]' for n in ins)}, _W(S, r))"
    if hashed:
        ref = call
    else:
        if k >= n_exp:
            raise Gap(f"stage {sid}: topk {k} >= n_experts {n_exp}")
        lines += ["", "",
                  f"def _{sid}_near_ties(i, ln2_out, W, out):",
                  f'    """REPORT[{sid!r}][step] = the most tokens (over the calls of the step) whose {k}-th and '
                  f'{k + 1}-th biased scores lie within the derived score bound ({tie_rel:.3g} relative) of each '
                  f'other: there the native\'s fp32 ranking may pick the other expert, and an mlp failure on that '
                  f'step is a routing tie, not a modelling error. Returns ``out`` unchanged."""',
                  f"    s = L.router_scores({logits_expr}, {scoring!r})",
                  f"    v, idx = (s + L.f64(W({bias!r})).reshape(1, -1)).topk({k + 1}, dim=-1)",
                  "    sk = s.gather(1, idx)",
                  f"    near = (v[:, {k - 1}] - v[:, {k}]) <= {tie_rel!r} * (sk[:, {k - 1}].abs() + sk[:, {k}].abs())",
                  f"    d = REPORT.setdefault({sid!r}, {{}})",
                  "    d[int(i)] = max(d.get(int(i), 0), int(near.sum()))",
                  "    return out"]
        ref = f"_{sid}_near_ties(i, X[r]['ln2_out'], _W(S, r), {call})"
    defs = "\n".join(lines) + "\n"
    return StageCode(defs, ref, numerics, report={"table": p["_table"], "native": "stub"})


# ---------------------------------------------------------------------------
# shared expert
# ---------------------------------------------------------------------------

@family((RECIPE, "shared_gate_up"))
def shared_gate_up_stage(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    if ins != ["ln2_out"] or outs != ["shared_act"]:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not ln2_out -> shared_act")
    if not ctx.F.get("shared_gate_up_repacked"):
        raise Gap(f"stage {sid}: only the repacked (B-preshuffled) shared gate_up is drafted")
    p = ctx.ref_params(sid, "linear")
    keys = ("w_layout", "w_fmt", "block", "act_group", "act_fmt", "act_scale_op", "act_q_op", "act_eps", "acc",
            "out_fmt", "out_round")
    vals = dict(zip(keys, ctx.need(p, *keys, what=f"stage {sid}:")))
    (epis,) = ctx.need(p, "epilogues", what=f"stage {sid}:")
    epi = epis.get(sid) if isinstance(epis, dict) else None
    ekeys = ("act", "gate_up", "clamp", "inner_round", "out_fmt")
    if not isinstance(epi, dict) or any(epi.get(x) is None for x in ekeys):
        raise Gap(f"{p['_table']}: ref parameter epilogues has no complete entry {list(ekeys)} for call site "
                  f"{sid!r}: {epi!r}")
    w_fmt, act_fmt = _by_gfx(ctx, p, "w_fmt"), _by_gfx(ctx, p, "act_fmt")
    block, group = [int(b) for b in vals["block"]], int(vals["act_group"])
    if vals["acc"] != "fp32" or act_fmt not in L.FP8_MAX:
        raise Gap(f"{p['_table']}: ref parameters out of range ({vals})")
    _validated(sid, "shared_gate_up", out_round=vals["out_round"], out_fmt=vals["out_fmt"], act=epi["act"],
               gate_up=epi["gate_up"], clamp=epi["clamp"], inner_round=epi["inner_round"], epi_out_fmt=epi["out_fmt"])
    limit = _act_limit(ctx, epi["clamp"], p["_table"])
    hidden, inter = ctx.fact("hidden", kind=int), ctx.fact("shared_inter", kind=int)
    wn, sn = _weight(ctx, sid, "weight"), _weight(ctx, sid, "scale")
    (wshape, wdt), (sshape, sdt) = _windex(ctx, wn), _windex(ctx, sn)
    nb = [-(-2 * inter // block[0]), -(-hidden // block[1])]
    bad = []
    if wshape != [2 * inter, hidden] or wdt != PORT_TORCH.get(w_fmt):
        bad.append(f"weight {wn} {wshape} {wdt} is not [2 x shared_inter, hidden] {w_fmt}")
    if sshape != nb or sdt != "float32":
        bad.append(f"block scale {sn} {sshape} {sdt} is not fp32 {nb}")
    if hidden % group:
        bad.append(f"hidden {hidden} not a multiple of act_group {group}")
    if _fmt(st, "shared_act", "outputs") != epi["out_fmt"]:
        bad.append(f"formats: port {_fmt(st, 'shared_act', 'outputs')}, epilogue out_fmt {epi['out_fmt']}")
    if bad:
        raise Gap(f"stage {sid}: {bad}")
    inner = epi["inner_round"] or None
    rm = vals["out_round"]
    lines = [f"def {sid}(ln2_out, W):",
             f'    """{st.get("native_op") or sid}.',
             "",
             f"    GEMM ({_cite(p, 'w_layout', 'w_fmt', 'block', 'act_quant', 'act_group', 'act_scale_op', 'acc', 'out_fmt')}): "
             f"the weight un-shuffled from the {tuple(vals['w_layout'])} B-preshuffle, {w_fmt} with the module's "
             f"{block} block scale; activation quant {act_fmt} per 1x{group} (scale {vals['act_scale_op']}, quotient "
             f"{vals['act_q_op']}, amax floor {vals['act_eps']}); fp32 accumulation, stored {vals['out_fmt']} ({rm}).",
             f"    Epilogue of call site {sid} ({_cite(p, 'epilogues')}): "
             f"{epi['gate_up']} gate | up, silu(min(g, {limit})) * clamp(u, -{limit}, {limit}) (fact moe_act_limit), "
             f"silu stored {inner or 'unrounded'} before the product, the product stored {epi['out_fmt']}.",
             '    """',
             f"    w_unshuf = L.unshuffle_bpreshuffle(W({wn!r}), {tuple(int(x) for x in vals['w_layout'])!r})",
             f"    y = L.round_to(L.fp8_block_linear(ln2_out, w_unshuf, W({sn!r}), {tuple(block)!r}, fmt={act_fmt!r}, "
             f"act_group={group}, scale_op={vals['act_scale_op']!r}, q_op={vals['act_q_op']!r}, "
             f"eps={float(vals['act_eps'])!r}), {vals['out_fmt']!r}, {rm!r})",
             f"    h = L._gated_act(y, act='silu', gate_up={epi['gate_up']!r}, alpha=1.0, limit={limit!r}, "
             f"residual=False, inner_round={inner!r})",
             f"    return (L.round_to(h, {epi['out_fmt']!r}),)"]
    defs = "\n".join(lines) + "\n"
    ref = f"{sid}(X[r]['ln2_out'], _W(S, r))"
    out_cross = _crossing(L, "gate_up GEMM output")
    b = L.compose(L.dot(hidden, "fp32", what=f"gate_up GEMM K={hidden} (the first act quant reads the stage input: "
                                              f"no term)"),
                  out_cross,
                  _fp32_ops(L, 3, "silu (exp, add, divide)"),
                  *([_crossing(L, "silu(min(g, limit)) before the product")] if inner else []),
                  _crossing(L, "silu * clamp(u) product"))
    return StageCode(defs, ref, {"shared_act": b.as_tol(2)}, report={"table": p["_table"], "native": "stub"})


@family((RECIPE, "shared_down"))
def shared_down_stage(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    if ins != ["shared_act"] or outs != ["shared_out"]:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not shared_act -> shared_out (a gated shared expert is "
                  f"not drafted)")
    t = st.get("template") or {}
    op, dep = t.get("op_params") or {}, t.get("deploy") or {}
    if t.get("op") != "linear" or not t.get("resolve_ok") or not op:
        raise Gap(f"stage {sid}: no resolved linear template (op_params) to read the deployment parameters from")
    need = ("weight_fmt", "w_preshuffle", "block", "act_fmt", "act_group", "act_eps", "act_scale_op", "act_q_op",
            "acc", "epilogue")
    miss = [k for k in need if op.get(k) is None]
    if miss or dep.get("out_dtype") is None or dep.get("bias") is None:
        raise Gap(f"stage {sid}: template op_params lack {miss or ['deploy out_dtype / bias']}")
    block = [int(op["block"]["n"]), int(op["block"]["k"])] if isinstance(op["block"], dict) else [int(x) for x in op["block"]]
    w_fmt, act_fmt, group = op["weight_fmt"], op["act_fmt"], int(op["act_group"])
    out_fmt = dep["out_dtype"]
    bad = []
    if op["w_preshuffle"] or op["epilogue"] or dep["bias"] or op["acc"] != "fp32":
        bad.append(f"preshuffle {op['w_preshuffle']}, epilogue {op['epilogue']!r}, bias {dep['bias']}, acc {op['acc']}")
    if act_fmt not in L.FP8_MAX or op["act_scale_op"] not in L.SCALE_OPS or op["act_q_op"] not in L.SCALE_OPS:
        bad.append(f"act quant {act_fmt} {op['act_scale_op']} {op['act_q_op']}")
    hidden, inter = ctx.fact("hidden", kind=int), ctx.fact("shared_inter", kind=int)
    wn, sn = _weight(ctx, sid, "weight"), _weight(ctx, sid, "scale")
    (wshape, wdt), (sshape, sdt) = _windex(ctx, wn), _windex(ctx, sn)
    nb = [-(-hidden // block[0]), -(-inter // block[1])]
    if wshape != [hidden, inter] or wdt != PORT_TORCH.get(w_fmt):
        bad.append(f"weight {wn} {wshape} {wdt} is not [hidden, shared_inter] {w_fmt}")
    if sshape != nb or sdt != "float32":
        bad.append(f"block scale {sn} {sshape} {sdt} is not fp32 {nb}")
    if not bad:
        _validated(sid, "shared_down", out_fmt=out_fmt, act_scale_op=op["act_scale_op"], act_q_op=op["act_q_op"])
    if inter % group or out_fmt != _fmt(st, "shared_out", "outputs"):
        bad.append(f"act_group {group} / shared_inter {inter}; out {out_fmt} vs port {_fmt(st, 'shared_out', 'outputs')}")
    if bad:
        raise Gap(f"stage {sid}: {bad}")
    src = f"{t.get('backend')} template op_params"
    lines = [f"def {sid}(shared_act, W):",
             f'    """{st.get("native_op") or sid}.',
             "",
             f"    fp8 block linear ({src}): {w_fmt} weight with its {block} block scale, activation quant {act_fmt} "
             f"per 1x{group} (scale {op['act_scale_op']}, quotient {op['act_q_op']}, amax floor {op['act_eps']}), fp32 "
             f"accumulation, stored {out_fmt}; no all-reduce (the partial enters experts_ar as its addend).",
             '    """',
             f"    y = L.fp8_block_linear(shared_act, W({wn!r}), W({sn!r}), {tuple(block)!r}, fmt={act_fmt!r}, "
             f"act_group={group}, scale_op={op['act_scale_op']!r}, q_op={op['act_q_op']!r}, eps={float(op['act_eps'])!r})",
             f"    return (L.round_to(y, {out_fmt!r}),)"]
    defs = "\n".join(lines) + "\n"
    b = L.compose(L.dot(inter, "fp32", what=f"down GEMM K={inter} (the first act quant reads the stage input: no term)"),
                  _crossing(L, "down GEMM output", out_fmt))
    return StageCode(defs, f"{sid}(X[r]['shared_act'], _W(S, r))", {"shared_out": b.as_tol(2)},
                     report={"table": src, "native": "stub"})


# ---------------------------------------------------------------------------
# routed experts + shared addend + all-reduce
# ---------------------------------------------------------------------------

@family((RECIPE, "experts_ar"))
def experts_ar_stage(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    ins, outs = _ports(st, "inputs"), _ports(st, "outputs")
    addend = [x["name"] for x in st.get("inputs") or [] if x.get("role") == "addend"]
    if ins[:3] != ["ln2_out", "topk_ids", "topk_weights"] or len(ins) != 3 + len(addend) or len(addend) > 1 \
            or outs != ["mlp_out"]:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not (ln2_out, topk_ids, topk_weights[, addend]) -> mlp_out")
    tp = int(st.get("tp") or 1) if str(st.get("tp") or 1).isdigit() else 0
    if tp < 2 or tp != ctx.F.get("tp"):
        raise Gap(f"stage {sid}: tp {st.get('tp')!r} (fact tp {ctx.F.get('tp')!r}): only the TP all-reduce path is drafted")
    ar = (st.get("allreduce") or {}).get("round")
    if ar not in ("rne", "trunc") or ar != ctx.F.get("ar_round"):
        raise Gap(f"stage {sid}: all-reduce round {ar!r} vs fact ar_round {ctx.F.get('ar_round')!r}")
    p = ctx.ref_params(sid, "experts")
    keys = ("w_storage", "experts_per_rank", "gate_up", "act", "act_clamp", "act_inner_round", "gu_fmt", "act_fmt",
            "gamma", "down_fmt", "sum_acc", "sum_fmt", "combine_fmt")
    v = dict(zip(keys, ctx.need(p, *keys, what=f"stage {sid}:")))
    storage = _by_gfx(ctx, p, "w_storage")
    fmts = ("bf16", "fp16", "fp32")
    if storage != "mxfp4_strided" or v["experts_per_rank"] != "all" or v["gate_up"] not in ("concat", "interleaved") \
            or v["act"] != "silu" or v["gamma"] != "before_store" or v["sum_acc"] != "fp32" \
            or v["act_inner_round"] not in ("", "bf16") \
            or any(v[k] not in fmts for k in ("gu_fmt", "act_fmt", "down_fmt", "sum_fmt", "combine_fmt")):
        raise Gap(f"{p['_table']}: ref parameters out of range (storage {storage!r}, {v})")
    _validated(sid, "experts_ar", addends=len(addend), ar_round=ar,
               **{x: v[x] for x in ("gate_up", "act_clamp", "act_inner_round", "gu_fmt", "act_fmt", "down_fmt",
                                    "sum_fmt", "combine_fmt")})
    if ctx.F.get("expert_parallel") is not False:
        raise Gap(f"fact expert_parallel {ctx.F.get('expert_parallel')!r}: only all experts on every rank is drafted")
    limit = _act_limit(ctx, v["act_clamp"], p["_table"])
    hidden, inter = ctx.fact("hidden", kind=int), ctx.fact("moe_inter_per_rank", kind=int)
    n_exp, k = ctx.fact("n_experts", kind=int), ctx.fact("topk", kind=int)
    names = {key: _weight(ctx, sid, key) for key in ("w13", "w13_scale", "w2", "w2_scale")}
    want = {"w13": [n_exp, hidden // 2, 2 * inter], "w13_scale": [n_exp, hidden // 32, 2 * inter],
            "w2": [n_exp, inter // 2, hidden], "w2_scale": [n_exp, inter // 32, hidden]}
    bad = []
    for key, n in names.items():
        shape, dt = _windex(ctx, n)
        if shape != want[key] or dt != "uint8":
            bad.append(f"{key} {n} {shape} {dt} is not uint8 {want[key]}")
    out_fmt = _fmt(st, "mlp_out", "outputs")
    if hidden % 32 or inter % 32 or out_fmt != "bf16" or (addend and _fmt(st, addend[0]) != v["combine_fmt"]):
        bad.append(f"hidden {hidden} / inter {inter} not multiples of 32, or formats: out {out_fmt}, addend "
                   f"{addend and _fmt(st, addend[0])} vs combine {v['combine_fmt']}")
    if bad:
        raise Gap(f"stage {sid}: {bad}")
    inner = v["act_inner_round"] or None
    helper = f"_{sid}_routed"
    cite_r = _cite(p, "w_storage", "experts_per_rank", "gate_up", "act", "act_clamp", "act_inner_round", "gu_fmt",
                   "act_fmt", "gamma", "down_fmt", "sum_acc", "sum_fmt")
    lines = [f"def {helper}(ln2_out, topk_ids, topk_weights, W):",
             f'    """Routed experts of one rank ({cite_r}): mxfp4 weights decoded from their storage, all {n_exp} '
             f'experts on the rank (its {inter}-wide intermediate shard). Per token and selected expert: '
             f'gu = x @ w13^T stored {v["gu_fmt"]}; {v["gate_up"]} gate | up, silu(min(g, {limit})) * clamp(u, '
             f'-{limit}, {limit}) rounded once to {v["act_fmt"]}; the w2 GEMM times the router weight stored '
             f'{v["down_fmt"]}; the {k} rows summed in fp32 and stored {v["sum_fmt"]}."""',
             f"    w13_q, w13_s = W({names['w13']!r}), W({names['w13_scale']!r})",
             f"    w2_q, w2_s = W({names['w2']!r}), W({names['w2_scale']!r})",
             f"    y = L.moe(ln2_out, lambda e: L.dequant_mxfp4(w13_q, w13_s, e), lambda e: L.dequant_mxfp4(w2_q, w2_s, e), "
             f"topk_weights.reshape(-1, {k}), topk_ids.reshape(-1, {k}), act='silu', act_limit={limit!r}, "
             f"gate_up={v['gate_up']!r}, gu_round={v['gu_fmt']!r}, act_round={v['act_fmt']!r}, "
             f"act_inner_round={inner!r}, out_round={v['down_fmt']!r})",
             f"    return L.round_to(y, {v['sum_fmt']!r})",
             "",
             "",
             f"def {sid}(X, Wr):",
             f'    """{st.get("native_op") or sid}.',
             "",
             f"    Every rank's routed experts ({helper})"
             + (f", plus its {addend[0]} added in {v['combine_fmt']} ({_cite(p, 'combine_fmt')})" if addend else "")
             + f", then the TP all-reduce over the {tp} ranks rounded {ar} to {out_fmt} (stage allreduce.round = fact "
               f"ar_round). X = {{rank: {{port: tensor}}}} (all ranks); Wr(rank) = that rank's weights.",
             '    """',
             "    parts = []",
             "    for q in sorted(X):",
             f"        y = {helper}(X[q]['ln2_out'], X[q]['topk_ids'], X[q]['topk_weights'], Wr(q))"]
    if addend:
        lines.append(f"        y = L.round_to(L.f64(X[q][{addend[0]!r}]) + y, {v['combine_fmt']!r})")
    lines += ["        parts.append(y)",
              f"    return (L.round_to(L.allreduce(parts), {out_fmt!r}, {ar!r}),)"]
    defs = "\n".join(lines) + "\n"
    ref = f"{sid}(X, lambda q: _W(S, q))"

    # ---- numerics (RMS terms up to the per-expert row, then its max over the hidden outputs, then the stores)
    b = L.requant_flip_bound(L.dot(hidden, "fp32", what=f"w13 GEMM K={hidden} (bf16 x mxfp4, fp32 acc)"),
                             v["gu_fmt"], what=f"w13 output stored {v['gu_fmt']}")
    b = b + _fp32_ops(L, 3, "clamped SwiGLU (exp, divide, product) in fp32")
    b = L.requant_flip_bound(b, v["act_fmt"], what=f"activation stored {v['act_fmt']}")
    b = b + L.dot(inter, "fp32", what=f"w2 GEMM K={inter} times the router weight (fp32)")
    b = L.max_over(b, hidden)
    b = L.compose(b, _crossing(L, "per-expert down row (x router weight)", v["down_fmt"]),
                  L.dot(k, "fp32", what=f"fp32 sum of the {k} expert rows"),
                  _crossing(L, "routed sum", v["sum_fmt"]),
                  *([_crossing(L, f"{addend[0]} + routed", v["combine_fmt"])] if addend else []),
                  L.allreduce_bound(tp, None, out_fmt, out_round=ar))
    b.why.append("the reference stores every rank's partial itself (allreduce_bound partial_fmt=None)")
    return StageCode(defs, ref, {"mlp_out": b.as_tol(2)}, report={"table": p["_table"], "native": "stub"})
