"""O2 family: the stream-mixing residual stages (recipes hc_stream_attn / hc_stream_ffn).

One stage = one fused post + pre call (op ``hc_post_pre`` of the stage's native backend table): the previous
sub-block's post mix of the residual streams, this sub-block's pre mix (mix projection, sigmoid pre / post,
Sinkhorn comb) and the folded RMSNorm of the collapsed row. The reference is ``L.hc_post`` + ``L.hc_pre``;
what the table's ``ref`` parameters fix:

  call_args / call_kwargs  the native call's positional / keyword parameter names (the stage's four inputs
                           first, then the weights by ref_weights key, then the scalars), so the captured
                           call's scalars (eps, post multiplier, Sinkhorn iterations, norm eps) are read by name
  outputs                  the call's outputs, in order (the stage's outputs)
  store_round              how the bf16 stores round ('rne' | 'trunc')
  mix_from                 'unrounded': the mixes read the fp32 post output; 'stored': the stored streams
  norm_var                 'exact': the folded norm's variance of the unrounded collapse; 'rounded': stored
  max_tokens               {gfx prefix: largest token count of the path these parameters describe}

The scalars are cross-checked with the config facts (hc_sinkhorn_iters, hc_eps, eps) and the stream count
with hc_mult; any disagreement or a missing parameter keeps the stage a stub.
"""

from __future__ import annotations

from contract_ref_emit import Gap, StageCode, family

SCALARS = ("rms_eps", "pre_eps", "sinkhorn_eps", "post_mult", "iters")


def _check_of(ctx, sid):
    ch = [c for c in ctx.checks if sid in (c.get("stages") or [])]
    if len(ch) != 1 or list(ch[0].get("stages") or []) != [sid]:
        raise Gap(f"stage {sid} is not the only stage of exactly one check")
    return ch[0]


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@family(("hc_stream_attn", "hc_attn"), ("hc_stream_ffn", "hc_ffn"))
def hc_stage(ctx, sid):
    import ref_stage_lib as L
    st = ctx.by_id[sid]
    p = ctx.ref_params(sid, "hc_post_pre")
    call_args, call_kw, outputs, store, mix_from, norm_var = ctx.need(
        p, "call_args", "call_kwargs", "outputs", "store_round", "mix_from", "norm_var", what=f"stage {sid}:")
    if store not in ("rne", "trunc") or mix_from not in ("unrounded", "stored") or norm_var not in ("exact", "rounded"):
        raise Gap(f"{p['_table']}: ref parameters out of range (store_round {store}, mix_from {mix_from}, "
                  f"norm_var {norm_var})")
    gfx = str(ctx.F.get("gfx") or "")
    mt = p.get("max_tokens") or {}
    lim = next((v for k, v in sorted(mt.items(), key=lambda kv: -len(kv[0])) if gfx.startswith(k)), None)
    widths = [int(w) for w in ctx.F.get("widths") or []]
    if lim is None or not widths or max(widths) > int(lim):
        raise Gap(f"{p['_table']}: the ref parameters describe calls of <= {lim} tokens on {gfx or '?'}; "
                  f"widths {widths}")
    ins, outs = [x["name"] for x in st.get("inputs") or []], [o["name"] for o in st.get("outputs") or []]
    if len(ins) != 4 or len(outs) != len(outputs) or len(outputs) != 4:
        raise Gap(f"stage {sid}: ports {ins} -> {outs} are not the call's 4 inputs -> {outputs}")
    if list(call_args[:4]) != ["x", "residual", "post_mix", "res_mix"]:
        raise Gap(f"{p['_table']}: call_args {call_args[:4]} do not lead with (x, residual, post_mix, res_mix), "
                  f"the operands of L.hc_post")
    ch = _check_of(ctx, sid)
    bname = ctx.F["_captured_boundary"](ch.get("boundary") or ch["name"])
    k = int(ch.get("call") or 0)
    c = ctx.call(bname, k)
    named = dict(zip(call_args, c.get("args") or []))
    kw = c.get("kwargs") or {}
    sc = {n: named.get(n) for n in SCALARS}
    if not all(_num(v) for v in sc.values()):
        raise Gap(f"boundary {bname!r} call {k}: scalar args {sc} not all recorded")
    kw_of = {v: key for key, v in call_kw.items()}            # ref key -> keyword name
    norm_w_desc = kw.get(kw_of.get("norm_weight", "norm_weight"))
    norm_eps = kw.get(kw_of.get("norm_eps", "norm_eps"))
    folded = isinstance(norm_w_desc, dict) and "shape" in norm_w_desc
    if folded and not _num(norm_eps):
        raise Gap(f"boundary {bname!r} call {k}: norm_weight given without a recorded norm_eps")
    # the facts agree with the call
    hc_mult = ctx.fact("hc_mult", kind=int)
    iters, hc_eps, eps = ctx.fact("hc_sinkhorn_iters", kind=int), ctx.fact("hc_eps", kind=float), ctx.fact("eps")
    bad = [f"{n}={sc[n]} vs {f}={v}" for n, f, v in (("iters", "hc_sinkhorn_iters", iters), ("pre_eps", "hc_eps", hc_eps),
                                                     ("sinkhorn_eps", "hc_eps", hc_eps), ("rms_eps", "eps", eps))
           if float(sc[n]) != float(v)]
    if folded and float(norm_eps) != float(eps):
        bad.append(f"norm_eps={norm_eps} vs eps={eps}")
    res = named.get("residual") or {}
    if not (isinstance(res, dict) and len(res.get("shape") or []) >= 2 and res["shape"][-2] == hc_mult):
        bad.append(f"residual {res} has not hc_mult={hc_mult} streams")
    if bad:
        raise Gap(f"boundary {bname!r} call {k} disagrees with the facts: {bad}")
    w = {key: ctx.weight(sid, key) for key in ("fn", "scale", "base")}
    w["norm_weight"] = ctx.weight(sid, "norm_weight") if folded else None
    res_fmt, coll_fmt = st["outputs"][0]["dtype"], st["outputs"][3]["dtype"]
    if res_fmt != "bf16" and store == "trunc":
        raise Gap(f"stage {sid}: truncating store of a {res_fmt} stream")

    # ---- code
    a = ", ".join(ins)
    rm = f", round_mode={store!r}" if store != "rne" else ""
    lines = [f"def {sid}({a}, W):",
             f'    """{st.get("native_op") or sid}.',
             "",
             f"    One {bname} call ({p['_table']}): outputs {outs} = the call's {outputs}.",
             f"    Rounding ({p['_table']} ref parameters): bf16 stores {store} ({', '.join(p['_facts'].get('store_round') or [])}); "
             f"mixes from the {mix_from} post output ({', '.join(p['_facts'].get('mix_from') or [])}); folded norm variance "
             f"{norm_var} ({', '.join(p['_facts'].get('norm_var') or [])}).",
             f"    Scalars = the captured call's args {dict(sc)}"
             + (f", norm_eps {norm_eps}" if folded else "") + f" (config: hc_sinkhorn_iters {iters}, hc_eps {hc_eps}, "
             f"eps {eps}).",
             '    """',
             f"    new = L.hc_post({a}, out_fmt={res_fmt!r}{rm})"]
    mix = ""
    if mix_from == "unrounded":
        lines.append(f"    mix = L.hc_post({a}, out_fmt=None)  # the unrounded fp32 streams the mixes read")
        mix = ", mix_stream=mix"
    norm = (f", norm_weight=W({w['norm_weight']!r}), norm_eps={float(norm_eps)!r}, norm_var={norm_var!r}"
            if folded else "")
    lines.append(f"    post, comb, row = L.hc_pre(new, W({w['fn']!r}), W({w['scale']!r}), W({w['base']!r}), "
                 f"rms_eps={float(sc['rms_eps'])!r}, pre_eps={float(sc['pre_eps'])!r}, "
                 f"sinkhorn_eps={float(sc['sinkhorn_eps'])!r}, post_mult={float(sc['post_mult'])!r}, "
                 f"iters={int(sc['iters'])}{norm}, collapse_fmt={coll_fmt!r}, out_fmt={coll_fmt!r}{rm}{mix})")
    lines.append("    return new, post, comb, row")
    defs = "\n".join(lines) + "\n"
    ref = f"{sid}({', '.join(f'X[r][{n!r}]' for n in ins)}, _W(S, r))"

    # ---- native: replay of the captured call with the layer's own tensors
    nat_args = []
    for j, d in enumerate(c.get("args") or []):
        if j < 4:
            nat_args.append(ins[j])
        elif isinstance(d, dict) and "shape" in d:
            key = call_args[j] if j < len(call_args) else None
            if key not in w or not w[key]:
                raise Gap(f"boundary {bname!r} arg {j}: a tensor without a ref_weights key")
            nat_args.append(f"_attr(layer, {w[key]!r})")
        else:
            nat_args.append(repr(d))
    for name, d in kw.items():
        if isinstance(d, dict) and "shape" in d:
            key = call_kw.get(name)
            if not key or not w.get(key):
                raise Gap(f"boundary {bname!r} kwarg {name}: a tensor without a ref_weights key")
            nat_args.append(f"{name}=_attr(layer, {w[key]!r})")
        else:
            nat_args.append(f"{name}={d!r}")
    native = "\n".join([
        f"def _native_{sid}(layer, {a}):",
        f'    """Replay of the captured {bname} call {k} on the stage inputs, the layer\'s own tensors and the '
        f'captured scalars."""',
        f"    return _attr(layer, {bname!r})({', '.join(nat_args)})", ""])

    # ---- numerics (derived; u = unit roundoff)
    u16, u32 = L.unit_roundoff("bf16"), L.unit_roundoff("fp32")
    h = int(ctx.F.get("hidden") or 0)
    if h <= 0:
        raise Gap("fact hidden not recorded")
    store_word = "truncated" if store == "trunc" else "rounded to nearest"

    def crossing(what):
        return L.Bound(2 * u16, [f"{what} stored bf16 ({store_word}) on both sides: an element whose value moved "
                                 f"across a store boundary moves one ulp <= 2u|x| = {2 * u16:.3g} (max metric: one "
                                 f"element suffices)"])
    mixes = L.compose(L.dot(hc_mult * h, "fp32", what=f"mix GEMM over the {hc_mult}x{h} fp32 streams"),
                      L.dot(hc_mult * h, "fp32", what="sum of squares of the mix RMS"),
                      L.Bound(2 * u32, ["rsqrt and the scale multiply in fp32: 2 u32"]))
    resid = L.compose(L.dot(hc_mult + 1, "fp32", what=f"new stream = comb^T streams + post * x ({hc_mult + 1} "
                                                       f"products, fp32)"), crossing("new streams"))
    post_b = L.compose(mixes, L.Bound(3 * u32, ["sigmoid (exp, reciprocal) and the post multiplier: 3 u32"]),
                       L.rounding("fp32", "post mix store"))
    comb_b = L.compose(mixes, L.Bound((2 * int(sc["iters"]) + 2) * u32,
                                      [f"Sinkhorn softmax + {int(sc['iters'])} (row, column) normalisations: "
                                       f"{2 * int(sc['iters']) + 2} fp32 divisions"]),
                       L.rounding("fp32", "comb store"))
    row_b = L.compose(L.dot(hc_mult, "fp32", what=f"collapse sum_h pre_h * stream_h ({hc_mult} terms)"),
                      crossing("collapse"))
    if folded:
        row_b = L.compose(row_b, L.dot(h, "fp32", what="norm sum of squares"),
                          L.Bound(2 * u32, ["rsqrt + weight multiply in fp32: 2 u32"]), crossing("normed row"))
    numerics = {outs[0]: resid.as_tol(2), outs[1]: post_b.as_tol(2), outs[2]: comb_b.as_tol(2),
                outs[3]: row_b.as_tol(2)}
    return StageCode(defs, ref, numerics, native=native,
                     report={"native": f"replay of {bname} call {k}", "table": p["_table"]})
