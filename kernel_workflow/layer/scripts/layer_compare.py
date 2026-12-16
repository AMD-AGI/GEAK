"""How a decoder-layer output is judged against the native one (meta ``compare.form = decoder_residual``).

A vLLM decoder layer is called as ``(positions, hidden, residual)`` and returns ``(branch, residual_out)``;
the next layer adds them. ``residual_out = hidden + residual + attn`` and ``branch`` is the MLP / MoE
output. Comparing each tensor against its own size (harness_lib.correct) dilutes the attention branch
in the residual stream (MiMo SWA: attention is ~1.5% of it) and blows the MoE branch up where it is
below the stream's own rounding (MiMo full_attn_moe: one bf16 ulp of the stream is 0.3-0.7 of the
MoE output's RMS). Here, per element, with ``ulp`` the spacing of the output format there:

    residual_out:  |d| <= tol * (|da_ref| + RMS(da_ref)) + ulp(residual_ref),  da = residual_out - stream_in
    branch:        |d| <= tol * (|b_ref| + RMS(b_ref))  + ulp(b_ref + residual_ref)

``d`` itself is exact (both sides got the same inputs); the ``ulp`` term is the rounding the output
format forces: two outputs rounded from nearly equal values differ by up to one ulp (half of it, the
unit roundoff, was not enough: MiMo SWA's attention adds ~5e-4 RMS to a stream whose ulp is ~1.9e-4, and
one-ulp rounding flips read as 0.3-0.56), and below it a difference does not reach the next layer. A token whose native router
had its k-th and (k+1)-th choice within ``router.tie_rel`` of each other may be routed either way:
which one the native run took was decided by its rounding. Its branch passes against whichever is
closer of the native output and ``alt_branch``, the native layer re-run with that token's k-th and
(k+1)-th choice exchanged; without an ``alt_branch`` row (graph replay, a Contract reference, a backend
the exchange did not reach) the token is not compared on the branch.

The compared call returns ``(branch, residual_out, stream_in, router_gap, alt_branch)``; ``stream_in``
(float32 hidden + residual before the call), ``router_gap`` (float32 per token, NaN without a router)
and ``alt_branch`` (NaN rows where there is none) come from the native side: the reference's when it
has them, else (native vs its capture) the output's.

Form ``carried`` (a layer whose outputs are the streams it is called with, e.g. hyper-connection layers
``(x, ..., post_mix, res_mix, residual) -> (x, residual, post_mix, res_mix)``; freeze_layer.carried_spec
decides from the capture). Per output ``k`` (``spec.outputs[k]``):

    rule increment:  |d| <= tol * (|inc_ref| + RMS(inc_ref)) + ulp(ref),  inc_ref = ref - base
    rule own:        |d| <= tol * (|ref| + RMS(ref)) + ulp(ref)            per row

``base`` (float32, from the native side) is what the stream held before the layer added its part: the
paired input, or the native layer's own fold of its inputs into the stream (a boundary output, e.g. the
materialised hyper-connection stream). An output whose captured increment is not small against it is
judged on its own size. The ``branch`` output (the router input boundary's) gets the near-tie handling of
``decoder_err`` on its rows. The compared call returns ``outputs + bases (one per increment output, in
order) + (router_gap, alt_branch)``.
"""
from __future__ import annotations

import math

U_BF16 = 2.0 ** -8


def _f64(t, device):
    import torch
    return t.detach().to(device=device, dtype=torch.float64)


def ulp(x, unit=U_BF16):
    """Spacing of the format around each element (``unit`` = 2^-p, p the significand bits: bf16 2^-8):
    x = m * 2^e with m in [0.5, 1) -> 2^(e - p). Two outputs rounded to the format from nearly equal
    values differ by up to one of these."""
    import torch
    _, e = torch.frexp(x)
    return torch.where(x == 0, torch.zeros_like(x), torch.ldexp(torch.full_like(x, unit), e))


def _row_err(out, ref, inc_rms, floor_ref, unit):
    """Per row, the smallest tol with |out - ref| <= tol * (|ref| + inc_rms) + ulp(floor_ref)
    (rows = leading dims flattened); the denominator floor as in ``increment_err``."""
    f = ulp(floor_ref, unit)
    d = ((out - ref).abs() - f).clamp_min(0)
    scale = ref.abs() + max(inc_rms, float(f.pow(2).mean().sqrt()), 1e-30)
    return (d / scale).reshape(-1, d.shape[-1]).amax(-1)


def increment_err(out, ref, inc, floor_ref, unit):
    """Smallest tol with |out - ref| <= tol * (|inc| + RMS(inc)) + ulp(floor_ref) everywhere."""
    f = ulp(floor_ref, unit)
    d = (out - ref).abs() - f
    if not bool((d > 0).any()):
        return 0.0
    rms = inc.pow(2).mean().sqrt()
    scale = inc.abs() + max(float(rms), float(f.pow(2).mean().sqrt()), 1e-30)
    return float((d.clamp_min(0) / scale).max())


def router_scores(x, scoring):
    """Per-expert router scores of float logits ``x`` by the config's ``scoring_func``: softmax,
    sigmoid, or sqrtsoftplus = sqrt(softplus(x)) (DeepSeek-V4; vLLM fused_topk_bias_router). Any
    other name is an error, not a silent sigmoid."""
    import torch
    if scoring == "softmax":
        return x.softmax(-1)
    if scoring == "sigmoid":
        return x.sigmoid()
    if scoring == "sqrtsoftplus":
        return torch.nn.functional.softplus(x).sqrt()
    raise ValueError(f"router scoring {scoring!r}: 'softmax', 'sigmoid' or 'sqrtsoftplus'")


def choice_scores(logits, *, scoring="softmax", bias=None, n_group=0, topk_group=0):
    """float64 per-expert scores the router picks its top-k by (groups outside the kept ones -inf)."""
    import torch
    x = logits.double()
    scores = router_scores(x, scoring)
    choose = scores + bias.double().to(x.device) if bias is not None else scores
    if n_group and topk_group and topk_group < n_group:
        t, e = choose.shape
        grp = choose.view(t, n_group, e // n_group)
        keep = grp.topk(2, dim=-1).values.sum(-1).topk(topk_group, dim=-1).indices
        mask = torch.zeros(t, n_group, dtype=torch.bool, device=x.device)
        mask.scatter_(1, keep, True)
        choose = choose.masked_fill(~mask.repeat_interleave(e // n_group, 1), float("-inf"))
    return choose


def router_boundary(logits, *, topk, **kw):
    """Per token: (score, expert) of the k-th and of the (k+1)-th choice."""
    v, i = choice_scores(logits, **kw).topk(topk + 1, dim=-1)
    return v[:, topk - 1], i[:, topk - 1], v[:, topk], i[:, topk]


def router_gaps(logits, *, topk, **kw):
    """Per token, (s_k - s_{k+1}) / |s_k| of the scores the router picks experts by."""
    s_k, _, s_k1, _ = router_boundary(logits, topk=topk, **kw)
    return (s_k - s_k1) / s_k.abs().clamp_min(1e-30)


def exchange_bias(bias, s_k, i_k, s_k1, i_k1):
    """``bias`` (a copy) under which a token with these k-th / (k+1)-th choices picks the (k+1)-th instead
    of the k-th, the rest of its choices unchanged: each of the two moves by half the gap and a little
    more. The bias only picks the experts (the weights come from the un-biased scores), so the token's
    output is the native one for the other expert set."""
    step = (float(s_k) - float(s_k1)) / 2 + 1e-3 * max(abs(float(s_k)), 1e-6)
    b = bias.detach().clone()
    b[int(i_k)] -= step
    b[int(i_k1)] += step
    return b


def exchange_logits(logits, rows, i_k, i_k1):
    """``logits`` (a copy) with each row's k-th and (k+1)-th choice exchanged, for a router without a
    bias (scores monotone in the logits): the (k+1)-th gets the k-th's logit plus a hair, and back."""
    x = logits.clone()
    for r in rows:
        a, b = int(i_k[r]), int(i_k1[r])
        la, lb = x[r, a].clone(), x[r, b].clone()
        hair = 1e-3 * max(abs(float(la)), 1e-3)
        x[r, b], x[r, a] = la + hair, lb - hair
    return x


def decoder_err(out, ref, aux, *, unit=U_BF16, tie_rel=0.0):
    """``out`` / ``ref``: (branch, residual_out) tensors; ``aux``: (stream_in, router_gap[, alt_branch]) of
    the native side. Returns (err, n_tokens not compared on the branch)."""
    b, r = out
    br, rr = ref
    dev = r.device
    b, r, br, rr = (_f64(t, dev) for t in (b, r, br, rr))
    if not (bool(b.isfinite().all()) and bool(r.isfinite().all())) or b.shape != br.shape or r.shape != rr.shape:
        return math.inf, 0
    s, gap = _f64(aux[0], dev), _f64(aux[1], dev).reshape(-1)
    e_r = increment_err(r, rr, rr - s, rr, unit)
    rows = br.reshape(-1, br.shape[-1]).shape[0]
    tie = (gap < tie_rel) if tie_rel > 0 and gap.numel() == rows else gap.new_zeros(rows, dtype=bool)
    b, br, rr = (t.reshape(rows, -1) for t in (b, br, rr))
    rms = float(br.pow(2).mean().sqrt())
    per = _row_err(b, br, rms, br + rr, unit)
    alt = _f64(aux[2], dev).reshape(rows, -1) if len(aux) > 2 and aux[2] is not None else None
    has_alt = alt.isfinite().all(-1) & tie if alt is not None and alt.shape == br.shape else tie.new_zeros(rows)
    if bool(has_alt.any()):
        a = alt[has_alt]
        per[has_alt] = per[has_alt].minimum(_row_err(b[has_alt], a, rms, a + rr[has_alt], unit))
    skip = tie & ~has_alt
    keep = ~skip
    e_b = float(per[keep].max()) if bool(keep.any()) else 0.0
    return max(e_r, e_b), int(skip.sum())


def carried_err(out, ref, aux, spec, *, tie_rel=0.0):
    """Form ``carried``: ``out`` / ``ref``: the layer's outputs; ``aux``: (base per increment output, router_gap,
    alt_branch) of the native side. Returns (err, n_tokens not compared on the branch)."""
    import torch
    outs = spec["outputs"]
    if len(out) != len(outs) or len(ref) != len(outs):
        return math.inf, 0
    inc = [k for k, o in enumerate(outs) if o.get("rule") == "increment"]
    if len(aux) < len(inc) + 2:
        return math.inf, 0
    bases = dict(zip(inc, aux[:len(inc)]))
    gap, alt = aux[len(inc)], aux[len(inc) + 1]
    branch = spec.get("branch")
    err, skipped = 0.0, 0
    for k, o in enumerate(outs):
        dev = ref[k].device
        a, r = _f64(out[k], dev), _f64(ref[k], dev)
        if a.shape != r.shape or not bool(a.isfinite().all()):
            return math.inf, 0
        unit = float(o.get("unit", U_BF16))
        if k in bases:
            b = _f64(bases[k], dev)
            if b.shape != r.shape:
                return math.inf, 0
            err = max(err, increment_err(a, r, r - b, r, unit))
            continue
        if a.dim() == 0:
            a, r = a.reshape(1), r.reshape(1)
        rows = r.reshape(-1, r.shape[-1]).shape[0]
        a2, r2 = a.reshape(rows, -1), r.reshape(rows, -1)
        rms = float(r2.pow(2).mean().sqrt())
        per = _row_err(a2, r2, rms, r2, unit)
        if k == branch and tie_rel > 0:
            g = _f64(gap, dev).reshape(-1) if gap is not None else None
            tie = (g < tie_rel) if g is not None and g.numel() == rows else torch.zeros(rows, dtype=torch.bool,
                                                                                         device=dev)
            al = _f64(alt, dev).reshape(rows, -1) if alt is not None and alt.numel() == r2.numel() else None
            has_alt = al.isfinite().all(-1) & tie if al is not None else torch.zeros_like(tie)
            if bool(has_alt.any()):
                x = al[has_alt]
                per[has_alt] = per[has_alt].minimum(_row_err(a2[has_alt], x, rms, x, unit))
            keep = ~(tie & ~has_alt)
            skipped += int((~keep).sum())
            per = per[keep]
        err = max(err, float(per.max()) if per.numel() else 0.0)
    return err, skipped


def _make_correct_carried(h, spec):
    orig = h.correct
    n = len(spec["outputs"])
    n_aux = sum(1 for o in spec["outputs"] if o.get("rule") == "increment") + 2
    tie_rel = float((spec.get("router") or {}).get("tie_rel") or 0.0)

    def correct(out, ref, tol):
        po, pr = h.flatten_outputs(out), h.flatten_outputs(ref)
        aux = pr[n:] if len(pr) == n + n_aux else po[n:] if len(po) == n + n_aux else None
        if aux is None or len(po) < n or len(pr) < n:
            return orig(out, ref, tol)
        err, _ = carried_err(po[:n], pr[:n], aux, spec, tie_rel=tie_rel)
        return (math.isfinite(err) and err <= tol), err

    return correct


def make_correct(h, spec):
    """``harness_lib.correct`` for ``meta.compare`` (form decoder_residual or carried); other shapes go to the
    original."""
    if spec.get("form") == "carried":
        return _make_correct_carried(h, spec)
    orig = h.correct
    unit = float(spec.get("unit", U_BF16))
    tie_rel = float((spec.get("router") or {}).get("tie_rel") or 0.0)

    def correct(out, ref, tol):
        po, pr = h.flatten_outputs(out), h.flatten_outputs(ref)
        aux = pr[2:5] if len(pr) >= 4 else po[2:5] if len(po) >= 4 else None
        if aux is None or len(po) < 2 or len(pr) < 2:
            return orig(out, ref, tol)
        err, _ = decoder_err(po[:2], pr[:2], aux, unit=unit, tie_rel=tie_rel)
        return (math.isfinite(err) and err <= tol), err

    return correct
