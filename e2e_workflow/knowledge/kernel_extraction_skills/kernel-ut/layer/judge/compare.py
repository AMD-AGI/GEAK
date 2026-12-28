"""Layer compare forms of the UT judge (vendored into ``<task>/mk_ut/compare.py``).

Moved from OLD (feat/geak_monokernel_pr 044c6464), bodies unchanged except where a tag says ``cut:``:

* ``layer_compare.py``  -- ``meta.compare.form`` ``decoder_residual`` / ``carried`` (``make_correct``; see the OLD
  module docstring, reproduced in short: residual increment + branch row error in units of the output format, a
  router near tie judged against the alternative branch or skipped without one).
* ``topk_out.py``       -- the returned top-k of a DSA layer (``meta.compare.topk_out``): per row multiset equality
  in sequence-position space, ``err = max(branch/residual err, 1 + bad/rows)`` (``wrap_topk``).
* ``decoder_judge_fix.py`` -- the T25b per-output tol split (``meta.compare.out_scale``), opt-in by
  ``meta.judge_options.judge_fix == "t25b/1"`` (``install_judge_fix_t25b``).
* ``freeze_layer.hidden_partial`` -- whether the hidden input is a per-rank partial (``hidden_partial_base``).

New (stricter than OLD):

* S-6   integer / bool outputs are compared exactly (``correct_one``; ``install_s6`` puts it over
        ``harness_lib._correct_one``, which ``harness_lib.correct`` calls per leaf); a non-finite native output in
        ``decoder_err`` is never a reference (``(inf, 0)``).
* U-D10 ``make_correct`` without the silent ``h.correct`` fallback: when neither side of a compared pair carries the
        native aux (stream_in, router_gap[, alt_branch] / the carried bases) the comparison raises
        ``harness_lib.HarnessIncompleteError`` (UT_HARNESS_INCOMPLETE, exit 3) instead of judging the bare outputs
        by the element rule.

torch is imported inside the functions only (the judge process imports this module without torch).
"""
from __future__ import annotations

import json
import math
import os
import sys
import types

C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "CONSTANTS.json")))


# new: U-D10
def _no_aux(form, n_with_aux, po, pr):
    """The UT_HARNESS_INCOMPLETE text of a compared pair without the native aux."""
    return (f"meta.compare.form {form}: neither side of the compared pair carries the native aux "
            f"(candidate {len(po)} leaves, reference {len(pr)}; at least {n_with_aux} expected): the hook's "
            "compare_call / replay read_out must return the native side's stream_in, router_gap and alt_branch "
            "(decoder_residual) or bases + router_gap + alt_branch (carried); the judge does not fall back to the "
            "plain element compare")




# -- element forms: layer_compare.py (decoder_residual / carried) ---------------------------------------------------



# from: kernel_workflow/layer/scripts/layer_compare.py:U_BF16:46 @044c6464 cut: value bound from CONSTANTS.json UNIT.bfloat16 (= 2.0 ** -8)
U_BF16 = C["UNIT"]["bfloat16"]


# from: kernel_workflow/layer/scripts/layer_compare.py:_f64:49 @044c6464
def _f64(t, device):
    import torch
    return t.detach().to(device=device, dtype=torch.float64)


# from: kernel_workflow/layer/scripts/layer_compare.py:ulp:54 @044c6464
def ulp(x, unit=U_BF16):
    """Spacing of the format around each element (``unit`` = 2^-p, p the significand bits: bf16 2^-8):
    x = m * 2^e with m in [0.5, 1) -> 2^(e - p). Two outputs rounded to the format from nearly equal
    values differ by up to one of these."""
    import torch
    _, e = torch.frexp(x)
    return torch.where(x == 0, torch.zeros_like(x), torch.ldexp(torch.full_like(x, unit), e))


# from: kernel_workflow/layer/scripts/layer_compare.py:_row_err:63 @044c6464
def _row_err(out, ref, inc_rms, floor_ref, unit):
    """Per row, the smallest tol with |out - ref| <= tol * (|ref| + inc_rms) + ulp(floor_ref)
    (rows = leading dims flattened); the denominator floor as in ``increment_err``."""
    f = ulp(floor_ref, unit)
    d = ((out - ref).abs() - f).clamp_min(0)
    scale = ref.abs() + max(inc_rms, float(f.pow(2).mean().sqrt()), 1e-30)
    return (d / scale).reshape(-1, d.shape[-1]).amax(-1)


# from: kernel_workflow/layer/scripts/layer_compare.py:increment_err:72 @044c6464
def increment_err(out, ref, inc, floor_ref, unit):
    """Smallest tol with |out - ref| <= tol * (|inc| + RMS(inc)) + ulp(floor_ref) everywhere."""
    f = ulp(floor_ref, unit)
    d = (out - ref).abs() - f
    if not bool((d > 0).any()):
        return 0.0
    rms = inc.pow(2).mean().sqrt()
    scale = inc.abs() + max(float(rms), float(f.pow(2).mean().sqrt()), 1e-30)
    return float((d.clamp_min(0) / scale).max())


# from: kernel_workflow/layer/scripts/layer_compare.py:router_scores:83 @044c6464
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


# from: kernel_workflow/layer/scripts/layer_compare.py:choice_scores:97 @044c6464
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


# from: kernel_workflow/layer/scripts/layer_compare.py:router_boundary:113 @044c6464
def router_boundary(logits, *, topk, **kw):
    """Per token: (score, expert) of the k-th and of the (k+1)-th choice."""
    v, i = choice_scores(logits, **kw).topk(topk + 1, dim=-1)
    return v[:, topk - 1], i[:, topk - 1], v[:, topk], i[:, topk]


# from: kernel_workflow/layer/scripts/layer_compare.py:router_gaps:119 @044c6464
def router_gaps(logits, *, topk, **kw):
    """Per token, (s_k - s_{k+1}) / |s_k| of the scores the router picks experts by."""
    s_k, _, s_k1, _ = router_boundary(logits, topk=topk, **kw)
    return (s_k - s_k1) / s_k.abs().clamp_min(1e-30)


# from: kernel_workflow/layer/scripts/layer_compare.py:exchange_bias:125 @044c6464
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


# from: kernel_workflow/layer/scripts/layer_compare.py:exchange_logits:137 @044c6464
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


# from: kernel_workflow/layer/scripts/layer_compare.py:decoder_err:149 @044c6464 cut: new S-6 line: a non-finite native (ref) branch / residual -> (inf, 0)
def decoder_err(out, ref, aux, *, unit=U_BF16, tie_rel=0.0):
    """``out`` / ``ref``: (branch, residual_out) tensors; ``aux``: (stream_in, router_gap[, alt_branch]) of
    the native side. Returns (err, n_tokens not compared on the branch)."""
    b, r = out
    br, rr = ref
    dev = r.device
    b, r, br, rr = (_f64(t, dev) for t in (b, r, br, rr))
    if not (bool(b.isfinite().all()) and bool(r.isfinite().all())) or b.shape != br.shape or r.shape != rr.shape:
        return math.inf, 0
    if not (bool(br.isfinite().all()) and bool(rr.isfinite().all())):   # new: S-6 (a non-finite native output is
        return math.inf, 0                                             # never a reference)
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


# from: kernel_workflow/layer/scripts/layer_compare.py:carried_err:176 @044c6464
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


# from: kernel_workflow/layer/scripts/layer_compare.py:_make_correct_carried:224 @044c6464 cut: U-D10: neither side carries the native aux -> HarnessIncompleteError (was the silent orig = h.correct fallback)
def _make_correct_carried(h, spec):
    orig = h.correct
    n = len(spec["outputs"])
    n_aux = sum(1 for o in spec["outputs"] if o.get("rule") == "increment") + 2
    tie_rel = float((spec.get("router") or {}).get("tie_rel") or 0.0)

    def correct(out, ref, tol):
        po, pr = h.flatten_outputs(out), h.flatten_outputs(ref)
        aux = pr[n:] if len(pr) == n + n_aux else po[n:] if len(po) == n + n_aux else None
        if aux is None:     # new: U-D10 (OLD fell back to orig = h.correct)
            raise h.HarnessIncompleteError(_no_aux("carried", n + n_aux, po, pr))
        if len(po) < n or len(pr) < n:
            return orig(out, ref, tol)
        err, _ = carried_err(po[:n], pr[:n], aux, spec, tie_rel=tie_rel)
        return (math.isfinite(err) and err <= tol), err

    return correct


# from: kernel_workflow/layer/scripts/layer_compare.py:make_correct:241 @044c6464 cut: U-D10: neither side carries the native aux -> HarnessIncompleteError (was the silent orig = h.correct fallback)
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
        if aux is None:     # new: U-D10 (OLD fell back to orig = h.correct)
            raise h.HarnessIncompleteError(_no_aux("decoder_residual", 4, po, pr))
        if len(po) < 2 or len(pr) < 2:
            return orig(out, ref, tol)
        err, _ = decoder_err(po[:2], pr[:2], aux, unit=unit, tie_rel=tie_rel)
        return (math.isfinite(err) and err <= tol), err

    return correct



# -- the tol of the fresh-sequence steps (G-1: OLD method code cases_vllm.fresh_tol, now judge-owned) -------------



# from: kernel_workflow/layer/scripts/cases_vllm.py:FRESH_TOL_X:1371 @044c6464 cut: value bound from CONSTANTS.json
FRESH_TOL_X = C["FRESH_TOL_X"]


# from: kernel_workflow/layer/scripts/cases_vllm.py:fresh_tol:1374 @044c6464
def fresh_tol(meta):
    """The tol of the ``fresh_sequence`` steps: ``numerics.fresh_tol``, else
    ``min(derived, FRESH_TOL_X * layer_tol)``; None = the layer tol.

    A step a few tokens into a sequence reads a context of a few fp8 entries, so its output moves by
    whole fp8 codes where a long context averages them out: with the candidate's own K / V at the
    current position MiMo full_moe measured 0.01 - 0.046 at seq_len 1 - 66 against 0.013 on captured
    steps. A wrong write is ``kv_write_cases``'s to catch, in codes; this tol keeps the
    short-context read (masking, segments, block boundaries) from failing by noise alone."""
    n = (meta or {}).get("numerics") or {}
    if isinstance(n.get("fresh_tol"), (int, float)) and n["fresh_tol"] > 0:
        return float(n["fresh_tol"])
    # meta.tol is the tol every other case is judged at; numerics.layer_tol can be stale on a task
    # re-calibrated with --rerun-controls (contract_stage._margin_run writes meta.tol first).
    lt = (meta or {}).get("tol") or n.get("layer_tol")
    if not isinstance(lt, (int, float)) or lt <= 0:
        return None
    derived = (n.get("layer_tol_derivation") or {}).get("derived")
    t = FRESH_TOL_X * float(lt)
    return min(t, float(derived)) if isinstance(derived, (int, float)) and derived > 0 else t




# -- S-6: integer / bool outputs are exact ------------------------------------------------------------------------------

# new: S-6
def is_exact(t):
    """An integer or bool tensor (compared exactly, never by the float tol rule)."""
    return hasattr(t, "is_floating_point") and not t.is_floating_point() and not t.is_complex()


# new: S-6
def exact_one(out, ref):
    """``(ok, err)`` of a leaf pair one side of which is integer / bool: the same shape and the same values
    (integers compared as int64, an integer against a float leaf as float64 and finite); err 0.0 or inf."""
    import torch
    try:
        if tuple(out.shape) != tuple(ref.shape):
            return False, float("inf")
        if is_exact(out) and is_exact(ref):
            ok = bool((out.detach().to(torch.int64) == ref.detach().to(device=out.device, dtype=torch.int64)).all())
        else:
            a = out.detach().to(torch.float64)
            b = ref.detach().to(device=a.device, dtype=torch.float64)
            ok = bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()) and bool((a == b).all())
        return ok, (0.0 if ok else float("inf"))
    except Exception:
        return False, float("inf")


# new: S-6 (sibling loader)
def _sibling_harness():
    """The harness_lib next to this file (``<task>/mk_ut/harness_lib.py``), loaded by path once."""
    name = "mk_ut_harness_lib_for_compare"
    mod = sys.modules.get(name)
    if mod is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_lib.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


# new: S-6
def make_correct_one(float_rule):
    """``harness_lib._correct_one`` with the S-6 branch: a leaf pair with an integer / bool side -> ``exact_one``;
    every float pair -> ``float_rule`` (harness_lib's body, unchanged)."""
    if getattr(float_rule, "_mk_s6", False):
        return float_rule

    def correct_one(out, ref, tol):
        if is_exact(out) or is_exact(ref):
            return exact_one(out, ref)
        return float_rule(out, ref, tol)

    correct_one._mk_s6 = True
    correct_one._mk_float_rule = float_rule
    return correct_one


# new: S-6
def correct_one(out, ref, tol, float_rule=None):
    """One leaf: integer / bool exact (S-6), floats by ``float_rule`` (default: the sibling harness_lib's
    ``_correct_one``, ``atol = tol * RMS(ref)``, ``|o - r| <= atol + tol * |r|``)."""
    if is_exact(out) or is_exact(ref):
        return exact_one(out, ref)
    return (float_rule or _sibling_harness()._correct_one)(out, ref, tol)


# new: S-6
def install_s6(h):
    """Put the S-6 rule over ``h._correct_one`` (``h.correct`` looks it up per leaf). Idempotent; returns h."""
    h._correct_one = make_correct_one(h._correct_one)
    return h




# -- the returned top-k: topk_out.py judgment (meta.compare.topk_out) -------------------------------------------------



# from: kernel_workflow/layer/scripts/topk_out.py:PAD:57 @044c6464
PAD, FOREIGN, ORDER = -1, -2, -3


# from: kernel_workflow/layer/scripts/topk_out.py:MARK:59 @044c6464
MARK = "_mk_topk_out"                            # attribute of the installed judge (wrap_topk)


# from: kernel_workflow/layer/scripts/topk_out.py:declared:74 @044c6464
def declared(meta):
    """``meta.compare.topk_out`` (the declaration ``freeze_layer generate`` writes for a layer whose recorded steps
    return their own top-k), or None."""
    d = ((meta or {}).get("compare") or {}).get("topk_out")
    return d if isinstance(d, dict) and d else None


# from: kernel_workflow/layer/scripts/topk_out.py:is_index:118 @044c6464
def is_index(x):
    """An integer (not bool) tensor."""
    try:
        import torch
    except ImportError:
        return False
    return torch.is_tensor(x) and not x.is_floating_point() and not x.is_complex() and x.dtype != torch.bool


# from: kernel_workflow/layer/scripts/topk_out.py:canonical_rows:127 @044c6464
def canonical_rows(x):
    """int64 copy of an integer [rows, k] tensor in the canonical order: every entry < 0 becomes -1, each row sorted
    ascending over its non-negative entries with -1 last (``layer_capture.canonical_index_rows_``'s rule). Sync-free."""
    import torch
    t = x.detach().to(torch.int64)
    big = torch.iinfo(torch.int64).max
    s = torch.where(t < 0, torch.full_like(t, big), t).sort(dim=-1).values
    return torch.where(s == big, torch.full_like(s, -1), s)


# from: kernel_workflow/layer/scripts/topk_out.py:rows_set_like:137 @044c6464
def rows_set_like(x):
    """Per row (bool [rows]): entries >= -1, non-negative entries distinct. Sync-free."""
    import torch
    t = x.detach().to(torch.int64)
    c = canonical_rows(t)
    dup = ((c[:, 1:] == c[:, :-1]) & (c[:, 1:] >= 0)).any(-1) if c.shape[-1] > 1 else torch.zeros(
        c.shape[0], dtype=torch.bool, device=c.device)
    return (t >= -1).all(-1) & ~dup


# from: kernel_workflow/layer/scripts/topk_out.py:set_mismatch:233 @044c6464
def set_mismatch(out, ref):
    """``(n_bad, rows, notes)`` of a candidate top-k ``out`` against the native ``ref`` (both int [w, k] sequence
    positions; see the module docstring for when a row is bad). ``notes``: why, and the first bad row's missing /
    extra positions, FOREIGN count and order flag."""
    import torch
    rows = int(ref.shape[0]) if torch.is_tensor(ref) and ref.dim() >= 1 else 1
    if not (is_index(out) and is_index(ref)):
        return max(rows, 1), max(rows, 1), {"why": "top-k leaf not an integer tensor"}
    if out.dim() != 2 or ref.dim() != 2 or tuple(out.shape) != tuple(ref.shape):
        return max(rows, 1), max(rows, 1), {"why": f"shape {list(out.shape)} vs native {list(ref.shape)}"}
    if rows == 0:
        return 0, 0, {}
    o = out.detach().to(torch.int64)
    r = ref.detach().to(device=o.device, dtype=torch.int64)
    if not bool(rows_set_like(r).all()):
        return rows, rows, {"why": "the native top-k is not set-like (entries < -1 or a repeated position)"}
    co, cr = canonical_rows(o), canonical_rows(r)
    bad = (o < -1).any(-1) | (co != cr).any(-1)
    n_bad = int(bad.sum())
    if not n_bad:
        return 0, rows, {}
    i = int(bad.nonzero()[0, 0])
    so = {int(v) for v in co[i].tolist() if v >= 0}
    sr = {int(v) for v in cr[i].tolist() if v >= 0}
    notes = {"row": i, "missing": sorted(sr - so)[:8], "extra": sorted(so - sr)[:8],
             "foreign": int((o[i] == FOREIGN).sum()), "order": "bad" if bool((o[i] == ORDER).any()) else "ok",
             "n_valid": [int((co[i] >= 0).sum()), int((cr[i] >= 0).sum())]}
    return n_bad, rows, notes


# from: kernel_workflow/layer/scripts/topk_out.py:mismatch_err:263 @044c6464
def mismatch_err(n_bad, rows):
    """The error of a case whose top-k has ``n_bad`` bad rows of ``rows``: ``1 + n_bad / rows`` (in (1, 2])."""
    return 1.0 + float(n_bad) / float(max(int(rows), 1))


# from: kernel_workflow/layer/scripts/topk_out.py:wrap_correct:268 @044c6464 rename: wrap_correct->wrap_topk
def wrap_topk(h, inner=None):
    """``h.correct`` (``inner``: default the current one, layer_compare's) with the returned top-k judged: the LAST
    output leaf of both sides is the top-k (sequence positions), the leaves before it go to ``inner`` unchanged (its
    verdict and error bitwise as without the top-k). Idempotent (a judge already marked is returned as is)."""
    inner = h.correct if inner is None else inner
    if getattr(inner, MARK, False):
        return inner

    def correct(out, ref, tol):
        po, pr = h.flatten_outputs(out), h.flatten_outputs(ref)
        if not po or not pr or not is_index(po[-1]) or not is_index(pr[-1]):
            sys.stderr.write("[topk_out] the compared output has no top-k leaf (last leaf not an integer tensor): "
                             "structural failure\n")
            return False, math.inf
        ok, err = inner(tuple(po[:-1]), tuple(pr[:-1]), tol)
        n_bad, rows, notes = set_mismatch(po[-1], pr[-1])
        if not n_bad:
            return ok, err
        e = mismatch_err(n_bad, rows)
        base = err if isinstance(err, (int, float)) and math.isfinite(err) else 0.0
        if notes.get("row") is not None:
            sys.stderr.write(f"[topk_out] rows bad {n_bad}/{rows}; row {notes['row']}: missing {notes['missing']}, "
                             f"extra {notes['extra']}, foreign {notes['foreign']}, order {notes['order']}, "
                             f"valid {notes['n_valid'][0]} vs native {notes['n_valid'][1]}\n")
        else:
            sys.stderr.write(f"[topk_out] rows bad {n_bad}/{rows}: {notes.get('why')}\n")
        return False, max(base, e)

    setattr(correct, MARK, True)
    correct._mk_topk_inner = inner
    return correct


# from: kernel_workflow/layer/scripts/topk_out.py:is_judged:301 @044c6464
def is_judged(fn, depth=4):
    """Whether calling ``fn`` reaches a ``wrap_correct`` judge: ``fn`` itself, or a function it closes over (e.g.
    mp_harness.RefBook's temporary wrapper around it), ``depth`` levels deep."""
    import functools
    import types
    if fn is None or depth < 0:
        return False
    if getattr(fn, MARK, False):
        return True
    if isinstance(fn, functools.partial):
        return is_judged(fn.func, depth - 1)
    if isinstance(fn, types.FunctionType):
        for c in fn.__closure__ or ():
            try:
                v = c.cell_contents
            except ValueError:
                continue
            if isinstance(v, (types.FunctionType, functools.partial)) and is_judged(v, depth - 1):
                return True
    return False



# -- opt-in judge fix T25b (meta.judge_options.judge_fix == "t25b/1"; OLD: decoder_judge_fix.BLOCK in a generated
# cases.py, rendered under MK_FREEZE_T25B_JUDGE_FIX) ------------------------------------------------------------------



# from: kernel_workflow/layer/scripts/decoder_judge_fix.py:GEN:33 @044c6464 rename: GEN->JUDGE_FIX_T25B
JUDGE_FIX_T25B = "t25b/1"


# new: S-7 (moved unchanged from decoder_judge_fix.py PARTS_SRC def decoder_err_parts:41 @044c6464 -- an OLD body inside a string literal, so not AST-checkable by test_from_tags)
def decoder_err_parts(lc, out, ref, aux, *, unit=None, tie_rel=0.0):
    """layer_compare.decoder_err per output: (branch err, residual err, n_tokens not compared on the branch), with
    the module ``lc``'s own primitives (the pinned decoder_err's code, the max taken apart); both inf when the
    outputs are not finite or mis-shaped."""
    import math
    unit = lc.U_BF16 if unit is None else unit
    b, r = out
    br, rr = ref
    dev = r.device
    b, r, br, rr = (lc._f64(t, dev) for t in (b, r, br, rr))
    if not (bool(b.isfinite().all()) and bool(r.isfinite().all())) or b.shape != br.shape or r.shape != rr.shape:
        return math.inf, math.inf, 0
    s, gap = lc._f64(aux[0], dev), lc._f64(aux[1], dev).reshape(-1)
    e_r = lc.increment_err(r, rr, rr - s, rr, unit)
    rows = br.reshape(-1, br.shape[-1]).shape[0]
    tie = (gap < tie_rel) if tie_rel > 0 and gap.numel() == rows else gap.new_zeros(rows, dtype=bool)
    b, br, rr = (t.reshape(rows, -1) for t in (b, br, rr))
    rms = float(br.pow(2).mean().sqrt())
    per = lc._row_err(b, br, rms, br + rr, unit)
    alt = lc._f64(aux[2], dev).reshape(rows, -1) if len(aux) > 2 and aux[2] is not None else None
    has_alt = alt.isfinite().all(-1) & tie if alt is not None and alt.shape == br.shape else tie.new_zeros(rows)
    if bool(has_alt.any()):
        a = alt[has_alt]
        per[has_alt] = per[has_alt].minimum(lc._row_err(b[has_alt], a, rms, a + rr[has_alt], unit))
    skip = tie & ~has_alt
    keep = ~skip
    e_b = float(per[keep].max()) if bool(keep.any()) else 0.0
    return e_b, e_r, int(skip.sum())


# new: S-7 (moved unchanged from decoder_judge_fix.py PARTS_SRC def out_scales:71 @044c6464 -- an OLD body inside a string literal, so not AST-checkable by test_from_tags)
def out_scales(cmp):
    """(s_branch, s_residual) of ``cmp["out_scale"]``; (1.0, 1.0) without it; None when malformed or a scale is not a
    finite number >= 1 (a scale below 1 would loosen an output's bound: refused, never clamped)."""
    import math
    o = (cmp or {}).get("out_scale")
    if o is None:
        return 1.0, 1.0
    if not isinstance(o, dict) or set(o) - {"branch", "residual"}:
        return None
    out = []
    for k in ("branch", "residual"):
        v = o.get(k, 1.0)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 1.0:
            return None
        out.append(float(v))
    return tuple(out)


# new: S-7 (moved from decoder_judge_fix.py BLOCK nested def _jf_wrap_correct:177 @044c6464, an OLD body inside a string literal; renamed judge_fix_t25b; cut: lc = this module's primitives (_LC) instead of sys.modules['layer_compare'] (never None here); default unit literal 2.0 ** -8 -> U_BF16 (CONSTANTS UNIT.bfloat16, same value))
def judge_fix_t25b(h, orig, cmp):
    sc = out_scales(cmp)
    unit = float(cmp.get("unit", U_BF16))
    tie_rel = float((cmp.get("router") or {}).get("tie_rel") or 0.0)

    def _jf_correct(out, ref, tol):
        ok0, err0 = orig(out, ref, tol)
        if sc is None:
            return False, math.inf
        po, pr = h.flatten_outputs(out), h.flatten_outputs(ref)
        aux = pr[2:5] if len(pr) >= 4 else po[2:5] if len(po) >= 4 else None
        lc = _LC     # cut: was sys.modules.get("layer_compare"); this module's own primitives
        if aux is None or len(po) < 2 or len(pr) < 2 or lc is None:
            return ok0, err0            # the pinned judge's own fallback: no split possible
        e_b, e_r, _ = decoder_err_parts(lc, po[:2], pr[:2], aux, unit=unit, tie_rel=tie_rel)
        e = max(sc[0] * e_b, sc[1] * e_r)
        err = max(float(err0), e) if isinstance(err0, (int, float)) else e
        return bool(ok0) and math.isfinite(err) and err <= tol, err

    _jf_correct._mk_out_scale = True
    return _jf_correct


_LC = types.SimpleNamespace(U_BF16=U_BF16, _f64=_f64, increment_err=increment_err, _row_err=_row_err)


# new: S-7 (moved from decoder_judge_fix.py BLOCK nested def _jf_setup:199 @044c6464, an OLD body inside a string literal; renamed install_judge_fix_t25b; cut: DecoderCases.setup wrapper (orig_setup call) removed -- rank_exec calls this right after layer_hooks.setup when meta.judge_options.judge_fix == 't25b/1' (was: the BLOCK in cases.py, rendered under the env switch MK_FREEZE_T25B_JUDGE_FIX); returns h; _jf_wrap_correct -> judge_fix_t25b)
def install_judge_fix_t25b(h, meta):
    cmp = (meta or {}).get("compare") or {}
    if cmp.get("form") == "decoder_residual" and "out_scale" in cmp:
        if not isinstance(h, types.ModuleType):
            raise RuntimeError("meta.compare.out_scale: the harness is not a module; cannot hook its correct")
        base = type(h)
        if not getattr(base, "_mk_out_scale_hook", False):
            def _jf_setattr(m, k, v, _cmp=cmp):
                if k == "correct" and callable(v) and not getattr(v, "_mk_out_scale", False):
                    v = judge_fix_t25b(m, v, _cmp)
                types.ModuleType.__setattr__(m, k, v)
            h.__class__ = type("_MkOutScaleModule", (base,), {"__setattr__": _jf_setattr,
                                                               "_mk_out_scale_hook": True})
    return h



# -- stricter stream_in base (meta.judge_options.hidden_partial) ----------------------------------------------------



# from: kernel_workflow/layer/scripts/freeze_layer.py:hidden_partial:624 @044c6464 rename: hidden_partial->hidden_partial_base
def hidden_partial_base(cmp, refs):
    """dev_t0fix T25b: ``(True, evidence)`` when the decoder_residual layer's hidden input is a per-rank partial on
    the capture ``refs`` (one reference per TP rank, rank 0 first): on every captured step the residual input is
    bit-identical across the ranks and on at least one step the hidden input is not (a replicated stream is equal on
    every rank; the previous layer's un-reduced output is not). ``(False, why)`` otherwise, also when a rank's
    capture is missing or the steps do not line up (the old baseline stays)."""
    if len(refs) < 2 or any(not isinstance(r, dict) or not r.get("steps") for r in refs):
        return False, "not every rank's capture is available"
    n = len(refs[0]["steps"])
    if any(len(r["steps"]) != n for r in refs):
        return False, "the ranks' captures have different step counts"
    hj, rj = int(cmp["hidden_arg"]), int(cmp["residual_arg"])

    def arg(st, j, name):
        a = list(st.get("args") or [])
        return a[j] if j < len(a) else (st.get("kwargs") or {}).get(name)

    differ = 0
    for i in range(n):
        h0, r0 = arg(refs[0]["steps"][i], hj, "hidden_states"), arg(refs[0]["steps"][i], rj, "residual")
        if h0 is None or r0 is None:
            return False, f"step {i}: no residual input (a first layer) or no hidden input"
        for r in refs[1:]:
            h, rr = arg(r["steps"][i], hj, "hidden_states"), arg(r["steps"][i], rj, "residual")
            if h is None or rr is None or h.shape != h0.shape or rr.shape != r0.shape:
                return False, f"step {i}: the ranks' inputs do not line up"
            if not bool((rr == r0).all()):
                return False, f"step {i}: the residual input differs across ranks"
            differ += int(not bool((h == h0).all()))
    if not differ:
        return False, f"hidden input identical across the ranks on all {n} steps (replicated)"
    return True, f"hidden input differs across the ranks on {differ} rank-step pairs of {n} steps; residual identical"
