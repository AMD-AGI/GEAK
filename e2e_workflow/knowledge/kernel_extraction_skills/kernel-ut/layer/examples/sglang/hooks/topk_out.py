# ported from: kernel_workflow/layer/scripts/topk_out.py @044c6464; changes: none (header only); method copy: the hooks read its helpers (files_for, positions_lut, to_positions, own_record, ref_own, reference_problems, ...); the judge's top-k verdict is mk_ut/compare.py wrap_topk (same MARK, so is_judged sees it). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""The top-k an SGLang DSA decoder layer RETURNS for the next layers (U3): recorded, replayed and judged.

A DSA decoder layer with index-top-k sharing (``DeepseekV2DecoderLayer``: ``forward(..., prev_topk_indices=)`` ->
``(hidden_states, topk_indices)``) either hands the previous layer's top-k on unchanged (a *shared* layer,
"passthrough": ``layer_capture_sglang`` / ``cases_sglang`` handle it, pinned and unchanged) or runs its own indexer
and returns ITS top-k (``[w, index_topk]`` int32 physical KV locations, -1 padding), which the next shared layers
read as their ``prev_topk_indices``. The second output is an output of the layer like the hidden state: a wrong
top-k is a wrong result of the following layers. This module is the harness half that makes it a judged output
(framework-free, no SGLang import; torch only where a tensor is touched):

  capture  ``own_record``: the returned top-k as SEQUENCE POSITIONS (``layer_capture_sglang.topk_to_positions``: the
           row's index into its own ``req_to_token[:seq_len]``), so a replay on other KV rows can compare it; refused
           (``TOPK_OUT``) when it is not int [rows, k], not in the canonical order, selects a location outside its own
           sequence, or repeats a position.
  replay   ``positions_lut`` / ``to_positions``: a returned KV-location top-k of a replay batch as sequence positions,
           device ops only (graph-capturable, no host sync). A location that is not this row's (another row's, past
           its seq_len, outside the batch) becomes ``FOREIGN``; a row that is not in the canonical order becomes
           ``ORDER`` in every entry.
  judge    ``wrap_correct`` around the task's ``h.correct`` (layer_compare): the last output leaf is the top-k
           positions, everything before it is judged exactly as without this module (bitwise the same error); the
           top-k is judged by ``set_mismatch``.

Verdict (per judged pair; O the candidate's last leaf, R the native / captured one, int [w, k] sequence positions)
--------------------------------------------------------------------------------------------------------------
* O or R missing / not an integer 2-D tensor: ``(False, inf)`` (structural).
* row r is bad when O[r] holds FOREIGN / ORDER / any other entry < -1, the shapes differ, R is not set-like (the
  native side is broken: every row), or ``canonical_rows(O)[r] != canonical_rows(R)[r]`` -- multiset equality,
  the -1 count included: the same set and no duplicate.
* no bad row: the unchanged (branch, residual) verdict of layer_compare.
* else ``ok`` False and ``err = max(finite branch / residual err, mismatch_err)``, ``mismatch_err = 1 + bad / rows``
  (in (1, 2]): above every admissible tol, FINITE so a control's ``min_failing_err`` and verify_freeze's
  "changed nothing" test (``_max_err`` keeps finite errors only) see it.

Order and ties
--------------
* Order: ``RULE`` (= ``layer_capture.INDEX_SET_RULE``, "sorted_rows_negative_last") in KV-location space is part
  of the contract: the rule ``canonical_indexer_hooks`` applies to the indexer's output on every leg and the order
  the next shared layer's UT is fed. It is checked on the returned location row (``ORDER``) and on the native
  layer at the capture (refused). Membership is judged in position space after re-canonicalising
  (``canonical_rows``): the location -> position map is not monotone.
* Ties: no slack, no band (TopkTieWatch: ``TOPK_TIE_REL`` 0). Random / graph-replay draws whose native indexer
  top-k had a boundary tie are redrawn (``indexer_topk_tie``, cases_vllm.TopkTieWatch); captured eager, sequence
  and fresh cases are strict, so a run-dependent native set fails loudly (smoke / BASELINE_NOISE >= 1), never
  silently. A row with seq_len <= k selects every position and must match too, -1 count included.
"""

from __future__ import annotations

import math
import os
import sys

HARNESS = "cases_sglang_topk"                    # meta.layer_harness of a task whose cases.py uses it
FILES = ("topk_out.py", "cases_sglang_topk.py")  # vendored into such a task, pinned, byte-checked
FORM = "sequence_positions"
RULE = "sorted_rows_negative_last"               # == layer_capture.INDEX_SET_RULE (tests assert it)
PAD, FOREIGN, ORDER = -1, -2, -3
CONSUMER_ARG = "prev_topk_indices"
MARK = "_mk_topk_out"                            # attribute of the installed judge (wrap_correct)
FACT = "topk_out"                                # facts/topk_out.json
SCHEMA = "mk.topk_out/1"
JUDGMENT = ("per row: set equality in sequence-position space (multiset, -1 count included) and the returned "
            "KV-location row in canonical order (sorted_rows_negative_last); a bad row fails the case with "
            "err = max(branch/residual err, 1 + bad_rows / rows)")
TIE_RULE = ("none: no slack, no band (TOPK_TIE_REL 0); random / graph-replay draws with a native boundary tie are "
            "redrawn (indexer_topk_tie); captured eager / sequence / fresh cases are strict")
REQUIRED_CONTROL = "corrupt_topk_out"


# ---------------------------------------------------------------------------------------------------------
# which tasks
# ---------------------------------------------------------------------------------------------------------

def declared(meta):
    """``meta.compare.topk_out`` (the declaration ``freeze_layer generate`` writes for a layer whose recorded steps
    return their own top-k), or None."""
    d = ((meta or {}).get("compare") or {}).get("topk_out")
    return d if isinstance(d, dict) and d else None


def files_for(meta, task=None):
    """The files of this harness a task vendors / pins / byte-checks: ``FILES`` when the meta names the harness
    (``layer_harness``), declares a returned top-k (``compare.topk_out``), ``task`` holds any of them or its
    ``layer_hooks.py`` names the harness (``shim_names_harness``, PORT MKGEN T07); ``()``
    otherwise (every task frozen before U3: its pins, checks and builds unchanged). Presence or declaration: it can
    only make a task's checks stricter."""
    m = meta or {}
    if m.get("layer_harness") == HARNESS or declared(m):
        return FILES
    if task and any(os.path.isfile(os.path.join(task, f)) for f in FILES):
        return FILES
    if task and shim_names_harness(task):      # PORT (MKGEN T07): the new layout's opt-in, see below
        return FILES
    return ()


# PORT (MKGEN T07): OLD scaffold vendored FILES into the task root when the layer returns its own top-k
# (freeze_layer.Driver._decide_topk_harness), and that presence was the opt-in before the capture. A new-layout task
# carries the whole hooks/ package (FILES always present under <task>/hooks/), so presence cannot opt in; the opt-in is
# the task's layer_hooks.py naming the harness (the shim's TOPK_HARNESS), the same rule tools/write_cases.py stamps
# generator.sglang_topk by and examples/tools/generate_meta.py checks (unchecked_topk / topk_io). Stricter only: a
# task that names it is judged with the top-k harness.
def shim_names_harness(task):
    """Whether ``<task>/layer_hooks.py`` names ``HARNESS`` (the shim's ``TOPK_HARNESS``)."""
    try:
        with open(os.path.join(task, "layer_hooks.py")) as fh:
            return HARNESS in fh.read()
    except OSError:
        return False


def step_kind(step):
    """"own" | "passthrough" | None: what a recorded step's layer returned as its top-k."""
    v = ((step or {}).get("extra") or {}).get("topk_out")
    if isinstance(v, dict):
        return "own" if v.get("kind") == "own" else str(v.get("kind"))
    return v if v in ("passthrough",) else None


def ref_kind(steps):
    """The single top-k kind of a reference's steps (None: no step returns one); RuntimeError when they mix."""
    kinds = {step_kind(s) for s in steps or []}
    if len(kinds) > 1:
        raise RuntimeError(f"topk_out: the recorded steps mix returned top-k kinds {sorted(map(str, kinds))}: refused")
    return next(iter(kinds)) if kinds else None


def ref_own(steps):
    return ref_kind(steps) == "own"


# ---------------------------------------------------------------------------------------------------------
# tensors
# ---------------------------------------------------------------------------------------------------------

def is_index(x):
    """An integer (not bool) tensor."""
    try:
        import torch
    except ImportError:
        return False
    return torch.is_tensor(x) and not x.is_floating_point() and not x.is_complex() and x.dtype != torch.bool


def canonical_rows(x):
    """int64 copy of an integer [rows, k] tensor in the canonical order: every entry < 0 becomes -1, each row sorted
    ascending over its non-negative entries with -1 last (``layer_capture.canonical_index_rows_``'s rule). Sync-free."""
    import torch
    t = x.detach().to(torch.int64)
    big = torch.iinfo(torch.int64).max
    s = torch.where(t < 0, torch.full_like(t, big), t).sort(dim=-1).values
    return torch.where(s == big, torch.full_like(s, -1), s)


def rows_set_like(x):
    """Per row (bool [rows]): entries >= -1, non-negative entries distinct. Sync-free."""
    import torch
    t = x.detach().to(torch.int64)
    c = canonical_rows(t)
    dup = ((c[:, 1:] == c[:, :-1]) & (c[:, 1:] >= 0)).any(-1) if c.shape[-1] > 1 else torch.zeros(
        c.shape[0], dtype=torch.bool, device=c.device)
    return (t >= -1).all(-1) & ~dup


def own_record(topk, fb, req_to_token, lcs, lc):
    """The capture's record of a top-k the layer returned as its own (``SglRecorder``'s step ``extra.topk_out``):
    ``{kind, form, rule, positions (int32 [w, k] sequence positions, canonical rows), shape, dtype, n_valid}``.
    Raises ``RuntimeError(lcs.TOPK_OUT ...)`` (refused, never recorded unchecked) when it is not an int [w, k] tensor
    with one row per decode sequence, is not in the canonical order (the indexer hook ``canonical_indexer_hooks``
    did not reach the tensor the layer returns), selects a KV location outside its own ``req_to_token[:seq_len]``,
    or repeats a position."""
    import torch
    tag = getattr(lcs, "TOPK_OUT", "SGLang layer returns its own top-k")
    if not is_index(topk) or topk.dim() != 2:
        raise RuntimeError(f"{tag}: {type(topk).__name__} {getattr(topk, 'dtype', '')} "
                           f"{list(getattr(topk, 'shape', []))} is not an integer [rows, k] top-k: refused")
    w = int(fb.seq_lens.shape[0])
    if int(topk.shape[0]) != w:
        raise RuntimeError(f"{tag}: {list(topk.shape)} is not one row per decode sequence ({w}): refused")
    c = lc.canonical_index_rows_(topk.detach().clone(), w)
    if not torch.equal(c, topk.detach()):
        raise RuntimeError(f"{tag}: the returned top-k is not in the canonical order ({RULE}): the indexer hook "
                           "(layer_capture_sglang.canonical_indexer_hooks) did not reach the tensor the layer returns, "
                           "or it holds entries < -1; refused (its order would be run-dependent)")
    try:
        pos = lcs.topk_to_positions(topk, fb, req_to_token)
    except RuntimeError as exc:
        raise RuntimeError(f"{tag}: {exc}; refused") from None
    pos = lc.canonical_index_rows_(pos.detach().to(torch.int64).clone(), w)
    if not bool(rows_set_like(pos).all()):
        raise RuntimeError(f"{tag}: the returned top-k repeats a sequence position (not a set): refused")
    return {"kind": "own", "form": FORM, "rule": RULE, "positions": pos.to(torch.int32),
            "shape": [w, int(topk.shape[1])], "dtype": str(topk.dtype).replace("torch.", ""),
            "n_valid": [int(v) for v in (pos >= 0).sum(-1).tolist()]}


def positions_lut(token_ids, seq_lens):
    """The location -> (position, row) lookup of a replay batch, built on the host once per ``DecodeKV`` (eager,
    outside any graph): ``{lo, n, pos_of, row_of (int32 [n], -1 elsewhere), seq_lens (int64 [w]), rows}`` over the
    KV locations ``token_ids[i]`` (every allocated position of sequence i; a position at or past its seq_len is
    FOREIGN through ``seq_lens``)."""
    import torch
    ids = [t.detach().to(torch.int64).reshape(-1) for t in token_ids]
    if not ids:
        raise RuntimeError("topk_out: a replay batch without sequences")
    dev = ids[0].device
    allv = torch.cat(ids)
    lo, hi = int(allv.min()), int(allv.max())
    n = hi - lo + 1
    pos_of = torch.full((n,), -1, dtype=torch.int32, device=dev)
    row_of = torch.full((n,), -1, dtype=torch.int32, device=dev)
    for i, t in enumerate(ids):
        pos_of[t - lo] = torch.arange(t.shape[0], dtype=torch.int32, device=dev)
        row_of[t - lo] = i
    sl = torch.as_tensor(seq_lens).detach().to(device=dev, dtype=torch.int64).reshape(-1)
    if int(sl.shape[0]) != len(ids):
        raise RuntimeError(f"topk_out: {len(ids)} sequences but {int(sl.shape[0])} seq_lens")
    return {"lo": lo, "n": n, "pos_of": pos_of, "row_of": row_of, "seq_lens": sl, "rows": len(ids)}


def to_positions(topk, lut):
    """A returned KV-location top-k ``[w, k]`` of a replay batch as int32 sequence positions: -1 stays ``PAD``, a
    location that is not this row's within its seq_len ``FOREIGN``, and every entry of a row that is not in the
    canonical order (entries < -1, or non-negative entries not ascending / -1 not last) ``ORDER``. Device ops only
    (no host sync: graph-capturable). A top-k that is not an integer [w, k] tensor raises (structural)."""
    import torch
    if not is_index(topk) or topk.dim() != 2 or int(topk.shape[0]) != int(lut["rows"]):
        raise RuntimeError(f"topk_out: the layer returned {type(topk).__name__} {getattr(topk, 'dtype', '')} "
                           f"{list(getattr(topk, 'shape', []))} as its top-k; expected an integer "
                           f"[{lut['rows']}, k] tensor of KV locations")
    t = topk.to(torch.int64)
    n = int(lut["n"])
    idx = t - int(lut["lo"])
    inside = (idx >= 0) & (idx < n)
    ci = idx.clamp(0, n - 1)
    p = lut["pos_of"][ci].to(torch.int64)
    r = lut["row_of"][ci].to(torch.int64)
    rows = torch.arange(t.shape[0], device=t.device, dtype=torch.int64).unsqueeze(-1)
    sl = lut["seq_lens"].to(device=t.device).unsqueeze(-1)
    foreign = ~inside | (r != rows) | (p < 0) | (p >= sl)
    pos = torch.where(t < 0, torch.full_like(t, PAD), torch.where(foreign, torch.full_like(t, FOREIGN), p))
    bad_order = (canonical_rows(t) != t).any(-1, keepdim=True)
    pos = torch.where(bad_order, torch.full_like(pos, ORDER), pos)
    return pos.to(torch.int32)


# ---------------------------------------------------------------------------------------------------------
# the judgment
# ---------------------------------------------------------------------------------------------------------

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


def mismatch_err(n_bad, rows):
    """The error of a case whose top-k has ``n_bad`` bad rows of ``rows``: ``1 + n_bad / rows`` (in (1, 2])."""
    return 1.0 + float(n_bad) / float(max(int(rows), 1))


def wrap_correct(h, inner=None):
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


# ---------------------------------------------------------------------------------------------------------
# declaration, reference checks, facts
# ---------------------------------------------------------------------------------------------------------

def spec_of_ref(ref, consumers=None):
    """``meta.compare.topk_out`` of a reference whose steps return their own top-k (None when none does; raises when
    steps mix kinds or widths). ``consumers``: the layers that read it as ``prev_topk_indices`` (None: unknown)."""
    steps = (ref or {}).get("steps") or []
    if ref_kind(steps) != "own":
        return None
    widths, dtypes = set(), set()
    for s in steps:
        rec = (s.get("extra") or {}).get("topk_out") or {}
        shp = rec.get("shape") or list(getattr(rec.get("positions"), "shape", []))
        if len(shp) != 2:
            raise RuntimeError(f"topk_out: a recorded own top-k without a [rows, k] shape ({shp})")
        widths.add(int(shp[1]))
        dtypes.add(str(rec.get("dtype")))
    if len(widths) != 1:
        raise RuntimeError(f"topk_out: the recorded top-k widths differ across steps {sorted(widths)}")
    return {"form": FORM, "rule": RULE, "width": widths.pop(), "dtype": sorted(dtypes)[0] if len(dtypes) == 1 else
            sorted(dtypes), "pad": PAD, "sentinels": {"foreign": FOREIGN, "order": ORDER}, "harness": HARNESS,
            "judgment": JUDGMENT, "mismatch_err": "1 + bad_rows / rows (in (1, 2]: fails at every tol, finite)",
            "ties": TIE_RULE, "consumer": {"arg": CONSUMER_ARG,
                                           "layers": list(consumers) if consumers is not None else None},
            "required_control": REQUIRED_CONTROL}


def _seq_lens_of(step):
    return [int(w.get("seq_len")) for w in ((step.get("extra") or {}).get("kv_window") or [])
            if isinstance(w, dict) and w.get("seq_len") is not None]


def reference_problems(ref, decl):
    """Problems ([] = none) of a reference's returned top-k against the declaration ``decl`` (meta.compare.topk_out):
    the steps' kind matches the declaration in both directions; every own record holds int [w, width] positions,
    each in [0, seq_len) or -1, each row canonical and set-like."""
    import torch
    steps = (ref or {}).get("steps") or []
    out = []
    try:
        kind = ref_kind(steps)
    except RuntimeError as exc:
        return [str(exc)]
    if bool(decl) != (kind == "own"):
        return [f"the reference's steps return top-k kind {kind!r} but meta.compare.topk_out is "
                f"{'set' if decl else 'absent'}"]
    if not decl:
        return out
    width = int(decl.get("width") or 0)
    for i, s in enumerate(steps):
        rec = (s.get("extra") or {}).get("topk_out") or {}
        p = rec.get("positions")
        if not is_index(p) or p.dim() != 2:
            out.append(f"step {i}: topk_out.positions is not an integer [rows, k] tensor")
            continue
        sl = _seq_lens_of(s)
        if sl and int(p.shape[0]) != len(sl):
            out.append(f"step {i}: topk_out has {int(p.shape[0])} rows, the step {len(sl)} sequences")
        if width and int(p.shape[1]) != width:
            out.append(f"step {i}: topk_out width {int(p.shape[1])} != declared {width}")
        t = p.to(torch.int64)
        if sl and int(p.shape[0]) == len(sl):
            lim = torch.tensor(sl, dtype=torch.int64).unsqueeze(-1)
            if bool(((t != -1) & ((t < 0) | (t >= lim))).any()):
                out.append(f"step {i}: topk_out holds a position outside [0, seq_len) other than -1")
        if not torch.equal(canonical_rows(t), t):
            out.append(f"step {i}: topk_out rows are not canonical ({RULE})")
        if not bool(rows_set_like(t).all()):
            out.append(f"step {i}: topk_out rows are not set-like (a repeated position)")
        if len(out) >= 8:
            break
    return out


def facts_of_refs(refs, decl):
    """``facts/topk_out.json`` of a task whose layer returns its own top-k: the declaration, per step (rank 0) the
    shape and valid counts, every rank's ``reference_problems`` and whether the ranks recorded the same positions."""
    import torch
    refs = [r for r in refs or [] if r is not None]
    steps = []
    for s in (refs[0].get("steps") if refs else None) or []:
        rec = (s.get("extra") or {}).get("topk_out") or {}
        steps.append({"shape": rec.get("shape"), "n_valid": rec.get("n_valid"), "seq_lens": _seq_lens_of(s)})
    problems = {str(r): reference_problems(ref, decl) for r, ref in enumerate(refs)}
    same = True
    for ref in refs[1:]:
        for a, b in zip(refs[0].get("steps") or [], ref.get("steps") or []):
            pa = ((a.get("extra") or {}).get("topk_out") or {}).get("positions")
            pb = ((b.get("extra") or {}).get("topk_out") or {}).get("positions")
            if not (is_index(pa) and is_index(pb) and torch.equal(pa.cpu(), pb.cpu())):
                same = False
    return {"schema": SCHEMA, "declaration": decl, "steps": steps, "problems": problems,
            "cross_rank_equal": same, "ranks": len(refs)}


def facts_problems(fact, decl):
    """Problems of ``facts/topk_out.json`` against ``decl`` (meta.compare.topk_out); ``(errors, warnings)``."""
    if not isinstance(fact, dict):
        return ["facts/topk_out.json missing (the layer returns its own top-k)"], []
    errs, warns = [], []
    if fact.get("declaration") != decl:
        errs.append("facts/topk_out.json declaration != meta.compare.topk_out")
    for r, ps in sorted((fact.get("problems") or {}).items()):
        errs += [f"rank {r}: {p}" for p in ps or []]
    if fact.get("cross_rank_equal") is False:
        warns.append("the ranks recorded different returned top-k positions (TP ranks run the same indexer)")
    return errs, warns


# ---------------------------------------------------------------------------------------------------------
# negative controls (post-forward: the layer runs unchanged, its returned top-k is corrupted afterwards)
# ---------------------------------------------------------------------------------------------------------

CONTROL_BODIES = {
    "corrupt_topk_out": (
        "the layer's returned top-k (the next shared layers' prev_topk_indices) corrupted after use: per row with >= 2 "
        "valid entries the first replaced by the second (a duplicate, the -1 count unchanged), a 1-entry row emptied; "
        "branch / residual exact, only the top-k set judgment can see it",
        '''def _corrupt(t):
    valid = (t >= 0).sum(-1, keepdim=True)
    first = t[:, :1]
    second = t[:, 1:2] if t.shape[-1] > 1 else first
    neg = torch.full_like(first, -1)
    first.copy_(torch.where(valid >= 2, second, torch.where(valid == 1, neg, first)))
'''),
    "drop_topk_out": (
        "the layer's returned top-k (the next shared layers' prev_topk_indices) corrupted after use: the last valid "
        "entry of every row dropped (-1; canonical order kept, one position fewer); branch / residual exact",
        '''def _corrupt(t):
    valid = (t >= 0).sum(-1, keepdim=True)
    idx = (valid - 1).clamp(min=0)
    cur = t.gather(-1, idx)
    t.scatter_(-1, idx, torch.where(valid > 0, torch.full_like(cur, -1), cur))
'''),
    "unsort_topk_out": (
        "the layer's returned top-k (the next shared layers' prev_topk_indices) corrupted after use: the valid prefix "
        "of every row reversed (the same set, not the canonical order the next layer is fed); branch / residual exact",
        '''def _corrupt(t):
    valid = (t >= 0).sum(-1, keepdim=True)
    ar = torch.arange(t.shape[-1], device=t.device).unsqueeze(0)
    src = torch.where(ar < valid, valid - 1 - ar, ar)
    t.copy_(t.gather(-1, src))
'''),
}
CONTROLS = tuple(CONTROL_BODIES)


def control_bug(name):
    return CONTROL_BODIES[name][0]


def render_control(name, target, mark):
    """The source of the generated post-forward control ``name`` around ``target`` (``module:Class``): the native
    layer's forward, then its returned top-k (``out[1]``) corrupted in place (device ops only: every check, graph
    replay included, runs it). ``mark``: the generator's marker (first line)."""
    bug, body = CONTROL_BODIES[name]
    mod, _, cls = str(target).partition(":")
    src = f'''"""Negative control {name} ({mark}): {bug}.

Post-forward (topk_out.render_control): the layer runs unchanged; the top-k it returns is changed in place
afterwards with device ops only, so eager, random, graph replay and the sequence run all see it.
"""

import torch

from {mod} import {cls} as _Base


{body}

class Mk{cls}(_Base):
    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        if isinstance(out, tuple) and len(out) == 2 and torch.is_tensor(out[1]) and out[1].dim() == 2:
            _corrupt(out[1])
        return out
'''
    compile(src, f"<topk control {name}>", "exec")
    return src


def apply_control(name, t):
    """Run control ``name``'s corruption on ``t`` in place (tests; the same source the rendered control holds)."""
    import torch
    ns = {"torch": torch}
    exec(compile(CONTROL_BODIES[name][1], f"<topk control {name}>", "exec"), ns)  # noqa: S102
    ns["_corrupt"](t)
    return t
