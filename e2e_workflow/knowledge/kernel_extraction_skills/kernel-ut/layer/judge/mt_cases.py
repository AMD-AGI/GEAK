# Moved from OLD kernel_workflow/layer/scripts/mt_cases.py @044c6464 (bodies unchanged): the MT case model ut_gates S14m reads.
"""Multi-batch (per-request context, "CC4") and multi-token (speculative ``target_verify``) cases of a layer task.

A case of the layer UT is ``(phase, R, Q, ctx_list)``: ``phase`` ``decode`` | ``target_verify``, ``R`` requests,
``Q`` query tokens per request (decode: 1; verify: the framework's ``draft_token_num``, static, chain only),
``ctx_list`` the R requests' history lengths before the case's first step. ``T = R * Q`` token rows: the width every
layer-level consumer sees (hidden states ``[T, hidden]``, the SGLang shim's ``out_cache_loc.shape[0]``).

Every task frozen before this module (decode only, every row the same context) is described by the defaults --
phase decode, Q 1, ``ctx_list = [ctx] * R`` -- and nothing here changes how such a task is built, pinned or checked:
``files_for`` returns ``()`` for it, ``deploy_grid`` returns exactly its ``widths x context_buckets``, and its
manifest cases (``{"sig": "w{T}_ctx{C}", "width", "ctx", ...}``) are read with those defaults.

An MT case (a decode case whose requests have different contexts, or any verify case) is written to the manifest
WITHOUT the scalar ``ctx`` key (``ctx_list`` + ``num_reqs`` + ``q_per_req`` instead): the frozen generators
(``prefix_live.generate``, ``prefix_live_sglang.Generator._cases``) read ``int(case["ctx"])`` and so fail on it
instead of silently building a uniform one-token decode reference.

The new harness / generator files (``FILES``) are vendored, pinned and byte-checked only into a task that opts in
(``meta.mt`` or an MT ``meta.layer_harness``), as the U3 top-k files are (``topk_out.files_for``).

Pure stdlib (no torch / framework import): ut_manifest, freeze_layer, verify_freeze, handback and the gates import it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = "1"
SCHEMA = "mk.mt/1"
DECODE, VERIFY = "decode", "target_verify"
PHASES = (DECODE, VERIFY)
# MKDRAFT: the phases of a DRAFTER task (a separate task, ``meta.mt.schema`` mk.mt/2; never mixed with PHASES):
# ``draft_extend`` (R x Q rows: the first draft step of a cycle) and ``draft_decode`` (R x 1 rows: the chain steps)
DRAFT_EXTEND, DRAFT_DECODE = "draft_extend", "draft_decode"
DRAFT_PHASES = (DRAFT_EXTEND, DRAFT_DECODE)
ALL_PHASES = PHASES + DRAFT_PHASES
SCHEMA_DRAFT = "mk.mt/2"
DRAFT_TOPK = 1                # chain drafts only (tree drafts refused)
DECODE_ALIASES = (None, "", DECODE)
HARNESS_SGLANG = "cases_sglang_mt"
HARNESS_VLLM = "cases_vllm_mt"
HARNESSES = (HARNESS_SGLANG, HARNESS_VLLM)
# every file of the MT harness / generator (those present in the scripts dir are vendored into an MT task)
FILES = ("mt_cases.py", "prefix_live_mt.py", "prefix_live_sglang_mt.py", "cases_sglang_mt.py", "cases_vllm_mt.py",
         "fw_sglang_verify.py", "fw_vllm_verify.py", "layer_capture_sglang_mt.py")
REF_KEY = "mk_cases"          # top-level key of an MT reference: case -> step index (written by the MT generator, hooks/)
# verify: what the layer UT supports (GUIDE §7 defaults)
VERIFY_TOPK = 1               # chain verify only (tree verify: topk > 1, custom masks: refused)
RAGGED_MODES = ("static",)    # SGLANG_RAGGED_VERIFY_MODE compact (per-request Q) refused
SIG_RE = re.compile(r"^(?:w(?P<w>\d+)|tv_r(?P<r>\d+)q(?P<q>\d+)|de_r(?P<er>\d+)q(?P<eq>\d+)|dd_r(?P<dr>\d+))"
                    r"_ctx(?P<c>\d+)(?P<mix>_mix)?(?:_(?P<tag>[a-z0-9_]+))?$")


# from: kernel_workflow/layer/scripts/mt_cases.py:CaseError:53 @044c6464
class CaseError(ValueError):
    """A case / meta that does not describe a supported (phase, R, Q, ctx_list)."""


# ---------------------------------------------------------------------------------------------------------
# phases
# ---------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/mt_cases.py:phase_of:61 @044c6464
def phase_of(value):
    """The phase of a manifest ``regime`` / KF ``step_type`` / support ``phase``: absent, empty or ``decode`` ->
    ``decode``; anything else as given (a string). ``target_verify`` is the only other supported phase."""
    return DECODE if value in DECODE_ALIASES else str(value)


# ---------------------------------------------------------------------------------------------------------
# a case
# ---------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/mt_cases.py:_int:85 @044c6464
def _int(v, what):
    if isinstance(v, bool) or not isinstance(v, int):
        if isinstance(v, str) and v.isdigit():
            return int(v)
        raise CaseError(f"{what} {v!r} is not an integer")
    return int(v)


# from: kernel_workflow/layer/scripts/mt_cases.py:is_mt_case:93 @044c6464
def is_mt_case(case):
    """True for a manifest case only the MT generator / harness builds (a verify case, or per-request contexts)."""
    c = case or {}
    return phase_of(c.get("regime")) != DECODE or "ctx_list" in c or "q_per_req" in c or "num_reqs" in c


# from: kernel_workflow/layer/scripts/mt_cases.py:case_shape:99 @044c6464 cut: + MKDRAFT draft phases (draft_decode Q 1)
def case_shape(case):
    """``{"phase", "R", "Q", "T", "ctx_list", "ctx", "mix"}`` of a manifest case (old or MT; see the module doc).
    ``ctx`` is the bucket label: the scalar ctx of a uniform case, ``max(ctx_list)`` of a mixed one. CaseError on a
    case that does not add up (T != R * Q, len(ctx_list) != R, a decode case with Q != 1, an unknown phase)."""
    c = case or {}
    phase = phase_of(c.get("regime"))
    if phase not in ALL_PHASES:
        raise CaseError(f"case {c.get('sig')}: phase {c.get('regime')!r} is not one of {PHASES}")
    T = _int(c.get("width"), f"case {c.get('sig')}: width")
    Q = _int(c.get("q_per_req", 1), f"case {c.get('sig')}: q_per_req")
    if Q < 1 or T < 1:
        raise CaseError(f"case {c.get('sig')}: width {T} / q_per_req {Q} must be >= 1")
    if phase == DECODE and Q != 1:
        raise CaseError(f"case {c.get('sig')}: a decode case has q_per_req 1, not {Q}")
    if phase == DRAFT_DECODE and Q != 1:
        raise CaseError(f"case {c.get('sig')}: a draft_decode case has q_per_req 1, not {Q}")
    if phase == DRAFT_EXTEND and Q < 2:
        raise CaseError(f"case {c.get('sig')}: a draft_extend case has q_per_req >= 2, not {Q}")
    if phase in DRAFT_PHASES and "ctx" in c:
        raise CaseError(f"case {c.get('sig')}: a draft case is written in the MT form (ctx_list, no scalar ctx)")
    R = _int(c.get("num_reqs", T // Q if T % Q == 0 else -1), f"case {c.get('sig')}: num_reqs")
    if R < 1 or R * Q != T:
        raise CaseError(f"case {c.get('sig')}: width {T} != num_reqs {R} x q_per_req {Q}")
    if "ctx_list" in c:
        cl = c["ctx_list"]
        if not isinstance(cl, list) or len(cl) != R:
            raise CaseError(f"case {c.get('sig')}: ctx_list {cl!r} is not a list of {R} contexts")
        cl = [_int(x, f"case {c.get('sig')}: ctx_list entry") for x in cl]
        if "ctx" in c:
            raise CaseError(f"case {c.get('sig')}: both ctx and ctx_list (an MT case has ctx_list only)")
    else:
        cl = [_int(c.get("ctx"), f"case {c.get('sig')}: ctx")] * R
    if min(cl) < 1:
        raise CaseError(f"case {c.get('sig')}: contexts {cl} must be >= 1")
    return {"phase": phase, "R": R, "Q": Q, "T": T, "ctx_list": cl, "ctx": max(cl), "mix": len(set(cl)) > 1}


# from: kernel_workflow/layer/scripts/mt_cases.py:sig_for:130 @044c6464 cut: + MKDRAFT de_r{R}q{Q} / dd_r{R} sigs
def sig_for(phase, R, Q, ctx_list, tag=None):
    """The case signature: decode ``w{T}_ctx{C}`` (uniform; == ``ut_manifest.sig_of``) / ``w{R}_ctx{C}_mix``;
    verify ``tv_r{R}q{Q}_ctx{C}[_mix]``; C = max(ctx_list)."""
    phase = phase_of(phase)
    R, Q = int(R), int(Q)
    cl = [int(x) for x in ctx_list]
    if len(cl) != R:
        raise CaseError(f"ctx_list {cl} is not {R} contexts")
    mix = "_mix" if len(set(cl)) > 1 else ""
    if phase == DECODE:
        if Q != 1:
            raise CaseError(f"a decode case has q_per_req 1, not {Q}")
        s = f"w{R}_ctx{max(cl)}{mix}"
    elif phase == VERIFY:
        s = f"tv_r{R}q{Q}_ctx{max(cl)}{mix}"
    elif phase == DRAFT_EXTEND:
        if Q < 2:
            raise CaseError(f"a draft_extend case has q_per_req >= 2, not {Q}")
        s = f"de_r{R}q{Q}_ctx{max(cl)}{mix}"
    elif phase == DRAFT_DECODE:
        if Q != 1:
            raise CaseError(f"a draft_decode case has q_per_req 1, not {Q}")
        s = f"dd_r{R}_ctx{max(cl)}{mix}"
    else:
        raise CaseError(f"phase {phase!r} is not one of {PHASES}")
    return s + (f"_{tag}" if tag else "")


# from: kernel_workflow/layer/scripts/mt_cases.py:parse_sig:150 @044c6464 cut: + MKDRAFT de_ / dd_ sigs
def parse_sig(sig):
    """``{"phase", "R" (verify only), "Q", "T" (decode only), "ctx", "mix", "tag"}`` of a sig, or None."""
    m = SIG_RE.match(str(sig or ""))
    if not m:
        return None
    if m.group("w"):
        return {"phase": DECODE, "T": int(m.group("w")), "Q": 1, "ctx": int(m.group("c")),
                "mix": bool(m.group("mix")), "tag": m.group("tag")}
    if m.group("er"):
        R, Q = int(m.group("er")), int(m.group("eq"))
        return {"phase": DRAFT_EXTEND, "R": R, "Q": Q, "T": R * Q, "ctx": int(m.group("c")),
                "mix": bool(m.group("mix")), "tag": m.group("tag")}
    if m.group("dr"):
        R = int(m.group("dr"))
        return {"phase": DRAFT_DECODE, "R": R, "Q": 1, "T": R, "ctx": int(m.group("c")),
                "mix": bool(m.group("mix")), "tag": m.group("tag")}
    R, Q = int(m.group("r")), int(m.group("q"))
    return {"phase": VERIFY, "R": R, "Q": Q, "T": R * Q, "ctx": int(m.group("c")), "mix": bool(m.group("mix")),
            "tag": m.group("tag")}


# from: kernel_workflow/layer/scripts/mt_cases.py:make_case:163 @044c6464
def make_case(phase, R, Q, ctx_list, *, steps, seeds, roles=("timing", "correctness"), tag=None):
    """The manifest case of ``(phase, R, Q, ctx_list)``: a uniform decode case in the old form (byte-identical to
    ``ut_manifest.generate_prefix``'s), anything else in the MT form (no scalar ctx)."""
    phase = phase_of(phase)
    cl = [int(x) for x in ctx_list]
    R, Q = int(R), int(Q)
    sig = sig_for(phase, R, Q, cl, tag)
    if phase == DECODE and len(set(cl)) == 1:
        return {"sig": sig, "regime": DECODE, "width": R, "ctx": cl[0], "steps": int(steps),
                "seeds": [int(s) for s in seeds], "roles": list(roles)}
    return {"sig": sig, "regime": phase, "width": R * Q, "num_reqs": R, "q_per_req": Q, "ctx_list": cl,
            "steps": int(steps), "seeds": [int(s) for s in seeds], "roles": list(roles)}


# from: kernel_workflow/layer/scripts/mt_cases.py:case_problems:177 @044c6464
def case_problems(case):
    """Why a manifest case is not a valid (phase, R, Q, ctx_list) case ([] = valid), including a sig that does not
    name its shape."""
    try:
        s = case_shape(case)
    except CaseError as exc:
        return [str(exc)]
    out = []
    sig = str((case or {}).get("sig") or "")
    p = parse_sig(sig)
    if is_mt_case(case):
        for k in ("num_reqs", "q_per_req", "ctx_list"):
            if k not in case:
                out.append(f"case {sig}: an MT case names {k}")
    if p is None:
        out.append(f"case {sig}: the sig does not name a (phase, R, Q, ctx) case")
    else:
        want = sig_for(s["phase"], s["R"], s["Q"], s["ctx_list"], p["tag"])
        if sig != want:
            out.append(f"case {sig}: the sig does not match its shape ({want})")
    return out


# ---------------------------------------------------------------------------------------------------------
# step layout (pure: what each request reads / writes at step t of a case)
# ---------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/mt_cases.py:step_layout:204 @044c6464
def step_layout(ctx_list, Q, t):
    """Step ``t`` (0-based) of a case whose requests hold ``ctx_list`` tokens before step 0 and add ``Q`` tokens per
    step ("accept-all": the next step starts after them; decode is Q = 1). Per request r: ``prefix`` P_r =
    ctx_r + t*Q (tokens in the cache before the step), ``positions`` P_r .. P_r+Q-1 (the step's token positions,
    also its KV write slots in sequence order), ``seq_len`` P_r + Q (the length after the step: vLLM's
    seq_lens; SGLang's decode seq_lens; SGLang verify passes the prefix and the backend adds Q). Flat lists are in
    request-major order (row i = request i // Q, token i % Q); ``query_start_loc`` has stride Q."""
    Q, t = int(Q), int(t)
    if Q < 1 or t < 0:
        raise CaseError(f"Q {Q} / step {t}")
    pre = [int(c) + t * Q for c in ctx_list]
    pos = [p + j for p in pre for j in range(Q)]
    return {"R": len(pre), "Q": Q, "T": len(pre) * Q, "prefix": pre, "seq_lens": [p + Q for p in pre],
            "positions": pos, "row_req": [i // Q for i in range(len(pre) * Q)],
            "query_start_loc": [i * Q for i in range(len(pre) + 1)], "max_query_len": Q,
            "tokens": [(p, p + Q) for p in pre]}


# from: kernel_workflow/layer/scripts/mt_cases.py:tokens_needed:222 @044c6464
def tokens_needed(ctx_list, Q, steps):
    """Tokens request r holds after ``steps`` steps: ctx_r + steps * Q."""
    return [int(c) + int(steps) * int(Q) for c in ctx_list]


# ---------------------------------------------------------------------------------------------------------
# meta / spec
# ---------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/mt_cases.py:mt_of:231 @044c6464
def mt_of(meta):
    """``meta.mt`` (the MT declaration) or None (every task frozen before it)."""
    m = (meta or {}).get("mt")
    return m if isinstance(m, dict) and m else None


# from: kernel_workflow/layer/scripts/mt_cases.py:phases_of:237 @044c6464
def phases_of(meta):
    """The phases a task builds: ``meta.mt.phases``, else ``["decode"]``."""
    m = mt_of(meta)
    ph = [phase_of(p) for p in (m.get("phases") or [])] if m else []
    return ph or [DECODE]


# from: kernel_workflow/layer/scripts/mt_cases.py:is_mt:244 @044c6464
def is_mt(meta):
    m = meta or {}
    return mt_of(m) is not None or m.get("layer_harness") in HARNESSES


# from: kernel_workflow/layer/scripts/mt_cases.py:_ctx_lists:249 @044c6464
def _ctx_lists(v, what):
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, list) and x for x in v):
        raise CaseError(f"{what} {v!r} is not a list of context lists")
    return [[_int(c, f"{what} entry") for c in x] for x in v]


# from: kernel_workflow/layer/scripts/mt_cases.py:_verify_pairs:257 @044c6464
def _verify_pairs(v):
    """``verify_cases`` ``[[R, C], ..]`` -> ``[[R, C], ..]`` (ints, order kept); CaseError unless every entry is an
    ``[R >= 1, C >= 1]`` pair and the pairs are distinct."""
    if v in (None, []):
        return []
    if not isinstance(v, list) or not all(isinstance(x, (list, tuple)) and len(x) == 2 for x in v):
        raise CaseError(f"verify_cases {v!r} is not a list of [R, C] pairs")
    out = [[_int(r, "verify_cases R"), _int(c, "verify_cases C")] for r, c in v]
    if any(r < 1 or c < 1 for r, c in out):
        raise CaseError(f"verify_cases {out}: R >= 1 and C >= 1")
    if len({tuple(x) for x in out}) != len(out):
        raise CaseError(f"verify_cases {out}: a pair twice")
    return out


# from: kernel_workflow/layer/scripts/mt_cases.py:mt_meta:272 @044c6464 cut: + MKDRAFT mk.mt/2 (draft_mt_meta)
def mt_meta(spec):
    """``meta.mt`` from a freeze spec's MT keys (``ctx_mix``, ``phases``, ``q_per_req``, ``verify_num_reqs``,
    ``verify_cases``, ``verify_ctx_mix``, ``speculative``, ``verify_contexts``), or None when the spec has none of
    them (the meta then carries no ``mt`` key: byte-identical to before). ``verify_cases`` ``[[R, C], ..]``: the
    exact uniform verify cases (distinct pairs, in order; ``meta.mt.verify.cases``) instead of ``verify_num_reqs`` x
    the contexts; ``num_reqs`` is then their distinct R (a ``verify_num_reqs`` given with them must equal it) and
    ``verify_contexts`` is refused (the pairs carry their contexts). A verify Q is >= 2 (Q 1 is a decode step)."""
    s = spec or {}
    keys = ("ctx_mix", "phases", "q_per_req", "verify_num_reqs", "verify_ctx_mix", "speculative", "verify_contexts",
            "verify_cases")
    if any(k in s for k in DRAFT_SPEC_KEYS) or any(phase_of(p) in DRAFT_PHASES for p in (s.get("phases") or [])):
        return draft_mt_meta(s)
    if not any(k in s for k in keys):
        return None
    phases = [phase_of(p) for p in (s.get("phases") or [DECODE])]
    bad = [p for p in phases if p not in PHASES]
    if bad or len(set(phases)) != len(phases):
        raise CaseError(f"phases {s.get('phases')!r}: each of {PHASES} at most once")
    out = {"schema": SCHEMA, "phases": [p for p in PHASES if p in phases]}
    mix = _ctx_lists(s.get("ctx_mix"), "ctx_mix")
    if mix:
        if DECODE not in phases:
            raise CaseError("ctx_mix (decode cases) without the decode phase")
        out["ctx_mix"] = mix
    if VERIFY in phases:
        q = s.get("q_per_req")
        if q is None:
            raise CaseError("phase target_verify needs q_per_req (the framework's draft_token_num)")
        q = _int(q, "q_per_req")
        if q < 2:
            raise CaseError(f"q_per_req {q} < 2: a target_verify step checks Q >= 2 tokens per request (Q 1 is a "
                            "decode step; SGLang DSpark needs Q >= 2, an EAGLE / MTP chain has Q = num_steps + 1 >= 2)")
        spec_ = dict(s.get("speculative") or {})
        topk = _int(spec_.get("topk", VERIFY_TOPK), "speculative.topk")
        if topk != VERIFY_TOPK:
            raise CaseError(f"speculative topk {topk}: only chain verify (topk {VERIFY_TOPK}) is supported")
        if spec_.get("num_draft_tokens") is not None and _int(spec_["num_draft_tokens"], "num_draft_tokens") != q:
            raise CaseError(f"q_per_req {q} != speculative num_draft_tokens {spec_['num_draft_tokens']}")
        ragged = spec_.get("ragged", "static")
        if ragged not in RAGGED_MODES:
            raise CaseError(f"ragged verify mode {ragged!r}: only {RAGGED_MODES} (a static Q) is supported")
        nr = [_int(r, "verify_num_reqs entry") for r in (s.get("verify_num_reqs") or [])]
        vmix = _ctx_lists(s.get("verify_ctx_mix"), "verify_ctx_mix")
        vc = _verify_pairs(s.get("verify_cases"))
        if not nr and not vc and not vmix:
            raise CaseError("phase target_verify needs verify_num_reqs / verify_cases and/or verify_ctx_mix")
        if any(r < 1 for r in nr) or len(set(nr)) != len(nr):
            raise CaseError(f"verify_num_reqs {nr}: distinct positive request counts")
        if vc:
            rs = sorted({r for r, _ in vc})
            if nr and sorted(nr) != rs:
                raise CaseError(f"verify_num_reqs {nr} != the request counts {rs} of verify_cases")
            if s.get("verify_contexts"):
                raise CaseError("verify_contexts with verify_cases (each [R, C] pair carries its context)")
            nr = rs
        v = {"q_per_req": q, "num_reqs": nr}
        if vc:
            v["cases"] = vc
        if vmix:
            v["ctx_mix"] = vmix
        if s.get("verify_contexts"):
            v["context_buckets"] = [_int(c, "verify_contexts entry") for c in s["verify_contexts"]]
        v["algorithm"] = str(spec_.get("algorithm") or "")
        v["topk"] = topk
        v["ragged"] = ragged
        out["verify"] = v
    else:
        for k in ("q_per_req", "verify_num_reqs", "verify_ctx_mix", "verify_contexts", "verify_cases"):
            if s.get(k) not in (None, [], ""):
                raise CaseError(f"{k} without the target_verify phase")
    return out


# from: kernel_workflow/layer/scripts/mt_cases.py:deploy_grid:343 @044c6464 cut: + MKDRAFT draft phases
def deploy_grid(meta):
    """The deployed cases of a task, in manifest order: ``[{"phase", "R", "Q", "T", "ctx_list", "ctx", "mix",
    "sig"}]``. Old meta (no ``mt``): ``widths x context_buckets`` decode cases exactly as before (sig w{T}_ctx{C}).
    MT meta: the decode uniform grid (when decode is a phase), the decode mixes (``mt.ctx_mix``), then the verify
    grid (``verify.cases`` -- the exact ``[R, C]`` pairs, in order -- when present, else ``verify.num_reqs`` x its
    buckets; Q = ``verify.q_per_req``) and the verify mixes."""
    m = meta or {}
    mt = mt_of(m)
    buckets = [int(c) for c in m.get("context_buckets") or []]
    out = []

    def add(phase, R, Q, cl):
        out.append({"phase": phase, "R": int(R), "Q": int(Q), "T": int(R) * int(Q), "ctx_list": list(cl),
                    "ctx": max(cl), "mix": len(set(cl)) > 1, "sig": sig_for(phase, R, Q, cl)})

    phases = phases_of(m)
    if DECODE in phases:
        for w in m.get("widths") or []:
            for b in buckets:
                add(DECODE, int(w), 1, [b] * int(w))
        for cl in (mt or {}).get("ctx_mix") or []:
            add(DECODE, len(cl), 1, cl)
    v = (mt or {}).get("verify") if VERIFY in phases else None
    if v:
        Q = int(v["q_per_req"])
        if v.get("cases"):
            for R, C in v["cases"]:
                add(VERIFY, int(R), Q, [int(C)] * int(R))
        else:
            for R in v.get("num_reqs") or []:
                for b in v.get("context_buckets") or buckets:
                    add(VERIFY, int(R), Q, [int(b)] * int(R))
        for cl in v.get("ctx_mix") or []:
            add(VERIFY, len(cl), Q, cl)
    d = (mt or {}).get("draft") if set(phases) & set(DRAFT_PHASES) else None
    if d:
        for ph in DRAFT_PHASES:
            if ph not in phases:
                continue
            Q = int(d["q_per_req"]) if ph == DRAFT_EXTEND else 1
            if d.get("cases"):
                for R, C in d["cases"]:
                    add(ph, int(R), Q, [int(C)] * int(R))
            else:
                for R in d.get("num_reqs") or []:
                    for b in d.get("context_buckets") or buckets:
                        add(ph, int(R), Q, [int(b)] * int(R))
            for cl in d.get("ctx_mix") or []:
                add(ph, len(cl), Q, cl)
    return out


# from: kernel_workflow/layer/scripts/mt_cases.py:grid_widths:380 @044c6464
def grid_widths(meta, phase=None):
    """Sorted distinct T of the deployed cases (of one phase when given)."""
    return sorted({e["T"] for e in deploy_grid(meta) if phase is None or e["phase"] == phase_of(phase)})


# from: kernel_workflow/layer/scripts/mt_cases.py:support_cases:385 @044c6464 cut: + MKDRAFT draft phases
def support_cases(meta):
    """The ``(phase, T, Q)`` triples a task supports (handback support.json ``cases`` / the guard's admit set),
    sorted and distinct."""
    return [{"phase": p, "width": t, "q_per_req": q}
            for p, t, q in sorted({(e["phase"], e["T"], e["Q"]) for e in deploy_grid(meta)},
                                  key=lambda x: (ALL_PHASES.index(x[0]), x[1], x[2]))]


# from: kernel_workflow/layer/scripts/mt_cases.py:meta_problems:393 @044c6464 cut: + MKDRAFT draft phases
def meta_problems(meta):
    """Why ``meta.mt`` is not a valid MT declaration ([] = valid or absent)."""
    mt = mt_of(meta)
    if mt is None:
        return []
    if mt.get("schema") == SCHEMA_DRAFT or set(phases_of(meta)) & set(DRAFT_PHASES) or "draft" in mt:
        return draft_meta_problems(meta)
    out = []
    if mt.get("schema") != SCHEMA:
        out.append(f"meta.mt.schema {mt.get('schema')!r} != {SCHEMA!r}")
    try:
        spec = {"phases": mt.get("phases"), "ctx_mix": mt.get("ctx_mix")}
        v = mt.get("verify")
        if v:
            spec.update(q_per_req=v.get("q_per_req"), verify_num_reqs=v.get("num_reqs"),
                        verify_cases=v.get("cases"), verify_ctx_mix=v.get("ctx_mix"),
                        verify_contexts=v.get("context_buckets"),
                        speculative={"topk": v.get("topk", VERIFY_TOPK), "ragged": v.get("ragged", "static"),
                                     "algorithm": v.get("algorithm")})
        spec = {k: x for k, x in spec.items() if x is not None}
        mt_meta(spec)
        grid = deploy_grid(meta)
    except (CaseError, KeyError, TypeError) as exc:
        return out + [f"meta.mt: {exc}"]
    sigs = [e["sig"] for e in grid]
    dup = sorted({s for s in sigs if sigs.count(s) > 1})
    if dup:
        out.append(f"meta.mt: duplicate deployed cases {dup}")
    if VERIFY in phases_of(meta) and not mt.get("verify"):
        out.append("meta.mt: phase target_verify without a verify grid")
    if DECODE not in phases_of(meta):
        want = grid_widths(meta, VERIFY)
        if sorted(int(w) for w in (meta or {}).get("widths") or []) != want:
            out.append(f"meta.widths {meta.get('widths')} of a verify-only task != its verify widths {want}")
    return out



# ---------------------------------------------------------------------------------------------------------
# MKDRAFT: the drafter task (``meta.mt.schema`` mk.mt/2, phases draft_extend / draft_decode)
# ---------------------------------------------------------------------------------------------------------

# freeze-spec keys of a drafter task (any of them, or a draft phase in ``phases``, makes ``mt_meta`` a mk.mt/2 one)
DRAFT_SPEC_KEYS = ("draft_num_reqs", "draft_cases", "draft_ctx_mix", "draft_contexts", "draft_chain",
                   "draft_accept_patterns", "draft_seed")
DRAFT_ACCEPT_PATTERNS = ("all", "one")     # probe / reference cycles: every draft accepted / only the first one


# new: MKDRAFT (DRAFTER_DESIGN 1.3-1.4)
def is_draft_meta(meta):
    """True for a drafter task's meta (``meta.mt.schema`` mk.mt/2, or a draft phase declared)."""
    mt = mt_of(meta)
    return bool(mt) and (mt.get("schema") == SCHEMA_DRAFT or bool(set(phases_of(meta)) & set(DRAFT_PHASES)))


# new: MKDRAFT
def draft_mt_meta(spec):
    """``meta.mt`` (mk.mt/2) of a drafter task from a freeze spec: ``phases`` (a non-empty subset of DRAFT_PHASES;
    a target phase with them is refused: the drafter is a separate task), ``q_per_req`` (Q of a draft extend: the
    framework's num_draft_tokens, >= 2), ``draft_chain`` (draft decode steps a cycle, >= 1), ``draft_num_reqs`` /
    ``draft_cases`` ``[[R, C], ..]`` / ``draft_ctx_mix`` / ``draft_contexts`` (as the verify keys), ``draft_accept_patterns``
    (subset of DRAFT_ACCEPT_PATTERNS, default both), ``draft_seed`` ``{"reuse": bool, "width": int | None}``
    (required; width required when reuse), ``speculative`` (``algorithm``, ``topk`` 1, ``ragged`` static,
    ``num_draft_tokens`` == q_per_req when given). CaseError on anything else (fail closed)."""
    s = spec or {}
    raw = s.get("phases") or []
    phases = [phase_of(p) for p in raw]
    tgt = [p for p in phases if p not in DRAFT_PHASES]
    if tgt:
        raise CaseError(f"phases {raw!r}: {tgt} with {list(DRAFT_PHASES)}: the drafter is a separate task "
                        "(a target task never declares a draft phase, a drafter task never a target one)")
    if not phases or len(set(phases)) != len(phases):
        raise CaseError(f"phases {raw!r}: a drafter task declares each of {DRAFT_PHASES} at most once (and at least one)")
    for k in ("ctx_mix", "verify_num_reqs", "verify_cases", "verify_ctx_mix", "verify_contexts"):
        if s.get(k) not in (None, [], ""):
            raise CaseError(f"{k} in a drafter task (target-task key; use the draft_* keys)")
    q = s.get("q_per_req")
    if q is None:
        raise CaseError("a drafter task needs q_per_req (the framework's num_draft_tokens: rows a request in draft_extend)")
    q = _int(q, "q_per_req")
    if q < 2:
        raise CaseError(f"q_per_req {q} < 2: a draft_extend step has Q >= 2 rows a request")
    chain = s.get("draft_chain")
    if chain is None:
        raise CaseError("a drafter task needs draft_chain (draft_decode steps a cycle, from the framework)")
    chain = _int(chain, "draft_chain")
    if chain < 1:
        raise CaseError(f"draft_chain {chain} < 1")
    spec_ = dict(s.get("speculative") or {})
    topk = _int(spec_.get("topk", DRAFT_TOPK), "speculative.topk")
    if topk != DRAFT_TOPK:
        raise CaseError(f"speculative topk {topk}: only chain drafts (topk {DRAFT_TOPK}) are supported")
    if spec_.get("num_draft_tokens") is not None and _int(spec_["num_draft_tokens"], "num_draft_tokens") != q:
        raise CaseError(f"q_per_req {q} != speculative num_draft_tokens {spec_['num_draft_tokens']}")
    ragged = spec_.get("ragged", "static")
    if ragged not in RAGGED_MODES:
        raise CaseError(f"ragged mode {ragged!r}: only {RAGGED_MODES} (a static Q) is supported")
    nr = [_int(r, "draft_num_reqs entry") for r in (s.get("draft_num_reqs") or [])]
    dmix = _ctx_lists(s.get("draft_ctx_mix"), "draft_ctx_mix")
    dc = _verify_pairs(s.get("draft_cases"))
    if not nr and not dc and not dmix:
        raise CaseError("a drafter task needs draft_num_reqs / draft_cases and/or draft_ctx_mix")
    if any(r < 1 for r in nr) or len(set(nr)) != len(nr):
        raise CaseError(f"draft_num_reqs {nr}: distinct positive request counts")
    if dc:
        rs = sorted({r for r, _ in dc})
        if nr and sorted(nr) != rs:
            raise CaseError(f"draft_num_reqs {nr} != the request counts {rs} of draft_cases")
        if s.get("draft_contexts"):
            raise CaseError("draft_contexts with draft_cases (each [R, C] pair carries its context)")
        nr = rs
    pats = s.get("draft_accept_patterns")
    pats = list(DRAFT_ACCEPT_PATTERNS) if pats is None else list(pats)
    if not pats or any(p not in DRAFT_ACCEPT_PATTERNS for p in pats) or len(set(pats)) != len(pats):
        raise CaseError(f"draft_accept_patterns {pats!r}: a non-empty subset of {DRAFT_ACCEPT_PATTERNS}")
    seed = s.get("draft_seed")
    if not isinstance(seed, dict) or not isinstance(seed.get("reuse"), bool):
        raise CaseError("draft_seed {'reuse': bool, 'width': int | None} is required (read from the framework: "
                        "facts.draft.seed)")
    width = seed.get("width")
    if seed["reuse"]:
        width = _int(width, "draft_seed.width")
        if width < 1:
            raise CaseError(f"draft_seed.width {width} < 1")
    elif width is not None:
        raise CaseError("draft_seed.width without seed reuse")
    d = {"algorithm": str(spec_.get("algorithm") or ""), "q_per_req": q, "chain": chain, "topk": topk,
         "ragged": ragged, "num_reqs": nr}
    if dc:
        d["cases"] = dc
    if dmix:
        d["ctx_mix"] = dmix
    if s.get("draft_contexts"):
        d["context_buckets"] = [_int(c, "draft_contexts entry") for c in s["draft_contexts"]]
    d["accept_patterns"] = [p for p in DRAFT_ACCEPT_PATTERNS if p in pats]
    d["seed"] = {"reuse": seed["reuse"], "width": width}
    return {"schema": SCHEMA_DRAFT, "phases": [p for p in DRAFT_PHASES if p in phases], "draft": d}


# new: MKDRAFT
def draft_meta_problems(meta):
    """Why a drafter task's ``meta.mt`` (mk.mt/2) is not valid ([] = valid): the schema, the declaration re-derived
    through ``draft_mt_meta``, distinct deployed cases, ``meta.widths`` == its draft widths, no target key."""
    mt = mt_of(meta) or {}
    out = []
    if mt.get("schema") != SCHEMA_DRAFT:
        out.append(f"meta.mt.schema {mt.get('schema')!r} != {SCHEMA_DRAFT!r} (a task declaring a draft phase)")
    for k in ("verify", "ctx_mix"):
        if mt.get(k):
            out.append(f"meta.mt.{k} in a drafter task: the drafter is a separate task")
    d = mt.get("draft")
    if not isinstance(d, dict):
        return out + ["meta.mt: a drafter task without meta.mt.draft"]
    try:
        spec = {"phases": mt.get("phases"), "q_per_req": d.get("q_per_req"), "draft_chain": d.get("chain"),
                "draft_num_reqs": d.get("num_reqs"), "draft_cases": d.get("cases"), "draft_ctx_mix": d.get("ctx_mix"),
                "draft_contexts": d.get("context_buckets"), "draft_accept_patterns": d.get("accept_patterns"),
                "draft_seed": d.get("seed"),
                "speculative": {"topk": d.get("topk", DRAFT_TOPK), "ragged": d.get("ragged", "static"),
                                "algorithm": d.get("algorithm")}}
        spec = {k: x for k, x in spec.items() if x is not None}
        spec.setdefault("phases", [])
        draft_mt_meta(spec)
        grid = deploy_grid(meta)
    except (CaseError, KeyError, TypeError) as exc:
        return out + [f"meta.mt: {exc}"]
    if not grid:
        out.append("meta.mt: a drafter task with no deployed case")
    sigs = [e["sig"] for e in grid]
    dup = sorted({s for s in sigs if sigs.count(s) > 1})
    if dup:
        out.append(f"meta.mt: duplicate deployed cases {dup}")
    want = sorted({e["T"] for e in grid})
    if sorted(int(w) for w in (meta or {}).get("widths") or []) != want:
        out.append(f"meta.widths {(meta or {}).get('widths')} of a drafter task != its draft widths {want}")
    return out


# new: MKDRAFT (DRAFTER_DESIGN 1.4 draft_step_layout; the extend rows rule is a framework fact, not assumed)
EXTEND_ROWS_RULES = ("verify_rows",)


# new: MKDRAFT
def draft_step_layout(ctx_list, Q, chain, cycle_prefix, accept, rule="verify_rows"):
    """The sub-steps of ONE draft cycle (pure). ``cycle_prefix`` P_r: tokens request r holds in the DRAFT KV before
    the cycle's draft extend; ``accept`` a_r (1 <= a_r <= Q): tokens of the extend's Q rows that the framework keeps
    (the row whose output seeds the chain is row a_r - 1, ``select`` below). ``rule`` (facts.draft.extend_rows_rule):
    ``verify_rows`` -- the extend holds the Q rows of the target verify step it follows, positions P_r .. P_r+Q-1,
    written to the draft KV in sequence order (rejected rows included: a later cycle overwrites them).
    Draft decode sub-step j = 1..chain: one row a request at position P_r + a_r - 1 + j. The next cycle starts at
    P_r + a_r. ``seq_lens`` of each sub-step: prefix + its rows (``prefix_plus_q``; a framework that passes the prefix
    adds them in its backend -- facts.draft.seq_lens_semantics, per phase: ``draft_seq_lens``)."""
    if rule not in EXTEND_ROWS_RULES:
        raise CaseError(f"extend rows rule {rule!r}: one of {EXTEND_ROWS_RULES} (read from the framework)")
    Q, chain = int(Q), int(chain)
    pre = [int(p) for p in cycle_prefix]
    acc = [int(a) for a in accept]
    if Q < 2 or chain < 1 or len(acc) != len(pre) or any(not 1 <= a <= Q for a in acc) or min(pre or [0]) < 1:
        raise CaseError(f"draft cycle: Q {Q}, chain {chain}, prefix {pre}, accept {acc}")
    subs = [{"phase": DRAFT_EXTEND, "R": len(pre), "Q": Q, "T": len(pre) * Q, "prefix": pre,
             "positions": [p + j for p in pre for j in range(Q)], "seq_lens": [p + Q for p in pre],
             "row_req": [i // Q for i in range(len(pre) * Q)], "select": [r * Q + a - 1 for r, a in enumerate(acc)],
             "query_start_loc": [i * Q for i in range(len(pre) + 1)]}]
    for j in range(1, chain + 1):
        pos = [p + a - 1 + j for p, a in zip(pre, acc)]
        subs.append({"phase": DRAFT_DECODE, "R": len(pre), "Q": 1, "T": len(pre), "step": j, "prefix": pos,
                     "positions": pos, "seq_lens": [x + 1 for x in pos], "row_req": list(range(len(pre))),
                     "select": list(range(len(pre))), "query_start_loc": list(range(len(pre) + 1))})
    return {"subs": subs, "next_prefix": [p + a for p, a in zip(pre, acc)]}


# new: MKDRAFT5-1 (MKDRAFT4-4) -- the seq_lens a draft step carries, per phase (facts.draft.seq_lens_semantics)
# prefix_plus_q: seq_lens[r] = the last position of request r's rows + 1 (the prefix + the step's own rows);
# prefix_excl_q: seq_lens[r] = the first position of request r's rows (the prefix only);
# chain_base (draft_decode only): seq_lens[r] = position - j + 1 for chain step j (1..chain) -- the decode step j of a
#   cycle sits at P_r + a_r - 1 + j (draft_step_layout), so this is P_r + a_r, constant along the chain (SGLang ca4).
CHAIN_BASE = "chain_base"
DRAFT_SEQ_LENS_RULES = {DRAFT_EXTEND: ("prefix_plus_q", "prefix_excl_q"),
                        DRAFT_DECODE: ("prefix_plus_q", "prefix_excl_q", CHAIN_BASE)}
DRAFT_SEQ_LENS_LEGACY = ("prefix_plus_q", "prefix_excl_q")     # a single value = that rule on both phases


# new: MKDRAFT5-1
def draft_seq_lens_rules(value):
    """``{draft_extend: rule, draft_decode: rule}`` of a ``facts.draft.seq_lens_semantics`` value: the per-phase
    record (exactly the two draft phases, each a rule of ``DRAFT_SEQ_LENS_RULES[phase]``), or a legacy single value
    of ``DRAFT_SEQ_LENS_LEGACY`` = that rule on both phases (checked as strictly). CaseError otherwise."""
    if isinstance(value, str) and value in DRAFT_SEQ_LENS_LEGACY:
        return {ph: value for ph in DRAFT_PHASES}
    if not isinstance(value, dict) or set(value) != set(DRAFT_PHASES):
        raise CaseError(f"seq_lens_semantics {value!r}: a {{{', '.join(DRAFT_PHASES)}}} record (or one of "
                        f"{list(DRAFT_SEQ_LENS_LEGACY)} for both phases)")
    for ph in DRAFT_PHASES:
        if value[ph] not in DRAFT_SEQ_LENS_RULES[ph]:
            raise CaseError(f"seq_lens_semantics.{ph} {value[ph]!r}: one of {list(DRAFT_SEQ_LENS_RULES[ph])}")
    return {ph: value[ph] for ph in DRAFT_PHASES}


# new: MKDRAFT5-1
def draft_seq_lens(phase, rule, positions, R, chain_step=None):
    """The seq_lens a draft step of ``R`` requests (rows request-major, ``positions`` one per row: R x Q rows for a
    draft_extend, R for a draft_decode) carries under ``rule`` (``DRAFT_SEQ_LENS_RULES``); ``chain_step`` j (1..) of a
    draft_decode is needed by ``chain_base`` (position - j + 1). CaseError when the rule does not apply."""
    if phase not in DRAFT_SEQ_LENS_RULES or rule not in DRAFT_SEQ_LENS_RULES[phase]:
        raise CaseError(f"seq_lens rule {rule!r} for phase {phase!r}: one of {list(DRAFT_SEQ_LENS_RULES.get(phase, ()))}")
    pos = [int(p) for p in positions]
    R = int(R)
    if R < 1 or not pos or len(pos) % R or (phase == DRAFT_DECODE and len(pos) != R):
        raise CaseError(f"{phase} step: {len(pos)} positions for {R} requests")
    q = len(pos) // R
    rows = [pos[r * q:(r + 1) * q] for r in range(R)]
    if rule == "prefix_plus_q":
        return [rw[-1] + 1 for rw in rows]
    if rule == "prefix_excl_q":
        return [rw[0] for rw in rows]
    if isinstance(chain_step, bool) or not isinstance(chain_step, int) or chain_step < 1:
        raise CaseError(f"{CHAIN_BASE}: draft_decode chain step {chain_step!r} (1.. : the step's index in its chain)")
    return [rw[0] - chain_step + 1 for rw in rows]


# new: MKDRAFT
def accept_of(pattern, R, Q):
    """The per-request accept counts a_r of an accept pattern (``all``: Q; ``one``: 1)."""
    if pattern == "all":
        return [int(Q)] * int(R)
    if pattern == "one":
        return [1] * int(R)
    raise CaseError(f"accept pattern {pattern!r}: one of {DRAFT_ACCEPT_PATTERNS}")

# ---------------------------------------------------------------------------------------------------------
# speculative settings of a deployment (serve flags)
# ---------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/mt_cases.py:_flag_values:432 @044c6464
def _flag_values(flags):
    toks = []
    for f in flags or []:
        f = str(f)
        # "--a x --b y" as one string (a serve_flags entry) is split; a lone value (e.g. a JSON config) is kept whole
        toks += shlex.split(f) if f.startswith("--") and " --" in f else f.split(" ", 1) if f.startswith("--") and "=" not in f else [f]
    out = {}
    for i, t in enumerate(toks):
        if t.startswith("--"):
            k, _, v = t[2:].partition("=")
            if not v and i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                v = toks[i + 1]
            out[k.replace("_", "-")] = v
    return out


# SGLang algorithms whose server-arg hook (speculative_hook._handle_eagle_family, SGLang 5d9c / ca4) forces
# num_draft_tokens = num_steps + 1 when topk == 1 (NEXTN aliases EAGLE). FROZEN_KV_MTP has its own hook that
# keeps an explicit --speculative-num-draft-tokens; its chain is num_steps + 1 only when that is not given.
SPEC_EAGLE_FORCED = ("EAGLE", "EAGLE3", "NEXTN", "STANDALONE")
SPEC_CHAIN = SPEC_EAGLE_FORCED + ("FROZEN_KV_MTP",)


# from: kernel_workflow/layer/scripts/mt_cases.py:speculative_of:455 @044c6464
def speculative_of(serve_flags, env=None):
    """The deployment's speculative verify settings from its serve flags (+ env): ``{"algorithm",
    "num_draft_tokens" (Q, None when the flags alone do not fix it: pass --q-per-req), "topk", "ragged",
    "source": [...]}`` or None when the flags enable no speculative decoding. Q resolves as SGLang's
    ``arg_groups/speculative_hook.py`` (5d9c / ca4) does per algorithm:

    - EAGLE / EAGLE3 / NEXTN / STANDALONE (``_handle_eagle_family``): with topk 1 the server always runs
      ``--speculative-num-steps`` + 1 -- an explicit ``--speculative-num-draft-tokens`` that differs is overridden
      (SGLang warns and adjusts), so Q is num_steps + 1 and ``source`` records the override. Without num-steps
      SGLang auto-chooses steps / topk / tokens (Q None unless num-draft-tokens is given); topk > 1: the explicit
      num-draft-tokens.
    - FROZEN_KV_MTP (``_handle_frozen_kv_mtp``): an explicit num-draft-tokens as given, else num-steps + 1.
    - DSPARK (``_handle_dspark``): ``--speculative-dspark-block-size`` (gamma) + 1; an explicit num-draft-tokens
      must equal it (SGLang raises: CaseError); num-draft-tokens alone is used as given; neither: None (gamma
      comes from the draft checkpoint or DEFAULT_DSPARK_GAMMA). num-steps never sets Q.
    - DFLASH (``_handle_dflash``): ``--speculative-dflash-block-size`` == Q; an explicit num-draft-tokens must equal
      it (CaseError); neither: None (the draft config's block size or 16).
    - any other algorithm: an explicit num-draft-tokens, else None.
    - vLLM: ``--speculative-config`` JSON ``num_speculative_tokens`` + 1.

    ``--speculative-eagle-topk`` defaults to 1. A NEXTN / EAGLE served with a Gemma4 assistant draft is promoted to
    FROZEN_KV_MTP by SGLang (from the draft checkpoint, not visible in the flags): give consistent flags there."""
    f = _flag_values(serve_flags)
    src = []
    algo = f.get("speculative-algorithm")
    q = None
    if f.get("speculative-config"):
        try:
            cfg = json.loads(f["speculative-config"])
        except ValueError as exc:
            raise CaseError(f"--speculative-config is not JSON: {exc}")
        n = cfg.get("num_speculative_tokens")
        if n is not None:
            q = _int(n, "num_speculative_tokens") + 1
            src.append(f"--speculative-config num_speculative_tokens {n} + 1")
        algo = algo or str(cfg.get("method") or "")
    if not algo and q is None:
        return None
    A = str(algo or "").upper()
    topk = _int(f.get("speculative-eagle-topk") or 1, "eagle-topk")
    ndt = (_int(f["speculative-num-draft-tokens"], "num-draft-tokens")
           if f.get("speculative-num-draft-tokens") else None)
    steps = _int(f["speculative-num-steps"], "num-steps") if f.get("speculative-num-steps") else None
    cands = []
    if A in SPEC_EAGLE_FORCED and topk == 1 and steps is not None:
        note = "--speculative-num-steps + 1 (chain)"
        if ndt is not None and ndt != steps + 1:
            note += (f"; --speculative-num-draft-tokens {ndt} is overridden (SGLang _handle_eagle_family sets "
                     "num_draft_tokens = num_steps + 1 at topk 1)")
        cands.append((steps + 1, note))
    elif A == "DSPARK":
        if f.get("speculative-dspark-block-size"):
            cands.append((_int(f["speculative-dspark-block-size"], "dspark-block-size") + 1,
                          "--speculative-dspark-block-size + 1"))
        if ndt is not None:
            cands.append((ndt, "--speculative-num-draft-tokens"))
    elif A == "DFLASH":
        if f.get("speculative-dflash-block-size"):
            cands.append((_int(f["speculative-dflash-block-size"], "dflash-block-size"),
                          "--speculative-dflash-block-size"))
        if ndt is not None:
            cands.append((ndt, "--speculative-num-draft-tokens"))
    else:
        if ndt is not None:
            cands.append((ndt, "--speculative-num-draft-tokens"))
        elif A in SPEC_CHAIN and steps is not None:
            cands.append((steps + 1, "--speculative-num-steps + 1 (chain)"))
    if q is not None:
        cands.append((q, src[-1]))
    qs = sorted({c[0] for c in cands})
    if len(qs) > 1:
        raise CaseError(f"speculative flags disagree on the tokens per request: {cands}")
    ragged = str((env or {}).get("SGLANG_RAGGED_VERIFY_MODE") or "static").lower()
    return {"algorithm": str(algo or ""), "num_draft_tokens": qs[0] if qs else None, "topk": topk,
            "ragged": "static" if ragged in ("", "static", "off", "0", "none") else ragged,
            "source": [c[1] for c in cands]}


# ---------------------------------------------------------------------------------------------------------
# files: vendoring / identity
# ---------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/mt_cases.py:present_files:537 @044c6464
def present_files(src_dir=None):
    """The ``FILES`` that exist in ``src_dir`` (default: this scripts dir)."""
    d = src_dir or HERE
    return tuple(f for f in FILES if os.path.isfile(os.path.join(d, f)))


# from: kernel_workflow/layer/scripts/mt_cases.py:files_for:543 @044c6464
def files_for(meta, task=None):
    """The MT files a task vendors / pins / byte-checks. A task that holds MT files: exactly those (what it was frozen
    with -- an MT file added to the tree later, e.g. a phase-B shim, does not make an earlier MT task fail its
    byte check). Otherwise, when the meta declares MT (``meta.mt`` or an MT ``layer_harness``): the ``FILES`` present
    in this tree (what scaffolding vendors; a declared task missing them fails its checks). ``()`` for every other
    task -- every task frozen before MT keeps its pins, checks and builds unchanged."""
    m = meta or {}
    held = tuple(f for f in FILES if task and os.path.isfile(os.path.join(task, f)))
    if held:
        return held
    if is_mt(m):
        return present_files()
    return ()


# from: kernel_workflow/layer/scripts/mt_cases.py:_sha_file:558 @044c6464
def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# from: kernel_workflow/layer/scripts/mt_cases.py:identity:566 @044c6464
def identity(src_dir=None, files=None):
    """``manifest.generator.mt``: the MT version and the sha256 of its files (the manifest's sha is in synth_ref's
    cache key, so a change of an MT file changes the reference key)."""
    d = src_dir or HERE
    names = tuple(files) if files is not None else present_files(d)
    return {"version": VERSION, "files": {f: _sha_file(os.path.join(d, f)) for f in names
                                          if os.path.isfile(os.path.join(d, f))}}


# from: kernel_workflow/layer/scripts/mt_cases.py:identity_problems:575 @044c6464 cut: the MT method files live in <task>/hooks/ (D-1), else the task root
def identity_problems(task, man):
    """Why the task's MT files are not the ones its manifest was generated with ([] = same, or not an MT manifest)."""
    g = ((man or {}).get("generator") or {}).get("mt")
    if not g:
        return []
    out = []
    if g.get("version") != VERSION:
        out.append(f"manifest generator.mt.version {g.get('version')!r} != {VERSION!r}")
    for f, h in sorted((g.get("files") or {}).items()):
        p = os.path.join(task, "hooks", f)
        if not os.path.isfile(p):
            p = os.path.join(task, f)
        if not os.path.isfile(p):
            out.append(f"generator.mt file {f} is not in the task")
        elif _sha_file(p) != h:
            out.append(f"{f} differs from the one the manifest was generated with")
    return out


# ---------------------------------------------------------------------------------------------------------
# reference index (``ref["mk_cases"]``)
# ---------------------------------------------------------------------------------------------------------


# from: kernel_workflow/layer/scripts/mt_cases.py:ref_index_problems:603 @044c6464
def ref_index_problems(ref, man):
    """Why ``ref["mk_cases"]`` does not index the manifest's cases ([] = it does): one entry per (case, seed) in
    reference order, contiguous steps covering ``ref["steps"]``, each step's recorded rows == the case's."""
    idx = (ref or {}).get(REF_KEY)
    if not isinstance(idx, list):
        return [f"the reference has no {REF_KEY} index (not made by the MT generator)"]
    seed0 = int((man or {}).get("seed", 0))     # prefix_live.manifest_cases: a case without seeds uses the manifest's
    want = [(c["sig"], int(s)) for c in (man or {}).get("layer_cases") or [] for s in (c.get("seeds") or [seed0])]
    got = [(e.get("sig"), int(e.get("seed", -1))) for e in idx]
    if got != want:
        return [f"{REF_KEY} cases {got[:4]}... != the manifest's {want[:4]}..."]
    out, k = [], 0
    for e in idx:
        if int(e["first_step"]) != k:
            out.append(f"{REF_KEY} {e['sig']} seed {e['seed']}: first_step {e['first_step']} != {k}")
        k = int(e["first_step"]) + int(e["steps"])
    if k != len((ref or {}).get("steps") or []):
        out.append(f"{REF_KEY} covers {k} steps, the reference has {len(ref.get('steps') or [])}")
    return out
