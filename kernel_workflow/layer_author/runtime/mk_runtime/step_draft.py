# new: MKDRAFT2 -- the drafter's step module. ``step.py`` stays byte-identical (every vendored kernel_src of an existing
# task carries it, direct_gate compares it); this module = that step.py + the drafter modes / routing / DraftGate
# (MKDRAFT-4), and is listed in RUNTIME_OPTIONAL (an older kernel_src without it stays valid). A drafter adapter
# imports ``mk_runtime.step_draft``; a target adapter keeps importing ``mk_runtime.step`` (unchanged behaviour). For
# decode / target_verify views and case lists this module answers exactly as step.py does (tests/test_step_draft.py).
"""The (phase, T, R, Q) of one framework call, and whether a kernel supports it (multi-token / multi-batch steps).

Framework-neutral: this module never reads a framework object. The adapter turns the framework's batch metadata
into a STEP VIEW (``mk.step_view/1``, a plain dict) with a reader it owns -- a copy of a version-labelled example in
``knowledge/framework_views/<framework>_<version>/step_view.py`` adapted to the installed framework
(``skills/layer-direct/references/step_view.md``) -- and this module classifies the view. A new framework version
changes the reader, never this file.

A layer task frozen with ``(phase, T, Q)`` cases (``mt_cases.support_cases``; handback ``support.json`` ``cases``)
supports decode steps (Q 1, T = R) and, when it declares them, speculative ``target_verify`` steps (Q tokens per
request, T = R x Q rows, chain verify only: topk 1, a static Q). The adapter decides PER CALL, before anything else
(before ``guard.admit``, before a desc shim's ``describe`` / ``guard.relayout``: a verify T handed to ``relayout``
would make the layer native for good)::

    from mk_runtime import step as mk_step
    from mk_step_view import view_of               # kernel_src/mk_step_view.py: the adapted reader

    MK_CASES = (("decode", 1, 1), ("decode", 4, 1), ("target_verify", 3, 3), ("target_verify", 12, 3))

    view = view_of(forward_batch)                  # SGLang ForwardBatch / vLLM attention metadata -> mk.step_view/1
    if mk_step.draft_step(view): return super().forward(...)          # a draft-model step: native
    st = mk_step.step_of(view)
    ok, why = mk_step.admit(MK_CASES, st)
    if not ok:
        mk_step.skip_once(self, st, why)           # one "[mk_step]" line per (layer, step shape); never a refusal
        return super().forward(...)                # native
    ... launch the kernel entry for mk_step.key(st) ...

Everything here reads plain python values: no host sync, no allocation, no torch / framework import -- safe inside
CUDA / HIP graph capture and identical on every TP rank. A step the kernel was not frozen, built and checked for is
refused (native), never run as something else; anything that is not a step view is refused too (fail closed).

``mk.step_view/1`` (the reader fills what it can; ``check_view`` lists schema problems):

- ``mode``: ``decode`` | ``target_verify`` | any other mode name (prefill, extend, idle, unknown ...: refused by admit)
- ``T`` / ``R`` / ``Q``: token rows of the call, requests, tokens per request (int or None when unknown; Q of a
  decode step is 1)
- ``problem``: the reader's reason this call is NOT a supported kind of step (a draft-model forward, a tree / not
  positively chain verify, a ragged / per-request Q verify, inconsistent counts, a field the reader could not read),
  or None. A reader that cannot read a field it needs says so here -- it never guesses.
- ``draft``: the reason the call is a draft-model DECODE forward (also in ``problem``), else None
- ``topk``, ``ragged``, ``source``: informational (``source`` names the reader, e.g. ``sglang`` / ``vllm``)

The neutral rules applied on top of the reader (a reader cannot admit an inconsistent step): decode needs T = R and
Q 1; target_verify needs Q >= 1 and T = R x Q; T and R must be known.

``admit(cases, step)`` takes the supported triples as ``(phase, T, Q)`` tuples, ``support.json`` ``cases`` dicts
(``{"phase", "width", "q_per_req"}``) or plain ints (decode widths: an adapter's old ``WIDTHS``).

Drafter tasks (MKDRAFT-4, DRAFTER_DESIGN 5): a DRAFTER task (the draft model's entry + its decoder layer, frozen as a
separate task) has its own ``MK_CASES`` of ``draft_extend`` (``(draft_extend, R x Q, Q)``, Q the frozen draft tokens
per request, Q >= 2) and ``draft_decode`` (``(draft_decode, R, 1)``) triples, never mixed with decode /
target_verify ones. Its adapter's reader (a version-labelled drafter example) emits the view modes ``draft_extend`` /
``draft_decode`` and the key ``drafter`` (non-empty: the reader's positive evidence that the call is a chain draft
step of the draft model); a draft mode without that evidence is refused (a target reader may name a framework mode
``draft_extend`` that is not this step). Against a target ``MK_CASES`` (no draft phase) every draft view is refused
exactly as before ("phase ... (only decode / target_verify steps were frozen and checked)"); against a drafter
``MK_CASES`` every decode / target_verify view is refused. ``key`` / ``tag``: ``(phase, T, Q)`` /
``_de_q{Q}`` / ``_dd``. ``draft_route`` applies the per-call routing rules (R in the frozen set, T, the reused seed,
sampling) and ``DraftGate`` the per-owner state: the attention backend once per mode, the first call of each
``(phase, T, Q)`` eager (a first call under graph capture is refused for good and logged as
``[mk_step] {"event": "skipped", "reason": "first draft call under graph capture", ...}``), then the adapter's
``mk_runtime.guard.admit`` (owner = the draft model instance, its own kernel_src) and one runtime slot / epoch per
``(phase, T, Q)``.
"""

from __future__ import annotations

import sys

DECODE, VERIFY = "decode", "target_verify"
PHASES = (DECODE, VERIFY)
# MKDRAFT-4: the phases of a drafter task (its own MK_CASES; never mixed with PHASES)
DRAFT_EXTEND, DRAFT_DECODE = "draft_extend", "draft_decode"
DRAFT_PHASES = (DRAFT_EXTEND, DRAFT_DECODE)
ALL_PHASES = PHASES + DRAFT_PHASES
CAPTURE_FIRST = "first draft call under graph capture"
SEED_DTYPE = "int32"
CHAIN_TOPK = 1
LOG_TAG = "[mk_step]"
_SKIPPED = set()        # (id(owner), key) already logged by skip_once


class Step(tuple):
    """``(phase, T, R, Q)`` of one call (unpacks and compares as that 4-tuple) + ``problem``: why the call's shape is
    not a supported kind of step even before the case list is consulted (tree / ragged verify, T != R x Q, ...), or
    None. ``topk`` / ``ragged`` / ``source`` are informational."""

    def __new__(cls, phase, T, R, Q, problem=None, topk=CHAIN_TOPK, ragged=False, source="", drafter=None):
        self = tuple.__new__(cls, (phase, T, R, Q))
        self.problem, self.topk, self.ragged, self.source = problem, topk, ragged, source
        self.drafter = drafter      # MKDRAFT-4: a drafter reader's evidence (draft modes only), else None
        return self

    phase = property(lambda s: s[0])
    T = property(lambda s: s[1])
    R = property(lambda s: s[2])
    Q = property(lambda s: s[3])

    def __repr__(self):
        extra = f", problem={self.problem!r}" if self.problem else ""
        return f"Step(phase={self[0]!r}, T={self[1]}, R={self[2]}, Q={self[3]}{extra})"


VIEW_SCHEMA = "mk.step_view/1"
VIEW_KEYS = ("mode", "T", "R", "Q", "problem", "draft", "topk", "ragged", "source", "drafter")
NOT_A_VIEW = ("not a step view (mk.step_view/1): read the framework's batch metadata with the adapter's step view "
              "reader first (layer-direct references/step_view.md)")


def _int(v):
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def is_view(obj):
    """True for a ``mk.step_view/1`` dict (it has a ``mode``)."""
    return isinstance(obj, dict) and isinstance(obj.get("mode"), str)


def check_view(view):
    """Schema problems of a step view (for a reader's own tests; ``step_of`` refuses what it cannot classify)."""
    if not isinstance(view, dict):
        return [f"step view is {type(view).__name__}, not a dict"]
    out = [f"step view: unknown key {k!r}" for k in view if k not in VIEW_KEYS]
    if not isinstance(view.get("mode"), str) or not view.get("mode"):
        out.append("step view: mode must be a non-empty string")
    for k in ("T", "R", "Q", "topk"):
        v = view.get(k)
        if v is not None and _int(v) is None:
            out.append(f"step view: {k} must be an int or None, not {v!r}")
    for k in ("problem", "draft", "source"):
        v = view.get(k)
        if v is not None and not isinstance(v, str):
            out.append(f"step view: {k} must be a string or None")
    if view.get("draft") and not view.get("problem"):
        out.append("step view: a draft step must also carry a problem (it is refused)")
    if "drafter" in view:       # MKDRAFT-4: only a drafter reader writes it, only on a draft mode
        v = view["drafter"]
        if v is not None and not isinstance(v, str):
            out.append("step view: drafter must be a string or None")
        elif v and view.get("mode") not in DRAFT_PHASES:
            out.append(f"step view: drafter evidence on mode {view.get('mode')!r} (only {' / '.join(DRAFT_PHASES)})")
    return out


def draft_step(view):
    """Why a DECODE step view is a draft-model step (``view["draft"]``), else None (plain / target decode, any other
    mode, anything that is not a step view)."""
    if not is_view(view) or view.get("mode") != DECODE:
        return None
    return view.get("draft") or None


def step_of(view):
    """``Step`` (``(phase, T, R, Q)`` + ``problem``) of a ``mk.step_view/1`` dict (module doc). Anything else --
    a framework object handed in directly, None -- is ``Step("unknown", ...)`` with a problem (admit refuses it)."""
    if not is_view(view):
        return Step("unknown", None, None, None, NOT_A_VIEW, source="")
    bad = check_view(view)
    phase = view["mode"]
    T, R, Q = _int(view.get("T")), _int(view.get("R")), _int(view.get("Q"))
    topk = view.get("topk", CHAIN_TOPK)
    ragged = view.get("ragged") or False
    src = str(view.get("source") or "")
    if bad:
        return Step(phase, T, R, Q, "; ".join(bad), topk, ragged, src)
    if view.get("problem"):
        return Step(phase, T, R, Q, view["problem"], topk, ragged, src)
    if phase == DECODE:
        Q = 1 if Q is None else Q
        if T is None or R is None:
            return Step(DECODE, T, R, Q, "decode step without token rows / requests", topk, ragged, src)
        if Q != 1:
            return Step(DECODE, T, R, Q, f"decode step with {Q} tokens per request", topk, ragged, src)
        if T != R:
            return Step(DECODE, T, R, 1, f"decode batch with {T} token rows for {R} requests", topk, ragged, src)
        return Step(DECODE, T, R, 1, None, topk, ragged, src)
    if phase == VERIFY:
        if Q is None or Q < 1:
            return Step(VERIFY, T, R, Q, "target_verify step has no tokens per request", topk, ragged, src)
        if T is None or R is None:
            return Step(VERIFY, T, R, Q, "target_verify step without token rows / requests", topk, ragged, src)
        if T != R * Q:
            return Step(VERIFY, T, R, Q, f"target_verify T {T} != R {R} x Q {Q}", topk, ragged, src)
        return Step(VERIFY, T, R, Q, None, topk, ragged, src)
    if phase in DRAFT_PHASES:   # MKDRAFT-4: the shape rules are admit's, against a drafter case list (module doc)
        return Step(phase, T, R, Q, None, topk, ragged, src, view.get("drafter") or None)
    return Step(phase, T, R, Q, None, topk, ragged, src)


def _triple(c):
    if isinstance(c, bool):
        raise ValueError(f"case {c!r}")
    if isinstance(c, int):
        return (DECODE, int(c), 1)
    if isinstance(c, dict):
        return (str(c.get("phase") or DECODE), int(c["width"]), int(c.get("q_per_req", 1)))
    if isinstance(c, (tuple, list)) and len(c) == 3:
        return (str(c[0]), int(c[1]), int(c[2]))
    raise ValueError(f"case {c!r} is not (phase, T, Q), a support.json case or a decode width")


def cases_of(cases):
    """The ``(phase, T, Q)`` set of ``cases`` (tuples / support.json dicts / decode widths); ValueError on a
    malformed entry (a decode case has Q 1, a verify T is a multiple of Q)."""
    out = set()
    for c in cases or ():
        p, T, Q = _triple(c)
        if p in DRAFT_PHASES:   # MKDRAFT-4
            if T < 1 or Q < 1 or T % Q or (p == DRAFT_DECODE and Q != 1) or (p == DRAFT_EXTEND and Q < 2):
                raise ValueError(f"case {c!r} is not a supported draft (phase, T, Q) triple (draft_extend: Q >= 2, "
                                 "T = R x Q; draft_decode: Q 1, T = R)")
        elif p not in PHASES or T < 1 or Q < 1 or T % Q or (p == DECODE and Q != 1):
            raise ValueError(f"case {c!r} is not a supported (phase, T, Q) triple")
        out.add((p, T, Q))
    have = {p for p, _, _ in out}
    if have & set(DRAFT_PHASES) and have & set(PHASES):
        raise ValueError(f"{sorted(have)}: a drafter case list ({' / '.join(DRAFT_PHASES)}) never holds "
                         f"{' / '.join(PHASES)} triples (the drafter is a separate task)")
    return out


def _draft_list(cases):
    """True when ``cases`` names a draft phase (a drafter task's MK_CASES); malformed entries are left to
    ``cases_of``."""
    for c in cases or ():
        try:
            if _triple(c)[0] in DRAFT_PHASES:
                return True
        except (ValueError, TypeError, KeyError):
            continue
    return False


def _draft_problem(step):
    """Why a draft ``step`` is not a positively identified chain draft step of a consistent shape, or None."""
    phase, T, R, Q = step
    if not getattr(step, "drafter", None):
        return (f"{phase} step not identified as a chain draft step by a drafter step view reader (view key "
                "drafter): a framework mode name alone is not a drafter view")
    if T is None or R is None or Q is None:
        return f"{phase} step without token rows / requests / tokens per request"
    if getattr(step, "topk", None) != CHAIN_TOPK:
        return f"tree draft (topk {getattr(step, 'topk', None)}; only chain drafts, topk {CHAIN_TOPK}, were frozen)"
    if getattr(step, "ragged", False):
        return "ragged draft (per-request rows; only a static Q was frozen)"
    if phase == DRAFT_EXTEND:
        if Q < 2:
            return f"draft_extend step with {Q} tokens per request (a draft extend has Q >= 2 rows a request)"
        if T != R * Q:
            return f"draft_extend T {T} != R {R} x Q {Q}"
        return None
    if Q != 1:
        return f"draft_decode step with {Q} tokens per request"
    if T != R:
        return f"draft_decode batch with {T} token rows for {R} requests"
    return None


def admit(cases, step):
    """``(ok, reason)``: the call's ``step`` is one of ``cases`` (module doc); reason "" when ok."""
    if step is None:
        return False, "no step"
    if not isinstance(step, Step):
        step = Step(*tuple(step)[:4])
    if step.problem:
        return False, step.problem
    phase, T, R, Q = step
    drafter = _draft_list(cases)
    frozen = DRAFT_PHASES if drafter else PHASES
    if phase not in frozen:
        if drafter and phase in PHASES:
            return False, (f"phase {phase}: a drafter task ({' / '.join(DRAFT_PHASES)} cases) refuses "
                           f"{' / '.join(PHASES)} steps (the target model's; the drafter is a separate task)")
        return False, f"phase {phase} (only {' / '.join(frozen)} steps were frozen and checked)"
    try:
        allowed = cases_of(cases)
    except ValueError as exc:
        return False, f"bad case list: {exc}"
    if drafter:
        why = _draft_problem(step)
        if why:
            return False, why
    if (phase, T, Q) not in allowed:
        return False, f"{phase} T {T} (R {R} x Q {Q}) is not a supported case"
    return True, ""


def key(step):
    """The launch / state cache key of a step: ``(phase, T, Q)`` (decode R 12 and verify R 4 x Q 3 share T 12 but
    are different kernel calls; so do decode R 4 and draft_decode R 4)."""
    return (step[0], step[1], step[3])


def tag(step):
    """A name suffix for a step's kernel entry: "" for decode (old names unchanged), ``_tv_q{Q}`` for verify;
    ``_de_q{Q}`` / ``_dd`` for a drafter reader's draft_extend / draft_decode step (a ``Step`` carrying ``drafter``
    evidence; anything else keeps its old suffix)."""
    if step[0] in DRAFT_PHASES and getattr(step, "drafter", None):
        return f"_de_q{step[3]}" if step[0] == DRAFT_EXTEND else "_dd"
    return "" if step[0] == DECODE else f"_tv_q{step[3]}"


# ---------------------------------------------------------------------------------------------------------------
# MKDRAFT-4: drafter routing (DRAFTER_DESIGN 5) -- static per-call properties only (capture safe)
# ---------------------------------------------------------------------------------------------------------------

def _dtype_name(v):
    """``"int32"`` of ``torch.int32`` / ``"torch.int32"`` / ``"int32"`` (the reader passes ``str(t.dtype)``)."""
    return str(v).split(".")[-1] if v is not None else None


def frozen_problems(frozen):
    """Why a drafter adapter's frozen declaration ``frozen`` is unusable ([] = usable): ``{"q_per_req": Q >= 2,
    "num_reqs": [R, ...], "seed": {"reuse": bool, "width": int | None (int when reuse)}, "attention_backend": str}``
    (the task's ``meta.mt.draft`` + facts, copied into the adapter as literals)."""
    f = frozen if isinstance(frozen, dict) else {}
    out = []
    q = f.get("q_per_req")
    if _int(q) is None or q < 2:
        out.append(f"q_per_req {q!r} is not an int >= 2")
    rs = f.get("num_reqs")
    if not isinstance(rs, (list, tuple)) or not rs or any(_int(r) is None or r < 1 for r in rs):
        out.append(f"num_reqs {rs!r} is not a non-empty list of ints >= 1")
    seed = f.get("seed")
    if not isinstance(seed, dict) or not isinstance(seed.get("reuse"), bool):
        out.append(f"seed {seed!r} is not {{reuse: bool, width}}")
    elif seed["reuse"] and (_int(seed.get("width")) is None or seed["width"] < 1):
        out.append(f"seed width {seed.get('width')!r} is not an int >= 1 (seed reuse)")
    elif not seed["reuse"] and seed.get("width") is not None:
        out.append("seed width without seed reuse")
    if not isinstance(f.get("attention_backend"), str) or not f.get("attention_backend"):
        out.append(f"attention_backend {f.get('attention_backend')!r} is not a name")
    return [f"frozen drafter declaration: {p}" for p in out]


def _seed_problem(what, seed, T, width):
    if not isinstance(seed, dict):
        return f"{what}: none (the step has no seed top-k buffer)"
    dt, dim, rows, w = _dtype_name(seed.get("dtype")), seed.get("dim"), seed.get("rows"), seed.get("width")
    if dt != SEED_DTYPE:
        return f"{what}: dtype {dt} (not {SEED_DTYPE})"
    if dim != 2:
        return f"{what}: {dim}-D (not 2-D)"
    if _int(rows) is None or rows < T:
        return f"{what}: {rows} rows < T {T}"
    if w != width:
        return f"{what}: width {w} != the frozen seed width {width}"
    return None


def draft_route(step, frozen, call):
    """``(ok, reason)``: the per-call routing rules of DRAFTER_DESIGN 5 for an admitted draft ``step``, from the
    frozen declaration (``frozen_problems``) and the call's static properties ``call`` (the drafter reader's):
    ``reuse`` (the framework's reuse-seed flag of this call), ``seed`` (the reused seed top-k ``{"dtype", "dim",
    "rows", "width"}`` or None), ``seed_out`` (draft_extend: the seed capture buffer, same keys, or None),
    ``rejection_sampling`` / ``all_greedy`` (bools). Rules: R in the frozen set; draft_extend T == R x frozen Q,
    draft_decode T == R; with a frozen seed reuse a draft_decode reuses a seed that is int32, 2-D, >= T rows and the
    frozen width (anything else -- no reuse, another width -- is another shape: native) and a draft_extend does not
    reuse one and has a capture buffer of the frozen width; without a frozen reuse a draft_decode must not reuse one;
    a draft_decode of a rejection-sampled batch that is not all greedy samples its proposal in the framework:
    native. Anything unknown is refused (fail closed)."""
    if step is None or tuple(step)[0] not in DRAFT_PHASES:
        return False, f"not a draft step ({None if step is None else tuple(step)[0]})"
    bad = frozen_problems(frozen)
    if bad:
        return False, "; ".join(bad)
    c = call if isinstance(call, dict) else {}
    phase, T, R, Q = tuple(step)
    fq, rs, seed = frozen["q_per_req"], [int(r) for r in frozen["num_reqs"]], frozen["seed"]
    if R not in rs:
        return False, f"{phase} R {R} is not one of the frozen request counts {sorted(rs)}"
    if phase == DRAFT_EXTEND:
        if Q != fq or T != R * fq:
            return False, f"draft_extend T {T} (R {R} x Q {Q}) != R x the frozen q_per_req {fq}"
    elif T != R or Q != 1:
        return False, f"draft_decode T {T} (R {R} x Q {Q}) is not R x 1"
    reuse = c.get("reuse")
    if not isinstance(reuse, bool):
        return False, f"{phase}: the seed reuse flag is unknown ({reuse!r})"
    if seed["reuse"]:
        if phase == DRAFT_DECODE:
            if not reuse:
                return False, ("draft_decode without seed reuse (the task was frozen with seed reuse; a draft decode "
                               "that runs its own indexer is another shape)")
            why = _seed_problem("reused seed top-k", c.get("seed"), T, seed["width"])
            if why:
                return False, why
        else:
            if reuse:
                return False, "draft_extend with seed reuse on (a draft extend runs its own indexer and publishes the seed)"
            why = _seed_problem("seed capture buffer", c.get("seed_out"), R, seed["width"])
            if why:
                return False, why
    elif reuse:
        return False, f"{phase} with seed reuse (the task was frozen without seed reuse)"
    if phase == DRAFT_DECODE:
        rej, greedy = c.get("rejection_sampling"), c.get("all_greedy")
        if not isinstance(rej, bool):
            return False, f"draft_decode: the rejection sampling setting is unknown ({rej!r})"
        if rej and greedy is not True:
            return False, ("draft_decode of a rejection-sampled batch that is not all greedy (the proposal is "
                           "sampled by the framework: native)")
    return True, ""


class DraftGate:
    """Per-owner drafter decision (module doc, DRAFTER_DESIGN 5). One per adapter module: ``cases`` the drafter
    ``MK_CASES``, ``frozen`` its frozen declaration (``frozen_problems``). ``decide(owner, view, call, capturing,
    guard_admit)`` -> ``(ok, step)``:

    1. ``admit(cases, step_of(view))`` and ``draft_route`` (each a ``skip_once`` line and native when refused);
    2. the attention backend (``call["attention_backend"]``), once per (owner, mode): != the frozen one refuses that
       mode for good;
    3. the first call of each ``key(step)`` must be eager: under graph capture (``capturing``) it is refused for good
       and logged ``[mk_step] {"event": "skipped", "reason": CAPTURE_FIRST, ...}`` -- never a captured native step
       that a later eager admission would make look engaged;
    4. ``guard_admit()`` (the adapter's ``mk_runtime.guard.admit(owner, <draft kernel_src>, ..., group=<TP group>)``:
       collective over the TP group on its first, eager call, then one cached lookup) decides on every call, so a
       refusal the guard caches later (``guard.call``'s first kernel call) makes the drafter native too.

    The state lives on the owner (``owner.__dict__["_mk_draft"]``): the draft model instance, not a target layer.
    ``slot(owner, step, build)`` is the per-``(phase, T, Q)`` runtime state (built once, on the admitting eager call)
    and ``next_epoch(owner, step)`` its step counter."""

    STATE = "_mk_draft"

    def __init__(self, cases, frozen):
        self.cases, self.frozen = tuple(cases or ()), frozen
        try:
            bad = [] if _draft_list(self.cases) else ["MK_CASES has no draft phase"]
            cases_of(self.cases)
        except ValueError as exc:
            bad = [f"bad case list: {exc}"]
        self.problems = bad + frozen_problems(frozen)

    def state(self, owner):
        d = owner.__dict__
        st = d.get(self.STATE)
        if st is None:
            st = d[self.STATE] = {"keys": {}, "backend": {}, "slots": {}}
        return st

    def decide(self, owner, view, call, capturing, guard_admit, stream=None):
        st = step_of(view)
        if self.problems:
            skip_once(owner, st, "; ".join(self.problems), stream)
            return False, st
        ok, why = admit(self.cases, st)
        if ok:
            ok, why = draft_route(st, self.frozen, call)
        if not ok:
            skip_once(owner, st, why, stream)
            return False, st
        s, k = self.state(owner), key(st)
        if st.phase not in s["backend"]:
            be = (call or {}).get("attention_backend")
            s["backend"][st.phase] = "" if be == self.frozen["attention_backend"] else (
                f"{st.phase}: draft attention backend {be!r} != the frozen {self.frozen['attention_backend']!r}")
        if s["backend"][st.phase]:
            skip_once(owner, st, s["backend"][st.phase], stream)
            return False, st
        if k not in s["keys"]:
            if capturing:
                s["keys"][k] = CAPTURE_FIRST
                skip_once(owner, st, CAPTURE_FIRST, stream)
                return False, st
            s["keys"][k] = True
        if s["keys"][k] is not True:
            skip_once(owner, st, s["keys"][k], stream)
            return False, st
        if not guard_admit():       # every call: the guard's own per-owner cache decides (a first-call refusal in
            skip_once(owner, st, "refused by mk_runtime.guard", stream)     # guard.call after admission included)
            return False, st
        return True, st

    def slot(self, owner, step, build):
        """The ``(phase, T, Q)`` runtime state of ``owner`` (scratch / PeerGroup / launcher): ``build()`` once."""
        slots = self.state(owner)["slots"]
        k = key(step)
        if k not in slots:
            slots[k] = {"state": build(), "epoch": 0}
        return slots[k]["state"]

    def next_epoch(self, owner, step):
        """Advance and return the step counter of ``owner``'s ``(phase, T, Q)`` slot (KeyError: no slot)."""
        sl = self.state(owner)["slots"][key(step)]
        sl["epoch"] += 1
        return sl["epoch"]


def skip_once(owner, step, why, stream=None):
    """Log ONE ``[mk_step] {"event": "skipped", ...}`` line per (owner, step shape): a call the kernel does not
    support ran native. Not an ``engaged`` / ``refused`` event (``mk_runtime.guard.parse_engagement`` counts only
    those): a skipped call never refuses the layer. Returns True when it logged."""
    k = (id(owner), tuple(step) if step is not None else None)
    if k in _SKIPPED:
        return False
    _SKIPPED.add(k)
    import json
    rec = {"event": "skipped", "layer": type(owner).__name__,
           "step": list(step) if step is not None else None, "reason": str(why), "fallback": "native"}
    print(f"{LOG_TAG} {json.dumps(rec, sort_keys=True)}", file=stream or sys.stderr, flush=True)
    return True
