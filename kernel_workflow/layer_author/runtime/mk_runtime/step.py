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
"""

from __future__ import annotations

import sys

DECODE, VERIFY = "decode", "target_verify"
PHASES = (DECODE, VERIFY)
CHAIN_TOPK = 1
LOG_TAG = "[mk_step]"
_SKIPPED = set()        # (id(owner), key) already logged by skip_once


class Step(tuple):
    """``(phase, T, R, Q)`` of one call (unpacks and compares as that 4-tuple) + ``problem``: why the call's shape is
    not a supported kind of step even before the case list is consulted (tree / ragged verify, T != R x Q, ...), or
    None. ``topk`` / ``ragged`` / ``source`` are informational."""

    def __new__(cls, phase, T, R, Q, problem=None, topk=CHAIN_TOPK, ragged=False, source=""):
        self = tuple.__new__(cls, (phase, T, R, Q))
        self.problem, self.topk, self.ragged, self.source = problem, topk, ragged, source
        return self

    phase = property(lambda s: s[0])
    T = property(lambda s: s[1])
    R = property(lambda s: s[2])
    Q = property(lambda s: s[3])

    def __repr__(self):
        extra = f", problem={self.problem!r}" if self.problem else ""
        return f"Step(phase={self[0]!r}, T={self[1]}, R={self[2]}, Q={self[3]}{extra})"


VIEW_SCHEMA = "mk.step_view/1"
VIEW_KEYS = ("mode", "T", "R", "Q", "problem", "draft", "topk", "ragged", "source")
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
        if p not in PHASES or T < 1 or Q < 1 or T % Q or (p == DECODE and Q != 1):
            raise ValueError(f"case {c!r} is not a supported (phase, T, Q) triple")
        out.add((p, T, Q))
    return out


def admit(cases, step):
    """``(ok, reason)``: the call's ``step`` is one of ``cases`` (module doc); reason "" when ok."""
    if step is None:
        return False, "no step"
    if not isinstance(step, Step):
        step = Step(*tuple(step)[:4])
    if step.problem:
        return False, step.problem
    phase, T, R, Q = step
    if phase not in PHASES:
        return False, f"phase {phase} (only {' / '.join(PHASES)} steps were frozen and checked)"
    try:
        allowed = cases_of(cases)
    except ValueError as exc:
        return False, f"bad case list: {exc}"
    if (phase, T, Q) not in allowed:
        return False, f"{phase} T {T} (R {R} x Q {Q}) is not a supported case"
    return True, ""


def key(step):
    """The launch / state cache key of a step: ``(phase, T, Q)`` (decode R 12 and verify R 4 x Q 3 share T 12 but
    are different kernel calls)."""
    return (step[0], step[1], step[3])


def tag(step):
    """A name suffix for a step's kernel entry: "" for decode (old names unchanged), ``_tv_q{Q}`` for verify."""
    return "" if step[0] == DECODE else f"_tv_q{step[3]}"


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
