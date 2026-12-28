"""The (phase, T, R, Q) of one framework call, and whether a kernel supports it (multi-token / multi-batch steps).

A layer task frozen with ``(phase, T, Q)`` cases (``mt_cases.support_cases``; handback ``support.json`` ``cases``)
supports decode steps (Q 1, T = R) and, when it declares them, speculative ``target_verify`` steps (Q tokens per
request, T = R x Q rows, chain verify only: topk 1, a static Q). The adapter decides PER CALL, before anything else
(before ``guard.admit``, before a desc shim's ``describe`` / ``guard.relayout``: a verify T handed to ``relayout``
would make the layer native for good)::

    from mk_runtime import step as mk_step

    MK_CASES = (("decode", 1, 1), ("decode", 4, 1), ("target_verify", 3, 3), ("target_verify", 12, 3))

    st = mk_step.step_of(forward_batch)            # SGLang ForwardBatch, or a vLLM attention metadata entry
    ok, why = mk_step.admit(MK_CASES, st)
    if not ok:
        mk_step.skip_once(self, st, why)           # one "[mk_step]" line per (layer, step shape); never a refusal
        return super().forward(...)                # native
    ... launch the kernel entry for mk_step.key(st) ...

Everything here reads metadata only (python ints, tensor ``shape``): no host sync, no allocation, no torch / framework
import -- safe inside CUDA / HIP graph capture and identical on every TP rank (the same batch metadata). A step
the kernel was not frozen, built and checked for is refused (native), never run as something else:

- SGLang (``forward_batch``): ``forward_mode.is_decode()`` -> decode, T = ``out_cache_loc`` rows, R =
  ``seq_lens`` rows, Q 1, T must equal R, and ``spec_info`` must be None or a verify input (``VERIFY_SPEC_TYPES``):
  a DECODE batch carrying any other ``spec_info`` is a DRAFT step (EAGLE / MTP ``EagleDraftInput``, frozen-KV MTP
  ``FrozenKVMTPDraftInput``, UNO draft, an untyped spec_info: the draft workers / draft CUDA-graph runners of
  5d9c956f8e / ca4bedfffa run their draft forwards as DECODE with one) and is refused. The target model's DECODE
  batches carry no ``spec_info`` (plain decode; with speculative decoding the target runs TARGET_VERIFY, also when
  drafting is off: a trivial verify input). ``forward_mode.is_target_verify() -> target_verify with Q =
  ``spec_info.num_tokens_per_req`` (-1 / absent: ``draft_token_num``; the two must agree), refused when there is
  no ``spec_info``, a verify that is not positively a chain (``_chain_problem``: ``spec_input_type`` other than
  EAGLE / FROZEN_KV_MTP / DFLASH verify, e.g. NGRAM; ``tree_topk`` / ``topk`` absent or != 1; EAGLE ``spec_steps`` + 1
  != Q), a ``ragged_verify_layout`` (DSpark / DFlash compact:
  per-request Q) or T != R x Q (padded / inconsistent). ``seq_lens`` VALUES are never read (SGLang verify passes the
  prefix or prefix + Q depending on the backend); only its length. Any other mode (extend / prefill / mixed /
  draft_extend / idle) is its own phase, refused by ``admit``.
- vLLM (an attention metadata entry with ``num_decodes`` / ``num_decode_tokens``; a dict of them is accepted and
  its first such entry read): a batch with prefill rows (``num_prefills`` / ``num_prefill_tokens`` > 0) is phase
  ``prefill`` (refused); R = ``num_decodes``, T = ``num_decode_tokens``, Q = T / R (vLLM classifies verify rows as
  decode rows when query_len <= 1 + num_speculative_tokens); Q 1 -> decode, Q > 1 -> target_verify; T % R != 0
  or T != R x ``max_query_len`` / ``max_decode_query_len`` (when present) -> ragged (refused).

``admit(cases, step)`` takes the supported triples as ``(phase, T, Q)`` tuples, ``support.json`` ``cases`` dicts
(``{"phase", "width", "q_per_req"}``) or plain ints (decode widths: an adapter's old ``WIDTHS``).
"""

from __future__ import annotations

import sys

DECODE, VERIFY = "decode", "target_verify"
PHASES = (DECODE, VERIFY)
CHAIN_TOPK = 1
# SGLang SpecInputType names of verify inputs that are a chain at topk 1 (5d9c956f8e / ca4bedfffa: EagleVerifyInput,
# FrozenKVMTPVerifyInput (an EagleVerifyInput), DFlashVerifyInput (DFlash / DSpark, linear)); NGRAM_VERIFY (token tree)
# and UNO_VERIFY are not.
CHAIN_SPEC_TYPES = ("EAGLE_VERIFY", "FROZEN_KV_MTP_VERIFY", "DFLASH_VERIFY")
# Every SGLang verify input type (SpecInput.is_verify_input()); a DECODE batch whose spec_info is anything else is a
# draft step (EAGLE_DRAFT / FROZEN_KV_MTP_DRAFT / DFLASH_DRAFT / UNO_DRAFT / UNO_STATE / PP_SPEC_RELAY / untyped).
VERIFY_SPEC_TYPES = CHAIN_SPEC_TYPES + ("NGRAM_VERIFY", "UNO_VERIFY")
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


def _rows(t):
    """Leading dim of a tensor-like (``shape[0]``, else ``len``), None when absent."""
    if t is None:
        return None
    shape = getattr(t, "shape", None)
    if shape is not None:
        try:
            return int(shape[0]) if len(shape) else 1
        except (TypeError, IndexError):
            return None
    try:
        return len(t)
    except TypeError:
        return None


def _int(v, default=None):
    if v is None or isinstance(v, bool):
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _call(obj, name):
    fn = getattr(obj, name, None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:       # noqa: BLE001 -- a mode object without that predicate is "not that mode"
        return False


def _mode_name(fm):
    n = getattr(fm, "name", None)
    return str(n if n is not None else fm).split(".")[-1].lower() or "unknown"


def _spec_type(si):
    """Name of ``spec_info.spec_input_type`` (an SGLang ``SpecInputType`` IntEnum member), None when absent."""
    t = getattr(si, "spec_input_type", None)
    if t is None:
        return None
    n = getattr(t, "name", None)
    return str(n if n is not None else t).split(".")[-1].upper()


def _chain_problem(si, Q):
    """``(topk, problem)``: problem is None only when the verify ``spec_info`` is POSITIVELY a chain (one draft token
    per depth, causal within the request's Q block). Anything else is a tree / custom-mask verify (native):

    - ``spec_input_type`` (when present) must be one of ``CHAIN_SPEC_TYPES``: NGRAM_VERIFY (corpus token tree,
      ``tree_topk`` -1), UNO_VERIFY and any unknown type are refused;
    - the branching factor ``tree_topk`` (SGLang's property: EAGLE / FrozenKV-MTP = ``topk``, NGRAM = -1 irregular)
      else ``topk`` (DFlash: always 1) must be PRESENT and equal 1 -- a spec_info without either is not admitted
      (unknown is not chain);
    - an EAGLE-family ``spec_steps`` (draft depth) must give ``spec_steps + 1 == Q`` (a topk-1 tree of depth
      spec_steps has exactly spec_steps + 1 nodes; anything else is not the chain the kernel models).

    ``custom_mask`` VALUES are never read (host sync); for the admitted types at topk 1 SGLang builds a chain mask."""
    st = _spec_type(si)
    if st is not None and st not in CHAIN_SPEC_TYPES:
        return None, f"not a chain verify (spec_input_type {st}: only {' / '.join(CHAIN_SPEC_TYPES)} at topk 1)"
    tk = getattr(si, "tree_topk", None)
    if tk is None:
        tk = getattr(si, "topk", None)
    topk = _int(tk)
    if topk is None:
        return None, "not a chain verify (spec_info has no tree_topk / topk: branching unknown)"
    if topk != CHAIN_TOPK:
        what = (f"spec_info topk {topk} > {CHAIN_TOPK}" if topk > CHAIN_TOPK
                else f"spec_info tree_topk {topk}: irregular tree")
        return topk, f"tree verify ({what})"
    steps = _int(getattr(si, "spec_steps", None))
    if steps is not None and Q is not None and Q > 0 and steps + 1 != Q:
        return topk, f"not a chain verify (spec_steps {steps} + 1 != {Q} tokens per request)"
    return topk, None


def draft_step(forward_batch):
    """Why an SGLang DECODE ``forward_batch`` is a draft-model step (its ``spec_info`` is set and is not a verify input,
    ``VERIFY_SPEC_TYPES``; module doc), else None (plain / target decode, any other mode, a vLLM metadata entry)."""
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is None or not _call(fm, "is_decode"):
        return None
    si = getattr(forward_batch, "spec_info", None)
    if si is None or _spec_type(si) in VERIFY_SPEC_TYPES:
        return None
    return (f"draft decode step (spec_info {_spec_type(si) or type(si).__name__} is not a verify input: a draft "
            "model forward)")


def sglang_step(forward_batch):
    """``Step`` of an SGLang ``ForwardBatch`` (module doc)."""
    fb = forward_batch
    fm = getattr(fb, "forward_mode", None)
    T = _rows(getattr(fb, "out_cache_loc", None))
    R = _rows(getattr(fb, "seq_lens", None))
    src = "sglang"
    if fm is None:
        return Step("unknown", T, R, None, "no forward_mode", source=src)
    if _call(fm, "is_decode"):
        drafting = draft_step(fb)
        if drafting:
            return Step(DECODE, T, R, 1, drafting, source=src)
        if T is None or R is None:
            return Step(DECODE, T, R, 1, "decode batch without out_cache_loc / seq_lens", source=src)
        if T != R:
            return Step(DECODE, T, R, 1, f"decode batch with {T} token rows for {R} requests", source=src)
        return Step(DECODE, T, R, 1, source=src)
    if not _call(fm, "is_target_verify"):
        return Step(_mode_name(fm), T, R, None, None, source=src)
    si = getattr(fb, "spec_info", None)
    if si is None:
        return Step(VERIFY, T, R, None, "target_verify batch without spec_info", source=src)
    dtn = _int(getattr(si, "draft_token_num", None))
    ntp = _int(getattr(si, "num_tokens_per_req", None), -1)
    Q = ntp if ntp is not None and ntp > 0 else dtn
    topk, not_chain = _chain_problem(si, Q)
    ragged = getattr(si, "ragged_verify_layout", None) is not None
    if Q is None or Q < 1:
        return Step(VERIFY, T, R, Q, "target_verify spec_info has no tokens per request", topk, ragged, src)
    if dtn is not None and ntp is not None and ntp > 0 and ntp != dtn:
        return Step(VERIFY, T, R, Q, f"spec_info num_tokens_per_req {ntp} != draft_token_num {dtn}", topk, ragged,
                    src)
    if not_chain:
        return Step(VERIFY, T, R, Q, not_chain, topk, ragged, src)
    if ragged:
        return Step(VERIFY, T, R, Q, "ragged verify (spec_info.ragged_verify_layout: per-request Q)", topk, ragged,
                    src)
    if T is None or R is None:
        return Step(VERIFY, T, R, Q, "target_verify batch without out_cache_loc / seq_lens", topk, ragged, src)
    if T != R * Q:
        return Step(VERIFY, T, R, Q, f"target_verify T {T} != R {R} x Q {Q}", topk, ragged, src)
    return Step(VERIFY, T, R, Q, None, topk, ragged, src)


def _vllm_entry(md):
    if isinstance(md, dict):
        for v in md.values():
            if hasattr(v, "num_decode_tokens") or hasattr(v, "num_decodes"):
                return v
        return None
    return md


def vllm_step(attn_metadata):
    """``Step`` of a vLLM attention metadata entry (or a dict of them: the first with decode counts; module doc)."""
    md = _vllm_entry(attn_metadata)
    src = "vllm"
    if md is None:
        return Step("unknown", None, None, None, "no attention metadata with decode counts", source=src)
    np_, npt = _int(getattr(md, "num_prefills", 0), 0), _int(getattr(md, "num_prefill_tokens", 0), 0)
    R, T = _int(getattr(md, "num_decodes", None)), _int(getattr(md, "num_decode_tokens", None))
    if np_ or npt:
        return Step("prefill", T, R, None, None, source=src)
    if R is None or T is None:
        return Step("unknown", T, R, None, "attention metadata without num_decodes / num_decode_tokens", source=src)
    if R < 1 or T < 1:
        return Step("idle", T, R, None, None, source=src)
    mq = _int(getattr(md, "max_query_len", None))
    if mq is None:
        mq = _int(getattr(md, "max_decode_query_len", None))
    if T % R:
        return Step(VERIFY, T, R, None, f"ragged verify ({T} decode tokens over {R} requests)", ragged=True,
                    source=src)
    Q = T // R
    phase = DECODE if Q == 1 else VERIFY
    if mq is not None and mq != Q:
        return Step(phase, T, R, Q, f"ragged verify (max query len {mq} != {T} / {R})", ragged=True, source=src)
    return Step(phase, T, R, Q, None, source=src)


def step_of(obj):
    """``Step`` (``(phase, T, R, Q)`` + ``problem``) of an SGLang ``ForwardBatch`` (it has ``forward_mode``) or a vLLM
    attention metadata entry / dict."""
    if obj is not None and not isinstance(obj, dict) and hasattr(obj, "forward_mode"):
        return sglang_step(obj)
    return vllm_step(obj)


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
