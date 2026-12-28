"""probe_seq_draft.py -- the probe sequences of a DRAFTER task (``meta.mt.schema`` mk.mt/2, phases draft_extend /
draft_decode; DRAFTER_DESIGN 1.5, MKDRAFT-3). METHOD code (unpinned, framework-free): copy it into ``<task>/hooks/``
next to ``mt_cases.py``; ``probe_seq.py`` is not used (its builders know decode / target_verify only) and its bytes
are not changed.

Sequences (J-P6), every one on ONE draft KV buffer (step t reads what the steps before it wrote), built on
``mt_cases.draft_step_layout`` (cycle = 1 draft_extend sub-step + ``chain`` draft_decode sub-steps):
  de_single     one draft_extend sub-step (candidate).
  dd_after_de   a native draft_extend (gives the seed and the KV rows) then the chain's draft_decode sub-steps
                (candidate).
  cycle_cached  >= 2 cycles from the captured prefixes; each cycle's extend refreshes the seed its decode steps read;
                the next cycle starts at P_r + a_r (the previous cycle's rows, rejected ones included, are read).
  cycle_fresh   the same at fresh prefixes d_r (seeded by the env from captured pages), the fresh-step tol rule (G-1)
                along the chain.
A sub-step runs ``candidate`` when its phase is a frozen phase of the task, else ``native`` (a draft_decode case's
extend, a draft_extend case's decode steps continue the sequence natively). The accept counts cycle through
``meta.mt.draft.accept_patterns`` (``all``: a = Q; ``one``: a = 1); a multi-cycle sequence uses every declared pattern.

Each returned step carries ``draft``: {seq, cycle, phase, sub, runs, accept, seed_from, kv} -- ``seed_from`` is the
index (in the same list) of the extend whose seed this decode step reads. The LA probe judge (judge/probe.py,
"Drafter phases", MKDRAFT3-G2) runs ``runs == "native"`` steps through the hook's ``call_native`` and hands each
decode step the seed of ``seed_from`` (row r * Q + a_r - 1 of the extend's ``draft_seed``) and the hidden of the step
before it (``draft_carry``) through ``draft_bind``; the hook module provides those four calls next to
``probe_sequences``. An env with ``window_of(args, kwargs)`` (and / or ``mwin_of``) gives each step its KV window
(``window`` / ``mwin``, as probe_seq's steps): the judge requires it on candidate steps of a layer whose contract
declares a kv_write layout; without it the step's ``window`` is None (unchanged).

Self-checks (fail closed, ProbeSeqError) before a sequence is returned: per sub-step the positions / seq_lens / rows
of ``draft_step_layout``, read back from the built args; the prefix of cycle c+1 == prefix of cycle c + a; every decode
step's seed from its own cycle's extend (refreshed each cycle); every step on the same KV object; the declared accept
patterns all used. An env without ``ENV_CALLS`` is refused (NotImplementedError: Module B blocks the phase).

Wire it into layer_hooks.py::

    def probe_sequences(env, kind, phase, steps):
        return _hook_module("probe_seq_draft").probe_sequences_for(sys.modules[__name__], env, kind, phase, steps)
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DRAFT_SEQS = ("de_single", "dd_after_de", "cycle_cached", "cycle_fresh")
KINDS = {"single": {"draft_extend": "de_single", "draft_decode": "dd_after_de"},
         "cached": {"draft_extend": "cycle_cached", "draft_decode": "cycle_cached"},
         "fresh": {"draft_extend": "cycle_fresh", "draft_decode": "cycle_fresh"}}
MIN_CYCLES = 2
FRESH_STRIDE = 17            # as probe_seq.FRESH_STRIDE: fresh prefixes cross a 16-token block per request
# the drafter env (the task's harness) builds the batches; this file only plans and checks them
ENV_CALLS = ("draft_kv", "draft_args", "positions_of", "seq_lens_of", "kv_of")
MT_KEY = "_mkps_draft_mt_cases"


class ProbeSeqError(RuntimeError):
    """A planned / built drafter probe step that is not what the case model says (fail closed)."""


def _mt():
    """The drafter case model (``mt_cases.draft_step_layout``): a task's vendored judge copy ``mk_ut/mt_cases.py``, an
    ``mt_cases.py`` next to this file that carries it, else the in-tree judge copy. The proven hooks copy
    (``examples/shared/hooks/mt_cases.py``) stays the GPU-proven bytes and has no drafter code (MKDRAFT2)."""
    up = os.path.dirname(HERE)
    for p in (os.path.join(up, "mk_ut", "mt_cases.py"), os.path.join(HERE, "mt_cases.py"),
              os.path.join(os.path.dirname(up), "judge", "mt_cases.py")):
        if os.path.isfile(p):
            m = sys.modules.get(MT_KEY)
            if m is not None and os.path.realpath(getattr(m, "__file__", "")) == os.path.realpath(p):
                return m
            spec = importlib.util.spec_from_file_location(MT_KEY, p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            if not hasattr(m, "draft_step_layout"):
                continue
            sys.modules[MT_KEY] = m
            return m
    raise ProbeSeqError("no mt_cases.py with the drafter case model (mk_ut/, next to probe_seq_draft.py, or the "
                        "in-tree judge copy)")


def _draft(meta, MT):
    mt = MT.mt_of(meta) or {}
    if mt.get("schema") != MT.SCHEMA_DRAFT or not isinstance(mt.get("draft"), dict):
        raise ProbeSeqError(f"not a drafter task: meta.mt.schema {mt.get('schema')!r} (want {MT.SCHEMA_DRAFT})")
    return mt["draft"]


def seq_name(kind, phase):
    """The drafter sequence the judge's (kind, phase) asks for (kind may already be one of DRAFT_SEQS)."""
    if kind in DRAFT_SEQS:
        return kind
    try:
        return KINDS[kind][phase]
    except KeyError:
        raise NotImplementedError(f"probe_seq_draft: no drafter sequence for kind {kind!r} phase {phase!r}")


def fresh_prefix(ctx_list, Q):
    """Fresh prefixes d_r: FRESH_STRIDE * (r + 1), inside each request's captured context (>= 1, < ctx_r - Q)."""
    out = []
    for r, c in enumerate(ctx_list):
        d = min(FRESH_STRIDE * (r + 1), int(c) - int(Q) - 1)
        if d < 1:
            raise ProbeSeqError(f"request {r}: context {c} leaves no fresh prefix for Q {Q}")
        out.append(d)
    return out


def _case(meta, MT, phase, sig=None):
    grid = [e for e in MT.deploy_grid(meta) if e["phase"] == phase]
    if sig is not None:
        grid = [e for e in grid if e["sig"] == sig]
    if not grid:
        raise ProbeSeqError(f"no deployed {phase} case{' ' + sig if sig else ''}")
    return max(grid, key=lambda e: (e["R"], e["mix"], e["ctx"]))     # the most requests: rows differ, seed rows differ


def plan(meta, name, phase, steps=0, sig=None, MT=None):
    """The planned sub-steps of sequence ``name`` for the frozen ``phase`` (pure; no tensors)."""
    MT = MT or _mt()
    d = _draft(meta, MT)
    Q, chain, pats = int(d["q_per_req"]), int(d["chain"]), list(d.get("accept_patterns") or [])
    if not pats:
        raise ProbeSeqError("meta.mt.draft.accept_patterns empty")
    phases = MT.phases_of(meta)
    if phase not in phases or phase not in MT.DRAFT_PHASES:
        raise NotImplementedError(f"probe_seq_draft: phase {phase!r} is not a frozen drafter phase {phases}")
    if name == "de_single" and phase != MT.DRAFT_EXTEND or name == "dd_after_de" and phase != MT.DRAFT_DECODE:
        raise NotImplementedError(f"probe_seq_draft: {name} belongs to the other drafter phase, not {phase}")
    e = _case(meta, MT, phase, sig)
    R, cl = e["R"], e["ctx_list"]
    pre = fresh_prefix(cl, Q) if name == "cycle_fresh" else list(cl)
    if name in ("de_single", "dd_after_de"):
        cycles = 1
    else:
        cycles = max(MIN_CYCLES, len(pats), -(-int(steps or 0) // (1 + chain)))
    out = []
    for c in range(cycles):
        acc = MT.accept_of(pats[c % len(pats)], R, Q)
        lay = MT.draft_step_layout(cl, Q, chain, pre, acc)
        subs = lay["subs"][:1] if name == "de_single" else lay["subs"]
        ext = len(out)
        for j, s in enumerate(subs):
            runs = "candidate" if s["phase"] in phases else "native"
            if name == "dd_after_de" and s["phase"] == MT.DRAFT_EXTEND:
                runs = "native"
            out.append(dict(s, sig=e["sig"], draft={
                "seq": name, "cycle": c, "phase": s["phase"], "sub": j, "runs": runs,
                "accept": pats[c % len(pats)], "accept_counts": list(acc), "kv": f"{name}:kv",
                "seed_from": None if s["phase"] == MT.DRAFT_EXTEND else ext}))
        pre = lay["next_prefix"]
    check_plan(out, meta, name, phase, MT)
    return out


def check_plan(seq, meta, name, phase, MT=None):
    """Fail closed (ProbeSeqError) unless ``seq`` is a drafter sequence the case model describes."""
    MT = MT or _mt()
    d = _draft(meta, MT)
    Q, chain, pats = int(d["q_per_req"]), int(d["chain"]), list(d.get("accept_patterns") or [])
    phases = MT.phases_of(meta)
    if not seq:
        raise ProbeSeqError(f"{name}: empty sequence")
    kvs = {s["draft"]["kv"] for s in seq}
    if len(kvs) != 1:
        raise ProbeSeqError(f"{name}: {len(kvs)} KV buffers in one sequence (every step must read the earlier writes)")
    cycles = sorted({s["draft"]["cycle"] for s in seq})
    if cycles != list(range(len(cycles))):
        raise ProbeSeqError(f"{name}: cycles {cycles} are not consecutive from 0")
    if name in ("cycle_cached", "cycle_fresh"):
        if len(cycles) < MIN_CYCLES:
            raise ProbeSeqError(f"{name}: {len(cycles)} cycle(s) < {MIN_CYCLES} (the seed refresh is not exercised)")
        used = {s["draft"]["accept"] for s in seq}
        if set(pats) - used:
            raise ProbeSeqError(f"{name}: accept patterns {sorted(set(pats) - used)} never used")
    prev = None
    for c in cycles:
        sub = [(i, s) for i, s in enumerate(seq) if s["draft"]["cycle"] == c]
        (i0, ext) = sub[0]
        if ext["phase"] != MT.DRAFT_EXTEND or ext["draft"]["sub"] != 0:
            raise ProbeSeqError(f"{name} cycle {c}: does not start with its draft_extend")
        want_n = 1 if name == "de_single" else 1 + chain
        if len(sub) != want_n or [s["draft"]["sub"] for _, s in sub] != list(range(want_n)):
            raise ProbeSeqError(f"{name} cycle {c}: {len(sub)} sub-steps != {want_n}")
        pre, acc = list(ext["prefix"]), list(ext["draft"]["accept_counts"])
        R = len(pre)
        if prev is not None and pre != prev:
            raise ProbeSeqError(f"{name} cycle {c}: prefix {pre[:4]} != previous prefix + accepted {prev[:4]}")
        if acc != MT.accept_of(ext["draft"]["accept"], R, Q):
            raise ProbeSeqError(f"{name} cycle {c}: accept counts {acc} != pattern {ext['draft']['accept']!r}")
        if ext["positions"] != [p + j for p in pre for j in range(Q)] or ext["T"] != R * Q or \
                ext["seq_lens"] != [p + Q for p in pre] or ext["select"] != [r * Q + a - 1 for r, a in enumerate(acc)]:
            raise ProbeSeqError(f"{name} cycle {c}: extend rows / positions / seq_lens / select not P_r .. P_r+Q-1")
        for i, s in sub[1:]:
            j = s["draft"]["sub"]
            pos = [p + a - 1 + j for p, a in zip(pre, acc)]
            if s["phase"] != MT.DRAFT_DECODE or s["positions"] != pos or s["T"] != R or s["seq_lens"] != \
                    [x + 1 for x in pos]:
                raise ProbeSeqError(f"{name} cycle {c} decode {j}: positions {s['positions'][:4]} != P_r + a_r - 1 + j "
                                    f"{pos[:4]}")
            if s["draft"]["seed_from"] != i0:
                raise ProbeSeqError(f"{name} cycle {c} decode {j}: seed from step {s['draft']['seed_from']}, not its "
                                    f"own cycle's extend {i0} (the seed is refreshed each cycle)")
        for i, s in sub:
            want = "candidate" if s["phase"] in phases else "native"
            if name == "dd_after_de" and s["phase"] == MT.DRAFT_EXTEND:
                want = "native"
            if s["draft"]["runs"] != want:
                raise ProbeSeqError(f"{name} step {i}: runs {s['draft']['runs']} != {want}")
        prev = [p + a for p, a in zip(pre, acc)]
    if not any(s["draft"]["runs"] == "candidate" and s["phase"] == phase for s in seq):
        raise ProbeSeqError(f"{name}: no candidate step of the asked phase {phase}")
    return True


def _env_ok(env):
    return env is not None and all(callable(getattr(env, a, None)) for a in ENV_CALLS)


def _want_seq_lens(s, sem, MT):
    """(seq_lens, rule) a planned sub-step must be built with: the env's ``seq_lens_semantics`` (facts/draft.json: the
    per-phase record, or one value for both phases) through the case model's ``draft_seq_lens`` (MKDRAFT5-1:
    chain_base = position - j + 1 on chain step j). A case model without it: the two legacy rules only."""
    rule = sem.get(s["phase"]) if isinstance(sem, dict) else sem
    f = getattr(MT, "draft_seq_lens", None)
    if callable(f):
        try:
            return f(s["phase"], rule, s["positions"], s["R"], s.get("step")), rule
        except MT.CaseError as exc:
            raise ProbeSeqError(f"{s['phase']} sub-step: seq_lens rule {rule!r}: {exc}")
    if rule == "prefix_plus_q":
        return list(s["seq_lens"]), rule
    if rule == "prefix_excl_q":
        return list(s["prefix"]), rule
    raise ProbeSeqError(f"{s['phase']} sub-step: seq_lens rule {rule!r} needs a case model with draft_seq_lens")


def build(cases, env, meta, name, phase, steps, MT=None):
    """The sequence, materialised by the env: one ``env.draft_kv(prefix, spare)`` for the whole sequence, then per
    planned sub-step ``env.draft_args(sub, kv)`` -> (args, kwargs); positions / seq_lens / the KV object read back
    (``positions_of`` / ``seq_lens_of`` / ``kv_of``) and checked against the plan."""
    MT = MT or _mt()
    if not _env_ok(env):
        raise NotImplementedError(f"probe_seq_draft: the env lacks {[a for a in ENV_CALLS if not callable(getattr(env, a, None))]}"
                                  " (a drafter harness): the drafter probe sequences cannot be built")
    seq = plan(meta, name, phase, steps, MT=MT)
    first = seq[0]
    spare = sum(s["T"] for s in seq)
    kv = env.draft_kv(list(first["prefix"]), spare)
    out = []
    for s in seq:
        args, kw = env.draft_args(s, kv)
        if env.kv_of(args, kw) is not kv:
            raise ProbeSeqError(f"{name} step {len(out)}: built on another KV object (one buffer per sequence)")
        if [int(x) for x in env.positions_of(args, kw)] != s["positions"]:
            raise ProbeSeqError(f"{name} step {len(out)}: built positions != the planned {s['positions'][:4]}")
        sl = [int(x) for x in env.seq_lens_of(args, kw)]
        sem = (getattr(env, "seq_lens_semantics", None) or "prefix_plus_q")
        want, rule = _want_seq_lens(s, sem, MT)
        if sl != want:
            raise ProbeSeqError(f"{name} step {len(out)}: built seq_lens {sl[:4]} != {want[:4]} ({s['phase']}: {rule})")
        win = env.window_of(args, kw) if callable(getattr(env, "window_of", None)) else None
        step = {"args": (args, kw, kv), "src": None, "window": win, "sig": s["sig"], "draft": dict(s["draft"]),
                "positions": s["positions"], "prefix": s["prefix"], "seq_lens": s["seq_lens"],
                "select": s["select"], "T": s["T"], "phase": s["phase"]}
        if callable(getattr(env, "mwin_of", None)):
            step["mwin"] = env.mwin_of(args, kw)
        out.append(step)
    check_plan(out, meta, name, phase, MT)
    return out


def probe_sequences_for(cases, env, kind, phase, steps):
    """One hook call of the judge: (kind, phase) -> the drafter sequence, built fresh on every call (a new KV
    buffer per repeat). ``env.meta`` is the task meta (mk.mt/2)."""
    meta = getattr(env, "meta", None)
    return build(cases, env, meta, seq_name(kind, phase), phase, int(getattr(env, "steps", steps) or steps or 0))
