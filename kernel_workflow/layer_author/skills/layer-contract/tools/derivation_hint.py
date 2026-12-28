"""derivation_hint: a read-only diagnostic of a Contract's derived layer bound (dev_t0fix T26d). Never a judge.

It reads ``stages.json`` (``numerics.layer_derived`` / ``layer_derivation``, every stage's ``template.op_params``),
``ref_stages.py`` (parsed with ``ast``, never imported or run) and, when present, ``calibration.json``. It writes
nothing, decides nothing, and no verdict reads it: calibrate / check-refs / finish are unchanged. It exists because
the layer verdict of the same row flipped run to run with the hand-written derivation (dev_t0fix T26: derived 0.557 in
t0, 1.236 in t2 at the same measured 0.303; T23 in t1 likewise) and the architect never looked at the derivation:
calibrate's weak-control message sent it after ``measured_worst``.

    diagnose --contract C [--calibration F]   the layer_derivation replayed term by term (the ``Bound`` arithmetic of
                                              ref_stage_lib: terms add, a ``requant_flip_bound`` line REPLACES its
                                              ``delta``), each term's contribution (derived without it), the
                                              requant-flip terms that break requant_flip_bound's own rules (flags),
                                              and the reference's act quant per flagged stage (knowledge-table
                                              op_params vs what ref_stages.py calls)
    refs     --contract C                     per stage whose op_params hold an activation quant (``act_fmt``): does
                                              ref_stages.py repeat it, reading which op_params; hard-coded act-quant
                                              constants (which may disagree with the table)

Each prints one JSON object (the last line of stdout) and exits 0 (1 only on a crash: ``{ok: false, crashed}``).

Flags (``diagnose``; each names the line, the stage, the op and the op_params):
- ``repeated_rounding_in_delta``: an fp8 / fp4 requant-flip whose ``delta`` is mostly (>= half) plain roundings
  (``rounded to <fmt>: u=``, ``truncated``) of stored values the reference stores the same way. requant_flip_bound:
  "A rounding the reference performs at the same place in the same format (bf16 stores, the quant's own fp32 scale
  steps) is NOT a term", "Count in upstream only what the reference does NOT repeat";
- ``bypasses_flip``: a requant-flip whose result is ADDED after one or more later flips of the same chain instead of
  being inside their ``delta`` (a flip replaces the error that reaches it; an error carried around it is counted
  twice when it also flows through it);
Notes (informational, never a fix hint): ``saturated`` (p = 1: the term sits at its cap 2u; the layer's binding
terms) and ``beyond_one_step`` (delta > 2u: requant_flip_bound's one-step derivation does not hold there; elements
move by about delta, so 2u understates).

The counterfactuals are arithmetic on the recorded lines only: they say whether correcting a flagged term can move
``derived`` at all. They are never a tol: the derived bound comes from the stage bounds alone (roles/layer_architect.md
step 4); never set it from these numbers or from the control peaks.
"""
from __future__ import annotations

import ast
import argparse
import json
import math
import os
import re
import sys

SCHEMA = "mk.derivation_hint/1"
LABEL = "hint:derivation_unrepeated_act_quant"
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
U32 = 2.0 ** -24
FLIP_RE = re.compile(r"^(?P<what>.*) rounds to (?P<fmt>\S+) a value off by delta=(?P<d>" + NUM + r") \(not repeated by "
                     r"the reference\): p<=min\(1, delta/u\)=(?P<p>" + NUM + r") of the elements move one step "
                     r"<=2u=(?P<u2>" + NUM + r"); the next sum: sqrt\(p\)\*2u=(?P<v>" + NUM + r") \(replaces delta\)$")
SAFETY_RE = re.compile(r"^x(?P<k>" + NUM + r") safety -> tol (?P<tol>" + NUM + r")")
SCALE_RE = re.compile(r"^x(?P<k>" + NUM + r"): ")
ROUND_RE = re.compile(r"(?:rounded to (?P<f1>[\w]+): u=|truncated to (?P<f2>[\w]+): one ulp)")
TAIL_RE = re.compile(r"=(?P<v>" + NUM + r")\)?\s*$")
U32_RE = re.compile(r"<=\s*(?P<n>\d+)\s*u_fp32\s*$")
ACT_KW = {"scale_op": "act_scale_op", "q_op": "act_q_op", "fp8_max": "act_max", "eps": "act_eps",
          "act_group": "act_group", "fmt": "act_fmt", "group": "act_group"}
ACT_CALLS = ("fp8_block_linear", "act_quant_fp8", "mxfp4_qdq", "act_quant_mxfp4")
ACT_PARAM_KEYS = ("act_fmt", "act_group", "act_scale", "act_scale_op", "act_q_op", "act_max", "act_eps")
FLIP_FMTS = ("fp8", "fp4")
REL = 0.006          # the lines print 3 significant digits


def _read_json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------------------
# the derivation lines -> a term tree
# ---------------------------------------------------------------------------

def parse_line(i, s):
    """One derivation line -> a term dict (kind: flip | round | acc | scale | safety | note)."""
    s = str(s)
    m = FLIP_RE.match(s)
    if m:
        return {"idx": i, "kind": "flip", "what": m["what"], "fmt": m["fmt"], "delta": float(m["d"]),
                "p": float(m["p"]), "u": float(m["u2"]) / 2.0, "value": float(m["v"]), "line": s}
    m = SAFETY_RE.match(s)
    if m:
        return {"idx": i, "kind": "safety", "k": float(m["k"]), "tol": float(m["tol"]), "line": s}
    m = SCALE_RE.match(s)
    if m:
        return {"idx": i, "kind": "scale", "k": float(m["k"]), "line": s}
    m = ROUND_RE.search(s)
    t = TAIL_RE.search(s)
    if m and t:
        return {"idx": i, "kind": "round", "fmt": m["f1"] or m["f2"], "value": float(t["v"]), "line": s}
    if t:
        return {"idx": i, "kind": "acc", "value": float(t["v"]), "line": s}
    m = U32_RE.search(s)
    if m:
        return {"idx": i, "kind": "acc", "value": int(m["n"]) * U32, "line": s}
    if s.startswith("exact:"):
        return {"idx": i, "kind": "acc", "value": 0.0, "line": s}
    return {"idx": i, "kind": "note", "value": 0.0, "line": s}   # unvalued (an fp32 step: <= a few u_fp32) or text


def _close(a, b):
    return abs(a - b) <= max(REL * max(abs(a), abs(b)), 2e-9)


def build_tree(lines):
    """The ``Bound`` arithmetic replayed: top-level nodes (each flip holds the suffix it replaced as children),
    the scale factors in order, and the lines past the safety line. A flip's children are the LONGEST suffix of the
    current level that sums to its printed delta (``unresolved`` when none does: it then replaces nothing)."""
    level, factors, tail, safety = [], [], [], None
    for i, s in enumerate(lines or []):
        t = parse_line(i, s)
        if safety is not None:
            tail.append(t)
            continue
        if t["kind"] == "safety":
            safety = t
            factors.append(t["k"])
            continue
        if t["kind"] == "scale":
            factors.append(t["k"])
            continue
        if t["kind"] == "flip":
            best, acc = None, 0.0
            for j in range(len(level) - 1, -1, -1):
                acc += level[j]["value"]
                if _close(acc, t["delta"]):
                    best = j
                elif acc > t["delta"] * (1 + REL) + 2e-9:
                    break
            if best is None and _close(t["delta"], 0.0):
                best = len(level)
            t["children"] = level[best:] if best is not None else []
            t["unresolved"] = best is None
            level = (level[:best] if best is not None else level) + [t]
            continue
        level.append(t)
    return {"nodes": level, "factors": factors, "safety": safety, "tail": tail}


def _walk(nodes):
    for n in nodes:
        yield n
        if n["kind"] == "flip":
            yield from _walk(n["children"])


def flip_value(delta, u):
    p = min(1.0, max(delta, 0.0) / u)
    return math.sqrt(p) * 2 * u


def evaluate(tree, drop=(), strip=()):
    """derived recomputed from the tree. ``drop``: line indices whose term is removed (a flip removed means the
    reference repeats that rounding on an identical input: no term, and its upstream is not carried either).
    ``strip``: flip indices whose delta loses its direct plain-rounding children."""
    drop, strip = set(drop), set(strip)

    def val(n):
        if n["idx"] in drop:
            return 0.0
        if n["kind"] != "flip":
            return n["value"]
        if n.get("unresolved"):
            return n["value"]
        kids = [c for c in n["children"] if not (n["idx"] in strip and c["kind"] == "round")]
        return flip_value(sum(val(c) for c in kids), n["u"])

    v = sum(val(n) for n in tree["nodes"])
    for k in tree["factors"]:
        v *= k
    return v


# ---------------------------------------------------------------------------
# stages.json / ref_stages.py
# ---------------------------------------------------------------------------

def stage_index(stages):
    out = {}
    for st in (stages or {}).get("stages") or []:
        if isinstance(st, dict) and st.get("id"):
            out[str(st["id"])] = st
    return out


def act_params(st):
    op = ((st or {}).get("template") or {}).get("op_params") or {}
    return {k: op[k] for k in ACT_PARAM_KEYS if k in op} if op.get("act_fmt") else {}


def stages_of_flip(what, stages):
    """The stage ids a flip line names: an exact id token first, else an id the token prefixes (``down`` ->
    ``down_ar``), narrowed by ``of <port>`` to the stages that read that port, preferring stages with an act quant."""
    ids = list(stages)
    text = what.replace("'s", "")
    mentions = []      # (position, id): the stage the line names FIRST is the one whose act quant it is
    for mt in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", text):
        t = mt.group(0)
        exact = [i for i in ids if i == t]
        pref = [i for i in ids if len(t) >= 2 and i.startswith(t + "_")] if not exact else []
        for i in exact or pref:
            mentions.append((mt.start(), i))
    first = min((pos for pos, _ in mentions), default=None)
    hit = sorted({i for pos, i in mentions if pos == first})
    m = re.search(r"\bof (?:the )?(?:chain's )?([A-Za-z_][A-Za-z0-9_]*)", what)
    port = m.group(1) if m else None
    if port:
        readers = [i for i in ids if any((x or {}).get("name") == port for x in (stages[i].get("inputs") or []))]
        both = [i for i in hit if i in readers]
        if both:
            hit = both
        elif not hit:
            hit = readers
    act = [i for i in hit if act_params(stages[i])]
    return (act or hit), port


def _call_name(node):
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return None


def _kw_value(v):
    if isinstance(v, ast.Constant):
        return {"const": v.value}
    if isinstance(v, ast.Call) and len(v.args) >= 2 and isinstance(v.args[1], ast.Constant) \
            and isinstance(v.args[1].value, str):
        return {"op_param": v.args[1].value}
    return {"expr": ast.unparse(v) if hasattr(ast, "unparse") else "expr"}


def ref_act_quant(src):
    """Per stage id of ``ref_stages.py`` (source text, parsed, never run): the act-quant calls reachable from the
    stage's function (a def named like the stage, or the lambda / value of a dict entry keyed by it, through the
    module's own helper functions), with each keyword read from op_params or hard-coded."""
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    keyed = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, (ast.Lambda, ast.Name)):
                    keyed.setdefault(k.value, []).append(v)

    def direct(node):
        calls, names = [], set()
        for c in ast.walk(node):
            if isinstance(c, ast.Call):
                nm = _call_name(c)
                if nm in ACT_CALLS:
                    calls.append({"call": nm, "line": c.lineno,
                                  "kw": {k.arg: _kw_value(k.value) for k in c.keywords if k.arg}})
                elif nm:
                    names.add(nm)
        return calls, names

    memo = {}

    def reach(name, seen):
        if name in memo:
            return memo[name]
        if name in seen or name not in funcs:
            return []
        seen = seen | {name}
        calls, names = direct(funcs[name])
        out = list(calls)
        for nm in sorted(names):
            out += reach(nm, seen)
        memo[name] = out
        return out

    def of_stage(sid):
        out = list(reach(sid, frozenset())) if sid in funcs else []
        for v in keyed.get(sid, []):
            if isinstance(v, ast.Name):
                out += reach(v.id, frozenset())
            else:
                calls, names = direct(v)
                out += calls
                for nm in sorted(names):
                    out += reach(nm, frozenset())
        uniq, seen = [], set()
        for c in out:
            key = (c["call"], c["line"])
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        return uniq

    return of_stage


def stage_ref_report(sid, st, of_stage):
    """The act quant of one stage: knowledge-table op_params vs ref_stages.py's calls."""
    want = act_params(st)
    calls = of_stage(sid) if of_stage else []
    reads, hard, mismatch = set(), {}, {}
    for c in calls:
        for kw, v in c["kw"].items():
            key = ACT_KW.get(kw)
            if not key:
                continue
            if "op_param" in v:
                reads.add(v["op_param"])
            elif "const" in v:
                hard[key] = v["const"]
                if key in want and not _same(v["const"], want[key]):
                    mismatch[key] = {"ref_stages": v["const"], "op_params": want[key], "line": c["line"]}
    return {"stage": sid, "op_params": want, "act_quant_calls": [{"call": c["call"], "line": c["line"]} for c in calls],
            "repeats_act_quant": bool(calls), "reads_op_params": sorted(reads), "hard_coded": hard,
            "mismatch": mismatch, "template": bool((st or {}).get("template"))}


def _same(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def _load_refs(C):
    try:
        with open(os.path.join(C, "ref_stages.py")) as fh:
            return ref_act_quant(fh.read()), None
    except (OSError, SyntaxError, ValueError) as e:
        return None, f"ref_stages.py not parsed: {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# diagnose
# ---------------------------------------------------------------------------

def carried_past(n, top, flips):
    """The later flips of the same level (the top level, or the children of the flip that replaced ``n``) that
    ``n``'s result is carried around: it sits before them, they did not take it into their delta."""
    level = top
    for h in flips:
        if any(c is n for c in h["children"]):
            level = h["children"]
            break
    pos = [k for k, c in enumerate(level) if c is n]
    return [c for c in level[pos[0] + 1:] if c["kind"] == "flip"] if pos else []


def calibration_trigger(cal, derived):
    """Why the hint applies (empty: it does not): calibrate failed with weak controls, and derived binds the layer
    tol or exceeds 4 x measured (the derivation, not the measurement, sets the margin there)."""
    if not isinstance(cal, dict) or cal.get("ok", True) is not False or not cal.get("weak_controls"):
        return []
    d = cal.get("derivation") or {}
    der = d.get("derived", derived)
    meas = d.get("measured")
    why = []
    if isinstance(der, (int, float)) and isinstance(meas, (int, float)) and der > 4 * meas:
        why.append(f"derived {der:.4g} > 4 x measured {4 * meas:.4g}")
    lt = cal.get("layer_tol")
    if isinstance(der, (int, float)) and isinstance(lt, (int, float)) and _close(lt, der):
        why.append(f"layer_tol {lt:.4g} = derived")
    for n, w in sorted((cal.get("weak_controls") or {}).items()):
        for kind, pk in sorted(((w or {}).get("peaks") or {}).items()):
            if isinstance(pk, dict) and isinstance(der, (int, float)) and _close(float(pk.get("tol") or 0), der):
                why.append(f"weak control {n}: its {kind} peak {pk.get('err')} is judged at tol {pk.get('tol'):.4g} "
                           "= derived")
    return why


def diagnose(C, cal_path=None):
    stages = _read_json(os.path.join(C, "stages.json"), {}) or {}
    nm = stages.get("numerics") or {}
    lines = nm.get("layer_derivation") or []
    derived = nm.get("layer_derived")
    cal = _read_json(cal_path or os.path.join(C, "calibration.json"))
    S = stage_index(stages)
    of_stage, ref_err = _load_refs(C)
    tree = build_tree(lines)
    base = evaluate(tree)
    replay_ok = isinstance(derived, (int, float)) and derived > 0 and _close(base, derived) and not any(
        n.get("unresolved") for n in _walk(tree["nodes"]) if n["kind"] == "flip")
    out = {"schema": SCHEMA, "ok": True, "command": "diagnose", "contract": C, "derived": derived,
           "replayed": base, "replay_ok": replay_ok, "trigger": calibration_trigger(cal, derived),
           "flags": [], "notes": [], "terms": [], "counterfactual": {}, "refs_error": ref_err}
    if not lines:
        out["why"] = "stages.json has no numerics.layer_derivation"
        return out
    allnodes = [n for n in _walk(tree["nodes"]) if n["kind"] != "note"]
    # contribution of each term: derived without it
    for n in allnodes:
        wo = evaluate(tree, drop=[n["idx"]])
        out["terms"].append({"line": n["idx"], "kind": n["kind"], "value": n["value"], "without": wo,
                             "contribution": base - wo, "text": n["line"][:200]})
    out["terms"].sort(key=lambda t: (-t["contribution"], t["line"]))
    # flags
    flips = [n for n in allnodes if n["kind"] == "flip"]
    top = tree["nodes"]
    strip_ids, bypass_ids = [], []
    for n in flips:
        low = n["what"].lower()
        is_act = n["fmt"].startswith(FLIP_FMTS) or "act quant" in low or "activation" in low
        sids, port = stages_of_flip(n["what"], S)
        refs = [stage_ref_report(s, S[s], of_stage) for s in sids] if of_stage else []
        base_flag = {"line": n["idx"], "what": n["what"], "fmt": n["fmt"], "delta": n["delta"], "p": n["p"],
                     "term": n["value"], "stages": sids, "port": port,
                     "op": "dynamic activation quant (per-token group) before the GEMM" if is_act else "re-rounding",
                     "op_params": {s: act_params(S[s]) for s in sids}, "reference": refs}
        rounds = sum(c["value"] for c in n["children"] if c["kind"] == "round")
        if is_act and not n.get("unresolved") and n["delta"] > 0 and rounds >= 0.5 * n["delta"]:
            strip_ids.append(n["idx"])
            d2 = sum(c["value"] for c in n["children"] if c["kind"] != "round")
            f = dict(base_flag, flag="repeated_rounding_in_delta",
                     rounds_in_delta=rounds, delta_without_rounds=d2, term_without_rounds=flip_value(d2, n["u"]),
                     derived_if_fixed=evaluate(tree, strip=[n["idx"]]) if replay_ok else None,
                     rounds=[c["line"][:160] for c in n["children"] if c["kind"] == "round"],
                     fix=("requant_flip_bound counts in delta only what the reference does NOT repeat; "
                          + ("ref_stages.py repeats this act quant (" + ", ".join(
                              f"{r['stage']}: {r['act_quant_calls'][0]['call']} line {r['act_quant_calls'][0]['line']}"
                              + (f" reading op_params {r['reads_op_params']}" if r['reads_op_params'] else "")
                              for r in refs if r["repeats_act_quant"]) + ") and "
                             if any(r["repeats_act_quant"] for r in refs) else
                             "if ref_stages.py repeats this act quant with the stage's op_params (it does not "
                             "now: reproduce it with L.act_quant_fp8 / L.fp8_block_linear reading _OP(sid, 'act_*')) "
                             "and ")
                          + "stores the input port in the same format as the native, the plain roundings in its "
                          "delta are not a term: delta is the unrepeated part (accumulation order / fp32 steps, an "
                          "earlier flip's output)"))
            out["flags"].append(f)
        skipped = carried_past(n, top, flips)
        if is_act and skipped and replay_ok:
            bypass_ids.append(n["idx"])
            out["flags"].append(dict(base_flag, flag="bypasses_flip", carried_past=[g["what"] for g in skipped],
                                     derived_if_dropped=evaluate(tree, drop=[n["idx"]]),
                                     fix=("this flip's result is added after the later flip(s) "
                                          + "; ".join(repr(g["what"]) for g in skipped)
                                          + " instead of inside their delta: if its error reaches them through "
                                          "their input (the same chain), it belongs in their upstream (compose it "
                                          "before them; requant_flip_bound replaces what reaches it); a genuinely "
                                          "parallel branch stays, say so in the derivation")))
        if n["p"] >= 1.0 - 1e-12:
            out["notes"].append({"note": "saturated", "line": n["idx"], "what": n["what"], "fmt": n["fmt"],
                                 "delta": n["delta"], "term": n["value"], "stages": sids,
                                 "unsaturated_below": n["u"],
                                 "why": f"p = 1: the term is at its cap 2u = {2 * n['u']:.3g}; it moves only when "
                                        f"delta drops below u = {n['u']:.3g}"})
        if n["delta"] > 2 * n["u"] * (1 + REL):
            out["notes"].append({"note": "beyond_one_step", "line": n["idx"], "what": n["what"], "fmt": n["fmt"],
                                 "delta": n["delta"], "two_u": 2 * n["u"],
                                 "why": "delta > 2u: requant_flip_bound's one-step derivation does not hold (elements "
                                        "move by about delta, not one step): the 2u term understates there"})
    cf = {"none": base} if replay_ok else {}
    if not replay_ok:
        strip_ids, bypass_ids = [], []     # the lines do not compose to derived: no structural claim, no totals
    if strip_ids:
        cf["strip_repeated_rounds"] = evaluate(tree, strip=strip_ids)
    if bypass_ids:
        cf["drop_bypassing"] = evaluate(tree, drop=bypass_ids)
    if strip_ids or bypass_ids:
        cf["both"] = evaluate(tree, strip=strip_ids, drop=bypass_ids)
    out["counterfactual"] = cf
    if not replay_ok:
        out["terms"] = []
    out["binding"] = [t for t in out["terms"] if t["contribution"] > 1e-9][:5]
    out["hint"] = hint_text(out, cal)
    out["label"] = LABEL if out["flags"] else None
    return out


def _peaks_text(cal):
    txt = []
    for n, w in sorted(((cal or {}).get("weak_controls") or {}).items()):
        for kind, pk in sorted(((w or {}).get("peaks") or {}).items()):
            if isinstance(pk, dict):
                txt.append(f"{n} {kind} peak {pk.get('err')} at tol {pk.get('tol'):.4g}")
    return txt


def hint_text(rep, cal):
    """The human lines (also the doctor's hint)."""
    out = []
    if rep["trigger"]:
        out.append("calibrate: " + "; ".join(rep["trigger"]) + ": the derivation, not measured, sets the margin "
                   "here; a lower measured cannot catch the control")
    if not rep["replay_ok"]:
        out.append(f"layer_derivation replay {rep['replayed']:.4g} != layer_derived {rep['derived']}: the lines do "
                   "not compose to the recorded value as one chain (several branches, or terms without a number): only "
                   "the per-line flags below, no contributions or counterfactual totals")
    for f in rep["flags"]:
        st = ", ".join(f["stages"]) or "?"
        if f["flag"] == "repeated_rounding_in_delta":
            out.append(f"[{f['flag']}] line {f['line']} ({st}, {f['op']}, op_params "
                       f"{json.dumps(f['op_params'], sort_keys=True)}): '{f['what']}' delta={f['delta']:.3g} of which "
                       f"{f['rounds_in_delta']:.3g} are plain roundings; without them delta={f['delta_without_rounds']:.3g}, "
                       f"term {f['term']:.3g} -> {f['term_without_rounds']:.3g}"
                       + (f", derived {rep['derived']:.4g} -> {f['derived_if_fixed']:.4g}"
                          if f.get("derived_if_fixed") is not None else "") + f". {f['fix']}")
        else:
            out.append(f"[{f['flag']}] line {f['line']} ({st}): '{f['what']}' (term {f['term']:.3g}) is carried past "
                       f"{f['carried_past']}; derived without it {f['derived_if_dropped']:.4g}. {f['fix']}")
    cf = rep.get("counterfactual") or {}
    if len(cf) > 1:
        out.append("all flagged terms corrected: derived " + ", ".join(f"{k} {v:.4g}" for k, v in cf.items()))
    sat = [n for n in rep["notes"] if n["note"] == "saturated"]
    if sat:
        out.append("saturated flips (p = 1, the terms that bind derived): " + "; ".join(
            f"line {n['line']} '{n['what']}' delta {n['delta']:.3g} >= u {n['unsaturated_below']:.3g}" for n in sat))
    pk = _peaks_text(cal)
    if pk and rep["flags"]:
        out.append("weak-control peaks (calibration.json; never set derived from them): " + "; ".join(pk))
    if rep["flags"]:
        out.append("Correct only terms that break requant_flip_bound's rules (re-derive with ref_stage_lib, re-run "
                   "check-refs and calibrate); never drop a term the reference does not repeat and never fit derived "
                   "to measured or to a control.")
    return out


# ---------------------------------------------------------------------------
# refs
# ---------------------------------------------------------------------------

def refs_check(C):
    stages = _read_json(os.path.join(C, "stages.json"), {}) or {}
    S = stage_index(stages)
    of_stage, err = _load_refs(C)
    out = {"schema": SCHEMA, "ok": True, "command": "refs", "contract": C, "warnings": [], "stages": [],
           "refs_error": err}
    if of_stage is None:
        return out
    for sid, st in S.items():
        rep = stage_ref_report(sid, st, of_stage)
        if not rep["op_params"] and not rep["hard_coded"]:
            continue
        out["stages"].append(rep)
        if rep["op_params"] and not rep["repeats_act_quant"]:
            out["warnings"].append(f"{sid}: its op_params hold an activation quant ({rep['op_params'].get('act_fmt')}, "
                                   f"group {rep['op_params'].get('act_group')}, scale_op "
                                   f"{rep['op_params'].get('act_scale_op')}, q_op {rep['op_params'].get('act_q_op')}) "
                                   "but ref_stages.py calls no act quant for it (L.fp8_block_linear / "
                                   "L.act_quant_fp8): the reference does not repeat it, so the derivation must carry "
                                   "it as a requant_flip term, or reproduce it from _OP(sid, 'act_*')")
        for key, mm in sorted(rep["mismatch"].items()):
            out["warnings"].append(f"{sid}: ref_stages.py line {mm['line']} hard-codes {key}={mm['ref_stages']!r}; "
                                   f"the knowledge-table op_params say {mm['op_params']!r} (read it with "
                                   f"_OP('{sid}', '{key}'))")
        if rep["template"] and rep["hard_coded"] and not rep["mismatch"]:
            out["warnings"].append(f"{sid}: ref_stages.py hard-codes act-quant switches {sorted(rep['hard_coded'])} "
                                   "of a template stage (equal to op_params now): read them from stages.json")
        if not rep["op_params"] and rep["hard_coded"]:
            out["warnings"].append(f"{sid}: ref_stages.py hard-codes an act quant {rep['hard_coded']} and the stage "
                                   "has no act_* op_params to check it against: name the backend source of each "
                                   "switch in the stage note")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("diagnose")
    p.add_argument("--contract", required=True)
    p.add_argument("--calibration", default=None)
    p.add_argument("--quiet", action="store_true", help="only the JSON line")
    p = sub.add_parser("refs")
    p.add_argument("--contract", required=True)
    p.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    try:
        C = os.path.abspath(a.contract)
        if a.cmd == "diagnose":
            rep = diagnose(C, a.calibration)
            if not a.quiet:
                for s in rep.get("hint") or []:
                    print("DERIVATION_HINT: " + s)
        else:
            rep = refs_check(C)
            if not a.quiet:
                for s in rep["warnings"]:
                    print("REFS_ACT_QUANT: " + s)
        print(json.dumps(rep, sort_keys=True, default=str))
        return 0
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "crashed": True, "error": f"{type(e).__name__}: {e}"}))
        return 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True      # the CLI process only (an import leaves the process settings alone)
    sys.exit(main())
