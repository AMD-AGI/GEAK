#!/usr/bin/env python3
"""The Contract verdict (Module B judge, pinned): OLD ``contract_stage.py finish`` minus the stage-smoke items, plus the
meta_patch (O-5, S-18) and the S-11 / G-7 records.  # new: judge_specs.md §5

Finish list (OLD ``cmd_finish``:4436, judge_inventory §2.2): F1-F3 check-refs ok on all steps and F5-F7 calibrate ok on
all steps are recomputed by the same cold process; F9 holds by construction (``meta_patch``); F15 native sources;
F16 template keep (+ kv_write keep, J-P5); F18 refusals; F24 gate consistency (judge_options.gate_consistency); F26 tv
record (judge_options.tv_record, default on: N-2). Removed (signed S-SMOKE / route=direct): F11 / F12 / F13 / F23
(stage dirs, smoke, op_spec); retired by the cold protocol: F4 / F8 / F14 / F17 / F19-F22; F25 moved to the direct gate
(S-14). Stricter, AUTONOMY 2026-12-22: N-6 (a requant flip term outside the library's one-step range is refused),
N-7 (``layer_derived > derived_mech`` is a problem, judge_options.derived_checked default on).
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ref_lib as RL  # noqa: E402
import tol_rule as TR  # noqa: E402

C = json.load(open(os.path.join(HERE, "CONSTANTS.json")))
_json, stage_list, refs_sha, _lib, ar_stage_ids = RL._json, RL.stage_list, RL.refs_sha, RL._lib, RL.ar_stage_ids
# new: MKSLIM-J2 (were copies of OLD contract_gate_report.py:is_count_numerics:63 / name_edges:81, AST-identical to
# ref_lib's contract_stage.py:1263 / :2068 bodies, docstrings aside): one pinned body each
is_count_numerics, name_edges = RL.is_count_numerics, RL.name_edges
# from: kernel_workflow/layer/scripts/contract_gate_report.py:WEAK_DERIVED_OVER_MECH:45 @044c6464 cut: value bound from CONSTANTS.json
WEAK_DERIVED_OVER_MECH = float(C["WEAK_DERIVED_OVER_MECH"])
MEASURED_X, NOISE_X = TR.MEASURED_X, TR.NOISE_X
# new: S-SMOKE the finish items of this judge (the removed / retired ones are not code paths)
FINISH_ITEMS = ("F1", "F2", "F3", "F5", "F6", "F7", "F9", "F10", "F15", "F16", "F18", "F24", "F26",
                "N-6", "N-7", "S-11", "S-12")


# from: kernel_workflow/layer/scripts/derivation_hint.py:NUM:50 @044c6464
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


# from: kernel_workflow/layer/scripts/derivation_hint.py:FLIP_RE:52 @044c6464
FLIP_RE = re.compile(r"^(?P<what>.*) rounds to (?P<fmt>\S+) a value off by delta=(?P<d>" + NUM + r") \(not repeated by "
                     r"the reference\): p<=min\(1, delta/u\)=(?P<p>" + NUM + r") of the elements move one step "
                     r"<=2u=(?P<u2>" + NUM + r"); the next sum: sqrt\(p\)\*2u=(?P<v>" + NUM + r") \(replaces delta\)$")


# from: kernel_workflow/layer/scripts/derivation_hint.py:REL:65 @044c6464
REL = 0.006          # the lines print 3 significant digits


# from: kernel_workflow/layer/scripts/contract_stage.py:SKIP_PREFIXES:3896 @044c6464
SKIP_PREFIXES = ("derive rejects:", "resolve fails:", "cut changed:", "no template:", "fit fails:")


# from: kernel_workflow/layer/scripts/contract_stage.py:_skip_problem:3899 @044c6464
def _skip_problem(st, final_ids):
    """None when ``st`` carries a checkable ``template_skip``, else what is wrong with it."""
    s = st.get("template_skip")
    if not isinstance(s, str) or not s.strip():
        return (f"stage {st.get('id')}: no template and no template_skip (say why, starting with one of "
                f"{list(SKIP_PREFIXES)})")
    low = s.strip().lower()
    pre = next((p for p in SKIP_PREFIXES if low.startswith(p)), None)
    if pre is None:
        return f"stage {st.get('id')}: template_skip {s!r} does not start with one of {list(SKIP_PREFIXES)}"
    rest = s.strip()[len(pre):].strip()
    if not rest:
        return f"stage {st.get('id')}: template_skip {s!r} gives no reason after {pre!r}"
    if pre == "cut changed:":
        ids = [x for x in re.split(r"[\s,;]+", rest) if x]
        unknown = [x for x in ids if x not in final_ids]
        if not ids or unknown:
            return (f"stage {st.get('id')}: template_skip 'cut changed:' must list the new stage ids of "
                    f"stages.json (unknown: {unknown or ids})")
    return None


# new: M2-2 the template library is method code (layer-contract/tools/stage_templates.py + knowledge/op_templates):
# the judge never imports it, it asks it in a subprocess (JSON in, JSON out)
def _st_call(expr, **kw):
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import stage_templates as ST; "
            "kw = json.loads(sys.argv[2]); print('ST_JSON ' + json.dumps(" + expr + ", default=str))")
    p = subprocess.run([sys.executable, "-B", "-c", code, RL.TOOLS, json.dumps(kw, default=str)],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=600)
    line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith("ST_JSON ")), None)
    if p.returncode or line is None:
        raise RuntimeError(f"stage_templates: exit {p.returncode}: {p.stdout[-600:]}")
    return json.loads(line[len("ST_JSON "):])


# from: kernel_workflow/layer/scripts/contract_stage.py:_template_derives:3921 @044c6464 cut: stage_templates.match run in a subprocess (_st_call, M2-2)
def _template_derives(st, req, widths):
    """``(ok, reasons)``: does the template request ``req`` resolve and derive on stage ``st``'s own ports
    (``stage_templates.match``, CPU)? ``(None, [why])`` when the check itself cannot run."""
    try:
        req = dict(req or {})
        gfx = (req.get("deploy") or {}).get("gfx") or "gfx942"
        fw = (req.get("backend") or "").rpartition("/")[0] or "vllm"
        ospec = {"inputs": st.get("inputs") or [], "outputs": st.get("outputs") or [],
                 "weights": st.get("weights") or [], "widths": widths or [1], "tp": st.get("tp", 1),
                 **({"allreduce": dict(st["allreduce"])} if isinstance(st.get("allreduce"), dict) else {})}
        r = _st_call("ST.match(kw['st'], kw['ospec'], kw['ctx'])", st=dict(st, template=req), ospec=ospec,
                     ctx={"gfx": gfx, "framework": fw})
    except Exception as e:  # a request this check cannot evaluate is not evidence either way
        return None, [f"{type(e).__name__}: {e}"]
    if r is None:
        return None, ["no template request"]
    return bool(r.get("ok")), list(r.get("reasons") or [])


# from: kernel_workflow/layer/scripts/contract_stage.py:_resolve_fails:3943 @044c6464 cut: stage_templates._resolve run in a subprocess (_st_call, M2-2)
def _resolve_fails(req):
    """The backend table's reasons for ``req`` (empty: it resolves)."""
    try:
        return _st_call("ST._resolve(kw['req'], kw['fw'])[2]", req=dict(req or {}),
                        fw=(req.get("backend") or "").rpartition("/")[0] or "vllm")
    except Exception as e:
        return [f"{type(e).__name__}: {e}"]


# from: kernel_workflow/layer/scripts/contract_stage.py:_fit_fails_problem:3954 @044c6464
def _fit_fails_problem(contract, sid, req):
    """None when ``C/fit_params.json`` backs a ``fit fails:`` skip of stage ``sid`` (its record is ``uncovered``
    for the draft's template op, and the file was written for the current ref_stages.py / stages.json), else
    the problem."""
    if not contract:
        return f"stage {sid}: template_skip 'fit fails:' cannot be checked here (no contract dir)"
    fp = _json(os.path.join(os.path.abspath(contract), FIT_FILE))
    if not isinstance(fp, dict):
        return (f"stage {sid}: template_skip says fit fails, but there is no {FIT_FILE}: run contract_stage.py "
                f"fit-params (it records the stages no template switch reproduces)")
    rec = (fp.get("stages") or {}).get(sid) or {}
    if rec.get("status") != "uncovered":
        return (f"stage {sid}: template_skip says fit fails, but {FIT_FILE} records the stage "
                f"{rec.get('status') or 'not at all'!r}, not 'uncovered'")
    if req.get("op") and rec.get("op") != req.get("op"):
        return (f"stage {sid}: template_skip says fit fails, but {FIT_FILE} fitted template {rec.get('op')!r}, "
                f"not the draft's {req.get('op')!r}")
    if fp.get("refs_sha_after") != refs_sha(contract):
        return (f"stage {sid}: template_skip says fit fails, but {FIT_FILE} was written for another "
                f"ref_stages.py / stages.json: re-run fit-params (it carries the stage's uncovered record forward)")
    return None


# from: kernel_workflow/layer/scripts/contract_stage.py:_verified_skip:3977 @044c6464
def _verified_skip(sid, d, f, widths, contract=None):
    """None when the final stage ``f``'s ``template_skip`` for the draft's request ``d["template"]`` holds up
    when re-checked by script, else the problem. ``derive rejects:`` re-runs the draft's request on the final
    stage's ports, ``resolve fails:`` re-resolves it; ``no template:`` is not a reason for a stage whose draft
    request derives (the draft proved a library template covers it -- e.g. a backend that runs router and
    experts in one monolithic call: both templates are read off that call)."""
    req = d.get("template") or {}
    low = (f.get("template_skip") or "").strip().lower()
    if low.startswith("derive rejects:"):
        ok, _ = _template_derives(f, req, widths)
        if ok:
            return (f"stage {sid}: template_skip says derive rejects it, but the draft's request "
                    f"{req.get('op')!r} resolves and derives on the stage's ports in stages.json: keep the template")
    elif low.startswith("resolve fails:"):
        if not _resolve_fails(req) and req.get("backend"):
            return (f"stage {sid}: template_skip says resolve fails, but the draft's request {req.get('op')!r} "
                    f"resolves on {req.get('backend')}: keep the template")
    elif low.startswith("no template:"):
        ok, _ = _template_derives(d, req, widths)
        if ok:
            return (f"stage {sid}: 'no template:' but the draft's request {req.get('op')!r} resolves and derives "
                    f"on the draft's ports (a library template covers this stage): keep the template, or give a "
                    f"checkable 'derive rejects:' / 'resolve fails:' / 'cut changed:' / 'fit fails:' reason")
    elif low.startswith("fit fails:"):
        return _fit_fails_problem(contract, sid, req)
    return None


# from: kernel_workflow/layer/scripts/contract_stage.py:template_keep_problems:4005 @044c6464
def template_keep_problems(contract):
    """``(problems, warnings)``: the final stages.json against the draft's (``draft_stages.json``).

    A stage the draft gave a ``template`` keeps one, or says why not in ``template_skip``; when the cut
    changed (other stage ids), every new stage requests a template or carries a ``template_skip``. A
    contract without a draft (written before ``contract_stage.py draft`` kept one) is not checked.

    The reasons are re-checked by script where they can be (``_verified_skip``): ``derive rejects:`` must
    really be rejected by the template's ``params.derive`` on the stage's ports, ``resolve fails:`` by the
    backend table, and ``no template:`` is refused for a stage whose draft request derives. A draft stage
    that requested a template which derives on its draft ports may not disappear (merged into another
    stage) unless a final stage splits it (``replaced_by``); one whose request does not derive may (a
    warning)."""
    contract = os.path.abspath(contract)
    draft = _json(os.path.join(contract, DRAFT_STAGES))
    if draft is None:
        return [], [f"no {DRAFT_STAGES}: the template keep check is skipped (contract not drafted by "
                    f"contract_stage.py draft)"]
    final_doc = _json(os.path.join(contract, "stages.json"), {}) or {}
    final = stage_list(final_doc)
    d_by = {s.get("id"): s for s in stage_list(draft)}
    f_by = {s.get("id"): s for s in final}
    widths = (final_doc.get("widths") if isinstance(final_doc, dict) else None) or draft.get("widths") or [1]
    problems, warnings = [], []
    for sid, d in d_by.items():
        f = f_by.get(sid)
        if d.get("template") and f is None:
            ok, why = _template_derives(d, d["template"], draft.get("widths") or widths)
            if ok:
                problems.append(f"stage {sid}: the draft's template request {(d['template'] or {}).get('op')!r} "
                                f"derives on the draft's ports, but stages.json has no stage {sid} (merged into "
                                f"another stage?): keep it as its own stage -- a backend that runs it in one call "
                                f"with its neighbour is not a reason, the tables map both templates onto that call")
            else:
                warnings.append(f"stage {sid}: dropped with its template request "
                                f"{(d['template'] or {}).get('op')!r}, which does not derive on the draft's ports "
                                f"({'; '.join(why)[:200]})")
            continue
        if not d.get("template") or f is None or f.get("replaced_by") or f.get("template"):
            continue
        p = _skip_problem(f, set(f_by)) or _verified_skip(sid, d, f, widths, contract=contract)
        if p:
            problems.append(p + f" (the draft requested template {(d['template'] or {}).get('op')!r})")
    if set(f_by) != set(d_by):
        for sid in sorted(set(f_by) - set(d_by)):
            f = f_by[sid]
            if f.get("replaced_by") or f.get("template"):
                continue
            p = _skip_problem(f, set(f_by))
            if p:
                problems.append(p + " (a stage the draft's cut does not have)")
    problems += kv_write_keep_problems(final)
    return problems, warnings


# from: kernel_workflow/layer/scripts/contract_stage.py:FIT_FILE:4060 @044c6464
FIT_FILE = "fit_params.json"


# from: kernel_workflow/layer/scripts/contract_stage.py:DELTA_FILE:4061 @044c6464
DELTA_FILE = "table_delta.json"


# from: kernel_workflow/layer/scripts/contract_stage.py:AR_KEY:4062 @044c6464
AR_KEY = "@allreduce.round"


# from: kernel_workflow/layer/scripts/contract_stage.py:AR_ORDER_KEY:4065 @044c6464
AR_ORDER_KEY = "@allreduce.order"


# from: kernel_workflow/layer/scripts/contract_stage.py:AR_FIELDS:4067 @044c6464
AR_FIELDS = {AR_KEY: "round", AR_ORDER_KEY: "order"}


# from: kernel_workflow/layer/scripts/contract_stage.py:_CANDIDATES:4068 @044c6464
_CANDIDATES = {}


# from: kernel_workflow/layer/scripts/contract_stage.py:ar_field_value:4071 @044c6464
def ar_field_value(st, key):
    """``st``'s value of an all-reduce switch key (``allreduce.round`` / ``allreduce.order``; the order absent =
    ``"exact"``), else None."""
    ar = st.get("allreduce") if isinstance(st.get("allreduce"), dict) else {}
    if key == AR_ORDER_KEY:
        return ar.get("order", "exact") if "round" in ar else None
    return ar.get(AR_FIELDS[key])


# from: kernel_workflow/layer/scripts/contract_stage.py:ar_order_values:4080 @044c6464
def ar_order_values(value):
    """The base orders an ``allreduce.order`` value can resolve to (a size bucket: every branch); None when
    malformed."""
    try:
        got = _lib().parse_order(value)
    except (ValueError, TypeError):
        return None
    if isinstance(got, str):
        return {got}
    _unit, rows, last = got
    return {o for _inc, _n, o in rows} | {last}


# from: kernel_workflow/layer/scripts/contract_stage.py:AR_DEFAULT_ORDERS:4095 @044c6464
AR_DEFAULT_ORDERS = ("exact", "rank_asc")


# from: kernel_workflow/layer/scripts/contract_stage.py:ar_order_warnings:4098 @044c6464
def ar_order_warnings(stages):
    """W8 check-refs / finish warnings about ``allreduce.order`` (records, never problems; a stage without
    ``allreduce.order`` gets none, so every pre-W8 Contract gets none):
    - an order without ``allreduce.round``: the reference and the templates ignore it (the float64 sum);
    - an order other than exact / rank_asc on a stage without a template: its fused / desc kernel must call
      ``allreduce_sum(..., order=...)`` (or add in that order inline), and no gate checks that."""
    out = []
    for st in stage_list(stages):
        ar = st.get("allreduce") if isinstance(st.get("allreduce"), dict) else {}
        if "order" not in ar or st.get("replaced_by"):
            continue
        sid, value = st.get("id"), ar["order"]
        if "round" not in ar:
            out.append(f"stage {sid}: allreduce.order {value!r} without allreduce.round is ignored (the reference "
                       f"sums in float64, a template refuses it at tp > 1): state allreduce.round too, or drop it")
            continue
        t = st.get("template")
        vals = ar_order_values(value)
        if not (isinstance(t, dict) and t.get("op")) and sid in ar_stage_ids([st]) and vals is not None \
                and not vals <= set(AR_DEFAULT_ORDERS):
            out.append(f"stage {sid}: allreduce.order {value!r} on a stage without a template: its fused / desc "
                       f"kernel must pass allreduce_sum(..., order=...) for this width (or add in that order "
                       f"inline); no gate checks it (the capture cannot see the order)")
    return out


# from: kernel_workflow/layer/scripts/contract_stage.py:template_candidates:4124 @044c6464 cut: stage_templates.load_params run in a subprocess (_st_call, M2-2); a record, never a verdict
def template_candidates(op):
    if op not in _CANDIDATES:
        try:
            c = _st_call("(lambda c: {k: list(v) for k, v in c.items()} if isinstance(c, dict) else {})("
                         "getattr(ST.load_params(kw['op']), 'CANDIDATES', None) if kw['op'] in ST.available() "
                         "else None)", op=op)
            _CANDIDATES[op] = {k: tuple(v) for k, v in c.items()} if isinstance(c, dict) else {}
        except Exception:  # noqa: BLE001  (a record; never a verdict)
            _CANDIDATES[op] = {}
    return dict(_CANDIDATES[op])


# from: kernel_workflow/layer/scripts/contract_stage.py:stage_switch_keys:4143 @044c6464
def stage_switch_keys(st, cands):
    """The CANDIDATES keys that apply to stage ``st``: an op_params key it holds, ``@allreduce.round`` when the
    stage has ``allreduce.round``, or (W8) ``@allreduce.order`` when it has ``allreduce.round`` and
    ``allreduce.order`` (fit-params adds the order key for a stage without one only when run-local probe evidence
    names it: ``--ar-probe``)."""
    op_params = ((st.get("template") or {}).get("op_params") or {})
    ar = st.get("allreduce") if isinstance(st.get("allreduce"), dict) else {}
    return [k for k in cands if (k == AR_KEY and "round" in ar)
            or (k == AR_ORDER_KEY and "round" in ar and "order" in ar)
            or (k not in AR_FIELDS and k in op_params)]


# from: kernel_workflow/layer/scripts/contract_stage.py:template_binding:4155 @044c6464
def template_binding(contract, stages, reads):
    """``(record, warnings)``: per stage with a ``template``, which of its template's CANDIDATES switches the
    reference read through ``ref_stage_lib.TemplateParams`` (``read``) and which it never did (``unread``), and a
    warning naming the template stages that read none -- fit-params cannot vary a switch the reference hard-codes.
    A record only. ``(None, [])`` for the untouched draft reference (``draft_ref_stages.py``: the emitters write
    literals) and for a contract without template stages."""
    contract = os.path.abspath(contract)
    try:
        with open(os.path.join(contract, "ref_stages.py"), "rb") as fh:
            ref = fh.read()
        with open(os.path.join(contract, DRAFT_REF), "rb") as fh:
            if fh.read() == ref:
                return None, []
    except OSError:
        pass
    rec, none_read = {}, []
    for st in stage_list(stages):
        t = st.get("template")
        if not isinstance(t, dict) or not t.get("op") or st.get("replaced_by"):
            continue
        keys = stage_switch_keys(st, template_candidates(t["op"]))
        read = [k for k in keys if (st.get("id"), k) in reads]
        rec[st.get("id")] = {"op": t["op"], "read": read, "unread": [k for k in keys if k not in read]}
        if keys and not read:
            none_read.append(st.get("id"))
    if not rec:
        return None, []
    w = ([f"template stages {none_read}: ref_stages.py reads none of their template switches through "
          f"ref_stage_lib.TemplateParams (_OP), so fit-params cannot vary them (layer_architect step 3)"]
         if none_read else [])
    return rec, w


# from: kernel_workflow/layer/scripts/contract_stage.py:fit_summary:4188 @044c6464
def fit_summary(contract):
    """finish's record of fit-params (never a problem): ``{ran, file, table_delta, stages{sid: {status, changed}},
    consistent, warnings}``. ``consistent``: stages.json holds the selected value of every switch fit-params
    confirmed or changed. A warning when the draft reported a version mismatch and fit-params never ran, and
    one naming the stages fit-params kept because their old op_params pass check-refs (``skipped_refs_pass``)."""
    contract = os.path.abspath(contract)
    fp = _json(os.path.join(contract, FIT_FILE))
    vm = (_json(os.path.join(contract, "draft_report.json"), {}) or {}).get("version_mismatch") or []
    if not isinstance(fp, dict):
        w = ([f"the draft reported a version mismatch ({sorted({str((x or {}).get('table')) for x in vm})}) and "
              f"fit-params never ran: the table-derived op_params of those stages were not checked against the "
              f"capture"] if vm else [])
        return {"ran": False, "file": None, "table_delta": None, "stages": {}, "consistent": None, "warnings": w}
    by_id = {s.get("id"): s for s in stage_list(_json(os.path.join(contract, "stages.json"), {}) or {})}
    stages, consistent, w = {}, True, []
    for sid, r in (fp.get("stages") or {}).items():
        r = r or {}
        stages[sid] = {"status": r.get("status"), "changed": {k: [v.get("from"), v.get("to")]
                                                              for k, v in (r.get("changed") or {}).items()}}
        if r.get("status") in ("confirmed", "changed") and isinstance(r.get("selected"), dict):
            st = by_id.get(sid) or {}
            op_params = ((st.get("template") or {}).get("op_params") or {})
            ar = st.get("allreduce") if isinstance(st.get("allreduce"), dict) else {}
            for k, v in r["selected"].items():
                have = ar_field_value(st, k) if k == AR_ORDER_KEY else (ar.get("round") if k == AR_KEY
                                                                         else op_params.get(k))
                if have != v:
                    consistent = False
                    w.append(f"fit-params: stage {sid} {k} is {have!r} "
                             f"in stages.json, fit-params selected {v!r}")
    skipped = [sid for sid, r in (fp.get("stages") or {}).items() if (r or {}).get("status") == "skipped_refs_pass"]
    if skipped:
        # only the mismatched tables behind the skipped stages (the draft entry names the stage, or is its backend)
        tables = sorted({str((x or {}).get("table")) for x in vm for sid in skipped
                         if sid in ((x or {}).get("stages") or [])
                         or ((x or {}).get("table") and (x or {}).get("table")
                             == ((fp["stages"].get(sid) or {}).get("backend")))})
        w.append((f"version mismatch ({tables}), old op_params pass check-refs, not re-fitted: " if tables else
                  "old op_params pass check-refs, not re-fitted: ")
                 + f"stages {skipped} (fit_params=auto; fit-params --all re-fits them)")
    if fp.get("dry_run"):
        w.append(f"{FIT_FILE} is from a --dry-run: nothing was written")
    elif fp.get("refs_sha_after") != refs_sha(contract):
        w.append(f"ref_stages.py / stages.json changed after fit-params ({FIT_FILE} records other files)")
    return {"ran": True, "file": os.path.join(contract, FIT_FILE),
            "table_delta": os.path.join(contract, DELTA_FILE) if os.path.isfile(os.path.join(contract, DELTA_FILE))
            else None, "verdict": fp.get("verdict"), "stages": stages, "consistent": consistent, "warnings": w}


# from: kernel_workflow/layer/scripts/contract_stage.py:kv_write_keep_problems:4237 @044c6464
def kv_write_keep_problems(final):
    """P9 (docs/perf_tools.md): a stage that receives the KV cache (``kv: true``)
    keeps the ``kv_write`` declaration ``contract_draft`` gives it, or says in ``kv_write_skip`` why its call
    writes nothing (e.g. "the cache is written by stage qk_rope"). Without the declaration the stage gate
    never checks the write: a candidate that leaves the cache alone passes every single-step stage case and
    fails only in Fuse's multi-step sequences (mk_fast full_moe attn, 2026-11-14)."""
    out = []
    for f in final:
        if not f.get("kv") or f.get("replaced_by") or isinstance(f.get("kv_write") or f.get("state_write"), dict):
            continue
        s = f.get("kv_write_skip")
        if not isinstance(s, str) or not s.strip():
            out.append(f"stage {f.get('id')}: kv: true without kv_write (the stage gate cannot see whether the "
                       f"current token reaches the cache) and no kv_write_skip saying why this stage writes "
                       f"nothing")
    return out


# from: kernel_workflow/layer/scripts/contract_stage.py:_KV_SKIP_ADMITS_WRITE:4261 @044c6464
_KV_SKIP_ADMITS_WRITE = re.compile(r"\bdoes\s+write\b", re.I)


# from: kernel_workflow/layer/scripts/contract_stage.py:_kv_skip_stages:4264 @044c6464
def _kv_skip_stages(final):
    return [f for f in final if f.get("kv") and not f.get("replaced_by")
            and not isinstance(f.get("kv_write") or f.get("state_write"), dict)
            and isinstance(f.get("kv_write_skip"), str) and f["kv_write_skip"].strip()]


# from: kernel_workflow/layer/scripts/contract_stage.py:kv_write_skip_warnings:4270 @044c6464
def kv_write_skip_warnings(final):
    """Records (never problems): a ``kv_write_skip`` whose own text says the call DOES write (dev_la2 T08: "This
    call DOES write the layer's latent cache ..."): the declaration means "writes nothing", so the stage gate skips
    a write that exists."""
    return [f"stage {f.get('id')}: kv_write_skip says the call writes the cache ({f['kv_write_skip'][:120]!r}); "
            f"kv_write_skip means the call writes nothing -- the stage gate does not check this write"
            for f in _kv_skip_stages(final) if _KV_SKIP_ADMITS_WRITE.search(f["kv_write_skip"])]


# from: kernel_workflow/layer/scripts/contract_stage.py:REFUSALS_FILE:4355 @044c6464
REFUSALS_FILE = "refusals.json"


# from: kernel_workflow/layer/scripts/contract_stage.py:REFUSALS_SCHEMA:4356 @044c6464
REFUSALS_SCHEMA = "mk_refusals/1"


# from: kernel_workflow/layer/scripts/contract_stage.py:REFUSAL_FALLBACKS:4357 @044c6464
REFUSAL_FALLBACKS = ("native",)


# from: kernel_workflow/layer/scripts/contract_stage.py:load_refusals:4360 @044c6464
def load_refusals(contract):
    """``(refusals, problems)`` of ``C/refusals.json`` (design v3 §7.3 #1): ``{"schema": "mk_refusals/1",
    "refusals": [{"what", "reason", "fallback": "native"}]}``, written by the Contract (an empty list is a
    valid answer). Missing or malformed -> problems; handback.py builds support.json's refusals from it."""
    path = os.path.join(os.path.abspath(contract), REFUSALS_FILE)
    if not os.path.isfile(path):
        return [], [f"no {REFUSALS_FILE}: the Contract writes its refusals there (an empty list when it has none)"]
    doc = _json(path)
    if not isinstance(doc, dict) or doc.get("schema") != REFUSALS_SCHEMA or not isinstance(doc.get("refusals"), list):
        return [], [f"{REFUSALS_FILE} is not {{\"schema\": \"{REFUSALS_SCHEMA}\", \"refusals\": [...]}}"]
    out, problems = [], []
    for i, r in enumerate(doc["refusals"]):
        if not isinstance(r, dict):
            problems.append(f"{REFUSALS_FILE} refusals[{i}] is not an object")
            continue
        bad = [k for k in ("what", "reason") if not isinstance(r.get(k), str) or not r[k].strip()]
        if bad:
            problems.append(f"{REFUSALS_FILE} refusals[{i}]: no {'/'.join(bad)}")
        if r.get("fallback") not in REFUSAL_FALLBACKS:
            problems.append(f"{REFUSALS_FILE} refusals[{i}]: fallback {r.get('fallback')!r} (must be one of {REFUSAL_FALLBACKS})")
        if not bad:
            out.append({"what": r["what"].strip(), "reason": r["reason"].strip(), "fallback": r.get("fallback")})
    return (out if not problems else []), problems


# from: kernel_workflow/layer/scripts/contract_stage.py:_ar_fitted:2587 @044c6464
def _ar_fitted(st, lit, mode):
    """Did fit-params move stage ``st``'s ``allreduce.round`` from ``lit`` to ``mode`` (``allreduce.fit`` or
    ``template.fit`` ``fields["@allreduce.round"]``)? Then the reference's literal is the pre-fit value, as fit-params
    leaves ref_stages.py alone, and the difference is expected."""
    for holder in (st.get("allreduce"), st.get("template")):
        fit = holder.get("fit") if isinstance(holder, dict) else None
        f = ((fit.get("fields") or {}).get(AR_KEY) if isinstance(fit, dict) else None) or {}
        if isinstance(f, dict) and f.get("from") == lit and f.get("to") == mode:
            return True
    return False


# from: kernel_workflow/layer/scripts/contract_stage.py:ar_binding_warnings:2599 @044c6464
def ar_binding_warnings(notes, stages=None):
    """check-refs warnings from :func:`ref_stage_lib.ar_notes` (records, never problems). A stage whose
    stages.json records the move from the literal to its value (fit-params' ``allreduce.fit`` / ``template.fit``,
    :func:`_ar_fitted`) gets none."""
    by_id = {s.get("id"): s for s in stage_list(stages)} if stages is not None else {}
    return [f"stage {sid}: ref_stages.py rounds its all-reduce output with the literal {lit!r}, stages.json "
            f"allreduce.round is {mode!r}: the reference used stages.json (ref_stage_lib.round_to of an "
            f"L.allreduce result, W4.3)" for sid, (lit, mode) in sorted(notes.get("literal_differs", {}).items())
            if not (sid in by_id and _ar_fitted(by_id[sid], lit, mode))]


# from: kernel_workflow/layer/scripts/contract_stage.py:DRAFT_STAGES:3809 @044c6464
DRAFT_STAGES = "draft_stages.json"


# from: kernel_workflow/layer/scripts/contract_stage.py:DRAFT_REF:3811 @044c6464
DRAFT_REF = "draft_ref_stages.py"


# from: kernel_workflow/layer/scripts/contract_gate_report.py:WEAK_TOL_RATIO:43 @044c6464
WEAK_TOL_RATIO = 10.0          # tol_over_frozen at or above: weak


# from: kernel_workflow/layer/scripts/contract_gate_report.py:WEAK_MARGIN_DEPTH:44 @044c6464
WEAK_MARGIN_DEPTH = 2          # margin_depth at or below: weak


# from: kernel_workflow/layer/scripts/contract_gate_report.py:CONSISTENCY_EPS:47 @044c6464
CONSISTENCY_EPS = 1e-12


# from: kernel_workflow/layer/scripts/contract_gate_report.py:_stages:59 @044c6464
def _stages(doc):
    return doc.get("stages", []) if isinstance(doc, dict) else list(doc or [])


# from: kernel_workflow/layer/scripts/contract_gate_report.py:stage_rel_bound:68 @044c6464
def stage_rel_bound(stage):
    """The stage's largest relative-error tol (0.0 when it has none): a top-level ``numerics.tol`` or the largest
    per-output ``tol`` of the outputs that are not count / set metrics."""
    n = stage.get("numerics") or {}
    if isinstance(n.get("tol"), (int, float)) and not is_count_numerics(n):
        return float(n["tol"])
    best = 0.0
    for v in n.values():
        if isinstance(v, dict) and isinstance(v.get("tol"), (int, float)) and not is_count_numerics(v):
            best = max(best, float(v["tol"]))
    return best


# from: kernel_workflow/layer/scripts/contract_gate_report.py:effective_stages:104 @044c6464
def effective_stages(doc):
    """``contract_stage.effective_stages``: a stage ``replaced_by`` its parts gives way to them, in place."""
    lst = _stages(doc)
    by_id = {s.get("id"): s for s in lst}

    def parts_of(s):
        rb = s.get("replaced_by") or []
        return [rb] if isinstance(rb, str) else list(rb)

    is_part = {p for s in lst for p in parts_of(s)}
    out, seen = [], set()

    def put(s):
        if s.get("id") in seen:
            return
        seen.add(s.get("id"))
        if not parts_of(s):
            out.append(s)
        for p in parts_of(s):
            if p in by_id:
                put(by_id[p])

    for s in lst:
        if s.get("id") not in is_part:
            put(s)
    return out


# from: kernel_workflow/layer/scripts/contract_gate_report.py:derived_mech:132 @044c6464
def derived_mech(stages_doc):
    """``(value, chain)``: the largest sum of :func:`stage_rel_bound` over a chain of stages linked by
    :func:`name_edges` (first-order composition, relative errors add), and that chain's stage ids."""
    stages = effective_stages(stages_doc)
    edges = name_edges(stages)
    best = {}
    for st in stages:
        sid = st["id"]
        prev = [best[p] for (c, _), (p, _) in edges.items() if c == sid and p in best]
        up = max(prev, key=lambda x: x[0]) if prev else (0.0, [])
        best[sid] = (up[0] + stage_rel_bound(st), up[1] + [sid])
    if not best:
        return 0.0, []
    return max(best.values(), key=lambda x: x[0])


# from: kernel_workflow/layer/scripts/contract_gate_report.py:frozen_tol:148 @044c6464
def frozen_tol(task, cal):
    """The tol Freeze froze: the layer task's ``freeze_spec.json`` tol, else calibration.json
    ``recorded_at_tol`` (the tol the controls were recorded at)."""
    fs = _json(os.path.join(task, "freeze_spec.json")) if task else None
    if isinstance(fs, dict) and isinstance(fs.get("tol"), (int, float)) and fs["tol"] > 0:
        return float(fs["tol"]), "freeze_spec.json"
    rt = (cal or {}).get("recorded_at_tol")
    if isinstance(rt, (int, float)) and rt > 0:
        return float(rt), "calibration.json recorded_at_tol"
    return None, None


# from: kernel_workflow/layer/scripts/contract_gate_report.py:state_write_unchecked:160 @044c6464
def state_write_unchecked(stages_doc):
    """Stage ids with ``kv: true``, no ``kv_write`` / ``state_write`` declaration and a ``kv_write_skip`` text."""
    out = []
    for f in effective_stages(stages_doc):
        if not f.get("kv") or isinstance(f.get("kv_write") or f.get("state_write"), dict):
            continue
        s = f.get("kv_write_skip")
        if isinstance(s, str) and s.strip():
            out.append(f.get("id"))
    return out


# from: kernel_workflow/layer/scripts/contract_gate_report.py:gate_report_of:172 @044c6464
def gate_report_of(cal, stages_doc, ref_check=None, frozen=None):
    """The report from loaded files (pure; see the module docstring). ``frozen``: (tol, source) or None."""
    if not isinstance(cal, dict) or not isinstance(cal.get("layer_tol"), (int, float)):
        return {"available": False, "reason": "no calibrated layer_tol (calibration.json)", "labels": [],
                "warnings": []}
    lt = float(cal["layer_tol"])
    d = cal.get("derivation") or {}
    derived = d.get("derived")
    numer = (stages_doc.get("numerics") or {}) if isinstance(stages_doc, dict) else {}
    agent = numer.get("layer_derived", derived)
    mech, chain = derived_mech(stages_doc or {})
    ftol, fsrc = frozen if frozen and frozen[0] else frozen_tol(None, cal)
    cam = cal.get("caught_at_margin") or {}
    depth = min((len(v) for v in cam.values()), default=None) if cam else None
    seq_only = sorted(k for k, v in cam.items() if list(v) == ["sequence"])
    lay = (ref_check or {}).get("layer") or {} if isinstance(ref_check, dict) else {}
    rep = {
        "available": True,
        "layer_tol": lt,
        "frozen_tol": ftol, "frozen_tol_from": fsrc,
        "tol_over_frozen": (lt / ftol) if ftol else None,
        "derived": derived, "layer_derived": agent,
        "derived_mech": mech, "derived_mech_chain": chain,
        "derived_over_mech": (float(agent) / mech) if isinstance(agent, (int, float)) and mech > 0 else None,
        "capped_by_derived": isinstance(derived, (int, float)) and abs(lt - float(derived)) <= CONSISTENCY_EPS,
        "measured": d.get("measured"), "noise": d.get("noise"),
        "margin_depth": depth,
        "weakest_controls": sorted(k for k, v in cam.items() if depth is not None and len(v) == depth),
        "seq_only_controls": seq_only,
        "tie_tokens": lay.get("tie_tokens"),
        "state_write_unchecked_stages": state_write_unchecked(stages_doc or {}),
    }
    reasons, warnings = [], []
    r = rep["tol_over_frozen"]
    if r is not None and r >= WEAK_TOL_RATIO:
        reasons.append("tol_over_frozen")
        warnings.append(f"weak_l1_gate: layer_tol {lt:.4g} is {r:.1f}x the frozen tol {ftol:g} "
                        f"(>= {WEAK_TOL_RATIO:g}x; {fsrc})")
    if depth is not None and depth <= WEAK_MARGIN_DEPTH:
        reasons.append("margin_depth")
        warnings.append(f"weak_l1_gate: at 3 x layer_tol control(s) {rep['weakest_controls']} are caught by only "
                        f"{depth} check(s) (<= {WEAK_MARGIN_DEPTH})")
    if seq_only:
        reasons.append("seq_only_controls")
        warnings.append(f"weak_l1_gate: at 3 x layer_tol control(s) {seq_only} are caught by the sequence check "
                        f"alone")
    dm = rep["derived_over_mech"]
    if dm is not None and dm > WEAK_DERIVED_OVER_MECH:
        reasons.append("derived_over_mech")
        warnings.append(f"weak_l1_gate: stages.json layer_derived {float(agent):.4g} is {dm:.2f}x the stage tols "
                        f"composed along the longest chain ({mech:.4g}: {' -> '.join(chain)}; count / index-set "
                        f"outputs left out){' -- and it is the tol (capped)' if rep['capped_by_derived'] else ''}")
    if rep["state_write_unchecked_stages"]:
        warnings.append(f"gate report: stages {rep['state_write_unchecked_stages']} declare kv_write_skip: the stage "
                        f"gate does not check their cache / state write (only the layer unittest can)")
    rep["weak_reasons"] = reasons
    rep["labels"] = ["weak_l1_gate"] if reasons else []
    rep["warnings"] = warnings
    return rep


# from: kernel_workflow/layer/scripts/contract_gate_report.py:consistency_problems_of:247 @044c6464
def consistency_problems_of(cal, stages_doc, ref_check):
    """F-28: calibration.json against itself and the other files (empty when it holds together):
    ``layer_tol == min(derived, max(4*measured, 4*noise))``, ``derivation.derived == stages.json layer_derived``,
    ``ref_check.json layer.max_err == derivation.measured`` (each within 1e-12, relative)."""
    if not isinstance(cal, dict) or not isinstance(cal.get("layer_tol"), (int, float)):
        return []      # finish already reports a missing / unwritten calibration
    out = []
    d = cal.get("derivation") or {}
    try:
        derived, measured, noise = float(d["derived"]), float(d["measured"]), float(d.get("noise") or 0.0)
    except (KeyError, TypeError, ValueError):
        return [f"calibration.json derivation {d!r} lacks derived / measured: the tol rule cannot be re-checked"]

    def same(a, b):
        return math.isclose(float(a), float(b), rel_tol=CONSISTENCY_EPS, abs_tol=0.0)

    rule = min(derived, max(MEASURED_X * measured, NOISE_X * noise))
    if not same(cal["layer_tol"], rule):
        out.append(f"calibration.json layer_tol {cal['layer_tol']!r} is not min(derived, max(4*measured, "
                   f"4*noise)) = {rule!r} of its own derivation")
    agent = ((stages_doc.get("numerics") or {}) if isinstance(stages_doc, dict) else {}).get("layer_derived")
    if not isinstance(agent, (int, float)) or not same(agent, derived):
        out.append(f"calibration.json derived {derived!r} is not stages.json numerics.layer_derived {agent!r}")
    lay = (ref_check or {}).get("layer") if isinstance(ref_check, dict) else None
    me = (lay or {}).get("max_err")
    if not isinstance(me, (int, float)) or not same(me, measured):
        out.append(f"calibration.json measured {measured!r} is not ref_check.json layer.max_err {me!r} (the LAYER "
                   f"error check-refs measured on the same refs)")
    return out


# new: N-6 (AUTONOMY 2026-12-22): a requant_flip_bound line of the derivation whose delta is beyond the library's
# one-step range (delta > 2u, OLD derivation_hint ``beyond_one_step``: elements then move by about delta, the 2u term
# understates) is refused; the library has no multi-step term
def flip_bound_problems(stages_doc):
    out = []

    def lines(x, where):
        if isinstance(x, str):
            yield where, x
        elif isinstance(x, list):
            for i, v in enumerate(x):
                yield from lines(v, f"{where}[{i}]")
        elif isinstance(x, dict):
            for k, v in x.items():
                yield from lines(v, f"{where}.{k}")

    doc = stages_doc if isinstance(stages_doc, dict) else {"stages": stages_doc}
    found = list(lines(doc.get("numerics") or {}, "numerics"))
    for st in stage_list(doc):
        found += list(lines(st.get("numerics") or {}, f"stage {st.get('id')}.numerics"))
    for where, s in found:
        m = FLIP_RE.match(s.strip())
        if not m:
            continue
        d, u2 = float(m.group("d")), float(m.group("u2"))
        if d > u2 * (1 + REL):
            out.append(f"N-6: {where}: requant flip term {m.group('what')!r} rounds to {m.group('fmt')} a value off by "
                       f"delta={d:.3g} > 2u={u2:.3g}: beyond the library's one-step range (elements move by about "
                       "delta; ref_stage_lib.requant_flip_bound has no multi-step term): carry delta itself (compose) "
                       "or feed the flip an RMS upstream, then re-derive (derivation_hint.py diagnose shows the term)")
    return out


# new: O-5 / S-18 (C-1: compare.out_scale when the per-output split applied; OLD _apply:3795 + _set_out_scale:3786)
def meta_patch(cal):
    lt = round(float(cal["layer_tol"]), int(C["META_TOL_ROUND"]))
    patch = {"tol": lt, "numerics.layer_tol": lt, "numerics.layer_tol_derivation": cal.get("derivation") or {}}
    po = cal.get("per_output") if isinstance(cal.get("per_output"), dict) else None
    if po and po.get("applied") and isinstance(po.get("out_scale"), dict):
        patch["compare.out_scale"] = dict(po["out_scale"])
    return patch


# new: O-5 the one rule every copy of the task follows: dotted keys are nested paths
def apply_meta_patch(meta, patch):
    out = copy.deepcopy(meta or {})
    for key, value in (patch or {}).items():
        node, parts = out, str(key).split(".")
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = copy.deepcopy(value)
    return out


# new: S-12 per-port record (never a problem)
def port_records(check):
    out = []
    for p in (check or {}).get("ports") or []:
        tol = (p.get("numerics") or {}).get("tol")
        m = p.get("measured")
        rec = dict(p)
        if isinstance(tol, (int, float)) and isinstance(m, (int, float)) and m > 0:
            rec["tol_over_measured"] = tol / m
            rec["tol_over_bound"] = tol > MEASURED_X * m
        out.append(rec)
    return out


# new: the feasibility record of the Contract (verdict/contract.json): widths / cases / probe points of stages.json
def feasibility(sj, check, meta):
    doc = sj if isinstance(sj, dict) else {}
    widths = doc.get("widths_feasible") or doc.get("widths") or (meta or {}).get("widths") or []
    cases = doc.get("cases_feasible") or doc.get("cases") or []
    probe = [{"stage": p.get("stage"), "port": p.get("port"), "dir": p.get("dir")} for p in (check or {}).get("ports") or []]
    return widths, cases, probe


# new: MKREV-5 (N-5 made checkable): the architect's record of the native stage on judge-drawn inputs
NATIVE_CHECK = "native_check.json"
NATIVE_CHECK_SCHEMA = "mk.native_check/1"


# new: MKREV-5
def native_check_problems(contract, stages_doc):
    """(problems, warnings, record) of ``CONTRACT/native_check.json`` (layer-contract §3, decision N-5): the
    agent's run of each discrete stage's ``STAGE_IO[sid]['native']`` against its ``ref`` on random draws. Missing:
    a warning (the step stays method prose, as decided in MKDEV2-5). Present: it must belong to the locked
    ``ref_stages.py`` (sha), name stages of stages.json, and be consistent (``ok`` iff ``max_err <= tol``); a stage
    over its tol needs a non-empty ``residual`` (recorded as a warning) -- never looser than the prose rule."""
    path = os.path.join(contract, NATIVE_CHECK)
    if not os.path.exists(path):
        return [], [f"N-5: no {NATIVE_CHECK}: the native stage on judge-drawn inputs (layer-contract §3) is not "
                    "recorded"], {"present": False}
    doc = _json(path)
    rs = os.path.join(contract, "ref_stages.py")
    if not isinstance(doc, dict) or doc.get("schema") != NATIVE_CHECK_SCHEMA or not isinstance(doc.get("stages"), dict):
        return [f"N-5: {NATIVE_CHECK} is not {NATIVE_CHECK_SCHEMA} {{ref_stages_sha, stages: {{id: {{draws, max_err, "
                "tol, ok, residual}}}}}}"], [], {"present": True}
    probs, warns = [], []
    cur = _sha256(rs) if os.path.isfile(rs) else None
    if doc.get("ref_stages_sha") != cur:
        probs.append(f"N-5: {NATIVE_CHECK} was recorded for another ref_stages.py ({str(doc.get('ref_stages_sha'))[:12]}"
                     f" != {str(cur)[:12]}): re-run the native check on the current references")
    ids = {st.get("id") for st in stage_list(stages_doc)}
    for sid, e in sorted(doc["stages"].items()):
        w = f"N-5: {NATIVE_CHECK}: {sid}"
        if sid not in ids:
            probs.append(f"{w}: not a stage of stages.json")
            continue
        if not isinstance(e, dict):
            probs.append(f"{w}: not an object")
            continue
        draws, err, tol = e.get("draws"), e.get("max_err"), e.get("tol")
        if not isinstance(draws, int) or isinstance(draws, bool) or draws < 1:
            probs.append(f"{w}: draws must be an integer >= 1")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
                   for x in (err, tol)):
            probs.append(f"{w}: max_err and tol must be finite numbers >= 0")
            continue
        if e.get("ok") is not (err <= tol):
            probs.append(f"{w}: ok={e.get('ok')!r} contradicts max_err {err:.4g} vs tol {tol:.4g}")
        if err > tol:
            res = e.get("residual")
            if not (isinstance(res, str) and res.strip()):
                probs.append(f"{w}: the native op differs from the reference beyond the stage tol (max_err {err:.4g} > "
                             f"{tol:.4g}) and no residual is recorded: fix the reference (rounding points, quantiser "
                             "facts) or record the residual and why it is accepted")
            else:
                warns.append(f"{w}: residual native/reference disagreement {err:.4g} > tol {tol:.4g}: {res.strip()[:300]}")
    return probs, warns, {"present": True, "stages": sorted(doc["stages"]), "ref_stages_sha": doc.get("ref_stages_sha")}


# new: MKREV-5
def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# new: S-19 the Contract failed only on weak controls (re-freeze with stronger controls through kernel-ut)
def weak_controls_only(problems, cal):
    weak = set((cal or {}).get("weak_controls") or {})
    return bool(problems) and bool(weak) and all(
        p.startswith("calibrate:") and any(f"control {w}:" in p for w in weak) for p in problems)


# from: kernel_workflow/layer/scripts/contract_stage.py:cmd_finish:4436 @044c6464 cut: F4/F8 refs sha (snapshot), F11/F12/F13/F23 stage dirs / smoke / op_spec (S-SMOKE, route=direct), F14 inflight, F17 frozen guard, F19-F22 opt-in / profile seals (retired), F25 kv skip -> DG-9 (S-14); F9 by construction (meta_patch); finish.json write; reads check-refs / calibrate results of this cold process; + N-6, N-7 / S-11 (derived_checked), G-7 gate report records, S-12 port records, meta_patch
def finish(task, contract, check, cal, options=None):
    contract = os.path.abspath(contract)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    opts = TR.judge_options(meta)
    for k, v in (options or {}).items():
        if k in opts and isinstance(v, bool):
            opts[k] = opts[k] or v
    check, cal = check or {}, cal or {}
    problems, warnings = [], []
    if not check.get("ok"):
        problems.append(f"check-refs did not pass: {check.get('problems')}")
    if check.get("all_steps") is not True:
        problems.append("check-refs ran on a subset of the captured steps")
    if not cal.get("ok"):
        problems += [f"calibrate: {p}" for p in (cal.get("problems") or ["did not pass"])]
    if cal.get("all_steps") is not True:
        problems.append("calibrate measured a subset of the captured steps")
    np_, nw = RL.native_sources_problems(contract, task)
    problems += np_
    warnings += nw
    tk, tkw = template_keep_problems(contract)
    problems += tk
    warnings += tkw
    refusals, rp = load_refusals(contract)
    problems += rp
    sj = _json(os.path.join(contract, "stages.json"), {}) or {}
    warnings += ar_order_warnings(sj)
    warnings += kv_write_skip_warnings(stage_list(sj))
    ncp, ncw, nc_rec = native_check_problems(contract, sj)
    problems += ncp
    warnings += ncw
    if opts["gate_consistency"]:
        problems += consistency_problems_of(cal, sj, check)
    if opts["tv_record"]:
        problems += TR.tv_record_problems(task, (cal.get("tv_plan") or {}).get("plan"))
    problems += flip_bound_problems(sj)
    mech, chain = derived_mech(sj)
    ld = ((sj.get("numerics") or {}) if isinstance(sj, dict) else {}).get("layer_derived")
    ratio = float(ld) / mech if isinstance(ld, (int, float)) and mech > 0 else None
    if opts["derived_checked"] and isinstance(ld, (int, float)) and mech > 0 and ld > mech * (1 + 1e-12):
        problems.append(f"N-7: stages.json layer_derived {ld:.4g} is above the stage tols composed along the longest "
                        f"chain derived_mech {mech:.4g} ({' -> '.join(chain)}): the layer envelope may not exceed the "
                        "composition of its own stage bounds (judge_options.derived_checked)")
    elif isinstance(ld, (int, float)) and mech <= 0:
        warnings.append("N-7: no stage carries a relative-error tol: derived_mech is 0, layer_derived not compared")
    gate = gate_report_of(cal, sj, check, frozen_tol(task, cal)) if isinstance(cal.get("layer_tol"), (int, float)) \
        else {"available": False, "labels": [], "warnings": []}
    warnings += list(gate.get("warnings") or [])
    try:
        fit = fit_summary(contract)
        warnings += list(fit.get("warnings") or [])
    except Exception as e:  # noqa: BLE001  (a record must not break the verdict)
        fit = {"ran": None, "error": f"{type(e).__name__}: {e}"}
    widths, cases, probe = feasibility(sj, check, meta)
    ok = not problems
    body = {"ok": ok, "problems": problems, "warnings": warnings,
            "layer_tol": round(float(cal["layer_tol"]), int(C["META_TOL_ROUND"])) if ok else None,
            "meta_patch": meta_patch(cal) if ok else None, "check_refs": check, "calibrate": cal,
            "refusals": refusals, "cases_feasible": cases, "widths_feasible": widths, "probe_points": probe,
            "weak_controls_only": weak_controls_only(problems, cal),
            "records": {"derived_mech": mech, "derived_mech_chain": chain, "derived_over_mech": ratio,
                        "labels": list(gate.get("labels") or []), "gate_report": gate, "fit_params": fit,
                        "ports": port_records(check), "options": opts, "finish_items": list(FINISH_ITEMS),
                        "native_check": nc_rec}}
    return json.loads(json.dumps(body, default=str))
