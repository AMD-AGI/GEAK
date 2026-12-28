#!/usr/bin/env python3
"""calibrate of the Contract (Module B judge, pinned): measured, noise, layer_tol, margin_tol and the per-control margin
verdict (CR3, CR4, CR5; G-1, G-4/N-2, G-8).  # new: judge_specs.md §3

Moved from OLD ``contract_stage.py`` (``calibration`` .. ``_calibrate``) with ``# from:`` tags. Nothing is written
into the task (O-5): the result goes into ``verdict/contract.json.calibrate`` and ``meta_patch``; the GPU margin rerun
runs on a scratch copy under ``work`` through ``KUT/layer/mkut.py margin`` (M2-1). The control records are never
re-recorded (S-25). Fresh-sequence steps are judged at the fresh tol (G-1, OLD ``cases_vllm.fresh_tol``).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ref_lib as RL  # noqa: E402

C = json.load(open(os.path.join(HERE, "CONSTANTS.json")))
# from: kernel_workflow/layer/scripts/contract_stage.py:MEASURED_X:144 @044c6464 cut: values bound from CONSTANTS.json
MEASURED_X, NOISE_X, CONTROL_MARGIN = float(C["MEASURED_X"]), float(C["NOISE_X"]), float(C["CONTROL_MARGIN"])
# from: kernel_workflow/layer/scripts/cases_vllm.py:FRESH_TOL_X:1371 @044c6464 cut: value bound from CONSTANTS.json
FRESH_TOL_X = C["FRESH_TOL_X"]
# from: kernel_workflow/layer/scripts/contract_stage.py:TV_PLAN_ENV:3122 @044c6464 cut: the opt-in env became meta.judge_options.tv_record (default on, N-2); the name stays the text of the problems
TV_PLAN_ENV = "judge_options.tv_record"
# new: N-2 / I-6 the judge options Module B reads and their defaults (meta.judge_options, locked with the task); AUTONOMY
# 2026-12-22: tv_record default-on (N-2), derived_checked default-on (N-7); the rest stay opt-in (stricter only)
OPTION_DEFAULTS = {"per_output_tol": False, "gate_consistency": False, "tv_record": True, "derived_checked": True,
                   "optimize_full_gate": False}


# new: I-6
def judge_options(meta):
    """The Module B judge options of a task: OPTION_DEFAULTS overridden by meta.judge_options booleans. A default-on
    option cannot be switched off by the task (stricter only): an explicit false is ignored for tv_record /
    derived_checked."""
    jo = (meta or {}).get("judge_options") or {}
    out = dict(OPTION_DEFAULTS)
    for k, v in jo.items():
        if k in out and isinstance(v, bool):
            out[k] = v or OPTION_DEFAULTS[k]
    return out


# from: kernel_workflow/layer/scripts/contract_stage.py:calibration:2907 @044c6464
def calibration(derived, measured, noise, recorded_tol):
    """The tol rule, without I/O. ``margin_proven`` when every control, having failed at the tol it was
    recorded at, therefore fails at ``margin_tol`` too (a case that fails at a tol fails at any lower one)."""
    tol = min(derived, max(MEASURED_X * measured, NOISE_X * noise))
    problems = [] if tol > 0 else [f"layer_tol {tol} is not positive (measured {measured}, noise {noise})"]
    margin_tol = CONTROL_MARGIN * tol
    rule = (f"min(derived, max({MEASURED_X:g}*measured, {NOISE_X:g}*noise)); every control still fails "
            f"at least one check at {CONTROL_MARGIN:g}*layer_tol")
    return {"ok": not problems, "layer_tol": tol, "margin_tol": margin_tol, "problems": problems,
            "margin_proven": isinstance(recorded_tol, (int, float)) and 0 < margin_tol <= recorded_tol,
            "derivation": {"derived": derived, "measured": measured, "noise": noise, "rule": rule}}


# from: kernel_workflow/layer/scripts/contract_stage.py:per_output_tol:2934 @044c6464
def per_output_tol(derived, measured_out, noise, tol):
    """The per-output split of ``tol`` (the rounded meta tol ``_apply`` writes): ``{"outputs": {k: {measured,
    tol, scale, kept_single}}, "out_scale": {k: s_k}, "applied": any s_k > 1, "proof": every tol_k <= tol}``."""
    outs, scale = {}, {}
    for k in ("branch", "residual"):
        m = float(measured_out[k])
        t_k = min(float(derived), max(MEASURED_X * m, NOISE_X * float(noise)))
        keep = not (t_k > 0 and math.isfinite(t_k) and t_k <= tol)
        why = "tol_k not in (0, tol]" if keep else None
        if not keep and k == "branch" and t_k < tol:
            # verify_freeze's within_tol positive control probes the branch at the stated tol (x (1 + tol / 10)):
            # the branch keeps the single tol, only the residual is split (never looser: scale 1 is today's bound)
            keep, why = True, "branch: verify_freeze within_tol probes the branch at the stated tol"
        s_k = 1.0 if keep else max(1.0, tol / t_k)
        scale[k] = s_k
        outs[k] = {"measured": m, "tol_k": t_k, "scale": s_k, "effective_tol": tol / s_k, "kept_single": keep}
        if why:
            outs[k]["why_single"] = why
    proof = all(o["effective_tol"] <= tol for o in outs.values())
    return {"outputs": outs, "out_scale": scale, "applied": proof and any(v > 1.0 for v in scale.values()),
            "proof": proof, "tol": tol}


# from: kernel_workflow/layer/scripts/contract_stage.py:control_problems:2971 @044c6464
def control_problems(numerics, task_control_names):
    """What Freeze recorded about the controls, before any margin can be judged."""
    recorded = numerics.get("negative_controls") or {}
    below = numerics.get("below_tol_controls") or {}
    problems = [f"control {n}: recorded as below_tol (the layer UT cannot see it)" for n in sorted(below)]
    problems += [f"control {n}: in controls/ but not recorded as caught by Freeze"
                 for n in sorted(set(task_control_names) - set(recorded) - set(below))]
    if not recorded:
        problems.append("no negative control recorded by Freeze (meta.numerics.negative_controls)")
    return problems


# from: kernel_workflow/layer/scripts/contract_stage.py:margin_verdicts:2983 @044c6464
def margin_verdicts(report, k=3):
    """({control: checks it failed}, {weak control: why + weakest cases}, other errors) of a margin run.
    A control is caught when any check fails it: every candidate runs every check, sequence included,
    so the checks controls.json names (which Freeze enforced at its own tol) are not required here."""
    caught, weak = {}, {}
    for n, t in sorted((report.get("task_controls") or {}).items()):
        if t.get("checks") and not t.get("incomplete"):
            caught[n] = t["checks"]
            continue
        ce = t.get("case_errors") or {}
        errs = sorted((e, f"{s}:{c}") for s, cs in ce.items() if isinstance(cs, dict)
                      for c, e in cs.items() if isinstance(e, (int, float)) and e > 0)
        weak[n] = {"why": t.get("why", ""), "weakest_cases": [{"case": c, "err": e} for e, c in errs[:k]]}
    other = [e for e in report.get("errors") or [] if not str(e).startswith("task control ")]
    return caught, weak, other


# from: kernel_workflow/layer/scripts/contract_stage.py:TOL_FREE_FORMS:3002 @044c6464
TOL_FREE_FORMS = ("decoder_residual", "carried")


# from: kernel_workflow/layer/scripts/contract_stage.py:offline_records:3005 @044c6464
def offline_records(meta):
    """The recorded controls when their per-case errors decide them at any tol, else None: under
    ``meta.compare`` form decoder_residual or carried a case's error does not depend on the tol (it fails iff
    the error is not finite or exceeds the tol), and verify_freeze recorded every case's error."""
    recorded = (meta.get("numerics") or {}).get("negative_controls") or {}
    if (meta.get("compare") or {}).get("form") not in TOL_FREE_FORMS or not recorded:
        return None
    if not all(isinstance((r or {}).get("case_errors"), dict) for r in recorded.values()):
        return None
    return recorded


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


# from: kernel_workflow/layer/scripts/contract_stage.py:_case_tol:3028 @044c6464
def _case_tol(case, tol, fresh):
    """A recorded case's tol: the fresh tol for a ``fresh_sequence`` step (``seq[i]:fresh<t>``)."""
    return fresh if fresh and ":fresh" in str(case) else tol


# from: kernel_workflow/layer/scripts/contract_stage.py:control_at:3033 @044c6464
def control_at(rec, tol, fresh=None):
    """(checks failing at ``tol``, min finite failing error or None, failing cases) of one record.
    ``fresh``: the tol of the fresh-sequence steps at this ``tol`` (``fresh_tol_at``), as the unittest
    judges them; without it every case is judged at ``tol``."""
    failing = {s: [(e, c) for c, e in cs.items() if e > _case_tol(c, tol, fresh)]
               for s, cs in (rec.get("case_errors") or {}).items()}
    for s, cs in (rec.get("nonfinite_cases") or {}).items():
        failing.setdefault(s, []).extend((float("inf"), c) for c in cs)
    failing = {s: v for s, v in failing.items() if v}
    finite = [e for v in failing.values() for e, _ in v if math.isfinite(e)]
    return sorted(failing), (min(finite) if finite else None), failing


# from: kernel_workflow/layer/scripts/contract_stage.py:offline_margin:3046 @044c6464
def offline_margin(recorded, margin_tol, k=3, fresh=None):
    """``margin_verdicts`` from the recorded per-case errors instead of a GPU run (``fresh``: the
    fresh-step tol at ``margin_tol``, ``fresh_tol_at``)."""
    caught, weak = {}, {}
    for n, rec in sorted(recorded.items()):
        checks, _, _ = control_at(rec, margin_tol, fresh)
        if checks:
            caught[n] = checks
            continue
        errs = sorted(((e, f"{s}:{c}") for s, cs in (rec.get("case_errors") or {}).items()
                       for c, e in cs.items()), reverse=True)
        weak[n] = {"why": f"largest recorded error {errs[0][0]:.4g}" if errs else "no recorded case",
                   "largest_cases": [{"case": c, "err": e} for e, c in errs[:k]]}
    return caught, weak


# from: kernel_workflow/layer/scripts/contract_stage.py:margin_peaks:3075 @044c6464
def margin_peaks(record, tol, fresh):
    """Explain a margin result, never judge it. The largest raw error can be a fresh step
    with a different bound. Keep one deterministic witness for each kind of case."""
    peaks = {}
    for check, cases in sorted((record.get("case_errors_exact") or record.get("case_errors") or {}).items()):
        if not isinstance(cases, dict):
            continue
        for case, err in sorted(cases.items()):
            if type(err) not in (float, int) or not math.isfinite(err):
                continue
            kind = "fresh" if ":fresh" in case else "ordinary"
            if kind not in peaks or err > peaks[kind]["err"]:
                peaks[kind] = {"case": f"{check}:{case}", "err": err, "tol": _case_tol(case, tol, fresh)}
    return peaks


# from: kernel_workflow/layer/scripts/contract_stage.py:weak_problems:3091 @044c6464
def weak_problems(weak, margin_tol, records=None, fresh=None, *, rerun=False):
    out = []
    for n, w in sorted(weak.items()):
        remedy = "strengthen it (a larger perturbation of the same bug) and re-run with --rerun-controls"
        if records is not None:
            rec = records.get(n) or {}
            peaks = margin_peaks(rec, margin_tol, fresh)
            w.update(bug=rec.get("bug", ""), peaks=peaks)
            if not peaks or rec.get("incomplete") or (rerun and rec.get("ok") is not True):
                w["diagnosis"] = "inconclusive"
                out.append(f"control {n}: {w['why']}; inspect the control report and incomplete cases before "
                           "attributing a margin miss; do not strengthen it on incomplete evidence")
                continue
            w["diagnosis"] = "rerun_miss" if rerun else "recorded_miss"
            remedy = ("trace measured_worst for a source-confirmed reference error; if TASK freezes controls, "
                      "report ok=false with peaks and their tolerances; only if edits are explicitly allowed, "
                      + remedy)
        out.append(f"control {n}: no check catches it at {CONTROL_MARGIN:g} x layer_tol = {margin_tol:.4g} "
                   f"({w['why']}); {remedy}")
    return out


# from: kernel_workflow/layer/scripts/contract_stage.py:tv_bound:3145 @044c6464
def tv_bound(rec, check):
    """The largest finite recorded error of a control record on ``check`` (the check fails it only at a tol
    below this; the forms of TOL_FREE_FORMS), None when it has no recorded case there."""
    ce = ((rec or {}).get("case_errors") or {}).get(check)
    vals = [e for e in ce.values() if isinstance(e, (int, float)) and math.isfinite(e)] if isinstance(ce, dict) else []
    return max(vals) if vals else None


# from: kernel_workflow/layer/scripts/contract_stage.py:tv_plan_problem:3153 @044c6464
def tv_plan_problem(name, want, missing, rec, at):
    """The explicit calibrate / finish problem of a tv control the plan's checks ``want`` do not all catch:
    names the control, the missing checks and, per missing check, the bound (its largest recorded error)."""
    bounds = []
    for c in missing:
        b = tv_bound(rec, c)
        bounds.append(f"{c}: largest recorded error {b:.4g} -- {c} fails it only while the tol it is judged at "
                      f"is below {b:.4g}" if b is not None else f"{c}: no recorded case error")
    return (f"control {name}: vLLM tv control -- verify_freeze judges it by the plan's checks {list(want)} "
            f"(every one must fail it; --any-check never applies), but {missing} do not fail it {at} "
            f"(bound: {'; '.join(bounds)}). A tv control is the plan's render and cannot be strengthened: "
            f"the tol must stay below the bound, or the Contract returns ok=false with these numbers "
            f"[{TV_PLAN_ENV}=1]")


# from: kernel_workflow/layer/scripts/contract_stage.py:tv_offline_missing:3168 @044c6464
def tv_offline_missing(rec, want, tol, fresh=None):
    """The plan checks ``want`` that no recorded case of ``rec`` fails at ``tol`` (``control_at``)."""
    failing, _, _ = control_at(rec, tol, fresh)
    return [c for c in want if c not in failing]


# from: kernel_workflow/layer/scripts/contract_stage.py:tv_margin_precheck:3174 @044c6464
def tv_margin_precheck(meta, tv, cal):
    """Before a GPU margin run: the tv names whose Freeze record (TOL_FREE_FORMS, per-case errors) already shows a
    plan check that cannot fail them at the margin tol; [] when nothing is known offline."""
    if (meta.get("compare") or {}).get("form") not in TOL_FREE_FORMS:
        return []
    nm = meta.get("numerics") or {}
    recorded = nm.get("negative_controls") or {}
    fresh = fresh_tol_at(cal["margin_tol"], dict(nm, layer_tol_derivation=cal["derivation"]))
    out = []
    for n in sorted(set(tv) & set(recorded)):
        rec = recorded[n] or {}
        if not isinstance(rec.get("case_errors"), dict):
            continue
        missing = tv_offline_missing(rec, tv[n], cal["margin_tol"], fresh)
        if missing:
            out.append(tv_plan_problem(n, tv[n], missing, rec, f"at {CONTROL_MARGIN:g} x layer_tol = "
                                       f"{cal['margin_tol']:.4g} (the per-case errors Freeze recorded; the GPU "
                                       "margin run and the re-record are not started)"))
    return out


# from: kernel_workflow/layer/scripts/contract_stage.py:margin_verdicts_tv:3195 @044c6464
def margin_verdicts_tv(report, tv, margin_tol, k=3):
    """``margin_verdicts`` with the tv names of ``tv`` judged as verify_freeze judged them in the margin run (the
    plan, any_check=False: its verdict), their 'task control' errors kept: ``(caught, weak, other, problems)``."""
    caught, weak, other = margin_verdicts(report, k)
    tcs = report.get("task_controls") or {}
    problems = []
    for n in sorted(set(caught) & set(tv)):
        t = tcs.get(n) or {}
        if t.get("verdict") == "ok":
            continue
        caught.pop(n)
        missing = [c for c in tv[n] if c not in (t.get("checks") or [])]
        problems.append(tv_plan_problem(n, tv[n], missing or [f"(verify_freeze: {t.get('why') or 'not ok'})"], t,
                                        f"at {CONTROL_MARGIN:g} x layer_tol = {margin_tol:.4g} (margin run)"))
    kept = [e for e in report.get("errors") or [] if str(e).startswith("task control ")
            and str(e)[len("task control "):].split(":", 1)[0] in tv]
    return caught, weak, other + kept, problems


# from: kernel_workflow/layer/scripts/contract_stage.py:offline_margin_tv:3214 @044c6464
def offline_margin_tv(recorded, margin_tol, tv, k=3, fresh=None):
    """``offline_margin`` with the tv names of ``tv`` caught only when every plan check fails them:
    ``(caught, weak, problems)``."""
    caught, weak = offline_margin(recorded, margin_tol, k, fresh)
    problems = []
    for n in sorted(set(caught) & set(tv)):
        missing = tv_offline_missing(recorded[n], tv[n], margin_tol, fresh)
        if missing:
            caught.pop(n)
            problems.append(tv_plan_problem(n, tv[n], missing, recorded[n],
                                            f"at {CONTROL_MARGIN:g} x layer_tol = {margin_tol:.4g} (recorded "
                                            "per-case errors)"))
    return caught, weak, problems


# from: kernel_workflow/layer/scripts/contract_stage.py:_task_control_names:3777 @044c6464
def _task_control_names(task):
    root = os.path.join(task, "controls")
    return [n for n in (os.listdir(root) if os.path.isdir(root) else ())
            if os.path.isdir(os.path.join(root, n)) and not n.startswith(("_", "."))]


# from: kernel_workflow/layer/scripts/contract_stage.py:RECORDED_CONTROLS:3783 @044c6464
RECORDED_CONTROLS = ("negative_controls", "below_tol_controls")


# from: kernel_workflow/layer/scripts/contract_stage.py:fresh_tol_at:3017 @044c6464 cut: cases_vllm.fresh_tol is this module's moved copy (G-1)
def fresh_tol_at(tol, numerics=None):
    """The tol the unittest judges the ``fresh_sequence`` steps at when the layer tol is ``tol``
    (``cases_vllm.fresh_tol`` of a meta stating ``tol``, with this task's derived bound and an explicit
    ``numerics.fresh_tol`` if it has one); None = the layer tol."""
    n = dict(numerics or {})
    meta = {"tol": tol, "numerics": {"layer_tol": tol, "fresh_tol": n.get("fresh_tol"),
                                     "layer_tol_derivation": n.get("layer_tol_derivation") or {}}}
    return fresh_tol(meta)


# new: N-2 (KUT judges every task control by its controls.json checks: the vLLM tv plan specs of OLD verify_freeze
# were cut with the tv generation, so no control has a separate plan; a future KUT plan plugs in here)
def tv_plan(task, meta=None):
    """``{name: [checks]}`` of the task controls the UT judges by a fixed plan (OLD vllm_tv_run_specs); {}."""
    return {}


# from: kernel_workflow/layer/scripts/contract_stage.py:tv_record_problems:3248 @044c6464 cut: tv_plan of this module; reads the frozen task's records (nothing was re-recorded, S-25)
def tv_record_problems(task, tv=None):
    task = os.path.abspath(task)
    meta = RL._json(os.path.join(task, "meta.json"), {}) or {}
    try:
        tv = tv_plan(task, meta) if tv is None else tv
    except Exception as e:  # noqa: BLE001  (fail closed: a plan that cannot be computed is a problem)
        return [f"vLLM tv plan cannot be computed: {type(e).__name__}: {e} [{TV_PLAN_ENV}=1]"]
    if not tv:
        return []
    specs = RL._json(os.path.join(task, "controls", "controls.json"), None)
    specs = specs if isinstance(specs, dict) else {}
    nm = meta.get("numerics") or {}
    rec = nm.get("negative_controls") or {}
    below = nm.get("below_tol_controls") or {}
    tol = meta.get("tol")
    free = (meta.get("compare") or {}).get("form") in TOL_FREE_FORMS
    fresh = fresh_tol_at(tol, nm) if free and isinstance(tol, (int, float)) else None
    out = []
    for n in sorted(set(tv) & (set(specs) | set(rec) | set(below) | set(_task_control_names(task)))):
        want = tv[n]
        spec = specs.get(n)
        if not isinstance(spec, dict):
            out.append(f"control {n}: vLLM tv control not listed in controls/controls.json [{TV_PLAN_ENV}=1]")
        elif spec.get("checks") != want:
            out.append(f"control {n}: controls/controls.json checks {spec.get('checks')} are not the vLLM tv plan's "
                       f"{want}; verify judges it by the plan [{TV_PLAN_ENV}=1]")
        r = rec.get(n)
        if not isinstance(r, dict):
            out.append(f"control {n}: vLLM tv control not recorded in meta.numerics.negative_controls [{TV_PLAN_ENV}=1]")
            continue
        missing = [c for c in want if c not in (r.get("checks") or [])]
        if missing:
            out.append(tv_plan_problem(n, want, missing, r, f"in meta's record (checks {r.get('checks')})"))
        elif free and isinstance(tol, (int, float)) and isinstance(r.get("case_errors"), dict):
            missing = tv_offline_missing(r, want, tol, fresh)
            if missing:
                out.append(tv_plan_problem(n, want, missing, r, f"at meta.tol {tol:.4g} (its recorded per-case "
                                                                "errors)"))
    return out


# from: kernel_workflow/layer/scripts/contract_stage.py:_recorded_noise:3763 @044c6464 cut: the fallback to <eval>/verify/<task>.json (OLD tasks frozen before the smoke recorded it; every Module A task records meta.numerics.baseline_noise, S11)
def recorded_noise(task, numerics):
    """BASELINE_NOISE max_rel_err of the Freeze record in meta and where it came from."""
    e = (numerics.get("baseline_noise") or {}).get("max_rel_err")
    if isinstance(e, (int, float)):
        return e, "meta.numerics.baseline_noise"
    return None, None


# from: kernel_workflow/layer/scripts/contract_stage.py:task_supports_out_scale:2957 @044c6464 cut: the task's UT judges meta.compare.out_scale iff meta.judge_options.judge_fix == "t25b/1" (KUT rank_exec installs compare.install_judge_fix_t25b; OLD: decoder_judge_fix.BLOCK in cases.py)
def task_supports_out_scale(meta):
    return ((meta or {}).get("judge_options") or {}).get("judge_fix") == "t25b/1" \
        and ((meta or {}).get("compare") or {}).get("form") == "decoder_residual"


# from: kernel_workflow/layer/scripts/contract_stage.py:t25b_layer_on:1854 @044c6464 cut: per_output_on() -> judge_options.per_output_tol; hidden_partial also from meta.judge_options (KUT moved the flag there)
def t25b_layer_on(meta, options=None):
    cmp = (meta or {}).get("compare") or {}
    jo = (meta or {}).get("judge_options") or {}
    return bool((options or {}).get("per_output_tol")) or cmp.get("hidden_partial") is True \
        or jo.get("hidden_partial") is True or "out_scale" in cmp


# new: G-8 the term of the tol rule that set layer_tol
def binding_term(cal):
    d = cal.get("derivation") or {}
    lt, derived = cal.get("layer_tol"), d.get("derived")
    if isinstance(derived, (int, float)) and isinstance(lt, (int, float)) and lt >= derived:
        return "derived"
    return "measured" if MEASURED_X * float(d.get("measured") or 0) >= NOISE_X * float(d.get("noise") or 0) \
        else "noise"


# new: G-8 per weak control: which tol its largest errors missed (margin_tol for ordinary cases, fresh_tol for
# fresh-sequence cases, from margin_peaks) and the binding term; appended to the weak-control problem text
def weak_detail(weak, cal):
    term = binding_term(cal)
    for w in weak.values():
        peaks = w.get("peaks") or {}
        w["missed_at"] = sorted({"fresh_tol" if k == "fresh" else "margin_tol" for k, p in peaks.items()
                                 if isinstance(p, dict) and isinstance(p.get("err"), (int, float))
                                 and isinstance(p.get("tol"), (int, float)) and p["err"] <= p["tol"]})
        w["binding_term"] = term
    return term


# new: M2-1 scratch copy of the task for the margin rerun (hard links; meta.json replaced, never edited in place)
def _scratch_copy(task, dst):
    def link(src, d):
        try:
            os.link(src, d)
        except OSError:
            shutil.copy2(src, d)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(task, dst, symlinks=True, copy_function=link,
                    ignore=shutil.ignore_patterns("verdict", "__pycache__", "*.pyc"))
    return dst


# from: kernel_workflow/layer/scripts/contract_stage.py:_margin_run:3429 @044c6464 cut: never the task: a scratch copy under work (S-24, O-5) whose meta.tol = margin_tol, control records popped, compare.out_scale = the per-output split when given (_margin_run_t25b:1915); run by `mkut.py margin` (M2-1) instead of verify_freeze --controls "" --out; exit 3 -> NoVerdict, 4 -> RuntimeError (UT judge tampered)
def margin_rerun(task, margin_tol, out, *, gpu_ids, kut, work, out_scale=None):
    copy = _scratch_copy(task, os.path.join(work, "margin_task"))
    path = os.path.join(copy, "meta.json")
    meta = RL._json(path, {}) or {}
    meta["tol"] = margin_tol
    if out_scale:
        meta.setdefault("compare", {})["out_scale"] = dict(out_scale)
    for k in RECORDED_CONTROLS:
        (meta.get("numerics") or {}).pop(k, None)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(meta, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)
    cmd = [sys.executable, "-B", os.path.join(kut, "layer", "mkut.py"), "margin", "--task", copy,
           "--gpu-ids", str(gpu_ids), "--out", out]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith(("MKUT_MARGIN:", "FREEZE_VERIFY:"))),
                f"mkut margin exit {p.returncode}")
    if p.returncode == 3:
        raise RL.NoVerdict(f"margin rerun: no_verdict ({(RL._json(out, {}) or {}).get('no_verdict_reason')})")
    if p.returncode == 4:
        raise RuntimeError(f"margin rerun: the UT judge is tampered: {p.stdout[-800:]}")
    rep = RL._json(out, {}) or {}
    return p.returncode == 0 and bool(rep.get("ok")), line, rep


# from: kernel_workflow/layer/scripts/contract_stage.py:_calibrate:3557 @044c6464 cut: --write / _apply / re-record / _sync_control_checks / pin (O-5, S-25), F-3 shas (locked snapshot), --noise / --steps (all steps), backup / restore, interrupted-calibrate recovery, t0fix gates (the option1 profile paths taken always: t25b LAYER, weak-control records), env opt-ins -> judge_options; margin path chosen by the judge: proven -> offline -> GPU rerun on a scratch copy (M2-6: OLD left --rerun-controls to the architect); measured reused from check-refs' LAYER run unless the t25b LAYER applies (same computation); G-8 detail
def calibrate(task, contract, check, *, gpu_ids, work, kut):
    """CalibrateResult (judge_specs §3). Never writes outside ``work``."""
    S = RL.session(task)
    stages, mod, sha0 = RL.load_refs(contract)
    options = judge_options(S.meta)
    derived = ((stages.get("numerics") or {}) if isinstance(stages, dict) else {}).get("layer_derived")
    problems = []
    if not callable(getattr(mod, "LAYER", None)):
        problems.append("ref_stages.py defines no LAYER")
    if not isinstance(derived, (int, float)) or not derived > 0:
        problems.append("stages.json has no numerics.layer_derived")
    nm = S.meta.get("numerics") or {}
    noise, noise_from = recorded_noise(S.task, nm)
    if not isinstance(noise, (int, float)):
        problems.append("no BASELINE_NOISE: meta.numerics.baseline_noise has none (re-freeze)")
    if problems:
        return {"ok": False, "problems": problems}
    if t25b_layer_on(S.meta, options):
        if ((S.meta.get("judge_options") or {}).get("hidden_partial") is True):
            S.meta.setdefault("compare", {})["hidden_partial"] = True      # the UT's TP-sum base (judge_options)
        with RL._lib().ar_context(stages):
            layer = RL.run_layer_t25b(S, RL.inputs_only(S, mod.LAYER), float("inf"), RL._steps(S, 0))
    else:
        layer = (check or {}).get("layer") or {"errors": ["check-refs did not run LAYER"], "cases": 0}
    if layer.get("errors") or not layer.get("cases"):
        return {"ok": False, "problems": ["LAYER failed to run"] + list(layer.get("errors") or []), "layer": layer}
    old_tol = S.meta.get("tol")
    measured = layer["max_err"]
    if isinstance(layer.get("max_err_out"), dict):
        measured = max(float(v["max_err"]) for v in layer["max_err_out"].values())
    cal = calibration(float(derived), measured, float(noise), old_tol)
    cal["derivation"]["noise_from"] = noise_from
    out_scale = None
    if options["per_output_tol"]:
        po = {"option": "judge_options.per_output_tol", "applied": False}
        cmp0 = S.meta.get("compare") or {}
        mo = layer.get("max_err_out")
        if cmp0.get("form") != "decoder_residual" or cmp0.get("topk_out") or not mo:
            po["why"] = "not a decoder_residual layer (or it returns its own top-k): the single tol"
        else:
            po.update(per_output_tol(float(derived), {k: mo[k]["max_err"] for k in mo}, float(noise),
                                     round(cal["layer_tol"], 6)), option="judge_options.per_output_tol")
            if po["applied"] and not task_supports_out_scale(S.meta):
                po.update(applied=False, why="the task's UT does not judge meta.compare.out_scale (judge_options."
                                             "judge_fix t25b/1 not declared): re-freeze; the single tol stays")
            if po["applied"]:
                out_scale = dict(po["out_scale"])
        cal["per_output"] = po
    cal.update(noise=float(noise), noise_from=noise_from, derived=float(derived), measured=measured,
               measured_worst=layer.get("worst"), cases=layer.get("cases"), recorded_at_tol=old_tol,
               weak_controls={}, all_steps=bool((check or {}).get("all_steps")), tie_tokens=layer.get("tie_tokens", 0),
               refs_sha=sha0, options=options)
    tv = tv_plan(S.task, S.meta) if options["tv_record"] else None
    cal["tv_plan"] = {"option": "judge_options.tv_record", "on": options["tv_record"], "plan": tv}
    cal["problems"] += control_problems(nm, _task_control_names(S.task))
    if cal["problems"]:
        cal["ok"] = False
        return cal
    offline = offline_records(S.meta)
    fnum = dict(nm, layer_tol_derivation=cal["derivation"])
    caught, weak, path = {}, {}, None
    if cal["margin_proven"]:
        path = "proven"
        caught = {n: list((r or {}).get("checks") or []) for n, r in (nm.get("negative_controls") or {}).items()}
        cal["margin"] = f"proven by Freeze: every control failed at tol {old_tol} >= {cal['margin_tol']:.4g}"
    if path is None and offline is not None:
        fresh = fresh_tol_at(cal["margin_tol"], fnum)
        tvp = []
        if tv is None:
            caught, weak = offline_margin(offline, cal["margin_tol"], fresh=fresh)
        else:
            caught, weak, tvp = offline_margin_tv(offline, cal["margin_tol"], tv, fresh=fresh)
        if not weak and not tvp:
            path = "offline"
            cal["margin"] = (f"offline: the per-case errors Freeze recorded "
                             f"({(S.meta.get('compare') or {}).get('form')}: independent of the tol)")
        else:
            cal["offline_attempt"] = {"caught": caught, "weak": sorted(weak), "tv_problems": tvp}
    if path is None:
        pre = tv_margin_precheck(S.meta, tv, cal) if tv else []
        if pre:
            path = "tv_precheck"
            cal.update(margin="not run: a tv control's plan checks do not all fail it at the margin tol (recorded "
                              "per-case errors)")
            cal["problems"] += pre
        else:
            path = "rerun"
            os.makedirs(work, exist_ok=True)
            report = os.path.join(work, "controls_at_margin.json")
            ok, line, rep = margin_rerun(S.task, cal["margin_tol"], report, gpu_ids=gpu_ids, kut=kut, work=work,
                                         out_scale=out_scale)
            tvp = []
            if tv is None:
                caught, weak, other = margin_verdicts(rep)
            else:
                caught, weak, other, tvp = margin_verdicts_tv(rep, tv, cal["margin_tol"])
            cal.update(margin=line, margin_report=report)
            if not rep.get("task_controls"):
                other = other or [line]
            records = rep.get("task_controls") if weak else None
            fresh = fresh_tol_at(cal["margin_tol"], nm) if records else None
            cal["problems"] += weak_problems(weak, cal["margin_tol"], records, fresh, rerun=True) + tvp
            cal["problems"] += [f"margin run: {e}" for e in other]
    term = weak_detail(weak, cal) if weak else binding_term(cal)
    if weak:
        cal["problems"] = [p + f" [missed at {(weak.get(p.split(':')[0][8:]) or {}).get('missed_at')}; binding term "
                               f"of layer_tol: {term}]" if p.startswith("control ") and p.split(":")[0][8:] in weak
                           else p for p in cal["problems"]]
    cal["margin_path"] = path
    cal["binding_term"] = term
    cal["caught_at_margin"], cal["weak_controls"] = caught, weak
    cal["controls"] = {n: {"caught_at_margin": list(v), "path": path, "ok": True} for n, v in caught.items()}
    cal["controls"].update({n: {"caught_at_margin": [], "path": path, "ok": False,
                                "missed_at": w.get("missed_at"), "binding_term": w.get("binding_term")}
                            for n, w in weak.items()})
    cal["ok"] = not cal["problems"]
    return json.loads(json.dumps(cal, default=str))
