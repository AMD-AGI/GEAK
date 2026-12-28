"""Negative controls of the layer UT judge (judge-process half; NOT vendored).

The catalogue (``CONTROLS``, ``CATEGORIES``), the generic control list of a task (``default_controls``), the
generic control overlays (``render_control`` / ``build_control_overlay``: source from ``controls_rt``), the task
controls (``task_controls``, static rule S15 ``check_task_controls``), the "must FAIL" rules (``eval_control`` /
``eval_task_control``, R12), the unrun rule (R21 ``_unrun_controls``), the record (``record_task_controls``: into meta
before lock, into the verdict on a cold verify, U-D11 ``same_caught_set``), the family category coverage (J-F5
``category_problems``). The OLD tv run spec (``tv_run_spec``) and the witness order (U-D18 ``witness_order``) decide
no verdict and live in ``tools/plan_controls.py`` (DECISIONS MKSLIM3-T6-1).
"""

import fnmatch
import importlib.util
import json
import math
import os
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(_HERE, "CONSTANTS.json")))


# new: D-2
def _rt():
    """controls_rt.py next to this file (the vendored run-time half)."""
    m = sys.modules.get("_mk_judge_controls_rt")
    if m is None:
        spec = importlib.util.spec_from_file_location("_mk_judge_controls_rt", os.path.join(_HERE, "controls_rt.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        sys.modules["_mk_judge_controls_rt"] = m
    return m


# from: kernel_workflow/layer/scripts/verify_freeze.py:VALUE_SECTIONS:882 @044c6464
VALUE_SECTIONS = ("eager", "random", "graph_replay", "sequence")

# from: kernel_workflow/layer/scripts/verify_freeze.py:CONTROLS:885 @044c6464
CONTROLS = {
    # name: (must_pass, sections that must show a failing case, failing rank: None = any)
    "noop": (True, (), None),
    "within_tol": (True, (), None),
    "scale_out": (False, ("eager", "random", "sequence", "graph_replay"), None),
    "rank_skew": (False, ("eager", "random"), "last"),
    # The first call per input shape is genuine, so only repeated same-shape draws can see it.
    "stale_output": (False, ("random",), None),
    "skip_kv_write": (False, ("sequence",), None),
}

# from: kernel_workflow/layer/scripts/verify_freeze.py:TASK_CONTROLS_DIR:4896 @044c6464
TASK_CONTROLS_DIR = "controls"

# new: J-F5
# The closed category catalogue (families.md 1.10): category -> control names (fnmatch patterns) that satisfy it
# without a ``category`` key in controls.json (the OLD generated names). A controls.json entry may also name its
# category explicitly (``"category": "<cat>"``); ``state:<x>``, ``param:<x>`` and ``kv_write@<pool>`` are open-ended
# (checked by form, ``category_ok``). ``generic`` is always present and never declared.
CATEGORIES = {
    "generic": tuple(CONTROLS),
    "tp_allreduce": ("skip_all_reduce",),
    "norm": ("scale_*norm*", "negate_*norm*"),
    "router": ("wrong_experts",),
    "attn_sink": ("drop_attention_sink",),
    "kv_scale": ("wrong_v_scale", "wrong_kv_dequant_scale"),
    "kv_write": ("skip_kv_write",),
    "topk_out": ("corrupt_topk_out", "drop_topk_out", "unsort_topk_out"),
    "prev_topk": ("corrupt_prev_topk",),
    "index_topk": ("wrong_index_topk",),
    "tv": ("tv_skip_last_kv_slot", "tv_decode_metadata"),
    "tv_state": ("tv_state_accepted", "tv_state_columns"),     # MKSYNC: OLD efb9aa57 hybrid verify (meta.vllm_tv.hybrid)
    "output_gate": ("skip_attn_output_gate",),
    "index_k_write": ("skip_index_k_write",),
    # MKDRAFT-3 (DRAFTER_DESIGN 6): the drafter categories, by the family control ids that satisfy them
    "entry_norm": ("swap_entry_norms",),
    "rope": ("rope_shift_*",),
    "hidden_align": ("hidden_off_by_one",),
    "seed_row": ("seed_row0",),
    "seed_count": ("seed_count_by_position",),
    "seed_fresh": ("stale_seed",),
    "seed_out": ("corrupt_seed_out",),
    "draft_kv_write": ("skip_draft_kv_write",),
    # MKDRAFT3-tv: the controls aimed at a (non-vLLM-tv1) target_verify step itself (families sglang_dsa_decoder,
    # dsv4_hc_*_sglang, decoder_residual_1pool off vLLM); counted only when caught on a target_verify case (PHASE_AIMED)
    "tv_block": ("tv_block_*",),
}
CATEGORY_PREFIXES = ("state:", "param:", "kv_write@")
# new: MKDRAFT3-tv. category -> the phase its controls are aimed at: a control of such a category satisfies it only
# when one of its failing cases (in a check it declares, with a finite error or exact KV-write evidence) is a case of
# that phase (``mt_cases.parse_sig`` of the case's sig); otherwise it is not counted (fail closed).
PHASE_AIMED = {"tv_block": "target_verify"}


# new: MKDRAFT3-tv
def _mt_cases_mod():
    """judge/mt_cases.py (its ``parse_sig``), loaded lazily by path."""
    m = sys.modules.get("_mk_judge_mt_cases")
    if m is None:
        spec = importlib.util.spec_from_file_location("_mk_judge_mt_cases", os.path.join(_HERE, "mt_cases.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["_mk_judge_mt_cases"] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop("_mk_judge_mt_cases", None)
            raise
    return m


# new: MKDRAFT3-tv
def aimed_phase(name, spec=None):
    """The phase a task control is aimed at (``PHASE_AIMED`` of its controls.json category, else of the catalogue
    category its name matches), or None."""
    cat = spec.get("category") if isinstance(spec, dict) else None
    if cat is None:
        cat = next((c for c, pats in CATEGORIES.items() if c in PHASE_AIMED
                    and any(fnmatch.fnmatchcase(str(name), p) for p in pats)), None)
    return PHASE_AIMED.get(cat)


# new: MKDRAFT5-3 (runbook 8 gap 2)
def case_phase(c, M=None):
    """The phase of one report entry: the case's own ``phase`` (the hook's sequence / fresh / kv_write step names the
    step it was built from; rank_exec copies it into the entry) and / or ``mt_cases.parse_sig`` of the sig after the
    case name's last ``:``. None when neither gives one, when the declared phase is not a phase of the case model
    (``ALL_PHASES``), or when the two disagree (fail closed). Never from a control's name."""
    M = M or _mt_cases_mod()
    p = M.parse_sig(str(c.get("case", "")).rsplit(":", 1)[-1])
    sig_ph = p["phase"] if p else None
    if "phase" not in c:
        return sig_ph
    decl = c.get("phase")
    if not isinstance(decl, str) or decl not in tuple(getattr(M, "ALL_PHASES", ())):
        return None
    if sig_ph is not None and sig_ph != decl:
        return None
    return decl


# new: MKDRAFT3-tv; MKDRAFT5-3: the phase from the case (case_phase), not only from its sig
def failing_phases(report, sections):
    """Sorted phases (``case_phase``: the case's own ``phase`` and / or ``mt_cases.parse_sig`` of the sig after the
    case name's last ``:``) of the failing cases of ``sections`` on any rank that show the bug ran (a finite error, or
    exact KV-write evidence); a case without a (consistent) phase counts as no phase."""
    M = _mt_cases_mod()
    out = set()
    for r in (report or {}).values():
        if not isinstance(r, dict):
            continue
        for s in sections:
            for c in _failing(r.get(s)):
                e = c.get("max_rel_err")
                if not ((isinstance(e, (int, float)) and not isinstance(e, bool) and math.isfinite(e))
                        or _is_kv_write_evidence(c)):
                    continue
                ph = case_phase(c, M)
                if ph:
                    out.add(ph)
    return sorted(out)


# new: J-F5
def category_ok(cat):
    """``cat`` is a catalogue category or one of the open forms ``state:<x>`` / ``param:<x>`` / ``kv_write@<pool>``."""
    if not isinstance(cat, str) or not cat:
        return False
    if cat in CATEGORIES:
        return True
    return any(cat.startswith(p) and len(cat) > len(p) for p in CATEGORY_PREFIXES)


# from: kernel_workflow/layer/scripts/verify_freeze.py:_json_file:3599 @044c6464
def _json_file(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None

# from: kernel_workflow/layer/scripts/verify_freeze.py:dsv4_kv_caches:4542 @044c6464 rename: dsv4_kv_caches->kv_cache_names
def kv_cache_names(task):
    """``[(registry name, path)]`` of the live caches in the task's facts/kv.json (the names ``skip_kv_write@<name>``
    takes), in record order; ``[]`` when unreadable."""
    kv = _json_file(os.path.join(task, "facts", "kv.json"))
    out = []
    for c in (kv.get("caches") or []) if isinstance(kv, dict) else []:
        if isinstance(c, dict) and c.get("status") != "no_cache" and isinstance(c.get("key"), str) \
                and isinstance(c.get("path"), str):
            out.append((c["key"], c["path"]))
    return out

# from: kernel_workflow/layer/scripts/verify_freeze.py:default_controls:4587 @044c6464 cut: dsv4 / sgl_c0 / control_set / vllm-only branches -> one skip_kv_write@<pool> per live facts/kv.json pool when more than one is bound (generic rule)
def default_controls(task, meta):
    """The generic controls: ``CONTROLS``; a layer whose facts/kv.json binds more than one live cache adds
    ``skip_kv_write@<name>`` for each (each cache's KV write must be seen on its own: GLM-I7 / MM-I5, an indexer
    cache whose skipped write the whole-layer skip_kv_write hides behind the main cache's)."""
    out = list(CONTROLS)
    names = [k for k, _ in kv_cache_names(task)]
    if len(names) > 1:
        out += [f"skip_kv_write@{k}" for k in names]
    return out


# from: kernel_workflow/layer/scripts/verify_freeze.py:own_outputs:4814 @044c6464
def own_outputs(meta):
    """The ``own``-rule output indices of meta.compare form ``carried`` (None for any other form)."""
    cmp = (meta or {}).get("compare") or {}
    if cmp.get("form") != "carried":
        return None
    return [k for k, o in enumerate(cmp.get("outputs") or []) if o.get("rule") != "increment"]

# from: kernel_workflow/layer/scripts/verify_freeze.py:render_control:4822 @044c6464 cut: layer_capture_path / multi_cache / framework / dsv4 / sgl_state / c0 variants -> controls_rt.render (one template, hook kv_rows / split_out / join_out, D-2)
def render_control(name, orig_file, impl_attr, tol, decoder=False, own=None):
    """The control adapter's source (``controls_rt.render``). ``own`` (form ``carried``: ``own_outputs``):
    within_tol scales only those outputs; ``decoder`` (form decoder_residual): within_tol on the branch only.
    ``skip_kv_write`` / ``skip_kv_write@<pool>`` restore the rows the task hook ``kv_rows`` names."""
    return _rt().render(name, orig_file, impl_attr, tol, decoder=decoder, own=own)


# from: kernel_workflow/layer/scripts/verify_freeze.py:build_control_overlay:4876 @044c6464 cut: layer_capture / multi_cache / framework / dsv4 / sgl_lin / sgl_c0 render args
def build_control_overlay(task, meta, name, tol):
    b = meta.get("candidate_bind") or {}
    if b.get("kind") != "rebind":
        raise RuntimeError(f"controls support candidate_bind.kind=rebind only (got {b.get('kind')!r})")
    # overlay_setup installs the file under its own basename, which must be the impl module.
    work = os.path.join(task, "_verify_controls", name)
    os.makedirs(work, exist_ok=True)
    impl = os.path.join(work, f"{b['impl_module']}.py")
    with open(impl, "w") as fh:
        fh.write(render_control(name, os.path.join(task, b["file"]), b["impl_attr"], tol,
                                decoder=(meta.get("compare") or {}).get("form") == "decoder_residual",
                                own=own_outputs(meta)))
    return rebind_overlay(task, meta, name, impl)


# from: kernel_workflow/layer/scripts/verify_freeze.py:task_controls:4899 @044c6464
def task_controls(task, meta):
    """The extractor's own wrong adapters: ``controls/<name>/<impl_module>.py`` (a complete
    replacement of the adapter file) plus ``controls/controls.json``
    ``{name: {"checks": [sections that must fail], "bug": "..."}}``. Returns [(name, file, spec)]."""
    root = os.path.join(task, TASK_CONTROLS_DIR)
    if not os.path.isdir(root):
        return []
    b = meta.get("candidate_bind") or {}
    try:
        with open(os.path.join(root, "controls.json")) as fh:
            specs = json.load(fh)
    except (OSError, ValueError):
        specs = {}
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(d) and not name.startswith(("_", ".")):
            out.append((name, os.path.join(d, f"{b.get('impl_module', 'mk_adapter')}.py"), specs.get(name) or {}))
    return out

# from: kernel_workflow/layer/scripts/verify_freeze.py:rebind_overlay:4920 @044c6464 cut: overlay_setup.py path <task>/ -> <task>/mk_ut/
def rebind_overlay(task, meta, name, impl):
    import subprocess
    b = meta.get("candidate_bind") or {}
    if not os.path.isfile(impl):
        raise RuntimeError(f"control {name}: {impl} missing (the file must be named after impl_module)")
    overlay = os.path.join(task, f"_verify_overlay_{name}")
    shutil.rmtree(overlay, ignore_errors=True)
    r = subprocess.run([sys.executable, os.path.join(task, "mk_ut", "overlay_setup.py"), "add-rebind",
                        "--target", b["target"], "--impl-module", b["impl_module"],
                        "--impl-attr", b["impl_attr"], "--impl-file", impl,
                        "--overlay", overlay, "--from", os.path.join(task, "baseline_overlay")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"control overlay {name}: {r.stderr[-800:]}")
    return overlay


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_task_controls:3607 @044c6464 cut: + category key rule (J-F5) and below_tol refused with a category (D-8/S-5)
def check_task_controls(task, meta, rep, graph):
    """``controls/`` is well formed before any GPU work: every control dir is listed in
    ``controls.json`` and back, has its adapter file and compiles, and names only real checks."""
    root = os.path.join(task, TASK_CONTROLS_DIR)
    if not os.path.isdir(root):
        return
    valid = [s for s in VALUE_SECTIONS if graph or s != "graph_replay"]
    try:
        with open(os.path.join(root, "controls.json")) as fh:
            specs = json.load(fh)
    except (OSError, ValueError) as exc:
        rep.err(f"{TASK_CONTROLS_DIR}/controls.json unreadable: {exc}")
        return
    if not isinstance(specs, dict):
        rep.err(f"{TASK_CONTROLS_DIR}/controls.json must map control name -> {{checks, bug}}")
        return
    found = {n for n, _, _ in task_controls(task, meta)}
    dropped = (meta or {}).get("controls_not_generated")
    if dropped is not None:     # a planned control left out, with evidence
        rep.info["controls_not_generated"] = dropped
        if not isinstance(dropped, dict) or any(
                not isinstance(v, dict) or not isinstance(v.get("evidence"), str) or not v["evidence"].strip()
                for v in dropped.values()):
            rep.err("meta.controls_not_generated must map control name -> {kind, path, evidence}")
    for name in sorted(set(specs) - found):
        rep.err(f"task control {name}: listed in controls.json but {TASK_CONTROLS_DIR}/{name}/ is missing")
    for name, impl, _ in task_controls(task, meta):
        spec = specs.get(name)
        if not isinstance(spec, dict):
            rep.err(f"task control {name}: not listed in controls.json")
            continue
        checks = spec.get("checks")
        if "category" in spec:      # new: J-F5
            if not category_ok(spec["category"]):
                rep.err(f"task control {name}: category {spec['category']!r} is not in the catalogue "
                        f"{sorted(CATEGORIES)} nor state:<x> / param:<x> / kv_write@<pool>")
            if "below_tol" in spec:     # new: D-8/S-5
                rep.err(f"task control {name}: a below_tol control cannot stand for category {spec['category']!r} "
                        "(a category needs a caught control)")
        if "below_tol" in spec:
            if not isinstance(spec["below_tol"], str) or not spec["below_tol"].strip():
                rep.err(f"task control {name}: below_tol must say why the bug stays below tol")
            if checks:
                rep.err(f"task control {name}: a below_tol control names no checks (got {checks})")
        elif not isinstance(checks, list) or not checks:
            rep.err(f"task control {name}: checks must be a non-empty list of {valid}")
        else:
            bad = [c for c in checks if c not in valid]
            if bad:
                rep.err(f"task control {name}: unknown checks {bad}; a control can name only {valid}")
        if not os.path.isfile(impl):
            rep.err(f"task control {name}: {os.path.relpath(impl, task)} missing "
                    "(the file is named after candidate_bind.impl_module)")
            continue
        try:
            with open(impl) as fh:
                compile(fh.read(), impl, "exec")
        except SyntaxError as exc:
            rep.err(f"task control {name}: {exc}")


# from: kernel_workflow/layer/scripts/verify_freeze.py:_value_cases:3665 @044c6464
def _value_cases(section):
    return [c for c in section or [] if isinstance(c, dict) and c.get("case") != "output_independence"]

# from: kernel_workflow/layer/scripts/verify_freeze.py:_failing:3669 @044c6464
def _failing(section):
    return [c for c in _value_cases(section) if c.get("correct") is not True]

# from: kernel_workflow/layer/scripts/verify_freeze.py:_max_err:3673 @044c6464
def _max_err(report):
    """The largest finite ``max_rel_err`` over every value check of every rank, or None."""
    errs = [c.get("max_rel_err") for r in (report or {}).values() if isinstance(r, dict)
            for s in VALUE_SECTIONS for c in _value_cases(r.get(s))]
    errs = [e for e in errs if isinstance(e, (int, float)) and math.isfinite(e)]
    return max(errs) if errs else None

# from: kernel_workflow/layer/scripts/verify_freeze.py:_case_errors:3681 @044c6464
def _case_errors(report, digits=5):
    """{section: {case: largest max_rel_err over ranks}}: which case of a check saw a control (a bug
    seen at one context bucket and not another, or only once the layer reads its own KV writes)."""
    out = {}
    for r in (report or {}).values():
        if not isinstance(r, dict):
            continue
        for s in VALUE_SECTIONS:
            for c in _value_cases(r.get(s)):
                e = c.get("max_rel_err")
                if isinstance(e, (int, float)) and math.isfinite(e):
                    k = str(c.get("case"))
                    e = max(e, out.get(s, {}).get(k, 0.0))
                    out.setdefault(s, {})[k] = e if digits is None else round(e, digits)
    return out

# from: kernel_workflow/layer/scripts/verify_freeze.py:_nonfinite_failures:3698 @044c6464
def _nonfinite_failures(report):
    """{section: [case]} failing on some rank without a finite error (NaN/inf output, an exception):
    these fail at every tol."""
    out = {}
    for r in (report or {}).values():
        if not isinstance(r, dict):
            continue
        for s in VALUE_SECTIONS:
            for c in _failing(r.get(s)):
                e = c.get("max_rel_err")
                if not (isinstance(e, (int, float)) and math.isfinite(e)):
                    k = str(c.get("case"))
                    if k not in out.setdefault(s, []):
                        out[s].append(k)
    return out

# Notes the harnesses put on a failing case without a finite error that say nothing about the candidate's numbers
# (an exception or a capture failure, not a different result), matched by prefix:
#   mp_harness graph_replay_check: "capture failed on at least one rank", "graph_replay_raised: <exc>";
#   harness_lib graph replay: "graph_replay_raised (OOB/stale under replay): <exc>";
#   harness_lib check_random_vs_baseline (per draw; does NOT make the leg incomplete): "value-parity raised: <exc>";
#   harness_lib assert_independent_outputs: "independence_check_raised: <exc>", "no_tensor_output: ...".
# A blacklist: a failing non-finite case with any other note (or none) counts as the bug having run.
# from: kernel_workflow/layer/scripts/verify_freeze.py:_NOT_RUN_NOTES:3722 @044c6464
_NOT_RUN_NOTES = ("capture failed", "graph_replay_raised", "value-parity raised", "independence_check_raised",
                  "no_tensor_output")

# from: kernel_workflow/layer/scripts/verify_freeze.py:_is_kv_write_evidence:3726 @044c6464
def _is_kv_write_evidence(c):
    """A failing case that itself proves the candidate wrote different cache bytes: an exact KV-write comparison
    (``mp_harness.check_kv_write`` / ``check_kv_write_caches``: case ``kv_write[i]:<sig>`` / ``kv_write:<cache>[i]:<sig>``
    with a numeric ``kv_code_frac``). Positive evidence only (a whitelist): a value case without a finite error may
    be an exception harness_lib.correct() swallowed (OOM under pool contention, ``(False, inf)`` with no note) and
    never shows that a control's bug ran."""
    f = c.get("kv_code_frac")
    return (str(c.get("case", "")).startswith("kv_write") and isinstance(f, (int, float))
            and not isinstance(f, bool) and math.isfinite(f) and not str(c.get("note", "")).startswith(_NOT_RUN_NOTES))

# from: kernel_workflow/layer/scripts/verify_freeze.py:_bug_ran_nonfinite:3737 @044c6464
def _bug_ran_nonfinite(report):
    """{section: [case]} failing without a finite error where the failure itself shows the candidate computed
    something different: only an exact KV-write mismatch (``_is_kv_write_evidence``). Graph capture failures,
    replay / harness exceptions and value cases with no finite error (NaN outputs cannot be told apart from a
    swallowed exception in the report) never count."""
    out = {}
    for r in (report or {}).values():
        if not isinstance(r, dict):
            continue
        for s in VALUE_SECTIONS:
            for c in _failing(r.get(s)):
                e = c.get("max_rel_err")
                if isinstance(e, (int, float)) and math.isfinite(e):
                    continue
                if not _is_kv_write_evidence(c):
                    continue
                k = str(c.get("case"))
                if k not in out.setdefault(s, []):
                    out[s].append(k)
    return {s: v for s, v in out.items() if v}

# from: kernel_workflow/layer/scripts/verify_freeze.py:_no_effect_why:3759 @044c6464
def _no_effect_why(spec, ran, nonfinite):
    """NO_EFFECT, plus (only when the report has non-finite failing cases) where they were and why they did not
    count; a control with no failing case at all gets the plain NO_EFFECT string."""
    if ran:
        return NO_EFFECT + (f" (non-finite failures only in {sorted(ran)}, none in its checks "
                            f"{list(spec.get('checks') or [])})" if "below_tol" not in spec else
                            f" (non-finite failures in {sorted(ran)}: a below_tol control must change a finite "
                            "error; declare the checks that catch it instead)")
    if nonfinite:
        return NO_EFFECT + (f" (only failures without a finite error that are not exact KV-write mismatches in "
                            f"{sorted(nonfinite)}: graph capture failures / harness exceptions / non-finite outputs "
                            "do not show the bug ran)")
    return NO_EFFECT

# from: kernel_workflow/layer/scripts/verify_freeze.py:NO_EFFECT:3774 @044c6464
NO_EFFECT = ("the wrong adapter changed nothing (max_rel_err 0 in every check): its bug never ran, "
             "so this says nothing about the unittest; fix the control")

# from: kernel_workflow/layer/scripts/verify_freeze.py:eval_control:3973 @044c6464 cut: SGL_C0_DIAG_CONTROLS diagnostic branch (c0 controls cut, nothing replaces them)
def eval_control(name, ok, incomplete, report, tp, graph):
    """(verdict_ok, summary) for one generic control's merged ``correct`` leg."""
    good, summary = _eval_control_rule(name, ok, incomplete, report, tp, graph)
    return good, summary


# from: kernel_workflow/layer/scripts/verify_freeze.py:_eval_control_rule:3983 @044c6464 cut: SGL_C0_ALL_CONTROLS lookup (c0 ring controls cut)
def _eval_control_rule(name, ok, incomplete, report, tp, graph):
    base = name.partition("@")[0]
    # skip_kv_write@<cache>: skip_kv_write's rule
    must_pass, sections, which = CONTROLS[base]
    fails = {rk: {s: len(_failing((r or {}).get(s))) for s in VALUE_SECTIONS}
             for rk, r in (report or {}).items()}
    summary = {"ok": ok, "incomplete": incomplete, "failing_cases": fails, "case_errors": _case_errors(report)}
    if incomplete:
        return False, dict(summary, why=f"leg incomplete: {incomplete}")
    if must_pass:
        return (ok is True), dict(summary, why="" if ok else "a correct candidate was rejected")
    if ok:
        return False, dict(summary, why="a wrong candidate PASSED: the unittest cannot see this bug")
    ranks = [f"rank{tp - 1}"] if which == "last" else list(fails)
    missing = []
    for s in sections:
        if s == "graph_replay" and not graph:
            continue
        if not any(fails.get(rk, {}).get(s) for rk in ranks):
            missing.append(s)
    if missing:
        return False, dict(summary, why=f"failure not seen by {missing} (the check that can see it)")
    return True, dict(summary, why="")


# from: kernel_workflow/layer/scripts/verify_freeze.py:eval_task_control:4937 @044c6464 cut: + required (family / required control: below_tol refused, D-8/S-5)
def eval_task_control(name, spec, ok, incomplete, report, any_check=False, *, required=False):
    """(verdict_ok, summary) for one of the extractor's controls: it must FAIL, in every check
    ``spec.checks`` names (default, or ``any_check``: in any check), and its smallest failing error
    is recorded. ``any_check`` is Contract's rule at a calibrated tol, where an attention-branch bug
    may be left to the sequence check alone. A ``below_tol`` control documents a bug the unittest
    cannot see at this tol: it only has to change the output, which proves the bug ran. A family /
    required control (``required``, or a controls.json entry with a ``category``) may not be ``below_tol``."""
    fails = {rk: {s: len(_failing((r or {}).get(s))) for s in VALUE_SECTIONS}
             for rk, r in (report or {}).items()}
    errs = [c.get("max_rel_err") for r in (report or {}).values() if isinstance(r, dict)
            for s in VALUE_SECTIONS for c in _failing(r.get(s))]
    errs = [e for e in errs if isinstance(e, (int, float)) and math.isfinite(e)]
    seen = sorted({s for f in fails.values() for s, n in f.items() if n})
    worst = _max_err(report)
    summary = {"ok": ok, "incomplete": incomplete, "failing_cases": fails, "checks": seen,
               "min_failing_err": min(errs) if errs else None, "max_rel_err": worst,
               "bug": spec.get("bug", ""), "case_errors": _case_errors(report),
               "case_errors_exact": _case_errors(report, None), "nonfinite_cases": _nonfinite_failures(report)}
    if "category" in spec:      # new: J-F5
        summary["category"] = spec["category"]
    aimed = aimed_phase(name, spec)
    if aimed:                   # new: MKDRAFT3-tv (only controls of a PHASE_AIMED category carry it)
        summary["aimed_phase"] = aimed
        summary["failing_phases"] = failing_phases(
            report, list(VALUE_SECTIONS) if any_check else [c for c in (spec.get("checks") or ()) if c in VALUE_SECTIONS])
    if "below_tol" in spec:
        summary["below_tol"] = spec["below_tol"]
        if required or "category" in spec:      # new: D-8/S-5
            return False, dict(summary, why="below_tol is not allowed for a family / required control: it must be "
                                            "caught (declare the checks that catch it)")
    if incomplete:
        return False, dict(summary, why=f"leg incomplete: {incomplete}")
    # The bug ran when some finite error moved, or when one of its own checks failed without a finite error in a
    # way that shows a different result -- only an exact KV-write mismatch (_is_kv_write_evidence): GLM-I14, a skipped
    # index-K write seen only by the sequence check's kv_write cases. NaN outputs, graph capture / replay exceptions and
    # value cases without a finite error never count (harness_lib.correct swallows exceptions as (False, inf)).
    ran = _bug_ran_nonfinite(report)
    declared = [] if "below_tol" in spec else \
        sorted(ran) if any_check else [c for c in (spec.get("checks") or ()) if ran.get(c)]
    if not worst and not declared:
        return False, dict(summary, why=_no_effect_why(spec, ran, summary["nonfinite_cases"]))
    if "below_tol" in spec:
        return True, dict(summary, why=f"(below_tol, largest error {worst or 0:.3g})")
    if ok:
        return False, dict(summary, why=f"a wrong candidate PASSED (largest error {worst or 0:.3g}): "
                                        "the unittest cannot see this bug")
    # With no finite error moved (the GLM-I14 path) a declared check counts only where the bug is shown to have run:
    # a capture failure / harness exception there does not stand in for it. With worst > 0 the rule is unchanged.
    evidence = seen if worst else ran
    missing = [] if any_check else [s for s in spec.get("checks") or () if s not in evidence]
    if missing:
        return False, dict(summary, why=f"failure not seen by {missing} (the checks controls.json names)")
    return True, dict(summary, why="")


# from: kernel_workflow/layer/scripts/verify_freeze.py:_unrun_controls:5292 @044c6464
def _unrun_controls(rep):
    """dev_final FIN-6 (judge relax R1 / oldtask OT-1): the controls (generic and task) whose verdict is a FAIL with a
    "control could not run" reason (a pool that could not be spawned, submitted to or collected from, or a judging
    error). ``record_task_controls`` rewrites meta.numerics.negative_controls from the task controls that passed, so
    such a control would silently drop out of the set Contract calibrates against: --record then records nothing."""
    out = []
    for key, what in (("controls", "control"), ("task_controls", "task control")):
        for n, r in sorted((rep.info.get(key) or {}).items()):
            if isinstance(r, dict) and r.get("verdict") == "FAIL" \
                    and str(r.get("why", "")).startswith("control could not run"):
                out.append(f"{what} {n}")
    return out

# from: kernel_workflow/layer/scripts/verify_freeze.py:record_task_controls:5306 @044c6464 cut: + into ('meta' = OLD body; 'verdict' returns the record and never writes meta, U-D11)
def record_task_controls(task, rep, *, into):
    """Write the task controls' smallest failing errors to meta.numerics.negative_controls
    (Contract calibrates the tolerance against them), and the below_tol controls' largest error
    to meta.numerics.below_tol_controls. Each record keeps every case's error and the cases that
    failed without one, so Contract can judge a control at another tol without re-running it when
    the error does not depend on the tol (meta.compare). meta.json is not pinned.
    ``into='verdict'`` (cold verify, U-D11): meta.json is never touched; returns
    ``{"negative_controls": ..., "below_tol_controls": ...}`` for the verdict's measures."""
    if into not in ("meta", "verdict"):
        raise ValueError(f"record_task_controls: into must be 'meta' or 'verdict' (got {into!r})")
    passed = {n: r for n, r in (rep.info.get("task_controls") or {}).items() if r.get("verdict") == "ok"}
    got = {n: {"min_failing_err": r.get("min_failing_err"), "checks": r.get("checks"), "bug": r.get("bug", ""),
               "case_errors": r.get("case_errors_exact") or {}, "nonfinite_cases": r.get("nonfinite_cases") or {}}
           for n, r in passed.items() if "below_tol" not in r}
    below = {n: {"max_rel_err": r.get("max_rel_err"), "bug": r.get("bug", ""), "why": r["below_tol"]}
             for n, r in passed.items() if "below_tol" in r}
    if into == "verdict":       # new: U-D11
        return {"negative_controls": got, "below_tol_controls": below}
    if not got and not below:
        return {}
    path = os.path.join(task, "meta.json")
    with open(path) as fh:
        meta = json.load(fh)
    numerics = meta.setdefault("numerics", {})
    numerics["negative_controls"] = got
    if below:
        numerics["below_tol_controls"] = below
    else:
        numerics.pop("below_tol_controls", None)
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2)
    return got


# new: U-D11
def _record_parts(rec):
    """(negative_controls, below_tol_controls) of a meta record (``meta.numerics``, or its negative_controls dict
    alone) or a verdict record (``record_task_controls(into='verdict')``)."""
    rec = rec if isinstance(rec, dict) else {}
    if isinstance(rec.get("negative_controls"), dict):
        return rec["negative_controls"], rec.get("below_tol_controls") or {}
    return rec, {}


# new: U-D11
def same_caught_set(meta_record, verdict_record, tol=None):
    """Problems (``[]`` = equal) between the controls recorded in meta before lock and a cold verify's recomputation:
    the same caught set (``negative_controls`` names), the same below_tol set, the same failing checks per control;
    the numbers may differ by GPU noise, but each verdict ``min_failing_err`` must still clear ``tol`` (S11c rule:
    a non-finite one needs ``nonfinite_cases`` in one of its checks)."""
    m_nc, m_bt = _record_parts(meta_record)
    v_nc, v_bt = _record_parts(verdict_record)
    out = []
    for n in sorted(set(m_nc) - set(v_nc)):
        out.append(f"control {n}: caught in the meta record, not caught by verify")
    for n in sorted(set(v_nc) - set(m_nc)):
        out.append(f"control {n}: caught by verify, not in the meta record")
    if sorted(m_bt) != sorted(v_bt):
        out.append(f"below_tol controls differ: meta {sorted(m_bt)} != verify {sorted(v_bt)}")
    for n in sorted(set(m_nc) & set(v_nc)):
        mc = sorted((m_nc[n] or {}).get("checks") or [])
        vc = sorted((v_nc[n] or {}).get("checks") or [])
        if mc != vc:
            out.append(f"control {n}: failing checks differ: meta {mc} != verify {vc}")
    for n in sorted(v_nc):
        v = v_nc[n] if isinstance(v_nc[n], dict) else {}
        e = v.get("min_failing_err")
        if isinstance(e, (int, float)) and not isinstance(e, bool) and math.isfinite(e):
            if tol and e <= tol:
                out.append(f"control {n}: min_failing_err={e} does not clear tol={tol}")
            continue
        nf, checks = v.get("nonfinite_cases"), v.get("checks")
        if not (isinstance(nf, dict) and any(nf.get(c) for c in (checks or []))):
            out.append(f"control {n}: min_failing_err={e} does not clear tol={tol}")
    return out


# new: MKDRAFT5-2 (runbook 8 gap 1, MKDRAFT4-3)
def rerecord_problems(meta_record, verdict_record, rendered, tol=None):
    """Problems (``[]`` = the freeze may re-record) of a controls run on a task whose meta already holds a record,
    when the run is the author's ``controls`` step (never the cold verify). ``rendered``: the task controls that ran.
    The old record's controls (caught + below_tol) = O; the NEW controls = ``rendered`` - O.

    * no new control (the control set is unchanged): exactly ``same_caught_set`` (as before);
    * new controls: the old part is held to ``same_caught_set`` (every control of O recorded again, caught ones still
      caught with the same failing checks and clearing tol, the same below_tol set; one that is no longer rendered
      is "caught in the meta record, not caught"), and every new control must be CAUGHT (not below_tol, not missing)
      and clear tol (``same_caught_set``'s tol rule). J-F5 categories and every control's own verdict are judged
      before, unchanged."""
    m_nc, m_bt = _record_parts(meta_record)
    v_nc, v_bt = _record_parts(verdict_record)
    old = set(m_nc) | set(m_bt)
    new = sorted(set(rendered or ()) - old)
    if not new:
        return same_caught_set(meta_record, verdict_record, tol=tol)
    out = same_caught_set({"negative_controls": m_nc, "below_tol_controls": m_bt},
                          {"negative_controls": {n: v for n, v in v_nc.items() if n in old},
                           "below_tol_controls": {n: v for n, v in v_bt.items() if n in old}}, tol=tol)
    for n in new:
        if n not in v_nc:
            out.append(f"new control {n}: not caught ({'below_tol' if n in v_bt else 'not recorded'}): a control "
                       "added to a recorded task must be caught")
            continue
        out += same_caught_set({"negative_controls": {n: v_nc[n]}}, {"negative_controls": {n: v_nc[n]}}, tol=tol)
    return out


# new: J-F5
def _fget(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


# new: J-F5
def _family_mod():
    """judge/family.py (another work package), loaded lazily by path."""
    m = sys.modules.get("_mk_judge_family")
    if m is None:
        path = os.path.join(_HERE, "family.py")
        if not os.path.isfile(path):
            raise RuntimeError("judge/family.py missing: a family 'when' expression cannot be evaluated")
        spec = importlib.util.spec_from_file_location("_mk_judge_family", path)
        m = importlib.util.module_from_spec(spec)
        sys.modules["_mk_judge_family"] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop("_mk_judge_family", None)
            raise
    return m


# new: J-F5
def _caught(r):
    return isinstance(r, dict) and r.get("verdict") == "ok" and "below_tol" not in r and not r.get("diagnostic")


# new: J-F5
def category_problems(fam, iface, task_results, controls_json, generic_results, *, env=None):
    """Problems: every required, non-``record_only`` category of ``fam.negative_controls.required_categories`` whose
    ``when`` holds (``family.eval_expr(when, env)``; ``env`` default ``{"iface": iface}``) has at least one CAUGHT
    control (``verdict == "ok"``, not below_tol): a task control whose controls.json entry names the category, or a
    family control (``negative_controls.controls[].id``) of that category, or a control whose name matches the
    catalogue (``CATEGORIES``); ``kv_write@<pool>`` is satisfied by the generic ``skip_kv_write@<pool>`` (or
    ``skip_kv_write`` when the layer has one pool). ``generic`` is never declared (always run)."""
    nc = _fget(fam, "negative_controls") or {}
    reqs = _fget(nc, "required_categories") or []
    fam_ctl = {c.get("id"): c.get("category") for c in (_fget(nc, "controls") or []) if isinstance(c, dict)}
    specs = controls_json if isinstance(controls_json, dict) else {}
    task_results = task_results or {}
    generic_results = generic_results or {}
    out = []
    for req in reqs:
        if isinstance(req, str):
            cat, when, rec_only = req, None, False
        elif isinstance(req, dict):
            cat, when, rec_only = req.get("category"), req.get("when"), bool(req.get("record_only"))
        else:
            out.append(f"family required category {req!r}: not a string / object")
            continue
        if not category_ok(cat):
            out.append(f"family required category {cat!r}: not in the catalogue")
            continue
        if rec_only or cat == "generic":
            continue
        if when:
            try:
                holds = _family_mod().eval_expr(when, env if env is not None else {"iface": iface})
            except Exception as exc:  # noqa: BLE001  (fail closed: the category is required)
                out.append(f"category {cat}: when {when!r} cannot be evaluated ({type(exc).__name__}: {exc}); "
                           "treated as required")
                holds = True
            if not holds:
                continue
        names = [n for n, s in specs.items() if isinstance(s, dict) and s.get("category") == cat]
        names += [i for i, c in fam_ctl.items() if c == cat]
        pats = CATEGORIES.get(cat, ())
        names += [n for n in task_results if any(fnmatch.fnmatchcase(n, p) for p in pats)
                  and not (isinstance(specs.get(n), dict) and "category" in specs[n])]
        gen = {}
        if cat.startswith("kv_write@"):
            pool = cat.partition("@")[2]
            gen = {k: v for k, v in generic_results.items() if k == f"skip_kv_write@{pool}"}
            if not gen and not any(k.startswith("skip_kv_write@") for k in generic_results):
                gen = {k: v for k, v in generic_results.items() if k == "skip_kv_write"}
        elif cat == "kv_write":
            gen = {k: v for k, v in generic_results.items() if k.partition("@")[0] == "skip_kv_write"}
        caught = sorted({n for n in names if _caught(task_results.get(n))} | {k for k, v in gen.items() if _caught(v)})
        ph = PHASE_AIMED.get(cat)
        if ph:      # new: MKDRAFT3-tv: caught on a case of the phase it is aimed at, else not counted
            off = [n for n in caught if ph not in ((task_results.get(n) or {}).get("failing_phases") or [])]
            caught = [n for n in caught if n not in off]
            if not caught and off:
                out.append(f"category {cat}: no control caught on a {ph} case (caught only off {ph}: {off}): a "
                           f"required category must have a negative control the unittest catches on a {ph} step")
                continue
        if not caught:
            tried = sorted(set(names) | set(gen))
            out.append(f"category {cat}: no caught control (" + (f"tried {tried}" if tried else "none declared")
                       + "): a required category must have a negative control the unittest catches")
    return out
