#!/usr/bin/env python3
"""``mkut.py scaffold`` (UNPINNED method tool; moved verbatim from the pinned mkut.py, MKSLIM-J4): write a new layer
task's skeleton (mk_ut/ byte copy of the judge run-time half, unittest.py, layer_hooks.py / cases.json skeletons,
run/family.json, kernel_src/mk_adapter.py stub, freeze_spec.json, meta.json). It decides no verdict: everything it
writes is a task input the pinned judge checks (meta tol / draws ceilings, mk_ut bytes vs the manifest, the regime).
Run it as ``python3 -B layer/mkut.py scaffold ...`` (mkut dispatches here; the arguments are unchanged) or directly.
"""
import json
import os
import shutil
import sys

sys.dont_write_bytecode = True
LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LAYER, "judge")
# module resolution as when this code ran inside mkut.py (sys.path[0] = layer/, then judge/): _stub imports the target
# module and the baseline_ref copy looks it up with the same search path
if sys.path and os.path.abspath(sys.path[0] or ".") == os.path.dirname(os.path.abspath(__file__)):
    sys.path[0] = LAYER
sys.path.insert(0, JUDGE)
import cold_verify as CV  # noqa: E402

# from: kernel_workflow/layer/scripts/freeze_layer.py:NATIVE_ENVS_WHY:4948 @044c6464
NATIVE_ENVS_WHY = ("USER_DECISIONS F7: correctness reference with the regime env (e.g. AITER off); speed baseline = "
                   "the production native with speed_baseline env (e.g. AITER on). Recorded only: every leg of this "
                   "tree runs meta.regime.env (a speed-baseline leg is R2)")


def _json(p, d=None):
    return CV._json(p, d)


def _w(p, obj):
    CV.write_json_atomic(p, obj)


def _fail(msg):
    print(f"MKUT_ERROR: {msg}")
    return 1


# ---- scaffold ---------------------------------------------------------------------------------------------
def _stub(target):
    mod, cls = target.split(":")
    params = call = "*args, **kwargs"
    try:
        import importlib
        import inspect
        sig = inspect.signature(getattr(importlib.import_module(mod), cls).forward)
        ps = list(sig.parameters.values())[1:]
        if all(p.kind is p.POSITIONAL_OR_KEYWORD and (p.default is p.empty or p.default is None
                                                     or isinstance(p.default, (bool, int, float, str))) for p in ps):
            params = ", ".join(p.name if p.default is p.empty else f"{p.name}={p.default!r}" for p in ps)
            call = ", ".join(p.name for p in ps)
    except Exception:  # noqa: BLE001 -- not importable here: the generic signature
        pass
    return (f'"""Freeze-time stub candidate (mkut scaffold): identical to native; the layer author replaces the body."""\n'
            "import os\nimport sys\n\n_HERE = os.path.dirname(os.path.abspath(__file__))\n"
            "_KS = (_HERE if os.path.isfile(os.path.join(_HERE, \"mk_runtime\", \"__init__.py\"))\n"
            "       else os.path.join(os.environ.get(\"MK_TASK_DIR\") or os.path.dirname(_HERE), \"kernel_src\"))\n"
            "if _KS not in sys.path:\n    sys.path.insert(0, _KS)\n\n"
            f"from {mod} import {cls} as _Base  # noqa: E402\n\n\nclass Mk{cls}(_Base):\n"
            f'    """Stub: identical to native."""\n\n    def forward(self, {params}):\n'
            f"        return super().forward({call})\n")


def _env_pairs(items, flag):
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or not k.strip():
            raise ValueError(f"{flag} wants K=V with a non-empty K, got {it!r}")
        out[k] = v
    return out


# from: kernel_workflow/layer/scripts/freeze_regime.py:_units:300, derive_override:330 @044c6464 (the bodies over the
# judge's own flag helpers ut_gates._name / _takes_value / check_override / compose)
def _flag_units(flags):
    import ut_gates as UG
    flags, out, i = list(flags), [], 0
    while i < len(flags):
        tok = flags[i]
        if not tok.startswith("-") or UG._NUM.match(tok):
            return None
        if "=" in tok or not UG._takes_value(flags, i):
            out.append((UG._name(tok), [tok]))
            i += 1
        else:
            out.append((UG._name(tok), [tok, flags[i + 1]]))
            i += 2
    return out


def _derive_override(deploy_flags, deploy_env, freeze_flags, freeze_env):
    """The override (env, drop_env, drop_flags, serve_flags; empty keys left out) that ``compose`` turns the production
    regime into the run regime with, or None when no override reproduces it exactly."""
    import ut_gates as UG
    deploy_env = {str(k): str(v) for k, v in (deploy_env or {}).items()}
    freeze_env = {str(k): str(v) for k, v in (freeze_env or {}).items()}
    du, fu = _flag_units(deploy_flags or []), _flag_units(freeze_flags or [])
    if du is None or fu is None:
        return None
    ov = {"env": {k: v for k, v in freeze_env.items() if deploy_env.get(k) != v},
          "drop_env": sorted(k for k in deploy_env if k not in freeze_env), "drop_flags": [], "serve_flags": []}
    fnames = {n for n, _ in fu}
    dmap = {}
    for n, toks in du:
        dmap.setdefault(n, []).append(toks)
    for n in dict.fromkeys(n for n, _ in du):
        if n not in fnames:
            ov["drop_flags"].append(n)
    for n, toks in fu:
        if dmap.get(n) == [toks]:
            continue
        ov["serve_flags"].append(n if len(toks) == 1 and "=" not in toks[0] else
                                 (toks[0] if len(toks) == 1 else f"{toks[0]}={toks[1]}"))
    ov = {k: v for k, v in ov.items() if v}
    try:
        flags, env = UG.compose(deploy_flags or [], deploy_env, [("deploy_regime", ov)])
    except UG.RegimeError:
        return None
    return ov if (flags, env) == (list(freeze_flags or []), freeze_env) else None


# from: kernel_workflow/layer/scripts/freeze_layer.py:regime_aliases:4978, regime_alias_fields:5028 @044c6464 cut:
# --deterministic / --freeze-overrides (the aiter_env table is not in the judge: S11r refuses them)
def _deploy_regime(text, serve, env):
    """``(freeze_overrides, production record)`` of ``--deploy-regime JSON`` (the production regime when the flags /
    env given here are the regime to freeze under). ValueError when it cannot be recorded."""
    import ut_gates as UG
    try:
        prod = UG.check_regime(json.loads(text), "--deploy-regime")
    except (ValueError, UG.RegimeError) as exc:
        raise ValueError(f"--deploy-regime: {exc}")
    if (prod["serve_flags"], prod["env"]) == (list(serve), {str(k): str(v) for k, v in env.items()}):
        raise ValueError("--deploy-regime equals the run regime (--env / serve flags): nothing to record")
    ov = _derive_override(prod["serve_flags"], prod["env"], serve, env)
    if ov is None:
        raise ValueError("--deploy-regime: no override (env set / drop, serve flags drop / set) turns the production "
                         "regime into the flags / env given here; give the flags in the production order")
    return [dict({"source": "deploy_regime"}, **ov)], prod


def _ints(text, flag):
    try:
        return [int(x) for x in str(text or "").split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"{flag} {text!r}: a comma list of integers")


# from: kernel_workflow/layer/scripts/freeze_layer.py:parse_ctx_mix:2009 @044c6464
def _ctx_mix(values, flag):
    out = []
    for v in values or []:
        for part in str(v).split(";"):
            if not part.strip():
                continue
            cl = _ints(part, flag)
            if not cl or min(cl) < 1:
                raise ValueError(f"{flag} {part!r}: contexts must be >= 1")
            if len(set(cl)) < 2:
                raise ValueError(f"{flag} {part!r}: the requests' contexts are all equal (a uniform case is "
                                 f"--widths x --contexts / --verify-num-reqs x the contexts)")
            out.append(cl)
    return out


# from: kernel_workflow/layer/scripts/freeze_layer.py:parse_verify_cases:2053 @044c6464
def _verify_cases(text):
    out = []
    for part in [p.strip() for p in str(text or "").split(",") if p.strip()]:
        r, sep, c = part.partition(":")
        try:
            if not sep:
                raise ValueError
            pair = [int(r), int(c)]
        except ValueError:
            raise ValueError(f"--verify-cases {part!r}: R:C (request count:context) pairs, comma-separated")
        if min(pair) < 1 or pair in out:
            raise ValueError(f"--verify-cases {part!r}: R >= 1, C >= 1, each pair once")
        out.append(pair)
    return out


# from: kernel_workflow/layer/scripts/freeze_layer.py:verify_spec:2072 @044c6464 cut: vllm_tv registry / lm forms
def _mt_spec_keys(a, serve, env, phases):
    """The freeze_spec keys OLD ``freeze_layer init`` wrote for the MT / verify flags (each only when given):
    ``ctx_mix``, ``phases`` (not decode alone), ``q_per_req``, ``verify_num_reqs`` / ``verify_cases`` /
    ``verify_ctx_mix`` / ``verify_contexts``, ``speculative``. ValueError on a flag the deployment contradicts."""
    import mt_cases as M
    out = {}
    if _draft_requested(a, phases):            # MKDRAFT-3: a drafter task (mk.mt/2) never takes the target keys
        return _draft_spec_keys(a, serve, env, phases)
    if a.ctx_mix:
        out["ctx_mix"] = _ctx_mix(a.ctx_mix, "--ctx-mix")
    ph = [M.phase_of(p) for p in phases]
    if ph != [M.DECODE]:
        out["phases"] = [p for p in M.PHASES if p in ph]
    nr, vctx = _ints(a.verify_num_reqs, "--verify-num-reqs"), _ints(a.verify_contexts, "--verify-contexts")
    vmix, vc = _ctx_mix(a.verify_ctx_mix, "--verify-ctx-mix"), _verify_cases(a.verify_cases)
    if M.VERIFY not in ph:
        given = [f for f, v in (("--q-per-req", a.q_per_req is not None), ("--verify-num-reqs", nr),
                                ("--verify-cases", vc), ("--verify-ctx-mix", vmix), ("--verify-contexts", vctx)) if v]
        if given:
            raise ValueError(f"{', '.join(given)} without --phases ...,target_verify")
        return out
    try:
        sp = M.speculative_of(serve, env)
    except M.CaseError as exc:
        raise ValueError(f"serve flags: {exc}")
    if sp is None:
        raise ValueError("target_verify needs the deployed speculative serve flags (--speculative-algorithm / "
                         "--speculative-config): the verify batch is the deployed one")
    if int(sp["topk"]) != M.VERIFY_TOPK or sp["ragged"] not in M.RAGGED_MODES:
        raise ValueError(f"speculative topk {sp['topk']} / ragged {sp['ragged']!r}: chain verify (topk "
                         f"{M.VERIFY_TOPK}) with a static Q only")
    q, fq = a.q_per_req, sp["num_draft_tokens"]
    if q is None and fq is None:
        raise ValueError(f"the serve flags ({sp['algorithm']}) do not give the tokens per request: pass --q-per-req")
    if q is not None and fq is not None and int(q) != int(fq):
        raise ValueError(f"--q-per-req {q} != the serve flags' {fq} ({', '.join(sp['source'])})")
    flags = M._flag_values(serve)
    for f in ("max-running-requests", "max-num-seqs"):
        lim = flags.get(f)
        big = sorted({r for r in nr + [r for r, _ in vc] + [len(cl) for cl in vmix] if lim and r > int(lim)})
        if big:
            raise ValueError(f"verify request count(s) {big} > --{f} {lim} (never deployed)")
    Q = int(q if q is not None else fq)
    out["q_per_req"] = Q
    for k, v in (("verify_num_reqs", nr), ("verify_cases", vc), ("verify_ctx_mix", vmix), ("verify_contexts", vctx)):
        if v:
            out[k] = v
    out["speculative"] = {"algorithm": str(sp["algorithm"]), "num_draft_tokens": Q, "topk": int(sp["topk"])}
    return out


# new: MKDRAFT-3 -- the drafter task flags (meta.mt mk.mt/2 through mt_cases.draft_mt_meta)
DRAFT_ARGS = ("draft_num_reqs", "draft_cases", "draft_contexts", "draft_ctx_mix", "draft_accept_patterns", "draft_seed")


DRAFT_PHASE_NAMES = ("draft_extend", "draft_decode")     # == mt_cases.DRAFT_PHASES (no import on a non-MT task)


def _draft_requested(a, phases):
    return any(str(p).strip() in DRAFT_PHASE_NAMES for p in phases) or any(getattr(a, k, None) for k in DRAFT_ARGS)


def _draft_seed(text):
    """``--draft-seed reuse:<width>`` / ``none``: the DECLARED seed (checked later against facts/draft.json, which
    the capture reads from the framework); required, never defaulted."""
    t = str(text or "").strip().lower()
    if t == "none":
        return {"reuse": False, "width": None}
    k, sep, w = t.partition(":")
    if k == "reuse" and sep:
        try:
            return {"reuse": True, "width": int(w)}
        except ValueError:
            pass
    raise ValueError(f"--draft-seed {text!r}: 'reuse:<width>' (the framework's seed width) or 'none' (required for a "
                     "drafter task: never assumed; facts/draft.json must agree)")


def _draft_spec_keys(a, serve, env, phases):
    """The freeze_spec keys of a DRAFTER task (``--phases`` a subset of draft_extend / draft_decode): ``phases``,
    ``q_per_req`` (the serve flags' num_draft_tokens, ``--q-per-req`` must agree), ``draft_chain`` (the serve flags'
    ``--speculative-num-steps`` - 1), ``draft_num_reqs`` / ``draft_cases`` / ``draft_contexts`` / ``draft_ctx_mix``,
    ``draft_accept_patterns``, ``draft_seed`` (declared), ``speculative``. ValueError on a target phase or target
    flag with them, a deployment without speculative flags, topk != 1, a request count above the deployed limit."""
    import mt_cases as M
    ph = [M.phase_of(p) for p in phases]
    tgt = [p for p in ph if p not in M.DRAFT_PHASES]
    if tgt or not ph:
        raise ValueError(f"--phases {','.join(phases)}: {tgt} with draft phases: the drafter is a separate task "
                         f"(--phases a subset of {','.join(M.DRAFT_PHASES)})")
    given = [f for f, v in (("--ctx-mix", a.ctx_mix), ("--verify-num-reqs", a.verify_num_reqs),
                            ("--verify-cases", a.verify_cases), ("--verify-ctx-mix", a.verify_ctx_mix),
                            ("--verify-contexts", a.verify_contexts)) if v]
    if given:
        raise ValueError(f"{', '.join(given)} in a drafter task (target-task flags; use the --draft-* flags)")
    try:
        sp = M.speculative_of(serve, env)
    except M.CaseError as exc:
        raise ValueError(f"serve flags: {exc}")
    if sp is None:
        raise ValueError("a drafter task needs the deployed speculative serve flags (--speculative-algorithm ...): "
                         "the draft steps are the deployed ones")
    if int(sp["topk"]) != M.DRAFT_TOPK or sp["ragged"] not in M.RAGGED_MODES:
        raise ValueError(f"speculative topk {sp['topk']} / ragged {sp['ragged']!r}: chain drafts (topk "
                         f"{M.DRAFT_TOPK}) with a static Q only")
    q, fq = a.q_per_req, sp["num_draft_tokens"]
    if q is None and fq is None:
        raise ValueError(f"the serve flags ({sp['algorithm']}) do not give the tokens per request: pass --q-per-req")
    if q is not None and fq is not None and int(q) != int(fq):
        raise ValueError(f"--q-per-req {q} != the serve flags' {fq} ({', '.join(sp['source'])})")
    flags = M._flag_values(serve)
    steps = flags.get("speculative-num-steps")
    if not steps:
        raise ValueError("a drafter task needs --speculative-num-steps in the serve flags (chain = num_steps - 1)")
    try:
        chain = int(steps) - 1
    except ValueError:
        raise ValueError(f"--speculative-num-steps {steps!r} is not an integer")
    nr = _ints(a.draft_num_reqs, "--draft-num-reqs")
    dc = _verify_cases(a.draft_cases)
    dctx = _ints(a.draft_contexts, "--draft-contexts")
    dmix = _ctx_mix(a.draft_ctx_mix, "--draft-ctx-mix")
    for f in ("max-running-requests", "max-num-seqs"):
        lim = flags.get(f)
        big = sorted({r for r in nr + [r for r, _ in dc] + [len(cl) for cl in dmix] if lim and r > int(lim)})
        if big:
            raise ValueError(f"draft request count(s) {big} > --{f} {lim} (never deployed)")
    pats = [x.strip() for x in str(a.draft_accept_patterns or "").split(",") if x.strip()]
    Q = int(q if q is not None else fq)
    out = {"phases": [p for p in M.DRAFT_PHASES if p in ph], "q_per_req": Q, "draft_chain": chain,
           "draft_seed": _draft_seed(a.draft_seed)}
    for k, v in (("draft_num_reqs", nr), ("draft_cases", dc), ("draft_contexts", dctx), ("draft_ctx_mix", dmix),
                 ("draft_accept_patterns", pats)):
        if v:
            out[k] = v
    out["speculative"] = {"algorithm": str(sp["algorithm"]), "num_draft_tokens": Q, "topk": int(sp["topk"])}
    return out


# from: kernel_workflow/layer/scripts/freeze_layer.py:_layer_harness:2689 @044c6464 cut: top-k harness (no vendoring)
def _layer_harness(fw, model):
    import mt_cases as M
    if fw == "sglang" and (_json(os.path.join(model, "config.json"), {}) or {}).get("model_type") == "deepseek_v4":
        return "cases_sglang_dsv4_mt"
    return M.HARNESS_SGLANG if fw == "sglang" else M.HARNESS_VLLM


def scaffold(a, serve):
    import family
    task = os.path.abspath(a.task)
    fam_path = os.path.join(LAYER, "families", f"{a.family}.json")
    fam = family.load_family(fam_path)
    phases = a.phases.split(",")
    fw = a.framework
    if fw not in fam["applies_to"]["framework"]:
        return _fail(f"scaffold: family {a.family} does not apply to framework {fw}")
    if not set(phases) <= set(fam["phases_supported"]):
        return _fail(f"scaffold: phases {phases} not in {a.family}.phases_supported {fam['phases_supported']}")
    mod, cls = a.target.split(":") if a.target.count(":") == 1 else ("", "")
    if not mod or not cls or "." in cls:
        return _fail(f"scaffold: --target {a.target!r} is <module>:<LayerClass> (meta.target_callable gets .forward)")
    mts, mt, bad = {}, None, []
    try:        # mt_cases.CaseError is a ValueError
        env = _env_pairs(a.env, "--env")
        speed = _env_pairs(a.speed_env, "--speed-env")
        if a.ctx_mix or phases != ["decode"] or a.q_per_req is not None or a.verify_ctx_mix or any(
                (a.verify_num_reqs, a.verify_cases, a.verify_contexts)) or _draft_requested(a, phases):
            import mt_cases as M
            mts = _mt_spec_keys(a, serve, env, phases)
            mt = M.mt_meta(mts)
            grid = {"widths": [int(x) for x in a.widths.split(",")],
                    "context_buckets": [int(x) for x in a.contexts.split(",")], "mt": mt}
            bad = M.meta_problems(grid) if mt else []
            if mt and M.DECODE not in mt["phases"] and not M.is_draft_meta(grid) and \
                    sorted(grid["widths"]) != M.grid_widths(grid, M.VERIFY):
                bad.append(f"--widths {grid['widths']} of a verify-only task != its verify widths "
                           f"{M.grid_widths(grid, M.VERIFY)}")
    except ValueError as exc:
        return _fail(f"scaffold: {exc}")
    if bad:
        return _fail(f"scaffold: MT cases: {bad}")
    if speed and a.deploy_regime:
        return _fail("scaffold: --speed-env and --deploy-regime name two production regimes: pass one")
    if speed and dict(env, **speed) == env:
        return _fail(f"scaffold: --speed-env {speed!r} changes no variable of --env {env!r} (the production env "
                     "differs from the run regime's); a production env that only DROPS variables of --env (or "
                     "other serve flags) is --deploy-regime '{\"serve_flags\": [...], \"env\": {...}}' (OLD init "
                     "alias: meta.freeze_overrides + meta.native_envs)")
    overrides, production = [], None
    if a.deploy_regime:
        try:
            overrides, production = _deploy_regime(a.deploy_regime, serve, env)
        except ValueError as exc:
            return _fail(f"scaffold: {exc}")
    if os.path.exists(os.path.join(task, "meta.json")):
        return _fail(f"scaffold: {task} already has meta.json (a new task dir, or remove it deliberately)")
    tpl = os.path.join(LAYER, "task_template")
    for d in ("mk_ut", "run", "facts", "reference_io", "layer_weights", "controls", "kernel_src", "baseline_overlay",
              "baseline_ref"):
        os.makedirs(os.path.join(task, d), exist_ok=True)
    for f in CV.RUNTIME_FILES:
        shutil.copyfile(os.path.join(JUDGE, f), os.path.join(task, "mk_ut", f))
    open(os.path.join(task, "mk_ut", "__init__.py"), "w").close()
    shutil.copyfile(os.path.join(tpl, "unittest.py"), os.path.join(task, "unittest.py"))
    for f in ("layer_hooks.py", "cases.json"):
        if not os.path.exists(os.path.join(task, f)):
            shutil.copyfile(os.path.join(tpl, f), os.path.join(task, f))
    shutil.copyfile(fam_path, os.path.join(task, "run", "family.json"))
    if not os.path.exists(os.path.join(task, "controls", "controls.json")):
        _w(os.path.join(task, "controls", "controls.json"), {})
    with open(os.path.join(task, "kernel_src", "mk_adapter.py"), "w") as fh:
        fh.write(_stub(a.target))
    try:
        import importlib.util
        src = importlib.util.find_spec(mod).origin
        shutil.copyfile(src, os.path.join(task, "baseline_ref", os.path.basename(src) + ".orig"))
    except Exception as exc:  # noqa: BLE001
        print(f"[mkut] warn: baseline_ref not written ({exc}); run scaffold inside the framework container")
    tp = int(a.tp)
    _w(os.path.join(task, "run", "requested_kernel.json"), {
        "level": "L4", "op_kind": "decoder_layer_monokernel", "entity_kind": "decoder_layer",
        "source_delivery_required": False, "required_gpu_count": tp, "target_callable": a.target})
    raw = ("cmd", "ctx_mix", "speed_env", "q_per_req", "verify_num_reqs", "verify_cases", "verify_ctx_mix",
           "verify_contexts", "no_preflight", "deploy_regime") + DRAFT_ARGS
    spec = dict({k: v for k, v in vars(a).items() if k not in raw}, serve_flags=serve, env=env, phases=phases,
                steps=int(a.steps), **{k: v for k, v in mts.items() if k != "phases"})
    if speed:
        spec["speed_baseline_env"] = speed          # OLD init --speed-env (USER_DECISIONS F7)
    if production is not None:                      # OLD regime_alias_fields (A3): written only when they differ
        spec["freeze_overrides"] = overrides
        if production["env"] != env:
            spec["speed_baseline_env"] = dict(production["env"])
        if production["serve_flags"] != list(serve):
            spec["speed_baseline_serve_flags"] = list(production["serve_flags"])
    if a.no_preflight:
        spec["capture_preflight"] = False           # OLD init --no-preflight (tools/preflight.py reads it)
    _w(os.path.join(task, "freeze_spec.json"), spec)
    C = _json(os.path.join(JUDGE, "CONSTANTS.json"))
    extra = {}
    if mt:      # OLD Freeze._base_meta: only an MT task carries meta.mt and its layer harness
        extra.update(mt=mt, layer_harness=_layer_harness(fw, a.model))
    if speed:   # OLD native_envs_block: recorded only, no leg runs the production env
        extra["native_envs"] = {"reference": dict(env), "speed_baseline": dict(speed), "why": NATIVE_ENVS_WHY}
    if production is not None:      # OLD _base_meta: native_envs (speed_baseline = the full production env) + overrides
        extra["native_envs"] = {"reference": dict(env), "speed_baseline": dict(spec.get("speed_baseline_env") or env),
                                "why": NATIVE_ENVS_WHY}
        if "speed_baseline_serve_flags" in spec:
            extra["native_envs"]["speed_baseline_serve_flags"] = list(spec["speed_baseline_serve_flags"])
        extra["freeze_overrides"] = overrides
    meta = dict({
        "schema": "mk.layer_task/1", "model_path": a.model, "tp": tp, "tp_groups": a.tp_groups,
        "widths": [int(x) for x in a.widths.split(",")], "context_buckets": [int(x) for x in a.contexts.split(",")],
        "layer_kind": a.kind, "layer_indices": [int(x) for x in (a.layer_indices or str(a.index)).split(",")],
        "representative_index": int(a.index), "target_callable": f"{a.target}.forward", "phases": phases,
        "candidate_bind": {"kind": "rebind", "target": a.target, "impl_module": "mk_adapter", "impl_attr": f"Mk{cls}",
                           "file": "kernel_src/mk_adapter.py"},
        "regime": {"framework": fw, "env": env, "serve_flags": serve}, "framework": {"name": fw},
        "random_draws": C["RANDOM_DRAWS_LITE"], "tol": C["FREEZE_TOL"], "leg_timeout_s": 1800,
        "capture_settle_s": 0.3, "ut_mode": "lite", "input_source": "prefix", "control_set": C["CONTROL_SET"],
        "required_gpus": tp, "family": {"id": a.family, "sha256": CV.sha256_file(fam_path)},
        "judge": {"ut_manifest_sha": CV.manifest_sha() if os.path.isfile(CV.MANIFEST) else None},
        "hooks": {}, "judge_options": {}, "agent": {}}, **extra)
    _w(os.path.join(task, "meta.json"), meta)
    _template_entries(task, tpl, meta, fam)
    print(f"SCAFFOLD: {task}")
    return 0


# new: MKDRAFT3 G3 -- the hook entries the template lacks but the task's family requires (U-L1 required_hooks)
CONTROL_BODY_STUB = (
    "\n\n# -- custom controls (scaffold: the family declares a custom control) "
    "--------------------------------------------------\n"
    "def control_body(kind, env):\n"
    "    \"\"\"The perturbation of the custom control ``kind``: a context manager over ``env[\"layer\"]`` "
    "(references/layer-ut.md\n"
    "    hook table; the drafter shim returns control_bodies_<fw>.DRAFT_CONTROL_BODIES[kind]).\"\"\"\n"
    "    _todo(\"control_body\")\n")


def _template_entries(task, tpl, meta, fam):
    """Append to a FRESH ``layer_hooks.py`` (still the template's bytes) the stub of every entry
    ``family.required_hooks`` demands that the template does not define (today: ``control_body`` when the family
    declares a custom control). Only a DRAFTER task (``mt_cases.is_draft_meta``) gets it (kfix m2): every target
    scaffold, a task whose layer_hooks.py was already written, and every task whose family needs no extra entry, is
    unchanged (byte-identical to the scaffold before MKDRAFT3 G3)."""
    if not (meta or {}).get("mt"):  # no MT case model: never a drafter (and mt_cases is not imported, as before)
        return
    import family
    import mt_cases as M
    if not M.is_draft_meta(meta):   # a target task (a vLLM target_verify one too): the template bytes, as before
        return
    req = getattr(family, "required_hooks", None)
    if req is None:                 # a family module without the U-L1 entry list: nothing to add
        return
    lh = os.path.join(task, "layer_hooks.py")
    with open(lh, "rb") as fh, open(os.path.join(tpl, "layer_hooks.py"), "rb") as gh:
        if fh.read() != gh.read():
            return
    if "control_body" in req(task, meta, fam):
        with open(lh, "a") as fh:
            fh.write(CONTROL_BODY_STUB)


def main(argv=None):
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    serve = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(prog="mkut.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scaffold")
    for k in ("task", "family", "target", "prefix", "model", "kind", "index", "tp", "tp_groups", "contexts", "widths"):
        p.add_argument("--" + k.replace("_", "-"), required=True)
    p.add_argument("--layer-indices")
    p.add_argument("--phases", default="decode")
    p.add_argument("--framework", default="vllm", choices=["vllm", "sglang"])
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--steps", type=int, default=8, help="decode tokens captured per case (freeze_spec.steps)")
    p.add_argument("--ctx-mix", action="append", default=[], help="C,C,..: a decode case with mixed contexts")
    p.add_argument("--q-per-req", type=int)
    for k in ("verify-num-reqs", "verify-cases", "verify-contexts"):
        p.add_argument("--" + k, default="")
    p.add_argument("--verify-ctx-mix", action="append", default=[])
    # MKDRAFT-3: a drafter task (--phases draft_extend,draft_decode; meta.mt mk.mt/2)
    for k in ("draft-num-reqs", "draft-cases", "draft-contexts", "draft-accept-patterns", "draft-seed"):
        p.add_argument("--" + k, default="")
    p.add_argument("--draft-ctx-mix", action="append", default=[])
    p.add_argument("--speed-env", action="append", default=[], help="K=V of the production regime (meta.native_envs)")
    p.add_argument("--deploy-regime", default="", help='production regime JSON {"serve_flags": [...], "env": {...}} '
                   "when it is not --env plus K=V (it drops variables / differs in serve flags): meta.native_envs + "
                   "meta.freeze_overrides (OLD init alias)")
    p.add_argument("--no-preflight", action="store_true")
    a, rest = ap.parse_known_args(argv)
    if rest:
        ap.error(f"unrecognized arguments: {rest}")
    return scaffold(a, serve)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] if sys.argv[1:2] == ["scaffold"] else ["scaffold"] + sys.argv[1:]))
