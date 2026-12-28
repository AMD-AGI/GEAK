"""Helpers the handback judge (``handback_check.py``) moved from OLD modules other than handback.py: the MT case
model (mt_cases), the production-regime readers (freeze_regime), the case-signature / KF readers (ut_manifest), the
kernel_src tree hash, framework stamp and guard-call scan (fuse_gate) and two stage_gate helpers. Bodies unchanged."""
from __future__ import annotations

import ast
import hashlib
import json
import os

# new: M2-H1 (stdlib json reader for the moved ut_manifest.excluded_step_types)
def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default

# from: kernel_workflow/layer/scripts/mt_cases.py:DECODE:35 @044c6464
DECODE, VERIFY = "decode", "target_verify"

# from: kernel_workflow/layer/scripts/mt_cases.py:PHASES:36 @044c6464
PHASES = (DECODE, VERIFY)

# new: MKDRAFT-4 (KUT judge mt_cases.py @f2ca1580: the phases of a DRAFTER task, mk.mt/2; never mixed with PHASES)
DRAFT_EXTEND, DRAFT_DECODE = "draft_extend", "draft_decode"
DRAFT_PHASES = (DRAFT_EXTEND, DRAFT_DECODE)
ALL_PHASES = PHASES + DRAFT_PHASES
SCHEMA_DRAFT = "mk.mt/2"

# from: kernel_workflow/layer/scripts/mt_cases.py:DECODE_ALIASES:39 @044c6464
DECODE_ALIASES = (None, "", DECODE)


# from: kernel_workflow/layer/scripts/mt_cases.py:CaseError:53 @044c6464
class CaseError(ValueError):
    """A case / meta that does not describe a supported (phase, R, Q, ctx_list)."""


# from: kernel_workflow/layer/scripts/mt_cases.py:phase_of:61 @044c6464
def phase_of(value):
    """The phase of a manifest ``regime`` / KF ``step_type`` / support ``phase``: absent, empty or ``decode`` ->
    ``decode``; anything else as given (a string). ``target_verify`` is the only other supported phase."""
    return DECODE if value in DECODE_ALIASES else str(value)



# from: kernel_workflow/layer/scripts/mt_cases.py:is_mt_case:93 @044c6464
def is_mt_case(case):
    """True for a manifest case only the MT generator / harness builds (a verify case, or per-request contexts)."""
    c = case or {}
    return phase_of(c.get("regime")) != DECODE or "ctx_list" in c or "q_per_req" in c or "num_reqs" in c


# from: kernel_workflow/layer/scripts/mt_cases.py:sig_for:130 @044c6464 cut: + MKDRAFT-4 draft sigs de_r{R}q{Q} / dd_r{R} (KUT mt_cases.sig_for @f2ca1580)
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


# from: kernel_workflow/layer/scripts/mt_cases.py:mt_of:231 @044c6464
def mt_of(meta):
    """``meta.mt`` (the MT declaration) or None (every task frozen before it)."""
    m = (meta or {}).get("mt")
    return m if isinstance(m, dict) and m else None


# from: kernel_workflow/layer/scripts/mt_cases.py:HARNESS_SGLANG:40 @044c6464
HARNESS_SGLANG = "cases_sglang_mt"

# from: kernel_workflow/layer/scripts/mt_cases.py:HARNESS_VLLM:41 @044c6464
HARNESS_VLLM = "cases_vllm_mt"


# from: kernel_workflow/layer/scripts/mt_cases.py:HARNESSES:42 @044c6464
HARNESSES = (HARNESS_SGLANG, HARNESS_VLLM)


# from: kernel_workflow/layer/scripts/mt_cases.py:is_mt:244 @044c6464
def is_mt(meta):
    m = meta or {}
    return mt_of(m) is not None or m.get("layer_harness") in HARNESSES

# from: kernel_workflow/layer/scripts/mt_cases.py:phases_of:237 @044c6464
def phases_of(meta):
    """The phases a task builds: ``meta.mt.phases``, else ``["decode"]``."""
    m = mt_of(meta)
    ph = [phase_of(p) for p in (m.get("phases") or [])] if m else []
    return ph or [DECODE]


# from: kernel_workflow/layer/scripts/mt_cases.py:deploy_grid:343 @044c6464 cut: + MKDRAFT-4 the draft grid of a drafter task (KUT mt_cases.deploy_grid @f2ca1580)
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


# from: kernel_workflow/layer/scripts/mt_cases.py:support_cases:385 @044c6464 cut: + MKDRAFT-4 sorted by ALL_PHASES (the draft phases after PHASES; KUT mt_cases.support_cases @f2ca1580)
def support_cases(meta):
    """The ``(phase, T, Q)`` triples a task supports (handback support.json ``cases`` / the guard's admit set),
    sorted and distinct."""
    return [{"phase": p, "width": t, "q_per_req": q}
            for p, t, q in sorted({(e["phase"], e["T"], e["Q"]) for e in deploy_grid(meta)},
                                  key=lambda x: (ALL_PHASES.index(x[0]), x[1], x[2]))]


# new: MKDRAFT-4 (KUT judge mt_cases.is_draft_meta @f2ca1580)
def is_draft_meta(meta):
    """True for a drafter task's meta (``meta.mt.schema`` mk.mt/2, or a draft phase declared)."""
    mt = mt_of(meta)
    return bool(mt) and (mt.get("schema") == SCHEMA_DRAFT or bool(set(phases_of(meta)) & set(DRAFT_PHASES)))


# from: kernel_workflow/layer/scripts/ut_manifest.py:sig_of:93 @044c6464
def sig_of(width, ctx, tag=None):
    return f"w{int(width)}_ctx{int(ctx)}" + (f"_{tag}" if tag else "")

# from: kernel_workflow/layer/scripts/ut_manifest.py:MT_CASE_KEYS:246 @044c6464
MT_CASE_KEYS = ("ctx_list", "num_reqs", "q_per_req")   # keys only an MT case carries (mt_cases.make_case)


# from: kernel_workflow/layer/scripts/ut_manifest.py:excluded_step_types:280 @044c6464
def excluded_step_types(task):
    """``freeze_spec.json`` kf.excluded_step_types of ``task`` (the KF step types from-kf did not freeze), [] if none."""
    spec = _json(os.path.join(os.path.abspath(task), "freeze_spec.json"), {})
    kf = spec.get("kf") if isinstance(spec, dict) else None
    got = kf.get("excluded_step_types") if isinstance(kf, dict) else None
    return [str(x) for x in got] if isinstance(got, list) else []


# from: kernel_workflow/layer/scripts/freeze_regime.py:regime_record:206 @044c6464
def regime_record(serve_flags, env):
    return {"serve_flags": list(serve_flags), "env": {str(k): str(v) for k, v in (env or {}).items()}}


# from: kernel_workflow/layer/scripts/freeze_regime.py:legacy_deploy_regime:362 @044c6464
def legacy_deploy_regime(*sources):
    """lm-frozen readers: ``[(where, {"serve_flags", "env"})]`` of the lm ``deploy_regime`` records among ``sources``
    (``(where, value)`` pairs; a value that is not a regime is skipped). Never a stored field of this tree."""
    out = []
    for where, d in sources:
        if isinstance(d, dict) and isinstance(d.get("serve_flags"), list):
            out.append((where, regime_record([str(x) for x in d["serve_flags"]], d.get("env") or {})))
    return out

# from: kernel_workflow/layer/scripts/freeze_regime.py:SPEED_ENV_KEY:376 @044c6464
SPEED_ENV_KEY = "speed_baseline_env"                 # == freeze_layer.SPEED_ENV_SPEC_KEY

# from: kernel_workflow/layer/scripts/freeze_regime.py:SPEED_FLAGS_KEY:377 @044c6464
SPEED_FLAGS_KEY = "speed_baseline_serve_flags"       # == freeze_layer.SPEED_FLAGS_SPEC_KEY

# from: kernel_workflow/layer/scripts/freeze_regime.py:OVERRIDES_KEY:378 @044c6464
OVERRIDES_KEY = "freeze_overrides"                   # == freeze_layer.FREEZE_OVERRIDES_KEY


# from: kernel_workflow/layer/scripts/freeze_regime.py:production_of:381 @044c6464
def production_of(run_flags, run_env, speed_env, speed_flags, has_overrides):
    """The production regime ``{"serve_flags", "env"}`` recorded next to a run regime, None when none is. With
    ``freeze_overrides`` the recorded env is the full production env (init's alias wrote it so); without, pr's overlay
    rule ``dict(run env, **speed_baseline)`` (a manual ``--speed-env`` stores the changed pairs only; freeze_doctor's
    U3 the full env with explicit values: the same result)."""
    if speed_env is None and speed_flags is None:
        return None
    run_env = {str(k): str(v) for k, v in (run_env or {}).items()}
    env = dict(run_env) if speed_env is None else (
        {str(k): str(v) for k, v in speed_env.items()} if has_overrides else dict(run_env, **speed_env))
    return regime_record(list(speed_flags) if speed_flags is not None else list(run_flags or []), env)


# from: kernel_workflow/layer/scripts/freeze_regime.py:production_of_meta:394 @044c6464
def production_of_meta(meta):
    """``production_of`` of a meta (``meta.native_envs`` + ``meta.freeze_overrides``, run regime ``meta.regime``)."""
    meta = meta or {}
    reg = meta.get("regime") if isinstance(meta.get("regime"), dict) else {}
    ne = meta.get("native_envs") if isinstance(meta.get("native_envs"), dict) else {}
    return production_of(reg.get("serve_flags"), reg.get("env"), ne.get("speed_baseline"),
                         ne.get(SPEED_FLAGS_KEY), bool(meta.get(OVERRIDES_KEY)))


# from: kernel_workflow/layer/scripts/freeze_regime.py:production_of_spec:403 @044c6464
def production_of_spec(spec):
    """``production_of`` of a freeze spec."""
    spec = spec or {}
    return production_of(spec.get("serve_flags"), spec.get("env"), spec.get(SPEED_ENV_KEY), spec.get(SPEED_FLAGS_KEY),
                         bool(spec.get(OVERRIDES_KEY)))


# from: kernel_workflow/layer/scripts/freeze_regime.py:_kf_regime:410 @044c6464
def _kf_regime(kf):
    reg = (kf or {}).get("regime") if isinstance(kf, dict) else None
    if not isinstance(reg, dict) or not reg.get("serve_flags"):
        return None
    import shlex
    sf = reg["serve_flags"]
    return regime_record(shlex.split(sf) if isinstance(sf, str) else [str(x) for x in sf], reg.get("env") or {})


# from: kernel_workflow/layer/scripts/freeze_regime.py:production_sources:419 @044c6464
def production_sources(meta, spec=None):
    """Every recorded production regime of a task, ``[(where, regime)]`` in reader order: pr ``meta.native_envs``
    (else the spec's ``speed_baseline_env``), the lm legacy ``meta.deploy_regime`` / ``freeze_spec.deploy_regime`` /
    ``freeze_spec.kf.deploy_regime``, then pr from-kf's ``freeze_spec.kf.regime`` (the pack's regime)."""
    spec = spec or {}
    out = []
    p = production_of_meta(meta)
    if p is not None:
        out.append(("meta.native_envs", p))
    elif production_of_spec(spec) is not None and not isinstance((meta or {}).get("native_envs"), dict):
        out.append(("freeze_spec.speed_baseline_env", production_of_spec(spec)))
    out += legacy_deploy_regime(("meta.deploy_regime", (meta or {}).get("deploy_regime")),
                                ("freeze_spec.deploy_regime", spec.get("deploy_regime")),
                                ("freeze_spec.kf.deploy_regime", (spec.get("kf") or {}).get("deploy_regime")
                                 if isinstance(spec.get("kf"), dict) else None))
    kfr = _kf_regime(spec.get("kf"))
    if kfr is not None:
        out.append(("freeze_spec.kf.regime", kfr))
    return out


# from: kernel_workflow/layer/scripts/freeze_regime.py:production_conflict:440 @044c6464
def production_conflict(sources):
    """A named refusal when the recorded production regimes disagree (never one picked silently), else None."""
    distinct = []
    for where, r in sources:
        if all(r != d for _, d in distinct):
            distinct.append((where, r))
    if len(distinct) < 2:
        return None
    return ("REGIME_SOURCES_DISAGREE: the recorded production regimes differ: "
            + "; ".join(f"{w} = {json.dumps(r, sort_keys=True)}" for w, r in distinct)
            + " (a task frozen by public GEAK with deploy_regime and re-recorded otherwise?): re-init the task, or "
              "fix the record that is wrong; nothing picks one")


# from: kernel_workflow/layer/scripts/stage_gate.py:_sha:96 @044c6464
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# from: kernel_workflow/layer/scripts/stage_gate.py:_dotted:153 @044c6464 rename: _dotted->_sg_dotted
def _sg_dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return [node.id] + parts[::-1]
    return None


# from: kernel_workflow/layer/scripts/fuse_gate.py:tree_sha:260 @044c6464 cut: SG._sha -> _sha (the same stage_gate body, moved above)
def tree_sha(root):
    """sha256 over (relative path, content) of a source tree, caches excluded."""
    entries = []
    for d, dirs, fs in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        entries += [os.path.join(d, f) for f in fs if not f.endswith(".pyc")]
    h = hashlib.sha256()
    for p in sorted(entries):
        h.update(os.path.relpath(p, root).encode() + b"\0")
        h.update(_sha(p).encode() if os.path.isfile(p) else b"-")
    return h.hexdigest()

# from: kernel_workflow/layer/scripts/fuse_gate.py:KV_LAYOUT_FILE:436 @044c6464
KV_LAYOUT_FILE = "mk_kv_layout.json"

# new: MKCA4-T16 (one rule, mirrored byte for byte in skills/layer-direct/tools/prepare_direct.py: tests/
# test_moe_topk_proof.py). MK_SORTED_MOE_TOPK in the freeze regime puts ``moe_topk_order`` into mk_guard.json (the
# kernel was checked against the patched, sorted native top-k); it is left out ONLY on the freeze's positive proof
# that the patch changed nothing in the target layer: facts/moe_topk.json (the capture's facts writer, from every
# rank's live reference: kut examples prefix_live.moe_topk_watch + cases_vllm.sorted_moe_topk's read counter).
SORTED_TOPK_ENV = "MK_SORTED_MOE_TOPK"
MOE_TOPK_FACT = "moe_topk.json"
MOE_TOPK_FACT_SCHEMA = "mk.moe_topk_fact/1"


# new: MKCA4-T16
def sorted_topk_env(meta):
    """The regime's MK_SORTED_MOE_TOPK value when the task was frozen with the sorted MoE top-k, else None."""
    reg = (meta or {}).get("regime") if isinstance(meta, dict) else None
    env = reg.get("env") if isinstance(reg, dict) else None
    v = str(env.get(SORTED_TOPK_ENV) or "") if isinstance(env, dict) else ""
    return None if v in ("", "0") else v


# new: MKCA4-T16
def moe_topk_proof(task_like, meta):
    """(proved, why): True only when ``facts/moe_topk.json`` of ``task_like`` proves, for EVERY rank of the task
    (``meta.tp``; keys "0".."tp-1" exactly), that the sorted-top-k patch was installed and counting, the target layer
    ran >= 1 complete native call, the patched flag was read 0 times inside those calls and the layer holds no
    module of vLLM's fused_moe package. Anything missing, unreadable or of another type: False (fail closed)."""
    v = sorted_topk_env(meta)
    if v is None:
        return False, "the regime does not sort the MoE top-k"
    p = os.path.join(task_like, "facts", MOE_TOPK_FACT)
    f = _json(p)
    if not isinstance(f, dict):
        return False, f"facts/{MOE_TOPK_FACT} missing or unreadable"
    want = f"{SORTED_TOPK_ENV}={v}"
    if f.get("standin") is not False and "standin" in f:      # MKCA4: a labelled stand-in is not the freeze's
        return False, f"facts/{MOE_TOPK_FACT} is a stand-in (standin {f.get('standin')!r}), not the freeze's fact"
    if f.get("schema") != MOE_TOPK_FACT_SCHEMA or f.get("env") != want:
        return False, (f"facts/{MOE_TOPK_FACT}: schema {f.get('schema')!r} / env {f.get('env')!r} are not "
                       f"{MOE_TOPK_FACT_SCHEMA!r} / {want!r}")
    tp = (meta or {}).get("tp", 1)
    tp = tp if isinstance(tp, int) and not isinstance(tp, bool) else None
    ranks = f.get("ranks")
    if tp is None or tp < 1 or not isinstance(ranks, dict) or sorted(ranks) != sorted(str(r) for r in range(tp)):
        return False, f"facts/{MOE_TOPK_FACT}: ranks {sorted(ranks) if isinstance(ranks, dict) else ranks!r} are not " \
                      f"the task's {tp!r} ranks"
    calls = 0
    for r in sorted(ranks):
        st = ranks[r]
        n = st.get("target_calls") if isinstance(st, dict) else None
        k = st.get("flag_reads") if isinstance(st, dict) else None
        if not (isinstance(st, dict) and st.get("env") == want and st.get("patched") is True
                and st.get("counting") is True and st.get("incomplete") is False
                and isinstance(n, int) and not isinstance(n, bool) and n >= 1
                and isinstance(k, int) and not isinstance(k, bool) and k == 0
                and st.get("moe_modules") == [] and isinstance(st.get("moe_modules"), list)):
            return False, f"facts/{MOE_TOPK_FACT}: rank {r} does not prove it ({st!r})"
        calls += n
    return True, (f"facts/{MOE_TOPK_FACT}: on all {tp} rank(s) the patched flag was read 0 times over {calls} "
                  "target-layer native call(s), no fused_moe module in the target layer")


# from: kernel_workflow/layer/scripts/fuse_gate.py:GUARD_FILE:496 @044c6464
GUARD_FILE = "mk_guard.json"

# from: kernel_workflow/layer/scripts/fuse_gate.py:STAMP_KEYS:498 @044c6464
STAMP_KEYS = ("name", "version", "commit", "src_commit", "image_digest")


# from: kernel_workflow/layer/scripts/fuse_gate.py:framework_stamp:508 @044c6464
def framework_stamp(meta):
    """The deliverable's framework stamp: Freeze's ``meta.framework`` (name, version, commit, src_commit,
    image_digest, + packages when Freeze recorded them)."""
    fw = (meta or {}).get("framework") or {}
    out = {k: fw[k] for k in STAMP_KEYS if fw.get(k) is not None}
    if isinstance(fw.get("packages"), dict):
        out["packages"] = fw["packages"]
    return out


# from: kernel_workflow/layer/scripts/fuse_gate.py:_guard_calls:1511 @044c6464 cut: SG._dotted -> _sg_dotted (stage_gate._dotted, moved above)
def _guard_calls(tree):
    """Line numbers of ``guard.admit(...)`` calls in an adapter (``from mk_runtime import guard [as G]``,
    ``import mk_runtime.guard as G``, ``from mk_runtime.guard import admit [as A]``), and whether it imports it."""
    mods, funcs = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "mk_runtime":
            mods |= {a.asname or a.name for a in n.names if a.name == "guard"}
        elif isinstance(n, ast.ImportFrom) and n.module == "mk_runtime.guard":
            funcs |= {a.asname or a.name for a in n.names if a.name == "admit"}
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name == "mk_runtime.guard":
                    mods.add(a.asname or "mk_runtime.guard")
    lines = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            d = _sg_dotted(n.func)
            if d and ((len(d) >= 2 and d[-1] == "admit" and ".".join(d[:-1]) in mods) or (len(d) == 1 and d[0] in funcs)):
                lines.append(n.lineno)
    return sorted(lines), bool(mods or funcs)


# from: kernel_workflow/layer/scripts/fuse_gate.py:backend_warnings:1560 @044c6464
def backend_warnings(declared, unidentified, n_weights=1):
    """fuse_gate check / handback warnings of a kernel_src's mk_guard.json backends (``declared``: its module count,
    None / 0 = none; ``n_weights``: its declared weights -- a spec without weights has no weight module to record a
    backend of, the "declares no weights" warning covers it)."""
    w = []
    if not declared and n_weights:
        w.append(f"guard: kernel_src/{GUARD_FILE} declares no backends: an AITER (VLLM_ROCM_USE_AITER_MOE=1) or other "
                 f"MoE / linear backend with the same weight shapes is NOT refused (aiter shuffles the fp8 experts in "
                 f"place); record them: a capture with layer_weights backends (freeze_layer init --guard-record), "
                 f"guard_retrofit / guard-variants --backends")
    if unidentified:
        w.append(f"guard: backends of {unidentified[:4]} hold only the quant method class: no probe names the "
                 f"backend on this framework build, so AITER and Triton are not told apart")
    return w



# ---------------------------------------------------------------------------------------------------------------
# MKMTP M2-H3: the target_verify hand-back variants (handback_check.build_variant(verify=)): the case maker and the
# facts/verify.json body / vLLM tv1 rules they need, judge-owned (OLD facts.py; KUT ut_gates.verify_fact_problems
# carries the common rules, cut: vllm_tv_problems -- carried here for the variants)
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/facts.py:SCHEMA @044c6464
FACTS_SCHEMA = "mk.facts/1"
# from: kernel_workflow/layer/scripts/facts.py:GAMMA_ALGORITHMS:839 @044c6464
GAMMA_ALGORITHMS = ("DSPARK", "DFLASH")     # num_draft_tokens == gamma (block size) + 1
# from: kernel_workflow/layer/scripts/facts.py:VLLM_TV_META_KEY:848..856 @044c6464
VLLM_TV_META_KEY = "vllm_tv"
VLLM_TV_GENERATION = "tv1"
VLLM_SPEC_SOURCE_ENGINE = "engine_args"      # a capture's SpeculativeConfig: the deployed engine-args one
VLLM_SPEC_SOURCE_VEHICLE = "vehicle"         # the vehicle's own: a handback other-Q variant only (2.12)
VLLM_MTP_METHODS = {"nextn": "mtp", "mtp": "mtp", "frozen_kv_mtp": "mtp", "eagle": "eagle", "eagle3": "eagle3",
                    "dspark": "dspark", "dflash": "dflash", "standalone": "draft_model", "ngram": "ngram"}
VLLM_MTP_SUFFIX = "_mtp"


# from: kernel_workflow/layer/scripts/mt_cases.py:make_case:163 @044c6464 cut: docstring shortened
def make_case(phase, R, Q, ctx_list, *, steps, seeds, roles=("timing", "correctness"), tag=None):
    """The manifest case of ``(phase, R, Q, ctx_list)``: a uniform decode case in the old form, anything else in the
    MT form (no scalar ctx)."""
    phase = phase_of(phase)
    cl = [int(x) for x in ctx_list]
    R, Q = int(R), int(Q)
    sig = sig_for(phase, R, Q, cl, tag)
    if phase == DECODE and len(set(cl)) == 1:
        return {"sig": sig, "regime": DECODE, "width": R, "ctx": cl[0], "steps": int(steps),
                "seeds": [int(s) for s in seeds], "roles": list(roles)}
    return {"sig": sig, "regime": phase, "width": R * Q, "num_reqs": R, "q_per_req": Q, "ctx_list": cl,
            "steps": int(steps), "seeds": [int(s) for s in seeds], "roles": list(roles)}


# from: kernel_workflow/layer/scripts/facts.py:_fw_name:863 @044c6464 rename: _fw_name->fw_name
def fw_name(meta):
    m = meta or {}
    return ((m.get("framework") or {}).get("name")) or ((m.get("regime") or {}).get("framework")) or "vllm"


# from: kernel_workflow/layer/scripts/facts.py:vllm_tv_declared:878 @044c6464 cut: _mt() / _fw_name -> this module's mt_of / fw_name
def vllm_tv_declared(meta):
    """``meta.vllm_tv.generation`` is this tree's vLLM target_verify generation (cases_vllm_tv.declared)."""
    b = (meta or {}).get(VLLM_TV_META_KEY)
    return isinstance(b, dict) and b.get("generation") == VLLM_TV_GENERATION


# from: kernel_workflow/layer/scripts/facts.py:vllm_tv_decode_variant:884 @044c6464 cut: _mt() / _fw_name -> this module's mt_of / fw_name
def vllm_tv_decode_variant(meta):
    """A declared vLLM tv task's DECODE handback variant (``meta.vllm_tv.variant.phases == ["decode"]``, 2.12): it
    keeps the frozen task's facts/verify.json as evidence (no meta.mt.verify, not checked against it)."""
    if not vllm_tv_declared(meta):
        return False
    var = meta[VLLM_TV_META_KEY].get("variant")
    return isinstance(var, dict) and var.get("phases") == [DECODE]


# from: kernel_workflow/layer/scripts/facts.py:vllm_fold:893 @044c6464 cut: _mt() / _fw_name -> this module's mt_of / fw_name
def vllm_fold(method):
    """vLLM's speculative method for a declared / live method name (stdlib twin of fw_vllm_verify.vllm_method's
    folding, without its vLLM membership check): lower-cased, ``VLLM_MTP_METHODS`` aliases, every ``*_mtp`` model
    type -> ``mtp``. '' for an empty name."""
    m = str(method or "").strip().lower()
    m = VLLM_MTP_METHODS.get(m, m)
    return "mtp" if m.endswith(VLLM_MTP_SUFFIX) else m


# from: kernel_workflow/layer/scripts/facts.py:vllm_source_problems:902 @044c6464 cut: _mt() / _fw_name -> this module's mt_of / fw_name
def vllm_source_problems(body, meta, pre="facts/verify.json"):
    """The speculative-config source of a vLLM tv task's facts (2.5 / 2.6 / 2.12): ``speculative_config_source ==
    "engine_args"`` and ``regime.engine.speculative_config`` present -- unless the body is a handback OTHER-Q variant
    (``source.handback_variant`` with a frozen Q != the task's Q), where ``"vehicle"`` (the dropped engine config)
    is accepted too. ``meta``'s Q: meta.mt.verify.q_per_req, else (decode variant) ``vllm_tv.variant.frozen_q``."""
    v = ((mt_of(meta) or {}).get("verify") or {}) if (meta or {}).get("mt") is not None else {}
    q = v.get("q_per_req")
    if q is None and vllm_tv_decode_variant(meta):
        q = meta[VLLM_TV_META_KEY]["variant"].get("frozen_q")
    hv = ((body or {}).get("source") or {}).get("handback_variant")
    other_q = isinstance(hv, dict) and hv.get("frozen_q_per_req") is not None and q is not None \
        and hv.get("frozen_q_per_req") != q
    src = (body or {}).get("speculative_config_source")
    eng = (((meta or {}).get("regime") or {}).get("engine")) or {}
    out = []
    if other_q:
        if src not in (VLLM_SPEC_SOURCE_ENGINE, VLLM_SPEC_SOURCE_VEHICLE):
            out.append(f"{pre}: speculative_config_source {src!r} (a handback variant at q_per_req {q}, frozen "
                       f"{hv.get('frozen_q_per_req')}: {VLLM_SPEC_SOURCE_ENGINE!r} or {VLLM_SPEC_SOURCE_VEHICLE!r})")
        return out
    if src != VLLM_SPEC_SOURCE_ENGINE:
        out.append(f"{pre}: speculative_config_source {src!r} != {VLLM_SPEC_SOURCE_ENGINE!r} (a vLLM tv capture "
                   "reuses the deployed --speculative-config; 'vehicle' only on a handback variant at another Q)")
    if not (isinstance(eng, dict) and eng.get("speculative_config")):
        out.append(f"{pre}: meta.regime.engine has no speculative_config (the deployed --speculative-config a "
                   "vLLM tv capture reuses)")
    return out


# from: kernel_workflow/layer/scripts/facts.py:vllm_tv_problems:931 @044c6464 cut: _mt() / _fw_name -> this module's mt_of / fw_name
def vllm_tv_problems(body, meta, pre="facts/verify.json"):
    """The vLLM rules (DESIGN 2.6) of a task declaring ``meta.vllm_tv`` with ``meta.mt.verify`` (a decode handback
    variant has none and is not checked here). Q = meta.mt.verify.q_per_req (rewritten by a variant), never the
    body's: the LIVE ``spec_method`` folds to the declared ``meta.mt.verify.algorithm``; ``max_decode_query_len ==
    Q``; the speculative-config source (``vllm_source_problems``); ``layer_builders`` non-empty and each layer
    builder entry: ``decode_threshold`` in (None, Q), ``num_speculative_tokens`` in (None, Q - 1),
    ``mtp_decode_qlen`` in (None, Q), ``reorder_batch_threshold`` None or >= Q. ``prefix_builders`` not checked."""
    if not isinstance(body, dict):
        return []
    v = (mt_of(meta) or {}).get("verify") or {}
    q = v.get("q_per_req")
    out = []
    want = vllm_fold(v.get("algorithm"))
    got = vllm_fold(body.get("spec_method"))
    if not got:
        out.append(f"{pre}: no spec_method (the live vLLM speculative method of the capture)")
    elif got != want:
        out.append(f"{pre}: spec_method {body.get('spec_method')!r} (vLLM {got!r}) != meta.mt.verify.algorithm "
                   f"{v.get('algorithm')!r} (vLLM {want!r})")
    if body.get("max_decode_query_len") != q:
        out.append(f"{pre}: max_decode_query_len {body.get('max_decode_query_len')!r} != meta.mt.verify.q_per_req {q} "
                   "(vLLM's spec-as-decode bound must take the Q-token verify rows as decodes)")
    out += vllm_source_problems(body, meta, pre)
    lb = body.get("layer_builders")
    if not isinstance(lb, dict) or not lb or not all(isinstance(x, list) and x for x in lb.values()):
        out.append(f"{pre}: layer_builders {lb!r} is not a non-empty {{cache key: [builder entry]}} (the layer's "
                   "metadata builders, recorded by the vllm_tv capture)")
        return out
    if q is None:
        return out
    q = int(q)
    for key, ents in sorted(lb.items()):
        for i, e in enumerate(ents):
            if not isinstance(e, dict):
                out.append(f"{pre}: layer_builders[{key!r}][{i}] is not an entry dict")
                continue
            w = f"{pre}: layer_builders[{key!r}][{i}] ({e.get('cls')})"
            if e.get("decode_threshold") not in (None, q):
                out.append(f"{w}: decode_threshold {e['decode_threshold']} not in (None, Q {q})")
            if e.get("num_speculative_tokens") not in (None, q - 1):
                out.append(f"{w}: num_speculative_tokens {e['num_speculative_tokens']} not in (None, Q - 1 = {q - 1})")
            if e.get("mtp_decode_qlen") not in (None, q):
                out.append(f"{w}: mtp_decode_qlen {e['mtp_decode_qlen']} not in (None, Q {q})")
            t = e.get("reorder_batch_threshold")
            if t is not None and (not isinstance(t, int) or isinstance(t, bool) or t < q):
                out.append(f"{w}: reorder_batch_threshold {t!r} < Q {q} (it splits the Q-token verify rows into "
                           "prefills)")
    return out


# from: kernel_workflow/layer/scripts/facts.py:verify_body:981 @044c6464 cut: _mt() / _fw_name -> this module's mt_of / fw_name
def verify_body(worker, meta):
    """facts/verify.json of a verify task: the worker's record of the verify batch it built (``fw_sglang_verify
    .verify_facts(runner, q)``: spec_algorithm, spec_input_class, q_per_req, topk, spec_steps, gamma,
    ragged_verify_mode, seq_lens_semantics, seq_lens_cpu_includes_q, backend_self_adds_q, attn_backend, model_type)
    completed with what the task declares: ``num_reqs`` / ``widths`` of the verify grid (``mt_cases.deploy_grid``),
    ``source.serve_flags`` (the deployed flags, when the worker gave none) and ``source.meta_mt_verify`` (exactly
    ``meta.mt.verify``)."""
    v = (mt_of(meta) or {}).get("verify") or {}
    out = {"schema": FACTS_SCHEMA, "phase": VERIFY, "framework": fw_name(meta)}
    out.update({k: x for k, x in dict(worker or {}).items() if k not in ("num_reqs", "widths", "source")})
    grid = [e for e in deploy_grid(meta) if e["phase"] == VERIFY]
    out["num_reqs"] = sorted({int(e["R"]) for e in grid})
    out["widths"] = sorted({int(e["T"]) for e in grid})
    src = dict((worker or {}).get("source") or {})
    if "serve_flags" not in src:
        src["serve_flags"] = list(((meta or {}).get("regime") or {}).get("serve_flags") or [])
    src["meta_mt_verify"] = v
    out["source"] = src
    return out
