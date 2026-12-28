"""Handback judge (judge_specs §9): the CPU checks of OLD ``handback.py check`` (files + handback.json sha manifest,
adapter / K2 locator / flat import, support.json == support_of(freeze params + contract refusals), guard, adapter
cases, LHBNC, phase declaration) and the GPU legs of ``check --gpu`` (fallback outside support.json at FALLBACK_TOL,
boundary widths through the optimize gate quick with one launch per layer). New: ``ut_result.json`` is bound to the
ACCEPTING VERDICT (``verdict/direct.json`` or ``verdict/optimize.json``, by sha) instead of re-reading a named gate
file (OLD :1904-1934); ``verify_final`` is the cold-verify entry. Never writes the frozen task (variants are copies)."""
from __future__ import annotations

import ast
import glob
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import handback_lib as FG  # noqa: E402  (the moved fuse_gate / mt_cases / ut_manifest / freeze_regime helpers)

UM = FG
# new: MKSLIM-J3 (were OLD handback.py:_json:160 / _sha:176 copies, AST-identical to handback_lib's): one pinned body each
_json, _sha = FG._json, FG._sha
C = json.load(open(os.path.join(HERE, "CONSTANTS.json")))
LA = os.path.dirname(HERE)
TEMPLATE_DIR = os.path.join(LA, "knowledge", "handback_template")

# from: kernel_workflow/layer/scripts/handback.py:HANDBACK_SCHEMA:132 @044c6464
HANDBACK_SCHEMA = "mk.handback/1"

# from: kernel_workflow/layer/scripts/handback.py:UT_RESULT_SCHEMA:133 @044c6464
UT_RESULT_SCHEMA = "mk.handback_ut_result/1"

# from: kernel_workflow/layer/scripts/handback.py:FILES:134 @044c6464
FILES = ("support.json", "init.py", "ut_result.json", "notes.md")

# from: kernel_workflow/layer/scripts/handback.py:MANIFEST:135 @044c6464
MANIFEST = "handback.json"

# from: kernel_workflow/layer/scripts/handback.py:SUPPORT_TYPES:138 @044c6464
SUPPORT_TYPES = {"phases": list, "widths": list, "max_context": int, "tp": list, "ep": list,
                 "required_gpu_count": int, "dtypes": dict, "layers": (list, str), "refusals": list}

# from: kernel_workflow/layer/scripts/handback.py:SUPPORT_EXT_TYPES:143 @044c6464
SUPPORT_EXT_TYPES = {"framework": dict, "kv_layout": dict}

# from: kernel_workflow/layer/scripts/handback.py:SUPPORT_OPT_TYPES:146 @044c6464
SUPPORT_OPT_TYPES = {"cases": list}

# from: kernel_workflow/layer/scripts/handback.py:LHBNC_BACKENDS:151 @044c6464
LHBNC_BACKENDS = {"vllm": {"ROCM_ATTN"}}

# from: kernel_workflow/layer/scripts/handback.py:LHBNC_NAMES:152 @044c6464
LHBNC_NAMES = ("LHBNC", "KV_OUTERMOST")

# from: kernel_workflow/layer/scripts/handback.py:BLOCK_OUTERMOST_NAMES:153 @044c6464
BLOCK_OUTERMOST_NAMES = ("LBHNC", "BLOCK_OUTERMOST", "NHD", "HND")

# from: kernel_workflow/layer/scripts/handback.py:FALLBACK_TOL:154 @044c6464 (value in CONSTANTS.json)
FALLBACK_TOL = float(C["FALLBACK_TOL"])

# from: kernel_workflow/layer/scripts/handback.py:REFUSAL_FALLBACK:155 @044c6464
REFUSAL_FALLBACK = "native"

# from: kernel_workflow/layer/scripts/handback.py:DECODE:156 @044c6464
DECODE, VERIFY = "decode", "target_verify"     # mt_cases.PHASES (the step phases a layer task can freeze)

# from: kernel_workflow/layer/scripts/handback.py:PHASES:157 @044c6464
PHASES = (DECODE, VERIFY)

# new: MKDRAFT-4 (the phases of a DRAFTER task: handback_lib.DRAFT_PHASES; never with PHASES in one task)
DRAFT_EXTEND, DRAFT_DECODE = FG.DRAFT_EXTEND, FG.DRAFT_DECODE
DRAFT_PHASES = FG.DRAFT_PHASES


# from: kernel_workflow/layer/scripts/handback.py:_write_json:168 @044c6464
def _write_json(path, obj, indent=1):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=indent, default=str)
        fh.write("\n")
    os.replace(path + ".tmp", path)


# from: kernel_workflow/layer/scripts/handback.py:_files:188 @044c6464
def _files(root):
    """Relative paths of every file under ``root`` (caches excluded), sorted."""
    out = []
    for d, dirs, fs in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        out += [os.path.relpath(os.path.join(d, f), root) for f in fs if not f.endswith(".pyc")]
    return sorted(out)


# from: kernel_workflow/layer/scripts/handback.py:_layer:197 @044c6464
def _layer(task):
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    bind = meta.get("candidate_bind") or {}
    if not meta.get("layer_kind") or not bind.get("file") or not bind.get("impl_attr") or not bind.get("target"):
        raise SystemExit(f"{task}/meta.json: no layer_kind / candidate_bind (file, impl_attr, target): not a layer task")
    return meta, meta["layer_kind"], bind

# from: kernel_workflow/layer/scripts/handback.py:DEPLOY_CHECK_NOT_RUN:205 @044c6464
DEPLOY_CHECK_NOT_RUN = ("the kernel was gated under the freeze regime only: no layer-harness leg ran it under the "
                        "deployment regime (its native is nondeterministic there and its reference would be rebuilt "
                        "for that regime); the land / serving A/B on deploy_regime is the first check there "
                        "(docs/handback.md 2.1)")


# from: kernel_workflow/layer/scripts/handback.py:deploy_check:211 @044c6464
def deploy_check(freeze, deploy):
    """A3: what checked the kernel under the deployment regime. ``same_regime`` when the two regimes are equal (the
    gates ran it); else ``not_run`` + ``required`` + ``reason``: the consumer must not read the handback as validated
    under ``deploy_regime``."""
    if deploy == freeze:
        return {"status": "same_regime"}
    return {"status": "not_run", "required": True, "by": "land / serving A/B", "reason": DEPLOY_CHECK_NOT_RUN}

# new: M2-H1 (OLD loaded scripts/freeze_regime.py by path; its readers are moved into handback_lib)
def _fr():
    return FG


# from: kernel_workflow/layer/scripts/handback.py:regime_problems:231 @044c6464
def regime_problems(task, meta):
    """dev_sync F-REGIME: a named refusal when the task's recorded production regimes disagree (pr
    ``meta.native_envs`` vs an lm ``deploy_regime`` vs from-kf ``kf.regime``); [] otherwise."""
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    why = _fr().production_conflict(_fr().production_sources(meta, spec))
    return [why] if why else []


# from: kernel_workflow/layer/scripts/handback.py:_without_harness_pin:239 @044c6464
def _without_harness_pin(freeze, deploy, meta):
    """``freeze`` for the deployment-regime comparison: the SGLang DSv4 env pin (``meta.sgl_dsv4.env_pin``, written
    into ``meta.regime.env`` by the capture -- ``sgl_dsv4.apply_env_pin``, which refuses a deploy env that sets a
    pinned name to another value) is a harness pin, not a regime override: a pinned name the deployment regime does not
    set, at its pinned value, is left out (as ``verify_freeze.regime_record_problems`` compares against the spec env).
    Every other difference stays."""
    blk = (meta or {}).get("sgl_dsv4")
    pin = blk.get("env_pin") if isinstance(blk, dict) else None
    penv = pin.get("env") if isinstance(pin, dict) else None
    if not isinstance(penv, dict) or not penv:
        return freeze
    denv = (deploy or {}).get("env") or {}
    env = {k: v for k, v in freeze["env"].items()
           if not (k in penv and k not in denv and str(penv[k]) == str(v))}
    return dict(freeze, env=env)


# from: kernel_workflow/layer/scripts/handback.py:regime_view_problems:256 @044c6464
def regime_view_problems(man, task, meta):
    """``handback check``: the regime fields ``pack`` wrote into handback.json (``regimes_of``, not in its own sha
    table) recomputed from the task; a missing or different field is a problem (a hand edit, or a pack before the
    task's regime was re-recorded). A handback packed before A3 (none of the fields: pr's handbacks) claims nothing
    about a deployment regime and is not refused for it; once one field is there, all are compared."""
    keys = ("freeze_regime", "deploy_regime", "deploy_regime_source", "deploy_regime_check", "regime_provenance")
    if not any(k in (man or {}) for k in keys):
        return []
    want = regimes_of(task, meta)
    out = []
    for k in keys:
        if (man or {}).get(k) != want.get(k):
            out.append(f"{MANIFEST} {k} {json.dumps((man or {}).get(k), sort_keys=True)[:300]} != "
                       f"{json.dumps(want.get(k), sort_keys=True)[:300]} (recomputed from the task: regimes_of)")
    return out


# from: kernel_workflow/layer/scripts/handback.py:regimes_of:273 @044c6464
def regimes_of(task, meta):
    """A3 output view (handback.json field names of public GEAK, computed from this tree's fields):
    ``{"freeze_regime", "deploy_regime", "deploy_regime_source", "deploy_regime_check", "regime_provenance"?}``. The
    freeze regime is the one every gate leg ran (``meta.regime`` serve_flags / env); the deployment regime is the
    production regime the land / serving A/B must run the installed kernel under: ``meta.native_envs`` (F7
    ``--speed-env``, U3 ``doctor_reinit``, the init / from-kf aliases), else an lm-frozen ``deploy_regime`` (meta /
    spec / kf), else a from-kf task's ``kf.regime``, else the freeze regime itself (first match; ``regime_problems``
    refuses disagreeing sources in ``pack``); ``deploy_regime_check`` (``deploy_check``) says the kernel was not run
    under a different deployment regime. ``regime_provenance``: the ``freeze_overrides`` / ``doctor_reinit`` records
    (only when present)."""
    reg = meta.get("regime") or {}
    freeze = {"serve_flags": list(reg.get("serve_flags") or []), "env": dict(reg.get("env") or {})}
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    srcs = _fr().production_sources(meta, spec)
    deploy, src = (srcs[0][1], srcs[0][0]) if srcs else (freeze, "meta.regime (no production regime recorded)")
    out = {"freeze_regime": freeze, "deploy_regime": deploy, "deploy_regime_source": src,
           "deploy_regime_check": deploy_check(_without_harness_pin(freeze, deploy, meta), deploy)}
    prov = {k: meta[k] for k in ("freeze_overrides", "doctor_reinit") if meta.get(k)}
    if prov:
        out["regime_provenance"] = prov
    return out


# from: kernel_workflow/layer/scripts/handback.py:_uniq:296 @044c6464
def _uniq(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


# from: kernel_workflow/layer/scripts/handback.py:_ints:317 @044c6464
def _ints(xs):
    return [int(x) for x in xs or []]


# from: kernel_workflow/layer/scripts/handback.py:_phases:321 @044c6464 cut: ut_manifest.json -> cases.json (the task's case manifest, Module A D-4)
def _phases(task):
    man = _json(os.path.join(task, "cases.json"), {}) or {}
    regs = _uniq(str(c.get("regime")) for c in man.get("layer_cases") or [] if c.get("regime"))
    return regs or ["decode"]


# from: kernel_workflow/layer/scripts/handback.py:_dtype_of:327 @044c6464
def _dtype_of(desc):
    if isinstance(desc, dict):
        if isinstance(desc.get("dtype"), str):
            return desc["dtype"].replace("torch.", "")
        for v in desc.values():
            got = _dtype_of(v)
            if got:
                return got
    if isinstance(desc, list):
        for v in desc:
            got = _dtype_of(v)
            if got:
                return got
    return None


# from: kernel_workflow/layer/scripts/handback.py:_kv_caches:343 @044c6464
def _kv_caches(task):
    kv = _json(os.path.join(task, "facts", "kv.json"), {}) or {}
    return [c for c in kv.get("caches") or [] if isinstance(c, dict) and c.get("status") != "no_cache"]


# from: kernel_workflow/layer/scripts/handback.py:dtypes_of:348 @044c6464
def dtypes_of(task, meta):
    """support.json ``dtypes``: the layer output's dtype, the loaded weight formats, each KV cache's format."""
    out = {}
    act = _dtype_of(((_json(os.path.join(task, "facts", "layer.json"), {}) or {}).get("out")))
    if act:
        out["activations"] = act
    lf = meta.get("loaded_formats") or {}
    for k in sorted(lf):
        v = lf[k]
        if isinstance(v, dict):
            ds = sorted({str(e[1]).replace("torch.", "") for e in v.values()
                         if isinstance(e, (list, tuple)) and len(e) > 1})
            ds += sorted({str(e).replace("torch.", "") for e in v.values() if isinstance(e, str)})
            out[f"weights_{k}"] = ", ".join(_uniq(ds)) if ds else "none"
        elif v is not None:   # a KF-style meta: the format as text
            out[str(k)] = v if isinstance(v, str) else json.dumps(v, sort_keys=True)
    kvs = []
    for c in _kv_caches(task):
        fmt = c.get("kv_cache_dtype") or c.get("page_dtype") or (meta.get("regime") or {}).get("kv_cache_dtype")
        kvs.append(f"{c.get('key') or 'kv'}: {fmt}, page {c.get('block_size')}")
    if kvs:
        out["kv_cache"] = "; ".join(kvs)
    elif (meta.get("regime") or {}).get("kv_cache_dtype") and "kv_cache" not in out:
        out["kv_cache"] = str(meta["regime"]["kv_cache_dtype"])
    return out


# from: kernel_workflow/layer/scripts/handback.py:freeze_refusals:375 @044c6464 cut: + MKDRAFT-4 a drafter task's default-deny records (draft_refusals; ``draft`` = meta.mt.draft)
def freeze_refusals(phases, widths, max_context, tp, fw=None, excluded_step_types=(), cases=None, draft=None):
    """The out-of-range cases every handback refuses, from the freeze params (the adapter's eligibility); with a
    framework ``version`` in ``fw`` (meta.framework), every other build of it (mk_runtime.guard). ``fw`` a list (W1:
    a desc kernel's ``support.json`` framework, the shim ranges): every build outside each entry's ``versions``.
    ``excluded_step_types`` (K3: freeze_spec kf.excluded_step_types): one refusal per KF step type by its KF name.
    ``cases`` (support.json ``cases``, a task with target_verify cases; None = a decode-only task: exactly the
    records above): prefill / extend stays refused (only decode / target_verify steps are ever frozen), decode too
    when the task has no decode case, and per verify Q the Q / T = R x Q range, tree verify (topk > 1), ragged
    verify (per-request Q) and the draft steps (MTP / DSpark draft layers). ``cases`` with draft phases (a DRAFTER
    task, MKDRAFT-4): the framework records above, then ``draft_refusals`` (DRAFTER_DESIGN 7) instead of every
    target-step record, then the TP / context / EP records."""
    vc = [c for c in cases or [] if isinstance(c, dict) and c.get("phase") == VERIFY]
    dc = [c for c in cases or [] if isinstance(c, dict) and c.get("phase") in DRAFT_PHASES]
    rs = []
    if isinstance(fw, list):
        for e in fw:
            if isinstance(e, dict) and e.get("name") and e.get("versions"):
                rs.append({"what": f"{e['name']} other than {', '.join(e['versions'])}",
                           "reason": f"the desc shim {e.get('shim')} covers these builds only (read and gated on "
                                     f"them); mk_runtime.guard falls back to native on any other", "source": "freeze"})
    elif (fw or {}).get("name") and (fw or {}).get("version"):
        rs.append({"what": f"{fw['name']} other than {fw['version']}",
                   "reason": "the kernel and adapter were built and checked on this framework build only; "
                             "mk_runtime.guard falls back to native on any other", "source": "freeze"})
    if dc:
        rs += draft_refusals(phases, widths, dc, draft, excluded_step_types)
        rs += [{"what": f"tp != {tp}", "reason": "the kernel is built and checked for one TP group size",
                "source": "freeze"},
               {"what": f"context > {max_context}", "reason": "no context bucket above it was frozen and checked",
                "source": "freeze"},
               {"what": "expert parallel (ep > 1)", "reason": "the layer task runs tensor parallel only",
                "source": "freeze"}]
        return [dict(r, fallback=REFUSAL_FALLBACK) for r in rs]
    if phases == ["decode"]:
        rs.append({"what": "prefill / extend", "reason": "only decode steps were frozen and checked", "source": "freeze"})
    elif phases and set(phases) <= set(PHASES):    # a decode + target_verify task: prefill / extend stay refused
        rs.append({"what": "prefill / extend", "reason": f"only {' / '.join(p for p in PHASES if p in phases)} "
                                                         "steps were frozen and checked", "source": "freeze"})
    if vc and DECODE not in phases:
        rs.append({"what": "decode", "reason": "only target_verify steps were frozen and checked", "source": "freeze"})
    xr = "(decode only)" if not vc else f"({' / '.join(p for p in PHASES if p in phases)} cases only)"
    rs += [{"what": str(st), "reason": f"KF step_type not frozen or checked {xr}; freeze_spec kf.excluded_cases",
            "source": "kf"} for st in excluded_step_types]
    wr = "only these decode widths were frozen, contracted and checked" if not vc or DECODE in phases else \
        "only these target_verify widths (T = R x Q token rows) were frozen, contracted and checked"
    rs.append({"what": f"width not in {widths}", "reason": wr, "source": "freeze"})
    if vc:
        qs = sorted({int(c["q_per_req"]) for c in vc})
        rs.append({"what": f"target_verify q_per_req not in {qs}",
                   "reason": "only these speculative tokens per request (static Q) were frozen and checked",
                   "source": "freeze"})
        for q in qs:
            ts = sorted({int(c["width"]) for c in vc if int(c["q_per_req"]) == q})
            rs.append({"what": f"target_verify width not in {ts} at q_per_req {q}",
                       "reason": f"only these verify widths T = R x {q} were frozen, contracted and checked",
                       "source": "freeze"})
        rs += [{"what": "tree verify (speculative topk > 1)",
                "reason": "only chain verify (topk 1) was frozen and checked", "source": "freeze"},
               {"what": "ragged verify (per-request Q, SGLANG_RAGGED_VERIFY_MODE other than static)",
                "reason": "only a static Q per request was frozen and checked", "source": "freeze"},
               {"what": "draft / draft_extend steps (MTP / DSpark draft layers)",
                "reason": "only the target model's verify steps were frozen and checked", "source": "freeze"}]
    rs += [{"what": f"tp != {tp}", "reason": "the kernel is built and checked for one TP group size", "source": "freeze"},
           {"what": f"context > {max_context}", "reason": "no context bucket above it was frozen and checked",
            "source": "freeze"},
           {"what": "expert parallel (ep > 1)", "reason": "the layer task runs tensor parallel only", "source": "freeze"}]
    return [dict(r, fallback=REFUSAL_FALLBACK) for r in rs]


# new: MKDRAFT-4 (DRAFTER_DESIGN 7: a drafter task's default-deny refusals, each fallback native)
def draft_refusals(phases, widths, dc, draft=None, excluded_step_types=()):
    """The refusal records of a DRAFTER task (``dc``: its support.json draft cases; ``draft``: ``meta.mt.draft``):
    what stays native around the frozen draft_extend / draft_decode steps -- the target model's steps, other draft
    step kinds, the v1 boundary (LM head, final norm, logits, sampling, embedding), other draft shapes (tree, other
    Q / chain / seed width, no seed reuse when frozen with it), other algorithms, several draft layers, PP / DP
    attention, another draft attention backend and a first draft call under graph capture."""
    d = draft if isinstance(draft, dict) else {}
    seed = d.get("seed") if isinstance(d.get("seed"), dict) else {}
    ext = [c for c in dc if c.get("phase") == DRAFT_EXTEND]
    dec = [c for c in dc if c.get("phase") == DRAFT_DECODE]
    rs = [{"what": "decode / target_verify steps (the target model's layers)",
           "reason": "a drafter task freezes and checks the draft model's draft_extend / draft_decode steps only "
                     "(the target layers are another task)", "source": "freeze"},
          {"what": "prefill / extend / mixed / idle steps of the draft model (draft prefill, the long draft extend "
                   "after a prefill)",
           "reason": f"only chain {' / '.join(p for p in DRAFT_PHASES if p in phases)} steps were frozen and checked",
           "source": "freeze"},
          {"what": "LM head, shared_head.norm (the final norm), logits processor, draft_extend select-index row "
                   "selection",
           "reason": "v1 boundary: the kernel is the draft entry + its decoder layer; the adapter runs the native "
                     "tail after it", "source": "freeze"},
          {"what": "sampling / top-1 proposal selection / rejection sampling; a draft_decode of a rejection-sampled "
                   "batch that is not all greedy",
           "reason": "the proposal tokens are produced by the framework", "source": "freeze"},
          {"what": "embedding lookup", "reason": "v1: the vocab-parallel embedding (a cross-rank reduction) stays "
                                                  "native", "source": "freeze"},
          {"what": "tree drafts (speculative topk > 1), ragged / compact drafts",
           "reason": "only chain drafts (topk 1, a static Q) were frozen and checked", "source": "freeze"}]
    xr = f"({' / '.join(p for p in DRAFT_PHASES if p in phases)} cases only)"
    rs += [{"what": str(st), "reason": f"KF step_type not frozen or checked {xr}; freeze_spec kf.excluded_cases",
            "source": "kf"} for st in excluded_step_types]
    rs.append({"what": f"width not in {widths}", "reason": "only these draft widths (T token rows) were frozen, "
                                                          "contracted and checked", "source": "freeze"})
    if ext:
        qs = sorted({int(c["q_per_req"]) for c in ext})
        rs.append({"what": f"draft_extend q_per_req not in {qs}",
                   "reason": "only these draft tokens per request (static Q) were frozen and checked",
                   "source": "freeze"})
        for q in qs:
            ts = sorted({int(c["width"]) for c in ext if int(c["q_per_req"]) == q})
            rs.append({"what": f"draft_extend width not in {ts} at q_per_req {q}",
                       "reason": f"only these draft extend widths T = R x {q} were frozen, contracted and checked",
                       "source": "freeze"})
    if dec:
        ts = sorted({int(c["width"]) for c in dec})
        rs.append({"what": f"draft_decode width not in {ts}",
                   "reason": "only these draft decode widths T = R were frozen, contracted and checked",
                   "source": "freeze"})
    if d.get("chain") is not None:
        rs.append({"what": f"draft chain != {d['chain']} draft_decode steps a cycle",
                   "reason": "the probe / reference cycles were frozen at this chain length", "source": "freeze"})
    if seed.get("reuse") is True:
        rs += [{"what": f"seed width != {seed.get('width')}",
                "reason": "the reused seed top-k is read at the frozen width", "source": "freeze"},
               {"what": "draft_decode without seed reuse (index share off)",
                "reason": "the task was frozen with seed reuse; a draft decode that runs its own indexer is another "
                          "shape", "source": "freeze"}]
    elif seed.get("reuse") is False:
        rs.append({"what": "draft_decode with seed reuse", "reason": "the task was frozen without seed reuse",
                   "source": "freeze"})
    alg = str(d.get("algorithm") or "")
    rs += [{"what": "speculative token map (a reduced draft vocabulary)",
            "reason": "the draft vocabulary was not frozen or checked", "source": "freeze"},
           {"what": (f"draft algorithm other than {alg}" if alg else "any other draft algorithm") +
                    " (EAGLE3, DSpark / DFlash block drafts, standalone, ngram)",
            "reason": "another draft structure", "source": "freeze"},
           {"what": "multiple MTP layers (num_nextn_predict_layers > 1, rotated per draft step)",
            "reason": "one draft layer was frozen and checked", "source": "freeze"},
           {"what": "pipeline parallel (pp > 1) / DP attention",
            "reason": "the layer task runs tensor parallel only", "source": "freeze"},
           {"what": "a draft attention backend other than the frozen one",
            "reason": "the kernel writes the draft KV pool in the frozen backend's layout (mk_runtime.step."
                      "DraftGate checks it once per mode)", "source": "freeze"},
           {"what": "first draft call under graph capture",
            "reason": "the first call of each (phase, T, Q) must be eager (mk_runtime.step.DraftGate): a first call "
                      "under capture runs native for good and is logged as skipped; the deployment census reads it "
                      "as not engaged", "source": "freeze"}]
    return rs


# from: kernel_workflow/layer/scripts/handback.py:kv_layout_of:432 @044c6464
def kv_layout_of(ks):
    """support.json ``kv_layout``: ``ks``/mk_kv_layout.json without its ``why`` + ``runtime_check`` = the
    mk_guard.json tensor specs (None without one)."""
    kvl = _json(os.path.join(ks, FG.KV_LAYOUT_FILE), {}) if ks else {}
    out = {k: v for k, v in (kvl if isinstance(kvl, dict) else {}).items() if k != "why"}
    guard = _json(os.path.join(ks, FG.GUARD_FILE)) if ks else None
    out["runtime_check"] = (guard.get("tensors") or None) if isinstance(guard, dict) else None
    return out


# from: kernel_workflow/layer/scripts/handback.py:desc_framework:442 @044c6464
def desc_framework(ks):
    """W1: support.json ``framework`` of a desc kernel -- ``[{name, versions, src_commits, shim}]`` from the vendored
    shim mk_guard.json ``desc.shim.file`` names (its ``VERSIONS``, read by AST) -- or None for any other kernel_src
    (no mk_guard.json ``desc``: the V3 stamp dict stays)."""
    guard = _json(os.path.join(ks, FG.GUARD_FILE)) if ks else None
    d = guard.get("desc") if isinstance(guard, dict) else None
    if not isinstance(d, dict):
        return None
    shim = d.get("shim") if isinstance(d.get("shim"), dict) else {}
    import desc_shims as DS
    try:
        v = DS.declared(os.path.join(ks, str(shim.get("file") or ""))).get("VERSIONS") or {}
    except (OSError, SyntaxError, IsADirectoryError):
        v = {}
    return [{"name": shim.get("framework"), "versions": list(v.get("versions") or []),
             "src_commits": dict(v.get("src_commits") or {}), "shim": shim.get("file")}]


# from: kernel_workflow/layer/scripts/handback.py:world_size:460 @044c6464
def world_size(meta):
    """support.json ``required_gpu_count``: the process count of the frozen layer task = ``meta.tp``, since a layer
    task runs one TP group with dp = ep = 1. If EP / DP is ever supported this is the world size tp x dp (vLLM /
    SGLang EP reuses the TP x DP ranks), never tp x ep."""
    return int(meta.get("tp") or 1)

# new: M2-H1 (OLD: ut_manifest._mt() loaded scripts/mt_cases.py; its case model is moved into handback_lib)
def _mt():
    return FG


# from: kernel_workflow/layer/scripts/handback.py:_case_key:472 @044c6464
def _case_key(c):
    return (str(c.get("phase")), int(c.get("width")), int(c.get("q_per_req", 1)))


# from: kernel_workflow/layer/scripts/handback.py:support_cases:476 @044c6464 cut: + MKDRAFT-4 a drafter task's widths narrow both draft phases (meta.widths lists them all)
def support_cases(meta, sj, widths):
    """support.json ``cases``: the task's ``(phase, T, Q)`` triples (``mt_cases.support_cases``) narrowed by the
    contract -- ``stages.json`` ``cases`` (the same dicts) when it has them; else its ``widths`` (``widths``, already
    narrowed) narrow the phase ``meta.widths`` describes (decode; target_verify for a verify-only task). None when no
    non-decode case remains (a decode-only task: no ``cases`` key, the handback is the old one)."""
    M = _mt()
    if not M.is_mt(meta) or M.phases_of(meta) == [DECODE]:
        return None
    cs = M.support_cases(meta)
    if isinstance(sj.get("cases"), list):
        allowed = set()
        for c in sj["cases"]:
            try:
                allowed.add(_case_key(c))
            except (AttributeError, TypeError, ValueError):
                continue
        cs = [c for c in cs if _case_key(c) in allowed]
    wphase = DECODE if DECODE in M.phases_of(meta) else VERIFY
    wphases = DRAFT_PHASES if M.is_draft_meta(meta) else (wphase,)
    cs = [c for c in cs if c["phase"] not in wphases or int(c["width"]) in set(widths)]
    if M.is_draft_meta(meta) and not isinstance(sj.get("cases"), list) and sj.get("widths"):
        # MKDRAFT2 review m3: widths alone cannot say which draft phase a shared width keeps: drop it in both
        by = {p: {int(c["width"]) for c in cs if c["phase"] == p} for p in DRAFT_PHASES}
        amb = set.intersection(*by.values()) if all(by.values()) else set()
        cs = [c for c in cs if int(c["width"]) not in amb]
    return cs if any(c["phase"] != DECODE for c in cs) else None


# from: kernel_workflow/layer/scripts/handback.py:_max_context_of:498 @044c6464
def _max_context_of(meta):
    """The largest frozen context: ``meta.context_buckets``; an MT task: every deployed case's (its own verify
    buckets / request mixes included)."""
    ctxs = _ints(meta.get("context_buckets"))
    M = _mt()
    if M.is_mt(meta):
        try:
            ctxs = sorted(set(ctxs) | {int(e["ctx"]) for e in M.deploy_grid(meta)})
        except (M.CaseError, KeyError, TypeError, ValueError):
            pass
    return ctxs


# new: MKCTX1 (USER_DECISIONS 2026-12-24 22:07, option 1): one context definition -- the context of a step is its
# post-step seq_len (tokens cached before + 1 for decode / + Q for verify; mk_runtime/claims.py module doc 2), and
# max_context is the largest one a judged KERNEL step reached (not the bucket label, the context BEFORE step 0)
EAGER_PER_SIG_DEFAULT = 2       # == KUT judge/CONSTANTS.json EAGER_PER_SIG == DecoderCases(eager_per_sig=2)
SPEC_FLAGS = ("--speculative-algorithm", "--speculative-num-draft-tokens", "--speculative-config",
              "--speculative-model", "--speculative-draft-model-path")


# new: MKCTX1-3
def _spec_line(task):
    try:
        found = list(CASES_SPEC_RE.finditer(open(os.path.join(task, "layer_hooks.py")).read()))
        return json.loads(found[0].group(1)) if len(found) == 1 else None
    except (OSError, ValueError):
        return None


# new: MKCTX1-3
def judged_contexts(task, meta):
    """``{phase: the largest post-step seq_len a judged kernel step reached}`` over the task's manifest cases
    (cases.json ``layer_cases``): ``max(ctx_list) + min(steps, eager_per_sig) * Q`` -- the eager leg judges the
    first ``eager_per_sig`` recorded steps of every case (layer_hooks SPEC ``eager_per_sig``, default 2), the
    timing / graph / census legs step 0 only. Decode / target_verify cases only (a drafter phase keeps its bucket
    label: smaller, so never a wider claim). {} when the manifest is unreadable (the caller keeps the labels)."""
    man = _json(os.path.join(task, "cases.json")) if task else None
    if not isinstance(man, dict) or not isinstance(man.get("layer_cases"), list):
        return {}
    if not _mt().is_mt(meta or {}):
        return {}       # review MAJOR-2: the non-MT harness picks a sig's steps by seq_len +-8, not the case's own
    spec = _spec_line(task) or {}
    e = spec.get("eager_per_sig", EAGER_PER_SIG_DEFAULT)
    e = e if isinstance(e, int) and not isinstance(e, bool) and e >= 1 else EAGER_PER_SIG_DEFAULT
    M = _mt()
    out = {}
    for c in man["layer_cases"]:
        try:
            phase = M.phase_of(c.get("regime"))
            q = int(c.get("q_per_req") or 1)
            ctx = max(int(x) for x in c["ctx_list"]) if c.get("ctx_list") else int(c["ctx"])
            steps = int(c.get("steps") or 0)
        except (M.CaseError, KeyError, TypeError, ValueError):
            continue
        if steps < 1 or q < 1 or phase not in (DECODE, VERIFY):
            continue        # a drafter case: its harness judges other steps -- the phase keeps its bucket label
        out[phase] = max(out.get(phase, 0), ctx + min(steps, e) * q)
    return out


# new: MKCTX1-3
def _flag_int(flags, name):
    """The LAST value of ``name`` (the server's argparse keeps the last of a repeated flag; review MINOR-3)."""
    flags = flags.split() if isinstance(flags, str) else [str(x) for x in flags or []]
    v = None
    for i, f in enumerate(flags):
        if f == name and i + 1 < len(flags):
            v = flags[i + 1]
        elif f.startswith(name + "="):
            v = f.split("=", 1)[1]
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


# new: MKCTX1-3
def context_max_problems(meta, support):
    """MKCTX1: the UT harness and the deployment use the same maximum, and it is max_context + 1 (a server never
    computes a step whose seq_len equals its flag M: vLLM / SGLang decode and verify reach M - 1). The harness
    maximum is meta.regime.engine ``max_model_len`` (vLLM) / ``context_length`` (SGLang); the deployed one is the
    frozen serve flag ``--max-model-len`` / ``--context-length`` (without it the deployment runs at the model's
    default, which no harness ran). With speculative decoding an SGLang verify step runs past M, and a drafter
    task's draft steps reach M (vLLM) or run past it (SGLang): then only harness == deployment is required here; the
    run-time bound is the reader's (the req_to_token row width; a drafter's own reader)."""
    reg = (meta or {}).get("regime") or {}
    fw = reg.get("framework") or ((meta or {}).get("framework") or {}).get("name") or "vllm"
    key, flag = ("context_length", "--context-length") if fw == "sglang" else ("max_model_len", "--max-model-len")
    flags = reg.get("serve_flags") or []
    eng = (reg.get("engine") or {}).get(key)
    try:
        harness = int(eng) if eng is not None and not isinstance(eng, bool) else None
    except (TypeError, ValueError):
        harness = None
    deployed = _flag_int(flags, flag)
    mc = (support or {}).get("max_context")
    P = []
    if harness is None:
        P.append(f"meta.regime.engine has no {key}: the UT harness maximum is unknown (MKCTX1)")
    if deployed is None:
        P.append(f"the frozen serve flags pin no {flag}: the deployment runs at the model's default maximum, which no "
                 "harness ran (MKCTX1: harness maximum == deployed maximum == max_context + 1)")
    if harness is not None and deployed is not None and harness != deployed:
        P.append(f"the UT harness maximum {key} {harness} != the deployed {flag} {deployed}: the test and the "
                 "deployment differ (MKCTX1)")
    spec = fw == "sglang" and any(_serve_flag(flags, f) is not None or f in [str(x) for x in flags]
                                  for f in SPEC_FLAGS)     # review MINOR-2: vLLM verify steps stay <= M - 1
    draft = bool(set(_mt().phases_of(meta or {})) & set(DRAFT_PHASES))
    if not spec and not draft and isinstance(mc, int) and not isinstance(mc, bool):
        for what, v in (("UT harness", harness), ("deployed", deployed)):
            if v is not None and v != mc + 1:
                P.append(f"the {what} maximum {v} != max_context {mc} + 1: "
                         + ("a captured graph would replay steps above max_context (the claims capture native)"
                            if v > mc + 1 else "no step can reach max_context (it was not checked as served)")
                         + " (MKCTX1)")
    return P


# from: kernel_workflow/layer/scripts/handback.py:_phase_max_contexts:511 @044c6464 cut: + MKCTX1-3 a task's judged kernel contexts replace the frozen labels of its decode / verify phases
def _phase_max_contexts(meta, task=None):
    """``{phase: largest frozen context of that phase's deployed cases}`` of an MT task (``deploy_grid``: decode
    from ``meta.context_buckets`` / decode mixes, target_verify from its own buckets / pairs / mixes); {} for an
    old task or an unreadable meta.mt."""
    M = _mt()
    if not M.is_mt(meta):
        return {}
    out = {}
    try:
        for e in M.deploy_grid(meta):
            out[e["phase"]] = max(out.get(e["phase"], 0), int(e["ctx"]))
    except (M.CaseError, KeyError, TypeError, ValueError):
        return {}
    out.update({p: v for p, v in (judged_contexts(task, meta) if task else {}).items() if p in out})   # MKCTX1
    return out


# from: kernel_workflow/layer/scripts/handback.py:phase_context_refusals:527 @044c6464 cut: + MKDRAFT-4 over the draft phases too
def phase_context_refusals(meta, phases, max_context, task=None):
    """Per-phase context refusals of an MT task whose phases were frozen up to different contexts: support.json
    ``max_context`` is one scalar (the largest frozen context of any phase), so a phase whose own largest frozen
    context is below it gets ``"<phase> context > <its max>"`` (C_review confirmed[6]: a decode + verify task with
    verify buckets above the decode ones must not claim decode support up to the verify contexts). [] for an old
    task and whenever every phase reaches ``max_context``."""
    pm = _phase_max_contexts(meta, task)
    return [{"what": f"{p} context > {pm[p]}", "reason": f"no {p} context bucket above it was frozen and checked "
                                                          f"(context {max_context} is a frozen context of another "
                                                          "phase only)",
             "source": "freeze", "fallback": REFUSAL_FALLBACK}
            for p in PHASES + DRAFT_PHASES if p in phases and p in pm and 0 < pm[p] < int(max_context or 0)]


# from: kernel_workflow/layer/scripts/handback.py:support_of:541 @044c6464 cut: + MKDRAFT-4 a draft phase the contract narrowed away is refused; meta.mt.draft to freeze_refusals
def support_of(task, meta, contract, refusals, ks=None):
    """support.json from the freeze params of ``task``, the contract's widths / max_context and ``refusals`` (the
    contract's + the LHBNC one), + the V3 extension keys (framework stamp, kv layout of kernel_src ``ks``, default
    the task's) + ``cases`` (``support_cases``) only for a task with a non-decode case; returns (support, full
    refusal records)."""
    sj = _json(os.path.join(contract, "stages.json"), {}) if contract else {}
    sj = sj if isinstance(sj, dict) else {}
    widths = _ints(meta.get("widths")) or [1]
    if sj.get("widths"):
        widths = [w for w in widths if w in set(_ints(sj["widths"]))]
    cases = support_cases(meta, sj, widths)
    # MKCTX1: the largest judged kernel seq_len of the decode / verify phases; a drafter phase keeps its label
    judged = judged_contexts(task, meta)
    pm = _phase_max_contexts(meta, task)
    ctxs = (list(pm.values()) if pm else [max(judged.values())]) if judged else _max_context_of(meta)
    max_context = max(ctxs) if ctxs else 0
    if isinstance(sj.get("max_context"), int) and sj["max_context"] > 0:
        max_context = min(max_context, sj["max_context"]) if max_context else sj["max_context"]
    tp = world_size(meta)      # dp = ep = 1: the TP group size is the world size
    phases = _phases(task)
    lost = []
    if VERIFY in phases and cases is None and [p for p in phases if p != VERIFY]:
        # the contract narrowed every verify case away: verify is refused (native), not listed as supported
        phases = [p for p in phases if p != VERIFY]
        lost = [{"what": VERIFY, "reason": "frozen, but no target_verify case is within the contract (stages.json "
                                           "cases / widths)", "source": "contract", "fallback": REFUSAL_FALLBACK}]
    gone = [p for p in phases if p in DRAFT_PHASES and not any(c["phase"] == p for c in cases or [])]
    if gone:    # MKDRAFT-4: a draft phase the contract narrowed away is refused (native), not listed as supported
        phases = [p for p in phases if p not in gone]
        lost += [{"what": p, "reason": f"frozen, but no {p} case is within the contract (stages.json cases / widths)",
                  "source": "contract", "fallback": REFUSAL_FALLBACK} for p in gone]
    dfw = desc_framework(ks or os.path.join(task, "kernel_src"))     # W1: a desc kernel's shim ranges, else None
    layers, narrowed = claimed_layers(meta, ks or os.path.join(task, "kernel_src"))   # MKHAND1: never wider
    lost += narrowed
    full = freeze_refusals(phases, widths, max_context, tp, dfw if dfw is not None else meta.get("framework"),
                           UM.excluded_step_types(task), cases=cases,
                           draft=(_mt().mt_of(meta) or {}).get("draft")) + lost + \
        phase_context_refusals(meta, phases, max_context, task) + [dict(r) for r in refusals]
    support = {"phases": phases, "widths": widths, "max_context": int(max_context), "tp": [tp], "ep": [1],
               "required_gpu_count": tp, "dtypes": dtypes_of(task, meta),
               "layers": layers,
               "refusals": _uniq(r["what"] for r in full),
               "framework": dfw if dfw is not None else FG.framework_stamp(meta),
               "kv_layout": kv_layout_of(ks or os.path.join(task, "kernel_src"))}
    if cases is not None:
        support["cases"] = cases
    return support, full


# from: kernel_workflow/layer/scripts/handback.py:_serve_flag:583 @044c6464
def _serve_flag(flags, name):
    flags = flags.split() if isinstance(flags, str) else [str(x) for x in flags or []]
    for i, f in enumerate(flags):
        if f == name and i + 1 < len(flags):
            return flags[i + 1]
        if f.startswith(name + "="):
            return f.split("=", 1)[1]
    return None


# from: kernel_workflow/layer/scripts/handback.py:attention_backend:593 @044c6464 cut: the capture server.log branch (FG.eval_dir_of + contract_aliases.parse_attn_backend): UT-lite tasks write no server.log; the task here is a cold scratch copy
def attention_backend(task, meta, contract=None):
    """``(name, source)`` of the layer's attention backend as the frozen task records it: meta.regime
    (attn_backend / attention_backend / engine / --attention-backend / VLLM_ATTENTION_BACKEND), a capture
    server.log (dev-tree tasks only; UT-lite writes none; contract_aliases.parse_attn_backend), then the Contract's
    draft_report.json ``backends``. (None, None) when nothing says."""
    reg = meta.get("regime") or {}
    eng = reg.get("engine") if isinstance(reg.get("engine"), dict) else {}
    env = reg.get("env") if isinstance(reg.get("env"), dict) else {}
    for src, v in (("meta.regime.attn_backend", reg.get("attn_backend")),
                   ("meta.regime.attention_backend", reg.get("attention_backend")),
                   ("meta.regime.engine.attention_backend", eng.get("attention_backend")),
                   ("meta.regime.serve_flags --attention-backend", _serve_flag(reg.get("serve_flags"), "--attention-backend")),
                   ("meta.regime.env VLLM_ATTENTION_BACKEND", env.get("VLLM_ATTENTION_BACKEND"))):
        if isinstance(v, str) and v.strip():
            return v.strip(), src
    if contract:
        rep = _json(os.path.join(contract, "draft_report.json"), {}) or {}
        be = rep.get("backends") or {}
        raw = be.get("attn_raw") or str(be.get("attn_table") or "").split("/", 1)[-1]
        if raw:
            return raw, os.path.join(contract, "draft_report.json")
    return None, None


# from: kernel_workflow/layer/scripts/handback.py:_recorded_layout:627 @044c6464
def _recorded_layout(task, meta):
    reg = meta.get("regime") or {}
    for src, v in (("meta.regime.kv_cache_layout", reg.get("kv_cache_layout")), ("meta.kv_layout", meta.get("kv_layout"))):
        if isinstance(v, str) and v:
            return v, src
    for c in _kv_caches(task):
        if isinstance(c.get("kv_layout"), str) and c["kv_layout"]:
            return c["kv_layout"], "facts/kv.json caches[].kv_layout"
    return None, None


# from: kernel_workflow/layer/scripts/handback.py:lhbnc_check:638 @044c6464
def lhbnc_check(task, meta, contract=None):
    """§7.3 #2: ``{"lhbnc": bool, "backend", "source", "layout", "refusal"}`` -- ``refusal`` set when the layer
    has a KV cache and its server layout is LHBNC (recorded, or the backend's known layout)."""
    fw = (meta.get("framework") or {}).get("name") or (meta.get("regime") or {}).get("framework") or "vllm"
    backend, bsrc = attention_backend(task, meta, contract)
    layout, lsrc = _recorded_layout(task, meta)
    has_kv = bool(_kv_caches(task)) or not os.path.isfile(os.path.join(task, "facts", "kv.json"))
    res = {"framework": fw, "backend": backend, "backend_source": bsrc, "layout": layout, "layout_source": lsrc,
           "has_kv_cache": has_kv, "lhbnc": False, "refusal": None, "warnings": []}
    if layout:
        up = layout.upper()
        res["lhbnc"] = any(n in up for n in LHBNC_NAMES)
        if not res["lhbnc"] and not any(n in up for n in BLOCK_OUTERMOST_NAMES):
            res["warnings"].append(f"KV layout {layout!r} ({lsrc}) is neither LHBNC nor block-outermost: read as not LHBNC")
    elif backend:
        res["lhbnc"] = backend.upper() in LHBNC_BACKENDS.get(fw, set())
        if res["lhbnc"]:
            res["layout"], res["layout_source"] = "LHBNC", f"backend {backend} (knowledge: engine-core layout K/V outermost)"
    elif has_kv and fw == "vllm":
        res["warnings"].append("the task records no attention backend (meta.regime, capture server.log, the Contract's "
                               "draft_report.json): the LHBNC check could not decide")
    res["lhbnc"] = bool(res["lhbnc"] and has_kv)
    if res["lhbnc"]:
        res["refusal"] = {"what": f"attention backend {backend or '?'} (LHBNC KV layout)",
                          "reason": "the contract's kv_strides are block-outermost; this server's KV cache is K/V outermost "
                                    "(LHBNC): the MonoKernel would read and write the wrong KV (design v3 §7.3 #2, R5)",
                          "fallback": REFUSAL_FALLBACK, "source": "handback check"}
    return res

# from: kernel_workflow/layer/scripts/handback.py:REWRITE_RULE:901 @044c6464
REWRITE_RULE = "k2_locate/1"

# from: kernel_workflow/layer/scripts/handback.py:_SELF_DIR:902 @044c6464
_SELF_DIR = "os.path.dirname(os.path.abspath(__file__))"

# from: kernel_workflow/layer/scripts/handback.py:_TWO_UP:903 @044c6464
_TWO_UP = "os.path.dirname(os.path.dirname(os.path.abspath(__file__)))"

# from: kernel_workflow/layer/scripts/handback.py:_ENV_OR_UP:904 @044c6464
_ENV_OR_UP = f'os.environ.get("MK_TASK_DIR") or {_TWO_UP}'

# from: kernel_workflow/layer/scripts/handback.py:_K2_KS:905 @044c6464
_K2_KS = ('(_HERE if os.path.isfile(os.path.join(_HERE, "mk_runtime", "__init__.py")) else '
          'os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(_HERE), "kernel_src"))')


# from: kernel_workflow/layer/scripts/handback.py:_expr_dump:909 @044c6464
def _expr_dump(src):
    return ast.dump(ast.parse(src, mode="eval").body)

# from: kernel_workflow/layer/scripts/handback.py:LEGACY_KS:917 @044c6464
LEGACY_KS = {"env": _expr_dump(f'os.path.join({_ENV_OR_UP}, "kernel_src")'),
             "stub": _expr_dump(f'os.path.join({_TWO_UP}, "kernel_src")')}

# from: kernel_workflow/layer/scripts/handback.py:LEGACY_TASK_DIR:919 @044c6464
LEGACY_TASK_DIR = _expr_dump(_ENV_OR_UP)

# from: kernel_workflow/layer/scripts/handback.py:CANON_SELF:920 @044c6464
CANON_SELF = _expr_dump(_SELF_DIR)

# from: kernel_workflow/layer/scripts/handback.py:CANON_KS:921 @044c6464
CANON_KS = _expr_dump(_K2_KS)

# from: kernel_workflow/layer/scripts/handback.py:FLAT_STUB_ROOTS:924 @044c6464
FLAT_STUB_ROOTS = ("vllm", "sglang", "aiter", "triton", "torch", "flydsl")


# from: kernel_workflow/layer/scripts/handback.py:_top_stmts:927 @044c6464
def _top_stmts(body):
    """Module-level statements, also those inside top-level if / try / with / for blocks (never a def / class)."""
    for n in body:
        yield n
        for field in ("body", "orelse", "finalbody"):
            if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield from _top_stmts(getattr(n, field, None) or [])
        for h in getattr(n, "handlers", None) or []:
            yield from _top_stmts(h.body)


# from: kernel_workflow/layer/scripts/handback.py:_assigns:938 @044c6464
def _assigns(tree):
    """{name: [value node]} of the module-level ``name = value`` statements."""
    out = {}
    for n in _top_stmts(tree.body):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out.setdefault(t.id, []).append(n.value)
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and isinstance(n.target, ast.Name):
            out.setdefault(n.target.id, []).append(n.value if isinstance(n, ast.AnnAssign) and n.value else None)
    return out


# from: kernel_workflow/layer/scripts/handback.py:_canon_name:951 @044c6464
def _canon_name(name, assigns, seen=()):
    """Every module-level binding of ``name`` is the K2 locator (``_KS`` over a self-dir ``_HERE``), a plain
    ``os.path.dirname(os.path.abspath(__file__))``, or another such name."""
    vals = assigns.get(name)
    if not vals or name in seen:
        return False
    for v in vals:
        if v is None:
            return False
        d = ast.dump(v)
        if d == CANON_SELF:
            continue
        if d == CANON_KS and all(x is not None and ast.dump(x) == CANON_SELF for x in assigns.get("_HERE") or [None]):
            continue
        if isinstance(v, ast.Name) and _canon_name(v.id, assigns, seen + (name,)):
            continue
        return False
    return True


# from: kernel_workflow/layer/scripts/handback.py:_sys_path_edits:971 @044c6464
def _sys_path_edits(tree):
    """[(lineno, how, node)] of the module-level statements that change ``sys.path``."""
    out = []
    for n in _top_stmts(tree.body):
        if not isinstance(n, (ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign)):
            continue
        targets = n.targets if isinstance(n, ast.Assign) else [] if isinstance(n, ast.Expr) else [n.target]
        for t in targets:
            base = t.value if isinstance(t, ast.Subscript) else t
            if _dotted(base) == "sys.path":
                out.append((n.lineno, "assignment", None))
        for c in ast.walk(n):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and _dotted(c.func.value) == "sys.path":
                out.append((c.lineno, f"sys.path.{c.func.attr}", c))
    return out


# from: kernel_workflow/layer/scripts/handback.py:locator_problems:988 @044c6464
def locator_problems(text, rel):
    """The module-level ``sys.path`` changes of ``text`` that are not the canonical locator: ``sys.path.insert(0, X)``
    / ``sys.path.append(X)`` with X bound (directly or through another name) to fuse_gate.KS_LOCATE's ``_KS`` or to
    the plain self dir ``os.path.dirname(os.path.abspath(__file__))``. A change inside a function is not looked at."""
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return [f"{rel}: does not parse ({e})"]
    assigns = _assigns(tree)
    out = []
    for line, how, call in _sys_path_edits(tree):
        arg = None
        if call is not None and call.func.attr == "insert" and len(call.args) == 2 and not call.keywords \
                and isinstance(call.args[0], ast.Constant) and call.args[0].value == 0:
            arg = call.args[1]
        elif call is not None and call.func.attr == "append" and len(call.args) == 1 and not call.keywords:
            arg = call.args[0]
        if isinstance(arg, ast.Name) and _canon_name(arg.id, assigns):
            continue
        out.append(f"{rel}:{line}: module-level {how} is not the canonical kernel_src locator (fuse_gate.KS_LOCATE: "
                   "its own dir when it holds mk_runtime/, else MK_TASK_DIR/kernel_src, else ../kernel_src)")
    return out


# from: kernel_workflow/layer/scripts/handback.py:_snippet:1012 @044c6464
def _snippet(target, alias=None, eol="\n"):
    w = " " * (len(target) + 4)
    lines = ["# kernel_src finds itself (K2; handback pack replaced the legacy locator): this dir when it holds",
             "# mk_runtime/, else MK_TASK_DIR/kernel_src, else ../kernel_src.",
             f"_HERE = {_SELF_DIR}",
             f'{target} = (_HERE if os.path.isfile(os.path.join(_HERE, "mk_runtime", "__init__.py"))',
             f'{w}else os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(_HERE), "kernel_src"))']
    if alias:
        lines.append(f"{alias} = {target}")
    return eol.join(lines) + eol


# from: kernel_workflow/layer/scripts/handback.py:_loads_of:1024 @044c6464
def _loads_of(tree, name):
    return sum(1 for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load))


# from: kernel_workflow/layer/scripts/handback.py:_lines:1028 @044c6464
def _lines(text):
    """``text`` split after each universal newline only (``\\n``, ``\\r\\n``, a lone ``\\r``), endings kept: the line
    numbering of ``ast`` (``str.splitlines`` also breaks on ``\\x0b \\x0c \\x1c-\\x1e \\x85 \\u2028 \\u2029``)."""
    return io.StringIO(text, newline="").readlines()


# from: kernel_workflow/layer/scripts/handback.py:rewrite_locator:1034 @044c6464
def rewrite_locator(text, rel=""):
    """``(new text, spans, warnings)``: ``text`` with every legacy kernel_src locator (``LEGACY_KS`` / the template
    pair) of a module-level, whole-line assignment replaced by the K2 one, bound to the same name. ``spans``:
    ``[{"line", "n", "text"}]`` in the new text's lines (1-based start, line count, the replaced source), enough
    to revert it (``revert_locator``). Deterministic; text without a legacy form comes back unchanged."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text, [], []
    lines = _lines(text)
    body, assigns, warnings, edits = tree.body, _assigns(tree), [], []

    def whole_lines(first, last):
        """first .. last (statements) own their lines: nothing else starts or ends on them."""
        i, j = body.index(first), body.index(last)
        return (first.col_offset == 0 and (i == 0 or body[i - 1].end_lineno < first.lineno)
                and (j + 1 == len(body) or body[j + 1].lineno > last.end_lineno)
                and not lines[last.end_lineno - 1].encode("utf-8")[last.end_col_offset:].strip())

    here_ok = all(v is not None and ast.dump(v) == CANON_SELF for v in assigns.get("_HERE") or [])
    i = 0
    while i < len(body):
        n = body[i]
        one = isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
        d = ast.dump(n.value) if one else None
        if d in LEGACY_KS.values() or (d == LEGACY_TASK_DIR and i + 1 < len(body)):
            tgt, last, alias = n.targets[0].id, n, None
            if d == LEGACY_TASK_DIR:
                m = body[i + 1]
                if not (isinstance(m, ast.Assign) and len(m.targets) == 1 and isinstance(m.targets[0], ast.Name)
                        and ast.dump(m.value) == _expr_dump(f'os.path.join({tgt}, "kernel_src")')):
                    i += 1
                    continue
                if _loads_of(tree, tgt) != 1:
                    warnings.append(f"{rel}:{n.lineno}: {tgt} is read elsewhere: the legacy locator is left as it is")
                    i += 2
                    continue
                last, alias = m, m.targets[0].id
                tgt = "_KS" if alias != "_KS" and "_KS" not in assigns else alias
                alias = None if alias == tgt else alias
            if not here_ok or not whole_lines(n, last) or tgt == "_HERE":
                warnings.append(f"{rel}:{n.lineno}: a legacy kernel_src locator pack cannot replace safely "
                                "(_HERE bound otherwise, or the statement shares its lines): left as it is")
            else:
                eol = "\r\n" if lines[last.end_lineno - 1].endswith("\r\n") else "\n"
                edits.append((n.lineno - 1, last.end_lineno, _snippet(tgt, alias, eol)))
            i += 2 if last is not n else 1
            continue
        i += 1
    if not edits:
        return text, [], warnings
    out, spans, pos, shift = [], [], 0, 0
    for a, b, new in edits:
        out += lines[pos:a]
        new_lines = _lines(new)
        spans.append({"line": a + 1 + shift, "n": len(new_lines), "text": "".join(lines[a:b])})
        out += new_lines
        shift += len(new_lines) - (b - a)
        pos = b
    out += lines[pos:]
    return "".join(out), spans, warnings


# from: kernel_workflow/layer/scripts/handback.py:revert_locator:1097 @044c6464
def revert_locator(text, spans):
    """``text`` with each recorded span (``rewrite_locator``) put back. ValueError on a span that does not fit."""
    lines = _lines(text)
    for s in sorted(spans or [], key=lambda s: -int(s["line"])):
        a, n = int(s["line"]) - 1, int(s["n"])
        if a < 0 or n < 1 or a + n > len(lines) or not isinstance(s.get("text"), str):
            raise ValueError(f"span {s.get('line')}+{s.get('n')} does not fit the file ({len(lines)} lines)")
        lines[a:a + n] = [s["text"]]
    return "".join(lines)


# from: kernel_workflow/layer/scripts/handback.py:_read_text:1108 @044c6464
def _read_text(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return fh.read()


# from: kernel_workflow/layer/scripts/handback.py:_write_text:1113 @044c6464
def _write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)


# from: kernel_workflow/layer/scripts/handback.py:_text_sha:1118 @044c6464
def _text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# from: kernel_workflow/layer/scripts/handback.py:_py_files:1122 @044c6464
def _py_files(ks):
    return [rel for rel in _files(ks) if rel.endswith(".py")]


# from: kernel_workflow/layer/scripts/handback.py:delivery_rewrite:1126 @044c6464
def delivery_rewrite(ks):
    """pack, on the ``.packing`` copy only: ``rewrite_locator`` on every ``.py`` of ``ks``. Returns ``(files,
    warnings)``; ``files`` = ``{rel: {before_sha256, after_sha256, original: spans}}`` of the files it changed
    (empty: nothing written). Warnings: a legacy form left in place, any non-canonical module-level sys.path change
    after the rewrite (check fails on those)."""
    files, warnings = {}, []
    for rel in _py_files(ks):
        p = os.path.join(ks, rel)
        try:
            before = _read_text(p)
        except (OSError, UnicodeDecodeError):
            continue
        after, spans, w = rewrite_locator(before, f"kernel_src/{rel}")
        warnings += [f"pack: {x}" for x in w]
        if spans:
            _write_text(p, after)
            files[rel] = {"before_sha256": _text_sha(before), "after_sha256": _text_sha(after), "original": spans}
        warnings += [f"pack: {x} (check fails on it)" for x in locator_problems(after, f"kernel_src/{rel}")]
    return files, warnings


# from: kernel_workflow/layer/scripts/handback.py:rewrite_problems:1147 @044c6464
def rewrite_problems(handback, ut, man):
    """check, for a handback whose ut_result.json has ``delivery_rewrite``: revert the delivered kernel_src (a temp
    copy) from the recorded spans; each reverted file must hash to its ``before_sha256``, the reverted tree to
    ``gated_kernel_src_sha256``, and re-applying the rewrite must give the delivered bytes back."""
    dr, gated = ut.get("delivery_rewrite"), ut.get("gated_kernel_src_sha256")
    if not (isinstance(dr, dict) and dr.get("rule") == REWRITE_RULE and isinstance(dr.get("files"), dict)
            and dr["files"] and isinstance(gated, str)):
        return [f"ut_result.json: delivery_rewrite / gated_kernel_src_sha256 are not a {REWRITE_RULE} record"]
    problems = []
    if man and (man.get("delivery_rewrite") != dr or man.get("gated_kernel_src_sha256") != gated):
        problems.append(f"{MANIFEST} delivery_rewrite / gated_kernel_src_sha256 differ from ut_result.json's")
    import tempfile
    tmp = tempfile.mkdtemp(prefix="mk_handback_revert_")
    try:
        ks = os.path.join(tmp, "kernel_src")
        shutil.copytree(os.path.join(handback, "kernel_src"), ks, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for rel, rec in sorted(dr["files"].items()):
            p = os.path.join(ks, rel)
            where = f"delivery_rewrite kernel_src/{rel}"
            if not isinstance(rec, dict) or not os.path.isfile(p):
                problems.append(f"{where}: no such delivered file")
                continue
            try:
                after = _read_text(p)
                before = revert_locator(after, rec.get("original"))
            except (OSError, UnicodeDecodeError, ValueError, TypeError, KeyError) as e:
                problems.append(f"{where}: cannot revert ({e})")
                continue
            if _text_sha(after) != rec.get("after_sha256"):
                problems.append(f"{where}: the delivered file is not the one pack wrote (after_sha256)")
            if _text_sha(before) != rec.get("before_sha256"):
                problems.append(f"{where}: the reverted file does not hash to before_sha256")
            again, spans, _ = rewrite_locator(before)
            if again != after or spans != rec.get("original"):
                problems.append(f"{where}: re-applying {REWRITE_RULE} to the reverted file does not give the delivered "
                                "bytes (it differs from the gated file by more than the locator)")
            _write_text(p, before)
        if not problems:
            now = FG.tree_sha(ks)
            if now != gated:
                problems.append(f"delivery_rewrite: the reverted kernel_src hashes {now[:12]}, not the gated "
                                f"{gated[:12]} (gated_kernel_src_sha256)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return problems

# from: kernel_workflow/layer/scripts/handback.py:FLAT_BOOT:1194 @044c6464
FLAT_BOOT = r'''
import importlib, importlib.abc, importlib.machinery, importlib.util, json, os, sys, types
cfg = json.loads(sys.argv[1])
flat, local = cfg["flat"], set(cfg["local"])


def avail(root):
    try:
        return importlib.util.find_spec(root) is not None
    except Exception:
        return False


unavailable = sorted(r for r in cfg["roots"] if r not in local and not avail(r))
stubbed = sorted(r for r in cfg["stub_roots"] if r not in local and not avail(r)) if cfg["stubs"] else []


class _Meta(type):
    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Meta(name, (_Any,), {})

    def __getitem__(cls, key):
        return cls

    def __or__(cls, other):
        return cls

    __ror__ = __or__


class _Any(metaclass=_Meta):
    """a stand-in for anything a stubbed module holds: callable, subclassable, indexable"""
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return self

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Any()

    def __getitem__(self, key):
        return self

    def __iter__(self):
        return iter(())


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        v = _Meta(name, (_Any,), {"__module__": self.__name__})
        setattr(self, name, v)
        return v


class _Stubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in stubbed:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


if stubbed:
    sys.meta_path.insert(0, _Stubs())


def err(e):
    return {"error": f"{type(e).__name__}: {str(e)[:400]}", "missing": getattr(e, "name", None)
            if isinstance(e, ImportError) else None}


res = {"stubbed": stubbed, "unavailable": unavailable, "modules": {}, "KS": {}, "outside": {}}
spec = importlib.util.spec_from_file_location(cfg["name"], cfg["adapter"])
mod = importlib.util.module_from_spec(spec)
sys.modules[cfg["name"]] = mod
try:
    spec.loader.exec_module(mod)
    res["modules"][cfg["name"]] = {"ok": True}
except BaseException as e:
    res["modules"][cfg["name"]] = dict(err(e), ok=False)
# what init.py's prepare does before it imports the kernel module: the delivered dir first on sys.path
res["sys_path_by"] = "adapter" if flat in sys.path else "init.py prepare"
if flat not in sys.path:
    sys.path.insert(0, flat)
for name in cfg["modules"]:
    try:
        importlib.import_module(name)
        res["modules"][name] = {"ok": True}
    except BaseException as e:
        res["modules"][name] = dict(err(e), ok=False)
for name, m in sorted(sys.modules.items()):
    if name.split(".")[0] not in local or m is None:
        continue
    ks = getattr(m, "__dict__", {}).get("_KS")
    if isinstance(ks, str):
        res["KS"][name] = ks
    f = getattr(m, "__file__", None)
    if f and not os.path.abspath(f).startswith(flat + os.sep):
        res["outside"][name] = f
print("MK_FLAT_IMPORT " + json.dumps(res))
'''


# from: kernel_workflow/layer/scripts/handback.py:_module_file:1311 @044c6464
def _module_file(root, dotted):
    base = os.path.join(root, *dotted.split("."))
    for p in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(p):
            return p
    return None


# from: kernel_workflow/layer/scripts/handback.py:_import_roots:1319 @044c6464
def _import_roots(root, local, start):
    """{local module: set of non-local top-level roots its module-level imports reach, transitively over the local
    modules} for the modules ``start`` (dotted names under ``root``)."""
    deps, cache = {}, {}

    def direct(name):
        if name in cache:
            return cache[name]
        cache[name] = (set(), set())
        p = _module_file(root, name)
        if p is None:
            return cache[name]
        try:
            tree = ast.parse(_read_text(p))
        except (OSError, SyntaxError, UnicodeDecodeError):
            return cache[name]
        ext, loc = cache[name]
        parts = name.split(".")
        for i in range(1, len(parts)):          # a submodule import runs its packages' __init__
            loc.add(".".join(parts[:i]))
        for n in _top_stmts(tree.body):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                if n.level:
                    pkg = parts[:len(parts) - n.level + (1 if p.endswith("__init__.py") else 0)]
                    base = ".".join(pkg + ([n.module] if n.module else []))
                else:
                    base = n.module or ""
                mods = [base] + [f"{base}.{a.name}" for a in n.names]
            for m in mods:
                if not m:
                    continue
                r = m.split(".")[0]
                if r in local:
                    if _module_file(root, m):
                        loc.add(m)
                elif r not in sys.stdlib_module_names and r != "__future__":
                    ext.add(r)
        return cache[name]

    for s in start:
        seen, todo, ext = set(), [s], set()
        while todo:
            m = todo.pop()
            if m in seen:
                continue
            seen.add(m)
            e, loc = direct(m)
            ext |= e
            todo += sorted(loc)
        deps[s] = ext
    return deps


# from: kernel_workflow/layer/scripts/handback.py:flat_import:1375 @044c6464
def flat_import(handback, bind, kind, stubs=True, timeout=600):
    """K2 check item: kernel_src copied flat into a temp dir not named kernel_src, cwd another temp dir, no
    MK_TASK_DIR, PYTHONSAFEPATH=1 (PYTHONPATH entries under the handback dropped); a subprocess loads the adapter by
    file path (KF's way), puts the dir on sys.path if the adapter did not (as init.py's prepare does), then imports
    mk_runtime.guard, mk_<kind>, mk_stages and each mk_stage_*. ``stubs`` (the CPU
    check): FLAT_STUB_ROOTS + the target's root missing on this host are stubbed. ``{problems, warnings, record}``.
    Problems: a module's ``_KS`` that is not the flat dir (guard.admit would find no mk_guard.json there: the kernel
    silently never runs), a local module (mk_runtime, stage_*, ...) loaded from outside it. A module that fails to
    import is a warning ("deferred to --gpu" when it needs a module absent here) on the CPU; with ``stubs`` False
    (check --gpu, the real env) any import failure is a problem."""
    import tempfile
    src = os.path.join(handback, "kernel_src")
    tag = "flat import" if stubs else "gpu flat import"
    out = {"problems": [], "warnings": [], "record": None}
    tmp = tempfile.mkdtemp(prefix="mk_flat_import_")
    try:
        flat, cwd = os.path.join(tmp, "deliv"), os.path.join(tmp, "cwd")
        shutil.copytree(src, flat, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        os.makedirs(cwd)
        local = sorted({f[:-3] for f in os.listdir(flat) if f.endswith(".py")}
                       | {f for f in os.listdir(flat) if os.path.isfile(os.path.join(flat, f, "__init__.py"))})
        name = str(bind.get("impl_module") or os.path.splitext(os.path.basename(bind["file"]))[0])
        adapter = os.path.join(flat, os.path.relpath(bind["file"], "kernel_src"))
        mods = (["mk_runtime.guard"] if os.path.isfile(os.path.join(flat, "mk_runtime", "guard.py")) else []) \
            + [m for m in (f"mk_{kind}", "mk_stages") if os.path.isfile(os.path.join(flat, f"{m}.py"))] \
            + sorted(m for m in local if m.startswith("mk_stage_"))
        mods = [m for m in mods if m != name]
        deps = _import_roots(flat, set(local), [name] + mods)
        target_root = str(bind.get("target") or "").partition(":")[0].split(".")[0]
        stub_roots = sorted(set(FLAT_STUB_ROOTS) | ({target_root} if target_root else set()))
        cfg = {"flat": flat, "local": local, "name": name, "adapter": adapter, "modules": mods, "stubs": bool(stubs),
               "stub_roots": stub_roots, "roots": sorted(set().union(*deps.values()) if deps else set())}
        mine = [os.path.realpath(handback)]
        env = {k: v for k, v in os.environ.items() if k != "MK_TASK_DIR"}
        env.update(PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1")
        if env.get("PYTHONPATH"):
            keep = [p for p in env["PYTHONPATH"].split(os.pathsep)
                    if p and not any(os.path.realpath(p) == m or os.path.realpath(p).startswith(m + os.sep) for m in mine)]
            env["PYTHONPATH"] = os.pathsep.join(keep)
        try:
            p = subprocess.run([sys.executable, "-c", FLAT_BOOT, json.dumps(cfg)], cwd=cwd, env=env,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            out["warnings" if stubs else "problems"].append(f"{tag}: timed out after {timeout} s")
            return out
        line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith("MK_FLAT_IMPORT ")), None)
        if line is None:
            out["warnings" if stubs else "problems"].append(
                f"{tag}: the probe gave no result (exit {p.returncode}): {(p.stdout + p.stderr)[-400:]}")
            return out
        r = json.loads(line[len("MK_FLAT_IMPORT "):])
        rel = lambda s: s.replace(flat, "<flat>").replace(tmp, "<tmp>")  # noqa: E731
        out["record"] = {"modules": r["modules"], "stubbed": r["stubbed"], "unavailable": r["unavailable"],
                         "sys_path_by": r["sys_path_by"], "KS": {k: rel(v) for k, v in r["KS"].items()}, "outside": r["outside"]}
        for m, v in sorted(r["KS"].items()):
            if os.path.normpath(v) != flat:
                out["problems"].append(f"{tag}: {m}._KS is {rel(v)!r}, not the dir it was loaded from (<flat>): "
                                       "installed flat without MK_TASK_DIR, mk_runtime.guard would find no mk_guard.json "
                                       "and the kernel would silently never run (native)")
        for m, f in sorted(r["outside"].items()):
            out["problems"].append(f"{tag}: local module {m} was loaded from {f}, not from the delivered kernel_src")
        absent = set(r["unavailable"]) | set(r["stubbed"])
        for m, v in r["modules"].items():
            if v.get("ok"):
                continue
            miss = str(v.get("missing") or "").split(".")[0]
            if miss in local:
                msg = (f"{tag}: {m}: local module {v['missing']} not found: nothing put the delivered dir on sys.path "
                       f"before it (the canonical locator or init.py's prepare does) ({v['error']})")
            elif stubs and deps.get(m, set()) & absent:
                msg = f"{tag}: {m} deferred to --gpu (needs {sorted(deps[m] & absent)}, absent here): {v['error']}"
            else:
                msg = f"{tag}: {m}: {v['error']}"
            (out["warnings"] if stubs else out["problems"]).append(msg)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


# from: kernel_workflow/layer/scripts/handback.py:phase_problems:1458 @044c6464 cut: lm_form refusal (no lm-form task exists in this layout); ut_manifest.require_decode_task / require_supported_phase_task -> _case_phase_problems over cases.json; mt_cases.meta_problems + facts.verify_problems (the frozen task's verify declaration is a UT gate: verdict/ut.json ok + the task re-hash of cold_verify); + MKDRAFT-4 drafter tasks (draft_phase_problems)
def phase_problems(task, meta, where):
    """K3 defence: a case of a phase the task does not support is refused, never packed as another. A decode-only
    task (no target_verify in ``meta.mt.phases``): ``ut_manifest.require_decode_task`` (its messages). A task that
    declares target_verify: ``ut_manifest.require_supported_phase_task`` (draft / prefill / extend always refused),
    and its verify declaration must hold: ``meta.mt`` valid (``mt_cases.meta_problems``; Q static, topk 1) and
    ``facts/verify.json`` = what ``meta.mt.verify`` declares (``facts.verify_problems``). An lm-form task (the public
    GEAK ``--spec-k`` verify form, ``ut_manifest.lm_verify_form``) is refused first with the ``lm_form:`` text, whatever
    ``require_decode_task`` would say (S1)."""
    M = _mt()
    if M.is_draft_meta(meta):
        return draft_phase_problems(task, meta, where)
    if VERIFY not in M.phases_of(meta):
        return _case_phase_problems(task, (DECODE,), where)
    out = _case_phase_problems(task, tuple(M.phases_of(meta)), where)
    v = (M.mt_of(meta) or {}).get("verify") or {}
    if not isinstance(v.get("q_per_req"), int) or isinstance(v.get("q_per_req"), bool):
        out.append(f"{where}: meta.mt.verify declares no q_per_req (a target_verify task needs its static Q)")
    return out


# new: MKDRAFT-4 (a drafter task: its declaration -- the KUT judge's mt_cases.meta_problems, mk.mt/2 -- its cases'
# phases, its facts/draft.json; a draft phase with a target phase is refused there)
def draft_phase_problems(task, meta, where):
    """Why a DRAFTER task (``meta.mt`` mk.mt/2) is not packable / checkable ([] = it is): every cases.json case is
    a declared draft phase, ``meta.mt`` holds (``mt_cases.meta_problems`` of the KUT judge: draft phases only, Q >= 2,
    chain >= 1, topk 1, the seed declaration, widths) and ``facts/draft.json`` exists."""
    M = _mt()
    phases = tuple(M.phases_of(meta))
    out = _case_phase_problems(task, tuple(p for p in phases if p in DRAFT_PHASES), where)
    try:
        out += [f"{where}: {p}" for p in _kut("mt_cases").meta_problems(meta)]
    except Exception as e:  # noqa: BLE001  (fail closed: a declaration that cannot be judged is not admitted)
        out.append(f"{where}: the drafter declaration could not be judged ({type(e).__name__}: {e})")
    if not os.path.isfile(os.path.join(task, "facts", "draft.json")):
        out.append(f"{where}: a drafter task without facts/draft.json")
    return out


# new: M2-H4 (OLD ut_manifest.require_decode_task / require_supported_phase_task over cases.json: every case regime
# must be one of the task's phases; draft / prefill / extend / idle are never a layer-task phase)
def _case_phase_problems(task, allowed, where):
    man = _json(os.path.join(task, "cases.json"), {})
    out = []
    for c in (man.get("layer_cases") if isinstance(man, dict) else None) or []:
        if not isinstance(c, dict):
            continue
        try:
            ph = _mt().phase_of(c.get("regime"))
        except (ValueError, KeyError):
            ph = None
        if ph not in allowed:
            out.append(f"{where}: case {c.get('sig')} has regime {c.get('regime')!r}, not one of the task's phases "
                       f"{list(allowed)} (cases.json)")
    return out


# from: kernel_workflow/layer/scripts/handback.py:_imports:1577 @044c6464
def _imports(tree):
    """{local name: dotted origin} of a module's top-level imports."""
    names = {}
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            for a in n.names:
                names[a.asname or a.name] = f"{n.module}.{a.name}"
        elif isinstance(n, ast.Import):
            for a in n.names:
                names[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
    return names


# from: kernel_workflow/layer/scripts/handback.py:_dotted:1590 @044c6464
def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


# from: kernel_workflow/layer/scripts/handback.py:adapter_problems:1599 @044c6464
def adapter_problems(handback, bind):
    """The adapter file defines ``impl_attr`` as a subclass of ``target`` (``module:Class``)."""
    path = os.path.join(handback, bind["file"])
    if not os.path.isfile(path):
        return [f"adapter {bind['file']} missing"]
    try:
        with open(path) as fh:
            tree = ast.parse(fh.read())
    except SyntaxError as e:
        return [f"adapter {bind['file']} does not parse ({e})"]
    mod, _, cls = str(bind["target"]).partition(":")
    want = f"{mod}.{cls}"
    defs = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == bind["impl_attr"]]
    if not defs:
        return [f"adapter {bind['file']} defines no top-level class {bind['impl_attr']} (candidate_bind.impl_attr)"]
    imps = _imports(tree)
    got = []
    for b in defs[0].bases:
        d = _dotted(b)
        if not d:
            continue
        head, _, rest = d.partition(".")
        full = imps.get(head, head) + (f".{rest}" if rest else "")
        got.append(full)
        if full == want:
            return []
    return [f"adapter class {bind['impl_attr']} has parents {got or '(none)'}, not {bind['target']} "
            f"(candidate_bind.target, imported from {mod})"]


# from: kernel_workflow/layer/scripts/handback.py:guard_problems:1629 @044c6464
def guard_problems(handback, bind, support):
    """V3: (problems, warnings) of the handback's runtime guard. The adapter not calling mk_runtime.guard.admit and a
    kernel_src without mk_guard.json are warnings (an older kernel; the gate records the same); a mk_guard.json whose
    framework stamp is not support.json's, or a stamp without mk_runtime/guard.py, is a problem."""
    ks = os.path.join(handback, "kernel_src")
    problems, warnings = [], []
    try:
        calls, _ = FG._guard_calls(ast.parse(open(os.path.join(handback, bind["file"])).read()))
    except (OSError, SyntaxError):
        calls = []
    if not calls:
        warnings.append(f"guard: {bind['file']} does not call mk_runtime.guard.admit: the framework build and the KV "
                        "layout are not checked at run time (roles/fusion_engineer.md)")
    guard = _json(os.path.join(ks, FG.GUARD_FILE))
    if guard is None:
        warnings.append(f"guard: kernel_src/{FG.GUARD_FILE} missing (a kernel_src prepared before V3; "
                        "scripts/guard_retrofit.py adds it)")
        return problems, warnings
    if not os.path.isfile(os.path.join(ks, "mk_runtime", "guard.py")):
        problems.append(f"guard: kernel_src/{FG.GUARD_FILE} without kernel_src/mk_runtime/guard.py")
    if isinstance(guard, dict) and not isinstance(guard.get("weights"), list):
        warnings.append(f"guard: kernel_src/{FG.GUARD_FILE} declares no weights (a pre-U5 spec): a renamed / reshaped "
                        "framework weight is not refused at adapter init (fuse_gate prepare / guard_retrofit add them)")
    if isinstance(guard, dict):
        warnings += FG.backend_warnings(len(guard["backends"]) if isinstance(guard.get("backends"), dict) else None,
                                        guard.get("backends_unidentified"),
                                        len(guard["weights"]) if isinstance(guard.get("weights"), list) else 0)
    sf = (support or {}).get("framework") if isinstance(support, dict) else None
    gf = guard.get("framework") if isinstance(guard, dict) else None
    if isinstance(sf, list):       # W1: a desc kernel's shim ranges
        want = desc_framework(ks)
        if want is None:
            problems.append(f"guard: support.json framework is a list (desc shim ranges) but kernel_src/{FG.GUARD_FILE} "
                            f"has no desc key")
        elif sf != want:
            problems.append(f"guard: support.json framework {sf} is not the vendored desc shim's {want}")
        elif any(e.get("name") != (gf or {}).get("name") for e in sf):
            problems.append(f"guard: support.json framework names {[e.get('name') for e in sf]} are not "
                            f"kernel_src/{FG.GUARD_FILE}'s {(gf or {}).get('name')!r}")
    elif isinstance(sf, dict) and {k: (gf or {}).get(k) for k in ("name", "version", "commit")} != \
            {k: sf.get(k) for k in ("name", "version", "commit")}:
        problems.append(f"guard: kernel_src/{FG.GUARD_FILE} framework {gf} is not support.json's {sf}")
    return problems, warnings


# new: MKCA4-T16
def moe_topk_problems(handback, task, meta):
    """A task frozen with the sorted MoE top-k (meta.regime.env MK_SORTED_MOE_TOPK): the hand-back's
    kernel_src/mk_guard.json must carry ``moe_topk_order`` (validated_on "sorted": the server guard admits the kernel
    only when its router sorts too, or the adapter declares MK_TOPK_ORDER_INDEPENDENT) -- unless the FROZEN task's
    facts/moe_topk.json proves the patch never acted in the target layer (FG.moe_topk_proof). A missing mk_guard.json
    of such a task is a problem too (nothing would enforce the record)."""
    if FG.sorted_topk_env(meta) is None:
        return []
    proved, why = FG.moe_topk_proof(task, meta)
    if proved:
        return []
    guard = _json(os.path.join(handback, "kernel_src", FG.GUARD_FILE))
    rec = guard.get("moe_topk_order") if isinstance(guard, dict) else None
    fwt = ((meta or {}).get("framework") or {}).get("moe_topk_order") if isinstance((meta or {}).get("framework"),
                                                                                     dict) else None
    fwt = fwt if isinstance(fwt, dict) else {}
    want_env = f"{FG.SORTED_TOPK_ENV}={FG.sorted_topk_env(meta)}"
    # review MAJOR-2: the server guard reads router_modules / sorted_flags as data: the record must be what
    # prepare_direct.guard_doc writes for this task (validated_on, env, and the frozen router names or none)
    if (isinstance(rec, dict) and rec.get("validated_on") == "sorted" and rec.get("env") == want_env
            and all(rec.get(k) == fwt.get(k) for k in ("router_modules", "sorted_flags"))):
        return []
    what = (f"kernel_src/{FG.GUARD_FILE} is missing or unreadable" if not isinstance(guard, dict) else
            f"kernel_src/{FG.GUARD_FILE} has no moe_topk_order" if rec is None else
            f"kernel_src/{FG.GUARD_FILE} moe_topk_order is not the record prepare_direct writes for this task "
            f"(validated_on 'sorted', env {want_env!r}, router_modules / sorted_flags {fwt or 'absent'}): {rec!r}")
    return [f"moe_topk_order: the task was frozen with {FG.SORTED_TOPK_ENV}={FG.sorted_topk_env(meta)} and {what}, "
            f"but the frozen task does not prove the sorted top-k never acted in the layer ({why}); "
            "keep the record (prepare_direct writes it) or re-freeze so the capture writes facts/moe_topk.json"]


# from: kernel_workflow/layer/scripts/handback.py:_schema_problems:1674 @044c6464
def _schema_problems(support, desc=False):
    """``desc`` (W1, kernel_src/mk_guard.json has ``desc``): ``framework`` must be a non-empty list of ``{name,
    versions, src_commits, shim}`` (the shim ranges) instead of a dict."""
    if not isinstance(support, dict):
        return ["support.json is not a JSON object"]
    tmpl = _json(os.path.join(TEMPLATE_DIR, "support.json"), {}) or {}
    problems = []
    keys = list(tmpl) or list(SUPPORT_TYPES)
    types = dict(SUPPORT_TYPES, **SUPPORT_EXT_TYPES)
    if desc:
        types["framework"] = list
        fw = support.get("framework")
        if isinstance(fw, list) and (not fw or not all(
                isinstance(e, dict) and isinstance(e.get("name"), str) and isinstance(e.get("versions"), list)
                and e["versions"] and isinstance(e.get("src_commits"), dict) and isinstance(e.get("shim"), str)
                for e in fw)):
            problems.append("support.json: framework must be a non-empty list of {name, versions, src_commits, shim} "
                            "(a desc kernel's shim ranges)")
    for k in keys + list(SUPPORT_EXT_TYPES):
        if k not in support:
            problems.append(f"support.json: no {k!r}")
        elif not isinstance(support[k], types.get(k, object)) or isinstance(support[k], bool):
            problems.append(f"support.json: {k} is {type(support[k]).__name__}")
    extra = sorted(set(support) - set(keys) - set(SUPPORT_EXT_TYPES) - set(SUPPORT_OPT_TYPES))
    if extra:
        problems.append(f"support.json: keys outside the KF template {extra}")
    problems += cases_schema_problems(support)
    for k in ("widths", "tp", "ep"):
        if isinstance(support.get(k), list) and (not support[k] or not all(isinstance(x, int) for x in support[k])):
            problems.append(f"support.json: {k} must be a non-empty list of ints")
    if isinstance(support.get("refusals"), list) and not all(isinstance(x, str) and x for x in support["refusals"]):
        problems.append("support.json: refusals must be strings")
    if isinstance(support.get("phases"), list) and not support["phases"]:
        problems.append("support.json: no phases")
    g = support.get("required_gpu_count")
    if isinstance(g, int) and not isinstance(g, bool) and g < 1:
        problems.append(f"support.json: required_gpu_count {g} < 1")
    return problems


# from: kernel_workflow/layer/scripts/handback.py:cases_schema_problems:1714 @044c6464 cut: + MKDRAFT-4 a drafter support.json (draft_extend Q >= 2 / draft_decode Q 1 cases only)
def cases_schema_problems(support):
    """support.json ``cases`` (optional): a list of ``{"phase", "width", "q_per_req"}`` (phase decode with Q 1 or
    target_verify, width T a multiple of Q, distinct), required -- with a target_verify case -- when ``phases``
    lists target_verify, and its phases exactly ``phases``; never written for a decode-only task."""
    out = []
    ph = support.get("phases") if isinstance(support.get("phases"), list) else []
    cs0 = support.get("cases") if isinstance(support.get("cases"), list) else []
    if set(ph) & set(DRAFT_PHASES) or any(isinstance(c, dict) and c.get("phase") in DRAFT_PHASES for c in cs0):
        return draft_cases_schema_problems(support)
    if "cases" not in support:
        if VERIFY in ph:
            out.append("support.json: phases list target_verify but there are no cases (the (phase, width, "
                       "q_per_req) triples a verify kernel supports)")
        return out
    cs = support["cases"]
    if not isinstance(cs, list):
        return [f"support.json: cases is {type(cs).__name__}"]
    seen = []
    for c in cs:
        ok = isinstance(c, dict) and set(c) == {"phase", "width", "q_per_req"} and c.get("phase") in PHASES \
            and all(isinstance(c.get(k), int) and not isinstance(c.get(k), bool) and c[k] >= 1
                    for k in ("width", "q_per_req")) \
            and c["width"] % c["q_per_req"] == 0 and (c["phase"] != DECODE or c["q_per_req"] == 1)
        if not ok:
            out.append(f"support.json: case {c!r} is not {{phase decode | target_verify, width T, q_per_req Q}} "
                       "(T a multiple of Q, decode Q 1)")
            continue
        if _case_key(c) in seen:
            out.append(f"support.json: case {c!r} listed twice")
        seen.append(_case_key(c))
    if not any(k[0] == VERIFY for k in seen) and not out:
        out.append("support.json: cases without a target_verify case (a decode-only handback has no cases key)")
    have = [p for p in PHASES if any(k[0] == p for k in seen)]
    if not out and ph and have != [p for p in PHASES if p in ph]:
        out.append(f"support.json: the phases of cases {have} are not phases {ph}")
    return out


# new: MKDRAFT-4 (cases_schema_problems of a drafter support.json)
def draft_cases_schema_problems(support):
    """A drafter support.json: ``cases`` required, each ``{"phase": draft_extend (Q >= 2, T = R x Q) |
    draft_decode (Q 1), "width", "q_per_req"}``, distinct, no decode / target_verify case or phase, and the phases
    of the cases exactly ``phases``."""
    ph = support.get("phases") if isinstance(support.get("phases"), list) else []
    out = [f"support.json: phase {p!r} in a drafter support.json (only {list(DRAFT_PHASES)}; the drafter is a "
           "separate task)" for p in ph if p not in DRAFT_PHASES]
    cs = support.get("cases")
    if not isinstance(cs, list) or not cs:
        return out + ["support.json: a drafter support.json needs its cases (the draft (phase, width, q_per_req) "
                      "triples)"]
    seen = []
    for c in cs:
        ok = isinstance(c, dict) and set(c) == {"phase", "width", "q_per_req"} and c.get("phase") in DRAFT_PHASES \
            and all(isinstance(c.get(k), int) and not isinstance(c.get(k), bool) and c[k] >= 1
                    for k in ("width", "q_per_req")) \
            and c["width"] % c["q_per_req"] == 0 \
            and (c["q_per_req"] == 1 if c["phase"] == DRAFT_DECODE else c["q_per_req"] >= 2)
        if not ok:
            out.append(f"support.json: case {c!r} is not {{phase draft_extend (Q >= 2) | draft_decode (Q 1), width "
                       "T, q_per_req Q}} (T a multiple of Q) in a drafter support.json")
            continue
        if _case_key(c) in seen:
            out.append(f"support.json: case {c!r} listed twice")
        seen.append(_case_key(c))
    have = [p for p in DRAFT_PHASES if any(k[0] == p for k in seen)]
    if not out and have != [p for p in DRAFT_PHASES if p in ph]:
        out.append(f"support.json: the phases of cases {have} are not phases {ph}")
    return out


# from: kernel_workflow/layer/scripts/handback.py:_binds_mk_cases:1749 @044c6464
def _binds_mk_cases(n):
    """The value node ``n`` binds to the name MK_CASES (``x = v`` / ``x: t = v``), ``False`` for ``x += v`` or a
    bare ``x: t`` / ``del`` / for / with / import / walrus binding of it, None when ``n`` does not bind it."""
    def named(t):
        return isinstance(t, ast.Name) and t.id == "MK_CASES"

    def in_target(t):
        return any(named(x) for x in ast.walk(t))
    if isinstance(n, ast.Assign) and any(in_target(t) for t in n.targets):
        return n.value if any(named(t) for t in n.targets) and len(n.targets) == 1 else False
    if isinstance(n, ast.AnnAssign) and named(n.target):
        return n.value if n.value is not None else False
    if isinstance(n, ast.AugAssign) and named(n.target):
        return False
    if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)) and in_target(n.target):
        return False
    if isinstance(n, (ast.With, ast.AsyncWith)) and any(i.optional_vars is not None and in_target(i.optional_vars)
                                                         for i in n.items):
        return False
    if isinstance(n, ast.NamedExpr) and named(n.target):
        return False
    if isinstance(n, ast.Delete) and any(in_target(t) for t in n.targets):
        return False
    if isinstance(n, (ast.Import, ast.ImportFrom)) and any((a.asname or a.name.split(".")[0]) == "MK_CASES"
                                                          for a in n.names):
        return False
    if isinstance(n, (ast.Global, ast.Nonlocal)) and "MK_CASES" in n.names:
        return False
    return None


# from: kernel_workflow/layer/scripts/handback.py:adapter_cases:1780 @044c6464
def adapter_cases(text):
    """The adapter's top-level ``MK_CASES`` literal (``((phase, T, Q), ...)``, the triples it hands to
    ``mk_runtime.step.admit``) as a list of triples, None when it has none; ValueError when it is not a literal of
    triples or not bound exactly once, as one top-level ``MK_CASES = <literal>`` / ``MK_CASES: <type> = <literal>``
    (C_review confirmed[7]: an annotated, augmented (``+=``), repeated, nested (if / try / function) or otherwise
    computed binding would hand the runtime triples this check never saw)."""
    tree = ast.parse(text)
    top = [n for n in tree.body if _binds_mk_cases(n) is not None]
    other = [n for n in ast.walk(tree) if n not in top and _binds_mk_cases(n) is not None]
    if not top and not other:
        return None
    if other or len(top) != 1 or _binds_mk_cases(top[0]) is False:
        lines = sorted({getattr(n, "lineno", 0) for n in top + other})
        raise ValueError(f"MK_CASES must be bound once, as one top-level `MK_CASES = <literal>` (bound at lines "
                         f"{lines}: an augmented / repeated / nested / computed binding is not checked)")
    try:
        v = ast.literal_eval(_binds_mk_cases(top[0]))
    except ValueError as exc:
        raise ValueError(f"MK_CASES is not a literal ({exc})")
    out = []
    for c in v if isinstance(v, (list, tuple)) else [v]:
        if not (isinstance(c, (list, tuple)) and len(c) == 3 and isinstance(c[0], str)
                and all(isinstance(x, int) and not isinstance(x, bool) for x in c[1:])):
            raise ValueError(f"MK_CASES entry {c!r} is not (phase, T, Q)")
        out.append((c[0], int(c[1]), int(c[2])))
    return out


# from: kernel_workflow/layer/scripts/handback.py:support_triples:1808 @044c6464
def support_triples(support):
    """The ``(phase, T, Q)`` a support.json supports: its ``cases``; without them (decode only) ``widths`` at Q 1."""
    if isinstance(support.get("cases"), list):
        return {_case_key(c) for c in support["cases"] if isinstance(c, dict)}
    if support.get("phases") == [DECODE]:
        return {(DECODE, int(w), 1) for w in support.get("widths") or [] if isinstance(w, int)}
    return set()


# from: kernel_workflow/layer/scripts/handback.py:adapter_cases_problems:1817 @044c6464
def adapter_cases_problems(handback, bind, support):
    """(problems, warnings): the adapter's ``MK_CASES`` (when it has one) must be within support.json (a triple the
    handback does not declare would run the kernel on a step nothing checked); a support.json with target_verify
    cases whose adapter has no ``MK_CASES`` is a warning (its verify calls run native: the adapter's own filter).
    Nothing for an adapter without MK_CASES and a decode-only support.json (every old handback)."""
    try:
        with open(os.path.join(handback, bind["file"])) as fh:
            got = adapter_cases(fh.read())
    except (OSError, SyntaxError):
        return [], []
    except ValueError as exc:
        return [f"adapter {bind['file']}: {exc}"], []
    if not isinstance(support, dict):
        return [], []
    if got is None:
        if support.get("cases"):
            return [], [f"adapter {bind['file']} has no MK_CASES: the support.json target_verify cases are not "
                        "admitted by it (mk_runtime.step; its verify calls run native)"]
        return [], []
    extra = sorted(set(got) - support_triples(support))
    if extra:
        return [f"adapter {bind['file']} MK_CASES {extra} are not in support.json (cases / decode widths)"], []
    return [], []


# from: kernel_workflow/layer/scripts/handback.py:_world_size_problems:1842 @044c6464
def _world_size_problems(support):
    """support.json ``required_gpu_count`` is the world size of its ``tp`` / ``ep`` (``world_size``): tp ==
    [required_gpu_count] while ep == [1]. Run by check after the schema holds, next to (not instead of) the freeze
    compare, so a wrong tp still reports ``support.json tp``."""
    g = support["required_gpu_count"]
    if support["tp"] != [g] or support["ep"] != [1]:
        return [f"support.json required_gpu_count {g} is not the world size: tp {support['tp']!r} must be [{g}] "
                f"with ep {support['ep']!r} == [1]"]
    return []


# ---------------------------------------------------------------------------------------------------------------
# new: MKHAND1 -- a support claim that nothing enforces is a FAIL. Before MKHAND1 the hand-back gate compared
# support.json with the freeze params only: six accepted hand-backs claimed "context > N -> native" and a layer set,
# and nothing at run time enforced either (T03 layer 2 of another attention kind admitted, T11 above 8192 silently
# wrong), and the declared bind did not reach the layers in the deployed framework (T15: the kernel never ran).
#   1. static (claims_static_problems): the adapter declares MK_CLAIMS (mk_runtime.claims) equal to support.json
#      (layers, max_context), num_hidden_layers == the target config's, a module-level ``mk_views``, an __init__
#      that calls ``bind_layer``; kernel_src carries the judge's own mk_runtime/claims.py and bind.py, and
#      mk_bind.json (mk.bind/1) for the meta's candidate_bind target / impl;
#   2. drive (claims_drive, CLAIMS_BOOT: a subprocess, the flat copy, framework stubbed on the CPU): the adapter's
#      own forward on an unclaimed layer, a layer outside the target prefix, a draft-indexed layer, a draft step, a
#      context above max_context and a capture whose deployment bound exceeds it must each run native (the base
#      class forward, same arguments, nothing else touched, the guard never reached); a claimed in-range decode
#      step must pass the claims (the drive is not vacuous); construction demotes exactly the unclaimed instances;
#   3. model build (model_build_problems): the framework's real model class, built on the meta device in the
#      framework env through the declared bind (knowledge/framework_views/<fw>_*/model_build.py, chosen by the
#      installed version), has exactly the claimed layers as the Mk class, and no draft-model layer is.
# ``layers`` (support_of): the frozen kind group narrowed by MK_CLAIMS layers (a subset only: never wider); every
# frozen index the adapter does not claim is refused ("layer N of the frozen group is not claimed ...").
# ---------------------------------------------------------------------------------------------------------------
CLAIMS_RUNTIME = ("claims.py", "bind.py", "step.py", "__init__.py", "opaque.py")   # kernel_src/mk_runtime/<f> == the judge's copy (MKCTX1: + opaque.py)
READER_FUNCS = ("context_of", "_ctx_entry", "max_model_len_of", "context_len_of", "_int", "_call", "_rows",
                "_row_width", "_no_spec")   # B-2 (a); MKCTX1: + every helper context_of calls (test_reader_funcs_cover_the_context_call_closure); MKCA4: + _no_spec (ca4 reader)
DEPLOY_ATTR = "_mk_deploy_max"    # every Mk instance: the deployment's maximum context (the model build compares)
CLAIMS_ATTR = "MK_CLAIMS"
VIEWS_FN = "mk_views"
LA_RUNTIME = os.path.join(LA, "runtime")
MODEL_BUILD_GLOB = os.path.join(LA, "knowledge", "framework_views", "*", "model_build.py")
MODEL_BUILD_TAG = "MK_MODEL_BUILD "
MODEL_BUILD_TIMEOUT = 1800
CLAIMS_DRIVE_TAG = "MK_CLAIMS_DRIVE "


# new: MKHAND1-3
def _la_runtime_mod(name):
    """The judge's own mk_runtime.<name> (imported from LA/runtime, never from a hand-back)."""
    import importlib
    if LA_RUNTIME not in sys.path:
        sys.path.insert(0, LA_RUNTIME)
    return importlib.import_module(f"mk_runtime.{name}")


# new: MKHAND1-3
def _top_literal(tree, name):
    """``(value, problem)`` of a top-level ``name = <literal>`` (the last assignment)."""
    val, prob = None, f"no top-level {name} literal"
    for n in tree.body:
        targets = n.targets if isinstance(n, ast.Assign) else ([n.target] if isinstance(n, ast.AnnAssign) else [])
        if any(isinstance(t, ast.Name) and t.id == name for t in targets) and getattr(n, "value", None) is not None:
            try:
                val, prob = ast.literal_eval(n.value), None
            except ValueError:
                val, prob = None, f"{name} is not a literal (ast.literal_eval)"
    return val, prob


# new: MKHAND1-3
def adapter_claims(path):
    """``(MK_CLAIMS or None, problem or None)`` of an adapter file (AST, nothing imported)."""
    try:
        with open(path) as fh:
            tree = ast.parse(fh.read())
    except (OSError, SyntaxError) as e:
        return None, f"{os.path.basename(path)} does not parse ({e})"
    return _top_literal(tree, CLAIMS_ATTR)


# new: MKHAND1-3
def target_num_hidden_layers(meta):
    """``(num_hidden_layers of the TARGET model config, problem)``: ``<meta.model_path>/config.json``
    (``text_config`` first for a multimodal wrapper)."""
    p = os.path.join(str(meta.get("model_path") or ""), "config.json")
    cfg = _json(p)
    if not isinstance(cfg, dict):
        return None, f"target config {p} unreadable"
    for c in (cfg.get("text_config"), cfg.get("language_config"), cfg):
        if isinstance(c, dict) and isinstance(c.get("num_hidden_layers"), int):
            return int(c["num_hidden_layers"]), None
    return None, f"target config {p} has no num_hidden_layers"


# new: MKHAND1-3
def claimed_layers(meta, ks):
    """``(layers, refusals)``: the frozen kind group (``meta.layer_indices``) narrowed by the adapter's MK_CLAIMS
    ``layers`` when it declares a subset (never wider: an index outside the group is dropped here and is a problem in
    claims_static_problems); one refusal per frozen index the adapter does not claim."""
    frozen = _ints(meta.get("layer_indices")) or [int(meta.get("representative_index") or 0)]
    bind = meta.get("candidate_bind") or {}
    path = os.path.join(ks, os.path.relpath(str(bind.get("file") or "kernel_src/mk_adapter.py"), "kernel_src")) \
        if ks else None
    claims, _ = adapter_claims(path) if path and os.path.isfile(path) else (None, None)
    want = claims.get("layers") if isinstance(claims, dict) else None
    if not isinstance(want, list) or not want or not all(isinstance(x, int) and not isinstance(x, bool) for x in want):
        return frozen, []
    keep = [i for i in frozen if i in set(want)]
    gone = [i for i in frozen if i not in set(want)]
    if not keep:
        return frozen, []
    return keep, ([{"what": f"layers {gone} of the frozen kind group (not claimed: native)",
                    "reason": "the adapter's MK_CLAIMS layers leave them out (the framework does not route them to the "
                              "kernel, e.g. the first layer has no deferred input); mk_runtime.claims refuses them",
                    "source": "adapter", "fallback": REFUSAL_FALLBACK}] if gone else [])


# new: MKHAND1-3
def claims_static_problems(handback, bind, support, meta, task=None):
    """MKHAND1 1 (section note): problems + warnings of the hand-back's run-time claim enforcement (no import)."""
    ks = os.path.join(handback, "kernel_src")
    P, W = [], []
    nothing = ("support.json claims layers {layers} and contexts <= {mc} (above: native) but nothing enforces them at "
               "run time")
    sup = support if isinstance(support, dict) else {}
    claims, prob = adapter_claims(os.path.join(handback, bind["file"]))
    if prob:
        P.append(nothing.format(layers=sup.get("layers"), mc=sup.get("max_context")) +
                 f": {bind['file']}: {prob} (mk_runtime.claims, MKHAND1)")
        return P, W
    C = _la_runtime_mod("claims")
    P += [f"{bind['file']}: {p}" for p in C.claims_problems(claims)]
    if not isinstance(claims, dict):
        return P, W
    if isinstance(sup.get("layers"), list) and sorted(claims.get("layers") or []) != sorted(sup["layers"]):
        P.append(f"{bind['file']} MK_CLAIMS layers {claims.get('layers')} != support.json layers {sup['layers']}")
    if claims.get("max_context") != sup.get("max_context"):
        P.append(f"{bind['file']} MK_CLAIMS max_context {claims.get('max_context')} != support.json max_context "
                 f"{sup.get('max_context')}")
    frozen = set(_ints(meta.get("layer_indices")) or [int(meta.get("representative_index") or 0)])
    extra = sorted(set(claims.get("layers") or []) - frozen)
    if extra:
        P.append(f"{bind['file']} MK_CLAIMS layers {extra} were never frozen (meta.layer_indices {sorted(frozen)})")
    nh, nprob = target_num_hidden_layers(meta)
    if nprob:
        P.append(f"MK_CLAIMS num_hidden_layers cannot be checked: {nprob}")
    elif claims.get("num_hidden_layers") != nh:
        P.append(f"{bind['file']} MK_CLAIMS num_hidden_layers {claims.get('num_hidden_layers')} != the target "
                 f"config's {nh}")
    ident = claims.get("identity") if isinstance(claims.get("identity"), dict) else {}
    if len((ident.get("ints") or []) + (ident.get("paths") or [])) < 2:
        W.append(f"{bind['file']} MK_CLAIMS identity has a single source: an index from more than one source is "
                 "safer where the framework has them")
    try:
        tree = ast.parse(open(os.path.join(handback, bind["file"])).read())
    except (OSError, SyntaxError):
        tree = ast.Module(body=[], type_ignores=[])
    if not any(isinstance(n, ast.FunctionDef) and n.name == VIEWS_FN for n in tree.body):
        P.append(f"{bind['file']} defines no module-level {VIEWS_FN}(layer, *args, **kwargs) -> (step view, context "
                 "view): the call's context is never read")
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == bind["impl_attr"]), None)
    init = next((n for n in (cls.body if cls else []) if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if init is None or not any(isinstance(c, ast.Call) and (_dotted(c.func) or "").endswith("bind_layer")
                               for c in ast.walk(init)):
        P.append(f"{bind['impl_attr']}.__init__ does not call mk_runtime.claims.bind_layer: an unclaimed / draft layer "
                 "built as the Mk class stays the Mk class")
    elif not (len(init.args.args) == 1 and init.args.vararg and init.args.kwarg and not init.args.kwonlyargs):
        P.append(f"{bind['impl_attr']}.__init__ must be (self, *args, **kwargs) (the base's signature passed through; "
                 "the constructor prefix / config are read with claims.ctor_arg)")
    if init is not None and not any(isinstance(n, ast.Attribute) and n.attr == DEPLOY_ATTR
                                    and isinstance(n.ctx, ast.Store) for n in ast.walk(init)):
        P.append(f"{bind['impl_attr']}.__init__ does not set self.{DEPLOY_ATTR} (the deployment's maximum context the "
                 "context view's ctx_bound comes from)")
    P += views_problems(tree, bind)
    P += reader_problems(ks, meta)
    pm = _phase_max_contexts(meta, task)
    mc = sup.get("max_context") if isinstance(sup.get("max_context"), int) else None
    want_bp = {p: pm[p] for p in sup.get("phases") or [] if p in pm and mc and 0 < pm[p] < mc}
    if (claims.get("max_context_by_phase") or {}) != want_bp:
        P.append(f"{bind['file']} MK_CLAIMS max_context_by_phase {claims.get('max_context_by_phase')} != the per-phase "
                 f"context refusals of support.json {want_bp} (\"<phase> context > N\" must be enforced too)")
    for f in CLAIMS_RUNTIME:
        mine, theirs = os.path.join(ks, "mk_runtime", f), os.path.join(LA_RUNTIME, "mk_runtime", f)
        if not os.path.isfile(mine):
            P.append(f"kernel_src/mk_runtime/{f} missing (MKHAND1 run-time claims)")
        elif _sha(mine) != _sha(theirs):
            P.append(f"kernel_src/mk_runtime/{f} is not the judge's runtime copy (sha {_sha(mine)[:12]} != "
                     f"{_sha(theirs)[:12]})")
    B = _la_runtime_mod("bind")
    spec = _json(os.path.join(ks, B.BIND_FILE))
    if spec is None:
        P.append(f"kernel_src/{B.BIND_FILE} missing: the declared bind (mk.bind/1: every site that holds the stock "
                 "layer class, fail closed) is required")
    else:
        P += [f"kernel_src/{p}" if p.startswith(B.BIND_FILE) else p for p in B.spec_problems(spec)]
        if isinstance(spec, dict):
            if spec.get("target") != bind.get("target"):
                P.append(f"kernel_src/{B.BIND_FILE} target {spec.get('target')} != candidate_bind.target "
                         f"{bind.get('target')}")
            want = f"{bind.get('impl_module') or os.path.splitext(os.path.basename(bind['file']))[0]}:{bind['impl_attr']}"
            if spec.get("impl") != want:
                P.append(f"kernel_src/{B.BIND_FILE} impl {spec.get('impl')} != candidate_bind {want}")
    return P, W


# new: MKHAND1-6 (review B-2)
def views_problems(tree, bind):
    """Review B-2: ``mk_views`` must hand the claims what the reader read -- it calls ``context_of`` with
    ``layer.<DEPLOY_ATTR>`` as the bound, and no ``"ctx"`` / ``"ctx_bound"`` value anywhere in the adapter is anything
    but None (an adapter cannot make up a context)."""
    P = []
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == VIEWS_FN), None)
    if fn is not None:
        calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and (_dotted(c.func) or "").split(".")[-1]
                 == "context_of"]
        if not calls:
            P.append(f"{bind['file']} {VIEWS_FN} does not call the reader's context_of")
        elif not all(len(c.args) >= 2 and isinstance(c.args[1], ast.Attribute) and c.args[1].attr == DEPLOY_ATTR
                     for c in calls):
            P.append(f"{bind['file']} {VIEWS_FN}: context_of(<batch>, layer.{DEPLOY_ATTR}) is the only allowed form")
    for d in ast.walk(tree):
        if isinstance(d, ast.Dict):
            for k, v in zip(d.keys, d.values):
                if isinstance(k, ast.Constant) and k.value in ("ctx", "ctx_bound") and not (
                        isinstance(v, ast.Constant) and v.value is None):
                    P.append(f"{bind['file']}:{d.lineno}: a {k.value!r} value made up in the adapter (only the reader's "
                             "context_of may produce one; None for an unreadable call)")
    return P


# new: MKHAND1-6 (review B-2)
def reference_reader(fw):
    """The version-labelled reader the frozen framework's model-build recipe names (``READER`` in the recipe, else
    ``step_view.py`` next to it), or None."""
    r = model_build_recipe(fw)
    if r is None:
        return None
    src = open(r).read()
    m = re.search(r'^READER = "([^"]+)"', src, re.M)
    p = os.path.normpath(os.path.join(os.path.dirname(r), m.group(1))) if m else \
        os.path.join(os.path.dirname(r), "step_view.py")
    return p if os.path.isfile(p) else None


# new: MKHAND1-6 (review B-2)
def reader_problems(ks, meta):
    """Review B-2 (a): ``kernel_src/mk_step_view.py``'s context functions are the reference reader's, AST for AST."""
    ref = reference_reader(meta.get("framework"))
    if ref is None:
        return [f"no reference step view reader for {(meta.get('framework') or {}).get('name')} "
                f"{(meta.get('framework') or {}).get('version')} (knowledge/framework_views): the context reader "
                "cannot be checked"]
    mine = os.path.join(ks, "mk_step_view.py")
    try:
        a = {n.name: ast.dump(n) for n in ast.parse(open(mine).read()).body if isinstance(n, ast.FunctionDef)}
    except (OSError, SyntaxError) as e:
        return [f"kernel_src/mk_step_view.py unreadable ({e})"]
    b = {n.name: ast.dump(n) for n in ast.parse(open(ref).read()).body if isinstance(n, ast.FunctionDef)}
    bad = [f for f in READER_FUNCS if f in b and a.get(f) != b[f]]
    # review MINOR-4 (MKCA4): a compared name bound again at module level (assignment, import, class, a second def)
    # replaces the checked function at run time
    seen, rebound = set(), set()
    for n in ast.parse(open(mine).read()).body:
        names = []
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [n.name]
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                names += [x.id for x in ast.walk(t) if isinstance(x, ast.Name)]
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [(x.asname or x.name).split(".")[0] for x in n.names]
        elif not isinstance(n, ast.Expr):
            names = [x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)]
        for nm in names:
            if nm in READER_FUNCS and (nm in seen or not isinstance(n, ast.FunctionDef)):
                rebound.add(nm)
            seen.add(nm)
    bad += sorted(rebound - set(bad))
    if "context_of" not in b:
        return [f"reference reader {ref} has no context_of"]
    return [f"kernel_src/mk_step_view.py {f} is not the reference reader's ({os.path.relpath(ref, LA)})" for f in bad]


CLAIMS_BOOT = FLAT_BOOT.split("res = {\"stubbed\"")[0] + r'''
import inspect
# the drive checks the adapter's claim wiring, not the framework: the framework / torch roots are ALWAYS stubbed (in the
# framework env too: importing it would query the GPU), so the base class is a stand-in whose forward is recorded
if cfg.get("force_stubs"):
    stubbed = sorted(r for r in cfg["stub_roots"] if r not in local)
    for _n in [n for n in list(sys.modules) if n.split(".")[0] in stubbed]:
        del sys.modules[_n]
    if not any(isinstance(f, _Stubs) for f in sys.meta_path):
        sys.meta_path.insert(0, _Stubs())
res = {"stubbed": stubbed, "cases": {}, "error": None}


class _Touched(Exception):
    pass


class Poison:
    """A forward argument nothing may read before the claims decided (any use raises and is recorded)."""
    def __init__(self, i):
        object.__setattr__(self, "_i", i)

    def __getattribute__(self, name):
        if name == "_i":
            return object.__getattribute__(self, name)
        TOUCHED.append((object.__getattribute__(self, "_i"), name))
        raise _Touched(name)

    def __setattr__(self, name, value):
        TOUCHED.append((object.__getattribute__(self, "_i"), "set " + name))
        raise _Touched(name)

    def __bool__(self):
        TOUCHED.append((object.__getattribute__(self, "_i"), "bool"))
        raise _Touched("bool")

    def __len__(self):
        TOUCHED.append((object.__getattribute__(self, "_i"), "len"))
        raise _Touched("len")

    def __iter__(self):
        TOUCHED.append((object.__getattribute__(self, "_i"), "iter"))
        raise _Touched("iter")


class NS:
    pass


TOUCHED = []
try:
    spec = importlib.util.spec_from_file_location(cfg["name"], cfg["adapter"])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[cfg["name"]] = mod
    spec.loader.exec_module(mod)
    if flat not in sys.path:
        sys.path.insert(0, flat)
    Mk = getattr(mod, cfg["impl_attr"])
    Base = Mk.__bases__[0]
    CL = getattr(mod, "MK_CLAIMS")
    cases = getattr(mod, "MK_CASES", None) or (("decode", 1, 1),)
    claims = importlib.import_module("mk_runtime.claims")
    try:
        guard = importlib.import_module("mk_runtime.guard")
    except ImportError:         # a kernel_src without the guard (warned elsewhere): a stand-in that records the reach
        guard = types.ModuleType("mk_runtime.guard")
        sys.modules["mk_runtime.guard"] = guard
        setattr(sys.modules["mk_runtime"], "guard", guard)
    REC = {}
    NATIVE_OUT = object()

    def native(self, *a, **k):
        REC["native"] = REC.get("native", 0) + 1
        REC["native_args"] = (a, k)
        return NATIVE_OUT

    def g_admit(*a, **k):
        REC["guard"] = REC.get("guard", 0) + 1
        return False

    def g_call(*a, **k):
        REC["guard"] = REC.get("guard", 0) + 1
        raise _Touched("guard.call")

    orig_admit = claims.admit

    def c_admit(*a, **k):
        REC["claims_calls"] = REC.get("claims_calls", 0) + 1
        r = orig_admit(*a, **k)
        REC["claims_ok"] = bool(r[0])
        REC["claims_why"] = r[1]
        return r
    Base.forward = native
    guard.admit, guard.call, claims.admit = g_admit, g_call, c_admit
    try:
        import torch
        is_mod = isinstance(Mk, type) and issubclass(Mk, torch.nn.Module)
    except Exception:
        torch, is_mod = None, False

    def put(obj, chain, value):
        parts = chain.split(".")
        for p in parts[:-1]:
            nxt = obj.__dict__.get(p) if hasattr(obj, "__dict__") else None
            if nxt is None:
                nxt = NS()
                obj.__dict__[p] = nxt
            obj = nxt
        obj.__dict__[parts[-1]] = value

    def ident(obj, idx, path):
        for c in (CL.get("identity") or {}).get("ints") or []:
            put(obj, c, idx)
        for c in (CL.get("identity") or {}).get("paths") or []:
            put(obj, c, path)

    def instance(idx, path):
        o = object.__new__(Mk)
        if is_mod:
            torch.nn.Module.__init__(o)
        ident(o, idx, path)
        return o

    nreq = [p for p in list(inspect.signature(Mk.forward).parameters.values())[1:]
            if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]

    def drive(name, idx, path, view, cv, capture=False):
        REC.clear()
        del TOUCHED[:]
        calls = []

        def views(layer, *a, **k):
            calls.append(1)
            return view, cv
        mod.mk_views = views
        claims.capturing = (lambda: capture)
        claims._LOUD.clear()
        o = instance(idx, path)
        args = [Poison(i) for i in range(len(nreq))]
        out, err = None, None
        try:
            out = Mk.forward(o, *args)
        except _Touched as e:
            err = f"touched: {e}"
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:300]}"
        na = REC.get("native_args")
        res["cases"][name] = {
            "native": REC.get("native", 0), "out_is_native": out is NATIVE_OUT,
            "args_same": bool(na) and {id(a) for a in args} <= {id(v) for v in list(na[0]) + list(na[1].values())},
            "guard": REC.get("guard", 0), "views": len(calls), "touched": [list(t) for t in TOUCHED][:5],
            "claims_calls": REC.get("claims_calls", 0), "claims_ok": REC.get("claims_ok"),
            "why": REC.get("claims_why"), "error": err}

    def built(name, idx, path):
        def init(self, *a, prefix=None, **k):
            if is_mod:
                torch.nn.Module.__init__(self)
            ident(self, idx, path)
        saved = Base.__dict__.get("__init__")
        Base.__init__ = init
        try:
            o = Mk(prefix=path)
            res["cases"][name] = {"class": "mk" if type(o) is Mk else ("base" if type(o) is Base else type(o).__name__),
                                  "error": None}
        except Exception as e:
            res["cases"][name] = {"class": None, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        finally:
            if saved is None:
                del Base.__init__
            else:
                Base.__init__ = saved

    L, mc, nh, pre = sorted(CL["layers"]), int(CL["max_context"]), int(CL["num_hidden_layers"]), CL["layer_prefix"]
    # MKINT1 (review M2): the drive's steps come from the adapter's own cases: the smallest case of EVERY frozen phase
    # (decode, target_verify), each phase driven through every case below (names of a later phase get "@<phase>");
    # a case list the runtime refuses (e.g. drafter phases) raises here -> the drive fails (fail closed)
    first = {}
    for t in sorted(importlib.import_module("mk_runtime.step").cases_of(cases)):
        first.setdefault(t[0], t)
    order = [p for p in ("decode", "target_verify") if p in first]
    if not order:
        raise ValueError(f"no decode / target_verify case in {cases!r}")
    res["phases"] = [list(first[p]) for p in order]
    un = next((i for i in range(nh) if i not in set(L)), None)
    other = ("draft." if not pre.startswith("draft.") else "other.") + pre
    c0 = L[0]

    def cv(ctx, bound):
        return {"ctx": ctx, "ctx_bound": bound, "problem": None, "source": "drive"}
    for i, ph in enumerate(order):
        _p, _T, _Q = first[ph]
        sx = "" if i == 0 else "@" + ph

        def dv(draft=None, _p=_p, _T=_T, _Q=_Q):
            return {"mode": _p, "T": _T, "R": _T // _Q, "Q": _Q, "problem": draft, "draft": draft, "topk": 1,
                    "ragged": False, "source": "drive"}
        if un is not None:
            drive("unclaimed_layer" + sx, un, f"{pre}{un}", dv(), cv(1, mc))
        drive("other_prefix_layer" + sx, c0, f"{other}{c0}", dv(), cv(1, mc))
        drive("draft_index_layer" + sx, nh, f"{pre}{nh}", dv(), cv(1, mc))
        drive("draft_step" + sx, c0, f"{pre}{c0}", dv("draft decode step (drive)"), cv(1, mc))
        drive("context_above" + sx, c0, f"{pre}{c0}", dv(), cv(mc + 1, mc))
        drive("capture_bound_above" + sx, c0, f"{pre}{c0}", dv(), cv(1, 4 * mc), capture=True)
        drive("claimed_in_range" + sx, c0, f"{pre}{c0}", dv(), cv(mc, mc))
        drive("claimed_capture_in_bound" + sx, c0, f"{pre}{c0}", dv(), cv(1, mc), capture=True)
    if un is not None:
        built("built_unclaimed", un, f"{pre}{un}")
    built("built_claimed", c0, f"{pre}{c0}")
    built("built_other_prefix", c0, f"{other}{c0}")
except BaseException as e:
    import traceback
    res["error"] = f"{type(e).__name__}: {str(e)[:400]} | {traceback.format_exc()[-600:]}"
print("MK_CLAIMS_DRIVE " + json.dumps(res))
'''

CLAIMS_REFUSE_CASES = ("unclaimed_layer", "other_prefix_layer", "draft_index_layer", "draft_step", "context_above",
                       "capture_bound_above")
CLAIMS_NO_VIEW_CASES = ("unclaimed_layer", "other_prefix_layer", "draft_index_layer")
CLAIMS_PASS_CASES = ("claimed_in_range", "claimed_capture_in_bound")
CLAIMS_DRIVE_WHAT = {"unclaimed_layer": "a layer not in support.json layers",
                     "other_prefix_layer": "a layer outside the target model's layer prefix (a draft model's layer)",
                     "draft_index_layer": "a layer indexed num_hidden_layers (an MTP / NextN layer)",
                     "draft_step": "a draft-model decode step", "context_above": "a context above max_context",
                     "capture_bound_above": "a graph capture whose deployment bound exceeds max_context",
                     "claimed_in_range": "a claimed layer, decode, context == max_context",
                     "claimed_capture_in_bound": "a claimed layer under capture within the bound"}


# new: MKHAND1-3 (+ MKINT1 review M2: every frozen phase)
def claims_drive(handback, bind, stubs=True, timeout=600):
    """MKHAND1 2 (section note): ``{problems, warnings, record}`` of the drive (a subprocess on the flat copy)."""
    import tempfile
    out = {"problems": [], "warnings": [], "record": None}
    src = os.path.join(handback, "kernel_src")
    tmp = tempfile.mkdtemp(prefix="mk_claims_drive_")
    try:
        flat, cwd = os.path.join(tmp, "deliv"), os.path.join(tmp, "cwd")
        shutil.copytree(src, flat, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        os.makedirs(cwd)
        local = sorted({f[:-3] for f in os.listdir(flat) if f.endswith(".py")}
                       | {f for f in os.listdir(flat) if os.path.isfile(os.path.join(flat, f, "__init__.py"))})
        name = str(bind.get("impl_module") or os.path.splitext(os.path.basename(bind["file"]))[0])
        target_root = str(bind.get("target") or "").partition(":")[0].split(".")[0]
        cfg = {"flat": flat, "local": local, "name": name, "impl_attr": bind["impl_attr"],
               "adapter": os.path.join(flat, os.path.relpath(bind["file"], "kernel_src")), "stubs": bool(stubs),
               "stub_roots": sorted(set(FLAT_STUB_ROOTS) | ({target_root} if target_root else set())), "roots": [],
               "force_stubs": True}
        env = {k: v for k, v in os.environ.items() if k not in ("MK_TASK_DIR", "MK_GUARD_STRICT")}
        env.update(PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
        try:
            p = subprocess.run([sys.executable, "-B", "-c", CLAIMS_BOOT, json.dumps(cfg)], cwd=cwd, env=env,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            out["problems"].append(f"claims drive: timed out after {timeout} s")
            return out
        line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith(CLAIMS_DRIVE_TAG)), None)
        if line is None:
            out["problems"].append(f"claims drive: no result (exit {p.returncode}): {(p.stdout + p.stderr)[-400:]}")
            return out
        r = json.loads(line[len(CLAIMS_DRIVE_TAG):])
        out["record"] = r
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out["problems"] += claims_drive_problems(r)
    return out


# new: MKHAND1-3 (+ MKINT1 review M2)
def claims_drive_problems(r):
    """The drive's verdict (``CLAIMS_DRIVE_WHAT``): refusals native and untouched, the claimed cases admitted."""
    P = []
    if r.get("error"):
        return [f"claims drive: the adapter could not be driven ({r['error'][:300]})"]
    cs = r.get("cases") or {}
    # MKINT1 (review M2): every driven phase (r["phases"]; the first phase's cases carry no suffix)
    sfx = [""] + ["@" + str(p[0]) for p in (r.get("phases") or [])[1:]]
    for c, base in ((b + s, b) for s in sfx for b in CLAIMS_REFUSE_CASES):
        x = cs.get(c)
        if x is None:
            if base != "unclaimed_layer":
                P.append(f"claims drive: case {c} did not run")
            continue
        bad = []
        if x.get("error"):
            bad.append(x["error"])
        if not (x.get("native") == 1 and x.get("out_is_native") and x.get("args_same")):
            bad.append("the native forward was not run with the call's own arguments")
        if x.get("guard"):
            bad.append("mk_runtime.guard was reached")
        if x.get("touched"):
            bad.append(f"forward arguments were read before the claims decided ({x['touched'][:2]})")
        if x.get("claims_calls") != 1:
            bad.append(f"mk_runtime.claims.admit called {x.get('claims_calls')} times (once, first)")
        elif x.get("claims_ok"):
            bad.append("the claims admitted it")
        if base in CLAIMS_NO_VIEW_CASES and x.get("views"):
            bad.append("the step / context views were read for a layer the identity refuses")
        if bad:
            P.append(f"claims drive: {CLAIMS_DRIVE_WHAT[base]}{c[len(base):]} must run native: {'; '.join(bad)}")
    for c, base in ((b + s, b) for s in sfx for b in CLAIMS_PASS_CASES):
        x = cs.get(c) or {}
        if x.get("claims_calls") != 1 or not x.get("claims_ok"):
            P.append(f"claims drive: {CLAIMS_DRIVE_WHAT[base]}{c[len(base):]} was not admitted by mk_runtime.claims "
                     f"({x.get('why') or x.get('error')}): the drive proves nothing / the claim is not reachable")
    for c, want in (("built_claimed", "mk"), ("built_unclaimed", "base"), ("built_other_prefix", "base")):
        x = cs.get(c)
        if x is None and c == "built_unclaimed":
            continue
        if x is None or x.get("class") != want:
            P.append(f"claims drive: construction of {c.split('_', 1)[1].replace('_', ' ')} layer gave "
                     f"{(x or {}).get('class') or (x or {}).get('error')}, not the {want} class "
                     "(mk_runtime.claims.bind_layer in __init__)")
    return P


# new: MKHAND1-4
def model_build_recipe(fw):
    """The ``knowledge/framework_views/*/model_build.py`` whose ``matches(name, version)`` is True for the frozen
    framework stamp ``fw`` (None when none / several)."""
    import importlib.util
    hits = []
    for p in sorted(glob.glob(MODEL_BUILD_GLOB)):
        try:
            spec = importlib.util.spec_from_file_location(f"_mk_model_build_{len(hits)}", p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            if m.matches(str((fw or {}).get("name")), str((fw or {}).get("version"))):
                hits.append(p)
        except Exception:  # noqa: BLE001 -- a recipe that cannot even say what it matches matches nothing
            continue
    return hits[0] if len(hits) == 1 else None


# new: MKHAND1-4
def run_model_build(handback, meta, timeout=MODEL_BUILD_TIMEOUT):
    """The recipe's JSON for the hand-back (a subprocess in THIS env with every GPU hidden), or ``{"error"}``."""
    recipe = model_build_recipe(meta.get("framework"))
    if recipe is None:
        return {"error": f"no knowledge/framework_views/*/model_build.py matches {meta.get('framework', {}).get('name')} "
                         f"{meta.get('framework', {}).get('version')}"}
    bind = meta["candidate_bind"]
    impl = f"{bind.get('impl_module') or os.path.splitext(os.path.basename(bind['file']))[0]}:{bind['impl_attr']}"
    reg = meta.get("regime") if isinstance(meta.get("regime"), dict) else {}
    flags = reg.get("serve_flags") or []
    flags = flags.split() if isinstance(flags, str) else [str(x) for x in flags]
    cmd = [sys.executable, "-B", recipe, "--model", str(meta.get("model_path")), "--ks",
           os.path.join(handback, "kernel_src"), "--target", bind["target"], "--impl", impl,
           "--serve-flags", json.dumps(flags), "--draft",
           "--judged-engine", json.dumps(reg.get("engine"))]        # MKCA4: the harness engine (engine_mode_problems)
    env = {k: v for k, v in os.environ.items() if k not in ("MK_TASK_DIR",)}
    env.update({str(k): str(v) for k, v in (reg.get("env") or {}).items()})        # the frozen regime env
    env.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=tempfile_dir())
    except subprocess.TimeoutExpired:
        return {"error": f"model build timed out after {timeout} s", "recipe": recipe}
    line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith(MODEL_BUILD_TAG)), None)
    if line is None:
        return {"error": f"model build gave no result (exit {p.returncode}): {(p.stdout + p.stderr)[-600:]}",
                "recipe": recipe}
    r = json.loads(line[len(MODEL_BUILD_TAG):])
    r["recipe"] = recipe
    return r


# new: MKHAND1-4
def tempfile_dir():
    import tempfile
    return tempfile.gettempdir()


# new: MKHAND1-6 (review m-4)
def model_build_warnings(build, support):
    """Review m-4: the frozen serve flags' maximum context already exceeds max_context: graphs capture native."""
    dm_ = (build or {}).get("deploy_max") if isinstance(build, dict) else None
    mc = (support or {}).get("max_context") if isinstance(support, dict) else None
    W = []
    if isinstance(dm_, int) and isinstance(mc, int) and dm_ - 1 > mc:
        W.append(f"with the frozen serve flags the maximum context is {dm_} > max_context {mc} + 1: every CUDA graph / "
                 "compiled trace captures the NATIVE layer ([mk_claims] REFUSED graph capture at start-up); the kernel "
                 f"runs only on eager decode steps -- serve with a maximum model length <= {mc + 1} to run it in graphs")
    rw = (build or {}).get("verify_row_width") if isinstance(build, dict) else None
    spec = str(build.get("speculative_algorithm", "?")).upper() if isinstance(build, dict) else "?"   # absent: warn
    if (isinstance(rw, int) and isinstance(mc, int) and rw > mc        # MKCA4: the speculative steps' bound (ca4 reader)
            and spec not in ("NONE", "")):                             # review MINOR-2: no spec -> context_len - 1
        W.append(f"with the frozen serve flags the req_to_token row width {rw} > max_context {mc}: with speculative "
                 "decoding every verify graph (and every decode graph of the ca4 reader) captures the NATIVE layer; "
                 f"set --context-length so that the row width (context length + the spec headroom) is <= {mc}")
    return W


# new: MKHAND1-4
def model_build_problems(build, support):
    """MKHAND1 3 (section note): the built target model has exactly the claimed layers as the Mk class (each one
    admitted by its identity), every layer index once; no draft-model layer is the Mk class."""
    if not isinstance(build, dict) or build.get("error"):
        return [f"model build: {(build or {}).get('error') if isinstance(build, dict) else build} -- the declared bind's "
                "reach (exactly the claimed layers become the Mk class) is not shown"]
    P = []
    layers = build.get("layers") or []
    if not layers:
        return ["model build: the built model has no decoder layer of the target class"]
    want = sorted(_ints((support or {}).get("layers")))
    mk = sorted(x["index"] for x in layers if x.get("is_impl"))
    if mk != want:
        P.append(f"model build ({build.get('model_class')}): the Mk class holds layers {mk[:12]}"
                 f"{'...' if len(mk) > 12 else ''} ({len(mk)}), support.json claims {want[:12]}"
                 f"{'...' if len(want) > 12 else ''} ({len(want)}): the declared bind does not route exactly the "
                 "claimed layers to the kernel")
    bad = [x for x in layers if x.get("is_impl") and x.get("decision") is not None and not x["decision"][0]]
    if bad:
        P.append(f"model build: Mk layers refused by their own identity: {[x.get('path') for x in bad][:4]}")
    wrong = [x.get("path") for x in layers if x.get("is_impl") and x.get("decision") is not None
             and len(x["decision"]) > 2 and x["decision"][2] != x.get("index")]
    if wrong:       # review m-9: an identity source that names another index than the module path
        P.append(f"model build: Mk layers whose identity index is not their module path's: {wrong[:4]}")
    idx = [x.get("index") for x in layers]
    if None in idx or len(set(idx)) != len(idx):
        P.append(f"model build: decoder layer indices unknown or repeated: {idx[:12]}")
    nh = build.get("num_hidden_layers")
    if isinstance(nh, int) and any(isinstance(i, int) and i >= nh for i in idx):    # review m-8: a subset is fine
        P.append(f"model build: target-class layer indices beyond config num_hidden_layers {nh}: "
                 f"{sorted(i for i in idx if isinstance(i, int) and i >= nh)[:4]}")
    dm_ = build.get("deploy_max")
    if any(x.get("is_impl") for x in layers):    # review B-2 (c): the bound each Mk layer reads is the server's
        off = [(x.get("path"), x.get("deploy_max")) for x in layers if x.get("is_impl")
               and (not isinstance(dm_, int) or x.get("deploy_max") != dm_)]
        if off:
            P.append(f"model build: Mk layers' {DEPLOY_ATTR} {off[:3]} != the deployment's maximum context {dm_}: "
                     "a wrong bound would let a captured graph replay the kernel above max_context")
    dr = build.get("draft")
    if isinstance(dr, dict) and dr.get("layers"):
        dm = [x.get("path") for x in dr["layers"] if x.get("is_impl")
              or (x.get("is_mk") and (x.get("decision") or [True])[0])]    # derived from Mk: refused by identity?
        if dm:
            P.append(f"model build: draft model ({dr.get('model_class')}) layers are the Mk class: {dm[:4]}")
    elif isinstance(dr, dict) and dr.get("error"):
        P.append(f"model build: the draft model could not be built ({dr['error'][:200]}): a draft layer's class is "
                 "not shown")
    return P


# new: MKCA4 (MKFIX7: the leg exists -- deployed_leg.py -- and runs only in check --gpu)
DEPLOYED_MODE_LEG = ("deployed-mode leg not run: it runs only in check --gpu (verify final): it serves the hand-back "
                     "under the frozen serve flags + env (the deployed compilation config) and must show, per claimed "
                     "layer per rank, one kernel launch per call in python-run forwards, captured and replayed decode "
                     "graphs at >= 2 widths, [mk_guard] engaged, mk::layer_call in the splitting ops, bound to this "
                     "kernel_src sha, with its two controls failing")
DEPLOYED_LEG_NOT_RUN_GPU = ("deployed-mode leg not run: the other GPU legs of check --gpu failed (the leg runs after "
                            "them)")


# new: MKCA4 (MKFIX7: the GPU leg, judge/deployed_leg.py)
def deployed_mode_leg(handback, build, *, gpu=False, meta=None, support=None, work=None, gpu_ids="", expected=None,
                      gated=None, rewrite=None, serve=None):
    """The GPU leg that shows the kernel runs per call in a deployed engine mode the gates did not judge in
    (``engine_mode_problems``): ``deployed_leg.run`` (module doc there: a real server under the frozen serve flags /
    env, raw census counts re-derived, sha binding, controls that must fail). Without ``gpu`` (no check --gpu) it never
    runs: ``{"problems": [DEPLOYED_MODE_LEG], "evidence": None}`` -- a mode mismatch then always fails (fail closed).
    ``expected``: the delivered kernel_src sha the CPU part validated (bound to ut_result / the accepting verdict),
    which the hand-back must keep from the leg's start to its end (MKFIX7 review M2); ``gated`` / ``rewrite``: recorded.
    ``serve``: the server leg stand-in (tests)."""
    if not gpu:
        return {"problems": [DEPLOYED_MODE_LEG], "evidence": None}
    import deployed_leg as DL
    if not work:
        return {"problems": ["deployed-mode leg: no work dir"], "evidence": None}
    try:
        return DL.run(handback, meta or {}, support or {}, build, work, gpu_ids, expected_sha=expected,
                      gated_sha=gated, rewrite=rewrite, serve=serve)
    except Exception as e:  # noqa: BLE001 -- fail closed: a leg that cannot run shows nothing
        return {"problems": [f"deployed-mode leg could not run ({type(e).__name__}: {e})"], "evidence": None}


# new: MKCA4
def _mode_side(em, side):
    rec = em.get(side) if isinstance(em, dict) else None
    c = rec.get("compiled") if isinstance(rec, dict) else None
    return rec if isinstance(rec, dict) else {}, (c if isinstance(c, bool) else None)


# new: MKCA4
def engine_mode_problems(build, handback=None, leg=None):
    """MKCA4: the engine mode the gates judged the kernel in == the deployed one. Mode = does the adapter's python run
    per call: False when the deployment torch.compiles a module at or above the layer (Dynamo traces the adapter once;
    T16: Qwen3_5Model @support_torch_compile, 0 guard decisions in the real server). Plain CUDA-graph capture is not
    a mode: the layer harness captures its own graphs (direct_gate census, DG-8, fails a step that was not captured).
    Both sides come from the model-build recipe (``build["engine_mode"]``, the framework's own config resolution:
    judged = ``meta.regime.engine``, deployed = ``meta.regime.serve_flags`` + the built model). Fail closed: a side
    missing / unreadable / not a bool is a problem; a compiling judged engine is a problem (the harness calls the layer
    itself, ``fw_vllm.runtime`` forces enforce_eager / -O0: no gate leg ran it inside a compiled model); judged eager vs
    deployed compiled is a problem unless ``leg`` (default ``deployed_mode_leg``) shows the kernel runs there."""
    if not isinstance(build, dict) or build.get("error"):
        why = build.get("error") if isinstance(build, dict) else build
        return [f"engine mode: unknown -- the model build failed ({str(why)[:200]}): whether the deployment compiles "
                "the layer is not shown"]
    em = build.get("engine_mode")
    if not isinstance(em, dict):
        return ["engine mode: the model build reports no engine mode (judged / deployed): whether the deployment "
                "compiles the layer is not shown (fail closed)"]
    jr, j = _mode_side(em, "judged")
    dr, d = _mode_side(em, "deployed")
    P = []
    if j is None:
        P.append(f"engine mode: the judged engine mode is unknown (meta.regime.engine: "
                 f"{json.dumps(jr, sort_keys=True, default=str)[:300]}) (fail closed)")
    elif j:
        P.append(f"engine mode: the judged engine compiles ({jr.get('compilation_mode') or jr.get('source')}) but the "
                 "layer harness calls the layer itself, never inside a compiled model: no gate leg judged the kernel "
                 "compiled")
    if d is None:
        P.append(f"engine mode: the deployed engine mode is unknown (meta.regime.serve_flags: "
                 f"{json.dumps(dr, sort_keys=True, default=str)[:300]}) (fail closed)")
    if j is False and d is True:
        by = [x.get("cls") or x.get("path") for x in dr.get("traced_by") or [] if isinstance(x, dict)]
        how = (f"whole model torch.compile ({dr.get('compilation_mode')})" if dr.get("whole_model_compile") is True
               else f"traced by {by[:3]}")
        r = (leg or deployed_mode_leg)(handback, build)
        lp = r.get("problems") if isinstance(r, dict) else ["the deployed-mode leg gave no result"]
        if lp or not (isinstance(r, dict) and r.get("evidence")):
            P.append(f"engine mode: the gates judged the kernel with the layer's python run per call (judged: "
                     f"{jr.get('compilation_mode') or jr.get('source')}), the deployment compiles it -- {how}; "
                     f"compilation {dr.get('compilation_mode')}, cudagraph {dr.get('cudagraph_mode')}, mk::layer_call "
                     f"split {dr.get('opaque_op_split')}: Dynamo traces the adapter once and the server never runs "
                     f"its admission again, so the kernel is not shown to run there: {'; '.join(lp or ['no evidence'])}")
    return P


# from: kernel_workflow/layer/scripts/handback.py:check:1853 @044c6464 cut: lm_form; contract_dir -> the locked contract dir argument; CS.load_refusals -> contract_finish.load_refusals; the named-gate re-read of ut_result.json (:1904-1934) -> the accepting verdict binding (bound_problems); gpu / work / fallback_tol args -> verify_final; + MKDRAFT-4 a drafter task's declaration (phase_problems)
def check(handback, task, gpu=False, work=None, fallback_tol=FALLBACK_TOL, *, contract, accepting, accepting_sha,
          meta_patch=None, gpu_ids="", build=None, drive=None, deployed_leg=None):
    handback, task = os.path.abspath(handback), os.path.abspath(task)
    meta, kind, bind = _layer(task)
    res = {"ok": False, "handback": handback, "task": task, "problems": [], "warnings": [], "refusals_added": [],
           "gpu": None}
    P = res["problems"]
    gated_sha, b, pending = None, None, []      # MKFIX7: the deployed-mode leg (deferred to the GPU part)
    delivered_sha, rewrite = None, False        # MKFIX7 review M2: the tree the CPU part validated (``now``)
    missing = [f for f in ("kernel_src",) + FILES + (MANIFEST,) if not os.path.exists(os.path.join(handback, f))]
    if missing:
        P.append(f"missing {missing}")
    man = _json(os.path.join(handback, MANIFEST))
    if os.path.exists(os.path.join(handback, MANIFEST)) and not (isinstance(man, dict) and man.get("schema") == HANDBACK_SCHEMA):
        P.append(f"{MANIFEST}: not a {HANDBACK_SCHEMA} manifest")
        man = None
    man = man or {}
    if man:     # dev_sync review: the A3 regime view is re-derived, never trusted from the manifest
        P += regime_problems(task, meta) + regime_view_problems(man, task, meta)
    # every file's sha256 as packed
    have = set(_files(handback)) - {MANIFEST} if os.path.isdir(handback) else set()
    if man:
        recorded = man.get("files") or {}
        changed = sorted(r for r in recorded if r in have and _sha(os.path.join(handback, r)) != recorded[r])
        gone = sorted(set(recorded) - have)
        added = sorted(have - set(recorded))
        if changed:
            P.append(f"files changed since pack (sha256 != {MANIFEST}): {changed[:8]}")
        if gone:
            P.append(f"files listed in {MANIFEST} are missing: {gone[:8]}")
        if added:
            P.append(f"files not in {MANIFEST}: {added[:8]}")
    # adapter
    if os.path.isdir(os.path.join(handback, "kernel_src")):
        P += adapter_problems(handback, bind)
        if not str(bind["file"]).startswith("kernel_src/"):
            P.append(f"candidate_bind.file {bind['file']} is outside kernel_src/")
        # K2: every delivered file locates kernel_src canonically, and a flat copy imports from its own dir
        for rel in _py_files(os.path.join(handback, "kernel_src")):
            try:
                P += locator_problems(_read_text(os.path.join(handback, "kernel_src", rel)), f"kernel_src/{rel}")
            except (OSError, UnicodeDecodeError):
                pass
        if os.path.isfile(os.path.join(handback, bind["file"])):
            fl = flat_import(handback, bind, kind)
            P += fl["problems"]
            res["warnings"] += fl["warnings"]
            res["flat_import"] = fl["record"]
    # ut_result <-> kernel_src
    ut = _json(os.path.join(handback, "ut_result.json"))
    if os.path.exists(os.path.join(handback, "ut_result.json")):
        if not isinstance(ut, dict) or ut.get("schema") != UT_RESULT_SCHEMA:
            P.append(f"ut_result.json: not a {UT_RESULT_SCHEMA} result (the template placeholder?)")
        else:
            if ut.get("status") != "PASS":
                P.append(f"ut_result.json: status {ut.get('status')}")
            if os.path.isdir(os.path.join(handback, "kernel_src")):
                now = FG.tree_sha(os.path.join(handback, "kernel_src"))
                if ut.get("kernel_src_sha256") != now:
                    P.append(f"ut_result.json records kernel_src sha256 {str(ut.get('kernel_src_sha256'))[:12]}, "
                             f"the handback's kernel_src is {now[:12]}: the result is not of this kernel_src")
                # K2: pack rewrote the locator: the gate verdict binds the reverted (gated) tree
                gated, what = now, "the handback's kernel_src is"
                if "delivery_rewrite" in ut or "gated_kernel_src_sha256" in ut:
                    P += rewrite_problems(handback, ut, man)
                    gated, what = str(ut.get("gated_kernel_src_sha256")), "the handback's gated kernel_src is"
                    rewrite = True
                # the accepting verdict (by sha): independent evidence that this sha passed the full gate
                P += bound_problems(ut, accepting, accepting_sha, gated, what)
                gated_sha, delivered_sha = gated, now
    # support.json: schema, then against freeze params + refusals
    support = _json(os.path.join(handback, "support.json"))
    contract = os.path.abspath(contract)
    lh = lhbnc_check(task, meta, contract)
    res["warnings"] += lh["warnings"]
    res["lhbnc"] = {k: v for k, v in lh.items() if k not in ("warnings", "refusal")}
    if os.path.exists(os.path.join(handback, "support.json")):
        sp = _schema_problems(support, desc=desc_framework(os.path.join(handback, "kernel_src")) is not None)
        P += sp
        if not sp:
            refusals, rp = _load_refusals(contract)
            if rp:
                recorded = [r for r in man.get("refusals") or [] if r.get("source") == "contract"]
                res["warnings"].append(f"contract {contract}: {rp}; using the {len(recorded)} refusals {MANIFEST} recorded")
                refusals = recorded
            want, _ = support_of(task, meta, contract, [dict(r, source="contract") for r in refusals],
                                 ks=os.path.join(handback, "kernel_src"))
            for k in ("phases", "widths", "max_context", "tp", "ep", "required_gpu_count", "dtypes", "layers",
                      "framework", "kv_layout"):
                if support.get(k) != want[k]:
                    P.append(f"support.json {k} {support.get(k)!r} != {want[k]!r} (freeze params + contract)")
            if support.get("cases") != want.get("cases"):     # both absent for a decode-only task
                P.append(f"support.json cases {support.get('cases')!r} != {want.get('cases')!r} (freeze params + "
                         "contract)")
            lacking = [w for w in want["refusals"] if w not in support["refusals"]]
            if lacking:
                P.append(f"support.json refusals lack {lacking} (contract refusals.json / freeze params)")
            if not set(support["widths"]) <= set(_ints(meta.get("widths"))):
                P.append(f"support.json widths {support['widths']} include widths never frozen {meta.get('widths')}")
            P += _world_size_problems(support)
            rk_path = os.path.join(task, "run", "requested_kernel.json")
            if os.path.exists(rk_path):
                rk = _json(rk_path)
                rk_g = rk.get("required_gpu_count") if isinstance(rk, dict) else None
                if rk_g != support["required_gpu_count"]:
                    P.append(f"support.json required_gpu_count {support['required_gpu_count']!r} != "
                             f"{rk_g!r} (task run/requested_kernel.json)")
            if isinstance(ut, dict) and ut.get("schema") == UT_RESULT_SCHEMA:
                if "required_gpu_count" not in ut:
                    P.append("ut_result.json: no 'required_gpu_count'")
                elif ut["required_gpu_count"] != support["required_gpu_count"] \
                        or isinstance(ut["required_gpu_count"], bool):
                    P.append(f"ut_result.json required_gpu_count {ut['required_gpu_count']!r} != support.json's "
                             f"{support['required_gpu_count']!r}")
    # V3: the runtime guard
    if os.path.isdir(os.path.join(handback, "kernel_src")):
        gp, gw = guard_problems(handback, bind, support)
        P += gp
        res["warnings"] += gw
        P += moe_topk_problems(handback, task, meta)                 # MKCA4-T16
        cp, cw = adapter_cases_problems(handback, bind, support)     # mk_runtime.step: the adapter's MK_CASES
        P += cp
        res["warnings"] += cw
        # MKHAND1: every support claim is enforced at run time (static, drive), and the declared bind routes exactly
        # the claimed layers of the real model to the kernel (model build in this env; ``build`` / ``drive``: tests)
        if isinstance(support, dict):
            cp, cw = claims_static_problems(handback, bind, support, meta, task)
            P += cp
            res["warnings"] += cw
            P += context_max_problems(meta, support)        # MKCTX1: harness == deployed == max_context + 1
            if adapter_claims(os.path.join(handback, bind["file"]))[1] is None:
                dr = (drive or claims_drive)(handback, bind)
                res["claims_drive"] = dr.get("record")
                P += dr.get("problems") or []
                res["warnings"] += dr.get("warnings") or []
            b = build(handback, meta) if build is not None else run_model_build(handback, meta)
            res["model_build"] = b
            P += model_build_problems(b, support)
            # MKCA4: judged engine mode == deployed engine mode; MKFIX7: with --gpu a mismatch is judged by the
            # deployed-mode GPU leg after the other GPU legs (``pending``), without --gpu it refuses (fail closed)
            P += engine_mode_problems(b, handback, leg=(lambda h, bb: pending.append(bb) or {
                "problems": [], "evidence": {"deferred": "check --gpu deployed-mode leg"}}) if gpu else None)
            res["warnings"] += model_build_warnings(b, support)
    # §7.3 #2
    if lh["lhbnc"]:
        res["refusals_added"].append(lh["refusal"])
        P.append(f"{lh['refusal']['what']} ({lh['layout_source']}): {lh['refusal']['reason']}")
        if isinstance(support, dict) and lh["refusal"]["what"] not in (support.get("refusals") or []):
            P.append("support.json does not list the LHBNC refusal")
    if VERIFY in _mt().phases_of(meta) or _mt().is_draft_meta(meta):    # a verify / drafter task: its declaration
        P += phase_problems(task, meta, "handback check")                # still holds (pack's check)
    if gpu and not P:
        gwork = work or os.path.join(os.path.dirname(handback), "handback_gpu")
        res["gpu"] = gpu_check(handback, task, meta, support, gwork, fallback_tol, meta_patch=meta_patch,
                               gpu_ids=gpu_ids)
        P += res["gpu"]["problems"]
        res["warnings"] += res["gpu"].get("warnings") or []
        if res["gpu"].get("no_verdict"):
            res["no_verdict"] = True
        if pending and not res["gpu"]["problems"]:      # MKFIX7: the deployed-mode leg, after the other GPU legs
            lr = (deployed_leg or deployed_mode_leg)(handback, b, gpu=True, meta=meta, support=support,
                                                     work=os.path.join(gwork, "deployed_mode"), gpu_ids=gpu_ids,
                                                     expected=delivered_sha, gated=gated_sha, rewrite=rewrite)
            res["gpu"]["deployed_mode_leg"] = lr
            lp = lr.get("problems") if isinstance(lr, dict) else None
            P += [f"gpu deployed-mode leg: {p}" for p in lp or []]
            if isinstance(lr, dict):
                res["warnings"] += [f"gpu deployed-mode leg: {w}" for w in lr.get("warnings") or []]
            P += engine_mode_problems(b, handback, leg=lambda h, bb: lr)
            pending = []
    elif gpu:
        res["gpu"] = {"skipped": "CPU checks failed"}
    if pending:     # MKFIX7: the mismatch was deferred to a leg that did not run: refused (fail closed)
        nr = DEPLOYED_LEG_NOT_RUN_GPU if isinstance(res.get("gpu"), dict) and res["gpu"].get("problems") else \
            DEPLOYED_MODE_LEG
        P += engine_mode_problems(b, handback, leg=lambda h, bb: {"problems": [nr], "evidence": None})
    res["ok"] = not P
    return res


# from: kernel_workflow/layer/scripts/handback.py:variant_manifest:2011 @044c6464 cut: the local `import ut_manifest as UM` (UM = handback_lib)
def variant_manifest(man, widths, ctxs):
    """``man`` (ut_manifest.json) with its deployment cases replaced by ``widths`` x ``ctxs`` (same steps / roles as
    its first deployment case, fresh seeds above every recorded one); no compress-edge cases."""
    cases = man.get("layer_cases") or []
    tmpl = _variant_template(cases, DECODE)
    if tmpl is None:
        raise ValueError("ut_manifest.json has no case to model the variant on")
    seed0 = max([int(s) for c in cases for s in c.get("seeds") or []] + [0]) + 1
    out, k = [], 0
    for w in widths:
        for c in ctxs:
            case = {key: v for key, v in tmpl.items() if key not in ("boundary", "residues") + UM.MT_CASE_KEYS}
            if _mt().phase_of(case.get("regime")) != DECODE:
                case["regime"] = DECODE
            out.append(dict(case, sig=UM.sig_of(w, c), width=int(w), ctx=int(c), seeds=[seed0 + k]))
            k += 1
    return _variant_doc(man, out)


# from: kernel_workflow/layer/scripts/handback.py:_variant_template:2031 @044c6464
def _variant_template(cases, phase):
    """The case a variant's cases are modelled on: the first timing case of ``phase`` (a uniform one for decode),
    else that phase's first case, else the manifest's first timing / first case (every manifest frozen before MT:
    exactly its first timing case)."""
    M = _mt()
    same = [c for c in cases if M.phase_of(c.get("regime")) == phase]
    pools = ([c for c in same if not M.is_mt_case(c)], same, cases) if phase == DECODE else (same, cases)
    for pool in pools:
        t = next((c for c in pool if "timing" in (c.get("roles") or [])), None) or (pool[0] if pool else None)
        if t is not None:
            return t
    return None


# from: kernel_workflow/layer/scripts/handback.py:_variant_doc:2066 @044c6464
def _variant_doc(man, out):
    new = dict(man, layer_cases=out)
    if isinstance(new.get("sequence"), dict):
        new["sequence"] = dict(new["sequence"], **{"from": out[0]["sig"]})
    if isinstance(new.get("workload"), dict):
        new["workload"] = {"weighting": "uniform", "weights": {c["sig"]: round(1.0 / len(out), 6) for c in out},
                           "evidence": "handback check --gpu variant"}
    return new

# from: kernel_workflow/layer/scripts/handback.py:CASES_SPEC_RE:2077 @044c6464
CASES_SPEC_RE = re.compile(r"^SPEC = (.*)$", re.M)

# from: kernel_workflow/layer/scripts/handback.py:CASES_SPEC_KEYS:2078 @044c6464
CASES_SPEC_KEYS = ("target", "prefix", "contexts", "widths")

# from: kernel_workflow/layer/scripts/handback.py:NO_SPEC:2079 @044c6464
NO_SPEC = "cases.py has no Freeze-rendered SPEC line"


# from: kernel_workflow/layer/scripts/handback.py:variant_cases:2082 @044c6464 cut: + MKCTX1-5 extra SPEC keys of a variant (the context leg's fresh_steps 0)
def variant_cases(text, widths, ctxs, extra=None):
    """``text`` (a Freeze-rendered cases.py) with its ``SPEC`` contexts / widths set to ``ctxs`` / ``widths``:
    DecoderCases.sigs() iterates SPEC widths x contexts, so they must be the variant's manifest cases. The SPEC
    literal is re-rendered the way freeze_layer.render_cases renders it (json.dumps, key order kept, every other
    key unchanged), so equal widths / contexts give the same bytes. ValueError without one parsable SPEC line."""
    found = list(CASES_SPEC_RE.finditer(text))
    if len(found) != 1:
        raise ValueError(f"{NO_SPEC} ({len(found)} 'SPEC = ...' lines, expected the one freeze_layer.render_cases "
                         "writes: a hand-written cases.py)")
    m = found[0]
    try:
        spec = json.loads(m.group(1))
    except ValueError as e:
        raise ValueError(f"{NO_SPEC} (SPEC is not the one-line JSON freeze_layer.render_cases writes: {e})")
    if not isinstance(spec, dict) or not set(CASES_SPEC_KEYS) <= set(spec):
        raise ValueError(f"{NO_SPEC} (SPEC lacks one of {' / '.join(CASES_SPEC_KEYS)}: a hand-written cases.py)")
    want = {"contexts": [int(c) for c in ctxs], "widths": [int(w) for w in widths]}
    want.update(extra or {})                  # MKCTX1: e.g. the context leg's fresh_steps 0
    if all(spec.get(k) == v for k, v in want.items()):
        return text
    return text[:m.start(1)] + json.dumps(dict(spec, **want)) + text[m.end(1):]


# new: MKCTX1 (T15 pilot): a variant case never runs past its harness maximum - 1 (= max_context): the frozen cases
# are capped by freeze_spec.max_seq_len (write_cases.cap_cases); a variant modelled on a 7-step template case must be too
def harness_max_of(meta):
    """The UT harness maximum (meta.regime.engine max_model_len / context_length) as an int, or None."""
    eng = ((meta or {}).get("regime") or {}).get("engine") or {}
    for k in ("max_model_len", "context_length"):
        v = eng.get(k)
        try:
            if v is not None and not isinstance(v, bool):
                return int(v)
        except (TypeError, ValueError):
            pass
    return None


# new: MKCTX1-5
def cap_variant_cases(cases, cap):
    """``cases`` with each one's steps capped at ``cap`` (the largest post-step seq_len): min(steps, (cap - ctx) / Q).
    ValueError when a case is left with fewer than the 2 steps the eager leg judges (cap None: unchanged)."""
    if cap is None:
        return cases
    out = []
    for c in cases:
        q = int(c.get("q_per_req") or 1)
        ctx = max(int(x) for x in c["ctx_list"]) if c.get("ctx_list") else int(c["ctx"])
        n = min(int(c.get("steps") or 1), (int(cap) - ctx) // q)
        if n < 2:
            raise ValueError(f"variant case {c.get('sig')}: {n} step(s) below the harness maximum (largest seq_len "
                             f"{cap}): fewer than the 2 the eager leg judges")
        out.append(dict(c, steps=n))
    return out


# from: kernel_workflow/layer/scripts/handback.py:build_variant:2181 @044c6464 cut: variant_harness refresh (refresh_harness / VARIANT_FIXES: OLD-tree replay fixes; the hooks are task-owned now), vllm_tv2 records (a tv2 task's verify variant is refused: ValueError), ut_manifest.problems on the variant manifest (verify variant: variant_case_problems instead); cases.py SPEC -> layer_hooks.py SPEC, ut_manifest.json -> cases.json, TS.pin -> the copy's own mk_ut/integrity.pin; FG.candidate_ws -> direct_gate.candidate_ws + meta_patch; MKMTP: verify variants carried again (M2-H3 closed); + MKDRAFT3-hb drafter variants (draft=)
def build_variant(task, kernel_src, dst, widths, ctxs, tol=None, notes=None, verify=None, meta_patch=None, draft=None,
                  cap="harness", spec_extra=None):
    """A copy of ``task`` (+ the Contract's ``meta_patch``) with ``kernel_src``, meta widths / context_buckets (and
    tol) set, its cases.json restricted to widths x ctxs, its layer_hooks.py SPEC widths / contexts set to the same
    (``variant_cases``) and the copy re-pinned with its own ``mk_ut/integrity.pin``. The copy always has its own real,
    empty ``cache`` dir (live references): nothing is written into the frozen task. A task with ``meta.mt`` (MT): a
    decode variant (``verify`` None) keeps only the decode phase; ``verify`` = ``{"q_per_req": Q, "num_reqs": [R..]}``
    makes a verify-only variant instead (``verify_variant_meta``): R x ``ctxs`` at Q, ``widths`` the T = R x Q list,
    its cases.json those verify cases (``variant_manifest_cases``), its facts/verify.json rewritten for the variant's
    declaration (``verify_variant_facts``). ``draft`` = a ``gpu_draft_legs`` leg makes a DRAFTER variant
    (``draft_variant_meta``: the leg's phases, R x ``ctxs`` at its Q / chain / seed; cases.json that grid; its
    facts/draft.json rewritten by ``draft_variant_facts``); a layer_hooks.py without a SPEC line is kept as it is
    there (the drafter harness builds its grid from the variant's meta / cases.json: the ``variant_grid`` drive)."""
    if verify is not None and isinstance((_json(os.path.join(task, "meta.json"), {}) or {}).get("vllm_tv2"), dict):
        raise ValueError("a vLLM tv2 task's target_verify variant (graph refresh record) is not carried in this judge "
                         "revision: refuse target_verify in the Contract")
    _gate().candidate_ws(task, kernel_src, dst, meta_patch or {})
    # always a real, empty cache/ (the frozen task's may be a link, a dir or absent): the variant's legs build and
    # load their live reference there, never in the frozen task
    cache = os.path.join(dst, "cache")
    if os.path.islink(cache) or os.path.isfile(cache):
        os.unlink(cache)
    elif os.path.isdir(cache):
        shutil.rmtree(cache)
    os.makedirs(cache)
    meta = _json(os.path.join(dst, "meta.json"), {})
    frozen_q = (((meta.get("mt") or {}).get("verify") or {}).get("q_per_req")) if isinstance(meta.get("mt"), dict) \
        else None
    meta.update(widths=[int(w) for w in widths], context_buckets=[int(c) for c in ctxs])
    if verify is not None:
        meta = verify_variant_meta(meta, verify, ctxs, notes)
    elif draft is not None:
        meta = draft_variant_meta(meta, draft, ctxs, notes)
    elif isinstance(meta.get("mt"), dict):     # an MT task's decode variant: the decode phase only
        meta["mt"] = {k: v for k, v in meta["mt"].items() if k not in ("verify", "ctx_mix")}
        meta["mt"]["phases"] = [DECODE]
        if isinstance(meta.get("phases"), list):
            meta["phases"] = [DECODE]
    vllm_tv_variant(meta, task, frozen_q, verify)
    if tol is not None:
        meta["tol"] = tol
        meta["numerics"] = dict(meta.get("numerics") or {}, layer_tol=tol)
    _replace_json(os.path.join(dst, "meta.json"), meta)
    if verify is not None:
        verify_variant_facts(dst, meta, notes)
    elif draft is not None:
        draft_variant_facts(dst, meta, notes)
    mpath = os.path.join(dst, "cases.json")
    man = _json(mpath)
    if isinstance(man, dict):
        if draft is not None:
            vm = variant_manifest_cases(man, [(c[0], c[1], c[2], c[3]) for c in draft["cases"]])
            try:
                bad = draft_variant_case_problems(vm, meta) + _kut("ut_gates").ut_manifest_problems(vm, meta)
            except Exception as e:  # noqa: BLE001  (fail closed: a check that cannot run admits nothing)
                raise ValueError(f"variant cases.json: the KUT manifest check could not run ({type(e).__name__}: {e})")
            if bad:
                raise ValueError(f"variant cases.json: {bad[:4]}")
        elif verify is None:
            vm = variant_manifest(man, widths, ctxs)
        else:
            vm = variant_manifest_cases(man, [(VERIFY, r, int(verify["q_per_req"]), c) for r in verify["num_reqs"]
                                              for c in ctxs])
            # MKMTP review: + the KUT manifest rules OLD ran on every variant (ut_manifest.problems: a 4+ step timing
            # case, EAGER_PER_SIG+ steps per deployed sig, sigs / seeds unique): a 1-step verify leg is refused
            try:
                bad = variant_case_problems(vm, meta) + _kut("ut_gates").ut_manifest_problems(vm, meta)
            except Exception as e:  # noqa: BLE001  (fail closed: a check that cannot run admits nothing)
                raise ValueError(f"variant cases.json: the KUT manifest check could not run ({type(e).__name__}: {e})")
            if bad:
                raise ValueError(f"variant cases.json: {bad[:4]}")
        if draft is None:       # MKCTX1: never past the variant's harness maximum - 1 (cap None: the caller's raised one)
            hm = harness_max_of(meta)
            lim = (hm - 1 if hm else None) if cap == "harness" else cap
            vm = dict(vm, layer_cases=cap_variant_cases(vm.get("layer_cases") or [], lim))
        _replace_json(mpath, vm)
    elif verify is not None:
        raise ValueError("a target_verify variant needs the task's cases.json (its verify cases)")
    elif draft is not None:
        raise ValueError("a drafter variant needs the task's cases.json (its draft cases)")
    cpath = os.path.join(dst, "layer_hooks.py")
    try:
        with open(cpath, encoding="utf-8", newline="") as fh:
            text = fh.read()
    except OSError as e:
        raise ValueError(f"{NO_SPEC} (no readable layer_hooks.py: {e})")
    new_text = text if draft is not None and not CASES_SPEC_RE.search(text) else variant_cases(text, widths, ctxs,
                                                                                              spec_extra)
    if new_text != text:
        os.remove(cpath)  # never write through a link into the frozen task
        with open(cpath, "w", encoding="utf-8", newline="") as fh:
            fh.write(new_text)
    if meta.get("integrity"):
        _task_integrity(dst).pin(dst, list(meta["integrity"]))
    return dst


# from: kernel_workflow/layer/scripts/handback.py:variant_manifest_cases:2045 @044c6464 cut: UM -> handback_lib
def variant_manifest_cases(man, cases):
    """``man`` with its deployment cases replaced by ``cases`` ``[(phase, R, Q, ctx)]`` (``make_case``: verify sig
    ``tv_r{R}q{Q}_ctx{C}``, regime target_verify, width R x Q, num_reqs, q_per_req, ctx_list; same steps / roles as
    the manifest's first case of that phase, fresh seeds above every recorded one); no compress-edge cases."""
    M = _mt()
    have = man.get("layer_cases") or []
    seed0 = max([int(s) for c in have for s in c.get("seeds") or []] + [0]) + 1
    out = []
    for k, (phase, R, Q, ctx) in enumerate(cases):
        tmpl = _variant_template(have, M.phase_of(phase))
        if tmpl is None:
            raise ValueError("cases.json has no case to model the variant on")
        made = M.make_case(phase, int(R), int(Q), [int(ctx)] * int(R), steps=int(tmpl.get("steps") or 1),
                           seeds=[seed0 + k], roles=tuple(tmpl.get("roles") or ("timing", "correctness")))
        rest = {key: v for key, v in tmpl.items() if key not in set(made) | {"boundary", "residues", "ctx", "ctx_list",
                                                                               "num_reqs", "q_per_req"}}
        out.append(dict(made, **rest))
    return _variant_doc(man, out)


# new: MKMTP M2-H3 (replaces OLD's ut_manifest.problems on the verify variant's manifest: its cases are exactly the
# variant meta's deployed grid, in order, every case a target_verify case at the variant's Q)
def variant_case_problems(man, meta):
    M = _mt()
    try:
        grid = [e["sig"] for e in M.deploy_grid(meta)]
    except (M.CaseError, KeyError, TypeError, ValueError) as e:
        return [f"meta.mt: {e}"]
    cases = man.get("layer_cases") or []
    got = [c.get("sig") for c in cases]
    out = [] if got == grid else [f"cases {got} != the variant's deployed grid {grid}"]
    q = ((M.mt_of(meta) or {}).get("verify") or {}).get("q_per_req")
    for c in cases:
        if M.phase_of(c.get("regime")) != VERIFY or c.get("q_per_req") != q or \
                int(c.get("width") or 0) != int(c.get("num_reqs") or 0) * int(q or 0):
            out.append(f"case {c.get('sig')}: not a target_verify case R x Q {q}")
    return out


# from: kernel_workflow/layer/scripts/handback.py:VLLM_TV_META_KEY:2254 @044c6464 (== hooks/cases_vllm_tv.META_KEY / META_VARIANT / GEN)
VLLM_TV_META_KEY = UM.VLLM_TV_META_KEY
VLLM_TV_VARIANT = "variant"
VLLM_TV_GENERATION = UM.VLLM_TV_GENERATION


# from: kernel_workflow/layer/scripts/handback.py:_vllm_tv_declared:2285 @044c6464 cut: the body is handback_lib.vllm_tv_declared (the same test, OLD facts.vllm_tv_declared)
def _vllm_tv_declared(meta):
    return UM.vllm_tv_declared(meta)


# from: kernel_workflow/layer/scripts/handback.py:vllm_tv_variant:2290 @044c6464
def vllm_tv_variant(meta, task, frozen_q, verify=None):
    """A declared vLLM target_verify (tv1) task's variant marker (DESIGN 2.12), in place: ``meta.vllm_tv.variant =
    {"of": <frozen task>, "phases": meta.mt.phases, "frozen_q": the frozen task's verify Q, "q": the variant's
    Q}`` (a decode variant, ``verify`` None: phases [decode], q = frozen_q; the harness takes its Q from frozen_q,
    vllm_tv_guard.task_q). Nothing for every other task (no ``meta.vllm_tv`` declared, or no frozen verify Q)."""
    if not _vllm_tv_declared(meta) or frozen_q is None:
        return meta
    q = int(verify["q_per_req"]) if verify is not None else int(frozen_q)
    meta[VLLM_TV_META_KEY] = dict(meta[VLLM_TV_META_KEY])
    meta[VLLM_TV_META_KEY][VLLM_TV_VARIANT] = {"of": os.path.abspath(task),
                                               "phases": list((meta.get("mt") or {}).get("phases") or []),
                                               "frozen_q": int(frozen_q), "q": q}
    return meta


# from: kernel_workflow/layer/scripts/handback.py:VLLM_TV_BUILDER_Q_KEYS:2307 @044c6464
VLLM_TV_BUILDER_Q_KEYS = (("decode_threshold", lambda q: q, lambda q: q),
                          ("mtp_decode_qlen", lambda q: q, lambda q: q),
                          ("num_speculative_tokens", lambda q: q - 1, lambda q: q - 1),
                          ("reorder_batch_threshold", lambda q: q, lambda q: q))


# from: kernel_workflow/layer/scripts/handback.py:_vllm_tv_variant_worker:2313 @044c6464
def _vllm_tv_variant_worker(worker, body, meta, fq, q):
    """The vLLM side of ``verify_variant_facts`` for a declared tv task at a Q other than the frozen one (2.12):
    ``max_decode_query_len`` = Q'; ``gamma`` = Q' - 1 where it is the frozen Q - 1 (``spec_steps`` is 1 on vLLM:
    Q-independent, kept); ``speculative_config_source`` = "vehicle" when ``verify_variant_meta`` dropped
    ``regime.engine.speculative_config``; per ``layer_builders`` / ``prefix_builders`` entry the Q-derived values
    (``VLLM_TV_BUILDER_Q_KEYS``: exactly the frozen-Q value) -> the Q' value; None / Q-independent values and
    ``segm_rows`` stay as captured. Returns the changed keys."""
    changed = []
    if worker.get("max_decode_query_len") != q:
        worker["max_decode_query_len"] = q
        changed.append("max_decode_query_len")
    if body.get("gamma") is not None and body.get("gamma") == fq - 1:
        worker["gamma"] = q - 1
        changed.append("gamma")
    eng = ((meta.get("regime") or {}).get("engine"))
    if not (isinstance(eng, dict) and eng.get("speculative_config")) and worker.get("speculative_config_source") \
            not in (None, "vehicle"):
        worker["speculative_config_source"] = "vehicle"
        changed.append("speculative_config_source")
    for group in ("layer_builders", "prefix_builders"):
        lb = worker.get(group)
        if not isinstance(lb, dict):
            continue
        for key in sorted(lb):
            ents = lb[key]
            for i, e in enumerate(ents if isinstance(ents, list) else []):
                if not isinstance(e, dict):
                    continue
                for k, frozen, var in VLLM_TV_BUILDER_Q_KEYS:
                    x = e.get(k)
                    if isinstance(x, int) and not isinstance(x, bool) and x == frozen(fq) and frozen(fq) != var(q):
                        e[k] = var(q)
                        changed.append(f"{group}.{key}[{i}].{k}")
    return changed


# from: kernel_workflow/layer/scripts/handback.py:verify_variant_meta:2349 @044c6464 cut: + top-level meta.phases (this task schema) set to [target_verify]
def verify_variant_meta(meta, verify, ctxs, notes=None):
    """``meta`` of a verify-only variant (``build_variant(verify=)``): ``mt.phases`` [target_verify], ``mt.verify``
    with ``q_per_req`` Q and ``num_reqs`` R.. (the grid R x ``context_buckets``; no exact pairs / mixes / own
    buckets), ``widths`` the T = R x Q list. At a Q other than the frozen one the deployed engine's ``speculative_*``
    kwargs (``regime.engine``) are dropped so the harness worker takes the variant's Q from ``meta.mt.verify``
    (fw_sglang_verify.engine_with_speculative refuses a contradicting key; ``notes`` gets the keys dropped)."""
    meta = json.loads(json.dumps(meta))
    q, rs = int(verify["q_per_req"]), [int(r) for r in verify["num_reqs"]]
    mt = dict(meta.get("mt") or {"schema": "mk.mt/1"})
    old = dict(mt.get("verify") or {})
    v = {"q_per_req": q, "num_reqs": rs}
    for k in ("algorithm", "topk", "ragged"):
        if k in old:
            v[k] = old[k]
    mt.update(phases=[VERIFY], verify=v)
    mt.pop("ctx_mix", None)
    meta["mt"] = mt
    if isinstance(meta.get("phases"), list):
        meta["phases"] = [VERIFY]
    meta["widths"] = sorted({r * q for r in rs})
    meta["context_buckets"] = [int(c) for c in ctxs]
    if old.get("q_per_req") not in (None, q):
        eng = ((meta.get("regime") or {}).get("engine"))
        if isinstance(eng, dict):
            gone = sorted(k for k in eng if str(k).startswith("speculative_"))
            meta["regime"]["engine"] = {k: x for k, x in eng.items() if k not in gone}
            if gone and notes is not None:
                notes.append(f"verify variant q_per_req {q}: regime.engine {', '.join(gone)} dropped (the harness "
                             "takes the speculative settings from meta.mt.verify)")
    return meta


# from: kernel_workflow/layer/scripts/handback.py:verify_variant_facts:2379 @044c6464 cut: facts.py -> handback_lib (verify_body, GAMMA_ALGORITHMS, fw_name); FA.verify_path -> <dst>/facts/verify.json
def verify_variant_facts(dst, meta, notes=None):
    """Rewrite the verify variant ``dst``'s copy of ``facts/verify.json`` (the frozen task's, copied unchanged by
    ``candidate_ws``) for the variant's ``meta.mt.verify`` (``verify_variant_meta``), so the variant is checked
    against its OWN declaration (``variant_admission_problems``) instead of refused for the frozen grid:
    ``verify_body`` recomputes ``num_reqs`` / ``widths`` of the variant grid and ``source.meta_mt_verify``; at a Q
    other than the frozen one, ``q_per_req`` (and ``draft_token_num`` / DSpark-like ``gamma`` = Q - 1 / chain
    ``spec_steps`` = Q - 1 when recorded) become the variant Q. Every other recorded worker key (algorithm, topk,
    ragged mode, seq_lens semantics, spec input class) is kept as captured, so the admission still checks them.
    ``source.handback_variant`` records the rewrite (frozen Q / num_reqs, the keys changed). The frozen task's file is
    never written (a link or hard copy in ``dst`` is replaced). Nothing when the copy has no verify.json (the
    admission then refuses it, as the UT judge does for the task)."""
    path = os.path.join(dst, "facts", "verify.json")
    body = _json(path)
    if not isinstance(body, dict):
        return None
    v = (_mt().mt_of(meta) or {}).get("verify") or {}
    q = int(v["q_per_req"])
    worker = json.loads(json.dumps(body))
    src = dict(worker.get("source") or {})
    rec = {"frozen_q_per_req": body.get("q_per_req"), "frozen_num_reqs": body.get("num_reqs"), "changed": []}
    tv = _vllm_tv_declared(meta) and UM.fw_name(meta) == "vllm"
    if body.get("q_per_req") != q and tv and isinstance(body.get("q_per_req"), int):
        # vLLM tv1 (2.12): only the Q-derived values (vLLM's spec_steps is 1 whatever Q: kept as captured)
        for k, val in (("q_per_req", q), ("draft_token_num", q)):
            if k == "q_per_req" or worker.get(k) is not None:
                worker[k] = val
                rec["changed"].append(k)
        rec["changed"] += _vllm_tv_variant_worker(worker, body, meta, int(body["q_per_req"]), q)
    elif body.get("q_per_req") != q:
        for k, val in (("q_per_req", q), ("draft_token_num", q), ("spec_steps", q - 1)):
            if k == "q_per_req" or worker.get(k) is not None:
                worker[k] = val
                rec["changed"].append(k)
        if worker.get("gamma") is not None and str(worker.get("spec_algorithm") or "").upper() in UM.GAMMA_ALGORITHMS:
            worker["gamma"] = q - 1
            rec["changed"].append("gamma")
    rec["changed"] += ["num_reqs", "widths", "source.meta_mt_verify"]
    src["handback_variant"] = rec
    worker["source"] = src
    new = UM.verify_body(worker, meta)
    fdir = os.path.dirname(path)
    if os.path.islink(fdir):               # a linked facts dir: a real copy (never write into the frozen task)
        real = os.path.realpath(fdir)
        os.unlink(fdir)
        shutil.copytree(real, fdir, symlinks=False)
    if os.path.lexists(path):
        os.remove(path)                    # may be a link / hard copy of the frozen task's file: never write through
    _write_json(path, new)
    if notes is not None and rec["frozen_q_per_req"] != q:
        notes.append(f"verify variant q_per_req {q}: facts/verify.json rewritten for it ({', '.join(rec['changed'])}; "
                     f"captured at q_per_req {rec['frozen_q_per_req']})")
    return new


# new: MKMTP M2-H3 (OLD: the variant's own gate preflight, fuse_gate.phase_supported -> stage_gate.verify_admission ->
# mt_cases.meta_problems + facts.verify_problems; the new direct gate only checks verify.json's presence because the
# task's admission was judged by its UT verdict -- a variant has none, so it is judged here, before any GPU leg)
def variant_admission_problems(dst):
    """Why the verify variant ``dst`` is not an admissible target_verify task ([] = it is): the KUT judge's
    ``mt_cases.meta_problems`` on its meta, ``ut_gates.verify_fact_problems`` on its facts/verify.json, and for a
    declared vLLM tv1 task the tv1 rules (``handback_lib.vllm_tv_problems``, OLD facts.verify_problems)."""
    meta = _json(os.path.join(dst, "meta.json"), {}) or {}
    body = _json(os.path.join(dst, "facts", "verify.json"))
    MT = _kut("mt_cases")
    out = list(MT.meta_problems(meta))
    out += _kut("ut_gates").verify_fact_problems(body, meta, MT)
    if UM.fw_name(meta) == "vllm" and _vllm_tv_declared(meta) and (_mt().mt_of(meta) or {}).get("verify"):
        out += UM.vllm_tv_problems(body, meta)
    return out


# new: MKMTP M2-H3 (the KUT judge modules, by path, as cold_verify locates KUT)
KUT_JUDGE = os.path.join(os.path.dirname(os.path.dirname(LA)), "e2e_workflow", "knowledge", "kernel_extraction_skills",
                         "kernel-ut", "layer", "judge")


# new: MKMTP M2-H3 (a KUT judge module by path, cached under a private name)
def _kut(name):
    import importlib.util
    key = f"_hb_kut_{name}"
    m = sys.modules.get(key)
    if m is None:
        spec = importlib.util.spec_from_file_location(key, os.path.join(KUT_JUDGE, f"{name}.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[key] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop(key, None)
            raise
    return m


# new: M2-H3 (a variant file replaces the copy's link / hard copy, never writes through it)
def _replace_json(path, obj):
    if os.path.lexists(path):
        os.remove(path)
    _write_json(path, obj, indent=2)


# new: M2-H3 (the task copy's own vendored runtime, loaded by path: INTERFACE §3)
def _task_integrity(task):
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk_ut_integrity_variant", os.path.join(task, "mk_ut", "integrity.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# new: M2-H1 (lazy: the CPU tests inject a fake gate)
def _gate():
    import direct_gate
    return direct_gate


# new: M2-H2 (OLD CS.load_refusals; contract_finish carries it)
def _load_refusals(contract):
    import contract_finish
    return contract_finish.load_refusals(contract)

# from: kernel_workflow/layer/scripts/handback.py:gpu_verify_cases:2434 @044c6464
def gpu_verify_cases(meta, support):
    """The verify part of check --gpu: ``(fallback, boundary)``, each ``[(phase, R, Q, ctx)]`` ([] / [] without
    support.json target_verify cases; ``gpu_cases`` keeps the decode part). Fallback: at the smallest and the largest
    supported context, (a) a Q outside support.json (max supported Q + 1) at R 1 and (b) per supported Q an R whose
    T = R x Q is outside it (a frozen R the contract dropped, else max supported R + 1): the adapter must run native
    there (mk_runtime.step.admit). Boundary: per supported Q the smallest and the largest supported R at the same
    contexts: the MonoKernel runs there."""
    vc = [c for c in support.get("cases") or [] if isinstance(c, dict) and c.get("phase") == VERIFY]
    if not vc:
        return [], []
    M = _mt()
    try:
        grid = [e for e in M.deploy_grid(meta) if e["phase"] == VERIFY]
    except (M.CaseError, KeyError, TypeError, ValueError):
        grid = []
    mc = int(support["max_context"])
    ctxs = sorted({int(e["ctx"]) for e in grid if not e["mix"] and int(e["ctx"]) <= mc}) or \
        sorted(c for c in _ints(meta.get("context_buckets")) if c <= mc) or [mc]
    ext = _uniq([ctxs[0], ctxs[-1]])
    qs = sorted({int(c["q_per_req"]) for c in vc})
    fb = [(VERIFY, 1, max(qs) + 1, c) for c in ext]
    bd = []
    for q in qs:
        rs = sorted({int(c["width"]) // q for c in vc if int(c["q_per_req"]) == q})
        out_r = next((int(e["R"]) for e in sorted(grid, key=lambda e: e["R"])
                      if int(e["Q"]) == q and int(e["R"]) not in rs), None) or (max(rs) + 1)
        fb += [(VERIFY, out_r, q, c) for c in ext]
        bd += [(VERIFY, r, q, c) for r in _uniq([rs[0], rs[-1]]) for c in ext]
    return fb, bd


# new: MKDRAFT-4 (gpu_verify_cases generalised to the draft phases of a drafter support.json)
def gpu_draft_cases(meta, support):
    """The draft part of check --gpu: ``(fallback, boundary)``, each ``[(phase, R, Q, ctx)]`` ([] / [] without
    support.json draft cases), the verify legs' rule per draft phase: at the smallest and the largest supported
    context, fallback = a draft_extend Q outside support.json (max supported Q + 1) at R 1, and per phase (and Q) an R
    whose T is outside it (a frozen R the contract dropped, else max supported R + 1): the adapter must run native
    there; boundary = per phase the smallest and the largest supported R: the MonoKernel runs there."""
    dc = [c for c in support.get("cases") or [] if isinstance(c, dict) and c.get("phase") in DRAFT_PHASES]
    if not dc:
        return [], []
    M = _mt()
    try:
        grid = [e for e in M.deploy_grid(meta) if e["phase"] in DRAFT_PHASES]
    except (M.CaseError, KeyError, TypeError, ValueError):
        grid = []
    mc = int(support.get("max_context") or 0)
    ctxs = sorted({int(e["ctx"]) for e in grid if not e["mix"] and int(e["ctx"]) <= mc}) or \
        sorted(c for c in _ints(meta.get("context_buckets")) if c <= mc) or [mc]
    ext = _uniq([ctxs[0], ctxs[-1]])
    fb, bd = [], []
    eq = sorted({int(c["q_per_req"]) for c in dc if c["phase"] == DRAFT_EXTEND})
    if eq:
        fb += [(DRAFT_EXTEND, 1, max(eq) + 1, c) for c in ext]
    for ph in DRAFT_PHASES:
        for q in sorted({int(c["q_per_req"]) for c in dc if c["phase"] == ph}):
            rs = sorted({int(c["width"]) // q for c in dc if c["phase"] == ph and int(c["q_per_req"]) == q})
            out_r = next((int(e["R"]) for e in sorted(grid, key=lambda e: e["R"])
                          if e["phase"] == ph and int(e["Q"]) == q and int(e["R"]) not in rs), None) or (max(rs) + 1)
            fb += [(ph, out_r, q, c) for c in ext]
            bd += [(ph, r, q, c) for r in _uniq([rs[0], rs[-1]]) for c in ext]
    return fb, bd


# new: MKDRAFT-4, MKDRAFT3-hb (a drafter leg that cannot really be run: a refusal naming the missing item, never a
# pass and never skipped; no GPU leg runs while one is refused)
DRAFT_LEGS_REFUSED = ("a draft-phase fallback / boundary leg cannot really be run (the item it needs is missing): the "
                      "drafter hand-back is refused, never passed")

# ---------------------------------------------------------------------------------------------------------------
# MKDRAFT3-hb: the drafter hand-back legs (DRAFTER_DESIGN 5 / 7 / 11). What "can really be run" means, per leg, in
# order (``draft_leg_readiness``; the first two are problems, the rest refusals):
#   1. the variant task builds (``build_variant(draft=)``: meta.mt.draft / facts/draft.json / cases.json rewritten
#      for the leg's own declaration) and
#   2. is an admissible drafter task on that declaration (KUT mt_cases.meta_problems + ut_gates.draft_fact_problems);
#   3. the hand-back kernel_src carries mk_runtime/step_draft.py (DraftGate / draft_route: the drafter adapter's
#      per-call routing);
#   4. the variant's layer_hooks.py defines every hook entry the KUT judge requires of it (family.required_hooks:
#      the drafter capture / harness entries, probe_sequences, ...; AST only, nothing imported);
#   5. it declares the drafter harness: a module-level literal ``DRAFT_HARNESS = {"schema": "mk.draft_harness/1",
#      "drives": [...]}`` naming what the harness drives (``DRAFT_DRIVES``), and every drive the leg needs is in it.
# A run leg then needs its evidence: a fallback leg PASSes byte for byte at FALLBACK_TOL AND its log shows the
# adapter routing every candidate phase native (``[mk_step]`` skipped records, a capture-first leg's with the
# capture-first reason) and no engaged ``[mk_guard]`` line; a boundary leg passes the optimize gate quick (one launch
# per layer, the hollow leg failing per draft phase) AND the gate recorded its hollow and census legs AND the guard
# engagement verdict is ``engaged`` (an all-native run never satisfies a boundary leg).
# ---------------------------------------------------------------------------------------------------------------

DRAFT_HARNESS_KEY = "DRAFT_HARNESS"
DRAFT_HARNESS_SCHEMA = "mk.draft_harness/1"
# what a drafter harness can drive (layer_hooks.py DRAFT_HARNESS["drives"]); the leg needs come from this list only
DRAFT_DRIVES = {
    "variant_grid": "builds its draft cases from the variant's cases.json / meta.mt.draft (num_reqs, q_per_req, chain, "
                    "seed) and meta.context_buckets, never from the frozen grid",
    "extend_as_deployed": "feeds every draft_decode sub-step the seed and draft KV of its cycle's draft_extend, run as "
                          "deployed: by the candidate when draft_extend is a variant phase, else natively",
    "num_reqs": "runs a request count the capture never held (R outside the frozen set)",
    "q_per_req": "runs the draft model at the variant's speculative draft tokens (every sub-step at that Q)",
    "chain": "runs cycles of the variant's chain length (another number of draft decode steps)",
    "context": "runs a context above the frozen maximum",
    "seed_reuse": "runs the draft decode with the variant's seed reuse setting (index share switched)",
    "seed_width": "runs the seed at the variant's width (another index_kpool)",
    "capture_first": "makes the first call of each draft step shape land inside a graph capture",
}
DRAFT_CAPTURE_FIRST = "first draft call under graph capture"    # == mk_runtime.step_draft.CAPTURE_FIRST
DRAFT_STEP_RUNTIME = os.path.join("mk_runtime", "step_draft.py")
LA_STEP_DRAFT = os.path.join(LA, "runtime", DRAFT_STEP_RUNTIME)     # MKDRAFT3-LFIX m1: the hand-back's copy == this
# MKDRAFT3-LFIX m1: the legs whose varied axis is a server property (the adapter may refuse the whole server
# statically, a "[mk_step]" record with step null); an R / capture-first leg needs per-step records of its shapes
DRAFT_STATIC_AXES = ("q_per_req", "chain", "context", "seed_reuse", "seed_width")
DRAFT_CTX_OUT_FACTOR = 2        # the context-fallback leg runs at 2 x the frozen maximum
STEP_LOG_TAG = "[mk_step] "     # == mk_runtime.step_draft.LOG_TAG + " "
GUARD_LOG_TAG = "[mk_guard] "   # == mk_runtime.guard.ENGAGE_TAG


# new: MKDRAFT3-hb
def gpu_draft_legs(meta, support):
    """The drafter legs of check --gpu (``[]`` without support.json draft cases), each a dict ``{leg, kind, what,
    phases, num_reqs, q_per_req, chain, seed, ctxs, cases, needs, tol[, refused]}``:

    BOUNDARY (the kernel runs, within the task tol): per group of draft phases, the smallest and the largest supported
    R of each supported phase at the smallest and the largest supported context, at the frozen Q / chain / seed; the
    variant's phases are the supported phases that hold that R (a draft_decode then consumes the seed of the
    candidate's own draft_extend, exactly as deployed; with draft_extend unsupported its extend runs natively).

    FALLBACK (native byte for byte at FALLBACK_TOL; the variant runs every frozen draft phase of the task through the
    candidate): ``fallback_num_reqs`` (an R no supported phase holds: a frozen R the contract dropped, else max + 1),
    ``fallback_q_per_req`` (Q + 1), ``fallback_chain`` (chain + 1), ``fallback_context`` (DRAFT_CTX_OUT_FACTOR x the
    frozen maximum), per frozen phase ``fallback_num_reqs_<phase>`` (MKDRAFT3-LFIX M1, MKDRAFT-4's per-phase cases:
    that phase ALONE through the adapter at every R it does not support while another phase does, or a frozen R the
    contract dropped for it; every frozen R of a phase support.json leaves out), with a frozen seed reuse
    ``fallback_seed_reuse_off`` and ``fallback_seed_width`` (width + 1),
    without one ``fallback_seed_reuse_on`` (refused: no seed facts were ever captured to declare it), and
    ``fallback_capture_first`` (the frozen shapes, first call under graph capture: only the supported phases holding
    that R are candidate phases, the others run natively); the last ones at the smallest R every supported phase
    holds. ``axis``: what the leg varies (the evidence admits a static, whole-server refusal record only for a server
    property: ``DRAFT_STATIC_AXES``)."""
    dc = [c for c in support.get("cases") or [] if isinstance(c, dict) and c.get("phase") in DRAFT_PHASES]
    if not dc:
        return []
    M = _mt()
    d = (M.mt_of(meta) or {}).get("draft")
    d = d if isinstance(d, dict) else {}
    try:
        grid = [e for e in M.deploy_grid(meta) if e["phase"] in DRAFT_PHASES]
    except (M.CaseError, KeyError, TypeError, ValueError):
        grid = []
    mc = int(support.get("max_context") or 0)
    ctxs = sorted({int(e["ctx"]) for e in grid if not e["mix"] and int(e["ctx"]) <= mc}) or \
        sorted(c for c in _ints(meta.get("context_buckets")) if c <= mc) or [mc]
    ext = _uniq([ctxs[0], ctxs[-1]])
    sp = [p for p in DRAFT_PHASES if any(c["phase"] == p for c in dc)]
    task_ph = [p for p in DRAFT_PHASES if p in M.phases_of(meta)] or sp
    rs = {p: sorted({int(c["width"]) // int(c["q_per_req"]) for c in dc if c["phase"] == p}) for p in sp}
    allr = sorted(set().union(*rs.values()))
    common = sorted(set.intersection(*(set(v) for v in rs.values())))
    r0 = (common or allr)[0]
    gridr = sorted({int(e["R"]) for e in grid})
    fq, chain = d.get("q_per_req"), d.get("chain")
    seed = dict(d["seed"]) if isinstance(d.get("seed"), dict) else {}
    legs = []

    def leg(name, kind, phases, num_reqs, cx, what, needs=(), q=fq, ch=chain, sd=None, refused=None, axis=None):
        phases = [p for p in DRAFT_PHASES if p in phases]
        x = {"leg": name, "kind": kind, "what": what, "phases": phases, "num_reqs": sorted(int(r) for r in num_reqs),
             "axis": axis,
             "q_per_req": q, "chain": ch, "seed": dict(seed if sd is None else sd), "ctxs": [int(c) for c in cx],
             "needs": ["variant_grid"] + (["extend_as_deployed"] if DRAFT_DECODE in phases else []) + list(needs),
             "tol": FALLBACK_TOL if kind == "fallback" else None}
        x["cases"] = [[p, r, q if p == DRAFT_EXTEND else 1, c] for p in phases for r in x["num_reqs"] for c in x["ctxs"]]
        if refused:
            x["refused"] = [refused]
        legs.append(x)
    groups = {}
    for R in sorted({x for p in sp for x in (rs[p][0], rs[p][-1])}):
        groups.setdefault(tuple(p for p in sp if R in rs[p]), []).append(R)
    for phs, Rs in groups.items():
        leg("boundary" if list(phs) == sp else "boundary_" + "_".join(phs), "boundary", phs, Rs, ext,
            f"{' + '.join(phs)} at the supported R {Rs} x contexts {ext} (frozen Q / chain / seed): the kernel runs")
    out_r = next((r for r in gridr if r not in allr), None) or (max(allr) + 1)
    leg("fallback_num_reqs", "fallback", task_ph, [out_r], ext,
        f"R {out_r} (no supported draft case holds it) x contexts {ext}: native",
        needs=() if out_r in gridr else ("num_reqs",), axis="num_reqs")
    # MKDRAFT3-LFIX M1 (MKDRAFT-4's per-phase cases): per frozen phase the R it does not support while another phase
    # does (or a frozen R the contract dropped for it; every frozen R of a phase support.json leaves out), that
    # phase alone through the adapter (its extend, for a draft_decode, as the harness runs a non-variant phase)
    for p in task_ph:
        pr = sorted({int(e["R"]) for e in grid if e["phase"] == p})
        drop = sorted((set(pr) | set(allr)) - set(rs.get(p, ())) - {out_r}) if p in sp else (pr or [r0])
        if drop:
            leg(f"fallback_num_reqs_{p}", "fallback", [p], drop, ext,
                f"{p} at R {drop} (outside its supported R {rs.get(p, [])}) x contexts {ext}: the adapter routes "
                f"that phase native", needs=() if set(drop) <= set(pr) else ("num_reqs",), axis="num_reqs")
    if isinstance(fq, int) and not isinstance(fq, bool):
        leg("fallback_q_per_req", "fallback", task_ph, [r0], ext,
            f"q_per_req {fq + 1} (frozen {fq}) at R {r0}: every draft step native", needs=("q_per_req",), q=fq + 1,
            axis="q_per_req")
    if isinstance(chain, int) and not isinstance(chain, bool):
        leg("fallback_chain", "fallback", task_ph, [r0], ext,
            f"chain {chain + 1} (frozen {chain}) at R {r0}: every draft step native", needs=("chain",), ch=chain + 1,
            axis="chain")
    cout = max(mc, 1) * DRAFT_CTX_OUT_FACTOR
    leg("fallback_context", "fallback", task_ph, [r0], [cout],
        f"context {cout} > the frozen maximum {mc} at R {r0}: native", needs=("context",), axis="context")
    if seed.get("reuse") is True:
        leg("fallback_seed_reuse_off", "fallback", task_ph, [r0], ext,
            f"draft decode without seed reuse (frozen with reuse) at R {r0}: native", needs=("seed_reuse",),
            sd={"reuse": False, "width": None}, axis="seed_reuse")
        w = seed.get("width")
        if isinstance(w, int) and not isinstance(w, bool):
            leg("fallback_seed_width", "fallback", task_ph, [r0], ext,
                f"seed width {w + 1} (frozen {w}) at R {r0}: native", needs=("seed_width",),
                sd={"reuse": True, "width": w + 1}, axis="seed_width")
    elif seed.get("reuse") is False:
        leg("fallback_seed_reuse_on", "fallback", task_ph, [r0], ext,
            f"draft decode with seed reuse (frozen without) at R {r0}: native", needs=("seed_reuse",),
            sd={"reuse": True, "width": None}, axis="seed_reuse",
            refused="the variant cannot be declared: the task froze no seed reuse, so facts/draft.json records no seed "
                    "mechanism / width / row map to declare a seed-reusing variant with (never invented)")
    cph = [p for p in sp if r0 in rs[p]]      # the phases whose frozen shape at r0 the adapter would admit
    leg("fallback_capture_first", "fallback", cph, [r0], ext,
        f"the frozen {' + '.join(cph)} shapes at R {r0}, the first call of each under graph capture: native for good",
        needs=("capture_first",), axis="capture_first")
    return legs


# new: MKDRAFT3-hb (build_variant(draft=): the variant meta of one drafter leg)
def draft_variant_meta(meta, leg, ctxs, notes=None):
    """``meta`` of a drafter variant: ``mt.phases`` / top-level ``phases`` the leg's phases, ``mt.draft`` the frozen
    declaration with the leg's ``num_reqs`` / ``q_per_req`` / ``chain`` / ``seed`` (no exact cases / mixes / own
    buckets: the grid is R x ``context_buckets`` = ``ctxs``), ``widths`` the grid's T list. At a Q or chain other
    than the frozen one the deployed engine's ``speculative_*`` kwargs (``regime.engine``) are dropped (the harness
    takes them from ``meta.mt.draft``; ``notes`` names the keys)."""
    meta = json.loads(json.dumps(meta))
    mt = dict(meta.get("mt") or {"schema": FG.SCHEMA_DRAFT})
    old = dict(mt.get("draft") or {})
    d = {k: v for k, v in old.items() if k not in ("cases", "ctx_mix", "context_buckets")}
    d.update(q_per_req=int(leg["q_per_req"]), chain=int(leg["chain"]), num_reqs=[int(r) for r in leg["num_reqs"]],
             seed=dict(leg["seed"]))
    mt.update(phases=list(leg["phases"]), draft=d)
    for k in ("ctx_mix", "verify"):
        mt.pop(k, None)
    meta["mt"] = mt
    if isinstance(meta.get("phases"), list):
        meta["phases"] = list(leg["phases"])
    meta["context_buckets"] = [int(c) for c in ctxs]
    meta["widths"] = sorted({e["T"] for e in _mt().deploy_grid(meta)})
    if old.get("q_per_req") != d["q_per_req"] or old.get("chain") != d["chain"]:
        eng = ((meta.get("regime") or {}).get("engine"))
        if isinstance(eng, dict):
            gone = sorted(k for k in eng if str(k).startswith("speculative_"))
            meta["regime"]["engine"] = {k: x for k, x in eng.items() if k not in gone}
            if gone and notes is not None:
                notes.append(f"draft variant {leg['leg']}: regime.engine {', '.join(gone)} dropped (the harness takes "
                             "the speculative settings from meta.mt.draft)")
    return meta


# new: MKDRAFT3-hb (build_variant(draft=): facts/draft.json of the variant, for its own declaration)
def draft_variant_facts(dst, meta, notes=None):
    """Rewrite the drafter variant ``dst``'s copy of ``facts/draft.json`` for the variant's ``meta.mt.draft``:
    ``q_per_req`` / ``chain`` (and ``num_steps`` = chain + 1 when it was the frozen chain + 1), the seed when the
    leg changes it (reuse off: ``{"reuse": false, "mechanism": null, "width": null}``; another width: ``width`` and
    ``index_kpool`` moved by the same amount, so the framework's rule width = index_topk + index_kpool - 1 still
    holds), ``num_reqs`` / ``widths`` of the variant grid and ``source.meta_mt_draft``. Every other captured fact is
    kept (the admission checks them). ``source.handback_variant`` records the rewrite. The frozen task's file is never
    written (a link / hard copy is replaced). None when the copy has no facts/draft.json (the admission refuses it)."""
    path = os.path.join(dst, "facts", "draft.json")
    body = _json(path)
    if not isinstance(body, dict):
        return None
    M = _mt()
    d = (M.mt_of(meta) or {}).get("draft") or {}
    new = json.loads(json.dumps(body))
    rec = {k: body.get(k) for k in ("q_per_req", "chain", "num_reqs", "widths", "seed")}
    rec = {"frozen": rec, "changed": []}
    for k in ("q_per_req", "chain"):
        if body.get(k) != d.get(k):
            new[k] = d.get(k)
            rec["changed"].append(k)
    if "chain" in rec["changed"] and isinstance(body.get("chain"), int) and body.get("num_steps") == body["chain"] + 1:
        new["num_steps"] = int(d["chain"]) + 1
        rec["changed"].append("num_steps")
    seed, fseed = d.get("seed") or {}, body.get("seed") if isinstance(body.get("seed"), dict) else {}
    if seed.get("reuse") is False and fseed.get("reuse") is not False:
        new["seed"] = {"reuse": False, "mechanism": None, "width": None}
        rec["changed"].append("seed")
    elif seed.get("reuse") is True and fseed.get("reuse") is True and seed.get("width") != fseed.get("width"):
        s = dict(fseed)
        if isinstance(s.get("width"), int) and isinstance(s.get("index_kpool"), int):
            s["index_kpool"] = s["index_kpool"] + int(seed["width"]) - s["width"]
        s["width"] = seed.get("width")
        new["seed"] = s
        rec["changed"].append("seed")
    grid = [e for e in M.deploy_grid(meta) if e["phase"] in DRAFT_PHASES]
    new["num_reqs"] = sorted({int(e["R"]) for e in grid})
    new["widths"] = {ph: sorted({int(e["T"]) for e in grid if e["phase"] == ph}) for ph in DRAFT_PHASES
                     if any(e["phase"] == ph for e in grid)}
    rec["changed"] += ["num_reqs", "widths", "source.meta_mt_draft"]
    src = dict(new.get("source") or {})
    src["meta_mt_draft"] = json.loads(json.dumps(d))
    src["handback_variant"] = rec
    new["source"] = src
    fdir = os.path.dirname(path)
    if os.path.islink(fdir):               # a linked facts dir: a real copy (never write into the frozen task)
        real = os.path.realpath(fdir)
        os.unlink(fdir)
        shutil.copytree(real, fdir, symlinks=False)
    if os.path.lexists(path):
        os.remove(path)
    _write_json(path, new)
    if notes is not None and [c for c in rec["changed"] if c in ("q_per_req", "chain", "num_steps", "seed")]:
        notes.append(f"draft variant: facts/draft.json rewritten for it ({', '.join(rec['changed'])})")
    return new


# new: MKDRAFT3-hb (the variant cases.json of a drafter leg: exactly its deployed grid, in order)
def draft_variant_case_problems(man, meta):
    M = _mt()
    try:
        grid = [e["sig"] for e in M.deploy_grid(meta)]
    except (M.CaseError, KeyError, TypeError, ValueError) as e:
        return [f"meta.mt: {e}"]
    cases = man.get("layer_cases") or []
    got = [c.get("sig") for c in cases]
    out = [] if got == grid else [f"cases {got} != the variant's deployed grid {grid}"]
    d = (M.mt_of(meta) or {}).get("draft") or {}
    for c in cases:
        ph = M.phase_of(c.get("regime"))
        q = d.get("q_per_req") if ph == DRAFT_EXTEND else 1
        if ph not in M.phases_of(meta) or ph not in DRAFT_PHASES or c.get("q_per_req") != q or \
                int(c.get("width") or 0) != int(c.get("num_reqs") or 0) * int(q or 0):
            out.append(f"case {c.get('sig')}: not a {ph} case of the variant (R x Q {q})")
    return out


# new: MKDRAFT3-hb (the drafter variant's admission: OLD's variant gate preflight, as variant_admission_problems)
def draft_variant_admission_problems(dst):
    """Why the drafter variant ``dst`` is not an admissible drafter task ([] = it is): the KUT judge's
    ``mt_cases.meta_problems`` on its meta and ``ut_gates.draft_fact_problems`` on its facts/draft.json."""
    meta = _json(os.path.join(dst, "meta.json"), {}) or {}
    body = _json(os.path.join(dst, "facts", "draft.json"))
    MT = _kut("mt_cases")
    return list(MT.meta_problems(meta)) + list(_kut("ut_gates").draft_fact_problems(body, meta, MT))


# new: MKDRAFT3-hb (layer_hooks.py DRAFT_HARNESS, read by AST: never imported)
def draft_harness_of(tree):
    """``(decl, why)``: the module-level ``DRAFT_HARNESS`` literal of a parsed layer_hooks.py, validated (schema
    ``DRAFT_HARNESS_SCHEMA``, ``drives`` a list of ``DRAFT_DRIVES`` names); ``why`` the refusal when absent or not
    that literal (fail closed: an unknown drive name refuses too)."""
    found = [st for st in tree.body if isinstance(st, ast.Assign) and
             any(isinstance(t, ast.Name) and t.id == DRAFT_HARNESS_KEY for t in st.targets)]
    if not found:
        return None, (f"layer_hooks.py declares no drafter harness ({DRAFT_HARNESS_KEY} = {{\"schema\": "
                      f"\"{DRAFT_HARNESS_SCHEMA}\", \"drives\": [...]}}): nothing says the task's harness can run a "
                      "drafter variant (the drafter capture harness)")
    if len(found) > 1:
        return None, f"layer_hooks.py assigns {DRAFT_HARNESS_KEY} {len(found)} times (one literal expected)"
    try:
        decl = ast.literal_eval(found[0].value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None, f"layer_hooks.py {DRAFT_HARNESS_KEY} is not a literal"
    if not isinstance(decl, dict) or decl.get("schema") != DRAFT_HARNESS_SCHEMA:
        return None, f"layer_hooks.py {DRAFT_HARNESS_KEY} is not a {DRAFT_HARNESS_SCHEMA} declaration"
    drives = decl.get("drives")
    if not isinstance(drives, list) or not all(isinstance(x, str) for x in drives):
        return None, f"layer_hooks.py {DRAFT_HARNESS_KEY}.drives is not a list of names"
    bad = [x for x in drives if x not in DRAFT_DRIVES]
    if bad:
        return None, f"layer_hooks.py {DRAFT_HARNESS_KEY}.drives names unknown drives {bad} (known {sorted(DRAFT_DRIVES)})"
    return decl, None


# new: MKDRAFT3-hb ("can really be run": items 3-5 of the section note; [] = the leg runs)
def draft_leg_readiness(handback, vtask, leg):
    """The missing items that keep the drafter leg ``leg`` (its built, admitted variant ``vtask``) from really
    running, each named precisely; [] when it can run."""
    out = []
    mine = os.path.join(handback, "kernel_src", DRAFT_STEP_RUNTIME)
    if not os.path.isfile(mine):
        out.append(f"the hand-back kernel_src has no {DRAFT_STEP_RUNTIME} (DraftGate / draft_route): no drafter "
                   "adapter routes a draft step")
    elif not os.path.isfile(LA_STEP_DRAFT) or _sha(mine) != _sha(LA_STEP_DRAFT):
        # MKDRAFT3-LFIX m1: the "[mk_step] skipped" records the fallback evidence reads are printed by this file; a
        # hand-back's own edited copy could print them without routing anything
        out.append(f"the hand-back kernel_src {DRAFT_STEP_RUNTIME} is not byte-identical to the layer_author runtime's "
                   f"(runtime/{DRAFT_STEP_RUNTIME}): the adapter's routing records would come from the hand-back's own "
                   "code")
    try:
        with open(os.path.join(vtask, "layer_hooks.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as e:
        return out + [f"the variant's layer_hooks.py cannot be read ({type(e).__name__}: {e})"]
    meta = _json(os.path.join(vtask, "meta.json"), {}) or {}
    try:
        F = _kut("family")
        need, have = list(F.required_hooks(vtask, meta)), F._module_level_names(tree)
    except Exception as e:  # noqa: BLE001  (fail closed: an unknown requirement admits nothing)
        out.append(f"the KUT hook requirement could not be evaluated ({type(e).__name__}: {e})")
    else:
        miss = [h for h in need if h not in have]
        stub = [h for h in need if h in have and hook_entry_is_stub(tree, h)]
        if miss:
            out.append(f"layer_hooks.py has no hook entry {miss} (KUT family.required_hooks: the drafter capture / "
                       "harness entries)")
        if stub:
            out.append(f"layer_hooks.py hook entry {stub} only raises NotImplementedError (an unported stub counts as "
                       "missing; the AST rule of probe.hook_phase_refusals)")
    decl, why = draft_harness_of(tree)
    if why:
        out.append(why)
    else:
        lack = [n for n in leg["needs"] if n not in decl["drives"]]
        if lack:
            out.append(f"the drafter harness ({DRAFT_HARNESS_KEY} in layer_hooks.py) does not drive {lack} ("
                       + "; ".join(f"{n}: {DRAFT_DRIVES[n]}" for n in lack) + ")")
    return out


# new: MKDRAFT3-LFIX m3 (probe.hook_phase_refusals' rule: a body -- docstrings aside -- that is one ``raise
# NotImplementedError[(...)]``; a module-level alias ``a = b`` of such a function too)
def hook_entry_is_stub(tree, name, _depth=0):
    """True when the module-level hook entry ``name`` of the parsed layer_hooks.py ``tree`` (its last binding) is a
    function whose body only raises NotImplementedError, or a plain-name alias of one."""
    node = None
    for st in tree.body:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == name:
            node = st
        elif isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in st.targets):
            node = st.value
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == name:
            node = st.value
        elif isinstance(st, (ast.ClassDef, ast.ImportFrom, ast.Import)) and name in (
                [st.name] if isinstance(st, ast.ClassDef) else [a.asname or a.name for a in st.names]):
            node = None
    if isinstance(node, ast.Name) and _depth < 8:
        return hook_entry_is_stub(tree, node.id, _depth + 1)
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    body = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(getattr(s, "value", None), ast.Constant))]
    if len(body) == 1 and isinstance(body[0], ast.Raise):
        exc = body[0].exc
        nm = exc.func if isinstance(exc, ast.Call) else exc
        return isinstance(nm, ast.Name) and nm.id == "NotImplementedError"
    return False


# new: MKDRAFT3-hb (the JSON records after a tag in a log: [mk_step] / [mk_guard])
def _tagged_records(text, tag):
    out, dec = [], json.JSONDecoder()
    for raw in str(text or "").splitlines():
        i = raw.find(tag + "{")
        if i < 0:
            continue
        try:
            d, _ = dec.raw_decode(raw[i + len(tag):])
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


# new: MKDRAFT3 (rank output of a drafter leg: the rank processes print the adapter's records; rank_exec copies their
# temp logs to $MK_KEEP_RANK_LOGS/<label> when set -- same name as KUT rank_exec.KEEP_RANK_LOGS_ENV)
KEEP_RANK_LOGS_ENV = "MK_KEEP_RANK_LOGS"
RANK_LOG_SUFFIXES = (".log", ".err", ".stderr", ".out")
# MKDRAFT3-LFIX m1: KUT rank_exec cuts a kept log above MK_KEEP_RANK_LOGS_MAX_MB (its middle, a marker in its place);
# a cap <= 0 copies the whole file. The drafter legs set 0, and a marker in a kept log refuses the evidence anyway
KEEP_RANK_LOGS_MAX_ENV = "MK_KEEP_RANK_LOGS_MAX_MB"
KEEP_RANK_LOGS_NO_CAP = "0"
RANK_LOG_CUT_RE = re.compile(r"\[\.\.\. \d+ bytes cut by " + KEEP_RANK_LOGS_MAX_ENV + r" \.\.\.\]")


# new: MKDRAFT3 integration (kept rank logs of a drafter leg)
def draft_rank_log_dir(log):
    return str(log) + ".ranks"


# new: MKDRAFT3 integration (kept rank logs of a drafter leg)
def _kept_rank_text(root):
    """Every kept rank log under ``root`` (sorted paths), concatenated; '' when there is none."""
    parts = []
    for dp, dns, fns in os.walk(root):
        dns.sort()
        for n in sorted(fns):
            if n.endswith(RANK_LOG_SUFFIXES):
                try:
                    with open(os.path.join(dp, n), errors="replace") as fh:
                        parts.append(fh.read())
                except OSError:
                    pass
    return "\n".join(parts)


# new: MKDRAFT3-hb (a fallback leg that PASSed: did the candidate adapter itself route it native?)
def draft_fallback_evidence(leg, log):
    """Why a PASSing fallback ``leg`` (log ``log``) is not proven native by the drafter adapter ([] = it is): no
    engaged ``[mk_guard]`` line; per candidate phase a ``[mk_step]`` skipped record of a step of that phase, or a
    static one (step null: the adapter's per-server refusal); a capture-first leg per phase a record with the
    capture-first reason (a static refusal proves nothing about capture). A harness that never called the adapter
    passes the comparison trivially and fails here."""
    try:
        with open(log, errors="replace") as fh:
            text = fh.read()
    except (OSError, TypeError) as e:
        return [f"its log cannot be read ({type(e).__name__}: {e}): the adapter's native routing is not proven"]
    text += "\n" + _kept_rank_text(draft_rank_log_dir(log))
    out = []
    if RANK_LOG_CUT_RE.search(text):
        out.append(f"a kept rank log was cut ({KEEP_RANK_LOGS_MAX_ENV}): a [mk_guard] / [mk_step] line may be missing")
    if any(r.get("event") == "engaged" for r in _tagged_records(text, GUARD_LOG_TAG)):
        out.append("the kernel engaged ([mk_guard] engaged) in a fallback leg")
    recs = [r for r in _tagged_records(text, STEP_LOG_TAG) if r.get("event") == "skipped"]
    axis = leg.get("axis")
    if axis is None:                     # a leg built before the axes existed: its name says it
        axis = "capture_first" if leg["leg"] == "fallback_capture_first" else (
            "num_reqs" if str(leg["leg"]).startswith("fallback_num_reqs") else None)
    cap = axis == "capture_first"
    static = [r for r in recs if r.get("step") is None] if axis in DRAFT_STATIC_AXES else []
    for p in leg["phases"]:
        mine = [r for r in recs if isinstance(r.get("step"), list) and r["step"][:1] == [p]
                and draft_record_matches(r["step"], p, leg, axis)]
        if cap:
            mine = [r for r in mine if r.get("reason") == DRAFT_CAPTURE_FIRST]
        if not mine and not static:
            out.append(f"no [mk_step] skipped record of a {p} step of the leg's shapes (R {leg.get('num_reqs')}"
                       + (f", Q {leg.get('q_per_req')}" if p == DRAFT_EXTEND else "") + ")"
                       + (f" with the reason {DRAFT_CAPTURE_FIRST!r}" if cap else
                          " (nor a static one)" if axis in DRAFT_STATIC_AXES else
                          " (a static whole-server refusal does not prove an R / capture leg)")
                       + ": the adapter's native routing was not observed")
    return out


# new: MKDRAFT3-LFIX m1 (a per-step "[mk_step]" record against the leg's varied shape)
def draft_record_matches(step, phase, leg, axis):
    """True when the record's step ``[phase, T, R, Q, ...]`` is one of the leg's shapes where it carries them: R in
    the leg's num_reqs (an R / capture-first leg: R required), Q the leg's q_per_req for a draft_extend (1 for a
    draft_decode), T = R x Q when both are given."""
    def num(k):
        v = step[k] if len(step) > k else None
        return v if isinstance(v, int) and not isinstance(v, bool) else None
    T, R, Q = num(1), num(2), num(3)
    want_q = leg.get("q_per_req") if phase == DRAFT_EXTEND else 1
    if R is None:
        if axis in ("num_reqs", "capture_first"):
            return False
    elif R not in (leg.get("num_reqs") or []):
        return False
    if Q is not None and isinstance(want_q, int) and Q != want_q:
        return False
    if T is not None and R is not None and Q is not None and T != R * Q:
        return False
    return True


# new: MKDRAFT3-hb (a boundary leg the gate passed: engagement proven, never satisfiable all native)
def draft_boundary_evidence(g):
    out = []
    checks = g.get("checks") if isinstance(g.get("checks"), dict) else {}
    for k in ("hollow", "census"):
        if not isinstance(checks.get(k), dict):
            out.append(f"the gate recorded no {k} leg: the kernel's engagement is not proven")
    eng = g.get("guard_engagement")
    v = eng.get("verdict") if isinstance(eng, dict) else None
    if v != "engaged":
        out.append(f"guard engagement {v!r}, not 'engaged': the drafter's kernel_src was not admitted")
    return out


# from: kernel_workflow/layer/scripts/handback.py:_by_q:2465 @044c6464
def _by_q(cases):
    """``[(phase, R, Q, ctx)]`` -> ``[(Q, [R..], [ctx..])]`` (one verify variant per Q: a task has one static Q)."""
    out = {}
    for _, r, q, c in cases:
        rs, cs = out.setdefault(int(q), ([], []))
        if r not in rs:
            rs.append(int(r))
        if c not in cs:
            cs.append(int(c))
    return [(q, sorted(rs), sorted(cs)) for q, (rs, cs) in sorted(out.items())]


# from: kernel_workflow/layer/scripts/handback.py:gpu_cases:2477 @044c6464
def gpu_cases(meta, support):
    """(fallback (width, ctxs), boundary (widths, ctxs)): a width just outside support.json at the smallest and the
    largest supported bucket; the extreme supported widths at the extreme supported buckets. The fallback runs both
    extreme buckets, like the boundary: a layer with its own DSA index-K cache has sequence checks only above the
    indexer's top-k (cases_sglang.sequence_cases refuses a task without such a context), and a fallback that never
    reaches the largest context would not see the native path there."""
    sw = sorted(support["widths"])
    ctxs = sorted(c for c in _ints(meta.get("context_buckets")) if c <= support["max_context"]) or [support["max_context"]]
    out_w = next((w for w in sorted(_ints(meta.get("widths"))) if w not in sw), None) or (max(sw) + 1)
    ext = _uniq([ctxs[0], ctxs[-1]])
    return (out_w, ext), (_uniq([sw[0], sw[-1]]), ext)


# new: MKCTX1 (the exact context boundary on the GPU): one token more than max_context never runs the kernel
def model_max_positions(meta):
    """The model's own maximum position (config.json max_position_embeddings, its text_config's), or None."""
    cfg = _json(os.path.join(str((meta or {}).get("model_path") or ""), "config.json"), {}) or {}
    for c in (cfg, cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}):
        v = c.get("max_position_embeddings")
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


# new: MKCTX1-5
def context_fallback_evidence(log):
    """Why a PASSing context-fallback leg (log ``log`` + its kept rank logs) is not proven native by the adapter's own
    claims ([] = it is): no engaged ``[mk_guard]`` line, and at least one ``[mk_step]`` skipped record with claim
    ``context`` (the eager step above max_context, or the capture whose bound is above it). A harness that never
    called the adapter passes the comparison trivially and fails here."""
    try:
        with open(log, errors="replace") as fh:
            text = fh.read()
    except (OSError, TypeError) as e:
        return [f"its log cannot be read ({type(e).__name__}: {e}): the context refusal is not proven"]
    text += "\n" + _kept_rank_text(draft_rank_log_dir(log))
    out = []
    if RANK_LOG_CUT_RE.search(text):
        out.append(f"a kept rank log was cut ({KEEP_RANK_LOGS_MAX_ENV}): a [mk_guard] / [mk_step] line may be missing")
    if any(r.get("event") == "engaged" for r in _tagged_records(text, GUARD_LOG_TAG)):
        out.append("the kernel engaged ([mk_guard] engaged) above max_context")
    if not any(r.get("event") == "skipped" and r.get("claim") == "context"
               for r in _tagged_records(text, STEP_LOG_TAG)):
        out.append("no [mk_step] skipped record with claim \"context\": the adapter's own context refusal was not "
                   "observed")
    return out


# from: kernel_workflow/layer/scripts/handback.py:gpu_check:2495 @044c6464 cut: stage_scaffold _lock_cmd / _run -> _run_unittest (the caller already holds the TP group lease: cold_verify runs under gpu_lock.sh group:); fuse_gate check --quick subprocess -> direct_gate.check(phase=optimize, quick=True); + variant_admission_problems before the verify legs (MKMTP); + MKDRAFT-4 a drafter support.json goes to gpu_check_draft (MKDRAFT3-hb: its own legs, run only when they can really run)
def gpu_check(handback, task, meta, support, work, fallback_tol=FALLBACK_TOL, run=None, gate=None, flat=None, *,
              meta_patch=None, gpu_ids="", contract=None):
    """§7.4 GPU part (module doc). ``run`` / ``gate`` / ``flat`` replace the unittest / fuse_gate calls / the K2 flat
    import (tests); with ``run`` replaced and no ``flat``, the flat import is skipped. A support.json with
    target_verify cases adds one fallback / boundary variant per verify Q (``gpu_verify_cases``; recorded under
    ``fallback.verify`` / ``boundary.verify``); a verify-only one has no decode legs."""
    work = os.path.abspath(work)
    os.makedirs(work, exist_ok=True)
    ks = os.path.join(handback, "kernel_src")
    dfb, dbd = gpu_draft_cases(meta, support)
    if dfb or dbd or set(support.get("phases") or []) & set(DRAFT_PHASES):
        return gpu_check_draft(handback, task, meta, support, work, fallback_tol, run, gate, flat,
                               meta_patch=meta_patch, gpu_ids=gpu_ids, contract=contract)
    vfb, vbd = gpu_verify_cases(meta, support)
    # MKCTX1: every leg stays within the harness maximum - 1 with the 2 steps the eager leg judges: a leg at Q whose
    # context leaves no room for them moves down to (maximum - 1) - 2Q (a fallback leg must still be refused for its
    # own reason -- width / Q / R -- never because its graphs run above the maximum)
    hm_ = harness_max_of(meta)
    lim_ = hm_ - 1 if hm_ else None

    def _fit(c, q):
        return int(c) if lim_ is None else min(int(c), lim_ - 2 * int(q))
    vfb = [(ph, r, q, _fit(c, q)) for ph, r, q, c in vfb]
    vbd = [(ph, r, q, _fit(c, q)) for ph, r, q, c in vbd]
    decode = DECODE in (support.get("phases") or [DECODE]) or not vfb
    cmc = cek = None
    if decode:
        (fw, fc), (bws, bcs) = gpu_cases(meta, support)
        fc, bcs = _uniq([_fit(c, 1) for c in fc]), _uniq([_fit(c, 1) for c in bcs])
        out = {"problems": [], "warnings": [], "work": work,
               "fallback": {"width": fw, "ctx": fc[0], "ctxs": list(fc), "tol": fallback_tol},
               "boundary": {"widths": bws, "ctxs": bcs}}
        if isinstance(support.get("max_context"), int) and not isinstance(support.get("max_context"), bool):
            # review MINOR-1: the decode phase's own maximum (max_context_by_phase) when the task has one
            cmc = int((_phase_max_contexts(meta, task) or {}).get(DECODE) or support["max_context"])
            cek = "context_length" if ((meta.get("regime") or {}).get("framework") or
                                       (meta.get("framework") or {}).get("name")) == "sglang" else "max_model_len"
            # review MAJOR-5: the leg's harness maximum = max_context + its recorded steps + 1, never above the model's
            # own maximum position; when no step above max_context fits there, none can exist: skipped, noted
            tsteps = int((_variant_template((_json(os.path.join(task, "cases.json"), {}) or {}).get("layer_cases") or [],
                                            DECODE) or {}).get("steps") or 7)
            mp = model_max_positions(meta)
            chm = min(cmc + tsteps + 1, mp) if mp else cmc + tsteps + 1
            if chm < cmc + 3:      # < 2 steps above max_context
                out["warnings"].append(f"gpu context fallback skipped: the model's maximum position {mp} leaves no "
                                       f"2 steps above max_context {cmc} (no server can compute them)")
                cmc = None
            else:
                out["fallback_context"] = {"width": bws[0], "ctx": cmc, "first_seq_len": cmc + 1, "tol": fallback_tol,
                                           "harness_max": chm}
    else:
        out = {"problems": [], "warnings": [], "work": work, "fallback": {"tol": fallback_tol}, "boundary": {}}
    vf = [{"q_per_req": q, "num_reqs": rs, "ctxs": cs, "cases": [list(c) for c in vfb if c[2] == q], "tol": fallback_tol,
           "dir": os.path.join(work, f"fallback_verify_q{q}")} for q, rs, cs in _by_q(vfb)]
    vb = [{"q_per_req": q, "num_reqs": rs, "ctxs": cs, "cases": [list(c) for c in vbd if c[2] == q],
           "dir": os.path.join(work, f"boundary_verify_q{q}")} for q, rs, cs in _by_q(vbd)]
    try:
        notes = []
        if decode:
            fdir = build_variant(task, ks, os.path.join(work, "fallback", "task"), [fw], list(fc), tol=fallback_tol,
                                 notes=notes, meta_patch=meta_patch)
            bdir = build_variant(task, ks, os.path.join(work, "boundary", "task"), bws, bcs, notes=notes,
                                 meta_patch=meta_patch)
            if cmc is not None:     # MKCTX1: one token more than max_context, harness maximum above it
                # review BLOCKER-1: no fresh sequence (decode from position 0: in support, it would run the kernel)
                cdir = build_variant(task, ks, os.path.join(work, "fallback_context", "task"), [bws[0]], [cmc],
                                     tol=fallback_tol, notes=notes, cap=chm - 1, spec_extra={"fresh_steps": 0},
                                     meta_patch=dict(meta_patch or {}, **{f"regime.engine.{cek}": chm}))
        for leg, tol in [(x, fallback_tol) for x in vf] + [(x, None) for x in vb]:
            leg["task"] = build_variant(task, ks, os.path.join(leg["dir"], "task"),
                                        sorted({r * leg["q_per_req"] for r in leg["num_reqs"]}), leg["ctxs"],
                                        tol=tol, notes=notes, meta_patch=meta_patch,
                                        verify={"q_per_req": leg["q_per_req"], "num_reqs": leg["num_reqs"]})
        out["warnings"] += notes
    except (ValueError, SystemExit, OSError) as e:
        out["problems"].append(f"gpu: could not build the variant tasks: {e}")
        return out
    # MKMTP M2-H3: every verify variant must be an admissible target_verify task on its own declaration before any GPU
    # leg runs it (OLD: the variant's gate preflight); a variant that is not is a problem, never skipped
    for leg in vf + vb:
        try:
            bad = variant_admission_problems(leg["task"])
        except Exception as e:  # noqa: BLE001  (fail closed: an admission that cannot run admits nothing)
            bad = [f"the admission check could not run ({type(e).__name__}: {e})"]
        if bad:
            leg["admission"] = bad
            out["problems"].append(f"gpu: verify variant {os.path.basename(leg['dir'])} is not an admissible "
                                   f"target_verify task: {bad[:3]}")
    if out["problems"]:
        return out
    if vf:
        out["fallback"]["verify"] = vf
    if vb:
        out["boundary"]["verify"] = vb
    run_is_given = run is not None
    if run is None:
        def run(d, log):
            return _run_unittest(d, log)
        if flat is None:
            def flat():
                return flat_import(handback, meta["candidate_bind"], meta["layer_kind"], stubs=False)
    if flat is not None:
        # K2: the flat import again in this (the GPU container's) env, nothing stubbed: every module must import
        fl = flat()
        out["flat_import"] = fl.get("record")
        out["problems"] += fl.get("problems") or []
        out["warnings"] += fl.get("warnings") or []
    if decode:
        r = run(fdir, os.path.join(work, "fallback.log"))
        out["fallback"].update({k: r.get(k) for k in ("correctness", "incomplete", "log", "no_verdict")})
        if r.get("no_verdict"):
            out["no_verdict"] = True
            out["problems"].append(f"no_verdict: gpu fallback: {r.get('incomplete')} (log {r.get('log')})")
        elif r.get("correctness") != "PASS":
            out["problems"].append(f"gpu fallback: width {fw} (outside support.json) is not native byte for byte at tol "
                                   f"{fallback_tol}: {r.get('correctness') or r.get('incomplete')} (log {r.get('log')})")
    if decode and cmc is not None:
        log = os.path.join(work, "fallback_context", "fallback_context.log")
        r = (run(cdir, log) if run_is_given else
             _run_unittest(cdir, log, extra_env={KEEP_RANK_LOGS_ENV: draft_rank_log_dir(log),
                                                 KEEP_RANK_LOGS_MAX_ENV: KEEP_RANK_LOGS_NO_CAP}))
        out["fallback_context"].update({k: r.get(k) for k in ("correctness", "incomplete", "log", "no_verdict")})
        what = f"context {cmc} + 1 (one token above max_context {cmc}, width {bws[0]})"
        if r.get("no_verdict"):
            out["no_verdict"] = True
            out["problems"].append(f"no_verdict: gpu fallback {what}: {r.get('incomplete')} (log {r.get('log')})")
        elif r.get("correctness") != "PASS":
            out["problems"].append(f"gpu fallback {what} is not native byte for byte at tol {fallback_tol}: "
                                   f"{r.get('correctness') or r.get('incomplete')} (log {r.get('log')})")
        else:
            out["problems"] += [f"gpu fallback {what}: {p}" for p in context_fallback_evidence(r.get("log") or log)]
    for leg in vf:
        what = f"target_verify R {leg['num_reqs']} x Q {leg['q_per_req']}"
        r = run(leg["task"], os.path.join(work, f"fallback_verify_q{leg['q_per_req']}.log"))
        leg.update({k: r.get(k) for k in ("correctness", "incomplete", "log", "no_verdict")})
        if r.get("no_verdict"):
            out["no_verdict"] = True
            out["problems"].append(f"no_verdict: gpu fallback: {what}: {r.get('incomplete')} (log {r.get('log')})")
        elif r.get("correctness") != "PASS":
            out["problems"].append(f"gpu fallback: {what} at contexts {leg['ctxs']} (outside support.json) is not "
                                   f"native byte for byte at tol {fallback_tol}: "
                                   f"{r.get('correctness') or r.get('incomplete')} (log {r.get('log')})")
    if gate is None:
        def gate(d, gout):
            ws = _gate().candidate_ws(d, ks, os.path.join(os.path.dirname(gout), "workspace"), {})
            g = _gate().check(d, ws, phase="optimize", contract=contract, meta_patch={},
                              work=os.path.join(os.path.dirname(gout), "gate_work"), gpu_ids=gpu_ids, quick=True)
            _write_json(gout, g)
            return g

    def first3(ps):
        ps = list(ps or [])
        return f"{ps[:3]}" + (f" (+{len(ps) - 3} more, {len(ps)} in all: gpu.boundary.problems)" if len(ps) > 3 else "")

    def legs(g, rec):
        # information only (the verdict below is unchanged): the hollow / census legs as the gate recorded them, and
        # a hollow leg that gave no verdict (the gate counts it as not PASS; its failure is otherwise invisible here)
        checks = g.get("checks") if isinstance(g.get("checks"), dict) else {}
        for leg in ("hollow", "census"):
            if isinstance(checks.get(leg), dict):
                row = dict(checks[leg])
                if isinstance(row.get("incomplete"), str):
                    row["incomplete"] = row["incomplete"][-800:]
                rec[leg] = row
        if g.get("warnings"):
            rec["warnings"] = g.get("warnings")
        hol = rec.get("hollow") or {}
        if hol and hol.get("correctness") not in ("PASS", "FAIL"):
            out["warnings"].append(f"gpu boundary: the hollow leg gave no verdict (exit {hol.get('exit')}): "
                                   f"{(hol.get('incomplete') or '')[-300:]} (log {hol.get('log')})")
        return [p for p in g.get("problems") or [] if str(p).startswith("no_verdict:")]
    if decode:
        g = gate(bdir, os.path.join(work, "boundary", "gate.json"))
        out["boundary"].update(ok=g.get("ok"), launches_per_layer=g.get("launches_per_layer"),
                               problems=g.get("problems"), gate=os.path.join(work, "boundary", "gate.json"))
        nv = legs(g, out["boundary"])
        if not g.get("ok") and (g.get("no_verdict") or nv):
            out["no_verdict"] = True
            out["problems"].append(f"no_verdict: gpu boundary: {first3(nv or g.get('problems') or ['no verdict'])}")
        elif not g.get("ok"):
            out["problems"].append(f"gpu boundary: the MonoKernel did not run (or failed) at widths {bws} x contexts {bcs}: "
                                   f"{first3(g.get('problems'))}")
        elif g.get("launches_per_layer") != 1:
            out["problems"].append(f"gpu boundary: {g.get('launches_per_layer')} launches per layer at the support boundary "
                                   "(the MonoKernel launches one)")
    for leg in vb:
        what = f"target_verify R {leg['num_reqs']} x Q {leg['q_per_req']} x contexts {leg['ctxs']}"
        gout = os.path.join(leg["dir"], "gate.json")
        g = gate(leg["task"], gout)
        leg.update(ok=g.get("ok"), launches_per_layer=g.get("launches_per_layer"), problems=g.get("problems"),
                   gate=gout)
        nv = legs(g, leg)
        if not g.get("ok") and (g.get("no_verdict") or nv):
            out["no_verdict"] = True
            out["problems"].append(f"no_verdict: gpu boundary: {what}: "
                                   f"{first3(nv or g.get('problems') or ['no verdict'])}")
        elif not g.get("ok"):
            out["problems"].append(f"gpu boundary: the MonoKernel did not run (or failed) at {what}: "
                                   f"{first3(g.get('problems'))}")
        elif g.get("launches_per_layer") != 1:
            out["problems"].append(f"gpu boundary: {g.get('launches_per_layer')} launches per layer at the support "
                                   f"boundary {what} (the MonoKernel launches one)")
    return out



# new: MKDRAFT3-hb (gpu_check of a drafter support.json: the drafter legs, built, admitted, refused or run)
def gpu_check_draft(handback, task, meta, support, work, fallback_tol=FALLBACK_TOL, run=None, gate=None, flat=None, *,
                    meta_patch=None, gpu_ids="", contract=None):
    """The drafter part of check --gpu (``gpu_draft_legs``; the section note above ``gpu_draft_legs``): every leg's
    variant is built and admitted (a failure is a problem), then its readiness is read (``draft_leg_readiness``); a
    leg that cannot really run is ``refused`` with the missing items and NO GPU leg runs (``out["refused"]``,
    problems prefixed ``DRAFT_LEGS_REFUSED``). Otherwise the fallback legs run the unittest at ``fallback_tol``
    (``run``) and must show the adapter's native routing (``draft_fallback_evidence``), and the boundary legs run the
    optimize gate quick (``gate``) and must show one launch per layer and the kernel's engagement
    (``draft_boundary_evidence``). ``run`` / ``gate`` / ``flat`` as in ``gpu_check`` (tests)."""
    work = os.path.abspath(work)
    os.makedirs(work, exist_ok=True)
    ks = os.path.join(handback, "kernel_src")
    out = {"problems": [], "warnings": [], "work": work, "fallback": {"tol": fallback_tol, "draft": []},
           "boundary": {"draft": []}}
    legs = gpu_draft_legs(meta, support)
    if not legs:
        out["problems"].append("gpu: a drafter support.json without a draft case: no draft leg can be computed")
        return out
    notes = []
    for leg in legs:
        leg["dir"] = os.path.join(work, leg["leg"])
        if leg["kind"] == "fallback":
            leg["tol"] = fallback_tol
        out["fallback" if leg["kind"] == "fallback" else "boundary"]["draft"].append(leg)
        if leg.get("refused"):
            continue
        try:
            leg["task"] = build_variant(task, ks, os.path.join(leg["dir"], "task"),
                                        sorted({int(c[1]) * int(c[2]) for c in leg["cases"]}), leg["ctxs"],
                                        tol=leg["tol"], notes=notes, meta_patch=meta_patch, draft=leg)
        except (ValueError, SystemExit, OSError, KeyError, TypeError) as e:
            out["problems"].append(f"gpu: could not build the draft variant {leg['leg']}: {e}")
            continue
        try:
            bad = draft_variant_admission_problems(leg["task"])
        except Exception as e:  # noqa: BLE001  (fail closed: an admission that cannot run admits nothing)
            bad = [f"the admission check could not run ({type(e).__name__}: {e})"]
        if bad:
            leg["admission"] = bad
            out["problems"].append(f"gpu: draft variant {leg['leg']} is not an admissible drafter task: {bad[:3]}")
            continue
        why = draft_leg_readiness(handback, leg["task"], leg)
        if why:
            leg["refused"] = why
    out["warnings"] += notes
    refused = [x for x in legs if x.get("refused")]
    if refused:
        out["refused"] = "draft legs"
        out["problems"] += [f"gpu: {DRAFT_LEGS_REFUSED}: {x['leg']} ({x['what']}): {'; '.join(x['refused'])}"
                            for x in refused]
    if out["problems"]:
        return out
    if run is None:
        def run(d, log):
            # MKDRAFT3: the adapter's [mk_step] / [mk_guard] lines are printed by the RANK processes, whose output
            # stays in per-rank temp logs; keep them next to the leg log (draft_fallback_evidence reads both)
            return _run_unittest(d, log, extra_env={KEEP_RANK_LOGS_ENV: draft_rank_log_dir(log),
                                                    KEEP_RANK_LOGS_MAX_ENV: KEEP_RANK_LOGS_NO_CAP})
        if flat is None:
            def flat():
                return flat_import(handback, meta["candidate_bind"], meta["layer_kind"], stubs=False)
    if flat is not None:
        fl = flat()
        out["flat_import"] = fl.get("record")
        out["problems"] += fl.get("problems") or []
        out["warnings"] += fl.get("warnings") or []
    for leg in out["fallback"]["draft"]:
        what = f"{leg['leg']} ({leg['what']})"
        # MKDRAFT3-LFIX m1: an earlier run's kept rank logs never count for this one (rank_exec adds a dir per run)
        shutil.rmtree(draft_rank_log_dir(os.path.join(work, f"{leg['leg']}.log")), ignore_errors=True)
        r = run(leg["task"], os.path.join(work, f"{leg['leg']}.log"))
        leg.update({k: r.get(k) for k in ("correctness", "incomplete", "log", "no_verdict")})
        if r.get("no_verdict"):
            out["no_verdict"] = True
            out["problems"].append(f"no_verdict: gpu fallback: {what}: {r.get('incomplete')} (log {r.get('log')})")
        elif r.get("correctness") != "PASS":
            out["problems"].append(f"gpu fallback: {what} is not native byte for byte at tol {fallback_tol}: "
                                   f"{r.get('correctness') or r.get('incomplete')} (log {r.get('log')})")
        else:
            ev = draft_fallback_evidence(leg, r.get("log"))
            if ev:
                leg["evidence"] = ev
                out["problems"].append(f"gpu fallback: {what}: PASS, but not proven native by the adapter: {ev[:3]} "
                                       f"(log {r.get('log')})")
    if gate is None:
        def gate(d, gout):
            ws = _gate().candidate_ws(d, ks, os.path.join(os.path.dirname(gout), "workspace"), {})
            g = _gate().check(d, ws, phase="optimize", contract=contract, meta_patch={},
                              work=os.path.join(os.path.dirname(gout), "gate_work"), gpu_ids=gpu_ids, quick=True)
            _write_json(gout, g)
            return g
    for leg in out["boundary"]["draft"]:
        what = f"{leg['leg']} ({leg['what']})"
        gout = os.path.join(leg["dir"], "gate.json")
        g = gate(leg["task"], gout)
        leg.update(ok=g.get("ok"), launches_per_layer=g.get("launches_per_layer"), problems=g.get("problems"),
                   gate=gout)
        nv = [p for p in g.get("problems") or [] if str(p).startswith("no_verdict:")]
        if not g.get("ok") and (g.get("no_verdict") or nv):
            out["no_verdict"] = True
            out["problems"].append(f"no_verdict: gpu boundary: {what}: {(nv or g.get('problems') or ['no verdict'])[:3]}")
        elif not g.get("ok"):
            out["problems"].append(f"gpu boundary: the MonoKernel did not run (or failed) at {what}: "
                                   f"{(g.get('problems') or [])[:3]}")
        elif g.get("launches_per_layer") != 1:
            out["problems"].append(f"gpu boundary: {g.get('launches_per_layer')} launches per layer at {what} (the "
                                   "MonoKernel launches one)")
        else:
            ev = draft_boundary_evidence(g)
            if ev:
                leg["evidence"] = ev
                out["problems"].append(f"gpu boundary: {what}: gate ok, but the kernel's engagement is not proven: "
                                       f"{ev}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# new in Module B: the accepting-verdict binding, the variant unittest runner and the cold-verify entry
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/stage_scaffold.py:LOCK_TIMEOUT_RE:187 @044c6464
LOCK_TIMEOUT_RE = re.compile(r"ERROR: (Failed to acquire GPU \S+ lock after|no free\+idle GPU in pool"
                             r"|GPU \S+ still shows foreign work after)"
                             r"|GPU_GROUP: FAIL GPU \d+ of TP group .* (still locked after|shows foreign work)")
# from: kernel_workflow/layer/scripts/stage_scaffold.py:IPC_FAULT_RE:192 @044c6464
IPC_FAULT_RE = re.compile(r"hipIpcOpenMemHandle\b.*invalid device pointer")
# from: kernel_workflow/layer/scripts/stage_scaffold.py:LOCK_TRIES:185 @044c6464
LOCK_TRIES = 4


# new: M2-H2 (S-20: what the accepting verdict judged)
def accepted_of(accepting):
    """``(kernel_src_sha, speedup, accepted_from)`` of the accepting verdict: ``verdict/optimize.json`` with status
    accepted (its winner) or ``verdict/direct.json`` (ok); (None, None, None) for anything else."""
    v = accepting if isinstance(accepting, dict) else {}
    if v.get("stage") == "optimize" or "winner" in v:
        w = v.get("winner") if isinstance(v.get("winner"), dict) else None
        if v.get("ok") and v.get("status") == "accepted" and w:
            return w.get("kernel_src_sha"), w.get("speedup"), "optimize"
        return None, None, None
    if v.get("ok"):
        return v.get("kernel_src_sha"), v.get("speedup"), "direct"
    return None, None, None


# new: M2-H2 (replaces OLD check's named-gate re-read, handback.py:1904-1934)
def bound_problems(ut, accepting, accepting_sha, gated, what):
    """ut_result.json is bound to the accepting cold verdict: the verdict passed (direct ok, or optimize accepted with
    a winner), it judged exactly the gated kernel_src sha, and ut_result.json names that verdict file by its sha256."""
    out = []
    sha, _, frm = accepted_of(accepting)
    if frm is None:
        out.append("ut_result.json: the accepting verdict is not a passing direct verdict or an accepted optimize "
                   "verdict")
        return out
    if sha != gated:
        out.append(f"the accepting {frm} verdict judged kernel_src sha {str(sha)[:12]}, {what} {str(gated)[:12]}")
    if not accepting_sha or ut.get("accepting_verdict_sha256") != accepting_sha:
        out.append(f"ut_result.json accepting_verdict_sha256 {str(ut.get('accepting_verdict_sha256'))[:12]} is not the "
                   f"accepting verdict's sha256 {str(accepting_sha)[:12]}")
    if ut.get("accepted_from") != frm:
        out.append(f"ut_result.json accepted_from {ut.get('accepted_from')!r} != {frm!r}")
    return out


# new: M2-H5 (OLD stage_scaffold._run + parse_unittest, cut to what the handback fallback leg reads; the caller
# already holds the TP group lease -- cold_verify runs under gpu_lock.sh group: -- so no lock is taken here)
def _run_unittest(task_dir, log, args=("--correctness",), extra_env=None):
    cmd = [sys.executable, "-B", os.path.join(task_dir, "unittest.py"), *args]
    env = dict(os.environ, PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1", MK_TASK_DIR=task_dir)
    env.update(extra_env or {})     # MKDRAFT3: drafter fallback legs keep the rank logs (MK_KEEP_RANK_LOGS)
    t0 = time.monotonic()
    fault = None
    for attempt in range(1, LOCK_TRIES + 1):
        p = subprocess.run(cmd, cwd=task_dir, env=env, capture_output=True, text=True)
        out = p.stdout + p.stderr
        fault = None if (p.returncode == 0 or "CORRECTNESS:" in out) else (
            "lock" if LOCK_TIMEOUT_RE.search(out) else "ipc" if IPC_FAULT_RE.search(out) else None)
        if not fault:
            break
    with open(log, "w") as fh:
        fh.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    r = {"exit": p.returncode, "correctness": None, "incomplete": None, "log": log, "no_verdict": False,
         "seconds": round(time.monotonic() - t0, 1)}
    for ln in p.stdout.splitlines():
        if ln.startswith("CORRECTNESS:"):
            r["correctness"] = ln.split(":", 1)[1].strip()
        elif "INCOMPLETE" in ln.split(":", 1)[0] or ln.startswith(("INTEGRITY:", "GPU_GROUP:")):
            r["incomplete"] = ln[:600]
    if fault:
        r["no_verdict"] = True
        r["incomplete"] = f"no verdict: {'the GPU lock was not acquired' if fault == 'lock' else 'hipIpcOpenMemHandle failed'} in {LOCK_TRIES} runs"
    elif r["correctness"] is None and r["incomplete"] is None:
        r["incomplete"] = f"exit {p.returncode} without a CORRECTNESS line: {(p.stdout + p.stderr)[-400:]}"
    return r


# new: M2-H2 (the cold-verify entry of stage final, INTERFACE §4)
def verify_final(handback, task, *, accepting, accepting_sha, contract, meta_patch, work, gpu_ids, gpu=True):
    """The stage ``final`` body: ``check`` (CPU) then, when the CPU checks pass, ``gpu_check`` (fallback outside
    support.json at FALLBACK_TOL, boundary widths through the optimize gate quick). ``ok == not problems``."""
    r = check(handback, task, gpu=gpu, work=os.path.join(os.path.abspath(work), "handback_gpu"),
              contract=contract, accepting=accepting, accepting_sha=accepting_sha, meta_patch=meta_patch,
              gpu_ids=gpu_ids)
    ks = os.path.join(handback, "kernel_src")
    sha = FG.tree_sha(ks) if os.path.isdir(ks) else None
    _, _, frm = accepted_of(accepting)
    support = _json(os.path.join(handback, "support.json"))
    gpu_part = r.get("gpu")
    body = {"ok": not r["problems"], "problems": list(r["problems"]), "warnings": list(r["warnings"]),
            "handback": os.path.abspath(handback), "kernel_src_sha": sha, "support": support, "accepted_from": frm,
            "refusals_added": r.get("refusals_added") or [], "lhbnc": r.get("lhbnc"),
            "checks": {"cpu": {"ok": not [p for p in r["problems"] if not str(p).startswith(("gpu", "no_verdict"))],
                               "flat_import": r.get("flat_import")},
                       "gpu": gpu_part}}
    if r.get("no_verdict"):
        body["no_verdict"] = True
    return body
