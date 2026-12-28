#!/usr/bin/env python3
# ported from: kernel_workflow/layer/scripts/ut_manifest.py @044c6464 (generate_prefix:557, compress_cases:523, sig_of:93,
# constants :52-58) + prefix_topk_guard.ptk_manifest_stamp:393; changes: writes <task>/cases.json (D-4) instead of
# returning ut_manifest.json; the MT grid / cases come from layer/judge/mt_cases.py (OLD: scripts/mt_cases.py); the
# generator stamps hash the files in <task>/hooks/ (OLD: the task root, else the scripts tree); prefix_live / synth_ref
# versions are read from <task>/hooks/prefix_live.py and <task>/mk_ut/synth_ref.py; the returned-top-k / r1 / prefix
# top-k declarations are read from <task>/layer_hooks.py (OLD: vendored files / generated cases.py); the vLLM
# target_verify tv1 stamp (_vllm_tv_identity:224) hashes <task>/hooks/ (OLD: the task when it held every file, else the
# scripts tree; here missing files refuse); the SGLang DeepSeek-V4 stamp (sgl_dsv4) hashes <task>/hooks/ likewise;
# tv2 / stk1 / SGLang DSv4 c0 / mhc generations are refused (not ported). UNPINNED
# method tool (the judge re-checks cases.json: S14).
"""Write ``<task>/cases.json`` (``mk.ut_manifest/1``) exactly as OLD ``freeze_layer capture`` did through
``ut_manifest.generate_prefix`` -- the deployed grid, ``freeze_spec.steps - 1`` recorded steps per case (the first
token of a run is the prefill), seeds ``seed + k`` in grid order, the text token source, the uniform workload, and
the generator stamps the live reference cache key hashes.

  python3 -B layer/tools/write_cases.py --task T [--steps N] [--tokens text|random_ids] [--seed 0]
                                        [--weights-source checkpoint|seeded] [--compress-ratios R,..] [--print]

CPU only (no framework import); run it after scaffold and after the hooks/ package and layer_hooks.py are in place
(their bytes are stamped), BEFORE ``mkut.py run --step capture``. Re-run it after any edit of a stamped hooks/ file
(the stamp is in the reference cache key: a stale stamp is a stale reference). Grid (OLD order): an MT task
(``meta.mt``) takes ``mt_cases.deploy_grid`` (uniform decode widths x buckets, then the decode mixes, then the
verify grid); any other task widths x contexts. ``--print`` writes nothing and prints the manifest. An SGLang
DeepSeek-V4 task (``meta.layer_harness`` ``cases_sglang_dsv4_mt`` / ``meta.sgl_dsv4``) also gets ``generator.sgl_dsv4``
(the hooks/ bytes of ``sgl_dsv4.FILES``), after OLD's DSv4 refusals: no MT phases, the top-k harness, gfx95x / another
KV format, a ratio outside 4 / 128 (ratio 0: DS-I10), a c128 grid whose compressed-entry write no check sees, the
not-ported c0 / fused-mHC opt-ins (``meta.sgl_c0`` / ``meta.sgl_mhc``).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LAYER, "judge")

SCHEMA = "mk.ut_manifest/1"
DIMS = ["regime", "width", "ctx"]
DEFAULT_STEPS = 7          # freeze_spec --steps 8 records 7 decode calls per (ctx, width) (the first is prefill)
MIN_STEPS = 4              # DecoderCases.min_seq_steps
EAGER_PER_SIG = 2          # DecoderCases.eager_per_sig
SEQ_STEPS = 5              # DecoderCases.seq_steps
TOKEN_KINDS = ("random_ids", "text")
PREFIX_WEIGHTS = ("checkpoint", "seeded")
TOPK_FILES = ("topk_out.py", "cases_sglang_topk.py")      # topk_out.FILES
# prefix_topk_guard (GLM-I11): the stamp of rule logit_desc_index_asc v1; src_sha256 = sha256 of OLD
# prefix_topk_guard.REGISTRY[1] (the block the 2-pool shim carries verbatim)
PTK_STAMP = {"rule": "logit_desc_index_asc", "version": 1,
             "src_sha256": "56feefc6674bcdaf1a2d2f74c2fe53e7515c173f7ae0395ce83f57bb00167a4d"}
NOT_PORTED = {"vllm_tv2": "the tv2 add-on",
              "sgl_dsv4": "SGLang DeepSeek-V4 generation (sgl_dsv4)", "consumer_topk": "vLLM stk1 generation",
              "guard_record": "the grec1 recorder"}


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _sha_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def mt_module():
    """layer/judge/mt_cases.py (OLD generate_prefix's ``_mt()``: the scripts tree's mt_cases)."""
    return sys.modules.get("_wc_mt_cases") or _load("_wc_mt_cases", os.path.join(JUDGE, "mt_cases.py"))


def sig_of(width, ctx, tag=None):
    return f"w{int(width)}_ctx{int(ctx)}" + (f"_{tag}" if tag else "")


# ---------------------------------------------------------------------------------------------------------------
# SGLang DeepSeek-V4 (sgl_dsv4): the generator stamp of its recorder / generator / harness files + the scaffold-time
# refusals OLD freeze_layer gave a DSv4-SGLang task (MKUT8 T05). Every other task: nothing loaded, manifest unchanged.
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/ut_manifest.py:SGL_DSV4_FILES:150 @044c6464 (+ SGL_DSV4_HARNESS:151,
# SGL_DSV4_META_KEY:152; == hooks/sgl_dsv4.FILES / HARNESS / META_KEY, tests pin them)
SGL_DSV4_FILES = ("sgl_dsv4.py", "layer_capture_sglang_dsv4.py", "prefix_live_sglang_dsv4.py", "cases_sglang_dsv4_mt.py")
SGL_DSV4_HARNESS = "cases_sglang_dsv4_mt"
SGL_DSV4_META_KEY = "sgl_dsv4"
# from: kernel_workflow/layer/scripts/freeze_layer.py:SGL_DSV4_NEEDS_MT:1905 @044c6464
SGL_DSV4_NEEDS_MT = "DSv4 SGLang layers are frozen with the MT harness: declare --phases decode[,target_verify]"
# new: MKUT8 T05 -- the opt-in DSv4 generations OLD composed on this one (init --sgl-dsv4-ratio0 / --sgl-dsv4-fused-mhc
# -> meta.sgl_c0 / meta.sgl_mhc, OLD cases_sglang_c0 / cases_sglang_mhc META_KEY): not ported, refused
SGL_DSV4_NOT_PORTED = {"sgl_c0": "the SGLang DeepSeek-V4 ratio-0 generation (DS-I10 c0, cases_sglang_c0)",
                       "sgl_mhc": "the SGLang DeepSeek-V4 fused-mHC generation (DS-I12 mhc1, cases_sglang_mhc)"}
del NOT_PORTED[SGL_DSV4_META_KEY]       # ported: sgl_dsv4_identity below


# new: MKUT8 T05 (OLD ut_manifest._sgl_dsv4:155 loaded the scripts tree's copy; here the task's hooks/ copy)
def sgl_dsv4_module(hooks):
    """``<task>/hooks/sgl_dsv4.py`` (the SGLang DeepSeek-V4 harness registry, stdlib-only import), by path."""
    return _load("_wc_sgl_dsv4", os.path.join(hooks, "sgl_dsv4.py"))


# from: kernel_workflow/layer/scripts/freeze_layer.py:_declares_sgl_dsv4:462 @044c6464 (== sgl_dsv4.declared; OLD
# ut_manifest._sgl_dsv4_files:236 also took a task that holds any of the files: every SGLang task's hooks/ holds them
# now, so the meta declaration alone decides, as for mt_cases / topk_out / r1)
def _declares_sgl_dsv4(meta):
    """The meta names the SGLang DeepSeek-V4 harness or carries its block (== sgl_dsv4.declared; not loaded)."""
    m = meta if isinstance(meta, dict) else {}
    return m.get("layer_harness") == SGL_DSV4_HARNESS or SGL_DSV4_META_KEY in m


# from: kernel_workflow/layer/scripts/freeze_layer.py:sgl_dsv4_topk_refusal:1963 @044c6464
def sgl_dsv4_topk_refusal(topk):
    """The refusal of a DSv4-SGLang layer that would run a top-k harness ``topk``."""
    return (f"DSv4 SGLang layer whose forward returns its own top-k ({topk}): no DSv4 top-k harness "
            "(not modelled)")


# new: MKUT8 T05 (OLD freeze_layer._model_config:421)
def _model_config(model):
    cfg = (_json(os.path.join(model, "config.json"), {}) or {}) if model else {}
    return dict(cfg, **(cfg.get("text_config") or {}))


# new: MKUT8 T05 -- the representative layer's compress ratio: meta.sgl_dsv4 (tools/deploy_meta.py) else config.json
def sgl_dsv4_ratio(D, meta):
    blk = meta.get(SGL_DSV4_META_KEY)
    crl = blk.get("compress_ratio_of_layer") if isinstance(blk, dict) else None
    if not isinstance(crl, dict):
        crl = D.meta_block(_model_config(meta.get("model_path")), gfx="")["compress_ratio_of_layer"]
    idx = meta.get("representative_index")
    return None if idx is None else crl.get(str(int(idx)))


# from: kernel_workflow/layer/scripts/freeze_layer.py:Freeze._sgl_dsv4_refusal:2622 @044c6464 cut: on the meta
# (scaffold wrote meta.mt / layer_harness from freeze_spec) + the ratio refusal of sgl_dsv4_ratio_refusal:5809 (DS-I10,
# representative layer) + sgl_dsv4.meta_problems (gfx95x / KV format) + the not-ported c0 / mhc opt-ins
def sgl_dsv4_refusal(task, meta, spec, M, shim, D):
    """Why ``task`` cannot be generated as a DSv4-SGLang one (None = it can): an opt-in generation not ported, a task
    that is not SGLang, a hooks/ package without ``sgl_dsv4.FILES``, no MT phases (``SGL_DSV4_NEEDS_MT``), the
    returned-top-k harness, a malformed ``meta.sgl_dsv4`` (gfx95x layouts, KV format), a ratio outside
    ``sgl_dsv4.RATIOS`` (ratio 0: DS-I10), or a c128 grid whose compressed-entry write no check sees
    (``sgl_dsv4.c128_grid_problems``, OLD ``sgl_dsv4_c128_refusal``: the freeze_spec steps)."""
    for k, what in SGL_DSV4_NOT_PORTED.items():
        if k in meta:
            return f"meta.{k} declared: {what} is not ported"
    if _framework(meta, spec) != "sglang":
        return f"meta declares the {SGL_DSV4_HARNESS} harness on framework {_framework(meta, spec)!r} (SGLang only)"
    hooks = os.path.join(task, "hooks")
    miss = [f for f in SGL_DSV4_FILES if not os.path.isfile(os.path.join(hooks, f))]
    if miss:
        return (f"the DSv4 harness is declared but {hooks} lacks {miss}: run "
                f"python3 -B layer/tools/vendor_hooks.py --fw sglang --task {task} --proven (DSv4 is not in the tree)")
    if M is None:
        return SGL_DSV4_NEEDS_MT
    if "cases_sglang_topk" in shim:
        return sgl_dsv4_topk_refusal("cases_sglang_topk")
    bad = D.meta_problems(meta) if SGL_DSV4_META_KEY in meta else []
    if bad:
        return f"meta.{SGL_DSV4_META_KEY}: {bad}"
    ratio = sgl_dsv4_ratio(D, meta)
    if ratio is None:       # unreadable ratio: cannot prove the c128 write is seen (fail closed, not deferred)
        return (f"DSv4 SGLang layer: config.json compress_ratios has no entry for layer "
                f"{meta.get('representative_index')}: the compressed-entry write coverage cannot be checked")
    if ratio not in D.RATIOS:
        return (f"{D.DSV4_KV}: layer {meta.get('representative_index')} compress_ratio {ratio!r} not in "
                f"{list(D.RATIOS)} (only c4 / c128 layers modelled; ratio 0: DS-I10, the c0 generation is not "
                "ported): freeze this kind on vLLM")
    bad = D.c128_grid_problems(M.deploy_grid(meta), ratio=ratio, steps=int(spec.get("steps", 8)))
    return ("DSv4 SGLang layer: " + "; ".join(bad)) if bad else None


# from: kernel_workflow/layer/scripts/ut_manifest.py:generate_prefix:626 @044c6464 cut: the sgl_dsv4 stamp only, from
# <task>/hooks/ (OLD: the task when it vendored every file, else the scripts tree); refusals before it
def sgl_dsv4_identity(task, meta, spec, M, shim):
    """``generator.sgl_dsv4`` (``sgl_dsv4.identity(<task>/hooks)``) of a task whose meta declares the DSv4 harness;
    None for every other task (nothing loaded). ValueError on ``sgl_dsv4_refusal``."""
    if not _declares_sgl_dsv4(meta):
        return None
    hooks = os.path.join(task, "hooks")
    D = sgl_dsv4_module(hooks) if os.path.isfile(os.path.join(hooks, "sgl_dsv4.py")) else None
    why = sgl_dsv4_refusal(task, meta, spec, M, shim, D) if D is not None else \
        (f"the DSv4 harness is declared but {hooks}/sgl_dsv4.py is missing: run "
         f"python3 -B layer/tools/vendor_hooks.py --fw sglang --task {task} --proven (DSv4 is not in the tree)")
    if why:
        raise ValueError(why)
    if (D.FILES, D.HARNESS, D.META_KEY) != (SGL_DSV4_FILES, SGL_DSV4_HARNESS, SGL_DSV4_META_KEY):
        raise ValueError(f"{hooks}/sgl_dsv4.py FILES / HARNESS / META_KEY differ from this tool's")
    return D.identity(hooks)


def compress_cases(contexts, widths, ratios, steps, seed0):
    """OLD ``compress_cases``: the DeepSeek-V4 compress-edge run (history c0 - 1 at the smallest bucket c0, whose
    first decode step closes a compression group). Correctness only."""
    out = []
    c0, w0 = min(contexts), min(widths)
    rs = sorted({int(r) for r in ratios or [] if int(r) > 1})
    if not rs:
        return out
    for r in rs:
        if c0 % r:
            raise ValueError(f"context bucket {c0} is not a multiple of the compress ratio {r}")
    out.append({"sig": sig_of(w0, c0 - 1, "compressedge"), "regime": "decode", "width": w0, "ctx": c0 - 1,
                "steps": steps, "seeds": [seed0 + 1000], "roles": ["correctness"], "boundary": "compress_edge",
                "residues": {str(r): (c0 - 1) % r for r in rs}})
    return out


# from: kernel_workflow/layer/scripts/ut_manifest.py:VLLM_TV_META_KEY:175 @044c6464 (+ VLLM_TV_REGISTRY:176,
# VLLM_TV_FILES:177; == hooks/cases_vllm_tv.META_KEY / REGISTRY / FILES, tests pin them)
VLLM_TV_META_KEY = "vllm_tv"
VLLM_TV_REGISTRY = "cases_vllm_tv.py"
VLLM_TV_FILES = ("cases_vllm_tv.py", "vllm_tv_guard.py", "fw_vllm_tv.py", "prefix_live_vllm_tv.py")


# from: kernel_workflow/layer/scripts/ut_manifest.py:_vllm_tv:180 @044c6464 cut: the registry is <task>/hooks/cases_vllm_tv.py
def _vllm_tv(hooks):
    """<task>/hooks/cases_vllm_tv.py (the vLLM target_verify generation registry, stdlib-only import), by path."""
    return _load("_wc_vllm_tv", os.path.join(hooks, VLLM_TV_REGISTRY))


# from: kernel_workflow/layer/scripts/ut_manifest.py:_vllm_tv_identity:224 @044c6464 cut: identity of <task>/hooks/ (OLD:
# the task when it held every FILE, else the scripts tree); a declared task without every FILE in hooks/ is refused
def vllm_tv_identity(task, meta):
    """``generator.vllm_tv`` of a task whose meta declares the vLLM target_verify generation (DESIGN 2.8):
    ``cases_vllm_tv.identity(<task>/hooks)``; None without loading the registry for every other task (its manifest
    unchanged). ValueError when the meta declares it and hooks/ lacks one of its files or the registry's static
    ``problems`` (another generation, framework, phases, layer_harness, layer_hooks.py without the prelude)."""
    if VLLM_TV_META_KEY not in (meta or {}):
        return None
    hooks = os.path.join(task, "hooks")
    miss = [f for f in VLLM_TV_FILES if not os.path.isfile(os.path.join(hooks, f))]
    if miss:
        raise ValueError(f"meta.{VLLM_TV_META_KEY} declared but {hooks} lacks {miss}: run "
                         f"python3 -B layer/tools/vendor_hooks.py --fw vllm --task {task} --proven (tv1 is not in the tree)")
    R = _vllm_tv(hooks)
    if not R.declared(meta):
        raise ValueError(f"meta.{VLLM_TV_META_KEY} {meta[VLLM_TV_META_KEY]!r} is not generation {R.GEN!r}")
    bad = R.problems(meta, task)
    if bad:
        raise ValueError(f"meta.{VLLM_TV_META_KEY}: {bad}")
    return R.identity(hooks)


# new: MKDRAFT3 G3 -- a DRAFTER task's capture harness (hooks/, vendored with the drafter extras) is stamped like the
# other generators: generator.<fw>_draft = its identity() (version + sha256 of the drafter files), so an edit of any of
# them changes the reference key; a drafter task without it is refused (its capture could not record the draft facts)
DRAFT_HARNESS = {"sglang": "draft_capture_sglang.py"}


def draft_identity(task, meta, M, fw):
    """``(stamp key, identity)`` of a drafter task's capture harness (``hooks/<DRAFT_HARNESS[fw]>`` ``identity``);
    None for every other task (nothing loaded). ValueError when the drafter task lacks the harness / its files."""
    if M is None or not callable(getattr(M, "is_draft_meta", None)) or not M.is_draft_meta(meta):
        return None
    hooks = os.path.join(task, "hooks")
    name = DRAFT_HARNESS.get(fw)
    if name is None:
        raise ValueError(f"a drafter task on framework {fw!r}: no drafter capture harness (DRAFT_HARNESS: "
                         f"{sorted(DRAFT_HARNESS)})")
    if not os.path.isfile(os.path.join(hooks, name)):
        raise ValueError(f"a drafter task without {hooks}/{name}: run python3 -B layer/tools/vendor_hooks.py --fw {fw} "
                         f"--task {task}")
    H = _load(f"_wc_{name[:-3]}", os.path.join(hooks, name))
    try:
        return f"{fw}_draft", H.identity(hooks)
    except (OSError, ValueError) as exc:
        raise ValueError(f"drafter capture harness: {exc}") from None


def _framework(meta, spec):
    return ((meta.get("framework") or {}).get("name")) or ((meta.get("regime") or {}).get("framework")) \
        or (spec.get("framework") if isinstance(spec.get("framework"), str) else
            (spec.get("framework") or {}).get("name")) or "vllm"


# new: MKCTX1 (USER_DECISIONS 2026-12-24 22:07, option 1): ``freeze_spec.max_seq_len`` N = max_context, the largest
# post-step seq_len any recorded (hence judged) step may have; the harness and the server run with N + 1 (no step of
# a server reaches its flag). Every case records min(steps, (N - ctx) / Q) steps: no recorded step exceeds N, and a
# bucket at N - 2Q records 2 steps whose second (an eager-judged step: EAGER_PER_SIG 2) is exactly N.
def cap_cases(cases, cap, eager=EAGER_PER_SIG):
    """``cases`` with each one's ``steps`` capped at ``cap`` (None: unchanged). ValueError: a case that starts above
    ``cap``, one left with fewer than EAGER_PER_SIG steps (never judged by the eager leg), or no case whose last
    step reaches ``cap`` (the maximum would not be checked)."""
    if cap is None:
        return cases
    cap = int(cap)
    out, top, judged_top = [], 0, 0
    for c in cases:
        q = int(c.get("q_per_req") or 1)
        ctx = max(int(x) for x in c["ctx_list"]) if c.get("ctx_list") else int(c["ctx"])
        if ctx + q > cap:
            raise ValueError(f"case {c['sig']}: ctx {ctx} + {q} is above max_seq_len {cap}")
        n = min(int(c["steps"]), (cap - ctx) // q)
        if n < EAGER_PER_SIG:
            raise ValueError(f"case {c['sig']}: {n} step(s) below max_seq_len {cap}, fewer than the {EAGER_PER_SIG} the "
                             "eager leg judges: move the bucket down")
        top = max(top, ctx + n * q)
        judged_top = max(judged_top, ctx + min(n, int(eager)) * q)        # the eager leg judges the first ``eager``
        out.append(dict(c, steps=n))
    if top != cap:
        raise ValueError(f"no case reaches max_seq_len {cap} (largest recorded seq_len {top}): the maximum would not "
                         "be checked -- move the largest bucket to max_seq_len - 2 x Q")
    if judged_top != cap:
        raise ValueError(f"no eager-judged step reaches max_seq_len {cap} (largest judged seq_len {judged_top}, eager "
                         f"steps per case {eager}): the maximum would not be checked -- move the largest bucket to "
                         "max_seq_len - 2 x Q")
    return out


def generate(task, *, steps=None, seed=0, tokens="text", weights_source="checkpoint", compress_ratios=None):
    """OLD ``generate_prefix`` for a new-layout task. Raises ValueError on anything OLD refused."""
    task = os.path.abspath(task)
    hooks = os.path.join(task, "hooks")
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    for k, what in NOT_PORTED.items():
        if k in meta:
            raise ValueError(f"meta.{k} declared: {what} is not ported (its generator stamp is unknown here)")
    contexts = [int(c) for c in meta.get("context_buckets") or spec.get("contexts") or []]
    widths = [int(w) for w in meta.get("widths") or spec.get("widths") or [1]]
    if not contexts:
        raise ValueError("no context buckets (meta.context_buckets / freeze_spec.contexts)")
    if tokens not in TOKEN_KINDS:
        raise ValueError(f"token source {tokens!r} not in {TOKEN_KINDS}")
    if weights_source not in PREFIX_WEIGHTS:
        raise ValueError(f"weights source {weights_source!r} not in {PREFIX_WEIGHTS}")
    steps = int(steps if steps is not None else (int(spec["steps"]) - 1 if spec.get("steps") else DEFAULT_STEPS))
    if steps < MIN_STEPS:
        raise ValueError(f"{steps} steps per run: the sequence check needs at least {MIN_STEPS}")
    cases, k = [], 0
    M = mt_module() if meta.get("mt") is not None else None
    if M is not None and M.mt_of(meta) is None:
        M = None
    if M is not None:
        bad = M.meta_problems(meta)
        if bad:
            raise ValueError(f"meta.mt: {bad}")
        for e in M.deploy_grid(meta):
            cases.append(M.make_case(e["phase"], e["R"], e["Q"], e["ctx_list"], steps=steps, seeds=[int(seed) + k]))
            k += 1
        if compress_ratios and M.DECODE not in M.phases_of(meta):
            raise ValueError("compress-edge cases are decode cases: the task declares no decode phase (meta.mt.phases)")
    else:
        for w in widths:
            for c in contexts:
                cases.append({"sig": sig_of(w, c), "regime": "decode", "width": w, "ctx": c, "steps": steps,
                              "seeds": [int(seed) + k], "roles": ["timing", "correctness"]})
                k += 1
    _shim = open(os.path.join(task, "layer_hooks.py")).read() if os.path.isfile(os.path.join(task, "layer_hooks.py")) else ""
    cases = cap_cases(cases, spec.get("max_seq_len"), _eager_per_sig(_shim))
    cases += compress_cases(contexts, widths, compress_ratios, steps, int(seed))
    wl = meta.get("workload") if isinstance(meta.get("workload"), dict) else {}
    weights = dict(wl["weights"]) if wl.get("weights") else None
    tp = int(meta.get("tp") or 1)
    for f in ("prefix_live.py",):
        if not os.path.isfile(os.path.join(hooks, f)):
            raise ValueError(f"{hooks}/{f} missing: materialise the hooks/ package first ("
                             f"python3 -B layer/tools/vendor_hooks.py --fw <vllm|sglang> --task {task}; a bare "
                             "cp -r of layer/examples/<fw>/hooks lacks the shared files)")
    PL = _load("_wc_prefix_live", os.path.join(hooks, "prefix_live.py"))
    SR = _load("_wc_synth_ref", os.path.join(task, "mk_ut", "synth_ref.py"))
    gen = {"script": "prefix_live.py", "version": PL.VERSION, "synth_ref": SR.GENERATOR_VERSION}
    shim = ""
    if os.path.isfile(os.path.join(task, "layer_hooks.py")):
        with open(os.path.join(task, "layer_hooks.py")) as fh:
            shim = fh.read()
    if _framework(meta, spec) == "sglang":
        PLS = _load("_wc_prefix_live_sglang", os.path.join(hooks, "prefix_live_sglang.py"))
        gen["sglang"] = PLS.identity(hooks)
        if "cases_sglang_topk" in shim:     # U3: the returned-top-k harness (OLD: the task vendored its files)
            gen["sglang_topk"] = {f: _sha_file(os.path.join(hooks, f)) for f in TOPK_FILES
                                  if os.path.isfile(os.path.join(hooks, f))}
    dsv4 = sgl_dsv4_identity(task, meta, spec, M, shim)     # SGLang DeepSeek-V4 only (meta declares the harness)
    if dsv4 is not None:
        gen[SGL_DSV4_META_KEY] = dsv4
    if M is not None:
        gen["mt"] = M.identity(hooks)
    dr = draft_identity(task, meta, M, _framework(meta, spec))     # a drafter task only (meta.mt mk.mt/2)
    if dr is not None:
        gen[dr[0]] = dr[1]
    tv = vllm_tv_identity(task, meta)       # vLLM target_verify tv1 (meta.vllm_tv declared); None for every other task
    if tv is not None:
        gen[VLLM_TV_META_KEY] = tv
    if meta.get("prefix_topk") is not None:     # GLM-I11: declared before the capture (tools/deploy_meta.py)
        if meta["prefix_topk"] != {"rule": PTK_STAMP["rule"], "version": PTK_STAMP["version"]}:
            raise ValueError(f"meta.prefix_topk {meta['prefix_topk']!r} is not rule {PTK_STAMP['rule']} v1")
        gen["prefix_topk"] = dict(PTK_STAMP)
    if tokens == "random_ids":
        tok = {"kind": "random_ids", "lo": 1000, "hi": 30000}
    else:
        tok = PL.text_source()
    deploy = [c for c in cases if "timing" in c["roles"]]
    workload = {"weighting": "observed" if weights else "uniform",
                "weights": weights or {c["sig"]: round(1.0 / len(deploy), 6) for c in deploy},
                "evidence": wl.get("evidence") or "uniform over the deployed buckets"}
    workload.update({k: v for k, v in wl.items()
                     if k in ("normalization", "excluded_step_types", "excluded_weight", "grid_override")})
    return {
        "schema": SCHEMA, "dims": list(DIMS), "seed": int(seed), "input_source": "prefix", "layer_cases": cases,
        "sequence": {"steps": SEQ_STEPS, "min_steps": MIN_STEPS, "from": deploy[0]["sig"]},
        "eager_per_sig": _eager_per_sig(shim),
        "inputs": {"tokens": tok, "layer_args": "the truncated model's own call of the layer (prefix layers 0..L-1)"},
        "kv": {"fill": "prefill", "writer": "the layer itself (prefill of the case's token history, every cache)",
               "block_table": "contiguous from position 0",
               "pages": "post_write (recorded after the native step's own KV write, as a capture)"},
        "weights_source": weights_source,
        "workload": workload,
        "multi_rank": {"tp": tp, "required_gpu_count": tp},
        "generator": gen,
    }


def _eager_per_sig(shim):
    """MKCTX1: the eager steps per case the harness judges -- layer_hooks.py ``SPEC["eager_per_sig"]`` (DecoderCases'
    constructor argument; a re-frozen task judges every recorded step so the largest case's last step, the maximum,
    is judged), else the DecoderCases default."""
    import re
    m = re.findall(r"^SPEC = (.*)$", shim or "", re.M)
    try:
        v = json.loads(m[0]).get("eager_per_sig", EAGER_PER_SIG) if len(m) == 1 else EAGER_PER_SIG
    except (ValueError, AttributeError):
        v = EAGER_PER_SIG
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else EAGER_PER_SIG


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--steps", type=int, help="recorded steps per case (default freeze_spec.steps - 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", default="text", choices=TOKEN_KINDS)
    ap.add_argument("--weights-source", default="checkpoint", choices=PREFIX_WEIGHTS)
    ap.add_argument("--compress-ratios", default="", help="R,..: DeepSeek-V4 compress-edge case (OLD compress_ratios)")
    ap.add_argument("--print", action="store_true", help="print the manifest, write nothing")
    a = ap.parse_args(argv)
    try:
        man = generate(a.task, steps=a.steps, seed=a.seed, tokens=a.tokens, weights_source=a.weights_source,
                       compress_ratios=[int(x) for x in a.compress_ratios.split(",") if x.strip()] or None)
    except (ValueError, KeyError) as exc:
        print(f"WRITE_CASES: REFUSED {exc}")
        return 2
    if a.print:
        print(json.dumps(man, indent=1))
        return 0
    out = os.path.join(os.path.abspath(a.task), "cases.json")
    with open(out + ".tmp", "w") as fh:
        json.dump(man, fh, indent=1)
    os.replace(out + ".tmp", out)
    print(f"WRITE_CASES: {out} cases={[c['sig'] for c in man['layer_cases']]} steps={man['layer_cases'][0]['steps']} "
          f"stamps={sorted(man['generator'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
