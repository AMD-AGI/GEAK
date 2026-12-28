#!/usr/bin/env python3
# ported from: kernel_workflow/layer/scripts/freeze_preflight.py @044c6464; changes: ut_manifest.json -> cases.json, cases.py -> layer_hooks.py (one-line SPEC grid), synth_ref -> mk_ut/synth_ref.py, verdict/ skipped; run applies GENERATION_SKIPS from meta (OLD Freeze._preflight_generation) and --record writes facts/capture_summary.json["preflight"] (P1); the reduced copy of an MT task keeps no mix. UNPINNED method tool.
"""A4: the capture preflight of ``freeze_layer.py run`` -- a few minutes that save a failed 1-2 h capture.

The ``capture`` step builds the live reference of every case (``synth_ref.py build``: the pruned checkpoint loaded on the
task's TP ranks, every context's token history prefilled, layer L's decode steps recorded). Two classes of mistakes only
show at the end of it, or later in ``smoke``:

- the layer's weights do not load (a wrong ``--prefix``: ``modules_to_not_convert`` misses, a BF16 projection is built
  FP8 and ``layer weights do not match: missing=[... weight_scale_inv]``; ``LAYER_PREFIX_UNRESOLVED``);
- the native layer is run-to-run nondeterministic under the freeze regime (AITER MoE / linear accumulate atomically,
  prefix caching on a hybrid model): ``smoke`` then fails on ``BASELINE_NOISE`` after the whole capture.

So before the full build, ``capture`` runs this preflight (under the GPU lock, as ``synth_ref.py build``): a copy of the
task whose ``ut_manifest.json`` keeps only the shortest context at the smallest width, one seed and ``--steps`` (2)
decode steps; its reference is built twice (two native RankPools, two cache dirs) with the task's own vendored
``synth_ref.py``. The first build is the weight-load dry run; the two references are then compared step by step
(``compare_refs`` / ``verdict``). It prints one line ``FREEZE_PREFLIGHT: {json}`` (``ok``, ``check``: ``weights`` /
``determinism`` (the A4 contract values) or ``build`` (anything else: the reduced task could not be set up --
``stage: setup`` --, or a build failed without a weight mismatch), the measured errors) and exits 1 on a failure; the
capture then stops with that line -- except a ``weights`` / ``build`` failure on a vLLM task whose generated
``cases.py`` prefix is not confirmed (no explicit ``--prefix``, ``rebuild_prefix.retry_possible``): that one is
recorded (``preflight.deferred``) and the full build plus pr's vehicle check (one re-render, QW-I1 / MM-I9) judge.

Determinism rule (``verdict``; ``tol`` = the task's tol):

- a step whose layer inputs (positional and keyword args) are byte-identical in both builds fails when the outputs
  differ by more than ``tol / 10`` (the harness's element metric, ``max_rel_err``, and the smoke's BASELINE_NOISE bar:
  the same inputs, two native processes -- the quantity the smoke measures on its random draws);
- a step whose inputs differ (the prefix layers are nondeterministic themselves, so this layer's own noise cannot be
  isolated) fails when the outputs differ by more than ``max(tol, AMPLIFY x the inputs' difference)``, measured both
  norm-wise (``norm_rel_err``) and element-wise (``max_rel_err``, the smoke's metric: a flipped expert or an atomic
  accumulation is a large element error inside a small norm error); a difference of the inputs alone is a warning,
  unless the inputs themselves differ element-wise by more than ``INPUT_MAX_BAR`` (``max_rel_err`` 1.0): the prefix
  layers run the same framework kernels, so an atomic accumulation there means a nondeterministic native oracle,
  which an inputs-relative bar can never see (GLM-5.3 under AITER MoE / linear: inputs 4.6-5.0);
- a step whose non-float inputs differ, or whose shapes / structure differ, fails (the two builds did not run the
  same case).

The preflight is cheap (two model loads of the pruned checkpoint, one short prefill each), on by default and skipped
by ``freeze_spec.capture_preflight: false`` (``init --no-preflight`` / ``from-kf --no-preflight``; lm's spec key
``preflight`` is read as an alias) or ``MK_FREEZE_PREFLIGHT=0`` (``=1`` forces it on; ``=0`` also overrides a failure known to be a false alarm). It is not a step of its own: ``STEPS`` and
``freeze_status.json`` are unchanged; the result is in the capture step's detail, ``<eval>/preflight_<kind>.out`` and
``<eval>/capture/<task>/preflight/preflight.json``.

    preflight.py run --task T --work W [--tol 0.02] [--steps 2] [--timeout S] [--record]

New layout (MKUT8): ``mkut.py run --step capture`` does NOT run it. Run it yourself before the capture, under the
task's GPU lease; ``--record`` writes the payload (or ``{"ok": true, "skipped": why}`` for a generation the reduced
case does not model, ``GENERATION_SKIPS`` read from meta.json / freeze_spec.json) into
``facts/capture_summary.json["preflight"]`` (P1), which the capture's facts writer keeps.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = "MK_FREEZE_PREFLIGHT"
TIMEOUT_ENV = "MK_FREEZE_PREFLIGHT_TIMEOUT"
DEFAULT_TIMEOUT_S = 1800
PREFIX = "FREEZE_PREFLIGHT:"
CHECKS = ("weights", "determinism", "build")   # the only ``check`` values (A4 contract + the shared extra "build")
STEPS = 2
AMPLIFY = 10.0
# the prefix layers' own run-to-run difference (this layer's inputs) above which the native model counts as
# nondeterministic: an accumulation-order difference moves elements by ulps, an atomic MoE / linear accumulation or a
# flipped expert by their whole scale (GLM-5.3 under AITER MoE / linear: 4.6-5.0)
INPUT_MAX_BAR = 1.0
NOISE_FRACTION = 0.1          # the smoke's BASELINE_NOISE bar is tol * NOISE_FRACTION
# entries of the task not linked into the preflight copy (rebuilt, written or not needed)
SKIP = ("cache", "reference_io", "layer_weights", "_cand_overlay", "__pycache__", "run", "controls", "preflight", "verdict",
        "gate_work", ".git", ".geak")
# entries copied (small; a generator may write next to them)
COPY_DIRS = ("facts", "probe")
REWRITTEN = ("meta.json", "cases.json", "layer_hooks.py")
WEIGHTS_RE = re.compile(r"layer weights do not match|weight_scale_inv|LAYER_PREFIX_UNRESOLVED|"
                        r"Unexpected key\(s\)|Missing key\(s\)|size mismatch for")
CASES_SPEC_RE = re.compile(r"^SPEC = (.*)$", re.M)


# ---------------------------------------------------------------------------
# switches and messages (pure)
# ---------------------------------------------------------------------------

SPEC_KEY = "capture_preflight"     # == freeze_layer.CAPTURE_PREFLIGHT_SPEC_KEY; lm's spec key ``preflight`` is an alias


def enabled(spec, environ=None, generation=None):
    """(on, why): ``MK_FREEZE_PREFLIGHT`` 0 / 1 wins, else ``freeze_spec.capture_preflight`` (lm alias ``preflight``)
    false, else (dev_sync F-REGIME) a generation the reduced case does not model (``generation_skip`` of
    ``generation``), else on ("default")."""
    env = os.environ if environ is None else environ
    v = str(env.get(ENV, "")).strip().lower()
    if v in ("0", "off", "false", "no"):
        return False, f"{ENV}={env.get(ENV)}"
    if v in ("1", "on", "true", "yes"):
        return True, f"{ENV}={env.get(ENV)}"
    spec = spec or {}
    if spec.get(SPEC_KEY) is False or spec.get("preflight") is False:
        return False, f"freeze_spec.{SPEC_KEY} is false (init / from-kf --no-preflight)"
    skip = generation_skip(generation)
    if skip:
        return False, skip
    return True, "default"


# dev_sync F-REGIME: the reduced copy (``make_task``: the shortest context at the smallest width, ``cases.py`` SPEC
# rewritten) models the plain decode generations only; until GPU-validated elsewhere the preflight is skipped, with the
# recorded reason, for every other generation (``MK_FREEZE_PREFLIGHT=1`` still forces it)
GENERATION_SKIPS = (
    ("mt", "an MT task (meta.mt: target_verify / ctx_mix grids)"),
    ("vllm_tv", "a vLLM target_verify task (generation tv1)"),
    ("sgl_dsv4", "an SGLang DeepSeek-V4 task (its multi-cache harness)"),
    ("sgl_r1", "an SGLang r1 task (cases_sglang_r1)"),
    ("layer_harness", "a task with its own layer harness (top-k / MT)"),
    ("opt_ins", "an opt-in generation (sgl_lin / c0 / mhc1 / stk1 / layer-only pools / tv2)"),
)


OPT_IN_KEYS = ("sgl_lin", "sgl_c0", "sgl_mhc", "consumer_topk", "vllm_tv2", "sgl_layer_only_pools")


def generation_of(task):
    """The facts ``generation_skip`` reads, from the task's meta.json (OLD ``Freeze._preflight_generation`` read the
    spec / vendored files; the new layout declares the same in meta): MT, vLLM target_verify, SGLang DSv4, r1, an
    own layer harness, an opt-in generation."""
    meta = _read_json(os.path.join(task, "meta.json")) or {}
    fw = str(((meta.get("framework") or {}).get("name")) or (meta.get("regime") or {}).get("framework") or "")
    phases = list((meta.get("mt") or {}).get("phases") or meta.get("phases") or [])
    sfix = meta.get("sgl_fix") if isinstance(meta.get("sgl_fix"), dict) else {}
    return {"mt": bool(meta.get("mt")),
            "vllm_tv": bool(meta.get("vllm_tv")) or (fw == "vllm" and "target_verify" in phases),
            "sgl_dsv4": bool(meta.get("sgl_dsv4")) or meta.get("layer_harness") == "cases_sglang_dsv4_mt",
            "sgl_r1": bool(sfix), "layer_harness": meta.get("layer_harness") or "",
            "opt_ins": [k for k in OPT_IN_KEYS if meta.get(k) or (k == "sgl_layer_only_pools"
                                                                  and sfix.get("layer_only_pools"))]}


def _read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def record(task, payload):
    """``payload`` as ``facts/capture_summary.json["preflight"]`` (P1; the file is created when the capture has not
    written it yet: the capture's facts writer keeps the key)."""
    p = os.path.join(task, "facts", "capture_summary.json")
    cs = _read_json(p)
    cs = cs if isinstance(cs, dict) else {}
    cs["preflight"] = dict(payload, tool="layer/tools/preflight.py run (reduced copy: shortest ctx, smallest width, "
                                         "one seed, 2 steps, built twice)")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    _write_json(p, cs)
    return p


def generation_skip(generation):
    """Why the capture preflight does not run on this task's generation (``generation``: the Driver's facts, keys of
    ``GENERATION_SKIPS``), None for a plain decode one (or no facts: a caller that does not say)."""
    g = generation or {}
    for key, what in GENERATION_SKIPS:
        if g.get(key):
            extra = f": {g[key]}" if isinstance(g[key], (str, list)) else ""
            return f"skipped: {what}{extra}; the reduced preflight case models plain decode generations only"
    return None


def determinism_recorded_only(spec, model_config, framework):
    """USER_DECISIONS PD3 (default): on a task freeze_doctor's U3 can rescue automatically from the smoke / controls
    (a REPRO_COMBOS row with a U3 rule, AITER on in the spec env, the pinned U3 rule's ``when`` list holding on the
    spec + model config -- aiter_env.u3_rule_holds --, no production regime / doctor record yet), a failed
    determinism check is recorded but does not stop the capture: the smoke still judges and U3 still fires. The
    reason (a str), else None."""
    spec = spec or {}
    if any(spec.get(k) not in (None, {}, [], "") for k in ("speed_baseline_env", "doctor_reinit", "freeze_overrides")):
        return None
    try:
        import importlib.util
        ae = sys.modules.get("aiter_env")
        if ae is None:
            sp = importlib.util.spec_from_file_location("aiter_env", os.path.join(HERE, "aiter_env.py"))
            ae = importlib.util.module_from_spec(sp)
            sys.modules["aiter_env"] = ae
            sp.loader.exec_module(ae)
        m = ae.u3_combo(framework, model_config or {}, dict(spec.get("env") or {}), spec=spec)
    except Exception:  # noqa: BLE001  (fail toward the old behaviour: the check judges)
        return None
    if m is None:
        return None
    return (f"USER_DECISIONS PD3: {framework} combo {m['key']} is rescued by freeze_doctor U3 ({m['rule']}: its pinned "
            "framework / architecture / quant / spec trigger holds) from the smoke / controls "
            "(AITER-off re-init, recorded): the preflight's determinism failure is recorded only, the smoke judges")


def timeout_s(environ=None):
    env = os.environ if environ is None else environ
    try:
        v = int(float(env.get(TIMEOUT_ENV) or DEFAULT_TIMEOUT_S))
    except ValueError:
        v = DEFAULT_TIMEOUT_S
    return max(60, v)


def line(payload):
    return PREFIX + " " + json.dumps(payload, sort_keys=True, default=str)


def parse(text):
    """The payload of the last ``FREEZE_PREFLIGHT:`` line of ``text`` (None when there is none)."""
    for ln in reversed((text or "").splitlines()):
        if ln.startswith(PREFIX):
            try:
                return json.loads(ln[len(PREFIX):].strip())
            except ValueError:
                return None
    return None


def classify_failure(text):
    """``weights`` when ``text`` shows a weight-load mismatch (A2: wrong prefix / quantized-module mismatch), else
    ``build``."""
    return "weights" if WEIGHTS_RE.search(text or "") else "build"


def failure_hint(check):
    if check == "weights":
        return ("the layer's weights do not load from the pruned checkpoint: check --prefix (the served module path, "
                "e.g. language_model.model.layers.<index>; quantization skip lists match the full name) and the "
                "checkpoint's quantization config, then rerun init / from-kf and run --from capture")
    if check == "determinism":
        return ("the native layer is run-to-run nondeterministic under the freeze regime: freeze under the "
                "deterministic regime (from-kf / init --deterministic, or --env VLLM_ROCM_USE_AITER_MOE=0, then "
                "VLLM_ROCM_USE_AITER_LINEAR=0, then --serve-flag --no-enable-prefix-caching) and rerun from capture "
                f"({ENV}=0 skips the preflight when the failure is known to be a false alarm)")
    return (f"the reduced reference build failed; read the log. If the preflight itself is at fault, {ENV}=0 skips it "
            "(the full capture then runs as before)")


# ---------------------------------------------------------------------------
# the reduced task
# ---------------------------------------------------------------------------

def reduced_manifest(man, steps=STEPS):
    """``man`` with one case: the shortest context at the smallest width of its timing (deployment) cases, its first
    seed, ``min(steps, case steps)`` decode steps; sequence / workload follow it."""
    # a ctx-mix case carries ctx_list, not ctx (OLD manifest form): never the reduced case (MKUT8 T16 TOOL_BUG)
    single = [c for c in man.get("layer_cases") or [] if c.get("ctx") is not None]
    cases = [c for c in single if "timing" in (c.get("roles") or [])] or single
    if not cases:
        raise ValueError("cases.json has no single-context layer case")
    c = min(cases, key=lambda x: (int(x["ctx"]), int(x["width"])))
    seeds = c.get("seeds") or [man.get("seed", 0)]
    case = dict(c, steps=max(1, min(int(steps), int(c.get("steps") or steps))), seeds=[seeds[0]])
    new = dict(man, layer_cases=[case])
    if isinstance(new.get("sequence"), dict):
        new["sequence"] = dict(new["sequence"], **{"from": case["sig"]})
    if isinstance(new.get("workload"), dict):
        new["workload"] = {"weighting": "uniform", "weights": {case["sig"]: 1.0}, "evidence": "freeze preflight"}
    return new


def cases_with_grid(text, widths, ctxs):
    """``text`` (a Freeze-rendered cases.py) with its one-line ``SPEC`` contexts / widths replaced; unchanged when it
    has no such line (a hand-written cases.py)."""
    found = list(CASES_SPEC_RE.finditer(text))
    if len(found) != 1:
        return text
    m = found[0]
    try:
        spec = json.loads(m.group(1))
    except ValueError:
        return text
    if not isinstance(spec, dict):
        return text
    spec.update(contexts=[int(c) for c in ctxs], widths=[int(w) for w in widths])
    return text[:m.start(1)] + json.dumps(spec) + text[m.end(1):]


def _write_json(path, obj):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")
    os.replace(path + ".tmp", path)


def make_task(task, dst, steps=STEPS):
    """A preflight copy of ``task`` at ``dst`` (recreated): top-level files copied (a script's dir must be the copy's
    own), facts/ probe/ copied, every other entry linked (read only by a build), ``SKIP`` left out, its own empty
    ``cache/``; meta.json / ut_manifest.json / cases.py rewritten to the reduced case. Returns the reduced case."""
    task, dst = os.path.abspath(task), os.path.abspath(dst)
    with open(os.path.join(task, "cases.json")) as fh:
        man = reduced_manifest(json.load(fh), steps)
    with open(os.path.join(task, "meta.json")) as fh:
        meta = json.load(fh)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    for name in sorted(os.listdir(task)):
        src = os.path.join(task, name)
        if name in SKIP or name in REWRITTEN or name.startswith("_baseline_random"):
            continue
        if os.path.isdir(src) and name in COPY_DIRS:
            shutil.copytree(src, os.path.join(dst, name), symlinks=True)
        elif os.path.isfile(src) and not os.path.islink(src):
            shutil.copy2(src, os.path.join(dst, name))
        else:
            os.symlink(src, os.path.join(dst, name))
    os.makedirs(os.path.join(dst, "cache"))
    case = man["layer_cases"][0]
    meta.update(widths=[int(case["width"])], context_buckets=[int(case["ctx"])])
    meta.pop("integrity", None)
    if isinstance(meta.get("mt"), dict) and meta["mt"]:
        # MKUT8 T13: the reduced manifest holds one uniform decode case; an MT harness deploys every meta.mt case
        # (cases_vllm_mt.mt_sigs: "no captured step for case ..._mix"), so the copy deploys the decode grid only
        meta["mt"] = {k: v for k, v in meta["mt"].items() if k not in ("ctx_mix", "verify")}
        meta["mt"]["phases"] = meta["phases"] = ["decode"]
    _write_json(os.path.join(dst, "meta.json"), meta)
    _write_json(os.path.join(dst, "cases.json"), man)
    cp = os.path.join(task, "layer_hooks.py")
    if os.path.isfile(cp):
        with open(cp) as fh:
            text = fh.read()
        with open(os.path.join(dst, "layer_hooks.py"), "w") as fh:
            fh.write(cases_with_grid(text, [case["width"]], [case["ctx"]]))
    return case


# ---------------------------------------------------------------------------
# comparison (torch on the CPU) and verdict (pure)
# ---------------------------------------------------------------------------

def _leaves(x, where=""):
    import torch
    if torch.is_tensor(x):
        yield where, x
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            yield from _leaves(x[k], f"{where}.{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{where}[{i}]")


def _structure(x):
    import torch
    if torch.is_tensor(x):
        return ("T", tuple(x.shape), str(x.dtype))
    if isinstance(x, dict):
        return {str(k): _structure(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_structure(v) for v in x]
    return None


def max_rel_err(out, ref, tol):
    """The harness's element metric (``harness_lib.correct``): ``max |out - ref| / (|ref| + tol * RMS(ref))``; a
    non-finite element must be identical on both sides (else inf)."""
    import torch
    o, r = out.detach().float().cpu(), ref.detach().float().cpu()
    if o.shape != r.shape:
        return float("inf")
    if o.numel() == 0:
        return 0.0
    fo, fr = torch.isfinite(o), torch.isfinite(r)
    if not torch.equal(fo, fr) or not torch.equal(o[~fo], r[~fr]):
        return float("inf")
    o, r = o[fr], r[fr]
    if r.numel() == 0:
        return 0.0
    atol = tol * r.pow(2).mean().sqrt().clamp_min(1e-6)
    return float(((o - r).abs() / (r.abs() + atol)).max())


def norm_rel_err(out, ref):
    """``||out - ref|| / ||ref||`` over the finite elements (inf on a shape or non-finite mismatch)."""
    import torch
    o, r = out.detach().float().cpu(), ref.detach().float().cpu()
    if o.shape != r.shape:
        return float("inf")
    fo, fr = torch.isfinite(o), torch.isfinite(r)
    if not torch.equal(fo, fr):
        return float("inf")
    d = float((o[fr] - r[fr]).norm())
    n = float(r[fr].norm())
    return 0.0 if d == 0.0 else d / max(n, 1e-30)


def _same_bytes(a, b):
    import torch
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == torch.bool:
        return torch.equal(a, b)
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def compare_step(a, b, tol):
    """One row of ``verdict``: two recorded steps (``{args, kwargs, out, ...}``) of the same case."""
    ia = list(_leaves(a.get("args") or [], "args")) + list(_leaves(a.get("kwargs") or {}, "kwargs"))
    ib = list(_leaves(b.get("args") or [], "args")) + list(_leaves(b.get("kwargs") or {}, "kwargs"))
    oa, ob = list(_leaves(a.get("out"), "out")), list(_leaves(b.get("out"), "out"))
    row = {"inputs_identical": True, "in_nrm": 0.0, "in_max": 0.0, "out_max": 0.0, "out_nrm": 0.0, "structural": None}
    if _structure(a.get("args")) != _structure(b.get("args")) or \
            _structure(a.get("kwargs")) != _structure(b.get("kwargs")) or _structure(a.get("out")) != _structure(b.get("out")):
        row["structural"] = "the two builds recorded different args / kwargs / out structures"
        return row
    if not oa:
        row["structural"] = "no output tensor recorded"
        return row
    for (where, x), (_, y) in zip(ia, ib):
        if _same_bytes(x, y):
            continue
        row["inputs_identical"] = False
        if not (x.is_floating_point() and y.is_floating_point()):
            row["structural"] = f"non-float input {where} differs"
            return row
        row["in_nrm"] = max(row["in_nrm"], norm_rel_err(x, y))
        row["in_max"] = max(row["in_max"], max_rel_err(x, y, tol))
    for (where, x), (_, y) in zip(oa, ob):
        if not (x.is_floating_point() and y.is_floating_point()):
            if not _same_bytes(x, y):
                row["out_max"] = row["out_nrm"] = float("inf")
            continue
        row["out_max"] = max(row["out_max"], max_rel_err(x, y, tol))
        row["out_nrm"] = max(row["out_nrm"], norm_rel_err(x, y))
    return row


def compare_refs(ref_a, ref_b, tol):
    """Rows (``compare_step``, + ``step``) of two references of the same reduced manifest."""
    sa, sb = ref_a.get("steps") or [], ref_b.get("steps") or []
    if len(sa) != len(sb) or not sa:
        return [{"step": None, "structural": f"step counts differ or are zero ({len(sa)} vs {len(sb)})",
                 "inputs_identical": False, "in_nrm": 0.0, "in_max": 0.0, "out_max": 0.0, "out_nrm": 0.0}]
    return [dict(compare_step(x, y, tol), step=i) for i, (x, y) in enumerate(zip(sa, sb))]


def _fin(x):
    return round(x, 6) if isinstance(x, (int, float)) and math.isfinite(x) else (None if x is None else str(x))


def verdict(rows, tol, amplify=AMPLIFY, noise_fraction=NOISE_FRACTION):
    """``(ok, payload)`` of the determinism check (module doc). ``rows``: ``[{rank, step, inputs_identical, in_nrm,
    out_max, out_nrm, structural}]``."""
    tol = float(tol)
    bar = tol * noise_fraction
    problems, warnings, rules = [], [], []
    ident = [r for r in rows if r.get("inputs_identical") and not r.get("structural")]
    for r in rows:
        at = f"rank {r.get('rank', 0)} step {r.get('step')}"
        if r.get("structural"):
            rules.append("structural")
            problems.append(f"{at}: {r['structural']}")
        elif r.get("inputs_identical"):
            if not r["out_max"] <= bar:
                rules.append("identical_inputs")
                problems.append(f"{at}: byte-identical inputs, outputs differ by max_rel_err {_fin(r['out_max'])} > "
                                f"tol/10 {bar:g} (two native processes: the smoke's BASELINE_NOISE bar, tol {tol})")
        else:
            lim = max(tol, amplify * r["in_nrm"])
            in_max = r.get("in_max") or 0.0
            lim_max = max(tol, amplify * in_max)
            if not in_max <= INPUT_MAX_BAR:
                # the prefix layers run the same framework kernels (MoE, linear, attention) as this layer: when they
                # are nondeterministic run to run at the shortest context, so is the native oracle, and an inputs-
                # relative bar (below) can never see it (GLM-5.3 under AITER MoE / linear: inputs 0.018-0.045 norm,
                # max_rel_err 5.0; smoke BASELINE_NOISE 1.01)
                rules.append("input_max_bar")
                problems.append(f"{at}: the prefix layers' outputs (this layer's inputs) differ run to run by "
                                f"max_rel_err {_fin(in_max)} > {INPUT_MAX_BAR:g} (norm {_fin(r['in_nrm'])}): the native "
                                f"model is nondeterministic in this regime")
            elif not r["out_nrm"] <= lim:
                rules.append("amplify_norm")
                problems.append(f"{at}: inputs differ by {_fin(r['in_nrm'])} (norm), outputs by {_fin(r['out_nrm'])} > "
                                f"max(tol, {amplify:g} x inputs) = {_fin(lim)}")
            elif not r["out_max"] <= lim_max:
                # the smoke's metric: a large element-wise error (an atomic MoE / linear accumulation, a flipped
                # expert) can hide in a small norm-wise one
                rules.append("amplify_max")
                problems.append(f"{at}: inputs differ by max_rel_err {_fin(in_max)}, outputs by max_rel_err "
                                f"{_fin(r['out_max'])} > max(tol, {amplify:g} x inputs) = {_fin(lim_max)} (element-wise, "
                                f"the smoke's BASELINE_NOISE metric)")
            else:
                warnings.append(f"{at}: the prefix layers' outputs (this layer's inputs) differ run to run by "
                                f"{_fin(r['in_nrm'])} (norm), {_fin(in_max)} (max_rel_err); outputs by "
                                f"{_fin(r['out_nrm'])} (norm), {_fin(r['out_max'])} (max_rel_err)")
    worst = max([r["out_max"] for r in ident] or [0.0])
    payload = {"ok": not problems, "check": "determinism", "tol": tol, "noise_bar": bar, "steps": len(rows),
               "identical_input_steps": len(ident), "max_rel_err_identical_inputs": _fin(worst),
               "max_in_nrm": _fin(max([r.get("in_nrm") or 0.0 for r in rows] or [0.0])),
               "max_rel_err_differing_inputs": _fin(max([r.get("out_max") or 0.0 for r in rows
                                                         if not r.get("inputs_identical") and not r.get("structural")]
                                                        or [0.0])),
               "problems": problems[:8], "warnings": warnings[:4],
               # dev_sync review (PD6): which rule failed -- identical_inputs is the smoke's own BASELINE_NOISE
               # quantity; input_max_bar / amplify_norm / amplify_max judge steps whose inputs differ (lm A4)
               "failed_rules": sorted(set(rules))}
    if problems:
        payload["hint"] = failure_hint("determinism")
    return not problems, payload


# ---------------------------------------------------------------------------
# run (GPU, under the caller's GPU lock)
# ---------------------------------------------------------------------------

def _load_sr(task):
    import importlib.util
    spec = importlib.util.spec_from_file_location("_pf_synth_ref", os.path.join(task, "mk_ut", "synth_ref.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(task, work, tol, steps=STEPS, timeout=None):
    """The preflight (module doc): ``(ok, payload)``. ``work`` is recreated (``<work>/task``, ``<work>/a``, ``<work>/b``)."""
    import torch
    t0 = time.time()
    task, work = os.path.abspath(task), os.path.abspath(work)
    pf = os.path.join(work, "task")
    os.makedirs(work, exist_ok=True)
    try:
        case = make_task(task, pf, steps)
    except (OSError, ValueError, KeyError) as exc:
        return False, {"ok": False, "check": "build", "stage": "setup", "error": f"{type(exc).__name__}: {exc}",
                       "hint": failure_hint("build")}
    sr = _load_sr(pf)
    tp = int((sr._json(os.path.join(pf, "meta.json"), {}) or {}).get("tp") or 1)
    timeout = int(timeout or timeout_s())
    dirs = [os.path.join(work, "a"), os.path.join(work, "b")]
    builds = []
    base = {"case": {k: case.get(k) for k in ("sig", "width", "ctx", "steps")}, "tp": tp}
    for i, d in enumerate(dirs):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        tb = time.time()
        try:
            r = sr.build(pf, force=True, timeout=timeout, cache_to=d)
        except Exception as exc:  # noqa: BLE001  (a rank's traceback is in the message: classified below)
            text = f"{type(exc).__name__}: {exc}"
            check = classify_failure(text) if i == 0 else "build"
            return False, dict(base, ok=False, check=check, build=i + 1, error=text[-3000:], hint=failure_hint(check),
                               seconds=round(time.time() - t0, 1))
        builds.append({"seconds": round(time.time() - tb, 1), "ok": bool(r.get("ok"))})
        if not r.get("ok"):
            return False, dict(base, ok=False, check="build", build=i + 1, error=json.dumps(r, default=str)[-2000:],
                               hint=failure_hint("build"), seconds=round(time.time() - t0, 1))
    key, _ = sr.cache_key(pf)
    rows = []
    for rank in range(tp):
        name = os.path.basename(sr.cache_path(pf, rank, key))
        refs = [torch.load(os.path.join(d, name), map_location="cpu", weights_only=False) for d in dirs]
        rows += [dict(r, rank=rank) for r in compare_refs(refs[0], refs[1], tol)]
    ok, payload = verdict(rows, tol)
    payload.update(base, builds=builds, seconds=round(time.time() - t0, 1))
    return ok, payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--task", required=True)
    r.add_argument("--work", required=True, help="scratch dir (recreated; the reduced task and its two caches)")
    r.add_argument("--tol", type=float, default=None, help="default: the task's meta.tol (else 0.02)")
    r.add_argument("--steps", type=int, default=STEPS)
    r.add_argument("--timeout", type=int, default=None, help=f"per build (default ${TIMEOUT_ENV} or "
                                                             f"{DEFAULT_TIMEOUT_S} s)")
    r.add_argument("--keep", action="store_true", help="keep the scratch caches")
    r.add_argument("--record", action="store_true", help='write the result into facts/capture_summary.json["preflight"]')
    a = ap.parse_args(argv)
    on, why = enabled(_read_json(os.path.join(a.task, "freeze_spec.json")), generation=generation_of(a.task))
    if not on:
        payload = {"ok": True, "skipped": why}
        if a.record:
            record(os.path.abspath(a.task), payload)
        print(line(payload), flush=True)
        return 0
    tol = a.tol
    if tol is None:
        try:
            with open(os.path.join(a.task, "meta.json")) as fh:
                tol = float(json.load(fh).get("tol") or 0.02)
        except (OSError, ValueError):
            tol = 0.02
    try:
        ok, payload = run(a.task, a.work, tol, a.steps, a.timeout)
    except Exception as exc:  # noqa: BLE001  (a verdict line in every case)
        ok, payload = False, {"ok": False, "check": "build", "error": f"{type(exc).__name__}: {exc}"[-3000:],
                              "hint": failure_hint("build")}
    if not a.keep:
        for d in ("a", "b"):
            shutil.rmtree(os.path.join(a.work, d), ignore_errors=True)
    if a.record:
        record(os.path.abspath(a.task), payload)
    print(line(payload), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
