"""Live reference of a UT-lite layer task (docs/ut_lite_design.md §2): the native layer run on seeded inputs.

A lite task keeps no activation dump. Its reference (``{layer, layer_index, boundaries, steps: [{args, kwargs,
boundaries, out, extra}], skipped, framework}``) is generated in-process from the case manifest (``<task>/cases.json``, schema
``mk.ut_manifest/1`` = OLD ``ut_manifest.json``, ``input_source: prefix``): the manifest's token ids through the truncated model (``prefix_live``). The ref is cached per
rank under ``<task>/cache/`` keyed by (the hook module ``layer_hooks.py``, the tree sha of ``hooks/`` and of
``mk_ut/``, manifest, checkpoint pin, engine, seed); the cache is not pinned
and may be deleted at any time (``build`` regenerates it).

Who generates: ``mk_ut/synth_ref.py build`` starts one native RankPool (``mk_ut/rank_exec.py``, the task's
baseline overlay) with ``MK_UT_LITE_GENERATE=1``; the hook's ``setup`` (``may_generate()``) then generates the
reference and ``save``s it. Every other process (the harness legs, the candidate and negative-control pools, stage tasks,
Contract's CPU commands) reads the cache, so a candidate never records its own reference and every leg sees the
same inputs bit for bit. A process asked to run a lite task without a valid cache fails with the command to
run (``missing_message``).

Subcommands::

  synth_ref.py build  --task T [--force] [--timeout S]     generate the cache (GPU, the task's TP ranks; run under
                                                           gpu_lock.sh group:<ids>, rank_exec.lease_group)
  synth_ref.py ensure --task T                             build when no valid cache exists
  synth_ref.py status --task T                             the cache key and which ranks are cached
  synth_ref.py gc     --task T                             delete stale cache files
  synth_ref.py repro  --task T                             build twice, byte-compare every rank (verify_freeze)
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GENERATOR_VERSION = "2"
GENERATE_ENV = "MK_UT_LITE_GENERATE"
CACHE_DIR_ENV = "MK_UT_LITE_CACHE_DIR"
CACHE_DIR = "cache"
# vLLM internals read here (format: framework_reads.py; resolved in the installed vLLM by tests/test_vllm_reads.py): none directly -- the generator reads vLLM through cases_vllm /
# layer_capture / prefix_live (their VLLM_READS* lists).
VLLM_READS = {}
# new: U-D1 (replaces OLD GENERATOR_FILES / PREFIX_FILES: the generator is the task's hook module, its hooks/ package
# and the vendored judge runtime mk_ut/; trees by integrity.tree_sha, bytecode caches excluded)
HOOK_FILE = "layer_hooks.py"
GENERATOR_TREES = ("hooks", "mk_ut")
MANIFEST_FILE = "cases.json"
TREE_EXCLUDE = ("__pycache__",)
C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "CONSTANTS.json")))
INPUT_SOURCES = ("prefix",)
# ut_mode dump and input_source capture live only in the development tree
DEV_TREE_HINT = "use the development tree (monokernel_workflow_ut-lite) for ut_mode dump / input_source capture tasks"


# new: U-D1 (sibling loader)
def _integrity():
    """``integrity.py`` next to this file (``<task>/mk_ut/integrity.py``), loaded by path once."""
    name = "mk_ut_integrity"
    mod = sys.modules.get(name)
    if mod is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "integrity.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


# from: kernel_workflow/layer/scripts/synth_ref.py:LiteRefError:54 @044c6464
class LiteRefError(RuntimeError):
    """A lite task whose live reference cannot be produced or found (a clear refusal, never a silent ref)."""


# ---------------------------------------------------------------------------------------------------------
# small helpers (no torch)
# ---------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/synth_ref.py:is_lite:62 @044c6464
def is_lite(meta):
    return str((meta or {}).get("ut_mode") or "dump") == "lite"


# from: kernel_workflow/layer/scripts/synth_ref.py:_json:66 @044c6464
def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# from: kernel_workflow/layer/scripts/synth_ref.py:_sha_file:74 @044c6464
def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# from: kernel_workflow/layer/scripts/synth_ref.py:fact:82 @044c6464
def fact(task, name, default=None):
    return _json(os.path.join(task, "facts", f"{name}.json"), default)


# from: kernel_workflow/layer/scripts/synth_ref.py:manifest:86 @044c6464 cut: <task>/ut_manifest.json -> <task>/cases.json (D-4)
def manifest(task):
    m = _json(os.path.join(task, MANIFEST_FILE))
    if m is None:
        raise LiteRefError(f"{task}: UT-lite task without {MANIFEST_FILE} (the case manifest, mk.ut_manifest/1)")
    return m


# from: kernel_workflow/layer/scripts/synth_ref.py:input_source:93 @044c6464 cut: <task>/ut_manifest.json -> <task>/cases.json (D-4)
def input_source(task_or_manifest):
    """``prefix`` (the manifest's token ids through the in-process truncated model; the KV history written by the
    layer's own prefill), the only input source; any other (missing = capture) is refused."""
    m = task_or_manifest if isinstance(task_or_manifest, dict) else \
        (_json(os.path.join(task_or_manifest, MANIFEST_FILE), {}) or {})
    src = str(m.get("input_source") or "capture")
    if src not in INPUT_SOURCES:
        raise LiteRefError(f"{MANIFEST_FILE} input_source {src!r} is not one of {INPUT_SOURCES}: {DEV_TREE_HINT}")
    return src


# from: kernel_workflow/layer/scripts/synth_ref.py:cache_key:104 @044c6464 cut: generator = sha of layer_hooks.py + integrity.tree_sha of hooks/ and mk_ut/ (was GENERATOR_FILES + PREFIX_FILES at the task root)
def cache_key(task, meta=None):
    """(key, detail): what the cached ref is a function of -- the vendored generator files, the manifest, the
    checkpoint pin, what builds the vehicle, the manifest seed. Always the layer task's own meta.json (a stage task
    passes its own meta to LayerEnv.build; ``meta`` is ignored)."""
    task = os.path.abspath(task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    m = manifest(task)
    input_source(m)
    # (checkpoint, code, manifest, seed) -- and what builds the vehicle (engine / env, target, layer, tp). Not the
    # other facts: they are derived FROM this reference (layer.json, kv.json, act_stats, index_sets, ...).
    gen = {HOOK_FILE: _sha_file(os.path.join(task, HOOK_FILE)) if os.path.isfile(os.path.join(task, HOOK_FILE))
           else None}
    for d in GENERATOR_TREES:
        if os.path.isdir(os.path.join(task, d)):
            gen[d + "/"] = _integrity().tree_sha(os.path.join(task, d), exclude=TREE_EXCLUDE)
    ck = os.path.join(task, "facts", "checkpoint.json")
    reg = meta.get("regime") or {}
    detail = {"generator_version": GENERATOR_VERSION, "input_source": "prefix", "generator": gen,
              "manifest": hashlib.sha256(json.dumps(m, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
              "checkpoint": _sha_file(ck) if os.path.isfile(ck) else None,
              "model_path": meta.get("model_path"), "engine": reg.get("engine"), "env": reg.get("env"),
              "target": meta.get("target_callable"), "layer": meta.get("representative_index"),
              "weights_source": m.get("weights_source"), "seed": m.get("seed"), "tp": int(meta.get("tp") or 1)}
    key = hashlib.sha256(json.dumps(detail, sort_keys=True).encode()).hexdigest()
    return key, detail


# from: kernel_workflow/layer/scripts/synth_ref.py:cache_dir:128 @044c6464
def cache_dir(task):
    return os.environ.get(CACHE_DIR_ENV) or os.path.join(os.path.abspath(task), CACHE_DIR)


# from: kernel_workflow/layer/scripts/synth_ref.py:cache_path:132 @044c6464
def cache_path(task, rank, key):
    return os.path.join(cache_dir(task), f"ref.rank{int(rank)}.{key[:20]}.pt")


# from: kernel_workflow/layer/scripts/synth_ref.py:missing_message:136 @044c6464 cut: command path <task>/mk_ut/synth_ref.py
def missing_message(task):
    return (f"UT-lite task {task}: no live reference cache for this task's generator / manifest / facts / weights "
            f"(the reference is generated, not dumped): run `python3 {os.path.join(os.path.abspath(task), 'mk_ut', 'synth_ref.py')} "
            f"build --task {os.path.abspath(task)}` (GPU, the task's TP ranks, under the GPU lock) first")


# from: kernel_workflow/layer/scripts/synth_ref.py:status:142 @044c6464
def status(task):
    key, detail = cache_key(task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    tp = int(meta.get("tp") or 1)
    ranks = {r: os.path.isfile(cache_path(task, r, key)) for r in range(tp)}
    return {"key": key, "detail": detail, "ranks": ranks, "complete": all(ranks.values()),
            "dir": cache_dir(task)}


# from: kernel_workflow/layer/scripts/synth_ref.py:gc:151 @044c6464
def gc(task):
    key, _ = cache_key(task)
    gone = []
    for p in glob.glob(os.path.join(cache_dir(task), "ref.rank*.pt")) + glob.glob(os.path.join(cache_dir(task), "ref.rank*.json")):
        if key[:20] not in os.path.basename(p):
            os.remove(p)
            gone.append(p)
    return gone


# from: kernel_workflow/layer/scripts/synth_ref.py:may_generate:161 @044c6464
def may_generate():
    return os.environ.get(GENERATE_ENV) == "1"


# from: kernel_workflow/layer/scripts/synth_ref.py:index_set_declaration:165 @044c6464
def index_set_declaration(task, meta=None):
    """The index-set declaration of a lite task (facts/index_sets.json; ``meta.index_sets`` when absent)."""
    d = (fact(task, "index_sets") or {}).get("declaration")
    if d is None:
        d = (meta or {}).get("index_sets") or {}
    return d


# ---------------------------------------------------------------------------------------------------------
# the cache
# ---------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/synth_ref.py:_leaves:177 @044c6464
def _leaves(x):
    import torch
    if torch.is_tensor(x):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for v in x for t in _leaves(v)]
    if isinstance(x, dict):
        return [t for v in x.values() for t in _leaves(v)]
    return []


# from: kernel_workflow/layer/scripts/synth_ref.py:cached:188 @044c6464
def cached(task, meta, rank):
    """The cached live reference of ``rank`` (loaded on the CPU), or None when there is no valid cache."""
    key, _ = cache_key(task, meta)
    p = cache_path(task, rank, key)
    if not os.path.isfile(p):
        return None
    import torch
    return torch.load(p, map_location="cpu", weights_only=False)


# from: kernel_workflow/layer/scripts/synth_ref.py:save:198 @044c6464
def save(task, rank, ref, meta=None):
    import torch
    key, detail = cache_key(task, meta)
    p = cache_path(task, rank, key)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}"
    torch.save(ref, tmp)
    os.replace(tmp, p)
    side = dict(detail, key=key, rank=int(rank), n_steps=len(ref.get("steps") or []), written_at=time.time())
    with open(p[:-3] + ".json", "w") as fh:
        json.dump(side, fh, indent=1)
    return p


# from: kernel_workflow/layer/scripts/synth_ref.py:load_for:212 @044c6464
def load_for(task, meta, rank):
    """(ref, generating): the cached ref; else, on a generator process, (None, True); else LiteRefError naming the
    command to run."""
    ref = cached(task, meta, rank)
    if ref is not None:
        return ref, False
    if not may_generate():
        raise LiteRefError(missing_message(task))
    return None, True        # the prefix vehicle generates it in LayerEnv.build (prefix_live.generate)


# ---------------------------------------------------------------------------------------------------------
# build: a native RankPool that generates (GPU)
# ---------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/synth_ref.py:_load:227 @044c6464 cut: loads <task>/mk_ut/<name>.py
def _load(task, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_sr_{name}", os.path.join(task, "mk_ut", f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# from: kernel_workflow/layer/scripts/synth_ref.py:build:235 @044c6464 cut: loads mk_ut/rank_exec.py (was mp_harness.py); widen -> rank_exec.lease_group(meta) (D-9, was tp_group_lock.widen)
def build(task, *, force=False, timeout=3600, cache_to=None, widen=True):
    """Generate every rank's cache with one native RankPool (the task's baseline overlay). ``cache_to``: write
    into another dir (``repro``). ``widen`` False: the caller already holds the TP group and set
    HIP_VISIBLE_DEVICES to it (verify_freeze, mp_harness.main)."""
    task = os.path.abspath(task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    if not is_lite(meta):
        raise LiteRefError(f"{task}: meta.ut_mode is {meta.get('ut_mode') or 'dump'}, not lite: {DEV_TREE_HINT}")
    old = {k: os.environ.get(k) for k in (GENERATE_ENV, CACHE_DIR_ENV)}
    if cache_to:
        os.environ[CACHE_DIR_ENV] = cache_to
    t0 = time.time()
    try:
        st = status(task)
        if st["complete"] and not force:
            return {"ok": True, "built": False, "key": st["key"], "seconds": 0.0, "dir": st["dir"]}
        if force:
            for r in range(int(meta.get("tp") or 1)):
                p = cache_path(task, r, st["key"])
                if os.path.isfile(p):
                    os.remove(p)
        mp = _load(task, "rank_exec")
        os.environ["MK_TASK_DIR"] = task
        # the native leg's overlay (harness_lib.build_candidate_overlay's baseline half; not rebuilt here, so a
        # concurrent harness's _cand_overlay is never touched)
        base = os.path.join(task, "baseline_overlay")
        if not os.path.isdir(base):
            raise LiteRefError(f"{task}: no baseline_overlay/ (task_scaffold vendor)")
        os.environ[GENERATE_ENV] = "1"
        # the TP group of the outer gpu_lock.sh group: lease (rank_exec.lease_group, D-9; no nested lock)
        lease, group = mp.lease_group(meta) if widen else (None, None)
        old_vis = os.environ.get("HIP_VISIBLE_DEVICES")
        if group:
            os.environ["HIP_VISIBLE_DEVICES"] = ",".join(str(g) for g in group)
        try:
            pool = mp.RankPool(task, base, label="synth_ref", timeout=timeout)
            try:
                pool.wait_ready()
            finally:
                pool.close(kill=False)
        finally:
            if old_vis is not None:
                os.environ["HIP_VISIBLE_DEVICES"] = old_vis
            if lease is not None:
                lease.release()
        st = status(task)
        return {"ok": st["complete"], "built": True, "key": st["key"], "ranks": st["ranks"],
                "seconds": round(time.time() - t0, 1), "dir": st["dir"],
                "pool_profile": getattr(pool, "profile", None)}
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# from: kernel_workflow/layer/scripts/synth_ref.py:repro:295 @044c6464
def repro(task, timeout=3600, widen=True):
    """Two independent generations (two native pools, two cache dirs): every rank's file byte-identical."""
    task = os.path.abspath(task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    tp = int(meta.get("tp") or 1)
    root = os.path.join(cache_dir(task), "_repro")
    dirs = [os.path.join(root, "a"), os.path.join(root, "b")]
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    res = [build(task, force=True, timeout=timeout, cache_to=d, widen=widen) for d in dirs]
    key, _ = cache_key(task, meta)
    same, diff = [], []
    for r in range(tp):
        pa, pb = (os.path.join(d, os.path.basename(cache_path(task, r, key))) for d in dirs)
        ok = os.path.isfile(pa) and os.path.isfile(pb) and _sha_file(pa) == _sha_file(pb)
        (same if ok else diff).append(r)
    out = {"ok": not diff and all(x["ok"] for x in res), "identical_ranks": same, "differing_ranks": diff,
           "builds": res, "tensor_diff": _tensor_diff(dirs, key, tp, task) if diff else None}
    if diff and all(x["ok"] for x in res):
        out["statistical"] = repro_statistics(dirs, key, tp, task, meta)
    shutil.rmtree(root, ignore_errors=True)
    return out


# when two generations are not byte-identical (a framework prefill kernel accumulating in a run-
# dependent order), they must still be the same reference in distribution: identical structure, and per context bucket
# every recorded output's RMS within this factor of the other generation's (design §13.4).
# from: kernel_workflow/layer/scripts/synth_ref.py:REPRO_STAT_BAND:323 @044c6464 cut: value bound from CONSTANTS.json
REPRO_STAT_BAND = C["REPRO_STAT_BAND"]


# from: kernel_workflow/layer/scripts/synth_ref.py:repro_statistics:326 @044c6464
def repro_statistics(dirs, key, tp, task, meta):
    """Two generations of a prefix reference compared in distribution: schema (must be identical), per bucket and
    recorded output the RMS ratio (within ``REPRO_STAT_BAND``), which steps' layer inputs are byte-identical, and the
    fraction of differing bytes of every cache's history pages. ``ok`` when the schema is identical and every ratio is
    within the band. Every leg of a run reads ONE cached generation, so the difference never enters a verdict."""
    import torch
    buckets = [int(b) for b in meta.get("context_buckets") or []]
    out = {"band": REPRO_STAT_BAND, "ranks": {}, "ok": True}
    worst = 1.0
    for r in range(tp):
        pa, pb = (os.path.join(d, os.path.basename(cache_path(task, r, key))) for d in dirs)
        a, b = torch.load(pa, weights_only=False), torch.load(pb, weights_only=False)
        sd = schema_diff(a, b)
        sa, sb = ref_stats(a, buckets), ref_stats(b, buckets)
        ratios = []
        for bk, ea in sa.items():
            eb = sb.get(bk) or {}
            for k, v in ea["out"].items():
                w = (eb.get("out") or {}).get(k)
                if v and w:
                    ratios.append(max(v / w, w / v))
            for n, calls in ea["boundaries"].items():
                for c, outs in calls.items():
                    for k, v in outs.items():
                        w = (((eb.get("boundaries") or {}).get(n) or {}).get(c) or {}).get(k)
                        if v and w:
                            ratios.append(max(v / w, w / v))
        same_args = sum(1 for x, y in zip(a["steps"], b["steps"])
                        if all((not torch.is_tensor(u)) or (torch.is_tensor(v) and u.shape == v.shape and torch.equal(
                            u.reshape(-1).view(torch.uint8) if u.dtype != torch.bool else u, v.reshape(-1).view(torch.uint8)
                            if v.dtype != torch.bool else v)) for u, v in zip(x.get("args") or [], y.get("args") or [])))
        kvd = {}
        for x, y in zip(a["steps"], b["steps"]):
            for ea_, eb_ in zip(_kv_records(x), _kv_records(y)):
                pa_, pb_ = (ea_.get("kv_window") or [{}])[0].get("pages"), (eb_.get("kv_window") or [{}])[0].get("pages")
                if torch.is_tensor(pa_) and torch.is_tensor(pb_) and pa_.shape == pb_.shape and pa_.numel():
                    f = float((pa_.contiguous().view(torch.uint8) != pb_.contiguous().view(torch.uint8)).double().mean())
                    k = str(ea_.get("key") or ea_.get("layer_name"))
                    kvd[k] = max(kvd.get(k, 0.0), f)
        mr = max(ratios) if ratios else 1.0
        worst = max(worst, mr)
        ok = not sd and mr <= REPRO_STAT_BAND
        out["ranks"][str(r)] = {"schema_diff": sd[:6], "max_rms_ratio": mr, "args_identical_steps": same_args,
                                "steps": len(a["steps"]), "kv_history_byte_diff_max": kvd, "ok": ok}
        out["ok"] = out["ok"] and ok
    out["max_rms_ratio"] = worst
    return out


# from: kernel_workflow/layer/scripts/synth_ref.py:_kv_records:375 @044c6464
def _kv_records(step):
    ex = step.get("extra") or {}
    return [e for e in ex.get("kv_caches") or [ex] if isinstance(e, dict) and e.get("kv_window")]


# from: kernel_workflow/layer/scripts/synth_ref.py:_tensor_diff:380 @044c6464
def _tensor_diff(dirs, key, tp, task):
    """Where two generations differ (first offenders), for a non-repro report."""
    import torch
    out = []
    for r in range(tp):
        pa, pb = (os.path.join(d, os.path.basename(cache_path(task, r, key))) for d in dirs)
        if not (os.path.isfile(pa) and os.path.isfile(pb)):
            out.append({"rank": r, "missing": True})
            continue
        a, b = torch.load(pa, weights_only=False), torch.load(pb, weights_only=False)

        def walk(x, y, where):
            if torch.is_tensor(x):
                if not (torch.is_tensor(y) and x.shape == y.shape and torch.equal(x, y)):
                    out.append({"rank": r, "where": where})
                return
            if isinstance(x, dict):
                for k in x:
                    walk(x[k], (y or {}).get(k) if isinstance(y, dict) else None, f"{where}.{k}")
            elif isinstance(x, (list, tuple)):
                for i, v in enumerate(x):
                    walk(v, y[i] if isinstance(y, (list, tuple)) and i < len(y) else None, f"{where}[{i}]")
        walk(a, b, "")
        if len(out) > 40:
            break
    return out[:40]


# ---------------------------------------------------------------------------------------------------------
# checks of a live reference (CPU): statistics against the deployment, schema
# ---------------------------------------------------------------------------------------------------------

# Statistics band (docs/ut_lite_design.md §9): per context bucket, the RMS of every recorded layer output and
# boundary call output of the live reference over the deployment's (facts/act_stats.json) must lie in
# [1 / STAT_BAND, STAT_BAND]; the measured ratios are reported in any case.
# from: kernel_workflow/layer/scripts/synth_ref.py:STAT_BAND:415 @044c6464 cut: value bound from CONSTANTS.json
STAT_BAND = C["STAT_BAND"]


# from: kernel_workflow/layer/scripts/synth_ref.py:centered_step_indices:418 @044c6464
def centered_step_indices(man):
    """Indices (in reference order) of the manifest's centered steps (``layer_cases[*].centered_steps``)."""
    out, i = set(), 0
    for c in (man or {}).get("layer_cases") or []:
        cs = {int(x) for x in c.get("centered_steps") or []}
        for _ in c.get("seeds") or [None]:
            for t in range(int(c["steps"])):
                if t in cs:
                    out.add(i)
                i += 1
    return out


# from: kernel_workflow/layer/scripts/synth_ref.py:ref_stats:431 @044c6464
def ref_stats(ref, buckets, skip=()):
    """{bucket: {"out": {k: rms}, "boundaries": {name: {call: {k: rms}}}}} of a reference;
    ``skip``: step indices left out (a lite reference's centered steps)."""
    import torch
    sys.path.insert(0, HERE) if HERE not in sys.path else None
    acc = {}
    for i, s in enumerate(ref.get("steps") or []):
        if i in skip:
            continue
        ex = s.get("extra") or {}
        sl = ex.get("seq_lens")
        if sl is None and ex.get("kv_window"):
            sl = [kw["seq_len"] for kw in ex["kv_window"]]
        L = int(sl[0]) if sl is not None and len(sl) else None
        below = [b for b in buckets if L is not None and b <= L - 1]
        b = str(max(below) if below else (min(buckets) if buckets else None))
        e = acc.setdefault(b, {"out": {}, "boundaries": {}})
        for k, t in enumerate(_leaves(s.get("out"))):
            if t.is_floating_point():
                e["out"].setdefault(str(k), []).append(t)
        for n, calls in (s.get("boundaries") or {}).items():
            for c, call in enumerate(calls or []):
                for k, t in enumerate(_leaves(call.get("out"))):
                    if torch.is_tensor(t) and t.is_floating_point():
                        e["boundaries"].setdefault(n, {}).setdefault(str(c), {}).setdefault(str(k), []).append(t)

    def rms(ts):
        ss = sum(float(t.detach().float().pow(2).sum()) for t in ts)
        n = sum(t.numel() for t in ts)
        return math.sqrt(ss / n) if n else 0.0
    return {b: {"out": {k: rms(v) for k, v in e["out"].items()},
                "boundaries": {n: {c: {k: rms(v) for k, v in cs.items()} for c, cs in calls.items()}
                               for n, calls in e["boundaries"].items()}}
            for b, e in acc.items()}


# from: kernel_workflow/layer/scripts/synth_ref.py:stat_compare:467 @044c6464
def stat_compare(ref, act, buckets, band=STAT_BAND, skip=()):
    """(rows, problems): per bucket and recorded output, live RMS / deployment RMS (facts act_stats); ``skip``: step
    indices left out (the centered steps: a zero-mean token is not the deployment's operating point by design)."""
    live = ref_stats(ref, buckets, skip=skip)
    rows, problems = [], []
    for b, dep in (act.get("buckets") or {}).items():
        lv = live.get(str(b))
        if lv is None:
            continue
        pairs = [(f"out[{k}]", (dep.get("out") or {}).get(k, {}).get("rms"), v) for k, v in lv["out"].items()]
        for n, calls in lv["boundaries"].items():
            for c, outs in calls.items():
                for k, v in outs.items():
                    d = (((dep.get("boundaries") or {}).get(n) or {}).get(c) or {}).get(k) or {}
                    pairs.append((f"{n}[{c}].out[{k}]", d.get("rms"), v))
        for what, d, v in pairs:
            if not isinstance(d, (int, float)) or not d:
                continue
            ratio = v / d if d else None
            rows.append({"bucket": b, "what": what, "deploy_rms": d, "live_rms": v, "ratio": ratio})
            if ratio is None or not (1.0 / band <= ratio <= band):
                problems.append(f"bucket {b} {what}: live RMS {v:.3g} vs deployment {d:.3g} (x{ratio:.3g}, "
                                f"outside [1/{band:g}, {band:g}])")
    return rows, problems


# from: kernel_workflow/layer/scripts/synth_ref.py:_desc:493 @044c6464
def _desc(x):
    import torch
    if torch.is_tensor(x):
        return ("T", tuple(x.shape), str(x.dtype))
    if isinstance(x, dict):
        return {k: _desc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_desc(v) for v in x]
    return ("V", type(x).__name__)


# from: kernel_workflow/layer/scripts/synth_ref.py:schema_diff:504 @044c6464
def schema_diff(a, b, *, step_pairs=None):
    """Differences between two references' schemas (key sets, step structure, boundary names and call counts,
    tensor shapes / dtypes of args, out, boundary args / outs, extra structure); values are not compared.
    ``step_pairs``: [(i_a, i_b)] (default: index by index)."""
    out = []
    if sorted(a) != sorted(b):
        out.append(f"top-level keys {sorted(a)} != {sorted(b)}")
    for k in ("layer", "layer_index", "boundaries", "framework", "skipped", "call_names"):
        if a.get(k) != b.get(k):
            out.append(f"{k}: {a.get(k)!r} != {b.get(k)!r}")
    sa, sb = a.get("steps") or [], b.get("steps") or []
    if len(sa) != len(sb):
        out.append(f"n_steps {len(sa)} != {len(sb)}")
    pairs = step_pairs or list(zip(range(len(sa)), range(len(sb))))

    def walk(x, y, where):
        if isinstance(x, dict) and isinstance(y, dict):
            if sorted(x) != sorted(y):
                out.append(f"{where}: keys {sorted(set(x) ^ set(y))} differ")
            for k in sorted(set(x) & set(y)):
                walk(x[k], y[k], f"{where}.{k}")
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                out.append(f"{where}: length {len(x)} != {len(y)}")
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{where}[{i}]")
        elif x != y:
            out.append(f"{where}: {x} != {y}")
    for i, j in pairs:
        if i < len(sa) and j < len(sb):
            walk(_desc(sa[i]), _desc(sb[j]), f"step[{i}]")
    return out


# from: kernel_workflow/layer/scripts/synth_ref.py:main:538 @044c6464
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "ensure", "status", "gc", "repro"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True)
        p.add_argument("--timeout", type=int, default=3600)
        if name == "build":
            p.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task)
    try:
        if a.cmd in ("build", "ensure"):
            r = build(task, force=getattr(a, "force", False), timeout=a.timeout)
        elif a.cmd == "status":
            r = status(task)
            r["ok"] = r["complete"]
        elif a.cmd == "gc":
            r = {"ok": True, "removed": gc(task)}
        else:
            r = repro(task, timeout=a.timeout)
    except LiteRefError as e:
        r = {"ok": False, "error": str(e)}
    print(json.dumps(r, indent=1, default=str))
    print(f"SYNTH_REF_{a.cmd.upper()}: {'PASS' if r.get('ok') else 'FAIL'}")
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
