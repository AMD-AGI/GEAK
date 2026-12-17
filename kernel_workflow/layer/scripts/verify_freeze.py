#!/usr/bin/env python3
"""Independent check of a frozen layer task: is its unittest a trustworthy oracle?

The layer_extractor reports ``smoke: pass`` about its own work. This script trusts nothing it
reports and re-derives the verdict from the task dir:

  static   (CPU, seconds)
    - the vendored harness is byte-identical to this workflow's (harness_lib, leg_runner,
      overlay_setup, mp_harness, tp_group_lock, layer_capture, the unittest.py shim), so the
      checks below are the harness's, not a copy the agent edited;
    - meta.integrity pins all of it plus cases.py, reference_io/, layer_weights/ and matches;
    - meta has tp / widths / context_buckets / candidate_bind / a finite tol;
    - cases.py defines every hook the multi-rank harness needs and reads no earlier run;
    - the UT-lite (input_source prefix) facts, manifest and pinned checkpoint (check_lite_static).
  run      (GPU, under gpu_lock; implies static)
    - the live reference (synth_ref build): reproducible; same steps on every rank, every context
      bucket recorded, finite non-zero outputs, the KV window on every step;
    - the stub candidate (== native) against the native legs: every rank passes eager, random,
      graph replay (graph regime), sequence and independence, with errors far below tol, and the
      native run-to-run noise is far below tol;
    - timing: one case per width x context bucket, speedup within [0.90, 1.10], every rank timed,
      receipts primed under read-evict;
    - negative controls injected HERE around the task's own adapter (no agent involvement):
        noop          wrapper only                         must PASS  (the wrapper is sound)
        within_tol    outputs * (1 + tol/10)               must PASS  (tol is not tighter than stated)
        scale_out     outputs * (1 + 4 tol)                must FAIL in eager, random, sequence (+graph)
        rank_skew     scale_out on the last rank only      must FAIL on that rank
        stale_output  every call returns the first output  must FAIL in random
                      of its input shape
        skip_kv_write the layer's KV write is undone       must FAIL in sequence
      A control that passes means the unittest cannot see that class of bug.

  cd <task> && bash $GPU_LOCK <pool> python3 verify_freeze.py --task . [--static-only]

Prints ``FREEZE_VERIFY: PASS|FAIL`` and writes the full report (default
``<EVAL_DIR>/verify/<task>.json``). Exit 0 iff PASS. Only ut_mode lite, input_source prefix tasks.
"""

from __future__ import annotations

import argparse
import ast
import glob
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_WF = os.path.dirname(_HERE)                       # <GEAK>/kernel_workflow/layer
_E2E = os.path.join(os.path.dirname(os.path.dirname(_WF)), "e2e_workflow", "scripts")   # GEAK's upstream harness

CANONICAL = {
    "harness_lib.py": os.path.join(_E2E, "harness_lib.py"),
    "leg_runner.py": os.path.join(_E2E, "leg_runner.py"),
    "overlay_setup.py": os.path.join(_E2E, "overlay_setup.py"),
    "mp_harness.py": os.path.join(_HERE, "mp_harness.py"),
    "tp_group_lock.py": os.path.join(_HERE, "tp_group_lock.py"),
    "layer_capture.py": os.path.join(_HERE, "layer_capture.py"),
    "cases_vllm.py": os.path.join(_HERE, "cases_vllm.py"),
    "layer_compare.py": os.path.join(_HERE, "layer_compare.py"),
}
REQUIRED_PINS = tuple(CANONICAL) + ("unittest.py", "cases.py", "reference_io")


def _frameworks():
    sys.path.insert(0, _HERE)
    try:
        import frameworks
    finally:
        sys.path.pop(0)
    return frameworks


def _topk_out():
    """scripts/topk_out.py (U3: a layer's own returned top-k)."""
    m = sys.modules.get("_vf_topk_out")
    if m is None:
        spec = importlib.util.spec_from_file_location("_vf_topk_out", os.path.join(_HERE, "topk_out.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["_vf_topk_out"] = m
        spec.loader.exec_module(m)
    return m


def canonical(meta=None):
    """The vendored harness files of a task and their canonical sources, by the task's framework
    (``meta.framework.name``; a meta without one is a vLLM task): vLLM is ``CANONICAL``; SGLang adds its
    own layer harness (``frameworks.SGLANG.own_files``); both add the lite generator (``frameworks.lite_files``);
    a task whose meta names the top-k harness or declares a returned top-k (U3) adds ``topk_out.FILES``."""
    F = _frameworks()
    fw = F.of(meta or {})
    out = dict(CANONICAL)
    for name in tuple(fw.own_files) + tuple(F.lite_files(meta or {})) + tuple(_topk_out().files_for(meta or {})):
        out.setdefault(name, os.path.join(_HERE, name))
    return out


def required_pins(meta=None):
    """Pins a task must carry: the vendored harness, unittest.py, cases.py, reference_io (json summaries only)
    and what the generated reference is a function of."""
    return tuple(canonical(meta)) + ("unittest.py", "cases.py", "reference_io", "ut_manifest.json", "facts")
REQUIRED_HOOKS = ("setup", "call", "timing_cases", "random_shapes", "eager_cases", "sequence_cases",
                  "independence_pair")
VALUE_SECTIONS = ("eager", "random", "graph_replay", "sequence")
SPEEDUP_BAND = (0.90, 1.10)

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


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tol(meta):
    t = meta.get("tol") or (meta.get("numerics") or {}).get("layer_tol")
    try:
        t = float(t)
    except (TypeError, ValueError):
        return None
    return t if math.isfinite(t) and t > 0 else None


class Report:
    def __init__(self):
        self.errors, self.warnings, self.info = [], [], {}

    def err(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    @property
    def ok(self):
        return not self.errors

    def as_dict(self):
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, **self.info}


# ---------------------------------------------------------------------------
# static
# ---------------------------------------------------------------------------

def check_harness(task, rep, meta=None):
    names = dict(canonical(meta))
    for name in _topk_out().files_for(meta or {}, task):     # present in the task: byte-checked too (U3)
        names.setdefault(name, os.path.join(_HERE, name))
    for name, src in names.items():
        p = os.path.join(task, name)
        if not os.path.isfile(p):
            rep.err(f"vendored {name} missing")
        elif not os.path.isfile(src):
            rep.err(f"canonical {src} missing; cannot vouch for {name}")
        elif _sha(p) != _sha(src):
            rep.err(f"vendored {name} differs from {src} (edited, or vendored from another version)")
    sys.path.insert(0, _HERE)
    try:
        import task_scaffold
    finally:
        sys.path.pop(0)
    shim = os.path.join(task, "unittest.py")
    if not os.path.isfile(shim) or open(shim).read() != task_scaffold.UNITTEST_SHIM:
        rep.err("unittest.py is not the task_scaffold shim")


def check_meta(task, meta, rep):
    for k in ("tp", "widths", "context_buckets", "candidate_bind", "target_callable", "regime"):
        if meta.get(k) in (None, "", []):
            rep.err(f"meta.{k} missing")
    if _frameworks().name_of(meta) == "vllm":    # the layout the vLLM replay will use (cases_vllm.LayerEnv.planned_kv)
        rep.info["kv_replay_layout"] = "planned"
    tol = _tol(meta)
    if tol is None:
        rep.err("meta.tol (or numerics.layer_tol) is not a finite positive number")
    elif tol > 0.1:
        rep.warn(f"tol={tol} is loose for a layer oracle")
    integ = meta.get("integrity") or {}
    for rel in required_pins(meta) + (("layer_weights",) if os.path.isdir(os.path.join(task, "layer_weights")) else ()):
        if rel not in integ:
            rep.err(f"meta.integrity does not pin {rel}")
    mp = _load("_vf_mp_harness", os.path.join(_HERE, "mp_harness.py"))
    for bad in mp.verify_integrity(task, meta, cache=False):
        rep.err(f"integrity: {bad}")
    nc = (meta.get("numerics") or {}).get("negative_controls") or {}
    n_ctl = max(len(nc), len(task_controls(task, meta)))
    if n_ctl < 4:
        rep.warn(f"{n_ctl} task negative controls (controls/ or meta.numerics.negative_controls; role asks for 4)")
    for name, v in nc.items():
        e = (v or {}).get("min_failing_err") if isinstance(v, dict) else None
        if isinstance(e, (int, float)) and math.isfinite(e):
            if tol and e <= tol:
                rep.err(f"agent negative control {name}: min_failing_err={e} does not clear tol={tol}")
            continue
        # no finite failing error: caught only if one of its failing checks has cases that failed without a finite
        # error (``nonfinite_cases``: e.g. the exact KV-write comparison, NaN / inf outputs), which fail at every tol
        # (contract_stage.control_at counts them the same way; this module's own recorder leaves the error None)
        nf = (v or {}).get("nonfinite_cases") if isinstance(v, dict) else None
        checks = (v or {}).get("checks") if isinstance(v, dict) else None
        if not (isinstance(nf, dict) and any(nf.get(c) for c in (checks or []))):
            rep.err(f"agent negative control {name}: min_failing_err={e} does not clear tol={tol}")


IMAGE_DIGEST_ENV = "IMAGE_DIGEST"     # the running image's digest (contract_draft.IMAGE_DIGEST_ENV, the same variable)


def installed_commit(name):
    """Git hash of the installed framework from its version string (``0.32.1rc1.dev602+g5d35ce393...``)."""
    try:
        from importlib.metadata import version
        v = version(name)
    except Exception:
        return None, None
    m = re.search(r"\+g([0-9a-f]{7,40})", v)
    return v, (m.group(1) if m else None)


def _git_head(src):
    import subprocess
    try:
        r = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() or None
    except Exception:
        return None


def _same_commit(a, b):
    a, b = (a or "").lower(), (b or "").lower()
    return bool(a and b) and (a.startswith(b) or b.startswith(a))


def check_framework(meta, rep, framework_src=""):
    """The task was frozen on the framework this process would run, and a patch target is that code."""
    fw = meta.get("framework") or {}
    name = str(fw.get("name") or "")
    ver, inst = installed_commit(name) if name else (None, None)
    info = {"name": name, "meta_commit": fw.get("commit"), "installed_version": ver, "installed_commit": inst}
    if ver is None:
        rep.err(f"framework {name or '?'} is not installed here")
    elif not fw.get("commit"):
        rep.err("meta.framework.commit missing")
    elif inst and not _same_commit(fw["commit"], inst):
        rep.err(f"task frozen on {name} {fw['commit']} but {ver} is installed: the oracle is for another build")
    elif not inst:
        # a release build (e.g. an SGLang wheel "0.5.x") has no +g<hash>: the commit cannot be compared -- said so, and
        # the image the task was frozen in (meta.framework.image_digest) is compared with this one's when both known
        rep.warn(f"installed {name} {ver} has no +g<commit> in its version: the 'frozen on another build' check by "
                 f"commit is skipped (meta.framework.commit {fw.get('commit')!r})")
        want, have = str(fw.get("image_digest") or ""), str(os.environ.get(IMAGE_DIGEST_ENV) or "")
        info.update(meta_image_digest=want or None, image_digest=have or None)
        if want and have and want != have:
            rep.err(f"task frozen in image {want} but this is image {have} ({IMAGE_DIGEST_ENV}): the oracle is for "
                    "another build")
        elif not (want and have):
            rep.warn(f"the image digest cannot be compared either (meta.framework.image_digest "
                     f"{want or 'not recorded'}, ${IMAGE_DIGEST_ENV} {have or 'unset'})")
    src = framework_src or fw.get("src") or ""
    if src:
        head = _git_head(src)
        info.update(src=src, src_commit=head)
        if inst and head and not _same_commit(head, inst):
            rep.warn(f"framework_src {src} is at {head[:12]} but the installed {name} is {inst}: an adapter "
                     "patch made against framework_src may not match the code that runs")
    rep.info["framework"] = info


def check_cases_source(task, eval_dir, rep, graph):
    path = os.path.join(task, "cases.py")
    if not os.path.isfile(path):
        rep.err("cases.py missing")
        return
    src = open(path).read()
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        rep.err(f"cases.py does not parse: {exc}")
        return
    defs = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for hook in REQUIRED_HOOKS + (("replay",) if graph else ()):
        if hook not in defs:
            rep.err(f"cases.py has no top-level {hook}()")
    root = os.path.dirname(os.path.abspath(eval_dir))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            if "runs_archive" in s or (("/runs/" in s or s.startswith(root + os.sep))
                                       and os.path.isabs(s) and not s.startswith(os.path.abspath(eval_dir))):
                rep.err(f"cases.py references a path outside this run: {s}")
    if os.path.isdir(os.path.join(task, "layer_weights")):
        if re.search(r"from_engine_args|\bLLM\(", src):
            rep.warn("cases.py boots a full engine although layer_weights/ exists (slow legs)")
        check_weight_source(tree, task, rep)


CKPT_CALLS = ("safe_open", "load_file", "load_weights", "weight_loader", "load_state_dict_from_url")
CKPT_STRINGS = (".safetensors", ".index.json", ".bin")


def _call_name(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _has_deep_keys(task):
    for p in sorted(glob.glob(os.path.join(task, "layer_weights", "rank*.json"))):
        try:
            if json.load(open(p)).get("deep"):
                return True
        except (OSError, ValueError):
            pass
    return False


def check_weight_source(tree, task, rep):
    """The layer must come from the pinned layer_weights/, restored strict: a cases.py that reads the
    checkpoint, or restores non-strict and patches the gaps, runs weights that the pins do not cover."""
    restores, env_builds = [], 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in CKPT_CALLS:
                rep.err(f"cases.py line {node.lineno}: {name}() reads checkpoint weights; restore everything "
                        "from layer_weights/ (restore_layer_weights, strict, postprocess=...)")
            elif name == "restore_layer_weights":
                restores.append(node)
            elif name == "build" and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "LayerEnv":
                # The vendored, pinned cases_vllm.LayerEnv.build always restores strict with vllm_postprocess.
                env_builds += 1
            elif name == "DecoderCases":
                # cases_vllm.DecoderCases.setup builds through LayerEnv.build.
                env_builds += 1
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and any(node.value.endswith(s) or f"*{s}" in node.value for s in CKPT_STRINGS):
            rep.err(f"cases.py line {node.lineno}: references checkpoint files ({node.value!r})")
    if not restores and not env_builds:
        rep.err("cases.py never calls restore_layer_weights (or cases_vllm.LayerEnv.build) although layer_weights/ exists")
    deep = _has_deep_keys(task)
    for node in restores:
        kw = {k.arg: k.value for k in node.keywords}
        strict = kw.get("strict")
        if strict is not None and not (isinstance(strict, ast.Constant) and strict.value is True):
            rep.err(f"cases.py line {node.lineno}: restore_layer_weights must run strict (the default)")
        if deep and "postprocess" not in kw:
            rep.err(f"cases.py line {node.lineno}: layer_weights/ has deep tensors but restore_layer_weights "
                    "gets no postprocess= (e.g. vllm_postprocess), so their holders do not exist yet")


def check_reference_io(task, meta, rep, need_kv=True, load=None, what="live reference"):
    """The reference's structure on every rank. ``load(rank)``: the reference dict (the live reference,
    ``synth_ref.cached``)."""
    try:
        import torch
    except ImportError:
        rep.err("torch is needed to inspect the live reference")
        return
    lc = _load("_vf_layer_capture", CANONICAL["layer_capture.py"])  # kv_entries: both capture formats
    tp, buckets = int(meta.get("tp", 1)), [int(b) for b in meta.get("context_buckets") or []]
    steps_per_rank, outs0, info, kv_refused = [], None, {}, False
    iset_steps = []   # per rank: the steps' index-set evidence only (layer_capture.index_set_problems)
    for r in range(tp):
        d = load(r)
        if d is None:
            rep.err(f"{what}: rank {r} missing")
            continue
        steps = d.get("steps") or []
        steps_per_rank.append(len(steps))
        iset_steps.append([{"extra": {"index_sets": (s.get("extra") or {})["index_sets"]}}
                           if "index_sets" in (s.get("extra") or {}) else {} for s in steps])
        keys0 = {}
        if meta.get("representative_index") is not None and d.get("layer_index") != meta["representative_index"]:
            rep.err(f"rank{r}: captured layer_index {d.get('layer_index')} != meta.representative_index")
        seq = []
        for i, s in enumerate(steps):
            ex = s.get("extra") or {}
            if ex.get("_error"):
                rep.err(f"rank{r} step {i}: capture error {ex['_error']}")
            sl = lc.step_seq_lens(ex)
            if sl is not None:
                seq.append(int(sl.max()) if hasattr(sl, "max") else int(max(sl)))
            ents = lc.kv_entries(ex)
            has_kv = any(lc.has_pages(e) for e in ents)
            for msg in _kv_entry_problems(ents, lc.is_multi_cache(ex)):
                rep.err(f"rank{r} step {i}: {msg}")
            keys = sorted(str(e.get("key")) for e in ents)
            if lc.is_multi_cache(ex):
                if keys0.setdefault(r, keys) != keys:
                    rep.err(f"rank{r} step {i}: KV caches {keys} != the rank's first step's {keys0[r]}")
            if need_kv and not has_kv:
                rep.err(f"rank{r} step {i}: no KV window pages")
            if not need_kv and has_kv and not kv_refused:
                kv_refused = True
                rep.err("--no-kv on a layer whose capture has KV-cache pages: the KV write must be tested")
            outs = [t for t in _flat(s.get("out")) if torch.is_tensor(t)]
            if not outs:
                rep.err(f"rank{r} step {i}: no output tensors")
            for t in outs:
                tf = t.float()
                if not torch.isfinite(tf).all():
                    rep.err(f"rank{r} step {i}: non-finite output")
                elif tf.abs().max() == 0:
                    rep.err(f"rank{r} step {i}: all-zero output")
            if r == 0:
                outs0 = outs0 or {}
                outs0[i] = outs
            elif outs0 and i in outs0 and outs and outs0[i]:
                a, b = outs0[i][0].float(), outs[0].float()
                if a.shape == b.shape:
                    diff = float((a - b).abs().max() / max(float(a.abs().max()), 1e-30))
                    info[f"rank{r}_vs_rank0_step{i}"] = diff
        for b in buckets:
            if not any(b <= L <= int(b * 1.1) + 64 for L in seq):
                rep.err(f"rank{r}: no captured step at context bucket {b} (seq_lens {sorted(set(seq))[:8]})")
    if steps_per_rank and (len(set(steps_per_rank)) != 1 or steps_per_rank[0] == 0):
        rep.err(f"{what} steps per rank differ or are zero: {steps_per_rank}")
    worst = max(info.values()) if info else None
    rep.info["live_reference"] = {"steps_per_rank": steps_per_rank, "max_cross_rank_rel_diff": worst}
    if worst is not None and worst > 1e-3:
        rep.warn(f"layer output differs across ranks (rel {worst:.3g}); expected replicated after all-reduce")
    if not os.path.isdir(os.path.join(task, "layer_weights")):
        rep.warn("layer_weights/ absent: cases.py must load the checkpoint in every leg")
    if hasattr(lc, "index_set_problems"):
        check_index_sets(lc, iset_steps, meta, rep)


def check_index_sets(lc, iset_steps, meta, rep):
    """Unordered index sets (layer_capture.IndexSetTracker): the capture's evidence is consistent across
    steps and ranks, and meta.index_sets equals the declaration derived from reference_io, so a capture
    whose oracle was canonicalised is never replayed without the same canonicalisation (and vice versa).
    A buffer written but not set-like is left in captured order: a warning naming it."""
    errors, notes, decl = lc.index_set_problems(iset_steps)
    for e in errors:
        rep.err(f"index sets: {e}")
    for n in notes:
        rep.warn(f"index sets: {n}")
    want = meta.get("index_sets") or {}
    if decl != want:
        if decl and not want:
            rep.err(f"index sets: reference_io was canonicalised for {sorted(decl)} but meta.index_sets is missing "
                    "(re-run freeze_layer generate)")
        else:
            rep.err(f"index sets: meta.index_sets {want} != the declaration derived from reference_io {decl}")
    if decl:
        rep.info["index_sets"] = decl


def _kv_entry_problems(ents, multi):
    """Per-cache consistency of one step's KV records (``layer_capture.kv_entries``): per-cache capture
    errors (several caches), pages hold one block per recorded block id, and every written slot
    (``slot // entries_per_block``: slots count entries, ``tokens_per_entry`` tokens each) falls in a
    block the cache's window recorded, which catches a slot recorded in other units than the cache's."""
    out = []
    # a speculative-decode verify step (D1: a state cache's ``spec_decode``): q written tokens per sequence
    q = next((int(e["spec_decode"]["q"]) for e in ents
              if isinstance(e.get("spec_decode"), dict) and e["spec_decode"].get("q")), 1)
    for e in ents:
        k = e.get("key")
        if e.get("status") == "no_cache":
            continue
        if multi and e.get("_error"):
            out.append(f"cache {k}: capture error {e['_error']}")
        kws = [pg for pg in e.get("kv_window") or [] if isinstance(pg, dict)]
        bd = int(e.get("kv_block_dim") or 0)
        ids = set()
        for pg in kws:
            b, p = pg.get("block_ids"), pg.get("pages")
            nb = len(b) if b is not None else 0
            ids.update(int(x) for x in (b.tolist() if hasattr(b, "tolist") else b or []))
            if hasattr(p, "shape") and len(p.shape) > bd and int(p.shape[bd]) != nb:
                out.append(f"cache {k}: seq_len {pg.get('seq_len')}: {int(p.shape[bd])} page blocks != "
                           f"{nb} block ids")
        epb, sm = e.get("entries_per_block"), e.get("slot_mapping")
        if not (kws and epb and hasattr(sm, "tolist")):
            continue
        if q > 1 and int(sm.numel()) == q * len(kws):
            # a verify step: sequence i's q slots (positions seq_len - q .. seq_len - 1) in ITS recorded blocks
            flat = [int(x) for x in sm.reshape(-1).tolist()]
            for i, pg in enumerate(kws):
                b = pg.get("block_ids")
                own = {int(x) for x in (b.tolist() if hasattr(b, "tolist") else b or [])}
                bad = [x for x in flat[i * q:(i + 1) * q] if x >= 0 and x // int(epb) not in own]
                if bad:
                    out.append(f"cache {k}: verify sequence {i} (seq_len {pg.get('seq_len')}): slot(s) {bad[:4]} "
                               f"map (slot // entries_per_block {epb}) to block(s) "
                               f"{sorted({x // int(epb) for x in bad})[:4]} outside its recorded blocks "
                               f"{sorted(own)[:8]} (tokens_per_entry {e.get('tokens_per_entry')}): slot units do "
                               "not match the cache's")
            continue
        per_request = sm.reshape(-1).tolist()
        if q == 1 and e.get("bound_layout") and len(per_request) == len(kws):
            # a bound-layout cache (Qwen4Exp QSA index caches): each request's slot in entry units on its own page
            # (a ring: the one page; a compressed cache: -1 unless the token closes a group of tokens_per_entry)
            bs, tpe = int(e["block_size"]), int(e["tokens_per_entry"])
            for i, (slot, pg) in enumerate(zip(per_request, kws)):
                pos = int(pg["seq_len"]) - 1
                logical = 0 if e.get("circular") else pos // bs
                offset = logical - int(pg["first_block"])
                blocks = pg["block_ids"]
                block = int(blocks[offset]) if 0 <= offset < len(blocks) else 0
                expected = -1 if (pos + 1) % tpe else block * int(epb) + (pos % bs) // tpe
                if block <= 0 or int(slot) != expected:
                    out.append(f"cache {k}: request {i}: page {block}, slot {slot}, expected {expected}")
        slots = [int(x) for x in sm.reshape(-1).tolist() if int(x) >= 0]
        if len(slots) > len(kws):
            continue  # more than one written token per sequence (not a decode step): no window to hold them
        bad = [x for x in slots if x // int(epb) not in ids]
        if bad:
            out.append(f"cache {k}: slot(s) {bad[:4]} map (slot // entries_per_block {epb}) to block(s) "
                       f"{sorted({x // int(epb) for x in bad})[:4]} outside the recorded blocks {sorted(ids)[:8]}"
                       f" (tokens_per_entry {e.get('tokens_per_entry')}): slot units do not match the cache's")
    return out


def _flat(x):
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from _flat(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _flat(y)
    elif x is not None:
        yield x


def check_lite_static(task, meta, rep, need_kv=True):
    """UT-lite (docs/ut_lite_design.md §9), without a GPU: no activation dump in the task; the deployment facts
    complete (facts.py check); the manifest valid and covering every deployed (width, context bucket)
    (ut_manifest.problems); the manifest's generator version is the vendored synth_ref's; real weights are
    there when the manifest says so; a KV-less run (--no-kv) only for a layer whose facts record no KV cache."""
    sys.path.insert(0, _HERE)
    try:
        import facts as F
        import ut_manifest as UM
    finally:
        sys.path.pop(0)
    dumps = sorted(os.path.relpath(os.path.join(r, f), task) for r, _, fs in os.walk(os.path.join(task, "reference_io"))
                   for f in fs if f.endswith(".pt"))
    if dumps:
        rep.err(f"UT-lite task holds an activation dump {dumps[:4]}: a lite reference is generated, never captured")
    for p in F.check(task, meta):
        rep.err(f"UT-lite facts: {p}")
    try:
        man = UM.load(task)
    except FileNotFoundError as e:
        rep.err(f"UT-lite: {e}")
        return
    for p in UM.problems(man, meta):
        rep.err(f"UT-lite manifest: {p}")
    sr = _load("_vf_synth_ref", os.path.join(task, "synth_ref.py")) if os.path.isfile(os.path.join(task, "synth_ref.py")) else None
    gen = (man.get("generator") or {}).get("version")
    if str(man.get("input_source") or "capture") != "prefix":
        rep.err(f"UT-lite manifest input_source {man.get('input_source') or 'capture'!r}: only prefix is supported "
                f"({_frameworks().DEV_TREE_HINT})")
    else:
        # U10: the reference is the in-process truncated model's (prefix_live.py), the weights the checkpoint's
        if str(meta.get("input_source") or "capture") != "prefix":
            rep.err("UT-lite manifest input_source prefix but meta.input_source is not prefix (vendoring / pins)")
        pl = _load("_vf_prefix_live", os.path.join(task, "prefix_live.py")) \
            if os.path.isfile(os.path.join(task, "prefix_live.py")) else None
        if pl is None:
            rep.err("UT-lite prefix task without a vendored prefix_live.py")
        elif gen is not None and str(gen) != str(pl.VERSION):
            rep.err(f"UT-lite manifest was written for prefix_live version {gen}, the vendored one is {pl.VERSION}: "
                    "regenerate the manifest")
        sgen = (man.get("generator") or {}).get("synth_ref")
        if sr is not None and sgen is not None and str(sgen) != str(sr.GENERATOR_VERSION):
            rep.err(f"UT-lite manifest was written for synth_ref version {sgen}, the vendored one is {sr.GENERATOR_VERSION}")
        wdumps = sorted(os.path.relpath(os.path.join(r, f), task) for r, _, fs in
                        os.walk(os.path.join(task, "layer_weights")) for f in fs if f.endswith(".pt"))
        if man.get("weights_source") == "checkpoint" and wdumps:
            rep.err(f"weights_source checkpoint but the task holds a weight dump {wdumps[:4]}: real weights are read "
                    "from the checkpoint only, never stored")
        pls = None
        if _frameworks().name_of(meta) == "sglang":
            # U11: the SGLang generator (its cut keeps layer L+1) and the manifest's identity of the SGLang files
            p = os.path.join(task, "prefix_live_sglang.py")
            pls = _load("_vf_prefix_live_sglang", p) if os.path.isfile(p) else None
            if pls is None:
                rep.err("UT-lite SGLang prefix task without a vendored prefix_live_sglang.py")
            else:
                for b in pls.identity_problems(task, man):
                    rep.err(f"UT-lite SGLang prefix manifest: {b}")
        if man.get("weights_source") == "checkpoint" and pl is not None:
            ck = F.read(task, "checkpoint")
            if not ck:
                rep.err("weights_source checkpoint without facts/checkpoint.json (the pruned checkpoint's pin)")
            else:
                try:
                    model_dir, _k = (pls or pl).pruned_model(meta, build=False)
                    bad = pl.check_checkpoint(task, meta, model_dir, full=True)
                except Exception as exc:  # noqa: BLE001
                    bad = [f"{type(exc).__name__}: {exc}"]
                for b in bad:
                    rep.err(f"pruned checkpoint vs facts/checkpoint.json: {b}")
                rep.info["checkpoint"] = {"pruned": ck.get("pruned_name"), "shards": len(ck.get("shards") or {}),
                                          "verified_sha256": not bad}
    if man.get("weights_source", "real") == "real" and not os.path.isdir(os.path.join(task, "layer_weights")):
        rep.err("UT-lite manifest says weights_source real but layer_weights/ is absent")
    kv = F.read(task, "kv", {}) or {}
    has_kv = any(c.get("status") != "no_cache" for c in kv.get("caches") or [])
    if not need_kv and has_kv:
        rep.err("--no-kv on a layer whose facts record KV caches: the KV write must be tested")
    rep.info["ut_lite"] = {"manifest_cases": [c.get("sig") for c in man.get("layer_cases") or []],
                           "manifest_sha": UM.sha(man), "weights_source": man.get("weights_source"),
                           "input_source": man.get("input_source") or "capture",
                           "facts": sorted(f[:-5] for f in os.listdir(os.path.join(task, "facts"))
                                           if f.endswith(".json")) if os.path.isdir(os.path.join(task, "facts")) else []}


def check_lite_gpu(task, meta, rep, need_kv=True, repro=True):
    """UT-lite, GPU (the caller holds the TP group): generate the live reference (synth_ref build; a valid cache
    is reused), check it is reproducible (two independent generations byte-identical on every rank) and hold it to
    the reference structure checks (``check_reference_io`` on the live reference). False when the reference
    could not be produced (nothing else can run)."""
    sr = _load("_vf_synth_ref", os.path.join(task, "synth_ref.py"))
    t0 = time.time()
    try:
        b = sr.build(task, widen=False)
    except Exception as exc:  # noqa: BLE001
        b = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    info = {"build": {k: b.get(k) for k in ("ok", "built", "key", "seconds", "timeout", "error")}}
    rep.info["ut_lite_gpu"] = info
    if not b.get("ok"):
        rep.err(f"UT-lite: the live reference could not be generated: {b.get('error') or b}")
        return False
    if repro:
        try:
            r = sr.repro(task, widen=False)
        except Exception as exc:  # noqa: BLE001  (SYNTH_REF_TIMEOUT: one generation ran out; its line says how to raise it)
            info["repro"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            rep.err(f"UT-lite: the reproducibility generation failed: {exc}")
            return False
        info["repro"] = {k: r.get(k) for k in ("ok", "identical_ranks", "differing_ranks", "tensor_diff")}
        st = r.get("statistical")
        if st is not None:
            info["repro"]["statistical"] = st
        if not r.get("ok") and st and st.get("ok"):
            # input_source prefix (design §13.4): a framework prefill kernel accumulates in a run-dependent order, so two
            # generations are not byte-identical; they are the same reference in distribution, and every leg of a run
            # reads the one cached generation (the difference never enters a verdict). Stated, never silent.
            info["repro"]["mode"] = "statistical"
            rep.warn(f"UT-lite prefix: two generations are not byte-identical (ranks {r.get('differing_ranks')}; first: "
                     f"{(r.get('tensor_diff') or [])[:2]}): a framework prefill kernel accumulates in a run-dependent "
                     f"order. Accepted as reproducible in distribution: identical schema, every recorded output's RMS "
                     f"within {st.get('band')}x (max {st.get('max_rms_ratio'):.4f}); layer inputs byte-identical on "
                     f"{[(k, v.get('args_identical_steps'), v.get('steps')) for k, v in (st.get('ranks') or {}).items()][:1]} "
                     f"steps; every leg reads the one cached reference")
        elif not r.get("ok"):
            rep.err(f"UT-lite: two generations of the live reference differ (ranks {r.get('differing_ranks')}; "
                    f"first: {(r.get('tensor_diff') or [])[:3]}"
                    + (f"; not even in distribution: {json.dumps(st)[:400]}" if st else "")
                    + "): the reference is not a function of the seeds")
    check_reference_io(task, meta, rep, need_kv=need_kv, load=lambda r: sr.cached(task, meta, r),
                       what="live reference")
    T = _topk_out()
    if T.declared(meta) or T.files_for(meta, task):
        # U3: the live reference's returned top-k against the declaration (both directions), every rank
        for r in range(int(meta.get("tp") or 1)):
            for p in T.reference_problems(sr.cached(task, meta, r), T.declared(meta)):
                rep.err(f"live reference rank {r}: returned top-k: {p}")
    # input_source prefix: the inputs and the KV history are the model's own activations on the manifest's
    # tokens; there are no deployment statistics to hold them to (facts/act_stats.json is derived from this
    # reference itself); see design §13.
    info["stats"] = {"band": sr.STAT_BAND, "skipped": "input_source prefix: no deployment statistics (no capture)"}
    info["seconds"] = round(time.time() - t0, 1)
    return True


def run_static(task, meta, rep, graph, need_kv=True, framework_src="", check_fw=True):
    eval_dir = os.path.dirname(os.path.dirname(task))
    check_harness(task, rep, meta)
    check_meta(task, meta, rep)
    if check_fw:
        check_framework(meta, rep, framework_src)
    check_cases_source(task, eval_dir, rep, graph)
    check_lite_static(task, meta, rep, need_kv=need_kv)   # the live reference is checked on the GPU
    check_task_controls(task, meta, rep, graph)
    check_topk_out(task, meta, rep)


def check_topk_out(task, meta, rep):
    """U3, a layer whose own returned top-k is judged (``meta.compare.topk_out``) or a task with the top-k harness
    (``topk_out.files_for``); nothing for any other task. Harness: cases.py loads it, the manifest names its bytes.
    Declared: the declared form / rule and the required ``corrupt_topk_out`` control listed; facts/topk_out.json
    present, agreeing with the declaration, every rank's reference positions int [w, k] in [0, seq_len) or -1,
    canonical and set-like (``topk_out.reference_problems``) is ``facts.check``'s (run by check_lite_static); the
    consumer layers named (``consumer.layers`` a list, not None: the handoff to the next layers' prev_topk_indices
    is part of the contract); the live reference itself is checked on the GPU (check_lite_gpu). Only adds errors."""
    T = _topk_out()
    files = T.files_for(meta, task)
    decl = T.declared(meta)
    if not files and not decl:
        return
    try:
        with open(os.path.join(task, "cases.py")) as fh:
            src = fh.read()
    except OSError:
        src = ""
    if T.HARNESS not in src:
        rep.err(f"top-k harness: cases.py does not load {T.HARNESS} (the layer's returned top-k would go unchecked)")
    man = _json_file(os.path.join(task, "ut_manifest.json")) or {}
    want = ((man.get("generator") or {}).get("sglang_topk"))
    if want is not None:
        for f in T.FILES:
            p = os.path.join(task, f)
            if not os.path.isfile(p) or want.get(f) != _sha(p):
                rep.err(f"top-k harness: ut_manifest.json generator.sglang_topk[{f}] does not match the vendored {f}")
    elif files:
        rep.err("top-k harness: ut_manifest.json has no generator.sglang_topk (the reference cache key must name the "
                "recorder's files)")
    if not decl:
        return
    if decl.get("form") != T.FORM or decl.get("rule") != T.RULE:
        rep.err(f"meta.compare.topk_out form/rule {decl.get('form')!r}/{decl.get('rule')!r} != {T.FORM!r}/{T.RULE!r}")
    fact = _json_file(os.path.join(task, "facts", f"{T.FACT}.json"))
    _, warns = T.facts_problems(fact, decl)     # its errors are facts.check's (check_lite_static: "UT-lite facts")
    for w in warns:
        rep.warn(f"returned top-k: {w}")
    if not isinstance((decl.get("consumer") or {}).get("layers"), list):
        rep.err("meta.compare.topk_out.consumer.layers is unresolved: the layers that read this top-k as "
                f"{T.CONSUMER_ARG} must be named (freeze_layer.topk_consumers on the model config; re-run generate)")
    specs = _json_file(os.path.join(task, TASK_CONTROLS_DIR, "controls.json")) or {}
    if T.REQUIRED_CONTROL not in specs:
        rep.err(f"returned top-k: controls/controls.json lacks {T.REQUIRED_CONTROL} (a corrupted returned top-k must be "
                "shown to fail)")
    rep.info["topk_out"] = {"width": decl.get("width"), "consumers": (decl.get("consumer") or {}).get("layers"),
                            "facts": bool(fact)}


def _json_file(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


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
    for name in sorted(set(specs) - found):
        rep.err(f"task control {name}: listed in controls.json but {TASK_CONTROLS_DIR}/{name}/ is missing")
    for name, impl, _ in task_controls(task, meta):
        spec = specs.get(name)
        if not isinstance(spec, dict):
            rep.err(f"task control {name}: not listed in controls.json")
            continue
        checks = spec.get("checks")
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


# ---------------------------------------------------------------------------
# run: correctness / timing evaluation
# ---------------------------------------------------------------------------

def _value_cases(section):
    return [c for c in section or [] if isinstance(c, dict) and c.get("case") != "output_independence"]


def _failing(section):
    return [c for c in _value_cases(section) if c.get("correct") is not True]


def _max_err(report):
    """The largest finite ``max_rel_err`` over every value check of every rank, or None."""
    errs = [c.get("max_rel_err") for r in (report or {}).values() if isinstance(r, dict)
            for s in VALUE_SECTIONS for c in _value_cases(r.get(s))]
    errs = [e for e in errs if isinstance(e, (int, float)) and math.isfinite(e)]
    return max(errs) if errs else None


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


NO_EFFECT = ("the wrong adapter changed nothing (max_rel_err 0 in every check): its bug never ran, "
             "so this says nothing about the unittest; fix the control")


def eval_stub_report(report, meta, rep, graph, stub_ratio):
    tol = _tol(meta) or 0.0
    nb = max(1, len(meta.get("context_buckets") or []))
    worst, worst_case = 0.0, None
    for rk, r in sorted((report or {}).items()):
        if not isinstance(r, dict):
            rep.err(f"{rk}: no correctness report")
            continue
        need = {"eager": nb, "random": nb, "sequence": 2, "graph_replay": 1 if graph else 0}
        for sec, n in need.items():
            vc = _value_cases(r.get(sec))
            if len(vc) < n:
                rep.err(f"{rk}: {sec} has {len(vc)} value cases, need >= {n}")
            for c in vc:
                if c.get("correct") is not True:
                    rep.err(f"{rk}: stub fails {sec} case {c.get('case')!r} ({c.get('note') or c.get('max_rel_err')})")
                e = c.get("max_rel_err")
                if isinstance(e, (int, float)) and math.isfinite(e) and e > worst:
                    worst, worst_case = e, f"{rk} {sec} {c.get('case')}" + (f": {c['note']}" if c.get("note") else "")
        if r.get("independence") != "ok":
            rep.err(f"{rk}: independence {r.get('independence')!r}")
        if r.get("native_refs"):
            rep.err(f"{rk}: native ref mismatch {r['native_refs']}")
    rep.info["stub_max_rel_err"] = worst
    rep.info["stub_worst_case"] = worst_case
    if tol and worst > stub_ratio * tol:
        rep.err(f"stub (== native) max_rel_err {worst:.3g} > {stub_ratio} * tol ({worst_case}): the checks are "
                "noisier than tol allows")


def eval_noise(noise, meta, rep, noise_ratio):
    tol = _tol(meta) or 0.0
    rep.info["baseline_noise"] = noise
    e = (noise or {}).get("max_rel_err")
    if not isinstance(e, (int, float)) or not math.isfinite(e):
        rep.err(f"BASELINE_NOISE not finite: {noise}")
    elif tol and e > noise_ratio * tol:
        rep.err(f"native run-to-run noise {e:.3g} > {noise_ratio} * tol={tol}")
    blind = (noise or {}).get("blind_draws")
    if blind:
        rep.warn(f"uninformative draws kept after every redraw (router-blind or indexer top-k boundary tie; "
                 f"see draw_screen): {blind}")
    check_draw_screen(noise, meta, rep)


DRAW_SCREEN_KEYS = ("random", "replay", "screened")


def check_draw_screen(noise, meta, rep):
    """The native oracle's redraw decisions (``mp_harness.draw_screen``: router near ties, indexer top-k boundary
    ties) are a function of the inputs: this run's must equal the ones the freeze recorded with its baseline noise
    (``meta.numerics.baseline_noise.draw_screen``, written by the smoke step). A difference means a screen verdict
    depended on the run (e.g. scores that are not bitwise reproducible), so the oracle's draws are not fixed by
    the task. Nothing recorded (an older freeze, a hand-run unittest): no comparison, only the info."""
    got = (noise or {}).get("draw_screen")
    want = (((meta or {}).get("numerics") or {}).get("baseline_noise") or {}).get("draw_screen")
    if got is not None:
        rep.info["draw_screen"] = got
        tied = sorted(k for k, v in (got.get("screened") or {}).items() if "indexer_topk_tie" in v)
        if tied:
            print(f"[verify_freeze] draws redrawn for an indexer top-k boundary tie: {tied}", flush=True)
    if want is None or got is None:
        return
    diff = {k: {"freeze": want.get(k) or {}, "now": got.get(k) or {}} for k in DRAW_SCREEN_KEYS
            if (want.get(k) or {}) != (got.get(k) or {})}
    if diff:
        rep.err("native draw screen differs from the one recorded at freeze (meta.numerics.baseline_noise."
                f"draw_screen): the redraw decisions are not a function of the inputs: {json.dumps(diff)[:1500]}")
    else:
        rep.info["draw_screen_matches_freeze"] = True


def eval_timing(per_case, receipt, meta, rep):
    tp = int(meta.get("tp", 1))
    sigs = [c["sig"] for c in per_case]
    for w in meta.get("widths") or []:
        for b in meta.get("context_buckets") or []:
            if not any(re.search(rf"(^|_)w{int(w)}(_|$)", s) and re.search(rf"ctx{int(b)}(\D|$)", s) for s in sigs):
                rep.err(f"no timing case for width {w} x context {b} (sigs {sigs})")
    lo, hi = SPEEDUP_BAND
    for c in per_case:
        sp = c.get("speedup")
        if not isinstance(sp, (int, float)) or not lo <= sp <= hi:
            if c.get("timing_status") == "contended":
                # S1: the same failure, its own category: the pairs show interference (mp_harness.pair_contended /
                # STUB_SPREAD_MAX), so this says nothing about the stub being slower; rerun on a quieter box.
                rep.err(f"timing contended: {c['sig']}: stub speedup {sp} outside [{lo}, {hi}] with interference "
                        f"(pair ratios {c.get('pair_ratios')}, contended pairs {c.get('contended_pairs')}, clean "
                        f"{c.get('clean')}/{c.get('reps')}, host load {c.get('host_load')})")
                rep.info["timing_contended"] = True
            else:
                rep.err(f"timing {c['sig']}: stub speedup {sp} outside [{lo}, {hi}]")
        for leg, ms in (c.get("rank_ms") or {}).items():
            if not ms or len(ms) != tp or any(m is None for m in ms):
                rep.err(f"timing {c['sig']}: {leg} rank_ms {ms} is not populated for {tp} ranks")
    for sig, r in (receipt or {}).items():
        for leg in ("baseline", "current"):
            if (r.get(leg) or {}).get("primed") is not True:
                rep.err(f"timing {sig}: {leg} leg not primed")
        if r.get("cache_mode") != "read-evict":
            rep.err(f"timing {sig}: cache_mode {r.get('cache_mode')!r} != read-evict")
    rep.info["timing"] = [{k: c.get(k) for k in ("sig", "baseline_ms", "optimized_ms", "speedup", "reps", "clean",
                                                 "timing_status", "pair_ratios", "contended_pairs", "ratio_spread",
                                                 "backoff_s", "host_load", "rank_ms") if k in c}
                          for c in per_case]


def eval_control(name, ok, incomplete, report, tp, graph):
    """(verdict_ok, summary) for one control's merged ``correct`` leg."""
    must_pass, sections, which = CONTROLS[name.partition("@")[0]]  # skip_kv_write@<cache>: skip_kv_write's rule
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


# ---------------------------------------------------------------------------
# run: control adapters
# ---------------------------------------------------------------------------

# vLLM internals the generated negative controls read (CONTROL_TEMPLATE / _KV_CACHES_MULTI) (format: framework_reads.py; resolved in the installed vLLM by tests/test_vllm_reads.py).
VLLM_READS = {
    "vllm.forward_context": ["get_forward_context", "is_forward_context_available", "ForwardContext.attn_metadata",
                             "ForwardContext.no_compile_layers"],
}
CONTROL_TEMPLATE = '''"""verify_freeze negative control {name!r} around {orig}."""
import importlib.util as _ilu
import os as _os

_spec = _ilu.spec_from_file_location("_mk_verify_orig", {orig!r})
_orig = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_orig)
_Impl = getattr(_orig, {attr!r})
CONTROL, TOL, DECODER = {name!r}, {tol!r}, {decoder!r}
_state = {{}}


def _map(out, f):
    import torch
    if torch.is_tensor(out):
        return f(out) if out.is_floating_point() else out
    if isinstance(out, (list, tuple)):
        return type(out)(_map(o, f) for o in out)
    if isinstance(out, dict):
        return {{k: _map(v, f) for k, v in out.items()}}
    return out


def _capturing():
    import torch
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _kv_slots(layer):
    import torch
    from vllm.forward_context import get_forward_context
    lc = _ilu.spec_from_file_location("_mk_verify_lc", {layer_capture!r})
    m = _ilu.module_from_spec(lc)
    lc.loader.exec_module(m)
    if hasattr(m, "find_kv_cache"):
        name, _, attn = m.find_kv_cache(layer)
    else:  # a task pinned before the registry lookup
        _, attn = m.find_attention(layer)
        name = getattr(attn, "layer_name", None)
    if attn is None:
        raise RuntimeError("skip_kv_write: layer has no KV-cache attention")
    kvc = attn.kv_cache[0] if isinstance(attn.kv_cache, (list, tuple)) else attn.kv_cache
    am = get_forward_context().attn_metadata
    if isinstance(am, (list, tuple)):
        am = am[0]
    if isinstance(am, dict):
        am = am[name]
    slots = am.slot_mapping
    bd, bs = m._block_dim(kvc), m._block_size(kvc, attn)
    blocks = torch.unique(slots[slots >= 0].to(torch.long) // bs)
    if blocks.numel() and int(blocks.max()) >= kvc.shape[bd]:
        # An out-of-range index_select aborts the process from the device; say why instead.
        raise RuntimeError(f"skip_kv_write: block {{int(blocks.max())}} out of range for kv_cache "
                           f"{{tuple(kvc.shape)}} (block dim {{bd}}, block size {{bs}})")
    return kvc, bd, blocks


def _shape_key(args, kwargs):
    import torch
    return tuple(tuple(t.shape) for t in list(args) + list(kwargs.values()) if torch.is_tensor(t))


def _perturb(layer, run, key):
    if CONTROL == "skip_kv_write" and not _capturing():
        kvc, bd, blocks = _kv_slots(layer)
        saved = kvc.index_select(bd, blocks).clone()
        out = run()
        kvc.index_copy_(bd, blocks, saved)
        return out
    out = run()
    if CONTROL == "within_tol":
        f = lambda t: t * (1.0 + TOL / 10.0)
        if DECODER and isinstance(out, (list, tuple)) and len(out) >= 1:
            # decoder_residual: the metric judges the branch on its own size but the residual on the
            # small increment this layer adds to the stream, so a uniform (1 + tol/10) on the whole
            # output exceeds the residual's increment bound (its acceptance is capped at ~1 ulp). Probe
            # the stated tol on the branch only; the residual stays within its floor.
            return type(out)([_map(out[0], f)] + list(out[1:]))
        return _map(out, f)
    if CONTROL == "scale_out":
        return _map(out, lambda t: t * (1.0 + 4.0 * TOL))
    if CONTROL == "rank_skew":
        last = str(int(_os.environ.get("WORLD_SIZE", "1")) - 1)
        return _map(out, lambda t: t * (1.0 + 4.0 * TOL)) if _os.environ.get("RANK") == last else out
    if CONTROL == "stale_output":
        if key not in _state and not _capturing():
            _state[key] = _map(out, lambda t: t.detach().clone())
        return _map(_state.get(key, out), lambda t: t.clone())
    return out


class {attr}(_Impl):
    def forward(self, *args, **kwargs):
        return _perturb(self, lambda: super({attr}, self).forward(*args, **kwargs),
                        _shape_key(args, kwargs))
'''


# The same controls around an SGLang decoder layer: its forward(positions, hidden_states, forward_batch)
# returns this rank's FFN partial as an ``OwedOutput`` (or a tensor) and leaves the residual in
# ``forward_batch.residual_stream``; the output perturbations act on both, the KV-write skip restores this
# layer's K / V rows at ``out_cache_loc`` from SGLang's token pool.
CONTROL_TEMPLATE_SGLANG = '''"""verify_freeze negative control {name!r} around {orig} (SGLang layer)."""
import importlib.util as _ilu
import os as _os

_spec = _ilu.spec_from_file_location("_mk_verify_orig", {orig!r})
_orig = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_orig)
_Impl = getattr(_orig, {attr!r})
CONTROL, TOL, DECODER = {name!r}, {tol!r}, {decoder!r}
_state = {{}}


def _capturing():
    import torch
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _fb(args, kwargs):
    return args[2] if len(args) > 2 else kwargs.get("forward_batch")


def _main(out):
    """The hidden output of a layer that returns (hidden, top-k) (an SGLang DSA layer), else the output itself."""
    if isinstance(out, tuple) and len(out) == 2 and not isinstance(out[0], tuple) and (
            getattr(out[0], "contribution", None) is not None or out[1] is None or not out[1].is_floating_point()):
        return out[0], out[1:]
    return out, None


def _get_out(out, fb):
    """(branch, residual) tensors of the layer's output state."""
    out, _ = _main(out)
    c = getattr(out, "contribution", None)
    branch = c.value if c is not None else out
    st = getattr(fb, "residual_stream", None)
    return branch, (st.residual if st is not None else None)


def _set_out(out, fb, branch, residual):
    out, rest = _main(out)
    c = getattr(out, "contribution", None)
    if c is not None:
        c.value = branch
    else:
        out = branch
    st = getattr(fb, "residual_stream", None)
    if st is not None and residual is not None:
        st.residual = residual
    return out if rest is None else (out,) + rest


def _kv_rows(layer, fb):
    import torch
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    attn = next((m for _, m in layer.named_modules() if hasattr(m, "tp_k_head_num") and hasattr(m, "layer_id")), None)
    if attn is None:
        raise RuntimeError("skip_kv_write: layer has no KV-cache attention")
    pool = get_token_to_kv_pool()
    lid = int(attn.layer_id)
    loc = fb.out_cache_loc.to(torch.int64)
    mapping = getattr(pool, "layers_mapping", None) or {{}}
    if lid in mapping and mapping[lid][1]:
        loc = pool.full_to_swa_index_mapping[loc].to(torch.int64)
    # bytes: index_copy_ / index_select have no fp8 kernels
    return pool.get_key_buffer(lid).view(torch.uint8), pool.get_value_buffer(lid).view(torch.uint8), loc


def _shape_key(args, kwargs):
    import torch
    return tuple(tuple(t.shape) for t in list(args) + list(kwargs.values()) if torch.is_tensor(t))


def _perturb(layer, run, key, fb):
    if CONTROL == "skip_kv_write" and not _capturing():
        k, v, loc = _kv_rows(layer, fb)
        saved = (k.index_select(0, loc).clone(), v.index_select(0, loc).clone())
        out = run()
        k.index_copy_(0, loc, saved[0])
        v.index_copy_(0, loc, saved[1])
        return out
    out = run()
    branch, residual = _get_out(out, fb)
    if CONTROL == "within_tol":
        # decoder_residual judges the residual on its small increment: probe the stated tol on the branch only
        f = 1.0 + TOL / 10.0
        return _set_out(out, fb, branch * f, residual if DECODER or residual is None else residual * f)
    if CONTROL == "scale_out" or (CONTROL == "rank_skew"
                                  and _os.environ.get("RANK") == str(int(_os.environ.get("WORLD_SIZE", "1")) - 1)):
        f = 1.0 + 4.0 * TOL
        return _set_out(out, fb, branch * f, residual * f if residual is not None else None)
    if CONTROL == "stale_output":
        if key not in _state and not _capturing():
            _state[key] = (branch.detach().clone(), residual.detach().clone() if residual is not None else None)
        b, r = _state.get(key, (branch, residual))
        return _set_out(out, fb, b.clone(), r.clone() if r is not None else None)
    return out


class {attr}(_Impl):
    def forward(self, *args, **kwargs):
        return _perturb(self, lambda: super({attr}, self).forward(*args, **kwargs),
                        _shape_key(args, kwargs), _fb(args, kwargs))
'''


# A layer with several KV caches: skip_kv_write undoes EVERY cache's write (each bound cache of the
# layer snapshotted whole before the call, restored after: format- and layout-agnostic; compact replay
# caches are small); ``skip_kv_write@<registry name>`` only that cache's.
_KV_SLOTS_SINGLE = CONTROL_TEMPLATE[CONTROL_TEMPLATE.index("def _kv_slots(layer):"):
                                    CONTROL_TEMPLATE.index("def _shape_key(args, kwargs):")]
_KV_CACHES_MULTI = '''def _kv_caches(layer):
    import torch
    from vllm.forward_context import get_forward_context
    lc = _ilu.spec_from_file_location("_mk_verify_lc", {layer_capture!r})
    m = _ilu.module_from_spec(lc)
    lc.loader.exec_module(m)
    reg = getattr(get_forward_context(), "no_compile_layers", None)
    out = []
    for name, _, mod in m.kv_cache_layers(layer, reg):
        kvc = mod.kv_cache[0] if isinstance(mod.kv_cache, (list, tuple)) else mod.kv_cache
        if torch.is_tensor(kvc) and kvc.numel():
            out.append((name, kvc))
    only = CONTROL.partition("@")[2]
    if only:
        sel = [x for x in out if x[0] == only]
        if not sel:
            raise RuntimeError(f"{{CONTROL}}: the layer has no KV cache {{only!r}} (it has {{[x[0] for x in out]}})")
        out = sel
    if not out:
        raise RuntimeError("skip_kv_write: layer has no KV cache")
    return out


def _has_metadata():
    # A call without attention metadata (the worker's profile run, before any cache is bound) writes no KV.
    from vllm.forward_context import get_forward_context, is_forward_context_available
    return is_forward_context_available() and get_forward_context().attn_metadata is not None


'''
_SKIP_SINGLE = '''    if CONTROL == "skip_kv_write" and not _capturing():
        kvc, bd, blocks = _kv_slots(layer)
        saved = kvc.index_select(bd, blocks).clone()
        out = run()
        kvc.index_copy_(bd, blocks, saved)
        return out
'''
_SKIP_MULTI = '''    if CONTROL.partition("@")[0] == "skip_kv_write" and not _capturing() and _has_metadata():
        saved = [(t, t.clone()) for _, t in _kv_caches(layer)]
        out = run()
        for t, s in saved:
            t.copy_(s)
        return out
'''
assert _SKIP_SINGLE in CONTROL_TEMPLATE
CONTROL_TEMPLATE_MULTI = CONTROL_TEMPLATE.replace(_KV_SLOTS_SINGLE, _KV_CACHES_MULTI).replace(_SKIP_SINGLE, _SKIP_MULTI)

# meta.compare form ``carried``: within_tol scales only the outputs judged on their own size (``own``). The
# increment outputs are judged on what the layer adds to a stream, so (1 + tol/10) on a whole stream exceeds
# their bound, as decoder_residual's residual; they stay as computed (``OWN`` lists the scaled outputs).
_WITHIN_DECODER = "CONTROL, TOL, DECODER = {name!r}, {tol!r}, {decoder!r}\n"
_WITHIN_OWN = "CONTROL, TOL, DECODER, OWN = {name!r}, {tol!r}, {decoder!r}, {own!r}\n"
_SCALE_DECODER = "            return type(out)([_map(out[0], f)] + list(out[1:]))\n"
_SCALE_OWN = ("            return type(out)([_map(o, f) if i in OWN else o for i, o in enumerate(out)]) if OWN is not None \\\n"
              "                else type(out)([_map(out[0], f)] + list(out[1:]))\n")


def _own_variant(tpl):
    assert _WITHIN_DECODER in tpl and _SCALE_DECODER in tpl
    return tpl.replace(_WITHIN_DECODER, _WITHIN_OWN).replace(_SCALE_DECODER, _SCALE_OWN)


def own_outputs(meta):
    """The ``own``-rule output indices of meta.compare form ``carried`` (None for any other form)."""
    cmp = (meta or {}).get("compare") or {}
    if cmp.get("form") != "carried":
        return None
    return [k for k, o in enumerate(cmp.get("outputs") or []) if o.get("rule") != "increment"]


def render_control(name, orig_file, impl_attr, tol, layer_capture_path, decoder=False, multi_cache=False, own=None,
                   framework="vllm"):
    """The control adapter's source. ``multi_cache`` (the layer has several KV caches, or a per-cache
    control ``skip_kv_write@<name>``): the skip_kv_write variant that restores whole caches. ``own`` (form
    ``carried``: ``own_outputs``): within_tol scales only those outputs. ``framework`` sglang: the SGLang
    layer template (one K / V token pool, form decoder_residual; no multi-cache or ``own`` variant)."""
    if _frameworks().get(framework).name == "sglang":
        if multi_cache or "@" in name or own is not None:
            raise ValueError(f"control {name!r}: the SGLang control template has no multi-cache / carried variant")
        src = CONTROL_TEMPLATE_SGLANG.format(name=name, orig=orig_file, attr=impl_attr, tol=float(tol),
                                             layer_capture=layer_capture_path, decoder=bool(decoder))
        compile(src, f"<control {name}>", "exec")
        return src
    tpl = CONTROL_TEMPLATE_MULTI if (multi_cache or "@" in name) else CONTROL_TEMPLATE
    if own is not None:
        tpl = _own_variant(tpl)
    src = tpl.format(name=name, orig=orig_file, attr=impl_attr, tol=float(tol),
                     layer_capture=layer_capture_path, decoder=bool(decoder or own is not None),
                     own=None if own is None else [int(k) for k in own])
    compile(src, f"<control {name}>", "exec")
    return src


def multi_cache_task(task):
    """True when the task's layer is replayed per KV cache: its facts/kv.json records several caches, or one
    cache module registered by its prefix (``registered_by_prefix``; cases_vllm.per_cache_mode)."""
    kvf = os.path.join(task, "facts", "kv.json")
    if os.path.isfile(kvf):
        try:
            with open(kvf) as fh:
                kv = json.load(fh)
            live = [c for c in kv.get("caches") or [] if c.get("status") != "no_cache"]
            return bool(kv.get("multi_cache")) or len(live) > 1 or any(c.get("registered_by_prefix") for c in live)
        except (OSError, ValueError):
            pass
    return False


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
                                os.path.join(task, "layer_capture.py"),
                                decoder=(meta.get("compare") or {}).get("form") == "decoder_residual",
                                multi_cache=name.partition("@")[0] == "skip_kv_write" and multi_cache_task(task),
                                own=own_outputs(meta), framework=_frameworks().name_of(meta)))
    return rebind_overlay(task, meta, name, impl)


TASK_CONTROLS_DIR = "controls"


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


def rebind_overlay(task, meta, name, impl):
    import subprocess
    b = meta.get("candidate_bind") or {}
    if not os.path.isfile(impl):
        raise RuntimeError(f"control {name}: {impl} missing (the file must be named after impl_module)")
    overlay = os.path.join(task, f"_verify_overlay_{name}")
    shutil.rmtree(overlay, ignore_errors=True)
    r = subprocess.run([sys.executable, os.path.join(task, "overlay_setup.py"), "add-rebind",
                        "--target", b["target"], "--impl-module", b["impl_module"],
                        "--impl-attr", b["impl_attr"], "--impl-file", impl,
                        "--overlay", overlay, "--from", os.path.join(task, "baseline_overlay")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"control overlay {name}: {r.stderr[-800:]}")
    return overlay


def eval_task_control(name, spec, ok, incomplete, report, any_check=False):
    """(verdict_ok, summary) for one of the extractor's controls: it must FAIL, in every check
    ``spec.checks`` names (default, or ``any_check``: in any check), and its smallest failing error
    is recorded. ``any_check`` is Contract's rule at a calibrated tol, where an attention-branch bug
    may be left to the sequence check alone. A ``below_tol`` control documents a bug the unittest
    cannot see at this tol: it only has to change the output, which proves the bug ran."""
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
    if "below_tol" in spec:
        summary["below_tol"] = spec["below_tol"]
    if incomplete:
        return False, dict(summary, why=f"leg incomplete: {incomplete}")
    if not worst:
        return False, dict(summary, why=NO_EFFECT)
    if "below_tol" in spec:
        return True, dict(summary, why=f"(below_tol, largest error {worst:.3g})")
    if ok:
        return False, dict(summary, why=f"a wrong candidate PASSED (largest error {worst:.3g}): "
                                        "the unittest cannot see this bug")
    missing = [] if any_check else [s for s in spec.get("checks") or () if s not in seen]
    if missing:
        return False, dict(summary, why=f"failure not seen by {missing} (the checks controls.json names)")
    return True, dict(summary, why="")


def _chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)] if xs else []


def run_gpu(task, meta, rep, *, graph, controls, timing, stub_ratio, noise_ratio, use_task_controls=True,
            any_check=False, need_kv=True, lite_repro=True):
    """Every correctness and control pool sets up at once; the stub correctness runs first and
    fails fast; the controls then run their ``correct`` leg concurrently; timing runs last, with
    only the native and candidate pools alive."""
    sys.path.insert(0, task)
    try:
        import tp_group_lock
    finally:
        sys.path.pop(0)
    mp = _load("mp_harness", os.path.join(task, "mp_harness.py"))
    tp, tol = int(meta.get("tp", 1)), _tol(meta)
    leg_timeout = int(meta.get("leg_timeout_s", 1800))
    lease, group = tp_group_lock.widen(task, tp)
    if group:
        os.environ["HIP_VISIBLE_DEVICES"] = ",".join(str(g) for g in group)
    try:
        ok = check_lite_gpu(task, meta, rep, need_kv=need_kv, repro=lite_repro)
    except Exception:
        if lease is not None:
            lease.release()
        raise
    if not ok:
        if lease is not None:
            lease.release()
        return
    t0 = time.time()
    pools, first, profiles, results, task_results = {}, {}, [], {}, {}
    blob = mp.blob_prefix(task)

    def record(table, name, good, summary):
        table[name] = dict(summary, verdict="ok" if good else "FAIL")
        what = f"{'task control' if table is task_results else 'control'} {name}"
        if not good:
            rep.err(f"{what}: {summary['why']}")
        print(f"[verify_freeze] {what}: {'ok' if good else 'FAIL'} {summary.get('why', '')}", flush=True)

    try:
        h, base, cand, differ = mp.start_legs(task, meta)

        def build(item):
            kind, name, spec, impl = item
            return (build_control_overlay(task, meta, name, tol) if kind == "generic"
                    else rebind_overlay(task, meta, f"task_{name}", impl))

        items = [("generic", n, None, None) for n in controls]
        items += [("task", n, spec, impl) for n, impl, spec in (task_controls(task, meta) if use_task_controls else [])]
        ctl = []  # (label, kind, name, spec, overlay)
        checks = {}  # label -> Future of assert_legs_differ, awaited before the pool runs
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, len(items))) as ex:
            futs = [ex.submit(build, it) for it in items]
            for (kind, name, spec, _), fut in zip(items, futs):
                label = f"{'ctl' if kind == 'generic' else 'task'}_{name}"
                try:
                    ctl.append((label, kind, name, spec, fut.result()))
                except Exception as exc:
                    record(results if kind == "generic" else task_results, name, False,
                           {"why": f"control could not be built: {exc!r}"[:1500]})
                    continue
                # A rebind that fails only logs and leaves the native class: the control would test nothing.
                checks[label] = mp.check_legs_async(h, task, base, ctl[-1][4], meta)
        rep.info["prelude_s"] = round(time.time() - t0, 1)
        per_wave = max(1, mp.pool_parallel(meta, default=8) - len(mp.CORRECTNESS_POOLS))
        waves = _chunks(ctl, per_wave)
        # The first wave of control pools sets up while the correctness pools do.
        for c in (waves[0] if waves else []):
            first[c[0]] = mp.RankPool(task, c[4], label=c[0], timeout=leg_timeout)
        try:
            pools = mp.open_pools(task, mp.correctness_specs(base, cand), timeout=leg_timeout)
        except RuntimeError as exc:
            if not first or not mp.is_oom(exc):
                raise
            rep.warn(f"the correctness pools ran out of GPU memory next to {len(first)} control pools; "
                     "retried alone, controls in smaller waves (set MK_POOL_PARALLEL lower)")
            mp.close_pools(first, kill=True)
            first = {}
            pools = mp.open_pools(task, mp.correctness_specs(base, cand), timeout=leg_timeout)
            waves = [[]] + _chunks(ctl, max(1, per_wave // 2))
        rep.info["setup_s"] = round(time.time() - t0, 1)
        try:
            differ.result()
        except Exception as exc:
            mp.close_pools(first, kill=True)
            rep.err(f"legs: {exc}"[:1500])
            return
        ok, incomplete, report, noise = mp.run_correctness(task, meta, base=base, cand=cand, pools=pools)
        rep.info["correctness_s"] = round(time.time() - t0, 1)
        eval_noise(noise, meta, rep, noise_ratio)
        if incomplete:
            mp.close_pools(first, kill=True)
            rep.err(f"stub correctness incomplete: {str(incomplete[0])[:1500]}")
            return
        eval_stub_report(report, meta, rep, graph, stub_ratio)
        if not ok or rep.errors:
            mp.close_pools(first, kill=True)
            rep.err("stub (== native) does not pass CORRECTNESS: controls and timing not run")
            return
        t1 = time.time()
        # A control pool that runs out of GPU memory during setup is retried alone at the end.
        queue, retry, retried, i = list(waves), [], set(), 0
        while queue:
            wave = queue.pop(0)
            live = first if i == 0 else {c[0]: mp.RankPool(task, c[4], label=c[0], timeout=leg_timeout)
                                         for c in wave}
            i += 1
            started = {}
            for c in wave:
                label, kind, name, spec, _ = c
                try:
                    checks[label].result()
                    live[label].submit("correct", baseline_blob=blob)
                    started[label] = True
                except Exception as exc:
                    if mp.is_oom(exc) and label not in retried:
                        retried.add(label)
                        retry.append(c)
                        continue
                    good, summary = False, {"why": f"control could not run: {exc!r}"[:1500]}
                    record(results if kind == "generic" else task_results, name, good, summary)
            for label, kind, name, spec, _ in wave:
                if label not in started:
                    continue
                try:
                    c_ok, c_inc, c_rep = mp.merge_correct(live[label].collect())
                    good, summary = (eval_control(name, c_ok, c_inc, c_rep, tp, graph) if kind == "generic"
                                     else eval_task_control(name, spec, c_ok, c_inc, c_rep, any_check))
                except Exception as exc:
                    good, summary = False, {"why": f"control could not run: {exc!r}"[:1500]}
                record(results if kind == "generic" else task_results, name, good, summary)
            if not queue and retry:
                rep.warn(f"control pools {[c[0] for c in retry]} ran out of GPU memory; retried one at a time")
                queue, retry = [[c] for c in retry], []
            if not queue and "native_refs" in pools:
                live["native_refs"] = pools.pop("native_refs")
            profiles += [p.profile for p in live.values()]
            mp.close_pools(live)
        if "native_refs" in pools:
            profiles.append(pools["native_refs"].profile)
            pools.pop("native_refs").close()
        rep.info["controls_s"] = round(time.time() - t1, 1)
        rep.info["controls"] = results
        rep.info["task_controls"] = task_results
        if use_task_controls and not task_controls(task, meta):
            rep.warn(f"no task-specific negative controls under {TASK_CONTROLS_DIR}/ (the extractor's own)")
        if timing:
            t1 = time.time()
            # S1: the Freeze stub is timed as a stub (mp_harness.TIMING_MODES) when the task's vendored harness has
            # the mode; an older vendored harness measures as before.
            kw = {"mode": "stub"} if "stub" in getattr(mp, "TIMING_MODES", ()) else {}
            per_case, receipt = mp.measure_legs(task, meta, base=base, cand=cand, pools=pools, **kw)
            rep.info["timing_s"] = round(time.time() - t1, 1)
            eval_timing(per_case, receipt, meta, rep)
    finally:
        profiles += [p.profile for p in pools.values()]
        mp.close_pools(pools)
        mp.close_pools(first, kill=True)
        if lease:
            lease.release()
        for d in os.listdir(task):
            if d.startswith("_verify_overlay_") or d == "_verify_controls":
                shutil.rmtree(os.path.join(task, d), ignore_errors=True)
        rep.info["pools"] = profiles
        rep.info["gpu_s"] = round(time.time() - t0, 1)


def record_task_controls(task, rep):
    """Write the task controls' smallest failing errors to meta.numerics.negative_controls
    (Contract calibrates the tolerance against them), and the below_tol controls' largest error
    to meta.numerics.below_tol_controls. Each record keeps every case's error and the cases that
    failed without one, so Contract can judge a control at another tol without re-running it when
    the error does not depend on the tol (meta.compare). meta.json is not pinned."""
    passed = {n: r for n, r in (rep.info.get("task_controls") or {}).items() if r.get("verdict") == "ok"}
    got = {n: {"min_failing_err": r.get("min_failing_err"), "checks": r.get("checks"), "bug": r.get("bug", ""),
               "case_errors": r.get("case_errors_exact") or {}, "nonfinite_cases": r.get("nonfinite_cases") or {}}
           for n, r in passed.items() if "below_tol" not in r}
    below = {n: {"max_rel_err": r.get("max_rel_err"), "bug": r.get("bug", ""), "why": r["below_tol"]}
             for n, r in passed.items() if "below_tol" in r}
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


def _graph_regime(task, meta):
    try:
        h = _load("_vf_harness_lib", os.path.join(task, "harness_lib.py"))
        return bool(h.deployment_graph_mode(meta.get("regime", {})))
    except Exception:
        reg = meta.get("regime") or {}
        return bool(reg.get("cuda_graph")) and not reg.get("enforce_eager")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--static-only", action="store_true")
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--controls", default=",".join(CONTROLS),
                    help="comma list (default all): " + ",".join(CONTROLS)
                    + "; skip_kv_write@<cache registry name> undoes one KV cache's write")
    ap.add_argument("--no-kv", action="store_true", help="the layer kind has no KV cache")
    ap.add_argument("--stub-ratio", type=float, default=0.1, help="stub max_rel_err must be <= ratio * tol")
    ap.add_argument("--noise-ratio", type=float, default=0.1, help="native noise must be <= ratio * tol")
    ap.add_argument("--framework-src", default="", help="the framework source tree an adapter will patch")
    ap.add_argument("--controls-only", action="store_true",
                    help="stub correctness + every control, no timing (the extractor's own run)")
    ap.add_argument("--record", action="store_true",
                    help="write the task controls' min_failing_err to meta.numerics.negative_controls")
    ap.add_argument("--no-task-controls", action="store_true", help="skip controls/ (the extractor's)")
    ap.add_argument("--any-check", action="store_true",
                    help="a task control passes when any check fails it, not only the checks controls.json "
                         "names (contract_stage calibrate's re-record at the calibrated tol)")
    ap.add_argument("--no-lite-repro", action="store_true",
                    help="UT-lite: skip the second and third generation of the live reference (reproducibility)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task)
    controls = [c for c in a.controls.split(",") if c.strip()]
    unknown = [c for c in controls if c not in CONTROLS and not (c.startswith("skip_kv_write@") and c[14:])]
    if unknown:
        ap.error(f"unknown controls {unknown}")
    if a.no_kv:
        controls = [c for c in controls if c.partition("@")[0] != "skip_kv_write"]
    rep = Report()
    with open(os.path.join(task, "meta.json")) as fh:
        meta = json.load(fh)
    try:
        _frameworks().require_lite_prefix(meta)
    except ValueError as e:
        raise SystemExit(f"verify_freeze {task}: {e}")
    graph = _graph_regime(task, meta)
    rep.info.update(task=task, tol=_tol(meta), graph_regime=graph, mode="static" if a.static_only else "run")
    run_static(task, meta, rep, graph, need_kv=not a.no_kv, framework_src=a.framework_src)
    if not a.static_only:
        if rep.errors:
            rep.err("static checks failed; GPU checks not run")
        else:
            run_gpu(task, meta, rep, graph=graph, controls=controls,
                    timing=not (a.no_timing or a.controls_only), stub_ratio=a.stub_ratio,
                    noise_ratio=a.noise_ratio, use_task_controls=not a.no_task_controls, any_check=a.any_check,
                    need_kv=not a.no_kv, lite_repro=not a.no_lite_repro)
            if a.record:
                rep.info["recorded_negative_controls"] = record_task_controls(task, rep)
    suffix = ".static" if a.static_only else ".controls" if a.controls_only else ""
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(task)), "verify",
                                os.path.basename(task) + suffix + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(rep.as_dict(), fh, indent=1, default=str)
    for e in rep.errors:
        print(f"[verify_freeze] ERROR {e}")
    for w in rep.warnings:
        print(f"[verify_freeze] warn  {w}")
    print(f"FREEZE_VERIFY: {'PASS' if rep.ok else 'FAIL'} ({len(rep.errors)} errors) report={out}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
