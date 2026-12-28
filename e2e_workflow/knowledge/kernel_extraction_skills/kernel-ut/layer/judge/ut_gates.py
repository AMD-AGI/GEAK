#!/usr/bin/env python3
"""The layer UT verdict (judge process only; never vendored into a task).

OLD ``verify_freeze.py`` (044c6464) minus the variant machinery, run on the new task layout (INTERFACE.md section 2):
runtime ``<task>/mk_ut/*``, hook module ``<task>/layer_hooks.py``, case manifest ``<task>/cases.json`` (= OLD
``ut_manifest.json``). Static gates S1 .. P1 (CPU), then -- only when no static error -- the GPU gates R1 .. R21 under
the caller's ``gpu_lock.sh group:<ids>`` lease. ``verify`` returns the verdict body cold_verify writes.

Gate order and rules: judge_specs.md section 8, cold_verify_ut.md section 1.3 step 6 / section 4, DESIGN_DELTAS D-4..D-10.
"""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import sys
import time

JUDGE_DIR = os.path.dirname(os.path.abspath(__file__))
LAYER_DIR = os.path.dirname(JUDGE_DIR)
MANIFEST_PATH = os.path.join(JUDGE_DIR, "manifest.json")
TEMPLATE_UNITTEST = os.path.join(LAYER_DIR, "task_template", "unittest.py")
MT_PATH = os.path.join(JUDGE_DIR, "mt_cases.py")      # the MT case model (OLD scripts/mt_cases.py, moved into judge/)
with open(os.path.join(JUDGE_DIR, "CONSTANTS.json")) as _fh:
    C = json.load(_fh)

# OLD names bound to CONSTANTS.json (never a literal here)
SPEEDUP_BAND = tuple(C["SPEEDUP_BAND"])
SPEED_BAND = SPEEDUP_BAND                       # freeze_layer.SPEED_BAND (the same band)
NOISE_RATIO, STUB_RATIO, SMOKE_NOISE_FRACTION = C["NOISE_RATIO"], C["STUB_RATIO"], C["SMOKE_NOISE_FRACTION"]
MIN_STEPS, EAGER_PER_SIG, SLACK = C["MIN_STEPS"], C["EAGER_PER_SIG"], C["SLACK"]
BUCKET_REL, BUCKET_ABS = C["BUCKET_RULE"]["rel"], C["BUCKET_RULE"]["abs"]
TIE_DRAWS, UNIT = C["TIE_DRAWS"], C["UNIT"]
CROSS_RANK_WARN, TOL_WARN, MIN_CONTROLS_WARN = C["CROSS_RANK_WARN"], C["TOL_WARN"], C["MIN_CONTROLS_WARN"]
PREFLIGHT_NOISE_FRACTION, PREFLIGHT_INPUT_MAX_BAR, PREFLIGHT_AMPLIFY = (
    C["PREFLIGHT_NOISE_FRACTION"], C["PREFLIGHT_INPUT_MAX_BAR"], C["PREFLIGHT_AMPLIFY"])
FREEZE_TOL, RANDOM_DRAWS_LITE = C["FREEZE_TOL"], C["RANDOM_DRAWS_LITE"]
# from: kernel_workflow/layer/scripts/freeze_layer.py:tie_threshold:532 @044c6464 cut: inline literal 0.999 named
TIE_QUANTILE = C["TIE_QUANTILE"]                # the OLD rule's quantile (freeze_layer.py:tie_threshold inline 0.999)

# new: S1 -- the run-time half vendored byte-for-byte into <task>/mk_ut/ (== cold_verify.RUNTIME_FILES)
VENDORED = ("harness_lib.py", "leg_runner.py", "overlay_setup.py", "rank_exec.py", "compare.py", "synth_ref.py",
            "controls_rt.py", "family.py", "integrity.py", "CONSTANTS.json")
# new: S11 -- required meta keys (judge_specs 8.1) and the OLD lite keys (frameworks.require_lite_prefix)
REQUIRED_META = ("schema", "tp", "tp_groups", "widths", "context_buckets", "phases", "candidate_bind",
                 "target_callable", "regime", "framework", "family", "hooks", "judge")
LITE_META = (("ut_mode", "lite"), ("input_source", "prefix"))
REQUIRED_PINS = ("mk_ut", "unittest.py", "layer_hooks.py", "cases.json", "reference_io", "facts")
# new: S11 -- meta.judge_options, closed and stricter-only (judge_specs 8.4): key -> allowed values (bool: a bool)
JUDGE_OPTIONS = {"judge_fix": ("t25b/1",), "hidden_partial": bool, "noise_precheck": bool, "witness": ("required",),
                 "per_output_tol": bool, "gate_consistency": bool, "tv_record": bool, "derived_checked": bool,
                 "optimize_full_gate": bool}
IMAGE_DIGEST_ENV = "IMAGE_DIGEST"
CORR_SETUP_ERR = "correctness pools could not be set up"
POOL_SETUP_ERRORS = (RuntimeError, OSError)
SGL_KV_SHORT_RE = re.compile(r"the KV pool has no \d+ free tokens \(max_total_tokens\)")
SGL_POOL_OOM = ("Not enough memory. Please try to increase --mem-fraction-static",)
KEEP_RANK_LOGS_ENV = "MK_KEEP_RANK_LOGS"
CROSS_RANK_OWED_LEAF = "residual_out (branch is an un-reduced per-rank partial)"
SEQ_LENS_SEMANTICS = {"sglang": "prefix_excl_q", "vllm": "prefix_plus_q"}     # facts.SEQ_LENS_SEMANTICS
PREFIX_PLUS_Q = "prefix_plus_q"
# from: kernel_workflow/layer/scripts/topk_out.py:FORM:55 @044c6464 cut: harness / vendored-file names (method)
TOPK_FORM, TOPK_RULE, TOPK_FACT, TOPK_REQUIRED_CONTROL = ("sequence_positions", "sorted_rows_negative_last",
                                                          "topk_out", "corrupt_topk_out")
TOPK_CONSUMER_ARG = "prev_topk_indices"
ROUTER_TIE_FACT, ROUTER_TIE_SCHEMA = "router_tie", "mk.router_tie/1"     # new: S11t (D-7)
ROUTER_KEYS = ("module", "input_boundary", "topk", "bias", "scoring", "n_group", "topk_group")
UM_SCHEMA = "mk.ut_manifest/1"
MT_CASE_KEYS = ("ctx_list", "num_reqs", "q_per_req")
TOKEN_KINDS, TEXT_ORDERS, PREFIX_WEIGHTS = ("random_ids", "text"), ("cycle", "cycle_shuffle"), ("checkpoint", "seeded")
FACT_FILES = ("capture_summary", "layer", "framework", "kv", "index_sets", "act_stats", "steps", "workload")
FACT_ROLES = ("positions", "ids", "act", "none", "other")
PRUNE_CACHE_ENV, PRUNE_INDEX = "MK_PRUNE_CACHE", "model.safetensors.index.json"
SYNTH_REF_TOKEN = "SYNTH_REF_TIMEOUT:"
# from: kernel_workflow/layer/scripts/freeze_layer.py:LOCK_TIMEOUT_RE:3736 @044c6464 cut: VERDICT_RE + MKUT_JUDGE:
LOCK_TIMEOUT_RE = re.compile(r"ERROR: (Failed to acquire GPU \S+ lock after|no free\+idle GPU in pool"
                             r"|GPU \S+ still shows foreign work after)"
                             r"|GPU_GROUP: FAIL GPU \d+ of TP group .* (still locked after|shows foreign work)")
VERDICT_RE = re.compile(r"^(FREEZE_VERIFY:|CORRECTNESS:|BASELINE_NOISE|SYNTH_REF_BUILD:|FREEZE_GENERATE:|FREEZE_PREFLIGHT:|"
                        r"\[prefix_live\] |\[verify_freeze\] |MKUT_JUDGE:)", re.M)
NCCL_ABORT_RE = re.compile(r"(?:NCCL|RCCL)[^\n]*?(?:heartbeat|watchdog|timeout|timed out|abort)|SIGABRT|"
                           r"\bsignal 6\b|exit -6\b", re.I)
PY_ERROR_RE = re.compile(r"\b([A-Za-z_][\w.]*(?:Error|Exception)): ")
NCCL_PY_ERRORS = ("DistBackendError",)        # the NCCL watchdog's own exception is the abort, not a Python error

# new: GATE_IDS -- error / warning prefix (regex, matched at the start, first hit wins) -> judge_specs gate id.
# problems[].gate is the gate active when the text was added (Report.gate); this map fills texts added outside a gate
# and is the regression map of OLD verify_freeze texts (test_regress_map_covers_old_texts).
GATE_IDS = {
    r"static checks failed": "static",
    r"(vendored |canonical |mk_ut/|judge manifest|unittest\.py is not|meta\.judge\.|facts/checkpoint\.json prune_version)":
        "S1",
    r"(family|run/family\.json|meta\.family)\b": "S1f",
    r"meta\.[a-z_]+ missing$": "S11",
    r"(meta\.freeze_overrides|meta\.doctor_reinit|meta\.deploy_regime|meta\.regime|meta\.native_envs\.speed|"
    r"meta production regime|SPEC_LEGACY_LM_REGIME|REGIME_SOURCES_DISAGREE)": "S11r",
    r"(agent negative control|\d+ task negative controls)": "S11c",
    r"(meta\.compare\.router\.tie_rel|facts/router_tie\.json)": "S11t",
    r"(meta\.|tol=|integrity: )": "S11",
    r"(framework|task frozen (on|in)|installed |the image digest)": "S12",
    r"(hooks: |state guard: |cases\.py )": "S13h",
    r"(MT: |MT manifest: )": "S14m",
    r"UT-lite: the live reference could not": "R1",
    r"UT-lite(: the reproducibility| prefix: two generations|: two generations)": "R3",
    r"(UT-lite|pruned checkpoint|weights_source|need_kv False|--no-kv on a layer whose facts|returned top-k: |"
    r"top-k harness|cases\.json)": "S14",
    r"task control \S+: (listed in|not listed in|below_tol must|a below_tol control names|checks must be|"
    r"unknown checks|\S+ missing \(the file)": "S15",
    r"(controls/controls\.json|meta\.controls_not_generated)": "S15",
    r".*\b(J-F\d+[a-z]?)\b": "J-F",
    r"(facts/capture_summary\.json: |preflight)": "P1",
    r"SYNTH_REF_TIMEOUT": "R1",
    r"live reference rank \d+: returned top-k": "R5",
    r"\S+: (stub fails|\w+ has \d+ value cases, need|independence |native ref mismatch|no correctness report)":
        "R10/R11",
    r"(stub \(== native\)|stub correctness incomplete)": "R10/R11",
    r"(rank\d+|live reference|layer output differs across ranks|index sets: |layer_weights/ absent|no-KV layer|"
    r"torch is needed|hidden_partial|kv_format)": "R4",
    r"legs: ": "R6",
    r"(correctness pools|the correctness pools ran out)": "R7",
    r"(BASELINE_NOISE|native run-to-run noise|uninformative draws)": "R8",
    r"native draw screen": "R9",
    r"(unrun controls|--record)": "R21",
    r"(control |task control |control pools |no task-specific negative controls|verify caught set)": "R12",
    r"(timing |no timing case)": "R16-R19",
}
_GATE_RES = [(re.compile(k), v) for k, v in GATE_IDS.items()]


# new: GATE_IDS lookup
def gate_of(text):
    """The judge_specs gate id of an error / warning text (GATE_IDS), None when no prefix matches."""
    for rx, gate in _GATE_RES:
        m = rx.match(str(text))
        if m:
            return m.group(1) if gate == "J-F" else gate
    return None


# from: kernel_workflow/layer/scripts/verify_freeze.py:Report:923 @044c6464 cut: + the active gate per text
class Report:
    def __init__(self):
        self.errors, self.warnings, self.info = [], [], {}
        self.gate, self.error_gates, self.warning_gates = None, [], []

    def err(self, msg):
        self.errors.append(msg)
        self.error_gates.append(self.gate or gate_of(msg))

    def warn(self, msg):
        self.warnings.append(msg)
        self.warning_gates.append(self.gate or gate_of(msg))

    @property
    def ok(self):
        return not self.errors

    def as_dict(self):
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, **self.info}


# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/verify_freeze.py:_load:897 @044c6464
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# from: kernel_workflow/layer/scripts/verify_freeze.py:_sha:905 @044c6464
def _sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# from: kernel_workflow/layer/scripts/verify_freeze.py:_tol:914 @044c6464
def _tol(meta):
    t = meta.get("tol") or (meta.get("numerics") or {}).get("layer_tol")
    try:
        t = float(t)
    except (TypeError, ValueError):
        return None
    return t if math.isfinite(t) and t > 0 else None


# from: kernel_workflow/layer/scripts/verify_freeze.py:_json_file:3599 @044c6464
def _json_file(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


# from: kernel_workflow/layer/scripts/verify_freeze.py:_flat:2908 @044c6464
def _flat(x):
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from _flat(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _flat(y)
    elif x is not None:
        yield x


# new: judge-dir modules (controls.py, family.py), imported lazily so CPU tests can replace them
def _judge_mod(name):
    path = os.path.join(JUDGE_DIR, f"{name}.py")
    m = sys.modules.get(name)
    if m is None or os.path.abspath(getattr(m, "__file__", "") or "") != path:
        m = _load(name, path)
    return m


# new: judge-dir import (controls.py)
def _controls():
    return _judge_mod("controls")


# new: judge-dir import (family.py)
def _family():
    return _judge_mod("family")


# new: the task's vendored runtime, by file (the task dir is never put on sys.path: unittest.py shadows the stdlib)
def _runtime(task, name):
    path = os.path.join(task, "mk_ut", f"{name}.py")
    m = sys.modules.get(f"mk_ut_{name}")
    if m is not None and os.path.abspath(getattr(m, "__file__", "") or "") == os.path.abspath(path):
        return m
    return _load(f"mk_ut_{name}", path)


# new: the MT case model (OLD scripts/mt_cases.py, loaded by path under one name); None when the judge lacks it
def _mt():
    m = sys.modules.get("_mk_mt_cases")
    if m is not None and os.path.abspath(getattr(m, "__file__", "") or "") == os.path.abspath(MT_PATH):
        return m
    if not os.path.isfile(MT_PATH):
        return None
    try:
        return _load("_mk_mt_cases", MT_PATH)
    except BaseException:
        sys.modules.pop("_mk_mt_cases", None)
        raise


MT_MISSING = "MT: this judge has no mt_cases.py (the MT case model is not ported to judge/: OPEN); an MT task cannot be judged"


# new: family field lookup
def _fam_get(fam, *keys):
    d = fam if isinstance(fam, dict) else {}
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


# from: kernel_workflow/layer/scripts/facts.py:_fw_name:863 @044c6464
def _fw_name(meta):
    m = meta or {}
    return ((m.get("framework") or {}).get("name")) or ((m.get("regime") or {}).get("framework")) or "vllm"


# new: need_kv from facts (replaces --no-kv)
def _need_kv(task):
    """new: the layer has a KV cache when facts/kv.json records a live one (replaces OLD --no-kv); no facts: True."""
    kv = _json_file(os.path.join(task, "facts", "kv.json"))
    if not isinstance(kv, dict):
        return True
    return any(isinstance(c, dict) and c.get("status") != "no_cache" for c in kv.get("caches") or [])


# from: kernel_workflow/layer/scripts/verify_freeze.py:_graph_regime:5334 @044c6464 cut: harness_lib from mk_ut/
def graph_regime(task, meta):
    try:
        h = _runtime(task, "harness_lib")
        return bool(h.deployment_graph_mode(meta.get("regime", {})))
    except Exception:
        reg = meta.get("regime") or {}
        return bool(reg.get("cuda_graph")) and not reg.get("enforce_eager")


# ---------------------------------------------------------------------------------------------------------------
# S1 vendored judge, S1f family pin
# ---------------------------------------------------------------------------------------------------------------

# new: MKMTP M1-4 (INCIDENT-2: a task vendored under an older judge was refused with no command; scaffold.py refuses an
# existing task and `run` never re-copies mk_ut/, so the only supported fix is layer/tools/revendor.py)
def revendor_hint(task):
    """The exact commands that bring an UNLOCKED task frozen under another judge to this judge's bytes; a locked task
    first needs the deliberate re-freeze of layer-ut.md section 11 (never a re-judge of an unchanged FAILED task)."""
    t = os.path.abspath(task)
    cmd = (f"python3 -B {os.path.join(LAYER_DIR, 'tools', 'revendor.py')} --task {t} --apply, then "
           f"python3 -B {os.path.join(LAYER_DIR, 'mkut.py')} run --task {t} --gpu-ids <its TP group> --from generate")
    if os.path.isdir(os.path.join(t, "verdict")):
        return (f" [frozen under another judge; the task is locked (verdict/): a re-judge under this judge needs the "
                f"deliberate re-freeze of layer-ut.md section 11 first, then: {cmd}]")
    return f" [frozen under another judge; run: {cmd}]"


# new: MKDRAFT5-4 (MKDRAFT4-3: static said "revendor --apply" while revendor.py had nothing to do -- a loop)
def revendor_needed(task, meta, manifest_path=None):
    """True when revendor.py would copy something: a VENDORED mk_ut/ file whose sha != the manifest's (or missing),
    or run/family.json != the manifest's families[meta.family.id]. False = mk_ut/ and the family instance already
    hold this judge's bytes."""
    man = _json_file(manifest_path or MANIFEST_PATH)
    files = man.get("files") if isinstance(man, dict) else None
    if not isinstance(files, dict):
        return True
    d = os.path.join(task, "mk_ut")
    for f in VENDORED:
        p = os.path.join(d, f)
        if files.get(f"judge/{f}") is None or not os.path.isfile(p) or _sha(p) != files.get(f"judge/{f}"):
            return True
    fid = ((meta or {}).get("family") or {}).get("id") if isinstance((meta or {}).get("family"), dict) else None
    fp = os.path.join(task, "run", "family.json")
    want = (man.get("families") or {}).get(fid) if isinstance(fid, str) and fid else None   # review MINOR-3
    return not (want and os.path.isfile(fp) and _sha(fp) == want)


# new: MKDRAFT5-4
def generate_hint(task):
    """The step that re-pins ``meta.judge`` when nothing is left to re-vendor: ``mkut run --from generate`` (writes
    meta.judge + meta.integrity, then smoke rebuilds the reference, controls re-record, static) -- never a shortcut
    that skips the re-judge (MKREJUDGE3-1). A locked task first needs the deliberate re-freeze."""
    t = os.path.abspath(task)
    cmd = f"python3 -B {os.path.join(LAYER_DIR, 'mkut.py')} run --task {t} --gpu-ids <its TP group> --from generate"
    pre = ("the task is locked (verdict/): a re-judge under this judge needs the deliberate re-freeze of layer-ut.md "
           "section 11 first; then " if os.path.isdir(os.path.join(t, "verdict")) else "")
    return (f" [mk_ut/ and run/family.json already hold this judge's bytes: nothing to re-vendor (revendor.py: "
            f"DRY []); meta.judge is re-pinned by the generate step, which re-runs every step after it; {pre}run: {cmd}]")


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_harness:945 @044c6464 cut: CANONICAL / canonical() variant file sets, mk_overlay host shas, prune_version_problem (prune tool unpinned: J-F9 + the cold lock's checkpoint pin) -> mk_ut/<f> vs judge manifest, extra files refused, launcher bytes
def check_vendored(task, meta, rep, manifest_path=None, template=None):
    manifest_path = manifest_path or MANIFEST_PATH
    man = _json_file(manifest_path)
    files = man.get("files") if isinstance(man, dict) else None
    d = os.path.join(task, "mk_ut")
    if not isinstance(files, dict):
        rep.err(f"judge manifest {manifest_path} unreadable: cannot vouch for mk_ut/")
    else:
        for f in VENDORED:
            want, p = files.get(f"judge/{f}"), os.path.join(d, f)
            if want is None:
                rep.err(f"judge manifest has no judge/{f}: cannot vouch for mk_ut/{f}")
            elif not os.path.isfile(p):
                rep.err(f"vendored mk_ut/{f} missing" + revendor_hint(task))
            elif _sha(p) != want:
                rep.err(f"vendored mk_ut/{f} differs from the judge manifest (edited, or vendored from another "
                        "judge version)" + revendor_hint(task))
        js = ((meta or {}).get("judge") or {}).get("ut_manifest_sha")
        if js is not None and js != _sha(manifest_path):
            rep.err(f"meta.judge.ut_manifest_sha {str(js)[:12]} != this judge manifest's {_sha(manifest_path)[:12]}"
                    + (revendor_hint(task) if revendor_needed(task, meta, manifest_path) else generate_hint(task)))
    init = os.path.join(d, "__init__.py")
    if not os.path.isfile(init) or os.path.getsize(init):
        rep.err("vendored mk_ut/__init__.py missing or not empty")
    extra = sorted(n for n in os.listdir(d) if n not in VENDORED + ("__init__.py", "__pycache__")) \
        if os.path.isdir(d) else []
    if extra:
        rep.err(f"mk_ut/ holds files that are not the judge's run-time half: {extra[:8]}")
    tmpl, shim = template or TEMPLATE_UNITTEST, os.path.join(task, "unittest.py")
    if not os.path.isfile(shim) or not os.path.isfile(tmpl) or open(shim, "rb").read() != open(tmpl, "rb").read():
        rep.err("unittest.py is not the task_template launcher (layer/task_template/unittest.py)")


# new: S1f (S-9)
def check_family_pin(task, meta, rep, manifest_path=None):
    """run/family.json sha == judge manifest families[meta.family.id] == meta.family.sha256; returns the loaded
    family (None when it cannot be trusted or loaded)."""
    fm = (meta or {}).get("family")
    fid = fm.get("id") if isinstance(fm, dict) else None
    p = os.path.join(task, "run", "family.json")
    if not fid:
        rep.err(f"meta.family {fm!r} is not {{id, sha256}}")
        return None
    if not os.path.isfile(p):
        rep.err("run/family.json missing (the family instance the task was frozen against)")
        return None
    got = _sha(p)
    man = _json_file(manifest_path or MANIFEST_PATH)
    want = ((man or {}).get("families") or {}).get(fid) if isinstance(man, dict) else None
    if want is None:
        rep.err(f"family {fid!r} is not in the judge manifest families")
    elif got != want:
        rep.err(f"run/family.json sha256 {got[:12]} != judge manifest families[{fid}] {str(want)[:12]}"
                + (revendor_hint(task) if fm.get("sha256") == got else ""))
    if fm.get("sha256") != got:
        rep.err(f"meta.family.sha256 {str(fm.get('sha256'))[:12]} != run/family.json {got[:12]}")
    try:
        return _family().load_family(p)
    except Exception as exc:  # noqa: BLE001  (family.FamilyError or an unreadable file: fail closed)
        rep.err(f"family: run/family.json does not load: {type(exc).__name__}: {exc}")
        return None


# ---------------------------------------------------------------------------------------------------------------
# S11 meta, S11c recorded control strengths, S11r regime records, S11t tie_rel provenance
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/verify_freeze.py:check_meta:1940 @044c6464 cut: doctor_reinit / HIP preload (-> S11r refuses them), native_envs / freeze_overrides (-> S11r), kv_replay_layout info, sgl_dsv4 undeclared, negative-control strengths (-> S11c); required keys -> REQUIRED_META + lite keys, pins -> REQUIRED_PINS, integrity via mk_ut/integrity.py; + judge_options (8.4), baseline_noise present, D-10
def check_meta(task, meta, rep):
    for k in REQUIRED_META:
        if meta.get(k) in (None, "", []):
            rep.err(f"meta.{k} missing")
    for k, v in LITE_META:
        if meta.get(k) != v:
            rep.err(f"meta.{k} {meta.get(k)!r} != {v!r}: only UT-lite input_source prefix tasks are judged here")
    tol = _tol(meta)
    if tol is None:
        rep.err("meta.tol (or numerics.layer_tol) is not a finite positive number")
    elif tol > TOL_WARN:
        rep.warn(f"tol={tol} is loose for a layer oracle")
    if tol is not None and tol > FREEZE_TOL and not MARGIN_MODE[0]:      # new: D-10 (freeze only; M2-1 margin)
        rep.err(f"meta.tol {tol} above the freeze tol FREEZE_TOL={FREEZE_TOL} (D-10: the OLD freeze default is the "
                "ceiling of an agent-written tol)")
    rd = meta.get("random_draws")                  # new: D-10
    if not isinstance(rd, int) or isinstance(rd, bool) or rd < RANDOM_DRAWS_LITE:
        rep.err(f"meta.random_draws {rd!r} < RANDOM_DRAWS_LITE={RANDOM_DRAWS_LITE} (D-10)")
    integ = meta.get("integrity") or {}
    extra = tuple(d for d in ("layer_weights", "hooks") if os.path.isdir(os.path.join(task, d)))
    for rel in REQUIRED_PINS + extra:
        if rel not in integ:
            rep.err(f"meta.integrity does not pin {rel}")
    try:
        bads = _runtime(task, "integrity").verify_integrity(task, meta, cache=False)
    except Exception as exc:  # noqa: BLE001
        bads = [f"mk_ut/integrity.py could not check meta.integrity: {type(exc).__name__}: {exc}"]
    for bad in bads:
        rep.err(f"integrity: {bad}")
    for k in ("fresh_tol", "layer_tol", "layer_tol_derivation"):     # new: D-10b (Module B's meta_patch only)
        if k in (meta.get("numerics") or {}):
            rep.err(f"meta.numerics.{k} present at freeze: it is Module B's meta_patch (D-10b; an agent-written value "
                    "would set the tol the fresh steps are judged at)")
    if not isinstance((meta.get("numerics") or {}).get("baseline_noise"), dict):
        rep.err("meta.numerics.baseline_noise missing (the smoke's BASELINE_NOISE record R9 compares against)")
    for p in judge_options_problems(meta):
        rep.err(p)


# new: S11 judge_options (judge_specs 8.4, S-7)
def judge_options_problems(meta):
    jo = (meta or {}).get("judge_options")
    if jo is None:
        return []
    if not isinstance(jo, dict):
        return [f"meta.judge_options {jo!r} is not an object"]
    out = []
    for k, v in sorted(jo.items()):
        allowed = JUDGE_OPTIONS.get(k)
        if allowed is None:
            out.append(f"meta.judge_options.{k}: not in the closed set {sorted(JUDGE_OPTIONS)}")
        elif allowed is bool and not isinstance(v, bool):
            out.append(f"meta.judge_options.{k} {v!r} is not a boolean")
        elif allowed is not bool and v not in allowed:
            out.append(f"meta.judge_options.{k} {v!r} not one of {list(allowed)}")
    return out


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_meta:1940 @044c6464 cut: the negative-control strength tail only (S11c); controls via controls.task_controls
def check_control_strengths(task, meta, rep):
    tol = _tol(meta)
    nc = (meta.get("numerics") or {}).get("negative_controls") or {}
    n_ctl = max(len(nc), len(_controls().task_controls(task, meta)))
    if n_ctl < MIN_CONTROLS_WARN:
        rep.warn(f"{n_ctl} task negative controls (controls/ or meta.numerics.negative_controls; role asks for "
                 f"{MIN_CONTROLS_WARN})")
    for name, v in nc.items():
        e = (v or {}).get("min_failing_err") if isinstance(v, dict) else None
        if isinstance(e, (int, float)) and math.isfinite(e):
            if tol and e <= tol:
                rep.err(f"agent negative control {name}: min_failing_err={e} does not clear tol={tol}")
            continue
        nf = (v or {}).get("nonfinite_cases") if isinstance(v, dict) else None
        checks = (v or {}).get("checks") if isinstance(v, dict) else None
        if not (isinstance(nf, dict) and any(nf.get(c) for c in (checks or []))):
            rep.err(f"agent negative control {name}: min_failing_err={e} does not clear tol={tol}")


# from: kernel_workflow/layer/scripts/freeze_regime.py:RegimeError:44 @044c6464
class RegimeError(ValueError):
    pass


OVERRIDE_KEYS = ("env", "drop_env", "drop_flags", "serve_flags")
_NUM = re.compile(r"^-\d")


# from: kernel_workflow/layer/scripts/freeze_regime.py:_name:52 @044c6464
def _name(tok):
    return tok.split("=", 1)[0] if tok.startswith("--") else tok


# from: kernel_workflow/layer/scripts/freeze_regime.py:_takes_value:56 @044c6464 cut: docstring
def _takes_value(flags, i):
    return i + 1 < len(flags) and (not flags[i + 1].startswith("-") or bool(_NUM.match(flags[i + 1])))


# from: kernel_workflow/layer/scripts/freeze_regime.py:_inverse:61 @044c6464
def _inverse(name):
    if not name.startswith("--"):
        return None
    return "--" + name[5:] if name.startswith("--no-") else "--no-" + name[2:]


# from: kernel_workflow/layer/scripts/freeze_regime.py:drop_flag:67 @044c6464 cut: docstring
def drop_flag(flags, flag):
    name, out, i = _name(flag), [], 0
    flags = list(flags)
    while i < len(flags):
        tok = flags[i]
        if _name(tok) == name:
            i += 1 if "=" in tok or not _takes_value(flags, i) else 2
            continue
        out.append(tok)
        i += 1
    return out


# from: kernel_workflow/layer/scripts/freeze_regime.py:set_flag:102 @044c6464 cut: docstring, has_flag inlined
def set_flag(flags, spec):
    if not spec.startswith("-"):
        raise RegimeError(f"serve flag {spec!r} does not start with '-'")
    name, sep, value = spec.partition("=")
    new = [name, value] if sep else [name]
    flags = list(flags)
    inv = _inverse(name)
    if inv:
        flags = drop_flag(flags, inv)
    if not sep:
        return flags if any(_name(t) == name for t in flags) else flags + new
    out, i, done = [], 0, False
    while i < len(flags):
        tok = flags[i]
        if _name(tok) == name:
            if not done:
                out += new
                done = True
            i += 1 if "=" in tok or not _takes_value(flags, i) else 2
            continue
        out.append(tok)
        i += 1
    return out if done else out + new


# from: kernel_workflow/layer/scripts/freeze_regime.py:check_override:134 @044c6464 cut: docstring
def check_override(ov, where):
    if not isinstance(ov, dict):
        raise RegimeError(f"{where}: an override is an object {{env, drop_env, drop_flags, serve_flags}}, got "
                          f"{type(ov).__name__}")
    bad = sorted(set(ov) - set(OVERRIDE_KEYS) - {"source", "key", "verified", "evidence"})
    if bad:
        raise RegimeError(f"{where}: unknown keys {bad} (an override has {list(OVERRIDE_KEYS)})")
    out = {}
    if ov.get("env") is not None:
        if not isinstance(ov["env"], dict):
            raise RegimeError(f"{where}.env is not an object")
        out["env"] = {str(k): str(v) for k, v in ov["env"].items()}
    for k in ("drop_env", "drop_flags", "serve_flags"):
        v = ov.get(k)
        if v is None:
            continue
        if isinstance(v, str):
            v = [v]
        if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
            raise RegimeError(f"{where}.{k} is not a list of strings")
        out[k] = list(v)
    for f in out.get("drop_flags", []) + out.get("serve_flags", []):
        if not f.startswith("-"):
            raise RegimeError(f"{where}: serve flag {f!r} does not start with '-'")
    return out


# from: kernel_workflow/layer/scripts/freeze_regime.py:compose:176 @044c6464 cut: apply_override inlined, applied records not returned
def compose(serve_flags, env, overrides):
    flags, env = list(serve_flags), dict(env)
    for source, ov in overrides:
        norm = check_override(ov, source)
        for k in norm.get("drop_env") or []:
            env.pop(k, None)
        env.update(norm.get("env") or {})
        for f in norm.get("drop_flags") or []:
            flags = drop_flag(flags, f)
        for f in norm.get("serve_flags") or []:
            flags = set_flag(flags, f)
    return flags, env


# from: kernel_workflow/layer/scripts/freeze_regime.py:regime_record:206 @044c6464
def regime_record(serve_flags, env):
    return {"serve_flags": list(serve_flags), "env": {str(k): str(v) for k, v in (env or {}).items()}}


# from: kernel_workflow/layer/scripts/freeze_regime.py:check_regime:210 @044c6464
def check_regime(reg, where):
    if not isinstance(reg, dict) or not isinstance(reg.get("serve_flags"), list) \
            or not isinstance(reg.get("env", {}), dict):
        raise RegimeError(f"{where}: a regime is {{\"serve_flags\": [...], \"env\": {{...}}}}")
    return regime_record([str(x) for x in reg["serve_flags"]], reg.get("env") or {})


# from: kernel_workflow/layer/scripts/freeze_regime.py:production_of_meta:394 @044c6464 cut: production_of inlined
def production_of_meta(meta):
    reg = meta.get("regime") if isinstance(meta.get("regime"), dict) else {}
    ne = meta.get("native_envs") if isinstance(meta.get("native_envs"), dict) else {}
    speed_env, speed_flags = ne.get("speed_baseline"), ne.get("speed_baseline_serve_flags")
    if speed_env is None and speed_flags is None:
        return None
    run_env = {str(k): str(v) for k, v in (reg.get("env") or {}).items()}
    env = dict(run_env) if speed_env is None else (
        {str(k): str(v) for k, v in speed_env.items()} if meta.get("freeze_overrides") else dict(run_env, **speed_env))
    return regime_record(list(speed_flags) if speed_flags is not None else list(reg.get("serve_flags") or []), env)


# from: kernel_workflow/layer/scripts/verify_freeze.py:regime_record_problems:1634 @044c6464 cut: freeze_spec.json sources (no spec in the new layout), doctor_reinit (retired: refused), deterministic records (aiter_env table not in the judge: refused, OPEN), REGIME_SOURCES_DISAGREE over meta sources only; + check_regime(meta.regime), native_envs shape (OLD check_meta), LD_PRELOAD refusal (OLD hip_preload_problems needs a doctor record)
def check_regime_records(task, meta, rep):
    try:
        check_regime(meta.get("regime"), "meta.regime")
    except RegimeError as exc:
        rep.err(str(exc))
    reg = meta.get("regime") if isinstance(meta.get("regime"), dict) else {}
    run_flags, run_env = list(reg.get("serve_flags") or []), dict(reg.get("env") or {})
    if "doctor_reinit" in meta:
        rep.err("meta.doctor_reinit: doctor re-init records are retired (cold_verify_ut 7); a regime change is "
                "meta.regime.env with its meta.freeze_overrides provenance")
    if "LD_PRELOAD" in run_env:
        rep.err("meta.regime.env LD_PRELOAD: legitimate only as the retired FD-HIP-STUB-PRELOAD doctor re-init")
    if "native_envs" in meta:
        ne = meta["native_envs"]
        sb = ne.get("speed_baseline") if isinstance(ne, dict) else None
        if not isinstance(ne, dict) or not isinstance(sb, dict) \
                or not all(isinstance(k, str) and k.strip() and isinstance(v, str) for k, v in sb.items()) \
                or ne.get("reference") != run_env:
            rep.err(f"meta.native_envs {ne!r}: not {{reference: meta.regime.env, speed_baseline: {{env}}}}")
            return
        rep.info["native_envs"] = ne
    ovs = meta.get("freeze_overrides")
    if ovs is not None and (not isinstance(ovs, list) or not ovs):
        rep.err(f"meta.freeze_overrides {ovs!r} is not a non-empty list of override records")
        ovs = None
    ne = meta.get("native_envs") if isinstance(meta.get("native_envs"), dict) else {}
    sf = ne.get("speed_baseline_serve_flags")
    if sf is not None and (not isinstance(sf, list) or not all(isinstance(x, str) and x for x in sf)):
        rep.err(f"meta.native_envs.speed_baseline_serve_flags {sf!r} is not a list of serve flags")
        return
    if sf is not None and not ovs:
        rep.err("meta.native_envs.speed_baseline_serve_flags without meta.freeze_overrides: production serve flags "
                "are recorded only with the override record that makes the freeze regime from them (no provenance)")
    for i, x in enumerate(ovs or []):
        if isinstance(x, dict) and x.get("source") == "deterministic":
            rep.err(f"meta.freeze_overrides[{i}]: a deterministic override cannot be checked against "
                    "aiter_env.REPRO_COMBOS (the table is not in the judge: OPEN)")
    dr = meta.get("deploy_regime")
    legacy = regime_record([str(x) for x in dr["serve_flags"]], dr.get("env") or {}) \
        if isinstance(dr, dict) and isinstance(dr.get("serve_flags"), list) else None
    if dr is not None and legacy is None:
        rep.err(f"meta.deploy_regime {dr!r} is not a regime {{serve_flags, env}}")
    prod = production_of_meta(meta)
    if prod is not None and legacy is not None and prod != legacy:
        rep.err("REGIME_SOURCES_DISAGREE: the recorded production regimes differ: "
                f"meta.native_envs = {json.dumps(prod, sort_keys=True)}; meta.deploy_regime = "
                f"{json.dumps(legacy, sort_keys=True)}: fix the record that is wrong; nothing picks one")
    prod = prod or legacy
    if ovs:
        base = prod or regime_record(run_flags, run_env)
        try:
            flags, env = compose(base["serve_flags"], base["env"],
                                 [(x.get("source", "recorded") if isinstance(x, dict) else "recorded", x) for x in ovs])
        except (RegimeError, AttributeError, TypeError) as exc:
            rep.err(f"meta.freeze_overrides: {exc}")
        else:
            bad = sorted(k for k in set(run_env) | set(env) if env.get(k) != run_env.get(k))
            if flags != run_flags or bad:
                rep.err(f"meta.freeze_overrides applied to the production regime {json.dumps(base, sort_keys=True)} "
                        f"give serve flags {flags} / env {env}, not the regime this task ran ({run_flags} / differing "
                        f"{bad}): the override record does not describe it (forged?)")
        rep.info["freeze_overrides"] = ovs
    elif legacy is not None and legacy != regime_record(run_flags, run_env):
        rep.err("SPEC_LEGACY_LM_REGIME: meta.deploy_regime differs from meta.regime and no freeze_overrides record "
                "explains it: it cannot be mapped without guessing")


# new: S11t (DESIGN_DELTAS D-7) -- OLD freeze_layer.tie_threshold's rule recomputed from facts/router_tie.json
def tie_rel_problems(fact, router):
    """facts/router_tie.json = {schema, router: {module, input_boundary, topk, bias, scoring, n_group, topk_group},
    dtype, unit, draws, quantile, steps: [{step, p999}], tie_rel}: ``p999`` is, per captured step, the max over
    tokens of the TIE_QUANTILE quantile over ``draws`` draws of |gap change| under one ``unit`` of noise on the router
    input; the rule: tie_rel = 2 x max over steps (freeze_layer.tie_threshold)."""
    tie = router.get("tie_rel")
    pre = "facts/router_tie.json"
    if not isinstance(fact, dict):
        return [f"{pre} missing: meta.compare.router.tie_rel {tie} > 0 has no recorded samples to recompute it from"]
    out = []
    if fact.get("schema") != ROUTER_TIE_SCHEMA:
        out.append(f"{pre}: schema {fact.get('schema')!r} != {ROUTER_TIE_SCHEMA!r}")
    fr = fact.get("router") if isinstance(fact.get("router"), dict) else {}
    diff = [k for k in ROUTER_KEYS if fr.get(k) != router.get(k)]
    if diff:
        out.append(f"{pre}: router {diff} differ from meta.compare.router (samples of another router)")
    dt = str(fact.get("dtype") or "").replace("torch.", "")
    if dt not in UNIT or fact.get("unit") != UNIT[dt]:
        out.append(f"{pre}: dtype {fact.get('dtype')!r} / unit {fact.get('unit')!r}: not one UNIT of the router "
                   f"input's dtype ({UNIT})")
    if fact.get("draws") != TIE_DRAWS:
        out.append(f"{pre}: draws {fact.get('draws')!r} != TIE_DRAWS {TIE_DRAWS}")
    if fact.get("quantile") != TIE_QUANTILE:
        out.append(f"{pre}: quantile {fact.get('quantile')!r} != {TIE_QUANTILE}")
    steps = fact.get("steps") if isinstance(fact.get("steps"), list) else []
    vals = [s.get("p999") for s in steps if isinstance(s, dict)]
    if not vals or len(vals) != len(steps) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in vals):
        return out + [f"{pre}: steps must be a non-empty list of {{step, p999 >= 0}}"]
    want = 2 * max(vals)
    if tie != want:
        out.append(f"meta.compare.router.tie_rel {tie} != 2 x max p999 over the recorded steps = {want} "
                   "(freeze_layer.tie_threshold rule)")
    if fact.get("tie_rel") != tie:
        out.append(f"{pre}: tie_rel {fact.get('tie_rel')!r} != meta.compare.router.tie_rel {tie}")
    return out


# new: S11t
def check_tie_rel(task, meta, rep):
    router = ((meta.get("compare") or {}).get("router")) or {}
    if not isinstance(router, dict) or not router:
        return
    tie = router.get("tie_rel")
    if tie is None or tie == 0:
        return
    if not isinstance(tie, (int, float)) or isinstance(tie, bool) or not math.isfinite(tie) or tie < 0:
        rep.err(f"meta.compare.router.tie_rel {tie!r} is not a finite number >= 0")
        return
    for p in tie_rel_problems(_json_file(os.path.join(task, "facts", f"{ROUTER_TIE_FACT}.json")), router):
        rep.err(p)


# ---------------------------------------------------------------------------------------------------------------
# S12 framework identity
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/verify_freeze.py:installed_commit:2167 @044c6464
def installed_commit(name):
    """Git hash of the installed framework from its version string (``0.32.1rc1.dev602+g5d35ce393...``)."""
    try:
        from importlib.metadata import version
        v = version(name)
    except Exception:
        return None, None
    m = re.search(r"\+g([0-9a-f]{7,40})", v)
    return v, (m.group(1) if m else None)


# from: kernel_workflow/layer/scripts/verify_freeze.py:_git_head:2178 @044c6464
def _git_head(src):
    import subprocess
    try:
        r = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() or None
    except Exception:
        return None


# from: kernel_workflow/layer/scripts/verify_freeze.py:_same_commit:2187 @044c6464
def _same_commit(a, b):
    a, b = (a or "").lower(), (b or "").lower()
    return bool(a and b) and (a.startswith(b) or b.startswith(a))


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_framework:2192 @044c6464 cut: docstring, comments
def check_framework(meta, rep, framework_src=""):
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


# ---------------------------------------------------------------------------------------------------------------
# S13h hooks
# ---------------------------------------------------------------------------------------------------------------

# new: S13h -- family.lint_hooks (U-L1..U-L4, U-L6; replaces OLD check_cases_source / check_weight_source)
def check_hooks(task, meta, fam, rep):
    if fam is None:
        return          # S1f already failed: the hooks are not linted against an untrusted family
    for p in _family().lint_hooks(task, meta, fam):
        rep.err(p if str(p).startswith("hooks: ") else f"hooks: {p}")


# new: S13h hook source text
def _hook_sources(task):
    out = []
    for root in (os.path.join(task, "layer_hooks.py"), os.path.join(task, "hooks")):
        paths = [root] if os.path.isfile(root) else sorted(
            os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.endswith(".py"))
        for p in paths:
            try:
                with open(p) as fh:
                    out.append(fh.read())
            except OSError:
                pass
    return "\n".join(out)


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_state_guard:3171 @044c6464 cut: state_guard.GUARD_SRC verbatim-in-cases.py rule (method: the guard is hook code now) -> declared <=> needed (router near-tie branch + a state cache in facts/kv.json, or family compare.router_state_guard) and a declaring task's hooks define _StateGuardMixin
def check_state_guard(task, meta, fam, rep):
    router = ((meta.get("compare") or {}).get("router")) or {}
    if not isinstance(router, dict) or not router:
        return
    kv = _json_file(os.path.join(task, "facts", "kv.json")) or {}
    state = any(isinstance(c, dict) and (c.get("pages_phase") == "pre_write" or c.get("state_cache")
                                         or c.get("cache_geometry") == "state") for c in kv.get("caches") or []) \
        if isinstance(kv, dict) else False
    need = (state and float(router.get("tie_rel") or 0.0) > 0) or bool(_fam_get(fam, "compare", "router_state_guard"))
    decl = bool(router.get("state_guard"))
    if need and not decl:
        rep.err("state guard: the layer has a router near-tie alternative branch and a state cache (or the family "
                "requires compare.router_state_guard) but meta.compare.router.state_guard is not declared")
    if decl and "class _StateGuardMixin" not in _hook_sources(task):
        rep.err("state guard: meta.compare.router.state_guard is declared but the hook module defines no "
                "_StateGuardMixin (the alternative branch would re-run on an advanced state)")


# ---------------------------------------------------------------------------------------------------------------
# S14 UT-lite static (facts, manifest, pruned checkpoint), S14m MT, returned top-k
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/facts.py:check:1083 @044c6464 cut: vllm_tv verify variant rules (facts.vllm_tv_problems / decode-variant exemption), path-or-facts-dir argument -> task; manifest = cases.json; MT model via _mt() (fail closed)
def facts_check(task, meta):
    d = os.path.join(task, "facts")
    problems = []
    if not os.path.isdir(d):
        return [f"no facts dir {d}"]
    got = {}
    for name in FACT_FILES:
        v = _json_file(os.path.join(d, f"{name}.json"))
        if v is None:
            problems.append(f"facts/{name}.json missing or not json")
        got[name] = v or {}
    lay, kv, act, steps, wl = got["layer"], got["kv"], got["act_stats"], got["steps"], got["workload"]
    if lay and not lay.get("boundaries") and lay.get("boundaries") != []:
        problems.append("facts/layer.json: no boundaries list")
    if lay and len(lay.get("arg_roles") or []) != len(lay.get("args") or []):
        problems.append("facts/layer.json: arg_roles does not cover every layer arg")
    for r in lay.get("arg_roles") or []:
        if r not in FACT_ROLES:
            problems.append(f"facts/layer.json: unknown arg role {r!r}")
    if kv:
        if not kv.get("caches"):
            problems.append("facts/kv.json: no KV cache recorded")
        for c in kv.get("caches") or []:
            if c.get("status") == "no_cache":
                continue
            for k in ("key", "block_size", "page_shape", "page_dtype", "value_format"):
                if c.get(k) in (None, [], ""):
                    problems.append(f"facts/kv.json: cache {c.get('key')}: no {k}")
            if not str(c.get("value_format") or "").startswith("bytes") and not c.get("value_profile"):
                problems.append(f"facts/kv.json: cache {c.get('key')}: no value_profile to draw the seeded pages at")
    if act:
        roles = lay.get("arg_roles") or []
        by = {a.get("index"): a for a in act.get("args") or []}
        for j, r in enumerate(roles):
            if r == "act" and not (by.get(j) or {}).get("profile"):
                problems.append(f"facts/act_stats.json: act arg {j} has no profile")
        for a in (meta.get("io") or {}).get("args") or []:
            if a.get("role") == "carried" and (a.get("draw") or {}).get("kind") == "resample" \
                    and not ((act.get("pools") or {}).get(str(a.get("index"))) or {}).get("rows"):
                problems.append(f"facts/act_stats.json: carried arg {a.get('index')} draws by resample but has no pool")
    buckets = [int(b) for b in meta.get("context_buckets") or []]
    mt_decl = isinstance(meta.get("mt"), dict) and bool(meta.get("mt"))
    M = _mt() if mt_decl else None
    if mt_decl and M is None:
        problems.append(MT_MISSING)
    if wl:
        have = {int(r["ctx"]) for r in wl.get("runs") or [] if r.get("ctx") is not None}
        miss = [b for b in buckets if b not in have]
        if miss:
            problems.append(f"facts/workload.json: no run at context bucket(s) {miss}")
        if M is not None:
            try:
                grid = [e["sig"] for e in M.deploy_grid(meta)]
            except (M.CaseError, KeyError, TypeError, ValueError) as exc:
                grid = []
                problems.append(f"facts/workload.json: meta.mt: {exc}")
            ran = {r.get("sig") for r in wl.get("runs") or []}
            gone = [g for g in grid if g not in ran]
            if gone:
                problems.append(f"facts/workload.json: no run of the MT case(s) {gone} (its runs name no such sig)")
    if steps and not steps.get("steps"):
        problems.append("facts/steps.json: no steps")
    if M is not None and M.VERIFY in M.phases_of(meta):
        problems += verify_fact_problems(_json_file(os.path.join(d, "verify.json")), meta, M)
        q = ((M.mt_of(meta) or {}).get("verify") or {}).get("q_per_req")
        for s in (steps or {}).get("steps") or []:
            if s.get("phase") != M.VERIFY:
                continue
            r, sq = int(s.get("num_reqs") or 0), int(s.get("q_per_req") or 0)
            if sq != q or int(s.get("tokens") or 0) != r * sq or int(s.get("width") or 0) != r:
                problems.append(f"facts/steps.json: verify step {s.get('index')} ({s.get('case')}): {s.get('width')} "
                                f"requests, num_reqs {r} x q_per_req {sq} != tokens {s.get('tokens')} "
                                f"(meta.mt.verify.q_per_req {q})")
    elif os.path.isfile(os.path.join(d, "verify.json")):
        problems.append("facts/verify.json in a task that declares no target_verify phase (meta.mt.phases)")
    if M is not None and is_draft_task(meta, M):          # MKDRAFT-3: mk.mt/2 only (mk.mt/1 / no mt: untouched)
        dbody = _json_file(os.path.join(d, f"{DRAFT_FACT}.json"))
        problems += draft_fact_problems(dbody, meta, M)
        problems += draft_observed_problems(dbody, meta, M)        # G3: facts of a capture carry what it observed
        problems += draft_harness_problems(task, _json_file(os.path.join(task, "cases.json")), dbody)   # kfix M1
        problems += draft_steps_problems(steps, meta, M, dbody)
    if got["index_sets"] and (meta.get("index_sets") or {}) != (got["index_sets"].get("declaration") or {}):
        problems.append("facts/index_sets.json declaration != meta.index_sets")
    man = _json_file(os.path.join(task, "cases.json")) or {}
    if man.get("weights_source") == "seeded":
        ws = _json_file(os.path.join(d, "weight_stats.json"))
        if not ws or not ws.get("ranks"):
            problems.append("facts/weight_stats.json missing: weights_source seeded needs it (facts.py weights)")
        else:
            bad = [f"{k}:{n}" for rec in ws["ranks"].values() for k in ("params", "buffers", "attrs", "deep")
                   for n, x in (rec.get(k) or {}).items() if x.get("policy") == "unsupported"]
            if bad:
                problems.append(f"facts/weight_stats.json: tensors that cannot be seeded {bad[:4]}")
    decl = topk_declared(meta)
    if decl:
        problems += topk_facts_problems(_json_file(os.path.join(d, f"{TOPK_FACT}.json")), decl)[0]
    if _fw_name(meta) == "sglang" and _json_file(os.path.join(d, "sglang_capture.json")) is None:
        problems.append("facts/sglang_capture.json missing (SGLang task)")
    windex = _json_file(os.path.join(task, "layer_weights", "rank0.json")) or {}
    if windex and _json_file(os.path.join(d, "weight_strides.json")) is None:
        no_stride = [n for kind in ("params", "buffers", "attrs", "deep") for n, e in (windex.get(kind) or {}).items()
                     if not (isinstance(e, list) and len(e) >= 3 and isinstance(e[2], list))
                     and not (isinstance(e, dict) and isinstance(e.get("stride"), list))]
        if no_stride:
            problems.append(f"facts/weight_strides.json missing and the weight index has no stride for "
                            f"{len(no_stride)} tensor(s) (e.g. {no_stride[0]})")
    return problems


# from: kernel_workflow/layer/scripts/facts.py:verify_problems:1003 @044c6464 cut: vllm_tv_problems (tv1 generation rules), spec_input_class / SPEC_ALGO_RESOLVES tables kept inline
def verify_fact_problems(body, meta, M):
    pre = "facts/verify.json"
    if not isinstance(body, dict):
        return [f"{pre} missing or not json (a task with the target_verify phase: the capture records its verify batch)"]
    v = (M.mt_of(meta) or {}).get("verify") or {}
    out, fw = [], _fw_name(meta)
    if body.get("schema") != "mk.facts/1":
        out.append(f"{pre}: schema {body.get('schema')!r} != 'mk.facts/1'")
    if body.get("phase") != M.VERIFY:
        out.append(f"{pre}: phase {body.get('phase')!r} != {M.VERIFY!r}")
    if body.get("framework") != fw:
        out.append(f"{pre}: framework {body.get('framework')!r} != the task's {fw!r}")
    for k in ("spec_algorithm", "q_per_req", "topk", "ragged_verify_mode", "seq_lens_semantics") + \
            (("spec_input_class",) if fw == "sglang" else ()):
        if body.get(k) in (None, ""):
            out.append(f"{pre}: no {k}")
    q = v.get("q_per_req")
    for k in ("q_per_req", "draft_token_num"):
        if body.get(k) is not None and body.get(k) != q:
            out.append(f"{pre}: {k} {body.get(k)} != meta.mt.verify.q_per_req {q}")
    if body.get("topk") is not None and (body.get("topk") != M.VERIFY_TOPK or body.get("topk") != v.get("topk")):
        out.append(f"{pre}: topk {body.get('topk')} (chain verify only: topk {M.VERIFY_TOPK}, meta.mt.verify.topk "
                   f"{v.get('topk')})")
    rm = body.get("ragged_verify_mode")
    if rm is not None and (rm not in M.RAGGED_MODES or rm != v.get("ragged", "static")):
        out.append(f"{pre}: ragged_verify_mode {rm!r} (supported {list(M.RAGGED_MODES)}, meta.mt.verify.ragged "
                   f"{v.get('ragged', 'static')!r})")
    algo, decl = str(body.get("spec_algorithm") or ""), str(v.get("algorithm") or "").upper()
    resolves = {"NEXTN": ("EAGLE", "FROZEN_KV_MTP"), "EAGLE": ("FROZEN_KV_MTP",)}
    if decl and algo and algo.upper() != decl and algo.upper() not in resolves.get(decl, ()):
        out.append(f"{pre}: spec_algorithm {algo!r} != meta.mt.verify.algorithm {v['algorithm']!r}")
    sic = body.get("spec_input_class")
    if sic not in (None, "") and (not isinstance(sic, str) or ":" not in sic):
        out.append(f"{pre}: spec_input_class {sic!r} is not '<module>:<class>'")
    gamma = body.get("gamma")
    if gamma is not None and algo.upper() in ("DSPARK", "DFLASH") and q is not None and int(gamma) + 1 != int(q):
        out.append(f"{pre}: gamma {gamma} + 1 != q_per_req {q} ({algo} verifies gamma + 1 tokens per request)")
    sem, want = body.get("seq_lens_semantics"), SEQ_LENS_SEMANTICS.get(fw)
    if sem is not None and want and sem != want:
        out.append(f"{pre}: seq_lens_semantics {sem!r} != {want!r} ({fw})")
    for k in ("seq_lens_cpu_includes_q", "backend_self_adds_q"):
        if k in body and not isinstance(body[k], bool):
            out.append(f"{pre}: {k} {body[k]!r} is not a boolean")
    try:
        grid = [e for e in M.deploy_grid(meta) if e["phase"] == M.VERIFY]
    except (M.CaseError, KeyError, TypeError, ValueError) as exc:
        return out + [f"{pre}: meta.mt: {exc}"]
    nr, wd = sorted({int(e["R"]) for e in grid}), sorted({int(e["T"]) for e in grid})
    if body.get("num_reqs") != nr:
        out.append(f"{pre}: num_reqs {body.get('num_reqs')} != the verify grid's {nr}")
    if body.get("widths") != wd:
        out.append(f"{pre}: widths {body.get('widths')} != the verify grid's {wd}")
    if ((body.get("source") or {}).get("meta_mt_verify")) != v:
        out.append(f"{pre}: source.meta_mt_verify != meta.mt.verify (written for another verify declaration)")
    return out


# new: MKDRAFT-3 (DRAFTER_DESIGN 1.3, 2.2, 6, 11) -- a drafter task (meta.mt.schema mk.mt/2) only
DRAFT_FACT = "draft"                       # facts/draft.json
DRAFT_FACT_REQUIRED = ("spec_algorithm", "draft_class", "draft_layer_ids", "q_per_req", "chain", "topk", "ragged",
                       "seq_lens_semantics", "extend_rows_rule", "entry", "hidden", "seed", "logits_rows", "layer",
                       "kv", "sampling", "num_reqs", "widths", "source")
DRAFT_ENTRY_FORM = "eh_proj(cat(enorm(e), hnorm(h)))"
DRAFT_CONCAT_ORDER = ["e", "h"]
DRAFT_ROW_MAPS = ("last_accepted_row",)    # == mt_cases.draft_step_layout select: row r * Q + a_r - 1
DRAFT_SEED_KEYS = ("mechanism", "width", "index_kpool", "dtype", "pad", "row_map", "select", "count_rule",
                   "chain_reuse")
DRAFT_CHAIN_REUSE = ("every_decode_step",)  # every draft decode step of the chain (step 0 too) reuses the extend seed
DRAFT_LOGITS_ROWS = ("selected_per_request", "all")
DRAFT_RECYCLE = ("pre_final_norm", "post_final_norm")
# the drafter informativeness conditions a drafter family must declare (DRAFTER_DESIGN 6; evaluated on the capture)
DRAFT_INFORMATIVENESS = ("seed_rows_differ", "seed_has_pad", "topk_selecting_step", "entry_norms_differ",
                         "hidden_rows_differ")
DRAFT_INFORMATIVENESS_AT = ("capture", "verify")
# new: MKDRAFT3 G3 -- what the capture must have OBSERVED for its facts (facts/draft.json "observed", written by the
# capture harness from the steps it saw) and the per-step evidence it records (facts/steps.json); missing = refused
DRAFT_OBSERVED = "observed"
DRAFT_CHECKS = ("seq_lens_semantics", "extend_rows_rule", "recycle", "row_map", "seed", "count_rule")
DRAFT_SEED_EVIDENCE = ("seed_distinct_rows", "seed_rows_with_pad")
# new: MKDRAFT3 kfix (review M1) -- the capture harness's stamp in cases.json: write_cases stamps a drafter task's
# harness as generator.<framework>_draft = {script, version, files: {name: sha256}}; read generically (any generator
# key ending in this suffix; exactly one), never by a framework name
DRAFT_STAMP_SUFFIX = "_draft"
DRAFT_HIDDEN_EVIDENCE = "hidden_distinct_rows"


# new: MKDRAFT-3
def is_draft_task(meta, M=None):
    """True iff ``meta.mt.schema`` is the drafter schema (mt_cases.SCHEMA_DRAFT, mk.mt/2). A judge whose case model
    has no drafter schema never calls a task a drafter task (its mk.mt/1 tasks keep every check unchanged)."""
    M = M if M is not None else _mt()
    want = getattr(M, "SCHEMA_DRAFT", None) if M is not None else None
    mt = (meta or {}).get("mt")
    return bool(want) and isinstance(mt, dict) and mt.get("schema") == want


# new: MKDRAFT-3
def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


# new: MKDRAFT-3
def draft_fact_problems(body, meta, M):
    """Why ``body`` (facts/draft.json) is not the drafter task ``meta.mt.draft`` declares ([] = it is): schema / phase /
    framework, q_per_req / chain / topk / ragged / algorithm == the declaration, the seed (reuse == declared; when
    reused: width == declared == index_topk + index_kpool - 1, the case model's row map, every chain step reusing it,
    a layer with its own indexer producing it), the entry form, the grid (num_reqs, widths), the declared source.
    Fail closed: a missing / unreadable body or key is a problem."""
    pre = f"facts/{DRAFT_FACT}.json"
    if not isinstance(body, dict):
        return [f"{pre} missing or not json (a drafter task, meta.mt.schema {M.SCHEMA_DRAFT}: the capture records the "
                "draft step facts from the live framework)"]
    d = (M.mt_of(meta) or {}).get("draft")
    if not isinstance(d, dict):
        return [f"{pre}: meta.mt.draft missing (the declaration the facts are checked against)"]
    out, fw = [], _fw_name(meta)
    if body.get("schema") != "mk.facts/1":
        out.append(f"{pre}: schema {body.get('schema')!r} != 'mk.facts/1'")
    if body.get("phase") != "draft":
        out.append(f"{pre}: phase {body.get('phase')!r} != 'draft'")
    if body.get("framework") != fw:
        out.append(f"{pre}: framework {body.get('framework')!r} != the task's {fw!r}")
    for k in DRAFT_FACT_REQUIRED:
        if body.get(k) in (None, "", [], {}):
            out.append(f"{pre}: no {k}")
    for k, want in (("q_per_req", d.get("q_per_req")), ("chain", d.get("chain"))):
        if body.get(k) is not None and body.get(k) != want:
            out.append(f"{pre}: {k} {body.get(k)!r} != meta.mt.draft.{k} {want!r}")
    if body.get("topk") is not None and (body.get("topk") != M.DRAFT_TOPK or body.get("topk") != d.get("topk")):
        out.append(f"{pre}: topk {body.get('topk')!r} (chain drafts only: topk {M.DRAFT_TOPK}, meta.mt.draft.topk "
                   f"{d.get('topk')!r})")
    rg = body.get("ragged")
    if rg is not None and (rg not in M.RAGGED_MODES or rg != d.get("ragged", "static")):
        out.append(f"{pre}: ragged {rg!r} (supported {list(M.RAGGED_MODES)}, meta.mt.draft.ragged "
                   f"{d.get('ragged', 'static')!r})")
    algo, decl = str(body.get("spec_algorithm") or ""), str(d.get("algorithm") or "").upper()
    resolves = {"NEXTN": ("EAGLE", "FROZEN_KV_MTP"), "EAGLE": ("FROZEN_KV_MTP",)}
    if not decl or not algo:      # MKDRAFT2 review m1: an empty side would switch the algorithm check off
        out.append(f"{pre}: spec_algorithm {algo!r} / meta.mt.draft.algorithm {d.get('algorithm')!r}: both are "
                   f"required (the algorithm check cannot be skipped)")
    elif algo.upper() != decl and algo.upper() not in resolves.get(decl, ()):
        out.append(f"{pre}: spec_algorithm {algo!r} != meta.mt.draft.algorithm {d.get('algorithm')!r}")
    ids = body.get("draft_layer_ids")
    if ids is not None and (not isinstance(ids, list) or len(ids) != 1 or not all(_is_int(i) for i in ids)):
        out.append(f"{pre}: draft_layer_ids {ids!r}: exactly one draft layer (more MTP layers are refused)")
    dc = body.get("draft_class")
    if dc not in (None, "") and (not isinstance(dc, str) or ":" not in dc):
        out.append(f"{pre}: draft_class {dc!r} is not '<module>:<class>'")
    sem = body.get("seq_lens_semantics")
    if sem is not None:         # MKDRAFT5-1: per phase {draft_extend, draft_decode} (+ chain_base); legacy one value
        try:
            M.draft_seq_lens_rules(sem)
        except (M.CaseError, AttributeError) as exc:
            out.append(f"{pre}: seq_lens_semantics {sem!r}: {exc}")
    rule = body.get("extend_rows_rule")
    if rule is not None and rule not in tuple(getattr(M, "EXTEND_ROWS_RULES", ())):
        out.append(f"{pre}: extend_rows_rule {rule!r}: the case model builds {list(getattr(M, 'EXTEND_ROWS_RULES', ()))}")
    ent = body.get("entry") if isinstance(body.get("entry"), dict) else {}
    if body.get("entry") is not None:
        if ent.get("form") != DRAFT_ENTRY_FORM or ent.get("concat_order") != DRAFT_CONCAT_ORDER:
            out.append(f"{pre}: entry form {ent.get('form')!r} / concat_order {ent.get('concat_order')!r} != "
                       f"{DRAFT_ENTRY_FORM!r} / {DRAFT_CONCAT_ORDER}")
        for k in ("pos0_mask", "eps_shared"):
            if not isinstance(ent.get(k), bool):
                out.append(f"{pre}: entry.{k} {ent.get(k)!r} is not a boolean (read from the framework, never assumed)")
        eps = ent.get("eps") if isinstance(ent.get("eps"), dict) else {}
        if not all(isinstance(eps.get(k), (int, float)) and not isinstance(eps.get(k), bool) and eps.get(k) > 0
                   for k in ("enorm", "hnorm")):
            out.append(f"{pre}: entry.eps {ent.get('eps')!r}: positive enorm and hnorm eps")
        eh = ent.get("eh_proj") if isinstance(ent.get("eh_proj"), dict) else {}
        if not eh.get("dtype") or not isinstance(eh.get("shape"), list) or len(eh.get("shape") or []) != 2 or \
                eh.get("tp") not in ("replicated", "column_split", "row_split"):
            out.append(f"{pre}: entry.eh_proj {ent.get('eh_proj')!r}: dtype, [out, in] shape and tp "
                       "(replicated / column_split / row_split)")
        nr = ent.get("norm_weights_rel")
        if not (isinstance(nr, (int, float)) and not isinstance(nr, bool) and nr >= 0):
            out.append(f"{pre}: entry.norm_weights_rel {nr!r}: measured on the live entry norm weights")
    hid = body.get("hidden") if isinstance(body.get("hidden"), dict) else {}
    if body.get("hidden") is not None and (hid.get("recycle") not in DRAFT_RECYCLE or not hid.get("extend_source")):
        out.append(f"{pre}: hidden {body.get('hidden')!r}: extend_source and recycle in {list(DRAFT_RECYCLE)}")
    lr = body.get("logits_rows") if isinstance(body.get("logits_rows"), dict) else {}
    if body.get("logits_rows") is not None and any(lr.get(p) not in DRAFT_LOGITS_ROWS for p in M.DRAFT_PHASES):
        out.append(f"{pre}: logits_rows {body.get('logits_rows')!r}: {list(M.DRAFT_PHASES)} each one of "
                   f"{list(DRAFT_LOGITS_ROWS)}")
    lay = body.get("layer") if isinstance(body.get("layer"), dict) else {}
    kv = body.get("kv") if isinstance(body.get("kv"), dict) else {}
    if body.get("kv") is not None and (kv.get("separate_from_target") is not True or not kv.get("caches")):
        out.append(f"{pre}: kv {str(body.get('kv'))[:120]}: the draft KV pool must be recorded and separate from the "
                   "target's (the drafter runner owns it)")
    sp = body.get("sampling") if isinstance(body.get("sampling"), dict) else {}
    if body.get("sampling") is not None and not all(isinstance(sp.get(k), bool)
                                                    for k in ("greedy_only", "rejection_sampling")):
        out.append(f"{pre}: sampling {body.get('sampling')!r}: greedy_only / rejection_sampling read as booleans")
    out += _draft_seed_problems(pre, body.get("seed"), d, lay, M)
    try:
        grid = [e for e in M.deploy_grid(meta) if e["phase"] in M.DRAFT_PHASES]
    except (M.CaseError, KeyError, TypeError, ValueError) as exc:
        return out + [f"{pre}: meta.mt: {exc}"]
    nr = sorted({int(e["R"]) for e in grid})
    wd = {ph: sorted({int(e["T"]) for e in grid if e["phase"] == ph}) for ph in M.DRAFT_PHASES
          if any(e["phase"] == ph for e in grid)}
    if body.get("num_reqs") != nr:
        out.append(f"{pre}: num_reqs {body.get('num_reqs')} != the draft grid's {nr}")
    if body.get("widths") != wd:
        out.append(f"{pre}: widths {body.get('widths')} != the draft grid's {wd}")
    if (body.get("source") or {}).get("meta_mt_draft") != d:
        out.append(f"{pre}: source.meta_mt_draft != meta.mt.draft (written for another draft declaration)")
    return out


# new: MKDRAFT-3
def _draft_seed_problems(pre, seed, d, lay, M):
    """The seed half of ``draft_fact_problems`` (reuse consistency, DRAFTER_DESIGN 11.4-11.6)."""
    if not isinstance(seed, dict):
        return []                       # reported as "no seed" by the required keys
    decl = d.get("seed") if isinstance(d.get("seed"), dict) else {}
    out = []
    reuse = seed.get("reuse")
    if not isinstance(reuse, bool):
        return [f"{pre}: seed.reuse {reuse!r} is not a boolean (read from the framework)"]
    if reuse != decl.get("reuse"):
        out.append(f"{pre}: seed.reuse {reuse} != meta.mt.draft.seed.reuse {decl.get('reuse')!r}")
    if not reuse:
        if seed.get("width") is not None or decl.get("width") is not None:
            out.append(f"{pre}: seed.width {seed.get('width')!r} / meta.mt.draft.seed.width {decl.get('width')!r} "
                       "without seed reuse")
        return out
    for k in DRAFT_SEED_KEYS:
        if seed.get(k) in (None, ""):
            out.append(f"{pre}: seed.{k} missing (seed reuse: read from the framework)")
    w, kp, it = seed.get("width"), seed.get("index_kpool"), lay.get("index_topk")
    if w is not None and w != decl.get("width"):
        out.append(f"{pre}: seed.width {w!r} != meta.mt.draft.seed.width {decl.get('width')!r}")
    if not (_is_int(w) and _is_int(kp) and _is_int(it) and kp >= 1 and w == it + kp - 1):
        out.append(f"{pre}: seed.width {w!r} != layer.index_topk {it!r} + seed.index_kpool {kp!r} - 1 (the width "
                   "is computed by the framework's rule, never copied from index_topk)")
    if seed.get("row_map") is not None and seed.get("row_map") not in DRAFT_ROW_MAPS:
        out.append(f"{pre}: seed.row_map {seed.get('row_map')!r}: the case model seeds request r from row "
                   f"r * Q + a_r - 1 ({list(DRAFT_ROW_MAPS)})")
    if seed.get("chain_reuse") is not None and seed.get("chain_reuse") not in DRAFT_CHAIN_REUSE:
        out.append(f"{pre}: seed.chain_reuse {seed.get('chain_reuse')!r}: only {list(DRAFT_CHAIN_REUSE)} (a chain whose "
                   "first decode step runs the indexer is another shape: refused)")
    if seed.get("pad") is not None and not _is_int(seed.get("pad")):
        out.append(f"{pre}: seed.pad {seed.get('pad')!r} is not an integer")
    if lay.get("own_indexer") is not True:
        out.append(f"{pre}: seed reuse but layer.own_indexer {lay.get('own_indexer')!r} (the draft extend's own "
                   "indexer produces the seed)")
    return out


# new: MKDRAFT3 G3
def draft_observed_problems(body, meta, M):
    """facts/draft.json ``observed`` of a CAPTURE (the capture harness's record of what it saw; facts_check): every
    observation the facts carry must have been checked on captured steps -- seq_lens semantics on every draft step,
    the extend rows rule on every extend, the h recycle on a decode step; with seed reuse the row map, the consumed seed
    and the count rule on a decode step. A captured body without it is refused. Not part of ``draft_fact_problems``
    (the declaration check a synthetic variant body also passes through); [] for a missing body (reported there)."""
    if not isinstance(body, dict):
        return []
    pre = f"facts/{DRAFT_FACT}.json"
    ob = body.get(DRAFT_OBSERVED)
    if not isinstance(ob, dict):
        return [f"{pre}: no {DRAFT_OBSERVED} block (the capture harness records how many draft steps it saw and what "
                "it checked on them: facts never come from the task's declaration)"]
    out = []
    n = {k: ob.get(k) for k in ("draft_calls", "extend_steps", "decode_steps")}
    bad = [k for k, v in n.items() if not (_is_int(v) and v >= 0)]
    if bad:
        return [f"{pre}: {DRAFT_OBSERVED}.{bad[0]} {n[bad[0]]!r} is not a count"]
    ck = ob.get("checked") if isinstance(ob.get("checked"), dict) else {}
    c = {k: ck.get(k) for k in DRAFT_CHECKS}
    bad = [k for k, v in c.items() if not (_is_int(v) and v >= 0)]
    if bad:
        return [f"{pre}: {DRAFT_OBSERVED}.checked.{bad[0]} {c[bad[0]]!r} is not a count"]
    phases = set(M.phases_of(meta))
    if n["extend_steps"] + n["decode_steps"] > n["draft_calls"]:
        out.append(f"{pre}: {DRAFT_OBSERVED}: {n['extend_steps']} + {n['decode_steps']} recorded steps > "
                   f"{n['draft_calls']} draft calls seen")
    if c["seq_lens_semantics"] != n["draft_calls"] or n["draft_calls"] < 1:
        out.append(f"{pre}: {DRAFT_OBSERVED}: seq_lens_semantics checked on {c['seq_lens_semantics']} of "
                   f"{n['draft_calls']} draft calls (every draft step, at least one)")
    if c["extend_rows_rule"] < 1 or ("draft_extend" in phases and c["extend_rows_rule"] < n["extend_steps"]):
        out.append(f"{pre}: {DRAFT_OBSERVED}: extend_rows_rule checked on {c['extend_rows_rule']} extend step(s) "
                   f"({n['extend_steps']} recorded): the rule is checked against captured positions")
    if c["recycle"] < 1 or ("draft_decode" in phases and c["recycle"] < n["decode_steps"]):
        out.append(f"{pre}: {DRAFT_OBSERVED}: recycle checked on {c['recycle']} decode step(s) ({n['decode_steps']} "
                   "recorded)")
    seed = body.get("seed") if isinstance(body.get("seed"), dict) else {}
    if seed.get("reuse") is True:
        for k in ("row_map", "seed", "count_rule"):
            if c[k] < 1:
                out.append(f"{pre}: {DRAFT_OBSERVED}: {k} checked on no decode step (seed reuse: observed on the "
                           "consumed seeds, never assumed)")
        if "draft_decode" in phases and c["seed"] < n["decode_steps"]:
            out.append(f"{pre}: {DRAFT_OBSERVED}: the consumed seed checked on {c['seed']} of {n['decode_steps']} "
                       "recorded decode steps")
    elif c["row_map"] or c["seed"] or c["count_rule"]:
        out.append(f"{pre}: {DRAFT_OBSERVED}: seed checks {[k for k in ('row_map', 'seed', 'count_rule') if c[k]]} "
                   "without seed reuse")
    return out


# new: MKDRAFT3 kfix (review M1)
def draft_harness_problems(task, man, body):
    """A drafter task's facts are tied to the capture harness that wrote them: cases.json must carry exactly one
    ``generator.*_draft`` stamp (write_cases: {script, version, files}); every stamped file must be in <task>/hooks/
    with the stamped sha256 (the harness that ran is the one stamped); the stamp must hash its own script; and
    facts/draft.json ``observed`` must name the same ``script`` / ``version`` and carry ``graph_capture_calls`` as a
    count. Missing or mismatched: refused. [] = tied. A missing body / ``observed`` block is reported by
    ``draft_fact_problems`` / ``draft_observed_problems``; the stamp is checked regardless."""
    pre = "drafter task: cases.json generator"
    gen = (man or {}).get("generator") if isinstance(man, dict) else None
    gen = gen if isinstance(gen, dict) else {}
    keys = sorted(k for k in gen if isinstance(k, str) and k.endswith(DRAFT_STAMP_SUFFIX))
    if len(keys) != 1:
        return [f"{pre}: {len(keys)} capture-harness stamps *{DRAFT_STAMP_SUFFIX} {keys} (exactly one: write_cases.py "
                "stamps the drafter capture harness; facts without it are not tied to a harness)"]
    key = keys[0]
    st = gen[key]
    if not isinstance(st, dict):
        return [f"{pre}.{key} {st!r} is not a stamp"]
    script, version, files = st.get("script"), st.get("version"), st.get("files")
    out = []
    if not (isinstance(script, str) and script) or not (isinstance(version, str) and version):
        out.append(f"{pre}.{key}: script {script!r} / version {version!r} (both non-empty strings)")
    if not isinstance(files, dict) or not files:
        return out + [f"{pre}.{key}: no files (the sha256 of the harness files)"]
    if script not in files:
        out.append(f"{pre}.{key}: the stamp does not hash its own script {script!r}")
    hooks = os.path.join(task, "hooks")
    for f in sorted(files):
        sha = files[f]
        if not isinstance(f, str) or not f or os.path.basename(f) != f or f in (".", ".."):
            out.append(f"{pre}.{key}: file name {f!r} is not a hooks/ file")
            continue
        p = os.path.join(hooks, f)
        if not os.path.isfile(p):
            out.append(f"{pre}.{key}: hooks/{f} missing (the stamped harness file)")
        elif not isinstance(sha, str) or _sha(p) != sha:
            out.append(f"{pre}.{key}: hooks/{f} differs from the stamp (re-run write_cases.py after editing it)")
    ob = body.get(DRAFT_OBSERVED) if isinstance(body, dict) else None
    if isinstance(ob, dict):
        fpre = f"drafter task: facts/{DRAFT_FACT}.json {DRAFT_OBSERVED}"
        for k, want in (("script", script), ("version", version)):
            if not isinstance(ob.get(k), str) or ob.get(k) != want:
                out.append(f"{fpre}.{k} {ob.get(k)!r} != generator.{key}.{k} {want!r} (facts written by another "
                           "harness)")
        g = ob.get("graph_capture_calls")
        if not (_is_int(g) and g >= 0):
            out.append(f"{fpre}.graph_capture_calls {g!r} is not a count")
    return out


# new: MKDRAFT-3; MKDRAFT3 G3: + the per-step evidence and its consistency with facts/draft.json (``body``)
def draft_steps_problems(steps, meta, M, body=None):
    """facts/steps.json of a drafter task: only draft phases; every declared phase captured; a draft_extend step
    num_reqs x Q tokens (Q = meta.mt.draft.q_per_req), a draft_decode step num_reqs tokens of q_per_req 1. G3: every
    draft step carries ``hidden_distinct_rows`` (1..tokens) and num_reqs seq_lens; with seed reuse (``body.seed.reuse``,
    else the declaration) every draft_decode step carries ``seed_distinct_rows`` (1..num_reqs) and
    ``seed_rows_with_pad`` (0..num_reqs), no extend step does, and without reuse no step does; ``body.observed``
    extend / decode step counts == the steps recorded here. Missing or impossible evidence is a problem.
    MKDRAFT5-1: every step's ``seq_lens`` == ``mt_cases.draft_seq_lens`` of its ``positions`` under the phase's rule of
    ``body.seq_lens_semantics`` (a draft_decode step's ``chain_step`` for chain_base); no readable rule: refused."""
    d = (M.mt_of(meta) or {}).get("draft") or {}
    q, phases = d.get("q_per_req"), set(M.phases_of(meta))
    b = body if isinstance(body, dict) else {}
    fs = b.get("seed") if isinstance(b.get("seed"), dict) else {}
    reuse = fs.get("reuse") if isinstance(fs.get("reuse"), bool) else bool((d.get("seed") or {}).get("reuse"))
    try:                        # MKDRAFT5-1: every step's seq_lens against its positions under the declared rule
        rules, why = M.draft_seq_lens_rules(b.get("seq_lens_semantics")), ""
    except (M.CaseError, AttributeError) as exc:
        rules, why = None, str(exc)
    out, seen, count = [], set(), {M.DRAFT_EXTEND: 0, M.DRAFT_DECODE: 0}
    for s in (steps or {}).get("steps") or []:
        ph = s.get("phase")
        if ph not in M.DRAFT_PHASES:
            out.append(f"facts/steps.json: step {s.get('index')} phase {ph!r} in a drafter task (draft phases only)")
            continue
        seen.add(ph)
        count[ph] += 1
        r, sq, tok = (int(s.get(k) or 0) for k in ("num_reqs", "q_per_req", "tokens"))
        want = q if ph == M.DRAFT_EXTEND else 1
        if r < 1 or sq != want or tok != r * sq or int(s.get("width") or 0) != r:
            out.append(f"facts/steps.json: {ph} step {s.get('index')} ({s.get('case')}): width {s.get('width')}, "
                       f"num_reqs {r} x q_per_req {sq} != tokens {tok} (q_per_req {want})")
        out += _draft_step_evidence_problems(s, ph, r, tok, reuse, M)
        if rules is not None:
            out += _draft_step_seq_lens_problems(s, ph, r, tok, rules[ph], d.get("chain"), M)
    if rules is not None and rules.get(M.DRAFT_DECODE) == M.CHAIN_BASE:
        out += _draft_chain_layout_problems((steps or {}).get("steps") or [], d.get("chain"), M)
    if rules is None and count[M.DRAFT_EXTEND] + count[M.DRAFT_DECODE]:
        out.append(f"facts/steps.json: the draft steps' seq_lens cannot be checked against their positions: "
                   f"facts/{DRAFT_FACT}.json seq_lens_semantics {b.get('seq_lens_semantics')!r} ({why})")
    miss = sorted(phases & set(M.DRAFT_PHASES) - seen)
    if miss:
        out.append(f"facts/steps.json: no captured step of the declared draft phase(s) {miss}")
    ob = b.get(DRAFT_OBSERVED) if isinstance(b.get(DRAFT_OBSERVED), dict) else None
    if ob is not None:
        for ph, k in ((M.DRAFT_EXTEND, "extend_steps"), (M.DRAFT_DECODE, "decode_steps")):
            if ob.get(k) != count[ph]:
                out.append(f"facts/steps.json: {count[ph]} {ph} step(s) != facts/draft.json {DRAFT_OBSERVED}.{k} "
                           f"{ob.get(k)!r} (the evidence is not from the capture the facts were observed on)")
    return out


# new: MKDRAFT3 G3
def _draft_step_evidence_problems(s, ph, r, tok, reuse, M):
    pre = f"facts/steps.json: {ph} step {s.get('index')} ({s.get('case')})"
    out = []
    hd = s.get(DRAFT_HIDDEN_EVIDENCE)
    if not _is_int(hd):
        out.append(f"{pre}: no {DRAFT_HIDDEN_EVIDENCE} (the capture records the distinct rows of the h it handed over)")
    elif not 1 <= hd <= max(tok, 1):
        out.append(f"{pre}: {DRAFT_HIDDEN_EVIDENCE} {hd} outside 1..tokens {tok}")
    sl = s.get("seq_lens")
    if not isinstance(sl, list) or len(sl) != r or not all(_is_int(x) and x >= 1 for x in sl):
        out.append(f"{pre}: seq_lens {str(sl)[:60]} are not num_reqs {r} positive lengths")
    has = [k for k in DRAFT_SEED_EVIDENCE if k in s]
    if reuse and ph == M.DRAFT_DECODE:
        for k, lo in zip(DRAFT_SEED_EVIDENCE, (1, 0)):
            v = s.get(k)
            if not _is_int(v):
                out.append(f"{pre}: no {k} (seed reuse: the capture records the seed rows the step consumed)")
            elif not lo <= v <= r:
                out.append(f"{pre}: {k} {v} outside {lo}..num_reqs {r}")
    elif has:
        why = "a draft_extend step consumes no seed" if reuse else "facts/draft.json seed.reuse is false"
        out.append(f"{pre}: seed evidence {has} but {why}")
    return out


# new: MKDRAFT5-5 (review MINOR-1)
def _draft_chain_layout_problems(steps, chain, M):
    """chain_base rests on each draft_decode step's recorded chain_step: per case, in order, the steps must follow the
    plan's cycle layout -- the case's first step is chain step 1; a step is either the next chain step of its cycle,
    with the SAME seq_lens (chain_base: P_r + a_r is constant along a cycle), or chain step 1 of a new cycle, which
    may start only after the previous cycle ran its whole chain."""
    out, prev = [], {}
    for s in steps:
        if not isinstance(s, dict) or s.get("phase") != M.DRAFT_DECODE:
            continue
        case, j, sl = s.get("case"), s.get("chain_step"), s.get("seq_lens")
        pre = f"facts/steps.json: draft_decode step {s.get('index')} ({case})"
        p = prev.get(case)
        if not _is_int(j):
            continue                    # refused by the per-step check (chain_step required for chain_base)
        if p is None:
            if j != 1:
                out.append(f"{pre}: the case's first chain step is {j}, not 1 (each cycle's chain is recorded from step "
                           "1)")
        elif j == p[0] + 1:
            if sl != p[1]:
                out.append(f"{pre}: seq_lens {str(sl)[:40]} != {str(p[1])[:40]} of chain step {p[0]}: chain_base "
                           "seq_lens must stay along its cycle")
        elif j == 1:
            if not (_is_int(chain) and p[0] == chain):
                out.append(f"{pre}: a new cycle (chain step 1) after chain step {p[0]} of chain {chain}: the previous "
                           "cycle did not run its whole chain")
        else:
            out.append(f"{pre}: chain step {j} after chain step {p[0]} (neither the next step of the cycle nor a new "
                       "cycle)")
        prev[case] = (j, sl)
    return out


# new: MKDRAFT5-1 (MKDRAFT4-4)
def _draft_step_seq_lens_problems(s, ph, r, tok, rule, chain, M):
    """One recorded draft step: ``positions`` (tokens ints, a draft_extend's request rows consecutive: the extend rows
    rule), ``chain_step`` (draft_extend 0, draft_decode 1..chain; required for chain_base) and ``seq_lens`` ==
    ``mt_cases.draft_seq_lens(phase, rule, positions, num_reqs, chain_step)``."""
    pre = f"facts/steps.json: {ph} step {s.get('index')} ({s.get('case')})"
    pos = s.get("positions")
    if not isinstance(pos, list) or len(pos) != tok or tok < 1 or not all(_is_int(x) and x >= 0 for x in pos):
        return [f"{pre}: positions {str(pos)[:60]} are not tokens {tok} positions (the capture records them; seq_lens "
                "are checked against them)"]
    out = []
    if r >= 1 and tok % r == 0:
        q = tok // r
        if any(pos[i * q + k] != pos[i * q] + k for i in range(r) for k in range(q)):
            out.append(f"{pre}: positions {pos[:8]} are not consecutive per request (extend rows rule)")
    j = s.get("chain_step")
    has_j = "chain_step" in s
    if has_j or (ph == M.DRAFT_DECODE and rule == M.CHAIN_BASE):
        lo, hi = (0, 0) if ph == M.DRAFT_EXTEND else (1, chain if _is_int(chain) else -1)
        if not _is_int(j) or not lo <= j <= hi:
            return out + [f"{pre}: chain_step {j!r} (a {ph} step: {lo}..{hi}; the capture records each step's index "
                          f"in its chain{', needed by ' + M.CHAIN_BASE if rule == M.CHAIN_BASE else ''})"]
    try:
        want = M.draft_seq_lens(ph, rule, pos, r, j if has_j else None)
    except M.CaseError as exc:
        return out + [f"{pre}: seq_lens not derivable from positions ({exc})"]
    if s.get("seq_lens") != want:
        out.append(f"{pre}: seq_lens {str(s.get('seq_lens'))[:60]} != {rule} {want[:8]} of positions {pos[:8]}")
    return out


# new: MKDRAFT-3 (DRAFTER_DESIGN 6 informativeness; fail closed: an unmet / unevaluable condition refuses the freeze)
def draft_informativeness_problems(task, meta, fam, iface=None):
    """A drafter task's family ``informativeness`` evaluated on the capture (``family.family_env``: facts.draft,
    facts/steps.json evidence, task.phases): every entry whose ``at`` names capture / verify must hold; the family
    must declare each of ``DRAFT_INFORMATIVENESS`` and none of them record_only. [] for a target task."""
    if not isinstance((meta or {}).get("mt"), dict) or not meta["mt"]:
        return []                       # no MT declaration: nothing loaded, nothing judged (target tasks unchanged)
    M = _mt()
    if M is None or not is_draft_task(meta, M):
        return []
    pre = "draft informativeness"
    if not isinstance(fam, dict):
        return [f"{pre}: no loaded family: a drafter task's informativeness conditions cannot be evaluated"]
    rows = [r for r in (fam.get("informativeness") or []) if isinstance(r, dict)]
    ids = {r.get("id"): r for r in rows}
    out = []
    for i in DRAFT_INFORMATIVENESS:
        if i not in ids:
            out.append(f"{pre}: the family declares no {i!r} (a drafter family must: DRAFTER_DESIGN 6)")
        elif ids[i].get("record_only"):
            out.append(f"{pre}: {i!r} is record_only in the family (a drafter condition always decides)")
    F_ = _family()
    if iface is None:
        iface = _json_file(os.path.join(task, "run", "layer_iface.json")) or {}
    env = F_.family_env(task, meta, fam, iface, cfg=F_.load_cfg(task, meta))
    for r in rows:
        if r.get("record_only") and r.get("id") not in DRAFT_INFORMATIVENESS:
            continue
        if not set(r.get("at") or []) & set(DRAFT_INFORMATIVENESS_AT):
            continue
        try:
            ok = F_._truthy(F_.eval_expr(r.get("require"), env))
        except Exception as exc:  # noqa: BLE001  (fail closed: an unevaluable condition does not hold)
            out.append(f"{pre}: {r.get('id')}: {r.get('require')!r} cannot be evaluated ({type(exc).__name__}: {exc})")
            continue
        if not ok:
            out.append(f"{pre}: {r.get('id')}: {r.get('require')!r} does not hold on the capture"
                       + (f" ({r['hint']})" if r.get("hint") else "") + ": a control could pass without the "
                       "behaviour it tests; freeze cases that make it hold")
    return out


# from: kernel_workflow/layer/scripts/ut_manifest.py:is_decode:100 @044c6464 cut: docstring, DECODE inlined rename: is_decode->_is_decode
def _is_decode(value):
    return value in (None, "", "decode")


# from: kernel_workflow/layer/scripts/ut_manifest.py:problems:681 @044c6464 cut: docstring; constants from CONSTANTS.json (MIN_STEPS, EAGER_PER_SIG, SLACK, BUCKET_RULE); MT model via _mt() (fail closed) rename: problems->ut_manifest_problems
def ut_manifest_problems(manifest, meta=None):
    out = []
    m = manifest or {}
    if m.get("schema") != UM_SCHEMA:
        out.append(f"schema {m.get('schema')!r} != {UM_SCHEMA!r}")
    cases = m.get("layer_cases") or []
    if not cases:
        out.append("no layer_cases")
    sigs = [c.get("sig") for c in cases]
    if len(set(sigs)) != len(sigs):
        out.append("duplicate case sigs")
    seeds = [s for c in cases for s in c.get("seeds") or []]
    if len(set(seeds)) != len(seeds):
        out.append("a seed is used by two cases")
    meta = meta or {}
    M = None
    if meta.get("mt") is not None or meta.get("layer_harness"):
        M = _mt()
        if M is None and meta.get("mt") is not None:
            return out + [MT_MISSING]
    mt_task = bool(M is not None and M.is_mt(meta))
    phases = list(M.phases_of(meta)) if mt_task else ["decode"]
    for c in cases:
        mt_keys = [k for k in MT_CASE_KEYS if k in c]
        if mt_task and (mt_keys or not _is_decode(c.get("regime"))):
            for k in ("sig", "regime", "width") + MT_CASE_KEYS + ("steps", "seeds", "roles"):
                if c.get(k) in (None, [], ""):
                    out.append(f"case {c.get('sig')}: no {k}")
            out += M.case_problems(c)
            ph = M.phase_of(c.get("regime"))
            if ph in M.PHASES and ph not in phases:
                out.append(f"case {c.get('sig')}: phase {ph!r} is not one of the task's phases {phases} (meta.mt.phases)")
            elif ph == M.VERIFY:
                vq = ((M.mt_of(meta) or {}).get("verify") or {}).get("q_per_req")
                if vq is None:
                    out.append(f"case {c.get('sig')}: a verify case but meta.mt declares no verify grid")
                elif c.get("q_per_req") != vq:
                    out.append(f"case {c.get('sig')}: q_per_req {c.get('q_per_req')!r} != meta.mt.verify.q_per_req "
                               f"{vq} (one static Q per task)")
        else:
            for k in ("sig", "regime", "width", "ctx", "steps", "seeds", "roles"):
                if c.get(k) in (None, [], ""):
                    out.append(f"case {c.get('sig')}: no {k}")
            if c.get("regime") not in (None, "decode"):
                out.append(f"case {c.get('sig')}: regime {c.get('regime')!r} (only decode is generated)")
            if mt_keys:
                out.append(f"case {c.get('sig')}: an MT case ({', '.join(mt_keys)}) but the task declares no MT "
                           "harness (meta.mt): refused (the frozen generators build uniform decode cases only)")
            elif mt_task and "decode" not in phases:
                out.append(f"case {c.get('sig')}: a decode case but the task's phases are {phases} (meta.mt.phases)")
        if int(c.get("steps") or 0) < 1:
            out.append(f"case {c.get('sig')}: steps < 1")
    deploy = [c for c in cases if "timing" in (c.get("roles") or [])]
    if deploy and all(int(c.get("steps") or 0) < MIN_STEPS for c in deploy):
        out.append(f"no deployment case runs {MIN_STEPS}+ consecutive steps (the sequence check needs them)")
    scalar = [c for c in deploy if c.get("ctx") not in (None, "")
              and (not mt_task or (_is_decode(c.get("regime")) and not any(k in c for k in MT_CASE_KEYS)))]

    def uniform_missing(w, b):
        ok = [c for c in scalar if int(c.get("width") or 0) == w
              and b <= int(c["ctx"]) + 1 <= int(b * BUCKET_REL) + BUCKET_ABS
              and abs(int(c["ctx"]) - b) <= SLACK and int(c.get("steps") or 0) >= EAGER_PER_SIG]
        return None if ok else (f"no deployment case at width {w}, context bucket {b} (needs ctx within {SLACK} of "
                                f"{b} and {EAGER_PER_SIG}+ steps)")

    if mt_task and M.mt_of(meta) is not None:
        try:
            grid = M.deploy_grid(meta)
        except (M.CaseError, KeyError, TypeError, ValueError) as exc:
            out.append(f"meta.mt: {exc}")
            grid = []
        shapes = []
        for c in deploy:
            if any(k in c for k in MT_CASE_KEYS) or not _is_decode(c.get("regime")):
                try:
                    shapes.append((M.case_shape(c), c))
                except M.CaseError:
                    pass
        for e in grid:
            if e["phase"] == "decode" and not e["mix"]:
                miss = uniform_missing(int(e["T"]), int(e["ctx"]))
                if miss:
                    out.append(miss)
                continue
            ok = [c for sh, c in shapes if (sh["phase"], sh["R"], sh["Q"], sh["ctx_list"])
                  == (e["phase"], e["R"], e["Q"], e["ctx_list"]) and int(c.get("steps") or 0) >= EAGER_PER_SIG]
            if not ok:
                out.append(f"no deployment case for {e['sig']} (phase {e['phase']}, {e['R']} requests x {e['Q']} "
                           f"tokens, contexts {e['ctx_list']}; needs an MT timing case of that shape and "
                           f"{EAGER_PER_SIG}+ steps)")
    else:
        for w in [int(x) for x in meta.get("widths") or []]:
            for b in [int(x) for x in meta.get("context_buckets") or []]:
                miss = uniform_missing(w, b)
                if miss:
                    out.append(miss)
    mr = m.get("multi_rank") or {}
    if meta.get("tp") and int(mr.get("tp") or 0) != int(meta["tp"]):
        out.append(f"multi_rank.tp {mr.get('tp')} != meta.tp {meta['tp']}")
    if m.get("input_source") != "prefix":
        out.append(f"input_source {m.get('input_source')!r}: only input_source prefix is judged")
    if m.get("weights_source") not in PREFIX_WEIGHTS:
        out.append(f"weights_source {m.get('weights_source')!r} (prefix: {' | '.join(PREFIX_WEIGHTS)})")
    tsrc = (m.get("inputs") or {}).get("tokens") or {}
    if tsrc.get("kind") not in TOKEN_KINDS:
        out.append(f"inputs.tokens.kind {tsrc.get('kind')!r} ({' | '.join(TOKEN_KINDS)})")
    if tsrc.get("kind") == "text" and tsrc.get("order", "cycle") not in TEXT_ORDERS:
        out.append(f"inputs.tokens.order {tsrc.get('order')!r} ({' | '.join(TEXT_ORDERS)})")
    if any(c.get("centered_steps") for c in cases):
        out.append("centered_steps in a prefix manifest (its inputs are the model's own, never drawn)")
    return out


# new: mkut.py API -- the S14 manifest problems of <task>/cases.json
def manifest_problems(task, meta):
    man = _json_file(os.path.join(task, "cases.json"))
    if not isinstance(man, dict):
        return [f"{os.path.join(task, 'cases.json')}: no case manifest (cases.json missing or not json)"]
    return ut_manifest_problems(man, meta)


# from: kernel_workflow/layer/scripts/prefix_live.py:check_checkpoint:224 @044c6464 cut: model dir resolved from MK_PRUNE_CACHE + pruned_name (the K recompute of prune_checkpoint.keep_for_layer is method -> J-F9), INDEX inlined
def pruned_checkpoint_problems(task, *, full=True):
    pin = _json_file(os.path.join(task, "facts", "checkpoint.json"))
    if pin is None:
        return []
    cache = os.environ.get(PRUNE_CACHE_ENV) or os.path.expanduser("~/.cache/mk_pruned")
    model_dir = os.path.join(cache, str(pin.get("pruned_name") or ""))
    if not pin.get("pruned_name") or not os.path.isdir(model_dir):
        return [f"no pruned checkpoint {model_dir} (facts/checkpoint.json pruned_name, {PRUNE_CACHE_ENV}={cache})"]
    out = []
    for what, f in (("index_sha256", PRUNE_INDEX), ("config_sha256", "config.json")):
        p = os.path.join(model_dir, f)
        if not os.path.isfile(p) or _sha(p) != pin.get(what):
            out.append(f"{f} differs from the pin")
    for f, rec in (pin.get("shards") or {}).items():
        p = os.path.join(model_dir, f)
        if not os.path.isfile(p):
            out.append(f"shard {f} missing")
        elif os.path.getsize(p) != rec.get("bytes"):
            out.append(f"shard {f}: {os.path.getsize(p)} bytes != pinned {rec.get('bytes')}")
        elif full and rec.get("sha256") and _sha(p) != rec["sha256"]:
            out.append(f"shard {f}: sha256 differs from the pin")
    return out


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_lite_static:2933 @044c6464 cut: sgl_dsv4 static, prefix_live / prefix_live_sglang vendoring + VERSION / identity (method: the hook builds the reference -> U-L1 + integrity pins), _pruned_model_static -> pruned_checkpoint_problems; manifest = cases.json; + meta.phases consistency (new)
def check_lite_static(task, meta, rep, need_kv=True):
    dumps = sorted(os.path.relpath(os.path.join(r, f), task) for r, _, fs in os.walk(os.path.join(task, "reference_io"))
                   for f in fs if f.endswith(".pt"))
    if dumps:
        rep.err(f"UT-lite task holds an activation dump {dumps[:4]}: a lite reference is generated, never captured")
    for p in facts_check(task, meta):
        rep.err(f"UT-lite facts: {p}")
    man = _json_file(os.path.join(task, "cases.json"))
    if not isinstance(man, dict):
        rep.err("UT-lite: cases.json missing or not json (the case manifest)")
        return
    for p in ut_manifest_problems(man, meta):
        rep.err(f"UT-lite manifest: {p}")
    gate, rep.gate = rep.gate, "S14m"
    check_mt_static(task, meta, man, rep)
    rep.gate = gate
    sgen = (man.get("generator") or {}).get("synth_ref")
    if sgen is not None:
        try:
            have = _runtime(task, "synth_ref").GENERATOR_VERSION
        except Exception as exc:  # noqa: BLE001
            have = f"<mk_ut/synth_ref.py does not load: {type(exc).__name__}: {exc}>"
        if str(sgen) != str(have):
            rep.err(f"UT-lite manifest was written for synth_ref version {sgen}, the vendored one is {have}")
    if str(man.get("input_source") or "capture") != "prefix":
        rep.err(f"UT-lite manifest input_source {man.get('input_source') or 'capture'!r}: only prefix is supported")
    else:
        wdumps = sorted(os.path.relpath(os.path.join(r, f), task) for r, _, fs in
                        os.walk(os.path.join(task, "layer_weights")) for f in fs if f.endswith(".pt"))
        if man.get("weights_source") == "checkpoint" and wdumps:
            rep.err(f"weights_source checkpoint but the task holds a weight dump {wdumps[:4]}: real weights are read "
                    "from the checkpoint only, never stored")
        if man.get("weights_source") == "checkpoint":
            ck = _json_file(os.path.join(task, "facts", "checkpoint.json"))
            if not ck:
                rep.err("weights_source checkpoint without facts/checkpoint.json (the pruned checkpoint's pin)")
            else:
                bad = pruned_checkpoint_problems(task, full=True)
                for b in bad:
                    rep.err(f"pruned checkpoint vs facts/checkpoint.json: {b}")
                rep.info["checkpoint"] = {"pruned": ck.get("pruned_name"), "shards": len(ck.get("shards") or {}),
                                          "verified_sha256": not bad}
    if man.get("weights_source", "real") == "real" and not os.path.isdir(os.path.join(task, "layer_weights")):
        rep.err("UT-lite manifest says weights_source real but layer_weights/ is absent")
    if not need_kv and _need_kv(task):
        rep.err("need_kv False on a layer whose facts record KV caches: the KV write must be tested")
    M = _mt() if isinstance(meta.get("mt"), dict) and meta.get("mt") else None
    want = list(M.phases_of(meta)) if M is not None else (["decode"] if meta.get("mt") is None else None)
    if want is not None and sorted(meta.get("phases") or []) != sorted(want):     # new: S14 MT phase consistency
        rep.err(f"UT-lite: meta.phases {meta.get('phases')} != the phases the cases build {want} (meta.mt.phases)")
    rep.info["ut_lite"] = {"manifest_cases": [c.get("sig") for c in man.get("layer_cases") or []],
                           "weights_source": man.get("weights_source"), "input_source": man.get("input_source"),
                           "facts": sorted(f[:-5] for f in os.listdir(os.path.join(task, "facts"))
                                           if f.endswith(".json")) if os.path.isdir(os.path.join(task, "facts")) else []}


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_mt_static:3392 @044c6464 cut: MT harness / generator vendoring, cases.py loads an MT harness, layer_harness name (method files: integrity pins + generator.mt identity), sgl_dsv4 harness; mt_cases.files_for held-file detection
def check_mt_static(task, meta, man, rep):
    m = meta or {}
    cases = [c for c in (man or {}).get("layer_cases") or [] if isinstance(c, dict)]
    gen_mt = ((man or {}).get("generator") or {}).get("mt")
    mt_cases_ = [c.get("sig") for c in cases if any(k in c for k in MT_CASE_KEYS)
                 or c.get("regime") not in (None, "", "decode")]
    if m.get("mt") is None and not mt_cases_ and not gen_mt:
        return
    M = _mt()
    if M is None:
        rep.err(MT_MISSING)
        return
    for p in M.meta_problems(m):
        rep.err(f"MT: {p}")
    declared = M.mt_of(m) is not None
    if (mt_cases_ or gen_mt) and not declared:
        rep.err(f"MT: the manifest has MT cases {mt_cases_[:4]} / generator.mt but the meta declares no MT "
                "(meta.mt): the frozen harness would build them as uniform decode cases")
    if not declared:
        return
    if not gen_mt:
        rep.err("MT: cases.json has no generator.mt (the reference cache key must name the MT files)")
    for p in M.identity_problems(task, man):
        rep.err(f"MT manifest: {p}")
    try:
        grid = [e["sig"] for e in M.deploy_grid(m)]
    except (M.CaseError, KeyError, TypeError, ValueError):
        grid = []
    rep.info["mt"] = {"phases": M.phases_of(m), "cases": grid, "files": sorted((gen_mt or {}).get("files") or {})}


# from: kernel_workflow/layer/scripts/topk_out.py:declared:74 @044c6464 cut: docstring rename: declared->topk_declared
def topk_declared(meta):
    d = ((meta or {}).get("compare") or {}).get("topk_out")
    return d if isinstance(d, dict) and d else None


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_topk_out:3548 @044c6464 cut: top-k harness load in cases.py + generator.sglang_topk file identity (method); + family compare.topk_out requires the declaration (new)
def check_topk_out(task, meta, fam, rep):
    decl = topk_declared(meta)
    if _fam_get(fam, "compare", "topk_out") is True and not decl:     # "when_output_present": R5 both directions
        rep.err("returned top-k: the family declares compare.topk_out but meta.compare.topk_out is absent")
    if not decl:
        return
    if decl.get("form") != TOPK_FORM or decl.get("rule") != TOPK_RULE:
        rep.err(f"meta.compare.topk_out form/rule {decl.get('form')!r}/{decl.get('rule')!r} != "
                f"{TOPK_FORM!r}/{TOPK_RULE!r}")
    fact = _json_file(os.path.join(task, "facts", f"{TOPK_FACT}.json"))
    _, warns = topk_facts_problems(fact, decl)
    for w in warns:
        rep.warn(f"returned top-k: {w}")
    if not isinstance((decl.get("consumer") or {}).get("layers"), list):
        rep.err("meta.compare.topk_out.consumer.layers is unresolved: the layers that read this top-k as "
                f"{TOPK_CONSUMER_ARG} must be named")
    specs = _json_file(os.path.join(task, "controls", "controls.json")) or {}
    if TOPK_REQUIRED_CONTROL not in specs:
        rep.err(f"returned top-k: controls/controls.json lacks {TOPK_REQUIRED_CONTROL} (a corrupted returned top-k "
                "must be shown to fail)")
    rep.info["topk_out"] = {"width": decl.get("width"), "consumers": (decl.get("consumer") or {}).get("layers"),
                            "facts": bool(fact)}


# from: kernel_workflow/layer/scripts/topk_out.py:facts_problems:419 @044c6464 rename: facts_problems->topk_facts_problems cut: docstring
def topk_facts_problems(fact, decl):
    if not isinstance(fact, dict):
        return ["facts/topk_out.json missing (the layer returns its own top-k)"], []
    errs, warns = [], []
    if fact.get("declaration") != decl:
        errs.append("facts/topk_out.json declaration != meta.compare.topk_out")
    for r, ps in sorted((fact.get("problems") or {}).items()):
        errs += [f"rank {r}: {p}" for p in ps or []]
    if fact.get("cross_rank_equal") is False:
        warns.append("the ranks recorded different returned top-k positions (TP ranks run the same indexer)")
    return errs, warns


# ---------------------------------------------------------------------------------------------------------------
# P1 preflight record
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/freeze_preflight.py:_fin:396 @044c6464
def _fin(x):
    return round(x, 6) if isinstance(x, (int, float)) and math.isfinite(x) else (None if x is None else str(x))


# from: kernel_workflow/layer/scripts/freeze_preflight.py:verdict:400 @044c6464 cut: payload / hint (only (ok, problems) are judged); bars from CONSTANTS.json
def preflight_verdict(rows, tol, amplify=PREFLIGHT_AMPLIFY, noise_fraction=PREFLIGHT_NOISE_FRACTION):
    tol = float(tol)
    bar = tol * noise_fraction
    problems = []
    for r in rows:
        at = f"rank {r.get('rank', 0)} step {r.get('step')}"
        if r.get("structural"):
            problems.append(f"{at}: {r['structural']}")
        elif r.get("inputs_identical"):
            if not r["out_max"] <= bar:
                problems.append(f"{at}: byte-identical inputs, outputs differ by max_rel_err {_fin(r['out_max'])} > "
                                f"tol/10 {bar:g} (two native processes: the smoke's BASELINE_NOISE bar, tol {tol})")
        else:
            lim = max(tol, amplify * r["in_nrm"])
            in_max = r.get("in_max") or 0.0
            lim_max = max(tol, amplify * in_max)
            if not in_max <= PREFLIGHT_INPUT_MAX_BAR:
                problems.append(f"{at}: the prefix layers' outputs (this layer's inputs) differ run to run by "
                                f"max_rel_err {_fin(in_max)} > {PREFLIGHT_INPUT_MAX_BAR:g}: the native model is "
                                "nondeterministic in this regime")
            elif not r["out_nrm"] <= lim:
                problems.append(f"{at}: inputs differ by {_fin(r['in_nrm'])} (norm), outputs by {_fin(r['out_nrm'])} > "
                                f"max(tol, {amplify:g} x inputs) = {_fin(lim)}")
            elif not r["out_max"] <= lim_max:
                problems.append(f"{at}: inputs differ by max_rel_err {_fin(in_max)}, outputs by max_rel_err "
                                f"{_fin(r['out_max'])} > max(tol, {amplify:g} x inputs) = {_fin(lim_max)}")
    return not problems, problems


# new: P1 -- facts/capture_summary.json.preflight: {ok, [rows, tol]} or {deferred|skipped: reason}
def check_preflight_record(task, meta, rep):
    cs = _json_file(os.path.join(task, "facts", "capture_summary.json"))
    pf = cs.get("preflight") if isinstance(cs, dict) else None
    if not isinstance(pf, dict):
        rep.err("facts/capture_summary.json: no preflight record (run layer/tools/preflight.py in your capture step and record its result, or a {skipped: reason})")
        return
    rep.info["preflight"] = {k: pf.get(k) for k in ("ok", "deferred", "skipped", "check") if k in pf}
    if pf.get("ok") is True:
        if isinstance(pf.get("rows"), list):
            try:
                ok, probs = preflight_verdict(pf["rows"], pf.get("tol") if pf.get("tol") is not None else _tol(meta))
            except (KeyError, TypeError, ValueError) as exc:
                ok, probs = False, [f"rows unreadable: {exc}"]
            if not ok:
                rep.err(f"preflight recorded ok but its rows fail the rule: {probs[:3]}")
        return
    why = [pf.get(k) for k in ("deferred", "skipped") if isinstance(pf.get(k), str) and pf.get(k).strip()]
    if pf.get("ok") is False or not why:
        rep.err(f"preflight record {json.dumps(pf)[:300]}: not ok and no deferred / skipped reason")


# ---------------------------------------------------------------------------------------------------------------
# static gate order
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/verify_freeze.py:run_static:3142 @044c6464 cut: lm_form, sgl_fix / vllm_stk / sgl_lin / sgl_c0 / sgl_mhc / vllm_tv / tv2 / guard_record / mk_overlay static, check_cases_source (-> S13h), quant_scheme_guard / forward_exc_guard / prefix_topk / timing_align / layer_guards (method or retired), framework_src / check_fw / candidate args; + S1f, S11r, S11c, S11t, S13h, J-F static, P1 (judge_specs 8.1 order)
def run_static(task, meta, rep, graph, need_kv=True):
    rep.gate = "S1"
    check_vendored(task, meta, rep)
    rep.gate = "S1f"
    fam = check_family_pin(task, meta, rep)
    rep.gate = "S11"
    check_meta(task, meta, rep)
    rep.gate = "S11r"
    check_regime_records(task, meta, rep)
    rep.gate = "S11c"
    check_control_strengths(task, meta, rep)
    rep.gate = "S11t"
    check_tie_rel(task, meta, rep)
    rep.gate = "S12"
    check_framework(meta, rep)
    rep.gate = "S13h"
    check_hooks(task, meta, fam, rep)
    check_state_guard(task, meta, fam, rep)
    rep.gate = "S14"
    check_lite_static(task, meta, rep, need_kv=need_kv)
    check_topk_out(task, meta, fam, rep)
    for p in draft_informativeness_problems(task, meta, fam):     # MKDRAFT-3: [] unless meta.mt.schema mk.mt/2
        rep.err(p)
    rep.gate = "S15"
    _controls().check_task_controls(task, meta, rep, graph)
    if fam is not None:
        iface = _json_file(os.path.join(task, "run", "layer_iface.json")) or {}
        for p in _family().static_family_problems(task, meta, fam, iface):
            m = re.search(r"\b(J-F\d+[a-z]?)\b", str(p))
            rep.gate = m.group(1) if m else "J-F"
            rep.err(p)
    rep.gate = "P1"
    check_preflight_record(task, meta, rep)
    rep.gate = None


# ---------------------------------------------------------------------------------------------------------------
# R4 reference structure: record helpers (OLD layer_capture), index sets, verify steps, KV entries
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/layer_capture.py:kv_entries:1424 @044c6464
def kv_entries(extra):
    """The per-cache records of a step's ``extra``, for both formats: ``kv_caches`` (several caches), or
    the legacy flat record as one entry (``tokens_per_entry`` 1, ``entries_per_block`` = ``block_size``,
    ``key`` = ``layer_name``); [] when the step recorded no cache (e.g. only ``_error``)."""
    if not isinstance(extra, dict):
        return []
    if isinstance(extra.get("kv_caches"), list):
        return list(extra["kv_caches"])
    if "kv_window" not in extra and "block_size" not in extra:
        return []
    e = dict(extra)
    e.setdefault("key", extra.get("layer_name"))
    e.setdefault("path", extra.get("attn_module"))
    e.update(tokens_per_entry=1, entries_per_block=extra.get("block_size"), seq_lens_source="own",
             legacy=True)
    return [e]


# from: kernel_workflow/layer/scripts/layer_capture.py:step_seq_lens:1442 @044c6464
def step_seq_lens(extra):
    """The step's seq_lens for both formats (legacy: the cache's own; several caches: the step's)."""
    return extra.get("seq_lens") if isinstance(extra, dict) else None


# from: kernel_workflow/layer/scripts/layer_capture.py:is_multi_cache:1447 @044c6464
def is_multi_cache(extra):
    return isinstance(extra, dict) and isinstance(extra.get("kv_caches"), list)


# from: kernel_workflow/layer/scripts/layer_capture.py:has_pages:1451 @044c6464
def has_pages(entry):
    """True when a cache record holds at least one non-empty recorded page tensor."""
    for pg in (entry or {}).get("kv_window") or []:
        p = pg.get("pages") if isinstance(pg, dict) else None
        if len(getattr(p, "shape", ())) and p.numel():
            return True
    return False


INDEX_SET_RULE = "sorted_rows_negative_last"


# from: kernel_workflow/layer/scripts/layer_capture.py:canonical_index_rows_:322 @044c6464 cut: docstring
def canonical_index_rows_(buf, n):
    import torch
    n = min(int(n), int(buf.shape[0]))
    if n <= 0:
        return buf
    rows = buf[:n]
    big = torch.iinfo(rows.dtype).max
    s = torch.where(rows < 0, big, rows).sort(dim=-1).values
    rows.copy_(torch.where(s == big, -1, s))
    return buf


# from: kernel_workflow/layer/scripts/layer_capture.py:index_rows_set_like:338 @044c6464 cut: docstring
def index_rows_set_like(rows):
    import torch
    if rows.numel() == 0:
        return True
    big = torch.iinfo(rows.dtype).max
    neg = rows < 0
    if bool((neg & (rows != -1)).any()) or bool((rows == big).any()):
        return False
    s = torch.where(neg, big, rows).sort(dim=-1).values
    return not bool(((s[..., 1:] == s[..., :-1]) & (s[..., 1:] != big)).any())


# from: kernel_workflow/layer/scripts/layer_capture.py:torch_equal:567 @044c6464
def torch_equal(a, b):
    import torch
    return a.shape == b.shape and torch.equal(a, b)


# from: kernel_workflow/layer/scripts/layer_capture.py:_index_set_steps:572 @044c6464
def _index_set_steps(x):
    if isinstance(x, dict):
        return x.get("steps") or []
    return list(x or [])


# from: kernel_workflow/layer/scripts/layer_capture.py:index_set_evidence:578 @044c6464 cut: docstring
def index_set_evidence(steps_or_ref):
    out = []
    for i, s in enumerate(_index_set_steps(steps_or_ref)):
        ev = (s.get("extra") or {}).get("index_sets") if isinstance(s, dict) else None
        if isinstance(ev, dict):
            out.append((i, ev))
    return out


# from: kernel_workflow/layer/scripts/layer_capture.py:index_set_declaration:588 @044c6464 cut: docstring
def index_set_declaration(steps_or_ref):
    acc = {}
    for _, ev in index_set_evidence(steps_or_ref):
        for name, e in ev.items():
            if not isinstance(e, dict):
                continue
            a = acc.setdefault(name, {"writers": set(), "ok": True, "width": e.get("width")})
            if e.get("written"):
                a["writers"].update(h for h in e.get("holders") or [] if h)
                if e.get("set_like") is not True:
                    a["ok"] = False
    return {name: {"rule": INDEX_SET_RULE, "writers": sorted(a["writers"]), "width": a["width"]}
            for name, a in sorted(acc.items()) if a["ok"] and a["writers"]}


# from: kernel_workflow/layer/scripts/layer_capture.py:_index_ids_problem:607 @044c6464 cut: docstring
def _index_ids_problem(e):
    import torch
    ids = e.get("ids")
    if ids is None or not torch.is_tensor(ids):
        return None
    if not (e.get("written") and e.get("set_like") is True):
        return "present although the buffer was not written as an index set"
    if list(ids.shape) != [e.get("rows"), e.get("width")]:
        return f"shape {list(ids.shape)} != [rows, width] {[e.get('rows'), e.get('width')]}"
    if not index_rows_set_like(ids) or not bool(torch_equal(canonical_index_rows_(ids.clone(), ids.shape[0]), ids)):
        return "not in the canonical set form (sorted, -1 last)"
    return None


# from: kernel_workflow/layer/scripts/layer_capture.py:index_set_problems:634 @044c6464 cut: docstring
def index_set_problems(refs):
    errors, notes, decls = [], [], []
    for r, ref in enumerate(refs):
        steps = _index_set_steps(ref)
        ev = index_set_evidence(steps)
        decl = index_set_declaration(steps)
        decls.append(decl)
        if not ev:
            continue
        if len(ev) != len(steps):
            have = {i for i, _ in ev}
            errors.append(f"rank{r}: index-set evidence in steps {sorted(have)} but not in "
                          f"{[i for i in range(len(steps)) if i not in have]}")
        names0 = sorted(ev[0][1])
        for i, e in ev:
            if sorted(e) != names0:
                errors.append(f"rank{r} step {i}: index-set buffers {sorted(e)} != step {ev[0][0]}'s {names0}")
        for name in names0:
            canon_steps = [i for i, e in ev if (e.get(name) or {}).get("written")
                           and (e.get(name) or {}).get("set_like") is True]
            for i, e in ev:
                x = e.get(name) or {}
                if x.get("written") and x.get("set_like") is not True:
                    notes.append(f"rank{r} step {i}: buffer {name!r} written by {x.get('holders')} is not an "
                                 "index set (duplicate or non -1 negative entries): left in captured order")
                if x.get("unattributed"):
                    notes.append(f"rank{r} step {i}: buffer {name!r} written outside every module holding it "
                                 "(no hookable writer for that write)")
                bad = _index_ids_problem(x)
                if bad:
                    errors.append(f"rank{r} step {i}: buffer {name!r} recorded ids {bad}")
            if canon_steps and name not in decl:
                errors.append(f"rank{r}: buffer {name!r} canonicalised as an index set in steps {canon_steps} "
                              "but not declared (written but not set-like in another step): the replay would "
                              "not canonicalise it")
    for r, d in enumerate(decls[1:], 1):
        if d != decls[0]:
            errors.append(f"rank{r}: index-set declaration {d} != rank0's {decls[0]}")
    return errors, notes, (decls[0] if decls else {})


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_index_sets:2594 @044c6464 cut: docstring
def check_index_sets(lc, iset_steps, meta, rep):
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


# from: kernel_workflow/layer/scripts/verify_freeze.py:_stream_owed:2337 @044c6464 cut: docstring
def _stream_owed(step):
    so = step.get("stream_out") if isinstance(step, dict) else None
    return bool(so.get("owed")) if isinstance(so, dict) else False


# from: kernel_workflow/layer/scripts/verify_freeze.py:_replicated_leaves:2345 @044c6464 cut: docstring
def _replicated_leaves(owed, outs):
    return outs[1:2] if owed else outs


# from: kernel_workflow/layer/scripts/verify_freeze.py:_verify_q:2615 @044c6464 cut: docstring, _mt() may be None
def _verify_q(meta):
    if (meta or {}).get("mt") is None:
        return None
    M = _mt()
    if M is None or M.mt_of(meta) is None or M.VERIFY not in M.phases_of(meta):
        return None
    q = ((M.mt_of(meta) or {}).get("verify") or {}).get("q_per_req")
    return int(q) if q is not None else None


# from: kernel_workflow/layer/scripts/verify_freeze.py:_vals:2626 @044c6464
def _vals(x):
    return [int(v) for v in (x.reshape(-1).tolist() if hasattr(x, "reshape") else x or [])]


# from: kernel_workflow/layer/scripts/verify_freeze.py:_verify_step_problems:2630 @044c6464 cut: vllm_tv RECORD_SCHEMA / tree guard verify_record_problems (method, OPEN); the prefix_plus_q branch keyed on the framework's seq_lens semantics (facts.SEQ_LENS_SEMANTICS), not meta.vllm_tv
def _verify_step_problems(step, entry, t, q, lc, semantics=None):
    M = _mt()
    ex = step.get("extra") or {}
    v = ex.get("verify")
    if not isinstance(v, dict):
        return ["a target_verify step without extra.verify (not recorded by the MT verify recorder)"]
    out = []
    if semantics == PREFIX_PLUS_Q and v.get("seq_lens_semantics") != PREFIX_PLUS_Q:
        out.append(f"extra.verify seq_lens_semantics {v.get('seq_lens_semantics')!r} != {PREFIX_PLUS_Q!r} (the task's "
                   "framework decides, not the record)")
    Q, R = int(entry.get("Q") or 0), int(entry.get("R") or 0)
    if Q != int(q) or v.get("q_per_req") != Q or v.get("draft_token_num", Q) != Q:
        out.append(f"verify q_per_req {v.get('q_per_req')} / draft_token_num {v.get('draft_token_num')} / case Q {Q} "
                   f"!= meta.mt.verify.q_per_req {q}")
    if v.get("topk", M.VERIFY_TOPK) != M.VERIFY_TOPK:
        out.append(f"verify topk {v.get('topk')} (chain verify only)")
    try:
        lay = M.step_layout(entry.get("ctx_list") or [], Q, t)
    except (M.CaseError, TypeError, ValueError) as exc:
        return out + [f"verify case {entry.get('sig')}: {exc}"]
    T = lay["T"]
    if R != lay["R"]:
        out.append(f"verify case {entry.get('sig')}: R {R} != {lay['R']} contexts")
    if _vals(v.get("prefix_lens")) != lay["prefix"]:
        out.append(f"verify prefix_lens {_vals(v.get('prefix_lens'))[:8]} != the case's step {t} prefixes "
                   f"{lay['prefix'][:8]} (ctx + t x Q)")
    if _vals(v.get("positions")) != lay["positions"]:
        out.append(f"verify positions ({len(_vals(v.get('positions')))}) != P_r .. P_r + Q - 1 per request ({T})")
    if v.get("out_cache_loc_rows") != T:
        out.append(f"verify out_cache_loc_rows {v.get('out_cache_loc_rows')} != T {T} (R {R} x Q {Q})")
    if "positions" in ex and _vals(ex["positions"]) != lay["positions"]:
        out.append("the recorded positions are not the verify positions P_r .. P_r + Q - 1")
    if v.get("seq_lens_semantics") == "prefix_excl_q" and "seq_lens" in ex and not isinstance(ex.get("kv_caches"), list) \
            and _vals(ex["seq_lens"]) != lay["prefix"]:
        out.append(f"seq_lens {_vals(ex['seq_lens'])[:8]} != the prefixes {lay['prefix'][:8]} (SGLang verify: "
                   "seq_lens exclude the step's Q tokens)")
    for e in lc.kv_entries(ex):
        if e.get("status") == "no_cache" or not e.get("kv_window"):
            continue
        got = [int(pg.get("seq_len")) for pg in e["kv_window"] if isinstance(pg, dict)]
        if got != lay["seq_lens"]:
            out.append(f"cache {e.get('key')}: kv_window seq_lens {got[:8]} != prefix + Q {lay['seq_lens'][:8]} "
                       "(one window per request, post-write)")
    outs = [x for x in _flat(step.get("out")) if hasattr(x, "shape") and len(x.shape)]
    if outs and int(outs[0].shape[0]) != T:
        out.append(f"output rows {int(outs[0].shape[0])} != T {T} (R {R} x Q {Q})")
    if semantics == PREFIX_PLUS_Q:
        sl = lc.step_seq_lens(ex)
        if sl is not None and _vals(sl) != lay["seq_lens"]:
            out.append(f"step seq_lens {_vals(sl)[:8]} != prefix + Q {lay['seq_lens'][:8]} (prefix_plus_q)")
    return out


# from: kernel_workflow/layer/scripts/verify_freeze.py:_verify_window:2778 @044c6464
def _verify_window(w):
    return int(w) if isinstance(w, int) and not isinstance(w, bool) and w > 0 else None


# from: kernel_workflow/layer/scripts/verify_freeze.py:_verify_slot_problems:2782 @044c6464 cut: docstring, vllm_tv_guard.window_problems (tree guard, OPEN); the prefix_plus_q row rule [L - w, L) kept, keyed on the framework semantics
def _verify_slot_problems(k, sm, kws, epb, tpe, q, window=None, semantics=None):
    out = []
    raw = [int(x) for x in sm.reshape(-1).tolist()]

    def ids_of(pg):
        b = pg.get("block_ids")
        return [int(x) for x in (b.tolist() if hasattr(b, "tolist") else b or [])]

    if int(tpe or 1) != 1:
        ids = {i for pg in kws for i in ids_of(pg)}
        bad = [x for x in raw if x >= 0 and x // int(epb) not in ids]
        if bad:
            out.append(f"cache {k}: verify step: slot(s) {bad[:4]} map (slot // entries_per_block {epb}) to block(s) "
                       f"{sorted({x // int(epb) for x in bad})[:4]} outside the recorded blocks {sorted(ids)[:8]}")
        return out
    R = len(kws)
    w = _verify_window(window)
    vllm = semantics == PREFIX_PLUS_Q
    for r, pg in enumerate(kws):
        fb, L = pg.get("first_block"), pg.get("seq_len")
        if fb is None or L is None:
            continue
        P = int(L) - int(q)
        first = (max(0, int(L) - w) if vllm else max(0, P - w)) if w else 0
        want_fb, nb = first // int(epb), (int(L) - 1) // int(epb) - first // int(epb) + 1
        if int(fb) != want_fb or len(ids_of(pg)) != nb:
            out.append(f"cache {k}: verify request {r}: window first_block {fb} / {len(ids_of(pg))} block(s) != "
                       f"{want_fb} / {nb}: the step reads rows [{first}, {int(L)}) (prefix {P}, window {w}, Q {q})")
    if len(raw) != R * int(q):
        return out + [f"cache {k}: verify step: {len(raw)} written slots != {R} requests x {q} tokens"]
    for r, pg in enumerate(kws):
        mine, ids = raw[r * int(q):(r + 1) * int(q)], ids_of(pg)
        bad = [x for x in mine if x < 0 or x // int(epb) not in set(ids)]
        if bad:
            out.append(f"cache {k}: verify request {r}: slot(s) {bad[:4]} outside its window's blocks {ids[:8]} "
                       f"(seq_len {pg.get('seq_len')}): each request's {q} KV writes must land in its own window")
            continue
        fb, L = pg.get("first_block"), pg.get("seq_len")
        if fb is None or L is None:
            continue
        want = []
        for j in range(int(q)):
            p = int(L) - int(q) + j
            i = p // int(epb) - int(fb)
            want.append(ids[i] * int(epb) + p % int(epb) if 0 <= i < len(ids) else None)
        if mine != want:
            out.append(f"cache {k}: verify request {r}: written slots {mine} != the window's slots {want} of its "
                       f"positions {int(L) - int(q)}..{int(L) - 1} (kv_window seq_len {L} = prefix + {q})")
    return out


# from: kernel_workflow/layer/scripts/verify_freeze.py:_kv_entry_problems:2859 @efb9aa57 cut: docstring, vllm_tv window base / facts kv_windows (tree guard, OPEN); multi-cache rule for every cache kept; + the ring branch's record rule (OLD: vllm_tv_guard.rings_record_problems efb9aa57:1449, run by the judge through verify_record_problems) inline: rings a non-empty sorted list of distinct names, each a recorded cache, tokens_per_entry 1, no window, slots also by the recorded block_size (MKSYNC-J1)
def _kv_entry_problems(ents, multi, verify=None, semantics=None):
    out = []
    rings = (verify or {}).get("rings") if isinstance(verify, dict) else None
    ring_judged = rings is not None and (verify or {}).get("q_per_req") is not None and semantics == PREFIX_PLUS_Q
    if ring_judged:
        if not isinstance(rings, list) or not rings or not all(isinstance(r, str) for r in rings) \
                or rings != sorted(set(rings)):
            out.append(f"extra.verify.rings {rings!r:.200} is not a non-empty sorted list of distinct cache keys")
            rings = []
        missing = [r for r in rings if r not in {e.get("key") for e in ents if e.get("status") != "no_cache"}]
        if missing:
            out.append(f"extra.verify.rings: {missing} not a recorded cache of the step")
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
        q = (verify or {}).get("q_per_req") if isinstance(verify, dict) else None
        if q is not None:
            we = ((verify or {}).get("windows") or {}).get(k) if isinstance((verify or {}).get("windows"), dict) else None
            if isinstance(we, dict) and we.get("recorded") is not None and we.get("recorded") != e.get("window"):
                out.append(f"cache {k}: verify window: extra.verify.windows recorded {we.get('recorded')} != the "
                           f"record's window {e.get('window')}")
            if ring_judged and k in rings:
                # a ring (tv_qsa: extra.verify.rings): vLLM CircularBufferManager, ONE block per request, its builder's
                # slot of position p is block_ids[0] x capacity + p % capacity (capacity = entries_per_block, tpe 1,
                # no window, a window from block 0); R x Q slots. The recorded block_size addressing must hold too.
                if int(e.get("tokens_per_entry") or 1) != 1 or e.get("window"):
                    out.append(f"cache {k}: ring: tokens_per_entry {e.get('tokens_per_entry')} / window "
                               f"{e.get('window')} (a ring is a one-token cache without a window)")
                    continue
                raw, cap = [int(x) for x in sm.reshape(-1).tolist()], int(epb)
                bs = int(e.get("block_size") or 0)
                if len(raw) != len(kws) * int(q):
                    out.append(f"cache {k}: ring verify step: {len(raw)} written slots != {len(kws)} requests x {q} "
                               "tokens")
                    continue
                if bs < 1:
                    out.append(f"cache {k}: ring: no ring capacity (block size)")
                    continue
                for r, pg in enumerate(kws):
                    b = pg.get("block_ids")
                    b = b.tolist() if hasattr(b, "tolist") else list(b or [])
                    if not b or int(pg.get("first_block") or 0) != 0 or pg.get("seq_len") is None:
                        out.append(f"cache {k}: ring verify request {r}: no recorded ring block (a window from block 0)")
                        continue
                    blk, Lr = int(b[0]), int(pg["seq_len"])
                    want = [blk * cap + p % cap for p in range(Lr - int(q), Lr)]
                    mine = raw[r * int(q):(r + 1) * int(q)]
                    if mine != want:
                        out.append(f"cache {k}: ring verify request {r}: written slots {mine} != ring block {blk} x "
                                   f"{cap} + position % {cap} {want} (positions {Lr - int(q)}..{Lr - 1})")
                    elif mine != [blk * bs + p % bs for p in range(Lr - int(q), Lr)]:
                        out.append(f"cache {k}: ring verify request {r}: written slots {mine} != ring block {blk} x "
                                   f"block_size {bs} + position % {bs}")
                continue
            out += _verify_slot_problems(k, sm, kws, epb, e.get("tokens_per_entry"), int(q), e.get("window"),
                                         semantics=semantics)
            continue
        slots = [int(x) for x in sm.reshape(-1).tolist() if int(x) >= 0]
        if len(slots) > len(kws):
            continue
        bad = [x for x in slots if x // int(epb) not in ids]
        if bad:
            out.append(f"cache {k}: slot(s) {bad[:4]} map (slot // entries_per_block {epb}) to block(s) "
                       f"{sorted({x // int(epb) for x in bad})[:4]} outside the recorded blocks {sorted(ids)[:8]}"
                       f" (tokens_per_entry {e.get('tokens_per_entry')}): slot units do not match the cache's")
    return out


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_reference_io:2351 @044c6464 cut: vllm_tv judge / stamps / tv2 / live-key rules (OPEN), layer_capture load (record helpers moved here); manifest = cases.json; need_kv from facts (OLD --no-kv text reworded); cross-rank / bucket numbers from CONSTANTS.json
def check_reference_io(task, meta, rep, need_kv=True, load=None, what="live reference"):
    try:
        import torch
    except ImportError:
        rep.err("torch is needed to inspect the live reference")
        return
    lc = sys.modules[__name__]
    tp, buckets = int(meta.get("tp", 1)), [int(b) for b in meta.get("context_buckets") or []]
    steps_per_rank, outs0, info, kv_refused = [], None, {}, False
    owed0, any_owed = {}, False
    verify_q = _verify_q(meta)
    sem = SEQ_LENS_SEMANTICS.get(_fw_name(meta)) if verify_q is not None else None
    iset_steps = []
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
        seq, vsteps = [], {}
        owed_mismatch, owed_no_leaf = [], []
        if verify_q is not None:
            M = _mt()
            man = _json_file(os.path.join(task, "cases.json"))
            for p in (M.ref_index_problems(d, man) if man is not None else ["no cases.json"]):
                rep.err(f"rank{r}: {what} index: {p}")
            for e in d.get(M.REF_KEY) or []:
                if isinstance(e, dict) and e.get("phase") == M.VERIFY:
                    for t in range(int(e.get("steps") or 0)):
                        vsteps[int(e.get("first_step") or 0) + t] = (e, t)
        for i, s in enumerate(steps):
            ex = s.get("extra") or {}
            if ex.get("_error"):
                rep.err(f"rank{r} step {i}: capture error {ex['_error']}")
            if i in vsteps:
                for msg in _verify_step_problems(s, vsteps[i][0], vsteps[i][1], verify_q, lc, semantics=sem):
                    rep.err(f"rank{r} step {i}: {msg}")
            sl = lc.step_seq_lens(ex)
            if sl is not None:
                seq.append(int(sl.max()) if hasattr(sl, "max") else int(max(sl)))
            ents = lc.kv_entries(ex)
            has_kv = any(lc.has_pages(e) for e in ents)
            for msg in _kv_entry_problems(ents, lc.is_multi_cache(ex), verify=ex.get("verify"),
                                          semantics=sem if i in vsteps else None):
                rep.err(f"rank{r} step {i}: {msg}")
            keys = sorted(str(e.get("key")) for e in ents)
            if lc.is_multi_cache(ex):
                if keys0.setdefault(r, keys) != keys:
                    rep.err(f"rank{r} step {i}: KV caches {keys} != the rank's first step's {keys0[r]}")
            if need_kv and not has_kv:
                rep.err(f"rank{r} step {i}: no KV window pages")
            if not need_kv and has_kv and not kv_refused:
                kv_refused = True
                rep.err("no-KV layer (facts/kv.json records no live cache) but the capture has KV-cache pages: the KV "
                        "write must be tested")
            outs = [t for t in _flat(s.get("out")) if torch.is_tensor(t)]
            if not outs:
                rep.err(f"rank{r} step {i}: no output tensors")
            for t in outs:
                tf = t.float()
                if not torch.isfinite(tf).all():
                    rep.err(f"rank{r} step {i}: non-finite output")
                elif tf.abs().max() == 0:
                    rep.err(f"rank{r} step {i}: all-zero output")
            owed = _stream_owed(s)
            any_owed = any_owed or owed
            if owed and outs and not _replicated_leaves(owed, outs):
                owed_no_leaf.append(i)
            if r == 0:
                outs0 = outs0 or {}
                outs0[i] = outs
                owed0[i] = owed
            elif i in owed0 and owed0[i] != owed:
                owed_mismatch.append(i)
            elif outs0 and i in outs0 and outs and outs0[i]:
                la, lb = _replicated_leaves(owed, outs0[i]), _replicated_leaves(owed, outs)
                if la and lb:
                    a, b = la[0].float(), lb[0].float()
                    if a.shape == b.shape:
                        diff = float((a - b).abs().max() / max(float(a.abs().max()), 1e-30))
                        info[f"rank{r}_vs_rank0_step{i}"] = diff
        if owed_mismatch:
            rep.err(f"rank{r}: stream_out owed (un-reduced layer output) differs from rank 0's at steps "
                    f"{owed_mismatch[:8]}{' ...' if len(owed_mismatch) > 8 else ''} ({len(owed_mismatch)} steps): "
                    "the ranks recorded different output forms")
        if owed_no_leaf and tp > 1:
            rep.warn(f"rank{r}: stream_out owed but no residual_out leaf recorded at steps "
                     f"{owed_no_leaf[:8]}{' ...' if len(owed_no_leaf) > 8 else ''} ({len(owed_no_leaf)} steps): "
                     "their layer output is not compared across ranks")
        for b in buckets:
            if not any(b <= L <= int(b * BUCKET_REL) + BUCKET_ABS for L in seq):
                rep.err(f"rank{r}: no captured step at context bucket {b} (seq_lens {sorted(set(seq))[:8]})")
    if steps_per_rank and (len(set(steps_per_rank)) != 1 or steps_per_rank[0] == 0):
        rep.err(f"{what} steps per rank differ or are zero: {steps_per_rank}")
    worst = max(info.values()) if info else None
    rep.info["live_reference"] = {"steps_per_rank": steps_per_rank, "max_cross_rank_rel_diff": worst}
    if any_owed:
        rep.info["live_reference"]["cross_rank_leaf"] = CROSS_RANK_OWED_LEAF
    if worst is not None and worst > CROSS_RANK_WARN:
        rep.warn(f"layer output differs across ranks (rel {worst:.3g}); expected replicated after all-reduce")
    if not os.path.isdir(os.path.join(task, "layer_weights")):
        rep.warn("layer_weights/ absent: the hook must load the checkpoint in every leg")
    check_index_sets(lc, iset_steps, meta, rep)


# new: MKM2B-2 R5 on target_verify steps (GLM-I4: a top-k-returning layer's verify step holds R x Q token rows,
# request-major; == examples/sglang/hooks/cases_sglang_r1.py:verify_rows_of, which the judge cannot import)
def topk_verify_rows(step, rows=None):
    """``(rows, per-row limits, problems)`` of a target_verify step (``extra.verify``; MKDRAFT5: or a drafter's
    draft_extend step, ``extra.draft`` phase draft_extend with q_per_req / prefix_lens): R x Q rows, row r*Q + j bounded
    by its own length P_r + j + 1; every recorded KV window (``kv_entries``: the flat record or each of ``kv_caches``)
    cross-checked against prefix_lens + Q; ``None`` for a step without ``extra.verify`` (a decode step: the pinned
    per-sequence rule). ``rows``: the recorded row count; the limits are built only when it equals R x Q."""
    extra = step.get("extra") or {}
    v, rec = extra.get("verify"), "extra.verify"
    if not isinstance(v, dict):
        # new (MKDRAFT5): a drafter's draft_extend step (extra.draft phase draft_extend) holds the same R x Q rows
        # (row r*Q + j at P_r + j), judged by the same rule; any other step keeps the per-sequence rule
        d = extra.get("draft")
        v, rec = (d, "extra.draft") if isinstance(d, dict) and d.get("phase") == "draft_extend" else (None, rec)
    if not isinstance(v, dict):
        return None
    q, pre = v.get("q_per_req"), v.get("prefix_lens")
    if isinstance(q, bool) or not isinstance(q, int) or q < 1 or not isinstance(pre, list) or not pre or \
            any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in pre):
        return None, None, [f"{rec} without an integer q_per_req >= 1 and integer prefix_lens >= 0"]
    want = [p + q for p in pre]
    ents = [e for e in kv_entries(extra) if isinstance(e, dict) and e.get("status") != "no_cache" and e.get("kv_window")]
    probs = [] if ents else ["verify step without kv_window"]
    for e in ents:
        sl = [int(w.get("seq_len")) for w in e["kv_window"] if isinstance(w, dict) and w.get("seq_len") is not None]
        if sl != want:
            probs.append(("" if e.get("legacy") else f"cache {e.get('key')}: ") +
                         f"kv_window seq_lens {sl} != prefix_lens + Q {want}")
    n = len(pre) * q
    if rows is not None and int(rows) != n:
        return n, None, probs
    return n, [p + j + 1 for p in pre for j in range(q)], probs


# from: kernel_workflow/layer/scripts/topk_out.py:reference_problems:356 @044c6464 cut: docstring; ref_kind / step_kind / is_index / canonical_rows / rows_set_like / _seq_lens_of inlined (judge part of topk_out; both directions kept) rename: reference_problems->topk_reference_problems; + MKM2B-2 target_verify steps (topk_verify_rows; decode steps unchanged)
def topk_reference_problems(ref, decl):
    import torch
    steps = (ref or {}).get("steps") or []

    def kind_of(s):
        v = ((s or {}).get("extra") or {}).get("topk_out")
        if isinstance(v, dict):
            return "own" if v.get("kind") == "own" else str(v.get("kind"))
        return v if v in ("passthrough",) else None

    kinds = {kind_of(s) for s in steps}
    if len(kinds) > 1:
        return [f"topk_out: the recorded steps mix returned top-k kinds {sorted(map(str, kinds))}: refused"]
    kind = next(iter(kinds)) if kinds else None
    if bool(decl) != (kind == "own"):
        return [f"the reference's steps return top-k kind {kind!r} but meta.compare.topk_out is "
                f"{'set' if decl else 'absent'}"]
    if not decl:
        return []
    out, width = [], int(decl.get("width") or 0)
    big = torch.iinfo(torch.int64).max
    for i, s in enumerate(steps):
        p = (((s.get("extra") or {}).get("topk_out")) or {}).get("positions")
        if not (torch.is_tensor(p) and not p.is_floating_point() and not p.is_complex() and p.dtype != torch.bool) \
                or p.dim() != 2:
            out.append(f"step {i}: topk_out.positions is not an integer [rows, k] tensor")
            continue
        vr = topk_verify_rows(s, int(p.shape[0]))
        if vr is None:      # decode step: the pinned rule, unchanged
            sl = [int(w.get("seq_len")) for w in ((s.get("extra") or {}).get("kv_window") or [])
                  if isinstance(w, dict) and w.get("seq_len") is not None]
            n, what = (len(sl), f"{len(sl)} sequences") if sl else (None, "")
        else:               # MKM2B-2 target_verify step: R x Q token rows, row limit P_r + j + 1
            n, sl, vprobs = vr
            out += [f"step {i}: {m}" for m in vprobs]
            what = f"{n} token rows (R x Q)" if n is not None else ""
        if n is not None and int(p.shape[0]) != n:
            out.append(f"step {i}: topk_out has {int(p.shape[0])} rows, the step {what}")
        if width and int(p.shape[1]) != width:
            out.append(f"step {i}: topk_out width {int(p.shape[1])} != declared {width}")
        t = p.to(torch.int64)
        if sl and int(p.shape[0]) == len(sl):
            lim = torch.tensor(sl, dtype=torch.int64).unsqueeze(-1)
            bad = (t != -1) & ((t < 0) | (t >= lim))
            if bool(bad.any()):
                row = int(bad.any(-1).nonzero()[0, 0])
                out.append(f"step {i}: topk_out holds a position outside [0, seq_len) other than -1"
                           + (f" (row {row}: limit {sl[row]})" if vr is not None else ""))
        if vr is not None:
            nv = ((((s.get("extra") or {}).get("topk_out")) or {}).get("n_valid"))
            if nv is not None:
                lst = nv.tolist() if hasattr(nv, "tolist") else nv
                if not (isinstance(lst, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in lst)):
                    out.append(f"step {i}: topk_out.n_valid is not a list of integers")
                elif lst != (t >= 0).sum(-1).tolist():
                    out.append(f"step {i}: topk_out.n_valid disagrees with its positions")
        srt = torch.where(t < 0, torch.full_like(t, big), t).sort(dim=-1).values
        canon = torch.where(srt == big, torch.full_like(srt, -1), srt)
        if not torch.equal(canon, t):
            out.append(f"step {i}: topk_out rows are not canonical ({TOPK_RULE})")
        dup = ((canon[:, 1:] == canon[:, :-1]) & (canon[:, 1:] >= 0)).any(-1) if canon.shape[-1] > 1 else \
            torch.zeros(canon.shape[0], dtype=torch.bool)
        if not bool(((t >= -1).all(-1) & ~dup).all()):
            out.append(f"step {i}: topk_out rows are not set-like (a repeated position)")
        if len(out) >= 8:
            break
    return out


# from: kernel_workflow/layer/scripts/freeze_layer.py:hidden_partial:624 @044c6464 cut: docstring
def hidden_partial(cmp, refs):
    if len(refs) < 2 or any(not isinstance(r, dict) or not r.get("steps") for r in refs):
        return False, "not every rank's capture is available"
    n = len(refs[0]["steps"])
    if any(len(r["steps"]) != n for r in refs):
        return False, "the ranks' captures have different step counts"
    hj, rj = int(cmp["hidden_arg"]), int(cmp["residual_arg"])

    def arg(st, j, name):
        a = list(st.get("args") or [])
        return a[j] if j < len(a) else (st.get("kwargs") or {}).get(name)

    differ = 0
    for i in range(n):
        h0, r0 = arg(refs[0]["steps"][i], hj, "hidden_states"), arg(refs[0]["steps"][i], rj, "residual")
        if h0 is None or r0 is None:
            return False, f"step {i}: no residual input (a first layer) or no hidden input"
        for r in refs[1:]:
            h, rr = arg(r["steps"][i], hj, "hidden_states"), arg(r["steps"][i], rj, "residual")
            if h is None or rr is None or h.shape != h0.shape or rr.shape != r0.shape:
                return False, f"step {i}: the ranks' inputs do not line up"
            if not bool((rr == r0).all()):
                return False, f"step {i}: the residual input differs across ranks"
            differ += int(not bool((h == h0).all()))
    if not differ:
        return False, f"hidden input identical across the ranks on all {n} steps (replicated)"
    return True, f"hidden input differs across the ranks on {differ} rank-step pairs of {n} steps; residual identical"


# new: G-5 -- the judge's own hidden_partial detection (OLD generate wrote meta.compare.hidden_partial from it under
# MK_FREEZE_T25B_JUDGE_FIX=1, freeze_layer.py:3308-3325); always recorded, required equal under judge_fix t25b/1
def check_hidden_partial(meta, refs, rep):
    cmp = (meta.get("compare") or {})
    if cmp.get("form") != "decoder_residual" or cmp.get("topk_out"):
        part, why = False, "not a decoder_residual layer without a returned top-k"
    elif int(meta.get("tp") or 1) < 2:
        part, why = False, "TP 1"
    else:
        try:
            part, why = hidden_partial(cmp, refs)
        except (KeyError, TypeError, ValueError) as exc:
            part, why = False, f"detection failed: {type(exc).__name__}: {exc}"
    rep.info["hidden_partial"] = {"detected": part, "why": why}
    jo = meta.get("judge_options") if isinstance(meta.get("judge_options"), dict) else {}
    if jo.get("judge_fix") == "t25b/1" and bool(jo.get("hidden_partial")) != part:
        rep.err(f"hidden_partial detection {part} ({why}) != meta.judge_options.hidden_partial "
                f"{jo.get('hidden_partial')!r} under judge_fix t25b/1 (the judge decides it from every rank's reference)")


# ---------------------------------------------------------------------------------------------------------------
# R1 / R3 / R4 / R5 live reference
# ---------------------------------------------------------------------------------------------------------------

# new: R1 synth_ref timeout (SYNTH_REF_TIMEOUT line)
def _sr_call(fn, task, limit, what):
    """new: one synth_ref generation under the resolved limit (meta.synth_ref_timeout, else the pinned default);
    a pool timeout becomes a SYNTH_REF_TIMEOUT: line (never a judged verdict, cold_verify_ut 4)."""
    kw = {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "widen" in params:
        kw["widen"] = False            # the caller holds the group (HIP_VISIBLE_DEVICES set from gpu_ids)
    if limit is not None and "timeout" in params:
        kw["timeout"] = int(limit)
    t0 = time.time()
    try:
        return dict(fn(task, **kw) or {}, timeout={"seconds": limit, "source": "meta.synth_ref_timeout"
                                                   if limit is not None else "synth_ref default"})
    except TimeoutError as exc:
        raise RuntimeError(f"{SYNTH_REF_TOKEN} elapsed {time.time() - t0:.0f} s, limit {limit or 'default'} s: the "
                           f"native pool did not finish generating the live reference ({what}: {exc})") from exc


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_lite_gpu:3056 @044c6464 cut: synth_ref_timeout tool (estimate / $MK_SYNTH_REF_TIMEOUT -> meta.synth_ref_timeout or the pinned default), prefix_topk stamps (GLM-I11), repro_diff (DS-I7 report only), sgl_fix top-k variant; repro always on; R5 runs on every task (both directions)
def check_lite_gpu(task, meta, rep, need_kv=True):
    sr = _runtime(task, "synth_ref")
    limit = meta.get("synth_ref_timeout")
    t0 = time.time()
    rep.gate = "R1"
    try:
        b = _sr_call(sr.build, task, limit, "build")
    except Exception as exc:  # noqa: BLE001
        b = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    info = {"build": {k: b.get(k) for k in ("ok", "built", "key", "seconds", "timeout", "error")}}
    rep.info["ut_lite_gpu"] = info
    if not b.get("ok"):
        rep.err(f"UT-lite: the live reference could not be generated: {b.get('error') or b}")
        return False
    rep.gate = "R3"
    try:
        r = _sr_call(sr.repro, task, limit, "repro: two generations, the limit applies to each")
    except Exception as exc:  # noqa: BLE001
        info["repro"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        rep.err(f"UT-lite: the reproducibility generation failed: {exc}")
        return False
    info["repro"] = {k: r.get(k) for k in ("ok", "identical_ranks", "differing_ranks", "tensor_diff", "timeout")}
    info["repro"]["mode"] = "identical" if r.get("ok") else None
    st = r.get("statistical")
    if st is not None:
        info["repro"]["statistical"] = st
    if not r.get("ok") and st and st.get("ok"):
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
    refs = {}

    def load(k):
        if k not in refs:
            refs[k] = sr.cached(task, meta, k)
        return refs[k]

    rep.gate = "R4"
    check_reference_io(task, meta, rep, need_kv=need_kv, load=load, what="live reference")
    check_hidden_partial(meta, [load(k) for k in range(int(meta.get("tp") or 1))], rep)
    rep.gate = "R5"
    for k in range(int(meta.get("tp") or 1)):
        for p in topk_reference_problems(load(k), topk_declared(meta)):
            rep.err(f"live reference rank {k}: returned top-k: {p}")
    refs.clear()
    info["stats"] = {"band": getattr(sr, "STAT_BAND", None),
                     "skipped": "input_source prefix: no deployment statistics (no capture)"}
    info["seconds"] = round(time.time() - t0, 1)
    return True


# ---------------------------------------------------------------------------------------------------------------
# R8 / R9 / R10-R11 / R16-R19 evaluations
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/verify_freeze.py:_value_cases:3665 @044c6464
def _value_cases(section):
    return [c for c in section or [] if isinstance(c, dict) and c.get("case") != "output_independence"]


# from: kernel_workflow/layer/scripts/verify_freeze.py:eval_stub_report:3778 @044c6464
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


# from: kernel_workflow/layer/scripts/verify_freeze.py:eval_noise:3808 @044c6464 cut: check_draw_screen called by run_gpu under its own gate (R9)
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


DRAW_SCREEN_KEYS = ("random", "replay", "screened")


# from: kernel_workflow/layer/scripts/verify_freeze.py:check_draw_screen:3826 @044c6464 cut: docstring, stdout print
def check_draw_screen(noise, meta, rep):
    got = (noise or {}).get("draw_screen")
    want = (((meta or {}).get("numerics") or {}).get("baseline_noise") or {}).get("draw_screen")
    if got is not None:
        rep.info["draw_screen"] = got
    if want is None or got is None:
        return
    diff = {k: {"freeze": want.get(k) or {}, "now": got.get(k) or {}} for k in DRAW_SCREEN_KEYS
            if (want.get(k) or {}) != (got.get(k) or {})}
    if diff:
        rep.err("native draw screen differs from the one recorded at freeze (meta.numerics.baseline_noise."
                f"draw_screen): the redraw decisions are not a function of the inputs: {json.dumps(diff)[:1500]}")
    else:
        rep.info["draw_screen_matches_freeze"] = True


# from: kernel_workflow/layer/scripts/verify_freeze.py:_timing_covers:3850 @044c6464 cut: docstring
def _timing_covers(e, sig, M):
    p = M.parse_sig(sig)
    if p is not None:
        return (p["phase"], p["T"], p["Q"], p["ctx"], p["mix"]) == (e["phase"], e["T"], e["Q"], e["ctx"], e["mix"])
    return e["phase"] == "decode" and not e["mix"] and bool(re.search(rf"(^|_)w{int(e['T'])}(_|$)", sig)) \
        and bool(re.search(rf"ctx{int(e['ctx'])}(\D|$)", sig)) and "_mix" not in sig


# from: kernel_workflow/layer/scripts/verify_freeze.py:eval_timing:3922 @044c6464 cut: timing_diag / timing_skew tails (text / info only, never a verdict); MT model via _mt() (fail closed)
def eval_timing(per_case, receipt, meta, rep, task=None):
    tp = int(meta.get("tp", 1))
    sigs = [c["sig"] for c in per_case]
    if (meta or {}).get("mt") is not None:
        M = _mt()
        if M is None:
            rep.err(f"timing coverage: {MT_MISSING}")
        elif M.mt_of(meta) is not None:
            try:
                grid = M.deploy_grid(meta)
            except (M.CaseError, KeyError, TypeError, ValueError):
                grid = []
            for e in grid:
                if not any(_timing_covers(e, s, M) for s in sigs):
                    rep.err(f"no timing case for {e['sig']} ({e['phase']}, {e['R']} requests x {e['Q']} tokens, "
                            f"contexts {e['ctx_list']}) (sigs {sigs})")
    else:
        for w in meta.get("widths") or []:
            for b in meta.get("context_buckets") or []:
                if not any(re.search(rf"(^|_)w{int(w)}(_|$)", s) and re.search(rf"ctx{int(b)}(\D|$)", s) for s in sigs):
                    rep.err(f"no timing case for width {w} x context {b} (sigs {sigs})")
    lo, hi = SPEEDUP_BAND
    for c in per_case:
        sp = c.get("speedup")
        if not isinstance(sp, (int, float)) or not lo <= sp <= hi:
            if c.get("timing_status") == "contended":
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


PLAIN_KV_FORMATS = ("bf16", "fp16", "fp32", "fp8_e4m3fnuz", "fp8_e4m3fn")     # facts.value_format plain names


# new: D-17 pool lookup
def _kv_fact_of(caches, name):
    """The facts/kv.json cache record of a judged pool name: exact key / path, else the one record whose
    layer-relative name (after ``layers.<L>.``) is the same."""
    def rel(n):
        m = re.search(r"(?:^|\.)layers\.\d+\.(.*)$", str(n))
        return m.group(1) if m else str(n)
    hits = [c for c in caches if name in (c.get("key"), c.get("path"))]
    hits = hits or [c for c in caches if rel(c.get("key")) == rel(name) or rel(c.get("path")) == rel(name)]
    return hits[0] if len(hits) == 1 else None


# new: D-17 -- the KV-write format each pool is judged in == the captured cache's (facts/kv.json value_format)
def kv_format_problems(fmt, task, meta):
    """``fmt``: what the rank's correctness report says the KV write was judged in (the hook's ``kv_format()``, str
    or {pool: format}). A plain captured format must be judged as itself; a packed (``bytes:``) one never in an fp8
    code unless the deployment's KV cache is fp8 (meta.regime.kv_cache_dtype)."""
    kv = _json_file(os.path.join(task, "facts", "kv.json")) or {}
    caches = [c for c in (kv.get("caches") or []) if isinstance(c, dict) and c.get("status") != "no_cache"]
    if not caches:
        return []
    if fmt is None:
        return ["kv_format not reported by the rank's correctness report: the KV-write format cannot be held to "
                "facts/kv.json (D-17)"]
    pairs = list(fmt.items()) if isinstance(fmt, dict) else [(None, fmt)]
    fp8_kv = str(((meta.get("regime") or {}).get("kv_cache_dtype")) or "").startswith("fp8")
    out = []
    if not isinstance(fmt, dict) and len(caches) > 1:
        out.append(f"kv_format {fmt!r} is one format for {len(caches)} live caches (facts/kv.json): judge each pool")
    for name, j in pairs:
        c = caches[0] if name is None and len(caches) == 1 else _kv_fact_of(caches, name) if name is not None else None
        if c is None:
            if name is not None:
                out.append(f"kv_format pool {name!r} is not a facts/kv.json cache")
            continue
        f = str(c.get("value_format") or "")
        ok = (j == f) if f in PLAIN_KV_FORMATS else (not str(j).startswith("fp8") or fp8_kv) \
            if f.startswith("bytes") else j == f
        if not ok:
            out.append(f"kv_format {j!r} for cache {c.get('key')} != its captured value_format {f!r} "
                       "(facts/kv.json; a coarser code would loosen the KV-write check)")
    return out


# ---------------------------------------------------------------------------------------------------------------
# GPU: pools, controls, timing
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/verify_freeze.py:_pool_oom:4614 @044c6464 cut: DSv4 flag -> SGLang's KV-pool sizing refusal counts for every SGLang task (a retry alone changes the schedule, never the rule)
def _pool_oom(mp, exc, sglang):
    return mp.is_oom(exc) or (bool(sglang) and any(m in str(exc) for m in SGL_POOL_OOM))


# from: kernel_workflow/layer/scripts/verify_freeze.py:_ctl_retryable:4640 @044c6464 cut: docstring
def _ctl_retryable(mp, exc, sglang):
    if _pool_oom(mp, exc, sglang):
        return "oom"
    return "kv" if SGL_KV_SHORT_RE.search(str(exc)) else ""


# from: kernel_workflow/layer/scripts/verify_freeze.py:_ctl_alone_hint:4730 @044c6464 cut: docstring
def _ctl_alone_hint(mp, exc, sglang, label, retried, alive, tp):
    if retried.get(label) not in ("oom", "kv") or not _ctl_retryable(mp, exc, sglang):
        return ""
    return (f" [DS-I6: control pool {label} ran out of GPU memory again when re-run alone, next to only "
            f"{sorted(alive)}: this task needs more GPU memory per rank than these GPUs have (e.g. TP >= {2 * tp})]")


# from: kernel_workflow/layer/scripts/verify_freeze.py:_ctl_retry_warns:4649 @044c6464 cut: docstring
def _ctl_retry_warns(retry, why, quotes=None):
    oom = [c[0] for c in retry if why.get(c[0]) not in ("kv", "fwd_exc")]
    kv = [c[0] for c in retry if why.get(c[0]) == "kv"]
    fwd = [c[0] for c in retry if why.get(c[0]) == "fwd_exc"]
    out = [f"control pools {oom} ran out of GPU memory; retried one at a time"] if oom else []
    if kv:
        out.append(f"control pools {kv} ran short of SGLang KV pool tokens (GPU memory taken by the other pools); "
                   "retried one at a time")
    if fwd:
        q = "; ".join(f"{lb}: {(quotes or {}).get(lb, '?')}" for lb in fwd)
        out.append(f"control pools {fwd} were disturbed by a layer forward exception (GLM-I13 forward_exc: {q}); "
                   "their first run is discarded, each re-run alone in a fresh pool")
    return out


# from: kernel_workflow/layer/scripts/forward_exc_guard.py:FX_TAG:55 @044c6464 cut: the guard markers / slot assert the judge reads (G-2; the guard itself is hook code)
FX_TAG, FX_TAG_RAISED, FX_TAG_TAINTED, FX_TAG_STALE = ("[forward_exc_guard] ", "[forward_exc_guard] layer forward raised",
                                                       "[forward_exc_guard] pool tainted",
                                                       "[forward_exc_guard] stale slot")
FX_SLOT_ASSERT = ("shared_experts.py", "assert self._output[")
FX_CAPTURE_FAILED = "[mp_harness] capture failed: "
FX_RANK_LOG_RE = re.compile(r"^rank(\d+)\.log$")


# from: kernel_workflow/layer/scripts/forward_exc_guard.py:fx_scan:342 @044c6464 cut: fx_scan_text / slot_assert_logs / first_swallowed merged into one pass over the text and every rank<r>.log of dirs
def _fx_scan(text, dirs=()):
    """([{rank, kind, line}] of the guard markers, slot assert seen, first swallowed capture failure line)."""
    recs, slot, first = [], all(x in str(text or "") for x in FX_SLOT_ASSERT), None

    def scan(lines, rank):
        nonlocal first
        hit = [False] * len(FX_SLOT_ASSERT)
        for ln in lines:
            if FX_TAG in ln:
                k = ("stale" if FX_TAG_STALE in ln else "tainted" if FX_TAG_TAINTED in ln
                     else "raised" if FX_TAG_RAISED in ln else None)
                if k and len(recs) < 50:
                    recs.append({"rank": rank, "kind": k, "line": ln.strip()[:400]})
            if first is None and FX_CAPTURE_FAILED in ln:
                first = (rank, ln.strip()[:400])
            hit = [h or x in ln for h, x in zip(hit, FX_SLOT_ASSERT)]
        return all(hit)

    scan(str(text or "").splitlines(), None)
    for d in ([dirs] if isinstance(dirs, str) else list(dirs or ())):
        try:
            names = sorted((int(m.group(1)), n) for n in os.listdir(d) if (m := FX_RANK_LOG_RE.match(n)))
        except (OSError, TypeError):
            continue
        for r, n in names:
            try:
                with open(os.path.join(d, n), "r", errors="replace") as fh:
                    slot = scan(fh, r) or slot
            except OSError:
                continue
    return recs, slot, first


# from: kernel_workflow/layer/scripts/verify_freeze.py:_fwd_quote:4722 @044c6464 cut: docstring
def _fwd_quote(rec):
    line = rec.get("line") or ""
    i = line.find("[forward_exc_guard]")
    line = line[i:] if i >= 0 else line
    return (f"rank {rec['rank']}: " if rec.get("rank") is not None else "") + repr(line[:240])


# from: kernel_workflow/layer/scripts/verify_freeze.py:_ctl_fwd_exc:4687 @044c6464 cut: meta.forward_exc_guard declaration (G-3: method) -> applied whenever the pool's own failure text / its kept rank logs show a layer forward exception; a stale-slot marker is never re-run
def _ctl_fwd_exc(exc, kept=()):
    recs, slot, first = _fx_scan(str(exc), kept)
    if any(r["kind"] == "stale" for r in recs):
        return "", None
    hit = next((r for r in recs if r["kind"] in ("tainted", "raised")), None)
    if slot:
        q = _fwd_quote(hit) if hit is not None else (
            _fwd_quote({"rank": first[0], "line": first[1]}) if first else "not in the failure text or the kept logs")
        return "fwd_exc", f"vLLM SharedExperts slot assert ('assert self._output[idx] is None'); first exception: {q}"
    if hit is not None:
        return "fwd_exc", _fwd_quote(hit)
    return "", None


# from: kernel_workflow/layer/scripts/verify_freeze.py:_kept_dirs:4675 @044c6464 cut: docstring, _keep_name inlined
def _kept_dirs(own, mp, label):
    if not own:
        return set()
    f = getattr(mp, "_keep_label", None)
    base = f(label) if callable(f) else ("".join(c if (c.isalnum() or c in "-_.") else "_"
                                                 for c in str(label or "")).strip("._")[:120] or "pool")
    pat = re.compile(re.escape(base) + r"(?:\.\d+)?")
    try:
        return {n for n in os.listdir(own) if pat.fullmatch(n) and os.path.isdir(os.path.join(own, n))}
    except OSError:
        return set()


# from: kernel_workflow/layer/scripts/verify_freeze.py:_corr_setup_failed:4625 @044c6464 cut: + the DS-I6 text when the alone retry ran out of memory again (the no_verdict classifier's evidence)
def _corr_setup_failed(rep, exc, *, retried, oom_again=False):
    print(f"[ut_gates] {CORR_SETUP_ERR}:\n{type(exc).__name__}: {exc}", flush=True)
    hint = (" [DS-I6: the correctness pools ran out of GPU memory again when set up alone: this task needs more GPU "
            "memory per rank than these GPUs have]") if oom_again else ""
    rep.err((f"{CORR_SETUP_ERR}{' (retried alone after an out of memory)' if retried else ''}: {exc!r}"[:1500]) + hint)


# from: kernel_workflow/layer/scripts/verify_freeze.py:_chunks:5003 @044c6464
def _chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)] if xs else []


# from: kernel_workflow/layer/scripts/verify_freeze.py:_pool_env_begin:4760 @044c6464 cut: refs_budget MK_RANK_MAX_FILE_MB estimate (rank_exec's own cap applies)
def _pool_env_begin():
    saved = os.environ.get(KEEP_RANK_LOGS_ENV)
    own = None
    if not saved:
        import tempfile
        try:
            own = tempfile.mkdtemp(prefix="mk_ut_ranklogs_")
        except OSError as exc:
            print(f"[ut_gates] rank logs not kept: {exc!r}", flush=True)
        if own:
            os.environ[KEEP_RANK_LOGS_ENV] = own
    return saved, own


# from: kernel_workflow/layer/scripts/verify_freeze.py:_pool_env_end:4795 @044c6464 cut: kept on any error (the digest wrapper's call count is rank_exec's)
def _pool_env_end(state, rep):
    saved, own = state
    if saved is None:
        os.environ.pop(KEEP_RANK_LOGS_ENV, None)
    else:
        os.environ[KEEP_RANK_LOGS_ENV] = saved
    if not own:
        return
    if rep.errors or sys.exc_info()[1] is not None:
        rep.info["rank_logs"] = own
        print(f"[ut_gates] rank logs of every pool kept in {own}", flush=True)
    else:
        shutil.rmtree(own, ignore_errors=True)


# new: D-9 group ids
def _gpu_group(gpu_ids, tp):
    """new (D-9): the ids of the caller's group lease; fewer than tp -> ValueError (an environment error)."""
    ids = [s.strip() for s in str(gpu_ids or "").replace("+", ",").split(",") if s.strip()]
    if len(ids) < int(tp):
        raise ValueError(f"gpu_ids {gpu_ids!r}: {len(ids)} GPU(s) for a TP {tp} task (the caller leases group:<ids>)")
    return ids[:int(tp)]


# from: kernel_workflow/layer/scripts/verify_freeze.py:run_gpu:5007 @044c6464 cut: tp_group_lock.widen (-> HIP_VISIBLE_DEVICES from gpu_ids, D-9), rank_log_digest install, timing / stub_ratio / noise_ratio / use_task_controls / any_check / lite_repro / need_kv args (timing always, ratios from CONSTANTS.json, task controls always, any_check False, repro always, need_kv from facts), vllm_tv / tv2 run specs, sgl_c0 diagnostics + coverage, sgl_mhc controls, DSv4 pool parallel default, timing_skew recorder, timing_align run, forward_exc_guard declaration (the fwd_exc retry applies to every task, G-2/G-3), --record (-> verdict record + same_caught_set, U-D11); + category_problems (J-F5, env with the task: MKSYNC-J2), R21 always
def run_gpu(task, meta, rep, *, graph, controls, gpu_ids, rerecord=False):
    C_ = _controls()
    tp, tol = int(meta.get("tp", 1)), _tol(meta)
    ids = _gpu_group(gpu_ids, tp)
    saved_vis = os.environ.get("HIP_VISIBLE_DEVICES")
    os.environ["HIP_VISIBLE_DEVICES"] = ",".join(ids)
    try:
        if check_lite_gpu(task, meta, rep, need_kv=_need_kv(task)):
            _run_legs(task, meta, rep, C_, graph=graph, controls=controls, tp=tp, tol=tol, rerecord=rerecord)
    finally:
        if saved_vis is None:
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
        else:
            os.environ["HIP_VISIBLE_DEVICES"] = saved_vis
        rep.gate = None


# from: kernel_workflow/layer/scripts/verify_freeze.py:run_gpu:5007 @044c6464 cut: the body after the lease and the live reference (see run_gpu's tag for every cut)
def _run_legs(task, meta, rep, C_, *, graph, controls, tp, tol, rerecord=False):
    mp = _runtime(task, "rank_exec")
    leg_timeout = int(meta.get("leg_timeout_s", 1800))
    sglang = _fw_name(meta) == "sglang"
    t0 = time.time()
    pools, first, profiles, results, task_results = {}, {}, [], {}, {}
    blob = mp.blob_prefix(task)
    fam = _family_quiet(task)
    fam_ids = {c.get("id") for c in (_fam_get(fam, "negative_controls", "controls") or []) if isinstance(c, dict)}
    pool_env = _pool_env_begin()

    def record(table, name, good, summary):
        rep.gate = "R12"
        table[name] = dict(summary, verdict="ok" if good else "FAIL")
        what = f"{'task control' if table is task_results else 'control'} {name}"
        if not good:
            rep.err(f"{what}: {summary['why']}")
        print(f"[ut_gates] {what}: {table[name]['verdict']} {summary.get('why', '')}", flush=True)

    try:
        h, base, cand, differ = mp.start_legs(task, meta)

        def build(item):
            kind, name, spec, impl = item
            return (C_.build_control_overlay(task, meta, name, tol) if kind == "generic"
                    else C_.rebind_overlay(task, meta, f"task_{name}", impl))

        items = [("generic", n, None, None) for n in controls]
        items += [("task", n, spec, impl) for n, impl, spec in C_.task_controls(task, meta)]
        ctl, checks = [], {}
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
                checks[label] = mp.check_legs_async(h, task, base, ctl[-1][4], meta)
        rep.info["prelude_s"] = round(time.time() - t0, 1)
        parallel = mp.pool_parallel(meta, default=8)
        per_wave = max(1, parallel - len(mp.CORRECTNESS_POOLS))
        waves = _chunks(ctl, per_wave)
        spawn_failed = {}

        def spawn(c):
            try:
                return mp.RankPool(task, c[4], label=c[0], timeout=leg_timeout)
            except POOL_SETUP_ERRORS as exc:
                spawn_failed[c[0]] = (c, exc)
                return None

        own = pool_env[1]
        kept_before, fwd_quotes = {}, {}
        for c in (waves[0] if waves else []):
            kept_before[c[0]] = _kept_dirs(own, mp, c[0])
            if (p := spawn(c)) is not None:
                first[c[0]] = p
        rep.gate = "R7"
        try:
            pools = mp.open_pools(task, mp.correctness_specs(base, cand), timeout=leg_timeout)
        except POOL_SETUP_ERRORS as exc:
            if not isinstance(exc, RuntimeError) or not first or not _pool_oom(mp, exc, sglang):
                _corr_setup_failed(rep, exc, retried=False)
                return
            rep.warn(f"the correctness pools ran out of GPU memory next to {len(first)} control pools; "
                     "retried alone, controls in smaller waves (set MK_POOL_PARALLEL lower)")
            mp.close_pools(first, kill=True)
            first = {}
            try:
                pools = mp.open_pools(task, mp.correctness_specs(base, cand), timeout=leg_timeout)
            except POOL_SETUP_ERRORS as exc2:
                _corr_setup_failed(rep, exc2, retried=True,
                                   oom_again=isinstance(exc2, RuntimeError) and _pool_oom(mp, exc2, sglang))
                return
            waves = [[]] + _chunks([c for c in ctl if c[0] not in spawn_failed], max(1, per_wave // 2))
        rep.info["setup_s"] = round(time.time() - t0, 1)
        rep.gate = "R6"
        try:
            differ.result()
        except Exception as exc:
            mp.close_pools(first, kill=True)
            rep.err(f"legs: {exc}"[:1500])
            return
        ok, incomplete, report, noise = mp.run_correctness(task, meta, base=base, cand=cand, pools=pools)
        rep.info["correctness_s"] = round(time.time() - t0, 1)
        rep.gate = "R4"
        seen = set()
        for rk, rr in sorted((report or {}).items()):
            for p in kv_format_problems((rr or {}).get("kv_format") if isinstance(rr, dict) else None, task, meta):
                if p not in seen:
                    seen.add(p)
                    rep.err(f"{rk}: {p}" if p.startswith("kv_format pool") else p)
        rep.info["kv_format"] = {rk: (rr or {}).get("kv_format") for rk, rr in (report or {}).items()
                                 if isinstance(rr, dict)}
        rep.gate = "R8"
        eval_noise(noise, meta, rep, NOISE_RATIO)
        rep.gate = "R9"
        check_draw_screen(noise, meta, rep)
        rep.gate = "R10/R11"
        if incomplete:
            mp.close_pools(first, kill=True)
            rep.err(f"stub correctness incomplete: {str(incomplete[0])[:1500]}")
            return
        eval_stub_report(report, meta, rep, graph, STUB_RATIO)
        if not ok or rep.errors:
            mp.close_pools(first, kill=True)
            rep.err("stub (== native) does not pass CORRECTNESS: controls and timing not run")
            return
        t1 = time.time()
        if "native_refs" in pools:
            refs = {"native_refs": pools.pop("native_refs")}
            profiles += [p.profile for p in refs.values()]
            mp.close_pools(refs)
        queue, retry, retried, i = list(waves), [], {}, 0
        while queue:
            wave = queue.pop(0)
            if i:
                kept_before.update({c[0]: _kept_dirs(own, mp, c[0]) for c in wave})
            live = first if i == 0 else {c[0]: p for c in wave if (p := spawn(c)) is not None}
            i += 1
            started = {}
            for c in wave:
                label, kind, name, spec, _ = c
                if label not in live:
                    continue
                try:
                    checks[label].result()
                    live[label].submit("correct", baseline_blob=blob)
                    started[label] = True
                except Exception as exc:
                    if (why := _ctl_retryable(mp, exc, sglang)) and label not in retried:
                        retried[label] = why
                        retry.append(c)
                        continue
                    record(results if kind == "generic" else task_results, name, False,
                           {"why": f"control could not run: {exc!r}"[:1500]
                            + _ctl_alone_hint(mp, exc, sglang, label, retried, pools, tp)})
            for c in wave:
                label, kind, name, spec, _ = c
                if label not in started:
                    continue
                try:
                    got = live[label].collect()
                except Exception as exc:
                    if (why := _ctl_retryable(mp, exc, sglang)) and label not in retried:
                        retried[label] = why
                        retry.append(c)
                        continue
                    kept = [os.path.join(own, n) for n in sorted(_kept_dirs(own, mp, label)
                                                                 - kept_before.get(label, set()))] if own else []
                    fwhy, fq = _ctl_fwd_exc(exc, kept)
                    if fwhy and label not in retried:
                        retried[label], fwd_quotes[label] = fwhy, fq
                        retry.append(c)
                        continue
                    hint = _ctl_alone_hint(mp, exc, sglang, label, retried, pools, tp)
                    if fwhy and retried.get(label) == "fwd_exc":
                        hint += (f" [GLM-I13: control pool {label} failed on a layer forward exception again when "
                                 f"re-run alone ({fq}): not pool contention; the control's layer raises by itself]")
                    record(results if kind == "generic" else task_results, name, False,
                           {"why": f"control could not run: {exc!r}"[:1500] + hint})
                    continue
                recs, _, _ = _fx_scan("", getattr(live[label], "dir", None) or [])
                recs = [] if any(r["kind"] == "stale" for r in recs) else \
                    [r for r in recs if r["kind"] in ("raised", "tainted")]
                if recs and label not in retried:
                    retried[label], fwd_quotes[label] = "fwd_exc", _fwd_quote(recs[0])
                    retry.append(c)
                    continue
                if recs:
                    rep.gate = "R12"
                    rep.warn(f"control {label}: a layer forward raised inside a harness check on its re-run alone "
                             f"too (GLM-I13 forward_exc: {_fwd_quote(recs[0])}); judged as it ran")
                try:
                    c_ok, c_inc, c_rep = mp.merge_correct(got)
                    good, summary = (C_.eval_control(name, c_ok, c_inc, c_rep, tp, graph) if kind == "generic"
                                     else C_.eval_task_control(name, spec, c_ok, c_inc, c_rep, False,
                                                               required=name in fam_ids))
                except Exception as exc:
                    good, summary = False, {"why": f"control could not run: {exc!r}"[:1500]}
                record(results if kind == "generic" else task_results, name, good, summary)
            if not queue and retry:
                rep.gate = "R12"
                for w in _ctl_retry_warns(retry, retried, fwd_quotes):
                    rep.warn(w)
                queue, retry = [[c] for c in retry], []
            profiles += [p.profile for p in live.values()]
            mp.close_pools(live)
        for c, exc in spawn_failed.values():
            record(results if c[1] == "generic" else task_results, c[2], False,
                   {"why": f"control could not run: {exc!r}"[:1500]})
        if "native_refs" in pools:
            profiles.append(pools["native_refs"].profile)
            pools.pop("native_refs").close()
        rep.info["controls_s"] = round(time.time() - t1, 1)
        rep.info["controls"] = results
        rep.info["task_controls"] = task_results
        rep.gate = "R12"
        if not C_.task_controls(task, meta):
            rep.warn("no task-specific negative controls under controls/ (the extractor's own)")
        rep.gate = "J-F5"
        # OPEN-J5 (MKREJUDGE3-2): the family's iface.tp / iface.norms / iface.router ... live under layer_iface["iface"];
        # the whole file as the root made them null (never required). jf5_iface_view: fail closed on legacy shapes
        iface, iface_probs = jf5_iface_view(_json_file(os.path.join(task, "run", "layer_iface.json")), meta)
        for p in iface_probs:
            rep.err(p)
        cj = _json_file(os.path.join(task, "controls", "controls.json")) or {}
        # MKSYNC-J2: the family's `when` sees the task (meta + phases) as family lint / U-L1 do; without it
        # "'target_verify' in task.phases" (the tv category) was never required at verify (OLD always judged tv controls)
        # MKMTP review F1: the FULL family env (family.family_env + load_cfg: cfg, compress_ratio, index_topk, facts,
        # steps, layer_index), as J-F0 / J-F6 / J-F10 evaluate; without cfg `compress_ratio == 4` (dsv4 index_topk)
        # was never true at J-F5. iface = the jf5_iface_view root (OPEN-J5).
        F_ = _family()
        cenv = F_.family_env(task, meta, fam if isinstance(fam, dict) else {}, iface, cfg=F_.load_cfg(task, meta))
        for p in C_.category_problems(fam, iface, task_results, cj, results, env=cenv):
            rep.err(p)
        rep.gate = "R16-R19"
        t1 = time.time()
        kw = {"mode": "stub"} if "stub" in getattr(mp, "TIMING_MODES", ()) else {}
        per_case, receipt = mp.measure_legs(task, meta, base=base, cand=cand, pools=pools, **kw)
        rep.info["timing_s"] = round(time.time() - t1, 1)
        eval_timing(per_case, receipt, meta, rep, task=task)
    finally:
        profiles += [getattr(p, "profile", None) for p in pools.values()]
        mp.close_pools(pools)
        mp.close_pools(first, kill=True)
        _pool_env_end(pool_env, rep)
        for d in os.listdir(task):
            if d.startswith("_verify_overlay_") or d == "_verify_controls":
                shutil.rmtree(os.path.join(task, d), ignore_errors=True)
        rep.info["pools"] = profiles
        rep.info["gpu_s"] = round(time.time() - t0, 1)
    record_controls(task, meta, rep, C_, rerecord=rerecord)


# new: J-F5 the `iface.*` fields a family's required_categories `when` names (== family.resolve_instance's check of
# layer_iface.iface; write_iface.py writes all of them)
IFACE_KEYS = ("tp", "norms", "router", "kv_fp8", "attention_sink", "attn_output_gate", "own_indexer", "hash_router")


# new: J-F5 (OPEN-J5, DECISIONS MKREJUDGE3-2 / MKMTP-J5)
def jf5_iface_view(layer_iface, meta=None):
    """``(view, problems)``: the ``iface`` root of J-F5's family ``when`` expressions for ``run/layer_iface.json``.

    The families name two kinds of ``iface.<path>``: the layer facts under ``layer_iface["iface"]`` (``IFACE_KEYS``:
    ``iface.tp > 1``, ``iface.norms >= 1``, ``iface.router != null``, ``iface.kv_fp8 == true``, ...) and top-level
    sections (``iface.outputs.topk_indices``, ``iface.inputs.prev_topk_indices``, ``iface.pools``). The view is the
    top level with ``layer_iface["iface"]`` overlaid, so both resolve. Never the looser null reading: a missing / not
    an object file, no ``iface`` object, a missing ``IFACE_KEYS`` field, or an ``iface`` field that is also a
    top-level key (ambiguous root) is a problem (J-F5 error); the view is still returned for the category report."""
    if not isinstance(layer_iface, dict):
        return {}, ["run/layer_iface.json missing or not an object: the family's iface.* category conditions cannot "
                    "be evaluated (write it with tools/write_iface.py)"]
    inner = layer_iface.get("iface")
    if not isinstance(inner, dict):
        return dict(layer_iface), ["run/layer_iface.json has no \"iface\" object (tp, norms, router, kv_fp8, ...): the "
                                   "family's iface.* category conditions cannot be evaluated (legacy shape; re-write "
                                   "it with tools/write_iface.py)"]
    out = []
    missing = [k for k in IFACE_KEYS if k not in inner]
    if missing:
        out.append(f"run/layer_iface.json iface.{{{', '.join(missing)}}} missing: the family's iface.* category "
                   "conditions cannot be evaluated (re-write it with tools/write_iface.py)")
    clash = sorted(k for k in inner if k in layer_iface)
    if clash:
        out.append(f"run/layer_iface.json iface keys {clash} are also top-level keys: the family's iface.* root is "
                   "ambiguous")
    out += jf5_iface_value_problems(inner, meta)
    return dict(layer_iface, **inner), out


# new: MKMTP review F2 (a value that hides a required category is an error, not a false condition)
def jf5_iface_value_problems(inner, meta=None):
    """The IFACE_KEYS values must be the types write_iface.py writes (tp int >= 1 and == meta.tp, norms int >= 0,
    router an object or null, the flags booleans): ``tp: 1`` / ``norms: null`` / ``kv_fp8: "true"`` would make
    ``iface.tp > 1`` / ``iface.norms >= 1`` / ``iface.kv_fp8 == true`` false and the category silently not required."""
    out = []
    pre = "run/layer_iface.json"
    isint = lambda v: isinstance(v, int) and not isinstance(v, bool)  # noqa: E731
    tp = inner.get("tp")
    if "tp" in inner and not (isint(tp) and tp >= 1):
        out.append(f"{pre} iface.tp {tp!r} is not an integer >= 1")
    mtp = (meta or {}).get("tp")
    if isint(tp) and isint(mtp) and tp != mtp:
        out.append(f"{pre} iface.tp {tp} != meta.tp {mtp} (the TP size the task was frozen at)")
    if "norms" in inner and not (isint(inner["norms"]) and inner["norms"] >= 0):
        out.append(f"{pre} iface.norms {inner['norms']!r} is not an integer >= 0")
    if "router" in inner and not (inner["router"] is None or isinstance(inner["router"], dict)):
        out.append(f"{pre} iface.router {inner['router']!r} is not an object or null")
    for k in ("kv_fp8", "attention_sink", "attn_output_gate", "own_indexer", "hash_router"):
        if k in inner and not isinstance(inner[k], bool):
            out.append(f"{pre} iface.{k} {inner[k]!r} is not a boolean")
    return out


# new: J-F5 family for category_problems
def _family_quiet(task):
    try:
        return _family().load_family(os.path.join(task, "run", "family.json"))
    except Exception:  # noqa: BLE001  (S1f judged it already)
        return None


# from: kernel_workflow/layer/scripts/verify_freeze.py:main:5343 @044c6464 cut: the --record branch only: R21 always; the verify writes the record into the verdict (controls.record_task_controls into="verdict", U-D11) and requires the meta record's caught set (same_caught_set)
def record_controls(task, meta, rep, C_, rerecord=False):
    """R21 / R12. ``rerecord`` (MKDRAFT5-2; only the author's ``controls`` step, tools/run_ut.controls_record; the cold
    verify never sets it): a task whose meta record exists may record a CHANGED control set -- controls.
    rerecord_problems (unchanged set: same_caught_set as before; new controls: the old ones still held to it, each
    new one caught and clearing tol)."""
    rep.gate = "R21"
    unrun = C_._unrun_controls(rep)
    if unrun:
        rep.err(f"unrun controls {unrun}: a control that could not run is never counted caught; nothing recorded")
        rep.info["recorded_negative_controls"] = {}
        rep.gate = None
        return
    rec = C_.record_task_controls(task, rep, into="verdict")
    rep.info["recorded_negative_controls"] = rec
    rep.gate = "R12"
    if ((meta.get("numerics") or {}).get("negative_controls")):
        if rerecord:            # new: MKDRAFT5-2
            ran = sorted(rep.info.get("task_controls") or {})
            m_nc, m_bt = C_._record_parts(meta.get("numerics") or {})
            rep.info["rerecord_new_controls"] = sorted(set(ran) - set(m_nc) - set(m_bt))
            probs = C_.rerecord_problems(meta.get("numerics") or {}, rec, ran, tol=_tol(meta))
        else:
            probs = C_.same_caught_set(meta.get("numerics") or {}, rec, tol=_tol(meta))
        for p in probs:
            rep.err(p if str(p).startswith("verify caught set") else f"verify caught set: {p}")
    rep.gate = None


# ---------------------------------------------------------------------------------------------------------------
# SMK smoke verdict, no_verdict classifier, verify
# ---------------------------------------------------------------------------------------------------------------

# from: kernel_workflow/layer/scripts/freeze_layer.py:baseline_noise:1663 @044c6464
def baseline_noise(text):
    m = re.search(r"^BASELINE_NOISE: (\{.*\})$", text, re.M)
    return json.loads(m.group(1)) if m else None


# from: kernel_workflow/layer/scripts/freeze_layer.py:smoke_verdict:1677 @044c6464 cut: the BASELINE_NOISE_HINT line (freeze_regime.noise_hint, informational, doctor input); regime kept in the signature
def smoke_verdict(text, tol, regime=None):
    why = []
    if "CORRECTNESS: PASS" not in text:
        m = re.search(r"^(UT_HARNESS_INCOMPLETE\S*: .*)$", text, re.M)
        why.append(m.group(1) if m else "no 'CORRECTNESS: PASS'")
    cases = re.findall(r"^case (\S+): .*?speedup=(\S+)(.*)$", text, re.M)
    if not cases:
        why.append("no 'case ...' timing lines")
    for sig, sp, rest in cases:
        try:
            spf = float(sp)
        except ValueError:
            spf = None
        if spf is not None and SPEED_BAND[0] <= spf <= SPEED_BAND[1]:
            continue
        if re.search(r"\btiming=contended\b", rest):
            m = re.search(r"\bpair_ratios=(\[[^\]]*\])", rest)
            why.append(f"case {sig}: timing contended: stub speedup {sp} outside {SPEED_BAND} with interference on the "
                       f"GPUs / host (pair ratios {m.group(1) if m else '?'}; rerun --from smoke when the box is quieter)")
        else:
            why.append(f"case {sig}: stub speedup {sp} outside {SPEED_BAND} (noisy GPU? rerun --from smoke)")
    m = re.search(r"^GEAK_TIMING_RECEIPT: (\{.*\})$", text, re.M)
    rec = json.loads(m.group(1)) if m else None
    if not rec or rec.get("all_primed") is not True:
        why.append("GEAK_TIMING_RECEIPT missing or all_primed is not true")
    noise = baseline_noise(text)
    err = (noise or {}).get("max_rel_err")
    if not isinstance(err, (int, float)):
        why.append("BASELINE_NOISE missing or without max_rel_err")
    elif err > float(tol) / (1.0 / SMOKE_NOISE_FRACTION):
        why.append(f"BASELINE_NOISE max_rel_err {err} is not well below tol {tol}: the native path is nondeterministic")
    return not why, "; ".join(why)


# from: kernel_workflow/layer/scripts/freeze_layer.py:lock_timed_out:4001 @044c6464
def lock_timed_out(rc, text):
    """True when a locked command failed only because its GPU lock wait timed out: it printed a lock
    timeout and no verdict of the command itself."""
    return rc != 0 and bool(LOCK_TIMEOUT_RE.search(text)) and not VERDICT_RE.search(text)


# new: no_verdict NCCL class
def _python_error(text):
    if "Traceback (most recent call last)" in text:
        return True
    return any(not n.endswith(NCCL_PY_ERRORS) for n in PY_ERROR_RE.findall(text))


# new: cold_verify_ut 4 -- the closed no_verdict list
def classify_no_verdict(rep, stdout_text=""):
    """(no_verdict, reason). Exactly: a GPU lock timeout without any verdict line; SYNTH_REF_TIMEOUT; 'timing
    contended' as the only error; a pool out of memory after its alone retry only when the report names DS-I6; an
    NCCL / barrier abort (heartbeat, watchdog, SIGABRT) without a Python error. Every error must belong to the one
    class; anything else (any judged gate error) is a verdict."""
    text = stdout_text or ""
    errors = list(getattr(rep, "errors", None) or [])
    if not errors:
        if rep is None and lock_timed_out(1, text):
            return True, "GPU lock timeout without a verdict line"
        if rep is None and text and LOCK_TIMEOUT_RE.search(text) and not VERDICT_RE.search(text):
            return True, "GPU lock timeout without a verdict line"
        return False, None
    if all(SYNTH_REF_TOKEN in e for e in errors):
        ln = next(ln for ln in errors[0].splitlines() if SYNTH_REF_TOKEN in ln)
        return True, ln[ln.index(SYNTH_REF_TOKEN):].strip()[:500]
    if all(e.startswith("timing contended:") for e in errors):
        return True, "timing contended (rerun on a quiet host)"
    core = [e for e in errors if not e.startswith("unrun controls")]
    if core and all("DS-I6" in e and (e.startswith(CORR_SETUP_ERR) or "could not run" in e) for e in core):
        return True, "pool out of GPU memory after its alone retry (DS-I6: resource, not a verdict)"
    if core and all(NCCL_ABORT_RE.search(e) and not _python_error(e) for e in core):
        return True, "NCCL / barrier abort without a Python error"
    return False, None


MEASURE_KEYS = ("tol", "graph_regime", "baseline_noise", "draw_screen", "stub_max_rel_err", "stub_worst_case",
                "ut_lite_gpu", "live_reference", "timing", "timing_contended", "controls", "task_controls",
                "recorded_negative_controls", "framework", "checkpoint", "mt", "index_sets", "preflight", "topk_out",
                "hidden_partial", "kv_format",
                "rank_logs", "gpu_s")


# new: M2-1 margin rerun (Module B calibrate, OLD contract_stage._margin_run = verify_freeze --controls "" --out):
# the freeze-only D-10 tol ceiling does not apply to a scratch copy whose meta.tol is the Contract's margin tol
MARGIN_MODE = [False]


# new: the verdict body (cold_verify_ut 2)
def verdict_body(rep, stdout_text=""):
    nv, why = classify_no_verdict(rep, stdout_text)
    measures = json.loads(json.dumps({k: rep.info.get(k) for k in MEASURE_KEYS if k in rep.info}, default=str))
    return {"ok": bool(rep.ok and not nv),
            "problems": [{"gate": g or gate_of(t) or "?", "text": t} for t, g in zip(rep.errors, rep.error_gates)],
            "warnings": [{"gate": g or gate_of(t) or "?", "text": t} for t, g in zip(rep.warnings, rep.warning_gates)],
            "no_verdict": nv, "no_verdict_reason": why, "judge_error": False, "traceback": None,
            "measures": measures,
            "compat": {"freeze_verify_line": f"FREEZE_VERIFY: {'PASS' if rep.ok else 'FAIL'} ({len(rep.errors)} errors)"}}


# from: kernel_workflow/layer/scripts/verify_freeze.py:main:5343 @044c6464 cut: argparse / flags (--static-only kept as an argument; --no-timing, --controls, --no-kv, ratios, --framework-src, --controls-only, --record, --no-task-controls, --any-check, --no-lite-repro, overlay / integrity-only), lm_form, MK_OVERLAY_PERTURB, mk_overlay use record, report file write (-> the verdict body)
def verify(task, *, gpu_ids, static_only=False, controls=None, margin=False):
    task = os.path.abspath(task)
    rep = Report()
    MARGIN_MODE[0] = bool(margin)
    meta = _json_file(os.path.join(task, "meta.json"))
    if not isinstance(meta, dict):
        rep.gate = "S11"
        rep.err("meta.json missing or not json")
        return verdict_body(rep)
    graph, need_kv = graph_regime(task, meta), _need_kv(task)
    rep.info.update(task=task, tol=_tol(meta), graph_regime=graph, mode="static" if static_only else "run")
    run_static(task, meta, rep, graph, need_kv=need_kv)
    if not static_only:
        if rep.errors:
            rep.gate = "static"
            rep.err("static checks failed; GPU checks not run")
        else:
            controls = list(_controls().default_controls(task, meta)) if controls is None else list(controls)
            if not need_kv:
                controls = [c for c in controls if c.partition("@")[0] != "skip_kv_write"]
            run_gpu(task, meta, rep, graph=graph, controls=controls, gpu_ids=gpu_ids)
    rep.gate = None
    for e in rep.errors:
        print(f"[ut_gates] ERROR {e}"[:2000])
    for w in rep.warnings:
        print(f"[ut_gates] warn  {w}"[:2000])
    print(f"FREEZE_VERIFY: {'PASS' if rep.ok else 'FAIL'} ({len(rep.errors)} errors)", flush=True)
    body = verdict_body(rep)
    if margin:                    # new: M2-1 the OLD verify_freeze --out report (contract_stage._margin_run reads it)
        body["report"] = json.loads(json.dumps(rep.as_dict(), default=str))
    MARGIN_MODE[0] = False
    return body
