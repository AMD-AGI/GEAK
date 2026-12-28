#!/usr/bin/env python3
"""prepare_direct.py -- the Direct workspace of Module B (method tool, unpinned; never imported by the judge).

Ported from OLD ``kernel_workflow/layer/scripts/fuse_gate.py`` ``prepare``:1806 (``copy_ws``:273,
``refresh_runtime``:421, ``write_kv_layout``:445, ``guard_doc``:664 + helpers, ``write_guard``:1405, ``keep``:3774),
route=direct only. Source = the frozen task's locked snapshot (``<task>/verdict/ut.snapshot``), never the live task;
``meta.json`` of the workspace = the frozen meta + the cold Contract verdict's ``meta_patch`` (O-5: exactly what the
direct gate's DG-1 oracle expects).

  prepare_direct.py [prepare] --task-snapshot T/verdict/ut.snapshot --contract-verdict W/verdict/contract.json
                    --contract W/contract [--runtime LA/runtime/mk_runtime] --out W/direct [--force]
                    [--legacy-fields]
      -> W/direct/workspace (git repo, first commit = the prepared tree), W/direct/prepare.json,
         W/direct/template_fills.json (op templates of the Contract stages, filled as kernel_src/stage_<id>.py when
         the layer-contract tool stage_templates.py can derive them; never judged, recorded for template_drift),
         kernel_src/mk_fields.json when there is a KV handle declaration to give the template launchers (``fields``)
  prepare_direct.py keep --workspace WS --sha <kernel_src tree sha> [--restore <commit>]
      speed rounds: commit kernel_src/ as the gated tree (or restore a commit), check its tree sha.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True
TOOLS = os.path.dirname(os.path.abspath(__file__))
LA = os.path.dirname(os.path.dirname(os.path.dirname(TOOLS)))
RUNTIME_DIR = os.path.join(LA, "runtime", "mk_runtime")
CONTRACT_TOOLS = os.path.join(LA, "skills", "layer-contract", "tools")
TEMPLATE_FILLS = "template_fills.json"
FIELDS_FILE = "mk_fields.json"
LEGACY_FIELDS = os.path.join(LA, "knowledge", "op_templates", "legacy_fields.json")
LEGACY_ENV = "MK_LEGACY_FIELDS"


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
        fh.write("\n")
    os.replace(tmp, path)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse(path):
    with open(path) as fh:
        return ast.parse(fh.read(), filename=path)


# ported from: kernel_workflow/layer/scripts/contract_stage.py:stage_list / effective_stages @044c6464
def stage_list(stages):
    return stages.get("stages", []) if isinstance(stages, dict) else list(stages)


def effective_stages(stages):
    lst = stage_list(stages)
    by_id = {s.get("id"): s for s in lst}

    def parts_of(s):
        rb = s.get("replaced_by") or []
        return [rb] if isinstance(rb, str) else list(rb)

    is_part = {p for s in lst for p in parts_of(s)}
    out, seen = [], set()

    def put(s):
        if s.get("id") in seen:
            return
        seen.add(s.get("id"))
        if not parts_of(s):
            out.append(s)
        for p in parts_of(s):
            if p not in by_id:
                raise ValueError(f"stage {s.get('id')} is replaced_by {p!r}, which stages.json does not list")
            put(by_id[p])

    for s in lst:
        if s.get("id") not in is_part:
            put(s)
    return out


SG = types.SimpleNamespace(_sha=_sha, _parse=_parse)
SS = types.SimpleNamespace(_json=_json, _write_json=_write_json, RUNTIME_DIR=RUNTIME_DIR)
_CS = types.SimpleNamespace(effective_stages=effective_stages)


def _here(name):
    if name == "contract_stage":
        return _CS
    raise ImportError(name)


def device_fn(stage_id):
    return "stage_" + re.sub(r"\W", "_", str(stage_id))


def _ident(sid):
    return re.sub(r"\W", "_", str(sid))


# --------------------------------------------------------------------------------------------------------------
# ported verbatim from OLD fuse_gate.py (workspace copies, KV layout, guard record, git keep)
# --------------------------------------------------------------------------------------------------------------

# ported from: kernel_workflow/layer/scripts/fuse_gate.py:LINKED:166 @044c6464
LINKED = ("layer_weights", "reference_io")


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:OPTIONAL_LINKED:171 @044c6464
# UT-lite: the layer task's live-reference cache (synth_ref; not pinned, keyed by the generator / manifest /
# facts / weights) is linked like reference_io/, when the task has one, so a workspace reads the reference instead
# of regenerating it; check --kernel-src gives its own scratch workspace a real, empty cache/ when the task has none
# (scratch_ws_cache), so every GPU leg links one dir
OPTIONAL_LINKED = ("cache",)


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:COPY_IGNORE:173 @044c6464
COPY_IGNORE = (".git", "__pycache__", "*.pyc", "_cand_overlay", "_baseline_random*", "gate_work",
               ".torch_ext", ".rocprofv3", "build", "*.so", "*.o")


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:tree_sha:260 @044c6464
def tree_sha(root):
    """sha256 over (relative path, content) of a source tree, caches excluded."""
    entries = []
    for d, dirs, fs in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        entries += [os.path.join(d, f) for f in fs if not f.endswith(".pyc")]
    h = hashlib.sha256()
    for p in sorted(entries):
        h.update(os.path.relpath(p, root).encode() + b"\0")
        h.update(SG._sha(p).encode() if os.path.isfile(p) else b"-")
    return h.hexdigest()


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:copy_ws:273 @044c6464
def copy_ws(src, dst):
    """A copy of a task / workspace; the large pinned data dirs become symlinks to the source's."""
    shutil.rmtree(dst, ignore_errors=True)
    src = os.path.abspath(src)

    def ignore(d, names):
        out = set(shutil.ignore_patterns(*COPY_IGNORE)(d, names))
        if os.path.abspath(d) == src:
            out |= {n for n in names if n in LINKED + OPTIONAL_LINKED}
        return out

    shutil.copytree(src, dst, symlinks=True, ignore=ignore)
    for x in LINKED + OPTIONAL_LINKED:
        if os.path.exists(os.path.join(src, x)):
            os.symlink(os.path.realpath(os.path.join(src, x)), os.path.join(dst, x))
    return dst


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_git:355 @044c6464
def _git(ws, *args, check=True):
    return subprocess.run(["git", "-C", ws, "-c", "user.name=fuse_gate", "-c", "user.email=fuse_gate@localhost",
                           *args], capture_output=True, text=True, check=check)


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:KV_LAYOUT_FILE:436 @044c6464
# R5 (docs/direct_layer.md, docs/layer_unittest_freeze.md): a Contract-built kernel addresses the KV cache through the
# Contract's kv_write.layout.kv_strides (constants), so its candidate leg must be handed a cache of that layout. The
# file below in kernel_src/ declares it; the task's harness (mp_harness.candidate_kv_layout, vendored since R5) then gives
# the candidate legs (L1, hollow, census, probe) the Contract's plain block-outermost cache while the native legs keep the
# task's replay layout (the engine core's on a live-prefix task: native reference and timing).
KV_LAYOUT_FILE = "mk_kv_layout.json"


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:KV_LAYOUT_DOC:437 @044c6464
KV_LAYOUT_DOC = {
    "cache": "contract",
    "why": ("this kernel_src was built against the Contract (fuse_gate prepare): it addresses the KV cache through the "
            "Contract's kv_write.layout.kv_strides, so the layer task's candidate leg hands it a cache of that layout "
            "(the plain block-outermost tensor) while the native legs keep the engine layout (R5). Do not delete."),
}


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:write_kv_layout:445 @044c6464
def write_kv_layout(ws, contract=None):
    """WS/kernel_src/mk_kv_layout.json (KV_LAYOUT_DOC, plus the Contract's kv_strides for the record when ``contract``
    has a kv_write stage). Returns its path."""
    doc = dict(KV_LAYOUT_DOC)
    try:
        CS = _here("contract_stage")
        stages = CS.effective_stages(_json(os.path.join(contract, "stages.json"))) if contract else []
        lay = next(((s.get("kv_write") or {}).get("layout") for s in stages
                    if isinstance((s.get("kv_write") or {}).get("layout"), dict)), None)
        if lay:
            doc.update(contract=os.path.abspath(contract), kv_strides=lay.get("kv_strides"),
                       block_size=lay.get("block_size"), kv_fmt=lay.get("kv_fmt"))
            if isinstance(lay.get("v_strides"), dict):
                # SGLang: K and V are two token-row pools (page size 1); both legs get the engine's pools, which
                # already are this layout (cases_sglang does not read MK_KV_LAYOUT)
                doc.update(v_strides=lay["v_strides"],
                           note=("V lives in its own buffer (SGLang's token pool, v_strides): the K / V pools of both "
                                 "legs already have the Contract's layout; this file changes nothing on SGLang"))
    except Exception:  # noqa: BLE001 -- the record is informative; the declaration is "cache"
        pass
    path = os.path.join(ws, "kernel_src", KV_LAYOUT_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    SS._write_json(path, doc)
    return path


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:GUARD_FILE:496 @044c6464
# V3 (runtime/mk_runtime/guard.py): the deliverable's version stamp + runtime KV layout spec. ``mk_kv_layout.json``
# keeps its keys (the harness reads ``cache``); the guard also derives the K / V expectations from it at run time.
GUARD_FILE = "mk_guard.json"


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:GUARD_SCHEMA:497 @044c6464
GUARD_SCHEMA = "mk.guard/1"


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:STAMP_KEYS:498 @044c6464
STAMP_KEYS = ("name", "version", "commit", "src_commit", "image_digest")


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_KV_FMT_DTYPES:499 @044c6464
_KV_FMT_DTYPES = {"bf16": ["torch.bfloat16"], "fp16": ["torch.float16"],
                  "fp8_e4m3fnuz": ["torch.float8_e4m3fnuz", "torch.uint8"],
                  "fp8_e4m3": ["torch.float8_e4m3fn", "torch.uint8"]}


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_KV_FMT_BYTES:502 @044c6464
_KV_FMT_BYTES = {"bf16": 2, "fp16": 2, "fp8_e4m3fnuz": 1, "fp8_e4m3": 1}


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_DTYPE_BYTES:503 @044c6464
_DTYPE_BYTES = {"uint8": 1, "int8": 1, "float8_e4m3fnuz": 1, "float8_e4m3fn": 1, "bfloat16": 2, "float16": 2,
                "int32": 4, "float32": 4, "int64": 8}


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:GUARD_ALIGN:505 @044c6464
GUARD_ALIGN = 16


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:framework_stamp:508 @044c6464
def framework_stamp(meta):
    """The deliverable's framework stamp: Freeze's ``meta.framework`` (name, version, commit, src_commit,
    image_digest, + packages when Freeze recorded them)."""
    fw = (meta or {}).get("framework") or {}
    out = {k: fw[k] for k in STAMP_KEYS if fw.get(k) is not None}
    if isinstance(fw.get("packages"), dict):
        out["packages"] = fw["packages"]
    if fw.get("version_attrs") is not None:     # MKSLIM4-B: data for mk_runtime.guard.installed_framework
        out["version_attrs"] = fw["version_attrs"]      # (guard.load_spec refuses a malformed one)
    return out


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_contig:518 @044c6464
def _contig(shape):
    st, acc = [], 1
    for s in reversed(shape):
        st.append(acc)
        acc *= int(s)
    return st[::-1]


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:KV_RECORD_KEYS:526 @044c6464
KV_RECORD_KEYS = ("kv_strides", "v_strides", "block_size", "kv_fmt")   # == guard.KV_RECORD_KEYS


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:state_span:529 @044c6464
def state_span(path, layout, page_bytes=None, source=""):
    """mk_guard.json ``span`` of a state cache (a Mamba-style page holding several states, e.g. KDA's conv + recurrent
    state) from its in-page ``layout`` ([{dtype, shape, offset, bytes}], facts/kv.json ``state_layout`` =
    mk_runtime.guard.state_layout of the frozen layer's per-state views): the bytes of one page the kernel reads
    (the last state's end) and the states' dtype / shape / offset. The runtime guard admits a page stride >= the span
    whose per-state views (``from`` = ``<path>.kv_cache``) have exactly this layout, so a server page padded past
    the span (vLLM's hybrid allocator pads the state page to the attention page) is admitted. Returns (span,
    problems)."""
    probs, states = [], []
    if not isinstance(layout, list) or not layout:
        return None, [f"{path}: state_layout is not a non-empty list"]
    for i, st in enumerate(layout):
        try:
            shape = [int(x) for x in st["shape"]]
            dt = str(st["dtype"])
            dt = dt if dt.startswith("torch.") else f"torch.{dt}"
            n = 1
            for x in shape:
                n *= x
            nb = int(st["bytes"]) if st.get("bytes") is not None else n * _DTYPE_BYTES[dt[6:]]
            states.append({"dtype": dt, "shape": shape, "offset": int(st["offset"]), "bytes": nb})
        except (KeyError, TypeError, ValueError) as e:
            probs.append(f"{path}: state_layout[{i}] unreadable ({type(e).__name__}: {e})")
    if probs:
        return None, probs
    if states[0]["offset"] != 0:
        probs.append(f"{path}: state_layout[0] does not start the page (offset {states[0]['offset']})")
    nbytes = max(st["offset"] + st["bytes"] for st in states)
    if page_bytes is not None and nbytes > int(page_bytes):
        probs.append(f"{path}: state_layout spans {nbytes} B, past the frozen page of {page_bytes} B")
    return {"bytes": nbytes, "states": states, "from": f"{path}.kv_cache",
            "source": source or "facts/kv.json state_layout"}, probs


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:guard_backends:563 @044c6464
def guard_backends(task_like, weights, override=None):
    """mk_guard.json ``backends``: for the module of every weight path the kernel reads (``guard.module_of``), the
    backend facts of the frozen layer (mk_runtime.guard.backend_facts: the fp8 MoE / linear quant method and the
    backend it picked, aiter's shuffle flags) -- ``override`` (guard_retrofit / guard-variants ``--backends``:
    ``mk_runtime.guard.backend_record`` of the frozen regime's layer, ``{probes, backends}``; a bare ``{module path:
    facts}`` = ``layer_backends`` with the current probe set), else the capture's ``layer_weights/rank*.json``
    ``backends`` (written with ``backends_complete``: a module it does not list had none; ``backends_probes``, absent
    = the first set). Returns (backends, source, probes); (None, None, None) when neither has them (pre-backend task:
    not checked, ``undeclared``)."""
    G = _guard_module()
    src = facts = probes = None
    if isinstance(override, dict):
        if isinstance(override.get("backends"), dict) and isinstance(override.get("probes"), dict):
            facts, probes = override["backends"], override["probes"]
        else:
            facts, probes = override, G.BACKEND_PROBES
        src = "--backends (mk_runtime.guard.backend_record of the frozen regime's layer)"
    else:
        facts, src, probes = _recorded_backends(task_like, G)
    if facts is None:
        return None, None, None
    mods = sorted({_module_of(w["path"]) for w in weights or [] if isinstance(w, dict) and w.get("path")})
    return {m: dict(facts.get(m) or {}) for m in mods}, src, {k: list(v) for k, v in probes.items()}


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_recorded_backends:588 @044c6464
def _recorded_backends(task_like, G):
    """(facts, source, probes) of the capture's first ``layer_weights/rank*.json`` with ``backends_complete``
    (``backends_probes`` absent = the first set); (None, None, None) without one."""
    for p in sorted(glob.glob(os.path.join(task_like, "layer_weights", "rank*.json"))):
        d = _json(p, {}) or {}
        if isinstance(d.get("backends"), dict) and d.get("backends_complete"):
            probes = d.get("backends_probes") if isinstance(d.get("backends_probes"), dict) else G.BACKEND_PROBES_V1
            return d["backends"], f"layer_weights/{os.path.basename(p)} backends", probes
    return None, None, None


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_probed_by:599 @044c6464
def _probed_by(key, probes):
    """Whether a ``backend_facts`` key comes from a probe of ``probes`` (``quant_method`` always)."""
    if key == "quant_method":
        return True
    if key.startswith("quant_method."):
        return key[len("quant_method."):] in (probes.get("quant_method") or [])
    if key in (probes.get("module") or []):
        return True
    return "." in key and key.rsplit(".", 1)[1] in (probes.get("tensor") or [])


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:backends_conflicts:610 @044c6464
def backends_conflicts(task_like, weights, override):
    """F-GUARD: problems when ``override`` (``--backends``) and the capture's recorded ``layer_weights`` backends
    (guard_record grec1) both exist and disagree on a module the kernel reads -- compared on the probes both sets
    hold; [] when either is absent (one fact, one source: the override never silently replaces a recorded fact)."""
    if not isinstance(override, dict):
        return []
    G = _guard_module()
    rfacts, rsrc, rprobes = _recorded_backends(task_like, G)
    if rfacts is None:
        return []
    ofacts, _, oprobes = guard_backends(task_like, weights, override)
    common = {k: [x for x in (oprobes.get(k) or []) if x in (rprobes.get(k) or [])]
              for k in ("quant_method", "module", "tensor")}
    out = []
    for m in sorted(ofacts or {}):
        o = {k: v for k, v in (ofacts[m] or {}).items() if _probed_by(k, common)}
        r = {k: v for k, v in dict(rfacts.get(m) or {}).items() if _probed_by(k, common)}
        if o != r:
            out.append(f"backends of {m!r}: --backends {o} != the capture's {rsrc} {r} (two sources of one fact "
                       "disagree: drop the option or re-capture)")
    return out


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_BACKEND_NAMED:633 @044c6464
_BACKEND_NAMED = re.compile(r"moe|fp8", re.I)


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:backends_unidentified:636 @044c6464
def backends_unidentified(backends):
    """The modules of ``backends`` whose quant method is an fp8 / MoE one (class name) but whose facts hold nothing
    besides ``quant_method``: on such a framework build no probe names the backend, so AITER and Triton record the
    same facts and the guard cannot tell them apart (reported, never silent)."""
    return sorted(m for m, f in (backends or {}).items()
                  if isinstance(f, dict) and set(f) == {"quant_method"} and _BACKEND_NAMED.search(str(f["quant_method"])))


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_module_of:644 @044c6464
def _module_of(path):
    """== mk_runtime.guard.module_of: the module path of a weight path (``a.b.w`` -> ``a.b``, ``mod|x.y`` -> ``mod``,
    ``w`` -> ``""``)."""
    path = str(path)
    if "|" in path:
        return path.split("|", 1)[0]
    return path.rsplit(".", 1)[0] if "." in path else ""


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:SORTED_TOPK_ENV:657 @044c6464
# MK_SORTED_MOE_TOPK=1 in the freeze regime: the kernel was checked only against a native MoE top-k sorted by
# expert (cases_vllm.sorted_moe_topk); a server does not read this env and its router returns the same experts in
# another order. mk_guard.json ``moe_topk_order``: the runtime guard admits only when the live router sorts or the
# adapter declares MK_TOPK_ORDER_INDEPENDENT = True (mk_runtime.guard.moe_topk_order), else refuses (``backend``).
SORTED_TOPK_ENV = "MK_SORTED_MOE_TOPK"


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:SORTED_TOPK_WHY:658 @044c6464
SORTED_TOPK_WHY = ("validated only with the native MoE top-k sorted by expert (the harness's cases_vllm."
                   "sorted_moe_topk); a server's router returns the same experts in another order. Admitted when "
                   "the live router sorts or the adapter declares MK_TOPK_ORDER_INDEPENDENT = True (the author's "
                   "statement that the kernel's output does not depend on the native top-k order); else refused")


# MKCA4-T16: == judge/handback_lib.moe_topk_proof (the hand-back gate's rule; this tool is never imported by the
# judge, so the rule is mirrored here; tests/test_moe_topk_proof.py checks both agree). guard_doc writes
# ``moe_topk_order`` unless the frozen task's facts/moe_topk.json proves the patch changed nothing in the layer.
MOE_TOPK_FACT = "moe_topk.json"
MOE_TOPK_FACT_SCHEMA = "mk.moe_topk_fact/1"


def sorted_topk_env(meta):
    """The regime's MK_SORTED_MOE_TOPK value when the task was frozen with the sorted MoE top-k, else None."""
    reg = (meta or {}).get("regime") if isinstance(meta, dict) else None
    env = reg.get("env") if isinstance(reg, dict) else None
    v = str(env.get(SORTED_TOPK_ENV) or "") if isinstance(env, dict) else ""
    return None if v in ("", "0") else v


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


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:guard_doc:664 @044c6464
def guard_doc(task_like, contract=None, ks=None, extra_weights=None, backends=None, state_layouts=None):
    """The mk_guard.json of a kernel built for ``task_like`` (a layer task or its workspace copy: meta.json,
    facts/kv.json) against ``contract``. Tensor specs, in order of authority: the Contract's decode_attention
    ``template.deploy`` (kv_cache_stride / v_cache_stride / block_table_stride: exact, the template bakes them in) and
    ``kv_write.layout`` (kv_strides / v_strides / block_size / kv_fmt and the dims kv_heads / qk / v); without a
    Contract layout, ``facts/kv.json`` caches (page_shape / page_dtype, inner dims contiguous, stride[0] free with
    min_stride0 = one page: the kernel takes the page stride at run time). U5: ``weights`` (guard_weights) = the
    weight / buffer paths the kernel reads with the dtype / shape / strides it was built for, from the Contract
    stages' ``weights`` + ``ks``'s ``*_PATH`` constants and the task's ``layer_weights/rank*.json``. fusion_engineer
    may tighten it (add a path the adapter reads, or ``MK_GUARD_WEIGHTS`` in the adapter), never loosen it;
    ``extra_weights``: more paths (guard_retrofit ``--weight-path``)."""
    meta = _json(os.path.join(task_like, "meta.json"), {}) or {}
    facts = _json(os.path.join(task_like, "facts", "kv.json"), {}) or {}
    doc = {"schema": GUARD_SCHEMA, "framework": framework_stamp(meta), "tensors": {}, "kv_split": False,
           "generated_by": "fuse_gate prepare", "task": os.path.abspath(task_like)}
    stages = []
    if contract:
        try:
            stages = _here("contract_stage").effective_stages(_json(os.path.join(contract, "stages.json")) or {})
            doc["contract"] = os.path.abspath(contract)
        except Exception:  # noqa: BLE001 -- no readable Contract: facts only
            stages = []
    lay = next(((s.get("kv_write") or {}).get("layout") for s in stages
                if isinstance((s.get("kv_write") or {}).get("layout"), dict)), None)
    att = next((s.get("template") for s in stages
                if isinstance(s.get("template"), dict) and s["template"].get("op") == "decode_attention"), None) or {}
    dep, opp = att.get("deploy") or {}, att.get("op_params") or {}
    T = doc["tensors"]
    if isinstance(lay, dict) and isinstance(lay.get("kv_strides"), dict) and lay.get("kv_fmt") in _KV_FMT_BYTES:
        st, vst, fmt = lay["kv_strides"], lay.get("v_strides"), lay["kv_fmt"]
        H, B, qk, v = (int(lay.get(k) or 0) for k in ("kv_heads", "block_size", "qk", "v"))
        split = isinstance(vst, dict)
        doc.update(kv_split=split, kv_dims={"kv_heads": H, "qk": qk, "v": v},
                   # the layout the kernel bakes in (== what write_kv_layout records): the guard refuses any
                   # mk_kv_layout.json that differs, even in a stride this kernel never multiplies
                   kv_layout_record={k: json.loads(json.dumps(lay.get(k))) for k in KV_RECORD_KEYS})
        base = {"dtype": list(_KV_FMT_DTYPES[fmt]), "elem_bytes": _KV_FMT_BYTES[fmt], "block_size": B,
                "align": GUARD_ALIGN}
        for name, role, s, width, dkey in (("k_cache" if split else "kv_cache", "k" if split else "kv", st,
                                            qk if split else None, "kv_cache_stride"),
                                           ("v_cache", "v", vst, v, "v_cache_stride")):
            if not isinstance(s, dict):
                continue
            spec = dict(base, role=role, source=f"contract kv_write.layout ({'v_strides' if role == 'v' else 'kv_strides'})")
            if width is not None and not st.get("x"):
                # canonical [pages, (block,) heads, dims]; deploy's stride when it is the template's fact
                tail = ([B] if B > 1 else []) + [H, width]
                stride = [s["page"]] + ([s["pos"]] if B > 1 else []) + [s["head"], 1]
                ds = dep.get(dkey)
                if isinstance(ds, list) and len(ds) == len(stride):
                    stride = [int(x) for x in ds]
                    spec["source"] += f"; contract attn template.deploy.{dkey} {ds}"
                spec.update(tail_shape=tail, stride=stride)
            else:
                # a shared / x-packed / latent page: no canonical shape; only dim 0 is pinned (page_stride), the
                # in-page offsets are guard._layout_problems' (mk_kv_layout.json kv_strides)
                spec.update(page_stride=s["page"])
            T[name] = spec
        bts = dep.get("block_table_stride", opp.get("bt_stride"))
        if isinstance(bts, int) and bts > 0:
            T["req_to_token" if opp.get("bt_rows") == "req_pool" else "block_table"] = {
                "role": "block_table", "dtype": ["torch.int32"], "elem_bytes": 4, "dim": 2, "stride": [bts, 1],
                "source": f"contract attn template.deploy.block_table_stride {bts}"}
    else:
        for c in facts.get("caches") or []:
            shape, pd = c.get("page_shape"), str(c.get("page_dtype") or "")
            if not isinstance(shape, list) or pd not in _DTYPE_BYTES or not c.get("path"):
                continue
            dts = [f"torch.{pd}"] + [x for x in [str(c.get("kv_cache_dtype") or "")]
                                     if x.startswith("torch.") and x != f"torch.{pd}"]
            n = 1
            for s in shape:
                n *= int(s)
            bs, tpe = c.get("block_size"), c.get("tokens_per_entry") or 1
            src = f"facts/kv.json page_shape / page_dtype ({c.get('value_format')}); no Contract kv_write layout"
            if c.get("legacy") and bs and len(shape) > 1 and all(int(s) == 1 for s in shape[:-1]):
                # a page that is ONE record ([1, 1, C]: a Mamba-style state page, MambaBase.bind_kv_cache) holds one
                # entry for the whole block. The legacy flat record has no entry unit (layer_capture.kv_entries
                # defaults to 1 token per entry); a kv_caches record of the same cache carries this value
                # (layer_capture.cache_geometry: entries 1, tokens_per_entry = block_size).
                tpe = int(bs)
                src += "; one entry per block (the page has no entry dim)"
            T[c["path"]] = {"role": "cache", "cache": c.get("key"), "dtype": dts, "elem_bytes": _DTYPE_BYTES[pd],
                            "tail_shape": [int(s) for s in shape], "stride": [None] + _contig(shape),
                            "min_stride0": n, "block_size": bs,
                            "tokens_per_entry": tpe, "align": GUARD_ALIGN,
                            "source": src}
            lay, lsrc = (state_layouts or {}).get(c["path"]), "--state-layout"
            if lay is None:
                lay, lsrc = c.get("state_layout"), "facts/kv.json state_layout"
            elif c.get("state_layout") is not None:
                # F-GUARD: the recorded layout (guard_record grec1) and --state-layout: one fact, one value
                pb = n * _DTYPE_BYTES[pd]
                so, _ = state_span(c["path"], lay, pb, lsrc)
                sr, _ = state_span(c["path"], c["state_layout"], pb, "facts/kv.json state_layout")
                # (an unreadable --state-layout is span_problems' below)
                if so is not None and (sr is None or so["states"] != sr["states"]):
                    doc.setdefault("source_problems", []).append(
                        f"{c['path']}: --state-layout != facts/kv.json state_layout (two sources of one fact "
                        "disagree: drop the option or re-capture)")
            if lay is not None and len(shape) > 1 and all(int(s) == 1 for s in shape[:-1]):
                # the kernel's span inside the (possibly padded) page: its own conv / recurrent layout, separate
                # from the page stride (the runtime guard checks span <= page stride + the per-state views)
                span, sp = state_span(c["path"], lay, n * _DTYPE_BYTES[pd], lsrc)
                if sp:
                    doc.setdefault("span_problems", []).extend(sp)
                elif span["bytes"] % _DTYPE_BYTES[pd] == 0:
                    T[c["path"]].update(span=span, min_stride0=span["bytes"] // _DTYPE_BYTES[pd])
        doc["kv_layout_source"] = "facts/kv.json"
    ver = meta.get("verify") if isinstance(meta.get("verify"), dict) else None
    clash = [k for k in SPEC_DECODE_NOT_FOR if k in meta] if ver and ver.get("k") else []
    if clash:   # A3: two sources for one fact (lm meta.verify.k and an MT / tv1 record) are refused, not resolved
        raise SystemExit(SPEC_DECODE_CLASH_TEXT.format(task=os.path.abspath(task_like), key=clash[0]))
    if ver and ver.get("k"):
        # D1: frozen on target_verify (MTP) batches: the runtime guard refuses another num_speculative_tokens
        # (mk_runtime.guard.spec_decode_problems); a decode-only task's guard has no such key (unchanged)
        man = _json(os.path.join(task_like, "ut_manifest.json"), {}) or {}
        phases = sorted({str(c.get("regime") or "decode") for c in man.get("layer_cases") or []}) or [
            "target_verify"]
        doc["spec_decode"] = {"num_speculative_tokens": int(ver["k"]), "q": int(ver["k"]) + 1,
                              "reqs": [int(r) for r in ver.get("reqs") or []], "phases": phases,
                              "source": "meta.verify (freeze_layer init --spec-k)"}
    weights, unresolved, wsrc = guard_weights(task_like, stages, ks, extra_weights)
    if wsrc:
        doc["weights"] = weights
        doc["weights_source"] = wsrc
        if unresolved:
            doc["weights_unresolved"] = unresolved
        bk, bsrc, bprobes = guard_backends(task_like, weights, backends)
        bc = backends_conflicts(task_like, weights, backends)
        if bc:
            doc.setdefault("source_problems", []).extend(bc)
        if bk is not None:
            doc["backends"] = bk
            doc["backends_probes"] = bprobes
            doc["backends_source"] = bsrc
            un = backends_unidentified(bk)
            if un:
                doc["backends_unidentified"] = un
    env = ((meta.get("regime") or {}).get("env") or {}) if isinstance(meta.get("regime"), dict) else {}
    # MKCA4-T16: dropped only on the freeze's proof that the sorted-top-k patch never acted in the target layer
    # (facts/moe_topk.json: 0 reads of the patched flag over >= 1 call on every rank, no fused_moe module); a dense
    # layer frozen with the sorting env (T16 / T13) otherwise carried a record its server guard can never admit
    if str(env.get(SORTED_TOPK_ENV) or "") not in ("", "0") and not moe_topk_proof(task_like, meta)[0]:
        doc["moe_topk_order"] = {"validated_on": "sorted", "env": f"{SORTED_TOPK_ENV}={env[SORTED_TOPK_ENV]}",
                                 "why": SORTED_TOPK_WHY}
        tk = (meta.get("framework") or {}).get("moe_topk_order") if isinstance(meta.get("framework"), dict) else None
        for k in ("router_modules", "sorted_flags"):    # MKSLIM4-B: the router's names as data (absent: guard defaults)
            if isinstance(tk, dict) and tk.get(k) is not None:
                doc["moe_topk_order"][k] = tk[k]
    return doc


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:SPEC_DECODE_NOT_FOR:812 @044c6464
# A3: spec_decode (mk_runtime.guard.spec_decode_problems reads num_spec, which only vLLM's Mamba / GDN / KDA modules
# have) is for lm-form / hybrid kernels; an MT / tv1 task admits decode and verify per call (mk_runtime.step MK_CASES)
SPEC_DECODE_NOT_FOR = ("mt", "vllm_tv")


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:SPEC_DECODE_CLASH_TEXT:813 @044c6464
SPEC_DECODE_CLASH_TEXT = ("guard: {task} meta.json records both meta.verify.k (the lm --spec-k verify form) and "
                          "meta.{key} (an MT / vLLM target_verify (tv1) task): two sources for the verify shape; "
                          "refused (re-freeze the task in one form)")


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:WEIGHT_INDEX_KINDS:949 @044c6464
WEIGHT_INDEX_KINDS = ("params", "buffers", "attrs", "deep")   # layer_weights/rank<r>.json (layer_capture)


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_PATH_CONST:950 @044c6464
_PATH_CONST = re.compile(r"^[A-Z][A-Z0-9_]*_PATH$")


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_weight_index:953 @044c6464
def _weight_index(task_like):
    """{rank: {name: [shape, dtype, stride]}} and the aliases of the task's ``layer_weights/rank<r>.json``."""
    out, aliases = {}, {}
    for p in sorted(glob.glob(os.path.join(task_like, "layer_weights", "rank*.json"))):
        m = re.match(r"rank(\d+)\.json$", os.path.basename(p))
        d = _json(p, {}) or {}
        if not m or not isinstance(d, dict):
            continue
        idx = {}
        for k in WEIGHT_INDEX_KINDS:
            if isinstance(d.get(k), dict):
                idx.update(d[k])
        out[int(m.group(1))] = idx
        if isinstance(d.get("aliases"), dict):
            aliases.update(d["aliases"])
    return out, aliases


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:GUARD_WEIGHTS_CONST:971 @044c6464
GUARD_WEIGHTS_CONST = "MK_GUARD_WEIGHTS"     # adapter: the weight paths it reads in code (tuple / list of str)


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:kernel_weight_paths:974 @044c6464
def kernel_weight_paths(ks):
    """The weight paths a kernel_src names itself: module-level ``*_PATH = '<path>'`` string constants of its
    ``stage_*.py`` / ``mk_*.py`` (the op templates' attribute paths: W13_PATH, WEIGHT_PATH, ...; empty ones skipped)
    and the entries of a module-level ``MK_GUARD_WEIGHTS = ("a.b.c", ...)`` (the paths the adapter reads directly in
    code, e.g. ``self_attn.attn.k_scale``: roles/fusion_engineer.md)."""
    out = []
    if not ks or not os.path.isdir(ks):
        return out
    for f in sorted(os.listdir(ks)):
        if not (f.endswith(".py") and (f.startswith("stage_") or f.startswith("mk_"))):
            continue
        try:
            tree = SG._parse(os.path.join(ks, f))
        except (OSError, SyntaxError):
            continue
        for n in tree.body:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                    and _PATH_CONST.match(n.targets[0].id) and isinstance(n.value, ast.Constant) \
                    and isinstance(n.value.value, str) and n.value.value.strip():
                out.append((n.value.value.strip(), f"kernel_src/{f} {n.targets[0].id}"))
            elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                    and n.targets[0].id == GUARD_WEIGHTS_CONST and isinstance(n.value, (ast.Tuple, ast.List)):
                out += [(e.value.strip(), f"kernel_src/{f} {GUARD_WEIGHTS_CONST}") for e in n.value.elts
                        if isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value.strip()]
    return out


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:guard_weights:1358 @044c6464
def guard_weights(task_like, stages, ks=None, extra=None):
    """U5: mk_guard.json ``weights`` = every weight / buffer path the kernel reads, with what it was built for:
    the Contract stages' ``weights`` (op_spec names, as the kernel reads them) plus the kernel_src's own ``*_PATH``
    constants, each looked up (directly, else through ``aliases``) in the task's ``layer_weights/rank<r>.json``
    (dtype / shape / stride of rank 0; ``per_rank`` overrides where a rank differs). Returns (weights, unresolved,
    source); source None = no layer_weights index (nothing written: ``undeclared``). ``extra``: more paths the
    adapter reads (guard_retrofit ``--weight-path``: an old adapter's code-only reads; a ``(path, source)`` tuple
    carries its own source, W5: ``scan <file>:<line>``)."""
    idx, aliases = _weight_index(task_like)
    if not idx:
        return [], [], None
    names = []
    for s in stages or []:
        names += [(str(w), f"contract {s.get('id')}.weights") for w in s.get("weights") or [] if str(w).strip()]
    names += kernel_weight_paths(ks)
    names += [(str(w).strip(), "declared (--weight-path)") if not isinstance(w, tuple) else (str(w[0]).strip(), str(w[1]))
              for w in extra or [] if str(w[0] if isinstance(w, tuple) else w).strip()]
    r0 = min(idx)
    out, unresolved, seen = [], [], {}
    for name, src in names:
        if name in seen:
            if src not in out[seen[name]]["source"]:
                out[seen[name]]["source"] += f"; {src}"
            continue
        key = name if name in idx[r0] else aliases.get(name) if aliases.get(name) in idx[r0] else None
        if key is None:
            if name not in [u["path"] for u in unresolved]:
                unresolved.append({"path": name, "source": src,
                                   "why": "not in layer_weights/rank*.json (params / buffers / attrs / deep / aliases)"})
            continue
        shape, dtype, stride = (list(idx[r0][key]) + [None, None, None])[:3]
        w = {"path": name, "dtype": f"torch.{dtype}" if dtype and not str(dtype).startswith("torch.") else dtype,
             "shape": list(shape) if isinstance(shape, list) else None,
             "stride": list(stride) if isinstance(stride, list) else None,
             "source": src + (f" (layer_weights alias of {key})" if key != name else "")}
        per = {}
        for r, ix in idx.items():
            v = ix.get(key)
            if r != r0 and v is not None and list(v)[:3] != list(idx[r0][key])[:3]:
                per[str(r)] = {"dtype": f"torch.{v[1]}", "shape": list(v[0]), "stride": list(v[2])}
        if per:
            w["per_rank"] = per
        seen[name] = len(out)
        out.append(w)
    return out, unresolved, f"layer_weights/rank*.json of {os.path.abspath(task_like)}"


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:write_guard:1405 @044c6464
def write_guard(ws, contract=None):
    """WS/kernel_src/mk_guard.json (guard_doc of WS against ``contract``). Returns its path."""
    path = os.path.join(ws, "kernel_src", GUARD_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    SS._write_json(path, guard_doc(ws, contract, os.path.dirname(path)))
    return path


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_guard_module:1643 @044c6464
def _guard_module():
    """The shared runtime's guard module (loaded by path: never the one a kernel_src put on sys.path)."""
    mod = sys.modules.get("_mk_guard_shared")
    if mod is None:
        spec = importlib.util.spec_from_file_location("_mk_guard_shared", os.path.join(SS.RUNTIME_DIR, "guard.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_mk_guard_shared"] = mod
        spec.loader.exec_module(mod)
    return mod


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:_git_out:3767 @044c6464
def _git_out(ws, *args):
    r = _git(ws, "-c", "safe.directory=*", *args, check=False)
    if r.returncode:
        raise SystemExit(f"git {' '.join(args)} in {ws}: {(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout.strip()


# ported from: kernel_workflow/layer/scripts/fuse_gate.py:keep:3774 @044c6464
def keep(ws, sha, restore=""):
    """route=direct speed refines: the workspace's ``kernel_src/`` as the commit a passing gate checked.

    Without ``restore``: commit ``kernel_src/`` when it has changes the last commit lacks, and return that
    commit; ``sha`` (the gate's ``kernel_src_sha``) must equal the tree, else the tree is not the gated one.
    With ``restore`` (such a commit): put ``kernel_src/`` back to it (files a later round added are removed)
    and commit the result, so the tree is again the one the gate with ``kernel_src_sha == sha`` checked."""
    ws = os.path.abspath(ws)
    ks = os.path.join(ws, "kernel_src")
    if restore:
        # files tracked since `restore` must go too: empty kernel_src/, then check the commit's tree out
        _git_out(ws, "rm", "-rqf", "--ignore-unmatch", "--", "kernel_src")
        _git_out(ws, "checkout", restore, "--", "kernel_src")
        _git_out(ws, "clean", "-fdqx", "--", "kernel_src")
    have = tree_sha(ks)
    if sha and have != sha:
        what = f"after restoring {restore}" if restore else "now"
        return {"ok": False, "commit": None, "kernel_src_sha": have,
                "problems": [f"{ks} {what} is not the gated tree (kernel_src_sha {have[:12]} != {sha[:12]})"]}
    # tree_sha counts ignored files too (all but caches): commit them, or a restore could not bring them back
    ignored = [p for p in _git_out(ws, "ls-files", "-o", "-i", "--exclude-standard", "--", "kernel_src").splitlines()
               if p and "__pycache__" not in p.split("/") and not p.endswith(".pyc")]
    if ignored:
        _git_out(ws, "add", "-f", "--", *ignored)
    if _git_out(ws, "status", "--porcelain", "--", "kernel_src"):
        _git_out(ws, "add", "-A", "kernel_src")
        _git_out(ws, "commit", "-qm",
                 f"speed refine: back to {restore[:12]}" if restore else "speed refine: the gated kernel_src")
    return {"ok": True, "commit": _git_out(ws, "rev-parse", "HEAD"), "kernel_src_sha": have, "problems": []}


# ---------------------------------------------------------------------------------------------------------------
# route=direct prepare (OLD fuse_gate.prepare:1806, direct branch; source = the locked snapshot + meta_patch)
# ---------------------------------------------------------------------------------------------------------------

def apply_meta_patch(meta, patch):
    """``meta`` with the Contract verdict's ``meta_patch`` applied (dotted keys = nested paths; O-5)."""
    out = json.loads(json.dumps(meta if isinstance(meta, dict) else {}))
    for key, val in sorted((patch or {}).items()):
        cur = out
        parts = str(key).split(".")
        for p in parts[:-1]:
            if not isinstance(cur.get(p), dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = json.loads(json.dumps(val))
    return out


def refresh_runtime(ws, runtime=RUNTIME_DIR):
    """WS/kernel_src/mk_runtime: the shared runtime's modules it lacks (files it has are left alone; the gate's
    shape check holds them to the shared ones). Returns what was added (OLD stage_templates.vendor_runtime)."""
    ks = os.path.join(ws, "kernel_src")
    rt = os.path.join(ks, "mk_runtime")
    if not os.path.isdir(rt):
        shutil.copytree(runtime, rt, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        return [os.path.relpath(rt, ws)]
    out = []
    for f in sorted(os.listdir(runtime)):
        if f.endswith(".py") and not os.path.exists(os.path.join(rt, f)):
            shutil.copy2(os.path.join(runtime, f), os.path.join(rt, f))
            out.append(os.path.relpath(os.path.join(rt, f), ws))
    return out


def _stage_templates():
    p = os.path.join(CONTRACT_TOOLS, "stage_templates.py")
    if not os.path.isfile(p):
        return None
    spec = importlib.util.spec_from_file_location("_pd_stage_templates", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fill_templates(ws, out, contract, meta):
    """Every Contract stage with a ``template`` entry gets the filled template as kernel_src/stage_<id>.py (and its
    standalone launcher as mk_stage_<id>.py) when stage_templates derives it for the stage (OLD fill_templates:1759
    read a stage task's op_spec.json; route=direct has none: the stage entry of stages.json is the op spec). Rows of
    TEMPLATE_FILLS; never a problem (templates are method), the filled sources kept for template_drift."""
    ST = _stage_templates()
    rows = []
    keep = os.path.join(out, "template_fills")
    shutil.rmtree(keep, ignore_errors=True)
    doc = _json(os.path.join(contract, "stages.json"), {}) or {}
    for st in effective_stages(doc):
        sid = st.get("id")
        t = st.get("template") if isinstance(st.get("template"), dict) else None
        row = {"stage": sid, "template": (t or {}).get("op"), "ok": False}
        if not t:
            row["why"] = "no template requested by the Contract for this stage"
            rows.append(row)
            continue
        if ST is None:
            row["why"] = "layer-contract tools/stage_templates.py not found"
            rows.append(row)
            continue
        try:
            ospec = dict(st, stage=sid)
            m = ST.match(st, ospec, meta) if hasattr(ST, "match") else None
            if not m or not m.get("ok"):
                row["why"] = "; ".join((m or {}).get("reasons") or ["template does not fit"])
                rows.append(row)
                continue
            tmp = tempfile.mkdtemp(prefix=f"fill_{_ident(sid)}_", dir=out)
            try:
                ST.write_kernel_src(m["op"], os.path.join(tmp, "kernel_src"), sid, m["params"])
                fn = device_fn(sid)
                src = os.path.join(tmp, "kernel_src", f"{fn}.py")
                ks = os.path.join(ws, "kernel_src")
                shutil.copy2(src, os.path.join(ks, f"{fn}.py"))
                launcher = os.path.join(tmp, "kernel_src", "mk_stage.py")
                if os.path.isfile(launcher):
                    shutil.copy2(launcher, os.path.join(ks, f"mk_stage_{_ident(sid)}.py"))
                os.makedirs(keep, exist_ok=True)
                shutil.copy2(src, os.path.join(keep, f"{fn}.py"))
                row.update(ok=True, file=f"kernel_src/{fn}.py", version=m.get("version"), fill_sha=_sha(src),
                           fill_copy=os.path.join(keep, f"{fn}.py"),
                           launcher=f"kernel_src/mk_stage_{_ident(sid)}.py" if os.path.isfile(launcher) else None)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        except Exception as e:  # noqa: BLE001 -- a template that cannot be derived is a note, never a failure
            row["why"] = f"{type(e).__name__}: {e}"[:400]
        rows.append(row)
    return rows


def write_fields(ws, legacy=False):
    """``kernel_src/mk_fields.json`` for the op template launchers (kernel-ut ``layer/interface/README.md`` §6 "KV
    handle fields"): ``classes`` = the task's ``hooks/mk_fields.json`` (the KV handle classes of a hooks package that
    predates ``mk_fields``, declared by class name: ``vendor_hooks.py --proven`` writes it); ``legacy`` = the ops of
    ``knowledge/op_templates/legacy_fields.json``, only with ``legacy`` (--legacy-fields / MK_LEGACY_FIELDS=1;
    DEPRECATED: a task frozen before its hooks declared ``mk_fields``). Nothing to give: no file. The record for
    prepare.json ``fields``."""
    doc, rec = {"schema": "mk.fields/1"}, {"file": None, "classes": [], "legacy": bool(legacy)}
    hooks = os.path.join(ws, "hooks", FIELDS_FILE)
    if os.path.isfile(hooks):
        classes = (_json(hooks, {}) or {}).get("classes")
        if not isinstance(classes, dict) or not all(isinstance(v, dict) for v in classes.values()):
            raise SystemExit(f"{hooks}: 'classes' must be {{class name: {{role: path(s)}}}}")
        doc["classes"], rec["classes"] = classes, sorted(classes)
    if legacy:
        doc["legacy"] = _json(LEGACY_FIELDS, {})["ops"]
        rec["note"] = (f"DEPRECATED --legacy-fields: undeclared KV handle roles use {os.path.relpath(LEGACY_FIELDS, LA)}"
                       f" (a task frozen before mk_fields); re-freeze from the current hooks to drop it")
    if len(doc) > 1:
        _write_json(os.path.join(ws, "kernel_src", FIELDS_FILE), doc)
        rec["file"] = f"kernel_src/{FIELDS_FILE}"
    return rec


def legacy_requested(flag=False, environ=None):
    """--legacy-fields, or MK_LEGACY_FIELDS=1 in the environment of prepare (never read by the launchers)."""
    return bool(flag) or str((os.environ if environ is None else environ).get(LEGACY_ENV) or "") == "1"


def prepare(task_snapshot, out, contract_verdict, contract, runtime=RUNTIME_DIR, force=False, legacy_fields=False):
    """Serialised per OUT dir (flock OUT/.prepare.lock): a second, overlapping run of the same command (a runner that
    re-issues it) waits and then rebuilds, instead of rmtree-ing the workspace under the first run's copytree
    (MKE2E T11: FileExistsError although the first run had succeeded)."""
    import fcntl
    os.makedirs(os.path.abspath(out), exist_ok=True)
    with open(os.path.join(os.path.abspath(out), ".prepare.lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return _prepare(task_snapshot, out, contract_verdict, contract, runtime, force, legacy_fields)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _prepare(task_snapshot, out, contract_verdict, contract, runtime=RUNTIME_DIR, force=False, legacy_fields=False):
    ts, out = os.path.abspath(task_snapshot), os.path.abspath(out)
    contract = os.path.abspath(contract)
    meta = _json(os.path.join(ts, "meta.json"), {}) or {}
    kind, bind = meta.get("layer_kind"), meta.get("candidate_bind") or {}
    problems = []
    if not kind or not bind.get("file") or not bind.get("impl_attr"):
        problems.append(f"{ts}/meta.json: no layer_kind / candidate_bind (not a layer task)")
    v = _json(contract_verdict, {}) or {}
    if not v.get("ok") or not isinstance(v.get("meta_patch"), dict):
        problems.append(f"{contract_verdict}: not an ok Contract verdict with a meta_patch (run cold_verify verify "
                        f"contract first)")
    if not os.path.isfile(os.path.join(contract, "stages.json")):
        problems.append(f"{contract}/stages.json missing: route=direct needs the finished Contract")
    ws = os.path.join(out, "workspace")
    if os.path.exists(ws) and not problems:
        if not force:
            raise SystemExit(f"{ws} exists (pass --force to rebuild it)")
        shutil.rmtree(ws)
    res = {"ok": False, "task_snapshot": ts, "workspace": ws, "layer_kind": kind, "problems": problems,
           "kernel_file": f"kernel_src/mk_{kind}.py", "adapter_file": bind.get("file"),
           "adapter_class": bind.get("impl_attr"), "contract": contract, "contract_verdict": contract_verdict}
    if problems:
        os.makedirs(out, exist_ok=True)
        _write_json(os.path.join(out, "prepare.json"), res)
        return res
    os.makedirs(out, exist_ok=True)
    copy_ws(ts, ws)
    for d, dirs, names in os.walk(ws):           # the snapshot is read-only; the workspace is the agent's
        for n in dirs + names:
            p = os.path.join(d, n)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode | 0o200)
    shutil.rmtree(os.path.join(ws, "verdict"), ignore_errors=True)
    with open(os.path.join(ws, "meta.json"), "w") as fh:
        json.dump(apply_meta_patch(meta, v["meta_patch"]), fh, indent=1, sort_keys=True)
        fh.write("\n")
    global RUNTIME_DIR
    RUNTIME_DIR = SS.RUNTIME_DIR = os.path.abspath(runtime)
    added = refresh_runtime(ws, RUNTIME_DIR)
    fills = fill_templates(ws, out, contract, meta)
    fields = write_fields(ws, legacy_requested(legacy_fields))
    _write_json(os.path.join(out, TEMPLATE_FILLS), {"stages": fills, "contract": contract})
    kv_file = write_kv_layout(ws, contract)
    guard_file = write_guard(ws, contract)
    ids = [s.get("id") for s in effective_stages(_json(os.path.join(contract, "stages.json"), {}) or {})]
    res.update(ok=True, runtime_added=added, template_fills=fills, template_fills_file=os.path.join(out, TEMPLATE_FILLS),
               stage_ids=ids, device_functions=[device_fn(s) for s in ids],
               kv_layout_file=os.path.relpath(kv_file, ws), guard_file=os.path.relpath(guard_file, ws),
               meta_patch=v["meta_patch"], fields=fields)
    with open(os.path.join(ws, ".gitignore"), "w") as fh:
        fh.write("\n".join(["__pycache__/", "*.pyc", "_cand_overlay/", "_baseline_random*", "results.*",
                            "*.log", "*.out", "build/", ".torch_ext/", ".rocprofv3/"] + list(LINKED)
                           + [x for x in OPTIONAL_LINKED if os.path.lexists(os.path.join(ws, x))]) + "\n")
    _git(ws, "init", "-q")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "layer task snapshot + Contract meta_patch + op templates (route=direct)")
    res["commit"] = _git(ws, "rev-parse", "HEAD").stdout.strip()
    _write_json(os.path.join(out, "prepare.json"), res)
    return res


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("prepare", "keep", "-h", "--help"):
        argv = ["prepare"] + argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--task-snapshot", required=True)
    p.add_argument("--contract-verdict", required=True)
    p.add_argument("--contract", required=True)
    p.add_argument("--runtime", default=RUNTIME_DIR)
    p.add_argument("--out", required=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--legacy-fields", action="store_true",
                   help="DEPRECATED: a task frozen before its hooks declared mk_fields (also MK_LEGACY_FIELDS=1)")
    k = sub.add_parser("keep")
    k.add_argument("--workspace", required=True)
    k.add_argument("--sha", default="")
    k.add_argument("--restore", default="")
    a = ap.parse_args(argv)
    if a.cmd == "keep":
        r = keep(a.workspace, a.sha, a.restore)
    else:
        r = prepare(a.task_snapshot, a.out, a.contract_verdict, a.contract, a.runtime, a.force, a.legacy_fields)
    print(json.dumps({k: v for k, v in r.items() if k != "template_fills"}, indent=1, default=str))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
